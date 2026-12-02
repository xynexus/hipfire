// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Prefill bf16 route for compact Opus (qt 36) projections: expand the weight
//! to bf16 with the outlier overlay folded in, then one hipBLASLt bf16 GEMM.
//! Replaces the W4A8 iu4x2 GEMM + activation quantize + overlay-correct pass
//! at wide batches. Measured basis: docs/experiments/2026-12-01-halogen-vs-hipfire.md.
//!
//! RESULT (gfx1151, Qwen3.8-27B oq4.25++): break-even. On real weights
//! hipBLASLt runs ~34 TFLOP/s, the same as the iu4x2 W4A8 GEMM it replaces,
//! and the expand + bf16 conversions cost about what the overlay pass did.
//!
//! The weight is expanded per call, ~1.8 ms for the 27B's gate+up, so the
//! route pays off at wide batches only (`HIPFIRE_PREFILL_HIPBLASLT_MIN_ROWS`).
//! Numerics differ from the W4A8 path: activations stay bf16 (A16, not A8)
//! and the GEMM output is rounded to bf16 before widening to f32.

use super::*;
use hip_bridge::{HipDataType, HipblasLt};

fn route_min_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("HIPFIRE_PREFILL_HIPBLASLT_MIN_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024)
    })
}

/// Off unless `HIPFIRE_PREFILL_HIPBLASLT=1`: measured break-even end to end on
/// gfx1151 (see the module doc), so it is an experiment, not a default.
fn route_enabled() -> bool {
    std::env::var("HIPFIRE_PREFILL_HIPBLASLT").ok().as_deref() == Some("1")
}

impl Gpu {
    /// Load hipBLASLt once; `false` (logged once) when the library is absent.
    fn hipblaslt_ready(&mut self) -> bool {
        if !self.hipblaslt_tried {
            self.hipblaslt_tried = true;
            match HipblasLt::load() {
                Ok(lt) => {
                    eprintln!("[hipblaslt] loaded for {} (bf16 prefill route)", self.arch);
                    self.hipblaslt = Some(lt);
                }
                Err(e) => eprintln!("[hipblaslt] not available ({e}); compact prefill stays W4A8"),
            }
        }
        self.hipblaslt.is_some()
    }

    /// Whether a compact projection of `n` rows at K=`k` takes the bf16
    /// hipBLASLt route. RDNA3/RDNA4 only (hipBLASLt ships no RDNA2 kernels).
    pub fn oq_compact_bf16_route(&mut self, n: usize, k: usize) -> bool {
        n >= route_min_rows()
            && k % 256 == 0
            && self.arch_caps.has_wmma_w32()
            && route_enabled()
            && self.hipblaslt_ready()
    }

    fn grow_scratch(
        slot: &mut Option<DeviceBuffer>,
        have: &mut usize,
        need: usize,
        hip: &HipRuntime,
    ) -> HipResult<*mut c_void> {
        if *have < need {
            *slot = None;
            *slot = Some(hip.malloc(need)?);
            *have = need;
        }
        Ok(slot.as_ref().unwrap().as_ptr())
    }

    /// `y[N,M] (+)= x_rot[N,K] . W[M,K]^T` with W compact blocks. `x_rot` f32,
    /// already FWHT-rotated (the same input the W4A8 path quantizes).
    /// `act_gen`: the activation-quantize generation when the caller shares
    /// one activation across projections (gate/up, q/k/v) -- its bf16 copy is
    /// then converted once; `None` converts unconditionally.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_oq_compact_bf16_hipblaslt(
        &mut self,
        w_blocks: &GpuTensor,
        x_rot_ptr: *const c_void,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
        block_stride: usize,
        accumulate: bool,
        act_gen: Option<u64>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        const MODULE: &str = "oq_compact_dequant_bf16";
        self.ensure_kernel(
            MODULE,
            kernels::OQ_COMPACT_DEQUANT_BF16_SRC,
            "oq_compact_dequant_bf16",
        )?;
        self.ensure_kernel(
            MODULE,
            kernels::OQ_COMPACT_DEQUANT_BF16_SRC,
            "bf16_to_f32_store",
        )?;
        self.ensure_kernel(
            "convert_f32_to_bf16",
            kernels::CONVERT_F32_TO_BF16_SRC,
            "convert_f32_to_bf16",
        )?;

        let w16 = Self::grow_scratch(
            &mut self.hblt_w_bf16,
            &mut self.hblt_w_bytes,
            m * k * 2,
            &self.hip,
        )?;
        let x16 = Self::grow_scratch(
            &mut self.hblt_x_bf16,
            &mut self.hblt_x_bytes,
            n * k * 2,
            &self.hip,
        )?;
        let y16 = Self::grow_scratch(
            &mut self.hblt_y_bf16,
            &mut self.hblt_y_bytes,
            n * m * 2,
            &self.hip,
        )?;

        let (mi, ki, bsi) = (m as i32, k as i32, block_stride as i32);
        let wp = w_blocks.buf.as_ptr();
        self.launch_kernargs(
            "oq_compact_dequant_bf16",
            [((m * (k / 256)).div_ceil(8)) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr wp, ptr w16, i32 mi, i32 ki, i32 bsi],
        )?;
        let key = (x_rot_ptr, n, k, act_gen);
        if act_gen.is_none() || self.hblt_x_key != Some(key) {
            let nk = (n * k) as i32;
            self.launch_kernargs(
                "convert_f32_to_bf16",
                [((n * k + 255) / 256) as u32, 1, 1],
                [256, 1, 1],
                0,
                &kernargs![ptr x_rot_ptr, ptr x16, i32 nk],
            )?;
            self.hblt_x_key = act_gen.map(|_| key);
        }
        let stream = self
            .active_stream
            .as_ref()
            .map_or(std::ptr::null_mut(), |s| s.raw_ptr());
        unsafe {
            self.hipblaslt
                .as_ref()
                .expect("oq_compact_bf16_route checked")
                .matmul(
                    true,
                    false,
                    m,
                    n,
                    k,
                    w16,
                    k,
                    x16,
                    k,
                    HipDataType::Bf16,
                    y16,
                    m,
                    HipDataType::Bf16,
                    false,
                    stream,
                )
                .map_err(|e| hip_bridge::HipError::new(e.status, &e.to_string()))?;
        }
        let total = (n * m) as u64;
        let yp = y.buf.as_ptr();
        let acc = accumulate as i32;
        self.launch_kernargs(
            "bf16_to_f32_store",
            [((n * m + 255) / 256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr y16, ptr yp, u64 total, i32 acc],
        )
    }
}
