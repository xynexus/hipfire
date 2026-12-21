// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Prefill bf16 route for compact Opus (qt 36) projections: expand the weight
//! to bf16 with the outlier overlay folded in, then one hipBLASLt bf16 GEMM.
//! Replaces the W4A8 iu4x2 GEMM + activation quantize + overlay-correct pass
//! at wide batches. Measured basis: docs/experiments/2026-12-01-halogen-vs-hipfire.md.
//!
//! RESULT (gfx1151, Qwen3.8-27B oq4.25++, chunk 2048): 4-9% faster prefill
//! than master's W4A8 at chunk 512, once the dense-FFN chain stays bf16
//! (`oq_compact_gate_up_bf16` -> `oq_compact_swiglu_down_bf16`). With f32
//! between the GEMMs it was break-even.
//!
//! On by default (`HIPFIRE_PREFILL_HIPBLASLT=0` turns it off). The weight is
//! expanded per call, so the route takes chunks of at least
//! `HIPFIRE_PREFILL_HIPBLASLT_MIN_ROWS` (256) rows, and a loader that puts
//! compact dense-FFN weights on a GPU where the route runs calls
//! [`Gpu::note_compact_dense_ffn`] so qwen35 prefill chunks at
//! [`WIDE_PREFILL_CHUNK`] instead of 512.
//! Numerics differ from the W4A8 path: activations stay bf16 (A16, not A8)
//! and the GEMM output is rounded to bf16 before widening to f32. Qwen3.5-9B
//! KLD vs bf16 (32 x 2048 wikitext): 0.0372 route, 0.0375 W4A8.

use super::*;
use hip_bridge::{HipDataType, HipblasLt};

/// The Opus dense, plain-block and Q8_0 routes' floor (what a quarter of the
/// old 1024 was): kept apart so spec-decode verify batches stay off them.
const OPUS_MIN_ROWS: usize = 256;

/// 1024 while every call expanded its weight; with the expansions kept
/// (`hblt_keep_next`) the route wins from a few hundred rows. Gfx1151, 544-row
/// prefill, copies kept: Qwen3.8-27B 1137-1195 -> 793-853 ms, Qwen4-35B-A3B
/// 206-210 -> 187-192; 2K / 8K unchanged.
// ponytail: one floor whether or not the copy was kept; a weight left unkept
// (memory short) pays its expansion per call from 256 rows. Key the floor on
// the copy if that shows up.
fn route_min_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("HIPFIRE_PREFILL_HIPBLASLT_MIN_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256)
    })
}

/// Expand a weight BEFORE producing its GEMM's activation (see
/// `Gpu::hblt_dequant`). `HIPFIRE_HBLT_DEQ_EARLY=0` = the old order, for A/B.
fn deq_early() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HIPFIRE_HBLT_DEQ_EARLY").as_deref() != Ok("0"))
}

/// On unless `HIPFIRE_PREFILL_HIPBLASLT=0`.
fn route_enabled() -> bool {
    std::env::var("HIPFIRE_PREFILL_HIPBLASLT").ok().as_deref() != Some("0")
}

/// Prefill chunk for models whose dense FFN takes the route. 2048 was best
/// before the K-split in [`Gpu::hblt_matmul_io`]; with it, Qwen3.8-27B
/// (gfx1151) 2.7K / 3.6K / 18.5K tokens at 2048 vs 3072: 5.25 / 6.49 / 37.5 s
/// vs 4.79 / 6.50 / 36.9 (4096: 37.5 at 18.5K). A prompt under a chunk runs
/// as one pass: a remainder under the route's 256 rows falls to W4A8.
pub const WIDE_PREFILL_CHUNK: usize = 3072;

static WIDE_PREFILL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set by [`Gpu::note_compact_dense_ffn`]: prefill should chunk at
/// [`WIDE_PREFILL_CHUNK`]. Process-wide, like the env knobs it sits beside.
pub fn wide_prefill_route() -> bool {
    WIDE_PREFILL.load(std::sync::atomic::Ordering::Relaxed)
}

/// A/B switch for the bf16 gate/up -> SwiGLU -> down chain inside the route:
/// `HIPFIRE_PREFILL_HIPBLASLT_SWIGLU=0` widens gate/up to f32 as before.
fn swiglu_bf16_enabled() -> bool {
    std::env::var("HIPFIRE_PREFILL_HIPBLASLT_SWIGLU")
        .ok()
        .as_deref()
        != Some("0")
}

const HBLT_MODULE: &str = "oq_compact_dequant_bf16";

impl Gpu {
    /// Load hipBLASLt once; `false` (logged once) when the library is absent.
    fn hipblaslt_ready(&mut self) -> bool {
        if !self.hipblaslt_tried {
            self.hipblaslt_tried = true;
            match HipblasLt::load() {
                // An arch the library has no bf16 kernels for gets no plan.
                Ok(lt)
                    if lt.has_algo(
                        true,
                        false,
                        1024,
                        1024,
                        1024,
                        HipDataType::Bf16,
                        HipDataType::Bf16,
                    ) =>
                {
                    eprintln!("[hipblaslt] loaded for {} (bf16 prefill route)", self.arch);
                    self.hipblaslt = Some(lt);
                }
                Ok(_) => eprintln!(
                    "[hipblaslt] no bf16 kernels for {}; compact prefill stays W4A8",
                    self.arch
                ),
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

    /// [`Self::oq_compact_bf16_route`] for the Opus dense (Oq4/Oq8 G256) and
    /// DFlash drafter plain-block GEMMs, from [`OPUS_MIN_ROWS`]: their
    /// fallbacks (int8 WMMA, A16 nibble WMMA, W4A8 dp4a) run far below
    /// hipBLASLt, so the route pays from a few hundred rows. Flash-Next,
    /// 743-token prefill: 2.08 -> 1.45 s. The compact route keeps the full floor
    /// (its W4A8 kernels are even with hipBLASLt at ~700 rows on the 27B).
    pub fn opus_dense_bf16_route(&mut self, n: usize, k: usize) -> bool {
        n >= OPUS_MIN_ROWS
            && k % 256 == 0
            && self.arch_caps.has_wmma_w32()
            && route_enabled()
            && self.hipblaslt_ready()
    }

    /// A plain bf16 weight needs no 256-aligned K (that is the Opus block):
    /// diffusion's K = 640 linears ran the m128 kernel at a third of this.
    pub fn plain_bf16_route(&mut self, n: usize, k: usize) -> bool {
        n >= 16
            && k % 16 == 0
            && self.arch_caps.has_wmma_w32()
            && route_enabled()
            && self.hipblaslt_ready()
    }

    /// The trellis (`Qtip4G256`) bf16 route: from 9 rows up. Its only other
    /// batched form is the 8-row GEMV in chunks, which re-decodes the weight
    /// per chunk, so one dequantize pays from the first chunk past a GEMV.
    pub fn qtip_bf16_route(&mut self, n: usize, k: usize) -> bool {
        n > Self::GEMV_ROWS_MAX
            && k % 256 == 0
            && self.arch_caps.has_wmma_w32()
            && route_enabled()
            && self.hipblaslt_ready()
    }

    /// A loader put compact dense-FFN weights on this GPU: when the route runs
    /// here, widen qwen35's default prefill chunk to [`WIDE_PREFILL_CHUNK`].
    pub fn note_compact_dense_ffn(&mut self) {
        if self.oq_compact_bf16_route(WIDE_PREFILL_CHUNK, 256) {
            WIDE_PREFILL.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Room for `need` bytes in `slot`, grown with a quarter to spare: a prompt
    /// a token longer than any before would otherwise move the buffer, and a
    /// late allocation finds no 2 MiB pages unless the kernel is made to
    /// compact (27B: 4.2 -> 4.7 s for every prefill after).
    pub(super) fn grow_scratch(
        slot: &mut Option<DeviceBuffer>,
        have: &mut usize,
        need: usize,
        hip: &HipRuntime,
    ) -> HipResult<*mut c_void> {
        if *have < need {
            if let Some(old) = slot.take() {
                *have = 0;
                hip.free(old)?;
            }
            let bytes = (need + need / 4).next_multiple_of(2 << 20);
            crate::pool::free_huge_pages(bytes);
            *slot = Some(hip.malloc(bytes)?);
            *have = bytes;
        }
        Ok(slot.as_ref().unwrap().as_ptr())
    }

    /// Give the expansion and operand scratch back: it stays the size of the largest
    /// product so far, which a later stage may never need.
    pub fn free_hipblaslt_scratch(&mut self) -> HipResult<()> {
        self.hip.device_synchronize()?;
        self.hblt_x_key = None;
        self.hblt_x_fresh = None;
        for (slot, bytes) in [
            (&mut self.hblt_w_bf16, &mut self.hblt_w_bytes),
            (&mut self.hblt_x_bf16, &mut self.hblt_x_bytes),
            (&mut self.hblt_y_bf16, &mut self.hblt_y_bytes),
        ] {
            *bytes = 0;
            if let Some(buffer) = slot.take() {
                self.hip.free(buffer)?;
            }
        }
        Ok(())
    }

    /// `y16[N,M] = x16[N,K] . W[M,K]^T`, all bf16: expand the compact weight
    /// into the bf16 scratch, then one hipBLASLt GEMM.
    #[allow(clippy::too_many_arguments)]
    fn hblt_gemm_bf16(
        &mut self,
        w_blocks: &GpuTensor,
        x16: (*const c_void, usize),
        y16: *mut c_void,
        m: usize,
        k: usize,
        n: usize,
        block_stride: usize,
    ) -> HipResult<()> {
        let w16 = self.hblt_dequant(w_blocks, m, k, block_stride)?;
        self.hblt_matmul(m, n, k, w16, x16, y16, HipDataType::Bf16)
    }

    /// The compact weight expanded to bf16 ([`Self::hblt_w16`]). Issue it
    /// BEFORE the kernel producing the GEMM's activation where the caller can:
    /// the GEMM then starts on a cache-warm activation (27B down, 2.7K rows:
    /// the weight written last costs the matmul ~7% in isolation).
    fn hblt_dequant(
        &mut self,
        w_blocks: &GpuTensor,
        m: usize,
        k: usize,
        block_stride: usize,
    ) -> HipResult<(*const c_void, usize)> {
        let wp = w_blocks.buf.as_ptr();
        self.hblt_w16(wp, OpusBf16::Compact256(block_stride), m, k)
    }

    /// A weight as bf16 `[m, w_stride]`: its kept copy ([`Self::hblt_keep_next`]), or
    /// expanded into the shared scratch, noting it as one to keep.
    fn hblt_w16(
        &mut self,
        wp: *mut c_void,
        fmt: OpusBf16,
        m: usize,
        k: usize,
    ) -> HipResult<(*const c_void, usize)> {
        let wl = w_stride(fmt, k);
        let key = (wp, fmt, m, k);
        if let Some(b) = self.hblt_kept.get(&key) {
            return Ok((b.as_ptr(), wl));
        }
        // Every one, small ones too: a kept 4 MiB copy read once by the GEMM
        // beats expanding it each prefill (Q8_0's expansion runs at ~90 GB/s).
        // Qwen4 512-token prefill 213-216 -> 204-209 ms for 2.2 GB more.
        if self.prefill_weight_copies && m * k * 2 >= keep_min() && !self.hblt_wanted.contains(&key)
        {
            self.hblt_wanted.push(key);
        }
        let w16 = Self::grow_scratch(
            &mut self.hblt_w_bf16,
            &mut self.hblt_w_bytes,
            m * w_stride(fmt, k) * 2,
            &self.hip,
        )?;
        self.hblt_expand(key, w16)?;
        Ok((w16, wl))
    }

    /// Issue the expansion of one weight to bf16 at `w16`.
    fn hblt_expand(&mut self, (wp, fmt, m, k): HbltWeight, w16: *mut c_void) -> HipResult<()> {
        let func = match fmt {
            OpusBf16::Compact256(_) => "oq_compact_dequant_bf16",
            OpusBf16::DflashPlain(_) => "dflash_oq_plain_dequant_bf16",
            OpusBf16::Compact128(_) => "oqc128_dequant_bf16",
            OpusBf16::Qtip4 => "qtip4_dequant_bf16",
            OpusBf16::Oq4 => "oq4_dequant_bf16",
            OpusBf16::Oq4F16 => "oq4_dequant_f16",
            OpusBf16::Oq8 => "oq8_dequant_bf16",
            OpusBf16::Q8_0F16 => "q8_0_dequant_f16",
        };
        self.ensure_kernel(HBLT_MODULE, kernels::OQ_COMPACT_DEQUANT_BF16_SRC, func)?;
        let (mi, ki) = (m as i32, k as i32);
        let pad = (w_stride(fmt, k) - k) as i32;
        let args = match fmt {
            OpusBf16::Compact256(stride) | OpusBf16::Compact128(stride) => {
                kernargs![ptr wp, ptr w16, i32 mi, i32 ki, i32 stride as i32, i32 pad].to_vec()
            }
            OpusBf16::DflashPlain(stride) => {
                kernargs![ptr wp, ptr w16, u64 (m * k) as u64, i32 stride as i32,
                          i32 (stride == 258) as i32]
                .to_vec()
            }
            OpusBf16::Qtip4 | OpusBf16::Oq4 | OpusBf16::Oq4F16 => {
                kernargs![ptr wp, ptr w16, i32 mi, i32 ki, i32 pad].to_vec()
            }
            OpusBf16::Oq8 => {
                let ws = unsafe { (wp as *mut u8).add(m * k) } as *mut c_void;
                kernargs![ptr wp, ptr ws, ptr w16, i32 mi, i32 ki, i32 pad].to_vec()
            }
            OpusBf16::Q8_0F16 => kernargs![ptr wp, ptr w16, u64 (m * k) as u64].to_vec(),
        };
        let groups = match fmt {
            OpusBf16::Compact256(_) => (m * (k / 256)).div_ceil(8),
            OpusBf16::Q8_0F16 => (m * k).div_ceil(256),
            _ => (m * k / 8).div_ceil(256),
        };
        self.launch_kernargs(func, [groups as u32, 1, 1], [256, 1, 1], 0, &args)
    }

    /// Spare halves after each row of a 16-bit activation `k` wide that the
    /// route reads ([`x_pad`]), for a producer writing it ahead.
    pub fn hblt_x_pad(k: usize) -> usize {
        x_pad(k) as usize
    }

    /// Prefill weights the route expanded and could keep expanded.
    pub fn hblt_keep_pending(&self) -> bool {
        !self.hblt_wanted.is_empty()
    }

    /// Idle work: keep the bf16 expansion of one weight a prefill used, so the
    /// next does not redo it (27B: ~260 ms of a 2.7K-token prefill). As many
    /// of the wanted ones as leave `PREFILL_COPIES_HEADROOM`, largest first.
    pub fn hblt_keep_next(&mut self) -> HipResult<()> {
        self.bind_thread()?;
        let mut need: usize = self.hblt_wanted.iter().map(w_bytes).sum();
        let free = crate::pool::admissible_free(&self.hip, self.integrated).unwrap_or(0);
        // Short of memory, the small ones go first: they save the least each.
        // (All-or-nothing left Flash-Next --oq4.5, next to its expert cache,
        // with none of its 5.4 GB for want of 0.7.)
        let budget = free.saturating_sub(crate::pool::PREFILL_COPIES_HEADROOM);
        if need > budget {
            let wanted = self.hblt_wanted.len();
            self.hblt_wanted.sort_by_key(w_bytes); // pop() takes the largest
            let mut drop = 0;
            while need > budget && drop < wanted {
                need -= w_bytes(&self.hblt_wanted[drop]);
                drop += 1;
            }
            self.hblt_wanted.drain(..drop);
            eprintln!(
                "[hipblaslt] not keeping {drop} of {wanted} bf16 weights: {:.1} GB of {:.1} GB free fits",
                need as f64 / 1e9,
                free as f64 / 1e9
            );
        }
        // Building these stalls the host on memory (the kernel compacts), and
        // a host guard unloads the model over that: wait until it has passed.
        if self.integrated && crate::pool::memory_stall_pct() > 3.0 {
            return Ok(());
        }
        let Some(key) = self.hblt_wanted.pop() else {
            return Ok(());
        };
        if self.integrated {
            crate::pool::free_huge_pages(w_bytes(&key));
        }
        let buf = self.hip.malloc(w_bytes(&key))?;
        self.hblt_expand(key, buf.as_ptr())?;
        self.device_synchronize()?;
        self.hblt_kept.insert(key, buf);
        if self.hblt_wanted.is_empty() {
            let bytes: usize = self.hblt_kept.values().map(|b| b.size()).sum();
            eprintln!(
                "[hipblaslt] kept {} bf16 weights ({:.1} GB)",
                self.hblt_kept.len(),
                bytes as f64 / 1e9
            );
        }
        Ok(())
    }

    /// Drop every kept copy: another model is loading, and budgets what it
    /// keeps resident from the memory left. Prefills ask for them again.
    pub fn hblt_drop_kept(&mut self) -> HipResult<()> {
        self.hblt_wanted.clear();
        if self.hblt_kept.is_empty() {
            return Ok(());
        }
        self.bind_thread()?;
        self.device_synchronize()?;
        for (_, buf) in std::mem::take(&mut self.hblt_kept) {
            self.hip.free(buf)?;
        }
        Ok(())
    }

    /// Drop the kept copies of weights in `[at, at + bytes)` (being freed).
    pub(super) fn hblt_forget(&mut self, at: *mut c_void, bytes: usize) {
        let gone = |p: *mut c_void| (p as usize).wrapping_sub(at as usize) < bytes;
        self.hblt_wanted.retain(|w| !gone(w.0));
        let keys: Vec<_> = self
            .hblt_kept
            .keys()
            .filter(|w| gone(w.0))
            .copied()
            .collect();
        for key in keys {
            let _ = self.hip.free(self.hblt_kept.remove(&key).expect("listed"));
        }
    }

    /// `y16[N,M] = x16[N,K] . w16[M,K]^T`, all `dt`, each operand with its
    /// rows' stride, on hipBLASLt.
    ///
    /// The first wide call of a small (m, k) in each power-of-two row range
    /// times the heuristic's candidates in place (`HipblasLt::tune_class`:
    /// ~16 x 6 runs, once a process) and later calls of that class start on
    /// the winner.
    /// `HIPFIRE_HIPBLASLT_TUNE=0` keeps the heuristic's first.
    #[allow(clippy::too_many_arguments)]
    fn hblt_matmul(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        (w16, wl): (*const c_void, usize),
        x16: (*const c_void, usize),
        y16: *mut c_void,
        dt: HipDataType,
    ) -> HipResult<()> {
        self.hblt_matmul_io(m, n, k, (w16, wl), x16, (y16, m), dt, dt)
    }

    /// [`Self::hblt_matmul`] with the operands' type `dt`, the product's `out`
    /// (e.g. bf16 operands, an f32 product) and its rows' stride `yl`.
    #[allow(clippy::too_many_arguments)]
    fn hblt_matmul_io(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        (w16, wl): (*const c_void, usize),
        (x16, xl): (*const c_void, usize),
        (y16, yl): (*mut c_void, usize),
        dt: HipDataType,
        out: HipDataType,
    ) -> HipResult<()> {
        // An add still owed reads the scratch this writes.
        self.settle_residual("", &[])?;
        // Larger problems: the first candidate is the best one measured, and
        // timing sixteen of them costs seconds.
        const TUNE_MAX_FLOP: usize = 24_000_000_000;
        const TUNE_MIN_ROWS: usize = 256;
        static TUNE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let stream = self
            .active_stream
            .as_ref()
            .map_or(std::ptr::null_mut(), |s| s.raw_ptr());
        let lt = self.hipblaslt.as_ref().expect("caller checked the route");
        let e = |e: hip_bridge::HipblasLtError| hip_bridge::HipError::new(e.status, &e.to_string());
        // An activation past the ~32 MB Infinity Cache (27B's down: K=17408)
        // is re-streamed from DRAM by every M tile; two half-K GEMMs, the
        // second accumulating, keep each half cache-resident. 27B down at
        // 1368 rows: 8.2 -> 6.7 ms. bf16 products only: hipBLASLt's f32-out
        // kernels are 3x slower here. Only for a wide M: with few M tiles the
        // re-stream is cheap and the split just doubles a small GEMM (Qwen4's
        // HC mix_down, M=256 K=8192: 2.7K prefill 930 -> 1040 ms). And only for
        // K > M: the second half re-reads and re-writes the product, which then
        // outweighs the activation (Krea-2 at 4104 rows: up/gate M=16384 K=6144
        // 21.7 -> 24.8 ms split, M=K=6144 8.0 -> 9.5 ms).
        // `HIPFIRE_HBLT_KSPLIT=0` is one GEMM.
        static KSPLIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if dt == out
            && dt == HipDataType::Bf16
            && k % 512 == 0
            && m >= 2048
            && k > m
            && n * k * 2 > 32 << 20
            && *KSPLIT.get_or_init(|| std::env::var("HIPFIRE_HBLT_KSPLIT").as_deref() != Ok("0"))
        {
            let h = k / 2;
            unsafe {
                lt.matmul(
                    true, false, m, n, h, w16, wl, x16, xl, dt, y16, yl, out, false, stream,
                )
                .map_err(e)?;
                return lt
                    .matmul(
                        true,
                        false,
                        m,
                        n,
                        h,
                        (w16 as *const u16).add(h) as *const c_void,
                        wl,
                        (x16 as *const u16).add(h) as *const c_void,
                        xl,
                        dt,
                        y16,
                        yl,
                        out,
                        true,
                        stream,
                    )
                    .map_err(e);
            }
        }
        // Not the f32 products: their M is a prompt's block count, so every
        // new prompt length would be a new class and pay the timing runs
        // (~30 ms) for a 0.3 ms GEMM.
        if self.hipblaslt_tune
            && n >= TUNE_MIN_ROWS
            && dt != HipDataType::F32
            && 2 * m * n * k <= TUNE_MAX_FLOP
            && self.active_capture.is_none()
            && self.verify_capturing_b.is_none()
            && self.replay_capturing_n.is_none()
            && !lt.class_tuned(m, n, k, dt, out)
            && *TUNE.get_or_init(|| std::env::var("HIPFIRE_HIPBLASLT_TUNE").as_deref() != Ok("0"))
        {
            let hip = &self.hip;
            unsafe {
                lt.tune_class(m, n, k, w16, wl, x16, xl, dt, y16, out, stream, || {
                    let _ = hip.device_synchronize();
                })
                .map_err(e)?;
            }
        }
        unsafe {
            lt.matmul(
                true, false, m, n, k, w16, wl, x16, xl, dt, y16, yl, out, false, stream,
            )
            .map_err(e)
        }
    }

    /// The next AWQ rmsnorm-rotate writes ONLY the bf16 copy its hipBLASLt
    /// consumers read, not the f32 activation: for a caller whose every reader
    /// of that activation goes through [`Self::hblt_x16`] (the bf16 route). One
    /// launch; [`Self::clear_fresh_x16_only`] after the call drops it unused.
    pub fn want_fresh_x16_only(&mut self) {
        self.hblt_x16_only = true;
    }

    pub fn clear_fresh_x16_only(&mut self) {
        self.hblt_x16_only = false;
    }

    /// Whether compact projections off an `[n, k]` activation all run bf16 on
    /// hipBLASLt (`quantize_act_oq8_batched_interleaved` defers its int8 pass,
    /// `gemm_oq_compact_{grouped_prequant,residual_act_batched}` take the route).
    pub fn oq_compact_hblt_takes(&mut self, n: usize, k: usize) -> bool {
        k % 256 == 0 && !super::quant::oq_compact_a4() && self.oq_compact_bf16_route(n, k)
    }

    /// Whether [`Self::oq_compact_gate_up_bf16`] would take `n` rows of `k`.
    pub fn oq_compact_gate_up_bf16_takes(&mut self, n: usize, k: usize) -> bool {
        swiglu_bf16_enabled() && self.oq_compact_bf16_route(n, k)
    }

    /// bf16 copy of the f32 activation `x[N,K]` in `hblt_x_bf16`. `act_gen`:
    /// the activation-quantize generation when the caller shares one
    /// activation across projections (gate/up, q/k/v) -- it is then converted
    /// once; `None` converts unconditionally.
    fn hblt_x16(
        &mut self,
        x_ptr: *const c_void,
        n: usize,
        k: usize,
        act_gen: Option<u64>,
    ) -> HipResult<(*const c_void, usize)> {
        self.ensure_kernel(
            "convert_f32_to_bf16",
            kernels::CONVERT_F32_TO_BF16_SRC,
            "convert_f32_to_bf16",
        )?;
        let x16 = Self::grow_scratch(
            &mut self.hblt_x_bf16,
            &mut self.hblt_x_bytes,
            n * (k + x_pad(k) as usize) * 2,
            &self.hip,
        )?;
        let key = (x_ptr, n, k, act_gen);
        if self.hblt_x_fresh.take() == Some((x_ptr, n, k)) {
            // The producing kernel wrote the bf16 copy (maybe instead of x).
            self.hblt_x_key = act_gen.map(|_| key);
        } else if act_gen.is_none() || self.hblt_x_key != Some(key) {
            let nk = (n * k) as i32;
            self.launch_kernargs(
                "convert_f32_to_bf16",
                [((n * k + 255) / 256) as u32, 1, 1],
                [256, 1, 1],
                0,
                &kernargs![ptr x_ptr, ptr x16, i32 nk],
            )?;
            self.hblt_x_key = act_gen.map(|_| key);
            self.hblt_x_fresh = None;
            self.hblt_x_wl = k;
        }
        Ok((x16, self.hblt_x_wl))
    }

    /// While on, a compact bf16 residual GEMM leaves `y += y16` to the AWQ
    /// rmsnorm-rotate that reads `y` next: one pass over the rows, not two.
    /// Launches settle it themselves; a caller that copies `y` without one
    /// calls [`Self::flush_residual`]. Turning it off drops nothing owed.
    pub fn defer_residual(&mut self, on: bool) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        self.residual_defer = on
            && !self.capture_mode
            && self.active_capture.is_none()
            && *ON.get_or_init(|| std::env::var("HIPFIRE_DEFER_RESIDUAL").as_deref() != Ok("0"));
    }

    /// Before a launch: whatever it may read of the residual is settled.
    pub(super) fn settle_residual(
        &mut self,
        func: &str,
        args: &[hip_bridge::KernArg],
    ) -> HipResult<()> {
        let reads = |x: *const c_void, n: usize| {
            let at = x as usize..x as usize + n * 4;
            args.iter()
                .any(|a| matches!(a, hip_bridge::KernArg::Ptr(p) if at.contains(&(*p as usize))))
        };
        let packed = self.residual_f16.is_some_and(|(x, rows, k)| {
            func != "fused_rmsnorm_mq_rotate_awq_rows" && reads(x, rows * k)
        });
        if packed || self.residual_pending.is_some() {
            self.flush_residual()?;
        }
        Ok(())
    }

    /// `x`'s rows back to f32 if they are packed as f16.
    pub(super) fn unpack_residual(&mut self, x: *mut c_void) -> HipResult<()> {
        match self.residual_f16 {
            Some((p, ..)) if std::ptr::eq(p, x) => self.flush_residual(),
            _ => Ok(()),
        }
    }

    /// Settle the residual: its rows f32, nothing owed.
    pub fn flush_residual(&mut self) -> HipResult<()> {
        if let Some((x, rows, k)) = self.residual_f16 {
            let add16 = match self.residual_pending {
                Some((y16, y, total)) if std::ptr::eq(y, x) && total == rows * k => {
                    self.residual_pending = None;
                    y16
                }
                _ => std::ptr::null(),
            };
            self.residual_f16 = None;
            let func = "residual_unpack_rows";
            let src = kernels::FUSED_RMSNORM_MQ_ROTATE_AWQ_SRC;
            self.ensure_kernel("fused_rmsnorm_mq_rotate_awq", src, func)?;
            self.launch_kernargs(
                func,
                [rows as u32, 1, 1],
                [256, 1, 1],
                0,
                &kernargs![ptr x, ptr add16, i32 k as i32],
            )?;
        }
        match self.residual_pending.take() {
            Some((y16, y, total)) => self.hblt_store_f32_ptr(y16, y, total, true),
            None => Ok(()),
        }
    }

    /// Forget an add an aborted request left owed.
    pub fn drop_residual(&mut self) {
        self.residual_pending = None;
        self.residual_f16 = None;
    }

    /// `y[i] (+)= y16[i]` widened to f32, `total` elements.
    fn hblt_store_f32(
        &mut self,
        y16: *const c_void,
        y: &GpuTensor,
        total: usize,
        accumulate: bool,
    ) -> HipResult<()> {
        if accumulate && self.residual_defer {
            self.residual_pending = Some((y16, y.buf.as_ptr(), total));
            return Ok(());
        }
        self.hblt_store_f32_ptr(y16, y.buf.as_ptr(), total, accumulate)
    }

    fn hblt_store_f32_ptr(
        &mut self,
        y16: *const c_void,
        yp: *const c_void,
        total: usize,
        accumulate: bool,
    ) -> HipResult<()> {
        self.ensure_kernel(
            HBLT_MODULE,
            kernels::OQ_COMPACT_DEQUANT_BF16_SRC,
            "bf16_to_f32_store",
        )?;
        let (t, acc) = (total as u64, accumulate as i32);
        self.launch_kernargs(
            "bf16_to_f32_store",
            [total.div_ceil(2048) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr y16, ptr yp, u64 t, i32 acc],
        )
    }

    /// Oq8G256 (`w` = `[int8 M*K | f32 scales]`) times a rotated f32
    /// activation through hipBLASLt bf16: expand the weight to bf16, convert x,
    /// one matmul, widen to f32 into `y` (`[n][m]`). Callers gate on
    /// [`Self::oq_compact_bf16_route`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_oq8_bf16_hipblaslt(
        &mut self,
        w: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        self.gemm_opus_bf16_hipblaslt(w, OpusBf16::Oq8, x_rot, y, m, k, n)
    }

    /// [`Self::gemm_oq8_bf16_hipblaslt`] for Oq4G256 (`w` = `[nibbles M*K/2 |
    /// f32 scales]`).
    /// [`Self::gemm_oq4_bf16_hipblaslt`] for a `Qtip4G256` trellis weight.
    pub fn gemm_qtip4_bf16_hipblaslt(
        &mut self,
        w: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        self.gemm_opus_bf16_hipblaslt(w, OpusBf16::Qtip4, x_rot, y, m, k, n)
    }

    /// [`Self::gemm_oq8_bf16_hipblaslt`] (`int8`) or the Oq4 one, with either
    /// side bf16: a bf16 tensor's rows are its last dimension wide (`k` or `m`
    /// plus any padding), a bf16 `y` takes the product as hipBLASLt writes it
    /// (what an f32 `y` gets widened from). Pad rows as [`Self::hblt_x_pad`]
    /// does: rows 32 KiB apart collide in the caches (Krea-2's FFN down,
    /// K=16384 at 4104 rows: 46 -> 25 ms). An f32
    /// `x` is converted; calls with the same `Some(generation)` convert it once,
    /// for several projections of one input -- use a fresh generation whenever
    /// `x` may have changed.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_oq_plain_bf16_hipblaslt(
        &mut self,
        w: &GpuTensor,
        int8: bool,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
        generation: Option<u64>,
    ) -> HipResult<()> {
        let fmt = if int8 { OpusBf16::Oq8 } else { OpusBf16::Oq4 };
        let x = if x.dtype == DType::BF16 {
            Bf16Act::Raw((
                x.buf.as_ptr() as *const c_void,
                *x.shape.last().unwrap_or(&k),
            ))
        } else {
            Bf16Act::Shared(x, generation)
        };
        let yl = if y.dtype == DType::BF16 {
            *y.shape.last().unwrap_or(&m)
        } else {
            m
        };
        self.gemm_opus_bf16_hipblaslt_x(w, fmt, x, (y, yl), m, k, n)
    }

    pub fn gemm_oq4_bf16_hipblaslt(
        &mut self,
        w: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        self.gemm_opus_bf16_hipblaslt(w, OpusBf16::Oq4, x_rot, y, m, k, n)
    }

    /// `y[N,M] = x[N,K] . W[M,K]^T`, all f32, through hipBLASLt: for a product
    /// whose consumer needs f32 scores (a top-k over them). Returns `false`,
    /// doing nothing, when the route is unavailable.
    pub fn gemm_f32_hipblaslt(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<bool> {
        if !route_enabled()
            || !self.hipblaslt_ready()
            || !self.hipblaslt.as_ref().is_some_and(|lt| {
                lt.has_algo(true, false, m, n, k, HipDataType::F32, HipDataType::F32)
            })
        {
            return Ok(false);
        }
        self.bind_thread()?;
        self.hblt_matmul(
            m,
            n,
            k,
            (w.buf.as_ptr(), k),
            (x.buf.as_ptr(), k),
            y.buf.as_ptr(),
            HipDataType::F32,
        )?;
        Ok(true)
    }

    /// `y[N,M] = x[N,K] . W[M,K]^T` for an F16 `w` through hipBLASLt f16 (f32
    /// accumulate; `y` passes through f16, so the caller's outputs must fit
    /// it -- this is an opt-in, not the F16 GEMM's default). `x`, `y` f32.
    /// From a quarter of the route's row floor: the fallback is the one-tile
    /// WMMA GEMM (640x2048, N 2714: 1.83 ms at 3.9 TFLOPS). Returns `false`,
    /// doing nothing, when the route or an f16 kernel is unavailable.
    /// `HIPFIRE_F16_GEMM_HIPBLASLT=0` is the debug A/B.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16_f32out_hipblaslt(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<bool> {
        if n < OPUS_MIN_ROWS
            || k % 32 != 0
            || !self.arch_caps.has_wmma_w32()
            || !route_enabled()
            || std::env::var("HIPFIRE_F16_GEMM_HIPBLASLT").ok().as_deref() == Some("0")
            || !self.hipblaslt_ready()
            || !self.hipblaslt.as_ref().is_some_and(|lt| {
                lt.has_algo(true, false, m, n, k, HipDataType::F16, HipDataType::F16)
            })
        {
            return Ok(false);
        }
        self.bind_thread()?;
        let x16 = Self::grow_scratch(
            &mut self.hblt_x_bf16,
            &mut self.hblt_x_bytes,
            n * k * 2,
            &self.hip,
        )?;
        // The scratch now holds f16, not the bf16 activation the key names.
        self.hblt_x_key = None;
        self.hblt_x_fresh = None;
        self.ensure_kernel(
            "convert_f32_to_f16",
            kernels::GEMM_HFQ4G256_RESIDUAL_FP16_SRC,
            "convert_f32_to_f16",
        )?;
        self.launch_kernargs(
            "convert_f32_to_f16",
            [(n * k).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr x.buf.as_ptr(), ptr x16, i32 (n * k) as i32],
        )?;
        let y16 = Self::grow_scratch(
            &mut self.hblt_y_bf16,
            &mut self.hblt_y_bytes,
            n * m * 2,
            &self.hip,
        )?;
        self.hblt_matmul(
            m,
            n,
            k,
            (w.buf.as_ptr(), k),
            (x16, k),
            y16,
            HipDataType::F16,
        )?;
        self.hblt_store_f16_f32(y16, y, n * m)?;
        Ok(true)
    }

    /// `y[..len] = y16[..len]`, f16 to f32.
    fn hblt_store_f16_f32(&mut self, y16: *mut c_void, y: &GpuTensor, len: usize) -> HipResult<()> {
        let func = "f16_to_f32_store";
        self.ensure_kernel(HBLT_MODULE, kernels::OQ_COMPACT_DEQUANT_BF16_SRC, func)?;
        self.launch_kernargs(
            func,
            [len.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr y16, ptr y.buf.as_ptr(), u64 len as u64],
        )
    }

    /// [`Self::gemm_q8_0_f16out_hipblaslt`] widened into an f32 `y` (whose
    /// values must fit f16), at prefill widths.
    pub fn gemm_q8_0_f32out_hipblaslt(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<bool> {
        if n < OPUS_MIN_ROWS || !self.q8_0_f16out_hipblaslt_ok(m, k, n) {
            return Ok(false);
        }
        let y16 = Self::grow_scratch(
            &mut self.hblt_y_bf16,
            &mut self.hblt_y_bytes,
            n * m * 2,
            &self.hip,
        )?;
        self.gemm_q8_0_f16_at(w, x, y16, m, k, n)?;
        self.hblt_store_f16_f32(y16, y, n * m)?;
        Ok(true)
    }

    /// Whether [`Self::gemm_opus_bf16_hipblaslt_shared_x`] runs Oq4 weights
    /// `[m, k]` at `n` rows on f16 operands under `opus_f16` -- the form that
    /// takes an `x` typed `DType::F16`.
    pub fn hblt_opus_f16_takes(&mut self, m: usize, k: usize, n: usize) -> bool {
        self.hipblaslt
            .as_ref()
            .is_some_and(|lt| lt.has_algo(true, false, m, n, k, HipDataType::F16, HipDataType::F16))
    }

    /// Whether [`Self::gemm_q8_0_f16out_hipblaslt`] takes this shape.
    pub fn q8_0_f16out_hipblaslt_ok(&mut self, m: usize, k: usize, n: usize) -> bool {
        k % 32 == 0
            && self.arch_caps.has_wmma_w32()
            && route_enabled()
            && self.hipblaslt_ready()
            && self.hipblaslt.as_ref().is_some_and(|lt| {
                lt.has_algo(true, false, m, n, k, HipDataType::F16, HipDataType::F16)
            })
    }

    /// `y16[N,M] = x[N,K] . W[M,K]^T` for a Q8_0 `w` through hipBLASLt f16 (f32
    /// accumulate), written as f16 -- at a short K hipBLASLt's f32-output kernels
    /// are ~5x slower (10240x320, N 2760: 3.3 vs 0.64 ms). `x` is f32. Returns
    /// `false`, doing nothing, when the route or an f16 kernel is unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_q8_0_f16out_hipblaslt(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y16: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<bool> {
        if !self.q8_0_f16out_hipblaslt_ok(m, k, n) {
            return Ok(false);
        }
        self.gemm_q8_0_f16_at(w, x, y16.buf.as_ptr(), m, k, n)?;
        Ok(true)
    }

    fn gemm_q8_0_f16_at(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y16: *mut c_void,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let x16 = Self::grow_scratch(
            &mut self.hblt_x_bf16,
            &mut self.hblt_x_bytes,
            n * k * 2,
            &self.hip,
        )?;
        // The scratch now holds f16, not the bf16 activation the key names.
        self.hblt_x_key = None;
        self.hblt_x_fresh = None;
        self.ensure_kernel(
            "convert_f32_to_f16",
            kernels::GEMM_HFQ4G256_RESIDUAL_FP16_SRC,
            "convert_f32_to_f16",
        )?;
        self.launch_kernargs(
            "convert_f32_to_f16",
            [(n * k).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr x.buf.as_ptr(), ptr x16, i32 (n * k) as i32],
        )?;
        // Kept expanded like the Opus weights (idle work).
        let w16 = self.hblt_w16(w.buf.as_ptr(), OpusBf16::Q8_0F16, m, k)?;
        self.hblt_matmul(m, n, k, w16, (x16, k), y16, HipDataType::F16)
    }

    /// [`Self::gemm_oq4_bf16_hipblaslt`] with the activation already rotated
    /// AND narrowed: `x16` is bf16 `[n, k]` (e.g. from `hc_norm_read_rows`).
    /// `w8` reads `w` as Oq8G256 instead of Oq4G256.
    pub fn gemm_oq4_bf16x_hipblaslt(
        &mut self,
        w: &GpuTensor,
        x16: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
        w8: bool,
    ) -> HipResult<()> {
        self.gemm_opus_bf16_hipblaslt_x(
            w,
            if w8 { OpusBf16::Oq8 } else { OpusBf16::Oq4 },
            Bf16Act::Ready(x16),
            (y, m),
            m,
            k,
            n,
        )
    }

    /// The Opus dense bf16 GEMMs ([`Self::gemm_oq4_bf16_hipblaslt`] and its
    /// Oq8 / trellis twins) for one or more weights reading the SAME unrotated
    /// f32 activation `x[n][k]`: rotated and narrowed to bf16 in one launch for
    /// all of them (per weight it was a rotation and a conversion each).
    /// `ws`: `(weight, dtype, y, m)` with dtype Oq4G256, Oq8G256 or Qtip4G256
    /// (bit-identical to the per-weight calls), or ALL OqCompactG128 (the
    /// FWHT-128 frame; those had no bf16 form, only W4A8). Callers gate on the
    /// routes. A `y` typed `DType::BF16` receives the bf16 product itself (no
    /// widening pass), for a reader that takes bf16. An `x` typed `DType::BF16`
    /// is taken as already rotated (FWHT-256 only) and narrowed; one typed
    /// `DType::F16` likewise, for the `opus_f16` operands. Either has rows
    /// `k + x_pad(k)` apart.
    pub fn gemm_opus_bf16_hipblaslt_shared_x(
        &mut self,
        x: &GpuTensor,
        ws: &[(&GpuTensor, DType, &GpuTensor, usize)],
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let g128 = ws.iter().filter(|w| w.1 == DType::OqCompactG128).count();
        if g128 != 0 && (g128 != ws.len() || matches!(x.dtype, DType::BF16 | DType::F16)) {
            return Err(hip_bridge::HipError::new(
                0,
                "gemm_opus_bf16_hipblaslt_shared_x: FWHT-128 and FWHT-256 weights share no rotation",
            ));
        }
        // `opus_f16`: f16 operands and products for Oq4 weights, widened.
        let pre = matches!(x.dtype, DType::BF16 | DType::F16);
        let f16 = self.opus_f16
            && x.dtype != DType::BF16
            && ws.iter().all(|w| {
                w.1 == DType::Oq4G256
                    && w.2.dtype == DType::F32
                    && self.hipblaslt.as_ref().is_some_and(|lt| {
                        lt.has_algo(true, false, w.3, n, k, HipDataType::F16, HipDataType::F16)
                    })
            });
        // A BF16-typed `x` is the activation already in the FWHT-256 frame,
        // narrowed (a kernel that produced it rotated as it wrote).
        let pad = x_pad(k) as usize;
        if x.dtype == DType::F16 && !f16 {
            return Err(hip_bridge::HipError::new(
                0,
                "gemm_opus_bf16_hipblaslt_shared_x: an f16 x needs the opus_f16 route",
            ));
        }
        let x16 = if pre {
            x.buf.as_ptr()
        } else {
            let x16 = Self::grow_scratch(
                &mut self.hblt_x_bf16,
                &mut self.hblt_x_bytes,
                n * (k + pad) * 2,
                &self.hip,
            )?;
            self.hblt_x_key = None;
            self.hblt_x_fresh = None;
            let group = if g128 != 0 { 128 } else { 256 };
            self.rotate_x_mq_narrow_pad(x, x16, k, n, group, f16, pad)?;
            x16
        };
        let x16 = (x16 as *const c_void, k + pad);
        if f16 {
            for &(w, _, y, m) in ws {
                let w16 = self.hblt_w16(w.buf.as_ptr(), OpusBf16::Oq4F16, m, k)?;
                let y16 = Self::grow_scratch(
                    &mut self.hblt_y_bf16,
                    &mut self.hblt_y_bytes,
                    n * m * 2,
                    &self.hip,
                )?;
                self.hblt_matmul(m, n, k, w16, x16, y16, HipDataType::F16)?;
                self.hblt_store_f16_f32(y16, y, n * m)?;
            }
            return Ok(());
        }
        for &(w, dtype, y, m) in ws {
            let fmt = match dtype {
                DType::Oq4G256 => OpusBf16::Oq4,
                DType::Oq8G256 => OpusBf16::Oq8,
                DType::Qtip4G256 => OpusBf16::Qtip4,
                DType::OqCompactG128 => OpusBf16::Compact128(w.byte_size() / (m * (k / 128))),
                other => {
                    return Err(hip_bridge::HipError::new(
                        0,
                        &format!("gemm_opus_bf16_hipblaslt_shared_x: {other:?} is not Opus dense"),
                    ))
                }
            };
            self.gemm_opus_bf16_hipblaslt_x(w, fmt, Bf16Act::Raw(x16), (y, m), m, k, n)?;
        }
        Ok(())
    }

    /// `y[n,m] = x[n,k] . w[m,k]^T` for a plain bf16 weight and f32 in and out.
    /// Callers gate on [`Self::opus_dense_bf16_route`].
    pub fn gemm_bf16_hipblaslt(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let x16 = self.hblt_x16(x.buf.as_ptr(), n, k, None)?;
        let y16 = Self::grow_scratch(
            &mut self.hblt_y_bf16,
            &mut self.hblt_y_bytes,
            n * m * 2,
            &self.hip,
        )?;
        // Not straight to f32: hipBLASLt's solution for that takes 16 ms where
        // this takes 3 (8192 x 2048, 2.7K rows).
        self.hblt_matmul(m, n, k, (w.buf.as_ptr(), k), x16, y16, HipDataType::Bf16)?;
        self.hblt_store_f32(y16, y, n * m, false)
    }

    /// [`Self::gemm_bf16_hipblaslt`] plus a per-output bias (`[m]` f32), added
    /// while the bf16 result is widened.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_hipblaslt_bias(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        bias: *const c_void,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let x16 = self.hblt_x16(x.buf.as_ptr(), n, k, None)?;
        let y16 = Self::grow_scratch(
            &mut self.hblt_y_bf16,
            &mut self.hblt_y_bytes,
            n * m * 2,
            &self.hip,
        )?;
        self.hblt_matmul(m, n, k, (w.buf.as_ptr(), k), x16, y16, HipDataType::Bf16)?;
        self.ensure_kernel(
            HBLT_MODULE,
            kernels::OQ_COMPACT_DEQUANT_BF16_SRC,
            "bf16_to_f32_store_bias",
        )?;
        let (t, yp, mi) = ((n * m) as u64, y.buf.as_ptr(), m as i32);
        self.launch_kernargs(
            "bf16_to_f32_store_bias",
            [(n * m).div_ceil(2048) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr y16, ptr yp, u64 t, ptr bias, i32 mi],
        )
    }

    /// DFlash drafter plain Opus blocks (`block_stride` 130 = int4, 258 = int8)
    /// times an f32 activation through hipBLASLt bf16 (prefill widths: the
    /// drafter's pass over the whole context). Callers gate on
    /// [`Self::oq_compact_bf16_route`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_dflash_plain_bf16_hipblaslt(
        &mut self,
        w: &GpuTensor,
        block_stride: usize,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        self.gemm_opus_bf16_hipblaslt(w, OpusBf16::DflashPlain(block_stride), x, y, m, k, n)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_opus_bf16_hipblaslt(
        &mut self,
        w: &GpuTensor,
        fmt: OpusBf16,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        self.gemm_opus_bf16_hipblaslt_x(w, fmt, Bf16Act::Shared(x_rot, None), (y, m), m, k, n)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_opus_bf16_hipblaslt_x(
        &mut self,
        w: &GpuTensor,
        fmt: OpusBf16,
        x: Bf16Act<'_>,
        // The product and, when it is bf16, its rows' stride.
        (y, yl): (&GpuTensor, usize),
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let x16 = match x {
            Bf16Act::Shared(x, generation) => {
                self.hblt_x16(x.buf.as_ptr() as *const c_void, n, k, generation)?
            }
            Bf16Act::Ready(x16) => (x16.buf.as_ptr() as *const c_void, k + x_pad(k) as usize),
            Bf16Act::Raw(x16) => x16,
        };
        // A bf16-typed `y` takes the product as hipBLASLt writes it; f32 gets
        // the widening pass.
        let narrow = y.dtype == DType::BF16;
        let y16 = if narrow {
            y.buf.as_ptr()
        } else {
            Self::grow_scratch(
                &mut self.hblt_y_bf16,
                &mut self.hblt_y_bytes,
                n * m * 2,
                &self.hip,
            )?
        };
        let w16 = self.hblt_w16(w.buf.as_ptr(), fmt, m, k)?;
        let yl = if narrow { yl } else { m };
        let bf = HipDataType::Bf16;
        self.hblt_matmul_io(m, n, k, w16, x16, (y16, yl), bf, bf)?;
        if narrow {
            return Ok(());
        }
        self.hblt_store_f32(y16, y, n * m, false)
    }

    /// `y[N,M] (+)= x_rot[N,K] . W[M,K]^T` with W compact blocks. `x_rot` f32,
    /// already FWHT-rotated (the same input the W4A8 path quantizes).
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
        self.settle_residual("", &[])?;
        // Weight first, so a converted activation is the cache-warm operand.
        let early = deq_early();
        let w16 = if early {
            self.hblt_dequant(w_blocks, m, k, block_stride)?
        } else {
            (std::ptr::null(), 0)
        };
        let x16 = self.hblt_x16(x_rot_ptr, n, k, act_gen)?;
        let w16 = if early {
            w16
        } else {
            self.hblt_dequant(w_blocks, m, k, block_stride)?
        };
        // A bf16-typed `y` takes the product as hipBLASLt writes it.
        if y.dtype == DType::BF16 && !accumulate {
            return self.hblt_matmul(m, n, k, w16, x16, y.buf.as_ptr(), HipDataType::Bf16);
        }
        let y16 = Self::grow_scratch(
            &mut self.hblt_y_bf16,
            &mut self.hblt_y_bytes,
            n * m * 2,
            &self.hip,
        )?;
        self.hblt_matmul(m, n, k, w16, x16, y16, HipDataType::Bf16)?;
        self.hblt_store_f32(y16, y, n * m, accumulate)
    }

    /// Dense-FFN gate+up on the bf16 route, kept in bf16 for the paired
    /// [`Self::oq_compact_swiglu_down_bf16`]: the f32 gate/up buffers are NOT
    /// written. Returns `false` (nothing done) when the route does not apply;
    /// the caller then runs its f32 path. Only call it when the same layer's
    /// down projection is compact and nothing else reads gate/up.
    #[allow(clippy::too_many_arguments)]
    pub fn oq_compact_gate_up_bf16(
        &mut self,
        w_gate: &GpuTensor,
        w_up: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
        bs_gate: usize,
        bs_up: usize,
    ) -> HipResult<bool> {
        self.hblt_swiglu_pending = None;
        if !swiglu_bf16_enabled() || !self.oq_compact_bf16_route(n, k) {
            return Ok(false);
        }
        self.bind_thread()?;
        let early = deq_early();
        let wg16 = if early {
            self.hblt_dequant(w_gate, m, k, bs_gate)?
        } else {
            (std::ptr::null(), 0)
        };
        let x16 = self.hblt_x16(x_rot.buf.as_ptr(), n, k, None)?;
        let wg16 = if early {
            wg16
        } else {
            self.hblt_dequant(w_gate, m, k, bs_gate)?
        };
        let gu = Self::grow_scratch(
            &mut self.hblt_gu_bf16,
            &mut self.hblt_gu_bytes,
            2 * n * m * 2,
            &self.hip,
        )?;
        let up16 = unsafe { (gu as *mut u8).add(n * m * 2) } as *mut c_void;
        self.hblt_matmul(m, n, k, wg16, x16, gu, HipDataType::Bf16)?;
        self.hblt_gemm_bf16(w_up, x16, up16, m, k, n, bs_up)?;
        self.hblt_swiglu_pending = Some(n);
        Ok(true)
    }

    /// `resid[N,M] += rotate(silu(gate) * up [/ awq]) . W_down^T` from the bf16
    /// gate/up left by [`Self::oq_compact_gate_up_bf16`]. Returns `false`
    /// (nothing done) when no bf16 pair for `n` rows is pending; the caller
    /// then runs its f32 SwiGLU + down. `k` = FFN dim, `m` = hidden dim.
    #[allow(clippy::too_many_arguments)]
    pub fn oq_compact_swiglu_down_bf16(
        &mut self,
        w_down: &GpuTensor,
        awq_scale: Option<&GpuTensor>,
        resid: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
        block_stride: usize,
    ) -> HipResult<bool> {
        if self.hblt_swiglu_pending.take() != Some(n) {
            return Ok(false);
        }
        self.bind_thread()?;
        self.ensure_mq_signs()?;
        self.ensure_kernel(
            HBLT_MODULE,
            kernels::OQ_COMPACT_DEQUANT_BF16_SRC,
            "silu_mul_rotate_bf16",
        )?;
        let w16_early = if deq_early() {
            Some(self.hblt_dequant(w_down, m, k, block_stride)?)
        } else {
            None
        };
        let gu = self.hblt_gu_bf16.as_ref().expect("pending pair").as_ptr();
        let up16 = unsafe { (gu as *mut u8).add(n * k * 2) } as *mut c_void;
        let pad = x_pad(k) as usize;
        let x16 = Self::grow_scratch(
            &mut self.hblt_x_bf16,
            &mut self.hblt_x_bytes,
            n * (k + pad) * 2,
            &self.hip,
        )?;
        self.hblt_x_key = None;
        self.hblt_x_fresh = None;
        let s1 = self.mq_signs1.as_ref().unwrap().buf.as_ptr();
        let s2 = self.mq_signs2.as_ref().unwrap().buf.as_ptr();
        let awq = awq_scale.map_or(std::ptr::null_mut(), |a| a.buf.as_ptr());
        let ki = k as i32;
        self.launch_kernargs(
            "silu_mul_rotate_bf16",
            [super::fwht_groups(k)?, n as u32, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr gu, ptr up16, ptr awq, ptr s1, ptr s2, ptr x16, i32 ki, i32 pad as i32],
        )?;
        let y16 = Self::grow_scratch(
            &mut self.hblt_y_bf16,
            &mut self.hblt_y_bytes,
            n * m * 2,
            &self.hip,
        )?;
        let x16 = (x16 as *const c_void, k + pad);
        match w16_early {
            Some(w16) => self.hblt_matmul(m, n, k, w16, x16, y16, HipDataType::Bf16)?,
            None => self.hblt_gemm_bf16(w_down, x16, y16, m, k, n, block_stride)?,
        }
        self.hblt_store_f32(y16, resid, n * m, true)?;
        Ok(true)
    }
}

/// An f32 activation to convert, or one already in bf16.
enum Bf16Act<'a> {
    /// Converted once per activation generation (`Some`): projections of one input.
    Shared(&'a GpuTensor, Option<u64>),
    Ready(&'a GpuTensor),
    /// bf16 rows and their stride.
    Raw((*const c_void, usize)),
}

/// Weight formats [`Gpu::gemm_opus_bf16_hipblaslt`] expands to bf16.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum OpusBf16 {
    Oq4,
    /// Oq4G256, to f16.
    Oq4F16,
    /// `Qtip4G256` trellis (1MAD), 132 B per 256-group.
    Qtip4,
    Oq8,
    /// DFlash drafter plain blocks with this byte stride (130 or 258).
    DflashPlain(usize),
    /// `OqCompactG128` with this block stride (64 nibble bytes + side record).
    Compact128(usize),
    /// `OqCompact` (G256) with this block stride.
    Compact256(usize),
    /// Q8_0, to f16 (unpadded rows).
    Q8_0F16,
}

/// A weight the route expands: pointer, format, rows, columns.
pub(super) type HbltWeight = (*mut c_void, OpusBf16, usize, usize);

/// Elements between the starts of an expanded weight's rows. At the packed
/// `k` the rows a tile reads start a multiple of 4 KiB apart and collide in
/// the caches: 8192 x 2048 at 2.7K rows, 2.9 -> 2.5 ms.
fn w_stride(fmt: OpusBf16, k: usize) -> usize {
    match fmt {
        OpusBf16::DflashPlain(_) | OpusBf16::Q8_0F16 => k,
        _ if k < 1024 => k,
        _ => k + w_pad(),
    }
}

/// `HIPFIRE_HBLT_WPAD` (default 64): [`w_stride`]'s spare elements.
fn w_pad() -> usize {
    static PAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAD.get_or_init(|| {
        std::env::var("HIPFIRE_HBLT_WPAD")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64)
    })
}

/// Bytes of a weight expanded.
fn w_bytes(&(_, fmt, m, k): &HbltWeight) -> usize {
    m * w_stride(fmt, k) * 2
}

/// Spare elements after each row of a bf16 activation `k` wide, as [`w_stride`]
/// has for a weight. `HIPFIRE_HBLT_XPAD` (default 64).
pub(super) fn x_pad(k: usize) -> i32 {
    static PAD: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    if k < 1024 {
        return 0;
    }
    *PAD.get_or_init(|| {
        std::env::var("HIPFIRE_HBLT_XPAD")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64)
    })
}

/// Smallest bf16 expansion [`Gpu::hblt_keep_next`] keeps; below it the weight
/// is expanded at every use. `HIPFIRE_HBLT_KEEP_MIN_MB` (debug override).
fn keep_min() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("HIPFIRE_HBLT_KEEP_MIN_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(0, |mb| mb << 20)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bf16 product lands in a packed `[n, m]` buffer: LLM prefill writes
    /// into `bf16_view`s that the next kernel reads packed. Padding these rows
    /// (M >= 1024) once fed Qwen4 garbage for every long prompt.
    #[test]
    fn bf16_product_rows_are_packed() {
        let Ok(mut gpu) = Gpu::init() else { return };
        let (m, k, n) = (2048, 512, 256);
        if !gpu.opus_dense_bf16_route(n, k) {
            return;
        }
        // Oq8G256 weight of ones: int8 codes, then one f32 scale per group.
        let mut w = vec![1u8; m * k];
        w.extend((0..m * k / 256).flat_map(|_| 1.0f32.to_le_bytes()));
        let wt = gpu.alloc_tensor(&[w.len()], DType::Raw).unwrap();
        gpu.hip.memcpy_htod(&wt.buf, &w).unwrap();
        // Row r of x is r + 1, so row r of the product is k * (r + 1), exact.
        let bf16 = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
        let x: Vec<u8> = (0..n)
            .flat_map(|r| (0..k).flat_map(move |_| bf16((r + 1) as f32)))
            .collect();
        let xt = gpu.alloc_tensor(&[n, k], DType::BF16).unwrap();
        gpu.hip.memcpy_htod(&xt.buf, &x).unwrap();
        let yt = gpu.zeros(&[n * m], DType::BF16).unwrap();
        gpu.gemm_oq4_bf16x_hipblaslt(&wt, &xt, &yt, m, k, n, true)
            .unwrap();
        let mut y = vec![0u8; n * m * 2];
        gpu.hip.memcpy_dtoh(&mut y, &yt.buf).unwrap();
        for r in 0..n {
            for c in [0, m / 2, m - 1] {
                let i = 2 * (r * m + c);
                let v = f32::from_bits((u16::from_le_bytes([y[i], y[i + 1]]) as u32) << 16);
                assert_eq!(v, (k * (r + 1)) as f32, "row {r} col {c}");
            }
        }
    }
}
