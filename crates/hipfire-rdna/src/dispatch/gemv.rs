// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Decode-shape GEMV dispatch (all dtypes: f16/bf16/f32, hfq/mq/lloyd/oq/q8, Paro, MoE-scalar-indexed). Pure move (Phase 1 M5).

use super::{Gpu, GpuTensor};
use crate::kernels;
use hip_bridge::HipResult;

/// Output rows per workgroup for the indexed compact-MoE GEMVs. MUST match
/// `OQCM_ROWS_PER_BLOCK` / `OQCM_BLOCK_THREADS` in
/// `kernels/src/gemv_oq_compact_moe_indexed.hip` — the kernel derives its row
/// from `blockIdx.x * OQCM_ROWS_PER_BLOCK + threadIdx.x/32`, so a mismatch
/// silently computes the wrong rows rather than failing to launch.
const OQCM_ROWS_PER_BLOCK: usize = 8;
const OQCM_BLOCK_THREADS: u32 = (OQCM_ROWS_PER_BLOCK * 32) as u32;
use std::ffi::c_void;

impl Gpu {
    /// Q4_LUT GEMV: 4-bit with LDS codebook lookup. 48 bytes per 32 elements.
    pub fn gemv_q4lut(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv_q4lut", kernels::GEMV_Q4LUT_SRC, "gemv_q4lut")?;
        let func = &self.functions["gemv_q4lut"];

        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;

        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];

        // LDS: 8 codebooks × 16 entries × 2 bytes = 256 bytes
        let shared_mem = 256u32;
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [32, 1, 1],
                shared_mem,
                None,
                &mut params,
            )
        }
    }
    /// Wave-cooperative Q4 GEMV (Q4_F16_G32 format, 0.625 B/w). Shuffle-based nibble distribution.
    pub fn gemv_q4wave(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv_q4wave", kernels::GEMV_Q4WAVE_SRC, "gemv_q4wave")?;
        let func = &self.functions["gemv_q4wave"];
        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip
                .launch_kernel(func, [m as u32, 1, 1], [32, 1, 1], 0, None, &mut params)
        }
    }
    /// Q4-as-Q8 GEMV: 4-bit precision stored in Q8_0 format (1.0625 B/w). Gets Q8 occupancy.
    pub fn gemv_q4as8(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv_q4as8", kernels::GEMV_Q4AS8_SRC, "gemv_q4as8")?;
        let func = &self.functions["gemv_q4as8"];
        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip
                .launch_kernel(func, [m as u32, 1, 1], [32, 1, 1], 0, None, &mut params)
        }
    }
    /// y = A * x (matrix-vector multiply, A is [M, K], x is [K], y is [M])
    pub fn gemv_f32(&mut self, a: &GpuTensor, x: &GpuTensor, y: &GpuTensor) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv", kernels::GEMV_SRC, "gemv_f32")?;
        let func = &self.functions["gemv_f32"];

        let m = a.shape[0] as i32;
        let k = a.shape[1] as i32;
        let alpha = 1.0f32;
        let beta = 0.0f32;

        let mut a_ptr = a.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m;
        let mut k_val = k;
        let mut alpha_val = alpha;
        let mut beta_val = beta;

        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
            &mut alpha_val as *mut _ as *mut c_void,
            &mut beta_val as *mut _ as *mut c_void,
        ];

        // One block per row, up to 256 threads per block with a shared-memory
        // tree reduction. The reduction (`for s = blockDim/2; s>0; s>>=1`)
        // requires a POWER-OF-TWO blockDim, else it silently drops an element;
        // round up to the next pow2 (≤256). Threads with tid≥K contribute 0
        // (the strided sum loop guards `k < K`), so over-launching is safe.
        let block_size = (k as u32).min(256).next_power_of_two();
        let shared_mem = block_size * 4; // one float per thread
        let bytes = (m as usize) * (k as usize) * 4 + (k as usize) * 4 + (m as usize) * 4;
        let timer = crate::profile::begin_timer(&self.hip, "gemv", "gemv_f32", bytes);
        let result = unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        };
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// y = A_q4k * x (quantized matrix-vector multiply, A stored as Q4_K on GPU)
    /// a_raw: raw Q4_K bytes on GPU, x: F32 input, y: F32 output
    /// m: number of output rows, k: number of input columns (must be multiple of 256)
    pub fn gemv_q4k(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv_q4k", kernels::GEMV_Q4K_SRC, "gemv_q4k")?;
        let func = &self.functions["gemv_q4k"];

        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;

        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];

        let block_size = 32u32; // single warp — no shared memory needed
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [block_size, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// HFQ4-G128 GEMV: flat 4-bit with 128-weight groups.
    /// K must be multiple of 128.
    pub fn gemv_hfq4g128(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv_hfq4g128", kernels::GEMV_HFQ4G128_SRC, "gemv_hfq4g128")?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;

        let bytes = crate::profile::gemv_hfq4g128_bytes(m, k);
        let timer = crate::profile::begin_timer(&self.hip, "gemv", "gemv_hfq4g128", bytes);
        let result = self.launch_kernargs(
            "gemv_hfq4g128",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// PARO4-G128 GEMV: ParoQuant pair-rotated activation + W4 weights.
    /// K must be multiple of 128 and M must be a multiple of the AWQ pack size
    /// (8). Each block computes one packed output column (8 output rows).
    pub fn gemv_paro4g128(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(m % 8, 0, "PARO4G128 GEMV requires M multiple of 8, got {m}");
        assert_eq!(
            k % 128,
            0,
            "PARO4G128 GEMV requires K multiple of 128, got {k}"
        );
        self.ensure_kernel(
            "gemv_paro4g128",
            kernels::GEMV_PARO4G128_SRC,
            "gemv_paro4g128",
        )?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;

        let grid_x = (m / 8) as u32;
        let bytes = crate::profile::gemv_paro4g128_prerotated_bytes(m, k);
        let timer = crate::profile::begin_timer(&self.hip, "gemv", "gemv_paro4g128", bytes);
        let result = self.launch_kernargs(
            "gemv_paro4g128",
            [grid_x, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Residual PARO4-G128 GEMV: y += A(x) where x is pair-rotated per
    /// ParoQuant metadata. One block computes one AWQ packed output column.
    pub fn gemv_paro4g128_residual(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            m % 8,
            0,
            "PARO4G128 residual GEMV requires M multiple of 8, got {m}"
        );
        assert_eq!(
            k % 128,
            0,
            "PARO4G128 residual GEMV requires K multiple of 128, got {k}"
        );
        self.ensure_kernel(
            "gemv_paro4g128",
            kernels::GEMV_PARO4G128_SRC,
            "gemv_paro4g128_residual",
        )?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;

        let grid_x = (m / 8) as u32;
        let bytes = crate::profile::gemv_paro4g128_prerotated_bytes(m, k) + m * 4;
        let timer =
            crate::profile::begin_timer(&self.hip, "gemv", "gemv_paro4g128_residual", bytes);
        let result = self.launch_kernargs(
            "gemv_paro4g128_residual",
            [grid_x, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// PARO4-G128 fused SwiGLU down projection: y += W * (silu(gate) * up).
    /// Saves the standalone `silu_mul_f32` launch and ffn_hidden global write/read.
    pub fn gemv_paro4g128_swiglu_residual(
        &mut self,
        a_raw: &GpuTensor,
        gate: &GpuTensor,
        up: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            m % 8,
            0,
            "PARO4G128 SwiGLU residual GEMV requires M multiple of 8, got {m}"
        );
        assert_eq!(
            k % 128,
            0,
            "PARO4G128 SwiGLU residual GEMV requires K multiple of 128, got {k}"
        );
        self.ensure_kernel(
            "gemv_paro4g128",
            kernels::GEMV_PARO4G128_SRC,
            "gemv_paro4g128_swiglu_residual",
        )?;

        let a_ptr = a_raw.buf.as_ptr();
        let gate_ptr = gate.buf.as_ptr();
        let up_ptr = up.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;

        let grid_x = (m / 8) as u32;
        let bytes = crate::profile::gemv_paro4g128_prerotated_bytes(m, k) + k * 4 + m * 4;
        let timer =
            crate::profile::begin_timer(&self.hip, "gemv", "gemv_paro4g128_swiglu_residual", bytes);
        let result = self.launch_kernargs(
            "gemv_paro4g128_swiglu_residual",
            [grid_x, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr gate_ptr, ptr up_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// PARO4-G128T direct GEMV for tiny-M projections. This keeps the Paro
    /// rotation inside the GEMV block instead of materializing x_rot globally.
    pub fn gemv_paro4g128t_direct(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            m % 8,
            0,
            "PARO4G128T direct GEMV requires M multiple of 8, got {m}"
        );
        assert_eq!(
            k % 128,
            0,
            "PARO4G128T direct GEMV requires K multiple of 128, got {k}"
        );
        self.ensure_kernel(
            "gemv_paro4g128",
            kernels::GEMV_PARO4G128_SRC,
            "gemv_paro4g128t_direct",
        )?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;

        let grid_x = (m / 8) as u32;
        let bytes = crate::profile::gemv_paro4g128_prerotated_bytes(m, k);
        let timer = crate::profile::begin_timer(&self.hip, "gemv", "gemv_paro4g128t_direct", bytes);
        let result = self.launch_kernargs(
            "gemv_paro4g128t_direct",
            [grid_x, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Residual PARO4-G128T direct GEMV for tiny-M projections.
    pub fn gemv_paro4g128t_direct_residual(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            m % 8,
            0,
            "PARO4G128T direct residual GEMV requires M multiple of 8, got {m}"
        );
        assert_eq!(
            k % 128,
            0,
            "PARO4G128T direct residual GEMV requires K multiple of 128, got {k}"
        );
        self.ensure_kernel(
            "gemv_paro4g128",
            kernels::GEMV_PARO4G128_SRC,
            "gemv_paro4g128t_direct_residual",
        )?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;

        let grid_x = (m / 8) as u32;
        let bytes = crate::profile::gemv_paro4g128_prerotated_bytes(m, k) + m * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_paro4g128t_direct_residual",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_paro4g128t_direct_residual",
            [grid_x, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// PARO4-G128 GEMV over an already materialized Paro-rotated activation.
    pub fn gemv_paro4g128_prerotated(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            m % 8,
            0,
            "PARO4G128 prerotated GEMV requires M multiple of 8, got {m}"
        );
        assert_eq!(
            k % 128,
            0,
            "PARO4G128 prerotated GEMV requires K multiple of 128, got {k}"
        );
        self.ensure_kernel(
            "gemv_paro4g128",
            kernels::GEMV_PARO4G128_SRC,
            "gemv_paro4g128_prerotated",
        )?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x_rot.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;

        let grid_x = (m / 8) as u32;
        let bytes = crate::profile::gemv_paro4g128_prerotated_bytes(m, k);
        let timer =
            crate::profile::begin_timer(&self.hip, "gemv", "gemv_paro4g128_prerotated", bytes);
        let result = self.launch_kernargs(
            "gemv_paro4g128_prerotated",
            [grid_x, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Residual PARO4-G128 GEMV over an already materialized Paro-rotated
    /// activation.
    pub fn gemv_paro4g128_prerotated_residual(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            m % 8,
            0,
            "PARO4G128 prerotated residual GEMV requires M multiple of 8, got {m}"
        );
        assert_eq!(
            k % 128,
            0,
            "PARO4G128 prerotated residual GEMV requires K multiple of 128, got {k}"
        );
        self.ensure_kernel(
            "gemv_paro4g128",
            kernels::GEMV_PARO4G128_SRC,
            "gemv_paro4g128_prerotated_residual",
        )?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x_rot.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;

        let grid_x = (m / 8) as u32;
        let bytes = crate::profile::gemv_paro4g128_prerotated_bytes(m, k) + m * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_paro4g128_prerotated_residual",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_paro4g128_prerotated_residual",
            [grid_x, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// PARO4-G128T GEMV over an already materialized Paro-rotated activation.
    /// The payload stores qweight as [M/8, K], making the inner-loop reads
    /// contiguous for the GEMV access pattern.
    pub fn gemv_paro4g128t_prerotated(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            m % 8,
            0,
            "PARO4G128T prerotated GEMV requires M multiple of 8, got {m}"
        );
        assert_eq!(
            k % 128,
            0,
            "PARO4G128T prerotated GEMV requires K multiple of 128, got {k}"
        );
        self.ensure_kernel(
            "gemv_paro4g128",
            kernels::GEMV_PARO4G128_SRC,
            "gemv_paro4g128t_prerotated",
        )?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x_rot.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;

        let grid_x = (m / 8) as u32;
        let bytes = crate::profile::gemv_paro4g128_prerotated_bytes(m, k);
        let timer =
            crate::profile::begin_timer(&self.hip, "gemv", "gemv_paro4g128t_prerotated", bytes);
        let result = self.launch_kernargs(
            "gemv_paro4g128t_prerotated",
            [grid_x, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Residual PARO4-G128T GEMV over an already materialized Paro-rotated
    /// activation.
    pub fn gemv_paro4g128t_prerotated_residual(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            m % 8,
            0,
            "PARO4G128T prerotated residual GEMV requires M multiple of 8, got {m}"
        );
        assert_eq!(
            k % 128,
            0,
            "PARO4G128T prerotated residual GEMV requires K multiple of 128, got {k}"
        );
        self.ensure_kernel(
            "gemv_paro4g128",
            kernels::GEMV_PARO4G128_SRC,
            "gemv_paro4g128t_prerotated_residual",
        )?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x_rot.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;

        let grid_x = (m / 8) as u32;
        let bytes = crate::profile::gemv_paro4g128_prerotated_bytes(m, k) + m * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_paro4g128t_prerotated_residual",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_paro4g128t_prerotated_residual",
            [grid_x, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// PARO4-G128T prerotated GEMV with four output lanes per block. This
    /// duplicates qweight reads relative to the 8-lane pack but lowers
    /// accumulator/register pressure for empirical Atlas testing.
    pub fn gemv_paro4g128t_prerotated_pack4(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            m % 8,
            0,
            "PARO4G128T pack4 GEMV requires M multiple of 8, got {m}"
        );
        assert_eq!(
            k % 128,
            0,
            "PARO4G128T pack4 GEMV requires K multiple of 128, got {k}"
        );
        self.ensure_kernel(
            "gemv_paro4g128",
            kernels::GEMV_PARO4G128_SRC,
            "gemv_paro4g128t_prerotated_pack4",
        )?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x_rot.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let grid_x = (m / 4) as u32;
        let bytes = crate::profile::gemv_paro4g128_prerotated_bytes(m, k) * 2;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_paro4g128t_prerotated_pack4",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_paro4g128t_prerotated_pack4",
            [grid_x, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Residual PARO4-G128T pack4 prerotated GEMV.
    pub fn gemv_paro4g128t_prerotated_residual_pack4(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            m % 8,
            0,
            "PARO4G128T pack4 residual GEMV requires M multiple of 8, got {m}"
        );
        assert_eq!(
            k % 128,
            0,
            "PARO4G128T pack4 residual GEMV requires K multiple of 128, got {k}"
        );
        self.ensure_kernel(
            "gemv_paro4g128",
            kernels::GEMV_PARO4G128_SRC,
            "gemv_paro4g128t_prerotated_residual_pack4",
        )?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x_rot.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let grid_x = (m / 4) as u32;
        let bytes = crate::profile::gemv_paro4g128_prerotated_bytes(m, k) * 2 + m * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_paro4g128t_prerotated_residual_pack4",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_paro4g128t_prerotated_residual_pack4",
            [grid_x, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// PARO4-G128T prerotated GEMV with two output lanes per block. This is
    /// an Atlas probe for whether lower accumulator pressure beats duplicate
    /// qweight traffic on the residual/down hot path.
    pub fn gemv_paro4g128t_prerotated_pack2(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            m % 8,
            0,
            "PARO4G128T pack2 GEMV requires M multiple of 8, got {m}"
        );
        assert_eq!(
            k % 128,
            0,
            "PARO4G128T pack2 GEMV requires K multiple of 128, got {k}"
        );
        self.ensure_kernel(
            "gemv_paro4g128",
            kernels::GEMV_PARO4G128_SRC,
            "gemv_paro4g128t_prerotated_pack2",
        )?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x_rot.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let grid_x = (m / 2) as u32;
        let bytes = crate::profile::gemv_paro4g128_prerotated_bytes(m, k) * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_paro4g128t_prerotated_pack2",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_paro4g128t_prerotated_pack2",
            [grid_x, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Residual PARO4-G128T pack2 prerotated GEMV.
    pub fn gemv_paro4g128t_prerotated_residual_pack2(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            m % 8,
            0,
            "PARO4G128T pack2 residual GEMV requires M multiple of 8, got {m}"
        );
        assert_eq!(
            k % 128,
            0,
            "PARO4G128T pack2 residual GEMV requires K multiple of 128, got {k}"
        );
        self.ensure_kernel(
            "gemv_paro4g128",
            kernels::GEMV_PARO4G128_SRC,
            "gemv_paro4g128t_prerotated_residual_pack2",
        )?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x_rot.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let grid_x = (m / 2) as u32;
        let bytes = crate::profile::gemv_paro4g128_prerotated_bytes(m, k) * 4 + m * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_paro4g128t_prerotated_residual_pack2",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_paro4g128t_prerotated_residual_pack2",
            [grid_x, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// PARO4-G128T prerotated GEMV with one output lane per block.
    pub fn gemv_paro4g128t_prerotated_pack1(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            m % 8,
            0,
            "PARO4G128T pack1 GEMV requires M multiple of 8, got {m}"
        );
        assert_eq!(
            k % 128,
            0,
            "PARO4G128T pack1 GEMV requires K multiple of 128, got {k}"
        );
        self.ensure_kernel(
            "gemv_paro4g128",
            kernels::GEMV_PARO4G128_SRC,
            "gemv_paro4g128t_prerotated_pack1",
        )?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x_rot.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let bytes = crate::profile::gemv_paro4g128_prerotated_bytes(m, k) * 8;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_paro4g128t_prerotated_pack1",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_paro4g128t_prerotated_pack1",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Residual PARO4-G128T pack1 prerotated GEMV.
    pub fn gemv_paro4g128t_prerotated_residual_pack1(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            m % 8,
            0,
            "PARO4G128T pack1 residual GEMV requires M multiple of 8, got {m}"
        );
        assert_eq!(
            k % 128,
            0,
            "PARO4G128T pack1 residual GEMV requires K multiple of 128, got {k}"
        );
        self.ensure_kernel(
            "gemv_paro4g128",
            kernels::GEMV_PARO4G128_SRC,
            "gemv_paro4g128t_prerotated_residual_pack1",
        )?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x_rot.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let bytes = crate::profile::gemv_paro4g128_prerotated_bytes(m, k) * 8 + m * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_paro4g128t_prerotated_residual_pack1",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_paro4g128t_prerotated_residual_pack1",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// PARO4-G128 rotate-once wrapper used for env-gated runtime probes.
    pub fn gemv_paro4g128_with_prerotate(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — delegates to `paro4g128_rotate` which binds
        self.paro4g128_rotate(a_raw, x, x_rot, m, k)?;
        self.gemv_paro4g128_prerotated(a_raw, x_rot, y, m, k)
    }
    /// PARO4-G128 rotate-once residual wrapper used for env-gated runtime probes.
    pub fn gemv_paro4g128_residual_with_prerotate(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — delegates to `paro4g128_rotate` which binds
        self.paro4g128_rotate(a_raw, x, x_rot, m, k)?;
        self.gemv_paro4g128_prerotated_residual(a_raw, x_rot, y, m, k)
    }
    /// PARO4-G128 fused SwiGLU rotate-once down projection.
    pub fn gemv_paro4g128_swiglu_residual_with_prerotate(
        &mut self,
        a_raw: &GpuTensor,
        gate: &GpuTensor,
        up: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — delegates to `paro4g128_swiglu_rotate` which binds
        self.paro4g128_swiglu_rotate(a_raw, gate, up, x_rot, m, k)?;
        self.gemv_paro4g128_prerotated_residual(a_raw, x_rot, y, m, k)
    }
    /// PARO4-G128T rotate-once wrapper for engine-tiled qweight payloads.
    pub fn gemv_paro4g128t_with_prerotate(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — delegates to `paro4g128t_rotate` which binds
        self.paro4g128t_rotate(a_raw, x, x_rot, m, k)?;
        if std::env::var_os("HIPFIRE_PARO_PACK1").is_some() {
            return self.gemv_paro4g128t_prerotated_pack1(a_raw, x_rot, y, m, k);
        }
        if std::env::var_os("HIPFIRE_PARO_PACK2").is_some() {
            return self.gemv_paro4g128t_prerotated_pack2(a_raw, x_rot, y, m, k);
        }
        if std::env::var_os("HIPFIRE_PARO_PACK4").is_some() {
            return self.gemv_paro4g128t_prerotated_pack4(a_raw, x_rot, y, m, k);
        }
        self.gemv_paro4g128t_prerotated(a_raw, x_rot, y, m, k)
    }
    /// PARO4-G128T rotate-once residual wrapper for engine-tiled qweight payloads.
    pub fn gemv_paro4g128t_residual_with_prerotate(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — delegates to `paro4g128t_rotate` which binds
        self.paro4g128t_rotate(a_raw, x, x_rot, m, k)?;
        if std::env::var_os("HIPFIRE_PARO_PACK1").is_some() {
            return self.gemv_paro4g128t_prerotated_residual_pack1(a_raw, x_rot, y, m, k);
        }
        if std::env::var_os("HIPFIRE_PARO_PACK2").is_some() {
            return self.gemv_paro4g128t_prerotated_residual_pack2(a_raw, x_rot, y, m, k);
        }
        if std::env::var_os("HIPFIRE_PARO_PACK4").is_some() {
            return self.gemv_paro4g128t_prerotated_residual_pack4(a_raw, x_rot, y, m, k);
        }
        self.gemv_paro4g128t_prerotated_residual(a_raw, x_rot, y, m, k)
    }
    /// PARO4-G128T fused SwiGLU rotate-once down projection.
    pub fn gemv_paro4g128t_swiglu_residual_with_prerotate(
        &mut self,
        a_raw: &GpuTensor,
        gate: &GpuTensor,
        up: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — delegates to `paro4g128t_swiglu_rotate` which binds
        self.paro4g128t_swiglu_rotate(a_raw, gate, up, x_rot, m, k)?;
        if std::env::var_os("HIPFIRE_PARO_PACK1").is_some() {
            return self.gemv_paro4g128t_prerotated_residual_pack1(a_raw, x_rot, y, m, k);
        }
        if std::env::var_os("HIPFIRE_PARO_PACK2").is_some() {
            return self.gemv_paro4g128t_prerotated_residual_pack2(a_raw, x_rot, y, m, k);
        }
        if std::env::var_os("HIPFIRE_PARO_PACK4").is_some() {
            return self.gemv_paro4g128t_prerotated_residual_pack4(a_raw, x_rot, y, m, k);
        }
        self.gemv_paro4g128t_prerotated_residual(a_raw, x_rot, y, m, k)
    }
    /// HFQ2-G256 GEMV. K must be multiple of 256.
    pub fn gemv_hfq2g256(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv_hfq2g256", kernels::GEMV_HFQ2G256_SRC, "gemv_hfq2g256")?;
        let func = &self.functions["gemv_hfq2g256"];
        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// MQ2-Lloyd GEMV (2-bit + per-block 4-entry fp16 codebook). K must be a
    /// multiple of 256. Same launch shape as gemv_hfq2g256 — header is the
    /// only layout difference.
    pub fn gemv_mq2g256_lloyd(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_mq2g256_lloyd",
            kernels::GEMV_MQ2G256_LLOYD_SRC,
            "gemv_mq2g256_lloyd",
        )?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        self.launch_kernargs(
            "gemv_mq2g256_lloyd",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        )
    }
    /// MQ2-Lloyd GEMV with engine-side x rotation (matches `gemv_mq2g256_with_rotate`).
    pub fn gemv_mq2g256_lloyd_with_rotate(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — delegates to rotate_x_mq + gemv_mq2g256_lloyd, both of which bind.
        self.rotate_x_mq(x, x_rot, k)?;
        self.gemv_mq2g256_lloyd(a_raw, x_rot, y, m, k)
    }
    /// MQ3-Lloyd GEMV (3-bit + per-block 8-entry fp16 codebook). K must be a
    /// multiple of 256. gfx1100/1101/1102 use the K4-unrolled + LDS-codebook
    /// variant; other archs fall back to the baseline switch-dispatch path.
    pub fn gemv_mq3g256_lloyd(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (src, module) =
            kernels::gemv_mq3g256_lloyd_for_arch(&self.arch_caps, self.flags.lloyd_force_baseline);
        self.ensure_kernel(module, src, "gemv_mq3g256_lloyd")?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let bytes = crate::profile::gemv_mq3g256_lloyd_bytes(m, k);
        let timer = crate::profile::begin_timer(&self.hip, "gemv", "gemv_mq3g256_lloyd", bytes);
        let result = self.launch_kernargs(
            "gemv_mq3g256_lloyd",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// MQ3-Lloyd GEMV with engine-side x rotation.
    pub fn gemv_mq3g256_lloyd_with_rotate(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — delegates to rotate_x_mq + gemv_mq3g256_lloyd, both of which bind.
        self.rotate_x_mq(x, x_rot, k)?;
        self.gemv_mq3g256_lloyd(a_raw, x_rot, y, m, k)
    }
    /// MQ4-Lloyd GEMV (4-bit + per-block 16-entry fp16 codebook). K must be a
    /// multiple of 256. gfx1100/1101/1102/1151 use the K4-unrolled + LDS-codebook
    /// variant (cooperative double-load for the 64-entry table). Other archs
    /// fall back to the chip-agnostic baseline switch-dispatch path.
    pub fn gemv_mq4g256_lloyd(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (src, module) =
            kernels::gemv_mq4g256_lloyd_for_arch(&self.arch_caps, self.flags.lloyd_force_baseline);
        self.ensure_kernel(module, src, "gemv_mq4g256_lloyd")?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let bytes = crate::profile::gemv_mq4g256_lloyd_bytes(m, k);
        let timer = crate::profile::begin_timer(&self.hip, "gemv", "gemv_mq4g256_lloyd", bytes);
        let result = self.launch_kernargs(
            "gemv_mq4g256_lloyd",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// MQ4-Lloyd GEMV with engine-side x rotation.
    pub fn gemv_mq4g256_lloyd_with_rotate(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — delegates to rotate_x_mq + gemv_mq4g256_lloyd.
        self.rotate_x_mq(x, x_rot, k)?;
        self.gemv_mq4g256_lloyd(a_raw, x_rot, y, m, k)
    }
    /// DIAGNOSTIC ONLY: K4 multi-accumulator MQ4-Lloyd GEMV. NOT for production.
    /// Used by examples/diag_mq4_lloyd_multiacc.rs to compare against the slow
    /// generic kernel on real model rows. See the kernel header for the
    /// open question this exists to investigate.
    pub fn gemv_mq4g256_lloyd_multiacc_diag(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_mq4g256_lloyd_multiacc_diag",
            kernels::GEMV_MQ4G256_LLOYD_MULTIACC_DIAG_GFX1100_SRC,
            "gemv_mq4g256_lloyd_multiacc_diag",
        )?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        self.launch_kernargs(
            "gemv_mq4g256_lloyd_multiacc_diag",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        )
    }
    /// MQ4-Lloyd GEMV with fused residual add: y[row] += A[row] · x. Mirrors
    /// gemv_mq3g256_lloyd_residual; same single-acc bug fix applies.
    pub fn gemv_mq4g256_lloyd_residual(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (src, module) = kernels::gemv_mq4g256_lloyd_residual_for_arch(
            &self.arch_caps,
            self.flags.lloyd_force_baseline,
        );
        self.ensure_kernel(module, src, "gemv_mq4g256_lloyd_residual")?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let bytes = crate::profile::gemv_mq4g256_lloyd_bytes(m, k);
        let timer =
            crate::profile::begin_timer(&self.hip, "gemv", "gemv_mq4g256_lloyd_residual", bytes);
        let result = self.launch_kernargs(
            "gemv_mq4g256_lloyd_residual",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// MQ4-Lloyd residual GEMV with engine-side x rotation.
    pub fn gemv_mq4g256_lloyd_residual_with_rotate(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.rotate_x_mq(x, x_rot, k)?;
        self.gemv_mq4g256_lloyd_residual(a_raw, x_rot, y, m, k)
    }
    /// MQ3-Lloyd GEMV with fused residual add: y[row] += A[row] · x. Used by
    /// `weight_gemv_residual` MQ3-Lloyd arm to eliminate the alloc + gemv +
    /// add_inplace_f32 + free fallback chain (saves ~4.4% of decode time on
    /// 9B Lloyd-MQ3, gfx1100, per the 2026-05-06 decode profile).
    pub fn gemv_mq3g256_lloyd_residual(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (src, module) = kernels::gemv_mq3g256_lloyd_residual_for_arch(
            &self.arch_caps,
            self.flags.lloyd_force_baseline,
        );
        self.ensure_kernel(module, src, "gemv_mq3g256_lloyd_residual")?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let bytes = crate::profile::gemv_mq3g256_lloyd_bytes(m, k);
        let timer =
            crate::profile::begin_timer(&self.hip, "gemv", "gemv_mq3g256_lloyd_residual", bytes);
        let result = self.launch_kernargs(
            "gemv_mq3g256_lloyd_residual",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// MQ3-Lloyd residual GEMV with engine-side x rotation.
    pub fn gemv_mq3g256_lloyd_residual_with_rotate(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — delegates to rotate_x_mq + gemv_mq3g256_lloyd_residual.
        self.rotate_x_mq(x, x_rot, k)?;
        self.gemv_mq3g256_lloyd_residual(a_raw, x_rot, y, m, k)
    }
    /// MagnumQuant GEMV: HFQ4-G256 against an ALREADY FWHT-rotated `x`.
    ///
    /// The kernel takes five parameters — `A, x_rot, y, M, K` — and does no
    /// rotation itself; rotate with `rotate_x_mq` first. It used to take the two
    /// FWHT sign tables and rotate internally, and this dispatch went on passing
    /// them after the kernel stopped accepting them. HIP takes the argument count
    /// from the code object, so `M` and `K` were bound from the low 32 bits of the
    /// two sign POINTERS instead of from `m`/`k`.
    pub fn gemv_mq4g256(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv_mq4g256", kernels::GEMV_MQ4G256_SRC, "gemv_mq4g256")?;
        let func = &self.functions["gemv_mq4g256"];
        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];
        // LDS for rotated x: 256 floats = 1024 bytes
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [32, 1, 1],
                1024,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// HFP4-G32 GEMV — RDNA-optimal FP4 (E2M1 + UE8M0 g32 + FP16 row scale).
    ///
    /// v1 correctness anchor: no WMMA, no FP8, no rotation. K must be a multiple of 256
    /// (the kernel's 4-accumulator + tail-by-g%4 outer loop assumes the 256-element
    /// "iter window" stride; v2 will lift this to k%32==0). See `kernels/src/gemv_hfp4g32.hip`
    /// and `docs/quant-formats/hfp4.md`.
    pub fn gemv_hfp4g32(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            k % 256 == 0,
            "gemv_hfp4g32 requires K%256==0 in v1, got K={}",
            k
        );
        // Shape-gated: FP8 dot4 only when M is large enough that it
        // actually wins (FFN shapes). At M < 4096 the fallback wins or
        // ties; uniform-FP8 was net-negative in 9B Qwen 3.5 decode.
        if self.arch_caps.has_wmma_w32_gfx12() && self.flags.fp8_wmma && m >= super::FP8_GEMV_MIN_M
        {
            return self.gemv_hfp4g32_fp8_gfx12(a_raw, x, y, m, k);
        }
        // gfx11 (RDNA3) v_dot2_f32_f16 trickle-down: replaces the
        // fallback's F32 mul+fma chain with one fdot2 per 2 elements.
        // No new scratch (reuses ensure_fp16_x), no cross-kernel
        // context cost like the FP8 path had. Default-on for gfx11.
        // Kill switch HIPFIRE_DOT2_GEMV=0 for A/B benching.
        if self.arch_caps.has_wmma_w32() && self.flags.dot2_gemv {
            return self.gemv_hfp4g32_dot2_gfx11(a_raw, x, y, m, k);
        }
        self.gemv_hfp4g32_fallback(a_raw, x, y, m, k)
    }
    /// Direct fallback entry point (F32 mul+fma chain). Useful for
    /// A/B benchmarking against the dot2/fp8 variants.
    pub fn gemv_hfp4g32_fallback(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (src, module) = kernels::gemv_hfp4g32_for_arch(&self.arch_caps);
        self.ensure_kernel(module, src, "gemv_hfp4g32")?;
        let func = &self.functions["gemv_hfp4g32"];
        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];
        // LDS: 16-entry FP16 LUT = 32 bytes.
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [32, 1, 1],
                32,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// MagnumQuant MQ4: rotate x once, then GEMV against rotated x.
    /// MQ4 weights are stored in HFQ4-G256 format with FWHT pre-applied, so the GEMV
    /// inner loop is identical to standard HFQ4 — we reuse the arch-tuned HFQ4 kernel.
    pub fn gemv_mq4g256_with_rotate(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.rotate_x_mq(x, x_rot, k)?;
        // MQ4 = FWHT-rotated HFQ4-G256. dot(rot(W), rot(x)) = dot(W, x).
        // Route through the arch-specific HFQ4 kernel (4x unroll on gfx1100, etc).
        self.gemv_hfq4g256(a_raw, x_rot, y, m, k)
    }
    /// MagnumQuant MQ4 with pre-rotated x. Skips the rotation step entirely —
    /// caller must have called `rotate_x_mq` into `x_rot` first.
    pub fn gemv_mq4g256_prerotated(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.gemv_hfq4g256(a_raw, x_rot, y, m, k)
    }
    /// MagnumQuant MQ4-G128 with pre-rotated x. Skips the rotation step entirely —
    /// caller must have called `rotate_x_mq_128` into `x_rot` first.
    pub fn gemv_mq4g128_prerotated(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.gemv_hfq4g128(a_raw, x_rot, y, m, k)
    }
    /// MFP4G32: rotate x once via FWHT, then HFP4G32 GEMV against rotated x.
    /// MFP4 weights are stored in HFP4G32 format (E2M1 + UE8M0 g32 + FP16 row scale)
    /// with the same 256-element FWHT pre-applied, so the GEMV inner loop is
    /// identical to standard HFP4 — we reuse `gemv_hfp4g32`.
    pub fn gemv_mfp4g32_with_rotate(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // Shape-gated FP8 routing (Option α empirical embodiment): only
        // when M ≥ super::FP8_GEMV_MIN_M does FP8 dot4 win measurably on this
        // path. Below threshold (e.g. wo M=2048), the FP8 fused-rotation
        // costs more than the dot4 ALU savings — keep the F32 fallback.
        if self.arch_caps.has_wmma_w32_gfx12() && self.flags.fp8_wmma && m >= super::FP8_GEMV_MIN_M
        {
            let x_fp8_ptr = self.rotate_x_mq_dual_fp8(x, x_rot, k)?;
            return self.gemv_hfp4g32_fp8_gfx12_with_fp8_ptr(a_raw, x_fp8_ptr, y, m, k);
        }
        self.rotate_x_mq(x, x_rot, k)?;
        self.gemv_hfp4g32(a_raw, x_rot, y, m, k)
    }
    /// MFP4G32 with pre-rotated x. Skips the rotation step entirely — caller must
    /// have called `rotate_x_mq` into `x_rot` first.
    pub fn gemv_mfp4g32_prerotated(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.gemv_hfp4g32(a_raw, x_rot, y, m, k)
    }
    /// MagnumQuant MQ3: rotate x once, then HFQ3-G256 GEMV against rotated x.
    /// MQ3 weights are stored in HFQ3-G256 format (104 B/group) with FWHT pre-applied,
    /// so the GEMV inner loop is identical to standard HFQ3.
    pub fn gemv_mq3g256_with_rotate(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.rotate_x_mq(x, x_rot, k)?;
        self.gemv_hfq3g256(a_raw, x_rot, y, m, k)
    }
    /// MagnumQuant MQ3 with pre-rotated x.
    pub fn gemv_mq3g256_prerotated(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.gemv_hfq3g256(a_raw, x_rot, y, m, k)
    }
    /// MagnumQuant MQ2: rotate x once, then HFQ2-G256 GEMV against rotated x.
    /// MQ2 weights are stored in HFQ2-G256 format (72 B/group) with FWHT pre-applied.
    pub fn gemv_mq2g256_with_rotate(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.rotate_x_mq(x, x_rot, k)?;
        self.gemv_hfq2g256(a_raw, x_rot, y, m, k)
    }
    /// MagnumQuant MQ2 with pre-rotated x.
    pub fn gemv_mq2g256_prerotated(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.gemv_hfq2g256(a_raw, x_rot, y, m, k)
    }
    /// MagnumQuant MQ6: rotate x via FWHT, then HFQ6 GEMV.
    pub fn gemv_mq6g256_with_rotate(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        x_rot: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.rotate_x_mq(x, x_rot, k)?;
        self.gemv_hfq6g256(a_raw, x_rot, y, m, k)
    }
    /// MagnumQuant MQ6 with pre-rotated x.
    pub fn gemv_mq6g256_prerotated(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.gemv_hfq6g256(a_raw, x_rot, y, m, k)
    }
    /// MQ8 dp4a GEMV using pre-rotated+quantized x. Caller must have called
    /// `rotate_quantize_x_mq8(x, k)` first — results use the internal `mq_x_q8`/`mq_x_scales`.
    pub fn gemv_mq8g256_prerotated(
        &mut self,
        a_raw: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv_mq8g256", kernels::GEMV_MQ8G256_SRC, "gemv_mq8g256")?;

        let xq_ptr = self.mq_x_q8.as_ref().unwrap().as_ptr();
        let xs_ptr = self.mq_x_scales.as_ref().unwrap().as_ptr();

        let func = &self.functions["gemv_mq8g256"];
        let mut ap = a_raw.buf.as_ptr();
        let mut xq = xq_ptr;
        let mut xs = xs_ptr;
        let mut yp = y.buf.as_ptr();
        let mut mv = m as i32;
        let mut kv = k as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut ap as *mut _ as *mut c_void,
            &mut xq as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut mv as *mut _ as *mut c_void,
            &mut kv as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// MagnumQuant MQ8: FWHT rotate + INT8 quantize x, then dp4a GEMV.
    pub fn gemv_mq8g256_with_rotate(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.rotate_quantize_x_mq8(x, k)?;
        self.gemv_mq8g256_prerotated(a_raw, y, m, k)
    }
    /// HFQ3-G256 GEMV. K must be multiple of 256.
    /// Per-arch dispatch: gfx1100/1101/1102 uses the K4-unrolled
    /// 4-accumulator variant. The default kernel was re-ported to match
    /// the same ordering so non-RDNA3 archs (gfx1010, gfx1030, gfx12,
    /// gfx9xx) produce byte-exact results against the RDNA3 baseline.
    /// Uses `launch_maybe_blob` for HIPFIRE_GRAPH=1 capture safety.
    pub fn gemv_hfq3g256(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (src, module) = kernels::gemv_hfq3g256_for_arch(&self.arch_caps);
        self.ensure_kernel(module, src, "gemv_hfq3g256")?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        self.launch_kernargs(
            "gemv_hfq3g256",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        )
    }
    /// HFQ3-G256 GEMV with fused residual add: y[row] += A[row] dot x.
    /// Used by `weight_gemv_residual` MQ3 arm to eliminate the
    /// alloc+gemv+add+free fallback chain (saves ~3 launches per residual).
    /// gfx1100 selects the K4-unrolled chip-specific variant (commit 0003103,
    /// 9B MQ3 decode 114 to 141 tok/s); other archs use the K4-ported default
    /// (re-port in 9fdba4d keeps non-RDNA3 archs byte-exact with the prior
    /// gemv + add_inplace path). Uses launch_maybe_blob for HIPFIRE_GRAPH=1
    /// capture safety.
    pub fn gemv_hfq3g256_residual(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (src, module) = kernels::gemv_hfq3g256_residual_for_arch(&self.arch_caps);
        self.ensure_kernel(module, src, "gemv_hfq3g256_residual")?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        self.launch_kernargs(
            "gemv_hfq3g256_residual",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        )
    }
    /// QTIP-3 GEMV (plain, y = W·x). Fused on-the-fly trellis decode via
    /// gemv_qtip3g256 (computed 1MAD codebook, zero LDS). x must be pre-FWHT-
    /// rotated by the caller (rotate_x_mq_for), same contract as MQ3/MQ4.
    pub fn gemv_qtip3g256(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_qtip3g256",
            kernels::GEMV_QTIP3G256_SRC,
            "gemv_qtip3g256",
        )?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        self.launch_kernargs(
            "gemv_qtip3g256",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        )
    }
    /// Batched QTIP-3 GEMM: `y[N,M] = A[M,K] · x[N,K]ᵀ`, decoding each weight
    /// once and reusing it across up to 32 activation columns per pass.
    ///
    /// `x` is `[n, K]` row-major and `y` is `[n, M]` row-major, matching
    /// `gemm_bf16l3_xf32`. Columns are processed in tiles of 32; the caller
    /// walks `col_base` in steps of 32 (`n_cols` is the size of the final,
    /// possibly short, tile). With `n_cols == 1` this is bit-identical to
    /// `gemv_qtip3g256` on that column -- which is what the parity example
    /// checks.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_qtip3g256(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        assert_eq!(
            k % 256,
            0,
            "gemm_qtip3g256 requires K % 256 == 0, got K={k}"
        );
        if n == 0 {
            return Ok(());
        }
        self.bind_thread()?;
        self.ensure_kernel(
            "gemm_qtip3g256",
            kernels::GEMM_QTIP3G256_SRC,
            "gemm_qtip3g256",
        )?;
        const NT: usize = 32; // must match QTIP3_NT in the kernel
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let (m_val, k_val, n_val) = (m as i32, k as i32, n as i32);
        let bytes = crate::profile::hfq4g256_weight_bytes(m, k);
        let timer = crate::profile::begin_timer(&self.hip, "gemm", "gemm_qtip3g256", bytes);
        let mut col = 0usize;
        let mut result = Ok(());
        while col < n {
            let cols = NT.min(n - col);
            let (cb, nc) = (col as i32, cols as i32);
            result = self.launch_kernargs(
                "gemm_qtip3g256",
                [m as u32, 1, 1],
                [32, 1, 1],
                0,
                &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val,
                           i32 n_val, i32 cb, i32 nc],
            );
            if result.is_err() {
                break;
            }
            col += cols;
        }
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Residual form of [`Self::gemm_qtip3g256`]: `y += A·x`, for projections
    /// that write straight back into the residual stream. Same decode, same
    /// tiling; only the store accumulates. `x` must be FWHT-rotated.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_qtip3g256_residual(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        assert_eq!(k % 256, 0, "gemm_qtip3g256_residual requires K % 256 == 0");
        if n == 0 {
            return Ok(());
        }
        self.bind_thread()?;
        self.ensure_kernel(
            "gemm_qtip3g256_residual",
            kernels::GEMM_QTIP3G256_SRC,
            "gemm_qtip3g256_residual",
        )?;
        const NT: usize = 32;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let (m_val, k_val, n_val) = (m as i32, k as i32, n as i32);
        let bytes = crate::profile::hfq4g256_weight_bytes(m, k);
        let timer =
            crate::profile::begin_timer(&self.hip, "gemm", "gemm_qtip3g256_residual", bytes);
        let mut col = 0usize;
        let mut result = Ok(());
        while col < n {
            let cols = NT.min(n - col);
            let (cb, nc) = (col as i32, cols as i32);
            result = self.launch_kernargs(
                "gemm_qtip3g256_residual",
                [m as u32, 1, 1],
                [32, 1, 1],
                0,
                &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val,
                           i32 n_val, i32 cb, i32 nc],
            );
            if result.is_err() {
                break;
            }
            col += cols;
        }
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// QTIP-3 GEMV with fused residual add (y += W·x). Same decode as
    /// `gemv_qtip3g256`; the kernel's final store accumulates.
    pub fn gemv_qtip3g256_residual(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_qtip3g256",
            kernels::GEMV_QTIP3G256_SRC,
            "gemv_qtip3g256_residual",
        )?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        self.launch_kernargs(
            "gemv_qtip3g256_residual",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        )
    }
    /// OBS error propagation: `residual[r, f] -= sum_c err[r, c] * L[f, c0+c]`
    /// for every `f >= c1`. `residual` is `[m, k]` f32 row-major and updated in
    /// place, so it can stay device-resident across every block of a tensor.
    #[allow(clippy::too_many_arguments)]
    pub fn qtip_obs_propagate(
        &mut self,
        residual: &GpuTensor,
        err: &GpuTensor,
        l: &GpuTensor,
        m: usize,
        k: usize,
        c0: usize,
        c1: usize,
    ) -> HipResult<()> {
        if c1 >= k {
            return Ok(());
        }
        self.bind_thread()?;
        self.ensure_kernel(
            "qtip_obs_propagate",
            kernels::QTIP_OBS_PROPAGATE_SRC,
            "qtip_obs_propagate",
        )?;
        let r_ptr = residual.buf.as_ptr();
        let e_ptr = err.buf.as_ptr();
        let l_ptr = l.buf.as_ptr();
        let (mi, ki, c0i, c1i) = (m as i32, k as i32, c0 as i32, c1 as i32);
        let cols = k - c1;
        let gx = cols.div_ceil(256) as u32;
        self.launch_kernargs(
            "qtip_obs_propagate",
            [gx, m as u32, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr r_ptr, ptr e_ptr, ptr l_ptr, i32 mi, i32 ki, i32 c0i, i32 c1i],
        )
    }
    /// Right-looking Cholesky trailing update: `A[i,j] -= sum_t L[i,j0+t]·L[j,j0+t]`
    /// over the LOWER triangle of the trailing submatrix. `a` is `[k, k]` f32
    /// row-major and updated in place.
    pub fn chol_syrk_trailing(
        &mut self,
        a: &GpuTensor,
        k: usize,
        j0: usize,
        jb: usize,
    ) -> HipResult<()> {
        let start = j0 + jb;
        if start >= k {
            return Ok(());
        }
        self.bind_thread()?;
        self.ensure_kernel(
            "chol_syrk_trailing",
            kernels::CHOL_SYRK_TRAILING_SRC,
            "chol_syrk_trailing",
        )?;
        let a_ptr = a.buf.as_ptr();
        let (ki, j0i, jbi) = (k as i32, j0 as i32, jb as i32);
        let n = k - start;
        let g = n.div_ceil(16) as u32;
        self.launch_kernargs(
            "chol_syrk_trailing",
            [g, g, 1],
            [16, 16, 1],
            0,
            &kernargs![ptr a_ptr, i32 ki, i32 j0i, i32 jbi],
        )
    }
    /// LDS-tiled trailing update: same math as [`Self::chol_syrk_trailing`],
    /// same f32 precision class, but each 64x64 output tile reads the panel rows
    /// once instead of once per element.
    ///
    /// The scalar kernel is bandwidth-starved (0.125 FLOP/byte); this is ~16.
    /// Results differ from the scalar version only by summation order.
    pub fn chol_syrk_trailing_tiled(
        &mut self,
        a: &GpuTensor,
        k: usize,
        j0: usize,
        jb: usize,
    ) -> HipResult<()> {
        let start = j0 + jb;
        if start >= k {
            return Ok(());
        }
        self.bind_thread()?;
        self.ensure_kernel(
            "chol_syrk_trailing_tiled",
            kernels::CHOL_SYRK_TRAILING_SRC,
            "chol_syrk_trailing_tiled",
        )?;
        let a_ptr = a.buf.as_ptr();
        let (ki, j0i, jbi) = (k as i32, j0 as i32, jb as i32);
        let n = k - start;
        // One block per 64x64 tile. Blocks strictly above the diagonal exit
        // immediately, which is cheaper than computing a triangular grid.
        let g = n.div_ceil(64) as u32;
        self.launch_kernargs(
            "chol_syrk_trailing_tiled",
            [g, g, 1],
            [16, 16, 1],
            0,
            &kernargs![ptr a_ptr, i32 ki, i32 j0i, i32 jbi],
        )
    }

    /// 128x128-tile variant: halves the panel re-read traffic against the
    /// 64x64 tile, at 64 accumulator VGPRs instead of 16.
    pub fn chol_syrk_trailing_tiled128(
        &mut self,
        a: &GpuTensor,
        k: usize,
        j0: usize,
        jb: usize,
    ) -> HipResult<()> {
        let start = j0 + jb;
        if start >= k {
            return Ok(());
        }
        self.bind_thread()?;
        self.ensure_kernel(
            "chol_syrk_trailing_tiled128",
            kernels::CHOL_SYRK_TRAILING_SRC,
            "chol_syrk_trailing_tiled128",
        )?;
        let a_ptr = a.buf.as_ptr();
        let (ki, j0i, jbi) = (k as i32, j0 as i32, jb as i32);
        let n = k - start;
        let g = n.div_ceil(128) as u32;
        self.launch_kernargs(
            "chol_syrk_trailing_tiled128",
            [g, g, 1],
            [16, 16, 1],
            0,
            &kernargs![ptr a_ptr, i32 ki, i32 j0i, i32 jbi],
        )
    }

    /// Gather the Cholesky panel (rows `j0..k`, cols `j0..j0+jb`) into a
    /// contiguous `[rows, jb]` buffer.
    pub fn chol_panel_gather(
        &mut self,
        a: &GpuTensor,
        out: &GpuTensor,
        k: usize,
        j0: usize,
        jb: usize,
        rows: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "chol_panel_gather",
            kernels::CHOL_SYRK_TRAILING_SRC,
            "chol_panel_gather",
        )?;
        let (a_ptr, o_ptr) = (a.buf.as_ptr(), out.buf.as_ptr());
        let (ki, j0i, jbi, ri) = (k as i32, j0 as i32, jb as i32, rows as i32);
        self.launch_kernargs(
            "chol_panel_gather",
            [jb.div_ceil(64) as u32, rows as u32, 1],
            [64, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr o_ptr, i32 ki, i32 j0i, i32 jbi, i32 ri],
        )
    }
    /// Scatter a factored panel back into the device matrix, lower triangle only.
    pub fn chol_panel_scatter(
        &mut self,
        a: &GpuTensor,
        src: &GpuTensor,
        k: usize,
        j0: usize,
        jb: usize,
        rows: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "chol_panel_scatter",
            kernels::CHOL_SYRK_TRAILING_SRC,
            "chol_panel_scatter",
        )?;
        let (a_ptr, s_ptr) = (a.buf.as_ptr(), src.buf.as_ptr());
        let (ki, j0i, jbi, ri) = (k as i32, j0 as i32, jb as i32, rows as i32);
        self.launch_kernargs(
            "chol_panel_scatter",
            [jb.div_ceil(64) as u32, rows as u32, 1],
            [64, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr s_ptr, i32 ki, i32 j0i, i32 jbi, i32 ri],
        )
    }
    /// Gather block `[c0, c0+256)` from a device-resident `[m, k]` residual into
    /// a contiguous `[m, 256]` buffer for the trellis encoder.
    pub fn qtip_gather_block(
        &mut self,
        residual: &GpuTensor,
        out: &GpuTensor,
        m: usize,
        k: usize,
        c0: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "qtip_gather_block",
            kernels::QTIP_OBS_PROPAGATE_SRC,
            "qtip_gather_block",
        )?;
        let r_ptr = residual.buf.as_ptr();
        let o_ptr = out.buf.as_ptr();
        let (mi, ki, c0i) = (m as i32, k as i32, c0 as i32);
        self.launch_kernargs(
            "qtip_gather_block",
            [m as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr r_ptr, ptr o_ptr, i32 mi, i32 ki, i32 c0i],
        )
    }
    /// QTIP-3 GEMV, 3INST codebook (`Qtip3G256I3`). Byte-identical contract to
    /// [`Self::gemv_qtip3g256`] — same layout, same pre-rotated x — decoded with
    /// the 3INST map instead of 1MAD.
    pub fn gemv_qtip3g256i3(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_qtip3g256i3",
            kernels::GEMV_QTIP3G256I3_SRC,
            "gemv_qtip3g256i3",
        )?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        self.launch_kernargs(
            "gemv_qtip3g256i3",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        )
    }
    /// QTIP-3 3INST GEMV with fused residual add (y += W·x).
    pub fn gemv_qtip3g256i3_residual(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_qtip3g256i3",
            kernels::GEMV_QTIP3G256I3_SRC,
            "gemv_qtip3g256i3_residual",
        )?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        self.launch_kernargs(
            "gemv_qtip3g256i3_residual",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        )
    }
    /// QTIP-4 GEMV (plain, y = W·x). The 4-bit sibling of `gemv_qtip3g256`:
    /// same computed 1MAD codebook / 12-bit trellis, 132 B/group nibble packing.
    /// x must be pre-FWHT-rotated by the caller (rotate_x_mq_for), same contract.
    pub fn gemv_qtip4g256(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.gemv_qtip4g256_launch(a_raw, x, y, m, k, false)
    }
    /// QTIP-4 GEMV with fused residual add (y += W·x). Same decode as
    /// `gemv_qtip4g256`; the kernel's final store accumulates.
    pub fn gemv_qtip4g256_residual(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.gemv_qtip4g256_launch(a_raw, x, y, m, k, true)
    }

    /// `y[r] = W . x[r]` for `nr <= GEMV_ROWS_MAX` rows of FWHT-rotated `x`
    /// (`[nr, k]`; y `[nr, m]`), decoding each trellis weight once for all rows.
    pub fn gemv_qtip4g256_rows(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        nr: usize,
    ) -> HipResult<()> {
        self.gemv_qtip4g256_rows_split(a_raw, x, y, None, m, k, nr)
            .map(|_| ())
    }

    /// [`Self::gemv_qtip4g256_rows`] over two weights concatenated by row:
    /// rows `m1..m` land in `y2` as their own `[nr][m - m1]` matrix (`split =
    /// Some((y2, m1))`). False, launching nothing, when only the kernel without
    /// a split output fits (one row, or rows past LDS).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_qtip4g256_rows_split(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        split: Option<(&GpuTensor, usize)>,
        m: usize,
        k: usize,
        nr: usize,
    ) -> HipResult<bool> {
        self.bind_thread()?;
        assert!(
            (1..=Self::GEMV_ROWS_MAX).contains(&nr),
            "qtip4 rows: nr {nr}"
        );
        // v2 (x rows staged as f16 in LDS, each symbol decoded once for all
        // rows); HIPFIRE_QTIP4_ROWS_V2=0 is the debug A/B. Rows of K that do
        // not fit LDS are staged in K chunks of kc (a multiple of 1024):
        // Flash-Next's GDN out_proj (K = 6144) fits only 3 rows whole.
        let fits = |kc: usize| (4096 + nr * (kc + kc / 4)) * 2 <= 65536;
        let kc = if fits(k) {
            k
        } else {
            (32768 - 4096) / nr * 4 / 5 / 1024 * 1024
        };
        let lds = (4096 + nr * (kc + kc / 4)) * 2;
        if nr >= 2 && kc >= 1024 && std::env::var("HIPFIRE_QTIP4_ROWS_V2").as_deref() != Ok("0") {
            const NAMES: [&str; 7] = [
                "gemv_qtip4g256_rows_v2_2",
                "gemv_qtip4g256_rows_v2_3",
                "gemv_qtip4g256_rows_v2_4",
                "gemv_qtip4g256_rows_v2_5",
                "gemv_qtip4g256_rows_v2_6",
                "gemv_qtip4g256_rows_v2_7",
                "gemv_qtip4g256_rows_v2_8",
            ];
            let f = NAMES[nr - 2];
            self.ensure_kernel("gemv_qtip4g256", kernels::GEMV_QTIP4G256_SRC, f)?;
            // One block per CU (bench_qtip4_rows_rpb, gfx1151): the grid is
            // small and LDS caps blocks per CU, so a fixed 128 rows per block
            // left a mostly empty last round (12288x2560 at 3 rows 141 us,
            // 99 at 320 rows per block; 10240 at 4 rows 119 -> 89).
            // HIPFIRE_QTIP4_ROWS_RPB overrides for A/Bs.
            static CUS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            // ponytail: first device's CU count; per-device if mixed GPUs ever share a process.
            let cus = *CUS.get_or_init(|| {
                let mp = self
                    .hip
                    .multiprocessor_count(self.device_id)
                    .unwrap_or(20)
                    .max(1) as u32;
                crate::profiler::hip_mp_count_to_cu_count(&self.arch, mp) as usize
            });
            let rpb: usize = std::env::var("HIPFIRE_QTIP4_ROWS_RPB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| m.div_ceil(cus).next_multiple_of(32));
            let (y2, m1) = split.unwrap_or((y, m));
            self.launch_kernargs(
                f,
                [m.div_ceil(rpb) as u32, 1, 1],
                [256, 1, 1],
                lds as u32,
                &kernargs![ptr a_raw.buf.as_ptr(), ptr x.buf.as_ptr(), ptr y.buf.as_ptr(),
                           i32 m as i32, i32 k as i32, i32 rpb as i32,
                           ptr y2.buf.as_ptr(), i32 m1 as i32, i32 kc as i32],
            )?;
            return Ok(true);
        }
        if split.is_some() {
            return Ok(false);
        }
        let func = "gemv_qtip4g256_lut_rows";
        self.ensure_kernel("gemv_qtip4g256", kernels::GEMV_QTIP4G256_SRC, func)?;
        self.launch_kernargs(
            func,
            [m.div_ceil(64) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr a_raw.buf.as_ptr(), ptr x.buf.as_ptr(), ptr y.buf.as_ptr(),
                       i32 m as i32, i32 k as i32, i32 nr as i32],
        )?;
        Ok(true)
    }

    /// The LDS-codebook kernels (`*_lut`, 64 rows per 256-thread block) by
    /// default; `HIPFIRE_QTIP4_LUT=0` is the debug A/B back to the hash decode.
    fn gemv_qtip4g256_launch(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        residual: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // v2: 128-bit loads + f16 LDS x/codebook; v3: v2 with 4 rows per wave;
        // 1: the f32 LUT kernel; 0: the hash decode. The env is debug A/B only.
        let ver = match std::env::var("HIPFIRE_QTIP4_LUT").as_deref() {
            Ok("0") => 0,
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            Ok("4") => 4,
            // v4 (one flat chunk list per wave) where its shape fits, cache-cold
            // gfx1151: 12288x2560 82 vs 124 us (v2), 10240x2560 70.5 vs 74,
            // 6144x2560 46.4 vs 48, 2560x5120 36.6 vs 38.9 (v3).
            _ if k == 2560 || k == 5120 || k == 2048 => 4,
            // v3 (4 rows per wave) wins from K=8192 (2560x8192: 62 vs 77 us)
            // and loses at K=2560 (10240x2560: 83 vs 75 us), cache-cold gfx1151.
            _ if k >= 8192 => 3,
            _ => 2,
        };
        // v2/v3 stage x in LDS as f16 next to the 8 KB codebook; past 24K
        // columns that no longer fits, so fall back to the f32-LUT kernel.
        let ver = if ver >= 2 && k > 24576 { 1 } else { ver };
        // v4: one flat chunk list per wave; needs 8 * ng * R == 32 * 5.
        let ng = k / 256;
        // K = 2048 (Qwen4-35B-A3B): 2 rows a wave, 16 rows a block. Cache-cold
        // gfx1151, v2 -> v4: 12288x2048 99 -> 66 us, 8192x2048 50.8 -> 47,
        // 4096x2048 30.4 -> 27.5 (1 row a wave ties; 4 and 32-64 rows a block
        // lose).
        if ver == 4 && ng == 8 {
            let func = if residual {
                "gemv_qtip4g256_v4_r2j4_residual"
            } else {
                "gemv_qtip4g256_v4_r2j4"
            };
            let rpb = 16;
            self.ensure_kernel("gemv_qtip4g256", kernels::GEMV_QTIP4G256_SRC, func)?;
            return self.launch_kernargs(
                func,
                [m.div_ceil(rpb) as u32, 1, 1],
                [256, 1, 1],
                ((4096 + k + k / 16) * 2) as u32,
                &kernargs![ptr a_raw.buf.as_ptr(), ptr x.buf.as_ptr(), ptr y.buf.as_ptr(),
                           i32 m as i32, i32 k as i32, i32 rpb as i32],
            );
        }
        if ver == 4 && (ng == 10 || ng == 20) {
            let func = match (ng, residual) {
                (10, false) => "gemv_qtip4g256_v4_r2j5",
                (10, true) => "gemv_qtip4g256_v4_r2j5_residual",
                (_, false) => "gemv_qtip4g256_v4_r1j5",
                (_, true) => "gemv_qtip4g256_v4_r1j5_residual",
            };
            // Rows per block: 16 balances 6144-12288 rows over the CUs at K=2560.
            let rpb = if ng == 10 { 16 } else { 64 };
            self.ensure_kernel("gemv_qtip4g256", kernels::GEMV_QTIP4G256_SRC, func)?;
            return self.launch_kernargs(
                func,
                [m.div_ceil(rpb) as u32, 1, 1],
                [256, 1, 1],
                ((4096 + k + k / 16) * 2) as u32,
                &kernargs![ptr a_raw.buf.as_ptr(), ptr x.buf.as_ptr(), ptr y.buf.as_ptr(),
                           i32 m as i32, i32 k as i32, i32 rpb as i32],
            );
        }
        let ver = ver.min(3);
        let func = match (ver, residual) {
            (3, false) => "gemv_qtip4g256_v3",
            (3, true) => "gemv_qtip4g256_v3_residual",
            (2, false) => "gemv_qtip4g256_v2",
            (2, true) => "gemv_qtip4g256_v2_residual",
            (1, false) => "gemv_qtip4g256_lut",
            (1, true) => "gemv_qtip4g256_lut_residual",
            (_, false) => "gemv_qtip4g256",
            (_, true) => "gemv_qtip4g256_residual",
        };
        self.ensure_kernel("gemv_qtip4g256", kernels::GEMV_QTIP4G256_SRC, func)?;
        let (grid, block, lds) = match ver {
            2 | 3 => (m.div_ceil(64) as u32, 256, ((4096 + k + k / 16) * 2) as u32),
            1 => (m.div_ceil(64) as u32, 256, 0),
            _ => (m as u32, 32, 0),
        };
        self.launch_kernargs(
            func,
            [grid, 1, 1],
            [block, 1, 1],
            lds,
            &kernargs![ptr a_raw.buf.as_ptr(), ptr x.buf.as_ptr(), ptr y.buf.as_ptr(),
                       i32 m as i32, i32 k as i32],
        )
    }
    /// QTIP trellis ENCODER (offline): full Viterbi over the 4096 states, one
    /// block per 256-group. `w` = FWHT-rotated weights [n_groups*256]; writes
    /// `symbols` [n_groups*256] u8, per-group RMS `scales` [n_groups], and uses
    /// `backptr` [n_groups*256*4096] u8 as transient predecessor scratch. The
    /// caller refines each group to the closed-form optimal scale after.
    pub fn qtip_viterbi_encode(
        &mut self,
        w: &GpuTensor,
        symbols: &GpuTensor,
        backptr: &GpuTensor,
        scales: &GpuTensor,
        n_groups: usize,
        bits: u32,
    ) -> HipResult<()> {
        self.qtip_viterbi_encode_cb(w, symbols, backptr, scales, n_groups, bits, false)
    }
    /// As [`Self::qtip_viterbi_encode`], but `use_3inst` selects the 3INST
    /// codebook encoder. The choice MUST match the codebook the artifact will be
    /// decoded with (Qtip3G256 = 1MAD, Qtip3G256I3 = 3INST) — the encoder picks
    /// symbols to minimise error against whichever it bakes.
    #[allow(clippy::too_many_arguments)]
    pub fn qtip_viterbi_encode_cb(
        &mut self,
        w: &GpuTensor,
        symbols: &GpuTensor,
        backptr: &GpuTensor,
        scales: &GpuTensor,
        n_groups: usize,
        bits: u32,
        use_3inst: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (key, src, entry) = if use_3inst {
            (
                "qtip_viterbi_encode_i3",
                kernels::QTIP_VITERBI_ENCODE_I3_SRC,
                "qtip_viterbi_encode_i3",
            )
        } else {
            (
                "qtip_viterbi_encode",
                kernels::QTIP_VITERBI_ENCODE_SRC,
                "qtip_viterbi_encode",
            )
        };
        self.ensure_kernel(key, src, entry)?;
        let w_ptr = w.buf.as_ptr();
        let sym_ptr = symbols.buf.as_ptr();
        let bp_ptr = backptr.buf.as_ptr();
        let sc_ptr = scales.buf.as_ptr();
        let ng = n_groups as i32;
        let b = bits as i32;
        self.launch_kernargs(
            entry,
            [n_groups as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr w_ptr, ptr sym_ptr, ptr bp_ptr, ptr sc_ptr, i32 ng, i32 b],
        )
    }
    /// MagnumQuant MQ3-G256 GEMV with fused residual add. The pre-rotation
    /// happens in a separate kernel via fused_silu_mul_mq_rotate or
    /// rotate_x_for_mq; this function just dispatches the underlying
    /// hfq3g256_residual against the already-rotated x.
    pub fn gemv_mq3g256_residual_prerotated(
        &mut self,
        a_raw: &GpuTensor,
        x_rot: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.gemv_hfq3g256_residual(a_raw, x_rot, y, m, k)
    }
    /// HFQ3-G128 GEMV. K must be multiple of 128. Finer granularity than G256.
    pub fn gemv_hfq3g128(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv_hfq3g128", kernels::GEMV_HFQ3G128_SRC, "gemv_hfq3g128")?;
        let func = &self.functions["gemv_hfq3g128"];
        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// HFQ2-G128 GEMV. K must be multiple of 128. Finer granularity than G256.
    pub fn gemv_hfq2g128(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv_hfq2g128", kernels::GEMV_HFQ2G128_SRC, "gemv_hfq2g128")?;
        let func = &self.functions["gemv_hfq2g128"];
        let mut ap = a_raw.buf.as_ptr();
        let mut xp = x.buf.as_ptr();
        let mut yp = y.buf.as_ptr();
        let mut mv = m as i32;
        let mut kv = k as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut ap as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut mv as *mut _ as *mut c_void,
            &mut kv as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// HFQ6-G256 GEMV with fused residual add: y[row] += A[row] . x.
    /// Same shape as gemv_hfq6g256; only the final write differs (+= vs =).
    /// Used for wo and w_down in HFQ6 / MQ6 forward paths so the
    /// add_inplace_f32 follow-up launch can be elided.
    pub fn gemv_hfq6g256_residual(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];

        // Wave64-native fast path (gfx906/908/94x): 2 rows per block, halves
        // grid.x. Mirrors the HFQ4 sibling at line ~5378. Plan §3.1.1 item 2
        // (gfx906-mq6-mq8-port.md v3.2.1 + v3.2.2). Byte-exact with the
        // wave32 base since each warp's 32-lane reduction stays in-warp.
        // ILP-prefetch variant gates on gemv_prefetch_enabled(arch) — default
        // on for gfx906 (Phase A.1b, mirror of HFQ4 +4.8% lever from `3ef127d`).
        if self.arch_caps.is_wave64_native() {
            let (kname, ksrc): (&str, &str) = if self.arch_caps.gemv_prefetch_enabled() {
                (
                    "gemv_hfq6g256_residual_wave64_prefetch",
                    kernels::GEMV_HFQ6G256_RESIDUAL_WAVE64_PREFETCH_SRC,
                )
            } else {
                (
                    "gemv_hfq6g256_residual_wave64",
                    kernels::GEMV_HFQ6G256_RESIDUAL_WAVE64_SRC,
                )
            };
            self.ensure_kernel(kname, ksrc, kname)?;
            let func = &self.functions[kname];
            let grid = ((m as u32) + 1) / 2;
            return unsafe {
                self.hip.launch_kernel(
                    func,
                    [grid, 1, 1],
                    [64, 1, 1],
                    0,
                    self.stream_ref(),
                    &mut params,
                )
            };
        }

        self.ensure_kernel(
            "gemv_hfq6g256_residual",
            kernels::GEMV_HFQ6G256_RESIDUAL_SRC,
            "gemv_hfq6g256_residual",
        )?;
        let func = &self.functions["gemv_hfq6g256_residual"];
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// HFQ6-G256 GEMV. K must be multiple of 256.
    pub fn gemv_hfq6g256(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv_hfq6g256", kernels::GEMV_HFQ6G256_SRC, "gemv_hfq6g256")?;
        let func = &self.functions["gemv_hfq6g256"];
        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// HFQ8-G256 GEMV. K must be multiple of 256.
    pub fn gemv_hfq8g256(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv_hfq8g256", kernels::GEMV_HFQ8G256_SRC, "gemv_hfq8g256")?;
        let func = &self.functions["gemv_hfq8g256"];
        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// HFQ4-G512 GEMV. K must be multiple of 512.
    pub fn gemv_hfq4g512(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv_hfq4g512", kernels::GEMV_HFQ4G512_SRC, "gemv_hfq4g512")?;
        let func = &self.functions["gemv_hfq4g512"];
        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// HFQ4-G1024 GEMV. K must be multiple of 1024.
    pub fn gemv_hfq4g1024(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_hfq4g1024",
            kernels::GEMV_HFQ4G1024_SRC,
            "gemv_hfq4g1024",
        )?;
        let func = &self.functions["gemv_hfq4g1024"];
        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// HFQ4-G256 GEMV: flat 4-bit with 256-weight groups. K must be multiple of 256.
    pub fn gemv_hfq4g256(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (hfq4g256_src, hfq4g256_module) =
            kernels::gemv_hfq4g256_for_arch(&self.arch_caps, self.flags.rdna2_variant);
        self.ensure_kernel(hfq4g256_module, hfq4g256_src, "gemv_hfq4g256")?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;

        // One kernarg list shared across the multirow / wide / narrow launch
        // arms below (only one arm runs per call).
        let args = kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val];

        // Multi-row GEMV: one warp computes R output rows, sharing x register
        // state across rows. Measured RDNA3/RDNA3.5 defaults stay at R=1;
        // override any arch with HIPFIRE_GEMV_ROWS in {1, 2, 4, 8}.
        //
        // See gemv_rows_default() for the measurement data that motivates
        // the per-arch defaults.
        let rdna3 = self.arch_caps.is_rdna3();
        let rows = self.arch_caps.gemv_rows_default();
        let use_multirow = rows > 1;

        // RDNA2 (gfx1030/1031): always use the arch-optimized narrow kernel.
        // Other non-RDNA3 archs: use wide kernel (2 rows/block) for large M.
        let use_wide =
            !use_multirow && m >= 64 && !(self.arch_caps.is_rdna2() || self.arch_caps.is_rdna3());

        let bytes = crate::profile::gemv_hfq4g256_bytes(m, k);
        let timer = crate::profile::begin_timer(&self.hip, "gemv", "gemv_hfq4g256", bytes);
        let result = if use_multirow {
            let (func_name, grid_div) = match rows {
                2 => ("gemv_hfq4g256_multirow_r2", 2u32),
                4 => ("gemv_hfq4g256_multirow_r4", 4u32),
                8 => ("gemv_hfq4g256_multirow_r8", 8u32),
                _ => unreachable!(),
            };
            let (mr_name, mr_src) = if rdna3 {
                (
                    "gemv_hfq4g256_multirow_rdna3",
                    kernels::GEMV_HFQ4G256_MULTIROW_GFX1100_SRC,
                )
            } else {
                (
                    "gemv_hfq4g256_multirow_default",
                    kernels::GEMV_HFQ4G256_MULTIROW_SRC,
                )
            };
            self.ensure_kernel(mr_name, mr_src, func_name)?;
            let grid = ((m as u32) + grid_div - 1) / grid_div;
            self.launch_kernargs(func_name, [grid, 1, 1], [32, 1, 1], 0, &args)
        } else if use_wide {
            self.ensure_kernel(
                "gemv_hfq4g256_wide",
                kernels::GEMV_HFQ4G256_WIDE_SRC,
                "gemv_hfq4g256_wide",
            )?;
            let grid = ((m + 1) / 2) as u32;
            self.launch_kernargs("gemv_hfq4g256_wide", [grid, 1, 1], [64, 1, 1], 0, &args)
        } else {
            self.launch_kernargs("gemv_hfq4g256", [m as u32, 1, 1], [32, 1, 1], 0, &args)
        };
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// HFQ4-G256 GEMV with fused residual add: y[row] += A[row] · x.
    /// Same math as `gemv_hfq4g256` but the final write accumulates into `y`
    /// instead of overwriting. Used for wo / w_down projections where the
    /// following step would have been `x += gemv_out` via add_inplace_f32.
    pub fn gemv_hfq4g256_residual(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (src, module) = kernels::gemv_hfq4g256_residual_for_arch(&self.arch_caps);
        self.ensure_kernel(module, src, "gemv_hfq4g256_residual")?;

        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;

        // CDNA3 wave64 fast path: 2 rows per block, halves grid.x. The base
        // kernel runs at half throughput on a wave64-native arch because
        // half the wave masks out per `__shfl_down`. Byte-exact with base.
        let cdna3 = self.arch_caps.is_wave64_native();

        // RDNA3 multi-row path. RDNA3/RDNA3.5 defaults to R=1 from measured
        // regressions; HIPFIRE_GEMV_ROWS can still opt into R=2/4/8.
        // Non-RDNA3 archs take the single-row residual path because only the
        // RDNA3 residual multi-row source exists.
        let rdna3 = self.arch_caps.is_rdna3();
        let rows = if rdna3 {
            self.arch_caps.gemv_rows_default()
        } else {
            1
        };
        let use_multirow = rdna3 && rows > 1;

        // Bandwidth: weight + x + y_read (for residual) + y_write.
        let bytes = crate::profile::gemv_hfq4g256_bytes(m, k) + m * 4;
        let timer = crate::profile::begin_timer(&self.hip, "gemv", "gemv_hfq4g256_residual", bytes);
        let result = if cdna3 {
            // gfx94x (CDNA3 / MI300X) takes the LDS-cached 8-rows-per-WG path
            // when enabled; gfx906/908 (or env override) keep wave64 base.
            if self.flags.gfx942_gemv_v3 {
                let kname = "gemv_hfq4g256_residual_v3_gfx942";
                self.ensure_kernel(kname, kernels::GEMV_HFQ4G256_RESIDUAL_V3_GFX942_SRC, kname)?;
                let grid = ((m as u32) + 7) / 8;
                self.launch_kernargs(
                    kname,
                    [grid, 1, 1],
                    [256, 1, 1],
                    0,
                    &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
                )
            } else if self.arch_caps.is_cdna3() && self.flags.gfx942_gemv_v2.unwrap_or(true) {
                let kname = "gemv_hfq4g256_residual_v2_gfx942";
                self.ensure_kernel(kname, kernels::GEMV_HFQ4G256_RESIDUAL_V2_GFX942_SRC, kname)?;
                let grid = ((m as u32) + 3) / 4;
                self.launch_kernargs(
                    kname,
                    [grid, 1, 1],
                    [128, 1, 1],
                    0,
                    &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
                )
            } else if self.arch_caps.has_cdna3_lds_gemv()
                && !self.arch_caps.gemv_prefetch_enabled()
                && (k as u32) * 4 <= 32768
            {
                let kname = "gemv_hfq4g256_residual_gfx942";
                self.ensure_kernel(kname, kernels::GEMV_HFQ4G256_RESIDUAL_GFX942_SRC, kname)?;
                let grid = ((m as u32) + 7) / 8;
                let lds_bytes = (k as u32) * 4;
                self.launch_kernargs(
                    kname,
                    [grid, 1, 1],
                    [256, 1, 1],
                    lds_bytes,
                    &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
                )
            } else {
                let (kname, ksrc): (&str, &str) = if self.arch_caps.gemv_prefetch_enabled() {
                    (
                        "gemv_hfq4g256_residual_wave64_prefetch",
                        kernels::GEMV_HFQ4G256_RESIDUAL_WAVE64_PREFETCH_SRC,
                    )
                } else {
                    (
                        "gemv_hfq4g256_residual_wave64",
                        kernels::GEMV_HFQ4G256_RESIDUAL_WAVE64_SRC,
                    )
                };
                self.ensure_kernel(kname, ksrc, kname)?;
                let grid = ((m as u32) + 1) / 2;
                self.launch_kernargs(
                    kname,
                    [grid, 1, 1],
                    [64, 1, 1],
                    0,
                    &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
                )
            }
        } else if use_multirow {
            let (func_name, grid_div) = match rows {
                2 => ("gemv_hfq4g256_residual_multirow_r2", 2u32),
                4 => ("gemv_hfq4g256_residual_multirow_r4", 4u32),
                8 => ("gemv_hfq4g256_residual_multirow_r8", 8u32),
                _ => unreachable!(),
            };
            self.ensure_kernel(
                "gemv_hfq4g256_residual_multirow_rdna3",
                kernels::GEMV_HFQ4G256_RESIDUAL_MULTIROW_GFX1100_SRC,
                func_name,
            )?;
            let grid = ((m as u32) + grid_div - 1) / grid_div;
            self.launch_kernargs(
                func_name,
                [grid, 1, 1],
                [32, 1, 1],
                0,
                &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
            )
        } else {
            self.launch_kernargs(
                "gemv_hfq4g256_residual",
                [m as u32, 1, 1],
                [32, 1, 1],
                0,
                &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
            )
        };
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// HFQ4-G256 GEMV with fused SCALED residual add, CPU-scalar variant:
    ///   y[row] += scale * (A[row] · x)
    /// where `scale` is host-supplied by kernarg. Replaces the three-kernel
    /// tail of the MoE routed-expert epilogue (gemv → scale → add_inplace)
    /// with a single launch. Bit-exact with gemv_hfq4g256_residual followed
    /// by scaled_add_inplace_cpu_scalar when the inputs are identical —
    /// same accumulator layout, same pairwise combine.
    pub fn gemv_hfq4g256_residual_scaled_cpu(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        scale: f32,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_hfq4g256_residual_scaled",
            kernels::GEMV_HFQ4G256_RESIDUAL_SCALED_SRC,
            "gemv_hfq4g256_residual_scaled_cpu",
        )?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let s_val = scale;
        let bytes = crate::profile::gemv_hfq4g256_bytes(m, k) + m * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq4g256_residual_scaled_cpu",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_hfq4g256_residual_scaled_cpu",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val, f32 s_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// HFQ4-G256 GEMV with fused SCALED residual add, GPU-scalar variant:
    ///   y[row] += c_buf[0] * (A[row] · x)
    /// Reads the scale from a 1-element device buffer. Used by the MoE
    /// shared-expert epilogue where `c_buf` holds sigmoid(gate · x) computed
    /// entirely on-device, avoiding a D2H sync.
    pub fn gemv_hfq4g256_residual_scaled_gpu(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        c_buf: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_hfq4g256_residual_scaled",
            kernels::GEMV_HFQ4G256_RESIDUAL_SCALED_SRC,
            "gemv_hfq4g256_residual_scaled_gpu",
        )?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let c_ptr = c_buf.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let bytes = crate::profile::gemv_hfq4g256_bytes(m, k) + m * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq4g256_residual_scaled_gpu",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_hfq4g256_residual_scaled_gpu",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, ptr c_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Same as `gemv_hfq4g256_residual_scaled_gpu` but applies sigmoid to
    /// `c_buf[0]` before scaling — lets the caller skip a separate
    /// `sigmoid_f32` launch on the 1-elem shared-expert gate scalar.
    /// Used by the A3B MoE FFN shared-expert down path.
    pub fn gemv_hfq4g256_residual_sigmoid_scaled_gpu(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        c_buf: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_hfq4g256_residual_scaled",
            kernels::GEMV_HFQ4G256_RESIDUAL_SCALED_SRC,
            "gemv_hfq4g256_residual_sigmoid_scaled_gpu",
        )?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let c_ptr = c_buf.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let bytes = crate::profile::gemv_hfq4g256_bytes(m, k) + m * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq4g256_residual_sigmoid_scaled_gpu",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_hfq4g256_residual_sigmoid_scaled_gpu",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, ptr c_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// N-batched variant of `gemv_hfq4g256_residual_sigmoid_scaled_gpu`.
    /// `x_batch` is [N × K], `y_batch` is [N × M], `c_batch` is [N]. Each
    /// (row, token) block runs the HFQ4G256 GEMV body on its token's x
    /// row and atomicAdd's `sigmoid(c_batch[token]) * acc` into
    /// `y_batch[token × M + row]`. Used by the batched MoE FFN shared-
    /// expert down projection to eliminate N per-token launches.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_hfq4g256_residual_sigmoid_scaled_gpu_batched(
        &mut self,
        a_raw: &GpuTensor,
        x_batch: &GpuTensor,
        y_batch: &GpuTensor,
        c_batch: &GpuTensor,
        m: usize,
        k: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_hfq4g256_residual_scaled",
            kernels::GEMV_HFQ4G256_RESIDUAL_SCALED_SRC,
            "gemv_hfq4g256_residual_sigmoid_scaled_gpu_batched",
        )?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x_batch.buf.as_ptr();
        let y_ptr = y_batch.buf.as_ptr();
        let c_ptr = c_batch.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let bytes = batch_size * (crate::profile::gemv_hfq4g256_bytes(m, k) + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq4g256_residual_sigmoid_scaled_gpu_batched",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_hfq4g256_residual_sigmoid_scaled_gpu_batched",
            [m as u32, batch_size as u32, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, ptr c_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// OQ4 shared-expert DOWN: N-batched W4A16 decode GEMV + fused sigmoid-scaled
    /// residual add (the OQ sibling of the HFQ4 kernel above). `w` = [M, K/2]
    /// packed signed int4, `w_scales` = [M, K/256] f32 group scales — a sub-offset
    /// view (`w.sub_offset(M*K/2 bytes)`) into the same combined down buffer.
    /// `y_batch[t,row] += sigmoid(c_batch[t]) * (w[row]·x_batch[t])`. Grid (M, N),
    /// wave32, one wave owns (row, token) so the `+=` is race-free.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq4g256_residual_sigmoid_scaled_gpu_batched(
        &mut self,
        w: &GpuTensor,
        w_scales: &GpuTensor,
        x_batch: &GpuTensor,
        y_batch: &GpuTensor,
        c_batch: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            group, 256,
            "gemv_oq4g256_residual_sigmoid_scaled: group must be 256"
        );
        self.ensure_kernel(
            "gemv_oq4g256_residual_sigmoid_scaled_gpu_batched",
            kernels::GEMV_OQ_RESIDUAL_SIGMOID_SCALED_SRC,
            "gemv_oq4g256_residual_sigmoid_scaled_gpu_batched",
        )?;
        let wp = w.buf.as_ptr();
        let wsp = w_scales.buf.as_ptr();
        let xp = x_batch.buf.as_ptr();
        let yp = y_batch.buf.as_ptr();
        let cp = c_batch.buf.as_ptr();
        let (mi, ki, gi) = (m as i32, k as i32, group as i32);
        self.launch_kernargs(
            "gemv_oq4g256_residual_sigmoid_scaled_gpu_batched",
            [m as u32, batch_size as u32, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr wp, ptr wsp, ptr xp, ptr yp, ptr cp, i32 mi, i32 ki, i32 gi],
        )
    }

    /// OQ8 sibling of `gemv_oq4g256_residual_sigmoid_scaled_gpu_batched`. `w` =
    /// [M, K] signed int8, `w_scales` = [M, K/256] f32 (`w.sub_offset(M*K bytes)`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq8g256_residual_sigmoid_scaled_gpu_batched(
        &mut self,
        w: &GpuTensor,
        w_scales: &GpuTensor,
        x_batch: &GpuTensor,
        y_batch: &GpuTensor,
        c_batch: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            group, 256,
            "gemv_oq8g256_residual_sigmoid_scaled: group must be 256"
        );
        self.ensure_kernel(
            "gemv_oq8g256_residual_sigmoid_scaled_gpu_batched",
            kernels::GEMV_OQ_RESIDUAL_SIGMOID_SCALED_SRC,
            "gemv_oq8g256_residual_sigmoid_scaled_gpu_batched",
        )?;
        let wp = w.buf.as_ptr();
        let wsp = w_scales.buf.as_ptr();
        let xp = x_batch.buf.as_ptr();
        let yp = y_batch.buf.as_ptr();
        let cp = c_batch.buf.as_ptr();
        let (mi, ki, gi) = (m as i32, k as i32, group as i32);
        self.launch_kernargs(
            "gemv_oq8g256_residual_sigmoid_scaled_gpu_batched",
            [m as u32, batch_size as u32, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr wp, ptr wsp, ptr xp, ptr yp, ptr cp, i32 mi, i32 ki, i32 gi],
        )
    }

    /// HFQ3/MQ3 analogue of `gemv_hfq4g256_residual_sigmoid_scaled_gpu_batched`.
    /// Same grid shape, but reads HFQ3's 104 B / group layout. MQ3G256 shares
    /// storage with HFQ3G256; callers apply the FWHT rotation upstream.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_hfq3g256_residual_sigmoid_scaled_gpu_batched(
        &mut self,
        a_raw: &GpuTensor,
        x_batch: &GpuTensor,
        y_batch: &GpuTensor,
        c_batch: &GpuTensor,
        m: usize,
        k: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_hfq3g256_residual_sigmoid_scaled",
            kernels::GEMV_HFQ3G256_RESIDUAL_SIGMOID_SCALED_SRC,
            "gemv_hfq3g256_residual_sigmoid_scaled_gpu_batched",
        )?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x_batch.buf.as_ptr();
        let y_ptr = y_batch.buf.as_ptr();
        let c_ptr = c_batch.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let groups = k / 256;
        let weight_bytes = m * groups * 104;
        let bytes = batch_size * (weight_bytes + k * 4 + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq3g256_residual_sigmoid_scaled_gpu_batched",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_hfq3g256_residual_sigmoid_scaled_gpu_batched",
            [m as u32, batch_size as u32, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, ptr c_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// HFQ4-G128 batched GEMV with fused per-token sigmoid-scaled residual.
    ///
    /// y_batch[token, row] += sigmoid(c_batch[token]) * (A[row] · x_batch[token])
    ///
    /// HFQ4-G128 layout: 72 bytes per 128-element group (vs HFQ4-G256's
    /// 136 B/256-element group). Used by the PARO shared-expert down
    /// dispatch in `prefill_moe_ffn_body_batched` (Phase 2 — admit gated
    /// behind HIPFIRE_PARO_BATCHED=1). Same grid/block contract as the
    /// HFQ4-G256 sister: grid=[M × batch_size × 1], block=[32 × 1 × 1].
    pub fn gemv_hfq4g128_residual_sigmoid_scaled_gpu_batched(
        &mut self,
        a_raw: &GpuTensor,
        x_batch: &GpuTensor,
        y_batch: &GpuTensor,
        c_batch: &GpuTensor,
        m: usize,
        k: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_hfq4g128_residual_sigmoid_scaled",
            kernels::GEMV_HFQ4G128_RESIDUAL_SIGMOID_SCALED_SRC,
            "gemv_hfq4g128_residual_sigmoid_scaled_gpu_batched",
        )?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x_batch.buf.as_ptr();
        let y_ptr = y_batch.buf.as_ptr();
        let c_ptr = c_batch.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let bytes = batch_size * (crate::profile::gemv_hfq4g128_bytes(m, k) + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq4g128_residual_sigmoid_scaled_gpu_batched",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_hfq4g128_residual_sigmoid_scaled_gpu_batched",
            [m as u32, batch_size as u32, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, ptr c_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// HFQ6/MQ6 analogue of `gemv_hfq4g256_residual_sigmoid_scaled_gpu_batched`.
    /// Same kernel shape (grid = `M × batch`, block = 32, one warp per
    /// `(row, token)`), but reads HFQ6's 200 B / group layout (4 B scale +
    /// 4 B zero + 192 B packed 6-bit nibbles). MQ6G256 shares storage with
    /// HFQ6G256 — caller applies the FWHT rotation upstream, same convention
    /// as MQ4 / HFQ4. Used by the batched MoE FFN shared-expert `down`
    /// projection in the AWQ-style mixed-precision path where shared.down
    /// is MQ6 (12 of 40 layers in AWQ A3B fall into this case).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_hfq6g256_residual_sigmoid_scaled_gpu_batched(
        &mut self,
        a_raw: &GpuTensor,
        x_batch: &GpuTensor,
        y_batch: &GpuTensor,
        c_batch: &GpuTensor,
        m: usize,
        k: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_hfq6g256_residual_sigmoid_scaled",
            kernels::GEMV_HFQ6G256_RESIDUAL_SIGMOID_SCALED_SRC,
            "gemv_hfq6g256_residual_sigmoid_scaled_gpu_batched",
        )?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x_batch.buf.as_ptr();
        let y_ptr = y_batch.buf.as_ptr();
        let c_ptr = c_batch.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        // HFQ6 weight footprint: m * (k / 256) * 200 bytes per row + 4 B per
        // input/output cell. No dedicated profile helper yet (HFQ6 GEMV
        // currently doesn't appear in profile.rs); inlined here.
        let groups = k / 256;
        let weight_bytes = m * groups * 200;
        let bytes = batch_size * (weight_bytes + k * 4 + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq6g256_residual_sigmoid_scaled_gpu_batched",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_hfq6g256_residual_sigmoid_scaled_gpu_batched",
            [m as u32, batch_size as u32, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, ptr c_ptr, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    #[allow(clippy::too_many_arguments)]
    fn gemv_moe_scalar_residual_sigmoid_scaled_batched(
        &mut self,
        kernel_name: &'static str,
        weight_stride: usize,
        a_raw: &GpuTensor,
        x_batch: &GpuTensor,
        y_batch: &GpuTensor,
        c_batch: &GpuTensor,
        m: usize,
        k: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            kernel_name,
            kernels::MOE_MQ_GFX1151_SCALAR_BATCHED_SRC,
            kernel_name,
        )?;
        let ap = a_raw.buf.as_ptr();
        let xp = x_batch.buf.as_ptr();
        let yp = y_batch.buf.as_ptr();
        let cp = c_batch.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let bytes = batch_size * (m * (k / 256) * weight_stride + k * 4 + m * 4);
        let timer = crate::profile::begin_timer(&self.hip, "gemv", kernel_name, bytes);
        let result = self.launch_kernargs(
            kernel_name,
            [m as u32, batch_size as u32, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr ap, ptr xp, ptr yp, ptr cp, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_moe_scalar_gate_up_indexed_batched(
        &mut self,
        kernel_name: &'static str,
        weight_stride: usize,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            kernel_name,
            kernels::MOE_MQ_GFX1151_SCALAR_BATCHED_SRC,
            kernel_name,
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        let bytes = batch_size * k_top * (m * (k / 256) * weight_stride + k * 4 + m * 4);
        let timer = crate::profile::begin_timer(&self.hip, "gemv", kernel_name, bytes);
        let result = self.launch_kernargs(
            kernel_name,
            [m as u32, k_top as u32, batch_size as u32],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr xp, ptr ygp, ptr yup, i32 m_val, i32 k_val, i32 kt_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_moe_scalar_down_indexed_batched_expanded(
        &mut self,
        kernel_name: &'static str,
        weight_stride: usize,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        rot_batch: &GpuTensor,
        expert_outputs: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            kernel_name,
            kernels::MOE_MQ_GFX1151_SCALAR_BATCHED_SRC,
            kernel_name,
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = rot_batch.buf.as_ptr();
        let yp = expert_outputs.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        let bytes = batch_size * k_top * (m * (k / 256) * weight_stride + k * 4 + m * 4);
        let timer = crate::profile::begin_timer(&self.hip, "gemv", kernel_name, bytes);
        let result = self.launch_kernargs(
            kernel_name,
            [m as u32, k_top as u32, batch_size as u32],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr xp, ptr yp, i32 m_val, i32 k_val, i32 kt_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_hfq2g256_residual_sigmoid_scaled_gpu_batched(
        &mut self,
        a_raw: &GpuTensor,
        x_batch: &GpuTensor,
        y_batch: &GpuTensor,
        c_batch: &GpuTensor,
        m: usize,
        k: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.gemv_moe_scalar_residual_sigmoid_scaled_batched(
            "gemv_hfq2g256_residual_sigmoid_scaled_gpu_batched",
            72,
            a_raw,
            x_batch,
            y_batch,
            c_batch,
            m,
            k,
            batch_size,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_hfq8g256_residual_sigmoid_scaled_gpu_batched(
        &mut self,
        a_raw: &GpuTensor,
        x_batch: &GpuTensor,
        y_batch: &GpuTensor,
        c_batch: &GpuTensor,
        m: usize,
        k: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.gemv_moe_scalar_residual_sigmoid_scaled_batched(
            "gemv_hfq8g256_residual_sigmoid_scaled_gpu_batched",
            258,
            a_raw,
            x_batch,
            y_batch,
            c_batch,
            m,
            k,
            batch_size,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_mq2g256_lloyd_residual_sigmoid_scaled_gpu_batched(
        &mut self,
        a_raw: &GpuTensor,
        x_batch: &GpuTensor,
        y_batch: &GpuTensor,
        c_batch: &GpuTensor,
        m: usize,
        k: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.gemv_moe_scalar_residual_sigmoid_scaled_batched(
            "gemv_mq2g256_lloyd_residual_sigmoid_scaled_gpu_batched",
            72,
            a_raw,
            x_batch,
            y_batch,
            c_batch,
            m,
            k,
            batch_size,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_mq3g256_lloyd_residual_sigmoid_scaled_gpu_batched(
        &mut self,
        a_raw: &GpuTensor,
        x_batch: &GpuTensor,
        y_batch: &GpuTensor,
        c_batch: &GpuTensor,
        m: usize,
        k: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.gemv_moe_scalar_residual_sigmoid_scaled_batched(
            "gemv_mq3g256_lloyd_residual_sigmoid_scaled_gpu_batched",
            112,
            a_raw,
            x_batch,
            y_batch,
            c_batch,
            m,
            k,
            batch_size,
        )
    }
    /// MoE fused gate_up GEMV: runs 8 top-K experts' HFQ4-G256 GEMV in a
    /// single launch. Caller passes the 8 selected experts' weight
    /// tensors (in top-K order); the kernel's grid.y picks which expert
    /// each block uses. Outputs are SPLIT into `y_gate` (first mi rows of
    /// each expert) and `y_up` (second mi rows), both `[k_top × mi]`
    /// row-major, so the next-stage batched silu_mul_rotate can consume
    /// them as plain [batch × K] buffers without extra strided reads.
    ///
    /// Bit-exact with running `gemv_hfq4g256` 8 times (same accumulator
    /// layout and pairwise final combine). `k_top` is currently hardcoded
    /// to 8 to match A3B; a generic path can follow alongside Phase 2b.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_hfq4g256_moe_gate_up_k8(
        &mut self,
        w0: &GpuTensor,
        w1: &GpuTensor,
        w2: &GpuTensor,
        w3: &GpuTensor,
        w4: &GpuTensor,
        w5: &GpuTensor,
        w6: &GpuTensor,
        w7: &GpuTensor,
        x: &GpuTensor,
        y_gate: &GpuTensor, // [k_top × mi] — first half
        y_up: &GpuTensor,   // [k_top × mi] — second half
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_hfq4g256_moe_gate_up",
            kernels::GEMV_HFQ4G256_MOE_GATE_UP_SRC,
            "gemv_hfq4g256_moe_gate_up_k8",
        )?;
        let w0p = w0.buf.as_ptr();
        let w1p = w1.buf.as_ptr();
        let w2p = w2.buf.as_ptr();
        let w3p = w3.buf.as_ptr();
        let w4p = w4.buf.as_ptr();
        let w5p = w5.buf.as_ptr();
        let w6p = w6.buf.as_ptr();
        let w7p = w7.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        // Bandwidth: 8× weight, x read 8× (cached in practice), 8×m writes.
        let bytes = 8 * (crate::profile::gemv_hfq4g256_bytes(m, k) + m * 4);
        let timer =
            crate::profile::begin_timer(&self.hip, "gemv", "gemv_hfq4g256_moe_gate_up_k8", bytes);
        let result = self.launch_kernargs(
            "gemv_hfq4g256_moe_gate_up_k8",
            [m as u32, 8, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr w0p, ptr w1p, ptr w2p, ptr w3p, ptr w4p, ptr w5p, ptr w6p, ptr w7p, ptr xp, ptr ygp, ptr yup, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// MoE fused down GEMV with scaled residual: accumulates 8 top-K
    /// experts' weighted contributions into `x_residual` in a single
    /// kernel launch. Grid.y selects the expert; each block atomicAdds
    /// `s_rank * (W_rank[row] · rot_batch[rank, :])` into `x_residual[row]`.
    /// Replaces 8 separate `gemv_hfq4g256_residual_scaled_cpu` calls.
    ///
    /// Atomic-add summation order is non-deterministic, so bit-exactness
    /// across runs isn't guaranteed (vs the sequential per-expert path).
    /// For A3B the MoE contribution is added on top of a non-trivial base,
    /// so the ordering-dependent FP noise is tiny in practice and the
    /// smoke-test decode still matches the Phase 2c step 2 output.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_hfq4g256_moe_down_residual_scaled_k8(
        &mut self,
        w0: &GpuTensor,
        w1: &GpuTensor,
        w2: &GpuTensor,
        w3: &GpuTensor,
        w4: &GpuTensor,
        w5: &GpuTensor,
        w6: &GpuTensor,
        w7: &GpuTensor,
        rot_batch: &GpuTensor,
        x_residual: &GpuTensor,
        scales: [f32; 8],
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_hfq4g256_moe_down",
            kernels::GEMV_HFQ4G256_MOE_DOWN_SRC,
            "gemv_hfq4g256_moe_down_residual_scaled_k8",
        )?;
        let w0p = w0.buf.as_ptr();
        let w1p = w1.buf.as_ptr();
        let w2p = w2.buf.as_ptr();
        let w3p = w3.buf.as_ptr();
        let w4p = w4.buf.as_ptr();
        let w5p = w5.buf.as_ptr();
        let w6p = w6.buf.as_ptr();
        let w7p = w7.buf.as_ptr();
        let rbp = rot_batch.buf.as_ptr();
        let xrp = x_residual.buf.as_ptr();
        let [s0, s1, s2, s3, s4, s5, s6, s7] = scales;
        let m_val = m as i32;
        let k_val = k as i32;
        let bytes = 8 * (crate::profile::gemv_hfq4g256_bytes(m, k) + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq4g256_moe_down_residual_scaled_k8",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_hfq4g256_moe_down_residual_scaled_k8",
            [m as u32, 8, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr w0p, ptr w1p, ptr w2p, ptr w3p, ptr w4p, ptr w5p, ptr w6p, ptr w7p, ptr rbp, ptr xrp, f32 s0, f32 s1, f32 s2, f32 s3, f32 s4, f32 s5, f32 s6, f32 s7, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Index-aware MoE gate_up GEMV. Reads expert_ids from a device-side
    /// topk_indices buffer and weight bases from expert_ptrs[expert_id].
    /// hipGraph-capture-safe replacement for the kernarg-pointer variant.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_hfq4g256_moe_gate_up_k8_indexed(
        &mut self,
        expert_ptrs: &GpuTensor,  // [n_exp] of u64 device pointers
        topk_indices: &GpuTensor, // [k_top] i32
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let two_row = self.arch_caps.is_wave64_native() || self.gfx1151_moe_indexed_2row_enabled();
        let (func_name, block, grid_x) = if two_row {
            self.ensure_kernel(
                "gemv_hfq4g256_moe_gate_up_indexed_wave64",
                kernels::GEMV_HFQ4G256_MOE_GATE_UP_INDEXED_WAVE64_SRC,
                "gemv_hfq4g256_moe_gate_up_k8_indexed_wave64",
            )?;
            (
                "gemv_hfq4g256_moe_gate_up_k8_indexed_wave64",
                [64u32, 1, 1],
                ((m as u32) + 1) / 2,
            )
        } else {
            self.ensure_kernel(
                "gemv_hfq4g256_moe_gate_up_indexed",
                kernels::GEMV_HFQ4G256_MOE_GATE_UP_INDEXED_SRC,
                "gemv_hfq4g256_moe_gate_up_k8_indexed",
            )?;
            (
                "gemv_hfq4g256_moe_gate_up_k8_indexed",
                [32u32, 1, 1],
                m as u32,
            )
        };
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let bytes = 8 * (crate::profile::gemv_hfq4g256_bytes(m, k) + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq4g256_moe_gate_up_k8_indexed",
            bytes,
        );
        let result = self.launch_kernargs(
            func_name,
            [grid_x, moe_k8_slots(topk_indices), 1],
            block,
            0,
            &kernargs![ptr pp, ptr ip, ptr xp, ptr ygp, ptr yup, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// HFQ4G128 (ParoQuant) variant of the indexed MoE gate_up GEMV.
    /// wave32-only (gfx10/11/12) — no wave64 path yet because ParoQuant
    /// A3B is not currently validated on gfx94x.
    pub fn gemv_paro_q4g128_moe_gate_up_k8_indexed(
        &mut self,
        expert_ptrs: &GpuTensor,  // [n_exp] of u64 device pointers
        topk_indices: &GpuTensor, // [k_top] i32
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_paro_q4g128_moe_gate_up_indexed",
            kernels::GEMV_PARO_Q4G128_MOE_GATE_UP_INDEXED_SRC,
            "gemv_paro_q4g128_moe_gate_up_k8_indexed",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let bytes = 8 * (crate::profile::gemv_hfq4g128_bytes(m, k) + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_paro_q4g128_moe_gate_up_k8_indexed",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_paro_q4g128_moe_gate_up_k8_indexed",
            [m as u32, moe_k8_slots(topk_indices), 1],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr xp, ptr ygp, ptr yup, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Index-aware MoE down GEMV with scaled residual. Same pattern as
    /// the indexed gate_up; also reads scales from a device topk_weights
    /// buffer and atomicAdds the contribution into x_residual.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_hfq4g256_moe_down_residual_scaled_k8_indexed(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        topk_weights: &GpuTensor,
        rot_batch: &GpuTensor,
        x_residual: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let cdna_wave64 = self.arch_caps.is_wave64_native();
        let (func_name, block, grid_x) = if cdna_wave64 {
            self.ensure_kernel(
                "gemv_hfq4g256_moe_down_indexed_wave64",
                kernels::GEMV_HFQ4G256_MOE_DOWN_INDEXED_WAVE64_SRC,
                "gemv_hfq4g256_moe_down_residual_scaled_k8_indexed_wave64",
            )?;
            (
                "gemv_hfq4g256_moe_down_residual_scaled_k8_indexed_wave64",
                [64u32, 1, 1],
                ((m as u32) + 1) / 2,
            )
        } else {
            self.ensure_kernel(
                "gemv_hfq4g256_moe_down_indexed",
                kernels::GEMV_HFQ4G256_MOE_DOWN_INDEXED_SRC,
                "gemv_hfq4g256_moe_down_residual_scaled_k8_indexed",
            )?;
            (
                "gemv_hfq4g256_moe_down_residual_scaled_k8_indexed",
                [32u32, 1, 1],
                m as u32,
            )
        };
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let wp = topk_weights.buf.as_ptr();
        let rbp = rot_batch.buf.as_ptr();
        let xrp = x_residual.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let bytes = 8 * (crate::profile::gemv_hfq4g256_bytes(m, k) + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq4g256_moe_down_residual_scaled_k8_indexed",
            bytes,
        );
        let result = self.launch_kernargs(
            func_name,
            [grid_x, moe_k8_slots(topk_indices), 1],
            block,
            0,
            &kernargs![ptr pp, ptr ip, ptr wp, ptr rbp, ptr xrp, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// N-batched indexed MoE gate_up. Grid = (M, K_TOP, N). `x` is
    /// [N × K], `topk_indices` is [N × K_TOP] i32, `y_gate` and `y_up`
    /// are [N × K_TOP × MI] where MI = M / 2.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_hfq4g256_moe_gate_up_k8_indexed_batched(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let two_row = self.arch_caps.is_wave64_native() || self.gfx1151_moe_indexed_2row_enabled();
        let (func_name, block, grid_div): (&str, [u32; 3], u32) = if two_row {
            self.ensure_kernel(
                "gemv_hfq4g256_moe_gate_up_indexed_batched_wave64",
                kernels::GEMV_HFQ4G256_MOE_GATE_UP_INDEXED_BATCHED_WAVE64_SRC,
                "gemv_hfq4g256_moe_gate_up_k8_indexed_batched_wave64",
            )?;
            (
                "gemv_hfq4g256_moe_gate_up_k8_indexed_batched_wave64",
                [64, 1, 1],
                2,
            )
        } else {
            self.ensure_kernel(
                "gemv_hfq4g256_moe_gate_up_indexed_batched",
                kernels::GEMV_HFQ4G256_MOE_GATE_UP_INDEXED_BATCHED_SRC,
                "gemv_hfq4g256_moe_gate_up_k8_indexed_batched",
            )?;
            (
                "gemv_hfq4g256_moe_gate_up_k8_indexed_batched",
                [32, 1, 1],
                1,
            )
        };
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        let bytes = batch_size * k_top * (crate::profile::gemv_hfq4g256_bytes(m, k) + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq4g256_moe_gate_up_k8_indexed_batched",
            bytes,
        );
        let grid_x = (m as u32 + grid_div - 1) / grid_div;
        let result = self.launch_kernargs(
            func_name,
            [grid_x, k_top as u32, batch_size as u32],
            block,
            0,
            &kernargs![ptr pp, ptr ip, ptr xp, ptr ygp, ptr yup, i32 m_val, i32 k_val, i32 kt_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// N-batched indexed MoE down + scaled residual. Grid = (M, K_TOP, N).
    /// `rot_batch` is [N × K_TOP × K], `x_residual` is [N × M]; the kernel
    /// atomicAdd's per-token slices. `topk_indices` / `topk_weights` are
    /// [N × K_TOP].
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_hfq4g256_moe_down_residual_scaled_k8_indexed_batched(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        topk_weights: &GpuTensor,
        rot_batch: &GpuTensor,
        x_residual: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let cdna_wave64 = self.arch_caps.is_wave64_native();
        let (func_name, block, grid_div): (&str, [u32; 3], u32) = if cdna_wave64 {
            self.ensure_kernel(
                "gemv_hfq4g256_moe_down_indexed_batched_wave64",
                kernels::GEMV_HFQ4G256_MOE_DOWN_INDEXED_BATCHED_WAVE64_SRC,
                "gemv_hfq4g256_moe_down_residual_scaled_k8_indexed_batched_wave64",
            )?;
            (
                "gemv_hfq4g256_moe_down_residual_scaled_k8_indexed_batched_wave64",
                [64, 1, 1],
                2,
            )
        } else {
            self.ensure_kernel(
                "gemv_hfq4g256_moe_down_indexed_batched",
                kernels::GEMV_HFQ4G256_MOE_DOWN_INDEXED_BATCHED_SRC,
                "gemv_hfq4g256_moe_down_residual_scaled_k8_indexed_batched",
            )?;
            (
                "gemv_hfq4g256_moe_down_residual_scaled_k8_indexed_batched",
                [32, 1, 1],
                1,
            )
        };
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let wp = topk_weights.buf.as_ptr();
        let rbp = rot_batch.buf.as_ptr();
        let xrp = x_residual.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        let bytes = batch_size * k_top * (crate::profile::gemv_hfq4g256_bytes(m, k) + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq4g256_moe_down_residual_scaled_k8_indexed_batched",
            bytes,
        );
        let grid_x = (m as u32 + grid_div - 1) / grid_div;
        let result = self.launch_kernargs(
            func_name,
            [grid_x, k_top as u32, batch_size as u32],
            block,
            0,
            &kernargs![ptr pp, ptr ip, ptr wp, ptr rbp, ptr xrp, i32 m_val, i32 k_val, i32 kt_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Atomic-free counterpart to
    /// `gemv_hfq4g256_moe_down_residual_scaled_k8_indexed_batched`. Writes
    /// each (token, krank) result to its own row of `expert_outputs`
    /// ([N × K_TOP × M], f32) instead of atomicAdd'ing the scaled sum into
    /// `x_residual`. Pair with `moe_down_combine_k8_batched` to fold the
    /// K_TOP slots back into the residual with topk_weights applied.
    ///
    /// Observed lift on R9700/gfx1201: 387 → ~900 GiB/s for the down GEMV
    /// (no K_TOP-way atomic contention per output cell). Wave32-only
    /// (RDNA) for now — the CDNA wave64 path stays on the residual_scaled
    /// kernel; atomicAdd on HBM is faster there and the contention pattern
    /// is different.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_hfq4g256_moe_down_k8_indexed_batched_expanded(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        rot_batch: &GpuTensor,
        expert_outputs: &GpuTensor, // [batch_size × k_top × m] f32
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let two_row = self.gfx1151_moe_indexed_2row_enabled();
        let (kernel_key, kernel_src, func_name, block, grid_div): (
            &str,
            &str,
            &str,
            [u32; 3],
            u32,
        ) = if two_row {
            (
                "gemv_hfq4g256_moe_down_k8_indexed_batched_expanded_2row_gfx1151",
                kernels::GEMV_HFQ4G256_MOE_DOWN_K8_INDEXED_BATCHED_EXPANDED_2ROW_GFX1151_SRC,
                "gemv_hfq4g256_moe_down_k8_indexed_batched_expanded_2row_gfx1151",
                [64, 1, 1],
                2,
            )
        } else {
            (
                "gemv_hfq4g256_moe_down_k8_indexed_batched_expanded",
                kernels::GEMV_HFQ4G256_MOE_DOWN_K8_INDEXED_BATCHED_EXPANDED_SRC,
                "gemv_hfq4g256_moe_down_k8_indexed_batched_expanded",
                [32, 1, 1],
                1,
            )
        };
        self.ensure_kernel(kernel_key, kernel_src, func_name)?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let rbp = rot_batch.buf.as_ptr();
        let eop = expert_outputs.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        let bytes = batch_size * k_top * (crate::profile::gemv_hfq4g256_bytes(m, k) + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq4g256_moe_down_k8_indexed_batched_expanded",
            bytes,
        );
        let grid_x = (m as u32 + grid_div - 1) / grid_div;
        let result = self.launch_kernargs(
            func_name,
            [grid_x, k_top as u32, batch_size as u32],
            block,
            0,
            &kernargs![ptr pp, ptr ip, ptr rbp, ptr eop, i32 m_val, i32 k_val, i32 kt_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    // ── OQ4G256 (Opus Quant W4) indexed-MoE GEMV — wave32 correctness path ──
    // Same indexed dispatch + expert-pointer contract as the HFQ4G256 siblings;
    // the kernels differ only in the per-group expert block (132 B symmetric
    // signed, no zero-point — see kernels/src/gemv_oq4g256_moe_*).

    /// OQ4 decode gate_up (batch=1). Grid (M, K_TOP=8, 1), wave32.
    ///
    /// `x_per_slot`: `false` — `x` is one shared `[k]` row. `true` — `x` is
    /// `[k_top × k]`, one rotated basis per krank, as
    /// [`Self::rotate_x_mq_awq_indexed_batched`] writes. Pass `true` whenever
    /// the routed experts carry per-expert AWQ scales: they do NOT share one
    /// (measured on a 35B-A3B oq4.25++), and the divide cannot be folded into
    /// this GEMV because it must precede the FWHT.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq4g256_moe_gate_up_k8_indexed(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
        x_per_slot: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_oq4g256_moe_gate_up_indexed",
            kernels::GEMV_OQ4G256_MOE_GATE_UP_INDEXED_SRC,
            "gemv_oq4g256_moe_gate_up_k8_indexed",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let xps = i32::from(x_per_slot);
        self.launch_kernargs(
            "gemv_oq4g256_moe_gate_up_k8_indexed",
            [m as u32, moe_k8_slots(topk_indices), 1],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr xp, ptr ygp, ptr yup, i32 m_val, i32 k_val, i32 xps],
        )
    }

    /// OQ4 batched gate_up. Grid (M, K_TOP, N), wave32.
    ///
    /// `x_per_slot`: `false` — `x` is `[batch_size × k]`. `true` — `x` is
    /// `[batch_size × k_top × k]`. See
    /// [`Self::gemv_oq4g256_moe_gate_up_k8_indexed`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq4g256_moe_gate_up_k8_indexed_batched(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
        x_per_slot: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_oq4g256_moe_gate_up_indexed_batched",
            kernels::GEMV_OQ4G256_MOE_GATE_UP_INDEXED_BATCHED_SRC,
            "gemv_oq4g256_moe_gate_up_k8_indexed_batched",
        )?;
        super::dump_moe_ptr_table(
            self,
            "oq4 gate_up batched (pre-launch)",
            expert_ptrs,
            topk_indices,
            k_top,
            batch_size,
        );
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        let xps = i32::from(x_per_slot);
        self.launch_kernargs(
            "gemv_oq4g256_moe_gate_up_k8_indexed_batched",
            [m as u32, k_top as u32, batch_size as u32],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr xp, ptr ygp, ptr yup, i32 m_val, i32 k_val, i32 kt_val, i32 xps],
        )
    }

    /// OQ4 atomic-free batched down → expanded outputs [N × K_TOP × M]. Follow
    /// with `moe_down_combine_k8_batched` (dtype-agnostic) to fold into the
    /// residual. Grid (M, K_TOP, N), wave32.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq4g256_moe_down_k8_indexed_batched_expanded(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        rot_batch: &GpuTensor,
        expert_outputs: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_oq4g256_moe_down_k8_indexed_batched_expanded",
            kernels::GEMV_OQ4G256_MOE_DOWN_K8_INDEXED_BATCHED_EXPANDED_SRC,
            "gemv_oq4g256_moe_down_k8_indexed_batched_expanded",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let rbp = rot_batch.buf.as_ptr();
        let eop = expert_outputs.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        self.launch_kernargs(
            "gemv_oq4g256_moe_down_k8_indexed_batched_expanded",
            [m as u32, k_top as u32, batch_size as u32],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr rbp, ptr eop, i32 m_val, i32 k_val, i32 kt_val],
        )
    }
    // ── OQ8G256 (Opus Quant W8) indexed-MoE GEMV — wave32 ──────────────────
    // For OQ+ magnitude-tiered (OqPlusCompact) experts that expand to int8 at
    // load. 260 B blocks [f32 scale | 256 int8]. Mirrors the OQ4 methods.

    /// OQ8 decode gate_up (batch=1). Grid (M, K_TOP=8, 1), wave32.
    ///
    /// `x_per_slot`: see [`Self::gemv_oq4g256_moe_gate_up_k8_indexed`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq8g256_moe_gate_up_k8_indexed(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
        x_per_slot: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_oq8g256_moe_gate_up_indexed",
            kernels::GEMV_OQ8G256_MOE_GATE_UP_INDEXED_SRC,
            "gemv_oq8g256_moe_gate_up_k8_indexed",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let xps = i32::from(x_per_slot);
        self.launch_kernargs(
            "gemv_oq8g256_moe_gate_up_k8_indexed",
            [m as u32, moe_k8_slots(topk_indices), 1],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr xp, ptr ygp, ptr yup, i32 m_val, i32 k_val, i32 xps],
        )
    }

    /// Compact-resident indexed MoE gate_up. Grid (M, K_TOP, 1), wave32.
    ///
    /// Compact twin of [`Self::gemv_oq8g256_moe_gate_up_k8_indexed`]: same
    /// dispatch, same outputs, but reads the split compact planes so the experts
    /// never have to be expanded to int8 at load.
    ///
    /// `expert_strides` is `[n_exp]` i32 giving each expert's compact block
    /// stride, or **0** where that expert was promoted to Oq8G256. That is what
    /// lets ONE launch serve a mixed-precision layer, which artifacts really do
    /// contain -- the 122B mixes compact and Oq8 routed experts across 37 of its
    /// 48 layers. Build it with `expert_stride_table`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq_compact_moe_gate_up_k8_indexed(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        expert_strides: &GpuTensor,
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
        x_per_slot: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_oq_compact_moe_indexed",
            kernels::GEMV_OQ_COMPACT_MOE_INDEXED_SRC,
            "gemv_oq_compact_moe_gate_up_k8_indexed",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let sp = expert_strides.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let (m_val, k_val) = (m as i32, k as i32);
        let xps = i32::from(x_per_slot);
        self.launch_kernargs(
            "gemv_oq_compact_moe_gate_up_k8_indexed",
            [m as u32, moe_k8_slots(topk_indices), 1],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr sp, ptr xp, ptr ygp, ptr yup,
                       i32 m_val, i32 k_val, i32 xps],
        )
    }

    /// Compact-resident batched indexed MoE gate_up. Grid (M, K_TOP, N), wave32.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq_compact_moe_gate_up_k8_indexed_batched(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        expert_strides: &GpuTensor,
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
        x_per_slot: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // SPLIT-K when every wave would otherwise walk more than one round.
        // The wide path eats 4 groups per round, so ng=8 (routed gate_up, K=2048)
        // means two dependent rounds; the dense split-K shape hits 195 GB/s with
        // the same 8192 waves and ONE round. Needs (ng/2) % 4 == 0 and M % 4 == 0.
        let ng_gu = k / 256;
        let gu_split = ng_gu % 8 == 0 && m % 4 == 0;
        let gu_name = if gu_split {
            "gemv_oq_compact_moe_gate_up_k8_indexed_batched_splitk"
        } else {
            "gemv_oq_compact_moe_gate_up_k8_indexed_batched"
        };
        self.ensure_kernel(
            "gemv_oq_compact_moe_indexed",
            kernels::GEMV_OQ_COMPACT_MOE_INDEXED_SRC,
            gu_name,
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let sp = expert_strides.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let (m_val, k_val, kt) = (m as i32, k as i32, k_top as i32);
        let xps = i32::from(x_per_slot);
        // 8 rows per workgroup (256 threads = 8 waves of 32), not one row per
        // single-wave workgroup — see the note on OQCM_ROWS_PER_BLOCK in
        // kernels/src/gemv_oq_compact_moe_indexed.hip. Math is unchanged and
        // bit-identical; this only stops the per-CU workgroup-slot limit from
        // capping occupancy at 16 waves/CU on a memory-bound GEMV.
        // splitk packs 8/SPLIT=4 rows per workgroup; the plain kernel packs 8.
        let gx = m.div_ceil(if gu_split { 4 } else { OQCM_ROWS_PER_BLOCK }) as u32;
        self.launch_kernargs(
            gu_name,
            [gx, k_top as u32, batch_size as u32],
            [OQCM_BLOCK_THREADS, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr sp, ptr xp, ptr ygp, ptr yup,
                       i32 m_val, i32 k_val, i32 kt, i32 xps],
        )
    }

    /// Compact-resident batched indexed MoE down, atomic-free. Grid (M, K_TOP, N).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq_compact_moe_down_k8_indexed_batched_expanded(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        expert_strides: &GpuTensor,
        rot_batch: &GpuTensor,
        expert_outputs: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_oq_compact_moe_indexed",
            kernels::GEMV_OQ_COMPACT_MOE_INDEXED_SRC,
            "gemv_oq_compact_moe_down_k8_indexed_batched_expanded",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let sp = expert_strides.buf.as_ptr();
        let rp = rot_batch.buf.as_ptr();
        let op = expert_outputs.buf.as_ptr();
        let (m_val, k_val, kt) = (m as i32, k as i32, k_top as i32);
        // Same 8-rows-per-workgroup geometry as gate_up above.
        let gx = m.div_ceil(OQCM_ROWS_PER_BLOCK) as u32;
        self.launch_kernargs(
            "gemv_oq_compact_moe_down_k8_indexed_batched_expanded",
            [gx, k_top as u32, batch_size as u32],
            [OQCM_BLOCK_THREADS, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr sp, ptr rp, ptr op,
                       i32 m_val, i32 k_val, i32 kt],
        )
    }

    /// OQ8 batched gate_up. Grid (M, K_TOP, N), wave32.
    ///
    /// `x_per_slot`: see [`Self::gemv_oq4g256_moe_gate_up_k8_indexed_batched`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq8g256_moe_gate_up_k8_indexed_batched(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
        x_per_slot: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_oq8g256_moe_gate_up_indexed_batched",
            kernels::GEMV_OQ8G256_MOE_GATE_UP_INDEXED_BATCHED_SRC,
            "gemv_oq8g256_moe_gate_up_k8_indexed_batched",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        let xps = i32::from(x_per_slot);
        self.launch_kernargs(
            "gemv_oq8g256_moe_gate_up_k8_indexed_batched",
            [m as u32, k_top as u32, batch_size as u32],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr xp, ptr ygp, ptr yup, i32 m_val, i32 k_val, i32 kt_val, i32 xps],
        )
    }

    /// OQ8 atomic-free batched down → expanded outputs [N × K_TOP × M]. Follow
    /// with `moe_down_combine_k8_batched`. Grid (M, K_TOP, N), wave32.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq8g256_moe_down_k8_indexed_batched_expanded(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        rot_batch: &GpuTensor,
        expert_outputs: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_oq8g256_moe_down_k8_indexed_batched_expanded",
            kernels::GEMV_OQ8G256_MOE_DOWN_K8_INDEXED_BATCHED_EXPANDED_SRC,
            "gemv_oq8g256_moe_down_k8_indexed_batched_expanded",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let rbp = rot_batch.buf.as_ptr();
        let eop = expert_outputs.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        self.launch_kernargs(
            "gemv_oq8g256_moe_down_k8_indexed_batched_expanded",
            [m as u32, k_top as u32, batch_size as u32],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr rbp, ptr eop, i32 m_val, i32 k_val, i32 kt_val],
        )
    }

    // ── QTIP3 (trellis 3-bit) indexed-MoE GEMV — wave32 ────────────────────
    // 100 B blocks [f32 scale | 96 B 3-bit trellis], computed 1MAD codebook.

    /// QTIP3 decode gate_up (batch=1). Grid (M, K_TOP=8, 1), wave32.
    pub fn gemv_qtip3g256_moe_gate_up_k8_indexed(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_qtip3g256_moe_gate_up_indexed",
            kernels::GEMV_QTIP3G256_MOE_GATE_UP_INDEXED_SRC,
            "gemv_qtip3g256_moe_gate_up_k8_indexed",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        self.launch_kernargs(
            "gemv_qtip3g256_moe_gate_up_k8_indexed",
            [m as u32, moe_k8_slots(topk_indices), 1],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr xp, ptr ygp, ptr yup, i32 m_val, i32 k_val],
        )
    }

    /// QTIP3 batched gate_up. Grid (M, K_TOP, N), wave32.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_qtip3g256_moe_gate_up_k8_indexed_batched(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_qtip3g256_moe_gate_up_indexed_batched",
            kernels::GEMV_QTIP3G256_MOE_GATE_UP_INDEXED_BATCHED_SRC,
            "gemv_qtip3g256_moe_gate_up_k8_indexed_batched",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        self.launch_kernargs(
            "gemv_qtip3g256_moe_gate_up_k8_indexed_batched",
            [m as u32, k_top as u32, batch_size as u32],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr xp, ptr ygp, ptr yup, i32 m_val, i32 k_val, i32 kt_val],
        )
    }

    /// QTIP3 atomic-free batched down → expanded outputs [N × K_TOP × M].
    /// Follow with `moe_down_combine_k8_batched`. Grid (M, K_TOP, N), wave32.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_qtip3g256_moe_down_k8_indexed_batched_expanded(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        rot_batch: &GpuTensor,
        expert_outputs: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_qtip3g256_moe_down_k8_indexed_batched_expanded",
            kernels::GEMV_QTIP3G256_MOE_DOWN_K8_INDEXED_BATCHED_EXPANDED_SRC,
            "gemv_qtip3g256_moe_down_k8_indexed_batched_expanded",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let rbp = rot_batch.buf.as_ptr();
        let eop = expert_outputs.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        self.launch_kernargs(
            "gemv_qtip3g256_moe_down_k8_indexed_batched_expanded",
            [m as u32, k_top as u32, batch_size as u32],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr rbp, ptr eop, i32 m_val, i32 k_val, i32 kt_val],
        )
    }

    // ── Low-rank residual (LQER) correction — composes with any expert fmt ──

    /// Stage 1: `t[krank,:] = V_e·x` for each routed expert. `t` is [k_top × r].
    /// `x_stride`: 0 → all routed slots share the single `[k]` input `x`
    /// (gate_up); `k` → each slot reads its own `[k]` row at `x + krank*k`
    /// (down, where the per-expert intermediate differs).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_lowrank_moe_proj(
        &mut self,
        expert_v_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        x: &GpuTensor,
        t: &GpuTensor,
        r: usize,
        k: usize,
        k_top: usize,
        x_stride: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_lowrank_moe_proj",
            kernels::GEMV_LOWRANK_MOE_SRC,
            "gemv_lowrank_moe_proj",
        )?;
        let vp = expert_v_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let tp = t.buf.as_ptr();
        let r_val = r as i32;
        let k_val = k as i32;
        let xs_val = x_stride as i32;
        self.launch_kernargs(
            "gemv_lowrank_moe_proj",
            [k_top as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr vp, ptr ip, ptr xp, ptr tp, i32 r_val, i32 k_val, i32 xs_val],
        )
    }

    /// Stage 2: `out[krank,row] += U_e[row,:]·t[krank,:]`. `out` is [k_top × m].
    pub fn gemv_lowrank_moe_expand(
        &mut self,
        expert_u_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        t: &GpuTensor,
        out: &GpuTensor,
        m: usize,
        r: usize,
        k_top: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_lowrank_moe_expand",
            kernels::GEMV_LOWRANK_MOE_SRC,
            "gemv_lowrank_moe_expand",
        )?;
        let up = expert_u_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let tp = t.buf.as_ptr();
        let op = out.buf.as_ptr();
        let m_val = m as i32;
        let r_val = r as i32;
        self.launch_kernargs(
            "gemv_lowrank_moe_expand",
            [m as u32, k_top as u32, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr up, ptr ip, ptr tp, ptr op, i32 m_val, i32 r_val],
        )
    }

    /// HFQ4G128 (ParoQuant) variant of the atomic-free batched indexed
    /// MoE down. Same expanded-output contract as the HFQ4G256 sibling;
    /// caller must follow with `moe_down_combine_k8_batched` to fold the
    /// K_TOP slots into x_residual with topk_weights applied. wave32-only.
    #[allow(clippy::too_many_arguments)]
    /// N-batched indexed MoE gate_up GEMV for HFQ4G128 (ParoQuant routed
    /// experts). Sister of `gemv_hfq4g256_moe_gate_up_k8_indexed_batched`
    /// with 72 B/group stride. The caller MUST pre-rotate x using the
    /// layer's shared `gate_up` Givens sidecar (givens_rotate_to into
    /// x_rot_batch) before calling — this kernel is rotation-agnostic and
    /// just reads HFQ4G128 nibbles. Grid: (M, K_TOP, N) wave32.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_paro_q4g128_moe_gate_up_k8_indexed_batched(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_paro_q4g128_moe_gate_up_k8_indexed_batched",
            kernels::GEMV_PARO_Q4G128_MOE_GATE_UP_K8_INDEXED_BATCHED_SRC,
            "gemv_paro_q4g128_moe_gate_up_k8_indexed_batched",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        let bytes = batch_size * k_top * (crate::profile::gemv_hfq4g128_bytes(m, k) + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_paro_q4g128_moe_gate_up_k8_indexed_batched",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_paro_q4g128_moe_gate_up_k8_indexed_batched",
            [m as u32, k_top as u32, batch_size as u32],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr xp, ptr ygp, ptr yup, i32 m_val, i32 k_val, i32 kt_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    pub fn gemv_paro_q4g128_moe_down_k8_indexed_batched(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        rot_batch: &GpuTensor,
        expert_outputs: &GpuTensor, // [batch_size × k_top × m] f32
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_paro_q4g128_moe_down_k8_indexed_batched",
            kernels::GEMV_PARO_Q4G128_MOE_DOWN_K8_INDEXED_BATCHED_SRC,
            "gemv_paro_q4g128_moe_down_k8_indexed_batched",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let rbp = rot_batch.buf.as_ptr();
        let eop = expert_outputs.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        let bytes = batch_size * k_top * (crate::profile::gemv_hfq4g128_bytes(m, k) + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_paro_q4g128_moe_down_k8_indexed_batched",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_paro_q4g128_moe_down_k8_indexed_batched",
            [m as u32, k_top as u32, batch_size as u32],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr rbp, ptr eop, i32 m_val, i32 k_val, i32 kt_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Index-aware MoE gate_up GEMV for HFQ6G256-layout routed experts.
    /// Wave32 (RDNA) only — CDNA wave64 path stays on the residual_scaled
    /// kernel family. Used to keep mixed-kmap A3B (post-PR-199 alternating
    /// MQ4→MQ6 promotion) on the device-side top-K path under hipGraph
    /// capture.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_hfq6g256_moe_gate_up_k8_indexed(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_hfq6g256_moe_gate_up_indexed",
            kernels::GEMV_HFQ6G256_MOE_GATE_UP_INDEXED_SRC,
            "gemv_hfq6g256_moe_gate_up_k8_indexed",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        // HFQ6 uses 200 bytes/group vs HFQ4's 136. Bytes estimate scales
        // accordingly. Reuse the existing profile helper with a 200/136
        // ratio so timer estimates are roughly correct.
        let hfq4_bytes = crate::profile::gemv_hfq4g256_bytes(m, k);
        let bytes = 8 * (hfq4_bytes * 200 / 136 + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq6g256_moe_gate_up_k8_indexed",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_hfq6g256_moe_gate_up_k8_indexed",
            [m as u32, moe_k8_slots(topk_indices), 1],
            [32u32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr xp, ptr ygp, ptr yup, i32 m_val, i32 k_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// HFQ6G256 counterpart to `gemv_hfq4g256_moe_gate_up_k8_indexed_batched`.
    /// N-batched indexed MoE gate_up GEMV for 6-bit (200 B/group) routed
    /// experts. Same kernarg + grid (M, K_TOP, N) + gate/up output split as
    /// the HFQ4 sibling; only the per-group dequant differs (handled inside
    /// the kernel). Wave32 (RDNA) only — no wave64 variant.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_hfq6g256_moe_gate_up_k8_indexed_batched(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        x: &GpuTensor,
        y_gate: &GpuTensor,
        y_up: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_hfq6g256_moe_gate_up_indexed_batched",
            kernels::GEMV_HFQ6G256_MOE_GATE_UP_INDEXED_BATCHED_SRC,
            "gemv_hfq6g256_moe_gate_up_k8_indexed_batched",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let ygp = y_gate.buf.as_ptr();
        let yup = y_up.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        // 200 vs 136 B/group: scale the HFQ4 byte estimate by 200/136.
        let hfq4_bytes = crate::profile::gemv_hfq4g256_bytes(m, k);
        let bytes = batch_size * k_top * (hfq4_bytes * 200 / 136 + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq6g256_moe_gate_up_k8_indexed_batched",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_hfq6g256_moe_gate_up_k8_indexed_batched",
            [m as u32, k_top as u32, batch_size as u32],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr xp, ptr ygp, ptr yup, i32 m_val, i32 k_val, i32 kt_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// HFQ6G256 counterpart to `gemv_hfq4g256_moe_down_k8_indexed_batched_expanded`.
    /// Atomic-free expand-then-combine for the MoE down step. Pairs with
    /// `moe_down_combine_k8_batched` (dtype-independent — operates on the
    /// f32 expanded buffer). Wave32 (RDNA) only.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_hfq6g256_moe_down_k8_indexed_batched_expanded(
        &mut self,
        expert_ptrs: &GpuTensor,
        topk_indices: &GpuTensor,
        rot_batch: &GpuTensor,
        expert_outputs: &GpuTensor,
        m: usize,
        k: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_hfq6g256_moe_down_k8_indexed_batched_expanded",
            kernels::GEMV_HFQ6G256_MOE_DOWN_K8_INDEXED_BATCHED_EXPANDED_SRC,
            "gemv_hfq6g256_moe_down_k8_indexed_batched_expanded",
        )?;
        let pp = expert_ptrs.buf.as_ptr();
        let ip = topk_indices.buf.as_ptr();
        let rbp = rot_batch.buf.as_ptr();
        let eop = expert_outputs.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let kt_val = k_top as i32;
        let hfq4_bytes = crate::profile::gemv_hfq4g256_bytes(m, k);
        let bytes = batch_size * k_top * (hfq4_bytes * 200 / 136 + m * 4);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "gemv",
            "gemv_hfq6g256_moe_down_k8_indexed_batched_expanded",
            bytes,
        );
        let result = self.launch_kernargs(
            "gemv_hfq6g256_moe_down_k8_indexed_batched_expanded",
            [m as u32, k_top as u32, batch_size as u32],
            [32, 1, 1],
            0,
            &kernargs![ptr pp, ptr ip, ptr rbp, ptr eop, i32 m_val, i32 k_val, i32 kt_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// y = A_q8_0 * x (quantized GEMV for Q8_0)
    pub fn gemv_q8_0(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let a_ptr = a_raw.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;

        // One kernarg list shared across the wide / narrow launch arms below.
        let args = kernargs![ptr a_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val];

        // Adaptive dispatch: wide kernel for small K (more threads per row),
        // narrow kernel for large K (more blocks, better occupancy).
        if k <= 1536 {
            self.ensure_kernel(
                "gemv_q8_0_wide",
                kernels::GEMV_Q8_0_WIDE_SRC,
                "gemv_q8_0_wide",
            )?;
            let block_size = 64u32; // 2 warps, each processes one row
            let grid = ((m + 1) / 2) as u32; // ceil(M/2)
            return self.launch_kernargs(
                "gemv_q8_0_wide",
                [grid, 1, 1],
                [block_size, 1, 1],
                0,
                &args,
            );
        }

        // Multi-row register-blocked variant (HIPFIRE_GEMV_MROW): each wave owns
        // ZMROW=8 rows and interleaves their loads for ~8× memory-level parallelism.
        // The single-row kernel is latency-bound on huge M (lm_head): max clocks +
        // 100% busy yet ~24% of peak BW (docs/perf EXP-22).
        if std::env::var("HIPFIRE_GEMV_MROW").is_ok() {
            self.ensure_kernel(
                "gemv_q8_0_mrow",
                kernels::GEMV_Q8_0_MROW_SRC,
                "gemv_q8_0_mrow",
            )?;
            let grid = (m.div_ceil(8) as u32).min(8192);
            return self.launch_kernargs("gemv_q8_0_mrow", [grid, 1, 1], [32, 1, 1], 0, &args);
        }
        self.ensure_kernel("gemv_q8_0", kernels::GEMV_Q8_0_SRC, "gemv_q8_0")?;
        let block_size = 32u32;
        // Cap the grid and grid-stride over rows: at huge M (lm_head, 262k rows)
        // dispatching one workgroup/row dominates. 8192 blocks saturate the GPU while
        // slashing the command-processor dispatch cost.
        let grid = (m as u32).min(8192);
        self.launch_kernargs("gemv_q8_0", [grid, 1, 1], [block_size, 1, 1], 0, &args)
    }
    /// y = A_q8hfq * x (split-metadata Q8 GEMV, row_stride = padded row bytes)
    pub fn gemv_q8hfq(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        row_stride: usize,
    ) -> HipResult<()> {
        // The ONLY GEMV whose addressing depends on a caller-supplied stride:
        // `row_base = A + row * row_stride`. A wrong value — 0 above all, the
        // default a hand-rolled `WeightRef` literal carries — makes every output
        // row dot WEIGHT ROW 0 and still return success. Validate here, at the one
        // place that consumes it, rather than auditing every literal that builds a
        // `WeightRef`.
        let expected = hipfire_gpu_types::q8hfq_row_stride(k);
        if row_stride != expected {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "gemv_q8hfq: row_stride={row_stride} but the Q8HFQ layout for \
                     K={k} is {expected} bytes/row — the caller lost the weight's \
                     stride. Build the WeightRef from WeightTensor::dispatch_ref \
                     instead of a literal."
                ),
            ));
        }
        self.bind_thread()?;
        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;
        let mut rs_val = row_stride as i32;

        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
            &mut rs_val as *mut _ as *mut c_void,
        ];

        if k <= 1536 {
            self.ensure_kernel(
                "gemv_q8hfq_wide",
                kernels::GEMV_Q8HFQ_WIDE_SRC,
                "gemv_q8hfq_wide",
            )?;
            let func = &self.functions["gemv_q8hfq_wide"];
            let block_size = 64u32;
            let grid = ((m + 1) / 2) as u32;
            return unsafe {
                self.hip
                    .launch_kernel(func, [grid, 1, 1], [block_size, 1, 1], 0, None, &mut params)
            };
        }

        self.ensure_kernel("gemv_q8hfq", kernels::GEMV_Q8HFQ_SRC, "gemv_q8hfq")?;
        let func = &self.functions["gemv_q8hfq"];
        unsafe {
            self.hip
                .launch_kernel(func, [m as u32, 1, 1], [32, 1, 1], 0, None, &mut params)
        }
    }
    /// y = A_q6k * x (quantized GEMV for Q6_K)
    pub fn gemv_q6k(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv_q6k", kernels::GEMV_Q6K_SRC, "gemv_q6k")?;
        let func = &self.functions["gemv_q6k"];

        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;

        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];

        let block_size = 256u32;
        let shared_mem = block_size * 4;
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// y = A_q4f16 * x (RDNA-native Q4_F16 GEMV, group size 64)
    /// a_raw: raw Q4_F16_G64 bytes on GPU, x: F32 input, y: F32 output
    /// Block: 36 bytes per 64 elements. K must be multiple of 64.
    /// Uses 128 threads (4 warps) with shared memory reduction for increased MLP.
    pub fn gemv_q4f16_g64(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_q4f16_g64",
            kernels::GEMV_Q4F16_G64_SRC,
            "gemv_q4f16_g64",
        )?;
        let func = &self.functions["gemv_q4f16_g64"];

        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;

        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];

        let block_size = 32u32; // single warp — no shared memory
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [block_size, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// y = A_q4f16 * x (256-thread wide variant for occupancy testing)
    /// Element-strided access pattern matching F32 GEMV. Shared memory reduction.
    pub fn gemv_q4f16_g64_wide(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_q4f16_g64_wide",
            kernels::GEMV_Q4F16_G64_WIDE_SRC,
            "gemv_q4f16_g64_wide",
        )?;
        let func = &self.functions["gemv_q4f16_g64_wide"];

        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;

        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];

        let block_size = 256u32;
        let shared_mem = block_size * 4; // one float per thread
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// y = A_q4f16 * x (RDNA-native Q4_F16 GEMV, group size 32)
    /// Block: 20 bytes per 32 elements. K must be multiple of 32.
    pub fn gemv_q4f16_g32(
        &mut self,
        a_raw: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_q4f16_g32",
            kernels::GEMV_Q4F16_G32_SRC,
            "gemv_q4f16_g32",
        )?;
        let func = &self.functions["gemv_q4f16_g32"];

        let mut a_ptr = a_raw.buf.as_ptr();
        let mut x_ptr = x.buf.as_ptr();
        let mut y_ptr = y.buf.as_ptr();
        let mut m_val = m as i32;
        let mut k_val = k as i32;

        let mut params: Vec<*mut c_void> = vec![
            &mut a_ptr as *mut _ as *mut c_void,
            &mut x_ptr as *mut _ as *mut c_void,
            &mut y_ptr as *mut _ as *mut c_void,
            &mut m_val as *mut _ as *mut c_void,
            &mut k_val as *mut _ as *mut c_void,
        ];

        let block_size = 32u32;
        unsafe {
            self.hip.launch_kernel(
                func,
                [m as u32, 1, 1],
                [block_size, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Generic GEMV F16×F16 → F32: `w` [M,K], `x` [K], `y` [M]. gfx1103 wave32.
    pub fn gemv_f16_f32(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.launch_gemv_generic("gemv_f16_f32", kernels::GEMV_F16_F32_SRC, w, x, y, m, k)
    }
    /// Generic GEMV F16×F16 → F16: `w` [M,K], `x` [K], `y` [M]. gfx1103 wave32.
    pub fn gemv_f16_f16(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.launch_gemv_generic("gemv_f16_f16", kernels::GEMV_F16_F16_SRC, w, x, y, m, k)
    }
    /// Generic GEMV BF16×BF16 → F32: `w` [M,K], `x` [K], `y` [M]. gfx1103 wave32.
    pub fn gemv_bf16_f32(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.launch_gemv_generic("gemv_bf16_f32", kernels::GEMV_BF16_F32_SRC, w, x, y, m, k)
    }

    /// Per-row symmetric Q4 GEMV (coarse lm_head scorer): `w4` [M, K/2] bytes +
    /// `scale` [M], `x` [K] f32 → `y` [M] f32. Grid capped + strided over rows.
    /// BF16 weight x **F32** activation -> F32. The bf16 analogue of
    /// `gemv_f16_xf32_residual`.
    ///
    /// Prefer this over [`Self::gemv_bf16_f32`] whenever the activation is
    /// already f32, which in the decode path it always is: staging x down to
    /// bf16 costs rel rms 3.4e-4 (worst rel 1.6e-3) at 128256 x 2048 and buys
    /// nothing, since x is K elements against an M x K weight read.
    pub fn gemv_bf16_xf32(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        // Calibration tap. BF16 is excluded from the `weight_gemv` wrapper tap
        // (`capture_at_weight_gemv_wrapper`) on the premise that it terminates
        // in the capture-aware `gemm_bf16_x_bf16_wmma_labeled` — true for
        // batched GEMM, but NOT here: at batch=1 the gemv family routes
        // `KernelKey::GemvBf16` straight to this kernel. Without this the only
        // bf16 linear that reaches `weight_gemv` at batch 1 (w_down, via
        // `weight_gemv_residual`'s generic tail) gets no Hessian/imatrix, so
        // bf16-sourced calibs came out with mlp.down_proj missing entirely.
        // `gemv_f16_xf32` has always tapped here; bf16 just never did.
        self.maybe_capture_activation(w, x, 1, k);
        // K = 2048 / 2560 / 4096: every load of a lane hoisted, 8 rows a block
        // (bit-identical; HIPFIRE_BF16_XF32_H=0 keeps the loop kernel).
        static H: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let h = *H.get_or_init(|| std::env::var("HIPFIRE_BF16_XF32_H").map_or(true, |v| v != "0"));
        let func = match k {
            2048 => "gemv_bf16_xf32_h8",
            2560 => "gemv_bf16_xf32_h10",
            4096 => "gemv_bf16_xf32_h16",
            _ => "",
        };
        if h && !func.is_empty() {
            self.bind_thread()?;
            self.ensure_kernel(func, kernels::GEMV_BF16_XF32_SRC, func)?;
            return self.launch_kernargs(
                func,
                [m.div_ceil(8) as u32, 1, 1],
                [256, 1, 1],
                0,
                &kernargs![ptr w.buf.as_ptr(), ptr x.buf.as_ptr(), ptr y.buf.as_ptr(),
                           i32 m as i32, i32 k as i32],
            );
        }
        self.launch_gemv_generic("gemv_bf16_xf32", kernels::GEMV_BF16_XF32_SRC, w, x, y, m, k)
    }

    pub fn gemv_q4sym_f32(
        &mut self,
        w4: &GpuTensor,
        scale: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_q4sym_f32",
            kernels::GEMV_Q4SYM_F32_SRC,
            "gemv_q4sym_f32",
        )?;
        let (w4p, sp, xp, yp) = (
            w4.buf.as_ptr(),
            scale.buf.as_ptr(),
            x.buf.as_ptr(),
            y.buf.as_ptr(),
        );
        let (mv, kv) = (m as i32, k as i32);
        // One block per row (like gemv_bf16_f32) for full memory-level parallelism.
        // Capping the grid + row-striding serialized 32 rows/block → ~105 GB/s vs
        // ~170 at grid=M. The kernel still grid-strides, so a cap stays correct.
        let grid = (m as u32).max(1);
        self.launch_kernargs(
            "gemv_q4sym_f32",
            [grid, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr w4p, ptr sp, ptr xp, ptr yp, i32 mv, i32 kv],
        )
    }

    /// Per-row symmetric Q2 GEMV (aggressive coarse lm_head scorer): `w2` [M, K/4]
    /// bytes + `scale` [M], `x` [K] f32 → `y` [M] f32. Grid capped + row-strided.
    /// [`Self::gemv_q2l_f32`] for `n` rows of `x` (`[n][k]`) into `y`
    /// (`[n][m]`): K = 2560 reads the 2-bit rows once per 4 x rows (x staged in
    /// LDS); other K run the one-row kernel per row.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q2l_f32_rows(
        &mut self,
        w2: &GpuTensor,
        scale: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        let mut r0 = 0;
        while r0 < n {
            let nr = (n - r0).min(4);
            let xr = x.sub_offset(r0 * k, nr * k);
            let yr = y.sub_offset(r0 * m, nr * m);
            if nr == 1 || (k != 2560 && k != 2048) {
                for r in 0..nr {
                    self.gemv_q2l_f32(
                        w2,
                        scale,
                        &xr.sub_offset(r * k, k),
                        &yr.sub_offset(r * m, m),
                        m,
                        k,
                    )?;
                }
            } else {
                let func = [
                    [
                        "gemv_q2l_f32_rows5_2",
                        "gemv_q2l_f32_rows5_3",
                        "gemv_q2l_f32_rows5_4",
                    ],
                    [
                        "gemv_q2l_f32_rows4_2",
                        "gemv_q2l_f32_rows4_3",
                        "gemv_q2l_f32_rows4_4",
                    ],
                ][(k == 2048) as usize][nr - 2];
                self.bind_thread()?;
                self.ensure_kernel("gemv_q2sym_f32", kernels::GEMV_Q2SYM_F32_SRC, func)?;
                // Persistent 1024-thread blocks: the staged x (up to 51 KB of
                // LDS) serves 32 waves, where 256-thread blocks left one
                // 8-wave block per CU and the scorer latency-bound.
                let grid = std::env::var("HIPFIRE_Q2SYM_ROWS_GRID")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(40u32);
                self.launch_kernargs(
                    func,
                    [grid, 1, 1],
                    [1024, 1, 1],
                    0,
                    &kernargs![ptr w2.buf.as_ptr(), ptr scale.buf.as_ptr(), ptr xr.buf.as_ptr(),
                               ptr yr.buf.as_ptr(), i32 m as i32],
                )?;
            }
            r0 += nr;
        }
        Ok(())
    }

    pub fn gemv_q2sym_f32(
        &mut self,
        w2: &GpuTensor,
        scale: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.gemv_q2_launch(false, w2, scale, x, y, m, k)
    }

    /// [`Self::gemv_q2sym_f32`] over the Lloyd grid (code n -> 2n-3, the
    /// symmetric 4-level Gaussian quantizer) the shared two-stage lm_head
    /// tier is built with.
    pub fn gemv_q2l_f32(
        &mut self,
        w2: &GpuTensor,
        scale: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.gemv_q2_launch(true, w2, scale, x, y, m, k)
    }

    /// 1-bit sign tier scorer (`gemv_q1_f32_xs5`, K = 2560 only): `w1` is the
    /// lane-major packing `build_lmhead_coarse_rows` writes for `bits == 1`.
    pub fn gemv_q1_f32(
        &mut self,
        w1: &GpuTensor,
        scale: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let func = match k {
            2560 => "gemv_q1_f32_xs5",
            2048 => "gemv_q1_f32_xs4",
            _ => panic!("gemv_q1_f32: K {k} (kernels for 2048 and 2560)"),
        };
        self.ensure_kernel("gemv_q2sym_f32", kernels::GEMV_Q2SYM_F32_SRC, func)?;
        let (wp, sp, xp, yp) = (
            w1.buf.as_ptr(),
            scale.buf.as_ptr(),
            x.buf.as_ptr(),
            y.buf.as_ptr(),
        );
        let (mv, kv) = (m as i32, k as i32);
        self.launch_kernargs(
            func,
            [(m.div_ceil(32) as u32).clamp(1, 1024), 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr wp, ptr sp, ptr xp, ptr yp, i32 mv, i32 kv],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_q2_launch(
        &mut self,
        lloyd: bool,
        w2: &GpuTensor,
        scale: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (w2p, sp, xp, yp) = (
            w2.buf.as_ptr(),
            scale.buf.as_ptr(),
            x.buf.as_ptr(),
            y.buf.as_ptr(),
        );
        let (mv, kv) = (m as i32, k as i32);
        // K = 2560 (and Lloyd at 2048): the x-stationary kernel (x slice in registers, 4 rows in
        // flight per wave); HIPFIRE_Q2SYM_XS=0 keeps the one-wave-per-row one.
        let xs = std::env::var("HIPFIRE_Q2SYM_XS").map_or(true, |v| v != "0");
        if xs && (k == 2560 || (k == 2048 && lloyd)) {
            let func = match (k, lloyd) {
                (2048, _) => "gemv_q2l_f32_xs4",
                (_, true) => "gemv_q2l_f32_xs5",
                _ => "gemv_q2sym_f32_xs5",
            };
            self.ensure_kernel("gemv_q2sym_f32", kernels::GEMV_Q2SYM_F32_SRC, func)?;
            return self.launch_kernargs(
                func,
                [(m.div_ceil(32) as u32).clamp(1, 1024), 1, 1],
                [256, 1, 1],
                0,
                &kernargs![ptr w2p, ptr sp, ptr xp, ptr yp, i32 mv, i32 kv],
            );
        }
        // One block per row (see gemv_q4sym_f32) — grid=M for full MLP, not capped.
        let func = if lloyd {
            "gemv_q2l_f32"
        } else {
            "gemv_q2sym_f32"
        };
        self.ensure_kernel("gemv_q2sym_f32", kernels::GEMV_Q2SYM_F32_SRC, func)?;
        self.launch_kernargs(
            func,
            [(m as u32).max(1), 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr w2p, ptr sp, ptr xp, ptr yp, i32 mv, i32 kv],
        )
    }
    /// Fine pass of the two-stage lm_head: exact bf16 dot for `k_sel` shortlisted
    /// rows of `w` [V,H] against `xb` [H] (bf16), scatter-written to `out[idx[k]]`.
    /// `out` must be pre-filled with -inf (unselected vocab → dropped by softmax).
    /// Compact-resident Opus twin of [`Self::gemv_bf16_gather_f32`]: exact
    /// W4A16 rescore of a shortlist of rows straight out of the OqPlusCompact
    /// blocks, so the two-stage lm_head needs no expanded fine tier. `x` must be
    /// the SAME FWHT-rotated activation the coarse tier was scored with.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq_compact_gather_f32(
        &mut self,
        w: &GpuTensor,
        idx: &GpuTensor,
        x: &GpuTensor,
        out: &GpuTensor,
        k_sel: usize,
        vocab: usize,
        k: usize,
        block_stride: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_oq_compact_gather_f32",
            kernels::GEMV_OQ_COMPACT_GATHER_F32_SRC,
            "gemv_oq_compact_gather_f32",
        )?;
        let (wp, ip, xp, op) = (
            w.buf.as_ptr(),
            idx.buf.as_ptr(),
            x.buf.as_ptr(),
            out.buf.as_ptr(),
        );
        let (sv, vv, kv, bs) = (k_sel as i32, vocab as i32, k as i32, block_stride as i32);
        let grid = (k_sel as u32).clamp(1, 8192);
        self.launch_kernargs(
            "gemv_oq_compact_gather_f32",
            [grid, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr wp, ptr ip, ptr xp, ptr op, i32 sv, i32 vv, i32 kv, i32 bs],
        )
    }
    /// Fine pass of the two-stage lm_head for a Q8_0 head: `out[idx[k]] =
    /// W[idx[k]] . x` for the `k_sel` shortlisted rows (`out` pre-filled -inf).
    pub fn gemv_q8_0_gather_f32(
        &mut self,
        w: &GpuTensor,
        idx: &GpuTensor,
        x: &GpuTensor,
        out: &GpuTensor,
        k_sel: usize,
        h: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_bf16_gather_f32",
            kernels::GEMV_BF16_GATHER_F32_SRC,
            "gemv_q8_0_gather_f32",
        )?;
        self.launch_kernargs(
            "gemv_q8_0_gather_f32",
            [(k_sel as u32).min(8192), 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr w.buf.as_ptr(), ptr idx.buf.as_ptr(), ptr x.buf.as_ptr(),
                       ptr out.buf.as_ptr(), i32 k_sel as i32, i32 h as i32],
        )
    }

    pub fn gemv_bf16_gather_f32(
        &mut self,
        w: &GpuTensor,
        idx: &GpuTensor,
        xb: &GpuTensor,
        out: &GpuTensor,
        k_sel: usize,
        h: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_bf16_gather_f32",
            kernels::GEMV_BF16_GATHER_F32_SRC,
            "gemv_bf16_gather_f32",
        )?;
        let (wp, ip, xp, op) = (
            w.buf.as_ptr(),
            idx.buf.as_ptr(),
            xb.buf.as_ptr(),
            out.buf.as_ptr(),
        );
        let (kv, hv) = (k_sel as i32, h as i32);
        let grid = (k_sel as u32).min(8192);
        self.launch_kernargs(
            "gemv_bf16_gather_f32",
            [grid, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr wp, ptr ip, ptr xp, ptr op, i32 kv, i32 hv],
        )
    }
    /// GPU top-K pass 1/4: global min/max of `coarse` [V] as order-preserving u32 keys,
    /// written to the tail of `stats` (`stats[nbins]` = ~min, `stats[nbins+1]` = max,
    /// both init 0). See kernels/src/lmhead_coarse_minmax.hip.
    pub fn lmhead_coarse_minmax(
        &mut self,
        coarse: &GpuTensor,
        stats: &GpuTensor,
        v: usize,
        nbins: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "lmhead_coarse_minmax",
            kernels::LMHEAD_COARSE_MINMAX_SRC,
            "lmhead_coarse_minmax",
        )?;
        let (cp, sp) = (coarse.buf.as_ptr(), stats.buf.as_ptr());
        let (vv, nb) = (v as i32, nbins as i32);
        let grid = ((v as u32).div_ceil(256)).clamp(1, 2048);
        self.launch_kernargs(
            "lmhead_coarse_minmax",
            [grid, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr cp, i32 vv, ptr sp, i32 nb],
        )
    }

    /// GPU top-K pass 2/4: histogram `coarse` [V] into `stats[0..nbins)` linear bins over
    /// the key range read from `stats[nbins..nbins+2]` (device-side, no host round-trip).
    /// `stats` bins pre-zeroed. See kernels/src/lmhead_coarse_hist.hip.
    pub fn lmhead_coarse_hist(
        &mut self,
        coarse: &GpuTensor,
        stats: &GpuTensor,
        v: usize,
        nbins: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "lmhead_coarse_hist",
            kernels::LMHEAD_COARSE_HIST_SRC,
            "lmhead_coarse_hist",
        )?;
        let (cp, sp) = (coarse.buf.as_ptr(), stats.buf.as_ptr());
        let (vv, nb) = (v as i32, nbins as i32);
        let grid = ((v as u32).div_ceil(256)).clamp(1, 2048);
        self.launch_kernargs(
            "lmhead_coarse_hist",
            [grid, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr cp, i32 vv, ptr sp, i32 nb],
        )
    }

    /// GPU top-K pass 3/4: the threshold, from the histogram in `stats`, on the
    /// device. See kernels/src/lmhead_coarse_compact.hip.
    pub fn lmhead_coarse_tau(
        &mut self,
        stats: &GpuTensor,
        nbins: usize,
        kk: usize,
        cap: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "lmhead_coarse_compact",
            kernels::LMHEAD_COARSE_COMPACT_SRC,
            "lmhead_coarse_tau",
        )?;
        self.launch_kernargs(
            "lmhead_coarse_tau",
            [1, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr stats.buf.as_ptr(), i32 nbins as i32, i32 kk as i32, i32 cap as i32],
        )
    }

    /// GPU top-K pass 4/4: compact the indices with key >= the threshold in
    /// `stats` into `idx` (at most `cap`). See kernels/src/lmhead_coarse_compact.hip.
    pub fn lmhead_coarse_compact(
        &mut self,
        coarse: &GpuTensor,
        stats: &GpuTensor,
        idx: &GpuTensor,
        v: usize,
        nbins: usize,
        cap: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "lmhead_coarse_compact",
            kernels::LMHEAD_COARSE_COMPACT_SRC,
            "lmhead_coarse_compact",
        )?;
        let grid = ((v as u32).div_ceil(256)).clamp(1, 2048);
        self.launch_kernargs(
            "lmhead_coarse_compact",
            [grid, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr coarse.buf.as_ptr(), i32 v as i32, ptr stats.buf.as_ptr(),
                       i32 nbins as i32, ptr idx.buf.as_ptr(), i32 cap as i32],
        )
    }

    /// Generic GEMV BF16×BF16 → BF16: `w` [M,K], `x` [K], `y` [M]. gfx1103 wave32.
    pub fn gemv_bf16_bf16(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.launch_gemv_generic("gemv_bf16_bf16", kernels::GEMV_BF16_BF16_SRC, w, x, y, m, k)
    }

    /// Plain-BF16 GEMV with the same 8-elements-per-lane access shape as
    /// [`Self::gemv_bf16l3`]. Same maths as [`Self::gemv_bf16_bf16`]; exists as
    /// the like-for-like baseline that separates the BF16L3 compression win
    /// from the coalescing win. Requires `k % 256 == 0`.
    pub fn gemv_bf16_vec8(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        assert_eq!(
            k % 256,
            0,
            "gemv_bf16_vec8 requires K % 256 == 0, got K={k}"
        );
        self.launch_gemv_generic("gemv_bf16_vec8", kernels::GEMV_BF16_VEC8_SRC, w, x, y, m, k)
    }

    /// GEMV against BF16L3-compressed weights, decoded in-kernel: `w` is the
    /// packed payload of the logical [M,K] BF16 matrix (see
    /// `hipfire_primitives::bf16_lut3`), `x` [K] BF16, `y` [M] BF16.
    ///
    /// Bit-identical to [`Self::gemv_bf16_bf16`] on the same weights — the
    /// format is lossless — while reading ~1.38× fewer weight bytes.
    ///
    /// `k` must be a multiple of `bf16_lut3::BLOCK` (256): the format blocks the
    /// flattened tensor, so rows begin on a block boundary only then.
    pub fn gemv_bf16l3(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        assert_eq!(k % 256, 0, "gemv_bf16l3 requires K % 256 == 0, got K={k}");
        self.launch_gemv_generic("gemv_bf16l3", kernels::GEMV_BF16L3_SRC, w, x, y, m, k)
    }
    /// BF16L3 weight x **F32** activation -> F32. Mixed-precision
    /// [`Self::gemv_bf16l3`].
    ///
    /// Prefer this for an lm_head: `gemv_bf16l3` rounds both the activation and
    /// the logits to bf16, and neither is necessary — x is K elements against
    /// an M x K weight read, so reading it as f32 costs no bandwidth.
    pub fn gemv_bf16l3_xf32(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        assert_eq!(
            k % 256,
            0,
            "gemv_bf16l3_xf32 requires K % 256 == 0, got K={k}"
        );
        self.launch_gemv_generic(
            "gemv_bf16l3_xf32",
            kernels::GEMV_BF16L3_XF32_SRC,
            w,
            x,
            y,
            m,
            k,
        )
    }

    /// BF16L3 weight × F32 activations → F32, batched over `n` columns.
    ///
    /// `x` is [n, k] and `y` is [n, m], both row-major per column — the layout a
    /// per-position logits buffer already has. Bit-identical to calling
    /// [`Self::gemv_bf16l3_xf32`] once per column, but the decode and the weight
    /// read are shared across a tile of columns instead of repeated per column.
    ///
    /// The GEMV form reads the whole packed matrix per output column, which on
    /// an lm_head is 367 MB per position. Tiling columns cuts that by the tile
    /// width; the kernel's `BF16L3_NT` (8) sets it, and this loops the tiles.
    pub fn gemm_bf16l3_xf32(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        assert_eq!(
            k % 256,
            0,
            "gemm_bf16l3_xf32 requires K % 256 == 0, got K={k}"
        );
        if n == 0 {
            return Ok(());
        }
        self.bind_thread()?;
        self.ensure_kernel(
            "gemm_bf16l3_xf32",
            kernels::GEMM_BF16L3_XF32_SRC,
            "gemm_bf16l3_xf32",
        )?;
        const NT: usize = 32; // must match BF16L3_NT in the kernel
        let wp = w.buf.as_ptr();
        let xp = x.buf.as_ptr();
        let yp = y.buf.as_ptr();
        let mi = m as i32;
        let ki = k as i32;
        let ni = n as i32;
        let bytes = crate::profile::hfq4g256_weight_bytes(m, k);
        let timer = crate::profile::begin_timer(&self.hip, "gemm", "gemm_bf16l3_xf32", bytes);
        let mut col = 0usize;
        let mut result = Ok(());
        while col < n {
            let cols = NT.min(n - col);
            let cb = col as i32;
            let nc = cols as i32;
            result = self.launch_kernargs(
                "gemm_bf16l3_xf32",
                [m as u32, 1, 1],
                [32, 1, 1],
                0,
                &kernargs![ptr wp, ptr xp, ptr yp, i32 mi, i32 ki, i32 ni, i32 cb, i32 nc],
            );
            if result.is_err() {
                break;
            }
            col += cols;
        }
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// BF16L3 weight × F32 activations → F32 via WMMA, decoding each A fragment
    /// in-kernel. `x` is [n, k] F32 (staged to BF16 like the plain-BF16 path),
    /// `y` is [n, m] F32.
    ///
    /// Same tiling and the same `wmma_f32_16x16x16_bf16` compute as
    /// `gemm_bf16_x_bf16_wmma_gfx1151_m128` — LUT3 is treated purely as a
    /// storage format, so this reads 1.38x fewer weight bytes for identical
    /// math, instead of competing with WMMA using scalar FMAs the way
    /// [`Self::gemm_bf16l3_xf32`] does.
    pub fn gemm_bf16l3_wmma(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        assert_eq!(
            k % 256,
            0,
            "gemm_bf16l3_wmma requires K % 256 == 0, got K={k}"
        );
        if n == 0 {
            return Ok(());
        }
        self.bind_thread()?;
        self.ensure_kernel(
            "gemm_bf16l3_wmma_m128",
            kernels::GEMM_BF16L3_XF32_SRC,
            "gemm_bf16l3_wmma_m128",
        )?;
        let wp = w.buf.as_ptr();
        let xp = self.ensure_bf16_x(x, n * k)?;
        let yp = y.buf.as_ptr();
        let mi = m as i32;
        let ki = k as i32;
        let bi = n as i32;
        let grid_m = m.div_ceil(128) as u32;
        let grid_b = n.div_ceil(16) as u32;
        let bytes = crate::profile::hfq4g256_weight_bytes(m, k);
        let timer = crate::profile::begin_timer(&self.hip, "gemm", "gemm_bf16l3_wmma", bytes);
        let result = self.launch_kernargs(
            "gemm_bf16l3_wmma_m128",
            [grid_m, grid_b, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr wp, ptr xp, ptr yp, i32 mi, i32 ki, i32 bi],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// [`Self::gemm_bf16l3_wmma`] with the decode done cooperatively by the
    /// whole wave into an LDS A-tile, rather than each lane decoding its own
    /// fragment.
    ///
    /// The per-lane form decodes every element twice (lanes 0-15 and 16-31 map
    /// to the same rows) and walks 16 dependent cursor steps; this decodes each
    /// element once with 8 independent steps per lane, as `gemv_bf16l3_xf32`
    /// does. The A-tile costs 8 KB of LDS per warp, so this runs 4 warps and 64
    /// rows per block instead of 8 and 128.
    pub fn gemm_bf16l3_wmma_coop(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> HipResult<()> {
        assert_eq!(
            k % 256,
            0,
            "gemm_bf16l3_wmma_coop requires K % 256 == 0, got K={k}"
        );
        if n == 0 {
            return Ok(());
        }
        self.bind_thread()?;
        self.ensure_kernel(
            "gemm_bf16l3_wmma_coop",
            kernels::GEMM_BF16L3_XF32_SRC,
            "gemm_bf16l3_wmma_coop",
        )?;
        let wp = w.buf.as_ptr();
        let xp = self.ensure_bf16_x(x, n * k)?;
        let yp = y.buf.as_ptr();
        let mi = m as i32;
        let ki = k as i32;
        let bi = n as i32;
        let grid_m = m.div_ceil(64) as u32;
        let grid_b = n.div_ceil(16) as u32;
        let bytes = crate::profile::hfq4g256_weight_bytes(m, k);
        let timer = crate::profile::begin_timer(&self.hip, "gemm", "gemm_bf16l3_wmma_coop", bytes);
        let result = self.launch_kernargs(
            "gemm_bf16l3_wmma_coop",
            [grid_m, grid_b, 1],
            [128, 1, 1],
            0,
            &kernargs![ptr wp, ptr xp, ptr yp, i32 mi, i32 ki, i32 bi],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Generic GEMV signed-INT8×INT8 → INT32: `w` [M,K], `x` [K], `y` [M].
    pub fn gemv_iu8_i32(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.launch_gemv_generic("gemv_iu8_i32", kernels::GEMV_IU8_I32_SRC, w, x, y, m, k)
    }
    /// Generic GEMV signed-INT4×INT4 → INT32: `w` [M,K/2], `x` [K/2] (packed
    /// nibbles), `y` [M]. `k` is the logical K. gfx1103 wave32.
    pub fn gemv_iu4_i32(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.launch_gemv_generic("gemv_iu4_i32", kernels::GEMV_IU4_I32_SRC, w, x, y, m, k)
    }
    /// Opus Quant W4A16 DECODE GEMV (batch=1): one wave32 per output row, no
    /// WMMA N-tile waste. `w_i4`/`w_scales` are the combined-buffer base +
    /// sub_offset scale view; `x_f32` is the full-precision rotated activation.
    /// `group` must be 256.
    #[allow(clippy::too_many_arguments)]
    /// Oq4G256 GEMV, `nr <= 4` activation rows, `K % 1024 == 0`: four weight
    /// rows a wave from one register copy of x (gemv_rows.hip), where the
    /// one-row-a-wave kernels re-read x from cache per weight row. Flash-Next's
    /// hyper-connection mix-down (320 x 10240), gfx1151 cache-cold: 2 rows
    /// 18.2 -> 12.2 us (gemv_oq4_rows_v2), 1 row 13.5 -> 11.6 us
    /// (gemv_oq4_grouped_sk). Row groups split over S waves toward ~2K waves; S
    /// divides the row's 1024-weight chunks (K = 10240 splits 2 ways: split 8
    /// ways, unevenly, it took 13.9 us).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq4_rows_w4(
        &mut self,
        w: &GpuTensor,
        ws: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        nr: usize,
    ) -> HipResult<()> {
        assert!(oq4_rows_w4_ok(k, nr), "gemv_oq4_rows_w4: k {k} nr {nr}");
        let groups = m.div_ceil(4);
        // Waves per row group. Any S covers every 32-lane chunk once (the
        // chunk loop strides by 32 * S); when K / 1024 is not a multiple of S
        // some waves take one chunk step more. Flash-Next's 320 x 10240 mix-down
        // was held to S = 2 by an even-split rule: 20 blocks, ~104 GB/s.
        let s = (2048 / groups.max(1))
            .next_power_of_two()
            .clamp(1, 8)
            .min((k / 1024).next_power_of_two());
        let name = [
            "",
            "gemv_oq4_rows_w4_1",
            "gemv_oq4_rows_w4_2",
            "gemv_oq4_rows_w4_3",
            "gemv_oq4_rows_w4_4",
        ][nr];
        self.ensure_kernel(name, kernels::GEMV_ROWS_SRC, name)?;
        self.launch_kernargs(
            name,
            [groups.div_ceil(8 / s) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr w.buf.as_ptr(), ptr ws.buf.as_ptr(), ptr x.buf.as_ptr(),
                       ptr y.buf.as_ptr(), i32 m as i32, i32 k as i32, i32 s as i32],
        )
    }

    /// [`Self::gemv_oq4_rows_w4`] over `hc_read_split_g`'s unscaled rotated
    /// streams (`K / group` of them): each stream's chunk dots are scaled by its
    /// rms factor, rebuilt from the group partials in `part`. `w8`: the weights
    /// are Oq8G256 (`gemv_oq8_rows_w4s_*`), same frame and scale layout.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq4_rows_w4s(
        &mut self,
        w: &GpuTensor,
        ws: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        nr: usize,
        part: &GpuTensor,
        group: usize,
        eps: f32,
        w8: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            k % 1024 == 0
                && (1..=4).contains(&nr)
                && group % 256 == 0
                && k % group == 0
                && k / group <= 4,
            "gemv_oq4_rows_w4s: k {k} nr {nr} group {group}"
        );
        let groups = m.div_ceil(4);
        // Waves per row group. Any S covers every 32-lane chunk once (the
        // chunk loop strides by 32 * S); when K / 1024 is not a multiple of S
        // some waves take one chunk step more. Flash-Next's 320 x 10240 mix-down
        // was held to S = 2 by an even-split rule: 20 blocks, ~104 GB/s.
        let s = (2048 / groups.max(1))
            .next_power_of_two()
            .clamp(1, 8)
            .min((k / 1024).next_power_of_two());
        let name = [
            "",
            "gemv_oq4_rows_w4s_1",
            "gemv_oq4_rows_w4s_2",
            "gemv_oq4_rows_w4s_3",
            "gemv_oq4_rows_w4s_4",
            "gemv_oq8_rows_w4s_1",
            "gemv_oq8_rows_w4s_2",
            "gemv_oq8_rows_w4s_3",
            "gemv_oq8_rows_w4s_4",
        ][nr + 4 * w8 as usize];
        self.ensure_kernel(name, kernels::GEMV_ROWS_SRC, name)?;
        self.launch_kernargs(
            name,
            [groups.div_ceil(8 / s) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr w.buf.as_ptr(), ptr ws.buf.as_ptr(), ptr x.buf.as_ptr(),
                       ptr y.buf.as_ptr(), i32 m as i32, i32 k as i32, i32 s as i32,
                       ptr part.buf.as_ptr(), i32 group as i32, f32 eps],
        )
    }

    pub fn gemv_oq4_grouped(
        &mut self,
        w_i4: &GpuTensor,
        w_scales: &GpuTensor,
        x_f32: &GpuTensor,
        y_f32: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(group, 256, "gemv_oq4_grouped: group must be 256");
        assert_eq!(
            k % group,
            0,
            "gemv_oq4_grouped: K must be a multiple of group"
        );
        self.ensure_kernel(
            "gemv_oq4_grouped",
            kernels::GEMV_OQ4_GROUPED_SRC,
            "gemv_oq4_grouped",
        )?;
        let wp = w_i4.buf.as_ptr();
        let wsp = w_scales.buf.as_ptr();
        let xp = x_f32.buf.as_ptr();
        let yp = y_f32.buf.as_ptr();
        let mi = m as i32;
        let ki = k as i32;
        let gi = group as i32;
        // Split K over waves when the row is long (32+ groups): the one-wave form
        // is latency-bound from DRAM (~70 GB/s at 320 x 10240).
        static SK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let sk = *SK.get_or_init(|| std::env::var("HIPFIRE_OQ4_GEMV_SK").as_deref() != Ok("0"));
        let ng = k / group;
        // Short wide matrices only (hyper-connection mix-downs): large M is
        // unmeasured on the four-rows-a-wave kernel.
        if ng >= 32 && m <= 1024 && oq4_rows_w4_ok(k, 1) {
            self.bind_thread()?;
            return self.gemv_oq4_rows_w4(w_i4, w_scales, x_f32, y_f32, m, k, 1);
        }
        // 4 waves per row measured best at 320 x 10240 (24.0 -> 13.5 us from
        // DRAM); short rows (640 x 2560) are fastest on the one-wave kernel.
        if sk && ng >= 32 {
            let split: usize = 4;
            self.ensure_kernel(
                "gemv_oq4_grouped",
                kernels::GEMV_OQ4_GROUPED_SRC,
                "gemv_oq4_grouped_sk",
            )?;
            let rows_per_wg = 8 / split;
            return self.launch_kernargs(
                "gemv_oq4_grouped_sk",
                [m.div_ceil(rows_per_wg) as u32, 1, 1],
                [256, 1, 1],
                0,
                &kernargs![ptr wp, ptr wsp, ptr xp, ptr yp, i32 mi, i32 ki, i32 gi, i32 split as i32],
            );
        }
        self.launch_kernargs(
            "gemv_oq4_grouped",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr wp, ptr wsp, ptr xp, ptr yp, i32 mi, i32 ki, i32 gi],
        )
    }

    /// Compact-resident Opus decode GEMV (batch=1), reading OqPlusCompact
    /// blocks as they sit on disk. The per-group weight scale leads each block,
    /// so unlike the expanded path there is no separate scale plane to pass.
    pub fn gemv_oq_compact_grouped(
        &mut self,
        w_blocks: &GpuTensor,
        x_f32: &GpuTensor,
        y_f32: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
        block_stride: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            group == 256 || group == 128,
            "gemv_oq_compact_grouped: compact group must be 256 or 128 (got {group})"
        );
        assert_eq!(
            k % group,
            0,
            "gemv_oq_compact_grouped: K must be a multiple of group"
        );
        // Each lane owns a whole number of nibble bytes: (group/2) % 32 == 0.
        assert_eq!(
            (group / 2) % 32,
            0,
            "gemv_oq_compact_grouped: group/2 must be a multiple of 32 (got {group})"
        );
        let header = 2 + group / 2;
        assert!(
            block_stride >= header + 2 && (block_stride - header) % 2 == 0,
            "gemv_oq_compact_grouped: block_stride {block_stride} invalid (expected {header} + 2*N_out, N_out >= 1)"
        );
        self.ensure_kernel(
            "gemv_oq_compact_grouped",
            kernels::GEMV_OQ_COMPACT_GROUPED_SRC,
            "gemv_oq_compact_grouped",
        )?;
        let wp = w_blocks.buf.as_ptr();
        let xp = x_f32.buf.as_ptr();
        let yp = y_f32.buf.as_ptr();
        let mi = m as i32;
        let ki = k as i32;
        let gi = group as i32;
        let bs = block_stride as i32;
        self.launch_kernargs(
            "gemv_oq_compact_grouped",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr wp, ptr xp, ptr yp, i32 mi, i32 ki, i32 gi, i32 bs],
        )
    }

    /// Expert-slot GEMV launch: `weights[s]` is slot s's expert, `y` is
    /// `[weights.len()][m]`, slot s reads `x + s * x_stride`. One launch for
    /// all of a token's routed experts (`kernels/src/gemv_moe_slots.hip`).
    #[allow(clippy::too_many_arguments)]
    fn gemv_slots_launch(
        &mut self,
        func: &str,
        weights: SlotWeights<'_>,
        x: &GpuTensor,
        x_stride: usize,
        y: &GpuTensor,
        m: usize,
        tail: &[hip_bridge::KernArg],
    ) -> HipResult<()> {
        // 8 waves per workgroup; the G128 down kernel does 4 rows per wave.
        let rows = if func == "gemv_oq_compact_g128s4_slots" {
            32
        } else {
            8
        };
        self.gemv_slots_launch_cfg(func, weights, x, x_stride, y, m, tail, rows, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_slots_launch_cfg(
        &mut self,
        func: &str,
        weights: SlotWeights<'_>,
        x: &GpuTensor,
        x_stride: usize,
        y: &GpuTensor,
        m: usize,
        tail: &[hip_bridge::KernArg],
        rows_per_block: usize,
        lds: u32,
    ) -> HipResult<()> {
        let n_slots = weights.len();
        let cap = if matches!(weights, SlotWeights::Table { .. }) {
            128
        } else {
            16
        };
        assert!(
            (1..=cap).contains(&n_slots),
            "{func}: 1..={cap} expert slots"
        );
        let x_group = match weights {
            SlotWeights::Table { x_group, .. } => x_group.max(1),
            SlotWeights::List(_) => 1,
        };
        self.bind_thread()?;
        self.ensure_kernel("gemv_moe_slots", kernels::GEMV_MOE_SLOTS_SRC, func)?;
        let (list, table, ids) = match weights {
            SlotWeights::List(w) => (w, std::ptr::null_mut(), std::ptr::null_mut()),
            SlotWeights::Table { table, ids, .. } => {
                (&[][..], table.buf.as_ptr(), ids.buf.as_ptr())
            }
        };
        let mut args: Vec<hip_bridge::KernArg> = (0..16)
            .map(|s| {
                hip_bridge::KernArg::Ptr(
                    list.get(s)
                        .map_or(std::ptr::null(), |w| w.buf.as_ptr() as *const c_void),
                )
            })
            .collect();
        args.extend(kernargs![ptr table, ptr ids]);
        args.extend(kernargs![ptr x.buf.as_ptr(), i32 x_stride as i32, i32 x_group as i32, ptr y.buf.as_ptr()]);
        args.extend_from_slice(tail);
        self.launch_kernargs(
            func,
            [m.div_ceil(rows_per_block) as u32, weights.len() as u32, 1],
            [256, 1, 1],
            lds,
            &args,
        )
    }

    /// [`Self::gemv_oq4_grouped`] for every expert slot in one launch (`x` is
    /// already rotated; weight scales follow each expert's nibbles).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq4_grouped_slots(
        &mut self,
        weights: SlotWeights<'_>,
        x: &GpuTensor,
        x_stride: usize,
        y: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
    ) -> HipResult<()> {
        self.gemv_oq4_grouped_slots_id8(weights, x, x_stride, y, m, k, group, None)
    }

    /// [`Self::gemv_oq4_grouped_slots`] where table entry `id8` is Oq8G256
    /// rather than Oq4G256 (the shared expert's `down` at 8 bits inside the
    /// routed launch). Only the x-stationary kernels take it: `k` of 512 or
    /// 2048, a table, default `HIPFIRE_OQ4_SLOTS_R`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq4_grouped_slots_id8(
        &mut self,
        weights: SlotWeights<'_>,
        x: &GpuTensor,
        x_stride: usize,
        y: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
        id8: Option<usize>,
    ) -> HipResult<()> {
        // v2 (G256): R rows a wave, 16-byte loads. Cache-cold, 8 experts on
        // gfx1151: gate_up 1024x2048 r1 45 us (v1 94), down 2048x512 r4 28 us
        // (v1 38); a long row already fills the wave, a short one wants rows in
        // flight. HIPFIRE_OQ4_SLOTS_R=0 keeps v1.
        let rsel = std::env::var("HIPFIRE_OQ4_SLOTS_R").ok();
        // xs: x for a lane's 32-weight chunks in registers, every row's loads
        // issued before any arithmetic. Cache-cold, 8 experts: gate_up
        // 1024x2048 45.7 -> 43.1 us (1 row a wave), down 2048x512 27.5 -> 21.9
        // (2 rows a wave, two rows a pass). `HIPFIRE_OQ4_SLOTS_R=v2` keeps v2's
        // choice, `1|2|4` picks a v2 row count, `x1|x2|x4` an xs one.
        let cpr = k / 32;
        let xs_rw = match rsel.as_deref() {
            None => Some(if cpr == 16 { 2 } else { 1 }),
            Some(v) => v.strip_prefix('x').and_then(|r| r.parse::<usize>().ok()),
        };
        let xs_stem = match cpr {
            64 => Some(("gemv_oq4_slots_xs_l32c2", 1)),
            16 => Some(("gemv_oq4_slots_xs_l16c1", 2)),
            _ => None,
        };
        if let (Some(rw), Some((stem, rpp))) = (xs_rw, xs_stem) {
            if group == 256 && matches!(rw, 1 | 2 | 4) {
                let func = format!("{stem}_r{rw}");
                let id8 = id8.map_or(-1, |e| e as i32);
                let tail = kernargs![i32 m as i32, i32 k as i32, i32 id8];
                return self.gemv_slots_launch_cfg(
                    &func,
                    weights,
                    x,
                    x_stride,
                    y,
                    m,
                    &tail,
                    8 * rw * rpp,
                    0,
                );
            }
        }
        if id8.is_some() {
            return Err(hip_bridge::HipError::new(
                0,
                &format!("gemv_oq4_grouped_slots: no 8-bit entry kernel for k {k} group {group}"),
            ));
        }
        let r = rsel
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(if k >= 1024 { 1 } else { 4 });
        if group == 256 && k % 256 == 0 && matches!(r, 1 | 2 | 4) {
            let func = [
                "",
                "gemv_oq4_grouped_slots_v2_r1",
                "gemv_oq4_grouped_slots_v2_r2",
                "",
                "gemv_oq4_grouped_slots_v2_r4",
            ][r];
            let tail = kernargs![i32 m as i32, i32 k as i32];
            return self.gemv_slots_launch_cfg(func, weights, x, x_stride, y, m, &tail, 8 * r, 0);
        }
        let tail = kernargs![i32 m as i32, i32 k as i32, i32 group as i32];
        self.gemv_slots_launch("gemv_oq4_grouped_slots", weights, x, x_stride, y, m, &tail)
    }

    /// Oq8G256 / Oq8G128 (`group`) GEMV for every expert slot in one launch
    /// (`x` already rotated into the group's frame).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq8_grouped_slots(
        &mut self,
        weights: SlotWeights<'_>,
        x: &GpuTensor,
        x_stride: usize,
        y: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
    ) -> HipResult<()> {
        assert!(
            (group == 256 || group == 128) && k % group == 0,
            "gemv_oq8_grouped_slots: group {group}, k {k}"
        );
        let r = if k >= 1024 { 1 } else { 4 };
        let func = [
            "",
            "gemv_oq8_grouped_slots_v2_r1",
            "gemv_oq8_grouped_slots_v2_r2",
            "",
            "gemv_oq8_grouped_slots_v2_r4",
        ][r];
        let gshift = if group == 256 { 4 } else { 3 };
        let tail = kernargs![i32 m as i32, i32 k as i32, i32 gshift];
        self.gemv_slots_launch_cfg(func, weights, x, x_stride, y, m, &tail, 8 * r, 0)
    }

    /// [`Self::gemv_oq_compact_grouped`] (v1 body) for every expert slot in one
    /// launch. All slots share `block_stride`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq_compact_grouped_slots(
        &mut self,
        weights: SlotWeights<'_>,
        x: &GpuTensor,
        x_stride: usize,
        y: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
        block_stride: usize,
    ) -> HipResult<()> {
        // v2: 16-byte nibble loads, x in LDS; 1 or 3 overlay entries.
        // HIPFIRE_SLOTS_V2=0 is the debug A/B; HIPFIRE_SLOTS_V2_R=2 picks 2
        // rows per wave instead of 4. Cache-cold, 8 experts on gfx1151: gate_up
        // 1280x2560 66 us (s4 71), down 2560x640 37 us (s4 41); 3-entry blocks
        // (stride 72) 70 / 40 us, where the generic body took 400 / 182.
        if group == 128
            && (block_stride == 68 || block_stride == 72)
            && k % 128 == 0
            && k <= 8192
            && std::env::var("HIPFIRE_SLOTS_V2").as_deref() != Ok("0")
        {
            // 4 rows per wave for short K (down 2560x640: 36 vs 40 us), 2 for
            // long K (gate_up 1280x2560 3-entry: 66 vs 68 us);
            // HIPFIRE_SLOTS_V2_R=2|4 forces one.
            let r4 = match std::env::var("HIPFIRE_SLOTS_V2_R").as_deref() {
                Ok("2") => false,
                Ok("4") => true,
                _ => k < 2048,
            };
            // v2h2: the 2 rows-a-wave body with both group steps' loads issued
            // first (K 1025..=2048; bit-identical). HIPFIRE_SLOTS_V2H=0 keeps
            // the loop.
            let h = !r4
                && (k / 128).div_ceil(8) == 2
                && std::env::var("HIPFIRE_SLOTS_V2H").as_deref() != Ok("0");
            let func = match (block_stride == 72, r4, h) {
                (false, false, true) => "gemv_oqc128_slots_v2h2_o1_r2",
                (true, false, true) => "gemv_oqc128_slots_v2h2_o3_r2",
                (false, false, false) => "gemv_oqc128_slots_v2_o1_r2",
                (false, true, _) => "gemv_oqc128_slots_v2_o1_r4",
                (true, false, false) => "gemv_oqc128_slots_v2_o3_r2",
                (true, true, _) => "gemv_oqc128_slots_v2_o3_r4",
            };
            let tail = kernargs![i32 m as i32, i32 k as i32];
            let lds = ((k + k / 8) * 4) as u32;
            let rows = if r4 { 32 } else { 16 };
            return self.gemv_slots_launch_cfg(func, weights, x, x_stride, y, m, &tail, rows, lds);
        }
        // G128 with a 4-byte side record (one overlay entry): vector loads.
        if group == 128
            && block_stride == 64 + 4
            && std::env::var("HIPFIRE_SLOTS_G128S4").as_deref() != Ok("0")
        {
            let tail = kernargs![i32 m as i32, i32 k as i32];
            return self.gemv_slots_launch(
                "gemv_oq_compact_g128s4_slots",
                weights,
                x,
                x_stride,
                y,
                m,
                &tail,
            );
        }
        let tail = kernargs![i32 m as i32, i32 k as i32, i32 group as i32, i32 block_stride as i32];
        self.gemv_slots_launch(
            "gemv_oq_compact_grouped_slots",
            weights,
            x,
            x_stride,
            y,
            m,
            &tail,
        )
    }

    /// Multi-row verify slots on RDNA3: [`Self::gemv_oq_compact_grouped_slots`]
    /// (G128, 1 or 3 overlay entries, table mode) grouped by expert, the
    /// members riding the WMMA N dimension (`gemm_oqc128_slots_wmma_*`).
    /// W4A16: not bit-identical to the scalar slot kernels. `rows` is the
    /// verify's row count (an expert has at most that many slots; a block
    /// takes up to min(rows, 8) and its LDS is sized for that). Returns false
    /// (nothing launched) below 3 rows (4 for gate_up's K) or when the shape or
    /// arch does not apply.
    /// HIPFIRE_SLOTS_WMMA=0 is the debug A/B.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_oqc128_slots_wmma(
        &mut self,
        weights: SlotWeights<'_>,
        x: &GpuTensor,
        x_stride: usize,
        y: &GpuTensor,
        m: usize,
        k: usize,
        block_stride: usize,
        rows: usize,
    ) -> HipResult<bool> {
        let SlotWeights::Table {
            table,
            ids,
            n_slots,
            x_group,
        } = weights
        else {
            return Ok(false);
        };
        if !self.arch_caps.has_wmma_w32()
            || k % 128 != 0
            || m % 16 != 0
            || !(block_stride == 68 || block_stride == 72)
            || std::env::var("HIPFIRE_SLOTS_WMMA").as_deref() == Ok("0")
        {
            return Ok(false);
        }
        // Cache-cold on gfx1151 (bench_moe_slots_rows_wmma, ~27 distinct experts
        // at 4 rows): at 2 rows the scalar kernel ties or wins (L2 absorbs its
        // duplicate expert reads); the grouped kernel pulls ahead from 3 rows
        // for down (104 -> 90 us) and from 4 for gate_up (3 rows: 201 vs 214),
        // gate_up 1280x2560 513 -> 392 us and down 2560x640 263 -> 177 us at 8.
        // Waves per block by shape: fewer, smaller blocks balance better at
        // low distinct-expert counts.
        // Qwen4-35B-A3B's gate_up (1024x2048, 8 experts + shared a row): the
        // scalar v2h2 slots win at every width (scripted verify, 4 / 8 rows:
        // 33.3 / 44.6 -> 25.8 / 38.3 ms with this kernel off).
        if k == 2048 || rows < if k >= 2048 { 4 } else { 3 } {
            return Ok(false);
        }
        let maxm = rows.min(8);
        let wv: usize = match (k >= 2048, rows >= 6, rows >= 5) {
            (true, true, _) => 8,
            (true, false, _) => 4,
            (false, _, true) => 4,
            (false, _, false) => 2,
        };
        let func = if block_stride == 72 {
            "gemm_oqc128_slots_wmma_o3"
        } else {
            "gemm_oqc128_slots_wmma_o1"
        };
        self.bind_thread()?;
        self.ensure_kernel("gemv_moe_slots", kernels::GEMV_MOE_SLOTS_SRC, func)?;
        self.launch_kernargs(
            func,
            [m.div_ceil(16 * wv) as u32, n_slots as u32, 1],
            [32 * wv as u32, 1, 1],
            (maxm * (k + 16) * 2) as u32,
            &kernargs![ptr table.buf.as_ptr(), ptr ids.buf.as_ptr(), ptr x.buf.as_ptr(),
                       i32 x_stride as i32, i32 x_group.max(1) as i32, ptr y.buf.as_ptr(),
                       i32 m as i32, i32 k as i32, i32 n_slots as i32, i32 maxm as i32],
        )?;
        Ok(true)
    }

    /// [`Self::moe_combine_slots`] for `rows` rows in one launch: out
    /// `[rows][n]`, src `[rows][n_slots][n]`, weights `[rows][n_slots]`;
    /// `shared` is `(sh [rows][n], g [rows])`. `lead`: src rows are
    /// `[rows][1 + n_slots][n]` with the shared expert's output in slot 0, so
    /// only `shared`'s `g` is read.
    pub fn moe_combine_slots_rows(
        &mut self,
        out: &GpuTensor,
        src: &GpuTensor,
        weights: &GpuTensor,
        n: usize,
        n_slots: usize,
        rows: usize,
        shared: Option<(&GpuTensor, &GpuTensor)>,
        lead: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_moe_slots",
            kernels::GEMV_MOE_SLOTS_SRC,
            "moe_combine_slots",
        )?;
        let (sh, g) = shared.map_or((std::ptr::null_mut(), std::ptr::null_mut()), |(a, b)| {
            (a.buf.as_ptr(), b.buf.as_ptr())
        });
        self.launch_kernargs(
            "moe_combine_slots",
            [n.div_ceil(256) as u32, rows as u32, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr out.buf.as_ptr(), ptr src.buf.as_ptr(), ptr weights.buf.as_ptr(),
                       i32 n as i32, i32 n_slots as i32, ptr sh, ptr g, i32 lead as i32],
        )
    }

    /// `out = sum_s weights[s] * src[s]` over `n_slots` rows of `n` (slot order,
    /// as repeated `moe_accum_scaled`), `+ sh * sigmoid(g)` when `shared` is
    /// `Some((sh, g))` (the shared expert's gate and add, one launch fewer each).
    pub fn moe_combine_slots(
        &mut self,
        out: &GpuTensor,
        src: &GpuTensor,
        weights: &GpuTensor,
        n: usize,
        n_slots: usize,
        shared: Option<(&GpuTensor, &GpuTensor)>,
    ) -> HipResult<()> {
        let lead = false;
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_moe_slots",
            kernels::GEMV_MOE_SLOTS_SRC,
            "moe_combine_slots",
        )?;
        let (sh, g) = shared.map_or((std::ptr::null_mut(), std::ptr::null_mut()), |(a, b)| {
            (a.buf.as_ptr(), b.buf.as_ptr())
        });
        self.launch_kernargs(
            "moe_combine_slots",
            [n.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr out.buf.as_ptr(), ptr src.buf.as_ptr(), ptr weights.buf.as_ptr(),
                       i32 n as i32, i32 n_slots as i32, ptr sh, ptr g, i32 lead as i32],
        )
    }

    /// Compact-resident Opus decode GEMV, v2 fast path where it applies.
    ///
    /// v2 needs group 256 and an even group count; anything else (short router
    /// GEMVs, G=128 artifacts) routes to v1, exactly as the oq8 pair does.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq_compact_grouped_auto(
        &mut self,
        w_blocks: &GpuTensor,
        x_f32: &GpuTensor,
        y_f32: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
        block_stride: usize,
    ) -> HipResult<()> {
        if group != 256 || (k / 256) % 2 != 0 {
            return self.gemv_oq_compact_grouped(w_blocks, x_f32, y_f32, m, k, group, block_stride);
        }
        // Waves per workgroup. DEFAULT 1 (the `_v2` kernel); >1 routes to the
        // multi-wave `_mw` kernel.
        //
        // THIS DEFAULT WAS 2 AND FLIPPED ON 2026-08-21, after the overlay loop
        // stopped being a serial divergent scan:
        //
        //     Qwen3.8-27B oq4.25++ dense   w1 13.4  w2 11.7  w4 11.7  w8 11.7
        //     Qwen3.5-35B-A3B oq4.25++ MoE w1 57.8  w2 55.9
        //
        // +14.6% dense, +3.4% MoE, same binary in both arms so only the routing
        // differs.
        //
        // What actually moved is K-DEPTH, not wave count. `_mw` bundles two
        // levers — waves>1 AND two groups' loads in flight — and the second is
        // the one that inverted. Forcing `_mw` at waves=1 (a 32-thread workgroup,
        // so the only difference from `_v2` is depth) reads 85.36 ms/token
        // against `_mw` at waves=2's 85.62 and `_v2`'s 74.52: the whole 14.6% is
        // depth. Depth 2 was worth +8.5% when it was hiding the overlay's
        // dependent chain; with that chain gone it is pure register and cache
        // pressure. Both of this kernel's tuned constants were tuned against a
        // bottleneck that no longer exists, and both had to be re-measured.
        //
        // ponytail: tuned on gfx1151. HIPFIRE_OQ_COMPACT_GEMV_WAVES re-tunes it.
        static MW: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let waves = *MW.get_or_init(|| {
            std::env::var("HIPFIRE_OQ_COMPACT_GEMV_WAVES")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|w| (1..=8).contains(w))
                .unwrap_or(1)
        });
        if waves > 1 {
            return self.gemv_oq_compact_grouped_mw(
                w_blocks,
                x_f32,
                y_f32,
                m,
                k,
                group,
                block_stride,
                waves,
            );
        }
        self.bind_thread()?;
        let header = 2 + group / 2;
        assert!(
            block_stride >= header + 2 && (block_stride - header) % 2 == 0,
            "gemv_oq_compact_grouped_v2: block_stride {block_stride} invalid (expected {header} + 2*N_out, N_out >= 1)"
        );
        // v3 reads the same blocks with a dwordx4 per lane (8 lanes per group,
        // four groups per wave round) instead of v2's dwordx2 — half the weight
        // VMEM instructions per byte moved, which is the access shape the
        // 250 GB/s pure-read stream uses. Worth -1.8% on Qwen3.8-27B decode
        // (74.5 -> 73.2 ms/token, interleaved A/B, zero variance). Needs
        // ng % 4 == 0 (K % 1024 == 0); v2 stays the fallback.
        let v3 = (k / 256) % 4 == 0
            && std::env::var("HIPFIRE_OQ_COMPACT_GEMV_V3")
                .ok()
                .map(|v| v != "0")
                .unwrap_or(true);
        // SPLIT-K for small M. v3 gives each row one wave, so the wave count IS
        // M — fine for lm_head (M=248320), starving for the per-layer
        // projections. From one decode trace on Qwen3.5-35B-A3B--oq4.25++, where
        // the middle two shapes move the SAME 4.7 MB:
        //
        //     M=8192 K=2048  8192 waves  49.9 us  189 GB/s
        //     M=4096 K=2048  4096 waves  29.1 us  162 GB/s
        //     M=2048 K=4096  2048 waves  44.6 us  106 GB/s   <-- same bytes
        //     M=512  K=2048   512 waves   6.1 us   97 GB/s
        //
        // Same bytes at half the waves costs 1.53x the time, so the limit is
        // parallelism, not bandwidth. Pick the smallest split that lifts M*split
        // to ~8192 waves, subject to (ng/split) % 4 == 0 — a wave still eats 4
        // groups per round — and split | 8 so rows-per-workgroup divides evenly.
        let ng = k / 256;
        let split = if v3 {
            [8u32, 4, 2]
                .into_iter()
                .find(|&sp| {
                    (m as u32) * sp <= 16384
                        && (m as u32) * sp >= 4096
                        && ng % (4 * sp as usize) == 0
                        && (m as u32) % (8 / sp) == 0
                })
                .unwrap_or(1)
        } else {
            1
        };
        let (kname, ksrc) = if v3 && split > 1 {
            (
                "gemv_oq_compact_grouped_v3_splitk",
                kernels::GEMV_OQ_COMPACT_GROUPED_V3_SRC,
            )
        } else if v3 {
            (
                "gemv_oq_compact_grouped_v3",
                kernels::GEMV_OQ_COMPACT_GROUPED_V3_SRC,
            )
        } else {
            (
                "gemv_oq_compact_grouped_v2",
                kernels::GEMV_OQ_COMPACT_GROUPED_V2_SRC,
            )
        };
        self.ensure_kernel(kname, ksrc, kname)?;
        let wp = w_blocks.buf.as_ptr();
        let xp = x_f32.buf.as_ptr();
        let yp = y_f32.buf.as_ptr();
        let mi = m as i32;
        let ki = k as i32;
        let gi = group as i32;
        let bs = block_stride as i32;
        // v3 is persistent: a fixed wide grid whose waves stride over rows. 2048
        // x 256 measured 239.0 GB/s against 234.5 for one workgroup per row on
        // the synthetic sweep (examples/bench_oq_layout). Capped at the row count
        // so small M does not launch idle waves. v2 keeps one row per workgroup.
        let (grid, tpb) = if v3 && split > 1 {
            // rows-per-workgroup = 8/split, so grid covers M rows.
            let rpb = 8 / split;
            ((m as u32).div_ceil(rpb).clamp(1, 2048), 256u32)
        } else if v3 {
            (((m as u32).div_ceil(8)).clamp(1, 2048), 256u32)
        } else {
            (m as u32, 32u32)
        };
        if split > 1 {
            let sp = split as i32;
            return self.launch_kernargs(
                kname,
                [grid, 1, 1],
                [tpb, 1, 1],
                0,
                &kernargs![ptr wp, ptr xp, ptr yp, i32 mi, i32 ki, i32 gi, i32 bs, i32 sp],
            );
        }
        self.launch_kernargs(
            kname,
            [grid, 1, 1],
            [tpb, 1, 1],
            0,
            &kernargs![ptr wp, ptr xp, ptr yp, i32 mi, i32 ki, i32 gi, i32 bs],
        )
    }

    /// DFlash2 candidate-selector transition scores for one position.
    ///
    /// `unary` `[top_k]`, `pred`/`hp` `[rank]`, `suc` `[top_k, rank]`, `out`
    /// `[top_k]`, all f32. Semantics pinned by
    /// `hipfire_runtime::dflash2::selector_scores`.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_candidate_selector(
        &mut self,
        unary: &GpuTensor,
        pred: &GpuTensor,
        hp: &GpuTensor,
        suc: &GpuTensor,
        out: &GpuTensor,
        top_k: usize,
        rank: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            top_k > 0 && rank > 0,
            "dflash2 selector: top_k and rank must be > 0"
        );
        self.ensure_kernel(
            "dflash2_candidate_selector",
            kernels::DFLASH2_CANDIDATE_SELECTOR_SRC,
            "dflash2_candidate_selector",
        )?;
        let up = unary.buf.as_ptr();
        let pp = pred.buf.as_ptr();
        let hpp = hp.buf.as_ptr();
        let sp = suc.buf.as_ptr();
        let op = out.buf.as_ptr();
        let ti = top_k as i32;
        let ri = rank as i32;
        self.launch_kernargs(
            "dflash2_candidate_selector",
            [top_k as u32, 1, 1],
            // ONE wave: the kernel reduces with __shfl_down, which does not
            // cross waves on RDNA (wave32). Do not raise this to 64.
            [32, 1, 1],
            0,
            &kernargs![ptr up, ptr pp, ptr hpp, ptr sp, ptr op, i32 ti, i32 ri],
        )
    }

    /// DFlash2 grouped dynamic causal convolution.
    ///
    /// `h`/`y` are `[len, hidden]` f32, `d` is `[len, kernel_size, groups]` f32
    /// (one coefficient per GROUP, not per channel), `b` is
    /// `[kernel_size, hidden]` f32. Semantics pinned by
    /// `hipfire_runtime::dflash2::grouped_dynamic_convolve`.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash2_grouped_dynamic_conv(
        &mut self,
        h: &GpuTensor,
        d: &GpuTensor,
        b: &GpuTensor,
        y: &GpuTensor,
        len: usize,
        hidden: usize,
        kernel_size: usize,
        group_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            group_size > 0 && hidden % group_size == 0,
            "dflash2 conv: hidden {hidden} must be a multiple of group {group_size}"
        );
        assert!(kernel_size > 0, "dflash2 conv: kernel_size must be > 0");
        self.ensure_kernel(
            "dflash2_grouped_dynamic_conv",
            kernels::DFLASH2_GROUPED_DYNAMIC_CONV_SRC,
            "dflash2_grouped_dynamic_conv",
        )?;
        let hp = h.buf.as_ptr();
        let dp = d.buf.as_ptr();
        let bp = b.buf.as_ptr();
        let yp = y.buf.as_ptr();
        let li = len as i32;
        let hi = hidden as i32;
        let ki = kernel_size as i32;
        let gi = group_size as i32;
        self.launch_kernargs(
            "dflash2_grouped_dynamic_conv",
            [len.max(1) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr hp, ptr dp, ptr bp, ptr yp, i32 li, i32 hi, i32 ki, i32 gi],
        )
    }

    /// OQ4+ W4A16 decode GEMV with fused residual add (`y += W*x`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq4_grouped_residual(
        &mut self,
        w_i4: &GpuTensor,
        w_scales: &GpuTensor,
        x_f32: &GpuTensor,
        y_f32: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(group, 256, "gemv_oq4_grouped_residual: group must be 256");
        self.ensure_kernel(
            "gemv_oq4_grouped_residual",
            kernels::GEMV_OQ4_GROUPED_RESIDUAL_SRC,
            "gemv_oq4_grouped_residual",
        )?;
        let wp = w_i4.buf.as_ptr();
        let wsp = w_scales.buf.as_ptr();
        let xp = x_f32.buf.as_ptr();
        let yp = y_f32.buf.as_ptr();
        let mi = m as i32;
        let ki = k as i32;
        let gi = group as i32;
        self.launch_kernargs(
            "gemv_oq4_grouped_residual",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr wp, ptr wsp, ptr xp, ptr yp, i32 mi, i32 ki, i32 gi],
        )
    }

    /// OQ4+ W4A16 decode GEMV over the interleaved layout:
    /// `[f32 scale][128 nibbles]` per group, with row stride `ng*132` bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq4_interleaved(
        &mut self,
        w_il: &GpuTensor,
        x_f32: &GpuTensor,
        y_f32: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(group, 256, "gemv_oq4_interleaved: group must be 256");
        self.ensure_kernel(
            "gemv_oq4_interleaved",
            kernels::GEMV_OQ4_INTERLEAVED_SRC,
            "gemv_oq4_interleaved",
        )?;
        let wp = w_il.buf.as_ptr();
        let xp = x_f32.buf.as_ptr();
        let yp = y_f32.buf.as_ptr();
        let mi = m as i32;
        let ki = k as i32;
        let gi = group as i32;
        self.launch_kernargs(
            "gemv_oq4_interleaved",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr wp, ptr xp, ptr yp, i32 mi, i32 ki, i32 gi],
        )
    }

    /// OQ4+ interleaved-layout decode GEMV with fused residual (`y += W*x`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq4_interleaved_residual(
        &mut self,
        w_il: &GpuTensor,
        x_f32: &GpuTensor,
        y_f32: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            group, 256,
            "gemv_oq4_interleaved_residual: group must be 256"
        );
        self.ensure_kernel(
            "gemv_oq4_interleaved_residual",
            kernels::GEMV_OQ4_INTERLEAVED_RESIDUAL_SRC,
            "gemv_oq4_interleaved_residual",
        )?;
        let wp = w_il.buf.as_ptr();
        let xp = x_f32.buf.as_ptr();
        let yp = y_f32.buf.as_ptr();
        let mi = m as i32;
        let ki = k as i32;
        let gi = group as i32;
        self.launch_kernargs(
            "gemv_oq4_interleaved_residual",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr wp, ptr xp, ptr yp, i32 mi, i32 ki, i32 gi],
        )
    }

    /// Opus Quant W8A16 decode GEMV (batch=1): one wave32 per output row.
    #[allow(clippy::too_many_arguments)]
    /// Largest batch [`Self::gemv_rows`] takes (`GR_MAXR` in gemv_rows.hip).
    pub const GEMV_ROWS_MAX: usize = 8;

    /// W8A8 [`Self::gemv_rows`] for an Opus 8-bit group-256 weight: `xq`/`xs`
    /// are `quantize_act_oq8`'s int8 rows and per-group scales of the rotated
    /// x, `2 <= nr <= GEMV_ROWS_MAX`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq8_rows_a8(
        &mut self,
        w: &GpuTensor,
        ws: &GpuTensor,
        xq: &GpuTensor,
        xs: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        nr: usize,
    ) -> HipResult<()> {
        self.gemv_oq8_rows_a8_split(w, ws, xq, xs, y, None, m, k, nr)
    }

    /// [`Self::gemv_oq8_rows_a8`] over two weights concatenated by row: rows
    /// `m1..m` land in `y2` as their own `[nr][m - m1]` matrix.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq8_rows_a8_split(
        &mut self,
        w: &GpuTensor,
        ws: &GpuTensor,
        xq: &GpuTensor,
        xs: &GpuTensor,
        y: &GpuTensor,
        split: Option<(&GpuTensor, usize)>,
        m: usize,
        k: usize,
        nr: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!((2..=Self::GEMV_ROWS_MAX).contains(&nr) && k % 256 == 0);
        const NAMES: [&str; 7] = [
            "gemv_oq8_rows_a8_2",
            "gemv_oq8_rows_a8_3",
            "gemv_oq8_rows_a8_4",
            "gemv_oq8_rows_a8_5",
            "gemv_oq8_rows_a8_6",
            "gemv_oq8_rows_a8_7",
            "gemv_oq8_rows_a8_8",
        ];
        let (y2, m1) = split.unwrap_or((y, m));
        let mut split: usize = match k / 256 {
            16.. => 4,
            8..=15 => 2,
            _ => 1,
        };
        // a8p: NS group-pair steps a wave with every load issued before the
        // dot products. At K 2048 / 4096 two steps keep the split above (same
        // arithmetic order); Qwen4-35B-A3B scripted verifies, 2 / 4 / 8 rows:
        // 23.85 / 28.1 / 37.35 -> 22.8 / 27.3 / 36.0 ms. HIPFIRE_OQ8_ROWS_NS
        // forces NS (1|2|4; 0 keeps the loop kernel).
        static NS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let pairs = k / 512;
        let ns = NS
            .get_or_init(|| {
                std::env::var("HIPFIRE_OQ8_ROWS_NS")
                    .ok()
                    .and_then(|v| v.parse().ok())
            })
            .or((k % 512 == 0 && matches!(pairs, 4 | 8)).then_some(2));
        let fp;
        let f = match ns.filter(|&ns| {
            matches!(ns, 1 | 2 | 4) && k % 512 == 0 && pairs % ns == 0 && {
                let s = pairs / ns;
                s.is_power_of_two() && s <= 8
            }
        }) {
            Some(ns) => {
                split = pairs / ns;
                fp = format!("gemv_oq8_rows_a8p{ns}_{nr}");
                fp.as_str()
            }
            None => NAMES[nr - 2],
        };
        self.ensure_kernel(f, kernels::GEMV_ROWS_SRC, f)?;
        self.launch_kernargs(
            f,
            [m.div_ceil(8 / split) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr w.buf.as_ptr(), ptr ws.buf.as_ptr(), ptr xq.buf.as_ptr(),
                       ptr xs.buf.as_ptr(), ptr y.buf.as_ptr(), i32 m as i32, i32 k as i32,
                       i32 split as i32, ptr y2.buf.as_ptr(), i32 m1 as i32],
        )
    }

    /// `y[r][m] = W[m,:] . x[r][:]` for `nr <= GEMV_ROWS_MAX` rows, reading each
    /// weight byte once: `kernel` is `gemv_oq8_rows` / `gemv_oq4_rows` (weight +
    /// scales views, group 256, x pre-rotated) or `gemv_q8_0_rows` (`ws` unused).
    #[allow(clippy::too_many_arguments)]
    /// Short-K Q8_0 GEMV over a block-major repack (`q` = [k/32][m][32] int8,
    /// `s` = [k/32][m] f32) for `nr <= GEMV_ROWS_MAX` rows: x `[nr, k]`, y
    /// `[nr, m]`. Built for K <= ~1K (the activations sit in LDS). `interleave`
    /// > 0: the repack's rows are interleaved by that many streams (y stays in
    /// natural order).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_q8_0_bm_rows(
        &mut self,
        q: &GpuTensor,
        s: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        nr: usize,
        in_silu_scale: Option<f32>,
        sigmoid_out: bool,
        interleave: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!((1..=Self::GEMV_ROWS_MAX).contains(&nr) && k % 32 == 0);
        assert!(interleave == 0 || m % interleave == 0);
        self.ensure_kernel(
            "gemv_q8_0_bm_rows",
            kernels::GEMV_ROWS_SRC,
            "gemv_q8_0_bm_rows",
        )?;
        self.launch_kernargs(
            "gemv_q8_0_bm_rows",
            [m.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            (nr * k * 4) as u32,
            &kernargs![ptr q.buf.as_ptr(), ptr s.buf.as_ptr(), ptr x.buf.as_ptr(),
                       ptr y.buf.as_ptr(), i32 m as i32, i32 k as i32, i32 nr as i32,
                       f32 in_silu_scale.unwrap_or(0.0), i32 sigmoid_out as i32,
                       i32 interleave as i32],
        )
    }

    /// The hyper-connection read's tail for `nr` rows in one launch
    /// (`hc_mixup_inj_bm`): `mix = sigmoid(mix_up . silu(lowrank * inv))` over
    /// the block-major `mix_up` (`q`, `s`), then [`Self::hc_input_map_inj_g`]
    /// on it. hc 4, `hidden % 256 == 0`; `k` the low rank.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mixup_inj_bm(
        &mut self,
        q: &GpuTensor,
        s: &GpuTensor,
        lowrank: &GpuTensor,
        normed: &GpuTensor,
        part: &GpuTensor,
        x_out: &GpuTensor,
        inject: Option<&GpuTensor>,
        hidden: usize,
        k: usize,
        nr: usize,
        inv: f32,
        eps: f32,
        oq4: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!((1..=Self::GEMV_ROWS_MAX).contains(&nr) && k % 32 == 0 && hidden % 256 == 0);
        assert!(!oq4 || k % 256 == 0);
        let func = if oq4 {
            "hc_mixup_inj_bm4"
        } else {
            "hc_mixup_inj_bm"
        };
        self.ensure_kernel("gemv_q8_0_bm_rows", kernels::GEMV_ROWS_SRC, func)?;
        let (s1, s2) = if oq4 {
            self.ensure_mq_signs()?;
            (
                self.mq_signs1.as_ref().unwrap().buf.as_ptr(),
                self.mq_signs2.as_ref().unwrap().buf.as_ptr(),
            )
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };
        let inj = inject.map_or(std::ptr::null_mut(), |t| t.buf.as_ptr());
        self.launch_kernargs(
            func,
            [(hidden / 64) as u32, 1, 1],
            [256, 1, 1],
            (nr * (k + 4 * (hidden / 256) * 5) * 4) as u32,
            &kernargs![ptr q.buf.as_ptr(), ptr s.buf.as_ptr(), ptr lowrank.buf.as_ptr(),
                       ptr normed.buf.as_ptr(), ptr part.buf.as_ptr(), ptr x_out.buf.as_ptr(),
                       ptr inj, i32 hidden as i32, i32 k as i32, i32 nr as i32, f32 inv,
                       f32 eps, i32 inject.is_some() as i32, ptr s1, ptr s2],
        )
    }

    /// `y[r] = W x[r]` for `nr <= GEMV_ROWS_MAX` rows of a BF16 `[m, k]` weight
    /// (`k % 256 == 0`), the weight read once for all rows.
    pub fn gemv_bf16_rows(
        &mut self,
        w: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        nr: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!((1..=Self::GEMV_ROWS_MAX).contains(&nr) && k % 256 == 0);
        self.ensure_kernel("gemv_bf16_rows", kernels::GEMV_ROWS_SRC, "gemv_bf16_rows")?;
        let mut split: usize = match k / 256 {
            16.. => 4,
            8..=15 => 2,
            _ => 1,
        };
        // A short M leaves too few workgroups to cover the GPU at split 2:
        // Qwen4's router (257 x 2048) took 12.0 us a 2-row call at split 2
        // (65 WGs), 8.6 at 4; Flash-Next's (513 x 2560, 129 WGs) is best at 2.
        if split == 2 && m.div_ceil(4) < 128 {
            split = 4;
        }
        self.launch_kernargs(
            "gemv_bf16_rows",
            [m.div_ceil(8 / split) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr w.buf.as_ptr(), ptr x.buf.as_ptr(), ptr y.buf.as_ptr(),
                       i32 m as i32, i32 k as i32, i32 nr as i32, i32 split as i32],
        )
    }

    pub fn gemv_rows(
        &mut self,
        kernel: &'static str,
        w: &GpuTensor,
        ws: Option<&GpuTensor>,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        nr: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            (1..=Self::GEMV_ROWS_MAX).contains(&nr),
            "gemv_rows: nr {nr}"
        );
        self.ensure_kernel(kernel, kernels::GEMV_ROWS_SRC, kernel)?;
        let (mi, ki, ni) = (m as i32, k as i32, nr as i32);
        match ws {
            Some(ws) if kernel == "gemv_oq4_rows" && oq4_rows_w4_ok(k, nr) => {
                self.gemv_oq4_rows_w4(w, ws, x, y, m, k, nr)
            }
            Some(ws) if kernel == "gemv_oq4_rows" && oq4_rows_v2_enabled() => {
                // v2: 16-byte loads, short rows packed several to a wave, long
                // rows split over S waves toward ~16K waves in flight.
                let cpr = k / 32;
                let sub = 32 / cpr.min(32);
                let split = if cpr >= 32 {
                    let cap = (16384 / m.max(1)).next_power_of_two().clamp(1, 8);
                    let chunks = cpr / 32;
                    1usize << cap.min(chunks.max(1)).ilog2()
                } else {
                    1
                };
                let rows_per_block = 8 / split * sub;
                self.ensure_kernel(
                    "gemv_oq4_rows_v2",
                    kernels::GEMV_ROWS_SRC,
                    "gemv_oq4_rows_v2",
                )?;
                self.launch_kernargs(
                    "gemv_oq4_rows_v2",
                    [m.div_ceil(rows_per_block) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &kernargs![ptr w.buf.as_ptr(), ptr ws.buf.as_ptr(), ptr x.buf.as_ptr(),
                               ptr y.buf.as_ptr(), i32 mi, i32 ki, i32 ni, i32 split as i32],
                )
            }
            Some(ws) => {
                // Waves per row, as the decode GEMV picks them (gemv_oq8_grouped).
                let split: usize = match k / 256 {
                    16.. => 4,
                    8..=15 => 2,
                    _ => 1,
                };
                self.launch_kernargs(
                    kernel,
                    [m.div_ceil(8 / split) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &kernargs![ptr w.buf.as_ptr(), ptr ws.buf.as_ptr(), ptr x.buf.as_ptr(),
                               ptr y.buf.as_ptr(), i32 mi, i32 ki, i32 ni, i32 split as i32],
                )
            }
            None if kernel == "gemv_q8_0_rows" && nr >= 2 && rows4_enabled() => {
                // Compile-time row count, 4 weight rows a wave (x loaded once per
                // block step for all four): see gemv_rows.hip.
                let kn = [
                    "gemv_q8_0_rows4_2",
                    "gemv_q8_0_rows4_3",
                    "gemv_q8_0_rows4_4",
                    "gemv_q8_0_rows4_5",
                    "gemv_q8_0_rows4_6",
                    "gemv_q8_0_rows4_7",
                    "gemv_q8_0_rows4_8",
                ][nr - 2];
                self.ensure_kernel(kn, kernels::GEMV_ROWS_SRC, kn)?;
                // 8 waves x 4 weight rows each, 2 past 3 activation rows
                // (GR_Q8_R in gemv_rows.hip).
                let per_block = if nr <= 3 { 32 } else { 16 };
                self.launch_kernargs(
                    kn,
                    [m.div_ceil(per_block) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &kernargs![ptr w.buf.as_ptr(), ptr x.buf.as_ptr(), ptr y.buf.as_ptr(),
                               i32 mi, i32 ki],
                )
            }
            None => {
                // Stage the rows of x in LDS when they fit in 32 KiB.
                let lds = nr * k * 4;
                let xlds = (lds <= 32 << 10) as i32;
                self.launch_kernargs(
                    kernel,
                    [(m.div_ceil(8) as u32).min(4096), 1, 1],
                    [256, 1, 1],
                    if xlds == 1 { lds as u32 } else { 0 },
                    &kernargs![ptr w.buf.as_ptr(), ptr x.buf.as_ptr(), ptr y.buf.as_ptr(),
                               i32 mi, i32 ki, i32 ni, i32 xlds],
                )
            }
        }
    }

    pub fn gemv_oq8_grouped(
        &mut self,
        w_i8: &GpuTensor,
        w_scales: &GpuTensor,
        x_f32: &GpuTensor,
        y_f32: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            group == 256 || group == 128,
            "gemv_oq8_grouped: group must be 256 or 128, got {group}"
        );
        assert_eq!(
            k % group,
            0,
            "gemv_oq8_grouped: K must be a multiple of group"
        );
        let wp = w_i8.buf.as_ptr();
        let wsp = w_scales.buf.as_ptr();
        let xp = x_f32.buf.as_ptr();
        let yp = y_f32.buf.as_ptr();
        let mi = m as i32;
        let ki = k as i32;
        let gi = group as i32;
        // Bandwidth-optimized v2 (128-bit loads + 2 groups/wave) when K % 512 == 0.
        // v2 is G256-ONLY — it hard-requires `group == 256` for its 128-bit load
        // shape, so a G128 weight must take v1 even when K % 512 == 0.
        if group == 256 && k % 512 == 0 {
            // Waves per row (S): aim for ~32K waves in flight, each wave taking
            // whole group pairs (an uneven split leaves stragglers). Cache-cold
            // on gfx1151 (examples/bench_oq8_sk): 2048x4096 S4 53.6 -> S8 42.9
            // us, 4096x2048 S2 45.8 -> S4 42.1, 8192x2048 84.3 -> 80.7;
            // 2560x6144 (S4) and 10240x2560 (S2) were already best.
            // HIPFIRE_OQ8_GEMV_SK=0 = one wave a row; HIPFIRE_OQ8_SK_SPLIT forces S.
            static SK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let sk = *SK.get_or_init(|| std::env::var("HIPFIRE_OQ8_GEMV_SK").as_deref() != Ok("0"));
            static SPLIT: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
            let force = *SPLIT.get_or_init(|| {
                std::env::var("HIPFIRE_OQ8_SK_SPLIT")
                    .ok()
                    .and_then(|v| v.parse().ok())
            });
            let pairs = k / 512;
            let split = match force {
                _ if !sk => 1,
                Some(s) => s,
                None => {
                    // A power of two: the kernel packs 8 / S rows per 8 waves.
                    let cap = (32768 / m.max(1))
                        .next_power_of_two()
                        .clamp(1, 8)
                        .min(pairs);
                    let s = 1usize << cap.ilog2();
                    if pairs % s == 0 {
                        s
                    } else {
                        // Largest power of two <= pairs / 2.
                        1usize << (pairs / 2).max(1).ilog2()
                    }
                }
            };
            // skp: NS group-pair steps a wave, every load issued before the
            // arithmetic. Two steps win at K 2048 / 4096 (cache-cold: 8192x2048
            // 80.9 -> 75.6 us, 4096x2048 42.1 -> 40.3, 2048x4096 42.8 -> 42.1)
            // and lose a little at Flash-Next's 2560 / 6144. HIPFIRE_OQ8_SKP=NS
            // = 0 keeps v2_sk.
            static SKP: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
            let skp = *SKP.get_or_init(|| {
                std::env::var("HIPFIRE_OQ8_SKP")
                    .ok()
                    .and_then(|v| v.parse().ok())
            });
            let ns_default = (force.is_none() && sk && matches!(pairs, 4 | 8)).then_some(2);
            if let Some(ns) = skp
                .or(ns_default)
                .filter(|&ns| ns == 2 && matches!(pairs, 4 | 8))
            {
                let s = pairs / ns;
                let name = "gemv_oq8_grouped_v2_skp2";
                self.ensure_kernel(
                    "gemv_oq8_grouped_v2",
                    kernels::GEMV_OQ8_GROUPED_V2_SRC,
                    name,
                )?;
                return self.launch_kernargs(
                    name,
                    [m.div_ceil(8 / s) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &kernargs![ptr wp, ptr wsp, ptr xp, ptr yp, i32 mi, i32 ki, i32 s as i32],
                );
            }
            if split > 1 {
                self.ensure_kernel(
                    "gemv_oq8_grouped_v2",
                    kernels::GEMV_OQ8_GROUPED_V2_SRC,
                    "gemv_oq8_grouped_v2_sk",
                )?;
                return self.launch_kernargs(
                    "gemv_oq8_grouped_v2_sk",
                    [m.div_ceil(8 / split) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &kernargs![ptr wp, ptr wsp, ptr xp, ptr yp, i32 mi, i32 ki, i32 split as i32],
                );
            }
            self.ensure_kernel(
                "gemv_oq8_grouped_v2",
                kernels::GEMV_OQ8_GROUPED_V2_SRC,
                "gemv_oq8_grouped_v2",
            )?;
            return self.launch_kernargs(
                "gemv_oq8_grouped_v2",
                [m as u32, 1, 1],
                [32, 1, 1],
                0,
                &kernargs![ptr wp, ptr wsp, ptr xp, ptr yp, i32 mi, i32 ki, i32 gi],
            );
        }
        self.ensure_kernel(
            "gemv_oq8_grouped",
            kernels::GEMV_OQ8_GROUPED_SRC,
            "gemv_oq8_grouped",
        )?;
        self.launch_kernargs(
            "gemv_oq8_grouped",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr wp, ptr wsp, ptr xp, ptr yp, i32 mi, i32 ki, i32 gi],
        )
    }

    /// Opus Quant **W8A8** decode GEMV (batch=1): int8 weight × int8 activation,
    /// per-group scales on both sides, `sdot4` int32 dot. `xq_i8`/`xs` are the
    /// shared pre-quantized (FWHT-rotated) activation from `quantize_act_oq8`.
    #[allow(clippy::too_many_arguments)]
    /// Multi-wave compact decode GEMV. `waves` waves per workgroup, one output
    /// row each; `waves == 1` is the original one-wave-per-workgroup shape.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq_compact_grouped_mw(
        &mut self,
        w_blocks: &GpuTensor,
        x_f32: &GpuTensor,
        y_f32: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
        block_stride: usize,
        waves: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            (1..=8).contains(&waves),
            "gemv_oq_compact_grouped_mw: waves 1..8"
        );
        self.ensure_kernel(
            "gemv_oq_compact_grouped_mw",
            kernels::GEMV_OQ_COMPACT_GROUPED_MW_SRC,
            "gemv_oq_compact_grouped_mw",
        )?;
        let wp = w_blocks.buf.as_ptr();
        let xp = x_f32.buf.as_ptr();
        let yp = y_f32.buf.as_ptr();
        let mi = m as i32;
        let ki = k as i32;
        let gi = group as i32;
        let bs = block_stride as i32;
        self.launch_kernargs(
            "gemv_oq_compact_grouped_mw",
            [m.div_ceil(waves) as u32, 1, 1],
            [(waves * 32) as u32, 1, 1],
            0,
            &kernargs![ptr wp, ptr xp, ptr yp, i32 mi, i32 ki, i32 gi, i32 bs],
        )
    }

    /// Compact-resident Opus W4A8 decode GEMV. `w_blocks` holds OqPlusCompact
    /// blocks as they sit on disk; `xq_i8`/`xs` are the int8 activation and its
    /// per-group scales. Numerics match [`Self::gemv_oq_compact_grouped_auto`]
    /// modulo activation quantization — see `parity_gemv_oq_compact_w8a8`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_oq_compact_w8a8_grouped(
        &mut self,
        w_blocks: &GpuTensor,
        xq_i8: &GpuTensor,
        xs: &GpuTensor,
        y_f32: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
        block_stride: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            group, 256,
            "gemv_oq_compact_w8a8_grouped: group must be 256"
        );
        assert_eq!(
            (k / 256) % 2,
            0,
            "gemv_oq_compact_w8a8_grouped: needs an even group count (K % 512 == 0)"
        );
        assert!(
            block_stride >= 132 && (block_stride - 130) % 2 == 0,
            "gemv_oq_compact_w8a8_grouped: block_stride {block_stride} invalid (expected 130 + 2*N_out)"
        );
        self.ensure_kernel(
            "gemv_oq_compact_w8a8_grouped",
            kernels::GEMV_OQ_COMPACT_W8A8_GROUPED_SRC,
            "gemv_oq_compact_w8a8_grouped",
        )?;
        let wp = w_blocks.buf.as_ptr();
        let xqp = xq_i8.buf.as_ptr();
        let xsp = xs.buf.as_ptr();
        let yp = y_f32.buf.as_ptr();
        let mi = m as i32;
        let ki = k as i32;
        let gi = group as i32;
        let bs = block_stride as i32;
        self.launch_kernargs(
            "gemv_oq_compact_w8a8_grouped",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr wp, ptr xqp, ptr xsp, ptr yp, i32 mi, i32 ki, i32 gi, i32 bs],
        )
    }

    pub fn gemv_oq8_w8a8_grouped(
        &mut self,
        w_i8: &GpuTensor,
        w_scales: &GpuTensor,
        xq_i8: &GpuTensor,
        xs: &GpuTensor,
        y_f32: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(group, 256, "gemv_oq8_w8a8_grouped: group must be 256");
        assert_eq!(
            k % group,
            0,
            "gemv_oq8_w8a8_grouped: K must be a multiple of group"
        );
        self.ensure_kernel(
            "gemv_oq8_w8a8_grouped",
            kernels::GEMV_OQ8_W8A8_GROUPED_SRC,
            "gemv_oq8_w8a8_grouped",
        )?;
        let wp = w_i8.buf.as_ptr();
        let wsp = w_scales.buf.as_ptr();
        let xqp = xq_i8.buf.as_ptr();
        let xsp = xs.buf.as_ptr();
        let yp = y_f32.buf.as_ptr();
        let mi = m as i32;
        let ki = k as i32;
        let gi = group as i32;
        self.launch_kernargs(
            "gemv_oq8_w8a8_grouped",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr wp, ptr wsp, ptr xqp, ptr xsp, ptr yp, i32 mi, i32 ki, i32 gi],
        )
    }
    /// y = A_q8_0 * x (quantized GEMV for Q8_0)
    /// F16-weight × F32-input GEMV. y[m] = W_f16[m, k] @ x_f32[k].
    /// Keeps full F32 input precision — use this for full-precision F16
    /// weights instead of the WMMA F16×F16 path (which converts the F32
    /// input to F16 first, losing ~13 bits of mantissa).
    /// Convert `n` f32 elements in `src` to f16 in `dst` (persistent buffers).
    /// Used to build an untied F16 lm_head from the F32 tied-embed table.
    pub fn convert_f32_to_f16_into(
        &mut self,
        src: &GpuTensor,
        dst: &GpuTensor,
        n: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "convert_f32_to_f16",
            kernels::GEMM_HFQ4G256_RESIDUAL_FP16_SRC,
            "convert_f32_to_f16",
        )?;
        let in_ptr = src.buf.as_ptr();
        let out_ptr = dst.buf.as_ptr();
        let n_val = n as i32;
        let grid = n.div_ceil(256) as u32;
        self.launch_kernargs(
            "convert_f32_to_f16",
            [grid, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr in_ptr, ptr out_ptr, i32 n_val],
        )
    }

    pub fn gemv_f16_xf32(
        &mut self,
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gemv_f16_xf32", kernels::GEMV_F16_XF32_SRC, "gemv_f16_xf32")?;

        let w_ptr = weight.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;

        // Cap the grid and grid-stride over rows: at huge M (lm_head, 262k rows)
        // one workgroup/row makes the command processor dominate (dispatch-bound).
        let grid = (m as u32).min(8192);
        let r = self.launch_kernargs(
            "gemv_f16_xf32",
            [grid, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr w_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        );
        self.maybe_capture_activation(weight, x, 1, k);
        r
    }
    /// [`Self::gemv_f16_xf32`] for a few long rows: one 256-thread workgroup
    /// per row instead of one wave (`gemv_f16_xf32_wide`).
    pub fn gemv_f16_xf32_wide(
        &mut self,
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.gemv_f16_xf32_wide_rows(weight, x, y, m, k, 1)
    }

    /// [`Self::gemv_f16_xf32_wide`] for `nr` rows of x (`[nr][k]` -> `[nr][m]`)
    /// in one launch; each row is bit-identical to the single-row call.
    pub fn gemv_f16_xf32_wide_rows(
        &mut self,
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        nr: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_f16_xf32",
            kernels::GEMV_F16_XF32_SRC,
            "gemv_f16_xf32_wide",
        )?;
        self.launch_kernargs(
            "gemv_f16_xf32_wide",
            [m as u32, nr as u32, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr weight.buf.as_ptr(), ptr x.buf.as_ptr(), ptr y.buf.as_ptr(),
                       i32 m as i32, i32 k as i32],
        )
    }
    /// F16-weight × F32-input GEMV with fused residual add.
    pub fn gemv_f16_xf32_residual(
        &mut self,
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_f16_xf32_residual",
            kernels::GEMV_F16_XF32_RESIDUAL_SRC,
            "gemv_f16_xf32_residual",
        )?;

        let w_ptr = weight.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;

        self.launch_kernargs(
            "gemv_f16_xf32_residual",
            [m as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr w_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val],
        )
    }
    /// Batched F16-weight × F32-input GEMV with fused residual add.
    pub fn gemv_f16_xf32_residual_batched(
        &mut self,
        weight: &GpuTensor,
        x: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemv_f16_xf32_residual_batched",
            kernels::GEMV_F16_XF32_RESIDUAL_BATCHED_SRC,
            "gemv_f16_xf32_residual_batched",
        )?;

        let w_ptr = weight.buf.as_ptr();
        let x_ptr = x.buf.as_ptr();
        let y_ptr = y.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let b_val = batch_size as i32;

        self.launch_kernargs(
            "gemv_f16_xf32_residual_batched",
            [m as u32, batch_size as u32, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr w_ptr, ptr x_ptr, ptr y_ptr, i32 m_val, i32 k_val, i32 b_val],
        )
    }
}

/// Where an expert-slot GEMV finds its experts' weights.
#[derive(Clone, Copy)]
pub enum SlotWeights<'a> {
    /// Slot s is `list[s]` (up to 16, passed as kernel arguments).
    List(&'a [&'a GpuTensor]),
    /// Slot s is `table[ids[s]]`: a device u64 table of expert base pointers
    /// and the router's i32 top-k ids, both on the GPU.
    Table {
        table: &'a GpuTensor,
        ids: &'a GpuTensor,
        n_slots: usize,
        /// Consecutive slots that read the same input row (1 = per `x_stride`
        /// as before; a verify of n rows x top-k passes k, stride = hidden).
        x_group: usize,
    },
}

impl SlotWeights<'_> {
    fn len(&self) -> usize {
        match self {
            SlotWeights::List(w) => w.len(),
            SlotWeights::Table { n_slots, .. } => *n_slots,
        }
    }
}

/// Expert slots of a `*_k8_indexed` launch: the router's id count, at most 8.
/// A fixed 8 read past a smaller top-k's id buffer (tiny MiniMax routes 2) and
/// wrote past its output slabs.
fn moe_k8_slots(topk_indices: &GpuTensor) -> u32 {
    topk_indices.numel().clamp(1, 8) as u32
}

/// `HIPFIRE_GEMV_ROWS4=0` keeps Q8_0 verify rows on the runtime-`nr` kernel
/// (the debug A/B for `gemv_q8_0_rows4_N`).
fn rows4_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_GEMV_ROWS4").as_deref() != Ok("0"))
}

/// `HIPFIRE_OQ4_ROWS_V2=0` keeps gemv_oq4_rows v1.
/// `HIPFIRE_OQ4_ROWS_W4=0`: debug A/B for the four-weight-rows-a-wave kernel.
fn oq4_rows_w4_ok(k: usize, nr: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("HIPFIRE_OQ4_ROWS_W4").map_or(true, |v| v != "0"));
    on && k % 1024 == 0 && (1..=4).contains(&nr)
}

fn oq4_rows_v2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_OQ4_ROWS_V2").as_deref() != Ok("0"))
}
