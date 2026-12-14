// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! MoE gating/routing dispatch (router top-k, expert gather). NB the moe_scalar_indexed_wrappers! macro + its 4 invocations stay in mod.rs for now (they delegate to gemv_* methods). Pure move (Phase 1 M2).

use super::{DType, Gpu, GpuTensor};
use crate::kernels;
use hip_bridge::HipResult;

impl Gpu {
    /// Raw F16/BF16 routed-MoE grouped GEMM, arch-dispatched. gfx1151 has tuned
    /// WMMA kernels; every other arch takes the portable scalar fallback, which
    /// shares the `expert_tile_ids` / `sorted_slot_index` / `x_row_div` contract
    /// and the `[m_total, M]` fp32 output layout exactly.
    ///
    /// Without this, `moe_grouped_gemm_supported_for_dtype` admitting
    /// `F16 | BF16 => arch.starts_with("gfx")` reached a gfx1151-only entry point
    /// and panicked on every other RDNA part — batched MoE prefill was
    /// unreachable on gfx1103 for exactly that reason.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_raw_moe_grouped(
        &mut self,
        dtype: DType,
        expert_weight_ptrs: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        x_src: &GpuTensor,
        y_grouped: &GpuTensor,
        m: usize,
        k: usize,
        x_row_div: usize,
        m_total: usize,
        x_src_rows: usize,
    ) -> HipResult<()> {
        if self.arch == "gfx1151" {
            return match dtype {
                DType::F16 => self.gemm_f16_moe_grouped_wmma_gfx1151(
                    expert_weight_ptrs,
                    expert_tile_ids,
                    sorted_slot_index,
                    x_src,
                    y_grouped,
                    m,
                    k,
                    x_row_div,
                    m_total,
                    x_src_rows,
                ),
                DType::BF16 => self.gemm_bf16_moe_grouped_wmma_gfx1151(
                    expert_weight_ptrs,
                    expert_tile_ids,
                    sorted_slot_index,
                    x_src,
                    y_grouped,
                    m,
                    k,
                    x_row_div,
                    m_total,
                    x_src_rows,
                ),
                _ => unreachable!("gemm_raw_moe_grouped: {dtype:?} is not a raw F16/BF16 dtype"),
            };
        }
        // The portable kernel reads X as f32 directly, so `x_src_rows` (the
        // fp16 staging extent) has no analogue here.
        self.gemm_raw_moe_grouped_portable(
            dtype,
            expert_weight_ptrs,
            expert_tile_ids,
            sorted_slot_index,
            x_src,
            y_grouped,
            m,
            k,
            x_row_div,
            m_total,
        )
    }

    /// Portable active-route grouped fallback for raw F16/BF16 expert weights.
    /// The fast gfx1151 path uses WMMA; this scalar kernel keeps streamed source
    /// calibration correct on RDNA2, other RDNA3 cards, RDNA4, and CDNA.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_raw_moe_grouped_portable(
        &mut self,
        dtype: DType,
        expert_weight_ptrs: &GpuTensor,
        expert_tile_ids: &GpuTensor,
        sorted_slot_index: &GpuTensor,
        x_src: &GpuTensor,
        y_grouped: &GpuTensor,
        m: usize,
        k: usize,
        x_row_div: usize,
        m_total: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(matches!(dtype, DType::F16 | DType::BF16));
        assert_eq!(x_src.dtype, DType::F32);
        assert_eq!(y_grouped.dtype, DType::F32);
        assert!(m <= i32::MAX as usize && k <= i32::MAX as usize);
        assert!(m_total <= i32::MAX as usize && x_row_div <= i32::MAX as usize);
        let kernel_name = match dtype {
            DType::F16 => "gemm_f16_moe_grouped_portable",
            DType::BF16 => "gemm_bf16_moe_grouped_portable",
            _ => unreachable!(),
        };
        self.ensure_kernel(
            kernel_name,
            kernels::GEMM_RAW_MOE_GROUPED_PORTABLE_SRC,
            kernel_name,
        )?;
        let ep = expert_weight_ptrs.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let xp = x_src.buf.as_ptr();
        let yp = y_grouped.buf.as_ptr();
        let m_val = m as i32;
        let k_val = k as i32;
        let xrd_val = x_row_div as i32;
        let mt_val = m_total as i32;
        let block = 256u32;
        let grid_x = (m as u32).div_ceil(block);
        let bytes = m_total
            .saturating_mul(m)
            .saturating_mul(k.saturating_mul(2).saturating_add(4));
        let timer = crate::profile::begin_timer(&self.hip, "gemm", kernel_name, bytes);
        let result = self.launch_kernargs(
            kernel_name,
            [grid_x, m_total as u32, 1],
            [block, 1, 1],
            0,
            &kernargs![ptr ep, ptr tp, ptr sp, ptr xp, ptr yp, i32 m_val, i32 k_val, i32 xrd_val, i32 mt_val],
        );
        if let Some(timer) = timer {
            timer.finish(&self.hip);
        }
        result
    }

    /// MoE router GPU softmax + top-K + (optional) renormalize. One
    /// workgroup, no D2H sync. Writes [k_top] i32 indices and [k_top]
    /// f32 weights to device buffers. Hardcoded k_top=8 to match A3B.
    /// Router softmax + top-`k_top` + optional renorm, in one launch.
    ///
    /// `k_top` is a runtime argument (capped at the kernel's `MAX_K`), not the
    /// compile-time 8 this was written with — Qwen3.8-Flash-Next routes top-10
    /// of 512.
    pub fn moe_softmax_topk_renorm(
        &mut self,
        logits: &GpuTensor,
        topk_idx: &GpuTensor, // i32 [k_top]
        topk_w: &GpuTensor,   // f32 [k_top]
        n_exp: usize,
        norm_topk: bool,
        k_top: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_softmax_topk",
            kernels::MOE_SOFTMAX_TOPK_SRC,
            "moe_softmax_topk_renorm",
        )?;
        let lp = logits.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let wp = topk_w.buf.as_ptr();
        let n = n_exp as i32;
        let nr = if norm_topk { 1i32 } else { 0i32 };
        let kt = k_top as i32;
        let bytes = n_exp * 4 + k_top * 8;
        let timer =
            crate::profile::begin_timer(&self.hip, "elementwise", "moe_softmax_topk_renorm", bytes);
        let result = self.launch_kernargs(
            "moe_softmax_topk_renorm",
            [1, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr lp, ptr ip, ptr wp, i32 n, i32 nr, i32 kt, i32 -1, i32 n,
                       ptr std::ptr::null_mut::<std::ffi::c_void>()],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// [`Self::moe_softmax_topk_renorm`] for `rows` rows in one launch (one
    /// workgroup per row; any `k_top` up to the kernel's MAX_K). `lead_id`
    /// writes each idx row as `[lead_id | k_top ids]` (stride `k_top + 1`).
    /// `sg_out`: `logits` rows are `n_exp + 1` wide, the last the shared
    /// expert's gate logit, which is copied to `sg_out[row]`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_softmax_topk_renorm_rows(
        &mut self,
        logits: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        n_exp: usize,
        norm_topk: bool,
        k_top: usize,
        rows: usize,
        lead_id: Option<usize>,
        sg_out: Option<&GpuTensor>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_softmax_topk",
            kernels::MOE_SOFTMAX_TOPK_SRC,
            "moe_softmax_topk_renorm",
        )?;
        self.launch_kernargs(
            "moe_softmax_topk_renorm",
            [rows as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr logits.buf.as_ptr(), ptr topk_idx.buf.as_ptr(), ptr topk_w.buf.as_ptr(),
                       i32 n_exp as i32, i32 norm_topk as i32, i32 k_top as i32,
                       i32 lead_id.map_or(-1, |v| v as i32),
                       i32 (n_exp + sg_out.is_some() as usize) as i32,
                       ptr sg_out.map_or(std::ptr::null_mut(), |t| t.buf.as_ptr())],
        )
    }
    /// MoE top-K + renorm given pre-softmaxed probs. Companion to the
    /// regular `softmax_f32`. The dispatch site runs `softmax_f32` first,
    /// then this kernel — same softmax math everywhere, no 1-ULP
    /// divergence between the routing path and a CPU reference.
    pub fn moe_topk_renorm_k8(
        &mut self,
        probs: &GpuTensor,    // [n_exp] f32, pre-softmaxed
        topk_idx: &GpuTensor, // i32 [k_top]
        topk_w: &GpuTensor,   // f32 [k_top]
        n_exp: usize,
        norm_topk: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_topk_renorm_k8",
            kernels::MOE_TOPK_RENORM_K8_SRC,
            "moe_topk_renorm_k8",
        )?;
        let lp = probs.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let wp = topk_w.buf.as_ptr();
        let n = n_exp as i32;
        let nr = if norm_topk { 1i32 } else { 0i32 };
        let bytes = n_exp * 4 + 8 * 8;
        let timer =
            crate::profile::begin_timer(&self.hip, "elementwise", "moe_topk_renorm_k8", bytes);
        let result = self.launch_kernargs(
            "moe_topk_renorm_k8",
            [1, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr lp, ptr ip, ptr wp, i32 n, i32 nr],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// N-batched MoE softmax + top-K + renorm. Grid = (N, 1, 1); one
    /// workgroup per token. `logits` is [N × n_exp], `topk_idx` is
    /// [N × K_TOP] i32, `topk_w` is [N × K_TOP] f32.
    pub fn moe_softmax_topk_renorm_k8_batched(
        &mut self,
        logits: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        n_exp: usize,
        norm_topk: bool,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_softmax_topk_k8_batched",
            kernels::MOE_SOFTMAX_TOPK_K8_BATCHED_SRC,
            "moe_softmax_topk_renorm_k8_batched",
        )?;
        let lp = logits.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let wp = topk_w.buf.as_ptr();
        let n = n_exp as i32;
        let nr = if norm_topk { 1i32 } else { 0i32 };
        let bytes = (n_exp * 4 + 8 * 8) * batch_size;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "moe_softmax_topk_renorm_k8_batched",
            bytes,
        );
        let result = self.launch_kernargs(
            "moe_softmax_topk_renorm_k8_batched",
            [batch_size as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr lp, ptr ip, ptr wp, i32 n, i32 nr],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Batched companion of `moe_topk_renorm_k8` for the prefill path.
    /// Takes pre-softmaxed probs of shape `[batch_size × n_exp]` and writes
    /// `[batch_size × K_TOP]` indices and weights. Caller must run a batched
    /// softmax (`gpu.softmax_f32` on a [batch_size × n_exp] tensor) before
    /// calling this kernel.
    pub fn moe_topk_renorm_k8_batched(
        &mut self,
        probs: &GpuTensor,
        topk_idx: &GpuTensor,
        topk_w: &GpuTensor,
        n_exp: usize,
        norm_topk: bool,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_topk_renorm_k8_batched",
            kernels::MOE_TOPK_RENORM_K8_BATCHED_SRC,
            "moe_topk_renorm_k8_batched",
        )?;
        let lp = probs.buf.as_ptr();
        let ip = topk_idx.buf.as_ptr();
        let wp = topk_w.buf.as_ptr();
        let n = n_exp as i32;
        let nr = if norm_topk { 1i32 } else { 0i32 };
        let bytes = (n_exp * 4 + 8 * 8) * batch_size;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "moe_topk_renorm_k8_batched",
            bytes,
        );
        let result = self.launch_kernargs(
            "moe_topk_renorm_k8_batched",
            [batch_size as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr lp, ptr ip, ptr wp, i32 n, i32 nr],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Combine pass for the atomic-free MoE down path. Sums K_TOP expert
    /// outputs per (token, m) weighted by topk_weights, accumulates into
    /// the residual stream. No cross-token contention — each token writes
    /// to its own M-column slice.
    pub fn moe_down_combine_k8_batched(
        &mut self,
        expert_outputs: &GpuTensor, // [batch_size × k_top × m] f32
        topk_weights: &GpuTensor,   // [batch_size × k_top] f32
        x_residual: &GpuTensor,     // [batch_size × m] f32 in-place +=
        m: usize,
        k_top: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_down_combine_k8_batched",
            kernels::MOE_DOWN_COMBINE_K8_BATCHED_SRC,
            "moe_down_combine_k8_batched",
        )?;
        let eop = expert_outputs.buf.as_ptr();
        let wp = topk_weights.buf.as_ptr();
        let xrp = x_residual.buf.as_ptr();
        let m_val = m as i32;
        let kt_val = k_top as i32;
        // BW: expert_outputs read N*K_TOP*M, topk_weights N*K_TOP, x_residual r+w 2*N*M.
        let bytes = (batch_size * k_top * m + batch_size * k_top + 2 * batch_size * m) * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "moe_down_combine_k8_batched",
            bytes,
        );
        let block_m: u32 = 256;
        let grid_x = (m as u32 + block_m - 1) / block_m;
        let result = self.launch_kernargs(
            "moe_down_combine_k8_batched",
            [grid_x, batch_size as u32, 1],
            [block_m, 1, 1],
            0,
            &kernargs![ptr eop, ptr wp, ptr xrp, i32 m_val, i32 kt_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// SGLang-style MoE scatter pipeline — Phase 1: per-expert histogram.
    /// Single-CTA LDS-atomic histogram of `topk_indices[total_slots]`.
    /// Output `expert_token_counts[num_experts]` holds RAW counts; Phase 2
    /// rewrites them in place as padded counts.
    pub fn moe_scatter_histogram_k8(
        &mut self,
        topk_indices: &GpuTensor,        // [total_slots] i32
        expert_token_counts: &GpuTensor, // [num_experts] i32, written
        total_slots: usize,
        num_experts: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_scatter_histogram_k8",
            kernels::MOE_SCATTER_HISTOGRAM_K8_SRC,
            "moe_scatter_histogram_k8",
        )?;
        let ip = topk_indices.buf.as_ptr();
        let cp = expert_token_counts.buf.as_ptr();
        let ts_val = total_slots as i32;
        let ne_val = num_experts as i32;
        let lds_bytes = (num_experts * 4) as u32;
        let bytes = (total_slots + num_experts) * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "moe_scatter_histogram_k8",
            bytes,
        );
        let result = self.launch_kernargs(
            "moe_scatter_histogram_k8",
            [1, 1, 1],
            [256, 1, 1],
            lds_bytes,
            &kernargs![ptr ip, ptr cp, i32 ts_val, i32 ne_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// SGLang-style MoE scatter pipeline — Phase 2: pad + exclusive scan.
    /// Rewrites `expert_token_counts` raw → padded (to a multiple of
    /// `block_m`) and writes `expert_offsets[num_experts + 1]` with the
    /// exclusive prefix sum. `expert_offsets[num_experts]` is M_total.
    pub fn moe_scatter_offsets_k8(
        &mut self,
        expert_token_counts: &GpuTensor, // [E] i32, in: raw, out: padded
        expert_offsets: &GpuTensor,      // [E+1] i32, written
        num_experts: usize,
        block_m: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_scatter_offsets_k8",
            kernels::MOE_SCATTER_OFFSETS_K8_SRC,
            "moe_scatter_offsets_k8",
        )?;
        let cp = expert_token_counts.buf.as_ptr();
        let op = expert_offsets.buf.as_ptr();
        let ne_val = num_experts as i32;
        let bm_val = block_m as i32;
        let lds_bytes = (num_experts * 4) as u32;
        let bytes = (3 * num_experts + 1) * 4;
        let timer =
            crate::profile::begin_timer(&self.hip, "elementwise", "moe_scatter_offsets_k8", bytes);
        let result = self.launch_kernargs(
            "moe_scatter_offsets_k8",
            [1, 1, 1],
            [256, 1, 1],
            lds_bytes,
            &kernargs![ptr cp, ptr op, i32 ne_val, i32 bm_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// SGLang-style MoE scatter pipeline — Phase 3: scatter + tile ids.
    /// Writes `sorted_slot_index[m_total]` with each flat slot index at
    /// its bucket position (padding stays at the -1 sentinel) and
    /// `expert_tile_ids[m_total / block_m]` for the grouped-GEMM loop.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_scatter_permute_k8(
        &mut self,
        topk_indices: &GpuTensor,      // [total_slots] i32
        expert_offsets: &GpuTensor,    // [E+1] i32, exclusive padded scan
        sorted_slot_index: &GpuTensor, // [m_total] i32, written
        expert_tile_ids: &GpuTensor,   // [m_total / block_m] i32, written
        inverse_perm: &GpuTensor,      // [total_slots] i32, written: flat → sorted_pos
        total_slots: usize,
        num_experts: usize,
        m_total: usize,
        block_m: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_scatter_permute_k8",
            kernels::MOE_SCATTER_PERMUTE_K8_SRC,
            "moe_scatter_permute_k8",
        )?;
        let ip = topk_indices.buf.as_ptr();
        let op = expert_offsets.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let invp = inverse_perm.buf.as_ptr();
        let ts_val = total_slots as i32;
        let ne_val = num_experts as i32;
        let mt_val = m_total as i32;
        let bm_val = block_m as i32;
        let lds_bytes = (num_experts * 4) as u32;
        // BW: topk_indices + offsets + sorted_slot_index (init + writes)
        //     + expert_tile_ids (writes).
        let bytes = (total_slots + num_experts + 2 * m_total + m_total / block_m.max(1)) * 4;
        let timer =
            crate::profile::begin_timer(&self.hip, "elementwise", "moe_scatter_permute_k8", bytes);
        let result = self.launch_kernargs(
            "moe_scatter_permute_k8",
            [1, 1, 1],
            [256, 1, 1],
            lds_bytes,
            &kernargs![
                ptr ip, ptr op, ptr sp, ptr tp, ptr invp, i32 ts_val, i32 ne_val, i32 mt_val,
                i32 bm_val
            ],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Fused single-CTA scatter pipeline. Replaces histogram + offsets +
    /// permute with one launch — saves ~2 launches × ~75µs per MoE layer
    /// (≈2-3ms across 40 A3B layers).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_scatter_fused_k8(
        &mut self,
        topk_indices: &GpuTensor,        // [total_slots] i32
        expert_token_counts: &GpuTensor, // [E] i32, out: padded
        expert_offsets: &GpuTensor,      // [E+1] i32, out: exclusive scan
        sorted_slot_index: &GpuTensor,   // [m_total_max] i32, out
        expert_tile_ids: &GpuTensor,     // [m_total / block_m] i32, out
        inverse_perm: &GpuTensor,        // [total_slots] i32, out
        total_slots: usize,
        num_experts: usize,
        m_total_max: usize,
        block_m: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_scatter_fused_k8",
            kernels::MOE_SCATTER_FUSED_K8_SRC,
            "moe_scatter_fused_k8",
        )?;
        let ip = topk_indices.buf.as_ptr();
        let cp = expert_token_counts.buf.as_ptr();
        let op = expert_offsets.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let tp = expert_tile_ids.buf.as_ptr();
        let invp = inverse_perm.buf.as_ptr();
        let ts_val = total_slots as i32;
        let ne_val = num_experts as i32;
        let mtm_val = m_total_max as i32;
        let bm_val = block_m as i32;
        let lds_bytes = (num_experts * 4) as u32;
        let bytes = (total_slots + 2 * num_experts + 2 * total_slots + num_experts) * 4;
        let timer =
            crate::profile::begin_timer(&self.hip, "elementwise", "moe_scatter_fused_k8", bytes);
        let result = self.launch_kernargs(
            "moe_scatter_fused_k8",
            [1, 1, 1],
            [256, 1, 1],
            lds_bytes,
            &kernargs![
                ptr ip, ptr cp, ptr op, ptr sp, ptr tp, ptr invp, i32 ts_val, i32 ne_val,
                i32 mtm_val, i32 bm_val
            ],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Path 2 down combine. Per (token, m) iterates K_TOP slots via
    /// `inverse_perm[token*K_TOP + k]`, applies topk_weights, and += into
    /// `x_residual`. No atomic contention (each (token, m) is owned by
    /// one thread).
    pub fn moe_down_combine_grouped_k8(
        &mut self,
        y_down_grouped: &GpuTensor, // [m_total × dim] f32
        inverse_perm: &GpuTensor,   // [N*K_TOP] i32
        topk_weights: &GpuTensor,   // [N × K_TOP] f32
        x_residual: &GpuTensor,     // [N × dim] f32 in-place +=
        dim: usize,
        k_top: usize,
        n: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_down_combine_grouped_k8",
            kernels::MOE_DOWN_COMBINE_GROUPED_K8_SRC,
            "moe_down_combine_grouped_k8",
        )?;
        let yp = y_down_grouped.buf.as_ptr();
        let ip = inverse_perm.buf.as_ptr();
        let wp = topk_weights.buf.as_ptr();
        let xrp = x_residual.buf.as_ptr();
        let dim_val = dim as i32;
        let kt_val = k_top as i32;
        let block: u32 = 256;
        let grid_x = (dim as u32 + block - 1) / block;
        let bytes = (n * dim * 4 * 2 + n * k_top * 4 + n * k_top * 4) as usize;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "moe_down_combine_grouped_k8",
            bytes,
        );
        let result = self.launch_kernargs(
            "moe_down_combine_grouped_k8",
            [grid_x, n as u32, 1],
            [block, 1, 1],
            0,
            &kernargs![ptr yp, ptr ip, ptr wp, ptr xrp, i32 dim_val, i32 kt_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Path 2 unscatter combine for gate_up. Reads Y_grouped[m_total ×
    /// 2*mi] and writes the gate half (rows 0..mi) into `y_gate[token,
    /// k_rank, :]` and the up half (rows mi..2*mi) into `y_up[token,
    /// k_rank, :]`, where (token, k_rank) is recovered from
    /// `sorted_slot_index[slot]`. Padding slots are skipped.
    pub fn moe_gate_up_unscatter_k8(
        &mut self,
        y_grouped: &GpuTensor,         // [m_total × (2*mi)] f32
        sorted_slot_index: &GpuTensor, // [m_total] i32
        y_gate: &GpuTensor,            // [N × K_TOP × mi] f32, written
        y_up: &GpuTensor,              // [N × K_TOP × mi] f32, written
        mi: usize,
        k_top: usize,
        m_total: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_gate_up_unscatter_k8",
            kernels::MOE_GATE_UP_UNSCATTER_K8_SRC,
            "moe_gate_up_unscatter_k8",
        )?;
        let yp = y_grouped.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let gp = y_gate.buf.as_ptr();
        let up = y_up.buf.as_ptr();
        let mi_val = mi as i32;
        let kt_val = k_top as i32;
        let mt_val = m_total as i32;
        let block: u32 = 256;
        let grid_x = (mi as u32 + block - 1) / block;
        // BW: Y_grouped read (m_total*2*mi*4) + y_gate write (m_total*mi*4)
        //     + y_up write (m_total*mi*4) + sorted_slot_index (m_total*4).
        let bytes = (m_total * 2 * mi + m_total * 2 * mi + m_total) * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "moe_gate_up_unscatter_k8",
            bytes,
        );
        let result = self.launch_kernargs(
            "moe_gate_up_unscatter_k8",
            // m_total in grid.x (limit 2^31), mi-tile in grid.y — m_total exceeds
            // the 65535 grid.y limit past ~8k prefill tokens (m_total = N*K_TOP).
            [m_total as u32, grid_x, 1],
            [block, 1, 1],
            0,
            &kernargs![ptr yp, ptr sp, ptr gp, ptr up, i32 mi_val, i32 kt_val, i32 mt_val],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Phase D1 fused unscatter + SwiGLU + asymmetric clamp.
    /// Combines `moe_gate_up_unscatter_k8` + `deepseek4_silu_mul_clamp_f32_batched`
    /// into one launch. Writes silu(clamp(gate)) * clamp(up) directly to
    /// `moe_gate_batch`. The `moe_up_batch` intermediate is no longer
    /// produced — caller stops allocating it on the fused path.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_unscatter_silu_clamp_k8(
        &mut self,
        y_grouped: &GpuTensor,         // [m_total × (2*mi)] f32
        sorted_slot_index: &GpuTensor, // [m_total] i32
        moe_gate_batch: &GpuTensor,    // [N × K_TOP × mi] f32, written
        mi: usize,
        k_top: usize,
        m_total: usize,
        swiglu_limit: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "moe_unscatter_silu_clamp_k8",
            kernels::MOE_UNSCATTER_SILU_CLAMP_K8_SRC,
            "moe_unscatter_silu_clamp_k8",
        )?;
        let yp = y_grouped.buf.as_ptr();
        let sp = sorted_slot_index.buf.as_ptr();
        let gp = moe_gate_batch.buf.as_ptr();
        let mi_val = mi as i32;
        let kt_val = k_top as i32;
        let mt_val = m_total as i32;
        let swiglu_lim = swiglu_limit;
        let block: u32 = 256;
        let grid_x = (mi as u32 + block - 1) / block;
        // BW: Y_grouped read (m_total*2*mi*4) + moe_gate_batch write
        // (m_total*mi*4) + sorted_slot_index (m_total*4).  Half the
        // write traffic vs the unfused path (no y_up output).
        let bytes = (m_total * 2 * mi + m_total * mi + m_total) * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "elementwise",
            "moe_unscatter_silu_clamp_k8",
            bytes,
        );
        let result = self.launch_kernargs(
            "moe_unscatter_silu_clamp_k8",
            [grid_x, m_total as u32, 1],
            [block, 1, 1],
            0,
            &kernargs![ptr yp, ptr sp, ptr gp, i32 mi_val, i32 kt_val, i32 mt_val, f32 swiglu_lim],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
}

/// Token rows per Oq4 gate_up tile-table entry: 64 runs the `_tt` kernel, which
/// dequantizes each weight fragment once for up to four 16-row token tiles; 16
/// runs the original one-tile kernel. `HIPFIRE_MOE_TILES_GU_ROWS=16` is the
/// debug override (bit-identical either way), and the one-wave fallback that
/// `HIPFIRE_MOE_TILES_LDS=0` selects only takes 16.
pub fn moe_tile_rows_gu() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let narrow = std::env::var("HIPFIRE_MOE_TILES_GU_ROWS").as_deref() == Ok("16")
            || std::env::var("HIPFIRE_MOE_TILES_LDS").as_deref() == Ok("0");
        if narrow {
            16
        } else {
            64
        }
    })
}

/// Which weight layout a [`Gpu::gemm_moe_tiles_f16_wmma`] tile table points at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeTileWeights {
    /// Oq4G256: nibbles then f32 group scales.
    Oq4G256,
    /// Compact Opus G128 with this block stride (bytes per row-group).
    OqCompactG128 { block_stride: usize },
}

impl Gpu {
    /// Every expert of a layer in one WMMA launch: `tiles` holds `n_tiles`
    /// `{weight ptr, row0 | nrows << 32}` u64 pairs over the expert-sorted rows
    /// of `x16` (f16 `[R][k]`); writes `y` (`[R][m]` f32). gfx11 only.
    /// [`Self::gemm_moe_tiles_f16_wmma`] for gate_up with the gather before it
    /// and the SwiGLU after it in the kernel: `x16` is `[tokens][k]` f16 (NOT
    /// gathered), `rows[r]` the token row of sorted row `r` (i32), `y` =
    /// `[R][m / 2]` f32 = `silu(gate) * up`. `m` = 2 * intermediate, gate half
    /// first. `Ok(false)`: no kernel for this format or shape, nothing launched.
    /// `HIPFIRE_MOE_TILES_GU_FUSED=0` is the debug A/B.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_moe_tiles_gu_swiglu_f16_wmma(
        &mut self,
        weights: MoeTileWeights,
        tiles: &GpuTensor,
        n_tiles: usize,
        x16: &GpuTensor,
        rows: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<bool> {
        self.bind_thread()?;
        // Only where the `_q` kernel would run: the tables are built for it.
        let func = match moe_tiles_q_func(weights, m, k) {
            Some("gemm_oq4_moe_tiles_f16_wmma_q") => "gemm_oq4_moe_tiles_f16_wmma_qgu",
            Some("gemm_oqc128_moe_tiles_f16_wmma_q_o1") => "gemm_oqc128_moe_tiles_f16_wmma_qgu_o1",
            Some("gemm_oqc128_moe_tiles_f16_wmma_q_o3") => "gemm_oqc128_moe_tiles_f16_wmma_qgu_o3",
            _ => return Ok(false),
        };
        if std::env::var("HIPFIRE_MOE_TILES_GU_FUSED").as_deref() == Ok("0") {
            return Ok(false);
        }
        self.ensure_kernel(
            "gemm_moe_tiles_f16_wmma",
            kernels::GEMM_MOE_TILES_F16_WMMA_SRC,
            func,
        )?;
        self.launch_kernargs(
            func,
            [
                (m / 2).div_ceil(moe_tiles_q_rows() / 2) as u32,
                n_tiles as u32,
                1,
            ],
            [moe_tiles_q_rows() as u32, 1, 1],
            0,
            &kernargs![ptr tiles.buf.as_ptr(), ptr x16.buf.as_ptr(), ptr rows.buf.as_ptr(),
                       ptr y.buf.as_ptr(), i32 m as i32, i32 k as i32],
        )?;
        Ok(true)
    }

    /// [`Self::gemm_moe_tiles_gu_swiglu_f16_wmma`] writing `y16` (`[R][m / 2]`
    /// f16) as `rotate_x_mq_narrow(.., group, f16)` would from its f32 output:
    /// the down projection's FWHT activation (`group` 128 or 256),
    /// bit-identical, without the f32 round trip. `Ok(false)`, nothing
    /// launched, where `m / 2` is not a multiple of `group` or there is no
    /// fused kernel. `HIPFIRE_MOE_TILES_GU_ROT=0` = A/B. `x16`'s rows are
    /// `k + x_pad` halves apart.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_moe_tiles_gu_swiglu_rot_f16_wmma(
        &mut self,
        weights: MoeTileWeights,
        tiles: &GpuTensor,
        n_tiles: usize,
        x16: &GpuTensor,
        rows: &GpuTensor,
        y16: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
        x_pad: usize,
    ) -> HipResult<bool> {
        self.bind_thread()?;
        let base = match moe_tiles_q_func(weights, m, k) {
            Some("gemm_oq4_moe_tiles_f16_wmma_q") => "gemm_oq4_moe_tiles_f16_wmma_qgu",
            Some("gemm_oqc128_moe_tiles_f16_wmma_q_o1") => "gemm_oqc128_moe_tiles_f16_wmma_qgu_o1",
            Some("gemm_oqc128_moe_tiles_f16_wmma_q_o3") => "gemm_oqc128_moe_tiles_f16_wmma_qgu_o3",
            _ => return Ok(false),
        };
        // A group must fit in a workgroup's columns: with 8 waves (128) there
        // is no FWHT-256 kernel, and the caller rotates separately.
        let func = match group {
            256 if moe_tiles_q_rows() / 2 >= 256 => format!("{base}_r"),
            128 => format!("{base}_r128"),
            _ => return Ok(false),
        };
        if (m / 2) % group != 0
            || std::env::var("HIPFIRE_MOE_TILES_GU_FUSED").as_deref() == Ok("0")
            || std::env::var("HIPFIRE_MOE_TILES_GU_ROT").as_deref() == Ok("0")
        {
            return Ok(false);
        }
        let (s1, s2) = if group == 256 {
            self.ensure_mq_signs()?;
            (&self.mq_signs1, &self.mq_signs2)
        } else {
            self.ensure_mq_signs_128()?;
            (&self.mq_signs1_128, &self.mq_signs2_128)
        };
        let (s1, s2) = (
            s1.as_ref().unwrap().buf.as_ptr(),
            s2.as_ref().unwrap().buf.as_ptr(),
        );
        self.ensure_kernel(
            "gemm_moe_tiles_f16_wmma",
            kernels::GEMM_MOE_TILES_F16_WMMA_SRC,
            &func,
        )?;
        self.launch_kernargs(
            &func,
            [
                (m / 2).div_ceil(moe_tiles_q_rows() / 2) as u32,
                n_tiles as u32,
                1,
            ],
            [moe_tiles_q_rows() as u32, 1, 1],
            0,
            &kernargs![ptr tiles.buf.as_ptr(), ptr x16.buf.as_ptr(), ptr rows.buf.as_ptr(),
                       ptr y16.buf.as_ptr(), i32 m as i32, i32 k as i32, ptr s1, ptr s2,
                       i32 x_pad as i32],
        )?;
        Ok(true)
    }

    /// Repack one row-major gate_up expert into the tile-major layout of
    /// `gemm_moe_tm_f16_wmma.hip` ([`moe_tm_bytes`] bytes at `dst`).
    pub fn moe_tm_pack(
        &mut self,
        weights: MoeTileWeights,
        src: &GpuTensor,
        dst: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (func, sg) = match weights {
            MoeTileWeights::Oq4G256 => ("moe_tm_pack_oq4", 256),
            MoeTileWeights::OqCompactG128 { block_stride: 68 } => ("moe_tm_pack_o1", 128),
            MoeTileWeights::OqCompactG128 { block_stride: 72 } => ("moe_tm_pack_o3", 128),
            _ => {
                return Err(hip_bridge::HipError::new(
                    0,
                    &format!("moe_tm_pack: no kernel for {weights:?}"),
                ))
            }
        };
        self.ensure_kernel(
            "gemm_moe_tm_f16_wmma",
            kernels::GEMM_MOE_TM_F16_WMMA_SRC,
            func,
        )?;
        self.launch_kernargs(
            func,
            [(m / 64) as u32, (k / 32 + k / sg + 1) as u32, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr src.buf.as_ptr(), ptr dst.buf.as_ptr(), i32 m as i32, i32 k as i32],
        )
    }

    /// Repack one row-major Oq4G256 down expert `[m, k]` tile-major
    /// ([`moe_tm_dn_bytes`] bytes at `dst`), for [`Self::moe_tm_dn`].
    pub fn moe_tm_pack_dn(
        &mut self,
        src: &GpuTensor,
        dst: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let func = "moe_tm_pack_oq4_dn";
        self.ensure_kernel(
            "gemm_moe_tm_f16_wmma",
            kernels::GEMM_MOE_TM_F16_WMMA_SRC,
            func,
        )?;
        self.launch_kernargs(
            func,
            [(m / 64) as u32, (k / 32 + k / 256 + 1) as u32, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr src.buf.as_ptr(), ptr dst.buf.as_ptr(), i32 m as i32, i32 k as i32],
        )
    }

    /// The routed down projection over tile-major copies
    /// ([`Self::moe_tm_pack_dn`]): `y16` `[rows, m]` f16 in `x16`'s sorted row
    /// order, entries of up to [`MOE_TM_DN_ROWS`] rows.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_tm_dn(
        &mut self,
        tiles: &GpuTensor,
        n_tiles: usize,
        x16: &GpuTensor,
        y16: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let func = "gemm_moe_tm_dn";
        self.ensure_kernel(
            "gemm_moe_tm_f16_wmma",
            kernels::GEMM_MOE_TM_F16_WMMA_SRC,
            func,
        )?;
        self.launch_kernargs(
            func,
            [m.div_ceil(512) as u32, n_tiles as u32, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr tiles.buf.as_ptr(), ptr x16.buf.as_ptr(), ptr y16.buf.as_ptr(),
                       i32 m as i32, i32 k as i32],
        )
    }

    /// [`Self::gemm_moe_tiles_gu_swiglu_rot_f16_wmma`] over tile-major copies:
    /// `tiles` points at [`Self::moe_tm_pack`] output, entries of up to
    /// [`MOE_TM_ROWS`] rows. Only where [`moe_tm_bytes`] is `Some`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_tm_gu_swiglu_rot(
        &mut self,
        weights: MoeTileWeights,
        tiles: &GpuTensor,
        n_tiles: usize,
        x16: &GpuTensor,
        rows: &GpuTensor,
        y16: &GpuTensor,
        m: usize,
        k: usize,
        group: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let func = match (weights, group) {
            (MoeTileWeights::Oq4G256, 256) => "gemm_moe_tm_gu_r",
            (MoeTileWeights::Oq4G256, _) => "gemm_moe_tm_gu_r128",
            (_, 256) => "gemm_moe_tm_gu_esc_r",
            _ => "gemm_moe_tm_gu_esc_r128",
        };
        let (s1, s2) = if group == 256 {
            self.ensure_mq_signs()?;
            (&self.mq_signs1, &self.mq_signs2)
        } else {
            self.ensure_mq_signs_128()?;
            (&self.mq_signs1_128, &self.mq_signs2_128)
        };
        let (s1, s2) = (
            s1.as_ref().unwrap().buf.as_ptr(),
            s2.as_ref().unwrap().buf.as_ptr(),
        );
        self.ensure_kernel(
            "gemm_moe_tm_f16_wmma",
            kernels::GEMM_MOE_TM_F16_WMMA_SRC,
            func,
        )?;
        self.launch_kernargs(
            func,
            [m.div_ceil(512) as u32, n_tiles as u32, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr tiles.buf.as_ptr(), ptr x16.buf.as_ptr(), ptr rows.buf.as_ptr(),
                       ptr y16.buf.as_ptr(), i32 m as i32, i32 k as i32, ptr s1, ptr s2],
        )
    }

    /// [`Self::gemm_moe_tiles_f16_wmma`] writing `y` as f16 (`[rows, m]`
    /// halves), for [`Self::moe_combine_sorted`] with `eo_f16`: the store and
    /// the combine's gather move half the bytes. Only the `_q` kernels do it;
    /// `false`, nothing launched, otherwise. `HIPFIRE_MOE_EO_F16=0` = A/B.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_moe_tiles_f16_wmma_yh(
        &mut self,
        weights: MoeTileWeights,
        tiles: &GpuTensor,
        n_tiles: usize,
        x16: &GpuTensor,
        y16: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<bool> {
        if moe_tiles_q_func(weights, m, k).is_none()
            || std::env::var("HIPFIRE_MOE_EO_F16").as_deref() == Ok("0")
        {
            return Ok(false);
        }
        self.gemm_moe_tiles_q(weights, tiles, n_tiles, x16, y16, m, k, true)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_moe_tiles_q(
        &mut self,
        weights: MoeTileWeights,
        tiles: &GpuTensor,
        n_tiles: usize,
        x16: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
        y_f16: bool,
    ) -> HipResult<()> {
        let func = match (
            moe_tiles_q_func(weights, m, k).expect("caller checked"),
            y_f16,
        ) {
            (f, false) => f,
            ("gemm_oq4_moe_tiles_f16_wmma_q", true) => "gemm_oq4_moe_tiles_f16_wmma_q_h",
            ("gemm_oqc128_moe_tiles_f16_wmma_q_o1", true) => {
                "gemm_oqc128_moe_tiles_f16_wmma_q_o1_h"
            }
            (_, true) => "gemm_oqc128_moe_tiles_f16_wmma_q_o3_h",
        };
        self.bind_thread()?;
        self.ensure_kernel(
            "gemm_moe_tiles_f16_wmma",
            kernels::GEMM_MOE_TILES_F16_WMMA_SRC,
            func,
        )?;
        self.launch_kernargs(
            func,
            [m.div_ceil(moe_tiles_q_rows()) as u32, n_tiles as u32, 1],
            [moe_tiles_q_rows() as u32, 1, 1],
            0,
            &kernargs![ptr tiles.buf.as_ptr(), ptr x16.buf.as_ptr(), ptr y.buf.as_ptr(),
                       i32 m as i32, i32 k as i32, i32 0],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_moe_tiles_f16_wmma(
        &mut self,
        weights: MoeTileWeights,
        tiles: &GpuTensor,
        n_tiles: usize,
        x16: &GpuTensor,
        y: &GpuTensor,
        m: usize,
        k: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // 2 weight tiles a wave, 512 weight rows a workgroup, entries of up to
        // 128 rows (`moe_tile_rows`).
        if moe_tiles_q_func(weights, m, k).is_some() {
            return self.gemm_moe_tiles_q(weights, tiles, n_tiles, x16, y, m, k, false);
        }
        if weights == MoeTileWeights::Oq4G256
            && k % 256 == 0
            && std::env::var("HIPFIRE_MOE_TILES_LDS").as_deref() != Ok("0")
        {
            // 128 weight rows per workgroup sharing the token tile via LDS. The
            // `_tt` twin takes entries of up to 64 rows (see `MOE_TILE_ROWS_GU`).
            let func = if moe_tile_rows_gu() > 16 {
                "gemm_oq4_moe_tiles_f16_wmma_lds_tt"
            } else {
                "gemm_oq4_moe_tiles_f16_wmma_lds"
            };
            self.ensure_kernel(
                "gemm_moe_tiles_f16_wmma",
                kernels::GEMM_MOE_TILES_F16_WMMA_SRC,
                func,
            )?;
            return self.launch_kernargs(
                func,
                [m.div_ceil(128) as u32, n_tiles as u32, 1],
                [256, 1, 1],
                0,
                &kernargs![ptr tiles.buf.as_ptr(), ptr x16.buf.as_ptr(), ptr y.buf.as_ptr(),
                           i32 m as i32, i32 k as i32],
            );
        }
        if let MoeTileWeights::OqCompactG128 { block_stride } = weights {
            if k % 128 == 0 && std::env::var("HIPFIRE_MOE_TILES_LDS").as_deref() != Ok("0") {
                // 1 or 3 overlay entries (stride 68 / 72): the `_tt` body, side
                // record read once per K group. HIPFIRE_MOE_TILES_TT=0 = A/B.
                let tt = std::env::var("HIPFIRE_MOE_TILES_TT").as_deref() != Ok("0");
                let func = match block_stride {
                    68 if tt => "gemm_oqc128_moe_tiles_f16_wmma_lds_tt_o1",
                    72 if tt => "gemm_oqc128_moe_tiles_f16_wmma_lds_tt_o3",
                    _ => "gemm_oqc128_moe_tiles_f16_wmma_lds",
                };
                self.ensure_kernel(
                    "gemm_moe_tiles_f16_wmma",
                    kernels::GEMM_MOE_TILES_F16_WMMA_SRC,
                    func,
                )?;
                return self.launch_kernargs(
                    func,
                    [m.div_ceil(128) as u32, n_tiles as u32, 1],
                    [256, 1, 1],
                    0,
                    &kernargs![ptr tiles.buf.as_ptr(), ptr x16.buf.as_ptr(), ptr y.buf.as_ptr(),
                               i32 m as i32, i32 k as i32, i32 block_stride as i32],
                );
            }
        }
        let (func, last) = match weights {
            MoeTileWeights::Oq4G256 => ("gemm_oq4_moe_tiles_f16_wmma", 256i32),
            MoeTileWeights::OqCompactG128 { block_stride } => {
                ("gemm_oqc128_moe_tiles_f16_wmma", block_stride as i32)
            }
        };
        self.ensure_kernel(
            "gemm_moe_tiles_f16_wmma",
            kernels::GEMM_MOE_TILES_F16_WMMA_SRC,
            func,
        )?;
        self.launch_kernargs(
            func,
            [m.div_ceil(16) as u32, n_tiles as u32, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr tiles.buf.as_ptr(), ptr x16.buf.as_ptr(), ptr y.buf.as_ptr(),
                       i32 m as i32, i32 k as i32, i32 last],
        )
    }

    /// `out[t] += sum_j w[t*k+j] * eo[inv[t*k+j]]` for `rows` token rows.
    pub fn moe_combine_sorted(
        &mut self,
        out: &GpuTensor,
        eo: &GpuTensor,
        inv: &GpuTensor,
        w: &GpuTensor,
        hidden: usize,
        k: usize,
        rows: usize,
        eo_f16: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gemm_moe_tiles_f16_wmma",
            kernels::GEMM_MOE_TILES_F16_WMMA_SRC,
            "moe_combine_sorted",
        )?;
        self.launch_kernargs(
            "moe_combine_sorted",
            [hidden.div_ceil(256) as u32, rows as u32, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr out.buf.as_ptr(), ptr eo.buf.as_ptr(), ptr inv.buf.as_ptr(),
                       ptr w.buf.as_ptr(), i32 hidden as i32, i32 k as i32, i32 eo_f16 as i32],
        )
    }
}

/// The `_q` MoE tile kernels (2 weight tiles a wave) need whole wave blocks.
/// `HIPFIRE_MOE_TILES_Q=0` falls back to the `_tt` kernels for an A/B.
fn moe_tiles_q(m: usize) -> bool {
    m % 32 == 0 && std::env::var("HIPFIRE_MOE_TILES_Q").as_deref() != Ok("0")
}

/// Weight rows a `_q` workgroup covers, and its thread count: 8 waves x 2
/// tiles of 16 (`GMT_QW` in the kernel).
fn moe_tiles_q_rows() -> usize {
    256
}

/// Token rows a tile-table entry covers for [`Gpu::moe_tm_gu_swiglu_rot`].
pub const MOE_TM_ROWS: usize = 48;
/// Rows an entry of [`Gpu::moe_tm_dn`] covers (`TM_DN_T` token tiles).
pub const MOE_TM_DN_ROWS: usize = 64;

/// Bytes of one Oq4G256 down expert `[m, k]` as [`Gpu::moe_tm_pack_dn`] packs
/// it, or `None` where [`Gpu::moe_tm_dn`] does not run.
pub fn moe_tm_dn_bytes(weights: MoeTileWeights, m: usize, k: usize) -> Option<usize> {
    if m % 64 != 0 || k % 256 != 0 || !matches!(weights, MoeTileWeights::Oq4G256) {
        return None;
    }
    Some(m / 64 * (k / 32 * 1024 + (k / 256 + 1) * 256))
}

/// Bytes of one expert's tile-major gate_up copy ([`Gpu::moe_tm_pack`]), or
/// `None` where there is no kernel for it. `group`: the down projection's FWHT.
pub fn moe_tm_bytes(weights: MoeTileWeights, m: usize, k: usize, group: usize) -> Option<usize> {
    if m % 64 != 0 || k % 256 != 0 || !matches!(group, 128 | 256) || (m / 2) % group != 0 {
        return None;
    }
    let (step, sg) = match weights {
        MoeTileWeights::Oq4G256 => (1024, 256),
        MoeTileWeights::OqCompactG128 {
            block_stride: 68 | 72,
        } => (1152, 128),
        _ => return None,
    };
    Some(m / 64 * (k / 32 * step + (k / sg + 1) * 256))
}

/// The `_q` kernel [`Gpu::gemm_moe_tiles_f16_wmma`] runs for these weights, if
/// it runs one.
fn moe_tiles_q_func(weights: MoeTileWeights, m: usize, k: usize) -> Option<&'static str> {
    if !moe_tiles_q(m) || std::env::var("HIPFIRE_MOE_TILES_LDS").as_deref() == Ok("0") {
        return None;
    }
    match weights {
        MoeTileWeights::Oq4G256 if k % 256 == 0 && moe_tile_rows_gu() > 16 => {
            Some("gemm_oq4_moe_tiles_f16_wmma_q")
        }
        MoeTileWeights::OqCompactG128 { block_stride }
            if k % 128 == 0 && std::env::var("HIPFIRE_MOE_TILES_TT").as_deref() != Ok("0") =>
        {
            match block_stride {
                68 => Some("gemm_oqc128_moe_tiles_f16_wmma_q_o1"),
                72 => Some("gemm_oqc128_moe_tiles_f16_wmma_q_o3"),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Token rows a tile-table entry may cover for these weights: 128 where the
/// `_q` kernels run (`GMT_QT` token tiles of 16), else what the kernels behind
/// them take. The caller builds its tables with this.
pub fn moe_tile_rows(weights: MoeTileWeights, m: usize, k: usize) -> usize {
    match (moe_tiles_q_func(weights, m, k), weights) {
        (Some(_), _) => 128,
        (None, MoeTileWeights::Oq4G256) => moe_tile_rows_gu(),
        (None, _) => 64,
    }
}
