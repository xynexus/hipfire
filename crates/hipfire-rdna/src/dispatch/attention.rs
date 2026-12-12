// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Attention dispatch: flash-decode / batched-prefill / GQA, sliding-window (SWA), TriAttention eviction, partial-flash (PFlash), and ViT attention. Pure move (Phase 1 M4).

use super::{DType, Gpu, GpuTensor};
use crate::kernels;
use hip_bridge::{DeviceBuffer, HipResult};
use std::ffi::c_void;

impl Gpu {
    /// Batched RMSNorm: normalize `batch` vectors of length `n` independently.
    /// x and out can be the same buffer (in-place). Weight is [n], applied per vector.
    /// TriAttention sidecar calibration: accumulate band statistics for one
    /// chunk's Q tensor (batched across all tokens in the chunk).
    ///
    /// q_batch: [n_tokens, n_heads, head_dim] f32 pre-RoPE Q (already on GPU).
    /// accs_sum_re/im/abs: [n_layers * n_heads * n_bands] f64 accumulators.
    /// accs_count: [n_layers * n_heads * n_bands] u64 sample counters.
    /// All accs_* buffers persist across calls; the kernel ADDS into them.
    ///
    /// Grid = [n_heads, n_bands, 1]. Block = [64, 1, 1]. Zero cross-block
    /// contention since each (layer, head, band) is written by exactly one
    /// block at a time (called sequentially per layer per chunk).
    pub fn triattn_accumulate(
        &mut self,
        q_batch: &DeviceBuffer,
        accs_sum_re: &DeviceBuffer,
        accs_sum_im: &DeviceBuffer,
        accs_sum_abs: &DeviceBuffer,
        accs_count: &DeviceBuffer,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        layer_idx: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "triattn_accumulate",
            kernels::TRIATTN_ACCUMULATE_SRC,
            "triattn_accumulate_f32",
        )?;

        let n_bands = head_dim / 2;

        let q_ptr = q_batch.as_ptr();
        let sre_ptr = accs_sum_re.as_ptr();
        let sim_ptr = accs_sum_im.as_ptr();
        let sab_ptr = accs_sum_abs.as_ptr();
        let cnt_ptr = accs_count.as_ptr();
        let nt = n_tokens as i32;
        let nh = n_heads as i32;
        let hd = head_dim as i32;
        let li = layer_idx as i32;

        self.launch_kernargs(
            "triattn_accumulate_f32",
            [n_heads as u32, n_bands as u32, 1],
            [64, 1, 1],
            0,
            &kernargs![
                ptr q_ptr, ptr sre_ptr, ptr sim_ptr, ptr sab_ptr, ptr cnt_ptr,
                i32 nt, i32 nh, i32 hd, i32 li
            ],
        )
    }
    /// GPU-side GQA attention.
    /// pos_buf: GPU buffer with single i32 position. Kernel computes seq_len = pos_buf[0] + 1.
    /// seq_len_hint: host-side seq_len for shared memory sizing (= pos + 1).
    pub fn attention_f32(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // gfx1103 (Phoenix): no-LDS flash-decode (register online softmax, small
        // LDS budget). Other archs use the fast LDS kernel; under graph capture its
        // shared mem is sized by a FIXED cap (see below) so it stays position-
        // independent and bakeable, instead of the max_seq sizing that overflows.
        let use_no_lds = self.arch_caps.is_gfx1103() && head_dim % 32 == 0;
        let (module, src, kname) = if use_no_lds {
            (
                "attention_f32_gfx1103",
                kernels::ATTENTION_F32_GFX1103_SRC,
                "attention_f32_gfx1103",
            )
        } else {
            ("attention", kernels::ATTENTION_SRC, "attention_f32")
        };
        self.ensure_kernel(module, src, kname)?;
        let func = &self.functions[kname];

        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut q_ptr = q.buf.as_ptr();
        let mut k_ptr = k_cache.buf.as_ptr();
        let mut v_ptr = v_cache.buf.as_ptr();
        let mut out_ptr = out.buf.as_ptr();
        let mut pos_ptr = pos_buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut ms = max_seq as i32;
        let mut sc = scale;

        let mut params: Vec<*mut c_void> = vec![
            &mut q_ptr as *mut _ as *mut c_void,
            &mut k_ptr as *mut _ as *mut c_void,
            &mut v_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut pos_ptr as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ms as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];

        // Under graph mode (active stream / capture) size the scores LDS by a FIXED
        // cap so shared mem is constant and bakeable — correct for seq_len <= cap.
        // 8192 → ~33KB LDS (fits the 64KB budget); callers that may exceed it must
        // gate graph use on pos < cap (see zaya `GRAPH_CTX_CAP`). Non-graph paths
        // keep the exact seq_len_hint sizing.
        const GRAPH_CTX_CAP: usize = 8192;
        let (block_size, shared_mem) = if use_no_lds {
            (32u32, 0u32)
        } else {
            let effective_seq = if self.active_stream.is_some() {
                GRAPH_CTX_CAP.min(max_seq)
            } else {
                seq_len_hint
            };
            let block_size = (effective_seq.max(head_dim) as u32)
                .next_power_of_two()
                .min(256);
            let shared_mem = ((effective_seq + block_size as usize) * 4) as u32;
            (block_size, shared_mem)
        };

        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, 1, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Flash-decoding attention: split KV scan for long sequences.
    /// Automatically chooses single-block or multi-block based on seq_len.
    pub fn attention_flash(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        partials: &GpuTensor,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        // Choose chunk size: aim for 4-16 chunks
        let chunk_size = if seq_len <= 128 { seq_len } else { 128 };
        let n_chunks = (seq_len + chunk_size - 1) / chunk_size;

        // Phase 1: compute partial attention per chunk
        self.ensure_kernel(
            "attention_flash_partial",
            kernels::ATTENTION_FLASH_SRC,
            "attention_flash_partial",
        )?;

        let q_ptr = q.buf.as_ptr();
        let k_ptr = k_cache.buf.as_ptr();
        let v_ptr = v_cache.buf.as_ptr();
        let p_ptr = partials.buf.as_ptr();
        let sl = seq_len as i32;
        let nh = n_heads as i32;
        let nkv = n_kv_heads as i32;
        let hd = head_dim as i32;
        let ms = max_seq as i32;
        let sc = scale;
        let cs = chunk_size as i32;

        let block_size = 128u32.min(chunk_size as u32).next_power_of_two();
        let shared_mem = ((chunk_size + block_size as usize) * 4) as u32;

        self.launch_kernargs(
            "attention_flash_partial",
            [n_heads as u32, n_chunks as u32, 1],
            [block_size, 1, 1],
            shared_mem,
            &kernargs![
                ptr q_ptr, ptr k_ptr, ptr v_ptr, ptr p_ptr,
                i32 sl, i32 nh, i32 nkv, i32 hd, i32 ms, f32 sc, i32 cs
            ],
        )?;

        // Phase 2: reduce partials
        self.ensure_kernel(
            "attention_flash_reduce",
            kernels::ATTENTION_FLASH_SRC,
            "attention_flash_reduce",
        )?;

        let p_ptr2 = partials.buf.as_ptr();
        let out_ptr = out.buf.as_ptr();
        let nh2 = n_heads as i32;
        let nc = n_chunks as i32;
        let hd2 = head_dim as i32;

        let reduce_block = head_dim.min(256) as u32;
        self.launch_kernargs(
            "attention_flash_reduce",
            [n_heads as u32, 1, 1],
            [reduce_block, 1, 1],
            0,
            &kernargs![ptr p_ptr2, ptr out_ptr, i32 nh2, i32 nc, i32 hd2],
        )
    }
    /// GQA-aware split-K flash decode: one phase-1 block per (kv_head, chunk)
    /// reuses a single K/V load across its query-head group (n_heads/n_kv_heads),
    /// so the KV cache is traversed n_kv_heads× not n_heads×. Phase-2 reuses
    /// `attention_flash_reduce`. Same partials buffer as `attention_flash`.
    pub fn attention_flash_gqa(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        partials: &GpuTensor,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let cs_cap = std::env::var("HIPFIRE_GQA_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let chunk_size = if seq_len <= cs_cap { seq_len } else { cs_cap };
        let n_chunks = (seq_len + chunk_size - 1) / chunk_size;

        self.ensure_kernel(
            "attention_flash_gqa_partial",
            kernels::ATTENTION_FLASH_GQA_SRC,
            "attention_flash_gqa_partial",
        )?;
        let q_ptr = q.buf.as_ptr();
        let k_ptr = k_cache.buf.as_ptr();
        let v_ptr = v_cache.buf.as_ptr();
        let p_ptr = partials.buf.as_ptr();
        let sl = seq_len as i32;
        let nh = n_heads as i32;
        let nkv = n_kv_heads as i32;
        let hd = head_dim as i32;
        let ms = max_seq as i32;
        let sc = scale;
        let cs = chunk_size as i32;
        let block = 128u32.min(chunk_size as u32).next_power_of_two();
        let shmem = ((chunk_size + block as usize) * 4) as u32;
        self.launch_kernargs(
            "attention_flash_gqa_partial",
            [n_kv_heads as u32, n_chunks as u32, 1],
            [block, 1, 1],
            shmem,
            &kernargs![
                ptr q_ptr, ptr k_ptr, ptr v_ptr, ptr p_ptr,
                i32 sl, i32 nh, i32 nkv, i32 hd, i32 ms, f32 sc, i32 cs
            ],
        )?;

        self.ensure_kernel(
            "attention_flash_reduce",
            kernels::ATTENTION_FLASH_SRC,
            "attention_flash_reduce",
        )?;
        let p2_ptr = partials.buf.as_ptr();
        let o_ptr = out.buf.as_ptr();
        let nh2 = n_heads as i32;
        let nc = n_chunks as i32;
        let hd2 = head_dim as i32;
        self.launch_kernargs(
            "attention_flash_reduce",
            [n_heads as u32, 1, 1],
            [head_dim.min(256) as u32, 1, 1],
            0,
            &kernargs![ptr p2_ptr, ptr o_ptr, i32 nh2, i32 nc, i32 hd2],
        )
    }
    /// Single-launch GQA decode: one block per kv_head streams all KV once,
    /// accumulates online-softmax for the group in LDS, writes O. No partials,
    /// no reduce. Grid = n_kv_heads. Probe of launch-vs-occupancy floor.
    pub fn attention_flash_gqa_fused(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        self.ensure_kernel(
            "attention_flash_gqa_fused",
            kernels::ATTENTION_FLASH_GQA_FUSED_SRC,
            "attention_flash_gqa_fused",
        )?;
        let f = &self.functions["attention_flash_gqa_fused"];
        let mut q_ptr = q.buf.as_ptr();
        let mut k_ptr = k_cache.buf.as_ptr();
        let mut v_ptr = v_cache.buf.as_ptr();
        let mut o_ptr = out.buf.as_ptr();
        let mut sl = seq_len as i32;
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut ms = max_seq as i32;
        let mut sc = scale;
        let kv_group = n_heads / n_kv_heads;
        let block = 128u32;
        let shmem = ((kv_group * head_dim + block as usize) * 4) as u32;
        let mut p: Vec<*mut c_void> = vec![
            &mut q_ptr as *mut _ as *mut c_void,
            &mut k_ptr as *mut _ as *mut c_void,
            &mut v_ptr as *mut _ as *mut c_void,
            &mut o_ptr as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ms as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                f,
                [n_kv_heads as u32, 1, 1],
                [block, 1, 1],
                shmem,
                self.stream_ref(),
                &mut p,
            )
        }
    }
    /// Attention with HFQ4 KV blocks (72 bytes per head, co-located).
    pub fn attention_hfq4_kv(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let use_gfx1103 = self.arch_caps.is_gfx1103() && head_dim % 32 == 0;
        let (module, src, kname) = if use_gfx1103 {
            (
                "attention_q4_affine_kv_gfx1103",
                kernels::ATTENTION_Q4_AFFINE_KV_GFX1103_SRC,
                "attention_hfq4_kv_gfx1103",
            )
        } else {
            (
                "attention_hfq4_kv",
                kernels::ATTENTION_HFQ4_KV_SRC,
                "attention_hfq4_kv",
            )
        };
        self.ensure_kernel(module, src, kname)?;
        let func = &self.functions[kname];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut qp = q.buf.as_ptr();
        let mut kp = k_cache.buf.as_ptr();
        let mut vp = v_cache.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut pp = pos_buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut ms = max_seq as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ms as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let (block_size, shared_mem) = if use_gfx1103 {
            (32u32, 0u32)
        } else {
            let block_size = (seq_len_hint.max(head_dim) as u32)
                .next_power_of_two()
                .min(256);
            // scores[seq_len] + ws[block_size] + q_shared[head_dim]
            (
                block_size,
                ((seq_len_hint + block_size as usize + head_dim) * 4) as u32,
            )
        };
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, 1, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    pub fn attention_int8c_f16_kv(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let use_gfx1103 = self.arch_caps.is_gfx1103() && head_dim % 32 == 0;
        let (module, src, kname) = if use_gfx1103 {
            (
                "attention_int8c_f16_kv_gfx1103",
                kernels::ATTENTION_INT8C_F16_KV_GFX1103_SRC,
                "attention_int8c_f16_kv_gfx1103",
            )
        } else {
            (
                "attention_int8c_f16_kv",
                kernels::ATTENTION_INT8C_F16_KV_SRC,
                "attention_int8c_f16_kv",
            )
        };
        self.ensure_kernel(module, src, kname)?;
        let func = &self.functions[kname];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut qp = q.buf.as_ptr();
        let mut kp = k_cache.buf.as_ptr();
        let mut vp = v_cache.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut pp = pos_buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut ms = max_seq as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ms as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let (block_size, shared_mem) = if use_gfx1103 {
            (32u32, 0u32)
        } else {
            let block_size = (seq_len_hint.max(head_dim) as u32)
                .next_power_of_two()
                .min(256);
            (
                block_size,
                ((seq_len_hint + block_size as usize) * 4) as u32,
            )
        };
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, 1, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Attention with INT8 co-located KV blocks.
    pub fn attention_int8c_kv(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let use_gfx1103 = self.arch_caps.is_gfx1103() && head_dim % 32 == 0;
        let (module, src, kname) = if use_gfx1103 {
            (
                "attention_int8c_kv_gfx1103",
                kernels::ATTENTION_INT8C_KV_GFX1103_SRC,
                "attention_int8c_kv_gfx1103",
            )
        } else {
            (
                "attention_int8c_kv",
                kernels::ATTENTION_INT8C_KV_SRC,
                "attention_int8c_kv",
            )
        };
        self.ensure_kernel(module, src, kname)?;
        let func = &self.functions[kname];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut qp = q.buf.as_ptr();
        let mut kp = k_cache.buf.as_ptr();
        let mut vp = v_cache.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut pp = pos_buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut ms = max_seq as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ms as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let (block_size, shared_mem) = if use_gfx1103 {
            (32u32, 0u32)
        } else {
            let block_size = (seq_len_hint.max(head_dim) as u32)
                .next_power_of_two()
                .min(256);
            (
                block_size,
                ((seq_len_hint + block_size as usize + head_dim) * 4) as u32,
            )
        };
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, 1, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Attention with HFQ8 KV cache.
    pub fn attention_hfq8_kv(
        &mut self,
        q: &GpuTensor,
        k_data: &GpuTensor,
        k_scales: &GpuTensor,
        v_data: &GpuTensor,
        v_scales: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let use_gfx1103 = self.arch_caps.is_gfx1103() && head_dim % 32 == 0;
        let (module, src, kname) = if use_gfx1103 {
            (
                "attention_hfq8_kv_gfx1103",
                kernels::ATTENTION_HFQ8_KV_GFX1103_SRC,
                "attention_hfq8_kv_gfx1103",
            )
        } else {
            (
                "attention_hfq8_kv",
                kernels::ATTENTION_HFQ8_KV_SRC,
                "attention_hfq8_kv",
            )
        };
        self.ensure_kernel(module, src, kname)?;
        let func = &self.functions[kname];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut qp = q.buf.as_ptr();
        let mut kd = k_data.buf.as_ptr();
        let mut ks = k_scales.buf.as_ptr();
        let mut vd = v_data.buf.as_ptr();
        let mut vs = v_scales.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut pp = pos_buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut ms = max_seq as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ms as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let (block_size, shared_mem) = if use_gfx1103 {
            (32u32, 0u32)
        } else {
            let block_size = (seq_len_hint.max(head_dim) as u32)
                .next_power_of_two()
                .min(256);
            (
                block_size,
                ((seq_len_hint + block_size as usize) * 4) as u32,
            )
        };
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, 1, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Attention with INT8 KV (separate scale array).
    pub fn attention_int8_kv(
        &mut self,
        q: &GpuTensor,
        k_vals: &GpuTensor,
        k_scales: &GpuTensor,
        v_vals: &GpuTensor,
        v_scales: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let use_gfx1103 = self.arch_caps.is_gfx1103() && head_dim % 32 == 0;
        let (module, src, kname) = if use_gfx1103 {
            (
                "attention_int8_kv_gfx1103",
                kernels::ATTENTION_INT8_KV_GFX1103_SRC,
                "attention_int8_kv_gfx1103",
            )
        } else {
            (
                "attention_int8_kv",
                kernels::ATTENTION_INT8_KV_SRC,
                "attention_int8_kv",
            )
        };
        self.ensure_kernel(module, src, kname)?;
        let func = &self.functions[kname];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut q_ptr = q.buf.as_ptr();
        let mut kv_ptr = k_vals.buf.as_ptr();
        let mut ks_ptr = k_scales.buf.as_ptr();
        let mut vv_ptr = v_vals.buf.as_ptr();
        let mut vs_ptr = v_scales.buf.as_ptr();
        let mut out_ptr = out.buf.as_ptr();
        let mut pos_ptr = pos_buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut ms = max_seq as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut q_ptr as *mut _ as *mut c_void,
            &mut kv_ptr as *mut _ as *mut c_void,
            &mut ks_ptr as *mut _ as *mut c_void,
            &mut vv_ptr as *mut _ as *mut c_void,
            &mut vs_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut pos_ptr as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ms as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let (block_size, shared_mem) = if use_gfx1103 {
            (32u32, 0u32)
        } else {
            let block_size = (seq_len_hint.max(head_dim) as u32)
                .next_power_of_two()
                .min(256);
            (
                block_size,
                ((seq_len_hint + block_size as usize) * 4) as u32,
            )
        };
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, 1, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Batched causal attention: all query positions in one launch.
    /// Q: [seq_len × n_heads × head_dim], K/V: [seq_len × n_kv_heads × head_dim].
    pub fn attention_causal_batched(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        out: &GpuTensor,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // gfx1103 (Phoenix): no-LDS variant (one wave32 per (head, query),
        // register online softmax) removes the scores[qpos+1] LDS ceiling.
        let use_gfx1103 = self.arch_caps.is_gfx1103() && head_dim % 32 == 0;
        let (module, src, kname) = if use_gfx1103 {
            (
                "attention_causal_batched_gfx1103",
                kernels::ATTENTION_CAUSAL_BATCHED_GFX1103_SRC,
                "attention_causal_batched_gfx1103",
            )
        } else {
            (
                "attention_causal_batched",
                kernels::ATTENTION_CAUSAL_BATCHED_SRC,
                "attention_causal_batched",
            )
        };
        self.ensure_kernel(module, src, kname)?;
        let func = &self.functions[kname];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut qp = q.buf.as_ptr();
        let mut kp = k.buf.as_ptr();
        let mut vp = v.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut sl = seq_len as i32;
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sc = scale;
        let mut causal = 0i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut causal as *mut _ as *mut c_void,
        ];
        // Block size: enough threads to cover head_dim and seq_len
        let (block_size, shared_mem) = if use_gfx1103 {
            (32u32, 0u32)
        } else {
            let block_size = 128u32.min((seq_len.max(head_dim) as u32).next_power_of_two());
            // Shared: scores[seq_len] + workspace[block_size]
            (block_size, ((seq_len + block_size as usize) * 4) as u32)
        };
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, seq_len as u32, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Batched causal attention with Q8_0 quantized KV cache. Processes N
    /// queries in one launch; each query b has its own causal window read
    /// from positions[b] (i.e. attend to 0..positions[b]+1). Q and out are
    /// [batch_size × n_heads × head_dim] row-major; K/V caches are the same
    /// layout as `attention_q8_0_kv` and must already contain the prefix
    /// through positions[batch_size-1].
    ///
    /// Byte-exact with N single-token calls at batch_size=1, positions[0]=pos.
    ///
    /// `max_ctx_len` is the maximum seq_len = max(positions[b]) + 1 across
    /// the batch; used to size the shared memory allocation for scores[].
    pub fn attention_q8_0_kv_batched(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.attention_q8_0_kv_batched_masked(
            q,
            k_cache,
            v_cache,
            out,
            positions,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            max_ctx_len,
            batch_size,
            None,
            0,
            0,
        )
    }
    /// Batched causal attention with unquantized FP32 KV cache. Processes N
    /// queries in one launch; each query b has its own causal window read
    /// from positions[b].
    #[allow(clippy::too_many_arguments)]
    pub fn attention_f32_batched(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — delegates immediately to attention_f32_batched_masked.
        self.attention_f32_batched_masked(
            q,
            k_cache,
            v_cache,
            out,
            positions,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            max_ctx_len,
            batch_size,
            None,
            0,
            0,
        )
    }
    /// Tree-mask variant of `attention_f32_batched`. Normal batched prefill
    /// passes `tree_bias=None`; DDTree-style callers may pass a visibility
    /// bias with the same contract as `attention_q8_0_kv_batched_masked`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_f32_batched_masked(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
        tree_bias: Option<&GpuTensor>,
        block_start: usize,
        block_cols: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // gfx1103 (Phoenix): no-LDS batched variant (one wave32 per (head,row),
        // register online softmax) removes the scores[max_ctx_len] LDS ceiling.
        let use_gfx1103 = self.arch_caps.is_gfx1103() && head_dim % 32 == 0;
        let (module, src, kname) = if use_gfx1103 {
            (
                "attention_f32_batched_gfx1103",
                kernels::ATTENTION_F32_BATCHED_GFX1103_SRC,
                "attention_f32_batched_gfx1103",
            )
        } else {
            (
                "attention_f32_batched",
                kernels::ATTENTION_F32_BATCHED_SRC,
                "attention_f32_batched",
            )
        };
        self.ensure_kernel(module, src, kname)?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let q_ptr = q.buf.as_ptr();
        let k_ptr = k_cache.buf.as_ptr();
        let v_ptr = v_cache.buf.as_ptr();
        let out_ptr = out.buf.as_ptr();
        let pos_ptr = positions.buf.as_ptr();
        let bias_ptr: *mut std::ffi::c_void = match tree_bias {
            Some(t) => t.buf.as_ptr(),
            None => std::ptr::null_mut(),
        };
        let nh = n_heads as i32;
        let nkv = n_kv_heads as i32;
        let hd = head_dim as i32;
        let ms = max_seq as i32;
        let sc = scale;
        let bs = block_start as i32;
        let bc = block_cols as i32;
        let (block_size, shared_mem) = if use_gfx1103 {
            (32u32, 0u32)
        } else {
            let block_size = (max_ctx_len.max(head_dim) as u32)
                .next_power_of_two()
                .min(256);
            (
                block_size,
                ((max_ctx_len + block_size as usize + head_dim) * 4) as u32,
            )
        };
        let bytes =
            crate::profile::attention_f32_kv_bytes(n_heads, n_kv_heads, head_dim, max_ctx_len)
                * batch_size;
        let timer =
            crate::profile::begin_timer(&self.hip, "attention", "attention_f32_batched", bytes);
        let result = self.launch_kernargs(
            kname,
            [n_heads as u32, batch_size as u32, 1],
            [block_size, 1, 1],
            shared_mem,
            &kernargs![
                ptr q_ptr, ptr k_ptr, ptr v_ptr, ptr out_ptr, ptr pos_ptr, ptr bias_ptr,
                i32 nh, i32 nkv, i32 hd, i32 ms, f32 sc, i32 bs, i32 bc
            ],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    #[allow(clippy::too_many_arguments)]
    pub fn attention_f32_routed_batched(
        &mut self,
        q: &GpuTensor,
        k_ptrs: &GpuTensor,
        v_ptrs: &GpuTensor,
        out: &GpuTensor,
        row_session_indices: &GpuTensor,
        positions: &GpuTensor,
        ptr_layer_stride: usize,
        layer_index: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // gfx1103 (Phoenix): no-LDS routed variant removes the scores LDS.
        let use_gfx1103 = self.arch_caps.is_gfx1103() && head_dim % 32 == 0;
        let (module, src, kname) = if use_gfx1103 {
            (
                "attention_f32_routed_batched_gfx1103",
                kernels::ATTENTION_F32_ROUTED_BATCHED_GFX1103_SRC,
                "attention_f32_routed_batched_gfx1103",
            )
        } else {
            (
                "attention_f32_routed_batched",
                kernels::ATTENTION_F32_ROUTED_BATCHED_SRC,
                "attention_f32_routed_batched",
            )
        };
        self.ensure_kernel(module, src, kname)?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let q_ptr = q.buf.as_ptr();
        let k_ptrs_ptr = k_ptrs.buf.as_ptr();
        let v_ptrs_ptr = v_ptrs.buf.as_ptr();
        let out_ptr = out.buf.as_ptr();
        let row_session_indices_ptr = row_session_indices.buf.as_ptr();
        let pos_ptr = positions.buf.as_ptr();
        let ptr_stride = ptr_layer_stride as i32;
        let layer = layer_index as i32;
        let nh = n_heads as i32;
        let nkv = n_kv_heads as i32;
        let hd = head_dim as i32;
        let ms = max_seq as i32;
        let sc = scale;
        let (block_size, shared_mem) = if use_gfx1103 {
            (32u32, 0u32)
        } else {
            let block_size = (max_ctx_len.max(head_dim) as u32)
                .next_power_of_two()
                .min(256);
            (
                block_size,
                ((max_ctx_len + block_size as usize + head_dim) * 4) as u32,
            )
        };
        let bytes =
            crate::profile::attention_f32_kv_bytes(n_heads, n_kv_heads, head_dim, max_ctx_len)
                * batch_size;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "attention",
            "attention_f32_routed_batched",
            bytes,
        );
        let result = self.launch_kernargs(
            kname,
            [n_heads as u32, batch_size as u32, 1],
            [block_size, 1, 1],
            shared_mem,
            &kernargs![
                ptr q_ptr, ptr k_ptrs_ptr, ptr v_ptrs_ptr, ptr out_ptr,
                ptr row_session_indices_ptr, ptr pos_ptr,
                i32 ptr_stride, i32 layer, i32 nh, i32 nkv, i32 hd, i32 ms, f32 sc
            ],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    #[allow(clippy::too_many_arguments)]
    pub fn attention_q8_0_routed_batched(
        &mut self,
        q: &GpuTensor,
        k_ptrs: &GpuTensor,
        v_ptrs: &GpuTensor,
        out: &GpuTensor,
        row_session_indices: &GpuTensor,
        positions: &GpuTensor,
        ptr_layer_stride: usize,
        layer_index: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // gfx1103 (Phoenix): no-LDS routed variant removes the scores LDS.
        let use_gfx1103 = self.arch_caps.is_gfx1103() && head_dim % 32 == 0;
        let (module, src, kname) = if use_gfx1103 {
            (
                "attention_q8_0_routed_batched_gfx1103",
                kernels::ATTENTION_Q8_0_ROUTED_BATCHED_GFX1103_SRC,
                "attention_q8_0_routed_batched_gfx1103",
            )
        } else {
            (
                "attention_q8_0_routed_batched",
                kernels::ATTENTION_Q8_0_ROUTED_BATCHED_SRC,
                "attention_q8_0_routed_batched",
            )
        };
        self.ensure_kernel(module, src, kname)?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let q_ptr = q.buf.as_ptr();
        let k_ptrs_ptr = k_ptrs.buf.as_ptr();
        let v_ptrs_ptr = v_ptrs.buf.as_ptr();
        let out_ptr = out.buf.as_ptr();
        let row_session_indices_ptr = row_session_indices.buf.as_ptr();
        let pos_ptr = positions.buf.as_ptr();
        let ptr_stride = ptr_layer_stride as i32;
        let layer = layer_index as i32;
        let nh = n_heads as i32;
        let nkv = n_kv_heads as i32;
        let hd = head_dim as i32;
        let ms = max_seq as i32;
        let sc = scale;
        let (block_size, shared_mem) = if use_gfx1103 {
            (32u32, 0u32)
        } else {
            let block_size = (max_ctx_len.max(head_dim) as u32)
                .next_power_of_two()
                .min(256);
            (
                block_size,
                ((max_ctx_len + block_size as usize + head_dim) * 4) as u32,
            )
        };
        let bytes =
            crate::profile::attention_q8_0_kv_bytes(n_heads, n_kv_heads, head_dim, max_ctx_len)
                * batch_size;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "attention",
            "attention_q8_0_routed_batched",
            bytes,
        );
        let result = self.launch_kernargs(
            kname,
            [n_heads as u32, batch_size as u32, 1],
            [block_size, 1, 1],
            shared_mem,
            &kernargs![
                ptr q_ptr, ptr k_ptrs_ptr, ptr v_ptrs_ptr, ptr out_ptr,
                ptr row_session_indices_ptr, ptr pos_ptr,
                i32 ptr_stride, i32 layer, i32 nh, i32 nkv, i32 hd, i32 ms, f32 sc
            ],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Routed batched attention with a KVarN K cache + Q8_0 V (microbatching).
    /// Per-row session selects its caches from session-major pointer tables
    /// (`rec_ptrs` = 4-bit K records, `win_ptrs` = f32 recent window, `v_ptrs` =
    /// Q8_0 V); each row's `n_full_blocks` is derived from `positions[row]`.
    /// Mirrors `attention_q8_0_routed_batched`; K dequant is in place.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_kvarn_routed_batched(
        &mut self,
        // Must match the window's ALLOCATED dtype (KvCache::kvarn_window_dtype).
        window_f16: bool,
        q: &GpuTensor,
        rec_ptrs: &GpuTensor,
        win_ptrs: &GpuTensor,
        v_ptrs: &GpuTensor,
        out: &GpuTensor,
        row_session_indices: &GpuTensor,
        positions: &GpuTensor,
        ptr_layer_stride: usize,
        layer_index: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        // Unused since the kernel went chunked (LDS no longer scales with it);
        // kept so the call sites read the same as the other routed attentions.
        _max_ctx_len: usize,
        batch_size: usize,
        bits: usize,
        row_offset: usize,
    ) -> HipResult<()> {
        if self.kvarn_decode_wmma_ok(head_dim, bits)
            && n_heads % n_kv_heads.max(1) == 0
            && n_heads / n_kv_heads.max(1) <= 16
        {
            return self.attention_decode_kvarn_wmma_routed(
                window_f16,
                q,
                rec_ptrs,
                win_ptrs,
                v_ptrs,
                out,
                row_session_indices,
                positions,
                ptr_layer_stride,
                layer_index,
                n_heads,
                n_kv_heads,
                max_seq,
                batch_size,
                bits,
                row_offset,
            );
        }
        // Chunked online softmax, one workgroup per (row, KV head). It replaced
        // a whole-context kernel (scores[ctx] in LDS, one workgroup per query
        // head) that could not launch past ~15.9K positions and, measured on
        // gfx1151 with the 27B's 24q/4kv heads over 16 sessions, was 1.7-7x
        // slower at every context from 512 up: its LDS capped occupancy and its
        // query heads each re-streamed their shared KV head's K and V.
        self.attention_kvarn_routed_batched_chunked(
            window_f16,
            q,
            rec_ptrs,
            win_ptrs,
            v_ptrs,
            out,
            row_session_indices,
            positions,
            ptr_layer_stride,
            layer_index,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            batch_size,
            bits,
            row_offset,
            KVARN_ROUTED_CHUNK,
            true,
        )
    }

    /// `attention_kvarn_routed_batched` over any context: `chunk` positions at a
    /// time with an online softmax, so LDS is chunk-sized. Public so the parity
    /// example can force several chunks at small contexts.
    pub fn attention_kvarn_routed_batched_chunked(
        &mut self,
        window_f16: bool,
        q: &GpuTensor,
        rec_ptrs: &GpuTensor,
        win_ptrs: &GpuTensor,
        v_ptrs: &GpuTensor,
        out: &GpuTensor,
        row_session_indices: &GpuTensor,
        positions: &GpuTensor,
        ptr_layer_stride: usize,
        layer_index: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        batch_size: usize,
        bits: usize,
        row_offset: usize,
        chunk: usize,
        // One workgroup per (row, KV head) serving its whole query-head group,
        // rather than per (row, query head): K/V streamed once per group.
        gqa: bool,
    ) -> HipResult<()> {
        self.bind_thread()?;
        const GQA: [&str; 8] = [
            "attention_kvarn_routed_batched_gqa1",
            "attention_kvarn_routed_batched_gqa2",
            "attention_kvarn_routed_batched_gqa3",
            "attention_kvarn_routed_batched_gqa4",
            "attention_kvarn_routed_batched_gqa5",
            "attention_kvarn_routed_batched_gqa6",
            "attention_kvarn_routed_batched_gqa7",
            "attention_kvarn_routed_batched_gqa8",
        ];
        let group_heads = n_heads / n_kv_heads.max(1);
        let gqa = gqa && n_heads % n_kv_heads == 0 && (1..=8).contains(&group_heads);
        let func = if gqa {
            GQA[group_heads - 1]
        } else {
            "attention_kvarn_routed_batched_chunked"
        };
        self.ensure_kernel(
            "attention_kvarn_routed_batched",
            kernels::ATTENTION_KVARN_ROUTED_BATCHED_SRC,
            func,
        )?;
        const GROUP: usize = 128;
        assert!(
            bits == 2 || bits == 4 || bits == 8,
            "{func}: bits must be 2, 4 or 8, got {bits}"
        );
        let block_size = 256u32;
        // KVARN_CHUNK_MAX_D in the kernel: output dims per thread.
        assert!(
            head_dim <= block_size as usize * 4,
            "{func}: head_dim {head_dim} too wide"
        );
        let rec_bytes = (head_dim * GROUP).div_ceil(8 / bits) + head_dim * 2 * 2 + GROUP * 2;
        // Query heads per workgroup: KVARN_GQA_MAX_G / KVARN_GQA_MAX_D in the kernel.
        let g = if gqa { group_heads } else { 1 };
        if gqa {
            assert!(
                head_dim <= block_size as usize * 2,
                "{func}: head_dim {head_dim} too wide"
            );
        }
        let shared_mem = (g * (chunk + block_size as usize + head_dim) * 4) as u32;
        assert!(
            shared_mem <= KVARN_ROUTED_LDS_MAX,
            "{func}: chunk {chunk} overflows LDS"
        );
        let (q_ptr, rec_ptrs_ptr, win_ptrs_ptr, v_ptrs_ptr) = (
            q.buf.as_ptr(),
            rec_ptrs.buf.as_ptr(),
            win_ptrs.buf.as_ptr(),
            v_ptrs.buf.as_ptr(),
        );
        let (out_ptr, rsi_ptr, pos_ptr) = (
            out.buf.as_ptr(),
            row_session_indices.buf.as_ptr(),
            positions.buf.as_ptr(),
        );
        let (ptr_stride, layer, nh, nkv, hd, ms) = (
            ptr_layer_stride as i32,
            layer_index as i32,
            n_heads as i32,
            n_kv_heads as i32,
            head_dim as i32,
            max_seq as i32,
        );
        let sc = 1.0f32 / (head_dim as f32).sqrt();
        let (rb, gp, win_f16_i, bits_i, row_offset_i, chunk_i) = (
            rec_bytes as i32,
            GROUP as i32,
            i32::from(window_f16),
            bits as i32,
            row_offset as i32,
            chunk as i32,
        );
        if !gqa {
            return self.launch_kernargs(
                func,
                [n_heads as u32, batch_size as u32, 1],
                [block_size, 1, 1],
                shared_mem,
                &kernargs![
                    ptr q_ptr, ptr rec_ptrs_ptr, ptr win_ptrs_ptr, ptr v_ptrs_ptr,
                    ptr out_ptr, ptr rsi_ptr, ptr pos_ptr,
                    i32 ptr_stride, i32 layer, i32 nh, i32 nkv, i32 hd, i32 ms, f32 sc, i32 rb, i32 gp,
                    i32 win_f16_i, i32 bits_i, i32 row_offset_i, i32 chunk_i
                ],
            );
        }
        // Split-K over the context: one workgroup per (row, KV head) left the GPU
        // idle at long context (3 sessions at 25K positions: 12 workgroups, attention
        // 71% of a decode step). Splits past a row's context exit at once.
        // Only as many splits as it takes to fill the GPU: 64 sessions x 4 KV heads
        // are already 256 workgroups, and splitting them anyway (empty workgroups
        // past short contexts, plus the reduce) cost ~5% of 64-session decode.
        const TARGET_WORKGROUPS: usize = 256;
        let split_len = kvarn_decode_split_len(chunk);
        let n_splits = if split_len == 0 {
            1
        } else {
            let base = (batch_size * n_kv_heads).max(1);
            TARGET_WORKGROUPS
                .div_ceil(base)
                .clamp(1, max_seq.div_ceil(split_len).max(1))
        };
        // Each split walks an equal share of the capacity, never less than
        // split_len. Fixed split_len-long splits covered the context only when
        // the capacity clamp above bound; when the occupancy term did (27B, 8
        // sessions x 4 KV heads -> 8 splits x 2048 = 16384 positions), the rest
        // of every longer context -- its newest tokens included -- was never
        // read, and nothing reported it.
        let split_len = if n_splits > 1 {
            let c = chunk.max(1);
            split_len.max(max_seq.div_ceil(n_splits).div_ceil(c) * c)
        } else {
            split_len
        };
        debug_assert!(n_splits == 1 || n_splits * split_len >= max_seq);
        let partials = if n_splits > 1 {
            Some(self.alloc_tensor(
                &[batch_size * n_kv_heads * n_splits * g * (2 + head_dim)],
                DType::F32,
            )?)
        } else {
            None
        };
        let part_ptr = partials
            .as_ref()
            .map_or(std::ptr::null_mut(), |t| t.buf.as_ptr());
        let split_i = split_len as i32;
        let launched = self.launch_kernargs(
            func,
            [n_kv_heads as u32, batch_size as u32, n_splits as u32],
            [block_size, 1, 1],
            shared_mem,
            &kernargs![
                ptr q_ptr, ptr rec_ptrs_ptr, ptr win_ptrs_ptr, ptr v_ptrs_ptr,
                ptr out_ptr, ptr rsi_ptr, ptr pos_ptr,
                i32 ptr_stride, i32 layer, i32 nh, i32 nkv, i32 hd, i32 ms, f32 sc, i32 rb, i32 gp,
                i32 win_f16_i, i32 bits_i, i32 row_offset_i, i32 chunk_i,
                ptr part_ptr, i32 split_i
            ],
        );
        let reduced = match (&launched, &partials) {
            (Ok(()), Some(_)) => {
                self.ensure_kernel(
                    "attention_kvarn_routed_batched",
                    kernels::ATTENTION_KVARN_ROUTED_BATCHED_SRC,
                    "attention_kvarn_split_reduce",
                )?;
                let ns = n_splits as i32;
                self.launch_kernargs(
                    "attention_kvarn_split_reduce",
                    [n_heads as u32, batch_size as u32, 1],
                    [256, 1, 1],
                    0,
                    &kernargs![
                        ptr part_ptr, ptr out_ptr, i32 nh, i32 nkv, i32 hd, i32 ns, i32 row_offset_i
                    ],
                )
            }
            _ => Ok(()),
        };
        if let Some(t) = partials {
            let _ = self.free_tensor(t);
        }
        launched.and(reduced)
    }
    /// FP32 causal attention specialized for GQA groups where four query heads
    /// share one KV head. This is a full-precision KLD prefill fast path: it
    /// preserves FP32 score/output arithmetic and only reduces redundant K/V
    /// traffic across grouped query heads.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_f32_batched_gqa4(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_ctx_len: usize,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            n_kv_heads > 0 && n_heads % n_kv_heads == 0,
            "attention_f32_batched_gqa4: n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}",
        );
        let kv_group = n_heads / n_kv_heads;
        assert!(
            kv_group >= 4 && kv_group % 4 == 0,
            "attention_f32_batched_gqa4: GQA group {kv_group} must be a multiple of 4",
        );
        // gfx1103 (Phoenix): no-LDS GQA-4 variant (4 register online-softmax
        // states per wave32) removes the scores[4 * max_ctx_len] LDS.
        let use_gfx1103 = self.arch_caps.is_gfx1103() && head_dim % 32 == 0;
        let (module, src, kname) = if use_gfx1103 {
            (
                "attention_f32_batched_gqa4_gfx1103",
                kernels::ATTENTION_F32_BATCHED_GQA4_GFX1103_SRC,
                "attention_f32_batched_gqa4_gfx1103",
            )
        } else {
            (
                "attention_f32_batched_gqa4",
                kernels::ATTENTION_F32_BATCHED_SRC,
                "attention_f32_batched_gqa4",
            )
        };
        self.ensure_kernel(module, src, kname)?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let q_ptr = q.buf.as_ptr();
        let k_ptr = k_cache.buf.as_ptr();
        let v_ptr = v_cache.buf.as_ptr();
        let out_ptr = out.buf.as_ptr();
        let pos_ptr = positions.buf.as_ptr();
        let nh = n_heads as i32;
        let nkv = n_kv_heads as i32;
        let hd = head_dim as i32;
        let mcl = max_ctx_len as i32;
        let sc = scale;
        let (block_size, shared_mem) = if use_gfx1103 {
            (32u32, 0u32)
        } else {
            let block_size = (max_ctx_len.max(head_dim) as u32)
                .next_power_of_two()
                .min(256);
            let shared_floats =
                4usize * max_ctx_len + 4usize * block_size as usize + 4usize * head_dim;
            (block_size, (shared_floats * 4) as u32)
        };
        assert!(
            shared_mem <= 64 * 1024,
            "attention_f32_batched_gqa4: shared memory {shared_mem} exceeds 64 KiB",
        );
        let grid_x = n_kv_heads * (kv_group / 4);
        let bytes =
            crate::profile::attention_f32_kv_bytes(n_heads, n_kv_heads, head_dim, max_ctx_len)
                * batch_size;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "attention",
            "attention_f32_batched_gqa4",
            bytes,
        );
        let result = self.launch_kernargs(
            kname,
            [grid_x as u32, batch_size as u32, 1],
            [block_size, 1, 1],
            shared_mem,
            &kernargs![
                ptr q_ptr, ptr k_ptr, ptr v_ptr, ptr out_ptr, ptr pos_ptr,
                i32 nh, i32 nkv, i32 hd, i32 mcl, f32 sc
            ],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Tree-mask variant of `attention_q8_0_kv_batched`. When `tree_bias` is
    /// `Some`, the kernel ignores the causal cutoff and iterates over
    /// `[0, block_start + block_cols)`, applying an additive bias from
    /// `tree_bias[b × block_cols + (t - block_start)]` for in-block keys.
    /// Caller passes `-inf` on non-ancestor slots and `0.0` on ancestors
    /// (see `hipfire_runtime::ddtree::linearize_tree`).
    ///
    /// When `tree_bias` is `None`, `block_start` / `block_cols` are ignored
    /// and behavior is byte-identical to the legacy causal path.
    ///
    /// Shared memory: the tree-mode `seq_len` is always `block_start +
    /// block_cols`. Caller must pass `max_ctx_len` ≥ that value so the
    /// scores[] LDS slice is sized correctly.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_q8_0_kv_batched_masked(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
        tree_bias: Option<&GpuTensor>,
        block_start: usize,
        block_cols: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // gfx1103 (Phoenix): no-LDS batched variant (one wave32 per (head,row),
        // register online softmax) removes the scores[max_ctx_len] LDS ceiling.
        let use_gfx1103 = self.arch_caps.is_gfx1103() && head_dim % 32 == 0;
        let (module, src, kname) = if use_gfx1103 {
            (
                "attention_q8_0_kv_batched_gfx1103",
                kernels::ATTENTION_Q8_0_KV_BATCHED_GFX1103_SRC,
                "attention_q8_0_kv_batched_gfx1103",
            )
        } else {
            (
                "attention_q8_0_kv_batched",
                kernels::ATTENTION_Q8_0_KV_BATCHED_SRC,
                "attention_q8_0_kv_batched",
            )
        };
        self.ensure_kernel(module, src, kname)?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let q_ptr = q.buf.as_ptr();
        let k_ptr = k_cache.buf.as_ptr();
        let v_ptr = v_cache.buf.as_ptr();
        let out_ptr = out.buf.as_ptr();
        let pos_ptr = positions.buf.as_ptr();
        // tree_bias = null when None; the kernel branches on bias != nullptr.
        let bias_ptr: *mut std::ffi::c_void = match tree_bias {
            Some(t) => t.buf.as_ptr(),
            None => std::ptr::null_mut(),
        };
        let nh = n_heads as i32;
        let nkv = n_kv_heads as i32;
        let hd = head_dim as i32;
        let ms = max_seq as i32;
        let sc = scale;
        let bs = block_start as i32;
        let bc = block_cols as i32;
        let (block_size, shared_mem) = if use_gfx1103 {
            (32u32, 0u32)
        } else {
            let block_size = (max_ctx_len.max(head_dim) as u32)
                .next_power_of_two()
                .min(256);
            // Shared memory must accommodate the LARGEST batch row's seq_len for
            // scores[], plus nthreads workspace and head_dim q_shared.
            (
                block_size,
                ((max_ctx_len + block_size as usize + head_dim) * 4) as u32,
            )
        };
        let bytes =
            crate::profile::attention_q8_0_kv_bytes(n_heads, n_kv_heads, head_dim, max_ctx_len)
                * batch_size;
        let timer =
            crate::profile::begin_timer(&self.hip, "attention", "attention_q8_0_kv_batched", bytes);
        let result = self.launch_kernargs(
            kname,
            [n_heads as u32, batch_size as u32, 1],
            [block_size, 1, 1],
            shared_mem,
            &kernargs![
                ptr q_ptr, ptr k_ptr, ptr v_ptr, ptr out_ptr, ptr pos_ptr, ptr bias_ptr,
                i32 nh, i32 nkv, i32 hd, i32 ms, f32 sc, i32 bs, i32 bc
            ],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Refuse a `head_dim` the fixed-stride batched tile kernels cannot express.
    ///
    /// `attention_flash_{asym3,fwht3,q8_0,f16k_q8v}_tile_batched` assign
    /// `d0 = tid * 8` — 32 lanes x 8 dims — so they only cover `head_dim == 256`.
    /// Their asym2/asym4/fwht2/fwht4 siblings were given a
    /// `n_halves = head_dim / 128` loop and are general; the kvarn tile derives
    /// `dpt = head_dim / 32` at runtime. These four were left behind, and
    /// `attention_flash_asym_reduce_batched` was fixed to derive `dpt` with a
    /// comment claiming the tile side already did the same — it does not.
    ///
    /// Nothing checked it. At `head_dim == 128` each lane above 15 reads Q past
    /// its head and writes `p[2 + d0 + i]` past the `2 + head_dim` partials
    /// stride, into the next tile's slot: silently wrong output, no error. At
    /// `head_dim > 256` the upper dims are never written at all — the same class
    /// of defect `5e34d05c5` fixed in the non-batched Q8 tile and did not carry
    /// across.
    ///
    /// Refusing is deliberately not a clamp: there is no head_dim other than 256
    /// these kernels compute correctly, so every refused call was already
    /// returning garbage. Teaching them the runtime `dpt` is the real fix and
    /// needs a GPU to validate — see
    /// `docs/bugs/2026-08-30-batched-flash-tile-head-dim-256.md`.
    fn require_head_dim_256(kernel: &str, head_dim: usize) -> HipResult<()> {
        debug_assert!(
            HEAD_DIM_256_ONLY_TILES.iter().any(|(n, _)| *n == kernel),
            "{kernel} is guarded as 256-only but is not in HEAD_DIM_256_ONLY_TILES"
        );
        if head_dim == 256 {
            return Ok(());
        }
        Err(hip_bridge::HipError::new(
            0,
            &format!(
                "{kernel} only supports head_dim=256 (its tile assigns 32 lanes x 8 \
                 dims); got head_dim={head_dim}, which would read past the head and \
                 write past the partials stride"
            ),
        ))
    }

    /// Whether a KVarN prefill of `rows` rows takes the query-tiled WMMA kernel.
    pub(crate) fn kvarn_prefill_wmma_ok(&self, head_dim: usize, rows: usize, bits: usize) -> bool {
        head_dim == 256
            && rows >= KVARN_PREFILL_WMMA_MIN_ROWS
            && matches!(bits, 2 | 4 | 8)
            && self.arch_caps.has_wmma_w32()
            && kvarn_prefill_wmma_enabled()
    }

    /// WGPs on this device (RDNA's HIP multiprocessor count); 20 if the query fails.
    fn wgp_count(&self) -> usize {
        static WGPS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *WGPS.get_or_init(|| {
            self.hip
                .get_device_attribute(
                    crate::profiler::HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    0,
                )
                .ok()
                .filter(|&v| v > 0)
                .map_or(20, |v| v as usize)
        })
    }

    /// attention_decode_kvarn_wmma at K width `bits` (KV_BITS is compiled in: 4 is
    /// the source as written, 2 and 8 are renamed variants): the single-session
    /// entry, or the routed one.
    fn decode_kvarn_wmma_kernel(&mut self, bits: usize, routed: bool) -> HipResult<String> {
        let base = if routed {
            "attention_decode_kvarn_wmma_routed"
        } else {
            "attention_decode_kvarn_wmma"
        };
        if bits == 4 {
            let module = "attention_decode_kvarn_wmma";
            self.ensure_kernel(module, kernels::ATTENTION_DECODE_KVARN_WMMA_SRC, base)?;
            return Ok(base.to_string());
        }
        assert!(
            matches!(bits, 2 | 8),
            "attention_decode_kvarn_wmma: KVarN bits {bits}"
        );
        let func = format!("{base}_b{bits}");
        if !self.functions.contains_key(&func) {
            let src = format!(
                "#define KV_BITS {bits}\n{}",
                kernels::ATTENTION_DECODE_KVARN_WMMA_SRC
                    .replace(
                        "void attention_decode_kvarn_wmma(",
                        &format!("void attention_decode_kvarn_wmma_b{bits}("),
                    )
                    .replace(
                        "void attention_decode_kvarn_wmma_routed(",
                        &format!("void attention_decode_kvarn_wmma_routed_b{bits}("),
                    )
            );
            self.ensure_kernel(&format!("attention_decode_kvarn_wmma_b{bits}"), &src, &func)?;
        }
        Ok(func)
    }

    /// The decode WMMA kernel's LDS bytes and how many of its workgroups are
    /// resident at once. Splits are sized to one round of these: a second,
    /// part-filled round cost more than the splits saved (on gfx1151, 20 WGPs x 3,
    /// 72 workgroups ran 30% slower than 60). RDNA's multiprocessor count is its
    /// WGP count, 128 KB of LDS each. HIPFIRE_KVARN_DECODE_WGS overrides the count.
    fn decode_kvarn_wmma_lds_slots(&self) -> (usize, usize) {
        const HD: usize = 256;
        // Q_lds 16x264 + K_lds 16x264 + V_T 256x24 (+4 per 16-row group) + P
        // 4x16x24 halfs, the waves' partial S tiles (4x32x8 f32), the max position.
        let lds =
            (16 * (HD + 8) * 2 + HD * 24 + (HD / 16) * 4 + 4 * 16 * 24) * 2 + 4 * 32 * 8 * 4 + 16;
        let slots = std::env::var("HIPFIRE_KVARN_DECODE_WGS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| self.wgp_count() * (128 * 1024 / lds));
        (lds, slots)
    }

    /// Multi-session decode on the GQA WMMA kernel: each of `batch_size` rows from
    /// `row_offset` attends its own session's caches (the pointer tables of
    /// attention_kvarn_routed_batched), one workgroup per (KV head, context split,
    /// row) over all G query heads, then attention_flash_asym_reduce_batched.
    #[allow(clippy::too_many_arguments)]
    fn attention_decode_kvarn_wmma_routed(
        &mut self,
        window_f16: bool,
        q: &GpuTensor,
        rec_ptrs: &GpuTensor,
        win_ptrs: &GpuTensor,
        v_ptrs: &GpuTensor,
        out: &GpuTensor,
        row_session_indices: &GpuTensor,
        positions: &GpuTensor,
        ptr_layer_stride: usize,
        layer_index: usize,
        n_heads: usize,
        n_kv_heads: usize,
        max_seq: usize,
        batch_size: usize,
        bits: usize,
        row_offset: usize,
    ) -> HipResult<()> {
        const HD: usize = 256;
        const GROUP: usize = 128;
        if batch_size == 0 {
            return Ok(());
        }
        let kernel = self.decode_kvarn_wmma_kernel(bits, true)?;
        let reduce = "attention_flash_asym_reduce_batched";
        self.ensure_kernel(
            reduce,
            kernels::ATTENTION_FLASH_ASYM_REDUCE_BATCHED_SRC,
            reduce,
        )?;
        let (lds, slots) = self.decode_kvarn_wmma_lds_slots();
        // Rows' contexts are only known on the device: split the capacity's block
        // count, and each workgroup divides its own row's context into that many.
        let n_splits = (slots / (n_kv_heads * batch_size)).clamp(1, max_seq.div_ceil(16).max(1));
        let rec_bytes = HD * GROUP / (8 / bits) + HD * 2 * 2 + GROUP * 2;
        let partials =
            self.alloc_tensor(&[batch_size * n_heads * n_splits * (2 + HD)], DType::F32)?;
        let p_ptr = partials.buf.as_ptr();
        let (q_ptr, rp, wp, vp, rsi, pos) = (
            q.buf.as_ptr(),
            rec_ptrs.buf.as_ptr(),
            win_ptrs.buf.as_ptr(),
            v_ptrs.buf.as_ptr(),
            row_session_indices.buf.as_ptr(),
            positions.buf.as_ptr(),
        );
        let (pls, li, nh, nkv, rb, wf, ro) = (
            ptr_layer_stride as i32,
            layer_index as i32,
            n_heads as i32,
            n_kv_heads as i32,
            rec_bytes as i32,
            i32::from(window_f16),
            row_offset as i32,
        );
        let scale = 1.0f32 / (HD as f32).sqrt();
        let launched = self.launch_kernargs(
            &kernel,
            [n_kv_heads as u32, n_splits as u32, batch_size as u32],
            [128, 1, 1],
            lds as u32,
            &kernargs![
                ptr q_ptr, ptr rp, ptr wp, ptr vp, ptr p_ptr, ptr rsi, ptr pos,
                i32 pls, i32 li, i32 nh, i32 nkv, f32 scale, i32 rb, i32 wf, i32 ro
            ],
        );
        // Every row has exactly n_splits partials: the reduce's fixed-length mode
        // (block_start 0, block_cols n_splits, tile_size 1) merges them all.
        let reduced = launched.and_then(|()| {
            let o_ptr = unsafe {
                (out.buf.as_ptr() as *mut u8).add(row_offset * n_heads * HD * 4) as *mut c_void
            };
            let (hd, mt, one, zero) = (HD as i32, n_splits as i32, 1i32, 0i32);
            self.launch_kernargs(
                reduce,
                [n_heads as u32, batch_size as u32, 1],
                [32, 1, 1],
                0,
                &kernargs![
                    ptr p_ptr, ptr o_ptr, ptr pos,
                    i32 nh, i32 hd, i32 one, i32 mt, i32 ro, i32 zero, i32 mt
                ],
            )
        });
        let _ = self.free_tensor(partials);
        reduced
    }

    /// Whether KVarN decode / verify attention takes the GQA WMMA kernel.
    pub(crate) fn kvarn_decode_wmma_ok(&self, head_dim: usize, bits: usize) -> bool {
        head_dim == 256
            && matches!(bits, 2 | 4 | 8)
            && self.arch_caps.has_wmma_w32()
            && !matches!(
                std::env::var("HIPFIRE_KVARN_DECODE_WMMA").as_deref(),
                Ok("0" | "off" | "false")
            )
    }

    /// KVarN decode / verify attention on WMMA: `batch_size` rows of ONE session
    /// (their own positions, or a tree bias over the block
    /// `[block_start, block_start + block_cols)`), split over the context so the
    /// GPU fills at batch 1, then attention_flash_asym_reduce_batched merges the
    /// splits. See attention_decode_kvarn_wmma.hip.
    #[allow(clippy::too_many_arguments)]
    fn attention_decode_kvarn_wmma(
        &mut self,
        q: &GpuTensor,
        records: &GpuTensor,
        window: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        max_ctx_len: usize,
        batch_size: usize,
        partials: &GpuTensor,
        tree_bias: Option<&GpuTensor>,
        block_start: usize,
        block_cols: usize,
        n_full_blocks: usize,
        rec_bytes: usize,
        bits: usize,
    ) -> HipResult<()> {
        const HD: usize = 256;
        let kernel = self.decode_kvarn_wmma_kernel(bits, false)?;
        let reduce = "attention_flash_asym_reduce_batched";
        self.ensure_kernel(
            reduce,
            kernels::ATTENTION_FLASH_ASYM_REDUCE_BATCHED_SRC,
            reduce,
        )?;

        let g = n_heads / n_kv_heads;
        let q_dim = n_heads * HD;
        let stride = 2 + HD;
        // Splits are whole 16-token sub-tiles of a workgroup's context; `cap` is
        // how many (row, split) partials per head the caller's buffer holds.
        let ctx_subs = max_ctx_len.div_ceil(16).max(1);
        let cap = (partials.numel() / (n_heads * stride)).max(1);
        let (lds, slots) = self.decode_kvarn_wmma_lds_slots();
        let scale = 1.0f32 / (HD as f32).sqrt();
        let win_f16 = i32::from(window.dtype == crate::DType::F16);
        let mut offset = 0usize;
        while offset < batch_size {
            let left = batch_size - offset;
            let want = slots / (n_kv_heads * (g * left).div_ceil(16));
            let n_splits = want.clamp(1, ctx_subs).min(cap);
            let rows = left.min(cap / n_splits);
            let mgroups = (g * rows).div_ceil(16);

            let q_ptr =
                unsafe { (q.buf.as_ptr() as *mut u8).add(offset * q_dim * 4) as *mut c_void };
            let pos_ptr =
                unsafe { (positions.buf.as_ptr() as *mut u8).add(offset * 4) as *mut c_void };
            let bias_ptr: *mut c_void = match tree_bias {
                Some(t) => unsafe {
                    (t.buf.as_ptr() as *mut u8).add(offset * block_cols * 4) as *mut c_void
                },
                None => std::ptr::null_mut(),
            };
            let (rec_ptr, win_ptr, v_ptr, p_ptr) = (
                records.buf.as_ptr(),
                window.buf.as_ptr(),
                v_cache.buf.as_ptr(),
                partials.buf.as_ptr(),
            );
            let (r_i, nh, nkv, nfb, rb) = (
                rows as i32,
                n_heads as i32,
                n_kv_heads as i32,
                n_full_blocks as i32,
                rec_bytes as i32,
            );
            let (bs, bc) = (block_start as i32, block_cols as i32);
            self.launch_kernargs(
                &kernel,
                [n_kv_heads as u32, n_splits as u32, mgroups as u32],
                [128, 1, 1],
                lds as u32,
                &kernargs![
                    ptr q_ptr, ptr rec_ptr, ptr win_ptr, ptr v_ptr, ptr p_ptr, ptr pos_ptr,
                    ptr bias_ptr, i32 r_i, i32 nh, i32 nkv, f32 scale, i32 nfb, i32 rb,
                    i32 win_f16, i32 bs, i32 bc
                ],
            )?;
            let o_ptr =
                unsafe { (out.buf.as_ptr() as *mut u8).add(offset * q_dim * 4) as *mut c_void };
            let pos_all = positions.buf.as_ptr();
            // Every row has exactly n_splits partials: the reduce's fixed-length
            // mode (block_start 0, block_cols n_splits, tile_size 1) merges them
            // all, whatever the row's position.
            let (hd, mt, bo, one, zero) = (HD as i32, n_splits as i32, offset as i32, 1i32, 0i32);
            self.launch_kernargs(
                reduce,
                [n_heads as u32, rows as u32, 1],
                [32, 1, 1],
                0,
                &kernargs![
                    ptr p_ptr, ptr o_ptr, ptr pos_all,
                    i32 nh, i32 hd, i32 one, i32 mt, i32 bo, i32 zero, i32 mt
                ],
            )?;
            offset += rows;
        }
        Ok(())
    }

    /// Batched flash attention for Q8_0 KV cache.
    ///
    /// This is the no-LDS-cap replacement for the old per-position
    /// `attention_flash_q8_0` loop in long-context prefill. The Q8 tile kernel
    /// shares the asym-family batched launcher ABI; the cos/sin slots are
    /// ignored by the kernel, so `q` is passed as a harmless non-null tensor.
    ///
    /// TODO: route `HIPFIRE_Q8_TOKPAR` / `HIPFIRE_Q8_DP4A*` benchmark variants
    /// through their specialized kernels. This wrapper intentionally restores
    /// the production tile-batched path first so examples and no-GPU CI compile.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_q8_0_batched_masked(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
        partials: &GpuTensor,
        tree_bias: Option<&GpuTensor>,
        block_start: usize,
        block_cols: usize,
    ) -> HipResult<()> {
        Self::require_head_dim_256("attention_flash_q8_0_tile_batched", head_dim)?;
        self.bind_thread()?;
        self.launch_asym_flash_batched(
            "attention_flash_q8_0_tile_batched",
            kernels::ATTENTION_FLASH_Q8_0_TILE_BATCHED_SRC,
            "attention_flash_q8_0_tile_batched",
            q,
            k_cache,
            v_cache,
            out,
            positions,
            q,
            q,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            max_ctx_len,
            batch_size,
            partials,
            tree_bias,
            block_start,
            block_cols,
        )
    }
    /// Flash attention with an f16 K cache + Q8_0 V cache (KVarN v1 read path).
    /// Same tile+reduce machinery as `attention_flash_q8_0_batched_masked`, but
    /// `k_cache` is a token-major `[max_seq × kv_dim]` f16 shadow (materialized
    /// by `kvarn_build_kcache`) read directly instead of dequantizing Q8 blocks.
    /// V stays Q8_0. cos/sin are unused (K unrotated) — `q` is passed for them
    /// to satisfy the shared dispatcher ABI.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_f16k_q8v_batched_masked(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
        partials: &GpuTensor,
        tree_bias: Option<&GpuTensor>,
        block_start: usize,
        block_cols: usize,
    ) -> HipResult<()> {
        Self::require_head_dim_256("attention_flash_f16k_q8v_tile_batched", head_dim)?;
        self.bind_thread()?;
        self.launch_asym_flash_batched(
            "attention_flash_f16k_q8v_tile_batched",
            kernels::ATTENTION_FLASH_F16K_Q8V_TILE_BATCHED_SRC,
            "attention_flash_f16k_q8v_tile_batched",
            q,
            k_cache,
            v_cache,
            out,
            positions,
            q,
            q,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            max_ctx_len,
            batch_size,
            partials,
            tree_bias,
            block_start,
            block_cols,
        )
    }
    /// Fused KVarN flash (Phase D2): like `attention_flash_f16k_q8v_batched_masked`
    /// but Phase A dequants the 4-bit K records IN PLACE (`records` =
    /// `k_gpu[layer]`) for the `n_full_blocks` full tiles + reads the f32
    /// `window` for the trailing partial tile — no f16 shadow K, no build pass.
    /// V stays Q8_0 (`v_cache`). Tile+reduce path; shares the asym reduce kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_kvarn_batched_masked(
        &mut self,
        q: &GpuTensor,
        records: &GpuTensor,
        window: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
        partials: &GpuTensor,
        tree_bias: Option<&GpuTensor>,
        block_start: usize,
        block_cols: usize,
        n_full_blocks: usize,
        rec_bytes: usize,
        bits: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // Prefill-sized batches (one session's rows, no tree bias) take the
        // query-tiled WMMA kernel: this tile+reduce path runs the decode kernel
        // once per ROW, re-dequantizing every K/V tile per row (42% of a cold
        // 8.3K-token 27B prefill). `HIPFIRE_KVARN_PREFILL_WMMA=0` keeps this path.
        if tree_bias.is_none() && self.kvarn_prefill_wmma_ok(head_dim, batch_size, bits) {
            return self.attention_prefill_kvarn_wmma(
                q,
                records,
                window,
                v_cache,
                out,
                positions,
                n_heads,
                n_kv_heads,
                batch_size,
                n_full_blocks,
                rec_bytes,
                bits,
                None,
            );
        }
        // Decode / verify widths: the KV head's whole query group and every row on
        // one WMMA workgroup per context split -- each K/V sub-tile dequantized
        // once, not once per query head and row. HIPFIRE_KVARN_DECODE_WMMA=0
        // keeps the per-head tile path below.
        if self.kvarn_decode_wmma_ok(head_dim, bits) && n_heads % n_kv_heads.max(1) == 0 {
            return self.attention_decode_kvarn_wmma(
                q,
                records,
                window,
                v_cache,
                out,
                positions,
                n_heads,
                n_kv_heads,
                max_ctx_len,
                batch_size,
                partials,
                tree_bias,
                block_start,
                block_cols,
                n_full_blocks,
                rec_bytes,
                bits,
            );
        }
        const TILE_SIZE: usize = 128; // == KVARN_GROUP
        let max_tiles = max_ctx_len.div_ceil(TILE_SIZE);
        let stride = 2 + head_dim;
        let per_pos_bytes = n_heads * max_tiles * stride * 4;
        let partials_capacity = partials.numel() * 4;
        let sub_batch = if per_pos_bytes > 0 {
            (partials_capacity / per_pos_bytes).max(1).min(batch_size)
        } else {
            batch_size
        };
        // head_dim > 256 (gemma4 global layers = 512) selects the `_hd512` entry
        // points, whose per-thread register arrays / dim split are sized for
        // dpt=16; head_dim <= 256 keeps the byte-identical dpt=8 kernels.
        let (tile_kernel, reduce_kernel) = if head_dim > 256 {
            (
                "attention_flash_kvarn_tile_batched_hd512",
                "attention_flash_asym_reduce_hd512",
            )
        } else {
            (
                "attention_flash_kvarn_tile_batched",
                "attention_flash_asym_reduce_batched",
            )
        };
        self.ensure_kernel(
            tile_kernel,
            kernels::ATTENTION_FLASH_KVARN_TILE_BATCHED_SRC,
            tile_kernel,
        )?;
        self.ensure_kernel(
            reduce_kernel,
            kernels::ATTENTION_FLASH_ASYM_REDUCE_BATCHED_SRC,
            reduce_kernel,
        )?;
        let q_dim = n_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut offset = 0usize;
        while offset < batch_size {
            let chunk = (batch_size - offset).min(sub_batch);
            {
                let q_ptr =
                    unsafe { (q.buf.as_ptr() as *mut u8).add(offset * q_dim * 4) as *mut c_void };
                let rec_ptr = records.buf.as_ptr();
                let win_ptr = window.buf.as_ptr();
                // Must match the window's ALLOCATED dtype (KvCache::kvarn_window_dtype).
                // The kernel branches on this; passing the wrong value reinterprets
                // the window and produces silent garbage.
                let win_f16 = i32::from(window.dtype == crate::DType::F16);
                let v_ptr = v_cache.buf.as_ptr();
                let p_ptr = partials.buf.as_ptr();
                let pos_ptr = positions.buf.as_ptr();
                let bias_ptr: *mut std::ffi::c_void = match tree_bias {
                    Some(t) => t.buf.as_ptr(),
                    None => std::ptr::null_mut(),
                };
                let nh = n_heads as i32;
                let nkv = n_kv_heads as i32;
                let hd = head_dim as i32;
                let ms = max_seq as i32;
                let sc = scale;
                let ts = TILE_SIZE as i32;
                let mt = max_tiles as i32;
                let bo = offset as i32;
                let bs = block_start as i32;
                let bc = block_cols as i32;
                let nfb = n_full_blocks as i32;
                let rb = rec_bytes as i32;
                let bt = bits as i32;
                // KVARN_NW waves per workgroup (mirrors the kernel's default).
                // One wave per tile left the kernel at 6% of DRAM peak — it was
                // parallelism-starved, not compute- or bandwidth-bound.
                // LDS: [TILE_SIZE scores][NW wave slots][NW * head_dim V accums]
                const KVARN_NW: usize = 4;
                let lds = (TILE_SIZE + KVARN_NW + KVARN_NW * head_dim) * 4;
                self.launch_kernargs(
                    tile_kernel,
                    [n_heads as u32, max_tiles as u32, chunk as u32],
                    [(32 * KVARN_NW) as u32, 1, 1],
                    lds as u32,
                    &kernargs![
                        ptr q_ptr, ptr rec_ptr, ptr win_ptr, ptr v_ptr, ptr p_ptr,
                        ptr pos_ptr, ptr bias_ptr,
                        i32 nh, i32 nkv, i32 hd, i32 ms, f32 sc,
                        i32 ts, i32 mt, i32 bo, i32 bs, i32 bc, i32 nfb, i32 rb, i32 bt,
                        i32 win_f16
                    ],
                )?;
            }
            {
                let p_ptr = partials.buf.as_ptr();
                let o_ptr =
                    unsafe { (out.buf.as_ptr() as *mut u8).add(offset * q_dim * 4) as *mut c_void };
                let pos_ptr = positions.buf.as_ptr();
                let nh = n_heads as i32;
                let hd = head_dim as i32;
                let ts = TILE_SIZE as i32;
                let mt = max_tiles as i32;
                let bo = offset as i32;
                let bs = block_start as i32;
                let bc = block_cols as i32;
                self.launch_kernargs(
                    reduce_kernel,
                    [n_heads as u32, chunk as u32, 1],
                    [32, 1, 1],
                    0,
                    &kernargs![
                        ptr p_ptr, ptr o_ptr, ptr pos_ptr,
                        i32 nh, i32 hd, i32 ts, i32 mt, i32 bo, i32 bs, i32 bc
                    ],
                )?;
            }
            offset += chunk;
        }
        Ok(())
    }
    /// Causal prefill attention over KVarN storage on WMMA (head_dim 256, gfx11):
    /// `batch_size` query rows of ONE session at `positions`, K from the
    /// `n_full_blocks` records + the f32/f16 `window`, V Q8_0. Writes `out`
    /// directly (no partials). See `kernels/src/attention_prefill_kvarn_wmma.hip`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_kvarn_wmma(
        &mut self,
        q: &GpuTensor,
        records: &GpuTensor,
        window: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        batch_size: usize,
        n_full_blocks: usize,
        rec_bytes: usize,
        bits: usize,
        whole_chunk: Option<(&GpuTensor, usize)>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(n_heads % n_kv_heads == 0);
        // KV_BITS is compiled in (it sizes the kernel's prefetch registers): 4 is
        // the kernel as written, 2 and 8 are renamed variants.
        let kernel: &str = match bits {
            4 => "attention_prefill_kvarn_wmma",
            2 => "attention_prefill_kvarn_wmma_b2",
            8 => "attention_prefill_kvarn_wmma_b8",
            other => panic!("attention_prefill_kvarn_wmma: KVarN bits {other} unsupported"),
        };
        if bits == 4 {
            self.ensure_kernel(kernel, kernels::ATTENTION_PREFILL_KVARN_WMMA_SRC, kernel)?;
        } else if !self.functions.contains_key(kernel) {
            let src = format!(
                "#define KV_BITS {bits}\n{}",
                kernels::ATTENTION_PREFILL_KVARN_WMMA_SRC.replace(
                    "void attention_prefill_kvarn_wmma(",
                    &format!("void {kernel}(")
                )
            );
            self.ensure_kernel(kernel, &src, kernel)?;
        }
        const HD: usize = 256;
        // Q_lds 64x264 + K_lds 16x264 + V_T 256x24 + P 4x16x24 halfs, + maxpos.
        let lds = (64 * 264 + 16 * 264 + 256 * 24 + 4 * 16 * 24) * 2 + 16;
        let win_f16 = i32::from(window.dtype == crate::DType::F16);
        let scale = 1.0f32 / (HD as f32).sqrt();
        let (qp, rp, wp, vp, op, pp) = (
            q.buf.as_ptr(),
            records.buf.as_ptr(),
            window.buf.as_ptr(),
            v_cache.buf.as_ptr(),
            out.buf.as_ptr(),
            positions.buf.as_ptr(),
        );
        let (b, nh, nkv) = (batch_size as i32, n_heads as i32, n_kv_heads as i32);
        let (nfb, rb, bt) = (n_full_blocks as i32, rec_bytes as i32, bits as i32);
        // Whole-chunk mode: workgroups own 64-position-aligned row groups (so
        // each sits in one 128-token block); see the kernel's chunk_k note.
        let (ckp, sp, groups) = match whole_chunk {
            Some((ck, start)) => (
                ck.buf.as_ptr(),
                start as i32,
                (start + batch_size).div_ceil(64) - start / 64,
            ),
            None => (std::ptr::null_mut(), 0, batch_size.div_ceil(64)),
        };
        self.launch_kernargs(
            kernel,
            [n_heads as u32, groups as u32, 1],
            [128, 1, 1],
            lds as u32,
            &kernargs![
                ptr qp, ptr rp, ptr wp, ptr vp, ptr op, ptr pp,
                i32 b, i32 nh, i32 nkv, f32 scale, i32 nfb, i32 rb, i32 bt, i32 win_f16,
                ptr ckp, i32 sp
            ],
        )
    }
    /// Flash attention with Q8_0 KV cache — tile + reduce two-kernel path.
    /// Tiles seq_len into chunks of `tile_size`, launches [n_heads, n_tiles]
    /// blocks for the tile kernel, then [n_heads] blocks for the reduce.
    /// Requires a pre-allocated `partials` buffer of size
    /// n_heads * max_tiles * (2 + head_dim) floats.
    pub fn attention_flash_q8_0(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        partials: &GpuTensor,
    ) -> HipResult<()> {
        self.bind_thread()?;
        const TILE_SIZE: usize = 128;
        // Graph-safe: use max_tiles so the grid is position-independent.
        // The tile kernel exits early for tiles beyond actual seq_len.
        let max_tiles = (max_seq + TILE_SIZE - 1) / TILE_SIZE;
        // For profiling / non-graph code paths, the actual tile count:
        let actual_tiles = (seq_len_hint + TILE_SIZE - 1) / TILE_SIZE;
        let launch_tiles = if self.capture_mode {
            max_tiles
        } else {
            actual_tiles
        };

        // ── Tile kernel ──
        self.ensure_kernel(
            "attention_flash_q8_0_tile",
            kernels::ATTENTION_FLASH_Q8_0_TILE_SRC,
            "attention_flash_q8_0_tile",
        )?;
        {
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let q_ptr = q.buf.as_ptr();
            let k_ptr = k_cache.buf.as_ptr();
            let v_ptr = v_cache.buf.as_ptr();
            let p_ptr = partials.buf.as_ptr();
            let pos_ptr = pos_buf.as_ptr();
            let nh = n_heads as i32;
            let nkv = n_kv_heads as i32;
            let hd = head_dim as i32;
            let ms = max_seq as i32;
            let sc = scale;
            let ts = TILE_SIZE as i32;
            let grid = [n_heads as u32, launch_tiles as u32, 1];
            let shared = ((TILE_SIZE + head_dim) * 4) as u32;
            self.launch_kernargs(
                "attention_flash_q8_0_tile",
                grid,
                [32, 1, 1],
                shared,
                &kernargs![
                    ptr q_ptr, ptr k_ptr, ptr v_ptr, ptr p_ptr, ptr pos_ptr,
                    i32 nh, i32 nkv, i32 hd, i32 ms, f32 sc, i32 ts
                ],
            )?;
        }

        // ── Reduce kernel (reads seq_len from pos_buf, computes n_tiles) ──
        self.ensure_kernel(
            "attention_flash_q8_0_reduce",
            kernels::ATTENTION_FLASH_Q8_0_REDUCE_SRC,
            "attention_flash_q8_0_reduce",
        )?;
        {
            let p_ptr = partials.buf.as_ptr();
            let o_ptr = out.buf.as_ptr();
            let nh = n_heads as i32;
            let hd = head_dim as i32;
            let pos_ptr = pos_buf.as_ptr();
            let ts = TILE_SIZE as i32;
            let mt = max_tiles as i32;
            self.launch_kernargs(
                "attention_flash_q8_0_reduce",
                [n_heads as u32, 1, 1],
                [32, 1, 1],
                0,
                &kernargs![ptr p_ptr, ptr o_ptr, i32 nh, i32 hd, ptr pos_ptr, i32 ts, i32 mt],
            )?;
        }
        Ok(())
    }
    /// Batched flash attention for asym4 (K 4-bit rotated + V Q8_0).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_asym4_batched(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        cos_theta: &GpuTensor,
        sin_theta: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
        partials: &GpuTensor,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.attention_flash_asym4_batched_masked(
            q,
            k_cache,
            v_cache,
            out,
            positions,
            cos_theta,
            sin_theta,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            max_ctx_len,
            batch_size,
            partials,
            None,
            0,
            0,
        )
    }
    /// Tree-mask variant of `attention_flash_asym4_batched`. See
    /// `attention_q8_0_kv_batched_masked` and `ddtree::linearize_tree` for the
    /// bias layout. Passes `tree_bias` / `block_start` / `block_cols` into the
    /// tile + reduce kernels.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_asym4_batched_masked(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        cos_theta: &GpuTensor,
        sin_theta: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
        partials: &GpuTensor,
        tree_bias: Option<&GpuTensor>,
        block_start: usize,
        block_cols: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.launch_asym_flash_batched(
            "attention_flash_asym4_tile_batched",
            kernels::ATTENTION_FLASH_ASYM4_TILE_BATCHED_SRC,
            "attention_flash_asym4_tile_batched",
            q,
            k_cache,
            v_cache,
            out,
            positions,
            cos_theta,
            sin_theta,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            max_ctx_len,
            batch_size,
            partials,
            tree_bias,
            block_start,
            block_cols,
        )
    }
    /// Batched flash attention for fwht4 (K FWHT-rotated 4-bit + V Q8_0).
    /// `signs1` and `signs2` occupy the same slots as cos_theta/sin_theta on
    /// the asym4 path — the helper passes them opaquely to the tile kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_fwht4_batched(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        signs1: &GpuTensor,
        signs2: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
        partials: &GpuTensor,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.attention_flash_fwht4_batched_masked(
            q,
            k_cache,
            v_cache,
            out,
            positions,
            signs1,
            signs2,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            max_ctx_len,
            batch_size,
            partials,
            None,
            0,
            0,
            0,
        )
    }
    /// Tree-mask variant of `attention_flash_fwht4_batched`. Mirrors the asym4
    /// path one-for-one; the FA tile kernel is the only difference.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_fwht4_batched_masked(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        signs1: &GpuTensor,
        signs2: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
        partials: &GpuTensor,
        tree_bias: Option<&GpuTensor>,
        block_start: usize,
        block_cols: usize,
        _v_mode_bits: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.launch_asym_flash_batched(
            "attention_flash_fwht4_tile_batched",
            kernels::ATTENTION_FLASH_FWHT4_TILE_BATCHED_SRC,
            "attention_flash_fwht4_tile_batched",
            q,
            k_cache,
            v_cache,
            out,
            positions,
            signs1,
            signs2,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            max_ctx_len,
            batch_size,
            partials,
            tree_bias,
            block_start,
            block_cols,
        )
    }
    /// Batched flash attention for asym2 (K 2-bit rotated + V Q8_0).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_asym2_batched(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        cos_theta: &GpuTensor,
        sin_theta: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
        partials: &GpuTensor,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.launch_asym_flash_batched(
            "attention_flash_asym2_tile_batched",
            kernels::ATTENTION_FLASH_ASYM2_TILE_BATCHED_SRC,
            "attention_flash_asym2_tile_batched",
            q,
            k_cache,
            v_cache,
            out,
            positions,
            cos_theta,
            sin_theta,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            max_ctx_len,
            batch_size,
            partials,
            None,
            0,
            0,
        )
    }
    /// Batched flash attention for fwht2 (K FWHT-rotated 2-bit + V Q8_0).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_fwht2_batched(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        signs1: &GpuTensor,
        signs2: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
        partials: &GpuTensor,
        _v_mode_bits: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.launch_asym_flash_batched(
            "attention_flash_fwht2_tile_batched",
            kernels::ATTENTION_FLASH_FWHT2_TILE_BATCHED_SRC,
            "attention_flash_fwht2_tile_batched",
            q,
            k_cache,
            v_cache,
            out,
            positions,
            signs1,
            signs2,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            max_ctx_len,
            batch_size,
            partials,
            None,
            0,
            0,
        )
    }
    /// Batched flash attention for asym3 KV.
    /// Grid: [n_heads, max_tiles, sub_batch] tile + [n_heads, sub_batch] reduce,
    /// chunked by partials buffer capacity.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_asym3_batched(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        cos_theta: &GpuTensor,
        sin_theta: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
        partials: &GpuTensor,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.attention_flash_asym3_batched_masked(
            q,
            k_cache,
            v_cache,
            out,
            positions,
            cos_theta,
            sin_theta,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            max_ctx_len,
            batch_size,
            partials,
            None,
            0,
            0,
        )
    }
    /// Tree-mask variant of `attention_flash_asym3_batched`. asym3 is the
    /// default live KV path on 9B MQ4 — this is the primary target for
    /// DDTree batched verify on the hybrid arch.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_asym3_batched_masked(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        cos_theta: &GpuTensor,
        sin_theta: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
        partials: &GpuTensor,
        tree_bias: Option<&GpuTensor>,
        block_start: usize,
        block_cols: usize,
    ) -> HipResult<()> {
        Self::require_head_dim_256("attention_flash_asym3_tile_batched", head_dim)?;
        self.bind_thread()?;
        self.launch_asym_flash_batched(
            "attention_flash_asym3_tile_batched",
            kernels::ATTENTION_FLASH_ASYM3_TILE_BATCHED_SRC,
            "attention_flash_asym3_tile_batched",
            q,
            k_cache,
            v_cache,
            out,
            positions,
            cos_theta,
            sin_theta,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            max_ctx_len,
            batch_size,
            partials,
            tree_bias,
            block_start,
            block_cols,
        )
    }
    /// Batched flash attention for fwht3 (K FWHT-rotated 3-bit + V Q8_0).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_fwht3_batched(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        signs1: &GpuTensor,
        signs2: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
        partials: &GpuTensor,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.attention_flash_fwht3_batched_masked(
            q,
            k_cache,
            v_cache,
            out,
            positions,
            signs1,
            signs2,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            max_ctx_len,
            batch_size,
            partials,
            None,
            0,
            0,
            0,
        )
    }
    /// Tree-mask variant of `attention_flash_fwht3_batched`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_fwht3_batched_masked(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        positions: &GpuTensor,
        signs1: &GpuTensor,
        signs2: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_ctx_len: usize,
        batch_size: usize,
        partials: &GpuTensor,
        tree_bias: Option<&GpuTensor>,
        block_start: usize,
        block_cols: usize,
        _v_mode_bits: i32,
    ) -> HipResult<()> {
        Self::require_head_dim_256("attention_flash_fwht3_tile_batched", head_dim)?;
        self.bind_thread()?;
        self.launch_asym_flash_batched(
            "attention_flash_fwht3_tile_batched",
            kernels::ATTENTION_FLASH_FWHT3_TILE_BATCHED_SRC,
            "attention_flash_fwht3_tile_batched",
            q,
            k_cache,
            v_cache,
            out,
            positions,
            signs1,
            signs2,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            max_ctx_len,
            batch_size,
            partials,
            tree_bias,
            block_start,
            block_cols,
        )
    }
    /// Flash attention for asym3 KV (K at 3-bit rotated, V at Q8_0).
    /// Reuses Q8_0 flash reduce (output in normal space — V was un-rotated).
    /// Flash attention for fwht3 KV (K FWHT-rotated 3-bit, V at Q8_0).
    pub fn attention_flash_fwht3(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        signs1: &GpuTensor,
        signs2: &GpuTensor,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        partials: &GpuTensor,
        _v_mode_bits: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        const TILE_SIZE: usize = 128;
        let max_tiles = (max_seq + TILE_SIZE - 1) / TILE_SIZE;
        let actual_tiles = (seq_len_hint + TILE_SIZE - 1) / TILE_SIZE;
        let launch_tiles = if self.capture_mode {
            max_tiles
        } else {
            actual_tiles
        };

        self.ensure_givens4_kernel(
            "attention_flash_fwht3_tile",
            kernels::ATTENTION_FLASH_FWHT3_TILE_SRC,
            "attention_flash_fwht3_tile",
        )?;
        {
            let func = &self.functions["attention_flash_fwht3_tile"];
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let mut q_ptr = q.buf.as_ptr();
            let mut k_ptr = k_cache.buf.as_ptr();
            let mut v_ptr = v_cache.buf.as_ptr();
            let mut p_ptr = partials.buf.as_ptr();
            let mut pos_ptr = pos_buf.as_ptr();
            let mut s1_ptr = signs1.buf.as_ptr();
            let mut s2_ptr = signs2.buf.as_ptr();
            let mut nh = n_heads as i32;
            let mut nkv = n_kv_heads as i32;
            let mut hd = head_dim as i32;
            let mut ms = max_seq as i32;
            let mut sc = scale;
            let mut ts = TILE_SIZE as i32;
            let mut mt = max_tiles as i32;
            let mut params: Vec<*mut c_void> = vec![
                &mut q_ptr as *mut _ as *mut c_void,
                &mut k_ptr as *mut _ as *mut c_void,
                &mut v_ptr as *mut _ as *mut c_void,
                &mut p_ptr as *mut _ as *mut c_void,
                &mut pos_ptr as *mut _ as *mut c_void,
                &mut s1_ptr as *mut _ as *mut c_void,
                &mut s2_ptr as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut nkv as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut ms as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut mt as *mut _ as *mut c_void,
            ];
            unsafe {
                self.hip.launch_kernel(
                    func,
                    [n_heads as u32, launch_tiles as u32, 1],
                    [32, 1, 1],
                    (TILE_SIZE * 4) as u32,
                    self.stream_ref(),
                    &mut params,
                )?;
            }
        }

        self.ensure_kernel(
            "attention_flash_q8_0_reduce",
            kernels::ATTENTION_FLASH_Q8_0_REDUCE_SRC,
            "attention_flash_q8_0_reduce",
        )?;
        {
            let func = &self.functions["attention_flash_q8_0_reduce"];
            let mut p_ptr = partials.buf.as_ptr();
            let mut o_ptr = out.buf.as_ptr();
            let mut nh = n_heads as i32;
            let mut hd = head_dim as i32;
            let mut pos_ptr = pos_buf.as_ptr();
            let mut ts = TILE_SIZE as i32;
            let mut mt = max_tiles as i32;
            let mut params: Vec<*mut c_void> = vec![
                &mut p_ptr as *mut _ as *mut c_void,
                &mut o_ptr as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut pos_ptr as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut mt as *mut _ as *mut c_void,
            ];
            unsafe {
                self.hip.launch_kernel(
                    func,
                    [n_heads as u32, 1, 1],
                    [32, 1, 1],
                    0,
                    self.stream_ref(),
                    &mut params,
                )?;
            }
        }
        Ok(())
    }
    pub fn attention_flash_asym3(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        cos_theta: &GpuTensor,
        sin_theta: &GpuTensor,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        partials: &GpuTensor,
    ) -> HipResult<()> {
        self.bind_thread()?;
        const TILE_SIZE: usize = 128;
        let max_tiles = (max_seq + TILE_SIZE - 1) / TILE_SIZE;
        let actual_tiles = (seq_len_hint + TILE_SIZE - 1) / TILE_SIZE;
        let launch_tiles = if self.capture_mode {
            max_tiles
        } else {
            actual_tiles
        };

        self.ensure_givens4_kernel(
            "attention_flash_asym3_tile",
            kernels::ATTENTION_FLASH_ASYM3_TILE_SRC,
            "attention_flash_asym3_tile",
        )?;
        {
            let func = &self.functions["attention_flash_asym3_tile"];
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let mut q_ptr = q.buf.as_ptr();
            let mut k_ptr = k_cache.buf.as_ptr();
            let mut v_ptr = v_cache.buf.as_ptr();
            let mut p_ptr = partials.buf.as_ptr();
            let mut pos_ptr = pos_buf.as_ptr();
            let mut ct_ptr = cos_theta.buf.as_ptr();
            let mut st_ptr = sin_theta.buf.as_ptr();
            let mut nh = n_heads as i32;
            let mut nkv = n_kv_heads as i32;
            let mut hd = head_dim as i32;
            let mut ms = max_seq as i32;
            let mut sc = scale;
            let mut ts = TILE_SIZE as i32;
            let mut mt = max_tiles as i32;
            let mut params: Vec<*mut c_void> = vec![
                &mut q_ptr as *mut _ as *mut c_void,
                &mut k_ptr as *mut _ as *mut c_void,
                &mut v_ptr as *mut _ as *mut c_void,
                &mut p_ptr as *mut _ as *mut c_void,
                &mut pos_ptr as *mut _ as *mut c_void,
                &mut ct_ptr as *mut _ as *mut c_void,
                &mut st_ptr as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut nkv as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut ms as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut mt as *mut _ as *mut c_void,
            ];
            unsafe {
                self.hip.launch_kernel(
                    func,
                    [n_heads as u32, launch_tiles as u32, 1],
                    [32, 1, 1],
                    (TILE_SIZE * 4) as u32,
                    self.stream_ref(),
                    &mut params,
                )?;
            }
        }

        self.ensure_kernel(
            "attention_flash_q8_0_reduce",
            kernels::ATTENTION_FLASH_Q8_0_REDUCE_SRC,
            "attention_flash_q8_0_reduce",
        )?;
        {
            let func = &self.functions["attention_flash_q8_0_reduce"];
            let mut p_ptr = partials.buf.as_ptr();
            let mut o_ptr = out.buf.as_ptr();
            let mut nh = n_heads as i32;
            let mut hd = head_dim as i32;
            let mut pos_ptr = pos_buf.as_ptr();
            let mut ts = TILE_SIZE as i32;
            let mut mt = max_tiles as i32;
            let mut params: Vec<*mut c_void> = vec![
                &mut p_ptr as *mut _ as *mut c_void,
                &mut o_ptr as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut pos_ptr as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut mt as *mut _ as *mut c_void,
            ];
            unsafe {
                self.hip.launch_kernel(
                    func,
                    [n_heads as u32, 1, 1],
                    [32, 1, 1],
                    0,
                    self.stream_ref(),
                    &mut params,
                )?;
            }
        }
        Ok(())
    }
    /// Flash attention for asym4 KV (K at rotated 4-bit, V at Q8_0 normal space).
    /// Reuses the Q8_0 flash reduce since V was un-rotated — no inverse rotation needed.
    pub fn attention_flash_asym4(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        cos_theta: &GpuTensor,
        sin_theta: &GpuTensor,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        partials: &GpuTensor,
    ) -> HipResult<()> {
        self.bind_thread()?;
        const TILE_SIZE: usize = 128;
        let max_tiles = (max_seq + TILE_SIZE - 1) / TILE_SIZE;
        let actual_tiles = (seq_len_hint + TILE_SIZE - 1) / TILE_SIZE;
        let launch_tiles = if self.capture_mode {
            max_tiles
        } else {
            actual_tiles
        };

        // Tile kernel
        self.ensure_givens4_kernel(
            "attention_flash_asym4_tile",
            kernels::ATTENTION_FLASH_ASYM4_TILE_SRC,
            "attention_flash_asym4_tile",
        )?;
        {
            let func = &self.functions["attention_flash_asym4_tile"];
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let mut q_ptr = q.buf.as_ptr();
            let mut k_ptr = k_cache.buf.as_ptr();
            let mut v_ptr = v_cache.buf.as_ptr();
            let mut p_ptr = partials.buf.as_ptr();
            let mut pos_ptr = pos_buf.as_ptr();
            let mut ct_ptr = cos_theta.buf.as_ptr();
            let mut st_ptr = sin_theta.buf.as_ptr();
            let mut nh = n_heads as i32;
            let mut nkv = n_kv_heads as i32;
            let mut hd = head_dim as i32;
            let mut ms = max_seq as i32;
            let mut sc = scale;
            let mut ts = TILE_SIZE as i32;
            let mut mt = max_tiles as i32;
            let mut params: Vec<*mut c_void> = vec![
                &mut q_ptr as *mut _ as *mut c_void,
                &mut k_ptr as *mut _ as *mut c_void,
                &mut v_ptr as *mut _ as *mut c_void,
                &mut p_ptr as *mut _ as *mut c_void,
                &mut pos_ptr as *mut _ as *mut c_void,
                &mut ct_ptr as *mut _ as *mut c_void,
                &mut st_ptr as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut nkv as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut ms as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut mt as *mut _ as *mut c_void,
            ];
            unsafe {
                self.hip.launch_kernel(
                    func,
                    [n_heads as u32, launch_tiles as u32, 1],
                    [32, 1, 1],
                    (TILE_SIZE * 4) as u32, // scores[tile_size]
                    self.stream_ref(),
                    &mut params,
                )?;
            }
        }

        // Reuse Q8_0 flash reduce (output already in normal space).
        self.ensure_kernel(
            "attention_flash_q8_0_reduce",
            kernels::ATTENTION_FLASH_Q8_0_REDUCE_SRC,
            "attention_flash_q8_0_reduce",
        )?;
        {
            let func = &self.functions["attention_flash_q8_0_reduce"];
            let mut p_ptr = partials.buf.as_ptr();
            let mut o_ptr = out.buf.as_ptr();
            let mut nh = n_heads as i32;
            let mut hd = head_dim as i32;
            let mut pos_ptr = pos_buf.as_ptr();
            let mut ts = TILE_SIZE as i32;
            let mut mt = max_tiles as i32;
            let mut params: Vec<*mut c_void> = vec![
                &mut p_ptr as *mut _ as *mut c_void,
                &mut o_ptr as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut pos_ptr as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut mt as *mut _ as *mut c_void,
            ];
            unsafe {
                self.hip.launch_kernel(
                    func,
                    [n_heads as u32, 1, 1],
                    [32, 1, 1],
                    0,
                    self.stream_ref(),
                    &mut params,
                )?;
            }
        }
        Ok(())
    }
    /// Flash attention for fwht4 KV (K FWHT-rotated 4-bit, V at Q8_0 normal space).
    /// Same launch geometry + Q8_0 reduce as asym4 — only the tile kernel differs.
    pub fn attention_flash_fwht4(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        signs1: &GpuTensor,
        signs2: &GpuTensor,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        partials: &GpuTensor,
        _v_mode_bits: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        const TILE_SIZE: usize = 128;
        let max_tiles = (max_seq + TILE_SIZE - 1) / TILE_SIZE;
        let actual_tiles = (seq_len_hint + TILE_SIZE - 1) / TILE_SIZE;
        let launch_tiles = if self.capture_mode {
            max_tiles
        } else {
            actual_tiles
        };

        self.ensure_givens4_kernel(
            "attention_flash_fwht4_tile",
            kernels::ATTENTION_FLASH_FWHT4_TILE_SRC,
            "attention_flash_fwht4_tile",
        )?;
        {
            let func = &self.functions["attention_flash_fwht4_tile"];
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let mut q_ptr = q.buf.as_ptr();
            let mut k_ptr = k_cache.buf.as_ptr();
            let mut v_ptr = v_cache.buf.as_ptr();
            let mut p_ptr = partials.buf.as_ptr();
            let mut pos_ptr = pos_buf.as_ptr();
            let mut s1_ptr = signs1.buf.as_ptr();
            let mut s2_ptr = signs2.buf.as_ptr();
            let mut nh = n_heads as i32;
            let mut nkv = n_kv_heads as i32;
            let mut hd = head_dim as i32;
            let mut ms = max_seq as i32;
            let mut sc = scale;
            let mut ts = TILE_SIZE as i32;
            let mut mt = max_tiles as i32;
            let mut params: Vec<*mut c_void> = vec![
                &mut q_ptr as *mut _ as *mut c_void,
                &mut k_ptr as *mut _ as *mut c_void,
                &mut v_ptr as *mut _ as *mut c_void,
                &mut p_ptr as *mut _ as *mut c_void,
                &mut pos_ptr as *mut _ as *mut c_void,
                &mut s1_ptr as *mut _ as *mut c_void,
                &mut s2_ptr as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut nkv as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut ms as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut mt as *mut _ as *mut c_void,
            ];
            unsafe {
                self.hip.launch_kernel(
                    func,
                    [n_heads as u32, launch_tiles as u32, 1],
                    [32, 1, 1],
                    (TILE_SIZE * 4) as u32,
                    self.stream_ref(),
                    &mut params,
                )?;
            }
        }

        // Reuse Q8_0 flash reduce (output already in normal space, same as asym4).
        self.ensure_kernel(
            "attention_flash_q8_0_reduce",
            kernels::ATTENTION_FLASH_Q8_0_REDUCE_SRC,
            "attention_flash_q8_0_reduce",
        )?;
        {
            let func = &self.functions["attention_flash_q8_0_reduce"];
            let mut p_ptr = partials.buf.as_ptr();
            let mut o_ptr = out.buf.as_ptr();
            let mut nh = n_heads as i32;
            let mut hd = head_dim as i32;
            let mut pos_ptr = pos_buf.as_ptr();
            let mut ts = TILE_SIZE as i32;
            let mut mt = max_tiles as i32;
            let mut params: Vec<*mut c_void> = vec![
                &mut p_ptr as *mut _ as *mut c_void,
                &mut o_ptr as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut pos_ptr as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut mt as *mut _ as *mut c_void,
            ];
            unsafe {
                self.hip.launch_kernel(
                    func,
                    [n_heads as u32, 1, 1],
                    [32, 1, 1],
                    0,
                    self.stream_ref(),
                    &mut params,
                )?;
            }
        }
        Ok(())
    }
    /// Flash attention for asym2 KV (K at rotated 2-bit, V at Q8_0 normal space).
    /// Flash attention for fwht2 KV (K FWHT-rotated 2-bit, V at Q8_0).
    pub fn attention_flash_fwht2(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        signs1: &GpuTensor,
        signs2: &GpuTensor,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        partials: &GpuTensor,
        _v_mode_bits: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        const TILE_SIZE: usize = 128;
        let max_tiles = (max_seq + TILE_SIZE - 1) / TILE_SIZE;
        let actual_tiles = (seq_len_hint + TILE_SIZE - 1) / TILE_SIZE;
        let launch_tiles = if self.capture_mode {
            max_tiles
        } else {
            actual_tiles
        };

        self.ensure_givens4_kernel(
            "attention_flash_fwht2_tile",
            kernels::ATTENTION_FLASH_FWHT2_TILE_SRC,
            "attention_flash_fwht2_tile",
        )?;
        {
            let func = &self.functions["attention_flash_fwht2_tile"];
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let mut q_ptr = q.buf.as_ptr();
            let mut k_ptr = k_cache.buf.as_ptr();
            let mut v_ptr = v_cache.buf.as_ptr();
            let mut p_ptr = partials.buf.as_ptr();
            let mut pos_ptr = pos_buf.as_ptr();
            let mut s1_ptr = signs1.buf.as_ptr();
            let mut s2_ptr = signs2.buf.as_ptr();
            let mut nh = n_heads as i32;
            let mut nkv = n_kv_heads as i32;
            let mut hd = head_dim as i32;
            let mut ms = max_seq as i32;
            let mut sc = scale;
            let mut ts = TILE_SIZE as i32;
            let mut mt = max_tiles as i32;
            let mut params: Vec<*mut c_void> = vec![
                &mut q_ptr as *mut _ as *mut c_void,
                &mut k_ptr as *mut _ as *mut c_void,
                &mut v_ptr as *mut _ as *mut c_void,
                &mut p_ptr as *mut _ as *mut c_void,
                &mut pos_ptr as *mut _ as *mut c_void,
                &mut s1_ptr as *mut _ as *mut c_void,
                &mut s2_ptr as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut nkv as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut ms as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut mt as *mut _ as *mut c_void,
            ];
            unsafe {
                self.hip.launch_kernel(
                    func,
                    [n_heads as u32, launch_tiles as u32, 1],
                    [32, 1, 1],
                    (TILE_SIZE * 4) as u32,
                    self.stream_ref(),
                    &mut params,
                )?;
            }
        }

        self.ensure_kernel(
            "attention_flash_q8_0_reduce",
            kernels::ATTENTION_FLASH_Q8_0_REDUCE_SRC,
            "attention_flash_q8_0_reduce",
        )?;
        {
            let func = &self.functions["attention_flash_q8_0_reduce"];
            let mut p_ptr = partials.buf.as_ptr();
            let mut o_ptr = out.buf.as_ptr();
            let mut nh = n_heads as i32;
            let mut hd = head_dim as i32;
            let mut pos_ptr = pos_buf.as_ptr();
            let mut ts = TILE_SIZE as i32;
            let mut mt = max_tiles as i32;
            let mut params: Vec<*mut c_void> = vec![
                &mut p_ptr as *mut _ as *mut c_void,
                &mut o_ptr as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut pos_ptr as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut mt as *mut _ as *mut c_void,
            ];
            unsafe {
                self.hip.launch_kernel(
                    func,
                    [n_heads as u32, 1, 1],
                    [32, 1, 1],
                    0,
                    self.stream_ref(),
                    &mut params,
                )?;
            }
        }
        Ok(())
    }
    pub fn attention_flash_asym2(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        cos_theta: &GpuTensor,
        sin_theta: &GpuTensor,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        partials: &GpuTensor,
    ) -> HipResult<()> {
        self.bind_thread()?;
        const TILE_SIZE: usize = 128;
        let max_tiles = (max_seq + TILE_SIZE - 1) / TILE_SIZE;
        let actual_tiles = (seq_len_hint + TILE_SIZE - 1) / TILE_SIZE;
        let launch_tiles = if self.capture_mode {
            max_tiles
        } else {
            actual_tiles
        };

        self.ensure_givens4_kernel(
            "attention_flash_asym2_tile",
            kernels::ATTENTION_FLASH_ASYM2_TILE_SRC,
            "attention_flash_asym2_tile",
        )?;
        {
            let func = &self.functions["attention_flash_asym2_tile"];
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let mut q_ptr = q.buf.as_ptr();
            let mut k_ptr = k_cache.buf.as_ptr();
            let mut v_ptr = v_cache.buf.as_ptr();
            let mut p_ptr = partials.buf.as_ptr();
            let mut pos_ptr = pos_buf.as_ptr();
            let mut ct_ptr = cos_theta.buf.as_ptr();
            let mut st_ptr = sin_theta.buf.as_ptr();
            let mut nh = n_heads as i32;
            let mut nkv = n_kv_heads as i32;
            let mut hd = head_dim as i32;
            let mut ms = max_seq as i32;
            let mut sc = scale;
            let mut ts = TILE_SIZE as i32;
            let mut mt = max_tiles as i32;
            let mut params: Vec<*mut c_void> = vec![
                &mut q_ptr as *mut _ as *mut c_void,
                &mut k_ptr as *mut _ as *mut c_void,
                &mut v_ptr as *mut _ as *mut c_void,
                &mut p_ptr as *mut _ as *mut c_void,
                &mut pos_ptr as *mut _ as *mut c_void,
                &mut ct_ptr as *mut _ as *mut c_void,
                &mut st_ptr as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut nkv as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut ms as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut mt as *mut _ as *mut c_void,
            ];
            unsafe {
                self.hip.launch_kernel(
                    func,
                    [n_heads as u32, launch_tiles as u32, 1],
                    [32, 1, 1],
                    (TILE_SIZE * 4) as u32,
                    self.stream_ref(),
                    &mut params,
                )?;
            }
        }

        self.ensure_kernel(
            "attention_flash_q8_0_reduce",
            kernels::ATTENTION_FLASH_Q8_0_REDUCE_SRC,
            "attention_flash_q8_0_reduce",
        )?;
        {
            let func = &self.functions["attention_flash_q8_0_reduce"];
            let mut p_ptr = partials.buf.as_ptr();
            let mut o_ptr = out.buf.as_ptr();
            let mut nh = n_heads as i32;
            let mut hd = head_dim as i32;
            let mut pos_ptr = pos_buf.as_ptr();
            let mut ts = TILE_SIZE as i32;
            let mut mt = max_tiles as i32;
            let mut params: Vec<*mut c_void> = vec![
                &mut p_ptr as *mut _ as *mut c_void,
                &mut o_ptr as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut pos_ptr as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut mt as *mut _ as *mut c_void,
            ];
            unsafe {
                self.hip.launch_kernel(
                    func,
                    [n_heads as u32, 1, 1],
                    [32, 1, 1],
                    0,
                    self.stream_ref(),
                    &mut params,
                )?;
            }
        }
        Ok(())
    }
    /// Attention with Q8_0 quantized KV cache.
    pub fn attention_q8_0_kv(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // gfx1103 (Phoenix): no-LDS flash-decode variant (one wave32 per head,
        // register-resident online softmax). Removes the `scores[seq_len]` LDS
        // buffer and its context-length ceiling. Needs head_dim % 32 == 0 for
        // the per-lane block layout; otherwise fall through to the generic path.
        let use_gfx1103 = self.arch_caps.is_gfx1103() && head_dim % 32 == 0;
        let (module, src, kname) = if use_gfx1103 {
            (
                "attention_q8_0_kv_gfx1103",
                kernels::ATTENTION_Q8_0_KV_GFX1103_SRC,
                "attention_q8_0_kv_gfx1103",
            )
        } else {
            (
                "attention_q8_0_kv",
                kernels::ATTENTION_Q8_0_KV_SRC,
                "attention_q8_0_kv",
            )
        };
        self.ensure_kernel(module, src, kname)?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let q_ptr = q.buf.as_ptr();
        let k_ptr = k_cache.buf.as_ptr();
        let v_ptr = v_cache.buf.as_ptr();
        let out_ptr = out.buf.as_ptr();
        let pos_ptr = pos_buf.as_ptr();
        let nh = n_heads as i32;
        let nkv = n_kv_heads as i32;
        let hd = head_dim as i32;
        let ms = max_seq as i32;
        let sc = scale;
        // hipGraph capture: `block_size` and `shared_mem` are launch-time host
        // scalars baked into the captured node. They are sized by `seq_len_hint`
        // (= current position + 1) on the direct path, which would lock a
        // captured graph to its capture position and under-allocate scores[] on
        // replay at a later position. Under capture, size both to `max_seq` so
        // ONE captured graph replays correctly at EVERY later position: the
        // kernel recomputes `seq_len = pos_buf[0]+1` from the DEVICE pos buffer
        // (updated direct before each replay) and self-adjusts its internal
        // scores[]/q_sh offsets — only the *allocated* shared-mem must be large
        // enough, and `max_seq` always is. block_size strides safely at any
        // nthreads, so the larger capture value stays correct. Mirrors the
        // `if self.capture_mode { max_tiles }` pattern used elsewhere here.
        let sizing_seq = if self.capture_mode {
            max_seq
        } else {
            seq_len_hint
        };
        // gfx1103 no-LDS variant: one wave32 per head, zero shared memory, and
        // no seq-len-dependent launch sizing (so it captures at any position).
        let (block_size, shared_mem) = if use_gfx1103 {
            (32u32, 0u32)
        } else {
            let block_size = (sizing_seq.max(head_dim) as u32)
                .next_power_of_two()
                .min(256);
            // Extra shared mem for Q head vector preloaded into shared memory
            let shared_mem = ((sizing_seq + block_size as usize + head_dim) * 4) as u32;
            (block_size, shared_mem)
        };
        let bytes =
            crate::profile::attention_q8_0_kv_bytes(n_heads, n_kv_heads, head_dim, seq_len_hint);
        let timer = crate::profile::begin_timer(&self.hip, "attention", "attention_q8_0_kv", bytes);
        let result = self.launch_kernargs(
            kname,
            [n_heads as u32, 1, 1],
            [block_size, 1, 1],
            shared_mem,
            &kernargs![
                ptr q_ptr, ptr k_ptr, ptr v_ptr, ptr out_ptr, ptr pos_ptr,
                i32 nh, i32 nkv, i32 hd, i32 ms, f32 sc
            ],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Phase-instrumented variant of attention_q8_0_kv. Identical to the
    /// baseline kernel but additionally writes per-head cycle counts for
    /// each internal phase into `cycle_counts` (layout: [n_heads * 3],
    /// per-head order = phase1(QK^T), phase2(softmax), phase3(V-weighted)).
    ///
    /// Uses __builtin_amdgcn_s_memrealtime() which returns a wall-clock
    /// counter. On gfx1100 the tick rate is approximately 1e8 Hz (10 ns
    /// per tick); confirm empirically by comparing against the kernel's
    /// total elapsed time from event timing.
    ///
    /// Use only for diagnostic profiling — the memrealtime reads serialize
    /// execution and inflate total time slightly.
    pub fn attention_q8_0_kv_timed(
        &mut self,
        q: &GpuTensor,
        k_cache: &GpuTensor,
        v_cache: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        cycle_counts: &GpuTensor,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "attention_q8_0_kv_timed",
            kernels::ATTENTION_Q8_0_KV_TIMED_SRC,
            "attention_q8_0_kv_timed",
        )?;
        let func = &self.functions["attention_q8_0_kv_timed"];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut q_ptr = q.buf.as_ptr();
        let mut k_ptr = k_cache.buf.as_ptr();
        let mut v_ptr = v_cache.buf.as_ptr();
        let mut out_ptr = out.buf.as_ptr();
        let mut pos_ptr = pos_buf.as_ptr();
        let mut cc_ptr = cycle_counts.buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut ms = max_seq as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut q_ptr as *mut _ as *mut c_void,
            &mut k_ptr as *mut _ as *mut c_void,
            &mut v_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut pos_ptr as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ms as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut cc_ptr as *mut _ as *mut c_void,
        ];
        let block_size = (seq_len_hint.max(head_dim) as u32)
            .next_power_of_two()
            .min(256);
        let shared_mem = ((seq_len_hint + block_size as usize + head_dim) * 4) as u32;
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, 1, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// TriAttention importance scoring over a Q8 post-RoPE K cache.
    /// Produces one score per cached position per query head; caller picks
    /// top-B for eviction (see arXiv:2604.04921 §4).
    ///
    /// `centers`: `[n_heads × n_bands × 3]` float32 packed as
    /// `(Re(E[q_f]), Im(E[q_f]), E[||q_f||])`. `scores`: `[n_heads × seq_len]`
    /// float32 output. One block per (pos, head); 32 threads reduce across
    /// the head's frequency bands.
    pub fn triattn_score_f32(
        &mut self,
        k_cache: &GpuTensor,
        centers: &GpuTensor,
        scores: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        n_rot: usize,
        half_split: bool,
        rope_theta: f32,
        p_q: f32,
        seq_len: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "triattn_score_f32",
            kernels::TRIATTN_SCORE_F32_SRC,
            "triattn_score_f32",
        )?;
        let func = &self.functions["triattn_score_f32"];
        let mut k_ptr = k_cache.buf.as_ptr();
        let mut c_ptr = centers.buf.as_ptr();
        let mut s_ptr = scores.buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut nr = n_rot as i32;
        let mut layout = i32::from(half_split);
        let mut th = rope_theta;
        let mut pq = p_q;
        let mut sl = seq_len as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut k_ptr as *mut _ as *mut c_void,
            &mut c_ptr as *mut _ as *mut c_void,
            &mut s_ptr as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut layout as *mut _ as *mut c_void,
            &mut th as *mut _ as *mut c_void,
            &mut pq as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [seq_len as u32, n_heads as u32, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }

    pub fn triattn_score_q8(
        &mut self,
        k_cache: &GpuTensor,
        centers: &GpuTensor,
        scores: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        n_rot: usize,
        half_split: bool,
        rope_theta: f32,
        p_q: f32,
        seq_len: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "triattn_score_q8",
            kernels::TRIATTN_SCORE_Q8_SRC,
            "triattn_score_q8",
        )?;
        let func = &self.functions["triattn_score_q8"];
        let mut k_ptr = k_cache.buf.as_ptr();
        let mut c_ptr = centers.buf.as_ptr();
        let mut s_ptr = scores.buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut nr = n_rot as i32;
        let mut layout = i32::from(half_split);
        let mut th = rope_theta;
        let mut pq = p_q;
        let mut sl = seq_len as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut k_ptr as *mut _ as *mut c_void,
            &mut c_ptr as *mut _ as *mut c_void,
            &mut s_ptr as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut layout as *mut _ as *mut c_void,
            &mut th as *mut _ as *mut c_void,
            &mut pq as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [seq_len as u32, n_heads as u32, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// TriAttention importance scoring over an asym2 post-RoPE K cache.
    /// Same shape as `triattn_score_asym3` but reads the 2-bit packed
    /// layout (4 indices per byte) and the TURBO_C2_256 codebook.
    pub fn triattn_score_asym2(
        &mut self,
        k_cache: &GpuTensor,
        centers: &GpuTensor,
        cos_theta: &GpuTensor,
        sin_theta: &GpuTensor,
        scores: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        n_rot: usize,
        half_split: bool,
        rope_theta: f32,
        p_q: f32,
        seq_len: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_givens4_kernel(
            "triattn_score_asym2",
            kernels::TRIATTN_SCORE_ASYM2_SRC,
            "triattn_score_asym2",
        )?;
        let func = &self.functions["triattn_score_asym2"];
        let mut k_ptr = k_cache.buf.as_ptr();
        let mut c_ptr = centers.buf.as_ptr();
        let mut ct_ptr = cos_theta.buf.as_ptr();
        let mut st_ptr = sin_theta.buf.as_ptr();
        let mut s_ptr = scores.buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut nr = n_rot as i32;
        let mut layout = i32::from(half_split);
        let mut th = rope_theta;
        let mut pq = p_q;
        let mut sl = seq_len as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut k_ptr as *mut _ as *mut c_void,
            &mut c_ptr as *mut _ as *mut c_void,
            &mut ct_ptr as *mut _ as *mut c_void,
            &mut st_ptr as *mut _ as *mut c_void,
            &mut s_ptr as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut layout as *mut _ as *mut c_void,
            &mut th as *mut _ as *mut c_void,
            &mut pq as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [seq_len as u32, n_heads as u32, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// TriAttention importance scoring over an asym4 post-RoPE K cache.
    /// Same shape as `triattn_score_asym3` but reads the 4-bit nibble
    /// layout and the TURBO_C4 codebook.
    pub fn triattn_score_asym4(
        &mut self,
        k_cache: &GpuTensor,
        centers: &GpuTensor,
        cos_theta: &GpuTensor,
        sin_theta: &GpuTensor,
        scores: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        n_rot: usize,
        half_split: bool,
        rope_theta: f32,
        p_q: f32,
        seq_len: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_givens4_kernel(
            "triattn_score_asym4",
            kernels::TRIATTN_SCORE_ASYM4_SRC,
            "triattn_score_asym4",
        )?;
        let func = &self.functions["triattn_score_asym4"];
        let mut k_ptr = k_cache.buf.as_ptr();
        let mut c_ptr = centers.buf.as_ptr();
        let mut ct_ptr = cos_theta.buf.as_ptr();
        let mut st_ptr = sin_theta.buf.as_ptr();
        let mut s_ptr = scores.buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut nr = n_rot as i32;
        let mut layout = i32::from(half_split);
        let mut th = rope_theta;
        let mut pq = p_q;
        let mut sl = seq_len as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut k_ptr as *mut _ as *mut c_void,
            &mut c_ptr as *mut _ as *mut c_void,
            &mut ct_ptr as *mut _ as *mut c_void,
            &mut st_ptr as *mut _ as *mut c_void,
            &mut s_ptr as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut layout as *mut _ as *mut c_void,
            &mut th as *mut _ as *mut c_void,
            &mut pq as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [seq_len as u32, n_heads as u32, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// TriAttention importance scoring over an asym3 post-RoPE K cache.
    /// Same contract as `triattn_score_q8` but reads asym3's Givens-rotated
    /// 3-bit layout and applies the inverse Givens rotation on the fly to
    /// recover post-RoPE K per band.
    pub fn triattn_score_asym3(
        &mut self,
        k_cache: &GpuTensor,
        centers: &GpuTensor,
        cos_theta: &GpuTensor,
        sin_theta: &GpuTensor,
        scores: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        n_rot: usize,
        half_split: bool,
        rope_theta: f32,
        p_q: f32,
        seq_len: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_givens4_kernel(
            "triattn_score_asym3",
            kernels::TRIATTN_SCORE_ASYM3_SRC,
            "triattn_score_asym3",
        )?;
        let func = &self.functions["triattn_score_asym3"];
        let mut k_ptr = k_cache.buf.as_ptr();
        let mut c_ptr = centers.buf.as_ptr();
        let mut ct_ptr = cos_theta.buf.as_ptr();
        let mut st_ptr = sin_theta.buf.as_ptr();
        let mut s_ptr = scores.buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut nr = n_rot as i32;
        let mut layout = i32::from(half_split);
        let mut th = rope_theta;
        let mut pq = p_q;
        let mut sl = seq_len as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut k_ptr as *mut _ as *mut c_void,
            &mut c_ptr as *mut _ as *mut c_void,
            &mut ct_ptr as *mut _ as *mut c_void,
            &mut st_ptr as *mut _ as *mut c_void,
            &mut s_ptr as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut layout as *mut _ as *mut c_void,
            &mut th as *mut _ as *mut c_void,
            &mut pq as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [seq_len as u32, n_heads as u32, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Attention with Q8 quantized KV cache.
    pub fn attention_q8kv(
        &mut self,
        q: &GpuTensor,
        k_cache_q8: &GpuTensor,
        v_cache_q8: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "attention_q8kv",
            kernels::ATTENTION_Q8KV_SRC,
            "attention_q8kv",
        )?;
        let func = &self.functions["attention_q8kv"];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut q_ptr = q.buf.as_ptr();
        let mut k_ptr = k_cache_q8.buf.as_ptr();
        let mut v_ptr = v_cache_q8.buf.as_ptr();
        let mut out_ptr = out.buf.as_ptr();
        let mut pos_ptr = pos_buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut ms = max_seq as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut q_ptr as *mut _ as *mut c_void,
            &mut k_ptr as *mut _ as *mut c_void,
            &mut v_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut pos_ptr as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ms as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let block_size = (seq_len_hint.max(head_dim) as u32)
            .next_power_of_two()
            .min(256);
        let shared_mem = ((seq_len_hint + block_size as usize) * 4) as u32;
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, 1, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Attention with quantized HFQ4 KV cache — dequantizes K/V on the fly.
    pub fn attention_q4kv(
        &mut self,
        q: &GpuTensor,
        k_cache_q4: &GpuTensor,
        v_cache_q4: &GpuTensor,
        out: &GpuTensor,
        pos_buf: &DeviceBuffer,
        seq_len_hint: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let use_gfx1103 = self.arch_caps.is_gfx1103() && head_dim % 32 == 0;
        let (module, src, kname) = if use_gfx1103 {
            (
                "attention_q4_affine_kv_gfx1103",
                kernels::ATTENTION_Q4_AFFINE_KV_GFX1103_SRC,
                "attention_q4kv_gfx1103",
            )
        } else {
            (
                "attention_q4kv",
                kernels::ATTENTION_Q4KV_SRC,
                "attention_q4kv",
            )
        };
        self.ensure_kernel(module, src, kname)?;
        let func = &self.functions[kname];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut q_ptr = q.buf.as_ptr();
        let mut k_ptr = k_cache_q4.buf.as_ptr();
        let mut v_ptr = v_cache_q4.buf.as_ptr();
        let mut out_ptr = out.buf.as_ptr();
        let mut pos_ptr = pos_buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut ms = max_seq as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut q_ptr as *mut _ as *mut c_void,
            &mut k_ptr as *mut _ as *mut c_void,
            &mut v_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
            &mut pos_ptr as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ms as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let (block_size, shared_mem) = if use_gfx1103 {
            (32u32, 0u32)
        } else {
            let block_size = (seq_len_hint.max(head_dim) as u32)
                .next_power_of_two()
                .min(256);
            (
                block_size,
                ((seq_len_hint + block_size as usize) * 4) as u32,
            )
        };
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, 1, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// PFlash per-block cosine-importance forward (fp32 training twin).
    /// `k`:`[n_pos*kv_dim]`, `scores`:`[n_blocks]`. score[b] = cosine(block_mean_K,
    /// last_token_K) over the full kv_dim (matches production `pflash_score_q8_kv`).
    #[allow(clippy::too_many_arguments)]
    pub fn pflash_score_f32_fwd(
        &mut self,
        k: &GpuTensor,
        scores: &GpuTensor,
        n_pos: usize,
        kv_dim: usize,
        block_size: usize,
        n_blocks: usize,
        last_pos: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "pflash_score_f32_fwd",
            kernels::PFLASH_SCORE_F32_TRAIN_SRC,
            "pflash_score_f32_fwd",
        )?;
        let func = &self.functions["pflash_score_f32_fwd"];
        let mut kp = k.buf.as_ptr();
        let mut sp = scores.buf.as_ptr();
        let mut a = n_pos as i32;
        let mut b = kv_dim as i32;
        let mut c = block_size as i32;
        let mut d = n_blocks as i32;
        let mut e = last_pos as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut kp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut a as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_blocks as u32, 1, 1],
                [256, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// PFlash importance backward (fp32 training twin). `dscores`:`[n_blocks]`,
    /// `dk`:`[n_pos*kv_dim]` — MUST be zeroed before the call (accumulated via
    /// atomics; the last-token K is shared across all blocks).
    #[allow(clippy::too_many_arguments)]
    pub fn pflash_score_f32_bwd(
        &mut self,
        k: &GpuTensor,
        dscores: &GpuTensor,
        dk: &GpuTensor,
        n_pos: usize,
        kv_dim: usize,
        block_size: usize,
        n_blocks: usize,
        last_pos: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "pflash_score_f32_bwd",
            kernels::PFLASH_SCORE_F32_TRAIN_SRC,
            "pflash_score_f32_bwd",
        )?;
        let func = &self.functions["pflash_score_f32_bwd"];
        let mut kp = k.buf.as_ptr();
        let mut dsp = dscores.buf.as_ptr();
        let mut dkp = dk.buf.as_ptr();
        let mut a = n_pos as i32;
        let mut b = kv_dim as i32;
        let mut c = block_size as i32;
        let mut d = n_blocks as i32;
        let mut e = last_pos as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut kp as *mut _ as *mut c_void,
            &mut dsp as *mut _ as *mut c_void,
            &mut dkp as *mut _ as *mut c_void,
            &mut a as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_blocks as u32, 1, 1],
                [256, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Fused ViT self-attention: reads QKV [N, 3*hidden], writes out [N, hidden].
    pub fn vit_attention_f32(
        &mut self,
        qkv: &GpuTensor,
        out: &GpuTensor,
        n: usize,
        hidden: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "vit_attention_f32",
            kernels::VIT_ATTENTION_SRC,
            "vit_attention_f32",
        )?;
        let func = &self.functions["vit_attention_f32"];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut qp = qkv.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut ni = n as i32;
        let mut hi = hidden as i32;
        let mut nh = num_heads as i32;
        let mut hd = head_dim as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let block_size = std::cmp::min(256, std::cmp::max(n, head_dim)) as u32;
        let block_size = block_size.next_power_of_two();
        // Shared memory: scores[N] + workspace[block_size]
        let shared_mem = ((n + block_size as usize) * 4) as u32;
        unsafe {
            self.hip.launch_kernel(
                func,
                [num_heads as u32, n as u32, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Optimized vision attention with tiled K/V loading and 4 queries per block.
    /// ~3-5x faster than vit_attention_f32 via shared memory reuse.
    /// Grid=[num_heads, ceil(N/4)], Block=[256].
    pub fn vit_attention_opt(
        &mut self,
        qkv: &GpuTensor,
        out: &GpuTensor,
        n: usize,
        hidden: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "vit_attention_opt",
            kernels::VIT_ATTENTION_OPT_SRC,
            "vit_attention_opt",
        )?;
        let func = &self.functions["vit_attention_opt"];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut qp = qkv.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut ni = n as i32;
        let mut hi = hidden as i32;
        let mut nh = num_heads as i32;
        let mut hd = head_dim as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let qpb = 2u32;
        let grid_y = ((n as u32 + qpb - 1) / qpb) as u32;
        // LDS: k_tile[K_TILE*head_dim] + scores[N] + ws[256] + q_sh[head_dim]
        let k_tile = 64u32;
        let shared_mem =
            (k_tile * head_dim as u32 * 4) + (n as u32 * 4) + (256 * 4) + (head_dim as u32 * 4);
        unsafe {
            self.hip.launch_kernel(
                func,
                [num_heads as u32, grid_y, 1],
                [256, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Generic bidirectional flash attention over a fused **bf16** qkv
    /// `[N, 3*hidden]` → f32 `out [N, hidden]`. Online softmax, f32 accumulation,
    /// no causal mask. The bf16 vision tower's attention (replaces the f32
    /// vit_attention_opt). `head_dim` must be ≤ 128 (the block width). See
    /// `kernels/src/flash_attn_bf16.hip`.
    pub fn flash_attn_bf16(
        &mut self,
        qkv_bf16: &GpuTensor,
        out: &GpuTensor,
        n: usize,
        hidden: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            head_dim <= 128,
            "flash_attn_bf16: head_dim={head_dim} must be <= 128 (block width)"
        );
        self.ensure_kernel(
            "flash_attn_bf16",
            kernels::FLASH_ATTN_BF16_SRC,
            "flash_attn_bf16",
        )?;
        let func = &self.functions["flash_attn_bf16"];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut qp = qkv_bf16.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut ni = n as i32;
        let mut hi = hidden as i32;
        let mut nh = num_heads as i32;
        let mut hd = head_dim as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        // LDS: q_sh[head_dim] + red[BLK=128].
        let shared_mem = (head_dim as u32 + 128) * 4;
        unsafe {
            self.hip.launch_kernel(
                func,
                [num_heads as u32, n as u32, 1],
                [128, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// DFlash draft cross-attention: `B` queries attend to `L` keys/values
    /// with NO causal mask (bidirectional). Supports GQA; `n_heads` must be
    /// a multiple of `n_kv_heads`. See `kernels/src/attention_dflash.hip`
    /// for the full contract.
    ///
    /// Layouts:
    ///   q : [B * n_heads    * head_dim]
    ///   k : [L * n_kv_heads * head_dim]
    ///   v : [L * n_kv_heads * head_dim]
    ///   out: [B * n_heads    * head_dim]
    pub fn attention_dflash_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.attention_dflash_with_window_f32(q, k, v, out, b, l, n_heads, n_kv_heads, head_dim, 0)
    }

    /// Bidirectional self-attention restricted to keys satisfying
    /// `abs(query_position - key_position) < window`.
    ///
    /// This is the exact local-attention contract used by encoder embedding
    /// models. Unlike the full cross-attention entry point, queries and keys
    /// must describe the same sequence.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_dflash_bidirectional_window_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        out: &GpuTensor,
        sequence: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        window: usize,
    ) -> HipResult<()> {
        if window == 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "bidirectional attention window must be positive",
            ));
        }
        self.attention_dflash_with_window_f32(
            q, k, v, out, sequence, sequence, n_heads, n_kv_heads, head_dim, window,
        )
    }

    /// Causal draft block over `[context | block]` keys: the last `b` of the
    /// `l` keys are the block's own rows, and query row `i` attends keys
    /// `..= (l - b) + i`, at most `window` of them (0 = all). The context part
    /// is unmasked: every context key precedes every block row.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_dflash_causal_block_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        window: usize,
    ) -> HipResult<()> {
        if b > l {
            return Err(hip_bridge::HipError::new(
                0,
                "causal draft block needs its own rows among the keys",
            ));
        }
        // The kernel reads a negative window as this mode: -(window + 1).
        self.attention_dflash_with_window_i32(
            q,
            k,
            v,
            out,
            b,
            l,
            n_heads,
            n_kv_heads,
            head_dim,
            -(window as i32) - 1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_dflash_with_window_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        window: usize,
    ) -> HipResult<()> {
        self.attention_dflash_with_window_i32(
            q,
            k,
            v,
            out,
            b,
            l,
            n_heads,
            n_kv_heads,
            head_dim,
            window as i32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_dflash_with_window_i32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        window: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "attention_dflash_f32",
            kernels::ATTENTION_DFLASH_SRC,
            "attention_dflash_f32",
        )?;
        let func = &self.functions["attention_dflash_f32"];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        // Tiled online-softmax (FlashAttention-style). LDS layout:
        //   tile_scores[tile_size] + ws[block_size] + out_run[head_dim]
        //
        // tile_size is chosen to keep LDS ≤ 56 KB (8 KB margin under gfx1100's
        // 64 KB hard limit for kernel launch overhead). Single-tile case
        // (l ≤ tile_size) is mathematically equivalent to the prior
        // single-pass softmax up to FP order; multi-tile carries (max, sum,
        // out) running state across tiles. Replaces the prior `scores[L]`
        // allocation that overflowed LDS at l > ~16128.
        let block_size = std::cmp::min(256, std::cmp::max(l, head_dim)) as u32;
        let block_size = block_size.next_power_of_two();
        const LDS_BUDGET_F32: usize = 14_336; // 56 KB / 4 bytes
        let fixed = block_size as usize + head_dim;
        let max_tile_room = LDS_BUDGET_F32.saturating_sub(fixed);
        let tile_size = std::cmp::min(l.max(1), max_tile_room.max(1));
        let mut qp = q.buf.as_ptr();
        let mut kp = k.buf.as_ptr();
        let mut vp = v.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut bi = b as i32;
        let mut li = l as i32;
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sc = scale;
        let mut ts = tile_size as i32;
        let mut win = window;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut ts as *mut _ as *mut c_void,
            &mut win as *mut _ as *mut c_void,
        ];
        let shared_mem = ((tile_size + block_size as usize + head_dim) * 4) as u32;
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, b as u32, 1],
                [block_size, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// WMMA-accelerated FlashAttention-style non-causal attention for
    /// the **large-B / large-L** case. Same Q/K/V layout and contract as
    /// [`Self::attention_dflash_f32`] — drop-in replacement.
    ///
    /// Grid:  `[n_heads, ceil(B / 16), 1]` (one block per (head, 16-Q-tile))
    /// Block: 32 threads (1 wave32 warp)
    /// LDS:   `(32 * head_dim + 256 + 48) * 4` bytes
    ///        — ≈ 17 KB for `head_dim=128`, fits comfortably under the
    ///        64 KB RDNA3 budget.
    ///
    /// Intended for `B >= 16` and `head_dim` a multiple of 16. The
    /// caller is responsible for picking between this and the scalar
    /// `attention_dflash_f32` based on workload shape.
    pub fn attention_dflash_wmma_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        // The gfx11 M16 WMMA kernel is not launch-stable on RDNA3.5 today;
        // keep gfx115x on the scalar tiled kernel until it has its own port.
        if self.arch_caps.is_rdna3p5() {
            return self.attention_dflash_f32(q, k, v, out, b, l, n_heads, n_kv_heads, head_dim);
        }
        assert!(
            head_dim % 16 == 0,
            "attention_dflash_wmma_f32: head_dim={head_dim} must be a multiple of 16 \
             (WMMA tiles K-axis in 16-element chunks)",
        );
        assert!(
            head_dim <= 256,
            "attention_dflash_wmma_f32: head_dim={head_dim} exceeds the 256 cap \
             — LDS budget is `3 * 16 * head_dim + 304` f32 slots, which overflows \
             the 64 KB RDNA3 wave32 limit above head_dim=256. Use \
             attention_dflash_f32 (scalar) for larger head_dim, or split this \
             kernel's LDS layout (drop Q_lds or O_lds) in a future variant.",
        );
        assert!(b > 0 && l > 0 && n_heads > 0 && n_kv_heads > 0);
        assert!(
            n_heads % n_kv_heads == 0,
            "attention_dflash_wmma_f32: n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}",
        );
        self.ensure_kernel(
            "attention_dflash_wmma_f32",
            kernels::ATTENTION_DFLASH_WMMA_SRC,
            "attention_dflash_wmma_f32",
        )?;
        let func = &self.functions["attention_dflash_wmma_f32"];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        // LDS layout (in f32 slots):
        //   Q_lds[16 * head_dim] + V_lds[16 * head_dim] + O_lds[16 * head_dim]
        //   + S_lds[16 * 16]
        //   + m_lds[16] + l_lds[16] + alpha_lds[16]
        let lds_f32 = 3 * 16 * head_dim + 16 * 16 + 16 * 3;
        let shared_mem = (lds_f32 * 4) as u32;

        let mut qp = q.buf.as_ptr();
        let mut kp = k.buf.as_ptr();
        let mut vp = v.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut bi = b as i32;
        let mut li = l as i32;
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sc = scale;
        let mut is_causal = 0i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            // `attention_dflash_wmma_f32` takes ELEVEN parameters; the last is
            // `int is_causal`, added when the causal sibling below was written.
            // HIP takes the argument count from the code object's metadata, not
            // from this Vec, so omitting it made hipModuleLaunchKernel read one
            // slot past the allocation and copy whatever heap word followed into
            // the kernarg — a nondeterministic causal mask on an attention that
            // must be bidirectional, or a host-side fault. This path is
            // non-causal, hence 0.
            &mut is_causal as *mut _ as *mut c_void,
        ];

        let q_tiles = (b + 15) / 16;
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, q_tiles as u32, 1],
                [32, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Causal text-prefill sibling of [`Self::attention_dflash_wmma_f32`].
    /// Uses direct Q/K/V tensors for a self-contained chunk instead of writing
    /// K/V to the runtime KV cache and reading them back through the scalar
    /// `attention_f32_batched` kernel. Intended for KLD reference generation
    /// where every chunk starts at position 0 and no decode follows.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_dflash_wmma_causal_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            head_dim % 16 == 0,
            "attention_dflash_wmma_causal_f32: head_dim={head_dim} must be a multiple of 16",
        );
        assert!(
            head_dim <= 256,
            "attention_dflash_wmma_causal_f32: head_dim={head_dim} exceeds the 256 cap",
        );
        assert!(b > 0 && l > 0 && n_heads > 0 && n_kv_heads > 0);
        assert!(
            n_heads % n_kv_heads == 0,
            "attention_dflash_wmma_causal_f32: n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}",
        );
        self.ensure_kernel(
            "attention_dflash_wmma_f32",
            kernels::ATTENTION_DFLASH_WMMA_SRC,
            "attention_dflash_wmma_f32",
        )?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let lds_f32 = 3 * 16 * head_dim + 16 * 16 + 16 * 3;
        let shared_mem = (lds_f32 * 4) as u32;

        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let vp = v.buf.as_ptr();
        let op = out.buf.as_ptr();
        let bi = b as i32;
        let li = l as i32;
        let nh = n_heads as i32;
        let nkv = n_kv_heads as i32;
        let hd = head_dim as i32;
        let sc = scale;
        let causal = 1i32;

        let q_tiles = (b + 15) / 16;
        let bytes = b * n_heads * head_dim * 8 + l * n_kv_heads * head_dim * 8;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "attention",
            "attention_dflash_wmma_causal_f32",
            bytes,
        );
        let result = self.launch_kernargs(
            "attention_dflash_wmma_f32",
            [n_heads as u32, q_tiles as u32, 1],
            [32, 1, 1],
            shared_mem,
            &kernargs![
                ptr qp, ptr kp, ptr vp, ptr op,
                i32 bi, i32 li, i32 nh, i32 nkv, i32 hd, f32 sc, i32 causal
            ],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// [`Self::attention_dflash_wmma_causal_f32`] over HEAD-MAJOR K/V
    /// (`[n_kv_heads][l][head_dim]`, the layout `qsa_gather_kv*` produces) with
    /// the queries at key positions `q_off .. q_off + b` (a prefill chunk that
    /// does not start at 0). Built from the same kernel source by text
    /// substitution, like the KVarN bit-width variants, so the shared kernel and
    /// its callers are untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_dflash_wmma_causal_hm(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_off: usize,
        // QSA block selection: (per-row bitmask `[b][words]`, words, block ratio).
        // A key in a full block the row did not select is masked; the row's
        // open tail (past its last full block) is always admitted.
        sel: Option<(&GpuTensor, usize, usize)>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(head_dim % 16 == 0 && head_dim <= 256 && n_heads % n_kv_heads == 0);
        assert!(
            q_off + b <= l,
            "attention_dflash_wmma_causal_hm: queries past the keys"
        );
        const NAME: &str = "attention_dflash_wmma_f32_hm";
        if !self.functions.contains_key(NAME) {
            let mut src = kernels::ATTENTION_DFLASH_WMMA_SRC.to_string();
            for (from, to) in [
                ("void attention_dflash_wmma_f32(", "void attention_dflash_wmma_f32_hm("),
                (
                    "    int is_causal\n) {",
                    "    int is_causal, int q_off,\n    const unsigned int* __restrict__ selmask, int mask_words, int ratio\n) {",
                ),
                (
                    "(k + my_k * kv_stride + kv_head * head_dim)",
                    "(k + ((long long)kv_head * L + my_k) * head_dim)",
                ),
                (
                    "(v + my_k * kv_stride + kv_head * head_dim)",
                    "(v + ((long long)kv_head * L + my_k) * head_dim)",
                ),
                (
                    "if (is_causal && kt_start >= q_start + 16) continue;",
                    "if (is_causal && kt_start >= q_start + q_off + 16) continue;\n\
        if (selmask) {\n\
            bool any_ = false;\n\
            const int qr_ = q_start + (tid & 15);\n\
            if (qr_ < B) {\n\
                const int pos_ = qr_ + q_off;\n\
                const int nb_ = (pos_ + 1) / ratio;\n\
                for (int kk = 0; kk < 16 && !any_; kk += ratio) {\n\
                    const int kp_ = kt_start + kk;\n\
                    if (kp_ > pos_ || kp_ >= L) break;\n\
                    const int blk_ = kp_ / ratio;\n\
                    any_ = blk_ >= nb_ || ((selmask[(long long)qr_ * mask_words + (blk_ >> 5)] >> (blk_ & 31)) & 1u);\n\
                }\n\
            }\n\
            if (!__any(any_)) continue;\n\
        }",
                ),
                // A selection mask can leave a row with no admitted key in its
                // first tiles: keep alpha = 1 / p = 0 until it sees one
                // (exp(-inf - -inf) is NaN). Causal-only rows never hit this.
                (
                    "float alpha = expf(m_old - m_new);",
                    "float alpha = (m_new == -INFINITY) ? 1.0f : expf(m_old - m_new);",
                ),
                (
                    "float e = expf(s_row[j] - m_new);",
                    "float e = (m_new == -INFINITY) ? 0.0f : expf(s_row[j] - m_new);",
                ),
                (
                    "if (is_causal && (kt_start + s_col > q_start + s_row)) s_val = -INFINITY;",
                    "if (is_causal && (kt_start + s_col > q_start + s_row + q_off)) s_val = -INFINITY;\n\
            if (selmask && q_start + s_row < B) {\n\
                const int kp_ = kt_start + s_col;\n\
                const int nb_ = (q_start + s_row + q_off + 1) / ratio;\n\
                const int blk_ = kp_ / ratio;\n\
                if (blk_ < nb_ && !((selmask[(long long)(q_start + s_row) * mask_words + (blk_ >> 5)] >> (blk_ & 31)) & 1u)) s_val = -INFINITY;\n\
            }",
                ),
            ] {
                assert_eq!(src.matches(from).count(), 1, "dflash_wmma hm variant: {from:?}");
                src = src.replace(from, to);
            }
            self.ensure_kernel(NAME, &src, NAME)?;
        }
        let lds_f32 = 3 * 16 * head_dim + 16 * 16 + 16 * 3;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        self.launch_kernargs(
            NAME,
            [n_heads as u32, b.div_ceil(16) as u32, 1],
            [32, 1, 1],
            (lds_f32 * 4) as u32,
            &kernargs![
                ptr q.buf.as_ptr(), ptr k.buf.as_ptr(), ptr v.buf.as_ptr(), ptr out.buf.as_ptr(),
                i32 b as i32, i32 l as i32, i32 n_heads as i32, i32 n_kv_heads as i32,
                i32 head_dim as i32, f32 scale, i32 1, i32 q_off as i32,
                ptr sel.map_or(std::ptr::null_mut(), |(m, _, _)| m.buf.as_ptr()),
                i32 sel.map_or(0, |(_, w, _)| w) as i32,
                i32 sel.map_or(1, |(_, _, r)| r) as i32
            ],
        )
    }
    /// qwen4_exp QSA causal prefill attention (`attention_qsa_prefill_wmma.hip`):
    /// `v` (f32 `[n_kv][l][256]`) as f16 in 16-key dim-major tiles, the V
    /// operand of [`Self::attention_qsa_prefill_wmma`]: `v16` holds
    /// `n_kv * ceil(l / 16) * 16 * 256` halves.
    pub fn qsa_v_tiles_f16(
        &mut self,
        v: &GpuTensor,
        v16: &GpuTensor,
        n_kv_heads: usize,
        l: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "attention_qsa_prefill_wmma",
            kernels::ATTENTION_QSA_PREFILL_WMMA_SRC,
            "qsa_v_tiles_f16",
        )?;
        let groups = n_kv_heads * l.div_ceil(16) * 256;
        assert!(v16.byte_size() >= groups * 32 && v.byte_size() >= n_kv_heads * l * 256 * 4);
        self.launch_kernargs(
            "qsa_v_tiles_f16",
            [groups.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr v.buf.as_ptr(), ptr v16.buf.as_ptr(), i32 n_kv_heads as i32, i32 l as i32],
        )
    }

    /// `b` query rows at positions `q_off..`, over `l` keys: `k16` f16
    /// head-major, `v16` from [`Self::qsa_v_tiles_f16`], with an optional
    /// per-row block-selection bitmask `(mask, words, ratio)`. head_dim 256,
    /// gfx11.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_qsa_prefill_wmma(
        &mut self,
        q: &GpuTensor,
        k16: &GpuTensor,
        v16: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        q_off: usize,
        sel: Option<(&GpuTensor, usize, usize)>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(n_heads % n_kv_heads == 0 && q_off + b <= l);
        self.ensure_kernel(
            "attention_qsa_prefill_wmma",
            kernels::ATTENTION_QSA_PREFILL_WMMA_SRC,
            "attention_qsa_prefill_wmma",
        )?;
        let scale = 1.0f32 / 16.0; // 1 / sqrt(256)
                                   // 8 heads a KV head under a ratio-4 mask: the row-sparse kernel walks
                                   // only the blocks a row selects (the 16-row kernel goes nearly dense
                                   // past a few thousand tokens). HIPFIRE_QSA_PREFILL_DENSE=1 keeps the
                                   // 16-row kernel, for A/B and parity checks.
        let group = n_heads / n_kv_heads;
        // At 12 heads a KV head, 4 of the 16 WMMA rows idle: the 16-row
        // kernel stays faster up to a ~4K prefix (2714 keys: 5.2 vs 6.7 ms;
        // 4096: 11.1 vs 11.9; 6144: 12.2 vs 8.1, gfx1151).
        let sparse = (group == 8 || (group == 12 && l > 4096))
            && sel.is_some_and(|(_, _, r)| r == 4)
            && std::env::var("HIPFIRE_QSA_PREFILL_DENSE").as_deref() != Ok("1");
        let (name, grid) = if sparse && group == 8 {
            (
                "attention_qsa_prefill_sparse",
                [n_kv_heads as u32, b.div_ceil(8) as u32, 1],
            )
        } else if sparse {
            (
                "attention_qsa_prefill_sparse12",
                [n_kv_heads as u32, b.div_ceil(4) as u32, 1],
            )
        } else {
            (
                "attention_qsa_prefill_wmma",
                [n_heads as u32, b.div_ceil(64) as u32, 1],
            )
        };
        if sparse {
            self.ensure_kernel(
                "attention_qsa_prefill_wmma",
                kernels::ATTENTION_QSA_PREFILL_WMMA_SRC,
                name,
            )?;
        }
        self.launch_kernargs(
            name,
            grid,
            [128, 1, 1],
            0,
            &kernargs![
                ptr q.buf.as_ptr(), ptr k16.buf.as_ptr(), ptr v16.buf.as_ptr(), ptr out.buf.as_ptr(),
                i32 b as i32, i32 l as i32, i32 n_heads as i32, i32 n_kv_heads as i32, f32 scale,
                i32 q_off as i32,
                ptr sel.map_or(std::ptr::null_mut(), |(m, _, _)| m.buf.as_ptr()),
                i32 sel.map_or(0, |(_, w, _)| w) as i32,
                i32 sel.map_or(1, |(_, _, r)| r) as i32
            ],
        )
    }

    /// One query per head over `n_slots` gathered slots (slot-major f32,
    /// head-major over KV heads, head_dim 256), split over up to 32 slices per
    /// head plus a merge (`attention_slots_splitk.hip`). `part` holds
    /// `n_heads * 32 * 258` floats. The [`Self::attention_cold_slots`] layout-0
    /// case without the tier-merge outputs.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_slots_splitk(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        out: &GpuTensor,
        part: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        n_slots: usize,
        scale: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(n_slots > 0 && n_heads % n_kv_heads == 0);
        let per_split = n_slots.div_ceil(32).max(32);
        let n_split = n_slots.div_ceil(per_split);
        self.ensure_kernel(
            "attention_slots_splitk",
            kernels::ATTENTION_SLOTS_SPLITK_SRC,
            "attention_slots_split",
        )?;
        self.ensure_kernel(
            "attention_slots_splitk",
            kernels::ATTENTION_SLOTS_SPLITK_SRC,
            "attention_slots_merge",
        )?;
        self.launch_kernargs(
            "attention_slots_split",
            [n_heads as u32, n_split as u32, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr q.buf.as_ptr(), ptr k.buf.as_ptr(), ptr v.buf.as_ptr(),
                       ptr part.buf.as_ptr(), i32 n_heads as i32, i32 n_kv_heads as i32,
                       i32 n_slots as i32, i32 per_split as i32, f32 scale],
        )?;
        self.launch_kernargs(
            "attention_slots_merge",
            [n_heads as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr part.buf.as_ptr(), ptr out.buf.as_ptr(), i32 n_split as i32],
        )
    }

    /// [`Self::attention_slots_splitk`] for `rows` causal queries over ONE
    /// shared gather of `slot_stride` slots (a speculative verify): row `t`
    /// attends slots `[0, n_vis0 + t)`, restricted by `sel` (bitmask, words,
    /// ratio) as `attention_qsa_prefill_wmma` restricts it. `q`/`out` are `[rows][n_heads * 256]`;
    /// `part` holds `rows * n_heads * 32 * 258` floats.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_slots_splitk_rows(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        out: &GpuTensor,
        part: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        slot_stride: usize,
        n_vis0: usize,
        rows: usize,
        scale: f32,
        sel: Option<(&GpuTensor, usize, usize)>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(n_vis0 > 0 && n_vis0 + rows - 1 <= slot_stride && n_heads % n_kv_heads == 0);
        let per_split = slot_stride.div_ceil(32).max(32);
        let n_split = slot_stride.div_ceil(per_split);
        for k in ["attention_slots_split_rows", "attention_slots_merge_rows"] {
            self.ensure_kernel(
                "attention_slots_splitk",
                kernels::ATTENTION_SLOTS_SPLITK_SRC,
                k,
            )?;
        }
        self.launch_kernargs(
            "attention_slots_split_rows",
            [n_heads as u32, n_split as u32, rows as u32],
            [32, 1, 1],
            0,
            &kernargs![ptr q.buf.as_ptr(), ptr k.buf.as_ptr(), ptr v.buf.as_ptr(),
                       ptr part.buf.as_ptr(), i32 n_heads as i32, i32 n_kv_heads as i32,
                       i32 slot_stride as i32, i32 n_vis0 as i32, i32 per_split as i32, f32 scale,
                       ptr sel.map_or(std::ptr::null_mut(), |(m, _, _)| m.buf.as_ptr()),
                       i32 sel.map_or(0, |(_, w, _)| w) as i32,
                       i32 sel.map_or(1, |(_, _, r)| r) as i32],
        )?;
        self.launch_kernargs(
            "attention_slots_merge_rows",
            [n_heads as u32, rows as u32, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr part.buf.as_ptr(), ptr out.buf.as_ptr(), i32 n_split as i32],
        )
    }

    /// BF16-compute causal prefill parity primitive. This mirrors the dtype
    /// boundaries of PyTorch ROCm SDPA while keeping Hipfire's generic F32
    /// tensor ABI. It is deliberately not selected by architecture dispatch;
    /// callers must establish real-model numerical evidence first.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_dflash_wmma_bf16_causal_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        query_position_base: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(q.dtype, DType::F32, "BF16 attention Q must use the F32 ABI");
        assert_eq!(k.dtype, DType::F32, "BF16 attention K must use the F32 ABI");
        assert_eq!(v.dtype, DType::F32, "BF16 attention V must use the F32 ABI");
        assert_eq!(out.dtype, DType::F32, "BF16 attention output must be F32");
        assert!(b > 0 && l > 0 && n_heads > 0 && n_kv_heads > 0);
        assert!(
            head_dim % 16 == 0 && head_dim <= 256,
            "attention_dflash_wmma_bf16_causal_f32: head_dim={head_dim} must be a multiple of 16 and <= 256",
        );
        assert!(
            n_heads % n_kv_heads == 0,
            "attention_dflash_wmma_bf16_causal_f32: n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}",
        );
        assert!(
            self.arch_caps.has_wmma_w32(),
            "attention_dflash_wmma_bf16_causal_f32 requires wave32 BF16 WMMA; arch={}",
            self.arch,
        );
        self.ensure_kernel(
            "attention_dflash_wmma_bf16_causal_f32",
            kernels::ATTENTION_DFLASH_WMMA_BF16_SRC,
            "attention_dflash_wmma_bf16_causal_f32",
        )?;

        let shared_f32 = 3 * 16 * head_dim + 16 * 16 + 16 * 3;
        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let vp = v.buf.as_ptr();
        let op = out.buf.as_ptr();
        let bi = b as i32;
        let li = l as i32;
        let nh = n_heads as i32;
        let nkv = n_kv_heads as i32;
        let hd = head_dim as i32;
        let qbase = query_position_base as i32;
        let kv_layout = 0i32;
        let kv_window = 0i32;
        let kv_batch = 0i32;
        self.launch_kernargs(
            "attention_dflash_wmma_bf16_causal_f32",
            [n_heads as u32, b.div_ceil(16) as u32, 1],
            [32, 1, 1],
            (shared_f32 * std::mem::size_of::<f32>()) as u32,
            &kernargs![
                ptr qp, ptr kp, ptr vp, ptr op,
                i32 bi, i32 li, i32 nh, i32 nkv, i32 hd, f32 scale,
                i32 qbase, i32 kv_layout, i32 kv_window, i32 kv_batch
            ],
        )
    }

    /// FlashAttention-style WMMA with M=32 query tile (vs M=16 in
    /// `attention_dflash_wmma_f32`). Two waves per block; doubles the
    /// queries served per K-tile load, halving global-memory K
    /// traffic at vision-encoder shapes (large B, large L, head_dim ≤
    /// 128). Same head_dim ≤ 128 ceiling here — LDS budget is
    /// `(2*32 + 16) * head_dim + 32*16 + 96` f32 slots = 43 KB at
    /// hd=128, which is the largest tile that fits the 64 KB RDNA3
    /// wave32 SLM cap with full Q_lds + O_lds + V_lds.
    ///
    /// Caller responsibility: dispatch this when `B >= 32` AND
    /// `head_dim ≤ 128`; fall back to the M=16 variant or the scalar
    /// `attention_dflash_f32` otherwise.
    pub fn attention_dflash_wmma_m32_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            head_dim % 16 == 0,
            "attention_dflash_wmma_m32_f32: head_dim={head_dim} must be a multiple of 16",
        );
        assert!(
            head_dim <= 128,
            "attention_dflash_wmma_m32_f32: head_dim={head_dim} exceeds the 128 cap — \
             LDS budget at head_dim=160 is 53.4 KB and at head_dim=256 is 84 KB which \
             exceeds the 64 KB RDNA3 wave32 limit. Fall back to attention_dflash_wmma_f32 \
             (M=16) for larger head_dim.",
        );
        assert!(b > 0 && l > 0 && n_heads > 0 && n_kv_heads > 0);
        assert!(
            n_heads % n_kv_heads == 0,
            "attention_dflash_wmma_m32_f32: n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}",
        );
        self.ensure_kernel(
            "attention_dflash_wmma_m32_f32",
            kernels::ATTENTION_DFLASH_WMMA_M32_SRC,
            "attention_dflash_wmma_m32_f32",
        )?;
        let func = &self.functions["attention_dflash_wmma_m32_f32"];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        // LDS layout (in f32 slots):
        //   Q_lds[32 * head_dim] + V_lds[16 * head_dim] + O_lds[32 * head_dim]
        //   + S_lds[32 * 16]
        //   + m_lds[32] + l_lds[32] + alpha_lds[32]
        let lds_f32 = (2 * 32 + 16) * head_dim + 32 * 16 + 32 * 3;
        let shared_mem = (lds_f32 * 4) as u32;

        let mut qp = q.buf.as_ptr();
        let mut kp = k.buf.as_ptr();
        let mut vp = v.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut bi = b as i32;
        let mut li = l as i32;
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];

        let q_tiles = (b + 31) / 32;
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, q_tiles as u32, 1],
                [64, 1, 1], // 2 waves
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// FlashAttention-style WMMA with M=32 query tile and **N=64 K-tile
    /// width** (vs N=16 in `attention_dflash_wmma_m32_f32`). Q lives in
    /// registers across all K-tiles within a block; phase C fuses the
    /// alpha-scale of O with the SV epilogue.
    ///
    /// Targets the vision-encoder regime (large B, large L,
    /// head_dim ≤ 128) where rocprof shows the M=32 baseline is
    /// per-tile-fixed-cost bound (1220 K-tile visits at N=16 → 305 at
    /// N=64 means 4× fewer syncs / softmax passes / O-scaling passes).
    ///
    /// LDS at hd=128: V_lds[64*128] + O_lds[32*128] + S_lds[32*64] +
    /// scalars = 57.7 KB (under 64 KB RDNA3 wave32 cap). VGPR per lane
    /// ≈ 130 (Q_frags + s_acc + scratch).
    ///
    /// Caller responsibility: dispatch when `head_dim % 32 == 0`,
    /// `head_dim ≤ 128`. Falls back to M=32 or M=16 otherwise.
    pub fn attention_dflash_wmma_n64_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            head_dim == 128,
            "attention_dflash_wmma_n64_f32: head_dim={head_dim} but this kernel is \
             hard-coded to head_dim==128. The dc loop is fully unrolled with d_chunks=8 \
             so Q_frags[] gets register-promoted instead of spilled to scratch — making \
             it variable would re-introduce the 544 B/lane private segment that defeats \
             the Q-in-registers optimization (the v1 attempt regressed +19%). Fall back \
             to attention_dflash_wmma_m32_f32 (head_dim <= 128) or attention_dflash_wmma_f32 \
             (head_dim <= 256) for other head dims.",
        );
        assert!(b > 0 && l > 0 && n_heads > 0 && n_kv_heads > 0);
        assert!(
            n_heads % n_kv_heads == 0,
            "attention_dflash_wmma_n64_f32: n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}",
        );
        self.ensure_kernel(
            "attention_dflash_wmma_n64_f32",
            kernels::ATTENTION_DFLASH_WMMA_N64_SRC,
            "attention_dflash_wmma_n64_f32",
        )?;
        let func = &self.functions["attention_dflash_wmma_n64_f32"];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        // LDS layout (in f32 slots):
        //   V_lds[64 * head_dim] + O_lds[32 * head_dim]
        //   + S_lds[32 * 64]
        //   + m_lds[32] + l_lds[32] + alpha_lds[32]
        let lds_f32 = (64 + 32) * head_dim + 32 * 64 + 32 * 3;
        let shared_mem = (lds_f32 * 4) as u32;

        let mut qp = q.buf.as_ptr();
        let mut kp = k.buf.as_ptr();
        let mut vp = v.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut bi = b as i32;
        let mut li = l as i32;
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];

        let q_tiles = (b + 31) / 32;
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, q_tiles as u32, 1],
                [64, 1, 1], // 2 waves
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// FlashAttention-style WMMA, M=32 query tile and N=64 K-tile,
    /// with **K and V already stored as f16 in DRAM** (Q and output
    /// stay f32). Halves the attention kernel's DRAM traffic for K and
    /// V — the dominant cost on memory-bound vision-encoder shapes.
    /// Caller must cast K and V to f16 once (via `cast_f32_to_f16`)
    /// before invoking this kernel.
    ///
    /// Same head_dim==128 restriction as `attention_dflash_wmma_n64_f32`
    /// (Q_frags register-promotion requires the dc loop fully unrolled).
    pub fn attention_dflash_wmma_n64_f16kv_f32(
        &mut self,
        q: &GpuTensor,
        k_f16: &GpuTensor,
        v_f16: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            q.dtype,
            DType::F32,
            "attention_dflash_wmma_n64_f16kv_f32: q must be F32"
        );
        assert_eq!(
            k_f16.dtype,
            DType::F16,
            "attention_dflash_wmma_n64_f16kv_f32: k must be F16"
        );
        assert_eq!(
            v_f16.dtype,
            DType::F16,
            "attention_dflash_wmma_n64_f16kv_f32: v must be F16"
        );
        assert_eq!(
            out.dtype,
            DType::F32,
            "attention_dflash_wmma_n64_f16kv_f32: out must be F32"
        );
        assert!(
            head_dim == 128,
            "attention_dflash_wmma_n64_f16kv_f32: head_dim={head_dim} but this kernel is \
             hard-coded to head_dim==128 (same constraint as the f32-K/V sibling — the dc \
             loop is fully unrolled with d_chunks=8 so Q_frags register-promotes).",
        );
        assert!(b > 0 && l > 0 && n_heads > 0 && n_kv_heads > 0);
        assert!(
            n_heads % n_kv_heads == 0,
            "attention_dflash_wmma_n64_f16kv_f32: n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}",
        );
        self.ensure_kernel(
            "attention_dflash_wmma_n64_f16kv_f32",
            kernels::ATTENTION_DFLASH_WMMA_N64_F16KV_SRC,
            "attention_dflash_wmma_n64_f16kv_f32",
        )?;
        let func = &self.functions["attention_dflash_wmma_n64_f16kv_f32"];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        // LDS layout same as the f32-K/V sibling: V_lds stays f32 so
        // phase C is byte-identical between the two kernels.
        let lds_f32 = (64 + 32) * head_dim + 32 * 64 + 32 * 3;
        let shared_mem = (lds_f32 * 4) as u32;

        let mut qp = q.buf.as_ptr();
        let mut kp = k_f16.buf.as_ptr();
        let mut vp = v_f16.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut bi = b as i32;
        let mut li = l as i32;
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];

        let q_tiles = (b + 31) / 32;
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, q_tiles as u32, 1],
                [64, 1, 1], // 2 waves
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// FlashAttention WMMA, M=32 query tile and **N=128 K-tile**, K and
    /// V f16 in DRAM, V_lds and S_lds in f16. Same shape as
    /// `attention_dflash_wmma_n64_f16kv_f32` but twice the K-tile width.
    /// Halves outer-loop iterations → halves __syncthreads / softmax /
    /// alpha-scale overhead per attention call.
    ///
    /// LDS at hd=128 ≈ 56.4 KB: V_lds[128*128] f16 (32 KB) +
    /// O_lds[32*128] f32 (16 KB) + S_lds[32*128] f16 (8 KB) + scalars.
    pub fn attention_dflash_wmma_n128_f16kv_f32(
        &mut self,
        q: &GpuTensor,
        k_f16: &GpuTensor,
        v_f16: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            q.dtype,
            DType::F32,
            "attention_dflash_wmma_n128_f16kv_f32: q must be F32"
        );
        assert_eq!(
            k_f16.dtype,
            DType::F16,
            "attention_dflash_wmma_n128_f16kv_f32: k must be F16"
        );
        assert_eq!(
            v_f16.dtype,
            DType::F16,
            "attention_dflash_wmma_n128_f16kv_f32: v must be F16"
        );
        assert_eq!(
            out.dtype,
            DType::F32,
            "attention_dflash_wmma_n128_f16kv_f32: out must be F32"
        );
        assert!(
            head_dim == 128,
            "attention_dflash_wmma_n128_f16kv_f32: head_dim={head_dim} but this kernel is \
             hard-coded to head_dim==128 (d_chunks=8 unroll for register-promoted Q_frags).",
        );
        assert!(b > 0 && l > 0 && n_heads > 0 && n_kv_heads > 0);
        assert!(
            n_heads % n_kv_heads == 0,
            "attention_dflash_wmma_n128_f16kv_f32: n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}",
        );
        self.ensure_kernel(
            "attention_dflash_wmma_n128_f16kv_f32",
            kernels::ATTENTION_DFLASH_WMMA_N128_F16KV_SRC,
            "attention_dflash_wmma_n128_f16kv_f32",
        )?;
        let func = &self.functions["attention_dflash_wmma_n128_f16kv_f32"];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        // LDS layout (in f32-equivalent slots — V_lds and S_lds are f16
        // so they take half the slot count of their nominal element
        // count):
        //   V_lds[128 * head_dim] f16     = 128 * head_dim / 2 f32 slots
        //   O_lds[32  * head_dim] f32     =  32 * head_dim     f32 slots
        //   S_lds[32  * 128]      f16     =  32 * 128 / 2      f32 slots
        //   m_lds + l_lds + alpha_lds     =  96                f32 slots
        let lds_f32 = (128 * head_dim) / 2 + 32 * head_dim + (32 * 128) / 2 + 32 * 3;
        let shared_mem = (lds_f32 * 4) as u32;

        let mut qp = q.buf.as_ptr();
        let mut kp = k_f16.buf.as_ptr();
        let mut vp = v_f16.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut bi = b as i32;
        let mut li = l as i32;
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];

        let q_tiles = (b + 31) / 32;
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, q_tiles as u32, 1],
                [64, 1, 1], // 2 waves
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// FlashAttention WMMA, **M=64** query tile + N=128 K-tile, K/V f16
    /// in DRAM, V_lds and S_lds in f16, **O register-resident**.
    /// 4-wave block (128 threads). Halves the query-block count vs
    /// M=32, which halves K and V DRAM traffic per attention call —
    /// the dominant cost on this DRAM-bound workload.
    ///
    /// LDS at hd=128 ≈ 48.8 KB: V_lds[128*128] f16 + S_lds[64*128] f16
    /// + scalars. No O_lds — O lives in per-lane register arrays
    /// (8 float8_t = 64 VGPRs/lane in WMMA frag_c layout).
    pub fn attention_dflash_wmma_m64_n128_f16kv_f32(
        &mut self,
        q: &GpuTensor,
        k_f16: &GpuTensor,
        v_f16: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            q.dtype,
            DType::F32,
            "attention_dflash_wmma_m64_n128_f16kv_f32: q must be F32"
        );
        assert_eq!(
            k_f16.dtype,
            DType::F16,
            "attention_dflash_wmma_m64_n128_f16kv_f32: k must be F16"
        );
        assert_eq!(
            v_f16.dtype,
            DType::F16,
            "attention_dflash_wmma_m64_n128_f16kv_f32: v must be F16"
        );
        assert_eq!(
            out.dtype,
            DType::F32,
            "attention_dflash_wmma_m64_n128_f16kv_f32: out must be F32"
        );
        assert!(
            head_dim == 128,
            "attention_dflash_wmma_m64_n128_f16kv_f32: head_dim={head_dim} but this kernel is \
             hard-coded to head_dim==128 (d_chunks=8 unroll, O_frags[8] register array).",
        );
        assert!(b > 0 && l > 0 && n_heads > 0 && n_kv_heads > 0);
        assert!(
            n_heads % n_kv_heads == 0,
            "attention_dflash_wmma_m64_n128_f16kv_f32: n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}",
        );
        self.ensure_kernel(
            "attention_dflash_wmma_m64_n128_f16kv_f32",
            kernels::ATTENTION_DFLASH_WMMA_M64_N128_F16KV_SRC,
            "attention_dflash_wmma_m64_n128_f16kv_f32",
        )?;
        let func = &self.functions["attention_dflash_wmma_m64_n128_f16kv_f32"];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        // LDS layout (in f32-equivalent slots; V_lds and S_lds are f16
        // so they take half their nominal element count):
        //   V_lds[128 * head_dim]  f16   = 128 * head_dim / 2 f32 slots
        //   S_lds[64  * 128]       f16   =  64 * 128 / 2      f32 slots
        //   m + l + alpha (64 each)      = 192                f32 slots
        let lds_f32 = (128 * head_dim) / 2 + (64 * 128) / 2 + 64 * 3;
        let shared_mem = (lds_f32 * 4) as u32;

        let mut qp = q.buf.as_ptr();
        let mut kp = k_f16.buf.as_ptr();
        let mut vp = v_f16.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut bi = b as i32;
        let mut li = l as i32;
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];

        let q_tiles = (b + 63) / 64;
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, q_tiles as u32, 1],
                [128, 1, 1], // 4 waves
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// V3 of `attention_dflash_wmma_m64_n128_f16kv_f32`. Same shape
    /// as v2 (M=64, N=128, 4-wave block, f16 K/V, O in registers,
    /// padded S_lds, cooperative softmax) but with phase C reordered
    /// to outer c / inner dc so each `a_reg_sm` row chunk is read
    /// once per c instead of once per (dc, c). 8× reduction in phase
    /// C S_lds reads.
    pub fn attention_dflash_wmma_m64_n128_f16kv_v3_f32(
        &mut self,
        q: &GpuTensor,
        k_f16: &GpuTensor,
        v_f16: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            q.dtype,
            DType::F32,
            "attention_dflash_wmma_m64_n128_f16kv_v3_f32: q must be F32"
        );
        assert_eq!(
            k_f16.dtype,
            DType::F16,
            "attention_dflash_wmma_m64_n128_f16kv_v3_f32: k must be F16"
        );
        assert_eq!(
            v_f16.dtype,
            DType::F16,
            "attention_dflash_wmma_m64_n128_f16kv_v3_f32: v must be F16"
        );
        assert_eq!(
            out.dtype,
            DType::F32,
            "attention_dflash_wmma_m64_n128_f16kv_v3_f32: out must be F32"
        );
        assert!(
            head_dim == 128,
            "attention_dflash_wmma_m64_n128_f16kv_v3_f32: head_dim={head_dim} but this kernel is \
             hard-coded to head_dim==128.",
        );
        assert!(b > 0 && l > 0 && n_heads > 0 && n_kv_heads > 0);
        assert!(
            n_heads % n_kv_heads == 0,
            "attention_dflash_wmma_m64_n128_f16kv_v3_f32: n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}",
        );
        self.ensure_kernel(
            "attention_dflash_wmma_m64_n128_f16kv_v3_f32",
            kernels::ATTENTION_DFLASH_WMMA_M64_N128_F16KV_V3_SRC,
            "attention_dflash_wmma_m64_n128_f16kv_v3_f32",
        )?;
        let func = &self.functions["attention_dflash_wmma_m64_n128_f16kv_v3_f32"];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        // Same LDS layout as v2 (padded S_lds stride 130).
        let lds_f32 = (128 * head_dim) / 2 + (64 * 130) / 2 + 64 * 3;
        let shared_mem = (lds_f32 * 4) as u32;

        let mut qp = q.buf.as_ptr();
        let mut kp = k_f16.buf.as_ptr();
        let mut vp = v_f16.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut bi = b as i32;
        let mut li = l as i32;
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];

        let q_tiles = (b + 63) / 64;
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, q_tiles as u32, 1],
                [128, 1, 1],
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Causal variant of `attention_dflash_wmma_m64_n128_f16kv_v3_f32`.
    /// Same tile shape (M=64, N=128, f16 K/V, 4-wave block, padded S_lds,
    /// cooperative softmax, phase C hoisted) but applies a causal mask
    /// during Phase A: S[q, k] = -inf when k > q. Tiles where all keys
    /// are in the future (kt_start >= q_start + m_tile) are skipped
    /// entirely.
    ///
    /// Intended for text-decoder prefill (causal self-attention with GQA).
    pub fn attention_dflash_wmma_m64_n128_f16kv_v3_causal_f32(
        &mut self,
        q: &GpuTensor,
        k_f16: &GpuTensor,
        v_f16: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (kernel_module, kernel_src) = if self.arch_caps.has_wmma_w32_gfx12() {
            (
                "attention_dflash_wmma_m64_n128_f16kv_v3_causal_f32_rdna4",
                kernels::ATTENTION_DFLASH_WMMA_M64_N128_F16KV_V3_CAUSAL_GFX12_SRC,
            )
        } else if self.arch_caps.has_wmma_w32() {
            (
                "attention_dflash_wmma_m64_n128_f16kv_v3_causal_f32_rdna3",
                kernels::ATTENTION_DFLASH_WMMA_M64_N128_F16KV_V3_CAUSAL_SRC,
            )
        } else {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "attention_dflash_wmma_m64_n128_f16kv_v3_causal_f32 requires wave32 WMMA; \
                     arch={} has neither gfx11 has_wmma_w32 nor gfx12 has_wmma_w32_gfx12. \
                     Use attention_causal_batched for this arch.",
                    self.arch
                ),
            ));
        };
        assert_eq!(
            q.dtype,
            DType::F32,
            "attention_dflash_wmma_m64_n128_f16kv_v3_causal_f32: q must be F32"
        );
        assert_eq!(
            k_f16.dtype,
            DType::F16,
            "attention_dflash_wmma_m64_n128_f16kv_v3_causal_f32: k must be F16"
        );
        assert_eq!(
            v_f16.dtype,
            DType::F16,
            "attention_dflash_wmma_m64_n128_f16kv_v3_causal_f32: v must be F16"
        );
        assert_eq!(
            out.dtype,
            DType::F32,
            "attention_dflash_wmma_m64_n128_f16kv_v3_causal_f32: out must be F32"
        );
        assert!(
            head_dim == 128,
            "attention_dflash_wmma_m64_n128_f16kv_v3_causal_f32: head_dim={head_dim} but this kernel is \
             hard-coded to head_dim==128.",
        );
        assert!(b > 0 && l > 0 && n_heads > 0 && n_kv_heads > 0);
        assert!(
            n_heads % n_kv_heads == 0,
            "attention_dflash_wmma_m64_n128_f16kv_v3_causal_f32: n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}",
        );
        self.ensure_kernel(
            kernel_module,
            kernel_src,
            "attention_dflash_wmma_m64_n128_f16kv_v3_causal_f32",
        )?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let lds_f32 = (128 * head_dim) / 2 + (64 * 130) / 2 + 64 * 3;
        let shared_mem = (lds_f32 * 4) as u32;

        let qp = q.buf.as_ptr();
        let kp = k_f16.buf.as_ptr();
        let vp = v_f16.buf.as_ptr();
        let op = out.buf.as_ptr();
        let bi = b as i32;
        let li = l as i32;
        let nh = n_heads as i32;
        let nkv = n_kv_heads as i32;
        let hd = head_dim as i32;
        let sc = scale;
        let causal = 1i32;

        let q_tiles = (b + 63) / 64;
        let bytes = b * n_heads * head_dim * 8 + l * n_kv_heads * head_dim * 4;
        let timer = crate::profile::begin_timer(
            &self.hip,
            "attention",
            "attention_dflash_wmma_m64_n128_f16kv_v3_causal_f32",
            bytes,
        );
        let result = self.launch_kernargs(
            "attention_dflash_wmma_m64_n128_f16kv_v3_causal_f32",
            [n_heads as u32, q_tiles as u32, 1],
            [128, 1, 1],
            shared_mem,
            &kernargs![
                ptr qp, ptr kp, ptr vp, ptr op,
                i32 bi, i32 li, i32 nh, i32 nkv, i32 hd, f32 sc, i32 causal
            ],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// V2 of `attention_dflash_wmma_m64_n128_f16kv_f32`. Same shape
    /// (M=64, N=128, 4-wave block, f16 K/V, O in registers) but adds
    /// (a) S_lds row stride 130 (was 128) to break a 16-way LDS bank
    /// conflict in phase C's S_lds reads, and (b) cooperative wave-32
    /// softmax via __shfl_xor butterfly.
    pub fn attention_dflash_wmma_m64_n128_f16kv_v2_f32(
        &mut self,
        q: &GpuTensor,
        k_f16: &GpuTensor,
        v_f16: &GpuTensor,
        out: &GpuTensor,
        b: usize,
        l: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert_eq!(
            q.dtype,
            DType::F32,
            "attention_dflash_wmma_m64_n128_f16kv_v2_f32: q must be F32"
        );
        assert_eq!(
            k_f16.dtype,
            DType::F16,
            "attention_dflash_wmma_m64_n128_f16kv_v2_f32: k must be F16"
        );
        assert_eq!(
            v_f16.dtype,
            DType::F16,
            "attention_dflash_wmma_m64_n128_f16kv_v2_f32: v must be F16"
        );
        assert_eq!(
            out.dtype,
            DType::F32,
            "attention_dflash_wmma_m64_n128_f16kv_v2_f32: out must be F32"
        );
        assert!(
            head_dim == 128,
            "attention_dflash_wmma_m64_n128_f16kv_v2_f32: head_dim={head_dim} but this kernel is \
             hard-coded to head_dim==128 (d_chunks=8 unroll, O_frags[8] register array).",
        );
        assert!(b > 0 && l > 0 && n_heads > 0 && n_kv_heads > 0);
        assert!(
            n_heads % n_kv_heads == 0,
            "attention_dflash_wmma_m64_n128_f16kv_v2_f32: n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}",
        );
        self.ensure_kernel(
            "attention_dflash_wmma_m64_n128_f16kv_v2_f32",
            kernels::ATTENTION_DFLASH_WMMA_M64_N128_F16KV_V2_SRC,
            "attention_dflash_wmma_m64_n128_f16kv_v2_f32",
        )?;
        let func = &self.functions["attention_dflash_wmma_m64_n128_f16kv_v2_f32"];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        // LDS layout (f32-equivalent slots):
        //   V_lds[128 * head_dim] f16  = 128 * head_dim / 2 f32 slots
        //   S_lds[64  * 130]      f16  = 64 * 130 / 2       f32 slots (padded stride)
        //   m + l + alpha (64 each f32) = 192               f32 slots
        let lds_f32 = (128 * head_dim) / 2 + (64 * 130) / 2 + 64 * 3;
        let shared_mem = (lds_f32 * 4) as u32;

        let mut qp = q.buf.as_ptr();
        let mut kp = k_f16.buf.as_ptr();
        let mut vp = v_f16.buf.as_ptr();
        let mut op = out.buf.as_ptr();
        let mut bi = b as i32;
        let mut li = l as i32;
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];

        let q_tiles = (b + 63) / 64;
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, q_tiles as u32, 1],
                [128, 1, 1], // 4 waves
                shared_mem,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Per-block scoring on Q8_0 K cache. Reads `k_cache` (one layer's
    /// K-cache backing memory; the buffer must be the Q8_0-formatted slab
    /// produced by `KvCache::new_gpu_q8`) for the first `n_pos` positions,
    /// computes per-block mean K and cosine similarity vs the K at
    /// `last_pos`, and writes `n_blocks` f32 scores into `scores_out`.
    ///
    /// One workgroup per output block, 256 threads per workgroup. Each
    /// thread strides through `kv_dim` doing inline f16-scale + i8-value
    /// dequant; a 256-thread shared-memory reduction folds the partial
    /// (dot, ||block||^2, ||last||^2) fragments into one cosine score.
    ///
    /// Phase 2.1 of #93. Replaces the CPU-side dequant + mean-pool +
    /// cosine in `pflash::compute_scores_batched`.
    #[allow(clippy::too_many_arguments)]
    pub fn pflash_score_q8_kv(
        &mut self,
        k_cache: &GpuTensor,
        scores_out: &GpuTensor,
        n_pos: usize,
        n_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        n_blocks: usize,
        last_pos: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            head_dim % 32 == 0,
            "head_dim must be a multiple of 32 for Q8 KV cache"
        );
        assert!(n_blocks > 0 && block_size > 0 && n_pos > 0);
        assert!(last_pos < n_pos, "last_pos {last_pos} >= n_pos {n_pos}");
        self.ensure_kernel(
            "pflash_score_q8_kv",
            kernels::PFLASH_SCORE_Q8_KV_SRC,
            "pflash_score_q8_kv_blocks",
        )?;
        let func = &self.functions["pflash_score_q8_kv_blocks"];

        let k_ptr = k_cache.buf.as_ptr();
        let s_ptr = scores_out.buf.as_ptr();
        let mut np = n_pos as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut bs = block_size as i32;
        let mut nb = n_blocks as i32;
        let mut lp = last_pos as i32;

        let mut params: Vec<*mut c_void> = vec![
            &k_ptr as *const _ as *mut c_void,
            &s_ptr as *const _ as *mut c_void,
            &mut np as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut nb as *mut _ as *mut c_void,
            &mut lp as *mut _ as *mut c_void,
        ];

        unsafe {
            self.hip.launch_kernel(
                func,
                [n_blocks as u32, 1, 1],
                [256, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// PFlash per-block scoring — fwht3 K-cache variant.
    ///
    /// Same input/output contract as `pflash_score_q8_kv`: takes a K
    /// cache buffer and emits one f32 cosine score per block. Only the
    /// K dequant path differs (fwht3 vs Q8). Used by
    /// `pflash::compute_scores_batched_gpu` when the drafter runs with
    /// fwht3 KV — that path's no-LDS-cap batched flash unblocks the >15K
    /// ctx regime that Q8 batched flash falls out of.
    ///
    /// Header prepend: the kernel uses `TURBO_C3_256` from
    /// `turbo_common.h`. Reusing `ensure_givens4_kernel` since it already
    /// prepends `turbo_common.h` + `givens_common.h`. The unused
    /// givens_common include is harmless (no symbols are referenced from
    /// it), and avoids adding another `ensure_*` variant.
    #[allow(clippy::too_many_arguments)]
    pub fn pflash_score_fwht3_kv(
        &mut self,
        k_cache: &GpuTensor,
        scores_out: &GpuTensor,
        n_pos: usize,
        n_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        n_blocks: usize,
        last_pos: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — delegates to pflash_score_fwht_kv_impl which binds
        self.pflash_score_fwht_kv_impl(
            "pflash_score_fwht3_kv",
            kernels::PFLASH_SCORE_FWHT3_KV_SRC,
            "pflash_score_fwht3_kv_blocks",
            8, // alignment: 8 dims per thread group (3-bit codes × 8 = 24 bits = 3 bytes)
            k_cache,
            scores_out,
            n_pos,
            n_kv_heads,
            head_dim,
            block_size,
            n_blocks,
            last_pos,
        )
    }
    /// PFlash per-block scoring — fwht4 K-cache variant.
    /// 4-bit codes packed into nibbles, two FWHT-128 halves per head at
    /// head_dim=256. Higher precision than fwht3 / larger K storage
    /// (132 B/head vs 100 B). Ablation variant.
    #[allow(clippy::too_many_arguments)]
    pub fn pflash_score_fwht4_kv(
        &mut self,
        k_cache: &GpuTensor,
        scores_out: &GpuTensor,
        n_pos: usize,
        n_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        n_blocks: usize,
        last_pos: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — delegates to pflash_score_fwht_kv_impl which binds
        self.pflash_score_fwht_kv_impl(
            "pflash_score_fwht4_kv",
            kernels::PFLASH_SCORE_FWHT4_KV_SRC,
            "pflash_score_fwht4_kv_blocks",
            // fwht4 thread-group = 4 dims (4-bit × 4 = 16 bits = 2 bytes)
            // plus head_dim must accommodate two FWHT-128 halves.
            4,
            k_cache,
            scores_out,
            n_pos,
            n_kv_heads,
            head_dim,
            block_size,
            n_blocks,
            last_pos,
        )
    }
    /// PFlash per-block scoring — fwht2 K-cache variant.
    /// 2-bit codes packed 4 per byte, two FWHT-128 halves per head at
    /// head_dim=256. Smallest K storage in the family (68 B/head).
    /// Ablation / lower-bound variant — likely NIAH-marginal.
    #[allow(clippy::too_many_arguments)]
    pub fn pflash_score_fwht2_kv(
        &mut self,
        k_cache: &GpuTensor,
        scores_out: &GpuTensor,
        n_pos: usize,
        n_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        n_blocks: usize,
        last_pos: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — delegates to pflash_score_fwht_kv_impl which binds
        self.pflash_score_fwht_kv_impl(
            "pflash_score_fwht2_kv",
            kernels::PFLASH_SCORE_FWHT2_KV_SRC,
            "pflash_score_fwht2_kv_blocks",
            4, // fwht2 thread-group = 4 dims (2-bit × 4 = 8 bits = 1 byte)
            k_cache,
            scores_out,
            n_pos,
            n_kv_heads,
            head_dim,
            block_size,
            n_blocks,
            last_pos,
        )
    }
    /// Shared launch body for fwht{2,3,4} scoring — same grid +
    /// argument shape, only the kernel binary + per-thread-group
    /// alignment vary.
    #[allow(clippy::too_many_arguments)]
    fn pflash_score_fwht_kv_impl(
        &mut self,
        cache_key: &str,
        src: &str,
        func_name: &str,
        tg_align: i32,
        k_cache: &GpuTensor,
        scores_out: &GpuTensor,
        n_pos: usize,
        n_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        n_blocks: usize,
        last_pos: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        assert!(
            head_dim as i32 % tg_align == 0,
            "head_dim must be a multiple of {tg_align} for this fwht K cache layout",
        );
        assert!(n_blocks > 0 && block_size > 0 && n_pos > 0);
        assert!(last_pos < n_pos, "last_pos {last_pos} >= n_pos {n_pos}");
        self.ensure_givens4_kernel(cache_key, src, func_name)?;
        let func = &self.functions[func_name];

        let k_ptr = k_cache.buf.as_ptr();
        let s_ptr = scores_out.buf.as_ptr();
        let mut np = n_pos as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut bs = block_size as i32;
        let mut nb = n_blocks as i32;
        let mut lp = last_pos as i32;

        let mut params: Vec<*mut c_void> = vec![
            &k_ptr as *const _ as *mut c_void,
            &s_ptr as *const _ as *mut c_void,
            &mut np as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut nb as *mut _ as *mut c_void,
            &mut lp as *mut _ as *mut c_void,
        ];

        unsafe {
            self.hip.launch_kernel(
                func,
                [n_blocks as u32, 1, 1],
                [256, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    pub fn attention_dflash_wmma_m64_n32_f16kv_v5_f32(
        &mut self,
        _q: &GpuTensor,
        _k: &GpuTensor,
        _v: &GpuTensor,
        _out: &GpuTensor,
        _n: usize,
        _seq_len: usize,
        _n_heads: usize,
        _n_kv_heads: usize,
        _head_dim: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — unimplemented stub (no GPU work; returns Err)
        Err(hip_bridge::HipError::new(801, "not yet implemented"))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn attention_flash_asym4_wmma_tile_batched(
        &mut self,
        _q: &GpuTensor,
        _k_cache: &GpuTensor,
        _v_cache: &GpuTensor,
        _out: &GpuTensor,
        _positions: &GpuTensor,
        _ct: &GpuTensor,
        _st: &GpuTensor,
        _n_heads: usize,
        _n_kv_heads: usize,
        _head_dim: usize,
        _physical_cap: usize,
        _max_ctx_len: usize,
        _batch_size: usize,
        _partials: &GpuTensor,
        _tree_bias: Option<&GpuTensor>,
        _block_start: usize,
        _block_cols: usize,
    ) -> HipResult<()> {
        // bind_thread: skip — unimplemented stub (no GPU work; returns Err)
        Err(hip_bridge::HipError::new(801, "not yet implemented"))
    }
    /// Cold-slot decode attention (deferred-hierarchical KV, Phase 2b): one query
    /// `q` [n_heads × 256] over the compacted cold tier `k`/`v`
    /// [n_kv_heads × n_slots × 256] (dequantized f32, all slots visible, GQA) →
    /// `out` [n_heads × 256]. Zero LDS, one wave per q-head. head_dim must be 256.
    /// Parity oracle: `hipfire_kvquant::ColdTier::two_tier_attend(.., n_hot=0)`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_cold_slots(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        out: &GpuTensor,
        m_out: &GpuTensor, // [n_heads] flash max — for hot/cold tier merge
        l_out: &GpuTensor, // [n_heads] flash denom
        n_heads: usize,
        n_kv_heads: usize,
        n_slots: usize,
        scale: f32,
        // Independent K/V layouts: 0 = slot-major f32, 1 = channel-major f16
        // (per-channel kvarn_dequant_tile output), 2 = slot-major f16 (per-slot V
        // dequant output). Hot tier passes 0/0; per-channel cold 1/1; per-slot V 1/2.
        k_layout: usize,
        v_layout: usize,
        // Per-kv-head slot row stride (the padded tile width); attend the first
        // `n_slots` slots. Pass 0 to default to n_slots (dense, no padding).
        slot_stride: usize,
        // Optional per-slot attention-mass accumulator [n_slots] (CASK importance).
        mass_out: Option<&GpuTensor>,
        // head_dim: 256 (default CHD kernel) or 128 (the _128 variant). The kernel
        // reads head_dim from its compile-time CHD, so this only selects the variant.
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (kname, ksrc): (&str, &str) = if head_dim == 128 {
            (
                "attention_cold_slots_128",
                kernels::ATTENTION_COLD_SLOTS_128_SRC,
            )
        } else {
            ("attention_cold_slots", kernels::ATTENTION_COLD_SLOTS_SRC)
        };
        self.ensure_kernel(kname, ksrc, kname)?;
        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let vp = v.buf.as_ptr();
        let op = out.buf.as_ptr();
        let mop = m_out.buf.as_ptr();
        let lop = l_out.buf.as_ptr();
        let massp: *mut std::ffi::c_void = match mass_out {
            Some(t) => t.buf.as_ptr(),
            None => std::ptr::null_mut(),
        };
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut ns = n_slots as i32;
        let mut sc = scale;
        let mut kl = k_layout as i32;
        let mut vl = v_layout as i32;
        let mut sstride = slot_stride as i32;
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &mop as *const _ as *mut c_void,
            &lop as *const _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut kl as *mut _ as *mut c_void,
            &mut vl as *mut _ as *mut c_void,
            &mut sstride as *mut _ as *mut c_void,
            &massp as *const _ as *mut c_void,
        ];
        let func = &self.functions[kname];
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, 1, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Phase 2b hot+cold merge: fold two flash tiers' (out,m,l) partials into one
    /// via online softmax. `hot` = (out_a, m_a, l_a), `cold` = (out_b, m_b, l_b);
    /// writes merged normalized `out` and (chainable) combined `m_out`,`l_out`.
    /// One wave per q-head, zero LDS. See flash_tier_merge.hip.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_tier_merge(
        &mut self,
        out_a: &GpuTensor,
        m_a: &GpuTensor,
        l_a: &GpuTensor,
        out_b: &GpuTensor,
        m_b: &GpuTensor,
        l_b: &GpuTensor,
        out: &GpuTensor,
        m_out: &GpuTensor,
        l_out: &GpuTensor,
        n_heads: usize,
        head_dim: usize, // 256 (default) or 128 → selects the CHD variant
    ) -> HipResult<()> {
        self.bind_thread()?;
        let (kname, ksrc): (&str, &str) = if head_dim == 128 {
            ("flash_tier_merge_128", kernels::FLASH_TIER_MERGE_128_SRC)
        } else {
            ("flash_tier_merge", kernels::FLASH_TIER_MERGE_SRC)
        };
        self.ensure_kernel(kname, ksrc, kname)?;
        let oap = out_a.buf.as_ptr();
        let map = m_a.buf.as_ptr();
        let lap = l_a.buf.as_ptr();
        let obp = out_b.buf.as_ptr();
        let mbp = m_b.buf.as_ptr();
        let lbp = l_b.buf.as_ptr();
        let op = out.buf.as_ptr();
        let mop = m_out.buf.as_ptr();
        let lop = l_out.buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut params: Vec<*mut c_void> = vec![
            &oap as *const _ as *mut c_void,
            &map as *const _ as *mut c_void,
            &lap as *const _ as *mut c_void,
            &obp as *const _ as *mut c_void,
            &mbp as *const _ as *mut c_void,
            &lbp as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &mop as *const _ as *mut c_void,
            &lop as *const _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
        ];
        let func = &self.functions[kname];
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, 1, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Phase 2b: extract the hot KVarN/asym flash's final softmax (m,l) from the
    /// per-tile `partials` buffer it already filled, so the hot tier can feed
    /// `flash_tier_merge`. `max_tiles` and the seq-len convention (positions vs
    /// block_start+block_cols) MUST match the flash that produced `partials`.
    /// Writes `m_out`,`l_out` = [sub_batch × n_heads]. Zero LDS, one thread/(head,pos).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_partials_ml(
        &mut self,
        partials: &GpuTensor,
        positions: &GpuTensor,
        m_out: &GpuTensor,
        l_out: &GpuTensor,
        n_heads: usize,
        head_dim: usize,
        tile_size: usize,
        max_tiles: usize,
        sub_batch: usize,
        batch_offset: usize,
        block_start: usize,
        block_cols: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "flash_partials_ml",
            kernels::FLASH_PARTIALS_ML_SRC,
            "flash_partials_ml",
        )?;
        let pp = partials.buf.as_ptr();
        let posp = positions.buf.as_ptr();
        let mop = m_out.buf.as_ptr();
        let lop = l_out.buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        let mut ts = tile_size as i32;
        let mut mt = max_tiles as i32;
        let mut bo = batch_offset as i32;
        let mut bs = block_start as i32;
        let mut bc = block_cols as i32;
        let mut params: Vec<*mut c_void> = vec![
            &pp as *const _ as *mut c_void,
            &posp as *const _ as *mut c_void,
            &mop as *const _ as *mut c_void,
            &lop as *const _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut ts as *mut _ as *mut c_void,
            &mut mt as *mut _ as *mut c_void,
            &mut bo as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut bc as *mut _ as *mut c_void,
        ];
        let func = &self.functions["flash_partials_ml"];
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, sub_batch as u32, 1],
                [1, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// SWA ring write — BATCHED. For each batch position b at
    /// `start_pos + b`, writes `kv_batch[b, :]` into the ring at slot
    /// `(start_pos + b) % window`. Called at chunk-end to advance the
    /// ring so future decode/chunk calls see the latest history.
    #[allow(clippy::too_many_arguments)]
    pub fn swa_ring_write_batched_f32(
        &mut self,
        kv_batch: &GpuTensor, // [B, head_dim]
        cache: &GpuTensor,    // [n_kv_heads, head_dim, window]
        n_kv_heads: i32,
        head_dim: i32,
        window: i32,
        start_pos: i32,
        batch_size: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "swa_ring_write_batched",
            kernels::SWA_RING_WRITE_BATCHED_SRC,
            "swa_ring_write_batched_f32",
        )?;
        let func = &self.functions["swa_ring_write_batched_f32"];
        let kp = kv_batch.buf.as_ptr();
        let cp = cache.buf.as_ptr();
        let mut nh = n_kv_heads;
        let mut hd = head_dim;
        let mut w = window;
        let mut sp = start_pos;
        let mut bs = batch_size;
        let mut params: Vec<*mut c_void> = vec![
            &kp as *const _ as *mut c_void,
            &cp as *const _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.hip.launch_kernel(
                func,
                [((head_dim + 255) / 256) as u32, batch_size as u32, 1],
                [256, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// HIP-graphs-safe variant of `swa_ring_write_f32`: reads `slot`
    /// from a device buffer instead of an i32 kernarg. Use this in
    /// captured-region code paths where the position changes between
    /// graph replays — the host updates `slot_buf` (stable Box-backed
    /// memory) before each replay and the captured launch re-reads it.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn swa_ring_write_f32_buf(
        &mut self,
        kv: &GpuTensor,
        cache: &GpuTensor,
        slot_buf: &GpuTensor,
        n_kv_heads: i32,
        head_dim: i32,
        window: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "swa_ring_write_f32_buf",
            kernels::SWA_RING_WRITE_BUF_SRC,
            "swa_ring_write_f32_buf",
        )?;
        let kp = kv.buf.as_ptr();
        let cp = cache.buf.as_ptr();
        let sb = slot_buf.buf.as_ptr();
        let nh = n_kv_heads;
        let hd = head_dim;
        let wn = window;
        let grid = ((head_dim + 255) / 256) as u32;
        self.launch_kernargs(
            "swa_ring_write_f32_buf",
            [grid, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr kp, ptr cp, ptr sb, i32 nh, i32 hd, i32 wn],
        )
    }
    /// SWA visibility staging — BATCHED. For each batch position b at
    /// absolute position `start_pos + b`, build a contiguous visibility
    /// window from the pre-chunk SWA ring + within-chunk `kv_batch`.
    /// Output `[B, head_dim, swa_window]` feeds the batched attention
    /// kernels (deepseek4_attn_swa_topk_batched / deepseek4_attn_swa_batched).
    ///
    /// Each batch row's effective length is `min(start_pos + b + 1,
    /// swa_window)`; trailing slots beyond that are left uninitialised
    /// since the attention kernel masks them via `n_valid_swa_arr[b]`.
    #[allow(clippy::too_many_arguments)]
    pub fn swa_visibility_stage_batched(
        &mut self,
        ring: &GpuTensor,     // [head_dim, swa_window] pre-chunk
        kv_batch: &GpuTensor, // [B, head_dim] within-chunk
        staged: &GpuTensor,   // [B, head_dim, swa_window] output
        start_pos: i32,
        swa_window: i32,
        head_dim: i32,
        batch_size: i32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "swa_visibility_stage_batched",
            kernels::SWA_VISIBILITY_STAGE_BATCHED_SRC,
            "swa_visibility_stage_batched",
        )?;
        let func = &self.functions["swa_visibility_stage_batched"];
        let rp = ring.buf.as_ptr();
        let kp = kv_batch.buf.as_ptr();
        let sp = staged.buf.as_ptr();
        let mut sp_i = start_pos;
        let mut sw = swa_window;
        let mut hd = head_dim;
        let mut bs = batch_size;
        let mut params: Vec<*mut c_void> = vec![
            &rp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &sp as *const _ as *mut c_void,
            &mut sp_i as *mut _ as *mut c_void,
            &mut sw as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
        ];
        // The window IS the block dimension, so it inherits HIP's 1024-thread cap
        // (`swa_visibility_stage_batched.hip` states the precondition in its own
        // header). Without this, an oversized window surfaces as a bare
        // `hipModuleLaunchKernel ... invalid argument` from inside the runtime,
        // which four separate callers would each have to decode.
        //
        // NOT clamped on purpose: silently attending over 1024 keys when the model
        // asked for 4096 changes output quality with no signal. A model whose
        // config wants a larger window has to be dealt with explicitly — see the
        // cohere2 entry in BUGS.md.
        if swa_window > 1024 {
            return Err(hip_bridge::HipError::new(
                0,
                &format!(
                    "swa_visibility_stage_batched: sliding window {swa_window} exceeds                      the 1024-thread block limit (the window is the block dimension).                      This model's config declares a window this large; serving it                      needs either a chunked staging kernel or an explicit,                      quality-affecting decision to reduce the window."
                ),
            ));
        }
        unsafe {
            self.hip.launch_kernel(
                func,
                [head_dim as u32, batch_size as u32, 1],
                [swa_window as u32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }

    /// GQA sliding-window batched attention over a staged per-kv-head window
    /// cache. `k_staged`/`v_staged` are `[batch, n_kv_heads, head_dim, window]`
    /// (produced by `swa_visibility_stage_batched`, once per kv head);
    /// `n_valid` is `[batch]` (= min(pos+1, window) per row); `q`/`out` are
    /// `[batch, n_heads, head_dim]`. GQA twin of `deepseek4_attn_swa_batched`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_swa_gqa_batched(
        &mut self,
        q: &GpuTensor,
        k_staged: &GpuTensor,
        v_staged: &GpuTensor,
        n_valid: &GpuTensor,
        out: &GpuTensor,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        window: usize,
        batch_size: usize,
        scale: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "attention_swa_gqa_batched",
            kernels::ATTENTION_SWA_GQA_BATCHED_SRC,
            "attention_swa_gqa_batched",
        )?;
        let func = &self.functions["attention_swa_gqa_batched"];
        let qp = q.buf.as_ptr();
        let kp = k_staged.buf.as_ptr();
        let vp = v_staged.buf.as_ptr();
        let np = n_valid.buf.as_ptr();
        let op = out.buf.as_ptr();
        let mut nh = n_heads as i32;
        let mut nkv = n_kv_heads as i32;
        let mut hd = head_dim as i32;
        let mut win = window as i32;
        let mut bs = batch_size as i32;
        let mut sc = scale;
        let mut params: Vec<*mut c_void> = vec![
            &qp as *const _ as *mut c_void,
            &kp as *const _ as *mut c_void,
            &vp as *const _ as *mut c_void,
            &np as *const _ as *mut c_void,
            &op as *const _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut win as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        let block = head_dim.max(32) as u32;
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, batch_size as u32, 1],
                [block, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
}

/// The batched flash tile kernels that hardcode `d0 = tid * 8` and therefore
/// only cover `head_dim == 256`. Paired with their sources so the test below
/// can check the list against the code rather than against a memory of it.
const HEAD_DIM_256_ONLY_TILES: [(&str, &str); 4] = [
    (
        "attention_flash_q8_0_tile_batched",
        kernels::ATTENTION_FLASH_Q8_0_TILE_BATCHED_SRC,
    ),
    (
        "attention_flash_f16k_q8v_tile_batched",
        kernels::ATTENTION_FLASH_F16K_Q8V_TILE_BATCHED_SRC,
    ),
    (
        "attention_flash_asym3_tile_batched",
        kernels::ATTENTION_FLASH_ASYM3_TILE_BATCHED_SRC,
    ),
    (
        "attention_flash_fwht3_tile_batched",
        kernels::ATTENTION_FLASH_FWHT3_TILE_BATCHED_SRC,
    ),
];

#[cfg(test)]
mod head_dim_guard_tests {
    use super::*;

    /// Every batched flash tile that hardcodes 8 dims per lane must be guarded,
    /// and every guarded kernel must still hardcode it.
    ///
    /// This is the drift catcher, not the guard's own unit test: "one tile fixed,
    /// its siblings not" is the shape that produced this bug, and the list of
    /// laggards is only correct until someone edits a `.hip`.
    #[test]
    fn the_256_only_list_matches_the_kernel_sources() {
        const ALL_TILES: [(&str, &str); 9] = [
            (
                "attention_flash_asym2_tile_batched",
                kernels::ATTENTION_FLASH_ASYM2_TILE_BATCHED_SRC,
            ),
            (
                "attention_flash_asym3_tile_batched",
                kernels::ATTENTION_FLASH_ASYM3_TILE_BATCHED_SRC,
            ),
            (
                "attention_flash_asym4_tile_batched",
                kernels::ATTENTION_FLASH_ASYM4_TILE_BATCHED_SRC,
            ),
            (
                "attention_flash_fwht2_tile_batched",
                kernels::ATTENTION_FLASH_FWHT2_TILE_BATCHED_SRC,
            ),
            (
                "attention_flash_fwht3_tile_batched",
                kernels::ATTENTION_FLASH_FWHT3_TILE_BATCHED_SRC,
            ),
            (
                "attention_flash_fwht4_tile_batched",
                kernels::ATTENTION_FLASH_FWHT4_TILE_BATCHED_SRC,
            ),
            (
                "attention_flash_q8_0_tile_batched",
                kernels::ATTENTION_FLASH_Q8_0_TILE_BATCHED_SRC,
            ),
            (
                "attention_flash_f16k_q8v_tile_batched",
                kernels::ATTENTION_FLASH_F16K_Q8V_TILE_BATCHED_SRC,
            ),
            (
                "attention_flash_kvarn_tile_batched",
                kernels::ATTENTION_FLASH_KVARN_TILE_BATCHED_SRC,
            ),
        ];

        for (name, src) in ALL_TILES {
            let hardcoded = src.contains("d0 = tid * 8");
            let guarded = HEAD_DIM_256_ONLY_TILES.iter().any(|(n, _)| *n == name);
            assert_eq!(
                hardcoded, guarded,
                "{name}: hardcodes 8 dims/lane = {hardcoded}, but guarded as \
                 256-only = {guarded}. Either teach the kernel a runtime \
                 `dpt = head_dim / 32` (see attention_flash_kvarn_tile_batched) \
                 and drop it from HEAD_DIM_256_ONLY_TILES, or add it."
            );
        }
    }

    #[test]
    fn the_guard_admits_256_and_refuses_everything_else() {
        assert!(Gpu::require_head_dim_256("attention_flash_q8_0_tile_batched", 256).is_ok());
        for head_dim in [64usize, 128, 192, 512] {
            let err = Gpu::require_head_dim_256("attention_flash_q8_0_tile_batched", head_dim)
                .expect_err("a non-256 head_dim must be refused, not clamped");
            assert!(
                err.to_string().contains("head_dim=256"),
                "the refusal must name the constraint: {err}"
            );
        }
    }
}

/// LDS per workgroup on RDNA; the chunk must fit in it.
const KVARN_ROUTED_LDS_MAX: u32 = 64 * 1024;

/// Positions per chunk of the routed KVarN attention. Measured on gfx1151 (27B
/// shape, 16 sessions at 16.8K): 256 beat 128 and 512 by 1.3-1.5x at 450 rows and
/// tied 512 at 16; 2048 was 2-5x slower (LDS starves occupancy).
const KVARN_ROUTED_CHUNK: usize = 256;

/// Rows at which a KVarN attention call counts as prefill and takes the WMMA kernel.
const KVARN_PREFILL_WMMA_MIN_ROWS: usize = 32;

/// `HIPFIRE_KVARN_PREFILL_WMMA=0` keeps prefill on the per-row tile+reduce path.
fn kvarn_prefill_wmma_enabled() -> bool {
    !matches!(
        std::env::var("HIPFIRE_KVARN_PREFILL_WMMA").as_deref(),
        Ok("0" | "off" | "false")
    )
}

/// Positions each split-K workgroup of the routed KVarN decode attention walks,
/// `HIPFIRE_KVARN_DECODE_SPLIT` (default 2048; 0 = no split). Rounded to `chunk`.
fn kvarn_decode_split_len(chunk: usize) -> usize {
    let v = std::env::var("HIPFIRE_KVARN_DECODE_SPLIT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(2048);
    if v == 0 {
        0
    } else {
        v.div_ceil(chunk.max(1)) * chunk.max(1)
    }
}
