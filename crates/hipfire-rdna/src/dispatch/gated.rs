// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Gated-norm + gated-delta-net (DeltaNet/GLA) dispatch. Pure move (Phase 1 M2).

use super::{Gpu, GpuTensor};
use crate::kernels;
use hip_bridge::HipResult;
use std::ffi::c_void;

/// Whether FP16 DeltaNet state narrows through the deterministic dither.
///
/// **DEFAULT ON** as of 2026-08-25. Opt out with `HIPFIRE_DN_STATE_FP16_DITHER=0`.
///
/// Round-to-nearest on a recurrent accumulator is biased — the same value always
/// rounds the same way, so the error does not cancel and the state drifts. The
/// kernel comment in `gated_delta_net_f16.hip` records the measurement that
/// motivated the dither: on a 35B-A3B, FP16-vs-FP32 state divergence grew 13x
/// over 2.5x the tokens, i.e. compounding rather than a fixed storage cost. The
/// dither existed but shipped OFF, so every FP16 user got the mode that
/// compounds and the mitigation was reachable only through an undocumented
/// second flag.
///
/// Turning it on is safe for spec-decode ONLY because all three f16 state
/// kernels now dither, and the tree kernel uses the live kernel's exact index
/// derivation — see the comment on its persist-write. Before that fix, enabling
/// this would have made tree replay round differently from the live path it is
/// meant to reproduce, breaking losslessness. Do not re-enable per-kernel.
///
/// The dither is a pure function of the value's bits and the element index — no
/// RNG, no carried state — so a snapshot still restores exactly what it saved.
#[cfg(feature = "deltanet")]
fn fp16_state_dither() -> bool {
    static SR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // NOT `parse_or::<bool>`: that accepts only "true"/"false", so `=0` would
    // parse as Err and silently fall back to the default — the exact trap that
    // cost a 24-minute KLD run reporting FP16 numbers identical to FP32
    // (see `qwen35/state.rs`). Match the strings explicitly, both ways.
    *SR.get_or_init(|| {
        !matches!(
            std::env::var("HIPFIRE_DN_STATE_FP16_DITHER")
                .ok()
                .as_deref(),
            Some("0") | Some("off") | Some("false") | Some("no")
        )
    })
}

impl Gpu {
    /// Gated output norm: rmsnorm(x) * silu(z). Fused kernel.
    #[cfg(feature = "deltanet")]
    pub fn gated_norm_f32(
        &mut self,
        x: &GpuTensor,
        z: &GpuTensor,
        weight: &GpuTensor,
        out: &GpuTensor,
        n_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gated_norm", kernels::GATED_NORM_SRC, "gated_norm_f32")?;
        let xp = x.buf.as_ptr();
        let zp = z.buf.as_ptr();
        let wp = weight.buf.as_ptr();
        let op = out.buf.as_ptr();
        let nh = n_heads as i32;
        let hd = head_dim as i32;
        let ep = eps;
        let bytes = crate::profile::gated_norm_bytes(n_heads * head_dim);
        let timer = crate::profile::begin_timer(&self.hip, "rmsnorm", "gated_norm_f32", bytes);
        let result = self.launch_kernargs(
            "gated_norm_f32",
            [n_heads as u32, 1, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr xp, ptr zp, ptr wp, ptr op, i32 nh, i32 hd, f32 ep],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Batched `gated_norm_f32`. Grid.y is the batch dim.
    #[cfg(feature = "deltanet")]
    pub fn gated_norm_f32_batched(
        &mut self,
        x: &GpuTensor,
        z: &GpuTensor,
        weight: &GpuTensor,
        out: &GpuTensor,
        n_heads: usize,
        head_dim: usize,
        eps: f32,
        batch_size: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel("gated_norm", kernels::GATED_NORM_SRC, "gated_norm_f32")?;
        let xp = x.buf.as_ptr();
        let zp = z.buf.as_ptr();
        let wp = weight.buf.as_ptr();
        let op = out.buf.as_ptr();
        let nh = n_heads as i32;
        let hd = head_dim as i32;
        let ep = eps;
        let bytes = crate::profile::gated_norm_bytes(n_heads * head_dim) * batch_size;
        let timer =
            crate::profile::begin_timer(&self.hip, "rmsnorm", "gated_norm_f32_batched", bytes);
        let result = self.launch_kernargs(
            "gated_norm_f32",
            [n_heads as u32, batch_size as u32, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr xp, ptr zp, ptr wp, ptr op, i32 nh, i32 hd, f32 ep],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// Gated Delta Net recurrence. S matrix in LDS. Processes all tokens sequentially.
    #[cfg(feature = "deltanet")]
    pub fn gated_delta_net_f32(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        gate: &GpuTensor,
        beta: &GpuTensor,
        state: &GpuTensor,
        output: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        Self::ensure_gdn_hd128(head_dim)?;
        if n_tokens == 1 && std::env::var("HIPFIRE_GDN_DECODE_REG").as_deref() != Ok("0") {
            // Decode: S in registers, float4 traffic (gated_delta_net_f32_decode).
            self.ensure_kernel(
                "gated_delta_net",
                kernels::GATED_DELTA_NET_SRC,
                "gated_delta_net_f32_decode",
            )?;
            return self.launch_kernargs(
                "gated_delta_net_f32_decode",
                [n_heads as u32, 4, 1],
                [256, 1, 1],
                0,
                &kernargs![ptr q.buf.as_ptr(), ptr k.buf.as_ptr(), ptr v.buf.as_ptr(),
                           ptr gate.buf.as_ptr(), ptr beta.buf.as_ptr(), ptr state.buf.as_ptr(),
                           ptr output.buf.as_ptr(), i32 n_heads as i32],
            );
        }
        if n_tokens > 1 && Self::gdn_rows_reg() {
            return self.gdn_f32_rows(
                q,
                k,
                v,
                gate,
                beta,
                state,
                output,
                n_tokens,
                n_heads,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
        }
        self.ensure_kernel(
            "gated_delta_net",
            kernels::GATED_DELTA_NET_SRC,
            "gated_delta_net_f32",
        )?;
        let func = &self.functions["gated_delta_net_f32"];
        let mut qp = q.buf.as_ptr();
        let mut kp = k.buf.as_ptr();
        let mut vp = v.buf.as_ptr();
        let mut gp = gate.buf.as_ptr();
        let mut bp = beta.buf.as_ptr();
        let mut sp = state.buf.as_ptr();
        let mut op = output.buf.as_ptr();
        let mut nt = n_tokens as i32;
        let mut nh = n_heads as i32;
        let mut hd = head_dim as i32;
        // Per-token S checkpoints; null here. `gated_delta_net_f32_snapshots`
        // is the arm that passes a real buffer.
        let mut snapp: *mut std::ffi::c_void = std::ptr::null_mut();
        let mut params: Vec<*mut c_void> = vec![
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut snapp as *mut _ as *mut c_void,
        ];
        // 32 threads, tiled S in LDS (4KB per tile). Grid: [n_heads, 128/8=16].
        let n_tiles = (128 / 4) as u32;
        unsafe {
            self.hip.launch_kernel(
                func,
                [n_heads as u32, n_tiles, 1],
                [32, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// `gated_delta_net_f32_batch_seq` with per-token S checkpoints.
    ///
    /// `snapshots`, when given, must hold `n_tokens * n_heads * head_dim^2`
    /// floats; the state AFTER token t lands at slot t. DFlash rollback
    /// restores slot `accept_len` instead of re-forwarding the committed
    /// prefix through the whole model. Exact — these are the bytes this kernel
    /// would have left in `state`.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_f32_batch_seq_opts(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        gate: &GpuTensor,
        beta: &GpuTensor,
        state: &GpuTensor,
        output: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        snapshots: Option<&GpuTensor>,
        out_state: Option<&GpuTensor>,
    ) -> HipResult<()> {
        self.gated_delta_net_f32_batch_seq_inner(
            q, k, v, gate, beta, state, output, n_tokens, n_heads, head_dim, snapshots, out_state,
        )
    }

    /// Batched FP32-state Gated Delta Net recurrence. Processes all tokens
    /// sequentially inside the kernel and advances the FP32 state in place.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_f32_batch_seq(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        gate: &GpuTensor,
        beta: &GpuTensor,
        state: &GpuTensor,
        output: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.gated_delta_net_f32_batch_seq_inner(
            q, k, v, gate, beta, state, output, n_tokens, n_heads, head_dim, None, None,
        )
    }

    /// `HIPFIRE_DN_STATE_F64_ORACLE`: the single-session f32 GDN launch swaps in
    /// the f64-accumulating oracle kernel, which IGNORES the checkpoint-tape
    /// pointer. Callers that record "checkpoints written" must ask this first,
    /// or a rollback restores from memory nothing wrote.
    pub fn gdn_f64_oracle() -> bool {
        static F64_ORACLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *F64_ORACLE.get_or_init(|| {
            matches!(
                std::env::var("HIPFIRE_DN_STATE_F64_ORACLE").ok().as_deref(),
                Some("1") | Some("on") | Some("true") | Some("yes")
            )
        })
    }

    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_net_f32_batch_seq_inner(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        gate: &GpuTensor,
        beta: &GpuTensor,
        state: &GpuTensor,
        output: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        snapshots: Option<&GpuTensor>,
        out_state: Option<&GpuTensor>,
    ) -> HipResult<()> {
        self.bind_thread()?;
        Self::ensure_gdn_hd128(head_dim)?;
        // Oracle swap, same as the routed sibling: identical signature and lane
        // mapping, `double` tile and arithmetic. Single-session decode takes
        // THIS kernel while batched decode takes the routed one, so both need
        // the swap or an oracle run silently measures nothing.
        let f64_oracle = Self::gdn_f64_oracle();
        let (cache_key, src, entry) = if f64_oracle {
            (
                "gated_delta_net_f64acc",
                kernels::GATED_DELTA_NET_F64ACC_SRC,
                "gated_delta_net_f64acc",
            )
        } else {
            (
                "gated_delta_net",
                kernels::GATED_DELTA_NET_SRC,
                "gated_delta_net_f32",
            )
        };
        self.ensure_kernel(cache_key, src, entry)?;
        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let vp = v.buf.as_ptr();
        let gp = gate.buf.as_ptr();
        let bp = beta.buf.as_ptr();
        let op = output.buf.as_ptr();
        let nt = n_tokens as i32;
        let nh = n_heads as i32;
        let hd = head_dim as i32;
        // Per-token S checkpoints; null unless the caller asked for them. Both
        // entries this launch can select take the trailing pointer, so the
        // kernarg list stays uniform.
        //
        // The f64 oracle entry IGNORES it — checkpointing a diagnostic path is
        // not needed, and silently dropping the request there is better than a
        // kernarg-shape mismatch.
        let snap_null: *mut std::ffi::c_void = match snapshots {
            Some(t) => t.buf.as_ptr(),
            None => std::ptr::null_mut(),
        };
        let bytes = crate::profile::gated_delta_net_f32_bytes(n_tokens, n_heads, head_dim);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "deltanet",
            "gated_delta_net_f32_batch_seq",
            bytes,
        );
        let rows_path = !f64_oracle && n_tokens > 1 && Self::gdn_rows_reg();
        // `out_state`: advance into it and leave `state` as it was. Only the
        // rows kernel writes out of place; the others copy, then run in place.
        let state = match (out_state, rows_path) {
            (Some(o), false) => {
                self.memcpy_dtod_auto(&o.buf, &state.buf, state.numel() * 4)?;
                o
            }
            _ => state,
        };
        let sp = state.buf.as_ptr();
        if rows_path {
            let out_ptr = out_state.map_or(std::ptr::null_mut(), |o| o.buf.as_ptr());
            let result = self.gdn_f32_rows(
                q, k, v, gate, beta, state, output, n_tokens, n_heads, snap_null, out_ptr,
            );
            if let Some(t) = timer {
                t.finish(&self.hip);
            }
            return result;
        }
        let n_tiles = (128 / 4) as u32;
        let result = self.launch_kernargs(
            entry,
            [n_heads as u32, n_tiles, 1],
            [32, 1, 1],
            0,
            &kernargs![ptr qp, ptr kp, ptr vp, ptr gp, ptr bp, ptr sp, ptr op, i32 nt, i32 nh, i32 hd, ptr snap_null],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }
    /// `HIPFIRE_GDN_ROWS_REG=0` keeps multi-token f32 GDN on the LDS-tiled
    /// one-wave kernel instead of `gated_delta_net_f32_rows`.
    #[cfg(feature = "deltanet")]
    fn gdn_rows_reg() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("HIPFIRE_GDN_ROWS_REG").as_deref() != Ok("0"))
    }

    /// Multi-token f32 GDN with S in registers (`gated_delta_net_f32_rows`);
    /// `tape` is the optional checkpoint tape (null for none). Bit-identical to
    /// `gated_delta_net_f32`. head_dim is 128 (checked by the callers).
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    fn gdn_f32_rows(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        gate: &GpuTensor,
        beta: &GpuTensor,
        state: &GpuTensor,
        output: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        tape: *mut std::ffi::c_void,
        out_state: *mut std::ffi::c_void,
    ) -> HipResult<()> {
        self.ensure_kernel(
            "gated_delta_net",
            kernels::GATED_DELTA_NET_SRC,
            "gated_delta_net_f32_rows",
        )?;
        self.launch_kernargs(
            "gated_delta_net_f32_rows",
            [n_heads as u32, 4, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr q.buf.as_ptr(), ptr k.buf.as_ptr(), ptr v.buf.as_ptr(),
                       ptr gate.buf.as_ptr(), ptr beta.buf.as_ptr(), ptr state.buf.as_ptr(),
                       ptr output.buf.as_ptr(), i32 n_tokens as i32, i32 n_heads as i32, ptr tape,
                       ptr out_state],
        )
    }

    /// Rebuild a DeltaNet layer's state after `steps` tokens of a checkpointed
    /// `gated_delta_net_f32_batch_seq_opts` call of `n_tokens` tokens, from the
    /// pre-call state `s0` and that call's tape. Bit-identical to the state the
    /// call reached after token `steps - 1`.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_f32_ckpt_restore(
        &mut self,
        s0: &hip_bridge::DeviceBuffer,
        state: &GpuTensor,
        tape: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        steps: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        Self::ensure_gdn_hd128(head_dim)?;
        assert!(
            steps >= 1 && steps <= n_tokens,
            "ckpt restore: steps {steps} of {n_tokens}"
        );
        self.ensure_kernel(
            "gated_delta_net",
            kernels::GATED_DELTA_NET_SRC,
            "gated_delta_net_f32_ckpt_restore",
        )?;
        let (s0p, sp, tp) = (s0.as_ptr(), state.buf.as_ptr(), tape.buf.as_ptr());
        let (nt, nh, st) = (n_tokens as i32, n_heads as i32, steps as i32);
        // Four elements a thread (float4); n_heads * 128 * 128 is a multiple of 4.
        let grid = ((n_heads * head_dim * head_dim / 4) as u32).div_ceil(256);
        self.launch_kernargs(
            "gated_delta_net_f32_ckpt_restore",
            [grid, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr s0p, ptr sp, ptr tp, i32 nt, i32 nh, i32 st],
        )
    }

    /// Whether [`Self::gated_delta_net_f32_chunk_wmma`] can run here: RDNA3
    /// (gfx11 WMMA layout), not disabled by `HIPFIRE_GDN_WMMA=0`, and not in the
    /// f64-accumulation oracle mode.
    #[cfg(feature = "deltanet")]
    pub fn gdn_chunk_wmma_available(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        self.arch_caps.has_wmma_w32()
            && !Self::gdn_f64_oracle()
            && *ON.get_or_init(|| std::env::var("HIPFIRE_GDN_WMMA").ok().as_deref() != Some("0"))
    }

    /// Batched-prefill DeltaNet on RDNA3 WMMA (`gated_delta_net_chunk_wmma.hip`).
    /// Same recurrence as `gated_delta_net_f32`, chunked; NOT bit-identical to it
    /// (f16 operands, f32 accumulation and state). `q`/`k` may be the raw conv
    /// output with `qk_heads` heads: with `normalize` the kernel applies the L2
    /// norm and `q_scale` itself. Returns false (nothing launched) off RDNA3.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_f32_chunk_wmma(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        gate: &GpuTensor,
        beta: &GpuTensor,
        state: &GpuTensor,
        output: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        qk_heads: usize,
        normalize: bool,
        q_scale: f32,
        eps: f32,
        gated_norm: Option<(&GpuTensor, &GpuTensor, f32, &GpuTensor)>,
    ) -> HipResult<bool> {
        self.gdn_chunk_wmma_impl(
            q, k, v, gate, beta, state, output, n_tokens, n_heads, qk_heads, normalize, q_scale,
            eps, gated_norm, None,
        )
    }

    /// [`Self::gated_delta_net_f32_chunk_wmma`] with the 4-tap conv + SiLU of
    /// `conv1d_silu_split_f32_n_opts` folded into its loads: `qkv` is the conv's
    /// bf16 input `[n][2*k_dim + v_dim]`; `conv_state` is read for the first
    /// three rows and then committed, as the conv kernel does. Bit-identical
    /// to the two kernels. q/k are L2-normalized in the kernel.
    /// Whether [`Self::gated_delta_net_chunk_wmma_conv_bf16`]'s one workgroup a
    /// head all fit on the device at once. Past that the conv-fused kernel
    /// runs a second round and loses to the separate conv: Flash-Next's 48
    /// heads on gfx1151 took 3.46 ms against 1.14 + 1.31 ms; Qwen4's 32 win.
    #[cfg(feature = "deltanet")]
    pub fn gdn_chunk_wmma_conv_fits(&mut self, n_heads: usize) -> HipResult<bool> {
        if !self.gdn_chunk_wmma_available() || !self.arch_caps.is_gfx1151() {
            return Ok(false);
        }
        let (_, fits) = self.gdn_cv_kernel(n_heads)?;
        Ok(fits)
    }

    /// The conv-fused DeltaNet build for `n_heads` (one 8-wave workgroup a
    /// head) and whether all of them are resident in one round. `_cv` takes
    /// 256 VGPRs (5 waves a SIMD: two workgroups a WGP); `_cv6` is capped at
    /// 240 (6 waves: three a WGP). The occupancy API reports three a WGP for
    /// both, so the counts are the compiler's, written down here. On gfx1151
    /// 48 heads (Flash-Next, Qwen3.8-27B) then run in one round instead of
    /// two, 1.82 -> 1.22 ms at 2.6K tokens; where `_cv` already fits, or
    /// neither does, `_cv` is faster (32 heads 0.94 vs 1.04 ms).
    #[cfg(feature = "deltanet")]
    fn gdn_cv_kernel(&mut self, n_heads: usize) -> HipResult<(&'static str, bool)> {
        const CV5: &str = "gdn_chunk_wmma_c16_w8_cv";
        const CV6: &str = "gdn_chunk_wmma_c16_w8_cv6";
        let wgp = self.hip.multiprocessor_count(self.device_id)?.max(1) as usize;
        let (cap5, cap6) = (2 * wgp, 3 * wgp);
        Ok(
            match std::env::var("HIPFIRE_GDN_WMMA_VARIANT").ok().as_deref() {
                Some("cv5") => (CV5, n_heads <= cap5),
                Some("cv6") => (CV6, n_heads <= cap6),
                _ if n_heads > cap5 && n_heads <= cap6 => (CV6, true),
                _ => (CV5, n_heads <= cap5),
            },
        )
    }

    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_chunk_wmma_conv_bf16(
        &mut self,
        qkv: &GpuTensor,
        conv_weight: &GpuTensor,
        conv_state: &GpuTensor,
        gate: &GpuTensor,
        beta: &GpuTensor,
        state: &GpuTensor,
        output: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        qk_heads: usize,
        q_scale: f32,
        eps: f32,
    ) -> HipResult<bool> {
        if qkv.dtype != crate::DType::BF16 || !self.arch_caps.is_gfx1151() {
            return Ok(false);
        }
        let ran = self.gdn_chunk_wmma_impl(
            qkv,
            qkv,
            qkv,
            gate,
            beta,
            state,
            output,
            n_tokens,
            n_heads,
            qk_heads,
            true,
            q_scale,
            eps,
            None,
            Some((conv_weight, conv_state)),
        )?;
        if ran {
            let n_channels = (2 * qk_heads + n_heads) * 128;
            self.conv1d_silu_split_update_state_gfx1151(qkv, conv_state, n_channels, n_tokens)?;
        }
        Ok(ran)
    }

    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    fn gdn_chunk_wmma_impl(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        gate: &GpuTensor,
        beta: &GpuTensor,
        state: &GpuTensor,
        output: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        qk_heads: usize,
        normalize: bool,
        q_scale: f32,
        eps: f32,
        gated_norm: Option<(&GpuTensor, &GpuTensor, f32, &GpuTensor)>,
        conv: Option<(&GpuTensor, &GpuTensor)>,
    ) -> HipResult<bool> {
        if !self.gdn_chunk_wmma_available() || n_tokens == 0 || n_heads % qk_heads != 0 {
            return Ok(false);
        }
        self.bind_thread()?;
        // Debug knob for the tile sweep; the default is the measured best.
        static VARIANT: std::sync::OnceLock<(&'static str, u32)> = std::sync::OnceLock::new();
        let (mut func, mut slices) = *VARIANT.get_or_init(|| {
            match std::env::var("HIPFIRE_GDN_WMMA_VARIANT").ok().as_deref() {
                Some("c16_w4") => ("gdn_chunk_wmma_c16_w4", 2),
                _ => ("gdn_chunk_wmma_c16_w8", 1),
            }
        });
        if conv.is_some() {
            (func, slices) = (self.gdn_cv_kernel(n_heads)?.0, 1);
        }
        self.ensure_kernel(
            "gated_delta_net_chunk_wmma",
            kernels::GATED_DELTA_NET_CHUNK_WMMA_SRC,
            func,
        )?;
        let (qp, kp, vp) = (q.buf.as_ptr(), k.buf.as_ptr(), v.buf.as_ptr());
        let (gp, bp) = (gate.buf.as_ptr(), beta.buf.as_ptr());
        let (sp, op) = (state.buf.as_ptr(), output.buf.as_ptr());
        let (nt, nh, qh) = (n_tokens as i32, n_heads as i32, qk_heads as i32);
        let (ratio, norm) = ((n_heads / qk_heads) as i32, normalize as i32);
        let (qs, ep) = (q_scale, eps);
        // Fused gated norm (z, weight, eps, normed out) needs one workgroup per
        // head; the split variants run gated_norm_f32 after the recurrence.
        let fused = gated_norm.filter(|_| slices == 1);
        let null = std::ptr::null_mut::<c_void>();
        let (zp, nwp, nep, nop) = match fused {
            Some((z, w, e, o)) => (z.buf.as_ptr(), w.buf.as_ptr(), e, o.buf.as_ptr()),
            None => (null, null, 0.0f32, null),
        };
        let (cwp, csp) = conv.map_or((null, null), |(w, s)| (w.buf.as_ptr(), s.buf.as_ptr()));
        let bytes = crate::profile::gated_delta_net_f32_bytes(n_tokens, n_heads, 128);
        let timer = crate::profile::begin_timer(&self.hip, "deltanet", func, bytes);
        let block = 32 * 8 / slices; // 16 value rows per wave
        let result = self.launch_kernargs(
            func,
            [n_heads as u32 * slices, 1, 1],
            [block, 1, 1],
            0,
            &kernargs![ptr qp, ptr kp, ptr vp, ptr gp, ptr bp, ptr sp, ptr op,
                       i32 nt, i32 nh, i32 qh, i32 ratio, i32 norm, f32 qs, f32 ep,
                       ptr zp, ptr nwp, f32 nep, ptr nop, ptr cwp, ptr csp],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result?;
        if let (Some((z, w, e, o)), None) = (gated_norm, fused) {
            self.gated_norm_f32_batched(output, z, w, o, n_heads, 128, e, n_tokens)?;
        }
        Ok(true)
    }

    /// Chunkwise-parallel gated DeltaNet.
    ///
    /// Drop-in for [`Self::gated_delta_net_f32_batch_seq`] — same inputs, same
    /// outputs, same in-place state advance — but the tokens inside a chunk are
    /// resolved together instead of one at a time. The serial kernel makes a
    /// batched prefill of N tokens cost N serial decodes, which is what stops
    /// speculative verify from amortizing on a stack that is mostly DeltaNet.
    ///
    /// Longer inputs are split into back-to-back chunks of `CMAX` (16); the
    /// serial depth drops by that factor rather than to one. `scratch` holds the
    /// pass-1 pair scalars and must be at least
    /// `n_heads * (2 * CMAX * CMAX + CMAX)` floats — see
    /// [`Self::gdn_chunk_scratch_floats`].
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_f32_chunk(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        gate: &GpuTensor,
        beta: &GpuTensor,
        state: &GpuTensor,
        output: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        Self::ensure_gdn_hd128(head_dim)?;
        const CMAX: usize = 16;
        let scratch_floats = Self::gdn_chunk_scratch_floats(n_heads);
        let needed = scratch_floats * 4;
        if self.gdn_chunk_scratch_bytes < needed {
            let displaced = self.gdn_chunk_scratch.take();
            self.retain_displaced_staging_scratch(displaced);
            self.gdn_chunk_scratch = Some(self.hip.malloc(needed)?);
            self.gdn_chunk_scratch_bytes = needed;
        }
        let scratch_ptr = self.gdn_chunk_scratch.as_ref().unwrap().as_ptr();
        self.ensure_kernel(
            "gdn_chunk_pairs",
            kernels::GATED_DELTA_NET_CHUNK_SRC,
            "gdn_chunk_pairs",
        )?;
        self.ensure_kernel(
            "gated_delta_net_f32_chunk",
            kernels::GATED_DELTA_NET_CHUNK_SRC,
            "gated_delta_net_f32_chunk",
        )?;

        let bytes = crate::profile::gated_delta_net_f32_bytes(n_tokens, n_heads, head_dim);
        let timer =
            crate::profile::begin_timer(&self.hip, "deltanet", "gated_delta_net_f32_chunk", bytes);
        let result = (|| -> HipResult<()> {
            let mut t0 = 0usize;
            while t0 < n_tokens {
                let c = CMAX.min(n_tokens - t0);
                // Scratch is laid out kk | kq | lcum, each sized for the WIDEST
                // chunk so the offsets never move between sub-chunks.
                let kkp = scratch_ptr;
                let kqp = unsafe { (scratch_ptr as *mut f32).add(n_heads * CMAX * CMAX) }
                    as *mut std::ffi::c_void;
                let lcp = unsafe { (scratch_ptr as *mut f32).add(2 * n_heads * CMAX * CMAX) }
                    as *mut std::ffi::c_void;
                let (qp, kp, vp) = (q.buf.as_ptr(), k.buf.as_ptr(), v.buf.as_ptr());
                let (gp, bp) = (gate.buf.as_ptr(), beta.buf.as_ptr());
                let (sp, op) = (state.buf.as_ptr(), output.buf.as_ptr());
                let (t0i, ci) = (t0 as i32, c as i32);
                let (nh, hd) = (n_heads as i32, head_dim as i32);
                self.launch_kernargs(
                    "gdn_chunk_pairs",
                    [n_heads as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &kernargs![ptr qp, ptr kp, ptr gp, ptr kkp, ptr kqp, ptr lcp,
                               i32 t0i, i32 ci, i32 nh, i32 hd],
                )?;
                self.launch_kernargs(
                    "gated_delta_net_f32_chunk",
                    [n_heads as u32, (128 / 4) as u32, 1],
                    [32, 1, 1],
                    0,
                    &kernargs![ptr qp, ptr kp, ptr vp, ptr bp, ptr kkp, ptr kqp, ptr lcp,
                               ptr sp, ptr op, i32 t0i, i32 ci, i32 nh, i32 hd],
                )?;
                t0 += c;
            }
            Ok(())
        })();
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Float count [`Self::gated_delta_net_f32_chunk`] needs for `scratch`.
    pub fn gdn_chunk_scratch_floats(n_heads: usize) -> usize {
        const CMAX: usize = 16;
        n_heads * (2 * CMAX * CMAX + CMAX)
    }

    #[cfg(feature = "deltanet")]
    pub fn gated_delta_net_f32_routed_batch_seq(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        gate: &GpuTensor,
        beta: &GpuTensor,
        state_ptrs: &GpuTensor,
        row_session_indices: &GpuTensor,
        output: &GpuTensor,
        ptr_layer_stride: usize,
        delta_layer_index: usize,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        n_sessions: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        Self::ensure_gdn_hd128(head_dim)?;
        // Oracle swap: identical signature, routing and lane mapping; `double` tile
        // and arithmetic. Off by default and slow by design — it exists to
        // measure how far this f32 path drifts, since every FP16-vs-FP32 state
        // figure is quoted against it.
        static F64_ORACLE_ROUTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let f64_oracle = *F64_ORACLE_ROUTED.get_or_init(|| {
            matches!(
                std::env::var("HIPFIRE_DN_STATE_F64_ORACLE").ok().as_deref(),
                Some("1") | Some("on") | Some("true") | Some("yes")
            )
        });
        let kname = if f64_oracle {
            "gated_delta_net_f64acc_routed_batch_seq"
        } else {
            "gated_delta_net_f32_routed_batch_seq"
        };
        self.ensure_kernel(
            kname,
            if f64_oracle {
                kernels::GATED_DELTA_NET_F64ACC_ROUTED_BATCH_SEQ_SRC
            } else {
                kernels::GATED_DELTA_NET_F32_ROUTED_BATCH_SEQ_SRC
            },
            kname,
        )?;
        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let vp = v.buf.as_ptr();
        let gp = gate.buf.as_ptr();
        let bp = beta.buf.as_ptr();
        let spp = state_ptrs.buf.as_ptr();
        let rsp = row_session_indices.buf.as_ptr();
        let op = output.buf.as_ptr();
        let ptr_stride = ptr_layer_stride as i32;
        let layer = delta_layer_index as i32;
        let nt = n_tokens as i32;
        let nh = n_heads as i32;
        let hd = head_dim as i32;
        let bytes = crate::profile::gated_delta_net_f32_bytes(n_tokens, n_heads, head_dim);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "deltanet",
            "gated_delta_net_f32_routed_batch_seq",
            bytes,
        );
        let n_tiles = (128 / 4) as u32;
        let result = self.launch_kernargs(
            kname,
            [n_heads as u32, n_tiles, n_sessions as u32],
            [32, 1, 1],
            0,
            &kernargs![
                ptr qp, ptr kp, ptr vp, ptr gp, ptr bp, ptr spp, ptr rsp, ptr op,
                i32 ptr_stride, i32 layer, i32 nt, i32 nh, i32 hd
            ],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// FP32 tree-aware DeltaNet replay — the tree path for FP32 state.
    ///
    /// DFS order, each token reading its parent's tape slot (or `s_init` at a
    /// root, `parent_indices[t] < 0`), persist-writing its post-update tile so
    /// children see the parent rather than the previous sibling. `s_init` is
    /// READ-ONLY; the caller replays the accepted spine linearly afterwards to
    /// advance the persistent state.
    ///
    /// Tape layout (caller responsibility):
    /// - `s_tape`:         `[n_tokens × n_heads × HD × HD]` f32 (scratch)
    /// - `parent_indices`: `[n_tokens]` i32 (`ddtree::linearize_tree`; spine is
    ///   `[-1, 0, 1, 2, ...]`)
    ///
    /// The tape is 4x the Q8 tape. [`Self::gated_delta_net_f16_tree_batch_seq`]
    /// halves it when the tree is wide enough for that to matter.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_f32_tree_batch_seq(
        &mut self,
        q_batch: &GpuTensor,
        k_batch: &GpuTensor,
        v_batch: &GpuTensor,
        gate_batch: &GpuTensor,
        beta_batch: &GpuTensor,
        s_init: &GpuTensor,
        s_tape: &GpuTensor,
        parent_indices: &GpuTensor,
        output_batch: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        Self::ensure_gdn_hd128(head_dim)?;
        self.ensure_kernel(
            "gated_delta_net_f32_tree",
            kernels::GATED_DELTA_NET_F32_TREE_SRC,
            "gated_delta_net_f32_tree",
        )?;

        let n_tiles = (128 / 4) as u32;

        let qp = q_batch.buf.as_ptr();
        let kp = k_batch.buf.as_ptr();
        let vp = v_batch.buf.as_ptr();
        let gp = gate_batch.buf.as_ptr();
        let bp = beta_batch.buf.as_ptr();
        let sip = s_init.buf.as_ptr();
        let stp = s_tape.buf.as_ptr();
        let pp = parent_indices.buf.as_ptr();
        let op = output_batch.buf.as_ptr();
        let nt = n_tokens as i32;
        let nh = n_heads as i32;
        let hd = head_dim as i32;

        let bytes = crate::profile::gated_delta_net_f32_bytes(n_tokens, n_heads, head_dim);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "deltanet",
            "gated_delta_net_f32_tree_batch_seq",
            bytes,
        );
        let result = self.launch_kernargs(
            "gated_delta_net_f32_tree",
            [n_heads as u32, n_tiles, 1],
            [32, 1, 1],
            0,
            &kernargs![
                ptr qp, ptr kp, ptr vp, ptr gp, ptr bp, ptr sip, ptr stp,
                ptr pp, ptr op, i32 nt, i32 nh, i32 hd
            ],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// FP16 tree-aware DeltaNet replay — the tree half of the f16 state path.
    ///
    /// Identical to [`Self::gated_delta_net_f32_tree_batch_seq`] except BOTH
    /// `s_init` and the tape are `_Float16`, matching
    /// [`Self::gated_delta_net_f16_batch_seq`]: under FP16 state the persistent
    /// S matrix is itself f16. Storage f16, arithmetic FP32.
    ///
    /// Layout: `s_init` is `[n_heads × HD × HD]` f16 and `s_tape` is
    /// `[n_tokens × n_heads × HD × HD]` f16 — HALF the bytes of the f32 entry
    /// point in both cases, which the caller must size for.
    ///
    /// Costs one f16 rounding per tape round-trip, accumulating with tree DEPTH.
    /// Not byte-exact against the linear FP32 kernel; against the f16 LINEAR
    /// kernel on a spine it is exact.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_f16_tree_batch_seq(
        &mut self,
        q_batch: &GpuTensor,
        k_batch: &GpuTensor,
        v_batch: &GpuTensor,
        gate_batch: &GpuTensor,
        beta_batch: &GpuTensor,
        s_init: &GpuTensor,
        s_tape: &GpuTensor,
        parent_indices: &GpuTensor,
        output_batch: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        Self::ensure_gdn_hd128(head_dim)?;
        // Same accessor as the live and routed kernels — tree replay must round
        // identically to the path it reproduces, or spec-decode is not lossless.
        let sr = fp16_state_dither() as i32;
        self.ensure_kernel(
            "gated_delta_net_f16_tree",
            kernels::GATED_DELTA_NET_F16_TREE_SRC,
            "gated_delta_net_f16_tree",
        )?;

        let n_tiles = (128 / 4) as u32;

        let qp = q_batch.buf.as_ptr();
        let kp = k_batch.buf.as_ptr();
        let vp = v_batch.buf.as_ptr();
        let gp = gate_batch.buf.as_ptr();
        let bp = beta_batch.buf.as_ptr();
        let sip = s_init.buf.as_ptr();
        let stp = s_tape.buf.as_ptr();
        let pp = parent_indices.buf.as_ptr();
        let op = output_batch.buf.as_ptr();
        let nt = n_tokens as i32;
        let nh = n_heads as i32;
        let hd = head_dim as i32;

        let bytes = crate::profile::gated_delta_net_f32_bytes(n_tokens, n_heads, head_dim);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "deltanet",
            "gated_delta_net_f16_tree_batch_seq",
            bytes,
        );
        let result = self.launch_kernargs(
            "gated_delta_net_f16_tree",
            [n_heads as u32, n_tiles, 1],
            [32, 1, 1],
            0,
            &kernargs![
                ptr qp, ptr kp, ptr vp, ptr gp, ptr bp, ptr sip, ptr stp,
                ptr pp, ptr op, i32 nt, i32 nh, i32 hd, i32 sr
            ],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Routed FP16-state DeltaNet for independent sessions — the f16
    /// counterpart of [`Self::gated_delta_net_f32_routed_batch_seq`], with the
    /// same argument order.
    ///
    /// This is where f16 earns its keep. State is per-SEQUENCE, so its footprint
    /// scales with concurrency, and this is the cross-session batched path: one
    /// state per session behind `state_ptrs`, so halving each halves the whole
    /// fleet's resident state.
    ///
    /// The pointers in `state_ptrs` must address **f16** buffers — half the f32
    /// stride. Passing f32 state here reads every element at the wrong offset,
    /// which is why the state's precision and this kernel are chosen together.
    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_f16_routed_batch_seq(
        &mut self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        gate: &GpuTensor,
        beta: &GpuTensor,
        state_ptrs: &GpuTensor,
        row_session_indices: &GpuTensor,
        output: &GpuTensor,
        ptr_layer_stride: usize,
        delta_layer_index: usize,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        n_sessions: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        Self::ensure_gdn_hd128(head_dim)?;
        self.ensure_kernel(
            "gated_delta_net_f16_routed_batch_seq",
            kernels::GATED_DELTA_NET_F16_ROUTED_BATCH_SEQ_SRC,
            "gated_delta_net_f16_routed_batch_seq",
        )?;
        let qp = q.buf.as_ptr();
        let kp = k.buf.as_ptr();
        let vp = v.buf.as_ptr();
        let gp = gate.buf.as_ptr();
        let bp = beta.buf.as_ptr();
        let spp = state_ptrs.buf.as_ptr();
        let rsp = row_session_indices.buf.as_ptr();
        let op = output.buf.as_ptr();
        let ptr_stride = ptr_layer_stride as i32;
        let layer = delta_layer_index as i32;
        let nt = n_tokens as i32;
        let nh = n_heads as i32;
        let hd = head_dim as i32;
        // Same env as the single-session f16 path; read here so no caller changes.
        let sr = fp16_state_dither() as i32;
        let bytes = crate::profile::gated_delta_net_f32_bytes(n_tokens, n_heads, head_dim);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "deltanet",
            "gated_delta_net_f16_routed_batch_seq",
            bytes,
        );
        let n_tiles = (128 / 4) as u32;
        let result = self.launch_kernargs(
            "gated_delta_net_f16_routed_batch_seq",
            [n_heads as u32, n_tiles, n_sessions as u32],
            [32, 1, 1],
            0,
            &kernargs![
                ptr qp, ptr kp, ptr vp, ptr gp, ptr bp, ptr spp, ptr rsp, ptr op,
                i32 ptr_stride, i32 layer, i32 nt, i32 nh, i32 hd, i32 sr
            ],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Linear DeltaNet recurrence with the persistent S state stored as f16 —
    /// the sanctioned half-precision state path.
    ///
    /// Drop-in for [`Self::gated_delta_net_f32_batch_seq`] with one difference
    /// the caller must honour: `state` is `[n_heads × HD × HD]` **f16**, half
    /// the bytes. Everything else — argument order, output layout, arithmetic
    /// precision — is identical, because only the storage format changes.
    ///
    /// Unlike the Q8 state path this replaces, there is no scales tensor and no
    /// `s_ef_residual` accumulator, so it is deterministic and a spec-decode
    /// snapshot restores exactly what it saved.
    ///
    /// `HIPFIRE_DN_STATE_FP16_DITHER=1` (default off) narrows with a dither
    /// instead of round-to-nearest, to break the bias that compounds across
    /// decode steps — the state is re-narrowed once per call and a decode call
    /// carries one token. The dither hashes the value's own bits with the
    /// element index, NOT a counter or a carried RNG, so the store stays a pure
    /// function of its input and the snapshot property above still holds. That
    /// is the difference from the Q8 path's stochastic rounding, which was
    /// removed precisely because it broke it.
    /// Widen the f16 DeltaNet S state into an f32 shadow. Exact.
    ///
    /// `n` counts ELEMENTS. The f16 state is allocated as `DType::Raw` with the
    /// shape in elements and 2 bytes each (state.rs), so `buf.size() / 2` is the
    /// only safe element count — `shape * 4` mis-sizes it by 2x.
    #[cfg(feature = "deltanet")]
    pub fn dn_state_widen_f16_f32(
        &mut self,
        src: &GpuTensor,
        dst: &GpuTensor,
        n: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "dn_state_widen_f16_f32",
            kernels::DN_STATE_PRECISION_SRC,
            "dn_state_widen_f16_f32",
        )?;
        let sp = src.buf.as_ptr();
        let dp = dst.buf.as_ptr();
        let nn = n as i32;
        self.launch_kernargs(
            "dn_state_widen_f16_f32",
            [n.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr sp, ptr dp, i32 nn],
        )
    }

    /// Narrow an f32 DeltaNet S shadow back into the persistent f16 state,
    /// reproducing `gated_delta_net_f16`'s own narrowing bit-for-bit.
    ///
    /// Uses the same dither setting as the kernels (`fp16_state_dither()`), and
    /// the same head-relative index derivation. Getting either wrong fixes the
    /// rounding CADENCE and still leaves the paths numerically apart.
    #[cfg(feature = "deltanet")]
    pub fn dn_state_narrow_f32_f16(
        &mut self,
        src: &GpuTensor,
        dst: &GpuTensor,
        n: usize,
        elems_per_head: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "dn_state_narrow_f32_f16",
            kernels::DN_STATE_PRECISION_SRC,
            "dn_state_narrow_f32_f16",
        )?;
        let sp = src.buf.as_ptr();
        let dp = dst.buf.as_ptr();
        let nn = n as i32;
        let eph = elems_per_head as i32;
        let sr = fp16_state_dither() as i32;
        self.launch_kernargs(
            "dn_state_narrow_f32_f16",
            [n.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &kernargs![ptr sp, ptr dp, i32 nn, i32 eph, i32 sr],
        )
    }

    #[cfg(feature = "deltanet")]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_delta_net_f16_batch_seq(
        &mut self,
        q_batch: &GpuTensor,
        k_batch: &GpuTensor,
        v_batch: &GpuTensor,
        gate_batch: &GpuTensor,
        beta_batch: &GpuTensor,
        state: &GpuTensor,
        output_batch: &GpuTensor,
        n_tokens: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        Self::ensure_gdn_hd128(head_dim)?;
        self.ensure_kernel(
            "gated_delta_net_f16",
            kernels::GATED_DELTA_NET_F16_SRC,
            "gated_delta_net_f16",
        )?;

        let n_tiles = (128 / 4) as u32;

        let qp = q_batch.buf.as_ptr();
        let kp = k_batch.buf.as_ptr();
        let vp = v_batch.buf.as_ptr();
        let gp = gate_batch.buf.as_ptr();
        let bp = beta_batch.buf.as_ptr();
        let sp = state.buf.as_ptr();
        let op = output_batch.buf.as_ptr();
        let nt = n_tokens as i32;
        let nh = n_heads as i32;
        let hd = head_dim as i32;
        let sr = fp16_state_dither() as i32;

        let bytes = crate::profile::gated_delta_net_f32_bytes(n_tokens, n_heads, head_dim);
        let timer = crate::profile::begin_timer(
            &self.hip,
            "deltanet",
            "gated_delta_net_f16_batch_seq",
            bytes,
        );
        let result = self.launch_kernargs(
            "gated_delta_net_f16",
            [n_heads as u32, n_tiles, 1],
            [32, 1, 1],
            0,
            &kernargs![
                ptr qp, ptr kp, ptr vp, ptr gp, ptr bp, ptr sp, ptr op,
                i32 nt, i32 nh, i32 hd, i32 sr
            ],
        );
        if let Some(t) = timer {
            t.finish(&self.hip);
        }
        result
    }

    /// Gated linear-recurrence scan forward (fp32). `g`,`u`,`h_out`: `[seq*D]`
    /// row-major (time-major: index `t*D+c`). `h[t]=g[t]*h[t-1]+(1-g[t])*u[t]`,
    /// `h[-1]=0`. One thread per channel `c`, sequential over time; no shared mem.
    pub fn gated_scan_fwd(
        &mut self,
        g: &GpuTensor,
        u: &GpuTensor,
        h_out: &GpuTensor,
        seq: usize,
        d: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gated_scan_fwd",
            kernels::GATED_SCAN_TRAIN_SRC,
            "gated_scan_fwd",
        )?;
        let func = &self.functions["gated_scan_fwd"];
        let mut gp = g.buf.as_ptr();
        let mut up = u.buf.as_ptr();
        let mut hp = h_out.buf.as_ptr();
        let mut s = seq as i32;
        let mut dd = d as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut gp as *mut _ as *mut c_void,
            &mut up as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut dd as *mut _ as *mut c_void,
        ];
        let blocks = (d as u32).div_ceil(256);
        unsafe {
            self.hip.launch_kernel(
                func,
                [blocks, 1, 1],
                [256, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
    /// Gated linear-recurrence scan backward (fp32). Given `d_hout`=dL/dh[t] for
    /// every t, produces `d_g`,`d_u` (`[seq*D]`). Reverse scan, one thread per
    /// channel; `h_out` is the forward output (needed for `h[t-1]`). No shared mem.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_scan_bwd(
        &mut self,
        g: &GpuTensor,
        u: &GpuTensor,
        h_out: &GpuTensor,
        d_hout: &GpuTensor,
        d_g: &GpuTensor,
        d_u: &GpuTensor,
        seq: usize,
        d: usize,
    ) -> HipResult<()> {
        self.bind_thread()?;
        self.ensure_kernel(
            "gated_scan_bwd",
            kernels::GATED_SCAN_TRAIN_SRC,
            "gated_scan_bwd",
        )?;
        let func = &self.functions["gated_scan_bwd"];
        let mut gp = g.buf.as_ptr();
        let mut up = u.buf.as_ptr();
        let mut hp = h_out.buf.as_ptr();
        let mut dhp = d_hout.buf.as_ptr();
        let mut dgp = d_g.buf.as_ptr();
        let mut dup = d_u.buf.as_ptr();
        let mut s = seq as i32;
        let mut dd = d as i32;
        let mut params: Vec<*mut c_void> = vec![
            &mut gp as *mut _ as *mut c_void,
            &mut up as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut dhp as *mut _ as *mut c_void,
            &mut dgp as *mut _ as *mut c_void,
            &mut dup as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut dd as *mut _ as *mut c_void,
        ];
        let blocks = (d as u32).div_ceil(256);
        unsafe {
            self.hip.launch_kernel(
                func,
                [blocks, 1, 1],
                [256, 1, 1],
                0,
                self.stream_ref(),
                &mut params,
            )
        }
    }
}
