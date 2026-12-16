// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

//! Gated DeltaNet layer for qwen4_exp — scratch, state, and the decode step.
//!
//! Every kernel this needs already exists and is exercised at exactly this
//! model's geometry (Qwen3.8-27B ships 16 QK / 48 V heads at head_dim 128, conv
//! kernel 4). The only compute delta is the output gate, which qwen4_exp sets to
//! sigmoid where Qwen3.5/3.8 use silu — supplied by `gated_norm_sigmoid_f32`.
//!
//! So this drives the rdna kernels directly rather than threading a qwen4_exp flag
//! through qwen35's driver. That driver calls `gated_norm_f32` at **8 sites across
//! 6 files**, every one on a shipping Qwen3.5/3.8 hot path, and widening it for a
//! second family is the tax the separate-crate decision exists to avoid. The cost
//! of this route is the scratch and state bookkeeping below; the benefit is that
//! nothing shipping changes.
//!
//! Deliberately independent of the serving tier: this is a layer step over GPU
//! tensors, so it does not wait on the `ServingFactory`-vs-ladder decision.

use crate::config::Qwen4ExpConfig;
use hipfire_rdna::{DType, Gpu, GpuTensor, HipResult};
use hipfire_runtime::weights::{weight_gemv, weight_gemv_shared_x, WeightTensor};

/// Per-layer weights, already resident.
pub struct GdnWeights {
    /// `[qkv_dim, hidden]` — Q and K at the key span, V at the value span.
    pub in_proj_qkv: WeightTensor,
    /// `[z_dim, hidden]` — the output gate, spanning V.
    pub in_proj_z: WeightTensor,
    /// `[value_heads, hidden]` each.
    pub in_proj_a: WeightTensor,
    pub in_proj_b: WeightTensor,
    /// `[qkv_dim, 1, conv_kernel]`, flattened.
    pub conv_weight: GpuTensor,
    /// `[value_heads]` each.
    pub a_log: GpuTensor,
    pub dt_bias: GpuTensor,
    /// `[value_head_dim]` — per-head RMSNorm, applied PLAIN (ones-init), unlike
    /// this family's other norm which carries a `+1`.
    pub norm_weight: GpuTensor,
    /// `[hidden, z_dim]`
    pub out_proj: WeightTensor,
    /// Imported LoRA deltas on `out_proj` (empty: none).
    pub lora: crate::lora::SiteLoras,
    /// `in_proj_a` over `in_proj_b` (`[2 * value_heads, hidden]`) when both are
    /// Oq8G256: decode runs them as one GEMV (see [`GdnWeights::fuse_ab`]).
    pub in_proj_ab: Option<WeightTensor>,
    /// `in_proj_qkv` over `in_proj_z` when both are plain Qtip4G256 of one K:
    /// the owning buffer, with `in_proj_qkv` / `in_proj_z` views into it, so
    /// decode runs both as one GEMV (see [`GdnWeights::fuse_qkvz`]).
    pub in_proj_qkvz: Option<WeightTensor>,
}

/// Recurrent state for one sequence in one layer.
pub struct GdnState {
    /// `[value_heads, key_head_dim, value_head_dim]` f32.
    pub recurrent: GpuTensor,
    /// `[qkv_dim, conv_kernel - 1]` f32 ring.
    pub conv: GpuTensor,
}

impl GdnState {
    pub fn zeros(gpu: &mut Gpu, cfg: &Qwen4ExpConfig) -> HipResult<Self> {
        let d = &cfg.deltanet;
        Ok(Self {
            recurrent: gpu.zeros(
                &[d.value_heads * d.key_head_dim * d.value_head_dim],
                DType::F32,
            )?,
            conv: gpu.zeros(&[d.qkv_dim() * (d.conv_kernel - 1)], DType::F32)?,
        })
    }
}

/// Reusable per-step buffers. Allocated once per sequence, not per layer — the
/// layers run one at a time and none of this survives the step.
pub struct GdnScratch {
    /// `qkv` then `z`, one buffer (the fused GEMV's output); both are views.
    qkvz: GpuTensor,
    qkv: GpuTensor,
    z: GpuTensor,
    a: GpuTensor,
    b: GpuTensor,
    alpha: GpuTensor,
    beta: GpuTensor,
    q_raw: GpuTensor,
    k_raw: GpuTensor,
    v: GpuTensor,
    q: GpuTensor,
    k: GpuTensor,
    attn: GpuTensor,
    gated: GpuTensor,
}

impl GdnScratch {
    pub fn new(gpu: &mut Gpu, cfg: &Qwen4ExpConfig) -> HipResult<Self> {
        let d = &cfg.deltanet;
        let k_span = d.key_heads * d.key_head_dim;
        let v_span = d.z_dim();
        let f32z = |g: &mut Gpu, n: usize| g.zeros(&[n], DType::F32);
        // One buffer: alpha, then beta as a view of its second half (not freed).
        let alpha = f32z(gpu, 2 * d.value_heads)?;
        let beta = alpha.sub_offset(d.value_heads, d.value_heads);
        let qkvz = f32z(gpu, d.qkv_dim() + v_span)?;
        Ok(Self {
            qkv: qkvz.sub_offset(0, d.qkv_dim()),
            z: qkvz.sub_offset(d.qkv_dim(), v_span),
            qkvz,
            a: f32z(gpu, d.value_heads)?,
            b: f32z(gpu, d.value_heads)?,
            alpha,
            beta,
            q_raw: f32z(gpu, k_span)?,
            k_raw: f32z(gpu, k_span)?,
            v: f32z(gpu, v_span)?,
            // Q and K are repeat-interleaved up to the VALUE head count before the
            // recurrence, so these are v_span wide, not k_span.
            q: f32z(gpu, v_span)?,
            k: f32z(gpu, v_span)?,
            attn: f32z(gpu, v_span)?,
            gated: f32z(gpu, v_span)?,
        })
    }
}

/// One decode step through a Gated DeltaNet layer.
///
/// `x` is `[hidden]` (the gated residual's collapsed read), `y` is `[hidden]`.
/// `state` is advanced in place.
///
/// Sequence, matching the reference and qwen35's driver:
/// project → gates → causal conv + SiLU + split → QK L2-norm & scale →
/// repeat-interleave Q/K to the V head count → recurrence → gated norm → out.
pub fn gdn_decode_step(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &GdnWeights,
    s: &mut GdnScratch,
    st: &mut GdnState,
    x: &GpuTensor,
    y: &GpuTensor,
) -> HipResult<()> {
    let d = &cfg.deltanet;
    let hd = d.key_head_dim;

    // a and b land straight in alpha/beta, which the gate kernel rewrites in
    // place; `beta` is the second half of `alpha`'s buffer, so the fused a|b
    // weight fills both with one GEMV.
    // A capture keys on each weight's own pointer: keep qkv and z apart then.
    let mut outs = match w
        .in_proj_qkvz
        .as_ref()
        .filter(|_| gpu.active_capture.is_none())
    {
        Some(qkvz) => vec![(qkvz, &s.qkvz)],
        None => vec![(&w.in_proj_qkv, &s.qkv), (&w.in_proj_z, &s.z)],
    };
    match &w.in_proj_ab {
        Some(ab) => outs.push((ab, &s.alpha)),
        None => outs.extend([(&w.in_proj_a, &s.alpha), (&w.in_proj_b, &s.beta)]),
    }
    weight_gemv_shared_x(gpu, x, &outs)?;

    if gdn_prep_ok(cfg) {
        // The four launches below as one, bit-identical.
        gpu.gdn_decode_prep_f32(
            &s.q,
            &s.k,
            &s.v,
            &s.qkv,
            &w.conv_weight,
            &st.conv,
            &s.beta,
            &s.alpha,
            &w.dt_bias,
            &w.a_log,
            d.key_heads,
            d.value_heads,
            hd,
            1.0 / (hd as f32).sqrt(),
            cfg.rms_norm_eps,
            1,
            None,
        )?;
        return gdn_decode_finish(gpu, cfg, w, s, st, y);
    }

    // beta = sigmoid(b); alpha = softplus(a + dt_bias) * -exp(A_log).
    gpu.fused_sigmoid_alpha_gate_f32(&s.beta, &s.alpha, &w.dt_bias, &w.a_log, d.value_heads)?;

    // Causal depthwise conv + SiLU, splitting the fused projection into Q, K at
    // the key span and V at the value span. UNDILATED — unlike the PLE conv in the
    // same model, which is dilated by ngram_size.
    gpu.conv1d_silu_split_f32(
        &s.q_raw,
        &s.k_raw,
        &s.v,
        &s.qkv,
        &w.conv_weight,
        &st.conv,
        d.key_heads * hd,
        d.z_dim(),
    )?;

    gpu.fused_qk_l2_norm_scale_f32(
        &s.q_raw,
        &s.k_raw,
        d.key_heads,
        hd,
        1.0 / (hd as f32).sqrt(),
        cfg.rms_norm_eps,
    )?;

    // 48 V heads over 16 QK heads: Q and K are materialised up to the V count
    // before the recurrence, which is what makes the kernel's uniform-head
    // assumption hold.
    let ratio = d.value_per_key();
    if ratio > 1 {
        gpu.repeat_interleave_qk_f32(&s.q_raw, &s.k_raw, &s.q, &s.k, d.key_heads, ratio, hd)?;
    } else {
        let bytes = d.key_heads * hd * 4;
        gpu.memcpy_dtod_auto(&s.q.buf, &s.q_raw.buf, bytes)?;
        gpu.memcpy_dtod_auto(&s.k.buf, &s.k_raw.buf, bytes)?;
    }
    gdn_decode_finish(gpu, cfg, w, s, st, y)
}

/// Whether [`Gpu::gdn_decode_prep_f32`] covers this geometry (and
/// `HIPFIRE_QWEN4EXP_GDN_PREP=0`, the debug A/B, is not set).
pub(crate) fn gdn_prep_ok(cfg: &Qwen4ExpConfig) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let d = &cfg.deltanet;
    let hd = d.key_head_dim;
    *ON.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_GDN_PREP").as_deref() != Ok("0"))
        && hd == d.value_head_dim
        && hd % 32 == 0
        && hd <= 256
        && d.value_heads % d.key_heads == 0
}

/// The recurrence, output gate and `out_proj` of [`gdn_decode_step`].
fn gdn_decode_finish(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &GdnWeights,
    s: &mut GdnScratch,
    st: &mut GdnState,
    y: &GpuTensor,
) -> HipResult<()> {
    let d = &cfg.deltanet;
    gpu.gated_delta_net_f32(
        &s.q,
        &s.k,
        &s.v,
        &s.alpha,
        &s.beta,
        &st.recurrent,
        &s.attn,
        1,
        d.value_heads,
        d.value_head_dim,
    )?;

    // THE qwen4_exp delta: sigmoid, where Qwen3.5/3.8 gate with silu.
    if d.output_gate_sigmoid {
        gpu.gated_norm_sigmoid_f32(
            &s.attn,
            &s.z,
            &w.norm_weight,
            &s.gated,
            d.value_heads as i32,
            d.value_head_dim as i32,
            1,
            cfg.rms_norm_eps,
        )?;
    } else {
        // The Qwen3.5/3.8 sibling takes usize dims and no batch arg.
        gpu.gated_norm_f32(
            &s.attn,
            &s.z,
            &w.norm_weight,
            &s.gated,
            d.value_heads,
            d.value_head_dim,
            cfg.rms_norm_eps,
        )?;
    }

    weight_gemv(gpu, &w.out_proj, &s.gated, y)?;
    w.lora.apply(gpu, &s.gated, y, 1)
}

// ── GPU teardown ────────────────────────────────────────────────────────────
//
// Every `free` below DESTRUCTURES its struct exhaustively rather than naming
// fields to free. That is deliberate: a field added later fails to compile until
// someone decides what happens to it, where a `self.a; self.b;` list would just
// silently leak the new tensor. `unload` on a 360 GB model has no test that would
// catch that.

impl GdnWeights {
    /// Build `in_proj_ab` when a and b are both plain Oq8G256 of one K: rows
    /// are independent, so the concat is the two int8 planes, then the two
    /// f32 scale planes. `HIPFIRE_QWEN4EXP_GDN_AB=0` is the debug A/B.
    pub fn fuse_ab(mut self, gpu: &mut Gpu) -> HipResult<Self> {
        let (a, b) = (&self.in_proj_a, &self.in_proj_b);
        let ok = std::env::var("HIPFIRE_QWEN4EXP_GDN_AB").as_deref() != Ok("0")
            && [a, b].iter().all(|t| {
                t.gpu_dtype == DType::Oq8G256 && t.awq_scale.is_none() && t.paro.is_none()
            })
            && (a.m, a.k) == (b.m, b.k)
            && a.k % 256 == 0;
        if !ok {
            return Ok(self);
        }
        let (m, k) = (a.m, a.k);
        let (q, sc) = (m * k, m * (k / 256) * 4);
        // Raw (1-byte elements), as the Oq8G256 kernels address it.
        let cat = gpu.alloc_tensor(&[2 * (q + sc)], DType::Raw)?;
        gpu.memcpy_dtod_at_auto(&cat.buf, 0, &a.buf.buf, 0, q)?;
        gpu.memcpy_dtod_at_auto(&cat.buf, q, &b.buf.buf, 0, q)?;
        gpu.memcpy_dtod_at_auto(&cat.buf, 2 * q, &a.buf.buf, q, sc)?;
        gpu.memcpy_dtod_at_auto(&cat.buf, 2 * q + sc, &b.buf.buf, q, sc)?;
        self.in_proj_ab = Some(WeightTensor {
            buf: cat,
            gpu_dtype: DType::Oq8G256,
            m: 2 * m,
            k,
            row_stride: 0,
            paro: None,
            awq_scale: None,
        });
        Ok(self)
    }

    /// Build `in_proj_qkvz` when qkv and z are both plain Qtip4G256 of one K.
    /// Qtip4G256 is one plane of 132-byte groups, row after row, with no state
    /// crossing a group, so the concat is the two buffers end to end; the
    /// originals are freed and become views, so the weights stay one copy.
    /// `HIPFIRE_QWEN4EXP_GDN_QKVZ=0` is the debug A/B.
    pub fn fuse_qkvz(mut self, gpu: &mut Gpu) -> HipResult<Self> {
        let (a, b) = (&self.in_proj_qkv, &self.in_proj_z);
        let ok = std::env::var("HIPFIRE_QWEN4EXP_GDN_QKVZ").as_deref() != Ok("0")
            && [a, b].iter().all(|t| {
                t.gpu_dtype == DType::Qtip4G256
                    && t.awq_scale.is_none()
                    && t.paro.is_none()
                    && t.row_stride == 0
            })
            && a.k == b.k
            && a.k % 256 == 0;
        if !ok {
            return Ok(self);
        }
        let (k, row) = (a.k, (a.k / 256) * 132);
        let (qa, qb) = (a.m * row, b.m * row);
        let cat = gpu.alloc_tensor(&[qa + qb], DType::Raw)?;
        gpu.memcpy_dtod_at_auto(&cat.buf, 0, &a.buf.buf, 0, qa)?;
        gpu.memcpy_dtod_at_auto(&cat.buf, qa, &b.buf.buf, 0, qb)?;
        let view = |t: &WeightTensor, off: usize, len: usize| WeightTensor {
            buf: cat.sub_offset(off, len),
            gpu_dtype: DType::Qtip4G256,
            m: t.m,
            k,
            row_stride: 0,
            paro: None,
            awq_scale: None,
        };
        let (va, vb) = (view(a, 0, qa), view(b, qa, qb));
        let m = a.m + b.m;
        let old_a = std::mem::replace(&mut self.in_proj_qkv, va);
        let old_b = std::mem::replace(&mut self.in_proj_z, vb);
        gpu.free_tensor(old_a.buf)?;
        gpu.free_tensor(old_b.buf)?;
        self.in_proj_qkvz = Some(WeightTensor {
            buf: cat,
            gpu_dtype: DType::Qtip4G256,
            m,
            k,
            row_stride: 0,
            paro: None,
            awq_scale: None,
        });
        Ok(self)
    }

    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            in_proj_qkv,
            in_proj_z,
            in_proj_a,
            in_proj_b,
            conv_weight,
            a_log,
            dt_bias,
            norm_weight,
            out_proj,
            in_proj_ab,
            in_proj_qkvz,
            lora,
        } = self;
        lora.free(gpu);
        // With the fused buffer, qkv and z are views into it.
        let (qkv, z) = match in_proj_qkvz {
            Some(_) => (None, None),
            None => (Some(in_proj_qkv), Some(in_proj_z)),
        };
        for t in [in_proj_a, in_proj_b, out_proj]
            .into_iter()
            .chain(in_proj_ab)
            .chain(in_proj_qkvz)
            .chain(qkv)
            .chain(z)
        {
            let _ = gpu.free_tensor(t.buf);
        }
        for t in [conv_weight, a_log, dt_bias, norm_weight] {
            let _ = gpu.free_tensor(t);
        }
    }
}

impl GdnState {
    /// Make this state a copy of `src` (a session fork).
    pub fn copy_from(&self, gpu: &mut Gpu, src: &GdnState) -> hipfire_rdna::HipResult<()> {
        for (d, s) in [(&self.recurrent, &src.recurrent), (&self.conv, &src.conv)] {
            // Pool buffers can be larger than their tensor, and differ between
            // two tensors of one shape; both hold the content, so copy the min.
            gpu.memcpy_dtod_auto(&d.buf, &s.buf, d.buf.size().min(s.buf.size()))?;
        }
        Ok(())
    }

    /// Zero the recurrent state and the conv ring. A new sequence must not
    /// inherit the previous one's history — this is the whole state a GDN layer
    /// carries between tokens.
    pub fn reset(&self, gpu: &mut Gpu) -> hipfire_rdna::HipResult<()> {
        // No in-place zero primitive exists, so write host zeros over the
        // buffers. Both are small (one S matrix and one conv ring per layer) and
        // this runs once per sequence, not per token.
        for t in [&self.recurrent, &self.conv] {
            let zeros = vec![0u8; t.buf.size()];
            gpu.memcpy_htod_auto(&t.buf, &zeros)?;
        }
        Ok(())
    }

    pub fn free(self, gpu: &mut Gpu) {
        let Self { recurrent, conv } = self;
        for t in [recurrent, conv] {
            let _ = gpu.free_tensor(t);
        }
    }
}

impl GdnScratch {
    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            qkvz,
            qkv,
            z,
            a,
            b,
            alpha,
            beta,
            q_raw,
            k_raw,
            v,
            q,
            k,
            attn,
            gated,
        } = self;
        let _ = (beta, qkv, z); // views of alpha's and qkvz's buffers
        for t in [qkvz, a, b, alpha, q_raw, k_raw, v, q, k, attn, gated] {
            let _ = gpu.free_tensor(t);
        }
    }
}
