// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Generic GPU weight/embedding types and the weight-GEMV / rotation /
//! rmsnorm-fusion operations on them.
//!
//! `WeightTensor` (a GPU-resident quantized/F32 weight + its metadata),
//! `EmbeddingFormat`, `LayerWeights`, `ParoRotation`, and the dense
//! `weight_gemv*` / `rotate_x_*` / `fused_*` kernels are arch-agnostic — every
//! dense/MoE arch builds its layers from these. They historically lived in
//! `llama.rs`; relocated here as part of the de-llama-ify cleanup. The
//! llama-specific `LlamaWeights` aggregate stays in `llama.rs`.

use crate::dispatch::gemv_family;
use hip_bridge::HipResult;
use hipfire_rdna::generic_warn::{warn_generic_once, KernelMode, Quality};
use hipfire_rdna::{DType, Gpu, GpuTensor};

pub struct ParoRotation {
    pub pairs: GpuTensor, // I16 [krot, in_dim] — pair indices per rotation layer
    pub theta: GpuTensor, // F16 [krot, in_dim/2] — learned angles
    pub channel_scales: GpuTensor, // F16 [in_dim] — per-channel scaling factor alpha
    pub krot: u32,        // number of rotation layers (typically 8)
    pub group_size: u32,  // quantization group size (typically 128)
    /// True if `pairs`/`theta`/`channel_scales` are non-owning aliases into
    /// shared per-layer sidecars (e.g. MoE routed experts that share one
    /// rotation tuple across all experts in a layer). Owning ParoRotations
    /// set this to false; `WeightTensor::free_all` skips tensor frees when
    /// is_alias is true so the shared sidecars aren't double-freed.
    pub is_alias: bool,
}

pub struct WeightTensor {
    pub buf: GpuTensor,
    pub gpu_dtype: DType,  // dispatch type for kernel selection
    pub m: usize,          // output dim (rows)
    pub k: usize,          // input dim (cols)
    pub row_stride: usize, // byte stride/layout discriminator for packed formats; 0 otherwise
    /// ParoQuant Givens rotation metadata. None for all non-ParoQuant formats.
    pub paro: Option<ParoRotation>,
    /// Phase A Stage A — AWQ per-channel scale vector, length K, dtype F16.
    ///
    /// Populated by the loader when the .hfq carries a sibling sidecar tensor
    /// named `<weight>.awq_scale.weight`. The forward path (specifically the
    /// fused-rmsnorm-rotate call upstream of this linear) must apply
    /// `x[i] /= awq_scale[i]` before the rotation, completing the AWQ
    /// math `(W·s) · (x/s) = W·x`. The pre-scaling of W·s was done at
    /// quantize time (see `compute_awq_scales` in hipfire-quantize/main.rs).
    ///
    /// `None` for tensors that weren't AWQ-pre-scaled — backward-compatible
    /// with all existing .hfq files.
    pub awq_scale: Option<GpuTensor>,
}

impl WeightTensor {
    /// Free the weight buffer and any associated metadata (ParoQuant rotation,
    /// AWQ sidecar) from GPU.
    pub fn free_all(self, gpu: &mut Gpu) {
        if let Some(paro) = self.paro {
            // Aliased rotations point into shared per-layer sidecars; the owner
            // (e.g. MoeFfnWeights.paro_shared) frees them. Skip here.
            if !paro.is_alias {
                let _ = gpu.free_tensor(paro.pairs);
                let _ = gpu.free_tensor(paro.theta);
                let _ = gpu.free_tensor(paro.channel_scales);
            }
        }
        if let Some(awq) = self.awq_scale {
            let _ = gpu.free_tensor(awq);
        }
        let _ = gpu.free_tensor(self.buf);
    }
}

impl WeightTensor {
    /// Logic-free adapter to the dispatch-layer WeightRef. Wires Givens +
    /// AWQ + row_stride so GemvFamily sees everything a weight needs.
    pub fn dispatch_ref(&self) -> hipfire_dispatch::families::gemv::WeightRef<'_> {
        use hipfire_dispatch::families::gemv::{GivensRef, WeightRef};
        WeightRef {
            buf: &self.buf,
            dtype: self.gpu_dtype,
            m: self.m,
            k: self.k,
            row_stride: self.row_stride,
            rotation: self.paro.as_ref().map(|p| GivensRef {
                pairs: &p.pairs,
                theta: &p.theta,
                scales: &p.channel_scales,
                krot: p.krot as usize,
            }),
            awq_scale: self.awq_scale.as_ref(),
        }
    }
}

/// How the embedding table is stored on GPU.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EmbeddingFormat {
    F32,      // dequantized to F32, use D2D copy
    Q4K,      // raw Q4K blocks, use GPU dequant kernel
    HFQ4G256, // raw HFQ4-G256 blocks, use GPU dequant kernel
    HFQ4G128, // raw HFQ4-G128 blocks, use GPU dequant kernel
    Q8_0,     // raw Q8_0 blocks, use GPU dequant kernel
    /// Raw Oq8G256 blocks (258 B / 256), symbols in the FWHT-rotated frame; the
    /// gather rotates back per group. Measured replacement for Q8F16 on Opus
    /// bodies: same KLD at 0.44 fewer bits/weight.
    Oq8G256,
    BF16, // native bf16 table, gather+convert to F32 inline (no F32 copy)
    F16,  // native f16 table, gather+convert to F32 inline (no F32 copy)
}

pub struct LayerWeights {
    pub attn_norm: GpuTensor,
    pub wq: WeightTensor,
    pub wk: WeightTensor,
    pub wv: WeightTensor,
    pub wo: WeightTensor,
    pub q_norm: Option<GpuTensor>, // Qwen3: per-head Q normalization
    pub k_norm: Option<GpuTensor>, // Qwen3: per-head K normalization
    pub ffn_norm: GpuTensor,
    pub w_gate: WeightTensor,
    pub w_up: WeightTensor,
    pub w_down: WeightTensor,
}

/// Dispatch GEMV for a weight tensor (quantized or F32).
/// y = W * x where W is the weight tensor, x is F32 input, y is F32 output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(test)]
enum DenseGemvRoute {
    Mq6RotateThenMq6Prerotated,
    Hfq6Direct,
    Unclassified,
}

#[cfg(test)]
fn dense_gemv_route(dtype: DType) -> DenseGemvRoute {
    match dtype {
        DType::MQ6G256 => DenseGemvRoute::Mq6RotateThenMq6Prerotated,
        DType::HFQ6G256 => DenseGemvRoute::Hfq6Direct,
        _ => DenseGemvRoute::Unclassified,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DensePrerotatedGemvRoute {
    Mq6Prerotated,
    Unclassified,
}

fn dense_prerotated_gemv_route(dtype: DType) -> DensePrerotatedGemvRoute {
    match dtype {
        DType::MQ6G256 => DensePrerotatedGemvRoute::Mq6Prerotated,
        _ => DensePrerotatedGemvRoute::Unclassified,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseResidualRoute {
    Mq6RotateThenHfq6Residual,
    Hfq6ResidualDirect,
    Unclassified,
}

fn dense_residual_route(dtype: DType) -> DenseResidualRoute {
    match dtype {
        DType::MQ6G256 => DenseResidualRoute::Mq6RotateThenHfq6Residual,
        DType::HFQ6G256 => DenseResidualRoute::Hfq6ResidualDirect,
        _ => DenseResidualRoute::Unclassified,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseSwigluResidualRoute {
    Mq6RotateThenHfq6Residual,
    Unclassified,
}

fn dense_swiglu_residual_route(dtype: DType) -> DenseSwigluResidualRoute {
    match dtype {
        DType::MQ6G256 => DenseSwigluResidualRoute::Mq6RotateThenHfq6Residual,
        _ => DenseSwigluResidualRoute::Unclassified,
    }
}

/// Convert a dispatch-family error into a `HipError`, preserving the
/// capability-gap signal: every `DispatchError` variant except `Hip` means
/// "no kernel route for this (dtype, op, arch)" — so map those to
/// `HipError::unsupported` (classifiable by `is_unsupported()`), and only a
/// genuine `Hip` runtime failure to a plain error. Without this, an unsupported
/// dtype surfaced as a generic code-0 error and got mistaken for an infra crash.
fn dispatch_err_to_hip(e: hipfire_dispatch::types::DispatchError) -> hip_bridge::HipError {
    use hipfire_dispatch::types::DispatchError as DE;
    let msg = e.to_string();
    match e {
        DE::Hip(_) => hip_bridge::HipError::new(0, &msg),
        _ => hip_bridge::HipError::unsupported(&msg),
    }
}

/// Pre-flight (no-GPU, no-execute) check: would `weight_gemv` accept this weight
/// dtype, or refuse it as unsupported? Mirrors `weight_gemv`'s dispatch decision
/// exactly, so the gate can never pass something the GEMV path then rejects:
///   - rotation-free dtypes (including `BF16`) → the `run_auto` path needs a
///     `for_gemv*` kernel key.
///   - rotation-needing dtypes → either a dedicated `weight_gemv` arm (handles its
///     own rotation/quant) or the generic FWHT-G256 arm (the Layer-1 gate).
///
/// `Err(is_unsupported)` is the capability gap a caller can surface *before* the
/// expensive run instead of discovering it mid-forward (the rq-protect lm_head
/// class). The dedicated-arm list below MUST track `weight_gemv`'s match arms —
/// the `preflight_dtype_contract` test locks the two together.
pub fn gemv_dtype_supported(dtype: DType, has_awq: bool) -> Result<(), hip_bridge::HipError> {
    use hipfire_dispatch::types::{
        dtype_needs_rotation, dtype_post_rotation_variant, dtype_rotation_plan, GemvVariant,
        KernelKey, RotationPlan,
    };
    use DType::*;

    // BF16 used to short-circuit here because it had no family key and
    // `weight_gemv` special-cased it to a batch-1 WMMA GEMM. It now registers as
    // `KernelKey::GemvBf16` -> `gemv_bf16_xf32`, so it goes through the same key
    // lookup as everything else — which is what keeps this function honest.
    if !dtype_needs_rotation(dtype) {
        // run_auto path: requires a dispatch-family key for its auto variant.
        let key = match dtype_post_rotation_variant(dtype) {
            GemvVariant::Plain => KernelKey::for_gemv(dtype, GemvVariant::Plain, has_awq),
            GemvVariant::Prerotated => KernelKey::for_gemv_prerotated(dtype),
            GemvVariant::WithResidual => KernelKey::for_gemv_residual(dtype),
            GemvVariant::WithSwiGLUResidual => KernelKey::for_gemv_swiglu_residual(dtype),
        };
        return key.map(|_| ()).map_err(dispatch_err_to_hip);
    }

    // Rotation-needing dtypes reach `weight_gemv`'s match. Dedicated arms handle
    // their own rotation/quant; everything else must be FWHT-G256 for the generic
    // arm (mirrors the Layer-1 gate in that arm).
    match dtype {
        MQ8G256 | MQ4G128 | ParoQ4G128 | Oq4G256 | Oq8G256 => Ok(()),
        _ if dtype_rotation_plan(dtype) == RotationPlan::FwhtG256 => Ok(()),
        _ => Err(hip_bridge::HipError::unsupported(&format!(
            "weight_gemv: no GEMV route for dtype {dtype:?}"
        ))),
    }
}

/// Pre-flight gate over a model's weight dtypes. Returns one aggregated
/// `is_unsupported` error naming every distinct dtype the GEMV path cannot
/// dispatch, or `Ok(())` if all are supported. Call it once the model's weight
/// dtypes are known but before running the forward: it turns "panic deep in the
/// lm_head GEMV" into a single legible up-front refusal that lists the gaps.
pub fn preflight_gemv_dtypes(dtypes: &[(DType, bool)]) -> Result<(), hip_bridge::HipError> {
    let mut bad: Vec<String> = Vec::new();
    let mut seen: Vec<(DType, bool)> = Vec::new();
    for &(dtype, has_awq) in dtypes {
        if seen.contains(&(dtype, has_awq)) {
            continue;
        }
        seen.push((dtype, has_awq));
        if gemv_dtype_supported(dtype, has_awq).is_err() {
            bad.push(format!("{dtype:?}{}", if has_awq { " (awq)" } else { "" }));
        }
    }
    if bad.is_empty() {
        Ok(())
    } else {
        Err(hip_bridge::HipError::unsupported(&format!(
            "model has weight dtype(s) with no GEMV route: {}",
            bad.join(", ")
        )))
    }
}

#[cfg(test)]
mod preflight_tests {
    use super::*;

    #[test]
    fn preflight_dtype_contract() {
        // Supported set — every dtype weight_gemv accepts must pass the gate.
        // Oq4G256 / MQ4G128 are the false-negative regression guards: they are
        // rotation-needing dtypes handled by dedicated arms with NO dispatch-family
        // prerotated key, so a naive family lookup would wrongly reject them.
        for d in [
            DType::BF16,
            DType::F16,
            DType::F32,
            DType::Q8_0,
            DType::HFQ4G256,
            DType::MQ4G256,
            DType::MQ3G256,
            DType::Qtip3G256,
            DType::Qtip4G256,
            DType::MFP4G32,
            DType::MQ8G256,
            DType::MQ4G128,
            DType::ParoQ4G128,
            DType::Oq4G256,
            DType::Oq8G256,
        ] {
            assert!(
                gemv_dtype_supported(d, false).is_ok(),
                "{d:?} must be supported by weight_gemv but the gate rejected it"
            );
        }

        // No-route dtypes — must be refused with a classifiable unsupported error.
        for d in [DType::Raw, DType::W8A8Ref] {
            let e = gemv_dtype_supported(d, false).expect_err("must be unsupported");
            assert!(e.is_unsupported(), "{d:?} -> wrong error class: {e}");
        }

        // Aggregator: names every gap, classifiable.
        let e = preflight_gemv_dtypes(&[(DType::F16, false), (DType::Raw, false)])
            .expect_err("Raw makes the set unsupported");
        assert!(e.is_unsupported());
        assert!(e.message.contains("Raw"));
        // All-supported set passes.
        assert!(preflight_gemv_dtypes(&[(DType::MQ4G256, false), (DType::Oq4G256, false)]).is_ok());
    }

    /// Derived-axis cross-validation — the structural guard against the rq-protect
    /// class. The AUTHORED quant catalog (docs/model-support.toml → QUANT_TABLE)
    /// must not claim a quant is *usable* (status stable|opt-in) unless its weight
    /// dtype has a real GEMV route, as DERIVED from the dispatch code itself
    /// (`gemv_dtype_supported`). If someone adds a quant to the catalog without
    /// wiring its kernel — or removes a route a catalogued quant depends on — this
    /// fails in no-gpu-ci instead of panicking deep in the lm_head GEMV at runtime.
    ///
    /// Scope: validates the GEMV/decode + lm_head route (where rq-protect lived).
    /// qwen3.5's fused-prefill path is guarded separately by the Layer-3 loader
    /// refusal (an unknown quant_type can't load), not by this GEMV predicate.
    #[test]
    fn quant_catalog_matches_derived_gemv_routes() {
        use hipfire_model::model_support_generated::QUANT_TABLE;

        // The quant→DType bridge: the dtype each catalogued quant's weights load
        // as. Type-checked (can't name a removed DType); `None` forces an explicit
        // failure so a new catalog entry can't silently skip the route check.
        fn dtype_of(quant_name: &str) -> Option<DType> {
            Some(match quant_name {
                "bf16" => DType::BF16,
                "q8" => DType::Q8_0,
                "mq4" => DType::MQ4G256,
                "mq6" => DType::MQ6G256,
                "oq4" => DType::Oq4G256,
                "oq4+" => DType::Oq4G256,
                "oq4++" => DType::Oq4G256,
                "oq4.25++" => DType::Oq8G256,
                "oq8" => DType::Oq8G256,
                "oq8+" => DType::Oq8G256,
                "oq8++" => DType::Oq8G256,
                "mq3" => DType::MQ3G256,
                "qtip3" => DType::Qtip3G256,
                "qtip4" => DType::Qtip4G256,
                _ => return None,
            })
        }

        for q in QUANT_TABLE {
            let dt = dtype_of(q.name).unwrap_or_else(|| {
                panic!(
                    "quant `{}` is in the model-support catalog but has no DType in the \
                     derived cross-validation bridge — add it to dtype_of() and confirm \
                     gemv_dtype_supported, so the catalog can't claim an unroutable quant",
                    q.name
                )
            });
            if matches!(q.status, "stable" | "opt-in") {
                let route = gemv_dtype_supported(dt, false);
                assert!(
                    route.is_ok(),
                    "model-support.toml claims quant `{}` is `{}` (usable), but the GEMV \
                     dispatch has no route for {dt:?}: {}. Either wire the kernel or mark \
                     the quant `experimental`.",
                    q.name,
                    q.status,
                    route.unwrap_err()
                );
            }
        }
    }
}

#[inline]
fn capture_at_weight_gemv_wrapper(dtype: DType) -> bool {
    // Full-precision GEMV routes terminate in capture-aware RDNA entrypoints:
    // BF16 in `gemv_bf16_xf32` (batch 1) or `gemm_bf16_x_bf16_wmma_labeled`
    // (batched), F16 in `gemv_f16_xf32` / `gemm_f16_batched_lmhead`. The bf16
    // batch-1 tap was missing until 2026-08-07, which cost every bf16-sourced
    // calib its `mlp.down_proj` Hessian. Keeping wrapper capture enabled for either
    // would count each activation twice. Quantized routes have no universal
    // lower-level chokepoint and remain owned here.
    !matches!(dtype, DType::BF16 | DType::F16)
}

#[inline]
fn capture_at_weight_gemm_wrapper(dtype: DType) -> bool {
    // Batched BF16 reaches the same capture-aware labeled WMMA entrypoint.
    // Batched F16 instead uses `gemm_f16_x_f32_wmma`, which deliberately does
    // not capture, so its wrapper remains the owner.
    dtype != DType::BF16
}

/// `HIPFIRE_DOWN_TRACE=1` — direct check for a DOUBLE FWHT on the down_proj
/// activation. The FWHT used here is involutory, so applying it twice returns a
/// vector PROPORTIONAL to the input. Cosine similarity between `x` and the
/// rotated `xr` therefore separates the two cases cleanly:
///   |cos| ~ 1  -> xr is (a scaling of) x  => rotated twice, or not at all
///   |cos| ~ 0  -> genuinely rotated once
/// Only fires for down_proj's K, and only for the first couple of calls.
fn trace_rotation(gpu: &mut Gpu, tag: &str, w: &WeightTensor, x: &GpuTensor, xr: &GpuTensor) {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*TRACE.get_or_init(|| std::env::var("HIPFIRE_DOWN_TRACE").as_deref() == Ok("1")) {
        return;
    }
    if w.k != 17408 {
        return;
    }
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 2 {
        return;
    }
    let (a, b) = match (gpu.download_f32(x), gpu.download_f32(xr)) {
        (Ok(a), Ok(b)) => (a, b),
        _ => return,
    };
    let n = w.k.min(a.len()).min(b.len());
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for i in 0..n {
        dot += a[i] as f64 * b[i] as f64;
        na += (a[i] as f64).powi(2);
        nb += (b[i] as f64).powi(2);
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    };
    eprintln!(
        "[rot] {tag} dtype={:?} k={} awq={} |x|={:.4e} |xr|={:.4e} cos(x,xr)={:+.6} {}",
        w.gpu_dtype,
        w.k,
        w.awq_scale.is_some(),
        na.sqrt(),
        nb.sqrt(),
        cos,
        if cos.abs() > 0.9 {
            "<== DOUBLE-ROTATED or NOT rotated"
        } else {
            "(rotated once)"
        }
    );
}

/// [`weight_gemv`] for several weights reading the same `x`. The weights that
/// are Oq4G256/Oq8G256/Qtip4G256 without AWQ (one FWHT-256 sign set, so one
/// rotated `x`) share one rotation when there are two or more; the others, or
/// all of them with a calibration capture armed, run `weight_gemv` each.
pub fn weight_gemv_shared_x(
    gpu: &mut Gpu,
    x: &GpuTensor,
    outs: &[(&WeightTensor, &GpuTensor)],
) -> HipResult<()> {
    const GROUP: usize = 256;
    let k = outs.first().map_or(0, |(w, _)| w.k);
    let rotated = |w: &WeightTensor| {
        matches!(
            w.gpu_dtype,
            DType::Oq4G256 | DType::Oq8G256 | DType::Qtip4G256
        ) && w.awq_scale.is_none()
            && w.k == k
            && k % GROUP == 0
    };
    // Members outside the shared-rotation formats run on their own; the rest
    // still share one rotation (a mixed group used to give it up entirely).
    let n_rot = outs.iter().filter(|(w, _)| rotated(w)).count();
    if gpu.active_capture.is_some() || n_rot < 2 {
        for (w, y) in outs {
            weight_gemv(gpu, w, x, y)?;
        }
        return Ok(());
    }
    for (w, y) in outs.iter().filter(|(w, _)| !rotated(w)) {
        weight_gemv(gpu, w, x, y)?;
    }
    gpu.ensure_mq_signs()?;
    gpu.ensure_oq4_scratch()?;
    let xr = gpu.mq_x_rot_f32();
    gpu.rotate_x_mq(x, &xr, k)?;
    let ng = k / GROUP;
    for (w, y) in outs.iter().filter(|(w, _)| rotated(w)) {
        if w.gpu_dtype == DType::Qtip4G256 {
            gpu.gemv_qtip4g256(&w.buf, &xr, y, w.m, k)?;
        } else if w.gpu_dtype == DType::Oq4G256 {
            let ws = w.buf.sub_offset(w.m * (k / 2), w.m * ng * 4);
            gpu.gemv_oq4_grouped(&w.buf, &ws, &xr, y, w.m, k, GROUP)?;
        } else {
            let ws = w.buf.sub_offset(w.m * k, w.m * ng * 4);
            gpu.gemv_oq8_grouped(&w.buf, &ws, &xr, y, w.m, k, GROUP)?;
        }
    }
    Ok(())
}

pub fn weight_gemv(gpu: &mut Gpu, w: &WeightTensor, x: &GpuTensor, y: &GpuTensor) -> HipResult<()> {
    // Every call here is ONE column. A caller looping this over B rows re-reads
    // the whole weight once per row, which is the defect shape behind three of
    // the four ~2x wins on this model. Recording BYTES (not calls) is what makes
    // a [248320, 5120] lm_head at B calls/cycle outrank thousands of small
    // projections. Costs one relaxed atomic load when tracing is off.
    hipfire_rdna::kernel_trace::record_shape(
        "weight_gemv(1col)",
        w.m,
        w.k,
        1,
        w.buf.byte_size() as u128,
    );
    use hipfire_dispatch::context::DispatchCtx;
    use hipfire_dispatch::families::gemv::{GemvParams, WeightRef};
    use hipfire_dispatch::types::{
        dtype_needs_rotation, dtype_rotation_plan, GemvVariant, RotationPlan,
    };

    let gemv = gemv_family();
    // Calibration tap: when a Hessian/imatrix collector is armed
    // (`gpu.active_capture`) and this weight is a known target
    // (`gpu.capture_names`), accumulate the input activation. Zero-cost
    // (one `is_none()` branch) and byte-identical to the prior forward when
    // no collector is armed. Placed before `DispatchCtx::new` borrows `gpu`.
    // This is the single chokepoint that makes activation capture work for
    // every arch that routes its linears through `weight_gemv` (qwen2,
    // gemma3, minimax dense, qwen35 dense) — not just qwen35's fused kernels.
    if capture_at_weight_gemv_wrapper(w.gpu_dtype) {
        gpu.maybe_capture_activation(&w.buf, x, 1, w.k);
    }
    let ctx = DispatchCtx::new(gpu);
    // Derive from `dispatch_ref` and override only what this function handles
    // differently, so a field added to `WeightRef` later cannot be silently
    // dropped here again. `row_stride` was: this literal hardcoded 0, and Q8HFQ's
    // kernel computes `row_base = A + row * row_stride`, so every output row of
    // every q8hfq linear dotted WEIGHT ROW 0 — silently, with no error.
    //
    // `rotation`/`awq_scale` stay None on purpose: the arms below rotate `x`
    // themselves, so carrying a rotation here would apply it twice.
    let wr = WeightRef {
        rotation: None,
        awq_scale: None,
        ..w.dispatch_ref()
    };

    if !dtype_needs_rotation(w.gpu_dtype) {
        return gemv
            .run_auto(&ctx, gpu, &wr, x, y)
            .map_err(dispatch_err_to_hip);
    }

    macro_rules! xr {
        () => {{
            gpu.mq_x_rot_f32()
        }};
    }

    match w.gpu_dtype {
        // MQ8 reads from internal scratch — no rotation or x alias needed
        DType::MQ8G256 => {
            gpu.ensure_mq_signs()?;
            gemv.run_auto(&ctx, gpu, &wr, x, y)
                .map_err(|e| hip_bridge::HipError::new(0, &e.to_string()))
        }
        DType::HFQ3G256 => gpu.gemv_hfq3g256(&w.buf, x, y, w.m, w.k),
        DType::HFQ3G128 => gpu.gemv_hfq3g128(&w.buf, x, y, w.m, w.k),
        DType::HFQ2G256 => gpu.gemv_hfq2g256(&w.buf, x, y, w.m, w.k),
        DType::HFQ2G128 => gpu.gemv_hfq2g128(&w.buf, x, y, w.m, w.k),
        DType::Q4F16G64 => gpu.gemv_q4f16_g64(&w.buf, x, y, w.m, w.k),
        DType::Q4F16G32 => gpu.gemv_q4f16_g32(&w.buf, x, y, w.m, w.k),
        // MQ4G128 uses G128 rotation (rotate_x_mq_128, sign seeds 43/1043)
        DType::MQ4G128 => {
            use hipfire_dispatch::families::rotation::{RotationFamily, RotationParams};
            use std::sync::OnceLock;
            static ROTATION: OnceLock<RotationFamily> = OnceLock::new();
            let rotation = ROTATION.get_or_init(|| RotationFamily::new());
            let xr = xr!();
            rotation
                .run(
                    &ctx,
                    gpu,
                    RotationParams {
                        x,
                        x_up: None,
                        w_norm: None,
                        x_plain: &xr,
                        x_rot: &xr,
                        awq_scale: None,
                        k: w.k,
                        eps: 1e-6,
                        batch_size: 1,
                        variant: hipfire_dispatch::types::RotationVariant::PlainG128,
                        givens_pairs: None,
                        givens_theta: None,
                        givens_scales: None,
                        givens_krot: None,
                    },
                )
                .map_err(|e| hip_bridge::HipError::new(0, &e.to_string()))?;
            // xr is ALREADY FWHT-rotated by rotate_x_mq_for above. Use the
            // Prerotated GEMV directly — calling run_auto here would re-rotate
            // (dtype_rotation_plan(MQ*) != None), double-applying the involutory
            // FWHT and feeding effectively-unrotated activations to the
            // prerotated kernel (garbage logits). Mirrors master's
            // rotate_x_mq_for + gemv_*_prerotated.
            gemv.run(
                &ctx,
                gpu,
                &GemvParams {
                    w: &wr,
                    x: &xr,
                    y,
                    variant: GemvVariant::Prerotated,
                    residual: None,
                    gate: None,
                    up: None,
                },
            )
            .map_err(|e| hip_bridge::HipError::new(0, &e.to_string()))
        }
        // ParoQ4G128: Givens rotation (model-layer ParoRotation metadata) +
        // HFQ4-G128 GEMV. Uses RotationFamily::run(Givens) which calls
        // givens_rotate_to (copy_d2d + rotate in one kernel).
        DType::ParoQ4G128 => {
            use hipfire_dispatch::families::rotation::{RotationFamily, RotationParams};
            use std::sync::OnceLock;
            static ROTATION: OnceLock<RotationFamily> = OnceLock::new();
            let rotation = ROTATION.get_or_init(|| RotationFamily::new());
            let paro = w
                .paro
                .as_ref()
                .expect("ParoQ4G128 weight missing ParoRotation metadata");
            gpu.ensure_paro_scratch(w.k)?;
            let xr = GpuTensor {
                buf: unsafe { gpu.paro_x_scratch.as_ref().unwrap().buf.alias() },
                shape: vec![w.k],
                dtype: DType::F32,
            };
            rotation
                .run(
                    &ctx,
                    gpu,
                    RotationParams {
                        x,
                        x_up: None,
                        w_norm: None,
                        x_plain: &xr,
                        x_rot: &xr,
                        awq_scale: None,
                        k: w.k,
                        eps: 1e-6,
                        batch_size: 1,
                        variant: hipfire_dispatch::types::RotationVariant::Givens,
                        givens_pairs: Some(&paro.pairs),
                        givens_theta: Some(&paro.theta),
                        givens_scales: Some(&paro.channel_scales),
                        givens_krot: Some(paro.krot as usize),
                    },
                )
                .map_err(|e| hip_bridge::HipError::new(0, &e.to_string()))?;
            // After Givens rotation xr is ready; use Plain (HFQ4G128 kernel), not Prerotated.
            gemv.run(
                &ctx,
                gpu,
                &GemvParams {
                    w: &wr,
                    x: &xr,
                    y,
                    variant: GemvVariant::Plain,
                    residual: None,
                    gate: None,
                    up: None,
                },
            )
            .map_err(|e| hip_bridge::HipError::new(0, &e.to_string()))
        }
        // Opus Quant W4A4 (Oq4G256) — int4 activations + int4 weights. Distinct
        // from every other dtype here: those keep f16 activations and dequant the
        // weight in-kernel; Opus quantizes the (AWQ-divided, FWHT-rotated) x to
        // int4 at runtime then runs an integer iu4·iu4 GEMM. Decode is B=1.
        //   x → rotate_x_mq_for (x/=awq_scale if sidecar + FWHT-256) → x_rot (f32)
        //     → quantize_act_oq4 (int4 + per-group f32 scale) → gemm_oq4_grouped_wmma
        // Weight buffer holds [packed nibbles | per-group f32 scales]; the scale
        // pointer is a sub_offset view (see the qt=32 loader arm).
        DType::Oq4G256 => {
            // OP4+ decode (B=1), mq4-style W4A16: FWHT-rotate the activation, then
            // consume the f32 rotated activation DIRECTLY in gemv_oq4_grouped
            // (4-bit-resident weight unpacked inline). No quantize_act_oq4 launch
            // and no WMMA N-tile waste; reads half the bytes of OP8+.
            // GEMM stays the batched-prefill path. Matches execute_steps decode.
            const GROUP: usize = 256;
            assert_eq!(w.k % GROUP, 0, "Oq4G256 weight_gemv: K must be % 256");
            let ng = w.k / GROUP;
            gpu.ensure_mq_signs()?;
            gpu.ensure_oq4_scratch()?;
            let xr = xr!();
            rotate_x_mq_for(gpu, w, x, &xr, w.k)?;
            // HIPFIRE_OQ4_ACT4=1 (verification harness): consume the rotated
            // activation as TRUE int4 (quantize_act_oq4 → iu4·iu4 gemm at B=1)
            // instead of the default W4A16 gemv. Lets `hipfire chat` exercise the
            // full-model int4-ACTIVATION path per-token, end to end, so int4-act
            // coherence/accumulation can be compared directly against W4A16
            // (env unset). Not a serving default — the roofline (memory-capped
            // ~1.6× prefill-only) does not justify int4-act at B=1 decode.
            if std::env::var("HIPFIRE_OQ4_ACT4").as_deref() == Ok("1") {
                return gpu.gemm_oq4_grouped_act_batched(&w.buf, &xr, y, w.m, w.k, 1);
            }
            // Weight scales view: byte offset M*(K/2) into the combined buffer.
            let ws = w.buf.sub_offset(w.m * (w.k / 2), w.m * ng * 4);
            gpu.gemv_oq4_grouped(&w.buf, &ws, &xr, y, w.m, w.k, GROUP)
        }
        // W8A8 reference (decode = B=1): reuse the weight_gemm path. buf =
        // [M*K int8 | M f32]. Per-vector int8 act-quant, iu8 WMMA (B=1), rowcol dequant.
        DType::W8A8Ref => {
            hipfire_rdna::kernel_trace::record_fallback(
                "weight_gemv: W8A8 reference path (per-call scratch alloc/free)",
                &format!("{:?}", w.gpu_dtype),
            );
            warn_generic_once(
                "weight_gemv",
                "W8A8",
                KernelMode::Decode,
                &gpu.arch,
                Quality::Reference,
            );
            let xq = gpu.alloc_tensor(&[w.k], DType::Raw)?; // int8
            let xs = gpu.alloc_tensor(&[1], DType::F32)?;
            let yi = gpu.alloc_tensor(&[w.m * 4], DType::Raw)?; // int32
            let w_scale = w.buf.sub_offset(w.m * w.k, w.m * 4);
            // Fallible span in a closure so an intermediate `?` still frees the
            // per-call scratch (mirrors the Oq4/Oq8 sibling arms). This matters on
            // a faulting GPU, where these kernels DO error and would otherwise leak.
            let result: HipResult<()> = (|| {
                gpu.quantize_act_int8_per_token(x, &xq, &xs, 1, w.k)?;
                gpu.gemm_iu8_i32_wmma(&w.buf, &xq, &yi, w.m, w.k, 1)?;
                gpu.dequant_i32_rowcol(&yi, &xs, &w_scale, y, 1, w.m)?;
                Ok(())
            })();
            gpu.free_tensor(xq)?;
            gpu.free_tensor(xs)?;
            gpu.free_tensor(yi)?;
            result
        }
        // Opus Quant W8A8 (Oq8G256) — int8 activations + int8 weights, near-lossless.
        // The int8 generalization of the Oq4 arm (no nibble packing; iu8 WMMA).
        // x → rotate_x_mq_for (FWHT-256) → quantize_act_oq8 (int8 + per-group scale)
        // → gemm_oq8_grouped_wmma. Weight buffer = [int8 M*K | f32 scales M*ng].
        // The decode path (attn-output / lm_head) reaches Oq8 through
        // dispatch_ref → run_auto → GemvOq8G256Prerotated in the gemv registry;
        // generate and other direct weight_gemv callers hit this arm.
        DType::Oq8G256 => {
            // B=1 decode GEMV, mq4-style: FWHT-rotate the activation, then consume
            // the f32 rotated activation DIRECTLY in gemv_oq8_grouped (int8 weight
            // dequantized inline — W4A16 decode). No quantize_act_oq8 launch and no
            // WMMA N-tile waste; matches the execute_steps fused-decode path.
            const GROUP: usize = 256;
            assert_eq!(w.k % GROUP, 0, "Oq8G256 weight_gemv: K must be % 256");
            let ng = w.k / GROUP;
            gpu.ensure_mq_signs()?;
            gpu.ensure_oq4_scratch()?; // oq4_xr = rotate target
            let xr = xr!();
            rotate_x_mq_for(gpu, w, x, &xr, w.k)?;
            let ws = w.buf.sub_offset(w.m * w.k, w.m * ng * 4);
            gpu.gemv_oq8_grouped(&w.buf, &ws, &xr, y, w.m, w.k, GROUP)
        }
        // Compact Opus (W4 + sparse outlier overlay), G256 and G128.
        //
        // `weight_gemv` needed these because qwen4_exp's routed experts call it
        // DIRECTLY rather than through the gemv registry: its MoE does CPU top-k
        // and loops one expert at a time, so each expert is a `WeightTensor`, not
        // a registry dispatch. Without an arm here the real 180B artifact loaded
        // and then failed on the first token with "no GEMV route for dtype
        // OqCompactG128".
        //
        // Keeping compact blocks COMPACT is what makes that model fit at all:
        // expanding them to one int8 per weight added ~20 GB and OOM'd a 128 GB
        // box during load.
        DType::OqCompactG256 | DType::OqCompactG128 => {
            let group: usize = if w.gpu_dtype == DType::OqCompactG128 {
                128
            } else {
                256
            };
            let ng = w.k / group;
            let blocks = w.m * ng;
            if blocks == 0 || w.buf.byte_size() % blocks != 0 {
                return Err(hip_bridge::HipError::new(
                    0,
                    &format!(
                        "compact Opus weight_gemv: {} bytes over {blocks} blocks (M={} K={} \
                         group={group}) is not a whole block stride",
                        w.buf.byte_size(),
                        w.m,
                        w.k
                    ),
                ));
            }
            // The overlay count is per-artifact, so the stride is derived from the
            // buffer rather than assumed — a wrong stride reads the same bytes as a
            // different format and yields silent garbage.
            let block_stride = w.buf.byte_size() / blocks;
            gpu.ensure_mq_signs()?;
            if group == 128 {
                gpu.ensure_mq_signs_128()?;
            }
            gpu.ensure_oq4_scratch()?;
            let xr = xr!();
            if group == 128 {
                rotate_x_mq_128_for(gpu, w, x, &xr, w.k)?;
            } else {
                rotate_x_mq_for(gpu, w, x, &xr, w.k)?;
            }
            gpu.gemv_oq_compact_grouped_auto(&w.buf, &xr, y, w.m, w.k, group, block_stride)
        }
        // Opus Quant W8 at group 128 — the protected set under an oq8 bulk.
        // Identical to the arm above except the group and, critically, the
        // rotation BASIS: G128 weights are FWHT-128 rotated (seeds 43/1043), so
        // rotating the activation with the 256 table would apply a transform the
        // forward never inverts and read as plausible garbage, not an error.
        DType::Oq8G128 => {
            const GROUP: usize = 128;
            assert_eq!(w.k % GROUP, 0, "Oq8G128 weight_gemv: K must be % 128");
            let ng = w.k / GROUP;
            gpu.ensure_mq_signs_128()?;
            gpu.ensure_oq4_scratch()?;
            let xr = xr!();
            rotate_x_mq_128_for(gpu, w, x, &xr, w.k)?;
            let ws = w.buf.sub_offset(w.m * w.k, w.m * ng * 4);
            gpu.gemv_oq8_grouped(&w.buf, &ws, &xr, y, w.m, w.k, GROUP)
        }
        // All other FWHT-requiring dtypes (MQ4G256, MQ6G256, MQ3G256, MQ2G256,
        // MQ2G256Lloyd, MQ3G256Lloyd, MQ4G256Lloyd, MFP4G32):
        // ensure_mq_signs + rotate_x_mq_for + run_auto
        // The fused MFP4G32 optimization is handled inside
        // GemvFamily::run() -> Prerotated arm.
        _ => {
            // This generic arm FWHT-G256-rotates the activation and runs a
            // *prerotated* GEMV — it is correct ONLY for FWHT-G256 MagnumQuant-
            // family weights. Any other dtype reaching here (e.g. a quant variant
            // with no FWHT rotation plan) would have its activation rotated against
            // an unrotated weight: garbage logits, or a panic inside the prerotated
            // kernel asserting on layout/scale-tail size. Refuse honestly — a typed
            // capability gap (HipError::is_unsupported), not a crash 40 frames deep.
            // `dtype_rotation_plan` is the authority, so this gate can't drift from
            // what the rotation pipeline actually does.
            if dtype_rotation_plan(w.gpu_dtype) != RotationPlan::FwhtG256 {
                return Err(hip_bridge::HipError::unsupported(&format!(
                    "weight_gemv: no GEMV route for dtype {:?} on {} \
                     (generic arm handles FWHT-G256 MagnumQuant only)",
                    w.gpu_dtype, gpu.arch
                )));
            }
            debug_assert!(
                w.gpu_dtype != DType::Oq4G256,
                "Oq4G256 reached weight_gemv generic arm — should hit the dedicated arm"
            );
            hipfire_rdna::kernel_trace::record_fallback(
                "weight_gemv: no dedicated arm -> generic FWHT-G256 prerotated GEMV",
                &format!("{:?}", w.gpu_dtype),
            );
            if std::env::var_os("HIPFIRE_OQ4_TRACE").is_some() {
                tracing::debug!("weight_gemv generic _ => arm dtype={:?}", w.gpu_dtype);
            }
            gpu.ensure_mq_signs()?;
            let xr = xr!();
            rotate_x_mq_for(gpu, w, x, &xr, w.k)?;
            trace_rotation(gpu, "generic-_", w, x, &xr);
            // xr is ALREADY FWHT-rotated by rotate_x_mq_for above. Use the
            // Prerotated GEMV directly — calling run_auto here would re-rotate
            // (dtype_rotation_plan(MQ*) != None), double-applying the involutory
            // FWHT and feeding effectively-unrotated activations to the
            // prerotated kernel (garbage logits). Mirrors master's
            // rotate_x_mq_for + gemv_*_prerotated.
            gemv.run(
                &ctx,
                gpu,
                &GemvParams {
                    w: &wr,
                    x: &xr,
                    y,
                    variant: GemvVariant::Prerotated,
                    residual: None,
                    gate: None,
                    up: None,
                },
            )
            .map_err(dispatch_err_to_hip)
        }
    }
}

/// Fused RMSNorm + FWHT rotation for a batch of MagnumQuant GEMVs sharing x.
///
/// Replaces the split `rmsnorm_f32` + `rotate_x_for_mq` pair with a single kernel
/// launch (Phase 3.6 kernel fusion). The caller should subsequently use
/// `weight_gemv_prerotated` with the returned `Option<&GpuTensor>`:
///
/// - MQ4 `sample_weight`: launches `fused_rmsnorm_rotate_mq`, writes FWHT(rmsnorm(x))
///   into `x_rot_scratch`, returns `Some(x_rot_scratch)`.
/// - MQ8 `sample_weight`: not yet supported by the fused kernel, falls back to
///   plain `rmsnorm_f32` + `rotate_quantize_x_mq8` (the INT8 quantize step can't
///   share LDS with rmsnorm the same way). Returns `None` — MQ8 consumes the
///   internal `mq_x_q8` buffer inside `weight_gemv_prerotated`.
/// - Any other dtype: plain `rmsnorm_f32` into `tmp`, returns `None`.
/// Phase A Stage A — batched AWQ-aware dispatch helper.
///
/// Wraps `Gpu::fused_rmsnorm_rotate_mq_batched` with AWQ-aware kernel
/// selection: if the upcoming linear (`next_linear`) carries an AWQ
/// scale sidecar, dispatch the `_awq_batched` kernel which divides
/// activations by `awq_scale[i]` before the FWHT. Otherwise use the
/// standard non-AWQ kernel.
///
/// Callers in qwen35.rs forward path pass the WeightTensor of the
/// FIRST linear after the rotation (e.g. `layer.wqkv` for LinearAttention,
/// `layer.wq` for FullAttention with separate Q/K/V, `ffn.router` for
/// MoE preamble). For fused QKV: Q/K/V share the same input tensor and
/// hence the same imatrix → byte-identical AWQ scales; picking any
/// of them is mathematically correct.
pub fn fused_rmsnorm_rotate_mq_batched_for(
    gpu: &mut Gpu,
    x: &GpuTensor,
    norm_weight: &GpuTensor,
    next_linear: &WeightTensor,
    x_rot: &GpuTensor,
    k: usize,
    eps: f32,
    batch_size: usize,
) -> HipResult<()> {
    if let Some(awq) = next_linear.awq_scale.as_ref() {
        gpu.fused_rmsnorm_rotate_mq_awq_batched(x, norm_weight, awq, x_rot, k, eps, batch_size)
    } else {
        gpu.fused_rmsnorm_rotate_mq_batched(x, norm_weight, x_rot, k, eps, batch_size)
    }
}

/// Lever 1 — Fused RMSNorm + PARO4G128T per-group Givens rotation.
///
/// When `next_linear` is PARO4G128T and `HIPFIRE_PARO_FUSE_RMSNORM` is enabled
/// (default: on, opt-out with `=0`), runs a single fused kernel that produces
/// BOTH x_rot (for the immediate prerotated GEMV on next_linear) AND
/// post-rmsnorm x_norm (written into `tmp` for subsequent linears in the
/// same residual block). Saves 1 launch vs the separated rmsnorm_f32 +
/// paro4g128t_rotate path.
///
/// Returns `Some(x_rot_scratch)` if fused — caller should run
/// `gemv_paro4g128t_prerotated` for `next_linear`, then standard
/// `weight_gemv` for subsequent paro linears (they consume `tmp`).
///
/// Returns `None` if fusion was skipped (non-PARO dtype or env opt-out) —
/// in that case `tmp` contains plain rmsnorm output and caller should use
/// `weight_gemv` as usual.
pub fn fused_rmsnorm_rotate_for_paro<'a>(
    gpu: &mut Gpu,
    next_linear: &WeightTensor,
    x: &GpuTensor,
    norm_weight: &GpuTensor,
    tmp: &GpuTensor,
    x_rot_scratch: &'a GpuTensor,
    eps: f32,
) -> HipResult<Option<&'a GpuTensor>> {
    // IMPORTANT: callers chain this AFTER `fused_rmsnorm_rotate_for_mq`,
    // which already runs rmsnorm_f32 in its non-MQ fallthrough. So when we
    // return None (opt-out or wrong dtype), `tmp` already contains the
    // rmsnorm output from the prior call — DO NOT run rmsnorm_f32 again.
    //
    // STATUS: Lever 1 falsified at -2.4% on 0.8B PARO4G128T (gfx1201, 2026-05-22).
    // The single-workgroup fused kernel runs ~K-rotation serially within one block,
    // losing the M/8 cross-CU parallelism that the split rotate kernel (grid=[K/128])
    // gets for free. Saves ~10µs launch overhead but adds ~30-70µs serial rotate
    // time per call. Net loss on every site. Default OFF; explicit opt-in for
    // research / future-redesign comparison.
    let opt_in = std::env::var("HIPFIRE_PARO_FUSE_RMSNORM")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if !opt_in {
        return Ok(None);
    }
    match next_linear.gpu_dtype {
        DType::ParoQ4G128 => {
            // Fast path: fused kernel emits x_rot (for next_linear's
            // prerotated GEMV) + tmp (post-rmsnorm x for subsequent linears).
            // Math identity: the kernel computes the same rmsnorm into tmp
            // that fused_rmsnorm_rotate_for_mq's fallthrough would have, so
            // overwriting tmp here is fine.
            gpu.fused_rmsnorm_paro4g128t_rotate(
                &next_linear.buf,
                x,
                norm_weight,
                x_rot_scratch,
                Some(tmp),
                next_linear.m,
                next_linear.k,
                eps,
            )?;
            Ok(Some(x_rot_scratch))
        }
        _ => {
            // Non-PARO dtype: tmp already has rmsnorm output from prior call.
            Ok(None)
        }
    }
}

/// Dtypes whose weights live in the FWHT-rotated basis and therefore need a
/// rotated activation. The OQ family is deliberately absent: those rotate inside
/// their own GEMV rather than consuming a pre-rotated x here.
fn needs_mq_rotated_basis(dt: DType) -> bool {
    matches!(
        dt,
        DType::MQ4G256
            | DType::MQ6G256
            | DType::MQ3G256
            | DType::MQ2G256
            | DType::MQ2G256Lloyd
            | DType::MQ3G256Lloyd
            | DType::MQ4G256Lloyd
            | DType::MFP4G32
    )
}

/// Prepare the activation bases a projection GROUP consumes: the plain
/// rmsnormed x, and the FWHT-rotated x when any member needs it. Returns the
/// rotated buffer if produced, so `weight_gemv_prerotated` can pick per weight.
///
/// This was `fused_rmsnorm_rotate_for_mq`, and the name encoded the bug. It
/// decided from ONE sample weight and applied that answer to a whole group, and
/// on the MQ arm it never wrote `plain` — the underlying
/// `fused_rmsnorm_rotate_mq` has no plain output. So a group whose sample was MQ
/// left `plain` holding the PREVIOUS layer's activation, and any sibling that
/// was not MQ silently read it.
///
/// Only mixed-dtype groups are affected, which is why uniform artifacts never
/// showed it. Measured on a 2-layer fixture, mean KLD vs a bf16 reference:
/// 0.206 with the DeltaNet input group uniformly OQ4, 0.061 with it uniformly
/// Q8 — but 0.848 with a SINGLE member at Q8. The error tracks group
/// uniformity, not bit width.
///
/// Deciding per group instead means `plain` is written whenever any member is
/// unrotated, so no consumer can read a stale buffer, while a uniformly-rotated
/// group still gets the single-output fused kernel and keeps its fusion.
pub fn fused_rmsnorm_prepare_bases<'a>(
    gpu: &mut Gpu,
    group: &[&WeightTensor],
    x: &GpuTensor,
    norm_weight: &GpuTensor,
    plain: &GpuTensor,
    x_rot_scratch: &'a GpuTensor,
    eps: f32,
) -> HipResult<Option<&'a GpuTensor>> {
    // MQ8 keeps its own split path: rotate+quantize produces INT8 scratch that
    // cannot fuse with rmsnorm the same way.
    if let Some(w) = group.iter().find(|w| w.gpu_dtype == DType::MQ8G256) {
        let k = w.k;
        gpu.rmsnorm_f32(x, norm_weight, plain, eps)?;
        gpu.rotate_quantize_x_mq8(plain, k)?;
        return Ok(None);
    }
    let Some(rotated) = group
        .iter()
        .copied()
        .find(|w| needs_mq_rotated_basis(w.gpu_dtype))
    else {
        gpu.rmsnorm_f32(x, norm_weight, plain, eps)?;
        return Ok(None);
    };
    let all_rotated = group.iter().all(|w| needs_mq_rotated_basis(w.gpu_dtype));
    // AWQ-aware: when the rotated member carries a scale sidecar the kernel
    // divides by it before the FWHT, completing `(W·s)·(x/s) = W·x`. That
    // variant emits only the rotated basis, so a mixed group needs the plain one
    // written separately.
    if let Some(awq) = rotated.awq_scale.as_ref() {
        if !all_rotated {
            gpu.rmsnorm_f32(x, norm_weight, plain, eps)?;
        }
        gpu.fused_rmsnorm_rotate_mq_awq(x, norm_weight, awq, x_rot_scratch, rotated.k, eps)?;
    } else if all_rotated {
        gpu.fused_rmsnorm_rotate_mq(x, norm_weight, x_rot_scratch, rotated.k, eps)?;
    } else {
        // One pass, both bases.
        gpu.fused_rmsnorm_rotate_mq_plain(x, norm_weight, x_rot_scratch, plain, rotated.k, eps)?;
    }
    Ok(Some(x_rot_scratch))
}

/// Pre-rotate x once for a batch of MagnumQuant weight GEMVs that share the same input.
///
/// - MQ4: writes FWHT(x) into `x_rot_scratch`, returns `Some(x_rot_scratch)`.
///   Pass the returned buffer to `weight_gemv_prerotated` for each MQ4 call.
/// - MQ8: rotates+quantizes x into the GPU's internal INT8 scratch, returns `None`.
///   Subsequent `weight_gemv_prerotated` calls pick up the internal buffers automatically.
/// - Any other dtype: no-op, returns `None` (caller should use plain `x`).
///
/// `sample_weight` is any weight from the batch — only its `gpu_dtype` and `k` are read.
pub fn rotate_x_for_mq<'a>(
    gpu: &mut Gpu,
    sample_weight: &WeightTensor,
    x: &GpuTensor,
    x_rot_scratch: &'a GpuTensor,
) -> HipResult<Option<&'a GpuTensor>> {
    match sample_weight.gpu_dtype {
        DType::MQ4G256
        | DType::MQ6G256
        | DType::MQ3G256
        | DType::MQ2G256
        | DType::MQ2G256Lloyd
        | DType::MQ3G256Lloyd
        | DType::MQ4G256Lloyd
        | DType::MFP4G32 => {
            // Phase A Stage A — F2: route to AWQ variant when the
            // downstream linear (the GEMV consuming x_rot) carries an
            // `awq_scale` sidecar. `sample_weight` IS that downstream
            // linear (callers pass o_proj / out_proj here). For Stage A
            // pre-F2 quants, awq_scale is None on these tensors so the
            // non-AWQ kernel runs — byte-identical to pre-F2 behavior.
            if let Some(awq) = sample_weight.awq_scale.as_ref() {
                gpu.rotate_x_mq_awq(x, awq, x_rot_scratch, sample_weight.k)?;
            } else {
                gpu.rotate_x_mq(x, x_rot_scratch, sample_weight.k)?;
            }
            Ok(Some(x_rot_scratch))
        }
        DType::MQ8G256 => {
            gpu.rotate_quantize_x_mq8(x, sample_weight.k)?;
            Ok(None)
        }
        _ => Ok(None),
    }
}

/// Phase A Stage A — F2: standalone AWQ-aware variant of `rotate_x_mq`.
///
/// Wraps `Gpu::rotate_x_mq` / `Gpu::rotate_x_mq_awq` with AWQ-aware
/// dispatch. The `next_linear` is the downstream weight that consumes
/// `x_rot` (typically `o_proj` / `out_proj` / `down_proj`). When its
/// `awq_scale` is `Some`, dispatches the AWQ kernel which divides
/// activations by `awq_scale[i]` before the FWHT — completes the math
/// `(W·s) · (x/s) = W·x`.
///
/// Byte-identical to `Gpu::rotate_x_mq` on .hfq files without AWQ
/// sidecars (which is the only state that exists pre-F2).
pub fn rotate_x_mq_for(
    gpu: &mut Gpu,
    next_linear: &WeightTensor,
    x: &GpuTensor,
    x_rot: &GpuTensor,
    k: usize,
) -> HipResult<()> {
    if let Some(awq) = next_linear.awq_scale.as_ref() {
        gpu.rotate_x_mq_awq(x, awq, x_rot, k)
    } else {
        gpu.rotate_x_mq(x, x_rot, k)
    }
}

/// MQ4G128 activation rotate helper. Always takes the non-AWQ path —
/// no AWQ sidecar is supported for G128 weights in this PR.
/// The `_next_linear` argument is reserved for a future AWQ branch;
/// pass the upcoming weight tensor but its `awq_scale` is ignored here.
pub fn rotate_x_mq_128_for(
    gpu: &mut Gpu,
    _next_linear: &WeightTensor,
    x: &GpuTensor,
    x_rot: &GpuTensor,
    k: usize,
) -> HipResult<()> {
    // NOTE: no AWQ branch for G128. If AWQ support for MQ4G128 is added
    // in a follow-up, mirror the AWQ branch from `rotate_x_mq_for` here.
    gpu.rotate_x_mq_128(x, x_rot, k)
}

/// ParoQuant single-token rotation: read x, write Givens-rotated
/// activation to x_rot via a single out-of-place kernel. Earlier
/// versions did `copy_d2d(x → x_rot)` then `givens_rotate(x_rot)`;
/// fusing into one launch eliminates an inter-node dependency that
/// the hipGraph dependency analyzer can fail to enforce (observed
/// numerical delta direct-vs-graph on gfx1151 / HIP 7.13).
pub fn rotate_x_paro_for(
    gpu: &mut Gpu,
    paro: &ParoRotation,
    x: &GpuTensor,
    x_rot: &GpuTensor,
    k: usize,
) -> HipResult<()> {
    gpu.givens_rotate_to(
        x,
        x_rot,
        &paro.pairs,
        &paro.theta,
        &paro.channel_scales,
        1,
        k,
        paro.krot as usize,
    )
}

/// Phase A Stage A — F2: batched AWQ-aware variant of `rotate_x_mq`.
/// Grid.y is the batch dim. See `rotate_x_mq_for` for routing logic.
pub fn rotate_x_mq_batched_for(
    gpu: &mut Gpu,
    next_linear: &WeightTensor,
    x: &GpuTensor,
    x_rot: &GpuTensor,
    k: usize,
    batch_size: usize,
) -> HipResult<()> {
    if let Some(awq) = next_linear.awq_scale.as_ref() {
        gpu.rotate_x_mq_awq_batched(x, awq, x_rot, k, batch_size)
    } else {
        gpu.rotate_x_mq_batched(x, x_rot, k, batch_size)
    }
}

/// Phase A Stage A — F2: standalone AWQ-aware variant of
/// `fused_silu_mul_rotate_mq`. The `down_proj_weight` is the downstream
/// linear consuming x_rot (e.g. `w_down` / `down_proj`). When its
/// `awq_scale` is `Some`, dispatches the AWQ kernel which divides
/// silu(gate)*up by `awq_scale[i]` before the FWHT.
///
/// Byte-identical to `Gpu::fused_silu_mul_rotate_mq` on .hfq files
/// without AWQ sidecars (pre-F2 state).
pub fn fused_silu_mul_rotate_mq_for(
    gpu: &mut Gpu,
    down_proj_weight: &WeightTensor,
    gate: &GpuTensor,
    up: &GpuTensor,
    x_rot: &GpuTensor,
    k: usize,
) -> HipResult<()> {
    if let Some(awq) = down_proj_weight.awq_scale.as_ref() {
        gpu.fused_silu_mul_rotate_mq_awq(gate, up, awq, x_rot, k)
    } else {
        gpu.fused_silu_mul_rotate_mq(gate, up, x_rot, k)
    }
}

/// Phase A Stage A — F2: batched AWQ-aware variant of
/// `fused_silu_mul_rotate_mq`. Grid.y is the batch dim.
pub fn fused_silu_mul_rotate_mq_batched_for(
    gpu: &mut Gpu,
    down_proj_weight: &WeightTensor,
    gate: &GpuTensor,
    up: &GpuTensor,
    x_rot: &GpuTensor,
    k: usize,
    batch_size: usize,
) -> HipResult<()> {
    if let Some(awq) = down_proj_weight.awq_scale.as_ref() {
        gpu.fused_silu_mul_rotate_mq_awq_batched(gate, up, awq, x_rot, k, batch_size)
    } else {
        gpu.fused_silu_mul_rotate_mq_batched(gate, up, x_rot, k, batch_size)
    }
}

/// GEMV with optional pre-rotated x for MagnumQuant weights.
///
/// - MQ4 + `x_rot = Some(..)`: calls the arch-tuned HFQ4 GEMV on the pre-rotated buffer,
///   skipping the per-call FWHT pass. Use with `rotate_x_for_mq` to batch rotations across
///   multiple projections that share the same input (Q/K/V, gate/up).
/// - MQ4 + `x_rot = None`: falls back to the auto-rotate path in `weight_gemv`.
/// - MQ8: uses the internal x_q8/x_scales set by `rotate_quantize_x_mq8`; caller must have
///   called `rotate_x_for_mq` (which invokes that helper) before this.
/// - Any other dtype: `x_rot` is ignored; equivalent to `weight_gemv`.
pub fn weight_gemv_prerotated(
    gpu: &mut Gpu,
    w: &WeightTensor,
    x: &GpuTensor,
    x_rot: Option<&GpuTensor>,
    y: &GpuTensor,
) -> HipResult<()> {
    if dense_prerotated_gemv_route(w.gpu_dtype) == DensePrerotatedGemvRoute::Mq6Prerotated {
        if let Some(xr) = x_rot {
            return gpu.gemv_mq6g256_prerotated(&w.buf, xr, y, w.m, w.k);
        }
        return weight_gemv(gpu, w, x, y);
    }

    match w.gpu_dtype {
        DType::MQ4G256 => {
            if let Some(xr) = x_rot {
                gpu.gemv_mq4g256_prerotated(&w.buf, xr, y, w.m, w.k)
            } else {
                weight_gemv(gpu, w, x, y)
            }
        }
        DType::MFP4G32 => {
            if let Some(xr) = x_rot {
                gpu.gemv_mfp4g32_prerotated(&w.buf, xr, y, w.m, w.k)
            } else {
                weight_gemv(gpu, w, x, y)
            }
        }
        DType::MQ3G256 => {
            if let Some(xr) = x_rot {
                gpu.gemv_mq3g256_prerotated(&w.buf, xr, y, w.m, w.k)
            } else {
                weight_gemv(gpu, w, x, y)
            }
        }
        DType::MQ2G256 => {
            if let Some(xr) = x_rot {
                gpu.gemv_mq2g256_prerotated(&w.buf, xr, y, w.m, w.k)
            } else {
                weight_gemv(gpu, w, x, y)
            }
        }
        DType::MQ2G256Lloyd => {
            if let Some(xr) = x_rot {
                gpu.gemv_mq2g256_lloyd(&w.buf, xr, y, w.m, w.k)
            } else {
                weight_gemv(gpu, w, x, y)
            }
        }
        DType::MQ3G256Lloyd => {
            if let Some(xr) = x_rot {
                gpu.gemv_mq3g256_lloyd(&w.buf, xr, y, w.m, w.k)
            } else {
                weight_gemv(gpu, w, x, y)
            }
        }
        DType::MQ4G256Lloyd => {
            if let Some(xr) = x_rot {
                gpu.gemv_mq4g256_lloyd(&w.buf, xr, y, w.m, w.k)
            } else {
                weight_gemv(gpu, w, x, y)
            }
        }
        DType::MQ8G256 => gpu.gemv_mq8g256_prerotated(&w.buf, y, w.m, w.k),
        _ => {
            hipfire_rdna::kernel_trace::record_fallback(
                "weight_gemv_prerotated: no prerotated GEMV for dtype -> re-rotating weight_gemv",
                &format!("{:?}", w.gpu_dtype),
            );
            weight_gemv(gpu, w, x, y)
        }
    }
}

/// Weight GEMV with fused residual add: `y += W * x`.
///
/// For HFQ4-G256 weights, routes through `gemv_hfq4g256_residual`, which
/// saves one `add_inplace_f32` launch per residual stream update.
///
/// For MQ4 weights, performs `rotate_x_mq` into the internal scratch and
/// then calls the residual GEMV against the rotated x. Equivalent to the
/// standard prerotated path plus a fused residual epilogue.
///
/// For any other dtype, falls back to plain `weight_gemv` followed by an
/// explicit `add_inplace_f32` — same observable behavior as before.
pub fn weight_gemv_residual(
    gpu: &mut Gpu,
    w: &WeightTensor,
    x: &GpuTensor,
    y: &GpuTensor,
) -> HipResult<()> {
    match dense_residual_route(w.gpu_dtype) {
        DenseResidualRoute::Hfq6ResidualDirect => {
            gpu.maybe_capture_activation(&w.buf, x, 1, w.k);
            return gpu.gemv_hfq6g256_residual(&w.buf, x, y, w.m, w.k);
        }
        DenseResidualRoute::Mq6RotateThenHfq6Residual => {
            // FWHT-rotate x into the shared mq_x_rot scratch, then dispatch
            // hfq6g256_residual against the rotated activations. Saves one
            // add_inplace_f32 launch per layer per token vs the generic path.
            gpu.ensure_mq_signs()?;
            let x_rot_alias = gpu.mq_x_rot_f32();
            // F2: AWQ-aware routing. `w` is the downstream linear that
            // consumes x_rot; route via _for helper so its awq_scale (if
            // any) is applied via the AWQ kernel variant.
            rotate_x_mq_for(gpu, w, x, &x_rot_alias, w.k)?;
            gpu.maybe_capture_activation(&w.buf, &x_rot_alias, 1, w.k);
            return gpu.gemv_hfq6g256_residual(&w.buf, &x_rot_alias, y, w.m, w.k);
        }
        DenseResidualRoute::Unclassified => {}
    }

    match w.gpu_dtype {
        DType::F16 => {
            gpu.maybe_capture_activation(&w.buf, x, 1, w.k);
            gpu.gemv_f16_xf32_residual(&w.buf, x, y, w.m, w.k)
        }
        DType::HFQ4G256 => {
            gpu.maybe_capture_activation(&w.buf, x, 1, w.k);
            gpu.gemv_hfq4g256_residual(&w.buf, x, y, w.m, w.k)
        }
        DType::ParoQ4G128 if std::env::var_os("HIPFIRE_PARO_PREROTATE").is_some() => {
            gpu.ensure_mq_signs()?;
            let x_rot_alias = gpu.mq_x_rot_f32();
            gpu.maybe_capture_activation(&w.buf, x, 1, w.k);
            gpu.gemv_paro4g128_residual_with_prerotate(&w.buf, x, y, &x_rot_alias, w.m, w.k)
        }
        DType::ParoQ4G128 => {
            gpu.maybe_capture_activation(&w.buf, x, 1, w.k);
            gpu.gemv_paro4g128_residual(&w.buf, x, y, w.m, w.k)
        }
        DType::HFQ3G256 => {
            gpu.maybe_capture_activation(&w.buf, x, 1, w.k);
            gpu.gemv_hfq3g256_residual(&w.buf, x, y, w.m, w.k)
        }
        DType::MQ4G256 => {
            gpu.ensure_mq_signs()?;
            let x_rot_alias = gpu.mq_x_rot_f32();
            // F2: AWQ-aware routing. `w` is the downstream linear that
            // consumes x_rot; route via _for helper so its awq_scale (if
            // any) is applied via the AWQ kernel variant.
            rotate_x_mq_for(gpu, w, x, &x_rot_alias, w.k)?;
            gpu.maybe_capture_activation(&w.buf, &x_rot_alias, 1, w.k);
            gpu.gemv_hfq4g256_residual(&w.buf, &x_rot_alias, y, w.m, w.k)
        }
        DType::MQ3G256 => {
            // FWHT-rotate x into the shared mq_x_rot scratch, then dispatch
            // hfq3g256_residual against the rotated activations. Saves one
            // add_inplace_f32 launch per layer per token vs the generic
            // path. gfx1100 picks the K4-unrolled chip variant (commit
            // 0003103, 9B MQ3 decode 114 to 141 tok/s).
            gpu.ensure_mq_signs()?;
            let x_rot_alias = gpu.mq_x_rot_f32();
            // F2: AWQ-aware routing. `w` is the downstream linear that
            // consumes x_rot; route via _for helper so its awq_scale (if
            // any) is applied via the AWQ kernel variant.
            rotate_x_mq_for(gpu, w, x, &x_rot_alias, w.k)?;
            gpu.maybe_capture_activation(&w.buf, &x_rot_alias, 1, w.k);
            gpu.gemv_hfq3g256_residual(&w.buf, &x_rot_alias, y, w.m, w.k)
        }
        DType::MQ3G256Lloyd => {
            // FWHT-rotate x into the shared mq_x_rot scratch, then dispatch
            // the Lloyd residual GEMV. Eliminates the alloc + gemv +
            // add_inplace_f32 + free fallback chain (~4.4% of decode time on
            // 9B Lloyd-MQ3 per the 2026-05-06 decode profile). gfx1100
            // picks the K4 + LDS-codebook chip variant.
            gpu.ensure_mq_signs()?;
            let x_rot_alias = gpu.mq_x_rot_f32();
            // F2: AWQ-aware routing. `w` is the downstream linear that
            // consumes x_rot; route via _for helper so its awq_scale (if
            // any) is applied via the AWQ kernel variant.
            rotate_x_mq_for(gpu, w, x, &x_rot_alias, w.k)?;
            gpu.maybe_capture_activation(&w.buf, &x_rot_alias, 1, w.k);
            gpu.gemv_mq3g256_lloyd_residual(&w.buf, &x_rot_alias, y, w.m, w.k)
        }
        DType::MQ4G256Lloyd => {
            // Same fusion shape as MQ3-Lloyd; gfx1100 picks the K4 + LDS +
            // single-acc fast variant (see kernel header for why single-acc).
            gpu.ensure_mq_signs()?;
            let x_rot_alias = gpu.mq_x_rot_f32();
            rotate_x_mq_for(gpu, w, x, &x_rot_alias, w.k)?;
            gpu.maybe_capture_activation(&w.buf, &x_rot_alias, 1, w.k);
            gpu.gemv_mq4g256_lloyd_residual(&w.buf, &x_rot_alias, y, w.m, w.k)
        }
        _ => {
            hipfire_rdna::kernel_trace::record_fallback(
                "weight_gemv_residual: no fused residual GEMV -> gemv + alloc + add_inplace + free",
                &format!("{:?}", w.gpu_dtype),
            );
            let tmp = gpu.alloc_tensor(&[w.m], DType::F32)?;
            let result: HipResult<()> = (|| {
                weight_gemv(gpu, w, x, &tmp)?;
                gpu.add_inplace_f32(y, &tmp)?;
                Ok(())
            })();
            gpu.free_tensor(tmp)?;
            result
        }
    }
}

/// SwiGLU FFN epilogue fused into the w_down input stage for MQ4 weights.
///
/// Replaces:
///   silu_mul_f32(gate, up, ffn_hidden)  // eliminated for MQ4
///   weight_gemv_residual(w_down, ffn_hidden, x)
/// with (for MQ4):
///   fused_silu_mul_rotate_mq(gate, up, mq_x_rot)   // one kernel
///   gemv_hfq4g256_residual(w_down, mq_x_rot, x)    // fused residual add
/// so the entire w_down epilogue is two launches instead of four
/// (silu_mul + rotate + gemv + add_inplace → fused_silu_rotate + gemv_residual).
///
/// Non-MQ path falls back to the pre-Phase-3.8 sequence (silu_mul_f32 +
/// weight_gemv_residual). Byte-equivalent modulo FP reordering on the
/// FWHT butterfly, which is the same butterfly as the standalone path.
pub fn weight_gemv_swiglu_residual(
    gpu: &mut Gpu,
    w_down: &WeightTensor,
    gate: &GpuTensor,
    up: &GpuTensor,
    ffn_hidden_scratch: &GpuTensor,
    x: &GpuTensor,
) -> HipResult<()> {
    if dense_swiglu_residual_route(w_down.gpu_dtype)
        == DenseSwigluResidualRoute::Mq6RotateThenHfq6Residual
    {
        // MQ6 down + residual fusion: same FWHT rotate + fused-residual
        // pattern as MQ3 / MQ4, dispatched against the HFQ6 kernel.
        gpu.ensure_mq_signs()?;
        let x_rot_alias = gpu.mq_x_rot_f32();
        // F2: AWQ-aware routing for the down_proj input stage.
        // `w_down` IS the downstream weight; route through _for helper.
        fused_silu_mul_rotate_mq_for(gpu, w_down, gate, up, &x_rot_alias, w_down.k)?;
        return gpu.gemv_hfq6g256_residual(&w_down.buf, &x_rot_alias, x, w_down.m, w_down.k);
    }
    match w_down.gpu_dtype {
        DType::MQ4G256 => {
            gpu.ensure_mq_signs()?;
            let x_rot_alias = gpu.mq_x_rot_f32();
            // F2: AWQ-aware routing for the down_proj input stage.
            // `w_down` IS the downstream weight; route through _for helper.
            fused_silu_mul_rotate_mq_for(gpu, w_down, gate, up, &x_rot_alias, w_down.k)?;
            gpu.gemv_hfq4g256_residual(&w_down.buf, &x_rot_alias, x, w_down.m, w_down.k)
        }
        DType::MQ3G256 => {
            // Same shape as MQ4: silu(gate)*up rotated through the FWHT into
            // the shared mq_x_rot scratch, then the fused HFQ3 residual GEMV
            // does the down projection plus residual add in one launch. Saves
            // one silu_mul_f32 launch and one add_inplace_f32 launch versus
            // the four-step generic path.
            gpu.ensure_mq_signs()?;
            let x_rot_alias = gpu.mq_x_rot_f32();
            // F2: AWQ-aware routing for the down_proj input stage.
            // `w_down` IS the downstream weight; route through _for helper.
            fused_silu_mul_rotate_mq_for(gpu, w_down, gate, up, &x_rot_alias, w_down.k)?;
            gpu.gemv_hfq3g256_residual(&w_down.buf, &x_rot_alias, x, w_down.m, w_down.k)
        }
        DType::MQ3G256Lloyd => {
            // Same fusion as MQ3 / MQ4 / MQ6: silu(gate)*up rotated into
            // mq_x_rot, then the Lloyd-MQ3 residual GEMV does down +
            // residual in one launch. Saves one silu_mul_f32 launch versus
            // the generic three-step path (silu_mul + rotate + gemv_residual).
            gpu.ensure_mq_signs()?;
            let x_rot_alias = gpu.mq_x_rot_f32();
            // F2: AWQ-aware routing for the down_proj input stage.
            // `w_down` IS the downstream weight; route through _for helper.
            fused_silu_mul_rotate_mq_for(gpu, w_down, gate, up, &x_rot_alias, w_down.k)?;
            gpu.gemv_mq3g256_lloyd_residual(&w_down.buf, &x_rot_alias, x, w_down.m, w_down.k)
        }
        DType::MQ4G256Lloyd => {
            // Same fusion shape as MQ3-Lloyd; gfx1100 picks the K4 + LDS +
            // single-acc fast variant of the residual GEMV.
            gpu.ensure_mq_signs()?;
            let x_rot_alias = gpu.mq_x_rot_f32();
            fused_silu_mul_rotate_mq_for(gpu, w_down, gate, up, &x_rot_alias, w_down.k)?;
            gpu.gemv_mq4g256_lloyd_residual(&w_down.buf, &x_rot_alias, x, w_down.m, w_down.k)
        }
        DType::ParoQ4G128 if std::env::var_os("HIPFIRE_PARO_PREROTATE").is_some() => {
            gpu.ensure_mq_signs()?;
            let x_rot_alias = gpu.mq_x_rot_f32();
            gpu.gemv_paro4g128_swiglu_residual_with_prerotate(
                &w_down.buf,
                gate,
                up,
                x,
                &x_rot_alias,
                w_down.m,
                w_down.k,
            )
        }
        DType::ParoQ4G128 if std::env::var_os("HIPFIRE_PARO_SWIGLU_FUSED").is_some() => {
            gpu.gemv_paro4g128_swiglu_residual(&w_down.buf, gate, up, x, w_down.m, w_down.k)
        }
        DType::ParoQ4G128 => {
            gpu.ensure_mq_signs()?;
            let x_rot_alias = gpu.mq_x_rot_f32();
            gpu.gemv_paro4g128t_swiglu_residual_with_prerotate(
                &w_down.buf,
                gate,
                up,
                x,
                &x_rot_alias,
                w_down.m,
                w_down.k,
            )
        }
        _ => {
            hipfire_rdna::kernel_trace::record_fallback(
                "weight_gemv_swiglu_residual: no fused SwiGLU epilogue -> silu_mul + gemv_residual",
                &format!("{:?}", w_down.gpu_dtype),
            );
            // Non-MQ fallback: plain two-step.
            gpu.silu_mul_f32(gate, up, ffn_hidden_scratch)?;
            // HIPFIRE_DOWN_TRACE=1: the down_proj call site, which is the only
            // projection reached through this function and the only class that
            // breaks under compact residency. Prints what the GEMV is actually
            // handed — dtype, whether the AWQ sidecar survived load, and the
            // size of the SHARED rotation scratch against this weight's K,
            // which is the one thing about down_proj that is unlike every other
            // projection (K = FFN intermediate, not hidden).
            static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let trace =
                *TRACE.get_or_init(|| std::env::var("HIPFIRE_DOWN_TRACE").as_deref() == Ok("1"));
            let stamp = |gpu: &mut Gpu, tag: &str, t: &GpuTensor, n: usize| {
                let v = gpu.download_f32(t).unwrap_or_default();
                let n = n.min(v.len());
                let sum: f64 = v[..n].iter().map(|&a| a as f64).sum();
                let amax = v[..n].iter().fold(0f32, |m, &a| m.max(a.abs()));
                eprintln!("      {tag}: len={n} sum={sum:.6e} absmax={amax:.6e}");
            };
            if trace {
                static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                let i = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i < 3 {
                    let rot = gpu.mq_x_rot.as_ref().map(|t| t.buf.size() / 4).unwrap_or(0);
                    eprintln!(
                        "[down] call={i} dtype={:?} m={} k={} awq_scale={} mq_x_rot_elems={} (need k={})",
                        w_down.gpu_dtype,
                        w_down.m,
                        w_down.k,
                        w_down.awq_scale.is_some(),
                        rot,
                        w_down.k,
                    );
                    stamp(gpu, "down_in (silu(gate)*up)", ffn_hidden_scratch, w_down.k);
                    let r = weight_gemv_residual(gpu, w_down, ffn_hidden_scratch, x);
                    stamp(gpu, "down_out+residual", x, w_down.m);
                    let rot2 = gpu.mq_x_rot.as_ref().map(|t| t.buf.size() / 4).unwrap_or(0);
                    if rot2 < w_down.k {
                        eprintln!(
                            "      !! mq_x_rot holds {rot2} elems but K={} — OVERRUN",
                            w_down.k
                        );
                    }
                    return r;
                }
            }
            weight_gemv_residual(gpu, w_down, ffn_hidden_scratch, x)
        }
    }
}

/// Batched weight GEMM: y[b] = W * x[b] for all batch elements.
/// x: [batch_size × K], y: [batch_size × M]. Falls back to repeated GEMV for unsupported formats.
pub fn weight_gemm(
    gpu: &mut Gpu,
    w: &WeightTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    batch_size: usize,
) -> HipResult<()> {
    weight_gemm_oq4_act(gpu, w, x, y, batch_size, None)
}

/// [`weight_gemm`] with the caller's preferred Oq4G256 ACTIVATION precision
/// (`Some(4 | 8 | 16)`); `None` keeps the default routing (W4A4 below batch 64,
/// W4A8 MMQ at or above). `HIPFIRE_OQ4_PREFILL_ACT_BITS` still overrides both —
/// it is the debug A/B knob. Every other dtype ignores the preference.
///
/// Exists because the default is a speed policy that costs accuracy, and a
/// caller can measure that it is the wrong trade: qwen4_exp's batched prefill
/// scored held-out PPL 4.0868 at the default, 4.0709 at A8 and 4.0550 at A16,
/// against 4.0411 for its per-token GEMV path — at the same wall time.
fn gemv_rows_a8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_GEMV_ROWS_A8").as_deref() != Ok("0"))
}

fn gemv_rows_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_GEMV_ROWS").as_deref() != Ok("0"))
}

/// A GEMM with at most `Gpu::GEMV_ROWS_MAX` rows (a speculative verify, a tiny
/// prompt): GEMV kernels that read each weight once for all rows, where the
/// WMMA GEMMs re-stage the weight per 16-row tile and the Q8_0 batched kernel
/// re-reads it per row (a 2-row qwen4_exp verify cost ~2 decode steps). `None`:
/// no small-batch route for this dtype, use the GEMM.
fn weight_gemm_small(
    gpu: &mut Gpu,
    w: &WeightTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    n: usize,
) -> Option<HipResult<()>> {
    const GROUP: usize = 256;
    let rotated = |gpu: &mut Gpu, kernel: &'static str, scale_off: usize| -> HipResult<()> {
        gpu.ensure_mq_signs()?;
        let x_rot = gpu.alloc_tensor(&[n * w.k], DType::F32)?;
        let r = (|| {
            rotate_x_mq_batched_for(gpu, w, x, &x_rot, w.k, n)?;
            let ws = w.buf.sub_offset(scale_off, w.m * (w.k / GROUP) * 4);
            gpu.gemv_rows(kernel, &w.buf, Some(&ws), &x_rot, y, w.m, w.k, n)
        })();
        gpu.free_tensor(x_rot)?;
        r
    };
    Some(match w.gpu_dtype {
        // W8A8 from 2 rows: int8 x is a quarter of the cache traffic the f32
        // rows kernel re-reads per weight row (Flash-Next wt2 KLD with the
        // 8-bit trunk at A8: 0.08849 vs 0.08824 at A16). HIPFIRE_GEMV_ROWS_A8=0
        // is the debug A/B.
        DType::Oq8G256 if w.k % GROUP == 0 && n >= 2 && gemv_rows_a8_enabled() => (|| {
            gpu.ensure_mq_signs()?;
            let ng = w.k / GROUP;
            let x_rot = gpu.alloc_tensor(&[n * w.k], DType::F32)?;
            let xq = gpu.alloc_tensor(&[n * w.k], DType::Raw)?;
            let xs = gpu.alloc_tensor(&[n * ng], DType::F32)?;
            let r = (|| {
                if w.awq_scale.is_none() {
                    gpu.rotate_x_mq_q8_batched(x, &x_rot, &xq, &xs, w.k, n)?;
                } else {
                    rotate_x_mq_batched_for(gpu, w, x, &x_rot, w.k, n)?;
                    gpu.quantize_act_oq8(&x_rot, &xq, &xs, n, w.k, GROUP)?;
                }
                let ws = w.buf.sub_offset(w.m * w.k, w.m * ng * 4);
                gpu.gemv_oq8_rows_a8(&w.buf, &ws, &xq, &xs, y, w.m, w.k, n)
            })();
            gpu.free_tensor(x_rot)?;
            gpu.free_tensor(xq)?;
            gpu.free_tensor(xs)?;
            r
        })(),
        DType::Oq8G256 if w.k % GROUP == 0 => rotated(gpu, "gemv_oq8_rows", w.m * w.k),
        DType::Oq4G256 if w.k % GROUP == 0 => rotated(gpu, "gemv_oq4_rows", w.m * (w.k / 2)),
        DType::Qtip4G256 if w.k % GROUP == 0 => (|| {
            gpu.ensure_mq_signs()?;
            let x_rot = gpu.alloc_tensor(&[n * w.k], DType::F32)?;
            let r = (|| {
                rotate_x_mq_batched_for(gpu, w, x, &x_rot, w.k, n)?;
                gpu.gemv_qtip4g256_rows(&w.buf, &x_rot, y, w.m, w.k, n)
            })();
            gpu.free_tensor(x_rot)?;
            r
        })(),
        DType::Q8_0 if w.k % 32 == 0 => {
            gpu.gemv_rows("gemv_q8_0_rows", &w.buf, None, x, y, w.m, w.k, n)
        }
        // Routers and the 1-row shared-expert gates: one pass over the weight
        // for every row (one launch, not one GEMV per row).
        DType::BF16 if w.k % GROUP == 0 && w.awq_scale.is_none() => {
            gpu.gemv_bf16_rows(&w.buf, x, y, w.m, w.k, n)
        }
        // Small weights (gated-residual inject). A few long F16 rows take the
        // wide GEMV, every row in one launch (a launch per row was ~500 per
        // Flash-Next 5-row verify): `weight_gemv`'s generic F16 route is a
        // 16-row WMMA tile even at one row. The rest: the decode GEMV per row.
        DType::F16 if w.m <= 16 => gpu.gemv_f16_xf32_wide_rows(&w.buf, x, y, w.m, w.k, n),
        DType::F16 | DType::BF16 => (|| {
            for r in 0..n {
                let xr = x.sub_offset(r * w.k, w.k);
                let yr = y.sub_offset(r * w.m, w.m);
                weight_gemv(gpu, w, &xr, &yr)?;
            }
            Ok(())
        })(),
        _ => return None,
    })
}

/// [`weight_gemv_shared_x`] for 2..=`GEMV_ROWS_MAX` rows (a speculative
/// verify): x is rotated once -- and quantized to int8 once for A8 OQ8 rows --
/// for every weight, not once per weight. Anything else (other dtypes, AWQ,
/// a capture armed, more rows) is [`weight_gemm_oq4_act`] per weight.
///
/// `cat`: `(i, w)` says `w` is `outs[i]`'s and `outs[i + 1]`'s weights
/// concatenated by row (same dtype and K); the shared path then runs the pair
/// as one launch writing both outputs.
pub fn weight_gemm_rows_shared_x(
    gpu: &mut Gpu,
    x: &GpuTensor,
    outs: &[(&WeightTensor, &GpuTensor)],
    cat: &[(usize, &WeightTensor)],
    n: usize,
    oq4_act_bits: Option<u8>,
) -> HipResult<()> {
    const GROUP: usize = 256;
    let k = outs.first().map_or(0, |(w, _)| w.k);
    let shared = (2..=Gpu::GEMV_ROWS_MAX).contains(&n)
        && gemv_rows_enabled()
        && gpu.active_capture.is_none()
        && k % GROUP == 0
        && outs.iter().all(|(w, _)| {
            w.k == k
                && w.awq_scale.is_none()
                && matches!(
                    w.gpu_dtype,
                    DType::Oq4G256 | DType::Oq8G256 | DType::Qtip4G256
                )
        });
    if !shared {
        // Prefill widths: one rotated bf16 x for all of them.
        if opus_bf16_shared_x(gpu, x, outs, n, oq4_act_bits, true)? {
            return Ok(());
        }
        for (w, y) in outs {
            weight_gemm_oq4_act(gpu, w, x, y, n, oq4_act_bits)?;
        }
        return Ok(());
    }
    let ng = k / GROUP;
    let a8 = gemv_rows_a8_enabled() && outs.iter().any(|(w, _)| w.gpu_dtype == DType::Oq8G256);
    gpu.ensure_mq_signs()?;
    let x_rot = gpu.alloc_tensor(&[n * k], DType::F32)?;
    let q = if a8 {
        Some((
            gpu.alloc_tensor(&[n * k], DType::Raw)?,
            gpu.alloc_tensor(&[n * ng], DType::F32)?,
        ))
    } else {
        None
    };
    let r = (|| {
        match &q {
            Some((xq, xs)) => gpu.rotate_x_mq_q8_batched(x, &x_rot, xq, xs, k, n)?,
            None => gpu.rotate_x_mq_batched(x, &x_rot, k, n)?,
        }
        let mut i = 0;
        while i < outs.len() {
            let (w, y) = outs[i];
            i += 1;
            if let Some(&(_, c)) = cat.iter().find(|(j, _)| *j == i - 1) {
                let (w2, y2) = outs[i];
                let one = match (c.gpu_dtype, &q) {
                    (DType::Qtip4G256, _) => gpu.gemv_qtip4g256_rows_split(
                        &c.buf,
                        &x_rot,
                        y,
                        Some((y2, w.m)),
                        c.m,
                        k,
                        n,
                    )?,
                    (DType::Oq8G256, Some((xq, xs))) => {
                        let ws = c.buf.sub_offset(c.m * k, c.m * ng * 4);
                        gpu.gemv_oq8_rows_a8_split(
                            &c.buf,
                            &ws,
                            xq,
                            xs,
                            y,
                            Some((y2, w.m)),
                            c.m,
                            k,
                            n,
                        )?;
                        true
                    }
                    _ => false,
                };
                debug_assert!(c.m == w.m + w2.m && c.gpu_dtype == w.gpu_dtype);
                if one {
                    i += 1;
                    continue;
                }
            }
            match (w.gpu_dtype, &q) {
                (DType::Qtip4G256, _) => gpu.gemv_qtip4g256_rows(&w.buf, &x_rot, y, w.m, k, n)?,
                (DType::Oq8G256, Some((xq, xs))) => {
                    let ws = w.buf.sub_offset(w.m * k, w.m * ng * 4);
                    gpu.gemv_oq8_rows_a8(&w.buf, &ws, xq, xs, y, w.m, k, n)?
                }
                (DType::Oq8G256, None) => {
                    let ws = w.buf.sub_offset(w.m * k, w.m * ng * 4);
                    gpu.gemv_rows("gemv_oq8_rows", &w.buf, Some(&ws), &x_rot, y, w.m, k, n)?
                }
                _ => {
                    let ws = w.buf.sub_offset(w.m * (k / 2), w.m * ng * 4);
                    gpu.gemv_rows("gemv_oq4_rows", &w.buf, Some(&ws), &x_rot, y, w.m, k, n)?
                }
            }
        }
        Ok(())
    })();
    gpu.free_tensor(x_rot)?;
    if let Some((xq, xs)) = q {
        gpu.free_tensor(xq)?;
        gpu.free_tensor(xs)?;
    }
    r
}

/// The Opus dense weights of `outs` (same K, no AWQ) through the bf16 hipBLASLt
/// route on ONE rotated bf16 copy of `x`, when every one of them would take
/// that route on its own; `Ok(false)` otherwise, nothing launched.
/// `HIPFIRE_GEMM_SHARED_X=0` is the debug A/B.
///
/// `compact128`: also take a set that is ALL `OqCompactG128` (FWHT-128), from
/// the compact route's row floor. Those have no bf16 form of their own -- per
/// weight they run W4A8 (a rotation, an int8 quantize and a ~9 TOPS GEMM each;
/// Qwen4-35B-A3B's shared gate + up, 2.7K rows: 1.9 ms against 0.4) -- so this
/// is A16 where that was A8, not bit-identical.
fn opus_bf16_shared_x(
    gpu: &mut Gpu,
    x: &GpuTensor,
    outs: &[(&WeightTensor, &GpuTensor)],
    n: usize,
    oq4_act_bits: Option<u8>,
    compact128: bool,
) -> HipResult<bool> {
    if !opus_bf16_route_fits(gpu, outs, n, oq4_act_bits, compact128) {
        return Ok(false);
    }
    let k = outs[0].0.k;
    let ws: Vec<_> = outs
        .iter()
        .map(|(w, y)| (&w.buf, w.gpu_dtype, *y, w.m))
        .collect();
    gpu.gemm_opus_bf16_hipblaslt_shared_x(x, &ws, k, n)?;
    Ok(true)
}

/// Whether [`weight_gemm_rows_shared_x`] takes the one-rotation hipBLASLt
/// route for `outs` at `n` rows -- the route that also accepts an `x` its
/// producer already rotated and narrowed.
pub fn weight_gemm_rows_shared_x_routed(
    gpu: &mut Gpu,
    outs: &[(&WeightTensor, &GpuTensor)],
    n: usize,
    oq4_act_bits: Option<u8>,
) -> bool {
    opus_bf16_route_fits(gpu, outs, n, oq4_act_bits, true)
}

fn opus_bf16_route_fits(
    gpu: &mut Gpu,
    outs: &[(&WeightTensor, &GpuTensor)],
    n: usize,
    oq4_act_bits: Option<u8>,
    compact128: bool,
) -> bool {
    let Some(k) = outs.first().map(|(w, _)| w.k) else {
        return false;
    };
    // The Oq4 arm takes the route at A16 only, and the env overrides the caller.
    let a16 = oq4_act_bits == Some(16) && std::env::var("HIPFIRE_OQ4_PREFILL_ACT_BITS").is_err();
    let all_c128 = compact128
        && outs
            .iter()
            .all(|(w, _)| w.gpu_dtype == DType::OqCompactG128 && w.k % 128 == 0);
    n > Gpu::GEMV_ROWS_MAX
        && gpu.active_capture.is_none()
        && outs.iter().all(|(w, _)| {
            w.k == k
                && w.awq_scale.is_none()
                && match w.gpu_dtype {
                    DType::Oq8G256 | DType::Qtip4G256 => true,
                    DType::Oq4G256 => a16,
                    DType::OqCompactG128 => all_c128,
                    _ => false,
                }
        })
        && std::env::var("HIPFIRE_GEMM_SHARED_X").as_deref() != Ok("0")
        && if all_c128 {
            gpu.oq_compact_bf16_route(n, k)
        } else {
            gpu.opus_dense_bf16_route(n, k) && gpu.qtip_bf16_route(n, k)
        }
}

/// Whether [`weight_gemm_oq4_act`] of `w` at `n` rows takes the hipBLASLt bf16 route
/// in the FWHT-256 frame -- i.e. whether [`weight_gemm_rows_bf16_route`] will
/// accept an activation a producer already rotated and narrowed for it.
pub fn weight_gemm_takes_rotated_bf16(
    gpu: &mut Gpu,
    w: &WeightTensor,
    y: &GpuTensor,
    n: usize,
    oq4_act_bits: Option<u8>,
) -> bool {
    opus_bf16_route_fits(gpu, &[(w, y)], n, oq4_act_bits, false)
}

/// The prefill-width arm of [`weight_gemm_rows_shared_x`] alone: `false`,
/// nothing launched, when the hipBLASLt bf16 route does not take these weights
/// at this width. A `y` typed `DType::BF16` then receives the bf16 product
/// unwidened (its reader must take bf16); f32 outputs are widened as usual.
/// An `x` typed `DType::BF16` is the activation already in the weights'
/// FWHT-256 frame and narrowed (no compact-G128 weight then).
pub fn weight_gemm_rows_bf16_route(
    gpu: &mut Gpu,
    x: &GpuTensor,
    outs: &[(&WeightTensor, &GpuTensor)],
    n: usize,
    oq4_act_bits: Option<u8>,
) -> HipResult<bool> {
    opus_bf16_shared_x(gpu, x, outs, n, oq4_act_bits, true)
}

pub fn weight_gemm_oq4_act(
    gpu: &mut Gpu,
    w: &WeightTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    batch_size: usize,
    oq4_act_bits: Option<u8>,
) -> HipResult<()> {
    // Calibration tap (batched analog of `weight_gemv`): when a Hessian/imatrix
    // collector is armed (`gpu.active_capture`) and this weight is a known target
    // (`gpu.capture_names`), accumulate the WHOLE batch of input activations in
    // one shot (`batch_size` rows of width `w.k`). Zero-cost (`is_none()` branch)
    // and byte-identical to the prior forward when no collector is armed. Capture
    // the pre-rotation `x` so the imatrix matches `weight_gemv`'s decode-path tap.
    // This is what makes wide batched-prefill calibration possible — every arch
    // routing its prefill linears through `weight_gemm` (gemma3, qwen2, …) now
    // captures `batch_size`× more samples per launch instead of N=1 per token.
    if capture_at_weight_gemm_wrapper(w.gpu_dtype) {
        gpu.maybe_capture_activation(&w.buf, x, batch_size, w.k);
    }
    if batch_size <= Gpu::GEMV_ROWS_MAX && gemv_rows_enabled() {
        if let Some(r) = weight_gemm_small(gpu, w, x, y, batch_size) {
            return r;
        }
    }
    // Rotation and bf16 narrowing in one launch when the route below applies.
    if opus_bf16_shared_x(gpu, x, &[(w, y)], batch_size, oq4_act_bits, false)? {
        return Ok(());
    }
    match w.gpu_dtype {
        DType::F16 => gpu.gemm_f16_x_f32_wmma(&w.buf, x, y, w.m, w.k, batch_size),
        DType::BF16 => gpu.gemm_bf16_x_bf16_wmma(&w.buf, x, y, w.m, w.k, batch_size),
        // Without this the packed head fell through to the per-column fallback
        // below, which reads the whole 367 MB payload once per column — 62% of
        // GPU time in a KLD reference build.
        //
        // Two kernels, split by batch. The cooperative-decode WMMA form wins
        // everywhere batched (measured vs plain BF16 at N=256: lm_head 1.46x
        // against the scalar form's 2.31x, dn_qkv 1.25x against 2.28x) and at
        // N=64 it is FASTER than plain BF16 (0.57-0.68x) — same WMMA compute,
        // 1.38x fewer weight bytes. The scalar form still edges it at batch-1
        // (0.55x vs 0.67x on an lm_head), which is where a stray small call
        // lands; true batch-1 goes through `weight_gemv` instead.
        DType::Bf16L3 if batch_size >= 16 => {
            gpu.gemm_bf16l3_wmma_coop(&w.buf, x, y, w.m, w.k, batch_size)
        }
        DType::Bf16L3 => gpu.gemm_bf16l3_xf32(&w.buf, x, y, w.m, w.k, batch_size),
        // Qtip3G256 had NO batched path at all -- it was absent from this match
        // and from `gemm_table`, so every batched consumer fell through to the
        // per-column fallback below and re-read the whole weight per column.
        // Measured before this arm existed: prefill 237.7 tok/s against 2127.5
        // for an oq4.25++ body of the same model.
        //
        // Weights are stored FWHT-rotated (the codec's incoherence transform),
        // so x is rotated first, exactly as the Oq4/Oq8 arms do.
        DType::Qtip3G256 => {
            const GROUP: usize = 256;
            assert_eq!(w.k % GROUP, 0, "Qtip3G256 weight_gemm: K must be % 256");
            gpu.ensure_mq_signs()?;
            let x_rot = gpu.alloc_tensor(&[batch_size * w.k], DType::F32)?;
            let result = (|| {
                rotate_x_mq_batched_for(gpu, w, x, &x_rot, w.k, batch_size)?;
                gpu.gemm_qtip3g256(&w.buf, &x_rot, y, w.m, w.k, batch_size)
            })();
            gpu.free_tensor(x_rot)?;
            result
        }
        // Trellis 4-bit: dequantize once to bf16 and run hipBLASLt at prefill
        // widths; anything narrower falls through to the per-column GEMV below.
        DType::Qtip4G256 if w.k % 256 == 0 => {
            gpu.ensure_mq_signs()?;
            let x_rot = gpu.alloc_tensor(&[batch_size * w.k], DType::F32)?;
            let result = (|| {
                rotate_x_mq_batched_for(gpu, w, x, &x_rot, w.k, batch_size)?;
                if gpu.qtip_bf16_route(batch_size, w.k) {
                    return gpu.gemm_qtip4_bf16_hipblaslt(&w.buf, &x_rot, y, w.m, w.k, batch_size);
                }
                // No hipBLASLt: the multi-row GEMV, 8 rows per weight pass.
                let r = Gpu::GEMV_ROWS_MAX;
                for c in (0..batch_size).step_by(r) {
                    let nr = r.min(batch_size - c);
                    gpu.gemv_qtip4g256_rows(
                        &w.buf,
                        &x_rot.sub_offset(c * w.k, nr * w.k),
                        &y.sub_offset(c * w.m, nr * w.m),
                        w.m,
                        w.k,
                        nr,
                    )?;
                }
                Ok(())
            })();
            gpu.free_tensor(x_rot)?;
            result
        }
        DType::Q8_0 => gpu.gemm_q8_0_batched_chunked(&w.buf, x, y, w.m, w.k, batch_size),
        DType::HFQ4G256 => gpu.gemm_hfq4g256(&w.buf, x, y, w.m, w.k, batch_size),
        DType::HFQ4G128 => gpu.gemm_hfq4g128(&w.buf, x, y, w.m, w.k, batch_size),
        DType::Oq4G256 => {
            const GROUP: usize = 256;
            assert_eq!(w.k % GROUP, 0, "Oq4G256 weight_gemm: K must be % 256");
            gpu.ensure_mq_signs()?;
            let x_rot = gpu.alloc_tensor(&[batch_size * w.k], DType::F32)?;
            let result = (|| {
                rotate_x_mq_batched_for(gpu, w, x, &x_rot, w.k, batch_size)?;
                let act_bits = std::env::var("HIPFIRE_OQ4_PREFILL_ACT_BITS")
                    .ok()
                    .or_else(|| oq4_act_bits.map(|b| b.to_string()));
                match act_bits.as_deref() {
                    Some("4") => {
                        gpu.gemm_oq4_grouped_act_batched(&w.buf, &x_rot, y, w.m, w.k, batch_size)
                    }
                    Some("8") => {
                        gpu.gemm_oq4_residual_mmq(&w.buf, &x_rot, y, w.m, w.k, batch_size, false)
                    }
                    // A16 at prefill widths: bf16 hipBLASLt (the route's 1024-row floor).
                    Some("16") if gpu.opus_dense_bf16_route(batch_size, w.k) => {
                        gpu.gemm_oq4_bf16_hipblaslt(&w.buf, &x_rot, y, w.m, w.k, batch_size)
                    }
                    Some("16") => gpu
                        .gemm_oq4_grouped_f16_wmma(&w.buf, &x_rot, y, w.m, w.k, batch_size, GROUP),
                    _ if batch_size >= 64 => {
                        gpu.gemm_oq4_residual_mmq(&w.buf, &x_rot, y, w.m, w.k, batch_size, false)
                    }
                    _ => gpu.gemm_oq4_grouped_act_batched(&w.buf, &x_rot, y, w.m, w.k, batch_size),
                }
            })();
            gpu.free_tensor(x_rot)?;
            result
        }
        DType::Oq8G256 => {
            const GROUP: usize = 256;
            assert_eq!(w.k % GROUP, 0, "Oq8G256 weight_gemm: K must be % 256");
            let ng = w.k / GROUP;
            gpu.ensure_mq_signs()?;
            let x_rot = gpu.alloc_tensor(&[batch_size * w.k], DType::F32)?;
            let xq = gpu.alloc_tensor(&[batch_size * w.k], DType::Raw)?;
            let xs = gpu.alloc_tensor(&[batch_size * ng], DType::F32)?;
            let result = (|| {
                rotate_x_mq_batched_for(gpu, w, x, &x_rot, w.k, batch_size)?;
                // Prefill widths: expand to bf16 and run hipBLASLt (~40 TFLOPS on
                // gfx1151) instead of the int8 WMMA GEMM (~9 TOPS at these shapes).
                if gpu.opus_dense_bf16_route(batch_size, w.k) {
                    return gpu.gemm_oq8_bf16_hipblaslt(&w.buf, &x_rot, y, w.m, w.k, batch_size);
                }
                gpu.quantize_act_oq8(&x_rot, &xq, &xs, batch_size, w.k, GROUP)?;
                let ws = w.buf.sub_offset(w.m * w.k, w.m * ng * 4);
                gpu.gemm_oq8_grouped_wmma(&w.buf, &ws, &xq, &xs, y, w.m, w.k, batch_size, GROUP)
            })();
            gpu.free_tensor(x_rot)?;
            gpu.free_tensor(xq)?;
            gpu.free_tensor(xs)?;
            result
        }
        // Batched counterpart of the Oq8G128 gemv arm. `gemm_oq8_grouped_wmma`
        // already took `group` at runtime (it needs only K % GROUP == 0 and
        // GROUP % 16 == 0) and `quantize_act_oq8` only asserts group % 32 == 0,
        // so the sole new piece is the batched FWHT-128 rotate.
        DType::Oq8G128 => {
            const GROUP: usize = 128;
            assert_eq!(w.k % GROUP, 0, "Oq8G128 weight_gemm: K must be % 128");
            let ng = w.k / GROUP;
            gpu.ensure_mq_signs_128()?;
            let x_rot = gpu.alloc_tensor(&[batch_size * w.k], DType::F32)?;
            let xq = gpu.alloc_tensor(&[batch_size * w.k], DType::Raw)?;
            let xs = gpu.alloc_tensor(&[batch_size * ng], DType::F32)?;
            let result = (|| {
                gpu.rotate_x_mq_128_batched(x, &x_rot, w.k, batch_size)?;
                gpu.quantize_act_oq8(&x_rot, &xq, &xs, batch_size, w.k, GROUP)?;
                let ws = w.buf.sub_offset(w.m * w.k, w.m * ng * 4);
                gpu.gemm_oq8_grouped_wmma(&w.buf, &ws, &xq, &xs, y, w.m, w.k, batch_size, GROUP)
            })();
            gpu.free_tensor(x_rot)?;
            gpu.free_tensor(xq)?;
            gpu.free_tensor(xs)?;
            result
        }
        // Compact Opus (W4 + sparse outlier overlay), the batched twin of the
        // `weight_gemv` arm. qwen4_exp's routed experts are this dtype, so without
        // it a batched expert GEMM fell through to the per-column fallback below
        // and re-read the expert once per routed token — no better than decode.
        // Same stride derivation as the gemv arm: the overlay count is
        // per-artifact, and a wrong stride is silent garbage.
        DType::OqCompactG256 | DType::OqCompactG128 => {
            let group: usize = if w.gpu_dtype == DType::OqCompactG128 {
                128
            } else {
                256
            };
            let ng = w.k / group;
            let blocks = w.m * ng;
            if w.k % group != 0 || blocks == 0 || w.buf.byte_size() % blocks != 0 {
                return Err(hip_bridge::HipError::new(
                    0,
                    &format!(
                        "compact Opus weight_gemm: {} bytes over {blocks} blocks (M={} K={} \
                         group={group}) is not a whole block stride",
                        w.buf.byte_size(),
                        w.m,
                        w.k
                    ),
                ));
            }
            let block_stride = w.buf.byte_size() / blocks;
            gpu.ensure_mq_signs()?;
            let x_rot = gpu.alloc_tensor(&[batch_size * w.k], DType::F32)?;
            let result = if group == 256 {
                (|| {
                    rotate_x_mq_batched_for(gpu, w, x, &x_rot, w.k, batch_size)?;
                    gpu.gemm_oq_compact_act_batched(
                        &w.buf,
                        &x_rot,
                        y,
                        w.m,
                        w.k,
                        batch_size,
                        block_stride,
                    )
                })()
            } else {
                // G128 weights are FWHT-128 rotated; the 256 basis would not
                // cancel. No AWQ branch, matching `rotate_x_mq_128_for`.
                let xq = gpu.alloc_tensor(&[batch_size * w.k], DType::Raw)?;
                let xs = gpu.alloc_tensor(&[batch_size * ng], DType::F32)?;
                let r = (|| {
                    gpu.ensure_mq_signs_128()?;
                    gpu.rotate_x_mq_128_batched(x, &x_rot, w.k, batch_size)?;
                    gpu.quantize_act_oq8(&x_rot, &xq, &xs, batch_size, w.k, group)?;
                    gpu.gemm_oq_compact_grouped_wmma(
                        &w.buf,
                        &xq,
                        &xs,
                        y,
                        w.m,
                        w.k,
                        batch_size,
                        group,
                        block_stride,
                    )
                })();
                gpu.free_tensor(xq)?;
                gpu.free_tensor(xs)?;
                r
            };
            gpu.free_tensor(x_rot)?;
            result
        }
        DType::W8A8Ref => {
            // W8A8 reference path. buf = [M*K int8 weights | M f32 per-channel scales].
            // Quantize activations per-token to int8, iu8 WMMA, dequant by w·x scale.
            // Per-call scratch (alloc/free, mirrors the fallback) — correctness over
            // perf for the reference floor; warn so the slow path is visible.
            hipfire_rdna::kernel_trace::record_fallback(
                "weight_gemm: W8A8 reference path (per-call scratch alloc/free)",
                &format!("{:?} batch={}", w.gpu_dtype, batch_size),
            );
            warn_generic_once(
                "weight_gemm",
                "W8A8",
                KernelMode::Prefill,
                &gpu.arch,
                Quality::Reference,
            );
            let xq = gpu.alloc_tensor(&[batch_size * w.k], DType::Raw)?; // int8
            let xs = gpu.alloc_tensor(&[batch_size], DType::F32)?;
            let yi = gpu.alloc_tensor(&[batch_size * w.m * 4], DType::Raw)?; // int32
                                                                             // Per-channel scale lives in the byte tail of buf (W8A8Ref is byte-level).
            let w_scale = w.buf.sub_offset(w.m * w.k, w.m * 4);
            // Fallible span in a closure so an intermediate `?` still frees.
            let result: HipResult<()> = (|| {
                gpu.quantize_act_int8_per_token(x, &xq, &xs, batch_size, w.k)?;
                gpu.gemm_iu8_i32_wmma(&w.buf, &xq, &yi, w.m, w.k, batch_size)?;
                gpu.dequant_i32_rowcol(&yi, &xs, &w_scale, y, batch_size, w.m)?;
                Ok(())
            })();
            gpu.free_tensor(xq)?;
            gpu.free_tensor(xs)?;
            gpu.free_tensor(yi)?;
            result
        }
        _ => {
            hipfire_rdna::kernel_trace::record_fallback(
                "weight_gemm: no batched kernel for dtype -> per-token GEMV loop",
                &format!("{:?} batch={}", w.gpu_dtype, batch_size),
            );
            // Generic fallback: no batched kernel for this weight dtype, so loop a
            // per-token GEMV. Correct but slow — warn once per (dtype, mode, arch) so
            // the missing batched-kernel coverage shows up in logs (reference layer).
            let mode = if batch_size > 1 {
                KernelMode::Prefill
            } else {
                KernelMode::Decode
            };
            warn_generic_once(
                "weight_gemm",
                &format!("{:?}", w.gpu_dtype),
                mode,
                &gpu.arch,
                Quality::Reference,
            );
            // Fallback: repeated GEMV (no batched kernel for this format)
            let x_tok = gpu.alloc_tensor(&[w.k], DType::F32)?;
            let y_tok = gpu.alloc_tensor(&[w.m], DType::F32)?;
            // Fallible loop in a closure so a per-iteration `?` still frees.
            let result: HipResult<()> = (|| {
                for b in 0..batch_size {
                    gpu.hip
                        .memcpy_dtod_at(&x_tok.buf, 0, &x.buf, b * w.k * 4, w.k * 4)?;
                    weight_gemv(gpu, w, &x_tok, &y_tok)?;
                    gpu.hip
                        .memcpy_dtod_at(&y.buf, b * w.m * 4, &y_tok.buf, 0, w.m * 4)?;
                }
                Ok(())
            })();
            gpu.free_tensor(x_tok)?;
            gpu.free_tensor(y_tok)?;
            result
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hipfire_rdna::DType;

    #[test]
    fn mq6_dense_decode_routes_through_hfq6_family() {
        assert_eq!(
            dense_gemv_route(DType::MQ6G256),
            DenseGemvRoute::Mq6RotateThenMq6Prerotated
        );
        assert_eq!(
            dense_gemv_route(DType::HFQ6G256),
            DenseGemvRoute::Hfq6Direct
        );
        assert_eq!(
            dense_prerotated_gemv_route(DType::MQ6G256),
            DensePrerotatedGemvRoute::Mq6Prerotated
        );
        assert_eq!(
            dense_residual_route(DType::MQ6G256),
            DenseResidualRoute::Mq6RotateThenHfq6Residual
        );
        assert_eq!(
            dense_residual_route(DType::HFQ6G256),
            DenseResidualRoute::Hfq6ResidualDirect
        );
        assert_eq!(
            dense_swiglu_residual_route(DType::MQ6G256),
            DenseSwigluResidualRoute::Mq6RotateThenHfq6Residual
        );

        assert_eq!(
            dense_gemv_route(DType::MQ4G256),
            DenseGemvRoute::Unclassified
        );
        assert_eq!(
            dense_residual_route(DType::MQ4G256),
            DenseResidualRoute::Unclassified
        );
        assert_eq!(
            dense_swiglu_residual_route(DType::MQ4G256),
            DenseSwigluResidualRoute::Unclassified
        );
    }

    #[test]
    fn full_precision_capture_has_one_owner_per_dispatch_shape() {
        // BF16 GEMV and GEMM both terminate in the labeled BF16 WMMA
        // chokepoint, which owns activation capture for direct lowered-super-op
        // callers too. The generic wrappers must therefore not capture BF16 a
        // second time. F16 GEMV likewise terminates in the capture-aware scalar
        // dispatch, while F16 GEMM's WMMA path relies on its wrapper capture.
        assert!(!capture_at_weight_gemv_wrapper(DType::BF16));
        assert!(!capture_at_weight_gemv_wrapper(DType::F16));
        assert!(!capture_at_weight_gemm_wrapper(DType::BF16));
        assert!(capture_at_weight_gemm_wrapper(DType::F16));

        // Quantized paths do not provide a universal lower-level capture
        // chokepoint, so their generic wrapper remains the single owner.
        assert!(capture_at_weight_gemv_wrapper(DType::Oq4G256));
        assert!(capture_at_weight_gemm_wrapper(DType::Oq4G256));
    }
}
