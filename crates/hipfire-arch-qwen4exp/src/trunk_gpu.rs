// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

//! The text trunk on the GPU, composed from the verified blocks.
//!
//! Structurally identical to [`crate::trunk`], which is differenced against the
//! pinned upstream implementation end-to-end. Each block here has its own
//! GPU-vs-CPU parity; this is the composition of them.
//!
//! Two things stay on the host on purpose:
//!
//! * **The n-gram lookup.** The table is 102 GB in the shipped model — 41% of the
//!   parameters — and cannot be resident. Rows are gathered host-side and the
//!   `[embed_dim]` result is uploaded, which is also the shape the on-disk store
//!   ([`crate::ngram_store`]) will serve.
//! * **The embedding row**, for the same reason at smaller scale, and because it is
//!   a row copy either way.

use crate::attn_gpu::{qsa_decode_step, QsaCache, QsaScratch, QsaWeights};
use crate::config::{LayerType, Qwen4ExpConfig};
use crate::gdn::{gdn_decode_step, GdnScratch, GdnState, GdnWeights};
use crate::hc_gpu::{hc_read_owed, hc_write, HcScratch, HcWeights};
use crate::moe_gpu::{moe_forward, ExpertPager, MoeScratch, MoeWeights};
use crate::ngram::NgramHasher;
use crate::ple_gpu::{ple_step, PleScratch, PleWeights};

use hipfire_rdna::{DType, Gpu, GpuTensor, HipError, HipResult};
use hipfire_runtime::weights::WeightTensor;

pub enum TokenMixer {
    Gdn(GdnWeights),
    Qsa(QsaWeights),
}

pub struct LayerWeights {
    pub attn_hc: HcWeights,
    pub mlp_hc: HcWeights,
    pub mixer: TokenMixer,
    pub moe: MoeWeights,
    pub ple: Option<PleWeights>,
}

pub struct TrunkWeights {
    pub layers: Vec<LayerWeights>,
    pub mixer: HcWeights,
    pub lm_head: WeightTensor,
    /// Coarse 2-bit tier of a Q8_0 `lm_head` (built when the MTP head attaches):
    /// the draft's shortlist and, under `lmhead_twostage`, the trunk's own.
    pub lm_coarse: Option<hipfire_rdna::lmhead_twostage::LmheadCoarse>,
}

/// Per-sequence state: one recurrent state per Gated DeltaNet layer, one KV cache
/// per sparse-attention layer, one conv ring per PLE layer.
pub struct TrunkState {
    pub(crate) gdn: Vec<Option<GdnState>>,
    pub(crate) qsa: Vec<Option<QsaCache>>,
    pub(crate) ple: Vec<Option<PleScratch>>,
}

pub struct TrunkScratch {
    hc: HcScratch,
    gdn: GdnScratch,
    pub(crate) qsa: QsaScratch,
    pub(crate) moe: MoeScratch,
    mixed: GpuTensor,
    block_out: GpuTensor,
    pub(crate) wide: GpuTensor,
    ple_out: GpuTensor,
    pub(crate) collapsed: GpuTensor,
    pub(crate) logits: GpuTensor,
    /// Where a DFlash drafter reads the trunk from, when one is attached.
    pub(crate) taps: Option<HiddenTaps>,
}

/// Per-position copies of selected layers' attention-stage input: the target
/// features a DFlash drafter is trained on. The reference (SGLang's Qwen4
/// aux-hidden capture) records, for target layer id `L`, the 2048-wide mix that
/// layer `L + 1`'s attention reads — which the forward already computes, so a
/// tap is one copy and no extra residual flush.
///
/// `dst` aliases the drafter's `target_hidden`: row = absolute position, laid
/// out `[layer slot][hidden]` within the row.
pub struct HiddenTaps {
    /// Layers whose attention input is tapped, in the drafter's slot order.
    pub layers: Vec<usize>,
    pub dst: GpuTensor,
    /// Rows `dst` holds.
    pub positions: usize,
    /// Rows `0..valid` come from the trunk over the current history. A forward
    /// that starts past it leaves a gap, and the drafter must not read across
    /// one.
    pub valid: usize,
    /// Bumped by `invalidate`, so the drafter knows to drop its own cache.
    pub epoch: u64,
}

impl HiddenTaps {
    /// Forget every row (a new sequence, or a session swapped in without a
    /// forward).
    pub fn invalidate(&mut self) {
        self.valid = 0;
        self.epoch += 1;
    }

    /// `src` is layer `l`'s `[n, hidden]` attention input for positions
    /// `pos0..pos0 + n`.
    pub(crate) fn write(
        &mut self,
        gpu: &mut Gpu,
        l: usize,
        src: &GpuTensor,
        pos0: usize,
        n: usize,
        hidden: usize,
    ) -> HipResult<()> {
        let Some(slot) = self.layers.iter().position(|&x| x == l) else {
            return Ok(());
        };
        let stride = self.layers.len() * hidden;
        let n = n.min(self.positions.saturating_sub(pos0));
        gpu.strided_copy_2d(
            src,
            0,
            hidden,
            &self.dst,
            pos0 * stride + slot * hidden,
            stride,
            n,
            hidden,
            false,
        )?;
        if slot + 1 == self.layers.len() && pos0 <= self.valid {
            self.valid = pos0 + n;
        }
        Ok(())
    }
}

/// Yields one tensor at a time as f32.
///
/// Deliberately owned rather than borrowed: the shipped model is ~360 GB and its
/// n-gram table alone is 102 GB, so nothing may assume the whole weight set is
/// resident in host memory at once. Each tensor is read, uploaded, and dropped.
pub trait TensorReader {
    fn read(&self, name: &str) -> Result<Vec<f32>, String>;

    /// The tensor's ON-DISK encoding and bytes, when the source has them.
    ///
    /// [`read`](Self::read) dequantises, which is correct for everything small and
    /// ruinous for the routed experts: they are 97.3% of this model's trunk, so
    /// dequantising them to f32 is the difference between ~32 GB and ~258 GB
    /// resident. This lets the expert loader keep them in their on-disk form.
    ///
    /// Defaults to `None`, so a synthetic reader (the parity examples upload f32
    /// arrays) keeps the dequantised path with no changes.
    fn read_raw(&self, _name: &str) -> Option<(u8, Vec<u8>)> {
        None
    }
}

/// A reader error is a LOAD FAILURE, not a crash.
///
/// These helpers used to `panic!` on an unreadable tensor. That is fine in an
/// example and wrong everywhere else: the daemon loads artifacts in-process, so an
/// unsupported quant format in one model would take down a server holding others.
/// The message is already specific — it names the tensor and the format — so it
/// only needed to be returned rather than thrown.
fn read_err(name: &str, e: String) -> HipError {
    HipError::new(0, &format!("qwen4_exp load `{name}`: {e}"))
}

/// Load a LINEAR weight, keeping its on-disk encoding when we can decode it.
///
/// The routed experts are 97.3% of this model, so these are the other 2.7% — the
/// memory does not turn on them. What does turn on them is consistency: a weight
/// held as `WeightTensor` dispatches on its own dtype, so an artifact that
/// quantised a projection is served that way instead of being quietly widened.
///
/// Falls back to f32 for anything the arch loaders decline, which includes the
/// synthetic readers the parity examples use (they implement `read` only).
fn load_linear(
    gpu: &mut Gpu,
    w: &dyn TensorReader,
    name: &str,
    m: usize,
    k: usize,
) -> HipResult<WeightTensor> {
    if let Some((qt, bytes)) = w.read_raw(name) {
        let converted = hipfire_runtime::oq8_arch::oq8_arch_load_allow_compact(qt, &bytes, m, k)
            .or_else(|| {
                // Same ragged-K pre-check as the expert path: `oq4_pack_arch_combined`
                // asserts, and an assert in a loader aborts the daemon.
                if hipfire_runtime::oq4_arch::oq4_arch_unsupported_reason(m, k).is_some() {
                    None
                } else {
                    hipfire_runtime::oq4_arch::oq4_arch_load(qt, &bytes, m, k)
                        .map(|(b, d)| (b.into_owned(), d))
                }
            });
        // Not Opus: keep the stored form if a GEMV reads it, exactly as the shared
        // `TransformerLoader::load_weight` does. Without this, every BF16/F16/Q8F16
        // linear was WIDENED to f32 — memory-irrelevant at 2.7% of the trunk, but
        // not bandwidth-irrelevant: on the shipped oq4 artifact the Q8F16 lm_head
        // alone went 0.68 -> 2.54 GB read per token, and the hyper-connection
        // `mix_up`s (Q8F16), routers and shared `down`s (BF16/Q8F16) added ~1.7 GB.
        let converted = converted.or_else(|| match qt {
            16 => Some((bytes.clone(), DType::BF16)),
            49 | 50 => hipfire_runtime::hfq::decode_bf16_packed(qt, &bytes, m * k)
                .map(|b| (b, DType::BF16)),
            _ => hipfire_runtime::quant::dtype_for_quant_type(qt, k)
                .filter(|d| hipfire_runtime::weights::gemv_dtype_supported(*d, false).is_ok())
                .map(|d| (bytes.clone(), d)),
        });
        if let Some((bytes, dtype)) = converted {
            let mut buf = gpu.upload_raw(&bytes, &[bytes.len()])?;
            // Same tagging as `TransformerLoader::load_weight`: BF16 carries its
            // dtype on the buffer, the byte-level formats stay Raw.
            if dtype == DType::BF16 {
                buf.dtype = DType::BF16;
            }
            // AWQ sidecar (`<stem>.awq_scale.weight`, F16 [k]): the shared
            // rotation divides x by it before the FWHT (`rotate_x_mq*_for`).
            // Without it an AWQ-quantised projection runs on undivided
            // activations: Flash-Next's 4-bit GDN trunk measured KLD 0.43 that way.
            let awq_scale = match dtype {
                DType::Oq4G256 | DType::Oq8G256 | DType::OqCompactG256 => {
                    let side = match name.strip_suffix(".weight") {
                        Some(stem) => format!("{stem}.awq_scale.weight"),
                        None => format!("{name}.awq_scale.weight"),
                    };
                    match w.read_raw(&side) {
                        Some((1, sb)) if sb.len() == 2 * k => {
                            let f: Vec<f32> = sb
                                .chunks_exact(2)
                                .map(|c| {
                                    hipfire_runtime::quant::f16_to_f32(u16::from_le_bytes([
                                        c[0], c[1],
                                    ]))
                                })
                                .collect();
                            Some(gpu.upload_f32(&f, &[k])?)
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            return Ok(WeightTensor {
                buf,
                gpu_dtype: dtype,
                m,
                k,
                row_stride: 0,
                paro: None,
                awq_scale,
            });
        }
    }
    let v = w.read(name).map_err(|e| read_err(name, e))?;
    let mut buf = gpu.upload_f32(&v, &[m, k])?;
    buf.shape = vec![m, k];
    Ok(WeightTensor {
        buf,
        gpu_dtype: DType::F32,
        m,
        k,
        row_stride: 0,
        paro: None,
        awq_scale: None,
    })
}

/// Wrap an f32 host array as a `WeightTensor`.
///
/// For tests and parity examples, which build synthetic weights rather than
/// reading an artifact. `m`/`k` come from the shape so a caller cannot set a
/// weight's logical dims to something its buffer does not have.
pub fn f32_weight(gpu: &mut Gpu, data: &[f32], shape: &[usize]) -> HipResult<WeightTensor> {
    assert_eq!(shape.len(), 2, "a linear weight is 2-D, got {shape:?}");
    let mut buf = gpu.upload_f32(data, shape)?;
    buf.shape = shape.to_vec();
    Ok(WeightTensor {
        buf,
        gpu_dtype: DType::F32,
        m: shape[0],
        k: shape[1],
        row_stride: 0,
        paro: None,
        awq_scale: None,
    })
}

fn up2(
    gpu: &mut Gpu,
    w: &dyn TensorReader,
    name: &str,
    rows: usize,
    cols: usize,
) -> HipResult<GpuTensor> {
    let v = w.read(name).map_err(|e| read_err(name, e))?;
    gpu.upload_f32(&v, &[rows, cols])
}

/// Assemble the stacked expert tensor the MoE block wants.
///
/// Two layouts exist and both are legitimate. A safetensors source stacks the
/// experts (`mlp.experts.gate_up_proj`, `[n_exp, ...]`), which is how the reference
/// holds them; the QUANTIZER splits them per expert
/// (`mlp.experts.<e>.gate_up_proj.weight`) so each can carry its own scales. A
/// loader that knows only the stacked name fails on every artifact it will
/// actually be given.
///
/// Reads one expert at a time, so peak host memory is one expert, not the set.
fn stack_experts(
    gpu: &mut Gpu,
    w: &dyn TensorReader,
    mp: &str,
    which: &str,
    n_exp: usize,
    shape: &[usize],
    pager: Option<&ExpertPager>,
    layer: usize,
    role: hipfire_runtime::weight_pager::ExpertRole,
) -> HipResult<crate::moe_gpu::ExpertStack> {
    // `shape` is [n_exp, rows, cols]; one expert's region is rows*cols f32, which
    // is self-contained, so a per-expert view is a single offset.
    let rows = shape[1];
    let cols = shape[2];

    // PAGED. Checked before anything is read: the point of paging is that these
    // do not all fit, so the resident path below must not run first.
    //
    // Expert 0 stands for the layer. The module table is written per expert with
    // a uniform shape, and `register_expert_module` rejects a module whose
    // gate_up span is discontiguous, so if expert 0 registered then the layer's
    // experts are pageable — and if it did not, falling through loads the layer
    // resident, which is correct, just larger.
    if let Some(pg) = pager {
        use hipfire_runtime::weight_pager::ExpertModuleKey;
        let key = ExpertModuleKey {
            layer: layer as u16,
            expert: 0,
        };
        let desc = pg
            .lock()
            .ok()
            .filter(|p| p.has_expert_module(key))
            .and_then(|p| p.expert_module_role_desc(key, role));
        if let Some(d) = desc {
            // Each expert's own dtype: a stack may mix precisions per expert.
            // Every expert must have registered, with expert 0's shape.
            let dtypes = {
                let p = pg
                    .lock()
                    .map_err(|_| read_err(mp, "expert pager mutex poisoned".into()))?;
                (0..n_exp)
                    .map(|e| {
                        let key = ExpertModuleKey {
                            layer: layer as u16,
                            expert: e as u16,
                        };
                        match p.expert_module_role_desc(key, role) {
                            Some(de) if de.m == d.m && de.k == d.k => Ok(de.dtype),
                            _ => Err(read_err(
                                &format!("{mp}.experts.{e}.{which}"),
                                "missing from the module table, or shaped unlike expert 0".into(),
                            )),
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?
            };
            if d.m != rows || d.k != cols {
                return Err(read_err(
                    &format!("{mp}.experts.*.{which}"),
                    format!(
                        "module table says [{}, {}] but the config says [{rows}, {cols}]",
                        d.m, d.k
                    ),
                ));
            }
            return Ok(crate::moe_gpu::ExpertStack::Paged(Box::new(
                crate::moe_gpu::PagedExperts {
                    pager: std::sync::Arc::clone(pg),
                    layer: layer as u16,
                    role,
                    dtypes,
                    rows,
                    cols,
                },
            )));
        }
    }

    // NATIVE QUANTISED EXPERTS. Try the on-disk bytes first: the routed experts are
    // 97.3% of this model's trunk, so dequantising them is the difference between
    // ~32 GB and ~258 GB resident. Each expert is converted to the COMBINED device
    // form (`[int8 weights | f32 scales]` for the Opus family) and the regions are
    // concatenated, which keeps one allocation per projection while leaving every
    // per-expert region self-contained — `weight_gemv` reads a tensor's scales
    // immediately after its own weights, so the regions cannot share planes.
    //
    // All-or-nothing on purpose: a mixed stack (some experts quantised, some not)
    // has no single dtype and would need per-expert dispatch, so anything
    // unconvertible falls the whole projection back to the f32 path below rather
    // than producing a stack whose dtype lies about half its contents.
    if let Some(first) = w.read_raw(&format!("{mp}.experts.0.{which}.weight")) {
        // Shared with the WEIGHT PAGER, which prepares paged experts with the
        // same call. The two used to be separate bodies and diverged twice —
        // once dropping the compact overlay normalisation, once missing oq8
        // entirely — each time serving a paged expert bytes the GEMV could not
        // read. Keeping ONE body is what makes paged and resident identical by
        // construction rather than by review.
        //
        // It keeps compact blocks COMPACT rather than expanding them to one int8
        // per weight: expanding this model's 512-expert `down_proj` (4.25 b/w ->
        // 8 b/w) added ~20 GB and OOM'd a 128 GB box during load.
        let convert = |qt: u8, bytes: &[u8]| -> Option<(Vec<u8>, DType)> {
            hipfire_runtime::weight_pager::per_expert_native_form(qt, bytes, rows, cols)
        };
        if convert(first.0, &first.1).is_none() {
            // Do NOT degrade silently. Falling back to f32 costs 8x the resident
            // bytes, which on this model is the difference between fitting and
            // not — and it is invisible in the output.
            eprintln!(
                "[qwen4_exp] ⚠️  {mp}.experts.*.{which}: quant type {} could not be \
                 converted to a device form; falling back to f32 for the WHOLE \
                 projection (8x the resident bytes)",
                first.0
            );
        }
        if let Some((first_bytes, dtype)) = convert(first.0, &first.1) {
            let stride = first_bytes.len();
            let mut all = Vec::with_capacity(n_exp * stride);
            all.extend_from_slice(&first_bytes);
            let mut ok = true;
            for e in 1..n_exp {
                let name = format!("{mp}.experts.{e}.{which}.weight");
                match w.read_raw(&name).and_then(|(qt, b)| convert(qt, &b)) {
                    // A differing stride would silently misalign every later expert.
                    Some((b, d)) if d == dtype && b.len() == stride => all.extend_from_slice(&b),
                    other => {
                        eprintln!(
                            "[qwen4_exp] ⚠️  {name}: expert {e} did not match expert 0 \
                             (dtype/stride mismatch: {:?} vs {dtype:?}/{stride}); falling \
                             back to f32 for the whole projection",
                            other.map(|(_, d)| d)
                        );
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                let buf = gpu.upload_raw(&all, &[all.len()])?;
                return Ok(crate::moe_gpu::ExpertStack::Resident {
                    buf,
                    dtype,
                    rows,
                    cols,
                    stride,
                });
            }
        }
    }
    let wrap = |buf: GpuTensor| crate::moe_gpu::ExpertStack::Resident {
        buf,
        dtype: DType::F32,
        rows,
        cols,
        stride: rows * cols,
    };
    if let Ok(v) = w.read(&format!("{mp}.experts.{which}")) {
        return Ok(wrap(gpu.upload_f32(&v, shape)?));
    }
    let per: usize = shape[1..].iter().product();
    let mut all = Vec::with_capacity(n_exp * per);
    for e in 0..n_exp {
        let name = format!("{mp}.experts.{e}.{which}.weight");
        let v = w.read(&name).map_err(|err| {
            read_err(
                &name,
                format!("{err} (also tried the stacked `{mp}.experts.{which}`)"),
            )
        })?;
        if v.len() != per {
            return Err(read_err(
                &name,
                format!(
                    "expert {e} `{which}` has {} elements, expected {per}",
                    v.len()
                ),
            ));
        }
        all.extend_from_slice(&v);
    }
    Ok(wrap(gpu.upload_f32(&all, shape)?))
}

fn up1(gpu: &mut Gpu, w: &dyn TensorReader, name: &str) -> HipResult<GpuTensor> {
    let v = w.read(name).map_err(|e| read_err(name, e))?;
    let n = v.len();
    gpu.upload_f32(&v, &[n])
}

impl TrunkWeights {
    /// Upload from checkpoint-named weights.
    pub fn upload(gpu: &mut Gpu, cfg: &Qwen4ExpConfig, w: &dyn TensorReader) -> HipResult<Self> {
        Self::upload_paged(gpu, cfg, w, None)
    }

    /// As [`Self::upload`], but routed experts come from `pager` when it has a
    /// module registered for that layer.
    ///
    /// Per LAYER, not per model: a layer whose experts are not in the module
    /// table loads resident, so a partially-repacked artifact still serves. The
    /// two paths produce identical weights — the pager's `PerExpertNative`
    /// layout runs the same transforms `stack_experts` does below.
    pub fn upload_paged(
        gpu: &mut Gpu,
        cfg: &Qwen4ExpConfig,
        w: &dyn TensorReader,
        pager: Option<&ExpertPager>,
    ) -> HipResult<Self> {
        let p = "model.language_model";
        let (hidden, hc) = (cfg.hidden, cfg.gated_residual.count);
        let width = hc * hidden;
        let lr = cfg.gated_residual.lowrank;
        let m = &cfg.moe;
        let d = &cfg.deltanet;
        let ix = &cfg.indexer;

        let hcw = |gpu: &mut Gpu, base: &str, inject: bool| -> HipResult<HcWeights> {
            HcWeights {
                mix_up_bm: None,
                mix_up_bm_interleaved: false,
                block_inject_t: None,
                hc_norm: up1(gpu, w, &format!("{base}.hc_norm.weight"))?,
                mix_down: load_linear(
                    gpu,
                    w,
                    &format!("{base}.input_mix_weight_down.weight"),
                    lr,
                    width,
                )?,
                mix_up: load_linear(
                    gpu,
                    w,
                    &format!("{base}.input_mix_weight_up.weight"),
                    width,
                    lr,
                )?,
                block_inject: if inject {
                    Some(load_linear(
                        gpu,
                        w,
                        &format!("{base}.block_inject_weight.weight"),
                        hc,
                        width,
                    )?)
                } else {
                    None
                },
            }
            .repack(gpu, hc)
        };

        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let lp = format!("{p}.layers.{l}");
            let mixer = if cfg.layer_types[l] == LayerType::LinearAttention {
                let la = format!("{lp}.linear_attn");
                TokenMixer::Gdn(
                    GdnWeights {
                        lora: Default::default(),
                        in_proj_qkv: load_linear(
                            gpu,
                            w,
                            &format!("{la}.in_proj_qkv.weight"),
                            d.qkv_dim(),
                            hidden,
                        )?,
                        in_proj_z: load_linear(
                            gpu,
                            w,
                            &format!("{la}.in_proj_z.weight"),
                            d.z_dim(),
                            hidden,
                        )?,
                        in_proj_a: load_linear(
                            gpu,
                            w,
                            &format!("{la}.in_proj_a.weight"),
                            d.value_heads,
                            hidden,
                        )?,
                        in_proj_b: load_linear(
                            gpu,
                            w,
                            &format!("{la}.in_proj_b.weight"),
                            d.value_heads,
                            hidden,
                        )?,
                        conv_weight: up2(
                            gpu,
                            w,
                            &format!("{la}.conv1d.weight"),
                            d.qkv_dim(),
                            d.conv_kernel,
                        )?,
                        a_log: up1(gpu, w, &format!("{la}.A_log"))?,
                        dt_bias: up1(gpu, w, &format!("{la}.dt_bias"))?,
                        norm_weight: up1(gpu, w, &format!("{la}.norm.weight"))?,
                        out_proj: load_linear(
                            gpu,
                            w,
                            &format!("{la}.out_proj.weight"),
                            hidden,
                            d.z_dim(),
                        )?,
                        in_proj_ab: None,
                        in_proj_qkvz: None,
                    }
                    .fuse_ab(gpu)?
                    .fuse_qkvz(gpu)?,
                )
            } else {
                let sa = format!("{lp}.self_attn");
                let (nh, nkv, hd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
                TokenMixer::Qsa(QsaWeights {
                    lora: Default::default(),
                    q_proj: load_linear(
                        gpu,
                        w,
                        &format!("{sa}.q_proj.weight"),
                        nh * hd * 2,
                        hidden,
                    )?,
                    k_proj: load_linear(gpu, w, &format!("{sa}.k_proj.weight"), nkv * hd, hidden)?,
                    v_proj: load_linear(gpu, w, &format!("{sa}.v_proj.weight"), nkv * hd, hidden)?,
                    o_proj: load_linear(gpu, w, &format!("{sa}.o_proj.weight"), hidden, nh * hd)?,
                    q_norm: up1(gpu, w, &format!("{sa}.q_norm.weight"))?,
                    k_norm: up1(gpu, w, &format!("{sa}.k_norm.weight"))?,
                    ix_qk_proj: load_linear(
                        gpu,
                        w,
                        &format!("{sa}.indexer.index_qk_proj.weight"),
                        (ix.n_heads + ix.kv_heads) * ix.head_dim,
                        hidden,
                    )?,
                    ix_q_norm: up1(gpu, w, &format!("{sa}.indexer.q_layernorm.weight"))?,
                    ix_k_norm: up1(gpu, w, &format!("{sa}.indexer.k_layernorm.weight"))?,
                })
            };
            let mp = format!("{lp}.mlp");
            let moe = MoeWeights {
                lora: Default::default(),
                elora: Default::default(),
                router: load_linear(gpu, w, &format!("{mp}.gate.weight"), m.num_experts, hidden)?,
                gate_up: stack_experts(
                    gpu,
                    w,
                    &mp,
                    "gate_up_proj",
                    m.num_experts,
                    &[m.num_experts, 2 * m.intermediate, hidden],
                    pager,
                    l,
                    hipfire_runtime::weight_pager::ExpertRole::GateUp,
                )?,
                down: stack_experts(
                    gpu,
                    w,
                    &mp,
                    "down_proj",
                    m.num_experts,
                    &[m.num_experts, hidden, m.intermediate],
                    pager,
                    l,
                    hipfire_runtime::weight_pager::ExpertRole::Down,
                )?,
                shared_gate: load_linear(
                    gpu,
                    w,
                    &format!("{mp}.shared_expert.gate_proj.weight"),
                    m.shared_intermediate,
                    hidden,
                )?,
                shared_up: load_linear(
                    gpu,
                    w,
                    &format!("{mp}.shared_expert.up_proj.weight"),
                    m.shared_intermediate,
                    hidden,
                )?,
                shared_down: load_linear(
                    gpu,
                    w,
                    &format!("{mp}.shared_expert.down_proj.weight"),
                    hidden,
                    m.shared_intermediate,
                )?,
                shared_expert_gate: load_linear(
                    gpu,
                    w,
                    &format!("{mp}.shared_expert_gate.weight"),
                    1,
                    hidden,
                )?,
                shared_gu: None,
                router_sg: None,
                router_sg16: None,
                gate_up_tm: None,
                down_tm: None,
            }
            .fuse_shared(gpu)?;
            let ple = match cfg.ngram.as_ref().filter(|n| n.layer_idx == l) {
                Some(n) => {
                    let pl = format!("{lp}.ple");
                    Some(PleWeights {
                        key_proj: load_linear(
                            gpu,
                            w,
                            &format!("{pl}.key_proj.weight"),
                            width,
                            n.embed_dim,
                        )?,
                        value_proj: load_linear(
                            gpu,
                            w,
                            &format!("{pl}.value_proj.weight"),
                            hidden,
                            n.embed_dim,
                        )?,
                        norm_key: up1(gpu, w, &format!("{pl}.norm_key.weight"))?,
                        norm_query: up1(gpu, w, &format!("{pl}.norm_query.weight"))?,
                        norm_conv: up1(gpu, w, &format!("{pl}.norm_conv.weight"))?,
                        conv_weight: up2(
                            gpu,
                            w,
                            &format!("{pl}.conv1d.weight"),
                            width,
                            n.conv_kernel,
                        )?,
                        klora: Default::default(),
                        vlora: Default::default(),
                    })
                }
                None => None,
            };
            layers.push(LayerWeights {
                attn_hc: hcw(gpu, &format!("{lp}.attn_hyper_connection"), true)?,
                mlp_hc: hcw(gpu, &format!("{lp}.mlp_hyper_connection"), true)?,
                mixer,
                moe,
                ple,
            });
        }

        Ok(Self {
            layers,
            mixer: hcw(gpu, &format!("{p}.hyper_connection_mixer"), false)?,
            lm_head: load_linear(gpu, w, "lm_head.weight", cfg.vocab, hidden)?,
            lm_coarse: None,
        })
    }
}

impl TrunkState {
    /// f32 KV — the reference the parity examples difference against.
    pub fn new(gpu: &mut Gpu, cfg: &Qwen4ExpConfig, max_seq: usize) -> HipResult<Self> {
        Self::with_kv(gpu, cfg, max_seq, crate::attn_gpu::QsaKvMode::F32)
    }

    pub fn with_kv(
        gpu: &mut Gpu,
        cfg: &Qwen4ExpConfig,
        max_seq: usize,
        kv: crate::attn_gpu::QsaKvMode,
    ) -> HipResult<Self> {
        let mut gdn = Vec::with_capacity(cfg.layers);
        let mut qsa = Vec::with_capacity(cfg.layers);
        let mut ple = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let linear = cfg.layer_types[l] == LayerType::LinearAttention;
            gdn.push(if linear {
                Some(GdnState::zeros(gpu, cfg)?)
            } else {
                None
            });
            qsa.push(if linear {
                None
            } else {
                Some(QsaCache::with_kv(gpu, cfg, max_seq, kv)?)
            });
            ple.push(match cfg.ngram.as_ref().filter(|n| n.layer_idx == l) {
                Some(_) => Some(PleScratch::new(gpu, cfg)?),
                None => None,
            });
        }
        Ok(Self { gdn, qsa, ple })
    }
}

impl TrunkScratch {
    /// The last-position logits buffer, `[vocab]` f32, left populated by
    /// [`decode_step_into`]. Exposed so the serving seam can sample on the GPU
    /// instead of paying a `vocab`-wide download every token.
    pub fn logits(&self) -> &GpuTensor {
        &self.logits
    }

    /// The WIDE residual, `[hc_count * hidden]` f32, as left by the last
    /// [`decode_step_into`].
    ///
    /// This is what the MTP head consumes: `mtp.pre_fc_norm_hidden` is
    /// `[hc_count * hidden]`, so the head is fed the wide stream, not the
    /// collapsed output. Exposed so the head can be driven and scored against
    /// the trunk without a second forward.
    pub fn wide(&self) -> &GpuTensor {
        &self.wide
    }

    /// The COLLAPSED hidden, `[hidden]` f32 — the mixer output that feeds
    /// `lm_head`. The MTP's own output is the same shape, which is what makes a
    /// cosine between them meaningful.
    pub fn collapsed(&self) -> &GpuTensor {
        &self.collapsed
    }

    pub fn new(gpu: &mut Gpu, cfg: &Qwen4ExpConfig, max_seq: usize) -> HipResult<Self> {
        let width = cfg.gated_residual.count * cfg.hidden;
        Ok(Self {
            hc: HcScratch::new(gpu, cfg)?,
            gdn: GdnScratch::new(gpu, cfg)?,
            qsa: QsaScratch::new(gpu, cfg, max_seq)?,
            moe: MoeScratch::new(gpu, cfg)?,
            mixed: gpu.zeros(&[cfg.hidden], DType::F32)?,
            block_out: gpu.zeros(&[cfg.hidden], DType::F32)?,
            wide: gpu.zeros(&[width], DType::F32)?,
            ple_out: gpu.zeros(&[width], DType::F32)?,
            collapsed: gpu.zeros(&[cfg.hidden], DType::F32)?,
            logits: gpu.zeros(&[cfg.vocab], DType::F32)?,
            taps: None,
        })
    }
}

/// One token in, `[vocab]` logits out. Advances every layer's state.
///
/// `history` is the token stream INCLUDING this token; the n-gram window needs it
/// and it is EOS-segment aware, so a bare "previous two tokens" is not enough.
#[allow(clippy::too_many_arguments)]
/// One decode step, leaving the last-position logits in `s.logits` ON THE GPU.
///
/// This is the serving entry point. [`decode_step`] wraps it and downloads, which
/// is what the parity examples and tests want but costs a `vocab`-wide transfer
/// per token — 993 KB at the shipped 248320 vocab, every step, for a sampler that
/// may only need an argmax.
impl TrunkWeights {
    /// Map every DENSE linear's device buffer to its canonical artifact name,
    /// for `gpu.capture_names`.
    ///
    /// This is what makes Hessian capture work on this arch without a streamed
    /// calibration adapter. `weight_gemv` already carries the tap — "the single
    /// chokepoint that makes activation capture work for every arch that routes
    /// its linears through `weight_gemv`" — and qwen4_exp routes all of them
    /// through it. The streamed adapter exists for models that cannot be held
    /// resident; this one already loads paged and runs, so arming the tap over a
    /// live forward is the shorter path to a `.calib.hfq`.
    ///
    /// ROUTED EXPERTS ARE EXCLUDED. There are `n_experts` of them per layer and a
    /// full [K,K] Hessian each would not fit; they take the imatrix path instead
    /// (`CalibCollector::with_imatrix_only`), which is the same split the other
    /// families use. The names here must match the ARTIFACT's tensor names,
    /// because that is what `--hessian` looks up at quantize time.
    ///
    /// `max_k` caps which tensors are worth a Hessian. The accumulator is
    /// [K,K] f32 on device, so its cost is QUADRATIC in K while the benefit
    /// scales with the tensor's parameter count. The hyper-connection
    /// `input_mix_weight_down` projections are the pathological case here:
    /// K=10240 costs 419 MB each, 96 of them is ~40 GB of device memory, and
    /// each holds only 320x10240 = 3.3 M params. Capturing them OOM-killed this
    /// box; skipping them frees more memory than every other tensor combined
    /// and costs LDLQ on 0.2% of the model's weights. `None` captures
    /// everything.
    pub fn capture_map(&self, _cfg: &Qwen4ExpConfig, max_k: Option<usize>) -> Vec<(usize, String)> {
        let cap = max_k.unwrap_or(usize::MAX);
        let push = move |v: &mut Vec<(usize, String)>, t: &WeightTensor, name: String| {
            if t.k > cap {
                return;
            }
            v.push((t.buf.buf.as_ptr() as usize, name));
        };
        let hc = |v: &mut Vec<(usize, String)>, w: &HcWeights, base: &str| {
            push(
                v,
                &w.mix_down,
                format!("{base}.input_mix_weight_down.weight"),
            );
            push(v, &w.mix_up, format!("{base}.input_mix_weight_up.weight"));
            if let Some(bi) = w.block_inject.as_ref() {
                push(v, bi, format!("{base}.block_inject_weight.weight"));
            }
        };

        let p = "model.language_model";
        let mut out: Vec<(usize, String)> = Vec::new();
        // `HIPFIRE_CALIB_SET=gdn`: ONLY the GDN input projections, for an
        // experiment that requantizes them to 4 bits with LDLQ (they are
        // excluded below because the shipped recipe keeps them at 8 bits).
        // `trunk8`: every 8-bit trunk linear (GDN qkv/z/out_proj, QSA q/k/v/o),
        // for the 4-bit trellis trunk experiment.
        if crate::moe_gpu::expert_hessian_layers().is_some() {
            // Routed experts only; they are named at their call site.
            return out;
        }
        let set = std::env::var("HIPFIRE_CALIB_SET");
        let head = set.as_deref() == Ok("trunk8head");
        let trunk8 = set.as_deref() == Ok("trunk8") || head;
        if head {
            push(&mut out, &self.lm_head, "lm_head.weight".to_string());
        }
        if set.as_deref() == Ok("gdn") || trunk8 {
            for (l, lw) in self.layers.iter().enumerate() {
                match &lw.mixer {
                    TokenMixer::Gdn(g) => {
                        let la = format!("{p}.layers.{l}.linear_attn");
                        push(&mut out, &g.in_proj_qkv, format!("{la}.in_proj_qkv.weight"));
                        push(&mut out, &g.in_proj_z, format!("{la}.in_proj_z.weight"));
                        if trunk8 {
                            push(&mut out, &g.out_proj, format!("{la}.out_proj.weight"));
                        }
                    }
                    TokenMixer::Qsa(q) if trunk8 => {
                        let sa = format!("{p}.layers.{l}.self_attn");
                        push(&mut out, &q.q_proj, format!("{sa}.q_proj.weight"));
                        push(&mut out, &q.k_proj, format!("{sa}.k_proj.weight"));
                        push(&mut out, &q.v_proj, format!("{sa}.v_proj.weight"));
                        push(&mut out, &q.o_proj, format!("{sa}.o_proj.weight"));
                    }
                    _ => {}
                }
            }
            return out;
        }
        // `HIPFIRE_CALIB_SET=moe_pool`: ONLY each layer's shared-expert gate,
        // which reads the routed experts' input on every token -- the layer-
        // pooled Hessian `HIPFIRE_POOLED_EXPERT_HESSIAN` lends their gate_up.
        if std::env::var("HIPFIRE_CALIB_SET").as_deref() == Ok("moe_pool") {
            for (l, lw) in self.layers.iter().enumerate() {
                let name = format!("{p}.layers.{l}.mlp.shared_expert.gate_proj.weight");
                push(&mut out, &lw.moe.shared_gate, name);
            }
            return out;
        }
        for (l, lw) in self.layers.iter().enumerate() {
            let lp = format!("{p}.layers.{l}");
            hc(
                &mut out,
                &lw.attn_hc,
                &format!("{lp}.attn_hyper_connection"),
            );
            hc(&mut out, &lw.mlp_hc, &format!("{lp}.mlp_hyper_connection"));
            // GDN is deliberately NOT captured. Its projections are
            // `Oq8G256` — the PROTECTED 8-bit set — and LDLQ runs on the 4-bit
            // bulk, so a Hessian for them is never consulted. Capturing them
            // anyway cost ~7 GB of device accumulator and forced a `max_k` cap
            // that dropped the hyper-connection `mix_down` Hessians, which ARE
            // used. Verified by inspecting the shipped oq4 artifact:
            // `linear_attn.in_proj_qkv` is Oq8G256, `shared_expert.up_proj` is
            // Oq4G256 and is what carries `tiered OBS` in the quantize log.
            if let Some(ple) = lw.ple.as_ref() {
                let pl = format!("{lp}.ple");
                push(&mut out, &ple.key_proj, format!("{pl}.key_proj.weight"));
                push(&mut out, &ple.value_proj, format!("{pl}.value_proj.weight"));
            }
            if let TokenMixer::Qsa(q) = &lw.mixer {
                let sa = format!("{lp}.self_attn");
                push(&mut out, &q.q_proj, format!("{sa}.q_proj.weight"));
                push(&mut out, &q.k_proj, format!("{sa}.k_proj.weight"));
                push(&mut out, &q.v_proj, format!("{sa}.v_proj.weight"));
                push(&mut out, &q.o_proj, format!("{sa}.o_proj.weight"));
                push(
                    &mut out,
                    &q.ix_qk_proj,
                    format!("{sa}.indexer.index_qk_proj.weight"),
                );
            }
            let mp = format!("{lp}.mlp");
            push(&mut out, &lw.moe.router, format!("{mp}.gate.weight"));
            push(
                &mut out,
                &lw.moe.shared_gate,
                format!("{mp}.shared_expert.gate_proj.weight"),
            );
            push(
                &mut out,
                &lw.moe.shared_up,
                format!("{mp}.shared_expert.up_proj.weight"),
            );
            push(
                &mut out,
                &lw.moe.shared_down,
                format!("{mp}.shared_expert.down_proj.weight"),
            );
        }
        hc(
            &mut out,
            &self.mixer,
            &format!("{p}.hyper_connection_mixer"),
        );
        push(&mut out, &self.lm_head, "lm_head.weight".to_string());
        out
    }
}

/// Upload the MTP head (`mtp.layers.0` + its fusion projections and mixer).
///
/// Lives here rather than in `mtp_gpu` because the loaders it needs
/// (`load_linear`, `up1`, `stack_experts`) are this module's, and the head is
/// structurally one trunk layer — keeping the two uploads adjacent is what
/// stops them drifting. `pager` is deliberately `None`: the head is ~2.6 B
/// params against the trunk's 180 B, so its experts stay resident.
pub fn upload_mtp_head(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &dyn TensorReader,
) -> HipResult<crate::mtp_gpu::MtpWeightsGpu> {
    let (hidden, hc) = (cfg.hidden, cfg.gated_residual.count);
    let lr = cfg.gated_residual.lowrank;
    let (m, ix) = (&cfg.moe, &cfg.indexer);
    let (nh, nkv, hd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
    let lp = "mtp.layers.0";
    let sa = format!("{lp}.self_attn");
    let mp = format!("{lp}.mlp");

    let hcw = |gpu: &mut Gpu, base: &str, inject: bool| -> HipResult<HcWeights> {
        HcWeights {
            mix_up_bm: None,
            mix_up_bm_interleaved: false,
            block_inject_t: None,
            hc_norm: up1(gpu, w, &format!("{base}.hc_norm.weight"))?,
            mix_down: load_linear(
                gpu,
                w,
                &format!("{base}.input_mix_weight_down.weight"),
                lr,
                hc * hidden,
            )?,
            mix_up: load_linear(
                gpu,
                w,
                &format!("{base}.input_mix_weight_up.weight"),
                hc * hidden,
                lr,
            )?,
            block_inject: match inject {
                true => Some(load_linear(
                    gpu,
                    w,
                    &format!("{base}.block_inject_weight.weight"),
                    hc,
                    hc * hidden,
                )?),
                false => None,
            },
        }
        .repack(gpu, hc)
    };

    Ok(crate::mtp_gpu::MtpWeightsGpu {
        pre_fc_norm_hidden: up1(gpu, w, "mtp.pre_fc_norm_hidden.weight")?,
        pre_fc_norm_embedding: up1(gpu, w, "mtp.pre_fc_norm_embedding.weight")?,
        fc_hidden: load_linear(gpu, w, "mtp.fc_hidden.weight", hidden, hidden)?,
        fc_embedding: load_linear(gpu, w, "mtp.fc_embedding.weight", hidden, hidden)?,
        attn_hc: hcw(gpu, &format!("{lp}.attn_hyper_connection"), true)?,
        mlp_hc: hcw(gpu, &format!("{lp}.mlp_hyper_connection"), true)?,
        qsa: QsaWeights {
            lora: Default::default(),
            q_proj: load_linear(gpu, w, &format!("{sa}.q_proj.weight"), nh * hd * 2, hidden)?,
            k_proj: load_linear(gpu, w, &format!("{sa}.k_proj.weight"), nkv * hd, hidden)?,
            v_proj: load_linear(gpu, w, &format!("{sa}.v_proj.weight"), nkv * hd, hidden)?,
            o_proj: load_linear(gpu, w, &format!("{sa}.o_proj.weight"), hidden, nh * hd)?,
            q_norm: up1(gpu, w, &format!("{sa}.q_norm.weight"))?,
            k_norm: up1(gpu, w, &format!("{sa}.k_norm.weight"))?,
            ix_qk_proj: load_linear(
                gpu,
                w,
                &format!("{sa}.indexer.index_qk_proj.weight"),
                (ix.n_heads + ix.kv_heads) * ix.head_dim,
                hidden,
            )?,
            ix_q_norm: up1(gpu, w, &format!("{sa}.indexer.q_layernorm.weight"))?,
            ix_k_norm: up1(gpu, w, &format!("{sa}.indexer.k_layernorm.weight"))?,
        },
        moe: MoeWeights {
            lora: Default::default(),
            elora: Default::default(),
            router: load_linear(gpu, w, &format!("{mp}.gate.weight"), m.num_experts, hidden)?,
            gate_up: stack_experts(
                gpu,
                w,
                &mp,
                "gate_up_proj",
                m.num_experts,
                &[m.num_experts, 2 * m.intermediate, hidden],
                None,
                0,
                hipfire_runtime::weight_pager::ExpertRole::GateUp,
            )?,
            down: stack_experts(
                gpu,
                w,
                &mp,
                "down_proj",
                m.num_experts,
                &[m.num_experts, hidden, m.intermediate],
                None,
                0,
                hipfire_runtime::weight_pager::ExpertRole::Down,
            )?,
            shared_gate: load_linear(
                gpu,
                w,
                &format!("{mp}.shared_expert.gate_proj.weight"),
                m.shared_intermediate,
                hidden,
            )?,
            shared_up: load_linear(
                gpu,
                w,
                &format!("{mp}.shared_expert.up_proj.weight"),
                m.shared_intermediate,
                hidden,
            )?,
            shared_down: load_linear(
                gpu,
                w,
                &format!("{mp}.shared_expert.down_proj.weight"),
                hidden,
                m.shared_intermediate,
            )?,
            shared_expert_gate: load_linear(
                gpu,
                w,
                &format!("{mp}.shared_expert_gate.weight"),
                1,
                hidden,
            )?,
            shared_gu: None,
            router_sg: None,
            router_sg16: None,
            gate_up_tm: None,
            down_tm: None,
        }
        .fuse_shared(gpu)?,
        mixer: hcw(gpu, "mtp.hyper_connection_mixer", false)?,
    })
}

pub fn decode_step_into(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &TrunkWeights,
    st: &mut TrunkState,
    s: &mut TrunkScratch,
    embed_table: &[f32],
    ngram_rows: Option<&dyn crate::ngram_rows::NgramRows>,
    history: &[u32],
    pos: usize,
    eos: u32,
) -> HipResult<()> {
    let (hidden, hc) = (cfg.hidden, cfg.gated_residual.count);
    let tok = history[history.len() - 1] as usize;

    // Seed every stream with a COPY of the embedding — not zero-padding.
    let e = &embed_table[tok * hidden..(tok + 1) * hidden];
    let seeded: Vec<f32> = (0..hc).flat_map(|_| e.iter().copied()).collect();
    let wide = gpu.upload_f32(&seeded, &[hc * hidden])?;
    gpu.memcpy_dtod_auto(&s.wide.buf, &wide.buf, hc * hidden * 4)?;
    // Pooled, and a GpuTensor has no Drop: an upload that is not freed is gone
    // for the life of the process, every token.
    gpu.free_tensor(wide)?;

    let visible: Vec<usize> = (0..=pos).collect();

    // Each block's residual write is left to the next read (`hc_read_owed`),
    // which folds it into its first pass where it can.
    let mut owed = false;
    for l in 0..cfg.layers {
        let lw = &w.layers[l];

        // PLE is additive on the WIDE stream, before the residual read.
        if owed && lw.ple.is_some() {
            hc_write(gpu, cfg, &s.hc, &s.wide, &s.block_out)?;
            owed = false;
        }
        if let (Some(pw), Some(ps), Some(n), Some(src)) = (
            lw.ple.as_ref(),
            st.ple[l].as_mut(),
            cfg.ngram.as_ref(),
            ngram_rows,
        ) {
            let hasher = NgramHasher::from_config(n, cfg.vocab as u64, eos);
            let hd = n.head_dim();
            let ctx_len = n.ngram_size - 1;
            let mut hist: Vec<u32> = vec![eos; ctx_len];
            hist.extend_from_slice(history);
            let i = hist.len() - 1;
            let preds: Vec<Option<u32>> = hist[..i].iter().map(|&v| Some(v)).collect();
            let rows = hasher.rows(hist[i], &preds);
            // `heads_per_ngram` rows, whether they come from a resident slice or a
            // ranged read of the shard tensors — the trunk does not know which.
            // Prefetching first overlaps the uncached rows' device reads.
            src.prefetch(&rows, hd);
            let emb = src.gather(&rows, hd).map_err(|e| HipError::new(0, &e))?;
            let g_emb = gpu.upload_f32(&emb, &[n.embed_dim])?;
            ple_step(gpu, cfg, pw, ps, &s.wide, &g_emb, &s.ple_out)?;
            gpu.free_tensor(g_emb)?;
            gpu.add_inplace_f32(&s.wide, &s.ple_out)?;
        }

        // Token mixer, then MoE — same residual shape both times.
        let o = std::mem::take(&mut owed);
        hc_read_owed(
            gpu,
            cfg,
            &lw.attn_hc,
            &mut s.hc,
            &s.wide,
            &s.block_out,
            &s.mixed,
            o,
        )?;
        if let Some(t) = s.taps.as_mut() {
            t.write(gpu, l, &s.mixed, pos, 1, hidden)?;
        }
        match &lw.mixer {
            TokenMixer::Gdn(gw) => {
                let gs = st.gdn[l].as_mut().expect("gdn state on a linear layer");
                gdn_decode_step(gpu, cfg, gw, &mut s.gdn, gs, &s.mixed, &s.block_out)?;
            }
            TokenMixer::Qsa(qw) => {
                let cache = st.qsa[l].as_mut().expect("kv cache on a sparse-attn layer");
                qsa_decode_step(
                    gpu,
                    cfg,
                    qw,
                    &mut s.qsa,
                    cache,
                    &s.mixed,
                    pos,
                    &visible,
                    &s.block_out,
                )?;
            }
        }
        hc_read_owed(
            gpu,
            cfg,
            &lw.mlp_hc,
            &mut s.hc,
            &s.wide,
            &s.block_out,
            &s.mixed,
            true,
        )?;
        moe_forward(
            gpu,
            cfg,
            &lw.moe,
            &mut s.moe,
            &s.mixed,
            &s.block_out,
            Some(l),
        )?;
        owed = true;
    }

    // The mixer's own norm is the LAST normalisation — there is no `model.norm`.
    hc_read_owed(
        gpu,
        cfg,
        &w.mixer,
        &mut s.hc,
        &s.wide,
        &s.block_out,
        &s.collapsed,
        owed,
    )?;
    lm_head_rows(gpu, w, &s.collapsed, &s.logits, 1)?;
    crate::moe_gpu::moe_flush_trace(gpu, cfg, &mut s.moe)
}

/// The last layer past its token mixer, the output mixer and the logits, for
/// one row: `s.wide` holds its streams with the mixer's output written.
pub(crate) fn last_row_tail(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &TrunkWeights,
    s: &mut TrunkScratch,
) -> HipResult<()> {
    let l = cfg.layers - 1;
    let lw = &w.layers[l];
    hc_read_owed(
        gpu,
        cfg,
        &lw.mlp_hc,
        &mut s.hc,
        &s.wide,
        &s.block_out,
        &s.mixed,
        false,
    )?;
    moe_forward(
        gpu,
        cfg,
        &lw.moe,
        &mut s.moe,
        &s.mixed,
        &s.block_out,
        Some(l),
    )?;
    hc_read_owed(
        gpu,
        cfg,
        &w.mixer,
        &mut s.hc,
        &s.wide,
        &s.block_out,
        &s.collapsed,
        true,
    )?;
    lm_head_rows(gpu, w, &s.collapsed, &s.logits, 1)?;
    crate::moe_gpu::moe_flush_trace(gpu, cfg, &mut s.moe)
}

/// The trunk's `lm_head` over `n` rows of `x` into `y` (`[n][vocab]`). With a
/// coarse tier and a sampler a shortlist can serve (`lmhead_twostage` set:
/// greedy, or top-k within the shortlist), the rows read the 2-bit tier once and
/// rescore their own shortlists exactly, the tail `-inf`; otherwise the full
/// GEMV/GEMM.
pub fn lm_head_rows(
    gpu: &mut Gpu,
    w: &TrunkWeights,
    x: &GpuTensor,
    y: &GpuTensor,
    n: usize,
) -> HipResult<()> {
    let h = &w.lm_head;
    if let (Some(c), Some(k)) = (
        w.lm_coarse.as_ref(),
        hipfire_runtime::llama::lmhead_twostage_shortlist(),
    ) {
        return hipfire_rdna::lmhead_twostage::lmhead_twostage_serve_q8_rows(
            gpu, &h.buf, c, x, y, h.m, h.k, k, n,
        )
        .map_err(|e| HipError::new(0, &e));
    }
    if n == 1 {
        hipfire_runtime::weights::weight_gemv(gpu, h, x, y)
    } else {
        hipfire_runtime::weights::weight_gemm(gpu, h, x, y, n)
    }
}

/// [`decode_step_into`] followed by a download of the logits.
#[allow(clippy::too_many_arguments)]
pub fn decode_step(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &TrunkWeights,
    st: &mut TrunkState,
    s: &mut TrunkScratch,
    embed_table: &[f32],
    ngram_rows: Option<&dyn crate::ngram_rows::NgramRows>,
    history: &[u32],
    pos: usize,
    eos: u32,
) -> HipResult<Vec<f32>> {
    decode_step_into(
        gpu,
        cfg,
        w,
        st,
        s,
        embed_table,
        ngram_rows,
        history,
        pos,
        eos,
    )?;
    gpu.download_f32(&s.logits)
}

// ── GPU teardown and per-sequence reset ─────────────────────────────────────
//
// Exhaustive destructures throughout, so a field added later fails to compile
// until someone decides whether it needs freeing (see the note in `hc_gpu.rs`).
// An `unload` that silently leaks has no test that would catch it, and this model
// is 360 GB.

impl TokenMixer {
    pub fn free(self, gpu: &mut Gpu) {
        match self {
            TokenMixer::Gdn(w) => w.free(gpu),
            TokenMixer::Qsa(w) => w.free(gpu),
        }
    }
}

impl LayerWeights {
    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            attn_hc,
            mlp_hc,
            mixer,
            moe,
            ple,
        } = self;
        attn_hc.free(gpu);
        mlp_hc.free(gpu);
        mixer.free(gpu);
        moe.free(gpu);
        if let Some(p) = ple {
            p.free(gpu);
        }
    }
}

impl TrunkWeights {
    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            layers,
            mixer,
            lm_head,
            lm_coarse,
        } = self;
        for l in layers {
            l.free(gpu);
        }
        mixer.free(gpu);
        let _ = gpu.free_tensor(lm_head.buf);
        if let Some(c) = lm_coarse {
            let _ = gpu.free_tensor(c.q4);
            let _ = gpu.free_tensor(c.scales);
        }
    }
}

impl TrunkState {
    /// Drop everything carried between sequences.
    ///
    /// All three halves matter and they fail differently: a stale GDN recurrent
    /// state or PLE conv ring silently conditions the next prompt on the last
    /// one, while a stale KV `len` makes attention read positions the new
    /// sequence never wrote.
    pub fn reset(&mut self, gpu: &mut Gpu) -> HipResult<()> {
        for g in self.gdn.iter().flatten() {
            g.reset(gpu)?;
        }
        for q in self.qsa.iter_mut().flatten() {
            q.reset();
        }
        for p in self.ple.iter().flatten() {
            p.reset(gpu)?;
        }
        Ok(())
    }

    /// Make this state a deep copy of `src` (a session fork). Both must have
    /// been built by `with_kv` for the same config, `max_seq` and KV mode.
    pub fn copy_from(&mut self, gpu: &mut Gpu, src: &TrunkState) -> HipResult<()> {
        for (d, s) in self.gdn.iter().zip(&src.gdn) {
            if let (Some(d), Some(s)) = (d, s) {
                d.copy_from(gpu, s)?;
            }
        }
        for (d, s) in self.qsa.iter_mut().zip(&src.qsa) {
            if let (Some(d), Some(s)) = (d, s) {
                d.copy_from(gpu, s)?;
            }
        }
        for (d, s) in self.ple.iter().zip(&src.ple) {
            if let (Some(d), Some(s)) = (d, s) {
                d.copy_from(gpu, s)?;
            }
        }
        Ok(())
    }

    /// `(sparse-attention KV + indexer keys, GDN + PLE recurrent)` device bytes.
    pub fn resident_bytes(&self) -> (usize, usize) {
        let kv = self.qsa.iter().flatten().map(|q| q.resident_bytes()).sum();
        let gdn: usize = self
            .gdn
            .iter()
            .flatten()
            .map(|g| g.recurrent.buf.size() + g.conv.buf.size())
            .sum();
        let ple: usize = self
            .ple
            .iter()
            .flatten()
            .map(|p| p.conv_state.buf.size())
            .sum();
        (kv, gdn + ple)
    }

    /// A state with no layers: the parked slot while no session is active.
    /// Forwarding through it is refused (`is_parked`), never indexed.
    pub fn parked() -> Self {
        Self {
            gdn: Vec::new(),
            qsa: Vec::new(),
            ple: Vec::new(),
        }
    }

    /// Positions the sparse-attention caches hold; `None` without one.
    pub fn capacity(&self) -> Option<usize> {
        self.qsa.iter().flatten().map(|q| q.max_seq()).min()
    }

    pub fn is_parked(&self) -> bool {
        self.gdn.is_empty()
    }

    pub fn free(self, gpu: &mut Gpu) {
        let Self { gdn, qsa, ple } = self;
        for g in gdn.into_iter().flatten() {
            g.free(gpu);
        }
        for q in qsa.into_iter().flatten() {
            q.free(gpu);
        }
        for p in ple.into_iter().flatten() {
            p.free(gpu);
        }
    }
}

impl TrunkScratch {
    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            hc,
            gdn,
            qsa,
            moe,
            mixed,
            block_out,
            wide,
            ple_out,
            collapsed,
            logits,
            // A view into the drafter's scratch, which frees it.
            taps: _,
        } = self;
        hc.free(gpu);
        gdn.free(gpu);
        qsa.free(gpu);
        moe.free(gpu);
        for t in [mixed, block_out, wide, ple_out, collapsed, logits] {
            let _ = gpu.free_tensor(t);
        }
    }
}

#[cfg(test)]
mod expert_load_tests {
    /// The native-quantised expert path must PRE-CHECK before `oq4_arch_load`.
    ///
    /// `oq4_pack_arch_combined` asserts on a ragged K, and an assert in a loader
    /// aborts the whole daemon rather than failing one model. The fixture here has
    /// `moe_intermediate_size = 256`, so it never exercises this — but the SHIPPED
    /// model is 640, meaning every routed `down_proj` in the real checkpoint takes
    /// the ragged branch. This pins the arithmetic that makes the guard necessary.
    #[test]
    fn shipped_down_proj_k_is_ragged_and_must_be_pre_checked() {
        use hipfire_runtime::oq4_arch::oq4_arch_unsupported_reason;
        // Routed down_proj on the shipped geometry: [hidden 2560, mi 640].
        assert!(
            oq4_arch_unsupported_reason(2560, 640).is_some(),
            "K=640 is not 256-aligned; without the pre-check this asserts"
        );
        // gate_up on the same layer is [2*mi, hidden] — K = hidden, which is fine.
        assert!(oq4_arch_unsupported_reason(1280, 2560).is_none());
    }
}
