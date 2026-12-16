// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

//! The routed MoE block on the GPU. Mirrors [`crate::moe::MoeLayer`].
//!
//! Routing is `moe_softmax_topk_renorm`, which takes `k_top` at RUNTIME. It used
//! to be a compile-time `#define K_TOP 8`; this family routes top-10 of 512, so a
//! fixed 8 silently dropped two experts per token.
//!
//! ponytail: experts are dispatched one GEMV at a time over `sub_offset` views of
//! the stacked weights, which costs a device sync per token to read the selected
//! indices. That is the correctness path. The fused/indexed expert GEMVs already
//! in this tree are the performance answer, and they want the `mi % 256` and
//! `k_top` admission work (M17/M18) before they accept this geometry.

use crate::config::Qwen4ExpConfig;
use hipfire_rdna::{DType, Gpu, GpuTensor, HipError, HipResult};
use hipfire_runtime::weights::{weight_gemm, weight_gemv, weight_gemv_shared_x, WeightTensor};

/// The routed experts for ONE projection, in a single allocation.
///
/// One buffer, not `n_experts` of them, and that is a hardware decision rather
/// than tidiness: gfx1151 rounds every GTT allocation up to 2 MiB, so a 512-expert
/// model allocated per expert pays that rounding 512 times per projection per
/// layer. The measured cost of getting this wrong on a comparable model was
/// 105 GB against 66 GB for the same weights.
///
/// The experts sit back to back, each region SELF-CONTAINED so a per-expert view
/// is one offset. For a quantised Opus dtype that region is the combined
/// `[int8 weights | f32 scales]` form the kernels expect — which is why the
/// experts cannot simply be a stride into one flat weight plane: `weight_gemv`
/// finds a tensor's scales immediately after its own weights.
/// Where one projection's routed experts live.
///
/// Two residencies, and the choice is about MEMORY, not correctness — both serve
/// identical weights:
///
/// * [`Resident`](Self::Resident) uploads every expert at load, in ONE allocation
///   per projection. gfx1151 rounds each GTT allocation up to 2 MiB, so a
///   512-expert model allocated per expert would pay that rounding 512 times per
///   projection per layer.
/// * [`Paged`](Self::Paged) holds nothing and asks the weight pager per routed
///   expert, which evicts under a budget.
pub enum ExpertStack {
    Resident {
        buf: GpuTensor,
        dtype: DType,
        /// Per-expert output rows.
        rows: usize,
        /// Per-expert input dim (K).
        cols: usize,
        /// Elements between the start of one expert's region and the next.
        stride: usize,
    },
    Paged(Box<PagedExperts>),
}

impl ExpertStack {
    pub fn is_paged(&self) -> bool {
        matches!(self, ExpertStack::Paged(_))
    }

    pub fn dtype(&self) -> DType {
        match self {
            ExpertStack::Resident { dtype, .. } => *dtype,
            // Expert 0's, for diagnostics; per-expert calls use their own.
            ExpertStack::Paged(p) => p.dtypes[0],
        }
    }

    /// Elements this projection currently holds ITSELF.
    ///
    /// Zero when paged: the pager accounts for the whole model in one budget, so
    /// asking a single projection what it holds would double-count across layers
    /// and roles. `WeightPager::module_stats()` is the honest number there.
    pub fn resident_elems(&self) -> usize {
        match self {
            ExpertStack::Resident { buf, .. } => buf.numel(),
            ExpertStack::Paged(_) => 0,
        }
    }

    /// The pager's lifetime eviction count (0 for resident stacks): a table of
    /// expert pointers stays valid while this does not change.
    pub fn evictions(&self) -> HipResult<u64> {
        let ExpertStack::Paged(p) = self else {
            return Ok(0);
        };
        let pager = p
            .pager
            .lock()
            .map_err(|_| HipError::new(0, "qwen4_exp: expert pager mutex poisoned"))?;
        Ok(pager.module_stats().module_evictions)
    }

    /// Start reading the non-resident experts of `experts` from disk without
    /// waiting (a no-op for resident stacks).
    pub fn prefetch(&self, experts: &[usize]) -> HipResult<()> {
        let ExpertStack::Paged(p) = self else {
            return Ok(());
        };
        let pager = p
            .pager
            .lock()
            .map_err(|_| HipError::new(0, "qwen4_exp: expert pager mutex poisoned"))?;
        let keys: Vec<_> = experts
            .iter()
            .map(|&e| hipfire_runtime::weight_pager::ExpertModuleKey {
                layer: p.layer,
                expert: e as u16,
            })
            .collect();
        pager.prefetch_expert_modules(&keys);
        Ok(())
    }

    /// The experts of `experts` that are not resident right now.
    pub fn missing(&self, experts: &[usize]) -> HipResult<Vec<usize>> {
        let ExpertStack::Paged(p) = self else {
            return Ok(Vec::new());
        };
        let pager = p
            .pager
            .lock()
            .map_err(|_| HipError::new(0, "qwen4_exp: expert pager mutex poisoned"))?;
        Ok(experts
            .iter()
            .copied()
            .filter(|&e| {
                !pager.is_expert_module_resident(hipfire_runtime::weight_pager::ExpertModuleKey {
                    layer: p.layer,
                    expert: e as u16,
                })
            })
            .collect())
    }

    /// After paging a SET of experts in, whether every one of them is still
    /// resident: under a tight budget, admitting a later expert can evict an
    /// earlier one, and a kernel that holds all their pointers at once must not
    /// run then. Always true for resident stacks.
    pub fn all_resident(&self, experts: &[usize]) -> HipResult<bool> {
        let ExpertStack::Paged(p) = self else {
            return Ok(true);
        };
        let pager = p
            .pager
            .lock()
            .map_err(|_| HipError::new(0, "qwen4_exp: expert pager mutex poisoned"))?;
        Ok(experts.iter().all(|&e| {
            pager.is_expert_module_resident(hipfire_runtime::weight_pager::ExpertModuleKey {
                layer: p.layer,
                expert: e as u16,
            })
        }))
    }

    /// A `WeightTensor` view of expert `e`, paging it in first if needed.
    ///
    /// The 2-D shape has to be restored explicitly for F32. `sub_offset` returns
    /// a flat `[len]` view and the F32 GEMV reads `shape[1]` for its inner
    /// dimension, so leaving it 1-D indexes out of bounds. Quantised paths take
    /// `m`/`k` from the `WeightTensor` and never read the shape.
    pub fn expert(&self, gpu: &mut Gpu, e: usize) -> HipResult<WeightTensor> {
        let (buf, dtype, rows, cols) = match self {
            ExpertStack::Resident {
                buf,
                dtype,
                rows,
                cols,
                stride,
            } => (buf.sub_offset(e * *stride, *stride), *dtype, *rows, *cols),
            ExpertStack::Paged(p) => {
                use hipfire_runtime::weight_pager::{ExpertModuleKey, ExpertRole};
                let key = ExpertModuleKey {
                    layer: p.layer,
                    expert: e as u16,
                };
                let mut pager = p
                    .pager
                    .lock()
                    .map_err(|_| HipError::new(0, "qwen4_exp: expert pager mutex poisoned"))?;
                pager
                    .ensure_expert_module_resident(key, gpu)
                    .map_err(|err| {
                        HipError::new(
                            0,
                            &format!("qwen4_exp paged expert l{} e{e}: {err}", p.layer),
                        )
                    })?;
                let views = pager.resident_expert_views(key).ok_or_else(|| {
                    HipError::new(
                        0,
                        &format!(
                            "qwen4_exp paged expert l{} e{e}: resident but no view",
                            p.layer
                        ),
                    )
                })?;
                // One module holds BOTH projections back to back, so each role is
                // an offset into the same buffer — which is also why the GTT
                // rounding is paid once per expert rather than twice.
                let rel = match p.role {
                    ExpertRole::GateUp => views.gate_up_rel,
                    ExpertRole::Down => views.down_rel,
                };
                let len = views.buf.numel().saturating_sub(rel);
                (views.buf.sub_offset(rel, len), p.dtypes[e], p.rows, p.cols)
            }
        };
        let mut buf = buf;
        if dtype == DType::F32 {
            buf.shape = vec![rows, cols];
        } else if dtype == DType::BF16 {
            buf.shape = vec![rows, cols];
            buf.dtype = DType::BF16;
        }
        Ok(WeightTensor {
            buf,
            gpu_dtype: dtype,
            m: rows,
            k: cols,
            row_stride: 0,
            paro: None,
            awq_scale: None,
        })
    }

    /// Both projections of expert `e`, resolved in ONE pager round-trip.
    ///
    /// `gate_up.expert()` + `down.expert()` each take the mutex, hash the key and
    /// call `ensure_expert_module_resident` — **for the same module**, since one
    /// module holds both projections. The second is a cache hit but still pays
    /// lock, hash and an LRU touch. At 48 layers x top-10 that is ~960 round
    /// trips per token where ~480 suffice.
    ///
    /// That overhead is the cost, not fetching: a 48 GiB budget with ZERO
    /// evictions measured no faster (0.27 s/tok) than an 8 GiB budget thrashing
    /// 15670 of them (0.25) — so the paged-vs-eager gap is fixed per-access work.
    ///
    /// Residency is still ensured immediately before use, so nothing may be
    /// evicted between ensuring and reading it. That is why this resolves ONE
    /// expert rather than pre-ensuring the whole top-k: with a tight budget,
    /// ensuring expert k can evict expert 1.
    pub fn expert_pair(
        gate_up: &ExpertStack,
        down: &ExpertStack,
        gpu: &mut Gpu,
        e: usize,
    ) -> HipResult<(WeightTensor, WeightTensor)> {
        // Only the paged/paged case can share a round-trip; anything else falls
        // back to the independent path, which is already lock-free.
        let (ExpertStack::Paged(gp), ExpertStack::Paged(dp)) = (gate_up, down) else {
            return Ok((gate_up.expert(gpu, e)?, down.expert(gpu, e)?));
        };
        debug_assert_eq!(
            gp.layer, dp.layer,
            "gate_up and down must page from the same layer"
        );
        use hipfire_runtime::weight_pager::ExpertModuleKey;
        let key = ExpertModuleKey {
            layer: gp.layer,
            expert: e as u16,
        };
        use hipfire_runtime::weight_pager::page_timing::{self, Phase};
        let t_pair = page_timing::enabled().then(std::time::Instant::now);
        let mut pager = page_timing::timed(Phase::MutexWait, || {
            gp.pager
                .lock()
                .map_err(|_| HipError::new(0, "qwen4_exp: expert pager mutex poisoned"))
        })?;
        pager
            .ensure_expert_module_resident(key, gpu)
            .map_err(|err| {
                HipError::new(
                    0,
                    &format!("qwen4_exp paged expert l{} e{e}: {err}", gp.layer),
                )
            })?;
        let t_views = page_timing::enabled().then(std::time::Instant::now);
        let views = pager.resident_expert_views(key).ok_or_else(|| {
            HipError::new(
                0,
                &format!(
                    "qwen4_exp paged expert l{} e{e}: resident but no view",
                    gp.layer
                ),
            )
        })?;
        // Slice to the role's OWN length. Taking "the rest of the module" made
        // gate_up's view include down_proj's bytes, and the compact Opus arm of
        // `weight_gemv` derives its block stride from the view
        // (`block_stride = byte_size / blocks`) -- so an over-long view yields an
        // over-large stride, which reads the same bytes as a different format.
        // The `% blocks` guard there divides evenly often enough to miss it, so
        // the failure surfaced as non-finite logits rather than an error.
        if let Some(t) = t_views {
            page_timing::record(Phase::Views, t.elapsed().as_nanos() as u64);
        }
        let mk = |rel: usize, own_len: usize, p: &PagedExperts| -> WeightTensor {
            let rest = views.buf.numel().saturating_sub(rel);
            let len = if own_len > 0 { own_len.min(rest) } else { rest };
            let mut buf = views.buf.sub_offset(rel, len);
            if p.dtypes[e] == DType::F32 {
                buf.shape = vec![p.rows, p.cols];
            } else if p.dtypes[e] == DType::BF16 {
                // The pager's bytes are Raw; the BF16 GEMMs check the view's dtype.
                buf.shape = vec![p.rows, p.cols];
                buf.dtype = DType::BF16;
            }
            WeightTensor {
                buf,
                gpu_dtype: p.dtypes[e],
                m: p.rows,
                k: p.cols,
                row_stride: 0,
                paro: None,
                awq_scale: None,
            }
        };
        let out = (
            mk(views.gate_up_rel, views.gate_up_len, gp),
            mk(views.down_rel, views.down_len, dp),
        );
        if let Some(t) = t_pair {
            page_timing::record(Phase::ExpertPair, t.elapsed().as_nanos() as u64);
        }
        Ok(out)
    }

    pub fn free(self, gpu: &mut Gpu) {
        match self {
            ExpertStack::Resident { buf, .. } => {
                let _ = gpu.free_tensor(buf);
            }
            // The pager owns paged buffers and frees them on eviction/unload.
            ExpertStack::Paged(_) => {}
        }
    }
}

/// Routed experts served by [`hipfire_runtime::weight_pager::WeightPager`].
///
/// Holds no weights: it names the layer and asks the pager for each expert as it
/// is routed to. Residency, LRU eviction, GTT-aware accounting and the transport
/// are the pager's, not this crate's — an earlier version of this feature grew
/// its own cache and got only the easy half (a HashMap, no eviction).
///
/// The pager is shared across every layer, so its budget is one budget for the
/// whole model rather than a per-layer allowance that cannot see the others.
/// The shared expert pager, as the loader and the MoE forward pass hold it.
pub type ExpertPager = std::sync::Arc<std::sync::Mutex<hipfire_runtime::weight_pager::WeightPager>>;

pub struct PagedExperts {
    /// Shared across every layer and both roles, so the eviction budget is ONE
    /// budget for the model. `Arc<Mutex<_>>` rather than `Rc<RefCell<_>>` because
    /// `ServingBackend` is `Send`; serving is single-threaded, so the lock is
    /// uncontended.
    pub pager: ExpertPager,
    pub layer: u16,
    pub role: hipfire_runtime::weight_pager::ExpertRole,
    /// Per EXPERT: a mixed-precision artifact may store hot experts at 8 bits and
    /// the rest at 4 within one stack (heretic plan, H0). Each comes from that
    /// expert's own module entry.
    pub dtypes: Vec<DType>,
    pub rows: usize,
    pub cols: usize,
}

pub struct MoeWeights {
    /// `[n_experts, hidden]`
    pub router: WeightTensor,
    /// `[n_experts, 2 * mi, hidden]`, gate first.
    pub gate_up: ExpertStack,
    /// `[n_experts, hidden, mi]`.
    pub down: ExpertStack,
    /// `[shared_mi, hidden]` each.
    pub shared_gate: WeightTensor,
    pub shared_up: WeightTensor,
    /// `[hidden, shared_mi]`
    pub shared_down: WeightTensor,
    /// Imported LoRA deltas on `shared_down` (empty: none). Non-empty keeps the
    /// shared expert out of the routed slot kernels, whose fused SwiGLU never
    /// materialises the down projection's input.
    pub lora: crate::lora::SiteLoras,
    /// Routed-expert deltas; non-empty sends the layer down the per-expert paths.
    pub elora: crate::lora::ExpertLoras,
    /// `[1, hidden]`
    pub shared_expert_gate: WeightTensor,
    /// `shared_gate` and `shared_up` as one Opus-4 weight `[2 * shared_mi,
    /// hidden]` (both nibble blocks, then both scale blocks): one rotation and
    /// one GEMV for the pair. Set by [`MoeWeights::fuse_shared`].
    pub shared_gu: Option<GpuTensor>,
    /// BF16 `router` with `shared_expert_gate` as row `n_experts`: decode's
    /// router GEMV also yields the shared gate logit (one launch, not two).
    /// Set by [`MoeWeights::fuse_shared`].
    pub router_sg: Option<WeightTensor>,
    /// `router_sg` as f16 (exact: bf16 has the shorter mantissa), for the
    /// prefill's f16 hipBLASLt route.
    pub router_sg16: Option<GpuTensor>,
    /// The layer's gate_up experts repacked tile-major for the prefill
    /// (`Gpu::moe_tm_pack`, `moe_tm_bytes` each). Set by [`build_moe_tm`].
    pub gate_up_tm: Option<GpuTensor>,
    /// The layer's Oq4G256 down experts repacked tile-major for the prefill
    /// (`Gpu::moe_tm_pack_dn`, `moe_tm_dn_bytes` each). Set by
    /// [`build_moe_tm`] once every layer has its gate_up copies.
    pub down_tm: Option<GpuTensor>,
}

pub struct MoeScratch {
    logits: GpuTensor,
    /// `[num_experts as id bits | topk_idx | topk_w]`. Element 0 is the shared
    /// expert's table id (constant), so `[0, k]` is the id list of the table
    /// path's shared-in-slot-0 launch. The fields below are views of it.
    topk_all: GpuTensor,
    /// `[topk_idx | topk_w]`, the trace record's layout, so staging the
    /// router telemetry is one copy.
    topk_both: GpuTensor,
    /// `[shared | topk_idx]`: k + 1 slot ids.
    topk_ids1: GpuTensor,
    topk_idx: GpuTensor,
    topk_w: GpuTensor,
    gu: GpuTensor,
    inter: GpuTensor,
    expert_out: GpuTensor,
    sg: GpuTensor,
    sinter: GpuTensor,
    sout: GpuTensor,
    sgate: GpuTensor,
    // Expert-slot decode (`moe_forward_slots`): every routed expert at once.
    x_rot: GpuTensor,
    slot_gu: GpuTensor,
    slot_inter: GpuTensor,
    slot_rot: GpuTensor,
    slot_out: GpuTensor,
    /// Per trunk layer: device tables of every expert's gate_up/down pointer,
    /// once the layer is fully resident (see `moe_forward_table`).
    tables: Vec<ExpertTables>,
    /// `[layers][2k]` top-k ids then weights, staged on the device by the table
    /// path so router telemetry needs one download per token, not one per layer.
    trace_buf: GpuTensor,
    trace_pending: Vec<usize>,
    /// One layer's table may be built (paging its cold experts in) per decode
    /// token, so the one-time warm-up is spread over the first ~layers tokens
    /// instead of stalling one of them. Re-armed at the end of each token.
    build_armed: bool,
}

/// How a routed gate_up projection is stored, for the slot / table / tile paths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum GuFmt {
    /// `Oq4G256`: FWHT-256 frame, f32 scale per 256.
    #[default]
    Oq4,
    /// `OqCompactG128` with this block stride: FWHT-128 frame, f16 scale and
    /// overlay entries per 128 (the format `down` already uses).
    Compact128(usize),
    /// `Oq8G256` / `Oq8G128` (this group): int8 rows, f32 scale per group. The
    /// decode slot kernels only (the MTP head's experts).
    Oq8(usize),
}

/// Bytes per 128-column block of a compact G128 tensor, when it divides evenly.
pub(crate) fn g128_stride(t: &WeightTensor) -> Option<usize> {
    let blocks = t.m * (t.k / 128);
    (blocks > 0 && t.buf.byte_size() % blocks == 0).then(|| t.buf.byte_size() / blocks)
}

/// The expert storage the slot kernels cover for an `[m, k]` projection, no AWQ.
pub(crate) fn slot_fmt(t: &WeightTensor, m: usize, k: usize) -> Option<GuFmt> {
    if t.awq_scale.is_some() || (t.m, t.k) != (m, k) {
        return None;
    }
    match t.gpu_dtype {
        DType::Oq4G256 if k % 256 == 0 => Some(GuFmt::Oq4),
        DType::OqCompactG128 => g128_stride(t).map(GuFmt::Compact128),
        DType::Oq8G256 if k % 256 == 0 => Some(GuFmt::Oq8(256)),
        DType::Oq8G128 if k % 128 == 0 => Some(GuFmt::Oq8(128)),
        _ => None,
    }
}

/// The gate_up storage the slot/tile kernels cover, `[2*mi, hidden]`, no AWQ.
pub(crate) fn gu_fmt(gu: &WeightTensor, mi: usize, hidden: usize) -> Option<GuFmt> {
    slot_fmt(gu, 2 * mi, hidden)
}

/// SwiGLU of the slots' interleaved gate_up rows, rotated into down's frame,
/// then down for every slot (`rows` input rows: the WMMA kernel's grouping).
#[allow(clippy::too_many_arguments)]
fn down_slots(
    gpu: &mut Gpu,
    fmt: GuFmt,
    weights: hipfire_rdna::SlotWeights<'_>,
    gu: &GpuTensor,
    rot: &GpuTensor,
    out: &GpuTensor,
    mi: usize,
    hidden: usize,
    slots: usize,
    rows: usize,
    id8: Option<usize>,
) -> HipResult<()> {
    match fmt {
        GuFmt::Oq4 => {
            // Oq8G256 shares Oq4G256's FWHT-256 frame, so one rotation serves
            // the 8-bit entry too.
            gpu.swiglu_rotate_x_mq(gu, rot, mi, slots)?;
            gpu.gemv_oq4_grouped_slots_id8(weights, rot, mi, out, hidden, mi, 256, id8)
        }
        GuFmt::Compact128(bs) => {
            gpu.swiglu_rotate_x_mq_128(gu, rot, mi, slots)?;
            if gpu.gemm_oqc128_slots_wmma(weights, rot, mi, out, hidden, mi, bs, rows)? {
                return Ok(());
            }
            gpu.gemv_oq_compact_grouped_slots(weights, rot, mi, out, hidden, mi, 128, bs)
        }
        GuFmt::Oq8(g) => {
            if g == 256 {
                gpu.swiglu_rotate_x_mq(gu, rot, mi, slots)?;
            } else {
                gpu.swiglu_rotate_x_mq_128(gu, rot, mi, slots)?;
            }
            gpu.gemv_oq8_grouped_slots(weights, rot, mi, out, hidden, mi, g)
        }
    }
}

/// Rotate `rows` input rows of `hidden` into gate_up's frame and run gate_up
/// for every slot. `x_stride` / `weights` are as for the slot kernels.
#[allow(clippy::too_many_arguments)]
fn gate_up_slots(
    gpu: &mut Gpu,
    fmt: GuFmt,
    weights: hipfire_rdna::SlotWeights<'_>,
    x: &GpuTensor,
    xr: &GpuTensor,
    rows: usize,
    x_stride: usize,
    out: &GpuTensor,
    mi: usize,
    hidden: usize,
) -> HipResult<()> {
    match fmt {
        GuFmt::Oq4 => {
            gpu.rotate_x_mq(x, xr, rows * hidden)?;
            gpu.gemv_oq4_grouped_slots(weights, xr, x_stride, out, 2 * mi, hidden, 256)
        }
        GuFmt::Compact128(bs) => {
            gpu.rotate_x_mq_128(x, xr, rows * hidden)?;
            if gpu.gemm_oqc128_slots_wmma(weights, xr, x_stride, out, 2 * mi, hidden, bs, rows)? {
                return Ok(());
            }
            gpu.gemv_oq_compact_grouped_slots(weights, xr, x_stride, out, 2 * mi, hidden, 128, bs)
        }
        GuFmt::Oq8(g) => {
            if g == 256 {
                gpu.rotate_x_mq(x, xr, rows * hidden)?;
            } else {
                gpu.rotate_x_mq_128(x, xr, rows * hidden)?;
            }
            gpu.gemv_oq8_grouped_slots(weights, xr, x_stride, out, 2 * mi, hidden, g)
        }
    }
}

/// One layer's device expert tables, valid while the pager has not evicted
/// since they were built.
#[derive(Default)]
pub struct ExpertTables {
    gu: Option<GpuTensor>,
    dn: Option<GpuTensor>,
    dn_fmt: GuFmt,
    gu_fmt: GuFmt,
    /// Entry `num_experts` of both tables is the shared expert (fused gate_up,
    /// down), same shapes and format as the routed ones.
    shared: bool,
    /// The shared entry's `down` is Oq8G256 beside Oq4G256 routed ones (the
    /// slot kernel's `id8`): 8 bits on the one expert every token reads.
    shared8: bool,
    evictions: u64,
    /// Decode steps until the next build attempt after one failed.
    retry_in: u32,
}

impl MoeScratch {
    pub fn new(gpu: &mut Gpu, cfg: &Qwen4ExpConfig) -> HipResult<Self> {
        let m = &cfg.moe;
        let z = |g: &mut Gpu, n: usize| g.zeros(&[n], DType::F32);
        let k = m.experts_per_tok;
        let mut init = vec![0.0f32; 2 * k + 1];
        init[0] = f32::from_bits(m.num_experts as u32);
        let topk_all = gpu.upload_f32(&init, &[2 * k + 1])?;
        let topk_both = topk_all.sub_offset(1, 2 * k);
        Ok(Self {
            // + 1: the shared expert's gate logit under `router_sg`.
            logits: z(gpu, m.num_experts + 1)?,
            // No I32 dtype in this tree: integer buffers ride f32 storage and are
            // read back through `to_bits`, the same convention the QSA slot list uses.
            topk_idx: topk_both.sub_offset(0, k),
            topk_w: topk_both.sub_offset(k, k),
            topk_ids1: topk_all.sub_offset(0, k + 1),
            topk_both,
            topk_all,
            gu: z(gpu, 2 * m.intermediate)?,
            inter: z(gpu, m.intermediate)?,
            expert_out: z(gpu, cfg.hidden)?,
            // [gate | up] for `shared_expert_rows`.
            sg: z(gpu, 2 * m.shared_intermediate)?,
            sinter: z(gpu, m.shared_intermediate)?,
            sout: z(gpu, cfg.hidden)?,
            sgate: z(gpu, 1)?,
            x_rot: z(gpu, cfg.hidden)?,
            // k + 1: the table path runs the shared expert as slot 0.
            slot_gu: z(gpu, (k + 1) * 2 * m.intermediate)?,
            slot_inter: z(gpu, m.experts_per_tok * m.intermediate)?,
            slot_rot: z(gpu, (k + 1) * m.intermediate)?,
            slot_out: z(gpu, (k + 1) * cfg.hidden)?,
            tables: (0..cfg.layers).map(|_| ExpertTables::default()).collect(),
            trace_buf: z(gpu, cfg.layers * 2 * m.experts_per_tok)?,
            trace_pending: Vec::new(),
            build_armed: true,
        })
    }
}

impl MoeScratch {
    /// The routed expert indices from the last call, for tests that need to check
    /// the SET and not only the output.
    pub fn topk_idx_view(&self) -> GpuTensor {
        self.topk_idx.sub_offset(0, self.topk_idx.numel())
    }
}

/// Diagnostic routing record, appended in call order (per token, layer-major).
pub struct RoutingTrace {
    /// The `experts_per_tok` experts the GPU routed to.
    pub ids: Vec<u16>,
    /// Raw router logits, `num_experts` per call — enough to rebuild any
    /// alternative selection offline.
    pub logits: Vec<f32>,
}

/// While `Some`, every `moe_forward` appends to it. Drained by the
/// `routing_trace_qwen4exp` probe; `None` costs one uncontended lock per layer
/// next to a GPU download.
pub static ROUTING_TRACE: std::sync::Mutex<Option<RoutingTrace>> = std::sync::Mutex::new(None);

/// Feed one routed expert's input rows to an armed calibration collector, by NAME.
///
/// The `weight_gemv` tap keys on the weight's device pointer, which cannot name
/// a PAGED expert: its pointer is a slot in the pager's rotating buffer, so the
/// expert that lives there changes from call to call. Before this, every routed
/// expert — 97% of this model — reached calibration with no data, and `oq4.25++`
/// shipped them RTN. Naming them here at the call site, where the expert id is
/// known, is what the pointer map could not do.
///
/// `leaf` is `gate_up_proj` (input `[n, hidden]`) or `down_proj` (input
/// `[n, moe_intermediate]`); the name is the quantizer's per-expert split name,
/// which is the key `imatrix_weights_for` looks up first. A no-op unless a
/// collector is armed, so serving pays one `Option` check per expert.
/// `HIPFIRE_CALIB_SET=moe_experts:<lo>-<hi>`: capture ONLY the routed experts of
/// layers `lo..hi`, each with its own full Hessian. A per-expert `[K, K]`
/// accumulator is 17 MB at K = 2048, so a whole model does not fit at once
/// (Qwen4: 10,240 experts, 172 GB); a calibration run takes a layer range.
pub fn expert_hessian_layers() -> Option<(usize, usize)> {
    static R: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        let v = std::env::var("HIPFIRE_CALIB_SET").ok()?;
        let (lo, hi) = v.strip_prefix("moe_experts:")?.split_once('-')?;
        Some((lo.parse().ok()?, hi.parse().ok()?))
    })
}

pub(crate) fn capture_routed_input(
    gpu: &mut Gpu,
    layer: Option<usize>,
    expert: usize,
    leaf: &str,
    input: &GpuTensor,
    n: usize,
    k: usize,
) {
    let (Some(l), Some(cap)) = (layer, gpu.active_capture.clone()) else {
        return;
    };
    if expert_hessian_layers().is_some_and(|(lo, hi)| l < lo || l >= hi) {
        return;
    }
    let name = format!("model.language_model.layers.{l}.mlp.experts.{expert}.{leaf}.weight");
    cap.capture(gpu, &name, input, n, k);
}

/// One token through the block. `x` and `out` are `[hidden]`. `layer` is the
/// trunk layer the routing trace records it under; `None` (the MTP head) is
/// not recorded.
pub fn moe_forward(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &MoeWeights,
    s: &mut MoeScratch,
    x: &GpuTensor,
    out: &GpuTensor,
    layer: Option<usize>,
) -> HipResult<()> {
    let m = &cfg.moe;

    // `router_sg`: the shared gate logit lands at logits[num_experts].
    let sg_fused = w.router_sg.is_some();
    weight_gemv(gpu, w.router_sg.as_ref().unwrap_or(&w.router), x, &s.logits)?;
    gpu.moe_softmax_topk_renorm(
        &s.logits,
        &s.topk_idx,
        &s.topk_w,
        m.num_experts,
        m.norm_topk_prob,
        m.experts_per_tok,
    )?;
    // The shared expert first, so the routed combine can add it (one launch
    // for the gate, the add and the combine). A current table that carries it
    // runs it as slot 0 of the routed launches instead; only its gate is here.
    let evictions = w.gate_up.evictions()?;
    let fold = layer
        .and_then(|l| s.tables.get(l))
        .is_some_and(|t| t.gu.is_some() && t.shared && t.evictions == evictions);
    let bufs = [&s.x_rot, &s.sg, &s.sinter];
    let gate = (!sg_fused).then_some(&s.sgate);
    if !fold {
        shared_expert_rows(gpu, cfg, w, x, 1, bufs, &s.sout, gate)?;
    } else if let Some(g) = gate {
        weight_gemv(gpu, &w.shared_expert_gate, x, g)?;
    }
    let sg = match sg_fused {
        true => s.logits.sub_offset(m.num_experts, 1),
        false => s.sgate.sub_offset(0, 1),
    };
    let sh = s.sout.sub_offset(0, cfg.hidden);
    let shared = (&sh, &sg);
    if moe_forward_table(gpu, cfg, w, s, x, out, layer, shared, fold)? {
        // One "admission" per layer, matching qwen35's cadence, so the shared
        // dump threshold means the same thing on both paths.
        hipfire_runtime::weight_pager::page_timing::admission(m.experts_per_tok);
        return Ok(());
    }
    let idx: Vec<i32> = gpu
        .download_f32(&s.topk_idx)?
        .iter()
        .map(|v| v.to_bits() as i32)
        .collect();
    use hipfire_runtime::dispatch::moe_telemetry as telemetry;
    if let Some(layer) = layer.filter(|_| telemetry::moe_router_histogram_active()) {
        let picks: Vec<usize> = idx
            .iter()
            .map(|&e| telemetry::router_index_i32_to_usize(e))
            .collect();
        telemetry::record_moe_router_selection(layer, 0, &picks, &gpu.download_f32(&s.topk_w)?);
    }
    if let Some(t) = ROUTING_TRACE.lock().unwrap().as_mut() {
        t.ids.extend(idx.iter().map(|&e| e as u16));
        t.logits
            .extend(gpu.download_f32(&s.logits.sub_offset(0, m.num_experts))?);
    }
    if fold {
        // The table fell through after all: the shared expert still owes.
        let bufs = [&s.x_rot, &s.sg, &s.sinter];
        shared_expert_rows(gpu, cfg, w, x, 1, bufs, &s.sout, None)?;
    }
    if !moe_forward_slots(gpu, cfg, w, s, x, out, &idx, shared)? {
        moe_forward_per_expert(gpu, cfg, w, s, x, out, &idx, layer)?;
        shared_expert_finish(gpu, cfg.hidden, out, &sh, &sg)?;
    }
    hipfire_runtime::weight_pager::page_timing::admission(idx.len());
    Ok(())
}

/// The shared expert for `n` rows (1 = decode, else verify rows): `sh [n,
/// hidden] = shared_down(silu(gate x) * up x)` and `g [n]` its raw gate logit
/// (`None`: the caller has it already, from `router_sg`).
/// The caller adds `sh * sigmoid(g)` ([`Gpu::moe_combine_slots`]'s `shared`, or
/// [`shared_expert_finish`]). With [`MoeWeights::shared_gu`] gate and up are one
/// rotation and one GEMV (per row `[gate | up]` in `gu`); else two GEMVs (`gu`
/// = `[all gate | all up]`). `xr` >= `n * hidden`, `gu` >= `2 * n * smi`,
/// `inter` >= `n * smi`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shared_expert_rows(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &MoeWeights,
    x: &GpuTensor,
    n: usize,
    [xr, gu, inter]: [&GpuTensor; 3],
    sh: &GpuTensor,
    g: Option<&GpuTensor>,
) -> HipResult<()> {
    let (hidden, smi) = (cfg.hidden, cfg.moe.shared_intermediate);
    let x = x.sub_offset(0, n * hidden);
    let inter = inter.sub_offset(0, n * smi);
    match w
        .shared_gu
        .as_ref()
        .filter(|_| gpu.active_capture.is_none() && w.shared_gate.gpu_dtype == DType::Oq4G256)
    {
        Some(cat) => {
            let m = 2 * smi;
            let ws = cat.sub_offset(m * hidden / 2, m * (hidden / 256) * 4);
            let (xr, gu) = (xr.sub_offset(0, n * hidden), gu.sub_offset(0, n * m));
            gpu.ensure_mq_signs()?;
            gpu.rotate_x_mq(&x, &xr, n * hidden)?;
            if n == 1 {
                gpu.gemv_oq4_grouped(cat, &ws, &xr, &gu, m, hidden, 256)?;
            } else {
                gpu.gemv_rows("gemv_oq4_rows", cat, Some(&ws), &xr, &gu, m, hidden, n)?;
            }
            gpu.zaya_silu_mul_gate_up_f32(&inter, &gu, smi, n * smi)?;
        }
        None => {
            let (sg, su) = (gu.sub_offset(0, n * smi), gu.sub_offset(n * smi, n * smi));
            if n == 1 {
                weight_gemv_shared_x(gpu, &x, &[(&w.shared_gate, &sg), (&w.shared_up, &su)])?;
            } else {
                weight_gemm(gpu, &w.shared_gate, &x, &sg, n)?;
                weight_gemm(gpu, &w.shared_up, &x, &su, n)?;
            }
            gpu.silu_mul_f32(&sg, &su, &inter)?;
        }
    }
    if n == 1 {
        weight_gemv(gpu, &w.shared_down, &inter, sh)?;
    } else {
        weight_gemm(gpu, &w.shared_down, &inter, sh, n)?;
    }
    w.lora.apply(gpu, &inter, sh, n)?;
    let Some(g) = g else { return Ok(()) };
    match n {
        1 => weight_gemv(gpu, &w.shared_expert_gate, &x, g),
        _ => weight_gemm(gpu, &w.shared_expert_gate, &x, g, n),
    }
}

/// `out += sh * sigmoid(g)` over `n` rows, for the routed paths that do not end
/// in [`Gpu::moe_combine_slots`].
fn shared_expert_finish(
    gpu: &mut Gpu,
    hidden: usize,
    out: &GpuTensor,
    sh: &GpuTensor,
    g: &GpuTensor,
) -> HipResult<()> {
    gpu.moe_shared_gate(sh, g, sh, hidden as i32)?;
    gpu.add_inplace_f32(out, sh)
}

/// Decode's routed MoE with NO host round trip: the slot GEMVs read the
/// router's top-k ids on the GPU and index a per-layer device table of expert
/// pointers. Valid only while every expert of the layer is resident and the
/// pager has evicted nothing since the table was built (with the whole expert
/// table held, never). A layer builds once at most `MISSING_MAX` of its experts
/// are cold (paging those in, ~0.5 ms each); at most one layer per decode token. Returns false, having launched
/// nothing, when it does not apply; the caller then downloads the ids as before.
fn moe_forward_table(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &MoeWeights,
    s: &mut MoeScratch,
    x: &GpuTensor,
    out: &GpuTensor,
    layer: Option<usize>,
    shared: (&GpuTensor, &GpuTensor),
    fold: bool,
) -> HipResult<bool> {
    use hipfire_runtime::dispatch::moe_telemetry as telemetry;
    if !ensure_moe_table(gpu, cfg, w, s, layer)? {
        return Ok(false);
    }
    let Some(l) = layer else { return Ok(false) };
    let m = &cfg.moe;
    let (hidden, mi, k) = (cfg.hidden, m.intermediate, m.experts_per_tok);
    let t = &s.tables[l];
    let (gu_t, dn_t, df, gf) = (
        t.gu.as_ref().unwrap(),
        t.dn.as_ref().unwrap(),
        t.dn_fmt,
        t.gu_fmt,
    );
    gpu.ensure_mq_signs()?;
    gpu.ensure_mq_signs_128()?;
    // fold: slot 0 is the shared expert, slots 1..=k the routed ones.
    let (n, ids) = if fold {
        (k + 1, &s.topk_ids1)
    } else {
        (k, &s.topk_idx)
    };
    let gu_out = s.slot_gu.sub_offset(0, n * 2 * mi);
    gate_up_slots(
        gpu,
        gf,
        hipfire_rdna::SlotWeights::Table {
            table: gu_t,
            ids,
            n_slots: n,
            x_group: 1,
        },
        x,
        &s.x_rot,
        1,
        0,
        &gu_out,
        mi,
        hidden,
    )?;
    let rot = s.slot_rot.sub_offset(0, n * mi);
    let eo = s.slot_out.sub_offset(0, n * hidden);
    let dn = hipfire_rdna::SlotWeights::Table {
        table: dn_t,
        ids,
        n_slots: n,
        x_group: 1,
    };
    let id8 = (fold && t.shared8).then_some(m.num_experts);
    down_slots(gpu, df, dn, &gu_out, &rot, &eo, mi, hidden, n, 1, id8)?;
    if fold {
        let (sh, eo) = (eo.sub_offset(0, hidden), eo.sub_offset(hidden, k * hidden));
        gpu.moe_combine_slots(out, &eo, &s.topk_w, hidden, k, Some((&sh, shared.1)))?;
    } else {
        gpu.moe_combine_slots(out, &eo, &s.topk_w, hidden, k, Some(shared))?;
    }
    if telemetry::moe_router_histogram_active() {
        // Recorded by `moe_flush_trace` at the end of the token.
        let off = l * 2 * k * 4;
        gpu.memcpy_dtod_at_auto(&s.trace_buf.buf, off, &s.topk_both.buf, 0, 2 * k * 4)?;
        s.trace_pending.push(l);
    }
    Ok(true)
}

/// The layer's device table of expert pointers is built and current (every
/// expert resident, nothing evicted since). Builds it when the layer is warm
/// enough and this token's build is armed; false when it does not apply.
pub(crate) fn ensure_moe_table(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &MoeWeights,
    s: &mut MoeScratch,
    layer: Option<usize>,
) -> HipResult<bool> {
    let Some(l) = layer else { return Ok(false) };
    let m = &cfg.moe;
    let (hidden, mi, ne, k) = (cfg.hidden, m.intermediate, m.num_experts, m.experts_per_tok);
    if !moe_slots_enabled()
        || std::env::var("HIPFIRE_QWEN4EXP_MOE_TABLE").as_deref() == Ok("0")
        || gpu.active_capture.is_some()
        || ROUTING_TRACE.lock().unwrap().is_some()
        || k > 16
        || l >= s.tables.len()
        || !w.elora.is_empty()
    {
        return Ok(false);
    }
    let evictions = w.gate_up.evictions()?;
    let t = &mut s.tables[l];
    if t.gu.is_some() && t.evictions != evictions {
        for b in [t.gu.take(), t.dn.take()].into_iter().flatten() {
            gpu.free_tensor(b)?;
        }
    }
    if t.gu.is_none() {
        if t.retry_in > 0 {
            t.retry_in -= 1;
            return Ok(false);
        }
        if !s.build_armed {
            return Ok(false);
        }
        let all: Vec<usize> = (0..ne).collect();
        // Only a layer that traffic has mostly warmed: paging hundreds of
        // never-routed experts in would stall decode for experts nobody uses.
        // Checked before spending this token's build, and re-checked soon.
        const MISSING_MAX: usize = 128;
        if w.gate_up.missing(&all)?.len() > MISSING_MAX {
            t.retry_in = 16;
            return Ok(false);
        }
        s.build_armed = false;
        let t = &mut s.tables[l];
        t.retry_in = 64;
        let mut gu_ptrs = Vec::with_capacity(ne);
        let mut dn_ptrs = Vec::with_capacity(ne);
        let mut dfmt = None;
        let mut gfmt = None;
        for e in 0..ne {
            let (gu, dn) = ExpertStack::expert_pair(&w.gate_up, &w.down, gpu, e)?;
            let df = slot_fmt(&dn, hidden, mi);
            let gf = gu_fmt(&gu, mi, hidden);
            let ok = gf.is_some()
                && (gfmt.is_none() || gfmt == gf)
                && df.is_some()
                && (dfmt.is_none() || dfmt == df);
            if !ok {
                t.retry_in = u32::MAX;
                return Ok(false);
            }
            dfmt = df;
            gfmt = gf;
            gu_ptrs.push(gu.buf.buf.as_ptr() as u64);
            dn_ptrs.push(dn.buf.buf.as_ptr() as u64);
        }
        // The shared expert as table entry `ne` when it is a routed expert's
        // twin (the routed formats both ways, the fused gate_up, smi == mi).
        // An Oq8G256 shared `down` beside Oq4G256 routed ones still folds: the
        // x-stationary slot kernels (mi of 512 or 2048) take one 8-bit entry.
        let shared8 = dfmt == Some(GuFmt::Oq4)
            && matches!(mi, 512 | 2048)
            && slot_fmt(&w.shared_down, hidden, mi) == Some(GuFmt::Oq8(256))
            && std::env::var("HIPFIRE_OQ4_SLOTS_R").is_err();
        let shared = match (&w.shared_gu, gfmt, dfmt) {
            (Some(cat), Some(gf), Some(df))
                if m.shared_intermediate == mi
                    && slot_fmt(&w.shared_gate, mi, hidden) == Some(gf)
                    && (slot_fmt(&w.shared_down, hidden, mi) == Some(df) || shared8)
                    && matches!(gf, GuFmt::Oq4 | GuFmt::Compact128(_))
                    && w.lora.is_empty()
                    && std::env::var("HIPFIRE_QWEN4EXP_SHARED_SLOT").as_deref() != Ok("0") =>
            {
                gu_ptrs.push(cat.buf.as_ptr() as u64);
                dn_ptrs.push(w.shared_down.buf.buf.as_ptr() as u64);
                true
            }
            _ => false,
        };
        // Paging the cold ones in must not have evicted any of the others.
        if !w.gate_up.missing(&all)?.is_empty() || w.gate_up.evictions()? != evictions {
            return Ok(false);
        }
        let up = |gpu: &mut Gpu, v: &[u64]| -> HipResult<GpuTensor> {
            let bytes: Vec<u8> = v.iter().flat_map(|p| p.to_le_bytes()).collect();
            gpu.upload_raw(&bytes, &[bytes.len()])
        };
        t.gu = Some(up(gpu, &gu_ptrs)?);
        t.dn = Some(up(gpu, &dn_ptrs)?);
        t.dn_fmt = dfmt.unwrap();
        t.gu_fmt = gfmt.unwrap();
        t.shared = shared;
        t.shared8 = shared && shared8;
        t.evictions = evictions;
    }
    Ok(true)
}

/// Build every layer's expert table now (the expert warm-up just made them all
/// resident). Traffic alone arms one layer's build per forward pass, so the
/// first ~48 passes after a load would otherwise route each MoE row through a
/// host round trip. Returns how many layers have a table.
pub fn build_all_moe_tables(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    layers: &[crate::trunk_gpu::LayerWeights],
    s: &mut MoeScratch,
) -> HipResult<usize> {
    let mut built = 0;
    for (l, lw) in layers.iter().enumerate() {
        s.build_armed = true;
        if l < s.tables.len() {
            s.tables[l].retry_in = 0;
        }
        built += ensure_moe_table(gpu, cfg, &lw.moe, s, Some(l))? as usize;
    }
    s.build_armed = true;
    Ok(built)
}

impl GuFmt {
    /// This storage as the prefill's tile kernels name it.
    pub(crate) fn tile_weights(self) -> Option<hipfire_rdna::MoeTileWeights> {
        match self {
            GuFmt::Oq4 => Some(hipfire_rdna::MoeTileWeights::Oq4G256),
            GuFmt::Compact128(block_stride) => {
                Some(hipfire_rdna::MoeTileWeights::OqCompactG128 { block_stride })
            }
            GuFmt::Oq8(_) => None,
        }
    }
    /// Columns of this storage's FWHT.
    pub(crate) fn fwht(self) -> usize {
        match self {
            GuFmt::Oq4 => 256,
            GuFmt::Compact128(_) => 128,
            GuFmt::Oq8(g) => g,
        }
    }
}

/// Give the first layer without one its tile-major gate_up copy (the prefill's
/// faster layout; decode keeps the row-major experts), and once every layer
/// has those, its tile-major down copy. `Ok(false)`: nothing left to build,
/// the setting is off, or the copies of every layer would not leave
/// `PREFILL_COPIES_HEADROOM` free.
pub fn build_moe_tm(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    layers: &mut [crate::trunk_gpu::LayerWeights],
) -> HipResult<bool> {
    if !gpu.prefill_weight_copies || !gpu.arch_caps.has_wmma_w32() {
        return Ok(false);
    }
    let left = layers.iter().filter(|l| l.moe.gate_up_tm.is_none()).count();
    if left == 0 {
        return build_moe_tm_dn(gpu, cfg, layers);
    }
    let Some(w) = layers
        .iter_mut()
        .map(|l| &mut l.moe)
        .find(|w| w.gate_up_tm.is_none())
    else {
        return Ok(false);
    };
    let m = &cfg.moe;
    let (gm, hidden, n) = (2 * m.intermediate, cfg.hidden, m.num_experts);
    let all: Vec<usize> = (0..n).collect();
    if !w.gate_up.all_resident(&all)? {
        return Ok(false);
    }
    let mut experts = Vec::with_capacity(n);
    let mut fmts = Vec::with_capacity(n);
    for e in 0..n {
        let (gu, dn) = ExpertStack::expert_pair(&w.gate_up, &w.down, gpu, e)?;
        fmts.push((
            gu_fmt(&gu, m.intermediate, hidden),
            slot_fmt(&dn, hidden, m.intermediate),
        ));
        experts.push(gu.buf);
    }
    let (Some(gf), Some(df)) = fmts[0] else {
        return Ok(false);
    };
    let Some(tw) = gf.tile_weights() else {
        return Ok(false);
    };
    let Some(bytes) = hipfire_rdna::moe_tm_bytes(tw, gm, hidden, df.fwht()) else {
        return Ok(false);
    };
    let free = hipfire_rdna::pool::admissible_free(&gpu.hip, gpu.integrated).unwrap_or(0);
    if fmts.iter().any(|f| *f != fmts[0])
        || free < left * n * bytes + hipfire_rdna::pool::PREFILL_COPIES_HEADROOM
    {
        return Ok(false);
    }
    let slab = gpu.alloc_tensor(&[n * bytes / 4], DType::F32)?;
    for (e, src) in experts.iter().enumerate() {
        gpu.moe_tm_pack(
            tw,
            src,
            &slab.sub_offset(e * bytes / 4, bytes / 4),
            gm,
            hidden,
        )?;
    }
    gpu.device_synchronize()?;
    w.gate_up_tm = Some(slab);
    Ok(true)
}

/// [`build_moe_tm`]'s down half: the first layer without a tile-major down
/// copy gets one, if every layer's would leave `PREFILL_COPIES_HEADROOM` free.
fn build_moe_tm_dn(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    layers: &mut [crate::trunk_gpu::LayerWeights],
) -> HipResult<bool> {
    // Debug: `HIPFIRE_QWEN4EXP_TM_DN=0` keeps the row-major down kernel (A/B).
    if std::env::var("HIPFIRE_QWEN4EXP_TM_DN").as_deref() == Ok("0") {
        return Ok(false);
    }
    let left = layers.iter().filter(|l| l.moe.down_tm.is_none()).count();
    let Some(w) = layers
        .iter_mut()
        .map(|l| &mut l.moe)
        .find(|w| w.down_tm.is_none())
    else {
        return Ok(false);
    };
    let m = &cfg.moe;
    let (hidden, mi, n) = (cfg.hidden, m.intermediate, m.num_experts);
    let all: Vec<usize> = (0..n).collect();
    if !w.down.all_resident(&all)? {
        return Ok(false);
    }
    let mut experts = Vec::with_capacity(n);
    for e in 0..n {
        let (_, dn) = ExpertStack::expert_pair(&w.gate_up, &w.down, gpu, e)?;
        match slot_fmt(&dn, hidden, mi).and_then(|f| f.tile_weights()) {
            Some(hipfire_rdna::MoeTileWeights::Oq4G256) => experts.push(dn.buf),
            _ => return Ok(false),
        }
    }
    let Some(bytes) =
        hipfire_rdna::moe_tm_dn_bytes(hipfire_rdna::MoeTileWeights::Oq4G256, hidden, mi)
    else {
        return Ok(false);
    };
    let free = hipfire_rdna::pool::admissible_free(&gpu.hip, gpu.integrated).unwrap_or(0);
    if free < left * n * bytes + hipfire_rdna::pool::PREFILL_COPIES_HEADROOM {
        return Ok(false);
    }
    let slab = gpu.alloc_tensor(&[n * bytes / 4], DType::F32)?;
    for (e, src) in experts.iter().enumerate() {
        gpu.moe_tm_pack_dn(src, &slab.sub_offset(e * bytes / 4, bytes / 4), hidden, mi)?;
    }
    gpu.device_synchronize()?;
    w.down_tm = Some(slab);
    Ok(true)
}

/// Record the routing the table path staged on the device this token (one
/// download for every layer). A no-op when nothing is pending.
pub fn moe_flush_trace(gpu: &mut Gpu, cfg: &Qwen4ExpConfig, s: &mut MoeScratch) -> HipResult<()> {
    use hipfire_runtime::dispatch::moe_telemetry as telemetry;
    s.build_armed = true;
    if s.trace_pending.is_empty() {
        return Ok(());
    }
    let k = cfg.moe.experts_per_tok;
    let buf = gpu.download_f32(&s.trace_buf)?;
    for l in std::mem::take(&mut s.trace_pending) {
        let row = &buf[l * 2 * k..(l + 1) * 2 * k];
        let picks: Vec<usize> = row[..k]
            .iter()
            .map(|v| telemetry::router_index_i32_to_usize(v.to_bits() as i32))
            .collect();
        telemetry::record_moe_router_selection(l, 0, &picks, &row[k..]);
    }
    Ok(())
}

/// `HIPFIRE_QWEN4EXP_MOE_SLOTS=0` forces the one-expert-at-a-time decode loop.
fn moe_slots_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_MOE_SLOTS").ok().as_deref() != Some("0"))
}

/// Every routed expert of this token in five launches: one gate_up rotation
/// (the input is shared), gate_up for all slots, SwiGLU, one rotation of all
/// slots' hidden rows, down for all slots, and the weighted combine. Each
/// expert's arithmetic is the single-expert kernels' (bit-identical output).
/// Returns false, having launched nothing, when the experts are not the shapes
/// it covers (Oq4G256 or compact G128 gate_up and down, no AWQ sidecar) or a
/// calibration capture needs per-expert taps.
fn moe_forward_slots(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &MoeWeights,
    s: &mut MoeScratch,
    x: &GpuTensor,
    out: &GpuTensor,
    idx: &[i32],
    shared: (&GpuTensor, &GpuTensor),
) -> HipResult<bool> {
    let m = &cfg.moe;
    let (hidden, mi, n) = (cfg.hidden, m.intermediate, idx.len());
    if !moe_slots_enabled() || gpu.active_capture.is_some() || n == 0 || n > 16 {
        return Ok(false);
    }
    let mut pairs = Vec::with_capacity(n);
    for &e in idx {
        pairs.push(ExpertStack::expert_pair(
            &w.gate_up,
            &w.down,
            gpu,
            e.max(0) as usize,
        )?);
    }
    let df = slot_fmt(&pairs[0].1, hidden, mi);
    let gf = gu_fmt(&pairs[0].0, mi, hidden);
    let fits = df.is_some()
        && gf.is_some()
        && pairs
            .iter()
            .all(|(gu, dn)| gu_fmt(gu, mi, hidden) == gf && slot_fmt(dn, hidden, mi) == df);
    if !fits {
        return Ok(false);
    }
    gpu.ensure_mq_signs()?;
    gpu.ensure_mq_signs_128()?;
    let gus: Vec<&GpuTensor> = pairs.iter().map(|(gu, _)| &gu.buf).collect();
    let dns: Vec<&GpuTensor> = pairs.iter().map(|(_, dn)| &dn.buf).collect();
    let gu_out = s.slot_gu.sub_offset(0, n * 2 * mi);
    gate_up_slots(
        gpu,
        gf.unwrap(),
        hipfire_rdna::SlotWeights::List(&gus),
        x,
        &s.x_rot,
        1,
        0,
        &gu_out,
        mi,
        hidden,
    )?;
    let lora = !w.elora.is_empty();
    if lora {
        for (i, &e) in idx.iter().enumerate() {
            let g = gu_out.sub_offset(i * 2 * mi, 2 * mi);
            w.elora.apply_gate_up(gpu, e.max(0) as usize, x, &g, 1)?;
        }
    }
    // The FWHT signs index within each group and mi is a multiple of it, so
    // one rotation over all slots equals one per slot.
    let rot = s.slot_rot.sub_offset(0, n * mi);
    let eo = s.slot_out.sub_offset(0, n * hidden);
    let dn = hipfire_rdna::SlotWeights::List(&dns);
    down_slots(
        gpu,
        df.unwrap(),
        dn,
        &gu_out,
        &rot,
        &eo,
        mi,
        hidden,
        n,
        1,
        None,
    )?;
    if lora {
        // The slot kernels fuse SwiGLU into `down`; the deltas need it apart.
        let inter = s.slot_inter.sub_offset(0, n * mi);
        gpu.zaya_silu_mul_gate_up_f32(&inter, &gu_out, mi, n * mi)?;
        for (i, &e) in idx.iter().enumerate() {
            let (xi, yi) = (
                inter.sub_offset(i * mi, mi),
                eo.sub_offset(i * hidden, hidden),
            );
            w.elora.apply_down(gpu, e.max(0) as usize, &xi, &yi, 1)?;
        }
    }
    gpu.moe_combine_slots(out, &eo, &s.topk_w, hidden, n, Some(shared))?;
    Ok(true)
}

/// The one-expert-at-a-time decode loop (any dtype, AWQ, calibration taps).
#[allow(clippy::too_many_arguments)]
fn moe_forward_per_expert(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &MoeWeights,
    s: &mut MoeScratch,
    x: &GpuTensor,
    out: &GpuTensor,
    idx: &[i32],
    layer: Option<usize>,
) -> HipResult<()> {
    let m = &cfg.moe;
    let (hidden, mi) = (cfg.hidden, m.intermediate);
    for (slot, &e) in idx.iter().enumerate() {
        let e = e.max(0) as usize;
        // `weight_gemv` dispatches on the stack's dtype, so a quantised expert
        // runs its own kernel rather than being dequantised into scratch.
        let (gu, dn) = ExpertStack::expert_pair(&w.gate_up, &w.down, gpu, e)?;
        capture_routed_input(gpu, layer, e, "gate_up_proj", x, 1, hidden);
        hipfire_runtime::weight_pager::page_timing::timed(
            hipfire_runtime::weight_pager::page_timing::Phase::ExpertGemv,
            || weight_gemv(gpu, &gu, x, &s.gu),
        )?;
        w.elora.apply_gate_up(gpu, e, x, &s.gu, 1)?;
        // Contiguous halves of the projection output, gate FIRST.
        let gate = s.gu.sub_offset(0, mi);
        let up = s.gu.sub_offset(mi, mi);
        gpu.silu_mul_f32(&gate, &up, &s.inter)?;
        capture_routed_input(gpu, layer, e, "down_proj", &s.inter, 1, mi);
        hipfire_runtime::weight_pager::page_timing::timed(
            hipfire_runtime::weight_pager::page_timing::Phase::ExpertGemv,
            || weight_gemv(gpu, &dn, &s.inter, &s.expert_out),
        )?;
        w.elora.apply_down(gpu, e, &s.inter, &s.expert_out, 1)?;
        // The routing weight scales the expert's OUTPUT, after `down`.
        // Slot 0 overwrites; the rest accumulate. Saves a zero-fill pass.
        gpu.moe_accum_scaled(
            out,
            &s.expert_out,
            &s.topk_w,
            slot as i32,
            hidden as i32,
            slot > 0,
        )?;
    }
    Ok(())
}

// ── GPU teardown ────────────────────────────────────────────────────────────
//
// Every `free` below DESTRUCTURES its struct exhaustively rather than naming
// fields to free. That is deliberate: a field added later fails to compile until
// someone decides what happens to it, where a `self.a; self.b;` list would just
// silently leak the new tensor. `unload` on a 360 GB model has no test that would
// catch that.

impl MoeWeights {
    /// Build [`Self::shared_gu`] (device copies, ~1.7 MB a layer) when gate and
    /// up are both Opus-4 G256 without AWQ, same shape.
    /// `HIPFIRE_QWEN4EXP_SHARED_GU=0` is the debug A/B.
    pub fn fuse_shared(mut self, gpu: &mut Gpu) -> HipResult<Self> {
        let (r, sg) = (&self.router, &self.shared_expert_gate);
        if std::env::var("HIPFIRE_QWEN4EXP_ROUTER_SG").as_deref() != Ok("0")
            && r.gpu_dtype == DType::BF16
            && sg.gpu_dtype == DType::BF16
            && (sg.m, sg.k) == (1, r.k)
            && r.awq_scale.is_none()
            && r.paro.is_none()
        {
            let (rb, gb) = (r.m * r.k * 2, r.k * 2);
            let cat = gpu.alloc_tensor(&[(r.m + 1) * r.k], DType::BF16)?;
            gpu.memcpy_dtod_at_auto(&cat.buf, 0, &r.buf.buf, 0, rb)?;
            gpu.memcpy_dtod_at_auto(&cat.buf, rb, &sg.buf.buf, 0, gb)?;
            let wide: Vec<f32> = gpu
                .download_raw(&cat, rb + gb)?
                .chunks_exact(2)
                .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                .collect();
            let wide = gpu.upload_f32(&wide, &[wide.len()])?;
            let half = gpu.alloc_tensor(&[(r.m + 1) * r.k], DType::F16)?;
            let c = gpu.cast_f32_to_f16(&wide, &half);
            gpu.free_tensor(wide)?;
            c?;
            self.router_sg16 = Some(half);
            self.router_sg = Some(WeightTensor {
                buf: cat,
                gpu_dtype: DType::BF16,
                m: r.m + 1,
                k: r.k,
                row_stride: 0,
                paro: None,
                awq_scale: None,
            });
        }
        let (g, u) = (&self.shared_gate, &self.shared_up);
        let on = std::env::var("HIPFIRE_QWEN4EXP_SHARED_GU").as_deref() != Ok("0")
            && (g.m, g.k) == (u.m, u.k)
            && g.awq_scale.is_none()
            && u.awq_scale.is_none();
        let (m, k) = (g.m, g.k);
        // [gate nibbles | up nibbles | gate side | up side]: the layout of a
        // routed fused gate_up, Oq4G256 (side = f32 scales) or compact G128
        // (side = the per-block records; read only by the expert table).
        let (nib, sc) = match (g.gpu_dtype, u.gpu_dtype, g128_stride(g), g128_stride(u)) {
            (DType::Oq4G256, DType::Oq4G256, ..) if on && k % 256 == 0 => {
                (m * k / 2, m * (k / 256) * 4)
            }
            (DType::OqCompactG128, DType::OqCompactG128, Some(sg), Some(su))
                if on && sg == su && k % 128 == 0 =>
            {
                (m * (k / 128) * 64, m * (k / 128) * (sg - 64))
            }
            _ => return Ok(self),
        };
        // Raw (1-byte elements): `sub_offset` on it then counts bytes.
        let cat = gpu.alloc_tensor(&[2 * (nib + sc)], DType::Raw)?;
        gpu.memcpy_dtod_at_auto(&cat.buf, 0, &g.buf.buf, 0, nib)?;
        gpu.memcpy_dtod_at_auto(&cat.buf, nib, &u.buf.buf, 0, nib)?;
        gpu.memcpy_dtod_at_auto(&cat.buf, 2 * nib, &g.buf.buf, nib, sc)?;
        gpu.memcpy_dtod_at_auto(&cat.buf, 2 * nib + sc, &u.buf.buf, nib, sc)?;
        self.shared_gu = Some(cat);
        Ok(self)
    }

    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            router,
            gate_up,
            down,
            shared_gate,
            shared_up,
            shared_down,
            shared_expert_gate,
            shared_gu,
            router_sg,
            router_sg16,
            gate_up_tm,
            down_tm,
            lora,
            elora,
        } = self;
        lora.free(gpu);
        elora.free(gpu);
        gate_up.free(gpu);
        down.free(gpu);
        for t in [shared_gu, router_sg16, gate_up_tm, down_tm]
            .into_iter()
            .flatten()
        {
            let _ = gpu.free_tensor(t);
        }
        if let Some(t) = router_sg {
            let _ = gpu.free_tensor(t.buf);
        }
        for t in [
            router,
            shared_gate,
            shared_up,
            shared_down,
            shared_expert_gate,
        ] {
            let _ = gpu.free_tensor(t.buf);
        }
    }
}

impl MoeScratch {
    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            logits,
            topk_all,
            topk_both: _,
            topk_ids1: _,
            topk_idx: _,
            topk_w: _,
            gu,
            inter,
            expert_out,
            sg,
            sinter,
            sout,
            sgate,
            x_rot,
            slot_gu,
            slot_inter,
            slot_rot,
            slot_out,
            tables,
            trace_buf,
            trace_pending: _,
            build_armed: _,
        } = self;
        let _ = gpu.free_tensor(trace_buf);
        for t in tables {
            for b in [t.gu, t.dn].into_iter().flatten() {
                let _ = gpu.free_tensor(b);
            }
        }
        for t in [
            logits, topk_all, gu, inter, expert_out, sg, sinter, sout, sgate, x_rot, slot_gu,
            slot_inter, slot_rot, slot_out,
        ] {
            let _ = gpu.free_tensor(t);
        }
    }
}

/// Routed experts for `n` rows from the layer's device table (call
/// [`ensure_moe_table`] first): every row's top-k as `n * k` slots, one launch
/// per projection, where [`moe_forward`] ran each row's MoE on its own.
/// `idx` / `wts` are the rows' top-k ids (i32) and weights, `[n * k]`; `x` the
/// `[n, hidden]` input rows. Scratch: `xr` >= `n * hidden`, `gu` >= `n * k * 2mi`,
/// `rot` >= `n * k * mi`, `eo` >= `n * k * hidden`. Overwrites `out`
/// rows with the routed sum, plus the gated shared expert when `shared` is
/// `(sh [n, hidden], g [n])` (see [`shared_expert_rows`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_routed_rows_table(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    s: &MoeScratch,
    layer: usize,
    x: &GpuTensor,
    out: &GpuTensor,
    n: usize,
    idx: &GpuTensor,
    wts: &GpuTensor,
    [xr, gu, rot, eo]: [&GpuTensor; 4],
    shared: Option<(&GpuTensor, &GpuTensor)>,
    fold: bool,
    join_aux: bool,
) -> HipResult<()> {
    let m = &cfg.moe;
    let (hidden, mi, k) = (cfg.hidden, m.intermediate, m.experts_per_tok);
    // fold: `idx` rows are [shared | k ids] (see `table_has_shared`), each row
    // runs k + 1 slots and the combine reads the shared output from slot 0.
    let kk = k + fold as usize;
    let t = &s.tables[layer];
    let (gu_t, dn_t, df, gf) = (
        t.gu.as_ref().expect("ensure_moe_table first"),
        t.dn.as_ref().expect("ensure_moe_table first"),
        t.dn_fmt,
        t.gu_fmt,
    );
    let slots = n * kk;
    gpu.ensure_mq_signs()?;
    gpu.ensure_mq_signs_128()?;
    let xr = xr.sub_offset(0, n * hidden);
    let gu = gu.sub_offset(0, slots * 2 * mi);
    gate_up_slots(
        gpu,
        gf,
        hipfire_rdna::SlotWeights::Table {
            table: gu_t,
            ids: idx,
            n_slots: slots,
            x_group: kk,
        },
        &x.sub_offset(0, n * hidden),
        &xr,
        n,
        hidden,
        &gu,
        mi,
        hidden,
    )?;
    let rot = rot.sub_offset(0, slots * mi);
    let eo = eo.sub_offset(0, slots * hidden);
    let dn = hipfire_rdna::SlotWeights::Table {
        table: dn_t,
        ids: idx,
        n_slots: slots,
        x_group: 1,
    };
    let id8 = (fold && t.shared8).then_some(m.num_experts);
    down_slots(gpu, df, dn, &gu, &rot, &eo, mi, hidden, slots, n, id8)?;
    // The shared expert ran on the side stream; the combine is its consumer.
    if join_aux {
        gpu.aux_join()?;
    }
    gpu.moe_combine_slots_rows(out, &eo, wts, hidden, k, n, shared, fold)
}

/// The layer's current expert table carries the shared expert (entry
/// `num_experts`; see `ensure_moe_table`).
pub(crate) fn table_has_shared(s: &MoeScratch, layer: usize) -> bool {
    s.tables
        .get(layer)
        .is_some_and(|t| t.gu.is_some() && t.shared)
}

impl MoeScratch {
    /// Forget layer `l`'s expert table so the next forward rebuilds it (an
    /// adapter attached to the layer changes whether the shared expert folds).
    pub(crate) fn drop_table(&mut self, gpu: &mut Gpu, l: usize) {
        if let Some(t) = self.tables.get_mut(l) {
            for b in [t.gu.take(), t.dn.take()].into_iter().flatten() {
                let _ = gpu.free_tensor(b);
            }
            t.retry_in = 0;
        }
    }
}
