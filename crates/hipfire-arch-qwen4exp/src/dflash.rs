//! DFlash block drafter for `qwen4_exp`: the engine is
//! `hipfire_runtime::dflash`; this is the target side — where the drafter reads
//! the trunk from, and one draft call that hands back a chain for the verify.
//!
//! The drafter conditions on the trunk's hidden state at a few layers for every
//! context position ([`HiddenTaps`]) and fills a block `[seed, MASK...]` in one
//! forward, against an MTP head's one forward per drafted token.

use crate::config::Qwen4ExpConfig;
use crate::trunk_gpu::{lm_head_rows, HiddenTaps, TrunkWeights};
use hipfire_rdna::{DType, Gpu, GpuTensor};
use hipfire_runtime::dflash::{draft_forward, DflashConfig, DflashScratch, DflashWeights};
use hipfire_runtime::hfq::HfqFile;

pub struct DraftState {
    cfg: DflashConfig,
    weights: DflashWeights,
    scratch: DflashScratch,
    /// `[block - 1, vocab]` — the drafted rows through the trunk's `lm_head`.
    logits: GpuTensor,
    pick: GpuTensor,
    /// `[selector rank]` — a drafted row projected for the candidate selector.
    proj: GpuTensor,
    /// The [`HiddenTaps::epoch`] the scratch's context cache was built under.
    epoch: u64,
    pub calls: u64,
    pub micros: u64,
}

// SAFETY: the only !Send member is `DflashScratch::npu_body`, an NPU handle
// this type never enables (`attach` builds the scratch with it `None` and
// nothing here calls `enable_npu_draft`). The rest is GPU handles, moved with
// the backend like every other field of it.
unsafe impl Send for DraftState {}

/// The trunk layer whose attention input is drafter target layer `id`'s
/// feature. `HIPFIRE_QWEN4EXP_DFLASH_TAP_SHIFT` (debug) moves it.
fn tap_layer(id: usize) -> usize {
    static SHIFT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    id + *SHIFT.get_or_init(|| {
        std::env::var("HIPFIRE_QWEN4EXP_DFLASH_TAP_SHIFT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    })
}

impl DraftState {
    /// Load the drafter at `path` and the taps the trunk scratch must carry.
    pub fn attach(
        gpu: &mut Gpu,
        path: &std::path::Path,
        target: &Qwen4ExpConfig,
        max_seq: usize,
    ) -> Result<(Self, HiddenTaps), String> {
        let hfq =
            HfqFile::open(path).map_err(|e| format!("dflash draft {}: {e}", path.display()))?;
        let cfg = DflashConfig::from_hfq(&hfq)
            .ok_or_else(|| format!("{} is not a DFlash drafter", path.display()))?;
        cfg.validate_target_geometry(
            target.layers,
            target.hidden,
            target.vocab,
            target.rope_theta,
        )?;
        let layers: Vec<usize> = cfg.target_layer_ids.iter().map(|&l| tap_layer(l)).collect();
        if layers.iter().any(|&l| l >= target.layers) {
            return Err(format!(
                "dflash draft: target layers {:?} tap past the trunk's {} layers",
                cfg.target_layer_ids, target.layers
            ));
        }
        eprintln!(
            "qwen4_exp dflash: v{} block {} causal {} window {} conv {}x{} taps {layers:?}",
            cfg.version,
            cfg.block_size,
            cfg.is_causal,
            cfg.sliding_window,
            cfg.conv_kernel_size,
            cfg.conv_group_size
        );
        let ge = |e: hipfire_rdna::HipError| format!("dflash draft load: {e:?}");
        let weights = DflashWeights::load(gpu, &hfq, &cfg).map_err(ge)?;
        // ponytail: one feature row per position for the whole window
        // (extract x hidden f32 = 41 KB a position on Qwen4-35B); a ring over
        // the drafter's sliding window if max_seq outgrows that.
        let scratch = DflashScratch::new(gpu, &cfg, cfg.block_size, max_seq).map_err(ge)?;
        let taps = HiddenTaps {
            layers,
            dst: scratch
                .target_hidden
                .sub_offset(0, max_seq * cfg.num_extract() * cfg.hidden),
            positions: max_seq,
            valid: 0,
            epoch: 0,
        };
        let logits = gpu
            .zeros(&[(cfg.block_size - 1) * target.vocab], DType::F32)
            .map_err(ge)?;
        let pick = gpu.zeros(&[2], DType::F32).map_err(ge)?;
        let proj = gpu
            .zeros(&[cfg.selector_rank.max(1)], DType::F32)
            .map_err(ge)?;
        Ok((
            Self {
                cfg,
                weights,
                scratch,
                logits,
                pick,
                proj,
                epoch: 0,
                calls: 0,
                micros: 0,
            },
            taps,
        ))
    }

    /// Up to `k` drafts for positions `pos + 1..`, given `token` at `pos` and
    /// the trunk run over `0..pos`. `None` when the taps do not cover that
    /// prefix (a session swapped in mid-sequence), so the caller drafts some
    /// other way.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        gpu: &mut Gpu,
        target: &Qwen4ExpConfig,
        w: &TrunkWeights,
        embed: &[f32],
        taps: &HiddenTaps,
        token: u32,
        pos: usize,
        k: usize,
        eos: u32,
    ) -> Result<Option<Vec<u32>>, String> {
        if taps.valid < pos || pos == 0 || pos > self.scratch.max_ctx_len {
            return Ok(None);
        }
        let t0 = std::time::Instant::now();
        if taps.epoch != self.epoch || self.scratch.draft_ctx_cached_rows > pos {
            self.scratch.reset_upload_tracking();
            self.epoch = taps.epoch;
        }
        let (h, vocab) = (self.cfg.hidden, target.vocab);
        let b = (k + 1).min(self.cfg.block_size);
        let row = |t: u32| &embed[t as usize * h..(t as usize + 1) * h];
        let mut noise = Vec::with_capacity(b * h);
        noise.extend_from_slice(row(token));
        for _ in 1..b {
            noise.extend_from_slice(row(self.cfg.mask_token_id));
        }
        let pq: Vec<i32> = (pos as i32..(pos + b) as i32).collect();
        let pk: Vec<i32> = (0..(pos + b) as i32).collect();
        let ge = |e: hipfire_rdna::HipError| format!("dflash draft: {e:?}");
        // The features are already on the GPU: the trunk wrote them in place.
        draft_forward(
            gpu,
            &self.weights,
            &self.cfg,
            Some(&noise),
            None,
            &pq,
            &pk,
            b,
            pos,
            &mut self.scratch,
        )
        .map_err(ge)?;
        let n = b - 1;
        lm_head_rows(
            gpu,
            w,
            &self.scratch.x.sub_offset(h, n * h),
            &self.logits,
            n,
        )
        .map_err(ge)?;
        let mut out = Vec::with_capacity(n);
        // The candidate selector (loaded under HIPFIRE_DFLASH2_SELECTOR=1)
        // rescores each row's top candidates against the previous pick; without
        // it a row's draft is its argmax.
        let host = match self.weights.selector {
            Some(_) => gpu.download_f32(&self.logits).map_err(ge)?,
            None => Vec::new(),
        };
        let mut prev = token;
        for r in 0..n {
            let t = match self.weights.selector.as_ref() {
                Some(sel) => {
                    hipfire_runtime::weights::weight_gemv(
                        gpu,
                        &sel.hidden_projection,
                        &self.scratch.x.sub_offset((r + 1) * h, h),
                        &self.proj,
                    )
                    .map_err(ge)?;
                    let hp = gpu.download_f32(&self.proj).map_err(ge)?;
                    sel.pick(&host[r * vocab..(r + 1) * vocab], &hp, prev)
                }
                None => {
                    gpu.argmax_f32_grid(
                        &self.logits.sub_offset(r * vocab, vocab),
                        &self.pick,
                        vocab,
                    )
                    .map_err(ge)?;
                    gpu.download_f32(&self.pick).map_err(ge)?[0].to_bits()
                }
            };
            out.push(t);
            prev = t;
            if t == eos {
                break;
            }
        }
        self.calls += 1;
        self.micros += t0.elapsed().as_micros() as u64;
        Ok(Some(out))
    }

    pub fn free(self, gpu: &mut Gpu) {
        self.weights.free_gpu(gpu);
        self.scratch.free_gpu(gpu);
        let _ = gpu.free_tensor(self.logits);
        let _ = gpu.free_tensor(self.pick);
        let _ = gpu.free_tensor(self.proj);
    }
}
