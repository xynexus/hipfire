// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

//! The QSA attention block on the GPU, decode-shaped. Mirrors
//! [`crate::attn::QsaAttention`] and [`crate::attn::Indexer`].
//!
//! There is **no new attention kernel**: `attention_cold_slots` already attends an
//! arbitrary compacted slot set with no causal assumption, which is exactly what a
//! sparse selection produces. The block is therefore
//! project → norm → rotate → cache → select → gather → that kernel → gate → project.
//!
//! The KV cache is slot-major f32 (`attention_cold_slots` layout 0), sized to
//! `max_seq`. Quantised KV is a later concern; correctness first.

use crate::config::Qwen4ExpConfig;
use hipfire_rdna::{DType, Gpu, GpuTensor, HipResult};
use hipfire_runtime::weights::{weight_gemv, weight_gemv_shared_x, WeightTensor};

pub struct QsaWeights {
    /// `[n_heads * head_dim * 2, hidden]` — query AND output gate.
    pub q_proj: WeightTensor,
    /// `[n_kv * head_dim, hidden]`
    pub k_proj: WeightTensor,
    pub v_proj: WeightTensor,
    /// `[hidden, n_heads * head_dim]`
    pub o_proj: WeightTensor,
    /// `[head_dim]`, shared across heads
    pub q_norm: GpuTensor,
    pub k_norm: GpuTensor,
    /// `[(ix_heads + ix_kv) * ix_head_dim, hidden]`
    pub ix_qk_proj: WeightTensor,
    /// `[ix_head_dim]` each
    pub ix_q_norm: GpuTensor,
    pub ix_k_norm: GpuTensor,
    /// Imported LoRA deltas on `o_proj` (empty: none).
    pub lora: crate::lora::SiteLoras,
}

/// Per-sequence cache and scratch. `max_seq` bounds the whole thing.
pub struct QsaCache {
    kv: QsaKv,
    /// `[max_seq, ix_head_dim]` — the indexer's own RAW keys (un-normed,
    /// un-rotated; both are applied to the POOLED key, not the per-token one).
    /// Stored f16 (pooled and normed in f32): they decide WHICH slots are
    /// attended, so the narrowing was measured, not assumed — see the
    /// continuous-batching plan's P0a log.
    pub ix_keys: GpuTensor,
    /// `[max_seq / compress_ratio, ix_head_dim]` pooled, normed, rotated block
    /// keys as the batched rows path scores them; the first `pooled_n` were
    /// built (only those wholly below a later call's `pos0` are reused).
    pub(crate) pooled: GpuTensor,
    pub(crate) pooled_n: usize,
    pub len: usize,
    max_seq: usize,
}

/// Tokens per KVarN K block (one `kvarn_quantize_tile` tile per KV head).
const KVARN_GROUP: usize = 128;

/// Block `blk`'s half of the two-block KVarN window ring.
fn window_half(window: &GpuTensor, blk: usize, kv_dim: usize) -> GpuTensor {
    window.sub_offset((blk % 2) * KVARN_GROUP * kv_dim, KVARN_GROUP * kv_dim)
}

/// How a sparse-attention layer stores its K and V.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaKvMode {
    /// Full f32 K and V — the reference.
    F32,
    /// KVarN K (`bits`-bit variance-normalised tiles of 128 tokens, an f32
    /// window for the open tile) + Q8_0 V: the tree's asymmetric KVarN scheme.
    Kvarn { bits: usize },
}

impl QsaKvMode {
    /// The `kv_cache` setting for this family. `auto` is **KVarN-8**; `f32`
    /// keeps the reference for A/B; `kvarn`/`kvarn4` mean 4-bit, as they do for
    /// every other family.
    ///
    /// Measured on the 180B oq4, held-out wikitext2 (2026-11-27):
    ///
    /// | KV | 4K PPL | 32K PPL |
    /// |---|---|---|
    /// | f32 | 4.0550 | 4.4188 |
    /// | KVarN-4, un-rotated | 4.0880 (+0.81%) | — |
    /// | KVarN-4, rotated | 4.0411 | 4.4341 (+0.35%) |
    /// | KVarN-8, un-rotated | 4.0345 | 4.4135 |
    /// | KVarN-8, rotated (this default) | 4.0306 | — |
    ///
    /// The Hadamard rotation is what un-rotated KVarN-4 was missing. Rotated
    /// 4-bit passes the 0.5% bar at 32K too, but its error GROWS with context
    /// (−0.34% at 4K, +0.35% at 32K) while 8-bit stays flat, and once K is
    /// quantised the Q8 V and indexer keys dominate, so 8-bit costs only
    /// ~100 MB per 32K session over 4-bit. 8 stays the default.
    ///
    /// The deprecated single-tier modes are not implemented here, so they are
    /// NAMED and served as the default rather than silently honoured or refused.
    pub fn from_setting(mode: &str) -> Self {
        match mode {
            "f32" | "fp32" => Self::F32,
            "kvarn2" => Self::Kvarn { bits: 2 },
            "kvarn" | "kvarn4" => Self::Kvarn { bits: 4 },
            "auto" | "kvarn8" => Self::Kvarn { bits: 8 },
            other => {
                eprintln!(
                    "qwen4_exp: kv_cache={other} is not implemented for this family; \
                     using kvarn8 (set kv_cache=kvarn8, or f32 for the reference)"
                );
                Self::Kvarn { bits: 8 }
            }
        }
    }
}

enum QsaKv {
    F32 {
        /// `[n_kv, max_seq, head_dim]`
        k: GpuTensor,
        v: GpuTensor,
    },
    Kvarn {
        /// `[n_blocks, n_kv, record_bytes]` — completed 128-token K blocks.
        recs: GpuTensor,
        /// `[2 * KVARN_GROUP, n_kv * head_dim]` f32 — the open block, a ring of
        /// two blocks (slot = pos % 256; block b in half b % 2). One block was
        /// not enough under speculation: a verify whose draft rows cross into
        /// the next block wrote them over the open block's first slots, and a
        /// rollback to before the boundary left those (already confirmed) rows
        /// holding the rejected drafts' K — read by every later attention and
        /// quantised into the block's record when it closed.
        window: GpuTensor,
        /// `[max_seq, kv_dim/32, 34]` — Q8_0 V by position.
        v_q8: GpuTensor,
        /// `[n_kv, head_dim * KVARN_GROUP]` f32 scratch for a closing block.
        tiles: GpuTensor,
        bits: usize,
        record_bytes: usize,
        /// K is stored in the Hadamard-rotated frame (`rotate_x_mq`, orthonormal
        /// per 256 channels), and the query is rotated the same way at attention
        /// time, so scores are unchanged. This is the first half of the KVarN
        /// method — "a Hadamard rotation followed by a dual-scaling variance
        /// normalization" (2606.03458) — which the GPU KVarN path had never
        /// implemented (see `hipfire_kvquant::kvarn::hadamard_rows`).
        rotated: bool,
    },
}

/// `HIPFIRE_QSA_KVARN_NO_ROTATE=1` — DEBUG A/B only: store KVarN K un-rotated
/// (the pre-2026-11-27 behaviour) to measure what the rotation buys.
fn kvarn_rotate() -> bool {
    std::env::var("HIPFIRE_QSA_KVARN_NO_ROTATE").as_deref() != Ok("1")
}

impl QsaCache {
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// An f32 cache — the reference the CPU-parity examples compare against.
    pub fn new(gpu: &mut Gpu, cfg: &Qwen4ExpConfig, max_seq: usize) -> HipResult<Self> {
        Self::with_kv(gpu, cfg, max_seq, QsaKvMode::F32)
    }

    pub fn with_kv(
        gpu: &mut Gpu,
        cfg: &Qwen4ExpConfig,
        max_seq: usize,
        mode: QsaKvMode,
    ) -> HipResult<Self> {
        let ix = &cfg.indexer;
        let (nkv, hd) = (cfg.n_kv_heads, cfg.head_dim);
        let kv = match mode {
            QsaKvMode::F32 => QsaKv::F32 {
                k: gpu.zeros(&[nkv * max_seq * hd], DType::F32)?,
                v: gpu.zeros(&[nkv * max_seq * hd], DType::F32)?,
            },
            QsaKvMode::Kvarn { bits } => {
                let record_bytes =
                    hipfire_kvquant::kvarn::kvarn_record_bytes_bits(hd, KVARN_GROUP, bits);
                let n_blocks = max_seq.div_ceil(KVARN_GROUP);
                QsaKv::Kvarn {
                    recs: gpu.zeros(&[n_blocks * nkv * record_bytes], DType::Raw)?,
                    window: gpu.zeros(&[2 * KVARN_GROUP * nkv * hd], DType::F32)?,
                    v_q8: gpu.zeros(&[max_seq * (nkv * hd / 32) * 34], DType::Raw)?,
                    tiles: gpu.zeros(&[nkv * hd * KVARN_GROUP], DType::F32)?,
                    bits,
                    record_bytes,
                    // The MQ FWHT works in 256-wide groups; a head that is not a
                    // whole number of them cannot be rotated per head.
                    rotated: kvarn_rotate() && hd % 256 == 0,
                }
            }
        };
        Ok(Self {
            kv,
            ix_keys: gpu.zeros(&[max_seq * ix.head_dim], DType::F16)?,
            pooled: gpu.zeros(
                &[(max_seq / ix.compress_ratio).max(1) * ix.head_dim],
                DType::F32,
            )?,
            pooled_n: 0,
            len: 0,
            max_seq,
        })
    }

    /// The query as attention must see it: `qn` itself, or `qn` rotated into
    /// `scratch` when K is stored rotated. `qn` is `[n_heads * head_dim]`.
    pub fn query_for_attention<'a>(
        &self,
        gpu: &mut Gpu,
        cfg: &Qwen4ExpConfig,
        qn: &'a GpuTensor,
        scratch: &'a GpuTensor,
    ) -> HipResult<&'a GpuTensor> {
        match &self.kv {
            QsaKv::Kvarn { rotated: true, .. } => {
                gpu.rotate_x_mq(qn, scratch, cfg.n_heads * cfg.head_dim)?;
                Ok(scratch)
            }
            _ => Ok(qn),
        }
    }

    /// Whether K is held in the Hadamard-rotated frame (KVarN with rotation).
    pub fn k_rotated(&self) -> bool {
        matches!(&self.kv, QsaKv::Kvarn { rotated: true, .. })
    }

    pub fn kv_mode(&self) -> QsaKvMode {
        match &self.kv {
            QsaKv::F32 { .. } => QsaKvMode::F32,
            QsaKv::Kvarn { bits, .. } => QsaKvMode::Kvarn { bits: *bits },
        }
    }

    /// Store position `pos`'s K and V rows (`[n_kv * head_dim]` each, K normed
    /// and rotated). `pos_dev` is the same position as a device i32 (the
    /// f32-bit-cast encoding the RoPE and slot lists use). Does NOT advance
    /// `len` — callers do, after the whole row set is written.
    ///
    /// KVarN: the row lands in the open-block window; when it is the block's
    /// last slot the whole block is quantised into its record. A block can be
    /// closed more than once (a rolled-back speculative row re-written at the
    /// same position) — the record is simply rebuilt from the window, which
    /// still holds every row of the block until the next block starts.
    pub fn write(
        &mut self,
        gpu: &mut Gpu,
        cfg: &Qwen4ExpConfig,
        k_row: &GpuTensor,
        v_row: &GpuTensor,
        pos: usize,
        pos_dev: &GpuTensor,
    ) -> HipResult<()> {
        let (nkv, hd, ms) = (cfg.n_kv_heads, cfg.head_dim, self.max_seq);
        let kv_dim = nkv * hd;
        match &self.kv {
            QsaKv::F32 { k, v } => {
                gpu.qsa_cache_write(k_row, k, pos as i32, nkv as i32, hd as i32, ms as i32)?;
                gpu.qsa_cache_write(v_row, v, pos as i32, nkv as i32, hd as i32, ms as i32)
            }
            QsaKv::Kvarn {
                recs,
                window,
                v_q8,
                tiles,
                bits,
                record_bytes,
                rotated,
            } => {
                let slot = window.sub_offset((pos % (2 * KVARN_GROUP)) * kv_dim, kv_dim);
                if *rotated {
                    gpu.rotate_x_mq(k_row, &slot, kv_dim)?;
                } else {
                    gpu.memcpy_dtod_auto(&slot.buf, &k_row.buf, kv_dim * 4)?;
                }
                gpu.kv_cache_write_q8_0(v_q8, v_row, &pos_dev.buf, nkv, hd)?;
                if pos % KVARN_GROUP == KVARN_GROUP - 1 {
                    let blk = pos / KVARN_GROUP;
                    let half = window_half(window, blk, kv_dim);
                    gpu.kvarn_gather_k_tiles(&half, tiles, 1, nkv, hd, KVARN_GROUP)?;
                    let rec = recs.sub_offset(blk * nkv * record_bytes, nkv * record_bytes);
                    gpu.kvarn_quantize_tile(
                        tiles,
                        &rec,
                        nkv,
                        hd,
                        KVARN_GROUP,
                        *record_bytes,
                        *bits,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// [`Self::write`] for rows `pos0 .. pos0 + n` in a handful of launches: V
    /// in one batched Q8 write, K rotated once, and every block the rows
    /// complete on their own quantized in ONE launch (a block is one workgroup
    /// per KV head and ~0.5 ms of Sinkhorn passes: closed one at a time, a
    /// 2.7K-token chunk spent 11 ms a layer on a GPU running two workgroups).
    /// `scratch` is two f32 buffers of at least `n * kv_dim` (rotated rows,
    /// tiles). The window ends up holding the last two blocks, as after `n`
    /// single-row writes, and the records are the same.
    #[allow(clippy::too_many_arguments)]
    pub fn write_rows(
        &mut self,
        gpu: &mut Gpu,
        cfg: &Qwen4ExpConfig,
        k_rows: &GpuTensor,
        v_rows: &GpuTensor,
        pos0: usize,
        n: usize,
        pos_dev: &GpuTensor,
        scratch: (&GpuTensor, &GpuTensor),
    ) -> HipResult<()> {
        let (nkv, hd) = (cfg.n_kv_heads, cfg.head_dim);
        let kv_dim = nkv * hd;
        let QsaKv::Kvarn {
            recs,
            window,
            v_q8,
            tiles,
            bits,
            record_bytes,
            rotated,
        } = &self.kv
        else {
            for t in 0..n {
                let k = k_rows.sub_offset(t * kv_dim, kv_dim);
                let v = v_rows.sub_offset(t * kv_dim, kv_dim);
                self.write(gpu, cfg, &k, &v, pos0 + t, &pos_dev.sub_offset(t, 1))?;
            }
            return Ok(());
        };
        gpu.kv_cache_write_q8_0_batched(v_q8, v_rows, pos_dev, nkv, hd, n)?;
        let (rot_buf, tile_buf) = scratch;
        let k = if *rotated {
            let dst = rot_buf.sub_offset(0, n * kv_dim);
            gpu.rotate_x_mq_batched(k_rows, &dst, kv_dim, n)?;
            dst
        } else {
            k_rows.sub_offset(0, n * kv_dim)
        };
        // Rows t .. t + take of this call into their slots of the window ring.
        let to_window = |gpu: &mut Gpu, t: usize, take: usize| {
            let ring = ((pos0 + t) % (2 * KVARN_GROUP)) * kv_dim;
            let dst = window.sub_offset(ring, take * kv_dim);
            let src = k.sub_offset(t * kv_dim, take * kv_dim);
            gpu.memcpy_dtod_auto(&dst.buf, &src.buf, take * kv_dim * 4)
        };
        // Rows that finish a block an earlier call opened: closed from the window.
        let slot = pos0 % KVARN_GROUP;
        let head = if slot == 0 {
            0
        } else {
            (KVARN_GROUP - slot).min(n)
        };
        if head > 0 {
            to_window(gpu, 0, head)?;
            if slot + head == KVARN_GROUP {
                let blk = pos0 / KVARN_GROUP;
                let half = window_half(window, blk, kv_dim);
                gpu.kvarn_gather_k_tiles(&half, tiles, 1, nkv, hd, KVARN_GROUP)?;
                let rec = recs.sub_offset(blk * nkv * record_bytes, nkv * record_bytes);
                gpu.kvarn_quantize_tile(tiles, &rec, nkv, hd, KVARN_GROUP, *record_bytes, *bits)?;
            }
        }
        // Whole blocks: straight from the rotated rows, all at once.
        let nb = (n - head) / KVARN_GROUP;
        if nb > 0 {
            let blk0 = (pos0 + head) / KVARN_GROUP;
            let src = k.sub_offset(head * kv_dim, nb * KVARN_GROUP * kv_dim);
            gpu.kvarn_gather_k_tiles(&src, tile_buf, nb, nkv, hd, KVARN_GROUP)?;
            let rec = recs.sub_offset(blk0 * nkv * record_bytes, nb * nkv * record_bytes);
            gpu.kvarn_quantize_tile(
                tile_buf,
                &rec,
                nb * nkv,
                hd,
                KVARN_GROUP,
                *record_bytes,
                *bits,
            )?;
            // The last whole block stays in the window: a rolled-back row at its
            // end rebuilds the record from there.
            to_window(gpu, head + (nb - 1) * KVARN_GROUP, KVARN_GROUP)?;
        }
        // The open block's rows.
        let tail = head + nb * KVARN_GROUP;
        if tail < n {
            to_window(gpu, tail, n - tail)?;
        }
        Ok(())
    }

    /// [`Self::gather`] leaving out the slots no row of a verify's block masks
    /// admits (`sel = (mask, words, rows, ratio, open_blk)`); f32 caches gather
    /// everything.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_masked(
        &self,
        gpu: &mut Gpu,
        cfg: &Qwen4ExpConfig,
        slots: &GpuTensor,
        n_sel: usize,
        out_k: &GpuTensor,
        out_v: &GpuTensor,
        sel: (&GpuTensor, usize, usize, usize, usize),
    ) -> HipResult<()> {
        let QsaKv::Kvarn {
            recs,
            window,
            v_q8,
            bits,
            record_bytes,
            ..
        } = &self.kv
        else {
            return self.gather(gpu, cfg, slots, n_sel, out_k, out_v);
        };
        gpu.qsa_gather_kvarn_masked(
            recs,
            window,
            v_q8,
            slots,
            out_k,
            out_v,
            cfg.n_kv_heads,
            n_sel,
            cfg.head_dim,
            KVARN_GROUP,
            *record_bytes,
            *bits,
            self.len / KVARN_GROUP,
            Some(sel),
        )
    }

    /// Gather the `n_sel` positions in `slots` into `out_k`/`out_v`
    /// (`[n_kv, n_sel, head_dim]` f32), dequantising in KVarN mode.
    pub fn gather(
        &self,
        gpu: &mut Gpu,
        cfg: &Qwen4ExpConfig,
        slots: &GpuTensor,
        n_sel: usize,
        out_k: &GpuTensor,
        out_v: &GpuTensor,
    ) -> HipResult<()> {
        let (nkv, hd, ms) = (cfg.n_kv_heads, cfg.head_dim, self.max_seq);
        match &self.kv {
            QsaKv::F32 { k, v } => {
                for (src, dst) in [(k, out_k), (v, out_v)] {
                    gpu.qsa_gather_kv(
                        src,
                        slots,
                        dst,
                        nkv as i32,
                        n_sel as i32,
                        hd as i32,
                        ms as i32,
                    )?;
                }
                Ok(())
            }
            QsaKv::Kvarn {
                recs,
                window,
                v_q8,
                bits,
                record_bytes,
                ..
            } => gpu.qsa_gather_kvarn(
                recs,
                window,
                v_q8,
                slots,
                out_k,
                out_v,
                nkv,
                n_sel,
                hd,
                KVARN_GROUP,
                *record_bytes,
                *bits,
                // Only CLOSED blocks have records; the open one is the window.
                self.len / KVARN_GROUP,
            ),
        }
    }
}

pub struct QsaScratch {
    qg: GpuTensor,
    query: GpuTensor,
    gate: GpuTensor,
    qn: GpuTensor,
    k: GpuTensor,
    kn: GpuTensor,
    v: GpuTensor,
    ix_qk: GpuTensor,
    ix_q: GpuTensor,
    pub(crate) block_keys: GpuTensor,
    pub(crate) starts: GpuTensor,
    scores: GpuTensor,
    block_mask: GpuTensor,
    slots: GpuTensor,
    count: GpuTensor,
    pub(crate) gath_k: GpuTensor,
    pub(crate) gath_v: GpuTensor,
    /// f16 copies of the gathered prefix for the batched prefill attention.
    pub(crate) gath_k16: GpuTensor,
    pub(crate) gath_v16: GpuTensor,
    ctx: GpuTensor,
    gated: GpuTensor,
    /// `[n_heads * head_dim]` — the rotated query, when K is stored rotated.
    q_rot: GpuTensor,
    m: GpuTensor,
    l: GpuTensor,
    /// Split-K partials for the decode attention (`attention_slots_splitk`).
    part: GpuTensor,
    /// Positions `0..max_seq` (i32 bits): decode's `pos` and its causal
    /// `visible` list are views of this instead of two uploads per layer.
    iota: GpuTensor,
}

impl QsaScratch {
    pub fn new(gpu: &mut Gpu, cfg: &Qwen4ExpConfig, max_seq: usize) -> HipResult<Self> {
        let (nh, nkv, hd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
        let ix = &cfg.indexer;
        let max_blocks = max_seq / ix.compress_ratio + 1;
        let z = |g: &mut Gpu, n: usize| g.zeros(&[n.max(1)], DType::F32);
        Ok(Self {
            qg: z(gpu, nh * hd * 2)?,
            query: z(gpu, nh * hd)?,
            gate: z(gpu, nh * hd)?,
            qn: z(gpu, nh * hd)?,
            k: z(gpu, nkv * hd)?,
            kn: z(gpu, nkv * hd)?,
            v: z(gpu, nkv * hd)?,
            ix_qk: z(gpu, (ix.n_heads + ix.kv_heads) * ix.head_dim)?,
            ix_q: z(gpu, ix.n_heads * ix.head_dim)?,
            block_keys: z(gpu, max_blocks * ix.head_dim)?,
            starts: z(gpu, max_blocks)?,
            scores: z(gpu, max_blocks)?,
            block_mask: z(gpu, max_blocks)?,
            slots: z(gpu, max_seq)?,
            count: z(gpu, 1)?,
            gath_k: z(gpu, nkv * max_seq * hd)?,
            gath_v: z(gpu, nkv * max_seq * hd)?,
            gath_k16: z(gpu, nkv * max_seq * hd / 2)?,
            // 16-key tiles (`qsa_v_tiles_f16`).
            gath_v16: z(gpu, nkv * max_seq.div_ceil(16) * 16 * hd / 2)?,
            ctx: z(gpu, nh * hd)?,
            gated: z(gpu, nh * hd)?,
            q_rot: z(gpu, nh * hd)?,
            m: z(gpu, nh)?,
            l: z(gpu, nh)?,
            part: z(gpu, nh * 32 * (hd + 2))?,
            iota: {
                let v: Vec<f32> = (0..max_seq.max(1))
                    .map(|i| f32::from_bits(i as u32))
                    .collect();
                gpu.upload_f32(&v, &[v.len()])?
            },
        })
    }
}

/// One decode step. `x` is `[hidden]`, `out` is `[hidden]`. Appends to the cache.
///
/// `visible_positions` is the caller's causal/paged view of the cache — the
/// selection is over THOSE positions, so block geometry follows the mask rather
/// than a fixed grid.
pub fn qsa_decode_step(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &QsaWeights,
    s: &mut QsaScratch,
    cache: &mut QsaCache,
    x: &GpuTensor,
    pos: usize,
    visible_positions: &[usize],
    out: &GpuTensor,
) -> HipResult<()> {
    let (nh, nkv, hd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
    let ix = &cfg.indexer;
    let eps = cfg.rms_norm_eps;
    let ms = cache.max_seq;

    // Query and its output gate share one doubled projection, per head.
    // q, k, v and the indexer read the same x: one rotation for all four.
    // The F16 indexer (640 x 2560) on the one-workgroup-per-row GEMV, as the
    // verify rows use: the generic F16 route is a fill, a convert and a WMMA
    // GEMM, three launches and ~33 us.
    // HIPFIRE_QWEN4EXP_IX_WIDE=0 is the debug A/B.
    static IX_WIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let ix_f16 = w.ix_qk_proj.gpu_dtype == DType::F16
        && *IX_WIDE.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_IX_WIDE").as_deref() != Ok("0"));
    let mut outs = vec![(&w.q_proj, &s.qg), (&w.k_proj, &s.k), (&w.v_proj, &s.v)];
    if ix_f16 {
        let p = &w.ix_qk_proj;
        gpu.gemv_f16_xf32_wide(&p.buf, x, &s.ix_qk, p.m, p.k)?;
    } else {
        outs.push((&w.ix_qk_proj, &s.ix_qk));
    }
    weight_gemv_shared_x(gpu, x, &outs)?;
    gpu.qsa_split_query_gate(&s.qg, &s.query, &s.gate, nh as i32, hd as i32)?;
    gpu.rms_norm_heads_shared_w(&s.query, &w.q_norm, &s.qn, hd as i32, nh as i32, eps)?;
    gpu.rms_norm_heads_shared_w(&s.k, &w.k_norm, &s.kn, hd as i32, nkv as i32, eps)?;

    // The trunk and MTP pass the causal view 0..=pos; that is a prefix of
    // `iota`. Anything else is uploaded.
    let n_vis = visible_positions.len();
    let causal = pos < s.iota.buf.size() / 4
        && n_vis == pos + 1
        && visible_positions.iter().enumerate().all(|(i, &v)| i == v);
    let pos_buf = if causal {
        s.iota.sub_offset(pos, 1)
    } else {
        gpu.upload_f32(&[f32::from_bits(pos as u32)], &[1])?
    };
    gpu.rope_partial_interleaved_f32_batched(
        &s.qn,
        &s.kn,
        &pos_buf,
        nh,
        nkv,
        hd,
        cfg.rotary_dim(),
        cfg.rotary_dim(),
        cfg.rope_theta,
        1,
        0,
    )?;
    cache.write(gpu, cfg, &s.kn, &s.v, pos, &pos_buf)?;
    cache.len = cache.len.max(pos + 1);

    // ── indexer ─────────────────────────────────────────────────────────────
    // The indexer's key is stored RAW; norm and rotation apply to the pooled
    // block key, not to the per-token one.
    let ix_key = s.ix_qk.sub_offset(ix.n_heads * ix.head_dim, ix.head_dim);
    gpu.qsa_cache_write(
        &ix_key,
        &cache.ix_keys,
        pos as i32,
        1,
        ix.head_dim as i32,
        ms as i32,
    )?;
    gpu.rms_norm_heads_shared_w(
        &s.ix_qk,
        &w.ix_q_norm,
        &s.ix_q,
        ix.head_dim as i32,
        ix.n_heads as i32,
        eps,
    )?;
    gpu.rope_partial_interleaved_f32_batched(
        &s.ix_q,
        &s.ix_q,
        &pos_buf,
        ix.n_heads,
        0,
        ix.head_dim,
        cfg.rotary_dim(),
        cfg.rotary_dim(),
        cfg.rope_theta,
        1,
        0,
    )?;

    let visible = if causal {
        s.iota.sub_offset(0, n_vis)
    } else {
        let vis_f: Vec<f32> = visible_positions
            .iter()
            .map(|v| f32::from_bits(*v as u32))
            .collect();
        gpu.upload_f32(&vis_f, &[n_vis])?
    };
    let r = qsa_select_attend(
        gpu, cfg, w, s, cache, &s.qn, &s.ix_q, &s.gate, &visible, n_vis, &s.gated,
    );
    // Uploads are pooled with no Drop. `visible` is `pos+1` entries, so
    // leaking it cost O(context^2) device memory over a generation.
    if !causal {
        gpu.free_tensor(visible)?;
        gpu.free_tensor(pos_buf)?;
    }
    r?;
    weight_gemv(gpu, &w.o_proj, &s.gated, out)?;
    w.lora.apply(gpu, &s.gated, out, 1)
}

/// Block selection, gather, and attention for ONE query row, leaving the gated
/// context (the `o_proj` input) in `gated`.
///
/// `qn` is the normed+rotated query `[n_heads * head_dim]`, `ix_q` the indexer
/// query `[ix_heads * ix_head_dim]`, `gate` the output gate. `visible` holds
/// `n_vis` positions (f32-bit-cast i32). The cache must already hold every
/// visible position — the batched prefill writes the whole chunk first, which
/// is exact because the causal `visible` list never names a later position.
#[allow(clippy::too_many_arguments)]
pub fn qsa_select_attend(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &QsaWeights,
    s: &QsaScratch,
    cache: &QsaCache,
    qn: &GpuTensor,
    ix_q: &GpuTensor,
    gate: &GpuTensor,
    visible: &GpuTensor,
    n_vis: usize,
    gated: &GpuTensor,
) -> HipResult<()> {
    let (nh, nkv, hd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
    let ix = &cfg.indexer;
    let eps = cfg.rms_norm_eps;
    let n_blocks = n_vis / ix.compress_ratio;
    if n_blocks > 0 {
        gpu.qsa_pool_norm_blocks(
            &cache.ix_keys,
            visible,
            &w.ix_k_norm,
            &s.block_keys,
            &s.starts,
            n_blocks as i32,
            ix.compress_ratio as i32,
            ix.head_dim as i32,
            eps,
        )?;
        // Each pooled key rotates at its block's FIRST position.
        gpu.rope_partial_interleaved_f32_batched(
            &s.block_keys,
            &s.block_keys,
            &s.starts,
            1,
            0,
            ix.head_dim,
            cfg.rotary_dim(),
            cfg.rotary_dim(),
            cfg.rope_theta,
            n_blocks,
            0,
        )?;
        gpu.qsa_score_prepared(
            ix_q,
            &s.block_keys,
            &s.scores,
            ix.n_heads as i32,
            ix.head_dim as i32,
            n_blocks as i32,
        )?;
        gpu.qsa_topk_mask(
            &s.scores,
            &s.block_mask,
            n_blocks as i32,
            ix.block_topk().min(n_blocks) as i32,
        )?;
    }
    gpu.qsa_select_indices(
        &s.block_mask,
        visible,
        &s.slots,
        &s.count,
        n_vis as i32,
        n_blocks as i32,
        ix.compress_ratio as i32,
    )?;
    // qsa_topk_mask selects exactly min(k, n_blocks) blocks (the tied band is
    // filled up to k), and the ragged tail is always visible, so the count is
    // known here. Downloading it drained the queue once per QSA layer per
    // token (0.3-1.3 ms of idle GPU each).
    let n_sel =
        ix.block_topk().min(n_blocks) * ix.compress_ratio + (n_vis - n_blocks * ix.compress_ratio);
    debug_assert_eq!(n_sel, gpu.download_f32(&s.count)?[0].to_bits() as usize);

    // ── gather + attend ─────────────────────────────────────────────────────
    cache.gather(gpu, cfg, &s.slots, n_sel, &s.gath_k, &s.gath_v)?;
    let qn = cache.query_for_attention(gpu, cfg, qn, &s.q_rot)?;
    // The one-wave-per-head kernel walks every selected slot serially (~750 us
    // at 2K slots); split over slices it is latency-bound no longer.
    if hd == 256
        && n_sel >= 64
        && std::env::var("HIPFIRE_QWEN4EXP_SPLITK_ATTN").as_deref() != Ok("0")
    {
        gpu.attention_slots_splitk(
            qn,
            &s.gath_k,
            &s.gath_v,
            &s.ctx,
            &s.part,
            nh,
            nkv,
            n_sel,
            1.0 / (hd as f32).sqrt(),
        )?;
    } else {
        gpu.attention_cold_slots(
            qn,
            &s.gath_k,
            &s.gath_v,
            &s.ctx,
            &s.m,
            &s.l,
            nh,
            nkv,
            n_sel,
            1.0 / (hd as f32).sqrt(),
            0,
            0,
            0,
            None,
            hd,
        )?;
    }
    gpu.qsa_apply_output_gate(&s.ctx, gate, gated, (nh * hd) as i32)?;
    Ok(())
}

// ── GPU teardown ────────────────────────────────────────────────────────────
//
// Exhaustive destructures, so a field added later fails to compile until someone
// decides whether it needs freeing. See the note in `hc_gpu.rs`.

impl QsaWeights {
    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            ix_qk_proj,
            ix_q_norm,
            ix_k_norm,
            lora,
        } = self;
        lora.free(gpu);
        for t in [q_proj, k_proj, v_proj, o_proj, ix_qk_proj] {
            let _ = gpu.free_tensor(t.buf);
        }
        for t in [q_norm, k_norm, ix_q_norm, ix_k_norm] {
            let _ = gpu.free_tensor(t);
        }
    }
}

impl QsaCache {
    /// Make this cache a copy of `src` (a session fork). Both must come from the
    /// same `with_kv` geometry; only the buffers that persist across positions
    /// are copied (KVarN's `tiles` is per-step scratch).
    ///
    /// ponytail: copies whole buffers, not just `0..len`; a fork of a short
    /// session pays for the full `max_seq` capacity. Copy per head up to `len`
    /// if fork latency ever shows up.
    pub fn copy_from(&mut self, gpu: &mut Gpu, src: &QsaCache) -> HipResult<()> {
        // Pool buffers can exceed their tensor; both hold the content.
        let cp = |gpu: &mut Gpu, d: &GpuTensor, s: &GpuTensor| {
            gpu.memcpy_dtod_auto(&d.buf, &s.buf, d.buf.size().min(s.buf.size()))
        };
        cp(gpu, &self.ix_keys, &src.ix_keys)?;
        match (&self.kv, &src.kv) {
            (QsaKv::F32 { k, v }, QsaKv::F32 { k: sk, v: sv }) => {
                cp(gpu, k, sk)?;
                cp(gpu, v, sv)?;
            }
            (
                QsaKv::Kvarn {
                    recs, window, v_q8, ..
                },
                QsaKv::Kvarn {
                    recs: sr,
                    window: sw,
                    v_q8: sv,
                    ..
                },
            ) => {
                cp(gpu, recs, sr)?;
                cp(gpu, window, sw)?;
                cp(gpu, v_q8, sv)?;
            }
            _ => {
                return Err(hipfire_rdna::HipError::new(
                    0,
                    "qwen4_exp: session fork across different KV modes",
                ))
            }
        }
        cp(gpu, &self.pooled, &src.pooled)?;
        self.pooled_n = src.pooled_n;
        self.len = src.len;
        Ok(())
    }

    /// Device bytes this cache holds across positions (K/V + indexer keys).
    pub fn resident_bytes(&self) -> usize {
        self.ix_keys.buf.size()
            + self.pooled.buf.size()
            + match &self.kv {
                QsaKv::F32 { k, v } => k.buf.size() + v.buf.size(),
                QsaKv::Kvarn {
                    recs, window, v_q8, ..
                } => recs.buf.size() + window.buf.size() + v_q8.buf.size(),
            }
    }

    /// Rewind to an empty cache. Only `len` needs clearing — the K/V and indexer
    /// key buffers are written before they are read at every position < len, so
    /// stale bytes past the cursor are never visible.
    pub fn reset(&mut self) {
        self.len = 0;
        self.pooled_n = 0;
    }

    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            kv,
            ix_keys,
            pooled,
            pooled_n: _,
            len: _,
            max_seq: _,
        } = self;
        let _ = gpu.free_tensor(ix_keys);
        let _ = gpu.free_tensor(pooled);
        match kv {
            QsaKv::F32 { k, v } => {
                let _ = gpu.free_tensor(k);
                let _ = gpu.free_tensor(v);
            }
            QsaKv::Kvarn {
                recs,
                window,
                v_q8,
                tiles,
                bits: _,
                record_bytes: _,
                rotated: _,
            } => {
                for t in [recs, window, v_q8, tiles] {
                    let _ = gpu.free_tensor(t);
                }
            }
        }
    }
}

impl QsaScratch {
    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            qg,
            query,
            gate,
            qn,
            k,
            kn,
            v,
            ix_qk,
            ix_q,
            block_keys,
            starts,
            scores,
            block_mask,
            slots,
            count,
            gath_k,
            gath_v,
            gath_k16,
            gath_v16,
            ctx,
            gated,
            q_rot,
            m,
            l,
            part,
            iota,
        } = self;
        for t in [
            qg, query, gate, qn, k, kn, v, ix_qk, ix_q, block_keys, starts, scores, block_mask,
            slots, count, gath_k, gath_v, gath_k16, gath_v16, ctx, gated, q_rot, m, l, part, iota,
        ] {
            let _ = gpu.free_tensor(t);
        }
    }
}
