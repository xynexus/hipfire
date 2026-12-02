// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! `artifact import-kldref`: legacy cross-engine `HFKLDR` v1 → `HFKREF`.
//!
//! The legacy producer (`build_kld_ref`, removed in 8ad2fec93) and some
//! published teacher references (e.g. the BF16 Qwen3.8-Flash-Next teachers on
//! the Hub) use this layout, which the daemon's `kld_eval score` no longer
//! reads:
//!
//! ```text
//! "HFKLDR\0\0" | u32 version=1 | u32 n_ctx | u32 n_vocab | u32 n_chunk
//! | u16 top_k | u16 flags | u32 reserved
//! u32 tokens [n_chunk · n_ctx]
//! per scored position (n_chunk · (n_ctx − 1 − n_ctx/2), llama.cpp's window):
//!   u32 top_ids [top_k] | f32 top_log_probs [top_k] | f32 residual | f32 pad
//! ```
//!
//! llama.cpp scores logit rows `n_ctx/2 .. n_ctx−2` of each chunk, row `i`
//! predicting token `i+1` — exactly `kld_eval`'s `scoring_start = n_ctx/2`.
//! The blocks are already the canonical top-K form, so this is a byte
//! reshuffle; the payload is not re-derived.
//!
//!     hipfire-coexistence artifact import-kldref --input <ref.kldref> \
//!         --output <ref.hfkref> --arch-id <N> [--base-model-id <id>] \
//!         [--source-sha256 <hex>]

use std::path::PathBuf;

const LEGACY_MAGIC: &[u8; 8] = b"HFKLDR\0\0";

/// Parse a legacy v1 reference into an [`hipfire_kld::RefArchive`].
pub fn parse_legacy_v1(
    buf: &[u8],
    arch_id: u32,
    base_model_id: &str,
    source_sha256: &str,
    slice_path: &str,
) -> Result<hipfire_kld::RefArchive, String> {
    let u32_at = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) as usize;
    if buf.len() < 32 || &buf[..8] != LEGACY_MAGIC {
        return Err("not an HFKLDR file (bad magic)".into());
    }
    let version = u32_at(8);
    if version != 1 {
        return Err(format!("HFKLDR version {version} unsupported (only v1)"));
    }
    let (n_ctx, n_vocab, n_chunk) = (u32_at(12), u32_at(16), u32_at(20));
    let top_k = u16::from_le_bytes(buf[24..26].try_into().unwrap()) as usize;
    if n_ctx < 4 || n_chunk == 0 || top_k == 0 || top_k > n_vocab {
        return Err(format!(
            "implausible header: n_ctx {n_ctx} n_vocab {n_vocab} n_chunk {n_chunk} top_k {top_k}"
        ));
    }
    let scoring_start = n_ctx / 2;
    let scored = n_ctx - 1 - scoring_start;
    let total = n_chunk * scored;
    let block = top_k * 8 + 8;
    let tok_off = 32;
    let blk_off = tok_off + n_chunk * n_ctx * 4;
    let want = blk_off + total * block;
    if buf.len() != want {
        return Err(format!(
            "size {} != {want} expected from the header (n_ctx {n_ctx}, n_chunk {n_chunk}, top_k {top_k})",
            buf.len()
        ));
    }
    let tokens: Vec<u32> = buf[tok_off..blk_off]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if let Some(t) = tokens.iter().find(|&&t| t as usize >= n_vocab) {
        return Err(format!("token id {t} >= n_vocab {n_vocab}"));
    }
    let mut top_indices = Vec::with_capacity(total * top_k);
    let mut top_log_probs = Vec::with_capacity(total * top_k);
    let mut residual_mass = Vec::with_capacity(total);
    for b in buf[blk_off..].chunks_exact(block) {
        let ids = &b[..top_k * 4];
        let lps = &b[top_k * 4..top_k * 8];
        for c in ids.chunks_exact(4) {
            let id = u32::from_le_bytes(c.try_into().unwrap());
            if id as usize >= n_vocab {
                return Err(format!("top-k id {id} >= n_vocab {n_vocab}"));
            }
            top_indices.push(id);
        }
        top_log_probs.extend(
            lps.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap())),
        );
        residual_mass.push(f32::from_le_bytes(
            b[top_k * 8..top_k * 8 + 4].try_into().unwrap(),
        ));
    }
    let meta = hipfire_kld::RefMeta {
        schema: 1,
        base_model_id: base_model_id.to_string(),
        source_model_sha256: source_sha256.to_string(),
        tokenizer_sha256: None,
        arch_id,
        n_vocab,
        n_ctx,
        n_chunk,
        scored_per_chunk: scored,
        scoring_start,
        top_k,
        total_scored: total,
        slice_path: slice_path.to_string(),
        slice_md5: String::new(),
        config: hipfire_kld::KldConfig {
            top_k,
            kv_mode: "legacy-hfkldr".to_string(),
            ..Default::default()
        },
        producer: hipfire_kld::ProducerInfo {
            hipfire_version: "legacy-hfkldr-v1".to_string(),
            git_commit: None,
            git_describe: None,
            git_dirty: None,
            gpu_arch: "unknown".to_string(),
            producer_cmd: Some("hipfire-coexistence artifact import-kldref".to_string()),
        },
        payload_codecs: Default::default(),
        content_sha256: None,
    };
    Ok(hipfire_kld::RefArchive {
        meta,
        tokens,
        top_indices,
        top_log_probs,
        residual_mass,
    })
}

pub fn run_cli(args: &[String]) {
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let (Some(input), Some(output), Some(arch)) =
        (flag("--input"), flag("--output"), flag("--arch-id"))
    else {
        eprintln!(
            "usage: hipfire-coexistence artifact import-kldref --input <ref.kldref> \
             --output <ref.hfkref> --arch-id <N> [--base-model-id <id>] [--source-sha256 <hex>]"
        );
        std::process::exit(2);
    };
    let arch_id: u32 = arch.parse().unwrap_or_else(|_| {
        eprintln!("error: --arch-id must be an integer");
        std::process::exit(2);
    });
    let buf = std::fs::read(&input).unwrap_or_else(|e| {
        eprintln!("error: read {input}: {e}");
        std::process::exit(1);
    });
    let archive = parse_legacy_v1(
        &buf,
        arch_id,
        &flag("--base-model-id").unwrap_or_default(),
        &flag("--source-sha256").unwrap_or_default(),
        &input,
    )
    .unwrap_or_else(|e| {
        eprintln!("error: {input}: {e}");
        std::process::exit(1);
    });
    let m = &archive.meta;
    eprintln!(
        "imported {} chunks x {} ctx, {} scored/chunk from position {}, top_k {}, vocab {}",
        m.n_chunk, m.n_ctx, m.scored_per_chunk, m.scoring_start, m.top_k, m.n_vocab
    );
    archive
        .write_file(&PathBuf::from(&output))
        .unwrap_or_else(|e| {
            eprintln!("error: write {output}: {e}");
            std::process::exit(1);
        });
    eprintln!("wrote {output}");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 2-chunk, n_ctx 8, top_k 2 legacy file round-trips into the archive
    /// with llama.cpp's window (start 4, 3 scored per chunk).
    #[test]
    fn legacy_v1_round_trip() {
        let (n_ctx, n_vocab, n_chunk, k) = (8u32, 10u32, 2u32, 2u16);
        let mut b = LEGACY_MAGIC.to_vec();
        for v in [1u32, n_ctx, n_vocab, n_chunk] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&k.to_le_bytes());
        b.extend_from_slice(&[0u8; 6]);
        for t in 0..n_ctx * n_chunk {
            b.extend_from_slice(&(t % n_vocab).to_le_bytes());
        }
        for pos in 0..6u32 {
            for id in [pos % n_vocab, (pos + 1) % n_vocab] {
                b.extend_from_slice(&id.to_le_bytes());
            }
            for lp in [-0.1f32 * pos as f32, -2.0] {
                b.extend_from_slice(&lp.to_le_bytes());
            }
            b.extend_from_slice(&(0.01f32 * pos as f32).to_le_bytes());
            b.extend_from_slice(&0f32.to_le_bytes());
        }
        let a = parse_legacy_v1(&b, 26, "m", "", "x").unwrap();
        assert_eq!((a.meta.scoring_start, a.meta.scored_per_chunk), (4, 3));
        assert_eq!(a.tokens.len(), 16);
        let blk = a.block(1, 2); // flat position 5
        assert_eq!(blk.top_indices, &[5, 6]);
        assert_eq!(blk.top_log_probs, &[-0.5, -2.0]);
        assert!((blk.residual_mass - 0.05).abs() < 1e-7);
        let back = hipfire_kld::RefArchive::decode(&a.encode()).unwrap();
        assert_eq!(back.top_indices, a.top_indices);
        b.push(0);
        assert!(parse_legacy_v1(&b, 26, "m", "", "x").is_err());
    }
}
