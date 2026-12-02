// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! Determinism of the batched KVarN attention (`attention_flash_kvarn_batched_masked`)
//! at a prefill-like shape: B rows at positions 0..B-1, Qwen3.8-27B FA geometry
//! (24 q heads, 4 kv heads, head_dim 256), window-only and with sealed blocks.
//! The same inputs are launched N times; every output must be bit-identical.
//!
//!   cargo run --release -p hipfire-rdna --example determinism_kvarn_batched

use hipfire_rdna::{DType, Gpu};

fn lcg(seed: u32, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12345) & 0x7fff_ffff;
            s as f32 / 1_073_741_824.0 - 1.0
        })
        .collect()
}

fn main() {
    let mut gpu = Gpu::init().unwrap();
    let mut ok = true;
    for &(nfb, b) in &[
        (0usize, 1usize),
        (0, 2),
        (0, 3),
        (0, 4),
        (0, 8),
        (0, 16),
        (0, 17),
        (0, 29),
        (1, 40),
    ] {
        ok &= case(&mut gpu, nfb, b);
    }
    if !ok {
        println!("determinism_kvarn_batched: FAIL");
        std::process::exit(1);
    }
    println!("determinism_kvarn_batched: PASS");
}

fn case(gpu: &mut Gpu, n_full_blocks: usize, batch: usize) -> bool {
    let (n_heads, n_kv_heads, head_dim, group, max_seq) =
        (24usize, 4usize, 256usize, 128usize, 1024usize);
    let kv_dim = n_kv_heads * head_dim;
    let n_full = n_full_blocks * group;
    let seq_len = n_full + batch; // rows sit at the last `batch` positions
    let tail_len = seq_len - n_full;
    let blocks_per_head = head_dim / 32;
    let v_row_stride = n_kv_heads * blocks_per_head * 34;
    let tile_elems = head_dim * group;
    let record_bytes = tile_elems.div_ceil(2) + head_dim * 2 * 2 + group * 2;
    let n_blocks_alloc = max_seq.div_ceil(group);
    let rec_buf_bytes = (n_blocks_alloc * n_kv_heads * record_bytes).next_multiple_of(4);
    let rd = gpu
        .upload_raw(&vec![0u8; rec_buf_bytes], &[rec_buf_bytes / 4])
        .unwrap();
    if n_full_blocks > 0 {
        let k = lcg(11, n_full * kv_dim);
        let kd = gpu.upload_f32(&k, &[n_full * kv_dim]).unwrap();
        let n_tiles = n_full_blocks * n_kv_heads;
        let td = gpu
            .upload_raw(
                &vec![0u8; n_tiles * tile_elems * 4],
                &[n_tiles * tile_elems],
            )
            .unwrap();
        gpu.kvarn_gather_k_tiles(&kd, &td, n_full_blocks, n_kv_heads, head_dim, group)
            .unwrap();
        gpu.kvarn_quantize_tile(&td, &rd, n_tiles, head_dim, group, record_bytes, 4)
            .unwrap();
    }
    let mut window = vec![0.0f32; group * kv_dim];
    let wb = lcg(23, group * kv_dim);
    for i in 0..tail_len * kv_dim {
        window[i] = wb[i] * 0.3;
    }
    let wd = gpu.upload_f32(&window, &[group * kv_dim]).unwrap();
    let vb = lcg(7, seq_len * kv_dim);
    let mut v_cache = vec![0u8; max_seq * v_row_stride];
    for t in 0..seq_len {
        for blk in 0..n_kv_heads * blocks_per_head {
            let o = t * v_row_stride + blk * 34;
            v_cache[o..o + 2].copy_from_slice(&0x2000u16.to_le_bytes()); // f16 ~0.0078
            for e in 0..32 {
                v_cache[o + 2 + e] = ((vb[t * kv_dim + blk * 32 + e] * 120.0) as i8) as u8;
            }
        }
    }
    let vd = gpu.upload_raw(&v_cache, &[max_seq * v_row_stride]).unwrap();
    let q: Vec<f32> = lcg(3, batch * n_heads * head_dim)
        .iter()
        .map(|v| v * 0.2)
        .collect();
    let qd = gpu.upload_f32(&q, &[batch * n_heads * head_dim]).unwrap();
    let pos: Vec<i32> = (0..batch).map(|i| (n_full + i) as i32).collect();
    let posd = gpu
        .upload_raw(
            &pos.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
            &[batch],
        )
        .unwrap();
    let partials = gpu
        .zeros(&[n_heads * 512 * (2 + head_dim)], DType::F32)
        .unwrap();
    let out = gpu
        .zeros(&[batch * n_heads * head_dim], DType::F32)
        .unwrap();
    let mut first: Option<Vec<f32>> = None;
    let mut prev: Option<Vec<f32>> = None;
    let mut consec = 0usize;
    let mut prev_part: Option<Vec<f32>> = None;
    let mut part_diff = 0usize;
    let (mut bad, runs) = (0usize, 50usize);
    let mut worst = 0usize;
    for _ in 0..runs {
        gpu.attention_flash_kvarn_batched_masked(
            &qd,
            &rd,
            &wd,
            &vd,
            &out,
            &posd,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq,
            seq_len,
            batch,
            &partials,
            None,
            0,
            0,
            n_full_blocks,
            record_bytes,
            4,
        )
        .unwrap();
        let o = gpu.download_f32(&out).unwrap();
        let pt = gpu.download_f32(&partials).unwrap();
        let used = batch * n_heads * 2 * (2 + head_dim);
        if let Some(pp) = &prev_part {
            if pp[..used]
                .iter()
                .zip(&pt[..used])
                .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                if part_diff == 0 {
                    let st = 2 + head_dim;
                    let mut offs = std::collections::BTreeMap::<&str, usize>::new();
                    let mut ex = Vec::new();
                    for (i, (a, b)) in pp[..used].iter().zip(&pt[..used]).enumerate() {
                        if a.to_bits() != b.to_bits() {
                            let o = i % st;
                            *offs
                                .entry(if o == 0 {
                                    "max"
                                } else if o == 1 {
                                    "sum"
                                } else {
                                    "O"
                                })
                                .or_default() += 1;
                            if ex.len() < 4 {
                                ex.push((i / st, o, *a, *b));
                            }
                        }
                    }
                    println!("    partials: {offs:?} e.g. (slot, off, a, b) {ex:?}");
                }
                part_diff += 1;
            }
        }
        prev_part = Some(pt);
        if let Some(p) = &prev {
            if p.iter().zip(&o).any(|(a, b)| a.to_bits() != b.to_bits()) {
                if consec == 0 {
                    let mut rows = std::collections::BTreeSet::new();
                    let mut heads = std::collections::BTreeSet::new();
                    let mut maxd = 0f32;
                    for (i, (a, b)) in p.iter().zip(&o).enumerate() {
                        if a.to_bits() != b.to_bits() {
                            rows.insert(i / (n_heads * head_dim));
                            heads.insert((i / head_dim) % n_heads);
                            maxd = maxd.max((a - b).abs());
                        }
                    }
                    println!(
                        "    rows {rows:?} heads {heads:?} max|d| {maxd:e} (NaN in out: {})",
                        o.iter().any(|v| v.is_nan())
                    );
                }
                consec += 1;
            }
        }
        prev = Some(o.clone());
        match &first {
            None => first = Some(o),
            Some(f) => {
                let d = f
                    .iter()
                    .zip(&o)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                if d > 0 {
                    bad += 1;
                    worst = worst.max(d);
                }
            }
        }
    }
    println!(
        "  nfb={n_full_blocks} batch={batch}: {bad}/{} repeats differ from the first (worst {worst} elements), {consec} differ from the previous run, partials differ in {part_diff}",
        runs - 1
    );
    bad == 0 && consec == 0
}
