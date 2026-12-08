// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! One Oq8G256 entry in an Oq4G256 slot launch (`gemv_oq4_grouped_slots_id8`,
//! the shared expert's `down` folded at 8 bits): every slot must equal what
//! its own format's slot kernel writes, bit for bit, at the two shapes the
//! x-stationary kernels cover.
//!
//!   cargo run --release -p hipfire-rdna --example parity_oq4_slots_id8
use hipfire_rdna::{Gpu, GpuTensor, SlotWeights};

fn main() {
    let mut gpu = Gpu::init().unwrap();
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    for (m, k) in [(2048usize, 512usize), (1024, 2048)] {
        let (ne, rows) = (6usize, 3usize);
        let ng = m * (k / 256);
        let mut mk = |bytes: usize| -> Vec<u8> {
            let mut b: Vec<u8> = (0..bytes).map(|_| rnd() as u8).collect();
            for g in 0..ng {
                let s = 0.001 + (rnd() % 100) as f32 * 1e-4;
                b[bytes - ng * 4 + g * 4..][..4].copy_from_slice(&s.to_le_bytes());
            }
            b
        };
        // Entries 0..ne are Oq4G256, entry ne is Oq8G256.
        let mut pool: Vec<GpuTensor> = (0..ne)
            .map(|_| {
                let b = mk(m * k / 2 + ng * 4);
                gpu.upload_raw(&b, &[b.len()]).unwrap()
            })
            .collect();
        let b8 = mk(m * k + ng * 4);
        pool.push(gpu.upload_raw(&b8, &[b8.len()]).unwrap());
        let ptrs: Vec<u8> = pool
            .iter()
            .flat_map(|t| (t.buf.as_ptr() as u64).to_le_bytes())
            .collect();
        let table = gpu.upload_raw(&ptrs, &[ptrs.len()]).unwrap();
        // Each row: the 8-bit entry first (the fold's slot 0), then two routed.
        let kk = 3usize;
        let idv: Vec<i32> = (0..rows)
            .flat_map(|r| [ne as i32, (r % ne) as i32, ((r + 3) % ne) as i32])
            .collect();
        let up_ids = |g: &mut Gpu, v: &[i32]| {
            let b: Vec<u8> = v.iter().flat_map(|i| i.to_le_bytes()).collect();
            g.upload_raw(&b, &[b.len()]).unwrap()
        };
        let ids = up_ids(&mut gpu, &idv);
        let slots = rows * kk;
        // `down` reads one x row per slot.
        let xv: Vec<f32> = (0..slots * k)
            .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let x = gpu.upload_f32(&xv, &[slots * k]).unwrap();
        let zero = vec![0.0f32; slots * m];
        let ys: Vec<GpuTensor> = (0..3)
            .map(|_| gpu.upload_f32(&zero, &[slots * m]).unwrap())
            .collect();
        let w = |ids| SlotWeights::Table {
            table: &table,
            ids,
            n_slots: slots,
            x_group: 1,
        };
        gpu.gemv_oq4_grouped_slots_id8(w(&ids), &x, k, &ys[0], m, k, 256, Some(ne))
            .unwrap();
        // References: every slot through the 4-bit kernel (the 8-bit entry's
        // slots are then garbage, and ignored), and through the 8-bit one.
        gpu.gemv_oq4_grouped_slots(w(&ids), &x, k, &ys[1], m, k, 256)
            .unwrap();
        // Only entry ne is long enough to read as Oq8; point every slot at it.
        let ids8 = up_ids(&mut gpu, &vec![ne as i32; slots]);
        gpu.gemv_oq8_grouped_slots(w(&ids8), &x, k, &ys[2], m, k, 256)
            .unwrap();
        let got = gpu.download_f32(&ys[0]).unwrap();
        let r4 = gpu.download_f32(&ys[1]).unwrap();
        let r8 = gpu.download_f32(&ys[2]).unwrap();
        let mut bad = 0usize;
        for s in 0..slots {
            let want = if idv[s] == ne as i32 { &r8 } else { &r4 };
            let (a, b) = (&got[s * m..(s + 1) * m], &want[s * m..(s + 1) * m]);
            assert!(a.iter().any(|v| *v != 0.0), "slot {s} wrote nothing");
            bad += a
                .iter()
                .zip(b)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
        }
        println!("down {m}x{k}: {slots} slots, {bad} mismatching elements");
        assert_eq!(bad, 0);
    }
    println!("PASS");
}
