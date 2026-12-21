// SPDX-License-Identifier: Apache-2.0
//! Time every hipBLASLt heuristic candidate for bf16 `Y[N,M] = X[N,K] W[M,K]^T`
//! (bf16 product, rows padded by 64 as the bf16 route stores them).
//!
//!     bench_hblt_candidates <m> <k> <n> [<m> <k> <n> ...]
use hip_bridge::{HipDataType, HipblasLt};
use hipfire_rdna::Gpu;

fn main() {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let gpu = Gpu::init().unwrap();
    let lt = HipblasLt::load().expect("hipblaslt");
    for s in a.chunks(3) {
        let (m, k, n) = (s[0], s[1], s[2]);
        let l = k + std::env::var("XPAD").map_or(64, |s| s.parse().unwrap());
        let w = gpu.hip.malloc(m * l * 2).unwrap();
        let x = gpu.hip.malloc(n * l * 2).unwrap();
        let y = gpu.hip.malloc(n * m * 2).unwrap();
        // Random bf16 in +-[0.5, 2): constant operands barely switch the
        // multipliers and run at clocks real data does not get.
        let fill = |len: usize, seed: u64| -> Vec<u8> {
            let mut r = seed;
            (0..len)
                .flat_map(|_| {
                    r ^= r << 13;
                    r ^= r >> 7;
                    r ^= r << 17;
                    let v = 0x3f00u16 | (r as u16 & 0x80ff);
                    v.to_le_bytes()
                })
                .collect()
        };
        if std::env::var("CONST").is_ok() {
            gpu.hip.memcpy_htod(&w, &vec![0x3cu8; m * l * 2]).unwrap();
            gpu.hip.memcpy_htod(&x, &vec![0x3cu8; n * l * 2]).unwrap();
        } else {
            gpu.hip.memcpy_htod(&w, &fill(m * l, 1)).unwrap();
            gpu.hip.memcpy_htod(&x, &fill(n * l, 2)).unwrap();
        }
        let bf = HipDataType::Bf16;
        let times = unsafe {
            lt.tune(
                true,
                false,
                m,
                n,
                k,
                w.as_ptr(),
                l,
                x.as_ptr(),
                l,
                bf,
                y.as_ptr(),
                m,
                bf,
                false,
                std::ptr::null_mut(),
                10,
                || gpu.hip.device_synchronize().unwrap(),
            )
            .unwrap()
        };
        let tf = |ms: f64| 2.0 * (m * n * k) as f64 / ms / 1e9;
        println!("m={m} k={k} n={n}");
        for (i, ms) in times {
            println!("  cand {i:2}: {ms:7.3} ms  {:5.1} TFLOPS", tf(ms));
        }
        for b in [w, x, y] {
            gpu.hip.free(b).unwrap();
        }
    }
}
