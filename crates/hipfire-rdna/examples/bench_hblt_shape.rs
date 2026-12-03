// SPDX-License-Identifier: Apache-2.0
//! One hipBLASLt GEMM shape, f16 or bf16 inputs, f32 or 16-bit output.
//!
//!     bench_hblt_shape <m> <k> <n> [f16|bf16] [f32|half]
use hip_bridge::{HipDataType, HipblasLt};
use hipfire_rdna::Gpu;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let p = |i: usize| a[i].parse::<usize>().unwrap();
    let (m, k, n) = (p(0), p(1), p(2));
    let ab = if a.get(3).map(String::as_str) == Some("bf16") {
        HipDataType::Bf16
    } else {
        HipDataType::F16
    };
    let d = if a.get(4).map(String::as_str) == Some("half") {
        ab
    } else {
        HipDataType::F32
    };
    let gpu = Gpu::init().unwrap();
    let lt = HipblasLt::load().expect("hipblaslt");
    let w = gpu.hip.malloc(m * k * 2).unwrap();
    let x = gpu.hip.malloc(n * k * 2).unwrap();
    let y = gpu.hip.malloc(n * m * 4).unwrap();
    gpu.hip.memcpy_htod(&w, &vec![0x3cu8; m * k * 2]).unwrap();
    gpu.hip.memcpy_htod(&x, &vec![0x3cu8; n * k * 2]).unwrap();
    for n in [n, n - 100, n - 37] {
        let run = || unsafe {
            lt.matmul(
                true,
                false,
                m,
                n,
                k,
                w.as_ptr(),
                k,
                x.as_ptr(),
                k,
                ab,
                y.as_ptr(),
                m,
                d,
                false,
                std::ptr::null_mut(),
            )
            .unwrap()
        };
        let t0 = Instant::now();
        run();
        gpu.hip.device_synchronize().unwrap();
        let first = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        for _ in 0..20 {
            run();
        }
        gpu.hip.device_synchronize().unwrap();
        let dt = t0.elapsed().as_secs_f64() / 20.0;
        println!(
            "m{m} k{k} n{n} {ab:?}->{d:?}: first {:.1} ms, steady {:.3} ms, {:.1} TFLOPS",
            first * 1e3,
            dt * 1e3,
            2.0 * (m * n * k) as f64 / dt / 1e12
        );
    }
}
