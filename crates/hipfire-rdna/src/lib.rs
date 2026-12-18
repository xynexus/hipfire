// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! hipfire-rdna: Kernel compilation, caching, and dispatch for RDNA GPUs.

pub mod arch_caps;
mod compiler;
/// Kernels hipcc-compiled in this process. A benchmark that sees a non-zero
/// count is timing compilation as well as the model — see the constant's doc.
pub use compiler::jit_compiles;
mod dispatch;
pub mod feature_flags;
pub mod gdn_chunk;
pub mod generic_warn;
pub mod gtt_share;
#[cfg(test)]
mod kernel_arity;
pub mod kernel_trace;
mod kernels;
pub mod pool;
pub mod profile;
pub mod profile_rocprof;
pub mod profiler;

pub use compiler::KernelCompiler;
pub use dispatch::lmhead_twostage;
pub use dispatch::{
    gen_fwht_signs, q8hfq_row_stride, ActivationCapture, DType, Gpu, GpuTensor, OpusNpuIoLayout,
    OwnedTensor, LLOYD_MQ4_GROUP_BYTES, MMQ_CURRENT_LAYER, OQ_OVERLAY_SLACK,
};
pub use dispatch::{
    moe_tile_rows, moe_tile_rows_gu, moe_tm_bytes, moe_tm_dn_bytes, wide_prefill_route, HostTap,
    MoeTileWeights, SlotWeights, MOE_TM_DN_ROWS, MOE_TM_ROWS, WIDE_PREFILL_CHUNK,
};
pub use feature_flags::FeatureFlags;
pub use gtt_share::{ImportedTensor, SharedGttBuffer};
pub use kernels::GEMV_SRC;
// Re-export the result/error types of `Gpu`'s public methods so downstream
// crates (e.g. hipfire-train) can name them without depending on hip-bridge.
pub use hip_bridge::{HipError, HipResult};

/// Physical row tile used by the grouped-MoE scatter and GEMM kernels.
///
/// Routing planners and higher-level dispatch must use this value when they
/// allocate padded expert buckets and tile-id tables. Keep the kernel contract
/// in the lowest shared layer so model families cannot redeclare it differently.
pub const GROUPED_MOE_BLOCK_ROWS: usize = 16;
