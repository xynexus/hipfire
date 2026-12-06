// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// FP CONTRACTION IS PINNED. HIP defaults to -ffp-contract=fast, which lets the
// compiler fuse `x += y*z` ACROSS statements wherever scheduling suits it. The
// pairwise reduction below creates many such sites, and the choice came out
// differently in the routed kernel than in the linear one running
// character-identical source -- 1713/3072 byte-exact on the f16 trio, diverging
// on the FIRST token, uniformly across every row, head and column. These
// kernels are required to agree bit-for-bit, so the contraction cannot be left
// to the scheduler.
#pragma clang fp contract(on)

#define HD 128
#define TILE_ROWS 4

extern "C" __launch_bounds__(32, 8)
__global__ void gated_delta_net_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ state,
    float* __restrict__ output,
    int n_tokens,
    int n_heads,
    int head_dim,
    // Per-token CHECKPOINT TAPE for spec-decode rollback. When non-null, each
    // token's rank-1 update S <- alpha*S + k (x) delta is recorded as its three
    // factors instead of the 3 MB state it produces (n = n_tokens):
    //     delta  tape[(t*n_heads + h)*HD + row]
    //     k      tape[n*n_heads*HD + (t*n_heads + h)*HD + col]
    //     alpha  tape[2*n*n_heads*HD + t*n_heads + h]
    // `gated_delta_net_f32_ckpt_restore` (below) replays them elementwise from the
    // pre-call state with the same expression under the same fp-contract pragma,
    // so the restored state is bit-identical to what this kernel left after
    // token t. Writing whole per-token states cost 1.15 GB per DFlash cycle on
    // Qwen3.8-27B (48 layers x 8 tokens x 3 MB), ~6 ms of a ~100 ms cycle.
    //
    // Null (the default for every non-spec caller) costs one predicated branch
    // per token and writes nothing. The writes sit OUTSIDE the replicated
    // "identical f32 GDN step" block below, so the bit-for-bit contract with
    // gated_delta_net_f32_tree.hip and _routed_batch_seq.hip is untouched.
    float* __restrict__ ckpt_tape
) {
    const int h = blockIdx.x;
    const int tile = blockIdx.y;  // which row tile (0..HD/TILE_ROWS-1)
    if (h >= n_heads) return;
    const int tid = threadIdx.x;
    // 8-LANE ROW GROUPS. The wave is 4 groups of 8 lanes: group `g` owns row
    // `row_start+g`, lane-in-group `l` owns columns [16l, 16l+16). The previous
    // layout gave each lane 4 columns of ONE row and walked the 4 rows serially,
    // so every row paid two 32-lane tree reductions (5 shuffle steps each plus a
    // broadcast) back to back -- 40+ shuffles per token on the critical path.
    // Ablating just those reductions cut t=24 by 45%, making them the single
    // largest per-token term.
    //
    // ⚠️ THIS BLOCK IS REPLICATED VERBATIM in gated_delta_net.hip,
    // gated_delta_net_f32_tree.hip and gated_delta_net_f32_routed_batch_seq.hip.
    // The three MUST agree bit-for-bit -- tree replay reproduces the linear path,
    // and a mismatch commits a state sequential decode never reaches, collapsing
    // spec-decode acceptance. Change all three together and re-run
    // examples/test_gated_delta_net_tree_f32.
    const int g = tid >> 3;
    const int l = tid & 7;
    const int col = l * 16;
    const int row_in_tile = g;
    const int stride = n_heads * HD;
    const int row_start = tile * TILE_ROWS;

    // Tile of S in LDS: TILE_ROWS × 128 floats = 4KB
    __shared__ float S_tile[TILE_ROWS * HD];

    // Load tile from global → LDS
    float* S_global = state + h * HD * HD + row_start * HD;
    for (int i = tid; i < TILE_ROWS * HD; i += 32)
        S_tile[i] = S_global[i];

    for (int t = 0; t < n_tokens; t++) {
        const float* q_t = q + t * stride + h * HD;
        const float* k_t = k + t * stride + h * HD;
        const float* v_t = v + t * stride + h * HD;
        float alpha = expf(gate[t * n_heads + h]);
        float beta_v = beta[t * n_heads + h];


        // --- identical f32 GDN step: see the lane-group note above ---
        float sreg[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) sreg[i] = S_tile[row_in_tile * HD + col + i];

        float kk[16], qq[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) { kk[i] = k_t[col + i]; qq[i] = q_t[col + i]; }

        // PAIRWISE, not sequential. A flat `kv += sreg[i]*kk[i]` chain over 16
        // terms is measurably less accurate than the layout it replaced (which
        // summed 4 per lane then reduced across 32 lanes as a tree): it took the
        // f64-reference state error 3.00e-7 -> 3.41e-7, and that was enough to
        // move spec-decode acceptance (tau 6.917 -> 6.308 on one prompt, 2.414
        // -> 1.857 on another). Tree-summing the 16 restores the old depth.
        float part[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) part[i] = sreg[i] * kk[i];
        #pragma unroll
        for (int w = 8; w > 0; w >>= 1)
            #pragma unroll
            for (int i = 0; i < w; i++) part[i] += part[i + w];
        float kv = part[0];
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) kv += __shfl_down(kv, o, 8);
        kv = __shfl(kv, 0, 8);

        const int row = row_start + row_in_tile;
        const float delta = (v_t[row] - alpha * kv) * beta_v;

        #pragma unroll
        for (int i = 0; i < 16; i++) sreg[i] = alpha * sreg[i] + kk[i] * delta;
        #pragma unroll
        for (int i = 0; i < 16; i++) part[i] = sreg[i] * qq[i];
        #pragma unroll
        for (int w = 8; w > 0; w >>= 1)
            #pragma unroll
            for (int i = 0; i < w; i++) part[i] += part[i + w];
        float out_v = part[0];
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) out_v += __shfl_down(out_v, o, 8);

        #pragma unroll
        for (int i = 0; i < 16; i++) S_tile[row_in_tile * HD + col + i] = sreg[i];

        // One lane per group stores its own row; the 4 rows are contiguous, so
        // this is a single coalesced segment instead of four single-lane
        // 4-byte scattered writes.
        if (l == 0)
            output[t * stride + h * HD + row] = out_v;
        // --- end identical step ---

        // Checkpoint tape for token t (layout above). delta is per row and
        // uniform across a row group's 8 lanes; k and alpha are per head, so only
        // tile 0 records them.
        if (ckpt_tape != nullptr) {
            const size_t nh = (size_t)n_tokens * n_heads * HD;
            const size_t th = (size_t)t * n_heads + h;
            if (l == 0) ckpt_tape[th * HD + row] = delta;
            if (tile == 0 && g == 0) {
                #pragma unroll
                for (int i = 0; i < 16; i++) ckpt_tape[nh + th * HD + col + i] = kk[i];
            }
            if (tile == 0 && tid == 0) ckpt_tape[2 * nh + th] = alpha;
        }
    }

    // Store tile back
    for (int i = tid; i < TILE_ROWS * HD; i += 32)
        S_global[i] = S_tile[i];
}

// Rebuild the DeltaNet state after `steps` tokens of a checkpointed
// `gated_delta_net_f32` call from the pre-call state `S0` and its tape. Same
// update expression as the recurrence (`alpha * s + kk * delta`) under this
// file's fp-contract pragma: bit-identical to the state that call reached after
// token steps-1 (examples/test_gdn_ckpt_tape checks it).
extern "C" __launch_bounds__(256) __global__ void gated_delta_net_f32_ckpt_restore(
    const float* __restrict__ S0,
    float* __restrict__ S,
    const float* __restrict__ tape,
    int n_tokens,
    int n_heads,
    int steps
) {
    // Four columns a thread, 16-byte loads and stores (was one scalar element a
    // thread at ~120 GB/s). Same per-element expression: bit-identical.
    const int idx = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (idx >= n_heads * HD * HD) return;
    const int h = idx / (HD * HD);
    const int row = (idx / HD) % HD;
    const int col = idx % HD;
    const size_t nh = (size_t)n_tokens * n_heads * HD;
    float4 s = *(const float4*)(S0 + idx);
    for (int t = 0; t < steps; t++) {
        const size_t th = (size_t)t * n_heads + h;
        const float alpha = tape[2 * nh + th];
        const float4 kk = *(const float4*)(tape + nh + th * HD + col);
        const float delta = tape[th * HD + row];
        s.x = alpha * s.x + kk.x * delta;
        s.y = alpha * s.y + kk.y * delta;
        s.z = alpha * s.z + kk.z * delta;
        s.w = alpha * s.w + kk.w * delta;
    }
    *(float4*)(S + idx) = s;
}

// One-token decode step of gated_delta_net_f32 (no checkpoint tape). The
// general kernel stages each 4-row S tile through LDS in a one-wave
// workgroup and loads q/k only after it: ~49 us a layer for 6.3 MB of state
// traffic. Here each thread owns 16 columns of one row in registers, loaded
// and stored as float4, with q/k/v issued alongside, 32 rows per 256-thread
// workgroup. Same arithmetic in the same order: bit-identical.
// Grid: [n_heads, HD / 32]. Block: [256].
extern "C" __launch_bounds__(256) __global__ void gated_delta_net_f32_decode(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ state,
    float* __restrict__ output,
    int n_heads
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int l = tid & 7;
    const int col = l * 16;
    const int row = blockIdx.y * 32 + (tid >> 3);
    float4* S = (float4*)(state + ((long long)h * HD + row) * HD + col);
    const float4* q4 = (const float4*)(q + h * HD + col);
    const float4* k4 = (const float4*)(k + h * HD + col);
    float sreg[16], kk[16], qq[16];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 s4 = S[j], a4 = k4[j], b4 = q4[j];
        sreg[4 * j] = s4.x; sreg[4 * j + 1] = s4.y; sreg[4 * j + 2] = s4.z; sreg[4 * j + 3] = s4.w;
        kk[4 * j] = a4.x; kk[4 * j + 1] = a4.y; kk[4 * j + 2] = a4.z; kk[4 * j + 3] = a4.w;
        qq[4 * j] = b4.x; qq[4 * j + 1] = b4.y; qq[4 * j + 2] = b4.z; qq[4 * j + 3] = b4.w;
    }
    const float vr = v[h * HD + row];
    const float alpha = expf(gate[h]);
    const float beta_v = beta[h];

    float part[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) part[i] = sreg[i] * kk[i];
    #pragma unroll
    for (int w = 8; w > 0; w >>= 1)
        #pragma unroll
        for (int i = 0; i < w; i++) part[i] += part[i + w];
    float kv = part[0];
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) kv += __shfl_down(kv, o, 8);
    kv = __shfl(kv, 0, 8);

    const float delta = (vr - alpha * kv) * beta_v;
    #pragma unroll
    for (int i = 0; i < 16; i++) sreg[i] = alpha * sreg[i] + kk[i] * delta;
    #pragma unroll
    for (int i = 0; i < 16; i++) part[i] = sreg[i] * qq[i];
    #pragma unroll
    for (int w = 8; w > 0; w >>= 1)
        #pragma unroll
        for (int i = 0; i < w; i++) part[i] += part[i + w];
    float out_v = part[0];
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) out_v += __shfl_down(out_v, o, 8);

    #pragma unroll
    for (int j = 0; j < 4; ++j)
        S[j] = make_float4(sreg[4 * j], sreg[4 * j + 1], sreg[4 * j + 2], sreg[4 * j + 3]);
    if (l == 0) output[h * HD + row] = out_v;
}

// Multi-token twin of gated_delta_net_f32_decode, with the checkpoint tape of
// gated_delta_net_f32: S stays in registers across all n_tokens (one load and
// one store of the state per call) and the NEXT token's q/k/v/gate/beta are in
// flight while this token's step runs. The general kernel stages each 4-row
// tile through LDS in a one-wave workgroup and issues every token's operand
// loads after the previous step: ~59 us a layer for an 8-token DFlash verify on
// Qwen3.8-27B, latency on the token chain rather than traffic. Same per-token
// arithmetic in the same order as the decode kernel (itself bit-identical to
// the general one), so the outputs, final state and tape match bit for bit.
// Grid: [n_heads, HD / 32]. Block: [256].
extern "C" __launch_bounds__(256) __global__ void gated_delta_net_f32_rows(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ state,
    float* __restrict__ output,
    int n_tokens,
    int n_heads,
    float* __restrict__ ckpt_tape,
    float* __restrict__ out_state
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int l = tid & 7;
    const int col = l * 16;
    const int row = blockIdx.y * 32 + (tid >> 3);
    const int stride = n_heads * HD;
    const long long soff = ((long long)h * HD + row) * HD + col;
    float4* S = (float4*)(state + soff);
    float sreg[16], kk[16], qq[16], kn[16], qn[16];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 s4 = S[j];
        sreg[4 * j] = s4.x; sreg[4 * j + 1] = s4.y; sreg[4 * j + 2] = s4.z; sreg[4 * j + 3] = s4.w;
    }

    auto load_tok = [&](int t, float* kd, float* qd) {
        const float4* k4 = (const float4*)(k + (long long)t * stride + h * HD + col);
        const float4* q4 = (const float4*)(q + (long long)t * stride + h * HD + col);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 a4 = k4[j], b4 = q4[j];
            kd[4 * j] = a4.x; kd[4 * j + 1] = a4.y; kd[4 * j + 2] = a4.z; kd[4 * j + 3] = a4.w;
            qd[4 * j] = b4.x; qd[4 * j + 1] = b4.y; qd[4 * j + 2] = b4.z; qd[4 * j + 3] = b4.w;
        }
    };
    load_tok(0, kk, qq);
    float vr = v[h * HD + row], gt = gate[h], bt = beta[h];
    const size_t nh = (size_t)n_tokens * n_heads * HD;

    for (int t = 0; t < n_tokens; ++t) {
        float vr_n = 0.0f, gt_n = 0.0f, bt_n = 0.0f;
        if (t + 1 < n_tokens) {
            load_tok(t + 1, kn, qn);
            vr_n = v[(long long)(t + 1) * stride + h * HD + row];
            gt_n = gate[(t + 1) * n_heads + h];
            bt_n = beta[(t + 1) * n_heads + h];
        }
        const float alpha = expf(gt);
        const float beta_v = bt;

        float part[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) part[i] = sreg[i] * kk[i];
        #pragma unroll
        for (int w = 8; w > 0; w >>= 1)
            #pragma unroll
            for (int i = 0; i < w; i++) part[i] += part[i + w];
        float kv = part[0];
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) kv += __shfl_down(kv, o, 8);
        kv = __shfl(kv, 0, 8);

        const float delta = (vr - alpha * kv) * beta_v;
        #pragma unroll
        for (int i = 0; i < 16; i++) sreg[i] = alpha * sreg[i] + kk[i] * delta;
        #pragma unroll
        for (int i = 0; i < 16; i++) part[i] = sreg[i] * qq[i];
        #pragma unroll
        for (int w = 8; w > 0; w >>= 1)
            #pragma unroll
            for (int i = 0; i < w; i++) part[i] += part[i + w];
        float out_v = part[0];
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) out_v += __shfl_down(out_v, o, 8);
        if (l == 0) output[(long long)t * stride + h * HD + row] = out_v;

        if (ckpt_tape != nullptr) {
            const size_t th = (size_t)t * n_heads + h;
            if (l == 0) ckpt_tape[th * HD + row] = delta;
            if (blockIdx.y == 0 && (tid >> 3) == 0) {
                #pragma unroll
                for (int i = 0; i < 16; i++) ckpt_tape[nh + th * HD + col + i] = kk[i];
            }
            if (blockIdx.y == 0 && tid == 0) ckpt_tape[2 * nh + th] = alpha;
        }
        #pragma unroll
        for (int i = 0; i < 16; i++) { kk[i] = kn[i]; qq[i] = qn[i]; }
        vr = vr_n; gt = gt_n; bt = bt_n;
    }
    // `out_state` (optional): the advanced state goes there and `state` keeps
    // the pre-call state a tape rollback replays from -- a buffer swap instead
    // of a 3 MB copy per layer.
    float4* So = out_state != nullptr ? (float4*)(out_state + soff) : S;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        So[j] = make_float4(sreg[4 * j], sreg[4 * j + 1], sreg[4 * j + 2], sreg[4 * j + 3]);
}
