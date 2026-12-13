// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

// Row-batched PLE tail for qwen4_exp's batched prefill: the per-token
// ple_stream_gate and ple_dilated_conv_silu over `rows` rows in one launch each.
// The prefill ran the tail once per row (~7 launches a row, ~32K launches for a
// 4.5K-token prompt) because the dilated conv carries a ring of past inputs; but
// every tap of a chunk row is either an input of the same chunk (already known)
// or a ring entry from before the chunk, so the chunk's outputs are parallel and
// only the ring update has to wait for them (ple_conv_ring_advance_rows).
//
// Layouts: per row, streams are [hc, hidden] (= width channels); the ring is
// [channels, state_len], oldest first, state_len = (kernel - 1) * dilation.

#include <hip/hip_runtime.h>

#define PR_THREADS 256
#define PR_MAX_KERNEL 8

// grid [hc, rows], block 256. key/query/out: [rows][hc][hidden]; value: [rows][hidden].
__launch_bounds__(PR_THREADS)
extern "C" __global__ void ple_stream_gate_rows(
    const float* __restrict__ key, const float* __restrict__ query,
    const float* __restrict__ value, float* __restrict__ out,
    int hidden, int hc, float inv_sqrt_hidden
) {
    const int s = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const long long base = ((long long)r * hc + s) * hidden;
    const float* v = value + (long long)r * hidden;
    __shared__ float red[PR_THREADS];
    float acc = 0.0f;
    for (int d = tid; d < hidden; d += PR_THREADS) acc += key[base + d] * query[base + d];
    red[tid] = acc;
    __syncthreads();
    for (int w = PR_THREADS / 2; w > 0; w >>= 1) {
        if (tid < w) red[tid] += red[tid + w];
        __syncthreads();
    }
    __shared__ float s_gate;
    if (tid == 0) {
        const float d = red[0] * inv_sqrt_hidden;
        const float g = copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d);
        s_gate = 1.0f / (1.0f + __expf(-g));
    }
    __syncthreads();
    const float gate = s_gate;
    for (int d = tid; d < hidden; d += PR_THREADS) out[base + d] = gate * v[d];
}

// grid [ceil(channels/256), rows]. Reads the ring as it stood BEFORE the chunk.
__launch_bounds__(PR_THREADS)
extern "C" __global__ void ple_dilated_conv_silu_rows(
    const float* __restrict__ state, const float* __restrict__ x,
    const float* __restrict__ weight, float* __restrict__ out,
    int channels, int state_len, int kernel, int dilation
) {
    const int c = blockIdx.x * PR_THREADS + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= channels || kernel > PR_MAX_KERNEL) return;
    const float* st = state + (long long)c * state_len;
    const float* w = weight + (long long)c * kernel;
    float acc = 0.0f;
    for (int k = 0; k < kernel; ++k) {
        const int back = (kernel - 1 - k) * dilation;
        const int src = t - back;
        const float v = src >= 0 ? x[(long long)src * channels + c] : st[state_len + src];
        acc = fmaf(w[k], v, acc);
    }
    out[(long long)t * channels + c] = acc / (1.0f + __expf(-acc));
}

// grid [ceil(channels/256)]. After the chunk: the ring keeps the last state_len
// inputs of (old ring ++ the chunk's rows).
__launch_bounds__(PR_THREADS)
extern "C" __global__ void ple_conv_ring_advance_rows(
    float* __restrict__ state, const float* __restrict__ x,
    int channels, int state_len, int rows
) {
    const int c = blockIdx.x * PR_THREADS + threadIdx.x;
    if (c >= channels) return;
    float* st = state + (long long)c * state_len;
    if (rows >= state_len) {
        for (int i = 0; i < state_len; ++i)
            st[i] = x[(long long)(rows - state_len + i) * channels + c];
        return;
    }
    // Shift the old ring left by `rows` (ascending: never overwrites an unread
    // source), then append the chunk.
    for (int i = 0; i < state_len - rows; ++i) st[i] = st[i + rows];
    for (int i = 0; i < rows; ++i) st[state_len - rows + i] = x[(long long)i * channels + c];
}

// grid [ceil(channels/256), rows]. Slot t of `snaps` = the ring after row t
// (what ple_conv_ring_advance_rows leaves with rows = t + 1), laid out like
// the ring: a verify's per-row rollback points in one launch. Reads the ring
// BEFORE it advances.
__launch_bounds__(PR_THREADS)
extern "C" __global__ void ple_conv_ring_snapshots_rows(
    const float* __restrict__ state, const float* __restrict__ x,
    float* __restrict__ snaps, int channels, int state_len
) {
    const int c = blockIdx.x * PR_THREADS + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= channels) return;
    const float* st = state + (long long)c * state_len;
    float* o = snaps + ((long long)t * channels + c) * state_len;
    for (int i = 0; i < state_len; ++i) {
        const int j = i + t + 1; // index into (old ring ++ the chunk's rows)
        o[i] = j < state_len ? st[j] : x[(long long)(j - state_len) * channels + c];
    }
}
