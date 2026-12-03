// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

// Single-query attention over gathered slots, split across workgroups.
//
// attention_cold_slots runs ONE wave per query head over every slot: qwen4_exp's
// QSA decode attends ~2K selected slots per layer that way, 24 waves on a GPU
// with 80 SIMDs, ~750 us a call. Here each (head, slice) wave folds a slice of
// the slots into a partial online softmax (max, denominator, unnormalized
// output) and a merge kernel combines the slices per head.
//
// K, V: slot-major f32, head-major over KV heads ([n_kv][n_slots][256], the
// qsa_gather_kv* layout). Q, OUT: [n_heads][256]. GQA via n_heads / n_kv.
//
//   split:  grid [n_heads, n_split], block 32; partials [n_heads][n_split][258]
//   merge:  grid [n_heads], block 256

#include <hip/hip_runtime.h>

#define ASK_HD 256
#define ASK_CPL 8

__launch_bounds__(32)
extern "C" __global__ void attention_slots_split(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ part,
    int n_heads, int n_kv_heads, int n_slots, int per_split, float scale
) {
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int lane = threadIdx.x;
    const int kv = h / (n_heads / n_kv_heads);
    const int s0 = sp * per_split;
    const int s1 = min(s0 + per_split, n_slots);
    float q[ASK_CPL], o[ASK_CPL];
    #pragma unroll
    for (int i = 0; i < ASK_CPL; ++i) {
        q[i] = Q[(long long)h * ASK_HD + lane * ASK_CPL + i] * scale;
        o[i] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    const float* kb = K + (long long)kv * n_slots * ASK_HD + lane * ASK_CPL;
    const float* vb = V + (long long)kv * n_slots * ASK_HD + lane * ASK_CPL;
    for (int s = s0; s < s1; ++s) {
        const float4 ka = *(const float4*)(kb + (long long)s * ASK_HD);
        const float4 kc = *(const float4*)(kb + (long long)s * ASK_HD + 4);
        float d = q[0] * ka.x + q[1] * ka.y + q[2] * ka.z + q[3] * ka.w
                + q[4] * kc.x + q[5] * kc.y + q[6] * kc.z + q[7] * kc.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) d += __shfl_xor(d, off);
        const float m_new = fmaxf(m, d);
        const float a = expf(m - m_new);
        const float p = expf(d - m_new);
        l = l * a + p;
        const float4 va = *(const float4*)(vb + (long long)s * ASK_HD);
        const float4 vc = *(const float4*)(vb + (long long)s * ASK_HD + 4);
        o[0] = o[0] * a + p * va.x; o[1] = o[1] * a + p * va.y;
        o[2] = o[2] * a + p * va.z; o[3] = o[3] * a + p * va.w;
        o[4] = o[4] * a + p * vc.x; o[5] = o[5] * a + p * vc.y;
        o[6] = o[6] * a + p * vc.z; o[7] = o[7] * a + p * vc.w;
        m = m_new;
    }
    float* pp = part + ((long long)h * gridDim.y + sp) * (ASK_HD + 2);
    #pragma unroll
    for (int i = 0; i < ASK_CPL; ++i) pp[lane * ASK_CPL + i] = o[i];
    if (lane == 0) { pp[ASK_HD] = m; pp[ASK_HD + 1] = l; }
}

__launch_bounds__(256)
extern "C" __global__ void attention_slots_merge(
    const float* __restrict__ part,
    float* __restrict__ OUT,
    int n_split
) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const float* ph = part + (long long)h * n_split * (ASK_HD + 2);
    float M = -INFINITY;
    for (int sp = 0; sp < n_split; ++sp) M = fmaxf(M, ph[sp * (ASK_HD + 2) + ASK_HD]);
    float L = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < n_split; ++sp) {
        const float* p = ph + sp * (ASK_HD + 2);
        const float mi = p[ASK_HD];
        if (mi == -INFINITY) continue;   // an empty slice
        const float w = expf(mi - M);
        L += p[ASK_HD + 1] * w;
        acc += p[d] * w;
    }
    OUT[(long long)h * ASK_HD + d] = L > 0.0f ? acc / L : 0.0f;
}
