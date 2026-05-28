#include "attention_kernels.cuh"
#include <cfloat>
#include <cmath>

// ─── Online-softmax attention kernel ─────────────────────────────────────────
//
// Implements the two-pass online softmax trick from:
//   Milakov & Gimelshein, "Online normalizer calculation for softmax", 2018
//   https://arxiv.org/abs/1805.02867
//
// Grid:  one block per query row i
// Block: one warp (32 threads)
//
// The warp maintains a running (m, l, acc) tuple:
//   m   — running maximum of scores seen so far
//   l   — running normalizer (sum of exp(score - m))
//   acc — running weighted-value accumulator
//
// On each new score s_j:
//   m_new = max(m, s_j)
//   l_new = l * exp(m - m_new) + exp(s_j - m_new)
//   acc   = acc * exp(m - m_new) + exp(s_j - m_new) * V[j]
//
// This avoids storing the full score row and is numerically stable.
// Single pass over K and V — cache-friendly for long sequences.

__global__ void softmax_attention_kernel(
    const float* __restrict__ Q,   // [seq_len × head_dim]
    const float* __restrict__ K,   // [seq_len × head_dim]
    const float* __restrict__ V,   // [seq_len]
    float* __restrict__ O,         // [seq_len]
    int seq_len, int head_dim,
    float inv_sqrt_d)              // 1.0f / sqrtf(head_dim)
{
    const int i    = blockIdx.x;
    const int lane = threadIdx.x;
    const int D    = head_dim;

    const float* qi = Q + i * D;

    // Each warp lane maintains its own (m, l, acc) for its slice of j
    float m_local   = -FLT_MAX;
    float l_local   =  0.0f;
    float acc_local =  0.0f;

    // ── Single pass over sequence positions j ────────────────────────────────
    for (int j = 0; j < seq_len; j++) {
        const float* kj = K + j * D;

        // Compute dot(Q[i], K[j]) / sqrt(d)  — lane covers its d-slice
        float dot = 0.0f;
        for (int d = lane; d < D; d += 32) {
            dot += qi[d] * kj[d];
        }
        // Sum across warp → broadcast to all lanes via shuffle
        dot = warp_reduce_sum(dot);
        dot *= inv_sqrt_d;
        // Lane 0 now holds the full dot product; broadcast it
        dot = __shfl_sync(FULL_MASK, dot, 0);

        // ── Online softmax update (every lane does this identically) ─────────
        // Only lane 0 needs to do the update; others are idle here.
        // We keep all lanes in sync to avoid divergence.
        if (lane == 0) {
            float m_new = fmaxf(m_local, dot);
            float exp_old = expf(m_local - m_new);   // rescale factor for old
            float exp_new = expf(dot     - m_new);   // weight for new score

            acc_local = acc_local * exp_old + exp_new * V[j];
            l_local   = l_local   * exp_old + exp_new;
            m_local   = m_new;
        }
    }

    // ── Write output ─────────────────────────────────────────────────────────
    if (lane == 0) {
        O[i] = (l_local > 0.0f) ? acc_local / l_local : 0.0f;
    }
}

// ─── Tiled variant: all 32 lanes participate in computing scores in parallel ─
// For seq_len >> 32 this is faster; for small matrices the simple version above
// is cleaner to read and equivalent in performance.

__global__ void softmax_attention_tiled_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int seq_len, int head_dim,
    float inv_sqrt_d)
{
    const int i    = blockIdx.x;
    const int lane = threadIdx.x;
    const int D    = head_dim;

    const float* qi = Q + i * D;

    // Per-lane running statistics for lanes's slice of j
    float m_lane   = -FLT_MAX;
    float l_lane   =  0.0f;
    float acc_lane =  0.0f;

    // Tiles of 32 j-positions, each lane handles one j per tile
    for (int j_base = 0; j_base < seq_len; j_base += 32) {
        int j = j_base + lane;
        float score = -FLT_MAX;

        if (j < seq_len) {
            const float* kj = K + j * D;
            float dot = 0.0f;
            // Sequential over d — each lane computes its own full dot product
            for (int d = 0; d < D; d++) {
                dot += qi[d] * kj[d];
            }
            score = dot * inv_sqrt_d;
        }

        // ── Per-lane online softmax update ────────────────────────────────────
        if (j < seq_len) {
            float m_new  = fmaxf(m_lane, score);
            float e_old  = expf(m_lane  - m_new);
            float e_new  = expf(score   - m_new);
            acc_lane = acc_lane * e_old + e_new * V[j];
            l_lane   = l_lane   * e_old + e_new;
            m_lane   = m_new;
        }
    }

    // ── Merge per-lane (m, l, acc) across the warp ───────────────────────────
    // Tree reduction: combine lane pairs until lane 0 holds the global result.
    // Each step: pull partner's (m, l, acc) and merge.
    for (int offset = 16; offset >= 1; offset >>= 1) {
        float m_p   = __shfl_xor_sync(FULL_MASK, m_lane,   offset);
        float l_p   = __shfl_xor_sync(FULL_MASK, l_lane,   offset);
        float acc_p = __shfl_xor_sync(FULL_MASK, acc_lane, offset);

        float m_new = fmaxf(m_lane, m_p);
        float e_self    = expf(m_lane - m_new);
        float e_partner = expf(m_p    - m_new);
        acc_lane = acc_lane * e_self + acc_p * e_partner;
        l_lane   = l_lane   * e_self + l_p  * e_partner;
        m_lane   = m_new;
    }

    if (lane == 0) {
        O[i] = (l_lane > 0.0f) ? acc_lane / l_lane : 0.0f;
    }
}

void launch_softmax_attention(
    const float* Q, const float* K, const float* V,
    float* O,
    int seq_len, int head_dim,
    cudaStream_t stream)
{
    const float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);
    dim3 grid(seq_len);
    dim3 block(32);

    // Use tiled kernel for larger seq_len (better warp utilisation)
    if (seq_len >= 32) {
        softmax_attention_tiled_kernel<<<grid, block, 0, stream>>>(
            Q, K, V, O, seq_len, head_dim, inv_sqrt_d);
    } else {
        softmax_attention_kernel<<<grid, block, 0, stream>>>(
            Q, K, V, O, seq_len, head_dim, inv_sqrt_d);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ─── CPU reference ───────────────────────────────────────────────────────────

void cpu_softmax_attention(
    const float* Q, const float* K, const float* V,
    float* O,
    int seq_len, int head_dim)
{
    const float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);

    for (int i = 0; i < seq_len; i++) {
        // Compute scores with online softmax
        float m   = -FLT_MAX;
        float l   =  0.0f;
        float acc =  0.0f;

        for (int j = 0; j < seq_len; j++) {
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                dot += Q[i*head_dim+d] * K[j*head_dim+d];
            }
            float s = dot * inv_sqrt_d;

            float m_new = fmaxf(m, s);
            float e_old = expf(m   - m_new);
            float e_new = expf(s   - m_new);
            acc = acc * e_old + e_new * V[j];
            l   = l   * e_old + e_new;
            m   = m_new;
        }
        O[i] = (l > 0.0f) ? acc / l : 0.0f;
    }
}
