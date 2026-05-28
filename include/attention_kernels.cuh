#pragma once
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdio>

// ─── Error checking ──────────────────────────────────────────────────────────

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error at %s:%d — %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err));               \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// ─── Warp-level primitives ───────────────────────────────────────────────────

static constexpr unsigned FULL_MASK = 0xFFFFFFFF;

// Butterfly max-reduction across a full warp (32 lanes)
__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, 16));
    v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v,  8));
    v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v,  4));
    v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v,  2));
    v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v,  1));
    return v;
}

// Butterfly sum-reduction across a full warp
__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(FULL_MASK, v, 16);
    v += __shfl_xor_sync(FULL_MASK, v,  8);
    v += __shfl_xor_sync(FULL_MASK, v,  4);
    v += __shfl_xor_sync(FULL_MASK, v,  2);
    v += __shfl_xor_sync(FULL_MASK, v,  1);
    return v;
}

// ─── Kernel launch interfaces ────────────────────────────────────────────────

// Tropical (max-plus) attention
//   Score:  A[i,j] = max_d( Q[i,d] + K[j,d] )
//   Output: O[i]   = max_j( A[i,j] + V[j]   )   (scalar output per row)
//
// Q: [seq_len × head_dim]   K: [seq_len × head_dim]
// V: [seq_len]  (1-D for clean benchmark; extend to head_dim in practice)
// O: [seq_len]
void launch_tropical_attention(
    const float* Q, const float* K, const float* V,
    float* O,
    int seq_len, int head_dim,
    cudaStream_t stream = nullptr);

// Standard softmax attention (numerically stable, online trick)
//   Score:  A[i,j] = dot(Q[i], K[j]) / sqrt(head_dim)
//   Output: O[i]   = sum_j softmax(A[i,:])[j] * V[j]   (scalar output per row)
void launch_softmax_attention(
    const float* Q, const float* K, const float* V,
    float* O,
    int seq_len, int head_dim,
    cudaStream_t stream = nullptr);

// ─── CPU reference implementations (for correctness tests) ──────────────────

void cpu_tropical_attention(
    const float* Q, const float* K, const float* V,
    float* O,
    int seq_len, int head_dim);

void cpu_softmax_attention(
    const float* Q, const float* K, const float* V,
    float* O,
    int seq_len, int head_dim);
