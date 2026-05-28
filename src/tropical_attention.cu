#include "attention_kernels.cuh"
#include <cfloat>

// ─── Tropical max-plus attention kernel ──────────────────────────────────────
//
// Grid:  one block per query row i  (gridDim.x = seq_len)
// Block: one warp (32 threads)
//
// Each warp computes one output element O[i]:
//
//   Phase 1: for each key j, compute  a_j = max_d( Q[i,d] + K[j,d] )
//            — threads split across d, butterfly-max reduces to lane 0
//
//   Phase 2: reduce  max_j( a_j + V[j] )  across all j
//            — each warp lane accumulates a partial max over its slice of j,
//              then final butterfly-max across the warp
//
// Shared memory: one float per thread for the score row a[j]
// Constraint: head_dim must be a multiple of 32 (warp size)

__global__ void tropical_attention_kernel(
    const float* __restrict__ Q,   // [seq_len × head_dim]
    const float* __restrict__ K,   // [seq_len × head_dim]
    const float* __restrict__ V,   // [seq_len]
    float* __restrict__ O,         // [seq_len]
    int seq_len, int head_dim)
{
    const int i    = blockIdx.x;           // query row
    const int lane = threadIdx.x;          // 0..31
    const int D    = head_dim;

    // Pointer to query row i
    const float* qi = Q + i * D;

    // ── Phase 1: compute score row a[j] for all j ────────────────────────────
    // Each thread accumulates the max over its d-slice, then warp-reduces.
    // We store the seq_len scores in shared memory to reuse in phase 2.
    extern __shared__ float smem[];   // seq_len floats

    for (int j = 0; j < seq_len; j++) {
        const float* kj = K + j * D;

        // Each lane covers elements lane, lane+32, lane+64, …
        float local_max = -FLT_MAX;
        for (int d = lane; d < D; d += 32) {
            local_max = fmaxf(local_max, qi[d] + kj[d]);
        }
        // Warp butterfly max → every lane holds global max over d
        local_max = warp_reduce_max(local_max);
        if (lane == 0) smem[j] = local_max;
    }
    __syncwarp();

    // ── Phase 2: O[i] = max_j( a[j] + V[j] ) ───────────────────────────────
    float out_max = -FLT_MAX;
    for (int j = lane; j < seq_len; j += 32) {
        out_max = fmaxf(out_max, smem[j] + V[j]);
    }
    out_max = warp_reduce_max(out_max);

    if (lane == 0) O[i] = out_max;
}

void launch_tropical_attention(
    const float* Q, const float* K, const float* V,
    float* O,
    int seq_len, int head_dim,
    cudaStream_t stream)
{
    dim3 grid(seq_len);
    dim3 block(32);   // one warp
    size_t smem_bytes = seq_len * sizeof(float);
    tropical_attention_kernel<<<grid, block, smem_bytes, stream>>>(
        Q, K, V, O, seq_len, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

// ─── CPU reference ───────────────────────────────────────────────────────────

void cpu_tropical_attention(
    const float* Q, const float* K, const float* V,
    float* O,
    int seq_len, int head_dim)
{
    for (int i = 0; i < seq_len; i++) {
        float out_max = -FLT_MAX;
        for (int j = 0; j < seq_len; j++) {
            // a[i,j] = max_d( Q[i,d] + K[j,d] )
            float a = -FLT_MAX;
            for (int d = 0; d < head_dim; d++) {
                a = fmaxf(a, Q[i*head_dim+d] + K[j*head_dim+d]);
            }
            out_max = fmaxf(out_max, a + V[j]);
        }
        O[i] = out_max;
    }
}
