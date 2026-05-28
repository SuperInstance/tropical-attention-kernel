#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cfloat>
#include <cuda_runtime.h>
#include "attention_kernels.cuh"

// ─── Timing ──────────────────────────────────────────────────────────────────

static float time_kernel_us(
    const char* which,
    const float* dQ, const float* dK, const float* dV, float* dO,
    int seq_len, int head_dim,
    int warmup, int iters)
{
    // Warmup
    for (int i = 0; i < warmup; i++) {
        if (which[0] == 't')
            launch_tropical_attention(dQ, dK, dV, dO, seq_len, head_dim);
        else
            launch_softmax_attention(dQ, dK, dV, dO, seq_len, head_dim);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < iters; i++) {
        if (which[0] == 't')
            launch_tropical_attention(dQ, dK, dV, dO, seq_len, head_dim);
        else
            launch_softmax_attention(dQ, dK, dV, dO, seq_len, head_dim);
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return (ms / iters) * 1000.0f;   // microseconds per call
}

// ─── FLOP counts (approximate) ───────────────────────────────────────────────
// Tropical: seq_len ops to compute each a[i,j] (head_dim adds + head_dim maxes)
//           then seq_len ops for output max.
//           Total: seq_len * (seq_len * (head_dim + head_dim) + seq_len) ops
//
// Softmax:  seq_len * head_dim mults + adds for scores,
//           + seq_len * (exp + multiply + add) for normalization.
//           ≈ 2 * seq_len^2 * head_dim flops (dominant term)

static double tropical_gflops(int S, int D, float us) {
    // Score phase: S*S*(2D) ops (add per d, then compare)
    // Output phase: S*(S ops)
    double ops = (double)S * S * (2.0 * D + 1.0);
    return ops / (us * 1e-6) / 1e9;
}

static double softmax_gflops(int S, int D, float us) {
    // 2*S^2*D (dot products) + S^2 (exp+rescale approx)
    double ops = 2.0 * S * S * D + (double)S * S;
    return ops / (us * 1e-6) / 1e9;
}

// ─── Benchmark one size ───────────────────────────────────────────────────────

static void bench_size(int seq_len, int head_dim, int warmup, int iters) {
    int Q_elems = seq_len * head_dim;

    float* hQ = new float[Q_elems];
    float* hK = new float[Q_elems];
    float* hV = new float[seq_len];
    for (int i = 0; i < Q_elems; i++) hQ[i] = (float)(rand()) / RAND_MAX - 0.5f;
    for (int i = 0; i < Q_elems; i++) hK[i] = (float)(rand()) / RAND_MAX - 0.5f;
    for (int i = 0; i < seq_len; i++) hV[i] = (float)(rand()) / RAND_MAX - 0.5f;

    float *dQ, *dK, *dV, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, Q_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dK, Q_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dV, seq_len  * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dO, seq_len  * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dQ, hQ, Q_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK, Q_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV, seq_len  * sizeof(float), cudaMemcpyHostToDevice));

    float t_us = time_kernel_us("tropical", dQ, dK, dV, dO, seq_len, head_dim, warmup, iters);
    float s_us = time_kernel_us("softmax",  dQ, dK, dV, dO, seq_len, head_dim, warmup, iters);

    double t_gf = tropical_gflops(seq_len, head_dim, t_us);
    double s_gf = softmax_gflops(seq_len, head_dim, s_us);

    printf("  %4d x %3d  |  tropical: %7.2f μs  %6.3f GFLOPS  |"
           "  softmax: %7.2f μs  %6.3f GFLOPS  |  speedup: %.2fx\n",
           seq_len, head_dim,
           t_us, t_gf,
           s_us, s_gf,
           s_us / t_us);

    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    delete[] hQ; delete[] hK; delete[] hV;
}

// ─── Main ─────────────────────────────────────────────────────────────────────

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s  (sm_%d%d)  %.0f MB VRAM\n\n",
           prop.name, prop.major, prop.minor,
           prop.totalGlobalMem / 1024.0 / 1024.0);

    const int WARMUP = 20;
    const int ITERS  = 200;

    printf("seq x d_k  |  tropical                         |"
           "  softmax                          |  speedup\n");
    printf("-----------|-----------------------------------|"
           "-----------------------------------|----------\n");

    bench_size(  8,  32, WARMUP, ITERS);
    bench_size(  8,  64, WARMUP, ITERS);
    bench_size( 16,  32, WARMUP, ITERS);
    bench_size( 16,  64, WARMUP, ITERS);
    bench_size( 32,  64, WARMUP, ITERS);
    bench_size( 64,  64, WARMUP, ITERS);
    bench_size(128,  64, WARMUP, ITERS);
    bench_size(256,  64, WARMUP, ITERS);
    bench_size(512,  64, WARMUP, ITERS);
    bench_size(512, 128, WARMUP, ITERS);

    printf("\nNote: FLOP counts are approximate; tropical uses max/add (not FMA).\n");
    printf("Speedup >1 means tropical is faster; <1 means softmax is faster.\n");
    return 0;
}
