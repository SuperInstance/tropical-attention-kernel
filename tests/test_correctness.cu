#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cfloat>
#include "attention_kernels.cuh"

// ─── Helpers ─────────────────────────────────────────────────────────────────

static void fill_randn(float* buf, int n, unsigned seed = 42) {
    // Box-Muller for ~N(0,1), no stdlib dependency
    srand(seed);
    for (int i = 0; i < n; i++) {
        float u1 = (rand() + 1.0f) / ((float)RAND_MAX + 2.0f);
        float u2 = (rand() + 1.0f) / ((float)RAND_MAX + 2.0f);
        buf[i] = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159265f * u2) * 0.5f;
    }
}

static float max_abs_err(const float* a, const float* b, int n) {
    float err = 0.0f;
    for (int i = 0; i < n; i++) err = fmaxf(err, fabsf(a[i] - b[i]));
    return err;
}

static void print_vec(const char* label, const float* v, int n) {
    printf("  %s: [", label);
    for (int i = 0; i < n; i++) printf(i ? ", %.4f" : "%.4f", v[i]);
    printf("]\n");
}

// ─── Single test case ─────────────────────────────────────────────────────────

struct TestResult { bool passed; float max_err; };

static TestResult run_test(
    const char* name,
    bool is_tropical,
    int seq_len, int head_dim,
    unsigned seed)
{
    printf("  [%s] seq=%d head_dim=%d ... ", name, seq_len, head_dim);
    fflush(stdout);

    int Q_elems = seq_len * head_dim;
    int V_elems = seq_len;

    // Host allocations
    float* hQ  = new float[Q_elems];
    float* hK  = new float[Q_elems];
    float* hV  = new float[V_elems];
    float* hO_cpu = new float[seq_len];
    float* hO_gpu = new float[seq_len];

    fill_randn(hQ, Q_elems, seed);
    fill_randn(hK, Q_elems, seed + 1);
    fill_randn(hV, V_elems, seed + 2);

    // CPU reference
    if (is_tropical)
        cpu_tropical_attention(hQ, hK, hV, hO_cpu, seq_len, head_dim);
    else
        cpu_softmax_attention(hQ, hK, hV, hO_cpu, seq_len, head_dim);

    // GPU
    float *dQ, *dK, *dV, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, Q_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dK, Q_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dV, V_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dO, seq_len  * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(dQ, hQ, Q_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK, Q_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV, V_elems * sizeof(float), cudaMemcpyHostToDevice));

    if (is_tropical)
        launch_tropical_attention(dQ, dK, dV, dO, seq_len, head_dim);
    else
        launch_softmax_attention(dQ, dK, dV, dO, seq_len, head_dim);

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hO_gpu, dO, seq_len * sizeof(float), cudaMemcpyDeviceToHost));

    float err = max_abs_err(hO_cpu, hO_gpu, seq_len);
    bool passed = (err < 1e-4f);
    printf("%s  (max_err=%.2e)\n", passed ? "PASS" : "FAIL", err);

    if (!passed) {
        print_vec("cpu", hO_cpu, seq_len);
        print_vec("gpu", hO_gpu, seq_len);
    }

    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    delete[] hQ; delete[] hK; delete[] hV;
    delete[] hO_cpu; delete[] hO_gpu;

    return {passed, err};
}

// ─── Main ─────────────────────────────────────────────────────────────────────

int main() {
    // Print GPU info
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s  (sm_%d%d)\n\n", prop.name, prop.major, prop.minor);

    int failures = 0;

    // ── Tropical attention tests ──────────────────────────────────────────────
    printf("=== Tropical (max-plus) attention ===\n");
    {
        auto r = run_test("tropical", true,  8,  32, 10);
        if (!r.passed) failures++;
    }
    {
        auto r = run_test("tropical", true,  8,  64, 11);
        if (!r.passed) failures++;
    }
    {
        auto r = run_test("tropical", true, 16,  32, 20);
        if (!r.passed) failures++;
    }
    {
        auto r = run_test("tropical", true, 16,  64, 21);
        if (!r.passed) failures++;
    }
    {
        auto r = run_test("tropical", true, 64,  64, 30);
        if (!r.passed) failures++;
    }

    printf("\n=== Standard (online-softmax) attention ===\n");
    {
        auto r = run_test("softmax", false,  8,  32, 40);
        if (!r.passed) failures++;
    }
    {
        auto r = run_test("softmax", false,  8,  64, 41);
        if (!r.passed) failures++;
    }
    {
        auto r = run_test("softmax", false, 16,  32, 50);
        if (!r.passed) failures++;
    }
    {
        auto r = run_test("softmax", false, 16,  64, 51);
        if (!r.passed) failures++;
    }
    {
        auto r = run_test("softmax", false, 64,  64, 60);
        if (!r.passed) failures++;
    }

    printf("\n%s  (%d/%d passed)\n",
           failures == 0 ? "ALL TESTS PASSED" : "SOME TESTS FAILED",
           10 - failures, 10);

    return (failures == 0) ? 0 : 1;
}
