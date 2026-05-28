NVCC      := /usr/local/cuda-12.6/bin/nvcc
CUDA_LIB  := /usr/lib/wsl/lib
CUDA_INC  := /usr/local/cuda-12.6/include

ARCH      := -arch=sm_89
NVCCFLAGS := $(ARCH) -O3 -std=c++17 -Iinclude \
             --generate-line-info \
             -Xcompiler -Wall \
             -Xlinker -rpath,$(CUDA_LIB)

LDFLAGS   := -L$(CUDA_LIB) -lcuda -L/usr/local/cuda-12.6/lib64 -lcudart -lm

SRCS_KERNEL := src/tropical_attention.cu src/softmax_attention.cu

.PHONY: all test bench clean

all: test bench

# ── Correctness test binary ───────────────────────────────────────────────────
test: bin/test_correctness
	./bin/test_correctness

bin/test_correctness: tests/test_correctness.cu $(SRCS_KERNEL) include/attention_kernels.cuh | bin
	$(NVCC) $(NVCCFLAGS) \
	    tests/test_correctness.cu $(SRCS_KERNEL) \
	    -o $@ $(LDFLAGS)

# ── Benchmark binary ─────────────────────────────────────────────────────────
bench: bin/benchmark
	./bin/benchmark

bin/benchmark: benchmark.cu $(SRCS_KERNEL) include/attention_kernels.cuh | bin
	$(NVCC) $(NVCCFLAGS) \
	    benchmark.cu $(SRCS_KERNEL) \
	    -o $@ $(LDFLAGS)

bin:
	mkdir -p bin

clean:
	rm -rf bin
