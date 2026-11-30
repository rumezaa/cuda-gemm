# CUDA GEMM worklog

## GPU: Tesla T4 (Colab)
- Peak FP32: ~8 TFLOPS
- Memory bandwidth: ~320 GB/s
- SMs: 40

## Phase 0: vector add (n = 1,000,000)
- Predicted: 80% of peak bandwidth
- Got: 0.0497 ms, ~240 GB/s (75% of peak)
- Why it's limited: This limited since there is virtually almost no math to do and it is capped by memory bandwidth. 

good note: speed limit isn't how fast the GPU can do math. It's how fast memory can deliver data, about 320 GB/s on the T4. That's what "memory-bound" means

## Phase 1: matmul using cuBLAS
- 4096: 35.0 ms, 3926 GFLOPS (~49% of peak) <- the 100% mark for my kernels

## Results

**GPU:** NVIDIA Tesla T4 (Colab) · FP32 · square matrices (M = N = K)

| # | Kernel | Size | Time (ms) | GFLOPS | % of cuBLAS |
|---|--------|------|-----------|--------|-------------|
| 0 | cuBLAS (reference) | 1024 | 0.83 | 2,599 | 100% |
| 0 | cuBLAS (reference) | 4096 | 35.00 | 3,926 | 100% |
| 1 | Naive | 4096 |3010.6799 | 45.7 | 1.1% lol|
| 2 | Global memory coalescing | 4096 | | | |
| 3 | Shared memory tiling | 4096 | | | |
| 4 | 1D register blocking | 4096 | | | |
| 5 | 2D register blocking | 4096 | | | |

GFLOPS = 2·M·N·K / time. Each kernel is checked against cuBLAS's output before timing (relative tolerance 1e-3). Timings average 10 runs after a warmup.
