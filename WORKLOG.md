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
| 2 | Global memory coalescing | 4096 |2.7334 | | |
| 3 | Shared memory tiling | 4096 | | | |
| 4 | 1D register blocking | 4096 | | | |
| 5 | 2D register blocking | 4096 | | | |

GFLOPS = 2·M·N·K / time. Each kernel is checked against cuBLAS's output before timing (relative tolerance 1e-3). Timings average 10 runs after a warmup.

In our naive version we were at ~1.1% of cuBLAS (which is super bad lmao) 

The reason comes down to how warps (groups of 32 threads that read memory at the same time) were mapped onto C.

Each warp was computing a vertical stripe of C, so at every step the threads needed A[0][k], A[1][k], A[2][k]... all from different rows of A. Since rows are stored far apart in memory, each of those reads was its own trip.

If instead the warp computes cells right next to each other in the same row, then at step k every thread uses the same A[row][k] (one shared read), and each thread reads B[k][its column], which together is just row k of B, sitting side by side in memory. 

One trip instead of 32 :)

Coalaced version notes:
- 22% faster at 1024 but it gets relatively worse as the size grows (7.9%) - why?
- Gpu im currently using is a T4 and has 4MB of L2 cache
    - at the 1024 size 1024 × 1024 = 1,048,576 entries × 4 bytes = 4,194,304 bytes ≈ 4 MB 
    - one matrix is already one matrix is about the size of the T4`s roughly 4 MB L2 cache, and a good chunk of it can stay cached
- At 4096, each matrix is about 16 times bigger than the cache, so kernal now becomes limited by efficiently it pull data from memory since at 4096, its performing repetitive reads from the global memory, since nothing is shared between warps
