#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>

#define CUDA_CHECK(call) do { \
  cudaError_t err = (call); \
  if (err != cudaSuccess) { \
    printf("CUDA error at %s %d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
    exit(1); \
  } } while (0)

#define CUBLAS_CHECK(call) do { \
  cublasStatus_t st = (call); \
  if (st != CUBLAS_STATUS_SUCCESS) { \
    printf("cuBLAS error at %s %d: %d\n", __FILE__, __LINE__, st); \
    exit(1); \
  } } while (0)

__global__ void sgemm_naive(int M, int N, int K, float* a, float* b, float* c, int n, float alpha, float beta){
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) {return;}

    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        sum += a[row*K+k] * b[k*N+col];
    }

    c[row*N+col] = alpha * sum + beta * c[row*N+col];

    
}

int main() {
  int M = 4096, N = 4096, K = 4096;
  size_t bytesA = M * K * sizeof(float);
  size_t bytesB = K * N * sizeof(float);
  size_t bytesC = M * N * sizeof(float);

  // matrices in our host, filled using random floats
  srand(18);
  float* h_A = new float[M*K];
  float* h_B = new float[K*N];
  for (int i = 0; i < M*K; i++) h_A[i] = 2.0f * rand() / (float) RAND_MAX - 1.0f;
  for (int i = 0; i < K*N; i++) h_B[i] = 2.0f * rand() / (float) RAND_MAX - 1.0f;

  // now lets copy to device 
  float* d_A, *d_B, *d_C_ref;
  CUDA_CHECK(cudaMalloc(&d_A, bytesA));
  CUDA_CHECK(cudaMalloc(&d_B, bytesB));
  CUDA_CHECK(cudaMalloc(&d_C_ref, bytesC));

  CUDA_CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

  // set up cuBLAS (initialize the library) so it reserves some GPU mem fpr the kernels
  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));

  // alpha scales result of multiplication, beta decides how much C's prior contents are kept
  float alpha = 1.0f, beta = 0.0f;

  // perform the matrix multiplication (untimed call)
  cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B, K, d_A, K, &beta, d_C_ref, N);

  cudaEvent_t start, stop;

  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  CUDA_CHECK(cudaEventRecord(start));
  // perform the matrix multiplication (timed call) - we do ten runs to smooth out an average
  for (int r = 0; r < 10; r++) {
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B, K, d_A, K, &beta, d_C_ref, N);
  }
  CUDA_CHECK(cudaEventRecord(stop));

  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaGetLastError());

  float total_ms;
  CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));

  float ms = total_ms/10;

  double flops = 2.0*M*N*K;

printf("time: %.4f ms, GFLOPS: %.1f\n", ms, flops / (ms / 1000) / 1e9);
  cublasDestroy(handle);

  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C_ref);

  return 0;
}
