#include <cstdio>

// this macro catches any buda call reports and halts program instead of letting silence failures continue
#define CUDA_CHECK(call) do { \
  cudaError_t err = (call); \
  if (err != cudaSuccess) { \
    printf("CUDA error at %s %d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
    exit(1); \
  } } while (0)


__global__ void vec_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    int n = 10000000;
    size_t bytes = n * sizeof(float);

    // declare the host vectors
    float*  h_a = new float[n];
    float*  h_b = new float[n];
    float*  h_c = new float[n];

    // fill the host vectors
    for (int i = 0; i < n; i++) {
        h_a[i] = i;
        h_b[i] = i;
    }

    // declare the device vectors
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    // copy the host vectors to the device
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;

   
    
    // launch the kernel (this is a warm-up and also best practice)
    // idle gpus operate on low clock speeds and go to full threshold when new work arrives
   
    vec_add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // launch the kernal (timed) - we do ten rums to smooth out an average
    CUDA_CHECK(cudaEventRecord(start));
    for (int r = 0; r < 10; r++) {
        vec_add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    }
    CUDA_CHECK(cudaEventRecord(stop));

    // wait for the kernel to finish
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    

    // compute average compute time for the operation
    float total_ms;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    
    float ms = total_ms/10;

    double gb = 3.0 * bytes / 1e9;

    printf("time: %.4f ms, bandwidth: %.1f GB/s\n", ms, gb / (ms / 1000));  

    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));

    bool ok = true;

    for (int i = 0; i < n; i++){
      if (h_c[i] != 2 * i){
        printf("error at %d\n", i);
        ok = false;
        break;
      }
    }

    printf("%s\n", ok ? "success" : "failure");

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

}

