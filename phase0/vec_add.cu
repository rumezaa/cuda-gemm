#include <cstdio>

__global__ void vec_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    int n = 1000000;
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
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);

    // copy the host vectors to the device
    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    vec_add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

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

