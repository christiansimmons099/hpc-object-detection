#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

__global__ void vecadd(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    const int n = 1 << 24;
    const size_t bytes = n * sizeof(float);
    float *h_a = (float*)malloc(bytes), *h_b = (float*)malloc(bytes), *h_c = (float*)malloc(bytes);
memset(h_c, 0, bytes);
    for (int i = 0; i < n; i++) { h_a[i] = 1.0f * i; h_b[i] = 2.0f * i; }

    float *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, bytes)); CHECK(cudaMalloc(&d_b, bytes)); CHECK(cudaMalloc(&d_c, bytes));

    cudaEvent_t t0, t1, t2, t3;
    cudaEventCreate(&t0); cudaEventCreate(&t1); cudaEventCreate(&t2); cudaEventCreate(&t3);

    cudaEventRecord(t0);
    CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
    cudaEventRecord(t1);
    int threads = 256, blocks = (n + threads - 1) / threads;
    vecadd<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CHECK(cudaGetLastError());
    cudaEventRecord(t2);
    CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
    cudaEventRecord(t3);
    cudaEventSynchronize(t3);

    float h2d, kern, d2h;
    cudaEventElapsedTime(&h2d, t0, t1); cudaEventElapsedTime(&kern, t1, t2); cudaEventElapsedTime(&d2h, t2, t3);

    int bad = 0;
    for (int i = 0; i < n; i++) if (fabsf(h_c[i] - (h_a[i] + h_b[i])) > 1e-3f) bad++;
    printf("H2D %.3f ms | kernel %.3f ms | D2H %.3f ms\n", h2d, kern, d2h);
    printf("Kernel bandwidth: %.1f GB/s\n", (3.0 * bytes) / (kern / 1000.0) / 1e9);
    printf("Errors: %d %s\n", bad, bad == 0 ? "(PASS)" : "(FAIL)");
    return 0;
}