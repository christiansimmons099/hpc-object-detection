// edge_cuda.cu: same pipeline as edge_cpu.c, on the GPU
// Build: nvcc -O2 -arch=native -o build/edge_cuda src/edge_cuda.cu
// Run:   ./build/edge_cuda image.jpg [target_width|0] [repeats] [out.png]
#define STB_IMAGE_IMPLEMENTATION
#include "../third_party/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../third_party/stb_image_write.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

#define THRESH 100
#define CHECK(call) do { cudaError_t err_ = (call); if (err_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(err_), __LINE__); exit(1); } } while (0)

static unsigned char *resize_nn(const unsigned char *s, int w, int h, int nw, int nh) {
    unsigned char *d = (unsigned char*)malloc((size_t)nw * nh * 3);
    for (int y = 0; y < nh; y++) {
        int sy = (int)((long long)y * h / nh);
        for (int x = 0; x < nw; x++) {
            int sx = (int)((long long)x * w / nw);
            for (int c = 0; c < 3; c++)
                d[((size_t)y * nw + x) * 3 + c] = s[((size_t)sy * w + sx) * 3 + c];
        }
    }
    return d;
}

__global__ void gray_k(const unsigned char *rgb, unsigned char *g, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const unsigned char *p = rgb + 3 * i; g[i] = (77 * p[0] + 150 * p[1] + 29 * p[2]) >> 8; }
}

__global__ void blur_k(const unsigned char *g, unsigned char *b, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return;
    int s = 0;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
            s += g[(size_t)(y + dy) * w + (x + dx)];
    b[(size_t)y * w + x] = s / 9;
}

__global__ void sobel_k(const unsigned char *b, unsigned char *m, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return;
    const unsigned char *p = b + (size_t)y * w + x;
    int gx = -p[-w-1] + p[-w+1] - 2*p[-1] + 2*p[1] - p[w-1] + p[w+1];
    int gy = -p[-w-1] - 2*p[-w] - p[-w+1] + p[w-1] + 2*p[w] + p[w+1];
    int mag = abs(gx) + abs(gy);
    m[(size_t)y * w + x] = mag > 255 ? 255 : mag;
}

__global__ void thresh_k(const unsigned char *m, unsigned char *e, unsigned long long *count, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    int v = 0;
    if (i < n) { v = m[i] > THRESH; e[i] = v ? 255 : 0; }
    // block-level reduction, then ONE atomic per block
    __shared__ int sh[256];
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(count, (unsigned long long)sh[0]);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s image [width|0] [repeats] [out.png]\n", argv[0]); return 1; }
    int tw = argc > 2 ? atoi(argv[2]) : 0;
    int reps = argc > 3 ? atoi(argv[3]) : 5;
    const char *outpath = argc > 4 ? argv[4] : NULL;
    int pinned = argc > 5 ? atoi(argv[5]) : 0;   // 0 = normal memory, 1 = pinned

    int w, h, ch;
    unsigned char *img = stbi_load(argv[1], &w, &h, &ch, 3);
    if (!img) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    if (tw > 0) {
        int nh = (int)((long long)h * tw / w);
        unsigned char *r = resize_nn(img, w, h, tw, nh);
        stbi_image_free(img); img = r; w = tw; h = nh;
    }
    size_t n = (size_t)w * h;

    unsigned char *d_rgb, *d_g, *d_b, *d_m, *d_e; unsigned long long *d_cnt;
    CHECK(cudaMalloc(&d_rgb, n * 3));
    CHECK(cudaMalloc(&d_g, n)); CHECK(cudaMalloc(&d_b, n));
    CHECK(cudaMalloc(&d_m, n)); CHECK(cudaMalloc(&d_e, n));
    CHECK(cudaMalloc(&d_cnt, sizeof(unsigned long long)));
    // borders must be 0 like the CPU version (calloc)
    CHECK(cudaMemset(d_b, 0, n)); CHECK(cudaMemset(d_m, 0, n));
    unsigned char *e, *src = img;
    if (pinned) {
        CHECK(cudaMallocHost(&e, n));            // pinned output buffer
        memset(e, 0, n);
        CHECK(cudaMallocHost(&src, n * 3));      // pinned copy of the input image
        memcpy(src, img, n * 3);                 // one-time copy, outside the timed loop
    } else {
        e = (unsigned char*)calloc(n, 1);
    }

    cudaEvent_t ev[7];
    for (int i = 0; i < 7; i++) cudaEventCreate(&ev[i]);

    dim3 tb(16, 16), grid((w + 15) / 16, (h + 15) / 16);
    long nl = (long)n; int blocks1d = (int)((nl + 255) / 256);
    float h2d = 0, kg = 0, kb = 0, ks = 0, kt = 0, d2h = 0;
    unsigned long long edges = 0;

    for (int r = -1; r < reps; r++) {   // r = -1 is a warm-up, not counted
        CHECK(cudaMemset(d_cnt, 0, sizeof(unsigned long long)));
        cudaEventRecord(ev[0]);
        CHECK(cudaMemcpy(d_rgb, img, n * 3, cudaMemcpyHostToDevice));
        cudaEventRecord(ev[1]);
        gray_k<<<blocks1d, 256>>>(d_rgb, d_g, nl);          cudaEventRecord(ev[2]);
        blur_k<<<grid, tb>>>(d_g, d_b, w, h);                cudaEventRecord(ev[3]);
        sobel_k<<<grid, tb>>>(d_b, d_m, w, h);               cudaEventRecord(ev[4]);
        thresh_k<<<blocks1d, 256>>>(d_m, d_e, d_cnt, nl);    cudaEventRecord(ev[5]);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(e, d_e, n, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(&edges, d_cnt, sizeof(edges), cudaMemcpyDeviceToHost));
        cudaEventRecord(ev[6]);
        cudaEventSynchronize(ev[6]);
        if (r >= 0) {
            float t;
            cudaEventElapsedTime(&t, ev[0], ev[1]); h2d += t;
            cudaEventElapsedTime(&t, ev[1], ev[2]); kg += t;
            cudaEventElapsedTime(&t, ev[2], ev[3]); kb += t;
            cudaEventElapsedTime(&t, ev[3], ev[4]); ks += t;
            cudaEventElapsedTime(&t, ev[4], ev[5]); kt += t;
            cudaEventElapsedTime(&t, ev[5], ev[6]); d2h += t;
        }
    }
    h2d /= reps; kg /= reps; kb /= reps; ks /= reps; kt /= reps; d2h /= reps;

    unsigned long long hash = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { hash ^= e[i]; hash *= 1099511628211ULL; }

    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
    float kern = kg + kb + ks + kt;
    // CSV: impl,gpu,w,h,h2d_ms,gray_ms,blur_ms,sobel_ms,thresh_ms,d2h_ms,kernels_ms,total_ms,edges,hash
    printf("%s,\"%s\",%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%llu,%llu\n",
           pinned ? "cuda_pinned" : "cuda", p.name, w, h, h2d, kg, kb, ks, kt, d2h, kern, h2d + kern + d2h, edges, hash);

    if (outpath) stbi_write_png(outpath, w, h, 1, e, w);
    return 0;
}