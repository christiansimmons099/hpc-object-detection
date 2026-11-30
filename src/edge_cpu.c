// edge_cpu.c: grayscale -> 3x3 blur -> Sobel -> threshold
// Build serial:  gcc -O2 -o build/edge_serial src/edge_cpu.c -lm
// Build OpenMP:  gcc -O2 -fopenmp -o build/edge_omp src/edge_cpu.c -lm
// Run: [OMP_NUM_THREADS=N] ./build/edge_omp image.jpg [target_width|0] [repeats] [out.png]
#define STB_IMAGE_IMPLEMENTATION
#include "../third_party/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../third_party/stb_image_write.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define THRESH 100

static double now_ms(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

// Nearest-neighbor resize so one photo can be tested at several sizes.
static unsigned char *resize_nn(const unsigned char *s, int w, int h, int nw, int nh) {
    unsigned char *d = malloc((size_t)nw * nh * 3);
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

// Stage 1: MAP
static void gray_stage(const unsigned char *rgb, unsigned char *g, int w, int h) {
    long n = (long)w * h;
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) {
        const unsigned char *p = rgb + 3 * i;
        g[i] = (77 * p[0] + 150 * p[1] + 29 * p[2]) >> 8;
    }
}

// Stage 2: STENCIL (borders left at 0)
static void blur_stage(const unsigned char *g, unsigned char *b, int w, int h) {
    #pragma omp parallel for schedule(static)
    for (int y = 1; y < h - 1; y++)
        for (int x = 1; x < w - 1; x++) {
            int s = 0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++)
                    s += g[(size_t)(y + dy) * w + (x + dx)];
            b[(size_t)y * w + x] = s / 9;
        }
}

// Stage 3: STENCIL, Sobel magnitude as |gx|+|gy|, clamped to 255
static void sobel_stage(const unsigned char *b, unsigned char *m, int w, int h) {
    #pragma omp parallel for schedule(static)
    for (int y = 1; y < h - 1; y++)
        for (int x = 1; x < w - 1; x++) {
            const unsigned char *p = b + (size_t)y * w + x;
            int gx = -p[-w-1] + p[-w+1] - 2*p[-1] + 2*p[1] - p[w-1] + p[w+1];
            int gy = -p[-w-1] - 2*p[-w] - p[-w+1] + p[w-1] + 2*p[w] + p[w+1];
            int mag = abs(gx) + abs(gy);
            m[(size_t)y * w + x] = mag > 255 ? 255 : mag;
        }
}

// Stage 4: MAP + REDUCTION (count edge pixels)
static long thresh_stage(const unsigned char *m, unsigned char *e, int w, int h) {
    long n = (long)w * h, count = 0;
    #pragma omp parallel for reduction(+:count) schedule(static)
    for (long i = 0; i < n; i++) {
        unsigned char v = m[i] > THRESH ? 255 : 0;
        e[i] = v;
        count += (v != 0);
    }
    return count;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s image [width|0] [repeats] [out.png]\n", argv[0]); return 1; }
    int tw = argc > 2 ? atoi(argv[2]) : 0;
    int reps = argc > 3 ? atoi(argv[3]) : 5;
    const char *outpath = argc > 4 ? argv[4] : NULL;

    int w, h, ch;
    unsigned char *img = stbi_load(argv[1], &w, &h, &ch, 3);
    if (!img) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    if (tw > 0) {
        int nh = (int)((long long)h * tw / w);
        unsigned char *r = resize_nn(img, w, h, tw, nh);
        stbi_image_free(img); img = r; w = tw; h = nh;
    }

    size_t n = (size_t)w * h;
    unsigned char *g = calloc(n, 1), *b = calloc(n, 1), *m = calloc(n, 1), *e = calloc(n, 1);
    long edges = 0;
    double tg = 0, tb = 0, ts = 0, tt = 0;

    for (int r = -1; r < reps; r++) {            // r = -1 is a warm-up, not counted
        double t0 = now_ms();
        gray_stage(img, g, w, h);          double t1 = now_ms();
        blur_stage(g, b, w, h);            double t2 = now_ms();
        sobel_stage(b, m, w, h);           double t3 = now_ms();
        edges = thresh_stage(m, e, w, h);  double t4 = now_ms();
        if (r >= 0) { tg += t1 - t0; tb += t2 - t1; ts += t3 - t2; tt += t4 - t3; }
    }
    tg /= reps; tb /= reps; ts /= reps; tt /= reps;

    // FNV-1a hash of the output, used later to verify GPU/MPI results match
    unsigned long long hash = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { hash ^= e[i]; hash *= 1099511628211ULL; }

#ifdef _OPENMP
    const char *impl = "omp"; int threads = omp_get_max_threads();
#else
    const char *impl = "serial"; int threads = 1;
#endif
    // CSV: impl,threads,w,h,gray_ms,blur_ms,sobel_ms,thresh_ms,total_ms,edges,hash
    printf("%s,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%ld,%llu\n",
           impl, threads, w, h, tg, tb, ts, tt, tg + tb + ts + tt, edges, hash);

    if (outpath) stbi_write_png(outpath, w, h, 1, e, w);
    return 0;
}