# Parallel Edge Detection: Serial vs OpenMP vs CUDA

COSC 5347 High-Performance Computing, Tarleton State University · Christian Simmons

Edge detection is the front end of classical object detection: detectors such as Canny
and HOG build on image gradients. This project implements the same 4-stage edge
pipeline three ways, verifies that all three produce identical output, and measures
where the time goes.

| Stage | Operation | Parallel pattern |
|---|---|---|
| 1 | RGB → grayscale | Map |
| 2 | 3×3 box blur | Stencil |
| 3 | Sobel gradient magnitude (\|gx\| + \|gy\|) | Stencil |
| 4 | Threshold + edge count | Map + reduction |

All math is integer, so the CPU and GPU results are bit-for-bit identical.

## Key results (8192 × 12288 image, about 100 MP)

| Version | Time | Speedup vs serial |
|---|---|---|
| Serial C (`gcc -O2`) | 1342 ms | 1× |
| OpenMP, 32 threads | 105 ms | 12.7× |
| CUDA, end to end (incl. host↔device copies) | 60 ms | 22× |
| CUDA, kernels only | 11 ms | 122× |

**Main finding:** copying data over PCIe is about 82% of GPU time. The kernels run in
11 ms, but copying the image in and the result out takes about 50 ms. End to end, the
V100 is only about 1.6× faster than 32 CPU threads for this short pipeline.

### OpenMP scaling (8192 wide)

| Threads | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Speedup | 0.82× | 1.55× | 3.13× | 6.37× | 9.75× | 12.74× |

Near-linear up to 8 threads, then flattening. Likely causes (not isolated): 16 physical
cores with hyperthreading, and memory bandwidth, since these stages do little math per byte.

### CUDA per-stage kernel times (8192 wide, ms)

| Stage | Serial | OpenMP 32T | CUDA | CUDA vs serial |
|---|---|---|---|---|
| Gray | 110.8 | 10.9 | 1.16 | 96× |
| Blur | 727.2 | 53.4 | 3.10 | 235× |
| Sobel | 403.6 | 34.2 | 2.85 | 142× |
| Threshold | 100.7 | 6.85 | 4.05 | 25× |

### Pinned memory (8192 wide, ms)

| | Copy in | Kernels | Copy out | Total |
|---|---|---|---|---|
| Pageable host memory | 38.6 | 11.0 | 14.7 | 64.2 |
| Pinned output buffer | 39.1 | 11.1 | 10.0 | 60.2 |

Pinning only the output buffer cut the copy out by 32%. The input stayed pageable in
this run, so the copy in did not change.

Full data: `results/cpu_bench.csv`, `results/cuda_bench.csv`.

## Verification

Each program prints an FNV-1a hash of its output and the edge-pixel count.
Serial, OpenMP and CUDA produce the same hash at every size tested (960, 2048, 4096,
8192 px wide). The output PNGs are also byte-identical:

```
0d027c5fc37e6962db502fd32b1782e0  results/edges_cuda.png
0d027c5fc37e6962db502fd32b1782e0  results/edges_omp.png
0d027c5fc37e6962db502fd32b1782e0  results/edges_serial.png
```

## Hardware and software

- NRP JupyterHub (Nautilus), single node
- CPU: Intel Xeon E5-2698 v4 @ 2.20 GHz, 32 hardware threads (2 per core)
- GPU: NVIDIA Tesla V100-SXM2-16GB (all CUDA results)
- CUDA 12.4, gcc 12.4, OpenMPI 5.0.11 (installed via conda)

## Build and run

```bash
source ~/setup.sh                       # recreates the conda env (NRP wipes it on restart)
mkdir -p build results

# CPU: one source file, two builds
gcc -O2 -o build/edge_serial src/edge_cpu.c -lm
gcc -O2 -fopenmp -o build/edge_omp src/edge_cpu.c -lm

# GPU (-arch=native targets whatever GPU is attached)
nvcc -O2 -arch=native -o build/edge_cuda src/edge_cuda.cu
```

Usage: `<program> image.jpg [target_width|0] [repeats] [out.png]`
(`edge_cuda` takes a 5th argument: `1` = pinned output buffer).

```bash
./build/edge_serial data/photo.jpg 8192 5
OMP_NUM_THREADS=32 ./build/edge_omp data/photo.jpg 8192 5
./build/edge_cuda data/photo.jpg 8192 5
./run_cpu_bench.sh                      # full CPU sweep → results/cpu_bench.csv
```

Each run prints one CSV line with per-stage times, the edge count and the hash.

## Methodology

- One warm-up run discarded, then the average of 5 runs.
- CPU timing: `clock_gettime(CLOCK_MONOTONIC)`. GPU timing: CUDA events around each copy and kernel.
- Larger sizes are nearest-neighbor upscales of one photo (same work per pixel).
- OpenMP runs pinned with `OMP_PROC_BIND=close OMP_PLACES=cores`.

## Limitations

- GPU hardware performance counters are blocked on NRP (`ERR_NVGPUCTRPERM`), so no
  Nsight Compute profiling or roofline. Kernel analysis uses CUDA events only.
- Shared cluster: some run-to-run noise in OpenMP timings.
- Single node, single GPU (V100). Results on other GPUs will differ.
- Image load, resize and hashing are untimed and serial.

## Future work

- MPI: split the image into row strips across ranks with halo exchange
- Pin the input buffer too, and use CUDA streams to overlap copies with compute
- Shared-memory tiling for the blur and Sobel stencils
- Warp-shuffle reduction for the threshold stage
- Feed edge features into a real detector (HOG, then YOLO)

## Repository layout

```
src/edge_cpu.c       serial + OpenMP pipeline (same file, two builds)
src/edge_cuda.cu     CUDA pipeline
src/vecadd.cu        CUDA warm-up: vector addition with event timing
run_cpu_bench.sh     CPU benchmark sweep
results/             CSV results and output images
third_party/         stb_image.h / stb_image_write.h (single-header image I/O)
```

## Credits

- Test photo: "Tower 49 New York" by Percival Kestreltail, Wikimedia Commons,
  [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
  Source: https://commons.wikimedia.org/wiki/Special:Redirect/page/104486989
- The edge maps in `results/*.png` are derived from this photo and are licensed
  CC BY-SA 3.0. All code in this repository is separate from that license.
- Image loading/writing: [stb](https://github.com/nothings/stb) by Sean Barrett.