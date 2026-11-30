#!/bin/bash
# Sweeps image width x OpenMP threads, writes results/cpu_bench.csv
cd ~/hpc-object-detection
IMG=data/photo.jpg
OUT=results/cpu_bench.csv
echo "impl,threads,w,h,gray_ms,blur_ms,sobel_ms,thresh_ms,total_ms,edges,hash" > $OUT
for W in 2048 4096 8192; do
  ./build/edge_serial $IMG $W 5 >> $OUT
  for T in 1 2 4 8 16 32; do
    OMP_NUM_THREADS=$T OMP_PROC_BIND=close OMP_PLACES=cores ./build/edge_omp $IMG $W 5 >> $OUT
  done
done
echo "GPU: $(nvidia-smi -L 2>/dev/null | head -1)" > results/hardware.txt
lscpu | grep 'Model name' >> results/hardware.txt
nproc >> results/hardware.txt