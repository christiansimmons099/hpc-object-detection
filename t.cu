__global__ void k(float*a){a[threadIdx.x]*=2.f;}
int main(){float*d;cudaMalloc(&d,128*4);k<<<1,128>>>(d);cudaDeviceSynchronize();return 0;}
