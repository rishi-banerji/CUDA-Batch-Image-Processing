
#include <cuda_runtime.h>
#include <cstdio>

__global__ void TestKernel() {
    printf("Hello from GPU thread %d\n", threadIdx.x);
}

int main() {
    TestKernel<<<1, 5>>>();

    cudaError_t status = cudaDeviceSynchronize();

    if (status != cudaSuccess) {
        printf("CUDA Error: %s\n",
               cudaGetErrorString(status));
        return 1;
    }

    return 0;
}
