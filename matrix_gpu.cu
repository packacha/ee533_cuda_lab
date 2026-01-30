#include <cuda_runtime.h>
#include "matrix_gpu.h"

__global__ void matrixMultiplyGPU(float *A, float *B, float *C, int N) {
	int row = blockIdx.y * blockDim.y + threadIdx.y;
	int col = blockIdx.x * blockDim.x + threadIdx.x;

	if (row < N && col < N){
		float sum = 0.0f;
		for (int k = 0; k < N; k++){
			sum += A[row*N + k] * B[k*N + col];
		}
		C[row * N + col] = sum;
	}


}

void matrixMultiplyGPU_wrapper(float *A, float *B, float *C, int N) {
    size_t size = N * N * sizeof(float);

    float *dA, *dB, *dC;
    cudaMalloc(&dA, size);
    cudaMalloc(&dB, size);
    cudaMalloc(&dC, size);

    cudaMemcpy(dA, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, size, cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (N + 15) / 16);

    matrixMultiplyGPU<<<grid, block>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();

    cudaMemcpy(C, dC, size, cudaMemcpyDeviceToHost);

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
}
