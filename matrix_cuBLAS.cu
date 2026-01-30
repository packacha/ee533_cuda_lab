#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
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
int main(int argc, char **argv){
    int N = (argc > 1) ? atoi(argv[1]): 1024; //Matrix size. If arguments passed, first argument becomes size
    size_t size = N * N * sizeof(float);

    float *A = (float *)malloc(size);
	float *B = (float *)malloc(size);
	float *C = (float *)malloc(size);
	//creates 3 Matrices all the same size of what is inputted

	for (int i = 0; i < N*N; i++){
		A[i] = rand() % 100/ 100.0f; //gets a number between 0.00 and .99
		B[i] = rand() % 100/ 100.0f;
	}


    float *dA, *dB, *dC;
    cudaMalloc(&dA, size);
    cudaMalloc(&dB, size);
    cudaMalloc(&dC, size);

    cudaMemcpy(dA, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, size, cudaMemcpyHostToDevice);

    //dim3 block(16, 16);
    //dim3 grid((N + 15) / 16, (N + 15) / 16);

    cublasHandle_t handle;
    cublasCreate(&handle);
    float alpha = 1.0f;
    float beta = 0.0f;


    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

cublasSgemm(handle,
CUBLAS_OP_N, CUBLAS_OP_N,
N, N, N,
&alpha,
dB, N,
dA, N,
&beta,
dC, N);




    cudaEventRecord(stop);
    cudaEventSynchronize(stop);


    cudaMemcpy(C, dC, size, cudaMemcpyDeviceToHost);

    float time = 0.0f;
    cudaEventElapsedTime(&time, start, stop);
    printf("GPU execution time: %f seconds \n", (time/1000));

    cublasDestroy(handle);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
}
