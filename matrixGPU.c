#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "matrix_gpu.h"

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

	clock_t start = clock();
	matrixMultiplyGPU_wrapper(A, B, C, N);
	clock_t end = clock();

	double elapsed = (double)(end - start) / CLOCKS_PER_SEC;
	printf("GPU execution time (N = %d): %f seconds\n", N, elapsed);

	free(A);free(B);free(C);

	return 0;
}
