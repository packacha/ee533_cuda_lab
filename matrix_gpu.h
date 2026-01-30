#ifndef MATRIX_GPU_H
#define MATRIX_GPU_H

#ifdef __cplusplus
extern "C" {
#endif

void matrixMultiplyGPU_wrapper(float *A, float *B, float *C, int N);

#ifdef __cplusplus
}
#endif

#endif

