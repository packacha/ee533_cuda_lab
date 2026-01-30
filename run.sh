gcc matrix_cpu.c -o matrix_cpu -O2
gcc -c matrixGPU.c
nvcc -c matrix_gpu.cu
nvcc matrix_gpu.o matrixGPU.o -o matmul
 nvcc matrix_GPU_optimized.cu -o matrix_GPU_optimized
 nvcc matrix_GPU2.cu -o matrix_GPU2
 nvcc matrix_cuBLAS.cu -lcublas -o matrix_cuBLAS
 nvcc -Xcompiler -fPIC -shared matrix_lib.cu -o libmatrix.so


echo "CPU runtimes"
./matrix_cpu 512
./matrix_cpu 1024
./matrix_cpu 2048

echo "GPU runtimes"
./matmul 512
./matmul 1024
./matmul 2048
echo "GPU runtimes measured by cuda"
./matrix_GPU2 512
./matrix_GPU2 1024
./matrix_GPU2 2048

echo "Optimized Tiled GPU runtimes measured by cuda"
./matrix_GPU_optimized 512
./matrix_GPU_optimized  1024
./matrix_GPU_optimized  2048

echo "cuBlas runtimes"
./matrix_cuBLAS 512
./matrix_cuBLAS 1024
./matrix_cuBLAS 2048

echo "python call"
python3 matrix.py

echo "done!"
