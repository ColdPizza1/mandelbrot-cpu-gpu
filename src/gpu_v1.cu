#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cuda_runtime.h>

// Escape Time algorithm identical to CPU implementation
__device__ int escapeTime(double cx, double cy, int maxIterations) {
    double x = 0.0;
    double y = 0.0;
    int iterations = 0;

    while (x * x + y * y <= 4.0 && iterations < maxIterations) {
        double xNew = x * x - y * y + cx;
        y = 2.0 * x * y + cy;
        x = xNew;
        iterations++;
    }

    return iterations;
}

// CUDA Kernel: One thread per pixel
__global__ void mandelbrotKernelV1(int* d_image, int width, int height,
                                    double xMin, double xMax,
                                    double yMin, double yMax,
                                    int maxIterations) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height) {
        double cx = xMin + col * (xMax - xMin) / (width - 1);
        double cy = yMax - row * (yMax - yMin) / (height - 1);

        d_image[row * width + col] = escapeTime(cx, cy, maxIterations);
    }
}

// Save image in PGM format (ASCII P2)
void saveImage(const std::vector<int>& image, int width, int height, int maxIterations, const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error opening file for saving: " << filename << "\n";
        return;
    }

    file << "P2\n";
    file << width << " " << height << "\n";
    file << "255\n";

    for (int value : image) {
        int color = 255 - (value * 255 / maxIterations);
        file << color << "\n";
    }

    file.close();
}

int main() {
    const int width = 1024;
    const int height = 1024;
    const int maxIterations = 1000;

    const double xMin = -2.0;
    const double xMax = 1.0;
    const double yMin = -1.5;
    const double yMax = 1.5;

    std::cout << "=== CUDA V1: Mandelbrot Generation ===" << std::endl;
    std::cout << "Resolution: " << width << "x" << height << ", Max Iterations: " << maxIterations << std::endl;

    size_t imgSize = width * height * sizeof(int);
    std::vector<int> h_image(width * height);

    // Start total time measurement using std::chrono (includes all GPU operations)
    auto t_total_start = std::chrono::steady_clock::now();

    // ========== 1. MEMORY ALLOCATION ==========
    auto t_alloc_start = std::chrono::steady_clock::now();

    int* d_image = nullptr;
    cudaError_t err = cudaMalloc(&d_image, imgSize);
    if (err != cudaSuccess) {
        std::cerr << "CUDA malloc failed: " << cudaGetErrorString(err) << std::endl;
        return 1;
    }

    auto t_alloc_end = std::chrono::steady_clock::now();
    double alloc_time_ms = std::chrono::duration<double, std::milli>(t_alloc_end - t_alloc_start).count();

    // Grid and Block dimensions (16x16 as base configuration)
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y);

    // ========== 2. GPU WARMUP ==========
    mandelbrotKernelV1<<<gridSize, blockSize>>>(d_image, width, height, xMin, xMax, yMin, yMax, maxIterations);
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "Warmup kernel execution failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_image);
        return 1;
    }

    // ========== 3. KERNEL EXECUTION TIME (CUDA Events, median of 3 runs) ==========
    const int runs = 3;
    float kernelTimes[runs];

    cudaEvent_t startKernel, stopKernel;
    cudaEventCreate(&startKernel);
    cudaEventCreate(&stopKernel);

    for (int r = 0; r < runs; r++) {
        cudaEventRecord(startKernel);
        mandelbrotKernelV1<<<gridSize, blockSize>>>(d_image, width, height, xMin, xMax, yMin, yMax, maxIterations);
        cudaEventRecord(stopKernel);
        cudaEventSynchronize(stopKernel);

        err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "Kernel execution " << r << " failed: " << cudaGetErrorString(err) << std::endl;
            cudaFree(d_image);
            cudaEventDestroy(startKernel);
            cudaEventDestroy(stopKernel);
            return 1;
        }

        cudaEventElapsedTime(&kernelTimes[r], startKernel, stopKernel);
    }

    // Sort kernel times and calculate median
    std::sort(kernelTimes, kernelTimes + runs);
    float kernel_time_ms_median = kernelTimes[runs / 2];

    cudaEventDestroy(startKernel);
    cudaEventDestroy(stopKernel);

    // ========== 4. DEVICE-TO-HOST TRANSFER ==========
    auto t_copy_start = std::chrono::steady_clock::now();

    err = cudaMemcpy(h_image.data(), d_image, imgSize, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        std::cerr << "cudaMemcpy D->H failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_image);
        return 1;
    }

    auto t_copy_end = std::chrono::steady_clock::now();
    double copy_time_ms = std::chrono::duration<double, std::milli>(t_copy_end - t_copy_start).count();

    // End total time measurement
    auto t_total_end = std::chrono::steady_clock::now();
    double total_gpu_time_ms = std::chrono::duration<double, std::milli>(t_total_end - t_total_start).count();

    // ========== 5. RESULTS REPORTING ==========
    std::cout << "\n--- Performance Results (GPU V1) ---" << std::endl;
    std::cout << "Allocation time: " << alloc_time_ms << " ms" << std::endl;
    std::cout << "Kernel execution time (median of 3 runs): " << kernel_time_ms_median << " ms" << std::endl;
    std::cout << "Device-to-Host transfer time: " << copy_time_ms << " ms" << std::endl;
    std::cout << "Total GPU time (alloc + 3×kernel + copy): " << total_gpu_time_ms << " ms" << std::endl;
    std::cout << "\nNote: Total GPU time includes memory allocation, all kernel executions (3 runs),\n"
              << "      device-to-host transfer, and synchronization overhead." << std::endl;

    // ========== 6. IMAGE SAVING ==========
    saveImage(h_image, width, height, maxIterations, "results/mandelbrot_gpu_v1.pgm");
    std::cout << "\nSaved PGM image to results/mandelbrot_gpu_v1.pgm" << std::endl;

    // ========== 7. CLEANUP ==========
    cudaFree(d_image);

    return 0;
}
