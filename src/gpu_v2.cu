#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <cuda_runtime.h>
#include <string>

// CPU reference escapeTime for correctness verification
int cpuEscapeTime(double cx, double cy, int maxIterations) {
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

__device__ int gpuEscapeTime(double cx, double cy, int maxIterations) {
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

__global__ void mandelbrotKernel(int* d_image, int width, int height,
                                  double xMin, double xMax,
                                  double yMin, double yMax,
                                  int maxIterations) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height) {
        double cx = xMin + col * (xMax - xMin) / (width - 1);
        double cy = yMax - row * (yMax - yMin) / (height - 1);

        d_image[row * width + col] = gpuEscapeTime(cx, cy, maxIterations);
    }
}

void saveImage(const std::vector<int>& image, int width, int height, int maxIterations, const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) return;

    file << "P2\n" << width << " " << height << "\n255\n";
    for (int value : image) {
        int color = 255 - (value * 255 / maxIterations);
        file << color << "\n";
    }
    file.close();
}

int main() {
    std::cout << "=== CUDA V2: Comprehensive GPU Benchmarks & Optimization ===" << std::endl;

    const int maxIterations = 1000;
    const double xMin = -2.0;
    const double xMax = 1.0;
    const double yMin = -1.5;
    const double yMax = 1.5;

    // Resolutions to test
    std::vector<int> resolutions = {1024, 2048, 4096, 8192};
    // Block configurations to test (V2 optimization)
    struct BlockConfig {
        int bx, by;
        std::string name;
    };
    std::vector<BlockConfig> blockConfigs = {
        {8, 8, "8x8"},
        {16, 16, "16x16"},
        {32, 32, "32x32"},
        {16, 32, "16x32"}
    };

    // 1. CORRECTNESS VERIFICATION (all resolutions)
    std::cout << "\n=== CORRECTNESS VERIFICATION ===" << std::endl;
    std::cout << "Testing all benchmark resolutions with double precision and --fmad=false" << std::endl;
    std::cout << "Using GPU block configuration: 16x16" << std::endl;

    bool all_resolutions_pass = true;
    int total_pixels_tested = 0;
    long long total_matching = 0;
    long long total_mismatching = 0;

    for (int res : resolutions) {
        std::cout << "\n--- Correctness Verification (" << res << "x" << res << ") ---" << std::endl;

        size_t size = (size_t)res * res * sizeof(int);
        std::vector<int> cpu_image(res * res);
        std::vector<int> gpu_image(res * res);

        // CPU reference calculation
        auto cpu_start = std::chrono::steady_clock::now();
        for (int row = 0; row < res; row++) {
            for (int col = 0; col < res; col++) {
                double cx = xMin + col * (xMax - xMin) / (res - 1);
                double cy = yMax - row * (yMax - yMin) / (res - 1);
                cpu_image[row * res + col] = cpuEscapeTime(cx, cy, maxIterations);
            }
        }
        auto cpu_end = std::chrono::steady_clock::now();
        double cpu_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();
        std::cout << "CPU calculation time: " << cpu_ms << " ms" << std::endl;

        // GPU calculation
        int* d_img = nullptr;
        cudaError_t alloc_err = cudaMalloc(&d_img, size);
        if (alloc_err != cudaSuccess) {
            std::cerr << "WARNING: cudaMalloc failed for correctness test (" << res << "x" << res
                      << "): " << cudaGetErrorString(alloc_err) << std::endl;
            std::cout << "Skipping this resolution for correctness test." << std::endl;
            all_resolutions_pass = false;
            continue;
        }

        dim3 block(16, 16);
        dim3 grid((res + block.x - 1) / block.x, (res + block.y - 1) / block.y);

        auto gpu_start = std::chrono::steady_clock::now();
        mandelbrotKernel<<<grid, block>>>(d_img, res, res, xMin, xMax, yMin, yMax, maxIterations);
        cudaError_t kernel_err = cudaDeviceSynchronize();
        auto gpu_end = std::chrono::steady_clock::now();

        if (kernel_err != cudaSuccess) {
            std::cerr << "Kernel execution failed for correctness test (" << res << "x" << res
                      << "): " << cudaGetErrorString(kernel_err) << std::endl;
            cudaFree(d_img);
            all_resolutions_pass = false;
            continue;
        }

        double gpu_ms = std::chrono::duration<double, std::milli>(gpu_end - gpu_start).count();
        std::cout << "GPU calculation time: " << gpu_ms << " ms" << std::endl;

        // Copy and compare
        cudaError_t copy_err = cudaMemcpy(gpu_image.data(), d_img, size, cudaMemcpyDeviceToHost);
        cudaFree(d_img);

        if (copy_err != cudaSuccess) {
            std::cerr << "cudaMemcpy failed for correctness test (" << res << "x" << res
                      << "): " << cudaGetErrorString(copy_err) << std::endl;
            all_resolutions_pass = false;
            continue;
        }

        // Pixel-by-pixel comparison
        long long matching = 0;
        long long mismatching = 0;
        int max_diff = 0;
        std::vector<std::string> diff_examples;

        for (int i = 0; i < res * res; i++) {
            int diff = std::abs(cpu_image[i] - gpu_image[i]);
            if (diff == 0) {
                matching++;
            } else {
                mismatching++;
                if (diff > max_diff) max_diff = diff;
                if (diff_examples.size() < 3 && mismatching <= 100) {  // Limit examples
                    int r = i / res;
                    int c = i % res;
                    diff_examples.push_back("Pixel (" + std::to_string(c) + "," + std::to_string(r) +
                                            "): CPU=" + std::to_string(cpu_image[i]) +
                                            ", GPU=" + std::to_string(gpu_image[i]));
                }
            }
        }

        total_pixels_tested += res * res;
        total_matching += matching;
        total_mismatching += mismatching;

        double match_percent = (double)matching / (res * res) * 100.0;
        std::cout << "Matching pixels: " << matching << " (" << match_percent << "%)" << std::endl;
        std::cout << "Mismatching pixels: " << mismatching << std::endl;
        std::cout << "Max absolute difference: " << max_diff << std::endl;

        bool resolution_pass = (mismatching == 0);
        if (resolution_pass) {
            std::cout << "STATUS: PASS" << std::endl;
        } else {
            std::cout << "STATUS: FAIL - " << mismatching << " pixels differ" << std::endl;
            if (mismatching <= 10) {
                for (const auto& ex : diff_examples) std::cout << "  " << ex << std::endl;
            } else {
                std::cout << "  (showing first " << diff_examples.size() << " mismatches)" << std::endl;
                for (const auto& ex : diff_examples) std::cout << "  " << ex << std::endl;
            }
            all_resolutions_pass = false;
        }
    }

    // Final summary
    std::cout << "\n=== CORRECTNESS VERIFICATION SUMMARY ===" << std::endl;
    std::cout << "Total pixels tested: " << total_pixels_tested << std::endl;
    std::cout << "Total matching pixels: " << total_matching << " ("
              << (total_pixels_tested > 0 ? (double)total_matching / total_pixels_tested * 100.0 : 0.0)
              << "%)" << std::endl;
    std::cout << "Total mismatching pixels: " << total_mismatching << std::endl;

    if (all_resolutions_pass) {
        std::cout << "\n✅ FINAL STATUS: ALL RESOLUTIONS PASS - CPU and GPU results are IDENTICAL!" << std::endl;
    } else {
        std::cout << "\n❌ FINAL STATUS: FAIL - Some resolutions have mismatching pixels." << std::endl;
        std::cout << "   Differences may be due to float/double FMA or rounding with --fmad=false." << std::endl;
    }

    // 2. Open benchmark CSV files
    std::ofstream v1_csv("results/gpu_v1_benchmark.csv");
    v1_csv << "version,optimization,width,height,max_iterations,threads,run,kernel_time_ms,total_gpu_time_ms\n";

    std::ofstream v2_csv("results/gpu_v2_benchmark.csv");
    v2_csv << "version,block_size,width,height,max_iterations,run,kernel_time_ms,kernel_time_median\n";

    std::ofstream timing_csv("profiling/gpu_timing_breakdown.csv");
    timing_csv << "width,height,block_size,alloc_ms,kernel_ms,copy_ms,total_ms\n";

    // 3. Run Benchmarks across resolutions and block configs
    const int runs = 3;

    for (int res : resolutions) {
        std::cout << "\n----------------------------------------" << std::endl;
        std::cout << "Testing Resolution: " << res << "x" << res << std::endl;
        std::cout << "----------------------------------------" << std::endl;

        size_t size = (size_t)res * res * sizeof(int);
        std::vector<int> h_img(res * res);

        // ========== ALLOCATION (once per resolution) ==========
        int* d_img = nullptr;
        auto t_alloc_start = std::chrono::steady_clock::now();
        cudaError_t alloc_err = cudaMalloc(&d_img, size);
        auto t_alloc_end = std::chrono::steady_clock::now();
        double alloc_ms = std::chrono::duration<double, std::milli>(t_alloc_end - t_alloc_start).count();

        if (alloc_err != cudaSuccess) {
            std::cerr << "WARNING: cudaMalloc failed for resolution " << res << "x" << res
                      << " (" << cudaGetErrorString(alloc_err) << "). Skipping this resolution." << std::endl;
            continue;
        }

        // ========== WARMUP (not measured) ==========
        dim3 warmup_block(16, 16);
        dim3 warmup_grid((res + warmup_block.x - 1) / warmup_block.x, (res + warmup_block.y - 1) / warmup_block.y);
        mandelbrotKernel<<<warmup_grid, warmup_block>>>(d_img, res, res, xMin, xMax, yMin, yMax, maxIterations);
        cudaError_t warmup_sync = cudaDeviceSynchronize();
        if (warmup_sync != cudaSuccess) {
            std::cerr << "Warmup kernel failed: " << cudaGetErrorString(warmup_sync) << std::endl;
            cudaFree(d_img);
            continue;
        }

        for (const auto& cfg : blockConfigs) {
            dim3 block(cfg.bx, cfg.by);
            dim3 grid((res + block.x - 1) / block.x, (res + block.y - 1) / block.y);

            // ========== KERNEL TIMING (3 runs for reproducibility) ==========
            cudaEvent_t startKernel = nullptr, stopKernel = nullptr;

            cudaError_t ev_err = cudaEventCreate(&startKernel);
            if (ev_err != cudaSuccess) {
                std::cerr << "cudaEventCreate(startKernel) failed: " << cudaGetErrorString(ev_err) << std::endl;
                continue;
            }
            ev_err = cudaEventCreate(&stopKernel);
            if (ev_err != cudaSuccess) {
                std::cerr << "cudaEventCreate(stopKernel) failed: " << cudaGetErrorString(ev_err) << std::endl;
                cudaEventDestroy(startKernel);
                continue;
            }

            std::vector<float> k_times(runs);
            bool kernel_ok = true;

            for (int r = 0; r < runs && kernel_ok; r++) {
                cudaEventRecord(startKernel);
                mandelbrotKernel<<<grid, block>>>(d_img, res, res, xMin, xMax, yMin, yMax, maxIterations);
                cudaError_t kernel_launch_err = cudaGetLastError();
                if (kernel_launch_err != cudaSuccess) {
                    std::cerr << "Kernel launch run " << r << " failed: " << cudaGetErrorString(kernel_launch_err) << std::endl;
                    kernel_ok = false;
                    break;
                }
                cudaEventRecord(stopKernel);
                cudaError_t sync_err = cudaEventSynchronize(stopKernel);
                if (sync_err != cudaSuccess) {
                    std::cerr << "Kernel sync run " << r << " failed: " << cudaGetErrorString(sync_err) << std::endl;
                    kernel_ok = false;
                    break;
                }
                cudaError_t kernel_err = cudaGetLastError();
                if (kernel_err != cudaSuccess) {
                    std::cerr << "Kernel execution run " << r << " failed: " << cudaGetErrorString(kernel_err) << std::endl;
                    kernel_ok = false;
                    break;
                }
                cudaEventElapsedTime(&k_times[r], startKernel, stopKernel);
            }

            cudaEventDestroy(startKernel);
            cudaEventDestroy(stopKernel);

            if (!kernel_ok) {
                continue;
            }

            // Sort and get median
            std::sort(k_times.begin(), k_times.end());
            float median_kernel = k_times[runs / 2];

            // ========== COPY D->H timing ==========
            auto t_copy_start = std::chrono::steady_clock::now();
            cudaError_t copy_err = cudaMemcpy(h_img.data(), d_img, size, cudaMemcpyDeviceToHost);
            auto t_copy_end = std::chrono::steady_clock::now();
            double copy_ms = std::chrono::duration<double, std::milli>(t_copy_end - t_copy_start).count();

            if (copy_err != cudaSuccess) {
                std::cerr << "cudaMemcpy D->H failed: " << cudaGetErrorString(copy_err) << std::endl;
                continue;
            }

            // ========== TOTAL TIME (alloc + median_kernel + copy) ==========
            double total_ms = alloc_ms + median_kernel + copy_ms;

            std::cout << "  Block [" << cfg.name << "] -> Kernel median: " << median_kernel
                      << " ms | Copy D->H: " << copy_ms << " ms | Total: " << total_ms << " ms" << std::endl;

            // Write V2 CSV (all 3 runs + median in separate column)
            for (int r = 0; r < runs; r++) {
                v2_csv << "gpu_v2," << cfg.name << "," << res << "," << res << "," << maxIterations
                       << "," << (r+1) << "," << k_times[r] << "," << median_kernel << "\n";
            }

            // Write V1 CSV (if using default 16x16)
            if (cfg.name == "16x16") {
                for (int r = 0; r < runs; r++) {
                    v1_csv << "gpu_v1,O3," << res << "," << res << "," << maxIterations << ",1,"
                           << (r+1) << "," << k_times[r] << "," << (k_times[r] + copy_ms) << "\n";
                }
            }

            // Write timing breakdown
            timing_csv << res << "," << res << "," << cfg.name << "," << alloc_ms << ","
                       << median_kernel << "," << copy_ms << "," << total_ms << "\n";

            // Save PGM for 1024x1024 or 4096x4096 as reference
            if (res == 1024) {
                saveImage(h_img, res, res, maxIterations, "results/mandelbrot_gpu_v2_1024.pgm");
            } else if (res == 4096) {
                saveImage(h_img, res, res, maxIterations, "results/mandelbrot_gpu_v2_4096.pgm");
            }
        }

        cudaFree(d_img);
    }

    v1_csv.close();
    v2_csv.close();
    timing_csv.close();

    std::cout << "\n=== Benchmarks and Optimization Complete ===" << std::endl;
    std::cout << "Results saved to results/gpu_v1_benchmark.csv, results/gpu_v2_benchmark.csv" << std::endl;
    std::cout << "Timing breakdown saved to profiling/gpu_timing_breakdown.csv" << std::endl;

    return 0;
}
