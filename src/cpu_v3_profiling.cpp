#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <omp.h>

int escapeTime(double cx, double cy, int maxIterations) {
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



void saveImage(const std::vector<int>& image,
               int width, int height, int maxIterations) {

    //std::ofstream file("results/mandelbrot_v1.pgm");
    //std::ofstream file("results/mandelbrot_v2_static.pgm");
    std::ofstream file("results/mandelbrot_v3_profile.pgm");

    if (!file.is_open()) {
        std::cerr << "Error opening file!\n";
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

    std::vector<int> image(width * height);

    const int threads = omp_get_max_threads();
    std::vector<long long> threadIterations(threads, 0);

    //#pragma omp parallel
    //{
    //#pragma omp single
    //std::cout << "Active threads: "
    //          << omp_get_num_threads() << '\n';
    //}

    auto start = std::chrono::steady_clock::now();

   
    
    #pragma omp parallel for schedule(dynamic, 1)
    for (int row = 0; row < height; row++) {
    int threadId = omp_get_thread_num();
    long long rowIterations = 0;

    for (int col = 0; col < width; col++) {

        double cx = xMin + col * (xMax - xMin) / (width - 1);
        double cy = yMax - row * (yMax - yMin) / (height - 1);

        int iterations = escapeTime(cx, cy, maxIterations);

        image[row * width + col] = iterations;
        rowIterations += iterations;
    }

    threadIterations[threadId] += rowIterations;
    }


    auto end = std::chrono::steady_clock::now();


    double elapsed = std::chrono::duration<double, std::milli>(
        end - start
    ).count();

    std::cout << "Calculation time: " << elapsed << " ms\n";
    std::cout << "Calculation completed!\n";
    std::cout << "Pixels: " << image.size() << '\n';

    for (int i = 0; i < threads; i++) {
    std::cout << "Thread " << i << ": "
              << threadIterations[i]
              << " iterations\n";
    }

    saveImage(image, width, height, maxIterations);

    return 0;
}
