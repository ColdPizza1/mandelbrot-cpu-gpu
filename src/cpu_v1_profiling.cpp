#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>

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

    std::ofstream file("results/mandelbrot_v1.pgm");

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
    const int width = 4096;
    const int height = 4096;
    const int maxIterations = 1000;

    const double xMin = -2.0;
    const double xMax = 1.0;
    const double yMin = -1.5;
    const double yMax = 1.5;

    auto t0 = std::chrono::steady_clock::now();

    std::vector<int> image(width * height);

    auto t1 = std::chrono::steady_clock::now();

    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {

            double cx = xMin + col * (xMax - xMin) / (width - 1);
            double cy = yMax - row * (yMax - yMin) / (height - 1);

            image[row * width + col] =
                escapeTime(cx, cy, maxIterations);
        }
    }

    auto t2 = std::chrono::steady_clock::now();

    saveImage(image, width, height, maxIterations);

    auto t3 = std::chrono::steady_clock::now();

    double initTime =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    double computeTime =
        std::chrono::duration<double, std::milli>(t2 - t1).count();

    double saveTime =
        std::chrono::duration<double, std::milli>(t3 - t2).count();

    double totalTime = initTime + computeTime + saveTime;

    std::cout << "Initialization: " << initTime << " ms\n";
    std::cout << "Computation: " << computeTime << " ms\n";
    std::cout << "Saving: " << saveTime << " ms\n";
    std::cout << "Total: " << totalTime << " ms\n";

    std::cout << "Computation share: "
              << computeTime / totalTime * 100.0 << "%\n";

    return 0;
}

