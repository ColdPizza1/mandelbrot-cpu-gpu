#include <iostream>
#include <omp.h>

int main() {
    std::cout << "Available threads: "
              << omp_get_max_threads() << '\n';

    #pragma omp parallel
    {
        #pragma omp critical
        {
            std::cout << "Hello from thread: "
                      << omp_get_thread_num() << '\n';
        }
    }

    return 0;
}
