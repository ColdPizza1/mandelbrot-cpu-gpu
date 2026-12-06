# CPU V2 - OpenMP Static

## Implementation

Parallelization of the outer loop using OpenMP:
#pragma omp parallel for schedule(static)

## Configuration

- Resolution: 1024 x 1024
- Maximum iterations: 1000
- Threads: 4
- Compiler optimization: -O3

## Results

Sequential median: 392.939 ms
Static median: 190.315 ms
Speedup: 2.06x
Efficiency: 51.62%

## Profiling

Threads 1 and 2 performed approximately 97% of all iterations.
The maximum workload was 33.18 times greater than the minimum.

## Correctness

The generated PGM image is identical to the sequential image.

## Conclusion

Static scheduling improves performance but causes significant
load imbalance. Dynamic scheduling is selected for the next
optimization.
