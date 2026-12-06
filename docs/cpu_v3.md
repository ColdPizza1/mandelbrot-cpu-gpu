
# CPU V3 - OpenMP Dynamic

## Implementation

Dynamic assignment of rows using OpenMP:
#pragma omp parallel for schedule(dynamic, 1)

## Configuration

- Resolution: 1024 x 1024
- Maximum iterations: 1000
- Threads: 4
- Compiler optimization: -O3

## Results

Sequential median: 392.939 ms
Static median: 190.315 ms
Dynamic median: 101.180 ms

Speedup: 3.88x
Efficiency: 97.09%

## Profiling

All four threads performed approximately 45 million iterations.
The maximum workload was only 0.64% greater than the minimum.

## Correctness

The generated PGM image is identical to the sequential image.
The total iteration count matches the Static implementation.

## Conclusion

Dynamic scheduling significantly reduces load imbalance.
Execution time is reduced by 46.84% compared to Static.

Further scheduling and scalability experiments are deferred
to the next project stage.

## Limitations

Sequential benchmarks were performed in an earlier session.
Image comparison and total iteration counts do not guarantee
exact equality of individual pixel iteration counts.
