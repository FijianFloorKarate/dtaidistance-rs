Hardware: Intel(R) Xeon(R) Processor, 8 vCPU, Linux 6.12.115+  
Python 3.13.5, numpy 2.5.5, dtaidistance 2.5.1 (C: True, OpenMP: True), dtaidistance_rs 0.1.0

| Workload | dtaidistance (pure Python) | dtaidistance (C, `use_c=True`) | dtaidistance_rs | speedup vs Python | speedup vs C |
|---|---:|---:|---:|---:|---:|
| 1-D distance, n=200 | 28.48 ms | 196.5 µs | 91.5 µs | 311.4× | 2.1× |
| 1-D distance, n=1000 | 832.07 ms | 4.83 ms | 2.31 ms | 359.8× | 2.1× |
| 1-D distance, n=2000 | 3.22 s | 19.33 ms | 9.27 ms | 347.5× | 2.1× |
| 1-D warping_paths, n=200 | 33.05 ms | 338.4 µs | 122.5 µs | 269.8× | 2.8× |
| 1-D warping_paths, n=1000 | 867.03 ms | 8.48 ms | 3.39 ms | 255.7× | 2.5× |
| 1-D warping_paths, n=2000 | 3.62 s | 34.75 ms | 13.75 ms | 263.3× | 2.5× |
| 1-D distance, n=1000, window=50, psi=5 | 70.14 ms | 407.8 µs | 188.5 µs | 372.1× | 2.2× |
| 1-D warping_path, n=1000 | 886.40 ms | 6.34 ms | 3.47 ms | 255.6× | 1.8× |
| N-D (d=3) distance, n=500 | 747.42 ms | 1.21 ms | 983.8 µs | 759.7× | 1.2× |
| N-D (d=3) warping_paths, n=500 | 827.49 ms | 2.11 ms | 1.23 ms | 673.4× | 1.7× |
| N-D (d=3) distance, n=1500 | 7.14 s | 10.93 ms | 8.85 ms | 806.1× | 1.2× |
| N-D (d=3) warping_paths, n=1500 | 7.37 s | 19.14 ms | 11.29 ms | 652.7× | 1.7× |
| distance_matrix 50×200 (serial) | 36.38 s | 225.62 ms | 110.64 ms | 328.8× | 2.0× |
| distance_matrix 50×200 (parallel; C=OpenMP) | — | 60.08 ms | 14.28 ms | — | 4.2× |
| N-D (d=3) distance_matrix 50×200 (parallel) | — | 61.67 ms | 25.86 ms | — | 2.4× |
