# dtaidistance-rs

[![Crates.io](https://img.shields.io/crates/v/dtaidistance-rs.svg)](https://crates.io/crates/dtaidistance-rs)
[![Docs.rs](https://docs.rs/dtaidistance-rs/badge.svg)](https://docs.rs/dtaidistance-rs)
[![CI](https://github.com/FijianFloorKarate/dtaidistance-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/FijianFloorKarate/dtaidistance-rs/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![MSRV](https://img.shields.io/badge/rustc-1.85+-orange.svg)](Cargo.toml)

A Rust port of the generic **Dynamic Time Warping (DTW)** algorithms in
[dtaidistance](https://github.com/wannesm/dtaidistance) by Wannes Meert and the
KU Leuven DTAI Research Group, with optional **PyO3/maturin Python bindings**
that are a drop-in mirror of `from dtaidistance import dtw, dtw_ndim`.

- **Same results as dtaidistance.** The dynamic programs are line-by-line ports of
  `dtaidistance/dtw.py`: same window boundaries, squared penalty, psi relaxation,
  `max_step` / `max_dist` / `max_length_diff`, pruning, `(n+1)×(m+1)` warping-paths
  layout (`inf` init, sqrt-ed values, `-1` for psi-relaxed cells) and `best_path`
  tie-breaking.
- **Fast.** About 2–2.5× faster than dtaidistance's C library for single pairs, and
  4× faster than its OpenMP distance matrix (rayon).
- **Pure safe Rust.** The only dependency is `rayon`, and it's optional. Python bindings sit behind a feature flag.

## Rust quick start

```toml
[dependencies]
dtaidistance-rs = "0.1"
```

```rust
use dtaidistance_rs::{dtw, dtw_ndim, Settings};

let s1 = [0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 0.0, 0.0];
let s2 = [0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

// Plain DTW (O(m) memory)
let d = dtw::distance(&s1, &s2, &Settings::default());

// Constrained DTW: window, squared penalty, psi relaxation, pruning
let settings = Settings::new().with_window(3).with_penalty(0.1).with_psi(1).with_pruning(true);
let d_constrained = dtw::distance(&s1, &s2, &settings);

// Full warping-paths matrix (shape (n+1, m+1)) and the optimal path
let (d2, paths) = dtw::warping_paths(&s1, &s2, &Settings::default());
let path: Vec<(usize, usize)> = dtw::best_path(&paths);
let same_path = dtw::warping_path(&s1, &s2, &Settings::default());

// Parallel distance matrix (square, symmetric, zero diagonal)
let series = vec![s1.to_vec(), s2.to_vec(), vec![1.0, 2.0, 3.0]];
let m: Vec<Vec<f64>> = dtw::distance_matrix_fast(&series, &Settings::default());

// N-D (dependent DTW): flat row-major buffers + number of dimensions
let a = dtw_ndim::flatten(&[[0.0, 0.0], [0.0, 1.0], [2.0, 1.0]]);
let b = dtw_ndim::flatten(&[[0.0, 0.0], [2.0, 1.0], [0.0, 1.0], [0.0, 0.5]]);
let d_nd = dtw_ndim::distance(&a, &b, 2, &Settings::default());
```

### Cargo features

| Feature | Default | Description |
|---|:---:|---|
| `parallel` | ✓ | rayon-parallel `distance_matrix` / `distance_matrix_fast` |
| `python` | | PyO3 + NumPy bindings (`dtaidistance_rs._dtaidistance_rs`) |
| `extension-module` | | `python` + `pyo3/extension-module` (used by maturin) |

`cargo test` and `cargo clippy --all-targets -- -D warnings` work without a Python
toolchain. Only maturin enables the `python` features (see `pyproject.toml`).

## Python quick start

```bash
pip install maturin
maturin develop --release      # inside a virtualenv with numpy installed
```

```python
import numpy as np
from dtaidistance_rs import dtw, dtw_ndim   # same API as: from dtaidistance import dtw, dtw_ndim

s1 = np.array([0, 0, 1, 2, 1, 0, 1, 0, 0], dtype=np.double)
s2 = [0, 1, 2, 0, 0, 0, 0, 0, 0]               # lists / int / float32 arrays are fine too

d = dtw.distance(s1, s2, window=3, penalty=0.1, psi=1)
d, paths = dtw.warping_paths(s1, s2)           # (float, numpy.ndarray of shape (10, 10))
path = dtw.best_path(paths)                    # [(0, 0), (1, 0), ...]
path = dtw.warping_path(s1, s2)
m = dtw.distance_matrix([s1, s2, s1[::2]], parallel=True)   # numpy (3, 3)

x = np.random.rand(100, 3); y = np.random.rand(120, 3)
d = dtw_ndim.distance(x, y, window=10)
d, paths = dtw_ndim.warping_paths(x, y, psi=2)
```

Signatures match dtaidistance (`window=None, max_dist=None, use_pruning=False,
max_step=None, max_length_diff=None, penalty=None, psi=None`). `psi` can be an int
or a `(begin1, end1, begin2, end2)` tuple. All heavy work runs with the GIL released.

## Feature coverage

| dtaidistance | Rust | Python (`dtaidistance_rs`) |
|---|---|---|
| `dtw.distance` / `distance_fast` | `dtw::distance` | `dtw.distance` / `distance_fast` |
| `dtw.warping_paths` (`psi_neg`, `keep_int_repr`) | `dtw::warping_paths`, `warping_paths_with` | `dtw.warping_paths` (`psi_neg`) |
| `dtw.best_path` (`penalty`, `dtw_settings`) | `dtw::best_path`, `best_path_with_penalty`, `best_path_with_psi` | `dtw.best_path` (`penalty`) |
| `dtw.warping_path` (`include_distance`) | `dtw::warping_path`, `warping_path_with_distance` | `dtw.warping_path` |
| `dtw.distance_matrix` / `_fast` (`compact`) | `dtw::distance_matrix`, `_fast`, `_serial`, `_compact` | `dtw.distance_matrix` / `_fast` (`parallel`, `compact`) |
| `dtw.ub_euclidean` | `dtw::ub_euclidean` | `dtw.ub_euclidean` |
| `dtw_ndim.*` (dependent DTW) | `dtw_ndim::*` | `dtw_ndim.*` |
| window, max_dist, max_step, max_length_diff, penalty, psi, use_pruning | ✓ | ✓ |
| `inner_dist='euclidean'`, `block`, `only_triu`, `use_mp`, subsequence / barycenter / clustering | – | – |

## Parity with dtaidistance

`tests/test_parity.py` (run with `pytest -v`) compares against **dtaidistance 2.5.1**.
The reference is the pure-Python implementation (`use_c=False`, the default), and the
C implementation (`use_c=True`) is used as a bitwise reference. The tests cover 1-D
equal and unequal lengths from 10 to 500, `window` ∈ {None, 5, 20, 50},
`penalty` ∈ {None, 0.1, 0.5, 2.0}, `psi` ∈ {None, 0, 3, (2, 3, 1, 4)}, `max_dist`,
`max_step`, `max_length_diff` and `use_pruning`. They also cover integer-valued
series with many ties, N-D with d ∈ {2, 3, 5, 8, 10}, and distance matrices of 15
series (1-D and N-D).

| Check | Cases | Exact match |
|---|---:|---:|
| `distance` values (1-D and N-D) | 681 | 681 (100%, bit-identical) |
| `warping_paths` matrices (values, `inf` mask, `-1` psi mask) | 416 | 384 bit-identical, the rest within 1 ulp |
| `best_path` / `warping_path`, tuple-for-tuple | 876 | **876 (100%)** |
| `distance_matrix` (15 series, 1-D and N-D, serial and parallel) | 39 | 39 (100%, bit-identical) |
| Bitwise against dtaidistance C (`use_c=True`) | 48 | 48 (100%) |
| **Max abs diff / max rel diff** | | **5.7e-14 / 3.1e-16** |

The suite has 218 pytest tests in total, plus 24 Rust unit tests and 4 doctests (one of them is this README).

Notes:

- **Paths match tuple-for-tuple (100%)**, including `best_path` tie-breaking:
  `numpy.argmin` order, which is diagonal, then up, then left.
- Matrices that aren't bit-identical differ by at most 1 ulp per cell. Pure-Python
  dtaidistance computes `(x - y) ** 2` on scalars through libm `pow(x, 2)`, and on
  glibc that is 1 ulp away from the correctly-rounded `x * x` for about 0.1% of inputs.
  dtaidistance's C library, NumPy's vectorised `**2` and this crate all use `x * x`.
  Every result is **bit-identical to the dtaidistance C implementation**.
- On Linux all C comparisons are bit-identical; on Windows, MSVC's C build contracts FMA in N-D sums, so N-D C comparisons agree within ~3e-16 relative.
- Where dtaidistance's pure-Python and C versions disagree, this crate follows pure
  Python, because that is the documented default. Examples are `max_dist` and
  `max_length_diff` in `warping_paths`, and `warping_path` with a penalty: C
  backtracks with the penalty, while Python's `best_path` doesn't.
- Behaviour differs only on degenerate inputs, where upstream raises or returns
  inconsistent values:
  - `window=0` means no window, as upstream documents and as its C version does.
  - A psi end-relaxation wider than the window band gives the `warping_paths` value.
    Upstream Python `distance` raises `ValueError` there, and C returns `0.0`.
  - `warping_paths` supports `max_step`. Upstream pure Python raises `AttributeError`.
  - psi values larger than the series are clamped.
  - Empty series give `inf`.

## Benchmarks

`python benchmarks/bench.py` takes best-of-N wall-clock times on random-walk series, with
no window unless stated. Times are per call.

**Hardware:** Intel® Xeon® Processor (KVM, AVX-512), 8 vCPU, 16 MiB L2, Linux 6.12  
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

The pure-Python column is dtaidistance's default (`use_c=False`). The parallel distance-matrix rows compare rayon against dtaidistance's OpenMP `distance_matrix_fast` (8 threads each). The Rust timings include the Python-binding overhead (argument conversion and NumPy allocation).

## License and credits

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE).

- Copyright 2016-2018 KU Leuven, DTAI Research Group (Wannes Meert et al.)
- Copyright (c) 2026 Preston Cook (Rust port)

This crate is a port of [dtaidistance](https://github.com/wannesm/dtaidistance)
(Apache-2.0). All credit for the algorithms and their design goes to **Wannes Meert**
and the **KU Leuven DTAI Research Group**. If you use DTW in research, please cite
dtaidistance:

> Wannes Meert, Kilian Hendrickx, Toon Van Craenendonck, Pieter Robberechts, Hendrik
> Blockeel & Jesse Davis. *DTAIDistance* (Version v2). Zenodo.
> <http://doi.org/10.5281/zenodo.5901139>
