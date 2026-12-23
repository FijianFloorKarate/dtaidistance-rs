# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-23

Initial release: a Rust port of the generic DTW algorithms of
[dtaidistance](https://github.com/wannesm/dtaidistance) 2.5.1.

### Added

- `Settings` (builder style, `Default`) with the dtaidistance semantics for
  `window`, `max_dist`, `max_step`, `max_length_diff`, `penalty` (squared
  internally), `psi` relaxation (`with_psi`, `with_psi_4`, `Psi`) and
  `use_pruning` (Euclidean upper bound).
- `dtw` module (1-D): `distance` (O(m) memory), `warping_paths` (full
  `(n+1)×(m+1)` matrix, `-1` for psi-relaxed cells), `warping_paths_with`
  (`psi_neg`, `keep_int_repr`), `best_path`, `best_path_with_psi`,
  `best_path_with_penalty`, `warping_path`, `warping_path_with_distance`,
  `distance_matrix`, `distance_matrix_serial`, `distance_matrix_fast`,
  `distance_matrix_compact`, `ub_euclidean`.
- `dtw_ndim` module: dependent N-D DTW on flat row-major buffers with the same
  API, plus `flatten` and `sq_euclidean` (NumPy pairwise summation for
  bit-identical results).
- `matrix` helpers: condensed ↔ square conversion, `condensed_index`.
- `parallel` feature (default): rayon-parallel distance matrices.
- `python` / `extension-module` features: PyO3 + NumPy bindings packaged with
  maturin as `dtaidistance_rs` with `dtw` and `dtw_ndim` submodules that mirror
  the dtaidistance signatures. The GIL is released during computation.
- Parity test-suite against dtaidistance 2.5.1 (`tests/test_parity.py`) and
  benchmarks (`benchmarks/bench.py`).

### Differences from dtaidistance (degenerate inputs only)

- `window=0` means "no window" (as documented upstream and as in its C
  library; the pure-Python version returns `inf`).
- `distance` with a psi end-relaxation wider than the window band returns the
  well-defined `warping_paths` value (upstream Python raises `ValueError`, C
  returns `0.0` for some lengths).
- `warping_paths` supports `max_step` (upstream pure Python raises
  `AttributeError`; the C version is matched).
- psi values larger than the series length are clamped instead of raising;
  empty series give `inf`.
