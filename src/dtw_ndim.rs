//! Dependent Dynamic Time Warping (DTW_D) for N-dimensional series
//! (port of `dtaidistance.dtw_ndim`).
//!
//! A series of length `n` with `d` dimensions is passed as a flat row-major
//! slice of length `n * d` (the memory layout of a C-contiguous NumPy array of
//! shape `(n, d)`) together with `ndim = d`. Use [`flatten`] to build such a
//! buffer from rows.
//!
//! The inner distance between two points is the squared Euclidean distance,
//! summed exactly like `numpy.sum((x - y) ** 2)` (NumPy's pairwise summation),
//! so results are bit-identical to dtaidistance.
//!
//! ```
//! use dtaidistance_rs::{dtw_ndim, Settings};
//!
//! let s1 = dtw_ndim::flatten(&[[0.0, 0.0], [0.0, 1.0], [2.0, 1.0], [0.0, 1.0], [0.0, 0.0]]);
//! let s2 = dtw_ndim::flatten(&[[0.0, 0.0], [2.0, 1.0], [0.0, 1.0], [0.0, 0.5], [0.0, 0.0]]);
//! let d = dtw_ndim::distance(&s1, &s2, 2, &Settings::default());
//! assert!((d - 1.118033988749895).abs() < 1e-15);
//! ```

pub use crate::core::WarpingPaths;
use crate::core::{best_path_core, best_path_settings, distance_core, warping_paths_core};
use crate::matrix;
use crate::settings::{Resolved, Settings};

/// Flatten rows of equal length into a row-major buffer.
/// Panics if the rows have different lengths.
pub fn flatten<R: AsRef<[f64]>>(rows: &[R]) -> Vec<f64> {
    let d = rows.first().map_or(0, |r| r.as_ref().len());
    let mut out = Vec::with_capacity(rows.len() * d);
    for r in rows {
        let r = r.as_ref();
        assert_eq!(r.len(), d, "all rows must have the same dimension");
        out.extend_from_slice(r);
    }
    out
}

/// NumPy's pairwise summation (`pairwise_sum_DOUBLE`) of `(x - y)^2`.
#[inline]
fn pairwise_sq(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    if n < 8 {
        let mut res = 0.0;
        for k in 0..n {
            let d = x[k] - y[k];
            res += d * d;
        }
        res
    } else if n <= 128 {
        let sqd = |k: usize| {
            let d = x[k] - y[k];
            d * d
        };
        let mut r = [0.0f64; 8];
        for (k, rk) in r.iter_mut().enumerate() {
            *rk = sqd(k);
        }
        let mut i = 8;
        while i < n - (n % 8) {
            for (k, rk) in r.iter_mut().enumerate() {
                *rk += sqd(i + k);
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += sqd(i);
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sq(&x[..n2], &y[..n2]) + pairwise_sq(&x[n2..], &y[n2..])
    }
}

/// Squared Euclidean distance between two points (as `numpy.sum((x-y)**2)`).
#[inline]
pub fn sq_euclidean(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    0.0 + pairwise_sq(x, y)
}

#[inline]
fn point(s: &[f64], i: usize, ndim: usize) -> &[f64] {
    &s[i * ndim..(i + 1) * ndim]
}

fn check(s: &[f64], ndim: usize) -> usize {
    assert!(ndim > 0, "ndim must be > 0");
    assert_eq!(
        s.len() % ndim,
        0,
        "series length ({}) is not a multiple of ndim ({ndim})",
        s.len()
    );
    s.len() / ndim
}

/// Euclidean upper bound for N-D series (port of `dtaidistance.ed.distance(..., use_ndim=True)`).
pub fn ub_euclidean(s1: &[f64], s2: &[f64], ndim: usize) -> f64 {
    let (r, c) = (check(s1, ndim), check(s2, ndim));
    let n = r.min(c);
    let mut ub = 0.0;
    for i in 0..n {
        ub += sq_euclidean(point(s1, i, ndim), point(s2, i, ndim));
    }
    if n > 0 {
        if r > c {
            for i in n..r {
                ub += sq_euclidean(point(s1, i, ndim), point(s2, n - 1, ndim));
            }
        } else if r < c {
            for j in n..c {
                ub += sq_euclidean(point(s1, n - 1, ndim), point(s2, j, ndim));
            }
        }
    }
    ub.sqrt()
}

fn resolve(s1: &[f64], s2: &[f64], ndim: usize, settings: &Settings) -> (usize, usize, Resolved) {
    let (r, c) = (check(s1, ndim), check(s2, ndim));
    let res = Resolved::new(settings, r, c, || ub_euclidean(s1, s2, ndim));
    (r, c, res)
}

/// Dependent DTW distance between two N-D series (flat row-major, `ndim` columns).
/// Same semantics as `dtaidistance.dtw_ndim.distance`.
pub fn distance(s1: &[f64], s2: &[f64], ndim: usize, settings: &Settings) -> f64 {
    let (r, c, s) = resolve(s1, s2, ndim, settings);
    if ndim == 1 {
        return distance_core(r, c, &s, |i, j| {
            let d = s1[i] - s2[j];
            d * d
        });
    }
    distance_core(r, c, &s, |i, j| {
        sq_euclidean(point(s1, i, ndim), point(s2, j, ndim))
    })
}

/// Alias of [`distance`].
pub fn distance_fast(s1: &[f64], s2: &[f64], ndim: usize, settings: &Settings) -> f64 {
    distance(s1, s2, ndim, settings)
}

/// Distance and full warping-paths matrix (see [`crate::dtw::warping_paths`]).
pub fn warping_paths(
    s1: &[f64],
    s2: &[f64],
    ndim: usize,
    settings: &Settings,
) -> (f64, WarpingPaths) {
    warping_paths_with(s1, s2, ndim, settings, true, false)
}

/// [`warping_paths`] with the `psi_neg` and `keep_int_repr` flags.
pub fn warping_paths_with(
    s1: &[f64],
    s2: &[f64],
    ndim: usize,
    settings: &Settings,
    psi_neg: bool,
    keep_int_repr: bool,
) -> (f64, WarpingPaths) {
    let (r, c, s) = resolve(s1, s2, ndim, settings);
    warping_paths_core(r, c, &s, psi_neg, keep_int_repr, |i, j| {
        sq_euclidean(point(s1, i, ndim), point(s2, j, ndim))
    })
}

/// Same as [`crate::dtw::best_path`].
pub fn best_path(paths: &WarpingPaths) -> Vec<(usize, usize)> {
    best_path_core(paths, None, 0.0)
}

/// Same as [`crate::dtw::best_path_with_psi`].
pub fn best_path_with_psi(paths: &WarpingPaths, settings: &Settings) -> Vec<(usize, usize)> {
    best_path_settings(paths, settings)
}

/// Warping path between two N-D series (port of `dtaidistance.dtw_ndim.warping_path`).
pub fn warping_path(
    s1: &[f64],
    s2: &[f64],
    ndim: usize,
    settings: &Settings,
) -> Vec<(usize, usize)> {
    warping_path_with_distance(s1, s2, ndim, settings).0
}

/// [`warping_path`] that also returns the distance.
pub fn warping_path_with_distance(
    s1: &[f64],
    s2: &[f64],
    ndim: usize,
    settings: &Settings,
) -> (Vec<(usize, usize)>, f64) {
    let (r, c, s) = resolve(s1, s2, ndim, settings);
    if s.length_diff_exceeded(r, c) {
        return (Vec::new(), f64::INFINITY);
    }
    let (d, paths) = warping_paths(s1, s2, ndim, settings);
    (best_path_settings(&paths, settings), d)
}

/// Condensed upper-triangular distance array for N-D series.
pub fn distance_matrix_compact<S: AsRef<[f64]> + Sync>(
    series: &[S],
    ndim: usize,
    settings: &Settings,
    parallel: bool,
) -> Vec<f64> {
    for s in series {
        check(s.as_ref(), ndim);
    }
    matrix::condensed(series.len(), parallel, |r, c| {
        distance(series[r].as_ref(), series[c].as_ref(), ndim, settings)
    })
}

/// Full square distance matrix for N-D series (parallel with the `parallel` feature).
pub fn distance_matrix<S: AsRef<[f64]> + Sync>(
    series: &[S],
    ndim: usize,
    settings: &Settings,
) -> Vec<Vec<f64>> {
    let d = distance_matrix_compact(series, ndim, settings, cfg!(feature = "parallel"));
    matrix::distances_array_to_matrix(&d, series.len())
}

/// Single-threaded [`distance_matrix`].
pub fn distance_matrix_serial<S: AsRef<[f64]> + Sync>(
    series: &[S],
    ndim: usize,
    settings: &Settings,
) -> Vec<Vec<f64>> {
    let d = distance_matrix_compact(series, ndim, settings, false);
    matrix::distances_array_to_matrix(&d, series.len())
}

/// Parallel distance matrix (rayon), counterpart of `dtw_ndim.distance_matrix_fast`.
pub fn distance_matrix_fast<S: AsRef<[f64]> + Sync>(
    series: &[S],
    ndim: usize,
    settings: &Settings,
) -> Vec<Vec<f64>> {
    let d = distance_matrix_compact(series, ndim, settings, true);
    matrix::distances_array_to_matrix(&d, series.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtw;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    #[test]
    fn doc_example() {
        let s1 = flatten(&[[0.0, 0.0], [0.0, 1.0], [2.0, 1.0], [0.0, 1.0], [0.0, 0.0]]);
        let s2 = flatten(&[[0.0, 0.0], [2.0, 1.0], [0.0, 1.0], [0.0, 0.5], [0.0, 0.0]]);
        let d = distance(&s1, &s2, 2, &Settings::default());
        assert!((d - 1.118033988749895).abs() < 1e-15);
        let (d2, wp) = warping_paths(&s1, &s2, 2, &Settings::default());
        assert_eq!(d, d2);
        assert_eq!(wp.shape(), (6, 6));
        let p = warping_path(&s1, &s2, 2, &Settings::default());
        assert_eq!(p.first(), Some(&(0, 0)));
        assert_eq!(p.last(), Some(&(4, 4)));
        assert_eq!(
            best_path(&wp),
            best_path_with_psi(&wp, &Settings::default())
        );
    }

    #[test]
    fn ndim1_equals_1d() {
        let mut seed = 11u64;
        let a: Vec<f64> = (0..33).map(|_| lcg(&mut seed)).collect();
        let b: Vec<f64> = (0..27).map(|_| lcg(&mut seed)).collect();
        for st in [
            Settings::default(),
            Settings::new().with_window(4).with_penalty(0.3),
            Settings::new().with_psi(3),
            Settings::new().with_pruning(true),
        ] {
            assert_eq!(distance(&a, &b, 1, &st), dtw::distance(&a, &b, &st));
            assert_eq!(
                warping_paths(&a, &b, 1, &st).1,
                dtw::warping_paths(&a, &b, &st).1
            );
            assert_eq!(warping_path(&a, &b, 1, &st), dtw::warping_path(&a, &b, &st));
        }
    }

    #[test]
    fn dtw_d_sums_dimensions() {
        // With identical warping in each dimension, DTW_D of duplicated
        // channels is sqrt(2) * 1-D DTW.
        let mut seed = 5u64;
        let a: Vec<f64> = (0..20).map(|_| lcg(&mut seed)).collect();
        let b: Vec<f64> = (0..25).map(|_| lcg(&mut seed)).collect();
        let a2: Vec<f64> = a.iter().flat_map(|&v| [v, v]).collect();
        let b2: Vec<f64> = b.iter().flat_map(|&v| [v, v]).collect();
        let d1 = dtw::distance(&a, &b, &Settings::default());
        let d2 = distance(&a2, &b2, 2, &Settings::default());
        assert!((d2 - d1 * 2f64.sqrt()).abs() < 1e-9);
    }

    #[test]
    fn pairwise_sum_matches_sequential_for_small_dims() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let y = [0.5, 0.25, 0.0, 1.0, 2.0];
        let seq: f64 = x.iter().zip(&y).map(|(a, b)| (a - b) * (a - b)).sum();
        assert_eq!(sq_euclidean(&x, &y), seq);
        let x: Vec<f64> = (0..300).map(|v| v as f64 * 0.1).collect();
        let y = vec![0.0; 300];
        let exact: f64 = x.iter().map(|v| v * v).sum();
        assert!((sq_euclidean(&x, &y) - exact).abs() < 1e-9);
    }

    #[test]
    fn ndim_matrix_and_ub() {
        let mut seed = 9u64;
        let set: Vec<Vec<f64>> = (0..5)
            .map(|k| (0..(12 + k) * 3).map(|_| lcg(&mut seed)).collect())
            .collect();
        let st = Settings::new().with_window(3);
        let m = distance_matrix(&set, 3, &st);
        assert_eq!(m, distance_matrix_serial(&set, 3, &st));
        assert_eq!(m, distance_matrix_fast(&set, 3, &st));
        assert_eq!(m[1][3], distance(&set[1], &set[3], 3, &st));
        assert_eq!(distance_matrix_compact(&set, 3, &st, false).len(), 10);
        let ub = ub_euclidean(&set[0], &set[1], 3);
        assert!(distance(&set[0], &set[1], 3, &Settings::default()) <= ub + 1e-12);
        let pruned = Settings::new().with_pruning(true);
        assert_eq!(
            distance(&set[0], &set[1], 3, &pruned),
            distance(&set[0], &set[1], 3, &Settings::default())
        );
    }

    #[test]
    #[should_panic(expected = "not a multiple of ndim")]
    fn bad_ndim_panics() {
        distance(&[1.0, 2.0, 3.0], &[1.0, 2.0], 2, &Settings::default());
    }
}
