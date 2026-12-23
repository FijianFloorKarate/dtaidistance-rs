//! Dynamic Time Warping for 1-D series (port of `dtaidistance.dtw`).
//!
//! ```
//! use dtaidistance_rs::{dtw, Settings};
//!
//! let s1 = [0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 0.0, 0.0];
//! let s2 = [0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
//! let d = dtw::distance(&s1, &s2, &Settings::default());
//! assert!((d - 2f64.sqrt()).abs() < 1e-12);
//!
//! let (d2, paths) = dtw::warping_paths(&s1, &s2, &Settings::default());
//! assert_eq!(d, d2);
//! assert_eq!(paths.shape(), (10, 10));
//! let path = dtw::best_path(&paths);
//! assert_eq!(path.first(), Some(&(0, 0)));
//! assert_eq!(path.last(), Some(&(8, 8)));
//! ```

pub use crate::core::WarpingPaths;
use crate::core::{best_path_core, best_path_settings, distance_core, warping_paths_core};
use crate::matrix;
use crate::settings::{Resolved, Settings};

#[inline]
fn sq(a: f64, b: f64) -> f64 {
    let d = a - b;
    d * d
}

/// Euclidean upper bound (port of `dtaidistance.ed.distance`). Supports
/// different lengths: the last element of the shorter series is compared to the
/// remaining elements of the longer one.
pub fn ub_euclidean(s1: &[f64], s2: &[f64]) -> f64 {
    let n = s1.len().min(s2.len());
    let mut ub = 0.0;
    for (a, b) in s1.iter().zip(s2) {
        ub += sq(*a, *b);
    }
    if n > 0 {
        if s1.len() > s2.len() {
            let v2 = s2[n - 1];
            for &v1 in &s1[n..] {
                ub += sq(v1, v2);
            }
        } else if s1.len() < s2.len() {
            let v1 = s1[n - 1];
            for &v2 in &s2[n..] {
                ub += sq(v1, v2);
            }
        }
    }
    ub.sqrt()
}

fn resolve(s1: &[f64], s2: &[f64], settings: &Settings) -> Resolved {
    Resolved::new(settings, s1.len(), s2.len(), || ub_euclidean(s1, s2))
}

/// DTW distance between two 1-D series using `O(m)` memory (two compact rows).
///
/// Same semantics as `dtaidistance.dtw.distance(s1, s2, **settings)`.
/// Returns `inf` when a constraint (`max_dist`, `max_step`, `max_length_diff`)
/// makes a match impossible, or when one of the series is empty.
pub fn distance(s1: &[f64], s2: &[f64], settings: &Settings) -> f64 {
    let s = resolve(s1, s2, settings);
    distance_core(s1.len(), s2.len(), &s, |i, j| sq(s1[i], s2[j]))
}

/// Alias of [`distance`] (dtaidistance's `distance_fast` is the C variant of
/// `distance`; here both are the same compiled code).
pub fn distance_fast(s1: &[f64], s2: &[f64], settings: &Settings) -> f64 {
    distance(s1, s2, settings)
}

/// DTW distance and the full `(n + 1) x (m + 1)` warping-paths matrix.
///
/// Matches `dtaidistance.dtw.warping_paths(s1, s2, **settings)` (with
/// `psi_neg=True`): values are `sqrt` of the cumulative squared cost, unvisited
/// cells are `inf` and psi-relaxed end cells are `-1`.
///
/// If `max_length_diff` is exceeded, dtaidistance returns `(inf, None)`; here
/// the distance is `inf` and the matrix is filled with `inf`.
pub fn warping_paths(s1: &[f64], s2: &[f64], settings: &Settings) -> (f64, WarpingPaths) {
    warping_paths_with(s1, s2, settings, true, false)
}

/// [`warping_paths`] with the extra dtaidistance flags `psi_neg` and
/// `keep_int_repr` (keep squared costs instead of distances).
pub fn warping_paths_with(
    s1: &[f64],
    s2: &[f64],
    settings: &Settings,
    psi_neg: bool,
    keep_int_repr: bool,
) -> (f64, WarpingPaths) {
    let s = resolve(s1, s2, settings);
    warping_paths_core(s1.len(), s2.len(), &s, psi_neg, keep_int_repr, |i, j| {
        sq(s1[i], s2[j])
    })
}

/// Optimal path through a warping-paths matrix, port of
/// `dtaidistance.dtw.best_path(paths)` (identical tie-breaking: diagonal, then
/// vertical, then horizontal — the first minimum, as `numpy.argmin`).
pub fn best_path(paths: &WarpingPaths) -> Vec<(usize, usize)> {
    best_path_core(paths, None, 0.0)
}

/// `best_path(paths, dtw_settings=settings)`: like [`best_path`], but when the
/// last cell was psi-relaxed the settings decide whether to step up or left first.
/// This is what [`warping_path`] uses.
pub fn best_path_with_psi(paths: &WarpingPaths, settings: &Settings) -> Vec<(usize, usize)> {
    best_path_settings(paths, settings)
}

/// `best_path(paths, penalty=penalty)` (penalty added to non-diagonal moves).
pub fn best_path_with_penalty(paths: &WarpingPaths, penalty: f64) -> Vec<(usize, usize)> {
    best_path_core(paths, None, penalty)
}

/// Warping path between two series (port of `dtaidistance.dtw.warping_path`):
/// `best_path(warping_paths(s1, s2), dtw_settings=settings)`.
///
/// Returns an empty path if `max_length_diff` is exceeded.
pub fn warping_path(s1: &[f64], s2: &[f64], settings: &Settings) -> Vec<(usize, usize)> {
    warping_path_with_distance(s1, s2, settings).0
}

/// [`warping_path`] that also returns the distance (`include_distance=True`).
pub fn warping_path_with_distance(
    s1: &[f64],
    s2: &[f64],
    settings: &Settings,
) -> (Vec<(usize, usize)>, f64) {
    let s = resolve(s1, s2, settings);
    if s.length_diff_exceeded(s1.len(), s2.len()) {
        return (Vec::new(), f64::INFINITY);
    }
    let (d, paths) = warping_paths(s1, s2, settings);
    (best_path_settings(&paths, settings), d)
}

/// Condensed upper-triangular distance array (`distance_matrix(..., compact=True)`),
/// in the order `(0,1), (0,2), …, (1,2), …`.
pub fn distance_matrix_compact<S: AsRef<[f64]> + Sync>(
    series: &[S],
    settings: &Settings,
    parallel: bool,
) -> Vec<f64> {
    matrix::condensed(series.len(), parallel, |r, c| {
        distance(series[r].as_ref(), series[c].as_ref(), settings)
    })
}

/// Full square distance matrix (symmetric, diagonal 0), like
/// `dtaidistance.dtw.distance_matrix(series, **settings)`.
/// Runs in parallel when the `parallel` feature is enabled.
pub fn distance_matrix<S: AsRef<[f64]> + Sync>(series: &[S], settings: &Settings) -> Vec<Vec<f64>> {
    let d = distance_matrix_compact(series, settings, cfg!(feature = "parallel"));
    matrix::distances_array_to_matrix(&d, series.len())
}

/// Single-threaded [`distance_matrix`].
pub fn distance_matrix_serial<S: AsRef<[f64]> + Sync>(
    series: &[S],
    settings: &Settings,
) -> Vec<Vec<f64>> {
    let d = distance_matrix_compact(series, settings, false);
    matrix::distances_array_to_matrix(&d, series.len())
}

/// Parallel distance matrix (rayon) — the counterpart of
/// `dtaidistance.dtw.distance_matrix_fast`. Falls back to serial execution
/// when the `parallel` feature is disabled.
pub fn distance_matrix_fast<S: AsRef<[f64]> + Sync>(
    series: &[S],
    settings: &Settings,
) -> Vec<Vec<f64>> {
    let d = distance_matrix_compact(series, settings, true);
    matrix::distances_array_to_matrix(&d, series.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Straightforward textbook DTW used as an independent oracle.
    fn naive(s1: &[f64], s2: &[f64], window: Option<usize>, penalty: f64) -> f64 {
        let (r, c) = (s1.len(), s2.len());
        let w = window.unwrap_or(r.max(c)) as i64;
        let mut m = vec![vec![f64::INFINITY; c + 1]; r + 1];
        m[0][0] = 0.0;
        for i in 0..r {
            for j in 0..c {
                let (ii, jj) = (i as i64, j as i64);
                let lo = ii - (r as i64 - c as i64).max(0) - w + 1;
                let hi = ii + (c as i64 - r as i64).max(0) + w;
                if jj < lo || jj >= hi {
                    continue;
                }
                let d = sq(s1[i], s2[j]);
                let p = penalty * penalty;
                m[i + 1][j + 1] = d + m[i][j].min(m[i][j + 1] + p).min(m[i + 1][j] + p);
            }
        }
        m[r][c].sqrt()
    }

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn series(seed: &mut u64, n: usize) -> Vec<f64> {
        let mut acc = 0.0;
        (0..n)
            .map(|_| {
                acc += lcg(seed);
                acc
            })
            .collect()
    }

    const S1: [f64; 9] = [0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    const S2: [f64; 9] = [0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    #[test]
    fn known_values() {
        // Values from the dtaidistance documentation / test-suite.
        let d = distance(&S1, &S2, &Settings::default());
        assert!((d - 2f64.sqrt()).abs() < 1e-12);
        let a = [
            0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0,
        ];
        let b = [0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let d = distance(&a, &b, &Settings::default());
        assert!(d.is_finite());
        assert_eq!(distance(&S1, &S1, &Settings::default()), 0.0);
    }

    #[test]
    fn matches_naive_oracle() {
        let mut seed = 42u64;
        for k in 0..60 {
            let n = 5 + (k * 7) % 40;
            let m = 5 + (k * 11) % 45;
            let a = series(&mut seed, n);
            let b = series(&mut seed, m);
            for window in [None, Some(1), Some(3), Some(10)] {
                for penalty in [0.0, 0.1, 1.5] {
                    let st = Settings {
                        window,
                        penalty: Some(penalty),
                        ..Settings::default()
                    };
                    let expect = naive(&a, &b, window, penalty);
                    let got = distance(&a, &b, &st);
                    let (got2, wp) = warping_paths(&a, &b, &st);
                    assert_eq!(got, got2, "distance vs warping_paths");
                    assert_eq!(wp.get(n, m), got2);
                    if expect.is_finite() {
                        assert!((expect - got).abs() <= 1e-12 * expect.max(1.0));
                    } else {
                        assert!(got.is_infinite());
                    }
                }
            }
        }
    }

    #[test]
    fn path_is_valid() {
        let mut seed = 7u64;
        let a = series(&mut seed, 30);
        let b = series(&mut seed, 41);
        let path = warping_path(&a, &b, &Settings::default());
        assert_eq!(path[0], (0, 0));
        assert_eq!(*path.last().unwrap(), (29, 40));
        for w in path.windows(2) {
            let (di, dj) = (w[1].0 - w[0].0, w[1].1 - w[0].1);
            assert!(di <= 1 && dj <= 1 && di + dj >= 1);
        }
        // Path cost equals the distance.
        let cost: f64 = path.iter().map(|&(i, j)| sq(a[i], b[j])).sum();
        let d = distance(&a, &b, &Settings::default());
        assert!((cost.sqrt() - d).abs() < 1e-9);
        let (p2, d2) = warping_path_with_distance(&a, &b, &Settings::default());
        assert_eq!(p2, path);
        assert_eq!(d2, d);
    }

    #[test]
    fn best_path_known() {
        let (_, wp) = warping_paths(&S1, &S2, &Settings::default());
        let p = best_path(&wp);
        assert_eq!(
            p,
            vec![
                (0, 0),
                (1, 0),
                (2, 1),
                (3, 2),
                (4, 3),
                (5, 4),
                (5, 5),
                (6, 6),
                (7, 7),
                (8, 8)
            ]
        );
        assert_eq!(best_path_with_penalty(&wp, 0.0), p);
    }

    #[test]
    fn max_dist_and_pruning() {
        let d = distance(&S1, &S2, &Settings::default());
        assert!(distance(&S1, &S2, &Settings::new().with_max_dist(d * 0.9)).is_infinite());
        assert_eq!(
            distance(&S1, &S2, &Settings::new().with_max_dist(d * 1.1)),
            d
        );
        assert_eq!(distance(&S1, &S2, &Settings::new().with_pruning(true)), d);
        let (dw, _) = warping_paths(&S1, &S2, &Settings::new().with_max_dist(d * 0.9));
        assert!(dw.is_infinite());
    }

    #[test]
    fn max_step_and_length_diff() {
        let a = [0.0, 1.0, 2.0];
        let b = [0.0, 1.0, 5.0];
        assert!(distance(&a, &b, &Settings::new().with_max_step(2.0)).is_infinite());
        assert_eq!(distance(&a, &b, &Settings::new().with_max_step(3.5)), 3.0);
        let c = [0.0, 1.0, 2.0, 3.0, 4.0];
        let st = Settings::new().with_max_length_diff(1);
        assert!(distance(&a, &c, &st).is_infinite());
        let (d, wp) = warping_paths(&a, &c, &st);
        assert!(d.is_infinite());
        assert!(wp.as_slice().iter().all(|v| v.is_infinite()));
        assert!(warping_path(&a, &c, &st).is_empty());
    }

    #[test]
    fn psi_relaxation() {
        // Shifted sine: psi-relaxation ignores the begin/end mismatch.
        let a: Vec<f64> = (0..40).map(|i| (i as f64 * 0.3).sin()).collect();
        let b: Vec<f64> = (0..40).map(|i| (i as f64 * 0.3 + 0.9).sin()).collect();
        let full = distance(&a, &b, &Settings::default());
        let st = Settings::new().with_psi(4);
        let relaxed = distance(&a, &b, &st);
        assert!(relaxed < full);
        let (d, wp) = warping_paths(&a, &b, &st);
        assert_eq!(d, relaxed);
        assert!(wp.as_slice().contains(&-1.0) || wp.get(40, 40) == d);
        let path = warping_path(&a, &b, &st);
        assert!(!path.is_empty());
        for st in [
            Settings::new().with_psi_4(2, 3, 1, 4),
            Settings::new().with_psi_4(0, 5, 0, 0),
            Settings::new().with_psi_4(0, 0, 0, 5),
            Settings::new().with_psi(3).with_window(4),
        ] {
            let d = distance(&a, &b, &st);
            let (d2, _) = warping_paths(&a, &b, &st);
            assert_eq!(d, d2, "{st:?}");
        }
    }

    #[test]
    fn empty_and_tiny() {
        assert!(distance(&[], &[1.0], &Settings::default()).is_infinite());
        assert_eq!(distance(&[1.0], &[1.0], &Settings::default()), 0.0);
        assert_eq!(distance(&[1.0], &[3.0], &Settings::default()), 2.0);
        assert_eq!(
            warping_path(&[1.0], &[3.0], &Settings::default()),
            vec![(0, 0)]
        );
        // Huge psi is clamped instead of raising (dtaidistance raises IndexError).
        let st = Settings::new().with_psi(100);
        assert_eq!(distance(&[1.0, 2.0], &[5.0, 7.0, 9.0], &st), 3.0);
        // psi=1 value checked against dtaidistance 2.5.1.
        let st1 = Settings::new().with_psi(1);
        let d1 = distance(&[1.0, 2.0], &[5.0, 7.0, 9.0], &st1);
        assert!((d1 - 5.830951894845301).abs() < 1e-15);
        let (_, wp) = warping_paths(&[1.0, 2.0], &[5.0, 7.0, 9.0], &st1);
        assert_eq!(wp.get(2, 3), -1.0);
        let _ = warping_path(&[1.0, 2.0], &[5.0, 7.0, 9.0], &st);
    }

    #[test]
    fn distance_matrices() {
        let mut seed = 3u64;
        let set: Vec<Vec<f64>> = (0..7).map(|k| series(&mut seed, 10 + 3 * k)).collect();
        let st = Settings::new().with_window(5);
        let m = distance_matrix(&set, &st);
        let ms = distance_matrix_serial(&set, &st);
        let mf = distance_matrix_fast(&set, &st);
        assert_eq!(m, ms);
        assert_eq!(m, mf);
        for i in 0..7 {
            assert_eq!(m[i][i], 0.0);
            for j in 0..7 {
                assert_eq!(m[i][j], m[j][i]);
                if i != j {
                    assert_eq!(m[i][j], distance(&set[i], &set[j], &st));
                }
            }
        }
        let c = distance_matrix_compact(&set, &st, false);
        assert_eq!(c.len(), 21);
        assert_eq!(c[matrix::condensed_index(2, 5, 7)], m[2][5]);
        let refs: Vec<&[f64]> = set.iter().map(|v| v.as_slice()).collect();
        assert_eq!(distance_matrix(&refs, &st), m);
    }
}
