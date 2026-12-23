//! Distance-matrix helpers shared by [`crate::dtw`] and [`crate::dtw_ndim`].

/// Number of pairs in the condensed upper-triangular distance array.
pub fn condensed_len(nb_series: usize) -> usize {
    nb_series * nb_series.saturating_sub(1) / 2
}

/// Index into the condensed array for the pair `(a, b)`, `a != b`
/// (port of `dtaidistance.dtw.distance_array_index`).
pub fn condensed_index(a: usize, b: usize, nb_series: usize) -> usize {
    assert!(a != b, "distance between the same series is not available");
    let (a, b) = if a > b { (b, a) } else { (a, b) };
    a * nb_series - a * (a + 1) / 2 + (b - a - 1)
}

/// The `(row, col)` pairs of the strict upper triangle, in row-major order
/// (same order as `numpy.triu_indices(n, k=1)`).
pub(crate) fn triu_pairs(n: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::with_capacity(condensed_len(n));
    for r in 0..n {
        for c in r + 1..n {
            v.push((r, c));
        }
    }
    v
}

/// Compute all condensed pair distances, optionally in parallel.
pub(crate) fn condensed<F>(n: usize, parallel: bool, f: F) -> Vec<f64>
where
    F: Fn(usize, usize) -> f64 + Sync + Send,
{
    let pairs = triu_pairs(n);
    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::prelude::*;
        return pairs.par_iter().map(|&(r, c)| f(r, c)).collect();
    }
    let _ = parallel;
    pairs.iter().map(|&(r, c)| f(r, c)).collect()
}

/// Expand a condensed array into a full symmetric square matrix
/// (port of `dtaidistance.dtw.distances_array_to_matrix` with `only_triu=False`):
/// upper and lower triangles hold the distances and the diagonal is 0.
pub fn distances_array_to_matrix(dists: &[f64], nb_series: usize) -> Vec<Vec<f64>> {
    assert_eq!(dists.len(), condensed_len(nb_series));
    let mut m = vec![vec![f64::INFINITY; nb_series]; nb_series];
    let mut idx = 0;
    for r in 0..nb_series {
        m[r][r] = 0.0;
        for c in r + 1..nb_series {
            m[r][c] = dists[idx];
            m[c][r] = dists[idx];
            idx += 1;
        }
    }
    m
}

/// Same as [`distances_array_to_matrix`] but returns a flat row-major buffer.
pub fn distances_array_to_flat(dists: &[f64], nb_series: usize) -> Vec<f64> {
    assert_eq!(dists.len(), condensed_len(nb_series));
    let n = nb_series;
    let mut m = vec![f64::INFINITY; n * n];
    let mut idx = 0;
    for r in 0..n {
        m[r * n + r] = 0.0;
        for c in r + 1..n {
            m[r * n + c] = dists[idx];
            m[c * n + r] = dists[idx];
            idx += 1;
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn condensed_layout() {
        assert_eq!(condensed_len(4), 6);
        assert_eq!(condensed_len(0), 0);
        assert_eq!(condensed_len(1), 0);
        let pairs = triu_pairs(4);
        for (k, &(a, b)) in pairs.iter().enumerate() {
            assert_eq!(condensed_index(a, b, 4), k);
            assert_eq!(condensed_index(b, a, 4), k);
        }
        let d = [1.0, 2.0, 3.0];
        let m = distances_array_to_matrix(&d, 3);
        assert_eq!(
            m,
            vec![
                vec![0.0, 1.0, 2.0],
                vec![1.0, 0.0, 3.0],
                vec![2.0, 3.0, 0.0]
            ]
        );
        assert_eq!(
            distances_array_to_flat(&d, 3),
            m.concat(),
            "flat and nested layouts agree"
        );
    }

    #[test]
    fn condensed_serial_equals_parallel() {
        let f = |a: usize, b: usize| (a * 10 + b) as f64;
        assert_eq!(condensed(6, false, f), condensed(6, true, f));
    }
}
