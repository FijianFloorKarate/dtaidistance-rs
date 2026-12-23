//! Generic DTW dynamic programs, ported line-by-line from the pure-Python
//! implementation in `dtaidistance/dtw.py` (`distance`, `warping_paths`, `best_path`).
//!
//! The programs are generic over a cost closure `cost(i, j)` that returns the
//! inner distance (squared Euclidean) between element `i` of series 1 and
//! element `j` of series 2, so the same code serves 1-D and N-D series.

use crate::settings::{Resolved, Settings};

/// Full accumulated cost matrix of shape `(n + 1, m + 1)`, stored row-major.
///
/// Layout matches `dtaidistance.dtw.warping_paths`: row 0 and column 0 are the
/// boundary (0 at the origin / psi-relaxed begin, `inf` elsewhere), cell
/// `(i + 1, j + 1)` holds the cumulative cost of aligning `s1[..=i]` with
/// `s2[..=j]`. Values are in distance space (square root of the squared
/// cumulative cost), cells never visited are `inf`, and cells skipped by
/// psi-relaxation at the end of the series are `-1`.
#[derive(Debug, Clone, PartialEq)]
pub struct WarpingPaths {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl WarpingPaths {
    /// Create a matrix filled with `value`.
    pub fn filled(rows: usize, cols: usize, value: f64) -> Self {
        WarpingPaths {
            rows,
            cols,
            data: vec![value; rows * cols],
        }
    }

    /// Wrap an existing row-major buffer. Panics if `data.len() != rows * cols`.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(data.len(), rows * cols, "buffer length must be rows * cols");
        WarpingPaths { rows, cols, data }
    }

    /// Number of rows (`len(s1) + 1`).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns (`len(s2) + 1`).
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// `(rows, cols)`, like `numpy.ndarray.shape`.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Value at `(i, j)`. Panics when out of bounds.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        assert!(i < self.rows && j < self.cols, "index out of bounds");
        self.data[i * self.cols + j]
    }

    /// Set the value at `(i, j)`. Panics when out of bounds.
    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        assert!(i < self.rows && j < self.cols, "index out of bounds");
        self.data[i * self.cols + j] = v;
    }

    /// Row-major view of the data.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Consume and return the row-major buffer.
    pub fn into_vec(self) -> Vec<f64> {
        self.data
    }

    /// Copy into nested rows.
    pub fn to_vec2(&self) -> Vec<Vec<f64>> {
        self.data
            .chunks(self.cols.max(1))
            .map(|r| r.to_vec())
            .collect()
    }

    /// One row as a slice.
    pub fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }
}

#[inline]
fn band(i: i64, r: i64, c: i64, w: i64) -> (i64, i64) {
    let j_start = (i - (r - c).max(0) - w + 1).max(0);
    let j_end = c.min(i + (c - r).max(0) + w);
    (j_start, j_end)
}

/// `min(a, b)` with Python's semantics (keep the first unless the second is
/// strictly smaller); compiles to a single `minsd`.
#[inline(always)]
fn pmin(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// Unconstrained row update (no `max_step`, no `max_dist`/pruning):
/// `cur[k+1] = cost(j0 + k) + min(prev[k], prev[k+1] + pen, cur[k] + pen)`.
/// `prev` and `cur` must have the same length `n + 1`.
///
/// When `pen == 0` the additions are skipped, which is bit-identical because
/// all cumulative costs are `+0.0`, positive or `inf`.
#[inline(always)]
fn row_kernel<F: Fn(usize) -> f64>(prev: &[f64], cur: &mut [f64], pen: f64, j0: usize, cost: F) {
    let n = cur.len() - 1;
    let prev = &prev[..n + 1];
    let mut left = cur[0];
    if pen == 0.0 {
        for k in 0..n {
            let v = cost(j0 + k) + pmin(pmin(prev[k], prev[k + 1]), left);
            cur[k + 1] = v;
            left = v;
        }
    } else {
        for k in 0..n {
            let v = cost(j0 + k) + pmin(pmin(prev[k], prev[k + 1] + pen), left + pen);
            cur[k + 1] = v;
            left = v;
        }
    }
}

/// Port of `dtaidistance.dtw.distance` (two-row compact matrix, `O(m)` memory).
/// Returns the distance (square root already applied).
pub(crate) fn distance_core<F>(r: usize, c: usize, s: &Resolved, cost: F) -> f64
where
    F: Fn(usize, usize) -> f64,
{
    if s.length_diff_exceeded(r, c) {
        return f64::INFINITY;
    }
    if r == 0 || c == 0 {
        return f64::INFINITY;
    }
    let (psi_1b, psi_1e, psi_2b, psi_2e) = s.psi;
    let (ri, ci, w) = (r as i64, c as i64, s.window as i64);
    let length = (c + 1).min(r.abs_diff(c) + 2 * (s.window - 1) + 3);
    let li = length as i64;
    let mut dtw = vec![f64::INFINITY; 2 * length];
    for v in dtw.iter_mut().take((psi_2b + 1).min(length)) {
        *v = 0.0;
    }
    let (mut sc, mut ec) = (0i64, 0i64);
    let mut skip = 0i64;
    let mut i0 = 1usize;
    let mut i1 = 0usize;
    let mut psi_shortest = f64::INFINITY;
    let pen = s.adj_penalty;
    let unconstrained = s.adj_max_step == f64::INFINITY && s.adj_max_dist == f64::INFINITY;
    for i in 0..ri {
        let skipp = skip;
        skip = (i - (ri - ci).max(0) - w + 1).max(0);
        i0 = 1 - i0;
        i1 = 1 - i1;
        let (prev, cur) = if i1 == 1 {
            let (a, b) = dtw.split_at_mut(length);
            (&*a, b)
        } else {
            let (a, b) = dtw.split_at_mut(length);
            (&*b, a)
        };
        cur.fill(f64::INFINITY);
        let (mut j_start, j_end) = band(i, ri, ci, w);
        if sc > j_start {
            j_start = sc;
        }
        let mut smaller_found = false;
        let mut ec_next = i;
        if length == c + 1 {
            skip = 0;
        }
        if psi_1b != 0 && j_start == 0 && (i as usize) < psi_1b {
            cur[0] = 0.0;
        }
        let iu = i as usize;
        if unconstrained {
            // Nothing can be pruned: sc stays 0 and ec is irrelevant.
            if j_end > j_start {
                let (ps, cs) = ((j_start - skipp) as usize, (j_start - skip) as usize);
                let n = (j_end - j_start) as usize;
                row_kernel(
                    &prev[ps..=ps + n],
                    &mut cur[cs..=cs + n],
                    pen,
                    j_start as usize,
                    |j| cost(iu, j),
                );
            }
        } else {
            for j in j_start..j_end {
                let d = cost(iu, j as usize);
                if d > s.adj_max_step {
                    continue;
                }
                let kp = (j - skipp) as usize;
                let kc = (j - skip) as usize;
                let v = d + pmin(pmin(prev[kp], prev[kp + 1] + pen), cur[kc] + pen);
                cur[kc + 1] = v;
                if v > s.adj_max_dist {
                    if !smaller_found {
                        sc = j + 1;
                    }
                    if j >= ec {
                        break;
                    }
                } else {
                    smaller_found = true;
                    ec_next = j + 1;
                }
            }
        }
        ec = ec_next;
        if psi_1e != 0 && j_end == ci && (ri - 1 - i) as usize <= psi_1e {
            let k = (j_end - skip) as usize;
            if k < length {
                psi_shortest = psi_shortest.min(cur[k]);
            }
        }
    }
    let row = &dtw[i1 * length..(i1 + 1) * length];
    let ic = (ci.min(ci + w - 1) - skip).clamp(0, li - 1) as usize;
    let mut d = if psi_1e == 0 && psi_2e == 0 {
        row[ic]
    } else if psi_2e != 0 {
        // Columns max(1, c - psi_2e) ..= c of the last row (same cells as the
        // `vc` slice in `warping_paths`); cells left of the band are inf.
        let col_lo = (ci - psi_2e as i64).max(1);
        let lo = (col_lo - skip).max(0) as usize;
        let vc = row[lo.min(ic)..=ic]
            .iter()
            .fold(f64::INFINITY, |a, &b| a.min(b));
        vc.min(psi_shortest)
    } else {
        row[ic].min(psi_shortest)
    };
    if s.adj_max_dist != 0.0 && d > s.adj_max_dist {
        d = f64::INFINITY;
    }
    d.sqrt()
}

/// Port of `dtaidistance.dtw.warping_paths` (full `(r+1) x (c+1)` matrix).
///
/// * `psi_neg`: mark cells skipped by psi-relaxation at the end with `-1`.
/// * `keep_int_repr`: keep squared costs instead of applying `sqrt`.
pub(crate) fn warping_paths_core<F>(
    r: usize,
    c: usize,
    s: &Resolved,
    psi_neg: bool,
    keep_int_repr: bool,
    cost: F,
) -> (f64, WarpingPaths)
where
    F: Fn(usize, usize) -> f64,
{
    let cols = c + 1;
    let mut wp = WarpingPaths::filled(r + 1, cols, f64::INFINITY);
    if s.length_diff_exceeded(r, c) {
        return (f64::INFINITY, wp);
    }
    let (psi_1b, psi_1e, psi_2b, psi_2e) = s.psi;
    wp.data[..=psi_2b.min(c)].fill(0.0);
    for k in 0..=psi_1b.min(r) {
        wp.data[k * cols] = 0.0;
    }
    if r == 0 || c == 0 {
        return (f64::INFINITY, wp);
    }
    let (ri, ci, w) = (r as i64, c as i64, s.window as i64);
    let pen = s.adj_penalty;
    let (mut sc, mut ec) = (0i64, 0i64);
    let unconstrained = s.adj_max_step == f64::INFINITY && s.adj_max_dist == f64::INFINITY;
    for i in 0..ri {
        let iu = i as usize;
        let (prev, cur) = wp.data[iu * cols..(iu + 2) * cols].split_at_mut(cols);
        let (mut j_start, j_end) = band(i, ri, ci, w);
        if sc > j_start {
            j_start = sc;
        }
        if unconstrained {
            if j_end > j_start {
                let (js, je) = (j_start as usize, j_end as usize);
                row_kernel(&prev[js..=je], &mut cur[js..=je], pen, js, |j| cost(iu, j));
            }
            continue;
        }
        let mut smaller_found = false;
        let mut ec_next = i;
        for j in j_start..j_end {
            let ju = j as usize;
            let d = cost(iu, ju);
            if d > s.adj_max_step {
                continue;
            }
            let v = d + pmin(pmin(prev[ju], prev[ju + 1] + pen), cur[ju] + pen);
            cur[ju + 1] = v;
            if v > s.adj_max_dist {
                if !smaller_found {
                    sc = j + 1;
                }
                if j >= ec {
                    break;
                }
            } else {
                smaller_found = true;
                ec_next = j + 1;
            }
        }
        ec = ec_next;
    }
    if !keep_int_repr {
        for v in wp.data.iter_mut() {
            *v = v.sqrt();
        }
    }
    let ir = r;
    let ic = (ci.min(ci + w - 1)).clamp(0, ci) as usize;
    let mut d;
    if psi_1e == 0 && psi_2e == 0 {
        d = wp.get(ir, ic);
    } else {
        // vr = dtw[ir:max(0, ir-psi_1e-1):-1, ic]
        let (mir, vr_mir) = if psi_1e != 0 {
            let stop = ir.saturating_sub(psi_1e + 1);
            argmin_iter((stop + 1..=ir).rev().map(|k| wp.get(k, ic)))
        } else {
            (ir, f64::INFINITY)
        };
        // vc = dtw[ir, ic:max(0, ic-psi_2e-1):-1]
        let (mic, vc_mic) = if psi_2e != 0 {
            let stop = ic.saturating_sub(psi_2e + 1);
            argmin_iter((stop + 1..=ic).rev().map(|k| wp.get(ir, k)))
        } else {
            (ic, f64::INFINITY)
        };
        if vr_mir < vc_mic {
            if psi_neg {
                // dtw[ir:ir-mir:-1, ic] = -1
                for k in (ir - mir + 1..=ir).rev() {
                    wp.set(k, ic, -1.0);
                }
            }
            d = vr_mir;
        } else {
            if psi_neg {
                // dtw[ir, ic:ic-mic:-1] = -1
                for k in (ic - mic + 1..=ic).rev() {
                    wp.set(ir, k, -1.0);
                }
            }
            d = vc_mic;
        }
    }
    if keep_int_repr {
        if s.adj_max_dist != 0.0 && d > s.adj_max_dist {
            d = f64::INFINITY;
        }
    } else if s.max_dist != 0.0 && d > s.max_dist {
        d = f64::INFINITY;
    }
    (d, wp)
}

/// `numpy.argmin` over an iterator: index of the first minimal value.
/// Returns `(0, inf)` for an empty iterator.
fn argmin_iter(it: impl Iterator<Item = f64>) -> (usize, f64) {
    let mut best = (0usize, f64::INFINITY);
    let mut first = true;
    for (k, v) in it.enumerate() {
        if first || v < best.1 || (v.is_nan() && !best.1.is_nan()) {
            best = (k, v);
            first = false;
        }
    }
    best
}

/// Port of `dtaidistance.dtw.best_path`.
///
/// `psi_1e` is `Some(..)` when `dtw_settings` would be passed in Python (it is
/// only consulted to break the ambiguity at a psi-relaxed end), `penalty` is
/// added to the vertical/horizontal candidates during backtracking.
pub(crate) fn best_path_core(
    paths: &WarpingPaths,
    psi_1e: Option<usize>,
    penalty: f64,
) -> Vec<(usize, usize)> {
    if paths.rows < 2 || paths.cols < 2 {
        return Vec::new();
    }
    let at = |i: i64, j: i64| paths.data[i as usize * paths.cols + j as usize];
    let mut i = paths.rows as i64 - 1;
    let mut j = paths.cols as i64 - 1;
    let mut p: Vec<(i64, i64)> = Vec::with_capacity(paths.rows + paths.cols);
    if at(i, j) != -1.0 {
        p.push((i - 1, j - 1));
    } else {
        if at(i - 1, j) == -1.0 {
            i -= 1;
            while at(i, j) == -1.0 && i > 0 {
                i -= 1;
            }
        } else if at(i, j - 1) == -1.0 {
            j -= 1;
            while at(i, j) == -1.0 && j > 0 {
                j -= 1;
            }
        } else {
            match psi_1e {
                Some(0) => j -= 1,
                _ => i -= 1,
            }
        }
        p.push((i - 1, j - 1));
    }
    while i > 0 && j > 0 {
        let cands = [
            at(i - 1, j - 1),
            at(i - 1, j) + penalty,
            at(i, j - 1) + penalty,
        ];
        let (c, _) = argmin_iter(cands.into_iter());
        match c {
            0 => {
                i -= 1;
                j -= 1;
            }
            1 => i -= 1,
            _ => j -= 1,
        }
        p.push((i - 1, j - 1));
        if at(i, j) == -1.0 {
            break;
        }
    }
    p.pop();
    p.reverse();
    p.into_iter()
        .filter(|&(a, b)| a >= 0 && b >= 0)
        .map(|(a, b)| (a as usize, b as usize))
        .collect()
}

/// Helper shared by the public `best_path_with_psi` functions.
pub(crate) fn best_path_settings(paths: &WarpingPaths, settings: &Settings) -> Vec<(usize, usize)> {
    best_path_core(paths, Some(settings.split_psi().1), 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmin_first_occurrence() {
        assert_eq!(argmin_iter([3.0, 1.0, 1.0].into_iter()), (1, 1.0));
        assert_eq!(
            argmin_iter([f64::INFINITY, f64::INFINITY].into_iter()),
            (0, f64::INFINITY)
        );
        assert_eq!(argmin_iter(std::iter::empty()), (0, f64::INFINITY));
    }

    #[test]
    fn warping_paths_accessors() {
        let mut wp = WarpingPaths::filled(2, 3, 1.0);
        wp.set(1, 2, 5.0);
        assert_eq!(wp.shape(), (2, 3));
        assert_eq!(wp.get(1, 2), 5.0);
        assert_eq!(wp.row(1), &[1.0, 1.0, 5.0]);
        assert_eq!(wp.to_vec2().len(), 2);
        let wp2 = WarpingPaths::from_vec(2, 3, wp.clone().into_vec());
        assert_eq!(wp, wp2);
        assert_eq!(wp.as_slice().len(), 6);
    }

    #[test]
    fn best_path_tiny_matrix() {
        assert!(best_path_core(&WarpingPaths::filled(1, 1, 0.0), None, 0.0).is_empty());
    }
}
