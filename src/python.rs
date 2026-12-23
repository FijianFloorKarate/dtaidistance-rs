//! PyO3 bindings (feature `python`). The public Python API lives in
//! `python/dtaidistance_rs/{dtw,dtw_ndim}.py`, which normalises arguments
//! (lists, integer/float32 arrays, psi as int or tuple) and calls the
//! low-level functions below with C-contiguous `float64` arrays.
//!
//! All heavy computations run with the GIL released (`Python::detach`, the
//! PyO3 >= 0.26 name of `allow_threads`).

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{dtw, dtw_ndim, matrix, Settings, WarpingPaths};

type Psi4 = (usize, usize, usize, usize);

#[allow(clippy::too_many_arguments)]
fn settings(
    window: Option<usize>,
    max_dist: Option<f64>,
    use_pruning: bool,
    max_step: Option<f64>,
    max_length_diff: Option<usize>,
    penalty: Option<f64>,
    psi: Option<Psi4>,
) -> Settings {
    Settings {
        window,
        max_dist,
        max_step,
        max_length_diff,
        penalty,
        psi,
        use_pruning,
    }
}

fn slice1<'a>(a: &'a PyReadonlyArray1<'_, f64>) -> PyResult<&'a [f64]> {
    a.as_slice()
        .map_err(|_| PyValueError::new_err("expected a C-contiguous float64 array"))
}

fn slice2<'a>(a: &'a PyReadonlyArray2<'_, f64>) -> PyResult<(&'a [f64], usize)> {
    let ndim = a.shape()[1];
    let s = a
        .as_slice()
        .map_err(|_| PyValueError::new_err("expected a C-contiguous float64 array"))?;
    Ok((s, ndim))
}

fn to_numpy<'py>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    data: Vec<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let arr = Array2::from_shape_vec((rows, cols), data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

fn paths_to_numpy<'py>(py: Python<'py>, wp: WarpingPaths) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (r, c) = wp.shape();
    to_numpy(py, r, c, wp.into_vec())
}

fn matrix_out<'py>(
    py: Python<'py>,
    dists: Vec<f64>,
    n: usize,
    compact: bool,
) -> PyResult<Bound<'py, PyAny>> {
    if compact {
        Ok(numpy::PyArray1::from_vec(py, dists).into_any())
    } else {
        let flat = matrix::distances_array_to_flat(&dists, n);
        Ok(to_numpy(py, n, n, flat)?.into_any())
    }
}

// ----------------------------------------------------------------- 1-D ----

#[pyfunction]
#[pyo3(signature = (s1, s2, window=None, max_dist=None, use_pruning=false, max_step=None,
                    max_length_diff=None, penalty=None, psi=None))]
#[allow(clippy::too_many_arguments)]
fn dtw_distance(
    py: Python<'_>,
    s1: PyReadonlyArray1<'_, f64>,
    s2: PyReadonlyArray1<'_, f64>,
    window: Option<usize>,
    max_dist: Option<f64>,
    use_pruning: bool,
    max_step: Option<f64>,
    max_length_diff: Option<usize>,
    penalty: Option<f64>,
    psi: Option<Psi4>,
) -> PyResult<f64> {
    let st = settings(
        window,
        max_dist,
        use_pruning,
        max_step,
        max_length_diff,
        penalty,
        psi,
    );
    let (a, b) = (slice1(&s1)?, slice1(&s2)?);
    Ok(py.detach(|| dtw::distance(a, b, &st)))
}

#[pyfunction]
#[pyo3(signature = (s1, s2, window=None, max_dist=None, use_pruning=false, max_step=None,
                    max_length_diff=None, penalty=None, psi=None, psi_neg=true))]
#[allow(clippy::too_many_arguments)]
fn dtw_warping_paths<'py>(
    py: Python<'py>,
    s1: PyReadonlyArray1<'_, f64>,
    s2: PyReadonlyArray1<'_, f64>,
    window: Option<usize>,
    max_dist: Option<f64>,
    use_pruning: bool,
    max_step: Option<f64>,
    max_length_diff: Option<usize>,
    penalty: Option<f64>,
    psi: Option<Psi4>,
    psi_neg: bool,
) -> PyResult<(f64, Option<Bound<'py, PyArray2<f64>>>)> {
    let st = settings(
        window,
        max_dist,
        use_pruning,
        max_step,
        max_length_diff,
        penalty,
        psi,
    );
    let (a, b) = (slice1(&s1)?, slice1(&s2)?);
    if matches!(max_length_diff, Some(m) if a.len().abs_diff(b.len()) > m) {
        return Ok((f64::INFINITY, None));
    }
    let (d, wp) = py.detach(|| dtw::warping_paths_with(a, b, &st, psi_neg, false));
    Ok((d, Some(paths_to_numpy(py, wp)?)))
}

#[pyfunction]
#[pyo3(signature = (s1, s2, window=None, max_dist=None, use_pruning=false, max_step=None,
                    max_length_diff=None, penalty=None, psi=None))]
#[allow(clippy::too_many_arguments)]
fn dtw_warping_path(
    py: Python<'_>,
    s1: PyReadonlyArray1<'_, f64>,
    s2: PyReadonlyArray1<'_, f64>,
    window: Option<usize>,
    max_dist: Option<f64>,
    use_pruning: bool,
    max_step: Option<f64>,
    max_length_diff: Option<usize>,
    penalty: Option<f64>,
    psi: Option<Psi4>,
) -> PyResult<(Vec<(usize, usize)>, f64)> {
    let st = settings(
        window,
        max_dist,
        use_pruning,
        max_step,
        max_length_diff,
        penalty,
        psi,
    );
    let (a, b) = (slice1(&s1)?, slice1(&s2)?);
    Ok(py.detach(|| dtw::warping_path_with_distance(a, b, &st)))
}

#[pyfunction]
#[pyo3(signature = (paths, penalty=0.0, psi_1e=None))]
fn best_path(
    py: Python<'_>,
    paths: PyReadonlyArray2<'_, f64>,
    penalty: f64,
    psi_1e: Option<usize>,
) -> PyResult<Vec<(usize, usize)>> {
    let shape = paths.shape();
    let (r, c) = (shape[0], shape[1]);
    let data = match paths.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => paths.as_array().iter().copied().collect(),
    };
    let wp = WarpingPaths::from_vec(r, c, data);
    Ok(py.detach(|| crate::core::best_path_core(&wp, psi_1e, penalty)))
}

#[pyfunction]
#[pyo3(signature = (series, window=None, max_dist=None, use_pruning=false, max_step=None,
                    max_length_diff=None, penalty=None, psi=None, parallel=true, compact=false))]
#[allow(clippy::too_many_arguments)]
fn dtw_distance_matrix<'py>(
    py: Python<'py>,
    series: Vec<PyReadonlyArray1<'py, f64>>,
    window: Option<usize>,
    max_dist: Option<f64>,
    use_pruning: bool,
    max_step: Option<f64>,
    max_length_diff: Option<usize>,
    penalty: Option<f64>,
    psi: Option<Psi4>,
    parallel: bool,
    compact: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let st = settings(
        window,
        max_dist,
        use_pruning,
        max_step,
        max_length_diff,
        penalty,
        psi,
    );
    let slices = series
        .iter()
        .map(slice1)
        .collect::<PyResult<Vec<&[f64]>>>()?;
    let n = slices.len();
    let dists = py.detach(|| dtw::distance_matrix_compact(&slices, &st, parallel));
    matrix_out(py, dists, n, compact)
}

// ----------------------------------------------------------------- N-D ----

#[pyfunction]
#[pyo3(signature = (s1, s2, window=None, max_dist=None, use_pruning=false, max_step=None,
                    max_length_diff=None, penalty=None, psi=None))]
#[allow(clippy::too_many_arguments)]
fn ndim_distance(
    py: Python<'_>,
    s1: PyReadonlyArray2<'_, f64>,
    s2: PyReadonlyArray2<'_, f64>,
    window: Option<usize>,
    max_dist: Option<f64>,
    use_pruning: bool,
    max_step: Option<f64>,
    max_length_diff: Option<usize>,
    penalty: Option<f64>,
    psi: Option<Psi4>,
) -> PyResult<f64> {
    let st = settings(
        window,
        max_dist,
        use_pruning,
        max_step,
        max_length_diff,
        penalty,
        psi,
    );
    let ((a, d1), (b, d2)) = (slice2(&s1)?, slice2(&s2)?);
    check_dims(d1, d2)?;
    Ok(py.detach(|| dtw_ndim::distance(a, b, d1, &st)))
}

fn check_dims(d1: usize, d2: usize) -> PyResult<()> {
    if d1 != d2 || d1 == 0 {
        return Err(PyValueError::new_err(format!(
            "series must have the same, non-zero number of dimensions (got {d1} and {d2})"
        )));
    }
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (s1, s2, window=None, max_dist=None, use_pruning=false, max_step=None,
                    max_length_diff=None, penalty=None, psi=None, psi_neg=true))]
#[allow(clippy::too_many_arguments)]
fn ndim_warping_paths<'py>(
    py: Python<'py>,
    s1: PyReadonlyArray2<'_, f64>,
    s2: PyReadonlyArray2<'_, f64>,
    window: Option<usize>,
    max_dist: Option<f64>,
    use_pruning: bool,
    max_step: Option<f64>,
    max_length_diff: Option<usize>,
    penalty: Option<f64>,
    psi: Option<Psi4>,
    psi_neg: bool,
) -> PyResult<(f64, Option<Bound<'py, PyArray2<f64>>>)> {
    let st = settings(
        window,
        max_dist,
        use_pruning,
        max_step,
        max_length_diff,
        penalty,
        psi,
    );
    let ((a, d1), (b, d2)) = (slice2(&s1)?, slice2(&s2)?);
    check_dims(d1, d2)?;
    if matches!(max_length_diff, Some(m) if (a.len() / d1).abs_diff(b.len() / d2) > m) {
        return Ok((f64::INFINITY, None));
    }
    let (d, wp) = py.detach(|| dtw_ndim::warping_paths_with(a, b, d1, &st, psi_neg, false));
    Ok((d, Some(paths_to_numpy(py, wp)?)))
}

#[pyfunction]
#[pyo3(signature = (s1, s2, window=None, max_dist=None, use_pruning=false, max_step=None,
                    max_length_diff=None, penalty=None, psi=None))]
#[allow(clippy::too_many_arguments)]
fn ndim_warping_path(
    py: Python<'_>,
    s1: PyReadonlyArray2<'_, f64>,
    s2: PyReadonlyArray2<'_, f64>,
    window: Option<usize>,
    max_dist: Option<f64>,
    use_pruning: bool,
    max_step: Option<f64>,
    max_length_diff: Option<usize>,
    penalty: Option<f64>,
    psi: Option<Psi4>,
) -> PyResult<(Vec<(usize, usize)>, f64)> {
    let st = settings(
        window,
        max_dist,
        use_pruning,
        max_step,
        max_length_diff,
        penalty,
        psi,
    );
    let ((a, d1), (b, d2)) = (slice2(&s1)?, slice2(&s2)?);
    check_dims(d1, d2)?;
    Ok(py.detach(|| dtw_ndim::warping_path_with_distance(a, b, d1, &st)))
}

#[pyfunction]
#[pyo3(signature = (series, window=None, max_dist=None, use_pruning=false, max_step=None,
                    max_length_diff=None, penalty=None, psi=None, parallel=true, compact=false))]
#[allow(clippy::too_many_arguments)]
fn ndim_distance_matrix<'py>(
    py: Python<'py>,
    series: Vec<PyReadonlyArray2<'py, f64>>,
    window: Option<usize>,
    max_dist: Option<f64>,
    use_pruning: bool,
    max_step: Option<f64>,
    max_length_diff: Option<usize>,
    penalty: Option<f64>,
    psi: Option<Psi4>,
    parallel: bool,
    compact: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let st = settings(
        window,
        max_dist,
        use_pruning,
        max_step,
        max_length_diff,
        penalty,
        psi,
    );
    let parts = series.iter().map(slice2).collect::<PyResult<Vec<_>>>()?;
    let ndim = parts.first().map_or(1, |p| p.1);
    for p in &parts {
        check_dims(ndim, p.1)?;
    }
    let slices: Vec<&[f64]> = parts.iter().map(|p| p.0).collect();
    let n = slices.len();
    let dists = py.detach(|| dtw_ndim::distance_matrix_compact(&slices, ndim, &st, parallel));
    matrix_out(py, dists, n, compact)
}

/// Native extension module `dtaidistance_rs._dtaidistance_rs`.
#[pymodule]
fn _dtaidistance_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("PARALLEL", cfg!(feature = "parallel"))?;
    m.add_function(wrap_pyfunction!(dtw_distance, m)?)?;
    m.add_function(wrap_pyfunction!(dtw_warping_paths, m)?)?;
    m.add_function(wrap_pyfunction!(dtw_warping_path, m)?)?;
    m.add_function(wrap_pyfunction!(best_path, m)?)?;
    m.add_function(wrap_pyfunction!(dtw_distance_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(ndim_distance, m)?)?;
    m.add_function(wrap_pyfunction!(ndim_warping_paths, m)?)?;
    m.add_function(wrap_pyfunction!(ndim_warping_path, m)?)?;
    m.add_function(wrap_pyfunction!(ndim_distance_matrix, m)?)?;
    Ok(())
}
