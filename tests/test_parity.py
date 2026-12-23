"""Parity tests: dtaidistance_rs vs dtaidistance 2.5.1.

Reference is the pure-Python implementation (``use_c=False``, dtaidistance's
default). The only exception is ``warping_paths``/``warping_path`` with
``max_step``: the pure-Python version raises ``AttributeError``
(``adj_max_step_clip`` is undefined in 2.5.1), so those cases are compared to
the C implementation (``use_c=True``).

Run with ``pytest -v``; a parity summary is printed at the end of the session.
"""
import itertools
import math
import sys
import zlib

import numpy as np
import pytest

from dtaidistance import dtw as ref_dtw
from dtaidistance import dtw_ndim as ref_ndim

from dtaidistance_rs import dtw, dtw_ndim

STATS = {
    "distance_cases": 0,
    "distance_exact": 0,
    "matrix_cases": 0,
    "matrix_exact": 0,
    "path_cases": 0,
    "path_exact": 0,
    "dm_cases": 0,
    "dm_exact": 0,
    "c_cases": 0,
    "c_exact": 0,
    "max_abs_diff": 0.0,
    "max_rel_diff": 0.0,
}


# ----------------------------------------------------------------- helpers --

def _record(a, b):
    a, b = float(a), float(b)
    if math.isinf(a) or math.isinf(b):
        assert a == b, f"inf mismatch: {a} vs {b}"
        return True
    diff = abs(a - b)
    STATS["max_abs_diff"] = max(STATS["max_abs_diff"], diff)
    if b != 0:
        STATS["max_rel_diff"] = max(STATS["max_rel_diff"], diff / abs(b))
    assert diff <= 1e-9 * max(1.0, abs(b)), f"{a} vs {b}"
    return a == b


def check_distance(got, expect):
    STATS["distance_cases"] += 1
    STATS["distance_exact"] += _record(got, expect)


def check_matrix(got, expect):
    STATS["matrix_cases"] += 1
    if expect is None:
        assert got is None
        STATS["matrix_exact"] += 1
        return
    assert got is not None
    assert got.shape == expect.shape
    assert np.array_equal(np.isinf(got), np.isinf(expect)), "inf masks differ"
    assert np.array_equal(got == -1, expect == -1), "psi (-1) masks differ"
    fin = np.isfinite(expect)
    if fin.any():
        diff = np.abs(got[fin] - expect[fin])
        STATS["max_abs_diff"] = max(STATS["max_abs_diff"], float(diff.max()))
        nz = expect[fin] != 0
        if nz.any():
            rel = diff[nz] / np.abs(expect[fin][nz])
            STATS["max_rel_diff"] = max(STATS["max_rel_diff"], float(rel.max()))
        np.testing.assert_allclose(got[fin], expect[fin], rtol=1e-12, atol=1e-12)
    STATS["matrix_exact"] += bool(np.array_equal(got, expect))


def check_path(got, expect):
    STATS["path_cases"] += 1
    expect = [(int(i), int(j)) for i, j in expect]
    assert got == expect
    STATS["path_exact"] += 1


def check_dm(got, expect):
    STATS["dm_cases"] += 1
    assert got.shape == expect.shape
    assert np.array_equal(np.isinf(got), np.isinf(expect))
    fin = np.isfinite(expect)
    np.testing.assert_allclose(got[fin], expect[fin], rtol=1e-12, atol=1e-12)
    diff = np.abs(got[fin] - expect[fin])
    if diff.size:
        STATS["max_abs_diff"] = max(STATS["max_abs_diff"], float(diff.max()))
    STATS["dm_exact"] += bool(np.array_equal(got, expect))


def random_walk(rng, n, ndim=None, integer=False):
    shape = (n,) if ndim is None else (n, ndim)
    if integer:
        return rng.integers(-2, 3, size=shape).astype(np.float64)
    return np.cumsum(rng.standard_normal(shape), axis=0)


def _kwargs(window=None, penalty=None, psi=None, max_dist=None, max_step=None,
            max_length_diff=None, use_pruning=False):
    kw = {}
    for k, v in dict(window=window, penalty=penalty, psi=psi, max_dist=max_dist,
                     max_step=max_step, max_length_diff=max_length_diff).items():
        if v is not None:
            kw[k] = v
    if use_pruning:
        kw["use_pruning"] = True
    return kw


def ref_warping_paths(mod, s1, s2, kw):
    if kw.get("max_step"):
        # Pure Python raises AttributeError for max_step in 2.5.1 -> C reference.
        return ref_dtw.warping_paths(s1, s2, use_c=True, use_ndim=(mod is ref_ndim), **kw)
    return mod.warping_paths(s1, s2, **kw)


def ref_warping_path(mod, s1, s2, kw):
    if kw.get("max_step"):
        # Python's warping_path algorithm (best_path(paths, dtw_settings=...)) applied to
        # the C matrix. dtaidistance's C warping_path additionally uses the penalty while
        # backtracking, which the (default) Python implementation does not.
        _, paths = ref_warping_paths(mod, s1, s2, kw)
        settings = ref_dtw.DTWSettings(**kw)
        return ref_dtw.best_path(paths, dtw_settings=settings)
    return mod.warping_path(s1, s2, **kw)


# ------------------------------------------------------------- 1-D: grid ---

WINDOWS = [None, 5, 20, 50]
PENALTIES = [None, 0.1, 0.5, 2.0]
PSIS = [None, 0, 3, (2, 3, 1, 4)]


@pytest.mark.parametrize("window,penalty,psi", list(itertools.product(WINDOWS, PENALTIES, PSIS)))
def test_1d_grid(window, penalty, psi):
    """All window x penalty x psi combinations on equal and unequal lengths."""
    rng = np.random.default_rng(zlib.crc32(repr((window, penalty, psi)).encode()))
    for n, m in [(30, 30), (25, 41), (60, 37)]:
        s1, s2 = random_walk(rng, n), random_walk(rng, m)
        kw = _kwargs(window=window, penalty=penalty, psi=psi)
        check_distance(dtw.distance(s1, s2, **kw), ref_dtw.distance(s1, s2, **kw))
        d, wp = dtw.warping_paths(s1, s2, **kw)
        rd, rwp = ref_dtw.warping_paths(s1, s2, **kw)
        check_distance(d, rd)
        check_matrix(wp, rwp)
        check_path(dtw.best_path(wp), ref_dtw.best_path(rwp))
        check_path(dtw.warping_path(s1, s2, **kw), ref_dtw.warping_path(s1, s2, **kw))


# ---------------------------------------------------------- 1-D: random ----

def _random_1d_case(seed):
    rng = np.random.default_rng(1000 + seed)
    n = int(rng.integers(10, 501))
    m = n if seed % 3 == 0 else int(rng.integers(10, 501))
    integer = seed % 5 == 0  # integer-valued series => many ties in best_path
    s1 = random_walk(rng, n, integer=integer)
    s2 = random_walk(rng, m, integer=integer)
    kw = _kwargs(
        window=[None, 5, 20, 50][int(rng.integers(4))],
        penalty=[None, 0.1, 0.5, 2.0][int(rng.integers(4))],
        psi=[None, 0, 3, (2, 3, 1, 4)][int(rng.integers(4))],
        use_pruning=bool(rng.integers(2)),
    )
    extra = seed % 6
    base = ref_dtw.distance(s1, s2, **kw)
    if extra == 1 and math.isfinite(base):
        kw["max_dist"] = base * float(rng.choice([0.8, 1.0, 1.3]))
    elif extra == 2:
        kw["max_step"] = float(rng.choice([1.5, 3.0, 10.0]))
        kw.pop("psi", None)  # C reference (see module docstring) differs from Python for psi
        kw.pop("use_pruning", None)
    elif extra == 3:
        kw["max_length_diff"] = int(rng.choice([0, 5, 50, 1000]))
    return s1, s2, kw


@pytest.mark.parametrize("seed", range(60))
def test_1d_random(seed):
    s1, s2, kw = _random_1d_case(seed)
    check_distance(dtw.distance(s1, s2, **kw), ref_dtw.distance(s1, s2, **kw))
    d, wp = dtw.warping_paths(s1, s2, **kw)
    rd, rwp = ref_warping_paths(ref_dtw, s1, s2, kw)
    check_distance(d, rd)
    check_matrix(wp, rwp)
    if rwp is not None:
        check_path(dtw.best_path(wp), ref_dtw.best_path(rwp))
        check_path(dtw.warping_path(s1, s2, **kw), ref_warping_path(ref_dtw, s1, s2, kw))


def test_1d_ties_integer_series():
    """Integer-valued series with many equal-cost alternatives: tie-breaking must match."""
    rng = np.random.default_rng(7)
    for _ in range(20):
        s1 = rng.integers(0, 2, size=int(rng.integers(5, 40))).astype(float)
        s2 = rng.integers(0, 2, size=int(rng.integers(5, 40))).astype(float)
        for kw in [{}, {"psi": 2}, {"window": 3}, {"penalty": 0.5}]:
            _, wp = dtw.warping_paths(s1, s2, **kw)
            _, rwp = ref_dtw.warping_paths(s1, s2, **kw)
            check_matrix(wp, rwp)
            check_path(dtw.best_path(wp), ref_dtw.best_path(rwp))
            check_path(dtw.warping_path(s1, s2, **kw), ref_dtw.warping_path(s1, s2, **kw))


def test_1d_input_types():
    """Lists, tuples, int and float32 arrays are converted to float64 like NumPy would."""
    rng = np.random.default_rng(3)
    a = rng.integers(-5, 5, size=40)
    b = rng.integers(-5, 5, size=33)
    ref = ref_dtw.distance(a.astype(float), b.astype(float))
    for x, y in [(a, b), (list(a), tuple(b)), (a.astype(np.float32), b.astype(np.int16))]:
        check_distance(dtw.distance(x, y), ref)
    f32 = rng.standard_normal(30).astype(np.float32)
    check_distance(dtw.distance(f32, f32[::-1]),
                   ref_dtw.distance(f32.astype(float), f32[::-1].astype(float)))
    # Non-contiguous input.
    c = rng.standard_normal(80)
    check_distance(dtw.distance(c[::2], c[1::2]), ref_dtw.distance(c[::2].copy(), c[1::2].copy()))


def test_1d_max_length_diff_returns_none():
    s1, s2 = np.arange(10.0), np.arange(20.0)
    d, wp = dtw.warping_paths(s1, s2, max_length_diff=3)
    rd, rwp = ref_dtw.warping_paths(s1, s2, max_length_diff=3)
    assert d == rd == math.inf and wp is None and rwp is None


@pytest.mark.parametrize("n,m,window,psi", [(100, 100, 5, 10), (101, 101, 5, 10),
                                            (80, 90, 3, 8), (60, 60, 2, (0, 0, 0, 9))])
def test_psi_wider_than_window(n, m, window, psi):
    """Upstream ``distance`` reads outside the compact row when psi_2e exceeds the band
    (Python raises ValueError / C returns 0.0 for some lengths). dtaidistance_rs returns
    the well-defined value from ``warping_paths``, which it matches exactly."""
    rng = np.random.default_rng(n + m)
    s1, s2 = random_walk(rng, n), random_walk(rng, m)
    kw = dict(window=window, psi=psi)
    rd, rwp = ref_dtw.warping_paths(s1, s2, **kw)
    check_distance(dtw.distance(s1, s2, **kw), rd)
    d, wp = dtw.warping_paths(s1, s2, **kw)
    check_distance(d, rd)
    check_matrix(wp, rwp)
    check_path(dtw.warping_path(s1, s2, **kw), ref_dtw.warping_path(s1, s2, **kw))


def test_psi_int_and_tuple_forms():
    rng = np.random.default_rng(5)
    s1, s2 = random_walk(rng, 50), random_walk(rng, 45)
    for psi in [2, (2,), (1, 2, 3, 4), [4, 0, 0, 4]]:
        rpsi = tuple(psi) if isinstance(psi, list) else psi
        check_distance(dtw.distance(s1, s2, psi=psi), ref_dtw.distance(s1, s2, psi=rpsi))


# --------------------------------------------------------------- N-D -------

@pytest.mark.parametrize("ndim", [2, 3, 5, 8, 10])
@pytest.mark.parametrize("kw", [
    {},
    {"window": 5},
    {"window": 20, "penalty": 0.5},
    {"penalty": 0.1},
    {"psi": 3},
    {"psi": (2, 3, 1, 4), "window": 10},
    {"use_pruning": True},
    {"max_step": 3.0},
])
def test_ndim(ndim, kw):
    rng = np.random.default_rng(ndim * 31 + len(str(kw)))
    for n, m in [(40, 40), (35, 52)]:
        s1 = random_walk(rng, n, ndim=ndim)
        s2 = random_walk(rng, m, ndim=ndim)
        check_distance(dtw_ndim.distance(s1, s2, **kw), ref_ndim.distance(s1, s2, **kw))
        d, wp = dtw_ndim.warping_paths(s1, s2, **kw)
        rd, rwp = ref_warping_paths(ref_ndim, s1, s2, kw)
        check_distance(d, rd)
        check_matrix(wp, rwp)
        check_path(dtw_ndim.best_path(wp), ref_dtw.best_path(rwp))
        check_path(dtw_ndim.warping_path(s1, s2, **kw), ref_warping_path(ref_ndim, s1, s2, kw))


# ------------------------------------------------------- distance matrix ---

@pytest.mark.parametrize("kw", [{}, {"window": 10}, {"penalty": 0.5, "psi": 2},
                                {"use_pruning": True}, {"max_length_diff": 20}])
@pytest.mark.parametrize("parallel", [True, False])
def test_distance_matrix_1d(kw, parallel):
    rng = np.random.default_rng(11)
    series = [random_walk(rng, int(rng.integers(20, 80))) for _ in range(15)]
    got = dtw.distance_matrix(series, parallel=parallel, **kw)
    expect = ref_dtw.distance_matrix(series, **kw)
    check_dm(got, expect)
    check_dm(dtw.distance_matrix_fast(series, **kw), expect)
    compact = dtw.distance_matrix(series, compact=True, **kw)
    ref_compact = np.asarray(ref_dtw.distance_matrix(series, compact=True, **kw))
    np.testing.assert_allclose(compact, ref_compact, rtol=1e-12)


def test_distance_matrix_1d_vs_c_fast():
    rng = np.random.default_rng(12)
    series = np.cumsum(rng.standard_normal((15, 60)), axis=1)  # 2-D array input
    check_dm(dtw.distance_matrix_fast(series, window=10),
             ref_dtw.distance_matrix_fast(series, window=10))


@pytest.mark.parametrize("ndim", [2, 3, 5])
@pytest.mark.parametrize("kw", [{}, {"window": 8, "penalty": 0.3}, {"psi": 2}])
def test_distance_matrix_ndim(ndim, kw):
    rng = np.random.default_rng(13 + ndim)
    series = [random_walk(rng, int(rng.integers(15, 50)), ndim=ndim) for _ in range(15)]
    got = dtw_ndim.distance_matrix(series, **kw)
    expect = ref_ndim.distance_matrix(series, **kw)
    check_dm(got, expect)
    check_dm(dtw_ndim.distance_matrix_fast(series, **kw), expect)


# ------------------------------------------------- bitwise vs C (use_c) ----
#
# Pure-Python dtaidistance evaluates ``(x - y) ** 2`` on scalars through libm
# ``pow(x, 2)``, which (on glibc) is 1 ulp away from the correctly rounded
# ``x * x`` for ~0.1% of inputs; dtaidistance's C library, NumPy array
# arithmetic and this crate all use ``x * x``. Hence some warping-path cells
# differ from pure Python in the last bit, but everything is bit-identical to
# the C implementation wherever C and Python share semantics.

C_CASES = [
    {}, {"window": 5}, {"window": 20, "penalty": 0.5}, {"penalty": 2.0},
    {"max_step": 3.0}, {"window": 50, "penalty": 0.1, "max_step": 2.0},
]


def assert_close_to_c(a, b, rtol=1e-14, atol=1e-12):
    """Exact inf/nan/-1 masks; finite values within rtol (max rel diff checked)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert np.array_equal(np.isinf(a), np.isinf(b))
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.array_equal(a == -1, b == -1)
    assert np.array_equal(a[np.isinf(a)], b[np.isinf(b)])  # same-signed infs
    assert np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
    fin = np.isfinite(a) & np.isfinite(b) & (a != -1) & (b != -1) & (b != 0)
    if fin.any():
        rel = np.max(np.abs(a[fin] - b[fin]) / np.abs(b[fin]))
        assert rel <= rtol, f"max rel diff {rel:.3e} > {rtol}"


@pytest.mark.parametrize("ndim", [None, 2, 3, 5])
@pytest.mark.parametrize("kw", C_CASES)
def test_bitwise_vs_c(ndim, kw):
    rng = np.random.default_rng(99 + len(C_CASES) * (ndim or 1))
    for n, m in [(200, 200), (150, 260)]:
        s1, s2 = random_walk(rng, n, ndim=ndim), random_walk(rng, m, ndim=ndim)
        use_ndim = ndim is not None
        mod = dtw_ndim if use_ndim else dtw
        d = mod.distance(s1, s2, **kw)
        dc = ref_dtw.distance(s1, s2, use_c=True, use_ndim=use_ndim, **kw)
        dist_kw = dict(kw, psi=2)  # C and Python share psi semantics for distance
        dp = mod.distance(s1, s2, **dist_kw)
        dpc = ref_dtw.distance(s1, s2, use_c=True, use_ndim=use_ndim, **dist_kw)
        dw, wp = mod.warping_paths(s1, s2, **kw)
        dwc, wpc = ref_dtw.warping_paths(s1, s2, use_c=True, use_ndim=use_ndim, **kw)
        STATS["c_cases"] += 1
        if sys.platform != "win32" or ndim is None:
            exact = d == dc and dp == dpc and dw == dwc and np.array_equal(wp, wpc)
            assert exact, f"not bit-identical to C: {d} {dc} {dp} {dpc} {dw} {dwc}"
            STATS["c_exact"] += 1
        else:
            # MSVC contracts FMA in the C N-D squared-difference sum; Rust does
            # strict mul+add, so allow ~1-2 ulp differences.
            assert_close_to_c(np.array([d, dp, dw]), np.array([dc, dpc, dwc]))
            assert_close_to_c(wp, wpc)
        check_path(mod.best_path(wp), ref_dtw.best_path(wpc))


# ----------------------------------------------------------------- misc ----

def test_signatures_match_reference_names():
    import inspect
    for fn in ["distance", "warping_paths", "warping_path"]:
        params = list(inspect.signature(getattr(dtw, fn)).parameters)
        assert params[2:9] == ["window", "max_dist", "use_pruning", "max_step",
                               "max_length_diff", "penalty", "psi"]
    params = inspect.signature(dtw.distance_matrix).parameters
    assert "parallel" in params and params["parallel"].default is True


def test_releases_gil_and_threads():
    """Concurrent calls from Python threads must give identical results."""
    from concurrent.futures import ThreadPoolExecutor
    rng = np.random.default_rng(17)
    pairs = [(random_walk(rng, 300), random_walk(rng, 280)) for _ in range(8)]
    serial = [dtw.distance(a, b) for a, b in pairs]
    with ThreadPoolExecutor(4) as ex:
        threaded = list(ex.map(lambda p: dtw.distance(*p), pairs))
    assert serial == threaded
