"""Benchmark dtaidistance_rs against dtaidistance (pure Python and C / OpenMP).

Usage::

    python benchmarks/bench.py            # full run (pure-Python cases take ~2 min)
    python benchmarks/bench.py --quick    # skip the slowest pure-Python cases

Prints a Markdown table (also written to benchmarks/results.md).
"""
import argparse
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

import dtaidistance
from dtaidistance import dtw as ref_dtw
from dtaidistance import dtw_ndim as ref_ndim

import dtaidistance_rs
from dtaidistance_rs import dtw, dtw_ndim


def cpu_name():
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            if line.startswith("Model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown CPU"


def bench(fn, min_time=0.5, max_repeat=20):
    """Best-of-N wall time in seconds (N adapts to the runtime of one call)."""
    t0 = time.perf_counter()
    fn()
    first = time.perf_counter() - t0
    if first > min_time:
        return first
    best = first
    total = first
    n = 1
    while total < min_time and n < max_repeat:
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        best = min(best, dt)
        total += dt
        n += 1
    return best


def fmt(t):
    if t is None:
        return "—"
    if t >= 1:
        return f"{t:.2f} s"
    if t >= 1e-3:
        return f"{t * 1e3:.2f} ms"
    return f"{t * 1e6:.1f} µs"


def speedup(ref, rs):
    return "—" if ref is None else f"{ref / rs:,.1f}×"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip slow pure-Python cases")
    args = ap.parse_args()

    omp = ref_dtw.dtw_cc_omp is not None and ref_dtw.dtw_cc_omp.is_openmp_supported()
    has_c = ref_dtw.dtw_cc is not None
    rng = np.random.default_rng(2026)

    def walk(n, d=None):
        return np.cumsum(rng.standard_normal((n,) if d is None else (n, d)), axis=0)

    rows = []

    def add(name, f_py, f_c, f_rs, py_limit=None):
        skip_py = f_py is None or (args.quick and py_limit)
        t_py = None if skip_py else bench(f_py, min_time=0.2, max_repeat=3)
        t_c = bench(f_c) if (f_c and has_c) else None
        t_rs = bench(f_rs)
        rows.append((name, t_py, t_c, t_rs))
        print(f"{name:42s} py={fmt(t_py):>10s} c={fmt(t_c):>10s} rs={fmt(t_rs):>10s}", flush=True)

    # 1-D distance & warping_paths
    for n in (200, 1000, 2000):
        a, b = walk(n), walk(n)
        add(f"1-D distance, n={n}",
            lambda: ref_dtw.distance(a, b),
            lambda: ref_dtw.distance(a, b, use_c=True),
            lambda: dtw.distance(a, b), py_limit=n > 200)
    for n in (200, 1000, 2000):
        a, b = walk(n), walk(n)
        add(f"1-D warping_paths, n={n}",
            lambda: ref_dtw.warping_paths(a, b),
            lambda: ref_dtw.warping_paths(a, b, use_c=True),
            lambda: dtw.warping_paths(a, b), py_limit=n > 200)
    a, b = walk(1000), walk(1000)
    add("1-D distance, n=1000, window=50, psi=5",
        lambda: ref_dtw.distance(a, b, window=50, psi=5),
        lambda: ref_dtw.distance(a, b, window=50, psi=5, use_c=True),
        lambda: dtw.distance(a, b, window=50, psi=5))
    add("1-D warping_path, n=1000",
        lambda: ref_dtw.warping_path(a, b),
        lambda: ref_dtw.warping_path(a, b, use_c=True),
        lambda: dtw.warping_path(a, b), py_limit=True)

    # N-D
    for n in (500, 1500):
        x, y = walk(n, 3), walk(n, 3)
        add(f"N-D (d=3) distance, n={n}",
            lambda: ref_ndim.distance(x, y),
            lambda: ref_ndim.distance(x, y, use_c=True),
            lambda: dtw_ndim.distance(x, y), py_limit=True)
        add(f"N-D (d=3) warping_paths, n={n}",
            lambda: ref_ndim.warping_paths(x, y),
            lambda: ref_dtw.warping_paths(x, y, use_c=True, use_ndim=True),
            lambda: dtw_ndim.warping_paths(x, y), py_limit=True)

    # Distance matrices
    series = [walk(200) for _ in range(50)]
    add("distance_matrix 50×200 (serial)",
        lambda: ref_dtw.distance_matrix(series, parallel=False),
        lambda: ref_dtw.distance_matrix(series, use_c=True, parallel=False),
        lambda: dtw.distance_matrix(series, parallel=False), py_limit=True)
    add("distance_matrix 50×200 (parallel; C=OpenMP)" if omp else
        "distance_matrix 50×200 (parallel; C=multiprocessing)",
        None,
        lambda: ref_dtw.distance_matrix_fast(series),
        lambda: dtw.distance_matrix_fast(series))
    nd = [walk(200, 3) for _ in range(50)]
    add("N-D (d=3) distance_matrix 50×200 (parallel)",
        None,
        lambda: ref_ndim.distance_matrix_fast(nd),
        lambda: dtw_ndim.distance_matrix_fast(nd))

    hw = f"{cpu_name()}, {os.cpu_count()} vCPU, {platform.system()} {platform.release()}"
    header = [
        f"Hardware: {hw}  ",
        f"Python {platform.python_version()}, numpy {np.__version__}, "
        f"dtaidistance {dtaidistance.__version__} (C: {has_c}, OpenMP: {omp}), "
        f"dtaidistance_rs {dtaidistance_rs.__version__}",
        "",
        "| Workload | dtaidistance (pure Python) | dtaidistance (C, `use_c=True`) "
        "| dtaidistance_rs | speedup vs Python | speedup vs C |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines = header + [
        f"| {name} | {fmt(tp)} | {fmt(tc)} | {fmt(tr)} | {speedup(tp, tr)} | {speedup(tc, tr)} |"
        for name, tp, tc, tr in rows
    ]
    text = "\n".join(lines)
    print()
    print(text)
    out = Path(__file__).with_name("results.md")
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
