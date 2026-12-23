# Copyright 2016-2018 KU Leuven, DTAI Research Group (Wannes Meert et al.)
# Copyright (c) 2026 Preston Cook (Rust port)
# Licensed under the Apache License, Version 2.0.
"""Dynamic Time Warping for 1-D series (mirror of ``dtaidistance.dtw``).

All functions accept Python lists/tuples or NumPy arrays of any numeric dtype
(converted to contiguous ``float64``). Computations run in Rust with the GIL
released.
"""
import numpy as np

from . import _dtaidistance_rs as _rs
from ._common import as_1d, settings_kwargs

__all__ = [
    "distance",
    "distance_fast",
    "warping_paths",
    "warping_paths_fast",
    "warping_path",
    "best_path",
    "distance_matrix",
    "distance_matrix_fast",
    "ub_euclidean",
]

inf = float("inf")


def distance(s1, s2, window=None, max_dist=None, use_pruning=False, max_step=None,
             max_length_diff=None, penalty=None, psi=None):
    """Dynamic Time Warping distance (see ``dtaidistance.dtw.distance``).

    Uses a compact two-row matrix (O(m) memory)::

        wps[i, j] = (s1[i]-s2[j])**2 + min(wps[i-1, j  ] + penalty**2,
                                           wps[i  , j-1] + penalty**2,
                                           wps[i-1, j-1])
        dtw = sqrt(wps[-1, -1])
    """
    kw = settings_kwargs(window, max_dist, use_pruning, max_step, max_length_diff, penalty, psi)
    return _rs.dtw_distance(as_1d(s1), as_1d(s2), **kw)


def distance_fast(s1, s2, window=None, max_dist=None, use_pruning=True, max_step=None,
                  max_length_diff=None, penalty=None, psi=None):
    """Same as :func:`distance` with ``use_pruning=True`` by default (like dtaidistance)."""
    return distance(s1, s2, window=window, max_dist=max_dist, use_pruning=use_pruning,
                    max_step=max_step, max_length_diff=max_length_diff, penalty=penalty, psi=psi)


def warping_paths(s1, s2, window=None, max_dist=None, use_pruning=False, max_step=None,
                  max_length_diff=None, penalty=None, psi=None, psi_neg=True):
    """Distance and the full warping-paths matrix of shape ``(len(s1)+1, len(s2)+1)``.

    Returns ``(inf, None)`` if ``max_length_diff`` is exceeded (as dtaidistance).
    """
    kw = settings_kwargs(window, max_dist, use_pruning, max_step, max_length_diff, penalty, psi)
    return _rs.dtw_warping_paths(as_1d(s1), as_1d(s2), psi_neg=bool(psi_neg), **kw)


warping_paths_fast = warping_paths


def warping_path(from_s, to_s, window=None, max_dist=None, use_pruning=False, max_step=None,
                 max_length_diff=None, penalty=None, psi=None, include_distance=False):
    """Optimal warping path as a list of ``(i, j)`` tuples (see ``dtaidistance.dtw.warping_path``)."""
    kw = settings_kwargs(window, max_dist, use_pruning, max_step, max_length_diff, penalty, psi)
    path, d = _rs.dtw_warping_path(as_1d(from_s), as_1d(to_s), **kw)
    if include_distance:
        return path, d
    return path


def best_path(paths, penalty=0):
    """Optimal path from a warping-paths matrix (see ``dtaidistance.dtw.best_path``)."""
    paths = np.ascontiguousarray(paths, dtype=np.float64)
    if paths.ndim != 2:
        raise ValueError("paths must be a 2-D matrix")
    return _rs.best_path(paths, penalty=float(penalty))


def _series_list(s):
    if isinstance(s, np.ndarray) and s.ndim == 2:
        return [as_1d(row) for row in s]
    return [as_1d(x) for x in s]


def distance_matrix(s, window=None, max_dist=None, use_pruning=False, max_step=None,
                    max_length_diff=None, penalty=None, psi=None, parallel=True, compact=False):
    """Distance matrix for all series in ``s`` (list of series or 2-D array, one series per row).

    Returns a full symmetric ``(n, n)`` matrix with a zero diagonal (as
    ``dtaidistance.dtw.distance_matrix``), or the condensed upper triangle if
    ``compact=True``. ``parallel=True`` uses all cores (rayon).
    """
    kw = settings_kwargs(window, max_dist, use_pruning, max_step, max_length_diff, penalty, psi)
    return _rs.dtw_distance_matrix(_series_list(s), parallel=bool(parallel),
                                   compact=bool(compact), **kw)


def distance_matrix_fast(s, window=None, max_dist=None, use_pruning=False, max_step=None,
                         max_length_diff=None, penalty=None, psi=None, parallel=True,
                         compact=False):
    """Same as :func:`distance_matrix` (always compiled; parallel by default)."""
    return distance_matrix(s, window=window, max_dist=max_dist, use_pruning=use_pruning,
                           max_step=max_step, max_length_diff=max_length_diff, penalty=penalty,
                           psi=psi, parallel=parallel, compact=compact)


def ub_euclidean(s1, s2):
    """Euclidean upper bound (supports different lengths)."""
    a, b = as_1d(s1), as_1d(s2)
    n = min(len(a), len(b))
    ub = float(np.sum((a[:n] - b[:n]) ** 2))
    if len(a) > len(b):
        ub += float(np.sum((a[n:] - b[n - 1]) ** 2))
    elif len(a) < len(b):
        ub += float(np.sum((a[n - 1] - b[n:]) ** 2))
    return ub ** 0.5
