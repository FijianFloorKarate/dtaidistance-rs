# Copyright 2016-2018 KU Leuven, DTAI Research Group (Wannes Meert et al.)
# Copyright (c) 2026 Preston Cook (Rust port)
# Licensed under the Apache License, Version 2.0.
"""Dependent DTW (DTW_D) for N-dimensional series (mirror of ``dtaidistance.dtw_ndim``).

A series is an array of shape ``(length, ndim)``.
"""
from . import _dtaidistance_rs as _rs
from ._common import as_2d, settings_kwargs
from .dtw import best_path

__all__ = [
    "distance",
    "distance_fast",
    "warping_paths",
    "warping_paths_fast",
    "warping_path",
    "best_path",
    "distance_matrix",
    "distance_matrix_fast",
]


def _pair(s1, s2):
    a = as_2d(s1)
    b = as_2d(s2, ndim=a.shape[1])
    return a, b


def distance(s1, s2, window=None, max_dist=None, use_pruning=False, max_step=None,
             max_length_diff=None, penalty=None, psi=None):
    """Dependent DTW distance between two N-D series (see ``dtaidistance.dtw_ndim.distance``)."""
    kw = settings_kwargs(window, max_dist, use_pruning, max_step, max_length_diff, penalty, psi)
    a, b = _pair(s1, s2)
    return _rs.ndim_distance(a, b, **kw)


def distance_fast(s1, s2, window=None, max_dist=None, use_pruning=False, max_step=None,
                  max_length_diff=None, penalty=None, psi=None):
    """Alias of :func:`distance`."""
    return distance(s1, s2, window=window, max_dist=max_dist, use_pruning=use_pruning,
                    max_step=max_step, max_length_diff=max_length_diff, penalty=penalty, psi=psi)


def warping_paths(s1, s2, window=None, max_dist=None, use_pruning=False, max_step=None,
                  max_length_diff=None, penalty=None, psi=None, psi_neg=True):
    """Distance and full ``(len(s1)+1, len(s2)+1)`` warping-paths matrix."""
    kw = settings_kwargs(window, max_dist, use_pruning, max_step, max_length_diff, penalty, psi)
    a, b = _pair(s1, s2)
    return _rs.ndim_warping_paths(a, b, psi_neg=bool(psi_neg), **kw)


warping_paths_fast = warping_paths


def warping_path(from_s, to_s, window=None, max_dist=None, use_pruning=False, max_step=None,
                 max_length_diff=None, penalty=None, psi=None, include_distance=False):
    """Optimal warping path between two N-D series."""
    kw = settings_kwargs(window, max_dist, use_pruning, max_step, max_length_diff, penalty, psi)
    a, b = _pair(from_s, to_s)
    path, d = _rs.ndim_warping_path(a, b, **kw)
    if include_distance:
        return path, d
    return path


def distance_matrix(s, ndim=None, window=None, max_dist=None, use_pruning=False, max_step=None,
                    max_length_diff=None, penalty=None, psi=None, parallel=True, compact=False):
    """Distance matrix for N-D series ``s`` (list of ``(length, ndim)`` arrays or a 3-D array)."""
    kw = settings_kwargs(window, max_dist, use_pruning, max_step, max_length_diff, penalty, psi)
    series = [as_2d(x, ndim=ndim) for x in s]
    if series and ndim is None:
        ndim = series[0].shape[1]
        for x in series:
            if x.shape[1] != ndim:
                raise ValueError("all series must have the same number of dimensions")
    return _rs.ndim_distance_matrix(series, parallel=bool(parallel), compact=bool(compact), **kw)


def distance_matrix_fast(s, ndim=None, window=None, max_dist=None, use_pruning=False,
                         max_step=None, max_length_diff=None, penalty=None, psi=None,
                         parallel=True, compact=False):
    """Same as :func:`distance_matrix` (parallel by default)."""
    return distance_matrix(s, ndim=ndim, window=window, max_dist=max_dist,
                           use_pruning=use_pruning, max_step=max_step,
                           max_length_diff=max_length_diff, penalty=penalty, psi=psi,
                           parallel=parallel, compact=compact)

