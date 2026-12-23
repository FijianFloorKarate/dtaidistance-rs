# Copyright (c) 2026 Preston Cook (Rust port)
# Licensed under the Apache License, Version 2.0.
"""Argument normalisation shared by :mod:`dtw` and :mod:`dtw_ndim`."""
import numbers

import numpy as np


def as_1d(s):
    """Convert a 1-D sequence (list, tuple, array of any numeric dtype) to contiguous float64."""
    a = np.ascontiguousarray(s, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"expected a 1-D series, got an array with shape {a.shape}")
    return a


def as_2d(s, ndim=None):
    """Convert an N-D series of shape (length, ndim) to contiguous float64."""
    a = np.ascontiguousarray(s, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(-1, 1) if ndim in (None, 1) else a.reshape(-1, ndim)
    if a.ndim != 2:
        raise ValueError(f"expected a 2-D series (length, ndim), got shape {a.shape}")
    if ndim is not None and a.shape[1] != ndim:
        raise ValueError(f"expected {ndim} dimensions, got {a.shape[1]}")
    return a


def _opt_int(name, v):
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (numbers.Integral, float, np.floating)):
        raise TypeError(f"{name} must be an integer or None, got {v!r}")
    if int(v) != v or v < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {v!r}")
    return int(v)


def _opt_float(v):
    return None if v is None else float(v)


def split_psi(psi):
    """Same rules as ``DTWSettings.split_psi``: int -> all four, 1-tuple, or 4-tuple."""
    if psi is None:
        return None
    if isinstance(psi, (numbers.Integral, np.integer)):
        p = _opt_int("psi", psi)
        return None if p == 0 else (p, p, p, p)
    psi = tuple(psi)
    if len(psi) == 1:
        return split_psi(psi[0])
    if len(psi) != 4:
        raise ValueError(f"psi must be an int or a tuple of 1 or 4 ints, got {psi!r}")
    out = tuple(_opt_int("psi", p) for p in psi)
    return None if out == (0, 0, 0, 0) else out


def settings_kwargs(window, max_dist, use_pruning, max_step, max_length_diff, penalty, psi):
    return dict(
        window=_opt_int("window", window),
        max_dist=_opt_float(max_dist),
        use_pruning=bool(use_pruning),
        max_step=_opt_float(max_step),
        max_length_diff=_opt_int("max_length_diff", max_length_diff),
        penalty=_opt_float(penalty),
        psi=split_psi(psi),
    )
