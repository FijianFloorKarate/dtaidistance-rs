# Copyright 2016-2018 KU Leuven, DTAI Research Group (Wannes Meert et al.)
# Copyright (c) 2026 Preston Cook (Rust port)
# Licensed under the Apache License, Version 2.0.
"""dtaidistance_rs: Rust port of the dtaidistance DTW algorithms.

Drop-in mirror of ``from dtaidistance import dtw, dtw_ndim``::

    from dtaidistance_rs import dtw, dtw_ndim

    d = dtw.distance(s1, s2, window=10, psi=2)
    d, paths = dtw.warping_paths(s1, s2)
    path = dtw.best_path(paths)
"""
from ._dtaidistance_rs import __version__, PARALLEL
from . import dtw, dtw_ndim

__all__ = ["dtw", "dtw_ndim", "__version__", "PARALLEL"]
