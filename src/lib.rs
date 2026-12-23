// Copyright 2016-2018 KU Leuven, DTAI Research Group (Wannes Meert et al.)
// Copyright (c) 2026 Preston Cook (Rust port)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! # dtaidistance-rs
//!
//! A Rust port of the generic Dynamic Time Warping (DTW) algorithms of
//! [dtaidistance](https://github.com/wannesm/dtaidistance) by Wannes Meert and
//! the KU Leuven DTAI Research Group.
//!
//! * [`dtw`]: 1-D series (`&[f64]`): [`dtw::distance`], [`dtw::warping_paths`],
//!   [`dtw::best_path`], [`dtw::warping_path`], [`dtw::distance_matrix`].
//! * [`dtw_ndim`]: dependent N-D DTW on flat row-major buffers.
//! * [`Settings`]: window, `max_dist`, `max_step`, `max_length_diff`,
//!   penalty, psi-relaxation and pruning — same semantics as
//!   `dtaidistance.dtw.DTWSettings`.
//!
//! The dynamic programs are line-by-line ports of the pure-Python reference
//! (`dtaidistance/dtw.py`), so distances, warping-path matrices and best paths
//! (including tie-breaking) are identical to dtaidistance.
//!
//! Differences on degenerate inputs (where dtaidistance raises or returns
//! nonsensical results): `window = 0` means "no window" (as documented
//! upstream and as in the C implementation), psi values larger than the
//! series are clamped instead of raising, empty series give `inf`, and
//! `warping_paths` supports `max_step` (the pure-Python version raises an
//! `AttributeError`; the C version is matched).
//!
//! ```
//! use dtaidistance_rs::{dtw, Settings};
//!
//! let s1 = [0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 0.0, 0.0];
//! let s2 = [0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
//! let settings = Settings::new().with_window(3).with_psi(1);
//! let d = dtw::distance(&s1, &s2, &settings);
//! let path = dtw::warping_path(&s1, &s2, &settings);
//! assert!(d.is_finite() && !path.is_empty());
//! ```
//!
//! ## Features
//!
//! * `parallel` (default): rayon-parallel distance matrices.
//! * `python`: PyO3/NumPy bindings (build with maturin, see the README).

#![deny(missing_docs)]

mod core;
pub mod dtw;
pub mod dtw_ndim;
pub mod matrix;
mod settings;

#[cfg(feature = "python")]
mod python;

pub use crate::core::WarpingPaths;
pub use crate::settings::{Psi, Settings};

/// Compile and run the Rust examples in the README as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
