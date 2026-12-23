//! DTW settings, mirroring `dtaidistance.dtw.DTWSettings`.

/// Psi-relaxation specification (ignore the begin and/or end of series).
///
/// * [`Psi::Single`] uses the same relaxation for begin and end of both series
///   (Python: `psi=3`).
/// * [`Psi::Four`] is `(begin series 1, end series 1, begin series 2, end series 2)`
///   (Python: `psi=(2, 3, 1, 4)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Psi {
    /// Same relaxation everywhere.
    Single(usize),
    /// `(psi_1b, psi_1e, psi_2b, psi_2e)`.
    Four(usize, usize, usize, usize),
}

impl Psi {
    /// Expand to `(psi_1b, psi_1e, psi_2b, psi_2e)`.
    pub fn split(self) -> (usize, usize, usize, usize) {
        match self {
            Psi::Single(p) => (p, p, p, p),
            Psi::Four(a, b, c, d) => (a, b, c, d),
        }
    }
}

impl From<usize> for Psi {
    fn from(p: usize) -> Self {
        Psi::Single(p)
    }
}

impl From<(usize, usize, usize, usize)> for Psi {
    fn from(p: (usize, usize, usize, usize)) -> Self {
        Psi::Four(p.0, p.1, p.2, p.3)
    }
}

/// Settings for the Dynamic Time Warping functions.
///
/// All values follow the semantics of `dtaidistance.dtw.DTWSettings`:
///
/// * `window`: only allow shifts with `|i - j| < window + |len(s1) - len(s2)|`.
///   `None` or `Some(0)` means no window (see the crate-level docs for the note on `0`).
/// * `max_dist`: stop (and return `inf`) if the distance would exceed this value.
///   `Some(0.0)` is treated as "not set", like Python's `if not max_dist`.
/// * `max_step`: cells with `|s1[i] - s2[j]| > max_step` are excluded (infinity).
///   `Some(0.0)` is treated as "not set".
/// * `max_length_diff`: return `inf` if the lengths differ by more than this.
/// * `penalty`: penalty for compression/expansion. Like dtaidistance, the penalty is
///   *squared* before it is added to the (squared) cumulative cost.
/// * `psi`: psi-relaxation `(psi_1b, psi_1e, psi_2b, psi_2e)`.
/// * `use_pruning`: if no `max_dist` is set, use the Euclidean upper bound
///   (`ub_euclidean`) as `max_dist`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Settings {
    /// Warping window (`None`/`Some(0)`: unconstrained).
    pub window: Option<usize>,
    /// Early-abandoning maximal distance.
    pub max_dist: Option<f64>,
    /// Maximal allowed `|s1[i] - s2[j]|`.
    pub max_step: Option<f64>,
    /// Maximal allowed length difference.
    pub max_length_diff: Option<usize>,
    /// Compression/expansion penalty (squared internally).
    pub penalty: Option<f64>,
    /// Psi-relaxation `(psi_1b, psi_1e, psi_2b, psi_2e)`.
    pub psi: Option<(usize, usize, usize, usize)>,
    /// Use the Euclidean upper bound as `max_dist` if none is given.
    pub use_pruning: bool,
}

impl Settings {
    /// Default settings (plain, unconstrained DTW).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the Sakoe-Chiba style window.
    pub fn with_window(mut self, window: usize) -> Self {
        self.window = Some(window);
        self
    }

    /// Set the early-abandoning maximal distance.
    pub fn with_max_dist(mut self, max_dist: f64) -> Self {
        self.max_dist = Some(max_dist);
        self
    }

    /// Set the maximal allowed step `|s1[i] - s2[j]|`.
    pub fn with_max_step(mut self, max_step: f64) -> Self {
        self.max_step = Some(max_step);
        self
    }

    /// Set the maximal length difference.
    pub fn with_max_length_diff(mut self, max_length_diff: usize) -> Self {
        self.max_length_diff = Some(max_length_diff);
        self
    }

    /// Set the compression/expansion penalty.
    pub fn with_penalty(mut self, penalty: f64) -> Self {
        self.penalty = Some(penalty);
        self
    }

    /// Psi-relaxation with the same value for begin/end of both series.
    pub fn with_psi(self, psi: usize) -> Self {
        self.with_psi_relaxation(Psi::Single(psi))
    }

    /// Psi-relaxation `(begin s1, end s1, begin s2, end s2)`.
    pub fn with_psi_4(self, psi_1b: usize, psi_1e: usize, psi_2b: usize, psi_2e: usize) -> Self {
        self.with_psi_relaxation(Psi::Four(psi_1b, psi_1e, psi_2b, psi_2e))
    }

    /// Psi-relaxation from a [`Psi`] value (or anything convertible into it).
    pub fn with_psi_relaxation(mut self, psi: impl Into<Psi>) -> Self {
        self.psi = Some(psi.into().split());
        self
    }

    /// Enable or disable pruning with the Euclidean upper bound.
    pub fn with_pruning(mut self, use_pruning: bool) -> Self {
        self.use_pruning = use_pruning;
        self
    }

    /// `(psi_1b, psi_1e, psi_2b, psi_2e)`, all zero if psi is not set.
    pub fn split_psi(&self) -> (usize, usize, usize, usize) {
        self.psi.unwrap_or((0, 0, 0, 0))
    }

    /// Whether any psi-relaxation is active.
    pub fn use_psi(&self) -> bool {
        self.split_psi() != (0, 0, 0, 0)
    }
}

/// Settings resolved for one specific pair of series (Python: `DTWSettings.for_dtw`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Resolved {
    pub window: usize,
    /// `max_dist` in distance space; `0.0` means "not set" (falsy in Python).
    pub max_dist: f64,
    /// `max_dist` in cost space (squared); `inf` if not set.
    pub adj_max_dist: f64,
    pub adj_max_step: f64,
    pub adj_penalty: f64,
    pub max_length_diff: Option<usize>,
    pub psi: (usize, usize, usize, usize),
}

impl Resolved {
    /// Resolve settings for series of length `r` and `c`. `ub` computes the
    /// Euclidean upper bound (in distance space) and is only called when pruning.
    pub fn new(settings: &Settings, r: usize, c: usize, ub: impl FnOnce() -> f64) -> Self {
        let window = match settings.window {
            None | Some(0) => r.max(c),
            Some(w) => w,
        };
        let truthy = |v: Option<f64>| v.filter(|x| *x != 0.0);
        let mut max_dist = truthy(settings.max_dist).unwrap_or(0.0);
        let mut adj_max_dist = truthy(settings.max_dist).map_or(f64::INFINITY, |x| x * x);
        if settings.use_pruning && max_dist == 0.0 {
            max_dist = ub();
            adj_max_dist = max_dist * max_dist;
        }
        Resolved {
            window,
            max_dist,
            adj_max_dist,
            adj_max_step: truthy(settings.max_step).map_or(f64::INFINITY, |x| x * x),
            adj_penalty: truthy(settings.penalty).map_or(0.0, |x| x * x),
            max_length_diff: settings.max_length_diff,
            psi: settings.split_psi(),
        }
    }

    pub fn length_diff_exceeded(&self, r: usize, c: usize) -> bool {
        matches!(self.max_length_diff, Some(m) if r.abs_diff(c) > m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_and_psi() {
        let s = Settings::new()
            .with_window(3)
            .with_penalty(0.5)
            .with_psi(2)
            .with_pruning(true);
        assert_eq!(s.window, Some(3));
        assert_eq!(s.split_psi(), (2, 2, 2, 2));
        assert!(s.use_psi());
        let s = Settings::new().with_psi_4(1, 2, 3, 4);
        assert_eq!(s.psi, Some((1, 2, 3, 4)));
        let s = Settings::new().with_psi_relaxation((1, 0, 0, 0));
        assert_eq!(s.split_psi(), (1, 0, 0, 0));
        assert!(!Settings::default().use_psi());
    }

    #[test]
    fn resolve_squares_values() {
        let s = Settings::new()
            .with_penalty(0.5)
            .with_max_step(2.0)
            .with_max_dist(3.0);
        let r = Resolved::new(&s, 10, 12, || unreachable!());
        assert_eq!(r.window, 12);
        assert_eq!(r.adj_penalty, 0.25);
        assert_eq!(r.adj_max_step, 4.0);
        assert_eq!(r.adj_max_dist, 9.0);
        assert_eq!(r.max_dist, 3.0);
    }

    #[test]
    fn zero_means_unset() {
        let s = Settings::new()
            .with_window(0)
            .with_max_dist(0.0)
            .with_max_step(0.0)
            .with_penalty(0.0);
        let r = Resolved::new(&s, 5, 7, || unreachable!());
        assert_eq!(r.window, 7);
        assert!(r.adj_max_dist.is_infinite());
        assert!(r.adj_max_step.is_infinite());
        assert_eq!(r.adj_penalty, 0.0);
    }

    #[test]
    fn pruning_uses_upper_bound() {
        let s = Settings::new().with_pruning(true);
        let r = Resolved::new(&s, 5, 5, || 2.0);
        assert_eq!(r.max_dist, 2.0);
        assert_eq!(r.adj_max_dist, 4.0);
        assert!(!r.length_diff_exceeded(5, 5));
        let s = Settings::new().with_max_length_diff(1);
        let r = Resolved::new(&s, 5, 7, || 0.0);
        assert!(r.length_diff_exceeded(5, 7));
        assert!(!r.length_diff_exceeded(6, 7));
    }
}
