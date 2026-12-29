"""
Viscoelastic bar model calibration, ported from calib_visco_model.py and
later generalized from a single hard-coded Standard-Linear-Solid modulus to
any model in core/rheology_models.py.

Given a candidate rheological model and parameter set, `predict_pulse`
predicts what a second free-decay pulse (recorded further along the bar)
should look like given the first one (using the same Pochhammer-Chree
dispersion physics as core/dispersion.py's `viscoelastic_correction`), and
`pulse_correlation` scores that prediction against the actually-measured
second pulse using whichever goodness-of-fit metric is selected (see
SCORE_FUNCS below -- Pearson correlation is the metric the function is
named after, but not the only one it can compute). `test_parameters` runs
both for one fixed parameter set, for verifying a candidate (e.g. one
already found, or from another source). The Bayesian search over
parameters (core/bayes_visco_calibration.py) and the page's "Test
parameters" mode are both built on exactly these two functions.

Two scoring metrics are offered (SCORE_FUNCS/SCORE_LABELS):

- "correlation" (Pearson r, the original and only metric before this):
  measures whether the predicted pulse's *shape* tracks the measured one.
  It is invariant to an affine transform of either signal, which is
  exactly its blind spot for this use -- a candidate whose predicted
  dispersion/attenuation is shaped right but whose absolute amplitude is
  wrong (e.g. the wrong damping level, or a modulus off by a roughly
  constant factor across the band) can still score close to 1, because
  Pearson r never actually compares the two pulses' amplitudes.
- "r2" (coefficient of determination, R² = 1 - SS_res/SS_tot, equivalently
  related to the normalized RMSE): DOES penalize an amplitude or offset
  mismatch, since it compares actual values, not just their covariance
  structure. This is the more physically meaningful criterion for
  calibrating parameters that directly set the pulse's absolute amplitude
  and attenuation (the moduli, viscosities, and damping factor) rather
  than just its shape, so it is the default.

Only the model's complex modulus E*(f) (`model.complex_modulus`, see
core/rheology_models.py) varies between rheological models -- the Lame-like
mu/lambda, the per-frequency Pochhammer-Chree root search and the
FFT-domain pulse propagation below are generic in E*(f) and unchanged by
which model produced it.

NOT YET independently re-validated against real experimental data or the
original GUI's output -- ported as literally as possible from the
original for traceability; cross-check results against the original
application before relying on this for a real calibration.

The per-frequency-bin root search itself (`_predict_pulse`'s two
dispersion equations) no longer uses sympy's `nsolve` -- see
core/pochhammer_solver.py's module docstring for why that was the
dominant cost of every forward-model evaluation (and therefore of the
whole Bayesian search in core/bayes_visco_calibration.py) and why
replacing it with a plain complex secant iteration over
`scipy.special.jv` is a faithful speed-up, not a different algorithm.
This also means `_predict_pulse` finally has no un-installable-in-this-
sandbox dependency left at all, so (unlike before) it IS now real-
testable here -- see test_visco_calibration.py.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import scipy.stats

from core.pochhammer_solver import (
    RootNotFoundError, complex_secant_solve, pochhammer_chree_fallback_residual, pochhammer_chree_residual,
)
from core.rheology_models import RheologyModel

ProgressCB = Optional[Callable[[int, int], None]]


@dataclass
class ViscoTestResult:
    score: float
    metric: str  # which entry of SCORE_FUNCS produced `score`
    time1: np.ndarray
    pulse1: np.ndarray
    time2: np.ndarray
    pulse2: np.ndarray
    predicted_pulse: np.ndarray                # on time2, at the real time
    time_shift_s: float = 0.0                  # measured pulse 2 later than predicted by this (s)
    strict_score: float | None = None          # score at the real time, without the shift


def _complex_modulus_and_speed(freq, nu, model: RheologyModel, params: dict, density):
    """The model's complex modulus E(f) and the resulting elastic-
    equivalent wave speed C(f), plus the Lame-like mu/lambda used by the
    Pochhammer-Chree root search below -- generic in which rheological
    model produced E(f)."""
    e_complex = model.complex_modulus(freq, params)
    mu = [e / (2 * (1 + nu)) for e in e_complex]
    ram = [nu * e / ((1 + nu) * (1 - 2 * nu)) for e in e_complex]
    c = [cmath.sqrt(e / density) for e in e_complex]
    return mu, ram, c


def _dispersion_solution(freq, nu, model: RheologyModel, params: dict, density, radius, progress_cb: ProgressCB = None):
    """Per-frequency wavenumber k(f) (rad/m, real part), attenuation a(f)
    (1/m) and the static speed c0 of the viscoelastic bar: the
    Pochhammer-Chree root of every bin, each one started from the previous
    bin's root (fallback: the approximate extensional-wave equation)."""
    mu, ram, c = _complex_modulus_and_speed(freq, nu, model, params, density)
    beta = (1 - 2 * nu) / (1 - nu)
    cp_sol = [c[0]]
    k_sol = [0.0, (2 * cmath.pi * freq[1]) / c[1]]
    k_out = [0.0]
    atn = [0.0]
    total = len(freq) - 1
    for v in range(total):
        omega = 2 * cmath.pi * freq[v + 1]
        try:
            dsol = complex_secant_solve(
                lambda b: pochhammer_chree_residual(b, omega, density, ram[v + 1], mu[v + 1], radius),
                k_sol[-1],
            )
            k_sol.append(float(dsol.real))
            cp_sol.append(2 * math.pi * freq[v + 1] / k_sol[-1])
            atn.append(float(abs(dsol.imag)))
        except RootNotFoundError:
            dsol = complex_secant_solve(
                lambda cp: pochhammer_chree_fallback_residual(cp, omega, c[v + 1], nu, beta, radius),
                cp_sol[-1],
            )
            cp_sol.append(float(dsol.real))
            k_sol.append(2 * math.pi * freq[v + 1] / cp_sol[-1])
            atn.append(atn[-1])
        k_out.append(k_sol[-1])
        if progress_cb:
            progress_cb(v + 1, total)
    return np.asarray(k_out, dtype=float), np.asarray(atn, dtype=float), float(c[0].real)


def _predict_pulse(pulse1, time1, nu, model: RheologyModel, params: dict, density, radius, z1, damp,
                    progress_cb: ProgressCB = None, time2=None):
    """Predicted second pulse, recorded a distance `z1` further along the
    bar, from `pulse1` (signed strain) for one candidate rheological model
    and parameter set, ON THE TIMES `time2` (same clock and same origin as
    `time1`; `time1` itself when not given).

    The full propagation is applied to the spectrum: exp(-i k(f) z1)
    exp(-a(f) z1) exp(-damp z1 / c0), on a zero-padded FFT long enough to
    hold the delayed pulse without wrap-around. The previous version took
    off the delay z1/c0 of the candidate's own static speed and compared
    the result with a pulse-2 window re-aligned on pulse 1 by shape: the
    absolute time of flight, which carries the bar's modulus, was lost on
    both sides, and the pulses were rectified (np.abs) before a linear
    propagation, which distorts any part that crosses zero."""
    time2 = np.asarray(time1 if time2 is None else time2, dtype=float)
    grid, full = predict_pulse_full(pulse1, time1, nu, model, params, density, radius, z1, damp,
                                    float(np.max(time2)), progress_cb)
    return np.interp(time2, grid, full)


def predict_pulse_full(pulse1, time1, nu, model: RheologyModel, params: dict, density, radius, z1, damp,
                       t_end: float, progress_cb: ProgressCB = None):
    """(times, predicted pulse 2) on the whole zero-padded FFT grid, which
    starts at time1[0] and covers at least up to `t_end` (see _predict_pulse)."""
    time1 = np.asarray(time1, dtype=float)
    pulse1 = np.asarray(pulse1, dtype=float)
    dt = float(np.median(np.diff(time1)))
    n1 = len(pulse1)
    t0 = float(time1[0])
    n_cover = int(math.ceil((float(t_end) - t0) / dt)) + 2
    n_fft = 1 << int(math.ceil(math.log2(max(n_cover + n1, 2 * n1, 8))))
    spectrum = np.fft.rfft(pulse1, n=n_fft)
    freq = np.fft.rfftfreq(n_fft, d=dt)
    k, atn, c0 = _dispersion_solution(freq, nu, model, params, density, radius, progress_cb)
    propagated = spectrum * np.exp(-1j * k * z1) * np.exp(-atn * z1) * math.exp(-(damp / c0) * z1)
    full = np.fft.irfft(propagated, n=n_fft)
    grid = t0 + np.arange(n_fft) * dt
    return grid, full


def shift_scale(pulse1, time1) -> float:
    """A quarter of the period of pulse 1's dominant frequency (s): the
    scale of time shifts the calibration treats as 'small'."""
    p = np.asarray(pulse1, dtype=float)
    dt = float(np.median(np.diff(np.asarray(time1, dtype=float))))
    n = max(len(p), 8)
    spec = np.abs(np.fft.rfft(p - p.mean(), n=8 * n))
    f = np.fft.rfftfreq(8 * n, dt)
    k = int(np.argmax(spec[1:])) + 1
    return 0.25 / f[k] if f[k] > 0 else 10 * dt


def aligned_fit(grid, full, pulse2, time2, metric: str, max_shift: float):
    """Best time shift between a predicted pulse (on `grid`) and the
    measured pulse 2: returns (score after the shift, shift in s, score at
    the real time). shift > 0: the measured pulse arrives later than
    predicted. Searched over +/- `max_shift` (step dt/4, parabolic refinement).

    The calibration uses the shift as a measurement of its own (time of
    flight, with its uncertainty) next to the shape/amplitude score: that
    keeps the time of flight in the fit without the needle-shaped objective
    a strict comparison at the real time gives."""
    from scipy.interpolate import CubicSpline
    from scipy.optimize import minimize_scalar
    time2 = np.asarray(time2, dtype=float)
    meas = np.asarray(pulse2, dtype=float)
    dt = float(np.median(np.diff(time2)))
    spline = CubicSpline(grid, full)
    strict = SCORE_FUNCS[metric](spline(time2), meas)
    shifts = np.arange(-max_shift, max_shift + dt / 8, dt / 4)
    if len(shifts) < 3:
        return strict, 0.0, strict
    scores = np.array([SCORE_FUNCS[metric](spline(time2 - d), meas) for d in shifts])
    j = int(np.argmax(scores))
    lo, hi = shifts[max(j - 1, 0)], shifts[min(j + 1, len(shifts) - 1)]
    res = minimize_scalar(lambda d: -SCORE_FUNCS[metric](spline(time2 - d), meas), bounds=(lo, hi),
                          method="bounded", options={"xatol": 1e-6 * dt})
    if -res.fun >= scores[j]:
        return float(-res.fun), float(res.x), strict
    return float(scores[j]), float(shifts[j]), strict


def _pearson_score(pred: np.ndarray, meas: np.ndarray) -> float:
    """Pearson correlation coefficient -- see this module's docstring for
    why this is shape-only and blind to amplitude/offset errors."""
    return abs(scipy.stats.pearsonr(meas, pred)[0])


def _r2_score(pred: np.ndarray, meas: np.ndarray) -> float:
    """Coefficient of determination R² = 1 - SS_res/SS_tot against the
    measured pulse's own mean as baseline -- see this module's docstring.
    Clipped to [-1, 1]: unlike Pearson r, R² is unbounded below (a bad
    enough miss can score far less than -1), and an unbounded score would
    let one pathological candidate dominate the Gaussian Process
    surrogate's fitted length scale during Bayesian optimization; -1
    already means "twice as wrong as just predicting the mean", which is
    plenty bad for the optimizer to reject the region."""
    ss_res = float(np.sum((meas - pred) ** 2))
    ss_tot = float(np.sum((meas - np.mean(meas)) ** 2))
    if ss_tot <= 0:
        return 0.0
    return float(np.clip(1.0 - ss_res / ss_tot, -1.0, 1.0))


SCORE_FUNCS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "r2": _r2_score,
    "correlation": _pearson_score,
}
SCORE_LABELS: dict[str, str] = {
    "r2": "R² / NRMSE (shape AND amplitude match — recommended)",
    "correlation": "Pearson correlation (shape match only, ignores amplitude/offset errors)",
}
SCORE_SHORT_LABELS: dict[str, str] = {"r2": "R²", "correlation": "Correlation"}
SCORE_ORDER = ("r2", "correlation")
DEFAULT_METRIC = "r2"


def _score(new_pulse: np.ndarray, pulse2: np.ndarray, time1: np.ndarray, time2: np.ndarray,
           metric: str = DEFAULT_METRIC) -> float:
    """`new_pulse` is the prediction ON `time2` (see _predict_pulse): it is
    compared sample by sample with the measured `pulse2`."""
    n = min(len(new_pulse), len(pulse2))
    return SCORE_FUNCS[metric](np.asarray(new_pulse[:n], dtype=float), np.asarray(pulse2[:n], dtype=float))


def residual_fraction(score: float, metric: str) -> float:
    """SS_res / SS_tot of the prediction implied by a score: 1 - R² for
    "r2", 1 - r² (least-squares residual after the best affine scaling, the
    only thing Pearson r measures) for "correlation"."""
    return 1.0 - score if metric == "r2" else 1.0 - score ** 2


def effective_sample_count(residual: np.ndarray) -> float:
    """Number of independent residuals: n / (1 + 2 sum rho_k), rho_k the
    residual autocorrelation, summed over lags while it stays positive
    (the samples of a band-limited pulse are strongly correlated)."""
    r = np.asarray(residual, dtype=float)
    r = r - r.mean()
    n = len(r)
    if n < 4 or not np.any(r):
        return float(max(n, 2))
    acf = np.correlate(r, r, mode="full")[n - 1:] / np.dot(r, r)
    tau = 1.0
    for rho in acf[1:]:
        if rho <= 0:
            break
        tau += 2 * rho
    return float(min(max(n / tau, 2.0), n))


def predict_pulse(pulse1, time1, nu, model: RheologyModel, params: dict, density, radius, z1, damp,
                   progress_cb: ProgressCB = None, time2=None):
    """Public wrapper around `_predict_pulse`, so other calibration
    strategies (e.g. core/bayes_visco_calibration.py) reuse the exact same
    Pochhammer-Chree forward model instead of re-implementing or importing
    a private name."""
    return _predict_pulse(pulse1, time1, nu, model, params, density, radius, z1, damp, progress_cb, time2)


def pulse_correlation(new_pulse: np.ndarray, pulse2: np.ndarray, time1: np.ndarray, time2: np.ndarray,
                       metric: str = DEFAULT_METRIC) -> float:
    """Public wrapper around `_score` (see `predict_pulse`) -- kept under
    its original name for existing callers; `metric` selects which of
    SCORE_FUNCS actually scores the comparison (default: R²)."""
    return _score(new_pulse, pulse2, time1, time2, metric)


def test_parameters(
    pulse1: np.ndarray, time1: np.ndarray, pulse2: np.ndarray, time2: np.ndarray,
    radius: float, density: float, z1: float, damp: float,
    nu: float, model: RheologyModel, params: dict,
    metric: str = DEFAULT_METRIC,
    progress_cb: ProgressCB = None,
) -> ViscoTestResult:
    """Evaluate one fixed (nu, model, params) directly."""
    t2 = np.asarray(time2, dtype=float)
    max_shift = max(4.0 * shift_scale(pulse1, time1), 0.5 * float(t2[-1] - t2[0]))
    grid, full = predict_pulse_full(pulse1, time1, nu, model, params, density, radius, z1, damp,
                                    float(np.max(t2)) + max_shift, progress_cb)
    score, shift, strict = aligned_fit(grid, full, pulse2, t2, metric, max_shift)
    return ViscoTestResult(
        score=score, metric=metric,
        time1=time1, pulse1=pulse1, time2=time2, pulse2=pulse2, predicted_pulse=np.interp(t2, grid, full),
        time_shift_s=shift, strict_score=strict,
    )
