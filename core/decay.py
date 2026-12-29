"""
Free-decay damping-coefficient analysis.

Ported from decay.py: half-power / -3dB bandwidth method on the FFT peak
(November 2026: mean removed, zero-padded FFT, half-power points searched
outward from the peak and interpolated); all Tkinter widgets, the Windows-only
GetSystemMetrics font sizing and the blocking matplotlib figure have been
removed. The function now returns plain data; the UI layer is responsible
for plotting it (see ui/pages/page_decay.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class DecayResult:
    damping_ratio: float          # df : dimensionless damping ratio (curve damping factor)
    natural_frequency_hz: float
    full_damping_factor: float    # df * 2*pi*fn  (rad/m, per original units convention)
    time: np.ndarray
    signal: np.ndarray
    exponential_envelope: np.ndarray
    freq: np.ndarray
    amplitude_spectrum: np.ndarray


def compute_decay(ftime: np.ndarray, fmeasure: np.ndarray) -> DecayResult:
    """Compute the damping ratio of a free-decay signal from its FFT peak.

    Parameters
    ----------
    ftime : time samples (s), uniformly spaced
    fmeasure : measured signal (e.g. strain-gage voltage) at those times
    """
    ftime = np.asarray(ftime, dtype=float)
    fmeasure = np.asarray(fmeasure, dtype=float)

    dt = ftime[1] - ftime[0]
    n = len(fmeasure)

    # The mean is removed first: an offset puts its energy at 0 Hz, where
    # the old search for the lower -3 dB point (scanning up from 0 Hz)
    # stopped at once -- NaN damping and a 0 Hz natural frequency with an
    # offset of 20 % of the amplitude.
    centred = fmeasure - float(np.mean(fmeasure))

    # Zero-padded FFT (16 x the record, power of 2): the peak and its
    # half-power points are read on a fine frequency grid instead of the
    # record's own 1/T resolution (which gave +25 % on the damping of a
    # clean signal), then located by linear interpolation of the crossings.
    n_fft = 1 << int(math.ceil(math.log2(16 * n)))
    amplitude_fine = np.abs(np.fft.rfft(centred, n=n_fft))
    freq_fine = np.fft.rfftfreq(n_fft, d=dt)
    yi = np.fft.rfft(fmeasure)
    freq = np.fft.rfftfreq(n, d=dt)
    amplitude = np.abs(yi)

    peak_idx = int(np.argmax(amplitude_fine[1:])) + 1
    max_amp = amplitude_fine[peak_idx]
    half_power = max_amp / math.sqrt(2)

    # half-power points: walk OUTWARD from the peak
    lo = peak_idx
    while lo > 0 and amplitude_fine[lo] >= half_power:
        lo -= 1
    hi = peak_idx
    while hi < len(amplitude_fine) - 1 and amplitude_fine[hi] >= half_power:
        hi += 1

    def _crossing(i_out, i_in):
        a_out, a_in = amplitude_fine[i_out], amplitude_fine[i_in]
        if a_in == a_out:
            return freq_fine[i_in]
        frac = (half_power - a_out) / (a_in - a_out)
        return freq_fine[i_out] + frac * (freq_fine[i_in] - freq_fine[i_out])

    freq_n = float(freq_fine[peak_idx])
    freq_l = float(_crossing(lo, lo + 1)) if amplitude_fine[lo] < half_power else float(freq_fine[lo])
    freq_u = float(_crossing(hi, hi - 1)) if amplitude_fine[hi] < half_power else float(freq_fine[hi])

    ratio = (freq_u - freq_l) / freq_n
    damping_ratio = math.sqrt(0.5 - math.sqrt(1.0 / (4 + 4 * ratio**2 - ratio**4)))

    max_v = centred.max()
    envelope = float(np.mean(fmeasure)) + max_v * np.exp(-damping_ratio * 2 * math.pi * freq_n * (ftime - ftime[0]))

    return DecayResult(
        damping_ratio=damping_ratio,
        natural_frequency_hz=freq_n,
        full_damping_factor=damping_ratio * 2 * math.pi * freq_n,
        time=ftime,
        signal=fmeasure,
        exponential_envelope=envelope,
        freq=freq,
        amplitude_spectrum=amplitude,
    )
