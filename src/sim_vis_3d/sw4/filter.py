"""SW4's source prefilter (``Filter.C``), replicated.

A Butterworth cascade (``computeSOS``): one first-order section for an odd
order's real pole plus one second-order section per conjugate pair (two for a
bandpass), bilinear-transformed with pre-warped corners tan(pi fc dt). Each
section runs in direct form I with its state started as if the series had
always held its first value (``evaluate``); ``passes=2`` adds a backward pass.

For a discrete time function such as a rupture subfault
(``Source::prepareTimeFunc``), SW4 designs the filter at the series' own
sample interval (the rupture file's ``DT``, not the solver step), pads
``ceil(precursor / dt)`` zeros on both sides (precursor = 12 / slowest pole
decay rate, 0 for one pass) and tapers a two-pass bandpass's first 23 samples.
The filter is linear and the same for every subfault, so filtering the binned
moment rate equals summing the filtered subfault moment rates.
"""

import cmath
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal as sps

from sim_vis_3d.sw4.case import PrefilterSpec

PRECURSOR_DECAYS = 12.0
"""Decay times of the slowest pole in a two-pass precursor (``estimatePrecursor``)."""

RAMP_START = 3
"""First non-zero sample (1-based, as in SW4) of the two-pass bandpass taper."""

RAMP_LENGTH = 20
"""Samples over which that taper rises from 0 to 1."""


def _a2d(
    n: tuple[float, float, float], d: tuple[float, float, float]
) -> NDArray[np.float64]:
    """Bilinear transform of N(s)/D(s) as one SOS row (b0, b1, b2, 1, a1, a2)."""
    c = d[0] + d[1] + d[2]
    return np.array(
        [
            (n[0] + n[1] + n[2]) / c,
            2 * (n[0] - n[2]) / c,
            (n[0] - n[1] + n[2]) / c,
            1.0,
            2 * (d[0] - d[2]) / c,
            (d[0] - d[1] + d[2]) / c,
        ]
    )


def _design(spec: PrefilterSpec, dt_s: float) -> tuple[NDArray[np.float64], float]:
    """Return SW4's sections and slowest pole decay rate (``computeSOS``)."""
    if spec.kind not in ("lowpass", "bandpass"):
        raise ValueError(
            f"SW4 prefilter kind must be lowpass or bandpass, not {spec.kind}."
        )
    if spec.order < 1:
        raise ValueError(f"A prefilter needs at least one pole, not {spec.order}.")
    if spec.passes not in (1, 2):
        raise ValueError(f"SW4 prefilter passes must be 1 or 2, not {spec.passes}.")
    corners = [spec.fc2_hz] if spec.kind == "lowpass" else [spec.fc1_hz, spec.fc2_hz]
    for fc in corners:
        if fc is None or not 0 < fc < 0.5 / dt_s:
            raise ValueError(
                f"Prefilter corner {fc} Hz must lie in (0, {0.5 / dt_s:g}) Hz, the"
                f" Nyquist frequency of a {dt_s:g} s series."
            )
    lowpass = spec.kind == "lowpass"
    omc = math.tan(math.pi * dt_s * spec.fc2_hz)
    om1 = 0.0 if lowpass else math.tan(math.pi * dt_s * float(spec.fc1_hz or 0.0))
    bandwidth = omc - om1
    product = om1 * omc
    sections = []
    slowest = 1e10
    d_alpha = math.pi / spec.order
    alpha = math.pi - 0.5 * d_alpha
    if spec.order % 2:
        alpha = math.pi - d_alpha
        if lowpass:
            sections.append(_a2d((omc, 0.0, 0.0), (omc, 1.0, 0.0)))
            slowest = abs(omc) * 2 / dt_s
        else:
            sections.append(_a2d((0.0, bandwidth, 0.0), (product, bandwidth, 1.0)))
            discriminant = bandwidth**2 - 4 * product
            if discriminant <= 0:
                slowest = abs(0.5 * bandwidth) * 2 / dt_s
            else:
                slowest = abs(0.5 * (-bandwidth + math.sqrt(discriminant))) * 2 / dt_s
    for _ in range(spec.order // 2):
        q = cmath.exp(1j * alpha)
        if lowpass:
            sections.append(
                _a2d((omc * omc, 0.0, 0.0), (omc * omc, -2 * omc * q.real, 1.0))
            )
            rate = abs(omc * q.real * 2 / dt_s)
        else:
            root = cmath.sqrt(q * q * bandwidth**2 - 4 * product)
            rate = math.inf
            for s in (0.5 * (q * bandwidth + root), 0.5 * (q * bandwidth - root)):
                sections.append(
                    _a2d((0.0, bandwidth, 0.0), (abs(s) ** 2, -2 * s.real, 1.0))
                )
                rate = min(rate, abs(s.real * 2 / dt_s))
        slowest = min(slowest, rate)
        alpha -= d_alpha
    return np.vstack(sections), slowest


def sos_sections(spec: PrefilterSpec, dt_s: float) -> NDArray[np.float64]:
    """Return SW4's second-order sections for a prefilter at a sample interval.

    Returns
    -------
    NDArray[np.float64]
        ``(nsections, 6)`` rows (b0, b1, b2, 1, a1, a2) in SW4's order and
        per-section gains; scipy's ``sos`` layout.

    Raises
    ------
    ValueError
        If the kind is unknown, the order is below 1, the passes are not 1
        or 2, or a corner is not below the Nyquist frequency.
    """
    return _design(spec, dt_s)[0]


def precursor_s(spec: PrefilterSpec, dt_s: float) -> float:
    """Return the acausal precursor SW4 allows for (s); 0 for one pass."""
    slowest = _design(spec, dt_s)[1]
    if spec.passes == 2 and slowest > 0:
        return PRECURSOR_DECAYS / slowest
    return 0.0


def _section(
    row: NDArray[np.float64], values: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Run one direct-form-I section whose state starts at the series' first value."""
    b, a = row[:3], row[3:]
    if values.size == 0:
        return values
    first = values[0]
    initial = sps.lfiltic(b, a, y=[first, first], x=[first, first])
    return sps.lfilter(b, a, values, zi=initial)[0]


def sw4_filter(
    signal: ArrayLike, dt_s: float, spec: PrefilterSpec
) -> NDArray[np.float64]:
    """Filter ``(n,)`` samples as SW4's ``Filter::evaluate`` does (unpadded)."""
    values = np.asarray(signal, dtype=np.float64).copy()
    sections = sos_sections(spec, dt_s)
    for row in sections:
        values = _section(row, values)
    if spec.passes == 2:
        values = values[::-1]
        for row in sections:
            values = _section(row, values)
        values = values[::-1].copy()
    return values


def sw4_prefilter(
    signal: ArrayLike, dt_s: float, spec: PrefilterSpec
) -> tuple[NDArray[np.float64], int]:
    """Prefilter a discrete time function as SW4 does (``prepareTimeFunc``).

    Parameters
    ----------
    signal : ArrayLike
        ``(n,)`` samples at interval `dt_s`, the first at some start time t0.

    Returns
    -------
    filtered : NDArray[np.float64]
        ``(n + 2 pad,)`` filtered samples, the first at t0 - pad dt.
    pad : int
        Zeros SW4 added on each side: ceil(precursor / dt).
    """
    values = np.asarray(signal, dtype=np.float64)
    pad = math.ceil(precursor_s(spec, dt_s) / dt_s)
    extended = np.concatenate([np.zeros(pad), values, np.zeros(pad)])
    filtered = sw4_filter(extended, dt_s, spec)
    if (
        spec.passes == 2
        and spec.kind == "bandpass"
        and RAMP_START + RAMP_LENGTH <= filtered.size
    ):
        # 1-based samples RAMP_START .. RAMP_START + RAMP_LENGTH get a C3 ramp.
        filtered[: RAMP_START - 1] = 0.0
        xi = np.arange(RAMP_LENGTH + 1) / RAMP_LENGTH
        weight = xi**4 * (35 - 84 * xi + 70 * xi**2 - 20 * xi**3)
        filtered[RAMP_START - 1 : RAMP_START + RAMP_LENGTH] *= weight
    return filtered, pad


def prefilter_moment_rate(
    time_s: ArrayLike, rate: ArrayLike, spec: PrefilterSpec
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Prefilter a moment-rate curve as SW4 prefilters each subfault.

    Parameters
    ----------
    time_s : ArrayLike
        ``(n,)`` uniformly spaced sample times (s): the subfaults' common
        slip-rate sample grid (the rupture file's ``DT``).
    rate : ArrayLike
        ``(n,)`` moment rate (N m/s).

    Returns
    -------
    time : NDArray[np.float64]
        ``(n + 2 pad,)`` sample times (s), extended by SW4's padding on both
        sides.
    filtered : NDArray[np.float64]
        ``(n + 2 pad,)`` prefiltered moment rate (N m/s).

    Raises
    ------
    ValueError
        If the times are fewer than two or not uniformly spaced.
    """
    times = np.asarray(time_s, dtype=np.float64)
    if times.size < 2:
        raise ValueError("A moment-rate curve needs at least two samples.")
    steps = np.diff(times)
    dt = float(steps[0])
    if not np.allclose(steps, dt, rtol=1e-6, atol=0.0):
        raise ValueError("Moment-rate samples must be uniformly spaced.")
    filtered, pad = sw4_prefilter(rate, dt, spec)
    extended = times[0] + (np.arange(filtered.size) - pad) * dt
    return extended, filtered
