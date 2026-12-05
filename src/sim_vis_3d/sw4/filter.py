"""SW4's source prefilter, replicated (DESIGN.md §5.3).

SW4's ``prefilter`` command filters every source time function with a
Butterworth filter (``Filter.C``):

- ``order`` is the number of poles of the analog prototype. Poles sit at
  angles pi - pi / (2 order), pi - 3 pi / (2 order), ... and are realised as
  one first-order section for the real pole of an odd order plus one
  second-order section per conjugate pair (two per pair for a bandpass)
  (``computeSOS``).
- The digital filter is the bilinear transform with pre-warped corners,
  omega_c = tan(pi fc dt) (``a2d``), where dt is the sample interval of the
  series being filtered.
- Each section is run in direct form I. Its state starts as if the series had
  always held its first value (``evaluate``), which for a series that starts
  at zero is the zero state.
- ``passes=2`` runs the cascade forwards, then backwards over the result: a
  zero-phase filter.

For a discrete time function, as every subfault of a rupture is
(``Source::prepareTimeFunc``), SW4 designs the filter at the series' **own**
sample interval (the rupture file's ``DT``, not the solver step), pads the
series with ``ceil(precursor / dt)`` zeros on both sides, where the precursor
is 12 over the slowest pole's decay rate (``estimatePrecursor``; 0 for one
pass), filters it, and for a two-pass bandpass tapers its first 23 samples.
The padded series starts that many samples earlier: this is the acausal
precursor SW4's pre-roll steps cover. Analytic time functions are instead
filtered at the solver step, without padding (not replicated here).

The filter is linear and the same for every subfault, so filtering a moment
rate binned on the subfaults' common sample grid equals summing the filtered
subfault moment rates, up to that binning (`prefilter_moment_rate`).
"""

import cmath
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal as sps

from sim_vis_3d.sw4.case import PrefilterSpec

PRECURSOR_DECAYS = 12.0
"""Decay times of the slowest pole SW4 allows for the acausal precursor of a
two-pass filter (``Filter::estimatePrecursor``)."""

RAMP_START = 3
"""First non-zero sample (1-based, as in SW4) of the taper SW4 applies to a
two-pass bandpass-filtered discrete time function."""

RAMP_LENGTH = 20
"""Number of samples over which that taper rises from 0 to 1."""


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
    """SW4's second-order sections and slowest pole decay rate (``computeSOS``)."""
    if spec.kind not in ("lowpass", "bandpass"):
        raise ValueError(
            f"SW4 prefilter kind must be lowpass or bandpass, not {spec.kind}."
        )
    if spec.order < 1:
        raise ValueError(f"A prefilter needs at least one pole, not {spec.order}.")
    if spec.passes not in (1, 2):
        # SW4's processPrefilter refuses these too.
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

    Parameters
    ----------
    spec : PrefilterSpec
        The prefilter.
    dt_s : float
        Sample interval of the series to filter (s).

    Returns
    -------
    NDArray[np.float64]
        ``(nsections, 6)`` rows (b0, b1, b2, 1, a1, a2), in SW4's order and with
        SW4's per-section gains; scipy's ``sos`` layout.

    Raises
    ------
    ValueError
        If the kind is unknown, the order is below 1, the passes are not 1
        or 2, or a corner is not below the Nyquist frequency.
    """
    return _design(spec, dt_s)[0]


def precursor_s(spec: PrefilterSpec, dt_s: float) -> float:
    """Return the length of the acausal precursor SW4 allows for (s).

    Parameters
    ----------
    spec : PrefilterSpec
        The prefilter.
    dt_s : float
        Sample interval of the series to filter (s).

    Returns
    -------
    float
        12 over the slowest pole's decay rate for two passes, else 0.
    """
    slowest = _design(spec, dt_s)[1]
    if spec.passes == 2 and slowest > 0:
        return PRECURSOR_DECAYS / slowest
    return 0.0


def _section(
    row: NDArray[np.float64], values: NDArray[np.float64]
) -> NDArray[np.float64]:
    """One direct-form-I section whose state starts at the series' first value."""
    b, a = row[:3], row[3:]
    if values.size == 0:
        return values
    first = values[0]
    initial = sps.lfiltic(b, a, y=[first, first], x=[first, first])
    return sps.lfilter(b, a, values, zi=initial)[0]


def sw4_filter(
    signal: ArrayLike, dt_s: float, spec: PrefilterSpec
) -> NDArray[np.float64]:
    """Filter a series exactly as SW4's ``Filter::evaluate`` does.

    Parameters
    ----------
    signal : ArrayLike
        ``(n,)`` samples at interval `dt_s`.
    dt_s : float
        Sample interval (s), at which the filter is designed.
    spec : PrefilterSpec
        The prefilter.

    Returns
    -------
    NDArray[np.float64]
        ``(n,)`` filtered samples, not padded.
    """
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
    dt_s : float
        Sample interval (s) of the series; SW4 designs the filter at it.
    spec : PrefilterSpec
        The prefilter.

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
        # SW4's 1-based samples 1 .. RAMP_START - 1 become 0, and samples
        # RAMP_START .. RAMP_START + RAMP_LENGTH are scaled by a C3 ramp.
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
    spec : PrefilterSpec
        The prefilter.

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
