"""`sim_vis_3d.sw4.filter` replicates SW4's source prefilter (``Filter.C``).

The oracles are independent of the module: scipy's Butterworth design for
the frequency response and the analog poles, a literal transcription of SW4's
direct-form-I loop (``Filter::evaluate``), SW4's lowpass section formulas
transcribed here, a second, self-contained transcription of the lowpass
(``computeSOS`` then ``evaluate``, `sw4_filter_reference`), and the real run's
log.
"""

import math
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import signal as sps

from sim_vis_3d import rupture as rp
from sim_vis_3d.sw4.case import PrefilterSpec, read_case
from sim_vis_3d.sw4.filter import (
    precursor_s,
    prefilter_moment_rate,
    sos_sections,
    sw4_filter,
    sw4_prefilter,
)

REPO = Path(__file__).resolve().parents[1]
REAL_FIELDS = REPO / "sw4_case" / "inputs" / "rupture" / "rupture.h5"
"""The real case's rupture_generator fields file."""

REAL = PrefilterSpec(fc1_hz=None, fc2_hz=0.558235, order=4, passes=2, kind="lowpass")
"""The real case's prefilter."""


def _lowpass(order: int, passes: int = 2, fc: float = 0.558235) -> PrefilterSpec:
    """A lowpass spec."""
    return PrefilterSpec(None, fc, order, passes, "lowpass")


def _bandpass(order: int, passes: int = 2) -> PrefilterSpec:
    """A bandpass spec."""
    return PrefilterSpec(0.1, 1.0, order, passes, "bandpass")


def _evaluate(sections: np.ndarray, u: np.ndarray, passes: int) -> np.ndarray:
    """SW4's ``Filter::evaluate``, transcribed loop for loop."""
    mf = np.array(u, dtype=np.float64)
    n = mf.size
    for b0, b1, b2, _, a1, a2 in sections:
        x1 = x2 = y1 = y2 = mf[0]
        for i in range(n):
            op = b0 * mf[i] + b1 * x1 + b2 * x2 - (a1 * y1 + a2 * y2)
            y2, y1, x2, x1 = y1, op, x1, mf[i]
            mf[i] = op
    if passes == 2:
        for b0, b1, b2, _, a1, a2 in sections:
            x1 = x2 = y1 = y2 = mf[n - 1]
            for i in range(n - 1, -1, -1):
                op = b0 * mf[i] + b1 * x1 + b2 * x2 - (a1 * y1 + a2 * y2)
                y2, y1, x2, x1 = y1, op, x1, mf[i]
                mf[i] = op
    return mf


def _sw4_lowpass_sections(order: int, fc: float, dt: float) -> np.ndarray:
    """SW4's lowpass sections (realPoleLP, complexConjugatedPolesLP, a2d)."""

    def a2d(n: list[float], d: list[float]) -> list[float]:
        c = d[0] + d[1] + d[2]
        return [
            (n[0] + n[1] + n[2]) / c,
            2 * (n[0] - n[2]) / c,
            (n[0] - n[1] + n[2]) / c,
            1.0,
            2 * (d[0] - d[2]) / c,
            (d[0] - d[1] + d[2]) / c,
        ]

    omc = math.tan(math.pi * dt * fc)
    d_alpha = math.pi / order
    rows = []
    if order % 2:
        rows.append(a2d([omc, 0, 0], [omc, 1, 0]))
        alpha = math.pi - d_alpha
    else:
        alpha = math.pi - 0.5 * d_alpha
    for _ in range(order // 2):
        rows.append(a2d([omc * omc, 0, 0], [omc * omc, -2 * omc * math.cos(alpha), 1]))
        alpha -= d_alpha
    return np.array(rows)


def sw4_filter_reference(
    signal: NDArray, fc_hz: float, order: int, dt_s: float, passes: int
) -> NDArray:
    """SW4's ``Filter.C`` lowpass, transcribed: ``computeSOS`` then ``evaluate``.

    Analog sections H(s) = omc^2 / (s^2 - 2 omc cos(alpha) s + omc^2) for the
    complex pairs (and omc / (s + omc) for a real pole), omc = tan(pi dt fc),
    mapped by ``a2d``; each pass runs section by section in direct form I,
    with every tap starting at the first sample.
    """
    omc = math.tan(math.pi * dt_s * fc_hz)
    step = math.pi / order
    sections = []
    if order % 2:
        sections.append(([omc, 0.0, 0.0], [omc, 1.0, 0.0]))
        alpha = math.pi - step
    else:
        alpha = math.pi - 0.5 * step
    for _ in range(order // 2):
        sections.append(
            ([omc * omc, 0.0, 0.0], [omc * omc, -2 * omc * math.cos(alpha), 1.0])
        )
        alpha -= step
    coefficients = []
    for n, d in sections:
        c = d[0] + d[1] + d[2]
        a = [1.0, 2 * (d[0] - d[2]) / c, (d[0] - d[1] + d[2]) / c]
        b = [(n[0] + n[1] + n[2]) / c, 2 * (n[0] - n[2]) / c, (n[0] - n[1] + n[2]) / c]
        coefficients.append((b, a))
    out = np.array(signal, dtype=np.float64)

    def run(values: NDArray) -> None:
        for b, a in coefficients:
            x1 = x2 = y1 = y2 = values[0]
            for i in range(values.size):
                op = b[0] * values[i] + b[1] * x1 + b[2] * x2 - (a[1] * y1 + a[2] * y2)
                y2, y1, x2, x1 = y1, op, x1, values[i]
                values[i] = op

    run(out)
    if passes == 2:
        backwards = out[::-1].copy()
        run(backwards)
        out = backwards[::-1]
    return out


def reference_padding(spec: PrefilterSpec, dt: float) -> int:
    """SW4's padding, ceil(precursor / dt), from the analog poles.

    ``estimatePrecursor`` gives 12 over the slowest pole's decay rate for two
    passes and nothing for one; each section's estimate (``realPoleLP``,
    ``realPoleBP``, ``complexConjugatedPoles*``) is |Re s| 2 / dt for the
    poles s of the pre-warped analog prototype, taken here from scipy.
    """
    if spec.passes == 1:
        return 0
    if spec.kind == "lowpass":
        corners: float | list[float] = math.tan(math.pi * dt * spec.fc2_hz)
    else:
        corners = [
            math.tan(math.pi * dt * float(fc or 0.0))
            for fc in (spec.fc1_hz, spec.fc2_hz)
        ]
    _, poles, _ = sps.butter(
        spec.order, corners, spec.kind.replace("pass", ""), analog=True, output="zpk"
    )
    precursor = 12.0 / (np.abs(poles.real).min() * 2 / dt)
    return math.ceil(precursor / dt)


@pytest.mark.parametrize(
    "spec",
    [_lowpass(n) for n in (1, 2, 3, 4, 5)] + [_bandpass(n) for n in (1, 2, 3, 4)],
)
@pytest.mark.parametrize("dt", [0.005, 0.025])
def test_response_is_scipy_butterworth(spec: PrefilterSpec, dt: float) -> None:
    """The cascade has scipy's pre-warped digital Butterworth response."""
    sections = sos_sections(spec, dt)
    if spec.kind == "lowpass":
        reference = sps.butter(spec.order, spec.fc2_hz, "low", fs=1 / dt, output="sos")
    else:
        corners = [spec.fc1_hz, spec.fc2_hz]
        reference = sps.butter(spec.order, corners, "bandpass", fs=1 / dt, output="sos")
    frequencies = np.geomspace(0.01, 0.45 / dt, 400)
    _, ours = sps.sosfreqz(sections, worN=frequencies, fs=1 / dt)
    _, theirs = sps.sosfreqz(reference, worN=frequencies, fs=1 / dt)
    np.testing.assert_allclose(np.abs(ours), np.abs(theirs), rtol=1e-6, atol=1e-12)
    expected_sections = (spec.order + 1) // 2 if spec.kind == "lowpass" else spec.order
    assert sections.shape == (expected_sections, 6)


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5])
def test_lowpass_sections_are_sw4s(order: int) -> None:
    """Section by section, the lowpass coefficients are SW4's."""
    np.testing.assert_allclose(
        sos_sections(_lowpass(order), 0.005),
        _sw4_lowpass_sections(order, 0.558235, 0.005),
    )


@pytest.mark.parametrize(
    "spec", [_lowpass(4), _lowpass(3, passes=1), _bandpass(2), _bandpass(3, passes=1)]
)
def test_filter_is_sw4_evaluate(spec: PrefilterSpec) -> None:
    """On a series that does not start or end at zero, including SW4's
    initial-state rule, the output equals the transcribed loop."""
    rng = np.random.default_rng(5)
    t = np.arange(800) * 0.01
    series = 1.0 + np.sin(2 * np.pi * 0.3 * t) + 0.1 * rng.standard_normal(t.size)
    expected = _evaluate(sos_sections(spec, 0.01), series, spec.passes)
    np.testing.assert_allclose(
        sw4_filter(series, 0.01, spec), expected, rtol=1e-10, atol=1e-12
    )


def test_zero_padded_equals_forward_backward_sosfilt() -> None:
    """On a zero-padded series, SW4's filter is scipy's sosfilt forwards and
    backwards with zero state (DESIGN.md §5.3), not sosfiltfilt's padding.

    Only nearly: SW4 starts the backward pass from the forward pass's last
    value, which after SW4's padding of 12 decay times is about e^-12 of the
    peak, and that value persists through the backward pass's tail.
    """
    dt = 0.005
    pad = math.ceil(precursor_s(REAL, dt) / dt)
    pulse = np.zeros(4000 + 2 * pad)
    pulse[pad + 1500 : pad + 1700] = np.hanning(200)
    reference = sps.butter(4, 0.558235, "low", fs=1 / dt, output="sos")
    expected = sps.sosfilt(reference, sps.sosfilt(reference, pulse)[::-1])[::-1]
    ours = sw4_filter(pulse, dt, REAL)
    np.testing.assert_allclose(
        ours, expected, atol=math.exp(-12) * np.abs(expected).max()
    )


def test_real_precursor(real_case: Path) -> None:
    """The precursor is the run log's, and the padding at the 5 ms slip-rate
    step reaches the log's -8.94 s for a subfault starting at t = 0."""
    log = real_case.parent / "logs" / "sw4_run.log"
    if not log.exists():
        pytest.skip("the real run's log is absent")
    text = log.read_text()
    assert "Filter precursor = 8.934418e+00" in text
    assert "start at t=-8.94 s" in text
    assert precursor_s(REAL, 0.025) == pytest.approx(8.934418, abs=1e-6)
    _, pad = sw4_prefilter(np.zeros(10), 0.005, REAL)
    assert f"{-pad * 0.005:.2f}" == "-8.94"


def test_prefilter_pads_and_keeps_area() -> None:
    """A lowpass keeps a pulse's area; the output starts pad samples early."""
    dt = 0.005
    pulse = np.hanning(400)
    filtered, pad = sw4_prefilter(pulse, dt, REAL)
    assert pad == math.ceil(precursor_s(REAL, dt) / dt)
    assert filtered.size == pulse.size + 2 * pad
    assert filtered.sum() == pytest.approx(pulse.sum(), rel=1e-5)
    # Two passes are acausal: energy appears before the pulse starts.
    assert np.abs(filtered[pad - 100 : pad]).max() > 1e-4 * filtered.max()


def test_one_pass_is_causal_and_unpadded() -> None:
    """One pass has no precursor, so SW4 adds no padding."""
    spec = _lowpass(4, passes=1)
    assert precursor_s(spec, 0.005) == 0.0
    series = np.concatenate([np.zeros(50), np.ones(50)])
    filtered, pad = sw4_prefilter(series, 0.005, spec)
    assert pad == 0
    np.testing.assert_array_equal(filtered[:50], 0.0)


def test_bandpass_start_is_tapered() -> None:
    """A two-pass bandpass zeroes SW4's first two samples and ramps the next 21."""
    spec = _bandpass(2)
    series = np.ones(100)
    filtered, pad = sw4_prefilter(series, 0.05, spec)
    untapered = sw4_filter(
        np.concatenate([np.zeros(pad), series, np.zeros(pad)]), 0.05, spec
    )
    np.testing.assert_array_equal(filtered[:2], 0.0)
    xi = np.arange(21) / 20
    weight = xi**4 * (35 - 84 * xi + 70 * xi**2 - 20 * xi**3)
    np.testing.assert_allclose(filtered[2:23], untapered[2:23] * weight)
    np.testing.assert_array_equal(filtered[23:], untapered[23:])


def test_moment_rate_times() -> None:
    """The prefiltered moment rate keeps its sample grid, extended both ways."""
    time = 1.0 + np.arange(500) * 0.005
    rate = np.hanning(500) * 1e17
    extended, filtered = prefilter_moment_rate(time, rate, REAL)
    pad = (extended.size - time.size) // 2
    np.testing.assert_allclose(extended[pad : pad + time.size], time)
    np.testing.assert_allclose(np.diff(extended), 0.005)
    assert filtered.sum() == pytest.approx(rate.sum(), rel=1e-5)


@pytest.mark.parametrize(
    ("time", "message"),
    [([0.0], "two samples"), ([0.0, 0.1, 0.3], "uniformly")],
)
def test_moment_rate_needs_a_uniform_grid(time: list[float], message: str) -> None:
    """Irregular or single-sample curves are refused."""
    with pytest.raises(ValueError, match=message):
        prefilter_moment_rate(time, np.ones(len(time)), REAL)


@pytest.mark.parametrize(
    "spec",
    [_lowpass(n) for n in (1, 2, 3, 4, 5)]
    + [_lowpass(4, passes=1)]
    + [_bandpass(n) for n in (1, 2, 3, 4)]
    # A narrow band: the real pole pair of an odd bandpass is complex.
    + [PrefilterSpec(0.5, 1.0, n, 2, "bandpass") for n in (1, 3)],
)
@pytest.mark.parametrize("dt", [0.005, 0.025])
def test_padding_is_the_slowest_analog_pole(spec: PrefilterSpec, dt: float) -> None:
    """The padding is 12 decay times of the slowest analog pole, two passes only."""
    _, pad = sw4_prefilter(np.zeros(4), dt, spec)
    assert pad == reference_padding(spec, dt)


@pytest.fixture
def smooth_rate() -> tuple[NDArray, NDArray]:
    """A moment-rate-like signal on a 5 ms grid starting off zero."""
    time_s = 0.4 + np.arange(1400) * 0.005
    rate = np.exp(-(((time_s - 2.5) / 0.6) ** 2)) * 1e17 + np.where(
        (time_s > 4.0) & (time_s < 4.3), 3e16, 0.0
    )
    return time_s, rate


@pytest.mark.parametrize("order", [3, 4])
@pytest.mark.parametrize("passes", [1, 2])
def test_moment_rate_is_the_transcription(
    smooth_rate: tuple[NDArray, NDArray], order: int, passes: int
) -> None:
    """The prefiltered moment rate equals the self-contained Filter.C
    transcription on the zero-padded signal, including SW4's initial state on
    a signal that does not start at zero (one pass)."""
    time_s, rate = smooth_rate
    spec = _lowpass(order, passes)
    filtered_time, filtered = prefilter_moment_rate(time_s, rate, spec)
    pad = reference_padding(spec, 0.005)
    padded = np.concatenate([np.zeros(pad), rate, np.zeros(pad)])
    reference = sw4_filter_reference(padded, 0.558235, order, 0.005, passes)
    np.testing.assert_allclose(filtered, reference, rtol=0, atol=1e-9 * rate.max())
    np.testing.assert_allclose(filtered_time[pad : pad + time_s.size], time_s)
    np.testing.assert_allclose(np.diff(filtered_time), 0.005)
    if passes == 2:
        assert filtered.sum() == pytest.approx(rate.sum(), rel=1e-3)


def test_real_moment_rate_is_the_transcription(real_case: Path) -> None:
    """On the real rupture's moment rate with the real case's prefilter: the
    transcription's values, DESIGN.md §6's grid (-8.94 s, 5024 samples) and
    the moment kept."""
    if not REAL_FIELDS.exists():
        pytest.skip("the real rupture (sw4_case/inputs/rupture) is absent")
    spec = read_case(real_case).prefilter
    assert spec == REAL
    rupture = rp.read_rupture(REAL_FIELDS)
    rigidity = {seg.name: rp.rigidity_generator(seg) for seg in rupture.segments}
    time_s, rate = rp.moment_rate(rupture, rigidity)
    dt = rupture.dt_s
    filtered_time, filtered = prefilter_moment_rate(time_s, rate, spec)
    pad = reference_padding(spec, dt)
    padded = np.concatenate([np.zeros(pad), rate, np.zeros(pad)])
    reference = sw4_filter_reference(padded, spec.fc2_hz, spec.order, dt, 2)
    np.testing.assert_allclose(filtered, reference, rtol=0, atol=1e-9 * rate.max())
    assert filtered.size == 5024 == time_s.size + 2 * pad
    assert filtered_time[0] == pytest.approx(time_s[0] - pad * dt, abs=1e-12)
    assert f"{filtered_time[0]:.2f}" == "-8.94"
    assert filtered.sum() == pytest.approx(rate.sum(), rel=1e-6)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (PrefilterSpec(None, 0.5, 2, 2, "highpass"), "lowpass or bandpass"),
        (PrefilterSpec(None, 0.5, 2, 3, "lowpass"), "passes"),
        (PrefilterSpec(None, 0.5, 0, 2, "lowpass"), "at least one pole"),
        (PrefilterSpec(None, 150.0, 2, 2, "lowpass"), "Nyquist"),
        (PrefilterSpec(None, 0.5, 2, 2, "bandpass"), "Nyquist"),
    ],
)
def test_bad_specs(spec: PrefilterSpec, message: str) -> None:
    """Unknown kinds, no poles and corners beyond Nyquist are refused."""
    with pytest.raises(ValueError, match=message):
        sos_sections(spec, 0.005)


def test_empty_series() -> None:
    """An empty series filters to an empty series."""
    assert sw4_filter(np.zeros(0), 0.01, REAL).size == 0
