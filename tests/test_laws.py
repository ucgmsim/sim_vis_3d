"""Properties of the store's pure laws: companding, Vs codes, code steps,
predictor codecs and the pyramid layout."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.typing import NDArray

from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import layout as lay

PIPELINES_3D = (
    "zstd",
    "kdiff+zstd",
    fmt.CODEC_IDIFF_JDIFF_ZSTD,
    fmt.CODEC_KDIFF_IDIFF_ZSTD,
    fmt.CODEC_LORENZO2_ZSTD,
    "jdiff+zstd",
    "kdiff+jdiff+idiff+zstd",
    "lorenzo2+kdiff+zstd",
)
PIPELINES_2D = ("zstd", fmt.CODEC_LORENZO2_ZSTD, "idiff+zstd", "jdiff+idiff+zstd")

# ==========================================================================
# Companding
# ==========================================================================


@st.composite
def companding(draw: st.DrawFn) -> tuple[float, float, float, float, NDArray]:
    """(vref, vclip, tolerance, decades, values) with special and edge values."""
    vref = draw(st.floats(1e-6, 1e3))
    vclip = vref * draw(st.floats(1.0, 1e3))
    tolerance = draw(st.floats(0.0, vref))
    decades = fmt.effective_decades(vref, tolerance)
    floor = vref * 10.0**-decades
    special = st.sampled_from(
        [
            math.nan,
            math.inf,
            -math.inf,
            0.0,
            -0.0,
            -vref,
            floor,
            floor * (1 - 1e-9),
            floor * (1 + 1e-9),
            vclip,
            vclip * (1 - 1e-9),
            vclip * (1 + 1e-9),
        ]
    )
    lo, hi = math.log10(floor) - 1, math.log10(vclip) + 1
    log_uniform = st.floats(lo, hi).map(lambda e: 10.0**e)
    values = draw(st.lists(st.one_of(special, log_uniform), min_size=1, max_size=64))
    return vref, vclip, tolerance, decades, np.array(values)


@given(companding())
def test_compand_laws(case: tuple[float, float, float, float, NDArray]) -> None:
    """u8 codes; 0 below the floor, 255 from vclip; monotone; decoded within
    half a code step; the floor is max(vref 1e-4, tolerance), at most 4 decades."""
    vref, vclip, tolerance, decades, v = case
    floor = vref * 10.0**-decades
    expected_floor = max(vref * 1e-4, min(tolerance, vref * 10.0**-fmt.MIN_DECADES))
    assert floor == pytest.approx(expected_floor, rel=1e-9)
    assert fmt.MIN_DECADES <= decades <= fmt.DECADES

    codes = fmt.compand(v, vref, vclip, decades)
    assert codes.dtype == np.uint8 and codes.shape == v.shape
    below = np.isnan(v) | (v < floor * (1 - 1e-12))
    np.testing.assert_array_equal(codes[below], 0)
    assert np.all(codes[v == floor] <= 1)
    np.testing.assert_array_equal(codes[v >= vclip], 255)
    assert np.all(codes[v > floor * (1 + 1e-12)] >= 1)

    order = np.argsort(v[~np.isnan(v)], kind="stable")
    assert np.all(np.diff(codes[~np.isnan(v)][order].astype(int)) >= 0)

    inside = (v > floor) & (v <= vclip)
    span = decades + math.log10(vclip / vref)
    back = fmt.expand(codes[inside], vref, vclip, decades)
    error = np.abs(np.log10(back) - np.log10(v[inside]))
    assert np.all(error <= 0.5 * span / (2**fmt.BITS - 2) * (1 + 1e-9) + 1e-12)
    assert fmt.expand(0, vref, vclip, decades) == 0.0
    assert fmt.expand(1, vref, vclip, decades) == pytest.approx(floor, rel=1e-9)
    assert fmt.expand(255, vref, vclip, decades) == pytest.approx(vclip, rel=1e-9)


def test_compand_exactly_at_the_floor() -> None:
    """A value exactly at the floor is below it (code 0), just above is code 1."""
    codes = fmt.compand([1e-4, 1e-4 * (1 + 1e-9), 10.0, 11.0], 1.0, 10.0)
    assert codes.tolist() == [0, 1, 255, 255]


@given(
    st.sampled_from(fmt.CODE_STEPS),
    st.lists(st.integers(0, 255), min_size=1, max_size=300),
)
def test_code_step_bins(step: int, values: list[int]) -> None:
    """Quantised codes decode within (S - 1) / 2; code 0 stays exact."""
    codes = np.array(values, dtype=np.uint8)
    index = fmt.quantise_codes(codes, step)
    table = fmt.code_table(step)
    assert index.dtype == table.dtype == np.uint8
    assert table.shape == (256,) and table[0] == 0 and int(table.max()) == 255
    assert np.all(np.diff(table.astype(int)) >= 0)
    back = table[index]
    assert np.all(np.abs(back.astype(int) - codes.astype(int)) <= (step - 1) // 2)
    np.testing.assert_array_equal(back[codes == 0], 0)
    assert np.all(index[codes > 0] >= 1)


def test_code_step_errors_and_defaults() -> None:
    """Steps other than 1 and 3 are CodecErrors; bin centres; default codecs."""
    for bad in (0, 2, 4, 5, 7):
        with pytest.raises(fmt.CodecError):
            fmt.quantise_codes(np.arange(4, dtype=np.uint8), bad)
    assert list(fmt.code_table(3)[:4]) == [0, 2, 5, 8]
    assert fmt.default_codec(3) == fmt.CODEC_IDIFF_JDIFF_ZSTD
    assert fmt.default_codec(3, 3) == fmt.CODEC_KDIFF_IDIFF_ZSTD
    assert fmt.default_codec(2, 3) == fmt.CODEC_LORENZO2_ZSTD


@given(
    st.floats(50.0, 1e4),
    st.floats(1.0, 100.0),
    st.lists(st.floats(0.0, 1.0), min_size=1, max_size=64),
)
def test_vs_codes(vs_min: float, ratio: float, fractions: list[float]) -> None:
    """Vs codes are u8 and monotone, 0 at and below vs_min, 255 at and above
    vs_max, and decode within half a log step."""
    vs_max = vs_min * ratio
    vs = vs_min * ratio ** np.array(fractions)
    codes = fmt.vs_encode(vs, vs_min, vs_max)
    assert codes.dtype == np.uint8
    order = np.argsort(vs)
    assert np.all(np.diff(codes[order].astype(int)) >= 0)
    ends = fmt.vs_encode([vs_min / 2, vs_min, vs_max, vs_max * 2], vs_min, vs_max)
    assert ends.dtype == np.uint8
    if ratio > 1.0:
        assert ends.tolist() == [0, 0, 255, 255]
        step = math.log10(ratio) / 255
        back = fmt.vs_decode(codes, vs_min, vs_max)
        assert np.all(np.abs(np.log10(back / vs)) <= step / 2 * (1 + 1e-9) + 1e-12)
    else:
        assert ends.tolist() == [0, 0, 0, 255]


# ==========================================================================
# Predictor codecs
# ==========================================================================


@st.composite
def coded_chunks(draw: st.DrawFn) -> tuple[str, tuple[int, ...], NDArray]:
    """(codec, chunk, codes): whole and edge chunks, with or without a t axis."""
    rank = draw(st.sampled_from([2, 3]))
    codec = draw(st.sampled_from(PIPELINES_3D if rank == 3 else PIPELINES_2D))
    chunk = tuple(draw(st.integers(1, 8)) for _ in range(rank))
    shape = tuple(
        c * draw(st.integers(0, 2)) + draw(st.integers(0, c - 1)) or c for c in chunk
    )
    shape = (draw(st.integers(1, 3)),) * draw(st.booleans()) + shape
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    grid = np.indices(shape).sum(axis=0)
    codes = draw(
        st.sampled_from(
            [
                rng.integers(0, 256, shape),
                grid * 3 % 256,
                np.full(shape, 255),
                np.zeros(shape),
                grid * 97 % 256,
            ]
        )
    ).astype(np.uint8)
    if draw(st.booleans()):
        codes = fmt.quantise_codes(codes, 3)
    return codec, chunk, codes


@given(coded_chunks())
def test_codecs_round_trip(case: tuple[str, tuple[int, ...], NDArray]) -> None:
    """Every pipeline inverts on the whole dataset and on each chunk alone."""
    codec, chunk, codes = case
    stored = lay.predict(codes, chunk, codec)
    assert stored.dtype == np.uint8 and stored.shape == codes.shape
    np.testing.assert_array_equal(lay.unpredict(stored, chunk, codec), codes)
    spatial = codes.shape[codes.ndim - len(chunk) :]
    lead = (slice(None),) * (codes.ndim - len(chunk))
    for offset in lay.chunk_offsets(spatial, chunk):
        block = lead + tuple(
            slice(o, o + c) for o, c in zip(offset, chunk, strict=True)
        )
        np.testing.assert_array_equal(
            lay.unpredict(stored[block], chunk, codec), codes[block]
        )


# ==========================================================================
# Layout
# ==========================================================================


@given(
    st.tuples(st.integers(1, 400), st.integers(1, 400), st.integers(1, 120)),
    st.integers(1, 3_000_000),
)
def test_pyramid_factors(shape: tuple[int, int, int], bound: int) -> None:
    """Levels halve every axis that keeps 16 nodes, until one fits the bound."""
    factors = lay.pyramid_factors(shape, bound)
    assert factors[0] == (1, 1, 1)
    extents = [lay.level_extent(shape, f) for f in factors]
    for level in range(1, len(factors)):
        previous = extents[level - 1]
        assert math.prod(previous) > bound
        for axis in range(3):
            step = factors[level][axis] // factors[level - 1][axis]
            assert factors[level][axis] == factors[level - 1][axis] * step
            halves = -(-previous[axis] // 2) >= fmt.PYRAMID_MIN_EXTENT
            assert step == (2 if halves else 1)
            assert extents[level][axis] == -(-previous[axis] // step)
    last = extents[-1]
    cannot_halve = all(-(-n // 2) < fmt.PYRAMID_MIN_EXTENT for n in last)
    assert math.prod(last) <= bound or cannot_halve


@given(
    st.sampled_from(list(lay.Preset)),
    st.tuples(st.integers(1, 40), st.integers(1, 40), st.integers(1, 40)),
    st.floats(1e-3, 2.0),
    st.integers(1, 64_000),
    st.integers(0, 3),
)
def test_layout_levels_and_json(
    preset: lay.Preset,
    shape: tuple[int, int, int],
    frame_dt: float,
    bound: int,
    finest: int,
) -> None:
    """Layout's pyramid has its volume shapes, and its JSON round-trips."""
    layout = lay.Layout.create(
        preset, shape, frame_dt, pyramid_max_values=bound, volume_finest_level=finest
    )
    assert lay.Layout.from_json(layout.to_json()) == layout
    if preset is lay.Preset.SMALL:
        assert layout.time_stride == max(1, round(lay.SMALL_WINDOW_S / frame_dt))
    else:
        assert layout.time_stride == 1
    assert 0 <= layout.volume_finest_level <= min(finest, layout.levels - 1)
    levels = list(layout.pyramid(np.zeros(shape, np.float32)))
    assert len(levels) == layout.levels
    for level, values in enumerate(levels):
        assert values.shape == layout.volume_shape(level)
    windows = layout.window_starts(17)
    assert windows[0] == 0 and np.all(np.diff(windows) == layout.time_stride)
    assert layout.stored_frames(17)[-1] == 16


@given(
    st.tuples(st.integers(1, 9), st.integers(1, 9), st.integers(1, 9)),
    st.tuples(*[st.sampled_from([1, 2])] * 3),
    st.tuples(*[st.integers(-3, 3)] * 3),
)
def test_halving_keeps_node_placement(
    shape: tuple[int, int, int], step: tuple[int, int, int], slope: tuple[int, ...]
) -> None:
    """On a linear field, halve's node m sits at source 2m + 1/2 (the last odd
    node on 2m) and halve_centred's interior node m on source 2m."""
    position = np.indices(shape, dtype=np.float64)
    field = np.tensordot(np.array(slope, float), position, axes=1) + 100.0
    mean, centred = lay.halve(field, step), lay.halve_centred(field, step)
    expected_shape = tuple(-(-n // s) for n, s in zip(shape, step, strict=True))
    assert mean.shape == centred.shape == expected_shape
    assert mean.dtype == centred.dtype == np.float32
    at_mean, at_centred, interior = [], [], []
    for n, s, m in zip(
        shape, step, np.indices(expected_shape, dtype=np.float64), strict=True
    ):
        if s == 1:
            at_mean.append(m)
            at_centred.append(m)
            interior.append(np.ones(m.shape, bool))
        else:
            at_mean.append(np.where(2 * m + 1 < n, 2 * m + 0.5, 2 * m))
            at_centred.append(2 * m)
            interior.append((m > 0) & (2 * m + 1 < n))
    expect_mean = sum(s * p for s, p in zip(slope, at_mean, strict=True)) + 100.0
    expect_centred = sum(s * p for s, p in zip(slope, at_centred, strict=True)) + 100.0
    np.testing.assert_allclose(mean, expect_mean, atol=1e-4)
    inner = np.logical_and.reduce(interior)
    np.testing.assert_allclose(centred[inner], expect_centred[inner], atol=1e-4)
    constant = np.full(shape, 7.5)
    np.testing.assert_array_equal(lay.halve_centred(constant, step), 7.5)


@given(
    st.lists(st.integers(1, 30), min_size=1, max_size=4).flatmap(
        lambda shape: st.tuples(
            st.just(tuple(shape)),
            st.tuples(*[st.integers(1, 12) for _ in shape]),
        )
    )
)
def test_chunks_tile_the_dataset(
    case: tuple[tuple[int, ...], tuple[int, ...]],
) -> None:
    """Chunk offsets, in C order, cover every node exactly once."""
    shape, chunk = case
    edge = lay.clipped(chunk, shape)
    assert edge == tuple(min(c, n) for c, n in zip(chunk, shape, strict=True))
    offsets = lay.chunk_offsets(shape, chunk)
    assert offsets == sorted(offsets)
    count = np.zeros(shape, int)
    for offset in offsets:
        count[tuple(slice(o, o + c) for o, c in zip(offset, chunk, strict=True))] += 1
    np.testing.assert_array_equal(count, 1)
