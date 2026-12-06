"""Chunk codecs and code steps: predictors, ``prepare --code-step``, the range
estimate, the validator and the reader."""

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

import fake_sw4
import h5py
import numpy as np
import pytest
from conftest import prepare_fake

from sim_vis_3d import cli
from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import layout as lay
from sim_vis_3d.store import prepare as pp
from sim_vis_3d.store.verify import verify_store
from sim_vis_3d.store.viewstore import ViewStore


def test_predictor_bytes() -> None:
    """The stored bytes are the documented per-chunk wrapping differences."""
    x = np.random.default_rng(5).integers(0, 256, (70, 5, 3), dtype=np.uint8)
    chunk = (64, 4, 2)
    i = lay.predict(x, chunk, "idiff+zstd").astype(int)
    assert i[0, 0, 0] == x[0, 0, 0] and i[64, 1, 1] == x[64, 1, 1]
    assert i[5, 2, 1] == (int(x[5, 2, 1]) - int(x[4, 2, 1])) % 256
    j = lay.predict(x, chunk, "jdiff+zstd").astype(int)
    assert (
        j[3, 4, 0] == x[3, 4, 0]
        and j[3, 3, 0] == (int(x[3, 3, 0]) - int(x[3, 2, 0])) % 256
    )
    k = lay.predict(x, chunk, "kdiff+zstd").astype(int)
    assert k[3, 1, 0] == x[3, 1, 0] and k[3, 1, 2] == x[3, 1, 2]
    assert k[3, 1, 1] == (int(x[3, 1, 1]) - int(x[3, 1, 0])) % 256
    lorenzo = lay.predict(x[..., 0], (64, 4), fmt.CODEC_LORENZO2_ZSTD).astype(int)
    a = x[..., 0].astype(int)
    assert lorenzo[6, 3] == (a[6, 3] - a[5, 3] - a[6, 2] + a[5, 2]) % 256
    np.testing.assert_array_equal(
        lay.predict(x, chunk, fmt.CODEC_LORENZO2_ZSTD),
        lay.predict(x, chunk, fmt.CODEC_IDIFF_JDIFF_ZSTD),
    )


@pytest.mark.parametrize(
    ("codec", "rank"),
    [
        ("lz4", 3),
        ("idiff", 3),
        ("idiff+zst", 3),
        ("tdiff+zstd", 3),
        ("idiff++zstd", 3),
        ("kdiff+zstd", 2),
        ("", 3),
    ],
)
def test_bad_codecs_are_typed_errors(codec: str, rank: int) -> None:
    """An unknown stage, a missing zstd or kdiff without k is a CodecError."""
    with pytest.raises(fmt.CodecError):
        fmt.parse_codec(codec, rank)
    with pytest.raises(fmt.CodecError):
        lay.unpredict(np.zeros((2,) * rank, np.uint8), (2,) * rank, codec)


# --------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lossless(make_store: Callable[..., pp.PrepareReport]) -> Path:
    """The fake case at code step 1 (lossless codes)."""
    return make_store().output


VOL0, VOL1 = "/grids/0/vol0/mag", "/grids/0/vol1/mag"
PEAK = "/grids/0/peak/mag"
CODED = (VOL0, VOL1, "/surface0/mag", "/surface1/mag")


def _all_codes(path: Path) -> dict[str, np.ndarray]:
    with ViewStore(path) as view:
        out = {
            p: view.codes(p, [slice(None)] * view._dataset(p)[0].ndim) for p in CODED
        }
        out[PEAK] = view.codes(PEAK, [slice(None)] * 3)
        out["/peak/surface_mag"] = view.codes("/peak/surface_mag", [slice(None)] * 2)
    return out


def test_code_step_3_is_the_default(
    lossless: Path, make_store: Callable[..., pp.PrepareReport]
) -> None:
    """Step 3 is the default: within 1 code of the lossless store, code 0 and
    peaks exact; it records the step and validates."""
    assert pp.PrepareOptions().code_step == 3
    assert inspect.signature(cli.prepare).parameters["code_step"].default == 3
    report = make_store(code_step=3)
    out = report.output
    assert report.code_step == 3
    assert report.codecs["volume"] == fmt.CODEC_KDIFF_IDIFF_ZSTD
    assert report.codecs["surface"] == fmt.CODEC_LORENZO2_ZSTD
    assert report.codecs["peak"] == report.codecs["vs"] == fmt.CODEC_IDIFF_JDIFF_ZSTD
    assert verify_store(out) == []
    exact, coarse = _all_codes(lossless), _all_codes(out)
    for path in CODED:
        a, b = exact[path].astype(int), coarse[path].astype(int)
        assert int(np.abs(a - b).max()) <= 1, path
        np.testing.assert_array_equal(a == 0, b == 0)
    for path in (PEAK, "/peak/surface_mag"):
        np.testing.assert_array_equal(exact[path], coarse[path])
    with h5py.File(out) as f:
        assert f[VOL0].attrs[fmt.ATTR_CODE_STEP] == 3
        assert f["/surface0/mag"].attrs[fmt.ATTR_CODE_STEP] == 3
        assert f[PEAK].attrs[fmt.ATTR_CODE_STEP] == 1
        # Stored bytes are bin indices: undoing the predictor gives at most the last bin.
        raw = lay.unpredict(f[VOL0][()], f[VOL0].chunks[1:], fmt.CODEC_KDIFF_IDIFF_ZSTD)
        assert int(raw.max()) <= int(fmt.quantise_codes(np.uint8(255), 3))


def test_small_chunks_write_the_same_codes(
    lossless: Path,
    fake_case: fake_sw4.FakeCase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With chunks smaller than a worker's slab (partial chunks at level 1 and
    on the surfaces) the store validates and has the same codes."""
    monkeypatch.setattr(fmt, "VOLUME_CHUNK", (1, 8, 8, 8))
    monkeypatch.setattr(fmt, "SURFACE_CHUNK", (1, 16, 16))
    monkeypatch.setattr(fmt, "PEAK_CHUNK", (8, 8, 8))
    monkeypatch.setattr(fmt, "SURFACE_PEAK_CHUNK", (16, 16))
    out = tmp_path / "small.svs.h5"
    prepare_fake(fake_case, out, frames_per_block=10)
    with h5py.File(out) as f:
        assert f[VOL1].chunks == (1, 8, 8, 8)
    assert verify_store(out) == []
    new, small = _all_codes(lossless), _all_codes(out)
    for path in CODED:
        np.testing.assert_array_equal(new[path], small[path], err_msg=path)


def test_sampled_range_estimate(
    fake_case: fake_sw4.FakeCase,
    make_store: Callable[..., pp.PrepareReport],
    tmp_path: Path,
) -> None:
    """Sampling every 3rd time block gives a vref at most the exact one, while
    the stored statistics come from the exact peaks."""
    sampled = prepare_fake(
        fake_case, tmp_path / "s.svs.h5", frames_per_block=5, range_block_stride=3
    )
    exact = make_store()
    key = fmt.STATS_KEY.format(measure="mag", statistic="p99.9")
    with ViewStore(sampled.output) as low, ViewStore(exact.output) as high:
        assert low.vref <= high.vref and low.vclip <= high.vclip
        assert high.vref == pytest.approx(high.meta.stats[key])
        assert low.meta.stats[key] == pytest.approx(high.meta.stats[key])
    assert verify_store(sampled.output) == []


def test_bad_options(fake_case: fake_sw4.FakeCase, tmp_path: Path) -> None:
    """A code step outside 1, 3 or a bad stride is refused before reading."""
    bad: list[dict[str, Any]] = [
        {"code_step": 2},
        {"code_step": 5},
        {"range_block_stride": 0},
    ]
    for options in bad:
        with pytest.raises(pp.PrepareError):
            prepare_fake(fake_case, tmp_path / "x.svs.h5", **options)


# --------------------------------------------------------------------------
# validator and readers
# --------------------------------------------------------------------------


def test_validator_knows_codecs_and_steps(
    lossless: Path, copy_store: Callable[[Path], Path]
) -> None:
    """A corrupted codec or a bad code step is a problem."""
    for attr, value, needle in (
        (fmt.ATTR_CODEC, "idiff+lz4", "codec"),
        (fmt.ATTR_CODE_STEP, 7, "code_step"),
    ):
        path = copy_store(lossless)
        with h5py.File(path, "r+") as f:
            f[VOL0].attrs[attr] = value
        problems = verify_store(path)
        assert any(VOL0 in p and needle in p for p in problems), problems
    path = copy_store(lossless)
    with h5py.File(path, "r+") as f:
        f["/surface0/mag"].attrs[fmt.ATTR_CODEC] = "kdiff+zstd"
        f[PEAK].attrs[fmt.ATTR_CODE_STEP] = 3
    problems = verify_store(path)
    assert any("/surface0/mag" in p and "kdiff" in p for p in problems), problems
    assert any(PEAK in p and "code_step" in p for p in problems), problems


def test_reader_refuses_a_corrupted_codec(
    lossless: Path, copy_store: Callable[[Path], Path]
) -> None:
    """ViewStore raises CodecError on an unknown stage."""
    path = copy_store(lossless)
    with h5py.File(path, "r+") as f:
        f[VOL0].attrs[fmt.ATTR_CODEC] = "idiff+jdif+zstd"
    with ViewStore(path) as view, pytest.raises(fmt.CodecError):
        view.volume_codes(0, 0)
