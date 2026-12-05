"""Chunk codecs and code steps: the registry, the predictors' round trips,
``prepare --code-step``, the range estimate, the validator and the reader."""

import dataclasses
import inspect
import shutil
from pathlib import Path

import analytic
import fake_sw4
import h5py
import numpy as np
import pytest

from sim_vis_3d import cli
from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import layout as lay
from sim_vis_3d.store import prepare as pp
from sim_vis_3d.store.schema import validate_store
from sim_vis_3d.store.viewstore import ViewStore

QUICK = pp.PrepareOptions(
    workers=1, pyramid_max_values=8000, slab_depth_m=1e9, code_step=1
)
"""Two levels, level 0 over the whole depth (a slab of every layer), lossless."""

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
PIPELINES_2D = (
    "zstd",
    fmt.CODEC_LORENZO2_ZSTD,
    "idiff+zstd",
    "jdiff+idiff+zstd",
)


def _chunks(rng: np.random.Generator, shape: tuple[int, ...]) -> list[np.ndarray]:
    """Random, smooth, constant and saw-tooth (wrapping) test values."""
    grids = np.indices(shape).sum(axis=0)
    return [
        rng.integers(0, 256, shape, dtype=np.uint8),
        (grids * 3 % 256).astype(np.uint8),
        np.full(shape, 255, dtype=np.uint8),
        np.zeros(shape, dtype=np.uint8),
        ((grids * 97) % 256).astype(np.uint8),
    ]


@pytest.mark.parametrize("codec", PIPELINES_3D)
@pytest.mark.parametrize(
    "shape", [(1, 64, 64, 32), (2, 100, 70, 45), (3, 5, 7, 3), (130, 64, 33)]
)
def test_predict_round_trips_3d(codec: str, shape: tuple[int, ...]) -> None:
    """Every 3-D pipeline inverts, on whole and edge chunks, with or without t."""
    rng = np.random.default_rng(3)
    for codes in _chunks(rng, shape):
        stored = lay.predict(codes, fmt.PEAK_CHUNK, codec)
        assert stored.dtype == np.uint8 and stored.shape == codes.shape
        np.testing.assert_array_equal(
            lay.unpredict(stored, fmt.PEAK_CHUNK, codec), codes
        )


@pytest.mark.parametrize("codec", PIPELINES_2D)
@pytest.mark.parametrize("shape", [(1, 256, 256), (2, 300, 270), (2, 3, 5), (257, 1)])
def test_predict_round_trips_2d(codec: str, shape: tuple[int, ...]) -> None:
    """Every 2-D pipeline inverts, on whole and edge chunks."""
    rng = np.random.default_rng(4)
    for codes in _chunks(rng, shape):
        stored = lay.predict(codes, fmt.SURFACE_PEAK_CHUNK, codec)
        np.testing.assert_array_equal(
            lay.unpredict(stored, fmt.SURFACE_PEAK_CHUNK, codec), codes
        )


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


def test_code_steps() -> None:
    """Bins of S codes: code 0 exact, error at most (S - 1) / 2, the table inverts."""
    codes = np.arange(256, dtype=np.uint8)
    for step, worst, last in ((1, 0, 255), (3, 1, 85)):
        index = fmt.quantise_codes(codes, step)
        back = fmt.code_table(step)[index]
        assert int(np.abs(back.astype(int) - codes).max()) == worst
        assert back[0] == 0 and index[0] == 0 and int(index.max()) == last
        assert np.all(index[1:] >= 1)
    assert list(fmt.code_table(3)[:4]) == [0, 2, 5, 8]
    for bad in (0, 2, 4, 5, 7):
        with pytest.raises(fmt.CodecError):
            fmt.quantise_codes(codes, bad)
    assert fmt.default_codec(3) == fmt.CODEC_IDIFF_JDIFF_ZSTD
    assert fmt.default_codec(3, 3) == fmt.CODEC_KDIFF_IDIFF_ZSTD
    assert fmt.default_codec(2, 3) == fmt.CODEC_LORENZO2_ZSTD


# --------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------


def _prepare(case: fake_sw4.FakeCase, out: Path, **options: object) -> pp.PrepareReport:
    return pp.prepare(
        case.input_path,
        case.ssi_path,
        out,
        options=dataclasses.replace(QUICK, **options),  # type: ignore[arg-type]
    )


@pytest.fixture(scope="module")
def lossless(
    fake_case: fake_sw4.FakeCase, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """The fake case with the default codecs at code step 1 (lossless codes)."""
    out = tmp_path_factory.mktemp("lossless") / "a.svs.h5"
    _prepare(fake_case, out)
    return out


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


def test_code_step_store(
    lossless: Path, fake_case: fake_sw4.FakeCase, tmp_path: Path
) -> None:
    """A code-step store decodes within (S - 1) / 2 codes of the lossless one,
    code 0 exactly, peaks exactly; it records the step and validates."""
    step = 3
    out = tmp_path / f"s{step}.svs.h5"
    report = _prepare(fake_case, out, code_step=step)
    assert report.code_step == step
    assert report.codecs["volume"] == fmt.CODEC_KDIFF_IDIFF_ZSTD
    assert report.codecs["peak"] == fmt.CODEC_IDIFF_JDIFF_ZSTD
    assert validate_store(out) == []
    exact, coarse = _all_codes(lossless), _all_codes(out)
    for path in CODED:
        a, b = exact[path].astype(int), coarse[path].astype(int)
        assert int(np.abs(a - b).max()) <= (step - 1) // 2, path
        np.testing.assert_array_equal(a == 0, b == 0)
    for path in (PEAK, "/peak/surface_mag"):
        np.testing.assert_array_equal(exact[path], coarse[path])
    with h5py.File(out) as f:
        assert f[VOL0].attrs[fmt.ATTR_CODE_STEP] == step
        assert f["/surface0/mag"].attrs[fmt.ATTR_CODEC] == fmt.CODEC_LORENZO2_ZSTD
        assert f[PEAK].attrs[fmt.ATTR_CODE_STEP] == 1
        # Stored bytes are bin indices: undoing the predictor gives at most the last bin.
        raw = lay.unpredict(f[VOL0][()], f[VOL0].chunks[1:], fmt.CODEC_KDIFF_IDIFF_ZSTD)
        assert int(raw.max()) <= int(fmt.quantise_codes(np.uint8(255), step))


def test_default_is_code_step_3(
    lossless: Path, fake_case: fake_sw4.FakeCase, tmp_path: Path
) -> None:
    """Without --code-step the converter stores step 3: the same
    codecs and codes as an explicit step 3, at most 1 code from the lossless
    store, code 0 exact, peaks exact."""
    assert pp.PrepareOptions().code_step == 3
    assert inspect.signature(cli.prepare).parameters["code_step"].default == 3
    default = dataclasses.replace(
        pp.PrepareOptions(), workers=1, pyramid_max_values=8000, slab_depth_m=1e9
    )
    out = tmp_path / "default.svs.h5"
    report = pp.prepare(fake_case.input_path, fake_case.ssi_path, out, options=default)
    explicit = _prepare(fake_case, tmp_path / "s3.svs.h5", code_step=3)
    assert report.code_step == 3
    assert dict(report.codecs) == dict(explicit.codecs)
    assert report.codecs["volume"] == fmt.CODEC_KDIFF_IDIFF_ZSTD
    assert report.codecs["surface"] == fmt.CODEC_LORENZO2_ZSTD
    assert report.codecs["peak"] == report.codecs["vs"] == fmt.CODEC_IDIFF_JDIFF_ZSTD
    assert validate_store(out) == []
    exact, coarse = _all_codes(lossless), _all_codes(out)
    same = _all_codes(tmp_path / "s3.svs.h5")
    for path in (*CODED, PEAK, "/peak/surface_mag"):
        np.testing.assert_array_equal(coarse[path], same[path])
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


def test_codes_match_the_source_at_step_1(lossless: Path) -> None:
    """The lossless store holds exactly the companded magnitude (0 codes of error)."""
    i, j, k = np.indices((analytic.NI, analytic.NJ, analytic.NK))
    x, y, z = analytic.node_xyz(i, j, k)
    with ViewStore(lossless) as view:
        for frame in (0, 31, 59):
            v = analytic.velocity(analytic.frame_times()[frame], x, y, z).astype(
                np.float32
            )
            mag = np.sqrt(v[..., 0] ** 2 + v[..., 1] ** 2 + v[..., 2] ** 2)
            np.testing.assert_array_equal(
                view.volume_codes(frame, 0), fmt.compand(mag, view.vref, view.vclip)
            )


def test_partial_slabs_predict_in_the_main_process(
    lossless: Path,
    fake_case: fake_sw4.FakeCase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With small chunks the slabs are not whole chunks at level 1 and on the
    surfaces; the main process predicts those after assembly, same codes."""
    monkeypatch.setattr(fmt, "VOLUME_CHUNK", (1, 8, 8, 8))
    monkeypatch.setattr(fmt, "SURFACE_CHUNK", (1, 16, 16))
    monkeypatch.setattr(pp, "validate_store", lambda path: [])
    out = tmp_path / "small.svs.h5"
    seen: list[tuple[tuple[bool, ...], tuple[bool, ...]]] = []
    flags = pp._Prepare._predict_flags

    def spy(self: pp._Prepare, plan: pp._GridPlan) -> tuple:
        result = flags(self, plan)
        seen.append(result)
        return result

    monkeypatch.setattr(pp._Prepare, "_predict_flags", spy)
    _prepare(fake_case, out, frames_per_block=10)
    assert seen and seen[0] == ((True, False), (False, False))
    with h5py.File(out) as f:
        assert f[VOL1].chunks == (1, 8, 8, 8)
    new, small = _all_codes(lossless), _all_codes(out)
    for path in CODED:
        np.testing.assert_array_equal(new[path], small[path], err_msg=path)


def test_range_estimate_and_clip_count(
    fake_case: fake_sw4.FakeCase, tmp_path: Path
) -> None:
    """The sampled range reads every n-th time block; the report has the exact
    range and the count of values above vclip; a short run reads every block."""
    sampled = _prepare(
        fake_case, tmp_path / "s.svs.h5", frames_per_block=5, range_block_stride=3
    )
    exact = _prepare(fake_case, tmp_path / "n.svs.h5")
    assert sampled.range["method"] == "sampled"
    assert sampled.range["time_block_stride"] == 3
    assert exact.range["method"] == "exact"
    assert exact.vref == exact.range["vref_exact"] == sampled.range["vref_exact"]
    assert exact.vclip == exact.range["vclip_exact"]
    assert exact.range["clipped"] == 0
    assert sampled.vref <= exact.vref and sampled.vclip <= exact.vclip
    i, j, k = np.indices((analytic.NI, analytic.NJ, analytic.NK))
    x, y, z = analytic.node_xyz(i, j, k)
    above = 0
    for t in analytic.frame_times():
        v = analytic.velocity(t, x, y, z).astype(np.float32)
        mag = np.sqrt(v[..., 0] ** 2 + v[..., 1] ** 2 + v[..., 2] ** 2)
        above += int(np.count_nonzero(mag > sampled.vclip))
    assert sampled.range["clipped"] == above
    with ViewStore(tmp_path / "s.svs.h5") as view:
        assert view.vref == sampled.vref
        # Statistics and display come from the exact peaks of the main pass.
        stats = view._file()[fmt.STATS].attrs
        p999 = stats[fmt.STATS_KEY.format(measure="mag", statistic="p99.9")]
        assert p999 == pytest.approx(exact.range["vref_exact"])


def test_bad_options(fake_case: fake_sw4.FakeCase, tmp_path: Path) -> None:
    """A code step outside 1, 3 or a bad stride is refused before reading."""
    for options in ({"code_step": 2}, {"code_step": 5}, {"range_block_stride": 0}):
        with pytest.raises(pp.PrepareError):
            _prepare(fake_case, tmp_path / "x.svs.h5", **options)


# --------------------------------------------------------------------------
# validator and readers
# --------------------------------------------------------------------------


def _copy(src: Path, tmp_path: Path) -> Path:
    out = tmp_path / src.name
    shutil.copy(src, out)
    return out


def test_validator_knows_codecs_and_steps(lossless: Path, tmp_path: Path) -> None:
    """A corrupted codec or a bad code step is a problem."""
    for attr, value, needle in (
        (fmt.ATTR_CODEC, "idiff+lz4", "codec"),
        (fmt.ATTR_CODE_STEP, 7, "code_step"),
    ):
        path = _copy(lossless, tmp_path)
        with h5py.File(path, "r+") as f:
            f[VOL0].attrs[attr] = value
        problems = validate_store(path)
        assert any(VOL0 in p and needle in p for p in problems), problems
    path = _copy(lossless, tmp_path)
    with h5py.File(path, "r+") as f:
        f["/surface0/mag"].attrs[fmt.ATTR_CODEC] = "kdiff+zstd"
        f[PEAK].attrs[fmt.ATTR_CODE_STEP] = 3
    problems = validate_store(path)
    assert any("/surface0/mag" in p and "kdiff" in p for p in problems), problems
    assert any(PEAK in p and "code_step" in p for p in problems), problems


def test_reader_refuses_a_corrupted_codec(lossless: Path, tmp_path: Path) -> None:
    """ViewStore raises CodecError on an unknown stage."""
    path = _copy(lossless, tmp_path)
    with h5py.File(path, "r+") as f:
        f[VOL0].attrs[fmt.ATTR_CODEC] = "idiff+jdif+zstd"
    with ViewStore(path) as view, pytest.raises(fmt.CodecError):
        view.volume_codes(0, 0)
