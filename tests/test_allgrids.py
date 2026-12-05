"""All-grid ``.ssi`` files and multi-grid stores (DESIGN.md §32), and the level-0 slab.

Real files come from ucgmsim/sw4 PR 49's tests under ``.scratch/sw4-allgrids``
(skipped when absent); everything else uses `fake_sw4.write_fake_allgrids_case`.
"""

import dataclasses
import itertools
import json
import re
from collections.abc import Callable
from pathlib import Path

import fake_sw4
import h5py
import numpy as np
import pytest

from sim_vis_3d.geometry import Axis
from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import prepare as pp
from sim_vis_3d.store.schema import validate_store
from sim_vis_3d.store.viewstore import ViewStore
from sim_vis_3d.sw4.ssi import SsiFile

RUNS = Path(__file__).resolve().parents[1] / ".scratch" / "sw4-allgrids" / "runs"
FLAT = RUNS / "flat-np4"
TOPO = RUNS / "topo-np4"

OPTIONS = pp.PrepareOptions(workers=1, quantity_check_tail_s=1e6)
"""In-process; V1 skipped (the fake and real records are short)."""


def needs(path: Path) -> pytest.MarkDecorator:
    """Skip unless a real file of the SW4 PR's tests exists."""
    return pytest.mark.skipif(not path.is_file(), reason=f"{path} is absent")


def real_input(run: Path, directory: Path) -> Path:
    """The run's SW4 input with a map projection added (the tests' inputs lack one)."""
    text = (run / "in.in").read_text()
    text = re.sub(
        r"^(grid .*)$",
        r"\1 proj=tmerc ellps=GRS80 lon_p=173.0 lat_p=0.0 scale=0.9996"
        r" lon=-118 lat=37 az=0",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    text = text.replace("fileio path=out", f"fileio path={run / 'out'}")
    path = directory / f"{run.name}.in"
    path.write_text(text)
    return path


def convert_real(
    run: Path, name: str, out: Path, **options: object
) -> pp.PrepareReport:
    """Prepare a real all-grid file of the SW4 PR's tests."""
    return pp.prepare(
        real_input(run, out.parent),
        run / "out" / name,
        out,
        options=dataclasses.replace(
            OPTIONS, ssi_quantity=pp.Quantity.VELOCITY, **options
        ),
    )


@pytest.fixture(scope="module")
def fake(tmp_path_factory: pytest.TempPathFactory) -> fake_sw4.FakeAllGridsCase:
    """The fake three-grid stack (curvilinear top over a hill), ZFP, components."""
    return fake_sw4.write_fake_allgrids_case(
        tmp_path_factory.mktemp("allgrids"), zfp=True
    )


@pytest.fixture(scope="module")
def multi(
    fake: fake_sw4.FakeAllGridsCase, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """The fake stack as a multi-grid store with a 600 m slab."""
    out = tmp_path_factory.mktemp("multi") / "multi.svs.h5"
    pp.prepare(
        fake.input_path,
        fake.ssi_path,
        out,
        options=dataclasses.replace(
            OPTIONS, pyramid_max_values=1000, slab_depth_m=600.0
        ),
    )
    return out


# --- reader ---------------------------------------------------------------------


def test_reader_fake(fake: fake_sw4.FakeAllGridsCase) -> None:
    """Grids top first with the attributes written; |u| on read equals the field's."""
    with SsiFile(fake.ssi_path) as ssi:
        assert ssi.all_grids and ssi.mode == "vel"
        assert [g.sw4_index for g in ssi.grids] == [2, 1, 0]
        for grid, written in zip(ssi.grids, fake.grids, strict=True):
            assert grid.nodes == written.shape
            assert grid.origin_m == written.origin_m
            assert grid.index_start == written.index_start
            assert grid.curvilinear == written.curvilinear
        assert ssi.grids[2].origin_m[0] != ssi.grids[1].origin_m[0]
        assert ssi.input_tolerance() == pytest.approx(fake_sw4.ZFP_ACCURACY_M_S, rel=1)
        z = ssi.z_coordinates(0)
        assert z is not None and np.allclose(z, fake.grids[0].z_m, atol=1e-3)
        assert ssi.z_coordinates(1) is None
        mag = ssi.read_magnitude(slice(2, 3), grid=1)
        comps = [ssi.read(c, slice(2, 3), grid=1) for c in range(3)]
        np.testing.assert_allclose(mag, np.sqrt(sum(c**2 for c in comps)), rtol=1e-6)


@needs(FLAT / "out" / "allz.ssi")
@pytest.mark.parametrize(
    "path",
    [FLAT / "out" / "allz.ssi", FLAT / "out" / "magz.ssi", TOPO / "out" / "magz.ssi"],
    ids=["flat-vel-zfp", "flat-mag-zfp", "topo-mag-zfp"],
)
def test_reader_real(path: Path) -> None:
    """Real files: three grids, spacings, windows, and interface layers that agree."""
    if not path.is_file():
        pytest.skip(f"{path} is absent")
    with SsiFile(path) as ssi:
        grids = ssi.grids
        assert len(grids) == 3 and [g.sw4_index for g in grids] == [2, 1, 0]
        assert grids[2].h_m == 200.0 and grids[0].curvilinear == ("topo" in str(path))
        tolerance = ssi.input_tolerance()
        assert tolerance > 0
        for upper, lower in itertools.pairwise(grids):
            assert upper.z_last_m in (None, lower.z_first_m)
            r = round(lower.h_m / upper.h_m)
            frame = slice(ssi.header.shape[0] // 2, ssi.header.shape[0] // 2 + 1)
            fine = ssi.read_magnitude(frame, k=slice(-1, None), grid=upper.position)
            coarse = ssi.read_magnitude(frame, k=slice(0, 1), grid=lower.position)
            di = (lower.index_start[0] - 1) * r - (upper.index_start[0] - 1)
            dj = (lower.index_start[1] - 1) * r - (upper.index_start[1] - 1)
            i = np.arange(coarse.shape[1])
            j = np.arange(coarse.shape[2])
            fi, fj = di + i * r, dj + j * r
            ok_i = (fi >= 0) & (fi < fine.shape[1])
            ok_j = (fj >= 0) & (fj < fine.shape[2])
            a = fine[0][np.ix_(fi[ok_i], fj[ok_j])][..., 0]
            b = coarse[0][np.ix_(i[ok_i], j[ok_j])][..., 0]
            assert a.size > 100
            assert np.abs(a - b).max() <= 4 * tolerance


@needs(TOPO / "out" / "mag.ssi")
def test_mag_equals_vector_magnitude() -> None:
    """``mode=mag`` holds sqrt(vx² + vy² + vz²) of the components, in every grid."""
    with (
        SsiFile(TOPO / "out" / "mag.ssi") as mag,
        SsiFile(TOPO / "out" / "all.ssi") as vel,
    ):
        assert mag.mode == "mag" and vel.mode == "vel"
        for grid in range(3):
            np.testing.assert_allclose(
                mag.read_magnitude(slice(4, 6), grid=grid),
                vel.read_magnitude(slice(4, 6), grid=grid),
                rtol=1e-5,
                atol=1e-9,
            )
        with pytest.raises(ValueError, match="mode=mag"):
            mag.read(0, slice(0, 1))


# --- multi-grid store ------------------------------------------------------------


def test_multigrid_layout(multi: Path, fake: fake_sw4.FakeAllGridsCase) -> None:
    """Format 3, /grids/{n} groups with their attributes, the surface at the root."""
    assert validate_store(multi) == []
    with h5py.File(multi, "r") as file:
        assert int(file.attrs[fmt.ATTR_FORMAT_VERSION]) == 3
        assert int(file.attrs[fmt.ATTR_GRID_COUNT]) == 3
        assert file.attrs[fmt.ATTR_INTERFACE_LAYER] == fmt.INTERFACE_LAYER_UPPER
        assert fmt.VOLUME.format(level=1, field="mag") not in file
        assert fmt.PEAK.format(field="mag") not in file
        assert fmt.SURFACE.format(level=0, field="mag") in file
        g = [file[fmt.GRIDS_GROUP.format(grid=n)].attrs for n in range(3)]
        assert [int(a[fmt.ATTR_SOURCE_K_DROPPED]) for a in g] == [0, 1, 1]
        assert [float(a[fmt.ATTR_H_M]) for a in g] == [200.0, 400.0, 800.0]
        # §32.3: the top grid from level 1, the coarser grids keep level 0.
        assert [int(a[fmt.ATTR_VOLUME_FINEST_LEVEL]) for a in g] == [1, 0, 0]
        # §32.4: the lower grid's interface layer is dropped.
        assert tuple(g[1][fmt.ATTR_SHAPE]) == (21, 19, 4)
        assert float(g[1][fmt.ATTR_Z_FIRST_M]) == 1400.0
        assert [float(a[fmt.ATTR_DEPTH_TOP_M]) for a in g] == [0.0, 1000.0, 2600.0]
        assert [float(a[fmt.ATTR_DEPTH_BOTTOM_M]) for a in g] == [
            1000.0,
            2600.0,
            5800.0,
        ]
        assert g[0][fmt.ATTR_SURFACE_ELEVATION] == fmt.GRID_SURFACE_ELEVATION_M
        assert float(g[0][fmt.ATTR_LAYER_FIT_ERROR_M]) < 1.0
        assert tuple(g[2][fmt.ATTR_ORIGIN_M][:2]) == (5600.0, 5600.0)
        # The slab: the top grid's layers down to 600 m at level 0.
        assert int(g[0][fmt.ATTR_LEVEL0_NK]) == 4
        assert (
            file[fmt.GRIDS_VOLUME.format(grid=0, level=0, field="mag")].shape[-1] == 4
        )
        assert file[fmt.GRIDS_PEAK_LEVEL0.format(grid=0, field="mag")].shape == (
            41,
            37,
            4,
        )
        assert file[fmt.GRIDS_MATERIAL_VS_CODE.format(grid=0, level=0)].shape[-1] == 4
        assert fmt.ATTR_LEVEL0_NK not in g[1]
        # One code range for every grid's Vs and the surface.
        ranges = {
            (float(file[path].attrs["min"]), float(file[path].attrs["max"]))
            for path in (
                fmt.MATERIAL_VS_SURFACE_CODE,
                fmt.GRIDS_MATERIAL_VS_CODE.format(grid=1, level=0),
                fmt.GRIDS_MATERIAL_VS_CODE.format(grid=2, level=0),
            )
        }
        assert len(ranges) == 1


def test_store_matches_source_per_grid(
    multi: Path, fake: fake_sw4.FakeAllGridsCase
) -> None:
    """Every grid's level-0 (or slab) codes are the source's |u| within one code."""
    with ViewStore(multi) as view, SsiFile(fake.ssi_path) as ssi:
        for meta in view.grids:
            level = 0
            source = ssi.read_magnitude(
                slice(None), k=slice(meta.position and 1, None), grid=meta.position
            )
            codes = view.codes(
                fmt.GRIDS_VOLUME.format(grid=meta.position, level=level, field="mag"),
                [slice(None)] * 4,
            )
            expected = fmt.compand(
                source[..., : codes.shape[-1]], view.vref, view.vclip, view.decades
            )
            assert np.abs(codes.astype(int) - expected.astype(int)).max() <= 1


def test_depth_tiling(multi: Path) -> None:
    """Every depth maps to exactly one (grid, k), grids in order, intervals touching."""
    with ViewStore(multi) as view:
        grids = view.grids
        for upper, lower in itertools.pairwise(grids):
            assert upper.depth_bottom_m == lower.depth_top_m
        seen = []
        for z in np.arange(-400.0, 6200.0, 25.0):
            grid, k = view.locate_depth(float(z))
            meta = grids[grid]
            assert 0 <= k < meta.shape[2]
            if grid > 0:
                assert z > meta.depth_top_m
            if grid < len(grids) - 1:
                assert z <= meta.depth_bottom_m
            seen.append((grid, k))
        assert seen == sorted(seen)
        assert {g for g, _ in seen} == {0, 1, 2}
        # The interface depth belongs to the upper grid (its kept last layer).
        assert view.locate_depth(1000.0) == (0, 5)
        assert view.locate_depth(1000.5)[0] == 1
        pieces = view.depth_pieces(0.0, 5800.0)
        assert [p[:2] for p in pieces] == [(0, 0), (0, 1), (1, 0), (2, 0)]


def test_mag_mode_and_workers(tmp_path: Path) -> None:
    """A mode=mag file converts with workers; V1 is skipped."""
    case = fake_sw4.write_fake_allgrids_case(tmp_path / "mag", mode="mag", zfp=True)
    out = tmp_path / "mag.svs.h5"
    report = pp.prepare(
        case.input_path,
        case.ssi_path,
        out,
        options=dataclasses.replace(
            OPTIONS, workers=2, pyramid_max_values=1000, quantity_check_tail_s=0.0
        ),
    )
    assert any("mode=mag" in w for w in report.warnings)
    assert validate_store(out) == []
    with h5py.File(out, "r") as file:
        assert '"verdict": "skipped"' in file.attrs[fmt.ATTR_QUANTITY_CHECK]


def test_grids_top_is_single_grid(
    fake: fake_sw4.FakeAllGridsCase, tmp_path: Path
) -> None:
    """--grids top writes the format-2 single-grid layout from the top grid."""
    out = tmp_path / "top.svs.h5"
    pp.prepare(
        fake.input_path,
        fake.ssi_path,
        out,
        options=dataclasses.replace(OPTIONS, grids="top", pyramid_max_values=1000),
    )
    assert validate_store(out) == []
    with h5py.File(out, "r") as file:
        assert int(file.attrs[fmt.ATTR_FORMAT_VERSION]) == 2
        assert "grids" not in file and fmt.ATTR_GRID_COUNT not in file.attrs
        assert fmt.PEAK.format(field="mag") in file


def test_volume_finest_level_rule() -> None:
    """N for the top grid; m levels finer for a grid 2^m coarser, never below 0."""
    assert pp.grid_volume_finest_level(1, 200.0, 200.0) == 1
    assert pp.grid_volume_finest_level(1, 400.0, 200.0) == 0
    assert pp.grid_volume_finest_level(1, 800.0, 200.0) == 0
    assert pp.grid_volume_finest_level(2, 400.0, 200.0) == 1


def _corrupt(
    store: Path, tmp_path: Path, edit: Callable[[h5py.File], None]
) -> list[str]:
    """Validate a copy of `store` changed by `edit(file)`."""
    path = tmp_path / f"bad{len(list(tmp_path.iterdir()))}.svs.h5"
    path.write_bytes(store.read_bytes())
    with h5py.File(path, "r+") as file:
        edit(file)
    return validate_store(path)


def test_validator_multigrid_corruptions(multi: Path, tmp_path: Path) -> None:
    """Missing grid datasets, broken tiling, slab and version are reported."""

    def drop_peak(f: h5py.File) -> None:
        del f[fmt.GRIDS_PEAK.format(grid=1, field="mag")]

    def gap(f: h5py.File) -> None:
        f[fmt.GRIDS_GROUP.format(grid=2)].attrs[fmt.ATTR_DEPTH_TOP_M] = 2700.0

    def slab(f: h5py.File) -> None:
        f[fmt.GRIDS_GROUP.format(grid=0)].attrs[fmt.ATTR_LEVEL0_NK] = 3

    def version(f: h5py.File) -> None:
        f.attrs[fmt.ATTR_FORMAT_VERSION] = 2

    def stray(f: h5py.File) -> None:
        f.create_dataset("/grids/1/extra", data=[1])

    problems = _corrupt(multi, tmp_path, drop_peak)
    assert any("/grids/1/peak/mag is missing" in p for p in problems)
    assert any("depth_top_m" in p for p in _corrupt(multi, tmp_path, gap))
    assert any("level0_nk" in p for p in _corrupt(multi, tmp_path, slab))
    assert any("format_version" in p for p in _corrupt(multi, tmp_path, version))
    assert any(
        "Unexpected dataset /grids/1/extra" in p
        for p in _corrupt(multi, tmp_path, stray)
    )


# --- the level-0 slab on a single grid -------------------------------------------------


@pytest.fixture(scope="module")
def slab_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The default single-grid fake case with the default 3000 m slab."""
    directory = tmp_path_factory.mktemp("slab")
    case = fake_sw4.write_fake_case(directory / "case")
    out = directory / "slab.svs.h5"
    pp.prepare(
        case.input_path,
        case.ssi_path,
        out,
        options=dataclasses.replace(
            OPTIONS, pyramid_max_values=8000, quantity_check_tail_s=1e6
        ),
    )
    return out


def test_single_grid_slab(slab_store: Path, tmp_path: Path) -> None:
    """vol0, Vs codes and the level-0 peak hold the 16 layers down to 3000 m."""
    assert pp.PrepareOptions().slab_depth_m == 3000.0
    assert validate_store(slab_store) == []
    with h5py.File(slab_store, "r") as file:
        assert int(file.attrs[fmt.ATTR_FORMAT_VERSION]) == 2
        assert int(file.attrs[fmt.ATTR_LEVEL0_NK]) == 16
        assert float(file.attrs[fmt.ATTR_SLAB_DEPTH_M]) == 3000.0
        assert file[fmt.VOLUME.format(level=0, field="mag")].shape[1:] == (40, 36, 16)
        assert file[fmt.VOLUME.format(level=1, field="mag")].shape[1:] == (20, 18, 20)
        assert file[fmt.MATERIAL_VS_CODE.format(level=0)].shape == (40, 36, 16)
        assert file[fmt.PEAK_LEVEL0.format(field="mag")].shape == (40, 36, 16)
    with ViewStore(slab_store) as view:
        assert view.level0_layers() == 16
        assert view.k_pieces(0, 20) == [(0, 0, 16), (1, 16, 20)]
        assert view.k_pieces(17, 19) == [(1, 17, 19)]
        top = view.plane_pieces(Axis.Z, 3, slice(0, 2))
        assert [(level, cover) for level, cover, _ in top] == [(0, (3, 4))]
        deep = view.plane_pieces(Axis.Z, 18, slice(0, 2))
        assert [(level, cover) for level, cover, _ in deep] == [(1, (18, 19))]
        assert deep[0][2].shape[0] == 2
        side = view.plane_pieces(Axis.X, 10, slice(0, 1))
        assert [(level, cover) for level, cover, _ in side] == [
            (0, (0, 16)),
            (1, (16, 20)),
        ]

    def wrong(f: h5py.File) -> None:
        f.attrs[fmt.ATTR_LEVEL0_NK] = 12

    assert any("level0_nk" in p for p in _corrupt(slab_store, tmp_path, wrong))


def test_no_slab_is_the_previous_layout(tmp_path: Path) -> None:
    """--slab-depth-m 0 writes no level 0 (the §31 layout)."""
    case = fake_sw4.write_fake_case(tmp_path / "case")
    out = tmp_path / "noslab.svs.h5"
    pp.prepare(
        case.input_path,
        case.ssi_path,
        out,
        options=dataclasses.replace(OPTIONS, pyramid_max_values=8000, slab_depth_m=0.0),
    )
    with h5py.File(out, "r") as file:
        assert fmt.VOLUME.format(level=0, field="mag") not in file
        assert fmt.ATTR_LEVEL0_NK not in file.attrs


# --- real conversions ---------------------------------------------------------------


@needs(FLAT / "out" / "allz.ssi")
def test_convert_real_flat(tmp_path: Path) -> None:
    """The flat three-Cartesian-grid case converts and validates."""
    out = tmp_path / "flat.svs.h5"
    report = convert_real(FLAT, "allz.ssi", out)
    assert validate_store(out) == []
    with ViewStore(out) as view:
        assert [g.h_m for g in view.grids] == [200.0, 200.0, 200.0]
        assert [g.depth_top_m for g in view.grids] == [0.0, 600.0, 1800.0]
    assert report.input_tolerance > 0


@needs(TOPO / "out" / "magz.ssi")
def test_convert_real_topo(tmp_path: Path) -> None:
    """The curvilinear-top case (1:1 onto the Cartesian grid below) converts."""
    out = tmp_path / "topo.svs.h5"
    convert_real(TOPO, "magz.ssi", out, finest_spacing_m=0.0)
    assert validate_store(out) == []
    with ViewStore(out) as view:
        assert [g.h_m for g in view.grids] == [100.0, 100.0, 200.0]
        assert view.grids[0].curvilinear and not view.grids[1].curvilinear
        assert view.grids[0].depth_bottom_m == 1200.0


def test_multigrid_fixture_sidecar() -> None:
    """The checked-in multi-grid fixture decodes to its sidecar's codes."""
    root = Path(__file__).resolve().parents[1] / "testdata" / "stores"
    sidecar = json.loads((root / "fake_v3_multigrid.expected.json").read_text())
    store = root / "fake_v3_multigrid.svs.h5"
    assert validate_store(store) == []
    with ViewStore(store) as view:
        assert len(view.grids) == sidecar["grid_count"] == 3
        for point in sidecar["points"]:
            selection = ([] if point["frame"] is None else [point["frame"]]) + point[
                "index"
            ]
            assert int(view.codes(point["dataset"], selection)) == point["code"]
        for entry in sidecar["depth_to_grid"]:
            assert list(view.locate_depth(entry["z_m"])) == [entry["grid"], entry["k"]]


def test_slab_fixture_sidecar() -> None:
    """The checked-in single-grid slab fixture decodes to its sidecar's codes."""
    root = Path(__file__).resolve().parents[1] / "testdata" / "stores"
    sidecar = json.loads((root / "fake_v2_slab.expected.json").read_text())
    store = root / "fake_v2_slab.svs.h5"
    assert validate_store(store) == []
    with ViewStore(store) as view:
        assert view.slab_nk == sidecar["level0_nk"] == 16
        for point in sidecar["points"]:
            selection = ([] if point["frame"] is None else [point["frame"]]) + point[
                "index"
            ]
            assert int(view.codes(point["dataset"], selection)) == point["code"]


# --- WP-MG3: decimated stacks, deep thin grids (DESIGN.md §33) -------------------


def test_decimation_halo_matches_whole_grid() -> None:
    """Blocks decimated with `block_halo` rows equal the whole grid decimated."""
    rng = np.random.default_rng(3)
    mag = rng.random((2, 37, 9, 11), dtype=np.float32)
    for factor in (1, 2, 4):
        whole, surface = pp.decimated(mag.copy(), factor, k_drop=1)
        step = 8 * factor
        for i0 in range(0, mag.shape[1], step):
            i1 = min(i0 + step, mag.shape[1])
            start, stop = pp.block_halo((i0, i1), factor, mag.shape[1])
            vol, top = pp.decimated(
                mag[:, start:stop].copy(), factor, 1, (i0 - start, i1 - i0)
            )
            s0 = i0 // factor
            np.testing.assert_array_equal(vol, whole[:, s0 : s0 + vol.shape[1]])
            np.testing.assert_array_equal(top, surface[:, s0 : s0 + top.shape[1]])


def test_layer_depths_sum_in_float64() -> None:
    """d(k) of many float32 columns near 9 km is exact (a float32 mean is not)."""
    z = np.full((300, 300, 2), 9016.305, np.float32)
    z[..., 0] = 2153.0207
    np.testing.assert_allclose(pp.layer_depths(z), [2153.0207, 9016.305], atol=1e-3)


DECIMATED_STACK = (
    fake_sw4.GridSpec(100.0, 800.0),
    fake_sw4.GridSpec(200.0, 2400.0),
    fake_sw4.GridSpec(400.0, 5600.0),
)
"""Cartesian 100 / 200 / 400 m grids, all stored at 400 m (factors 4, 2, 1)."""


def test_decimated_stack_tiles_depth_and_agrees_at_interfaces(tmp_path: Path) -> None:
    """Grids decimated to one spacing tile depth with no gap (DESIGN.md §33.2).

    Stored node m of a grid is source node m·f (low-passed around it), so each
    grid's first stored layer is one stored spacing below the upper grid's last,
    the upper grid's last layer is the interface itself, and both grids'
    values at the interface agree.
    """
    case = fake_sw4.write_fake_allgrids_case(
        tmp_path / "dec", stack=DECIMATED_STACK, topography=False
    )
    out = tmp_path / "dec.svs.h5"
    pp.prepare(
        case.input_path,
        case.ssi_path,
        out,
        options=dataclasses.replace(OPTIONS, finest_spacing_m=400.0, slab_depth_m=0.0),
    )
    assert validate_store(out) == []
    with h5py.File(out, "r") as file:
        attrs = [file[fmt.GRIDS_GROUP.format(grid=n)].attrs for n in range(3)]
        assert [list(a[fmt.ATTR_SOURCE_FACTORS]) for a in attrs] == [
            [4, 4, 4],
            [2, 2, 2],
            [1, 1, 1],
        ]
        assert [a[fmt.ATTR_Z_FIRST_M] for a in attrs] == [0.0, 1200.0, 2800.0]
        assert [a[fmt.ATTR_Z_LAST_M] for a in attrs] == [800.0, 2400.0, 5600.0]
        for upper, lower in itertools.pairwise(attrs):
            assert upper[fmt.ATTR_Z_LAST_M] == upper[fmt.ATTR_DEPTH_BOTTOM_M]
            assert lower[fmt.ATTR_Z_FIRST_M] == upper[fmt.ATTR_Z_LAST_M] + 400.0
            assert lower[fmt.ATTR_ORIGIN_M][2] == lower[fmt.ATTR_Z_FIRST_M]
        # Lateral nodes stay on the source lattice: origin = the source origin.
        with SsiFile(case.ssi_path) as ssi:
            for n, grid in enumerate(ssi.grids):
                assert attrs[n][fmt.ATTR_ORIGIN_M][0] == grid.origin_m[0]
    with ViewStore(out) as view, SsiFile(case.ssi_path) as ssi:
        frame = view.frame_max().argmax()
        sources = [
            ssi.read_magnitude(slice(frame, frame + 1), grid=n)[0] for n in range(3)
        ]
        for n, meta in enumerate(view.grids):
            f = round(meta.h_m / ssi.grids[n].h_m)
            expected = pp.decimated(sources[n][None], f, 1 if n else 0)[0][0]
            got = view.volume(int(frame), 0, n)
            codes = fmt.compand(expected, view.vref, view.vclip, view.decades)
            assert (
                np.abs(view.volume_codes(int(frame), 0, n).astype(int) - codes).max()
                <= 1
            )
            assert got.shape == expected.shape
        # Interface agreement: the upper grid's last stored layer against the lower
        # grid's own copy of the interface (which it drops), each decimated by its
        # own factor, at coincident lateral nodes: closer than the layer above.
        for n in range(2):
            g, lower_grid = view.grids[n], ssi.grids[n + 1]
            f1 = round(g.h_m / lower_grid.h_m)
            lower = pp.decimated(sources[n + 1][None], f1)[0][0][..., 0]
            di = round((lower_grid.origin_m[0] - g.origin_m[0]) / g.h_m)
            dj = round((lower_grid.origin_m[1] - g.origin_m[1]) / g.h_m)
            volume = view.volume(int(frame), 0, n)
            ni = min(volume.shape[0] - di, lower.shape[0])
            nj = min(volume.shape[1] - dj, lower.shape[1])

            def code(a: np.ndarray) -> np.ndarray:
                return fmt.compand(a, view.vref, view.vclip, view.decades).astype(int)

            b = code(lower[:ni, :nj])
            last = code(volume[di : di + ni, dj : dj + nj, -1])
            above = code(volume[di : di + ni, dj : dj + nj, -2])
            assert np.median(np.abs(last - b)) <= 4, n
            assert np.abs(last - b).mean() < np.abs(above - b).mean(), n


def test_lower_grid_never_finer_than_the_volume_above(tmp_path: Path) -> None:
    """A thin grid below the top at the top's spacing starts at the top's volume
    level, halving laterally only (DESIGN.md §33.3)."""
    stack = (
        fake_sw4.GridSpec(200.0, 1000.0),
        fake_sw4.GridSpec(200.0, 1600.0),
        fake_sw4.GridSpec(400.0, 3200.0),
    )
    case = fake_sw4.write_fake_allgrids_case(
        tmp_path / "thin", stack=stack, topography=False
    )
    out = tmp_path / "thin.svs.h5"
    pp.prepare(
        case.input_path,
        case.ssi_path,
        out,
        options=dataclasses.replace(OPTIONS, pyramid_max_values=1000, slab_depth_m=0.0),
    )
    assert validate_store(out) == []
    with h5py.File(out, "r") as file:
        g0, g1, g2 = (file[fmt.GRIDS_GROUP.format(grid=n)].attrs for n in range(3))
        assert int(g0[fmt.ATTR_VOLUME_FINEST_LEVEL]) == 1
        assert int(g1[fmt.ATTR_VOLUME_FINEST_LEVEL]) == 1
        assert json.loads(g1[fmt.ATTR_LAYOUT])["factors"][:2] == [[1, 1, 1], [2, 2, 1]]
        assert fmt.GRIDS_VOLUME.format(grid=1, level=0, field="mag") not in file
        assert int(g2[fmt.ATTR_VOLUME_FINEST_LEVEL]) == 0
    # A plain Layout keeps clamping (the top grid's fallback).
    plain = pp.lay.Layout.create("default", (40, 36, 3), volume_finest_level=1)
    assert plain.volume_finest_level == 0
    forced = pp.lay.Layout.create(
        "default", (40, 36, 3), volume_finest_level=1, force_levels=True
    )
    assert forced.factors == ((1, 1, 1), (2, 2, 1)) and forced.volume_finest_level == 1
