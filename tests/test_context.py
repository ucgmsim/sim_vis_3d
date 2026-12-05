"""Geographic context: projection, clipping, outlines, the store group, the CLI."""

import csv
import json
import shutil
from collections.abc import Callable
from pathlib import Path

import fake_sw4
import h5py
import numpy as np
import pytest
from typer.testing import CliRunner

from sim_vis_3d import context as ctx
from sim_vis_3d.cli import app
from sim_vis_3d.geometry import Sw4Georef
from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import prepare as pp
from sim_vis_3d.store import schema

RCH_GRID = {
    "proj": "tmerc",
    "ellps": "GRS80",
    "lon_p": "173.0",
    "lat_p": "0.0",
    "scale": "0.9996",
    "az": "38.56092566384281",
    "lon": "167.782003965886",
    "lat": "-44.602437579415",
}
"""``sw4_case/rch/run.in``'s grid command (the georeference prepare stores)."""

LOCAL_GRID = RCH_GRID | {
    "az": "359.76569985",
    "lon": "172.38546185",
    "lat": "-43.75865283",
}
"""``sw4_case/sw4_case.in``'s grid command."""


def _frame(
    grid: dict[str, str], origin_m: float, shape: tuple[int, int]
) -> ctx.StoreFrame:
    """A store frame as the real stores have it (200 m spacing)."""
    return ctx.StoreFrame(
        georef=Sw4Georef.from_grid_command(grid),
        origin_m=(origin_m, origin_m),
        shape=shape,
        h_m=200.0,
    )


RCH = _frame(RCH_GRID, 12000.0, (401, 451))
LOCAL = _frame(LOCAL_GRID, 6000.0, (161, 161))


def _inside(frame: ctx.StoreFrame, xy: np.ndarray) -> bool:
    """Whether a world point lies inside the frame's extent."""
    xmin, xmax, ymin, ymax = frame.extent_km
    return bool(xmin <= xy[0] <= xmax and ymin <= xy[1] <= ymax)


# ==========================================================================
# Projection
# ==========================================================================


@pytest.mark.parametrize(
    ("frame", "lon", "lat", "expected_km", "inside"),
    [
        # Wanaka township, on the south shore of Lake Wanaka.
        (RCH, 169.13646, -44.69417, (87.08, 64.05), True),
        # Glenorchy, at the head of Lake Wakatipu, near the south edge.
        (RCH, 168.38520, -44.84975, (54.00, 11.60), False),
        # Queenstown lies ~1 km south of the RCH grid's south edge (Y = 12 km).
        (RCH, 168.66100, -45.03219, (83.78, 10.95), False),
        # Christchurch cathedral, in the middle of the local grid.
        (LOCAL, 172.63700, -43.53100, (20.25, 25.33), True),
    ],
)
def test_known_places_land_where_expected(
    frame: ctx.StoreFrame,
    lon: float,
    lat: float,
    expected_km: tuple[float, float],
    inside: bool,
) -> None:
    """Known towns project to the world km positions read off the maps."""
    xy = frame.lonlat_to_km(np.array([lon]), np.array([lat]))[0]
    np.testing.assert_allclose(xy, expected_km, atol=0.02)
    assert _inside(frame, xy) == inside


def test_projection_round_trip() -> None:
    """lon/lat -> world km -> lon/lat returns the input to well below a metre."""
    lon = np.array([169.13646, 168.661, 168.3852, 169.2315])
    lat = np.array([-44.69417, -45.03219, -44.84975, -44.2325])
    xy = RCH.lonlat_to_km(lon, lat)
    back_lon, back_lat = RCH.georef.sw4_to_crs(
        xy[:, 1] * 1000.0, xy[:, 0] * 1000.0, ctx.LONLAT_CRS
    )
    np.testing.assert_allclose(back_lon, lon, atol=1e-8)
    np.testing.assert_allclose(back_lat, lat, atol=1e-8)


def test_elevation_sampling_is_bilinear_and_clamped() -> None:
    """Points sample the surface bilinearly and clamp outside the grid."""
    elevation = np.add.outer(np.arange(4.0), 10 * np.arange(5.0)).astype(np.float32)
    frame = ctx.StoreFrame(RCH.georef, (0.0, 0.0), (4, 5), 1000.0, elevation)
    xy = np.array([[0.5, 0.5], [2.0, 1.0], [-3.0, 9.0]])  # (X = j km, Y = i km)
    np.testing.assert_allclose(frame.elevation_at(xy), [5.5, 21.0, 3.0])
    flat = ctx.StoreFrame(RCH.georef, (0.0, 0.0), (4, 5), 1000.0)
    np.testing.assert_array_equal(flat.elevation_at(xy), 0.0)


# ==========================================================================
# Clipping, simplification and outlines
# ==========================================================================

RECT = (0.0, 10.0, 0.0, 10.0)


def test_clip_open_line_through_rectangle() -> None:
    """A line crossing the rectangle keeps the part inside, cut at the edges."""
    pieces = ctx.clip_polyline(
        np.array([[-5.0, 5.0], [5.0, 5.0], [15.0, 5.0]]), False, RECT
    )
    assert len(pieces) == 1
    xy, closed = pieces[0]
    assert not closed
    np.testing.assert_allclose(xy, [[0, 5], [5, 5], [10, 5]])


def test_clip_line_leaving_and_returning() -> None:
    """A line that leaves and comes back gives two pieces."""
    line = np.array([[2.0, 2.0], [2.0, 15.0], [8.0, 15.0], [8.0, 2.0]])
    pieces = ctx.clip_polyline(line, False, RECT)
    assert [len(p) for p, _ in pieces] == [2, 2]
    np.testing.assert_allclose(pieces[0][0], [[2, 2], [2, 10]])
    np.testing.assert_allclose(pieces[1][0], [[8, 10], [8, 2]])


def test_ring_inside_stays_closed() -> None:
    """A ring wholly inside is kept as one closed feature."""
    ring = np.array([[2.0, 2.0], [8.0, 2.0], [8.0, 8.0], [2.0, 8.0], [2.0, 2.0]])
    pieces = ctx.clip_polyline(ring, True, RECT)
    assert len(pieces) == 1
    assert pieces[0][1]
    np.testing.assert_array_equal(pieces[0][0], ring)


def test_ring_cut_by_edge_is_one_open_piece_across_its_start() -> None:
    """A ring crossing one edge opens into one piece, joined across vertex 0."""
    ring = np.array([[5.0, 5.0], [15.0, 5.0], [15.0, 8.0], [5.0, 8.0], [5.0, 5.0]])
    pieces = ctx.clip_polyline(ring, True, RECT)
    assert len(pieces) == 1
    xy, closed = pieces[0]
    assert not closed
    np.testing.assert_allclose(xy, [[10, 8], [5, 8], [5, 5], [10, 5]])


def test_ring_outside_vanishes() -> None:
    """A ring outside the rectangle (even around it) draws nothing."""
    ring = np.array([[20.0, 20.0], [30.0, 20.0], [30.0, 30.0], [20.0, 20.0]])
    assert ctx.clip_polyline(ring, True, RECT) == []
    around = np.array(
        [[-5.0, -5.0], [15.0, -5.0], [15.0, 15.0], [-5.0, 15.0], [-5.0, -5.0]]
    )
    assert ctx.clip_polyline(around, True, RECT) == []


def test_simplify_keeps_ends_and_rings() -> None:
    """Douglas-Peucker drops near-collinear vertices and keeps rings closed."""
    x = np.linspace(0, 10, 101)
    line = np.column_stack([x, 0.01 * np.sin(x)])
    out = ctx.simplify(line, 0.05)
    assert len(out) == 2
    np.testing.assert_array_equal(out[[0, -1]], line[[0, -1]])
    t = np.linspace(0, 2 * np.pi, 200)
    ring = np.column_stack([np.cos(t), np.sin(t)])
    ring[-1] = ring[0]
    out = ctx.simplify(ring, 0.01)
    assert 8 < len(out) < 200
    np.testing.assert_array_equal(out[0], out[-1])


# ==========================================================================
# The store group
# ==========================================================================


def _write_tables(directory: Path, frame: ctx.StoreFrame) -> None:
    """Tiny context tables around a store's extent, in lon/lat."""
    shutil.copy(ctx.DEFAULT_CONTEXT_DIR / "sources.json", directory / "sources.json")
    xmin, xmax, ymin, ymax = frame.extent_km
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    w, h = xmax - xmin, ymax - ymin

    def lonlat(xy_km: np.ndarray) -> np.ndarray:
        lon, lat = frame.georef.sw4_to_crs(
            xy_km[:, 1] * 1000, xy_km[:, 0] * 1000, ctx.LONLAT_CRS
        )
        return np.column_stack([lon, lat])

    towns = {
        "Middle": (cx, cy),
        "Ōtautahi": (cx + 0.2 * w, cy),
        "Far": (cx + 3 * w, cy),
    }
    with (directory / "places.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "place", "lon", "lat", "population"])
        for name, xy in towns.items():
            lon, lat = lonlat(np.array([xy]))[0]
            writer.writerow([name, "town", lon, lat, 100])
    with (directory / "stations.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["network", "code", "lon", "lat", "start"])
        lon, lat = lonlat(np.array([[cx - 0.1 * w, cy - 0.1 * h]]))[0]
        writer.writerow(["NZ", "STA1", lon, lat, "2000-01-01"])
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], float)
    features = {
        "coast": [(np.array([[xmin - 5, cy], [xmax + 5, cy + 0.1 * h]]), False, "")],
        "lake": [(square * 0.1 * w + [cx, cy], True, "Lake Test")],
        "river": [],
        "road": [],
    }
    for kind, items in features.items():
        pieces = [np.round(lonlat(xy) * 1e7).astype(np.int32) for xy, _, _ in items]
        names = [n.encode() for _, _, n in items]
        np.savez_compressed(
            directory / f"lines_{kind}.npz",
            lonlat_e7=np.concatenate(pieces) if pieces else np.zeros((0, 2), np.int32),
            offsets=np.concatenate([[0], np.cumsum([len(p) for p in pieces])]).astype(
                np.uint32
            ),
            closed=np.array([c for _, c, _ in items], np.uint8),
            name_utf8=np.frombuffer(b"".join(names), np.uint8),
            name_offsets=np.concatenate(
                [[0], np.cumsum([len(n) for n in names])]
            ).astype(np.uint32),
        )
    basin = lonlat(square * [0.6 * w, 0.2 * h] + [cx, cy]).tolist()
    collection = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "Testbasin"},
                "geometry": {"type": "Polygon", "coordinates": [basin]},
            }
        ],
    }
    (directory / ctx.BASIN_FILE).write_text(json.dumps(collection), encoding="utf-8")


@pytest.fixture(scope="module")
def stores(
    make_fake_case: Callable[..., fake_sw4.FakeCase],
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Path]:
    """A flat and a curvilinear store, and context tables around them."""
    root = tmp_path_factory.mktemp("context")
    options = pp.PrepareOptions(
        workers=1, quantity_check_tail_s=0.0, pyramid_max_values=8000
    )
    out = {"flat": root / "flat.svs.h5", "topo": root / "topo.svs.h5"}
    for name, case in (
        ("flat", make_fake_case()),
        ("topo", make_fake_case(topography=True)),
    ):
        pp.prepare(case.input_path, case.ssi_path, out[name], options=options)
    tables = root / "tables"
    tables.mkdir()
    with h5py.File(out["flat"], "r") as file:
        _write_tables(tables, ctx.StoreFrame.from_file(file))
    return out | {"tables": tables}


def _copy(stores: dict[str, Path], name: str, tmp_path: Path) -> Path:
    """A writable copy of one of the stores."""
    path = tmp_path / f"{name}.svs.h5"
    shutil.copy(stores[name], path)
    return path


@pytest.mark.parametrize("name", ["flat", "topo"])
def test_add_context_validates_and_reads_back(
    stores: dict[str, Path], name: str, tmp_path: Path
) -> None:
    """A store with /context validates; the group holds the clipped tables."""
    path = _copy(stores, name, tmp_path)
    assert schema.validate_store(path) == []  # without context
    counts = ctx.add_context(path, stores["tables"])
    assert counts == {
        "towns": 2,
        "stations": 1,
        "coast": 1,
        "lake": 1,
        "river": 0,
        "road": 0,
        "basin": 2,
    }
    assert schema.validate_store(path) == []
    with h5py.File(path, "r") as file:
        frame = ctx.StoreFrame.from_file(file)
        stored = ctx.read_context(file)
        assert stored is not None
        assert file[fmt.PLACE_NAME_UTF8].dtype == np.uint8
        assert ctx.TEMPORARY_GROUP not in file
    assert stored.places.names == ["Middle", "Ōtautahi", "STA1"]
    assert stored.places.kind.tolist() == [0, 0, 1]
    assert stored.places.rank.tolist() == [0, 1, 0]
    xmin, xmax, ymin, ymax = frame.extent_km
    np.testing.assert_allclose(
        stored.places.xy_km[0], [(xmin + xmax) / 2, (ymin + ymax) / 2], atol=1e-4
    )
    expected = frame.elevation_at(stored.places.xy_km)
    np.testing.assert_allclose(stored.places.elevation_m, expected, atol=1e-3)
    assert (np.abs(stored.places.elevation_m) > 0).all() == (name == "topo")
    lake = stored.lines["lake"]
    assert lake.closed == [True] and lake.names == ["Lake Test"]
    basin = stored.lines["basin"]
    assert basin.closed == [False, False]  # the wide basin is cut by both sides
    assert basin.names == ["Testbasin", "Testbasin"]
    keys = [stored.sources[s]["key"] for s in basin.source]
    assert keys == ["nzcvm_basins", "nzcvm_basins"]
    for xy in (*basin.features, *stored.lines["coast"].features):
        assert xy[:, 0].min() >= xmin - 1e-6 and xy[:, 0].max() <= xmax + 1e-6


def test_refresh_without_basins(stores: dict[str, Path], tmp_path: Path) -> None:
    """A refresh with ``basins=False`` replaces the group, without basins."""
    path = _copy(stores, "flat", tmp_path)
    ctx.add_context(path, stores["tables"])
    ctx.add_context(path, stores["tables"], basins=False)
    assert schema.validate_store(path) == []
    with h5py.File(path, "r") as file:
        stored = ctx.read_context(file)
    assert stored is not None and "basin" not in stored.lines
    with h5py.File(path, "r+") as file:
        assert ctx.remove_context(file) is True
        assert ctx.remove_context(file) is False
    assert schema.validate_store(path) == []


def test_interrupted_write_leaves_old_group(
    stores: dict[str, Path], tmp_path: Path
) -> None:
    """A failure while building the new group keeps the old one intact."""
    path = _copy(stores, "flat", tmp_path)
    ctx.add_context(path, stores["tables"])
    with h5py.File(path, "r") as file:
        before = ctx.read_context(file)
        context = ctx.build_context(file, stores["tables"])
    assert before is not None
    context.lines["bogus"] = ctx.Lines()
    with h5py.File(path, "r+") as file, pytest.raises(ValueError, match="bogus"):
        ctx.write_context(file, context)
    with h5py.File(path, "r+") as file:
        after = ctx.read_context(file)
        assert after is not None and after.places.names == before.places.names
        # The next write cleans up the partial group.
        del context.lines["bogus"]
        ctx.write_context(file, context)
        assert ctx.TEMPORARY_GROUP not in file
    assert schema.validate_store(path) == []


def test_validator_catches_bad_context(stores: dict[str, Path], tmp_path: Path) -> None:
    """Broken offsets, kinds and partial line kinds are reported."""
    path = _copy(stores, "flat", tmp_path)
    ctx.add_context(path, stores["tables"])
    with h5py.File(path, "r+") as file:
        offsets = file[fmt.PLACE_NAME_OFFSETS]
        offsets[-1] = offsets[-1] + 1
        file[fmt.PLACE_KIND][0] = 7
        del file[fmt.LINE_NAME_UTF8.format(line_kind="lake")]
    problems = "\n".join(schema.validate_store(path))
    assert "context_offsets" in problems
    assert "context_codes" in problems
    assert "lacks" in problems


def test_missing_tables_raise(tmp_path: Path) -> None:
    """An empty context directory names what is missing."""
    with pytest.raises(FileNotFoundError, match="places.csv"):
        ctx.check_context_dir(tmp_path)


def test_cli_context_command(stores: dict[str, Path], tmp_path: Path) -> None:
    """``sim-vis-3d context`` adds the group; ``info`` reports it; --remove drops it."""
    path = _copy(stores, "topo", tmp_path)
    runner = CliRunner()
    result = runner.invoke(
        app, ["context", str(path), "--context-dir", str(stores["tables"])]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["context"]["towns"] == 2
    result = runner.invoke(app, ["info", str(path), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["context"]["counts"]["stations"] == 1
    result = runner.invoke(
        app,
        ["context", str(path), "--context-dir", str(stores["tables"]), "--no-basins"],
    )
    assert result.exit_code == 0, result.output
    assert "basin" not in json.loads(result.output)["context"]
    result = runner.invoke(app, ["context", str(path), "--remove"])
    assert result.exit_code == 0
    with h5py.File(path, "r") as file:
        assert fmt.CONTEXT not in file


def test_bundled_tables_cover_the_real_cases() -> None:
    """The bundled tables have the small towns and the basins the cases need."""
    ctx.check_context_dir(ctx.DEFAULT_CONTEXT_DIR)
    with (ctx.DEFAULT_CONTEXT_DIR / "places.csv").open(encoding="utf-8") as handle:
        names = {row["name"] for row in csv.DictReader(handle)}
    assert {"Makarora", "Glenorchy", "Wānaka", "Queenstown", "Lyttelton"} <= names
    table = ctx.load_basin_table(ctx.DEFAULT_CONTEXT_DIR / ctx.BASIN_FILE)
    assert {"Wanaka", "Wakatipu", "Canterbury"} <= set(table.names)
