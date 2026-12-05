"""Geographic context for a store: towns, stations, coast, lakes and basins.

The bundled national tables in ``data/context/`` (see its README for sources
and licences) are projected into a store's world frame with the store's own
georeference (`Sw4Georef` from its root attributes, which ``prepare`` takes
from the SW4 input file), clipped to its horizontal extent, simplified to
about half a node spacing and written to the ``/context`` group
(`format.CONTEXT`). Basin outlines come only from the vendored NZ velocity
model boundaries (``basins.geojson``).

The group is replaced as a whole: it is built under a temporary name in the
same file and moved into place, so a reader never sees half a group.
"""

import csv
import itertools
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import h5py
import numpy as np
from numpy.typing import NDArray

from sim_vis_3d.geometry import M_PER_KM, Sw4Georef
from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import layout as lay

logger = logging.getLogger(__name__)

DEFAULT_CONTEXT_DIR: Final = Path(__file__).resolve().parents[2] / "data" / "context"
"""The bundled tables, at the repository's ``data/context``."""

LONLAT_CRS: Final = "EPSG:4326"
"""CRS of the bundled tables (longitude, latitude in degrees)."""

TEMPORARY_GROUP: Final = "/context.partial"
"""Where a new context group is built before it replaces `format.CONTEXT`."""

DEFAULT_PLACE_MARGIN_KM: Final = 1.0
"""Places are kept up to this far outside the extent, for labels at the edge."""

LINE_SOURCE_KEYS: Final = {
    "coast": "linz_coast",
    "lake": "linz_lakes",
    "river": "linz_rivers",
    "road": "linz_roads",
}
"""Source key of each bundled ``lines_{kind}.npz`` table."""

BASIN_FILE: Final = "basins.geojson"
"""The vendored NZCVM basin outlines (GeoJSON FeatureCollection, lon/lat)."""

BASIN_SOURCE_KEY: Final = "nzcvm_basins"
"""Source key of the basin outlines."""


# ==========================================================================
# Store frame: extent, projection, surface
# ==========================================================================


@dataclass(frozen=True)
class StoreFrame:
    """What placing context in a store needs from it."""

    georef: Sw4Georef
    origin_m: tuple[float, float]
    """SW4 (x0, y0) of node (0, 0) (m)."""
    shape: tuple[int, int]
    """Level-0 node counts (ni, nj)."""
    h_m: float
    """Level-0 node spacing (m)."""
    surface_elevation_m: NDArray[np.float32] | None = None
    """Free-surface elevation (ni, nj) of a curvilinear run, else None (flat)."""

    @classmethod
    def from_file(cls, file: h5py.File) -> "StoreFrame":
        """Read the frame from an open store.

        Parameters
        ----------
        file : h5py.File
            The store.

        Returns
        -------
        StoreFrame
            Its georeference, extent and surface.
        """
        attrs = file.attrs
        lon, lat = (float(v) for v in attrs[fmt.ATTR_LON_LAT_ORIGIN])
        x0, y0 = (float(v) for v in attrs[fmt.ATTR_ORIGIN_M][:2])
        ni, nj = (int(v) for v in attrs[fmt.ATTR_SHAPE][:2])
        elevation = file.get(fmt.GRID_SURFACE_ELEVATION_M)
        return cls(
            georef=Sw4Georef(
                lon=lon,
                lat=lat,
                azimuth_deg=float(attrs[fmt.ATTR_AZIMUTH_DEG]),
                projection=str(attrs[fmt.ATTR_PROJECTION]),
            ),
            origin_m=(x0, y0),
            shape=(ni, nj),
            h_m=float(attrs[fmt.ATTR_H_M]),
            surface_elevation_m=(
                None if elevation is None else np.asarray(elevation[()], np.float32)
            ),
        )

    @property
    def extent_km(self) -> tuple[float, float, float, float]:
        """World (X min, X max, Y min, Y max) of the level-0 nodes (km)."""
        (x0, y0), (ni, nj), h = self.origin_m, self.shape, self.h_m
        return (
            y0 / M_PER_KM,
            (y0 + (nj - 1) * h) / M_PER_KM,
            x0 / M_PER_KM,
            (x0 + (ni - 1) * h) / M_PER_KM,
        )

    def lonlat_to_km(
        self, lon: NDArray[np.float64], lat: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """World (X, Y) km of longitudes and latitudes, shape (n, 2)."""
        x, y = self.georef.crs_to_sw4(lon, lat, LONLAT_CRS)
        return np.column_stack([y, x]) / M_PER_KM

    def lonlat_box(self, margin_km: float) -> tuple[float, float, float, float]:
        """A lon/lat box (min lon, max lon, min lat, max lat) around the extent."""
        xmin, xmax, ymin, ymax = self.extent_km
        m = margin_km + 2.0
        corners_x = np.array([ymin - m, ymin - m, ymax + m, ymax + m]) * M_PER_KM
        corners_y = np.array([xmin - m, xmax + m, xmin - m, xmax + m]) * M_PER_KM
        lon, lat = self.georef.sw4_to_crs(corners_x, corners_y, LONLAT_CRS)
        return float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())

    def elevation_at(self, xy_km: NDArray[np.float64]) -> NDArray[np.float32]:
        """Surface elevation (m) under world points: bilinear, clamped; 0 if flat."""
        if self.surface_elevation_m is None or len(xy_km) == 0:
            return np.zeros(len(xy_km), np.float32)
        e = self.surface_elevation_m
        fi = (xy_km[:, 1] * M_PER_KM - self.origin_m[0]) / self.h_m
        fj = (xy_km[:, 0] * M_PER_KM - self.origin_m[1]) / self.h_m
        fi = np.clip(fi, 0, e.shape[0] - 1)
        fj = np.clip(fj, 0, e.shape[1] - 1)
        i0 = np.minimum(np.floor(fi).astype(int), e.shape[0] - 2).clip(0)
        j0 = np.minimum(np.floor(fj).astype(int), e.shape[1] - 2).clip(0)
        i1, j1 = np.minimum(i0 + 1, e.shape[0] - 1), np.minimum(j0 + 1, e.shape[1] - 1)
        ti, tj = fi - i0, fj - j0
        value = (
            e[i0, j0] * (1 - ti) * (1 - tj)
            + e[i1, j0] * ti * (1 - tj)
            + e[i0, j1] * (1 - ti) * tj
            + e[i1, j1] * ti * tj
        )
        return value.astype(np.float32)


# ==========================================================================
# Geometry: clipping and simplification
# ==========================================================================

Rect = tuple[float, float, float, float]
"""(X min, X max, Y min, Y max)."""


def clip_polyline(
    xy: NDArray[np.float64], closed: bool, rect: Rect
) -> list[tuple[NDArray[np.float64], bool]]:
    """Clip a polyline or ring to a rectangle (Liang-Barsky per segment).

    Parameters
    ----------
    xy : NDArray[np.float64]
        Vertices (n, 2). A closed ring repeats its first vertex last.
    closed : bool
        Whether `xy` is a closed ring.
    rect : Rect
        The rectangle (X min, X max, Y min, Y max).

    Returns
    -------
    list[tuple[NDArray[np.float64], bool]]
        The visible pieces and whether each is closed: the ring itself if it
        lies wholly inside, else open polylines (a cut ring's pieces are
        joined across its start vertex).
    """
    xy = np.asarray(xy, np.float64)
    if len(xy) < 2:
        return []
    xmin, xmax, ymin, ymax = rect
    inside = (
        (xy[:, 0] >= xmin)
        & (xy[:, 0] <= xmax)
        & (xy[:, 1] >= ymin)
        & (xy[:, 1] <= ymax)
    )
    if inside.all():
        return [(xy, closed)]
    p, d = xy[:-1], np.diff(xy, axis=0)
    t0, t1 = np.zeros(len(d)), np.ones(len(d))
    for pk, qk in (
        (-d[:, 0], p[:, 0] - xmin),
        (d[:, 0], xmax - p[:, 0]),
        (-d[:, 1], p[:, 1] - ymin),
        (d[:, 1], ymax - p[:, 1]),
    ):
        parallel = pk == 0
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(parallel, 0.0, qk / np.where(parallel, 1.0, pk))
        t1 = np.where(parallel & (qk < 0), -1.0, t1)
        t0 = np.where(~parallel & (pk < 0), np.maximum(t0, r), t0)
        t1 = np.where(~parallel & (pk > 0), np.minimum(t1, r), t1)
    visible = t0 <= t1
    if not visible.any():
        return []
    a, b = p + t0[:, None] * d, p + t1[:, None] * d
    # A run of visible segments continues while one ends where the next starts.
    joined = visible[:-1] & visible[1:] & (t1[:-1] == 1.0) & (t0[1:] == 0.0)
    index = np.flatnonzero(visible)
    breaks = np.flatnonzero(~joined[index[:-1]]) + 1 if len(index) > 1 else []
    runs = [list(run) for run in np.split(index, breaks)]
    if (
        closed
        and len(runs) > 1
        and runs[0][0] == 0
        and runs[-1][-1] == len(d) - 1
        and t0[0] == 0.0
        and t1[-1] == 1.0
    ):
        runs = [runs[-1] + runs[0], *runs[1:-1]]
    pieces = []
    for run in runs:
        vertices = np.vstack([a[run[0]][None], b[run]])
        if len(vertices) >= 2 and np.ptp(vertices, axis=0).any():
            pieces.append((vertices, False))
    return pieces


def simplify(xy: NDArray[np.float64], tolerance: float) -> NDArray[np.float64]:
    """Douglas-Peucker simplification, keeping the end vertices.

    Parameters
    ----------
    xy : NDArray[np.float64]
        Vertices (n, 2); a closed ring repeats its first vertex last.
    tolerance : float
        Largest distance a dropped vertex may lie from the simplified line.

    Returns
    -------
    NDArray[np.float64]
        The kept vertices, in order.
    """
    n = len(xy)
    if n < 3 or tolerance <= 0:
        return xy
    keep = np.zeros(n, bool)
    keep[[0, n - 1]] = True
    if np.array_equal(xy[0], xy[-1]):
        # A ring: split at the vertex farthest from its start.
        far = int(np.argmax(np.hypot(*(xy - xy[0]).T)))
        keep[far] = True
        stack = [(0, far), (far, n - 1)]
    else:
        stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        a, b = xy[i], xy[j]
        seg = b - a
        length = float(np.hypot(*seg))
        pts = xy[i + 1 : j] - a
        if length == 0.0:
            dist = np.hypot(pts[:, 0], pts[:, 1])
        else:
            dist = np.abs(seg[0] * pts[:, 1] - seg[1] * pts[:, 0]) / length
        k = int(np.argmax(dist))
        if dist[k] > tolerance:
            m = i + 1 + k
            keep[m] = True
            stack += [(i, m), (m, j)]
    return xy[keep]


# ==========================================================================
# Tables and the context they make
# ==========================================================================


@dataclass
class Places:
    """Labelled points in world km."""

    names: list[str] = field(default_factory=list)
    kind: NDArray[np.uint8] = field(default_factory=lambda: np.zeros(0, np.uint8))
    xy_km: NDArray[np.float64] = field(default_factory=lambda: np.zeros((0, 2)))
    elevation_m: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros(0, np.float32)
    )
    rank: NDArray[np.uint32] = field(default_factory=lambda: np.zeros(0, np.uint32))
    source: NDArray[np.uint8] = field(default_factory=lambda: np.zeros(0, np.uint8))

    def __len__(self) -> int:
        """Number of places."""
        return len(self.names)


@dataclass
class Lines:
    """Features of one line kind in world km."""

    features: list[NDArray[np.float64]] = field(default_factory=list)
    closed: list[bool] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    source: list[int] = field(default_factory=list)

    def add(
        self, xy: NDArray[np.float64], closed: bool, name: str, source: int
    ) -> None:
        """Append one feature."""
        self.features.append(xy)
        self.closed.append(closed)
        self.names.append(name)
        self.source.append(source)

    def __len__(self) -> int:
        """Number of features."""
        return len(self.features)


@dataclass
class Context:
    """Everything the ``/context`` group holds."""

    places: Places
    lines: dict[str, Lines]
    sources: list[dict[str, str]]
    attribution: str
    place_margin_km: float
    tolerance_km: float

    def counts(self) -> dict[str, int]:
        """Places of each kind and features of each line kind."""
        counts = {
            f"{kind}s": int(np.sum(self.places.kind == code))
            for code, kind in enumerate(fmt.CONTEXT_PLACE_KINDS)
        }
        counts |= {kind: len(lines) for kind, lines in self.lines.items()}
        return counts


@dataclass
class _LineTable:
    """A bundled line table, in lon/lat."""

    lonlat: NDArray[np.float64]
    offsets: NDArray[np.int64]
    closed: NDArray[np.bool_]
    names: list[str]


def _load_line_table(path: Path) -> _LineTable:
    """Read a ``lines_{kind}.npz`` table (no pickles)."""
    with np.load(path, allow_pickle=False) as data:
        name_offsets = data["name_offsets"].astype(np.int64)
        blob = data["name_utf8"].tobytes()
        return _LineTable(
            lonlat=data["lonlat_e7"].astype(np.float64) * 1e-7,
            offsets=data["offsets"].astype(np.int64),
            closed=data["closed"].astype(bool),
            names=[
                blob[a:b].decode("utf-8") for a, b in itertools.pairwise(name_offsets)
            ],
        )


def load_basin_table(path: Path) -> _LineTable:
    """Read the basin GeoJSON: every ring of its (Multi)Polygons and lines.

    Polygon rings are closed (holes are rings of their own, as in the line
    tables); LineStrings are open. Each feature's ``name`` names its rings.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    rings: list[NDArray[np.float64]] = []
    closed: list[bool] = []
    names: list[str] = []
    for feature in data["features"]:
        geometry = feature["geometry"]
        kind, coords = geometry["type"], geometry["coordinates"]
        parts = {
            "Polygon": [(r, True) for r in coords],
            "MultiPolygon": [(r, True) for p in coords for r in p],
            "LineString": [(coords, False)],
            "MultiLineString": [(c, False) for c in coords],
        }[kind]
        for ring, is_closed in parts:
            rings.append(np.asarray(ring, np.float64)[:, :2])
            closed.append(is_closed)
            names.append(str(feature.get("properties", {}).get("name", "")))
    counts = [len(r) for r in rings]
    return _LineTable(
        lonlat=np.vstack(rings) if rings else np.zeros((0, 2)),
        offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
        closed=np.asarray(closed, bool),
        names=names,
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Rows of a CSV table."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check_context_dir(context_dir: Path) -> None:
    """Raise FileNotFoundError naming what is missing from a context directory."""
    needed = [
        "sources.json",
        "places.csv",
        "stations.csv",
        *(f"lines_{k}.npz" for k in LINE_SOURCE_KEYS),
        BASIN_FILE,
    ]
    missing = [name for name in needed if not (context_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Context data directory {context_dir} lacks {', '.join(missing)}; "
            "rebuild it with scripts/build_context_data.py (see data/context/README.md)."
        )


def _place_rows(
    frame: StoreFrame, rows: list[dict[str, str]], margin_km: float, box: Rect
) -> tuple[list[dict[str, str]], NDArray[np.float64]]:
    """Rows inside the extent plus margin, and their world positions."""
    lon = np.array([float(r["lon"]) for r in rows])
    lat = np.array([float(r["lat"]) for r in rows])
    near = (lon >= box[0]) & (lon <= box[1]) & (lat >= box[2]) & (lat <= box[3])
    rows = [r for r, n in zip(rows, near, strict=True) if n]
    if not rows:
        return [], np.zeros((0, 2))
    xy = frame.lonlat_to_km(lon[near], lat[near])
    xmin, xmax, ymin, ymax = frame.extent_km
    keep = (
        (xy[:, 0] >= xmin - margin_km)
        & (xy[:, 0] <= xmax + margin_km)
        & (xy[:, 1] >= ymin - margin_km)
        & (xy[:, 1] <= ymax + margin_km)
    )
    return [r for r, k in zip(rows, keep, strict=True) if k], xy[keep]


def _lines_from_table(
    frame: StoreFrame, table: _LineTable, box: Rect, tolerance_km: float, source: int
) -> Lines:
    """Project, clip and simplify a lon/lat line table."""
    lines = Lines()
    xmin, xmax, ymin, ymax = frame.extent_km
    rect = (xmin, xmax, ymin, ymax)
    for n in range(len(table.closed)):
        lonlat = table.lonlat[table.offsets[n] : table.offsets[n + 1]]
        if (
            lonlat[:, 0].max() < box[0]
            or lonlat[:, 0].min() > box[1]
            or lonlat[:, 1].max() < box[2]
            or lonlat[:, 1].min() > box[3]
        ):
            continue
        xy = frame.lonlat_to_km(lonlat[:, 0], lonlat[:, 1])
        for piece, closed in clip_polyline(xy, bool(table.closed[n]), rect):
            piece = simplify(piece, tolerance_km)
            if len(piece) < (4 if closed else 2):
                continue
            lines.add(piece, closed, table.names[n], source)
    return lines


def build_context(
    file: h5py.File,
    context_dir: Path = DEFAULT_CONTEXT_DIR,
    basins: bool = True,
    place_margin_km: float = DEFAULT_PLACE_MARGIN_KM,
    line_kinds: Sequence[str] = fmt.CONTEXT_LINE_KINDS,
) -> Context:
    """Build a store's context from the bundled tables.

    Parameters
    ----------
    file : h5py.File
        The store, open for reading.
    context_dir : Path, optional
        The tables (`DEFAULT_CONTEXT_DIR`).
    basins : bool, optional
        Whether to include the NZCVM basin outlines.
    place_margin_km : float, optional
        Keep places this far outside the extent.
    line_kinds : Sequence[str], optional
        Line kinds to include.

    Returns
    -------
    Context
        The context, in world km.

    Raises
    ------
    FileNotFoundError
        If the tables are missing.
    """
    check_context_dir(context_dir)
    meta = json.loads((context_dir / "sources.json").read_text(encoding="utf-8"))
    sources: list[dict[str, str]] = list(meta["sources"])
    index = {s["key"]: n for n, s in enumerate(sources)}
    frame = StoreFrame.from_file(file)
    tolerance_km = 0.5 * frame.h_m / M_PER_KM
    box = frame.lonlat_box(place_margin_km)

    places = Places()
    for code, (table, source_key, name_key) in enumerate(
        (
            ("places.csv", "osm_places", "name"),
            ("stations.csv", "geonet_stations", "code"),
        )
    ):
        rows, xy = _place_rows(
            frame, _read_csv(context_dir / table), place_margin_km, box
        )
        places.names += [r[name_key] for r in rows]
        places.kind = np.concatenate([places.kind, np.full(len(rows), code, np.uint8)])
        places.xy_km = np.vstack([places.xy_km, xy])
        places.rank = np.concatenate(
            [places.rank, np.arange(len(rows), dtype=np.uint32)]
        )
        places.source = np.concatenate(
            [places.source, np.full(len(rows), index[source_key], np.uint8)]
        )
    places.elevation_m = frame.elevation_at(places.xy_km)

    lines: dict[str, Lines] = {}
    for kind in line_kinds:
        if kind == "basin":
            continue
        table = _load_line_table(context_dir / f"lines_{kind}.npz")
        lines[kind] = _lines_from_table(
            frame, table, box, tolerance_km, index[LINE_SOURCE_KEYS[kind]]
        )
    if "basin" in line_kinds and basins:
        table = load_basin_table(context_dir / BASIN_FILE)
        lines["basin"] = _lines_from_table(
            frame, table, box, tolerance_km, index[BASIN_SOURCE_KEY]
        )
    return Context(
        places=places,
        lines=lines,
        sources=sources,
        attribution=meta["attribution"],
        place_margin_km=place_margin_km,
        tolerance_km=tolerance_km,
    )


# ==========================================================================
# Writing
# ==========================================================================


def _dataset(group: h5py.Group, template: str, data: object, **fields: str) -> None:
    """Write one context dataset relative to `group` with its units."""
    path = template.format(**fields)
    values = np.asarray(data, dtype=np.dtype(fmt.DATASET_DTYPES[template]))
    relative = path.removeprefix(fmt.CONTEXT + "/")
    dataset = group.create_dataset(
        relative, **lay.static_kwargs(values.shape, values.dtype)
    )
    if values.size:
        dataset[...] = values
    dataset.attrs[fmt.ATTR_UNITS] = fmt.DATASET_UNITS[template]


def _strings(names: Sequence[str]) -> tuple[NDArray[np.uint8], NDArray[np.uint32]]:
    """UTF-8 blob and offsets of a list of names."""
    encoded = [n.encode("utf-8") for n in names]
    offsets = np.concatenate([[0], np.cumsum([len(e) for e in encoded])])
    return np.frombuffer(b"".join(encoded), np.uint8), offsets.astype(np.uint32)


def _write_group(group: h5py.Group, context: Context) -> None:
    """Fill a fresh group with `context`."""
    group.attrs[fmt.ATTR_CONTEXT_SOURCES] = json.dumps({"sources": context.sources})
    group.attrs[fmt.ATTR_CONTEXT_ATTRIBUTION] = context.attribution
    group.attrs[fmt.ATTR_CONTEXT_PLACE_MARGIN_KM] = float(context.place_margin_km)
    group.attrs[fmt.ATTR_CONTEXT_TOLERANCE_KM] = float(context.tolerance_km)
    p = context.places
    blob, offsets = _strings(p.names)
    _dataset(group, fmt.PLACE_XY_KM, np.asarray(p.xy_km).reshape(-1, 2))
    _dataset(group, fmt.PLACE_ELEVATION_M, p.elevation_m)
    _dataset(group, fmt.PLACE_KIND, p.kind)
    _dataset(group, fmt.PLACE_RANK, p.rank)
    _dataset(group, fmt.PLACE_SOURCE, p.source)
    _dataset(group, fmt.PLACE_NAME_OFFSETS, offsets)
    _dataset(group, fmt.PLACE_NAME_UTF8, blob)
    group.require_group("lines")
    for kind, lines in context.lines.items():
        if kind not in fmt.CONTEXT_LINE_KINDS:
            raise ValueError(f"Unknown context line kind {kind!r}.")
        counts = [len(f) for f in lines.features]
        vertices = np.vstack(lines.features) if lines.features else np.zeros((0, 2))
        blob, name_offsets = _strings(lines.names)
        _dataset(group, fmt.LINE_VERTICES_KM, vertices, line_kind=kind)
        _dataset(
            group,
            fmt.LINE_OFFSETS,
            np.concatenate([[0], np.cumsum(counts)]),
            line_kind=kind,
        )
        _dataset(
            group, fmt.LINE_CLOSED, np.asarray(lines.closed, np.uint8), line_kind=kind
        )
        _dataset(
            group, fmt.LINE_SOURCE, np.asarray(lines.source, np.uint8), line_kind=kind
        )
        _dataset(group, fmt.LINE_NAME_OFFSETS, name_offsets, line_kind=kind)
        _dataset(group, fmt.LINE_NAME_UTF8, blob, line_kind=kind)


def write_context(file: h5py.File, context: Context) -> None:
    """Replace a store's ``/context`` group with `context`, all or nothing.

    The new group is built under `TEMPORARY_GROUP` (a leftover from an
    interrupted run is removed first) and only then moved over the old one.

    Parameters
    ----------
    file : h5py.File
        The store, open for writing.
    context : Context
        The context to write.
    """
    if TEMPORARY_GROUP in file:
        del file[TEMPORARY_GROUP]
    _write_group(file.create_group(TEMPORARY_GROUP), context)
    file.flush()
    if fmt.CONTEXT in file:
        del file[fmt.CONTEXT]
    file.move(TEMPORARY_GROUP, fmt.CONTEXT)
    file.flush()


def remove_context(file: h5py.File) -> bool:
    """Delete a store's ``/context`` group; return whether it had one."""
    if TEMPORARY_GROUP in file:
        del file[TEMPORARY_GROUP]
    if fmt.CONTEXT in file:
        del file[fmt.CONTEXT]
        return True
    return False


def add_context(
    store: Path,
    context_dir: Path = DEFAULT_CONTEXT_DIR,
    basins: bool = True,
    place_margin_km: float = DEFAULT_PLACE_MARGIN_KM,
) -> dict[str, int]:
    """Add or refresh the context of an existing store in place.

    Parameters
    ----------
    store : Path
        The ``*.svs.h5`` store.
    context_dir : Path, optional
        The tables.
    basins : bool, optional
        Whether to include the NZCVM basin outlines.
    place_margin_km : float, optional
        Keep places this far outside the extent.

    Returns
    -------
    dict[str, int]
        `Context.counts` of what was written.
    """
    with h5py.File(store, "r") as file:
        context = build_context(file, context_dir, basins, place_margin_km)
    with h5py.File(store, "r+") as file:
        write_context(file, context)
    return context.counts()


@dataclass
class StoredContext:
    """A ``/context`` group read back (for ``info``, tests and pictures)."""

    places: Places
    lines: dict[str, Lines]
    sources: list[dict[str, str]]
    attribution: str


def _names(blob: NDArray[np.uint8], offsets: NDArray) -> list[str]:
    """Decode a UTF-8 blob and offsets."""
    data = blob.tobytes()
    o = offsets.astype(np.int64)
    return [data[a:b].decode("utf-8") for a, b in itertools.pairwise(o)]


def read_context(file: h5py.File) -> StoredContext | None:
    """Read a store's ``/context`` group, or None if it has none."""
    if fmt.CONTEXT not in file:
        return None
    group = file[fmt.CONTEXT]
    places = Places(
        names=_names(file[fmt.PLACE_NAME_UTF8][()], file[fmt.PLACE_NAME_OFFSETS][()]),
        kind=file[fmt.PLACE_KIND][()],
        xy_km=file[fmt.PLACE_XY_KM][()].astype(np.float64),
        elevation_m=file[fmt.PLACE_ELEVATION_M][()],
        rank=file[fmt.PLACE_RANK][()],
        source=file[fmt.PLACE_SOURCE][()],
    )
    lines = {}
    for kind in fmt.CONTEXT_LINE_KINDS:
        if fmt.LINE_OFFSETS.format(line_kind=kind) not in file:
            continue
        f = {
            k: file[t.format(line_kind=kind)][()]
            for k, t in (
                ("v", fmt.LINE_VERTICES_KM),
                ("o", fmt.LINE_OFFSETS),
                ("c", fmt.LINE_CLOSED),
                ("s", fmt.LINE_SOURCE),
                ("no", fmt.LINE_NAME_OFFSETS),
                ("nb", fmt.LINE_NAME_UTF8),
            )
        }
        o = f["o"].astype(np.int64)
        lines[kind] = Lines(
            features=[f["v"][a:b].astype(np.float64) for a, b in itertools.pairwise(o)],
            closed=[bool(c) for c in f["c"]],
            names=_names(f["nb"], f["no"]),
            source=[int(s) for s in f["s"]],
        )
    return StoredContext(
        places=places,
        lines=lines,
        sources=json.loads(group.attrs[fmt.ATTR_CONTEXT_SOURCES])["sources"],
        attribution=str(group.attrs[fmt.ATTR_CONTEXT_ATTRIBUTION]),
    )
