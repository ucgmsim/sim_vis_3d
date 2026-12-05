#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy>=2", "pyproj>=3.7", "shapely>=2", "pyyaml>=6"]
# ///
"""Build the bundled geographic context tables in ``data/context/``.

Run once by a maintainer (not at prepare time); see ``data/context/README.md``
for the sources, licences and retrieval dates. Downloads go to
``.scratch/context-cache/raw/`` and are parsed as data, never executed::

    scripts/build_context_data.py --fetch \\
        --shake-movie ~/src/shake_movie/shake_movie \\
        --coast-gmt ~/.cache/shake_movie/NZ.gmt \\
        --nzcvm-data ~/src/nzcvm_data \\
        --model-version ~/src/velocity_modelling/velocity_modelling/model_versions/2p09.yaml

Line tables are ``lines_{kind}.npz`` (load with ``allow_pickle=False``):
``lonlat_e7`` (P, 2) int32, degrees x 1e7; ``offsets`` (n + 1,) uint32;
``closed`` (n,) uint8; ``name_utf8`` uint8 and ``name_offsets`` (n + 1,)
uint32. Basin outlines are ``basins.geojson``: a FeatureCollection, one named
ring per feature (Polygon, or LineString if open) in lon/lat, with the NZCVM
source, commit and licence in its top-level ``properties``. Place tables are
CSV.
"""

import argparse
import csv
import gzip
import io
import json
import re
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import shapely
import yaml
from pyproj import Transformer

NZTM = "EPSG:2193"
USER_AGENT = "sim-vis-3d-context-fetch/0.1"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OVERPASS_QUERY = (
    '[out:csv(::lat,::lon,name,place,population;true;"\\t")][timeout:120];'
    'area["ISO3166-1"="NZ"][admin_level=2]->.nz;'
    'node[place~"^(city|town|village|hamlet)$"](area.nz);out;'
)
GEONET_URL = (
    "https://service.geonet.org.nz/fdsnws/station/1/query?level=station&format=text"
)
SIMPLIFY_M = {"coast": 40.0, "lake": 20.0, "river": 30.0, "road": 20.0, "basin": 25.0}
"""Douglas-Peucker tolerance (m, NZTM) of each bundled line table."""
CLASS_POPULATION = {"city": 50000, "town": 2000, "village": 200, "hamlet": 20}
"""Population assumed for ranking a place without a population tag."""


def _fetch(url: str, path: Path, data: bytes | None = None) -> None:
    """Download `url` to `path` with a generic User-Agent."""
    request = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response:
        path.write_bytes(response.read())


def build_places(raw: Path, out: Path) -> int:
    """OSM places (TSV) to ``places.csv``: name, place, lon, lat, population."""
    rows = []
    with (raw / "osm_places.tsv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            name, place = row["name"].strip(), row["place"].strip()
            if not name or place not in CLASS_POPULATION:
                continue
            digits = re.sub(r"[^0-9]", "", row["population"] or "")
            population = int(digits) if digits else -1
            rows.append(
                (name, place, float(row["@lon"]), float(row["@lat"]), population)
            )
    rows.sort(key=lambda r: (-(r[4] if r[4] >= 0 else CLASS_POPULATION[r[1]]), r[0]))
    with (out / "places.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "place", "lon", "lat", "population"])
        for name, place, lon, lat, population in rows:
            writer.writerow([name, place, f"{lon:.6f}", f"{lat:.6f}", population])
    return len(rows)


def build_stations(raw: Path, out: Path, today: str) -> int:
    """GeoNet FDSN text to ``stations.csv``: open NZ and IU stations."""
    rows = []
    for line in (raw / "geonet_stations.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 8 or parts[0] not in ("NZ", "IU"):
            continue
        if parts[7] and parts[7][:10] < today:
            continue
        rows.append(
            (parts[0], parts[1], float(parts[3]), float(parts[2]), parts[6][:10])
        )
    rows.sort(key=lambda r: (r[4], r[1]))
    with (out / "stations.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["network", "code", "lon", "lat", "start"])
        for network, code, lon, lat, start in rows:
            writer.writerow([network, code, f"{lon:.6f}", f"{lat:.6f}", start])
    return len(rows)


def _rings(geometry: shapely.Geometry) -> list[tuple[np.ndarray, bool]]:
    """Every ring or line of a geometry, as (NZTM coordinates, closed)."""
    out: list[tuple[np.ndarray, bool]] = []
    for part in shapely.get_parts(geometry):
        if isinstance(part, shapely.Polygon):
            for ring in [part.exterior, *part.interiors]:
                out.append((np.asarray(ring.coords)[:, :2], True))
        elif isinstance(part, shapely.LineString):
            xy = np.asarray(part.coords)[:, :2]
            out.append((xy, bool(len(xy) > 3 and np.all(xy[0] == xy[-1]))))
        elif isinstance(part, shapely.GeometryCollection | shapely.MultiPolygon):
            out += _rings(part)
    return out


def _write_lines(
    out: Path, kind: str, features: list[tuple[np.ndarray, bool, str]]
) -> int:
    """Simplify NZTM features and write ``lines_{kind}.npz`` in lon/lat."""
    to_ll = Transformer.from_crs(NZTM, "EPSG:4326", always_xy=True)
    tolerance = SIMPLIFY_M[kind]
    pieces, closed, names = [], [], []
    for xy, is_closed, name in features:
        line = shapely.LineString(xy).simplify(tolerance, preserve_topology=False)
        coords = np.asarray(line.coords)[:, :2]
        if len(coords) < (4 if is_closed else 2):
            continue
        lon, lat = to_ll.transform(coords[:, 0], coords[:, 1])
        pieces.append(np.round(np.column_stack([lon, lat]) * 1e7).astype(np.int32))
        closed.append(is_closed)
        names.append(name.encode("utf-8"))
    counts = [len(p) for p in pieces]
    name_counts = [len(n) for n in names]
    np.savez_compressed(
        out / f"lines_{kind}.npz",
        lonlat_e7=np.concatenate(pieces) if pieces else np.zeros((0, 2), np.int32),
        offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.uint32),
        closed=np.asarray(closed, np.uint8),
        name_utf8=np.frombuffer(b"".join(names), np.uint8),
        name_offsets=np.concatenate([[0], np.cumsum(name_counts)]).astype(np.uint32),
    )
    return len(pieces)


def _wkb_features(path: Path, name: str = "") -> list[tuple[np.ndarray, bool, str]]:
    """Rings of a gzipped NZTM WKB file (shake_movie's vendored layers)."""
    geometry = shapely.from_wkb(gzip.decompress(path.read_bytes()))
    return [(xy, c, name) for xy, c in _rings(geometry)]


def _gmt_features(path: Path) -> list[tuple[np.ndarray, bool, str]]:
    """Closed lon/lat rings of a GMT multi-segment file, in NZTM."""
    to_nztm = Transformer.from_crs("EPSG:4326", NZTM, always_xy=True)
    features, ring = [], []
    for line in [*path.read_text().splitlines(), ">"]:
        if line.startswith("#"):
            continue
        if line.startswith(">"):
            if len(ring) >= 4:
                lon, lat = np.asarray(ring).T
                xy = np.column_stack(to_nztm.transform(lon, lat))
                if not np.all(xy[0] == xy[-1]):
                    xy = np.vstack([xy, xy[:1]])
                features.append((xy, True, ""))
            ring = []
        elif line.strip():
            ring.append([float(v) for v in line.split()[:2]])
    return features


def _basin_features(
    nzcvm: Path, model_version: Path
) -> list[tuple[np.ndarray, bool, str]]:
    """Outlines of the basins of an NZCVM model version, in NZTM."""
    to_nztm = Transformer.from_crs("EPSG:4326", NZTM, always_xy=True)
    basins = yaml.safe_load(model_version.read_text())["basins"]
    registry = {
        entry["name"]: entry
        for entry in yaml.safe_load((nzcvm / "nzcvm_registry.yaml").read_text())[
            "basin"
        ]
    }
    features = []
    for basin in basins:
        display = re.sub(r"_v\d+p\d+$", "", basin)
        for boundary in registry[basin].get("boundaries", []):
            data = json.loads((nzcvm / boundary).read_text())
            for feature in data["features"]:
                geometry = shapely.geometry.shape(feature["geometry"])
                geometry = shapely.transform(
                    geometry, lambda c: np.column_stack(to_nztm.transform(*c.T))
                )
                features += [(xy, c, display) for xy, c in _rings(geometry)]
    return features


def _write_basins(
    out: Path,
    features: list[tuple[np.ndarray, bool, str]],
    nzcvm: Path,
    model_version: Path,
    today: str,
) -> int:
    """Simplify NZTM basin rings and write ``basins.geojson`` in lon/lat."""
    to_ll = Transformer.from_crs(NZTM, "EPSG:4326", always_xy=True)
    commit = subprocess.run(
        ["git", "-C", str(nzcvm), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    version = model_version.stem.lstrip("v").replace("p", ".")
    records = []
    for xy, is_closed, name in features:
        line = shapely.LineString(xy).simplify(SIMPLIFY_M["basin"], False)
        coords = np.asarray(line.coords)[:, :2]
        if len(coords) < (4 if is_closed else 2):
            continue
        lon, lat = to_ll.transform(coords[:, 0], coords[:, 1])
        ring = np.round(np.column_stack([lon, lat]), 5).tolist()
        geometry = (
            {"type": "Polygon", "coordinates": [ring]}
            if is_closed
            else {"type": "LineString", "coordinates": ring}
        )
        records.append(
            {"type": "Feature", "properties": {"name": name}, "geometry": geometry}
        )
    collection = {
        "type": "FeatureCollection",
        "properties": {
            "source": f"ucgmsim/nzcvm_data at {commit}: "
            "regional/*/*_outline_WGS84.geojson of the basins of NZCVM model "
            f"version {version} ({model_version.name}), one ring per feature, "
            f"simplified to {SIMPLIFY_M['basin']:g} m",
            "repository": "https://github.com/ucgmsim/nzcvm_data",
            "commit": commit,
            "model_version": version,
            "licence": "MIT, ucgmsim/nzcvm_data",
            "retrieved": today,
        },
        "features": records,
    }
    (out / "basins.geojson").write_text(
        json.dumps(collection, separators=(",", ":")), encoding="utf-8"
    )
    return len(records)


def main() -> None:
    """Fetch (optionally) and build every table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fetch", action="store_true", help="Download OSM and GeoNet.")
    parser.add_argument("--raw", type=Path, default=Path(".scratch/context-cache/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/context"))
    parser.add_argument("--shake-movie", type=Path, required=True)
    parser.add_argument("--coast-gmt", type=Path, required=True)
    parser.add_argument("--nzcvm-data", type=Path, required=True)
    parser.add_argument("--model-version", type=Path, required=True)
    parser.add_argument("--today", default="2026-12-05")
    args = parser.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.fetch:
        body = urllib.parse.urlencode({"data": OVERPASS_QUERY}).encode()
        _fetch(OVERPASS_URL, args.raw / "osm_places.tsv", body)
        _fetch(GEONET_URL, args.raw / "geonet_stations.txt")
    counts = {
        "places": build_places(args.raw, args.out),
        "stations": build_stations(args.raw, args.out, args.today),
        "coast": _write_lines(args.out, "coast", _gmt_features(args.coast_gmt)),
        "lake": _write_lines(
            args.out, "lake", _wkb_features(args.shake_movie / "nz_lakes.wkb.gz")
        ),
        "river": _write_lines(
            args.out, "river", _wkb_features(args.shake_movie / "nz_rivers.wkb.gz")
        ),
        "road": _write_lines(
            args.out, "road", _wkb_features(args.shake_movie / "nz_highways.wkb.gz")
        ),
        "basin": _write_basins(
            args.out,
            _basin_features(args.nzcvm_data, args.model_version),
            args.nzcvm_data,
            args.model_version,
            args.today,
        ),
    }
    buffer = io.StringIO()
    json.dump(counts, buffer, indent=1)
    print(buffer.getvalue())


if __name__ == "__main__":
    main()
