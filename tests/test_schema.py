"""The schema JSON is current, covers `format.py`, and validates format-2 stores.

Stores come from ``prepare`` on the fake case (two pyramid levels, the fake
two-segment rupture), copied per test before corrupting them.
"""

import dataclasses
import json
import shutil
import string
from collections.abc import Callable
from pathlib import Path

import fake_rupture
import fake_sw4
import h5py
import hdf5plugin
import numpy as np
import pytest

from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import prepare as pp
from sim_vis_3d.store import schema

REPO = Path(__file__).resolve().parents[1]
"""The repository root."""

CHECKED_IN = REPO / schema.DEFAULT_PATH
"""The checked-in schema."""

SHAPE = (40, 36, 20)
"""Level-0 shape of the fake case."""

NT = 60
"""Frames of the fake case."""

OPTIONS = pp.PrepareOptions(
    workers=1,
    quantity_check_tail_s=0.0,
    pyramid_max_values=8000,
    volume_finest_level=0,
)
"""In-process, V1 despite the short record, two pyramid levels, the
full-resolution float-material form (the corruptions address /vol0 and
/material/rho)."""


@pytest.fixture(scope="module")
def prepared(
    make_fake_case: Callable[..., fake_sw4.FakeCase],
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Path]:
    """Valid stores: flat with rupture, curvilinear, and small without rupture."""
    root = tmp_path_factory.mktemp("schema")
    fields = fake_rupture.write_fake_fields(root / "f.h5")
    flat = make_fake_case()
    topo = make_fake_case(topography=True)
    out = {
        "flat": root / "flat.svs.h5",
        "topo": root / "topo.svs.h5",
        "small": root / "small.svs.h5",
        "coded": root / "coded.svs.h5",
        "coded_small": root / "coded_small.svs.h5",
    }
    pp.prepare(
        flat.input_path,
        flat.ssi_path,
        out["flat"],
        rupture_fields=fields.path,
        options=OPTIONS,
    )
    pp.prepare(topo.input_path, topo.ssi_path, out["topo"], options=OPTIONS)
    pp.prepare(
        flat.input_path,
        flat.ssi_path,
        out["small"],
        options=pp.PrepareOptions(
            workers=1, quantity_check_tail_s=0.0, preset="small", volume_finest_level=0
        ),
    )
    coded = dataclasses.replace(OPTIONS, volume_finest_level=1)
    pp.prepare(
        flat.input_path,
        flat.ssi_path,
        out["coded"],
        rupture_fields=fields.path,
        options=coded,
    )
    pp.prepare(
        flat.input_path,
        flat.ssi_path,
        out["coded_small"],
        options=dataclasses.replace(coded, preset="small"),
    )
    return out


@pytest.fixture
def store(prepared: dict[str, Path], tmp_path: Path) -> Path:
    """A writable copy of the flat store with its rupture."""
    path = tmp_path / "test.svs.h5"
    shutil.copyfile(prepared["flat"], path)
    return path


# ==========================================================================
# The JSON
# ==========================================================================


def test_checked_in_schema_is_current() -> None:
    """The checked-in schema equals a fresh generation byte for byte."""
    assert schema.check(CHECKED_IN) is None


def test_render_is_canonical() -> None:
    """The text is deterministic, sorted, two-space indented, newline-terminated."""
    text = schema.render()
    assert text == schema.render()
    assert text.endswith("}\n")
    assert text.startswith('{\n  "attr_types"')
    parsed = json.loads(text)
    assert (
        json.dumps(parsed, sort_keys=True, indent=2, ensure_ascii=False) + ("\n")
        == text
    )
    assert parsed["schema_version"] == schema.SCHEMA_VERSION == 1
    assert parsed["format_version"] == fmt.FORMAT_VERSION
    assert parsed["readers_accept"] == list(fmt.READERS_ACCEPT)


def test_description_covers_top_level_keys() -> None:
    """Every top-level key is described."""
    built = schema.build()
    assert set(built["description"]) == set(built) - {"description"}


def test_datasets_cover_format() -> None:
    """Every dataset template appears once, with format.py's dtype and shape."""
    built = schema.build()
    templates = [entry["template"] for entry in built["datasets"]]
    assert templates == list(fmt.DATASET_DTYPES)
    assert set(fmt.DATASET_SHAPES) == set(fmt.DATASET_DTYPES)
    for entry in built["datasets"]:
        assert entry["dtype"] == fmt.DATASET_DTYPES[entry["template"]]
        assert getattr(fmt, entry["constant"]) == entry["template"]
        assert entry["doc"]
        fields = {f for _, f, _, _ in string.Formatter().parse(entry["template"]) if f}
        assert set(entry["fields"]) == fields
        if entry["units_values"] is None:
            assert "{" not in entry["units"]
        units = {a["name"] for a in entry["attrs"]}
        assert fmt.ATTR_UNITS in units
        assert (fmt.ATTR_VREF in units) == (entry["template"] in fmt.CODED_DATASETS)


def test_material_units_by_name() -> None:
    """Material units come from DATASET_UNITS' full paths."""
    entry = next(e for e in schema.build()["datasets"] if e["template"] == fmt.MATERIAL)
    assert entry["units"] == "{name}"
    assert entry["units_values"] == {"vs": "m/s", "vp": "m/s", "rho": "kg/m^3"}


def test_every_attribute_typed_and_placed() -> None:
    """ATTR_TYPES covers every attribute the schema places, and vice versa."""
    built = schema.build()
    placed = {a["name"] for a in built["root_attrs"]}
    for group in built["group_attrs"].values():
        placed |= {a["name"] for a in group["attrs"]}
    for entry in built["datasets"]:
        placed |= {a["name"] for a in entry["attrs"]}
    assert placed == set(fmt.ATTR_TYPES)
    assert {a["name"] for a in built["root_attrs"] if a["required"]} == {
        *fmt.ROOT_ATTRS,
        fmt.ATTR_LAYOUT,
    }
    assert [a["name"] for a in built["group_attrs"][fmt.RUPTURE]["attrs"]] == list(
        fmt.RUPTURE_ATTRS
    )


def test_attribute_types_and_units() -> None:
    """Types use the grammar; exactly the float attributes have units."""
    for name, type_ in fmt.ATTR_TYPES.items():
        base = type_.split("[")[0]
        assert base in {"int", "float", "bool", "str", "json"}
        if "[" in type_:
            assert f"{base}[N]" in schema.ATTR_TYPE_GRAMMAR
        assert (name in schema.ATTR_UNITS_OF) == (base == "float"), name


def test_dimensions_cover_shapes() -> None:
    """Every shape symbol is defined, and every definition is used."""
    used = {
        schema.shape_term(d)["symbol"]
        for shape in fmt.DATASET_SHAPES.values()
        for d in shape
        if isinstance(d, str)
    }
    assert used == set(schema.DIMENSIONS)
    for spec in schema.DIMENSIONS.values():
        assert spec["scope"] in {
            "file",
            "level",
            "segment",
            "line_kind",
            "grid",
            "grid_level",
        }


def test_field_domains_and_presence() -> None:
    """Every template has a domain table and a known presence condition."""
    assert set(schema.FIELD_DOMAINS) == set(fmt.DATASET_DTYPES)
    assert set(schema.WHEN.values()) <= set(schema.CONDITIONS)
    assert set(schema.DATASET_CLASSES) == set(fmt.DATASET_DTYPES)


@pytest.mark.parametrize(
    ("dim", "term"),
    [
        (5, {"const": 5}),
        ("nt", {"symbol": "nt", "factor": 1, "offset": 0}),
        ("4*Nc", {"symbol": "Nc", "factor": 4, "offset": 0}),
        ("nlines+1", {"symbol": "nlines", "factor": 1, "offset": 1}),
    ],
)
def test_shape_term(dim: str | int, term: dict) -> None:
    """Shape entries parse into constant or factor x symbol + offset."""
    assert schema.shape_term(dim) == term


def test_shape_term_rejects_other_forms() -> None:
    """Anything else is an error."""
    with pytest.raises(ValueError, match="Cannot parse"):
        schema.shape_term("Nc*4")


def test_layout_section() -> None:
    """The layout section carries format.py's codecs, chunk table and presets."""
    layout = schema.build()["layout"]
    assert layout["codecs"]["zstd"] == {"filter_id": fmt.ZSTD_FILTER_ID, "level": 3}
    assert layout["codecs"]["gzip"]["level"] == fmt.GZIP_LEVEL
    assert layout["chunk_table"]["prefix"] == fmt.CHUNK_TABLE_PREFIX
    assert layout["chunk_table"]["units"] == fmt.UNITS_BYTES
    assert set(layout["presets"]) == {"default", "small"}


def test_docs_come_from_format() -> None:
    """Attribute docstrings of format.py become the entries' docs."""
    root = {a["name"]: a for a in schema.build()["root_attrs"]}
    assert root["h_m"]["doc"].startswith("Root attribute: level-0 node spacing")
    assert root["h_m"]["units"] == "m"
    assert root["prepare_options"]["required"] is False


@pytest.mark.parametrize(
    ("shape", "levels"),
    [((40, 36, 20), 2), ((161, 161, 71), 1), ((10, 8, 3), 1), ((400, 400, 100), 2)],
)
def test_pyramid_rule(shape: tuple[int, int, int], levels: int) -> None:
    """The validator's pyramid rule agrees with the writer's."""
    from sim_vis_3d.store.layout import pyramid_factors

    bound = 8000 if shape == (40, 36, 20) else fmt.PYRAMID_MAX_VALUES
    assert schema._pyramid_factors(shape, 16, bound) == pyramid_factors(shape, bound)
    assert len(pyramid_factors(shape, bound)) == levels


# ==========================================================================
# write and check
# ==========================================================================


def test_write_then_check(tmp_path: Path) -> None:
    """A written schema checks clean, parents created."""
    path = tmp_path / "a" / "b" / "svs-format.json"
    schema.write(path)
    assert schema.check(path) is None
    assert path.read_bytes() == schema.render().encode()


def test_check_missing(tmp_path: Path) -> None:
    """A missing file is reported."""
    message = schema.check(tmp_path / "nope.json")
    assert message is not None
    assert "does not exist" in message


def test_check_stale(tmp_path: Path) -> None:
    """A changed line is reported with its number."""
    path = tmp_path / "s.json"
    lines = schema.render().splitlines(keepends=True)
    number = next(n for n, line in enumerate(lines) if "Boolean" in line)
    lines[number] = lines[number].replace("Boolean", "Truthy")
    path.write_text("".join(lines))
    message = schema.check(path)
    assert message is not None
    assert f"stale from line {number + 1}" in message
    assert "sim-vis-3d schema" in message


def test_check_line_endings(tmp_path: Path) -> None:
    """CRLF line endings are stale too."""
    path = tmp_path / "s.json"
    path.write_bytes(schema.render().replace("\n", "\r\n").encode())
    message = schema.check(path)
    assert message is not None
    assert "line endings" in message


# ==========================================================================
# validate_store
# ==========================================================================


@pytest.mark.parametrize("name", ["flat", "topo", "small", "coded", "coded_small"])
def test_valid_store(prepared: dict[str, Path], name: str) -> None:
    """``prepare``'s stores validate clean."""
    assert schema.validate_store(prepared[name]) == []


def _set_attr(path: str, name: str, value: object) -> Callable[[h5py.File], None]:
    """A corruption setting an attribute."""

    def corrupt(file: h5py.File) -> None:
        """Set the attribute."""
        file[path].attrs[name] = value

    return corrupt


def _del_attr(path: str, name: str) -> Callable[[h5py.File], None]:
    """A corruption deleting an attribute."""

    def corrupt(file: h5py.File) -> None:
        """Delete the attribute."""
        del file[path].attrs[name]

    return corrupt


def _replace(
    path: str, data: np.ndarray, **kwargs: object
) -> Callable[[h5py.File], None]:
    """A corruption replacing a dataset, keeping its attributes."""

    def corrupt(file: h5py.File) -> None:
        """Replace the dataset."""
        attrs = dict(file[path].attrs)
        del file[path]
        dataset = file.create_dataset(path, data=data, **kwargs)
        dataset.attrs.update(attrs)

    return corrupt


def _delete(path: str) -> Callable[[h5py.File], None]:
    """A corruption deleting an object."""

    def corrupt(file: h5py.File) -> None:
        """Delete the object."""
        del file[path]

    return corrupt


def _layout(**changes: object) -> Callable[[h5py.File], None]:
    """A corruption changing keys of the root layout JSON."""

    def corrupt(file: h5py.File) -> None:
        """Rewrite the layout."""
        layout = json.loads(str(file.attrs[fmt.ATTR_LAYOUT]))
        layout.update(changes)
        file.attrs[fmt.ATTR_LAYOUT] = json.dumps(layout)

    return corrupt


GZIP = {"compression": "gzip", "compression_opts": 4}
ZSTD = hdf5plugin.Zstd(clevel=3)
V0 = "/vol0/mag"
V1 = "/vol1/mag"
S0 = "/surface0/mag"
SEG = "/rupture/segments/alpha"
NC = 23
"""Cells of segment alpha."""

CORRUPTIONS = {
    "missing root attribute": (_del_attr("/", "h_m"), "/ attribute h_m is missing"),
    "int for float": (_set_attr("/", "h_m", 200), "h_m is int64, not float"),
    "short array": (
        _set_attr("/", "origin_m", np.array([1.0, 2.0])),
        "origin_m is float64[2], not float[3]",
    ),
    "scalar for array": (
        _set_attr("/", "origin_m", 1.0),
        "origin_m is not a 1-D array",
    ),
    "str for bool": (_set_attr("/", "curvilinear", "no"), "curvilinear is str"),
    "bool for int": (
        _set_attr("/", "dump_interval", True),
        "dump_interval is bool, not int",
    ),
    "bad json": (_set_attr("/", "quantity_check", "{"), "is not valid JSON"),
    "json list": (_set_attr("/", "quantity_check", "[]"), "is str, not json"),
    "bytes for str": (
        _set_attr("/", "projection", np.bytes_(b"x")),
        "projection is bytes_, not str",
    ),
    "enum": (_set_attr("/", "f_max_source", "guess"), "not one of"),
    "world frame": (_set_attr("/", "world_frame", "ENU"), "not 'X=y/1000"),
    "negative h": (_set_attr("/", "h_m", -1.0), "not above 0"),
    "zero shape": (_set_attr("/", "shape", np.array([0, 36, 20])), "below 1"),
    "version": (
        _set_attr("/", "format_version", 1),
        "Not checking further: the format version",
    ),
    "levels": (_set_attr("/", "levels", 3), "pyramid rule gives 2"),
    "no shape": (_del_attr("/", "shape"), "no valid shape, levels and layout"),
    "layout factors": (_layout(factors=[[1, 1, 1], [2, 2, 2]]), "factors"),
    "layout stride": (_layout(time_stride=3), "time_stride"),
    "aggregate enum": (_set_attr("/", "time_aggregate", "mean"), "not one of"),
    "aggregate stride": (_layout(time_aggregate="max"), "time_aggregate"),
    "decades above": (_set_attr("/vol0/mag", "decades", 4.5), "decades 4.5 is above 4"),
    "decades differ": (_set_attr("/vol0/mag", "decades", 3.5), "differs from"),
    "tolerance": (_set_attr("/", "input_tolerance_m_s", -1.0), "below 0"),
    "missing stats": (
        _del_attr("/stats", "mag_p99.9"),
        "/stats attribute mag_p99.9 is missing",
    ),
    "missing display group": (_delete("/display"), "Group /display is missing"),
    "missing level": (_delete(V1), f"Dataset {V1} is missing"),
    "missing peak": (_delete("/peak/mag"), "Dataset /peak/mag is missing"),
    "missing segments group": (
        _delete("/rupture/segments"),
        "Group /rupture/segments is missing",
    ),
    "dtype": (
        _replace("/time/frame_s", (np.arange(NT) + 1) * 0.1, dtype="<f4", **GZIP),
        "/time/frame_s has dtype <f4, not <f8",
    ),
    "units": (_set_attr(V0, "units", "m"), "units is 'm', not 'm/s'"),
    "material units": (
        _set_attr("/material/rho", "units", "m/s"),
        "is 'm/s', not 'kg/m^3'",
    ),
    "missing vref": (_del_attr(V0, "vref"), f"{V0} attribute vref is missing"),
    "unequal vclip": (_set_attr(V1, "vclip", 9.0), "vclip"),
    "wrong predictor": (_set_attr(S0, "predictor", "k_difference"), "predictor"),
    "wrong factors": (_set_attr(V1, "factors", np.array([2, 2, 2])), "factors"),
    "frame count": (
        _replace("/time/frame_s", (np.arange(NT + 1) + 1) * 0.1, **GZIP),
        "axis 0 should be 61 (nt = 61)",
    ),
    "axes": (
        _replace("/stats/frame_max", np.ones((NT, 2), "<f4"), **GZIP),
        "has 2 axes, not 1",
    ),
    "level extent": (
        _replace("/material/vol1/vs", np.ones((20, 18, 11), "<f4"), **GZIP),
        "axis 2 should be 20",
    ),
    "cell count": (
        _replace(f"{SEG}/final_slip_m", np.ones(NC + 1, "<f4"), **GZIP),
        f"axis 0 should be {NC} (Nc = {NC})",
    ),
    "quad count": (
        _replace(f"{SEG}/quad_vertices_km", np.ones((4 * NC + 1, 3), "<f4"), **GZIP),
        f"axis 0 should be {4 * NC} (Nc = {NC})",
    ),
    "unexpected dataset": (
        lambda f: f.create_dataset("/vol0/extra", data=[1]),
        "Unexpected dataset /vol0/extra",
    ),
    "gzip for zstd": (
        _replace(V0, np.zeros((NT, *SHAPE), "u1"), chunks=(1, 40, 36, 20), **GZIP),
        f"{V0} has filters [1], not exactly one zstd filter (32015)",
    ),
    "shuffle added": (
        _replace("/time/frame_s", (np.arange(NT) + 1) * 0.1, shuffle=True, **GZIP),
        "/time/frame_s has filters [2, 1]",
    ),
    "gzip level": (
        _replace(
            "/time/frame_s",
            (np.arange(NT) + 1) * 0.1,
            compression="gzip",
            compression_opts=9,
        ),
        "is gzip level (9,), not 4",
    ),
    "chunks": (
        _replace(V0, np.zeros((NT, *SHAPE), "u1"), chunks=(1, 20, 36, 20), **ZSTD),
        f"{V0} is chunked (1, 20, 36, 20), not (1, 40, 36, 20)",
    ),
    "surface chunks": (
        _replace(S0, np.zeros((NT, *SHAPE[:2]), "u1"), chunks=(1, 20, 36), **ZSTD),
        "not (1, 40, 36)",
    ),
    "frame dt": (_set_attr("/", "frame_dt_s", 0.2), "invariant frame_dt"),
    "frame times": (
        _replace("/time/frame_s", np.arange(NT) * 0.1, **GZIP),
        "invariant frame_times",
    ),
    "offsets": (
        _replace(
            "/rupture/isochrones/alpha/offsets",
            np.array([0, 3, 2, 9, 12, 15], "<u4"),
            **GZIP,
        ),
        "invariant isochrone_offsets",
    ),
    "triangles": (
        _replace(f"{SEG}/triangles", np.full((2 * NC, 3), 999, "<u4"), **GZIP),
        f"indexes vertex 999 of {4 * NC}",
    ),
    "segments match": (
        lambda f: f.move("/rupture/isochrones/alpha", "/rupture/isochrones/gamma"),
        "invariant segments_match",
    ),
    "hypocentre segment": (
        _set_attr("/rupture", "hypocentre_segment", "s9"),
        "invariant hypocentre_segment",
    ),
}


@pytest.mark.parametrize("name", sorted(CORRUPTIONS))
def test_corrupted_store(store: Path, name: str) -> None:
    """Each corruption is reported with a precise message."""
    corrupt, expected = CORRUPTIONS[name]
    with h5py.File(store, "r+") as file:
        corrupt(file)
    problems = schema.validate_store(store)
    assert any(expected in p for p in problems), problems


def test_missing_grid_dataset(prepared: dict[str, Path], tmp_path: Path) -> None:
    """A curvilinear store needs its /grid datasets."""
    path = tmp_path / "t.svs.h5"
    shutil.copyfile(prepared["topo"], path)
    with h5py.File(path, "r+") as file:
        del file[fmt.GRID_SURFACE_ELEVATION_M]
    assert schema.validate_store(path) == [
        f"Dataset {fmt.GRID_SURFACE_ELEVATION_M} is missing."
    ]


def test_not_hdf5(tmp_path: Path) -> None:
    """A file that is not HDF5 gives one message."""
    path = tmp_path / "x.svs.h5"
    path.write_text("not hdf5")
    problems = schema.validate_store(path)
    assert len(problems) == 1
    assert problems[0].startswith(f"Cannot open {path} as HDF5")


def test_unknown_schema_entries() -> None:
    """Unknown schema vocabulary is an error, not silently accepted."""
    assert schema._check_type(1, "complex") == "has unknown schema type complex"
    with h5py.File("unused.h5", "w", driver="core", backing_store=False) as file:
        validator = schema._Validator(file, schema.build())
        with pytest.raises(ValueError, match="presence"):
            validator.present("sometimes")
        with pytest.raises(ValueError, match="domain"):
            validator.find_domain("x", {"kind": "maybe"})
        with pytest.raises(ValueError, match="scope"):
            validator.scope_key("galaxy", {})


def test_shape_needing_division(store: Path) -> None:
    """A free symbol with a factor that does not divide the extent is reported."""
    with h5py.File(store, "r") as file:
        validator = schema._Validator(file, schema.build())
        validator.check_root()
        term = {"symbol": "P", "factor": 4, "offset": 0}
        validator.check_shape(
            file["/rupture/isochrones/alpha/polylines"], [term, {"const": 3}], {}
        )
    assert any("is not a valid" in p for p in validator.problems)


@pytest.mark.parametrize(
    ("path", "data", "expected"),
    [
        (None, None, f"Chunk table /index{V1} is missing."),
        (
            f"/index{S0}",
            np.zeros((NT, 2, 2), "<u8"),
            f"Chunk table /index{S0} is <u8 ({NT}, 2, 2), not <u8 ({NT}, 1, 2).",
        ),
        (
            f"/index{V0}",
            np.zeros((NT, 1, 2), "<i8"),
            f"Chunk table /index{V0} is <i8 ({NT}, 1, 2), not <u8 ({NT}, 1, 2).",
        ),
    ],
)
def test_chunk_tables(
    store: Path, path: str | None, data: np.ndarray | None, expected: str
) -> None:
    """Chunk-offset tables are required and shaped by their dataset's chunks."""
    with h5py.File(store, "r+") as file:
        if path is None:
            del file[f"/index{V1}"]
        else:
            attrs = dict(file[path].attrs)
            del file[path]
            file.create_dataset(path, data=data).attrs.update(attrs)
    problems = schema.validate_store(store)
    assert len(problems) == 1 and problems[0].startswith(expected.rstrip(".")), problems
