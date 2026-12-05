"""The golden vectors are current, decodable and agree with the reference (DESIGN.md §18.1)."""

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sim_vis_3d import colour, geometry, golden
from sim_vis_3d.geometry import Axis, SliceKind

REPO = Path(__file__).resolve().parents[1]
"""The repository root."""

CHECKED_IN = REPO / golden.DEFAULT_OUT
"""The checked-in golden files."""


def _load(name: str) -> dict[str, Any]:
    """Parse a checked-in golden file."""
    return json.loads((CHECKED_IN / name).read_text(encoding="utf-8"))


def _decode(value: float | str) -> float:
    """A float as the golden files store it, decoded."""
    if isinstance(value, str):
        return {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}[value]
    return float(value)


def _bits(value: float) -> str:
    """The binary64 bits of a decoded float, NaN canonical."""
    if math.isnan(value):
        return "0x7ff8000000000000"
    return f"0x{struct.unpack('<Q', struct.pack('<d', value))[0]:016x}"


def test_checked_in_files_are_current() -> None:
    """A fresh generation equals the checked-in files byte for byte."""
    assert golden.stale(CHECKED_IN) == []


def test_generation_is_deterministic() -> None:
    """Two generations are identical."""
    assert golden.generate() == golden.generate()


def test_main_writes_and_checks(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The command line writes the files, then --check accepts them."""
    out = tmp_path / "golden"
    assert golden.main(["--check", "--out", str(out)]) == 1
    assert "stale or missing" in capsys.readouterr().err
    assert golden.main(["--out", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == sorted(golden.FILES)
    assert golden.main(["--check", "--out", str(out)]) == 0
    (out / "luts.json").write_text("{}\n")
    assert golden.stale(out) == ["luts.json"]


@pytest.mark.parametrize(
    ("value", "encoded"),
    [
        (1.5, 1.5),
        (-0.0, -0.0),
        (math.nan, "NaN"),
        (math.inf, "Infinity"),
        (-math.inf, "-Infinity"),
        (np.float32(0.1), 0.10000000149011612),
    ],
)
def test_encode_float(value: float, encoded: float | str) -> None:
    """Finite floats stay floats; non-finite ones become strings."""
    result = golden.encode_float(value)
    assert result == encoded
    assert type(result) is type(encoded)
    if result == 0:
        assert math.copysign(1.0, float(result)) == math.copysign(1.0, value)


def test_bits() -> None:
    """Bit patterns are lower-case hex, NaN canonical."""
    assert golden.f64_bits(1.0) == "0x3ff0000000000000"
    assert golden.f64_bits(-0.0) == "0x8000000000000000"
    assert golden.f64_bits(-math.nan) == "0x7ff8000000000000"
    assert golden.f32_bits(np.float32(1.0)) == "0x3f800000"
    assert golden.f32_bits(-math.nan) == "0x7fc00000"
    assert golden.f32_bits(np.float32(-math.inf)) == "0xff800000"


def test_render_refuses_non_finite() -> None:
    """A raw NaN cannot reach a file."""
    with pytest.raises(ValueError, match="JSON compliant"):
        golden.render({"x": [math.nan]})


def test_render_layout() -> None:
    """Flat values sit on one line; prose and nesting are indented."""
    text = golden.render({"b": {"long": "x" * 81}, "a": [1, 2], "c": [[1, 2]] * 5})
    assert text == (
        '{\n  "a": [1, 2],\n  "b": {\n    "long": "' + "x" * 81 + '"\n  },\n'
        '  "c": [\n' + ",\n".join(["    [1, 2]"] * 5) + "\n  ]\n}\n"
    )
    assert json.loads(text)["c"] == [[1, 2]] * 5


@pytest.mark.parametrize("name", golden.FILES)
def test_files_describe_themselves(name: str) -> None:
    """Every file carries its version, generator and descriptions."""
    content = _load(name)
    assert content["golden_version"] == golden.GOLDEN_VERSION
    assert content["generator"].startswith("uv run python -m sim_vis_3d.golden")
    assert content["description"]
    top = {key.split("[")[0].split(".")[0] for key in content["description"]}
    assert set(content) - {"description"} <= top | {"conventions"}


def test_bits_match_decimals() -> None:
    """Every float with a *_bits sibling decodes to exactly those bits."""
    checked = 0

    def visit(value: object) -> None:
        """Check one JSON value and recurse."""
        nonlocal checked
        if isinstance(value, dict):
            for key, item in value.items():
                bits = value.get(f"{key}_bits")
                if isinstance(bits, list) and isinstance(item, list):
                    for a, b in zip(item, bits, strict=True):
                        assert _bits(_decode(a)) == b
                        checked += 1
                elif isinstance(bits, str) and len(bits) == 18:
                    assert _bits(_decode(item)) == bits
                    checked += 1
                elif isinstance(bits, str):
                    f32 = np.float32(_decode(item))
                    assert golden.f32_bits(f32) == bits
                    assert float(f32) == _decode(item) or math.isnan(float(f32))
                    checked += 1
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(_load("geometry.json"))
    visit(_load("colour.json"))
    assert checked > 20_000


# ==========================================================================
# geometry.json against geometry.py
# ==========================================================================


def test_geometry_counts() -> None:
    """Three grids at four levels, with the table's numbers of cases."""
    content = _load("geometry.json")
    assert [g["name"] for g in content["grids"]] == list(golden.GRIDS)
    for grid in content["grids"]:
        assert [lv["level"] for lv in grid["levels"]] == [0, 1, 2, 3]
        for level in grid["levels"]:
            assert len(level["node_world_km"]) == 50
            assert len(level["pixels"]) == 60
            assert len(level["plane_poses"]) == 9
            assert len(level["plane_index"]) >= 190
            cases = {c["case"] for c in level["plane_index"]}
            assert {"halfway", "halfway_below", "halfway_above", "out_of_range"} <= (
                cases
            )
    assert [g["azimuth_deg"] for g in content["georefs"]] == list(golden.ENU_AZIMUTHS)
    assert all(len(c["crs_to_sw4"]) == 10 for c in content["crs"])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_plane_index_cases_replay() -> None:
    """Every plane_index and index_from_user case replays from its bits."""
    content = _load("geometry.json")
    for entry in content["grids"]:
        grid = golden.GRIDS[entry["name"]]
        for level in entry["levels"]:
            n = level["level"]
            for case in level["plane_index"]:
                world = [
                    struct.unpack(">d", bytes.fromhex(b[2:]))[0]
                    for b in case["world_km_bits"]
                ]
                axis = Axis(case["axis"])
                if case["error"]:
                    with pytest.raises(ValueError, match="non-finite"):
                        geometry.plane_index(grid, axis, world, n)
                    continue
                assert geometry.plane_index(grid, axis, world, n) == case["index"]
                if case["case"] == "halfway":
                    u = _decode(case["u"])
                    assert u % 1 == 0.5
                    extent = level["grid"]["shape"]["xyz".index(axis.value)]
                    assert case["index"] == min(math.floor(u) + 1, extent - 1)
            for case in level["index_from_user"]:
                position = _decode(case["position_km"])
                kind = SliceKind(case["kind"])
                if case["error"]:
                    with pytest.raises(ValueError):
                        geometry.index_from_user(grid, kind, position, n)
                else:
                    index = geometry.index_from_user(grid, kind, position, n)
                    assert index == case["index"]


def test_east_west_rows_flip() -> None:
    """The east-west section's row 0 is the deepest node, k = nk - 1."""
    content = _load("geometry.json")
    level = content["grids"][0]["levels"][0]
    nk = level["grid"]["shape"][2]
    first = next(p for p in level["pixels"] if p["axis"] == "x")
    assert (first["row"], first["node"][2]) == (0, nk - 1)
    pose = next(p for p in level["plane_poses"] if p["axis"] == "x")
    assert pose["normal_km"] == [0.0, -1.0, 0.0]


def test_level_origins_shift_on_all_axes() -> None:
    """Level-L origins are offset by (2^L - 1) h / 2 on x, y and z."""
    content = _load("geometry.json")
    for entry in content["grids"]:
        origin = entry["grid"]["origin_m"]
        h = entry["grid"]["h_m"]
        for level in entry["levels"]:
            offset = (2 ** level["level"] - 1) * h / 2
            assert level["grid"]["origin_m"] == [o + offset for o in origin]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_enu_vectors_match_to_enu() -> None:
    """to_enu and from_enu reproduce the vectors bit for bit."""
    real = golden.Sw4Georef.from_grid_command(golden.REAL_GRID_COMMAND)
    for entry in _load("geometry.json")["georefs"]:
        georef = golden.Sw4Georef(
            real.lon, real.lat, _decode(entry["azimuth_deg"]), real.projection
        )
        for case in entry["enu"]:
            v = [_decode(a) for a in case["v"]]
            for result in (georef.to_enu(v), georef.from_enu(v)):
                assert [_bits(float(a)) for a in result] == case["to_enu_bits"]


# ==========================================================================
# colour.json against colour.py
# ==========================================================================


def test_colour_counts() -> None:
    """Every kind with every allowed scale, 500 values each."""
    content = _load("colour.json")
    blocks = content["normalisers"]
    assert len(blocks) == 15
    assert {(b["kind"], b["normaliser"]["scale"]) for b in blocks} == {
        (k.value, s.value)
        for k in colour.DisplayKind
        for s in colour.Scale
        if not (colour.DISPLAY_SPECS[k].signed and s is colour.Scale.LOG)
    }
    assert all(len(b["cases"]) == golden.NORMALISER_VALUES for b in blocks)
    assert [len(b["cases"]) for b in content["display_scalars"]] == [100, 100]
    assert len(content["vs"]) == 2
    assert len(content["slip"]["cases"]) == 50


def test_colour_cases_replay() -> None:
    """Each normaliser case replays through colour.py from its input bits."""
    content = _load("colour.json")
    for block in content["normalisers"]:
        params = block["normaliser"]
        norm = colour.Normaliser(
            colour.Scale(params["scale"]),
            vmax=params["vmax"],
            decades=params["decades"],
            signed=params["signed"],
        )
        lut = colour.LUTS[block["lut"]]
        v = np.array([_decode(c["v"]) for c in block["cases"]])
        with np.errstate(all="ignore"):
            s = norm(v)
        bits = [golden.f32_bits(a) for a in s]
        assert bits == [c["s_bits"] for c in block["cases"]]
        assert colour.lut_index(s).tolist() == [c["index"] for c in block["cases"]]
        assert colour.to_rgb(s, lut).tolist() == [c["rgb"] for c in block["cases"]]


def test_colour_edge_cases() -> None:
    """The specials a port is likely to get wrong have the documented results."""
    content = _load("colour.json")
    by_tag = {
        (b["kind"], b["normaliser"]["scale"], c["tag"]): c
        for b in content["normalisers"]
        for c in b["cases"]
    }
    assert by_tag["up", "asinh", "negative_zero"]["s"] == 0.5
    assert by_tag["up", "asinh", "minus_vmax"]["s"] == 0.0
    assert by_tag["hmag", "log", "vmax"]["s"] == 1.0
    assert by_tag["hmag", "log", "sub_floor"]["index"] == 0
    assert by_tag["hmag", "log", "nan"]["rgb"] == list(colour.MASKED_RGB)
    assert by_tag["hmag", "log", "infinity"]["index"] == 255
    lut_cases: dict[str, dict] = {}
    for case in content["lut_index"]:
        lut_cases.setdefault(case["tag"], case)
    assert lut_cases["halfway_f64"]["index"] == 1
    assert lut_cases["halfway_f64_ulp_below"]["index"] == 0
    assert lut_cases["nan"]["index"] == 0
    masked = [c["rgb"] for c in content["masking"]]
    assert masked[1] == masked[3] == masked[4] == list(colour.MASKED_RGB)


def test_lut_vectors_match_luts() -> None:
    """luts.json holds colour.LUTS exactly."""
    content = _load("luts.json")
    assert set(content["luts"]) == set(colour.LUTS)
    for name, table in colour.LUTS.items():
        assert content["luts"][name] == table.tolist()
    assert content["masked_rgb"] == list(colour.MASKED_RGB)
