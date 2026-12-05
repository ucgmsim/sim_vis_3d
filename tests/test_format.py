"""The store-format constants are consistent with each other and DESIGN.md §23/§27."""

import string

import numpy as np
import pytest

from sim_vis_3d.store import format as fmt

FIELDS = {
    "level",
    "grid",
    "field",
    "measure",
    "statistic",
    "name",
    "segment",
    "curve",
    "kind",
    "line_kind",
}


def _fields(template: str) -> set[str]:
    """Return the format fields named in `template`."""
    return {f for _, f, _, _ in string.Formatter().parse(template) if f}


def test_version() -> None:
    """Format 2, read by readers of 2 only; codecs and frame string per §23."""
    assert fmt.FORMAT_VERSION == 3
    assert fmt.FORMAT_VERSION_SINGLE_GRID == 2
    assert fmt.READERS_ACCEPT == (2, 3)
    assert fmt.WORLD_FRAME == "X=y/1000,Y=x/1000,Z=-z/1000 km"
    assert fmt.LIBVER == ("v110", "latest")
    assert (fmt.ZSTD_FILTER_ID, fmt.ZSTD_LEVEL) == (32015, 3)
    assert (fmt.GZIP_FILTER_ID, fmt.GZIP_LEVEL) == (1, 4)


def test_layout_constants() -> None:
    """One field, cubic chunks, a 2x pyramid bounded by 2 M values."""
    assert fmt.FIELDS == ("mag",)
    assert fmt.VOLUME_CHUNK == (1, 64, 64, 32)
    assert fmt.SURFACE_CHUNK == (1, 256, 256)
    assert fmt.PYRAMID_MIN_EXTENT == 16
    assert fmt.PYRAMID_MAX_VALUES == 2_000_000
    assert (fmt.DECADES, fmt.BITS) == (4, 8)
    assert fmt.CODED_DATASETS[:4] == (
        fmt.VOLUME,
        fmt.SURFACE,
        fmt.PEAK,
        fmt.SURFACE_PEAK,
    )
    assert set(fmt.CODED_DATASETS[4:]) == {
        fmt.PEAK_LEVEL0,
        fmt.GRIDS_VOLUME,
        fmt.GRIDS_PEAK,
        fmt.GRIDS_PEAK_LEVEL0,
    }


def test_attribute_names_unique() -> None:
    """No two root, coded or rupture attributes share a name."""
    assert len(set(fmt.ROOT_ATTRS)) == len(fmt.ROOT_ATTRS) == 28
    assert {fmt.ATTR_LAYOUT, fmt.ATTR_TIME_STRIDE} <= set(fmt.ROOT_ATTRS)
    assert len(set(fmt.CODED_ATTRS)) == len(fmt.CODED_ATTRS)
    assert len(set(fmt.RUPTURE_ATTRS)) == len(fmt.RUPTURE_ATTRS) == 8


def test_every_dataset_has_dtype_and_units() -> None:
    """The dtype and units tables cover the same datasets; coded data is u1."""
    material = {f"/material/{name}" for name in fmt.MATERIAL_NAMES}
    assert set(fmt.DATASET_UNITS) - material == set(fmt.DATASET_DTYPES) - {fmt.MATERIAL}
    assert material <= set(fmt.DATASET_UNITS)
    assert set(fmt.DATASET_SHAPES) == set(fmt.DATASET_DTYPES)
    for template in fmt.CODED_DATASETS:
        assert fmt.DATASET_DTYPES[template] == "|u1"
        assert fmt.DATASET_UNITS[template] == fmt.UNITS_VELOCITY


@pytest.mark.parametrize("template", sorted(fmt.DATASET_DTYPES))
def test_templates(template: str) -> None:
    """Every template is absolute and uses only the documented fields."""
    assert template.startswith("/")
    assert _fields(template) <= FIELDS


def test_examples() -> None:
    """Templates expand to the paths DESIGN.md §26-27 names."""
    assert fmt.VOLUME.format(level=1, field="mag") == "/vol1/mag"
    assert fmt.SURFACE.format(level=0, field="mag") == "/surface0/mag"
    assert fmt.PEAK.format(field="mag") == "/peak/mag"
    assert fmt.SURFACE_PEAK.format(field="mag") == "/peak/surface_mag"
    assert fmt.STATS_KEY.format(measure="mag", statistic="p99.9") == "mag_p99.9"
    assert fmt.MATERIAL_VS_LEVEL.format(level=2) == "/material/vol2/vs"
    assert fmt.SEGMENT_SLIP_M.format(segment="s0") == "/rupture/segments/s0/slip_m"
    assert fmt.MOMENT_RATE.format(curve="sw4_mu") == "/rupture/moment_rate/sw4_mu"
    assert fmt.DISPLAY_KEY.format(kind="mag") == "mag_vmax"


def test_compand_formula() -> None:
    """Code 0 below the floor and for NaN, 1 at the floor, 255 at and above vclip."""
    vref, vclip = 0.5, 2.0
    floor = vref * 10.0**-fmt.DECADES
    values = np.array([np.nan, -1.0, 0.0, floor * 0.999, floor * 1.0001, vclip, 10.0])
    np.testing.assert_array_equal(
        fmt.compand(values, vref, vclip), [0, 0, 0, 0, 1, 255, 255]
    )
    codes = np.arange(256, dtype=np.uint8)
    expanded = fmt.expand(codes, vref, vclip)
    assert expanded[0] == 0
    assert expanded[1] == pytest.approx(floor)
    assert expanded[255] == pytest.approx(vclip)
    # Code 1 decodes to the floor itself, which is code 0 (x > 0 fails).
    np.testing.assert_array_equal(fmt.compand(expanded[2:], vref, vclip), codes[2:])


def test_effective_decades() -> None:
    """The floor is max(vref 10^-4, tolerance); decades = log10(vref / floor) <= 4."""
    assert fmt.effective_decades(0.5) == 4.0
    assert fmt.effective_decades(0.5, 0.5e-4) == 4.0
    assert fmt.effective_decades(0.5, 0.5e-3) == pytest.approx(3.0)
    assert fmt.effective_decades(0.01525, 2.0**-16) == pytest.approx(2.99975, abs=1e-5)
    assert fmt.effective_decades(1.0, 2.0) == fmt.MIN_DECADES


def test_compand_with_non_integer_decades() -> None:
    """The golden decades_sets replay: floor at code 1, codes round-trip."""
    import json
    from pathlib import Path

    doc = json.loads(
        (Path(__file__).parents[1] / "testdata/golden/companding.json").read_text()
    )
    assert len(doc["decades_sets"]) == 3
    for case in doc["decades_sets"]:
        vref, vclip, decades = case["vref"], case["vclip"], case["decades"]
        assert decades == fmt.effective_decades(vref, case["input_tolerance"])
        assert decades != int(decades)
        values = [c["value"] for c in case["compand"]]
        values = [float(v) if isinstance(v, str) else v for v in values]
        codes = fmt.compand(values, vref, vclip, decades)
        assert codes.tolist() == [c["code"] for c in case["compand"]]
        expanded = fmt.expand(np.arange(256), vref, vclip, decades)
        assert expanded[1] == pytest.approx(vref * 10.0**-decades)
        assert expanded.tolist() == [e["value"] for e in case["expand"]]


def test_vs_codes_round_trip_within_one_code() -> None:
    """vs_encode spans min..max in 255 log steps; decoding is within half a step."""
    vs = np.geomspace(150.0, 4500.0, 10001)
    codes = fmt.vs_encode(vs, 150.0, 4500.0)
    assert codes[0] == 0 and codes[-1] == 255
    assert np.all(np.diff(codes.astype(int)) >= 0)
    step = np.log10(4500.0 / 150.0) / 255
    back = fmt.vs_decode(codes, 150.0, 4500.0)
    assert np.abs(np.log10(back / vs)).max() <= step / 2 + 1e-12
    np.testing.assert_array_equal(fmt.vs_encode(back, 150.0, 4500.0), codes)
    assert fmt.vs_encode([1.0, 1e9], 150.0, 4500.0).tolist() == [0, 255]
