"""The store-format constants are consistent with each other."""

import string

from sim_vis_3d.store import format as fmt

FIELDS = {
    "level",
    "grid",
    "measure",
    "statistic",
    "name",
    "segment",
    "kind",
    "line_kind",
}


def _fields(template: str) -> set[str]:
    """Return the format fields named in `template`."""
    return {f for _, f, _, _ in string.Formatter().parse(template) if f}


def test_attribute_names_unique() -> None:
    """No two root, coded or rupture attributes share a name."""
    assert len(set(fmt.ROOT_ATTRS)) == len(fmt.ROOT_ATTRS) == 30
    assert {fmt.ATTR_LAYOUT, fmt.ATTR_TIME_STRIDE} <= set(fmt.ROOT_ATTRS)
    assert len(set(fmt.CODED_ATTRS)) == len(fmt.CODED_ATTRS)
    assert len(set(fmt.RUPTURE_ATTRS)) == len(fmt.RUPTURE_ATTRS) == 8


def test_every_dataset_has_dtype_and_units() -> None:
    """The dtype and units tables cover the same datasets; coded data is u1."""
    assert set(fmt.DATASET_UNITS) == set(fmt.DATASET_DTYPES)
    coded = (fmt.SURFACE, fmt.SURFACE_PEAK, fmt.GRIDS_VOLUME, fmt.GRIDS_PEAK)
    for template in coded:
        assert fmt.DATASET_DTYPES[template] == "|u1"
        assert fmt.DATASET_UNITS[template] == fmt.UNITS_VELOCITY


def test_templates() -> None:
    """Every template is absolute and uses only the documented fields."""
    for template in fmt.DATASET_DTYPES:
        assert template.startswith("/"), template
        assert _fields(template) <= FIELDS, template


def test_examples() -> None:
    """Templates expand to the documented paths."""
    assert fmt.GRIDS_VOLUME.format(grid=1, level=1) == "/grids/1/vol1/mag"
    assert fmt.SURFACE.format(level=0) == "/surface0/mag"
    assert fmt.GRIDS_PEAK.format(grid=0) == "/grids/0/peak/mag"
    assert fmt.SURFACE_PEAK == "/peak/surface_mag"
    assert fmt.STATS_KEY.format(measure="mag", statistic="p99.9") == "mag_p99.9"
    assert fmt.SEGMENT_SLIP_M.format(segment="s0") == "/rupture/segments/s0/slip_m"
    assert fmt.MOMENT_RATE == "/rupture/moment_rate/sw4_mu_prefiltered"
    assert fmt.DISPLAY_KEY.format(kind="mag") == "mag_vmax"
