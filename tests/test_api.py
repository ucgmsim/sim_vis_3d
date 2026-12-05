"""The frozen store API imports without its geometry types and stays frozen."""

import dataclasses
from typing import Any, cast

import numpy as np
import pytest

from sim_vis_3d.store import api

PLACEHOLDER = cast(Any, None)
"""Stands in for geometry types, which this test does not need."""


def test_enum_values() -> None:
    """Enum values are the strings DESIGN.md §4.7 gives."""
    assert [q.value for q in api.Quantity] == ["velocity", "displacement"]
    assert [c.value for c in api.Component] == ["x", "y", "z"]


def test_store_meta_is_frozen() -> None:
    """StoreMeta has the §4.7 fields in order and cannot be changed."""
    names = [f.name for f in dataclasses.fields(api.StoreMeta)]
    assert names == [
        "grid",
        "georef",
        "frame_times_s",
        "quantities",
        "levels",
        "curvilinear",
        "f_max_hz",
        "stats",
        "display",
    ]
    meta = api.StoreMeta(
        grid=PLACEHOLDER,
        georef=PLACEHOLDER,
        frame_times_s=np.arange(3, dtype=np.float64),
        quantities=(api.Quantity.VELOCITY,),
        levels=1,
        curvilinear=False,
        f_max_hz=0.5,
        stats={},
        display={},
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        meta.levels = 2  # ty: ignore[invalid-assignment]


def test_rupture_field_order() -> None:
    """SegmentQuads and RuptureProducts have the §4.7 fields in order."""
    assert [f.name for f in dataclasses.fields(api.SegmentQuads)] == [
        "quad_vertices_km",
        "triangles",
        "cell_ij",
        "slip_m",
        "final_slip_m",
        "onset_s",
    ]
    assert [f.name for f in dataclasses.fields(api.RuptureProducts)] == [
        "segments",
        "slip_time_s",
        "slip_max_m",
        "hypocentre_km",
        "moment_time_s",
        "moment_rate",
        "m0_nm",
        "isochrones",
    ]
