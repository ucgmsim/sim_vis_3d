"""The scene store's machine-readable schema, and a validator built on it.

`format.py` is the one human-edited description of the store. This module
turns it into ``schema/svs-format.json`` (DESIGN.md §4.4), which is checked in
and compiled into constants by the Rust viewer's build, so neither language
hand-copies a path, attribute name, dtype, unit, shape rule or version.

- `build` returns the schema as a dict, a pure function of `format.py` and the
  few presence rules below that `format.py` does not hold.
- `render` gives its canonical text: keys sorted, two-space indent, trailing
  newline, so the output is byte-for-byte deterministic and diffs are clean.
- `write` and `check` regenerate the checked-in file and test it for
  staleness (``sim-vis-3d schema`` and ``--check``).
- `validate_store` checks a store file against the schema, interpreting the
  JSON generically, as the Rust ``svs check-store`` command will.

``schema_version`` versions the JSON's own structure and is independent of
the store's ``format_version``: a new dataset bumps the format version only,
a new key in the JSON's structure bumps the schema version only.
"""

import ast
import inspect
import itertools
import json
import math
import re
import string
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import h5py
import numpy as np

from sim_vis_3d.store import format as fmt

SCHEMA_VERSION: Final = 1
"""Version of the schema JSON's structure (not of the store format)."""

READERS_ACCEPT: Final = fmt.READERS_ACCEPT
"""Store format versions a reader built from this schema accepts
(`fmt.READERS_ACCEPT`)."""

DEFAULT_PATH: Final = Path("schema") / "svs-format.json"
"""Where the schema is checked in, relative to the repository root."""

GENERATED_FROM: Final = ("sim_vis_3d.store.format", "sim_vis_3d.store.schema")
"""Modules the schema is generated from: the format, and this module's
presence rules."""

# ==========================================================================
# Rules format.py does not hold: where each dataset's fields range, when it
# is present, the dimension symbols, and attribute units.
# ==========================================================================

_FIELD: Final = {"kind": "enum", "enum": "fields", "required": "all"}
_LEVEL_FROM_0: Final = {"kind": "range", "start": 0, "stop": "levels"}
_LEVEL_FROM_1: Final = {"kind": "range", "start": 1, "stop": "levels"}
_LEVEL_FROM_N: Final = {
    "kind": "range",
    "start": fmt.ATTR_VOLUME_FINEST_LEVEL,
    "stop": "levels",
}
_LEVEL_FROM_N_SLAB: Final = {**_LEVEL_FROM_N, "with_level0": fmt.ATTR_LEVEL0_NK}
_GRID: Final = {"kind": "range", "start": 0, "stop": fmt.ATTR_GRID_COUNT}
_CURVILINEAR_GRID: Final = {**_GRID, "where": fmt.ATTR_CURVILINEAR}
_LOWER_CURVILINEAR_GRID: Final = {**_CURVILINEAR_GRID, "start": 1}
_GRID_LEVEL_FROM_N: Final = {
    "kind": "range",
    "start": fmt.ATTR_VOLUME_FINEST_LEVEL,
    "stop": "levels",
    "attrs_of": fmt.GRIDS_GROUP,
    "with_level0": fmt.ATTR_LEVEL0_NK,
}
_SLAB_GRID: Final = {**_GRID, "where": fmt.ATTR_LEVEL0_NK}
_SEGMENT: Final = {"kind": "children", "of": fmt.RUPTURE_SEGMENTS}
_LINE_KIND: Final = {"kind": "enum", "enum": "context_line_kinds", "required": []}
_PLACES: Final = (
    fmt.PLACE_XY_KM,
    fmt.PLACE_ELEVATION_M,
    fmt.PLACE_KIND,
    fmt.PLACE_RANK,
    fmt.PLACE_SOURCE,
    fmt.PLACE_NAME_OFFSETS,
    fmt.PLACE_NAME_UTF8,
)
_LINES: Final = (
    fmt.LINE_VERTICES_KM,
    fmt.LINE_OFFSETS,
    fmt.LINE_CLOSED,
    fmt.LINE_SOURCE,
    fmt.LINE_NAME_OFFSETS,
    fmt.LINE_NAME_UTF8,
)


def _enum(name: str) -> dict[str, Any]:
    """A field ranging over every value of enum `name`."""
    return {"kind": "enum", "enum": name, "required": "all"}


FIELD_DOMAINS: Final[Mapping[str, Mapping[str, Mapping[str, Any]]]] = {
    fmt.TIME_FRAME_S: {},
    fmt.VOLUME: {"level": _LEVEL_FROM_N_SLAB, "field": _FIELD},
    fmt.SURFACE: {"level": _LEVEL_FROM_0, "field": _FIELD},
    fmt.PEAK: {"field": _FIELD},
    fmt.PEAK_LEVEL0: {"field": _FIELD},
    fmt.SURFACE_PEAK: {"field": _FIELD},
    fmt.FRAME_MAX: {},
    fmt.MATERIAL: {"name": _enum("material_names")},
    fmt.MATERIAL_VS_LEVEL: {"level": _LEVEL_FROM_1},
    fmt.MATERIAL_VS_CODE: {"level": _LEVEL_FROM_N_SLAB},
    fmt.MATERIAL_VS_SURFACE_CODE: {},
    fmt.GRID_SURFACE_ELEVATION_M: {},
    fmt.GRID_LAYER_DEPTH_M: {},
    fmt.GRID_LAYER_WEIGHT: {},
    fmt.GRIDS_VOLUME: {"grid": _GRID, "level": _GRID_LEVEL_FROM_N, "field": _FIELD},
    fmt.GRIDS_PEAK: {"grid": _GRID, "field": _FIELD},
    fmt.GRIDS_PEAK_LEVEL0: {"grid": _SLAB_GRID, "field": _FIELD},
    fmt.GRIDS_MATERIAL_VS_CODE: {"grid": _GRID, "level": _GRID_LEVEL_FROM_N},
    fmt.GRIDS_LAYER_DEPTH_M: {"grid": _CURVILINEAR_GRID},
    fmt.GRIDS_LAYER_WEIGHT: {"grid": _CURVILINEAR_GRID},
    fmt.GRIDS_SURFACE_ELEVATION_M: {"grid": _LOWER_CURVILINEAR_GRID},
    fmt.LUT: {"name": _enum("lut_names")},
    fmt.SEGMENT_QUAD_VERTICES_KM: {"segment": _SEGMENT},
    fmt.SEGMENT_TRIANGLES: {"segment": _SEGMENT},
    fmt.SEGMENT_CELL_IJ: {"segment": _SEGMENT},
    fmt.SEGMENT_SLIP_M: {"segment": _SEGMENT},
    fmt.SEGMENT_FINAL_SLIP_M: {"segment": _SEGMENT},
    fmt.SEGMENT_ONSET_S: {"segment": _SEGMENT},
    fmt.RUPTURE_SLIP_TIME_S: {},
    fmt.MOMENT_RATE_TIME_S: {},
    fmt.MOMENT_RATE: {
        "curve": {
            "kind": "enum",
            "enum": "moment_rate_curves",
            "required": ["generator"],
        }
    },
    fmt.ISOCHRONE_LEVEL_S: {"segment": _SEGMENT},
    fmt.ISOCHRONE_POLYLINES: {"segment": _SEGMENT},
    fmt.ISOCHRONE_OFFSETS: {"segment": _SEGMENT},
    **{template: {} for template in _PLACES},
    **{template: {"line_kind": _LINE_KIND} for template in _LINES},
}
"""The values each field of each dataset template takes. ``enum`` fields
range over a schema enum (``required`` is ``"all"`` or the values that must be
present; datasets of the other values are optional). ``range`` fields are integers from ``start`` to ``stop``
(exclusive), a string meaning that root attribute (``"levels"``; an absent
``volume_finest_level`` is 0), or with ``attrs_of`` that attribute of the
group the template names, filled with the fields bound so far (so fields
are bound in order: ``grid`` before ``level``); ``where`` keeps only the
values whose group (``/grids/{grid}``) has that attribute true (non-zero);
``with_level0`` adds level 0 before a start above 0 when that attribute
(``level0_nk``, of the root or the ``attrs_of`` group) is present and positive.
``children`` fields
range over the names of the members of a group, in creation order."""

WHEN: Final[Mapping[str, str]] = {
    fmt.VOLUME: "single_grid",
    fmt.PEAK: "single_grid",
    fmt.PEAK_LEVEL0: "slab_single_grid",
    fmt.MATERIAL: "material_float",
    fmt.MATERIAL_VS_LEVEL: "material_vs",
    fmt.MATERIAL_VS_CODE: "material_codes_single_grid",
    fmt.GRIDS_VOLUME: "multi_grid",
    fmt.GRIDS_PEAK: "multi_grid",
    fmt.GRIDS_PEAK_LEVEL0: "multi_grid",
    fmt.GRIDS_MATERIAL_VS_CODE: "material_codes_multi_grid",
    fmt.GRIDS_LAYER_DEPTH_M: "multi_grid",
    fmt.GRIDS_LAYER_WEIGHT: "multi_grid",
    fmt.GRIDS_SURFACE_ELEVATION_M: "multi_grid",
    fmt.MATERIAL_VS_SURFACE_CODE: "material_codes",
    fmt.GRID_SURFACE_ELEVATION_M: "curvilinear",
    fmt.GRID_LAYER_DEPTH_M: "curvilinear",
    fmt.GRID_LAYER_WEIGHT: "curvilinear",
    fmt.SEGMENT_QUAD_VERTICES_KM: "rupture",
    fmt.SEGMENT_TRIANGLES: "rupture",
    fmt.SEGMENT_CELL_IJ: "rupture",
    fmt.SEGMENT_SLIP_M: "rupture",
    fmt.SEGMENT_FINAL_SLIP_M: "rupture",
    fmt.SEGMENT_ONSET_S: "rupture",
    fmt.RUPTURE_SLIP_TIME_S: "rupture",
    fmt.MOMENT_RATE_TIME_S: "rupture",
    fmt.MOMENT_RATE: "rupture",
    fmt.ISOCHRONE_LEVEL_S: "rupture",
    fmt.ISOCHRONE_POLYLINES: "rupture",
    fmt.ISOCHRONE_OFFSETS: "rupture",
    **{template: "context" for template in (*_PLACES, *_LINES)},
}
"""When a dataset is present, for templates not always present."""

CONDITIONS: Final[Mapping[str, str]] = {
    "always": "Always present.",
    "curvilinear": "Present if and only if the root attribute curvilinear is true.",
    "rupture": "Present if and only if the /rupture group exists (a fields file "
    "was given to prepare).",
    "material_float": "Present if and only if the /material group exists (prepare "
    "found the volimages) and /material/surface_vs_code does not (a float-material "
    "store, written before DESIGN.md §31).",
    "material_codes": "Present if and only if /material/surface_vs_code exists (a "
    "code-material store, DESIGN.md §31).",
    "material_vs": "Present if and only if /material/vs exists.",
    "single_grid": "Present if and only if the root attribute grid_count is absent "
    "(a single-grid store).",
    "multi_grid": "Present if and only if the root attribute grid_count exists (a "
    "multi-grid store, format 3, DESIGN.md §32); per grid as the grid field's "
    "domain says.",
    "material_codes_single_grid": "material_codes and single_grid.",
    "slab_single_grid": "single_grid and the root attribute level0_nk exists (a "
    "level-0 slab, DESIGN.md §32.3).",
    "material_codes_multi_grid": "material_codes and multi_grid.",
    "context": "Present if and only if the /context group exists (geographic "
    "context was added). Line-kind datasets are optional per kind, but a kind "
    "present has all six.",
}
"""The presence conditions `WHEN` uses, described."""

DIMENSIONS: Final[Mapping[str, Mapping[str, Any]]] = {
    "nt": {
        "scope": "file",
        "source": {"dataset_length": fmt.TIME_FRAME_S},
        "doc": "Stored frames.",
    },
    "ni": {
        "scope": "file",
        "source": {"root_attr": fmt.ATTR_SHAPE, "index": 0},
        "doc": "Level-0 nodes along SW4 x.",
    },
    "nj": {
        "scope": "file",
        "source": {"root_attr": fmt.ATTR_SHAPE, "index": 1},
        "doc": "Level-0 nodes along SW4 y.",
    },
    "nk": {
        "scope": "file",
        "source": {"root_attr": fmt.ATTR_SHAPE, "index": 2},
        "doc": "Level-0 nodes along SW4 z.",
    },
    "ni_L": {
        "scope": "level",
        "source": {"level_of": "ni", "axis": 0},
        "doc": "Level-L nodes along SW4 x, ceil(ni / fi_L).",
    },
    "nj_L": {
        "scope": "level",
        "source": {"level_of": "nj", "axis": 1},
        "doc": "Level-L nodes along SW4 y, ceil(nj / fj_L).",
    },
    "nk_L": {
        "scope": "level",
        "source": {"level_of": "nk", "axis": 2},
        "doc": "Level-L nodes along SW4 z, ceil(nk / fk_L).",
    },
    "nkv_L": {
        "scope": "level",
        "source": {"level_of": "nk", "axis": 2, "level0_layout_key": "level0_nk"},
        "doc": "k extent of /vol{L}: nk_L, except the layout's level0_nk at level 0.",
    },
    "ni_N": {
        "scope": "file",
        "source": {"level_of": "ni", "axis": 0, "level_attr": "volume_finest_level"},
        "doc": "Nodes along SW4 x at the volume's finest level N.",
    },
    "nj_N": {
        "scope": "file",
        "source": {"level_of": "nj", "axis": 1, "level_attr": "volume_finest_level"},
        "doc": "Nodes along SW4 y at the volume's finest level N.",
    },
    "nk_N": {
        "scope": "file",
        "source": {"level_of": "nk", "axis": 2, "level_attr": "volume_finest_level"},
        "doc": "Nodes along SW4 z at the volume's finest level N (full depth).",
    },
    **{
        f"n{axis}_g": {
            "scope": "grid",
            "source": {"group_attr": fmt.ATTR_SHAPE, "of": fmt.GRIDS_GROUP, "index": n},
            "doc": f"Level-0 nodes of a grid along SW4 {xyz} (its shape attribute).",
        }
        for n, (axis, xyz) in enumerate(zip("ijk", "xyz", strict=True))
    },
    **{
        f"n{axis}_gL": {
            "scope": "grid_level",
            "source": {
                "level_of": f"n{axis}_g",
                "axis": n,
                "factors_of": fmt.GRIDS_GROUP,
            },
            "doc": f"Level-L nodes of a grid along SW4 {xyz}, with the grid's factors.",
        }
        for n, (axis, xyz) in enumerate(zip("ij", "xy", strict=True))
    },
    **{
        f"n{axis}_gN": {
            "scope": "grid",
            "source": {
                "level_of": f"n{axis}_g",
                "axis": n,
                "factors_of": fmt.GRIDS_GROUP,
                "level_attr": "volume_finest_level",
            },
            "doc": f"Nodes of a grid along SW4 {xyz} at its volume_finest_level.",
        }
        for n, (axis, xyz) in enumerate(zip("ijk", "xyz", strict=True))
    },
    "nkv_gL": {
        "scope": "grid_level",
        "source": {
            "level_of": "nk_g",
            "axis": 2,
            "factors_of": fmt.GRIDS_GROUP,
            "level0_layout_key": "level0_nk",
        },
        "doc": "k extent of a grid's vol{L} and Vs codes: nk_gL, except its layout's "
        "level0_nk at level 0.",
    },
    "nk_slab": {
        "scope": "file",
        "source": {"root_attr": fmt.ATTR_LEVEL0_NK},
        "doc": "Level-0 slab layers (root attribute level0_nk).",
    },
    "nk_slab_g": {
        "scope": "grid",
        "source": {"group_attr": fmt.ATTR_LEVEL0_NK, "of": fmt.GRIDS_GROUP},
        "doc": "Level-0 slab layers of a grid (its level0_nk).",
    },
    "nr": {
        "scope": "file",
        "source": {"dataset_length": fmt.RUPTURE_SLIP_TIME_S},
        "doc": "Slip frames.",
    },
    "nm": {
        "scope": "file",
        "source": {"dataset_length": fmt.MOMENT_RATE_TIME_S},
        "doc": "Moment-rate samples.",
    },
    "Nc": {
        "scope": "segment",
        "source": {"dataset_length": fmt.SEGMENT_CELL_IJ},
        "doc": "Occupied cells of a rupture segment.",
    },
    "nlines": {
        "scope": "segment",
        "source": {"dataset_length": fmt.ISOCHRONE_LEVEL_S},
        "doc": "Isochrone polylines of a segment.",
    },
    "P": {
        "scope": "segment",
        "source": {"free": True},
        "doc": "Isochrone vertices of a segment, all polylines together.",
    },
    "npl": {
        "scope": "file",
        "source": {"dataset_length": fmt.PLACE_KIND},
        "doc": "Context places.",
    },
    "nbp": {
        "scope": "file",
        "source": {"free": True},
        "doc": "Bytes of all context place names.",
    },
    "nf": {
        "scope": "line_kind",
        "source": {"dataset_length": fmt.LINE_CLOSED},
        "doc": "Features of one context line kind.",
    },
    "nv": {
        "scope": "line_kind",
        "source": {"free": True},
        "doc": "Vertices of one context line kind, all features together.",
    },
    "nbl": {
        "scope": "line_kind",
        "source": {"free": True},
        "doc": "Bytes of the feature names of one context line kind.",
    },
}
"""Every dimension symbol of `fmt.DATASET_SHAPES`. ``scope`` says where a
symbol is constant: the whole file, one level (field ``level``) or one segment
(field ``segment``) or one context line kind (field ``line_kind``). ``source`` says how to find its value: the length of a
dataset (filled with the same fields), an element of a root attribute, the
level-L extent ``ceil(n / f)`` of a level-0 symbol with the level's factor
along ``axis`` (from the pyramid rule; the level is the ``level`` field, or
the root attribute ``level_attr``, 0 when absent), optionally replaced at
level 0 by a key of the layout attribute, or ``free`` (bound by the first dataset that
uses it, then checked against the others). Per-grid symbols (scope ``grid``,
or ``grid_level`` for one grid and level) read ``group_attr`` of the group
``of`` names, and ``factors_of`` takes the pyramid factors (and with
``level_attr`` the level) of that group instead of the root."""

ATTR_UNITS_OF: Final[Mapping[str, str | None]] = {
    fmt.ATTR_H_M: fmt.UNITS_METRES,
    fmt.ATTR_SOURCE_H_M: fmt.UNITS_METRES,
    fmt.ATTR_ORIGIN_M: fmt.UNITS_METRES,
    fmt.ATTR_AZIMUTH_DEG: "deg",
    fmt.ATTR_LON_LAT_ORIGIN: "deg",
    fmt.ATTR_SOLVER_DT_S: fmt.UNITS_SECONDS,
    fmt.ATTR_FRAME_DT_S: fmt.UNITS_SECONDS,
    fmt.ATTR_F_MAX_HZ: "Hz",
    fmt.ATTR_COMPRESSION_RATIO: fmt.UNITS_DIMENSIONLESS,
    fmt.STATS_KEY: fmt.UNITS_VELOCITY,
    fmt.SURFACE_STATS_KEY: fmt.UNITS_VELOCITY,
    fmt.DISPLAY_KEY: fmt.UNITS_VELOCITY,
    fmt.SURFACE_DISPLAY_KEY: fmt.UNITS_VELOCITY,
    fmt.ATTR_HYPOCENTRE_WORLD_KM: fmt.UNITS_KM,
    fmt.ATTR_M0_GENERATOR_NM: "N m",
    fmt.ATTR_M0_SW4_NM: "N m",
    fmt.ATTR_PULSE_DT_S: fmt.UNITS_SECONDS,
    fmt.ATTR_SLIP_MAX_M: fmt.UNITS_METRES,
    fmt.ATTR_CONTEXT_PLACE_MARGIN_KM: fmt.UNITS_KM,
    fmt.ATTR_CONTEXT_TOLERANCE_KM: fmt.UNITS_KM,
    fmt.ATTR_VREF: fmt.UNITS_VELOCITY,
    fmt.ATTR_VCLIP: fmt.UNITS_VELOCITY,
    fmt.ATTR_DECADES: fmt.UNITS_DIMENSIONLESS,
    fmt.ATTR_INPUT_TOLERANCE: fmt.UNITS_VELOCITY,
    fmt.ATTR_VP_MAX: fmt.UNITS_VELOCITY,
    fmt.ATTR_Z_FIRST_M: fmt.UNITS_METRES,
    fmt.ATTR_SLAB_DEPTH_M: fmt.UNITS_METRES,
    fmt.ATTR_Z_LAST_M: fmt.UNITS_METRES,
    fmt.ATTR_DEPTH_TOP_M: fmt.UNITS_METRES,
    fmt.ATTR_DEPTH_BOTTOM_M: fmt.UNITS_METRES,
    fmt.ATTR_LAYER_FIT_ERROR_M: fmt.UNITS_METRES,
    fmt.ATTR_TOP_SURFACE_FIT_ERROR_M: fmt.UNITS_METRES,
    "p1": "{dataset}",
    "p99": "{dataset}",
    "min": "{dataset}",
    "max": "{dataset}",
}
"""Unit of each float attribute (attributes carry no ``units`` of their own).
``"{dataset}"`` means the unit of the dataset holding it."""

ATTR_CONSTRAINTS: Final[Mapping[str, Mapping[str, Any]]] = {
    fmt.ATTR_FORMAT_VERSION: {"in": "readers_accept"},
    fmt.ATTR_WORLD_FRAME: {"equals": fmt.WORLD_FRAME},
    fmt.ATTR_F_MAX_SOURCE: {"enum": "f_max_sources"},
    fmt.ATTR_LEVELS: {"rule": "pyramid_levels"},
    fmt.ATTR_VOLUME_FINEST_LEVEL: {"rule": "volume_finest_level"},
    fmt.ATTR_SHAPE: {"min": 1},
    fmt.ATTR_H_M: {"exclusive_min": 0},
    fmt.ATTR_SOURCE_H_M: {"exclusive_min": 0},
    fmt.ATTR_SOURCE_FACTORS: {"min": 1},
    fmt.ATTR_CODEC: {"rule": "codec"},
    fmt.ATTR_CODE_STEP: {"enum": "code_steps"},
    fmt.ATTR_DUMP_INTERVAL: {"min": 1},
    fmt.ATTR_TIME_STRIDE: {"min": 1},
    fmt.ATTR_TIME_AGGREGATE: {"enum": "time_aggregates"},
    fmt.ATTR_INPUT_TOLERANCE: {"min": 0},
    fmt.ATTR_COMPANDING: {"equals": fmt.COMPANDING_LOG},
    fmt.ATTR_DECADES: {"exclusive_min": 0},
    fmt.ATTR_BITS: {"equals": fmt.BITS},
    fmt.ATTR_FORMULA: {"equals": fmt.COMPANDING_FORMULA},
    fmt.ATTR_PREDICTOR: {"enum": "predictors"},
    fmt.ATTR_VREF: {"exclusive_min": 0},
    fmt.ATTR_FACTORS: {"min": 1},
    fmt.ATTR_CONTEXT_PLACE_MARGIN_KM: {"min": 0},
    fmt.ATTR_CONTEXT_TOLERANCE_KM: {"min": 0},
    fmt.ATTR_GRID_COUNT: {"min": 2},
    fmt.ATTR_LEVEL0_NK: {"min": 1},
    fmt.ATTR_INTERFACE_LAYER: {"equals": fmt.INTERFACE_LAYER_UPPER},
    fmt.ATTR_SOURCE_K_DROPPED: {"min": 0},
    fmt.ATTR_SOURCE_INDEX_START: {"min": 1},
}
"""Value constraints on attributes, beyond their type: membership of a list
or enum, equality, a lower bound (``min`` inclusive, ``exclusive_min``
exclusive, element-wise for arrays) or a named rule of ``invariants``."""

ATTR_TYPE_GRAMMAR: Final[Mapping[str, str]] = {
    "int": "Integer scalar. h5py writes a Python int as <i8; readers accept any "
    "integer width.",
    "float": "Floating-point scalar, written as <f8.",
    "bool": "Boolean scalar. h5py writes numpy.bool_ as an HDF5 enum over int8 "
    "(FALSE = 0, TRUE = 1).",
    "str": "Variable-length UTF-8 string scalar (h5py's default for a Python str).",
    "json": "A str attribute holding one JSON object.",
    "int[N]": "1-D integer array of exactly N elements (<i8).",
    "float[N]": "1-D float array of exactly N elements (<f8).",
}
"""The attribute type vocabulary of `fmt.ATTR_TYPES` and how each is stored."""

DATASET_CLASSES: Final[Mapping[str, str]] = {
    fmt.TIME_FRAME_S: "time",
    fmt.VOLUME: "volume",
    fmt.SURFACE: "surface",
    fmt.PEAK: "peak",
    fmt.SURFACE_PEAK: "surface_peak",
    fmt.FRAME_MAX: "frame_max",
    fmt.MATERIAL: "material",
    fmt.MATERIAL_VS_LEVEL: "material_level",
    fmt.MATERIAL_VS_CODE: "material_code",
    fmt.MATERIAL_VS_SURFACE_CODE: "material_code",
    fmt.GRID_SURFACE_ELEVATION_M: "grid",
    fmt.GRID_LAYER_DEPTH_M: "grid",
    fmt.GRID_LAYER_WEIGHT: "grid",
    fmt.GRIDS_VOLUME: "volume",
    fmt.GRIDS_PEAK: "peak",
    fmt.PEAK_LEVEL0: "peak_level0",
    fmt.GRIDS_PEAK_LEVEL0: "peak_level0",
    fmt.GRIDS_MATERIAL_VS_CODE: "material_code",
    fmt.GRIDS_LAYER_DEPTH_M: "grid",
    fmt.GRIDS_LAYER_WEIGHT: "grid",
    fmt.GRIDS_SURFACE_ELEVATION_M: "grid",
    fmt.LUT: "lut",
    fmt.SEGMENT_QUAD_VERTICES_KM: "rupture_segment",
    fmt.SEGMENT_TRIANGLES: "rupture_segment",
    fmt.SEGMENT_CELL_IJ: "rupture_segment",
    fmt.SEGMENT_SLIP_M: "rupture_segment",
    fmt.SEGMENT_FINAL_SLIP_M: "rupture_segment",
    fmt.SEGMENT_ONSET_S: "rupture_segment",
    fmt.RUPTURE_SLIP_TIME_S: "rupture",
    fmt.MOMENT_RATE_TIME_S: "rupture",
    fmt.MOMENT_RATE: "rupture",
    fmt.ISOCHRONE_LEVEL_S: "isochrone",
    fmt.ISOCHRONE_POLYLINES: "isochrone",
    fmt.ISOCHRONE_OFFSETS: "isochrone",
    **{template: "context_places" for template in _PLACES},
    **{template: "context_lines" for template in _LINES},
}
"""A coarse class of each dataset template, for grouping in readers. The
classes ``volume``, ``surface``, ``peak``, ``peak_level0`` and
``surface_peak`` are coded."""

CODED_CLASSES: Final = {
    "volume": {
        "chunk": fmt.VOLUME_CHUNK,
        "time_axis": True,
        "spatial_rank": 3,
    },
    "surface": {
        "chunk": fmt.SURFACE_CHUNK,
        "time_axis": True,
        "spatial_rank": 2,
    },
    "peak": {
        "chunk": fmt.PEAK_CHUNK,
        "time_axis": False,
        "spatial_rank": 3,
        "code_step": 1,
    },
    "peak_level0": {
        "chunk": fmt.PEAK_CHUNK,
        "time_axis": False,
        "spatial_rank": 3,
        "code_step": 1,
    },
    "surface_peak": {
        "chunk": fmt.SURFACE_PEAK_CHUNK,
        "time_axis": False,
        "spatial_rank": 2,
        "code_step": 1,
    },
}
"""Chunk rule, time axis, spatial rank (3 with a k axis) and, for the peaks,
the only allowed code step of each coded dataset class."""

ISOCHRONES: Final = fmt.RUPTURE_ISOCHRONES
"""The isochrone group, ``/rupture/isochrones``."""

GROUP_CONSTANTS: Final = (
    "GRIDS_GROUP",
    "STATS",
    "DISPLAY",
    "RUPTURE",
    "RUPTURE_SEGMENTS",
    "RUPTURE_ISOCHRONES",
    "CONTEXT",
    "CONTEXT_PLACES",
    "CONTEXT_LINES",
)
"""format.py constants naming groups (path templates), carried into the
schema's ``groups``."""

TRACK_ORDER_GROUPS: Final = (fmt.RUPTURE_SEGMENTS, ISOCHRONES)
"""Groups created with ``track_order=True``, whose members iterate in
creation order (DESIGN.md §4.1)."""

INVARIANTS: Final[Mapping[str, str]] = {
    "pyramid_levels": "levels equals the number of levels pyramid.rule gives "
    "the root shape with the layout's pyramid_max_values; level factors follow "
    "the same rule.",
    "layout": "The layout attribute's shape, factors, time_stride and "
    "time_aggregate agree with the root attributes; level0_nk equals the root "
    "attribute level0_nk when present (a slab), else nk; "
    "time_aggregate none has time_stride 1.",
    "source_spacing": "h_m equals source_h_m x source_factors[0] (relative "
    "tolerance 1e-9); every source factor is a power of two.",
    "volume_finest_level": "0 <= volume_finest_level < levels (absent: 0); "
    "/vol{L}/mag and /material/vol{L}/vs_code exist for volume_finest_level <= L "
    "< levels only, and /peak/mag has that level's extents and factors.",
    "frame_dt": "frame_dt_s equals time_stride x dump_interval x solver_dt_s "
    "(relative tolerance 1e-12).",
    "frame_times": "/time/frame_s[n] equals (n + 1) x time_stride x "
    "dump_interval x solver_dt_s, the time of the last SW4 frame of window n, "
    "for every n but the last; the last window may be partial, so its time is "
    "above the previous one's and at most that (relative tolerance 1e-9).",
    "coded_attrs": "Every coded dataset has vref, vclip and decades equal to "
    "the others', 0 < decades <= companding.decades (the noise-aware floor "
    "vref x 10^-decades), vclip > vref x 10^-decades, factors equal to its "
    "level's (fk = 1 "
    "for surfaces, (1, 1, 1) for the surface peak, volume_finest_level's for "
    "the peak), a codec valid for its class's spatial rank (layout.codec_stages, "
    "no kdiff without a k axis), the predictor of that codec "
    "(layout.legacy_predictors, else 'codec') and a code step of enums.code_steps "
    "(absent means 1; the class's code_step if it has one). Vs codes have a valid "
    "codec too (absent means zstd).",
    "isochrone_offsets": "Each segment's offsets start at 0, never decrease "
    "and end at P.",
    "triangle_indices": "Each segment's triangles index vertices below 4 Nc.",
    "segments_match": "/rupture/isochrones has the same members as /rupture/segments.",
    "hypocentre_segment": "The /rupture attribute hypocentre_segment names a "
    "member of /rupture/segments.",
    "codec": "Each dataset has exactly one filter: zstd at layout.codecs.zstd.level "
    "for coded datasets and Vs codes, gzip at its level otherwise (empty datasets none).",
    "chunks": "Coded datasets are chunked as their class's rule, clipped to the extent.",
    "chunk_tables": "Every coded dataset has a table at "
    "layout.chunk_table.prefix + its path, of layout.chunk_table.dtype and "
    "shape (frames, chunks per frame, 2), frames = 1 for peaks.",
    "context_offsets": "In /context, every name_offsets and offsets array "
    "starts at 0, never decreases and ends at the length of its byte or vertex "
    "array; every name is valid UTF-8; a closed feature has at least 4 vertices "
    "and ends where it starts; each line kind present has all its datasets.",
    "context_codes": "/context places kind indexes context_place_kinds; every "
    "source dataset indexes the sources list of the /context attribute "
    "sources; closed flags are 0 or 1.",
    "no_unexpected_datasets": "Every dataset in the file is an instance of a "
    "template of datasets, or a chunk table.",
    "grids": "Multi-grid stores (grid_count present, format_version 3): every "
    "/grids/{grid} group's levels and layout follow the pyramid rule for its "
    "shape, 0 <= volume_finest_level < levels, h_m = source_h_m x "
    "source_factors[0]; grid 0's shape, h_m, levels, layout and "
    "volume_finest_level equal the root's; depth_top_m < depth_bottom_m and "
    "depth_top_m of grid n + 1 equals depth_bottom_m of grid n; source_k_dropped "
    "is 0 for grid 0 and 1 below; a curvilinear grid's surface_elevation names "
    "an existing (ni, nj) dataset of its shape; a grid's layout level0_nk equals "
    "its level0_nk when present, else its nk. A single-grid store has "
    "format_version 2.",
    "slab": "level0_nk (root or grid) is at most nk and only present with "
    "volume_finest_level > 0; vol0, the level-0 Vs codes and peak/{field}_level0 "
    "then have level0_nk layers (checked through nkv_L, nkv_gL, nk_slab, nk_slab_g).",
}
"""Rules a valid store satisfies beyond names, types and shapes, by id;
`validate_store` checks every one."""

_TEMPLATE_RE: Final = re.compile(
    r"^(?:(?P<factor>\d+)\*)?(?P<symbol>[A-Za-z_]+)(?:\+(?P<offset>\d+))?$"
)


# ==========================================================================
# Building the schema
# ==========================================================================


def _docstrings() -> dict[str, str]:
    """Attribute docstrings of format.py's module constants, whitespace folded."""
    tree = ast.parse(inspect.getsource(fmt))
    docs: dict[str, str] = {}
    body = tree.body
    for node, following in itertools.pairwise(body):
        target = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target = node.target.id
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            target = node.targets[0].id
        if (
            target is not None
            and isinstance(following, ast.Expr)
            and isinstance(following.value, ast.Constant)
            and isinstance(following.value.value, str)
        ):
            docs[target] = " ".join(following.value.value.split())
    return docs


def _constant_names() -> dict[str, str]:
    """format.py constant names of path templates and attribute names, by value."""
    names: dict[str, str] = {}
    for name, value in vars(fmt).items():
        if not (name.isupper() and isinstance(value, str)):
            continue
        if value.startswith("/") or name.startswith("ATTR_") or name.endswith("_KEY"):
            names.setdefault(value, name)
    return names


def _jsonable(value: object) -> object:
    """``value`` with tuples as lists and mappings as dicts, recursively."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    return value


def _fields(template: str) -> list[str]:
    """The format fields of a template, in order of appearance."""
    return [f for _, f, _, _ in string.Formatter().parse(template) if f]


def shape_term(dim: str | int) -> dict[str, Any]:
    """Parse one entry of a `fmt.DATASET_SHAPES` shape.

    Parameters
    ----------
    dim : str or int
        An integer, a dimension symbol, ``"m*symbol"`` or ``"symbol+a"``.

    Returns
    -------
    dict[str, Any]
        ``{"const": n}`` for an integer, else ``{"symbol": s, "factor": m,
        "offset": a}``: the extent is ``m x value(s) + a``.

    Raises
    ------
    ValueError
        If `dim` is neither form.
    """
    if isinstance(dim, int):
        return {"const": dim}
    match = _TEMPLATE_RE.match(dim)
    if match is None:
        raise ValueError(f"Cannot parse the shape entry {dim!r}.")
    return {
        "symbol": match["symbol"],
        "factor": int(match["factor"] or 1),
        "offset": int(match["offset"] or 0),
    }


def _attr_entry(
    name: str,
    required: bool,
    docs: Mapping[str, str],
    constants: Mapping[str, str],
    fields: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The schema entry of one attribute."""
    constant = constants.get(name)
    if constant:
        doc = docs.get(constant, "")
    elif name in fmt.MATERIAL_ATTRS:
        doc = docs["MATERIAL_ATTRS"]
    else:  # pragma: no cover (every attribute is named above)
        doc = ""
    return {
        "name": name,
        "constant": constant,
        "type": fmt.ATTR_TYPES[name],
        "required": required,
        "units": ATTR_UNITS_OF.get(name),
        "constraint": _jsonable(ATTR_CONSTRAINTS.get(name)),
        "fields": _jsonable(fields or {}),
        "doc": doc,
    }


def _enums() -> dict[str, list[str] | list[int]]:
    """The schema's enums, from format.py's name tuples."""
    return {
        "fields": list(fmt.FIELDS),
        "display_kinds": list(fmt.STORED_DISPLAY_KINDS),
        "lut_names": list(fmt.LUT_NAMES),
        "moment_rate_curves": list(fmt.MOMENT_RATE_CURVES),
        "stats_measures": list(fmt.STATS_MEASURES),
        "stats_statistics": list(fmt.STATS_STATISTICS),
        "material_names": list(fmt.MATERIAL_NAMES),
        "material_attrs": list(fmt.MATERIAL_ATTRS),
        "f_max_sources": list(fmt.F_MAX_SOURCES),
        "time_aggregates": list(fmt.TIME_AGGREGATES),
        "predictors": [
            fmt.PREDICTOR_K_DIFFERENCE,
            fmt.PREDICTOR_NONE,
            fmt.PREDICTOR_CODEC,
        ],
        "codecs": list(fmt.CODECS),
        "codec_stages": list(fmt.CODEC_STAGES),
        "code_steps": list(fmt.CODE_STEPS),
        "chunk_table_columns": list(fmt.CHUNK_TABLE_COLUMNS),
        "context_place_kinds": list(fmt.CONTEXT_PLACE_KINDS),
        "context_line_kinds": list(fmt.CONTEXT_LINE_KINDS),
    }


def _units(template: str) -> tuple[str, dict[str, str] | None]:
    """A dataset's units string and, if it depends on a field, its values."""
    if template == fmt.MATERIAL:
        values = {
            name: fmt.DATASET_UNITS[template.format(name=name)]
            for name in fmt.MATERIAL_NAMES
        }
        return "{name}", values
    return fmt.DATASET_UNITS[template], None


def _codec(template: str) -> str:
    """The codec of a dataset template."""
    zstd = (
        *fmt.CODED_DATASETS,
        fmt.MATERIAL_VS_CODE,
        fmt.MATERIAL_VS_SURFACE_CODE,
        fmt.GRIDS_MATERIAL_VS_CODE,
    )
    return "zstd" if template in zstd else "gzip"


def _dataset_attrs(
    template: str, docs: Mapping[str, str], constants: Mapping[str, str]
) -> list[dict[str, Any]]:
    """The attributes of a dataset template."""
    attrs = [_attr_entry(fmt.ATTR_UNITS, True, docs, constants)]
    if template in fmt.CODED_DATASETS:
        attrs += [_attr_entry(a, True, docs, constants) for a in fmt.CODED_ATTRS]
        attrs.append(_attr_entry(fmt.ATTR_CODE_STEP, False, docs, constants))
    if template == fmt.MATERIAL:
        attrs += [_attr_entry(a, True, docs, constants) for a in fmt.MATERIAL_ATTRS]
    if template in (
        fmt.MATERIAL_VS_CODE,
        fmt.MATERIAL_VS_SURFACE_CODE,
        fmt.GRIDS_MATERIAL_VS_CODE,
    ):
        attrs += [
            _attr_entry(a, True, docs, constants)
            for a in (*fmt.MATERIAL_ATTRS, fmt.ATTR_VP_MAX)
        ]
        attrs.append(_attr_entry(fmt.ATTR_CODEC, False, docs, constants))
    return attrs


def _datasets(
    docs: Mapping[str, str], constants: Mapping[str, str]
) -> list[dict[str, Any]]:
    """The schema's dataset entries, in format.py's table order."""
    entries = []
    for template, dtype in fmt.DATASET_DTYPES.items():
        units, units_values = _units(template)
        shape = fmt.DATASET_SHAPES[template]
        constant = constants[template]
        entries.append(
            {
                "template": template,
                "constant": constant,
                "class": DATASET_CLASSES[template],
                "fields": _jsonable(FIELD_DOMAINS[template]),
                "when": WHEN.get(template, "always"),
                "dtype": dtype,
                "units": units,
                "units_values": units_values,
                "shape": list(shape),
                "shape_terms": [shape_term(d) for d in shape],
                "codec": _codec(template),
                "attrs": _dataset_attrs(template, docs, constants),
                "doc": docs.get(constant, ""),
            }
        )
    return entries


def _group_attrs(
    docs: Mapping[str, str], constants: Mapping[str, str]
) -> dict[str, dict[str, Any]]:
    """The groups that carry attributes, keyed by path template."""
    stats_fields = {
        "measure": _enum("stats_measures"),
        "statistic": _enum("stats_statistics"),
    }
    kind_fields = {"kind": _enum("display_kinds")}
    return {
        fmt.GRIDS_GROUP: {
            "constant": "GRIDS_GROUP",
            "fields": {"grid": _jsonable(_GRID)},
            "when": "multi_grid",
            "attrs": [_attr_entry(a, True, docs, constants) for a in fmt.GRID_ATTRS]
            + [_attr_entry(a, False, docs, constants) for a in fmt.GRID_ATTRS_OPTIONAL]
            + [_attr_entry(fmt.STATS_KEY, True, docs, constants, stats_fields)],
            "doc": docs["GRIDS_GROUP"],
        },
        fmt.STATS: {
            "constant": "STATS",
            "fields": {},
            "when": "always",
            "attrs": [
                _attr_entry(fmt.STATS_KEY, True, docs, constants, stats_fields),
                _attr_entry(fmt.SURFACE_STATS_KEY, True, docs, constants, stats_fields),
            ],
            "doc": docs["STATS"],
        },
        fmt.DISPLAY: {
            "constant": "DISPLAY",
            "fields": {},
            "when": "always",
            "attrs": [
                _attr_entry(fmt.DISPLAY_KEY, True, docs, constants, kind_fields),
                _attr_entry(
                    fmt.SURFACE_DISPLAY_KEY, True, docs, constants, kind_fields
                ),
            ],
            "doc": docs["DISPLAY"],
        },
        fmt.RUPTURE: {
            "constant": "RUPTURE",
            "fields": {},
            "when": "rupture",
            "attrs": [_attr_entry(a, True, docs, constants) for a in fmt.RUPTURE_ATTRS],
            "doc": docs["RUPTURE"],
        },
        fmt.CONTEXT: {
            "constant": "CONTEXT",
            "fields": {},
            "when": "context",
            "attrs": [_attr_entry(a, True, docs, constants) for a in fmt.CONTEXT_ATTRS],
            "doc": docs["CONTEXT"],
        },
    }


def _root_attrs(
    docs: Mapping[str, str], constants: Mapping[str, str]
) -> list[dict[str, Any]]:
    """The root attribute entries, required first in format.py order."""
    optional = (
        fmt.ATTR_PREPARE_OPTIONS,
        fmt.ATTR_COMPRESSION_RATIO,
        fmt.ATTR_VOLUME_FINEST_LEVEL,
        fmt.ATTR_GRID_COUNT,
        fmt.ATTR_INTERFACE_LAYER,
        fmt.ATTR_LEVEL0_NK,
        fmt.ATTR_SLAB_DEPTH_M,
    )
    return [_attr_entry(a, True, docs, constants) for a in fmt.ROOT_ATTRS] + [
        _attr_entry(a, False, docs, constants) for a in optional
    ]


_DESCRIPTION: Final = {
    "schema_version": "Version of this JSON's structure; independent of "
    "format_version.",
    "format_version": "The store format version this schema describes (root "
    "attribute format_version of the stores prepare writes).",
    "readers_accept": "Store format versions a reader built from this schema "
    "accepts; refuse any other.",
    "generated_from": "Python modules this file is generated from; edit those, "
    "never this file.",
    "file": "File-level conventions: suffix, h5py libver, byte order, world "
    "frame string, name of the units attribute, wavefield axis order, groups "
    "created with track_order.",
    "units": "Named unit strings of format.py.",
    "attr_types": "The attribute type vocabulary and how each is stored in HDF5.",
    "enums": "Closed sets of names: fields, stored display kinds, LUT names, "
    "moment-rate curves, statistics, materials, predictors.",
    "groups": "format.py constants naming groups, by constant name: their path "
    "templates.",
    "keys": "Attribute-name templates of the statistics and display groups.",
    "conditions": "Presence conditions used by 'when'.",
    "dimensions": "Dimension symbols of dataset shapes: scope (file, level, "
    "segment, line_kind, grid, grid_level) and source (dataset_length of a template filled with the same "
    "fields; root_attr element; level_of a level-0 symbol, ceil(n / f) with "
    "the level's factor along axis, optionally the layout key at level 0; "
    "free, bound by first use).",
    "pyramid": "The pyramid rule: per-axis halving while the axis keeps "
    "min_extent nodes, up to the first level with at most max_values nodes "
    "(the store's layout records the bound it used); a grid below the top of a "
    "multi-grid store also halves until its volume_finest_level exists "
    "(DESIGN.md §33.3).",
    "companding": "The log companding of every coded dataset: decades, bits, "
    "formula, and how vref and vclip are chosen.",
    "root_attrs": "Root attributes: name, format.py constant, type, required, "
    "units (null for non-float), constraint, doc.",
    "group_attrs": "Groups carrying attributes, keyed by path template: fields "
    "of the template, presence ('when'), attributes. An attribute name with "
    "fields is a template expanded over them.",
    "datasets": "Every dataset template: format.py constant, class, fields and "
    "their domains, presence ('when'), dtype (NumPy string), units (a string, "
    "or '{field}' with units_values giving the unit per field value), symbolic "
    "shape and its parsed shape_terms (const, or factor x symbol + offset), "
    "codec, attributes, doc.",
    "invariants": "Rules beyond names, types and shapes, by id.",
    "layout": "Physical layout: codecs, chunk rules and predictor of each coded "
    "class, chunk tables.",
}


def build() -> dict[str, Any]:
    """Build the schema from `format.py`.

    Returns
    -------
    dict[str, Any]
        The schema, JSON-serialisable (lists, dicts, str, int, float, bool,
        None). Pure: the same format.py gives the same dict.
    """
    docs = _docstrings()
    constants = _constant_names()
    return {
        "schema_version": SCHEMA_VERSION,
        "format_version": fmt.FORMAT_VERSION,
        "readers_accept": list(READERS_ACCEPT),
        "generated_from": list(GENERATED_FROM),
        "description": _DESCRIPTION,
        "file": {
            "suffix": fmt.FILE_SUFFIX,
            "libver": list(fmt.LIBVER),
            "byte_order": "little",
            "world_frame": fmt.WORLD_FRAME,
            "units_attr": fmt.ATTR_UNITS,
            "wavefield_axis_order": ["t", "i", "j", "k"],
            "track_order_groups": list(TRACK_ORDER_GROUPS),
        },
        "groups": {name: getattr(fmt, name) for name in GROUP_CONSTANTS},
        "units": {
            "named": {
                name: value
                for name, value in vars(fmt).items()
                if name.startswith("UNITS_") and isinstance(value, str)
            },
        },
        "attr_types": dict(ATTR_TYPE_GRAMMAR),
        "enums": _enums(),
        "keys": {
            "stats": fmt.STATS_KEY,
            "surface_stats": fmt.SURFACE_STATS_KEY,
            "display": fmt.DISPLAY_KEY,
            "surface_display": fmt.SURFACE_DISPLAY_KEY,
        },
        "conditions": dict(CONDITIONS),
        "dimensions": _jsonable(DIMENSIONS),
        "pyramid": {
            "min_extent": fmt.PYRAMID_MIN_EXTENT,
            "max_values_default": fmt.PYRAMID_MAX_VALUES,
            "max_values_layout_key": "pyramid_max_values",
            "level_extent": "ceil(n / f) with the level's cumulative factor f",
            "level_origin_offset": "(f - 1) h / 2 per axis",
            "doc": docs["PYRAMID_MIN_EXTENT"] + " " + docs["PYRAMID_MAX_VALUES"],
        },
        "companding": {
            "kind": fmt.COMPANDING_LOG,
            "decades": fmt.DECADES,
            "decades_doc": " ".join(
                (inspect.getdoc(fmt.effective_decades) or "")
                .split("\n\nParameters")[0]
                .split()
            ),
            "bits": fmt.BITS,
            "formula": fmt.COMPANDING_FORMULA,
            "vref_percentile": fmt.VREF_PERCENTILE,
            "vclip_factor": fmt.VCLIP_FACTOR,
            "doc": " ".join(
                (inspect.getdoc(fmt.compand) or "").split("\n\nParameters")[0].split()
            ),
        },
        "root_attrs": _root_attrs(docs, constants),
        "group_attrs": _group_attrs(docs, constants),
        "datasets": _datasets(docs, constants),
        "invariants": dict(INVARIANTS),
        "layout": {
            "max_filters_per_dataset": 1,
            "codecs": {
                "zstd": {"filter_id": fmt.ZSTD_FILTER_ID, "level": fmt.ZSTD_LEVEL},
                "gzip": {"filter_id": fmt.GZIP_FILTER_ID, "level": fmt.GZIP_LEVEL},
            },
            "coded_classes": _jsonable(CODED_CLASSES),
            "predictors": {
                fmt.PREDICTOR_K_DIFFERENCE: docs["PREDICTOR_K_DIFFERENCE"],
                fmt.PREDICTOR_NONE: docs["PREDICTOR_NONE"],
                fmt.PREDICTOR_CODEC: docs["PREDICTOR_CODEC"],
            },
            "codec_stages": {
                "stages": list(fmt.CODEC_STAGES),
                "entropy": fmt.CODEC_ENTROPY,
                "doc": docs["CODEC_STAGES"],
            },
            "legacy_predictors": dict(fmt.LEGACY_PREDICTORS),
            "code_step_doc": docs["ATTR_CODE_STEP"],
            "chunk_table": {
                "prefix": fmt.CHUNK_TABLE_PREFIX,
                "dtype": fmt.CHUNK_TABLE_DTYPE,
                "shape": ["frames", "chunks_per_frame", 2],
                "columns": list(fmt.CHUNK_TABLE_COLUMNS),
                "units": fmt.UNITS_BYTES,
            },
            "presets": {
                "default": "Every SW4 frame (time_aggregate none).",
                "small": "One frame per 0.5 s window (time_stride = round(0.5 s / "
                "SW4 frame interval)) holding the per-node maximum of mag over "
                "the window (time_aggregate max); the last window may be partial.",
            },
        },
    }


def render(schema: Mapping[str, Any] | None = None) -> str:
    """The canonical text of a schema.

    Parameters
    ----------
    schema : Mapping[str, Any] or None, optional
        The schema; `build` by default.

    Returns
    -------
    str
        JSON with sorted keys, two-space indent, UTF-8 characters unescaped
        and a trailing newline.
    """
    schema = build() if schema is None else schema
    return json.dumps(schema, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def write(path: Path = DEFAULT_PATH) -> None:
    """Write the schema to a file.

    Parameters
    ----------
    path : Path, optional
        Destination, `DEFAULT_PATH` by default; parents are created.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(), encoding="utf-8", newline="\n")


def check(path: Path = DEFAULT_PATH) -> str | None:
    """Check that a schema file is up to date.

    Parameters
    ----------
    path : Path, optional
        The checked-in schema, `DEFAULT_PATH` by default.

    Returns
    -------
    str or None
        None if the file equals `render`'s output byte for byte, otherwise a
        message saying what differs and how to regenerate.
    """
    path = Path(path)
    hint = "regenerate it with `sim-vis-3d schema`."
    if not path.is_file():
        return f"{path} does not exist; {hint}"
    text = render()
    found = path.read_bytes()
    if found == text.encode("utf-8"):
        return None
    expected = text.splitlines()
    actual = found.decode("utf-8", errors="replace").splitlines()
    for number, (want, got) in enumerate(itertools.zip_longest(expected, actual), 1):
        if want != got:
            return (
                f"{path} is stale from line {number}: expected {want!r}, "
                f"found {got!r}; {hint}"
            )
    return f"{path} differs from the generated schema in line endings; {hint}"


# ==========================================================================
# Validating a store against the schema
# ==========================================================================


def _check_type(value: object, type_: str) -> str | None:
    """Why `value` is not of attribute type `type_`, or None if it is."""
    array = re.fullmatch(r"(int|float)\[(\d+)\]", type_)
    if array:
        kind = "iu" if array[1] == "int" else "f"
        length = int(array[2])
        if not (isinstance(value, np.ndarray) and value.ndim == 1):
            return f"is not a 1-D array (found {type(value).__name__})"
        if value.dtype.kind not in kind or len(value) != length:
            return f"is {value.dtype}[{len(value)}], not {type_}"
        return None
    match type_:
        case "int":
            ok = isinstance(value, (int, np.integer)) and not isinstance(
                value, (bool, np.bool_)
            )
        case "float":
            ok = isinstance(value, (float, np.floating))
        case "bool":
            ok = isinstance(value, (bool, np.bool_))
        case "str":
            ok = isinstance(value, str)
        case "json":
            if not isinstance(value, str):
                ok = False
            else:
                try:
                    ok = isinstance(json.loads(value), dict)
                except json.JSONDecodeError:
                    return "is not valid JSON"
        case _:
            return f"has unknown schema type {type_}"
    return None if ok else f"is {type(value).__name__}, not {type_}"


def _check_constraint(
    value: object, constraint: Mapping[str, Any] | None, schema: Mapping[str, Any]
) -> str | None:
    """Why `value` breaks `constraint`, or None if it does not."""
    if not constraint:
        return None
    if "in" in constraint and value not in schema[constraint["in"]]:
        return f"is {value!r}, not one of {schema[constraint['in']]}"
    if "enum" in constraint and value not in schema["enums"][constraint["enum"]]:
        return f"is {value!r}, not one of {schema['enums'][constraint['enum']]}"
    if "equals" in constraint and value != constraint["equals"]:
        return f"is {value!r}, not {constraint['equals']!r}"
    values = np.atleast_1d(np.asarray(value))
    if "min" in constraint and not np.all(values >= constraint["min"]):
        return f"is {value!r}, below {constraint['min']}"
    if "exclusive_min" in constraint and not np.all(
        values > constraint["exclusive_min"]
    ):
        return f"is {value!r}, not above {constraint['exclusive_min']}"
    return None


def _expand_name(
    template: str, fields: Mapping[str, Mapping[str, Any]], schema: Mapping[str, Any]
) -> Iterator[str]:
    """Every name an attribute-name template expands to over enum fields."""
    names = list(fields)
    choices = [schema["enums"][fields[n]["enum"]] for n in names]
    for values in itertools.product(*choices):
        yield template.format(**dict(zip(names, values, strict=True)))


def _pyramid_factors(
    shape: Sequence[int], min_extent: int, max_values: int, min_levels: int = 1
) -> list[tuple[int, ...]]:
    """Cumulative per-axis factors of every level the pyramid rule gives."""
    factors = [(1, 1, 1)]
    extent = [int(n) for n in shape]
    while math.prod(extent) > max_values or len(factors) < min_levels:
        step = [2 if -(-n // 2) >= min_extent else 1 for n in extent]
        if step == [1, 1, 1]:
            break
        extent = [-(-n // f) for n, f in zip(extent, step, strict=True)]
        factors.append(tuple(f * g for f, g in zip(factors[-1], step, strict=True)))
    return factors


class _Validator:
    """One run of `validate_store` over an open file."""

    def __init__(self, file: h5py.File, schema: Mapping[str, Any]) -> None:
        self.file = file
        self.schema = schema
        self.problems: list[str] = []
        self.expected: set[str] = set()
        self.dims: dict[tuple[object, ...], int] = {}
        self.root: dict[str, Any] = {}
        self.domains: dict[tuple[str, str, str], list[object]] = {}
        self.factors: list[tuple[int, ...]] = []
        self.finest_level = 0
        self.layout: dict[str, Any] = {}
        self.companding: tuple[float, float] | None = None
        self.decades: float | None = None
        self.grid_pyramids: dict[int, tuple[list[tuple[int, ...]], int] | None] = {}

    def problem(self, message: str) -> None:
        """Record a problem."""
        self.problems.append(message)

    # --- attributes -------------------------------------------------------

    def check_attrs(
        self,
        obj: h5py.Group | h5py.Dataset,
        entries: Sequence[Mapping[str, Any]],
        units: str | None = None,
    ) -> dict[str, Any]:
        """Check attributes of `obj` against schema entries; return their values."""
        values = {}
        for entry in entries:
            names = (
                list(_expand_name(entry["name"], entry["fields"], self.schema))
                if entry["fields"]
                else [entry["name"]]
            )
            for name in names:
                where = f"{obj.name} attribute {name}"
                if name not in obj.attrs:
                    if entry["required"]:
                        self.problem(f"{where} is missing.")
                    continue
                value = obj.attrs[name]
                reason = _check_type(value, entry["type"])
                if reason is None:
                    reason = _check_constraint(value, entry["constraint"], self.schema)
                if reason is not None:
                    self.problem(f"{where} {reason}.")
                    continue
                is_units = name == self.schema["file"]["units_attr"]
                if is_units and units is not None and value != units:
                    self.problem(f"{where} is {value!r}, not {units!r}.")
                values[name] = value
        return values

    def check_root(self) -> bool:
        """Check the root attributes; return whether shapes can be checked."""
        self.root = self.check_attrs(self.file, self.schema["root_attrs"])
        version = self.file.attrs.get("format_version")
        if version is not None and version not in self.schema["readers_accept"]:
            self.problem("Not checking further: the format version is not accepted.")
            return False
        if not {"shape", "levels", "layout"} <= self.root.keys():
            self.problem("Not checking further: no valid shape, levels and layout.")
            return False
        self.layout = json.loads(self.root["layout"])
        pyramid = self.schema["pyramid"]
        max_values = self.layout.get(pyramid["max_values_layout_key"])
        if not isinstance(max_values, int) or max_values < 1:
            self.problem(
                f"/ attribute layout has no valid {pyramid['max_values_layout_key']} "
                "(invariant layout)."
            )
            return False
        shape = [int(n) for n in self.root["shape"]]
        self.factors = _pyramid_factors(shape, pyramid["min_extent"], max_values)
        if int(self.root["levels"]) != len(self.factors):
            self.problem(
                f"/ attribute levels is {self.root['levels']}, but the pyramid "
                f"rule gives {len(self.factors)} for shape {tuple(shape)} "
                "(invariant pyramid_levels)."
            )
            return False
        self.finest_level = int(self.root.get(fmt.ATTR_VOLUME_FINEST_LEVEL, 0))
        if not 0 <= self.finest_level < len(self.factors):
            self.problem(
                f"/ attribute volume_finest_level is {self.finest_level}, not in"
                f" [0, {len(self.factors)}) (invariant volume_finest_level)."
            )
            return False
        level0_nk = self.layout.get("level0_nk")
        slab = self.root.get(fmt.ATTR_LEVEL0_NK)
        expected = {
            "shape": shape,
            "factors": [list(f) for f in self.factors],
            "time_stride": self.root.get("time_stride"),
            "time_aggregate": self.root.get("time_aggregate"),
        }
        for key, value in expected.items():
            if self.layout.get(key) != value:
                self.problem(
                    f"/ attribute layout {key} is {self.layout.get(key)!r}, not "
                    f"{value!r} (invariant layout)."
                )
        if self.root.get("time_aggregate") == "none" and self.root.get(
            "time_stride"
        ) not in (1, None):
            self.problem(
                "/ attribute time_aggregate none needs time_stride 1 (invariant layout)."
            )
        expected_nk = shape[2] if slab is None else int(slab)
        if level0_nk != expected_nk:
            self.problem(
                f"/ attribute layout level0_nk {level0_nk!r} is not {expected_nk}"
                " (nk, or level0_nk with a slab)."
            )
            return False
        if slab is not None and not (int(slab) <= shape[2] and self.finest_level > 0):
            self.problem(
                f"/ attribute level0_nk {slab} needs volume_finest_level > 0 and at"
                f" most nk = {shape[2]} (invariant slab)."
            )
        return True

    # --- presence and field expansion ---------------------------------------

    def present(self, when: str) -> bool:
        """Whether a presence condition holds in this file."""
        multi = fmt.ATTR_GRID_COUNT in self.root
        match when:
            case "always":
                return True
            case "single_grid":
                return not multi
            case "slab_single_grid":
                return not multi and fmt.ATTR_LEVEL0_NK in self.root
            case "multi_grid":
                return multi
            case "material_codes_single_grid":
                return fmt.MATERIAL_VS_SURFACE_CODE in self.file and not multi
            case "material_codes_multi_grid":
                return fmt.MATERIAL_VS_SURFACE_CODE in self.file and multi
            case "curvilinear":
                return bool(self.root.get("curvilinear", False))
            case "rupture":
                return "/rupture" in self.file
            case "material_float":
                return (
                    "/material" in self.file
                    and fmt.MATERIAL_VS_SURFACE_CODE not in self.file
                )
            case "material_codes":
                return fmt.MATERIAL_VS_SURFACE_CODE in self.file
            case "material_vs":
                return "/material/vs" in self.file
            case "context":
                return fmt.CONTEXT in self.file
        raise ValueError(f"Unknown presence condition {when!r}.")

    def domain(
        self, field: str, spec: Mapping[str, Any], binding: Mapping[str, object]
    ) -> list[object]:
        """The values a field takes in this file, computed once per field (and group)."""
        group = spec.get("attrs_of")
        scope = group.format(**binding) if group else ""
        key = (field, json.dumps(spec, sort_keys=True), scope)
        if key not in self.domains:
            self.domains[key] = self.find_domain(field, spec, scope)
        return self.domains[key]

    def grid_group(self, grid: object) -> h5py.Group | None:
        """The ``/grids/{grid}`` group, or None (a problem is recorded once)."""
        path = fmt.GRIDS_GROUP.format(grid=grid)
        group = self.file.get(path)
        return group if isinstance(group, h5py.Group) else None

    def find_domain(
        self, field: str, spec: Mapping[str, Any], scope: str = ""
    ) -> list[object]:
        """The values a field takes in this file."""
        match spec["kind"]:
            case "enum":
                values = self.schema["enums"][spec["enum"]]
                if spec["required"] == "all":
                    return list(values)
                return list(values)
            case "range":
                start, stop = spec["start"], spec["stop"]
                attrs: Mapping[str, Any] = self.root
                if scope:
                    group = self.file.get(scope)
                    if not isinstance(group, h5py.Group):
                        return []
                    attrs = group.attrs
                try:
                    start = (
                        int(attrs.get(start, 0)) if isinstance(start, str) else start
                    )
                    stop = int(attrs[stop]) if isinstance(stop, str) else int(stop)
                except (KeyError, TypeError, ValueError):
                    return []
                values: list[object] = list(range(int(start), stop))
                if (
                    "with_level0" in spec
                    and int(start) > 0
                    and stop > int(start)
                    and int(attrs.get(spec["with_level0"], 0)) > 0
                ):
                    values = [0, *values]
                if "where" in spec:
                    values = [
                        v
                        for v in values
                        if (g := self.grid_group(v)) is not None
                        and bool(g.attrs.get(spec["where"], False))
                    ]
                return values
            case "children":
                group = self.file.get(spec["of"])
                if group is None:
                    self.problem(f"Group {spec['of']} is missing.")
                    return []
                return list(group.keys())
        raise ValueError(f"Unknown field domain {spec['kind']!r}.")

    def bindings(self, fields: Mapping[str, Mapping[str, Any]]) -> Iterator[dict]:
        """Every combination of field values of a template."""
        names = list(fields)

        def extend(binding: dict, rest: list[str]) -> Iterator[dict]:
            if not rest:
                yield dict(binding)
                return
            name = rest[0]
            for value in self.domain(name, fields[name], binding):
                yield from extend({**binding, name: value}, rest[1:])

        yield from extend({}, names)

    # --- shapes ------------------------------------------------------------

    def scope_key(self, scope: str, binding: Mapping[str, object]) -> tuple:
        """The key under which a symbol of `scope` is constant."""
        match scope:
            case "file":
                return ("file",)
            case "level":
                return ("level", binding.get("level"))
            case "segment":
                return ("segment", binding.get("segment"))
            case "line_kind":
                return ("line_kind", binding.get("line_kind"))
            case "grid":
                return ("grid", binding.get("grid"))
            case "grid_level":
                return ("grid_level", binding.get("grid"), binding.get("level"))
        raise ValueError(f"Unknown dimension scope {scope!r}.")

    def grid_pyramid(self, grid: object) -> tuple[list[tuple[int, ...]], int] | None:
        """A grid's pyramid factors (from its shape and layout) and volume_finest_level."""
        n = int(grid)  # ty: ignore[invalid-argument-type]
        if n not in self.grid_pyramids:
            group = self.grid_group(n)
            result = None
            if group is not None:
                try:
                    shape = [int(v) for v in group.attrs[fmt.ATTR_SHAPE]]
                    layout = json.loads(str(group.attrs[fmt.ATTR_LAYOUT]))
                    pyramid = self.schema["pyramid"]
                    finest = int(group.attrs.get(fmt.ATTR_VOLUME_FINEST_LEVEL, 0))
                    factors = _pyramid_factors(
                        shape,
                        pyramid["min_extent"],
                        int(layout[pyramid["max_values_layout_key"]]),
                        finest + 1 if n > 0 else 1,
                    )
                    result = (factors, min(max(finest, 0), len(factors) - 1))
                except (KeyError, TypeError, ValueError):
                    result = None
            self.grid_pyramids[n] = result
        return self.grid_pyramids[n]

    def dimension(self, symbol: str, binding: Mapping[str, Any]) -> int | None:
        """The value of a dimension symbol, or None if it is not yet bound."""
        spec = self.schema["dimensions"][symbol]
        key = (symbol, *self.scope_key(spec["scope"], binding))
        if key in self.dims:
            return self.dims[key]
        source = spec["source"]
        value: int | None = None
        if "dataset_length" in source:
            path = source["dataset_length"].format(**binding)
            dataset = self.file.get(path)
            if isinstance(dataset, h5py.Dataset) and dataset.ndim >= 1:
                value = int(dataset.shape[0])
        elif "root_attr" in source:
            raw = self.root.get(source["root_attr"])
            if raw is not None:
                value = int(raw[source["index"]] if "index" in source else raw)
        elif "group_attr" in source:
            group = self.file.get(source["of"].format(**binding))
            try:
                assert isinstance(group, h5py.Group)
                raw = group.attrs[source["group_attr"]]
                value = int(raw[source["index"]] if "index" in source else raw)
            except (AssertionError, KeyError, IndexError, TypeError, ValueError):
                value = None
        elif "level_of" in source:
            factors, finest = self.factors, self.finest_level
            if "factors_of" in source:
                pyramid = self.grid_pyramid(binding["grid"])
                if pyramid is None:
                    return None
                factors, finest = pyramid
            level = finest if "level_attr" in source else int(binding["level"])
            if level >= len(factors):
                return None
            base = self.dimension(source["level_of"], binding)
            factor = factors[level][int(source["axis"])]
            value = None if base is None else -(-base // factor)
            if level == 0 and "level0_layout_key" in source:
                layout = self.layout
                if "factors_of" in source:
                    group = self.grid_group(binding["grid"])
                    if group is None:
                        return None
                    try:
                        layout = json.loads(str(group.attrs[fmt.ATTR_LAYOUT]))
                    except (KeyError, ValueError):
                        return None
                value = int(layout[source["level0_layout_key"]])
        if value is not None:
            self.dims[key] = value
        return value

    def bind(self, symbol: str, binding: Mapping[str, object], value: int) -> None:
        """Bind a free (or missing) dimension symbol."""
        spec = self.schema["dimensions"][symbol]
        self.dims[(symbol, *self.scope_key(spec["scope"], binding))] = value

    def check_shape(
        self, dataset: h5py.Dataset, terms: Sequence[Mapping[str, Any]], binding: dict
    ) -> None:
        """Check a dataset's shape against its symbolic shape."""
        where = f"{dataset.name} shape {dataset.shape}"
        if dataset.ndim != len(terms):
            self.problem(f"{where} has {dataset.ndim} axes, not {len(terms)}.")
            return
        for axis, (term, actual) in enumerate(zip(terms, dataset.shape, strict=True)):
            if "const" in term:
                expected = term["const"]
                label = str(expected)
            else:
                value = self.dimension(term["symbol"], binding)
                if value is None:
                    if (actual - term["offset"]) % term["factor"]:
                        self.problem(f"{where} axis {axis} is not a valid {term}.")
                        continue
                    value = (actual - term["offset"]) // term["factor"]
                    self.bind(term["symbol"], binding, value)
                expected = term["factor"] * value + term["offset"]
                label = f"{term['symbol']} = {value}"
            if actual != expected:
                self.problem(f"{where}: axis {axis} should be {expected} ({label}).")

    # --- datasets ----------------------------------------------------------

    def check_codec(self, dataset: h5py.Dataset, codec: str) -> None:
        """Check a dataset's filter pipeline against the layout."""
        layout = self.schema["layout"]
        plist = dataset.id.get_create_plist()
        filters = [plist.get_filter(i) for i in range(plist.get_nfilters())]
        spec = layout["codecs"][codec]
        if not filters and dataset.size == 0 and codec == "gzip":
            return
        ids = [int(f[0]) for f in filters]
        if ids != [spec["filter_id"]]:
            self.problem(
                f"{dataset.name} has filters {ids}, not exactly one {codec} filter "
                f"({spec['filter_id']}) (invariant codec)."
            )
            return
        if tuple(filters[0][2])[:1] != (spec["level"],):
            self.problem(
                f"{dataset.name} is {codec} level {tuple(filters[0][2])}, not "
                f"{spec['level']} (invariant codec)."
            )

    def check_chunks(self, dataset: h5py.Dataset, entry: Mapping) -> None:
        """Check a coded dataset's chunk shape against its class's rule."""
        spec = self.schema["layout"]["coded_classes"].get(entry["class"])
        if spec is None:
            return
        expected = tuple(
            max(1, min(int(c), int(n)))
            for c, n in zip(spec["chunk"], dataset.shape, strict=True)
        )
        if dataset.chunks != expected:
            self.problem(
                f"{dataset.name} is chunked {dataset.chunks}, not {expected} "
                "(invariant chunks)."
            )

    def check_coded_attrs(
        self, dataset: h5py.Dataset, entry: Mapping, binding: dict
    ) -> None:
        """Check a coded dataset's factors, predictor and companding parameters."""
        spec = self.schema["layout"]["coded_classes"].get(entry["class"])
        if spec is None:
            return
        attrs = dataset.attrs
        all_factors, finest = self.factors, self.finest_level
        if "grid" in binding:
            pyramid = self.grid_pyramid(binding["grid"])
            if pyramid is None:
                return
            all_factors, finest = pyramid
        if "level" in binding:
            level = int(binding["level"])
            if level >= len(all_factors):
                return
            factors = list(all_factors[level])
            if entry["class"] == "surface":
                factors[2] = 1
        elif entry["class"] == "peak":
            factors = list(all_factors[finest])
        elif entry["class"] == "peak_level0":
            factors = list(all_factors[0])
        else:
            factors = [1, 1, 1]
        found = attrs.get("factors")
        if found is None or [int(f) for f in np.atleast_1d(found)] != factors:
            self.problem(
                f"{dataset.name} factors are {found}, not {factors} (invariant coded_attrs)."
            )
        codec = attrs.get("codec")
        if self.check_codec_attr(dataset.name, codec, int(spec["spatial_rank"])):
            layout = self.schema["layout"]
            predictor = layout["legacy_predictors"].get(codec, fmt.PREDICTOR_CODEC)
            if attrs.get("predictor") != predictor:
                self.problem(
                    f"{dataset.name} predictor is {attrs.get('predictor')!r}, not "
                    f"{predictor!r} for codec {codec!r} (invariant coded_attrs)."
                )
        step = attrs.get("code_step", 1)
        if "code_step" in spec and step != spec["code_step"]:
            self.problem(
                f"{dataset.name} code_step is {step!r}, not {spec['code_step']} "
                "(invariant coded_attrs)."
            )
        try:
            pair = (float(attrs["vref"]), float(attrs["vclip"]))
            decades = float(attrs["decades"])
        except (KeyError, TypeError, ValueError):
            return
        if not decades <= self.schema["companding"]["decades"]:
            self.problem(
                f"{dataset.name} decades {decades} is above "
                f"{self.schema['companding']['decades']} (invariant coded_attrs)."
            )
        if self.decades is None:
            self.decades = decades
        elif decades != self.decades:
            self.problem(
                f"{dataset.name} decades {decades} differs from {self.decades} "
                "(invariant coded_attrs)."
            )
        if not pair[1] > pair[0] * 10.0**-decades:
            self.problem(
                f"{dataset.name} vclip {pair[1]} is not above the floor (invariant coded_attrs)."
            )
        if self.companding is None:
            self.companding = pair
        elif pair != self.companding:
            self.problem(
                f"{dataset.name} vref, vclip {pair} differ from {self.companding} "
                "(invariant coded_attrs)."
            )

    def check_codec_attr(self, name: str, codec: object, rank: int) -> bool:
        """Check a codec attribute against the stages of the layout; True if valid."""
        stages = self.schema["layout"]["codec_stages"]
        parts = codec.split("+") if isinstance(codec, str) else [None]
        problem = None
        if parts[-1] != stages["entropy"]:
            problem = f"does not end in {stages['entropy']!r}"
        elif any(part not in stages["stages"] for part in parts[:-1]):
            problem = f"has a stage not in {stages['stages']}"
        elif rank == 2 and "kdiff" in parts:
            problem = "has kdiff without a k axis"
        if problem is not None:
            self.problem(f"{name} codec {codec!r} {problem} (invariant coded_attrs).")
        return problem is None

    def check_dataset(self, entry: Mapping[str, Any], binding: dict) -> None:
        """Check one concrete dataset of a template."""
        path = entry["template"].format(**binding)
        self.expected.add(path)
        dataset = self.file.get(path)
        if not isinstance(dataset, h5py.Dataset):
            optional = any(
                spec.get("kind") == "enum"
                and spec.get("required") != "all"
                and binding[name] not in spec["required"]
                for name, spec in entry["fields"].items()
            )
            if not optional:
                self.problem(f"Dataset {path} is missing.")
            return
        if dataset.dtype.str != entry["dtype"]:
            self.problem(f"{path} has dtype {dataset.dtype.str}, not {entry['dtype']}.")
        units = entry["units"]
        if entry["units_values"] is not None:
            field = units.strip("{}")
            units = entry["units_values"][binding[field]]
        self.check_attrs(dataset, entry["attrs"], units)
        self.check_shape(dataset, entry["shape_terms"], binding)
        self.check_codec(dataset, entry["codec"])
        self.check_chunks(dataset, entry)
        self.check_coded_attrs(dataset, entry, binding)
        if entry["class"] == "material_code" and "codec" in dataset.attrs:
            self.check_codec_attr(
                path, dataset.attrs["codec"], 3 if dataset.ndim == 3 else 2
            )
        self.check_chunk_table(dataset, entry)

    def check_chunk_table(self, dataset: h5py.Dataset, entry: Mapping) -> None:
        """Check a coded dataset's chunk-offset table."""
        layout = self.schema["layout"]
        spec = layout["coded_classes"].get(entry["class"])
        if spec is None:
            return
        table_spec = layout["chunk_table"]
        path = table_spec["prefix"] + dataset.name
        self.expected.add(path)
        table = self.file.get(path)
        if not isinstance(table, h5py.Dataset):
            self.problem(f"Chunk table {path} is missing (invariant chunk_tables).")
            return
        chunks = dataset.chunks or dataset.shape
        start = 1 if spec["time_axis"] else 0
        per_frame = math.prod(
            -(-n // c)
            for n, c in zip(dataset.shape[start:], chunks[start:], strict=True)
        )
        expected = (dataset.shape[0] if spec["time_axis"] else 1, per_frame, 2)
        if table.dtype.str != table_spec["dtype"] or table.shape != expected:
            self.problem(
                f"Chunk table {path} is {table.dtype.str} {table.shape}, not "
                f"{table_spec['dtype']} {expected} (invariant chunk_tables)."
            )
        elif table.attrs.get(self.schema["file"]["units_attr"]) != table_spec["units"]:
            self.problem(f"Chunk table {path} lacks units {table_spec['units']!r}.")

    def check_datasets(self) -> None:
        """Check every dataset the schema expects, and nothing more."""
        for entry in self.schema["datasets"]:
            if not self.present(entry["when"]):
                continue
            for binding in self.bindings(entry["fields"]):
                self.check_dataset(entry, binding)
        found: list[str] = []
        self.file.visititems(
            lambda name, obj: (
                found.append("/" + name) if isinstance(obj, h5py.Dataset) else None
            )
        )
        for path in found:
            if path not in self.expected:
                self.problem(
                    f"Unexpected dataset {path} (invariant no_unexpected_datasets)."
                )

    def check_groups(self) -> None:
        """Check the attributes of the attribute-carrying groups."""
        for template, entry in self.schema["group_attrs"].items():
            if not self.present(entry["when"]):
                continue
            for binding in self.bindings(entry["fields"]):
                path = template.format(**binding)
                group = self.file.get(path)
                if not isinstance(group, h5py.Group):
                    self.problem(f"Group {path} is missing.")
                    continue
                self.check_attrs(group, entry["attrs"])

    # --- invariants --------------------------------------------------------

    def check_invariants(self) -> None:
        """Check the invariants not covered by attribute and dataset checks."""
        root = self.root
        if {"h_m", "source_h_m", "source_factors"} <= root.keys():
            factors = [int(f) for f in np.atleast_1d(root["source_factors"])]
            h, source_h = float(root["h_m"]), float(root["source_h_m"])
            if any(f < 1 or f & (f - 1) for f in factors) or not math.isclose(
                h, source_h * factors[0], rel_tol=1e-9
            ):
                self.problem(
                    f"h_m {h} is not source_h_m {source_h} x source_factors[0] of "
                    f"{factors}, or a factor is not a power of two "
                    "(invariant source_spacing)."
                )
        if {"frame_dt_s", "dump_interval", "solver_dt_s", "time_stride"} <= root.keys():
            frame_dt = float(root["frame_dt_s"])
            source_dt = int(root["dump_interval"]) * float(root["solver_dt_s"])
            stride = int(root["time_stride"])
            if not math.isclose(frame_dt, stride * source_dt, rel_tol=1e-12):
                self.problem(
                    f"frame_dt_s {frame_dt} is not time_stride x dump_interval x "
                    f"solver_dt_s = {stride * source_dt} (invariant frame_dt)."
                )
            times = self.file.get(fmt.TIME_FRAME_S)
            if isinstance(times, h5py.Dataset) and times.ndim == 1 and times.shape[0]:
                values = times[()]
                expected = (np.arange(times.shape[0]) + 1) * stride * source_dt
                last_ok = values[-1] <= expected[-1] * (1 + 1e-9) and (
                    times.shape[0] == 1 or values[-1] > expected[-2] * (1 + 1e-9)
                )
                if not (
                    np.allclose(values[:-1], expected[:-1], rtol=1e-9, atol=0)
                    and last_ok
                ):
                    self.problem(
                        f"{fmt.TIME_FRAME_S} is not (n + 1) x time_stride x "
                        "dump_interval x solver_dt_s, the last window possibly "
                        "partial (invariant frame_times)."
                    )
        if self.present("multi_grid"):
            self.check_grid_invariants()
        elif root.get(fmt.ATTR_FORMAT_VERSION) not in (
            None,
            fmt.FORMAT_VERSION_SINGLE_GRID,
        ):
            self.problem(
                f"A single-grid store has format_version {root.get('format_version')},"
                f" not {fmt.FORMAT_VERSION_SINGLE_GRID} (invariant grids)."
            )
        if self.present("rupture"):
            self.check_rupture_invariants()
        if self.present("context"):
            self.check_context_invariants()

    def check_grid_invariants(self) -> None:
        """Check the multi-grid invariants (DESIGN.md §32)."""
        count = int(self.root[fmt.ATTR_GRID_COUNT])
        if self.root.get(fmt.ATTR_FORMAT_VERSION) != fmt.FORMAT_VERSION:
            self.problem(
                f"A multi-grid store has format_version {self.root.get('format_version')},"
                f" not {fmt.FORMAT_VERSION} (invariant grids)."
            )
        if fmt.ATTR_INTERFACE_LAYER not in self.root:
            self.problem("/ attribute interface_layer is missing (invariant grids).")
        previous_bottom = None
        for n in range(count):
            group = self.grid_group(n)
            if group is None:
                continue
            where = group.name
            attrs = group.attrs
            pyramid = self.grid_pyramid(n)
            try:
                layout = json.loads(str(attrs[fmt.ATTR_LAYOUT]))
                levels = int(attrs[fmt.ATTR_LEVELS])
                finest = int(attrs[fmt.ATTR_VOLUME_FINEST_LEVEL])
                shape = [int(v) for v in attrs[fmt.ATTR_SHAPE]]
                h, source_h = (
                    float(attrs[fmt.ATTR_H_M]),
                    float(attrs[fmt.ATTR_SOURCE_H_M]),
                )
                source_factors = [int(f) for f in attrs[fmt.ATTR_SOURCE_FACTORS]]
                top, bottom = (
                    float(attrs[fmt.ATTR_DEPTH_TOP_M]),
                    float(attrs[fmt.ATTR_DEPTH_BOTTOM_M]),
                )
                dropped = int(attrs[fmt.ATTR_SOURCE_K_DROPPED])
            except (KeyError, TypeError, ValueError):
                continue  # reported by the attribute checks
            if pyramid is None or levels != len(pyramid[0]):
                self.problem(
                    f"{where} levels {levels} breaks the pyramid rule (invariant grids)."
                )
            elif (
                layout.get("factors") != [list(f) for f in pyramid[0]]
                or layout.get("shape") != shape
            ):
                self.problem(
                    f"{where} layout disagrees with its shape (invariant grids)."
                )
            if not 0 <= finest < levels:
                self.problem(
                    f"{where} volume_finest_level {finest} is not in [0, {levels}) "
                    "(invariant grids)."
                )
            if any(f < 1 or f & (f - 1) for f in source_factors) or not math.isclose(
                h, source_h * source_factors[0], rel_tol=1e-9
            ):
                self.problem(
                    f"{where} h_m is not source_h_m x source_factors (invariant grids)."
                )
            if not top < bottom:
                self.problem(
                    f"{where} depth_top_m {top} is not above depth_bottom_m {bottom} (invariant grids)."
                )
            if previous_bottom is not None and not math.isclose(
                top, previous_bottom, abs_tol=1e-6
            ):
                self.problem(
                    f"{where} depth_top_m {top} is not grid {n - 1}'s depth_bottom_m "
                    f"{previous_bottom} (invariant grids)."
                )
            previous_bottom = bottom
            slab = attrs.get(fmt.ATTR_LEVEL0_NK)
            expected_nk = shape[2] if slab is None else int(slab)
            if layout.get("level0_nk") != expected_nk:
                self.problem(
                    f"{where} layout level0_nk {layout.get('level0_nk')} is not"
                    f" {expected_nk} (invariant grids)."
                )
            if slab is not None and not (int(slab) <= shape[2] and finest > 0):
                self.problem(
                    f"{where} level0_nk {slab} needs volume_finest_level > 0 and at"
                    f" most nk (invariant slab)."
                )
            if dropped != (0 if n == 0 else 1):
                self.problem(
                    f"{where} source_k_dropped is {dropped} (invariant grids)."
                )
            if n == 0:
                for key in (
                    fmt.ATTR_SHAPE,
                    fmt.ATTR_H_M,
                    fmt.ATTR_LEVELS,
                    fmt.ATTR_LAYOUT,
                    fmt.ATTR_CURVILINEAR,
                ):
                    if key in self.root and not np.array_equal(
                        np.asarray(attrs.get(key)), np.asarray(self.root[key])
                    ):
                        self.problem(
                            f"{where} {key} differs from the root's (invariant grids)."
                        )
                if finest != self.finest_level:
                    self.problem(
                        f"{where} volume_finest_level differs from the root's (invariant grids)."
                    )
            if bool(attrs.get(fmt.ATTR_CURVILINEAR, False)):
                path = attrs.get(fmt.ATTR_SURFACE_ELEVATION)
                elevation = self.file.get(str(path)) if path is not None else None
                if (
                    not isinstance(elevation, h5py.Dataset)
                    or list(elevation.shape) != shape[:2]
                ):
                    self.problem(
                        f"{where} surface_elevation {path!r} is not a dataset of shape "
                        f"{shape[:2]} (invariant grids)."
                    )

    def _offsets_ok(self, offsets_path: str, data_path: str, utf8: bool) -> None:
        """Check one offsets array against the array it indexes."""
        offsets, data = self.file.get(offsets_path), self.file.get(data_path)
        if not (isinstance(offsets, h5py.Dataset) and isinstance(data, h5py.Dataset)):
            return
        o = offsets[()].astype(np.int64)
        if o.size == 0 or o[0] != 0 or np.any(np.diff(o) < 0) or o[-1] != data.shape[0]:
            self.problem(
                f"{offsets_path} does not run from 0 to {data.shape[0]} without "
                "decreasing (invariant context_offsets)."
            )
            return
        if utf8:
            blob = data[()].tobytes()
            try:
                for a, b in itertools.pairwise(o.tolist()):
                    blob[a:b].decode("utf-8")
            except UnicodeDecodeError:
                self.problem(
                    f"{data_path} holds invalid UTF-8 (invariant context_offsets)."
                )

    def _codes_ok(self, path: str, limit: int, what: str) -> None:
        """Check that a code dataset's values are below `limit`."""
        dataset = self.file.get(path)
        if isinstance(dataset, h5py.Dataset) and dataset.size:
            top = int(dataset[()].max())
            if top >= limit:
                self.problem(
                    f"{path} has code {top}, not below {limit} ({what}) "
                    "(invariant context_codes)."
                )

    def check_context_invariants(self) -> None:
        """Check the context group's invariants."""
        try:
            sources = json.loads(self.file[fmt.CONTEXT].attrs[fmt.ATTR_CONTEXT_SOURCES])
            n_sources = len(sources["sources"])
        except (KeyError, TypeError, ValueError):
            self.problem(
                f"{fmt.CONTEXT} attribute sources has no 'sources' list "
                "(invariant context_codes)."
            )
            n_sources = 0
        self._offsets_ok(fmt.PLACE_NAME_OFFSETS, fmt.PLACE_NAME_UTF8, utf8=True)
        self._codes_ok(fmt.PLACE_KIND, len(fmt.CONTEXT_PLACE_KINDS), "place kinds")
        self._codes_ok(fmt.PLACE_SOURCE, n_sources, "sources")
        for kind in fmt.CONTEXT_LINE_KINDS:
            paths = [template.format(line_kind=kind) for template in _LINES]
            found = [path in self.file for path in paths]
            if any(found) and not all(found):
                missing = [p for p, f in zip(paths, found, strict=True) if not f]
                self.problem(
                    f"Context line kind {kind} lacks {missing} (invariant context_offsets)."
                )
                continue
            if not any(found):
                continue
            vertices_path, offsets_path, closed_path, source_path = paths[:4]
            self._offsets_ok(offsets_path, vertices_path, utf8=False)
            self._offsets_ok(paths[4], paths[5], utf8=True)
            self._codes_ok(closed_path, 2, "closed flags")
            self._codes_ok(source_path, n_sources, "sources")
            offsets = self.file[offsets_path][()].astype(np.int64)
            closed = self.file[closed_path][()]
            vertices = self.file[vertices_path]
            if offsets.size != closed.size + 1 or not len(vertices):
                continue
            starts, ends = offsets[:-1][closed == 1], offsets[1:][closed == 1]
            if np.any(ends - starts < 4):
                self.problem(
                    f"{closed_path} marks a feature of under 4 vertices closed "
                    "(invariant context_offsets)."
                )
            elif starts.size:
                xy = vertices[()]
                if not np.array_equal(xy[starts], xy[ends - 1]):
                    self.problem(
                        f"A closed feature of {vertices_path} does not end where it "
                        "starts (invariant context_offsets)."
                    )

    def check_rupture_invariants(self) -> None:
        """Check the rupture group's invariants."""
        segments = self.file.get(fmt.RUPTURE_SEGMENTS)
        isochrones = self.file.get(ISOCHRONES)
        names = list(segments.keys()) if isinstance(segments, h5py.Group) else []
        if isinstance(isochrones, h5py.Group) and list(isochrones.keys()) != names:
            self.problem(
                f"{ISOCHRONES} members {list(isochrones.keys())} differ from "
                f"{fmt.RUPTURE_SEGMENTS} members {names} (invariant segments_match)."
            )
        hypocentre = self.root_of_rupture().get(fmt.ATTR_HYPOCENTRE_SEGMENT)
        if hypocentre is not None and hypocentre not in names:
            self.problem(
                f"/rupture attribute hypocentre_segment {hypocentre!r} is not a "
                "segment (invariant hypocentre_segment)."
            )
        for name in names:
            offsets = self.file.get(fmt.ISOCHRONE_OFFSETS.format(segment=name))
            lines = self.file.get(fmt.ISOCHRONE_POLYLINES.format(segment=name))
            if isinstance(offsets, h5py.Dataset) and isinstance(lines, h5py.Dataset):
                o = offsets[()].astype(np.int64)
                if (
                    o.size == 0
                    or o[0] != 0
                    or np.any(np.diff(o) < 0)
                    or (o[-1] != lines.shape[0])
                ):
                    self.problem(
                        f"{offsets.name} does not run from 0 to {lines.shape[0]} "
                        "without decreasing (invariant isochrone_offsets)."
                    )
            triangles = self.file.get(fmt.SEGMENT_TRIANGLES.format(segment=name))
            cells = self.dims.get(("Nc", "segment", name))
            if isinstance(triangles, h5py.Dataset) and cells is not None:
                t = triangles[()]
                if t.size and int(t.max()) >= 4 * cells:
                    self.problem(
                        f"{triangles.name} indexes vertex {int(t.max())} of "
                        f"{4 * cells} (invariant triangle_indices)."
                    )

    def root_of_rupture(self) -> Mapping[str, Any]:
        """The /rupture group's attributes."""
        return dict(self.file[fmt.RUPTURE].attrs)

    def run(self) -> list[str]:
        """Run every check and return the problems found."""
        if self.check_root():
            self.check_groups()
            self.check_datasets()
            self.check_invariants()
        return self.problems


def validate_store(path: Path | str) -> list[str]:
    """Check a scene store against the schema.

    Every required attribute, group and dataset must be present with the
    schema's type, dtype, units attribute, shape relations, codec and chunk
    shape; the `INVARIANTS` must hold; and no dataset may lie outside the
    schema. The file is read through the schema dict, as a reader in another
    language would read the JSON. Coded data are not decoded, so hdf5plugin is
    not needed.

    Parameters
    ----------
    path : Path or str
        The ``*.svs.h5`` file.

    Returns
    -------
    list[str]
        One message per problem, each naming the object and the rule; empty
        if the store is valid. A store whose ``format_version`` is not in
        `READERS_ACCEPT` gets one message and no further checks.
    """
    try:
        file = h5py.File(path, "r")
    except OSError as error:
        return [f"Cannot open {path} as HDF5: {error}."]
    with file:
        return _Validator(file, build()).run()
