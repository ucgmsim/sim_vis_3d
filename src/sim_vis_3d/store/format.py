"""Names, attributes, units, version and companding of the scene store (``*.svs.h5``).

The scene store is the on-disk contract between the Python ``prepare`` step and
every reader, including the Rust viewer (DESIGN.md §4, §23, §26, §27). This
module is the single source of its dataset paths, attribute names, dtypes,
units, chunk rules and version, and the one definition of the companding
(`compand`, `expand`) that turns velocity magnitudes into 8-bit codes. Apart
from those two pure functions it holds plain constants, so a reader in another
language can be checked against it (``schema/svs-format.json`` is generated
from it).

Format version 2 (DESIGN.md §23 as amended by §26 and §27), and version 3,
which adds the multi-grid layout of DESIGN.md §32 (``/grids/{grid}/...``, see
`GRIDS_GROUP`) and otherwise equals version 2:

- One HDF5 file, written with ``libver=LIBVER``, little-endian, with a
  `ATTR_UNITS` attribute on every dataset.
- The wavefield is one scalar, the velocity magnitude
  ``mag = sqrt(vx² + vy² + vz²)`` (m/s), stored as u1 codes of the log
  companding `compand` (`DECADES` decades, `BITS` bits). Every coded dataset
  carries the companding parameters as attributes (`CODED_ATTRS`).
- A 2x pyramid ``/vol{level}/mag`` and ``/surface{level}/mag``, level 0 at full
  resolution; level L + 1 is the block mean of level L's physical values over
  2 nodes along each axis that still halves (`PYRAMID_MIN_EXTENT`),
  edge-replicated, then companded. `ATTR_FACTORS` holds a level's cumulative
  per-axis factors f; its node n sits at level-0 index f n + (f - 1) / 2.
- Coded datasets are chunked in cubes (`VOLUME_CHUNK`, `SURFACE_CHUNK`, clipped
  to the extent) and compressed with zstd (`ZSTD_FILTER_ID`, level
  `ZSTD_LEVEL`) after the predictor stages of the dataset's codec
  (`ATTR_CODEC`, `parse_codec`, DESIGN.md §34), optionally on bin indices of
  `ATTR_CODE_STEP`. HDF5 stores edge chunks whole: positions beyond the
  extent hold 0 in the stored bytes and are ignored by readers.
- Each coded dataset has a chunk table at ``CHUNK_TABLE_PREFIX + path``:
  ``(frames, chunks per frame, 2)`` `<u8` byte offset and stored size, in C
  order over the frame's chunk grid (one "frame" for the peak maps).
- Every other dataset is gzip at `GZIP_LEVEL`.
- Wavefield axis order is SW4's own ``[t, i, j, k]``, k fastest; k = 0 is the
  free surface. Curvilinear runs are stored in index space (`GRID_SURFACE_ELEVATION_M`).
- Groups of named children (rupture segments, isochrones) are created with
  ``track_order=True``.

Path templates use `str.format` fields in braces: ``{level}`` (pyramid level,
decimal), ``{field}`` (one of `FIELDS`), ``{measure}``, ``{statistic}``,
``{kind}``, ``{name}``, ``{segment}`` and ``{curve}``.
"""

import math
from collections.abc import Mapping
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

# ==========================================================================
# File-level constants
# ==========================================================================

FORMAT_VERSION: Final = 3
"""Version of the store format, stored in root attribute `ATTR_FORMAT_VERSION`.
Any change a reader must know about bumps it (DESIGN.md §4.1). Version 3 adds
the multi-grid layout (`GRIDS_GROUP`, DESIGN.md §32); a single-grid store keeps
the version-2 layout exactly and is written as `FORMAT_VERSION_SINGLE_GRID`."""

FORMAT_VERSION_SINGLE_GRID: Final = 2
"""`ATTR_FORMAT_VERSION` of a single-grid store (the version-2 layout, unchanged)."""

READERS_ACCEPT: Final = (2, 3)
"""Format versions readers accept; they refuse any other."""

FILE_SUFFIX: Final = ".svs.h5"
"""Conventional file-name suffix of a scene store."""

LIBVER: Final = ("v110", "latest")
"""``h5py.File(libver=...)`` when writing: HDF5 1.10 or later (fixed-array
chunk indices)."""

WORLD_FRAME: Final = "X=y/1000,Y=x/1000,Z=-z/1000 km"
"""Value of root attribute `ATTR_WORLD_FRAME`: world X, Y, Z in km from SW4's
x, y, z in m (DESIGN.md §3)."""

# ==========================================================================
# Codecs and chunks
# ==========================================================================

ZSTD_FILTER_ID: Final = 32015
"""HDF5 filter id of zstd (``hdf5plugin.Zstd``), the one filter of every
coded dataset. A chunk's stored bytes are one zstd frame."""

ZSTD_LEVEL: Final = 3
"""zstd compression level of coded datasets."""

GZIP_FILTER_ID: Final = 1
"""HDF5 filter id of gzip (deflate), the one filter of every other dataset."""

GZIP_LEVEL: Final = 4
"""gzip level of every dataset that is not coded."""

VOLUME_CHUNK: Final = (1, 64, 64, 32)
"""Chunk shape of a ``/vol{level}`` dataset ``(t, i, j, k)``, each edge
clipped to the dataset's extent (DESIGN.md §27.2)."""

SURFACE_CHUNK: Final = (1, 256, 256)
"""Chunk shape of a ``/surface{level}`` dataset ``(t, i, j)``, clipped to the
extent."""

PEAK_CHUNK: Final = VOLUME_CHUNK[1:]
"""Chunk shape of `PEAK` ``(i, j, k)``, clipped to the extent."""

SURFACE_PEAK_CHUNK: Final = SURFACE_CHUNK[1:]
"""Chunk shape of `SURFACE_PEAK` ``(i, j)``, clipped to the extent."""

PREDICTOR_K_DIFFERENCE: Final = "k_difference"
"""Value of `ATTR_PREDICTOR` for datasets with a k axis: inside each chunk,
the stored byte at chunk-local k > 0 is ``(c[k] - c[k - 1]) mod 256`` and at
chunk-local k = 0 the code itself; readers undo it with a wrapping cumulative
sum along k inside each chunk."""

PREDICTOR_NONE: Final = "none"
"""Value of `ATTR_PREDICTOR` for datasets without a k axis (surfaces): codes
are stored as they are."""

PREDICTOR_CODEC: Final = "codec"
"""Value of `ATTR_PREDICTOR` for every codec other than the two legacy ones
(`CODEC_KDIFF_ZSTD`, `CODEC_ZSTD`): the predictor is the codec's own stage
list (`parse_codec`, DESIGN.md §34)."""

CHUNK_TABLE_PREFIX: Final = "/index"
"""Prefix of chunk tables: the table of coded dataset ``/vol0/mag`` is
``/index/vol0/mag``."""

CHUNK_TABLE_DTYPE: Final = "<u8"
"""Dtype of chunk tables."""

CHUNK_TABLE_COLUMNS: Final = ("offset", "size")
"""Columns of a chunk table: the chunk's byte offset in the file and its
stored (compressed) size."""

UNITS_BYTES: Final = "B"
"""Unit of chunk tables (bytes)."""

# ==========================================================================
# Pyramid (DESIGN.md §27.1)
# ==========================================================================

PYRAMID_MIN_EXTENT: Final = 16
"""An axis halves from level L to L + 1 (n -> ceil(n / 2)) only if the result
has at least this many nodes; otherwise its factor stays."""

PYRAMID_MAX_VALUES: Final = 2_000_000
"""Default top-level rule: the coarsest level Lmax is the first whose nodes
(product of its three extents) are at most this many. A store records the
value it used in its `ATTR_LAYOUT` (``pyramid_max_values``)."""

# ==========================================================================
# Companding (DESIGN.md §23.2, §26.1)
# ==========================================================================

FIELDS: Final = ("mag",)
"""Stored wavefield fields: the full vector velocity magnitude
``mag = sqrt(vx² + vy² + vz²)`` only. No component, horizontal-only or
vertical-only field is stored anywhere in a store (every grid, every level)."""

DECADES: Final = 4
"""Most decades of the log companding below vref (the floor is never below
vref 10^-DECADES; `effective_decades`)."""

BITS: Final = 8
"""Bits per code."""

COMPANDING_LOG: Final = "log"
"""Value of `ATTR_COMPANDING`: the log companding of `compand`."""

VREF_PERCENTILE: Final = 99.9
"""vref is this percentile, over level-0 volume nodes, of the per-node peak
over time of the field."""

VCLIP_FACTOR: Final = 1.05
"""vclip is this factor times the run maximum of the field."""

COMPANDING_FORMULA: Final = (
    "lo = log10(vref) - decades; span = decades + log10(vclip / vref); "
    "x = (log10(v) - lo) / span; q = 0 if not (x > 0) else "
    "1 + rint(min(x, 1) * (2^bits - 2)); v(q) = 0 if q == 0 else "
    "10^(lo + (q - 1) / (2^bits - 2) * span)"
)
"""Value of `ATTR_FORMULA`: the companding in one line."""


def effective_decades(vref: float, input_tolerance: float = 0.0) -> float:
    """Decades below vref of the noise-aware floor (DESIGN.md §30.3).

    The floor is ``max(vref 10^-DECADES, input_tolerance)``, so no codes are
    spent below the ``.ssi``'s own compression noise; the result is
    ``log10(vref / floor)``, at most `DECADES` (exactly `DECADES`, an
    integer-valued float, when the tolerance is at or below vref 10^-DECADES).

    Parameters
    ----------
    vref : float
        Companding vref (m/s), > 0.
    input_tolerance : float, optional
        Absolute error bound of the input (m/s; 0 for lossless input).

    Returns
    -------
    float
        The effective decades, in (0, DECADES]; tolerances at or above vref
        give `MIN_DECADES`.
    """
    floor = vref * 10.0**-DECADES
    if not input_tolerance > floor:
        return float(DECADES)
    return max(MIN_DECADES, min(float(DECADES), math.log10(vref / input_tolerance)))


MIN_DECADES: Final = 1.0
"""Fewest decades `effective_decades` returns (a tolerance near or above vref
would otherwise leave no range)."""


def compand(
    values: ArrayLike, vref: float, vclip: float, decades: float = DECADES
) -> NDArray[np.uint8]:
    """Turn magnitudes into 8-bit log codes (the one definition).

    With ``lo = log10(vref) - decades`` and
    ``span = decades + log10(vclip / vref)``, a value v has
    ``x = (log10 v - lo) / span`` and code ``q = 0`` if not ``x > 0`` (v at
    or below the floor ``vref 10^-decades``, zero, negative or NaN), else
    ``q = 1 + rint(min(x, 1) (2^BITS - 2))``: codes 1..255 span floor..vclip
    logarithmically, values above vclip (and +inf) get 255. ``rint`` rounds
    half to even. Arithmetic is binary64 (``log10`` from NumPy).

    Parameters
    ----------
    values : ArrayLike
        Magnitudes (m/s).
    vref, vclip : float
        The companding parameters (m/s), ``0 < vref`` and ``vref 10^-decades
        < vclip``.
    decades : float, optional
        Decades below vref (a positive float; the store's ``decades``
        attribute, `DECADES` by default).

    Returns
    -------
    NDArray[np.uint8]
        Codes, the shape of `values`.
    """
    v = np.asarray(values, dtype=np.float64)
    lo = math.log10(vref) - decades
    span = decades + math.log10(vclip / vref)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (np.log10(v) - lo) / span
    positive = x > 0
    top = 2**BITS - 2
    q = 1.0 + np.rint(np.minimum(np.where(positive, x, 0.0), 1.0) * top)
    return np.where(positive, q, 0.0).astype(np.uint8)


def expand(
    codes: ArrayLike, vref: float, vclip: float, decades: float = DECADES
) -> NDArray[np.float64]:
    """Turn 8-bit log codes back into magnitudes (inverse of `compand`).

    Code 0 ("below floor") gives 0; code q >= 1 gives
    ``10^(lo + (q - 1) / (2^BITS - 2) span)``, so code 1 is the floor
    ``vref 10^-decades`` and code 255 is vclip. Arithmetic is binary64;
    viewers may cast the result to binary32.

    Parameters
    ----------
    codes : ArrayLike
        Codes 0..255 (integers; a fractional code is evaluated by the same
        formula, for q >= 1).
    vref, vclip : float
        The companding parameters (m/s).
    decades : float, optional
        Decades below vref, as in `compand`.

    Returns
    -------
    NDArray[np.float64]
        Magnitudes (m/s), the shape of `codes`.
    """
    q = np.asarray(codes, dtype=np.float64)
    lo = math.log10(vref) - decades
    span = decades + math.log10(vclip / vref)
    value = 10.0 ** (lo + (q - 1.0) / (2**BITS - 2) * span)
    return np.where(q >= 1, value, 0.0)


# ==========================================================================
# Units: values of the ``units`` attribute
# ==========================================================================

ATTR_UNITS: Final = "units"
"""Attribute every dataset carries, holding its unit string. A coded
dataset's unit is that of its decoded values."""

UNITS_VELOCITY: Final = "m/s"
"""Unit of velocity (metres per second); also of Vs and Vp."""

UNITS_METRES: Final = "m"
"""Unit of SW4 lengths and of slip (metres)."""

UNITS_KM: Final = "km"
"""Unit of world-frame positions (kilometres)."""

UNITS_SECONDS: Final = "s"
"""Unit of times: SW4 simulation time (seconds)."""

UNITS_MOMENT_RATE: Final = "N m/s"
"""Unit of moment-rate curves (newton metres per second)."""

UNITS_DENSITY: Final = "kg/m^3"
"""Unit of density (kilograms per cubic metre)."""

UNITS_DIMENSIONLESS: Final = "1"
"""Unit of dimensionless datasets: indices and LUT colours."""

# ==========================================================================
# Root attributes (DESIGN.md §4.2)
# ==========================================================================

ATTR_FORMAT_VERSION: Final = "format_version"
"""Root attribute: equal to `FORMAT_VERSION` (int)."""
ATTR_CREATED_BY: Final = "created_by"
"""Root attribute: the writing program and its version (str)."""
ATTR_CREATED_UTC: Final = "created_utc"
"""Root attribute: ISO-8601 UTC creation time (str)."""
ATTR_SOURCE_SSI: Final = "source_ssi"
"""Root attribute: path of the SW4 ``.ssi`` read (str)."""
ATTR_SOURCE_INPUT: Final = "source_input"
"""Root attribute: path of the SW4 ``.in`` read (str)."""
ATTR_SOURCE_FIELDS: Final = "source_fields"
"""Root attribute: path of the rupture fields file, or empty if none (str)."""
ATTR_SSI_HEADER_SHA256: Final = "ssi_header_sha256"
"""Root attribute: SHA-256 hex digest of the ``.ssi`` header (str)."""
ATTR_H_M: Final = "h_m"
"""Root attribute: level-0 node spacing h of the store (m, float):
`ATTR_SOURCE_H_M` x the decimation factor; nominal for a curvilinear run."""
ATTR_SOURCE_H_M: Final = "source_h_m"
"""Root attribute: node spacing of the ``.ssi`` (m, float), before the
decimation to the finest stored spacing (DESIGN.md §29)."""
ATTR_SOURCE_FACTORS: Final = "source_factors"
"""Root attribute: per-axis power-of-two factors (fi, fj, fk) of the block
mean taking the ``.ssi``'s nodes to level 0 (int[3]; all 1 without
decimation). Node n of level 0 is the mean of source nodes n f .. n f + f - 1
(the last edge-replicated), placed like pyramid nodes at origin + n h."""
ATTR_ORIGIN_M: Final = "origin_m"
"""Root attribute: SW4 coordinate (x0, y0, z0) of node (0, 0, 0) (m,
float[3]); for a curvilinear run z0 means "layer k = 0"."""
ATTR_SHAPE: Final = "shape"
"""Root attribute: level-0 node counts (ni, nj, nk) of the store (int[3]):
the ``.ssi``'s, divided by `ATTR_SOURCE_FACTORS` and rounded up."""
ATTR_LEVELS: Final = "levels"
"""Root attribute: number of pyramid levels, level 0 included (int)."""
ATTR_AZIMUTH_DEG: Final = "azimuth_deg"
"""Root attribute: azimuth of SW4's x axis, clockwise from north (degrees, float)."""
ATTR_LON_LAT_ORIGIN: Final = "lon_lat_origin"
"""Root attribute: longitude, latitude of SW4's grid command (degrees, float[2])."""
ATTR_PROJECTION: Final = "projection"
"""Root attribute: SW4's map projection as a PROJ string (str)."""
ATTR_DUMP_INTERVAL: Final = "dump_interval"
"""Root attribute: solver steps between SW4's frames (int)."""
ATTR_SOLVER_DT_S: Final = "solver_dt_s"
"""Root attribute: SW4 solver time step (s, float)."""
ATTR_TIME_STRIDE: Final = "time_stride"
"""Root attribute: SW4 frames per stored frame, the window length (int >= 1;
the last window may be shorter)."""
ATTR_TIME_AGGREGATE: Final = "time_aggregate"
"""Root attribute: one of `TIME_AGGREGATES` (str): ``none`` stores every SW4
frame (time_stride 1); ``max`` stores the per-node maximum of mag over each
window of time_stride SW4 frames (preset ``small``, an envelope)."""
TIME_AGGREGATES: Final = ("none", "max")
"""Values of `ATTR_TIME_AGGREGATE`."""
ATTR_INPUT_TOLERANCE: Final = "input_tolerance_m_s"
"""Root attribute: absolute error bound of the ``.ssi`` (m/s, float): the
effective H5Z-ZFP fixed-accuracy tolerance 2^minexp, 0 if the file is
uncompressed or not in fixed-accuracy mode. The companding floor is
max(vref 10^-DECADES, this), recorded as the coded datasets' decades."""
ATTR_FRAME_DT_S: Final = "frame_dt_s"
"""Root attribute: time between stored frames, time_stride x dump_interval x
solver_dt_s (s, float)."""
ATTR_CURVILINEAR: Final = "curvilinear"
"""Root attribute: whether SW4's top grid is curvilinear (bool); the store is
then in index space and has the ``/grid`` datasets."""
ATTR_F_MAX_HZ: Final = "f_max_hz"
"""Root attribute: estimated maximum frequency of the wavefield (Hz, float)."""
ATTR_F_MAX_SOURCE: Final = "f_max_source"
"""Root attribute: one of `F_MAX_SOURCES` (str)."""
ATTR_QUANTITY_CHECK: Final = "quantity_check"
"""Root attribute: JSON object of the velocity check V1's numbers (str)."""
ATTR_WORLD_FRAME: Final = "world_frame"
"""Root attribute: equal to `WORLD_FRAME` (str)."""
ATTR_LAYOUT: Final = "layout"
"""Root attribute: JSON object of the physical layout
(``store.layout.Layout.to_json``): preset, time_stride, time_aggregate,
level0_nk (k extent of ``/vol0``, nk), pyramid_max_values, chunk shapes and
codec, so a reader never infers them from the data (json)."""

ROOT_ATTRS: Final = (
    ATTR_FORMAT_VERSION,
    ATTR_CREATED_BY,
    ATTR_CREATED_UTC,
    ATTR_SOURCE_SSI,
    ATTR_SOURCE_INPUT,
    ATTR_SOURCE_FIELDS,
    ATTR_SSI_HEADER_SHA256,
    ATTR_H_M,
    ATTR_SOURCE_H_M,
    ATTR_SOURCE_FACTORS,
    ATTR_ORIGIN_M,
    ATTR_SHAPE,
    ATTR_LEVELS,
    ATTR_AZIMUTH_DEG,
    ATTR_LON_LAT_ORIGIN,
    ATTR_PROJECTION,
    ATTR_DUMP_INTERVAL,
    ATTR_SOLVER_DT_S,
    ATTR_TIME_STRIDE,
    ATTR_TIME_AGGREGATE,
    ATTR_INPUT_TOLERANCE,
    ATTR_FRAME_DT_S,
    ATTR_CURVILINEAR,
    ATTR_F_MAX_HZ,
    ATTR_F_MAX_SOURCE,
    ATTR_QUANTITY_CHECK,
    ATTR_WORLD_FRAME,
    ATTR_LAYOUT,
)
"""Every root attribute a store must have."""

ATTR_PREPARE_OPTIONS: Final = "prepare_options"
"""Optional root attribute: JSON object of the ``prepare`` options (str)."""
ATTR_COMPRESSION_RATIO: Final = "compression_ratio"
"""Optional root attribute: raw float32 bytes of the three ``.ssi``
components over the stored bytes of the coded datasets (dimensionless,
float)."""
ATTR_LEVEL0_NK: Final = "level0_nk"
"""Root attribute (and `GRIDS_GROUP` attribute), slab stores only (DESIGN.md
§32.3, ``prepare --slab-depth-m``): the number K0 >= 1 of level-0 layers
stored for the volume (k = 0 .. K0 - 1, the layers whose depth below the free
surface is at most the slab depth: SW4 z for a Cartesian grid, the per-layer
mean z for a curvilinear one) when volume_finest_level N > 0 (int). Then
``/vol0/mag``, ``/material/vol0/vs_code`` and `PEAK_LEVEL0` exist with K0
layers, and levels N and coarser cover the whole grid as without a slab; the
layout's ``level0_nk`` equals K0. Absent: no slab (level 0 is stored for the
whole grid if N = 0, not at all otherwise). Readers use level 0 where it
exists and the finest other level elsewhere."""
ATTR_SLAB_DEPTH_M: Final = "slab_depth_m"
"""Root (and `GRIDS_GROUP`) attribute, with `ATTR_LEVEL0_NK`: the depth of the
deepest level-0 layer stored (m, SW4 z, mean z if curvilinear): the slab depth
actually achieved, at most the requested one (float)."""
ATTR_GRID_COUNT: Final = "grid_count"
"""Root attribute, multi-grid stores only (format 3): the number of
``/grids/{grid}`` groups, grid 0 the top grid and grid numbers increasing
downwards (int >= 2). Its presence is what makes a store multi-grid: the
root's shape, levels, layout, spacing, origin, curvilinear flag and
volume_finest_level then describe grid 0 (which owns the surface datasets),
and ``/vol{L}/mag``, ``/peak/mag`` and ``/material/vol{L}/vs_code`` are absent
(each grid has its own under ``/grids/{grid}``)."""
ATTR_INTERFACE_LAYER: Final = "interface_layer"
"""Root attribute, multi-grid stores only: which grid keeps the node layer
SW4 writes in both grids at an interface (str, `INTERFACE_LAYER_UPPER`)."""
INTERFACE_LAYER_UPPER: Final = "upper"
"""`ATTR_INTERFACE_LAYER` value: the upper (finer, shallower) grid keeps the
shared layer as its last layer; the lower grid's first source layer is
dropped (`ATTR_SOURCE_K_DROPPED`), so stacked grids store each depth once."""
ATTR_VOLUME_FINEST_LEVEL: Final = "volume_finest_level"
"""Optional root attribute: the finest pyramid level N stored for the volume
(int, 0 <= N < levels; absent means 0, DESIGN.md §31). ``/vol{L}/mag`` exists
for N <= L < levels only, `PEAK` is stored at level N and the Vs codes start
at level N; the surface pyramid (``/surface{L}/mag``) and the surface peak
always start at level 0."""

F_MAX_SOURCES: Final = ("prefilter", "spectrum")
"""Values of `ATTR_F_MAX_SOURCE`: SW4's lowpass prefilter corner, or the 99%
energy frequency of the averaged power spectrum of sampled nodes."""

# ==========================================================================
# Coded-dataset attributes
# ==========================================================================

ATTR_COMPANDING: Final = "companding"
"""Coded-dataset attribute: `COMPANDING_LOG` (str)."""
ATTR_VREF: Final = "vref"
"""Coded-dataset attribute: companding vref (m/s, float)."""
ATTR_VCLIP: Final = "vclip"
"""Coded-dataset attribute: companding vclip (m/s, float)."""
ATTR_DECADES: Final = "decades"
"""Coded-dataset attribute: effective decades below vref, log10(vref / floor)
with floor = max(vref 10^-DECADES, input tolerance) (float in (0, DECADES];
`effective_decades`), or a forced value; the same on every coded dataset."""
ATTR_BITS: Final = "bits"
"""Coded-dataset attribute: `BITS` (int)."""
ATTR_FORMULA: Final = "formula"
"""Coded-dataset attribute: `COMPANDING_FORMULA` (str)."""
ATTR_PREDICTOR: Final = "predictor"
"""Coded-dataset attribute: `PREDICTOR_K_DIFFERENCE`, `PREDICTOR_NONE` or
`PREDICTOR_CODEC`, always `predictor_of_codec` of the dataset's codec (str)."""
ATTR_FACTORS: Final = "factors"
"""Coded-dataset attribute: cumulative per-axis factors (fi, fj, fk) of the
dataset's level relative to level 0 (int[3]; fk = 1 for surfaces and peaks)."""

ATTR_CODEC: Final = "codec"
"""Coded-dataset (and Vs-code) attribute: the byte pipeline (str), a
``+``-separated list of `CODEC_STAGES` ending in `CODEC_ENTROPY`
(`parse_codec`). A Vs-code dataset without it is `CODEC_ZSTD`."""
CODEC_STAGES: Final = ("kdiff", "idiff", "jdiff", "lorenzo2")
"""Predictor stages of a codec (DESIGN.md §34). Each acts inside one chunk on
wrapping u8 values, on the chunk's spatial axes (i, j, k) of a dataset with a
k axis or (i, j) without: ``idiff``, ``jdiff`` and ``kdiff`` store
``(c[n] - c[n - 1]) mod 256`` along i, j or k, and the value itself at the
chunk-local first index; ``lorenzo2`` is the 2-D Lorenzo predictor in (i, j),
the same bytes as ``idiff`` then ``jdiff``. ``kdiff`` needs a k axis. The
writer applies the stages in the listed order; readers undo them in reverse
(wrapping cumulative sums), so a value depends only on chunk-local positions
at or before it, and HDF5's zero padding of edge chunks never matters."""
CODEC_ENTROPY: Final = "zstd"
"""Last element of every codec: one zstd frame per chunk (`ZSTD_FILTER_ID`)."""
CODEC_KDIFF_ZSTD: Final = "kdiff+zstd"
"""Legacy codec (stores before §34) of datasets with a k axis
(`PREDICTOR_K_DIFFERENCE`)."""
CODEC_ZSTD: Final = "zstd"
"""Legacy codec of datasets without a k axis (`PREDICTOR_NONE`)."""
CODEC_IDIFF_JDIFF_ZSTD: Final = "idiff+jdiff+zstd"
"""Default codec of volume, peak and Vs-volume codes at code step 1."""
CODEC_KDIFF_IDIFF_ZSTD: Final = "kdiff+idiff+zstd"
"""Default codec of volume codes at code step > 1."""
CODEC_LORENZO2_ZSTD: Final = "lorenzo2+zstd"
"""Default codec of surface, surface-peak and surface-Vs codes."""
CODECS: Final = (
    CODEC_KDIFF_ZSTD,
    CODEC_ZSTD,
    CODEC_IDIFF_JDIFF_ZSTD,
    CODEC_KDIFF_IDIFF_ZSTD,
    CODEC_LORENZO2_ZSTD,
)
"""Codecs written by some version of `prepare` (any `parse_codec`-valid
pipeline is readable)."""
LEGACY_PREDICTORS: Final = {
    CODEC_KDIFF_ZSTD: PREDICTOR_K_DIFFERENCE,
    CODEC_ZSTD: PREDICTOR_NONE,
}
"""`ATTR_PREDICTOR` of the legacy codecs; every other codec has `PREDICTOR_CODEC`."""

ATTR_CODE_STEP: Final = "code_step"
"""Coded-dataset attribute (optional, absent means 1): the code quantisation
step S of `CODE_STEPS`. With S > 1 the stored values (before the predictor)
are bin indices ``0 if c == 0 else 1 + (c - 1) // S`` of the codes c, and
readers map them back with `code_table` (bin centres, code 0 exact, error at
most (S - 1) / 2 codes). Peaks and Vs codes are always step 1."""
CODE_STEPS: Final = (1, 3, 5)
"""Allowed values of `ATTR_CODE_STEP`."""


class CodecError(ValueError):
    """A codec string that is not a valid pipeline, or a stage the data cannot take."""


def parse_codec(codec: str, spatial_rank: int | None = None) -> tuple[str, ...]:
    """The predictor stages of a codec, with ``lorenzo2`` kept as one stage.

    Parameters
    ----------
    codec : str
        A `ATTR_CODEC` value, e.g. ``"idiff+jdiff+zstd"``.
    spatial_rank : int or None, optional
        3 for a dataset with a k axis, 2 without; ``kdiff`` is refused for 2.

    Returns
    -------
    tuple[str, ...]
        The stages in writer order (empty for `CODEC_ZSTD`).

    Raises
    ------
    CodecError
        If the codec does not end in `CODEC_ENTROPY`, has an unknown or empty
        stage, or ``kdiff`` on a dataset without a k axis.
    """
    if not isinstance(codec, str):
        raise CodecError(f"codec {codec!r} is not a string.")
    parts = codec.split("+")
    if parts[-1] != CODEC_ENTROPY:
        raise CodecError(f"codec {codec!r} does not end in {CODEC_ENTROPY!r}.")
    stages = tuple(parts[:-1])
    for stage in stages:
        if stage not in CODEC_STAGES:
            raise CodecError(
                f"codec {codec!r} has unknown stage {stage!r} (known: {CODEC_STAGES})."
            )
    if spatial_rank == 2 and "kdiff" in stages:
        raise CodecError(f"codec {codec!r} has kdiff on a dataset without a k axis.")
    return stages


def predictor_of_codec(codec: str) -> str:
    """`ATTR_PREDICTOR` of a codec (`LEGACY_PREDICTORS`, else `PREDICTOR_CODEC`)."""
    return LEGACY_PREDICTORS.get(codec, PREDICTOR_CODEC)


def default_codec(spatial_rank: int, code_step: int = 1) -> str:
    """The codec `prepare` writes for a dataset of `spatial_rank` (2 or 3) at a code step."""
    if spatial_rank == 2:
        return CODEC_LORENZO2_ZSTD
    return CODEC_IDIFF_JDIFF_ZSTD if code_step == 1 else CODEC_KDIFF_IDIFF_ZSTD


def _check_step(step: int) -> int:
    if int(step) not in CODE_STEPS:
        raise CodecError(f"code step {step!r} is not one of {CODE_STEPS}.")
    return int(step)


def quantise_codes(codes: ArrayLike, step: int) -> NDArray[np.uint8]:
    """Bin indices of codes at `ATTR_CODE_STEP` `step` (the codes for step 1)."""
    step = _check_step(step)
    codes = np.asarray(codes, dtype=np.uint8)
    if step == 1:
        return codes
    return code_bins(step)[codes]


def code_bins(step: int) -> NDArray[np.uint8]:
    """The 256-entry code-to-bin-index table of `step`."""
    step = _check_step(step)
    c = np.arange(256)
    return np.where(c == 0, 0, 1 + (c - 1) // step).astype(np.uint8)


def code_table(step: int) -> NDArray[np.uint8]:
    """The 256-entry bin-index-to-code table of `step`: ``0`` for index 0, else
    ``min(S idx - (S - 1) / 2, 255)`` (the bin's centre); identity for step 1.
    Indices above the last bin map to 255."""
    step = _check_step(step)
    n = np.arange(256)
    return np.where(n == 0, 0, np.minimum(step * n - (step - 1) // 2, 255)).astype(
        np.uint8
    )


CODED_ATTRS: Final = (
    ATTR_CODEC,
    ATTR_COMPANDING,
    ATTR_VREF,
    ATTR_VCLIP,
    ATTR_DECADES,
    ATTR_BITS,
    ATTR_FORMULA,
    ATTR_PREDICTOR,
    ATTR_FACTORS,
)
"""Attributes of every coded dataset besides `ATTR_UNITS`. vref and vclip are
the same on every coded dataset of a store."""

# ==========================================================================
# Time and wavefield
# ==========================================================================

TIME_FRAME_S: Final = "/time/frame_s"
"""Dataset ``(nt,)`` f64, s: time of stored frame n, the time of the last SW4
frame of its window, min((n + 1) x time_stride, nt_ssi) x dump_interval x
solver_dt_s ((n + 1) x frame interval for stride 1; only the last window may
be partial). There is no t = 0 frame."""

VOLUME: Final = "/vol{level}/{field}"
"""Dataset ``(nt, ni_L, nj_L, nkv_L)`` u1, coded: the field at pyramid level
L, every level at full depth (``nkv_L = nk_L``) except level 0 of a store with
a shallow slab (`ATTR_LEVEL0_NK`), which holds layers k < level0_nk only. With time_aggregate ``max``
frame n is the per-node maximum over its window of SW4 frames, taken on the
``.ssi``'s nodes before the decimation and the pyramid."""

SURFACE: Final = "/surface{level}/{field}"
"""Dataset ``(nt, ni_L, nj_L)`` u1, coded: the field on the free surface
(k = 0) at pyramid level L, the 2D block mean with the level's (fi, fj)."""

PEAK: Final = "/peak/{field}"
"""Dataset ``(ni_N, nj_N, nk_N)`` u1, coded: per-node maximum over all SW4
frames of the field at the volume's finest level N
(`ATTR_VOLUME_FINEST_LEVEL`, level 0 when absent), the block mean of the
level-0 peaks with level N's factors."""

PEAK_LEVEL0: Final = "/peak/{field}_level0"
"""Dataset ``(ni, nj, nk_slab)`` u1, coded, slab stores only (`ATTR_LEVEL0_NK`,
nk_slab = level0_nk): the level-0 per-node peaks of the slab layers k < nk_slab
(factors (1, 1, 1)); `PEAK` keeps the whole grid at level N."""

SURFACE_PEAK: Final = "/peak/surface_{field}"
"""Dataset ``(ni, nj)`` u1, coded: the same on the free surface."""

STATS: Final = "/stats"
"""Group whose attributes hold statistics of the field's per-node peaks,
named by `STATS_KEY` and `SURFACE_STATS_KEY` (float, m/s)."""

FRAME_MAX: Final = "/stats/frame_max"
"""Dataset ``(nt,)`` f32, m/s: per stored frame, the maximum over level-0
nodes of the field."""

STATS_MEASURES: Final = FIELDS
"""Measures with statistics: the per-node peaks of each field."""

STATS_STATISTICS: Final = ("p50", "p99", "p99.9", "max")
"""Statistics over nodes of each measure's per-node peaks."""

STATS_KEY: Final = "{measure}_{statistic}"
"""`STATS` attribute over all level-0 volume nodes, e.g. ``mag_p99.9`` (vref)."""

SURFACE_STATS_KEY: Final = "surface_{measure}_{statistic}"
"""`STATS` attribute over the free surface, e.g. ``surface_mag_p99.9``."""

# --- Names kept for SsiStore (the raw ``.ssi`` reader), not part of format 2.

MIN_PYRAMID_EXTENT: Final = 32
"""Not part of format 2: the pyramid rule `SsiStore` applies to a raw
``.ssi`` (level L + 1 exists iff max(ni_L, nj_L) >= this)."""

PEAK_MEASURES: Final = ("hmag", "mag")
"""Not part of format 2: the peak measures `SsiStore` computes from a raw
``.ssi``."""

# ==========================================================================
# Material and curvilinear grid
# ==========================================================================

MATERIAL_NAMES: Final = ("vs", "vp", "rho")
"""Material properties: S and P wave speed (m/s) and density (kg/m^3)."""

MATERIAL: Final = "/material/{name}"
"""Dataset ``(ni, nj, nk)`` f32 gzip: a level-0 material property on the
store's nodes (index space for a curvilinear run), with attributes
`MATERIAL_ATTRS`."""

MATERIAL_ATTRS: Final = ("p1", "p99", "min", "max")
"""Attributes of each `MATERIAL` dataset: 1st and 99th percentile, minimum
and maximum over nodes (float, the dataset's unit)."""

MATERIAL_VS_LEVEL: Final = "/material/vol{level}/vs"
"""Dataset ``(ni_L, nj_L, nk_L)`` f32 gzip, for 1 <= L < levels: the Vs
pyramid with the wavefield's factors, the block mean of log10 Vs, stored as
Vs (m/s). Float-material stores only (written before DESIGN.md §31)."""

MATERIAL_VS_CODE: Final = "/material/vol{level}/vs_code"
"""Dataset ``(ni_L, nj_L, nkv_L)`` u1 zstd, chunked like the volume
(`PEAK_CHUNK`), for N <= L < levels (N = `ATTR_VOLUME_FINEST_LEVEL`) and for
level 0 over the slab layers k < level0_nk of a slab store (`ATTR_LEVEL0_NK`): the Vs
pyramid (block mean of log10 Vs with the wavefield's factors) as
`vs_encode` codes, with attributes `MATERIAL_ATTRS` (min and max are the
code range, the same on every Vs code dataset; p1 and p99 are over the
level-0 nodes) and `ATTR_VP_MAX`. Code-material stores (DESIGN.md §31) hold
these instead of `MATERIAL` and `MATERIAL_VS_LEVEL`."""

MATERIAL_VS_SURFACE_CODE: Final = "/material/surface_vs_code"
"""Dataset ``(ni, nj)`` u1 zstd, chunked `SURFACE_PEAK_CHUNK`: level-0 Vs on
the free surface (k = 0) as `vs_encode` codes, with the attributes of
`MATERIAL_VS_CODE`, so the top face stays at full resolution."""

ATTR_VP_MAX: Final = "vp_max"
"""Attribute of the Vs code datasets: the maximum P-wave speed over level-0
nodes (m/s, float; NaN without a P volimage). Vp itself is not stored."""

VS_CODE_FORMULA: Final = (
    "lo = log10(min); span = log10(max) - lo; "
    "q = rint(clip((log10(vs) - lo) / span, 0, 1) * 255); "
    "vs(q) = 10^(lo + q / 255 * span)"
)
"""Value of `ATTR_FORMULA` on the Vs code datasets."""


def vs_encode(vs: ArrayLike, vs_min: float, vs_max: float) -> NDArray[np.uint8]:
    """Turn Vs into u8 log codes between `vs_min` (code 0) and `vs_max` (255).

    Parameters
    ----------
    vs : ArrayLike
        Vs (m/s), > 0.
    vs_min, vs_max : float
        The code range (m/s), ``0 < vs_min <= vs_max``.

    Returns
    -------
    NDArray[np.uint8]
        Codes (`VS_CODE_FORMULA`), the shape of `vs`.
    """
    lo = math.log10(vs_min)
    span = max(math.log10(vs_max) - lo, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (np.log10(np.asarray(vs, dtype=np.float64)) - lo) / span
    return np.rint(np.clip(np.nan_to_num(x), 0.0, 1.0) * 255.0).astype(np.uint8)


def vs_decode(codes: ArrayLike, vs_min: float, vs_max: float) -> NDArray[np.float64]:
    """Turn Vs codes back into Vs (inverse of `vs_encode`).

    Parameters
    ----------
    codes : ArrayLike
        Codes 0..255.
    vs_min, vs_max : float
        The code range (m/s).

    Returns
    -------
    NDArray[np.float64]
        Vs (m/s), the shape of `codes`.
    """
    lo = math.log10(vs_min)
    span = math.log10(vs_max) - lo
    return 10.0 ** (lo + np.asarray(codes, dtype=np.float64) / 255.0 * span)


GRID_SURFACE_ELEVATION_M: Final = "/grid/surface_elevation_m"
"""Dataset ``(ni, nj)`` f32, m, curvilinear runs only: free-surface elevation,
-z of the ``.ssi`` ``z coordinates`` at k = 0."""

GRID_LAYER_DEPTH_M: Final = "/grid/layer_depth_m"
"""Dataset ``(nk,)`` f32, m, curvilinear runs only: mean over (i, j) of SW4 z
(down) of each layer k."""

GRID_LAYER_WEIGHT: Final = "/grid/layer_weight"
"""Dataset ``(nk,)`` f32, dimensionless, curvilinear runs only: per-layer
weight w(k) of the separable fit z(i, j, k) = layer_depth(k) - (e(i, j) - mean e) w(k),
e = surface elevation (least squares over (i, j) per layer; 1 at k = 0, 0 at a
flat bottom). The viewer displaces index space by it to draw the relief."""

# ==========================================================================
# Multi-grid stores (format 3, DESIGN.md §32)
# ==========================================================================

GRIDS_GROUP: Final = "/grids/{grid}"
"""Group of one grid of a multi-grid store (`ATTR_GRID_COUNT`), ``{grid}`` =
0 (the top grid) ... grid_count - 1, increasing downwards. It carries
`GRID_ATTRS` (and `STATS_KEY` statistics of the grid's level-0 peaks) and holds
the grid's wavefield, peak and Vs-code pyramids at its own spacing, node
counts and lateral window; chunk tables are at ``/index/grids/{grid}/...``.
Stored node (i, j, k) of a grid's level 0 sits at SW4 (x, y, z) =
``origin_m + (i, j, k) h_m`` (z nominal for a curvilinear grid; level L node n
at level-0 index ``f n + (f - 1) / 2`` as for the root pyramid)."""

GRIDS_VOLUME: Final = "/grids/{grid}/vol{level}/{field}"
"""Dataset ``(nt, ni_L, nj_L, nkv_L)`` u1 of one grid: as `VOLUME`, with the
grid's own levels ``volume_finest_level <= L < levels`` and level 0 over its
slab when the group has `ATTR_LEVEL0_NK` (group attributes)."""

GRIDS_PEAK_LEVEL0: Final = "/grids/{grid}/peak/{field}_level0"
"""Dataset ``(ni_g, nj_g, nk_slab_g)`` u1: as `PEAK_LEVEL0`, for a grid whose group
has `ATTR_LEVEL0_NK`."""

GRIDS_PEAK: Final = "/grids/{grid}/peak/{field}"
"""Dataset ``(ni_N, nj_N, nk_N)`` u1: as `PEAK`, at the grid's own
volume_finest_level."""

GRIDS_MATERIAL_VS_CODE: Final = "/grids/{grid}/material/vol{level}/vs_code"
"""Dataset ``(ni_L, nj_L, nk_L)`` u1: as `MATERIAL_VS_CODE`, for one grid. Every
grid and `MATERIAL_VS_SURFACE_CODE` share one code range (min, max), so Vs
colours agree across grids."""

GRIDS_LAYER_DEPTH_M: Final = "/grids/{grid}/grid/layer_depth_m"
"""Dataset ``(nk,)`` f32, m, curvilinear grids only: as `GRID_LAYER_DEPTH_M`
for this grid, d(k) of the separable fit z = d(k) - (e - mean e) w(k), with e
the dataset the group attribute `ATTR_SURFACE_ELEVATION` names."""

GRIDS_LAYER_WEIGHT: Final = "/grids/{grid}/grid/layer_weight"
"""Dataset ``(nk,)`` f32, curvilinear grids only: w(k) of that fit."""

GRIDS_SURFACE_ELEVATION_M: Final = "/grids/{grid}/grid/surface_elevation_m"
"""Dataset ``(ni, nj)`` f32, m, curvilinear grids below the top grid only:
e = -z of the grid's own first source layer (its upper interface) at its
level-0 nodes. Grid 0 refers to `GRID_SURFACE_ELEVATION_M` instead."""

ATTR_SW4_GRID_INDEX: Final = "sw4_grid_index"
"""`GRIDS_GROUP` attribute: SW4's index of the grid (0 = coarsest, deepest) (int)."""
ATTR_SOURCE_INDEX_START: Final = "source_index_start"
"""`GRIDS_GROUP` attribute: SW4's global 1-based (i, j, k) of the first source
node used (k after `ATTR_SOURCE_K_DROPPED`) (int[3])."""
ATTR_SOURCE_K_DROPPED: Final = "source_k_dropped"
"""`GRIDS_GROUP` attribute: source layers dropped at the grid's top: 1 for a
grid below another (its first layer is the upper grid's last,
`INTERFACE_LAYER_UPPER`), 0 for grid 0 (int)."""
ATTR_Z_FIRST_M: Final = "z_first_m"
"""`GRIDS_GROUP` attribute, Cartesian grids only: SW4 z of the first stored
level-0 layer (m, origin_m[2])."""
ATTR_Z_LAST_M: Final = "z_last_m"
"""`GRIDS_GROUP` attribute, Cartesian grids only: SW4 z of the last stored
level-0 layer, ``z_first_m + (nk - 1) h_m`` (m)."""
ATTR_DEPTH_TOP_M: Final = "depth_top_m"
"""`GRIDS_GROUP` attribute: SW4 z of the grid's upper bound (m): the interface
with the grid above (exclusive), or the nominal top (origin z) for grid 0."""
ATTR_DEPTH_BOTTOM_M: Final = "depth_bottom_m"
"""`GRIDS_GROUP` attribute: SW4 z of the grid's lower bound (m, inclusive):
the interface with the grid below, or the deepest source layer for the last
grid. Grid n owns depths depth_top_m < z <= depth_bottom_m (grid 0 also every
z above), so the grids tile depth exactly once; depth_top_m of grid n + 1
equals depth_bottom_m of grid n. Inside a Cartesian grid z maps to level-0
layer clamp(round((z - z_first_m) / h_m), 0, nk - 1); inside a curvilinear
grid to the nearest layer of the separable fit (`GRIDS_LAYER_DEPTH_M`)."""
ATTR_SURFACE_ELEVATION: Final = "surface_elevation"
"""`GRIDS_GROUP` attribute, curvilinear grids only: the path of the (ni, nj)
elevation e of the grid's layer fit (str): `GRID_SURFACE_ELEVATION_M` for grid
0, `GRIDS_SURFACE_ELEVATION_M` of the grid otherwise."""
ATTR_LAYER_FIT_ERROR_M: Final = "layer_fit_max_error_m"
"""`GRIDS_GROUP` attribute, curvilinear grids only: the largest |z - fit| over
the grid's level-0 nodes (m)."""
ATTR_TOP_SURFACE_FIT_ERROR_M: Final = "top_surface_fit_max_error_m"
"""`GRIDS_GROUP` attribute, curvilinear grids below grid 0 only: the largest
|z - fit| when the fit uses the top grid's free-surface elevation sampled at
this grid's nodes instead of its own e (m; NaN when the nodes do not
coincide). Small values mean one surface describes every curvilinear grid."""

GRID_ATTRS: Final = (
    ATTR_SW4_GRID_INDEX,
    "h_m",
    "source_h_m",
    "source_factors",
    "shape",
    "origin_m",
    "curvilinear",
    "levels",
    ATTR_VOLUME_FINEST_LEVEL,
    "layout",
    ATTR_SOURCE_INDEX_START,
    ATTR_SOURCE_K_DROPPED,
    ATTR_DEPTH_TOP_M,
    ATTR_DEPTH_BOTTOM_M,
    "input_tolerance_m_s",
)
"""Attributes every `GRIDS_GROUP` carries (the root's names mean the same for
the grid: ``h_m`` its stored level-0 spacing after decimation, ``shape`` its
level-0 node counts, ``layout`` its pyramid)."""

GRID_ATTRS_OPTIONAL: Final = (
    ATTR_LEVEL0_NK,
    ATTR_SLAB_DEPTH_M,
    ATTR_Z_FIRST_M,
    ATTR_Z_LAST_M,
    ATTR_SURFACE_ELEVATION,
    ATTR_LAYER_FIT_ERROR_M,
    ATTR_TOP_SURFACE_FIT_ERROR_M,
)
"""`GRIDS_GROUP` attributes present for Cartesian or curvilinear grids only."""

# ==========================================================================
# Display (DESIGN.md §7, §26.3)
# ==========================================================================

DISPLAY: Final = "/display"
"""Group whose attributes hold the default normalisation of each stored
display kind, named by `DISPLAY_KEY` and `SURFACE_DISPLAY_KEY`."""

DISPLAY_KEY: Final = "{kind}_vmax"
"""`DISPLAY` attribute: vmax of a display kind over all volume nodes (float,
m/s), the p99.9 of the per-node peaks."""

SURFACE_DISPLAY_KEY: Final = "surface_{kind}_vmax"
"""`DISPLAY` attribute: vmax of a display kind on the free surface (float, m/s)."""

DISPLAY_KINDS: Final = ("hmag", "mag", "up", "east", "north", "peak_hmag")
"""Display kinds the Python colour module knows (`sim_vis_3d.colour`); a
format-2 store has `STORED_DISPLAY_KINDS` only."""

STORED_DISPLAY_KINDS: Final = ("mag", "peak_mag")
"""Display kinds with a `DISPLAY_KEY` and `SURFACE_DISPLAY_KEY` attribute in
the store: the magnitude and its peak map."""

LUT_NAMES: Final = ("diverging", "magnitude", "vs", "slip")
"""Colour lookup tables stored in the file."""

LUT: Final = "/display/lut/{name}"
"""Dataset `LUT_SHAPE` u8 gzip: an sRGB colour lookup table."""

LUT_SHAPE: Final = (256, 3)
"""Shape of every LUT: 256 entries of (red, green, blue)."""

# ==========================================================================
# Rupture (DESIGN.md §4.2, §6); absent without a fields file
# ==========================================================================

RUPTURE: Final = "/rupture"
"""Group of the rupture products, with attributes `RUPTURE_ATTRS`."""

ATTR_CRS_WKT: Final = "crs_wkt"
"""`RUPTURE` attribute: WKT of the fields file's CRS (str)."""
ATTR_HYPOCENTRE_WORLD_KM: Final = "hypocentre_world_km"
"""`RUPTURE` attribute: hypocentre in world coordinates (km, float[3])."""
ATTR_HYPOCENTRE_SEGMENT: Final = "hypocentre_segment"
"""`RUPTURE` attribute: name of the segment holding the hypocentre (str)."""
ATTR_M0_GENERATOR_NM: Final = "m0_generator_nm"
"""`RUPTURE` attribute: seismic moment with the generator's rigidity (N m, float)."""
ATTR_M0_SW4_NM: Final = "m0_sw4_nm"
"""`RUPTURE` attribute: seismic moment with SW4's model rigidity (N m, float)."""
ATTR_PULSE_DT_S: Final = "pulse_dt_s"
"""`RUPTURE` attribute: sample interval of the slip-rate pulses (s, float)."""
ATTR_SLIP_MAX_M: Final = "slip_max_m"
"""`RUPTURE` attribute: maximum over cells of final slip (m, float)."""
ATTR_SOURCE_FORMAT_VERSION: Final = "source_format_version"
"""`RUPTURE` attribute: the fields file's ``format_version`` (int)."""

RUPTURE_ATTRS: Final = (
    ATTR_CRS_WKT,
    ATTR_HYPOCENTRE_WORLD_KM,
    ATTR_HYPOCENTRE_SEGMENT,
    ATTR_M0_GENERATOR_NM,
    ATTR_M0_SW4_NM,
    ATTR_PULSE_DT_S,
    ATTR_SLIP_MAX_M,
    ATTR_SOURCE_FORMAT_VERSION,
)
"""Every `RUPTURE` attribute, in DESIGN.md §4.2 order."""

RUPTURE_ISOCHRONES: Final = "/rupture/isochrones"
"""Group of per-segment isochrone groups, in fields-file segment order."""

RUPTURE_SEGMENTS: Final = "/rupture/segments"
"""Group of per-segment groups, in fields-file segment order."""

SEGMENT_QUAD_VERTICES_KM: Final = "/rupture/segments/{segment}/quad_vertices_km"
"""Dataset ``(4 Nc, 3)`` f32, world km: 4 unshared corners per occupied cell
(a, b), at the true nodes, in order (a, b), (a, b+1), (a+1, b+1), (a+1, b)."""

SEGMENT_TRIANGLES: Final = "/rupture/segments/{segment}/triangles"
"""Dataset ``(2 Nc, 3)`` u4: vertex indices into `SEGMENT_QUAD_VERTICES_KM`."""

SEGMENT_CELL_IJ: Final = "/rupture/segments/{segment}/cell_ij"
"""Dataset ``(Nc, 2)`` u4: (dip, strike) index of each occupied cell, in C
order over (dip, strike)."""

SEGMENT_SLIP_M: Final = "/rupture/segments/{segment}/slip_m"
"""Dataset ``(nr, Nc)`` f32, m: each cell's slip so far at each
`RUPTURE_SLIP_TIME_S`."""

SEGMENT_FINAL_SLIP_M: Final = "/rupture/segments/{segment}/final_slip_m"
"""Dataset ``(Nc,)`` f32, m: each cell's final slip."""

SEGMENT_ONSET_S: Final = "/rupture/segments/{segment}/onset_s"
"""Dataset ``(Nc,)`` f32, s: each cell's rupture onset (= SW4 time)."""

RUPTURE_SLIP_TIME_S: Final = "/rupture/slip_time_s"
"""Dataset ``(nr,)`` f64, s: slip-frame times 0, frame_dt, ... up to the
last pulse end rounded up to a frame (SW4's frame interval)."""

MOMENT_RATE_TIME_S: Final = "/rupture/moment_rate/time_s"
"""Dataset ``(nm,)`` f64, s: moment-rate sample times, from t_min (a multiple
of pulse_dt) in steps of pulse_dt."""

MOMENT_RATE_CURVES: Final = ("sw4_mu_prefiltered", "sw4_mu", "generator")
"""Moment-rate curves, the default first: SW4-model rigidity with SW4's
prefilter applied; SW4-model rigidity; the generator's rigidity."""

MOMENT_RATE: Final = "/rupture/moment_rate/{curve}"
"""Dataset ``(nm,)`` f64, N m/s: one `MOMENT_RATE_CURVES` curve."""

ISOCHRONE_LEVEL_S: Final = "/rupture/isochrones/{segment}/level_s"
"""Dataset ``(nlines,)`` f64, s: onset time of each isochrone polyline."""

ISOCHRONE_POLYLINES: Final = "/rupture/isochrones/{segment}/polylines"
"""Dataset ``(P, 3)`` f32, world km: all polyline vertices, concatenated."""

ISOCHRONE_OFFSETS: Final = "/rupture/isochrones/{segment}/offsets"
"""Dataset ``(nlines + 1,)`` u4: polyline n is
``polylines[offsets[n]:offsets[n + 1]]``."""

# ==========================================================================
# Geographic context (sim_vis_3d.context); absent group = no context
# ==========================================================================

CONTEXT: Final = "/context"
"""Group of the geographic context (towns, stations, coast, lakes, rivers,
roads, basin outlines) in world km, with attributes `CONTEXT_ATTRS`. Added by
``prepare`` or ``sim-vis-3d context``; replaced as a whole, never partially.
Strings are UTF-8 bytes in a ``|u1`` blob with a ``<u4`` offsets array (name
n is ``name_utf8[name_offsets[n]:name_offsets[n + 1]]``), so a reader needs no
HDF5 string type."""

CONTEXT_PLACES: Final = "/context/places"
"""Group of the labelled points, one row per place across its datasets,
ordered by kind then rank."""

CONTEXT_LINES: Final = "/context/lines"
"""Group of one group per `CONTEXT_LINE_KINDS` value present."""

CONTEXT_PLACE_KINDS: Final = ("town", "station")
"""Values of `PLACE_KIND`, by code: 0 a populated place (city, town, village
or hamlet), 1 a seismic station."""

CONTEXT_LINE_KINDS: Final = ("coast", "lake", "river", "road", "basin")
"""Line kinds under `CONTEXT_LINES`: coastline rings, lake outlines, wide
river outlines, state highways and sedimentary basin outlines."""

ATTR_CONTEXT_SOURCES: Final = "sources"
"""`CONTEXT` attribute: JSON object ``{"sources": [...]}``, one entry per
data source with keys key, title, licence, url, retrieved; the ``source``
datasets index this list (json)."""
ATTR_CONTEXT_ATTRIBUTION: Final = "attribution"
"""`CONTEXT` attribute: one line of attribution text to show with the
context (str)."""
ATTR_CONTEXT_PLACE_MARGIN_KM: Final = "place_margin_km"
"""`CONTEXT` attribute: places are kept within this distance outside the
store's horizontal extent (km, float); lines are clipped to the extent."""
ATTR_CONTEXT_TOLERANCE_KM: Final = "simplify_tolerance_km"
"""`CONTEXT` attribute: Douglas-Peucker tolerance the lines were simplified
with, about half the node spacing (km, float)."""

CONTEXT_ATTRS: Final = (
    ATTR_CONTEXT_SOURCES,
    ATTR_CONTEXT_ATTRIBUTION,
    ATTR_CONTEXT_PLACE_MARGIN_KM,
    ATTR_CONTEXT_TOLERANCE_KM,
)
"""Every `CONTEXT` attribute."""

PLACE_XY_KM: Final = "/context/places/xy_km"
"""Dataset ``(npl, 2)`` f32, world km: (X, Y) of each place (X = SW4 y,
Y = SW4 x, both / 1000)."""

PLACE_ELEVATION_M: Final = "/context/places/elevation_m"
"""Dataset ``(npl,)`` f32, m: the store's free-surface elevation under each
place (bilinear in `GRID_SURFACE_ELEVATION_M`, clamped to the grid), 0 for a
flat run."""

PLACE_KIND: Final = "/context/places/kind"
"""Dataset ``(npl,)`` u1: index into `CONTEXT_PLACE_KINDS`."""

PLACE_RANK: Final = "/context/places/rank"
"""Dataset ``(npl,)`` u4: label priority within the place's kind, 0 the most
prominent (towns by population, stations by start date)."""

PLACE_SOURCE: Final = "/context/places/source"
"""Dataset ``(npl,)`` u1: index into the `ATTR_CONTEXT_SOURCES` list."""

PLACE_NAME_OFFSETS: Final = "/context/places/name_offsets"
"""Dataset ``(npl + 1,)`` u4: byte offsets of each name in `PLACE_NAME_UTF8`."""

PLACE_NAME_UTF8: Final = "/context/places/name_utf8"
"""Dataset ``(nbp,)`` u1: all place names (station codes for stations), UTF-8,
concatenated without separators."""

LINE_VERTICES_KM: Final = "/context/lines/{line_kind}/vertices_km"
"""Dataset ``(nv, 2)`` f32, world km: (X, Y) of every vertex of every
feature of the kind, concatenated."""

LINE_OFFSETS: Final = "/context/lines/{line_kind}/offsets"
"""Dataset ``(nf + 1,)`` u4: feature n is ``vertices_km[offsets[n]:offsets[n + 1]]``."""

LINE_CLOSED: Final = "/context/lines/{line_kind}/closed"
"""Dataset ``(nf,)`` u1: 1 if feature n is a closed ring lying wholly inside
the extent (its last vertex repeats its first), 0 for an open polyline (a
line, or the visible pieces of a ring the extent cuts)."""

LINE_SOURCE: Final = "/context/lines/{line_kind}/source"
"""Dataset ``(nf,)`` u1: provenance of feature n, an index into the
`ATTR_CONTEXT_SOURCES` list (e.g. NZCVM outlines or derived from this
store's Vs)."""

LINE_NAME_OFFSETS: Final = "/context/lines/{line_kind}/name_offsets"
"""Dataset ``(nf + 1,)`` u4: byte offsets of each feature's name in
`LINE_NAME_UTF8` (equal offsets: no name)."""

LINE_NAME_UTF8: Final = "/context/lines/{line_kind}/name_utf8"
"""Dataset ``(nbl,)`` u1: feature names (e.g. basin names), UTF-8, concatenated."""

# ==========================================================================
# Dataset tables, for checking writers and non-Python readers
# ==========================================================================

CODED_DATASETS: Final = (
    VOLUME,
    SURFACE,
    PEAK,
    SURFACE_PEAK,
    PEAK_LEVEL0,
    GRIDS_VOLUME,
    GRIDS_PEAK,
    GRIDS_PEAK_LEVEL0,
)
"""Path templates of the coded (u1, zstd, chunk-tabled) datasets."""

DATASET_DTYPES: Final = {
    TIME_FRAME_S: "<f8",
    VOLUME: "|u1",
    SURFACE: "|u1",
    PEAK: "|u1",
    SURFACE_PEAK: "|u1",
    FRAME_MAX: "<f4",
    MATERIAL: "<f4",
    MATERIAL_VS_LEVEL: "<f4",
    MATERIAL_VS_CODE: "|u1",
    MATERIAL_VS_SURFACE_CODE: "|u1",
    GRID_SURFACE_ELEVATION_M: "<f4",
    GRID_LAYER_DEPTH_M: "<f4",
    GRID_LAYER_WEIGHT: "<f4",
    PEAK_LEVEL0: "|u1",
    GRIDS_VOLUME: "|u1",
    GRIDS_PEAK: "|u1",
    GRIDS_PEAK_LEVEL0: "|u1",
    GRIDS_MATERIAL_VS_CODE: "|u1",
    GRIDS_LAYER_DEPTH_M: "<f4",
    GRIDS_LAYER_WEIGHT: "<f4",
    GRIDS_SURFACE_ELEVATION_M: "<f4",
    LUT: "|u1",
    SEGMENT_QUAD_VERTICES_KM: "<f4",
    SEGMENT_TRIANGLES: "<u4",
    SEGMENT_CELL_IJ: "<u4",
    SEGMENT_SLIP_M: "<f4",
    SEGMENT_FINAL_SLIP_M: "<f4",
    SEGMENT_ONSET_S: "<f4",
    RUPTURE_SLIP_TIME_S: "<f8",
    MOMENT_RATE_TIME_S: "<f8",
    MOMENT_RATE: "<f8",
    ISOCHRONE_LEVEL_S: "<f8",
    ISOCHRONE_POLYLINES: "<f4",
    ISOCHRONE_OFFSETS: "<u4",
    PLACE_XY_KM: "<f4",
    PLACE_ELEVATION_M: "<f4",
    PLACE_KIND: "|u1",
    PLACE_RANK: "<u4",
    PLACE_SOURCE: "|u1",
    PLACE_NAME_OFFSETS: "<u4",
    PLACE_NAME_UTF8: "|u1",
    LINE_VERTICES_KM: "<f4",
    LINE_OFFSETS: "<u4",
    LINE_CLOSED: "|u1",
    LINE_SOURCE: "|u1",
    LINE_NAME_OFFSETS: "<u4",
    LINE_NAME_UTF8: "|u1",
}
"""NumPy dtype string of every dataset, keyed by its path template."""

DATASET_UNITS: Final = {
    TIME_FRAME_S: UNITS_SECONDS,
    VOLUME: UNITS_VELOCITY,
    SURFACE: UNITS_VELOCITY,
    PEAK: UNITS_VELOCITY,
    SURFACE_PEAK: UNITS_VELOCITY,
    FRAME_MAX: UNITS_VELOCITY,
    "/material/vs": UNITS_VELOCITY,
    "/material/vp": UNITS_VELOCITY,
    "/material/rho": UNITS_DENSITY,
    MATERIAL_VS_LEVEL: UNITS_VELOCITY,
    MATERIAL_VS_CODE: UNITS_VELOCITY,
    MATERIAL_VS_SURFACE_CODE: UNITS_VELOCITY,
    GRID_SURFACE_ELEVATION_M: UNITS_METRES,
    GRID_LAYER_DEPTH_M: UNITS_METRES,
    GRID_LAYER_WEIGHT: UNITS_DIMENSIONLESS,
    PEAK_LEVEL0: UNITS_VELOCITY,
    GRIDS_VOLUME: UNITS_VELOCITY,
    GRIDS_PEAK: UNITS_VELOCITY,
    GRIDS_PEAK_LEVEL0: UNITS_VELOCITY,
    GRIDS_MATERIAL_VS_CODE: UNITS_VELOCITY,
    GRIDS_LAYER_DEPTH_M: UNITS_METRES,
    GRIDS_LAYER_WEIGHT: UNITS_DIMENSIONLESS,
    GRIDS_SURFACE_ELEVATION_M: UNITS_METRES,
    LUT: UNITS_DIMENSIONLESS,
    SEGMENT_QUAD_VERTICES_KM: UNITS_KM,
    SEGMENT_TRIANGLES: UNITS_DIMENSIONLESS,
    SEGMENT_CELL_IJ: UNITS_DIMENSIONLESS,
    SEGMENT_SLIP_M: UNITS_METRES,
    SEGMENT_FINAL_SLIP_M: UNITS_METRES,
    SEGMENT_ONSET_S: UNITS_SECONDS,
    RUPTURE_SLIP_TIME_S: UNITS_SECONDS,
    MOMENT_RATE_TIME_S: UNITS_SECONDS,
    MOMENT_RATE: UNITS_MOMENT_RATE,
    ISOCHRONE_LEVEL_S: UNITS_SECONDS,
    ISOCHRONE_POLYLINES: UNITS_KM,
    ISOCHRONE_OFFSETS: UNITS_DIMENSIONLESS,
    PLACE_XY_KM: UNITS_KM,
    PLACE_ELEVATION_M: UNITS_METRES,
    PLACE_KIND: UNITS_DIMENSIONLESS,
    PLACE_RANK: UNITS_DIMENSIONLESS,
    PLACE_SOURCE: UNITS_DIMENSIONLESS,
    PLACE_NAME_OFFSETS: UNITS_BYTES,
    PLACE_NAME_UTF8: UNITS_DIMENSIONLESS,
    LINE_VERTICES_KM: UNITS_KM,
    LINE_OFFSETS: UNITS_DIMENSIONLESS,
    LINE_CLOSED: UNITS_DIMENSIONLESS,
    LINE_SOURCE: UNITS_DIMENSIONLESS,
    LINE_NAME_OFFSETS: UNITS_BYTES,
    LINE_NAME_UTF8: UNITS_DIMENSIONLESS,
}
"""Value of the ``units`` attribute of every dataset, keyed by its path
template (material datasets by full path)."""

ATTR_TYPES: Final[Mapping[str, str]] = {
    # Root attributes, required.
    ATTR_FORMAT_VERSION: "int",
    ATTR_CREATED_BY: "str",
    ATTR_CREATED_UTC: "str",
    ATTR_SOURCE_SSI: "str",
    ATTR_SOURCE_INPUT: "str",
    ATTR_SOURCE_FIELDS: "str",
    ATTR_SSI_HEADER_SHA256: "str",
    ATTR_H_M: "float",
    ATTR_SOURCE_H_M: "float",
    ATTR_SOURCE_FACTORS: "int[3]",
    ATTR_ORIGIN_M: "float[3]",
    ATTR_SHAPE: "int[3]",
    ATTR_LEVELS: "int",
    ATTR_AZIMUTH_DEG: "float",
    ATTR_LON_LAT_ORIGIN: "float[2]",
    ATTR_PROJECTION: "str",
    ATTR_DUMP_INTERVAL: "int",
    ATTR_SOLVER_DT_S: "float",
    ATTR_TIME_STRIDE: "int",
    ATTR_TIME_AGGREGATE: "str",
    ATTR_INPUT_TOLERANCE: "float",
    ATTR_FRAME_DT_S: "float",
    ATTR_CURVILINEAR: "bool",
    ATTR_F_MAX_HZ: "float",
    ATTR_F_MAX_SOURCE: "str",
    ATTR_QUANTITY_CHECK: "json",
    ATTR_WORLD_FRAME: "str",
    ATTR_LAYOUT: "json",
    # Root attributes, optional.
    ATTR_PREPARE_OPTIONS: "json",
    ATTR_COMPRESSION_RATIO: "float",
    ATTR_VOLUME_FINEST_LEVEL: "int",
    ATTR_GRID_COUNT: "int",
    ATTR_INTERFACE_LAYER: "str",
    ATTR_LEVEL0_NK: "int",
    ATTR_SLAB_DEPTH_M: "float",
    # Group attributes: /grids/{grid} (others as the root's).
    ATTR_SW4_GRID_INDEX: "int",
    ATTR_SOURCE_INDEX_START: "int[3]",
    ATTR_SOURCE_K_DROPPED: "int",
    ATTR_Z_FIRST_M: "float",
    ATTR_Z_LAST_M: "float",
    ATTR_DEPTH_TOP_M: "float",
    ATTR_DEPTH_BOTTOM_M: "float",
    ATTR_SURFACE_ELEVATION: "str",
    ATTR_LAYER_FIT_ERROR_M: "float",
    ATTR_TOP_SURFACE_FIT_ERROR_M: "float",
    # Group attributes: /stats and /display.
    STATS_KEY: "float",
    SURFACE_STATS_KEY: "float",
    DISPLAY_KEY: "float",
    SURFACE_DISPLAY_KEY: "float",
    # Group attributes: /rupture.
    ATTR_CRS_WKT: "str",
    ATTR_HYPOCENTRE_WORLD_KM: "float[3]",
    ATTR_HYPOCENTRE_SEGMENT: "str",
    ATTR_M0_GENERATOR_NM: "float",
    ATTR_M0_SW4_NM: "float",
    ATTR_PULSE_DT_S: "float",
    ATTR_SLIP_MAX_M: "float",
    ATTR_SOURCE_FORMAT_VERSION: "int",
    # Group attributes: /context.
    ATTR_CONTEXT_SOURCES: "json",
    ATTR_CONTEXT_ATTRIBUTION: "str",
    ATTR_CONTEXT_PLACE_MARGIN_KM: "float",
    ATTR_CONTEXT_TOLERANCE_KM: "float",
    # Dataset attributes.
    ATTR_UNITS: "str",
    ATTR_COMPANDING: "str",
    ATTR_VREF: "float",
    ATTR_VCLIP: "float",
    ATTR_DECADES: "float",
    ATTR_BITS: "int",
    ATTR_FORMULA: "str",
    ATTR_PREDICTOR: "str",
    ATTR_CODEC: "str",
    ATTR_CODE_STEP: "int",
    ATTR_FACTORS: "int[3]",
    "p1": "float",
    "p99": "float",
    "min": "float",
    "max": "float",
    ATTR_VP_MAX: "float",
}
"""Type of every attribute, keyed by its name (or name template). Types are
``"int"``, ``"float"``, ``"bool"``, ``"str"``, ``"json"`` (a str holding a
JSON object) and ``"int[N]"`` or ``"float[N]"`` (a 1-D array of N values)."""

DATASET_SHAPES: Final[Mapping[str, tuple[str | int, ...]]] = {
    TIME_FRAME_S: ("nt",),
    VOLUME: ("nt", "ni_L", "nj_L", "nkv_L"),
    SURFACE: ("nt", "ni_L", "nj_L"),
    PEAK: ("ni_N", "nj_N", "nk_N"),
    SURFACE_PEAK: ("ni", "nj"),
    FRAME_MAX: ("nt",),
    MATERIAL: ("ni", "nj", "nk"),
    MATERIAL_VS_LEVEL: ("ni_L", "nj_L", "nk_L"),
    MATERIAL_VS_CODE: ("ni_L", "nj_L", "nkv_L"),
    PEAK_LEVEL0: ("ni", "nj", "nk_slab"),
    MATERIAL_VS_SURFACE_CODE: ("ni", "nj"),
    GRID_SURFACE_ELEVATION_M: ("ni", "nj"),
    GRID_LAYER_DEPTH_M: ("nk",),
    GRID_LAYER_WEIGHT: ("nk",),
    GRIDS_VOLUME: ("nt", "ni_gL", "nj_gL", "nkv_gL"),
    GRIDS_PEAK: ("ni_gN", "nj_gN", "nk_gN"),
    GRIDS_PEAK_LEVEL0: ("ni_g", "nj_g", "nk_slab_g"),
    GRIDS_MATERIAL_VS_CODE: ("ni_gL", "nj_gL", "nkv_gL"),
    GRIDS_LAYER_DEPTH_M: ("nk_g",),
    GRIDS_LAYER_WEIGHT: ("nk_g",),
    GRIDS_SURFACE_ELEVATION_M: ("ni_g", "nj_g"),
    LUT: LUT_SHAPE,
    SEGMENT_QUAD_VERTICES_KM: ("4*Nc", 3),
    SEGMENT_TRIANGLES: ("2*Nc", 3),
    SEGMENT_CELL_IJ: ("Nc", 2),
    SEGMENT_SLIP_M: ("nr", "Nc"),
    SEGMENT_FINAL_SLIP_M: ("Nc",),
    SEGMENT_ONSET_S: ("Nc",),
    RUPTURE_SLIP_TIME_S: ("nr",),
    MOMENT_RATE_TIME_S: ("nm",),
    MOMENT_RATE: ("nm",),
    ISOCHRONE_LEVEL_S: ("nlines",),
    ISOCHRONE_POLYLINES: ("P", 3),
    ISOCHRONE_OFFSETS: ("nlines+1",),
    PLACE_XY_KM: ("npl", 2),
    PLACE_ELEVATION_M: ("npl",),
    PLACE_KIND: ("npl",),
    PLACE_RANK: ("npl",),
    PLACE_SOURCE: ("npl",),
    PLACE_NAME_OFFSETS: ("npl+1",),
    PLACE_NAME_UTF8: ("nbp",),
    LINE_VERTICES_KM: ("nv", 2),
    LINE_OFFSETS: ("nf+1",),
    LINE_CLOSED: ("nf",),
    LINE_SOURCE: ("nf",),
    LINE_NAME_OFFSETS: ("nf+1",),
    LINE_NAME_UTF8: ("nbl",),
}
"""Symbolic shape of every dataset, keyed by its path template. An entry is
an integer, a dimension symbol, ``"m*symbol"`` or ``"symbol+a"``. Symbols:
``nt`` stored frames; ``ni``, ``nj``, ``nk`` the level-0 node counts
(`ATTR_SHAPE`); ``ni_L``, ``nj_L``, ``nk_L`` the level-L extents
``ceil(n / f)`` with the level's factors; ``nkv_L`` equals ``nk_L`` except at
level 0, where it is the layout's ``level0_nk``; ``ni_N``, ``nj_N``, ``nk_N`` the
extents of the volume.s finest level N; ``Nc`` occupied cells of a
segment; ``nr`` slip frames; ``nm`` moment-rate samples; ``nlines``
isochrone polylines and ``P`` their vertices, per segment; ``npl`` context
places and ``nbp`` their name bytes; ``nf`` features, ``nv`` vertices and
``nbl`` name bytes of one context line kind; ``ni_g``, ``nj_g``, ``nk_g`` a
grid's level-0 node counts (its ``shape`` attribute), ``ni_gL`` ... its level-L
extents with its own factors and ``ni_gN`` ... those at its own
volume_finest_level; ``nkv_gL`` as ``nkv_L`` with the grid's layout; ``nk_slab``
and ``nk_slab_g`` the root's and a grid's `ATTR_LEVEL0_NK`."""
