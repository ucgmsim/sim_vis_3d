"""Check a display store: everything the viewer reads is there, shaped as `format` says, and decodes.

`verify_store` derives every dataset a store must hold, with its shape and dtype,
from the `format` path templates and each grid's `layout`, then checks coded
datasets (attributes, codec, code step, filter, chunks, chunk table against
HDF5's own index and the file size, a decoded sample), the grid tiling, frame
times, rupture indices and context offsets. It is ``sim-vis-3d verify`` and the
last step of ``prepare``.
"""

import itertools
import json
import math
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the zstd filter)
import numpy as np

from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import layout as lay
from sim_vis_3d.store.viewstore import GridMeta, grid_meta, read_coded

_COMPANDING = (fmt.ATTR_VREF, fmt.ATTR_VCLIP, fmt.ATTR_DECADES)
_VS_ATTRS = (*fmt.MATERIAL_ATTRS, fmt.ATTR_VP_MAX, fmt.ATTR_FORMULA, fmt.ATTR_CODEC)


def verify_store(path: Path | str) -> list[str]:
    """List the problems of a store, one message each (empty if it is sound)."""
    path = Path(path)
    try:
        file = h5py.File(path, "r")
    except OSError as error:
        return [f"Cannot open {path} as HDF5: {error}."]
    with file:
        check = _Check(file, path.stat().st_size)
        try:
            check.run()
        except (KeyError, TypeError, ValueError) as error:
            check.problem(f"Not checking further: {error}.")
        return check.problems


class _Check:
    """One store's checks; `problems` collects the messages."""

    def __init__(self, file: h5py.File, size: int) -> None:
        self.file, self.size = file, size
        self.problems: list[str] = []
        self.expected: set[str] = set()
        self.companding: tuple[float, ...] | None = None

    def problem(self, message: str) -> None:
        self.problems.append(message)

    def has_attrs(self, where: str, names: tuple[str, ...]) -> bool:
        attrs = self.file[where].attrs
        missing = [name for name in names if name not in attrs]
        for name in missing:
            self.problem(f"{where} attribute {name} is missing.")
        return not missing

    def group(self, path: str) -> bool:
        if isinstance(self.file.get(path), h5py.Group):
            return True
        self.problem(f"Group {path} is missing.")
        return False

    def dataset(
        self, template: str, shape: tuple[int | None, ...], **fields: object
    ) -> h5py.Dataset | None:
        """The dataset of `template` if present with its dtype, units and `shape` (None: any)."""
        path = template.format(**fields)
        self.expected.add(path)
        dataset = self.file.get(path)
        if not isinstance(dataset, h5py.Dataset):
            self.problem(f"Dataset {path} is missing.")
            return None
        if dataset.dtype.str != fmt.DATASET_DTYPES[template]:
            self.problem(
                f"{path} has dtype {dataset.dtype.str}, not {fmt.DATASET_DTYPES[template]}."
            )
        units = dataset.attrs.get(fmt.ATTR_UNITS)
        if units != fmt.DATASET_UNITS[template]:
            self.problem(
                f"{path} units is {units!r}, not {fmt.DATASET_UNITS[template]!r}."
            )
        if len(dataset.shape) != len(shape) or any(
            n is not None and n != got for n, got in zip(shape, dataset.shape)
        ):
            self.problem(f"{path} has shape {dataset.shape}, not {shape}.")
            return None
        return dataset

    # --- coded datasets ---------------------------------------------------------

    def coded(
        self,
        template: str,
        shape: tuple[int, ...],
        factors: tuple[int, int, int],
        *,
        time: bool,
        **fields: object,
    ) -> None:
        """Check a coded dataset: companding, factors, codec, step, filter, chunks, table, decode."""
        dataset = self.dataset(template, shape, **fields)
        if dataset is None or not self.has_attrs(dataset.name, fmt.CODED_ATTRS):
            return
        path, attrs = dataset.name, dataset.attrs
        rank = len(shape) - time
        companding = tuple(float(attrs[name]) for name in _COMPANDING)
        vref, vclip, decades = companding
        if self.companding is None:
            self.companding = companding
            if not 0 < decades <= fmt.DECADES or not vclip > vref * 10.0**-decades:
                self.problem(f"{path} has a bad companding {companding}.")
        elif companding != self.companding:
            self.problem(
                f"{path} companding {companding} differs from {self.companding}."
            )
        if list(attrs[fmt.ATTR_FACTORS]) != list(factors):
            self.problem(
                f"{path} factors {list(attrs[fmt.ATTR_FACTORS])} are not {list(factors)}."
            )
        step = attrs[fmt.ATTR_CODE_STEP]
        if step not in (fmt.CODE_STEPS if time else (1,)):
            self.problem(f"{path} has code_step {step}.")
        chunk_rule = fmt.VOLUME_CHUNK if rank == 3 else fmt.SURFACE_CHUNK
        if self.zstd(path, attrs, rank, chunk_rule[1 - time :]):
            self.chunk_table(dataset, time)
            self.sample(dataset, rank, time)

    def zstd(
        self, path: str, attrs: h5py.AttributeManager, rank: int, rule: tuple[int, ...]
    ) -> bool:
        """Check the codec attribute, the one zstd filter and the chunk shape."""
        try:
            fmt.parse_codec(attrs[fmt.ATTR_CODEC], rank)
        except fmt.CodecError as error:
            self.problem(f"{path}: {error}")
            return False
        plist = self.file[path].id.get_create_plist()
        filters = [plist.get_filter(n)[0] for n in range(plist.get_nfilters())]
        if filters != [fmt.ZSTD_FILTER_ID]:
            self.problem(
                f"{path} has filters {filters}, not exactly zstd ({fmt.ZSTD_FILTER_ID})."
            )
            return False
        chunks, want = self.file[path].chunks, lay.clipped(rule, self.file[path].shape)
        if chunks != want:
            self.problem(f"{path} is chunked {chunks}, not {want}.")
            return False
        return True

    def chunk_table(self, dataset: h5py.Dataset, time: bool) -> None:
        """Check the chunk table against HDF5's chunk index and the file size."""
        path = lay.chunk_table_path(dataset.name)
        self.expected.add(path)
        table = self.file.get(path)
        if not isinstance(table, h5py.Dataset):
            self.problem(f"Chunk table {path} is missing.")
            return
        try:
            expected = lay.build_chunk_table(dataset, time_axis=time)
        except ValueError as error:
            self.problem(str(error))
            return
        if table.dtype.str != fmt.CHUNK_TABLE_DTYPE or table.shape != expected.shape:
            self.problem(
                f"Chunk table {path} is {table.dtype.str} {table.shape}, not"
                f" {fmt.CHUNK_TABLE_DTYPE} {expected.shape}."
            )
            return
        rows = table[()]
        if int((rows[..., 0] + rows[..., 1]).max(initial=0)) > self.size:
            self.problem(
                f"Chunk table {path} points past the end of the file ({self.size} B)."
            )
        if not np.array_equal(rows, expected):
            t, n = np.argwhere((rows != expected).any(axis=-1))[0]
            self.problem(
                f"Chunk table {path}: chunk {n} of frame {t} differs from HDF5's index."
            )

    def sample(self, dataset: h5py.Dataset, rank: int, time: bool) -> None:
        """Decode the first and last frame (or the whole of a static dataset)."""
        frames = (
            sorted({0, dataset.shape[0] - 1}) if time and dataset.shape[0] else [None]
        )
        try:
            for t in frames:
                box = [slice(None)] * dataset.ndim
                if t is not None:
                    box[0] = slice(t, t + 1)
                read_coded(dataset, dataset.attrs, box, rank)
        except (OSError, ValueError) as error:
            self.problem(f"{dataset.name} does not decode: {error}")

    def vs(self, template: str, shape: tuple[int, ...], **fields: object) -> None:
        """Check a Vs-code dataset: attributes, codec, filter, chunks, decode."""
        dataset = self.dataset(template, shape, **fields)
        if dataset is None or not self.has_attrs(dataset.name, _VS_ATTRS):
            return
        rank = len(shape)
        rule = fmt.PEAK_CHUNK if rank == 3 else fmt.SURFACE_PEAK_CHUNK
        if self.zstd(dataset.name, dataset.attrs, rank, rule):
            self.sample(dataset, rank, time=False)

    # --- the store ------------------------------------------------------------------

    def run(self) -> None:
        if not self.has_attrs("/", fmt.ROOT_ATTRS):
            return
        root = self.file.attrs
        if root[fmt.ATTR_FORMAT_VERSION] != fmt.FORMAT_VERSION:
            self.problem(
                f"Not checking further: the format version is"
                f" {root[fmt.ATTR_FORMAT_VERSION]}, not {fmt.FORMAT_VERSION}."
            )
            return
        if root[fmt.ATTR_WORLD_FRAME] != fmt.WORLD_FRAME:
            self.problem(f"world_frame is not {fmt.WORLD_FRAME!r}.")
        grids = self.grids(int(root[fmt.ATTR_GRID_COUNT]))
        if grids is None:
            return
        top = grids[0]
        frame_s = self.dataset(fmt.TIME_FRAME_S, (None,))
        if frame_s is None:
            return
        nt = frame_s.shape[0]
        self.frame_times(frame_s[()])
        self.dataset(fmt.FRAME_MAX, (nt,))
        for level, f in enumerate(top.layout.factors):
            shape = lay.level_extent(top.shape[:2], f[:2])
            self.coded(
                fmt.SURFACE, (nt, *shape), (f[0], f[1], 1), time=True, level=level
            )
        self.coded(fmt.SURFACE_PEAK, top.shape[:2], (1, 1, 1), time=False)
        material = fmt.MATERIAL_VS_SURFACE_CODE in self.file
        if material:
            self.vs(fmt.MATERIAL_VS_SURFACE_CODE, top.shape[:2])
        for name in fmt.LUT_NAMES:
            self.dataset(fmt.LUT, fmt.LUT_SHAPE, name=name)
        for grid in grids:
            self.grid_datasets(grid, nt, material)
        for group in (fmt.STATS, fmt.DISPLAY):
            self.group(group)
        if fmt.RUPTURE in self.file:
            self.rupture()
        if fmt.CONTEXT in self.file:
            self.context()
        stray: list[str] = []
        self.file.visititems(
            lambda name, obj: (
                stray.append(f"/{name}")
                if isinstance(obj, h5py.Dataset) and f"/{name}" not in self.expected
                else None
            )
        )
        for path in stray:
            self.problem(f"Unexpected dataset {path}.")

    def grids(self, count: int) -> list[GridMeta] | None:
        """Read and check every grid's attributes: layout, levels, slab, depth tiling."""
        grids = []
        for n in range(count):
            path = fmt.GRIDS_GROUP.format(grid=n)
            if not (self.group(path) and self.has_attrs(path, fmt.GRID_ATTRS)):
                return None
            attrs = self.file[path].attrs
            grid = grid_meta(self.file[path], n)
            layout = grid.layout
            nk = grid.shape[2]
            if layout.shape != grid.shape or layout.levels != int(
                attrs[fmt.ATTR_LEVELS]
            ):
                self.problem(f"{path} layout disagrees with its shape or levels.")
            if not 0 <= layout.volume_finest_level < layout.levels:
                self.problem(
                    f"{path} volume_finest_level {layout.volume_finest_level} is not in [0, {layout.levels})."
                )
                return None
            if layout.level0_nk != (grid.level0_nk or nk):
                self.problem(
                    f"{path} layout level0_nk {layout.level0_nk} is not {grid.level0_nk or nk}."
                )
            if grid.level0_nk and not (
                grid.level0_nk <= nk and layout.volume_finest_level > 0
            ):
                self.problem(
                    f"{path} level0_nk {grid.level0_nk} needs volume_finest_level > 0 and at most nk."
                )
            if not grid.depth_top_m < grid.depth_bottom_m:
                self.problem(f"{path} depth_top_m is not above depth_bottom_m.")
            if grids and not math.isclose(
                grid.depth_top_m, grids[-1].depth_bottom_m, abs_tol=1e-6
            ):
                self.problem(
                    f"{path} depth_top_m {grid.depth_top_m} is not grid {n - 1}'s depth_bottom_m."
                )
            grids.append(grid)
        root = self.file.attrs
        for key in (
            fmt.ATTR_SHAPE,
            fmt.ATTR_H_M,
            fmt.ATTR_LEVELS,
            fmt.ATTR_LAYOUT,
            fmt.ATTR_CURVILINEAR,
            fmt.ATTR_VOLUME_FINEST_LEVEL,
        ):
            if not np.array_equal(
                np.asarray(root[key]), np.asarray(self.file["/grids/0"].attrs[key])
            ):
                self.problem(f"/grids/0 {key} differs from the root's.")
        return grids

    def frame_times(self, frame_s: np.ndarray) -> None:
        """Check frame_dt_s and that frame n is at (n + 1) frame_dt_s, the last at most that."""
        root = self.file.attrs
        dt = float(root[fmt.ATTR_FRAME_DT_S])
        step = (
            int(root[fmt.ATTR_TIME_STRIDE])
            * int(root[fmt.ATTR_DUMP_INTERVAL])
            * float(root[fmt.ATTR_SOLVER_DT_S])
        )
        if not math.isclose(dt, step, rel_tol=1e-12):
            self.problem(
                f"frame_dt_s {dt} is not time_stride x dump_interval x solver_dt_s."
            )
        expected = (np.arange(len(frame_s)) + 1) * step
        last_ok = len(frame_s) < 2 or frame_s[-2] < frame_s[-1] <= expected[-1] * (
            1 + 1e-9
        )
        if not (
            np.allclose(frame_s[:-1], expected[:-1], rtol=1e-9, atol=0) and last_ok
        ):
            self.problem(f"{fmt.TIME_FRAME_S} is not (n + 1) x frame_dt_s.")

    def grid_datasets(self, grid: GridMeta, nt: int, material: bool) -> None:
        """Check one grid's volume levels, peaks, Vs codes and curvilinear fit."""
        layout, n = grid.layout, grid.position
        finest = layout.volume_finest_level
        for level in range(layout.levels):
            if grid.stores(level):
                shape = layout.volume_shape(level)
                self.coded(
                    fmt.GRIDS_VOLUME,
                    (nt, *shape),
                    layout.factors[level],
                    time=True,
                    grid=n,
                    level=level,
                )
                if material:
                    self.vs(fmt.GRIDS_MATERIAL_VS_CODE, shape, grid=n, level=level)
        peak_shape = lay.level_extent(grid.shape, layout.factors[finest])
        self.coded(
            fmt.GRIDS_PEAK, peak_shape, layout.factors[finest], time=False, grid=n
        )
        if grid.level0_nk:
            self.coded(
                fmt.GRIDS_PEAK_LEVEL0,
                (*grid.shape[:2], grid.level0_nk),
                (1, 1, 1),
                time=False,
                grid=n,
            )
        if not grid.curvilinear:
            return
        ni, nj, nk = grid.shape
        if n == 0:
            self.dataset(fmt.GRID_SURFACE_ELEVATION_M, (ni, nj))
            self.dataset(fmt.GRID_LAYER_DEPTH_M, (nk,))
            self.dataset(fmt.GRID_LAYER_WEIGHT, (nk,))
        else:
            self.dataset(fmt.GRIDS_SURFACE_ELEVATION_M, (ni, nj), grid=n)
        self.dataset(fmt.GRIDS_LAYER_DEPTH_M, (nk,), grid=n)
        self.dataset(fmt.GRIDS_LAYER_WEIGHT, (nk,), grid=n)
        where = fmt.GRIDS_GROUP.format(grid=n)
        elevation = self.file.get(
            str(self.file[where].attrs.get(fmt.ATTR_SURFACE_ELEVATION))
        )
        if not isinstance(elevation, h5py.Dataset) or elevation.shape != (ni, nj):
            self.problem(
                f"{where} surface_elevation is not a dataset of shape {(ni, nj)}."
            )

    # --- rupture and context ------------------------------------------------------

    def offsets(
        self, offsets: h5py.Dataset | None, length: int, what: str
    ) -> np.ndarray | None:
        """The offsets if they run from 0 to `length` without decreasing."""
        if offsets is None:
            return None
        o = offsets[()].astype(np.int64)
        if o.size == 0 or o[0] != 0 or np.any(np.diff(o) < 0) or o[-1] != length:
            self.problem(
                f"{offsets.name} does not run from 0 to {length} without decreasing ({what})."
            )
            return None
        return o

    def rupture(self) -> None:
        """Check the rupture's datasets, triangle indices and isochrone offsets."""
        if not (
            self.has_attrs(fmt.RUPTURE, fmt.RUPTURE_ATTRS)
            and self.group(fmt.RUPTURE_SEGMENTS)
        ):
            return
        names = list(self.file[fmt.RUPTURE_SEGMENTS])
        isochrones = self.file.get(fmt.RUPTURE_ISOCHRONES)
        if not isinstance(isochrones, h5py.Group) or list(isochrones) != names:
            self.problem(
                f"{fmt.RUPTURE_ISOCHRONES} members differ from the segments {names}."
            )
        if self.file[fmt.RUPTURE].attrs[fmt.ATTR_HYPOCENTRE_SEGMENT] not in names:
            self.problem("/rupture attribute hypocentre_segment is not a segment.")
        slip_time = self.dataset(fmt.RUPTURE_SLIP_TIME_S, (None,))
        nr = None if slip_time is None else slip_time.shape[0]
        rate_time = self.dataset(fmt.MOMENT_RATE_TIME_S, (None,))
        self.dataset(
            fmt.MOMENT_RATE, (None if rate_time is None else rate_time.shape[0],)
        )
        for name in names:
            cells = self.dataset(fmt.SEGMENT_CELL_IJ, (None, 2), segment=name)
            if cells is None:
                continue
            nc = cells.shape[0]
            self.dataset(fmt.SEGMENT_QUAD_VERTICES_KM, (4 * nc, 3), segment=name)
            triangles = self.dataset(fmt.SEGMENT_TRIANGLES, (2 * nc, 3), segment=name)
            self.dataset(fmt.SEGMENT_SLIP_M, (nr, nc), segment=name)
            self.dataset(fmt.SEGMENT_FINAL_SLIP_M, (nc,), segment=name)
            self.dataset(fmt.SEGMENT_ONSET_S, (nc,), segment=name)
            if (
                triangles is not None
                and triangles.size
                and int(triangles[()].max()) >= 4 * nc
            ):
                self.problem(
                    f"{triangles.name} indexes vertex {int(triangles[()].max())} of {4 * nc}."
                )
            levels = self.dataset(fmt.ISOCHRONE_LEVEL_S, (None,), segment=name)
            lines = self.dataset(fmt.ISOCHRONE_POLYLINES, (None, 3), segment=name)
            if levels is not None and lines is not None:
                offsets = self.dataset(
                    fmt.ISOCHRONE_OFFSETS, (levels.shape[0] + 1,), segment=name
                )
                self.offsets(offsets, lines.shape[0], "isochrone offsets")

    def names(
        self, offsets_template: str, utf8_template: str, count: int, **fields: object
    ) -> None:
        """Check a name blob and its offsets: monotone, ending at the blob, valid UTF-8."""
        blob = self.dataset(utf8_template, (None,), **fields)
        offsets = self.dataset(offsets_template, (count + 1,), **fields)
        if blob is None:
            return
        o = self.offsets(offsets, blob.shape[0], "context_offsets")
        if o is None:
            return
        data = blob[()].tobytes()
        try:
            for a, b in itertools.pairwise(o.tolist()):
                data[a:b].decode("utf-8")
        except UnicodeDecodeError:
            self.problem(f"{blob.name} holds invalid UTF-8 (context_offsets).")

    def codes_below(self, dataset: h5py.Dataset | None, limit: int, what: str) -> None:
        if dataset is not None and dataset.size and int(dataset[()].max()) >= limit:
            self.problem(
                f"{dataset.name} has a code not below {limit}, the {what} (context_codes)."
            )

    def context(self) -> None:
        """Check the context's places and line kinds: shapes, offsets, codes, closed rings."""
        if not self.has_attrs(fmt.CONTEXT, fmt.CONTEXT_ATTRS):
            return
        sources = len(
            json.loads(self.file[fmt.CONTEXT].attrs[fmt.ATTR_CONTEXT_SOURCES])[
                "sources"
            ]
        )
        xy = self.dataset(fmt.PLACE_XY_KM, (None, 2))
        if xy is not None:
            npl = xy.shape[0]
            self.dataset(fmt.PLACE_ELEVATION_M, (npl,))
            self.dataset(fmt.PLACE_RANK, (npl,))
            self.codes_below(
                self.dataset(fmt.PLACE_KIND, (npl,)),
                len(fmt.CONTEXT_PLACE_KINDS),
                "place kinds",
            )
            self.codes_below(self.dataset(fmt.PLACE_SOURCE, (npl,)), sources, "sources")
            self.names(fmt.PLACE_NAME_OFFSETS, fmt.PLACE_NAME_UTF8, npl)
        for kind in fmt.CONTEXT_LINE_KINDS:
            if fmt.LINE_OFFSETS.format(line_kind=kind) not in self.file:
                continue
            closed = self.dataset(fmt.LINE_CLOSED, (None,), line_kind=kind)
            vertices = self.dataset(fmt.LINE_VERTICES_KM, (None, 2), line_kind=kind)
            if closed is None or vertices is None:
                continue
            nf = closed.shape[0]
            self.codes_below(closed, 2, "closed flags")
            self.codes_below(
                self.dataset(fmt.LINE_SOURCE, (nf,), line_kind=kind), sources, "sources"
            )
            self.names(fmt.LINE_NAME_OFFSETS, fmt.LINE_NAME_UTF8, nf, line_kind=kind)
            o = self.offsets(
                self.dataset(fmt.LINE_OFFSETS, (nf + 1,), line_kind=kind),
                vertices.shape[0],
                "context_offsets",
            )
            if o is None:
                continue
            ring = closed[()] == 1
            starts, ends = o[:-1][ring], o[1:][ring]
            if np.any(ends - starts < 4):
                self.problem(
                    f"{closed.name} marks a feature of under 4 vertices closed (context_offsets)."
                )
            elif starts.size and not np.array_equal(
                vertices[()][starts], vertices[()][ends - 1]
            ):
                self.problem(
                    f"A closed feature of {vertices.name} does not end where it starts (context_offsets)."
                )
