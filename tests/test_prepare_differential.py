"""Properties of ``prepare`` over generated fake all-grid cases.

Differential: every stored value is checked against `analytic`'s closed-form
field on the source nodes it came from. Metamorphic: the codes do not depend
on the worker split, and the level-0 slab only adds level 0.
"""

import dataclasses
import itertools
import json
import math
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import analytic
import fake_sw4
import h5py
import numpy as np
import numpy.typing as npt
from conftest import QUICK, STORE_PROPERTY
from hypothesis import given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

from sim_vis_3d.cli import app
from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import prepare as pp
from sim_vis_3d.store.verify import verify_store
from sim_vis_3d.store.viewstore import ViewStore

SMALL_WINDOW_S = 0.5
"""Window of the ``small`` preset (s)."""


@dataclasses.dataclass(frozen=True)
class Case:
    """A drawn fake case and how to prepare it."""

    stack: tuple[fake_sw4.GridSpec, ...]
    topography: bool
    mode: Literal["vel", "mag"]
    nt: int
    options: pp.PrepareOptions


@st.composite
def stacks(draw: st.DrawFn) -> tuple[tuple[fake_sw4.GridSpec, ...], bool]:
    """1-3 grids, each the spacing of the one above or twice it, 3-7 layers each."""
    h = draw(st.sampled_from([200.0, 400.0]))
    topography = draw(st.booleans())
    specs = []
    top = 0.0
    for n in range(draw(st.integers(1, 3))):
        if n:
            h *= draw(st.sampled_from([1, 2]))
        top += (draw(st.integers(3, 7)) - 1) * h
        specs.append(fake_sw4.GridSpec(h, top, curvilinear=topography and n == 0))
    return tuple(specs), topography


@st.composite
def cases(draw: st.DrawFn, *, split_blocks: bool = True) -> Case:
    """A fake case with preset, slab, decimation, mode and time blocks drawn.

    In-process: the codes do not depend on the workers (the metamorphic
    property), and a process pool costs a second per example.
    """
    stack, topography = draw(stacks())
    h0 = stack[0].h_m
    options = dataclasses.replace(
        QUICK,
        preset=draw(st.sampled_from(["default", "small"])),
        slab_depth_m=draw(st.sampled_from([0.0, h0, 1e9])),
        finest_spacing_m=draw(st.sampled_from([0.0, h0, 2 * h0])),
        pyramid_max_values=draw(st.sampled_from([200, 2000])),
        frames_per_block=draw(st.integers(1, 7)) if split_blocks else None,
    )
    return Case(
        stack=stack,
        topography=topography,
        mode=draw(st.sampled_from(["vel", "mag"])),
        nt=draw(st.integers(4, 12)),
        options=options,
    )


def write(case: Case, directory: Path) -> fake_sw4.FakeAllGridsCase:
    """Write the fake SW4 run of `case`."""
    return fake_sw4.write_fake_allgrids_case(
        directory,
        stack=case.stack,
        topography=case.topography,
        mode=case.mode,
        nt=case.nt,
    )


def prepare(
    fake: fake_sw4.FakeAllGridsCase, out: Path, options: pp.PrepareOptions
) -> pp.PrepareReport:
    """Prepare a written fake run."""
    return pp.prepare(fake.input_path, fake.ssi_path, out, options=options)


def source_magnitude(
    fake: fake_sw4.FakeAllGridsCase, grid: fake_sw4.WrittenGrid
) -> npt.NDArray[np.float64]:
    """``(nt, ni, nj, nk)`` analytic |v| on a grid's written nodes."""
    x = grid.x_m[:, None, None]
    y = grid.y_m[None, :, None]
    t = fake.times_s[:, None, None, None] + fake_sw4.ALLGRIDS_TIME_SHIFT_S
    v = analytic.velocity(t, x, y, grid.z_m)
    return np.sqrt(np.sum(v**2, axis=-1))


def neighbourhood(
    a: npt.NDArray[np.float64], radius: int, axes: tuple[int, ...]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Min and max of `a` over ``±radius`` nodes along `axes`, clamped at the ends."""
    lo, hi = a, a
    for axis in axes:
        width = [(0, 0)] * a.ndim
        width[axis] = (radius, radius)
        n = a.shape[axis]
        shifted_lo = np.pad(lo, width, mode="edge")
        shifted_hi = np.pad(hi, width, mode="edge")
        windows = [
            (
                np.take(shifted_lo, range(s, s + n), axis=axis),
                np.take(shifted_hi, range(s, s + n), axis=axis),
            )
            for s in range(2 * radius + 1)
        ]
        lo = np.min([w[0] for w in windows], axis=0)
        hi = np.max([w[1] for w in windows], axis=0)
    return lo, hi


def blocks(
    a: npt.NDArray[np.float64],
    factors: tuple[int, ...],
    reduce: Callable[..., npt.NDArray[np.float64]],
) -> npt.NDArray[np.float64]:
    """Reduce blocks of `factors` nodes over the trailing axes, the last repeated."""
    for offset, g in enumerate(factors):
        if g == 1:
            continue
        axis = a.ndim - len(factors) + offset
        m = -(-a.shape[axis] // g)
        width = [(0, 0)] * a.ndim
        width[axis] = (0, m * g - a.shape[axis])
        a = np.pad(a, width, mode="edge")
        a = reduce(
            a.reshape(*a.shape[:axis], m, g, *a.shape[axis + 1 :]), axis=axis + 1
        )
    return a


def window_max(a: npt.NDArray[np.float64], stride: int) -> npt.NDArray[np.float64]:
    """Max over consecutive `stride` frames, the last window possibly partial."""
    return np.stack([a[s : s + stride].max(axis=0) for s in range(0, len(a), stride)])


def assert_within_one_code(
    got: npt.NDArray[np.floating],
    lo: npt.NDArray[np.float64],
    hi: npt.NDArray[np.float64],
    view: ViewStore,
) -> None:
    """Decoded values lie within one code step of ``[lo, hi]``; code 0 is exactly 0.

    `lo` and `hi` bound the value the store should hold (its source node, or the
    nodes a decimation filter averages, which has non-negative weights).
    """
    floor = view.vref * 10.0**-view.decades
    step = 10.0 ** ((view.decades + math.log10(view.vclip / view.vref)) / 254)
    tol = 1 + 1e-5
    got = got.astype(np.float64)
    assert got.shape == lo.shape
    zero = got == 0
    # Code 0 only for values that may be below the floor; never for values above.
    assert np.all(lo[zero] < floor * step * tol)
    assert np.all(got[hi < floor / step] == 0)
    upper = np.minimum(hi, view.vclip) * step * tol
    lower = np.minimum(lo, view.vclip) / step / tol
    coded = ~zero
    assert np.all(got[coded] <= upper[coded])
    assert np.all(got[coded] >= np.maximum(lower[coded], floor / tol))


def check_store(case: Case, fake: fake_sw4.FakeAllGridsCase, out: Path) -> None:
    """Everything the differential property asserts of one prepared store."""
    assert verify_store(out) == []
    stride = 1
    if case.options.preset == "small":
        stride = round(SMALL_WINDOW_S / analytic.FRAME_DT_S)
    ends = np.minimum(np.arange(0, case.nt, stride) + stride - 1, case.nt - 1)
    with ViewStore(out) as view, h5py.File(out, "r") as file:
        # Frame n of the .ssi is at (n + 1) dumpInterval dt; a window at its last.
        np.testing.assert_allclose(
            view.meta.frame_times_s, (ends + 1) * analytic.FRAME_DT_S, rtol=1e-12
        )
        grids = view.grids
        assert len(grids) == len(fake.grids)
        top_finest = grids[0].volume_finest_level
        assert top_finest == min(pp.VOLUME_FINEST_LEVEL, grids[0].layout.levels - 1)
        for meta, written, spec in zip(grids, fake.grids, case.stack, strict=True):
            attrs = file[fmt.GRIDS_GROUP.format(grid=meta.position)].attrs
            # Stored nodes sit on source nodes: spacing f h, origin a source node.
            f = round(meta.h_m / written.h_m)
            assert meta.h_m == f * written.h_m and f & (f - 1) == 0
            assert f == max(1, math.ceil(case.options.finest_spacing_m / spec.h_m))
            assert list(attrs[fmt.ATTR_SOURCE_FACTORS]) == [f, f, f]
            i0, j0, k0 = (
                int(s) - int(w)
                for s, w in zip(
                    attrs[fmt.ATTR_SOURCE_INDEX_START], written.index_start, strict=True
                )
            )
            assert meta.origin_m[:2] == (written.x_m[i0], written.y_m[j0])
            if not meta.curvilinear:
                depths = view.layer_depths(meta.position)
                np.testing.assert_allclose(
                    depths, written.z_m[0, 0, k0::f][: meta.shape[2]], atol=1e-6
                )
            # Each grid's volume starts near the top grid's spacing h 2^N, never finer.
            finest = meta.volume_finest_level
            assert int(attrs[fmt.ATTR_VOLUME_FINEST_LEVEL]) == finest
            assert meta.h_m * 2**finest == max(meta.h_m, grids[0].h_m * 2**top_finest)

            # Every stored level, the peaks and the surface against the analytic
            # field: level 0 averages the source nodes within f - 1 of its own
            # (decimation), level L blocks of level 0 (the pyramid), both with
            # non-negative weights, so each value lies between the bounds.
            source = source_magnitude(fake, written)
            nodes = (slice(None), slice(i0, None, f), slice(j0, None, f))
            lo, hi = neighbourhood(source, f - 1, (1, 2, 3))
            lo, hi = lo[(*nodes, slice(k0, None, f))], hi[(*nodes, slice(k0, None, f))]
            assert lo.shape[1:] == meta.shape
            for level in range(meta.layout.levels):
                if not meta.stores(level):
                    continue
                factors = meta.layout.factors[level]
                blo = window_max(blocks(lo, factors, np.min), stride)
                bhi = window_max(blocks(hi, factors, np.max), stride)
                for frame in {0, len(ends) // 2, len(ends) - 1}:
                    got = view.volume(frame, level, meta.position)
                    nk = got.shape[-1]
                    if level == 0:
                        assert nk == view.level0_layers(meta.position)
                    else:
                        assert nk == bhi.shape[-1]
                    assert_within_one_code(
                        got, blo[frame][..., :nk], bhi[frame][..., :nk], view
                    )
            peaks = [fmt.GRIDS_PEAK.format(grid=meta.position)]
            if meta.level0_nk:
                peaks.append(fmt.GRIDS_PEAK_LEVEL0.format(grid=meta.position))
            for path in peaks:
                factors = tuple(int(g) for g in file[path].attrs[fmt.ATTR_FACTORS])
                got = view.read(path, [slice(None)] * 3)
                nk = got.shape[-1]
                assert_within_one_code(
                    got,
                    blocks(lo, factors, np.min).max(axis=0)[..., :nk],
                    blocks(hi, factors, np.max).max(axis=0)[..., :nk],
                    view,
                )
            if meta.position == 0:
                slo, shi = neighbourhood(source[..., 0], f - 1, (1, 2))
                slo, shi = slo[nodes], shi[nodes]
                for level in range(meta.layout.levels):
                    factors = meta.layout.factors[level][:2]
                    assert_within_one_code(
                        view.surface(slice(None), level),
                        window_max(blocks(slo, factors, np.min), stride),
                        window_max(blocks(shi, factors, np.max), stride),
                        view,
                    )
        # Depth tiles [top, bottom]: intervals touch, every depth has one (grid, k).
        assert grids[0].depth_top_m == 0.0
        for meta, spec in zip(grids, case.stack, strict=True):
            assert meta.depth_bottom_m == spec.z_bottom_m
        for upper, lower in itertools.pairwise(grids):
            assert upper.depth_bottom_m == lower.depth_top_m
        located = [
            view.locate_depth(float(z))
            for z in np.arange(-400.0, case.stack[-1].z_bottom_m + 400.0, 25.0)
        ]
        assert located == sorted(located)
        assert {g for g, _ in located} == set(range(len(grids)))
        for meta in grids:
            for k, z in enumerate(view.layer_depths(meta.position)):
                assert view.locate_depth(float(z)) == (meta.position, k)
        root = dict(file.attrs)
    # `info --json` reports the root attributes.
    result = CliRunner().invoke(app, ["info", str(out), "--json"])
    assert result.exit_code == 0, result.output
    record = json.loads(result.stdout)
    assert record["format_version"] == int(root[fmt.ATTR_FORMAT_VERSION])
    assert record["grid"]["shape"] == [int(n) for n in root[fmt.ATTR_SHAPE]]
    assert record["grid"]["h_m"] == float(root[fmt.ATTR_H_M])
    assert record["grid"]["source_factors"] == list(root[fmt.ATTR_SOURCE_FACTORS])
    assert record["frames"]["count"] == len(ends)
    assert record["frames"]["dt_s"] == float(root[fmt.ATTR_FRAME_DT_S])
    assert record["frames"]["time_stride"] == int(root[fmt.ATTR_TIME_STRIDE])
    assert record["volume_finest_level"] == int(root[fmt.ATTR_VOLUME_FINEST_LEVEL])
    assert len(record["grids"]) == int(root[fmt.ATTR_GRID_COUNT])
    assert record["bytes"] == out.stat().st_size


@STORE_PROPERTY
@given(cases())
def test_store_agrees_with_the_analytic_field(case: Case) -> None:
    """A store of a drawn fake case validates and holds the analytic field."""
    with tempfile.TemporaryDirectory() as directory:
        fake = write(case, Path(directory) / "case")
        out = Path(directory) / "case.svs.h5"
        report = prepare(fake, out, case.options)
        if case.mode == "mag":
            assert any("mode=mag" in w for w in report.warnings)
        decimated = any(s.h_m < case.options.finest_spacing_m for s in case.stack)
        assert decimated == any("decimated by" in w for w in report.warnings)
        check_store(case, fake, out)


def test_decimated_stack_tiles_depth(tmp_path: Path) -> None:
    """100 / 200 / 400 m grids all stored at 400 m tile depth with no gap.

    Regression (c24388e): stacked decimated grids left a 300 m gap. Stored node
    m is source node m f, so each grid's first stored layer is one stored
    spacing below the upper grid's last, which is the interface itself.
    """
    stack = (
        fake_sw4.GridSpec(100.0, 800.0),
        fake_sw4.GridSpec(200.0, 2400.0),
        fake_sw4.GridSpec(400.0, 5600.0),
    )
    case = Case(
        stack=stack,
        topography=False,
        mode="vel",
        nt=8,
        options=dataclasses.replace(
            QUICK, finest_spacing_m=400.0, slab_depth_m=0.0, pyramid_max_values=1000
        ),
    )
    fake = write(case, tmp_path / "case")
    out = tmp_path / "dec.svs.h5"
    prepare(fake, out, case.options)
    check_store(case, fake, out)
    with ViewStore(out) as view:
        assert [g.h_m for g in view.grids] == [400.0] * 3
        assert [g.origin_m[2] for g in view.grids] == [0.0, 1200.0, 2800.0]
        assert [g.depth_bottom_m for g in view.grids] == [800.0, 2400.0, 5600.0]


def coded(path: Path) -> dict[str, npt.NDArray[np.uint8]]:
    """Every coded dataset and Vs code table of a store, decoded to codes."""
    with ViewStore(path) as view, h5py.File(path, "r") as file:
        out = {
            p: view.codes(p, [slice(None)] * file[p].ndim) for p in view.coded_paths()
        }
        for meta in view.grids:
            for level in range(meta.layout.levels):
                name = fmt.GRIDS_MATERIAL_VS_CODE.format(
                    grid=meta.position, level=level
                )
                if name in file:
                    out[name] = file[name][()]
    return out


@settings(STORE_PROPERTY, max_examples=3)  # three prepares and a process pool each
@given(cases(split_blocks=False), st.integers(1, 7))
def test_codes_do_not_depend_on_workers_or_the_slab(
    case: Case, frames_per_block: int
) -> None:
    """Two workers and any frames per block write the same codes; a slab only
    adds level 0, leaving every other dataset unchanged."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        fake = write(case, root / "case")
        options = dataclasses.replace(case.options, slab_depth_m=1e9)
        prepare(fake, root / "a.svs.h5", options)
        pooled = dataclasses.replace(
            options, workers=2, frames_per_block=frames_per_block
        )
        prepare(fake, root / "b.svs.h5", pooled)
        prepare(fake, root / "c.svs.h5", dataclasses.replace(options, slab_depth_m=0))
        a, b, c = (coded(root / f"{n}.svs.h5") for n in "abc")
    assert a.keys() == b.keys()
    for path, codes in a.items():
        np.testing.assert_array_equal(codes, b[path], err_msg=path)
    assert c.keys() <= a.keys()
    for path, codes in c.items():
        np.testing.assert_array_equal(codes, a[path], err_msg=path)
