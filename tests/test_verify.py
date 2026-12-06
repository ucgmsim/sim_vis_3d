"""`verify_store` passes `prepare`'s stores and names what is wrong with damaged ones."""

from collections.abc import Callable
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import pytest

from sim_vis_3d.store import format as fmt
from sim_vis_3d.store import prepare as pp
from sim_vis_3d.store.verify import verify_store

V0 = "/grids/0/vol0/mag"
V1 = "/grids/0/vol1/mag"
PEAK = "/grids/0/peak/mag"
S0 = "/surface0/mag"
SEG = "/rupture/segments/alpha"


@pytest.fixture(scope="module")
def prepared(make_store: Callable[..., pp.PrepareReport]) -> dict[str, Path]:
    """Valid stores: flat with rupture, curvilinear, and small with a slab at step 3."""
    stores = {
        "flat": make_store(rupture=True),
        "topo": make_store({"topography": True}),
        "coded_small": make_store(preset="small", slab_depth_m=3000.0, code_step=3),
    }
    return {name: report.output for name, report in stores.items()}


@pytest.fixture
def store(prepared: dict[str, Path], copy_store: Callable[[Path], Path]) -> Path:
    """A writable copy of the flat store with its rupture."""
    return copy_store(prepared["flat"])


@pytest.mark.parametrize("name", ["flat", "topo", "coded_small"])
def test_valid_store(prepared: dict[str, Path], name: str) -> None:
    """``prepare``'s stores verify clean."""
    assert verify_store(prepared[name]) == []


def _replace(
    path: str, data: np.ndarray, **kwargs: object
) -> Callable[[h5py.File], None]:
    """A corruption replacing a dataset, keeping its attributes."""

    def corrupt(file: h5py.File) -> None:
        attrs = dict(file[path].attrs)
        del file[path]
        file.create_dataset(path, data=data, **kwargs).attrs.update(attrs)

    return corrupt


def _set_attr(path: str, name: str, value: object) -> Callable[[h5py.File], None]:
    """A corruption setting an attribute."""

    def corrupt(file: h5py.File) -> None:
        file[path].attrs[name] = value

    return corrupt


def _bump_row(path: str, column: int, by: int) -> Callable[[h5py.File], None]:
    """A corruption adding `by` to one column of a chunk table's row (3, 0)."""

    def corrupt(file: h5py.File) -> None:
        table = file[fmt.CHUNK_TABLE_PREFIX + path]
        rows = table[()]
        rows[3, 0, column] += by
        table[...] = rows

    return corrupt


ZSTD = hdf5plugin.Zstd(clevel=3)
CORRUPTIONS = {
    "missing root attribute": (
        lambda f: f.attrs.__delitem__("h_m"),
        "/ attribute h_m is missing",
    ),
    "version": (_set_attr("/", "format_version", 1), "format version is 1"),
    "missing level": (lambda f: f.__delitem__(V1), f"Dataset {V1} is missing"),
    "missing peak": (lambda f: f.__delitem__(PEAK), f"Dataset {PEAK} is missing"),
    "missing grid group": (
        lambda f: f.__delitem__("/grids/0"),
        "Group /grids/0 is missing",
    ),
    "dtype": (
        _replace("/time/frame_s", (np.arange(60) + 1) * 0.1, dtype="<f4"),
        "/time/frame_s has dtype <f4, not <f8",
    ),
    "units": (_set_attr(V0, "units", "m"), "units is 'm', not 'm/s'"),
    "wrong shape": (
        _replace(f"{SEG}/final_slip_m", np.ones(24, "<f4")),
        f"{SEG}/final_slip_m has shape (24,), not (23,)",
    ),
    "level extent": (
        _replace(
            "/grids/0/material/vol1/vs_code",
            np.ones((20, 18, 11), "u1"),
            chunks=(20, 18, 11),
            **ZSTD,
        ),
        "/grids/0/material/vol1/vs_code has shape (20, 18, 11), not (20, 18, 20)",
    ),
    "bad codec": (_set_attr(V0, "codec", "idiff+lz4"), "does not end in 'zstd'"),
    "kdiff on a surface": (
        _set_attr(S0, "codec", "kdiff+zstd"),
        "kdiff on a dataset without a k axis",
    ),
    "code step": (_set_attr(PEAK, "code_step", 3), f"{PEAK} has code_step 3"),
    "unequal vclip": (_set_attr(V1, "vclip", 9.0), "companding"),
    "wrong factors": (_set_attr(V1, "factors", np.array([2, 2, 2])), "factors"),
    "gzip for zstd": (
        _replace(
            V0,
            np.zeros((60, 40, 36, 20), "u1"),
            chunks=(1, 40, 36, 20),
            compression="gzip",
        ),
        f"{V0} has filters [1], not exactly zstd",
    ),
    "chunks": (
        _replace(V0, np.zeros((60, 40, 36, 20), "u1"), chunks=(1, 20, 36, 20), **ZSTD),
        f"{V0} is chunked (1, 20, 36, 20), not (1, 40, 36, 20)",
    ),
    "chunk row offset": (
        _bump_row(V1, 0, 8),
        f"/index{V1}: chunk 0 of frame 3 differs",
    ),
    "chunk row past the end": (
        _bump_row(V1, 1, 1 << 40),
        "points past the end of the file",
    ),
    "chunk table shape": (
        _replace(f"/index{S0}", np.zeros((60, 2, 2), "<u8")),
        f"Chunk table /index{S0} is <u8 (60, 2, 2), not <u8 (60, 1, 2)",
    ),
    "frame times": (_replace("/time/frame_s", np.arange(60) * 0.1), "frame_s is not"),
    "triangles": (
        _replace(f"{SEG}/triangles", np.full((46, 3), 999, "<u4")),
        "indexes vertex 999 of 92",
    ),
    "isochrone offsets": (
        _replace(
            "/rupture/isochrones/alpha/offsets", np.array([0, 3, 2, 9, 12, 15], "<u4")
        ),
        "isochrone offsets",
    ),
    "hypocentre segment": (
        _set_attr("/rupture", "hypocentre_segment", "s9"),
        "hypocentre_segment",
    ),
    "unexpected dataset": (
        lambda f: f.create_dataset("/grids/0/extra", data=[1]),
        "Unexpected dataset /grids/0/extra",
    ),
}


@pytest.mark.parametrize("name", sorted(CORRUPTIONS))
def test_corrupted_store(store: Path, name: str) -> None:
    """Each corruption is reported with a message naming the object."""
    corrupt, expected = CORRUPTIONS[name]
    with h5py.File(store, "r+") as file:
        corrupt(file)
    problems = verify_store(store)
    assert any(expected in p for p in problems), problems


def test_damaged_chunk_does_not_decode(store: Path) -> None:
    """Flipped bytes inside a stored chunk fail the sampled decode."""
    with h5py.File(store, "r") as file:
        offset, size = file[fmt.CHUNK_TABLE_PREFIX + S0][0, 0]
    with store.open("r+b") as handle:
        handle.seek(int(offset) + 4)
        handle.write(bytes(int(size) - 8))
    problems = verify_store(store)
    assert any(S0 in p and "does not decode" in p for p in problems), problems


def test_truncated_store(store: Path) -> None:
    """A truncated file is refused."""
    with store.open("r+b") as handle:
        handle.truncate(store.stat().st_size * 2 // 3)
    problems = verify_store(store)
    assert problems and (
        "Cannot open" in problems[0] or "past the end" in "".join(problems)
    )


def test_not_hdf5(tmp_path: Path) -> None:
    """A file that is not HDF5 gives one message."""
    path = tmp_path / "x.svs.h5"
    path.write_text("not hdf5")
    assert verify_store(path)[0].startswith(f"Cannot open {path} as HDF5")


def test_missing_curvilinear_dataset(
    prepared: dict[str, Path], copy_store: Callable[[Path], Path]
) -> None:
    """A curvilinear store needs its /grid datasets."""
    path = copy_store(prepared["topo"])
    with h5py.File(path, "r+") as file:
        del file[fmt.GRID_SURFACE_ELEVATION_M]
    assert f"Dataset {fmt.GRID_SURFACE_ELEVATION_M} is missing." in verify_store(path)
