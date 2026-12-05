"""SW4 volume images (``*.3Dimg``), used here for the material model.

Layout (``Image3D::write_image``, ``sw4_case/README.md`` A.2), in the writer's
byte order: a 61-byte header (``int`` precision 4 or 8, ``int`` patches,
``double`` time, ``int`` plane, ``double`` coordinate, ``int`` mode, ``int``
gridinfo, 25 chars of creation time); one 40-byte record per patch
(``double`` h, ``double`` zmin, ``int`` 1, ni, 1, nj, 1, nk); each patch's
values, i fastest; then, with gridinfo 1, the node z of every curvilinear
patch in the same layout.

Patches run from the coarsest, deepest grid to the top grid. A Cartesian
patch's node (i, j, k) is at SW4 (i h, j h, zmin + k h), sponge included.
"""

import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

HEADER_BYTES = 61
"""Size of the file header (bytes)."""

PATCH_BYTES = 40
"""Size of each patch record (bytes)."""

MODE_NAMES = {
    1: "ux",
    2: "uy",
    3: "uz",
    4: "rho",
    5: "lambda",
    6: "mu",
    7: "p",
    8: "s",
    9: "gradrho",
    10: "gradmu",
    11: "gradlambda",
    12: "gradp",
    13: "grads",
    14: "qp",
    15: "qs",
}
"""SW4's volimage mode names by header code (``Image3DMode``)."""


@dataclass(frozen=True)
class VolimagePatch:
    """One grid of a volume image."""

    h_m: float
    zmin_m: float
    """z of the grid's first layer, SW4's ``m_zmin``; Cartesian grids only."""
    data: NDArray
    """Values ``[i, j, k]`` in the file's precision; a read-only view of the file."""
    z_m: NDArray | None = None
    """z of every node ``[i, j, k]`` (m, down) for a curvilinear grid, else None."""


def read_volimage(
    path: Path,
) -> tuple[Mapping[str, object], list[VolimagePatch], NDArray | None]:
    """Read an SW4 volume image, memory-mapped.

    Returns
    -------
    header : Mapping[str, object]
        ``precision``, ``time_s``, ``mode``, ``mode_name``, ``gridinfo``,
        ``created``, ``plane`` and ``coordinate``.
    patches : list[VolimagePatch]
        The grids, coarsest first and the top grid last.
    z : NDArray or None
        The top patch's curvilinear z ``[i, j, k]`` (m), or None if Cartesian.

    Raises
    ------
    ValueError
        If the file's size does not match its header.
    """
    path = Path(path)
    if path.stat().st_size < HEADER_BYTES:
        raise ValueError(f"{path} is too short to be an SW4 volimage.")
    raw = np.memmap(path, mode="r", dtype=np.uint8)
    order = next(
        (o for o in "<>" if struct.unpack(f"{o}i", raw[:4])[0] in (4, 8)), None
    )
    if order is None:
        raise ValueError(
            f"{path} is not an SW4 volimage: its precision is neither 4 nor 8."
        )
    precision, npatch, time, plane, coordinate, mode, gridinfo, created = struct.unpack(
        f"{order}iidid ii25s", raw[:HEADER_BYTES]
    )
    value = np.dtype(f"{order}f{precision}")
    offset = HEADER_BYTES
    shapes = []
    records = []
    for _ in range(npatch):
        h, zmin, _, ni, _, nj, _, nk = struct.unpack(
            f"{order}dd6i", raw[offset : offset + PATCH_BYTES]
        )
        records.append((h, zmin))
        shapes.append((ni, nj, nk))
        offset += PATCH_BYTES
    sizes = [ni * nj * nk for ni, nj, nk in shapes]
    remaining = (len(raw) - offset) // precision - sum(sizes)
    # SW4 appends the z of every curvilinear grid; they are the top grids.
    curvilinear = 0
    if gridinfo == 1:
        while remaining > 0 and curvilinear < npatch:
            curvilinear += 1
            remaining -= sizes[npatch - curvilinear]
    if remaining != 0 or (len(raw) - offset) % precision:
        raise ValueError(
            f"{path}'s size, {len(raw)} bytes, does not match its header's"
            f" {npatch} patches {shapes} of {precision}-byte values"
            f" (gridinfo {gridinfo})."
        )

    def block(start: int, shape: tuple[int, int, int]) -> NDArray:
        ni, nj, nk = shape
        flat = np.frombuffer(raw, dtype=value, count=ni * nj * nk, offset=start)
        return flat.reshape(nk, nj, ni).transpose(2, 1, 0)

    starts = offset + precision * np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    z_start = int(starts[-1])
    z_by_patch: dict[int, NDArray] = {}
    for patch in range(npatch - curvilinear, npatch):
        z_by_patch[patch] = block(z_start, shapes[patch])
        z_start += precision * sizes[patch]
    patches = [
        VolimagePatch(
            h_m=float(h),
            zmin_m=float(zmin),
            data=block(int(start), shape),
            z_m=z_by_patch.get(n),
        )
        for n, ((h, zmin), shape, start) in enumerate(
            zip(records, shapes, starts[:-1], strict=True)
        )
    ]
    header = {
        "precision": precision,
        "time_s": time,
        "mode": mode,
        "mode_name": MODE_NAMES.get(mode, f"mode {mode}"),
        "gridinfo": gridinfo,
        "created": created.split(b"\0", 1)[0].decode("ascii", "replace").strip(),
        "plane": plane,
        "coordinate": coordinate,
    }
    top_z = patches[-1].z_m if patches else None
    return header, patches, top_z
