#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "h5py>=3.12", "hdf5plugin>=5", "zfpy"]
# ///
"""Chunk-index cost at production chunk counts (factor 8).

Creates one component dataset of shape (nt, ni, nj, nk) f32 with the ZFP filter and the
given chunk shape, and fills EVERY chunk with the same tiny pre-compressed ZFP chunk via
write_direct_chunk (so the index is fully populated but the payload is small). Then, with
the file's pages dropped from the page cache, measures:
  open_s           h5py.File open + dataset open
  first_frame_s    ds[t] for one frame through libhdf5 (index lookups + tiny decodes)
  lookup_us        H5Dget_chunk_info_by_coord, mean over 200 random chunks (cold)
  frame_lookup_s   get_chunk_info_by_coord for every chunk of one frame (cold; first 500
                   chunks timed, scaled to the frame)
  iter_s           H5Dchunk_iter over the whole dataset (what a reader does to build a table)
  table_frame_s    reading one frame's (offset,size) rows from a stored offset-table dataset
  file_MB, bytes_per_chunk (file size minus payload, per chunk)

  bench_index.py --shape 1500,2000,2000,100 --chunks 1,32,32,32 [--libver latest|earliest]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5py
import hdf5plugin
import numpy as np
import svb_common as sc

BYCOORD_MAX = 2_000_000


def main() -> None:
    """Build the fully indexed test file, then time index access cold."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="1500,2000,2000,100")
    ap.add_argument("--chunks", default="1,32,32,32")
    ap.add_argument("--libver", default="latest", choices=["latest", "earliest"])
    ap.add_argument("--out", type=Path, default=sc.RESULTS / "index.csv")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    shape = tuple(int(x) for x in a.shape.split(","))
    ch = tuple(int(x) for x in a.chunks.split(","))
    grid = tuple(-(-s // c) for s, c in zip(shape, ch))
    nchunks = int(np.prod(grid))
    path = (
        sc.SCRATCH
        / f"index_{a.libver}_{'x'.join(map(str, ch))}_{'x'.join(map(str, shape))}.h5"
    )
    filt = hdf5plugin.Zfp(accuracy=2e-4)
    libver = ("v110", "latest") if a.libver == "latest" else ("earliest", "v110")
    # one real compressed chunk of small smooth data
    rng = np.random.default_rng(0)
    blk = np.zeros(ch, np.float32)  # tiny payload: index costs only
    t0 = time.perf_counter()
    with h5py.File(path, "w", libver=libver) as f:
        ds = f.create_dataset("v", shape=shape, chunks=ch, dtype="<f4", **filt)
        tmp = f.create_dataset("tmp", shape=ch, chunks=ch, dtype="<f4", **filt)
        tmp[...] = blk
        f.flush()
        _, payload = tmp.id.read_direct_chunk((0,) * len(ch))
        payload = bytes(payload)
        create_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        wdc = ds.id.write_direct_chunk
        for it in range(grid[0]):
            for ii in range(grid[1]):
                for jj in range(grid[2]):
                    for kk in range(grid[3]):
                        wdc((it * ch[0], ii * ch[1], jj * ch[2], kk * ch[3]), payload)
        fill_s = time.perf_counter() - t0
        # our own chunk-offset table: (nt, nci, ncj, nck, 2) u64 (offset, size), built from chunk_iter
        t0 = time.perf_counter()
        per_frame = grid[1:]
        offs = np.zeros(grid + (2,), np.uint64)

        def tcb(info: h5py.h5d.StoreInfo, offs: np.ndarray = offs) -> None:
            idx = tuple(o // c for o, c in zip(info.chunk_offset, ch))
            offs[idx] = (info.byte_offset, info.size)

        ds.id.chunk_iter(tcb)
        f.create_dataset(
            "chunk_table",
            data=offs,
            chunks=(1,) + per_frame + (2,),
            compression="gzip",
            compression_opts=1,
        )
        del offs, tcb  # tcb holds a reference to the table too
        table_build_s = time.perf_counter() - t0
    file_b = path.stat().st_size
    rows = []
    for rep in range(3):
        sc.drop_file_cache(path)
        t0 = time.perf_counter()
        f = h5py.File(path, "r")
        ds = f["v"]
        open_s = time.perf_counter() - t0
        t = int(rng.integers(0, shape[0]))
        t0 = time.perf_counter()
        ds[t]
        first_frame_s = time.perf_counter() - t0
        sc.drop_file_cache(path)
        coords = [
            tuple(int(rng.integers(0, g)) * c for g, c in zip(grid, ch))
            for _ in range(200)
        ]
        lookup_us = frame_lookup_s = float("nan")
        if (
            nchunks <= BYCOORD_MAX
        ):  # by_coord is O(n_chunks) per call: skipped at production scale
            t0 = time.perf_counter()
            for c in coords:
                ds.id.get_chunk_info_by_coord(c)
            lookup_us = (time.perf_counter() - t0) / len(coords) * 1e6
        t = int(rng.integers(0, shape[0]))
        sc.drop_file_cache(path)
        t0 = time.perf_counter()
        frame_coords = [
            (t * ch[0], ii * ch[1], jj * ch[2], kk * ch[3])
            for ii in range(grid[1])
            for jj in range(grid[2])
            for kk in range(grid[3])
        ]
        nsample = min(len(frame_coords), 500)  # extrapolated to the whole frame
        if nchunks <= BYCOORD_MAX:
            for c in frame_coords[:nsample]:
                ds.id.get_chunk_info_by_coord(c)
            frame_lookup_s = (time.perf_counter() - t0) * len(frame_coords) / nsample
        sc.drop_file_cache(path)
        t0 = time.perf_counter()
        n = [0]

        def cb(info: h5py.h5d.StoreInfo, n: list[int] = n) -> None:
            n[0] += 1

        ds.id.chunk_iter(cb)
        iter_s = time.perf_counter() - t0
        sc.drop_file_cache(path)
        t0 = time.perf_counter()
        f["chunk_table"][int(rng.integers(0, grid[0]))]
        table_frame_s = time.perf_counter() - t0
        f.close()
        rows.append(
            {
                "libver": a.libver,
                "shape": "x".join(map(str, shape)),
                "chunks": "x".join(map(str, ch)),
                "n_chunks": nchunks,
                "chunks_per_frame": int(np.prod(grid[1:])),
                "rep": rep,
                "create_s": create_s,
                "fill_s": fill_s,
                "table_build_s": table_build_s,
                "file_MB": file_b / 1e6,
                "payload_B": len(payload),
                "bytes_per_chunk_overhead": (file_b - nchunks * len(payload)) / nchunks,
                "open_s": open_s,
                "first_frame_s": first_frame_s,
                "lookup_us": lookup_us,
                "frame_lookup_s": frame_lookup_s,
                "iter_s": iter_s,
                "iter_n": n[0],
                "table_frame_s": table_frame_s,
                "load": sc.load_avg(),
            }
        )
        print(rows[-1], flush=True)
    new = not a.out.exists()
    with open(a.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    if not a.keep:
        os.unlink(path)


if __name__ == "__main__":
    main()
