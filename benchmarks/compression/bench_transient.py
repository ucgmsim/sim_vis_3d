#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "h5py>=3.12", "hdf5plugin>=5"]
# ///
"""SW4-side transient file: how small can the .ssi be when the store is 8-bit anyway?

  bench_transient.py make 3e-5            recompress vol_ref.ssi with ZFP accuracy 3e-5 m/s
                                          using SW4's own chunking (10, 80, 52, 71) -> scratch
  bench_transient.py read FILE.ssi        decode throughput of an .ssi (MB of f32 per CPU-second)

Rows are appended to results/transient.csv. Feed the files to bench_display.py with
--ref vol_ref.ssi to score the final display store built from the lossy transient.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5py
import hdf5plugin
import numpy as np
import svb_common as sc

SW4_CHUNKS = (10, 80, 52, 71)
FIELDS = (
    "op",
    "file",
    "tol_ms",
    "tol_rel_vref",
    "size_MB",
    "ratio",
    "cpu_s",
    "wall_s",
    "MBps_per_core",
    "load",
)


def append(row: dict) -> None:
    """Append one row to results/transient.csv with a fixed header (missing fields empty)."""
    out = sc.RESULTS / "transient.csv"
    new = not out.exists()
    clean = {k: (float(v) if isinstance(v, np.generic) else v) for k, v in row.items()}
    with out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, restval="")
        if new:
            w.writeheader()
        w.writerow(clean)
    print(clean, flush=True)


def make(tol: float) -> None:
    """Recompress the reference with ZFP accuracy `tol` (m/s) in SW4's chunk layout."""
    inp = sc.Input(sc.REF_SSI)
    nt = inp.nt
    out = sc.SCRATCH / f"sw4like_tol{tol:g}.ssi"
    c0 = time.process_time()
    with h5py.File(out, "w", libver=("v110", "latest")) as f:
        dss = [
            f.create_dataset(
                n,
                shape=inp.shape,
                dtype="<f4",
                chunks=SW4_CHUNKS,
                **hdf5plugin.Zfp(accuracy=tol),
            )
            for n in sc.COMP_DS
        ]
        with h5py.File(sc.REF_SSI, "r") as src:
            for k in src:
                if k not in sc.COMP_DS:
                    f.create_dataset(k, data=src[k][()])
        for t0 in range(0, nt, SW4_CHUNKS[0]):
            blk = np.stack(
                [inp.frame(t) for t in range(t0, min(nt, t0 + SW4_CHUNKS[0]))]
            )
            for c in range(3):
                dss[c][t0 : t0 + len(blk)] = blk[:, c]
    cpu = time.process_time() - c0
    raw = np.prod(inp.shape) * 3 * 4
    append(
        {
            "op": "make",
            "file": out.name,
            "tol_ms": tol,
            "tol_rel_vref": tol / sc.load_stats(sc.REF_SSI)["hmag_p999"],
            "size_MB": out.stat().st_size / 1e6,
            "ratio": raw / out.stat().st_size,
            "cpu_s": cpu,
            "MBps_per_core": raw / 1e6 / cpu,
            "load": sc.load_avg(),
        }
    )


def read(path: str) -> None:
    """Time decoding every frame of an .ssi file (single thread, libhdf5 pipeline)."""
    inp = sc.Input(path)
    c0 = time.process_time()
    w0 = time.perf_counter()
    for t in range(inp.nt):
        inp.frame(t)
    cpu = time.process_time() - c0
    wall = time.perf_counter() - w0
    raw = np.prod(inp.shape) * 3 * 4
    append(
        {
            "op": "read",
            "file": Path(path).name,
            "size_MB": Path(path).stat().st_size / 1e6,
            "ratio": raw / Path(path).stat().st_size,
            "cpu_s": cpu,
            "wall_s": wall,
            "MBps_per_core": raw / 1e6 / cpu,
            "load": sc.load_avg(),
        }
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "read"])
    ap.add_argument("arg", help="tolerance in m/s for make; file path for read")
    a = ap.parse_args()
    if a.cmd == "make":
        make(float(a.arg))
    else:
        read(a.arg)
