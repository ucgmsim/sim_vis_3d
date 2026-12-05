#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "h5py", "hdf5plugin"]
# ///
"""Looser ZFP settings for a display-only (8-bit) downstream store.

Same streaming scheme as zfp_study.py (10-frame slabs, SW4's chunk shape
(10, 80, 52, 71)), but only ratio and max error, for: accuracy 3e-2, 1e-1 of peak
|u|, and fixed precision 8, 10, 12 bit planes. For reference, an 8-bit linear
quantisation of [-peak, peak] has a step of 2*peak/255 = 7.8e-3 peak (max
rounding error 3.9e-3 peak).

Usage (from sw4_case/): scripts/zfp_loose.py output results/zfp_loose.json
"""

import json
import os
import sys
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sw4io import SSIVolume  # noqa: E402


def main(outdir: Path, out: Path) -> None:
    study = json.loads((out.parent / "zfp_study.json").read_text())
    peak = study["peak_abs_m_s"]
    ref = SSIVolume(outdir / "vol_ref.ssi")
    nt, ni, nj, nk = ref.shape
    chunks = tuple(study["sw4_chunks"])
    settings = {
        "acc_3e-2_peak": hdf5plugin.Zfp(accuracy=3e-2 * peak),
        "acc_1e-1_peak": hdf5plugin.Zfp(accuracy=1e-1 * peak),
        "precision_8": hdf5plugin.Zfp(precision=8),
        "precision_10": hdf5plugin.Zfp(precision=10),
        "precision_12": hdf5plugin.Zfp(precision=12),
    }
    stored = {k: 0 for k in settings}
    maxerr = {k: 0.0 for k in settings}
    raw = 0
    for s in range(0, nt, chunks[0]):
        for c in range(3):
            u = ref.component(c, slice(s, s + chunks[0]))
            raw += u.nbytes
            for k, filt in settings.items():
                with h5py.File("mem.h5", "w", driver="core", backing_store=False) as f:
                    d = f.create_dataset("a", data=u, chunks=tuple(min(a, b) for a, b in zip(chunks, u.shape)), **dict(**filt))
                    f.flush()
                    stored[k] += d.id.get_storage_size()
                    maxerr[k] = max(maxerr[k], float(np.abs(d[()] - u).max()))
        fd = os.open(outdir / "vol_ref.ssi", os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    res = {k: {"ratio_3comp": raw / stored[k], "max_err_over_peak": maxerr[k] / peak,
               "abs_accuracy_m_s": (float(k.split("_")[1]) * peak if k.startswith("acc") else None)}
           for k in settings}
    out.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(f"{k:14s}: ratio {v['ratio_3comp']:6.1f}  max err/peak {v['max_err_over_peak']:.2e}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
