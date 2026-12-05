#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "h5py>=3.12", "hdf5plugin>=5", "scipy", "zfpy", "zstandard", "lz4", "blosc", "blosc2"]
# ///
"""Statistics pass over an input, and construction of the derived stress inputs.

prep_inputs.py stats  INPUT.ssi            -> results/stats_<stem>.json (+ _peaks.npz)
prep_inputs.py derive-hf INPUT.ssi OUT.h5 [--noise 0.1]
      time stride 3, space stride 2, mirror-tiled back to the input grid: 3x the
      temporal and 2x the spatial frequency per sample of the real field.
      --noise adds AR(1)-in-time, Gaussian(sigma=1 node)-in-space noise with
      rms = noise * per-node peak hmag, switched on after first arrival.
prep_inputs.py derive-big INPUT.ssi OUT.h5 --shape 500,500,100 --frames 50,51,...
      native-resolution mirror tiling of real frames onto a larger grid (same
      points per wavelength as the real data, bigger domain).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5py
import numpy as np
from svb_common import COMP_DS, RESULTS, Input, scalar_from_xyz, stats_path


def cmd_stats(inp_path: Path, nseries: int = 64, seed: int = 1) -> None:
    """Per-node peaks, percentiles and sampled series nodes of an input."""
    inp = Input(inp_path)
    nt, ni, nj, nk = inp.shape
    pk = {
        k: np.zeros((ni, nj, nk), np.float32)
        for k in ("absx", "absy", "absz", "hmag", "mag")
    }
    frame_max = np.zeros((nt, 5), np.float32)
    for t in range(nt):
        v = inp.frame(t)
        vals = [
            np.abs(v[0]),
            np.abs(v[1]),
            np.abs(v[2]),
            scalar_from_xyz(v, "hmag"),
            scalar_from_xyz(v, "mag"),
        ]
        for (k, a), j in zip(zip(pk, vals), range(5)):
            np.maximum(pk[k], a, out=pk[k])
            frame_max[t, j] = a.max()
    st = {"input": str(inp_path), "shape": [nt, ni, nj, nk]}
    for k, a in pk.items():
        st[f"{k}_p999"] = float(np.percentile(a, 99.9))
        st[f"{k}_p99"] = float(np.percentile(a, 99))
        st[f"{k}_p50"] = float(np.percentile(a, 50))
        st[f"{k}_max"] = float(a.max())
    st["frame_max"] = frame_max.tolist()
    floor = st["hmag_p999"] / 100
    rng = np.random.default_rng(seed)
    vis = np.argwhere(pk["hmag"] >= floor)
    surf = vis[vis[:, 2] == 0]
    vol = vis[vis[:, 2] > 0]
    pick = [
        surf[i]
        for i in rng.choice(len(surf), min(nseries // 2, len(surf)), replace=False)
    ]
    pick += [
        vol[i] for i in rng.choice(len(vol), min(nseries // 2, len(vol)), replace=False)
    ]
    fixed = [
        (ni // 2, nj // 2, 0),
        (ni // 2, nj // 2, min(20, nk - 1)),
    ]  # GRIDC_disp / GRIDC4km_disp style
    st["series_nodes"] = [list(map(int, p)) for p in fixed] + [
        list(map(int, p)) for p in pick
    ]
    st["visible_fraction_hmag"] = float((pk["hmag"] >= floor).mean())
    RESULTS.mkdir(parents=True, exist_ok=True)
    stats_path(inp_path).write_text(json.dumps(st, indent=1))
    np.savez_compressed(stats_path(inp_path).with_suffix(".peaks.npz"), **pk)
    print(
        json.dumps(
            {k: v for k, v in st.items() if k not in ("frame_max", "series_nodes")},
            indent=1,
        )
    )


def mirror_to(a: np.ndarray, n: int, axis: int) -> np.ndarray:
    """Mirror-tile a along axis (a, flip(a[1:-1]), a, ...) to length n."""
    m = a.shape[axis]
    period = 2 * m - 2
    idx = np.arange(n) % period
    idx = np.where(idx < m, idx, period - idx)
    return np.take(a, idx, axis=axis)


def write_input(
    out: Path,
    nt: int,
    shape3: tuple[int, int, int],
    gen: Callable[[int], np.ndarray],
) -> None:
    """Write an x,y,z input file of nt frames, frame t given by gen(t)."""
    with h5py.File(out, "w", libver=("v110", "latest")) as f:
        ds = [f.create_dataset(n, shape=(nt,) + shape3, dtype="<f4") for n in COMP_DS]
        for t in range(nt):
            v = gen(t)
            for c in range(3):
                ds[c][t] = v[c]
            print(f"\r{out.name}: frame {t + 1}/{nt}", end="", file=sys.stderr)
    print(file=sys.stderr)


def cmd_derive_hf(inp_path: Path, out: Path, noise: float, seed: int = 2) -> None:
    """Derive the strided, mirror-tiled high-frequency stress input (optionally noisy)."""
    from scipy.ndimage import gaussian_filter

    inp = Input(inp_path)
    nt, ni, nj, nk = inp.shape
    tsel = list(range(0, nt, 3))

    def base(t: int) -> np.ndarray:
        v = inp.frame(tsel[t])[:, ::2, ::2, ::2]
        for ax, n in ((1, ni), (2, nj), (3, nk)):
            v = mirror_to(v, n, ax)
        return np.ascontiguousarray(v, np.float32)

    if noise > 0:
        # per-node peak hmag and first-arrival frame of the derived field
        pk = np.zeros((ni, nj, nk), np.float32)
        for t in range(len(tsel)):
            np.maximum(pk, scalar_from_xyz(base(t), "hmag"), out=pk)
        arrival = np.full((ni, nj, nk), len(tsel), np.int32)
        run = np.zeros_like(pk)
        for t in range(len(tsel)):
            np.maximum(run, scalar_from_xyz(base(t), "hmag"), out=run)
            arrival[(arrival == len(tsel)) & (run >= 0.05 * pk)] = t
        rng = np.random.default_rng(seed)
        a = 0.7
        state = None

        def gen(t: int) -> np.ndarray:
            nonlocal state
            w = np.stack(
                [
                    gaussian_filter(
                        rng.standard_normal((ni, nj, nk)).astype(np.float32), 1.0
                    )
                    for _ in range(3)
                ]
            )
            w /= w.std()
            state = w if state is None else a * state + np.sqrt(1 - a * a) * w
            v = base(t)
            on = (t >= arrival).astype(np.float32)
            return v + noise * pk * on * state
    else:
        gen = base
    write_input(out, len(tsel), (ni, nj, nk), gen)
    with h5py.File(inp_path, "r") as src, h5py.File(out, "a") as f:
        for k in src:
            if k not in COMP_DS:
                f.create_dataset(k, data=src[k][()])
        f.attrs["derived_from"] = str(inp_path)
        f.attrs["derivation"] = (
            f"time stride 3, space stride 2, mirror tiled; noise={noise}"
        )


def cmd_derive_big(
    inp_path: Path, out: Path, shape3: tuple[int, int, int], frames: list[int]
) -> None:
    """Mirror-tile chosen real frames onto a larger grid."""
    inp = Input(inp_path)

    def gen(t: int) -> np.ndarray:
        v = inp.frame(frames[t])
        for ax, n in zip((1, 2, 3), shape3):
            v = mirror_to(v, n, ax)
        return np.ascontiguousarray(v, np.float32)

    write_input(out, len(frames), tuple(shape3), gen)
    with h5py.File(out, "a") as f:
        f.attrs["derived_from"] = str(inp_path)
        f.attrs["derivation"] = f"mirror tiled to {shape3}, frames {frames}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stats", "derive-hf", "derive-big"])
    ap.add_argument("input", type=Path)
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--shape", default="500,500,100")
    ap.add_argument("--frames", default="50,52,54,56,58,60")
    a = ap.parse_args()
    if a.cmd == "stats":
        cmd_stats(a.input)
    elif a.cmd == "derive-hf":
        cmd_derive_hf(a.input, a.out, a.noise)
    else:
        cmd_derive_big(
            a.input,
            a.out,
            tuple(int(x) for x in a.shape.split(",")),
            [int(x) for x in a.frames.split(",")],
        )
