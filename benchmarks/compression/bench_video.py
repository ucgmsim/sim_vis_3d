#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "scipy", "h5py>=3.12", "hdf5plugin>=5", "zstandard", "zfpy", "lz4", "blosc", "blosc2"]
# ///
"""Is a video codec worth it? Encode 8-bit companded slices as video and score them.

  bench_video.py

Two image stacks of u8 codes (same companding as bench_display, D = 4), from vol_ref.ssi:
  surface_hmag   the free-surface hmag (log), 161x161 -> padded to even size, one frame per output frame
  volume_up      the whole volume's vz (asinh), all k-slices tiled into one mosaic per frame
Each is encoded with x265, SVT-AV1, VP9 (8-bit) and FFV1 (lossless reference) through ffmpeg from
nixpkgs (`nix build nixpkgs#ffmpeg`), decoded back, and compared with the f32 reference through
the §7 display at range factors 1 and 100. Baseline: the same codes with the 3D predictor + zstd-3,
one chunk per frame. Writes results/video.csv.
"""

from __future__ import annotations

import csv
import resource
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import svb_common as sc
import zstandard
from bench_display import Compander, pred_fwd

ENCODERS = [
    ("ffv1", ["-c:v", "ffv1", "-level", "3"], "gray", "mkv"),
    (
        "x265_crf12",
        ["-c:v", "libx265", "-crf", "12", "-preset", "medium"],
        "gray",
        "mkv",
    ),
    (
        "x265_crf20",
        ["-c:v", "libx265", "-crf", "20", "-preset", "medium"],
        "gray",
        "mkv",
    ),
    (
        "x265_crf28",
        ["-c:v", "libx265", "-crf", "28", "-preset", "medium"],
        "gray",
        "mkv",
    ),
    (
        "svtav1_crf20",
        ["-c:v", "libsvtav1", "-crf", "20", "-preset", "8"],
        "yuv420p",
        "mkv",
    ),
    (
        "svtav1_crf35",
        ["-c:v", "libsvtav1", "-crf", "35", "-preset", "8"],
        "yuv420p",
        "mkv",
    ),
    (
        "svtav1_crf50",
        ["-c:v", "libsvtav1", "-crf", "50", "-preset", "8"],
        "yuv420p",
        "mkv",
    ),
    (
        "vp9_crf20",
        ["-c:v", "libvpx-vp9", "-crf", "20", "-b:v", "0", "-row-mt", "1"],
        "gray",
        "webm",
    ),
]
COLS = 8  # k-slices per mosaic row


def ffmpeg_bin() -> str:
    """Path of the ffmpeg binary from nixpkgs (built or fetched on first use)."""
    out = subprocess.run(
        ["nix", "build", "nixpkgs#ffmpeg", "--print-out-paths", "--no-link"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    return next(
        str(Path(p) / "bin" / "ffmpeg")
        for p in out
        if (Path(p) / "bin" / "ffmpeg").exists()
    )


def mosaic(vol: np.ndarray, cols: int) -> np.ndarray:
    """Tile the k-slices of an (ni, nj, nk) volume into one 2D image, `cols` slices per row."""
    ni, nj, nk = vol.shape
    rows = -(-nk // cols)
    m = np.zeros((rows * nj, cols * ni), vol.dtype)
    for k in range(nk):
        r, c = divmod(k, cols)
        m[r * nj : (r + 1) * nj, c * ni : (c + 1) * ni] = vol[:, :, k].T
    return m


def unmosaic(m: np.ndarray, shape3: tuple[int, int, int], cols: int) -> np.ndarray:
    """Inverse of `mosaic`."""
    ni, nj, nk = shape3
    vol = np.zeros(shape3, m.dtype)
    for k in range(nk):
        r, c = divmod(k, cols)
        vol[:, :, k] = m[r * nj : (r + 1) * nj, c * ni : (c + 1) * ni].T
    return vol


def even(a: np.ndarray) -> np.ndarray:
    """Edge-pad a 2D image to even height and width (needed by 4:2:0 encoders)."""
    h, w = a.shape
    return np.pad(a, ((0, h % 2), (0, w % 2)), mode="edge")


def children_cpu() -> float:
    """CPU seconds used so far by finished child processes."""
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ru.ru_utime + ru.ru_stime


def run_timed(cmd: list[str]) -> tuple[float, float]:
    """Run a command; return (wall seconds, child CPU seconds)."""
    c0, r0 = time.perf_counter(), children_cpu()
    subprocess.run(cmd, check=True)
    return time.perf_counter() - c0, children_cpu() - r0


def code_errors(dec: np.ndarray, arr: np.ndarray) -> tuple[int, int]:
    """p99 and max of |decoded - original| code differences, streamed per frame."""
    hist = np.zeros(256, np.int64)
    for t in range(arr.shape[0]):
        d = np.abs(dec[t].astype(np.int16) - arr[t].astype(np.int16))
        hist += np.bincount(d.ravel(), minlength=256)
    cum = np.cumsum(hist)
    return int(np.searchsorted(cum, 0.99 * cum[-1])), int(np.nonzero(hist)[0].max())


def level_errors(
    name: str,
    dec: np.ndarray,
    inp: sc.Input,
    surf_ref: list[np.ndarray],
    comp: Compander,
    st: dict,
    r: int,
) -> np.ndarray:
    """Display-level errors (every 5th frame) against the f32 reference at range factor r."""
    _, ni, nj, nk = inp.shape
    errs = []
    for t in range(0, inp.nt, 5):
        if name == "surface_hmag":
            ld = sc.hmag_level(
                comp.inv("hmag", dec[t][:nj, :ni].T), st["hmag_p999"] / r
            )
            lr = sc.hmag_level(surf_ref[t], st["hmag_p999"] / r)
            vis = surf_ref[t] >= st["hmag_p999"] / r / 100
        else:
            zd = comp.inv(
                "z",
                unmosaic(
                    dec[t][: nj * -(-nk // COLS), : ni * COLS], (ni, nj, nk), COLS
                ),
            )
            zr = inp.frame(t)[2]
            lr = sc.asinh_level(zr, st["absz_p999"] / r)
            ld = sc.asinh_level(zd, st["absz_p999"] / r)
            vis = np.abs(zr) >= st["absz_p999"] / r / 100
        errs.append(np.abs(ld - lr)[vis])
    return np.concatenate(errs)


def main() -> None:
    """Encode both stacks with every encoder and write results/video.csv."""
    ff = ffmpeg_bin()
    inp = sc.Input(sc.REF_SSI)
    st = sc.load_stats(sc.REF_SSI)
    comp = Compander(st, 4.0, 8)
    nt, ni, nj, nk = inp.shape
    stacks: dict[str, list | None] = {"surface_hmag": [], "volume_up": []}
    surf_ref = []
    for t in range(nt):
        v = inp.frame(t)
        h0 = np.hypot(v[0, :, :, 0], v[1, :, :, 0])
        stacks["surface_hmag"].append(even(comp.q("hmag", h0).T))
        stacks["volume_up"].append(even(mosaic(comp.q("z", v[2]), COLS)))
        surf_ref.append(h0)
    rows = []
    for name in list(stacks):
        arr = np.stack(stacks[name])
        stacks[name] = None  # free the per-frame list
        height, width = arr.shape[1:]
        raw_path = sc.SCRATCH / f"video_{name}.gray"
        arr.tofile(raw_path)
        raw_f32 = nt * (ni * nj if name.startswith("surface") else ni * nj * nk) * 4
        zc = zstandard.ZstdCompressor(level=3)
        base = sum(
            len(zc.compress(pred_fwd(a[..., None], (*a.shape, 1), "d3").tobytes()))
            for a in arr
        )
        rows.append(
            {
                "stack": name,
                "encoder": "u8_d3_zstd3 (baseline)",
                "bytes": base,
                "ratio_vs_f32": raw_f32 / base,
            }
        )
        for enc, args, pix, ext in ENCODERS:
            out = sc.SCRATCH / f"video_{name}_{enc}.{ext}"
            enc_wall, enc_cpu = run_timed(
                [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}",
                 "-r", "10", "-i", str(raw_path), *args, "-pix_fmt", pix, "-threads", "4", str(out)]
            )  # fmt: skip
            dec_path = sc.SCRATCH / f"video_{name}_{enc}.dec"
            dec_wall, dec_cpu = run_timed(
                [ff, "-y", "-loglevel", "error", "-threads", "1", "-i", str(out), "-f", "rawvideo",
                 "-pix_fmt", "gray", str(dec_path)]
            )  # fmt: skip
            dec = np.fromfile(dec_path, np.uint8).reshape(arr.shape)
            dec_path.unlink()
            row = {
                "stack": name,
                "encoder": enc,
                "bytes": out.stat().st_size,
                "ratio_vs_f32": raw_f32 / out.stat().st_size,
                "enc_cpu_s": enc_cpu,
                "enc_wall_s": enc_wall,
                "dec_cpu_ms_per_frame_1t": dec_cpu / nt * 1e3,
                "dec_wall_ms_per_frame_1t": dec_wall / nt * 1e3,
                "load": sc.load_avg(),
            }
            row["code_err_p99"], row["code_err_max"] = code_errors(dec, arr)
            for r in (1, 100):
                e = level_errors(name, dec, inp, surf_ref, comp, st, r)
                row[f"lv_r{r}_p99"] = float(np.percentile(e, 99))
                row[f"lv_r{r}_p999"] = float(np.percentile(e, 99.9))
            rows.append(row)
            print(row, flush=True)
        raw_path.unlink()
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with (sc.RESULTS / "video.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
