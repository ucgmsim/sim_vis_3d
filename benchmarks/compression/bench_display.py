#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "scipy", "h5py>=3.12", "hdf5plugin>=5", "zfpy", "zstandard", "lz4", "blosc", "blosc2"]
# ///
"""Display-oriented store pipelines: cost frontier against perceptual quality proxies.

  bench_display.py --input vol_ref.ssi --set frontier [--names a,b] [--tag real] [--workers 3] [--keep]
  bench_display.py --input vol_zfp_acc1e-3.ssi --ref vol_ref.ssi --names default --tag sw4tol1e-3

Each pipeline (see PIPELINES) converts the input in one streaming pass into a store of
quantised, companded, optionally decimated fields, then is scored against the f32 reference
(``--ref``, default the input itself). Raw results: results/display_<tag>_<set>.csv.

Representation (all parameters are stored as dataset attributes in the store):
  signed component c:  s = asinh(v / v0_c) / asinh(vc_c / v0_c),  v0_c = vref_c * 10**-D,
                       q = round(s * Q) + 2**(b-1),  Q = 2**(b-1) - 1         (u8, or u16 if b > 8)
  magnitude h (hmag):  x = (log10 h - (log10 vref_h - D)) / (D + log10(vc_h / vref_h)),
                       q = 0 if x <= 0 else 1 + round(x * (2**b - 2))
  vref = p99.9 over nodes of the per-node peak (x,y share one; z its own; hmag its own),
  vc = 1.05 * run maximum: no saturation at the top. D = decades kept below vref.
  Decimation: block mean of the physical field over (fi, fj, fk) blocks (hmag: mean of hmag);
  the viewer reconstructs with trilinear interpolation of q (cell-centred), as a GPU would.
  Temporal stride s: frames 0, s, 2s, ... stored; the viewer lerps q between stored frames.
  The free surface (k = 0) is stored separately at full resolution.

Quality proxies (evaluated at full resolution on frames 5,6,15,16,...; colour levels 0..255):
  for display d in {hmag log 2 decades, up/east asinh} and range factor r in {1, 30, 100}
  (vmax lowered by r, i.e. the user rescales the colour bar), over nodes visible at that range:
  lv_p50/p99/p999/max of |level_dec - level_ref|; spur = fraction of nodes below the floor in the
  reference but >= 3 levels in the candidate; flick_p999 = p99.9 of
  max(0, |dL_dec| - |dL_ref|) between consecutive frames. Separately for the volume and surface.
  Series (all frames, sampled nodes): max |dec - ref| / local peak.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import sys
import time
import traceback
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5py
import numpy as np
import svb_common as sc

PROD = {"ni": 2000, "nj": 2000, "nk": 100, "nt": 1500}  # production reference grid
RANGES = (1, 30, 100)


# =========================================================================== pipelines
def P(name: str, **kw: object) -> dict:  # noqa: N802 - short constructor used in a long table
    """One display pipeline: defaults overridden by keyword arguments."""
    d = {
        "name": name,
        "fields": "xyz",
        "bits": 8,
        "bits_surf": None,
        "D": 4.0,
        "dec": (1, 1, 1),
        "slab": None,
        "tstride": 1,
        "codec": ("zstd", 3),
        "temporal": "none",
        "chunks": "split:2,2,1",
        "surface": True,
        "pred": "none",
    }
    d.update(kw)
    if d["bits_surf"] is None:
        d["bits_surf"] = d["bits"]
    return d


PIPELINES = {
    p["name"]: p
    for p in [
        # companding depth and bits, full resolution
        P("u8_D2", D=2.0),
        P("u8_D3", D=3.0),
        P("u8_D4"),
        P("u8_D5", D=5.0),
        P("u10_D4", bits=10),
        P("u12_D4", bits=12),
        P("u6_D4", bits=6),
        P("u6_D3", bits=6, D=3.0),
        P("u5_D3", bits=5, D=3.0),
        # entropy coders on u8 D4
        P("u8_D4_zstd1", codec=("zstd", 1)),
        P("u8_D4_zstd9", codec=("zstd", 9)),
        P("u8_D4_zstd19", codec=("zstd", 19)),
        P("u8_D4_lz4", codec=("lz4",)),
        P("u8_D4_blosc_zstd3_bsh", codec=("blosc", "zstd", 3, 2)),
        P("u8_D4_blosc_lz4_bsh", codec=("blosc", "lz4", 5, 2)),
        P("u8_D4_key10", temporal="key10"),
        P("u8_D4_key10_lz4", temporal="key10", codec=("lz4",)),
        # derived scalars instead of three components
        P("hu8_D4", fields="hu"),
        # spatial decimation of the volume (surface full-res)
        P("u8_D4_d2", dec=(2, 2, 2), chunks="frame"),
        P("u8_D4_d221", dec=(2, 2, 1), chunks="frame"),
        P("u8_D4_d4", dec=(4, 4, 4), chunks="frame"),
        P("u8_D4_d442", dec=(4, 4, 2), chunks="frame"),
        P("u8_D4_d441", dec=(4, 4, 1), chunks="frame"),
        P("u8_D4_slab", dec=(2, 2, 1), slab=(15, (4, 4, 2)), chunks="frame"),
        # temporal stride with viewer interpolation
        P("u8_D4_t2", tstride=2),
        P("u8_D4_d221_t2", dec=(2, 2, 1), tstride=2, chunks="frame"),
        P("u8_D4_d442_t2", dec=(4, 4, 2), tstride=2, chunks="frame"),
        # combinations
        P("hu8_D4_d221", fields="hu", dec=(2, 2, 1), chunks="frame"),
        P("hu8_D4_d442_t2", fields="hu", dec=(4, 4, 2), tstride=2, chunks="frame"),
        P("u8_D4_d221_key10", dec=(2, 2, 1), temporal="key10", chunks="frame"),
        P("u6_D4_d221", bits=6, bits_surf=8, dec=(2, 2, 1), chunks="frame"),
        P("u10_D4_d221", bits=10, dec=(2, 2, 1), chunks="frame"),
        P(
            "u8_D4_slab_t2",
            dec=(2, 2, 1),
            slab=(15, (4, 4, 2)),
            tstride=2,
            chunks="frame",
        ),
        # exact spatial predictors before zstd/lz4
        P("u8_D4_dk", pred="dk"),
        P("u8_D4_d3", pred="d3"),
        P("u8_D4_d3_lz4", pred="d3", codec=("lz4",)),
        P("u8_D4_d3_zstd1", pred="d3", codec=("zstd", 1)),
        P("u8_D4_d3_zstd9", pred="d3", codec=("zstd", 9)),
        P("u8_D4_d3_frame", pred="d3", chunks="frame"),
        P("u10_D4_d3", bits=10, pred="d3"),
        P("u8_D3_d3", D=3.0, pred="d3"),
        P("u6_D4_d3", bits=6, pred="d3"),
        P("u6_D3_d3", bits=6, D=3.0, pred="d3"),
        P("hu8_D4_d3", fields="hu", pred="d3"),
        P("u8_D4_d3_t2", pred="d3", tstride=2),
        P("hu8_D4_d3_t2", fields="hu", pred="d3", tstride=2),
        # shallow slab full resolution (basin), deep decimated
        P("u8_D4_d3_sl12_222", pred="d3", slab=(12, (2, 2, 2)), chunks="frame"),
        P("u8_D4_d3_sl12_442", pred="d3", slab=(12, (4, 4, 2)), chunks="frame"),
        P(
            "hu8_D4_d3_sl12_222",
            fields="hu",
            pred="d3",
            slab=(12, (2, 2, 2)),
            chunks="frame",
        ),
        P(
            "hu8_D4_d3_sl12_222_t2",
            fields="hu",
            pred="d3",
            slab=(12, (2, 2, 2)),
            tstride=2,
            chunks="frame",
        ),
        P(
            "u8_D4_d3_sl12_222_t2",
            pred="d3",
            slab=(12, (2, 2, 2)),
            tstride=2,
            chunks="frame",
        ),
        P("u8_D4_d3_d222", pred="d3", dec=(2, 2, 2), chunks="frame"),
        P("u8_D4_d3_d221", pred="d3", dec=(2, 2, 1), chunks="frame"),
        # SZ3 on the companded codes (error bound in levels); reader rounds to the code grid
        P("sz3s_0.5", codec=("sz3_s", 0.5), chunks="frame"),
        P("sz3s_1", codec=("sz3_s", 1.0), chunks="frame"),
        P("sz3s_2", codec=("sz3_s", 2.0), chunks="frame"),
        P(
            "sz3s_1_sl12_222_t2",
            codec=("sz3_s", 1.0),
            slab=(12, (2, 2, 2)),
            tstride=2,
            chunks="frame",
        ),
        P("zs_acc2lv", codec=("zfp_acc_s", 2.0)),
        P(
            "sz3s_1_sl12_222",
            codec=("sz3_s", 1.0),
            slab=(12, (2, 2, 2)),
            chunks="frame",
        ),
        P(
            "hsz3s_1_sl12_222",
            fields="hu",
            codec=("sz3_s", 1.0),
            slab=(12, (2, 2, 2)),
            chunks="frame",
        ),
        # ZFP on the companded float field (reader converts to u8/f16 after decode)
        P("zs_rate2", codec=("zfp_rate_s", 2)),
        P("zs_rate4", codec=("zfp_rate_s", 4)),
        P("zs_acc1lv", codec=("zfp_acc_s", 1.0)),
        # second round: derived scalars with the cheaper predictor / SZ3 at full resolution
        P("hu8_D4_dk", fields="hu", pred="dk"),
        P("hsz3s_1", fields="hu", codec=("sz3_s", 1.0), chunks="frame"),
        P("hsz3s_2", fields="hu", codec=("sz3_s", 2.0), chunks="frame"),
        P(
            "hsz3s_1_t2",
            fields="hu",
            codec=("sz3_s", 1.0),
            tstride=2,
            chunks="frame",
        ),
        P(
            "hsz3s_1_sl12_222_t2",
            fields="hu",
            codec=("sz3_s", 1.0),
            slab=(12, (2, 2, 2)),
            tstride=2,
            chunks="frame",
        ),
        P(
            "hu8_D4_dk_sl12_222",
            fields="hu",
            pred="dk",
            slab=(12, (2, 2, 2)),
            chunks="frame",
        ),
    ]
}

FRONTIER = [
    "u8_D2",
    "u8_D4",
    "u8_D5",
    "u8_D4_d3",
    "u8_D3_d3",
    "u10_D4_d3",
    "u6_D4_d3",
    "u6_D3_d3",
    "u5_D3",
    "u8_D4_dk",
    "u8_D4_d3_zstd1",
    "u8_D4_d3_zstd9",
    "u8_D4_d3_lz4",
    "u8_D4_blosc_zstd3_bsh",
    "u8_D4_key10",
    "hu8_D4_d3",
    "u8_D4_d3_d222",
    "u8_D4_d3_d221",
    "u8_D4_d442",
    "u8_D4_d3_sl12_222",
    "u8_D4_d3_sl12_442",
    "hu8_D4_d3_sl12_222",
    "u8_D4_d3_t2",
    "hu8_D4_d3_t2",
    "u8_D4_d3_sl12_222_t2",
    "hu8_D4_d3_sl12_222_t2",
    "sz3s_0.5",
    "sz3s_1",
    "sz3s_2",
    "sz3s_1_sl12_222",
    "hsz3s_1_sl12_222",
    "sz3s_1_sl12_222_t2",
    "zs_acc1lv",
    "zs_acc2lv",
    "zs_rate4",
]
SETS = {
    "frontier": FRONTIER,
    "all": list(PIPELINES),
    "lead": [
        "u8_D4",
        "u10_D4",
        "u8_D4_d221",
        "u8_D4_slab",
        "u8_D4_d442_t2",
        "hu8_D4_d221",
        "u8_D4_d221_t2",
        "u8_D3",
        "u6_D4_d221",
        "u8_D4_key10",
    ],
    "stress": [
        "u8_D4_d3",
        "u10_D4_d3",
        "sz3s_1",
        "sz3s_2",
        "u8_D4_d3_d222",
        "u8_D4_d3_d221",
        "u8_D4_d3_sl12_222",
        "hu8_D4_d3_sl12_222",
        "u8_D4_d3_t2",
        "u8_D4_d3_sl12_222_t2",
        "sz3s_1_sl12_222",
        "hsz3s_1_sl12_222",
        "sz3s_1_sl12_222_t2",
    ],
}


# =========================================================================== companding
class Compander:
    """Per-field companding; parameters come from the stats pre-pass and are stored as attributes."""

    def __init__(self, st: dict, D: float, bits: int) -> None:  # noqa: N803 - D as in the docs
        """Companding constants from the stats pre-pass."""
        self.D, self.bits = D, bits
        vxy = max(st["absx_p999"], st["absy_p999"])
        self.vref = {"x": vxy, "y": vxy, "z": st["absz_p999"], "hmag": st["hmag_p999"]}
        self.vc = {
            "x": 1.05 * st["absx_max"],
            "y": 1.05 * st["absy_max"],
            "z": 1.05 * st["absz_max"],
            "hmag": 1.05 * st["hmag_max"],
        }
        self.dtype = np.uint8 if bits <= 8 else np.uint16

    def attrs(self, f: str) -> dict:
        """Attributes stored on the dataset of field f (enough to invert the companding)."""
        if f == "hmag":
            return {
                "companding": "log",
                "vref": self.vref[f],
                "vclip": self.vc[f],
                "decades": self.D,
                "bits": self.bits,
                "formula": "q=0 if x<=0 else 1+round(x*(2^bits-2)); x=(log10 h-(log10 vref-decades))"
                "/(decades+log10(vclip/vref))",
            }
        return {
            "companding": "asinh",
            "vref": self.vref[f],
            "vclip": self.vc[f],
            "decades": self.D,
            "bits": self.bits,
            "v0": self.vref[f] * 10**-self.D,
            "formula": "q=round(Q*asinh(v/v0)/asinh(vclip/v0))+2^(bits-1); Q=2^(bits-1)-1; v0=vref*10^-decades",
        }

    def s(self, f: str, v: np.ndarray) -> np.ndarray:
        """Physical -> continuous code in q units (float)."""
        if f == "hmag":
            lo = math.log10(self.vref[f]) - self.D
            span = self.D + math.log10(self.vc[f] / self.vref[f])
            x = (np.log10(np.maximum(v, 1e-30)) - lo) / span
            return np.where(x <= 0, 0.0, 1.0 + np.clip(x, 0, 1) * (2**self.bits - 2))
        v0 = self.vref[f] * 10**-self.D
        qmax = 2 ** (self.bits - 1) - 1
        return np.arcsinh(v / v0) / np.arcsinh(self.vc[f] / v0) * qmax + 2 ** (
            self.bits - 1
        )

    def q(self, f: str, v: np.ndarray) -> np.ndarray:
        """Physical -> integer code."""
        return np.rint(self.s(f, v)).astype(self.dtype)

    def inv(self, f: str, q: np.ndarray) -> np.ndarray:
        """Code (possibly interpolated, float) -> physical."""
        q = q.astype(np.float64)
        if f == "hmag":
            lo = math.log10(self.vref[f]) - self.D
            span = self.D + math.log10(self.vc[f] / self.vref[f])
            x = (q - 1.0) / (2**self.bits - 2)
            # interpolation between 0 (below floor) and level 1 fades linearly to zero
            h = 10.0 ** (lo + np.maximum(x, 0) * span)
            return np.where(q >= 1, h, h * np.clip(q, 0, 1)).astype(np.float32)
        v0 = self.vref[f] * 10**-self.D
        qmax = 2 ** (self.bits - 1) - 1
        return (
            np.sinh((q - 2 ** (self.bits - 1)) / qmax * np.arcsinh(self.vc[f] / v0))
            * v0
        ).astype(np.float32)


def field_names(p: dict) -> list[str]:
    """Stored fields of a pipeline."""
    return ["x", "y", "z"] if p["fields"] == "xyz" else ["hmag", "z"]


def phys_field(f: str, v3: np.ndarray) -> np.ndarray:
    """Physical field f of a (3, ni, nj, nk) frame."""
    return sc.scalar_from_xyz(v3, "hmag") if f == "hmag" else v3["xyz".index(f)]


# =========================================================================== decimation
def block_mean(a: np.ndarray, fac: tuple[int, int, int]) -> np.ndarray:
    """Block mean over the last three axes with per-axis factors, edge-replicated."""
    if fac == (1, 1, 1):
        return a
    pad = [(0, 0)] * (a.ndim - 3) + [(0, (-n) % f) for n, f in zip(a.shape[-3:], fac)]
    if any(p[1] for p in pad):
        a = np.pad(a, pad, mode="edge")
    s = a.shape
    r = a.reshape(
        s[:-3]
        + (s[-3] // fac[0], fac[0], s[-2] // fac[1], fac[1], s[-1] // fac[2], fac[2])
    )
    return r.mean(axis=(-5, -3, -1), dtype=np.float64).astype(np.float32)


def _axis_weights(
    n_fine: int, fac: int, n_coarse: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = (np.arange(n_fine) - (fac - 1) / 2) / fac
    c = np.clip(c, 0, n_coarse - 1)
    i0 = np.floor(c).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_coarse - 1)
    return i0, i1, (c - i0).astype(np.float32)


def upsample(
    a: np.ndarray, fac: tuple[int, int, int], shape: tuple[int, int, int]
) -> np.ndarray:
    """Trilinear, cell-centred reconstruction of a block-mean field onto the fine grid."""
    out = a.astype(np.float32)
    for ax in range(3):
        if fac[ax] == 1:
            continue
        i0, i1, w = _axis_weights(shape[ax], fac[ax], a.shape[ax])
        sh = [1, 1, 1]
        sh[ax] = -1
        w = w.reshape(sh)
        out = np.take(out, i0, axis=ax) * (1 - w) + np.take(out, i1, axis=ax) * w
    return out


def regions(p: dict, nk: int) -> list[tuple[int, int, tuple[int, int, int]]]:
    """[(k0, k1, factors)] for the volume datasets."""
    if p["slab"] is None:
        return [(0, nk, tuple(p["dec"]))]
    ks, deep = p["slab"]
    return [(0, ks, tuple(p["dec"])), (ks, nk, tuple(deep))]


# =========================================================================== store writing
def codec_kwargs(p: dict, comp: Compander, f: str) -> dict:
    """create_dataset keyword arguments for the pipeline's codec."""
    c = p["codec"]
    if c[0] == "zfp_rate_s":
        return dict(sc.hdf5plugin.Zfp(rate=float(c[1])))
    if c[0] == "sz3_s":
        return dict(
            sc.hdf5plugin.SZ3(absolute=float(c[1]))
        )  # bound in code (level) units
    if c[0] == "zfp_acc_s":
        return dict(
            sc.hdf5plugin.Zfp(accuracy=float(c[1]))
        )  # codes are stored in level units
    return sc.filter_kwargs(c, {"hmag_p999": 1.0})


def is_zfp_s(p: dict) -> bool:
    """True when the codes are stored as float32 for a lossy float codec (ZFP or SZ3 on codes)."""
    return p["codec"][0].endswith("_s")


def _tiles(
    shape3: tuple[int, ...], ch3: tuple[int, ...]
) -> Iterator[tuple[slice, slice, slice]]:
    for a in range(0, shape3[0], ch3[0]):
        for b in range(0, shape3[1], ch3[1]):
            for c in range(0, shape3[2], ch3[2]):
                yield (slice(a, a + ch3[0]), slice(b, b + ch3[1]), slice(c, c + ch3[2]))


def pred_fwd(a: np.ndarray, ch3: tuple[int, ...], mode: str) -> np.ndarray:
    """Exact integer predictor applied independently inside each chunk tile (wrap-around).
    d3: Lorenzo-style mixed difference along i, j, k; dk: difference along k only."""
    if mode == "none":
        return a
    out = np.empty_like(a)
    axes = (0, 1, 2) if mode == "d3" else (2,)
    for sl in _tiles(a.shape, ch3):
        x = a[sl].copy()
        for ax in axes:
            d = x.copy()
            idx = [slice(None)] * 3
            idx[ax] = slice(1, None)
            prv = [slice(None)] * 3
            prv[ax] = slice(None, -1)
            d[tuple(idx)] = x[tuple(idx)] - x[tuple(prv)]
            x = d
        out[sl] = x
    return out


def pred_inv(d: np.ndarray, ch3: tuple[int, ...], mode: str) -> np.ndarray:
    """Inverse of pred_fwd: cumulative sums (wrap-around) inside each tile."""
    if mode == "none":
        return d
    out = np.empty_like(d)
    axes = (2, 1, 0) if mode == "d3" else (2,)
    for sl in _tiles(d.shape, ch3):
        x = d[sl]
        for ax in axes:
            x = np.cumsum(x, axis=ax, dtype=d.dtype)
        out[sl] = x
    return out


def chunk_for(p: dict, shape3: tuple[int, int, int], nbytes_val: int) -> tuple:
    """Chunk shape of a volume dataset (a few chunks per frame)."""
    spec = p["chunks"]
    if spec == "frame" and int(np.prod(shape3)) * nbytes_val > (1 << 21):
        spec = "split:2,2,1"  # keep a few chunks per frame for parallel decode
    return sc.chunk_shape(spec, shape3, 1, False)


def write_store(p: dict, inp: sc.Input, st: dict, path: Path) -> dict:
    """Single streaming pass. Returns dict of per-stage CPU seconds and peak RSS."""
    nt, ni, nj, nk = inp.shape
    fnames = field_names(p)
    cv = Compander(st, p["D"], p["bits"])
    cs = Compander(st, p["D"], p["bits_surf"])
    frames = list(range(0, nt, p["tstride"]))
    regs = regions(p, nk)
    tm = {"read": 0.0, "transform": 0.0, "encode": 0.0}
    with h5py.File(path, "w", libver=("v110", "latest"), rdcc_nbytes=0) as f:
        f.attrs["pipeline"] = json.dumps(p)
        f.attrs["frame_index"] = np.array(frames)
        dss = {}
        for f_ in fnames:
            for r, (k0, k1, fac) in enumerate(regs):
                shp = (
                    math.ceil(ni / fac[0]),
                    math.ceil(nj / fac[1]),
                    math.ceil((k1 - k0) / fac[2]),
                )
                dt = np.float32 if is_zfp_s(p) else cv.dtype
                ds = f.create_dataset(
                    f"vol{r}/{f_}",
                    shape=(len(frames),) + shp,
                    dtype=dt,
                    chunks=chunk_for(p, shp, np.dtype(dt).itemsize),
                    **codec_kwargs(p, cv, f_),
                )
                ds.attrs.update(cv.attrs(f_))
                ds.attrs.update(
                    k0=k0, k1=k1, factors=fac, decimation="block mean, cell-centred"
                )
                dss[("vol", r, f_)] = ds
            if p["surface"]:
                dt = np.float32 if is_zfp_s(p) else cs.dtype
                ds = f.create_dataset(
                    f"surface/{f_}",
                    shape=(len(frames), ni, nj),
                    dtype=dt,
                    chunks=(1, min(ni, 1024), min(nj, 1024)),
                    **codec_kwargs(p, cs, f_),
                )
                ds.attrs.update(cs.attrs(f_))
                dss[("surf", 0, f_)] = ds
        prev = {}
        key_every = int(p["temporal"][3:]) if p["temporal"].startswith("key") else 0
        for n, t in enumerate(frames):
            c0 = time.process_time()
            v3 = inp.frame(t)
            c1 = time.process_time()
            out = {}
            for f_ in fnames:
                ph = phys_field(f_, v3)
                for r, (k0, k1, fac) in enumerate(regs):
                    a = (
                        block_mean(ph[..., k0:k1], fac)
                        if fac != (1, 1, 1)
                        else ph[..., k0:k1]
                    )
                    out[("vol", r, f_)] = (
                        cv.s(f_, a).astype(np.float32) if is_zfp_s(p) else cv.q(f_, a)
                    )
                if p["surface"]:
                    out[("surf", 0, f_)] = (
                        cs.s(f_, ph[..., 0]).astype(np.float32)
                        if is_zfp_s(p)
                        else cs.q(f_, ph[..., 0])
                    )
            if key_every:
                for key, a in out.items():
                    if n % key_every:
                        d = a - prev[key]  # unsigned wrap-around: exact
                        prev[key] = a
                        out[key] = d
                    else:
                        prev[key] = a
            if p["pred"] != "none":
                for key, a in out.items():
                    out[key] = pred_fwd(
                        a if a.ndim == 3 else a[..., None],
                        dss[key].chunks[1:] + ((1,) if a.ndim == 2 else ()),
                        p["pred"],
                    ).reshape(a.shape)
            c2 = time.process_time()
            for key, a in out.items():
                dss[key][n] = a
            c3 = time.process_time()
            tm["read"] += c1 - c0
            tm["transform"] += c2 - c1
            tm["encode"] += c3 - c2
    tm["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return tm


# =========================================================================== store reading
class Store:
    """Reads a display store back to full-resolution physical fields (as the viewer would show)."""

    def __init__(self, path: Path, st: dict) -> None:
        """Open a store written by write_store."""
        self.f = h5py.File(path, "r", rdcc_nbytes=64 << 20)
        self.p = json.loads(self.f.attrs["pipeline"])
        self.frames = list(self.f.attrs["frame_index"])
        self.cv = Compander(st, self.p["D"], self.p["bits"])
        self.cs = Compander(st, self.p["D"], self.p["bits_surf"])
        self.K = (
            int(self.p["temporal"][3:]) if self.p["temporal"].startswith("key") else 0
        )
        self._cache = {}

    def _stored(self, key: str, n: int) -> np.ndarray:
        """Code array of stored frame n for dataset key (undoing key-frame deltas)."""
        ck = (key, n)
        if ck in self._cache:
            return self._cache[ck]
        ds = self.f[key]
        raw = ds[n]
        if self.p.get("pred", "none") != "none":
            ch = ds.chunks[1:] + ((1,) if raw.ndim == 2 else ())
            raw = pred_inv(
                raw if raw.ndim == 3 else raw[..., None], ch, self.p["pred"]
            ).reshape(raw.shape)
        if self.K and n % self.K:
            a = (self._stored(key, n - 1) + raw).astype(ds.dtype)
        else:
            a = raw
        if len(self._cache) > 8:  # bounded: large grids hold one frame per entry
            self._cache.clear()
        self._cache[ck] = a
        return a

    def _codes_at(self, key: str, t: int) -> np.ndarray:
        """Interpolated codes at original frame t (float32)."""
        s = self.p["tstride"]
        n0 = min(t // s, len(self.frames) - 1)
        t0 = self.frames[n0]
        if t == t0 or n0 + 1 >= len(self.frames):
            return self._stored(key, n0).astype(np.float32)
        w = (t - t0) / s
        return (
            self._stored(key, n0).astype(np.float32) * (1 - w)
            + self._stored(key, n0 + 1).astype(np.float32) * w
        )

    def volume(self, t: int, shape3: tuple[int, int, int]) -> dict[str, np.ndarray]:
        """dict field -> physical full-res (ni,nj,nk) at original frame t."""
        out = {}
        for f_ in field_names(self.p):
            parts = []
            for r, (k0, k1, fac) in enumerate(regions(self.p, shape3[2])):
                q = self._codes_at(f"vol{r}/{f_}", t)
                if fac != (1, 1, 1):
                    q = upsample(q, fac, (shape3[0], shape3[1], k1 - k0))
                parts.append(q)
            q = np.concatenate(parts, axis=2) if len(parts) > 1 else parts[0]
            if is_zfp_s(self.p):
                q = np.rint(
                    q
                )  # reader quantises the decoded companded float to the code grid
            out[f_] = self.cv.inv(f_, q)
        return out

    def points(
        self, t: int, nodes: list[tuple[int, int, int]], shape3: tuple[int, int, int]
    ) -> dict[str, np.ndarray]:
        """Physical values at a list of (i, j, k) nodes (trilinear from the stored grid)."""
        out = {}
        regs = regions(self.p, shape3[2])
        for f_ in field_names(self.p):
            vals = np.zeros(len(nodes), np.float32)
            for r, (k0, k1, fac) in enumerate(regs):
                q = self._codes_at(f"vol{r}/{f_}", t)
                for n, (i, j, k) in enumerate(nodes):
                    if not (k0 <= k < k1):
                        continue
                    w = [
                        _axis_weights(sz, fc, q.shape[ax])
                        for ax, sz, fc in zip(
                            range(3), (shape3[0], shape3[1], k1 - k0), fac
                        )
                    ]
                    pos = (i, j, k - k0)
                    acc = 0.0
                    for ci in (0, 1):
                        for cj in (0, 1):
                            for ck in (0, 1):
                                wt = 1.0
                                idx = []
                                for ax, cc in zip(range(3), (ci, cj, ck)):
                                    i0, i1, ww = w[ax]
                                    idx.append((i0 if cc == 0 else i1)[pos[ax]])
                                    wt *= (1 - ww[pos[ax]]) if cc == 0 else ww[pos[ax]]
                                if wt:
                                    acc += wt * float(q[tuple(idx)])
                    vals[n] = acc
            if is_zfp_s(self.p):
                vals = np.rint(vals)
            out[f_] = self.cv.inv(f_, vals)
        return out

    def surface(self, t: int) -> dict[str, np.ndarray]:
        """dict field -> physical surface (ni, nj) at original frame t."""
        out = {}
        for f_ in field_names(self.p):
            q = self._codes_at(f"surface/{f_}", t)
            if is_zfp_s(self.p):
                q = np.rint(q)
            out[f_] = self.cs.inv(f_, q)
        return out

    def close(self) -> None:
        """Close the file."""
        self.f.close()


# =========================================================================== metrics
class DispAcc:
    """Level-error, spurious-structure and flicker statistics for one display at one range."""

    def __init__(self) -> None:
        """Empty histograms."""
        self.hist = np.zeros(25601, np.int64)
        self.mx = 0.0
        self.spur = 0
        self.nquiet = 0
        self.fhist = np.zeros(25601, np.int64)
        self.fmx = 0.0

    def add(
        self,
        lr: np.ndarray,
        ld: np.ndarray,
        vis: np.ndarray,
        quiet: np.ndarray | None,
        dev: np.ndarray,
        prev: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """Accumulate one frame: reference/decoded levels, visibility, quiet mask, |deviation|."""
        d = np.abs(ld - lr)[vis]
        if d.size:
            self.mx = max(self.mx, float(d.max()))
            self.hist += np.bincount(
                np.minimum((d * 100).astype(np.int64), 25600), minlength=25601
            )
        self.spur += int(((dev >= 3) & quiet).sum()) if quiet is not None else 0
        self.nquiet += int(quiet.sum()) if quiet is not None else 0
        if prev is not None:
            plr, pld = prev
            ex = np.maximum(0, np.abs(ld - pld) - np.abs(lr - plr))
            self.fmx = max(self.fmx, float(ex.max()))
            self.fhist += np.bincount(
                np.minimum((ex.ravel() * 100).astype(np.int64), 25600), minlength=25601
            )

    @staticmethod
    def pct(h: np.ndarray, q: float) -> float:
        """Quantile q of a 0.01-level histogram."""
        c = np.cumsum(h)
        return float(np.searchsorted(c, q * c[-1]) / 100) if c[-1] else 0.0

    def result(self, prefix: str) -> dict[str, float]:
        """Summary metrics with column-name prefix."""
        return {
            f"{prefix}_p50": self.pct(self.hist, 0.5),
            f"{prefix}_p99": self.pct(self.hist, 0.99),
            f"{prefix}_p999": self.pct(self.hist, 0.999),
            f"{prefix}_max": self.mx,
            f"{prefix}_spur": self.spur / max(1, self.nquiet),
            f"{prefix}_flick_p999": self.pct(self.fhist, 0.999),
            f"{prefix}_flick_max": self.fmx,
        }


def displays(fields: dict, st: dict, r: float) -> dict:
    """Display levels for hmag (log) and up (asinh) at range factor r. fields: physical dict."""
    out = {}
    if "hmag" in fields:
        h = fields["hmag"]
    else:
        h = np.sqrt(fields["x"] ** 2 + fields["y"] ** 2)
    vmax = st["hmag_p999"] / r
    lh = sc.hmag_level(h, vmax)
    out["hmag"] = (lh, h >= vmax / 100)
    vz = st["absz_p999"] / r
    lz = sc.asinh_level(fields["z"], vz)
    out["up"] = (lz, np.abs(fields["z"]) >= vz / 100)
    return out


def evaluate(path: Path, ref_inp: sc.Input, st: dict, eval_frames: list[int]) -> dict:
    """Display-level error, flicker, spurious-structure and series metrics of a store."""
    stv = Store(path, st)
    nt, ni, nj, nk = ref_inp.shape
    from scipy.ndimage import maximum_filter

    acc = {
        (reg, d, r, m): DispAcc()
        for reg in ("vol", "surf")
        for d in ("hmag", "up")
        for r in RANGES
        for m in ("all", "env")
    }
    prev = {}
    for t in eval_frames:
        v3 = ref_inp.frame(t)
        ref = {"x": v3[0], "y": v3[1], "z": v3[2]}
        dec_v = stv.volume(t, (ni, nj, nk))
        cand = {"vol": (ref, dec_v)}
        if stv.p["surface"]:
            cand["surf"] = ({k: a[..., 0] for k, a in ref.items()}, stv.surface(t))
        for reg, (rf, df) in cand.items():
            hr = np.sqrt(rf["x"] ** 2 + rf["y"] ** 2)
            env = {
                "hmag": hr >= 0.2 * maximum_filter(hr, size=5),
                "up": np.abs(rf["z"]) >= 0.2 * maximum_filter(np.abs(rf["z"]), size=5),
            }
            for r in RANGES:
                dr = displays(rf, st, r)
                dd = displays(df, st, r)
                for d in ("hmag", "up"):
                    lr, vr = dr[d]
                    ld, vd = dd[d]
                    dev = np.abs(ld - lr)
                    pv = (
                        prev.get((reg, d, r)) if (t - 1) in prev.get("_t", ()) else None
                    )
                    acc[(reg, d, r, "all")].add(lr, ld, vr | vd, ~vr, dev, pv)
                    acc[(reg, d, r, "env")].add(
                        lr, ld, (vr | vd) & env[d], None, dev, None
                    )
                    prev[(reg, d, r)] = (lr, ld)
        prev["_t"] = (t,)
    res = {}
    for (reg, d, r, m), a in acc.items():
        if reg == "surf" and not stv.p["surface"]:
            continue
        out = a.result(f"{reg}_{d}_r{r}" + ("_env" if m == "env" else ""))
        if m == "env":
            out = {k: v for k, v in out.items() if "spur" not in k and "flick" not in k}
        res.update(out)
    # series: every frame, sampled nodes (volume path)
    nodes = [tuple(p) for p in st["series_nodes"]]
    ser_r = np.zeros((len(nodes), 2, nt), np.float32)
    ser_d = np.zeros_like(ser_r)
    for t in range(nt):
        v3 = ref_inp.frame(t)
        dec = stv.points(t, nodes, (ni, nj, nk))
        hd = dec["hmag"] if "hmag" in dec else np.sqrt(dec["x"] ** 2 + dec["y"] ** 2)
        hr = sc.scalar_from_xyz(v3, "hmag")
        for n, p in enumerate(nodes):
            ser_r[n, :, t] = (hr[p], v3[2][p])
            ser_d[n, :, t] = (hd[n], dec["z"][n])
    loc = np.abs(ser_r).max(axis=(1, 2))
    err = np.abs(ser_d - ser_r).max(axis=(1, 2)) / loc
    res["ser_err_rel_max"] = float(err.max())
    res["ser_err_rel_med"] = float(np.median(err))
    np.savez_compressed(
        sc.RESULTS / "series" / f"{Path(path).stem}.npz",
        ref=ser_r,
        dec=ser_d,
        nodes=np.array(nodes),
    )
    stv.close()
    return res


# =========================================================================== replay timing
def replay_timing(path: Path, threads: int = 8, repeats: int = 3) -> dict:
    """Decode one stored frame of every volume + surface dataset (direct chunks), 1 and 8 threads."""
    res = {}
    with h5py.File(path, "r") as f:
        mm = sc.open_mmap(Path(path))
        tabs = []

        pmode = json.loads(f.attrs["pipeline"]).get("pred", "none")
        h5only = []

        def visit(name: str, obj: object) -> None:
            if isinstance(obj, h5py.Dataset):
                try:
                    tabs.append((name, sc.ChunkTable(obj, mm)))
                except ValueError:
                    h5only.append(name)

        f.visititems(visit)
        if (
            h5only
        ):  # e.g. SZ3: no Python decoder outside libhdf5 -> time the libhdf5 read
            nst = f[h5only[0]].shape[0]
            frames = sorted({int(x) for x in np.linspace(nst * 0.2, nst * 0.8, 5)})
            for part in ("vol", "surf"):
                sel = [n for n in h5only if n.startswith("surface") == (part == "surf")]
                if not sel:
                    continue
                tmin, tmed, _ = sc.timeit(
                    lambda sel=sel: [f[n][t] for t in frames for n in sel],
                    repeats=repeats,
                )
                res[f"replay_{part}_1t_ms_min"] = tmin / len(frames) * 1e3
                res[f"replay_{part}_1t_ms_med"] = tmed / len(frames) * 1e3
                res["replay_note"] = (
                    "libhdf5 filter pipeline, 1 thread (no direct decoder)"
                )
            res["frame_decoded_vol_MB"] = (
                sum(
                    int(np.prod(f[n].shape[1:]))
                    for n in h5only
                    if not n.startswith("surface")
                )
                / 1e6
            )
            mm.close()
            res["replay_load"] = sc.load_avg()
            return res
        nst = f[tabs[0][0]].shape[0]
        frames = sorted({int(x) for x in np.linspace(nst * 0.2, nst * 0.8, 5)})
        pool = ThreadPoolExecutor(threads)
        frame_bytes = {"vol": 0, "surf": 0}
        for name, tab in tabs:
            frame_bytes["surf" if name.startswith("surface") else "vol"] += (
                int(np.prod(tab.shape[1:])) * tab.dec.dtype.itemsize
            )

        def job(tab: sc.ChunkTable, idx: tuple) -> None:
            a = tab.dec.decode(tab.raw(idx))
            if pmode != "none":
                pred_inv(
                    a[0] if a.ndim == 4 else a[0][..., None],
                    a.shape[1:4] if a.ndim == 4 else a.shape[1:3] + (1,),
                    pmode,
                )

        for mode, use in (("1t", False), ("8t", True)):
            for part in ("vol", "surf"):
                sel = [
                    (n, t)
                    for n, t in tabs
                    if (n.startswith("surface") == (part == "surf"))
                ]
                if not sel:
                    continue

                def run(sel: list = sel, use: bool = use) -> None:
                    for t in frames:
                        jobs = [
                            (tab, (t,) + tuple(ix))
                            for _, tab in sel
                            for ix in np.ndindex(tab.grid[1:])
                        ]
                        if use:
                            list(pool.map(lambda j: job(*j), jobs))
                        else:
                            for j in jobs:
                                job(*j)

                tmin, tmed, _ = sc.timeit(run, repeats=repeats)
                res[f"replay_{part}_{mode}_ms_min"] = tmin / len(frames) * 1e3
                res[f"replay_{part}_{mode}_ms_med"] = tmed / len(frames) * 1e3
        pool.shutdown()
        res["frame_decoded_vol_MB"] = frame_bytes["vol"] / 1e6
        res["frame_decoded_surf_MB"] = frame_bytes["surf"] / 1e6
        res["chunks_per_frame"] = sum(int(np.prod(t.grid[1:])) for _, t in tabs)
        tabs.clear()
        mm.close()
    res["replay_load"] = sc.load_avg()
    return res


# =========================================================================== driver
def run_one(args: tuple) -> dict:
    """Write, evaluate and time one pipeline (worker process); never raises."""
    p, inp_path, ref_path, tag, keep, eval_step = args
    st = sc.load_stats(ref_path)
    inp = sc.Input(inp_path)
    ref = sc.Input(ref_path) if ref_path != inp_path else inp
    nt, ni, nj, nk = inp.shape
    path = sc.SCRATCH / f"disp_{tag}_{p['name']}.h5"
    row = {
        "tag": tag,
        "pipeline": p["name"],
        "input": Path(inp_path).name,
        **{k: str(v) for k, v in p.items()},
    }
    try:
        w0 = time.perf_counter()
        tm = write_store(p, inp, st, path)
        wall = time.perf_counter() - w0
        raw = nt * ni * nj * nk * 3 * 4
        with h5py.File(path, "r") as f:
            vb = sum(
                f[k][n].id.get_storage_size()
                for k in f
                if k.startswith("vol")
                for n in f[k]
            )
            sb = (
                sum(f["surface"][n].id.get_storage_size() for n in f["surface"])
                if "surface" in f
                else 0
            )
            vvals = sum(
                int(np.prod(f[k][n].shape))
                for k in f
                if k.startswith("vol")
                for n in f[k]
            )
            svals = (
                sum(int(np.prod(f["surface"][n].shape)) for n in f["surface"])
                if "surface" in f
                else 0
            )
        cpu = tm["read"] + tm["transform"] + tm["encode"]
        # production projection: same bits per stored value, production node/frame counts
        pr = PROD
        ts = int(p["tstride"])
        nf = len(field_names(p))
        pv = 0
        for k0, k1, fac in regions(p, nk):
            frac = (k1 - k0) / nk
            pv += (
                nf
                * math.ceil(pr["ni"] / fac[0])
                * math.ceil(pr["nj"] / fac[1])
                * math.ceil(pr["nk"] * frac / fac[2])
                * math.ceil(pr["nt"] / ts)
            )
        ps = nf * pr["ni"] * pr["nj"] * math.ceil(pr["nt"] / ts) if svals else 0
        prod_bytes = vb / vvals * pv + (sb / svals * ps if svals else 0)
        row.update(
            raw_MB=raw / 1e6,
            vol_MB=vb / 1e6,
            surf_MB=sb / 1e6,
            store_MB=(vb + sb) / 1e6,
            ratio=raw / (vb + sb),
            vol_bits_per_stored_value=vb * 8 / vvals,
            surf_bits_per_stored_value=(sb * 8 / svals) if svals else 0,
            cpu_read_s=tm["read"],
            cpu_transform_s=tm["transform"],
            cpu_encode_s=tm["encode"],
            wall_s=wall,
            MBps_per_core_excl_read=raw / 1e6 / max(1e-9, cpu - tm["read"]),
            MBps_per_core_incl_read=raw / 1e6 / max(1e-9, cpu),
            conv_peak_rss_MB=tm["peak_rss_MB"],
            prod_GB=prod_bytes / 1e9,
            prod_ratio=7.2e12 / prod_bytes,
            conv_load=sc.load_avg(),
        )
        if eval_step > 0:  # --eval-step 0: cost and replay only (large synthetic grids)
            ev = sorted({t for t0 in range(5, nt - 1, eval_step) for t in (t0, t0 + 1)})
            row.update(evaluate(path, ref, st, ev))
        row.update(replay_timing(path))
        row["ok"] = True
    except Exception:  # noqa: BLE001 - a failed pipeline is recorded as a row, the sweep goes on
        row["ok"] = False
        row["error"] = traceback.format_exc()[-1200:]
    finally:
        inp.close()
        if ref is not inp:
            ref.close()
        if not keep:
            path.unlink(missing_ok=True)
    return row


def main() -> None:
    """Run a set of pipelines in worker processes and write the CSV incrementally."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=sc.REF_SSI)
    ap.add_argument(
        "--ref", type=Path, default=None, help="f32 reference (default: the input)"
    )
    ap.add_argument("--set", default="frontier", choices=list(SETS) + ["custom"])
    ap.add_argument("--names", default="")
    ap.add_argument("--tag", default="real")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eval-step", type=int, default=10)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    names = a.names.split(",") if a.names else SETS[a.set]
    ref = a.ref or a.input
    (sc.RESULTS / "series").mkdir(parents=True, exist_ok=True)
    out = sc.RESULTS / f"display_{a.tag}_{a.set if not a.names else 'custom'}.csv"
    # resume: keep finished rows, rerun only what is missing or failed
    rows = []
    if out.exists():
        with open(out) as fh:
            rows = [r for r in csv.DictReader(fh) if r.get("ok") == "True"]
    done = {r["pipeline"] for r in rows}
    jobs = [
        (PIPELINES[n], str(a.input), str(ref), a.tag, a.keep, a.eval_step)
        for n in names
        if n not in done
    ]
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for fut in as_completed(futs):
            row = fut.result()
            rows.append(row)
            print(
                f"[{row['pipeline']}] ok={row['ok']} MB={row.get('store_MB', float('nan')):.1f} "
                f"prodGB={row.get('prod_GB', float('nan')):.1f} vol_hmag_r1_p99={row.get('vol_hmag_r1_p99')} "
                f"r100_p99={row.get('vol_hmag_r100_p99')} {row.get('error', '')}",
                flush=True,
            )
            _write_csv(out, rows)


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
