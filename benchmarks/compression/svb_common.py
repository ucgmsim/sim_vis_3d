"""Shared code for the scene-store compression/layout ablation (sim_vis_3d).

Imported by the uv scripts in this directory (they put this directory on sys.path).
Every function here is deterministic given its inputs; nothing writes outside the
paths passed in.

Conventions
-----------
* An *input* is an HDF5 file with three datasets ``vel_{0,1,2} ijk layout`` of shape
  (nt, ni, nj, nk) float32, SW4 ``.ssi`` style (x, y, z-down velocity in m/s).
* A *config* is a dict describing one store variant (see ``parse_config``).
* A *store* is the HDF5 file written for one config: datasets ``L0/<name>`` with
  shape (nt, ...) and optional pyramid levels ``L1..``.
"""

from __future__ import annotations

import json
import math
import mmap
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCRATCH = REPO / ".scratch" / "compression"
RESULTS = Path(__file__).resolve().parent / "results"
REF_SSI = REPO / "sw4_case" / "output" / "vol_ref.ssi"
COMP_DS = ("vel_0 ijk layout", "vel_1 ijk layout", "vel_2 ijk layout")


def load_avg() -> str:
    """The 1/5/15-minute load averages, recorded next to every timing."""
    with open("/proc/loadavg") as f:
        return " ".join(f.read().split()[:3])


# --------------------------------------------------------------------------- input
class Input:
    """Frame reader for an .ssi-like file. Uses a memmap when the dataset is contiguous."""

    def __init__(self, path: str | Path) -> None:
        """Open the file and locate the three component datasets."""
        self.path = Path(path)
        self.f = h5py.File(self.path, "r")
        self.ds = [self.f[n] for n in COMP_DS]
        self.shape = self.ds[0].shape  # (nt, ni, nj, nk)
        self.nt = self.shape[0]
        # contiguous f32 datasets are read with pread (keeps RSS small, unlike a memmap)
        self.offs = []
        self.fd = os.open(self.path, os.O_RDONLY)
        for d in self.ds:
            off = d.id.get_offset()
            ok = d.chunks is None and off is not None and d.dtype == np.dtype("<f4")
            self.offs.append(off if ok else None)
        self.fbytes = int(np.prod(self.shape[1:])) * 4

    def frame(self, t: int) -> np.ndarray:
        """(3, ni, nj, nk) float32."""
        out = np.empty((3,) + self.shape[1:], np.float32)
        for c in range(3):
            if self.offs[c] is not None:
                n = os.preadv(
                    self.fd,
                    [memoryview(out[c]).cast("B")],
                    self.offs[c] + t * self.fbytes,
                )
                assert n == self.fbytes
            elif self.ds[c].chunks is not None and self.ds[c].chunks[0] > 1:
                # time-blocked chunks (SW4's own ZFP output): decode a whole block of frames once
                tb = self.ds[c].chunks[0]
                t0 = (t // tb) * tb
                key = getattr(self, "_blk", {})
                if key.get(c, (None,))[0] != t0:
                    key[c] = (t0, self.ds[c][t0 : min(self.nt, t0 + tb)])
                    self._blk = key
                out[c] = key[c][1][t - t0]
            else:
                out[c] = self.ds[c][t]
        return out

    def close(self) -> None:
        """Close the file (idempotent)."""
        if self.fd is None:
            return
        os.close(self.fd)
        self.fd = None
        self.f.close()


def stats_path(input_path: Path) -> Path:
    """results/stats_<stem>.json for an input."""
    return RESULTS / f"stats_{Path(input_path).stem}.json"


def load_stats(input_path: Path) -> dict:
    """Statistics written by `prep_inputs.py stats` for an input."""
    return json.loads(stats_path(input_path).read_text())


# --------------------------------------------------------------------------- display (DESIGN §7)
def hmag_level(h: np.ndarray, vmax: float) -> np.ndarray:
    """log10, 2 decades [vmax/100, vmax] -> colour level 0..255 (continuous)."""
    return (
        np.clip((np.log10(np.maximum(h, 1e-30) / vmax) + 2.0) / 2.0, 0.0, 1.0) * 255.0
    )


def asinh_level(v: np.ndarray, vmax: float) -> np.ndarray:
    """signed asinh, v0 = vmax/100 -> colour level 0..255 (continuous), 0 -> 127.5."""
    v0 = vmax / 100.0
    s = np.arcsinh(v / v0) / np.arcsinh(vmax / v0)
    return (np.clip(s, -1.0, 1.0) + 1.0) * 127.5


def block_mean(a: np.ndarray) -> np.ndarray:
    """2x2x2 block mean over the last three axes, edge-replicated to even size."""
    pad = [(0, 0)] * (a.ndim - 3) + [(0, n % 2) for n in a.shape[-3:]]
    if any(p[1] for p in pad):
        a = np.pad(a, pad, mode="edge")
    s = a.shape
    r = a.reshape(s[:-3] + (s[-3] // 2, 2, s[-2] // 2, 2, s[-1] // 2, 2))
    return r.mean(axis=(-5, -3, -1), dtype=np.float32).astype(np.float32)


def decimate(a: np.ndarray) -> np.ndarray:
    """Every second node along the last three axes."""
    return np.ascontiguousarray(a[..., ::2, ::2, ::2])


# --------------------------------------------------------------------------- configs
@dataclass
class Config:
    """One float-store variant of the first (bench_store.py) phase."""

    name: str
    quantity: str = "xyz"  # xyz | hmag | mag | hz (hmag + z)
    transform: str = (
        "f32"  # f32 | f16 | asinh_i16 | lin_i16 | asinh_i8 | log_u8 | log_u16
    )
    codec: tuple = ("zfp_acc", 1e-3)
    chunks: str = "c32"  # c16|c32|c64|frame|split:a,b,c|brick:a,b,c|t8c32|tall:a,b,c
    order: str = "tijk"  # tijk | tkij
    interleave: bool = False  # components as trailing axis of one dataset
    temporal: str = "none"  # none | key10 (closed-loop delta vs reconstructed previous; exact for ints)
    deadband: float = 0.0  # zero all comps where |v| < deadband * hmag_p99.9/100
    delta_k: bool = False  # integer delta along the fastest stored axis (ints only)
    levels: int = 1  # pyramid levels written (1 = L0 only)
    pyramid: str = "mean"  # mean | decimate
    level_chunks: dict = field(default_factory=dict)  # per-level chunk spec override

    @staticmethod
    def from_dict(d: dict) -> Config:
        """Build from a dict (JSON round trip: codec lists become tuples)."""
        d = dict(d)
        if "codec" in d:
            d["codec"] = tuple(d["codec"])
        return Config(**d)


def dataset_names(cfg: Config) -> list[str]:
    """Names of the stored datasets of a config."""
    q = {"xyz": ["x", "y", "z"], "hmag": ["hmag"], "mag": ["mag"], "hz": ["hmag", "z"]}[
        cfg.quantity
    ]
    return ["xyz"] if cfg.interleave else q


def _round4(n: int) -> int:
    return int(math.ceil(n / 4) * 4)


def chunk_shape(spec: str, fshape: tuple, nt: int, interleave: bool) -> tuple:
    """Chunk shape for a dataset with per-frame shape fshape (already in stored axis order)."""
    a, b, c = fshape
    if spec.startswith("c") and spec[1:].isdigit():
        e = int(spec[1:])
        ch = (1, min(e, a), min(e, b), min(e, c))
    elif spec == "frame":
        ch = (1, a, b, c)
    elif spec.startswith("split:"):
        sa, sb, sc = (int(x) for x in spec[6:].split(","))
        ch = (
            1,
            min(_round4(math.ceil(a / sa)), a) if sa > 1 else a,
            min(_round4(math.ceil(b / sb)), b) if sb > 1 else b,
            min(_round4(math.ceil(c / sc)), c) if sc > 1 else c,
        )
    elif spec.startswith("brick:"):
        ea, eb, ec = (int(x) for x in spec[6:].split(","))
        ch = (1, min(ea, a), min(eb, b), min(ec, c))
    elif spec.startswith("t") and "c" in spec and spec[1].isdigit():
        tt, e = (int(x) for x in spec[1:].split("c"))
        ch = (min(tt, nt), min(e, a), min(e, b), min(e, c))
    elif spec.startswith("tall:"):
        ea, eb, ec = (int(x) for x in spec[5:].split(","))
        ch = (nt, min(ea, a), min(eb, b), min(ec, c))
    else:
        raise ValueError(spec)
    return ch + ((3,) if interleave else ())


def n_chunks(shape: tuple, chunks: tuple) -> int:
    """Number of chunks of a dataset."""
    return int(np.prod([math.ceil(s / c) for s, c in zip(shape, chunks)]))


def stored_dtype(cfg: Config) -> type:
    """numpy dtype of a config's stored values."""
    return {
        "f32": np.float32,
        "f16": np.float16,
        "asinh_i16": np.int16,
        "lin_i16": np.int16,
        "asinh_i8": np.int8,
        "log_u8": np.uint8,
        "log_u16": np.uint16,
    }[cfg.transform]


def filter_kwargs(codec: tuple, st: dict) -> dict:
    """h5py create_dataset keyword arguments for a codec tuple (tolerances relative to hmag_p999)."""
    kind = codec[0]
    ref = st["hmag_p999"]
    if kind == "zfp_acc":
        return dict(hdf5plugin.Zfp(accuracy=codec[1] * ref))
    if kind == "zfp_prec":
        return dict(hdf5plugin.Zfp(precision=int(codec[1])))
    if kind == "zfp_rate":
        return dict(hdf5plugin.Zfp(rate=float(codec[1])))
    if kind == "zfp_rev":
        return dict(hdf5plugin.Zfp(reversible=True))
    if kind == "sz3_abs":
        return dict(hdf5plugin.SZ3(absolute=codec[1] * ref))
    if kind == "zstd":
        return dict(hdf5plugin.Zstd(clevel=int(codec[1])))
    if kind == "lz4":
        return dict(hdf5plugin.LZ4())
    if kind == "blosc":  # blosc1: ("blosc", cname, clevel, shuffle) shuffle in {0,1,2}
        return {
            **hdf5plugin.Blosc(
                cname=codec[1], clevel=int(codec[2]), shuffle=int(codec[3])
            )
        }
    if kind == "blosc2":
        return {
            **hdf5plugin.Blosc2(
                cname=codec[1], clevel=int(codec[2]), filters=int(codec[3])
            )
        }
    if kind == "bshuf":
        return dict(hdf5plugin.Bitshuffle(cname=codec[1]))
    if kind == "gzip":
        return {"compression": "gzip", "compression_opts": int(codec[1])}
    if kind == "none":
        return {}
    raise ValueError(codec)


# --------------------------------------------------------------------------- transforms
def comp_vmax(st: dict) -> np.ndarray:
    """Display vmax per component (DESIGN §7): x,y share max(p99.9|x|, p99.9|y|); z its own."""
    vxy = max(st["absx_p999"], st["absy_p999"])
    return np.array([vxy, vxy, st["absz_p999"]], np.float64)


def comp_vclip(st: dict) -> np.ndarray:
    """Clip value per component: 1.05 x the run maximum."""
    return np.array([st["absx_max"], st["absy_max"], st["absz_max"]], np.float64) * 1.05


def scalar_from_xyz(v3: np.ndarray, which: str) -> np.ndarray:
    """Horizontal (hmag) or total (mag) magnitude of a (3, ...) frame."""
    if which == "hmag":
        return np.sqrt(v3[0] * v3[0] + v3[1] * v3[1])
    if which == "mag":
        return np.sqrt(v3[0] * v3[0] + v3[1] * v3[1] + v3[2] * v3[2])
    raise ValueError(which)


def forward(cfg: Config, v3: np.ndarray, st: dict) -> dict[str, np.ndarray]:
    """Physical (3,ni,nj,nk) frame -> dict of stored per-frame arrays (stored axis order, dtype)."""
    if cfg.deadband > 0:
        v3 = v3.copy()
        thr = cfg.deadband * st["hmag_p999"] / 100.0
        v3[:, scalar_from_xyz(v3, "mag") < thr] = 0.0
    fields: dict[str, np.ndarray] = {}
    for name in {
        "xyz": ["x", "y", "z"],
        "hmag": ["hmag"],
        "mag": ["mag"],
        "hz": ["hmag", "z"],
    }[cfg.quantity]:
        if name in "xyz":
            c = "xyz".index(name)
            fields[name] = _fwd_signed(
                cfg.transform, v3[c], comp_vmax(st)[c], comp_vclip(st)[c]
            )
        else:
            vmax = st[f"{name}_p999"]
            vclip = st[f"{name}_max"] * 1.05
            fields[name] = _fwd_unsigned(
                cfg.transform, scalar_from_xyz(v3, name), vmax, vclip
            )
    if cfg.order == "tkij":
        fields = {
            k: np.ascontiguousarray(np.moveaxis(a, -1, 0)) for k, a in fields.items()
        }
    if cfg.interleave:
        fields = {
            "xyz": np.ascontiguousarray(np.stack([fields[k] for k in "xyz"], axis=-1))
        }
    return fields


def inverse(
    cfg: Config, fields: dict[str, np.ndarray], st: dict
) -> dict[str, np.ndarray]:
    """Stored per-frame arrays -> dict of physical float32 arrays in [i,j,k] order
    with keys among x,y,z,hmag,mag."""
    if cfg.interleave:
        a = fields["xyz"]
        fields = {k: a[..., i] for i, k in enumerate("xyz")}
    if cfg.order == "tkij":
        fields = {k: np.moveaxis(a, 0, -1) for k, a in fields.items()}
    out = {}
    for name, a in fields.items():
        if name in ("x", "y", "z"):
            c = "xyz".index(name)
            out[name] = _inv_signed(
                cfg.transform, a, comp_vmax(st)[c], comp_vclip(st)[c]
            )
        else:
            out[name] = _inv_unsigned(
                cfg.transform, a, st[f"{name}_p999"], st[f"{name}_max"] * 1.05
            )
    return out


def _fwd_signed(tr: str, v: np.ndarray, vmax: float, vclip: float) -> np.ndarray:
    if tr == "f32":
        return np.ascontiguousarray(v, np.float32)
    if tr == "f16":
        return v.astype(np.float16)
    if tr in ("asinh_i16", "asinh_i8"):
        qmax = 32767 if tr.endswith("16") else 127
        v0 = vmax / 100.0
        s = np.arcsinh(v.astype(np.float64) / v0) / np.arcsinh(vclip / v0)
        return np.clip(np.rint(s * qmax), -qmax, qmax).astype(
            np.int16 if qmax > 127 else np.int8
        )
    if tr == "lin_i16":
        return np.clip(
            np.rint(v.astype(np.float64) / vclip * 32767), -32767, 32767
        ).astype(np.int16)
    raise ValueError(f"transform {tr} not valid for signed components")


def _inv_signed(tr: str, a: np.ndarray, vmax: float, vclip: float) -> np.ndarray:
    if tr in ("f32", "f16"):
        return a.astype(np.float32)
    if tr in ("asinh_i16", "asinh_i8"):
        qmax = 32767 if tr.endswith("16") else 127
        v0 = vmax / 100.0
        return (
            np.sinh(a.astype(np.float64) / qmax * np.arcsinh(vclip / v0)) * v0
        ).astype(np.float32)
    if tr == "lin_i16":
        return (a.astype(np.float64) / 32767 * vclip).astype(np.float32)
    raise ValueError(tr)


LOG_U16_DECADES = 5.0


def _fwd_unsigned(tr: str, h: np.ndarray, vmax: float, vclip: float) -> np.ndarray:
    if tr == "f32":
        return np.ascontiguousarray(h, np.float32)
    if tr == "f16":
        return h.astype(np.float16)
    if tr == "log_u8":  # display: 2 decades below vmax, clipped at vmax
        return np.rint(hmag_level(h, vmax)).astype(np.uint8)
    if tr == "log_u16":  # 0 = below vmax*10^-5; 1..65535 log-uniform up to vclip
        lo = math.log10(vmax) - LOG_U16_DECADES
        span = math.log10(vclip) - lo
        x = (np.log10(np.maximum(h, 1e-30)) - lo) / span
        return np.clip(np.rint(x * 65534) + 1, 0, 65535).astype(np.uint16) * (x > 0)
    raise ValueError(f"transform {tr} not valid for magnitudes")


def _inv_unsigned(tr: str, a: np.ndarray, vmax: float, vclip: float) -> np.ndarray:
    if tr in ("f32", "f16"):
        return a.astype(np.float32)
    if tr == "log_u8":
        return (vmax * 10.0 ** (a.astype(np.float64) / 255.0 * 2.0 - 2.0)).astype(
            np.float32
        ) * (a > 0)
    if tr == "log_u16":
        lo = math.log10(vmax) - LOG_U16_DECADES
        span = math.log10(vclip) - lo
        x = (a.astype(np.float64) - 1) / 65534
        return (10.0 ** (lo + x * span)).astype(np.float32) * (a > 0)
    raise ValueError(tr)


def int_delta_k(a: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Exact (wrap-around) delta along the last axis for integer arrays."""
    if not inverse:
        d = a.copy()
        d[..., 1:] = a[..., 1:] - a[..., :-1]  # numpy int arithmetic wraps
        return d
    return np.cumsum(a, axis=-1, dtype=a.dtype)


# --------------------------------------------------------------------------- direct chunk decoding
class DirectDecoder:
    """Decode raw HDF5 chunks outside libhdf5, as a Rust reader would.

    Supports ZFP (32013, header from cd_values[1:]), Zstd (32015), LZ4 (32004),
    Blosc (32001), Blosc2 (32026) and unfiltered chunks.
    """

    def __init__(self, ds: h5py.Dataset) -> None:
        """Read the filter id and parameters of a dataset."""
        self.dtype = ds.dtype
        self.chunks = ds.chunks
        self.nbytes = int(np.prod(ds.chunks)) * ds.dtype.itemsize
        filt = ds._filters
        if len(filt) > 1:
            raise ValueError(f"stacked filters not supported: {filt}")
        self.kind = next(iter(filt), None)
        self.cd = filt.get(self.kind) if self.kind else None
        if self.kind == "32013":
            import zfpy  # noqa

            self.hdr = np.array(self.cd[1:], "<u4").tobytes()
        elif self.kind == "32015":
            import threading

            self._tl = threading.local()
        elif self.kind == "32001":
            import blosc

            blosc.set_releasegil(True)
            blosc.set_nthreads(1)
        elif self.kind == "32026":
            import blosc2  # noqa
        elif self.kind == "32004":
            import lz4.block  # noqa
        elif self.kind is not None:
            raise ValueError(f"no direct decoder for filter {self.kind}")

    def decode(self, raw: bytes) -> np.ndarray:
        """Decode one raw chunk to an array of the chunk shape."""
        k = self.kind
        if k == "32013":
            import zfpy

            a = zfpy.decompress_numpy(self.hdr + raw + bytes(8))
            return a.reshape(self.chunks)
        if k == "32015":
            import zstandard

            zd = getattr(self._tl, "zd", None)
            if zd is None:
                zd = self._tl.zd = zstandard.ZstdDecompressor()
            b = zd.decompress(raw, max_output_size=self.nbytes)
        elif k == "32004":
            import lz4.block

            total = int.from_bytes(raw[0:8], "big")
            bs = int.from_bytes(raw[8:12], "big")
            out = bytearray()
            p = 12
            while len(out) < total:
                n = int.from_bytes(raw[p : p + 4], "big")
                p += 4
                want = min(bs, total - len(out))
                blk = raw[p : p + n]
                out += (
                    blk
                    if n == want
                    else lz4.block.decompress(blk, uncompressed_size=want)
                )
                p += n
            b = bytes(out)
        elif k == "32001":
            import blosc  # python-blosc with releasegil -> blosc_decompress_ctx (thread-safe)

            b = blosc.decompress(raw)
        elif k == "32026":
            import blosc2

            sc = blosc2.schunk_from_cframe(raw)
            b = b"".join(sc.decompress_chunk(i) for i in range(sc.nchunks))
        else:
            b = raw
        return np.frombuffer(b, dtype=self.dtype).reshape(self.chunks)


class ChunkTable:
    """Chunk offsets/sizes located once (H5Dchunk_iter), then read via mmap: the Rust-reader model."""

    def __init__(self, ds: h5py.Dataset, mm: mmap.mmap) -> None:
        """Locate every chunk of ds with H5Dchunk_iter."""
        self.mm = mm
        self.shape = ds.shape
        self.chunks = ds.chunks
        self.grid = tuple(math.ceil(s / c) for s, c in zip(ds.shape, ds.chunks))
        self.off = np.zeros(self.grid, np.int64)
        self.size = np.zeros(self.grid, np.int64)
        t0 = time.perf_counter()

        def cb(info: h5py.h5d.StoreInfo) -> None:
            idx = tuple(o // c for o, c in zip(info.chunk_offset, self.chunks))
            self.off[idx] = info.byte_offset
            self.size[idx] = info.size

        ds.id.chunk_iter(cb)
        self.build_s = time.perf_counter() - t0
        self.dec = DirectDecoder(ds)

    def raw(self, idx: tuple) -> bytes:
        """Raw bytes of chunk idx."""
        o, n = int(self.off[idx]), int(self.size[idx])
        return self.mm[o : o + n]

    def chunk_slices(self, idx: tuple) -> tuple[slice, ...]:
        """Dataset slices covered by chunk idx."""
        return tuple(
            slice(i * c, min((i + 1) * c, s))
            for i, c, s in zip(idx, self.chunks, self.shape)
        )

    def decode_into(self, idx: tuple, out: np.ndarray, origin: tuple) -> None:
        """Decode chunk idx and copy the part inside the dataset into out (out covers
        dataset region starting at origin, same rank)."""
        a = self.dec.decode(self.raw(idx))
        sl = self.chunk_slices(idx)
        src = tuple(slice(0, s.stop - s.start) for s in sl)
        dst = tuple(slice(s.start - o, s.stop - o) for s, o in zip(sl, origin))
        out[dst] = a[src]


def open_mmap(path: Path) -> mmap.mmap:
    """Read-only mmap of a whole file."""
    fd = os.open(path, os.O_RDONLY)
    try:
        return mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    finally:
        os.close(fd)


def drop_file_cache(path: Path) -> None:
    """Evict the file's pages from the page cache (POSIX_FADV_DONTNEED; works without root
    for clean pages). Used for the cold-seek measurements."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError:
        pass
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def timeit(
    fn: Callable[[], object], repeats: int = 5, warm: bool = True
) -> tuple[float, float, list[float]]:
    """Return (min_s, median_s, list) of wall times."""
    if warm:
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts), float(np.median(ts)), ts


class SubInput:
    """Frames t0..t0+n-1 of an Input, re-indexed from 0 (for timing stores of large configs)."""

    def __init__(self, inp: Input, t0: int, n: int) -> None:
        """Wrap frames t0..t0+n-1 of inp."""
        self.inp, self.t0 = inp, t0
        self.nt = n
        self.shape = (n,) + inp.shape[1:]
        self.fd, self.offs, self.fbytes = inp.fd, inp.offs, inp.fbytes

    def frame(self, t: int) -> np.ndarray:
        """Frame t of the window."""
        return self.inp.frame(self.t0 + t)

    def close(self) -> None:
        """Close the underlying input."""
        self.inp.close()
