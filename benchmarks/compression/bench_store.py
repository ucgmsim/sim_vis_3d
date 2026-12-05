#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["numpy", "h5py>=3.12", "hdf5plugin>=5", "zfpy", "zstandard", "lz4", "blosc", "blosc2"]
# ///
"""Write one store per config, measure size/encode/error (phase 1, parallel), then
time access patterns A-D (phase 2, serial).

  bench_store.py --input vol_ref.ssi --group codec [--names a,b] [--workers 3]
                 [--tag real] [--no-timing] [--keep]

Raw results: results/<tag>_<group>.csv (one row per config) and
results/<tag>_<group>_perframe.json (compressed bytes per frame, for "ratio through time").
Needs results/stats_<input stem>.json from prep_inputs.py stats.

Error metrics (all over every frame of the input, against the f32 reference):
  maxabs_rel / rms_rel     max / RMS abs error of x,y,z over all nodes, / max|v_c| (global peak)
  maxabs_ms                max abs error in m/s
  hmag_lv_max / _p999      |level_dec - level_ref| in colour levels (0..255) of the hmag log display
                           (2 decades below hmag_p99.9), over nodes where either is >= the floor
  asinh_lv_max / _p999     same for the signed asinh display of x, y (vmax shared) and z (own vmax),
                           over nodes with |v_ref| >= v0 = vmax/100
  peak_err_rel_max         max over nodes of |peak_dec - peak_ref| / peak_ref of the per-node peak hmag
                           (nodes with peak_ref >= floor), and _p999
  ser_peak_rel_max         series: max over sampled nodes and components of |max|dec| - max|ref|| / max|ref|
  ser_abs_rel_max          series: max |dec-ref| / local peak (max over the 3 comps of max|ref|)
  ser_fas_rel_max          series: max over band bins (f <= f_max) of |A_dec - A_ref| / max_band(A_ref)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5py
import numpy as np
import svb_common as sc
from configs import G1_STRESS_NAMES, GROUPS, all_configs

F_MAX_HZ = 0.56  # band limit of the test case (prefilter fc2)
FRAME_DT = 0.1
NBINS = 25601  # level-error histogram, 0.01-level bins
BIG_STORE = 1.0e9  # stores larger than this are timed on a SUBSET_N-frame rewrite
SUBSET_T0, SUBSET_N = 100, 50
NO_ERRORS = False


# =========================================================================== writing
def level_shape(shape3: tuple[int, ...], lvl: int) -> tuple[int, ...]:
    """Spatial shape of pyramid level lvl (halved, rounded up, lvl times)."""
    s = shape3
    for _ in range(lvl):
        s = tuple(math.ceil(n / 2) for n in s)
    return s


def stored_fshape(cfg: sc.Config, shape3: tuple[int, ...]) -> tuple[int, ...]:
    """Spatial shape as stored, permuted for the config's axis order."""
    return shape3 if cfg.order == "tijk" else (shape3[2], shape3[0], shape3[1])


def create_datasets(
    f: h5py.File, cfg: sc.Config, st: dict, nt: int, shape3: tuple[int, ...]
) -> dict[tuple[int, str], h5py.Dataset]:
    """Create every level's datasets for cfg, keyed by (level, name)."""
    dss = {}
    for lvl in range(cfg.levels):
        s3 = stored_fshape(cfg, level_shape(shape3, lvl))
        spec = cfg.level_chunks.get(str(lvl), cfg.chunks)
        for name in sc.dataset_names(cfg):
            shape = (nt,) + s3 + ((3,) if cfg.interleave else ())
            ch = sc.chunk_shape(spec, s3, nt, cfg.interleave)
            dss[(lvl, name)] = f.create_dataset(
                f"L{lvl}/{name}",
                shape=shape,
                chunks=ch,
                dtype=sc.stored_dtype(cfg),
                **sc.filter_kwargs(cfg.codec, st),
            )
    return dss


def write_store(
    cfg: sc.Config, inp: sc.Input | sc.SubInput, st: dict, path: Path
) -> float:
    """Returns encode seconds (L0 transform + filter + write, single thread)."""
    nt = inp.nt
    shape3 = inp.shape[1:]
    tchunk = sc.chunk_shape(cfg.chunks, stored_fshape(cfg, shape3), nt, cfg.interleave)[
        0
    ]
    enc = 0.0
    with h5py.File(path, "w", libver=("v110", "latest"), rdcc_nbytes=0) as f:
        f.attrs["config"] = json.dumps(asdict(cfg))
        dss = create_datasets(f, cfg, st, nt, shape3)
        if tchunk == nt and nt > 1:
            return _write_tall(cfg, inp, st, dss)
        prev_q, prev_rec = {}, {}
        buf = {}
        for t in range(nt):
            v = inp.frame(t)
            t0 = time.perf_counter()
            vl = v
            for lvl in range(cfg.levels):
                if lvl > 0:
                    vl = sc.block_mean(vl) if cfg.pyramid == "mean" else sc.decimate(vl)
                fields = sc.forward(cfg, vl, st)
                for name, a in fields.items():
                    ds = dss[(lvl, name)]
                    if lvl == 0 and cfg.temporal.startswith("key"):
                        key_every = int(cfg.temporal[3:])
                        is_key = t % key_every == 0
                        if np.issubdtype(a.dtype, np.integer):
                            store = a if is_key else (a - prev_q[name])
                            prev_q[name] = a
                        else:
                            store = (
                                a if is_key else (a - prev_rec[name]).astype(a.dtype)
                            )
                        if lvl == 0 and cfg.delta_k:
                            store = sc.int_delta_k(store)
                        ds[t] = store
                        if not np.issubdtype(a.dtype, np.integer):
                            # closed loop: reconstruct what the reader will get
                            r = ds[t]  # rdcc_nbytes=0 -> decoded from the file
                            prev_rec[name] = (
                                r if is_key else (prev_rec[name] + r).astype(a.dtype)
                            )
                        continue
                    if lvl == 0 and cfg.delta_k:
                        a = sc.int_delta_k(a)
                    if tchunk > 1 and lvl == 0:
                        buf.setdefault(name, []).append(a)
                        if len(buf[name]) == tchunk or t == nt - 1:
                            n0 = t - len(buf[name]) + 1
                            ds[n0 : t + 1] = np.stack(buf[name])
                            buf[name] = []
                    else:
                        ds[t] = a
            if True:
                enc += time.perf_counter() - t0
    return enc


def _write_tall(
    cfg: sc.Config,
    inp: sc.Input | sc.SubInput,
    st: dict,
    dss: dict[tuple[int, str], h5py.Dataset],
) -> float:
    """Time-major chunks (nt, a, b, c): write by i-slabs of chunk height."""
    assert (
        cfg.order == "tijk"
        and not cfg.interleave
        and cfg.levels == 1
        and cfg.temporal == "none"
    )
    nt, ni, nj, nk = inp.shape
    ds0 = next(iter(dss.values()))
    hi = ds0.chunks[1]
    enc = 0.0
    for i0 in range(0, ni, hi):
        i1 = min(ni, i0 + hi)
        slab = np.empty((3, nt, i1 - i0, nj, nk), np.float32)
        for t in range(nt):
            for c in range(3):
                n = os.preadv(
                    inp.fd,
                    [memoryview(slab[c, t]).cast("B")],
                    inp.offs[c]
                    + (t + getattr(inp, "t0", 0)) * inp.fbytes
                    + i0 * nj * nk * 4,
                )
                assert n == slab[c, t].nbytes
        t0 = time.perf_counter()
        fields = sc.forward(cfg, slab.reshape(3, nt * (i1 - i0), nj, nk), st)
        for name, a in fields.items():
            dss[(0, name)][:, i0:i1] = a.reshape(nt, i1 - i0, nj, nk)
        enc += time.perf_counter() - t0
    return enc


# =========================================================================== errors
class ErrAcc:
    """Accumulates the error metrics of a decoded store frame by frame."""

    def __init__(self, st: dict, shape3: tuple[int, ...], nt: int) -> None:
        """Set up empty accumulators for an input of shape (nt, *shape3)."""
        self.st = st
        self.nt = nt
        self.vm = sc.comp_vmax(st)
        self.floor = st["hmag_p999"] / 100
        self.maxabs = np.zeros(3)
        self.sumsq = np.zeros(3)
        self.n = 0
        self.hist = {k: np.zeros(NBINS, np.int64) for k in ("hmag", "asinh")}
        self.lvmax = {k: 0.0 for k in ("hmag", "asinh")}
        self.has = set()
        self.pk_ref = np.zeros(shape3, np.float32)
        self.pk_dec = np.zeros(shape3, np.float32)
        self.nodes = [tuple(p) for p in st["series_nodes"]]
        self.ser_ref = np.zeros((len(self.nodes), 3, nt), np.float32)
        self.ser_dec = np.zeros((len(self.nodes), 3, nt), np.float32)

    def _lv(self, key: str, a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> None:
        d = np.abs(a - b)[mask]
        if d.size:
            self.lvmax[key] = max(self.lvmax[key], float(d.max()))
            self.hist[key] += np.bincount(
                np.minimum((d * 100).astype(np.int64), NBINS - 1), minlength=NBINS
            )

    def add(self, t: int, ref: np.ndarray, dec: dict[str, np.ndarray]) -> None:
        """ref (3,ni,nj,nk) f32; dec dict with any of x,y,z,hmag,mag (physical, [i,j,k])."""
        comps = [k for k in "xyz" if k in dec]
        for k in comps:
            c = "xyz".index(k)
            e = dec[k] - ref[c]
            self.maxabs[c] = max(self.maxabs[c], float(np.abs(e).max()))
            self.sumsq[c] += float(
                np.dot(e.ravel().astype(np.float64), e.ravel().astype(np.float64))
            )
        self.n += ref[0].size
        href = sc.scalar_from_xyz(ref, "hmag")
        if "x" in dec and "y" in dec:
            hdec = np.sqrt(dec["x"] * dec["x"] + dec["y"] * dec["y"])
        elif "hmag" in dec:
            hdec = dec["hmag"]
        else:
            hdec = None
        if hdec is not None:
            self.has.add("hmag")
            vmax = self.st["hmag_p999"]
            self._lv(
                "hmag",
                sc.hmag_level(href, vmax),
                sc.hmag_level(hdec, vmax),
                (href >= self.floor) | (hdec >= self.floor),
            )
            np.maximum(self.pk_ref, href, out=self.pk_ref)
            np.maximum(self.pk_dec, hdec, out=self.pk_dec)
        for k in comps:
            self.has.add("asinh")
            c = "xyz".index(k)
            vmax = self.vm[c]
            self._lv(
                "asinh",
                sc.asinh_level(ref[c], vmax),
                sc.asinh_level(dec[k], vmax),
                np.abs(ref[c]) >= vmax / 100,
            )
        if len(comps) == 3:
            self.has.add("series")
            for n, p in enumerate(self.nodes):
                self.ser_ref[n, :, t] = ref[(slice(None),) + p]
                self.ser_dec[n, :, t] = [dec[k][p] for k in "xyz"]

    @staticmethod
    def _pct(h: np.ndarray, q: float) -> float:
        c = np.cumsum(h)
        if c[-1] == 0:
            return 0.0
        return float(np.searchsorted(c, q * c[-1]) / 100)

    def result(self) -> dict[str, float]:
        """Return the accumulated error metrics as a flat dict."""
        pk = max(self.st["absx_max"], self.st["absy_max"], self.st["absz_max"])
        r = {
            "maxabs_ms": float(self.maxabs.max()),
            "maxabs_rel": float(self.maxabs.max() / pk),
            "rms_rel": float(np.sqrt(self.sumsq.sum() / max(1, 3 * self.n)) / pk),
        }
        for k in ("hmag", "asinh"):
            if k in self.has:
                r[f"{k}_lv_max"] = self.lvmax[k]
                r[f"{k}_lv_p999"] = self._pct(self.hist[k], 0.999)
        if "hmag" in self.has:
            m = self.pk_ref >= self.floor
            rel = np.abs(self.pk_dec - self.pk_ref)[m] / self.pk_ref[m]
            r["peak_err_rel_max"] = float(rel.max())
            r["peak_err_rel_p999"] = float(np.percentile(rel, 99.9))
        if "series" in self.has:
            pref = np.abs(self.ser_ref).max(axis=2)  # (n,3)
            pdec = np.abs(self.ser_dec).max(axis=2)
            loc = pref.max(axis=1)  # (n,)
            r["ser_peak_rel_max"] = float(
                (np.abs(pdec - pref) / np.maximum(pref, 1e-30))[
                    pref >= 0.1 * loc[:, None]
                ].max()
            )
            r["ser_abs_rel_max"] = float(
                (np.abs(self.ser_dec - self.ser_ref).max(axis=(1, 2)) / loc).max()
            )
            fr = np.fft.rfftfreq(self.nt, FRAME_DT)
            band = (fr > 0) & (fr <= F_MAX_HZ)
            amp_ref = np.abs(np.fft.rfft(self.ser_ref, axis=2))[..., band]
            amp_dec = np.abs(np.fft.rfft(self.ser_dec, axis=2))[..., band]
            den = amp_ref.max(axis=2, keepdims=True)
            ok = den[..., 0] >= 0.1 * den[..., 0].max(axis=1, keepdims=True)
            r["ser_fas_rel_max"] = float(
                (np.abs(amp_dec - amp_ref) / np.maximum(den, 1e-30))
                .max(axis=2)[ok]
                .max()
            )
        return r


def read_frame_fields(
    f: h5py.File, cfg: sc.Config, t: int, state: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Decode frame t of L0 through h5py, undoing temporal/delta_k. Returns stored-domain dict."""
    names = sc.dataset_names(cfg)
    out = {}
    for name in names:
        a = f[f"L0/{name}"][t]
        if cfg.delta_k:
            a = sc.int_delta_k(a, inverse=True)
        if cfg.temporal.startswith("key"):
            key_every = int(cfg.temporal[3:])
            if t % key_every != 0:
                a = (state[name] + a).astype(a.dtype)
            state[name] = a
        out[name] = a
    return out


def error_pass(cfg: sc.Config, inp: sc.Input, st: dict, path: Path) -> dict[str, float]:
    """Decode the whole store at path and compare every frame against inp."""
    nt = inp.nt
    acc = ErrAcc(st, inp.shape[1:], nt)
    tchunk = None
    with h5py.File(path, "r", rdcc_nbytes=256 << 20, rdcc_nslots=100003) as f:
        tchunk = f[f"L0/{sc.dataset_names(cfg)[0]}"].chunks[0]
        if tchunk == nt and nt > 1:
            # time-major: read by i-slabs
            ds = {n: f[f"L0/{n}"] for n in sc.dataset_names(cfg)}
            hi = next(iter(ds.values())).chunks[1]
            ni = inp.shape[1]
            frames_dec = {}
            # accumulate per frame requires full frames: assemble in slabs then process per frame
            # memory: one component of the whole run per slab only
            for t in range(nt):
                frames_dec[t] = None
            dec_all = {
                n: np.lib.format.open_memmap(
                    sc.SCRATCH / f"_tall_{os.getpid()}_{n}.npy",
                    mode="w+",
                    dtype=np.float32,
                    shape=(nt,) + inp.shape[1:],
                )
                for n in ds
            }
            for i0 in range(0, ni, hi):
                for n, d in ds.items():
                    dec_all[n][:, i0 : i0 + hi] = d[:, i0 : i0 + hi]
            for t in range(nt):
                fields = {n: np.asarray(dec_all[n][t]) for n in ds}
                acc.add(t, inp.frame(t), sc.inverse(cfg, fields, st))
            for n in ds:
                p = dec_all[n].filename
                del dec_all[n]
                os.unlink(p)
        else:
            state = {}
            for t in range(nt):
                fields = read_frame_fields(f, cfg, t, state)
                acc.add(t, inp.frame(t), sc.inverse(cfg, fields, st))
    return acc.result()


def per_frame_bytes(path: Path, cfg: sc.Config, nt: int) -> np.ndarray:
    """Compressed L0 bytes attributed to each frame (time-extended chunks spread evenly)."""
    out = np.zeros(nt, np.int64)
    with h5py.File(path, "r") as f:
        for name in sc.dataset_names(cfg):
            ds = f[f"L0/{name}"]
            tch = ds.chunks[0]

            def cb(info: h5py.h5d.StoreInfo, tch: int = tch) -> None:
                t0 = info.chunk_offset[0]
                if tch == 1:
                    out[t0] += info.size
                else:  # spread time-extended chunks evenly over their frames
                    t1 = min(nt, t0 + tch)
                    out[t0:t1] += info.size // (t1 - t0)

            ds.id.chunk_iter(cb)
    return out


def phase1(
    args: tuple[dict, str, str, str, bool],
) -> tuple[dict, list[int] | None, str]:
    """Write, size and error-check one config's store (runs in a worker process)."""
    cfg_d, inp_path, tag, group, no_err = args
    global NO_ERRORS
    NO_ERRORS = no_err
    cfg = sc.Config.from_dict(cfg_d)
    st = sc.load_stats(inp_path)
    inp = sc.Input(inp_path)
    path = sc.SCRATCH / f"store_{tag}_{cfg.name}.h5"
    row = {
        "tag": tag,
        "group": group,
        "config": cfg.name,
        "quantity": cfg.quantity,
        "transform": cfg.transform,
        "codec": "/".join(map(str, cfg.codec)),
        "chunks": cfg.chunks,
        "order": cfg.order,
        "interleave": cfg.interleave,
        "temporal": cfg.temporal,
        "deadband": cfg.deadband,
        "delta_k": cfg.delta_k,
    }
    try:
        enc = write_store(cfg, inp, st, path)
        raw = inp.nt * int(np.prod(inp.shape[1:])) * 4 * 3
        with h5py.File(path, "r") as f:
            stored = sum(
                f[f"L0/{n}"].id.get_storage_size() for n in sc.dataset_names(cfg)
            )
            ch = f[f"L0/{sc.dataset_names(cfg)[0]}"].chunks
            nch = sum(
                sc.n_chunks(f[f"L0/{n}"].shape, f[f"L0/{n}"].chunks)
                for n in sc.dataset_names(cfg)
            )
            for lvl in range(1, cfg.levels):
                row[f"L{lvl}_MB"] = (
                    sum(
                        f[f"L{lvl}/{n}"].id.get_storage_size()
                        for n in sc.dataset_names(cfg)
                    )
                    / 1e6
                )
                row[f"L{lvl}_chunks"] = "x".join(
                    map(str, f[f"L{lvl}/{sc.dataset_names(cfg)[0]}"].chunks)
                )
        row.update(
            chunk_shape="x".join(map(str, ch)),
            n_chunks=nch,
            raw_MB=raw / 1e6,
            stored_MB=stored / 1e6,
            file_MB=path.stat().st_size / 1e6,
            ratio_vs_f32xyz=raw / stored,
            bits_per_value=stored
            * 8
            / (raw / 4 / 3 * (len(sc.dataset_names(cfg)) if not cfg.interleave else 3)),
            encode_MBps=raw / 1e6 / enc,
            encode_load=sc.load_avg(),
        )
        pf = per_frame_bytes(path, cfg, inp.nt)
        if not NO_ERRORS:
            row.update(error_pass(cfg, inp, st, path))
        row["ok"] = True
        if stored > BIG_STORE:
            path.unlink()  # too big to keep for the timing phase; it is rewritten on a frame subset
        return row, pf.tolist(), str(path)
    except Exception:  # noqa: BLE001 - one failing config must not kill the run; traceback is recorded
        row["ok"] = False
        row["error"] = traceback.format_exc()[-800:]
        return row, None, str(path)
    finally:
        inp.close()


# =========================================================================== timing
class Reader:
    """Both read paths for one store: libhdf5 pipeline (h5py) and direct chunks + threads."""

    def __init__(self, path: str | Path, cfg: sc.Config, threads: int = 8) -> None:
        """Open the store and build a direct chunk table for every dataset."""
        self.path, self.cfg = Path(path), cfg
        self.f = h5py.File(path, "r")
        self.mm = sc.open_mmap(self.path)
        self.tables = {}
        self.pool = ThreadPoolExecutor(threads)
        self.direct_ok = True
        self.index_s = 0.0
        for key in self.f:
            for name in self.f[key]:
                try:
                    tab = sc.ChunkTable(self.f[f"{key}/{name}"], self.mm)
                    self.index_s += tab.build_s
                    self.tables[(key, name)] = tab
                except ValueError:
                    self.direct_ok = False

    def close(self) -> None:
        """Release the thread pool, mmap and HDF5 file."""
        self.pool.shutdown()
        self.tables = {}
        self.mm.close()
        self.f.close()

    # --- h5py
    def h5_frame(self, lvl: int, t: int) -> dict[str, np.ndarray]:
        """Read frame t of level lvl through libhdf5."""
        return {n: self.f[f"L{lvl}/{n}"][t] for n in sc.dataset_names(self.cfg)}

    # --- direct
    def direct_region(
        self,
        lvl: int,
        name: str,
        sel: tuple[slice, ...],
        threads: bool = True,
    ) -> np.ndarray:
        """sel: tuple of 4 slices (t, a, b, c) [+ component axis whole]. Decodes intersecting chunks."""
        tab = self.tables[(f"L{lvl}", name)]
        lo = [s.start for s in sel]
        hi = [s.stop for s in sel]
        out = np.empty(
            tuple(h - l for l, h in zip(lo, hi)) + tab.shape[4:], tab.dec.dtype
        )
        ranges = [
            range(l // c, (h - 1) // c + 1) for l, h, c in zip(lo, hi, tab.chunks)
        ]
        idxs = [
            (a, b, c, d) + ((0,) if len(tab.chunks) == 5 else ())
            for a in ranges[0]
            for b in ranges[1]
            for c in ranges[2]
            for d in ranges[3]
        ]

        def work(idx: tuple[int, ...]) -> None:
            a = tab.dec.decode(tab.raw(idx))
            csl = tab.chunk_slices(idx)
            src, dst = [], []
            for s, l, h in zip(csl[:4], lo, hi):
                s0, s1 = max(s.start, l), min(s.stop, h)
                src.append(slice(s0 - s.start, s1 - s.start))
                dst.append(slice(s0 - l, s1 - l))
            out[tuple(dst)] = a[tuple(src)]

        if threads and len(idxs) > 1:
            list(self.pool.map(work, idxs))
        else:
            for i in idxs:
                work(i)
        return out

    def direct_frame(
        self, lvl: int, t: int, threads: bool = True
    ) -> dict[str, np.ndarray]:
        """Read frame t of level lvl via the direct chunk tables."""
        res = {}
        for n in sc.dataset_names(self.cfg):
            shp = self.f[f"L{lvl}/{n}"].shape
            res[n] = self.direct_region(
                lvl,
                n,
                (slice(t, t + 1),) + tuple(slice(0, s) for s in shp[1:4]),
                threads,
            )
        return res


def time_patterns(
    path: Path, cfg: sc.Config, nt: int, levels: int, repeats: int = 3
) -> list[dict]:
    """Time access patterns A (frame), B (plane), C (series) and D (cold seek)."""
    rows = []
    rd = Reader(path, cfg)
    load = sc.load_avg()
    frames = sorted({int(x) for x in np.linspace(nt * 0.2, nt * 0.8, 5)})
    names = sc.dataset_names(cfg)
    key_k = int(cfg.temporal[3:]) if cfg.temporal.startswith("key") else 1
    post = (lambda a: sc.int_delta_k(a, inverse=True)) if cfg.delta_k else (lambda a: a)

    def rec(
        pattern: str, mode: str, lvl: int, tmin: float, tmed: float, extra: str = ""
    ) -> None:
        rows.append(
            {
                "pattern": pattern,
                "mode": mode,
                "level": lvl,
                "ms_min": tmin * 1e3,
                "ms_med": tmed * 1e3,
                "note": extra,
                "load": load,
            }
        )

    tall = rd.f[f"L0/{names[0]}"].chunks[0] == nt and nt > 1
    for lvl in range(levels):
        if tall and lvl == 0:
            # A for a time-major store: one frame needs every chunk
            tmin, tmed, _ = sc.timeit(
                lambda: [post(rd.f[f"L0/{n}"][frames[0]]) for n in names], repeats=3
            )
            rec(
                "A",
                "h5py_1t",
                0,
                tmin,
                tmed,
                "time-major: whole store decoded per frame",
            )
            continue

        def h5_a(lvl: int = lvl) -> None:
            for t in frames:
                for a in rd.h5_frame(lvl, t).values():
                    post(a)

        tmin, tmed, _ = sc.timeit(h5_a, repeats=repeats)
        rec("A", "h5py_1t", lvl, tmin / len(frames), tmed / len(frames))
        if rd.direct_ok:
            for thr, mode in ((False, "direct_1t"), (True, "direct_8t")):

                def direct_a(thr: bool = thr, lvl: int = lvl) -> None:
                    for t in frames:
                        for a in rd.direct_frame(lvl, t, thr).values():
                            post(a)

                tmin, tmed, _ = sc.timeit(direct_a, repeats=repeats)
                rec("A", mode, lvl, tmin / len(frames), tmed / len(frames))
    if tall:
        pass
    shp = rd.f[f"L0/{names[0]}"].shape
    if cfg.order == "tkij":
        ni, nj, nk = shp[2], shp[3], shp[1]
    else:
        ni, nj, nk = shp[1:4]
    t = frames[2]
    planes = {
        "i": (ni // 2, None, None),
        "j": (None, nj // 2, None),
        "k0": (None, None, 0),
        "k": (None, None, nk // 3),
    }
    if not tall:
        for pname, (pi, pj, pk) in planes.items():

            def sel(
                pi: int | None = pi, pj: int | None = pj, pk: int | None = pk
            ) -> tuple[slice, ...]:
                s = [
                    slice(t, t + 1),
                    slice(pi, pi + 1) if pi is not None else slice(0, ni),
                    slice(pj, pj + 1) if pj is not None else slice(0, nj),
                    slice(pk, pk + 1) if pk is not None else slice(0, nk),
                ]
                if cfg.order == "tkij":
                    s = [s[0], s[3], s[1], s[2]]
                return tuple(s)

            if key_k > 1 or cfg.delta_k:
                continue  # plane reads need whole chains/rows; covered by A
            tmin, tmed, _ = sc.timeit(
                lambda: [rd.f[f"L0/{n}"][sel()] for n in names], repeats=repeats
            )
            rec("B", "h5py_1t", 0, tmin, tmed, f"plane {pname}")
            if rd.direct_ok:
                tmin, tmed, _ = sc.timeit(
                    lambda: [rd.direct_region(0, n, sel()) for n in names],
                    repeats=repeats,
                )
                rec("B", "direct_8t", 0, tmin, tmed, f"plane {pname}")
    # C: series at one node, all frames
    node = (ni // 2, nj // 2, nk // 4)
    s = (
        slice(0, nt),
        slice(node[0], node[0] + 1),
        slice(node[1], node[1] + 1),
        slice(node[2], node[2] + 1),
    )
    if cfg.order == "tkij":
        s = (s[0], s[3], s[1], s[2])
    if not cfg.delta_k:
        tmin, tmed, _ = sc.timeit(
            lambda: [rd.f[f"L0/{n}"][s] for n in names], repeats=3
        )
        rec("C", "h5py_1t", 0, tmin, tmed, f"{nt} frames")
        if rd.direct_ok:
            tmin, tmed, _ = sc.timeit(
                lambda: [rd.direct_region(0, n, s) for n in names], repeats=3
            )
            rec("C", "direct_8t", 0, tmin, tmed, f"{nt} frames")
    rd.close()
    # D: cold random seek: evict the file's pages, open, read one frame (worst case of a key chain)
    rng = np.random.default_rng(0)
    tsel = [int(x) for x in rng.integers(0, nt, 5)]
    if key_k > 1:
        tsel = [min(nt - 1, (x // key_k) * key_k + key_k - 1) for x in tsel]
    ts_h5, ts_d, ts_open = [], [], []
    for tt in tsel:
        sc.drop_file_cache(path)
        t0 = time.perf_counter()
        f = h5py.File(path, "r")
        for n in names:
            for u in range((tt // key_k) * key_k, tt + 1):
                post(f[f"L0/{n}"][u])
        f.close()
        ts_h5.append(time.perf_counter() - t0)
        sc.drop_file_cache(path)
        t0 = time.perf_counter()
        r2 = Reader(path, cfg)
        t1 = time.perf_counter()
        if r2.direct_ok and not tall:
            for u in range((tt // key_k) * key_k, tt + 1):
                for n, a in r2.direct_frame(0, u).items():
                    post(a)
        t2 = time.perf_counter()
        r2.close()
        ts_open.append(t1 - t0)
        ts_d.append(t2 - t1)
    rec(
        "D",
        "h5py_1t_cold",
        0,
        min(ts_h5),
        float(np.median(ts_h5)),
        "open+frame, page cache dropped (fadvise)",
    )
    rec(
        "D",
        "open_index",
        0,
        min(ts_open),
        float(np.median(ts_open)),
        "open + chunk_iter table, cold",
    )
    if not tall:
        rec(
            "D",
            "direct_8t_cold",
            0,
            min(ts_d),
            float(np.median(ts_d)),
            "frame after table, cold pages",
        )
    return rows


# =========================================================================== main
def main() -> None:
    """Run phase 1 (write/size/errors) in parallel, then phase 2 timing serially."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=sc.REF_SSI)
    ap.add_argument("--group", required=True, help="|".join(GROUPS) + "|stress|custom")
    ap.add_argument("--names", default="")
    ap.add_argument("--tag", default="real")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument(
        "--no-errors",
        action="store_true",
        help="skip the error pass (large synthetic inputs)",
    )
    a = ap.parse_args()
    global NO_ERRORS
    NO_ERRORS = a.no_errors
    allc = all_configs()
    if a.group == "stress":
        cfgs = [allc[n][1] for n in G1_STRESS_NAMES]
    elif a.names:
        cfgs = [allc[n][1] for n in a.names.split(",")]
    else:
        cfgs = GROUPS[a.group]
    sc.RESULTS.mkdir(exist_ok=True, parents=True)
    sc.SCRATCH.mkdir(exist_ok=True, parents=True)
    out_csv = sc.RESULTS / f"{a.tag}_{a.group}.csv"
    out_pf = sc.RESULTS / f"{a.tag}_{a.group}_perframe.json"
    out_tm = sc.RESULTS / f"{a.tag}_{a.group}_timing.csv"
    st = sc.load_stats(a.input)
    nt = st["shape"][0]
    rows, pfs, paths = [], {}, {}
    jobs = [(asdict(c), str(a.input), a.tag, a.group, a.no_errors) for c in cfgs]
    with ProcessPoolExecutor(a.workers) as ex:
        for row, pf, path in ex.map(phase1, jobs):
            print(
                f"[{row['config']}] ok={row['ok']} ratio={row.get('ratio_vs_f32xyz', float('nan')):.2f} "
                f"hmag_lv_p999={row.get('hmag_lv_p999')} {row.get('error', '')}",
                flush=True,
            )
            rows.append(row)
            if pf is not None:
                pfs[row["config"]] = pf
            paths[row["config"]] = path
    _write_csv(out_csv, rows)
    out_pf.write_text(json.dumps(pfs))
    trows = []
    if not a.no_timing:
        for c in cfgs:
            p = Path(paths[c.name])
            tnt, note = nt, ""
            if not p.exists():
                # rewrite on a frame subset for timing only
                inp = sc.Input(a.input)
                t0 = min(SUBSET_T0, max(0, nt - SUBSET_N))
                sub = sc.SubInput(inp, t0, min(SUBSET_N, nt))
                write_store(c, sub, st, p)
                sub.close()
                tnt, note = sub.nt, f"subset {sub.nt} frames"
            try:
                for r in time_patterns(p, c, tnt, c.levels):
                    if note:
                        r["note"] = (r.get("note", "") + "; " + note).strip("; ")
                    r.update(config=c.name, tag=a.tag)
                    trows.append(r)
                print(f"[{c.name}] timed", flush=True)
            except Exception:  # noqa: BLE001 - one failing config must not kill the run; traceback is printed
                print(
                    f"[{c.name}] timing failed\n{traceback.format_exc()[-600:]}",
                    flush=True,
                )
            if not a.keep:
                p.unlink()
            _write_csv(out_tm, trows)
    elif not a.keep:
        for p in paths.values():
            Path(p).unlink(missing_ok=True)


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
