#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "h5py", "hdf5plugin"]
# ///
"""ZFP compression study on the uncompressed SW4 ssioutput volume.

UNITS: the field u is ground VELOCITY in m/s (SRF / rupturehdf5 source; see
README). Errors are reported relative to the peak |u| (= PGV over the volume);
"ddt_*" entries are for du/dt (= acceleration) from 4th-order central differences
of the 0.1 s frames, a sensitive check of the error's temporal roughness.

1. Measures the ZFP files SW4 itself wrote (zfp-accuracy=1e-3, 1e-4 m/s):
   compression ratio (overall and per 10-frame time block, from HDF5 chunk
   sizes) and error against the uncompressed float32 reference.
2. Offline sweep with hdf5plugin's ZFP filter (same H5Z-ZFP filter id 32013, same
   chunk shape as SW4 used) at accuracy tolerances relative to the global peak
   |u|, plus fixed-rate / fixed-precision and lossless (reversible) modes: ratio,
   error, per-block ratio, encode/decode time.
3. The same for |u| (magnitude only) and for 2x / 4x spatially decimated volumes,
   which feed the production storage projection.
4. Chunk layout: the same accuracy settings with per-frame cubic chunks
   (1|2|10 frames x 16^3 / 32^3 / 64^3) instead of SW4's (10, 80, 52, 71), i.e.
   the layout a chunked viewer store wants.

Streams over 10-frame time slabs (= SW4's time chunk, so every chunk layout
tested here tiles a slab exactly and the stored sizes equal those of compressing
the whole array). Memory stays well under 1 GB. The d/dt error uses centres
inside each slab only (frames 2..7 of every 10). State is pickled after every
slab, so a rerun resumes (systemd-oomd on the workstation kills jobs under
memory pressure).

Usage (from sw4_case/): scripts/zfp_study.py output results/zfp_study.json
"""

import json
import os
import pickle
import sys
import time
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sw4io import SSIVolume  # noqa: E402

DUMP_INTERVAL = 4  # from sw4_case.in


def ddt_4th(u: np.ndarray, dt: float) -> np.ndarray:
    """4th-order central difference along axis 0 (drops 2 frames at each end)."""
    return (-u[4:] + 8 * u[3:-1] - 8 * u[1:-3] + u[:-4]) / (12 * dt)


class ErrAcc:
    """Streaming error statistics of dec vs ref over consecutive time slabs."""

    def __init__(self, dt_frame: float):
        self.dt = dt_frame
        self.peak = self.max_err = self.sq = 0.0
        self.n = 0
        self.frame_peak: list[float] = []
        self.frame_err: list[float] = []
        self.vpeak = self.verr = self.vsq = 0.0
        self.nv = 0

    def add(self, ref: np.ndarray, dec: np.ndarray) -> None:
        r = ref.astype(np.float64)
        d = dec.astype(np.float64)
        e = np.abs(d - r)
        self.peak = max(self.peak, float(np.abs(r).max()))
        self.max_err = max(self.max_err, float(e.max()))
        self.sq += float((e**2).sum())
        self.n += e.size
        self.frame_peak += np.abs(r).reshape(len(r), -1).max(axis=1).tolist()
        self.frame_err += e.reshape(len(e), -1).max(axis=1).tolist()
        del e
        # d/dt only for centres inside the slab (frames 2..7 of each 10-frame slab):
        # carrying a 4-frame halo per accumulator would make the resume state ~2 GB.
        if len(r) >= 5:
            vr, vd = ddt_4th(r, self.dt), ddt_4th(d, self.dt)
            ve = np.abs(vd - vr)
            self.vpeak = max(self.vpeak, float(np.abs(vr).max()))
            self.verr = max(self.verr, float(ve.max()))
            self.vsq += float((ve**2).sum())
            self.nv += ve.size

    def result(self) -> dict:
        rms = (self.sq / self.n) ** 0.5
        fp, fe = np.array(self.frame_peak), np.array(self.frame_err)
        loud = fp > 0.01 * fp.max()
        return {
            "peak": self.peak,
            "max_abs_err": self.max_err,
            "rms_err": rms,
            "max_err_over_peak": self.max_err / self.peak,
            "rms_err_over_peak": rms / self.peak,
            "max_frame_relerr_loud_frames": float((fe[loud] / fp[loud]).max()),
            "ddt_peak": self.vpeak,
            "ddt_max_err_over_ddt_peak": self.verr / self.vpeak,
            "ddt_rms_err_over_ddt_peak": (self.vsq / self.nv) ** 0.5 / self.vpeak,
        }


def drop_cache(path: Path) -> None:
    """Drop the page cache of a file we have streamed (keeps memory pressure down)."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def compress_roundtrip(a: np.ndarray, chunks, filt):
    """Compress `a` into an in-memory HDF5 file; return stored bytes, decoded array, enc/dec s."""
    chunks = tuple(min(c, s) for c, s in zip(chunks, a.shape))
    with h5py.File("mem.h5", "w", driver="core", backing_store=False) as f:
        t0 = time.perf_counter()
        d = f.create_dataset("a", data=a, chunks=chunks, **filt)
        f.flush()
        t1 = time.perf_counter()
        stored = d.id.get_storage_size()
        t2 = time.perf_counter()
        b = d[()]
        t3 = time.perf_counter()
    return stored, b, t1 - t0, t3 - t2


def main(outdir: Path, result_path: Path) -> None:
    ref = SSIVolume(outdir / "vol_ref.ssi")
    nt, ni, nj, nk = ref.shape
    dt_frame = DUMP_INTERVAL * ref.dt
    raw_c = nt * ni * nj * nk * 4  # float32 bytes per component
    res: dict = {"shape": [nt, ni, nj, nk], "dt_frame_s": dt_frame, "raw_bytes_per_component": raw_c}

    with h5py.File(outdir / "vol_zfp_acc1e-4.ssi") as f:
        chunks = f["vel_0 ijk layout"].chunks
    res["sw4_chunks"] = list(chunks)
    T = chunks[0]  # 10 frames
    slabs = [(s, min(s + T, nt)) for s in range(0, nt, T)]
    nblock = len(slabs)
    raw_block = [(b - a) * ni * nj * nk * 4 for a, b in slabs]  # per component
    res["block_start_times_s"] = [(a + 1) * dt_frame for a, _ in slabs]

    state_path = result_path.with_suffix(".state.pkl")
    state = pickle.loads(state_path.read_bytes()) if state_path.exists() else {}
    if "peaks" in state:
        peaks, mpeak, frame_peak = state["peaks"], state["mpeak"], state["frame_peak"]
        slabs_pass1 = []
    else:
        peaks, mpeak, frame_peak = [0.0, 0.0, 0.0], 0.0, []
        slabs_pass1 = slabs
    # Pass 1: peaks (components and magnitude)
    for a, b in slabs_pass1:
        m2 = np.zeros((b - a, ni, nj, nk), np.float32)
        fp = np.zeros(b - a)
        for c in range(3):
            u = ref.component(c, slice(a, b))
            peaks[c] = max(peaks[c], float(np.abs(u).max()))
            fp = np.maximum(fp, np.abs(u).reshape(b - a, -1).max(axis=1))
            m2 += u * u
        mpeak = max(mpeak, float(np.sqrt(m2.max())))
        frame_peak += fp.tolist()
        drop_cache(outdir / "vol_ref.ssi")
    state.update(peaks=peaks, mpeak=mpeak, frame_peak=frame_peak)
    peak = max(peaks)
    res.update(peak_abs_per_component_m_s=peaks, peak_abs_m_s=peak, frame_peak_m_s=frame_peak)
    print(f"shape {ref.shape}, chunks {chunks}, peak |u_c| = {peaks}, peak |u| = {mpeak}", flush=True)

    settings = {
        "acc_1e-2_peak": dict(**hdf5plugin.Zfp(accuracy=1e-2 * peak)),
        "acc_1e-3_peak": dict(**hdf5plugin.Zfp(accuracy=1e-3 * peak)),
        "acc_1e-4_peak": dict(**hdf5plugin.Zfp(accuracy=1e-4 * peak)),
        "acc_1e-5_peak": dict(**hdf5plugin.Zfp(accuracy=1e-5 * peak)),
        "rate_4": dict(**hdf5plugin.Zfp(rate=4)),
        "rate_8": dict(**hdf5plugin.Zfp(rate=8)),
        "precision_16": dict(**hdf5plugin.Zfp(precision=16)),
        "reversible": dict(**hdf5plugin.Zfp(reversible=True)),
    }
    res["settings_abs_accuracy_m_s"] = {f"acc_{r:.0e}_peak".replace("e-0", "e-"): r * peak
                                        for r in [1e-2, 1e-3, 1e-4, 1e-5]}
    chunk_layouts = [(1, 16), (1, 32), (1, 64), (2, 16), (2, 32), (10, 32)]
    rels = [1e-3, 1e-4]

    # accumulators: [component] -> ErrAcc; stored bytes per block per component
    sw4_tags = ["acc1e-3", "acc1e-4"]
    sw4_files = {t: h5py.File(outdir / f"vol_zfp_{t}.ssi") for t in sw4_tags}
    if "acc" not in state:
        state["acc"] = dict(
            next_slab=0,
            acc_sw4={t: [ErrAcc(dt_frame) for _ in range(3)] for t in sw4_tags},
            acc_off={k: [ErrAcc(dt_frame) for _ in range(3)] for k in settings},
            stored_off={k: np.zeros((3, nblock)) for k in settings},
            time_off={k: [0.0, 0.0] for k in settings},
            mag_acc={r: ErrAcc(dt_frame) for r in [1e-2, 1e-3, 1e-4]},
            mag_stored={r: np.zeros(nblock) for r in [1e-2, 1e-3, 1e-4]},
            dec_stored={(s, r): [0, 0] for s in (2, 4) for r in rels},  # raw, stored
            chunk_res={(t, s, r): {"stored": 0, "enc_s": 0.0, "dec_s": 0.0, "max_abs_err": 0.0}
                       for t, s in chunk_layouts for r in rels},
        )
        state_path.write_bytes(pickle.dumps(state))
    A = state["acc"]
    acc_sw4, acc_off, stored_off, time_off = A["acc_sw4"], A["acc_off"], A["stored_off"], A["time_off"]
    mag_acc, mag_stored, dec_stored, chunk_res = A["mag_acc"], A["mag_stored"], A["dec_stored"], A["chunk_res"]

    t_start = time.perf_counter()
    for bi, (a, b) in enumerate(slabs):
        if bi < A["next_slab"]:
            continue
        m2 = np.zeros((b - a, ni, nj, nk), np.float32)
        for c in range(3):
            u = ref.component(c, slice(a, b))
            m2 += u * u
            # 1. SW4-written
            for t in sw4_tags:
                acc_sw4[t][c].add(u, sw4_files[t][f"vel_{c} ijk layout"][a:b])
            # 2. offline sweep, SW4 chunk shape
            for k, filt in settings.items():
                st, dec, te, td = compress_roundtrip(u, chunks, filt)
                stored_off[k][c, bi] = st
                time_off[k][0] += te
                time_off[k][1] += td
                acc_off[k][c].add(u, dec)
            # 3. decimation
            for s in (2, 4):
                ud = np.ascontiguousarray(u[:, ::s, ::s, ::s])
                for r in rels:
                    st, *_ = compress_roundtrip(ud, chunks, dict(**hdf5plugin.Zfp(accuracy=r * peak)))
                    dec_stored[(s, r)][0] += ud.nbytes
                    dec_stored[(s, r)][1] += st
            # 4. chunk layouts
            for (tc, s) in chunk_layouts:
                for r in rels:
                    st, dec, te, td = compress_roundtrip(u, (tc, s, s, s), dict(**hdf5plugin.Zfp(accuracy=r * peak)))
                    cr = chunk_res[(tc, s, r)]
                    cr["stored"] += st
                    cr["enc_s"] += te
                    cr["dec_s"] += td
                    cr["max_abs_err"] = max(cr["max_abs_err"], float(np.abs(dec - u).max()))
        mag = np.sqrt(m2)
        del m2
        for r in mag_acc:
            st, dec, *_ = compress_roundtrip(mag, chunks, dict(**hdf5plugin.Zfp(accuracy=r * mpeak)))
            mag_stored[r][bi] = st
            mag_acc[r].add(mag, dec)
        for p in ["vol_ref.ssi"] + [f"vol_zfp_{t}.ssi" for t in sw4_tags]:
            drop_cache(outdir / p)
        A["next_slab"] = bi + 1
        tmp = state_path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(state))
        tmp.replace(state_path)
        print(f"slab {bi + 1}/{nblock} done, {time.perf_counter() - t_start:.0f} s", flush=True)

    # --- collect
    res["sw4_written"] = {}
    for t in sw4_tags:
        comps = []
        for c in range(3):
            d = sw4_files[t][f"vel_{c} ijk layout"]
            e = acc_sw4[t][c].result()
            by_t: dict[int, int] = {}
            for idx in range(d.id.get_num_chunks()):
                info = d.id.get_chunk_info(idx)
                by_t[info.chunk_offset[0]] = by_t.get(info.chunk_offset[0], 0) + info.size
            blocks = [by_t[k] for k in sorted(by_t)]
            e.update(stored_bytes=d.id.get_storage_size(), ratio=raw_c / d.id.get_storage_size(), block_stored=blocks)
            comps.append(e)
        sw4_files[t].close()
        p = outdir / f"vol_zfp_{t}.ssi"
        blocks3 = np.sum([cc["block_stored"] for cc in comps], axis=0)
        res["sw4_written"][t] = {
            "components": comps,
            "file_bytes": p.stat().st_size,
            "ratio_file": 3 * raw_c / p.stat().st_size,
            "ratio_3comp": 3 * raw_c / sum(cc["stored_bytes"] for cc in comps),
            "block_ratio_3comp": (3 * np.array(raw_block) / blocks3).tolist(),
        }
        print(f"SW4 {t}: ratio {res['sw4_written'][t]['ratio_3comp']:.1f}, "
              f"max err/peak {max(cc['max_err_over_peak'] for cc in comps):.2e}, "
              f"d/dt max err/peak {max(cc['ddt_max_err_over_ddt_peak'] for cc in comps):.2e}")

    res["offline"] = {}
    for k in settings:
        comps = [acc_off[k][c].result() for c in range(3)]
        for c in range(3):
            comps[c].update(stored_bytes=float(stored_off[k][c].sum()), ratio=raw_c / stored_off[k][c].sum())
        res["offline"][k] = {
            "components": comps,
            "ratio_3comp": 3 * raw_c / stored_off[k].sum(),
            "block_ratio_3comp": (3 * np.array(raw_block) / stored_off[k].sum(axis=0)).tolist(),
            "enc_s_3comp": time_off[k][0],
            "dec_s_3comp": time_off[k][1],
        }
        print(f"{k:14s}: ratio {res['offline'][k]['ratio_3comp']:7.1f} "
              f"max err/peak {max(cc['max_err_over_peak'] for cc in comps):.2e} "
              f"rms err/peak {max(cc['rms_err_over_peak'] for cc in comps):.2e} "
              f"d/dt max err/peak {max(cc['ddt_max_err_over_ddt_peak'] for cc in comps):.2e} "
              f"enc {time_off[k][0]:.1f}s dec {time_off[k][1]:.1f}s")

    res["magnitude"] = {"peak_m_s": mpeak}
    for r in mag_acc:
        e = mag_acc[r].result()
        e.update(ratio=raw_c / mag_stored[r].sum(), block_ratio=(np.array(raw_block) / mag_stored[r]).tolist())
        res["magnitude"][f"acc_{r:.0e}_peak"] = e
        print(f"|u| acc {r:.0e}*peak: ratio {e['ratio']:.1f}, max err/peak {e['max_err_over_peak']:.2e}")

    res["decimated"] = {}
    for (s, r), (raw, st) in dec_stored.items():
        res["decimated"][f"{s}x_acc_{r:.0e}_peak"] = {"ratio_3comp": raw / st, "raw_bytes": raw}
        print(f"decimated {s}x acc {r:.0e}: ratio {raw / st:.1f}")

    res["chunk_layout"] = {}
    for (tc, s, r), cr in chunk_res.items():
        key = f"chunks_{tc}x{s}^3_acc_{r:.0e}_peak"
        cr.update(ratio_3comp=3 * raw_c / cr["stored"], max_err_over_peak=cr["max_abs_err"] / peak,
                  n_chunks_per_component=int(np.prod([-(-n // m) for n, m in zip((nt, ni, nj, nk), (tc, s, s, s))])))
        res["chunk_layout"][key] = cr
        print(f"{key}: ratio {cr['ratio_3comp']:.1f}, max err/peak {cr['max_err_over_peak']:.2e}, "
              f"enc {cr['enc_s']:.1f}s dec {cr['dec_s']:.1f}s (3 comps)")

    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(res, indent=1))
    state_path.unlink()
    print("wrote", result_path)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
