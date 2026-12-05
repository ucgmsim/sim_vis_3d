#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "h5py", "hdf5plugin"]
# ///
"""Cross-check the volume output against receivers recorded at volume grid nodes.

UNITS: with an SRF / rupturehdf5 source SW4's solution u is ground VELOCITY (m/s).
So the receivers requested with variables=displacement (GRIDC_disp, GRIDC4km_disp)
hold velocity, and variables=velocity (GRIDC_vel) holds acceleration (m/s^2).

- GRIDC_disp / GRIDC4km_disp (u = velocity, every time step) vs vol_ref.ssi at
  ssi index (80, 80, 0) / (80, 80, 20): confirms the volume is SW4's u, the frame
  times t_n = (n+1)*dumpInterval*dt, the [t, i, j, k] axis order and the x/y/z
  component order and sign.
- GRIDC_vel (du/dt = acceleration, every time step) vs the time derivative of the
  0.1 s volume frames by 2nd- and 4th-order central differences: how well a viewer
  can get acceleration from the stored frames (and, by the same token, how much
  0.1 s sampling resolves the signal).
- Velocity-is-velocity check: late-time |u| / peak |u| near the fault (velocity
  returns to ~0; displacement would keep the static offset) and the time integral
  of the frames (= displacement, with a static offset near the fault).
- The same for the ZFP-compressed files.

Usage (from sw4_case/): scripts/check_receivers.py output results/receiver_check.json
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sw4io import SSIVolume, read_usgs  # noqa: E402

DUMP_INTERVAL = 4
NODE_SURF = (80, 80, 0)  # x = 6000 + 80*200 = 22000, y = 22000, z = 0
NODE_4KM = (80, 80, 20)  # z = 4000


def sample_at(rec: np.ndarray, times: np.ndarray) -> np.ndarray:
    idx = np.rint(times / (rec[1, 0] - rec[0, 0])).astype(int)
    assert np.allclose(rec[idx, 0], times, atol=1e-6), "receiver times do not align with frames"
    return rec[idx, 1:]


def main(outdir: Path, out: Path) -> None:
    res = {}
    for name in ["vol_ref", "vol_zfp_acc1e-4", "vol_zfp_acc1e-3"]:
        vol = SSIVolume(outdir / f"{name}.ssi")
        t = vol.frame_times(DUMP_INTERVAL)
        r = {"frame_times_first_last": [float(t[0]), float(t[-1])], "n_frames": int(len(t))}
        for recname, node in [("GRIDC_disp", NODE_SURF), ("GRIDC4km_disp", NODE_4KM)]:
            rec = read_usgs(outdir / f"{recname}.txt")  # SW4 u = velocity (m/s)
            v_rec = sample_at(rec, t)
            v_vol = np.stack([vol.f[f"vel_{c} ijk layout"][:, node[0], node[1], node[2]] for c in range(3)], axis=1)
            peak = np.abs(v_rec).max()
            r[recname] = {"quantity": "velocity (SW4 u)", "peak_m_s": float(peak),
                          "max_abs_diff_over_peak": float(np.abs(v_vol - v_rec).max() / peak)}
        # time derivative of the frames vs the recorded du/dt (= acceleration)
        rec = read_usgs(outdir / "GRIDC_vel.txt")
        v = np.stack([vol.f[f"vel_{c} ijk layout"][:, NODE_SURF[0], NODE_SURF[1], 0] for c in range(3)], axis=1)
        v = np.vstack([np.zeros((1, 3)), v])  # prepend the (zero) t=0 frame
        tt = np.concatenate([[0.0], t])
        h = tt[1] - tt[0]
        a2 = (v[2:] - v[:-2]) / (2 * h)
        a4 = (-v[4:] + 8 * v[3:-1] - 8 * v[1:-3] + v[:-4]) / (12 * h)
        a_rec2 = sample_at(rec, tt[1:-1])
        a_rec4 = sample_at(rec, tt[2:-2])
        apeak = np.abs(rec[:, 1:]).max()
        r["acceleration_from_frames"] = {
            "acc_peak_m_s2": float(apeak),
            "central2_max_err_over_peak": float(np.abs(a2 - a_rec2).max() / apeak),
            "central4_max_err_over_peak": float(np.abs(a4 - a_rec4).max() / apeak),
            "central4_rms_err_over_peak": float(np.sqrt(np.mean((a4 - a_rec4) ** 2)) / apeak),
        }
        # velocity-not-displacement evidence on a 10 x 10 patch of near-fault surface nodes
        u = np.stack([vol.f[f"vel_{c} ijk layout"][:, 60:110:5, 60:110:5, 0] for c in range(3)])
        peak = np.abs(u).max(axis=1)
        r["near_fault_surface"] = {
            "median_final_over_peak": float(np.median(np.abs(u[:, -1]) / peak)),
            "max_abs_time_integral_at_end_m": float(np.abs(u.sum(axis=1) * h).max()),
        }
        res[name] = r
        print(name, json.dumps(r, indent=1))
        vol.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
