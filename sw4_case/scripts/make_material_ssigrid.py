#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "h5py", "hdf5plugin"]
# ///
"""Cut SW4's material output (whole domain) to the ssioutput window, so the
material sits on exactly the same [i, j, k] nodes as the wavefield.

Sources:
- output/material_out.sfile (SW4 `sfileoutput`): the model as specified, i.e.
  the NZCVM values (identical to inputs/model.sfile to ~1e-5) -> vs, vp, rho, qs, qp.
- output/material.cycle=*.s.3Dimg (SW4 `volimage mode=s`): SW4's internal Vs after
  its attenuation adjustment (up to ~6 % higher) -> vs_sw4_internal.

Writes output/material_ssigrid.h5: float32 datasets of shape (ni, nj, nk) plus
the same header datasets as the .ssi file (grid spacing, origin, azimuth,
lon-lat origin).

Usage (from sw4_case/): scripts/make_material_ssigrid.py output/vol_ref.ssi output
"""

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from sw4io import SSIVolume, read_volimage  # noqa: E402

LAYOUT = "[i, j, k]: i along SW4 x (grid azimuth, ~north), j along y (~east), k down; same nodes as the .ssi volume"


def main(ssi_path: Path, outdir: Path) -> None:
    vol = SSIVolume(ssi_path)
    _, ni, nj, nk = vol.shape
    i0, j0, k0 = (np.asarray(vol.origin) / vol.h).round().astype(int)
    window = np.s_[i0 : i0 + ni, j0 : j0 + nj, k0 : k0 + nk]
    out = outdir / "material_ssigrid.h5"
    with h5py.File(out, "w") as f, h5py.File(outdir / "material_out.sfile") as sf:
        for name in ["ESSI xyz grid spacing", "ESSI xyz origin", "Grid azimuth", "Grid lon-lat origin"]:
            f[name] = vol.f[name][()]
        g = sf["Material_model/grid_0"]
        assert float(g.attrs["Horizontal grid size"]) == vol.h
        fields = [(n, g[s][window], u) for n, s, u in
                  [("vs", "Cs", "m/s"), ("vp", "Cp", "m/s"), ("rho", "Rho", "kg/m^3"), ("qs", "Qs", "1"), ("qp", "Qp", "1")]]
        (vfile,) = outdir.glob("material.cycle=*.s.3Dimg")  # material.cycle=<zero-padded 0>.s.3Dimg
        _, (patch,) = read_volimage(vfile)
        assert patch.h == vol.h and patch.zmin == 0.0
        fields.append(("vs_sw4_internal", patch.data[window], "m/s"))
        for name, data, units in fields:
            assert data.shape == (ni, nj, nk), (name, data.shape)
            d = f.create_dataset(name, data=data.astype(np.float32), compression="gzip", compression_opts=4)
            d.attrs["units"] = units
            d.attrs["layout"] = LAYOUT
            print(f"{name}: shape {data.shape}, min {data.min():.1f}, max {data.max():.1f} {units}")
    print("wrote", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
