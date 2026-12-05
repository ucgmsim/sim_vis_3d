"""Redraw the parent's rupture and write it as a rupture_generator fields file.

Run inside the parent cycle's container (cycles/16/build/runner.sif, rupture-generator
e5a23c9), with the cycle's NZCVM data bound at /nzcvm:

    python draw_fields.py REALISATION.json OUTDIR

This is workflow.scripts.generate_rupture.generate_rupture (the code that drew the
parent's SRF; it draws in the NZCVM medium, so `rupture-generator realisation.toml`
alone does not reproduce it) with two changes: it writes the drawn fields with
rupture_generator.write_fields as well as the SRF, and it does not append to the
realisation's log trail. OUTDIR gets realisation.{geojson,toml,srf,h5}.
"""

import sys
from pathlib import Path

import numpy as np
from rupture_generator import generate, write_fields, write_rupture
from rupture_generator import config as rupture_config
from rupture_generator.formats.fields import RECORD_ATTRIBUTE
from rupture_generator.record import run_record
from workflow import realisations
from workflow.scripts.generate_rupture import (
    NZCVMSettings,
    nzcvm_medium,
    nzcvm_query,
    write_rupture_input,
)

realisation_ffp, outdir = Path(sys.argv[1]), Path(sys.argv[2])
srf_ffp = outdir / "realisation.srf"
rupture_ffp = srf_ffp.with_suffix(".toml")
write_rupture_input(realisation_ffp, srf_ffp.with_suffix(".geojson"), rupture_ffp)
metadata = realisations.RealisationMetadata.read_from_realisation(realisation_ffp)
settings = NZCVMSettings.read_from_realisation_or_defaults(realisation_ffp, metadata.defaults_version)
config = rupture_config.load(rupture_ffp)
scenario = rupture_config.build(config)
nodes_km = [chart.nodes[..., :2].reshape(-1, 2) for chart in scenario.realisation.values()]
drawn = generate(
    scenario.realisation,
    nzcvm_medium(nzcvm_query(settings, np.concatenate(nodes_km) * 1000.0)),
    scenario.sources,
    scenario.model,
    seed=scenario.seed,
    jump_propagation_model=scenario.jump_model,
)
record = run_record(rupture_ffp, config)
note = "medium = NZCVM (nzcvm layers less backus, below topography), not [medium]"
write_rupture(str(srf_ffp), drawn, comments=[*record.splitlines(), note])
write_fields(outdir / "realisation.h5", drawn, attrs={RECORD_ATTRIBUTE: record + "\n# " + note})
print("wrote", srf_ffp, outdir / "realisation.h5")
