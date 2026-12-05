#!/bin/bash -e
#SBATCH --job-name=simvis3d_smoke
#SBATCH --account=rch-quakecore
#SBATCH --partition=short
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
# RCH nodes: 2 hardware threads per core, so 24 ranks x 4 threads = 96 physical cores = one n05+/n10+ node.
#SBATCH --mem=200G
#SBATCH --output=/scratch/jobs/jfa92/sim_vis_3d/logs/%x-%j.out
# Smoke test: (1) regenerate the parent's rupture_generator fields file and check it
# reproduces the parent's SRF; (2) SW4 4 s without ssioutput (+ material volimages);
# (3) the same with ssioutput, for the per-step overhead.
source /scratch/jobs/jfa92/sim_vis_3d/env.sh
cd "$WORK"
echo "SW4=$SW4"; date

# (1) rupture fields file, as the workflow's generate_rupture task (realisation.json is a copy).
mkdir -p rupture && cd rupture
APPTAINER_BIND="$WORK,$CYCLE/build/nzcvm_data:/nzcvm" \
    apptainer exec -c "$CONTAINER" generate-rupture "$WORK/inputs/realisation.json" "$WORK/rupture/realisation.h5"
APPTAINER_BIND="$WORK" apptainer exec -c "$CONTAINER" rupture-to-srf "$WORK/rupture/realisation.h5" "$WORK/rupture/realisation.srf"
echo "SRF data lines differing from the parent's (comments excluded):"
diff <(grep -v '^#' "$CYCLE/realisation.srf") <(grep -v '^#' realisation.srf) | grep -c '^[<>]' || true
cmp <(grep -v '^#' "$CYCLE/realisation.srf") <(grep -v '^#' realisation.srf) && echo "SRF data identical"
cd "$WORK/smoke"; date

# (2), (3)
run_sw4 smoke_a.in sw4_smoke_a.log; date
run_sw4 smoke_b.in sw4_smoke_b.log; date
ls -la output_smoke_a output_smoke_b | head -40
du -sh output_smoke_a output_smoke_b
