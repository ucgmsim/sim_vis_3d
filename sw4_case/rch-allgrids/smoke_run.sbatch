#!/bin/bash -e
#SBATCH --job-name=simvis3d_allgrids_smoke_run
#SBATCH --account=rch-quakecore
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=200G
#SBATCH --output=/scratch/jobs/jfa92/sim_vis_3d/allgrids/logs/%x-%j.out
# The last job of the 4-submission budget (595522/595523 failed at link, 595524 built the binary
# but looked for it in the wrong place): (1) 4 s smoke run of the parent grid stack with both
# ssioutput commands; (2) gate.py: structure and interface-z checks of all_mag.ssi, cfl and
# dumpInterval for exact 0.1 s frames, run/run.in (parent stack, or the fallback stack if the
# two-curvilinear-grid output is wrong); (3) the 90 s production run.
# The 1:00 limit keeps the worst case at 96 core-hours.
source /scratch/jobs/jfa92/sim_vis_3d/allgrids/env.sh
SW4=/scratch/jobs/jfa92/sim_vis_3d/sw4-allgrids/build/bin/sw4
echo "SW4=$SW4"; date
cd "$WORK/smoke"
run_sw4 smoke.in sw4_smoke.log || echo "smoke run exited with $?"
date; du -sh output_smoke || true
python3 "$WORK/gate.py" "$WORK" 90
cd "$WORK/run"
run_sw4 run.in sw4_run.log; date
du -sh output_run; ls -l output_run
