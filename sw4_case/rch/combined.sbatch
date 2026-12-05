#!/bin/bash -e
#SBATCH --job-name=simvis3d_cutdown
#SBATCH --account=rch-quakecore
#SBATCH --partition=short
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
# RCH nodes have 2 hardware threads per core: 24 ranks x 4 threads = 96 physical cores = one node.
#SBATCH --mem=200G
#SBATCH --output=/scratch/jobs/jfa92/sim_vis_3d/logs/%x-%j.out
# (1) smoke_a: 4 s, no prefilter, no ssioutput, material volimages -> dt at cfl 1.3, grid layout;
# (2) smoke_b: the same with ssioutput -> per-step ssioutput overhead and the .ssi layout;
# (3) plan_run.py: cfl and dumpInterval for exact 0.1 s frames, cost estimate, run/run.in;
# (4) the 90 s production run, only if its estimate fits in the time left.
# The 1:30 limit keeps the worst case under 150 core-hours (96 cores).
source /scratch/jobs/jfa92/sim_vis_3d/env.sh
T_END=90
start=$(date +%s); limit_s=$((90 * 60))
echo "SW4=$SW4"; date
cd "$WORK/smoke"
run_sw4 smoke_a.in sw4_smoke_a.log; date
run_sw4 smoke_b.in sw4_smoke_b.log; date
du -sh output_smoke_a output_smoke_b
python3 "$WORK/plan_run.py" "$WORK" "$T_END"
est=$(python3 -c "import json; print(int(json.load(open('$WORK/run/plan.json'))['est_stepping_s']))")
left=$((limit_s - ($(date +%s) - start)))
echo "estimated stepping ${est} s, time left ${left} s"
if (( est + 600 > left )); then
    echo "NOT starting the production run: estimate does not fit"; exit 3
fi
cd "$WORK/run"
run_sw4 run.in sw4_run.log; date
du -sh output_run
