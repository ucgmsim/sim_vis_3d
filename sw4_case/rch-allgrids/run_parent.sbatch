#!/bin/bash -e
#SBATCH --job-name=simvis3d_allgrids_parent_run
#SBATCH --account=rch-quakecore
#SBATCH --partition=short
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=100G
#SBATCH --output=/scratch/jobs/jfa92/sim_vis_3d/allgrids/logs/%x-%j.out
# NOT RUN (submission budget used up). The 90 s production run on the PARENT'S grid stack
# (200 m curvilinear to ~3 km, 400 m curvilinear to 9016 m, 400 m Cartesian to 25016 m, 800 m
# Cartesian to 47416 m; 10.34 M points), which the smoke run (job 595525 step 0) validated.
# run_parent/run_parent.in = gate.py's output on that smoke (cfl 1.165991828241 -> dt 0.025 s,
# dumpInterval 4 -> frames every 0.1 s). Expected ~10 min wall (~16 core-hours), ~3 GB output.
source /scratch/jobs/jfa92/sim_vis_3d/allgrids/env.sh
SW4=/scratch/jobs/jfa92/sim_vis_3d/sw4-allgrids/build/bin/sw4
cd "$WORK/run_parent"
run_sw4 run_parent.in sw4_run.log; date
du -sh output_run; ls -l output_run
