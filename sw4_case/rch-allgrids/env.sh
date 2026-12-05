# Sourced by the sbatch scripts: the production SW4 launch environment (as sw4_case/rch/env.sh)
# with the ssioutput-all-grids build instead of the production binary.
type module &>/dev/null || source /etc/profile.d/modules.sh
module load GCC/14.3.0 OpenMPI/5.0.8-GCC-14.3.0
WORK=/scratch/jobs/jfa92/sim_vis_3d/allgrids
SW4=/scratch/jobs/jfa92/sim_vis_3d/sw4-allgrids/build/bin/sw4
NUMA_BIND=/scratch/jobs/jfa92/cylc-run/realtime/run1/bin/numa_bind.sh
export OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=close
run_sw4() {  # run_sw4 INPUT LOG   (in the input's directory)
    local kind=${1%.in}
    SW4_TIMERS_CSV="$WORK/logs/timers_${kind}.csv" \
    RANK_LOG_DIR="$WORK/logs/ranks_${kind}_${SLURM_JOB_ID}" \
    srun --mpi=pmix --cpus-per-task=4 --cpu-bind=cores "$NUMA_BIND" "$SW4" "$1" &> "$2"
}
