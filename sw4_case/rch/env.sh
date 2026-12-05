# Sourced by the sbatch scripts: the realtime workflow's SW4 build and launch environment
# (cylc realtime/run1 sw4_0_5hz job: modules, OpenMP settings, numa_bind.sh wrapper).
type module &>/dev/null || source /etc/profile.d/modules.sh
module load GCC/14.3.0 OpenMPI/5.0.8-GCC-14.3.0
WORK=/scratch/jobs/jfa92/sim_vis_3d
CYCLE=/scratch/jobs/jfa92/cylc-run/realtime/run1/share/cycles/16
SW4=$(readlink -f "$CYCLE/build/sw4")   # spack sw4@git.5b31a786 /vgue2hq (+zfp, single precision)
CONTAINER=$CYCLE/build/runner.sif
NUMA_BIND=/scratch/jobs/jfa92/cylc-run/realtime/run1/bin/numa_bind.sh
export OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=close
run_sw4() {  # run_sw4 INPUT LOG   (in the input's directory)
    local kind=${1%.in}
    mkdir -p tmp-sw4
    SW4_TIMERS_CSV="$WORK/logs/timers_${kind}.csv" \
    RANK_LOG_DIR="$WORK/logs/ranks_${kind}_${SLURM_JOB_ID}" \
    srun --mpi=pmix --cpus-per-task=4 --cpu-bind=cores "$NUMA_BIND" "$SW4" "$1" &> "$2"
}
