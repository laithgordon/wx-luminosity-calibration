#!/bin/bash -l

# WX pinch convergence study -- S3DF CPU variant of template.sbatch (rendered by submit.py).
# Whole roma/milano nodes, MPI x OpenMP. Rank layout comes from WX_RANKS_PER_NODE / WX_OMP_THREADS
# (defaults 32 x 3); pass a matching decomposition with `submit.py --numprocs "px py pz"`.
# Partition defaults to roma; override with SBATCH_PARTITION=milano in the submitting shell.
# Submit with the S3DF account and QoS (the joblist's "regular" is NERSC's).

#SBATCH -t __WALL__
#SBATCH -N __NODES__
#SBATCH -J __JOBNAME__
#SBATCH -A __ACCOUNT__
#SBATCH -q __QOS__
#SBATCH -p roma
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -o __RUNDIR__/slurm.out
#SBATCH -e __RUNDIR__/slurm.err

EXE=__EXE__
INPUT=__INPUT__
NUMPROCS="__NUMPROCS__"
RPN=${WX_RANKS_PER_NODE:-32}
# Momenta in the pd dump for seed 1 only: keeps total dumps ~1.0 TB instead of ~1.66 TB.
if [ "__SEED__" = "1" ]; then PD_VARS="y z w ux uy uz"; else PD_VARS="y z w"; fi
OMP=${WX_OMP_THREADS:-3}
NTASKS=$(( SLURM_NNODES * RPN ))

cd __RUNDIR__ || exit 1
source __SITE_ENV__

export OMP_NUM_THREADS=$OMP
export OMP_PLACES=cores
export OMP_PROC_BIND=close

rm -f output.txt output.err Backtrace.* job_status.txt

# Guard: the decomposition must use exactly NTASKS ranks (submit.py's default "4 1 1" is the Perlmutter GPU layout).
read -r PX PY PZ <<< "$NUMPROCS"
if [ $(( PX * PY * PZ )) -ne "$NTASKS" ]; then
    echo "numprocs '$NUMPROCS' != $NTASKS ranks; pass --numprocs to submit.py" >> job_status.txt
    exit 2
fi
echo "start $(date) host=$(hostname) nodes=$SLURM_NNODES ranks=$NTASKS omp=$OMP numprocs='$NUMPROCS' pd_vars='$PD_VARS'" >> job_status.txt

# Overrides: as template.sbatch, except diags_names keeps the pd particle dump (spec step 4).
"$WX_ENV/bin/mpirun" -n "$NTASKS" --map-by "ppr:${RPN}:node:pe=${OMP}" --bind-to core \
    "$EXE" "$INPUT" \
    my_constants.nx=__NX__ \
    my_constants.ny=__NY__ \
    my_constants.nz=__NZ__ \
    my_constants.nmacropart=__NM__ \
    my_constants.emity=__EMITY__ \
    my_constants.sigmay=__SIGMAY__ \
    warpx.random_seed=__SEED__ \
    warpx.numprocs="$NUMPROCS" \
    diagnostics.diags_names="particles_in pd" \
    particles_in.intervals=0 \
    particles_in.openpmd_backend=h5 \
    qed_qs.load_table_from=__QED_QS_TABLE__ \
    pd.beam1.variables="$PD_VARS" \
    pd.beam2.variables="$PD_VARS" \
    pd.dump_last_timestep=0 \
    qed_bw.load_table_from=__QED_BW_TABLE__ __EXTRA__ \
    > output.txt 2> output.err &
RUN_PID=$!

# Watchdog (as template.sbatch): cancel on an abort that would otherwise hang to the walltime.
sleep 30
while kill -0 "$RUN_PID" 2>/dev/null; do
    if grep -qE "out of memory|amrex::Abort|Segfault|SIGABRT|SIGSEGV|SIGFPE" output.err 2>/dev/null; then
        echo "watchdog: abort detected in output.err at $(date); cancelling job" >> job_status.txt
        sleep 60
        scancel "$SLURM_JOB_ID"
        break
    fi
    sleep 30
done
wait "$RUN_PID"
echo "exit=$? $(date)" >> job_status.txt
