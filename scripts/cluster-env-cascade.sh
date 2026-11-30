# Source this file on a SPbPU Cascade compute node.
if ! type module >/dev/null 2>&1; then
    source /etc/profile
fi
module load python/3.10_conda compiler/gcc/11 mpi/openmpi/4.1.6/gcc/11 || return
export TSP_SLURM_MPI_LAUNCHER=mpirun
