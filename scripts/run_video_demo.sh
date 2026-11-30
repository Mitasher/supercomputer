#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

exec srun --mpi=none --partition="${TSP_DEMO_PARTITION:-cascade}" \
    --job-name=tsp-video --nodes=1 --ntasks=1 --cpus-per-task=8 \
    --cpu-bind=cores --time=00:10:00 bash -lc '
        exec 1>&2
        set -euo pipefail
        project=$1
        work=$(mktemp -d "${TMPDIR:-/tmp}/tsp-video.XXXXXX")
        trap "rm -rf -- \"\$work\"" EXIT
        mkdir -p "$work/scripts" "$work/tests/data"
        cp -R "$project/src" "$work/"
        cp "$project/Makefile" "$work/"
        cp "$project/scripts/run_benchmarks.sh" "$work/scripts/"
        cp "$project/tests/data/bench_2000.tsp" "$work/tests/data/"
        cd "$work"

        export TSP_ENV_FILE="$project/scripts/cluster-env-cascade.sh"
        export TSP_INPUT=tests/data/bench_2000.tsp
        export TSP_THREAD_COUNTS="1 2 4 8" TSP_MPI_COUNTS="1 2 4 8"
        export TSP_REPEATS=1 TSP_ITERS="${TSP_DEMO_ITERS:-2000000}"
        export TSP_OUTPUT="$project/results/video-demo/benchmarks-$SLURM_JOB_ID.csv"
        # Keep all ranks in this SLURM step and skip the missing openib plugin.
        export TSP_MPI_LAUNCHER="mpirun --mca ras ^slurm --mca plm ^slurm --host localhost:8 --bind-to none"
        export OMPI_MCA_btl="^openib"

        printf "SLURM job %s | node %s | P = 1, 2, 4, 8\n" "$SLURM_JOB_ID" "$(hostname)"
        bash scripts/run_benchmarks.sh --local --quick
    ' bash "$PWD"
