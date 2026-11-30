#!/usr/bin/env bash
set -euo pipefail

# Under sbatch the script itself is copied to a spool directory.
if [[ -n ${TSP_PROJECT_DIR:-} ]]; then
    cd -- "$TSP_PROJECT_DIR"
elif [[ -n ${SLURM_JOB_ID:-} && ${BASH_SOURCE[0]##*/} == slurm_script ]]; then
    cd -- "$SLURM_SUBMIT_DIR"
else
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
fi

mode=local
quick=0
variants=0
selection=all
while (( $# )); do
    case $1 in
        --local) mode=local ;;
        --slurm) mode=slurm ;;
        --submit) mode=submit ;;
        --quick) quick=1 ;;
        --variants) variants=1 ;;
        --impl)
            case ${2:-} in
                pthreads|openmp|c_mpi|py_mpi) selection=$2 ;;
                *) echo '--impl requires pthreads, openmp, c_mpi, or py_mpi.' >&2; exit 2 ;;
            esac
            shift ;;
        --) shift; break ;;
        -h|--help)
            echo 'Usage: bash scripts/run_benchmarks.sh [--local|--slurm|--submit] [--impl NAME] [--quick] [--variants] [-- sbatch options]'
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

if [[ $mode == submit ]]; then
    export TSP_PROJECT_DIR="$PWD"
    job_args=(--slurm)
    if (( quick )); then
        nodes=1; tasks_per_node=2
        job_args+=(--quick)
    elif [[ $selection == pthreads || $selection == openmp ]]; then
        nodes=1; tasks_per_node=48
    else
        nodes=3; tasks_per_node=48
    fi
    if [[ $selection != all ]]; then job_args+=(--impl "$selection"); fi
    if (( variants )); then job_args+=(--variants); fi
    export TSP_SLURM_TASKS_PER_NODE="${TSP_SLURM_TASKS_PER_NODE:-$tasks_per_node}"
    exec sbatch --nodes="${TSP_SLURM_NODES:-$nodes}" \
        --ntasks-per-node="$TSP_SLURM_TASKS_PER_NODE" \
        --time="${TSP_SLURM_TIME:-01:00:00}" --job-name=tsp-sa "$@" \
        "$PWD/scripts/run_benchmarks.sh" "${job_args[@]}"
fi
if (( $# )); then
    echo 'Options after -- require --submit.' >&2
    exit 2
fi
if [[ $mode == slurm && -z ${SLURM_JOB_ID:-} ]]; then
    echo '--slurm requires an existing allocation. Use --submit to request one.' >&2
    exit 2
fi
if [[ -n ${TSP_ENV_FILE:-} ]]; then
    source "$TSP_ENV_FILE"
fi

if (( quick )); then
    default_threads='1 2'; default_ranks='1 2'; default_repeats=1
    default_iters=100000; default_output=results/quick/benchmarks.csv
else
    default_threads=$(seq -s ' ' 1 48)
    default_ranks=$(seq -s ' ' 1 112)
    default_repeats=3; default_iters=10000000; default_output=results/benchmarks.csv
fi
implementations=(pthreads openmp c_mpi py_mpi)
if [[ $selection != all ]]; then
    implementations=("$selection")
    default_output="${default_output%/*}/$selection.csv"
fi
repeats=${TSP_REPEATS:-$default_repeats}
iters=${TSP_ITERS:-$default_iters}
sync=${TSP_SYNC:-5000}
output=${TSP_OUTPUT:-$default_output}
python=${PYTHON:-python3}
input=${TSP_INPUT:-tests/data/bench_2000.tsp}
common=(--input "$input" --t0 "${TSP_T0:-100}" --tend "${TSP_TEND:-0.1}" --seed "${TSP_SEED:-42}")
for value in "$repeats" "$iters" "$sync"; do
    [[ $value =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer: $value" >&2; exit 2; }
done
if (( variants )); then
    variant_dir=${TSP_VARIANT_DIR:-results/variants}
    more_iters=${TSP_VARIANT_ITERS:-$(( iters * 4 ))}
    frequent_sync=${TSP_VARIANT_SYNC:-$(( (sync - 1) / 5 + 1 ))}
    if [[ ! $more_iters =~ ^[1-9][0-9]*$ || ! $frequent_sync =~ ^[1-9][0-9]*$ ]] ||
        (( more_iters <= iters || frequent_sync >= sync )); then
        echo 'Variants require more iterations and a strictly shorter positive sync interval.' >&2
        exit 2
    fi
fi

expand_slurm_counts() {
    local value=$1 name=$2 group count copies i
    local -a groups
    if [[ -z $value ]]; then
        echo "Missing $name" >&2
        return 1
    fi
    read -r -a groups <<< "${value//,/ }"
    for group in "${groups[@]}"; do
        if [[ ! $group =~ ^(0|[1-9][0-9]*)(\(x([1-9][0-9]*)\))?$ ]]; then
            echo "Invalid $name: $value" >&2
            return 1
        fi
        count=${BASH_REMATCH[1]}
        copies=${BASH_REMATCH[3]:-1}
        for (( i=0; i<copies; ++i )); do printf '%s\n' "$count"; done
    done
}

read_slurm_allocation() {
    local cpus slots i host_records cpu_records task_records sorted node
    local allocation=${SLURM_JOB_CPUS_PER_NODE:-} tasks=${SLURM_TASKS_PER_NODE:-}
    local cap=${SLURM_NTASKS_PER_NODE:-${TSP_SLURM_TASKS_PER_NODE:-}}
    local -a hosts allocated requested records=()
    cpu_records=$(expand_slurm_counts "$allocation" SLURM_JOB_CPUS_PER_NODE)
    mapfile -t allocated <<< "$cpu_records"
    host_records=$(scontrol show hostnames "${SLURM_JOB_NODELIST:?Missing SLURM_JOB_NODELIST}")
    mapfile -t hosts <<< "$host_records"
    if [[ -z $host_records ]] || (( ${#hosts[@]} != ${#allocated[@]} )); then
        echo "Could not match SLURM_JOB_CPUS_PER_NODE ($allocation) to $SLURM_JOB_NODELIST" >&2
        return 1
    fi
    if [[ -n $tasks ]]; then
        task_records=$(expand_slurm_counts "$tasks" SLURM_TASKS_PER_NODE)
        mapfile -t requested <<< "$task_records"
        if (( ${#requested[@]} != ${#hosts[@]} )); then
            echo "Could not match SLURM_TASKS_PER_NODE ($tasks) to $SLURM_JOB_NODELIST" >&2
            return 1
        fi
    fi

    thread_limit=0
    for i in "${!hosts[@]}"; do
        cpus=${allocated[i]}
        if (( cpus > thread_limit )); then
            thread_limit=$cpus
            thread_node=${hosts[i]}
        fi
        slots=${requested[i]:-$cpus}
        if (( slots > cpus )); then slots=$cpus; fi
        if [[ $cap =~ ^[1-9][0-9]*$ ]] && (( slots > cap )); then slots=$cap; fi
        records+=("$slots ${hosts[i]}")
    done
    sorted=$(printf '%s\n' "${records[@]}" | sort -k1,1nr -s)
    mpi_limit=0
    while read -r slots node; do
        if (( slots == 0 )); then continue; fi
        slurm_nodes+=("$node")
        slurm_slots+=("$slots")
        mpi_limit=$(( mpi_limit + slots ))
    done <<< "$sorted"
    printf 'SLURM allocation %s (CPUs: %s, tasks: %s, task cap per node: %s)\n' \
        "$SLURM_JOB_NODELIST" "$allocation" "${tasks:-unknown}" "${cap:-none}"
}

choose_counts() {
    local label=$1 limit=$2 custom=$3 defaults=$4 count largest=0
    local -a requested selected=()
    read -r -a requested <<< "${custom:-$defaults}"
    for count in "${requested[@]}"; do
        if [[ ! $count =~ ^[1-9][0-9]*$ ]]; then
            echo "Invalid $label count: $count" >&2
            return 1
        fi
        if (( count <= limit )); then
            selected+=("$count")
            if (( count > largest )); then largest=$count; fi
        elif [[ -n $custom ]]; then
            echo "Skipping $label P=$count (available: $limit)" >&2
        fi
    done
    if [[ -z $custom ]] && (( largest < limit && limit < requested[${#requested[@]}-1] )); then
        selected+=("$limit")
    fi
    if (( largest == 0 )); then
        echo "No $label counts fit the available $limit CPUs" >&2
        return 1
    fi
    echo "${selected[*]}"
}

slurm_nodes=() slurm_slots=()
if [[ $mode == slurm ]]; then
    read_slurm_allocation
else
    thread_limit=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
    mpi_limit=$thread_limit
    if [[ $selection != pthreads && $selection != openmp ]]; then
        read -r -a mpi_launcher <<< "${TSP_MPI_LAUNCHER:-mpirun}"
        if [[ -z ${mpi_launcher[0]:-} ]] || ! command -v "${mpi_launcher[0]}" >/dev/null; then
            echo 'MPI launcher is unavailable. Set TSP_MPI_LAUNCHER to a valid command.' >&2
            exit 1
        fi
        if [[ -z ${TSP_MPI_LAUNCHER:-} && $(mpirun --version 2>/dev/null) == *'Open MPI'* ]]; then
            mpi_launcher+=(--use-hwthread-cpus)
        fi
    fi
fi
if [[ ${OMP_THREAD_LIMIT:-} =~ ^[1-9][0-9]*$ ]] && (( OMP_THREAD_LIMIT < thread_limit )); then
    thread_limit=$OMP_THREAD_LIMIT
fi
threads=- ranks=-
if [[ $selection != c_mpi && $selection != py_mpi ]]; then
    threads=$(choose_counts thread "$thread_limit" "${TSP_THREAD_COUNTS:-}" "$default_threads")
    read -r -a thread_counts <<< "$threads"
fi
if [[ $selection != pthreads && $selection != openmp ]]; then
    ranks=$(choose_counts MPI "$mpi_limit" "${TSP_MPI_COUNTS:-}" "$default_ranks")
    read -r -a mpi_counts <<< "$ranks"
fi
printf 'Available: threads=%s MPI=%s\nSelected threads: %s\nSelected MPI: %s\n' \
    "$thread_limit" "$mpi_limit" "$threads" "$ranks"

export LC_ALL=C OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case $selection in
    all) make ;;
    pthreads|openmp) make "bin/sa_$selection" ;;
    c_mpi) make bin/sa_mpi ;;
    py_mpi) make py_mpi ;;
esac
if [[ ! -f $input && $input == tests/data/bench_2000.tsp ]]; then
    "$python" tests/generate_tests.py
fi
if [[ ! -r $input ]]; then
    echo "Cannot read input: $input" >&2
    exit 1
fi
read -r cities < "$input"
cities=${cities//[[:space:]]/}
cpu_bind=${TSP_SLURM_CPU_BIND:-cores}
srun_command=(srun)
if [[ $cpu_bind != none ]]; then srun_command+=("--cpu-bind=$cpu_bind"); fi
mpi_srun=("${srun_command[@]}")
if [[ -n ${TSP_SLURM_MPI:-} ]]; then mpi_srun+=("--mpi=$TSP_SLURM_MPI"); fi
slurm_mpi_launcher=${TSP_SLURM_MPI_LAUNCHER:-srun}
result_pattern='^IMPL=([a-z_]+) PROCS=([0-9]+) N=([0-9]+) ITERS=([0-9]+) BEST_DIST=([0-9]+\.[0-9]{6}) TIME_SEC=([0-9]+\.[0-9]{6})$'

run_workload() (
    output=$1 iters=$2 sync=$3
    mkdir -p -- "$(dirname -- "$output")"
    partial=$(mktemp -- "${output}.XXXXXX")
    trap 'if [[ -f $partial ]]; then echo "Partial benchmark results: $partial" >&2; fi' EXIT
    printf 'impl,procs,n,iters,repeat,best_dist,time_sec,sync,t0,tend,seed\n' > "$partial"
    printf 'Workload: input=%s iters=%s sync=%s t0=%s tend=%s seed=%s output=%s\n' \
        "$input" "$iters" "$sync" "${TSP_T0:-100}" "${TSP_TEND:-0.1}" "${TSP_SEED:-42}" "$output"

    for impl in "${implementations[@]}"; do
        case $impl in
            pthreads|openmp) solver=("bin/sa_$impl"); counts=("${thread_counts[@]}") ;;
            c_mpi) solver=(bin/sa_mpi); counts=("${mpi_counts[@]}") ;;
            py_mpi) solver=("$python" src/sa_mpi.py); counts=("${mpi_counts[@]}") ;;
        esac
        for p in "${counts[@]}"; do
            launcher=("${solver[@]}")
            if [[ $impl == pthreads || $impl == openmp ]]; then
                if [[ $mode == slurm ]]; then
                    launcher=("${srun_command[@]}" --mpi=none --nodes=1 --nodelist="$thread_node"
                              --ntasks=1 --cpus-per-task="$p" "${solver[@]}")
                fi
                launcher+=(--threads "$p")
            elif [[ $mode == slurm ]]; then
                mpi_nodes=() mpi_hosts=() capacity=0
                for i in "${!slurm_nodes[@]}"; do
                    mpi_nodes+=("${slurm_nodes[i]}")
                    mpi_hosts+=("${slurm_nodes[i]}:${slurm_slots[i]}")
                    capacity=$(( capacity + slurm_slots[i] ))
                    if (( capacity >= p )); then break; fi
                done
                node_list=$(IFS=,; echo "${mpi_nodes[*]}")
                if [[ $slurm_mpi_launcher == mpirun ]]; then
                    host_slots=$(IFS=,; echo "${mpi_hosts[*]}")
                    launcher=(mpirun --host "$host_slots" --map-by slot --use-hwthread-cpus --bind-to hwthread -n "$p" "${solver[@]}")
                else
                    launcher=("${mpi_srun[@]}" --nodes="${#mpi_nodes[@]}" --nodelist="$node_list" --ntasks="$p"
                              --cpus-per-task=1 "${solver[@]}")
                fi
            else
                launcher=("${mpi_launcher[@]}" -n "$p" "${solver[@]}")
            fi
            for (( repeat=1; repeat<=repeats; ++repeat )); do
                row=$("${launcher[@]}" "${common[@]}" --iters "$iters" --sync "$sync")
                if [[ ! $row =~ $result_pattern || ${BASH_REMATCH[1]} != "$impl" ||
                      ${BASH_REMATCH[2]} != "$p" || ${BASH_REMATCH[3]} != "$cities" ||
                      ${BASH_REMATCH[4]} != "$iters" ]]; then
                    echo "Unexpected solver output: $row" >&2
                    exit 1
                fi
                printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "$impl" "$p" "$cities" "$iters" "$repeat" \
                    "${BASH_REMATCH[5]}" "${BASH_REMATCH[6]}" "$sync" "${TSP_T0:-100}" \
                    "${TSP_TEND:-0.1}" "${TSP_SEED:-42}" >> "$partial"
                printf '%s repeat=%d\n' "$row" "$repeat"
            done
        done
    done
    mv -f -- "$partial" "$output"
    printf 'Saved %s\n' "$output"
)

if (( variants )); then
    variant_csv=${default_output##*/}
    run_workload "$variant_dir/baseline/$variant_csv" "$iters" "$sync"
    run_workload "$variant_dir/more_iters/$variant_csv" "$more_iters" "$sync"
    run_workload "$variant_dir/frequent_sync/$variant_csv" "$iters" "$frequent_sync"
else
    run_workload "$output" "$iters" "$sync"
fi
