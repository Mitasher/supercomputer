#!/usr/bin/env bash
set -euo pipefail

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
    default_threads='1 2'; default_ranks='1 2'
    default_iters=100000; default_output=results/quick/benchmarks.csv
else
    default_threads=$(seq -s ' ' 1 48)
    default_ranks=$(seq -s ' ' 1 112)
    default_iters=10000000; default_output=results/benchmarks.csv
fi
input=${TSP_INPUT:-tests/data/bench_2000.tsp}
default_sync=5000 default_t0=100 default_tend=0.1
if [[ $mode == local && $input == tests/data/bench_2000.tsp ]] && (( ! quick )); then
    default_iters=80000000 default_sync=1500 default_t0=40 default_tend=1
fi
implementations=(pthreads openmp c_mpi py_mpi)
if [[ $selection != all ]]; then
    implementations=("$selection")
    default_output="${default_output%/*}/$selection.csv"
fi
export TSP_MPI_BACKEND="${TSP_MPI_BACKEND-ctypes}"
if [[ $TSP_MPI_BACKEND == mpi4py && ( $selection == all || $selection == py_mpi ) ]]; then
    default_output="${default_output%.csv}-mpi4py.csv"
fi
iters=${TSP_ITERS:-$default_iters}
sync=${TSP_SYNC:-$default_sync}
repeats=${TSP_REPEATS:-1}
t0=${TSP_T0:-$default_t0}
tend=${TSP_TEND:-$default_tend}
seed=${TSP_SEED:-42}
output=${TSP_OUTPUT:-$default_output}
python=${PYTHON:-python3}
common=(--input "$input" --t0 "$t0" --tend "$tend" --seed "$seed")
for value in "$iters" "$sync"; do
    [[ $value =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer: $value" >&2; exit 2; }
done
if [[ ! $repeats =~ ^[1-9][0-9]*$ ]] || [[ $((repeats)) != "$repeats" ]]; then
    echo "Expected a positive integer for TSP_REPEATS: $repeats" >&2
    exit 2
fi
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

# Разворачивает сокращённую запись числа задач или CPU в список по узлам.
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

# Определяет узел для потоков и число доступных MPI-процессов по узлам.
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

# Оставляет значения числа потоков или процессов, которые укладываются в выделенные ресурсы.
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
if (( quick )); then
    default_chains=1
elif [[ $mode == slurm ]] || (( mpi_limit > 112 )); then
    default_chains=112
else
    default_chains=$mpi_limit
fi
read -r -a selected_counts <<< "${threads//-/} ${ranks//-/}"
for count in "${selected_counts[@]}"; do
    if (( count > default_chains )); then default_chains=$count; fi
done
chains=${TSP_CHAINS:-$default_chains}
if [[ ! $chains =~ ^[1-9][0-9]*$ ]]; then
    echo "Expected a positive chain count: $chains" >&2
    exit 2
fi
common+=(--chains "$chains")
printf 'Available: threads=%s MPI=%s\nSelected threads: %s\nSelected MPI: %s\n' \
    "$thread_limit" "$mpi_limit" "$threads" "$ranks"

export LC_ALL=C OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "$selection:$TSP_MPI_BACKEND" in
    all:mpi4py) make bin/sa_pthreads bin/sa_openmp bin/sa_mpi ;;
    py_mpi:mpi4py) ;;
    all:ctypes) make ;;
    py_mpi:ctypes) make py_mpi ;;
    pthreads:*|openmp:*) make "bin/sa_$selection" ;;
    c_mpi:*) make bin/sa_mpi ;;
    *) echo 'TSP_MPI_BACKEND must be ctypes or mpi4py.' >&2; exit 2 ;;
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

# Подбирает достаточно узлов из выделенных Slurm и запускает MPI.
run_mpi_on_slurm() {
    local workers=$1 capacity=0 index node_list host_slots
    local -a nodes=() hosts=()
    shift

    for index in "${!slurm_nodes[@]}"; do
        nodes+=("${slurm_nodes[index]}")
        hosts+=("${slurm_nodes[index]}:${slurm_slots[index]}")
        capacity=$(( capacity + slurm_slots[index] ))
        if (( capacity >= workers )); then break; fi
    done

    if [[ $slurm_mpi_launcher == mpirun ]]; then
        host_slots=$(IFS=,; echo "${hosts[*]}")
        mpirun --host "$host_slots" --map-by slot --use-hwthread-cpus --bind-to hwthread -n "$workers" "$@"
        return
    fi

    node_list=$(IFS=,; echo "${nodes[*]}")
    "${mpi_srun[@]}" --nodes="${#nodes[@]}" --nodelist="$node_list" --ntasks="$workers" --cpus-per-task=1 "$@"
}

# Запускает выбранную реализацию локально или через Slurm.
run_solver() {
    local impl=$1 workers=$2
    shift 2
    case $impl in
        pthreads|openmp)
            if [[ $mode == slurm ]]; then
                "${srun_command[@]}" --mpi=none --nodes=1 --nodelist="$thread_node" \
                    --ntasks=1 --cpus-per-task="$workers" "bin/sa_$impl" --threads "$workers" "$@"
            else
                "bin/sa_$impl" --threads "$workers" "$@"
            fi
            return ;;
        c_mpi) set -- bin/sa_mpi "$@" ;;
        py_mpi) set -- "$python" src/sa_mpi.py "$@" ;;
    esac

    if [[ $mode == slurm ]]; then
        run_mpi_on_slurm "$workers" "$@"
    else
        "${mpi_launcher[@]}" -n "$workers" "$@"
    fi
}

# Проверяет вывод программы и добавляет замер во временный CSV.
record_result() {
    local impl=$1 workers=$2 repeat=$3 row
    row=$(run_solver "$impl" "$workers" "${common[@]}" --iters "$iters" --sync "$sync")
    if [[ ! $row =~ $result_pattern || ${BASH_REMATCH[1]} != "$impl" ||
          ${BASH_REMATCH[2]} != "$workers" || ${BASH_REMATCH[3]} != "$cities" ||
          ${BASH_REMATCH[4]} != "$iters" ]]; then
        echo "Unexpected solver output: $row" >&2
        return 1
    fi
    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "$impl" "$workers" "$cities" "$iters" "$repeat" \
        "${BASH_REMATCH[5]}" "${BASH_REMATCH[6]}" "$sync" "$t0" "$tend" "$seed" "$chains" >> "$partial"
    printf '%s repeat=%s\n' "$row" "$repeat"
}

# Выполняет серию замеров, проверяет разброс длин маршрута и сохраняет итоговый CSV.
run_workload() (
    output=$1 iters=$2 sync=$3
    mkdir -p -- "$(dirname -- "$output")"
    partial=$(mktemp -- "${output}.XXXXXX")
    trap 'if [[ -f $partial ]]; then echo "Partial benchmark results: $partial" >&2; fi' EXIT
    printf 'impl,procs,n,iters,repeat,best_dist,time_sec,sync,t0,tend,seed,chains\n' > "$partial"
    printf 'Workload: input=%s iters=%s sync=%s t0=%s tend=%s seed=%s chains=%s repeats=%s output=%s\n' \
        "$input" "$iters" "$sync" "$t0" "$tend" "$seed" "$chains" "$repeats" "$output"

    for impl in "${implementations[@]}"; do
        case $impl in
            pthreads|openmp) counts=("${thread_counts[@]}") ;;
            c_mpi|py_mpi) counts=("${mpi_counts[@]}") ;;
        esac
        for workers in "${counts[@]}"; do
            for ((repeat = 0; repeat < repeats; ++repeat)); do
                record_result "$impl" "$workers" "$((repeat + 1))"
            done
        done
    done
    awk -F, '
        NR == 2 { min = max = $6 + 0; worst = $1 " P=" $2 }
        NR > 1 && $6 < min { min = $6 + 0 }
        NR > 1 && $6 > max { max = $6 + 0; worst = $1 " P=" $2 }
        END {
            if (max - min > min * 0.01) {
                printf "Route quality outside 1%%: %s distance=%.6f, best=%.6f\n", worst, max, min > "/dev/stderr"
                exit 1
            }
            printf "Route quality: best=%.6f, max=%.6f, max deviation=%.4f%%\n", min, max, min ? 100 * (max - min) / min : 0
        }
    ' "$partial"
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
