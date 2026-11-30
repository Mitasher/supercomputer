import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from generate_tests import DATA


ROOT = Path(__file__).resolve().parents[1]
RESULT = re.compile(
    r"IMPL=(pthreads|openmp|c_mpi|py_mpi) PROCS=(\d+) N=(\d+) ITERS=(\d+) "
    r"BEST_DIST=(\d+\.\d{6}) TIME_SEC=(\d+\.\d{6})\n?"
)
CASES = {
    "circle_50.tsp": (50, 100_003, 15.0, 0.02),
    "circle_500.tsp": (500, 2_000_003, 2.0, 0.02),
    "grid_100.tsp": (100, 3_000_003, 18.0, 0.05),
}
IMPLEMENTATIONS = ("pthreads", "openmp", "c_mpi", "py_mpi")


def solve(implementation, workers, graph, case, options):
    n, iters, t0, tend = case
    common = ["--input", str(graph), "--iters", str(iters), "--t0", str(t0),
              "--tend", str(tend), "--sync", "5000", "--seed", "42"]
    if implementation in ("pthreads", "openmp"):
        command = [str(options.bin_dir / f"sa_{implementation}"), "--threads", str(workers)]
        if options.slurm:
            command = [*options.srun, "--mpi=none", "--ntasks=1", f"--cpus-per-task={workers}", *command]
    else:
        solver = [str(options.bin_dir / "sa_mpi")] if implementation == "c_mpi" else [sys.executable, "src/sa_mpi.py"]
        command = [*options.mpi_command, "-n", str(workers), *solver]
    completed = subprocess.run(command + common, cwd=ROOT, capture_output=True, text=True, timeout=options.timeout)
    if completed.returncode:
        raise ValueError(f"exit {completed.returncode}: {completed.stderr.strip() or completed.stdout.strip()}")
    match = RESULT.fullmatch(completed.stdout)
    if not match or match.group(1, 2, 3, 4) != (implementation, str(workers), str(n), str(iters)):
        raise ValueError(f"unexpected stdout: {completed.stdout!r}")
    distance, elapsed = map(float, match.group(5, 6))
    if not math.isfinite(distance) or not math.isfinite(elapsed):
        raise ValueError("non-finite result")
    return distance


def main():
    parser = argparse.ArgumentParser()
    launch = parser.add_mutually_exclusive_group()
    launch.add_argument("--launcher")
    launch.add_argument("--slurm", action="store_true", help="run each test as a step in a one-node allocation")
    parser.add_argument("--bin-dir", type=Path, default=ROOT / "bin")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    if args.slurm:
        if not os.environ.get("SLURM_JOB_ID"):
            parser.error("--slurm requires an existing one-node SLURM allocation with at least four CPUs")
        args.srun = ["srun", "--nodes=1"]
        binding = os.environ.get("TSP_SLURM_CPU_BIND", "cores")
        if binding != "none":
            args.srun.append(f"--cpu-bind={binding}")
        if os.environ.get("TSP_SLURM_MPI_LAUNCHER") == "mpirun":
            args.mpi_command = ["mpirun", "--use-hwthread-cpus", "--bind-to", "hwthread"]
        else:
            args.mpi_command = [*args.srun, "--cpus-per-task=1"]
            if plugin := os.environ.get("TSP_SLURM_MPI"):
                args.mpi_command.append(f"--mpi={plugin}")
    else:
        args.mpi_command = shlex.split(args.launcher or os.environ.get("TSP_MPI_LAUNCHER", "mpirun"))
        if not args.mpi_command:
            parser.error("MPI launcher must be nonempty")
    args.bin_dir = args.bin_dir.resolve()
    args.data_dir = args.data_dir.resolve()
    optima = json.loads((args.data_dir / "optima.json").read_text(encoding="ascii"))
    checks = failures = 0
    for name, case in CASES.items():
        for implementation in IMPLEMENTATIONS:
            for workers in (1, 2, 4):
                label = f"{name} {implementation} P={workers}"
                checks += 1
                try:
                    graph = args.data_dir / name
                    distance = solve(implementation, workers, graph, case, args)
                    error = abs(distance - optima[name]) / optima[name]
                    if error > 0.02:
                        raise ValueError(f"distance {distance:.6f}, relative error {error:.4%}")
                    if workers == 1:
                        repeat = solve(implementation, workers, graph, case, args)
                        if abs(distance - repeat) >= 1e-9:
                            raise ValueError(f"same seed produced {distance:.9f} and {repeat:.9f}")
                    print(f"PASS {label} distance={distance:.6f} error={error:.4%}", flush=True)
                except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                    failures += 1
                    print(f"FAIL {label} {error}", flush=True)
    print(f"{checks - failures}/{checks} PASS", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
