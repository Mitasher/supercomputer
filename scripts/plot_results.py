import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {"pthreads": "C + pthreads", "openmp": "C + OpenMP", "c_mpi": "C + MPI", "py_mpi": "Python + MPI"}
VARIANTS = {"baseline": "Базовый", "more_iters": "Больше итераций", "frequent_sync": "Чаще обмен"}


@dataclass(frozen=True)
class Measurement:
    time: float
    distance: float


def read_measurements(path):
    """Проверяет CSV одного набора настроек и вычисляет медианы повторных замеров."""
    runs = defaultdict(lambda: defaultdict(list))
    workloads = set()
    with path.open(newline="", encoding="ascii") as source:
        for row in csv.DictReader(source):
            impl = row["impl"]
            workers, elapsed, distance = int(row["procs"]), float(row["time_sec"]), float(row["best_dist"])
            if impl not in LABELS or workers < 1 or not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError(f"invalid measurement: {row}; increase iterations if the time rounded to zero")
            if not math.isfinite(distance) or distance < 0:
                raise ValueError(f"invalid route length: {distance}")
            workloads.add((int(row["n"]), int(row["iters"]), *(row.get(key) for key in ("sync", "t0", "tend", "seed", "chains"))))
            runs[impl][workers].append(Measurement(elapsed, distance))
    if len(workloads) != 1:
        raise ValueError("the CSV must contain measurements for exactly one workload")
    for impl, counts in runs.items():
        if 1 not in counts:
            raise ValueError(f"{impl} has no P=1 baseline")
    cities = next(iter(workloads))[0]
    medians = {
        impl: {p: Measurement(median(run.time for run in samples), median(run.distance for run in samples))
               for p, samples in counts.items()}
        for impl, counts in runs.items()
    }
    return cities, medians


def set_worker_axis(axis, workers):
    """Настраивает логарифмическую ось числа потоков или процессов."""
    axis.set_xscale("log", base=2)
    ticks = workers
    if len(workers) > 16:
        anchors = {1, 2, 4, 8, 16, 24, 32, 48, 64, 80, 96}
        ticks = sorted((anchors & set(workers)) | {workers[0], workers[-1]})
    axis.set_xticks(ticks, labels=[str(p) for p in ticks], rotation=45 if len(ticks) > 8 else 0)
    axis.tick_params(axis="x", which="minor", bottom=False)
    axis.grid(alpha=0.25)


def plot(measurements, output):
    """Сохраняет графики времени, ускорения, эффективности и длины маршрута."""
    output.mkdir(parents=True, exist_ok=True)
    metrics = {
        "time": ("Время выполнения, с", lambda run, base, p: run.time),
        "speedup": ("Ускорение S(P)", lambda run, base, p: base.time / run.time),
        "efficiency": ("Эффективность E(P), %", lambda run, base, p: 100 * base.time / (p * run.time)),
        "distance": ("Длина лучшего маршрута", lambda run, base, p: run.distance),
    }
    for name, (ylabel, metric) in metrics.items():
        figure, axis = plt.subplots(figsize=(8.5, 5), layout="constrained")
        for impl, label in LABELS.items():
            if impl not in measurements:
                continue
            counts = measurements[impl]
            workers = sorted(counts)
            baseline = counts[1]
            values = [metric(counts[p], baseline, p) for p in workers]
            axis.plot(workers, values, marker="o", label=label)
        axis.set(xlabel="Число потоков / процессов P", ylabel=ylabel)
        if name == "time":
            axis.set_yscale("log")
        set_worker_axis(axis, sorted({p for counts in measurements.values() for p in counts}))
        axis.legend()
        figure.savefig(output / f"{name}.png", dpi=160)
        plt.close(figure)


def plot_variants(paths, output):
    """Строит графики времени и длины для сравнения нескольких наборов настроек."""
    variants = {}
    city_counts = set()
    for path in paths:
        label = VARIANTS.get(path.parent.name, path.stem if path.name != "benchmarks.csv" else path.parent.name)
        if label in variants:
            raise ValueError(f"duplicate variant label: {label}")
        cities, measurements = read_measurements(path)
        city_counts.add(cities)
        variants[label] = measurements
    if len(city_counts) != 1:
        raise ValueError("all variants must use the same number of cities")
    output.mkdir(parents=True, exist_ok=True)
    for metric, ylabel in (("time", "Время выполнения, с"), ("distance", "Длина лучшего маршрута")):
        figure, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True, layout="constrained")
        figure.get_layout_engine().set(rect=(0, 0, 1, 0.93))
        figure.supxlabel("Число потоков / процессов P")
        figure.supylabel(ylabel)
        handles = {}
        for axis, (impl, name) in zip(axes.flat, LABELS.items()):
            axis.set_title(name)
            points = set()
            for label, measured in variants.items():
                counts = measured.get(impl, {})
                workers = sorted(counts)
                points.update(workers)
                line, = axis.plot(workers, [getattr(counts[p], metric) for p in workers], marker="o", label=label)
                if workers:
                    handles[label] = line
            if metric == "time":
                axis.set_yscale("log")
            set_worker_axis(axis, sorted(points))
        figure.legend(handles.values(), handles.keys(), loc="upper center", ncols=len(handles))
        figure.savefig(output / f"variants_{metric}.png", dpi=160)
        plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", type=Path)
    parser.add_argument("--compare", nargs="+", type=Path, metavar="CSV")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.compare and (args.csv or len(args.compare) < 2):
        parser.error("--compare expects two or more CSV files and no positional CSV")
    try:
        if args.compare:
            plot_variants(args.compare, args.output_dir or Path("results/variants"))
        else:
            source = args.csv or Path("results/benchmarks.csv")
            _, measurements = read_measurements(source)
            plot(measurements, args.output_dir or source.parent)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
