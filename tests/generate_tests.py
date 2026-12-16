import argparse
import json
import math
import random
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data"


def write_graph(path, points):
    """Записывает число городов и строки с номерами и координатами городов."""
    with path.open("w", encoding="ascii", newline="\n") as target:
        target.write(f"{len(points)}\n")
        for city, (x, y) in enumerate(points, 1):
            target.write(f"{city} {x:.17g} {y:.17g}\n")


def generate(directory):
    """Создаёт входные графы для проверок и замеров, а также файл известных оптимумов."""
    directory.mkdir(parents=True, exist_ok=True)
    optima = {}
    for n in (50, 500):
        radius = 100
        points = [
            (radius * math.cos(math.tau * i / n), radius * math.sin(math.tau * i / n))
            for i in range(n)
        ]
        name = f"circle_{n}.tsp"
        write_graph(directory / name, points)
        optima[name] = 2 * n * radius * math.sin(math.pi / n)
    write_graph(directory / "grid_100.tsp", [(10 * x, 10 * y) for y in range(10) for x in range(10)])
    optima["grid_100.tsp"] = 1000.0
    rng = random.Random(2026)
    write_graph(directory / "bench_2000.tsp", [(rng.uniform(0, 1000), rng.uniform(0, 1000)) for _ in range(2000)])
    (directory / "optima.json").write_text(json.dumps(optima, indent=2) + "\n", encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DATA)
    generate(parser.parse_args().output_dir)
