"""Решатель TSP со сменным способом вызова MPI из Python."""

import argparse
import math
import os
import re
import sys
from array import array

import numpy as np

UINT64_MAX = (1 << 64) - 1
INT_MAX = np.iinfo(np.intc).max


def unsigned(text):
    """Преобразует строку из десятичных цифр в беззнаковое 64-битное число."""
    if not re.fullmatch(r"[0-9]+", text) or int(text) > UINT64_MAX:
        raise argparse.ArgumentTypeError("expected an unsigned 64-bit integer")
    return int(text)


def seed_value(text):
    """Проверяет начальное значение и приводит его к 64-битному состоянию генератора."""
    if not re.fullmatch(r"[+-]?[0-9]+", text):
        raise argparse.ArgumentTypeError("expected an integer seed")
    value = int(text)
    if not -(1 << 63) <= value <= UINT64_MAX:
        raise argparse.ArgumentTypeError("seed is outside the 64-bit range")
    return value & UINT64_MAX


def read_options():
    """Читает параметры запуска MPI и проверяет ограничения отжига."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--input", required=True)
    for name in ("iters", "sync"):
        parser.add_argument(f"--{name}", type=unsigned, required=True)
    parser.add_argument("--chains", type=unsigned)
    parser.add_argument("--seed", type=seed_value, required=True)
    for name in ("t0", "tend"):
        parser.add_argument(f"--{name}", type=float, required=True)
    options = parser.parse_args()
    if not options.iters or not options.sync or not math.isfinite(options.t0) or not 0 < options.tend <= options.t0:
        parser.error("iterations and sync must be positive, and 0 < tend <= t0 < inf")
    if options.chains is not None and not 1 <= options.chains <= INT_MAX:
        parser.error("invalid chain count")
    return options


def read_matrix(path):
    """Читает координаты городов и возвращает плоскую симметричную матрицу расстояний."""
    with open(path, encoding="utf-8") as source:
        n = int(source.readline())
        if not 3 <= n <= INT_MAX:
            raise ValueError("invalid number of cities")
        points = np.empty((n, 2), dtype=np.float64)
        for i in range(n):
            identifier, x, y = source.readline().split()
            int(identifier)
            points[i] = float(x), float(y)
        if any(line.strip() for line in source):
            raise ValueError("unexpected data after the last city")
    if not np.isfinite(points).all():
        raise ValueError("expected finite coordinates")
    matrix = np.empty((n, n), dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        for i, (x, y) in enumerate(points):
            distances = np.hypot(points[i + 1 :, 0] - x, points[i + 1 :, 1] - y)
            matrix[i, i] = 0
            matrix[i, i + 1 :] = distances
            matrix[i + 1 :, i] = distances
    if matrix.max() > sys.float_info.max / n:
        raise ValueError("distances overflow float64")
    return matrix.ravel()


def next_random(state):
    """Возвращает следующее 64-битное состояние генератора xorshift."""
    state ^= (state << 13) & UINT64_MAX
    state ^= state >> 7
    return state ^ ((state << 17) & UINT64_MAX)


class Chain:
    def __init__(self, n, distances, seed, budget):
        """Задаёт число шагов и начальный маршрут, перемешивая все города после первого."""
        self.n = n
        self.distances = distances
        self.state = seed or 0x9E3779B97F4A7C15
        self.budget = budget
        self.completed = 0
        self.tour = list(range(n))
        for i in range(n - 1, 1, -1):
            self.state = next_random(self.state)
            j = 1 + self.state % i
            self.tour[i], self.tour[j] = self.tour[j], self.tour[i]
        self.best = self.tour.copy()
        self.energy = self.length(self.tour)
        self.best_energy = self.energy

    def length(self, tour):
        """Суммирует длины рёбер маршрута, включая ребро возврата в первый город."""
        n, distances = self.n, self.distances
        length = distances[tour[-1] * n + tour[0]]
        for i in range(1, n):
            length += distances[tour[i - 1] * n + tour[i]]
        return length

    def anneal(self, sync, log_t0, log_ratio):
        """Выполняет до sync шагов 2-opt с охлаждением и пересчитывает длины маршрутов.

        log_t0 и log_ratio задают логарифм начальной температуры и логарифм
        отношения конечной температуры к начальной. В конце раунда длины
        текущего и лучшего маршрутов вычисляются заново по всем рёбрам.
        """
        n = self.n
        distances = self.distances
        tour = self.tour
        best = self.best
        state = self.state
        energy = self.energy
        best_energy = self.best_energy
        budget = self.budget
        limit = min(self.completed + sync, budget)
        random_step, exp = next_random, math.exp
        for step in range(self.completed, limit):
            state = random_step(state)
            i = 1 + state % (n - 1)
            state = random_step(state)
            j = 1 + state % (n - 2)
            if j >= i:
                j += 1
            if i > j:
                i, j = j, i
            a = tour[i - 1] * n
            b = tour[i] * n
            c = tour[j]
            d = tour[(j + 1) % n]
            left_change = distances[a + c] - distances[a + tour[i]]
            right_change = distances[b + d] - distances[c * n + d]
            delta = left_change + right_change
            if delta >= 0:
                temperature = exp(log_t0 + log_ratio * (step / budget))
                state = random_step(state)
                uniform = (state >> 11) * (2.0 ** -53)
                if uniform >= exp(-delta / temperature):
                    continue
            tour[i : j + 1] = tour[j : i - 1 : -1]
            energy += delta
            if energy < best_energy:
                best[:] = tour
                best_energy = energy
        self.state = state
        self.completed = limit
        self.energy = self.length(tour)
        self.best_energy = self.length(best)
        if self.energy < self.best_energy:
            best[:] = tour
            self.best_energy = self.energy

    def adopt(self, length, route):
        """Заменяет текущий и лучший маршруты, если общий маршрут короче лучшего в цепочке."""
        if length >= self.best_energy:
            return
        self.tour[:] = route
        self.best[:] = route
        self.energy = length
        self.best_energy = length


def broadcast_graph(mpi, path):
    """Читает граф на процессе с рангом 0 и рассылает матрицу расстояний всем процессам."""
    size = array("i", [0])
    if mpi.rank == 0:
        distances = read_matrix(path)
        size[0] = math.isqrt(distances.size)
    mpi.broadcast_ints(size)
    n = size[0]
    if mpi.rank != 0:
        distances = np.empty(n * n, dtype=np.float64)
    for offset in range(0, distances.size, INT_MAX):
        mpi.broadcast_doubles(distances[offset : offset + INT_MAX])
    return n, memoryview(distances)


def run(mpi, options):
    """Распределяет цепочки по MPI-процессам и печатает итог замера на процессе с рангом 0.

    После каждого раунда процессы находят наименьшую длину и рассылают
    соответствующий маршрут. В итог замера входит максимальное время среди процессов.
    """
    rank = mpi.rank
    workers = mpi.size
    n, distances = broadcast_graph(mpi, options.input)
    best_route = array("i", [0]) * n
    chain_count = options.chains or workers
    per_worker, extra_chains = divmod(chain_count, workers)
    first = rank * per_worker + min(rank, extra_chains)
    count = per_worker
    if rank < extra_chains:
        count += 1
    budget, extra_steps = divmod(options.iters, chain_count)
    largest = budget
    if extra_steps:
        largest += 1
    rounds = (largest - 1) // options.sync + 1
    log_t0 = math.log(options.t0)
    log_ratio = math.log(options.tend) - log_t0

    mpi.barrier()
    start = mpi.wtime()
    chains = []
    for index in range(first, first + count):
        seed = (options.seed + index) & UINT64_MAX
        chain_budget = budget
        if index < extra_steps:
            chain_budget += 1
        chains.append(Chain(n, distances, seed, chain_budget))
    for _ in range(rounds):
        winner = None
        best_length = math.inf
        for chain in chains:
            chain.anneal(options.sync, log_t0, log_ratio)
            if chain.best_energy < best_length:
                winner = chain
                best_length = chain.best_energy
        length, owner = mpi.minloc(best_length)
        if rank == owner:
            best_route[:] = array("i", winner.best)
        mpi.broadcast_ints(best_route, owner)
        for chain in chains:
            chain.adopt(length, best_route)
    elapsed = mpi.max_time(mpi.wtime() - start)
    if rank == 0:
        print(f"IMPL=py_mpi PROCS={workers} N={n} ITERS={options.iters} BEST_DIST={length:.6f} TIME_SEC={elapsed:.6f}")


def main():
    options = read_options()
    backend = os.environ.get("TSP_MPI_BACKEND", "ctypes")
    try:
        if backend == "mpi4py":
            from mpi4py_transport import Mpi4pyTransport as Transport
        elif backend == "ctypes":
            from mpi_transport import MpiTransport as Transport
        else:
            raise RuntimeError(f"Unknown TSP_MPI_BACKEND={backend!r}: expected ctypes or mpi4py")
        mpi = Transport()
    except (ImportError, OSError, RuntimeError) as error:
        print(error, file=sys.stderr, flush=True)
        return 1
    try:
        run(mpi, options)
    except (Exception, KeyboardInterrupt) as error:
        print(f"rank {mpi.rank}: {error}", file=sys.stderr, flush=True)
        mpi.abort(1)
        return 1
    mpi.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
