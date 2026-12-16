import ctypes as ct
import os
from pathlib import Path


class MpiTransport:
    def __init__(self):
        """Загружает C-библиотеку через ctypes, задаёт сигнатуры функций и запускает MPI."""
        default_path = Path(__file__).resolve().parents[1] / "bin" / "libtsp_mpi.so"
        path = Path(os.environ.get("TSP_MPI_LIBRARY", default_path)).resolve()
        try:
            lib = ct.CDLL(str(path), mode=ct.RTLD_GLOBAL)
        except OSError as error:
            raise RuntimeError(f"Cannot load {path}. Run 'make py_mpi' with the MPI module loaded: {error}") from error

        signature = (
            ("init", ct.c_int, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)),
            ("broadcast_ints", None, ct.c_void_p, ct.c_int, ct.c_int),
            ("broadcast_doubles", None, ct.c_void_p, ct.c_int, ct.c_int),
            ("minloc", ct.c_double, ct.c_double, ct.c_int, ct.POINTER(ct.c_int)),
            ("max_time", ct.c_double, ct.c_double),
            ("barrier", None),
            ("wtime", ct.c_double),
            ("finalize", None),
            ("abort", None, ct.c_int),
        )
        for name, result, *arguments in signature:
            function = getattr(lib, f"tsp_mpi_{name}")
            function.restype, function.argtypes = result, arguments

        rank, size = ct.c_int(), ct.c_int()
        if lib.tsp_mpi_init(ct.byref(rank), ct.byref(size)) != 0:
            raise RuntimeError("MPI_Init failed")
        self.rank, self.size = rank.value, size.value
        self.lib = lib
        self.owner = ct.c_int()
        self.barrier, self.wtime = lib.tsp_mpi_barrier, lib.tsp_mpi_wtime
        self.max_time = lib.tsp_mpi_max_time
        self.close, self.abort = lib.tsp_mpi_finalize, lib.tsp_mpi_abort

    def broadcast_ints(self, values, root=0):
        """Рассылает целочисленный буфер из процесса с указанным рангом."""
        address, count = values.buffer_info()
        self.lib.tsp_mpi_broadcast_ints(address, count, root)

    def broadcast_doubles(self, values):
        """Рассылает буфер NumPy с числами double из процесса с рангом 0."""
        self.lib.tsp_mpi_broadcast_doubles(values.ctypes.data, values.size, 0)

    def minloc(self, length):
        """Возвращает всем процессам наименьшую длину и ранг процесса с этой длиной."""
        winner = self.lib.tsp_mpi_minloc(length, self.rank, ct.byref(self.owner))
        return winner, self.owner.value
