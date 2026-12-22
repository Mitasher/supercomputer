import numpy as np
from mpi4py import MPI


class Mpi4pyTransport:
    def __init__(self):
        """Использует тот же коммуникатор и типы MPI, что и C-мост."""
        self.comm = MPI.COMM_WORLD
        self.rank, self.size = self.comm.Get_rank(), self.comm.Get_size()
        self.barrier, self.wtime = self.comm.Barrier, MPI.Wtime
        self.close, self.abort = MPI.Finalize, self.comm.Abort

        candidate_dtype = np.dtype([("length", np.double), ("rank", np.intc)], align=True)
        self.candidate = np.zeros(1, dtype=candidate_dtype)
        self.winner = np.zeros_like(self.candidate)
        self.candidate["rank"] = self.rank

    def broadcast_ints(self, values, root=0):
        self.comm.Bcast([values, MPI.INT], root=root)

    def broadcast_doubles(self, values):
        self.comm.Bcast([values, MPI.DOUBLE], root=0)

    def minloc(self, length):
        self.candidate["length"] = length
        self.comm.Allreduce([self.candidate, 1, MPI.DOUBLE_INT],
                            [self.winner, 1, MPI.DOUBLE_INT], op=MPI.MINLOC)
        length, owner = self.winner[0]
        return float(length), int(owner)

    def max_time(self, elapsed):
        return self.comm.reduce(elapsed, op=MPI.MAX, root=0)
