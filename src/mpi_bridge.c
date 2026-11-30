#include <mpi.h>
#include <stddef.h>

int tsp_mpi_init(int *rank, int *size) {
    int status = MPI_Init(NULL, NULL);
    if (status != MPI_SUCCESS) return status;
    MPI_Comm_rank(MPI_COMM_WORLD, rank);
    MPI_Comm_size(MPI_COMM_WORLD, size);
    return MPI_SUCCESS;
}

void tsp_mpi_broadcast_ints(int *values, int count, int root) {
    MPI_Bcast(values, count, MPI_INT, root, MPI_COMM_WORLD);
}

void tsp_mpi_broadcast_doubles(double *values, int count, int root) {
    MPI_Bcast(values, count, MPI_DOUBLE, root, MPI_COMM_WORLD);
}

double tsp_mpi_minloc(double length, int rank, int *owner) {
    struct { double length; int rank; } local = {length, rank}, winner;
    MPI_Allreduce(&local, &winner, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);
    *owner = winner.rank;
    return winner.length;
}

double tsp_mpi_max_time(double elapsed) {
    double maximum = 0;
    MPI_Reduce(&elapsed, &maximum, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    return maximum;
}

void tsp_mpi_barrier(void) { MPI_Barrier(MPI_COMM_WORLD); }
double tsp_mpi_wtime(void) { return MPI_Wtime(); }
void tsp_mpi_finalize(void) { MPI_Finalize(); }
void tsp_mpi_abort(int code) { MPI_Abort(MPI_COMM_WORLD, code); }
