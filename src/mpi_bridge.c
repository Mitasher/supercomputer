#include <mpi.h>
#include <stddef.h>

/** Запускает MPI и записывает ранг текущего процесса и размер коммуникатора. */
int tsp_mpi_init(int *rank, int *size) {
    int status = MPI_Init(NULL, NULL);
    if (status != MPI_SUCCESS) return status;
    MPI_Comm_rank(MPI_COMM_WORLD, rank);
    MPI_Comm_size(MPI_COMM_WORLD, size);
    return MPI_SUCCESS;
}

/** Рассылает целочисленный буфер из процесса с рангом root. */
void tsp_mpi_broadcast_ints(int *values, int count, int root) {
    MPI_Bcast(values, count, MPI_INT, root, MPI_COMM_WORLD);
}

/** Рассылает буфер чисел double из процесса с рангом root. */
void tsp_mpi_broadcast_doubles(double *values, int count, int root) {
    MPI_Bcast(values, count, MPI_DOUBLE, root, MPI_COMM_WORLD);
}

/** Возвращает всем процессам наименьшую длину и записывает ранг её владельца в owner. */
double tsp_mpi_minloc(double length, int rank, int *owner) {
    struct { double length; int rank; } local = {length, rank}, winner;
    MPI_Allreduce(&local, &winner, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);
    *owner = winner.rank;
    return winner.length;
}

/** Собирает максимальное время работы на процессе с рангом 0. */
double tsp_mpi_max_time(double elapsed) {
    double maximum = 0;
    MPI_Reduce(&elapsed, &maximum, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    return maximum;
}

/** Синхронизирует все процессы в MPI_COMM_WORLD. */
void tsp_mpi_barrier(void) { MPI_Barrier(MPI_COMM_WORLD); }
/** Возвращает показание таймера MPI в секундах. */
double tsp_mpi_wtime(void) { return MPI_Wtime(); }
/** Завершает работу с MPI. */
void tsp_mpi_finalize(void) { MPI_Finalize(); }
/** Аварийно завершает процессы MPI с заданным кодом ошибки. */
void tsp_mpi_abort(int code) { MPI_Abort(MPI_COMM_WORLD, code); }
