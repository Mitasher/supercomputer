#include <mpi.h>
#include "common.h"

/** Аварийно завершает все процессы MPI при ошибке. */
static void abort_mpi(void) {
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
}

/** Читает граф на процессе с рангом 0 и рассылает матрицу частями в пределах MPI-счётчика типа int. */
static Graph broadcast_graph(const char *input, int rank) {
    Graph graph = {0};
    if (rank == 0) graph = read_graph(input);
    MPI_Bcast(&graph.n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0) graph.dist = new_matrix(graph.n);
    size_t entries = (size_t)graph.n * graph.n;
    for (size_t offset = 0; offset < entries;) {
        size_t remaining = entries - offset;
        int chunk = remaining > INT_MAX ? INT_MAX : (int)remaining;
        MPI_Bcast(graph.dist + offset, chunk, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        offset += chunk;
    }
    return graph;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    parallel_abort = abort_mpi;
    int rank, workers;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &workers);
    Options options = parse_options(argc, argv, 1);
    if (!options.chains) options.chains = workers;
    Graph graph = broadcast_graph(options.input, rank);
    WorkerChains chains = new_worker_chains(&graph, options.chains, workers, rank);
    int *best = allocate(graph.n, sizeof(*best));
    struct { double length; int rank; } candidate, winner;
    uint64_t rounds = round_count(&options);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    init_worker_chains(chains, &graph, &options);
    for (uint64_t round = 0; round < rounds; ++round) {
        Chain *chain = anneal_worker_chains(chains, &graph, &options);
        candidate.length = INFINITY;
        if (chain != NULL) candidate.length = chain->best_energy;
        candidate.rank = rank;
        MPI_Allreduce(&candidate, &winner, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);
        if (rank == winner.rank) copy_tour(best, chain->best, graph.n);
        MPI_Bcast(best, graph.n, MPI_INT, winner.rank, MPI_COMM_WORLD);
        adopt_worker_best(chains, winner.length, best, graph.n);
    }
    double elapsed = MPI_Wtime() - start, max_elapsed;
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) report("c_mpi", workers, graph.n, options.iters, winner.length, max_elapsed);

    free_worker_chains(chains);
    free(best);
    free(graph.dist);
    MPI_Finalize();
    return 0;
}
