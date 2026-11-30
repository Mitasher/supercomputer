#include <mpi.h>
#include "common.h"

static void abort_mpi(void) { MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE); }

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    parallel_abort = abort_mpi;
    int rank, workers;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &workers);
    Options options = parse_options(argc, argv, 1);
    Graph graph = {0};
    if (rank == 0) graph = read_graph(options.input);
    MPI_Bcast(&graph.n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0) graph.dist = new_matrix(graph.n);
    size_t entries = (size_t)graph.n * graph.n;
    for (size_t offset = 0; offset < entries;) {
        size_t remaining = entries - offset;
        int chunk = remaining > INT_MAX ? INT_MAX : (int)remaining;
        MPI_Bcast(graph.dist + offset, chunk, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        offset += chunk;
    }
    Chain chain = new_chain(&graph);
    int *best = allocate(graph.n, sizeof(*best));
    struct { double length; int rank; } candidate, winner;
    uint64_t rounds = round_count(&options, workers);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    init_chain(&chain, &graph, &options, workers, rank);
    for (uint64_t round = 0; round < rounds; ++round) {
        anneal_round(&chain, &graph, &options);
        candidate.length = chain.best_energy;
        candidate.rank = rank;
        MPI_Allreduce(&candidate, &winner, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);
        if (rank == winner.rank) copy_tour(best, chain.best, graph.n);
        MPI_Bcast(best, graph.n, MPI_INT, winner.rank, MPI_COMM_WORLD);
        adopt_best(&chain, winner.length, best, graph.n);
    }
    double elapsed = MPI_Wtime() - start, max_elapsed;
    MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) report("c_mpi", workers, graph.n, options.iters, winner.length, max_elapsed);

    free_chain(&chain);
    free(best);
    free(graph.dist);
    MPI_Finalize();
    return 0;
}
