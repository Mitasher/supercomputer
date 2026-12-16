#include <omp.h>
#include "common.h"

/** Выбирает цепочку с кратчайшим маршрутом среди результатов потоков. */
static Chain *best_chain(Chain **winners, int count) {
    Chain *winner = winners[0];
    for (int rank = 1; rank < count; ++rank) {
        Chain *candidate = winners[rank];
        if (candidate == NULL) continue;
        if (candidate->best_energy < winner->best_energy) winner = candidate;
    }
    return winner;
}

int main(int argc, char **argv) {
    Options options = parse_options(argc, argv, 0);
    Graph graph = read_graph(options.input);
    int count = options.threads;
    if (!options.chains) options.chains = count;
    WorkerChains *chains = allocate(count, sizeof(*chains));
    Chain **winners = allocate(count, sizeof(*winners));
    for (int rank = 0; rank < count; ++rank) {
        chains[rank] = new_worker_chains(&graph, options.chains, count, rank);
    }
    int *best = allocate(graph.n, sizeof(*best));
    double best_energy = INFINITY;
    uint64_t rounds = round_count(&options);
    omp_set_dynamic(0);

    double start = wall_time();
    #pragma omp parallel num_threads(count) default(none) shared(count, chains, winners, graph, options, rounds, best, best_energy)
    {
        if (omp_get_num_threads() != count) {
            #pragma omp single
            fail("OpenMP runtime provided fewer threads than requested");
        }
        int rank = omp_get_thread_num();
        WorkerChains local = chains[rank];
        init_worker_chains(local, &graph, &options);
        for (uint64_t round = 0; round < rounds; ++round) {
            winners[rank] = anneal_worker_chains(local, &graph, &options);
            #pragma omp barrier
            #pragma omp single
            {
                Chain *winner = best_chain(winners, count);
                best_energy = winner->best_energy;
                copy_tour(best, winner->best, graph.n);
            }
            adopt_worker_best(local, best_energy, best, graph.n);
            #pragma omp barrier
        }
    }
    double elapsed = wall_time() - start;

    report("openmp", count, graph.n, options.iters, best_energy, elapsed);
    for (int rank = 0; rank < count; ++rank) free_worker_chains(chains[rank]);
    free(chains);
    free(winners);
    free(best);
    free(graph.dist);
    return 0;
}
