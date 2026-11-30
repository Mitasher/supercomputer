#include <omp.h>
#include "common.h"

int main(int argc, char **argv) {
    Options options = parse_options(argc, argv, 0);
    Graph graph = read_graph(options.input);
    int count = options.threads;
    Chain *chains = allocate(count, sizeof(*chains));
    for (int rank = 0; rank < count; ++rank) chains[rank] = new_chain(&graph);
    int *best = allocate(graph.n, sizeof(*best));
    double best_energy = INFINITY;
    uint64_t rounds = round_count(&options, count);
    omp_set_dynamic(0);

    double start = wall_time();
    #pragma omp parallel num_threads(count) default(none) shared(count, chains, graph, options, rounds, best, best_energy)
    {
        if (omp_get_num_threads() != count) {
            #pragma omp single
            fail("OpenMP runtime provided fewer threads than requested");
        }
        int rank = omp_get_thread_num();
        Chain *chain = &chains[rank];
        init_chain(chain, &graph, &options, count, rank);
        for (uint64_t round = 0; round < rounds; ++round) {
            anneal_round(chain, &graph, &options);
            #pragma omp barrier
            #pragma omp single
            {
                int winner = 0;
                for (int candidate = 1; candidate < count; ++candidate)
                    if (chains[candidate].best_energy < chains[winner].best_energy) winner = candidate;
                if (chains[winner].best_energy < best_energy) {
                    best_energy = chains[winner].best_energy;
                    copy_tour(best, chains[winner].best, graph.n);
                }
            }
            adopt_best(chain, best_energy, best, graph.n);
            #pragma omp barrier
        }
    }
    double elapsed = wall_time() - start;

    report("openmp", count, graph.n, options.iters, best_energy, elapsed);
    for (int rank = 0; rank < count; ++rank) free_chain(&chains[rank]);
    free(chains);
    free(best);
    free(graph.dist);
    return 0;
}
