#include <pthread.h>
#include "common.h"

typedef struct {
    Graph graph;
    Options options;
    pthread_barrier_t barrier;
    pthread_mutex_t mutex;
    double best_energy;
    int *best;
    int best_rank;
} Shared;

typedef struct { Shared *shared; int rank; Chain chain; } Worker;

static void wait_for_workers(pthread_barrier_t *barrier) {
    int status = pthread_barrier_wait(barrier);
    if (status && status != PTHREAD_BARRIER_SERIAL_THREAD) fail("pthread_barrier_wait failed");
}

static void *run_chain(void *arg) {
    Worker *worker = arg;
    Shared *shared = worker->shared;
    Chain *chain = &worker->chain;
    int workers = shared->options.threads, n = shared->graph.n;
    init_chain(chain, &shared->graph, &shared->options, workers, worker->rank);
    uint64_t rounds = round_count(&shared->options, workers);
    for (uint64_t round = 0; round < rounds; ++round) {
        anneal_round(chain, &shared->graph, &shared->options);
        if (pthread_mutex_lock(&shared->mutex)) fail("pthread_mutex_lock failed");
        if (chain->best_energy < shared->best_energy ||
            (chain->best_energy == shared->best_energy && worker->rank < shared->best_rank)) {
            shared->best_energy = chain->best_energy;
            shared->best_rank = worker->rank;
            copy_tour(shared->best, chain->best, n);
        }
        if (pthread_mutex_unlock(&shared->mutex)) fail("pthread_mutex_unlock failed");
        wait_for_workers(&shared->barrier);
        adopt_best(chain, shared->best_energy, shared->best, n);
        wait_for_workers(&shared->barrier);
    }
    return NULL;
}

int main(int argc, char **argv) {
    Options options = parse_options(argc, argv, 0);
    Graph graph = read_graph(options.input);
    int count = options.threads;
    Shared shared = {.graph = graph, .options = options, .best_energy = INFINITY,
                     .best = allocate(graph.n, sizeof(int)), .best_rank = count};
    if (pthread_barrier_init(&shared.barrier, NULL, (unsigned)count) ||
        pthread_mutex_init(&shared.mutex, NULL)) fail("Cannot initialize pthread synchronization");
    Worker *workers = allocate(count, sizeof(*workers));
    pthread_t *handles = allocate(count, sizeof(*handles));
    for (int rank = 0; rank < count; ++rank)
        workers[rank] = (Worker){&shared, rank, new_chain(&graph)};

    double start = wall_time();
    for (int rank = 0; rank < count; ++rank)
        if (pthread_create(&handles[rank], NULL, run_chain, &workers[rank])) fail("pthread_create failed");
    for (int rank = 0; rank < count; ++rank)
        if (pthread_join(handles[rank], NULL)) fail("pthread_join failed");
    double elapsed = wall_time() - start;

    report("pthreads", count, graph.n, options.iters, shared.best_energy, elapsed);
    for (int rank = 0; rank < count; ++rank) free_chain(&workers[rank].chain);
    pthread_mutex_destroy(&shared.mutex);
    pthread_barrier_destroy(&shared.barrier);
    free(workers);
    free(handles);
    free(shared.best);
    free(graph.dist);
    return 0;
}
