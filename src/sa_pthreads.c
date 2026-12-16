#include <pthread.h>
#include "common.h"

typedef struct {
    Graph graph;
    Options options;
    pthread_barrier_t barrier;
    pthread_mutex_t mutex;
    double best_energy;
    int *best;
    uint64_t best_round;
    int best_rank;
} Shared;

typedef struct {
    Shared *shared;
    WorkerChains chains;
    int rank;
} Worker;

/** Ждёт на барьере, пока до него дойдут все потоки. */
static void wait_for_workers(pthread_barrier_t *barrier) {
    int status = pthread_barrier_wait(barrier);
    if (status && status != PTHREAD_BARRIER_SERIAL_THREAD) fail("pthread_barrier_wait failed");
}

/** Обновляет общий результат раунда под мьютексом. При равной длине выбирает поток с меньшим номером. */
static void publish_result(Worker *worker, const Chain *winner, uint64_t round) {
    if (winner == NULL) return;

    Shared *shared = worker->shared;
    if (pthread_mutex_lock(&shared->mutex)) fail("pthread_mutex_lock failed");
    int earlier_rank = worker->rank < shared->best_rank;
    int same_length = winner->best_energy == shared->best_energy;
    if (round != shared->best_round || winner->best_energy < shared->best_energy ||
        (same_length && earlier_rank)) {
        shared->best_round = round;
        shared->best_rank = worker->rank;
        shared->best_energy = winner->best_energy;
        copy_tour(shared->best, winner->best, shared->graph.n);
    }
    if (pthread_mutex_unlock(&shared->mutex)) fail("pthread_mutex_unlock failed");
}

/**
 * Выполняет поиск для назначенных цепочек и обменивается лучшим маршрутом.
 * Первый барьер завершает публикацию результатов всех потоков. Второй
 * гарантирует, что все потоки прочитали результат до начала следующего раунда.
 */
static void *run_worker(void *arg) {
    Worker *worker = arg;
    Shared *shared = worker->shared;
    WorkerChains chains = worker->chains;
    int n = shared->graph.n;
    init_worker_chains(chains, &shared->graph, &shared->options);
    uint64_t rounds = round_count(&shared->options);
    for (uint64_t round = 0; round < rounds; ++round) {
        Chain *winner = anneal_worker_chains(chains, &shared->graph, &shared->options);
        publish_result(worker, winner, round);
        wait_for_workers(&shared->barrier);
        adopt_worker_best(chains, shared->best_energy, shared->best, n);
        wait_for_workers(&shared->barrier);
    }
    return NULL;
}

int main(int argc, char **argv) {
    Options options = parse_options(argc, argv, 0);
    Graph graph = read_graph(options.input);
    int count = options.threads;
    if (!options.chains) options.chains = count;
    Shared shared = {.graph = graph, .options = options, .best_energy = INFINITY,
                     .best = allocate(graph.n, sizeof(int)), .best_round = UINT64_MAX};
    if (pthread_barrier_init(&shared.barrier, NULL, (unsigned)count) ||
        pthread_mutex_init(&shared.mutex, NULL)) fail("Cannot initialize pthread synchronization");
    Worker *workers = allocate(count, sizeof(*workers));
    pthread_t *handles = allocate(count, sizeof(*handles));
    for (int rank = 0; rank < count; ++rank) {
        workers[rank].shared = &shared;
        workers[rank].rank = rank;
        workers[rank].chains = new_worker_chains(&graph, options.chains, count, rank);
    }

    double start = wall_time();
    for (int rank = 0; rank < count; ++rank)
        if (pthread_create(&handles[rank], NULL, run_worker, &workers[rank])) fail("pthread_create failed");
    for (int rank = 0; rank < count; ++rank)
        if (pthread_join(handles[rank], NULL)) fail("pthread_join failed");
    double elapsed = wall_time() - start;

    report("pthreads", count, graph.n, options.iters, shared.best_energy, elapsed);
    for (int rank = 0; rank < count; ++rank) free_worker_chains(workers[rank].chains);
    pthread_mutex_destroy(&shared.mutex);
    pthread_barrier_destroy(&shared.barrier);
    free(workers);
    free(handles);
    free(shared.best);
    free(graph.dist);
    return 0;
}
