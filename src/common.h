#ifndef TSP_COMMON_H
#define TSP_COMMON_H

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    const char *input;
    uint64_t iters, sync, seed;
    double t0, tend;
    int threads, chains;
} Options;

typedef struct { int n; double *dist; } Graph;

typedef struct {
    int *tour, *best;
    uint64_t rng, completed, budget;
    double energy, best_energy;
} Chain;

typedef struct {
    Chain *items;
    int first, count;
} WorkerChains;

static void (*parallel_abort)(void);

/** Печатает ошибку, при наличии вызывает обработчик общего завершения и завершает программу. */
static inline void fail(const char *message) {
    fprintf(stderr, "%s\n", message);
    if (parallel_abort) parallel_abort();
    exit(EXIT_FAILURE);
}

/** Выделяет память для массива с проверкой переполнения размера. */
static inline void *allocate(size_t count, size_t width) {
    if (count > SIZE_MAX / width) fail("Allocation size overflow");
    void *memory = malloc(count * width);
    if (!memory) fail("Out of memory");
    return memory;
}

/** Читает беззнаковое 64-битное число в десятичной записи. */
static inline uint64_t parse_uint(const char *value) {
    char *end;
    if (*value < '0' || *value > '9') fail("Expected an unsigned integer");
    errno = 0;
    uintmax_t number = strtoumax(value, &end, 10);
    if (errno || *end || number > UINT64_MAX) fail("Invalid unsigned integer");
    return (uint64_t)number;
}

/** Проверяет начальное значение генератора и приводит его к uint64_t. */
static inline uint64_t parse_seed(const char *value) {
    if (*value != '-') return parse_uint(value + (*value == '+'));
    char *end;
    errno = 0;
    intmax_t number = strtoimax(value, &end, 10);
    if (errno || end == value || *end || number < INT64_MIN) fail("Invalid seed");
    return (uint64_t)number;
}

/** Проверяет, что температура положительна и имеет конечное значение. */
static inline double parse_temp(const char *value) {
    char *end;
    double temperature = strtod(value, &end);
    if (end == value || *end || !isfinite(temperature) || temperature <= 0)
        fail("Expected a finite positive temperature");
    return temperature;
}

/** Читает положительное число потоков или цепочек в диапазоне int. */
static inline int parse_count(const char *value) {
    uint64_t count = parse_uint(value);
    if (count == 0 || count > INT_MAX) fail("Invalid thread or chain count");
    return (int)count;
}

/** Читает параметры отжига и проверяет их согласованность. В MPI число процессов задаёт команда запуска. */
static inline Options parse_options(int argc, char **argv, int mpi) {
    enum { INPUT = 1, ITERS = 2, T0 = 4, TEND = 8, SYNC = 16, SEED = 32, THREADS = 64, CHAINS = 128 };
    const int required = INPUT | ITERS | T0 | TEND | SYNC | SEED;
    Options options = {.threads = 1};
    int seen = 0;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) fail("Missing option value");
        const char *key = argv[i];
        const char *value = argv[i + 1];
        int flag;
        if (strcmp(key, "--input") == 0) {
            flag = INPUT;
            options.input = value;
        } else if (strcmp(key, "--iters") == 0) {
            flag = ITERS;
            options.iters = parse_uint(value);
        } else if (strcmp(key, "--t0") == 0) {
            flag = T0;
            options.t0 = parse_temp(value);
        } else if (strcmp(key, "--tend") == 0) {
            flag = TEND;
            options.tend = parse_temp(value);
        } else if (strcmp(key, "--sync") == 0) {
            flag = SYNC;
            options.sync = parse_uint(value);
        } else if (strcmp(key, "--seed") == 0) {
            flag = SEED;
            options.seed = parse_seed(value);
        } else if (strcmp(key, "--chains") == 0) {
            flag = CHAINS;
            options.chains = parse_count(value);
        } else if (strcmp(key, "--threads") == 0 && !mpi) {
            flag = THREADS;
            options.threads = parse_count(value);
        } else {
            fail("Unknown option (MPI worker count is set by the launcher)");
        }
        if (seen & flag) fail("Duplicate option");
        seen |= flag;
    }
    if ((seen & required) != required || !options.iters || !options.sync || options.tend > options.t0)
        fail("Usage: --input FILE --iters N --t0 T --tend T --sync N --seed N [--chains N] [--threads N for C threads]");
    return options;
}

/** Выделяет память для квадратной матрицы расстояний. */
static inline double *new_matrix(int n) {
    return allocate((size_t)n, (size_t)n * sizeof(double));
}

/** Преобразует строку в координату и проверяет, что значение конечно. */
static inline double parse_coordinate(const char *text) {
    char *end;
    double value = strtod(text, &end);
    if (end == text || *end || !isfinite(value)) fail("Expected a finite coordinate");
    return value;
}

/** Читает координаты городов и строит симметричную матрицу евклидовых расстояний. */
static inline Graph read_graph(const char *path) {
    FILE *file = fopen(path, "r");
    if (!file) fail("Cannot open input file");
    char *line = NULL, extra;
    size_t capacity = 0;
    if (getline(&line, &capacity, file) < 0) fail("Missing number of cities");
    const char *space = " \t\r\n\v\f";
    char *cursor, *word = strtok_r(line, space, &cursor);
    if (!word || strtok_r(NULL, space, &cursor)) fail("Invalid city count line");
    uint64_t count = parse_uint(word);
    if (count < 3 || count > INT_MAX || count > SIZE_MAX / sizeof(double)) fail("Invalid number of cities");
    int n = (int)count;
    double *x = allocate(n, sizeof(*x)), *y = allocate(n, sizeof(*y));
    for (int i = 0; i < n; ++i) {
        if (getline(&line, &capacity, file) < 0) fail("Missing city row");
        const char *id = strtok_r(line, space, &cursor);
        const char *x_text = strtok_r(NULL, space, &cursor);
        const char *y_text = strtok_r(NULL, space, &cursor);
        if (!id || !x_text || !y_text || strtok_r(NULL, space, &cursor)) fail("Expected a row with id x y");
        if (*id == '+' || *id == '-') ++id;
        size_t digits = strspn(id, "0123456789");
        if (!digits || id[digits]) fail("Expected an integer city identifier");
        x[i] = parse_coordinate(x_text);
        y[i] = parse_coordinate(y_text);
    }
    while (getline(&line, &capacity, file) >= 0)
        if (sscanf(line, " %c", &extra) == 1) fail("Unexpected data after the last city");
    if (ferror(file)) fail("Cannot read input file");
    free(line);
    fclose(file);

    Graph graph = {n, new_matrix(n)};
    for (int i = 0; i < n; ++i) {
        graph.dist[(size_t)i * n + i] = 0;
        for (int j = i + 1; j < n; ++j) {
            double distance = hypot(x[i] - x[j], y[i] - y[j]);
            if (!isfinite(distance) || !isfinite(distance * n)) fail("Distances overflow float64");
            graph.dist[(size_t)i * n + j] = graph.dist[(size_t)j * n + i] = distance;
        }
    }
    free(x);
    free(y);
    return graph;
}

/** Возвращает расстояние между городами из матрицы. */
static inline double edge(const Graph *graph, int a, int b) {
    return graph->dist[(size_t)a * graph->n + b];
}

/** Суммирует длины всех рёбер, включая возврат в первый город. */
static inline double tour_length(const Graph *graph, const int *tour) {
    double length = edge(graph, tour[graph->n - 1], tour[0]);
    for (int i = 1; i < graph->n; ++i) length += edge(graph, tour[i - 1], tour[i]);
    return length;
}

/** Вычисляет изменение длины при развороте позиций от i до j включительно по двум граничным рёбрам. */
static inline double delta_2opt(const Graph *graph, const int *tour, int i, int j) {
    int a = tour[i - 1];
    int b = tour[i];
    int c = tour[j];
    int d = tour[(j + 1) % graph->n];
    return (edge(graph, a, c) - edge(graph, a, b)) + (edge(graph, b, d) - edge(graph, c, d));
}

/** Выполняет шаг генератора xorshift, обновляя и возвращая его состояние. */
static inline uint64_t next_random(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

/** Преобразует начальное значение в состояние генератора, заменяя ноль ненулевой константой. */
static inline uint64_t seed_state(uint64_t seed) {
    return seed ? seed : UINT64_C(0x9e3779b97f4a7c15);
}

/** Делит шаги поровну между цепочками, выделяя по одному дополнительному шагу первым цепочкам. */
static inline uint64_t budget_for(const Options *options, int index) {
    uint64_t budget = options->iters / options->chains;
    uint64_t remainder = options->iters % options->chains;
    if ((uint64_t)index < remainder) ++budget;
    return budget;
}

/** Определяет число раундов обмена по бюджету самой длинной цепочки. */
static inline uint64_t round_count(const Options *options) {
    uint64_t largest = budget_for(options, 0);
    return (largest - 1) / options->sync + 1;
}

/** Копирует порядок обхода городов в другой буфер. */
static inline void copy_tour(int *target, const int *source, int n) {
    memcpy(target, source, (size_t)n * sizeof(*target));
}

/** Меняет местами два целых значения. */
static inline void swap_ints(int *first, int *second) {
    int temporary = *first;
    *first = *second;
    *second = temporary;
}

/** Сохраняет текущий маршрут, если его длина меньше лучшей известной для цепочки. */
static inline void save_improved_tour(Chain *chain, int n) {
    if (chain->energy < chain->best_energy) {
        copy_tour(chain->best, chain->tour, n);
        chain->best_energy = chain->energy;
    }
}

/** Создаёт цепочку и выделяет буферы для текущего и лучшего маршрутов. */
static inline Chain new_chain(const Graph *graph) {
    return (Chain){.tour = allocate(graph->n, sizeof(int)), .best = allocate(graph->n, sizeof(int))};
}

/** Задаёт генератор и бюджет по индексу цепочки, перемешивает все города после первого. */
static inline void init_chain(Chain *chain, const Graph *graph, const Options *options, int index) {
    chain->rng = seed_state(options->seed + (uint64_t)index);
    chain->budget = budget_for(options, index);
    for (int i = 0; i < graph->n; ++i) chain->tour[i] = i;
    for (int i = graph->n - 1; i > 1; --i) {
        int j = 1 + (int)(next_random(&chain->rng) % i);
        swap_ints(&chain->tour[i], &chain->tour[j]);
    }
    copy_tour(chain->best, chain->tour, graph->n);
    chain->energy = tour_length(graph, chain->tour);
    chain->best_energy = chain->energy;
}

/**
 * Выполняет до sync шагов 2-opt, учитывая остаток бюджета цепочки.
 * Температура зависит от доли выполненных шагов. В конце раунда
 * длины текущего и лучшего маршрутов пересчитываются по всем рёбрам.
 */
static inline void anneal_round(Chain *chain, const Graph *graph, const Options *options) {
    uint64_t remaining = chain->budget - chain->completed;
    uint64_t limit = chain->completed + (remaining < options->sync ? remaining : options->sync);
    double log_t0 = log(options->t0);
    double log_ratio = log(options->tend) - log_t0;
    int n = graph->n;
    for (; chain->completed < limit; ++chain->completed) {
        int i = 1 + (int)(next_random(&chain->rng) % (n - 1));
        int j = 1 + (int)(next_random(&chain->rng) % (n - 2));
        if (j >= i) ++j;
        if (i > j) swap_ints(&i, &j);
        double delta = delta_2opt(graph, chain->tour, i, j);
        if (delta >= 0) {
            double fraction = (double)chain->completed / (double)chain->budget;
            double temperature = exp(log_t0 + log_ratio * fraction);
            double uniform = (double)(next_random(&chain->rng) >> 11) * 0x1p-53;
            if (uniform >= exp(-delta / temperature)) continue;
        }
        for (int left = i, right = j; left < right; ++left, --right)
            swap_ints(&chain->tour[left], &chain->tour[right]);
        chain->energy += delta;
        save_improved_tour(chain, n);
    }
    chain->energy = tour_length(graph, chain->tour);
    chain->best_energy = tour_length(graph, chain->best);
    save_improved_tour(chain, n);
}

/** Заменяет текущий и лучший маршруты, если общий маршрут улучшает результат цепочки. */
static inline void adopt_best(Chain *chain, double length, const int *tour, int n) {
    if (length >= chain->best_energy) return;
    copy_tour(chain->tour, tour, n);
    copy_tour(chain->best, tour, n);
    chain->energy = length;
    chain->best_energy = length;
}

/** Освобождает оба буфера маршрутов цепочки. */
static inline void free_chain(Chain *chain) {
    free(chain->tour);
    free(chain->best);
}

/** Выделяет память для непрерывного диапазона цепочек, назначенного потоку или процессу по его номеру. */
static inline WorkerChains new_worker_chains(const Graph *graph, int chains, int workers, int rank) {
    int remainder = chains % workers;
    int per_worker = chains / workers;
    WorkerChains local = {.first = rank * per_worker, .count = per_worker};
    if (rank < remainder) {
        local.first += rank;
        ++local.count;
    } else {
        local.first += remainder;
    }
    if (local.count == 0) return local;
    local.items = allocate(local.count, sizeof(*local.items));
    for (int i = 0; i < local.count; ++i) local.items[i] = new_chain(graph);
    return local;
}

/** Инициализирует назначенные цепочки по их индексам в общем списке. */
static inline void init_worker_chains(WorkerChains local, const Graph *graph, const Options *options) {
    for (int i = 0; i < local.count; ++i)
        init_chain(&local.items[i], graph, options, local.first + i);
}

/** Выполняет раунд всех назначенных цепочек и возвращает лучшую из них или NULL при пустом списке. */
static inline Chain *anneal_worker_chains(WorkerChains local, const Graph *graph, const Options *options) {
    Chain *winner = NULL;
    for (int i = 0; i < local.count; ++i) {
        Chain *chain = &local.items[i];
        anneal_round(chain, graph, options);
        if (!winner || chain->best_energy < winner->best_energy) winner = chain;
    }
    return winner;
}

/** Передаёт общий лучший маршрут каждой назначенной цепочке. */
static inline void adopt_worker_best(WorkerChains local, double length, const int *tour, int n) {
    for (int i = 0; i < local.count; ++i) adopt_best(&local.items[i], length, tour, n);
}

/** Освобождает маршруты назначенных цепочек и массив цепочек. */
static inline void free_worker_chains(WorkerChains local) {
    for (int i = 0; i < local.count; ++i) free_chain(&local.items[i]);
    free(local.items);
}

/** Возвращает время монотонных часов в секундах. */
static inline double wall_time(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) fail("Cannot read monotonic clock");
    return now.tv_sec + now.tv_nsec * 1e-9;
}

/** Печатает строку результата в формате, который читают тесты и сценарий замеров. */
static inline void report(const char *impl, int workers, int n, uint64_t iters, double best, double elapsed) {
    printf("IMPL=%s PROCS=%d N=%d ITERS=%" PRIu64 " BEST_DIST=%.6f TIME_SEC=%.6f\n",
           impl, workers, n, iters, best, elapsed);
}

#endif
