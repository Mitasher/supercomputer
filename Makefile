CC = gcc
MPICC ?= mpicc
BIN_DIR ?= bin
CPPFLAGS += -D_POSIX_C_SOURCE=200809L
CFLAGS ?= -Wall -Wextra -std=c11
LDLIBS += -lm

.PHONY: all py_mpi clean
all: $(BIN_DIR)/sa_pthreads $(BIN_DIR)/sa_openmp $(BIN_DIR)/sa_mpi py_mpi

py_mpi: $(BIN_DIR)/libtsp_mpi.so

$(BIN_DIR):
	mkdir -p $@

$(BIN_DIR)/sa_pthreads: src/sa_pthreads.c src/common.h | $(BIN_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -O3 -pthread $(LDFLAGS) -o $@ $< $(LDLIBS)

$(BIN_DIR)/sa_openmp: src/sa_openmp.c src/common.h | $(BIN_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -O3 -fopenmp $(LDFLAGS) -o $@ $< $(LDLIBS)

$(BIN_DIR)/sa_mpi: src/sa_mpi.c src/common.h | $(BIN_DIR)
	$(MPICC) $(CPPFLAGS) $(CFLAGS) -O3 $(LDFLAGS) -o $@ $< $(LDLIBS)

$(BIN_DIR)/libtsp_mpi.so: src/mpi_bridge.c | $(BIN_DIR)
	$(MPICC) $(CPPFLAGS) $(CFLAGS) -O3 -fPIC -shared $(LDFLAGS) -o $@ $<

clean:
	rm -f $(BIN_DIR)/sa_pthreads $(BIN_DIR)/sa_openmp $(BIN_DIR)/sa_mpi $(BIN_DIR)/libtsp_mpi.so
