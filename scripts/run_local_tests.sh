#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ -n ${TSP_ENV_FILE:-} ]]; then
    source "$TSP_ENV_FILE"
fi
python=${PYTHON:-python3}
if [[ ${OSTYPE:-} == msys* || ${OSTYPE:-} == cygwin* ]]; then
    echo 'Use WSL or Linux for the pthreads and MPI builds.' >&2
    exit 1
fi
for tool in make gcc mpicc "$python"; do
    command -v "$tool" >/dev/null || { echo "Missing command: $tool" >&2; exit 1; }
done
"$python" -c 'import numpy'
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
make
"$python" tests/generate_tests.py
"$python" tests/run_tests.py "$@"
