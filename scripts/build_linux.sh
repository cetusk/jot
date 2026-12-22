#!/usr/bin/env bash
# scripts/build_linux.sh -- zero-bloat Linux x86-64 build (Ubuntu 24.04 / Google Colab, GCC 13+)
#
#   bash scripts/build_linux.sh            (or: chmod +x scripts/build_linux.sh && scripts/build_linux.sh)
#   CXX=clang++ bash scripts/build_linux.sh
#
# Produces bin/jot (and bin/jot_tests when tests/jot_adversarial_tests.cpp exists), each compiled and
# linked in one g++ invocation straight from its source: no .o / .a / .gch file is ever written inside
# the repository (-pipe keeps even the assembler input in memory), and the audit below proves it.
# The verified units are Win64-ABI machine code; the runtime enters them through JOT_MS_ABI
# (__attribute__((ms_abi))) function pointers, so no other flag is needed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CXX="${CXX:-g++}"
FLAGS=(-std=c++23 -O3 -mavx2 -mfma -pthread -Wall -Wextra -Werror -pipe "-I${ROOT}/src")

command -v "${CXX}" >/dev/null 2>&1 || { echo "[build] compiler not found: ${CXX}" >&2; exit 1; }
echo "[build] $("${CXX}" --version | head -n 1)"
mkdir -p "${ROOT}/bin"

build() {  # build <exe> <source>...  (absolute source paths: __FILE__-relative lookups work from any cwd)
    local exe="$1"
    shift
    local names=()
    for s in "$@"; do names+=("${s#"${ROOT}/"}"); done
    echo "[build] ${names[*]} -> ${exe#"${ROOT}/"}"
    "${CXX}" "${FLAGS[@]}" "$@" -o "${exe}" -ldl
}

cd "${ROOT}"
# Phase 4.7.5B: the CLI is two translation units (jot bench and its C++ baselines in jot_bench.cpp)
build "${ROOT}/bin/jot" "${ROOT}/src/jot_main.cpp" "${ROOT}/src/jot_bench.cpp"
if [[ -f "${ROOT}/tests/jot_adversarial_tests.cpp" ]]; then
    build "${ROOT}/bin/jot_tests" "${ROOT}/tests/jot_adversarial_tests.cpp"
else
    echo "[build] tests/jot_adversarial_tests.cpp not present: skipping bin/jot_tests"
fi

# Zero-bloat audit: nothing but the bin/ executables may be produced inside the repository.
stray="$(find "${ROOT}" -path "${ROOT}/.git" -prune -o -type f \
    \( -name '*.o' -o -name '*.obj' -o -name '*.a' -o -name '*.so' -o -name '*.gch' -o -name '*.pch' \
       -o -name '*.d' -o -name '*.ii' -o -name '*.s' -o -name '*.su' -o -name '*.gcda' -o -name '*.gcno' \) -print)"
if [[ -n "${stray}" ]]; then
    printf '  stray intermediate: %s\n' ${stray}
    echo "[build] zero-bloat audit failed: intermediate files found in the repository" >&2
    exit 1
fi
echo "[build] OK  (zero intermediate files in repository)"
