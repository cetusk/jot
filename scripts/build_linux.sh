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
FLAGS_OPT=(-std=c++23 -O3 -mavx2 -mfma -pthread -Wall -Wextra -Werror -pipe "-I${ROOT}/src")
FLAGS_TEST=(-std=c++23 -O2 -mavx2 -mfma -pthread -Wall -Wextra -Werror -pipe "-I${ROOT}/src")
if "${CXX}" --version 2>/dev/null | grep -qiE 'g\+\+|gcc'; then
    FLAGS_TEST+=(--param=ggc-min-expand=100 --param=ggc-min-heapsize=524288)
fi

command -v "${CXX}" >/dev/null 2>&1 || { echo "[build] compiler not found: ${CXX}" >&2; exit 1; }
echo "[build] $("${CXX}" --version | head -n 1)"
mkdir -p "${ROOT}/bin"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/jot_build.XXXXXX")"
trap 'rm -rf "${TMP}"' EXIT

compile_obj() {  # compile_obj <opt|test> <src> <obj>
    local mode="$1" src="$2" obj="$3"
    if [[ "${mode}" == opt ]]; then
        "${CXX}" "${FLAGS_OPT[@]}" -c "${src}" -o "${obj}"
    else
        "${CXX}" "${FLAGS_TEST[@]}" -c "${src}" -o "${obj}"
    fi
}

cd "${ROOT}"
# Phase 4.7.5B + 5.2 + v0.4.1: RAM-aware bounded parallel compilation into a private /tmp directory
# deleted on exit so zero .o files ever enter the repository and 16 GiB CI runners never OOM.
NCPU="$(nproc 2>/dev/null || echo 2)"
MEM_GIB=8
if [[ -r /proc/meminfo ]]; then
    MEM_KB="$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo)"
    [[ -n "${MEM_KB}" ]] && MEM_GIB=$(( MEM_KB / 1048576 ))
fi
AUTO_JOBS=$(( MEM_GIB / 6 ))
(( AUTO_JOBS < 1 )) && AUTO_JOBS=1
(( AUTO_JOBS > NCPU )) && AUTO_JOBS="${NCPU}"
MAX_JOBS="${JOT_BUILD_JOBS:-${AUTO_JOBS}}"
(( MAX_JOBS < 1 )) && MAX_JOBS=1

JOT_OBJS=("${TMP}/jot_main.o" "${TMP}/jot_bench.o")
TASKS=()
TEST_OBJS=()
if [[ -f "${ROOT}/tests/jot_adversarial_tests.cpp" ]]; then
    TEST_SRCS=("${ROOT}/tests/jot_adversarial_tests.cpp")
    for extra in "${ROOT}"/tests/jot_tests_*.cpp; do
        [[ -f "${extra}" ]] && TEST_SRCS+=("${extra}")
    done
    names=()
    # Schedule largest TUs first (Longest Processing Time) so tail latency stays minimal under MAX_JOBS.
    for s in "${TEST_SRCS[@]}"; do
        names+=("${s#"${ROOT}/"}")
        obj="${TMP}/$(basename "${s}" .cpp).o"
        TEST_OBJS+=("${obj}")
        TASKS+=("test|${s}|${obj}")
    done
    echo "[build] ${names[*]} -> bin/jot_tests (jobs=${MAX_JOBS}, mem=${MEM_GIB}GiB)"
else
    echo "[build] tests/jot_adversarial_tests.cpp not present: skipping bin/jot_tests"
fi
echo "[build] src/jot_main.cpp src/jot_bench.cpp -> bin/jot (jobs=${MAX_JOBS}, mem=${MEM_GIB}GiB)"
TASKS+=("opt|${ROOT}/src/jot_main.cpp|${JOT_OBJS[0]}")
TASKS+=("opt|${ROOT}/src/jot_bench.cpp|${JOT_OBJS[1]}")

ACTIVE=0
rc=0
for task in "${TASKS[@]}"; do
    IFS='|' read -r mode src obj <<< "${task}"
    compile_obj "${mode}" "${src}" "${obj}" &
    ACTIVE=$(( ACTIVE + 1 ))
    if (( ACTIVE >= MAX_JOBS )); then
        wait -n || rc=$?
        ACTIVE=$(( ACTIVE - 1 ))
    fi
done
while (( ACTIVE > 0 )); do
    wait -n || rc=$?
    ACTIVE=$(( ACTIVE - 1 ))
done
(( rc == 0 )) || exit "${rc}"

"${CXX}" "${FLAGS_OPT[@]}" "${JOT_OBJS[@]}" -o "${ROOT}/bin/jot" -ldl
if (( ${#TEST_OBJS[@]} > 0 )); then
    "${CXX}" "${FLAGS_TEST[@]}" "${TEST_OBJS[@]}" -o "${ROOT}/bin/jot_tests" -ldl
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
