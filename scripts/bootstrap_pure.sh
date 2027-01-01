#!/usr/bin/env bash
# scripts/bootstrap_pure.sh -- the pure-.jots toolchain from a minimal C++ genesis seed (Linux x86-64, Phase 4.10D)
#
#   CXX=g++-13 bash scripts/bootstrap_pure.sh [--out-dir <dir>] [--skip-tests]
#
#   1. ${CXX} compiles src/jot_genesis_main.cpp (JOT_GENESIS_ONLY, -Wall -Wextra -Werror), the only C++ unit    -> jot_genesis
#   2. jot_genesis builds stage1/jotc.jots -> jotc1, jotc1 -> jotc2, jotc2 -> jotc3: SHA-256(jotc2) == SHA-256(jotc3) as
#      elf-exe and as pe-exe, and both are the recorded fixed point
#   3. jot_genesis and jotc1 are deleted: no program a C++ compiler took part in is left; everything below is .jots
#   4. jotc2 builds eight tools, the pure-.jots jotbuild builds jotrun, jotmorph, jot, jotos and jottest; jothybrid verifies
#      the images of jottest and jotos against their sources, and that of jotc2 as far as its interpreter reaches (see below)
#   5. jot test: the eleven suites of tools/jottest.jots (--skip-tests leaves them out)
#
# Nothing in bin/ is used or written. Everything goes to a private temporary directory that is deleted on exit; --out-dir
# receives jotc and the thirteen tools (and nothing if a step fails). Exit status 0: every check passed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CXX="${CXX:-g++}"
FIXED_PE=a8ebe5230a4cd7e9e76ed4d2d8d029fdeefd818bc507c3a4caad94c5e638c669
FIXED_ELF=071ab648dbbc34fc681c2865dca62e978d08c4efd5198239886e17d1d694a05f
OUT=""
TESTS=1
usage() { echo "usage: bootstrap_pure.sh [--out-dir <dir>] [--skip-tests]" >&2; exit 2; }
while (($#)); do
    case "$1" in
        --out-dir) [[ $# -ge 2 && -n "$2" ]] || usage; OUT="$(realpath -m -- "$2")"; shift 2 ;;
        --skip-tests) TESTS=0; shift ;;
        *) usage ;;
    esac
done

command -v "${CXX}" >/dev/null 2>&1 || { echo "[pure] compiler not found: ${CXX}" >&2; exit 1; }
TMP="$(mktemp -d "${TMPDIR:-/tmp}/jot_pure.XXXXXX")"
trap 'rm -rf "${TMP}"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
cd "${ROOT}"

fail() { echo "[pure] FAILED: $*" >&2; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
step() {  # step <expected text> <program> <argument>...: its stdout is in ${SAID}
    local want="$1"
    shift
    SAID="$("$@" </dev/null)" || fail "$(basename "$1") ${*:2}: ${SAID}"
    [[ "${SAID}" == *"${want}"* ]] || fail "$(basename "$1") ${*:2}: ${SAID}"
}

PURE="${TMP}/pure"
mkdir "${PURE}"
echo "[pure] src/jot_genesis_main.cpp -> jot_genesis ($("${CXX}" --version | head -n 1), -Wall -Wextra -Werror)"
"${CXX}" -std=c++23 -O2 -mavx2 -mfma -pthread -Wall -Wextra -Werror -pipe -DJOT_GENESIS_ONLY "-I${ROOT}/src" \
    src/jot_genesis_main.cpp -o "${TMP}/jot_genesis"

echo "[pure] jot_genesis -> jotc1 -> jotc2 -> jotc3"
step "GENESIS BUILT " "${TMP}/jot_genesis" stage1/jotc.jots "${TMP}/jotc1" elf-exe
echo "[pure]   ${SAID}"
step "BUILT " "${TMP}/jotc1" stage1/jotc.jots "${PURE}/jotc2" elf-exe
step "BUILT " "${PURE}/jotc2" stage1/jotc.jots "${TMP}/jotc3" elf-exe
step "BUILT " "${PURE}/jotc2" stage1/jotc.jots "${TMP}/jotc2.exe" pe-exe
step "BUILT " "${TMP}/jotc3" stage1/jotc.jots "${TMP}/jotc3.exe" pe-exe
fixed() {  # fixed <format> <jotc2> <jotc3> <recorded>
    local a b
    a="$(sha "$2")"
    b="$(sha "$3")"
    [[ "${a}" == "${b}" ]] || fail "$1: SHA-256(jotc2) ${a} != SHA-256(jotc3) ${b}"
    [[ "${a}" == "$4" ]] || fail "$1: the fixed point ${a} is not the recorded $4"
    echo "[pure]   $1 SHA-256(jotc2) == SHA-256(jotc3) == ${a}"
}
fixed elf-exe "${PURE}/jotc2" "${TMP}/jotc3" "${FIXED_ELF}"
fixed pe-exe "${TMP}/jotc2.exe" "${TMP}/jotc3.exe" "${FIXED_PE}"

rm -f "${TMP}/jot_genesis" "${TMP}/jotc1" "${TMP}/jotc3" "${TMP}/jotc2.exe" "${TMP}/jotc3.exe"
[[ ! -e "${TMP}/jot_genesis" && ! -e "${TMP}/jotc1" ]] || fail "jot_genesis or jotc1 still exists"
echo "[pure] jot_genesis and jotc1 deleted: everything from here on is .jots"

for t in jotfmt jotview jotverify jotbuild jothybrid jotc_ptx jotc_arm64 jotc_wasm jotlink jotopt jotc_rv64 jotc_spirv jotmigrate jotdesugar; do
    step "BUILT " "${PURE}/jotc2" "tools/${t}.jots" "${PURE}/${t}" elf-exe
done
# A unit with proc takes no --net-loopback-only (aot.exe_policy): jottest itself connects to 127.0.0.1 only.
for t in jotrun jotmorph jot jotprobe jotos jotbridge jottest; do
    opts=()
    case "${t}" in jotmorph | jotbridge | jottest) opts=(--max-io-ops 0 --max-io-mb 0) ;; esac
    [[ "${t}" != jotos ]] || opts=(--net-loopback-only --max-io-ops 0 --max-io-mb 0)
    for f in elf-exe pe-exe; do
        out="${PURE}/${t}"
        [[ "${f}" == elf-exe ]] || out="${TMP}/${t}.exe"
        step "BUILT " "${PURE}/jotbuild" "tools/${t}.jots" -o "${out}" --format "${f}" --diag ${opts[@]+"${opts[@]}"}
        echo "[pure]   ${t} ${f} $(stat -c %s "${out}") B $(sha "${out}")"
    done
done

echo "[pure] jothybrid: jotprobe, jottest, jotos, jotbridge and jotc2 against their sources"
for t in jotprobe jottest jotos jotbridge; do
    extra=()
    if [[ "${t}" == "jotbridge" ]]; then extra=(--allow-deferred); fi
    step "VERIFIED " "${PURE}/jothybrid" "tools/${t}.jots" --binary "${PURE}/${t}" --no-cache "${extra[@]}"
    echo "[pure]   ${SAID%%$'\n'*}"
done
# jotc is past the function limit of the tier 1 IR interpreter of jothybrid, so its verdict is REJECTED for exactly that one
# reason (tier1.unsupported). Every obligation the verifier can state must hold; any other finding stops the bootstrap.
step "VERIFIED " "${PURE}/jotc2" stage1/jotc.jots --verify
echo "[pure]   JOT-S1-CERT/1 ${SAID}"
rc=0
SAID="$("${PURE}/jothybrid" stage1/jotc.jots --binary "${PURE}/jotc2" --no-cache --json </dev/null)" || rc=$?
codes="$(grep -o '"code":"[^"]*"' <<<"${SAID}" | tr '\n' ' ' || true)"
if [[ ${rc} == 1 && "${codes}" == '"code":"tier1.unsupported" ' && "${SAID}" == *'"tier2":{"pass":true,'* && "${SAID}" == *'"tier3":{"pass":true,'* ]]; then
    echo "[pure]   jotc2: REJECTED tier1.unsupported (no other finding; differential runs unsupported for a unit of this size)"
elif [[ ${rc} == 0 && "${SAID}" == *'"verdict":"VERIFIED"'* ]]; then
    echo "[pure]   jotc2: VERIFIED (all three tiers)"
else
    fail "jothybrid stage1/jotc.jots (exit ${rc}): ${SAID}"
fi

verdict="suites skipped (--skip-tests)"
if ((TESTS)); then
    echo "[pure] jot test (fourteen suites, no C++ program involved)"
    "${PURE}/jot" test --tools-dir "${PURE}" --jotc "${PURE}/jotc2" </dev/null || fail "jot test (exit $?)"
    verdict="fourteen suites passed"
fi

if [[ -n "${OUT}" ]]; then
    mkdir -p "${OUT}"
    for f in "${PURE}"/*; do
        name="$(basename "${f}")"
        [[ "${name}" != jotc2 ]] || name=jotc
        cp -f "${f}" "${OUT}/${name}"
    done
    echo "[pure] jotc and twenty-one tools -> ${OUT}"
fi
echo "[pure] OK: fixed point reached from jot_genesis, twenty-two pure-.jots programs, ${verdict}"
