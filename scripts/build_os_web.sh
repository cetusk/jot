#!/usr/bin/env bash
# scripts/build_os_web.sh -- the jot OS web shell as static files (Linux x86-64, Phase 4.11)
#
#   bash scripts/build_os_web.sh [--tools-dir <dir>] [--out-dir <dir>]
#
#   1. jotc_wasm of --tools-dir (default bin/pure) compiles tools/jotc_wasm.jots, tools/jotverify.jots and
#      os/jot_os_browser.jots to WebAssembly. Without it, jotc of the same directory builds one in the scratch directory
#   2. jotc_wasm --verify-wasm checks the three modules again as raw bytes, each against the capabilities it may have
#   3. the modules and web/* go to --out-dir (default bin/web, not tracked by git); nothing is written there if a step fails
#
# No C++ program takes part. The modules are the same bytes on Windows and on Linux.
# Look at it: jotos --demo [--web-dir <out-dir>], jot os --demo, or any static HTTP server.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="${ROOT}/bin/pure"
OUT="${ROOT}/bin/web"
usage() { echo "usage: build_os_web.sh [--tools-dir <dir>] [--out-dir <dir>]" >&2; exit 2; }
while (($#)); do
    [[ $# -ge 2 && -n "$2" ]] || usage
    case "$1" in
        --tools-dir) TOOLS="$(realpath -m -- "$2")" ;;
        --out-dir) OUT="$(realpath -m -- "$2")" ;;
        *) usage ;;
    esac
    shift 2
done

TMP="$(mktemp -d "${TMPDIR:-/tmp}/jot_web.XXXXXX")"
trap 'rm -rf "${TMP}"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
cd "${ROOT}"

step() {  # step <expected start> <program> <argument>...
    local want="$1" said rc=0
    shift
    said="$("$@" </dev/null)" || rc=$?
    [[ ${rc} == 0 && "${said}" == "${want}"* ]] || { echo "[web] FAILED: $(basename "$1") ${*:2}: ${said} (exit ${rc})" >&2; exit 1; }
}

JOTC="${TOOLS}/jotc_wasm"
if [[ ! -x "${JOTC}" ]]; then
    [[ -x "${TOOLS}/jotc" ]] || { echo "[web] neither jotc_wasm nor jotc in ${TOOLS}: run scripts/bootstrap_pure.sh --out-dir ${TOOLS}" >&2; exit 1; }
    JOTC="${TMP}/jotc_wasm"
    echo "[web] tools/jotc_wasm.jots -> jotc_wasm (by ${TOOLS}/jotc)"
    step "BUILT " "${TOOLS}/jotc" tools/jotc_wasm.jots "${JOTC}" elf-exe
fi
module() {  # module <unit.jots> <capability mask> [option]
    local name file
    name="$(basename "$1" .jots).wasm"
    file="${TMP}/${name}"
    step "BUILT " "${JOTC}" "$1" -o "${file}"
    step "VERIFIED " "${JOTC}" --verify-wasm "${file}" --caps "${@:2}"
    echo "[web]   ${name} $(stat -c %s "${file}") B $(sha256sum "${file}" | cut -d' ' -f1) JOT-WASM-CERT/1 VERIFIED"
}
# Capabilities: 23 is stdio, fs_read, fs_write and args; 16384 is irq, the 60 Hz timer of the kernel.
module tools/jotc_wasm.jots 23
module tools/jotverify.jots 23
module os/jot_os_browser.jots 16384 --zero-alloc
mkdir -p "${OUT}"
cp -f "${TMP}"/*.wasm web/* "${OUT}/"
echo "[web] OK: 3 modules and $(find web -maxdepth 1 -type f | wc -l) static files -> ${OUT}"
