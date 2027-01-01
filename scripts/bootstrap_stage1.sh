#!/usr/bin/env bash
# scripts/bootstrap_stage1.sh -- 3-stage fixed-point bootstrap of the self-hosted compiler stage1/jotc.jots (Linux x86-64)
#
#   bash scripts/bootstrap_stage1.sh       (needs bin/jot: bash scripts/build_linux.sh)
#
#   1. bin/jot (Stage 0) verifies and builds stage1/jotc.jots            -> jotc1
#   2. jotc1 compiles stage1/jotc.jots -> jotc2, jotc2 compiles it       -> jotc3; SHA-256(jotc2) == SHA-256(jotc3)
#   3. jotc2 and jotc3 emit the Windows pe-exe of jotc: the same bytes; under WSL that jotc2.exe also runs as a Windows
#      process and must reproduce both images byte for byte
#   4. jotc2 and jotc3 compile the thirteen pure units (scalar, f32 / f64, AVX2) and the fourteen kernels (kernels/) to shared
#      libraries, .dll and .so each: the same bytes, also from the Windows process; the format follows from the output name;
#      a unit with capabilities is refused (error 5)
#   5. jotc2 compiles the CLI examples: stdout, stderr, written files, file modes and exit codes equal those of the executables
#      Stage 0 builds from the same sources
#   5b. with lib/: jotc2 and jotc3 compile the Phase 4.3 kernels (fft_self_contained_f32, ode_rk4_nbody_f64) to .dll and .so,
#      and the Phase 4.3 / 4.4 applications (cli_csv_stats, cli_stream_log_analyzer, cli_http_json_server, cli_parallel_mc) to
#      elf-exe and pe-exe: the same bytes, also from the Windows process; the elf-exe images behave like Stage 0's, and
#      cli_parallel_mc gives the same results for every thread count. A tree without lib/ skips this step
#   5c. Phase 4.5 (a tree with lib/ and kernels/): jotc2 and jotc3 compile kernels/ecs_physics_step_f32 to .dll and .so and
#      examples/app_realtime_physics_sim to elf-exe and pe-exe: the same bytes, also from the Windows process; the elf-exe runs
#      with 1 and 4 threads give the digest= of Stage 0's executable and ecs=ok; `--verify --only spatial_cell_id` names that
#      span, a missing name is REJECTED with a non-zero exit
#   5d. Phase 4.7.5 (a tree with lib/): jotc2 and jotc3 compile the showcase applications (app_tetris, app_3d_viewer,
#      app_sci_navier_stokes_2d) to elf-exe and pe-exe: the same bytes, also from the Windows process; the elf-exe images print
#      what Stage 0's print (timings aside) and write the same images
#   5e. every elf-exe jotc2 writes (jotc2 itself, the CLI examples and the applications) is a static PIE: ELF64 ET_DYN without
#      PT_INTERP; `--diag` turns an error into `ERROR <code> (<category>) <file>:<line>` with the code of the plain run
#   6. self-certification: jotc2, jotc3 and the Windows process run `--verify` on stage1/jotc.jots, the thirteen pure units,
#      the fourteen kernels, the CLI examples, examples/spmv_csr_f32 and the Phase 4.3 / 4.4 sources: one VERIFIED line, the same cert and ir_root everywhere, the ir_root of
#      `jot verify` (Stage 0), and no file written; the rt_* kernels and ecs_physics_step_f32 also prove wcet and zero_alloc in both stages; a source that does not compile is an error with the same exit code
#
# Everything is written to a private temporary directory that is deleted on exit; Stage 0 runs with --no-cache, so it leaves no
# .jot-cache in the repository. Exit status 0: every check passed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOT="${ROOT}/bin/jot"
[[ -x "${JOT}" ]] || { echo "[stage1] ${JOT} not found: run scripts/build_linux.sh first" >&2; exit 1; }
TMP="$(mktemp -d "${TMPDIR:-/tmp}/jot_stage1.XXXXXX")"
trap 'rm -rf "${TMP}"' EXIT
cd "${ROOT}"

fail() { echo "[stage1] FAILED: $*" >&2; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
same() {  # same <what> <file> <file>
    cmp -s "$2" "$3" || fail "$1: $(basename "$2") and $(basename "$3") differ"
    echo "[stage1]   identical: $1"
}
compile() {  # compile <jotc> <input.jots> <output> <format>
    local said
    said="$("$1" "$2" "$3" "$4")" || fail "$(basename "$1") $2 ($4): ${said}"
    [[ "${said}" == "BUILT $3 ($(stat -c %s "$3") B)" ]] || fail "unexpected status line: ${said}"
    [[ "$(stat -c %a "$3")" == 755 ]] || fail "$3 is not mode 0755"
}
pie() {  # pie <elf-exe>: a static PIE, ELF64 ET_DYN without PT_INTERP
    local h off num ent i
    h="$(od -An -tx1 -N18 "$1" | tr -d ' \n')"
    [[ "${h:0:10}" == 7f454c4602 && "${h:32:4}" == 0300 ]] || fail "$1 is not an ELF64 ET_DYN image (${h})"
    off=$(od -An -tu8 -j32 -N8 "$1" | tr -d ' ')
    ent=$(od -An -tu2 -j54 -N2 "$1" | tr -d ' ')
    num=$(od -An -tu2 -j56 -N2 "$1" | tr -d ' ')
    for ((i = 0; i < num; i++)); do
        [[ "$(od -An -tu4 -j$((off + i * ent)) -N4 "$1" | tr -d ' ')" != 3 ]] || fail "$1 has a PT_INTERP"
    done
    pies=$((pies + 1))
}
pies=0
stage0() {  # stage0 <input.jots> <output>
    "${JOT}" build --no-cache "$1" --format elf-exe -o "$2" >"${TMP}/log" 2>&1 || { cat "${TMP}/log" >&2; fail "jot build $1"; }
}

echo "[stage1] jot -> jotc1 (verify_ir + JOT-CERT + JOT-HYBRID, then elf-exe)"
stage0 stage1/jotc.jots "${TMP}/jotc1"
echo "[stage1] jotc1 -> jotc2 -> jotc3"
compile "${TMP}/jotc1" stage1/jotc.jots "${TMP}/jotc2" elf-exe
compile "${TMP}/jotc2" stage1/jotc.jots "${TMP}/jotc3" elf-exe
for n in 1 2 3; do echo "[stage1]   SHA-256(jotc$n) = $(sha "${TMP}/jotc$n")  ($(stat -c %s "${TMP}/jotc$n") B)"; done
same "SHA-256(jotc2) == SHA-256(jotc3)" "${TMP}/jotc2" "${TMP}/jotc3"

echo "[stage1] cross-compilation to pe-exe"
compile "${TMP}/jotc2" stage1/jotc.jots "${TMP}/jotc2.exe" pe-exe
compile "${TMP}/jotc3" stage1/jotc.jots "${TMP}/jotc3.exe" pe-exe
echo "[stage1]   SHA-256(jotc2.exe) = $(sha "${TMP}/jotc2.exe")  ($(stat -c %s "${TMP}/jotc2.exe") B)"
same "pe-exe from jotc2 and jotc3" "${TMP}/jotc2.exe" "${TMP}/jotc3.exe"
windows="skipped (no Windows interop on this host)"
if command -v cmd.exe >/dev/null 2>&1 && (cd /mnt/c && cmd.exe /c exit 0) >/dev/null 2>&1; then
    (cd "${TMP}" && cp -r "${ROOT}/stage1" . && ./jotc2.exe stage1/jotc.jots win_pe pe-exe >/dev/null && ./jotc2.exe stage1/jotc.jots win_elf elf-exe >/dev/null) ||
        fail "jotc2.exe as a Windows process"
    same "pe-exe from Linux jotc2 and Windows jotc2.exe" "${TMP}/jotc2.exe" "${TMP}/win_pe"
    same "elf-exe from Linux jotc2 and Windows jotc2.exe" "${TMP}/jotc2" "${TMP}/win_elf"
    windows="identical"
fi

echo "[stage1] shared libraries of the pure units and the kernels"
mkdir "${TMP}/lib2" "${TMP}/lib3" "${TMP}/win"
units=(examples/binary_search_u64 examples/fnv1a_hash_u8 stdlib/vec_push_filter_u64 stdlib/ringbuf_u64 stdlib/hashmap_u64
    stdlib/sort_radix_u64 stdlib/sort_shell_u64 examples/dot_f64 examples/norm_l2_f64 examples/axpy_f32 examples/dot_f32
    examples/clamp_sum_f32 stdlib/str_utf8_search)
dense=(kernels/gemm_f32 kernels/gemv_f32 kernels/triad_nt_f32)
sparse=(kernels/spmv_csr_f32 kernels/fft_radix4_f32 kernels/stencil_heat2d_f32)
ai=(kernels/q8_gemv_f32 kernels/q8_gemm_f32 kernels/rmsnorm_f32 kernels/softmax_f32 kernels/flash_attn_tile_f32)
rt=(kernels/rt_pid_control_f32 kernels/rt_rigid_step_f32 kernels/rt_audio_biquad_f32)
[[ -d kernels ]] || { dense=(); sparse=(); ai=(); rt=(); echo "[stage1]   kernels skipped: this tree has no kernels directory"; }
kernels=("${dense[@]}" "${sparse[@]}" "${ai[@]}" "${rt[@]}")
libs=("${units[@]}" "${kernels[@]}")
[[ "${windows}" == identical ]] && (cd "${ROOT}" && cp --parents "${libs[@]/%/.jots}" "${TMP}")
for u in "${libs[@]}"; do
    b="${u##*/}"
    for f in dll elf-so; do
        x="${b}.${f#elf-}"
        compile "${TMP}/jotc2" "${u}.jots" "${TMP}/lib2/${x}" "${f}"
        compile "${TMP}/jotc3" "${u}.jots" "${TMP}/lib3/${x}" "${f}"
        cmp -s "${TMP}/lib2/${x}" "${TMP}/lib3/${x}" || fail "${x} from jotc2 and jotc3 differ"
        if [[ "${windows}" == identical ]]; then
            (cd "${TMP}" && ./jotc2.exe "${u}.jots" "win/${x}" "${f}" >/dev/null) || fail "jotc2.exe as a Windows process: ${u} (${f})"
            cmp -s "${TMP}/lib2/${x}" "${TMP}/win/${x}" || fail "${x} from Linux jotc2 and Windows jotc2.exe differ"
        fi
        echo "[stage1]   $(sha "${TMP}/lib2/${x}")  ${x} ($(stat -c %s "${TMP}/lib2/${x}") B)"
    done
done
for x in DLL So; do  # the output name chooses the format, in any case
    "${TMP}/jotc2" "${units[0]}.jots" "${TMP}/lib3/named.${x}" >/dev/null || fail "jotc2 ${units[0]}.jots named.${x}"
    same "named.${x} without a format" "${TMP}/lib2/${units[0]##*/}.${x,,}" "${TMP}/lib3/named.${x}"
done
for f in dll elf-so; do
    code=0
    said="$("${TMP}/jotc2" examples/cli_hello_jot.jots "${TMP}/lib3/never" "${f}")" || code=$?
    [[ "${code}" == 5 && "${said}" == "ERROR 5" && ! -e "${TMP}/lib3/never" ]] || fail "capability unit as ${f}: ${said} (exit ${code})"
done

echo "[stage1] CLI examples compiled by jotc2, against the executables of Stage 0"
mkdir "${TMP}/s0" "${TMP}/s2"
examples=(cli_hello_jot cli_file_hash cli_copy_upper cli_multi_greet)
for e in "${examples[@]}"; do
    stage0 "examples/${e}.jots" "${TMP}/s0/${e}"
    compile "${TMP}/jotc2" "examples/${e}.jots" "${TMP}/s2/${e}" elf-exe
done
for d in s0 s2; do
    printf 'The quick brown fox {|}~ `az` 0123456789\n' >"${TMP}/${d}/in put.txt"
    head -c 100000 "${TMP}/jotc2" >"${TMP}/${d}/big.bin"
    : >"${TMP}/${d}/empty.txt"
done
runs=0
run() {  # run <example> <args...>: same exit code, stdout and written files (with their modes) in both directories
    local d code e="$1"
    shift
    for d in s0 s2; do
        code=0
        (cd "${TMP}/${d}" && "./${e}" "$@" >stdout 2>stderr </dev/null) || code=$?
        (cd "${TMP}/${d}" && echo "exit ${code}" >code && find . -type f ! -name 'cli_*' ! -name 'modes' -printf '%p %m %s\n' | sort >modes)
    done
    diff -r -x 'cli_*' "${TMP}/s0" "${TMP}/s2" >/dev/null || fail "${e} $*: behaviour differs from the Stage 0 executable"
    echo "[stage1]   ${e} $* -> $(<"${TMP}/s2/code"): $(tr -d '\0' <"${TMP}/s2/stdout" | head -c 60)"
    runs=$((runs + 1))
}
run cli_hello_jot
run cli_hello_jot ignored
run cli_file_hash 'in put.txt'
run cli_file_hash big.bin
run cli_file_hash empty.txt
run cli_file_hash
run cli_file_hash 'no such file'
run cli_copy_upper 'in put.txt' 'out put.txt'
run cli_copy_upper big.bin out.bin
run cli_copy_upper 'in put.txt'
run cli_copy_upper 'no such file' never.txt
run cli_multi_greet
run cli_multi_greet 'Ada Lovelace'
run cli_multi_greet Ada greet.sh
run cli_multi_greet Ada 'no such dir/x.sh'
[[ "$("${TMP}/s2/greet.sh")" == "$("${TMP}/s0/greet.sh")" ]] || fail "greet.sh"
ex_runs=${runs}

# Phase 4.3 (lib/ math kernels, cli_csv_stats) and Phase 4.4 (verified arenas, net, cap.parallel_for) by jotc2, against Stage 0.
# A tree without lib/ skips both (the S5 isolation tree: stage1/, examples/ and stdlib/ only).
p43k=(kernels/fft_self_contained_f32 kernels/ode_rk4_nbody_f64)
p43a=(cli_csv_stats)
p44a=(cli_stream_log_analyzer cli_http_json_server cli_parallel_mc)
phase43="skipped (this tree has no lib directory)"
phase44="${phase43}"
if [[ ! -d lib ]]; then
    p43k=(); p43a=(); p44a=()
    echo "[stage1] Phase 4.3 / 4.4 ${phase43}"
else
    [[ -d kernels ]] || { p43k=(); echo "[stage1]   Phase 4.3 kernels skipped: this tree has no kernels directory"; }
    if [[ "${windows}" == identical ]]; then  # jotc2.exe resolves @import "lib/..." against its working directory
        p4src=("${p43k[@]/%/.jots}")
        for e in "${p43a[@]}" "${p44a[@]}"; do p4src+=("examples/${e}.jots"); done
        (cd "${ROOT}" && cp -r lib "${TMP}/" && cp --parents "${p4src[@]}" "${TMP}")
    fi
    echo "[stage1] Phase 4.3 kernels (lib/math.jots) as shared libraries"
    for u in "${p43k[@]}"; do
        b="${u##*/}"
        for f in dll elf-so; do
            x="${b}.${f#elf-}"
            compile "${TMP}/jotc2" "${u}.jots" "${TMP}/lib2/${x}" "${f}"
            compile "${TMP}/jotc3" "${u}.jots" "${TMP}/lib3/${x}" "${f}"
            cmp -s "${TMP}/lib2/${x}" "${TMP}/lib3/${x}" || fail "${x} from jotc2 and jotc3 differ"
            if [[ "${windows}" == identical ]]; then
                (cd "${TMP}" && ./jotc2.exe "${u}.jots" "win/${x}" "${f}" >/dev/null) || fail "jotc2.exe as a Windows process: ${u} (${f})"
                cmp -s "${TMP}/lib2/${x}" "${TMP}/win/${x}" || fail "${x} from Linux jotc2 and Windows jotc2.exe differ"
            fi
            echo "[stage1]   $(sha "${TMP}/lib2/${x}")  ${x} ($(stat -c %s "${TMP}/lib2/${x}") B)"
        done
    done
    echo "[stage1] Phase 4.3 / 4.4 applications compiled by jotc2, against the executables of Stage 0"
    for e in "${p43a[@]}" "${p44a[@]}"; do
        stage0 "examples/${e}.jots" "${TMP}/s0/${e}"
        for f in elf-exe pe-exe; do
            x="${e}"; [[ "${f}" == pe-exe ]] && x="${e}.exe"
            compile "${TMP}/jotc2" "examples/${e}.jots" "${TMP}/s2/${x}" "${f}"
            compile "${TMP}/jotc3" "examples/${e}.jots" "${TMP}/lib3/${x}" "${f}"
            cmp -s "${TMP}/s2/${x}" "${TMP}/lib3/${x}" || fail "${x} from jotc2 and jotc3 differ"
            if [[ "${windows}" == identical ]]; then
                (cd "${TMP}" && ./jotc2.exe "examples/${e}.jots" "win/${x}" "${f}" >/dev/null) || fail "jotc2.exe as a Windows process: ${e} (${f})"
                cmp -s "${TMP}/s2/${x}" "${TMP}/win/${x}" || fail "${x} from Linux jotc2 and Windows jotc2.exe differ"
            fi
            echo "[stage1]   $(sha "${TMP}/s2/${x}")  ${x} ($(stat -c %s "${TMP}/s2/${x}") B)"
        done
        rm -f "${TMP}/s2/${e}.exe"  # the runs below compare the elf-exe images only
    done
    for d in s0 s2; do
        printf 'a,b\n1,2\n4,3\nx,y\n' >"${TMP}/${d}/data.csv"
        printf 'v\n7\n' >"${TMP}/${d}/one.csv"
        printf 'inf\nnan\n2\n-inf\n0.00001\n' >"${TMP}/${d}/special.csv"
        for i in $(seq 0 2999); do
            if (( i % 97 == 5 )); then echo '{"latency_ms": oops'
            elif (( i % 89 == 7 )); then echo '{"path":"/x","status":200}'
            else echo "{\"ts\":${i},\"path\":\"/api/$((i % 7))\",\"latency_ms\":$(( (i * 7919) % 1500 )),\"status\":200}"; fi
        done >"${TMP}/${d}/log.ndjson"
    done
    p43runs=${runs}
    if (( ${#p43a[@]} )); then
        run cli_csv_stats data.csv
        run cli_csv_stats data.csv 1
        run cli_csv_stats one.csv
        run cli_csv_stats special.csv
        run cli_csv_stats data.csv x
        run cli_csv_stats
        run cli_csv_stats 'no such file'
        phase43="${#p43k[@]} kernels as .dll and .so, ${#p43a[@]} application as elf-exe and pe-exe, $((runs - p43runs)) runs, certified"
    fi
    p44runs=${runs}
    run cli_stream_log_analyzer log.ndjson summary.txt
    run cli_stream_log_analyzer
    run cli_stream_log_analyzer --help x
    run cli_stream_log_analyzer 'no such file' never.txt
    run cli_parallel_mc 0
    run cli_parallel_mc x y
    run cli_parallel_mc --help
    run cli_parallel_mc -5
    digest=""
    for t in 1 2 4 0; do
        for d in s0 s2; do
            out="$(cd "${TMP}/${d}" && ./cli_parallel_mc 300000 "${t}")" || fail "cli_parallel_mc 300000 ${t} (${d})"
            [[ "${out}" =~ digest=0x[0-9a-f]+ ]] || fail "cli_parallel_mc 300000 ${t}: ${out}"
            body="$(grep -Ev '^(threads|elapsed_ms)=' <<<"${out}")"
            [[ -z "${digest}" ]] && digest="${body}"
            [[ "${body}" == "${digest}" ]] || fail "cli_parallel_mc 300000 ${t}: results differ (${d})"
        done
        echo "[stage1]   cli_parallel_mc 300000 ${t} -> $(grep '^digest=' <<<"${digest}")"
    done
    phase44="${#p44a[@]} applications as elf-exe and pe-exe, $((runs - p44runs)) runs, cli_parallel_mc thread-count invariant, certified"
fi

# Phase 4.5: the ECS physics kernel and the multithreaded physics application (lib/ecs.jots, lib/spatial.jots), the @fn inliner and
# the persistent worker pool of jotc2, and --verify --only. A tree without lib/ skips this step.
p45k=(kernels/ecs_physics_step_f32)
p45a=(app_realtime_physics_sim)
phase45="skipped (this tree has no lib directory)"
if [[ ! -d lib ]]; then
    p45k=(); p45a=()
else
    [[ -d kernels ]] || p45k=()
    mkdir -p "${TMP}/s0" "${TMP}/s2" "${TMP}/lib2" "${TMP}/lib3" "${TMP}/win"
    if [[ "${windows}" == identical ]]; then
        p5src=("${p45k[@]/%/.jots}")
        for e in "${p45a[@]}"; do p5src+=("examples/${e}.jots"); done
        (cd "${ROOT}" && cp -r lib "${TMP}/" && cp --parents "${p5src[@]}" "${TMP}")
    fi
    echo "[stage1] Phase 4.5 ECS kernel (lib/spatial.jots) as shared libraries"
    for u in "${p45k[@]}"; do
        b="${u##*/}"
        for f in dll elf-so; do
            x="${b}.${f#elf-}"
            compile "${TMP}/jotc2" "${u}.jots" "${TMP}/lib2/${x}" "${f}"
            compile "${TMP}/jotc3" "${u}.jots" "${TMP}/lib3/${x}" "${f}"
            cmp -s "${TMP}/lib2/${x}" "${TMP}/lib3/${x}" || fail "${x} from jotc2 and jotc3 differ"
            if [[ "${windows}" == identical ]]; then
                (cd "${TMP}" && ./jotc2.exe "${u}.jots" "win/${x}" "${f}" >/dev/null) || fail "jotc2.exe as a Windows process: ${u} (${f})"
                cmp -s "${TMP}/lib2/${x}" "${TMP}/win/${x}" || fail "${x} from Linux jotc2 and Windows jotc2.exe differ"
            fi
            echo "[stage1]   $(sha "${TMP}/lib2/${x}")  ${x} ($(stat -c %s "${TMP}/lib2/${x}") B)"
        done
    done
    echo "[stage1] Phase 4.5 physics application compiled by jotc2, against the executable of Stage 0"
    for e in "${p45a[@]}"; do
        stage0 "examples/${e}.jots" "${TMP}/s0/${e}"
        for f in elf-exe pe-exe; do
            x="${e}"; [[ "${f}" == pe-exe ]] && x="${e}.exe"
            compile "${TMP}/jotc2" "examples/${e}.jots" "${TMP}/s2/${x}" "${f}"
            compile "${TMP}/jotc3" "examples/${e}.jots" "${TMP}/lib3/${x}" "${f}"
            cmp -s "${TMP}/s2/${x}" "${TMP}/lib3/${x}" || fail "${x} from jotc2 and jotc3 differ"
            if [[ "${windows}" == identical ]]; then
                (cd "${TMP}" && ./jotc2.exe "examples/${e}.jots" "win/${x}" "${f}" >/dev/null) || fail "jotc2.exe as a Windows process: ${e} (${f})"
                cmp -s "${TMP}/s2/${x}" "${TMP}/win/${x}" || fail "${x} from Linux jotc2 and Windows jotc2.exe differ"
            fi
            echo "[stage1]   $(sha "${TMP}/s2/${x}")  ${x} ($(stat -c %s "${TMP}/s2/${x}") B)"
        done
        rm -f "${TMP}/s2/${e}.exe"
        digest=""
        for t in 1 4; do
            for d in s0 s2; do
                out="$(cd "${TMP}/${d}" && ./"${e}" 1024 60 "${t}")" || fail "${e} 1024 60 ${t} (${d})"
                [[ "${out}" =~ digest=0x[0-9a-f]+ && "${out}" == *ecs=ok* ]] || fail "${e} 1024 60 ${t} (${d}): ${out}"
                body="$(grep -Ev '^(threads|us/frame)=' <<<"${out}")"
                [[ -z "${digest}" ]] && digest="${body}"
                [[ "${body}" == "${digest}" ]] || fail "${e} 1024 60 ${t}: results differ (${d})"
            done
            echo "[stage1]   ${e} 1024 60 ${t} -> $(grep '^digest=' <<<"${digest}") ecs=ok"
        done
    done
    if (( ${#p45a[@]} )); then
        echo "[stage1] Phase 4.5 --verify --only"
        app="examples/${p45a[0]}.jots"
        line="$("${TMP}/jotc2" "${app}" --verify --only spatial_cell_id)" || fail "jotc2 ${app} --verify --only spatial_cell_id: ${line}"
        [[ "${line}" =~ ^VERIFIED\ ${p45a[0]}::spatial_cell_id\ \([0-9]+\ insts,\ stack\ [0-9]+\ B\)$ ]] || fail "unexpected verdict: ${line}"
        [[ "$("${TMP}/jotc3" "${app}" --verify --only spatial_cell_id)" == "${line}" ]] || fail "--verify --only: jotc2 and jotc3 differ"
        if [[ "${windows}" == identical ]]; then
            [[ "$(cd "${TMP}" && ./jotc2.exe "${app}" --verify --only spatial_cell_id)" == "${line}" ]] || fail "--verify --only: Linux jotc2 and Windows jotc2.exe differ"
        fi
        echo "[stage1]   ${line}"
        code=0
        said="$("${TMP}/jotc2" "${app}" --verify --only no_such_fn)" || code=$?
        [[ "${code}" -ne 0 && "${said}" == "REJECTED ${p45a[0]}::no_such_fn: no such function" ]] || fail "--verify --only no_such_fn: ${said} (exit ${code})"
        echo "[stage1]   ${said} (exit ${code})"
    fi
    phase45="${#p45k[@]} kernel as .dll and .so, ${#p45a[@]} application as elf-exe and pe-exe (1 and 4 threads: Stage 0's digest, ecs=ok), --verify --only, certified"
fi

# Phase 4.7.5: the showcase applications (lib/ and the @fn inliner at full size), compiled by jotc2 and jotc3 against Stage 0.
# A tree without lib/ skips this step.
p475a=(app_tetris app_3d_viewer app_sci_navier_stokes_2d)
phase475="skipped (this tree has no lib directory)"
if [[ ! -d lib ]]; then
    p475a=()
else
    mkdir -p "${TMP}/s0" "${TMP}/s2" "${TMP}/lib3" "${TMP}/win"
    if [[ "${windows}" == identical ]]; then
        mkdir -p "${TMP}/examples"
        cp -r lib "${TMP}/"
        for e in "${p475a[@]}"; do cp "examples/${e}.jots" "${TMP}/examples/"; done
    fi
    echo "[stage1] Phase 4.7.5 showcase applications compiled by jotc2 and jotc3, against the executables of Stage 0"
    for e in "${p475a[@]}"; do
        stage0 "examples/${e}.jots" "${TMP}/s0/${e}"
        for f in elf-exe pe-exe; do
            x="${e}"; [[ "${f}" == pe-exe ]] && x="${e}.exe"
            compile "${TMP}/jotc2" "examples/${e}.jots" "${TMP}/s2/${x}" "${f}"
            compile "${TMP}/jotc3" "examples/${e}.jots" "${TMP}/lib3/${x}" "${f}"
            cmp -s "${TMP}/s2/${x}" "${TMP}/lib3/${x}" || fail "${x} from jotc2 and jotc3 differ"
            if [[ "${windows}" == identical ]]; then
                (cd "${TMP}" && ./jotc2.exe "examples/${e}.jots" "win/${x}" "${f}" >/dev/null) || fail "jotc2.exe as a Windows process: ${e} (${f})"
                cmp -s "${TMP}/s2/${x}" "${TMP}/win/${x}" || fail "${x} from Linux jotc2 and Windows jotc2.exe differ"
            fi
            echo "[stage1]   $(sha "${TMP}/s2/${x}")  ${x} ($(stat -c %s "${TMP}/s2/${x}") B)"
        done
        rm -f "${TMP}/s2/${e}.exe"
        pie "${TMP}/s2/${e}"
    done
    app_runs=0
    app() {  # app <example> <output file or -> <args...>: the same exit code, output (timings aside) and image as Stage 0's
        local e="$1" img="$2" d code out first=""
        shift 2
        for d in s0 s2; do
            rm -f "${TMP}/${d}/${img}"
            code=0
            out="$(cd "${TMP}/${d}" && "./${e}" "$@" </dev/null)" || code=$?
            out="$(sed -E 's/(elapsed_ms|fps)=[0-9.]+//g' <<<"${out}")"
            [[ "${code}" == 0 && "${out}" == *digest=0x* ]] || fail "${e} $* (${d}): exit ${code}: ${out}"
            [[ -z "${first}" ]] && first="${out}"
            [[ "${out}" == "${first}" ]] || fail "${e} $*: output differs from the Stage 0 executable"
        done
        if [[ "${img}" != - ]]; then
            [[ -s "${TMP}/s0/${img}" ]] || fail "${e} $*: no ${img}"
            cmp -s "${TMP}/s0/${img}" "${TMP}/s2/${img}" || fail "${e} $*: ${img} differs from the Stage 0 executable"
        fi
        echo "[stage1]   ${e} $* -> $(grep -o 'digest=0x[0-9a-f]*' <<<"${first}" | head -n 1)"
        app_runs=$((app_runs + 1))
    }
    if (( ${#p475a[@]} )); then
        app app_tetris - bot 42 120
        app app_3d_viewer view.bmp render view.bmp cube 35 22 100 2
        app app_sci_navier_stokes_2d - taylor 32 20 2
        app app_sci_navier_stokes_2d ns.ppm vortex ns.ppm 32 10 2
        phase475="${#p475a[@]} applications as elf-exe and pe-exe, ${app_runs} runs against Stage 0, certified"
    fi
fi

echo "[stage1] static PIE and --diag"
pie "${TMP}/jotc2"
for e in "${examples[@]}"; do pie "${TMP}/s2/${e}"; done
for e in "${p45a[@]}"; do pie "${TMP}/s2/${e}"; done
echo "[stage1]   ${pies} elf-exe images: ELF64 ET_DYN, no PT_INTERP"
printf '@module(bad)\n' >"${TMP}/bad.jots"
for n in 2 3; do
    code=0
    plain="$("${TMP}/jotc${n}" "${TMP}/bad.jots" --verify)" || code=$?
    dcode=0
    said="$("${TMP}/jotc${n}" "${TMP}/bad.jots" --verify --diag)" || dcode=$?
    [[ "${dcode}" == "${code}" && "${said}" =~ ^ERROR\ ${code}\ \([a-z:_=0-9x\ ]+\)\ .*bad\.jots:[0-9]+$ ]] ||
        fail "jotc${n} bad.jots --verify --diag: ${said} (exit ${dcode}, plain ${plain} exit ${code})"
    [[ -n "${diag:-}" && "${said}" != "${diag}" ]] && fail "--diag: jotc2 and jotc3 differ"
    diag="${said}"
done
echo "[stage1]   ${diag} (exit ${code})"

echo "[stage1] certificates (--verify)"
[[ ! -e "${ROOT}/--verify" ]] || fail "${ROOT}/--verify exists"
sources=(stage1/jotc "${units[@]}" "${examples[@]/#/examples/}")
[[ "${windows}" == identical ]] && (cd "${ROOT}" && cp --parents examples/*.jots stdlib/*.jots "${TMP}")  # with the imported files
for u in "${sources[@]}" "${kernels[@]}" examples/spmv_csr_f32 "${p43k[@]}" "${p43a[@]/#/examples/}" "${p44a[@]/#/examples/}" "${p45k[@]}" "${p45a[@]/#/examples/}" "${p475a[@]/#/examples/}"; do
    line="$("${TMP}/jotc2" "${u}.jots" --verify)" || fail "jotc2 ${u}.jots --verify: ${line}"
    [[ "${line}" =~ ^VERIFIED\ [a-z0-9_]+\ \([0-9]+\ insts,\ [0-9]+\ fns,\ depth\ [0-9]+,\ stack\ [0-9]+\ B\)\ cert=[0-9a-f]{64}\ ir_root=([0-9a-f]{64})(\ wcet=[0-9]+/[0-9]+\ zero_alloc)?$ ]] ||
        fail "unexpected verdict: ${line}"
    root="${BASH_REMATCH[1]}"
    realtime="${BASH_REMATCH[2]}"
    if [[ "${u}" == kernels/rt_* || "${u}" == kernels/ecs_physics_step_f32 ]]; then [[ -n "${realtime}" ]]; else [[ -z "${realtime}" ]]; fi || fail "${u} --verify: real-time proofs: ${line}"
    [[ "$("${TMP}/jotc3" "${u}.jots" --verify)" == "${line}" ]] || fail "${u} --verify: jotc2 and jotc3 differ"
    if [[ "${windows}" == identical ]]; then
        [[ "$(cd "${TMP}" && ./jotc2.exe "${u}.jots" --verify)" == "${line}" ]] || fail "${u} --verify: Linux jotc2 and Windows jotc2.exe differ"
    fi
    "${JOT}" verify --no-cache "${u}.jots" >"${TMP}/log" 2>&1 || fail "jot verify ${u}.jots"
    grep -q "sha256_ir  *${root}" "${TMP}/log" || fail "${u} --verify: not the IR root of jot verify"
    [[ -z "${realtime}" ]] || { grep -q 'wcet_upper=[0-9]* / [0-9]* cycles (PASS)' "${TMP}/log" && grep -q 'zero_alloc=PASS' "${TMP}/log"; } || fail "${u}: real-time proofs of jot verify"
    echo "[stage1]   ${line}"
done
printf '@module(bad)\n' >"${TMP}/bad.jots"
for n in 2 3; do
    code=0
    said="$("${TMP}/jotc${n}" "${TMP}/bad.jots" --verify)" || code=$?
    [[ "${code}" -ge 2 && "${said}" == "ERROR ${code}" ]] || fail "jotc${n} bad.jots --verify: ${said} (exit ${code})"
done
[[ ! -e "${ROOT}/--verify" && ! -e "${TMP}/--verify" ]] || fail "--verify wrote a file"

echo "[stage1] OK: elf-exe fixed point $(sha "${TMP}/jotc2"); pe-exe $(sha "${TMP}/jotc2.exe"); Windows re-run ${windows}; ${#units[@]} units as .dll and .so; 4/4 examples, ${ex_runs} runs; Phase 4.3: ${phase43}; Phase 4.4: ${phase44}; Phase 4.5: ${phase45}; Phase 4.7.5: ${phase475}; static PIE: ${pies} elf-exe images; ${#sources[@]} sources certified; Phase 3.1: ${#dense[@]} kernels as .dll and .so, certified; Phase 3.2: ${#sparse[@]} kernels as .dll and .so, certified; Phase 3.3: ${#ai[@]} kernels as .dll and .so, certified; Phase 4.1: ${#rt[@]} kernels as .dll and .so, certified with wcet and zero_alloc; ${#kernels[@]} kernels in all"
