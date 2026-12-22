// jot_main.cpp -- Stage 0 CLI for Milestone 0.1
//
//   jot verify <file.jots> [--json] [--cache-dir <dir>] [--no-cache]
//                            parse -> bijective .jots/.jotb round trip + Merkle hash -> encode ->
//                            Minimal TCB -> certificate + Silicon Provenance Map -> 3-tier hybrid
//                            verifier (tier1.algebra / tier2.smt / tier3.loop, Phase 1 Slice 1B),
//                            memoised in the size-capped LRU Merkle proof cache (.jot-cache).
//   jot bench [examples-dir] [--json]  compile + certify dot_f32 and every filter_gt_f32 lowering
//                            (v0.1 baseline, C1, A1, v0.1.1 AOT default), pin to a P-core, lock
//                            an arena, validate, and benchmark against MSVC /O2 /arch:AVX2
//                            (/fp:precise, fast-math, branchless) at L1 / L2 / L3 sizes and
//                            10% / 50% / 90% selectivity. --json: one JSON document on stdout.
//                            Phase 1 (Slice 1A): the template-free `uop.lower(wave_ssa)` units
//                            axpy_f32 / clamp_sum_f32 / wave_dot_f32 (dense, L1 / L2 / L3) and
//                            spmv_csr_f32 over SealedCsrMatrix (banded L1 / L2 / L3 + random L2,
//                            16 / 32 / 64 nnz/row, every row checked) -> JSON key "wave".
//                            Phase 1.2 (Slice 1.2B): gemm_micro_6x16_f32 certified + hybrid-verified
//                            (10/10 units), live silicon probe ("silicon_probe"), port-model
//                            superoptimizer with live validation ("superopt"), and gemm_f32 vs three
//                            MSVC baselines over 5 shapes with every element checked ("gemm").
//   jot probe [--json]       Live Silicon Physics Auto-Prober on a pinned P-core: CPUID topology /
//                            caches / ISA, verified FMA latency / throughput / load-bandwidth probes,
//                            derived GEMM blocking (mc, kc, nc).
//   jot fmt <file.jots> [--json]
//                            Phase S2: canonical text of one .jots file on stdout; @import directives are kept, not expanded.
//   jot view <file.jots> [--markdown|--json] [--arch x86_64|arm64|both] [--format text|md|json] [--no-hybrid] [--no-emu]
//                            Phase 2 Human-View Projector (one-way audit view, never consumed by the
//                            build): badges, decompiled C++23, register live ranges, port / roofline
//                            model, Silicon Provenance table, x86-64 vs ARM64 cross-ISA diff.
//   Phase 2 (Slice 2C) bench extensions: axpy_f32_aot certified + hybrid-verified (11/11 units),
//                            "aot_nt" (vmovntps DRAM streaming vs @wave axpy vs MSVC at L1 / L2 / DRAM
//                            64 MiB), "multicore" (CacheLineChannel SPSC, gemm_f32_mt / spmv_csr_f32_mt
//                            over physical P-cores with proof.no_race + dI/dt soft ramp) and
//                            "arm64_cross_isa" (6 units -> arm64.neon_neoverse_v2, ARM64 TCB + emulator).
//   Phase 2.1 (Slice 2.1C) bench extensions: dot_f64 / norm_l2_f64 / vec3_scale_aos (@type struct) /
//                            fnv1a_hash_u8 / result_sum_enum (@type enum) certified + hybrid-verified
//                            (16/16 units, schema JOT-HYBRID/5), executed through ffi_call_wave_generic
//                            over edge sizes + gate negatives, and timed vs MSVC precise / fast ("phase2_1").
//   Phase 2.2 (Slice 2.2C) bench extensions: binary_search_u64 (wave.while / wave.if), eval_bytecode_switch
//                            (wave.switch + checked sdiv / srem), multi_acc_spill_f64 (abi.spill_frame(auto)) and
//                            modular_hash_pipeline (@module + @fn + call.direct) certified (JOT-CERT/5) + hybrid-verified
//                            (20/20 units, schema JOT-HYBRID/6), W^X loaded, edge-case checked through ffi_call_wave_generic
//                            and timed block-interleaved vs MSVC exact C++ reference semantics ("phase2_2").
//   Phase 2.3 (Slice 2.3C) bench extensions: the five stdlib/*.jots containers (Vec<u64> filtered push, Str UTF-8
//                            search, HashMap<u64,u64> batch, RingBuf<u64> batch, Shell sort) certified (JOT-CERT/5) +
//                            hybrid-verified (25/25 units, schema JOT-HYBRID/7), W^X loaded into jot_stdlib.hpp handles
//                            over ScopedVaArena / ArenaScope, lifetime / borrow / pow2 / arena gate negatives, exact
//                            correctness sweeps vs STL models, and timed vs std::vector / UTF-8 + std::string_view::find /
//                            std::unordered_map / std::deque / std::sort ("phase2_3").
//   jot run <file.jots> [--sandbox <dir>] [--timeout-ms <N>] [--allow <csv>] [--file <relpath>] [--arg <val>...] [--json]
//                            Phase 2.4: parse -> verify -> compile -> certify (JOT-CERT/6) -> hybrid-verify (JOT-HYBRID/8,
//                            proof cache) -> W^X RX load -> ffi_call_wave_supervised under the host CapPolicy (--allow caps,
//                            --sandbox fs root, captured stdio, --arg CLI args) and a SupervisoryWatchdog (--timeout-ms).
//                            Prints the result, captured stdout (hex / text), io_ops / io_bytes and the WatchdogReport;
//                            exits non-zero when --allow omits a granted capability, verification fails, a capability
//                            operation fails (sandbox / quota) or the watchdog trips.
//   Phase 2.4 (Slice 2.4C) bench extensions: cap_stdio_clock_report / cap_fs_checksum / watchdog_converge_f64 certified
//                            (JOT-CERT/6, 28/28 units) + hybrid-verified (JOT-HYBRID/8) + JOT-CACHE/6 round trip + RX
//                            loaded; stdio capture, sandboxed fs_read, `../` traversal / missing policy cap / byte quota
//                            rejections, 20 ms DeadlineExceeded and cross-thread ManualCancel with Win64 non-volatile
//                            register checks, watchdog_poll overhead (ns / poll) and per-call timings ("phase2_4").
//   jot build <file.jots> --format <coff|dll|elf-obj|elf-so|pe-exe|elf-exe> [--arch x86_64|arm64] -o <out> [--emit-c-header <h>] [--emit-rs <rs>] [--json]
//                            Phase 2.5: parse -> verify_ir -> compile -> certify (JOT-CERT/6) -> hybrid-verify (JOT-HYBRID/8) ->
//                            jot::aot::emit_binary (x86-64), or generic @wave -> AArch64 NEON -> ARM64 Minimal TCB -> ELF64 EM_AARCH64
//                            .o (arm64); optional C23 / C++23 header and Rust FFI bindings. Every artifact is built in memory and
//                            written all-or-nothing (sibling temporary + rename); capability units are refused (aot.requires_pure_unit).
//                            Phase S1: pe-exe / elf-exe emit a standalone console program (x86-64, zero CRT / libc) from a pure or
//                            capability unit whose parameters _start can provide; elf-exe is written with mode 0755.
//   Phase 2.5 (Slice 2.5C) bench extensions ("phase2_5"): dot_f64 / vec3_scale_aos / eval_bytecode_switch / modular_hash_pipeline /
//                            sort_shell_u64 emitted as standalone .dll (LoadLibraryW + GetProcAddress) / .so (dlopen + dlsym) into a
//                            temporary directory, executed natively through jot_<unit> (parity vs the gated in-process unit and the
//                            C++ reference, exported cert_digest / ir_root checked), COFF / ELF64 x86-64 / ELF64 AArch64 objects and
//                            C / Rust bindings validated in memory (magic, sizes, determinism), cap_stdio_clock_report refused; and all
//                            20 pure units compiled to AArch64 NEON, ARM64-TCB-verified and emulated against native x86-64 execution.
//   Phase S1 bench extension ("phase_s1"): cli_hello_jot / cli_file_hash / cli_copy_upper emitted as native executables of the host and
//                            run as child processes (stdout, written files and exit codes checked).
//   Phase S2: verify / view / run / build splice @import files before anything else (load_jots_with_imports), so every hash and
//                            certificate covers them. Bench extension ("phase_s2"): cli_multi_greet + cli_multi_lib as one native
//                            executable with 0 / 1 / 2 arguments; on Linux the file of cap.fs_write_exec must have mode 0755 and run.
//   Phase S3 bench extension ("phase_s3"): stage1/jotc.jots through the 3-stage bootstrap jot -> jotc1 -> jotc2 -> jotc3
//                            (jotc2 == jotc3 byte for byte, the other system's format included), then the four CLI examples
//                            compiled by jotc2 and compared with the executables Stage 0 emits for them.
//   Phase 4.2 (docs/PHASE_4_2_SPEC.md): GPU PTX backend. `jot verify <unit> [--arch ptx]` (automatic for gpu.block units)
//                            certifies the emitted PTX with the independent JOT-PTX-CERT/1 TCB and runs the CTA/warp emulator;
//                            `jot build <unit> --format ptx [--arch ptx] [--sm sm_XX] -o <out.ptx>` writes the certified PTX
//                            behind a `// JOT-PTX-CERT/1` provenance header; `jot view <unit> --arch ptx` projects it;
//                            `jot bench --gpu` checks emulator / CPU JIT / live CUDA (nvcuda.dll, libcuda.so.1) parity and times it.
#include "jot_aot_emit.hpp"
#include "jot_arm64_encoder.hpp"
#include "jot_arm64_wave_compiler.hpp"
#include "jot_cache.hpp"
#include "jot_cuda_runtime.hpp"
#include "jot_hybrid_verify.hpp"
#include "jot_ir.hpp"
#include "jot_multicore.hpp"
#include "jot_projector.hpp"
#include "jot_runtime_win64.hpp"
#include "jot_silicon_probe.hpp"
#include "jot_stdlib.hpp"
#include "jot_superopt.hpp"
#include "jot_tcb.hpp"
#include "jot_x64_encoder.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <deque>
#include <filesystem>
#include <functional>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <cerrno>
#include <csignal>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>
#endif

// std::print / std::println where the standard library ships <print> (MSVC, libstdc++ >= 14); otherwise
// (libstdc++ 13, e.g. Ubuntu 24.04 g++ 13.3) the same compile-time-checked std::format_string calls
// written with one fwrite per call.
#if __has_include(<print>)
#include <print>
namespace jot_io {
using std::print;
using std::println;
}  // namespace jot_io
#else
namespace jot_io {
template <class... Args>
void print(std::FILE* f, std::format_string<Args...> fmt, Args&&... args) {
    const std::string s = std::format(fmt, std::forward<Args>(args)...);
    std::fwrite(s.data(), 1, s.size(), f);
}
template <class... Args>
void println(std::FILE* f, std::format_string<Args...> fmt, Args&&... args) {
    std::string s = std::format(fmt, std::forward<Args>(args)...);
    s += '\n';
    std::fwrite(s.data(), 1, s.size(), f);
}
template <class... Args>
void print(std::format_string<Args...> fmt, Args&&... args) {
    print(stdout, fmt, std::forward<Args>(args)...);
}
template <class... Args>
void println(std::format_string<Args...> fmt, Args&&... args) {
    println(stdout, fmt, std::forward<Args>(args)...);
}
}  // namespace jot_io
#endif

// Baseline floating-point regimes. MSVC: the #pragma float_control / fp_contract regions below.
// GCC: per-function optimize attributes with the same meaning -- precise = strict IEEE evaluation
// order without contraction, fast = fast-math reassociation + contraction (fp_contract(on)).
// Clang ignores the optimize attribute: there both regimes compile under the command-line FP model.
#if defined(_MSC_VER) && !defined(__clang__)
#define JOT_BASELINE_PRECISE __declspec(noinline)
#define JOT_BASELINE_FAST __declspec(noinline)
#elif defined(__clang__)
#define JOT_BASELINE_PRECISE __attribute__((noinline))
#define JOT_BASELINE_FAST __attribute__((noinline))
#else
#define JOT_BASELINE_PRECISE __attribute__((noinline, optimize("no-fast-math", "fp-contract=off")))
#define JOT_BASELINE_FAST __attribute__((noinline, optimize("fast-math", "fp-contract=fast")))
#endif

// =====================================================================================
// MSVC baselines (same translation unit, /O2 /Oi /arch:AVX2). __declspec(noinline) (JOT_BASELINE_*) keeps
// them opaque; __restrict gives the auto-vectorizer every aliasing guarantee jot has.
// =====================================================================================
// Phase 2.1 host mirrors of the verified @type layouts (examples/vec3_scale_aos.jots,
// examples/result_sum_enum.jots); the static_asserts pin them to the IR-declared layouts.
struct HostVec3 {
    float x, y, z;
};
static_assert(sizeof(HostVec3) == 12 && alignof(HostVec3) == 4 && offsetof(HostVec3, y) == 4 && offsetof(HostVec3, z) == 8);
struct HostEvalItem {
    uint8_t tag;  // 0 = Ok(val), 1 = Skip
    uint8_t pad[7];
    double val;  // Ok.val payload (garbage / NaN for Skip)
};
static_assert(sizeof(HostEvalItem) == 16 && alignof(HostEvalItem) == 8 && offsetof(HostEvalItem, val) == 8);
// The @wave vec3 dot uses fused multiply-adds (ffma); the baselines use the same single-rounding
// fma through the AVX2/FMA intrinsic (std::fma may be an out-of-line CRT call under /fp:precise).
static JOT_FORCEINLINE float fma_ss(float a, float b, float c) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on, push)
#endif
// Phase 2.1 baselines (/fp:precise: strict left-to-right evaluation, no contraction).
JOT_BASELINE_PRECISE static double msvc_dot_f64_precise(uint64_t n, const double* __restrict a, const double* __restrict b) {
    double s = 0.0;
    for (uint64_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
JOT_BASELINE_PRECISE static double msvc_norm_l2_f64_precise(uint64_t n, const double* __restrict a) {
    double s = 0.0;
    for (uint64_t i = 0; i < n; ++i) s += a[i] * a[i];
    return std::sqrt(s);
}
JOT_BASELINE_PRECISE static uint64_t msvc_fnv1a_u8(uint64_t n, const uint8_t* __restrict b) {
    uint64_t h = 14695981039346656037ull;
    for (uint64_t i = 0; i < n; ++i) h = (h ^ uint64_t(b[i])) * 1099511628211ull;
    return h;
}
JOT_BASELINE_PRECISE static float msvc_vec3_scale_aos(uint64_t n, HostVec3* __restrict v, float s, float ax, float ay, float az) {
    float acc = 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        const float x = v[i].x * s, y = v[i].y * s, z = v[i].z * s;
        v[i].x = x;
        v[i].y = y;
        v[i].z = z;
        acc += fma_ss(z, az, fma_ss(y, ay, x * ax));
    }
    return acc;
}
JOT_BASELINE_PRECISE static double msvc_result_sum_enum(uint64_t n, const HostEvalItem* __restrict e) {
    double s = 0.0;
    for (uint64_t i = 0; i < n; ++i) s += e[i].tag == 0 ? e[i].val : 0.0;
    return s;
}
JOT_BASELINE_PRECISE static float msvc_dot_precise(uint64_t n, const float* __restrict a, const float* __restrict b) {
    float s = 0.0f;
    for (uint64_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
JOT_BASELINE_PRECISE static uint64_t msvc_filter_precise(uint64_t n, const float* __restrict a, float* __restrict out,
                                                         float thr) {
    uint64_t c = 0;
    for (uint64_t i = 0; i < n; ++i) {
        if (a[i] > thr) out[c++] = a[i];
    }
    return c;
}
JOT_BASELINE_PRECISE static uint64_t msvc_filter_branchless(uint64_t n, const float* __restrict a,
                                                            float* __restrict out, float thr) {
    uint64_t c = 0;
    for (uint64_t i = 0; i < n; ++i) {
        const float v = a[i];
        out[c] = v;
        c += (v > thr) ? 1u : 0u;
    }
    return c;
}
// Phase 1 baselines (same source shape as the @wave SSA they are compared against).
JOT_BASELINE_PRECISE static void msvc_axpy_precise(uint64_t n, const float* __restrict x, float* __restrict y, float a) {
    for (uint64_t i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}
JOT_BASELINE_PRECISE static float msvc_clamp_sum_precise(uint64_t n, const float* __restrict a, float lo, float hi) {
    float s = 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        const float m = lo > a[i] ? lo : a[i];
        s += hi < m ? hi : m;
    }
    return s;
}
JOT_BASELINE_PRECISE static void msvc_spmv_precise(uint64_t nrows, const uint32_t* __restrict rp, const uint32_t* __restrict ci,
                                                   const float* __restrict v, const float* __restrict x, float* __restrict y) {
    for (uint64_t r = 0; r < nrows; ++r) {
        float s = 0.0f;
        for (uint32_t k = rp[r]; k < rp[r + 1]; ++k) s += v[k] * x[ci[k]];
        y[r] = s;
    }
}
// Phase 1.2 baselines: C = alpha * A * B + beta * C, row-major, lda = K, ldb = ldc = N, ikj order
// (the inner j loop is a unit-stride saxpy the auto-vectorizer handles without reassociation).
JOT_BASELINE_PRECISE static void msvc_gemm_precise(size_t M, size_t N, size_t K, float alpha, const float* __restrict A,
                                                   const float* __restrict B, float beta, float* __restrict C) {
    for (size_t i = 0; i < M; ++i) {
        float* __restrict c = C + i * N;
        if (beta == 0.0f) {
            for (size_t j = 0; j < N; ++j) c[j] = 0.0f;
        } else {
            for (size_t j = 0; j < N; ++j) c[j] *= beta;
        }
        for (size_t k = 0; k < K; ++k) {
            const float a = alpha * A[i * K + k];
            const float* __restrict b = B + k * N;
            for (size_t j = 0; j < N; ++j) c[j] += a * b[j];
        }
    }
}
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(pop)
#endif

// Phase 2.2 host mirrors of the verified @type layouts (examples/eval_bytecode_switch.jots ByteOp,
// examples/modular_hash_pipeline.jots Packet).
struct HostByteOp {
    uint32_t op;
    uint32_t pad;
    int64_t arg;
};
static_assert(sizeof(HostByteOp) == 16 && alignof(HostByteOp) == 8 && offsetof(HostByteOp, pad) == 4 && offsetof(HostByteOp, arg) == 8);
struct HostPacket {
    uint32_t id;
    uint32_t len;
    uint64_t payload;
};
static_assert(sizeof(HostPacket) == 16 && alignof(HostPacket) == 8 && offsetof(HostPacket, len) == 4 && offsetof(HostPacket, payload) == 8);
static JOT_FORCEINLINE double fma_sd(double a, double b, double c) {
    return _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)));
}
inline constexpr double kMomentCoef[10] = {1.0, 0.5, 0.25, 2.0, -1.0, 0.75, 1.5, -0.5, 3.0, 0.125};

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on, push)
#endif
// Phase 2.2 baselines: the exact C++ reference semantics of each contract (MSVC /O2 /Oi /arch:AVX2, /fp:precise).
// Lower-bound binary search: first index of key in a sorted array, u64_max when absent.
JOT_BASELINE_PRECISE static uint64_t msvc_binary_search_u64(uint64_t n, const uint64_t* __restrict a, uint64_t key) {
    uint64_t lo = 0, hi = n;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1);
        if (a[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo < n && a[lo] == key ? lo : ~uint64_t(0);
}
// Bytecode interpreter: switch dispatch with #DE-free checked signed division (fallbacks acc / 0).
JOT_BASELINE_PRECISE static int64_t msvc_eval_bytecode(uint64_t n, const HostByteOp* __restrict ops, int64_t seed) {
    uint64_t acc = uint64_t(seed);
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t arg = uint64_t(ops[i].arg);
        const int64_t a = int64_t(acc), b = ops[i].arg;
        const bool div_ok = b != 0 && !(a == std::numeric_limits<int64_t>::min() && b == -1);
        switch (ops[i].op) {
            case 0: acc += arg; break;
            case 1: acc -= arg; break;
            case 2: acc *= arg; break;
            case 3: acc = div_ok ? uint64_t(a / b) : acc; break;
            case 4: acc = div_ok ? uint64_t(a % b) : 0; break;
            default: acc ^= arg; break;
        }
    }
    return int64_t(acc);
}
static JOT_FORCEINLINE uint64_t mix_u64_ref(uint64_t x, uint64_t k) {
    const uint64_t b = (x ^ k) * 11400714819323198485ull;
    return b ^ (b >> 29);
}
// Modular hash: h ^= mix(mix(payload, seed), id | len << 32) over every packet.
JOT_BASELINE_PRECISE static uint64_t msvc_modular_hash(uint64_t n, const HostPacket* __restrict p, uint64_t seed) {
    uint64_t h = 0;
    for (uint64_t i = 0; i < n; ++i) h ^= mix_u64_ref(mix_u64_ref(p[i].payload, seed), uint64_t(p[i].id) | (uint64_t(p[i].len) << 32));
    return h;
}
// 10 weighted moments Out[k] = sum(c[k] * S[k mod 4][i]) in the @wave evaluation order (4 lanes per moment, fused
// multiply-adds, zero-filled tail lanes, (l0 + l2) + (l1 + l3) lane reduction, left-to-right moment sum).
JOT_BASELINE_PRECISE static double msvc_multi_acc_f64(uint64_t n, const double* __restrict x, const double* __restrict y, const double* __restrict z,
                                                      const double* __restrict w, double* __restrict out) {
    const double* s[4] = {x, y, z, w};
    double acc[10][4] = {};
    const uint64_t n4 = n & ~uint64_t(3);
    for (uint64_t i = 0; i < n4; i += 4) {
        for (int k = 0; k < 10; ++k) {
            for (int l = 0; l < 4; ++l) acc[k][l] = fma_sd(s[k & 3][i + uint64_t(l)], kMomentCoef[k], acc[k][l]);
        }
    }
    for (int k = 0; k < 10; ++k) {
        for (int l = 0; l < 4; ++l) acc[k][l] = fma_sd(n4 + uint64_t(l) < n ? s[k & 3][n4 + uint64_t(l)] : 0.0, kMomentCoef[k], acc[k][l]);
    }
    double r = 0.0;
    for (int k = 0; k < 10; ++k) {
        const double sk = (acc[k][0] + acc[k][2]) + (acc[k][1] + acc[k][3]);
        out[k] = sk;
        r = k == 0 ? sk : r + sk;
    }
    return r;
}
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(pop)
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, off, push)
#pragma fp_contract(on)
#endif
// Phase 2.1 fast-math baselines (reassociation + contraction allowed: MSVC may vectorize / unroll).
JOT_BASELINE_FAST static double msvc_dot_f64_fast(uint64_t n, const double* __restrict a, const double* __restrict b) {
    double s = 0.0;
    for (uint64_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
JOT_BASELINE_FAST static double msvc_norm_l2_f64_fast(uint64_t n, const double* __restrict a) {
    double s = 0.0;
    for (uint64_t i = 0; i < n; ++i) s += a[i] * a[i];
    return std::sqrt(s);
}
JOT_BASELINE_FAST static float msvc_vec3_scale_aos_fast(uint64_t n, HostVec3* __restrict v, float s, float ax, float ay, float az) {
    float acc = 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        const float x = v[i].x * s, y = v[i].y * s, z = v[i].z * s;
        v[i].x = x;
        v[i].y = y;
        v[i].z = z;
        acc += x * ax + y * ay + z * az;
    }
    return acc;
}
JOT_BASELINE_FAST static double msvc_result_sum_enum_fast(uint64_t n, const HostEvalItem* __restrict e) {
    double s = 0.0;
    for (uint64_t i = 0; i < n; ++i) s += e[i].tag == 0 ? e[i].val : 0.0;
    return s;
}
JOT_BASELINE_FAST static float msvc_dot_fast(uint64_t n, const float* __restrict a, const float* __restrict b) {
    float s = 0.0f;
    for (uint64_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
JOT_BASELINE_FAST static uint64_t msvc_filter_fast(uint64_t n, const float* __restrict a, float* __restrict out,
                                                      float thr) {
    uint64_t c = 0;
    for (uint64_t i = 0; i < n; ++i) {
        if (a[i] > thr) out[c++] = a[i];
    }
    return c;
}
JOT_BASELINE_FAST static void msvc_axpy_fast(uint64_t n, const float* __restrict x, float* __restrict y, float a) {
    for (uint64_t i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}
JOT_BASELINE_FAST static float msvc_clamp_sum_fast(uint64_t n, const float* __restrict a, float lo, float hi) {
    float s = 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        const float m = lo > a[i] ? lo : a[i];
        s += hi < m ? hi : m;
    }
    return s;
}
JOT_BASELINE_FAST static void msvc_spmv_fast(uint64_t nrows, const uint32_t* __restrict rp, const uint32_t* __restrict ci,
                                                const float* __restrict v, const float* __restrict x, float* __restrict y) {
    for (uint64_t r = 0; r < nrows; ++r) {
        float s = 0.0f;
        for (uint32_t k = rp[r]; k < rp[r + 1]; ++k) s += v[k] * x[ci[k]];
        y[r] = s;
    }
}
JOT_BASELINE_FAST static void msvc_gemm_fast(size_t M, size_t N, size_t K, float alpha, const float* __restrict A,
                                                const float* __restrict B, float beta, float* __restrict C) {
    for (size_t i = 0; i < M; ++i) {
        float* __restrict c = C + i * N;
        if (beta == 0.0f) {
            for (size_t j = 0; j < N; ++j) c[j] = 0.0f;
        } else {
            for (size_t j = 0; j < N; ++j) c[j] *= beta;
        }
        for (size_t k = 0; k < K; ++k) {
            const float a = alpha * A[i * K + k];
            const float* __restrict b = B + k * N;
            for (size_t j = 0; j < N; ++j) c[j] += a * b[j];
        }
    }
}
// 64 x 64 x 64 cache-blocked ikj (each 64 x 64 B block is reused across 64 rows of A / C). The
// tile is a separate function: MSVC's auto-vectorizer gives up on the full 6-deep nest (C5002,
// reason 1204) but vectorizes this 3-deep ikj tile exactly like msvc_gemm_fast's inner loop.
JOT_BASELINE_FAST static void msvc_gemm_tile_fast(size_t ib, size_t kb, size_t jb, float alpha, const float* __restrict A,
                                                     size_t lda, const float* __restrict B, size_t ldb, float* __restrict C,
                                                     size_t ldc) {
    for (size_t i = 0; i < ib; ++i) {
        float* __restrict c = C + i * ldc;
        for (size_t k = 0; k < kb; ++k) {
            const float a = alpha * A[i * lda + k];
            const float* __restrict b = B + k * ldb;
            for (size_t j = 0; j < jb; ++j) c[j] += a * b[j];
        }
    }
}
JOT_BASELINE_FAST static void msvc_gemm_blocked_fast(size_t M, size_t N, size_t K, float alpha, const float* __restrict A,
                                                        const float* __restrict B, float beta, float* __restrict C) {
    constexpr size_t kBlk = 64;
    for (size_t i = 0; i < M; ++i) {
        float* __restrict c = C + i * N;
        if (beta == 0.0f) {
            for (size_t j = 0; j < N; ++j) c[j] = 0.0f;
        } else {
            for (size_t j = 0; j < N; ++j) c[j] *= beta;
        }
    }
    for (size_t i0 = 0; i0 < M; i0 += kBlk) {
        const size_t ib = i0 + kBlk < M ? kBlk : M - i0;
        for (size_t k0 = 0; k0 < K; k0 += kBlk) {
            const size_t kb = k0 + kBlk < K ? kBlk : K - k0;
            for (size_t j0 = 0; j0 < N; j0 += kBlk) {
                const size_t jb = j0 + kBlk < N ? kBlk : N - j0;
                msvc_gemm_tile_fast(ib, kb, jb, alpha, A + i0 * K + k0, K, B + k0 * N + j0, N, C + i0 * N + j0, N);
            }
        }
    }
}
#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off)
#pragma float_control(pop)
#endif

namespace {

using namespace jot;

#ifdef _WIN32
constexpr const char* kMemLockName = "VirtualLock'ed";
#else
constexpr const char* kMemLockName = "mlock'ed";
#endif

std::expected<std::string, std::string> read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return std::unexpected(std::format("cannot open '{}'", p.string()));
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string hex_bytes(std::span<const uint8_t> b, size_t max_bytes) {
    std::string s;
    for (size_t i = 0; i < b.size() && i < max_bytes; ++i) s += std::format("{:02x} ", b[i]);
    if (b.size() > max_bytes) s += "..";
    return s;
}

// =====================================================================================
// The full verification pipeline for one .jots unit
// =====================================================================================
struct Pipeline {
    std::string path;
    UnitIR ir;
    std::string canonical;
    bool source_canonical = false;
    std::vector<uint8_t> jotb;
    Digest merkle{};
    IrCheckResult irc;
    CompiledKernel kernel;
    // Phase 2.2: the verified function layout of an @module (entry + @fn spans) and per-function frame / stack
    // statistics, as emitted by the untrusted wave compiler. certify_unit re-verifies every span; an empty list
    // is a single-function unit.
    std::vector<FunctionSpan> fn_spans;
    std::vector<wave::FnStats> fns;
    uint32_t call_depth = 0, call_stack_bytes = 0;
    size_t skipped_fns = 0;  // --only: @fn bodies out of reach, checked by verify_ir alone
    bool focused = false;    // --only <@fn>: `ir` is the target and its callees behind a stub entry
    VerificationCertificate cert;
    size_t provenance_matched = 0;
    size_t mnemonic_agree = 0;
    bool provenance_ok = false;
    std::vector<std::string> steps;  // human-readable step log
    bool ok() const { return irc.ok && cert.verified && provenance_ok; }
};

// ---- Phase 4.3 §2.6: developer diagnostics ------------------------------------------------------------------------------
// "file:line:col: error: ..." + source excerpt + caret for parse / import errors, and the source line of each verify_ir
// finding. Printed to stderr after the command's own output and never with --json (whose fields are unchanged).
std::string g_source_diag;
void note_parse_error(const ParseError& e, const std::filesystem::path& entry) {
    if (g_source_diag.empty()) g_source_diag = render_parse_error(e, entry);
}
// Phase 4.6: the directive a finding names ("@fn <name>", "function / worker '<name>'", else a `where` of "@wave", "@axiom", ..), or nullptr.
const Directive* diagnostic_scope(const UnitIR& ir, const std::string& where, const std::string& message) {
    const std::string text = where + " " + message;
    const auto word = [&](size_t at) {
        size_t e = at;
        while (e < text.size() && (std::isalnum(static_cast<unsigned char>(text[e])) || text[e] == '_')) ++e;
        return text.substr(at, e - at);
    };
    const auto fn = [&](const std::string& name) -> const Directive* {
        if (name.empty()) return nullptr;
        for (const Directive& D : ir.directives) {
            if (D.name == "fn" && tcb_detail::fn_directive_name(D) == name) return &D;
        }
        return nullptr;
    };
    for (const std::string_view tag : {"@fn ", "function '", "worker '"}) {
        for (size_t at = text.find(tag); at != std::string::npos; at = text.find(tag, at + 1)) {
            if (const Directive* D = fn(word(at + tag.size()))) return D;
        }
    }
    if (text.starts_with("@")) {
        const std::string name = word(1);
        if (name == "wave" || name == "axiom" || name == "topology" || name == "silicon") return ir.find(name);
    }
    return nullptr;
}
// Where to look for the text a finding quotes: in its own directive, else the entry's directives (a finding in an @fn names it),
// the helpers of the entry file and the libraries it imports.
std::vector<const Directive*> search_order(const UnitIR& ir, const Directive* scope) {
    if (scope != nullptr) return {scope};
    std::vector<const Directive*> v;
    for (const Directive& D : ir.directives) v.push_back(&D);
    std::ranges::stable_sort(v, {}, [](const Directive* D) { return !D->file.empty() ? 2 : D->name == "fn" ? 1 : 0; });
    return v;
}
std::filesystem::path source_of(const Directive& D, const std::filesystem::path& entry) {
    return D.file.empty() ? entry : std::filesystem::path(D.file);
}
struct SourceLine {
    const Directive* in = nullptr;
    size_t line = 0;
};
// The longest statement `text` quotes.
SourceLine quoted_statement(const std::vector<const Directive*>& where, const std::string& text) {
    SourceLine r;
    size_t best = 0;
    for (const Directive* D : where) {
        const auto walk = [&](const auto& self, const std::vector<Stmt>& body) -> void {
            for (const Stmt& st : body) {
                if (st.line != 0 && st.head.size() >= 6 && st.head.size() > best && text.find(st.head) != std::string::npos) {
                    best = st.head.size();
                    r = {D, st.line};
                }
                self(self, st.body);
            }
        };
        walk(walk, D->body);
    }
    return r;
}
// Phase 4.7C: "access <op> <index> < len(<Region>) ..." (Tier 2 affine bounds): the statement `<op>...(<Region>, <index>...`.
SourceLine access_statement(const std::vector<const Directive*>& where, const std::string& text) {
    SourceLine r;
    const size_t at = text.find("access ");
    const size_t len = text.find("len(", at == std::string::npos ? 0 : at);
    if (at == std::string::npos || len == std::string::npos) return r;
    const size_t op_end = text.find(' ', at + 7);
    const size_t idx_end = op_end == std::string::npos ? op_end : text.find(' ', op_end + 1);
    const size_t reg_end = text.find(')', len + 4);
    if (idx_end == std::string::npos || reg_end == std::string::npos) return r;
    const std::string op = text.substr(at + 7, op_end - at - 7);
    const std::string arg = "(" + text.substr(len + 4, reg_end - len - 4) + ", " + text.substr(op_end + 1, idx_end - op_end - 1);
    for (const Directive* D : where) {
        const auto walk = [&](const auto& self, const std::vector<Stmt>& body) -> void {
            for (const Stmt& st : body) {
                if (r.line != 0) return;
                const size_t a = st.head.find(arg);
                const char next = a == std::string::npos || a + arg.size() >= st.head.size() ? ')' : st.head[a + arg.size()];
                if (st.line != 0 && st.head.find(op) != std::string::npos && a != std::string::npos && (next == ')' || next == ',')) {
                    r = {D, st.line};
                    return;
                }
                self(self, st.body);
            }
        };
        walk(walk, D->body);
        if (r.line != 0) break;
    }
    return r;
}

// Phase 4.7 review: a finding about a declared budget names no statement of the body (`where` is "entry" or the clause), so it
// takes the line that declares the budget: proof.wcet_cycles(N) for a WCET bound that the machine code exceeds (x86-64, AArch64,
// PTX), gpu.max_regs(R) for PTX that declares more registers.
SourceLine contract_statement(const UnitIR& ir, const Diagnostic& d) {
    SourceLine r;
    std::string_view head;
    if (d.code == "wcet.budget_exceeded") head = "req proof.wcet_cycles(";
    else if (d.code == "gpu.hazard_reg_limit") head = "gpu.max_regs(";
    if (head.empty()) return r;
    for (const Directive& D : ir.directives) {
        const auto walk = [&](const auto& self, const std::vector<Stmt>& body) -> void {
            for (const Stmt& st : body) {
                if (r.line != 0) return;
                if (st.line != 0 && (st.head.starts_with(head) || st.head.starts_with(head.substr(head.find(' ') + 1)))) {
                    r = {&D, st.line};
                    return;
                }
                self(self, st.body);
            }
        };
        walk(walk, D.body);
        if (r.line != 0) break;
    }
    return r;
}

// The source location of a finding: the statement its text quotes, else its directive. file "" is the entry.
struct DiagLocation {
    std::string file;
    size_t line = 0;
    std::string fn;  // the @fn the finding is in ("" for the @wave / a directive-level finding)
};
DiagLocation locate_diagnostic(const UnitIR& ir, const Diagnostic& d) {
    DiagLocation r;
    const std::string hay = d.where + " " + d.message;
    const Directive* scope = diagnostic_scope(ir, d.where, d.message);
    SourceLine st = quoted_statement(search_order(ir, scope), hay);
    if (st.line == 0) st = access_statement(search_order(ir, scope), hay);
    if (st.line == 0) st = contract_statement(ir, d);
    r.line = st.line;
    r.file = st.in != nullptr ? st.in->file : std::string{};
    const Directive* in = st.in != nullptr ? st.in : scope;
    if (r.line == 0 && scope != nullptr) {
        r.line = scope->line;
        r.file = scope->file;
    }
    if (r.line == 0) {  // a directive-level finding: "@fn name", "@wave", "@axiom", ...
        for (const Directive& D : ir.directives) {
            if (D.line == 0) continue;
            const std::string word = D.header.substr(0, D.header.find_first_of(" (<"));
            const std::string tag = "@" + D.name;
            const bool named = !word.empty() && (d.where == tag + " " + word || d.where.starts_with(tag + " " + word + " ") ||
                                                 d.where.starts_with(tag + " " + word + ":"));
            if (named || (r.line == 0 && d.where == tag)) {
                r.line = D.line;
                r.file = D.file;
                in = &D;
                if (named) break;
            }
        }
    }
    if (in != nullptr && in->name == "fn") r.fn = tcb_detail::fn_directive_name(*in);
    return r;
}

void note_ir_diagnostics(const UnitIR& ir, const std::vector<Diagnostic>& diags, const std::filesystem::path& entry) {
    // Phase 4.7C: every finding is attributed (no 8-diagnostic cap)
    for (const Diagnostic& d : diags) {
        const DiagLocation at = locate_diagnostic(ir, d);
        if (at.line == 0) continue;
        g_source_diag += render_source_excerpt(at.file.empty() ? entry : std::filesystem::path(at.file), at.line, 0, d.code + ": " + d.message);
    }
}

// Phase 4.7C (PHASE_4_7_SPEC section C3): structured {file, line, fn, pc} on every printed / --json diagnostic of verify_ir,
// JOT-CERT/6, JOT-ARM64-CERT/2, JOT-PTX-CERT/1 and JOT-HYBRID/8. Rendering only: the findings, verdicts and digests are
// those of the verifiers. While a DiagAttribution is alive, the unit it names supplies the source lines.
struct DiagAttrCtx {
    const UnitIR* ir = nullptr;
    std::filesystem::path entry;
    const CompiledKernel* kernel = nullptr;  // x86-64: a finding at a pc takes the source line of the provenance entry there
    const std::vector<FunctionSpan>* spans = nullptr;  //   and the @fn whose span holds it
};
DiagAttrCtx g_diag_ctx;
struct DiagAttribution {
    DiagAttrCtx prev;
    DiagAttribution(const UnitIR& ir, const std::filesystem::path& entry, const CompiledKernel* kernel = nullptr,
                    const std::vector<FunctionSpan>* spans = nullptr)
        : prev(g_diag_ctx) {
        g_diag_ctx = DiagAttrCtx{&ir, entry, kernel, spans};
    }
    ~DiagAttribution() { g_diag_ctx = prev; }
    DiagAttribution(const DiagAttribution&) = delete;
    DiagAttribution& operator=(const DiagAttribution&) = delete;
};
// "pc=0x01a4" (or "@0x01a4" / "offset 0x01a4") in a where / message text
int64_t diag_pc_of(std::string_view t) {
    for (std::string_view key : {std::string_view("pc=0x"), std::string_view("pc 0x"), std::string_view("@0x")}) {
        const size_t q = t.find(key);
        if (q == std::string_view::npos) continue;
        size_t e = q + key.size();
        int64_t v = 0;
        size_t digits = 0;
        for (; e < t.size() && digits < 12 && std::isxdigit(static_cast<unsigned char>(t[e])); ++e, ++digits) {
            const char c = char(std::tolower(static_cast<unsigned char>(t[e])));
            v = v * 16 + (c <= '9' ? c - '0' : c - 'a' + 10);
        }
        if (digits != 0) return v;
    }
    return -1;
}
Diagnostic attributed(const Diagnostic& d) {
    Diagnostic x = d;
    if (x.pc < 0) x.pc = diag_pc_of(x.where);
    if (x.pc < 0) x.pc = diag_pc_of(x.message);
    if (x.fn.empty() && x.where.starts_with("@fn ")) {
        const std::string_view w = std::string_view(x.where).substr(4);
        x.fn = std::string(w.substr(0, w.find_first_of(" :(")));
    }
    if (const auto* sp = g_diag_ctx.spans; sp != nullptr && x.fn.empty() && x.pc >= 0) {
        for (size_t i = 1; i < sp->size(); ++i) {  // span 0 is the entry
            const FunctionSpan& f = (*sp)[i];
            if (uint64_t(x.pc) >= f.offset && uint64_t(x.pc) - f.offset < f.size && f.name != kCapGateSpanName) x.fn = f.name;
        }
    }
    if (const CompiledKernel* k = g_diag_ctx.kernel; k != nullptr && x.line == 0 && x.pc >= 0) {
        // the instruction at (or the last one before) the pc; glue without a statement of its own (frame, epilogue, branch
        // targets) takes the last source line stamped before it
        const ProvenanceEntry* best = nullptr;
        for (const ProvenanceEntry& e : k->provenance) {
            if (e.pc_offset > size_t(x.pc)) break;
            if (e.src_line != 0 || best == nullptr || best->src_line == 0) best = &e;
        }
        if (best != nullptr && best->src_line != 0) {
            x.line = best->src_line;
            x.file = best->src_file_id < k->src_files.size() ? k->src_files[best->src_file_id] : std::string();
        }
    }
    if (g_diag_ctx.ir != nullptr && x.line == 0) {
        const DiagLocation at = locate_diagnostic(*g_diag_ctx.ir, d);
        if (at.line != 0) {
            x.line = uint32_t(at.line);
            x.file = at.file;
            if (x.fn.empty()) x.fn = at.fn;
        }
    }
    if (x.line != 0 && x.file.empty()) x.file = g_diag_ctx.entry.empty() ? std::string("<unit>") : g_diag_ctx.entry.string();
    return x;
}
std::string diag_location_text(const Diagnostic& x) {
    std::string s;
    if (x.line != 0) s += std::format("{}:{}", x.file, x.line);
    if (!x.fn.empty()) s += std::format("{}@fn {}", s.empty() ? "" : " in ", x.fn);
    if (x.pc >= 0) s += std::format("{}pc=0x{:04x}", s.empty() ? "" : " ", x.pc);
    return s;
}

// A compiler error: the statement its text quotes ('operand', 'callee', ...), with the caret under that token.
void note_compile_error(const UnitIR& ir, const std::string& msg, const std::filesystem::path& entry) {
    const Directive* scope = diagnostic_scope(ir, "", msg);
    const std::vector<const Directive*> where = search_order(ir, scope);
    if (const SourceLine st = quoted_statement(where, msg); st.line != 0) {
        g_source_diag += render_source_excerpt(source_of(*st.in, entry), st.line, 0, "compile: " + msg);
        return;
    }
    // Phase 4.5B: an SSA name clash ("SSA value '%x' defined twice") is in the one directive that defines %x twice, at its
    // second definition -- not in the first directive that mentions %x (an imported library comes first in the merged IR
    // and may define a %x of its own).
    if (const size_t q = msg.find("SSA value '"); q != std::string::npos && msg.find("' defined twice", q) != std::string::npos) {
        const size_t b = q + 11, e = msg.find('\'', b);
        const std::string tok = msg.substr(b, e - b);
        for (const Directive* D : where) {
            size_t defs = 0, line = 0;
            auto walk = [&](auto&& self, const std::vector<Stmt>& body) -> void {
                for (const Stmt& st : body) {
                    if (st.line != 0 && st.head.starts_with(tok) && st.head.size() > tok.size() &&
                        (st.head[tok.size()] == ':' || st.head[tok.size()] == ' ') && ++defs == 2)
                        line = st.line;
                    self(self, st.body);
                }
            };
            walk(walk, D->body);
            if (line != 0) {
                g_source_diag += render_source_excerpt(source_of(*D, entry), line, 0, msg, tok);
                return;
            }
        }
    }
    for (size_t q = msg.find('\''); q != std::string::npos; q = msg.find('\'', q + 1)) {
        const size_t e = msg.find('\'', q + 1);
        if (e == std::string::npos) break;
        const std::string tok = msg.substr(q + 1, e - q - 1);
        q = e;
        if (tok.empty() || tok.size() > 80) continue;
        for (const Directive* D : where) {
            size_t line = 0;
            auto walk = [&](auto&& self, const std::vector<Stmt>& body) -> void {
                for (const Stmt& st : body) {
                    if (line == 0 && st.line != 0 && st.head.find(tok) != std::string::npos) line = st.line;
                    self(self, st.body);
                }
            };
            walk(walk, D->body);
            if (line != 0) {
                g_source_diag += render_source_excerpt(source_of(*D, entry), line, 0, msg, tok);
                return;
            }
        }
    }
    if (scope != nullptr && scope->line != 0 && g_source_diag.empty()) {
        g_source_diag += render_source_excerpt(source_of(*scope, entry), scope->line, 0, "compile: " + msg);
    }
}

// The instruction the TCB decoded at `pc`, or nullptr (the listing is in ascending pc order).
const DecodedInst* listing_at(const std::vector<DecodedInst>& listing, size_t pc) {
    const auto it = std::ranges::lower_bound(listing, pc, {}, &DecodedInst::offset);
    return it != listing.end() && it->offset == pc ? &*it : nullptr;
}

// Phase 4.6: the functions of a module that some of its bodies need (any mention of a function name counts as a use).
class ModuleScope {
public:
    explicit ModuleScope(const UnitIR& ir) : ir_(ir) {
        for (size_t i = 0; i < ir.directives.size(); ++i) {
            if (ir.directives[i].name == "fn") fns_.emplace(tcb_detail::fn_directive_name(ir.directives[i]), i);
        }
    }
    // `name` (when it is an @fn) and everything it reaches
    void reach(const std::string& name) {
        const auto it = fns_.find(name);
        if (it == fns_.end() || !keep_.insert(it->second).second) return;
        walk(ir_.directives[it->second].body, [&](const std::string& h) { scan(h); });
    }
    // everything the entry reaches
    void reach_entry() {
        for (const Directive& D : ir_.directives) {
            if (D.name == "fn") continue;
            scan(D.header);
            walk(D.body, [&](const std::string& h) { scan(h); });
        }
    }
    bool is_fn(const std::string& name) const { return fns_.contains(name); }
    size_t skipped() const { return fns_.size() - keep_.size(); }
    // The hidden KernelCtx argument of the helpers (a capability call or a const.load in any of them) is needed only by a
    // function that is left out: a module without it would compile the others differently.
    bool drops_ctx() const {
        bool kept = false, dropped = false;
        for (const auto& [name, i] : fns_) {
            walk(ir_.directives[i].body, [&](const std::string& h) {
                if (h.find("cap.") != std::string::npos || h.find("const.load") != std::string::npos) (keep_.contains(i) ? kept : dropped) = true;
            });
        }
        return dropped && !kept;
    }
    UnitIR module() const {
        UnitIR out;
        for (size_t i = 0; i < ir_.directives.size(); ++i) {
            if (ir_.directives[i].name != "fn" || keep_.contains(i)) out.directives.push_back(ir_.directives[i]);
        }
        return out;
    }

private:
    template <class F>
    static void walk(const std::vector<Stmt>& body, const F& f) {
        for (const Stmt& s : body) {
            f(s.head);
            walk(s.body, f);
        }
    }
    void scan(const std::string& text) {
        for (size_t i = 0; i < text.size();) {
            size_t e = i;
            while (e < text.size() && (std::isalnum(static_cast<unsigned char>(text[e])) || text[e] == '_')) ++e;
            // %name, .name and @name are an SSA value, an operation or field and a directive, never a function
            if (e > i && (i == 0 || (text[i - 1] != '%' && text[i - 1] != '.' && text[i - 1] != '@'))) reach(text.substr(i, e - i));
            i = std::max(e, i + 1);
        }
    }

    const UnitIR& ir_;
    std::map<std::string, size_t> fns_;
    std::set<size_t> keep_;
};

// Phase 4.6R: an entry body that calls nothing, under the unit's own @axiom, @topology and @silicon: one loop, one store when
// the unit has a region_mut (the TCB wants to see it written) and a constant result. std::nullopt: no region_mut element it can
// store to.
std::optional<std::vector<Stmt>> stub_entry(const IrContract& c) {
    const auto zero = [](ScalarTy t) -> std::string {
        return std::format("const.{}({})", scalar_name(t), t == ScalarTy::Bool ? "false" : scalar_is_float(t) ? "0.0" : "0");
    };
    std::vector<Stmt> body;
    Stmt loop{"wave.for %jot_i = 0 to 1 step 1 unroll(1)", true, {}, 0};
    loop.body.push_back(Stmt{"proof.terminates(steps = 1)", false, {}, 0});
    loop.body.push_back(Stmt{"proof.affine_bounds(%jot_i < 1)", false, {}, 0});
    if (c.has_mut_region) {
        std::string store;
        const auto with = [&](ScalarTy t, std::string text) {
            body.push_back(Stmt{std::format("%jot_v:{} = {}", scalar_name(t), zero(t)), false, {}, 0});
            store = std::move(text);
        };
        for (const auto& p : c.params) {
            if (!store.empty()) break;
            if (!p.is_mut || p.is_index) continue;
            if (const auto t = parse_scalar(p.elem_type)) {
                with(*t, std::format("store.scalar({}, %jot_i, %jot_v)", p.name));
            } else if (const StructDecl* d = c.types.find_struct(p.elem_type)) {
                for (const StructField& f : d->fields) {
                    if (const auto ft = parse_scalar(f.type_name)) {
                        with(*ft, std::format("struct.store_field({}, %jot_i, {}, %jot_v)", p.name, f.name));
                        break;
                    }
                }
            }
        }
        if (store.empty()) return std::nullopt;
        loop.body.push_back(Stmt{std::move(store), false, {}, 0});
    }
    body.push_back(std::move(loop));
    if (c.ret_type != "void") {
        const auto t = parse_scalar(c.ret_type);
        if (!t) return std::nullopt;
        body.push_back(Stmt{std::format("%jot_r:{} = {}", c.ret_type, zero(*t)), false, {}, 0});
        body.push_back(Stmt{"wave.return(%jot_r)", false, {}, 0});
    }
    return body;
}

std::expected<Pipeline, std::string> finish_pipeline(Pipeline P, const std::filesystem::path& path, bool pass_ctx);
std::optional<Pipeline> focused_pipeline(const Pipeline& whole, const std::filesystem::path& path, const std::string& target);

// `only` (jot verify --only): the function under test. The .jotb tamper trials are skipped and, once the whole IR passed
// verify_ir, only the functions it needs are compiled and certified: an @fn and its callees (focused_pipeline), the entry and
// everything it reaches.
std::expected<Pipeline, std::string> run_pipeline(const std::filesystem::path& path, const std::string* only = nullptr) {
    Pipeline P;
    P.path = path.string();
    if (!sha256_self_test()) return std::unexpected(std::string("SHA-256 known-answer self-test FAILED"));
    P.steps.push_back("[sha256]      FIPS 180-4 known-answer self-test: OK");

    auto src = read_file(path);
    if (!src) return std::unexpected(src.error());
    auto ir = parse_jots(*src);
    if (!ir) {
        note_parse_error(ir.error(), path);
        return std::unexpected(std::format("parse error: {}", ir.error().str()));
    }
    std::string lf = *src;
    std::erase(lf, '\r');
    P.source_canonical = (lf == format_jots(*ir));
    // Phase S2: from here on the unit is self-contained -- every digest, certificate and cache key covers its imports.
    const size_t imports = ir->count("import"), own = ir->directives.size() - imports;
    auto merged = resolve_imports(std::move(*ir), path);
    if (!merged) {
        note_parse_error(merged.error(), path);
        return std::unexpected(std::format("import error: {}", merged.error().str()));
    }
    P.ir = std::move(*merged);
    if (imports != 0) {
        P.steps.push_back(std::format("[import]      OK  {} @import directive(s) resolved, {} imported directive(s) spliced", imports,
                                      P.ir.directives.size() - own));
    }
    P.steps.push_back(std::format("[parse]       OK  unit={}  directives={}  statements={}",
                                  P.ir.find("unit") ? P.ir.find("unit")->header : "?", P.ir.directives.size(),
                                  P.ir.statement_count()));

    // ---- bijection .jots <-> UnitIR <-> .jotb ------------------------------------------
    P.canonical = format_jots(P.ir);
    auto reparsed = parse_jots(P.canonical);
    if (!reparsed || *reparsed != P.ir) return std::unexpected(std::string("canonical text does not re-parse to the same IR"));
    P.jotb = serialize_jotb(P.ir);
    auto back = deserialize_jotb(P.jotb);
    if (!back) return std::unexpected(std::format(".jotb decode failed: {}", back.error()));
    if (*back != P.ir) return std::unexpected(std::string(".jotb -> UnitIR is not identical"));
    if (serialize_jotb(*back) != P.jotb) return std::unexpected(std::string(".jotb re-encoding is not stable"));
    if (format_jots(*back) != P.canonical) return std::unexpected(std::string(".jotb -> .jots is not identical"));
    P.merkle = merkle_root(P.ir);
    if (merkle_root(*back) != P.merkle) return std::unexpected(std::string("Merkle root differs after round trip"));
    // Tamper sensitivity: flipping any single payload byte must be rejected or re-hash differently.
    size_t tamper_detected = 0, tamper_trials = 0;
    for (size_t i = 0; only == nullptr && i < P.jotb.size(); i += std::max<size_t>(1, P.jotb.size() / 64)) {
        std::vector<uint8_t> t = P.jotb;
        t[i] ^= 0x01;
        ++tamper_trials;
        auto d = deserialize_jotb(t);
        if (!d || merkle_root(*d) != P.merkle) ++tamper_detected;
    }
    if (tamper_detected != tamper_trials) return std::unexpected(std::string("a .jotb bit flip went undetected"));
    P.steps.push_back(std::format("[canonical]   source is byte-canonical .jots: {}", P.source_canonical ? "yes" : "NO (normalized)"));
    P.steps.push_back(std::format(
        "[bijection]   .jots -> UnitIR -> .jotb ({} B) -> UnitIR -> .jots : IDENTICAL (IR ==, .jotb stable, text stable)",
        P.jotb.size()));
    P.steps.push_back(std::format("[merkle]      root = {}  (bit-flip sensitivity {}/{})", to_hex(P.merkle),
                                  tamper_detected, tamper_trials));

    // ---- Minimal TCB: IR obligations ---------------------------------------------------
    P.irc = verify_ir(P.ir);
    bool pass_ctx = false;
    if (P.irc.ok && only != nullptr) {
        if (auto focused = focused_pipeline(P, path, *only)) return std::move(*focused);
        ModuleScope scope(P.ir);
        scope.reach(*only);
        scope.reach_entry();
        if (scope.skipped() != 0) {
            pass_ctx = scope.drops_ctx();
            P.skipped_fns = scope.skipped();
            P.ir = scope.module();
            P.irc = verify_ir(P.ir);
        }
    }
    return finish_pipeline(std::move(P), path, pass_ctx);
}

// The steps from a checked IR to its certificate: compile, certify, compare the provenance.
std::expected<Pipeline, std::string> finish_pipeline(Pipeline P, const std::filesystem::path& path, bool pass_ctx) {
    if (!P.irc.ok) note_ir_diagnostics(P.ir, P.irc.diagnostics, path);
    const IrContract& c = P.irc.contract;
    if (P.irc.ok) {
        std::string regions;
        for (const auto& r : c.region_params) regions += (regions.empty() ? "" : ",") + r;
        P.steps.push_back(std::format(
            "[tcb.ir]      VERIFIED  cap.grant({}) | disjoint{{{}}} | align>={} | affine_bounds x{} | "
            "terminates x{} | wave.loop x{} | fp.mode={} ftz_daz={}",
            cap_mask_text(c.granted_caps), regions, c.min_align, c.affine_bounds, c.terminates, c.wave_loops, c.fp_mode, c.ftz_daz));
    } else {
        P.steps.push_back(std::format("[tcb.ir]      REJECTED ({} diagnostics)", P.irc.diagnostics.size()));
    }

    // ---- untrusted encoder -------------------------------------------------------------
    // uop.lower(wave_ssa) units go straight to the wave compiler, which also reports the function spans of an
    // @module (passed to certify_unit, the hybrid verifier and the proof cache); everything else (templates,
    // malformed @silicon) goes through compile_unit.
    size_t n_lower = 0, n_tmpl = 0;
    if (const Directive* si = P.ir.find("silicon")) {
        for (const Stmt& s : si->body) {
            n_lower += s.head.starts_with("uop.lower(");
            n_tmpl += s.head.starts_with("uop.template(");
        }
    }
    if (n_lower == 1 && n_tmpl == 0 && P.ir.find("unit")) {
        auto cu = compile_wave_unit(P.ir, pass_ctx);
        if (!cu) {
            note_compile_error(P.ir, cu.error(), path);
            return std::unexpected(std::format("encoder: wave compiler: {}", cu.error()));
        }
        P.kernel = std::move(cu->kernel);
        P.fn_spans = std::move(cu->fn_spans);
        P.fns = std::move(cu->fns);
        P.call_depth = cu->call_depth;
        P.call_stack_bytes = cu->call_stack_bytes;
    } else {
        auto k = compile_unit(P.ir);
        if (!k) {
            note_compile_error(P.ir, k.error(), path);
            return std::unexpected(std::format("encoder: {}", k.error()));
        }
        P.kernel = std::move(*k);
    }
    P.steps.push_back(std::format("[encode]      template={}  code={} B  hot loop @0x{:04x} ({} B, {}B-aligned: {})",
                                  P.kernel.template_name, P.kernel.code.size(), P.kernel.hot_loop_offset,
                                  P.kernel.hot_loop_bytes, 64, P.kernel.hot_loop_offset % 64 == 0 ? "yes" : "no"));

    // ---- Minimal TCB: machine code -------------------------------------------------------
    P.cert = certify_unit(P.ir, P.kernel.code, P.fn_spans);
    if (!P.cert.verified) {  // Phase 4.3 §2.6: a machine-code finding names the wave op (provenance) of its pc, hence its line
        std::vector<Diagnostic> linked;
        for (const Diagnostic& d : P.cert.diagnostics) {
            Diagnostic l = d;
            if (d.where.starts_with("pc=0x")) {
                uint64_t pc = 0;
                const std::string_view hx = std::string_view(d.where).substr(5);
                if (const auto r = std::from_chars(hx.data(), hx.data() + hx.size(), pc, 16); r.ec == std::errc{} && r.ptr != hx.data()) {
                    const ProvenanceEntry* best = nullptr;
                    for (const auto& e : P.kernel.provenance) {
                        if (e.pc_offset <= pc && (!best || e.pc_offset >= best->pc_offset)) best = &e;
                    }
                    if (best) l.where = d.where + " " + best->layer2_op;
                    for (size_t i = 0; i < P.cert.fn_spans.size(); ++i) {
                        const FunctionSpan& sp = P.cert.fn_spans[i];
                        if (pc >= sp.offset && pc < uint64_t(sp.offset) + sp.size) l.where = (i == 0 ? "@wave " : "@fn " + sp.name + " ") + l.where;
                    }
                }
            }
            linked.push_back(std::move(l));
        }
        note_ir_diagnostics(P.ir, linked, path);
    }
    P.steps.push_back(std::format("[tcb.x64]     {}  insts={}  diagnostics={}", P.cert.verified ? "VERIFIED" : "REJECTED",
                                  P.cert.inst_count, P.cert.diagnostics.size()));
    if (P.fn_spans.size() > 1 || P.cert.uses_spill_frame) {
        std::string spans;
        for (const FunctionSpan& sp : P.cert.fn_spans) spans += std::format(" {}@0x{:04x}+{}", sp.name, sp.offset, sp.size);
        P.steps.push_back(std::format("[tcb.frame]   spill_frame={} saved_gprs=0x{:04x} saved_xmms=0x{:04x} frame={} B | call_graph depth={} max_stack={} B |"
                                      " spans:{}",
                                      P.cert.uses_spill_frame ? "yes" : "no", P.cert.saved_gprs, P.cert.saved_xmms, P.cert.frame_bytes,
                                      P.cert.call_graph_depth, P.cert.call_graph_max_stack, spans.empty() ? " (entry only)" : spans));
    }

    if (c.wcet_budget != 0) {  // Phase 4.1A
        const uint64_t w = P.cert.wcet_upper_cycles;
        P.steps.push_back(w == 0 ? std::format("[tcb.wcet]    wcet_upper=? / {} cycles (FAIL)", c.wcet_budget)
                                 : std::format("[tcb.wcet]    wcet_upper={} / {} cycles ({})", w, c.wcet_budget, w <= c.wcet_budget ? "PASS" : "FAIL"));
    }
    if (c.zero_alloc) P.steps.push_back(std::format("[tcb.rt]      zero_alloc={}", (c.granted_caps & ~kRtAllowedCaps) == 0 ? "PASS" : "FAIL"));

    // ---- provenance cross-check: encoder PCs == independently decoded boundaries ----------
    std::set<size_t> tcb_pcs, prov_pcs;
    for (const auto& i : P.cert.listing) tcb_pcs.insert(i.offset);
    for (const auto& e : P.kernel.provenance) prov_pcs.insert(e.pc_offset);
    P.provenance_matched = 0;
    for (size_t pc : prov_pcs) P.provenance_matched += tcb_pcs.count(pc);
    P.mnemonic_agree = 0;
    for (const auto& e : P.kernel.provenance) {
        const DecodedInst* it = listing_at(P.cert.listing, e.pc_offset);
        if (it == nullptr) continue;
        const std::string first = e.asm_desc.substr(0, e.asm_desc.find(' '));
        // the TCB names the sealed __jot_cap_gate entries with full operand text ("sub rsp, 40", ".quad cap_dispatch ..."):
        // their first word is the mnemonic
        const std::string tcb_first = it->mnemonic.substr(0, it->mnemonic.find(' '));
        if (first == tcb_first || (it->mnemonic == "jcc" && first.starts_with("j"))) ++P.mnemonic_agree;
    }
    P.provenance_ok = tcb_pcs == prov_pcs && P.kernel.provenance.size() == P.cert.listing.size() &&
                      P.mnemonic_agree == P.cert.listing.size();
    P.steps.push_back(std::format("[provenance]  {} entries | PC set == TCB instruction boundaries: {} | encoder/TCB mnemonic agreement {}/{}",
                                  P.kernel.provenance.size(), tcb_pcs == prov_pcs ? "yes" : "NO", P.mnemonic_agree,
                                  P.cert.listing.size()));
    return P;
}

void print_diagnostics(const std::vector<Diagnostic>& d) {
    for (const auto& x0 : d) {
        const Diagnostic x = attributed(x0);
        jot_io::println("    ! {:<26} {:<14} {}", x.code, x.where, x.message);
        if (const std::string at = diag_location_text(x); !at.empty()) jot_io::println("      at {}", at);  // Phase 4.7C
    }
}

void print_certificate(const Pipeline& P) {
    const auto& c = P.cert;
    jot_io::println("");
    jot_io::println("Verification Certificate");
    jot_io::println("  unit           {}", P.kernel.unit_name);
    jot_io::println("  abi            {}", abi::abi_name(P.kernel.abi));
    jot_io::println("  sha256_code    {}", to_hex(c.sha256_code));
    jot_io::println("  sha256_ir      {}  (IR Merkle root)", to_hex(c.sha256_ir));
    jot_io::println("  code_size      {} bytes", c.code_size);
    jot_io::println("  inst_count     {}", c.inst_count);
    jot_io::println("  cert_digest    {}", to_hex(c.cert_digest));
    if (c.rt.wcet_budget != 0 && c.wcet_upper_cycles != 0) {
        jot_io::println("  wcet_upper     {} of {} cycles declared", c.wcet_upper_cycles, c.rt.wcet_budget);
    }
    jot_io::println("  verdict        {}", P.ok() ? "VERIFIED" : "REJECTED");
    if (!c.diagnostics.empty()) print_diagnostics(c.diagnostics);
}

void print_provenance(const Pipeline& P) {
    jot_io::println("");
    jot_io::println("Silicon Provenance Map  (pc | bytes | TCB decode | encoder asm)   -- L2 wave op  <=  L0 axiom");
    std::string last_ctx;
    const auto& code = P.kernel.code;
    for (const auto& e : P.kernel.provenance) {
        const std::string ctx = e.layer2_op + "\x1f" + e.layer0_axiom;
        if (ctx != last_ctx) {
            jot_io::println("  -- L2: {}", e.layer2_op);
            jot_io::println("     L0: {}", e.layer0_axiom);
            last_ctx = ctx;
        }
        const DecodedInst* it = listing_at(P.cert.listing, e.pc_offset);
        const size_t len = it != nullptr ? it->length : 1;
        const std::string mn = it != nullptr ? it->mnemonic : "?";
        jot_io::println("  0x{:04x}  {:<30} {:<14} {}", e.pc_offset,
                     hex_bytes(std::span<const uint8_t>(code.data() + e.pc_offset, len), 10), mn, e.asm_desc);
    }
}

// =====================================================================================
// Minimal JSON emitter (strict RFC 8259 output; non-finite numbers become null)
// =====================================================================================
std::string jstr(std::string_view v) {
    std::string s = "\"";
    for (char c : v) {
        switch (c) {
            case '"': s += "\\\""; break;
            case '\\': s += "\\\\"; break;
            case '\n': s += "\\n"; break;
            case '\r': s += "\\r"; break;
            case '\t': s += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) s += std::format("\\u{:04x}", unsigned(static_cast<unsigned char>(c)));
                else s += c;
        }
    }
    return s + "\"";
}
std::string jnum(double v) { return std::isfinite(v) ? std::format("{}", v) : std::string("null"); }
std::string jnum(uint64_t v) { return std::format("{}", v); }
std::string jnum(int v) { return std::format("{}", v); }
std::string jbool(bool v) { return v ? "true" : "false"; }

struct JObj {
    std::string s = "{";
    JObj& add(std::string_view k, const std::string& v) {
        if (s.size() > 1) s += ',';
        s += jstr(k);
        s += ':';
        s += v;
        return *this;
    }
    std::string str() const { return s + "}"; }
};
struct JArr {
    std::string s = "[";
    JArr& add(const std::string& v) {
        if (s.size() > 1) s += ',';
        s += v;
        return *this;
    }
    std::string str() const { return s + "]"; }
};

std::string diagnostics_json(const std::vector<Diagnostic>& d) {
    JArr a;
    for (const auto& x0 : d) {
        const Diagnostic x = attributed(x0);  // Phase 4.7C: structured {file, line, fn, pc} (null when unknown)
        a.add(JObj()
                  .add("code", jstr(x.code))
                  .add("where", jstr(x.where))
                  .add("message", jstr(x.message))
                  .add("file", x.line != 0 ? jstr(x.file) : std::string("null"))
                  .add("line", x.line != 0 ? jnum(uint64_t(x.line)) : std::string("null"))
                  .add("fn", x.fn.empty() ? std::string("null") : jstr(x.fn))
                  .add("pc", x.pc >= 0 ? jnum(uint64_t(x.pc)) : std::string("null"))
                  .str());
    }
    return a.str();
}

std::string loops_json(const CompiledKernel& k) {
    JArr a;
    if (k.loops.empty()) {
        a.add(JObj().add("name", jstr("hot")).add("offset", jnum(uint64_t(k.hot_loop_offset))).add("bytes", jnum(uint64_t(k.hot_loop_bytes))).str());
    }
    for (const auto& l : k.loops) {
        a.add(JObj().add("name", jstr(l.name)).add("offset", jnum(uint64_t(l.offset))).add("bytes", jnum(uint64_t(l.bytes))).str());
    }
    return a.str();
}

std::string tier_json(const TierReport& t) {
    JArr proofs;
    for (const auto& p : t.proofs) proofs.add(jstr(p));
    return JObj()
        .add("name", jstr(t.name))
        .add("verdict", jstr(t.pass ? "VERIFIED" : "REJECTED"))
        .add("elapsed_us", jnum(t.elapsed_us))
        .add("obligations", jnum(t.obligations))
        .add("summary", jstr(t.summary))
        .add("proofs", proofs.str())
        .add("diagnostics", diagnostics_json(t.diagnostics))
        .str();
}

std::string hybrid_json(const HybridVerifyReport& h) {
    return JObj()
        .add("schema", jstr(kHybridVerifierSchema))
        .add("tier1", tier_json(h.tier1))
        .add("tier2", tier_json(h.tier2))
        .add("tier3", tier_json(h.tier3))
        .add("elapsed_us", jnum(h.elapsed_us))
        .add("verdict", jstr(h.verdict()))
        .str();
}

// Result of the hybrid verifier for one unit, possibly served by the proof cache.
struct HybridRun {
    HybridVerifyReport rep;
    bool cache_enabled = false;
    bool hit = false;
    bool stored = false;
    bool corrupt_evicted = false;  // a cached entry failed the zero-trust re-check and was evicted
    uint64_t evictions = 0;
    Digest key{};
    uint64_t entry_bytes = 0;
    uint64_t cache_bytes = 0;
    uint64_t cache_entries = 0;
    std::string cache_dir;
};

struct CacheOptions {
    bool enabled = true;
    std::filesystem::path dir = std::filesystem::path(kProofCacheDefaultDir);
    uint64_t max_bytes = kProofCacheDefaultMaxBytes;
};

HybridRun run_hybrid(const Pipeline& P, const CacheOptions& opt) {
    HybridRun h;
    h.key = ProofCache::cache_key(P.merkle);
    if (!opt.enabled || !P.ok()) {
        h.rep = verify_hybrid(P.ir, P.kernel.code, P.cert);
        return h;
    }
    ProofCache cache(opt.dir, opt.max_bytes);
    h.cache_enabled = true;
    h.cache_dir = cache.dir().string();
    auto e = cache.get(h.key, P.merkle);
    h.corrupt_evicted = cache.stats().corrupt_evictions > 0;
    // Frame-mode binding: the cache re-derives its certificate under the frame policy the blob
    // itself claims. Re-certify the cached bytes against THIS IR (certify_unit: IR contract incl.
    // abi.spill_frame, register / mutability binding) so a spill-frame blob can never stand in for
    // a leaf IR unit (or vice versa), even if every digest inside the blob is self-consistent.
    const bool cert_bound = e && [&] {
        const VerificationCertificate fresh = certify_unit(P.ir, e->code, P.fn_spans);
        return fresh.verified && fresh.cert_digest == e->cert.cert_digest;
    }();
    if (e && cert_bound && e->code == P.kernel.code && e->cert.cert_digest == P.cert.cert_digest) {
        h.hit = true;
        h.rep = std::move(e->hybrid);
    } else {
        h.rep = verify_hybrid(P.ir, P.kernel.code, P.cert);
        if (h.rep.verified) {
            CacheEntry ce;
            ce.ir_root = P.merkle;
            ce.unit_name = P.kernel.unit_name;
            ce.template_name = P.kernel.template_name;
            ce.abi = uint32_t(P.kernel.abi);
            ce.code = P.kernel.code;
            ce.cert = P.cert;
            ce.hybrid = h.rep;
            for (const auto& pe : P.kernel.provenance) ce.provenance.push_back({pe.pc_offset, pe.layer2_op, pe.layer0_axiom, pe.asm_desc});
            h.stored = cache.put(std::move(ce));
        }
    }
    for (const auto& r : cache.records()) {
        if (r.key == h.key) h.entry_bytes = r.blob_size;
    }
    h.evictions = cache.stats().evictions;
    h.cache_bytes = cache.total_bytes();
    h.cache_entries = cache.size();
    return h;
}

std::string cache_json(const HybridRun& h) {
    return JObj()
        .add("enabled", jbool(h.cache_enabled))
        .add("hit", jbool(h.hit))
        .add("key", jstr(to_hex(h.key)))
        .add("bytes", jnum(h.entry_bytes))
        .add("stored", jbool(h.hit || h.stored))
        .add("corrupt_evicted", jbool(h.corrupt_evicted))
        .add("evictions", jnum(h.evictions))
        .add("dir", h.cache_enabled ? jstr(h.cache_dir) : std::string("null"))
        .add("total_bytes", jnum(h.cache_bytes))
        .add("entries", jnum(h.cache_entries))
        .str();
}

std::string pipeline_json(const Pipeline& P, const HybridRun* H = nullptr) {
    std::vector<Diagnostic> diags = P.irc.diagnostics;
    if (P.irc.ok) diags.insert(diags.end(), P.cert.diagnostics.begin(), P.cert.diagnostics.end());
    JObj o;
    o.add("schema", jstr("jot.verify/1"))
        .add("unit", jstr(P.kernel.unit_name))
        .add("file", jstr(P.path))
        .add("template", jstr(P.kernel.template_name))
        .add("abi", jstr(abi::abi_name(P.kernel.abi)))
        .add("source_canonical", jbool(P.source_canonical))
        .add("bijective_round_trip", jbool(true))  // run_pipeline fails hard otherwise
        .add("jotb_bytes", jnum(uint64_t(P.jotb.size())))
        .add("ir_merkle_root", jstr(to_hex(P.merkle)))
        .add("tcb_ir", jstr(P.irc.ok ? "VERIFIED" : "REJECTED"))
        .add("sha256_code", jstr(to_hex(P.cert.sha256_code)))
        .add("cert_digest", jstr(to_hex(P.cert.cert_digest)))
        .add("code_size", jnum(P.cert.code_size))
        .add("inst_count", jnum(P.cert.inst_count))
        .add("hot_loop_offset", jnum(uint64_t(P.kernel.hot_loop_offset)))
        .add("hot_loop_bytes", jnum(uint64_t(P.kernel.hot_loop_bytes)))
        .add("hot_loop_aligned_64", jbool(P.kernel.hot_loop_offset % 64 == 0))
        .add("loops", loops_json(P.kernel))
        .add("regime_plan", P.kernel.regime_plan.empty() ? std::string("null") : jstr(P.kernel.regime_plan))
        .add("tcb_x64", jstr(P.cert.verified ? "VERIFIED" : "REJECTED"))
        .add("provenance_count", jnum(uint64_t(P.kernel.provenance.size())))
        .add("provenance_matches_tcb", jbool(P.provenance_ok))
        .add("mnemonic_agreement", jnum(uint64_t(P.mnemonic_agree)))
        .add("diagnostics_count", jnum(uint64_t(diags.size())))
        .add("diagnostics", diagnostics_json(diags));
    if (P.cert.rt.any()) {  // Phase 4.1A (absent for every other unit)
        o.add("realtime", JObj()
                              .add("zero_alloc", jbool(P.cert.rt.zero_alloc))
                              .add("wcet_budget_cycles", P.cert.rt.wcet_budget ? jnum(P.cert.rt.wcet_budget) : std::string("null"))
                              .add("wcet_upper_cycles", P.cert.wcet_upper_cycles ? jnum(P.cert.wcet_upper_cycles) : std::string("null"))
                              .str());
    }
    if (H) o.add("hybrid_verify", hybrid_json(H->rep)).add("cache", cache_json(*H));
    o.add("verdict", jstr(P.ok() && (!H || H->rep.verified) ? "VERIFIED" : "REJECTED"));
    return o.str();
}

void print_tier(std::string_view tag, const TierReport& t, bool cached) {
    jot_io::println("  {:<14} {}  {}  ({:.1f} us{})", tag, t.pass ? "VERIFIED" : "REJECTED", t.summary, t.elapsed_us,
                 cached ? ", cached proof" : "");
    for (const auto& p : t.proofs) jot_io::println("      - {}", p);
    if (!t.diagnostics.empty()) print_diagnostics(t.diagnostics);
}

// =====================================================================================
// Phase 4.2: PTX verification (`jot verify <unit> [--arch ptx]`)
// =====================================================================================
// Front end shared by verify / bench: parse (+ @import) -> canonical -> .jots/.jotb bijection -> Merkle root.
struct PtxFrontEnd {
    UnitIR ir;
    bool source_canonical = false;
    size_t jotb_bytes = 0;
    Digest merkle{};
    std::vector<std::string> steps;
};

std::expected<PtxFrontEnd, std::string> ptx_front_end(const std::filesystem::path& path) {
    PtxFrontEnd F;
    if (!sha256_self_test()) return std::unexpected(std::string("SHA-256 known-answer self-test FAILED"));
    F.steps.push_back("[sha256]      FIPS 180-4 known-answer self-test: OK");
    auto src = read_file(path);
    if (!src) return std::unexpected(src.error());
    auto ir = parse_jots(*src);
    if (!ir) {
        note_parse_error(ir.error(), path);
        return std::unexpected(std::format("parse error: {}", ir.error().str()));
    }
    std::string lf = *src;
    std::erase(lf, '\r');
    F.source_canonical = lf == format_jots(*ir);
    auto merged = resolve_imports(std::move(*ir), path);
    if (!merged) {
        note_parse_error(merged.error(), path);
        return std::unexpected(std::format("import error: {}", merged.error().str()));
    }
    F.ir = std::move(*merged);
    F.steps.push_back(std::format("[parse]       OK  unit={}  directives={}  statements={}", F.ir.find("unit") ? F.ir.find("unit")->header : "?",
                                  F.ir.directives.size(), F.ir.statement_count()));
    const std::string canonical = format_jots(F.ir);
    auto reparsed = parse_jots(canonical);
    if (!reparsed || *reparsed != F.ir) return std::unexpected(std::string("canonical text does not re-parse to the same IR"));
    const std::vector<uint8_t> jotb = serialize_jotb(F.ir);
    auto back = deserialize_jotb(jotb);
    if (!back) return std::unexpected(std::format(".jotb decode failed: {}", back.error()));
    if (*back != F.ir || serialize_jotb(*back) != jotb || format_jots(*back) != canonical) return std::unexpected(std::string(".jotb round trip is not identical"));
    F.merkle = merkle_root(F.ir);
    if (merkle_root(*back) != F.merkle) return std::unexpected(std::string("Merkle root differs after round trip"));
    F.jotb_bytes = jotb.size();
    F.steps.push_back(std::format("[canonical]   source is byte-canonical .jots: {}", F.source_canonical ? "yes" : "NO (normalized)"));
    F.steps.push_back(std::format("[bijection]   .jots -> UnitIR -> .jotb ({} B) -> UnitIR -> .jots : IDENTICAL", F.jotb_bytes));
    F.steps.push_back(std::format("[merkle]      root = {}", to_hex(F.merkle)));
    return F;
}

std::string ptx_cert_line(const PtxCertificate& c) {
    return std::format("{} {}  insts={} shared_B={} regs={} bank_way={} barrier_uniform={} cert_digest={}", kPtxCertSchema, c.verified ? "VERIFIED" : "REJECTED",
                       c.inst_count, c.shared_bytes, c.reg_count, c.worst_bank_conflict_way, c.barrier_uniform ? "PASS" : "FAIL", to_hex(c.cert_digest));
}

// Phase 4.7 review: the findings of a pipeline that stopped before its certificate (run_pipeline's error): the verify_ir
// diagnostics of the unit (an ir.elem_bounds finding also stops the lowering), then the lowering error itself as `compile`.
std::vector<Diagnostic> pipeline_failure_diagnostics(const UnitIR& ir, const std::string& error) {
    std::vector<Diagnostic> out = verify_ir(ir).diagnostics;
    if (constexpr std::string_view kEncoder = "encoder: "; error.starts_with(kEncoder)) {
        out.push_back(Diagnostic{"compile", "encoder", error.substr(kEncoder.size())});
    }
    return out;
}

int cmd_verify_ptx(const std::filesystem::path& path, bool json, bool explicit_arch) {
    auto reject = [&](const std::string& why, const std::vector<Diagnostic>& diags = {}) {
        if (json) {
            jot_io::println("{}", JObj()
                                      .add("schema", jstr("jot.verify.ptx/1"))
                                      .add("file", jstr(path.string()))
                                      .add("verdict", jstr("REJECTED"))
                                      .add("error", jstr(why))
                                      .add("diagnostics", diagnostics_json(diags))  // Phase 4.7 review: + {file, line, fn, pc}
                                      .str());
        } else {
            for (const Diagnostic& d0 : diags) {
                const Diagnostic d = attributed(d0);
                jot_io::println("  [diag]        {} {}: {}", d.code, d.where, d.message);
                if (const std::string at = diag_location_text(d); !at.empty()) jot_io::println("                at {}", at);
            }
            jot_io::println("  REJECTED: {}", why);
            jot_io::println("");
            jot_io::println("RESULT: REJECTED  ({})", path.string());
        }
        return 2;
    };
    if (!json) jot_io::println("jot verify {}  --arch ptx{}", path.string(), explicit_arch ? "" : "  (GPU-native unit: gpu.block in @topology)");
    auto F = ptx_front_end(path);
    if (!F) return reject(F.error());
    const DiagAttribution attr(F->ir, path);  // Phase 4.7C
    if (!json) {
        for (const auto& st : F->steps) jot_io::println("  {}", st);
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Diagnostic> refused;  // the findings of a certificate JOT-PTX-CERT/1 refused
    auto b = compile_ptx_unit(F->ir, {}, &refused);
    const double compile_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (!b) return reject(b.error(), refused);
    const PtxCertificate& c = b->cert;
    // the independent TCB, re-run on the exact bytes under the contract re-derived from the IR
    const PtxCertificate again = verify_ptx_kernel(F->ir, b->ptx);
    const bool reverified = again.verified && again.cert_digest == c.cert_digest && ptx_certificate_binds(c, b->ptx) && ptx_certificate_intact(c);
    if (!reverified) return reject("independent re-verification of the emitted PTX did not reproduce the certificate");
    // deterministic emulator smoke: empty, 1-element and 37-element launches; the 37 run twice (bit-identical outputs)
    std::vector<PtxSmokeRun> smoke;
    for (uint64_t v : {uint64_t(0), uint64_t(1), uint64_t(37), uint64_t(37)}) smoke.push_back(ptx_emulator_smoke(*b, F->ir, v));
    bool emu_ok = true;
    for (const PtxSmokeRun& r : smoke) emu_ok &= r.ok();
    const bool deterministic = smoke[2].checksum == smoke[3].checksum && smoke[2].emu.steps == smoke[3].emu.steps;
    emu_ok &= deterministic;
    const bool ok = c.verified && emu_ok;
    if (json) {
        JArr runs;
        for (size_t i = 0; i + 1 < smoke.size(); ++i) {
            const PtxSmokeRun& r = smoke[i];
            runs.add(JObj()
                         .add("u64_params", jnum(r.scalar))
                         .add("grid", std::format("[{},{},{}]", r.launch.grid_dim[0], r.launch.grid_dim[1], r.launch.grid_dim[2]))
                         .add("code", jstr(r.error.empty() ? r.emu.code : std::string("error")))
                         .add("message", jstr(r.error.empty() ? r.emu.message : r.error))
                         .add("steps", jnum(r.emu.steps))
                         .add("barriers", jnum(r.emu.barriers))
                         .add("shuffles", jnum(r.emu.shuffles))
                         .add("checksum", jstr(std::format("{:016x}", r.checksum)))
                         .str());
        }
        jot_io::println("{}", JObj()
                                  .add("schema", jstr("jot.verify.ptx/1"))
                                  .add("file", jstr(path.string()))
                                  .add("unit", jstr(b->unit))
                                  .add("lowering", jstr(b->gpu_native ? "gpu-native" : "cross-isa-1d"))
                                  .add("target", jstr(c.target_sm))
                                  .add("ptx_version", jstr(c.ptx_version))
                                  .add("block", std::format("[{},{},{}]", c.block_dim[0], c.block_dim[1], c.block_dim[2]))
                                  .add("ir_root", jstr(to_hex(F->merkle)))
                                  .add("source_canonical", jbool(F->source_canonical))
                                  .add("jotb_bytes", jnum(uint64_t(F->jotb_bytes)))
                                  .add("cert_schema", jstr(kPtxCertSchema))
                                  .add("cert_verified", jbool(c.verified))
                                  .add("insts", jnum(c.inst_count))
                                  .add("shared_B", jnum(c.shared_bytes))
                                  .add("regs", jnum(uint64_t(c.reg_count)))
                                  .add("bank_way", jnum(uint64_t(c.worst_bank_conflict_way)))
                                  .add("barrier_uniform", jstr(c.barrier_uniform ? "PASS" : "FAIL"))
                                  .add("barriers", jnum(uint64_t(c.barrier_count)))
                                  .add("shfl", jnum(uint64_t(c.shfl_count)))
                                  .add("wcet_upper_cycles", c.wcet_bounded ? jnum(c.wcet_upper_cycles) : std::string("null"))
                                  .add("wcet_budget_cycles", jnum(c.wcet_budget_cycles))
                                  .add("sha256_ptx", jstr(to_hex(c.sha256_ptx)))
                                  .add("cert_digest", jstr(to_hex(c.cert_digest)))
                                  .add("compile_us", jnum(compile_us))
                                  .add("emulator", runs.str())
                                  .add("emulator_deterministic", jbool(deterministic))
                                  .add("diagnostics", diagnostics_json(c.diagnostics))  // Phase 4.7C: + {file, line, fn, pc}
                                  .add("verdict", jstr(ok ? "VERIFIED" : "REJECTED"))
                                  .str());
        return ok ? 0 : 2;
    }
    jot_io::println("  [compile]     {} -> PTX {} {} ({} lines, {:.0f} us): {}", b->gpu_native ? "gpu-native @wave" : "cross-ISA 1D", c.ptx_version, c.target_sm,
                    std::count(b->ptx.begin(), b->ptx.end(), '\n'), compile_us, b->lowering);
    jot_io::println("  [launch]      block {}x{}x{}  grid ({}, {}, {})", c.block_dim[0], c.block_dim[1], c.block_dim[2], b->grid[0].text,
                    b->grid[1].text.empty() ? "1" : b->grid[1].text, b->grid[2].text.empty() ? "1" : b->grid[2].text);
    jot_io::println("  [tcb]         barriers={} (uniform: {}) shfl={} branches={} (thread-varying {}) shared accesses={} wcet={}{}", c.barrier_count,
                    c.barrier_uniform ? "PASS" : "FAIL", c.shfl_count, c.branch_count, c.varying_branch_count, c.shared_access_count,
                    c.wcet_bounded ? std::format("{} cycles/thread", c.wcet_upper_cycles) : std::string("unbounded"),
                    c.wcet_budget_cycles ? std::format(" <= budget {}", c.wcet_budget_cycles) : std::string());
    for (const PtxSharedInfo& x : c.shared) {
        jot_io::println("  [shared]      {:<10} {}[{}]  bytes [{}, {})", x.name, x.type, x.count, x.offset, x.offset + x.bytes);
    }
    jot_io::println("  [re-verify]   independent verify_ptx_kernel(IR contract, PTX bytes): identical cert_digest, sha256_ptx bound");
    for (size_t i = 0; i + 1 < smoke.size(); ++i) {
        const PtxSmokeRun& r = smoke[i];
        jot_io::println("  [emulator]    u64 params={:<3} grid {}x{}x{}  {}  steps={} barriers={} shuffles={} out={:016x}", r.scalar, r.launch.grid_dim[0],
                        r.launch.grid_dim[1], r.launch.grid_dim[2], r.error.empty() ? r.emu.code : "error: " + r.error, r.emu.steps, r.emu.barriers, r.emu.shuffles,
                        r.checksum);
        if (r.error.empty() && !r.emu.ok) jot_io::println("                {}", r.emu.message);
    }
    jot_io::println("  [emulator]    deterministic re-run: {}", deterministic ? "bit-identical" : "DIFFERS");
    if (!c.diagnostics.empty()) print_diagnostics(c.diagnostics);  // Phase 4.7C
    jot_io::println("");
    jot_io::println("{}", ptx_cert_line(c));
    jot_io::println("");
    jot_io::println("RESULT: {}  ({})", ok ? "VERIFIED" : "REJECTED", b->unit);
    return ok ? 0 : 2;
}

std::string arm64_cert_schema(const Arm64Certificate& c) { return c.extended ? "JOT-ARM64-CERT/2" : "JOT-ARM64-CERT/1"; }

// Phase 4.2.5: jot verify <unit> --arch arm64 -- verify_ir, the ARM64 compiler (untrusted), then the ARM64 Minimal TCB
// (JOT-ARM64-CERT/1 leaf, /2 frame / call graph / real-time contract) re-run twice on the exact bytes. A unit with an
// @rt contract carries its zero_alloc capability gate and the static WCET bound of the machine code in the certificate.
int cmd_verify_arm64(const std::filesystem::path& path, bool json) {
    auto first_diag = [](const std::vector<Diagnostic>& d) {
        return d.empty() ? std::string("no diagnostic") : std::format("{} {}: {}", d.front().code, d.front().where, d.front().message);
    };
    auto reject = [&](const std::string& why, const std::vector<Diagnostic>& diags = {}) {
        if (json) {
            jot_io::println("{}", JObj()
                                      .add("schema", jstr("jot.verify.arm64/1"))
                                      .add("file", jstr(path.string()))
                                      .add("verdict", jstr("REJECTED"))
                                      .add("error", jstr(why))
                                      .add("diagnostics", diagnostics_json(diags))  // Phase 4.7C: + {file, line, fn, pc}
                                      .str());
        } else {
            for (const Diagnostic& d0 : diags) {
                const Diagnostic d = attributed(d0);
                jot_io::println("  [diag]        {} {}: {}", d.code, d.where, d.message);
                if (const std::string at = diag_location_text(d); !at.empty()) jot_io::println("                at {}", at);
            }
            jot_io::println("  REJECTED: {}", why);
            jot_io::println("");
            jot_io::println("RESULT: REJECTED  ({})", path.string());
        }
        return 2;
    };
    if (!json) jot_io::println("jot verify {}  --arch arm64", path.string());
    auto ir = load_jots_with_imports(path);
    if (!ir) {
        note_parse_error(ir.error(), path);
        return reject(std::format("parse error: {}", ir.error().str()));
    }
    if (is_gpu_native_unit(*ir)) return reject("a gpu.block(...) unit has no CPU lowering: verify it with --arch ptx");
    const DiagAttribution attr(*ir, path);  // Phase 4.7C
    const IrCheckResult irc = verify_ir(*ir);
    if (!irc.ok) note_ir_diagnostics(*ir, irc.diagnostics, path);
    if (!irc.ok) return reject("verify_ir rejected the IR: " + first_diag(irc.diagnostics), irc.diagnostics);
    if (!json) jot_io::println("  [verify_ir]   VERIFIED  unit '{}'", irc.contract.unit);
    const auto t0 = std::chrono::steady_clock::now();
    auto u = compile_arm64_unit(*ir);
    const double compile_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (!u) return reject(u.error());
    const Digest root = merkle_root(*ir);
    const Arm64Certificate c = verify_arm64_unit(*u, root);
    // the independent TCB, re-run under the policy re-derived from the IR alone
    Arm64VerifyPolicy pol = u->policy;
    pol.rt = arm64_rt_policy(*ir, u->params);
    const Arm64Certificate again = verify_arm64_machine_code(u->code, root, pol);
    const bool ok = c.verified && c.diagnostics.empty() && again.verified && again.cert_digest == c.cert_digest;
    if (!ok) return reject(std::format("ARM64 Minimal TCB rejected the machine code: {}", first_diag(c.diagnostics)), c.diagnostics);
    const bool has_wcet = c.rt.wcet_budget != 0;
    if (json) {
        jot_io::println("{}", JObj()
                                  .add("schema", jstr("jot.verify.arm64/1"))
                                  .add("file", jstr(path.string()))
                                  .add("unit", jstr(irc.contract.unit))
                                  .add("lowering", jstr(u->lowering))
                                  .add("cert_schema", jstr(arm64_cert_schema(c)))
                                  .add("cert_verified", jbool(c.verified))
                                  .add("code_bytes", jnum(uint64_t(u->code.size())))
                                  .add("insts", jnum(uint64_t(c.inst_count)))
                                  .add("functions", jnum(uint64_t(c.fn_count)))
                                  .add("frame_bytes", jnum(uint64_t(c.frame_bytes)))
                                  .add("zero_alloc", jbool(c.rt.zero_alloc))
                                  .add("granted_caps", jstr(cap_mask_text(c.rt.granted_caps)))
                                  .add("wcet_upper_cycles", has_wcet ? jnum(c.wcet_upper_cycles) : std::string("null"))
                                  .add("wcet_budget_cycles", jnum(c.rt.wcet_budget))
                                  .add("ir_root", jstr(to_hex(root)))
                                  .add("sha256_code", jstr(to_hex(c.sha256_code)))
                                  .add("cert_digest", jstr(to_hex(c.cert_digest)))
                                  .add("compile_us", jnum(compile_us))
                                  .add("verdict", jstr("VERIFIED"))
                                  .str());
        return 0;
    }
    jot_io::println("  [compile]     arm64 {} ({} B, {:.0f} us)", u->lowering, u->code.size(), compile_us);
    jot_io::println("  [tcb]         {} VERIFIED  insts={} functions={} frame={} B", arm64_cert_schema(c), c.inst_count, c.fn_count, c.frame_bytes);
    if (c.rt.zero_alloc) jot_io::println("  [tcb.rt]      zero_alloc: PASS  (capabilities {}; no allocator, no syscall)", cap_mask_text(c.rt.granted_caps));
    if (has_wcet) jot_io::println("  [tcb.wcet]    wcet_upper={} / {} cycles (PASS)", c.wcet_upper_cycles, c.rt.wcet_budget);
    jot_io::println("  [re-verify]   independent verify_arm64_machine_code(IR policy, code bytes): identical cert_digest");
    jot_io::println("  [sha256]      code = {}", to_hex(c.sha256_code));
    jot_io::println("  [cert]        {}", to_hex(c.cert_digest));
    jot_io::println("");
    jot_io::println("RESULT: VERIFIED  ({})", irc.contract.unit);
    return 0;
}

int cmd_verify(const std::filesystem::path& path, bool json, const CacheOptions& copt, std::string_view arch = {}) {
    if (arch == "ptx") return cmd_verify_ptx(path, json, true);
    if (arch == "arm64") return cmd_verify_arm64(path, json);
    if (arch.empty()) {
        // Phase 4.2: a GPU-native unit (gpu.block in @topology) has no CPU lowering: verify its PTX
        if (auto ir = load_jots_with_imports(path); ir && is_gpu_native_unit(*ir)) return cmd_verify_ptx(path, json, false);
    }
    if (json) {
        auto P = run_pipeline(path);
        if (!P) {
            JObj o;
            o.add("schema", jstr("jot.verify/1")).add("file", jstr(path.string())).add("verdict", jstr("REJECTED")).add("error", jstr(P.error()));
            // Phase 4.7 review: a unit that stops before a certificate still gets structured {file, line, fn, pc} diagnostics
            if (auto ir = load_jots_with_imports(path)) {
                const DiagAttribution attr(*ir, path);
                o.add("diagnostics", diagnostics_json(pipeline_failure_diagnostics(*ir, P.error())));
            }
            jot_io::println("{}", o.str());
            return 2;
        }
        const HybridRun H = run_hybrid(*P, copt);
        const DiagAttribution attr(P->ir, path, &P->kernel, &P->fn_spans);  // Phase 4.7C
        jot_io::println("{}", pipeline_json(*P, &H));
        return P->ok() && H.rep.verified ? 0 : 2;
    }
    jot_io::println("jot verify {}", path.string());
    auto P = run_pipeline(path);
    if (!P) {
        jot_io::println("  REJECTED: {}", P.error());
        return 2;
    }
    const DiagAttribution attr(P->ir, path, &P->kernel, &P->fn_spans);  // Phase 4.7C
    for (const auto& s : P->steps) jot_io::println("  {}", s);
    if (!P->kernel.regime_plan.empty()) jot_io::println("  [regime]      {}", P->kernel.regime_plan);
    for (const auto& l : P->kernel.loops) {
        jot_io::println("  [loop]        {:<22} @0x{:04x} ({} B, 64B-aligned: {})", l.name, l.offset, l.bytes,
                     l.offset % 64 == 0 ? "yes" : "no");
    }
    if (!P->irc.ok) print_diagnostics(P->irc.diagnostics);
    print_certificate(*P);
    print_provenance(*P);
    jot_io::println("");
    jot_io::println("Hybrid Verification  ({})", kHybridVerifierSchema);
    const HybridRun H = run_hybrid(*P, copt);
    print_tier("[tier1.algebra]", H.rep.tier1, H.hit);
    print_tier("[tier2.smt]", H.rep.tier2, H.hit);
    print_tier("[tier3.loop]", H.rep.tier3, H.hit);
    jot_io::println("  {:<14} {}  tiers 1/2/3 in {:.1f} us", "[hybrid]", H.rep.verdict(), H.rep.elapsed_us);
    if (!H.cache_enabled) {
        jot_io::println("  {:<14} DISABLED{}", "[cache]", P->ok() ? "  (--no-cache)" : "  (TCB rejected the unit)");
    } else {
        jot_io::println("  {:<14} {}  key={}  entry={} B  {}  ({} entries, {} B in {})", "[cache]", H.hit ? "HIT" : "MISS",
                     to_hex(H.key).substr(0, 16), H.entry_bytes,
                     H.hit ? "zero-trust re-check OK (blob HMAC-SHA256, sha256(code), TCB re-run, certify_unit IR re-bind, cert digest)"
                           : std::format("{}{}{}", H.corrupt_evicted ? "corrupt entry evicted, re-verified, " : "",
                                         H.stored ? "stored" : (H.rep.verified ? "not stored (quota)" : "not stored (REJECTED)"),
                                         H.evictions ? std::format(", {} LRU eviction(s)", H.evictions) : ""),
                     H.cache_entries, H.cache_bytes, H.cache_dir);
    }
    const bool ok = P->ok() && H.rep.verified;
    jot_io::println("");
    jot_io::println("RESULT: {}  ({})", ok ? "VERIFIED" : "REJECTED", P->kernel.unit_name);
    return ok ? 0 : 2;
}

// =====================================================================================
// Phase 4.5 §1.2: jot verify <file.jots> --only <name> -- focused single-function verification
// =====================================================================================
// The same front end and verify_ir over the whole unit, the same compiler and Minimal TCB (JOT-CERT/6) over the target and its
// callees (Phase 4.6R: neither its callers nor the entry; the entry's own totals need `jot verify <file>`), then the facts of ONE span:
// its instructions, frame, local.buf area, proof.stack_bound / call-graph bound, measured worst-case stack, static WCET and
// the diagnostics that belong to it. The 3-tier hybrid verifier (JOT-HYBRID/8) is not run (`jot verify <file>` runs it).
namespace only {
struct Target {
    size_t span = 0;          // FunctionSpan index (0: the entry unit)
    std::string name;         // the matched function name
    std::string match;        // "exact" | "prefix"
};

// The @fn names of a unit in directive order (== FunctionSpan order 1..n).
inline std::vector<std::string> fn_names(const UnitIR& ir) {
    std::vector<std::string> v;
    for (const Directive& d : ir.directives) {
        if (d.name == "fn") v.push_back(tcb_detail::fn_directive_name(d));
    }
    return v;
}

// exact match (the entry: "entry" or the unit name; then an @fn name), else the unique prefix match
inline std::expected<Target, std::string> resolve(const std::string& unit, const std::vector<std::string>& fns, const std::string& want) {
    if (want.empty()) return std::unexpected(std::string("--only needs a function name"));
    if (want == "entry" || want == unit) return Target{0, unit, "exact"};
    for (size_t i = 0; i < fns.size(); ++i) {
        if (fns[i] == want) return Target{i + 1, fns[i], "exact"};
    }
    std::vector<Target> hits;
    if (unit.starts_with(want)) hits.push_back(Target{0, unit, "prefix"});
    for (size_t i = 0; i < fns.size(); ++i) {
        if (fns[i].starts_with(want)) hits.push_back(Target{i + 1, fns[i], "prefix"});
    }
    if (hits.size() == 1) return hits.front();
    if (hits.empty()) {
        std::string known = "entry, " + unit;
        for (const std::string& f : fns) known += ", " + f;
        return std::unexpected(std::format("no function '{}' in unit '{}' (functions: {})", want, unit, known));
    }
    std::string c;
    for (const Target& t : hits) c += (c.empty() ? "" : ", ") + t.name;
    return std::unexpected(std::format("'{}' is ambiguous in unit '{}': {} candidates ({})", want, unit, hits.size(), c));
}

// Static WCET of one span (the Minimal TCB's own WcetAnalyzer over its own decode; a call costs 2 + wcet(callee), the gate
// 120). The entry uses the certificate's argument facts; a helper knows nothing about its arguments (as in certify_unit).
inline std::optional<uint64_t> span_wcet(std::span<const uint8_t> code, const VerificationCertificate& cert, size_t si) {
    const std::vector<FunctionSpan>& S = cert.fn_spans;
    if (S.empty()) return cert.wcet_upper_cycles ? std::optional<uint64_t>(cert.wcet_upper_cycles) : std::nullopt;
    if (si == 0 && cert.wcet_upper_cycles != 0) return cert.wcet_upper_cycles;
    std::vector<std::optional<uint64_t>> memo(S.size());
    std::vector<uint8_t> busy(S.size(), 0);
    bool ok = true;
    const auto visit = [&](auto&& self, size_t i) -> uint64_t {
        if (memo[i]) return *memo[i];
        if (S[i].name == kCapGateSpanName) return memo[i].emplace(tcb_detail::kWcetGateCall);
        if (busy[i]) {
            ok = false;
            return 0;
        }
        busy[i] = 1;
        tcb_detail::Decoder dec(code.subspan(S[i].offset, S[i].size), S[i].has_spill_frame, S[i].offset, true);
        dec.run();
        if (dec.fatal || !dec.diags.empty()) ok = false;
        std::map<size_t, uint64_t> cost;
        for (size_t k = 0; ok && k < dec.insts.size(); ++k) {
            if (!dec.info[k].is_call) continue;
            size_t j = S.size();
            for (size_t q = 1; q < S.size(); ++q) {
                if (int64_t(S[q].offset) == dec.insts[k].target) j = q;
            }
            if (j == S.size()) {
                ok = false;
                break;
            }
            cost[k] = S[j].name == kCapGateSpanName ? tcb_detail::kWcetGateCall : tcb_detail::sat_add(2, self(self, j));
        }
        uint64_t c = 0;
        if (ok) {
            auto w = tcb_detail::WcetAnalyzer(dec.insts, dec.info, cost, i == 0 && cert.rt.any() ? &cert.rt : nullptr, S[i].name).run();
            if (!w.diagnostics.empty()) ok = false;
            c = w.cycles;
        }
        busy[i] = 0;
        return memo[i].emplace(c);
    };
    const uint64_t c = visit(visit, si);
    if (!ok || c == 0) return std::nullopt;
    return c;
}

// IR obligations of the target body (the proof.* statements it carries)
struct Obligations {
    size_t terminates = 0, affine_bounds = 0, bounds = 0, loops = 0;
    std::optional<uint32_t> stack_bound;  // @fn proof.stack_bound(B)
};
inline Obligations obligations(const UnitIR& ir, size_t span) {
    Obligations o;
    const Directive* body = nullptr;
    size_t k = 0;
    for (const Directive& d : ir.directives) {
        if (span == 0 && d.name == "wave") body = &d;
        if (d.name == "fn" && ++k == span) body = &d;
    }
    if (!body) return o;
    const auto walk = [&](const auto& self, const std::vector<Stmt>& b) -> void {
        for (const Stmt& s : b) {
            o.terminates += s.head.starts_with("proof.terminates(");
            o.affine_bounds += s.head.starts_with("proof.affine_bounds(");
            o.bounds += s.head.starts_with("proof.bounds(");
            o.loops += s.head.starts_with("wave.for ") || s.head.starts_with("wave.while");
            if (s.head.starts_with("proof.stack_bound(")) {
                if (const auto v = tcb_detail::parse_uint(std::string_view(s.head).substr(18, s.head.size() - 19))) o.stack_bound = uint32_t(*v);
            }
            self(self, s.body);
        }
    };
    walk(walk, body->body);
    return o;
}

// Does diagnostic `d` belong to span `si` of `names` (pc inside the span, or a where / message naming the function)?
inline bool belongs(const Diagnostic& d, const std::vector<FunctionSpan>& S, size_t si, const std::vector<std::string>& names) {
    if (d.where.starts_with("pc=0x")) {
        uint64_t pc = 0;
        const std::string_view hx = std::string_view(d.where).substr(5);
        const auto r = std::from_chars(hx.data(), hx.data() + hx.size(), pc, 16);
        if (r.ec == std::errc{} && r.ptr != hx.data()) {
            if (S.empty()) return si == 0;
            for (size_t i = 0; i < S.size(); ++i) {
                if (pc >= S[i].offset && pc < uint64_t(S[i].offset) + S[i].size) return i == si;
            }
            return false;
        }
    }
    const auto names_fn = [&](const std::string& n) {
        const std::string tag = "@fn " + n;
        const auto hit = [&](const std::string& t) {
            for (size_t p = t.find(tag); p != std::string::npos; p = t.find(tag, p + 1)) {
                const size_t e = p + tag.size();
                if (e == t.size() || !(std::isalnum(static_cast<unsigned char>(t[e])) || t[e] == '_')) return true;
            }
            return false;
        };
        return hit(d.where) || hit(d.message) || d.message.find("function '" + n + "'") != std::string::npos ||
               d.message.find("worker '" + n + "'") != std::string::npos;
    };
    if (si > 0) return si < names.size() && names_fn(names[si]);
    if (d.where.starts_with("@wave")) return true;
    for (size_t i = 1; i < names.size(); ++i) {
        if (names_fn(names[i])) return false;  // a helper's finding
    }
    return true;  // @wave / @axiom / @silicon / unit-level findings belong to the entry
}
// What certify_unit checks from the entry down, for a target the entry does not call here: its depth and stack one call below an
// entry, its static WCET, and that a cap.parallel_for worker reaches no gate. Everything is decoded from the certified bytes.
// `whole` is the contract of the whole unit.
inline bool closure_ok(const Pipeline& P, const IrContract& whole, size_t target) {
    const std::vector<FunctionSpan>& S = P.cert.fn_spans;
    if (target == 0 || target >= S.size() || P.cert.fn_stack_bytes.size() != S.size()) return false;
    std::vector<std::optional<uint64_t>> depth(S.size()), local(S.size());
    std::vector<uint8_t> busy(S.size(), 0);
    bool ok = true, gate = false;
    const auto visit = [&](const auto& self, size_t i) -> void {
        if (depth[i]) return;
        if (busy[i]) {
            ok = false;
            return;
        }
        busy[i] = 1;
        uint64_t d = 0, l = 0;
        gate = gate || S[i].name == kCapGateSpanName;
        for (const DecodedInst& x : P.cert.listing) {
            if (S[i].name == kCapGateSpanName || x.offset < S[i].offset || x.offset >= uint64_t(S[i].offset) + S[i].size || !x.mnemonic.starts_with("call")) continue;
            size_t j = 0;
            for (size_t q = 1; q < S.size(); ++q) {
                if (int64_t(S[q].offset) == x.target) j = q;
            }
            if (j == 0) {
                ok = false;
                break;
            }
            self(self, j);
            if (!ok) break;
            d = std::max(d, *depth[j] + 1);
            l = std::max(l, *local[j]);
        }
        depth[i] = d;
        local[i] = l + S[i].local_bytes;
        busy[i] = 0;
    };
    visit(visit, target);
    if (!ok || !whole.has_call_graph || *depth[target] + 1 > whole.call_max_depth) return false;
    uint64_t limit = std::min<uint64_t>(whole.call_max_stack_bytes, kCallGraphMaxStack);
    if (*local[target] != 0) limit = std::min<uint64_t>(limit + *local[target], kCallGraphMaxStackLocal);
    if (uint64_t(P.cert.fn_stack_bytes[target]) + 8 > limit) return false;
    if (gate && std::ranges::any_of(whole.parallel_workers, [&](const auto& w) { return w.fn_index - 1 < whole.fns.size() && whole.fns[w.fn_index - 1].name == S[target].name; })) {
        return false;
    }
    if (whole.wcet_budget != 0) {
        const auto w = span_wcet(P.kernel.code, P.cert, target);
        if (!w || *w > whole.wcet_budget) return false;
    }
    return true;
}
}  // namespace only

// Phase 4.6R: the target @fn and its transitive callees alone, behind an entry that calls none of them (stub_entry). The result
// counts only when the whole reduced unit is certified and the target stays within the limits the entry is held to (closure_ok);
// otherwise std::nullopt, and the caller compiles the real entry too, so every rejection comes from the unit as written.
std::optional<Pipeline> focused_pipeline(const Pipeline& whole, const std::filesystem::path& path, const std::string& target) {
    ModuleScope scope(whole.ir);
    if (!scope.is_fn(target)) return std::nullopt;
    auto entry = stub_entry(whole.irc.contract);
    if (!entry) return std::nullopt;
    scope.reach(target);
    Pipeline P = whole;
    P.ir = scope.module();
    P.skipped_fns = scope.skipped();
    P.focused = true;
    for (Directive& D : P.ir.directives) {
        if (D.name == "wave") D.body = std::move(*entry);
    }
    P.irc = verify_ir(P.ir);
    if (!P.irc.ok) return std::nullopt;
    const std::string notes = g_source_diag;
    auto r = finish_pipeline(std::move(P), path, scope.drops_ctx());
    if (r && r->ok()) {
        const std::vector<std::string> fns = only::fn_names(r->ir);
        const auto at = std::ranges::find(fns, target);
        if (at != fns.end() && only::closure_ok(*r, whole.irc.contract, size_t(at - fns.begin()) + 1)) return std::move(*r);
    }
    g_source_diag = notes;
    return std::nullopt;
}

int cmd_verify_only(const std::filesystem::path& path, const std::string& want, bool json) {
    const auto reject = [&](const std::string& why, const std::string& target = {}) {
        if (json) {
            jot_io::println("{}", JObj()
                                   .add("schema", jstr("jot.verify.only/1"))
                                   .add("file", jstr(path.string()))
                                   .add("target", jstr(want))
                                   .add("matched_span", target.empty() ? std::string("null") : jstr(target))
                                   .add("verdict", jstr("REJECTED"))
                                   .add("error", jstr(why))
                                   .str());
        } else {
            jot_io::println("jot verify {} --only {}", path.string(), want);
            jot_io::println("  REJECTED: {}", why);
        }
        return 2;
    };
    const auto t0 = std::chrono::steady_clock::now();
    // the target is a name of the whole module; the pipeline then drops what it does not reach
    only::Target T;
    if (auto ir = load_jots_with_imports(path)) {
        if (is_gpu_native_unit(*ir)) {
            return reject("--only verifies one x86-64 function span; a gpu.block(...) unit is verified with `jot verify <file> --arch ptx`");
        }
        if (const Directive* u = ir->find("unit")) {
            auto r = only::resolve(u->header, only::fn_names(*ir), want);
            if (!r) return reject(r.error());
            T = std::move(*r);
        }
    }
    auto P = run_pipeline(path, &T.name);
    if (!P) return reject(P.error());
    const DiagAttribution attr(P->ir, path, &P->kernel, &P->fn_spans);  // Phase 4.7C
    const std::vector<std::string> fns = only::fn_names(P->ir);
    const std::string unit = P->kernel.unit_name;
    if (T.span != 0) {  // its span in the compiled module
        const auto at = std::ranges::find(fns, T.name);
        if (at == fns.end()) return reject(std::format("no function '{}' in unit '{}'", T.name, unit));
        T.span = size_t(at - fns.begin()) + 1;
    }
    const VerificationCertificate& C = P->cert;
    std::vector<std::string> names{unit};
    names.insert(names.end(), fns.begin(), fns.end());
    // the target span (a single-function unit: the whole buffer up to the capability gate)
    FunctionSpan sp;
    if (!C.fn_spans.empty()) {
        if (T.span >= C.fn_spans.size()) return reject(std::format("certificate has no span for '{}'", T.name), T.name);
        sp = C.fn_spans[T.span];
    } else {
        sp = FunctionSpan{unit, 0, uint32_t(C.uses_cap_gate ? C.cap_gate_offset : C.code_size)};
        sp.local_bytes = C.local_bytes;
    }
    uint64_t insts = 0;
    for (const DecodedInst& d : C.listing) insts += d.offset >= sp.offset && d.offset < uint64_t(sp.offset) + sp.size;
    const wave::FnStats* fs = T.span < P->fns.size() ? &P->fns[T.span] : nullptr;
    const uint32_t frame = T.span == 0 ? C.frame_bytes : fs ? fs->frame_bytes : 0u;
    const only::Obligations ob = only::obligations(P->ir, T.span);
    const IrContract& K = P->irc.contract;
    // stack bound: an @fn's proof.stack_bound(B); the entry's abi.call_graph(max_stack_bytes = S) (0: none declared)
    uint64_t stack_bound = 0;
    if (T.span == 0) stack_bound = K.has_call_graph ? K.call_max_stack_bytes : 0;
    else if (ob.stack_bound) stack_bound = *ob.stack_bound;
    else if (T.span - 1 < K.fns.size()) stack_bound = K.fns[T.span - 1].stack_bound;
    uint64_t worst = 0;
    if (T.span < C.fn_stack_bytes.size()) worst = C.fn_stack_bytes[T.span];
    else if (T.span == 0) worst = C.fn_spans.empty() ? uint64_t(C.frame_bytes) + 8u * uint64_t(std::popcount(C.saved_gprs)) : C.call_graph_max_stack;
    else if (fs) worst = fs->stack_bytes;
    const std::optional<uint64_t> wcet = only::span_wcet(P->kernel.code, C, T.span);
    std::vector<Diagnostic> diags;
    for (const Diagnostic& d : P->irc.diagnostics) {
        if (only::belongs(d, C.fn_spans, T.span, names)) diags.push_back(d);
    }
    for (const Diagnostic& d : C.diagnostics) {
        if (only::belongs(d, C.fn_spans, T.span, names)) diags.push_back(d);
    }
    // the TCB accepted the buffer, or it rejected it only for findings of other functions
    const bool tcb_ok = C.verified || diags.empty();
    const bool ok = tcb_ok && diags.empty() && P->provenance_ok;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const std::string span_name = T.span == 0 ? unit : T.name;
    if (json) {
        JObj o;
        o.add("schema", jstr("jot.verify.only/1"))
            .add("file", jstr(path.string()))
            .add("unit", jstr(unit))
            .add("target", jstr(want))
            .add("matched_span", jstr(span_name))
            .add("match", jstr(T.match))
            .add("span_index", jnum(uint64_t(T.span)))
            .add("span_offset", jnum(uint64_t(sp.offset)))
            .add("span_bytes", jnum(uint64_t(sp.size)))
            .add("verdict", jstr(ok ? "VERIFIED" : "REJECTED"))
            .add("tcb_ir", jstr(P->irc.ok ? "VERIFIED" : "REJECTED"))
            .add("tcb_x64", jstr(C.verified ? "VERIFIED" : "REJECTED"))
            .add("cert_schema", jstr(kCertSchema))
            .add("inst_count", jnum(insts))
            .add("frame_bytes", jnum(uint64_t(frame)))
            .add("local_bytes", jnum(uint64_t(sp.local_bytes)))
            .add("stack_bound", jnum(stack_bound))
            .add("worst_stack_bytes", jnum(worst))
            .add("wcet_cycles", wcet ? jnum(*wcet) : std::string("null"))
            .add("obligations", JObj()
                                    .add("proof_terminates", jnum(uint64_t(ob.terminates)))
                                    .add("proof_affine_bounds", jnum(uint64_t(ob.affine_bounds)))
                                    .add("proof_bounds", jnum(uint64_t(ob.bounds)))
                                    .add("loops", jnum(uint64_t(ob.loops)))
                                    .add("proof_stack_bound", ob.stack_bound ? jnum(uint64_t(*ob.stack_bound)) : std::string("null"))
                                    .add("proof_zero_alloc", jbool(K.zero_alloc))
                                    .add("proof_wcet_cycles", K.wcet_budget ? jnum(K.wcet_budget) : std::string("null"))
                                    .str())
            .add("hybrid", jstr("SKIPPED"))
            .add("skipped_fns", jnum(uint64_t(P->skipped_fns)))
            .add("elapsed_ms", jnum(ms))
            .add("diagnostics_count", jnum(uint64_t(diags.size())))
            .add("diagnostics", diagnostics_json(diags));
        jot_io::println("{}", o.str());
        return ok ? 0 : 2;
    }
    jot_io::println("jot verify {} --only {}", path.string(), want);
    jot_io::println("  [match]       {} match: '{}' -> span {} '{}' @0x{:04x} +{} B", T.match, want, T.span, span_name, sp.offset, sp.size);
    if (P->skipped_fns != 0) {
        jot_io::println("  [scope]       {} function(s) compiled; {} out of reach of '{}'{}: verify_ir only", fns.size() + (P->focused ? 0 : 1),
                        P->skipped_fns, span_name, P->focused || T.span == 0 ? "" : " and the entry");
    }
    jot_io::println("  [tcb.ir]      {}", P->irc.ok ? "VERIFIED" : "REJECTED");
    jot_io::println("  [tcb.x64]     {} {}  (whole buffer: {} insts, {} span(s))", kCertSchema, C.verified ? "VERIFIED" : "REJECTED", C.inst_count,
                    C.fn_spans.empty() ? size_t(1) : C.fn_spans.size());
    jot_io::println("  [span]        insts={}  frame={} B  local={} B  stack_bound={} B  worst_stack={} B  wcet={}", insts, frame, sp.local_bytes,
                    stack_bound, worst, wcet ? std::format("{} cycles", *wcet) : std::string("n/a"));
    jot_io::println("  [obligations] terminates x{}  affine_bounds x{}  bounds x{}  loops x{}{}{}", ob.terminates, ob.affine_bounds, ob.bounds, ob.loops,
                    K.zero_alloc ? "  zero_alloc" : "", K.wcet_budget ? std::format("  wcet_budget={}", K.wcet_budget) : std::string());
    jot_io::println("  [hybrid]      SKIPPED (focused run; `jot verify {}` runs {} over every span)", path.string(),
                    std::string_view(kHybridVerifierSchema).substr(0, std::string_view(kHybridVerifierSchema).find(' ')));
    if (!diags.empty()) print_diagnostics(diags);
    jot_io::println("");
    jot_io::println("RESULT: {}  ({}::{}, {} insts, stack {} B, {:.1f} ms)", ok ? "VERIFIED" : "REJECTED", unit, span_name, insts, worst, ms);
    return ok ? 0 : 2;
}

// =====================================================================================
// view (Phase 2 Human-View Projector)
// =====================================================================================
void print_usage(FILE* f) {
    jot_io::println(f, "usage: jot verify <file.jots> [--json] [--cache-dir <dir>] [--cache-max-bytes <n>] [--no-cache]");
    jot_io::println(f, "           resolve @import -> .jots/.jotb bijection -> verify_ir -> compile -> Minimal TCB (JOT-CERT/6) -> 3-tier hybrid (JOT-HYBRID/8)");
    jot_io::println(f, "       jot verify <file.jots> --only <fn | entry> [--json] [--no-cache]");
    jot_io::println(f, "           Phase 4.5: focused single-function run -- verify_ir -> compile -> JOT-CERT/6, then one span's insts / frame / stack / WCET /");
    jot_io::println(f, "           diagnostics (exact name, else a unique prefix; unknown or ambiguous: exit 2); the hybrid tiers are skipped");
    jot_io::println(f, "       jot fmt <file.jots> [--json]");
    jot_io::println(f, "           canonical text of one .jots file on stdout (@import directives are kept, not expanded)");
    jot_io::println(f, "       jot view <file.jots> [--markdown | --json] [--arch x86_64|arm64|both] [--format text|md|json] [--no-hybrid] [--no-emu]");
    jot_io::println(f, "           Human-View Projector: badges, decompiled C++23, live ranges, port model, provenance, x86-64 vs ARM64 NEON");
    jot_io::println(f, "       jot view <file.jots> --explain [--json]");
    jot_io::println(f, "           Phase 4.7C: proof justification per obligation (tier proofs + Tier 2 access witnesses), WCET per-loop / callee");
    jot_io::println(f, "           breakdown (req proof.wcet_cycles), inliner expand / skip decision log with reasons");
    jot_io::println(f, "       jot run <file.jots> [--sandbox <dir>] [--timeout-ms <N>] [--allow <csv>] [--file <relpath>] [--arg <val>...] [--set NAME=VALUE...] [--json]");
    jot_io::println(f, "               [--stdin-file <path>] [--env K=V...] [--env-pass NAME...] [--max-io-mb <MB>] [--max-io-ops <N>] [--max-alloc-mb <MB>]");
    jot_io::println(f, "               [--max-parallel-threads <1..32>] [--ffi SLOT=add_u64|fnv1a64|fill_u8...]   (Phase 4.4 host policy; 0 = unlimited)");
    jot_io::println(f, "               [--record <trace.jotlog>]   |   jot run --replay <trace.jotlog> [<file.jots>]   (Phase 4.7C JOT-TRACE/1 deterministic replay)");
    jot_io::println(f, "           verify + W^X load + execute under the host CapPolicy sandbox and a SupervisoryWatchdog");
    jot_io::println(f, "       jot build <file.jots> --format <coff|dll|elf-obj|elf-so|pe-exe|elf-exe> [--arch x86_64|arm64] -o <out> [--emit-c-header <h>] [--emit-rs <rs>] [--emit-map] [--json]");
    jot_io::println(f, "               pe-exe / elf-exe: [--max-io-mb <MB> (256)] [--max-io-ops <N> (16777216)] [--max-alloc-mb <MB> (512)]   (0 = unlimited)");
    jot_io::println(f, "               [--sandbox <root>] [--net-loopback-only] [--env-allow <A,B,..>] [--max-parallel-threads <1..32>]   built into the program");
    jot_io::println(f, "           standalone AOT artifact of a verified pure unit (zero external assembler / linker) + C23 / Rust FFI bindings;");
    jot_io::println(f, "           pe-exe / elf-exe: standalone console program (x86-64; @cap.grant units allowed, no CRT / libc, no FFI headers);");
    jot_io::println(f, "           arm64: generic @wave -> AArch64 NEON + ARM64 Minimal TCB, --format elf-obj | elf-so (AAPCS64 direct entry) | elf-exe (pure units; AArch64 _start, no libc) (EM_AARCH64)");
    jot_io::println(f, "       jot build <file.jots> --format ptx [--arch ptx] [--sm sm_75|sm_80|sm_86|sm_89] -o <out.ptx> [--json]");
    jot_io::println(f, "           Phase 4.2: GPU-native @wave or cross-ISA 1D unit -> JOT-PTX-CERT/1-certified PTX with a // JOT-PTX-CERT/1 provenance header");
    jot_io::println(f, "       jot verify <file.jots> --arch ptx   (automatic for gpu.block units)   |   jot view <file.jots> --arch ptx");
    jot_io::println(f, "           JOT-PTX-CERT/1 (barrier uniformity, 32-bank conflicts, shared / register budgets, GPU WCET) + CTA/warp emulator");
    jot_io::println(f, "       jot verify <file.jots> --arch arm64  (ARM64 Minimal TCB: JOT-ARM64-CERT, zero_alloc + static WCET of @rt units)");
    jot_io::println(f, "       jot bench --gpu [examples-dir] [--json]");
    jot_io::println(f, "           Phase 4.2 / 4.5: 5 GPU kernels + 4 cross-ISA units: emulator / CPU parity, live CUDA (nvcuda.dll / libcuda.so.1) parity + timing");
    jot_io::println(f, "       jot bench [examples-dir] [--json]");
    jot_io::println(f, "           certify every unit, check correctness, benchmark vs MSVC / GCC baselines; phase2_5: live AOT .dll / .so + 20-unit ARM64 parity; phase_s1 / phase_s2: standalone executables; phase_s3: self-hosted bootstrap");
    jot_io::println(f, "       jot probe [--json]");
    jot_io::println(f, "           Live Silicon Physics Auto-Prober (CPUID topology, FMA latency / throughput, GEMM blocking)");
}

// Phase S2: the canonical text of ONE .jots file on stdout (LF line endings). @import directives are kept as they are and no
// imported file is opened; the input file is never written.
int cmd_fmt(const std::filesystem::path& path, bool json) {
    auto fail = [&](const std::string& why) {
        if (json) jot_io::println("{}", JObj().add("schema", jstr("jot.fmt/1")).add("result", jstr("ERROR")).add("error", jstr(why)).str());
        else jot_io::println(stderr, "jot fmt: {}", why);
        return 2;
    };
    const auto text = ir_detail::read_source(path);
    if (!text) return fail(text.error());
    const auto ir = parse_jots(*text);
    if (!ir) {
        note_parse_error(ir.error(), path);
        return fail(std::format("parse error: {}", ir.error().str()));
    }
    const std::string out = format_jots(*ir);
    if (json) {
        jot_io::println("{}", JObj()
                               .add("schema", jstr("jot.fmt/1"))
                               .add("file", jstr(path.string()))
                               .add("canonical", jbool(out == *text))
                               .add("text", jstr(out))
                               .str());
        return 0;
    }
#ifdef _WIN32
    std::fflush(stdout);
    _setmode(_fileno(stdout), _O_BINARY);  // canonical bytes: no CRLF translation
#endif
    const bool ok = std::fwrite(out.data(), 1, out.size(), stdout) == out.size() && std::fflush(stdout) == 0;
    return ok ? 0 : fail("write error");
}

// Phase 4.7C (PHASE_4_7_SPEC section C5): `jot view <unit> --explain [--json]` -- why every check passed (each tier's
// discharged obligations and the Tier 2 witness of every region access), the WCET per-loop / callee breakdown of the
// certificate, and the inliner's expand / skip decision log. Explanation only: the verdicts are those of the projection.
std::string render_explain(const ProjectionReport& r, const std::vector<inl::Decision>& decisions, bool json) {
    if (json) {
        JArr arches;
        for (const ArchView& v : r.arches) {
            if (!v.available) continue;
            JArr tiers, wit, wcet;
            for (const auto& [name, proofs] : v.hybrid_proofs) {
                JArr ps;
                for (const std::string& p : proofs) ps.add(jstr(p));
                tiers.add(JObj().add("name", jstr(name)).add("proofs", ps.str()).str());
            }
            for (const ExplainWitness& w : v.witnesses) {
                wit.add(JObj()
                            .add("fn", w.fn.empty() ? std::string("null") : jstr(w.fn))
                            .add("line", w.line ? jnum(uint64_t(w.line)) : std::string("null"))
                            .add("access", jstr(w.head))
                            .add("region", jstr(w.region))
                            .add("index", jstr(w.index))
                            .add("store", jbool(w.store))
                            .add("proven", jbool(w.proven))
                            .add("witness", jstr(w.kind))
                            .str());
            }
            for (const auto& b : v.wcet_breakdown) {
                JArr loops, calls;
                for (const auto& l : b.loops) {
                    loops.add(JObj()
                                  .add("loop_pc", jnum(uint64_t(l.loop_pc)))
                                  .add("trip_bound", jnum(l.trip_bound))
                                  .add("body_cycles", jnum(l.body_cycles))
                                  .add("total_cycles", jnum(l.total_cycles))
                                  .str());
                }
                for (const auto& c : b.callee_breakdown) {
                    calls.add(JObj().add("pc", jnum(uint64_t(c.pc))).add("callee", jstr(c.callee)).add("cycles", jnum(c.cycles)).str());
                }
                wcet.add(JObj().add("fn", jstr(b.fn)).add("cycles", jnum(b.cycles)).add("loops", loops.str()).add("callee_breakdown", calls.str()).str());
            }
            arches.add(JObj()
                           .add("arch", jstr(v.arch))
                           .add("tcb_verified", jbool(v.tcb_verified))
                           .add("cert_digest", jstr(v.cert_digest))
                           .add("tcb_diagnostics", diagnostics_json(v.tcb_diagnostics))
                           .add("hybrid_verdict", jstr(v.hybrid_verdict))
                           .add("tiers", tiers.str())
                           .add("witnesses", wit.str())
                           .add("wcet", wcet.str())
                           .str());
        }
        JArr inl;
        for (const inl::Decision& d : decisions) {
            inl.add(JObj()
                        .add("caller", jstr(d.caller))
                        .add("callee", jstr(d.callee))
                        .add("call_line", d.call_line ? jnum(uint64_t(d.call_line)) : std::string("null"))
                        .add("inlined", jbool(d.inlined))
                        .add("skip_reason", d.inlined ? std::string("null") : jstr(d.skip_reason))
                        .str());
        }
        return JObj()
                   .add("schema", jstr("jot.explain/1"))
                   .add("unit", jstr(r.unit))
                   .add("merkle_root", jstr(r.merkle_root))
                   .add("ir_verdict", jstr(r.ir_verdict))
                   .add("ir_diagnostics", diagnostics_json(r.ir_diagnostics))
                   .add("wcet_budget_cycles", r.rt.budget ? jnum(r.rt.budget) : std::string("null"))
                   .add("arches", arches.str())
                   .add("inliner", inl.str())
                   .str() +
               "\n";
    }
    std::string o;
    auto line = [&](const std::string& t) { o += t + "\n"; };
    line(std::format("jot view --explain  unit '{}'  (IR merkle root {})", r.unit, r.merkle_root));
    line("");
    line("1. Proof justification (why every check passed)");
    line(std::format("  verify_ir           {}", r.ir_verdict));
    for (const Diagnostic& d : r.ir_diagnostics) line(std::format("    ! {} {}: {}", d.code, d.where, d.message));
    for (const ArchView& v : r.arches) {
        if (!v.available) {
            line(std::format("  [{}] unavailable: {}", v.arch, v.unavailable_reason));
            continue;
        }
        line(std::format("  [{}] Minimal TCB {}  cert_digest {}", v.arch, v.tcb_verified ? "VERIFIED" : "REJECTED", v.cert_digest));
        for (const Diagnostic& d0 : v.tcb_diagnostics) {
            const Diagnostic d = attributed(d0);
            line(std::format("    ! {} {}: {}{}", d.code, d.where, d.message, diag_location_text(d).empty() ? "" : "  at " + diag_location_text(d)));
        }
        line(std::format("  [{}] 3-Tier Hybrid {}", v.arch, v.hybrid_verdict));
        for (const auto& [name, proofs] : v.hybrid_proofs) {
            line(std::format("    {} ({} discharged obligation(s))", name, proofs.size()));
            for (const std::string& p : proofs) line("      - " + p);
        }
        if (!v.witnesses.empty()) {
            line(std::format("    tier2 access witnesses ({}):", v.witnesses.size()));
            line(std::format("      {:<16} {:>5}  {:<17} {:<6} {:<34} {}", "fn", "line", "witness", "proven", "access", "region[index]"));
            for (const ExplainWitness& w : v.witnesses) {
                std::string head = w.head;
                if (head.size() > 34) head = head.substr(0, 31) + "...";
                line(std::format("      {:<16} {:>5}  {:<17} {:<6} {:<34} {}[{}]{}", w.fn.empty() ? "@wave" : w.fn, w.line ? std::to_string(w.line) : "-", w.kind,
                                 w.proven ? "yes" : "no", head, w.region, w.index, w.store ? " (store)" : ""));
            }
        }
    }
    line("");
    line("2. WCET critical path");
    bool any = false;
    for (const ArchView& v : r.arches) {
        for (const auto& b : v.wcet_breakdown) {
            any = true;
            line(std::format("  [{}] {}: {} cycles{}", v.arch, b.fn, b.cycles,
                             r.rt.budget ? std::format(" (budget {} for the entry)", r.rt.budget) : std::string()));
            for (const auto& l : b.loops) {
                line(std::format("    loop @pc=0x{:04x}: trip_bound {} x body {} cycles = {} cycles", l.loop_pc, l.trip_bound, l.body_cycles, l.total_cycles));
            }
            for (const auto& c : b.callee_breakdown) {
                line(std::format("    call @pc=0x{:04x} -> {}: {} cycles", c.pc, c.callee.empty() ? "?" : c.callee, c.cycles));
            }
        }
    }
    if (!any) line(r.rt.budget ? "  (no WCET breakdown: the certificate derived no bound)" : "  (no req proof.wcet_cycles(N) declared: not analysed)");
    line("");
    line("3. Inliner decisions (call.direct sites)");
    if (decisions.empty()) line("  (no call.direct sites)");
    for (const inl::Decision& d : decisions) {
        line(std::format("  {:<20} -> {:<20} line {:>5}  {}{}", d.caller, d.callee, d.call_line ? std::to_string(d.call_line) : "-",
                         d.inlined ? "INLINED" : "SKIPPED", d.inlined ? std::string() : ": " + d.skip_reason));
    }
    return o;
}

// args[0] == "view". `--json` (already stripped by main) selects --format json unless --format is given.
int cmd_view(const std::vector<std::string>& args, bool json) {
    ProjectOptions opt;
    ProjectFormat fmt = json ? ProjectFormat::Json : ProjectFormat::Text;
    std::string file;
    bool bad = false;
    bool ptx_arch = false, arch_given = false;  // Phase 4.2: --arch ptx (default for GPU-native units)
    bool explain = false;                        // Phase 4.7C
    for (size_t i = 1; i < args.size() && !bad; ++i) {
        const std::string& a = args[i];
        if (a == "--explain") {
            explain = true;
        } else if (a == "--arch" || a == "--format") {
            if (i + 1 >= args.size()) {
                bad = true;
                break;
            }
            const std::string& v = args[++i];
            if (a == "--arch") {
                ptx_arch = v == "ptx";
                if (ptx_arch) arch_given = true;
                else if (v == "x86_64" || v == "x86-64" || v == "x64") opt.arch = ProjectArch::X86_64, arch_given = true;
                else if (v == "arm64" || v == "aarch64") opt.arch = ProjectArch::Arm64, arch_given = true;
                else if (v == "both") opt.arch = ProjectArch::Both, arch_given = true;
                else bad = true;
            } else {
                if (v == "text") fmt = ProjectFormat::Text;
                else if (v == "md" || v == "markdown") fmt = ProjectFormat::Markdown;
                else if (v == "json") fmt = ProjectFormat::Json;
                else bad = true;
            }
        } else if (a == "--markdown" || a == "--md") {
            fmt = ProjectFormat::Markdown;
        } else if (a == "--no-hybrid") {
            opt.run_hybrid = false;
        } else if (a == "--no-emu") {
            opt.run_emulator = false;
        } else if (a.starts_with("--") || !file.empty()) {
            bad = true;
        } else {
            file = a;
        }
    }
    if (bad || file.empty()) {
        print_usage(stderr);
        return 1;
    }
    auto fail = [&](const std::string& why) {
        if (fmt == ProjectFormat::Json) jot_io::println("{}", JObj().add("result", jstr("ERROR")).add("error", jstr(why)).str());
        else jot_io::println(stderr, "jot view: {}", why);
        return 2;
    };
    auto ir = load_jots_with_imports(file);
    if (!ir) {
        note_parse_error(ir.error(), file);
        return fail(std::format("parse error: {}", ir.error().str()));
    }
    if (explain && (ptx_arch || is_gpu_native_unit(*ir))) return fail("--explain covers the x86-64 / ARM64 views (use `jot verify --arch ptx` for PTX)");
    if (ptx_arch || (!arch_given && is_gpu_native_unit(*ir))) {
        PtxProjectOptions popt;
        popt.run_emulator = opt.run_emulator;
        auto view = project_ptx_unit(*ir, fmt, popt);
        if (!view) return fail(view.error());
        std::fwrite(view->data(), 1, view->size(), stdout);
        if (view->empty() || view->back() != '\n') std::fputc('\n', stdout);
        return 0;
    }
    auto rep = project_unit(*ir, opt);
    if (!rep) return fail(rep.error());
    const DiagAttribution attr(*ir, file);  // Phase 4.7C
    const std::string out = explain ? render_explain(*rep, inline_decisions(*ir), fmt == ProjectFormat::Json) : render_projection(*rep, fmt);
    std::fwrite(out.data(), 1, out.size(), stdout);
    if (out.empty() || out.back() != '\n') std::fputc('\n', stdout);
    // The rendered audit view is always printed; the exit status reflects the verdicts it shows:
    // a rejected IR, TCB certificate or 3-tier hybrid proof is a failure (exit 1).
    bool ok = rep->ir_verdict == "VERIFIED";
    for (const ArchView& v : rep->arches) ok &= !v.available || (v.tcb_verified && v.hybrid_verdict != "REJECTED");
    return ok ? 0 : 1;
}

// =====================================================================================
// bench
// =====================================================================================
// Human-readable progress goes to stdout normally, and to stderr under --json so that
// stdout carries exactly one JSON document.
bool g_json = false;
template <class... Args>
void say(std::format_string<Args...> f, Args&&... args) {
    jot_io::println(g_json ? stderr : stdout, f, std::forward<Args>(args)...);
}

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint64_t splitmix64() {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
float uniform_pm1() { return float(double(splitmix64() >> 40) * 0x1.0p-24 * 2.0 - 1.0); }

constexpr double kU = 0x1.0p-24;  // unit roundoff of binary32
double gamma_k(double k) { return k * kU / (1.0 - k * kU); }

struct Exact {
    double value;
    double abs_sum;
};
// Products of binary32 values are exact in binary64; Neumaier-compensated sum.
Exact exact_dot(uint64_t n, const float* a, const float* b) {
    double s = 0, c = 0, as = 0;
    for (uint64_t i = 0; i < n; ++i) {
        const double p = double(a[i]) * double(b[i]);
        const double t = s + p;
        c += (std::abs(s) >= std::abs(p)) ? (s - t) + p : (p - t) + s;
        s = t;
        as += std::abs(p);
    }
    return {s + c, as};
}

bool within_bound(double got, const Exact& e, double k) {
    const double bound = gamma_k(k) * e.abs_sum + 1e-300;
    return std::abs(got - e.value) <= bound * (1 + 1e-9);
}

// ---- Phase 2.1 binary64 references -------------------------------------------------------
constexpr double kU64 = 0x1.0p-53;  // unit roundoff of binary64
double gamma64(double k) { return k * kU64 / (1.0 - k * kU64); }
// Full 53-bit uniform in [-1, 1): products are NOT exact in binary64, so rounding is exercised.
double uniform_pm1_d() { return double(splitmix64() >> 11) * 0x1.0p-53 * 2.0 - 1.0; }
// Double-double accumulator (TwoSum + TwoProduct via fma): the reference is accurate to
// O(n u^2) sum|terms|, far below every gamma64 bound it is compared against.
struct DD {
    double hi = 0, lo = 0;
    void add(double x) {
        const double s = hi + x;
        const double bp = s - hi;
        const double e = (hi - (s - bp)) + (x - bp);
        lo += e;
        hi = s;
    }
    void add_product(double a, double b) {
        const double p = a * b;
        add(p);
        lo += std::fma(a, b, -p);
    }
};
struct ExactF64 {
    double hi, lo;   // reference value = hi + lo
    double abs_sum;  // sum |a_i b_i|
};
ExactF64 exact_dot_f64(uint64_t n, const double* a, const double* b) {
    DD s;
    double as = 0;
    for (uint64_t i = 0; i < n; ++i) {
        s.add_product(a[i], b[i]);
        as += std::abs(a[i] * b[i]);
    }
    return {s.hi, s.lo, as};
}
// |got - (hi + lo)| <= bound (the difference is formed in two exact-ish steps, not via hi + lo).
bool within_f64(double got, double hi, double lo, double bound) {
    const double d = (got - hi) - lo;
    return std::abs(d) <= bound * (1 + 1e-9) + 1e-300;
}

uint64_t ref_filter(uint64_t n, const float* a, float* out, float thr) {
    uint64_t c = 0;
    for (uint64_t i = 0; i < n; ++i) {
        if (a[i] > thr) out[c++] = a[i];
    }
    return c;
}

// ---- Phase 2.3 reference models (independent of the .jots units) ------------------------------------------------
// Well-formed UTF-8 per Unicode Table 3-7 (no overlongs, no surrogates, <= U+10FFFF, no truncated sequences).
bool utf8_valid_ref(std::string_view s) {
    size_t i = 0;
    const auto b = [&](size_t k) { return uint8_t(s[k]); };
    while (i < s.size()) {
        const uint8_t c = b(i);
        if (c < 0x80) {
            ++i;
            continue;
        }
        size_t n = 0;
        uint8_t lo = 0x80, hi = 0xBF;
        if (c >= 0xC2 && c <= 0xDF) n = 1;
        else if (c == 0xE0) n = 2, lo = 0xA0;
        else if ((c >= 0xE1 && c <= 0xEC) || c == 0xEE || c == 0xEF) n = 2;
        else if (c == 0xED) n = 2, hi = 0x9F;
        else if (c == 0xF0) n = 3, lo = 0x90;
        else if (c >= 0xF1 && c <= 0xF3) n = 3;
        else if (c == 0xF4) n = 3, hi = 0x8F;
        else return false;
        if (s.size() - i - 1 < n || b(i + 1) < lo || b(i + 1) > hi) return false;
        for (size_t k = 2; k <= n; ++k) {
            if ((b(i + k) & 0xC0) != 0x80) return false;
        }
        i += n + 1;
    }
    return true;
}
// Mixed-width UTF-8 text of exactly `bytes` bytes (ASCII-heavy; 2 / 3 / 4-byte code points); `corrupt` injects one
// ill-formed sequence.
std::string utf8_text_ref(size_t bytes, bool corrupt) {
    std::string o;
    while (o.size() < bytes) {
        const uint64_t r = splitmix64();
        const size_t room = bytes - o.size();
        if (r % 8 < 5 || room < 4) {
            o.push_back(char(0x61 + r % 23));
        } else if (r % 8 == 5) {
            const uint32_t cp = 0x80 + uint32_t(r >> 8) % 0x780;
            o.push_back(char(0xC0 | (cp >> 6)));
            o.push_back(char(0x80 | (cp & 0x3F)));
        } else if (r % 8 == 6) {
            uint32_t cp = 0x800 + uint32_t(r >> 8) % 0xF800;
            if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0x3042;
            o.push_back(char(0xE0 | (cp >> 12)));
            o.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            o.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            const uint32_t cp = 0x10000 + uint32_t(r >> 8) % 0x100000;
            o.push_back(char(0xF0 | (cp >> 18)));
            o.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
            o.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            o.push_back(char(0x80 | (cp & 0x3F)));
        }
    }
    o.resize(bytes);
    if (corrupt && !o.empty()) {
        static constexpr const char* kBad[] = {"\xC0\xAF", "\xED\xA0\x80", "\xF4\x90\x80\x80", "\x80", "\xF8"};
        const std::string_view bad = kBad[splitmix64() % std::size(kBad)];
        const size_t at = size_t(splitmix64() % o.size());
        o.replace(at, std::min(bad.size(), o.size() - at), bad);
    }
    return o;
}
// Passes an 8-bit LSD radix sort executes when constant byte lanes are skipped: the lanes in which at least two keys differ.
uint64_t radix_passes_ref(const std::vector<uint64_t>& v) {
    uint64_t diff = 0, lanes = 0;
    for (uint64_t x : v) diff |= x ^ v.front();
    for (; diff; diff >>= 8) lanes += (diff & 0xFF) != 0;
    return lanes;
}

// The stdlib Shell sort (gaps N >> 1, N >> 2, .., 1; gapped insertion) on std::vector: the expected shift count.
uint64_t shell_shifts_ref(std::vector<uint64_t> a) {
    uint64_t shifts = 0;
    const size_t n = a.size();
    for (size_t gap = n >> 1; gap > 0; gap >>= 1) {
        for (size_t i = gap; i < n; ++i) {
            const uint64_t t = a[i];
            size_t j = i;
            while (j >= gap && a[j - gap] > t) {
                a[j] = a[j - gap];
                j -= gap;
                ++shifts;
            }
            a[j] = t;
        }
    }
    return shifts;
}

std::expected<ExecutableUnit, std::string> load_verified(const Pipeline& P) {
    if (!P.ok()) return std::unexpected(std::format("{} is not VERIFIED", P.path));
    return ExecutableUnit::load(P.kernel.code, P.cert, P.kernel.abi, std::max<uint32_t>(32, P.irc.contract.min_align));
}

volatile float g_sink_f = 0;
volatile uint64_t g_sink_u = 0;

// =====================================================================================
// Phase 2.4: Win64 non-volatile probe for supervised (capability / watchdog) calls
// =====================================================================================
// A 4 KiB page of hand-encoded x86-64 (RW while written, then sealed RX: never RWX), callable as a Win64 function
// `uint64_t probe(NvFrame*)`: it saves the host's rbx rbp rsi rdi r12..r15 / xmm6..xmm15, loads DISTINCT sentinels into
// all of them, calls frame->fn with rcx rdx r8 r9 = frame->a[0..3] (rsp 16-byte aligned, 32 B shadow space), records the
// callee's rax / xmm0 and every non-volatile register as it came back, restores the host's and returns. The bench uses it
// to enter a verified capability / watchdog unit exactly like ffi_call_wave_supervised does (same KernelCtx, CapContext
// and active dispatcher scope), including on DeadlineExceeded / ManualCancel early exits.
struct NvFrame {
    uint64_t fn = 0;
    uint64_t a[4] = {};
    uint64_t rax = 0;
    uint64_t seed_g[8] = {};   // rbx rbp rsi rdi r12 r13 r14 r15
    uint64_t after_g[8] = {};
    uint8_t seed_x[10][16] = {};   // xmm6 .. xmm15
    uint8_t after_x[10][16] = {};
    uint64_t xmm0 = 0;
};
static_assert(offsetof(NvFrame, rax) == 40 && offsetof(NvFrame, seed_g) == 48 && offsetof(NvFrame, after_g) == 112 &&
              offsetof(NvFrame, seed_x) == 176 && offsetof(NvFrame, after_x) == 336 && offsetof(NvFrame, xmm0) == 496);

class NvProbe {
public:
    static std::expected<NvProbe, std::string> make() {
        std::vector<uint8_t> c;
        auto b = [&](std::initializer_list<int> v) {
            for (int x : v) c.push_back(uint8_t(x));
        };
        auto d32 = [&](uint32_t v) {
            for (int i = 0; i < 4; ++i) c.push_back(uint8_t(v >> (8 * i)));
        };
        // movdqu [base + disp32], xmm k (store: F3 0F 7F) / movdqu xmm k, [base + disp32] (load: F3 0F 6F); base rsp / rax / rcx
        auto xmm_mem = [&](bool store, int k, int base, uint32_t disp) {
            c.push_back(0xF3);
            if (k >= 8) c.push_back(0x44);  // REX.R
            b({0x0F, store ? 0x7F : 0x6F});
            c.push_back(uint8_t(0x80 | ((k & 7) << 3) | (base == 4 ? 4 : base)));
            if (base == 4) c.push_back(0x24);  // SIB: [rsp]
            d32(disp);
        };
        b({0x53, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57});  // push rbx rbp rsi rdi r12..r15
        b({0x48, 0x81, 0xEC}), d32(200);                                            // sub rsp, 200 (rsp % 16 == 0)
        b({0x48, 0x89, 0x4C, 0x24, 0x20});                                          // mov [rsp+32], rcx (frame)
        for (int k = 6; k < 16; ++k) xmm_mem(true, k, 4, uint32_t(40 + 16 * (k - 6)));  // save host xmm6..15
        b({0x48, 0x89, 0xC8});                                                      // mov rax, rcx
        b({0x48, 0x8B, 0x58, 0x30, 0x48, 0x8B, 0x68, 0x38, 0x48, 0x8B, 0x70, 0x40, 0x48, 0x8B, 0x78, 0x48,   // rbx rbp rsi rdi
           0x4C, 0x8B, 0x60, 0x50, 0x4C, 0x8B, 0x68, 0x58, 0x4C, 0x8B, 0x70, 0x60, 0x4C, 0x8B, 0x78, 0x68}); // r12..r15 <- seeds
        for (int k = 6; k < 16; ++k) xmm_mem(false, k, 0, uint32_t(176 + 16 * (k - 6)));  // xmm6..15 <- seeds
        b({0x48, 0x8B, 0x48, 0x08, 0x48, 0x8B, 0x50, 0x10, 0x4C, 0x8B, 0x40, 0x18, 0x4C, 0x8B, 0x48, 0x20});  // rcx rdx r8 r9
        b({0xFF, 0x10});                                                            // call [rax]
        b({0x48, 0x8B, 0x4C, 0x24, 0x20});                                          // mov rcx, [rsp+32]
        b({0x48, 0x89, 0x41, 0x28});                                                // mov [rcx+40], rax
        b({0x66, 0x48, 0x0F, 0x7E, 0x81}), d32(496);                                // movq [rcx+496], xmm0
        b({0x48, 0x89, 0x59, 0x70, 0x48, 0x89, 0x69, 0x78});                        // [rcx+112] rbx, [rcx+120] rbp
        b({0x48, 0x89, 0xB1}), d32(128);
        b({0x48, 0x89, 0xB9}), d32(136);
        b({0x4C, 0x89, 0xA1}), d32(144);
        b({0x4C, 0x89, 0xA9}), d32(152);
        b({0x4C, 0x89, 0xB1}), d32(160);
        b({0x4C, 0x89, 0xB9}), d32(168);
        for (int k = 6; k < 16; ++k) xmm_mem(true, k, 1, uint32_t(336 + 16 * (k - 6)));   // after xmm6..15
        for (int k = 6; k < 16; ++k) xmm_mem(false, k, 4, uint32_t(40 + 16 * (k - 6)));   // restore host xmm6..15
        b({0x48, 0x81, 0xC4}), d32(200);                                            // add rsp, 200
        b({0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5D, 0x5B, 0xC3});  // pop r15..rbx ; ret
        NvProbe p;
        p.bytes_ = 4096;
#ifdef _WIN32
        p.page_ = VirtualAlloc(nullptr, p.bytes_, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!p.page_) return std::unexpected(std::string("nv probe: VirtualAlloc failed"));
        std::memcpy(p.page_, c.data(), c.size());
        DWORD old = 0;
        if (!VirtualProtect(p.page_, p.bytes_, PAGE_EXECUTE_READ, &old)) return std::unexpected(std::string("nv probe: VirtualProtect(RX) failed"));
        FlushInstructionCache(GetCurrentProcess(), p.page_, p.bytes_);
#else
        void* m = mmap(nullptr, p.bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) return std::unexpected(std::string("nv probe: mmap failed"));
        p.page_ = m;
        std::memcpy(p.page_, c.data(), c.size());
        if (mprotect(p.page_, p.bytes_, PROT_READ | PROT_EXEC) != 0) return std::unexpected(std::string("nv probe: mprotect(RX) failed"));
#endif
        return p;
    }
    NvProbe() = default;
    NvProbe(NvProbe&& o) noexcept : page_(std::exchange(o.page_, nullptr)), bytes_(o.bytes_) {}
    NvProbe& operator=(NvProbe&& o) noexcept {
        if (this != &o) {
            release();
            page_ = std::exchange(o.page_, nullptr);
            bytes_ = o.bytes_;
        }
        return *this;
    }
    NvProbe(const NvProbe&) = delete;
    NvProbe& operator=(const NvProbe&) = delete;
    ~NvProbe() { release(); }

    // Fills distinct sentinels, enters frame.fn through the probe and reports every clobbered non-volatile ("" = intact).
    std::string run(NvFrame& f, uint64_t salt) const {
        static constexpr const char* kG[8] = {"rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15"};
        for (int i = 0; i < 8; ++i) f.seed_g[i] = 0xA5A5000000000000ull ^ (salt * 0x9E3779B97F4A7C15ull) ^ (uint64_t(i + 1) << 40) ^ uint64_t(i * 0x1111);
        for (int k = 0; k < 10; ++k) {
            for (int j = 0; j < 16; ++j) f.seed_x[k][j] = uint8_t(0x5A ^ (k * 16 + j) ^ uint8_t(salt * 7));
        }
        using NvProbeFn = uint64_t(JOT_MS_ABI*)(void*);
        invoke_unit(reinterpret_cast<NvProbeFn>(page_), static_cast<void*>(&f));
        std::string bad;
        for (int i = 0; i < 8; ++i) {
            if (f.after_g[i] != f.seed_g[i]) bad += std::format("{}{}", bad.empty() ? "" : ",", kG[i]);
        }
        for (int k = 0; k < 10; ++k) {
            if (std::memcmp(f.after_x[k], f.seed_x[k], 16) != 0) bad += std::format("{}xmm{}", bad.empty() ? "" : ",", k + 6);
        }
        return bad;
    }

private:
    void release() noexcept {
        if (!page_) return;
#ifdef _WIN32
        VirtualFree(page_, 0, MEM_RELEASE);
#else
        munmap(page_, bytes_);
#endif
        page_ = nullptr;
    }
    void* page_ = nullptr;
    size_t bytes_ = 0;
};

// The same entry ffi_call_wave_supervised performs (KernelCtx, live region bounds, CapContext, dispatcher scope, watchdog
// flag), made through the non-volatile probe. Arguments must already be valid (the bench passes the exact arguments it
// also runs through ffi_call_wave_supervised); the watchdog is finish()ed before returning.
struct NvRun {
    uint64_t rax = 0;
    std::string clobbered;  // "" = every Win64 non-volatile register intact
    WatchdogReport wd;
    CapTelemetry io;
};
inline std::expected<NvRun, std::string> nv_supervised_call(const NvProbe& probe, const ExecutableUnit& u, const IrContract& c,
                                                            std::span<const GenericArg> args, const CapPolicy& policy,
                                                            SupervisoryWatchdog& wd, uint64_t salt) {
    if (args.size() != c.params.size() || args.size() > abi::kKernelCtxMaxArgs) {
        wd.finish();
        return std::unexpected(std::string("nv probe: argument count"));
    }
    if ((c.granted_caps & ~policy.allowed_caps) != 0) {
        wd.finish();
        return std::unexpected(std::string("cap.policy_denied (nv probe)"));
    }
    abi::KernelCtxExt ctx_ext{};  // Phase 4.3: arg[7..11] in the extension tail
    abi::KernelCtx& ctx = ctx_ext.base;
    ctx.rodata = &abi::kRodata;
    ctx.watchdog_flag = wd.raw_flag();
    NvFrame f;
    CapContext cap;
    cap.policy = &policy;
    cap.effective_caps = c.granted_caps & policy.allowed_caps;
    cap.watchdog = &wd;
    uint32_t nr = 0;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i < abi::kKernelCtxCoreArgs) ctx.arg[i] = args[i].raw;
        else ctx_ext.arg_ext[i - abi::kKernelCtxCoreArgs] = args[i].raw;
        const int g = c.params[i].in_gpr;
        if (g == 1 || g == 2 || g == 8) f.a[g == 1 ? 0 : g == 2 ? 1 : 2] = args[i].raw;
        if (c.params[i].is_region && args[i].count != 0 && nr < abi::kKernelCtxMaxRegions) {
            ctx.region_bounds[nr] = abi::KernelCtx::RegionBound{uintptr_t(args[i].raw), args[i].count * c.params[i].elem_size, c.params[i].is_mut};
            cap.regions[nr] = ctx.region_bounds[nr];
            ++nr;
        }
    }
    ctx.region_count = nr;
    cap.region_count = nr;
    ctx.cap_ctx = &cap;
    cap.ctx = &ctx;
    f.a[3] = uint64_t(reinterpret_cast<uintptr_t>(&ctx));
    f.fn = uint64_t(reinterpret_cast<uintptr_t>(u.entry<ffi_detail::GenericGprFn>()));
    NvRun r;
    {
        cap_detail::ActiveScope active(&ctx, &cap);
        r.clobbered = probe.run(f, salt);
    }
    r.wd = wd.finish();
    r.rax = f.rax;
    r.io = std::move(cap.telemetry);
    return r;
}

// ---- Phase 2.4 shared helpers (jot run / jot bench) -------------------------------------------------------------------
// "--allow stdio,fs_read" -> CapBit mask. "" (no --allow) and the lone token "none" -> 0. Every other list is a
// comma-separated set of distinct, non-empty capability tokens: an unknown, empty or repeated token, or "none" next
// to a capability, is a usage error (never silently skipped or merged).
inline std::expected<uint32_t, std::string> parse_allow_csv(std::string_view csv) {
    if (csv.empty() || tcb_detail::trim(csv) == "none") return 0u;
    uint32_t m = 0;
    size_t p = 0;
    while (p <= csv.size()) {
        const size_t e = std::min(csv.find(',', p), csv.size());
        const std::string_view t = tcb_detail::trim(csv.substr(p, e - p));
        if (t.empty()) return std::unexpected(std::string("empty capability token"));
        if (t == "none") return std::unexpected(std::string("'none' cannot be combined with a capability"));
        const auto it = std::find(std::begin(kCapTokens), std::end(kCapTokens), t);
        if (it == std::end(kCapTokens)) return std::unexpected(std::format("unknown capability '{}'", t));
        const uint32_t bit = 1u << uint32_t(it - std::begin(kCapTokens));
        if (m & bit) return std::unexpected(std::format("duplicate capability '{}'", t));
        m |= bit;
        p = e + 1;
    }
    return m;
}

// Printable view of captured bytes: hex (first 64 bytes) + escaped text.
inline std::string bytes_hex(std::string_view s, size_t max = 64) {
    std::string o;
    for (size_t i = 0; i < s.size() && i < max; ++i) o += std::format("{}{:02x}", i ? " " : "", uint8_t(s[i]));
    if (s.size() > max) o += std::format(" .. (+{} B)", s.size() - max);
    return o;
}
inline std::string bytes_text(std::string_view s, size_t max = 120) {
    std::string o;
    for (size_t i = 0; i < s.size() && i < max; ++i) {
        const auto ch = uint8_t(s[i]);
        if (ch == '\n') o += "\\n";
        else if (ch >= 0x20 && ch < 0x7F && ch != '\\') o += char(ch);
        else o += std::format("\\x{:02x}", ch);
    }
    if (s.size() > max) o += "..";
    return o;
}
inline uint64_t fnv1a64(std::span<const uint8_t> b) {
    uint64_t h = 14695981039346656037ull;
    for (uint8_t x : b) h = (h ^ x) * 1099511628211ull;
    return h;
}
inline uint64_t le64_at(std::span<const uint8_t> b, size_t off) {
    uint64_t v = 0;
    for (size_t i = 0; i < 8; ++i) v |= uint64_t(b[off + i]) << (8 * i);
    return v;
}

struct Row {
    std::string kernel, impl, key;
    TimingStats st{};
    bool ok = true;
    bool is_default = false;
    bool is_jot = false;
    std::string check{};
};

// One TCB-certified filter_gt_f32 lowering.
struct FilterVariant {
    const char* file;
    const char* key;    // stable id for JSON / dashboards
    const char* label;  // table label
    Pipeline P;
    ExecutableUnit u;
    bool is_default = false;
};

// One template-free `uop.lower(wave_ssa)` unit (Phase 1, Slice 1A).
struct WaveUnit {
    const char* file;
    const char* key;
    abi::KernelAbi want;
    Pipeline P;
    ExecutableUnit u;
};

uint32_t fbits(float f) { return std::bit_cast<uint32_t>(f); }

float clamp_ref(float a, float lo, float hi) {  // fmin(hi, fmax(lo, a)) with x86 operand order
    const float m = lo > a ? lo : a;
    return hi < m ? hi : m;
}

Exact exact_clamp_sum(uint64_t n, const float* a, float lo, float hi) {
    double s = 0, c = 0, as = 0;
    for (uint64_t i = 0; i < n; ++i) {
        const double p = clamp_ref(a[i], lo, hi);
        const double t = s + p;
        c += (std::abs(s) >= std::abs(p)) ? (s - t) + p : (p - t) + s;
        s = t;
        as += std::abs(p);
    }
    return {s + c, as};
}

// Host-side CSR source (what a caller hands to SealedCsrMatrix::seal).
struct CsrHost {
    uint64_t nrows = 0, ncols = 0;
    std::vector<uint32_t> rp, ci;
    std::vector<float> v;
};

// Jittered row lengths: avg/2 + U[0, avg] (mean avg), ~1/64 empty rows. banded: contiguous
// columns around the diagonal; otherwise uniformly random (sorted) columns.
CsrHost make_csr(uint64_t nrows, uint64_t ncols, uint32_t avg, bool banded) {
    CsrHost h;
    h.nrows = nrows;
    h.ncols = ncols;
    h.rp.reserve(nrows + 1);
    h.rp.push_back(0);
    std::vector<uint32_t> cols;
    for (uint64_t r = 0; r < nrows; ++r) {
        uint64_t len = avg / 2 + splitmix64() % (uint64_t(avg) + 1);
        if (splitmix64() % 64 == 0) len = 0;
        len = std::min(len, ncols);
        cols.clear();
        if (banded) {
            const uint64_t center = r * ncols / std::max<uint64_t>(nrows, 1);
            const uint64_t lo = center > len / 2 ? center - len / 2 : 0;
            const uint64_t start = std::min(lo, ncols - len);
            for (uint64_t j = 0; j < len; ++j) cols.push_back(uint32_t(start + j));
        } else {
            for (uint64_t j = 0; j < len; ++j) cols.push_back(uint32_t(splitmix64() % ncols));
            std::sort(cols.begin(), cols.end());
        }
        for (uint32_t c : cols) {
            h.ci.push_back(c);
            h.v.push_back(uniform_pm1());
        }
        h.rp.push_back(uint32_t(h.ci.size()));
    }
    return h;
}

Exact exact_row(const SealedCsrMatrix& M, const float* x, uint64_t r) {
    double s = 0, c = 0, as = 0;
    for (uint32_t k = M.row_ptr()[r]; k < M.row_ptr()[r + 1]; ++k) {
        const double p = double(M.val()[k]) * double(x[M.col_idx()[k]]);
        const double t = s + p;
        c += (std::abs(s) >= std::abs(p)) ? (s - t) + p : (p - t) + s;
        s = t;
        as += std::abs(p);
    }
    return {s + c, as};
}

// Every row of y must meet its own condition-scaled bound gamma_k(row) * sum|v*x|.
// jot: k = ceil(len/8) + 8 (8 lane partial sums, masked tail, 3-level tree); msvc: k = len.
struct RowCheck {
    uint64_t rows = 0, failed = 0;
    double worst = 0;  // max |err| / sum|v*x| over rows
};
RowCheck check_spmv_rows(const SealedCsrMatrix& M, const float* x, const float* y, bool jot_bound) {
    RowCheck rc;
    for (uint64_t r = 0; r < M.nrows(); ++r) {
        const uint64_t len = M.row_ptr()[r + 1] - M.row_ptr()[r];
        const Exact e = exact_row(M, x, r);
        const double k = jot_bound ? double((len + 7) / 8 + 8) : double(std::max<uint64_t>(len, 1));
        ++rc.rows;
        if (!within_bound(double(y[r]), e, k)) ++rc.failed;
        if (e.abs_sum > 0) rc.worst = std::max(rc.worst, std::abs(double(y[r]) - e.value) / e.abs_sum);
    }
    return rc;
}

std::string cpu_brand() {
    int r[4]{};
    plat::cpuid(r, int(0x80000000));
    if (static_cast<unsigned>(r[0]) < 0x80000004u) return "unknown";
    char brand[49]{};
    for (int i = 0; i < 3; ++i) {
        plat::cpuid(r, int(0x80000002u + unsigned(i)));
        std::memcpy(brand + 16 * i, r, 16);
    }
    std::string s(brand);
    while (!s.empty() && s.back() == ' ') s.pop_back();
    while (!s.empty() && s.front() == ' ') s.erase(s.begin());
    return s;
}

std::string timing_json(const Row& r, double tsc_ghz, double core_per_tsc, double bytes, double work) {
    const double ns = r.st.median / tsc_ghz;
    const double core_cyc = r.st.median * core_per_tsc;
    return JObj()
        .add("impl", jstr(r.impl))
        .add("key", jstr(r.key))
        .add("jot", jbool(r.is_jot))
        .add("default", jbool(r.is_default))
        .add("median_ns", jnum(ns))
        .add("min_ns", jnum(r.st.min / tsc_ghz))
        .add("p10_ns", jnum(r.st.p10 / tsc_ghz))
        .add("p90_ns", jnum(r.st.p90 / tsc_ghz))
        .add("median_tsc_ticks", jnum(r.st.median))
        .add("core_cycles", jnum(core_cyc))
        .add("gb_per_s", jnum(bytes / std::max(ns, 1e-9)))
        .add("work_per_cycle", jnum(work / std::max(core_cyc, 1.0)))
        .add("samples", jnum(uint64_t(r.st.samples)))
        .add("migrated", jnum(uint64_t(r.st.migrated)))
        .add("ok", jbool(r.ok))
        .add("check", jstr(r.check))
        .str();
}

std::string hybrid_brief_json(const HybridVerifyReport& h) {
    auto tier = [](const TierReport& t) {
        return JObj()
            .add("verdict", jstr(t.pass ? "VERIFIED" : "REJECTED"))
            .add("elapsed_us", jnum(t.elapsed_us))
            .add("obligations", jnum(t.obligations))
            .add("summary", jstr(t.summary))
            .str();
    };
    return JObj()
        .add("tier1", tier(h.tier1))
        .add("tier2", tier(h.tier2))
        .add("tier3", tier(h.tier3))
        .add("elapsed_us", jnum(h.elapsed_us))
        .add("verdict", jstr(h.verdict()))
        .str();
}

std::string hybrid_summary_json(const std::map<const Pipeline*, HybridVerifyReport>& m) {
    uint64_t verified = 0, ob[3]{};
    double us[3]{}, total = 0;
    for (const auto& [p, h] : m) {
        verified += h.verified ? 1 : 0;
        const TierReport* t[3] = {&h.tier1, &h.tier2, &h.tier3};
        for (int i = 0; i < 3; ++i) {
            us[i] += t[i]->elapsed_us;
            ob[i] += t[i]->obligations;
        }
        total += h.elapsed_us;
    }
    auto tier = [&](int i) { return JObj().add("total_us", jnum(us[i])).add("obligations", jnum(ob[i])).str(); };
    return JObj()
        .add("schema", jstr(kHybridVerifierSchema))
        .add("units", jnum(uint64_t(m.size())))
        .add("verified", jnum(verified))
        .add("tier1", tier(0))
        .add("tier2", tier(1))
        .add("tier3", tier(2))
        .add("total_us", jnum(total))
        .add("verdict", jstr(verified == m.size() ? "VERIFIED" : "REJECTED"))
        .str();
}

// =====================================================================================
// Phase 1.2: silicon probe + superoptimizer telemetry
// =====================================================================================
std::string schedule_json(const abi::GemmSchedule& s) {
    return JObj()
        .add("k_unroll", jnum(int(s.k_unroll)))
        .add("a_bcast_regs", jnum(int(s.a_bcast_regs)))
        .add("issue_order", jnum(int(s.issue_order)))
        .add("hoist_b_loads", jbool(s.hoist_b_loads))
        .add("prefetch_a_bytes", jnum(int(s.prefetch_a_bytes)))
        .add("prefetch_b_bytes", jnum(int(s.prefetch_b_bytes)))
        .add("predicted_cyc_per_k", jnum(s.predicted_cyc_per_k))
        .add("predicted_flop_per_cyc", jnum(s.predicted_flop_per_cyc))
        .str();
}

std::string profile_json(const SiliconPhysicsProfile& p) {
    JArr sweep;
    for (const auto& pt : p.load_bw_sweep) {
        sweep.add(JObj().add("bytes", jnum(pt.bytes)).add("bytes_per_cyc", jnum(pt.bytes_per_cyc)).add("gb_per_s", jnum(pt.gb_per_s)).str());
    }
    JArr probes;
    for (const auto& u : p.probe_units) {
        probes.add(JObj()
                       .add("name", jstr(u.name))
                       .add("code_bytes", jnum(u.code_bytes))
                       .add("inst_count", jnum(u.inst_count))
                       .add("spill_frame", jbool(u.spill_frame))
                       .add("verdict", jstr(u.verified ? "VERIFIED" : "REJECTED"))
                       .add("sha256_code", jstr(u.sha256_code))
                       .str());
    }
    return JObj()
        .add("schema", jstr("jot.silicon_probe/1"))
        .add("vendor", jstr(p.vendor))
        .add("brand", jstr(p.brand))
        .add("p_cores", jnum(p.p_cores))
        .add("e_cores", jnum(p.e_cores))
        .add("logical_cpus", jnum(p.logical_cpus))
        .add("hybrid", jbool(p.hybrid))
        .add("pinned_cpu", jnum(p.pinned_cpu))
        .add("pinned_efficiency_class", jnum(p.pinned_efficiency_class))
        .add("cache_leaf", jstr(p.cache_leaf))
        .add("l1d_bytes", jnum(p.l1d_bytes))
        .add("l2_bytes", jnum(p.l2_bytes))
        .add("l3_bytes", jnum(p.l3_bytes))
        .add("cache_line_bytes", jnum(uint64_t(p.cache_line_bytes)))
        .add("l1d_ways", jnum(uint64_t(p.l1d_ways)))
        .add("l2_ways", jnum(uint64_t(p.l2_ways)))
        .add("l3_ways", jnum(uint64_t(p.l3_ways)))
        .add("isa", JObj()
                        .add("avx2", jbool(p.avx2))
                        .add("fma3", jbool(p.fma3))
                        .add("bmi1", jbool(p.bmi1))
                        .add("bmi2", jbool(p.bmi2))
                        .add("avx512f_hw", jbool(p.avx512f_hw))
                        .add("avx512_os_enabled", jbool(p.avx512_os_enabled))
                        .add("ymm_os_enabled", jbool(p.ymm_os_enabled))
                        .add("xcr0", jnum(p.xcr0))
                        .str())
        .add("tsc_ghz", jnum(p.tsc_ghz))
        .add("core_ghz", jnum(p.core_ghz))
        .add("fma_latency_cyc", jnum(p.fma_latency_cyc))
        .add("peak_fma_flop_per_cyc", jnum(p.peak_fma_flop_per_cyc))
        .add("inferred_fma_ports", jnum(p.inferred_fma_ports))
        .add("load_bw_sweep", sweep.str())
        .add("load_buffer_locked", jbool(p.load_buffer_locked))
        .add("l1d_bw_b_per_cyc", jnum(p.l1d_bw_b_per_cyc))
        .add("l2_bw_b_per_cyc", jnum(p.l2_bw_b_per_cyc))
        .add("l3_bw_b_per_cyc", jnum(p.l3_bw_b_per_cyc))
        .add("dram_bw_gb_s", jnum(p.dram_bw_gb_s))
        .add("probe_units", probes.str())
        .add("gemm_blocking", JObj()
                                  .add("mr", jnum(uint64_t(p.gemm_mr)))
                                  .add("nr", jnum(uint64_t(p.gemm_nr)))
                                  .add("kc", jnum(uint64_t(p.gemm_kc)))
                                  .add("mc", jnum(uint64_t(p.gemm_mc)))
                                  .add("nc", jnum(uint64_t(p.gemm_nc)))
                                  .add("rationale", jstr(p.blocking_rationale))
                                  .str())
        .add("elapsed_ms", jnum(p.elapsed_ms))
        .str();
}

void print_profile(const SiliconPhysicsProfile& p) {
    say("  [probe]   {} | {}  P-cores={} E-cores={} logical={} hybrid={}  pinned cpu {} (EfficiencyClass={})", p.vendor, p.brand,
        p.p_cores, p.e_cores, p.logical_cpus, p.hybrid ? "yes" : "no", p.pinned_cpu, p.pinned_efficiency_class);
    say("  [cache]   ({}) L1D {} KiB ({}-way, {} B lines) | L2 {:.2f} MiB ({}-way) | L3 {:.2f} MiB ({}-way)", p.cache_leaf,
        p.l1d_bytes / 1024, p.l1d_ways, p.cache_line_bytes, double(p.l2_bytes) / (1 << 20), p.l2_ways, double(p.l3_bytes) / (1 << 20),
        p.l3_ways);
    say("  [isa]     avx2={} fma3={} bmi1={} bmi2={} avx512f_hw={} avx512_os_enabled={} (XCR0=0x{:x})", p.avx2, p.fma3, p.bmi1, p.bmi2,
        p.avx512f_hw, p.avx512_os_enabled, p.xcr0);
    for (const auto& u : p.probe_units) {
        say("  [tcb]     {:<22} {}  code={:>4} B insts={:>3} spill_frame={} sha256={}..", u.name, u.verified ? "VERIFIED" : "REJECTED",
            u.code_bytes, u.inst_count, u.spill_frame ? "yes" : "no", u.sha256_code.substr(0, 16));
    }
    say("  [physics] core {:.3f} GHz (TSC {:.4f} GHz) | FMA latency {:.2f} cyc | FMA peak {:.2f} FLOP/cyc -> {} FMA port(s)", p.core_ghz,
        p.tsc_ghz, p.fma_latency_cyc, p.peak_fma_flop_per_cyc, p.inferred_fma_ports);
    for (const auto& pt : p.load_bw_sweep) {
        say("  [load_bw] {:>9} KiB  {:>7.2f} B/cyc  {:>8.1f} GB/s", pt.bytes / 1024, pt.bytes_per_cyc, pt.gb_per_s);
    }
    say("  [load_bw] summary: L1D {:.1f} B/cyc | L2 {:.1f} B/cyc | L3 {:.1f} B/cyc | DRAM {:.1f} GB/s (buffer {})", p.l1d_bw_b_per_cyc,
        p.l2_bw_b_per_cyc, p.l3_bw_b_per_cyc, p.dram_bw_gb_s, p.load_buffer_locked ? kMemLockName : "unlocked");
    say("  [blocking] MR={} NR={} kc={} mc={} nc={}  ({})", p.gemm_mr, p.gemm_nr, p.gemm_kc, p.gemm_mc, p.gemm_nc, p.blocking_rationale);
    say("  [probe]   elapsed {:.1f} ms", p.elapsed_ms);
}

// =====================================================================================
// run (Phase 2.4): parse -> verify IR -> compile -> certify (JOT-CERT/6) -> hybrid-verify (JOT-HYBRID/8) -> W^X RX load ->
// ffi_call_wave_supervised (capability sandbox + SupervisoryWatchdog)
// =====================================================================================
// Owned, 64-byte aligned argument storage for `jot run`.
struct RunBuf {
    std::unique_ptr<uint8_t[]> raw;
    uint8_t* p = nullptr;
    size_t bytes = 0;
    void alloc(size_t n) {
        bytes = n;
        raw = std::make_unique<uint8_t[]>(n + 64);
        std::memset(raw.get(), 0, n + 64);
        p = raw.get() + ((64 - (reinterpret_cast<uintptr_t>(raw.get()) & 63)) & 63);
    }
};

// args[0] == "run". Exit codes: 0 ok, 1 usage, 2 verification / load failure, 5 host policy refusal (--allow omits a
// granted capability, or a gate check failed), 6 a capability operation failed (sandbox / bounds / quota / io), 7 the
// SupervisoryWatchdog tripped (deadline / cancel / quota) before the unit completed.
// =====================================================================================
// build (Phase 2.5 Slice 2.5C: standalone AOT native artifacts, zero external assembler / linker)
// =====================================================================================
std::string hybrid_schema_tag() { return std::string(kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' '))); }
static_assert(kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' ')) == aot::detail::kExeHybridSchema,
              "the executable emitter must require the provenance of this build's hybrid verifier");

// EmitInput of a TCB-certified (JOT-CERT/6) x86-64 pipeline; `hybrid_verified` is the JOT-HYBRID/8 verdict on the same bytes.
aot::EmitInput aot_input_x86(const Pipeline& P, bool hybrid_verified) {
    aot::EmitInput in;
    in.arch = aot::Arch::X86_64;
    in.unit_name = P.irc.contract.unit.empty() ? P.kernel.unit_name : P.irc.contract.unit;
    in.ir = &P.ir;
    in.contract = P.irc.contract;
    in.code = P.kernel.code;
    in.ir_root = P.merkle;
    in.sha256_code = P.cert.sha256_code;
    in.cert_digest = P.cert.cert_digest;
    in.cert_schema = std::string(kCertSchema);
    in.hybrid_schema = hybrid_schema_tag();
    in.verified = P.ok() && hybrid_verified;
    in.uses_cap_gate = P.cert.uses_cap_gate;
    in.cap_slot_offset = P.cert.uses_cap_gate ? size_t(P.cert.cap_slot_offset) : 0;
    in.max_stack_bytes = P.cert.call_graph_max_stack;
    for (const ParallelSlot& w : P.cert.parallel_workers) {  // Phase 4.4B: kParallelTable (0 offset: rejected by the emitter)
        const uint64_t off = w.span < P.cert.fn_spans.size() ? P.cert.fn_spans[w.span].offset : 0;
        in.parallel.push_back(aot::exe::ParallelRow{off, w.in_bytes, w.out_bytes});
    }
    return in;
}

// EmitInput of an ARM64 unit certified by the ARM64 Minimal TCB (JOT-ARM64-CERT/1 leaf or /2 frame / call-graph policy).
aot::EmitInput aot_input_arm64(const UnitIR& ir, const IrCheckResult& irc, const Arm64CompiledUnit& u, const Arm64Certificate& c) {
    aot::EmitInput in;
    in.arch = aot::Arch::Arm64;
    in.unit_name = irc.contract.unit.empty() ? u.unit_name : irc.contract.unit;
    in.ir = &ir;
    in.contract = irc.contract;
    in.code = u.code;
    in.ir_root = c.sha256_ir;
    in.sha256_code = c.sha256_code;
    in.cert_digest = c.cert_digest;
    in.cert_schema = arm64_cert_schema(c);
    in.verified = irc.ok && c.verified && c.diagnostics.empty() && c.sha256_ir == merkle_root(ir);
    return in;
}

// Two spellings name the same file: an existing pair is compared by identity (std::filesystem::equivalent: hard links,
// 8.3 short names, symlinks), and every pair by its weakly-canonical spelling, case-folded on Windows (NTFS / FAT
// directories are case-insensitive), so `-o UNIT.JOTS` can never overwrite `unit.jots`.
bool paths_alias(const std::filesystem::path& a, const std::filesystem::path& b) {
    namespace fs = std::filesystem;
    std::error_code ea, eb, eq;
    if (fs::exists(a, ea) && fs::exists(b, eb) && fs::equivalent(a, b, eq) && !eq) return true;
    auto key = [](const fs::path& p) {
        std::error_code ec;
        fs::path c = fs::weakly_canonical(fs::absolute(p, ec), ec);
        if (ec) c = fs::absolute(p).lexically_normal();
        auto k = c.native();
#ifdef _WIN32
        for (auto& ch : k) ch = static_cast<std::remove_reference_t<decltype(ch)>>(std::towlower(static_cast<std::wint_t>(ch)));
#endif
        return k;
    };
    return key(a) == key(b);
}

// Writes every file or none. Targets are validated first (an existing target must be a regular file, its directory must
// exist); every file is then staged to a sibling temporary and checked; only when all of them are complete are they
// committed. A commit moves each existing target aside to a sibling backup before renaming its temporary over it, so a
// failure at ANY rename rolls back every earlier one: newly installed outputs are removed, replaced ones restored from
// their backups. No temporary or backup survives either outcome. `executable`: files[0] is a program (mode 0755 on POSIX).
std::expected<void, std::string> write_files_atomically(const std::vector<std::pair<std::filesystem::path, std::string>>& files, bool executable = false) {
    namespace fs = std::filesystem;
    for (const auto& file : files) {
        const fs::path& path = file.first;
        std::error_code ec;
        const fs::file_status st = fs::symlink_status(path, ec);
        if (fs::exists(st) && !fs::is_regular_file(st)) {
            return std::unexpected(std::format("output '{}' exists and is not a regular file", path.string()));
        }
        const fs::path dir = fs::absolute(path, ec).parent_path();
        if (ec || !fs::is_directory(dir, ec)) return std::unexpected(std::format("output directory of '{}' does not exist", path.string()));
    }
#ifdef _WIN32
    static_cast<void>(executable);
#endif
    const uint64_t tag = splitmix64() ^ uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    std::vector<fs::path> tmps, baks;
    auto remove_all = [](const std::vector<fs::path>& ps) {
        std::error_code ec;
        for (const fs::path& t : ps) {
            if (!t.empty()) fs::remove(t, ec);
        }
    };
    for (size_t i = 0; i < files.size(); ++i) {
        const auto& [path, bytes] = files[i];
        fs::path tmp = path;
        tmp += std::format(".jot-tmp-{:016x}-{}", tag, i);
        tmps.push_back(tmp);
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (f) f.write(bytes.data(), std::streamsize(bytes.size()));
            f.close();
            if (!f) {
                remove_all(tmps);
                return std::unexpected(std::format("cannot write '{}'", path.string()));
            }
        }
        std::error_code ec;
        if (fs::file_size(tmp, ec) != bytes.size() || ec) {
            remove_all(tmps);
            return std::unexpected(std::format("short write to '{}'", path.string()));
        }
#ifndef _WIN32
        if (executable && i == 0) {
            fs::permissions(tmp, fs::perms(0755), ec);
            if (ec) {
                remove_all(tmps);
                return std::unexpected(std::format("cannot make '{}' executable: {}", path.string(), ec.message()));
            }
        }
#endif
    }
    // commit: [backup existing target] -> rename temporary over it; any failure undoes steps 0..i-1 in reverse
    baks.assign(files.size(), fs::path());
    std::vector<char> installed(files.size(), 0);
    auto rollback = [&](size_t upto) {
        std::error_code ec;
        for (size_t j = upto; j-- > 0;) {
            if (installed[j]) fs::remove(files[j].first, ec);
            if (!baks[j].empty()) fs::rename(baks[j], files[j].first, ec);
        }
        remove_all(tmps);
        remove_all(baks);
    };
    for (size_t i = 0; i < files.size(); ++i) {
        const fs::path& target = files[i].first;
        std::error_code ec;
        if (fs::exists(fs::symlink_status(target, ec))) {
            fs::path bak = target;
            bak += std::format(".jot-bak-{:016x}-{}", tag, i);
            fs::rename(target, bak, ec);
            if (ec) {
                rollback(i);
                return std::unexpected(std::format("cannot move the existing '{}' aside: {}", target.string(), ec.message()));
            }
            baks[i] = bak;
        }
        fs::rename(tmps[i], target, ec);
        if (ec) {
            rollback(i + 1);
            return std::unexpected(std::format("cannot move the artifact into place at '{}': {}", target.string(), ec.message()));
        }
        installed[i] = 1;
    }
    remove_all(baks);
    return {};
}

// args[0] == "build". `--json` was already stripped by main.
// Phase 4.2: jot build <unit> --format ptx [--arch ptx] [--sm sm_75|sm_80|sm_86|sm_89] -o <out.ptx>
int cmd_build_ptx(const std::string& file, const std::string& out, const std::string& sm, bool json) {
    auto fail = [&](const std::string& why) {
        if (json) {
            jot_io::println("{}", JObj()
                                      .add("schema", jstr("jot.build/1"))
                                      .add("file", jstr(file))
                                      .add("arch", jstr("ptx"))
                                      .add("format", jstr(aot::kPtxFormatName))
                                      .add("result", jstr("REJECTED"))
                                      .add("error", jstr(why))
                                      .str());
        } else {
            jot_io::println("  REJECTED: {}", why);
            jot_io::println("");
            jot_io::println("RESULT: REJECTED  (no artifact written)");
        }
        return 2;
    };
    if (!json) jot_io::println("jot build {}  --format ptx --arch ptx{}", file, sm.empty() ? std::string() : " --sm " + sm);
    std::vector<std::filesystem::path> imported;
    auto ir = load_jots_with_imports(file, &imported);
    if (!ir) {
        note_parse_error(ir.error(), file);
        return fail(std::format("parse error: {}", ir.error().str()));
    }
    for (const std::filesystem::path& f : imported) {
        if (paths_alias(std::filesystem::absolute(out).lexically_normal(), f)) return fail(std::format("output '{}' would overwrite an imported file", out));
    }
    PtxBuildOptions opt;
    opt.sm = sm;
    auto art = aot::emit_ptx(*ir, opt);
    if (!art) return fail(art.error());
    if (auto w = write_files_atomically({{out, art->text}}); !w) return fail(w.error());
    const PtxCertificate& c = art->build.cert;
    if (json) {
        jot_io::println("{}", JObj()
                                  .add("schema", jstr("jot.build/1"))
                                  .add("file", jstr(file))
                                  .add("unit", jstr(art->build.unit))
                                  .add("arch", jstr("ptx"))
                                  .add("format", jstr(aot::kPtxFormatName))
                                  .add("target", jstr(c.target_sm))
                                  .add("ptx_version", jstr(c.ptx_version))
                                  .add("lowering", jstr(art->build.gpu_native ? "gpu-native" : "cross-isa-1d"))
                                  .add("output", jstr(out))
                                  .add("bytes", jnum(uint64_t(art->text.size())))
                                  .add("ptx_bytes", jnum(uint64_t(art->build.ptx.size())))
                                  .add("entry", jstr(art->build.entry))
                                  .add("cert_schema", jstr(kPtxCertSchema))
                                  .add("insts", jnum(c.inst_count))
                                  .add("shared_B", jnum(c.shared_bytes))
                                  .add("regs", jnum(uint64_t(c.reg_count)))
                                  .add("bank_way", jnum(uint64_t(c.worst_bank_conflict_way)))
                                  .add("barrier_uniform", jstr(c.barrier_uniform ? "PASS" : "FAIL"))
                                  .add("sha256_ptx", jstr(to_hex(c.sha256_ptx)))
                                  .add("cert_digest", jstr(to_hex(c.cert_digest)))
                                  .add("ir_root", jstr(to_hex(c.ir_root)))
                                  .add("result", jstr("BUILT"))
                                  .str());
        return 0;
    }
    jot_io::println("  [verify]    {}", ptx_cert_line(c));
    jot_io::println("  [emit]      ptx {} -> {}  ({} B: provenance header {} B + certified PTX {} B, entry {})", c.target_sm, out, art->text.size(),
                    art->text.size() - art->build.ptx.size(), art->build.ptx.size(), art->build.entry);
    jot_io::println("  [sha256]    ptx = {}", to_hex(c.sha256_ptx));
    jot_io::println("  [ir_root]   {}", to_hex(c.ir_root));
    jot_io::println("");
    jot_io::println("RESULT: BUILT  {} ({})", out, art->build.entry);
    return 0;
}

int cmd_build(const std::vector<std::string>& args, bool json, const CacheOptions& copt) {
    std::string file, out, c_header, rs, fmt_s, arch_s, sm_s;
    bool fmt_given = false, arch_given = false, out_given = false, h_given = false, rs_given = false, sm_given = false;
    bool emit_map = false;  // Phase 4.7C: --emit-map writes the <out>.jotmap sidecar
    std::string bad;
    // Phase 4.4: standalone executable quotas (0: unlimited)
    std::optional<uint64_t> max_io_mb, max_io_ops, max_alloc_mb;
    // Phase 4.6B: restrictions built into the executable
    aot::exe::ExePolicy policy;
    for (size_t i = 1; i < args.size() && bad.empty(); ++i) {
        const std::string& a = args[i];
        if (a == "--emit-map") {
            if (emit_map) bad = std::format("{} given twice", a);
            emit_map = true;
            continue;
        }
        if (a == "--net-loopback-only") {
            if (policy.net_loopback_only) bad = std::format("{} given twice", a);
            policy.net_loopback_only = true;
            continue;
        }
        if (a == "--sandbox" || a == "--env-allow" || a == "--max-parallel-threads") {
            if (i + 1 >= args.size()) {
                bad = std::format("{} needs a value", a);
                break;
            }
            const std::string& v = args[++i];
            if (a == "--sandbox") {
                if (!policy.sandbox_root.empty()) bad = std::format("{} given twice", a);
                else if (v.empty() || v.starts_with("--")) bad = "--sandbox needs a directory";
                else policy.sandbox_root = v;
            } else if (a == "--env-allow") {  // "" admits no variable at all
                if (policy.env_allow) bad = std::format("{} given twice", a);
                policy.env_allow.emplace();
                for (size_t pos = 0; !v.empty() && pos <= v.size();) {
                    const size_t comma = std::min(v.find(',', pos), v.size());
                    policy.env_allow->push_back(v.substr(pos, comma - pos));
                    if (policy.env_allow->back().empty()) bad = "--env-allow expects NAME[,NAME...]";
                    pos = comma + 1;
                }
            } else {
                const auto n = tcb_detail::parse_uint(v);
                if (policy.max_parallel_threads != 0) bad = std::format("{} given twice", a);
                else if (!n || *n < 1 || *n > kParallelMaxThreads) bad = std::format("--max-parallel-threads needs a value from 1 to {}", kParallelMaxThreads);
                else policy.max_parallel_threads = uint32_t(*n);
            }
            continue;
        }
        if (a == "--max-io-mb" || a == "--max-io-ops" || a == "--max-alloc-mb") {
            auto& dst = a == "--max-io-mb" ? max_io_mb : a == "--max-io-ops" ? max_io_ops : max_alloc_mb;
            const auto v = i + 1 < args.size() ? tcb_detail::parse_uint(args[i + 1]) : std::nullopt;
            if (dst) bad = std::format("{} given twice", a);
            else if (!v || (a != "--max-io-ops" && *v > (1ULL << 20))) bad = std::format("{} needs a decimal value{}", a, a == "--max-io-ops" ? "" : " (MiB, 0..1048576)");
            else dst = *v, ++i;
            continue;
        }
        std::string* dst = nullptr;
        bool* seen = nullptr;
        if (a == "--format") dst = &fmt_s, seen = &fmt_given;
        else if (a == "--arch") dst = &arch_s, seen = &arch_given;
        else if (a == "-o" || a == "--output") dst = &out, seen = &out_given;
        else if (a == "--emit-c-header") dst = &c_header, seen = &h_given;
        else if (a == "--emit-rs") dst = &rs, seen = &rs_given;
        else if (a == "--sm") dst = &sm_s, seen = &sm_given;
        if (dst) {
            if (*seen) bad = std::format("{} given twice", a);
            else if (i + 1 >= args.size() || args[i + 1].empty() || args[i + 1].starts_with("--")) bad = std::format("{} needs a value", a);
            else *dst = args[++i], *seen = true;
        } else if (a.starts_with("-")) {
            bad = std::format("unknown option '{}'", a);
        } else if (!file.empty()) {
            bad = std::format("unexpected argument '{}' (one <file.jots> per build)", a);
        } else {
            file = a;
        }
    }
    // Phase 4.2: --format ptx (optionally --arch ptx, --sm sm_75|sm_80|sm_86|sm_89)
    const bool ptx = fmt_given && fmt_s == aot::kPtxFormatName;
    if (bad.empty() && (ptx || (arch_given && arch_s == "ptx"))) {
        if (file.empty()) bad = "missing <file.jots>";
        else if (!ptx) bad = "--arch ptx emits --format ptx only";
        else if (!out_given) bad = "missing -o <out>";
        else if (arch_given && arch_s != "ptx") bad = std::format("--format ptx needs --arch ptx (got '{}')", arch_s);
        else if (h_given || rs_given) bad = "--format ptx has no C / Rust FFI bindings (load it through jot_cuda_runtime.hpp)";
        else if (sm_given && sm_s != "sm_75" && sm_s != "sm_80" && sm_s != "sm_86" && sm_s != "sm_89") bad = std::format("invalid --sm '{}' (sm_75|sm_80|sm_86|sm_89)", sm_s);
        else if (paths_alias(std::filesystem::absolute(out).lexically_normal(), std::filesystem::absolute(file).lexically_normal())) {
            bad = std::format("output '{}' would overwrite the source", out);
        }
        if (bad.empty()) return cmd_build_ptx(file, out, sm_s, json);
    }
    if (bad.empty() && sm_given) bad = "--sm applies to --format ptx only";
    if (bad.empty() && (max_io_mb || max_io_ops || max_alloc_mb) && fmt_given && fmt_s != "pe-exe" && fmt_s != "elf-exe") {
        bad = "--max-io-mb / --max-io-ops / --max-alloc-mb apply to --format pe-exe / elf-exe only";
    }
    if (bad.empty() && policy.any() && fmt_given && fmt_s != "pe-exe" && fmt_s != "elf-exe") {
        bad = "--sandbox / --net-loopback-only / --env-allow / --max-parallel-threads apply to --format pe-exe / elf-exe only";
    }
    // the program hands the root to CreateFileA, whose code page is not known here
    if (bad.empty() && fmt_s == "pe-exe" && std::ranges::any_of(policy.sandbox_root, [](char c) { return uint8_t(c) >= 0x80; })) {
        bad = "--sandbox takes an ASCII path for --format pe-exe";
    }
    std::optional<aot::Format> fmt;
    std::optional<aot::Arch> arch = aot::Arch::X86_64;
    if (bad.empty()) {
        if (file.empty()) bad = "missing <file.jots>";
        else if (!fmt_given) bad = "missing --format <coff|dll|elf-obj|elf-so|pe-exe|elf-exe>";
        else if (!out_given) bad = "missing -o <out>";
        else if (!(fmt = aot::parse_format(fmt_s))) bad = std::format("invalid --format '{}' (coff|dll|elf-obj|elf-so|pe-exe|elf-exe)", fmt_s);
        else if (arch_given && !(arch = aot::parse_arch(arch_s))) bad = std::format("invalid --arch '{}' (x86_64|arm64)", arch_s);
        else if (*arch == aot::Arch::Arm64 && *fmt != aot::Format::ElfObj && *fmt != aot::Format::ElfSo && !aot::is_exe(*fmt)) {
            bad = std::format("--arch arm64 emits --format elf-obj, elf-so or elf-exe (got '{}')", fmt_s);
        }
    }
    if (bad.empty()) {
        // every output must be a distinct path, and none may overwrite the source
        std::vector<std::filesystem::path> outs{std::filesystem::absolute(out).lexically_normal()};
        if (h_given) outs.push_back(std::filesystem::absolute(c_header).lexically_normal());
        if (rs_given) outs.push_back(std::filesystem::absolute(rs).lexically_normal());
        const std::filesystem::path src = std::filesystem::absolute(file).lexically_normal();
        for (size_t i = 0; i < outs.size() && bad.empty(); ++i) {
            if (paths_alias(outs[i], src)) bad = std::format("output '{}' would overwrite the source", outs[i].string());
            for (size_t j = i + 1; j < outs.size() && bad.empty(); ++j) {
                if (paths_alias(outs[i], outs[j])) bad = std::format("two outputs share the path '{}'", outs[i].string());
            }
        }
    }
    if (!bad.empty()) {
        if (json) jot_io::println("{}", JObj().add("schema", jstr("jot.build/1")).add("result", jstr("USAGE")).add("error", jstr(bad)).str());
        jot_io::println(stderr, "jot build: {}", bad);
        print_usage(stderr);
        return 1;
    }
    auto fail = [&](const std::string& why) {
        if (json) {
            jot_io::println("{}", JObj()
                                      .add("schema", jstr("jot.build/1"))
                                      .add("file", jstr(file))
                                      .add("arch", jstr(aot::arch_name(*arch)))
                                      .add("format", jstr(aot::format_name(*fmt)))
                                      .add("result", jstr("REJECTED"))
                                      .add("error", jstr(why))
                                      .str());
        } else {
            jot_io::println("  REJECTED: {}", why);
            jot_io::println("");
            jot_io::println("RESULT: REJECTED  (no artifact written)");
        }
        return 2;
    };
    if (aot::is_exe(*fmt)) {
        if (*arch != aot::Arch::X86_64 && *fmt != aot::Format::ElfExe) {
            return fail(std::format("aot.unsupported_format: --format {} is x86-64 only", aot::format_name(*fmt)));
        }
        if (h_given || rs_given) {
            return fail(std::format("aot.exe_no_ffi_headers: --format {} is a program, not a library: it has no FFI header", aot::format_name(*fmt)));
        }
    }
    if (!json) jot_io::println("jot build {}  --format {} --arch {}", file, aot::format_name(*fmt), aot::arch_name(*arch));
    auto first_diag = [](const std::vector<Diagnostic>& d) {
        return d.empty() ? std::string("no diagnostic") : std::format("{} {}: {}", d.front().code, d.front().where, d.front().message);
    };

    // no output may overwrite an imported file either (a broken import is reported by the pipeline below)
    if (std::vector<std::filesystem::path> imported; load_jots_with_imports(file, &imported)) {
        for (const std::string& o : {out, c_header, rs}) {
            for (const std::filesystem::path& f : imported) {
                if (!o.empty() && paths_alias(std::filesystem::absolute(o).lexically_normal(), f)) {
                    return fail(std::format("output '{}' would overwrite an imported file", o));
                }
            }
        }
    }

    // ---- parse -> verify_ir -> compile -> certify (-> hybrid-verify) ------------------------------
    std::optional<Pipeline> P;             // x86-64
    UnitIR arm_ir;                         // arm64
    IrCheckResult arm_irc;
    std::optional<Arm64CompiledUnit> arm_u;
    Arm64Certificate arm_cert;
    aot::EmitInput in;
    std::string verify_line;
    if (auto gir = load_jots_with_imports(file); gir && is_gpu_native_unit(*gir)) {
        return fail("aot.gpu_native_unit: a gpu.block(...) unit has no CPU lowering; build it with --format ptx");
    }
    if (*arch == aot::Arch::X86_64) {
        auto p = run_pipeline(file);
        if (!p) return fail(p.error());
        P = std::move(*p);
        if (!P->irc.ok) return fail("verify_ir rejected the IR: " + first_diag(P->irc.diagnostics));
        if (!P->cert.verified) return fail(std::format("Minimal TCB ({}) rejected the machine code: {}", kCertSchema, first_diag(P->cert.diagnostics)));
        if (!P->provenance_ok) return fail("the encoder's Silicon Provenance Map disagrees with the TCB's instruction boundaries");
        const HybridRun H = run_hybrid(*P, copt);
        if (!H.rep.verified) return fail(std::format("3-tier hybrid verifier ({}) verdict {}", hybrid_schema_tag(), H.rep.verdict()));
        in = aot_input_x86(*P, true);
        verify_line = std::format("verify_ir VERIFIED | {} VERIFIED ({} insts) | {} VERIFIED{}", kCertSchema, P->cert.inst_count, hybrid_schema_tag(),
                                  H.hit ? " (proof cache hit)" : "");
    } else {
        auto ir = load_jots_with_imports(file);
        if (!ir) {
            note_parse_error(ir.error(), file);
            return fail(std::format("parse error: {}", ir.error().str()));
        }
        arm_ir = std::move(*ir);
        arm_irc = verify_ir(arm_ir);
        if (!arm_irc.ok) note_ir_diagnostics(arm_ir, arm_irc.diagnostics, file);
        if (!arm_irc.ok) return fail("verify_ir rejected the IR: " + first_diag(arm_irc.diagnostics));
        if (arm_irc.contract.granted_caps != 0 && aot::is_exe(*fmt)) {
            return fail(std::format("aot.unsupported_format: '{}' is @cap.grant({}): --arch arm64 executables carry pure @cap.grant(none) units only "
                                    "(capability programs are x86-64 only)", arm_irc.contract.unit, cap_mask_text(arm_irc.contract.granted_caps)));
        }
        if (arm_irc.contract.granted_caps != 0) {
            return fail(std::format("aot.requires_pure_unit: '{}' is @cap.grant({}): standalone AOT artifacts carry pure @cap.grant(none) units only",
                                    arm_irc.contract.unit, cap_mask_text(arm_irc.contract.granted_caps)));
        }
        auto cu = compile_arm64_unit(arm_ir);
        if (!cu) return fail(cu.error());
        arm_u = std::move(*cu);
        arm_cert = verify_arm64_unit(*arm_u, merkle_root(arm_ir));
        if (!arm_cert.verified || !arm_cert.diagnostics.empty()) {
            return fail(std::format("ARM64 Minimal TCB rejected the machine code: {}", first_diag(arm_cert.diagnostics)));
        }
        in = aot_input_arm64(arm_ir, arm_irc, *arm_u, arm_cert);
        verify_line = std::format("verify_ir VERIFIED | ARM64 Minimal TCB {} VERIFIED ({} insts, {}, frame {} B, {} function(s){})", arm64_cert_schema(arm_cert),
                                  arm_cert.inst_count, arm_u->lowering, arm_cert.frame_bytes, arm_cert.fn_count,
                                  arm_cert.rt.wcet_budget != 0 ? std::format(", wcet {} / {} cycles", arm_cert.wcet_upper_cycles, arm_cert.rt.wcet_budget)
                                                               : std::string());
    }

    // ---- emit (in memory) -> write every artifact or none ----------------------------------------
    if (max_io_mb) in.exe_max_io_bytes = *max_io_mb ? (*max_io_mb << 20) : UINT64_MAX;
    if (max_io_ops) in.exe_max_io_ops = *max_io_ops ? *max_io_ops : UINT64_MAX;
    if (max_alloc_mb) in.exe_max_alloc_bytes = *max_alloc_mb ? (*max_alloc_mb << 20) : UINT64_MAX;
    in.exe_policy = policy;
    std::string policy_text;
    if (!policy.sandbox_root.empty()) policy_text += std::format(" sandbox={}", policy.sandbox_root);
    if (policy.net_loopback_only) policy_text += " net=loopback";
    if (policy.env_allow) {
        policy_text += " env=";
        for (const std::string& name : *policy.env_allow) policy_text += (policy_text.ends_with('=') ? "" : ",") + name;
    }
    if (policy.max_parallel_threads) policy_text += std::format(" threads<={}", policy.max_parallel_threads);
    if (!policy_text.empty()) policy_text.erase(0, 1);
    auto bin = aot::emit_binary(in, *fmt);
    if (!bin) return fail(bin.error());
    std::vector<std::pair<std::filesystem::path, std::string>> files;
    files.emplace_back(out, std::string(bin->bytes.begin(), bin->bytes.end()));
    if (h_given) {
        auto h = aot::emit_c_header(in);
        if (!h) return fail(h.error());
        files.emplace_back(c_header, std::move(*h));
    }
    if (rs_given) {
        auto r = aot::emit_rust_ffi(in);
        if (!r) return fail(r.error());
        files.emplace_back(rs, std::move(*r));
    }
    std::string map_path;  // Phase 4.7C: the non-executable PC-to-line sidecar (never inside the PE / ELF image)
    size_t map_rows = 0;
    if (emit_map) {
        if (!P) return fail("--emit-map: the .jotmap table is built from the x86-64 provenance map (--arch x86_64)");
        std::vector<FunctionSpan> spans = P->fn_spans;
        if (spans.empty()) spans.push_back(FunctionSpan{P->kernel.unit_name, 0, uint32_t(P->kernel.code.size())});
        const aot::JotMap m = aot::jotmap_from(P->kernel.unit_name, P->cert.sha256_code, P->kernel.provenance, P->kernel.src_files, spans, file);
        const std::vector<uint8_t> img = aot::encode_jotmap(m);
        map_path = out + ".jotmap";
        map_rows = m.rows.size();
        files.emplace_back(map_path, std::string(img.begin(), img.end()));
    }
    if (auto w = write_files_atomically(files, aot::is_exe(*fmt)); !w) return fail(w.error());

    const std::string cert_digest = to_hex(in.cert_digest), ir_root = to_hex(in.ir_root), granted = cap_mask_text(in.contract.granted_caps);
    if (json) {
        JArr exports;
        for (const std::string& e : bin->exports) exports.add(jstr(e));
        jot_io::println("{}", JObj()
                                  .add("schema", jstr("jot.build/1"))
                                  .add("file", jstr(file))
                                  .add("unit", jstr(in.unit_name))
                                  .add("arch", jstr(aot::arch_name(*arch)))
                                  .add("format", jstr(aot::format_name(*fmt)))
                                  .add("output", jstr(out))
                                  .add("bytes", jnum(uint64_t(bin->bytes.size())))
                                  .add("text_bytes", jnum(uint64_t(bin->text_bytes)))
                                  .add("rodata_bytes", jnum(uint64_t(bin->rodata_bytes)))
                                  .add("cert_bytes", jnum(uint64_t(bin->cert_bytes)))
                                  .add("granted_caps", jstr(granted))
                                  .add("policy", policy_text.empty() ? std::string("null") : jstr(policy_text))
                                  .add("symbol", jstr(bin->symbol_name))
                                  .add("exports", exports.str())
                                  .add("cert_schema", jstr(in.cert_schema))
                                  .add("hybrid_schema", in.hybrid_schema.empty() ? std::string("null") : jstr(in.hybrid_schema))
                                  .add("cert_digest", jstr(cert_digest))
                                  .add("ir_root", jstr(ir_root))
                                  .add("sha256_code", jstr(to_hex(in.sha256_code)))
                                  .add("code_bytes", jnum(uint64_t(in.code.size())))
                                  .add("c_header", h_given ? jstr(c_header) : std::string("null"))
                                  .add("rust_ffi", rs_given ? jstr(rs) : std::string("null"))
                                  .add("jotmap", emit_map ? jstr(map_path) : std::string("null"))
                                  .add("result", jstr("BUILT"))
                                  .str());
        return 0;
    }
    jot_io::println("  [verify]    {}", verify_line);
    jot_io::println("  [emit]      {} {} -> {}  ({} B: text {} B, rodata {} B, provenance {} B; verified body {} B)", aot::format_name(*fmt),
                    aot::arch_name(*arch), out, bin->bytes.size(), bin->text_bytes, bin->rodata_bytes, bin->cert_bytes, in.code.size());
    std::string ex;
    for (const std::string& e : bin->exports) ex += (ex.empty() ? "" : ", ") + e;
    if (!ex.empty()) jot_io::println("  [exports]   {}", ex);
    jot_io::println("  [caps]      @cap.grant({})", granted);
    if (!policy_text.empty()) jot_io::println("  [policy]    {}", policy_text);
    jot_io::println("  [cert]      {}  cert_digest = {}", in.cert_schema, cert_digest);
    jot_io::println("  [ir_root]   {}", ir_root);
    if (h_given) jot_io::println("  [c_header]  {}  ({} B, C23 / C++23)", c_header, files[1].second.size());
    if (rs_given) jot_io::println("  [rust_ffi]  {}  ({} B, unsafe extern \"C\")", rs, files[h_given ? 2 : 1].second.size());
    if (emit_map) jot_io::println("  [jotmap]    {}  ({} B, {} rows, JOT-MAP/1 sidecar: non-executable, outside the image)", map_path, files.back().second.size(), map_rows);
    jot_io::println("");
    jot_io::println("RESULT: BUILT  {} ({})", out, bin->symbol_name);
    return 0;
}

// ---- Phase 4.4: built-in host functions `jot run --ffi SLOT=NAME` can register for cap.ffi_call ---------------------
namespace run_ffi {
inline uint64_t fn_add_u64(uint64_t a, uint64_t b, uint64_t, uint64_t) { return a + b; }
inline uint64_t fn_fnv1a64(uint64_t buf, uint64_t len, uint64_t, uint64_t) {
    uint64_t h = 14695981039346656037ULL;
    const auto* p = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(buf));
    for (uint64_t i = 0; i < len; ++i) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}
inline uint64_t fn_fill_u8(uint64_t buf, uint64_t len, uint64_t v, uint64_t) {
    if (len) std::memset(reinterpret_cast<void*>(static_cast<uintptr_t>(buf)), int(v & 0xff), size_t(len));
    return len;
}
// add_u64(a, b) | fnv1a64(ReadBuf a0 [len a1]) | fill_u8(WriteBuf a0 [len a1], byte a2)
inline std::optional<FfiSlot> builtin(std::string_view name) {
    FfiSlot f;
    f.name = std::string(name);
    if (name == "add_u64") {
        f.fn = &fn_add_u64;
    } else if (name == "fnv1a64") {
        f.fn = &fn_fnv1a64;
        f.args[0] = FfiArgPolicy{FfiArgKind::ReadBuf, 1};
    } else if (name == "fill_u8") {
        f.fn = &fn_fill_u8;
        f.args[0] = FfiArgPolicy{FfiArgKind::WriteBuf, 1};
    } else {
        return std::nullopt;
    }
    return f;
}
}  // namespace run_ffi

// ---- Phase 4.7C (PHASE_4_7_SPEC section C6): fault PC attribution for `jot run` -------------------------------------------
// While the verified unit runs, a vectored exception handler (Windows) / SA_SIGINFO handler (Linux) names the source of any
// unexpected fault whose RIP lies inside the unit's code: `<unit>:<fn> (<file>:<line>)` from the .jotmap table of its
// provenance. It only reports -- the fault then takes its previous course (the handler continues the search / restores the
// previous disposition) -- and it touches nothing the verifiers bound. The message is formatted before the call; the
// handler only looks it up and writes it (no allocation).
namespace run_fault {
// Phase 4.7.5: one Guard at a time (a nested or concurrent one stays inert); the handler reads only what an armed Guard
// published, and prints the faulting offset itself (pc = rip - base), formatted without allocation.
struct Span {
    uint32_t from = 0, to = 0;  // [from, to) code offsets
    std::string text;           // "jot run: fault in verified code at <unit>:<fn> (<file>:<line>) pc=0x" (the handler adds the pc)
};
inline std::vector<Span> g_spans;
inline uintptr_t g_base = 0;
inline size_t g_size = 0;
inline std::atomic<bool> g_armed{false};
inline std::atomic<bool> g_owned{false};  // a Guard holds the globals
inline void report(uintptr_t rip) noexcept {
    if (!g_armed.load(std::memory_order_acquire) || rip < g_base || rip - g_base >= g_size) return;
    const uint32_t off = uint32_t(rip - g_base);
    for (const Span& s : g_spans) {
        if (off < s.from || off >= s.to) continue;
        char hex[16];  // at least 4 digits, then '\n'
        size_t n = 0;
        for (int sh = 28; sh >= 0; sh -= 4) {
            const uint32_t d = (off >> sh) & 15u;
            if (n == 0 && d == 0 && sh >= 16) continue;
            hex[n++] = "0123456789abcdef"[d];
        }
        hex[n++] = '\n';
#ifdef _WIN32
        const HANDLE err = GetStdHandle(STD_ERROR_HANDLE);
        DWORD w = 0;
        WriteFile(err, s.text.data(), DWORD(s.text.size()), &w, nullptr);
        WriteFile(err, hex, DWORD(n), &w, nullptr);
#else
        ssize_t w = ::write(2, s.text.data(), s.text.size());
        w = ::write(2, hex, n);
        (void)w;
#endif
        return;
    }
}
#ifdef _WIN32
inline LONG CALLBACK veh(EXCEPTION_POINTERS* e) {
    switch (e->ExceptionRecord->ExceptionCode) {
        case EXCEPTION_ACCESS_VIOLATION:
        case EXCEPTION_ILLEGAL_INSTRUCTION:
        case EXCEPTION_PRIV_INSTRUCTION:
        case EXCEPTION_INT_DIVIDE_BY_ZERO:
        case EXCEPTION_INT_OVERFLOW:
        case EXCEPTION_DATATYPE_MISALIGNMENT:
        case EXCEPTION_IN_PAGE_ERROR: report(uintptr_t(e->ContextRecord->Rip)); break;
        default: break;  // EXCEPTION_STACK_OVERFLOW: no call on the exhausted stack; the default handling reports it
    }
    return EXCEPTION_CONTINUE_SEARCH;
}
#elif defined(__x86_64__)
inline constexpr int kSignals[] = {SIGSEGV, SIGBUS, SIGILL, SIGFPE};
inline struct sigaction g_old[4];
inline void on_signal(int sig, siginfo_t* info, void* uc) {
    report(uintptr_t(static_cast<ucontext_t*>(uc)->uc_mcontext.gregs[REG_RIP]));
    for (size_t i = 0; i < 4; ++i) {
        if (kSignals[i] != sig) continue;
        sigaction(sig, &g_old[i], nullptr);  // a fault re-executes its instruction under the old disposition
        if (info == nullptr || info->si_code <= 0) raise(sig);  // a sent signal does not come back by itself: pending until return
    }
}
#endif
// Armed for the lifetime of the object: the code at [base, base + size) is described by `m`.
class Guard {
public:
    Guard(const void* base, size_t size, const aot::JotMap& m) {
        bool idle = false;
        if (!g_owned.compare_exchange_strong(idle, true, std::memory_order_acq_rel)) return;  // another Guard is armed
        owner_ = true;
        g_armed.store(false, std::memory_order_release);
        g_spans.clear();
        for (size_t i = 0; i < m.rows.size(); ++i) {
            const uint32_t to = i + 1 < m.rows.size() ? m.rows[i + 1].pc : uint32_t(size);
            const std::string where = m.describe(m.rows[i].pc);
            if (where.empty()) continue;
            g_spans.push_back(Span{m.rows[i].pc, to, std::format("jot run: fault in verified code at {} pc=0x", where)});
        }
        if (g_spans.empty()) g_spans.push_back(Span{0, uint32_t(size), std::format("jot run: fault in verified code at {} pc=0x", m.unit)});
        g_base = uintptr_t(base);
        g_size = size;
#ifdef _WIN32
        h_ = AddVectoredExceptionHandler(1, veh);
#elif defined(__x86_64__)
        struct sigaction sa {};
        sa.sa_sigaction = on_signal;
        sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
        sigemptyset(&sa.sa_mask);
        alt_.resize(64 * 1024);
        stack_t st{};
        st.ss_sp = alt_.data();
        st.ss_size = alt_.size();
        alt_ok_ = sigaltstack(&st, &old_alt_) == 0;
        for (size_t i = 0; i < 4; ++i) sigaction(kSignals[i], &sa, &g_old[i]);
#endif
        g_armed.store(true, std::memory_order_release);
    }
    ~Guard() {
        if (!owner_) return;
        g_armed.store(false, std::memory_order_release);
#ifdef _WIN32
        if (h_ != nullptr) RemoveVectoredExceptionHandler(h_);
#elif defined(__x86_64__)
        for (size_t i = 0; i < 4; ++i) {  // only a disposition that is still ours: a handler installed since then stays
            struct sigaction now {};
            if (sigaction(kSignals[i], nullptr, &now) == 0 && (now.sa_flags & SA_SIGINFO) != 0 && now.sa_sigaction == on_signal) {
                sigaction(kSignals[i], &g_old[i], nullptr);
            }
        }
        if (alt_ok_) sigaltstack(&old_alt_, nullptr);
#endif
        g_owned.store(false, std::memory_order_release);
    }
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;

private:
    bool owner_ = false;
#ifdef _WIN32
    PVOID h_ = nullptr;
#elif defined(__x86_64__)
    std::vector<char> alt_;
    stack_t old_alt_{};
    bool alt_ok_ = false;
#endif
};
}  // namespace run_fault

int cmd_run(const std::vector<std::string>& args_in, bool json, const CacheOptions& copt) {
    // Phase 4.7C (PHASE_4_7_SPEC section C6): --record <trace.jotlog> writes a JOT-TRACE/1 log of every capability call;
    // --replay <trace.jotlog> [<file.jots>] re-runs the recorded command line with no operating-system side effect, every gate
    // call answered from the log, and checks that the run ends bit-identically.
    std::string record_path, replay_path;
    std::vector<std::string> args;
    for (size_t i = 0; i < args_in.size(); ++i) {
        if ((args_in[i] == "--record" || args_in[i] == "--replay") && i > 0) {
            if (i + 1 >= args_in.size() || !record_path.empty() || !replay_path.empty()) {
                jot_io::println(stderr, "jot run: {} needs a log path (and --record / --replay exclude each other)", args_in[i]);
                return 1;
            }
            std::string& dst = args_in[i] == "--record" ? record_path : replay_path;
            dst = args_in[i + 1];
            ++i;
            continue;
        }
        args.push_back(args_in[i]);
    }
    std::optional<CapTrace> trace;
    if (!replay_path.empty()) {
        std::ifstream lf(replay_path, std::ios::binary);
        if (!lf) {
            jot_io::println(stderr, "jot run: --replay: cannot read '{}'", replay_path);
            return 1;
        }
        const std::string img((std::istreambuf_iterator<char>(lf)), std::istreambuf_iterator<char>());
        auto t = cap_trace_parse(img);
        if (!t || t->cli_args.empty()) {
            jot_io::println(stderr, "jot run: --replay '{}': {}", replay_path, t ? std::string("no recorded command line") : t.error());
            return 1;
        }
        if (args.size() > 2 || (args.size() == 2 && args[1].starts_with("--"))) {
            jot_io::println(stderr, "jot run: --replay re-runs the recorded command line; only the unit path may be given");
            return 1;
        }
        std::vector<std::string> again{args[0]};
        again.insert(again.end(), t->cli_args.begin(), t->cli_args.end());
        if (args.size() == 2) again[1] = args[1];  // the unit at another path (its merkle root must match)
        args = std::move(again);
        trace = std::move(*t);
    } else if (!record_path.empty()) {
        trace.emplace();
    }
    std::vector<std::string> recorded_rest;  // the command line after the unit path, as recorded
    std::string file, sandbox, relpath, allow_csv, stdin_file;
    bool allow_given = false, have_file = false;
    uint64_t timeout_ms = 0;
    std::vector<std::string> cli;
    std::map<std::string, std::string> sets;  // --set NAME=VALUE scalar overrides
    // Phase 4.4 host policy knobs (0 / unset: the CapPolicy default)
    std::map<std::string, std::string> envs;  // --env K=V
    std::vector<std::string> env_pass;        // --env-pass NAME (read from the live environment)
    std::optional<uint64_t> max_io_mb, max_io_ops, max_alloc_mb, max_threads;
    std::vector<std::pair<uint64_t, FfiSlot>> ffis;  // --ffi SLOT=NAME
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto next = [&]() -> std::optional<std::string> {
            if (i + 1 >= args.size()) return std::nullopt;
            return args[++i];
        };
        if (a == "--sandbox" || a == "--timeout-ms" || a == "--allow" || a == "--file" || a == "--arg" || a == "--set" || a == "--stdin-file" ||
            a == "--env" || a == "--env-pass" || a == "--max-io-mb" || a == "--max-io-ops" || a == "--max-alloc-mb" || a == "--ffi" ||
            a == "--max-parallel-threads") {
            auto v = next();
            if (!v) {
                jot_io::println(stderr, "jot run: {} needs a value", a);
                return 1;
            }
            recorded_rest.push_back(a);
            recorded_rest.push_back(*v);
            if (a == "--sandbox") sandbox = *v;
            else if (a == "--stdin-file") stdin_file = *v;
            else if (a == "--env-pass") env_pass.push_back(*v);
            else if (a == "--env") {
                const size_t eq = v->find('=');
                if (eq == std::string::npos || eq == 0) {
                    jot_io::println(stderr, "jot run: --env expects NAME=VALUE");
                    return 1;
                }
                envs[v->substr(0, eq)] = v->substr(eq + 1);
            } else if (a == "--max-io-mb" || a == "--max-io-ops" || a == "--max-alloc-mb") {
                auto t = tcb_detail::parse_uint(*v);
                if (!t || (a != "--max-io-ops" && *t > (1ULL << 20))) {
                    jot_io::println(stderr, "jot run: {} expects a decimal integer{}", a, a == "--max-io-ops" ? "" : " (MiB, 0..1048576)");
                    return 1;
                }
                (a == "--max-io-mb" ? max_io_mb : a == "--max-io-ops" ? max_io_ops : max_alloc_mb) = *t;
            } else if (a == "--max-parallel-threads") {
                max_threads = tcb_detail::parse_uint(*v);
                if (!max_threads || *max_threads < 1 || *max_threads > kParallelMaxThreads) {
                    jot_io::println(stderr, "jot run: --max-parallel-threads expects a value from 1 to {}", kParallelMaxThreads);
                    return 1;
                }
            } else if (a == "--ffi") {
                const size_t eq = v->find('=');
                const auto slot = eq == std::string::npos ? std::nullopt : tcb_detail::parse_uint(std::string_view(*v).substr(0, eq));
                const auto fn = eq == std::string::npos ? std::nullopt : run_ffi::builtin(std::string_view(*v).substr(eq + 1));
                if (!slot || *slot >= kFfiSlots || !fn) {
                    jot_io::println(stderr, "jot run: --ffi expects SLOT=NAME (SLOT 0..63, NAME one of add_u64, fnv1a64, fill_u8)");
                    return 1;
                }
                ffis.emplace_back(*slot, *fn);
            }
            else if (a == "--allow") allow_csv = *v, allow_given = true;
            else if (a == "--file") relpath = *v, have_file = true;
            else if (a == "--arg") cli.push_back(*v);
            else if (a == "--set") {
                const size_t eq = v->find('=');
                if (eq == std::string::npos || eq == 0) {
                    jot_io::println(stderr, "jot run: --set expects NAME=VALUE");
                    return 1;
                }
                sets[v->substr(0, eq)] = v->substr(eq + 1);
            } else {
                auto t = tcb_detail::parse_uint(*v);
                if (!t) {
                    jot_io::println(stderr, "jot run: --timeout-ms expects a decimal integer");
                    return 1;
                }
                timeout_ms = *t;
            }
        } else if (!a.starts_with("--") && file.empty()) {
            file = a;
        } else {
            jot_io::println(stderr, "jot run: unknown option '{}'", a);
            print_usage(stderr);
            return 1;
        }
    }
    if (file.empty()) {
        print_usage(stderr);
        return 1;
    }
    const auto allowed = parse_allow_csv(allow_csv);
    if (!allowed || (allow_given && allow_csv.empty())) {
        jot_io::println(stderr, "jot run: --allow '{}': {} (expected 'none' or distinct tokens of stdio, fs_read, fs_write, clock, args, watchdog, env, alloc, net, parallel, ffi, random, tty)",
                        allow_csv, allowed ? std::string("empty capability list") : allowed.error());
        return 1;
    }
    auto out = [&](std::string_view s) {
        if (!json) jot_io::println("{}", s);
    };
    auto fail_json = [&](int code, std::string_view stage, const std::string& err) {
        if (json) {
            jot_io::println("{}", JObj()
                                      .add("schema", jstr("jot.run/1"))
                                      .add("file", jstr(file))
                                      .add("stage", jstr(stage))
                                      .add("error", jstr(err))
                                      .add("exit_code", jnum(code))
                                      .add("result", jstr("FAILED"))
                                      .str());
        } else {
            jot_io::println("  {}: {}", stage, err);
            jot_io::println("RESULT: FAILED ({})", stage);
        }
        return code;
    };
    out(std::format("jot run {}", file));
    // ---- 1..4: parse, verify IR, compile, certify (JOT-CERT/6) -----------------------------------------------------
    auto P = run_pipeline(file);
    if (!P) return fail_json(2, "pipeline", P.error());
    if (trace && trace->replay && trace->merkle_root != P->merkle) {
        return fail_json(2, "replay", std::format("the unit's IR merkle root {} is not the recorded {}", to_hex(P->merkle), to_hex(trace->merkle_root)));
    }
    if (trace && !trace->replay) {
        trace->merkle_root = P->merkle;
        trace->cli_args = {file};
        trace->cli_args.insert(trace->cli_args.end(), recorded_rest.begin(), recorded_rest.end());
    }
    if (!P->ok()) {
        std::string why;
        for (const auto& d : P->irc.diagnostics) why += std::format("{} {}: {}; ", d.code, d.where, d.message);
        for (const auto& d : P->cert.diagnostics) why += std::format("{} {}: {}; ", d.code, d.where, d.message);
        return fail_json(2, "tcb", why.empty() ? std::string("REJECTED") : why);
    }
    const IrContract& c = P->irc.contract;
    out(std::format("  [tcb]       VERIFIED  {}  cert {}..  code={} B  @cap.grant({})", kCertSchema, to_hex(P->cert.cert_digest).substr(0, 16),
                    P->cert.code_size, cap_mask_text(c.granted_caps)));
    // ---- 5: 3-tier hybrid verification (JOT-HYBRID/8), served by the proof cache when possible ---------------------
    const HybridRun H = run_hybrid(*P, copt);
    if (!H.rep.verified) {
        std::string why;
        for (const TierReport* t : {&H.rep.tier1, &H.rep.tier2, &H.rep.tier3}) {
            for (const auto& d : t->diagnostics) why += std::format("{} {}: {}; ", d.code, d.where, d.message);
        }
        return fail_json(2, "hybrid", why.empty() ? std::string("REJECTED") : why);
    }
    out(std::format("  [hybrid]    VERIFIED  {}  tiers 1/2/3 {:.1f} / {:.1f} / {:.1f} us{}", kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' ')),
                    H.rep.tier1.elapsed_us, H.rep.tier2.elapsed_us, H.rep.tier3.elapsed_us,
                    H.cache_enabled ? (H.hit ? "  (proof cache HIT)" : "  (proof cache MISS, stored)") : "  (cache disabled)"));
    // ---- 6: W^X RX load (zero-trust re-verification, sealed dispatch slot) -----------------------------------------
    auto u = load_verified(*P);
    if (!u) return fail_json(2, "load", u.error());
    out(std::format("  [load]      W^X RW -> RX{}", P->cert.uses_cap_gate ? std::format(", dispatch slot 0x{:04x} sealed read-only", P->cert.cap_slot_offset)
                                                                          : std::string()));
    // ---- arguments: --file -> the first read-only u8 region sized by a u64 parameter (the sandbox-relative path);
    //      other extents and scalars take defaults (--set NAME=VALUE overrides a scalar) ----------------------------
    const size_t np = c.params.size();
    std::vector<uint64_t> sval(np, 0);
    std::vector<bool> sset(np, false);
    auto pidx = [&](std::string_view name) -> int {
        for (size_t i = 0; i < np; ++i) {
            if (c.params[i].name == name) return int(i);
        }
        return -1;
    };
    int path_region = -1;
    if (have_file) {
        for (size_t i = 0; i < np && path_region < 0; ++i) {
            const auto& p = c.params[i];
            const int li = pidx(tcb_detail::trim(p.len_expr));
            if (p.is_region && !p.is_mut && p.elem_size == 1 && li >= 0 && !c.params[size_t(li)].is_region) {
                path_region = int(i);
                sval[size_t(li)] = relpath.size();
                sset[size_t(li)] = true;
            }
        }
        if (path_region < 0) return fail_json(1, "arguments", "--file: the unit has no read-only u8 region sized by a u64 parameter");
    }
    for (const auto& [name, v] : sets) {
        const int i = pidx(name);
        if (i < 0 || c.params[size_t(i)].is_region) return fail_json(1, "arguments", std::format("--set {}: no scalar parameter of that name", name));
        const std::string& t = c.params[size_t(i)].type_text;
        uint64_t bits = 0;
        if (t == "f64" || t == "f32") {
            char* end = nullptr;
            const double d = v.empty() ? 0.0 : std::strtod(v.c_str(), &end);
            if (v.empty() || !end || end == v.c_str() || *end != '\0') {
                return fail_json(1, "arguments", std::format("--set {}={}: not a number", name, v));
            }
            bits = t == "f64" ? std::bit_cast<uint64_t>(d) : uint64_t(std::bit_cast<uint32_t>(float(d)));
        } else if (t == "bool") {
            // Phase 4.4.5: exactly true / false / 1 / 0 (anything else was silently false)
            if (v != "true" && v != "false" && v != "1" && v != "0") {
                return fail_json(1, "arguments", std::format("--set {}={}: bool expects true, false, 1 or 0", name, v));
            }
            bits = v == "true" || v == "1";
        } else {
            // Phase 4.4.5: the value must fit the declared integer width (u8..u64 / i8..i64), all 20 u64 digits accepted
            const bool sgn = t.starts_with("i");
            unsigned width = 64;
            if ((t.starts_with("u") || sgn) && t.size() > 1 && std::all_of(t.begin() + 1, t.end(), [](char ch) { return ch >= '0' && ch <= '9'; })) {
                width = unsigned(std::stoul(t.substr(1)));
                if (width != 8 && width != 16 && width != 32 && width != 64) width = 64;
            }
            const uint64_t umax = width == 64 ? UINT64_MAX : (uint64_t(1) << width) - 1;
            const uint64_t smag = uint64_t(1) << (width - 1);  // |min| of the signed type; max is smag - 1
            const bool neg = !v.empty() && v[0] == '-';
            if (neg && !sgn) return fail_json(1, "arguments", std::format("--set {}={}: {} is unsigned", name, v, t));
            const std::string_view digits = neg ? std::string_view(v).substr(1) : std::string_view(v);
            const bool plain = !digits.empty() && std::all_of(digits.begin(), digits.end(), [](char ch) { return ch >= '0' && ch <= '9'; });
            auto m = v == "u64_max" ? std::optional<uint64_t>(UINT64_MAX) : plain ? tcb_detail::parse_u64_literal(digits) : std::nullopt;
            if (!m) return fail_json(1, "arguments", std::format("--set {}={}: not an integer", name, v));
            if (neg ? *m > smag : *m > (sgn ? smag - 1 : umax)) {
                return fail_json(1, "arguments", std::format("--set {}={}: out of range for {}", name, v, t));
            }
            bits = neg ? uint64_t(0) - *m : *m;  // two's complement of the magnitude (the type's minimum included)
        }
        sval[size_t(i)] = bits;
        sset[size_t(i)] = true;
    }
    // defaults: the dimension of a read-only data region 1024, the capacity of a written buffer 4096, other u64 64,
    // f64 1e-12, f32 1e-6, signed / bool 0
    for (size_t i = 0; i < np; ++i) {
        const auto& p = c.params[i];
        if (!p.is_region) continue;
        const int li = pidx(tcb_detail::trim(p.len_expr));
        if (li < 0 || sset[size_t(li)]) continue;
        sval[size_t(li)] = p.is_mut ? 4096 : 1024;
        sset[size_t(li)] = true;
    }
    for (size_t i = 0; i < np; ++i) {
        const auto& p = c.params[i];
        if (p.is_region || sset[i]) continue;
        const std::string& t = p.type_text;
        sval[i] = t == "f64" ? std::bit_cast<uint64_t>(1e-12) : t == "f32" ? uint64_t(std::bit_cast<uint32_t>(1e-6f)) : t == "u64" ? 64u : 0u;
    }
    std::vector<RunBuf> bufs(np);
    std::vector<GenericArg> gargs;
    for (size_t i = 0; i < np; ++i) {
        const auto& p = c.params[i];
        if (!p.is_region) {
            const std::string& t = p.type_text;
            gargs.push_back(t == "f64"   ? GenericArg::f64(std::bit_cast<double>(sval[i]))
                            : t == "f32" ? GenericArg::f32(std::bit_cast<float>(uint32_t(sval[i])))
                            : t == "bool" ? GenericArg::boolean(sval[i] != 0)
                            : (!t.empty() && t[0] == 'i') ? GenericArg::i64(int64_t(sval[i]))
                                                          : GenericArg::u64(sval[i]));
            continue;
        }
        const std::string le(tcb_detail::trim(p.len_expr));
        uint64_t count = 0;
        if (const int li = pidx(le); li >= 0) count = sval[size_t(li)];
        else if (auto k = tcb_detail::parse_uint(le)) count = *k;
        else return fail_json(1, "arguments", std::format("region {}: extent '{}' is neither a literal nor a parameter", p.name, le));
        if (count > (uint64_t(64) << 20) / std::max<size_t>(1, p.elem_size)) return fail_json(1, "arguments", std::format("region {}: {} elements is too large", p.name, count));
        bufs[i].alloc(size_t(count) * p.elem_size);
        uint8_t* b = bufs[i].p;
        if (int(i) == path_region) {
            std::memcpy(b, relpath.data(), relpath.size());
        } else if (!p.is_mut) {
            for (size_t k = 0; k < count; ++k) {
                if (p.elem_type == "f64") {
                    const double v = 1.0 + 0.5 * double(k);
                    std::memcpy(b + 8 * k, &v, 8);
                } else if (p.elem_type == "f32") {
                    const float v = 1.0f + 0.5f * float(k % 4096);
                    std::memcpy(b + 4 * k, &v, 4);
                } else if (p.elem_type == "u8" || p.elem_type == "i8") {
                    b[k] = uint8_t('a' + k % 26);
                } else if (p.elem_size == 8) {
                    const uint64_t v = k;
                    std::memcpy(b + 8 * k, &v, 8);
                }
            }
        }
        gargs.push_back(GenericArg::region_bytes(b, p.elem_size, size_t(count), p.is_mut, std::max<uint32_t>(64, p.req_align)));
    }
    CapPolicy pol;
    pol.allowed_caps = *allowed;
    if (!sandbox.empty()) pol.fs_sandbox_root = sandbox;
    pol.capture_stdio = true;
    pol.cli_args = cli;
    pol.env_overrides = envs;
    pol.env_allowlist = env_pass;
    if (max_io_mb) pol.max_io_bytes = *max_io_mb ? (*max_io_mb << 20) : UINT64_MAX;
    if (max_io_ops) pol.max_io_ops = *max_io_ops ? *max_io_ops : UINT64_MAX;
    if (max_alloc_mb) pol.max_alloc_bytes = *max_alloc_mb ? (*max_alloc_mb << 20) : UINT64_MAX;
    if (max_threads) pol.max_parallel_threads = uint32_t(*max_threads);
    for (const auto& [slot, f] : ffis) pol.ffi_table[size_t(slot)] = f;
    if (trace) pol.trace = &*trace;  // Phase 4.7C
    if (!stdin_file.empty() && !(trace && trace->replay)) {  // a replay answers cap.stdio_read from the log
        // Phase 4.4.5: a regular file of at most 64 MiB (no FIFO / device / directory that blocks or never ends), read
        // completely (a read error is reported, never a silently truncated stdin)
        constexpr uintmax_t kStdinFileMax = uintmax_t(64) << 20;
        std::error_code fec;
        if (!std::filesystem::is_regular_file(stdin_file, fec) || fec) {
            return fail_json(1, "--stdin-file", std::format("'{}' is not a regular file", stdin_file));
        }
        const uintmax_t fsz = std::filesystem::file_size(stdin_file, fec);
        if (fec || fsz > kStdinFileMax) {
            return fail_json(1, "--stdin-file", std::format("'{}' exceeds the 64 MiB limit or has no size", stdin_file));
        }
        std::ifstream sf(stdin_file, std::ios::binary);
        if (!sf) return fail_json(1, "--stdin-file", std::format("cannot read '{}'", stdin_file));
        pol.stdin_data.assign(std::istreambuf_iterator<char>(sf), std::istreambuf_iterator<char>());
        if (sf.bad() || pol.stdin_data.size() > kStdinFileMax) {
            return fail_json(1, "--stdin-file", std::format("read error on '{}'", stdin_file));
        }
    }
    WatchdogConfig wc;
    wc.deadline_ms = trace && trace->replay ? 0 : timeout_ms;  // a replay trips the watchdog where the recording did
    std::string argline;
    for (size_t i = 0; i < np; ++i) {
        const auto& p = c.params[i];
        argline += argline.empty() ? "" : ", ";
        if (p.is_region) argline += std::format("{}[{}]{}", p.name, gargs[i].count, int(i) == path_region ? std::format("=\"{}\"", relpath) : "");
        else if (p.type_text == "f64") argline += std::format("{}={}", p.name, std::bit_cast<double>(sval[i]));
        else argline += std::format("{}={}", p.name, sval[i]);
    }
    out(std::format("  [policy]    --allow {}{}{}  (effective caps = granted & allowed = {})", allow_given ? cap_mask_text(*allowed) : std::string("(none given)"),
                    sandbox.empty() ? std::string() : "  --sandbox " + sandbox, timeout_ms ? std::format("  --timeout-ms {}", timeout_ms) : std::string(),
                    cap_mask_text(c.granted_caps & *allowed)));
    out(std::format("  [args]      {}", argline));
    // ---- 7: supervised execution (Phase 4.7C: under the fault-attribution guard) ------------------------------------
    std::vector<FunctionSpan> fspans = P->fn_spans;
    if (fspans.empty()) fspans.push_back(FunctionSpan{P->kernel.unit_name, 0, uint32_t(P->kernel.code.size())});
    const aot::JotMap fmap = aot::jotmap_from(P->kernel.unit_name, P->cert.sha256_code, P->kernel.provenance, P->kernel.src_files, fspans, file);
    std::optional<run_fault::Guard> fault_guard;
    fault_guard.emplace(u->address(), u->size(), fmap);
    auto r = ffi_call_wave_supervised(*u, c, gargs, pol, wc);
    fault_guard.reset();
    if (!r) return fail_json(5, "supervised call refused", r.error());
    const std::string& rt = c.ret_type;
    std::string result;
    const bool u64_fail = (rt == "u64" || rt == "i64") && r->value.gpr_bits == UINT64_MAX;
    if (rt == "f64") result = std::format("{}", std::bit_cast<double>(r->value.xmm0_bits));
    else if (rt == "f32") result = std::format("{}", std::bit_cast<float>(uint32_t(r->value.xmm0_bits)));
    else if (rt == "void") result = "void";
    else if (!rt.empty() && rt[0] == 'i') result = std::format("{}", int64_t(r->value.gpr_bits));
    else result = std::format("{}", r->value.gpr_bits);
    const CapTelemetry& io = r->io;
    const WatchdogReport& w = r->watchdog;
    int code = !io.last_error.empty() ? 6 : w.tripped ? 7 : 0;
    // ---- Phase 4.7C: write the JOT-TRACE/1 log, or check the replay against it --------------------------------------
    std::string trace_note, replay_verdict;
    if (trace && !trace->replay) {
        if (w.tripped && trace->watchdog_seq == UINT64_MAX) {  // first seen after the last gate call
            trace->watchdog_seq = trace->seq;
            trace->watchdog_reason = uint8_t(w.reason);
        }
        trace->result_gpr = r->value.gpr_bits;
        trace->result_xmm = r->value.xmm0_bits;
        trace->stdout_sha = sha256(std::string_view(io.stdout_captured));
        trace->stderr_sha = sha256(std::string_view(io.stderr_captured));
        trace->watchdog_tripped = w.tripped;
        trace->exit_code = uint8_t(code);
        const std::string img = cap_trace_serialize(*trace);
        std::ofstream lf(record_path, std::ios::binary | std::ios::trunc);
        lf.write(img.data(), std::streamsize(img.size()));
        lf.close();
        if (!lf) return fail_json(1, "record", std::format("cannot write '{}'", record_path));
        trace_note = std::format("{} capability call(s) -> {} ({} B, JOT-TRACE/1, sha256 {}..)", trace->entries.size(), record_path, img.size(),
                                 to_hex(sha256(std::string_view(img))).substr(0, 16));
    } else if (trace) {
        std::string why = trace->divergence;
        if (why.empty() && trace->pos != trace->entries.size()) {
            why = std::format("the replay made {} of the {} recorded capability calls", trace->pos, trace->entries.size());
        }
        if (why.empty() && (r->value.gpr_bits != trace->result_gpr || r->value.xmm0_bits != trace->result_xmm)) why = "the result differs from the recording";
        if (why.empty() && sha256(std::string_view(io.stdout_captured)) != trace->stdout_sha) why = "the captured stdout differs from the recording";
        if (why.empty() && sha256(std::string_view(io.stderr_captured)) != trace->stderr_sha) why = "the captured stderr differs from the recording";
        if (why.empty() && uint8_t(w.tripped) != trace->watchdog_tripped) why = "the watchdog verdict differs from the recording";
        if (why.empty() && uint8_t(code) != trace->exit_code) why = "the exit code differs from the recording";
        replay_verdict = why.empty() ? std::string("BIT-IDENTICAL") : "DIVERGED: " + why;
        trace_note = std::format("{} of {} recorded capability call(s) replayed from {}, no host side effects: {}", trace->pos, trace->entries.size(),
                                 replay_path, replay_verdict);
        if (!why.empty()) code = 8;
    }
    if (json) {
        JArr outs;
        for (size_t i = 0; i < np; ++i) {
            if (!c.params[i].is_region || !c.params[i].is_mut) continue;
            const std::string_view sv(reinterpret_cast<const char*>(bufs[i].p), std::min<size_t>(bufs[i].bytes, 64));
            outs.add(JObj().add("region", jstr(c.params[i].name)).add("bytes", jnum(uint64_t(bufs[i].bytes))).add("head_hex", jstr(bytes_hex(sv))).str());
        }
        jot_io::println("{}", JObj()
                                  .add("schema", jstr("jot.run/1"))
                                  .add("file", jstr(file))
                                  .add("unit", jstr(P->kernel.unit_name))
                                  .add("cert_schema", jstr(kCertSchema))
                                  .add("cert_digest", jstr(to_hex(P->cert.cert_digest)))
                                  .add("hybrid_schema", jstr(kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' '))))
                                  .add("hybrid_verdict", jstr(H.rep.verdict()))
                                  .add("granted_caps", jstr(cap_mask_text(c.granted_caps)))
                                  .add("allowed_caps", jstr(cap_mask_text(*allowed)))
                                  .add("arguments", jstr(argline))
                                  .add("result", jstr(result))
                                  .add("result_is_u64_max", jbool(u64_fail))
                                  .add("stdout_bytes", jnum(uint64_t(io.stdout_captured.size())))
                                  .add("stdout_hex", jstr(bytes_hex(io.stdout_captured, 4096)))
                                  .add("stdout_text", jstr(bytes_text(io.stdout_captured, 4096)))
                                  .add("stderr_bytes", jnum(uint64_t(io.stderr_captured.size())))
                                  .add("stderr_text", jstr(bytes_text(io.stderr_captured, 4096)))
                                  .add("io_ops", jnum(io.io_ops))
                                  .add("io_bytes", jnum(io.io_bytes))
                                  .add("last_error", jstr(io.last_error))
                                  .add("last_error_code", jnum(io.last_error_code))  // Phase 4.7C: cap.last_error() word
                                  .add("last_error_kind", jstr(cap_err_kind_name(uint32_t(io.last_error_code >> 32))))
                                  .add("trace", trace ? JObj()
                                                            .add("mode", jstr(trace->replay ? "replay" : "record"))
                                                            .add("path", jstr(trace->replay ? replay_path : record_path))
                                                            .add("calls", jnum(uint64_t(trace->entries.size())))
                                                            .add("verdict", trace->replay ? jstr(replay_verdict) : std::string("null"))
                                                            .str()
                                                      : std::string("null"))
                                  .add("watchdog", JObj()
                                                       .add("tripped", jbool(w.tripped))
                                                       .add("reason", jstr(watchdog_reason_name(w.reason)))
                                                       .add("elapsed_us", jnum(w.elapsed_us))
                                                       .add("deadline_ms", jnum(timeout_ms))
                                                       .str())
                                  .add("outputs", outs.str())
                                  .add("exit_code", jnum(code))
                                  .str());
        return code;
    }
    jot_io::println("  [result]    {}{}", result, u64_fail ? "  (u64_max: the unit reports a failed capability operation)" : "");
    for (size_t i = 0; i < np; ++i) {
        if (!c.params[i].is_region || !c.params[i].is_mut) continue;
        const std::string_view sv(reinterpret_cast<const char*>(bufs[i].p), bufs[i].bytes);
        jot_io::println("  [out]       {} ({} B): {}", c.params[i].name, bufs[i].bytes, bytes_hex(sv, 32));
    }
    jot_io::println("  [stdout]    {} B captured", io.stdout_captured.size());
    if (!io.stdout_captured.empty()) {
        jot_io::println("              hex : {}", bytes_hex(io.stdout_captured));
        jot_io::println("              text: \"{}\"", bytes_text(io.stdout_captured));
    }
    if (!io.stderr_captured.empty()) {
        jot_io::println("  [stderr]    {} B captured", io.stderr_captured.size());
        jot_io::println("              text: \"{}\"", bytes_text(io.stderr_captured));
    }
    jot_io::println("  [io]        io_ops={}  io_bytes={}  last_error={}  last_error_code=0x{:016x} ({})", io.io_ops, io.io_bytes,
                    io.last_error.empty() ? std::string("(none)") : io.last_error, io.last_error_code, cap_err_kind_name(uint32_t(io.last_error_code >> 32)));
    if (!trace_note.empty()) jot_io::println("  [{}]    {}", trace->replay ? "replay" : "record", trace_note);
    jot_io::println("  [watchdog]  tripped={}  reason={}  elapsed={} us{}", w.tripped ? "yes" : "no", watchdog_reason_name(w.reason), w.elapsed_us,
                    timeout_ms ? std::format("  (deadline {} ms)", timeout_ms) : std::string("  (no deadline)"));
    jot_io::println("RESULT: {}", code == 0   ? std::string("OK")
                                  : code == 6 ? std::format("CAPABILITY FAILURE ({})", io.last_error)
                                  : code == 8 ? std::string("REPLAY DIVERGED")
                                              : std::string("WATCHDOG TRIPPED"));
    return code;
}

int cmd_probe(bool json) {
    g_json = json;
    auto p = probe_silicon();
    if (!p) {
        if (json) {
            jot_io::println("{}", JObj().add("schema", jstr("jot.silicon_probe/1")).add("result", jstr("FAILED")).add("error", jstr(p.error())).str());
        } else {
            jot_io::println("probe failed: {}", p.error());
        }
        return 2;
    }
    if (json) {
        jot_io::println("{}", profile_json(*p));
    } else {
        say("jot probe  (Phase 1.2 Live Silicon Physics Auto-Prober, unprivileged Ring 3)");
        print_profile(*p);
    }
    return 0;
}

std::string superopt_json(const SuperoptReport& r, bool recertified, const HybridVerifyReport* wh) {
    JArr cands;
    for (size_t i = 0; i < r.top_candidates.size(); ++i) {
        const SuperoptCandidate& c = r.top_candidates[i];
        cands.add(JObj()
                      .add("selected_as", jstr(c.selected_as))
                      .add("schedule", schedule_json(c.sched))
                      .add("code_bytes", jnum(c.code_bytes))
                      .add("hot_loop_bytes", jnum(c.hot_loop_bytes))
                      .add("uops_per_iter", jnum(uint64_t(c.uops_per_iter)))
                      .add("lb_cyc_per_k", jnum(c.lb_cyc_per_k))
                      .add("predicted_cyc_per_k", jnum(c.sim_cyc_per_k))
                      .add("predicted_flop_per_cyc", jnum(c.predicted_flop_per_cyc))
                      .add("measured_cyc_per_k", jnum(c.measured_cyc_per_k))
                      .add("measured_flop_per_cyc", jnum(c.measured_flop_per_cyc))
                      .add("max_rel_err", jnum(c.max_rel_err))
                      .add("verified", jbool(c.verified))
                      .add("numerics_ok", jbool(c.numerics_ok))
                      .add("hybrid_checked", jbool(c.hybrid_checked))
                      .add("hybrid_verified", jbool(c.hybrid_verified))
                      .add("winner", jbool(int(i) == r.winner_index))
                      .add("note", jstr(c.note))
                      .str());
    }
    return JObj()
        .add("schema", jstr("jot.superopt/1"))
        .add("model", JObj()
                          .add("fma_ports", jnum(r.model.fma_ports))
                          .add("load_ports", jnum(r.model.load_ports))
                          .add("alu_ports", jnum(r.model.alu_ports))
                          .add("uop_width", jnum(r.model.uop_width))
                          .add("fma_lat", jnum(r.model.fma_lat))
                          .add("load_lat", jnum(r.model.load_lat))
                          .add("window", jnum(r.model.window))
                          .str())
        .add("candidates_total", jnum(r.candidates_total))
        .add("candidates_evaluated", jnum(r.candidates_evaluated))
        .add("candidates_pruned", jnum(r.candidates_pruned))
        .add("prune_factor", jnum(r.prune_factor))
        .add("best_sim_cyc_per_k", jnum(r.best_sim_cyc_per_k))
        .add("kc", jnum(uint64_t(r.kc)))
        .add("live_k", jnum(uint64_t(r.live_k)))
        .add("static_ms", jnum(r.static_ms))
        .add("live_ms", jnum(r.live_ms))
        .add("top_candidates", cands.str())
        .add("winner", JObj()
                           .add("schedule", schedule_json(r.winner))
                           .add("plan", jstr(schedule_str(r.winner)))
                           .add("code_size", jnum(uint64_t(r.winner_kernel.code.size())))
                           .add("sha256_code", jstr(to_hex(r.winner_cert.sha256_code)))
                           .add("cert_digest", jstr(to_hex(r.winner_cert.cert_digest)))
                           .add("measured_flop_per_cyc",
                                jnum(r.winner_index >= 0 ? r.top_candidates[size_t(r.winner_index)].measured_flop_per_cyc : 0.0))
                           .add("recertified", jbool(recertified))
                           .add("hybrid", wh ? hybrid_brief_json(*wh) : std::string("null"))
                           .str())
        .str();
}

// =====================================================================================
// Phase 2.5 (Slice 2.5C): standalone AOT live load + generic ARM64 cross-ISA parity (bench "phase2_5")
// =====================================================================================
// A byte buffer whose first byte is `align`-aligned (proof.align / arena.reserve_va contracts); move-only so the aligned
// pointer always refers to the owned storage.
struct AlignedBuf {
    std::vector<uint8_t> raw;
    uint8_t* p = nullptr;
    size_t n = 0;
    explicit AlignedBuf(size_t bytes, size_t align = 64) : raw(bytes + align, 0), n(bytes) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(raw.data());
        p = raw.data() + (align - a % align) % align;
    }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&&) noexcept = default;
    AlignedBuf& operator=(AlignedBuf&&) noexcept = default;
    template <class T>
    T* as() const {
        return reinterpret_cast<T*>(p);
    }
};

// A natively loaded standalone AOT library: LoadLibraryW + GetProcAddress on Windows, dlopen + dlsym on Linux. No linker,
// no import library, no jot runtime: the artifact is self-contained.
class NativeLib {
public:
    NativeLib() = default;
    NativeLib(const NativeLib&) = delete;
    NativeLib& operator=(const NativeLib&) = delete;
    NativeLib(NativeLib&& o) noexcept : h_(std::exchange(o.h_, nullptr)) {}
    NativeLib& operator=(NativeLib&& o) noexcept {
        if (this != &o) {
            close();
            h_ = std::exchange(o.h_, nullptr);
        }
        return *this;
    }
    ~NativeLib() { close(); }
    static std::expected<NativeLib, std::string> open(const std::filesystem::path& p) {
        NativeLib l;
#ifdef _WIN32
        l.h_ = LoadLibraryW(p.wstring().c_str());
        if (!l.h_) return std::unexpected(std::format("LoadLibraryW('{}') failed (error {})", p.string(), GetLastError()));
#else
        l.h_ = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!l.h_) {
            const char* e = dlerror();
            return std::unexpected(std::format("dlopen('{}') failed: {}", p.string(), e ? e : "?"));
        }
#endif
        return l;
    }
    void* sym(const std::string& name) const {
#ifdef _WIN32
        return h_ ? reinterpret_cast<void*>(GetProcAddress(h_, name.c_str())) : nullptr;
#else
        return h_ ? dlsym(h_, name.c_str()) : nullptr;
#endif
    }
    bool close() {
        if (!h_) return true;
#ifdef _WIN32
        const bool ok = FreeLibrary(h_) != 0;
#else
        const bool ok = dlclose(h_) == 0;
#endif
        h_ = nullptr;
        return ok;
    }
    static constexpr const char* loader() {
#ifdef _WIN32
        return "LoadLibraryW + GetProcAddress";
#else
        return "dlopen + dlsym";
#endif
    }

private:
#ifdef _WIN32
    HMODULE h_ = nullptr;
#else
    void* h_ = nullptr;
#endif
};

// The native shared-library format of the host (.dll on Windows, .so on Linux).
#ifdef _WIN32
inline constexpr aot::Format kNativeLibFormat = aot::Format::PeDll;
inline constexpr const char* kNativeLibExt = ".dll";
#else
inline constexpr aot::Format kNativeLibFormat = aot::Format::ElfSo;
inline constexpr const char* kNativeLibExt = ".so";
#endif

template <class F>
F native_fn(void* p) {
    return reinterpret_cast<F>(p);
}

// Magic / header facts of an emitted artifact ("" when well-formed for (fmt, arch)).
std::string artifact_header_check(std::span<const uint8_t> b, aot::Format fmt, aot::Arch arch) {
    auto u16 = [&](size_t o) { return o + 2 <= b.size() ? uint32_t(b[o]) | uint32_t(b[o + 1]) << 8 : 0u; };
    auto u32 = [&](size_t o) { return o + 4 <= b.size() ? u16(o) | u16(o + 2) << 16 : 0u; };
    switch (fmt) {
        case aot::Format::CoffObj:
            return u16(0) == 0x8664 ? "" : "COFF machine != IMAGE_FILE_MACHINE_AMD64";
        case aot::Format::PeDll: {
            if (b.size() < 0x40 || b[0] != 'M' || b[1] != 'Z') return "missing MZ";
            const size_t pe = u32(0x3C);
            if (u32(pe) != 0x00004550u) return "missing PE\\0\\0";
            if (u16(pe + 4) != 0x8664) return "PE machine != AMD64";
            if ((u16(pe + 22) & 0x2000) == 0) return "IMAGE_FILE_DLL not set";
            return "";
        }
        case aot::Format::ElfObj:
        case aot::Format::ElfSo: {
            if (b.size() < 64 || b[0] != 0x7F || b[1] != 'E' || b[2] != 'L' || b[3] != 'F') return "missing \\x7fELF";
            if (b[4] != 2 || b[5] != 1) return "not ELFCLASS64 / ELFDATA2LSB";
            if (u16(16) != (fmt == aot::Format::ElfSo ? 3u : 1u)) return "e_type mismatch";
            if (u16(18) != (arch == aot::Arch::Arm64 ? 183u : 62u)) return "e_machine mismatch";
            return "";
        }
        case aot::Format::PeExe: {
            if (b.size() < 0x40 || b[0] != 'M' || b[1] != 'Z') return "missing MZ";
            const size_t pe = u32(0x3C);
            if (u32(pe) != 0x00004550u || u16(pe + 4) != 0x8664) return "not a PE image for AMD64";
            if (u32(pe + 8) != 0) return "TimeDateStamp is not zero";
            if ((u16(pe + 22) & 0x2002) != 0x0002) return "not an executable image (or IMAGE_FILE_DLL set)";
            if (u16(pe + 24 + 68) != 3) return "subsystem is not WINDOWS_CUI";
            if ((u16(pe + 24 + 70) & 0x0560) != 0x0560) return "HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT | NO_SEH not set";
            return "";
        }
        case aot::Format::ElfExe: {
            if (b.size() < 64 || b[0] != 0x7F || b[1] != 'E' || b[2] != 'L' || b[3] != 'F' || b[4] != 2 || b[5] != 1) return "not a little-endian ELF64 file";
            if (u16(16) != 3 || u16(18) != 62) return "not ET_DYN for EM_X86_64";
            for (size_t i = 0; i < u16(56); ++i) {
                const size_t ph = u32(32) + i * u16(54);
                const uint32_t type = u32(ph), flags = u32(ph + 4);
                if (type == 3) return "PT_INTERP in a static executable";
                if (type == 2) {  // Phase 4.6B static PIE: flags only, nothing to load, bind or relocate
                    const size_t at = u32(ph + 8);
                    if (u32(ph + 32) != 48 || at + 48 > b.size() || (flags & 2) != 0) return "PT_DYNAMIC is not the flag table of a static PIE";
                    if (u32(at) != 30 || u32(at + 16) != 0x6FFFFFFBu || (u32(at + 24) & 0x08000000u) == 0 || u32(at + 32) != 0) return "dynamic entries other than DT_FLAGS / DT_FLAGS_1 (DF_1_PIE)";
                }
                if (type == 1 && (flags & 3) == 3) return "a writable and executable PT_LOAD";
                if (type == 0x6474E551u && (flags & 1) != 0) return "executable stack";
            }
            return "";
        }
    }
    return "unknown format";
}

// =====================================================================================
// Phase S1: standalone executables run as independent OS processes (bench "phase_s1")
// =====================================================================================
#ifdef _WIN32
inline constexpr aot::Format kNativeExeFormat = aot::Format::PeExe;
inline constexpr const char* kNativeExeExt = ".exe";
#else
inline constexpr aot::Format kNativeExeFormat = aot::Format::ElfExe;
inline constexpr const char* kNativeExeExt = "";
#endif

struct ChildRun {
    uint32_t exit_code = 0;
    std::string out;  // stdout
};

// Runs `exe` with working directory `dir` and the given arguments (none may contain '"'), an empty stdin and captured
// stdout (at most one pipe buffer: the examples print a line). A child still alive after 30 s is killed and reported.
std::expected<ChildRun, std::string> run_child(const std::filesystem::path& exe, const std::filesystem::path& dir, const std::vector<std::string>& args) {
    constexpr int kTimeoutMs = 30000;
    ChildRun r;
#ifdef _WIN32
    struct Handle {
        HANDLE h = nullptr;
        Handle() = default;
        Handle(const Handle&) = delete;
        Handle& operator=(const Handle&) = delete;
        ~Handle() { close(); }
        void close() {
            if (h != nullptr && h != INVALID_HANDLE_VALUE) CloseHandle(h);
            h = nullptr;
        }
    };
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    Handle rd, wr, nul, proc, thread;
    if (!CreatePipe(&rd.h, &wr.h, &sa, 1u << 16) || !SetHandleInformation(rd.h, HANDLE_FLAG_INHERIT, 0)) {
        return std::unexpected(std::format("CreatePipe failed (error {})", GetLastError()));
    }
    nul.h = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    if (nul.h == INVALID_HANDLE_VALUE) return std::unexpected(std::format("cannot open NUL (error {})", GetLastError()));
    std::wstring cmd = L"\"" + exe.wstring() + L"\"";
    for (const std::string& a : args) cmd += L" \"" + std::filesystem::path(a).wstring() + L"\"";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul.h;
    si.hStdOutput = wr.h;
    si.hStdError = wr.h;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, dir.c_str(), &si, &pi)) {
        return std::unexpected(std::format("CreateProcessW failed (error {})", GetLastError()));
    }
    proc.h = pi.hProcess;
    thread.h = pi.hThread;
    wr.close();
    if (WaitForSingleObject(proc.h, DWORD(kTimeoutMs)) != WAIT_OBJECT_0) {
        TerminateProcess(proc.h, 1);
        WaitForSingleObject(proc.h, INFINITE);
        return std::unexpected(std::string("timed out"));
    }
    DWORD code = 0;
    if (!GetExitCodeProcess(proc.h, &code)) return std::unexpected(std::string("GetExitCodeProcess failed"));
    r.exit_code = code;
    char buf[4096];
    for (DWORD n = 0; ReadFile(rd.h, buf, DWORD(sizeof(buf)), &n, nullptr) && n > 0;) r.out.append(buf, n);
#else
    std::vector<char*> argv;
    std::string exe_s = exe.string();
    std::vector<std::string> own = args;
    argv.push_back(exe_s.data());
    for (std::string& a : own) argv.push_back(a.data());
    argv.push_back(nullptr);
    char* const envp[] = {nullptr};
    int fds[2] = {-1, -1};
    if (pipe2(fds, O_CLOEXEC) != 0) return std::unexpected(std::format("pipe2 failed: {}", std::strerror(errno)));
    const pid_t pid = fork();
    if (pid == 0) {  // async-signal-safe calls only
        const int null = ::open("/dev/null", O_RDWR);
        if (null < 0 || dup2(null, 0) < 0 || dup2(fds[1], 1) < 0 || dup2(null, 2) < 0 || chdir(dir.c_str()) != 0) _exit(125);
        execve(argv[0], argv.data(), envp);
        _exit(125);
    }
    ::close(fds[1]);
    if (pid < 0) {
        ::close(fds[0]);
        return std::unexpected(std::format("fork failed: {}", std::strerror(errno)));
    }
    int status = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kTimeoutMs);
    bool timed_out = false;
    for (pid_t w = 0; (w = waitpid(pid, &status, timed_out ? 0 : WNOHANG)) != pid;) {
        if (w < 0 && errno != EINTR) {
            ::close(fds[0]);
            return std::unexpected(std::format("waitpid failed: {}", std::strerror(errno)));
        }
        if (!timed_out && std::chrono::steady_clock::now() > deadline) {
            timed_out = true;
            kill(pid, SIGKILL);
        } else if (!timed_out) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }
    char buf[4096];
    for (ssize_t n = 0; (n = ::read(fds[0], buf, sizeof(buf))) > 0 || (n < 0 && errno == EINTR);) {
        if (n > 0) r.out.append(buf, size_t(n));
    }
    ::close(fds[0]);
    if (timed_out) return std::unexpected(std::string("timed out"));
    if (!WIFEXITED(status)) return std::unexpected(std::format("killed by signal {}", WIFSIGNALED(status) ? WTERMSIG(status) : 0));
    r.exit_code = uint32_t(WEXITSTATUS(status));
#endif
    return r;
}

struct ExeCase {
    const char* what;
    std::vector<std::string> args;
    uint32_t exit_code;
    std::string out;
    const char* file = nullptr;             // written file to check
    std::optional<std::string> contents{};  // nullopt: must not exist
    bool executable = false;                // written by cap.fs_write_exec: mode 0755 on POSIX
    std::string file_out{};                 // ... and the stdout of running it there
};
struct ExeUnit {
    const char* name;
    std::vector<ExeCase> cases;
};
struct ExeTotals {
    size_t units_passed = 0, runs = 0, runs_passed = 0;
    JArr units;
};

// One certified unit -> native executable of the host in `tmp` (empty: none could be created) -> every case as a child process.
void bench_exe_unit(const std::filesystem::path& examples, const std::filesystem::path& tmp, const ExeUnit& u,
                    const std::function<void(const std::string&)>& line, ExeTotals& T) {
    namespace fs = std::filesystem;
    std::string why = tmp.empty() ? "no temporary directory" : "";
    JArr runs_json;
    size_t ok_runs = 0, bytes = 0, code_bytes = 0;
    std::string grants, digest;
    auto P = run_pipeline((examples / (std::string(u.name) + ".jots")).string());
    if (why.empty() && !P) why = P.error();
    if (why.empty() && !P->ok()) why = "rejected by verify_ir / the Minimal TCB";
    if (why.empty()) {
        const aot::EmitInput in = aot_input_x86(*P, verify_hybrid(P->ir, P->kernel.code, P->cert).verified);
        code_bytes = in.code.size();
        grants = cap_mask_text(in.contract.granted_caps);
        digest = to_hex(in.cert_digest);
        const auto a = aot::emit_binary(in, kNativeExeFormat), b = aot::emit_binary(in, kNativeExeFormat);
        // the verified body is in the image byte for byte, except for the sealed gate slot
        const auto body = in.code.first(in.code.size() - (in.uses_cap_gate ? 8 : 0));
        if (!a || !b) why = !a ? a.error() : b.error();
        else if (a->bytes != b->bytes) why = "two emissions differ";
        else if (std::ranges::search(a->bytes, body).empty()) why = "the verified body is not in the image";
        else why = artifact_header_check(a->bytes, kNativeExeFormat, aot::Arch::X86_64);
        // no library format and no FFI header for a capability unit
        size_t refused = 0;
        for (aot::Format f : {aot::Format::CoffObj, aot::Format::PeDll, aot::Format::ElfObj, aot::Format::ElfSo}) {
            const auto r = aot::emit_binary(in, f);
            refused += !r && r.error().starts_with("aot.requires_pure_unit") ? 1 : 0;
        }
        const auto h = aot::emit_c_header(in);
        const auto rs = aot::emit_rust_ffi(in);
        refused += !h && h.error().starts_with("aot.requires_pure_unit") ? 1 : 0;
        refused += !rs && rs.error().starts_with("aot.requires_pure_unit") ? 1 : 0;
        if (why.empty() && refused != 6) why = "a library format or FFI header accepted a capability unit";
        if (why.empty()) {
            bytes = a->bytes.size();
            const fs::path exe = tmp / (std::string(u.name) + kNativeExeExt);
            if (auto w = write_files_atomically({{exe, std::string(a->bytes.begin(), a->bytes.end())}}, /*executable=*/true); !w) why = w.error();
            for (const ExeCase& c : u.cases) {
                if (!why.empty()) break;
                ++T.runs;
                std::string bad;
                const auto t0 = std::chrono::steady_clock::now();
                const auto r = run_child(exe, tmp, c.args);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (!r) bad = r.error();
                else if (r->exit_code != c.exit_code) bad = std::format("exit code {} != {}", r->exit_code, c.exit_code);
                else if (r->out != c.out) bad = "stdout differs";
                if (bad.empty() && c.file != nullptr) {
                    if (fs::exists(tmp / c.file) != c.contents.has_value()) bad = "output file presence";
                    else if (c.contents) {
                        std::ifstream f(tmp / c.file, std::ios::binary);
                        if (std::string(std::istreambuf_iterator<char>(f), {}) != *c.contents) bad = "output file contents differ";
                    }
                }
#if !defined(_WIN32)
                if (bad.empty() && c.executable) {
                    std::error_code se;
                    const auto mode = fs::status(tmp / c.file, se).permissions() & fs::perms::mask;
                    if (se || mode != fs::perms(0755)) bad = std::format("mode {:04o} != 0755", unsigned(mode));
                    const auto x = bad.empty() ? run_child(tmp / c.file, tmp, {}) : std::unexpected(bad);
                    if (!x) bad = x.error();
                    else if (x->exit_code != 0 || x->out != c.file_out) bad = "the written program does not run as expected";
                }
#endif
                ok_runs += bad.empty() ? 1 : 0;
                line(std::format("   [run]  {:<15} {:<30} exit {}  {:.1f} ms  {}", u.name, c.what, r ? std::format("{}", r->exit_code) : "-", ms,
                                 bad.empty() ? "PASS" : "FAIL: " + bad));
                runs_json.add(JObj()
                                  .add("case", jstr(c.what))
                                  .add("exit_code", r ? jnum(uint64_t(r->exit_code)) : std::string("null"))
                                  .add("expected_exit_code", jnum(uint64_t(c.exit_code)))
                                  .add("stdout_bytes", jnum(uint64_t(r ? r->out.size() : 0)))
                                  .add("ms", jnum(ms))
                                  .add("error", bad.empty() ? std::string("null") : jstr(bad))
                                  .add("passed", jbool(bad.empty()))
                                  .str());
            }
        }
    }
    const bool ok = why.empty() && ok_runs == u.cases.size();
    T.units_passed += ok ? 1 : 0;
    T.runs_passed += ok_runs;
    line(std::format("   [exe]  {:<15} @cap.grant({})  {} B, verified body {} B  {}/{} runs  {}", u.name, grants, bytes, code_bytes, ok_runs,
                     u.cases.size(), ok ? "PASS" : "FAIL"));
    if (!why.empty()) line("          ! " + why);
    T.units.add(JObj()
                    .add("unit", jstr(u.name))
                    .add("granted_caps", jstr(grants))
                    .add("bytes", jnum(uint64_t(bytes)))
                    .add("code_bytes", jnum(uint64_t(code_bytes)))
                    .add("cert_digest", jstr(digest))
                    .add("runs", runs_json.str())
                    .add("error", why.empty() ? std::string("null") : jstr(why))
                    .add("passed", jbool(ok))
                    .str());
}

// A fresh directory for one bench section (empty path: it could not be created).
std::filesystem::path bench_temp_dir(const char* tag) {
    std::error_code ec;
    const auto p = std::filesystem::temp_directory_path(ec) /
                   std::format("jot_{}_{:016x}", tag, splitmix64() ^ uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(p, ec);
    return ec ? std::filesystem::path() : p;
}

// Emits the three CLI examples as native executables of the host and runs them without any jot runtime: stdout, written
// files and exit codes are checked against host-side references.
bool bench_phase_s1(const std::filesystem::path& examples, const std::function<void(const std::string&)>& line, JObj& out) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path tmp = bench_temp_dir("phase_s1");
    const bool tmp_ok = !tmp.empty();

    std::string text = "The quick brown fox jumps over the lazy dog 0123456789 {|}~ `az` \n";
    for (int i = 0; i < 256; ++i) text.push_back(char(i));
    std::string big;  // larger than one 64 KiB hash buffer
    while (big.size() < 100000) big += std::format("{:x}", splitmix64());
    const auto fnv_hex = [](std::string_view s) {
        uint64_t h = 0xcbf29ce484222325ull;
        for (char c : s) h = (h ^ uint8_t(c)) * 0x100000001b3ull;
        return std::format("{:016x}\n", h);
    };
    std::string upper = text;
    for (char& c : upper) c = c >= 'a' && c <= 'z' ? char(c - 32) : c;
    const auto put = [&](const char* name, const std::string& bytes) {
        std::ofstream f(tmp / name, std::ios::binary | std::ios::trunc);
        f.write(bytes.data(), std::streamsize(bytes.size()));
    };
    put("in put.txt", text);  // the blank exercises argument quoting
    put("big.txt", big);
    put("empty.txt", {});

    const ExeUnit units[] = {
        {"cli_hello_jot", {{"no arguments", {}, 0, "hello from standalone jot\n"}, {"ignored argument", {"x"}, 0, "hello from standalone jot\n"}}},
        {"cli_file_hash",
         {{"file", {"in put.txt"}, 0, fnv_hex(text)},
          {"first 64 KiB of a larger file", {"big.txt"}, 0, fnv_hex(std::string_view(big).substr(0, 65536))},
          {"empty file", {"empty.txt"}, 0, fnv_hex({})},
          {"missing argument", {}, 1, ""},
          {"empty argument", {""}, 1, ""},
          {"missing file", {"no such file"}, 2, ""}}},
        {"cli_copy_upper",
         {{"copy", {"in put.txt", "out put.txt"}, 0, "OK\n", "out put.txt", upper},
          {"overwrite with an empty file", {"empty.txt", "out put.txt"}, 0, "OK\n", "out put.txt", std::string()},
          {"missing output argument", {"in put.txt"}, 1, ""},
          {"missing input file", {"no such file", "never.txt"}, 2, "", "never.txt", std::nullopt}}},
    };

    JArr rej_json;
    ExeTotals T;
    for (const ExeUnit& u : units) bench_exe_unit(examples, tmp, u, line, T);

    // units _start cannot enter
    struct Refusal {
        const char* name;
        const char* code;
    };
    size_t rej_passed = 0;
    constexpr Refusal kRefusals[] = {{"dot_f64", "aot.exe_bad_return_type"}, {"axpy_f32", "aot.exe_requires_self_provisioned_params"}};
    for (const Refusal& x : kRefusals) {
        auto P = run_pipeline((examples / (std::string(x.name) + ".jots")).string());
        std::string got = P ? "" : P.error();
        bool ok = P.has_value() && P->ok();
        if (ok) {
            const aot::EmitInput in = aot_input_x86(*P, true);
            for (aot::Format f : {aot::Format::PeExe, aot::Format::ElfExe}) {
                const auto r = aot::emit_binary(in, f);
                got = r ? "emitted" : r.error();
                ok &= got.starts_with(x.code);
            }
        }
        rej_passed += ok ? 1 : 0;
        line(std::format("   [rej]  {:<15} -> {}  {}", x.name, got.substr(0, got.find(':')), ok ? "PASS" : "FAIL"));
        rej_json.add(JObj().add("unit", jstr(x.name)).add("expected", jstr(x.code)).add("error", jstr(got)).add("passed", jbool(ok)).str());
    }
    fs::remove_all(tmp, ec);
    const bool removed = tmp_ok && !fs::exists(tmp, ec);
    const bool ok = T.units_passed == std::size(units) && rej_passed == std::size(kRefusals) && removed;
    line(std::format("   phase_s1: {}/{} standalone {} programs, {}/{} child processes, {}/{} refusals; temporary directory removed: {} -> {}", T.units_passed,
                     std::size(units), aot::format_name(kNativeExeFormat), T.runs_passed, T.runs, rej_passed, std::size(kRefusals), removed ? "yes" : "NO",
                     ok ? "PASS" : "FAIL"));
    out.add("format", jstr(aot::format_name(kNativeExeFormat)))
        .add("runtime", jstr("_start + __jot_cap_dispatch (jot_aot_exe_runtime.hpp): zero CRT / libc, zero external assembler / linker"))
        .add("units", T.units.str())
        .add("units_total", jnum(uint64_t(std::size(units))))
        .add("units_passed", jnum(uint64_t(T.units_passed)))
        .add("runs_total", jnum(uint64_t(T.runs)))
        .add("runs_passed", jnum(uint64_t(T.runs_passed)))
        .add("refusals", rej_json.str())
        .add("temp_dir_removed", jbool(removed))
        .add("passed", jbool(ok));
    return ok;
}

// The multi-file demo: cli_multi_greet.jots + cli_multi_lib.jots (@import), @const tables in the image's read-only data,
// cap.args_count and cap.fs_write_exec, as one standalone executable.
bool bench_phase_s2(const std::filesystem::path& examples, const std::function<void(const std::string&)>& line, JObj& out) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path tmp = bench_temp_dir("phase_s2");
    if (!tmp.empty()) std::ofstream(tmp / "old.sh", std::ios::binary) << std::string(4096, 'x');  // longer than the script, mode 0644
    const std::string said = "This script was written and made executable by jot.\n";
    const std::string script = "#!/bin/sh\necho 'This script was written and made executable by jot.'\n";
    const ExeUnit unit{"cli_multi_greet",
                       {{"0 arguments", {}, 0, "Hello, world!\n"},
                        {"1 argument", {"Ada Lovelace"}, 0, "Hello, Ada Lovelace!\n"},
                        {"2 arguments", {"Ada", "greet.sh"}, 0, "Hello, Ada!\n", "greet.sh", script, true, said},
                        {"2 arguments, existing file", {"Ada", "old.sh"}, 0, "Hello, Ada!\n", "old.sh", script, true, said},
                        {"longest name", {std::string(64, 'n')}, 0, "Hello, " + std::string(64, 'n') + "!\n"},
                        {"name too long", {std::string(65, 'n'), "never.sh"}, 1, "", "never.sh", std::nullopt},
                        {"empty name", {""}, 1, ""},
                        {"empty path", {"Ada", ""}, 3, "Hello, Ada!\n"},
                        {"missing directory", {"Ada", "no such dir/x.sh"}, 4, "Hello, Ada!\n"}}};
    ExeTotals T;
    bench_exe_unit(examples, tmp, unit, line, T);

    // the spliced IR, against the two files
    size_t imports = 0, consts = 0, fns = 0, pool = 0, const_ops = 0;
    bool merged = false;
    std::string why;
    const auto file = examples / (std::string(unit.name) + ".jots");
    const auto whole = load_jots_with_imports(file);
    const auto lib = load_jots_with_imports(examples / "cli_multi_lib.jots");
    if (!whole || !lib) {
        why = !whole ? whole.error().message : lib.error().message;
    } else {
        std::ifstream f(file, std::ios::binary);
        const auto entry = parse_jots(std::string(std::istreambuf_iterator<char>(f), {}));
        if (entry) imports = size_t(std::ranges::count_if(entry->directives, [](const Directive& d) { return d.name == "import"; }));
        for (const Directive& d : whole->directives) {
            consts += d.name == "const" ? 1 : 0;
            fns += d.name == "fn" ? 1 : 0;
        }
        const auto p = build_const_pool(*whole);
        if (p && *p) pool = (*p)->bytes.size();
        const std::string text = format_jots(*whole);
        for (const char* op : {"const.len(", "const.load<"}) {
            for (size_t at = text.find(op); at != text.npos; at = text.find(op, at + 1)) ++const_ops;
        }
        const IrCheckResult unresolved = entry ? verify_ir(*entry) : IrCheckResult{};
        merged = entry && imports == 1 && whole->find("import") == nullptr && whole->directives.size() == entry->directives.size() - 1 + lib->directives.size() &&
                 verify_ir(*whole).ok && !unresolved.ok &&
                 std::ranges::any_of(unresolved.diagnostics, [](const auto& d) { return d.code == "ir.unresolved_import"; });
    }
    line(std::format("   [ir]   {} @import -> self-contained IR: {} @const table(s), const_pool {} B, {} @fn, {} const.len / const.load; unresolved entry "
                     "rejected  {}{}",
                     imports, consts, pool, fns, const_ops, merged ? "PASS" : "FAIL", why.empty() ? "" : ": " + why));
    if (!tmp.empty()) fs::remove_all(tmp, ec);
    const bool removed = !tmp.empty() && !fs::exists(tmp, ec);
#if defined(_WIN32)
    constexpr const char* kMode = "n/a (Windows has no mode bits)";
#else
    constexpr const char* kMode = "0755 checked, script executed";
#endif
    const bool ok = T.units_passed == 1 && merged && removed;
    line(std::format("   phase_s2: {} as {}: {}/{} child processes; cap.fs_write_exec mode: {}; temporary directory removed: {} -> {}", unit.name,
                     aot::format_name(kNativeExeFormat), T.runs_passed, T.runs, kMode, removed ? "yes" : "NO", ok ? "PASS" : "FAIL"));
    out.add("format", jstr(aot::format_name(kNativeExeFormat)))
        .add("units", T.units.str())
        .add("units_total", jnum(uint64_t(1)))
        .add("units_passed", jnum(uint64_t(T.units_passed)))
        .add("runs_total", jnum(uint64_t(T.runs)))
        .add("runs_passed", jnum(uint64_t(T.runs_passed)))
        .add("imports", jnum(uint64_t(imports)))
        .add("const_tables", jnum(uint64_t(consts)))
        .add("const_pool_bytes", jnum(uint64_t(pool)))
        .add("functions", jnum(uint64_t(fns)))
        .add("self_contained_ir", jbool(merged))
        .add("fs_write_exec_mode", jstr(kMode))
        .add("temp_dir_removed", jbool(removed))
        .add("passed", jbool(ok));
    return ok;
}

// Phase 4.7.5A: Stage 1 keeps its extended start-up code and dispatchers (START_EXT_*, DISPATCH_EXT_*) in .rodata as the LZ77
// stream that emit_blob (emit_lz, stage1/emit_exe.jots) decodes into an image; the raw basic blob of the same system
// (START_* / DISPATCH_*) is its dictionary. u64 header = number of token bytes, then tokens
//   t < 64          t + 1 literal bytes follow
//   64 <= t < 128   copy (t & 63) + 3 bytes from d + 1 bytes back in the output, d = the next byte
//   t >= 128        copy (t & 127) + 3 bytes; d = the next 2 bytes (little-endian): d < 32768 from d bytes back in the
//                   output, else from byte d - 32768 of the dictionary on
// and zero padding to whole u64 words. nullopt for a malformed stream (truncated token, source outside output or dictionary).
static std::optional<std::vector<uint8_t>> stage1_lz_unpack(std::span<const uint8_t> s, std::span<const uint8_t> dict) {
    if (s.size() < 8 || s.size() % 8 != 0) return std::nullopt;
    uint64_t n = 0;
    for (size_t i = 0; i < 8; ++i) n |= uint64_t(s[i]) << (8 * i);
    if (n > s.size() - 8 || s.size() - 8 - n >= 8) return std::nullopt;
    if (!std::ranges::all_of(s.subspan(8 + n), [](uint8_t c) { return c == 0; })) return std::nullopt;
    const auto in = s.subspan(8, n);
    std::vector<uint8_t> out;
    for (size_t p = 0; p < in.size();) {
        const uint8_t t = in[p];
        if (t < 64) {
            if (in.size() - p - 1 < size_t(t) + 1) return std::nullopt;
            out.insert(out.end(), in.begin() + ptrdiff_t(p + 1), in.begin() + ptrdiff_t(p + 2 + t));
            p += size_t(t) + 2;
            continue;
        }
        const bool longd = t >= 128;
        if (in.size() - p - 1 < (longd ? 2u : 1u)) return std::nullopt;
        const size_t len = size_t(t & (longd ? 127 : 63)) + 3;
        const size_t d = longd ? (size_t(in[p + 1]) | (size_t(in[p + 2]) << 8)) : size_t(in[p + 1]) + 1;
        p += longd ? 3 : 2;
        if (longd && d >= 32768) {
            if (d - 32768 > dict.size() || dict.size() - (d - 32768) < len) return std::nullopt;
            out.insert(out.end(), dict.begin() + ptrdiff_t(d - 32768), dict.begin() + ptrdiff_t(d - 32768 + len));
            continue;
        }
        if (d == 0 || d > out.size()) return std::nullopt;
        for (size_t k = 0; k < len; ++k) out.push_back(out[out.size() - d]);
    }
    return out;
}

// The self-hosted compiler: jot (Stage 0) -> jotc1, then jotc1 -> jotc2 -> jotc3 from the same stage1/jotc.jots, with
// jotc2 == jotc3 byte for byte. jotc2 also emits the other system's format (as jotc3 does) and compiles the CLI examples,
// which must behave exactly like the executables Stage 0 emits for them.
bool bench_phase_s3(const std::filesystem::path& examples, const std::function<void(const std::string&)>& line, JObj& out) {
    namespace fs = std::filesystem;
    using Clock = std::chrono::steady_clock;
    std::error_code ec;
    const fs::path tmp = bench_temp_dir("phase_s3");
    const fs::path root = fs::absolute(examples, ec).lexically_normal();
    const fs::path source = (root.has_filename() ? root : root.parent_path()).parent_path() / "stage1" / "jotc.jots";
    const aot::Format other = kNativeExeFormat == aot::Format::PeExe ? aot::Format::ElfExe : aot::Format::PeExe;
    const std::string ext = kNativeExeExt;
    const auto ms_since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const auto hash = [](const std::string& b) { return b.empty() ? std::string() : to_hex(sha256(std::string_view(b))); };
    const auto load = [&](const std::string& name) { return read_file(tmp / name).value_or(""); };

    // Stage 0: the whole pipeline (verify_ir, JOT-CERT, JOT-HYBRID), then the executable `name`.
    const auto stage0 = [&](const fs::path& jots, const std::string& name) -> std::expected<Pipeline, std::string> {
        auto P = run_pipeline(jots);
        if (!P) return P;
        if (!P->ok()) return std::unexpected(std::string("rejected by verify_ir / the Minimal TCB"));
        const auto a = aot::emit_binary(aot_input_x86(*P, verify_hybrid(P->ir, P->kernel.code, P->cert).verified), kNativeExeFormat);
        if (!a) return std::unexpected(a.error());
        if (auto w = write_files_atomically({{tmp / name, std::string(a->bytes.begin(), a->bytes.end())}}, /*executable=*/true); !w) {
            return std::unexpected(w.error());
        }
        return P;
    };
    // `compiler` <jots> <name> <format>: an empty string, or why it failed.
    const auto compile = [&](const std::string& compiler, const fs::path& jots, const std::string& name, aot::Format format) -> std::string {
        const auto r = run_child(tmp / compiler, tmp, {jots.string(), name, aot::format_name(format)});
        if (!r) return std::format("{}: {}", compiler, r.error());
        const std::string bytes = load(name);
        if (r->exit_code != 0 || r->out != std::format("BUILT {} ({} B)\n", name, bytes.size())) {
            return std::format("{} {}: exit {} ({})", compiler, name, r->exit_code, r->out.substr(0, r->out.find('\n')));
        }
        const auto* b = reinterpret_cast<const uint8_t*>(bytes.data());
        const std::string bad = artifact_header_check({b, bytes.size()}, format, aot::Arch::X86_64);
#if !defined(_WIN32)
        const auto mode = fs::status(tmp / name, ec).permissions() & fs::perms::mask;
        if (mode != fs::perms(0755)) return std::format("{}: mode {:04o} != 0755", name, unsigned(mode));
#endif
        return bad.empty() ? "" : std::format("{}: {}", name, bad);
    };

    std::string why = tmp.empty() ? "no temporary directory" : "";
    const std::string jotc[3] = {"jotc1" + ext, "jotc2" + ext, "jotc3" + ext};
    double ms[3] = {};
    size_t functions = 0, pool = 0;
    bool runtime_ok = false;
    if (why.empty()) {
        const auto t0 = Clock::now();
        const auto P = stage0(source, jotc[0]);
        ms[0] = ms_since(t0);
        if (!P) {
            why = "stage1/jotc.jots: " + P.error();
        } else {
            // the dispatchers stage1/runtime_x64.jots embeds are the ones Stage 0 assembles for every capability
            functions = P->ir.count("fn");
            const auto tables = build_const_pool(P->ir);
            runtime_ok = tables && *tables;
            if (runtime_ok) pool = (*tables)->bytes.size();
            for (const aot::exe::Os os : {aot::exe::Os::Windows, aot::exe::Os::Linux}) {
                aot::exe::Asm d;
                aot::exe::emit_dispatch(d, os, aot::exe::stage1_basic_config());
                runtime_ok = runtime_ok && d.resolve();
                d.b.resize((d.b.size() + 7) / 8 * 8, 0xCC);
                const ConstTable* t = runtime_ok ? (*tables)->find(os == aot::exe::Os::Windows ? "DISPATCH_WIN" : "DISPATCH_LINUX") : nullptr;
                runtime_ok = t != nullptr && std::ranges::equal(std::span((*tables)->bytes).subspan(t->offset, t->size), d.b);
                // Phase 4.4B: the extended dispatcher (every operation 9..53), padded with int3 to a 64-byte line
                aot::exe::Asm x;
                aot::exe::emit_dispatch(x, os, aot::exe::stage1_ext_config());
                runtime_ok = runtime_ok && x.resolve();
                // Phase 4.7.5A: Stage 1 keeps it as the LZ77 stream its emit_blob (emit_lz) decodes; the decoded bytes are compared
                const ConstTable* e = runtime_ok ? (*tables)->find(os == aot::exe::Os::Windows ? "DISPATCH_EXT_WIN" : "DISPATCH_EXT_LINUX") : nullptr;
                const auto unpacked = e != nullptr ? stage1_lz_unpack(std::span((*tables)->bytes).subspan(e->offset, e->size),
                                                                      std::span((*tables)->bytes).subspan(t->offset, t->size))
                                                   : std::optional<std::vector<uint8_t>>{};
                runtime_ok = unpacked.has_value() && unpacked->size() >= x.b.size() && unpacked->size() % 64 == 0 &&
                             std::ranges::equal(std::span(*unpacked).first(x.b.size()), x.b) &&
                             std::ranges::all_of(std::span(*unpacked).subspan(x.b.size()), [](uint8_t c) { return c == 0xCC; }) &&
                             unpacked->size() - x.b.size() < 64;
            }
            if (!runtime_ok) why = "stage1/runtime_x64.jots / emit_exe.jots: DISPATCH_* is not the code of jot_aot_exe_runtime.hpp";
        }
    }
    for (int i = 1; i < 3 && why.empty(); ++i) {
        const auto t0 = Clock::now();
        why = compile(jotc[i - 1], source, jotc[i], kNativeExeFormat);
        ms[i] = ms_since(t0);
    }
    if (why.empty()) why = compile(jotc[1], source, "cross2", other);
    if (why.empty()) why = compile(jotc[2], source, "cross3", other);
    std::string sha[3];
    size_t bytes[3] = {};
    for (int i = 0; i < 3; ++i) {
        const std::string b = load(jotc[i]);
        bytes[i] = b.size();
        sha[i] = hash(b);
        if (!b.empty()) line(std::format("   [boot] {:<9} {:>7} B  {:>8.1f} ms  sha256 {}", jotc[i], b.size(), ms[i], sha[i]));
    }
    const std::string cross = hash(load("cross2"));
    const bool fixed = !sha[1].empty() && sha[1] == sha[2], cross_ok = !cross.empty() && cross == hash(load("cross3"));
    line(std::format("   [boot] SHA-256(jotc2) == SHA-256(jotc3): {}; {} from jotc2 / jotc3: {} {}", fixed ? "yes" : "NO", aot::format_name(other),
                     cross_ok ? "identical" : "DIFFERENT", cross));

    // the CLI examples: compiled by jotc2 and by Stage 0, run on the same inputs
    struct Case {
        const char* unit;
        std::vector<std::vector<std::string>> runs;  // "out.txt" is the file a run may write
    };
    const Case cases[] = {
        {"cli_hello_jot", {{}, {"x"}}},
        {"cli_file_hash", {{"in put.txt"}, {"empty.txt"}, {}, {""}, {"no such file"}}},
        {"cli_copy_upper", {{"in put.txt", "out.txt"}, {"empty.txt", "out.txt"}, {"in put.txt"}, {"no such file", "out.txt"}}},
        {"cli_multi_greet", {{}, {"Ada Lovelace"}, {"Ada", "out.txt"}, {std::string(65, 'n'), "out.txt"}, {"Ada", "no such dir/x.sh"}}},
    };
    if (!tmp.empty()) {
        std::string text = "The quick brown fox jumps over the lazy dog {|}~ `az` \n";
        for (int i = 0; i < 70000; ++i) text.push_back(char(i * 31 >> 3));
        std::ofstream(tmp / "in put.txt", std::ios::binary) << text;
        std::ofstream(tmp / "empty.txt", std::ios::binary) << "";
    }
    size_t units_passed = 0, runs = 0, runs_passed = 0;
    JArr units_json;
    for (const Case& c : cases) {
        std::string bad = why.empty() ? "" : "no self-hosted compiler";
        const std::string unit = c.unit, exe[2] = {unit + "_stage0" + ext, unit + "_jotc2" + ext};
        const fs::path jots = root / (unit + ".jots");
        if (bad.empty()) {
            const auto P = stage0(jots, exe[0]);
            bad = P ? compile(jotc[1], jots, exe[1], kNativeExeFormat) : P.error();
        }
        size_t ok_runs = 0;
        for (const auto& args : c.runs) {
            ++runs;
            if (!bad.empty()) continue;
            struct Seen {
                uint32_t exit_code;
                std::string out, file;
                fs::perms mode;
                bool operator==(const Seen&) const = default;
            } seen[2];
            for (int k = 0; k < 2 && bad.empty(); ++k) {
                fs::remove(tmp / "out.txt", ec);
                const auto r = run_child(tmp / exe[k], tmp, args);
                if (!r) bad = r.error();
                else seen[k] = {r->exit_code, r->out, load("out.txt"), fs::status(tmp / "out.txt", ec).permissions()};
            }
            if (bad.empty() && seen[0] != seen[1]) bad = std::format("run {}: Stage 0 exit {} / jotc2 exit {}, or stdout / file differ", ok_runs + 1, seen[0].exit_code, seen[1].exit_code);
            ok_runs += bad.empty() ? 1 : 0;
        }
        runs_passed += ok_runs;
        units_passed += bad.empty() ? 1 : 0;
        const size_t size = load(exe[1]).size();
        line(std::format("   [exe]  {:<15} compiled by jotc2: {} B  {}/{} runs like Stage 0  {}", unit, size, ok_runs, c.runs.size(), bad.empty() ? "PASS" : "FAIL: " + bad));
        units_json.add(JObj()
                           .add("unit", jstr(unit))
                           .add("bytes", jnum(uint64_t(size)))
                           .add("runs_total", jnum(uint64_t(c.runs.size())))
                           .add("runs_passed", jnum(uint64_t(ok_runs)))
                           .add("error", bad.empty() ? std::string("null") : jstr(bad))
                           .add("passed", jbool(bad.empty()))
                           .str());
    }
    if (!tmp.empty()) fs::remove_all(tmp, ec);
    const bool removed = !tmp.empty() && !fs::exists(tmp, ec);
    const bool ok = why.empty() && runtime_ok && fixed && cross_ok && units_passed == std::size(cases) && removed;
    if (!why.empty()) line("          ! " + why);
    line(std::format("   phase_s3: {} @fn, {} bootstrap {}; {}/{} examples ({}/{} runs); temporary directory removed: {} -> {}", functions,
                     aot::format_name(kNativeExeFormat), fixed ? "converged" : "DID NOT CONVERGE", units_passed, std::size(cases), runs_passed, runs,
                     removed ? "yes" : "NO", ok ? "PASS" : "FAIL"));
    JArr stages;
    for (int i = 0; i < 3; ++i) {
        stages.add(JObj().add("name", jstr(jotc[i])).add("bytes", jnum(uint64_t(bytes[i]))).add("sha256", jstr(sha[i])).add("ms", jnum(ms[i])).str());
    }
    out.add("format", jstr(aot::format_name(kNativeExeFormat)))
        .add("functions", jnum(uint64_t(functions)))
        .add("const_pool_bytes", jnum(uint64_t(pool)))
        .add("stages", stages.str())
        .add("fixed_point", jbool(fixed))
        .add("cross_format", jstr(aot::format_name(other)))
        .add("cross_sha256", jstr(cross))
        .add("cross_deterministic", jbool(cross_ok))
        .add("runtime_tables_match_stage0", jbool(runtime_ok))
        .add("units", units_json.str())
        .add("units_total", jnum(uint64_t(std::size(cases))))
        .add("units_passed", jnum(uint64_t(units_passed)))
        .add("runs_total", jnum(uint64_t(runs)))
        .add("runs_passed", jnum(uint64_t(runs_passed)))
        .add("error", why.empty() ? std::string("null") : jstr(why))
        .add("temp_dir_removed", jbool(removed))
        .add("passed", jbool(ok));
    return ok;
}

uint64_t norm_scalar_bits(ScalarTy t, uint64_t v) {
    switch (t) {
        case ScalarTy::Bool: return v & 1u;
        case ScalarTy::I8: return uint64_t(int64_t(int8_t(uint8_t(v))));
        case ScalarTy::I16: return uint64_t(int64_t(int16_t(uint16_t(v))));
        case ScalarTy::I32: return uint64_t(int64_t(int32_t(uint32_t(v))));
        case ScalarTy::U8: return v & 0xFFu;
        case ScalarTy::U16: return v & 0xFFFFu;
        case ScalarTy::U32: return v & 0xFFFF'FFFFu;
        case ScalarTy::F32: return v & 0xFFFF'FFFFu;
        case ScalarTy::I64:
        case ScalarTy::U64:
        case ScalarTy::F64: return v;
    }
    return v;
}
GenericArg scalar_generic_arg(ScalarTy t, uint64_t raw) {
    switch (t) {
        case ScalarTy::Bool: return GenericArg::boolean(raw != 0);
        case ScalarTy::I8:
        case ScalarTy::I16:
        case ScalarTy::I32:
        case ScalarTy::I64: return GenericArg::i64(int64_t(raw));
        case ScalarTy::F32: return GenericArg::f32(std::bit_cast<float>(uint32_t(raw)));
        case ScalarTy::F64: return GenericArg::f64(std::bit_cast<double>(raw));
        default: return GenericArg::u64(raw);
    }
}

// One unit of the 20-unit ARM64 cross-ISA parity sweep.
struct P25Arm {
    std::string key, kind, lowering, cert_schema, cert_digest, error, first_mismatch;
    size_t code_bytes = 0, insts = 0, diagnostics = 0;
    uint32_t fns = 1, frame = 0, spills = 0;
    bool tcb_verified = false;
    size_t runs = 0, compared = 0, refused = 0, mismatches = 0, bit_exact = 0;
    size_t within_higham = 0;  // template reductions: compared runs that differ from x86-64 but lie within the Higham bound
    size_t nan_payload = 0;  // runs equal except for IEEE 754 NaN payloads (both sides NaN in the same f32 / f64 slot)
    uint64_t emu_steps = 0, stack_hw = 0, stack_bound = 0;
    uint32_t depth = 0;
    double max_ratio = 0;  // Higham-bounded comparisons: max |arm64 - x86_64| / (2 * gamma bound)
    bool passed = false;
};

bool p25_arm_prepare(P25Arm& r, const Pipeline& P, std::optional<Arm64CompiledUnit>& u, Arm64Certificate& cert) {
    auto cu = compile_arm64_unit(P.ir);
    if (!cu) {
        r.error = cu.error();
        return false;
    }
    u = std::move(*cu);
    cert = verify_arm64_unit(*u, P.merkle);
    r.lowering = u->lowering;
    r.code_bytes = u->code.size();
    r.insts = size_t(cert.inst_count);
    r.diagnostics = cert.diagnostics.size();
    r.tcb_verified = cert.verified;
    r.cert_schema = arm64_cert_schema(cert);
    r.cert_digest = to_hex(cert.cert_digest);
    r.fns = u->fn_count;
    r.frame = cert.frame_bytes;
    r.spills = u->spills;
    r.stack_bound = cert.call_graph_max_stack ? cert.call_graph_max_stack : cert.frame_bytes;
    if (!cert.verified || !cert.diagnostics.empty()) {
        r.error = cert.diagnostics.empty() ? std::string("ARM64 TCB rejected the unit")
                                           : std::format("{} {}: {}", cert.diagnostics.front().code, cert.diagnostics.front().where,
                                                         cert.diagnostics.front().message);
        return false;
    }
    return true;
}

void p25_note_run(P25Arm& r, const Arm64RunResult& a) {
    ++r.runs;
    r.emu_steps += a.steps;
    r.stack_hw = std::max(r.stack_hw, a.stack_high_water);
    r.depth = std::max(r.depth, a.max_call_depth);
}

void p25_mismatch(P25Arm& r, std::string what) {
    ++r.mismatches;
    if (r.first_mismatch.empty()) r.first_mismatch = std::move(what);
}

// Generic (wave_ssa.generic) units: the hybrid verifier's input classes (hv::p23::fill_inputs) through the native x86-64
// gate (ffi_call_wave_generic) and the certified AArch64 emulator; result at the declared width and every region byte must
// agree bit-for-bit, except that a NaN in an f32 / f64 slot may carry a different payload on each ISA (IEEE 754 §6.2.3,
// proj_detail::both_nan; counted separately as nan_payload_only). Inputs are seeded by a platform-stable name hash. Inputs the native egress gate refuses (e.g. a non-finite f64 result) are counted, not compared.
P25Arm p25_parity_generic(const char* key, const Pipeline& P, const ExecutableUnit& exe, const IrContract& contract) {
    P25Arm r;
    r.key = key;
    r.kind = "generic";
    std::optional<Arm64CompiledUnit> u;
    Arm64Certificate cert;
    if (!p25_arm_prepare(r, P, u, cert)) return r;
    const hv::UnitModel M = hv::build_model(P.ir);
    const size_t np = contract.params.size();
    if (M.params.size() != np || u->params.size() != np) {
        r.error = "IR model / native contract / AAPCS64 signature disagree on the parameter list";
        return r;
    }
    for (size_t i = 0; i < np; ++i) {
        if (M.params[i].name != contract.params[i].name || u->params[i].name != contract.params[i].name) {
            r.error = std::format("parameter {} name mismatch", i);
            return r;
        }
    }
    // Plain flag + value-initialised scalar (not std::optional): GCC 13 -O3 raises a spurious
    // -Wmaybe-uninitialized on the optional's payload inside the loop below.
    bool has_ret = false;
    ScalarTy ret_ty{};
    if (contract.ret_type != "void") {
        if (const auto s = parse_scalar(contract.ret_type)) {
            has_ret = true;
            ret_ty = *s;
        }
    }
    const size_t n_regions = size_t(std::ranges::count_if(contract.params, [](const auto& p) { return p.is_region; }));
    std::vector<std::vector<std::pair<size_t, unsigned>>> slots(np);
    for (size_t pi = 0; pi < np; ++pi) {
        if (contract.params[pi].is_region) proj_detail::float_slots(contract.types, contract.params[pi].elem_type, 0, slots[pi]);
    }
    static constexpr uint64_t kNs[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 64, 100};
    hv::p22::Rng g{0x25C0'A64A'5EED'0001ull ^ proj_detail::stable_name_hash(r.key)};
    for (uint64_t n : kNs) {
        for (int rep = 0; rep < 4; ++rep) {
            hv::p23::Inputs in;
            hv::p23::fill_inputs(M, in, n, rep, g);
            if (in.regs.size() != n_regions) {
                r.error = std::format("N = {} run {}: a region extent is not evaluable", n, rep);
                return r;
            }
            std::vector<AlignedBuf> bufs;
            std::vector<int> buf_of(np, -1);
            std::vector<GenericArg> nargs;
            std::vector<Arm64Arg> aargs;
            for (size_t pi = 0; pi < np; ++pi) {
                const auto& cp = contract.params[pi];
                if (in.region_of[pi] >= 0) {
                    const std::vector<uint8_t>& src = in.regs[size_t(in.region_of[pi])].bytes;
                    const size_t es = std::max<size_t>(cp.elem_size, 1);
                    AlignedBuf b(src.size(), 64);
                    if (!src.empty()) std::memcpy(b.p, src.data(), src.size());
                    nargs.push_back(GenericArg::region_bytes(b.p, es, src.size() / es, cp.is_mut, 64));
                    aargs.push_back(Arm64Arg::region(src, cp.is_mut));
                    buf_of[pi] = int(bufs.size());
                    bufs.push_back(std::move(b));
                } else {
                    const uint64_t raw = norm_scalar_bits(cp.scalar, in.argv[pi]);
                    nargs.push_back(scalar_generic_arg(cp.scalar, raw));
                    aargs.push_back(Arm64Arg::u64(raw));
                }
            }
            auto a = run_arm64_unit(*u, cert, aargs);
            if (!a) {
                r.error = std::format("N = {} run {}: AArch64 emulator: {} ({})", n, rep, a.error().code, a.error().message);
                return r;
            }
            p25_note_run(r, *a);
            auto x = ffi_call_wave_generic(exe, contract, nargs);
            if (!x) {
                ++r.refused;
                continue;
            }
            ++r.compared;
            bool same = true, nan_only = false;
            if (has_ret) {
                if (ret_ty == ScalarTy::F32 || ret_ty == ScalarTy::F64) {
                    const unsigned w = unsigned(scalar_size(ret_ty));
                    const uint64_t m = w == 4 ? 0xFFFF'FFFFull : ~uint64_t(0);
                    same = (x->xmm0_bits & m) == (a->v0_lo & m);
                    if (!same && proj_detail::both_nan(x->xmm0_bits & m, a->v0_lo & m, w)) same = nan_only = true;
                } else {
                    const unsigned bits = unsigned(scalar_size(ret_ty)) * 8u;
                    const uint64_t m = bits >= 64 ? ~uint64_t(0) : (uint64_t(1) << bits) - 1;
                    same = (x->gpr_bits & m) == (a->x0 & m);
                }
                if (!same) {
                    p25_mismatch(r, std::format("N = {} run {}: result x86_64 0x{:x} != arm64 0x{:x}", n, rep,
                                                ret_ty == ScalarTy::F32 || ret_ty == ScalarTy::F64 ? x->xmm0_bits : x->gpr_bits,
                                                ret_ty == ScalarTy::F32 || ret_ty == ScalarTy::F64 ? a->v0_lo : a->x0));
                    continue;
                }
            }
            for (size_t pi = 0; pi < np && same; ++pi) {
                if (buf_of[pi] < 0) continue;
                const AlignedBuf& b = bufs[size_t(buf_of[pi])];
                const int cmp = a->regions[pi].size() != b.n
                                    ? 2
                                    : proj_detail::region_cmp_nan(b.p, a->regions[pi].data(), b.n,
                                                     std::max<size_t>(contract.params[pi].elem_size, 1), slots[pi]);
                if (cmp == 2) {
                    same = false;
                    p25_mismatch(r, std::format("N = {} run {}: region {} differs", n, rep, contract.params[pi].name));
                } else if (cmp == 1) {
                    nan_only = true;
                }
            }
            if (same && nan_only) ++r.nan_payload;
            else if (same) ++r.bit_exact;
        }
    }
    r.passed = r.error.empty() && r.mismatches == 0 && r.compared >= 16 && r.compared == r.bit_exact + r.nan_payload;
    return r;
}

// sort_radix_u64 beyond the small generic classes: random 64-bit, 32-bit, few-valued and single-lane keys up to N = 4096 on both
// ISAs. The result (pass count) and every byte of A, Tmp and Hist must agree, and A' must be std::sort of the input (sorted, and
// a permutation of it). Adds its runs to `r`; returns the number of sorts that passed.
size_t p25_parity_radix(P25Arm& r, const Pipeline& P, const ExecutableUnit& exe, const IrContract& contract) {
    if (!r.passed) return 0;
    std::optional<Arm64CompiledUnit> u;
    Arm64Certificate cert;
    P25Arm scratch;
    const bool prepared = p25_arm_prepare(scratch, P, u, cert);
    size_t good = 0;
    auto finish = [&](std::string why) {
        if (!why.empty()) {
            r.passed = false;
            if (r.error.empty()) r.error = std::move(why);
        }
        return good;
    };
    if (!prepared) return finish(scratch.error);
    for (uint64_t n : {2ull, 255ull, 256ull, 257ull, 1000ull, 4096ull}) {
        for (int cls = 0; cls < 4; ++cls) {
            AlignedBuf A(n * 8, 64), T(n * 8, 64), H(kRadixBuckets * 8, 64);
            std::vector<uint64_t> ref(n);
            for (uint64_t i = 0; i < n; ++i) {
                const uint64_t x = splitmix64();
                ref[i] = cls == 0 ? x : cls == 1 ? x >> 32 : cls == 2 ? x % 7 : (x & 255) << 40;
                T.as<uint64_t>()[i] = splitmix64();
            }
            for (uint64_t i = 0; i < kRadixBuckets; ++i) H.as<uint64_t>()[i] = splitmix64();
            std::memcpy(A.p, ref.data(), n * 8);
            auto bytes = [](const AlignedBuf& b) { return std::vector<uint8_t>(b.as<const uint8_t>(), b.as<const uint8_t>() + b.n); };
            const std::vector<Arm64Arg> aargs{Arm64Arg::u64(n), Arm64Arg::region(bytes(A), true), Arm64Arg::region(bytes(T), true), Arm64Arg::region(bytes(H), true)};
            auto a = run_arm64_unit(*u, cert, aargs);
            if (!a) return finish(std::format("radix N = {} class {}: AArch64 emulator: {} ({})", n, cls, a.error().code, a.error().message));
            p25_note_run(r, *a);
            const GenericArg ga[] = {GenericArg::u64(n), GenericArg::region_bytes(A.p, 8, n, true, 64), GenericArg::region_bytes(T.p, 8, n, true, 64),
                                     GenericArg::region_bytes(H.p, 8, kRadixBuckets, true, 64)};
            auto x = ffi_call_wave_generic(exe, contract, ga);
            if (!x) return finish(std::format("radix N = {} class {}: {}", n, cls, x.error()));
            ++r.compared;
            const uint64_t want = radix_passes_ref(ref);
            std::ranges::sort(ref);
            const bool same = x->gpr_bits == a->x0 && a->x0 == want && a->regions[1] == bytes(A) && a->regions[2] == bytes(T) && a->regions[3] == bytes(H);
            if (!same || std::memcmp(a->regions[1].data(), ref.data(), n * 8) != 0) {
                p25_mismatch(r, std::format("radix N = {} class {}: arm64 {} passes / x86_64 {} / expected {}, or a region / std::sort mismatch", n, cls, a->x0,
                                            x->gpr_bits, want));
                r.passed = false;
                return good;
            }
            ++r.bit_exact;
            ++good;
        }
    }
    return good;
}

// Phase 2.0 template units (4-wide NEON vs 8-wide AVX2 lowerings of the same L0/L1/L2 IR): elementwise fma (axpy) must be
// bit-exact; reductions (dot / clamp_sum / spmv rows) must both lie within gamma_f32(n + 16) * sum|terms| of the exact value,
// hence within twice that of each other.
P25Arm p25_parity_template(const char* key, const Pipeline& P, const ExecutableUnit& exe) {
    P25Arm r;
    r.key = key;
    r.kind = "template";
    std::optional<Arm64CompiledUnit> u;
    Arm64Certificate cert;
    if (!p25_arm_prepare(r, P, u, cert)) return r;
    auto bytes_of = [](const float* p, size_t n) {
        std::vector<uint8_t> b(n * 4);
        if (n) std::memcpy(b.data(), p, n * 4);
        return b;
    };
    auto f32_of = [](uint64_t bits) { return std::bit_cast<float>(uint32_t(bits)); };
    // One compared value: Bound::Exceeded (a mismatch, recorded), Bound::BitExact (identical binary32 bits) or Bound::Within
    // (different bits, both within gamma_f32(k) * sum|terms| of the exact value).
    enum class Bound { Exceeded, BitExact, Within };
    auto bounded = [&](double x86, double arm, double exact, double abs_sum, double k, const std::string& what) {
        const double b = gamma_k(k) * abs_sum;
        const double ratio = std::abs(x86 - arm) / std::max(2.0 * b, 1e-300);
        r.max_ratio = std::max(r.max_ratio, ratio);
        if (std::abs(x86 - exact) > b * (1 + 1e-9) + 1e-30 || std::abs(arm - exact) > b * (1 + 1e-9) + 1e-30) {
            p25_mismatch(r, std::format("{}: x86_64 {} / arm64 {} vs exact {} exceeds gamma_f32({}) * {}", what, x86, arm, exact, k, abs_sum));
            return Bound::Exceeded;
        }
        return std::bit_cast<uint32_t>(float(x86)) == std::bit_cast<uint32_t>(float(arm)) ? Bound::BitExact : Bound::Within;
    };
    auto tally = [&](Bound b) {
        if (b == Bound::BitExact) ++r.bit_exact;
        else if (b == Bound::Within) ++r.within_higham;
    };
    static constexpr uint64_t kNs[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 257, 1000};
    const abi::KernelAbi kabi = P.kernel.abi;
    if (kabi == abi::KernelAbi::DotF32 || kabi == abi::KernelAbi::ClampSumF32 || kabi == abi::KernelAbi::AxpyF32) {
        for (uint64_t n : kNs) {
            AlignedBuf A(n * 4 + 4), B(n * 4 + 4);
            for (uint64_t i = 0; i < n; ++i) A.as<float>()[i] = uniform_pm1(), B.as<float>()[i] = uniform_pm1();
            std::vector<Arm64Arg> args;
            if (kabi == abi::KernelAbi::DotF32) {
                args = {Arm64Arg::u64(n), Arm64Arg::region(bytes_of(A.as<float>(), n)), Arm64Arg::region(bytes_of(B.as<float>(), n))};
            } else if (kabi == abi::KernelAbi::ClampSumF32) {
                args = {Arm64Arg::u64(n), Arm64Arg::region(bytes_of(A.as<float>(), n)), Arm64Arg::f32(-0.25f), Arm64Arg::f32(0.75f)};
            } else {
                args = {Arm64Arg::u64(n), Arm64Arg::region(bytes_of(A.as<float>(), n)), Arm64Arg::region(bytes_of(B.as<float>(), n), true),
                        Arm64Arg::f32(1.25f)};
            }
            auto a = run_arm64_unit(*u, cert, args);
            if (!a) {
                r.error = std::format("N = {}: AArch64 emulator: {} ({})", n, a.error().code, a.error().message);
                return r;
            }
            p25_note_run(r, *a);
            const std::string what = std::format("N = {}", n);
            if (kabi == abi::KernelAbi::DotF32) {
                auto x = ffi_call_dot_f32(exe, n, A.as<float>(), B.as<float>());
                if (!x) {
                    ++r.refused;
                    continue;
                }
                ++r.compared;
                const Exact e = exact_dot(n, A.as<float>(), B.as<float>());
                tally(bounded(*x, f32_of(a->v0_lo), e.value, e.abs_sum, double(n + 16), what));
            } else if (kabi == abi::KernelAbi::ClampSumF32) {
                auto x = ffi_call_clamp_sum_f32(exe, n, A.as<float>(), -0.25f, 0.75f);
                if (!x) {
                    ++r.refused;
                    continue;
                }
                ++r.compared;
                const Exact e = exact_clamp_sum(n, A.as<float>(), -0.25f, 0.75f);
                tally(bounded(*x, f32_of(a->v0_lo), e.value, e.abs_sum, double(n + 16), what));
            } else {
                auto x = ffi_call_axpy_f32(exe, n, A.as<float>(), B.as<float>(), 1.25f);
                if (!x) {
                    ++r.refused;
                    continue;
                }
                ++r.compared;
                if (a->regions[2].size() == n * 4 && (n == 0 || std::memcmp(a->regions[2].data(), B.p, n * 4) == 0)) ++r.bit_exact;
                else p25_mismatch(r, what + ": Y differs");
            }
        }
    } else if (kabi == abi::KernelAbi::SpmvCsrF32) {
        struct Shape {
            uint64_t rows, cols;
            uint32_t avg;
            bool banded;
        };
        static constexpr Shape kShapes[] = {{1, 8, 4, true}, {7, 33, 5, false}, {16, 16, 3, true}, {64, 64, 8, true}, {100, 257, 16, false},
                                            {33, 1000, 3, false}, {9, 40, 33, false}};
        for (const Shape& s : kShapes) {
            const CsrHost h = make_csr(s.rows, s.cols, s.avg, s.banded);
            auto M = SealedCsrMatrix::seal(h.nrows, h.ncols, h.rp.data(), h.ci.data(), h.v.data());
            if (!M) {
                r.error = M.error();
                return r;
            }
            AlignedBuf X(s.cols * 4), Y(s.rows * 4 + 4);
            for (uint64_t i = 0; i < s.cols; ++i) X.as<float>()[i] = uniform_pm1();
            auto u8 = [](const auto& v) {
                std::vector<uint8_t> b(v.size() * 4);
                if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
                return b;
            };
            std::vector<Arm64Arg> args{Arm64Arg::u64(s.rows), Arm64Arg::region(u8(h.rp)), Arm64Arg::region(u8(h.ci)), Arm64Arg::region(u8(h.v)),
                                       Arm64Arg::region(bytes_of(X.as<float>(), s.cols)), Arm64Arg::region(std::vector<uint8_t>(s.rows * 4, 0), true)};
            auto a = run_arm64_unit(*u, cert, args);
            if (!a) {
                r.error = std::format("{}x{}: AArch64 emulator: {} ({})", s.rows, s.cols, a.error().code, a.error().message);
                return r;
            }
            p25_note_run(r, *a);
            auto x = ffi_call_spmv_csr_f32(exe, *M, X.as<float>(), s.cols, Y.as<float>());
            if (!x) {
                ++r.refused;
                continue;
            }
            ++r.compared;
            // One compared run per shape: bit-exact only if EVERY row is bit-identical; otherwise (all rows within the
            // Higham bound) within_higham. Never counted per row, never clipped.
            bool ok = a->regions[5].size() == s.rows * 4;
            bool all_exact = true;
            for (uint64_t row = 0; row < s.rows && ok; ++row) {
                double ex = 0, as = 0;
                for (uint32_t k = h.rp[row]; k < h.rp[row + 1]; ++k) {
                    const double p = double(h.v[k]) * double(X.as<float>()[h.ci[k]]);
                    ex += p;
                    as += std::abs(p);
                }
                float arm = 0;
                std::memcpy(&arm, a->regions[5].data() + 4 * row, 4);
                const Bound b = bounded(Y.as<float>()[row], arm, ex, as, double(h.rp[row + 1] - h.rp[row] + 16), std::format("{}x{} row {}", s.rows, s.cols, row));
                ok = b != Bound::Exceeded;
                all_exact = all_exact && b == Bound::BitExact;
            }
            if (!ok) {
                if (r.first_mismatch.empty()) p25_mismatch(r, std::format("{}x{}: Y size mismatch", s.rows, s.cols));
            } else {
                tally(all_exact ? Bound::BitExact : Bound::Within);
            }
        }
    } else {
        r.error = std::format("no cross-ISA harness for template ABI {}", abi::abi_name(kabi));
        return r;
    }
    r.passed = r.error.empty() && r.mismatches == 0 && r.compared == r.runs && r.runs > 0;
    return r;
}

int cmd_bench(const std::filesystem::path& examples, bool json) {
    g_json = json;
    say("jot bench  (Stage 0 / Milestone 0.1.1, target x86_64.avx2_golden_cove)");
    Pipeline dot;
    ExecutableUnit dot_u, probe_u;
    FilterVariant F[] = {
        {"filter_gt_f32_v01.jots", "v01", "jot v0.1 baseline (1x masked_tail)", {}, {}, false},
        {"filter_gt_f32_c1.jots", "c1", "jot C1 (2x + AOT out-prefetch)", {}, {}, false},
        {"filter_gt_f32_a1.jots", "a1", "jot A1 (L1D suffix staging)", {}, {}, false},
        {"filter_gt_f32.jots", "default", "jot v0.1.1 default (aot_regime)", {}, {}, true},
    };
    const FilterVariant& def = F[3];
    WaveUnit W[] = {
        {"axpy_f32.jots", "axpy_f32", abi::KernelAbi::AxpyF32, {}, {}},
        {"clamp_sum_f32.jots", "clamp_sum_f32", abi::KernelAbi::ClampSumF32, {}, {}},
        {"wave_dot_f32.jots", "wave_dot_f32", abi::KernelAbi::DotF32, {}, {}},
        {"spmv_csr_f32.jots", "spmv_csr_f32", abi::KernelAbi::SpmvCsrF32, {}, {}},
    };
    WaveUnit& wax = W[0];
    WaveUnit& wcs = W[1];
    WaveUnit& wdot = W[2];
    WaveUnit& wsp = W[3];
    std::map<const Pipeline*, HybridVerifyReport> hybrid;
    Pipeline gemm;  // Phase 1.2: examples/gemm_micro_6x16_f32.jots (abi.spill_frame, shipped default schedule)
    Pipeline aot;   // Phase 2: examples/axpy_f32_aot.jots (uop.template(axpy_f32.aot_regime_nt), vmovntps + sfence)
    ExecutableUnit aot_u;
    // Phase 2.1: generic @wave units over the shared type system (f64, u8 / u64, @type struct / enum),
    // all executed through the generic verified FFI gate (ffi_call_wave_generic).
    struct P21Unit {
        const char* file;
        const char* key;
        Pipeline P;
        ExecutableUnit u;
    };
    P21Unit N21[] = {
        {"dot_f64.jots", "dot_f64", {}, {}},
        {"norm_l2_f64.jots", "norm_l2_f64", {}, {}},
        {"vec3_scale_aos.jots", "vec3_scale_aos", {}, {}},
        {"fnv1a_hash_u8.jots", "fnv1a_hash_u8", {}, {}},
        {"result_sum_enum.jots", "result_sum_enum", {}, {}},
    };
    P21Unit& p_dot64 = N21[0];
    P21Unit& p_norm = N21[1];
    P21Unit& p_vec3 = N21[2];
    P21Unit& p_fnv = N21[3];
    P21Unit& p_enum = N21[4];
    // Phase 2.2: structured control flow, checked division, automatic spill frames and @module units.
    struct P22Unit {
        const char* file;
        const char* key;
        const char* construct;
        Pipeline P;
        ExecutableUnit u;
    };
    P22Unit N22[] = {
        {"binary_search_u64.jots", "binary_search_u64", "wave.while + wave.if / wave.else", {}, {}},
        {"eval_bytecode_switch.jots", "eval_bytecode_switch", "wave.switch + sdiv.checked / srem.checked", {}, {}},
        {"multi_acc_spill_f64.jots", "multi_acc_spill_f64", "abi.spill_frame(auto) + YMM scratch spills", {}, {}},
        {"modular_hash_pipeline.jots", "modular_hash_pipeline", "@module + @fn + call.direct", {}, {}},
    };
    P22Unit& p_bs = N22[0];
    P22Unit& p_sw = N22[1];
    P22Unit& p_ma = N22[2];
    P22Unit& p_mh = N22[3];
    // Phase 2.3: the five stdlib/*.jots containers (kStdlibSpecs order), wrapped by the jot_stdlib.hpp handles.
    struct P23Unit {
        StdlibUnitSpec spec;
        Pipeline P;
    };
    P23Unit N23[kStdlibUnits];
    for (size_t i = 0; i < kStdlibUnits; ++i) N23[i].spec = kStdlibSpecs[i];
    // Opt-C2: the LSD radix sort, certified / hybrid-verified / loaded like the containers but reported on its own
    // (phase2_3.radix_sort): the per-phase corpus counts stay those of the original units.
    P23Unit N23R{kRadixSortSpec, {}};
    HybridVerifyReport radix_hybrid;
    // Phase 2.4: capability-gated I/O + SupervisoryWatchdog units (ffi_call_wave_supervised).
    struct P24Unit {
        const char* file;
        const char* key;
        const char* role;
        Pipeline P;
        ExecutableUnit u;
        double load_us = 0.0;
    };
    P24Unit N24[] = {
        {"cap_stdio_clock_report.jots", "cap_stdio_clock_report", "stdio + clock: timed f64 sum, 16-byte report written to stdout", {}, {}, 0.0},
        {"cap_fs_checksum.jots", "cap_fs_checksum", "fs_read + stdio: sandboxed file read, FNV-1a checksum to stdout", {}, {}, 0.0},
        {"watchdog_converge_f64.jots", "watchdog_converge_f64", "watchdog: polled Newton sqrt iteration, deadline / cancel early exit", {}, {}, 0.0},
    };
    const std::filesystem::path stdlib_dir = examples.parent_path() / "stdlib";
    std::optional<StdlibKernels> stdk;
    {
        auto d = run_pipeline(examples / "dot_f32.jots");
        if (!d) return say("  dot_f32.jots: {}", d.error()), 2;
        dot = std::move(*d);
        auto g = run_pipeline(examples / "gemm_micro_6x16_f32.jots");
        if (!g) return say("  gemm_micro_6x16_f32.jots: {}", g.error()), 2;
        gemm = std::move(*g);
        if (gemm.kernel.abi != abi::KernelAbi::GemmMicro6x16F32 || !gemm.irc.contract.has_spill_frame) {
            return say("  gemm_micro_6x16_f32.jots: expected a GemmMicro6x16F32 abi.spill_frame unit"), 2;
        }
        auto ap = run_pipeline(examples / "axpy_f32_aot.jots");
        if (!ap) return say("  axpy_f32_aot.jots: {}", ap.error()), 2;
        aot = std::move(*ap);
        if (aot.kernel.abi != abi::KernelAbi::AxpyF32 || aot.kernel.template_name != templates::kAxpyAotTemplate || !aot.cert.uses_nt_stores) {
            return say("  axpy_f32_aot.jots: expected an AxpyF32 uop.template({}) unit with vmovntps (uses_nt_stores)", templates::kAxpyAotTemplate), 2;
        }
        for (auto& v : F) {
            auto f = run_pipeline(examples / v.file);
            if (!f) return say("  {}: {}", v.file, f.error()), 2;
            v.P = std::move(*f);
        }
        for (auto& w : W) {
            auto f = run_pipeline(examples / w.file);
            if (!f) return say("  {}: {}", w.file, f.error()), 2;
            w.P = std::move(*f);
            if (w.P.irc.contract.lowering != "wave_ssa" || !w.P.irc.contract.uop_template.empty()) {
                return say("  {}: expected a template-free uop.lower(wave_ssa) unit", w.file), 2;
            }
            if (w.P.kernel.abi != w.want) {
                return say("  {}: compiled ABI '{}' != expected '{}'", w.file, abi::abi_name(w.P.kernel.abi), abi::abi_name(w.want)), 2;
            }
        }
        for (auto& q : N21) {
            auto f = run_pipeline(examples / q.file);
            if (!f) return say("  {}: {}", q.file, f.error()), 2;
            q.P = std::move(*f);
            if (q.P.irc.contract.lowering != "wave_ssa" || !q.P.irc.contract.uop_template.empty() ||
                q.P.kernel.abi != abi::KernelAbi::WaveGeneric) {
                return say("  {}: expected a template-free uop.lower(wave_ssa) WaveGeneric unit (got ABI '{}')", q.file,
                           abi::abi_name(q.P.kernel.abi)),
                       2;
            }
        }
        for (auto& q : N22) {
            auto f = run_pipeline(examples / q.file);
            if (!f) return say("  {}: {}", q.file, f.error()), 2;
            q.P = std::move(*f);
            if (q.P.irc.contract.lowering != "wave_ssa" || !q.P.irc.contract.uop_template.empty() ||
                q.P.kernel.abi != abi::KernelAbi::WaveGeneric) {
                return say("  {}: expected a template-free uop.lower(wave_ssa) WaveGeneric unit (got ABI '{}')", q.file,
                           abi::abi_name(q.P.kernel.abi)),
                       2;
            }
        }
        for (P23Unit* qp : {&N23[0], &N23[1], &N23[2], &N23[3], &N23[4], &N23R}) {
            P23Unit& q = *qp;
            auto f = run_pipeline(stdlib_dir / q.spec.file);
            if (!f) return say("  {}: {}", q.spec.file, f.error()), 2;
            q.P = std::move(*f);
            if (q.P.irc.contract.lowering != "wave_ssa" || !q.P.irc.contract.uop_template.empty() ||
                q.P.kernel.abi != abi::KernelAbi::WaveGeneric) {
                return say("  {}: expected a template-free uop.lower(wave_ssa) WaveGeneric unit (got ABI '{}')", q.spec.file,
                           abi::abi_name(q.P.kernel.abi)),
                       2;
            }
        }
        for (auto& q : N24) {
            auto f = run_pipeline(examples / q.file);
            if (!f) return say("  {}: {}", q.file, f.error()), 2;
            q.P = std::move(*f);
            if (q.P.irc.contract.lowering != "wave_ssa" || !q.P.irc.contract.uop_template.empty() ||
                q.P.kernel.abi != abi::KernelAbi::WaveGeneric || q.P.irc.contract.granted_caps == 0) {
                return say("  {}: expected a template-free uop.lower(wave_ssa) WaveGeneric unit with @cap.grant (got ABI '{}', caps {})", q.file,
                           abi::abi_name(q.P.kernel.abi), cap_mask_text(q.P.irc.contract.granted_caps)),
                       2;
            }
        }
        std::vector<const Pipeline*> all{&dot};
        for (auto& v : F) all.push_back(&v.P);
        for (auto& w : W) all.push_back(&w.P);
        all.push_back(&gemm);
        all.push_back(&aot);
        for (auto& q : N21) all.push_back(&q.P);
        for (auto& q : N22) all.push_back(&q.P);
        for (auto& q : N23) all.push_back(&q.P);
        for (auto& q : N24) all.push_back(&q.P);
        std::vector<const Pipeline*> checked = all;  // `all` = the counted corpus; the radix sort is checked identically
        checked.push_back(&N23R.P);
        for (const Pipeline* P : checked) {
            say("  [certify] {:<18} {}  code={:>4} B insts={:>3} sha256={}..  template={}", P->kernel.unit_name,
                P->ok() ? "VERIFIED" : "REJECTED", P->cert.code_size, P->cert.inst_count,
                to_hex(P->cert.sha256_code).substr(0, 16), P->kernel.template_name);
            if (!P->ok()) {
                for (const auto& x : P->cert.diagnostics) say("    ! {:<26} {:<14} {}", x.code, x.where, x.message);
                return 2;
            }
        }
        for (const Pipeline* P : checked) {
            const HybridVerifyReport h = verify_hybrid(P->ir, P->kernel.code, P->cert);
            say("  [hybrid]  {:<18} {}  tier1 {:>8.1f} us | tier2 {:>8.1f} us | tier3 {:>8.1f} us", P->kernel.unit_name, h.verdict(),
                h.tier1.elapsed_us, h.tier2.elapsed_us, h.tier3.elapsed_us);
            const bool ok = h.verified;
            (P == &N23R.P ? radix_hybrid : hybrid[P]) = h;
            if (!ok) {
                for (const TierReport* t : {&h.tier1, &h.tier2, &h.tier3}) {
                    for (const auto& x : t->diagnostics) say("    ! {:<26} {:<14} {}", x.code, x.where, x.message);
                }
                return 2;
            }
        }
        say("  [regime]  default {} = {}", def.P.kernel.template_name, def.P.kernel.regime_plan);
        for (const auto& w : W) say("  [wave.ra] {:<18} {}", w.key, w.P.kernel.ra_summary);
        auto du = load_verified(dot);
        if (!du) return say("  load dot_f32: {}", du.error()), 2;
        dot_u = std::move(*du);
        for (auto& v : F) {
            auto fu = load_verified(v.P);
            if (!fu) return say("  load {}: {}", v.file, fu.error()), 2;
            v.u = std::move(*fu);
        }
        for (auto& w : W) {
            auto wu = load_verified(w.P);
            if (!wu) return say("  load {}: {}", w.file, wu.error()), 2;
            w.u = std::move(*wu);
        }
        auto au = load_verified(aot);
        if (!au) return say("  load axpy_f32_aot: {}", au.error()), 2;
        aot_u = std::move(*au);
        for (auto& q : N21) {
            auto qu = load_verified(q.P);
            if (!qu) return say("  load {}: {}", q.file, qu.error()), 2;
            q.u = std::move(*qu);
        }
        for (auto& q : N22) {
            auto qu = load_verified(q.P);
            if (!qu) return say("  load {}: {}", q.file, qu.error()), 2;
            q.u = std::move(*qu);
        }
        for (auto& q : N24) {
            const auto l0 = std::chrono::steady_clock::now();
            auto qu = load_verified(q.P);
            q.load_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - l0).count();
            if (!qu) return say("  load {}: {}", q.file, qu.error()), 2;
            q.u = std::move(*qu);
        }
        {
            // Phase 2.3: the stdlib pipelines (certified + hybrid-verified above) are adopted by StdlibKernels, which
            // re-binds contract / certificate / hybrid report to the code bytes and maps each unit W^X.
            auto to_unit = [](const Pipeline& P, const HybridVerifyReport& h) {
                StdlibUnit u;
                u.path = P.path;
                u.ir = P.ir;
                u.merkle = P.merkle;
                u.contract = P.irc.contract;
                u.kernel = P.kernel;
                u.fn_spans = P.fn_spans;
                u.cert = P.cert;
                u.hybrid = h;
                u.hybrid_us = h.elapsed_us;
                return u;
            };
            std::array<StdlibUnit, kStdlibUnits> su;
            for (size_t i = 0; i < kStdlibUnits; ++i) su[i] = to_unit(N23[i].P, hybrid.at(&N23[i].P));
            auto k = StdlibKernels::adopt(std::move(su), to_unit(N23R.P, radix_hybrid));
            if (!k) return say("  stdlib: {}", k.error()), 2;
            stdk.emplace(std::move(*k));
        }
        say("  [regime]  axpy_f32_aot {} = {}", aot.kernel.template_name, aot.kernel.regime_plan);
        // Runtime clock probe: also generated by the untrusted encoder, also TCB-certified.
        const CompiledKernel probe = templates::probe_add_chain();
        const VerificationCertificate pc = verify_machine_code(probe.code);
        if (!pc.verified) return say("  probe unit rejected by TCB"), 2;
        auto pu = ExecutableUnit::load(probe.code, pc, abi::KernelAbi::ProbeAddChain, 32);
        if (!pu) return say("  load probe: {}", pu.error()), 2;
        probe_u = std::move(*pu);
        say("  [load]    W^X mapped (RW -> RX): dot_f32 + {} filter_gt_f32 lowerings + {} template-free @wave units + axpy_f32_aot + "
            "{} Phase 2.1 generic units + {} Phase 2.2 units + {} Phase 2.3 stdlib containers + sort_radix_u64 + {} Phase 2.4 capability units + "
            "clock probe ({}/{} units certified ({}) + 3-tier hybrid VERIFIED ({}))",
            std::size(F), std::size(W), std::size(N21), std::size(N22), std::size(N23), std::size(N24), all.size(), all.size(), kCertSchema,
            kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' ')));
    }

    auto pin = PcorePinGuard::pin();
    if (!pin) return say("  pin: {}", pin.error()), 2;
    say("  [pin]     thread pinned to logical CPU {} (P-core, EfficiencyClass={}, SMT={}); hybrid={} P-cores={} E-cores={}",
        pin->logical_processor(), pin->efficiency_class(), pin->smt() ? "yes" : "no", pin->hybrid() ? "yes" : "no",
        pin->pcore_count(), pin->ecore_count());
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#else
    // Best effort (raising priority needs CAP_SYS_NICE): on Linux PRIO_PROCESS / 0 is the calling thread.
    if (setpriority(PRIO_PROCESS, 0, -5) != 0) errno = 0;
#endif

    const CycleTimer timer;
    ThermalSelfMonitor thermal(probe_u, timer);
    say("  [timer]   lfence;rdtscp overhead={:.0f} ticks  TSC={:.4f} GHz (2x60ms QPC calibration drift {:.4f}%)",
        timer.overhead(), timer.tsc_ghz(), timer.tsc_ghz_drift() * 100);
    say("  [thermal] effective P-core clock (verified add-chain probe) = {:.3f} GHz", thermal.baseline_core_ghz());

    // ---------------- Phase 1.2: live silicon probe -> superoptimizer -> verified winner ----------
    ProbeOptions popt;
    popt.timer = &timer;
    auto prof = probe_silicon(popt);
    if (!prof) return say("  probe_silicon: {}", prof.error()), 2;
    print_profile(*prof);
    SuperoptOptions sopt;
    sopt.timer = &timer;
    auto so = superopt_gemm_micro(*prof, gemm.ir, sopt);
    if (!so) return say("  superopt: {}", so.error()), 2;
    say("  [superopt] {} candidates: {} simulated, {} pruned by the lower bound (> {:.2f} x best {:.3f} cyc/k); static {:.1f} ms, live {:.1f} ms",
        so->candidates_total, so->candidates_evaluated, so->candidates_pruned, so->prune_factor, so->best_sim_cyc_per_k, so->static_ms,
        so->live_ms);
    for (size_t i = 0; i < so->top_candidates.size(); ++i) {
        const SuperoptCandidate& c = so->top_candidates[i];
        say("  [superopt] {} {:<20} {:<70} pred {:>5.2f} cyc/k {:>5.1f} FLOP/cyc | measured {:>5.2f} cyc/k {:>5.1f} FLOP/cyc | {} {}{}",
            int(i) == so->winner_index ? "*" : " ", c.selected_as, schedule_str(c.sched), c.sim_cyc_per_k, c.predicted_flop_per_cyc,
            c.measured_cyc_per_k, c.measured_flop_per_cyc,
            !c.verified ? "REJECTED" : c.hybrid_verified ? "VERIFIED+hybrid" : c.hybrid_checked ? "hybrid REJECTED" : "VERIFIED",
            c.numerics_ok ? std::format("err {:.1e}", c.max_rel_err) : std::string("numerics FAIL"), c.note.empty() ? "" : " (" + c.note + ")");
    }
    // Zero trust: the winner's bytes are re-certified from scratch against the IR (full
    // certify_unit + 3-tier hybrid verifier) before they are mapped for the GEMM benchmark.
    const VerificationCertificate winner_cert = certify_unit(gemm.ir, so->winner_kernel.code);
    const bool recertified = winner_cert.verified && winner_cert.cert_digest == so->winner_cert.cert_digest;
    if (!recertified) return say("  superopt winner failed re-certification"), 2;
    const HybridVerifyReport winner_hybrid = verify_hybrid(gemm.ir, so->winner_kernel.code, winner_cert);
    say("  [winner]  {}  code={} B  certify_unit {}  hybrid {}  tier1 {:.1f} us | tier2 {:.1f} us | tier3 {:.1f} us", schedule_str(so->winner),
        so->winner_kernel.code.size(), recertified ? "VERIFIED" : "REJECTED", winner_hybrid.verdict(), winner_hybrid.tier1.elapsed_us,
        winner_hybrid.tier2.elapsed_us, winner_hybrid.tier3.elapsed_us);
    if (!winner_hybrid.verified) return say("  superopt winner failed 3-tier hybrid verification"), 2;
    auto gu = ExecutableUnit::load(so->winner_kernel.code, winner_cert, abi::KernelAbi::GemmMicro6x16F32,
                                   std::max<uint32_t>(32, gemm.irc.contract.min_align));
    if (!gu) return say("  load gemm winner: {}", gu.error()), 2;
    const ExecutableUnit gemm_u = std::move(*gu);

    constexpr uint64_t kMaxN = 1u << 20;
    constexpr uint64_t kPad = 64;  // canary floats after every output buffer
    const size_t arena_bytes = (2 * kMaxN + 5 * (kMaxN + kPad)) * sizeof(float) + (4u << 20);
    auto arena = LockedArena::create(arena_bytes);
    if (!arena) return say("  arena: {}", arena.error()), 2;
    say("  [arena]   {:.1f} MiB pre-faulted + {} (quota {:.0f} MiB = min(50% avail, avail-2GiB); avail {:.0f} MiB)",
        double(arena->size()) / (1 << 20), arena->locked() ? kMemLockName : "unlocked (mlock refused: RLIMIT_MEMLOCK)",
        double(arena->quota()) / (1 << 20), double(arena->avail_phys()) / (1 << 20));
    // layout.synthesize: skew each stream's 4 KiB page offset so that loads of A/B never
    // 4K-alias with in-flight stores to an output buffer (identical layout for every impl).
    auto alloc_skewed = [&](uint64_t count, uint64_t skew_bytes) -> float* {
        float* p = arena->alloc<float>(count + skew_bytes / 4);
        return p ? p + skew_bytes / 4 : nullptr;
    };
    float* A = alloc_skewed(kMaxN, 0);
    float* B = alloc_skewed(kMaxN, 1024);
    float* O[5];  // O[4]: Phase 1 axpy initial-Y snapshot
    for (int i = 0; i < 5; ++i) O[i] = alloc_skewed(kMaxN + kPad, 2048 + 512 * uint64_t(i));
    if (!A || !B || !O[4]) return say("  arena exhausted"), 2;

    // ---------------- correctness sweep ---------------------------------------------------
    size_t checks = 0, fails = 0;
    {
        constexpr uint32_t kCanary = 0xDEADBEEF;
        auto expect = [&](bool cond, const std::string& what) {
            ++checks;
            if (!cond) {
                ++fails;
                if (fails <= 10) say("    FAIL: {}", what);
            }
        };
        for (uint64_t i = 0; i < 4096; ++i) {
            A[i] = uniform_pm1();
            B[i] = uniform_pm1();
        }
        // dot: every N in 0..320 plus a few large odd sizes
        std::vector<uint64_t> sizes;
        for (uint64_t n = 0; n <= 320; ++n) sizes.push_back(n);
        for (uint64_t n : {1023ull, 1024ull, 1025ull, 4093ull, 4095ull, 4096ull}) sizes.push_back(n);
        for (uint64_t n : sizes) {
            auto r = ffi_call_dot_f32(dot_u, n, A, B);
            expect(r.has_value(), std::format("dot gate N={}", n));
            if (!r) continue;
            const Exact e = exact_dot(n, A, B);
            expect(within_bound(*r, e, double((n + 31) / 32 + 8)), std::format("dot bound N={} got={} exact={}", n, *r, e.value));
            if (n == 0) expect(*r == 0.0f && !std::signbit(*r), "dot N=0 must be +0.0f");
        }
        expect(ffi_call_dot_f32(dot_u, 0, nullptr, nullptr).value_or(1.0f) == 0.0f, "dot N=0 with NULL pointers");
        expect(!ffi_call_dot_f32(dot_u, 8, A + 1, B).has_value(), "gate rejects misaligned A");
        expect(!ffi_call_dot_f32(dot_u, 8, nullptr, B).has_value(), "gate rejects NULL A");
        expect(!ffi_call_dot_f32(dot_u, 64, A, A + 32).has_value(), "gate rejects overlapping A/B");
        expect(!ffi_call_dot_f32(dot_u, UINT64_MAX / 2, A, B).has_value(), "gate rejects N > UINT64_MAX/4");
        expect(!ffi_call_dot_f32(def.u, 8, A, B).has_value(), "gate rejects ABI mismatch (filter unit as dot)");

        // filter: special values, several thresholds, every AOT regime boundary, canaries after out[N]
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        const float sub = std::numeric_limits<float>::denorm_min();
        constexpr uint64_t kSweepMax = 196609 + 64;
        for (uint64_t i = 0; i < kSweepMax; ++i) {
            const uint64_t r = splitmix64() % 16;
            A[i] = r == 0 ? qnan : r == 1 ? inf : r == 2 ? -inf : r == 3 ? -0.0f : r == 4 ? sub : r == 5 ? -sub : uniform_pm1();
        }
        for (uint64_t n : {2047ull, 2048ull, 2049ull, 3055ull, 3056ull, 3057ull, 4103ull, 7168ull, 7169ull, 8192ull,
                           65536ull + 13, 196608ull, 196609ull}) {
            sizes.push_back(n);
        }
        const float thresholds[] = {0.0f, -0.0f, 0.5f, -inf, inf, qnan, -sub};
        for (auto& v : F) {
            for (uint64_t n : sizes) {
                for (float thr : thresholds) {
                    for (uint64_t i = 0; i < n + kPad; ++i) std::memcpy(&O[0][i], &kCanary, 4);
                    auto r = ffi_call_filter_gt_f32(v.u, n, A, O[0], thr);
                    const uint64_t want = ref_filter(n, A, O[1], thr);
                    expect(r.has_value() && *r == want, std::format("{} filter count N={} thr={}", v.key, n, thr));
                    if (!r || *r != want) continue;
                    expect(std::memcmp(O[0], O[1], want * 4) == 0, std::format("{} filter values N={} thr={}", v.key, n, thr));
                    bool canary_ok = true;
                    for (uint64_t i = n; i < n + kPad; ++i) canary_ok &= std::memcmp(&O[0][i], &kCanary, 4) == 0;
                    expect(canary_ok, std::format("{} filter wrote past out[N-1] N={} thr={}", v.key, n, thr));
                }
            }
            expect(ffi_call_filter_gt_f32(v.u, 0, nullptr, nullptr, 0.0f).value_or(1) == 0, "filter N=0 with NULL");
            expect(!ffi_call_filter_gt_f32(v.u, 64, A, A + 8, 0.0f).has_value(), "gate rejects overlapping A/out");
            expect(!ffi_call_filter_gt_f32(v.u, 8, A, O[0] + 1, 0.0f).has_value(), "gate rejects misaligned out");
        }
        // ---------------- Phase 1: template-free @wave units ----------------------------------
        const size_t wave_checks_start = checks;
        {
            std::vector<uint64_t> wsizes;
            for (uint64_t n = 0; n <= 320; ++n) wsizes.push_back(n);
            for (uint64_t n : {1023ull, 1024ull, 1025ull, 4093ull, 4095ull, 4096ull, 65536ull + 13}) wsizes.push_back(n);
            for (uint64_t i = 0; i < 65536 + 64; ++i) {
                A[i] = uniform_pm1();
                B[i] = uniform_pm1();
            }
            // axpy: strict_ieee + ffma == one rounding: bit-identical to std::fma; canaries after Y[N-1]
            float* Y0 = O[1];
            float* Yj = O[0];
            for (float alpha : {0.75f, -1.5f, 0.0f, -0.0f}) {
                for (uint64_t n : wsizes) {
                    for (uint64_t i = 0; i < n; ++i) Y0[i] = uniform_pm1();
                    std::memcpy(Yj, Y0, n * 4);
                    for (uint64_t i = n; i < n + kPad; ++i) std::memcpy(&Yj[i], &kCanary, 4);
                    auto r = ffi_call_axpy_f32(wax.u, n, A, Yj, alpha);
                    expect(r.has_value(), std::format("axpy gate N={}", n));
                    bool exact = true;
                    for (uint64_t i = 0; i < n; ++i) exact &= fbits(Yj[i]) == fbits(std::fma(alpha, A[i], Y0[i]));
                    expect(exact, std::format("axpy bit-exact vs fma N={} alpha={}", n, alpha));
                    bool canary_ok = true;
                    for (uint64_t i = n; i < n + kPad; ++i) canary_ok &= std::memcmp(&Yj[i], &kCanary, 4) == 0;
                    expect(canary_ok, std::format("axpy wrote past Y[N-1] N={}", n));
                }
            }
            expect(ffi_call_axpy_f32(wax.u, 0, nullptr, nullptr, 1.0f).has_value(), "axpy N=0 with NULL");
            expect(!ffi_call_axpy_f32(wax.u, 64, A, A + 32, 1.0f).has_value(), "axpy gate rejects overlapping X/Y");
            expect(!ffi_call_axpy_f32(wax.u, 8, A, O[0] + 1, 1.0f).has_value(), "axpy gate rejects misaligned Y");
            expect(!ffi_call_axpy_f32(wax.u, 8, nullptr, O[0], 1.0f).has_value(), "axpy gate rejects NULL X");
            expect(!ffi_call_axpy_f32(dot_u, 8, A, O[0], 1.0f).has_value(), "axpy gate rejects ABI mismatch (dot unit)");

            // axpy_f32_aot (Phase 2): same contract, AOT regimes L1 (N <= 4096) / prefetch (N <= 2097152); the
            // DRAM vmovntps regime (N > 2097152) is checked bit-exact in the "aot_nt" benchmark section.
            std::vector<uint64_t> asizes = wsizes;
            for (uint64_t n : {4097ull, 4103ull, 4096ull + 31, 4096ull + 32, 8192ull + 7}) asizes.push_back(n);
            for (float alpha : {0.75f, -1.5f, -0.0f}) {
                for (uint64_t n : asizes) {
                    for (uint64_t i = 0; i < n; ++i) Y0[i] = uniform_pm1();
                    std::memcpy(Yj, Y0, n * 4);
                    for (uint64_t i = n; i < n + kPad; ++i) std::memcpy(&Yj[i], &kCanary, 4);
                    auto r = ffi_call_axpy_f32(aot_u, n, A, Yj, alpha);
                    expect(r.has_value(), std::format("axpy_f32_aot gate N={}", n));
                    bool exact = true;
                    for (uint64_t i = 0; i < n; ++i) exact &= fbits(Yj[i]) == fbits(std::fma(alpha, A[i], Y0[i]));
                    expect(exact, std::format("axpy_f32_aot bit-exact vs fma N={} alpha={}", n, alpha));
                    bool canary_ok = true;
                    for (uint64_t i = n; i < n + kPad; ++i) canary_ok &= std::memcmp(&Yj[i], &kCanary, 4) == 0;
                    expect(canary_ok, std::format("axpy_f32_aot wrote past Y[N-1] N={}", n));
                }
            }
            expect(ffi_call_axpy_f32(aot_u, 0, nullptr, nullptr, 1.0f).has_value(), "axpy_f32_aot N=0 with NULL");
            expect(!ffi_call_axpy_f32(aot_u, 64, A, A + 32, 1.0f).has_value(), "axpy_f32_aot gate rejects overlapping X/Y");
            expect(!ffi_call_axpy_f32(aot_u, 8, A, O[0] + 1, 1.0f).has_value(), "axpy_f32_aot gate rejects misaligned Y");

            // clamp_sum: condition-scaled bound gamma(ceil(N/16)+12) * sum|c(A[i])|; NaN propagates
            const std::pair<float, float> bounds[] = {{-0.5f, 0.25f}, {0.0f, 0.0f}, {-1.0f, 1.0f}, {0.3f, -0.3f}, {-0.0f, 0.75f}};
            for (const auto& [lo, hi] : bounds) {
                for (uint64_t n : wsizes) {
                    auto r = ffi_call_clamp_sum_f32(wcs.u, n, A, lo, hi);
                    expect(r.has_value(), std::format("clamp_sum gate N={}", n));
                    if (!r) continue;
                    const Exact e = exact_clamp_sum(n, A, lo, hi);
                    expect(within_bound(*r, e, double((n + 15) / 16 + 12)),
                           std::format("clamp_sum bound N={} lo={} hi={} got={} exact={}", n, lo, hi, *r, e.value));
                    if (n == 0) expect(fbits(*r) == 0u, "clamp_sum N=0 must be +0.0f");
                }
            }
            {
                const float keep = A[37];
                A[37] = std::numeric_limits<float>::quiet_NaN();
                auto r = ffi_call_clamp_sum_f32(wcs.u, 100, A, -0.5f, 0.5f);
                expect(r.has_value() && std::isnan(*r), "clamp_sum propagates NaN (maxps/minps return the A operand)");
                A[37] = keep;
            }
            expect(!ffi_call_clamp_sum_f32(wcs.u, 8, A + 1, 0.0f, 1.0f).has_value(), "clamp_sum gate rejects misaligned A");
            expect(!ffi_call_clamp_sum_f32(wax.u, 8, A, 0.0f, 1.0f).has_value(), "clamp_sum gate rejects ABI mismatch");

            // wave_dot: same DotF32 ABI/gate as the template unit, bound k = ceil(N/32)+12
            for (uint64_t n : wsizes) {
                auto r = ffi_call_dot_f32(wdot.u, n, A, B);
                expect(r.has_value(), std::format("wave_dot gate N={}", n));
                if (!r) continue;
                const Exact e = exact_dot(n, A, B);
                expect(within_bound(*r, e, double((n + 31) / 32 + 12)), std::format("wave_dot bound N={} got={} exact={}", n, *r, e.value));
                if (n == 0) expect(fbits(*r) == 0u, "wave_dot N=0 must be +0.0f");
            }

            // spmv: SealedCsrMatrix validation + every-row bounds on random jittered matrices
            {
                const uint32_t rp_bad0[] = {1, 2};
                const uint32_t rp_nonmono[] = {0, 3, 2, 4};
                const uint32_t rp_ok[] = {0, 2, 3, 4};
                const uint32_t ci_ok[] = {0, 5, 2, 9};
                const uint32_t ci_oob[] = {0, 5, 10, 9};
                const float vv[] = {1, 2, 3, 4};
                expect(!SealedCsrMatrix::seal(1, 10, rp_bad0, ci_ok, vv).has_value(), "seal rejects row_ptr[0] != 0");
                expect(!SealedCsrMatrix::seal(3, 10, rp_nonmono, ci_ok, vv).has_value(), "seal rejects non-monotone row_ptr");
                expect(!SealedCsrMatrix::seal(3, 10, rp_ok, ci_oob, vv).has_value(), "seal rejects col_idx >= NCols");
                expect(!SealedCsrMatrix::seal(3, 10, rp_ok, nullptr, vv).has_value(), "seal rejects NULL col_idx with NNZ > 0");
                expect(!SealedCsrMatrix::seal(3, 10, rp_ok, ci_ok, nullptr).has_value(), "seal rejects NULL val with NNZ > 0");
                expect(!SealedCsrMatrix::seal(3, 10, nullptr, ci_ok, vv).has_value(), "seal rejects NULL row_ptr");
                expect(!SealedCsrMatrix::seal(3, 0, rp_ok, ci_ok, vv).has_value(), "seal rejects NCols = 0");
                expect(!SealedCsrMatrix::seal(3, 0x80000000ull, rp_ok, ci_ok, vv).has_value(), "seal rejects NCols > INT32_MAX");
                expect(!SealedCsrMatrix::seal(3, 10, rp_ok, ci_ok, reinterpret_cast<const float*>(ci_ok + 1)).has_value(),
                       "seal rejects overlapping col_idx / val");
                auto M = SealedCsrMatrix::seal(3, 10, rp_ok, ci_ok, vv);
                expect(M.has_value(), "seal accepts a valid 3x10 CSR");
                if (M) {
#ifdef _WIN32
                    MEMORY_BASIC_INFORMATION mbi{};
                    expect(VirtualQuery(M->image(), &mbi, sizeof(mbi)) == sizeof(mbi) && mbi.Protect == PAGE_READONLY,
                           "sealed CSR image is PAGE_READONLY");
#else
                    expect(plat::query_protection(M->image()) == std::optional<std::string>("r--"),
                           "sealed CSR image is PAGE_READONLY");
#endif
                    expect(!ffi_call_spmv_csr_f32(wsp.u, SealedCsrMatrix{}, B, 10, O[2]).has_value(), "spmv gate rejects unsealed matrix");
                    expect(!ffi_call_spmv_csr_f32(wsp.u, *M, B, 11, O[2]).has_value(), "spmv gate rejects len(X) != NCols");
                    expect(!ffi_call_spmv_csr_f32(wsp.u, *M, B + 1, 10, O[2]).has_value(), "spmv gate rejects misaligned X");
                    expect(!ffi_call_spmv_csr_f32(wsp.u, *M, B, 10, B).has_value(), "spmv gate rejects overlapping X/Y");
                    expect(!ffi_call_spmv_csr_f32(wsp.u, *M, B, 10, nullptr).has_value(), "spmv gate rejects NULL Y");
                    expect(!ffi_call_spmv_csr_f32(wsp.u, *M, nullptr, 10, O[2]).has_value(), "spmv gate rejects NULL X");
                    expect(!ffi_call_spmv_csr_f32(wax.u, *M, B, 10, O[2]).has_value(), "spmv gate rejects ABI mismatch");
                }
                static constexpr uint32_t kAvg[] = {1, 3, 7, 8, 9, 16, 33, 64};
                for (int trial = 0; trial < 40; ++trial) {
                    const uint64_t nrows = trial == 0 ? 0 : 1 + splitmix64() % 400;
                    const uint64_t ncols = 1 + splitmix64() % 6000;
                    const CsrHost h = make_csr(nrows, ncols, kAvg[trial % 8], trial % 2 == 0);
                    auto Mt = SealedCsrMatrix::seal(h.nrows, h.ncols, h.rp.data(), h.ci.data(), h.v.data());
                    expect(Mt.has_value(), std::format("seal random CSR trial {}: {}", trial, Mt ? "" : Mt.error()));
                    if (!Mt) continue;
                    for (uint64_t i = 0; i < ncols; ++i) B[i] = uniform_pm1();
                    float* Ys = O[2];
                    for (uint64_t i = 0; i < nrows + kPad; ++i) std::memcpy(&Ys[i], &kCanary, 4);
                    auto r = ffi_call_spmv_csr_f32(wsp.u, *Mt, B, ncols, Ys);
                    expect(r.has_value(), std::format("spmv gate trial {}", trial));
                    if (!r) continue;
                    const RowCheck rc = check_spmv_rows(*Mt, B, Ys, true);
                    expect(rc.failed == 0, std::format("spmv trial {}: {}/{} rows outside gamma(ceil(len/8)+8) bound", trial, rc.failed, rc.rows));
                    bool canary_ok = true;
                    for (uint64_t i = nrows; i < nrows + kPad; ++i) canary_ok &= std::memcmp(&Ys[i], &kCanary, 4) == 0;
                    expect(canary_ok, std::format("spmv wrote past Y[NRows-1] trial {}", trial));
                    expect(Mt->intact(), std::format("sealed CSR digest unchanged after the call (trial {})", trial));
                }
            }
        }
        const size_t wave_checks = checks - wave_checks_start;
        say("  [check]   correctness sweep: {}/{} passed ({} filter lowerings; N=0..320 + regime boundaries up to 196609; "
            "NaN/Inf/-0/subnormal; canaries; gate rejections; {} template-free @wave checks: axpy bit-exact vs fma, "
            "clamp_sum gamma(ceil(N/16)+12) / wave_dot gamma(ceil(N/32)+12) bounds, 40 sealed CSR matrices row-by-row, seal/gate negatives)",
            checks - fails, checks, std::size(F), wave_checks);
        if (fails) {
            if (json) {
                jot_io::println("{}", JObj()
                                       .add("schema", jstr("jot.bench/1"))
                                       .add("result", jstr("CHECK FAILURES"))
                                       .add("correctness", JObj()
                                                               .add("checks", jnum(uint64_t(checks)))
                                                               .add("failed", jnum(uint64_t(fails)))
                                                               .str())
                                       .str());
            }
            return 3;
        }
    }

    // ---------------- benchmarks ----------------------------------------------------------
    struct Size {
        const char* level;
        uint64_t n;
        size_t samples, warmup;
    };
    const Size kSizes[] = {{"L1", 2048, 4001, 50}, {"L2", 65536, 801, 10}, {"L3", 1048576, 151, 3}};
    struct Sel {
        double target;
        float thr;  // A ~ U[-1, 1): P(A > thr) = (1 - thr) / 2
    };
    const Sel kSels[] = {{0.5, 0.0f}, {0.1, 0.8f}, {0.9, -0.8f}};
    const auto start_reading = thermal.sample();
    bool all_ok = true;
    JArr levels_json;
    struct Summary {
        std::string level;
        double sel;
        std::vector<std::pair<std::string, double>> ns;
    };
    std::vector<Summary> summary;
    JArr wave_dense_json, wave_sparse_json;
    // Generic table printer for the Phase 1 rows (first row = reference).
    auto print_table = [&](const std::vector<Row>& rows, double bytes, double work, const char* unit, double core_per_tsc) {
        const double ref_ticks = rows.front().st.median;
        for (const Row& r : rows) {
            const double ns = r.st.median / timer.tsc_ghz();
            const double core_cyc = r.st.median * core_per_tsc;
            say("   {:<14} {:<38} {:>11.1f} {:>11.0f} {:>8.1f} {:>6.2f} {:<3} {:>8}  {}{}", &r == &rows.front() ? r.kernel : "", r.impl,
                ns, core_cyc, bytes / ns, work / std::max(core_cyc, 1.0), unit,
                &r == &rows.front() ? std::string("--") : std::format("{:.2f}x", r.st.median / std::max(ref_ticks, 1.0)), r.check,
                r.st.migrated ? std::format(" [{} migrated samples dropped]", r.st.migrated) : "");
        }
    };
    for (const Size& sz : kSizes) {
        const uint64_t n = sz.n;
        for (uint64_t i = 0; i < n; ++i) {
            A[i] = uniform_pm1();
            B[i] = uniform_pm1();
        }
        const auto reading = thermal.sample();
        const double core_per_tsc = reading.core_ghz / timer.tsc_ghz();
        say("");
        say("== {}  N={}  ({} KiB per array)   core {:.3f} GHz (drift {:+.2f}%), TSC/wall dev {:.3f}%{}", sz.level, n,
            n * 4 / 1024, reading.core_ghz, -reading.drop * 100, reading.tsc_wall_dev * 100,
            reading.throttling ? "  ** THROTTLING SUSPECTED **" : "");
        say("   {:<14} {:<38} {:>11} {:>11} {:>8} {:>10} {:>9}  {}", "kernel", "implementation", "median ns", "core cyc",
            "GB/s", "work/cyc", "vs dflt", "check");
        auto print_rows = [&](const std::vector<Row>& rows, double bytes, double work) {
            const double ref_ticks = rows.front().st.median;
            for (const Row& r : rows) {
                const double ns = r.st.median / timer.tsc_ghz();
                const double core_cyc = r.st.median * core_per_tsc;
                const bool is_dot = r.kernel == "dot_f32";
                say("   {:<14} {:<38} {:>11.1f} {:>11.0f} {:>8.1f} {:>6.2f} {:<3} {:>8}  {}{}", &r == &rows.front() ? r.kernel : "",
                    r.impl, ns, core_cyc, bytes / ns, work / std::max(core_cyc, 1.0), is_dot ? "FLP" : "elt",
                    &r == &rows.front() ? std::string("--") : std::format("{:.2f}x", r.st.median / std::max(ref_ticks, 1.0)),
                    r.check, r.st.migrated ? std::format(" [{} migrated samples dropped]", r.st.migrated) : "");
            }
        };

        // ---- dot: validate each implementation, then time all of them interleaved ----
        const Exact ex = exact_dot(n, A, B);
        std::vector<Row> drows;
        std::vector<std::function<void()>> dot_fns;
        auto dot_row = [&](const char* impl, const char* key, bool is_jot, auto fn, double k) {
            Row r{"dot_f32", impl, key};
            r.is_jot = is_jot;
            r.is_default = is_jot;
            const float v = fn();
            r.ok = within_bound(v, ex, k);
            r.check = std::format("{} |err|/sum|ab|={:.1e}", r.ok ? "ok" : "FAIL",
                                  std::abs(double(v) - ex.value) / std::max(ex.abs_sum, 1e-300));
            drows.push_back(r);
            dot_fns.push_back([fn] { g_sink_f = fn(); });
        };
        dot_row("jot (TCB-verified, FFI-gated)", "default", true, [&] { return *ffi_call_dot_f32(dot_u, n, A, B); },
                double((n + 31) / 32 + 8));
        dot_row("msvc /O2 /arch:AVX2 /fp:precise", "msvc_precise", false, [&] { return msvc_dot_precise(n, A, B); }, double(n));
        dot_row("msvc /O2 /arch:AVX2 fast-math", "msvc_fast", false, [&] { return msvc_dot_fast(n, A, B); }, double(n));
        const auto dot_st = timer.measure_interleaved(dot_fns, sz.samples, sz.warmup);
        for (size_t j = 0; j < dot_st.size(); ++j) drows[j].st = dot_st[j];
        const double dot_bytes = 8.0 * double(n), dot_work = 2.0 * double(n);
        print_rows(drows, dot_bytes, dot_work);
        JArr dot_json;
        for (const Row& r : drows) {
            all_ok &= r.ok;
            dot_json.add(timing_json(r, timer.tsc_ghz(), core_per_tsc, dot_bytes, dot_work));
        }

        // ---- filter: per selectivity, validate into private buffers; time with one shared output buffer ----
        JArr filt_json;
        for (const Sel& sel : kSels) {
            const float thr = sel.thr;
            const uint64_t want = ref_filter(n, A, O[3], thr);
            std::vector<Row> frows;
            std::vector<std::function<void()>> filt_fns;
            auto filt_row = [&](const char* impl, const char* key, bool is_jot, bool is_default, auto fn, float* check_out) {
                Row r{"filter_gt_f32", impl, key};
                r.is_jot = is_jot;
                r.is_default = is_default;
                const uint64_t c = fn(check_out);
                r.ok = c == want && std::memcmp(check_out, O[3], want * 4) == 0;
                r.check = std::format("{} cnt={} ({:.1f}% sel)", r.ok ? "ok" : "FAIL", c, 100.0 * double(c) / double(n));
                frows.push_back(r);
                filt_fns.push_back([fn, out = O[0]] { g_sink_u = fn(out); });
            };
            // default first (reference row), then the other lowerings, then MSVC.
            filt_row(def.label, def.key, true, true, [&](float* o) { return *ffi_call_filter_gt_f32(def.u, n, A, o, thr); }, O[0]);
            for (auto& v : F) {
                if (&v == &def) continue;
                filt_row(v.label, v.key, true, false,
                         [&, u = &v.u](float* o) { return *ffi_call_filter_gt_f32(*u, n, A, o, thr); }, O[0]);
            }
            filt_row("msvc /O2 /arch:AVX2 /fp:precise", "msvc_precise", false, false,
                     [&](float* o) { return msvc_filter_precise(n, A, o, thr); }, O[1]);
            filt_row("msvc /O2 /arch:AVX2 fast-math", "msvc_fast", false, false,
                     [&](float* o) { return msvc_filter_fast(n, A, o, thr); }, O[2]);
            filt_row("msvc branchless scalar (precise)", "msvc_branchless", false, false,
                     [&](float* o) { return msvc_filter_branchless(n, A, o, thr); }, O[1]);
            const auto filt_st = timer.measure_interleaved(filt_fns, sz.samples, sz.warmup);
            for (size_t j = 0; j < filt_st.size(); ++j) frows[j].st = filt_st[j];
            say("   -- filter_gt_f32 @ {:.0f}% selectivity (thr={})", sel.target * 100, thr);
            const double fbytes = 4.0 * double(n) + 4.0 * double(want), fwork = double(n);
            print_rows(frows, fbytes, fwork);
            JArr rows_json;
            Summary sm{sz.level, sel.target, {}};
            for (const Row& r : frows) {
                all_ok &= r.ok;
                rows_json.add(timing_json(r, timer.tsc_ghz(), core_per_tsc, fbytes, fwork));
                sm.ns.emplace_back(r.key, r.st.median / timer.tsc_ghz());
            }
            summary.push_back(std::move(sm));
            filt_json.add(JObj()
                              .add("selectivity_target", jnum(sel.target))
                              .add("threshold", jnum(double(thr)))
                              .add("count", jnum(want))
                              .add("selectivity", jnum(double(want) / double(n)))
                              .add("rows", rows_json.str())
                              .str());
        }
        // ---- Phase 1: template-free @wave units (dense) ----------------------------------------
        JObj wlevel;
        wlevel.add("level", jstr(sz.level)).add("n", jnum(n)).add("kib_per_array", jnum(n * 4 / 1024));
        {
            // axpy: Y = fma(alpha, X, Y) in place. Validate each implementation into a private
            // buffer, then time all of them on ONE shared Y buffer (identical page offsets).
            const float alpha = 0.75f;
            float* Y0 = O[4];
            for (uint64_t i = 0; i < n; ++i) Y0[i] = uniform_pm1();
            std::vector<Row> rows;
            std::vector<std::function<void()>> fns;
            auto axpy_row = [&](const char* impl, const char* key, bool is_jot, auto fn, float* y, bool fused) {
                Row r{"axpy_f32", impl, key};
                r.is_jot = is_jot;
                r.is_default = is_jot;
                std::memcpy(y, Y0, n * 4);
                fn(y);
                uint64_t bad = 0;
                double worst = 0;
                for (uint64_t i = 0; i < n; ++i) {
                    const double ax = double(alpha) * double(A[i]);
                    const double exact = ax + double(Y0[i]);
                    const double err = std::abs(double(y[i]) - exact), mag = std::abs(ax) + std::abs(double(Y0[i]));
                    if (mag > 0) worst = std::max(worst, err / mag);
                    if (fused ? fbits(y[i]) != fbits(std::fma(alpha, A[i], Y0[i])) : err > gamma_k(2) * mag * (1 + 1e-9)) ++bad;
                }
                r.ok = bad == 0;
                r.check = std::format("{} {} max|err|/(|ax|+|y|)={:.1e}", r.ok ? "ok" : "FAIL", fused ? "bit-exact fma" : "gamma2", worst);
                rows.push_back(r);
                fns.push_back([fn, shared = O[0]] { fn(shared); });
            };
            std::memcpy(O[0], Y0, n * 4);
            axpy_row("jot @wave (uop.lower, FFI-gated)", "default", true,
                     [&](float* y) { (void)ffi_call_axpy_f32(wax.u, n, A, y, alpha); }, O[1], true);
            axpy_row("msvc /O2 /arch:AVX2 /fp:precise", "msvc_precise", false, [&](float* y) { msvc_axpy_precise(n, A, y, alpha); },
                     O[2], false);
            axpy_row("msvc /O2 /arch:AVX2 fast-math", "msvc_fast", false, [&](float* y) { msvc_axpy_fast(n, A, y, alpha); }, O[3],
                     false);
            const auto st = timer.measure_interleaved(fns, sz.samples, sz.warmup);
            for (size_t j = 0; j < st.size(); ++j) rows[j].st = st[j];
            say("   -- axpy_f32 (template-free @wave, strict_ieee, unroll 4)");
            const double bytes = 12.0 * double(n), work = 2.0 * double(n);
            print_table(rows, bytes, work, "FLP", core_per_tsc);
            JArr j;
            for (const Row& r : rows) {
                all_ok &= r.ok;
                j.add(timing_json(r, timer.tsc_ghz(), core_per_tsc, bytes, work));
            }
            wlevel.add("axpy_f32", j.str());
        }
        {
            const float lo = -0.5f, hi = 0.25f;
            const Exact e = exact_clamp_sum(n, A, lo, hi);
            std::vector<Row> rows;
            std::vector<std::function<void()>> fns;
            auto cs_row = [&](const char* impl, const char* key, bool is_jot, auto fn, double k) {
                Row r{"clamp_sum_f32", impl, key};
                r.is_jot = is_jot;
                r.is_default = is_jot;
                const float v = fn();
                r.ok = within_bound(v, e, k);
                r.check = std::format("{} |err|/sum|c|={:.1e}", r.ok ? "ok" : "FAIL", std::abs(double(v) - e.value) / std::max(e.abs_sum, 1e-300));
                rows.push_back(r);
                fns.push_back([fn] { g_sink_f = fn(); });
            };
            cs_row("jot @wave (uop.lower, FFI-gated)", "default", true, [&] { return *ffi_call_clamp_sum_f32(wcs.u, n, A, lo, hi); },
                   double((n + 15) / 16 + 12));
            cs_row("msvc /O2 /arch:AVX2 /fp:precise", "msvc_precise", false, [&] { return msvc_clamp_sum_precise(n, A, lo, hi); },
                   double(n));
            cs_row("msvc /O2 /arch:AVX2 fast-math", "msvc_fast", false, [&] { return msvc_clamp_sum_fast(n, A, lo, hi); }, double(n));
            const auto st = timer.measure_interleaved(fns, sz.samples, sz.warmup);
            for (size_t j = 0; j < st.size(); ++j) rows[j].st = st[j];
            say("   -- clamp_sum_f32 (template-free @wave, bounded_reassoc, unroll 2 partial sums, select-masked tail)");
            const double bytes = 4.0 * double(n), work = double(n);
            print_table(rows, bytes, work, "elt", core_per_tsc);
            JArr j;
            for (const Row& r : rows) {
                all_ok &= r.ok;
                j.add(timing_json(r, timer.tsc_ghz(), core_per_tsc, bytes, work));
            }
            wlevel.add("clamp_sum_f32", j.str());
        }
        {
            std::vector<Row> rows;
            std::vector<std::function<void()>> fns;
            auto wd_row = [&](const char* impl, const char* key, bool is_jot, auto fn, double k) {
                Row r{"wave_dot_f32", impl, key};
                r.is_jot = is_jot;
                r.is_default = std::string_view(key) == "default";
                const float v = fn();
                r.ok = within_bound(v, ex, k);
                r.check = std::format("{} |err|/sum|ab|={:.1e}", r.ok ? "ok" : "FAIL", std::abs(double(v) - ex.value) / std::max(ex.abs_sum, 1e-300));
                rows.push_back(r);
                fns.push_back([fn] { g_sink_f = fn(); });
            };
            wd_row("jot @wave (uop.lower, FFI-gated)", "default", true, [&] { return *ffi_call_dot_f32(wdot.u, n, A, B); },
                   double((n + 31) / 32 + 12));
            wd_row("jot v0.1 template dot_f32.fma4x8", "template", true, [&] { return *ffi_call_dot_f32(dot_u, n, A, B); },
                   double((n + 31) / 32 + 8));
            wd_row("msvc /O2 /arch:AVX2 /fp:precise", "msvc_precise", false, [&] { return msvc_dot_precise(n, A, B); }, double(n));
            wd_row("msvc /O2 /arch:AVX2 fast-math", "msvc_fast", false, [&] { return msvc_dot_fast(n, A, B); }, double(n));
            const auto st = timer.measure_interleaved(fns, sz.samples, sz.warmup);
            for (size_t j = 0; j < st.size(); ++j) rows[j].st = st[j];
            say("   -- wave_dot_f32 (template-free @wave vs the hand-written v0.1 template)");
            const double bytes = 8.0 * double(n), work = 2.0 * double(n);
            print_table(rows, bytes, work, "FLP", core_per_tsc);
            JArr j;
            for (const Row& r : rows) {
                all_ok &= r.ok;
                j.add(timing_json(r, timer.tsc_ghz(), core_per_tsc, bytes, work));
            }
            wlevel.add("wave_dot_f32", j.str());
        }
        wave_dense_json.add(wlevel.str());

        levels_json.add(JObj()
                            .add("level", jstr(sz.level))
                            .add("n", jnum(n))
                            .add("kib_per_array", jnum(n * 4 / 1024))
                            .add("samples", jnum(uint64_t(sz.samples)))
                            .add("core_ghz", jnum(reading.core_ghz))
                            .add("core_drift", jnum(-reading.drop))
                            .add("tsc_wall_dev", jnum(reading.tsc_wall_dev))
                            .add("throttling", jbool(reading.throttling))
                            .add("dot_f32", dot_json.str())
                            .add("filter_gt_f32", filt_json.str())
                            .str());
    }
    // ---------------- Phase 1: sealed CSR SpMV (gather) -------------------------------------
    {
        struct SpCfg {
            const char* level;
            const char* pattern;
            uint64_t nnz;      // target non-zeros (val + col_idx = 8 B each)
            uint32_t avg;      // mean non-zeros per row (jittered +-avg/2, ~1/64 empty rows)
            uint64_t ncols;    // 0: square (ncols = max(nrows, 256))
            size_t samples, warmup;
        };
        std::vector<SpCfg> cfgs;
        for (uint32_t avg : {16u, 32u, 64u}) {
            cfgs.push_back({"L1", "banded", 2048, avg, 0, 4001, 50});
            cfgs.push_back({"L2", "banded", 65536, avg, 0, 801, 10});
            cfgs.push_back({"L3", "banded", 1u << 20, avg, 0, 151, 3});
            cfgs.push_back({"L2", "random", 65536, avg, 65536, 801, 10});
        }
        std::stable_sort(cfgs.begin(), cfgs.end(), [](const SpCfg& a, const SpCfg& b) {
            return std::string_view(a.pattern) < std::string_view(b.pattern) ||
                   (std::string_view(a.pattern) == b.pattern && std::string_view(a.level) < b.level);
        });
        for (const SpCfg& cfg : cfgs) {
            const uint64_t nrows = cfg.nnz / cfg.avg;
            const uint64_t ncols = cfg.ncols ? cfg.ncols : std::max<uint64_t>(nrows, 256);
            const CsrHost h = make_csr(nrows, ncols, cfg.avg, std::string_view(cfg.pattern) == "banded");
            auto M = SealedCsrMatrix::seal(h.nrows, h.ncols, h.rp.data(), h.ci.data(), h.v.data());
            if (!M) return say("  {}", M.error()), 3;
            float* X = B;
            for (uint64_t i = 0; i < ncols; ++i) X[i] = uniform_pm1();
            const auto reading = thermal.sample();
            const double core_per_tsc = reading.core_ghz / timer.tsc_ghz();
            say("");
            say("== spmv_csr_f32  {} {}  avg {} nnz/row  NRows={} NCols={} NNZ={} ({} KiB val+col_idx)   core {:.3f} GHz", cfg.level,
                cfg.pattern, cfg.avg, nrows, ncols, M->nnz(), M->nnz() * 8 / 1024, reading.core_ghz);
            std::vector<Row> rows;
            std::vector<std::function<void()>> fns;
            uint64_t rows_checked = 0;
            auto sp_row = [&](const char* impl, const char* key, bool is_jot, auto fn, float* y) {
                Row r{"spmv_csr_f32", impl, key};
                r.is_jot = is_jot;
                r.is_default = is_jot;
                for (uint64_t i = 0; i < nrows; ++i) y[i] = std::numeric_limits<float>::quiet_NaN();
                fn(y);
                const RowCheck rc = check_spmv_rows(*M, X, y, is_jot);
                rows_checked += rc.rows;
                r.ok = rc.failed == 0;
                r.check = std::format("{} {}/{} rows in bound, worst |err|/sum|vx|={:.1e}", r.ok ? "ok" : "FAIL", rc.rows - rc.failed,
                                      rc.rows, rc.worst);
                rows.push_back(r);
                fns.push_back([fn, shared = O[3]] { fn(shared); });
            };
            const SealedCsrMatrix& Mr = *M;
            sp_row("jot @wave (vgatherdps, sealed CSR)", "default", true,
                   [&](float* y) { (void)ffi_call_spmv_csr_f32(wsp.u, Mr, X, ncols, y); }, O[0]);
            sp_row("msvc /O2 /arch:AVX2 /fp:precise", "msvc_precise", false,
                   [&](float* y) { msvc_spmv_precise(nrows, Mr.row_ptr(), Mr.col_idx(), Mr.val(), X, y); }, O[1]);
            sp_row("msvc /O2 /arch:AVX2 fast-math", "msvc_fast", false,
                   [&](float* y) { msvc_spmv_fast(nrows, Mr.row_ptr(), Mr.col_idx(), Mr.val(), X, y); }, O[2]);
            const auto st = timer.measure_interleaved(fns, cfg.samples, cfg.warmup);
            for (size_t j = 0; j < st.size(); ++j) rows[j].st = st[j];
            say("   {:<14} {:<38} {:>11} {:>11} {:>8} {:>10} {:>9}  {}", "kernel", "implementation", "median ns", "core cyc", "GB/s",
                "work/cyc", "vs dflt", "check");
            // bytes: val + col_idx + gathered X (4 B per nnz) + row_ptr + Y
            const double bytes = 12.0 * double(M->nnz()) + 8.0 * double(nrows), work = 2.0 * double(M->nnz());
            print_table(rows, bytes, work, "FLP", core_per_tsc);
            JArr j;
            for (const Row& r : rows) {
                all_ok &= r.ok;
                j.add(timing_json(r, timer.tsc_ghz(), core_per_tsc, bytes, work));
            }
            wave_sparse_json.add(JObj()
                                     .add("level", jstr(cfg.level))
                                     .add("pattern", jstr(cfg.pattern))
                                     .add("avg_nnz_per_row", jnum(uint64_t(cfg.avg)))
                                     .add("nrows", jnum(nrows))
                                     .add("ncols", jnum(ncols))
                                     .add("nnz", jnum(M->nnz()))
                                     .add("matrix_kib", jnum(M->nnz() * 8 / 1024))
                                     .add("sealed_sha256", jstr(to_hex(M->digest())))
                                     .add("rows_checked", jnum(rows_checked))
                                     .add("core_ghz", jnum(reading.core_ghz))
                                     .add("throttling", jbool(reading.throttling))
                                     .add("rows", j.str())
                                     .str());
        }
    }

    // ---------------- Phase 1.2: register-tiled gemm_f32 vs MSVC ---------------------------------
    JArr gemm_shapes_json;
    uint64_t gemm_elems_checked = 0;
    {
        struct GemmShape {
            const char* label;
            size_t M, N, K;
            size_t samples, warmup;
        };
        const GemmShape kShapes[] = {
            {"L1_48", 48, 48, 48, 2001, 20},    {"edge_127", 127, 131, 113, 301, 5}, {"L2_192", 192, 192, 192, 201, 3},
            {"L2_256", 256, 256, 256, 101, 2},  {"L3_512", 512, 512, 512, 51, 1},
        };
        const size_t mc = prof->gemm_mc, kc = prof->gemm_kc, nc = prof->gemm_nc;
        GemmWorkspace ws;
        if (!ws.reserve(mc * kc, nc * kc)) return say("  gemm workspace reservation failed"), 2;
        constexpr size_t kMaxElems = 512 * 512;
        struct AlignedBuf {
            float* p = nullptr;
            explicit AlignedBuf(size_t n) : p(static_cast<float*>(plat::aligned_malloc(n * sizeof(float), 64))) {
                if (p) std::fill(p, p + n, 0.0f);
            }
            ~AlignedBuf() { plat::aligned_free(p); }
        };
        AlignedBuf gA(kMaxElems), gB(kMaxElems), gC(kMaxElems), gC0(kMaxElems), gV(kMaxElems);
        if (!gA.p || !gB.p || !gC.p || !gC0.p || !gV.p) return say("  gemm buffers: allocation failed"), 2;
        std::vector<double> ref(kMaxElems), refabs(kMaxElems);
        say("");
        say("== gemm_f32  C = alpha*A*B + beta*C  (jot: superopt winner {} via ffi_call_gemm_f32, mc={} kc={} nc={}, reused GemmWorkspace)",
            schedule_str(so->winner), mc, kc, nc);
        say("   {:<9} {:>13}  {:>11} {:>8} {:>8}  {:>11} {:>8}  {:>11} {:>8}  {:>11} {:>8}  {:>7} {:>7} {:>7}  {}", "shape", "M x N x K",
            "jot ns", "FLOP/cyc", "GFLOP/s", "prec ns", "FLOP/cyc", "fast ns", "FLOP/cyc", "blk ns", "FLOP/cyc", "x prec", "x fast", "x blk",
            "check");
        for (const GemmShape& sh : kShapes) {
            const size_t M = sh.M, N = sh.N, K = sh.K;
            float* Ag = gA.p;
            float* Bg = gB.p;
            float* Cg = gC.p;
            float* C0 = gC0.p;
            float* V = gV.p;
            for (size_t i = 0; i < M * K; ++i) Ag[i] = uniform_pm1();
            for (size_t i = 0; i < K * N; ++i) Bg[i] = uniform_pm1();
            for (size_t i = 0; i < M * N; ++i) C0[i] = uniform_pm1();
            // double reference (products of binary32 are exact in binary64) + sum|a*b| per element
            std::fill(ref.begin(), ref.begin() + std::ptrdiff_t(M * N), 0.0);
            std::fill(refabs.begin(), refabs.begin() + std::ptrdiff_t(M * N), 0.0);
            for (size_t i = 0; i < M; ++i) {
                for (size_t k = 0; k < K; ++k) {
                    const double a = Ag[i * K + k];
                    for (size_t j = 0; j < N; ++j) {
                        const double p = a * double(Bg[k * N + j]);
                        ref[i * N + j] += p;
                        refabs[i * N + j] += std::abs(p);
                    }
                }
            }
            const double g_jot = gamma_k(double(K + 2));       // Higham: one rounding per fma + alpha + beta
            const double g_msvc = gamma_k(double(2 * K + 3));  // unfused mul + add per step (+ alpha, beta)
            double worst_jot = 0;
            bool jot_ok = true, base_ok = true;
            // validate(fn, alpha, beta, bound): C <- NaN (beta == 0) or C0, run, check every element
            auto validate = [&](auto&& fn, float alpha, float beta, double g, double* worst) {
                for (size_t i = 0; i < M * N; ++i) V[i] = beta == 0.0f ? std::numeric_limits<float>::quiet_NaN() : C0[i];
                if (!fn(alpha, beta, V)) return false;
                bool ok = true;
                for (size_t i = 0; i < M * N; ++i) {
                    const double cin = beta == 0.0f ? 0.0 : double(C0[i]);
                    const double want = double(alpha) * ref[i] + double(beta) * cin;
                    const double scale = std::abs(double(alpha)) * refabs[i] + std::abs(double(beta) * cin);
                    const double err = std::abs(double(V[i]) - want);
                    if (!(err <= g * scale * (1 + 1e-9) + 1e-300)) ok = false;  // NaN fails
                    if (worst && scale > 0) *worst = std::max(*worst, err / scale);
                }
                gemm_elems_checked += M * N;
                return ok;
            };
            auto jot_fn = [&](float alpha, float beta, float* C) {
                return ffi_call_gemm_f32(gemm_u, M, N, K, alpha, Ag, K, Bg, N, beta, C, N, mc, kc, nc, &ws).has_value();
            };
            auto prec_fn = [&](float alpha, float beta, float* C) { return msvc_gemm_precise(M, N, K, alpha, Ag, Bg, beta, C), true; };
            auto fast_fn = [&](float alpha, float beta, float* C) { return msvc_gemm_fast(M, N, K, alpha, Ag, Bg, beta, C), true; };
            auto blk_fn = [&](float alpha, float beta, float* C) { return msvc_gemm_blocked_fast(M, N, K, alpha, Ag, Bg, beta, C), true; };
            for (const auto& [alpha, beta] : {std::pair{1.0f, 0.0f}, std::pair{0.75f, 0.5f}}) {
                jot_ok &= validate(jot_fn, alpha, beta, g_jot, &worst_jot);
                base_ok &= validate(prec_fn, alpha, beta, g_msvc, nullptr);
                base_ok &= validate(fast_fn, alpha, beta, g_msvc, nullptr);
                base_ok &= validate(blk_fn, alpha, beta, g_msvc, nullptr);
            }
            // gate negatives on this shape (no execution)
            jot_ok &= !ffi_call_gemm_f32(gemm_u, M, N, K, 1.0f, Ag, K - 1, Bg, N, 0.0f, Cg, N, mc, kc, nc, &ws).has_value();
            jot_ok &= !ffi_call_gemm_f32(gemm_u, M, N, K, 1.0f, Ag, K, Bg, N, 0.0f, Ag, N, mc, kc, nc, &ws).has_value();
            jot_ok &= !ffi_call_gemm_f32(dot_u, M, N, K, 1.0f, Ag, K, Bg, N, 0.0f, Cg, N, mc, kc, nc, &ws).has_value();

            // timing: alpha = 1, beta = 0 (idempotent), one shared C buffer, block-interleaved
            std::vector<std::function<void()>> fns{
                [&] { (void)ffi_call_gemm_f32(gemm_u, M, N, K, 1.0f, Ag, K, Bg, N, 0.0f, Cg, N, mc, kc, nc, &ws); },
                [&] { msvc_gemm_precise(M, N, K, 1.0f, Ag, Bg, 0.0f, Cg); },
                [&] { msvc_gemm_fast(M, N, K, 1.0f, Ag, Bg, 0.0f, Cg); },
                [&] { msvc_gemm_blocked_fast(M, N, K, 1.0f, Ag, Bg, 0.0f, Cg); },
            };
            const auto reading = thermal.sample();
            const double core_per_tsc = reading.core_ghz / timer.tsc_ghz();
            const auto st = timer.measure_interleaved(fns, sh.samples, sh.warmup);
            const double flops = 2.0 * double(M) * double(N) * double(K);
            auto ns = [&](size_t j) { return std::max(st[j].median, 1.0) / timer.tsc_ghz(); };
            auto fpc = [&](size_t j) { return flops / (std::max(st[j].median, 1.0) * core_per_tsc); };
            const bool passed = jot_ok && base_ok;
            all_ok &= passed;
            say("   {:<9} {:>13}  {:>11.0f} {:>8.2f} {:>8.1f}  {:>11.0f} {:>8.2f}  {:>11.0f} {:>8.2f}  {:>11.0f} {:>8.2f}  {:>6.2f}x {:>6.2f}x {:>6.2f}x  {} "
                "max|err|/scale={:.1e} (gamma(K+2)={:.1e})",
                sh.label, std::format("{}x{}x{}", M, N, K), ns(0), fpc(0), flops / ns(0), ns(1), fpc(1), ns(2), fpc(2), ns(3), fpc(3),
                ns(1) / ns(0), ns(2) / ns(0), ns(3) / ns(0), passed ? "ok" : "FAIL", worst_jot, g_jot);
            gemm_shapes_json.add(JObj()
                                     .add("label", jstr(sh.label))
                                     .add("M", jnum(uint64_t(M)))
                                     .add("N", jnum(uint64_t(N)))
                                     .add("K", jnum(uint64_t(K)))
                                     .add("samples", jnum(uint64_t(st[0].samples)))
                                     .add("core_ghz", jnum(reading.core_ghz))
                                     .add("jot_ns", jnum(ns(0)))
                                     .add("jot_flop_per_cyc", jnum(fpc(0)))
                                     .add("jot_gflops", jnum(flops / ns(0)))
                                     .add("prec_ns", jnum(ns(1)))
                                     .add("prec_flop_per_cyc", jnum(fpc(1)))
                                     .add("fast_ns", jnum(ns(2)))
                                     .add("fast_flop_per_cyc", jnum(fpc(2)))
                                     .add("blocked_fast_ns", jnum(ns(3)))
                                     .add("blocked_fast_flop_per_cyc", jnum(fpc(3)))
                                     .add("speedup_prec", jnum(ns(1) / ns(0)))
                                     .add("speedup_fast", jnum(ns(2) / ns(0)))
                                     .add("speedup_blocked_fast", jnum(ns(3) / ns(0)))
                                     .add("max_rel_err", jnum(worst_jot))
                                     .add("higham_bound", jnum(g_jot))
                                     .add("baselines_ok", jbool(base_ok))
                                     .add("passed", jbool(passed))
                                     .str());
        }
        say("   (every output element of every implementation checked vs a binary64 reference for (alpha, beta) = (1, 0) with");
        say("    NaN-poisoned C and (0.75, 0.5): jot within gamma(K+2) * (|alpha| sum|ab| + |beta c|), MSVC within gamma(2K+3); {} elements)",
            gemm_elems_checked);
    }

    // ---------------- Phase 2: AOT non-temporal axpy_f32_aot vs @wave axpy_f32 vs MSVC ----------------
    // Buffers live outside the LockedArena (the DRAM regime alone needs 2 x 32 MiB + a 32 MiB snapshot).
    struct AlignedF32 {
        float* base = nullptr;
        float* p = nullptr;
        AlignedF32(size_t n, size_t skew_bytes) {
            base = static_cast<float*>(plat::aligned_malloc(n * sizeof(float) + skew_bytes, 64));
            p = base ? base + skew_bytes / sizeof(float) : nullptr;
        }
        AlignedF32(const AlignedF32&) = delete;
        AlignedF32& operator=(const AlignedF32&) = delete;
        ~AlignedF32() { plat::aligned_free(base); }
    };
    JArr aot_json;
    bool aot_all_ok = true;
    {
        struct AotSize {
            const char* label;
            uint64_t n;
            size_t samples, warmup;
        };
        const AotSize kAot[] = {{"L1_4KiB", 1024, 4001, 50}, {"L2_256KiB", 65536, 801, 10}, {"DRAM_64MiB", 8388608, 21, 2}};
        constexpr uint64_t kAotMaxN = 8388608;
        // layout.synthesize: X, Y and the snapshot on distinct 4 KiB page offsets (no 4K aliasing).
        AlignedF32 aX(kAotMaxN, 0), aY(kAotMaxN, 1024), aY0(kAotMaxN, 2048), aV(kAotMaxN, 3072);
        if (!aX.p || !aY.p || !aY0.p || !aV.p) return say("  aot_nt: 4 x 32 MiB buffer allocation failed"), 2;
        say("");
        say("== aot_nt  axpy_f32_aot ({}) vs @wave axpy_f32 vs MSVC  (buffers: 64 B-aligned _aligned_malloc, outside the arena)",
            aot.kernel.template_name);
        say("   {:<11} {:>8} {:>10} {:<12}  {:>11} {:>7}  {:>11} {:>7}  {:>11} {:>7}  {:>11} {:>7}  {}", "set", "N", "bytes", "regime",
            "aot ns", "GB/s", "wave ns", "GB/s", "prec ns", "GB/s", "fast ns", "GB/s", "check");
        for (const AotSize& sz : kAot) {
            const uint64_t n = sz.n;
            const float alpha = 0.75f;
            float* X = aX.p;
            float* Y = aY.p;
            float* Y0 = aY0.p;
            float* V = aV.p;
            for (uint64_t i = 0; i < n; ++i) {
                X[i] = uniform_pm1();
                Y0[i] = uniform_pm1();
            }
            const char* regime = n <= templates::kAxpyAotL1MaxN ? "l1_direct" : n <= templates::kAxpyAotL2MaxN ? "prefetch_t0" : "nt_stream";
            // validation: every element, each implementation from the same Y0 snapshot
            auto check = [&](auto&& fn, bool fused) {
                std::memcpy(V, Y0, n * 4);
                fn(V);
                for (uint64_t i = 0; i < n; ++i) {
                    if (fused) {
                        if (fbits(V[i]) != fbits(std::fma(alpha, X[i], Y0[i]))) return false;
                    } else {
                        const double ax = double(alpha) * double(X[i]);
                        const double err = std::abs(double(V[i]) - (ax + double(Y0[i])));
                        if (!(err <= gamma_k(2) * (std::abs(ax) + std::abs(double(Y0[i]))) * (1 + 1e-9))) return false;
                    }
                }
                return true;
            };
            auto f_aot = [&](float* y) { (void)ffi_call_axpy_f32(aot_u, n, X, y, alpha); };
            auto f_wave = [&](float* y) { (void)ffi_call_axpy_f32(wax.u, n, X, y, alpha); };
            auto f_prec = [&](float* y) { msvc_axpy_precise(n, X, y, alpha); };
            auto f_fast = [&](float* y) { msvc_axpy_fast(n, X, y, alpha); };
            const bool aot_gate = ffi_call_axpy_f32(aot_u, 0, nullptr, nullptr, alpha).has_value();
            const bool aot_ok = aot_gate && check(f_aot, true);
            const bool wave_ok = check(f_wave, true);
            const bool base_ok = check(f_prec, false) && check(f_fast, false);
            // timing: in place on ONE shared Y (identical page offsets), block-interleaved
            std::memcpy(Y, Y0, n * 4);
            std::vector<std::function<void()>> fns{[&] { f_aot(Y); }, [&] { f_wave(Y); }, [&] { f_prec(Y); }, [&] { f_fast(Y); }};
            const auto st = timer.measure_interleaved(fns, sz.samples, sz.warmup);
            const double bytes = 12.0 * double(n);
            auto ns = [&](size_t j) { return std::max(st[j].median, 1.0) / timer.tsc_ghz(); };
            const bool passed = aot_ok && wave_ok && base_ok;
            aot_all_ok &= passed;
            say("   {:<11} {:>8} {:>10} {:<12}  {:>11.0f} {:>7.1f}  {:>11.0f} {:>7.1f}  {:>11.0f} {:>7.1f}  {:>11.0f} {:>7.1f}  {} (aot {:.2f}x wave, "
                "{:.2f}x prec, {:.2f}x fast)",
                sz.label, n, 8 * n, regime, ns(0), bytes / ns(0), ns(1), bytes / ns(1), ns(2), bytes / ns(2), ns(3), bytes / ns(3),
                passed ? "ok bit-exact fma" : "FAIL", ns(1) / ns(0), ns(2) / ns(0), ns(3) / ns(0));
            aot_json.add(JObj()
                             .add("label", jstr(sz.label))
                             .add("N", jnum(n))
                             .add("working_set_bytes", jnum(8 * n))
                             .add("regime", jstr(regime))
                             .add("samples", jnum(uint64_t(st[0].samples)))
                             .add("aot_ns", jnum(ns(0)))
                             .add("aot_gb_s", jnum(bytes / ns(0)))
                             .add("wave_ns", jnum(ns(1)))
                             .add("wave_gb_s", jnum(bytes / ns(1)))
                             .add("prec_ns", jnum(ns(2)))
                             .add("prec_gb_s", jnum(bytes / ns(2)))
                             .add("fast_ns", jnum(ns(3)))
                             .add("fast_gb_s", jnum(bytes / ns(3)))
                             .add("speedup_vs_wave", jnum(ns(1) / ns(0)))
                             .add("speedup_vs_prec", jnum(ns(2) / ns(0)))
                             .add("speedup_vs_fast", jnum(ns(3) / ns(0)))
                             .add("aot_bit_exact", jbool(aot_ok))
                             .add("wave_bit_exact", jbool(wave_ok))
                             .add("baselines_ok", jbool(base_ok))
                             .add("passed", jbool(passed))
                             .str());
        }
        say("   (bytes = 12 N per call: X read + Y read + Y write; aot / wave bit-exact vs std::fma, MSVC within gamma(2))");
    }
    all_ok &= aot_all_ok;

    // ---------------- Phase 2.1: generic @wave units (f64 / u8 / u64 / @type struct / enum) ----------------
    // Every call goes through ffi_call_wave_generic (IrContract-derived ingress gate: arity, kinds,
    // element sizes vs the verified @type layouts, alignment, region lengths, disjointness, FTZ/DAZ).
    JArr p21_units_json, p21_bench_json;
    bool p21_ok = true;
    size_t p21_checks_total = 0, p21_fails_total = 0;
    {
        struct AlignedBytes {
            unsigned char* base = nullptr;
            unsigned char* p = nullptr;
            AlignedBytes(size_t bytes, size_t skew) {
                base = static_cast<unsigned char*>(plat::aligned_malloc(bytes + skew, 64));
                p = base ? base + skew : nullptr;
            }
            AlignedBytes(const AlignedBytes&) = delete;
            AlignedBytes& operator=(const AlignedBytes&) = delete;
            ~AlignedBytes() { plat::aligned_free(base); }
        };
        constexpr size_t kBuf = (512u << 10) + 4096;  // 512 KiB working sets + canary room
        AlignedBytes bA(kBuf, 0), bB(kBuf, 1024), bV(kBuf, 2048), bV0(kBuf, 3072), bE(kBuf, 1536), bU8(kBuf, 2560);
        if (!bA.p || !bB.p || !bV.p || !bV0.p || !bE.p || !bU8.p) return say("  phase2_1: buffer allocation failed"), 2;
        double* const A64 = reinterpret_cast<double*>(bA.p);
        double* const B64 = reinterpret_cast<double*>(bB.p);
        HostVec3* const V = reinterpret_cast<HostVec3*>(bV.p);
        HostVec3* const V0 = reinterpret_cast<HostVec3*>(bV0.p);
        HostEvalItem* const E = reinterpret_cast<HostEvalItem*>(bE.p);
        uint8_t* const U8 = bU8.p;

        using GA = GenericArg;
        auto gcall = [](const P21Unit& g, std::initializer_list<GA> a) {
            return ffi_call_wave_generic(g.u, g.P.irc.contract, std::span<const GA>(a.begin(), a.size()));
        };
        auto f64_of = [](const GenericResult& r) { return std::bit_cast<double>(r.xmm0_bits); };
        auto f32_of = [](const GenericResult& r) { return std::bit_cast<float>(uint32_t(r.xmm0_bits)); };
        auto dbits = [](double d) { return std::bit_cast<uint64_t>(d); };
        auto same_f = [](float a, float b) { return (std::isnan(a) && std::isnan(b)) || fbits(a) == fbits(b); };

        struct UnitStat {
            size_t checks = 0, fails = 0, sizes = 0, negatives = 0;
        };
        UnitStat st21[std::size(N21)];
        auto expect = [&](size_t u, bool cond, const std::string& what) {
            ++st21[u].checks;
            if (!cond) {
                ++st21[u].fails;
                if (st21[u].fails <= 5) say("    FAIL [{}]: {}", N21[u].key, what);
            }
        };
        auto reject = [&](size_t u, const std::expected<GenericResult, std::string>& r, const char* what) {
            ++st21[u].negatives;
            expect(u, !r.has_value(), std::format("gate must reject: {}", what));
        };

        std::vector<uint64_t> sizes;
        for (uint64_t n = 0; n <= 72; ++n) sizes.push_back(n);
        for (uint64_t n : {127ull, 128ull, 129ull, 255ull, 256ull, 257ull, 1023ull, 1024ull, 1025ull, 4093ull, 4096ull, 4097ull}) sizes.push_back(n);
        constexpr uint64_t kCheckMax = 4097;
        const double* nulld = nullptr;

        // ---- correctness: dot_f64 (gamma_f64(ceil(N/16) + 8) vs a double-double reference) ----
        for (uint64_t i = 0; i < kCheckMax + 8; ++i) {
            A64[i] = uniform_pm1_d();
            B64[i] = uniform_pm1_d() * std::ldexp(1.0, int(splitmix64() % 21) - 10);  // 2^-10 .. 2^10 dynamic range
        }
        for (uint64_t n : sizes) {
            ++st21[0].sizes;
            auto r = gcall(p_dot64, {GA::u64(n), GA::region(A64, n, 32), GA::region(B64, n, 32)});
            expect(0, r.has_value(), std::format("dot_f64 gate N={}: {}", n, r ? "" : r.error()));
            if (!r) continue;
            const double got = f64_of(*r);
            const ExactF64 e = exact_dot_f64(n, A64, B64);
            expect(0, within_f64(got, e.hi, e.lo, gamma64(double((n + 15) / 16 + 8)) * e.abs_sum),
                   std::format("dot_f64 bound N={} got={:a} ref={:a}", n, got, e.hi));
            if (n == 0) expect(0, dbits(got) == 0, "dot_f64 N=0 must be +0.0");
        }
        {
            auto r = gcall(p_dot64, {GA::u64(0), GA::region(nulld, 0, 32), GA::region(nulld, 0, 32)});
            expect(0, r && dbits(f64_of(*r)) == 0, "dot_f64 N=0 with NULL regions is +0.0");
            reject(0, gcall(p_dot64, {GA::u64(8), GA::region(A64 + 1, 8, 8), GA::region(B64, 8, 32)}), "dot_f64 A not 32-byte aligned");
            reject(0, gcall(p_dot64, {GA::u64(16), GA::region(A64, 16, 32), GA::region(A64 + 4, 16, 32)}), "dot_f64 overlapping A / B");
            reject(0, gcall(p_dot64, {GA::u64(16), GA::region(reinterpret_cast<const float*>(A64), 32, 32), GA::region(B64, 16, 32)}),
                   "dot_f64 f32 elements for region<f64>");
            reject(0, gcall(p_dot64, {GA::u64(8), GA::region(A64, 7, 32), GA::region(B64, 8, 32)}), "dot_f64 A shorter than N");
            reject(0, gcall(p_dot64, {GA::f64(8.0), GA::region(A64, 8, 32), GA::region(B64, 8, 32)}), "dot_f64 N passed as f64");
            reject(0, gcall(p_dot64, {GA::u64(8), GA::region(A64, 8, 32)}), "dot_f64 arity 2 for 3 parameters");
        }

        // ---- correctness: norm_l2_f64 (gamma_f64(ceil(N/16) + 9) * ||A64||, exact power-of-two scaling) ----
        for (uint64_t n : sizes) {
            ++st21[1].sizes;
            auto r = gcall(p_norm, {GA::u64(n), GA::region(A64, n, 32)});
            expect(1, r.has_value(), std::format("norm gate N={}", n));
            if (!r) continue;
            const double got = f64_of(*r);
            DD s;
            for (uint64_t i = 0; i < n; ++i) s.add_product(A64[i], A64[i]);
            const double rh = std::sqrt(s.hi);
            const double rl = rh > 0 ? (std::fma(-rh, rh, s.hi) + s.lo) / (2 * rh) : 0.0;
            expect(1, within_f64(got, rh, rl, gamma64(double((n + 15) / 16 + 9)) * rh),
                   std::format("norm bound N={} got={:a} ref={:a}", n, got, rh));
            if (n == 0) expect(1, dbits(got) == 0, "norm N=0 must be +0.0");
            if (n == 37 || n == 1025) {  // axiom.grounding scaling: spec(N, 2A) == 2 spec(N, A64), exact in binary64
                for (uint64_t i = 0; i < n; ++i) B64[i] = 2.0 * A64[i];
                auto r2 = gcall(p_norm, {GA::u64(n), GA::region(B64, n, 32)});
                expect(1, r2 && dbits(f64_of(*r2)) == dbits(2.0 * got), std::format("norm scaling N={}", n));
            }
        }
        for (uint64_t i = 0; i < kCheckMax + 8; ++i) B64[i] = uniform_pm1_d();
        {
            auto r = gcall(p_norm, {GA::u64(0), GA::region(nulld, 0, 32)});
            expect(1, r && dbits(f64_of(*r)) == 0, "norm N=0 with NULL region is +0.0");
            reject(1, gcall(p_norm, {GA::u64(8), GA::region(A64 + 2, 8, 16)}), "norm A not 32-byte aligned");
            reject(1, gcall(p_norm, {GA::u64(8), GA::region_mut(A64, 8, 32)}), "norm mutable region for read-only A");
            reject(1, gcall(p_norm, {GA::u64(9), GA::region(A64, 8, 32)}), "norm A shorter than N");
        }

        // ---- correctness: vec3_scale_aos (strict_ieee: V and result bit-exact, canaries intact) ----
        auto fill_vec3 = [&](uint64_t count, bool specials) {
            for (uint64_t i = 0; i < count; ++i) V0[i] = {uniform_pm1(), uniform_pm1(), uniform_pm1()};
            if (specials && count > 40) {
                const float sp[] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -0.0f,
                                    std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::infinity(), 0x1.0p-130f};
                for (size_t k = 0; k < std::size(sp); ++k) {
                    V0[3 + 5 * k].x = sp[k];
                    V0[4 + 5 * k].y = sp[k];
                    V0[5 + 5 * k].z = sp[k];
                }
            }
        };
        auto vec3_ref = [&](uint64_t n, float s, float ax, float ay, float az, std::vector<HostVec3>& out) {
            out.assign(V0, V0 + n);
            float acc = 0.0f;
            for (auto& v : out) {
                v.x *= s;
                v.y *= s;
                v.z *= s;
                acc = acc + fma_ss(v.z, az, fma_ss(v.y, ay, v.x * ax));
            }
            return acc;
        };
        std::vector<HostVec3> vref;
        for (int pass = 0; pass < 2; ++pass) {
            fill_vec3(kCheckMax + 8, pass == 1);
            const float s = pass ? -1.5f : 0.75f, ax = uniform_pm1(), ay = uniform_pm1(), az = uniform_pm1();
            for (uint64_t n : sizes) {
                if (pass == 1 && n < 41) continue;
                ++st21[2].sizes;
                std::memcpy(V, V0, (n + 4) * sizeof(HostVec3));
                auto r = gcall(p_vec3, {GA::u64(n), GA::region_mut(V, n, 4), GA::f32(s), GA::f32(ax), GA::f32(ay), GA::f32(az)});
                expect(2, r.has_value(), std::format("vec3 gate N={}", n));
                if (!r) continue;
                const float want = vec3_ref(n, s, ax, ay, az, vref);
                bool v_ok = true;
                for (uint64_t i = 0; i < n; ++i) v_ok &= same_f(V[i].x, vref[i].x) && same_f(V[i].y, vref[i].y) && same_f(V[i].z, vref[i].z);
                const bool canary = std::memcmp(V + n, V0 + n, 4 * sizeof(HostVec3)) == 0;
                expect(2, same_f(f32_of(*r), want), std::format("vec3 result bit-exact N={} pass={} got={:a} want={:a}", n, pass, f32_of(*r), want));
                expect(2, v_ok, std::format("vec3 V' == s*V bit-exact N={} pass={}", n, pass));
                expect(2, canary, std::format("vec3 writes stay inside V[0..N) N={}", n));
                if (n == 0) expect(2, fbits(f32_of(*r)) == 0, "vec3 N=0 must be +0.0f");
            }
        }
        {
            auto r = gcall(p_vec3, {GA::u64(0), GA::region_mut(static_cast<HostVec3*>(nullptr), 0, 4), GA::f32(1), GA::f32(1), GA::f32(1), GA::f32(1)});
            expect(2, r && fbits(f32_of(*r)) == 0, "vec3 N=0 with NULL region is +0.0f");
            reject(2, gcall(p_vec3, {GA::u64(4), GA::region(static_cast<const HostVec3*>(V), 4, 4), GA::f32(1), GA::f32(1), GA::f32(1), GA::f32(1)}),
                   "vec3 read-only region for region_mut<Vec3>");
            reject(2, gcall(p_vec3, {GA::u64(4), GA::region_bytes(V, 16, 4, true, 4), GA::f32(1), GA::f32(1), GA::f32(1), GA::f32(1)}),
                   "vec3 16-byte elements for the 12-byte Vec3 layout");
            reject(2, gcall(p_vec3, {GA::u64(4), GA::region_bytes(bV.p + 2, 12, 4, true, 1), GA::f32(1), GA::f32(1), GA::f32(1), GA::f32(1)}),
                   "vec3 V not 4-byte aligned");
            reject(2, gcall(p_vec3, {GA::u64(4), GA::region_mut(V, 4, 4), GA::f64(1), GA::f32(1), GA::f32(1), GA::f32(1)}), "vec3 s passed as f64");
        }

        // ---- correctness: fnv1a_hash_u8 (exact u64 arithmetic mod 2^64) ----
        for (uint64_t i = 0; i < kBuf - 64; ++i) U8[i] = uint8_t(splitmix64());
        for (uint64_t n : sizes) {
            ++st21[3].sizes;
            for (uint64_t off : {0ull, 1ull}) {  // proof.align(B64, 1): any byte address is legal
                auto r = gcall(p_fnv, {GA::u64(n), GA::region(U8 + off, n, 1)});
                expect(3, r.has_value(), std::format("fnv gate N={} off={}", n, off));
                if (r) expect(3, r->gpr_bits == msvc_fnv1a_u8(n, U8 + off), std::format("fnv exact N={} off={}", n, off));
            }
        }
        {
            auto r = gcall(p_fnv, {GA::u64(0), GA::region(static_cast<const uint8_t*>(nullptr), 0, 1)});
            expect(3, r && r->gpr_bits == 14695981039346656037ull, "fnv N=0 oracle 14695981039346656037 (NULL region)");
            reject(3, gcall(p_fnv, {GA::u64(8), GA::region(reinterpret_cast<const uint16_t*>(U8), 8, 2)}), "fnv u16 elements for region<u8>");
            reject(3, gcall(p_fnv, {GA::u64(64), GA::region(U8, 63, 1)}), "fnv B shorter than N");
            reject(3, gcall(p_fnv, {GA::i64(8), GA::region(U8, 8, 1)}), "fnv N passed as i64");
        }

        // ---- correctness: result_sum_enum (strict_ieee: bit-exact sequential sum, NaN Skip payloads ignored) ----
        auto fill_enum = [&](uint64_t count, bool nan_skips) {
            for (uint64_t i = 0; i < count; ++i) {
                HostEvalItem& e = E[i];
                e.tag = splitmix64() % 10 < 7 ? 0 : 1;
                for (auto& b : e.pad) b = uint8_t(splitmix64());
                e.val = e.tag == 0 ? uniform_pm1_d() * std::ldexp(1.0, int(splitmix64() % 9) - 4)
                        : nan_skips ? std::bit_cast<double>(0x7FF8000000000000ull | (splitmix64() >> 13))
                                    : uniform_pm1_d() * 1e6;
            }
        };
        auto enum_ref = [&](uint64_t n) {
            double s = 0.0;
            for (uint64_t i = 0; i < n; ++i) s = s + (E[i].tag == 0 ? E[i].val : 0.0);
            return s;
        };
        fill_enum(kCheckMax + 8, true);
        for (uint64_t n : sizes) {
            ++st21[4].sizes;
            auto r = gcall(p_enum, {GA::u64(n), GA::region(static_cast<const HostEvalItem*>(E), n, 8)});
            expect(4, r.has_value(), std::format("enum gate N={}", n));
            if (!r) continue;
            const double want = enum_ref(n);
            expect(4, dbits(f64_of(*r)) == dbits(want), std::format("enum bit-exact N={} got={:a} want={:a}", n, f64_of(*r), want));
            if (n == 0) expect(4, dbits(f64_of(*r)) == 0, "enum N=0 must be +0.0");
        }
        {
            auto r = gcall(p_enum, {GA::u64(0), GA::region(static_cast<const HostEvalItem*>(nullptr), 0, 8)});
            expect(4, r && dbits(f64_of(*r)) == 0, "enum N=0 with NULL region is +0.0");
            reject(4, gcall(p_enum, {GA::u64(4), GA::region_bytes(bE.p + 4, 16, 4, false, 4)}), "enum E not 8-byte aligned");
            reject(4, gcall(p_enum, {GA::u64(4), GA::region_bytes(E, 12, 4, false, 8)}), "enum 12-byte elements for the 16-byte EvalItem layout");
            reject(4, gcall(p_enum, {GA::u64(4), GA::region_mut(E, 4, 8)}), "enum mutable region for read-only E");
        }

        for (size_t u = 0; u < std::size(N21); ++u) {
            p21_checks_total += st21[u].checks;
            p21_fails_total += st21[u].fails;
        }
        checks += p21_checks_total;
        fails += p21_fails_total;
        p21_ok &= p21_fails_total == 0;
        say("");
        say("== phase2_1  generic @wave units (f64 / u8 / u64 / @type struct + enum) via ffi_call_wave_generic");
        for (size_t u = 0; u < std::size(N21); ++u) {
            const P21Unit& g = N21[u];
            const HybridVerifyReport& h = hybrid.at(&g.P);
            say("   {:<16} code={:>4} B insts={:>3}  TCB {}  hybrid {}  FFI {}/{} checks ({} edge sizes, {} gate negatives)", g.key, g.P.cert.code_size,
                g.P.cert.inst_count, g.P.ok() ? "VERIFIED" : "REJECTED", h.verdict(), st21[u].checks - st21[u].fails, st21[u].checks, st21[u].sizes,
                st21[u].negatives);
            p21_units_json.add(JObj()
                                   .add("key", jstr(g.key))
                                   .add("file", jstr(g.P.path))
                                   .add("lowering", jstr(g.P.irc.contract.lowering))
                                   .add("abi", jstr(abi::abi_name(g.P.kernel.abi)))
                                   .add("ret_type", jstr(g.P.irc.contract.ret_type))
                                   .add("code_size", jnum(g.P.cert.code_size))
                                   .add("inst_count", jnum(g.P.cert.inst_count))
                                   .add("sha256_code", jstr(to_hex(g.P.cert.sha256_code)))
                                   .add("cert_digest", jstr(to_hex(g.P.cert.cert_digest)))
                                   .add("ir_merkle_root", jstr(to_hex(g.P.merkle)))
                                   .add("tcb_verdict", jstr(g.P.ok() ? "VERIFIED" : "REJECTED"))
                                   .add("hybrid_verdict", jstr(h.verdict()))
                                   .add("hybrid", hybrid_brief_json(h))
                                   .add("ffi", JObj()
                                                   .add("gate", jstr("ffi_call_wave_generic"))
                                                   .add("checks", jnum(uint64_t(st21[u].checks)))
                                                   .add("passed", jnum(uint64_t(st21[u].checks - st21[u].fails)))
                                                   .add("failed", jnum(uint64_t(st21[u].fails)))
                                                   .add("edge_sizes", jnum(uint64_t(st21[u].sizes)))
                                                   .add("gate_negatives", jnum(uint64_t(st21[u].negatives)))
                                                   .add("max_n", jnum(kCheckMax))
                                                   .str())
                                   .add("passed", jbool(g.P.ok() && h.verified && st21[u].fails == 0))
                                   .str());
        }
        say("   (dot_f64 / norm_l2_f64 within the ensures gamma_f64 bound vs a double-double reference; vec3_scale_aos / result_sum_enum");
        say("    bit-exact incl. NaN / Inf / -0 / subnormal fields and NaN Skip payloads; fnv1a_hash_u8 exact; N=0 oracles with NULL regions)");

        // ---- benchmarks: jot (through the gate) vs MSVC precise / fast, block-interleaved ----
        const auto reading = thermal.sample();
        const double core_per_tsc = reading.core_ghz / timer.tsc_ghz();
        say("");
        say("== phase2_1 benchmarks  core {:.3f} GHz  (jot = every call through ffi_call_wave_generic; gate = the same gate + call at N=0 on the same mapped regions)",
            reading.core_ghz);
        say("   {:<16} {:<10} {:>6}  {:>10} {:>10} {:>10} {:>8}  {:>7} {:>7}  {:>8}  {}", "unit", "set", "N", "jot ns", "prec ns", "fast ns", "gate ns",
            "x prec", "x fast", "work/cyc", "check");
        struct BenchCase {
            const char* key;
            const char* set;
            uint64_t n;
            double bytes;     // bytes moved per call
            double work;      // FLOP (dot / norm) or elements per call
            const char* unit;
            size_t samples, warmup;
            std::function<void()> jot, prec, fast, gate0;
            bool jot_ok, prec_ok, fast_ok;
            std::string check;
        };
        auto run_case = [&](BenchCase c) {
            std::vector<std::function<void()>> fns{c.jot, c.prec};
            if (c.fast) fns.push_back(c.fast);
            fns.push_back(c.gate0);
            const auto stt = timer.measure_interleaved(fns, c.samples, c.warmup);
            auto ns = [&](size_t j) { return std::max(stt[j].median, 1.0) / timer.tsc_ghz(); };
            const double jot_ns = ns(0), prec_ns = ns(1), fast_ns = c.fast ? ns(2) : 0.0, gate_ns = ns(fns.size() - 1);
            const double core_cyc = stt[0].median * core_per_tsc;
            const bool passed = c.jot_ok && c.prec_ok && c.fast_ok;
            p21_ok &= passed;
            say("   {:<16} {:<10} {:>6}  {:>10.1f} {:>10.1f} {:>10} {:>8.1f}  {:>6.2f}x {:>7}  {:>5.2f} {:<3}  {}", c.key, c.set, c.n, jot_ns, prec_ns,
                c.fast ? std::format("{:.1f}", fast_ns) : std::string("--"), gate_ns, prec_ns / jot_ns,
                c.fast ? std::format("{:.2f}x", fast_ns / jot_ns) : std::string("--"), c.work / std::max(core_cyc, 1.0), c.unit,
                passed ? c.check : "FAIL " + c.check);
            p21_bench_json.add(JObj()
                                   .add("unit", jstr(c.key))
                                   .add("set", jstr(c.set))
                                   .add("N", jnum(c.n))
                                   .add("bytes_per_call", jnum(c.bytes))
                                   .add("samples", jnum(uint64_t(stt[0].samples)))
                                   .add("migrated", jnum(uint64_t(stt[0].migrated)))
                                   .add("jot_ns", jnum(jot_ns))
                                   .add("jot_p10_ns", jnum(std::max(stt[0].p10, 1.0) / timer.tsc_ghz()))
                                   .add("jot_p90_ns", jnum(std::max(stt[0].p90, 1.0) / timer.tsc_ghz()))
                                   .add("jot_gb_s", jnum(c.bytes / jot_ns))
                                   .add("gate_n0_ns", jnum(gate_ns))
                                   .add("jot_minus_gate_ns", jnum(std::max(jot_ns - gate_ns, 0.0)))
                                   .add("msvc_precise_ns", jnum(prec_ns))
                                   .add("msvc_fast_ns", c.fast ? jnum(fast_ns) : std::string("null"))
                                   .add("speedup_vs_precise", jnum(prec_ns / jot_ns))
                                   .add("speedup_vs_fast", c.fast ? jnum(fast_ns / jot_ns) : std::string("null"))
                                   .add("work_per_core_cycle", jnum(c.work / std::max(core_cyc, 1.0)))
                                   .add("work_unit", jstr(std::string_view(c.unit) == "FLP" ? "flop" : "element"))
                                   .add("jot_ok", jbool(c.jot_ok))
                                   .add("msvc_precise_ok", jbool(c.prec_ok))
                                   .add("msvc_fast_ok", jbool(c.fast_ok))
                                   .add("check", jstr(c.check))
                                   .add("passed", jbool(passed))
                                   .str());
        };

        // dot_f64: L1 16 KiB (N = 1024) and L2 256 KiB (N = 16384) working sets (A64 + B64)
        for (const auto& [set, n, samples, warmup] : {std::tuple{"L1_16KiB", uint64_t(1024), size_t(4001), size_t(50)},
                                                      std::tuple{"L2_256KiB", uint64_t(16384), size_t(801), size_t(10)}}) {
            for (uint64_t i = 0; i < n; ++i) {
                A64[i] = uniform_pm1_d();
                B64[i] = uniform_pm1_d();
            }
            const ExactF64 e = exact_dot_f64(n, A64, B64);
            auto r = gcall(p_dot64, {GA::u64(n), GA::region(A64, n, 32), GA::region(B64, n, 32)});
            const bool jok = r && within_f64(f64_of(*r), e.hi, e.lo, gamma64(double((n + 15) / 16 + 8)) * e.abs_sum);
            const bool pok = within_f64(msvc_dot_f64_precise(n, A64, B64), e.hi, e.lo, gamma64(double(n)) * e.abs_sum);
            const bool fok = within_f64(msvc_dot_f64_fast(n, A64, B64), e.hi, e.lo, gamma64(double(n)) * e.abs_sum);
            run_case({"dot_f64", set, n, 16.0 * double(n), 2.0 * double(n), "FLP", samples, warmup,
                      [&, n] { g_sink_f = float(f64_of(gcall(p_dot64, {GA::u64(n), GA::region(A64, n, 32), GA::region(B64, n, 32)}).value_or(GenericResult{}))); },
                      [&, n] { g_sink_f = float(msvc_dot_f64_precise(n, A64, B64)); }, [&, n] { g_sink_f = float(msvc_dot_f64_fast(n, A64, B64)); },
                      [&] { g_sink_f = float(f64_of(gcall(p_dot64, {GA::u64(0), GA::region(A64, 0, 32), GA::region(B64, 0, 32)}).value_or(GenericResult{}))); },
                      jok, pok, fok, "jot gamma_f64(N/16+8), msvc gamma_f64(N)"});
        }
        // norm_l2_f64: L2 256 KiB (N = 32768)
        {
            const uint64_t n = 32768;
            for (uint64_t i = 0; i < n; ++i) A64[i] = uniform_pm1_d();
            DD s;
            for (uint64_t i = 0; i < n; ++i) s.add_product(A64[i], A64[i]);
            const double rh = std::sqrt(s.hi), rl = (std::fma(-rh, rh, s.hi) + s.lo) / (2 * rh);
            auto r = gcall(p_norm, {GA::u64(n), GA::region(A64, n, 32)});
            const bool jok = r && within_f64(f64_of(*r), rh, rl, gamma64(double((n + 15) / 16 + 9)) * rh);
            const bool pok = within_f64(msvc_norm_l2_f64_precise(n, A64), rh, rl, gamma64(double(n + 2)) * rh);
            const bool fok = within_f64(msvc_norm_l2_f64_fast(n, A64), rh, rl, gamma64(double(n + 2)) * rh);
            run_case({"norm_l2_f64", "L2_256KiB", n, 8.0 * double(n), 2.0 * double(n), "FLP", 801, 10,
                      [&, n] { g_sink_f = float(f64_of(gcall(p_norm, {GA::u64(n), GA::region(A64, n, 32)}).value_or(GenericResult{}))); },
                      [&, n] { g_sink_f = float(msvc_norm_l2_f64_precise(n, A64)); }, [&, n] { g_sink_f = float(msvc_norm_l2_f64_fast(n, A64)); },
                      [&] { g_sink_f = float(f64_of(gcall(p_norm, {GA::u64(0), GA::region(A64, 0, 32)}).value_or(GenericResult{}))); }, jok, pok,
                      fok, "jot gamma_f64(N/16+9), msvc gamma_f64(N+2)"});
        }
        // vec3_scale_aos: L2 256 KiB (N = 21845 x 12 B64), in place; timed with s = -1 (exact sign flip, no drift)
        {
            const uint64_t n = 21845;
            fill_vec3(n, false);
            const float s = 0.75f, ax = 0.5f, ay = -0.25f, az = 0.125f;
            const float want = vec3_ref(n, s, ax, ay, az, vref);
            auto v_exact = [&] {
                for (uint64_t i = 0; i < n; ++i) {
                    if (fbits(V[i].x) != fbits(vref[i].x) || fbits(V[i].y) != fbits(vref[i].y) || fbits(V[i].z) != fbits(vref[i].z)) return false;
                }
                return true;
            };
            std::memcpy(V, V0, n * sizeof(HostVec3));
            auto r = gcall(p_vec3, {GA::u64(n), GA::region_mut(V, n, 4), GA::f32(s), GA::f32(ax), GA::f32(ay), GA::f32(az)});
            const bool jok = r && fbits(f32_of(*r)) == fbits(want) && v_exact();
            std::memcpy(V, V0, n * sizeof(HostVec3));
            const bool pok = fbits(msvc_vec3_scale_aos(n, V, s, ax, ay, az)) == fbits(want) && v_exact();
            std::memcpy(V, V0, n * sizeof(HostVec3));
            const float fast = msvc_vec3_scale_aos_fast(n, V, s, ax, ay, az);
            double asum = 0;
            for (const auto& v : vref) asum += std::abs(double(v.x) * ax) + std::abs(double(v.y) * ay) + std::abs(double(v.z) * az);
            const bool fok = v_exact() && std::abs(double(fast) - double(want)) <= 2 * gamma_k(double(n + 3)) * asum;
            std::memcpy(V, V0, n * sizeof(HostVec3));
            run_case({"vec3_scale_aos", "L2_256KiB", n, 24.0 * double(n), double(n), "elt", 801, 10,
                      [&, n] {
                          g_sink_f = f32_of(gcall(p_vec3, {GA::u64(n), GA::region_mut(V, n, 4), GA::f32(-1.0f), GA::f32(ax), GA::f32(ay), GA::f32(az)})
                                                 .value_or(GenericResult{}));
                      },
                      [&, n] { g_sink_f = msvc_vec3_scale_aos(n, V, -1.0f, ax, ay, az); },
                      [&, n] { g_sink_f = msvc_vec3_scale_aos_fast(n, V, -1.0f, ax, ay, az); },
                      [&] {
                          g_sink_f = f32_of(gcall(p_vec3, {GA::u64(0), GA::region_mut(V, 0, 4), GA::f32(-1.0f), GA::f32(ax),
                                                            GA::f32(ay), GA::f32(az)})
                                                 .value_or(GenericResult{}));
                      },
                      jok, pok, fok, "jot + msvc_prec bit-exact (fma order), V' bit-exact; fast within 2 gamma(N+3)"});
        }
        // fnv1a_hash_u8: L1 4 KiB (N = 4096); integer, so precise == fast (one MSVC baseline)
        {
            const uint64_t n = 4096;
            const uint64_t want = msvc_fnv1a_u8(n, U8);
            auto r = gcall(p_fnv, {GA::u64(n), GA::region(U8, n, 1)});
            const bool jok = r && r->gpr_bits == want;
            run_case({"fnv1a_hash_u8", "L1_4KiB", n, double(n), double(n), "elt", 4001, 50,
                      [&, n] { g_sink_u = gcall(p_fnv, {GA::u64(n), GA::region(U8, n, 1)}).value_or(GenericResult{}).gpr_bits; },
                      [&, n] { g_sink_u = msvc_fnv1a_u8(n, U8); }, {},
                      [&] { g_sink_u = gcall(p_fnv, {GA::u64(0), GA::region(U8, 0, 1)}).value_or(GenericResult{}).gpr_bits; },
                      jok, true, true, "exact u64 (mod 2^64)"});
        }
        // result_sum_enum: L2 256 KiB (N = 16384 x 16 B64); finite garbage in Skip payloads (fast-math safe)
        {
            const uint64_t n = 16384;
            fill_enum(n, false);
            const double want = enum_ref(n);
            double asum = 0;
            for (uint64_t i = 0; i < n; ++i) asum += E[i].tag == 0 ? std::abs(E[i].val) : 0.0;
            const HostEvalItem* Ec = E;
            auto r = gcall(p_enum, {GA::u64(n), GA::region(Ec, n, 8)});
            const bool jok = r && dbits(f64_of(*r)) == dbits(want);
            const bool pok = dbits(msvc_result_sum_enum(n, Ec)) == dbits(want);
            const bool fok = std::abs(msvc_result_sum_enum_fast(n, Ec) - want) <= gamma64(double(n)) * asum * (1 + 1e-9);
            run_case({"result_sum_enum", "L2_256KiB", n, 16.0 * double(n), double(n), "elt", 801, 10,
                      [&, n] { g_sink_f = float(f64_of(gcall(p_enum, {GA::u64(n), GA::region(Ec, n, 8)}).value_or(GenericResult{}))); },
                      [&, n] { g_sink_f = float(msvc_result_sum_enum(n, Ec)); }, [&, n] { g_sink_f = float(msvc_result_sum_enum_fast(n, Ec)); },
                      [&] { g_sink_f = float(f64_of(gcall(p_enum, {GA::u64(0), GA::region(Ec, 0, 8)}).value_or(GenericResult{}))); },
                      jok, pok, fok, "jot + msvc_prec bit-exact (sequential), fast gamma_f64(N)"});
        }
        say("   (x prec / x fast = MSVC median / jot median, > 1 means jot is faster; work/cyc = jot FLOP or elements per core cycle;");
        say("    MSVC /O2 /Oi /arch:AVX2: prec = /fp:precise, fast = /fp:fast + fp_contract(on); vec3 baselines use the same fma as @wave)");
    }
    all_ok &= p21_ok;

    // ---------------- Phase 2.2: wave.while / wave.if / wave.switch, checked division, auto spill frames, @module ----------------
    // Every call goes through ffi_call_wave_generic (spill-frame / call-graph units share the KernelCtx entry; the gate
    // re-checks the certificate's frame and function count against the authenticated IrContract).
    JArr p22_units_json, p22_bench_json;
    bool p22_ok = true;
    size_t p22_checks_total = 0, p22_fails_total = 0;
    {
        struct AlignedBytes {
            unsigned char* base = nullptr;
            unsigned char* p = nullptr;
            AlignedBytes(size_t bytes, size_t skew) {
                base = static_cast<unsigned char*>(plat::aligned_malloc(bytes + skew, 64));
                p = base ? base + skew : nullptr;
            }
            AlignedBytes(const AlignedBytes&) = delete;
            AlignedBytes& operator=(const AlignedBytes&) = delete;
            ~AlignedBytes() { plat::aligned_free(base); }
        };
        constexpr uint64_t kMaxN22 = 1u << 16;
        constexpr size_t kBytes = size_t(kMaxN22 + 64) * 16;
        AlignedBytes bA(kBytes, 0), bOps(kBytes, 1024), bPk(kBytes, 2048), bX(kBytes, 0), bY(kBytes, 64), bZ(kBytes, 128), bW(kBytes, 192), bOut(4096, 320);
        if (!bA.p || !bOps.p || !bPk.p || !bX.p || !bY.p || !bZ.p || !bW.p || !bOut.p) return say("  phase2_2: buffer allocation failed"), 2;
        uint64_t* const A22 = reinterpret_cast<uint64_t*>(bA.p);
        HostByteOp* const Ops = reinterpret_cast<HostByteOp*>(bOps.p);
        HostPacket* const Pk = reinterpret_cast<HostPacket*>(bPk.p);
        double* const X = reinterpret_cast<double*>(bX.p);
        double* const Y = reinterpret_cast<double*>(bY.p);
        double* const Z = reinterpret_cast<double*>(bZ.p);
        double* const Wd = reinterpret_cast<double*>(bW.p);
        double* const Out = reinterpret_cast<double*>(bOut.p);

        using GA = GenericArg;
        auto gcall = [](const P22Unit& g, std::initializer_list<GA> a) {
            return ffi_call_wave_generic(g.u, g.P.irc.contract, std::span<const GA>(a.begin(), a.size()));
        };
        auto f64_of = [](const GenericResult& r) { return std::bit_cast<double>(r.xmm0_bits); };
        auto dbits = [](double d) { return std::bit_cast<uint64_t>(d); };
        auto bs_call = [&](uint64_t n, const uint64_t* a, uint64_t key) { return gcall(p_bs, {GA::u64(n), GA::region(a, n, 8), GA::u64(key)}); };
        auto sw_call = [&](uint64_t n, const HostByteOp* o, int64_t seed) {
            return gcall(p_sw, {GA::u64(n), GA::region_bytes(o, sizeof(HostByteOp), n, false, 8), GA::i64(seed)});
        };
        auto ma_call = [&](uint64_t n, double* out) {
            return gcall(p_ma, {GA::u64(n), GA::region(static_cast<const double*>(X), n, 32), GA::region(static_cast<const double*>(Y), n, 32),
                                GA::region(static_cast<const double*>(Z), n, 32), GA::region(static_cast<const double*>(Wd), n, 32), GA::region_mut(out, 10, 8)});
        };
        auto mh_call = [&](uint64_t n, const HostPacket* p, uint64_t seed) {
            return gcall(p_mh, {GA::u64(n), GA::region_bytes(p, sizeof(HostPacket), n, false, 8), GA::u64(seed)});
        };

        struct UnitStat {
            size_t checks = 0, fails = 0, sizes = 0, negatives = 0, edges = 0;
        };
        UnitStat st22[std::size(N22)];
        auto expect = [&](size_t u, bool cond, const std::string& what) {
            ++st22[u].checks;
            if (!cond) {
                ++st22[u].fails;
                if (st22[u].fails <= 5) say("    FAIL [{}]: {}", N22[u].key, what);
            }
        };
        auto reject = [&](size_t u, const std::expected<GenericResult, std::string>& r, const char* what) {
            ++st22[u].negatives;
            expect(u, !r.has_value(), std::format("gate must reject: {}", what));
        };
        std::vector<uint64_t> sizes;
        for (uint64_t n = 0; n <= 72; ++n) sizes.push_back(n);
        for (uint64_t n : {127ull, 128ull, 129ull, 255ull, 256ull, 257ull, 1023ull, 1024ull, 1025ull, 4093ull, 4096ull, 4097ull}) sizes.push_back(n);
        constexpr int64_t kMin = std::numeric_limits<int64_t>::min(), kMax = std::numeric_limits<int64_t>::max();

        // ---- binary_search_u64: sorted arrays with duplicates / gaps, present + absent + extreme keys ----
        auto fill_sorted = [&](uint64_t n, bool top) {
            uint64_t v = splitmix64() % 4;
            for (uint64_t i = 0; i < n; ++i) {
                v += splitmix64() % 3 == 0 ? 0 : 1 + splitmix64() % 3;  // duplicates and gaps
                A22[i] = v;
            }
            if (top && n) A22[n - 1] = ~uint64_t(0);
        };
        auto bs_contract = [&](uint64_t n, uint64_t key, uint64_t r) {  // the @axiom ensures on a sorted array
            if (r == ~uint64_t(0)) {
                for (uint64_t i = 0; i < n; ++i) {
                    if (A22[i] == key) return false;
                }
                return true;
            }
            if (r >= n || A22[r] != key) return false;
            return r == 0 || A22[r - 1] < key;
        };
        for (int pass = 0; pass < 2; ++pass) {
            for (uint64_t n : sizes) {
                ++st22[0].sizes;
                fill_sorted(n, pass == 1);
                std::vector<uint64_t> keys{0, 1, ~uint64_t(0), ~uint64_t(0) - 1, splitmix64()};
                if (n) {
                    for (uint64_t j : {uint64_t(0), n / 3, n / 2, n - 1, splitmix64() % n}) {
                        keys.push_back(A22[j]);
                        keys.push_back(A22[j] + 1);
                        keys.push_back(A22[j] - 1);
                    }
                }
                for (uint64_t key : keys) {
                    auto r = bs_call(n, A22, key);
                    expect(0, r.has_value(), std::format("binary_search gate N={}: {}", n, r ? "" : r.error()));
                    if (!r) continue;
                    const uint64_t want = msvc_binary_search_u64(n, A22, key);
                    expect(0, r->gpr_bits == want, std::format("binary_search N={} key={} got={} want={}", n, key, r->gpr_bits, want));
                    expect(0, bs_contract(n, key, r->gpr_bits), std::format("binary_search contract N={} key={} got={}", n, key, r->gpr_bits));
                    ++st22[0].edges;
                }
            }
        }
        {
            auto r = bs_call(0, static_cast<const uint64_t*>(nullptr), 5);
            expect(0, r && r->gpr_bits == ~uint64_t(0), "binary_search N=0 oracle u64_max (NULL region)");
            fill_sorted(64, false);
            reject(0, gcall(p_bs, {GA::u64(8), GA::region_bytes(bA.p + 4, 8, 8, false, 4), GA::u64(1)}), "binary_search A22 not 8-byte aligned");
            reject(0, gcall(p_bs, {GA::u64(9), GA::region(static_cast<const uint64_t*>(A22), 8, 8), GA::u64(1)}), "binary_search A22 shorter than N");
            reject(0, gcall(p_bs, {GA::u64(8), GA::region(reinterpret_cast<const uint32_t*>(A22), 16, 8), GA::u64(1)}), "binary_search u32 elements for region<u64>");
            reject(0, gcall(p_bs, {GA::u64(8), GA::region(static_cast<const uint64_t*>(A22), 8, 8)}), "binary_search arity 2 for 3 parameters");
            reject(0, gcall(p_bs, {GA::f64(8.0), GA::region(static_cast<const uint64_t*>(A22), 8, 8), GA::u64(1)}), "binary_search N passed as f64");
        }

        // ---- eval_bytecode_switch: every arm, division by zero and INT64_MIN / -1 at every position ----
        auto fill_ops = [&](uint64_t n, int mode) {
            static constexpr int64_t kArgs[] = {0, 1, -1, 2, -2, 3, 7, -7, kMin, kMax, kMin + 1};
            for (uint64_t i = 0; i < n; ++i) {
                HostByteOp& o = Ops[i];
                o.op = mode == 0 ? uint32_t(splitmix64() % 8) : splitmix64() % 16 == 0 ? uint32_t(splitmix64()) : uint32_t(splitmix64() % 6);
                o.pad = uint32_t(splitmix64());
                const uint64_t r = splitmix64();
                o.arg = mode == 2 || r % 4 == 0 ? kArgs[splitmix64() % std::size(kArgs)] : int64_t(r) >> (r % 61);
            }
        };
        for (int mode = 0; mode < 3; ++mode) {
            for (uint64_t n : sizes) {
                ++st22[1].sizes;
                fill_ops(n, mode);
                for (int64_t seed : {int64_t(0), kMin, int64_t(-1), int64_t(splitmix64())}) {
                    auto r = sw_call(n, Ops, seed);
                    expect(1, r.has_value(), std::format("switch gate N={}: {}", n, r ? "" : r.error()));
                    if (!r) continue;
                    const int64_t want = msvc_eval_bytecode(n, Ops, seed);
                    expect(1, int64_t(r->gpr_bits) == want, std::format("switch N={} mode={} seed={} got={} want={}", n, mode, seed, int64_t(r->gpr_bits), want));
                }
            }
        }
        {  // hand-checked edge programs: (op, arg) on seed -> expected
            struct Edge {
                uint32_t op;
                int64_t arg, seed, want;
            };
            const Edge edges[] = {
                {3, 0, 7, 7},         {4, 0, 7, 0},          {3, -1, kMin, kMin},  {4, -1, kMin, 0},    {3, -1, 5, -5},       {4, 3, -7, -1},
                {3, 2, -7, -3},       {0, kMax, 1, kMin},    {1, 1, kMin, kMax},   {2, kMin, -1, kMin}, {5, -1, 0x0F, ~int64_t(0x0F)},
                {0xFFFFFFFFu, 1, 2, 3}, {4, kMin, kMin, 0},  {3, kMin, kMin, 1},   {4, 1, kMin, 0},     {3, 1, kMin, kMin},
            };
            for (const Edge& e : edges) {
                Ops[0] = HostByteOp{e.op, 0, e.arg};
                auto r = sw_call(1, Ops, e.seed);
                expect(1, r && int64_t(r->gpr_bits) == e.want && msvc_eval_bytecode(1, Ops, e.seed) == e.want,
                       std::format("switch edge op={} arg={} seed={} want={} got={}", e.op, e.arg, e.seed, e.want, r ? int64_t(r->gpr_bits) : 0));
                ++st22[1].edges;
            }
            auto r = sw_call(0, static_cast<const HostByteOp*>(nullptr), -42);
            expect(1, r && int64_t(r->gpr_bits) == -42, "switch N=0 oracle seed (NULL region)");
            fill_ops(16, 0);
            reject(1, gcall(p_sw, {GA::u64(8), GA::region_bytes(Ops, 12, 8, false, 8), GA::i64(0)}), "switch 12-byte elements for the 16-byte ByteOp layout");
            reject(1, gcall(p_sw, {GA::u64(9), GA::region_bytes(Ops, 16, 8, false, 8), GA::i64(0)}), "switch Ops shorter than N");
            reject(1, gcall(p_sw, {GA::u64(4), GA::region_bytes(bOps.p + 4, 16, 4, false, 4), GA::i64(0)}), "switch Ops not 8-byte aligned");
            reject(1, gcall(p_sw, {GA::u64(4), GA::region_bytes(Ops, 16, 4, false, 8)}), "switch arity 2 for 3 parameters");
        }

        // ---- multi_acc_spill_f64: 10 moments bit-exact (Out and result), Out canaries, N = 0 oracle ----
        auto fill_f64 = [&](uint64_t n, bool specials) {
            for (uint64_t i = 0; i < n + 8; ++i) {
                X[i] = uniform_pm1_d();
                Y[i] = uniform_pm1_d() * 4.0;
                Z[i] = uniform_pm1_d() * 0.25;
                Wd[i] = uniform_pm1_d() * std::ldexp(1.0, int(splitmix64() % 21) - 10);
            }
            if (specials && n > 8) {
                X[1] = -0.0;
                Y[2] = std::numeric_limits<double>::denorm_min();
                Z[3] = -std::numeric_limits<double>::denorm_min();
                Wd[4] = 0.0;
                X[n - 1] = 1e300;
                Y[n - 2] = -1e-300;
            }
        };
        double ref_out[10];
        for (int pass = 0; pass < 2; ++pass) {
            for (uint64_t n : sizes) {
                ++st22[2].sizes;
                fill_f64(n, pass == 1);
                for (int k = 0; k < 16; ++k) Out[k] = std::bit_cast<double>(0x7FF4DEADBEEF0000ull + uint64_t(k));  // canaries
                auto r = ma_call(n, Out);
                expect(2, r.has_value(), std::format("multi_acc gate N={}: {}", n, r ? "" : r.error()));
                if (!r) continue;
                const double want = msvc_multi_acc_f64(n, X, Y, Z, Wd, ref_out);
                bool out_ok = true;
                for (int k = 0; k < 10; ++k) out_ok &= dbits(Out[k]) == dbits(ref_out[k]);
                bool canary = true;
                for (int k = 10; k < 16; ++k) canary &= dbits(Out[k]) == 0x7FF4DEADBEEF0000ull + uint64_t(k);
                expect(2, dbits(f64_of(*r)) == dbits(want), std::format("multi_acc result bit-exact N={} got={:a} want={:a}", n, f64_of(*r), want));
                expect(2, out_ok, std::format("multi_acc Out[0..9] bit-exact N={}", n));
                expect(2, canary, std::format("multi_acc writes stay inside Out[0..10) N={}", n));
                if (n == 0) expect(2, dbits(f64_of(*r)) == 0, "multi_acc N=0 oracle +0.0");
            }
        }
        {
            auto r = gcall(p_ma, {GA::u64(0), GA::region(static_cast<const double*>(nullptr), 0, 32), GA::region(static_cast<const double*>(nullptr), 0, 32),
                                  GA::region(static_cast<const double*>(nullptr), 0, 32), GA::region(static_cast<const double*>(nullptr), 0, 32),
                                  GA::region_mut(Out, 10, 8)});
            expect(2, r && dbits(f64_of(*r)) == 0, "multi_acc N=0 with NULL inputs is +0.0");
            const double* Xc = X;
            reject(2, gcall(p_ma, {GA::u64(16), GA::region(Xc, 16, 32), GA::region(Xc, 16, 32), GA::region(static_cast<const double*>(Z), 16, 32),
                                   GA::region(static_cast<const double*>(Wd), 16, 32), GA::region_mut(Out, 10, 8)}),
                   "multi_acc overlapping X / Y");
            reject(2, gcall(p_ma, {GA::u64(16), GA::region(Xc + 1, 16, 8), GA::region(static_cast<const double*>(Y), 16, 32),
                                   GA::region(static_cast<const double*>(Z), 16, 32), GA::region(static_cast<const double*>(Wd), 16, 32), GA::region_mut(Out, 10, 8)}),
                   "multi_acc X not 32-byte aligned");
            reject(2, gcall(p_ma, {GA::u64(16), GA::region(Xc, 16, 32), GA::region(static_cast<const double*>(Y), 16, 32), GA::region(static_cast<const double*>(Z), 16, 32),
                                   GA::region(static_cast<const double*>(Wd), 16, 32), GA::region_mut(Out, 9, 8)}),
                   "multi_acc Out shorter than 10 moments");
            reject(2, gcall(p_ma, {GA::u64(16), GA::region(Xc, 16, 32), GA::region(static_cast<const double*>(Y), 16, 32), GA::region(static_cast<const double*>(Z), 16, 32),
                                   GA::region(static_cast<const double*>(Wd), 16, 32), GA::region(static_cast<const double*>(Out), 10, 8)}),
                   "multi_acc read-only region for region_mut Out");
        }

        // ---- modular_hash_pipeline: @fn mix_u64 / score_packet through direct calls, exact u64 ----
        auto fill_packets = [&](uint64_t n, bool edge) {
            for (uint64_t i = 0; i < n; ++i) {
                Pk[i].id = edge && i % 3 == 0 ? 0xFFFFFFFFu : uint32_t(splitmix64());
                Pk[i].len = edge && i % 5 == 0 ? 0 : uint32_t(splitmix64());
                Pk[i].payload = edge && i % 7 == 0 ? ~uint64_t(0) : splitmix64();
            }
        };
        for (int pass = 0; pass < 2; ++pass) {
            for (uint64_t n : sizes) {
                ++st22[3].sizes;
                fill_packets(n, pass == 1);
                for (uint64_t seed : {uint64_t(0), ~uint64_t(0), splitmix64()}) {
                    auto r = mh_call(n, Pk, seed);
                    expect(3, r.has_value(), std::format("modular gate N={}: {}", n, r ? "" : r.error()));
                    if (!r) continue;
                    const uint64_t want = msvc_modular_hash(n, Pk, seed);
                    expect(3, r->gpr_bits == want, std::format("modular N={} seed={} got=0x{:x} want=0x{:x}", n, seed, r->gpr_bits, want));
                }
            }
        }
        {
            auto r = mh_call(0, static_cast<const HostPacket*>(nullptr), 7);
            expect(3, r && r->gpr_bits == 0, "modular N=0 oracle 0 (NULL region)");
            fill_packets(16, false);
            reject(3, gcall(p_mh, {GA::u64(9), GA::region_bytes(Pk, 16, 8, false, 8), GA::u64(1)}), "modular P shorter than N");
            reject(3, gcall(p_mh, {GA::u64(4), GA::region_bytes(bPk.p + 4, 16, 4, false, 4), GA::u64(1)}), "modular P not 8-byte aligned");
            reject(3, gcall(p_mh, {GA::u64(4), GA::region_bytes(Pk, 8, 4, false, 8), GA::u64(1)}), "modular 8-byte elements for the 16-byte Packet layout");
            reject(3, gcall(p_mh, {GA::u64(4), GA::region_bytes(Pk, 16, 4, true, 8), GA::u64(1)}), "modular mutable region for read-only P");
        }

        for (size_t u = 0; u < std::size(N22); ++u) {
            p22_checks_total += st22[u].checks;
            p22_fails_total += st22[u].fails;
        }
        checks += p22_checks_total;
        fails += p22_fails_total;
        p22_ok &= p22_fails_total == 0;
        say("");
        say("== phase2_2  control flow / checked division / auto spill frames / @module via ffi_call_wave_generic");
        for (size_t u = 0; u < std::size(N22); ++u) {
            const P22Unit& g = N22[u];
            const HybridVerifyReport& h = hybrid.at(&g.P);
            std::string spans;
            for (const FunctionSpan& sp : g.P.cert.fn_spans) spans += std::format("{}{}@0x{:x}+{}", spans.empty() ? "" : " ", sp.name, sp.offset, sp.size);
            say("   {:<22} code={:>4} B insts={:>3}  TCB {}  hybrid {}  FFI {}/{} checks ({} edge sizes, {} edge cases, {} gate negatives)", g.key,
                g.P.cert.code_size, g.P.cert.inst_count, g.P.ok() ? "VERIFIED" : "REJECTED", h.verdict(), st22[u].checks - st22[u].fails, st22[u].checks,
                st22[u].sizes, st22[u].edges, st22[u].negatives);
            say("   {:<22} frame: spill={} saved_gprs=0x{:04x} saved_xmms=0x{:04x} frame={} B | calls: depth={} max_stack={} B{}", "",
                g.P.cert.uses_spill_frame ? "auto" : "none", g.P.cert.saved_gprs, g.P.cert.saved_xmms, g.P.cert.frame_bytes, g.P.cert.call_graph_depth,
                g.P.cert.call_graph_max_stack, spans.empty() ? "" : " | spans: " + spans);
            JArr spans_json;
            for (const FunctionSpan& sp : g.P.cert.fn_spans) {
                spans_json.add(JObj().add("name", jstr(sp.name)).add("offset", jnum(uint64_t(sp.offset))).add("size", jnum(uint64_t(sp.size))).str());
            }
            p22_units_json.add(JObj()
                                   .add("key", jstr(g.key))
                                   .add("construct", jstr(g.construct))
                                   .add("file", jstr(g.P.path))
                                   .add("lowering", jstr(g.P.irc.contract.lowering))
                                   .add("abi", jstr(abi::abi_name(g.P.kernel.abi)))
                                   .add("ret_type", jstr(g.P.irc.contract.ret_type))
                                   .add("code_size", jnum(g.P.cert.code_size))
                                   .add("inst_count", jnum(g.P.cert.inst_count))
                                   .add("sha256_code", jstr(to_hex(g.P.cert.sha256_code)))
                                   .add("cert_digest", jstr(to_hex(g.P.cert.cert_digest)))
                                   .add("ir_merkle_root", jstr(to_hex(g.P.merkle)))
                                   .add("cert_schema", jstr(kCertSchema))
                                   .add("tcb_verdict", jstr(g.P.ok() ? "VERIFIED" : "REJECTED"))
                                   .add("hybrid_verdict", jstr(h.verdict()))
                                   .add("hybrid", hybrid_brief_json(h))
                                   .add("frame", JObj()
                                                     .add("uses_spill_frame", jbool(g.P.cert.uses_spill_frame))
                                                     .add("saved_gprs", jnum(uint64_t(g.P.cert.saved_gprs)))
                                                     .add("saved_xmms", jnum(uint64_t(g.P.cert.saved_xmms)))
                                                     .add("frame_bytes", jnum(uint64_t(g.P.cert.frame_bytes)))
                                                     .str())
                                   .add("call_graph", JObj()
                                                          .add("fn_count", jnum(uint64_t(g.P.cert.fn_count)))
                                                          .add("depth", jnum(uint64_t(g.P.cert.call_graph_depth)))
                                                          .add("max_stack_bytes", jnum(uint64_t(g.P.cert.call_graph_max_stack)))
                                                          .add("spans", spans_json.str())
                                                          .str())
                                   .add("ffi", JObj()
                                                   .add("gate", jstr("ffi_call_wave_generic"))
                                                   .add("checks", jnum(uint64_t(st22[u].checks)))
                                                   .add("passed", jnum(uint64_t(st22[u].checks - st22[u].fails)))
                                                   .add("failed", jnum(uint64_t(st22[u].fails)))
                                                   .add("edge_sizes", jnum(uint64_t(st22[u].sizes)))
                                                   .add("edge_cases", jnum(uint64_t(st22[u].edges)))
                                                   .add("gate_negatives", jnum(uint64_t(st22[u].negatives)))
                                                   .str())
                                   .add("passed", jbool(g.P.ok() && h.verified && st22[u].fails == 0))
                                   .str());
        }
        say("   (binary_search_u64 exact + lower-bound contract on sorted arrays with duplicates / gaps / u64_max; eval_bytecode_switch exact incl.");
        say("    division by zero and INT64_MIN / -1 in sdiv / srem arms; multi_acc_spill_f64 Out[0..9] + result bit-exact with Out canaries;");
        say("    modular_hash_pipeline exact through @fn direct calls; N=0 oracles with NULL regions; gate negatives on layout / align / length / arity)");

        // ---- benchmarks: jot (through the gate) vs MSVC exact C++ reference semantics, block-interleaved ----
        const auto reading = thermal.sample();
        const double core_per_tsc = reading.core_ghz / timer.tsc_ghz();
        say("");
        say("== phase2_2 benchmarks  core {:.3f} GHz  (jot = every call through ffi_call_wave_generic; gate = the same gate + call at N=0)", reading.core_ghz);
        say("   {:<22} {:<10} {:>6}  {:>10} {:>10} {:>8}  {:>7}  {:>8}  {}", "unit", "set", "N", "jot ns", "msvc ns", "gate ns", "x msvc", "work/cyc", "check");
        struct BenchCase {
            const char* key;
            const char* set;
            uint64_t n;
            double bytes, work;
            const char* unit;
            size_t samples, warmup;
            std::function<void()> jot, msvc, gate0;
            bool jot_ok, msvc_ok;
            std::string check;
        };
        auto run_case = [&](BenchCase c) {
            const std::vector<std::function<void()>> fns{c.jot, c.msvc, c.gate0};
            const auto stt = timer.measure_interleaved(fns, c.samples, c.warmup);
            auto ns = [&](size_t j) { return std::max(stt[j].median, 1.0) / timer.tsc_ghz(); };
            const double jot_ns = ns(0), msvc_ns = ns(1), gate_ns = ns(2);
            const double core_cyc = stt[0].median * core_per_tsc;
            const bool passed = c.jot_ok && c.msvc_ok;
            p22_ok &= passed;
            say("   {:<22} {:<10} {:>6}  {:>10.1f} {:>10.1f} {:>8.1f}  {:>6.2f}x  {:>5.2f} {:<3}  {}", c.key, c.set, c.n, jot_ns, msvc_ns, gate_ns, msvc_ns / jot_ns,
                c.work / std::max(core_cyc, 1.0), c.unit, passed ? c.check : "FAIL " + c.check);
            p22_bench_json.add(JObj()
                                   .add("unit", jstr(c.key))
                                   .add("set", jstr(c.set))
                                   .add("N", jnum(c.n))
                                   .add("bytes_per_call", jnum(c.bytes))
                                   .add("samples", jnum(uint64_t(stt[0].samples)))
                                   .add("migrated", jnum(uint64_t(stt[0].migrated)))
                                   .add("jot_ns", jnum(jot_ns))
                                   .add("jot_p10_ns", jnum(std::max(stt[0].p10, 1.0) / timer.tsc_ghz()))
                                   .add("jot_p90_ns", jnum(std::max(stt[0].p90, 1.0) / timer.tsc_ghz()))
                                   .add("gate_n0_ns", jnum(gate_ns))
                                   .add("jot_minus_gate_ns", jnum(std::max(jot_ns - gate_ns, 0.0)))
                                   .add("msvc_ns", jnum(msvc_ns))
                                   .add("speedup_vs_msvc", jnum(msvc_ns / jot_ns))
                                   .add("work_per_core_cycle", jnum(c.work / std::max(core_cyc, 1.0)))
                                   .add("work_unit", jstr(c.unit))
                                   .add("jot_ok", jbool(c.jot_ok))
                                   .add("msvc_ok", jbool(c.msvc_ok))
                                   .add("check", jstr(c.check))
                                   .add("passed", jbool(passed))
                                   .str());
        };
        // binary_search_u64: 512 KiB sorted array (N = 65536), 64 lookups per timed call (half present, half absent)
        {
            const uint64_t n = kMaxN22;
            fill_sorted(n, false);
            std::vector<uint64_t> keys(64);
            for (size_t k = 0; k < keys.size(); ++k) keys[k] = A22[splitmix64() % n] + (k % 2);
            bool jok = true, mok = true;
            for (uint64_t key : keys) {
                auto r = bs_call(n, A22, key);
                const uint64_t want = msvc_binary_search_u64(n, A22, key);
                jok &= r && r->gpr_bits == want && bs_contract(n, key, r->gpr_bits);
                mok &= bs_contract(n, key, want);
            }
            run_case({"binary_search_u64", "L2_512KiB", n, 64.0 * 17 * 8, 64.0, "lkp", 2001, 20,
                      [&, n] {
                          uint64_t s = 0;
                          for (uint64_t key : keys) s += bs_call(n, A22, key).value_or(GenericResult{}).gpr_bits;
                          g_sink_u = s;
                      },
                      [&, n] {
                          uint64_t s = 0;
                          for (uint64_t key : keys) s += msvc_binary_search_u64(n, A22, key);
                          g_sink_u = s;
                      },
                      [&] {
                          uint64_t s = 0;
                          for (uint64_t key : keys) s += bs_call(0, A22, key).value_or(GenericResult{}).gpr_bits;
                          g_sink_u = s;
                      },
                      jok, mok, "64 lookups / call: exact == msvc + lower-bound contract"});
        }
        // eval_bytecode_switch: 32 KiB program (N = 2048 ops, all six arms incl. checked sdiv / srem)
        {
            const uint64_t n = 2048;
            fill_ops(n, 1);
            const int64_t want = msvc_eval_bytecode(n, Ops, 12345);
            auto r = sw_call(n, Ops, 12345);
            run_case({"eval_bytecode_switch", "L1_32KiB", n, 16.0 * double(n), double(n), "op", 4001, 50,
                      [&, n] { g_sink_u = sw_call(n, Ops, 12345).value_or(GenericResult{}).gpr_bits; },
                      [&, n] { g_sink_u = uint64_t(msvc_eval_bytecode(n, Ops, 12345)); },
                      [&] { g_sink_u = sw_call(0, Ops, 12345).value_or(GenericResult{}).gpr_bits; },
                      r && int64_t(r->gpr_bits) == want, true, "exact i64 (mod 2^64), #DE-free checked division"});
        }
        // multi_acc_spill_f64: 4 x 64 KiB inputs (N = 8192), 10 moments = 20 FLOP per element
        {
            const uint64_t n = 8192;
            fill_f64(n, false);
            const double want = msvc_multi_acc_f64(n, X, Y, Z, Wd, ref_out);
            auto r = ma_call(n, Out);
            bool jok = r && dbits(f64_of(*r)) == dbits(want);
            for (int k = 0; k < 10; ++k) jok &= dbits(Out[k]) == dbits(ref_out[k]);
            run_case({"multi_acc_spill_f64", "L2_256KiB", n, 32.0 * double(n), 20.0 * double(n), "FLP", 801, 10,
                      [&, n] { g_sink_f = float(f64_of(ma_call(n, Out).value_or(GenericResult{}))); },
                      [&, n] { g_sink_f = float(msvc_multi_acc_f64(n, X, Y, Z, Wd, ref_out)); },
                      [&] { g_sink_f = float(f64_of(ma_call(0, Out).value_or(GenericResult{}))); }, jok, true,
                      "Out[0..9] + result bit-exact (same fma / reduction order)"});
        }
        // modular_hash_pipeline: 32 KiB packets (N = 2048), 2 nested direct calls per packet
        {
            const uint64_t n = 2048;
            fill_packets(n, false);
            const uint64_t want = msvc_modular_hash(n, Pk, 0x9E3779B97F4A7C15ull);
            auto r = mh_call(n, Pk, 0x9E3779B97F4A7C15ull);
            run_case({"modular_hash_pipeline", "L1_32KiB", n, 16.0 * double(n), double(n), "pkt", 4001, 50,
                      [&, n] { g_sink_u = mh_call(n, Pk, 0x9E3779B97F4A7C15ull).value_or(GenericResult{}).gpr_bits; },
                      [&, n] { g_sink_u = msvc_modular_hash(n, Pk, 0x9E3779B97F4A7C15ull); },
                      [&] { g_sink_u = mh_call(0, Pk, 0x9E3779B97F4A7C15ull).value_or(GenericResult{}).gpr_bits; },
                      r && r->gpr_bits == want, true, "exact u64 through @fn calls"});
        }
        say("   (x msvc = MSVC median / jot median, > 1 means jot is faster; work/cyc = jot lookups / ops / FLOP / packets per core cycle;");
        say("    MSVC /O2 /Oi /arch:AVX2 /fp:precise, exact C++ reference semantics of each @axiom contract)");
    }
    all_ok &= p22_ok;

    // ---------------- Phase 2.3: ScopedVaArena containers (stdlib/*.jots) through the jot_stdlib.hpp handles ----------------
    // Every container call goes through ffi_call_wave_generic with the unit's verify_ir()-minted IrContract: arena liveness
    // (borrow.expired_scope), exclusive borrows (borrow.alias_conflict), req proof.pow2 and arena.reserve_va are enforced per call.
    JArr p23_units_json, p23_safety_json, p23_bench_json;
    std::string radix_unit_json = "null";
    bool p23_ok = true;
    size_t p23_checks = 0, p23_fails = 0, p23_safety = 0;
    {
        const StdlibKernels& K = *stdk;
        auto expect23 = [&](bool cond, const std::string& what) {
            ++p23_checks;
            if (!cond) {
                ++p23_fails;
                if (p23_fails <= 10) say("    FAIL: phase2_3 {}", what);
            }
            return cond;
        };
        auto reserved = ScopedVaArena::reserve(size_t(32) << 20);
        if (!reserved) return say("  phase2_3: {}", reserved.error()), 2;
        ScopedVaArena va = std::move(*reserved);
        using U64Result = std::expected<uint64_t, std::string>;
        auto err_of = [](const auto& r) { return r ? std::string("accepted") : r.error(); };
        auto safety = [&](std::string_view name, std::string_view code, const std::string& got, bool rejected) {
            const bool ok = rejected && got.find(code) != std::string::npos;
            ++p23_safety;
            expect23(ok, std::format("{}: expected a {} rejection, got '{}'", name, code, got));
            p23_safety_json.add(JObj().add("check", jstr(name)).add("expect", jstr(code)).add("got", jstr(got)).add("passed", jbool(ok)).str());
            say("   [safety] {:<46} {:<24} {}", name, ok ? "rejected as expected" : "FAIL", got.substr(0, 110));
        };
        say("");
        say("== phase2_3  ScopedVaArena containers (stdlib/*.jots) via jot_stdlib.hpp + ffi_call_wave_generic");
        // ---- (1) lifetime / borrow / pow2 / arena gate negatives ---------------------------------------------------------
        {
            // expired scope: a handle created inside an ArenaScope is refused after the scope exits
            std::optional<JotVecU64> v;
            U64Result live = std::unexpected(std::string("not created"));
            const size_t used0 = va.used_bytes();
            {
                ArenaScope sc = va.enter_scope();
                auto c = JotVecU64::create(va, K, 64);
                if (c) {
                    v.emplace(std::move(*c));
                    const std::array<uint64_t, 4> in{1, 2, 3, 4};
                    live = v->push_filter(in, 0);
                }
                expect23(live && *live == 4 && v && v->len() == 4, std::format("vec push inside its live scope: {}", err_of(live)));
            }
            expect23(va.used_bytes() == used0, "ArenaScope exit rewinds the bump cursor to its watermark");
            const std::array<uint64_t, 2> in{5, 6};
            const U64Result r = v ? v->push_filter(in, 0) : U64Result(std::unexpected(std::string("not created")));
            safety("Vec push after its ArenaScope exited", "borrow.expired_scope", err_of(r), !r);
        }
        {
            // nested scopes: the outer handle stays valid after an inner scope exits; the inner one does not
            ArenaScope outer = va.enter_scope();
            auto q = JotRingBufU64::create(va, K, 8);
            std::optional<JotHashMapU64> m;
            {
                ArenaScope inner = va.enter_scope();
                auto c = JotHashMapU64::create(va, K, 16);
                if (c) m.emplace(std::move(*c));
                const std::array<uint64_t, 3> keys{7, 8, 9}, vals{70, 80, 90};
                const U64Result ins = m ? m->insert_batch(keys, vals) : U64Result(std::unexpected(std::string("not created")));
                expect23(ins && *ins == 3, std::format("hashmap insert inside its live inner scope: {}", err_of(ins)));
            }
            const std::array<uint64_t, 3> items{1, 2, 3};
            const U64Result enq = q ? q->enqueue_batch(items) : U64Result(std::unexpected(q.error()));
            expect23(enq && *enq == 3 && q->len() == 3, std::format("outer-scope ringbuf still live after the inner scope exited: {}", err_of(enq)));
            const std::array<uint64_t, 1> k1{7};
            std::array<uint64_t, 1> o1{};
            const U64Result r = m ? m->lookup_batch(k1, o1) : U64Result(std::unexpected(std::string("not created")));
            safety("HashMap lookup after its inner ArenaScope exited", "borrow.expired_scope", err_of(r), !r);
        }
        {
            // destroyed arena: every slice of it is refused (the gate never touches the released VA range)
            std::optional<ScopedVaArena> a2;
            if (auto r2 = ScopedVaArena::reserve(size_t(1) << 20)) a2.emplace(std::move(*r2));
            std::optional<JotVecU64> v2;
            if (a2) {
                if (auto c = JotVecU64::create(*a2, K, 16)) v2.emplace(std::move(*c));
            }
            a2.reset();
            const std::array<uint64_t, 1> in{1};
            const U64Result r = v2 ? v2->push_filter(in, 0) : U64Result(std::unexpected(std::string("not created")));
            safety("Vec push after its ScopedVaArena was destroyed", "borrow.expired_scope", err_of(r), !r);
        }
        {
            ArenaScope sc = va.enter_scope();
            // alias conflict: an exclusive borrow overlapping another region argument
            auto m = JotHashMapU64::create(va, K, 16);
            if (m) {
                const std::array<uint64_t, 4> keys{1, 2, 3, 4};
                std::span<uint64_t> alias(reinterpret_cast<uint64_t*>(m->table_slice().ptr), 4);
                const U64Result r = m->lookup_batch(keys, alias);
                safety("HashMap lookup with Vals aliasing the Table", "borrow.alias_conflict", err_of(r), !r);
            } else {
                expect23(false, m.error());
            }
            auto v = JotVecU64::create(va, K, 32);
            if (v) {
                const U64Result r = v->push_filter(std::span<const uint64_t>(v->data_slice().ptr, 8), 0);
                safety("Vec push with In aliasing its own Data", "borrow.alias_conflict", err_of(r), !r);
            } else {
                expect23(false, v.error());
            }
            // non-power-of-two capacities: req proof.pow2(Cap)
            auto m48 = JotHashMapU64::create(va, K, 48);
            if (m48) {
                const std::array<uint64_t, 2> keys{1, 2}, vals{3, 4};
                const U64Result r = m48->insert_batch(keys, vals);
                safety("HashMap insert with Cap = 48 (not a power of two)", "proof.pow2_violation", err_of(r), !r);
            }
            auto q24 = JotRingBufU64::create(va, K, 24);
            if (q24) {
                const std::array<uint64_t, 2> items{1, 2};
                const U64Result r = q24->enqueue_batch(items);
                safety("RingBuf enqueue with Cap = 24 (not a power of two)", "proof.pow2_violation", err_of(r), !r);
            }
            // arena.reserve_va: an arena slice that does not reserve max_bytes of VA
            auto small = va.alloc<uint64_t>(64, 64);
            if (small) {
                const U64Result r = JotSortU64::sort_in_place(K, *small);
                safety("Sort on an arena slice reserving 512 B < 262144 B", "arena.contract_violation", err_of(r), !r);
            }
            // RadixSort: the same reservation rule for A, and no scratch left behind by accepted or refused calls
            const JotRadixSortU64 radix(K);
            {
                ArenaScope rs = va.enter_scope();
                auto low = va.alloc<uint64_t>(64, 64);
                auto full = va.alloc<uint64_t>(64, 64, size_t(kRadixMaxN));
                auto over = va.alloc<uint64_t>(size_t(kRadixMaxN) + 1, 64);
                if (expect23(low && full && over, "RadixSort safety: arena allocation")) {
                    const size_t used = va.used_bytes(), depth = va.scope_depth();
                    const U64Result r = radix.sort_in_place(va, *low);
                    safety("RadixSort on an arena slice reserving 512 B < 524288 B", "arena.contract_violation", err_of(r), !r);
                    const U64Result o = radix.sort_in_place(va, *over);
                    safety("RadixSort of 65537 elements", "req proof.size(N <= 65536)", err_of(o), !o);
                    const U64Result g = radix.sort_in_place(va, *full);
                    expect23(g && *g == 0 && va.used_bytes() == used && va.scope_depth() == depth,
                             std::format("RadixSort reclaims its Tmp / Hist scope on every path: {}", err_of(g)));
                }
            }
            // req proof.align(A, 64) on plain memory
            std::vector<uint64_t> raw(80);
            uint64_t* base = raw.data();
            while (reinterpret_cast<uintptr_t>(base) % 64 != 8) ++base;
            const U64Result ra = JotSortU64::sort_in_place(K, std::span<uint64_t>(base, 16));
            safety("Sort on plain memory 8 B off 64-byte alignment", "proof.align", err_of(ra), !ra);
            // Str: invalid UTF-8 is an error, valid-but-absent is nullopt
            const auto inv = JotStr::find_utf8(K, std::string_view("ab\xC0\xAF" "cd"), "cd");
            safety("Str search in an overlong-encoded haystack", "utf8.invalid", inv ? std::string("accepted") : inv.error(), !inv);
            const auto sur = JotStr::find_utf8(K, "abc", std::string_view("\xED\xA0\x80"));
            safety("Str search for a UTF-16 surrogate needle", "utf8.invalid", sur ? std::string("accepted") : sur.error(), !sur);
        }
        // ---- (2) exact correctness sweeps against STL models -----------------------------------------------------------
        size_t sweep_vec = 0, sweep_str = 0, sweep_hash = 0, sweep_ring = 0, sweep_sort = 0, sweep_radix = 0;
        {
            ArenaScope sc = va.enter_scope();
            for (int t = 0; t < 96; ++t) {
                ArenaScope it = va.enter_scope();
                const uint64_t cap = 1 + splitmix64() % 64;
                auto v = JotVecU64::create(va, K, cap);
                if (!expect23(bool(v), v ? std::string() : v.error())) break;
                std::vector<uint64_t> model;
                model.reserve(cap);
                for (int batch = 0; batch < 3; ++batch) {
                    std::vector<uint64_t> in(splitmix64() % 48);
                    for (auto& x : in) x = splitmix64() % 100;
                    const uint64_t minv = splitmix64() % 100;
                    const size_t before = model.size();
                    for (uint64_t x : in) {
                        if (x >= minv && model.size() < cap) model.push_back(x);
                    }
                    const U64Result r = v->push_filter(in, minv);
                    const bool ok = r && *r == model.size() - before && v->len() == model.size() &&
                                    std::equal(model.begin(), model.end(), v->data().begin(), v->data().end());
                    expect23(ok, std::format("Vec cap {} batch {}: {} vs std::vector", cap, batch, err_of(r)));
                    ++sweep_vec;
                }
            }
            for (int t = 0; t < 240; ++t) {
                const std::string hay = utf8_text_ref(splitmix64() % 96, t % 5 == 4);
                std::string need;
                if (t % 3 == 0 && !hay.empty()) {
                    const size_t at = size_t(splitmix64() % hay.size());
                    need = hay.substr(at, size_t(1 + splitmix64() % 6));
                } else if (t % 3 == 1) {
                    need = utf8_text_ref(size_t(1 + splitmix64() % 3), t % 7 == 1);
                }
                const auto r = JotStr::find_utf8(K, hay, need);
                bool ok = false;
                if (!utf8_valid_ref(hay) || !utf8_valid_ref(need)) {
                    ok = !r && r.error().contains("utf8.invalid");
                } else {
                    const size_t p = std::string_view(hay).find(need);
                    ok = r && (p == std::string_view::npos ? !r->has_value() : (r->has_value() && **r == p));
                }
                expect23(ok, std::format("Str sweep {} ({} B / {} B) vs UTF-8 + std::string_view::find", t, hay.size(), need.size()));
                ++sweep_str;
            }
            // long haystacks: every alignment of the SIMD block loops, their scalar tails and whole-character needles
            for (int t = 0; t < 240; ++t) {
                const std::string hay = utf8_text_ref(96 + splitmix64() % 928, t % 3 == 2);
                auto lead = [&](size_t p) {
                    while (p < hay.size() && (uint8_t(hay[p]) & 0xC0) == 0x80) ++p;
                    return p;
                };
                const size_t at = lead(size_t(splitmix64() % hay.size()));
                const std::string need = hay.substr(at, lead(std::min(hay.size(), at + 1 + size_t(splitmix64() % 48))) - at);
                const auto r = JotStr::find_utf8(K, hay, need);
                bool ok = false;
                if (!utf8_valid_ref(hay) || !utf8_valid_ref(need)) {
                    ok = !r && r.error().contains("utf8.invalid");
                } else {
                    ok = r && r->has_value() && **r == std::string_view(hay).find(need);
                }
                expect23(ok, std::format("Str long sweep {} ({} B / {} B) vs UTF-8 + std::string_view::find", t, hay.size(), need.size()));
                ++sweep_str;
            }
            // the needle may be a view into the haystack (the handle searches through a copy: region.disjoint)
            {
                const std::string hay = "\xE3\x81\x82\xE3\x81\x84 needle \xF0\x9F\x98\x80 tail";
                const std::string_view hv(hay);
                const auto r = JotStr::find_utf8(K, hv, hv.substr(7, 6));
                expect23(r && r->has_value() && **r == 7, "Str search for a needle that is a view into the haystack");
                ++sweep_str;
            }
            for (uint64_t cap : {1ull, 2ull, 8ull, 64ull}) {
                ArenaScope it = va.enter_scope();
                auto m = JotHashMapU64::create(va, K, cap);
                if (!expect23(bool(m), m ? std::string() : m.error())) break;
                std::unordered_map<uint64_t, uint64_t> model;
                std::vector<uint64_t> pool;
                for (uint64_t i = 0; i < cap + cap / 2 + 2; ++i) pool.push_back(splitmix64() >> (splitmix64() % 40));
                for (int batch = 0; batch < 36; ++batch) {
                    const int mode = int(splitmix64() % 3);
                    std::vector<uint64_t> keys(splitmix64() % (2 * cap + 3)), vals(keys.size()), out(keys.size());
                    for (size_t i = 0; i < keys.size(); ++i) keys[i] = pool[splitmix64() % pool.size()], vals[i] = splitmix64();
                    uint64_t want = 0;
                    bool ok = true;
                    U64Result r = std::unexpected(std::string("unset"));
                    if (mode == 0) {
                        for (size_t i = 0; i < keys.size(); ++i) {
                            if (model.contains(keys[i]) || model.size() < cap) model[keys[i]] = vals[i], ++want;
                        }
                        r = m->insert_batch(keys, vals);
                    } else if (mode == 1) {
                        r = m->lookup_batch(keys, out);
                        for (size_t i = 0; i < keys.size(); ++i) {
                            const auto f = model.find(keys[i]);
                            want += f != model.end();
                            ok = ok && out[i] == (f != model.end() ? f->second : kHashMiss);
                        }
                    } else {
                        for (uint64_t k : keys) want += model.erase(k);
                        r = m->erase_batch(keys);
                    }
                    size_t occupied = 0;
                    for (const HashSlotU64& s : m->slots()) {
                        if (s.state != 1) continue;
                        ++occupied;
                        const auto f = model.find(s.key);
                        ok = ok && f != model.end() && f->second == s.val;
                    }
                    ok = ok && r && *r == want && occupied == model.size();
                    expect23(ok, std::format("HashMap cap {} batch {} mode {}: {} vs std::unordered_map", cap, batch, mode, err_of(r)));
                    ++sweep_hash;
                }
            }
            for (uint64_t cap : {1ull, 4ull, 16ull}) {
                ArenaScope it = va.enter_scope();
                auto q = JotRingBufU64::create(va, K, cap);
                if (!expect23(bool(q), q ? std::string() : q.error())) break;
                std::deque<uint64_t> model;
                for (int batch = 0; batch < 48; ++batch) {
                    const bool enq = splitmix64() % 2 == 0;
                    std::vector<uint64_t> buf(splitmix64() % (cap + 3));
                    bool ok = true;
                    U64Result r = std::unexpected(std::string("unset"));
                    uint64_t want = 0;
                    if (enq) {
                        for (auto& x : buf) x = splitmix64();
                        want = std::min<uint64_t>(buf.size(), cap - model.size());
                        for (uint64_t i = 0; i < want; ++i) model.push_back(buf[i]);
                        r = q->enqueue_batch(buf);
                    } else {
                        r = q->dequeue_batch(buf);
                        want = std::min<uint64_t>(buf.size(), model.size());
                        for (uint64_t i = 0; i < want; ++i) {
                            ok = ok && buf[i] == model.front();
                            model.pop_front();
                        }
                    }
                    ok = ok && r && *r == want && q->len() == model.size();
                    expect23(ok, std::format("RingBuf cap {} batch {} ({}): {} vs std::deque", cap, batch, enq ? "enqueue" : "dequeue", err_of(r)));
                    ++sweep_ring;
                }
            }
            for (size_t n : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(17), size_t(100), size_t(1000), size_t(2048), size_t(4096)}) {
                for (int cls = 0; cls < 3; ++cls) {
                    ArenaScope it = va.enter_scope();
                    auto a = va.alloc<uint64_t>(n, 64, size_t(kSortMaxN) * 8);  // reserves arena.reserve_va(A, max_bytes = 262144)
                    if (!expect23(bool(a), a ? std::string() : a.error())) break;
                    std::vector<uint64_t> src(n);
                    for (size_t i = 0; i < n; ++i) src[i] = cls == 0 ? splitmix64() : cls == 1 ? splitmix64() % 5 : uint64_t(n - i);
                    if (n) std::memcpy(a->ptr, src.data(), n * 8);
                    const uint64_t shifts = shell_shifts_ref(src);
                    std::sort(src.begin(), src.end());
                    const U64Result r = JotSortU64::sort_in_place(K, *a);
                    const bool ok = r && *r == shifts && std::equal(src.begin(), src.end(), a->ptr, a->ptr + n);
                    expect23(ok, std::format("Sort N {} class {}: {} vs std::sort + reference shift count", n, cls, err_of(r)));
                    ++sweep_sort;
                }
            }
            const JotRadixSortU64 radix(K);
            for (size_t n : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(17), size_t(255), size_t(256), size_t(257), size_t(2048), size_t(4097),
                             size_t(16384), size_t(kRadixMaxN)}) {
                for (int cls = 0; cls < 7; ++cls) {
                    ArenaScope it = va.enter_scope();
                    auto a = va.alloc<uint64_t>(n, 64, size_t(kRadixMaxN));  // reserves arena.reserve_va(A, max_bytes = 524288)
                    if (!expect23(bool(a), a ? std::string() : a.error())) break;
                    std::vector<uint64_t> src(n);
                    for (size_t i = 0; i < n; ++i) {
                        const uint64_t x = splitmix64();
                        src[i] = cls == 0 ? x : cls == 1 ? x >> 32 : cls == 2 ? x >> 48 : cls == 3 ? 42 : cls == 4 ? uint64_t(n - i) : cls == 5 ? (x % 5) << 56 : x & 0xFF0000FF00FF0000ull;
                    }
                    if (n) std::memcpy(a->ptr, src.data(), n * 8);
                    const uint64_t passes = radix_passes_ref(src);
                    std::sort(src.begin(), src.end());
                    const size_t used = va.used_bytes();
                    const U64Result r = radix.sort_in_place(va, *a);
                    const bool ok = r && *r == passes && std::equal(src.begin(), src.end(), a->ptr, a->ptr + n) && va.used_bytes() == used;
                    expect23(ok, std::format("RadixSort N {} class {}: {} vs std::sort + {} active byte lanes", n, cls, err_of(r), passes));
                    ++sweep_radix;
                }
            }
        }
        say("   [sweep]  exact vs STL models: Vec {} batches | Str {} searches | HashMap {} batches (+ table consistency) | RingBuf {} batches | "
            "Sort {} arrays (+ shift count) | RadixSort {} arrays up to N = 65536 (+ pass count)",
            sweep_vec, sweep_str, sweep_hash, sweep_ring, sweep_sort, sweep_radix);
        // ---- (3) per-unit facts ----------------------------------------------------------------------------------------
        auto unit_facts = [&](const Pipeline& P, const StdlibUnit& su, const HybridVerifyReport& h) {
            const IrContract& c = P.irc.contract;
            JArr arena_j, borrow_j, pow2_j;
            std::string reqs;
            for (const auto& a : c.arena_reqs) {
                arena_j.add(JObj().add("region", jstr(c.params[a.param_index].name)).add("max_bytes", jnum(a.max_bytes)).add("align", jnum(uint64_t(a.align))).str());
                reqs += std::format(" arena({}, {} B, align {})", c.params[a.param_index].name, a.max_bytes, a.align);
            }
            for (const auto& b : c.borrow_reqs) {
                borrow_j.add(JObj().add("region", jstr(c.params[b.param_index].name)).add("mode", jstr(b.exclusive ? "exclusive" : "shared")).str());
                reqs += std::format(" borrow({}, {})", c.params[b.param_index].name, b.exclusive ? "excl" : "shared");
            }
            for (uint8_t pi : c.pow2_params) {
                pow2_j.add(jstr(c.params[pi].name));
                reqs += std::format(" pow2({})", c.params[pi].name);
            }
            say("   {:<20} code={:>4} B insts={:>3}  TCB {}  hybrid {} (t1 {:.1f} ms | t2 {:.1f} ms | t3 {:.1f} ms)  RX {:.1f} us  fns={} depth={} stack={} B |{}",
                su.spec.label, P.cert.code_size, P.cert.inst_count, P.ok() ? "VERIFIED" : "REJECTED", h.verdict(), h.tier1.elapsed_us / 1000,
                h.tier2.elapsed_us / 1000, h.tier3.elapsed_us / 1000, su.load_us, P.cert.fn_count, P.cert.call_graph_depth, P.cert.call_graph_max_stack, reqs);
            p23_ok &= P.ok() && h.verified && su.exe.loaded();
            return JObj()
                .add("key", jstr(P.kernel.unit_name))
                .add("container", jstr(su.spec.label))
                .add("file", jstr(P.path))
                .add("lowering", jstr(c.lowering))
                .add("abi", jstr(abi::abi_name(P.kernel.abi)))
                .add("module", jstr(c.module_name))
                .add("code_size", jnum(P.cert.code_size))
                .add("inst_count", jnum(P.cert.inst_count))
                .add("sha256_code", jstr(to_hex(P.cert.sha256_code)))
                .add("cert_digest", jstr(to_hex(P.cert.cert_digest)))
                .add("ir_merkle_root", jstr(to_hex(P.merkle)))
                .add("cert_schema", jstr(kCertSchema))
                .add("tcb_verdict", jstr(P.ok() ? "VERIFIED" : "REJECTED"))
                .add("hybrid_verdict", jstr(h.verdict()))
                .add("hybrid", hybrid_brief_json(h))
                .add("rx_loaded", jbool(su.exe.loaded()))
                .add("rx_load_us", jnum(su.load_us))
                .add("call_graph", JObj()
                                       .add("fn_count", jnum(uint64_t(P.cert.fn_count)))
                                       .add("depth", jnum(uint64_t(P.cert.call_graph_depth)))
                                       .add("max_stack_bytes", jnum(uint64_t(P.cert.call_graph_max_stack)))
                                       .str())
                .add("arena", arena_j.str())
                .add("borrow", borrow_j.str())
                .add("pow2", pow2_j.str())
                .add("bounds_witnesses", jnum(uint64_t(c.bounds_witnesses)))
                .add("passed", jbool(P.ok() && h.verified && su.exe.loaded()))
                .str();
        };
        for (size_t i = 0; i < kStdlibUnits; ++i) p23_units_json.add(unit_facts(N23[i].P, K.units[i], hybrid.at(&N23[i].P)));
        radix_unit_json = unit_facts(N23R.P, K.radix_sort, radix_hybrid);

        // ---- (4) benchmarks: jot containers (every call through the gate) vs STL, block-interleaved -----------------------
        const auto reading = thermal.sample();
        const double core_per_tsc = reading.core_ghz / timer.tsc_ghz();
        say("");
        say("== phase2_3 benchmarks  core {:.3f} GHz  (jot = jot_stdlib.hpp handle, every call through ffi_call_wave_generic; gate = same call, empty batch)",
            reading.core_ghz);
        say("   {:<16} {:<36} {:>5}  {:>10} {:>10} {:>8}  {:>7}  {:>8}  {}", "container", "STL baseline", "N", "jot ns", "stl ns", "gate ns", "x stl",
            "elem/cyc", "check");
        struct Case23 {
            const char* container;
            const char* baseline;
            uint64_t n;
            size_t samples, warmup;
            std::function<void()> jot, stl, gate0;
            bool jot_ok, stl_ok;
            std::string check;
        };
        auto run23 = [&](Case23 c) {
            const std::vector<std::function<void()>> fns{c.jot, c.stl, c.gate0};
            const auto stt = timer.measure_interleaved(fns, c.samples, c.warmup);
            auto ns = [&](size_t j) { return std::max(stt[j].median, 1.0) / timer.tsc_ghz(); };
            const double jot_ns = ns(0), stl_ns = ns(1), gate_ns = ns(2);
            const double core_cyc = stt[0].median * core_per_tsc;
            const bool passed = c.jot_ok && c.stl_ok;
            p23_ok &= passed;
            expect23(passed, std::format("{} benchmark correctness: {}", c.container, c.check));
            say("   {:<16} {:<36} {:>5}  {:>10.1f} {:>10.1f} {:>8.1f}  {:>6.2f}x  {:>8.3f}  {}", c.container, c.baseline, c.n, jot_ns, stl_ns, gate_ns,
                stl_ns / jot_ns, double(c.n) / std::max(core_cyc, 1.0), passed ? c.check : "FAIL " + c.check);
            p23_bench_json.add(JObj()
                                   .add("container", jstr(c.container))
                                   .add("baseline", jstr(c.baseline))
                                   .add("N", jnum(c.n))
                                   .add("samples", jnum(uint64_t(stt[0].samples)))
                                   .add("migrated", jnum(uint64_t(stt[0].migrated)))
                                   .add("jot_ns", jnum(jot_ns))
                                   .add("jot_p10_ns", jnum(std::max(stt[0].p10, 1.0) / timer.tsc_ghz()))
                                   .add("jot_p90_ns", jnum(std::max(stt[0].p90, 1.0) / timer.tsc_ghz()))
                                   .add("gate_n0_ns", jnum(gate_ns))
                                   .add("jot_minus_gate_ns", jnum(std::max(jot_ns - gate_ns, 0.0)))
                                   .add("stl_ns", jnum(stl_ns))
                                   .add("speedup_vs_stl", jnum(stl_ns / jot_ns))
                                   .add("elements_per_core_cycle", jnum(double(c.n) / std::max(core_cyc, 1.0)))
                                   .add("jot_ok", jbool(c.jot_ok))
                                   .add("stl_ok", jbool(c.stl_ok))
                                   .add("check", jstr(c.check))
                                   .add("passed", jbool(passed))
                                   .str());
        };
        ArenaScope bench_scope = va.enter_scope();
        constexpr uint64_t kN23 = 2048;
        // Vec<u64> filtered push vs std::vector::push_back (reserved): N = 2048 inputs, ~50% kept, Cap = 2048
        {
            auto v = JotVecU64::create(va, K, kN23);
            if (!v) return say("  phase2_3 vec: {}", v.error()), 2;
            std::vector<uint64_t> in(kN23), sv;
            sv.reserve(kN23);
            for (auto& x : in) x = splitmix64() % 1000;
            const uint64_t minv = 500;
            auto stl_push = [&] {
                sv.clear();
                for (uint64_t x : in) {
                    if (x >= minv && sv.size() < kN23) sv.push_back(x);
                }
                return sv.size();
            };
            auto jot_push = [&] {
                v->header_slice().ptr->len = 0;
                return v->push_filter(in, minv);
            };
            const U64Result r = jot_push();
            const size_t want = stl_push();
            const bool jok = r && *r == want && std::equal(sv.begin(), sv.end(), v->data().begin(), v->data().end());
            run23({"Vec<u64>", "std::vector<u64> filter + push_back", kN23, 2001, 20, [&] { g_sink_u = jot_push().value_or(0); },
                   [&] { g_sink_u = stl_push(); },
                   [&] {
                       v->header_slice().ptr->len = 0;
                       g_sink_u = v->push_filter(std::span<const uint64_t>(), minv).value_or(0);
                   },
                   jok, true, std::format("{} pushed, Data[0..len) == std::vector exactly", want)});
        }
        // Str: UTF-8 validation + needle search over 16 KiB vs strict validator + std::string_view::find
        {
            const std::string hay = utf8_text_ref(16384, false);
            // a 12+ byte needle cut on code-point boundaries near the end (the first match is at or before it)
            size_t b0 = 15000, e0 = 15012;
            while (b0 < hay.size() && (uint8_t(hay[b0]) & 0xC0) == 0x80) ++b0;
            e0 = std::max(e0, b0 + 12);
            while (e0 < hay.size() && (uint8_t(hay[e0]) & 0xC0) == 0x80) ++e0;
            const std::string need = hay.substr(b0, e0 - b0);
            const std::string_view hv(hay), nv(need);
            auto stl_find = [&]() -> uint64_t {
                if (!utf8_valid_ref(hv) || !utf8_valid_ref(nv)) return kStrInvalid;
                const size_t p = hv.find(nv);
                return p == std::string_view::npos ? kStrNotFound : uint64_t(p);
            };
            auto jot_find = [&]() -> uint64_t {
                const auto r = JotStr::find_utf8(K, hv, nv);
                return !r ? kStrInvalid : r->has_value() ? uint64_t(**r) : kStrNotFound;
            };
            const uint64_t want = stl_find();
            const bool valid = utf8_valid_ref(hv) && utf8_valid_ref(nv);
            run23({"Str", "UTF-8 validate + string_view::find", uint64_t(hay.size()), 801, 10, [&] { g_sink_u = jot_find(); },
                   [&] { g_sink_u = stl_find(); }, [&] { g_sink_u = JotStr::find_utf8(K, std::string_view(), std::string_view()).value_or(0).value_or(0); },
                   jot_find() == want && want <= b0, valid,
                   std::format("first match at byte {} == std::string_view::find (both inputs strictly valid UTF-8)", want)});
        }
        // HashMap<u64,u64>: batch insert + batch lookup of 2048 distinct keys in a 4096-slot table vs std::unordered_map
        {
            auto m = JotHashMapU64::create(va, K, 2 * kN23);
            if (!m) return say("  phase2_3 hashmap: {}", m.error()), 2;
            std::vector<uint64_t> keys, vals(kN23), out(kN23), out2(kN23);
            std::unordered_map<uint64_t, uint64_t> um;
            um.reserve(2 * kN23);
            {
                std::unordered_map<uint64_t, int> seen;
                while (keys.size() < kN23) {
                    const uint64_t k = splitmix64();
                    if (seen.emplace(k, 0).second) keys.push_back(k);
                }
            }
            for (auto& x : vals) x = splitmix64();
            auto jot_run = [&]() -> uint64_t {
                const U64Result a = m->insert_batch(keys, vals);
                const U64Result b = m->lookup_batch(keys, out);
                return a && b ? *a + *b : 0;
            };
            auto stl_run = [&]() -> uint64_t {
                uint64_t c = 0;
                for (size_t i = 0; i < keys.size(); ++i) um[keys[i]] = vals[i], ++c;
                for (size_t i = 0; i < keys.size(); ++i) {
                    const auto f = um.find(keys[i]);
                    out2[i] = f != um.end() ? f->second : kHashMiss;
                    c += f != um.end();
                }
                return c;
            };
            const uint64_t jc = jot_run(), sc2 = stl_run();
            run23({"HashMap<u64,u64>", "std::unordered_map insert + find", kN23, 801, 10, [&] { g_sink_u = jot_run(); }, [&] { g_sink_u = stl_run(); },
                   [&] { g_sink_u = m->lookup_batch(std::span<const uint64_t>(), std::span<uint64_t>()).value_or(0); },
                   jc == 2 * kN23 && out == vals, sc2 == 2 * kN23 && out2 == vals,
                   "2048 inserts + 2048 hits, every looked-up value == std::unordered_map"});
        }
        // RingBuf<u64>: batch enqueue + batch dequeue of 2048 items (Cap 4096) vs std::deque push_back / pop_front
        {
            auto q = JotRingBufU64::create(va, K, 2 * kN23);
            if (!q) return say("  phase2_3 ringbuf: {}", q.error()), 2;
            std::vector<uint64_t> items(kN23), out(kN23), out2(kN23);
            for (auto& x : items) x = splitmix64();
            std::deque<uint64_t> dq;
            auto jot_run = [&]() -> uint64_t {
                const U64Result a = q->enqueue_batch(items);
                const U64Result b = q->dequeue_batch(out);
                return a && b ? *a + *b : 0;
            };
            auto stl_run = [&]() -> uint64_t {
                for (uint64_t x : items) dq.push_back(x);
                for (size_t i = 0; i < out2.size(); ++i) {
                    out2[i] = dq.front();
                    dq.pop_front();
                }
                return 2 * kN23;
            };
            const uint64_t jc = jot_run(), sc2 = stl_run();
            run23({"RingBuf<u64>", "std::deque push_back + pop_front", kN23, 801, 10, [&] { g_sink_u = jot_run(); }, [&] { g_sink_u = stl_run(); },
                   [&] { g_sink_u = q->enqueue_batch(std::span<const uint64_t>()).value_or(0); },
                   jc == 2 * kN23 && out == items && q->len() == 0, sc2 == 2 * kN23 && out2 == items,
                   "2048 in, 2048 out in FIFO order == std::deque (head / tail wrap across calls)"});
        }
        // Sort: in-place Shell sort of N = 2048 random u64 vs std::sort (both re-copy the unsorted input per call)
        {
            auto a = va.alloc<uint64_t>(kN23, 64, size_t(kSortMaxN) * 8);
            if (!a) return say("  phase2_3 sort: {}", a.error()), 2;
            std::vector<uint64_t> src(kN23), sv(kN23);
            for (auto& x : src) x = splitmix64();
            ArenaSlice<uint64_t> a0 = *a;
            a0.count = 0;
            auto jot_run = [&]() -> uint64_t {
                std::memcpy(a->ptr, src.data(), kN23 * 8);
                return JotSortU64::sort_in_place(K, *a).value_or(~uint64_t(0));
            };
            auto stl_run = [&]() -> uint64_t {
                std::memcpy(sv.data(), src.data(), kN23 * 8);
                std::sort(sv.begin(), sv.end());
                return sv[kN23 / 2];
            };
            const uint64_t shifts = jot_run();
            stl_run();
            const bool jok = shifts == shell_shifts_ref(src) && std::equal(sv.begin(), sv.end(), a->ptr, a->ptr + kN23);
            run23({"Sort<u64>", "std::sort (introsort)", kN23, 801, 10, [&] { g_sink_u = jot_run(); }, [&] { g_sink_u = stl_run(); },
                   [&] { g_sink_u = JotSortU64::sort_in_place(K, a0).value_or(0); }, jok, std::is_sorted(sv.begin(), sv.end()),
                   std::format("A' == std::sort exactly, {} shifts == reference Shell sort", shifts)});
        }
        // RadixSort: LSD radix sort through JotRadixSortU64 (transient Tmp / Hist scope included) vs std::sort. Every call sorts
        // the next of 16 random arrays, so that neither side is timed on one input its branch predictor has learned.
        {
            const JotRadixSortU64 radix(K);
            struct RadixCase {
                uint64_t n;
                int bits;
                const char* baseline;
            };
            for (const RadixCase& rc : {RadixCase{2048, 64, "std::sort, random 64-bit keys"}, RadixCase{2048, 32, "std::sort, random 32-bit keys"},
                                        RadixCase{16384, 64, "std::sort, random 64-bit keys"}, RadixCase{16384, 32, "std::sort, random 32-bit keys"}}) {
                const size_t n = size_t(rc.n);
                ArenaScope rs = va.enter_scope();
                auto a = va.alloc<uint64_t>(n, 64, size_t(kRadixMaxN));
                if (!a) return say("  phase2_3 radix sort: {}", a.error()), 2;
                std::vector<std::vector<uint64_t>> src(16, std::vector<uint64_t>(n));
                for (auto& v : src) {
                    for (auto& x : v) x = splitmix64() >> (64 - rc.bits);
                }
                std::vector<uint64_t> sv(n);
                ArenaSlice<uint64_t> a0 = *a;
                a0.count = 0;
                size_t ji = 0, si = 0;
                auto jot_run = [&]() -> uint64_t {
                    std::memcpy(a->ptr, src[ji++ % src.size()].data(), n * 8);
                    return radix.sort_in_place(va, *a).value_or(~uint64_t(0));
                };
                auto stl_run = [&]() -> uint64_t {
                    std::memcpy(sv.data(), src[si++ % src.size()].data(), n * 8);
                    std::sort(sv.begin(), sv.end());
                    return sv[n / 2];
                };
                bool jok = true, sok = true;
                for (const auto& v : src) {
                    const uint64_t passes = jot_run();
                    stl_run();
                    jok = jok && passes == radix_passes_ref(v) && std::equal(sv.begin(), sv.end(), a->ptr, a->ptr + n);
                    sok = sok && std::is_sorted(sv.begin(), sv.end());
                }
                run23({"RadixSort<u64>", rc.baseline, rc.n, 801, 16, [&] { g_sink_u = jot_run(); }, [&] { g_sink_u = stl_run(); },
                       [&] { g_sink_u = radix.sort_in_place(va, a0).value_or(0); }, jok, sok,
                       std::format("A' == std::sort exactly on 16 arrays, {} radix passes", rc.bits / 8)});
            }
        }
        say("   (x stl = STL median / jot median, > 1 means jot is faster; elem/cyc = container elements (Str: bytes) per core cycle;");
        say("    STL = /O2 /Oi /arch:AVX2 libstdc++ / MSVC STL containers with reserve(); jot handles allocate from one ScopedVaArena scope)");
        p23_ok &= p23_fails == 0;
    }
    checks += p23_checks;
    fails += p23_fails;
    all_ok &= p23_ok;

    // ---------------- Phase 2.4: capability-gated I/O + SupervisoryWatchdog (ffi_call_wave_supervised) ----------------
    // The three capability units: certified (JOT-CERT/6), hybrid-verified (JOT-HYBRID/8), proof-cache round trip
    // (JOT-CACHE/6 put -> zero-trust get), W^X RX-loaded with the sealed dispatch slot; positive / negative sandbox checks,
    // DeadlineExceeded / ManualCancel early exits with Win64 non-volatile register checks, the watchdog_poll overhead and
    // per-call timings.
    JArr p24_units_json, p24_checks_json, p24_bench_json;
    bool p24_ok = true;
    size_t p24_checks = 0, p24_fails = 0, p24_units_passed = 0;
    std::string p24_poll_json = "null";
    uint64_t p24_certified = 0;
    for (const auto& [P, h] : hybrid) p24_certified += P->ok() && h.verified ? 1 : 0;
    {
        auto expect24 = [&](bool cond, const std::string& what) {
            ++p24_checks;
            if (!cond) {
                ++p24_fails;
                if (p24_fails <= 12) say("    FAIL: phase2_4 {}", what);
            }
            return cond;
        };
        auto check24 = [&](std::string_view name, bool ok, const std::string& detail) {
            expect24(ok, std::format("{}: {}", name, detail));
            p24_checks_json.add(JObj().add("check", jstr(name)).add("passed", jbool(ok)).add("detail", jstr(detail)).str());
            say("   [check]  {:<40} {:<4}  {}", name, ok ? "PASS" : "FAIL", detail.substr(0, 150));
        };
        P24Unit& p_stdio = N24[0];
        P24Unit& p_fs = N24[1];
        P24Unit& p_wd = N24[2];
        const uint64_t tag = uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
        std::error_code fec;
        const std::filesystem::path tmp = std::filesystem::temp_directory_path(fec);
        say("");
        say("== phase2_4  capability-gated I/O + SupervisoryWatchdog ({} + {}, ffi_call_wave_supervised, W^X sealed dispatch slot)", kCertSchema,
            kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' ')));
        say("  [certified] {}/{} units certified ({}) + 3-tier hybrid VERIFIED ({})", p24_certified, hybrid.size(), kCertSchema,
            kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' ')));
        expect24(p24_certified == hybrid.size(), std::format("{}/{} units certified", p24_certified, hybrid.size()));
        // ---- (1) the three units: certificate, hybrid, proof-cache round trip, RX load ------------------------------------
        const std::filesystem::path cache_dir = tmp / std::format("jot_p24_cache_{:x}", tag);
        for (P24Unit& q : N24) {
            const Pipeline& P = q.P;
            const HybridVerifyReport& h = hybrid.at(&P);
            CacheOptions co;
            co.dir = cache_dir;
            co.max_bytes = uint64_t(64) << 20;
            const auto c0 = std::chrono::steady_clock::now();
            const HybridRun put = run_hybrid(P, co);
            const auto c1 = std::chrono::steady_clock::now();
            const HybridRun get = run_hybrid(P, co);
            const auto c2 = std::chrono::steady_clock::now();
            const double put_us = std::chrono::duration<double, std::micro>(c1 - c0).count();
            const double get_us = std::chrono::duration<double, std::micro>(c2 - c1).count();
            const bool cache_ok = put.cache_enabled && !put.hit && put.stored && put.rep.verified && get.hit && get.rep.verified &&
                                  get.rep.tier1.obligations == put.rep.tier1.obligations && get.rep.tier3.obligations == put.rep.tier3.obligations;
            const VerificationCertificate& ct = P.cert;
            const bool passed = P.ok() && h.verified && cache_ok && q.u.loaded() && ct.granted_caps == P.irc.contract.granted_caps;
            p24_units_passed += passed ? 1 : 0;
            p24_ok &= passed;
            expect24(passed, std::format("{}: TCB {} / hybrid {} / cache round trip {} / RX {}", q.key, P.ok() ? "ok" : "REJECTED", h.verdict(),
                                         cache_ok ? "ok" : "FAILED", q.u.loaded() ? "loaded" : "NOT LOADED"));
            say("  [unit]    {:<24} TCB VERIFIED  hybrid {}  t1/t2/t3 {:>9.1f} / {:>8.1f} / {:>8.1f} us  cache {} put {:.0f} us -> {} get {:.0f} us  "
                "RX {}  caps {} (used {}){}",
                q.key, h.verdict(), h.tier1.elapsed_us, h.tier2.elapsed_us, h.tier3.elapsed_us, put.hit ? "HIT" : "MISS", put_us, get.hit ? "HIT" : "MISS",
                get_us, q.u.loaded() ? "loaded" : "FAILED", cap_mask_text(ct.granted_caps), cap_mask_text(ct.used_caps),
                ct.uses_cap_gate ? std::format(", gate 0x{:04x} slot 0x{:04x}", ct.cap_gate_offset, ct.cap_slot_offset) : std::string(", no gate"));
            p24_units_json.add(JObj()
                                   .add("unit", jstr(q.key))
                                   .add("file", jstr(P.path))
                                   .add("role", jstr(q.role))
                                   .add("abi", jstr(abi::abi_name(P.kernel.abi)))
                                   .add("code_size", jnum(ct.code_size))
                                   .add("inst_count", jnum(ct.inst_count))
                                   .add("sha256_code", jstr(to_hex(ct.sha256_code)))
                                   .add("cert_schema", jstr(kCertSchema))
                                   .add("cert_digest", jstr(to_hex(ct.cert_digest)))
                                   .add("ir_merkle_root", jstr(to_hex(P.merkle)))
                                   .add("granted_caps", jstr(cap_mask_text(ct.granted_caps)))
                                   .add("used_caps", jstr(cap_mask_text(ct.used_caps)))
                                   .add("uses_watchdog", jbool(ct.uses_watchdog))
                                   .add("uses_cap_gate", jbool(ct.uses_cap_gate))
                                   .add("cap_gate_offset", ct.uses_cap_gate ? jnum(uint64_t(ct.cap_gate_offset)) : std::string("null"))
                                   .add("cap_slot_offset", ct.uses_cap_gate ? jnum(uint64_t(ct.cap_slot_offset)) : std::string("null"))
                                   .add("call_graph_max_stack", jnum(uint64_t(ct.call_graph_max_stack)))
                                   .add("tcb_verdict", jstr(P.ok() ? "VERIFIED" : "REJECTED"))
                                   .add("hybrid_verdict", jstr(h.verdict()))
                                   .add("hybrid", hybrid_brief_json(h))
                                   .add("cache", JObj()
                                                     .add("schema", jstr("JOT-CACHE/6"))
                                                     .add("first", jstr(put.hit ? "HIT" : "MISS"))
                                                     .add("stored", jbool(put.stored))
                                                     .add("second", jstr(get.hit ? "HIT" : "MISS"))
                                                     .add("entry_bytes", jnum(get.entry_bytes))
                                                     .add("put_us", jnum(put_us))
                                                     .add("get_us", jnum(get_us))
                                                     .add("round_trip", jbool(cache_ok))
                                                     .str())
                                   .add("rx_loaded", jbool(q.u.loaded()))
                                   .add("rx_load_us", jnum(q.load_us))
                                   .add("passed", jbool(passed))
                                   .str());
        }
        std::filesystem::remove_all(cache_dir, fec);
        auto nvp = NvProbe::make();
        if (!nvp) return say("  phase2_4: {}", nvp.error()), 2;
        const NvProbe& probe = *nvp;
        const IrContract& c_stdio = p_stdio.P.irc.contract;
        const IrContract& c_fs = p_fs.P.irc.contract;
        const IrContract& c_wd = p_wd.P.irc.contract;
        // ---- (2) stdio capture: Out[0..8] = le64(bits(sum)), Out[8..16] = ASCII tag "JOTCLK24", result = t1 - t0, stdout == Out[0..16] ----
        constexpr size_t kSn = 4096;
        std::vector<double> sA(kSn);
        for (size_t i = 0; i < kSn; ++i) sA[i] = 0.25 * double(i % 97) + 1.0 / double(i + 1);
        double sref = 0.0;
        for (double v : sA) sref += v;
        alignas(64) std::array<uint8_t, 32> sOut{};
        auto stdio_args = [&](size_t n) {
            return std::vector<GenericArg>{GenericArg::u64(n), GenericArg::region(sA.data(), n, 8), GenericArg::region_bytes(sOut.data(), 1, 32, true, 8)};
        };
        CapPolicy pol_stdio;
        pol_stdio.allowed_caps = kCapStdio | kCapClock;
        pol_stdio.capture_stdio = true;
        {
            sOut.fill(0);
            const auto a = stdio_args(kSn);
            auto r = ffi_call_wave_supervised(p_stdio.u, c_stdio, a, pol_stdio);
            const std::span<const uint8_t> o(sOut);
            const bool ok = r && r->value.gpr_bits != UINT64_MAX && r->io.stdout_captured.size() == 16 &&
                            std::memcmp(r->io.stdout_captured.data(), sOut.data(), 16) == 0 && le64_at(o, 0) == std::bit_cast<uint64_t>(sref) &&
                            std::memcmp(sOut.data() + 8, "JOTCLK24", 8) == 0 && r->io.io_ops == 3 && r->io.io_bytes == 16 && r->io.last_error.empty() &&
                            !r->watchdog.tripped;
            check24("stdio capture (stdio + clock)", ok,
                    r ? std::format("result dt={} ns, stdout {} B == Out[0..16] ({}), sum bits {:016x} {} reference, io_ops={} io_bytes={}", r->value.gpr_bits,
                                    r->io.stdout_captured.size(), bytes_hex(r->io.stdout_captured, 16), le64_at(o, 0),
                                    le64_at(o, 0) == std::bit_cast<uint64_t>(sref) ? "==" : "!=", r->io.io_ops, r->io.io_bytes)
                      : r.error());
        }
        // ---- (3) sandboxed fs_read: FNV-1a of a file inside --sandbox, `../` traversal, missing policy cap, byte quota ----
        const std::filesystem::path sandbox = tmp / std::format("jot_p24_sandbox_{:x}", tag);
        std::filesystem::create_directories(sandbox, fec);
        std::vector<uint8_t> fdata(1500);
        for (size_t i = 0; i < fdata.size(); ++i) fdata[i] = uint8_t((i * 131 + 17) ^ (i >> 3));
        {
            std::ofstream f(sandbox / "data.bin", std::ios::binary);
            f.write(reinterpret_cast<const char*>(fdata.data()), std::streamsize(fdata.size()));
        }
        {
            std::ofstream f(tmp / std::format("jot_p24_secret_{:x}.bin", tag), std::ios::binary);
            f << "secret";
        }
        const uint64_t fnv_ref = fnv1a64(fdata);
        constexpr size_t kCap = 4096;
        std::vector<uint8_t> fBuf(kCap);
        alignas(64) std::array<uint8_t, 16> fOut{};
        std::string fpath;
        auto fs_args = [&](const std::string& path, size_t cap) {
            fpath = path;
            return std::vector<GenericArg>{GenericArg::u64(fpath.size()), GenericArg::region_bytes(fpath.data(), 1, fpath.size(), false, 1),
                                           GenericArg::u64(cap), GenericArg::region_bytes(fBuf.data(), 1, cap, true, 1),
                                           GenericArg::region_bytes(fOut.data(), 1, 16, true, 8)};
        };
        CapPolicy pol_fs;
        pol_fs.allowed_caps = kCapFsRead | kCapStdio;
        pol_fs.fs_sandbox_root = sandbox;
        pol_fs.capture_stdio = true;
        {
            fOut.fill(0);
            const auto a = fs_args("data.bin", kCap);
            auto r = ffi_call_wave_supervised(p_fs.u, c_fs, a, pol_fs);
            const bool ok = r && r->value.gpr_bits == fnv_ref && le64_at(fOut, 0) == fnv_ref && r->io.stdout_captured.size() == 8 &&
                            std::memcmp(r->io.stdout_captured.data(), fOut.data(), 8) == 0 && r->io.io_ops == 2 &&
                            r->io.io_bytes == fdata.size() + 8 && r->io.last_error.empty() && std::equal(fdata.begin(), fdata.end(), fBuf.begin());
            check24("sandboxed fs_read (--sandbox)", ok,
                    r ? std::format("FNV-1a {:016x} {} reference {:016x} over {} B read inside the sandbox, stdout {} B == Out[0..8], io_ops={} io_bytes={}",
                                    r->value.gpr_bits, r->value.gpr_bits == fnv_ref ? "==" : "!=", fnv_ref, fdata.size(), r->io.stdout_captured.size(),
                                    r->io.io_ops, r->io.io_bytes)
                      : r.error());
        }
        {
            fOut.fill(0xEE);
            const auto a = fs_args(std::format("../jot_p24_secret_{:x}.bin", tag), kCap);
            auto r = ffi_call_wave_supervised(p_fs.u, c_fs, a, pol_fs);
            const bool ok = r && r->value.gpr_bits == UINT64_MAX && r->io.last_error == "cap.sandbox_denied" && r->io.stdout_captured.empty() &&
                            fOut[0] == 0xEE;
            check24("`../` traversal rejected", ok,
                    r ? std::format("result {} (u64_max), last_error={}, stdout {} B, Out untouched", r->value.gpr_bits == UINT64_MAX ? "u64_max" : "VALUE",
                                    r->io.last_error, r->io.stdout_captured.size())
                      : r.error());
        }
        {
            CapPolicy pol = pol_fs;
            pol.allowed_caps = kCapStdio;  // fs_read missing
            const auto a = fs_args("data.bin", kCap);
            auto r = ffi_call_wave_supervised(p_fs.u, c_fs, a, pol);
            const bool ok = !r && r.error().find("cap.policy_denied") != std::string::npos;
            check24("missing policy cap rejected", ok, r ? std::string("ACCEPTED") : r.error());
        }
        {
            CapPolicy pol = pol_fs;
            pol.max_io_bytes = 64;  // fs_read out_cap 4096 > the byte quota
            const auto a = fs_args("data.bin", kCap);
            auto r = ffi_call_wave_supervised(p_fs.u, c_fs, a, pol);
            const bool ok = r && r->value.gpr_bits == UINT64_MAX && r->io.last_error == "cap.quota_exceeded" && r->watchdog.tripped &&
                            r->watchdog.reason == WatchdogReason::QuotaExceeded && r->io.stdout_captured.empty();
            check24("byte quota rejected (max_io_bytes=64)", ok,
                    r ? std::format("result {}, last_error={}, watchdog {} ({})", r->value.gpr_bits == UINT64_MAX ? "u64_max" : "VALUE", r->io.last_error,
                                    r->watchdog.tripped ? "tripped" : "not tripped", watchdog_reason_name(r->watchdog.reason))
                      : r.error());
        }
        // ---- (4) SupervisoryWatchdog early exits: 20 ms DeadlineExceeded, cross-thread ManualCancel (+ Win64 non-volatiles) ----
        constexpr size_t kWn = 64;
        std::vector<double> wIn(kWn), wOut(kWn);
        for (size_t i = 0; i < kWn; ++i) wIn[i] = 2.0 + double(i);
        auto wd_args = [&](size_t n, uint64_t max_iter, double eps) {
            return std::vector<GenericArg>{GenericArg::u64(n), GenericArg::region(wIn.data(), n, 8), GenericArg::region_mut(wOut.data(), n, 8),
                                           GenericArg::u64(max_iter), GenericArg::f64(eps)};
        };
        CapPolicy pol_wd;
        pol_wd.allowed_caps = kCapWatchdog;
        auto newton_ok = [&](size_t i) { return std::abs(wOut[i] * wOut[i] - wIn[i]) <= 1e-9 * wIn[i]; };
        {
            std::fill(wOut.begin(), wOut.end(), 0.0);
            const auto a = wd_args(kWn, UINT64_MAX, -1.0);  // never converges: only the watchdog ends the run
            WatchdogConfig wc;
            wc.deadline_ms = 20;
            auto r = ffi_call_wave_supervised(p_wd.u, c_wd, a, pol_wd, wc);
            const bool ok = r && r->watchdog.tripped && r->watchdog.reason == WatchdogReason::DeadlineExceeded && r->watchdog.elapsed_us >= 20000 &&
                            r->watchdog.elapsed_us < 20000 + 250000 && r->value.gpr_bits > 0 && newton_ok(0) && wOut[kWn - 1] == 0.0;
            check24("DeadlineExceeded (20 ms)", ok,
                    r ? std::format("tripped {} after {} us (deadline 20000 us, overshoot {} us), {} Newton steps, Out[0]^2 == In[0], element {} not started",
                                    watchdog_reason_name(r->watchdog.reason), r->watchdog.elapsed_us,
                                    int64_t(r->watchdog.elapsed_us) - 20000, r->value.gpr_bits, kWn - 1)
                      : r.error());
            std::fill(wOut.begin(), wOut.end(), 0.0);
            WatchdogConfig wc2;
            wc2.deadline_ms = 20;
            SupervisoryWatchdog wd(wc2);
            auto n = nv_supervised_call(probe, p_wd.u, c_wd, a, pol_wd, wd, 1);
            const bool nok = n && n->clobbered.empty() && n->wd.reason == WatchdogReason::DeadlineExceeded && n->rax > 0 && newton_ok(0);
            check24("DeadlineExceeded: Win64 non-volatiles", nok,
                    n ? std::format("rbx rbp rsi rdi r12..r15 xmm6..xmm15 {} after the early exit ({} us, {})",
                                    n->clobbered.empty() ? "intact" : "CLOBBERED: " + n->clobbered, n->wd.elapsed_us, watchdog_reason_name(n->wd.reason))
                      : n.error());
        }
        {
            std::fill(wOut.begin(), wOut.end(), 0.0);
            const auto a = wd_args(kWn, UINT64_MAX, -1.0);
            SupervisoryWatchdog wd;
            std::thread canceller([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                wd.cancel();
            });
            auto r = ffi_call_wave_supervised(p_wd.u, c_wd, a, pol_wd, wd);
            canceller.join();
            const bool ok = r && r->watchdog.tripped && r->watchdog.reason == WatchdogReason::ManualCancel && r->value.gpr_bits > 0 && newton_ok(0) &&
                            wOut[kWn - 1] == 0.0;
            check24("ManualCancel (cross-thread)", ok,
                    r ? std::format("cancel() from another thread after 5 ms: tripped {} after {} us, {} Newton steps", watchdog_reason_name(r->watchdog.reason),
                                    r->watchdog.elapsed_us, r->value.gpr_bits)
                      : r.error());
            std::fill(wOut.begin(), wOut.end(), 0.0);
            SupervisoryWatchdog wd2;
            std::thread canceller2([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                wd2.cancel();
            });
            auto n = nv_supervised_call(probe, p_wd.u, c_wd, a, pol_wd, wd2, 2);
            canceller2.join();
            const bool nok = n && n->clobbered.empty() && n->wd.reason == WatchdogReason::ManualCancel && n->rax > 0;
            check24("ManualCancel: Win64 non-volatiles", nok,
                    n ? std::format("rbx rbp rsi rdi r12..r15 xmm6..xmm15 {} after the cancelled run ({} us)",
                                    n->clobbered.empty() ? "intact" : "CLOBBERED: " + n->clobbered, n->wd.elapsed_us)
                      : n.error());
        }
        {
            // capability calls through the gate and the host dispatcher keep every Win64 non-volatile register too
            sOut.fill(0);
            const auto a = stdio_args(kSn);
            SupervisoryWatchdog wd;
            auto n = nv_supervised_call(probe, p_stdio.u, c_stdio, a, pol_stdio, wd, 3);
            const bool sok = n && n->clobbered.empty() && n->rax != UINT64_MAX && le64_at(sOut, 0) == std::bit_cast<uint64_t>(sref) && n->io.io_ops == 3;
            fOut.fill(0);
            const auto b = fs_args("data.bin", kCap);
            SupervisoryWatchdog wd2;
            auto m = nv_supervised_call(probe, p_fs.u, c_fs, b, pol_fs, wd2, 4);
            const bool fok = m && m->clobbered.empty() && m->rax == fnv_ref && m->io.io_ops == 2;
            check24("gate calls: Win64 non-volatiles", sok && fok,
                    std::format("cap_stdio_clock_report {} (3 gate calls), cap_fs_checksum {} (2 gate calls, FNV {})",
                                n ? (n->clobbered.empty() ? std::string("intact") : "CLOBBERED: " + n->clobbered) : n.error(),
                                m ? (m->clobbered.empty() ? std::string("intact") : "CLOBBERED: " + m->clobbered) : m.error(),
                                m && m->rax == fnv_ref ? "==" : "!="));
        }
        // ---- (5) watchdog_poll overhead: the same Newton unit with every cap.watchdog_poll() replaced by const.bool(false) ----
        const auto reading = thermal.sample();
        const double core_per_tsc = reading.core_ghz / timer.tsc_ghz();
        {
            std::string src;
            {
                std::ifstream f(p_wd.P.path, std::ios::binary);
                src.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            }
            auto replace_all = [](std::string s, std::string_view from, std::string_view to) {
                for (size_t p = s.find(from); p != std::string::npos; p = s.find(from, p + to.size())) s.replace(p, from.size(), to);
                return s;
            };
            src = replace_all(replace_all(std::move(src), "@cap.grant(watchdog)", "@cap.grant(none)"), "cap.watchdog_poll()", "const.bool(false)");
            const std::filesystem::path np = tmp / std::format("jot_p24_nopoll_{:x}.jots", tag);
            {
                std::ofstream f(np, std::ios::binary);
                f << src;
            }
            auto nopoll = run_pipeline(np);
            std::filesystem::remove(np, fec);
            std::optional<ExecutableUnit> nu;
            if (nopoll && nopoll->ok()) {
                if (auto l = load_verified(*nopoll)) nu.emplace(std::move(*l));
            }
            if (expect24(nu.has_value(), "no-poll Newton variant certified and loaded")) {
                constexpr size_t kPn = 64;
                constexpr uint64_t kIters = 1024;
                std::vector<double> o1(kPn), o2(kPn);
                const std::vector<GenericArg> a1{GenericArg::u64(kPn), GenericArg::region(wIn.data(), kPn, 8), GenericArg::region_mut(o1.data(), kPn, 8),
                                                 GenericArg::u64(kIters), GenericArg::f64(-1.0)};
                const std::vector<GenericArg> a2{GenericArg::u64(kPn), GenericArg::region(wIn.data(), kPn, 8), GenericArg::region_mut(o2.data(), kPn, 8),
                                                 GenericArg::u64(kIters), GenericArg::f64(-1.0)};
                CapPolicy pol0;
                auto r1 = ffi_call_wave_supervised(p_wd.u, c_wd, a1, pol_wd);
                auto r2 = ffi_call_wave_supervised(*nu, nopoll->irc.contract, a2, pol0);
                const bool same = r1 && r2 && r1->value.gpr_bits == kPn * kIters && r2->value.gpr_bits == kPn * kIters &&
                                  std::memcmp(o1.data(), o2.data(), kPn * 8) == 0 && !r1->watchdog.tripped;
                expect24(same, "poll / no-poll Newton variants agree bit-exactly (result N * max_iter, Out bytes)");
                const std::vector<std::function<void()>> fns{
                    [&] { g_sink_u = ffi_call_wave_supervised(p_wd.u, c_wd, a1, pol_wd).value_or(SupervisedResult{}).value.gpr_bits; },
                    [&] { g_sink_u = ffi_call_wave_supervised(*nu, nopoll->irc.contract, a2, pol0).value_or(SupervisedResult{}).value.gpr_bits; }};
                const auto st = timer.measure_interleaved(fns, 101, 5);
                const double poll_ns = std::max(st[0].median, 1.0) / timer.tsc_ghz(), nopoll_ns = std::max(st[1].median, 1.0) / timer.tsc_ghz();
                const double polls = double(kPn * kIters + kPn + 1);
                const double per_poll = (poll_ns - nopoll_ns) / polls;
                const double per_iter = poll_ns / double(kPn * kIters);
                say("   [poll]   watchdog_poll overhead: {:.4f} ns/poll ({:+.3f}%), {:.3f} ns per Newton step with polls vs {:.3f} ns without "
                    "({} polls / call, {:.3f} core cycles per poll)",
                    per_poll, 100.0 * (poll_ns - nopoll_ns) / nopoll_ns, per_iter, nopoll_ns / double(kPn * kIters), uint64_t(polls),
                    per_poll * timer.tsc_ghz() * core_per_tsc);
                p24_poll_json = JObj()
                                    .add("method", jstr("watchdog_converge_f64 vs the same unit with cap.watchdog_poll() -> const.bool(false) (TCB-certified, "
                                                        "@cap.grant(none)); N = 64, max_iter = 1024, eps = -1 (every element runs max_iter steps); "
                                                        "block-interleaved medians"))
                                    .add("polls_per_call", jnum(uint64_t(polls)))
                                    .add("with_polls_ns", jnum(poll_ns))
                                    .add("without_polls_ns", jnum(nopoll_ns))
                                    .add("overhead_ns_per_poll", jnum(per_poll))
                                    .add("overhead_ns_per_iter", jnum(per_poll))
                                    .add("overhead_cycles_per_poll", jnum(per_poll * timer.tsc_ghz() * core_per_tsc))
                                    .add("overhead_percent", jnum(100.0 * (poll_ns - nopoll_ns) / nopoll_ns))
                                    .add("ns_per_newton_step_with_polls", jnum(per_iter))
                                    .add("ns_per_newton_step_without_polls", jnum(nopoll_ns / double(kPn * kIters)))
                                    .add("bit_exact", jbool(same))
                                    .str();
            }
        }
        // ---- (6) per-call timings of the three units (every call through ffi_call_wave_supervised) ----------------------
        {
            constexpr size_t kWt = 256;
            std::vector<double> tIn(kWt), tOut(kWt);
            for (size_t i = 0; i < kWt; ++i) tIn[i] = 1.0 + 0.75 * double(i);
            const std::vector<GenericArg> aw{GenericArg::u64(kWt), GenericArg::region(tIn.data(), kWt, 8), GenericArg::region_mut(tOut.data(), kWt, 8),
                                             GenericArg::u64(64), GenericArg::f64(1e-12)};
            const auto as = stdio_args(kSn);
            const auto af = fs_args("data.bin", kCap);
            auto rs = ffi_call_wave_supervised(p_stdio.u, c_stdio, as, pol_stdio);
            auto rf = ffi_call_wave_supervised(p_fs.u, c_fs, af, pol_fs);
            auto rw = ffi_call_wave_supervised(p_wd.u, c_wd, aw, pol_wd);
            bool conv = rw.has_value();
            for (size_t i = 0; conv && i < kWt; ++i) conv = std::abs(tOut[i] * tOut[i] - tIn[i]) <= 1e-9 * tIn[i];
            const bool ok_s = rs && rs->value.gpr_bits != UINT64_MAX && le64_at(sOut, 0) == std::bit_cast<uint64_t>(sref);
            const bool ok_f = rf && rf->value.gpr_bits == fnv_ref;
            const bool ok_w = conv && !rw->watchdog.tripped && rw->value.gpr_bits < kWt * 64;
            const std::vector<std::function<void()>> fns{
                [&] { g_sink_u = ffi_call_wave_supervised(p_stdio.u, c_stdio, as, pol_stdio).value_or(SupervisedResult{}).value.gpr_bits; },
                [&] { g_sink_u = ffi_call_wave_supervised(p_fs.u, c_fs, af, pol_fs).value_or(SupervisedResult{}).value.gpr_bits; },
                [&] { g_sink_u = ffi_call_wave_supervised(p_wd.u, c_wd, aw, pol_wd).value_or(SupervisedResult{}).value.gpr_bits; }};
            const auto st = timer.measure_interleaved(fns, 201, 10);
            struct T {
                const char* unit;
                const char* work;
                double units;
                bool ok;
                std::string check;
            };
            const T rows[] = {
                {"cap_stdio_clock_report", "f64 elements summed (+2 clock, 1 stdio gate call)", double(kSn), ok_s, "Out[0..8] == le64(bits(sum)), Out[8..16] == ASCII JOTCLK24, stdout 16 B"},
                {"cap_fs_checksum", "file bytes hashed (fs_read + stdio gate calls)", double(fdata.size()), ok_f, "result == FNV-1a(file)"},
                {"watchdog_converge_f64", "elements converged (polled Newton)", double(kWt), ok_w,
                 std::format("{} Newton steps, every Out[i]^2 == In[i]", rw ? rw->value.gpr_bits : 0)},
            };
            say("   {:<24} {:<52} {:>12} {:>12} {:>10}  {}", "unit", "work / call", "ns / call", "ns / unit", "unit/cyc", "check");
            for (size_t i = 0; i < std::size(rows); ++i) {
                const double ns = std::max(st[i].median, 1.0) / timer.tsc_ghz();
                const double cyc = st[i].median * core_per_tsc;
                expect24(rows[i].ok, std::format("{} timing correctness: {}", rows[i].unit, rows[i].check));
                say("   {:<24} {:<52} {:>12.1f} {:>12.3f} {:>10.4f}  {}", rows[i].unit, rows[i].work, ns, ns / rows[i].units,
                    rows[i].units / std::max(cyc, 1.0), rows[i].ok ? rows[i].check : "FAIL " + rows[i].check);
                p24_bench_json.add(JObj()
                                       .add("unit", jstr(rows[i].unit))
                                       .add("work", jstr(rows[i].work))
                                       .add("work_units", jnum(rows[i].units))
                                       .add("samples", jnum(uint64_t(st[i].samples)))
                                       .add("migrated", jnum(uint64_t(st[i].migrated)))
                                       .add("ns_per_call", jnum(ns))
                                       .add("p10_ns", jnum(std::max(st[i].p10, 1.0) / timer.tsc_ghz()))
                                       .add("p90_ns", jnum(std::max(st[i].p90, 1.0) / timer.tsc_ghz()))
                                       .add("ns_per_unit", jnum(ns / rows[i].units))
                                       .add("units_per_core_cycle", jnum(rows[i].units / std::max(cyc, 1.0)))
                                       .add("check", jstr(rows[i].check))
                                       .add("passed", jbool(rows[i].ok))
                                       .str());
            }
            say("   (every call: ffi_call_wave_supervised gate checks + CapContext + SupervisoryWatchdog (no deadline thread) + the RX unit;");
            say("    cap_fs_checksum includes the sandboxed path resolution and the host file read in jot_cap_dispatch)");
        }
        std::filesystem::remove_all(sandbox, fec);
        std::filesystem::remove(tmp / std::format("jot_p24_secret_{:x}.bin", tag), fec);
        p24_ok &= p24_fails == 0 && p24_units_passed == std::size(N24);
        say("  [phase2_4] {} units passed, {} checks, {} failed", p24_units_passed, p24_checks, p24_fails);
    }
    checks += p24_checks;
    fails += p24_fails;
    all_ok &= p24_ok;

    // ---------------- Phase 2: ARM64 NEON cross-ISA (compile -> ARM64 TCB -> emulator) ----------------
    JArr arm_json;
    size_t arm_verified = 0;
    const std::pair<const char*, const Pipeline*> kArmUnits[] = {
        {"axpy_f32", &wax.P}, {"axpy_f32_aot", &aot}, {"clamp_sum_f32", &wcs.P}, {"wave_dot_f32", &wdot.P}, {"dot_f32", &dot}, {"spmv_csr_f32", &wsp.P},
    };
    {
        say("");
        say("== arm64_cross_isa  same L0/L1/L2 IR -> {} (ARM64 Minimal TCB + AArch64 emulator, edge sizes N in {{0..65}})", kArm64Target);
        for (const auto& [key, P] : kArmUnits) {
            const auto t0 = std::chrono::steady_clock::now();
            auto r = validate_arm64_unit(P->ir);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            JObj o;
            o.add("unit", jstr(key)).add("target", jstr(kArm64Target));
            if (!r) {
                say("   {:<14} ERROR {}", key, r.error());
                o.add("error", jstr(r.error())).add("passed", jbool(false));
                arm_json.add(o.str());
                continue;
            }
            double worst = 0;
            for (const Arm64ValidationCase& c : r->cases) worst = std::max(worst, c.max_ratio);
            const bool passed = r->all_ok && r->tcb_verified && r->callee_saved_ok && !r->cases.empty() && r->passed() == r->cases.size();
            arm_verified += passed ? 1 : 0;
            say("   {:<14} {:<28} code={:>4} B insts={:>3}  TCB {}  emu {}/{}  max err/bound {:.2e}  callees {}  cert {}..  ({:.1f} ms)",
                key, r->lowering, r->code_bytes, r->inst_count, r->tcb_verified ? "VERIFIED" : "REJECTED", r->passed(), r->cases.size(), worst,
                r->callee_saved_ok ? "intact" : "CLOBBERED", r->cert_digest_hex.substr(0, 16), ms);
            if (!passed) {
                for (const auto& d : r->tcb_diagnostics) say("    ! {:<26} {:<14} {}", d.code, d.where, d.message);
                for (const auto& c : r->cases) {
                    if (!c.ok) say("    ! N={} {}", c.n, c.detail);
                }
            }
            o.add("lowering", jstr(r->lowering))
                .add("code_bytes", jnum(uint64_t(r->code_bytes)))
                .add("inst_count", jnum(uint64_t(r->inst_count)))
                .add("tcb_verified", jbool(r->tcb_verified))
                .add("emu_cases_passed", jnum(uint64_t(r->passed())))
                .add("emu_cases_total", jnum(uint64_t(r->cases.size())))
                .add("max_err_over_bound", jnum(worst))
                .add("callees_intact", jbool(r->callee_saved_ok))
                .add("cert_digest", jstr(r->cert_digest_hex))
                .add("validate_ms", jnum(ms))
                .add("passed", jbool(passed));
            arm_json.add(o.str());
        }
    }
    all_ok &= arm_verified == std::size(kArmUnits);

    // ---------------- Phase 2.5: standalone AOT live load (zero external linker) + 20-unit ARM64 cross-ISA parity ----------------
    JObj p25_json, radix_json;
    bool p25_ok = true;
    {
        namespace fs = std::filesystem;
        say("");
        say("== phase2_5  standalone AOT (jot::aot, zero external assembler / linker) + generic @wave -> {} cross-ISA parity", kArm64Target);
        const StdlibUnit& sort_su = stdk->unit(StdlibId::Sort);
        const Pipeline& sort_p = N23[size_t(StdlibId::Sort)].P;
        const StdlibUnit& radix_su = stdk->radix_sort;
        const Pipeline& radix_p = N23R.P;
        auto hybrid_of = [&](const Pipeline& P) -> const HybridVerifyReport& { return &P == &radix_p ? radix_hybrid : hybrid.at(&P); };
        // ---- (1) live native .dll / .so: emit -> write -> LoadLibraryW / dlopen -> call jot_<unit> -> unload -> delete ----
        struct AotCase {
            const char* key;
            const Pipeline* P;
            std::function<std::string(void*, size_t&)> run;
        };
        auto rnd_f64 = [] { return double(uniform_pm1()) + double(uniform_pm1()) * 0x1.0p-24; };
        const AotCase cases[] = {
            {"dot_f64", &p_dot64.P,
             [&](void* f, size_t& runs) -> std::string {
                 const auto fn = native_fn<double (*)(uint64_t, const double*, const double*)>(f);
                 for (uint64_t n : {0ull, 1ull, 2ull, 3ull, 7ull, 8ull, 15ull, 16ull, 17ull, 33ull, 64ull, 100ull, 1000ull}) {
                     AlignedBuf A(n * 8 + 8), B(n * 8 + 8);
                     for (uint64_t i = 0; i < n; ++i) A.as<double>()[i] = rnd_f64(), B.as<double>()[i] = rnd_f64();
                     const double got = fn(n, A.as<double>(), B.as<double>());
                     const GenericArg ga[] = {GenericArg::u64(n), GenericArg::region(A.as<const double>(), n, 64), GenericArg::region(B.as<const double>(), n, 64)};
                     auto gate = ffi_call_wave_generic(p_dot64.u, p_dot64.P.irc.contract, ga);
                     if (!gate) return std::format("N = {}: gated in-process call failed: {}", n, gate.error());
                     if (std::bit_cast<uint64_t>(got) != gate->xmm0_bits) return std::format("N = {}: AOT {} != gated in-process unit", n, got);
                     const ExactF64 e = exact_dot_f64(n, A.as<double>(), B.as<double>());
                     if (!within_f64(got, e.hi, e.lo, gamma64(double((n + 15) / 16 + 8)) * e.abs_sum)) return std::format("N = {}: outside the gamma_f64 bound", n);
                     ++runs;
                 }
                 return {};
             }},
            {"vec3_scale_aos", &p_vec3.P,
             [&](void* f, size_t& runs) -> std::string {
                 const auto fn = native_fn<float (*)(uint64_t, HostVec3*, float, float, float, float)>(f);
                 for (uint64_t n : {0ull, 1ull, 2ull, 3ull, 7ull, 8ull, 9ull, 16ull, 17ull, 33ull, 100ull, 1000ull}) {
                     AlignedBuf V1(n * 12 + 12), V2(n * 12 + 12), V3(n * 12 + 12);
                     for (uint64_t i = 0; i < 3 * n; ++i) V1.as<float>()[i] = uniform_pm1();
                     std::memcpy(V2.p, V1.p, n * 12);
                     std::memcpy(V3.p, V1.p, n * 12);
                     const float s = 1.5f, ax = 0.5f, ay = -0.25f, az = 2.0f;
                     const float got = fn(n, V1.as<HostVec3>(), s, ax, ay, az);
                     const GenericArg ga[] = {GenericArg::u64(n), GenericArg::region_bytes(V2.p, sizeof(HostVec3), n, true, 64), GenericArg::f32(s),
                                              GenericArg::f32(ax), GenericArg::f32(ay), GenericArg::f32(az)};
                     auto gate = ffi_call_wave_generic(p_vec3.u, p_vec3.P.irc.contract, ga);
                     if (!gate) return std::format("N = {}: gated in-process call failed: {}", n, gate.error());
                     const float want = msvc_vec3_scale_aos(n, V3.as<HostVec3>(), s, ax, ay, az);
                     if (fbits(got) != uint32_t(gate->xmm0_bits) || fbits(got) != fbits(want)) return std::format("N = {}: result {} / gate / C++ {} differ", n, got, want);
                     if (std::memcmp(V1.p, V2.p, n * 12) != 0 || std::memcmp(V1.p, V3.p, n * 12) != 0) return std::format("N = {}: scaled Vec3 array differs", n);
                     ++runs;
                 }
                 return {};
             }},
            {"eval_bytecode_switch", &p_sw.P,
             [&](void* f, size_t& runs) -> std::string {
                 const auto fn = native_fn<int64_t (*)(uint64_t, const HostByteOp*, int64_t)>(f);
                 for (uint64_t n : {0ull, 1ull, 2ull, 3ull, 5ull, 8ull, 17ull, 64ull, 100ull, 1000ull}) {
                     AlignedBuf O(n * 16 + 16);
                     for (uint64_t i = 0; i < n; ++i) {
                         HostByteOp& op = O.as<HostByteOp>()[i];
                         op.op = uint32_t(splitmix64() % 7);
                         const uint64_t k = splitmix64() % 6;
                         op.arg = k == 0 ? 0 : k == 1 ? -1 : k == 2 ? std::numeric_limits<int64_t>::min() : k == 3 ? int64_t(splitmix64() % 17) - 8 : int64_t(splitmix64());
                     }
                     const int64_t seed = splitmix64() % 3 == 0 ? std::numeric_limits<int64_t>::min() : int64_t(splitmix64());
                     const int64_t got = fn(n, O.as<HostByteOp>(), seed);
                     const GenericArg ga[] = {GenericArg::u64(n), GenericArg::region_bytes(O.p, sizeof(HostByteOp), n, false, 64), GenericArg::i64(seed)};
                     auto gate = ffi_call_wave_generic(p_sw.u, p_sw.P.irc.contract, ga);
                     if (!gate) return std::format("N = {}: gated in-process call failed: {}", n, gate.error());
                     const int64_t want = msvc_eval_bytecode(n, O.as<HostByteOp>(), seed);
                     if (got != int64_t(gate->gpr_bits) || got != want) return std::format("N = {}: result {} / gate {} / C++ {} differ", n, got, int64_t(gate->gpr_bits), want);
                     ++runs;
                 }
                 return {};
             }},
            {"modular_hash_pipeline", &p_mh.P,
             [&](void* f, size_t& runs) -> std::string {
                 const auto fn = native_fn<uint64_t (*)(uint64_t, const HostPacket*, uint64_t)>(f);
                 for (uint64_t n : {0ull, 1ull, 2ull, 3ull, 5ull, 8ull, 17ull, 64ull, 100ull, 1000ull}) {
                     AlignedBuf Pk(n * 16 + 16);
                     for (uint64_t i = 0; i < n; ++i) {
                         HostPacket& q = Pk.as<HostPacket>()[i];
                         q.id = uint32_t(splitmix64());
                         q.len = uint32_t(splitmix64() % 1500);
                         q.payload = splitmix64();
                     }
                     const uint64_t seed = splitmix64();
                     const uint64_t got = fn(n, Pk.as<HostPacket>(), seed);
                     const GenericArg ga[] = {GenericArg::u64(n), GenericArg::region_bytes(Pk.p, sizeof(HostPacket), n, false, 64), GenericArg::u64(seed)};
                     auto gate = ffi_call_wave_generic(p_mh.u, p_mh.P.irc.contract, ga);
                     if (!gate) return std::format("N = {}: gated in-process call failed: {}", n, gate.error());
                     const uint64_t want = msvc_modular_hash(n, Pk.as<HostPacket>(), seed);
                     if (got != gate->gpr_bits || got != want) return std::format("N = {}: result {:x} / gate {:x} / C++ {:x} differ", n, got, gate->gpr_bits, want);
                     ++runs;
                 }
                 return {};
             }},
            {"sort_shell_u64", &sort_p,
             [&](void* f, size_t& runs) -> std::string {
                 const auto fn = native_fn<uint64_t (*)(uint64_t, uint64_t*)>(f);
                 for (uint64_t n : {0ull, 1ull, 2ull, 3ull, 7ull, 8ull, 17ull, 64ull, 100ull, 1000ull, 4096ull}) {
                     AlignedBuf A1(n * 8 + 8), A2(n * 8 + 8);
                     std::vector<uint64_t> ref(n);
                     for (uint64_t i = 0; i < n; ++i) ref[i] = splitmix64() % (n % 3 == 0 ? 16 : ~uint64_t(0));
                     if (n) std::memcpy(A1.p, ref.data(), n * 8), std::memcpy(A2.p, ref.data(), n * 8);
                     const uint64_t got = fn(n, A1.as<uint64_t>());
                     const GenericArg ga[] = {GenericArg::u64(n), GenericArg::region_bytes(A2.p, 8, n, true, 64)};
                     auto gate = ffi_call_wave_generic(sort_su.exe, sort_su.contract, ga);
                     if (!gate) return std::format("N = {}: gated in-process call failed: {}", n, gate.error());
                     const uint64_t want = shell_shifts_ref(ref);
                     std::ranges::sort(ref);
                     if (got != gate->gpr_bits || got != want) return std::format("N = {}: shift count {} / gate {} / C++ {} differ", n, got, gate->gpr_bits, want);
                     if (n && (std::memcmp(A1.p, ref.data(), n * 8) != 0 || std::memcmp(A2.p, ref.data(), n * 8) != 0)) return std::format("N = {}: not sorted like std::sort", n);
                     ++runs;
                 }
                 return {};
             }},
            {"sort_radix_u64", &radix_p,
             [&](void* f, size_t& runs) -> std::string {
                 const auto fn = native_fn<uint64_t (*)(uint64_t, uint64_t*, uint64_t*, uint64_t*)>(f);
                 for (uint64_t n : {0ull, 1ull, 2ull, 3ull, 7ull, 8ull, 17ull, 64ull, 100ull, 1000ull, 4096ull, 65536ull}) {
                     AlignedBuf A1(n * 8 + 8), A2(n * 8 + 8), T1(n * 8 + 8), T2(n * 8 + 8), H1(2048), H2(2048);
                     std::vector<uint64_t> ref(n);
                     for (uint64_t i = 0; i < n; ++i) ref[i] = splitmix64() >> (n % 3 == 0 ? 40 : 0);
                     if (n) std::memcpy(A1.p, ref.data(), n * 8), std::memcpy(A2.p, ref.data(), n * 8);
                     const uint64_t got = fn(n, A1.as<uint64_t>(), T1.as<uint64_t>(), H1.as<uint64_t>());
                     const GenericArg ga[] = {GenericArg::u64(n), GenericArg::region_bytes(A2.p, 8, n, true, 64), GenericArg::region_bytes(T2.p, 8, n, true, 64),
                                              GenericArg::region_bytes(H2.p, 8, kRadixBuckets, true, 64)};
                     auto gate = ffi_call_wave_generic(radix_su.exe, radix_su.contract, ga);
                     if (!gate) return std::format("N = {}: gated in-process call failed: {}", n, gate.error());
                     const uint64_t want = radix_passes_ref(ref);
                     std::ranges::sort(ref);
                     if (got != gate->gpr_bits || got != want) return std::format("N = {}: pass count {} / gate {} / C++ {} differ", n, got, gate->gpr_bits, want);
                     if (n && (std::memcmp(A1.p, ref.data(), n * 8) != 0 || std::memcmp(A2.p, ref.data(), n * 8) != 0)) return std::format("N = {}: not sorted like std::sort", n);
                     ++runs;
                 }
                 return {};
             }},
        };
        constexpr size_t kLiveUnits = std::size(cases) - 1;  // the radix sort is tallied on its own (phase2_3.radix_sort.aot)
        std::error_code ec;
        const fs::path tmp_dir = fs::temp_directory_path(ec) / std::format("jot_phase2_5_{:016x}", splitmix64() ^ uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(tmp_dir, ec);
        const bool tmp_ok = !ec;
        JArr rej_json;
        struct AotTally {
            JArr live_json, art_json;
            size_t live_passed = 0, art_passed = 0, art_total = 0;
        } corpus_aot, radix_aot;
        for (const AotCase& c : cases) {
            const Pipeline& P = *c.P;
            auto& [live_json, art_json, live_passed, art_passed, art_total] = &P == &radix_p ? radix_aot : corpus_aot;
            const HybridVerifyReport& H = hybrid_of(P);
            const aot::EmitInput in = aot_input_x86(P, H.verified);
            const std::string sym = "jot_" + in.unit_name;
            JObj o;
            o.add("unit", jstr(c.key)).add("format", jstr(aot::format_name(kNativeLibFormat))).add("symbol", jstr(sym));
            std::string why;
            size_t runs = 0;
            bool deterministic = false, loaded = false, digest_ok = false, root_ok = false, unloaded = false, removed = false;
            size_t bytes = 0;
            auto b1 = aot::emit_binary(in, kNativeLibFormat);
            auto b2 = aot::emit_binary(in, kNativeLibFormat);
            if (!b1 || !b2) {
                why = b1 ? b2.error() : b1.error();
            } else if (!tmp_ok) {
                why = "cannot create a temporary directory";
            } else {
                deterministic = b1->bytes == b2->bytes;
                bytes = b1->bytes.size();
                const fs::path lib_path = tmp_dir / (sym + kNativeLibExt);
                {
                    std::ofstream fo(lib_path, std::ios::binary);
                    fo.write(reinterpret_cast<const char*>(b1->bytes.data()), std::streamsize(b1->bytes.size()));
                }
                {
                    auto lib = NativeLib::open(lib_path);
                    if (!lib) {
                        why = lib.error();
                    } else {
                        loaded = true;
                        void* fn = lib->sym(sym);
                        const auto* cd = static_cast<const uint8_t*>(lib->sym(sym + "_cert_digest"));
                        const auto* ir = static_cast<const uint8_t*>(lib->sym(sym + "_ir_root"));
                        digest_ok = cd && std::memcmp(cd, P.cert.cert_digest.data(), 32) == 0;
                        root_ok = ir && std::memcmp(ir, P.merkle.data(), 32) == 0;
                        if (!fn) why = std::format("{} not exported", sym);
                        else why = c.run(fn, runs);
                        unloaded = lib->close();
                    }
                }
                removed = fs::remove(lib_path, ec) && !fs::exists(lib_path);
            }
            const bool passed = why.empty() && deterministic && loaded && digest_ok && root_ok && unloaded && removed && runs > 0;
            live_passed += passed ? 1 : 0;
            say("   [aot]  {:<22} {} {:>6} B  {} {}  jot_<unit> {} runs bit-exact vs gated unit + C++ ref  cert_digest {}  ir_root {}  deterministic {}  {}",
                c.key, aot::format_name(kNativeLibFormat), bytes, NativeLib::loader(), loaded ? "OK" : "FAILED", runs, digest_ok ? "==" : "!=",
                root_ok ? "==" : "!=", deterministic ? "yes" : "NO", passed ? "PASS" : "FAIL: " + why);
            o.add("bytes", jnum(uint64_t(bytes)))
                .add("text_bytes", jnum(uint64_t(b1 ? b1->text_bytes : 0)))
                .add("rodata_bytes", jnum(uint64_t(b1 ? b1->rodata_bytes : 0)))
                .add("cert_bytes", jnum(uint64_t(b1 ? b1->cert_bytes : 0)))
                .add("loader", jstr(NativeLib::loader()))
                .add("loaded", jbool(loaded))
                .add("runs", jnum(uint64_t(runs)))
                .add("cert_digest", jstr(to_hex(P.cert.cert_digest)))
                .add("cert_digest_export_ok", jbool(digest_ok))
                .add("ir_root_export_ok", jbool(root_ok))
                .add("deterministic", jbool(deterministic))
                .add("unloaded", jbool(unloaded))
                .add("file_removed", jbool(removed))
                .add("error", why.empty() ? std::string("null") : jstr(why))
                .add("passed", jbool(passed));
            live_json.add(o.str());

            // in-memory artifacts: COFF .obj, PE .dll, ELF64 x86-64 .o / .so, ELF64 AArch64 .o, C header, Rust bindings
            std::optional<Arm64CompiledUnit> au;
            Arm64Certificate acert;
            P25Arm scratch;
            const bool arm_ok = p25_arm_prepare(scratch, P, au, acert);
            struct Want {
                aot::Format f;
                aot::Arch a;
            };
            for (const Want w : {Want{aot::Format::CoffObj, aot::Arch::X86_64}, Want{aot::Format::PeDll, aot::Arch::X86_64},
                                 Want{aot::Format::ElfObj, aot::Arch::X86_64}, Want{aot::Format::ElfSo, aot::Arch::X86_64},
                                 Want{aot::Format::ElfObj, aot::Arch::Arm64}}) {
                ++art_total;
                std::string err;
                size_t sz = 0;
                bool det = false;
                if (w.a == aot::Arch::Arm64 && !arm_ok) {
                    err = scratch.error;
                } else {
                    const aot::EmitInput ain = w.a == aot::Arch::Arm64 ? aot_input_arm64(P.ir, P.irc, *au, acert) : in;
                    auto x1 = aot::emit_binary(ain, w.f), x2 = aot::emit_binary(ain, w.f);
                    if (!x1 || !x2) err = x1 ? x2.error() : x1.error();
                    else {
                        det = x1->bytes == x2->bytes;
                        sz = x1->bytes.size();
                        err = artifact_header_check(x1->bytes, w.f, w.a);
                        if (err.empty() && sz < ain.code.size()) err = "artifact smaller than the verified code";
                        if (err.empty() && !det) err = "non-deterministic output";
                        const std::string_view text(reinterpret_cast<const char*>(x1->bytes.data()), x1->bytes.size());
                        if (err.empty() && text.find(to_hex(ain.cert_digest)) == std::string_view::npos) err = "provenance record lacks the cert_digest";
                    }
                }
                const bool ok = err.empty();
                art_passed += ok ? 1 : 0;
                art_json.add(JObj()
                                 .add("unit", jstr(c.key))
                                 .add("format", jstr(aot::format_name(w.f)))
                                 .add("arch", jstr(aot::arch_name(w.a)))
                                 .add("bytes", jnum(uint64_t(sz)))
                                 .add("deterministic", jbool(det))
                                 .add("error", ok ? std::string("null") : jstr(err))
                                 .add("passed", jbool(ok))
                                 .str());
                if (!ok) say("   [art]  {:<22} {} {} FAIL: {}", c.key, aot::format_name(w.f), aot::arch_name(w.a), err);
            }
            for (int k = 0; k < 2; ++k) {
                ++art_total;
                auto t1 = k == 0 ? aot::emit_c_header(in) : aot::emit_rust_ffi(in);
                auto t2 = k == 0 ? aot::emit_c_header(in) : aot::emit_rust_ffi(in);
                std::string err = !t1 ? t1.error() : !t2 ? t2.error() : std::string();
                if (err.empty() && *t1 != *t2) err = "non-deterministic output";
                if (err.empty() && k == 0 &&
                    (!t1->contains(sym + "(") || !t1->contains(sym + "_cert_digest[32]") || !t1->contains("#include <stdint.h>") || !t1->contains("extern \"C\"")))
                    err = "C header lacks the prototype / digests / extern \"C\"";
                if (err.empty() && k == 1 && (!t1->contains("unsafe extern \"C\"") || !t1->contains("pub fn " + sym + "(")))
                    err = "Rust bindings lack the unsafe extern \"C\" block";
                const bool ok = err.empty();
                art_passed += ok ? 1 : 0;
                art_json.add(JObj()
                                 .add("unit", jstr(c.key))
                                 .add("format", jstr(k == 0 ? "c-header" : "rust-ffi"))
                                 .add("arch", jstr("x86_64"))
                                 .add("bytes", jnum(uint64_t(t1 ? t1->size() : 0)))
                                 .add("deterministic", jbool(t1 && t2 && *t1 == *t2))
                                 .add("error", ok ? std::string("null") : jstr(err))
                                 .add("passed", jbool(ok))
                                 .str());
                if (!ok) say("   [art]  {:<22} {} FAIL: {}", c.key, k == 0 ? "c-header" : "rust-ffi", err);
            }
        }
        auto& [live_json, art_json, live_passed, art_passed, art_total] = corpus_aot;
        fs::remove_all(tmp_dir, ec);
        const bool tmp_removed = tmp_ok && !fs::exists(tmp_dir);
        say("   [art]  {}/{} in-memory artifacts well-formed + deterministic (coff, dll, elf-obj x86_64, elf-so, elf-obj arm64, C23 header, Rust FFI "
            "x 5 units); temporary directory removed: {}",
            art_passed, art_total, tmp_removed ? "yes" : "NO");

        // ---- negatives: capability unit, unverified unit, tampered code ----
        size_t rej_passed = 0, rej_total = 0;
        auto reject = [&](std::string_view what, const aot::EmitInput& bad_in, std::string_view want) {
            ++rej_total;
            bool all_refused = true;
            std::string got;
            for (aot::Format f : {aot::Format::CoffObj, aot::Format::PeDll, aot::Format::ElfObj, aot::Format::ElfSo}) {
                auto r = aot::emit_binary(bad_in, f);
                if (r || !r.error().starts_with(want)) all_refused = false;
                if (!r && got.empty()) got = r.error();
            }
            auto h = aot::emit_c_header(bad_in);
            if (h || !h.error().starts_with(want)) all_refused = false;
            rej_passed += all_refused ? 1 : 0;
            say("   [rej]  {:<44} -> {}  {}", what, got.substr(0, got.find(':')), all_refused ? "PASS" : "FAIL");
            rej_json.add(JObj()
                             .add("case", jstr(what))
                             .add("expected", jstr(want))
                             .add("error", jstr(got))
                             .add("passed", jbool(all_refused))
                             .str());
        };
        const Pipeline& capP = N24[0].P;
        reject(std::format("{} (@cap.grant(stdio, clock))", N24[0].key), aot_input_x86(capP, hybrid.at(&capP).verified), "aot.requires_pure_unit");
        {
            aot::EmitInput u = aot_input_x86(p_dot64.P, true);
            u.verified = false;
            reject("dot_f64 with verified = false", u, "aot.unverified_unit");
        }
        std::vector<uint8_t> tampered = p_dot64.P.kernel.code;
        tampered[tampered.size() / 2] ^= 0x01;
        {
            aot::EmitInput u = aot_input_x86(p_dot64.P, true);
            u.code = tampered;
            reject("dot_f64 with one flipped code bit", u, "aot.code_digest_mismatch");
        }
        const bool aot_ok = live_passed == kLiveUnits && art_passed == art_total && rej_passed == rej_total && tmp_removed;

        // ---- (2) all 20 pure units: generic ARM64 compiler / templates -> ARM64 TCB -> emulator vs native x86-64 ----
        std::vector<P25Arm> arm;
        arm.push_back(p25_parity_template("dot_f32", dot, dot_u));
        arm.push_back(p25_parity_template("axpy_f32", wax.P, wax.u));
        arm.push_back(p25_parity_template("axpy_f32_aot", aot, aot_u));
        arm.push_back(p25_parity_template("clamp_sum_f32", wcs.P, wcs.u));
        arm.push_back(p25_parity_template("wave_dot_f32", wdot.P, wdot.u));
        arm.push_back(p25_parity_template("spmv_csr_f32", wsp.P, wsp.u));
        for (const auto& q : N21) arm.push_back(p25_parity_generic(q.key, q.P, q.u, q.P.irc.contract));
        for (const auto& q : N22) arm.push_back(p25_parity_generic(q.key, q.P, q.u, q.P.irc.contract));
        for (size_t i = 0; i < kStdlibUnits; ++i) {
            const StdlibUnit& su = stdk->unit(StdlibId(i));
            const std::string key = std::string(kStdlibSpecs[i].file.substr(0, kStdlibSpecs[i].file.find('.')));
            arm.push_back(p25_parity_generic(key.c_str(), N23[i].P, su.exe, su.contract));
        }
        JArr arm_res;
        size_t arm_tcb = 0, arm_pass = 0, arm_generic = 0;
        auto arm_row = [](const P25Arm& r) {
            const std::string parity = r.kind == "generic" ? (r.nan_payload ? std::format("{}/{} bit-exact (+{} NaN-payload-only) vs native x86-64", r.bit_exact, r.compared, r.nan_payload)
                                                                            : std::format("{}/{} bit-exact vs native x86-64", r.bit_exact, r.compared))
                                                           : std::format("{}/{} within 2*gamma_f32 of native x86-64 ({} bit-exact, {} within the Higham bound, max ratio {:.3f})",
                                                                         r.compared - std::min(r.compared, r.mismatches), r.compared, r.bit_exact, r.within_higham, r.max_ratio);
            say("   [a64]  {:<22} {:<40} {:>5} B {:>4} insts  TCB {} ({} diag)  {}  emu {} runs, callees intact, stack {} B <= {} B, depth {}{}  {}",
                r.key, r.lowering.substr(0, 40), r.code_bytes, r.insts, r.tcb_verified ? "VERIFIED" : "REJECTED", r.diagnostics, parity, r.runs, r.stack_hw,
                r.stack_bound, r.depth, r.refused ? std::format(", {} gate-refused", r.refused) : std::string(), r.passed ? "PASS" : "FAIL");
            if (!r.error.empty()) say("          ! {}", r.error);
            if (!r.first_mismatch.empty()) say("          ! {}", r.first_mismatch);
            return JObj()
                .add("unit", jstr(r.key))
                .add("kind", jstr(r.kind))
                .add("lowering", jstr(r.lowering))
                .add("code_bytes", jnum(uint64_t(r.code_bytes)))
                .add("inst_count", jnum(uint64_t(r.insts)))
                .add("functions", jnum(uint64_t(r.fns)))
                .add("frame_bytes", jnum(uint64_t(r.frame)))
                .add("spills", jnum(uint64_t(r.spills)))
                .add("tcb_verified", jbool(r.tcb_verified))
                .add("tcb_diagnostics", jnum(uint64_t(r.diagnostics)))
                .add("cert_schema", jstr(r.cert_schema))
                .add("cert_digest", jstr(r.cert_digest))
                .add("emu_runs", jnum(uint64_t(r.runs)))
                .add("emu_steps", jnum(r.emu_steps))
                .add("compared", jnum(uint64_t(r.compared)))
                .add("gate_refused", jnum(uint64_t(r.refused)))
                .add("bit_exact", jnum(uint64_t(r.bit_exact)))
                .add("within_higham", jnum(uint64_t(r.within_higham)))
                .add("nan_payload_only", jnum(uint64_t(r.nan_payload)))
                .add("mismatches", jnum(uint64_t(r.mismatches)))
                .add("max_err_over_bound", jnum(r.max_ratio))
                .add("callee_saved_intact", jbool(r.runs > 0 && r.error.empty()))
                .add("stack_high_water", jnum(r.stack_hw))
                .add("stack_bound", jnum(r.stack_bound))
                .add("max_call_depth", jnum(uint64_t(r.depth)))
                .add("error", r.error.empty() ? (r.first_mismatch.empty() ? std::string("null") : jstr(r.first_mismatch)) : jstr(r.error))
                .add("passed", jbool(r.passed))
                .str();
        };
        for (const P25Arm& r : arm) {
            arm_tcb += r.tcb_verified && r.diagnostics == 0 ? 1 : 0;
            arm_pass += r.passed ? 1 : 0;
            arm_generic += r.kind == "generic" ? 1 : 0;
            arm_res.add(arm_row(r));
        }
        // the radix sort: the same generic parity corpus, then larger sorts compared with std::sort on both ISAs
        P25Arm radix_arm = p25_parity_generic("sort_radix_u64", radix_p, radix_su.exe, radix_su.contract);
        const size_t radix_sorts = p25_parity_radix(radix_arm, radix_p, radix_su.exe, radix_su.contract);
        const std::string radix_arm_json = arm_row(radix_arm);
        const bool radix_aot_ok = radix_aot.live_passed == 1 && radix_aot.art_passed == radix_aot.art_total && radix_aot.art_total > 0 && tmp_removed;
        const bool radix_ok = radix_aot_ok && radix_arm.passed;
        say("   [radix] sort_radix_u64: AOT {}/1 live-loaded, {}/{} artifacts; ARM64 {} of {} larger sorts == std::sort (sorted permutation) and "
            "== x86-64 in every region byte -> {}",
            radix_aot.live_passed, radix_aot.art_passed, radix_aot.art_total, radix_arm.passed ? "all" : "NOT all", radix_sorts, radix_ok ? "PASS" : "FAIL");
        all_ok &= radix_ok;
        radix_json.add("unit", radix_unit_json)
            .add("aot", JObj()
                            .add("live", radix_aot.live_json.str())
                            .add("artifacts_total", jnum(uint64_t(radix_aot.art_total)))
                            .add("artifacts_passed", jnum(uint64_t(radix_aot.art_passed)))
                            .add("artifacts", radix_aot.art_json.str())
                            .add("passed", jbool(radix_aot_ok))
                            .str())
            .add("arm64", radix_arm_json)
            .add("arm64_sorts_vs_std_sort", jnum(uint64_t(radix_sorts)))
            .add("passed", jbool(radix_ok));
        const bool arm_ok = arm.size() == 20 && arm_tcb == arm.size() && arm_pass == arm.size();
        say("   [a64]  {}/{} pure units ARM64-TCB-verified (0 diagnostics) and emulator-matched against native x86-64 ({} generic @wave SSA + {} "
            "Phase 2.0 templates); AAPCS64 x19..x29 / d8..d15 / sp checked at every ret",
            arm_pass, arm.size(), arm_generic, arm.size() - arm_generic);
        p25_ok = aot_ok && arm_ok;
        say("   phase2_5: AOT {}/{} live-loaded, {}/{} artifacts, {}/{} rejections; ARM64 {}/{} -> {}", live_passed, kLiveUnits, art_passed, art_total,
            rej_passed, rej_total, arm_pass, arm.size(), p25_ok ? "PASS" : "FAIL");
        p25_json.add("slice", jstr("phase2.5C"))
            .add("aot", JObj()
                            .add("emitter", jstr("jot::aot (jot_aot_emit.hpp): zero external assembler / linker, JOT-AOT/1 provenance record"))
                            .add("native_format", jstr(aot::format_name(kNativeLibFormat)))
                            .add("loader", jstr(NativeLib::loader()))
                            .add("cert_schema", jstr(kCertSchema))
                            .add("hybrid_schema", jstr(hybrid_schema_tag()))
                            .add("live_units", jnum(uint64_t(kLiveUnits)))
                            .add("live_passed", jnum(uint64_t(live_passed)))
                            .add("live", live_json.str())
                            .add("artifacts_total", jnum(uint64_t(art_total)))
                            .add("artifacts_passed", jnum(uint64_t(art_passed)))
                            .add("artifacts", art_json.str())
                            .add("rejections_total", jnum(uint64_t(rej_total)))
                            .add("rejections_passed", jnum(uint64_t(rej_passed)))
                            .add("rejections", rej_json.str())
                            .add("temp_dir_removed", jbool(tmp_removed))
                            .add("passed", jbool(aot_ok))
                            .str())
            .add("arm64_generic", JObj()
                                      .add("target", jstr(kArm64Target))
                                      .add("pure_units", jnum(uint64_t(arm.size())))
                                      .add("generic_units", jnum(uint64_t(arm_generic)))
                                      .add("template_units", jnum(uint64_t(arm.size() - arm_generic)))
                                      .add("tcb_verified", jnum(uint64_t(arm_tcb)))
                                      .add("parity_passed", jnum(uint64_t(arm_pass)))
                                      .add("reference", jstr("native x86-64 (ffi_call_wave_generic / typed FFI gates) on identical inputs: generic units "
                                                             "bit-exact (result at the declared width + every region byte; an f32 / f64 NaN may differ only in its "
                                                             "IEEE 754 payload, counted as nan_payload_only), templates within 2*gamma_f32"))
                                      .add("results", arm_res.str())
                                      .add("passed", jbool(arm_ok))
                                      .str())
            .add("passed", jbool(p25_ok));
    }
    all_ok &= p25_ok;

    // ---------------- Phase S1: standalone executables as independent OS processes ----------------
    JObj s1_json;
    say("");
    say("== phase_s1  standalone {} programs (zero CRT / libc, zero external linker), run as child processes", aot::format_name(kNativeExeFormat));
    all_ok &= bench_phase_s1(examples, [&](const std::string& l) { say("{}", l); }, s1_json);

    // ---------------- Phase S2: @import + @const + cap.args_count / cap.fs_write_exec in one standalone executable ----------------
    JObj s2_json;
    say("");
    say("== phase_s2  multi-file standalone {}: @import, @const tables, cap.args_count, cap.fs_write_exec", aot::format_name(kNativeExeFormat));
    all_ok &= bench_phase_s2(examples, [&](const std::string& l) { say("{}", l); }, s2_json);

    // ---------------- Phase S3: the self-hosted compiler stage1/jotc.jots, jot -> jotc1 -> jotc2 == jotc3 ----------------
    JObj s3_json;
    say("");
    say("== phase_s3  self-hosted stage1/jotc.jots: jot -> jotc1 -> jotc2 -> jotc3, SHA-256(jotc2) == SHA-256(jotc3)");
    all_ok &= bench_phase_s3(examples, [&](const std::string& l) { say("{}", l); }, s3_json);

    // ---------------- Phase 2: multi-core P-core topology (channel, gemm_f32_mt, spmv_csr_f32_mt) ----------
    JObj mc_json;
    bool mc_ok = true;
    {
        say("");
        auto px = PcoreTopologyPool::create();
        if (!px) {
            say("== multicore  PcoreTopologyPool::create failed: {}", px.error());
            mc_ok = false;
            mc_json.add("error", jstr(px.error()));
        } else {
            PcoreTopologyPool& pool = **px;
            JArr cpus;
            std::string cpu_list;
            for (const PhysicalCore& c : pool.cores()) {
                cpus.add(jnum(c.logical_cpu));
                cpu_list += (cpu_list.empty() ? "" : ",") + std::to_string(c.logical_cpu);
            }
            say("== multicore  PcoreTopologyPool: {} physical P-cores (one logical thread each, SMT siblings idle): logical CPUs {{{}}}{}",
                pool.size(), cpu_list, pool.hybrid() ? " (hybrid host: highest EfficiencyClass only)" : "");
            const double ghz = timer.tsc_ghz();
            auto tsc_now = [] {
                _mm_lfence();
                const uint64_t t = __rdtsc();
                _mm_lfence();
                return t;
            };
            auto median = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                return v.empty() ? 0.0 : v[v.size() / 2];
            };
            std::vector<size_t> tcounts;
            for (size_t t : {size_t(1), size_t(2), size_t(4), pool.size()}) {
                if (t >= 1 && t <= pool.size() && std::find(tcounts.begin(), tcounts.end(), t) == tcounts.end()) tcounts.push_back(t);
            }
            const SoftRampConfig ramp{true, 4.0, 1};

            // ---- CacheLineChannel<uint64_t, 64>: 2-core SPSC throughput + exact order ----
            {
                constexpr uint64_t kMsgs = 1'000'000;
                auto ch = std::make_unique<CacheLineChannel<uint64_t, 64>>();
                bool order_ok = true;
                uint64_t received = 0;
                auto producer = [&] {
                    for (uint64_t i = 1; i <= kMsgs; ++i) {
                        while (!ch->try_push(i)) _mm_pause();
                    }
                };
                auto consumer = [&] {
                    uint64_t want = 1, v = 0;
                    while (want <= kMsgs) {
                        if (ch->try_pop(v)) {
                            order_ok &= v == want;
                            ++want;
                        } else {
                            _mm_pause();
                        }
                    }
                    received = want - 1;
                };
                const uint64_t t0 = tsc_now();
                if (pool.size() >= 2) {
                    auto d = pool.dispatch_wave(2, SoftRampConfig{false, 0.0, 1}, [&](size_t slot) { slot == 0 ? producer() : consumer(); });
                    if (!d) {
                        say("   channel: dispatch failed: {}", d.error());
                        order_ok = false;
                    }
                } else {
                    std::thread c(consumer);
                    producer();
                    c.join();
                }
                const double us = double(tsc_now() - t0) / (ghz * 1e3);
                const bool ok = order_ok && received == kMsgs && ch->size_approx() == 0;
                const double mmsgs = double(kMsgs) / std::max(us, 1e-3);
                mc_ok &= ok;
                say("   channel   CacheLineChannel<u64, 64> SPSC across 2 P-cores: {} msgs in {:.0f} us = {:.1f} Mmsg/s, exact order {}", kMsgs, us,
                    mmsgs, ok ? "ok" : "FAIL");
                mc_json.add("channel_messages", jnum(kMsgs))
                    .add("channel_capacity", jnum(uint64_t(64)))
                    .add("channel_us", jnum(us))
                    .add("channel_mmsgs_per_s", jnum(mmsgs))
                    .add("channel_ok", jbool(ok));
            }

            // ---- gemm_f32_mt: superopt winner over 1..P physical P-cores ----
            JArr gemm_mt_json;
            {
                const size_t mc = prof->gemm_mc, kc = prof->gemm_kc, nc = prof->gemm_nc;
                struct MtShape {
                    const char* label;
                    size_t n;
                    size_t reps;
                    size_t row_step;  // rows checked vs the binary64 reference: every row_step-th + the last
                };
                const MtShape kMt[] = {{"512x512x512", 512, 15, 1}, {"1024x1024x1024", 1024, 7, 8}};
                say("   gemm_mt   C = A*B via ffi_call_gemm_f32_mt (winner {}, mc={} kc={} nc={}), soft ramp {{step 4 us, 1 -> 2 -> 4 -> 8}}",
                    schedule_str(so->winner), mc, kc, nc);
                say("   {:<15} {:>7} {:>6} {:>10} {:>9} {:>8} {:>9} {:>8} {:>8} {:>11} {}", "shape", "threads", "cores", "wall ms", "GFLOP/s",
                    "scaling", "ramp us", "no_race", "cl_disj", "max rel err", "check");
                for (const MtShape& sh : kMt) {
                    const size_t M = sh.n, N = sh.n, K = sh.n;
                    AlignedF32 mA(M * K, 0), mB(K * N, 1024), mC(M * N, 2048), mC1(M * N, 3072);
                    if (!mA.p || !mB.p || !mC.p || !mC1.p) return say("  gemm_mt: buffer allocation failed"), 2;
                    for (size_t i = 0; i < M * K; ++i) mA.p[i] = uniform_pm1();
                    for (size_t i = 0; i < K * N; ++i) mB.p[i] = uniform_pm1();
                    std::vector<size_t> rows;
                    for (size_t r = 0; r < M; r += sh.row_step) rows.push_back(r);
                    if (rows.back() != M - 1) rows.push_back(M - 1);
                    std::vector<double> ref(rows.size() * N, 0.0), refabs(rows.size() * N, 0.0);
                    for (size_t ri = 0; ri < rows.size(); ++ri) {
                        double* rr = ref.data() + ri * N;
                        double* ra = refabs.data() + ri * N;
                        for (size_t k = 0; k < K; ++k) {
                            const double a = mA.p[rows[ri] * K + k];
                            const float* b = mB.p + k * N;
                            for (size_t j = 0; j < N; ++j) {
                                const double p = a * double(b[j]);
                                rr[j] += p;
                                ra[j] += std::abs(p);
                            }
                        }
                    }
                    const double g = gamma_k(double(K + 2));
                    const double flops = 2.0 * double(M) * double(N) * double(K);
                    double gflops1 = 0;
                    for (size_t t : tcounts) {
                        MultiCoreTelemetry tel;
                        auto run = [&] {
                            return ffi_call_gemm_f32_mt(pool, gemm_u, M, N, K, 1.0f, mA.p, K, mB.p, N, 0.0f, mC.p, N, mc, kc, nc, t, ramp, &tel);
                        };
                        std::fill(mC.p, mC.p + M * N, std::numeric_limits<float>::quiet_NaN());
                        auto r = run();
                        bool ok = r.has_value();
                        if (!r) say("   gemm_mt {} threads={}: {}", sh.label, t, r.error());
                        double worst = 0;
                        for (size_t ri = 0; ok && ri < rows.size(); ++ri) {
                            const float* c = mC.p + rows[ri] * N;
                            for (size_t j = 0; j < N; ++j) {
                                const double err = std::abs(double(c[j]) - ref[ri * N + j]), scale = refabs[ri * N + j];
                                if (!(err <= g * scale * (1 + 1e-9) + 1e-300)) ok = false;  // NaN fails
                                if (scale > 0) worst = std::max(worst, err / scale);
                            }
                        }
                        gemm_elems_checked += rows.size() * N;
                        bool same_as_1t = true;
                        if (t == 1) std::memcpy(mC1.p, mC.p, M * N * 4);
                        else same_as_1t = std::memcmp(mC1.p, mC.p, M * N * 4) == 0;
                        (void)run();  // warm-up
                        std::vector<double> ticks;
                        for (size_t rep = 0; rep < sh.reps; ++rep) {
                            const uint64_t t0 = tsc_now();
                            (void)run();
                            ticks.push_back(double(tsc_now() - t0));
                        }
                        const double wall_ns = std::max(median(ticks), 1.0) / ghz;
                        const double gflops = flops / wall_ns;
                        if (t == 1) gflops1 = gflops;
                        const double scaling = gflops1 > 0 ? gflops / gflops1 : 0.0;
                        ok = ok && tel.no_race_verified && tel.cache_line_disjoint;
                        mc_ok &= ok;
                        say("   {:<15} {:>7} {:>6} {:>10.3f} {:>9.1f} {:>7.2f}x {:>9.1f} {:>8} {:>8} {:>11.2e} {}{}", sh.label, t, tel.active_cores,
                            wall_ns / 1e6, gflops, scaling, tel.ramp_span_us, tel.no_race_verified ? "yes" : "NO",
                            tel.cache_line_disjoint ? "yes" : "NO", worst, ok ? "ok" : "FAIL", same_as_1t ? "" : " (differs from 1-thread bits)");
                        gemm_mt_json.add(JObj()
                                             .add("shape", jstr(sh.label))
                                             .add("M", jnum(uint64_t(M)))
                                             .add("N", jnum(uint64_t(N)))
                                             .add("K", jnum(uint64_t(K)))
                                             .add("threads", jnum(uint64_t(t)))
                                             .add("active_cores", jnum(uint64_t(tel.active_cores)))
                                             .add("reps", jnum(uint64_t(sh.reps)))
                                             .add("wall_ms", jnum(wall_ns / 1e6))
                                             .add("gflops", jnum(gflops))
                                             .add("scaling", jnum(scaling))
                                             .add("scaling_efficiency", jnum(t > 0 ? scaling / double(t) : 0.0))
                                             .add("ramp_span_us", jnum(tel.ramp_span_us))
                                             .add("migrated_count", jnum(uint64_t(tel.migrated_count)))
                                             .add("no_race_verified", jbool(tel.no_race_verified))
                                             .add("cache_line_disjoint", jbool(tel.cache_line_disjoint))
                                             .add("rows_checked", jnum(uint64_t(rows.size())))
                                             .add("max_rel_err", jnum(worst))
                                             .add("higham_bound", jnum(g))
                                             .add("bit_identical_to_1_thread", jbool(same_as_1t))
                                             .add("passed", jbool(ok))
                                             .str());
                    }
                }
            }

            // ---- spmv_csr_f32_mt: banded L3 CSR (16384 rows, avg 64 nnz/row) ----
            JObj spmv_mt_json;
            {
                constexpr uint64_t kRows = 16384;
                constexpr size_t kReps = 101;
                const CsrHost h = make_csr(kRows, kRows, 64, true);
                auto Mx = SealedCsrMatrix::seal(h.nrows, h.ncols, h.rp.data(), h.ci.data(), h.v.data());
                if (!Mx) return say("  spmv_mt: {}", Mx.error()), 3;
                const SealedCsrMatrix& Ms = *Mx;
                AlignedF32 sX(kRows, 0), sY(kRows + kPad, 1024);
                if (!sX.p || !sY.p) return say("  spmv_mt: buffer allocation failed"), 2;
                for (uint64_t i = 0; i < kRows; ++i) sX.p[i] = uniform_pm1();
                const bool intact = Ms.intact();  // audited once upfront; timed rounds pass audit_digest = false
                const double flops = 2.0 * double(Ms.nnz());
                auto time_us = [&](auto&& fn) {
                    fn();
                    std::vector<double> ticks;
                    for (size_t rep = 0; rep < kReps; ++rep) {
                        const uint64_t t0 = tsc_now();
                        fn();
                        ticks.push_back(double(tsc_now() - t0));
                    }
                    return median(ticks) / (ghz * 1e3);
                };
                // single-core MSVC baselines on the calling (pinned) thread
                auto poison = [&] { std::fill(sY.p, sY.p + kRows, std::numeric_limits<float>::quiet_NaN()); };
                poison();
                msvc_spmv_precise(kRows, Ms.row_ptr(), Ms.col_idx(), Ms.val(), sX.p, sY.p);
                bool base_ok = check_spmv_rows(Ms, sX.p, sY.p, false).failed == 0;
                poison();
                msvc_spmv_fast(kRows, Ms.row_ptr(), Ms.col_idx(), Ms.val(), sX.p, sY.p);
                base_ok &= check_spmv_rows(Ms, sX.p, sY.p, false).failed == 0;
                const double prec_us = time_us([&] { msvc_spmv_precise(kRows, Ms.row_ptr(), Ms.col_idx(), Ms.val(), sX.p, sY.p); });
                const double fast_us = time_us([&] { msvc_spmv_fast(kRows, Ms.row_ptr(), Ms.col_idx(), Ms.val(), sX.p, sY.p); });
                say("   spmv_mt   banded CSR {} x {}, NNZ={} ({:.1f} MiB val+col_idx), sealed digest intact {}; MSVC 1-core: precise {:.1f} us "
                    "({:.2f} GFLOP/s), fast {:.1f} us ({:.2f} GFLOP/s) {}",
                    kRows, kRows, Ms.nnz(), double(Ms.nnz()) * 8 / (1 << 20), intact ? "yes" : "NO", prec_us, flops / (prec_us * 1e3), fast_us,
                    flops / (fast_us * 1e3), base_ok ? "ok" : "FAIL");
                say("   {:<15} {:>7} {:>6} {:>10} {:>9} {:>8} {:>9} {:>8} {:>8} {}", "", "threads", "cores", "wall us", "GFLOP/s", "scaling",
                    "ramp us", "no_race", "cl_disj", "check");
                JArr srows;
                double us1 = 0;
                bool spmv_ok = intact && base_ok;
                for (size_t t : tcounts) {
                    MultiCoreTelemetry tel;
                    auto run = [&] { return ffi_call_spmv_csr_f32_mt(pool, wsp.u, Ms, sX.p, kRows, sY.p, t, ramp, &tel, false); };
                    poison();
                    for (uint64_t i = kRows; i < kRows + kPad; ++i) sY.p[i] = -7.0f;
                    auto r = run();
                    bool ok = r.has_value();
                    if (!r) say("   spmv_mt threads={}: {}", t, r.error());
                    RowCheck rc{};
                    if (ok) {
                        rc = check_spmv_rows(Ms, sX.p, sY.p, true);
                        ok = rc.failed == 0;
                        for (uint64_t i = kRows; i < kRows + kPad; ++i) ok &= sY.p[i] == -7.0f;
                    }
                    const double us = time_us([&] { (void)run(); });
                    if (t == 1) us1 = us;
                    const double scaling = us1 > 0 ? us1 / us : 0.0;
                    ok = ok && tel.no_race_verified && tel.cache_line_disjoint;
                    spmv_ok &= ok;
                    say("   {:<15} {:>7} {:>6} {:>10.1f} {:>9.2f} {:>7.2f}x {:>9.1f} {:>8} {:>8} {} ({}/{} rows in gamma(ceil(len/8)+8)){}", "", t,
                        tel.active_cores, us, flops / (us * 1e3), scaling, tel.ramp_span_us, tel.no_race_verified ? "yes" : "NO",
                        tel.cache_line_disjoint ? "yes" : "NO", ok ? "ok" : "FAIL", rc.rows - rc.failed, rc.rows,
                        std::format("  {:.2f}x msvc_prec {:.2f}x msvc_fast", prec_us / us, fast_us / us));
                    srows.add(JObj()
                                  .add("threads", jnum(uint64_t(t)))
                                  .add("active_cores", jnum(uint64_t(tel.active_cores)))
                                  .add("wall_us", jnum(us))
                                  .add("gflops", jnum(flops / (us * 1e3)))
                                  .add("scaling", jnum(scaling))
                                  .add("speedup_vs_msvc_prec", jnum(prec_us / us))
                                  .add("speedup_vs_msvc_fast", jnum(fast_us / us))
                                  .add("ramp_span_us", jnum(tel.ramp_span_us))
                                  .add("no_race_verified", jbool(tel.no_race_verified))
                                  .add("cache_line_disjoint", jbool(tel.cache_line_disjoint))
                                  .add("rows_checked", jnum(rc.rows))
                                  .add("passed", jbool(ok))
                                  .str());
                }
                mc_ok &= spmv_ok;
                spmv_mt_json.add("nrows", jnum(kRows))
                    .add("ncols", jnum(kRows))
                    .add("pattern", jstr("banded"))
                    .add("avg_nnz_per_row", jnum(uint64_t(64)))
                    .add("nnz", jnum(Ms.nnz()))
                    .add("matrix_bytes", jnum(Ms.nnz() * 8))
                    .add("sealed_sha256", jstr(to_hex(Ms.digest())))
                    .add("digest_intact", jbool(intact))
                    .add("audit_digest_in_timed_rounds", jbool(false))
                    .add("reps", jnum(uint64_t(kReps)))
                    .add("msvc_prec_us", jnum(prec_us))
                    .add("msvc_fast_us", jnum(fast_us))
                    .add("msvc_ok", jbool(base_ok))
                    .add("rows", srows.str())
                    .add("passed", jbool(spmv_ok));
            }
            mc_json.add("workers", jnum(uint64_t(pool.size())))
                .add("logical_cpus", cpus.str())
                .add("hybrid", jbool(pool.hybrid()))
                .add("thread_counts", [&] {
                    JArr a;
                    for (size_t t : tcounts) a.add(jnum(uint64_t(t)));
                    return a.str();
                }())
                .add("soft_ramp", JObj()
                                      .add("enabled", jbool(ramp.enabled))
                                      .add("step_us", jnum(ramp.step_us))
                                      .add("initial_cores", jnum(uint64_t(ramp.initial_cores)))
                                      .str())
                .add("gemm_mt", gemm_mt_json.str())
                .add("spmv_mt", spmv_mt_json.str());
        }
        mc_json.add("passed", jbool(mc_ok));
    }
    all_ok &= mc_ok;

    const auto end = thermal.sample();
    say("");
    say("  [thermal] end: core {:.3f} GHz (drift {:+.2f}% vs start), TSC/wall dev {:.3f}% -> {}", end.core_ghz, -end.drop * 100,
        end.tsc_wall_dev * 100, end.throttling ? "THROTTLING SUSPECTED" : "stable");
    say("");
    say("  filter_gt_f32 bake-off (median ns; lower is better):");
    say("   {:<4} {:>5}  {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}", "lvl", "sel", "v01", "c1", "a1", "default",
        "msvc_prec", "msvc_fast", "msvc_brls");
    for (const Summary& s : summary) {
        auto get = [&](std::string_view k) {
            for (const auto& [key, ns] : s.ns) {
                if (key == k) return ns;
            }
            return 0.0;
        };
        say("   {:<4} {:>4.0f}%  {:>10.1f} {:>10.1f} {:>10.1f} {:>10.1f} {:>10.1f} {:>10.1f} {:>10.1f}", s.level, s.sel * 100,
            get("v01"), get("c1"), get("a1"), get("default"), get("msvc_precise"), get("msvc_fast"), get("msvc_branchless"));
    }
    say("  notes: 'vs dflt' = row median / reference (first) row median (>1 means the reference is faster); candidates are");
    say("         timed block-interleaved (50 rounds). core cycles = TSC ticks x (probe core GHz / TSC GHz); timer overhead");
    say("         subtracted; every call goes through its gate/ABI. work/cyc = FLOP per core cycle (dot) or elements per core");
    say("         cycle (filter). Correctness: dot vs exact sum with gamma_k*sum|a*b| bound (jot k=ceil(N/32)+8, msvc k=N);");
    say("         filter outputs must be bit-identical to the scalar reference.");
    say("RESULT: {}", all_ok ? "ALL CHECKS PASSED" : "CHECK FAILURES");

    if (json) {
        JArr units;
        auto unit_json = [&](const Pipeline& P, std::string_view key, std::string_view role, std::string_view label) {
            return JObj()
                .add("key", jstr(key))
                .add("role", jstr(role))
                .add("label", jstr(label))
                .add("unit", jstr(P.kernel.unit_name))
                .add("file", jstr(P.path))
                .add("template", jstr(P.kernel.template_name))
                .add("verdict", jstr(P.ok() ? "VERIFIED" : "REJECTED"))
                .add("code_size", jnum(P.cert.code_size))
                .add("inst_count", jnum(P.cert.inst_count))
                .add("sha256_code", jstr(to_hex(P.cert.sha256_code)))
                .add("cert_digest", jstr(to_hex(P.cert.cert_digest)))
                .add("ir_merkle_root", jstr(to_hex(P.merkle)))
                .add("hot_loop_offset", jnum(uint64_t(P.kernel.hot_loop_offset)))
                .add("hot_loop_bytes", jnum(uint64_t(P.kernel.hot_loop_bytes)))
                .add("loops", loops_json(P.kernel))
                .add("regime_plan", P.kernel.regime_plan.empty() ? std::string("null") : jstr(P.kernel.regime_plan))
                .add("hybrid_verdict", jstr(hybrid.at(&P).verdict()))
                .add("hybrid", hybrid_brief_json(hybrid.at(&P)))
                .str();
        };
        units.add(unit_json(dot, "dot_f32", "default", "jot dot_f32"));
        JArr wave_units;
        for (const auto& w : W) {
            wave_units.add(JObj()
                               .add("key", jstr(w.key))
                               .add("file", jstr(w.P.path))
                               .add("lowering", jstr(w.P.irc.contract.lowering))
                               .add("abi", jstr(abi::abi_name(w.P.kernel.abi)))
                               .add("verdict", jstr(w.P.ok() ? "VERIFIED" : "REJECTED"))
                               .add("code_size", jnum(w.P.cert.code_size))
                               .add("inst_count", jnum(w.P.cert.inst_count))
                               .add("sha256_code", jstr(to_hex(w.P.cert.sha256_code)))
                               .add("cert_digest", jstr(to_hex(w.P.cert.cert_digest)))
                               .add("ir_merkle_root", jstr(to_hex(w.P.merkle)))
                               .add("provenance_count", jnum(uint64_t(w.P.kernel.provenance.size())))
                               .add("provenance_matches_tcb", jbool(w.P.provenance_ok))
                               .add("register_allocation", jstr(w.P.kernel.ra_summary))
                               .add("loops", loops_json(w.P.kernel))
                               .add("hybrid_verdict", jstr(hybrid.at(&w.P).verdict()))
                               .add("hybrid", hybrid_brief_json(hybrid.at(&w.P)))
                               .str());
        }
        for (const auto& v : F) {
            const std::string_view role = v.is_default ? "default" : std::string_view(v.key) == "v01" ? "baseline" : "candidate";
            units.add(unit_json(v.P, v.key, role, v.label));
        }
        units.add(unit_json(gemm, "gemm_micro_6x16_f32", "gemm", "jot gemm_micro_6x16_f32 (6x16 AVX2/FMA, abi.spill_frame)"));
        units.add(unit_json(aot, "axpy_f32_aot", "aot_nt", "jot axpy_f32_aot (AOT L1 / prefetch / vmovntps DRAM streaming + sfence)"));
        for (const auto& g : N21) units.add(unit_json(g.P, g.key, "phase2_1", std::format("jot {} (generic @wave, ffi_call_wave_generic)", g.key)));
        for (const auto& g : N22) units.add(unit_json(g.P, g.key, "phase2_2", std::format("jot {} ({}, ffi_call_wave_generic)", g.key, g.construct)));
        uint64_t certified = 0;
        for (const auto& [P, h] : hybrid) certified += P->ok() ? 1 : 0;
        // "phase2_3" keeps reporting the corpus through Phase 2.3 (every unit except the Phase 2.4 capability units);
        // the whole corpus (including Phase 2.4) is reported at the top level and in "phase2_4".
        uint64_t p23_corpus = 0, p23_certified = 0;
        for (const auto& [P, h] : hybrid) {
            if (std::ranges::any_of(N24, [&](const P24Unit& q) { return &q.P == P; })) continue;
            ++p23_corpus;
            p23_certified += P->ok() ? 1 : 0;
        }
        JObj doc;
        doc.add("schema", jstr("jot.bench/1"))
            .add("tool", jstr("jot bench"))
            .add("milestone", jstr("0.1.1"))
            .add("phase", jstr("2.1C"))
            .add("target", jstr(kHostSiliconTarget))
            .add("host", JObj()
                             .add("cpu_brand", jstr(cpu_brand()))
                             .add("logical_cpu", jnum(pin->logical_processor()))
                             .add("efficiency_class", jnum(pin->efficiency_class()))
                             .add("smt", jbool(pin->smt()))
                             .add("hybrid", jbool(pin->hybrid()))
                             .add("pcores", jnum(pin->pcore_count()))
                             .add("ecores", jnum(pin->ecore_count()))
                             .str())
            .add("timer", JObj()
                              .add("method", jstr("lfence;rdtscp, overhead-subtracted, migration-checked, block-interleaved"))
                              .add("overhead_ticks", jnum(timer.overhead()))
                              .add("tsc_ghz", jnum(timer.tsc_ghz()))
                              .add("tsc_calibration_drift", jnum(timer.tsc_ghz_drift()))
                              .add("interleave_rounds", jnum(50))
                              .str())
            .add("arena", JObj()
                              .add("bytes", jnum(uint64_t(arena->size())))
                              .add("locked", jbool(arena->locked()))
                              .add("quota_bytes", jnum(arena->quota()))
                              .add("avail_phys_bytes", jnum(arena->avail_phys()))
                              .str())
            .add("thermal", JObj()
                                .add("baseline_core_ghz", jnum(thermal.baseline_core_ghz()))
                                .add("start_core_ghz", jnum(start_reading.core_ghz))
                                .add("end_core_ghz", jnum(end.core_ghz))
                                .add("end_drift", jnum(-end.drop))
                                .add("end_tsc_wall_dev", jnum(end.tsc_wall_dev))
                                .add("throttling", jbool(end.throttling))
                                .str())
            .add("correctness", JObj()
                                    .add("checks", jnum(uint64_t(checks)))
                                    .add("passed", jnum(uint64_t(checks - fails)))
                                    .add("failed", jnum(uint64_t(fails)))
                                    .add("filter_lowerings", jnum(uint64_t(std::size(F))))
                                    .str())
            .add("default_filter", JObj()
                                       .add("template", jstr(def.P.kernel.template_name))
                                       .add("regime_plan", jstr(def.P.kernel.regime_plan))
                                       .str())
            .add("units", units.str())
            .add("certified", JObj()
                                  .add("units", jnum(uint64_t(hybrid.size())))
                                  .add("verified", jnum(certified))
                                  .add("verdict", jstr(certified == hybrid.size() ? "VERIFIED" : "REJECTED"))
                                  .str())
            .add("hybrid_verify", hybrid_summary_json(hybrid))
            .add("levels", levels_json.str())
            .add("wave", JObj()
                             .add("slice", jstr("phase1.1A"))
                             .add("units", wave_units.str())
                             .add("dense", wave_dense_json.str())
                             .add("sparse", wave_sparse_json.str())
                             .str())
            .add("silicon_probe", profile_json(*prof))
            .add("superopt", superopt_json(*so, recertified, &winner_hybrid))
            .add("gemm", JObj()
                             .add("slice", jstr("phase1.2B"))
                             .add("unit", jstr("gemm_micro_6x16_f32"))
                             .add("schedule", schedule_json(so->winner))
                             .add("plan", jstr(schedule_str(so->winner)))
                             .add("sha256_code", jstr(to_hex(winner_cert.sha256_code)))
                             .add("cert_digest", jstr(to_hex(winner_cert.cert_digest)))
                             .add("hybrid_verdict", jstr(winner_hybrid.verdict()))
                             .add("mc", jnum(uint64_t(prof->gemm_mc)))
                             .add("kc", jnum(uint64_t(prof->gemm_kc)))
                             .add("nc", jnum(uint64_t(prof->gemm_nc)))
                             .add("elements_checked", jnum(gemm_elems_checked))
                             .add("baselines", jstr("msvc /O2 /Oi /arch:AVX2: precise = ikj /fp:precise; fast = ikj /fp:fast + fp_contract(on); "
                                                    "blocked_fast = 64x64x64 cache-blocked ikj /fp:fast + fp_contract(on)"))
                             .add("shapes", gemm_shapes_json.str())
                             .str())
            .add("aot_nt", JObj()
                               .add("slice", jstr("phase2.2C"))
                               .add("unit", jstr("axpy_f32_aot"))
                               .add("template", jstr(aot.kernel.template_name))
                               .add("regime_plan", jstr(aot.kernel.regime_plan))
                               .add("uses_nt_stores", jbool(aot.cert.uses_nt_stores))
                               .add("cert_digest", jstr(to_hex(aot.cert.cert_digest)))
                               .add("hybrid_verdict", jstr(hybrid.at(&aot).verdict()))
                               .add("l1_max_n", jnum(templates::kAxpyAotL1MaxN))
                               .add("l2_max_n", jnum(templates::kAxpyAotL2MaxN))
                               .add("allocation", jstr("64 B-aligned _aligned_malloc outside the LockedArena"))
                               .add("baselines", jstr("wave = @wave axpy_f32 (uop.lower); msvc /O2 /Oi /arch:AVX2 precise / fast + fp_contract(on)"))
                               .add("sizes", aot_json.str())
                               .add("passed", jbool(aot_all_ok))
                               .str())
            .add("phase2_1", JObj()
                                 .add("slice", jstr("phase2.1C"))
                                 .add("type_system", jstr("@type struct / enum layouts (jot_types.hpp), f64 / u8 / u64 scalars, v<4,f64>"))
                                 .add("gate", jstr("ffi_call_wave_generic (IrContract-derived: arity, kinds, layout elem sizes, align, lengths, disjoint, FTZ/DAZ)"))
                                 .add("hybrid_schema", jstr(kHybridVerifierSchema))
                                 .add("units", p21_units_json.str())
                                 .add("checks", jnum(uint64_t(p21_checks_total)))
                                 .add("failed", jnum(uint64_t(p21_fails_total)))
                                 .add("baselines", jstr("msvc /O2 /Oi /arch:AVX2: precise = /fp:precise (strict sequential); fast = /fp:fast + "
                                                        "fp_contract(on); fnv1a is integer-only (one baseline); vec3 uses the @wave fma order"))
                                 .add("timing", jstr("block-interleaved lfence;rdtscp medians; jot timed through the gate on every call, "
                                                     "gate_n0_ns = gate + call at N=0 on the same (mapped) regions; NULL N=0 calls are only checked, not timed: masked-off vmaskmovpd lanes at an unmapped address take a fault-suppression microcode assist"))
                                 .add("benchmarks", p21_bench_json.str())
                                 .add("passed", jbool(p21_ok))
                                 .str())
            .add("phase2_2", JObj()
                                 .add("slice", jstr("phase2.2C"))
                                 .add("constructs", jstr("wave.while + proof.terminates(max_steps), wave.if / wave.else, wave.switch / case / default, "
                                                         "udiv / urem / sdiv / srem.checked, abi.spill_frame(auto), @module + @fn + call.direct"))
                                 .add("gate", jstr("ffi_call_wave_generic (IrContract-derived; spill-frame / call-graph certificates bound to the contract)"))
                                 .add("cert_schema", jstr(kCertSchema))
                                 .add("hybrid_schema", jstr(kHybridVerifierSchema))
                                 .add("units", p22_units_json.str())
                                 .add("checks", jnum(uint64_t(p22_checks_total)))
                                 .add("failed", jnum(uint64_t(p22_fails_total)))
                                 .add("baselines", jstr("msvc /O2 /Oi /arch:AVX2 /fp:precise: exact C++ reference semantics of each @axiom contract "
                                                        "(lower-bound search, switch interpreter with checked division, @wave-order fma moments, "
                                                        "mix_u64 hash pipeline)"))
                                 .add("timing", jstr("block-interleaved lfence;rdtscp medians; jot timed through the gate on every call, "
                                                     "gate_n0_ns = gate + call at N=0 on the same regions"))
                                 .add("benchmarks", p22_bench_json.str())
                                 .add("passed", jbool(p22_ok))
                                 .str())
            .add("multicore", mc_json.str())
            .add("arm64_cross_isa", JObj()
                                        .add("target", jstr(kArm64Target))
                                        .add("units", jnum(uint64_t(std::size(kArmUnits))))
                                        .add("verified", jnum(uint64_t(arm_verified)))
                                        .add("results", arm_json.str())
                                        .add("passed", jbool(arm_verified == std::size(kArmUnits)))
                                        .str())
            .add("phase2_3", JObj()
                                 .add("slice", jstr("phase2.3C"))
                                 .add("containers", jstr("Vec<u64> filtered push, Str UTF-8 validate + search, HashMap<u64,u64> batch insert / lookup / "
                                                         "erase, RingBuf<u64> batch enqueue / dequeue, in-place Shell sort"))
                                 .add("runtime", jstr("jot_stdlib.hpp handles over ScopedVaArena + ArenaScope (VA-reserved, guard-paged, scope-rewound)"))
                                 .add("gate", jstr("ffi_call_wave_generic (IrContract-derived: arena liveness, exclusive borrows, proof.pow2, "
                                                   "arena.reserve_va, align, lengths, disjoint)"))
                                 .add("cert_schema", jstr(kCertSchema))
                                 .add("hybrid_schema", jstr(kHybridVerifierSchema))
                                 .add("units", p23_units_json.str())
                                 .add("certified", JObj()
                                                       .add("units", jnum(p23_corpus))
                                                       .add("verified", jnum(p23_certified))
                                                       .add("verdict", jstr(p23_certified == p23_corpus ? "VERIFIED" : "REJECTED"))
                                                       .str())
                                 .add("safety", p23_safety_json.str())
                                 .add("safety_checks", jnum(uint64_t(p23_safety)))
                                 .add("checks", jnum(uint64_t(p23_checks)))
                                 .add("failed", jnum(uint64_t(p23_fails)))
                                 .add("baselines", jstr("std::vector<u64> (reserve + push_back), strict UTF-8 validator + std::string_view::find, "
                                                        "std::unordered_map<u64,u64> (reserve), std::deque<u64>, std::sort; same inputs, exact "
                                                        "correctness checks"))
                                 .add("timing", jstr("block-interleaved lfence;rdtscp medians; jot timed through the gate on every call, "
                                                     "gate_n0_ns = the same handle call with an empty batch"))
                                 .add("benchmarks", p23_bench_json.str())
                                 .add("radix_sort", radix_json.str())
                                 .add("passed", jbool(p23_ok))
                                 .str())
            .add("phase2_4", JObj()
                                 .add("slice", jstr("phase2.4C"))
                                 .add("capabilities", jstr("@cap.grant(stdio, fs_read, fs_write, clock, args, watchdog); cap.* ops lowered to "
                                                           "`mov ecx, <CapOpId>; call __jot_cap_gate` (24-byte gate, sealed read-only dispatch slot)"))
                                 .add("runtime", jstr("ffi_call_wave_supervised: host CapPolicy (allowed caps, fs sandbox root, io quotas, captured stdio) "
                                                      "+ SupervisoryWatchdog (deadline / ManualCancel / quota) via KernelCtx::watchdog_flag"))
                                 .add("cert_schema", jstr(kCertSchema))
                                 .add("hybrid_schema", jstr(kHybridVerifierSchema))
                                 .add("cache_schema", jstr("JOT-CACHE/6"))
                                 .add("units", p24_units_json.str())
                                 .add("units_passed", jnum(uint64_t(p24_units_passed)))
                                 .add("certified", JObj()
                                                       .add("units", jnum(uint64_t(hybrid.size())))
                                                       .add("verified", jnum(p24_certified))
                                                       .add("verdict", jstr(p24_certified == hybrid.size() ? "VERIFIED" : "REJECTED"))
                                                       .str())
                                 .add("checks", p24_checks_json.str())
                                 .add("checks_total", jnum(uint64_t(p24_checks)))
                                 .add("failed", jnum(uint64_t(p24_fails)))
                                 .add("watchdog_poll_overhead", p24_poll_json)
                                 .add("timing", jstr("block-interleaved lfence;rdtscp medians; every call through ffi_call_wave_supervised"))
                                 .add("benchmarks", p24_bench_json.str())
                                 .add("passed", jbool(p24_ok))
                                 .str())
            .add("phase2_5", p25_json.str())
            .add("phase_s1", s1_json.str())
            .add("phase_s2", s2_json.str())
            .add("phase_s3", s3_json.str())
            .add("result", jstr(all_ok ? "ALL CHECKS PASSED" : "CHECK FAILURES"));
        jot_io::println("{}", doc.str());
    }
    return all_ok ? 0 : 3;
}

// =====================================================================================
// Phase 4.2: jot bench --gpu
// =====================================================================================
// Every GPU-native kernel and cross-ISA unit is compiled and JOT-PTX-CERT/1-certified, then run on the deterministic
// CTA/warp emulator and checked bit for bit against a reference: the Stage 0 CPU JIT of the same unit (for
// gpu_rigid_step_f32: the Phase 4.1 rt_rigid_step_f32), or an exact C++ model of the kernel's IEEE operation order.
// With a CUDA driver the same cases run live (CudaKernel::load_verified_ptx -> cuLaunchKernel) and must match the
// emulator bit for bit; then CUevent timings and a GpuRtBridge -> RtTripleBuffer frame loop.
namespace gpu_bench {

struct Arg {
    enum K { U64, F32, RO, RW } k = U64;
    uint64_t u = 0;
    float f = 0;
    std::vector<float> v;
    static Arg u64(uint64_t x) { return {U64, x, 0, {}}; }
    static Arg f32(float x) { return {F32, 0, x, {}}; }
    static Arg ro(std::vector<float> x) { return {RO, 0, 0, std::move(x)}; }
    static Arg rw(std::vector<float> x) { return {RW, 0, 0, std::move(x)}; }
};
using Args = std::vector<Arg>;

struct Out {
    bool ok = false;
    std::string err;
    std::vector<std::vector<float>> rw;  // writable regions after the run, in parameter order
};

Out failed(std::string why) {
    Out o;
    o.err = std::move(why);
    return o;
}

std::vector<float> rnd(size_t n, uint64_t seed, float lo = -1.0f, float hi = 1.0f) {
    uint64_t st = seed * 0x9E3779B97F4A7C15ull + 1;
    std::vector<float> v(n);
    for (float& x : v) {
        uint64_t z = (st += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        x = lo + (hi - lo) * float(double(z >> 40) * 0x1.0p-24);
    }
    return v;
}

Out run_emu(const PtxBuildResult& b, Args a) {
    std::vector<PtxEmuArg> e;
    for (Arg& x : a) {
        if (x.k == Arg::U64) e.push_back(PtxEmuArg::u64(x.u));
        else if (x.k == Arg::F32) e.push_back(PtxEmuArg::f32(x.f));
        else if (x.k == Arg::RO) e.push_back(PtxEmuArg::region(std::span<const float>(x.v)));
        else e.push_back(PtxEmuArg::region(std::span<float>(x.v)));
    }
    auto L = ptx_launch_dims(b, std::span<const PtxEmuArg>(e));
    if (!L) return failed(L.error());
    const PtxEmuResult r = emulate_ptx_grid(b.cert, b.ptx, *L, std::span<const PtxEmuArg>(e));
    if (!r.ok) return failed(r.code + ": " + r.message);
    Out o;
    o.ok = true;
    for (Arg& x : a) {
        if (x.k == Arg::RW) o.rw.push_back(std::move(x.v));
    }
    return o;
}

Out run_cpu(const Pipeline& P, const ExecutableUnit& u, Args a) {
    std::vector<AlignedBuf> bufs;
    std::vector<GenericArg> g;
    bufs.reserve(a.size());
    for (Arg& x : a) {
        if (x.k == Arg::U64) {
            g.push_back(GenericArg::u64(x.u));
        } else if (x.k == Arg::F32) {
            g.push_back(GenericArg::f32(x.f));
        } else {
            AlignedBuf& b = bufs.emplace_back(x.v.size() * sizeof(float), 64);
            if (!x.v.empty()) std::memcpy(b.p, x.v.data(), x.v.size() * sizeof(float));
            g.push_back(x.k == Arg::RO ? GenericArg::region(b.as<const float>(), x.v.size(), 64) : GenericArg::region_mut(b.as<float>(), x.v.size(), 64));
        }
    }
    auto r = ffi_call_wave_generic(u, P.irc.contract, std::span<const GenericArg>(g));
    if (!r) return failed(r.error());
    Out o;
    o.ok = true;
    size_t bi = 0;
    for (const Arg& x : a) {
        if (x.k != Arg::RO && x.k != Arg::RW) continue;
        const AlignedBuf& b = bufs[bi++];
        if (x.k == Arg::RW) {
            std::vector<float> v(x.v.size());
            if (!v.empty()) std::memcpy(v.data(), b.p, v.size() * sizeof(float));
            o.rw.push_back(std::move(v));
        }
    }
    return o;
}

// Live CUDA run; reps > 0: also the median kernel time over `reps` CUevent-timed launches (outputs from the first launch).
Out run_cuda(const PtxBuildResult& b, const CudaKernel& k, const Args& a, int reps = 0, double* median_ms = nullptr) {
    std::vector<CudaBuffer<float>> bufs;
    std::vector<CudaArg> ca;
    std::vector<PtxEmuArg> dims;
    for (const Arg& x : a) {
        if (x.k == Arg::U64) {
            ca.push_back(CudaArg::u64(x.u));
            dims.push_back(PtxEmuArg::u64(x.u));
        } else if (x.k == Arg::F32) {
            ca.push_back(CudaArg::f32(x.f));
            dims.push_back(PtxEmuArg::f32(x.f));
        } else {
            auto buf = CudaBuffer<float>::from(std::span<const float>(x.v));
            if (!buf) return failed(buf.error());
            ca.push_back(CudaArg::buffer(*buf));
            dims.push_back(PtxEmuArg::u64(0));
            bufs.push_back(std::move(*buf));
        }
    }
    auto L = ptx_launch_dims(b, std::span<const PtxEmuArg>(dims));
    if (!L) return failed(L.error());
    auto st = CudaStream::create();
    if (!st) return failed(st.error());
    if (auto r = k.launch(*L, std::span<const CudaArg>(ca), st->get()); !r) return failed(r.error());
    if (auto r = st->synchronize(); !r) return failed(r.error());
    Out o;
    size_t bi = 0;
    for (const Arg& x : a) {
        if (x.k != Arg::RO && x.k != Arg::RW) continue;
        const CudaBuffer<float>& buf = bufs[bi++];
        if (x.k == Arg::RW) {
            std::vector<float> v(x.v.size());
            if (auto r = buf.download(std::span<float>(v)); !r) return failed(r.error());
            o.rw.push_back(std::move(v));
        }
    }
    if (reps > 0 && median_ms) {
        auto e0 = CudaEvent::create();
        auto e1 = CudaEvent::create();
        if (!e0) return failed(e0.error());
        if (!e1) return failed(e1.error());
        std::vector<double> ms;
        for (int i = 0; i < reps + 3; ++i) {
            if (auto r = e0->record(st->get()); !r) return failed(r.error());
            if (auto r = k.launch(*L, std::span<const CudaArg>(ca), st->get()); !r) return failed(r.error());
            if (auto r = e1->record(st->get()); !r) return failed(r.error());
            if (auto r = e1->synchronize(); !r) return failed(r.error());
            auto t = e1->elapsed_ms_since(*e0);
            if (!t) return failed(t.error());
            if (i >= 3) ms.push_back(*t);  // 3 warm-up launches
        }
        std::sort(ms.begin(), ms.end());
        *median_ms = ms[ms.size() / 2];
    }
    o.ok = true;
    return o;
}

// first bit difference between two runs ("" when identical)
std::string diff(const Out& x, const Out& y) {
    if (!x.ok) return "lhs failed: " + x.err;
    if (!y.ok) return "rhs failed: " + y.err;
    if (x.rw.size() != y.rw.size()) return "output count differs";
    for (size_t r = 0; r < x.rw.size(); ++r) {
        if (x.rw[r].size() != y.rw[r].size()) return std::format("output {} size differs", r);
        for (size_t i = 0; i < x.rw[r].size(); ++i) {
            if (std::bit_cast<uint32_t>(x.rw[r][i]) != std::bit_cast<uint32_t>(y.rw[r][i])) {
                return std::format("output {}[{}]: {:a} vs {:a}", r, i, x.rw[r][i], y.rw[r][i]);
            }
        }
    }
    return {};
}
// Phase 4.2.5: largest |x - y| of two runs of a bounded_reassoc unit whose PTX uses ex2.approx (the SFU result is within
// 2 ulp of the emulator's model, not bit-identical); "" when every output is within `tol`
std::string diff_tol(const Out& x, const Out& y, double tol, double* worst = nullptr) {
    if (!x.ok) return "lhs failed: " + x.err;
    if (!y.ok) return "rhs failed: " + y.err;
    if (x.rw.size() != y.rw.size()) return "output count differs";
    double w = 0;
    std::string first;
    for (size_t r = 0; r < x.rw.size(); ++r) {
        if (x.rw[r].size() != y.rw[r].size()) return std::format("output {} size differs", r);
        for (size_t i = 0; i < x.rw[r].size(); ++i) {
            const double d = std::fabs(double(x.rw[r][i]) - double(y.rw[r][i]));
            if (!(d <= tol) && first.empty()) first = std::format("output {}[{}]: {:a} vs {:a} (|diff| {:.3e} > {:.0e})", r, i, x.rw[r][i], y.rw[r][i], d, tol);
            if (d == d) w = std::max(w, d);
        }
    }
    if (worst) *worst = w;
    return first;
}
size_t elems(const Out& o) {
    size_t n = 0;
    for (const auto& v : o.rw) n += v.size();
    return n;
}

// ---- exact C++ models of the GPU-native kernels (same IEEE operation order) ----
Out ref_gemm(uint64_t M, uint64_t N, uint64_t K, const std::vector<float>& A, const std::vector<float>& B) {
    std::vector<float> C(M * N);
    for (uint64_t i = 0; i < M; ++i) {
        for (uint64_t j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (uint64_t k0 = 0; k0 < K; k0 += 16) {
                for (uint64_t k = k0; k < k0 + 16; ++k) acc = std::fma(k < K ? A[i * K + k] : 0.0f, k < K ? B[k * N + j] : 0.0f, acc);
            }
            C[i * N + j] = acc;
        }
    }
    Out o;
    o.ok = true;
    o.rw.push_back(std::move(C));
    return o;
}
void warp_bfly_sum(float (&v)[32]) {
    for (int off = 16; off >= 1; off >>= 1) {
        float n[32];
        for (int l = 0; l < 32; ++l) n[l] = v[l] + v[l ^ off];
        std::copy(n, n + 32, v);
    }
}
Out ref_reduce(uint64_t N, const std::vector<float>& X, std::vector<float> out) {
    // Phase 4.2.5: 1024 elements per CTA, thread t sums X[i], X[i + 256], X[i + 512], X[i + 768] (i = 1024 b + t) left to right
    auto x = [&](uint64_t i) { return i < N ? X[i] : 0.0f; };
    for (uint64_t b = 0; b < (N + 1023) / 1024; ++b) {
        float ws[32] = {};
        for (int w = 0; w < 8; ++w) {
            float v[32];
            for (int l = 0; l < 32; ++l) {
                const uint64_t i = b * 1024 + uint64_t(w) * 32 + uint64_t(l);
                v[l] = ((x(i) + x(i + 256)) + x(i + 512)) + x(i + 768);
            }
            warp_bfly_sum(v);
            ws[w] = v[0];
        }
        warp_bfly_sum(ws);  // lanes >= 8 contribute 0
        out[b] = ws[0];
    }
    Out o;
    o.ok = true;
    o.rw.push_back(std::move(out));
    return o;
}
// Phase 4.5: exact model of gpu_physics_broadphase_f32 (IEEE operation order of the kernel, no contraction): Jacobi
// all-pairs sphere repulsion in ascending j (the CTA tiles visit j in order; out-of-range tile slots never hit), then
// gravity on y, damping, symplectic Euler and the reflecting box [r, W - r]. P / V / P' / V' are three SoA planes.
void ref_broadphase_step(uint64_t N, const std::vector<float>& P, const std::vector<float>& V, std::vector<float>& Po, std::vector<float>& Vo,
                         const std::vector<float>& prm) {
    const float dt = prm[0], gy = prm[1], dm = prm[2], wd = prm[3], rad = prm[4], stf = prm[5], re = prm[6];
    const float eps = 0.000000001f, dia = rad + rad, r2 = dia * dia, kdt = stf * dt, gyd = gy * dt, hi = wd - rad;
    for (uint64_t i = 0; i < N; ++i) {
        float a[3] = {0.0f, 0.0f, 0.0f};
        for (uint64_t j = 0; j < N; ++j) {
            const float dx = P[i] - P[j], dy = P[N + i] - P[N + j], dz = P[2 * N + i] - P[2 * N + j];
            const float q0 = dx * dx, q1 = dy * dy, q2 = dz * dz;
            const float q3 = q0 + q1;
            const float d2 = q3 + q2;
            if (!(j != i && d2 < r2 && eps < d2)) continue;
            const float dd = std::sqrt(d2);
            const float ov = dia - dd;
            const float fo = kdt * ov;
            const float sc = fo / std::fmax(dd, eps);
            const float f[3] = {dx * sc, dy * sc, dz * sc};
            for (int c = 0; c < 3; ++c) a[c] = a[c] + f[c];
        }
        for (uint64_t c = 0; c < 3; ++c) {
            float u = V[c * N + i] + a[c];
            if (c == 1) u = u + gyd;
            const float w = u * dm;
            const float m = w * dt;
            const float q = P[c * N + i] + m;
            const float b = w * re;
            const float s = q < rad ? b : w;
            Vo[c * N + i] = hi < q ? b : s;
            Po[c * N + i] = std::fmin(std::fmax(q, rad), hi);
        }
    }
}
Out ref_broadphase(uint64_t N, const std::vector<float>& P, const std::vector<float>& V, const std::vector<float>& prm) {
    Out o;
    o.ok = true;
    o.rw.assign(2, std::vector<float>(3 * N));
    ref_broadphase_step(N, P, V, o.rw[0], o.rw[1], prm);
    return o;
}
// fexp.fast of a bounded_reassoc GPU unit (Phase 4.2.5): clamp, * log2(e), ex2.approx (the emulator's deterministic model)
float exp_sfu_ref(float x) {
    auto F = [](uint32_t u) { return std::bit_cast<float>(u); };
    const float c = std::fmin(std::fmax(x, F(0xC2AEAC4Fu)), F(0x42B17217u));
    return ptx_detail::ptx_ex2_approx_model(c * F(0x3FB8AA3Bu));
}
// exact model of the kernel; *max_err = max |O - softmax(Q K^T / sqrt(D)) V| against a double-precision evaluation
Out ref_flash(uint64_t Nq, uint64_t Nkv, uint64_t D, const std::vector<float>& Q, const std::vector<float>& K, const std::vector<float>& V, double* max_err) {
    std::vector<float> O(Nq * D);
    const float scale = 1.0f / std::sqrt(float(int32_t(D)));
    double worst = 0;
    for (uint64_t i = 0; i < Nq; ++i) {
        float m = -3.4028234e38f, l = 0.0f, a0[32] = {}, a1[32] = {};
        for (uint64_t j = 0; j < Nkv; ++j) {
            float pd[32];
            for (uint64_t lane = 0; lane < 32; ++lane) {
                const bool i0 = lane < D, i1 = lane + 32 < D;
                const float q0 = i0 ? Q[i * D + lane] : 0.0f, q1 = i1 ? Q[i * D + lane + 32] : 0.0f;
                const float k0 = i0 ? K[j * D + lane] : 0.0f, k1 = i1 ? K[j * D + lane + 32] : 0.0f;
                const float prod = q0 * k0;
                pd[lane] = std::fma(q1, k1, prod);
            }
            warp_bfly_sum(pd);
            const float sc = pd[0] * scale, mn = std::fmax(m, sc);
            const float al = exp_sfu_ref(m - mn), p = exp_sfu_ref(sc - mn);
            l = std::fma(l, al, p);
            for (uint64_t lane = 0; lane < 32; ++lane) {
                const float v0 = lane < D ? V[j * D + lane] : 0.0f, v1 = lane + 32 < D ? V[j * D + lane + 32] : 0.0f;
                const float x0 = a0[lane] * al, x1 = a1[lane] * al;
                a0[lane] = std::fma(p, v0, x0);
                a1[lane] = std::fma(p, v1, x1);
            }
            m = mn;
        }
        std::vector<double> sc(Nkv);
        double mx = -1e300, den = 0;
        for (uint64_t j = 0; j < Nkv; ++j) {
            double dot = 0;
            for (uint64_t d = 0; d < D; ++d) dot += double(Q[i * D + d]) * double(K[j * D + d]);
            sc[j] = dot / std::sqrt(double(D));
            mx = std::max(mx, sc[j]);
        }
        for (double x : sc) den += std::exp(x - mx);
        for (uint64_t d = 0; d < D; ++d) {
            O[i * D + d] = l > 0.0f ? (d < 32 ? a0[d] : a1[d - 32]) / l : 0.0f;
            double num = 0;
            for (uint64_t j = 0; j < Nkv; ++j) num += std::exp(sc[j] - mx) * double(V[j * D + d]);
            worst = std::max(worst, std::fabs(double(O[i * D + d]) - num / den));
        }
    }
    if (max_err) *max_err = worst;
    Out o;
    o.ok = true;
    o.rw.push_back(std::move(O));
    return o;
}

struct Unit {
    std::string rel, key;
    bool native = false;
    std::optional<PtxBuildResult> b;
    std::string error;
    double compile_us = 0;
    bool deterministic = false;
    std::optional<Pipeline> cpu;  // Stage 0 CPU pipeline (cross-ISA units)
    ExecutableUnit cpu_u;
    std::optional<CudaKernel> k;
    std::string k_error;
    Unit(std::string r, std::string k_, bool n) : rel(std::move(r)), key(std::move(k_)), native(n) {}
};

struct Case {
    std::string unit, shape, reference;
    bool emu_ok = false, cuda_run = false, cuda_ok = false;
    bool approx = false;        // Phase 4.2.5: the PTX uses ex2.approx: live CUDA is compared within 1e-5, not bit for bit
    double cuda_max_diff = 0;   // largest |live - emulator| of an approx unit
    size_t elements = 0;
    std::string detail;
};

}  // namespace gpu_bench

int cmd_bench_gpu(const std::filesystem::path& examples, bool json) {
    using namespace gpu_bench;
    g_json = json;
    const std::filesystem::path root = examples.parent_path().empty() ? std::filesystem::path(".") : examples.parent_path();
    const CudaDriver& drv = CudaDriver::instance();
    say("jot bench --gpu  (Phase 4.2: {} PTX backend, deterministic CTA/warp emulator, live CUDA driver)", kPtxCertSchema);
    if (drv.available()) {
        const CudaDeviceInfo& d = drv.device();
        say("  [cuda]   LIVE via {}: {} ({}), {} SMs, {} MiB, driver {}.{}, {} threads/block, {} B shared/block", drv.library(), d.name, d.sm(), d.sm_count,
            d.total_mem >> 20, d.driver_version / 1000, (d.driver_version % 1000) / 10, d.max_threads_per_block, d.max_shared_per_block);
    } else {
        say("  [cuda]   unavailable ({}): emulator-only run", drv.status());
    }
    std::vector<Unit> U;
    U.emplace_back("kernels/gpu_gemm_f32.jots", "gpu_gemm_f32", true);
    U.emplace_back("kernels/gpu_flash_attn_f32.jots", "gpu_flash_attn_f32", true);
    U.emplace_back("kernels/gpu_rigid_step_f32.jots", "gpu_rigid_step_f32", true);
    U.emplace_back("kernels/gpu_reduce_sum_f32.jots", "gpu_reduce_sum_f32", true);
    U.emplace_back("kernels/gpu_physics_broadphase_f32.jots", "gpu_physics_broadphase_f32", true);
    U.emplace_back("examples/axpy_f32.jots", "axpy_f32", false);
    U.emplace_back("kernels/rt_pid_control_f32.jots", "rt_pid_control_f32", false);
    U.emplace_back("kernels/rt_rigid_step_f32.jots", "rt_rigid_step_f32", false);
    U.emplace_back("kernels/triad_nt_f32.jots", "triad_nt_f32", false);
    bool all_ok = true;
    JArr units_j;
    for (Unit& u : U) {
        const std::filesystem::path path = root / u.rel;
        auto ir = load_jots_with_imports(path);
        if (!ir) {
            u.error = std::format("parse error: {}", ir.error().str());
        } else {
            double best = 1e300;
            for (int rep = 0; rep < 5; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                auto r = compile_ptx_unit(*ir);
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                if (!r) {
                    u.error = r.error();
                    break;
                }
                if (!u.b) {
                    u.b = std::move(*r);
                    u.deterministic = true;
                } else {
                    u.deterministic &= r->ptx == u.b->ptx && r->cert.cert_digest == u.b->cert.cert_digest;
                }
            }
            u.compile_us = best;
        }
        if (!u.native) {
            if (auto p = run_pipeline(path); p && p->ok()) {
                if (auto x = load_verified(*p)) {
                    u.cpu_u = std::move(*x);
                    u.cpu = std::move(*p);
                }
            }
            if (!u.cpu) u.error += (u.error.empty() ? "" : "; ") + std::string("Stage 0 CPU pipeline unavailable");
        }
        if (u.b && drv.available()) {
            auto k = CudaKernel::load_verified_ptx(*u.b);
            if (k) u.k = std::move(*k);
            else u.k_error = k.error();
        }
        all_ok &= u.b.has_value() && u.error.empty() && u.deterministic && (!drv.available() || u.k.has_value());
        if (u.b) {
            const PtxCertificate& c = u.b->cert;
            say("  [cert]   {:<20} {} {:<10} insts={:<4} shared_B={:<5} regs={:<3} bank_way={} barrier_uniform={} wcet={} compile {:.0f} us{}{}", u.key,
                c.verified ? "VERIFIED" : "REJECTED", u.native ? "gpu-native" : "cross-isa", c.inst_count, c.shared_bytes, c.reg_count, c.worst_bank_conflict_way,
                c.barrier_uniform ? "PASS" : "FAIL", c.wcet_bounded ? std::to_string(c.wcet_upper_cycles) : std::string("unbounded"), u.compile_us,
                u.deterministic ? ", deterministic" : ", NOT DETERMINISTIC", u.k ? ", cuModuleLoadDataEx OK" : (u.k_error.empty() ? "" : ", load: " + u.k_error));
            units_j.add(JObj()
                            .add("unit", jstr(u.key))
                            .add("lowering", jstr(u.native ? "gpu-native" : "cross-isa-1d"))
                            .add("verified", jbool(c.verified))
                            .add("insts", jnum(c.inst_count))
                            .add("shared_B", jnum(c.shared_bytes))
                            .add("regs", jnum(uint64_t(c.reg_count)))
                            .add("bank_way", jnum(uint64_t(c.worst_bank_conflict_way)))
                            .add("barrier_uniform", jstr(c.barrier_uniform ? "PASS" : "FAIL"))
                            .add("wcet_upper_cycles", c.wcet_bounded ? jnum(c.wcet_upper_cycles) : std::string("null"))
                            .add("compile_us", jnum(u.compile_us))
                            .add("deterministic", jbool(u.deterministic))
                            .add("cuda_loaded", jbool(u.k.has_value()))
                            .add("cert_digest", jstr(to_hex(c.cert_digest)))
                            .add("error", u.error.empty() ? std::string("null") : jstr(u.error))
                            .str());
        } else {
            say("  [cert]   {:<20} FAILED: {}", u.key, u.error);
            units_j.add(JObj().add("unit", jstr(u.key)).add("verified", jbool(false)).add("error", jstr(u.error)).str());
        }
    }
    auto unit = [&](std::string_view key) -> Unit& {
        for (Unit& u : U) {
            if (u.key == key) return u;
        }
        return U.front();
    };

    // ---- parity: emulator vs reference, live CUDA vs emulator ---------------------------------------------------------
    std::vector<Case> cases;
    size_t emu_pass = 0, cuda_pass = 0, cuda_total = 0;
    auto check = [&](Unit& u, const std::string& shape, const Args& a, const Out& ref, const std::string& refname) {
        Case c;
        c.unit = u.key;
        c.shape = shape;
        c.reference = refname;
        if (!u.b) {
            c.detail = "no build";
        } else {
            const Out e = run_emu(*u.b, a);
            const std::string d = diff(e, ref);
            c.emu_ok = d.empty();
            c.elements = elems(e);
            if (!d.empty()) c.detail = "emulator vs " + refname + ": " + d;
            if (u.k) {
                c.cuda_run = true;
                const Out g = run_cuda(*u.b, *u.k, a);
                c.approx = u.b->ptx.find("ex2.approx") != std::string::npos;
                const std::string dg = c.approx ? diff_tol(g, e, 1e-5, &c.cuda_max_diff) : diff(g, e);
                c.cuda_ok = dg.empty();
                if (!dg.empty()) c.detail += (c.detail.empty() ? "" : "; ") + std::string("cuda vs emulator: ") + dg;
            }
        }
        emu_pass += c.emu_ok ? 1 : 0;
        cuda_total += c.cuda_run ? 1 : 0;
        cuda_pass += c.cuda_ok ? 1 : 0;
        say("  [parity] {:<20} {:<14} emulator == {:<27} {}{} ({} outputs){}", c.unit, shape, refname, c.emu_ok ? "BIT-EXACT" : "MISMATCH",
            c.cuda_run ? (!c.cuda_ok ? std::string(" | live CUDA MISMATCH")
                          : c.approx ? std::format(" | live CUDA ~= emulator (ex2.approx, max |diff| {:.2e} <= 1e-5)", c.cuda_max_diff)
                                     : std::string(" | live CUDA == emulator BIT-EXACT"))
                       : std::string(),
            c.elements, c.detail.empty() ? "" : "  " + c.detail);
        cases.push_back(std::move(c));
    };
    for (const auto& [M, N, K] : {std::array<uint64_t, 3>{17, 19, 23}, {32, 32, 32}, {1, 1, 1}, {0, 5, 3}, {64, 48, 80}, {64, 64, 32}, {65, 67, 33}}) {
        const auto A = rnd(M * K, 11), B = rnd(K * N, 12);
        check(unit("gpu_gemm_f32"), std::format("{}x{}x{}", M, N, K),
              {Arg::u64(M), Arg::u64(N), Arg::u64(K), Arg::ro(A), Arg::ro(B), Arg::rw(std::vector<float>(M * N, -7.0f))}, ref_gemm(M, N, K, A, B),
              "C++ tiled-fma model");
    }
    double flash_err = 0;
    for (const auto& [Nq, Nkv, D] : {std::array<uint64_t, 3>{4, 37, 32}, {8, 64, 64}, {5, 33, 17}, {3, 1, 1}}) {
        const auto Q = rnd(Nq * D, 21), K = rnd(Nkv * D, 22), V = rnd(Nkv * D, 23);
        double err = 0;
        const Out ref = ref_flash(Nq, Nkv, D, Q, K, V, &err);
        flash_err = std::max(flash_err, err);
        check(unit("gpu_flash_attn_f32"), std::format("{}x{}x{}", Nq, Nkv, D),
              {Arg::u64(Nq), Arg::u64(Nkv), Arg::u64(D), Arg::ro(Q), Arg::ro(K), Arg::ro(V), Arg::rw(std::vector<float>(Nq * D, -5.0f))}, ref,
              "C++ online-softmax model");
    }
    say("  [parity] gpu_flash_attn_f32   max |O - softmax(Q K^T / sqrt(D)) V| vs double-precision reference = {:.3e}", flash_err);
    if (!(flash_err < 1e-5)) all_ok = false;
    const std::vector<float> rigid_params = {0.004f, 0.5f, -9.81f, 0.999f, -10.0f, 10.0f, -10.0f, 10.0f};
    auto rigid_args = [&](uint64_t N, uint64_t seed) {
        return Args{Arg::u64(N),
                    Arg::rw(rnd(N, seed, -12, 12)),
                    Arg::rw(rnd(N, seed + 1, -12, 12)),
                    Arg::rw(rnd(N, seed + 2, -30, 30)),
                    Arg::rw(rnd(N, seed + 3, -30, 30)),
                    Arg::ro(rigid_params)};
    };
    Unit& rt_rigid = unit("rt_rigid_step_f32");
    for (const char* key : {"gpu_rigid_step_f32", "rt_rigid_step_f32"}) {
        for (uint64_t N : {0, 1, 255, 256, 257, 1024}) {
            const Args a = rigid_args(N, 31);
            check(unit(key), std::format("N={}", N), a, rt_rigid.cpu ? run_cpu(*rt_rigid.cpu, rt_rigid.cpu_u, a) : failed("no CPU unit"), "CPU JIT rt_rigid_step_f32");
        }
    }
    for (uint64_t N : {0, 1, 31, 32, 255, 257, 1023, 1024, 1025, 4099, 100000}) {
        const auto X = rnd(N, 41);
        check(unit("gpu_reduce_sum_f32"), std::format("N={}", N), {Arg::u64(N), Arg::ro(X), Arg::rw(std::vector<float>(N, -9.0f))},
              ref_reduce(N, X, std::vector<float>(N, -9.0f)), "C++ warp-shuffle model");
    }
    for (uint64_t N : {0, 1, 7, 257, 1000}) {
        Unit& u = unit("axpy_f32");
        const Args a{Arg::u64(N), Arg::ro(rnd(N, 51)), Arg::rw(rnd(N, 52)), Arg::f32(1.75f)};
        check(u, std::format("N={}", N), a, u.cpu ? run_cpu(*u.cpu, u.cpu_u, a) : failed("no CPU unit"), "CPU JIT axpy_f32");
    }
    for (uint64_t N : {0, 1, 257, 1000}) {
        Unit& u = unit("triad_nt_f32");
        const Args a{Arg::u64(N), Arg::rw(std::vector<float>(N, 0.0f)), Arg::ro(rnd(N, 61)), Arg::ro(rnd(N, 62)), Arg::f32(-0.5f)};
        check(u, std::format("N={}", N), a, u.cpu ? run_cpu(*u.cpu, u.cpu_u, a) : failed("no CPU unit"), "CPU JIT triad_nt_f32");
    }
    const std::vector<float> gains = {1.2f, 0.3f, 0.05f, -2.0f, 2.0f, -5.0f, 5.0f, 0.9f};
    for (uint64_t N : {0, 1, 257, 4096}) {
        Unit& u = unit("rt_pid_control_f32");
        const Args a{Arg::u64(N), Arg::ro(rnd(N, 71)), Arg::ro(rnd(N, 72)), Arg::ro(gains), Arg::rw(rnd(2 * N, 73)), Arg::rw(std::vector<float>(N, 0.0f))};
        check(u, std::format("N={}", N), a, u.cpu ? run_cpu(*u.cpu, u.cpu_u, a) : failed("no CPU unit"), "CPU JIT rt_pid_control_f32");
    }
    // Phase 4.5: gpu_physics_broadphase_f32 (Jacobi double buffer PosIn / VelIn -> PosOut / VelOut) vs its exact C++ model
    const std::vector<float> bp_params = {0.004f, -9.81f, 0.999f, 16.0f, 0.25f, 40.0f, -0.5f, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    auto bp_args = [&](uint64_t N, uint64_t seed, float extent) {
        return Args{Arg::u64(N), Arg::ro(rnd(3 * N, seed, 0.5f, 0.5f + extent)), Arg::ro(rnd(3 * N, seed + 1, -2.0f, 2.0f)),
                    Arg::rw(std::vector<float>(3 * N, -3.0f)), Arg::rw(std::vector<float>(3 * N, -3.0f)), Arg::ro(bp_params)};
    };
    for (const auto& [N, extent] : {std::pair<uint64_t, float>{0, 1.0f}, {1, 1.0f}, {2, 0.3f}, {127, 3.0f}, {128, 3.0f}, {129, 3.0f}, {300, 4.0f}, {1000, 15.0f}}) {
        const Args a = bp_args(N, 101 + N, extent);
        check(unit("gpu_physics_broadphase_f32"), std::format("N={}", N), a, ref_broadphase(N, a[1].v, a[2].v, bp_params), "C++ all-pairs Jacobi model");
    }
    all_ok &= emu_pass == cases.size() && cuda_pass == cuda_total;
    size_t cuda_approx = 0;
    for (const Case& c : cases) cuda_approx += c.cuda_run && c.cuda_ok && c.approx ? 1 : 0;
    say("  [parity] emulator: {}/{} cases bit-exact; live CUDA: {}", emu_pass, cases.size(),
        drv.available() ? std::format("{}/{} cases match the emulator ({} bit-exact, {} ex2.approx within 1e-5)", cuda_pass, cuda_total,
                                      cuda_pass - cuda_approx, cuda_approx)
                        : std::string("skipped (no driver)"));
    JArr cases_j;
    for (const Case& c : cases) {
        cases_j.add(JObj()
                        .add("unit", jstr(c.unit))
                        .add("shape", jstr(c.shape))
                        .add("reference", jstr(c.reference))
                        .add("outputs", jnum(uint64_t(c.elements)))
                        .add("emulator_bit_exact", jbool(c.emu_ok))
                        .add("cuda_bit_exact", c.cuda_run ? jbool(c.cuda_ok && !c.approx) : std::string("null"))
                        .add("cuda_parity", !c.cuda_run ? std::string("null") : !c.cuda_ok ? jstr("MISMATCH") : c.approx ? jstr("ex2.approx<=1e-5") : jstr("bit_exact"))
                        .add("cuda_max_abs_diff", c.cuda_run && c.approx ? jnum(c.cuda_max_diff) : std::string("null"))
                        .add("detail", c.detail.empty() ? std::string("null") : jstr(c.detail))
                        .str());
    }

    // ---- live timing (CUevent, median of 20) + GpuRtBridge ------------------------------------------------------------
    JArr timing_j;
    std::string bridge_j = "null";
    std::string bridge_physics_j = "null";
    if (drv.available()) {
        auto timed = [&](Unit& u, const std::string& shape, const Args& a, double bytes_or_flops, const char* rate_unit, double cpu_us) {
            if (!u.k) return;
            double ms = 0;
            const Out o = run_cuda(*u.b, *u.k, a, 20, &ms);
            if (!o.ok) {
                say("  [cuda]   {:<20} {:<16} FAILED: {}", u.key, shape, o.err);
                all_ok = false;
                return;
            }
            const double rate = ms > 0 ? bytes_or_flops / (ms * 1e-3) / 1e9 : 0.0;
            say("  [cuda]   {:<20} {:<16} {:>10.1f} us {:>9.1f} {}{}", u.key, shape, ms * 1e3, rate, rate_unit,
                cpu_us > 0 ? std::format("   (Stage 0 CPU JIT, 1 core: {:.1f} us -> GPU {:.1f}x)", cpu_us, cpu_us / (ms * 1e3)) : std::string());
            timing_j.add(JObj()
                             .add("unit", jstr(u.key))
                             .add("shape", jstr(shape))
                             .add("median_us", jnum(ms * 1e3))
                             .add("rate", jnum(rate))
                             .add("rate_unit", jstr(rate_unit))
                             .add("cpu_jit_us", cpu_us > 0 ? jnum(cpu_us) : std::string("null"))
                             .str());
        };
        auto cpu_time = [&](Unit& u, const Args& a) {  // median of 21 verified FFI calls (buffers prepared once, not timed)
            if (!u.cpu) return 0.0;
            std::vector<AlignedBuf> bufs;
            std::vector<GenericArg> g;
            bufs.reserve(a.size());
            for (const Arg& x : a) {
                if (x.k == Arg::U64) {
                    g.push_back(GenericArg::u64(x.u));
                } else if (x.k == Arg::F32) {
                    g.push_back(GenericArg::f32(x.f));
                } else {
                    AlignedBuf& b = bufs.emplace_back(x.v.size() * sizeof(float), 64);
                    if (!x.v.empty()) std::memcpy(b.p, x.v.data(), x.v.size() * sizeof(float));
                    g.push_back(x.k == Arg::RO ? GenericArg::region(b.as<const float>(), x.v.size(), 64) : GenericArg::region_mut(b.as<float>(), x.v.size(), 64));
                }
            }
            std::vector<double> us;
            for (int i = 0; i < 24; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                const auto r = ffi_call_wave_generic(u.cpu_u, u.cpu->irc.contract, std::span<const GenericArg>(g));
                const double t = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (!r) return 0.0;
                if (i >= 3) us.push_back(t);  // 3 warm-up calls
            }
            std::sort(us.begin(), us.end());
            return us[us.size() / 2];
        };
        {
            const uint64_t n = 1024;
            timed(unit("gpu_gemm_f32"), "1024x1024x1024",
                  {Arg::u64(n), Arg::u64(n), Arg::u64(n), Arg::ro(rnd(n * n, 1)), Arg::ro(rnd(n * n, 2)), Arg::rw(std::vector<float>(n * n))},
                  2.0 * double(n) * double(n) * double(n), "GFLOP/s", 0);
        }
        {
            const uint64_t nq = 1024, nkv = 1024, d = 64;
            timed(unit("gpu_flash_attn_f32"), "1024x1024x64",
                  {Arg::u64(nq), Arg::u64(nkv), Arg::u64(d), Arg::ro(rnd(nq * d, 3)), Arg::ro(rnd(nkv * d, 4)), Arg::ro(rnd(nkv * d, 5)),
                   Arg::rw(std::vector<float>(nq * d))},
                  4.0 * double(nq) * double(nkv) * double(d), "GFLOP/s", 0);
        }
        timed(unit("gpu_rigid_step_f32"), "N=1048576", rigid_args(1048576, 7), 1048576.0 * 4 * 8, "GB/s", 0);
        const Args r64 = rigid_args(65536, 7);
        const double rigid_cpu = cpu_time(rt_rigid, r64);
        timed(unit("gpu_rigid_step_f32"), "N=65536", r64, 65536.0 * 4 * 8, "GB/s", rigid_cpu);
        timed(rt_rigid, "N=65536", r64, 65536.0 * 4 * 8, "GB/s", rigid_cpu);
        {
            const uint64_t n = uint64_t(1) << 24;
            timed(unit("gpu_reduce_sum_f32"), "N=16777216", {Arg::u64(n), Arg::ro(rnd(n, 8)), Arg::rw(std::vector<float>(n))}, double(n) * 4, "GB/s", 0);
            const Args ax{Arg::u64(n), Arg::ro(rnd(n, 9)), Arg::rw(rnd(n, 10)), Arg::f32(1.75f)};
            timed(unit("axpy_f32"), "N=16777216", ax, double(n) * 12, "GB/s", cpu_time(unit("axpy_f32"), ax));
            const Args tr{Arg::u64(n), Arg::rw(std::vector<float>(n)), Arg::ro(rnd(n, 11)), Arg::ro(rnd(n, 12)), Arg::f32(-0.5f)};
            timed(unit("triad_nt_f32"), "N=16777216", tr, double(n) * 12, "GB/s", cpu_time(unit("triad_nt_f32"), tr));
        }
        {
            const uint64_t n = 4096;
            const Args pid{Arg::u64(n), Arg::ro(rnd(n, 13)), Arg::ro(rnd(n, 14)), Arg::ro(gains), Arg::rw(rnd(2 * n, 15)), Arg::rw(std::vector<float>(n))};
            timed(unit("rt_pid_control_f32"), "N=4096", pid, double(n) * 24, "GB/s", cpu_time(unit("rt_pid_control_f32"), pid));
        }
        for (uint64_t n : {uint64_t(16384), uint64_t(65536)}) {  // all-pairs: N^2 sphere tests per step
            timed(unit("gpu_physics_broadphase_f32"), std::format("N={}", n), bp_args(n, 7, 15.0f), double(n) * double(n), "Gpair/s", 0);
        }
        // GpuRtBridge: gpu_rigid_step_f32 frames (state resident in the bridge's frame buffer) -> RtTripleBuffer -> reader thread
        Unit& g = unit("gpu_rigid_step_f32");
        if (g.k && rt_rigid.cpu) {
            constexpr uint64_t kN = 16384;
            constexpr int kFrames = 300;
            struct Frame {
                float px[kN], py[kN], vx[kN], vy[kN];
            };
            const Args a0 = rigid_args(kN, 91);
            auto init = std::make_unique<Frame>();
            std::copy(a0[1].v.begin(), a0[1].v.end(), init->px);
            std::copy(a0[2].v.begin(), a0[2].v.end(), init->py);
            std::copy(a0[3].v.begin(), a0[3].v.end(), init->vx);
            std::copy(a0[4].v.begin(), a0[4].v.end(), init->vy);
            auto br = GpuRtBridge<Frame>::create(*init);
            auto params = CudaBuffer<float>::from(std::span<const float>(rigid_params));
            std::string err = !br ? br.error() : !params ? params.error() : std::string();
            std::vector<double> ms;
            uint64_t acquired = 0, published = 0;
            bool frames_ok = true, exact = false;
            if (err.empty()) {
                GpuRtBridge<Frame>& bridge = *br;
                std::atomic<bool> done{false}, bad_frame{false};
                std::atomic<uint64_t> got{0};
                std::thread reader([&] {
                    // the hard-real-time side: wait-free acquire of the newest complete frame
                    while (!done.load(std::memory_order_acquire)) {
                        if (bridge.acquire_latest()) {
                            got.fetch_add(1, std::memory_order_relaxed);
                            const Frame& f = bridge.read_slot();
                            if (!(std::isfinite(f.px[0]) && std::isfinite(f.vy[kN - 1]))) bad_frame = true;
                        }
                        std::this_thread::yield();
                    }
                });
                PtxLaunchDims L;
                L.grid_dim = {uint32_t((kN + 255) / 256), 1, 1};
                L.block_dim = {256, 1, 1};
                const cu::CUdeviceptr pp = params->ptr();
                for (int f = 0; f < kFrames && err.empty(); ++f) {
                    auto t = bridge.step([&](cu::CUstream s, cu::CUdeviceptr fr) {
                        return g.k->launch(L,
                                           {CudaArg::u64(kN), CudaArg::ptr(fr), CudaArg::ptr(fr + kN * 4), CudaArg::ptr(fr + 2 * kN * 4), CudaArg::ptr(fr + 3 * kN * 4),
                                            CudaArg::ptr(pp)},
                                           s);
                    });
                    if (!t) err = t.error();
                    else ms.push_back(*t);
                }
                done.store(true, std::memory_order_release);
                reader.join();
                acquired = got.load();
                frames_ok = !bad_frame.load();
                published = bridge.published();
                // the Stage 0 CPU JIT of rt_rigid_step_f32, stepped kFrames times, must reach the same bits
                Args cpu = a0;
                for (int f = 0; f < kFrames && err.empty(); ++f) {
                    Out o = run_cpu(*rt_rigid.cpu, rt_rigid.cpu_u, cpu);
                    if (!o.ok) {
                        err = o.err;
                        break;
                    }
                    for (size_t r = 0; r < 4; ++r) cpu[r + 1].v = std::move(o.rw[r]);
                }
                if (err.empty()) {
                    bridge.acquire_latest();
                    const Frame& last = bridge.read_slot();
                    exact = std::memcmp(last.px, cpu[1].v.data(), kN * 4) == 0 && std::memcmp(last.py, cpu[2].v.data(), kN * 4) == 0 &&
                            std::memcmp(last.vx, cpu[3].v.data(), kN * 4) == 0 && std::memcmp(last.vy, cpu[4].v.data(), kN * 4) == 0;
                }
            }
            std::sort(ms.begin(), ms.end());
            const double p50 = ms.empty() ? 0 : ms[ms.size() / 2], p99 = ms.empty() ? 0 : ms[std::min(ms.size() - 1, ms.size() * 99 / 100)];
            const bool ok = err.empty() && exact && frames_ok && published == uint64_t(kFrames);
            all_ok &= ok;
            say("  [bridge] GpuRtBridge<{} KiB frame> gpu_rigid_step_f32 N={}: {}/{} frames published, reader acquired {} (wait-free), "
                "GPU step + readback p50 {:.1f} us / p99 {:.1f} us; frame {} == Stage 0 CPU JIT rt_rigid_step_f32 x{}: {}{}",
                sizeof(Frame) >> 10, kN, published, kFrames, acquired, p50 * 1e3, p99 * 1e3, kFrames, kFrames, exact ? "BIT-EXACT" : "MISMATCH",
                err.empty() ? std::string() : "  error: " + err);
            bridge_j = JObj()
                           .add("frames", jnum(uint64_t(kFrames)))
                           .add("bodies", jnum(kN))
                           .add("published", jnum(published))
                           .add("reader_acquired", jnum(acquired))
                           .add("p50_us", jnum(p50 * 1e3))
                           .add("p99_us", jnum(p99 * 1e3))
                           .add("cpu_bit_exact", jbool(exact))
                           .add("error", err.empty() ? std::string("null") : jstr(err))
                           .str();
        }
        // Phase 4.5: GpuRtBridge real-time frame loop of gpu_physics_broadphase_f32. The frame holds both Jacobi buffers;
        // frame f reads buffer f % 2 and writes the other, so the state stays resident on the GPU and every published
        // frame carries the newest step. After kFrames (even) steps buffer 0 must equal the C++ model stepped kFrames times.
        Unit& bp = unit("gpu_physics_broadphase_f32");
        if (bp.k) {
            constexpr uint64_t kN = 2048;
            constexpr int kFrames = 60;
            struct Frame {
                float p[2][3 * kN], v[2][3 * kN];
            };
            const Args a0 = bp_args(kN, 97, 15.0f);
            auto init = std::make_unique<Frame>();
            std::copy(a0[1].v.begin(), a0[1].v.end(), init->p[0]);
            std::copy(a0[2].v.begin(), a0[2].v.end(), init->v[0]);
            std::fill(std::begin(init->p[1]), std::end(init->p[1]), 0.0f);
            std::fill(std::begin(init->v[1]), std::end(init->v[1]), 0.0f);
            auto br = GpuRtBridge<Frame>::create(*init);
            auto params = CudaBuffer<float>::from(std::span<const float>(bp_params));
            std::string err = !br ? br.error() : !params ? params.error() : std::string();
            std::vector<double> ms;
            uint64_t acquired = 0, published = 0;
            bool frames_ok = true, exact = false;
            if (err.empty()) {
                GpuRtBridge<Frame>& bridge = *br;
                std::atomic<bool> done{false}, bad_frame{false};
                std::atomic<uint64_t> got{0};
                std::thread reader([&] {
                    while (!done.load(std::memory_order_acquire)) {
                        if (bridge.acquire_latest()) {
                            got.fetch_add(1, std::memory_order_relaxed);
                            const Frame& f = bridge.read_slot();
                            if (!(std::isfinite(f.p[0][0]) && std::isfinite(f.v[1][3 * kN - 1]))) bad_frame = true;
                        }
                        std::this_thread::yield();
                    }
                });
                PtxLaunchDims L;
                L.grid_dim = {uint32_t((kN + 127) / 128), 1, 1};
                L.block_dim = {128, 1, 1};
                const cu::CUdeviceptr pp = params->ptr();
                constexpr uint64_t kPlane = 3 * kN * sizeof(float);
                for (int f = 0; f < kFrames && err.empty(); ++f) {
                    const uint64_t src = uint64_t(f % 2), dst = 1 - src;
                    auto t = bridge.step([&](cu::CUstream s, cu::CUdeviceptr fr) {
                        return bp.k->launch(L,
                                            {CudaArg::u64(kN), CudaArg::ptr(fr + src * kPlane), CudaArg::ptr(fr + (2 + src) * kPlane),
                                             CudaArg::ptr(fr + dst * kPlane), CudaArg::ptr(fr + (2 + dst) * kPlane), CudaArg::ptr(pp)},
                                            s);
                    });
                    if (!t) err = t.error();
                    else ms.push_back(*t);
                }
                done.store(true, std::memory_order_release);
                reader.join();
                acquired = got.load();
                frames_ok = !bad_frame.load();
                published = bridge.published();
                if (err.empty()) {
                    std::vector<float> P = a0[1].v, V = a0[2].v, P2(3 * kN), V2(3 * kN);
                    for (int f = 0; f < kFrames; ++f) {
                        ref_broadphase_step(kN, P, V, P2, V2, bp_params);
                        std::swap(P, P2);
                        std::swap(V, V2);
                    }
                    bridge.acquire_latest();
                    const Frame& last = bridge.read_slot();
                    exact = std::memcmp(last.p[0], P.data(), 3 * kN * 4) == 0 && std::memcmp(last.v[0], V.data(), 3 * kN * 4) == 0;
                }
            }
            std::sort(ms.begin(), ms.end());
            const double p50 = ms.empty() ? 0 : ms[ms.size() / 2], p99 = ms.empty() ? 0 : ms[std::min(ms.size() - 1, ms.size() * 99 / 100)];
            const bool ok = err.empty() && exact && frames_ok && published == uint64_t(kFrames);
            all_ok &= ok;
            say("  [bridge] GpuRtBridge<{} KiB frame> gpu_physics_broadphase_f32 N={}: {}/{} frames published, reader acquired {} (wait-free), "
                "GPU step + readback p50 {:.1f} us / p99 {:.1f} us; frame {} == C++ Jacobi model x{}: {}{}",
                sizeof(Frame) >> 10, kN, published, kFrames, acquired, p50 * 1e3, p99 * 1e3, kFrames, kFrames, exact ? "BIT-EXACT" : "MISMATCH",
                err.empty() ? std::string() : "  error: " + err);
            bridge_physics_j = JObj()
                                   .add("frames", jnum(uint64_t(kFrames)))
                                   .add("bodies", jnum(kN))
                                   .add("published", jnum(published))
                                   .add("reader_acquired", jnum(acquired))
                                   .add("p50_us", jnum(p50 * 1e3))
                                   .add("p99_us", jnum(p99 * 1e3))
                                   .add("model_bit_exact", jbool(exact))
                                   .add("error", err.empty() ? std::string("null") : jstr(err))
                                   .str();
        }
    }
    say("");
    say("RESULT: {}", all_ok ? "PASS" : "FAIL");
    if (json) {
        const CudaDeviceInfo& d = drv.device();
        jot_io::println("{}", JObj()
                                  .add("schema", jstr("jot.bench.gpu/1"))
                                  .add("cert_schema", jstr(kPtxCertSchema))
                                  .add("cuda_available", jbool(drv.available()))
                                  .add("cuda_status", jstr(drv.status()))
                                  .add("device", drv.available() ? jstr(d.name) : std::string("null"))
                                  .add("device_sm", drv.available() ? jstr(d.sm()) : std::string("null"))
                                  .add("units", units_j.str())
                                  .add("parity", cases_j.str())
                                  .add("emulator_bit_exact", jnum(uint64_t(emu_pass)))
                                  .add("cases", jnum(uint64_t(cases.size())))
                                  .add("cuda_bit_exact", jnum(uint64_t(cuda_pass)))
                                  .add("cuda_cases", jnum(uint64_t(cuda_total)))
                                  .add("flash_max_abs_err", jnum(flash_err))
                                  .add("timing", timing_j.str())
                                  .add("bridge", bridge_j)
                                  .add("bridge_physics", bridge_physics_j)
                                  .add("result", jstr(all_ok ? "PASS" : "FAIL"))
                                  .str());
    }
    return all_ok ? 0 : 2;
}

std::filesystem::path find_examples() {
    namespace fs = std::filesystem;
    if (fs::exists(fs::path("examples") / "dot_f32.jots")) return "examples";
#ifdef _WIN32
    wchar_t buf[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        const fs::path p = fs::path(buf).parent_path().parent_path() / "examples";
        if (fs::exists(p / "dot_f32.jots")) return p;
    }
#else
    std::error_code ec;
    const fs::path self = fs::read_symlink("/proc/self/exe", ec);
    if (!ec) {
        const fs::path p = self.parent_path().parent_path() / "examples";
        if (fs::exists(p / "dot_f32.jots")) return p;
    }
#endif
    return "examples";
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    const bool json = std::erase(args, std::string("--json")) > 0;
    CacheOptions copt;
    copt.enabled = std::erase(args, std::string("--no-cache")) == 0;
    bool bad_opt = false;
    for (size_t i = 0; i < args.size();) {
        if (args[i] == "--cache-dir" || args[i] == "--cache-max-bytes") {
            if (i + 1 >= args.size()) {
                bad_opt = true;
                break;
            }
            if (args[i] == "--cache-dir") {
                copt.dir = args[i + 1];
            } else if (auto v = tcb_detail::parse_uint(args[i + 1])) {
                copt.max_bytes = *v;
            } else {
                bad_opt = true;
            }
            args.erase(args.begin() + std::ptrdiff_t(i), args.begin() + std::ptrdiff_t(i + 2));
        } else {
            ++i;
        }
    }
    struct SourceDiagFlush {  // Phase 4.3 §2.6: the source excerpts, after the command's own output (stderr, never --json)
        bool json;
        ~SourceDiagFlush() {
            if (!json && !g_source_diag.empty()) {
                std::fflush(stdout);
                std::fputs(g_source_diag.c_str(), stderr);
                std::fflush(stderr);
            }
        }
    } source_diag_flush{json};
    try {
        if (!bad_opt && !args.empty() && args[0] == "verify") {
            // Phase 4.5: jot verify <file.jots> --only <name> (any flag order)
            if (const auto it = std::find(args.begin(), args.end(), std::string("--only")); it != args.end()) {
                if (it + 1 == args.end()) {
                    print_usage(stderr);
                    return 1;
                }
                const std::string want = *(it + 1);
                std::vector<std::string> rest(args.begin(), it);
                rest.insert(rest.end(), it + 2, args.end());
                if (rest.size() != 2) {
                    print_usage(stderr);
                    return 1;
                }
                return cmd_verify_only(rest[1], want, json);
            }
        }
        if (!bad_opt && args.size() == 2 && args[0] == "verify") return cmd_verify(args[1], json, copt);
        if (!bad_opt && args.size() == 4 && args[0] == "verify") {
            // Phase 4.2: jot verify <unit> --arch ptx  (either order)
            const bool tail = args[2] == "--arch", head = args[1] == "--arch";
            if ((tail || head) && args[tail ? 3 : 2] == "ptx") return cmd_verify(args[tail ? 1 : 3], json, copt, "ptx");
            if ((tail || head) && args[tail ? 3 : 2] == "arm64") return cmd_verify(args[tail ? 1 : 3], json, copt, "arm64");
        }
        if (!bad_opt && args.size() == 2 && args[0] == "fmt") return cmd_fmt(args[1], json);
        if (!bad_opt && !args.empty() && args[0] == "view") return cmd_view(args, json);
        if (!bad_opt && !args.empty() && args[0] == "run") return cmd_run(args, json, copt);
        if (!bad_opt && !args.empty() && args[0] == "build") return cmd_build(args, json, copt);
        if (args.size() == 1 && args[0] == "probe") return cmd_probe(json);
        if (!args.empty() && args[0] == "bench" && std::find(args.begin(), args.end(), std::string("--gpu")) != args.end()) {
            std::erase(args, std::string("--gpu"));
            if (args.size() <= 2) return cmd_bench_gpu(args.size() == 2 ? std::filesystem::path(args[1]) : find_examples(), json);
        }
        if (!args.empty() && args[0] == "bench" && args.size() <= 2) {
            return cmd_bench(args.size() == 2 ? std::filesystem::path(args[1]) : find_examples(), json);
        }
    } catch (const std::exception& e) {
        if (json) jot_io::println("{}", JObj().add("result", jstr("FATAL")).add("error", jstr(e.what())).str());
        else jot_io::println("fatal: {}", e.what());
        return 4;
    }
    print_usage(stdout);
    return 1;
}
