// jot_runtime_win64.hpp -- safe Ring-3 runtime for verified units (namespace jot)
//
//   ExecutableUnit     strict W^X loader: certificate must be intact, verified, and bound to
//                      the exact bytes (SHA-256); bytes are re-verified by the TCB, mapped
//                      PAGE_READWRITE -> copied -> PAGE_EXECUTE_READ -> FlushInstructionCache.
//                      PAGE_EXECUTE_READWRITE is never requested.
//   LockedArena        quota-guarded pre-faulted VirtualLock'ed arena (<= 50% of available
//                      physical RAM and always >= 2 GiB left for the OS).
//   PcorePinGuard      pins the calling thread to one logical thread of a Golden Cove P-core
//                      (EfficiencyClass > 0), restores the previous mask on destruction.
//   ffi_call_*         verified FFI ingress gates: non-NULL, alignment, overflow, disjointness,
//                      then lfence (Spectre v1 speculation barrier), then the verified unit.
//   CycleTimer         lfence;rdtscp serialized timing, overhead-subtracted, migration-checked.
//   ThermalSelfMonitor unprivileged clock self-check: a verified 1-cycle dependent-add chain
//                      gives core cycles; TSC (invariant) gives wall time; their ratio is the
//                      effective core clock. A drop indicates thermal / power throttling.
//
// Linux x86-64 (GCC / Clang, `#ifndef _WIN32`): the same classes on POSIX primitives --
//   ExecutableUnit     mmap(PROT_READ|PROT_WRITE) -> copy -> mprotect(PROT_READ|PROT_EXEC), never RWX;
//                      the RX mapping is confirmed from /proc/self/maps.
//   LockedArena        mmap between two PROT_NONE guard pages + madvise(MADV_WILLNEED) + pre-fault +
//                      best-effort mlock (RLIMIT_MEMLOCK, e.g. 8 MiB on Colab: falls back to locked() = false).
//   SealedCsrMatrix    mmap -> populate -> mprotect(PROT_READ).
//   PcorePinGuard      /sys/devices/system/cpu topology (one logical CPU per physical core) +
//                      pthread_setaffinity_np.
//   CycleTimer         lfence;rdtscp against clock_gettime(CLOCK_MONOTONIC_RAW).
// The verified units are Win64-ABI machine code on every host: each function-pointer type that enters
// them is declared JOT_MS_ABI (__attribute__((ms_abi)) on GCC / Clang), so the compiler bridges
// System V <-> Win64 (rcx/rdx/r8/r9, 32 B shadow space, rsi/rdi/xmm6..15 callee-saved) at the call.
#pragma once

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <immintrin.h>
#include <intrin.h>
#else
#include <cpuid.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/sysinfo.h>
#include <time.h>
#include <unistd.h>
#include <x86intrin.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#endif

// Calling convention of every verified (JIT-mapped) unit: Win64. Empty on Windows (the native ABI).
#ifdef _WIN32
#define JOT_MS_ABI
#else
#define JOT_MS_ABI __attribute__((ms_abi))
#endif

// Portable inlining control (MSVC __declspec / __forceinline, GCC / Clang attributes).
#if defined(_MSC_VER) && !defined(__clang__)
#define JOT_NOINLINE __declspec(noinline)
#define JOT_FORCEINLINE __forceinline
#else
#define JOT_NOINLINE __attribute__((noinline))
#define JOT_FORCEINLINE inline __attribute__((always_inline))
#endif

#include "jot_arena.hpp"
#include "jot_cap_io.hpp"
#include "jot_tcb.hpp"
#include "jot_watchdog.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <malloc.h>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <string>
#include <utility>
#include <vector>

#ifndef _WIN32
// SysV -> Win64 entry thunk for verified units. GCC 13.3 at -O3 was observed to miscompile a SysV
// function that calls an ms_abi function pointer (the stack-slot offsets around the per-call
// `sub/add $32, %rsp` shadow-space adjustment came out 32 bytes apart, corrupting a live std::string
// in the caller), so jot never relies on compiler-generated ms_abi call sequences: invoke_unit() calls
// this plain SysV function, which enters the unit with the exact Win64 convention -- rcx rdx r8 r9,
// rsp 16-byte aligned with 32 bytes of shadow space -- and hands back rax and the low 64 bits of xmm0.
// rbx / rbp / r12..r15 are callee-saved in both ABIs; every other register the unit may clobber is
// caller-saved under System V. COMDAT + weak: one copy however many translation units include this.
extern "C" uint64_t jot_win64_enter(const void* fn, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t* xmm0_bits);
asm(R"(
    .pushsection .text.jot_win64_enter,"axG",@progbits,jot_win64_enter,comdat
    .weak jot_win64_enter
    .type jot_win64_enter, @function
    .p2align 4
jot_win64_enter:                 # rdi = fn, rsi/rdx/rcx/r8 = a0..a3, r9 = xmm0_bits
    endbr64
    push %rbx                    # rsp % 16 == 0
    mov %r9, %rbx                # rbx survives the Win64 call
    sub $32, %rsp                # Win64 shadow space; rsp % 16 == 0 at the call
    mov %rdi, %rax
    mov %r8, %r9                 # a3
    mov %rcx, %r8                # a2
    mov %rsi, %rcx               # a0 (a1 already in rdx)
    call *%rax
    movq %xmm0, (%rbx)
    add $32, %rsp
    pop %rbx
    ret
    .size jot_win64_enter, .-jot_win64_enter
    .popsection
)");
// Phase 4.6R: jot_win64_enter for a unit whose cap.* buffers may lie in its local.buf areas: *stack_hi (the 7th argument) is the
// address of the unit's return address, the exclusive upper end of its frames.
extern "C" uint64_t jot_win64_enter_tracked(const void* fn, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t* xmm0_bits,
                                            uint64_t* stack_hi);
asm(R"(
    .pushsection .text.jot_win64_enter_tracked,"axG",@progbits,jot_win64_enter_tracked,comdat
    .weak jot_win64_enter_tracked
    .type jot_win64_enter_tracked, @function
    .p2align 4
jot_win64_enter_tracked:         # as above; 8(%rsp) = stack_hi
    endbr64
    mov 8(%rsp), %r10
    push %rbx
    mov %r9, %rbx
    sub $32, %rsp
    lea -8(%rsp), %r11           # where the call below puts the return address
    mov %r11, (%r10)
    mov %rdi, %rax
    mov %r8, %r9
    mov %rcx, %r8
    mov %rsi, %rcx
    call *%rax
    movq %xmm0, (%rbx)
    add $32, %rsp
    pop %rbx
    ret
    .size jot_win64_enter_tracked, .-jot_win64_enter_tracked
    .popsection
)");
#endif

namespace jot {

#ifdef _WIN32
inline std::string win32_error(const char* what) {
    return std::format("{} failed (GetLastError={})", what, GetLastError());
}
#else
inline std::string sys_error(const char* what) {
    const int e = errno;
    return std::format("{} failed (errno={}: {})", what, e, std::strerror(e));
}
#endif

// =====================================================================================
// plat -- the few host primitives shared by the runtime, the prober and the CLI
// =====================================================================================
namespace plat {

// CPUID / XGETBV with the MSVC <intrin.h> register order: r = {eax, ebx, ecx, edx}.
inline void cpuidex(int r[4], int leaf, int sub) noexcept {
#ifdef _WIN32
    __cpuidex(r, leaf, sub);
#else
    unsigned a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(unsigned(leaf), unsigned(sub), a, b, c, d);
    r[0] = int(a);
    r[1] = int(b);
    r[2] = int(c);
    r[3] = int(d);
#endif
}
inline void cpuid(int r[4], int leaf) noexcept {
#ifdef _WIN32
    __cpuid(r, leaf);
#else
    cpuidex(r, leaf, 0);
#endif
}
inline uint64_t xgetbv0() noexcept {
#ifdef _WIN32
    return _xgetbv(0);
#else
    uint32_t lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0u));
    return (uint64_t(hi) << 32) | lo;
#endif
}

// 64 B-aligned (any power-of-two alignment) heap blocks; aligned_free(nullptr) is a no-op.
inline void* aligned_malloc(size_t bytes, size_t align) noexcept {
#ifdef _WIN32
    return _aligned_malloc(bytes, align);
#else
    void* p = nullptr;
    return posix_memalign(&p, std::max(align, sizeof(void*)), bytes) == 0 ? p : nullptr;
#endif
}
inline void aligned_free(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

#ifndef _WIN32
inline size_t page_size() noexcept {
    const long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? size_t(p) : 4096;
}

// Protection of the mapping containing `addr` as /proc/self/maps spells it ("r-x", "r--", "rw-",
// "---"), or nullopt when no mapping contains it.
inline std::optional<std::string> query_protection(const void* addr) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(addr);
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        unsigned long long lo = 0, hi = 0;
        char perms[8]{};
        if (std::sscanf(line.c_str(), "%llx-%llx %7s", &lo, &hi, perms) != 3) continue;
        if (a >= lo && a < hi) return std::string(perms, perms + 3);
    }
    return std::nullopt;
}

// MemAvailable (the kernel's estimate of memory available without swapping), else free pages.
inline uint64_t avail_phys_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t kib = 0;
    std::string unit;
    while (f >> key >> kib) {
        std::getline(f, unit);
        if (key == "MemAvailable:") return kib * 1024;
    }
    const long pages = sysconf(_SC_AVPHYS_PAGES);
    return pages > 0 ? uint64_t(pages) * page_size() : 0;
}

inline std::optional<long long> read_sys_int(const std::string& path) {
    std::ifstream f(path);
    long long v = 0;
    if (!(f >> v)) return std::nullopt;
    return v;
}

// "0-3,8,10-11" -> {0, 1, 2, 3, 8, 10, 11}
inline std::vector<int> parse_cpu_list(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string part;
    while (std::getline(ss, part, ',')) {
        int lo = 0, hi = 0;
        const int n = std::sscanf(part.c_str(), "%d-%d", &lo, &hi);
        if (n == 1) hi = lo;
        if (n < 1 || lo < 0 || hi < lo || hi >= CPU_SETSIZE) continue;
        for (int c = lo; c <= hi; ++c) out.push_back(c);
    }
    return out;
}
inline std::vector<int> read_cpu_list(const std::string& path) {
    std::ifstream f(path);
    std::string s;
    if (!std::getline(f, s)) return {};
    return parse_cpu_list(s);
}

inline std::vector<int> online_cpus() {
    std::vector<int> v = read_cpu_list("/sys/devices/system/cpu/online");
    if (v.empty()) {
        const long n = sysconf(_SC_NPROCESSORS_ONLN);
        for (int c = 0; c < std::min<long>(n, CPU_SETSIZE); ++c) v.push_back(c);
    }
    return v;
}

// The process affinity mask as it was at program start (before any thread pinned itself): the
// POSIX analogue of GetProcessAffinityMask, which per-thread pinning never narrows.
inline cpu_set_t capture_startup_affinity() noexcept {
    cpu_set_t s;
    CPU_ZERO(&s);
    if (sched_getaffinity(0, sizeof(s), &s) != 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) CPU_SET(c, &s);
    }
    return s;
}
inline const cpu_set_t kStartupAffinity = capture_startup_affinity();

// One physical core: its logical CPUs inside the process affinity mask (ascending), its online SMT
// thread count, and a Windows-style EfficiencyClass (0 = slowest class; higher = faster). Hybrid
// classes come from cpu_capacity (when the kernel exports it) or the Intel hybrid PMU cpu lists
// (/sys/devices/cpu_core/cpus vs /sys/devices/cpu_atom/cpus); a homogeneous host is class 0 only.
struct CpuCore {
    std::vector<int> cpus;
    size_t threads = 0;
    uint8_t efficiency_class = 0;
};

inline std::vector<CpuCore> enumerate_cpu_cores(bool affinity_only) {
    const std::vector<int> online = online_cpus();
    std::vector<int> big = read_cpu_list("/sys/devices/cpu_core/cpus");
    std::vector<int> atom = read_cpu_list("/sys/devices/cpu_atom/cpus");
    struct Acc {
        CpuCore core;
        long long perf = 0;
        int first = 0;
    };
    std::map<std::pair<long long, long long>, Acc> by_core;  // (package, core_id)
    for (int cpu : online) {
        const std::string base = std::format("/sys/devices/system/cpu/cpu{}/", cpu);
        const long long pkg = read_sys_int(base + "topology/physical_package_id").value_or(0);
        const long long core = read_sys_int(base + "topology/core_id").value_or(cpu);
        long long perf = read_sys_int(base + "cpu_capacity").value_or(0);
        if (perf == 0 && !big.empty() && !atom.empty()) perf = std::find(big.begin(), big.end(), cpu) != big.end() ? 2 : 1;
        auto [it, fresh] = by_core.try_emplace({pkg, core});
        Acc& a = it->second;
        if (fresh) a.first = cpu;
        ++a.core.threads;
        a.perf = std::max(a.perf, perf);
        if (!affinity_only || CPU_ISSET(cpu, &kStartupAffinity)) a.core.cpus.push_back(cpu);
    }
    std::vector<long long> classes;
    for (const auto& [k, a] : by_core) classes.push_back(a.perf);
    std::sort(classes.begin(), classes.end());
    classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
    std::vector<Acc> order;
    for (auto& [k, a] : by_core) order.push_back(std::move(a));
    std::sort(order.begin(), order.end(), [](const Acc& x, const Acc& y) { return x.first < y.first; });
    std::vector<CpuCore> out;
    for (Acc& a : order) {
        if (a.core.cpus.empty()) continue;
        std::sort(a.core.cpus.begin(), a.core.cpus.end());
        const auto rank = std::lower_bound(classes.begin(), classes.end(), a.perf) - classes.begin();
        a.core.efficiency_class = uint8_t(std::min<ptrdiff_t>(rank, 255));
        out.push_back(std::move(a.core));
    }
    return out;
}

// Pins the calling thread to one logical CPU; `prev` receives the previous mask.
inline bool pin_current_thread(int cpu, cpu_set_t* prev) noexcept {
    if (cpu < 0 || cpu >= CPU_SETSIZE) return false;
    if (prev && pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), prev) != 0) return false;
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(cpu, &one);
    if (pthread_setaffinity_np(pthread_self(), sizeof(one), &one) != 0) return false;
    sched_yield();
    return sched_getcpu() == cpu;
}
inline void restore_thread_affinity(const cpu_set_t& mask) noexcept {
    pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
}
#endif

}  // namespace plat

// =====================================================================================
// invoke_unit -- the one way C++ enters a verified unit
// =====================================================================================
// fn is a JOT_MS_ABI function pointer from ExecutableUnit::entry<Fn>(). Windows: the native call.
// Linux: jot_win64_enter (above) with up to four integer / pointer register arguments.
// invoke_unit_tracked (Phase 4.6R) also stores the address of the unit's return address in stack_hi while the unit runs, and 0 when
// it is back. Windows: rsp is constant between the prolog and the epilog of a function (Win64 ABI; there is no alloca here), so a
// probe called from the same function finds its return address where the unit's will be; the store after the call rules a tail
// call out.
#ifdef _WIN32
JOT_NOINLINE inline uint64_t own_return_slot() noexcept { return uint64_t(reinterpret_cast<uintptr_t>(_AddressOfReturnAddress())); }
#endif
template <bool Tracked, class Fn, class... Args>
JOT_FORCEINLINE auto invoke_unit_impl([[maybe_unused]] uint64_t* stack_hi, Fn fn, Args... args) {
#ifdef _WIN32
    if constexpr (Tracked) {
        const std::atomic_ref<uint64_t> hi(*stack_hi);
        hi.store(own_return_slot(), std::memory_order_relaxed);
        if constexpr (std::is_void_v<std::invoke_result_t<Fn, Args...>>) {
            fn(args...);
            hi.store(0, std::memory_order_relaxed);
        } else {
            const auto r = fn(args...);
            hi.store(0, std::memory_order_relaxed);
            return r;
        }
    } else {
        return fn(args...);
    }
#else
    using R = std::invoke_result_t<Fn, Args...>;
    static_assert(sizeof...(Args) <= 4, "verified units take at most four register arguments");
    uint64_t a[4] = {};
    [[maybe_unused]] size_t i = 0;
    auto bits = [](auto v) -> uint64_t {
        using T = decltype(v);
        if constexpr (std::is_same_v<T, std::nullptr_t>) return 0;
        else if constexpr (std::is_pointer_v<T>) return uint64_t(reinterpret_cast<uintptr_t>(v));
        else {
            static_assert(std::is_integral_v<T>, "verified unit arguments are integers or pointers");
            return uint64_t(v);
        }
    };
    ((a[i++] = bits(args)), ...);
    uint64_t xmm0 = 0;
    uint64_t rax;
    if constexpr (Tracked) {
        rax = jot_win64_enter_tracked(reinterpret_cast<const void*>(fn), a[0], a[1], a[2], a[3], &xmm0, stack_hi);
        *stack_hi = 0;
    } else {
        rax = jot_win64_enter(reinterpret_cast<const void*>(fn), a[0], a[1], a[2], a[3], &xmm0);
    }
    if constexpr (std::is_void_v<R>) {
        (void)rax;
        return;
    } else if constexpr (std::is_same_v<R, float>) {
        return std::bit_cast<float>(uint32_t(xmm0));
    } else if constexpr (std::is_same_v<R, double>) {
        return std::bit_cast<double>(xmm0);
    } else {
        static_assert(std::is_integral_v<R> && !std::is_same_v<R, bool>, "unsupported unit return type");
        return static_cast<R>(rax);
    }
#endif
}
template <class Fn, class... Args>
JOT_FORCEINLINE auto invoke_unit(Fn fn, Args... args) {
    return invoke_unit_impl<false>(nullptr, fn, args...);
}
template <class Fn, class... Args>
JOT_NOINLINE auto invoke_unit_tracked(uint64_t* stack_hi, Fn fn, Args... args) {
    return invoke_unit_impl<true>(stack_hi, fn, args...);
}

// =====================================================================================
// ExecutableUnit
// =====================================================================================
class ExecutableUnit {
public:
    ExecutableUnit() = default;
    ExecutableUnit(const ExecutableUnit&) = delete;
    ExecutableUnit& operator=(const ExecutableUnit&) = delete;
    ExecutableUnit(ExecutableUnit&& o) noexcept { *this = std::move(o); }
    ExecutableUnit& operator=(ExecutableUnit&& o) noexcept {
        if (this != &o) {
            release();
            mem_ = std::exchange(o.mem_, nullptr);
            alloc_ = std::exchange(o.alloc_, 0);
            size_ = std::exchange(o.size_, 0);
            abi_ = o.abi_;
            align_ = o.align_;
            code_hash_ = o.code_hash_;
            ir_hash_ = o.ir_hash_;
            spill_frame_ = o.spill_frame_;
            call_graph_ = o.call_graph_;
            fn_count_ = o.fn_count_;
            scratch_bytes_ = o.scratch_bytes_;
            call_depth_ = o.call_depth_;
            call_stack_ = o.call_stack_;
            fn_spans_ = std::move(o.fn_spans_);
            fn_stack_ = std::move(o.fn_stack_);
            granted_caps_ = o.granted_caps_;
            used_caps_ = o.used_caps_;
            cap_gate_ = o.cap_gate_;
            cap_slot_ = o.cap_slot_;
            watchdog_ = o.watchdog_;
            parallel_ = std::move(o.parallel_);
            load_id_ = o.load_id_;
        }
        return *this;
    }
    ~ExecutableUnit() { release(); }

    // The ABI tag selects the calling convention the bytes are entered with, so it must be
    // consistent with the (digest-bound) certificate: probes are IR-free, read-only runtime
    // units with a fixed frame; IR-lowered leaf units never use a spill frame; the GEMM
    // micro-kernel is the only spill-frame, memory-writing IR unit. nullptr = compatible.
    static const char* abi_cert_mismatch(const VerificationCertificate& cert, abi::KernelAbi kind) {
        using K = abi::KernelAbi;
        const bool has_ir = cert.sha256_ir != Digest{};
        // Phase 2.4: capabilities (and the sealed gate) exist only for template-free WaveGeneric units, entered
        // through ffi_call_wave_supervised.
        if (kind != K::WaveGeneric && (cert.granted_caps != 0 || cert.uses_cap_gate || cert.used_caps != 0)) {
            return "only WaveGeneric units may carry @cap.grant capabilities or a __jot_cap_gate";
        }
        switch (kind) {
            case K::ProbeAddChain:
            case K::ProbeFmaLatency:
            case K::ProbeLoadBw:
            case K::ProbeFmaThroughput: {
                if (has_ir || cert.writes_memory) return "probe ABI requires an IR-free, read-only certificate";
                const bool frame_ok = kind == K::ProbeFmaThroughput
                                          ? cert.uses_spill_frame && cert.saved_gprs == 0 && cert.saved_xmms == 0x7c0 &&
                                                cert.frame_bytes == 88
                                          : !cert.uses_spill_frame;
                return frame_ok ? nullptr : "probe ABI frame does not match the certificate";
            }
            case K::DotF32:
            case K::FilterGtF32:
            case K::AxpyF32:
            case K::ClampSumF32:
            case K::SpmvCsrF32:
                if (cert.uses_spill_frame || cert.uses_call_graph || cert.fn_count > 1 || !has_ir) {
                    return "leaf ABI requires an IR-bound single-function certificate without a spill frame";
                }
                return abi_store_mismatch(cert, kind);
            case K::WaveGeneric:
                // Phase 2.2: a template-free unit may be a canonical spill-frame unit and / or a multi-function
                // @module buffer. The certificate's digest-bound frame facts must be self-consistent: the entry
                // span (fn_spans[0], when present) carries exactly the certificate's frame policy. The IR side
                // (contract.has_spill_frame / has_call_graph / fns) is matched per call by ffi_call_wave_generic.
                if (!has_ir) return "WaveGeneric ABI requires an IR-bound certificate";
                if (!cert.fn_spans.empty() &&
                    (cert.fn_spans.front().has_spill_frame != cert.uses_spill_frame || cert.fn_spans.size() != cert.fn_count)) {
                    return "WaveGeneric certificate: entry span frame policy != certificate frame";
                }
                if (cert.fn_spans.empty() && cert.fn_count > 1) return "WaveGeneric certificate: multi-function buffer without spans";
                if (cert.uses_cap_gate &&
                    (cert.fn_spans.empty() || cert.fn_spans.back().name != kCapGateSpanName ||
                     cert.cap_slot_offset != cert.cap_gate_offset + kCapGateSlotOffset || uint64_t(cert.cap_slot_offset) + 8 != cert.code_size)) {
                    return "WaveGeneric certificate: __jot_cap_gate is not the final span ending in its 8-byte slot";
                }
                return abi_store_mismatch(cert, kind);
            case K::GemmMicro6x16F32:
                if (!(cert.uses_spill_frame && cert.writes_memory && has_ir)) {
                    return "GEMM ABI requires an IR-bound, memory-writing spill-frame certificate";
                }
                // The GemmMicroCtx entry is licensed only for the gemm_micro_6x16_f32 certificate shape; any other
                // memory-writing spill-frame unit (e.g. a generic @wave reduction) is not GEMM code.
                if (!gemm_abi_identity(cert)) {
                    return "GEMM ABI requires the gemm_micro_6x16_f32 frame (rbx/rsi/rdi + xmm6..15, 160 B, no scratch, one function)";
                }
                return abi_store_mismatch(cert, kind);
        }
        return "unknown kernel ABI";
    }

    static std::expected<ExecutableUnit, std::string> load(std::span<const uint8_t> code,
                                                           const VerificationCertificate& cert, abi::KernelAbi kind,
                                                           uint32_t required_align) {
        if (!cert.verified) return std::unexpected(std::string("certificate is not VERIFIED"));
        if (!certificate_intact(cert)) return std::unexpected(std::string("certificate digest mismatch (tampered)"));
        if (cert.code_size != code.size()) return std::unexpected(std::string("certificate code_size mismatch"));
        if (sha256(code) != cert.sha256_code) return std::unexpected(std::string("sha256(code) != cert.sha256_code"));
        if (auto why = abi_cert_mismatch(cert, kind)) return std::unexpected(std::string(why));
        // Zero trust: the TCB re-decodes the exact bytes about to be mapped.
        // Spill-frame units are re-verified under the canonical frame grammar the certificate
        // claims (uses_spill_frame is digest-bound, so it cannot be flipped without detection).
        // Phase 2.2: multi-function / call-graph certificates re-verify under their digest-bound fn_spans.
        const VerificationCertificate again = reverify_machine_code(code, cert);
        if (!again.verified || again.cert_digest != cert.cert_digest) {
            return std::unexpected(std::string("re-verification of code bytes does not reproduce the certificate"));
        }
        const bool rodata_free = kind == abi::KernelAbi::ProbeAddChain || kind == abi::KernelAbi::ProbeFmaLatency ||
                                 kind == abi::KernelAbi::ProbeFmaThroughput || kind == abi::KernelAbi::ProbeLoadBw;
        if (!rodata_free && !verify_rodata(abi::kRodata)) {
            return std::unexpected(std::string("kernel rodata pool failed verification"));
        }
        // Dense AVX2 ABIs keep the ymm vmovaps contract (>= 32); the sealed CSR ABI is element-aligned
        // (>= 4); template-free WaveGeneric units carry their exact per-region proof.align contract
        // (any power of two, enforced per argument by ffi_call_wave_generic).
        const uint32_t min_required = kind == abi::KernelAbi::WaveGeneric ? 1u : kind == abi::KernelAbi::SpmvCsrF32 ? 4u : 32u;
        if (required_align < min_required || (required_align & (required_align - 1)) != 0) {
            return std::unexpected(std::format("required alignment must be a power of two >= {}", min_required));
        }
        // Phase 2.4: the sealed slot is exactly the last 8 bytes, still the zero template the TCB verified.
        if (cert.uses_cap_gate) {
            const uint64_t slot = cert.cap_slot_offset;
            if (slot + 8 != code.size() || slot != uint64_t(cert.cap_gate_offset) + kCapGateSlotOffset ||
                !std::all_of(code.begin() + std::ptrdiff_t(slot), code.end(), [](uint8_t b) { return b == 0; })) {
                return std::unexpected(std::string("cap.gate_malformed: the sealed slot is not the zeroed last 8 bytes of the unit"));
            }
            if (cap_dispatch_entry_addr() == 0) return std::unexpected(std::string("cap dispatch entry address unavailable"));
        }

#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        const size_t page = si.dwPageSize;
        const size_t alloc = (code.size() + page - 1) / page * page;
        void* mem = VirtualAlloc(nullptr, alloc, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!mem) return std::unexpected(win32_error("VirtualAlloc(PAGE_READWRITE)"));
        std::memset(mem, 0xCC, alloc);  // slack after the unit: never reachable (TCB: ends with ret)
        std::memcpy(mem, code.data(), code.size());
        seal_cap_slot(static_cast<uint8_t*>(mem), cert);  // Phase 2.4: RW staging only, before W^X sealing
        DWORD old = 0;
        if (!VirtualProtect(mem, alloc, PAGE_EXECUTE_READ, &old)) {
            const std::string err = win32_error("VirtualProtect(PAGE_EXECUTE_READ)");
            VirtualFree(mem, 0, MEM_RELEASE);
            return std::unexpected(err);
        }
        if (!FlushInstructionCache(GetCurrentProcess(), mem, code.size())) {
            const std::string err = win32_error("FlushInstructionCache");
            VirtualFree(mem, 0, MEM_RELEASE);
            return std::unexpected(err);
        }
        MEMORY_BASIC_INFORMATION mbi{};
        const bool rx = VirtualQuery(mem, &mbi, sizeof(mbi)) == sizeof(mbi) && mbi.Protect == PAGE_EXECUTE_READ;
        const bool same = mapped_bytes_match(static_cast<const uint8_t*>(mem), code.size(), cert);
        if (!rx || !same) {
            VirtualFree(mem, 0, MEM_RELEASE);
            return std::unexpected(std::string("post-map check failed (protection != RX or bytes differ)"));
        }
#else
        const size_t page = plat::page_size();
        const size_t alloc = std::max<size_t>(1, (code.size() + page - 1) / page) * page;
        void* mem = mmap(nullptr, alloc, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) return std::unexpected(sys_error("mmap(PROT_READ|PROT_WRITE)"));
        std::memset(mem, 0xCC, alloc);  // slack after the unit: never reachable (TCB: ends with ret)
        std::memcpy(mem, code.data(), code.size());
        seal_cap_slot(static_cast<uint8_t*>(mem), cert);  // Phase 2.4: RW staging only, before W^X sealing
        if (mprotect(mem, alloc, PROT_READ | PROT_EXEC) != 0) {  // W^X: never PROT_WRITE|PROT_EXEC
            const std::string err = sys_error("mprotect(PROT_READ|PROT_EXEC)");
            munmap(mem, alloc);
            return std::unexpected(err);
        }
        __builtin___clear_cache(static_cast<char*>(mem), static_cast<char*>(mem) + code.size());
        const bool rx = plat::query_protection(mem) == std::optional<std::string>("r-x");
        const bool same = mapped_bytes_match(static_cast<const uint8_t*>(mem), code.size(), cert);
        if (!rx || !same) {
            munmap(mem, alloc);
            return std::unexpected(std::string("post-map check failed (protection != RX or bytes differ)"));
        }
#endif
        ExecutableUnit u;
        u.mem_ = mem;
        u.alloc_ = alloc;
        u.size_ = code.size();
        u.abi_ = kind;
        u.align_ = required_align;
        u.code_hash_ = cert.sha256_code;
        u.ir_hash_ = cert.sha256_ir;
        u.spill_frame_ = cert.uses_spill_frame;
        u.call_graph_ = cert.uses_call_graph;
        u.fn_count_ = std::max<uint32_t>(1u, cert.fn_count);
        u.scratch_bytes_ = again.scratch_bytes;
        u.call_depth_ = again.call_graph_depth;
        u.call_stack_ = again.call_graph_max_stack;
        u.fn_spans_ = again.fn_spans;
        u.fn_stack_ = again.fn_stack_bytes;
        u.granted_caps_ = again.granted_caps;
        u.used_caps_ = again.used_caps;
        u.cap_gate_ = again.uses_cap_gate;
        u.cap_slot_ = again.cap_slot_offset;
        u.watchdog_ = again.uses_watchdog;
        u.parallel_ = again.parallel_workers;  // Phase 4.4B: the re-verified worker table
        static std::atomic<uint64_t> next_load_id{1};
        u.load_id_ = next_load_id.fetch_add(1, std::memory_order_relaxed);
        return u;
    }

    template <class Fn>
    Fn entry() const noexcept {
        return reinterpret_cast<Fn>(mem_);
    }
    bool loaded() const noexcept { return mem_ != nullptr; }
    // Process-unique serial of the load() that produced this unit (never reused, 0: never loaded). Every fact below
    // is written once by load() and only ever moved as a whole, so two loaded units with one load_id are the same.
    uint64_t load_id() const noexcept { return load_id_; }
    abi::KernelAbi abi() const noexcept { return abi_; }
    uint32_t required_align() const noexcept { return align_; }
    size_t size() const noexcept { return size_; }
    const void* address() const noexcept { return mem_; }
    const Digest& code_hash() const noexcept { return code_hash_; }
    // merkle_root of the IR the (digest-bound, re-verified) certificate was issued for.
    const Digest& ir_hash() const noexcept { return ir_hash_; }
    // Phase 2.2 digest-bound frame facts of the (re-verified) certificate the unit was loaded under.
    bool uses_spill_frame() const noexcept { return spill_frame_; }
    bool uses_call_graph() const noexcept { return call_graph_; }
    uint32_t fn_count() const noexcept { return fn_count_; }
    // Measured facts of the re-verified certificate (bound per call by ffi_call_wave_generic): the entry
    // frame's actual scratch, the call graph's worst-case depth / stack, and every span with its
    // transitive worst-case stack.
    uint32_t scratch_bytes() const noexcept { return scratch_bytes_; }
    uint32_t call_graph_depth() const noexcept { return call_depth_; }
    uint32_t call_graph_max_stack() const noexcept { return call_stack_; }
    const std::vector<FunctionSpan>& fn_spans() const noexcept { return fn_spans_; }
    const std::vector<uint32_t>& fn_stack_bytes() const noexcept { return fn_stack_; }
    // Phase 2.4 capability facts of the re-verified certificate.
    uint32_t granted_caps() const noexcept { return granted_caps_; }
    uint32_t used_caps() const noexcept { return used_caps_; }
    bool uses_cap_gate() const noexcept { return cap_gate_; }
    uint32_t cap_slot_offset() const noexcept { return cap_slot_; }
    bool uses_watchdog() const noexcept { return watchdog_; }
    // Phase 4.4B: the re-verified cap.parallel_for worker table (span indices into fn_spans()).
    const std::vector<ParallelSlot>& parallel_workers() const noexcept { return parallel_; }
    // Functions of the IR (the trailing __jot_cap_gate span is not one).
    uint32_t ir_fn_count() const noexcept { return fn_count_ - (cap_gate_ && fn_count_ > 1 ? 1u : 0u); }

private:
    // Phase 2.4: fills the 8-byte slot of the canonical gate with the trusted dispatcher address. Called on the
    // RW staging copy only (the page is sealed read+execute right after); never on a mapped RX page.
    static void seal_cap_slot(uint8_t* mem, const VerificationCertificate& cert) noexcept {
        if (!cert.uses_cap_gate) return;
        const uint64_t addr = cap_dispatch_entry_addr();
        std::memcpy(mem + cert.cap_slot_offset, &addr, sizeof(addr));
    }
    // Post-map check: the mapped bytes equal the certified ones, except that a gate's slot now holds exactly
    // cap_dispatch_entry_addr() (the certified template has zeros there).
    static bool mapped_bytes_match(const uint8_t* mem, size_t n, const VerificationCertificate& cert) {
        if (!cert.uses_cap_gate) return sha256(std::span<const uint8_t>(mem, n)) == cert.sha256_code;
        if (uint64_t(cert.cap_slot_offset) + 8 != n) return false;
        const uint64_t addr = cap_dispatch_entry_addr();
        if (std::memcmp(mem + cert.cap_slot_offset, &addr, sizeof(addr)) != 0) return false;
        std::vector<uint8_t> view(mem, mem + n);
        std::memset(view.data() + cert.cap_slot_offset, 0, 8);
        return sha256(std::span<const uint8_t>(view)) == cert.sha256_code;
    }

    void release() noexcept {
#ifdef _WIN32
        if (mem_) VirtualFree(mem_, 0, MEM_RELEASE);
#else
        if (mem_) munmap(mem_, alloc_);
#endif
        mem_ = nullptr;
    }
    void* mem_ = nullptr;
    size_t alloc_ = 0;
    size_t size_ = 0;
    abi::KernelAbi abi_ = abi::KernelAbi::DotF32;
    uint32_t align_ = 32;
    Digest code_hash_{};
    Digest ir_hash_{};
    bool spill_frame_ = false;
    bool call_graph_ = false;
    uint32_t fn_count_ = 1;
    uint32_t scratch_bytes_ = 0;
    uint32_t call_depth_ = 0;
    uint32_t call_stack_ = 0;
    std::vector<FunctionSpan> fn_spans_;
    std::vector<uint32_t> fn_stack_;
    uint32_t granted_caps_ = 0;
    uint32_t used_caps_ = 0;
    bool cap_gate_ = false;
    uint32_t cap_slot_ = 0;
    bool watchdog_ = false;
    std::vector<ParallelSlot> parallel_;
    uint64_t load_id_ = 0;
};

// PHASE_2_4_SPEC naming: the verified loader (zero-trust re-verification, sealed capability slot, W^X RX).
inline std::expected<ExecutableUnit, std::string> load_verified_unit(std::span<const uint8_t> code, const VerificationCertificate& cert,
                                                                     abi::KernelAbi kind, uint32_t required_align) {
    return ExecutableUnit::load(code, cert, kind, required_align);
}

// =====================================================================================
// LockedArena
// =====================================================================================
class LockedArena {
public:
    static constexpr uint64_t kOsReserve = 2ull << 30;  // always keep >= 2 GiB for the OS

    LockedArena() = default;
    LockedArena(const LockedArena&) = delete;
    LockedArena& operator=(const LockedArena&) = delete;
    LockedArena(LockedArena&& o) noexcept { *this = std::move(o); }
    LockedArena& operator=(LockedArena&& o) noexcept {
        if (this != &o) {
            release();
            base_ = std::exchange(o.base_, nullptr);
            size_ = std::exchange(o.size_, 0);
            used_ = std::exchange(o.used_, 0);
            locked_ = std::exchange(o.locked_, false);
#ifdef _WIN32
            ws_changed_ = std::exchange(o.ws_changed_, false);
            prev_min_ = o.prev_min_;
            prev_max_ = o.prev_max_;
            prev_flags_ = o.prev_flags_;
#else
            region_ = std::exchange(o.region_, nullptr);
            region_bytes_ = std::exchange(o.region_bytes_, 0);
#endif
            avail_phys_ = o.avail_phys_;
            quota_ = o.quota_;
        }
        return *this;
    }
    ~LockedArena() { release(); }

#ifndef _WIN32
    // Linux: [PROT_NONE guard page | size() bytes RW | PROT_NONE guard page], madvise(MADV_WILLNEED),
    // pre-faulted, then mlock() on a best-effort basis: RLIMIT_MEMLOCK (8 MiB on Colab) makes mlock of
    // a larger arena fail with ENOMEM / EPERM, in which case the arena stays usable with locked() == false.
    static std::expected<LockedArena, std::string> create(size_t bytes) {
        const uint64_t avail = plat::avail_phys_bytes();
        if (avail == 0) return std::unexpected(std::string("cannot read available physical memory (/proc/meminfo)"));
        const uint64_t half = avail / 2;
        const uint64_t keep_os = avail > kOsReserve ? avail - kOsReserve : 0;
        const uint64_t quota = std::min(half, keep_os);
        if (bytes == 0 || bytes > quota) {
            return std::unexpected(std::format("arena of {} bytes exceeds safe lock quota {} (avail phys {})", bytes,
                                               quota, avail));
        }
        LockedArena a;
        a.avail_phys_ = avail;
        a.quota_ = quota;
        const size_t page = plat::page_size();
        a.size_ = (bytes + page - 1) / page * page;
        a.region_bytes_ = a.size_ + 2 * page;
        void* region = mmap(nullptr, a.region_bytes_, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (region == MAP_FAILED) return std::unexpected(sys_error("mmap(arena)"));
        a.region_ = region;
        a.base_ = static_cast<uint8_t*>(region) + page;
        if (mprotect(a.base_, a.size_, PROT_READ | PROT_WRITE) != 0) return std::unexpected(sys_error("mprotect(arena)"));
        madvise(a.base_, a.size_, MADV_WILLNEED);  // advisory only
        std::memset(a.base_, 0, a.size_);           // pre-fault every page
        a.locked_ = mlock(a.base_, a.size_) == 0;
        return a;
    }
#else
    static std::expected<LockedArena, std::string> create(size_t bytes) {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (!GlobalMemoryStatusEx(&ms)) return std::unexpected(win32_error("GlobalMemoryStatusEx"));
        const uint64_t avail = ms.ullAvailPhys;
        const uint64_t half = avail / 2;
        const uint64_t keep_os = avail > kOsReserve ? avail - kOsReserve : 0;
        const uint64_t quota = std::min(half, keep_os);
        if (bytes == 0 || bytes > quota) {
            return std::unexpected(std::format("arena of {} bytes exceeds safe lock quota {} (avail phys {})", bytes,
                                               quota, avail));
        }
        LockedArena a;
        a.avail_phys_ = avail;
        a.quota_ = quota;
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        const size_t page = si.dwPageSize;
        a.size_ = (bytes + page - 1) / page * page;

        HANDLE proc = GetCurrentProcess();
        if (!GetProcessWorkingSetSizeEx(proc, &a.prev_min_, &a.prev_max_, &a.prev_flags_)) {
            return std::unexpected(win32_error("GetProcessWorkingSetSizeEx"));
        }
        const SIZE_T slack = 8u << 20;
        const SIZE_T new_min = a.prev_min_ + a.size_ + slack;
        const SIZE_T new_max = std::max<SIZE_T>(a.prev_max_, new_min) + slack;
        if (!SetProcessWorkingSetSizeEx(proc, new_min, new_max,
                                        QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) {
            return std::unexpected(win32_error("SetProcessWorkingSetSizeEx"));
        }
        a.ws_changed_ = true;
        a.base_ = VirtualAlloc(nullptr, a.size_, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!a.base_) return std::unexpected(win32_error("VirtualAlloc(arena)"));
        std::memset(a.base_, 0, a.size_);  // pre-fault every page
        if (!VirtualLock(a.base_, a.size_)) return std::unexpected(win32_error("VirtualLock"));
        a.locked_ = true;
        return a;
    }
#endif

    // Bump allocation (64B aligned by default). Returns nullptr when exhausted or invalid.
    template <class T>
    T* alloc(size_t count, size_t align = 64) {
        if (align == 0 || (align & (align - 1)) != 0) return nullptr;
        if (count > SIZE_MAX / sizeof(T)) return nullptr;
        if (used_ > SIZE_MAX - (align - 1)) return nullptr;
        const size_t start = (used_ + align - 1) & ~(align - 1);
        const size_t bytes = count * sizeof(T);
        if (start > size_ || bytes > size_ - start) return nullptr;
        used_ = start + bytes;
        return reinterpret_cast<T*>(static_cast<uint8_t*>(base_) + start);
    }
    void reset() noexcept { used_ = 0; }
    size_t size() const noexcept { return size_; }
    bool locked() const noexcept { return locked_; }
    uint64_t avail_phys() const noexcept { return avail_phys_; }
    uint64_t quota() const noexcept { return quota_; }

private:
#ifdef _WIN32
    void release() noexcept {
        if (base_) {
            if (locked_) VirtualUnlock(base_, size_);
            VirtualFree(base_, 0, MEM_RELEASE);
        }
        if (ws_changed_) SetProcessWorkingSetSizeEx(GetCurrentProcess(), prev_min_, prev_max_, prev_flags_);
        base_ = nullptr;
        locked_ = false;
        ws_changed_ = false;
    }
#else
    void release() noexcept {
        if (region_) {
            if (locked_) munlock(base_, size_);
            munmap(region_, region_bytes_);
        }
        region_ = nullptr;
        region_bytes_ = 0;
        base_ = nullptr;
        locked_ = false;
    }
#endif
    void* base_ = nullptr;
    size_t size_ = 0;
    size_t used_ = 0;
    bool locked_ = false;
#ifdef _WIN32
    bool ws_changed_ = false;
    SIZE_T prev_min_ = 0, prev_max_ = 0;
    DWORD prev_flags_ = 0;
#else
    void* region_ = nullptr;  // guard page + arena + guard page
    size_t region_bytes_ = 0;
#endif
    uint64_t avail_phys_ = 0, quota_ = 0;
};

// =====================================================================================
// ScopedFtzDazOff -- RAII fp.mode(ftz_daz=off) for the current thread
// =====================================================================================
// Saves this thread's MXCSR, clears FTZ (bit 15) and DAZ (bit 6), and restores the saved MXCSR
// (sticky status flags included) on scope exit. Used on persistent worker threads, whose MXCSR is
// whatever an earlier job left there, before entering an IR unit that declares ftz_daz=off.
class ScopedFtzDazOff {
public:
    ScopedFtzDazOff() noexcept : saved_(_mm_getcsr()) { _mm_setcsr(saved_ & ~0x8040u); }
    ~ScopedFtzDazOff() { _mm_setcsr(saved_); }
    ScopedFtzDazOff(const ScopedFtzDazOff&) = delete;
    ScopedFtzDazOff& operator=(const ScopedFtzDazOff&) = delete;

private:
    unsigned saved_;
};

// =====================================================================================
// PcorePinGuard
// =====================================================================================
class PcorePinGuard {
public:
    PcorePinGuard() = default;
    PcorePinGuard(const PcorePinGuard&) = delete;
    PcorePinGuard& operator=(const PcorePinGuard&) = delete;
    PcorePinGuard(PcorePinGuard&& o) noexcept { *this = std::move(o); }
    PcorePinGuard& operator=(PcorePinGuard&& o) noexcept {
        if (this != &o) {
            restore();
#ifdef _WIN32
            prev_mask_ = std::exchange(o.prev_mask_, 0);
#else
            prev_mask_ = o.prev_mask_;
            has_prev_ = std::exchange(o.has_prev_, false);
#endif
            logical_ = o.logical_;
            efficiency_class_ = o.efficiency_class_;
            hybrid_ = o.hybrid_;
            pcores_ = o.pcores_;
            ecores_ = o.ecores_;
            smt_ = o.smt_;
        }
        return *this;
    }
    ~PcorePinGuard() { restore(); }

#ifndef _WIN32
    // Linux: physical cores from /sys/devices/system/cpu/cpu*/topology (package, core_id) inside the
    // startup process affinity mask; the highest-numbered core of the highest efficiency class, pinned
    // on its lowest logical CPU (its SMT siblings stay idle).
    static std::expected<PcorePinGuard, std::string> pin() {
        const std::vector<plat::CpuCore> cores = plat::enumerate_cpu_cores(true);
        if (cores.empty()) return std::unexpected(std::string("no usable processor cores in the process affinity mask"));
        uint8_t max_eff = 0;
        for (const plat::CpuCore& c : cores) max_eff = std::max(max_eff, c.efficiency_class);
        PcorePinGuard g;
        g.hybrid_ = max_eff > 0;
        for (const plat::CpuCore& c : cores) (c.efficiency_class == max_eff ? g.pcores_ : g.ecores_)++;
        if (!g.hybrid_) g.ecores_ = 0;
        const plat::CpuCore* best = nullptr;
        for (const plat::CpuCore& c : cores) {
            if (c.efficiency_class == max_eff && (!best || c.cpus.back() > best->cpus.back())) best = &c;
        }
        if (!best) return std::unexpected(std::string("no usable processor core found"));
        const int idx = best->cpus.front();
        if (pthread_getaffinity_np(pthread_self(), sizeof(g.prev_mask_), &g.prev_mask_) != 0) {
            return std::unexpected(std::string("pthread_getaffinity_np failed"));
        }
        g.has_prev_ = true;  // from here on, g's destructor restores the previous mask (also on failure)
        if (!plat::pin_current_thread(idx, nullptr)) {
            return std::unexpected(std::format("pinning did not take effect (on cpu {}, wanted {})", sched_getcpu(), idx));
        }
        g.logical_ = idx;
        g.efficiency_class_ = best->efficiency_class;
        g.smt_ = best->threads > 1;
        return g;
    }
#else
    static std::expected<PcorePinGuard, std::string> pin() {
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || len == 0) {
            return std::unexpected(win32_error("GetLogicalProcessorInformationEx(size)"));
        }
        std::vector<uint8_t> buf(len);
        auto* first = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
        if (!GetLogicalProcessorInformationEx(RelationProcessorCore, first, &len)) {
            return std::unexpected(win32_error("GetLogicalProcessorInformationEx"));
        }
        DWORD_PTR proc_mask = 0, sys_mask = 0;
        if (!GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask)) {
            return std::unexpected(win32_error("GetProcessAffinityMask"));
        }
        struct Core {
            KAFFINITY mask;
            BYTE eff;
            bool smt;
        };
        std::vector<Core> cores;
        BYTE max_eff = 0;
        for (DWORD off = 0; off < len;) {
            const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
            off += info->Size;
            if (info->Relationship != RelationProcessorCore || info->Size == 0) continue;
            const PROCESSOR_RELATIONSHIP& pr = info->Processor;
            if (pr.GroupCount < 1 || pr.GroupMask[0].Group != 0) continue;  // single-group host
            const KAFFINITY m = pr.GroupMask[0].Mask & KAFFINITY(proc_mask);
            if (m == 0) continue;
            cores.push_back(Core{m, pr.EfficiencyClass, (pr.Flags & LTP_PC_SMT) != 0});
            max_eff = std::max(max_eff, pr.EfficiencyClass);
        }
        if (cores.empty()) return std::unexpected(std::string("no usable processor cores in group 0"));
        PcorePinGuard g;
        g.hybrid_ = max_eff > 0;
        for (const Core& c : cores) (c.eff == max_eff ? g.pcores_ : g.ecores_)++;
        if (!g.hybrid_) g.ecores_ = 0;
        // Highest-numbered core in the highest EfficiencyClass (P-cores on hybrid hosts;
        // works uniformly on non-hybrid hosts where max_eff == 0). Keeps clear of CPU 0.
        const Core* best = nullptr;
        for (const Core& c : cores) {
            if (c.eff == max_eff && (!best || c.mask > best->mask)) best = &c;
        }
        if (!best) return std::unexpected(std::string("no usable processor core found"));
        const KAFFINITY one = best->mask & (~best->mask + 1);  // lowest logical thread of the core
        unsigned long idx = 0;
        _BitScanForward64(&idx, one);
        g.prev_mask_ = SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(one));
        if (g.prev_mask_ == 0) return std::unexpected(win32_error("SetThreadAffinityMask"));
        SwitchToThread();
        g.logical_ = int(idx);
        g.efficiency_class_ = best->eff;
        g.smt_ = best->smt;
        if (GetCurrentProcessorNumber() != idx) {
            return std::unexpected(std::format("pinning did not take effect (on cpu {}, wanted {})",
                                               GetCurrentProcessorNumber(), idx));
        }
        return g;
    }
#endif

    int logical_processor() const noexcept { return logical_; }
    int efficiency_class() const noexcept { return efficiency_class_; }
    bool hybrid() const noexcept { return hybrid_; }
    int pcore_count() const noexcept { return pcores_; }
    int ecore_count() const noexcept { return ecores_; }
    bool smt() const noexcept { return smt_; }

private:
#ifdef _WIN32
    void restore() noexcept {
        if (prev_mask_) SetThreadAffinityMask(GetCurrentThread(), prev_mask_);
        prev_mask_ = 0;
    }
    DWORD_PTR prev_mask_ = 0;
#else
    void restore() noexcept {
        if (has_prev_) plat::restore_thread_affinity(prev_mask_);
        has_prev_ = false;
    }
    cpu_set_t prev_mask_{};
    bool has_prev_ = false;
#endif
    int logical_ = -1;
    int efficiency_class_ = 0;
    bool hybrid_ = false;
    int pcores_ = 0, ecores_ = 0;
    bool smt_ = false;
};

// =====================================================================================
// Verified FFI ingress gates
// =====================================================================================
using DotRawFn = float (JOT_MS_ABI*)(uint64_t, const float*, const float*, const abi::JotRodata*);
using FilterRawFn = uint64_t (JOT_MS_ABI*)(uint64_t, const float*, float*, const abi::FilterCtx*);
using ProbeFn = uint64_t (JOT_MS_ABI*)(uint64_t, uint64_t);

namespace ffi_detail {

inline std::expected<void, std::string> check_region(const char* name, const void* p, uint64_t n, uint32_t align) {
    if (n == 0) return {};
    if (p == nullptr) return std::unexpected(std::format("ffi.ingress_gate: {} is NULL with N={}", name, n));
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if (a % align != 0) {
        return std::unexpected(std::format("ffi.ingress_gate: {} = {} violates proof.align({}, {})", name, p, name, align));
    }
    const uint64_t bytes = n * 4u;  // caller guarantees n <= UINT64_MAX/4
    if (a > UINTPTR_MAX - bytes) return std::unexpected(std::format("ffi.ingress_gate: {} + 4N wraps the address space", name));
    return {};
}

// fp.mode(.., ftz_daz=off): MXCSR.FTZ (bit 15) and MXCSR.DAZ (bit 6) must both be clear. Every IR
// unit declares ftz_daz=off, so a caller thread with FTZ/DAZ set would silently flush subnormal
// inputs / results the certificates prove exact (or bounded): the gates refuse such callers.
inline bool mxcsr_ftz_daz_off() noexcept { return (_mm_getcsr() & 0x8040u) == 0; }
inline constexpr const char* kFtzDazRejected = "ffi.ingress_gate: MXCSR FTZ/DAZ set (fp.mode ftz_daz=off)";

inline bool disjoint(const void* x, const void* y, uint64_t n) {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(x), b0 = reinterpret_cast<uintptr_t>(y);
    const uintptr_t a1 = a0 + n * 4u, b1 = b0 + n * 4u;
    return a1 <= b0 || b1 <= a0;
}

}  // namespace ffi_detail

// float dot_f32(uint64_t N, const float* A, const float* B)
inline std::expected<float, std::string> ffi_call_dot_f32(const ExecutableUnit& u, uint64_t N, const float* A,
                                                          const float* B) {
    if (!u.loaded() || u.abi() != abi::KernelAbi::DotF32) {
        return std::unexpected(std::string("ffi.ingress_gate: unit is not a verified dot_f32 unit"));
    }
    if (N > UINT64_MAX / 4) return std::unexpected(std::string("ffi.ingress_gate: N > UINT64_MAX/4"));
    if (!ffi_detail::mxcsr_ftz_daz_off()) return std::unexpected(std::string(ffi_detail::kFtzDazRejected));
    if (N > 0) {
        if (auto r = ffi_detail::check_region("A", A, N, u.required_align()); !r) return std::unexpected(r.error());
        if (auto r = ffi_detail::check_region("B", B, N, u.required_align()); !r) return std::unexpected(r.error());
        if (!ffi_detail::disjoint(A, B, N)) return std::unexpected(std::string("ffi.ingress_gate: region.disjoint(A, B) violated"));
    }
    _mm_lfence();  // no speculative entry into the kernel with unchecked arguments
    return invoke_unit(u.entry<DotRawFn>(), N, A, B, &abi::kRodata);
}

// uint64_t branchless_filter_gt_f32(uint64_t N, const float* A, float* out, float thr)
inline std::expected<uint64_t, std::string> ffi_call_filter_gt_f32(const ExecutableUnit& u, uint64_t N, const float* A,
                                                                   float* out, float thr) {
    if (!u.loaded() || u.abi() != abi::KernelAbi::FilterGtF32) {
        return std::unexpected(std::string("ffi.ingress_gate: unit is not a verified filter_gt_f32 unit"));
    }
    if (N > UINT64_MAX / 4) return std::unexpected(std::string("ffi.ingress_gate: N > UINT64_MAX/4"));
    if (!ffi_detail::mxcsr_ftz_daz_off()) return std::unexpected(std::string(ffi_detail::kFtzDazRejected));
    if (N > 0) {
        if (auto r = ffi_detail::check_region("A", A, N, u.required_align()); !r) return std::unexpected(r.error());
        if (auto r = ffi_detail::check_region("out", out, N, u.required_align()); !r) return std::unexpected(r.error());
        if (!ffi_detail::disjoint(A, out, N)) {
            return std::unexpected(std::string("ffi.ingress_gate: region.disjoint(A, out) violated"));
        }
    }
    const abi::FilterCtx ctx{thr, 0u, &abi::kRodata};
    _mm_lfence();
    return invoke_unit(u.entry<FilterRawFn>(), N, A, out, &ctx);
}

// =====================================================================================
// Phase 1 gates: template-free `uop.lower(wave_ssa)` units (generic KernelCtx ABI)
// =====================================================================================
// rcx, rdx, r8 carry the first @axiom parameters bound by abi.reg_graph in(...); r9 = &ctx.
// Every parameter is also mirrored in the KernelCtx (signature order) so the generic
// compiler can rematerialize instead of spilling; the context is immutable to the unit.
using AxpyRawFn = void (JOT_MS_ABI*)(uint64_t, const float*, float*, const abi::KernelCtx*);
using ClampSumRawFn = float (JOT_MS_ABI*)(uint64_t, const float*, const void*, const abi::KernelCtx*);
using SpmvRawFn = void (JOT_MS_ABI*)(uint64_t, const uint32_t*, const uint32_t*, const abi::KernelCtx*);

namespace ffi_detail {

inline uint64_t f32_bits(float f) { return uint64_t(std::bit_cast<uint32_t>(f)); }
inline uint64_t ptr_bits(const void* p) { return uint64_t(reinterpret_cast<uintptr_t>(p)); }

// [a, a + abytes) and [b, b + bbytes) do not intersect (empty ranges never intersect).
inline bool disjoint_bytes(const void* a, uint64_t abytes, const void* b, uint64_t bbytes) {
    if (abytes == 0 || bbytes == 0) return true;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a), b0 = reinterpret_cast<uintptr_t>(b);
    return a0 + abytes <= b0 || b0 + bbytes <= a0;
}

}  // namespace ffi_detail

// void axpy_f32(uint64_t N, const float* X, float* Y, float alpha): Y[i] = fma(alpha, X[i], Y[i])
inline std::expected<void, std::string> ffi_call_axpy_f32(const ExecutableUnit& u, uint64_t N, const float* X, float* Y,
                                                          float alpha) {
    if (!u.loaded() || u.abi() != abi::KernelAbi::AxpyF32) {
        return std::unexpected(std::string("ffi.ingress_gate: unit is not a verified axpy_f32 unit"));
    }
    if (N > UINT64_MAX / 4) return std::unexpected(std::string("ffi.ingress_gate: N > UINT64_MAX/4"));
    if (!ffi_detail::mxcsr_ftz_daz_off()) return std::unexpected(std::string(ffi_detail::kFtzDazRejected));
    if (N > 0) {
        if (auto r = ffi_detail::check_region("X", X, N, u.required_align()); !r) return std::unexpected(r.error());
        if (auto r = ffi_detail::check_region("Y", Y, N, u.required_align()); !r) return std::unexpected(r.error());
        if (!ffi_detail::disjoint(X, Y, N)) return std::unexpected(std::string("ffi.ingress_gate: region.disjoint(X, Y) violated"));
    }
    const abi::KernelCtx ctx{&abi::kRodata, {N, ffi_detail::ptr_bits(X), ffi_detail::ptr_bits(Y), ffi_detail::f32_bits(alpha)}};
    _mm_lfence();
    invoke_unit(u.entry<AxpyRawFn>(), N, X, Y, &ctx);
    return {};
}

// float clamp_sum_f32(uint64_t N, const float* A, float lo, float hi) = sum fmin(hi, fmax(lo, A[i]))
//   fmax(x, y) := x > y ? x : y, fmin(x, y) := x < y ? x : y   (x86 maxps/minps operand order)
inline std::expected<float, std::string> ffi_call_clamp_sum_f32(const ExecutableUnit& u, uint64_t N, const float* A, float lo,
                                                                float hi) {
    if (!u.loaded() || u.abi() != abi::KernelAbi::ClampSumF32) {
        return std::unexpected(std::string("ffi.ingress_gate: unit is not a verified clamp_sum_f32 unit"));
    }
    if (N > UINT64_MAX / 4) return std::unexpected(std::string("ffi.ingress_gate: N > UINT64_MAX/4"));
    if (!ffi_detail::mxcsr_ftz_daz_off()) return std::unexpected(std::string(ffi_detail::kFtzDazRejected));
    if (N > 0) {
        if (auto r = ffi_detail::check_region("A", A, N, u.required_align()); !r) return std::unexpected(r.error());
    }
    const abi::KernelCtx ctx{&abi::kRodata, {N, ffi_detail::ptr_bits(A), ffi_detail::f32_bits(lo), ffi_detail::f32_bits(hi)}};
    _mm_lfence();
    return invoke_unit(u.entry<ClampSumRawFn>(), N, A, nullptr, &ctx);
}

// =====================================================================================
// SealedCsrMatrix -- validate once (O(NRows + NNZ)), then immutable
// =====================================================================================
// seal() copies the caller's arrays into private memory FIRST and validates the copy (no
// time-of-check/time-of-use window), then flips the pages to PAGE_READONLY and records a
// SHA-256 over the sealed image. The witnesses the TCB accepted for the unit --
// req proof.sealed(row_ptr | col_idx | val), region<csr_ptr<NNZ>, NRows+1>,
// region<index<X>, NNZ> -- are discharged here:
//   row_ptr[0] == 0, row_ptr monotone, row_ptr[NRows] == NNZ          (csr_ptr<NNZ>)
//   col_idx[k] < NCols <= INT32_MAX for every k                       (index<X>; vgatherdps
//                                                                      sign-extends dword lanes)
// so ffi_call_spmv_csr_f32 needs only O(1) checks per call.
class SealedCsrMatrix {
public:
    SealedCsrMatrix() = default;
    SealedCsrMatrix(const SealedCsrMatrix&) = delete;
    SealedCsrMatrix& operator=(const SealedCsrMatrix&) = delete;
    SealedCsrMatrix(SealedCsrMatrix&& o) noexcept { *this = std::move(o); }
    SealedCsrMatrix& operator=(SealedCsrMatrix&& o) noexcept {
        if (this != &o) {
            release();
            mem_ = std::exchange(o.mem_, nullptr);
            bytes_ = std::exchange(o.bytes_, 0);
            nrows_ = o.nrows_;
            ncols_ = o.ncols_;
            nnz_ = o.nnz_;
            row_ptr_ = o.row_ptr_;
            col_idx_ = o.col_idx_;
            val_ = o.val_;
            digest_ = o.digest_;
        }
        return *this;
    }
    ~SealedCsrMatrix() { release(); }

    static constexpr uint64_t kMaxCols = 0x7FFFFFFFull;  // dword gather lanes are signed

    static std::expected<SealedCsrMatrix, std::string> seal(uint64_t nrows, uint64_t ncols, const uint32_t* row_ptr,
                                                            const uint32_t* col_idx, const float* val) {
        auto bad = [](std::string m) { return std::unexpected(std::format("csr.seal: {}", std::move(m))); };
        if (nrows > 0xFFFFFFFEull) return bad(std::format("NRows = {} exceeds u32_max - 1", nrows));
        if (ncols == 0 || ncols > kMaxCols) return bad(std::format("NCols = {} outside [1, 2^31 - 1]", ncols));
        if (row_ptr == nullptr) return bad("row_ptr is NULL");
        // Natural alignment is checked before any pointer is dereferenced or copied: an
        // unaligned u32/f32 pointer is not a valid object pointer of that type.
        auto misaligned = [](const void* p, size_t a) { return p != nullptr && reinterpret_cast<uintptr_t>(p) % a != 0; };
        if (misaligned(row_ptr, alignof(uint32_t))) return bad(std::format("row_ptr is not {}-byte aligned", alignof(uint32_t)));
        if (misaligned(col_idx, alignof(uint32_t))) return bad(std::format("col_idx is not {}-byte aligned", alignof(uint32_t)));
        if (misaligned(val, alignof(float))) return bad(std::format("val is not {}-byte aligned", alignof(float)));
        const uint64_t rp_bytes = (nrows + 1) * 4;
        const uintptr_t rp0 = reinterpret_cast<uintptr_t>(row_ptr);
        if (rp0 > UINTPTR_MAX - rp_bytes) return bad("row_ptr + 4*(NRows+1) wraps the address space");
        // Read the CSR shape once (copy), then validate only the copy.
        const uint64_t nnz_claim = row_ptr[nrows];
        const uint64_t ci_bytes = nnz_claim * 4, v_bytes = nnz_claim * 4;
        if (nnz_claim > 0) {
            if (col_idx == nullptr) return bad(std::format("col_idx is NULL with NNZ = {}", nnz_claim));
            if (val == nullptr) return bad(std::format("val is NULL with NNZ = {}", nnz_claim));
            if (reinterpret_cast<uintptr_t>(col_idx) > UINTPTR_MAX - ci_bytes) return bad("col_idx + 4*NNZ wraps the address space");
            if (reinterpret_cast<uintptr_t>(val) > UINTPTR_MAX - v_bytes) return bad("val + 4*NNZ wraps the address space");
            if (!ffi_detail::disjoint_bytes(row_ptr, rp_bytes, col_idx, ci_bytes) ||
                !ffi_detail::disjoint_bytes(row_ptr, rp_bytes, val, v_bytes) ||
                !ffi_detail::disjoint_bytes(col_idx, ci_bytes, val, v_bytes)) {
                return bad("row_ptr / col_idx / val overlap (region.disjoint)");
            }
        }
        auto align64 = [](uint64_t x) { return (x + 63) & ~uint64_t(63); };
        const uint64_t off_ci = align64(rp_bytes), off_v = off_ci + align64(ci_bytes);
        const uint64_t total = std::max<uint64_t>(off_v + align64(v_bytes), 64);
        SealedCsrMatrix m;
#ifdef _WIN32
        m.mem_ = VirtualAlloc(nullptr, size_t(total), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!m.mem_) return std::unexpected(win32_error("csr.seal: VirtualAlloc"));
#else
        void* mem = mmap(nullptr, size_t(total), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) return std::unexpected(sys_error("csr.seal: mmap"));
        m.mem_ = mem;
#endif
        m.bytes_ = size_t(total);
        auto* base = static_cast<uint8_t*>(m.mem_);
        auto* rp = reinterpret_cast<uint32_t*>(base);
        auto* ci = reinterpret_cast<uint32_t*>(base + off_ci);
        auto* v = reinterpret_cast<float*>(base + off_v);
        std::memcpy(rp, row_ptr, size_t(rp_bytes));
        if (nnz_claim > 0) {
            std::memcpy(ci, col_idx, size_t(ci_bytes));
            std::memcpy(v, val, size_t(v_bytes));
        }
        // ---- validate the private copy -------------------------------------------------------
        if (rp[0] != 0) return bad(std::format("row_ptr[0] = {} (must be 0)", rp[0]));
        for (uint64_t r = 0; r < nrows; ++r) {
            if (rp[r + 1] < rp[r]) {
                return bad(std::format("row_ptr not monotone: row_ptr[{}] = {} > row_ptr[{}] = {}", r, rp[r], r + 1, rp[r + 1]));
            }
        }
        if (rp[nrows] != nnz_claim) return bad("row_ptr[NRows] changed while sealing (concurrent writer)");
        for (uint64_t k = 0; k < nnz_claim; ++k) {
            if (ci[k] >= ncols) return bad(std::format("col_idx[{}] = {} >= NCols = {} (index<X> domain)", k, ci[k], ncols));
        }
#ifdef _WIN32
        DWORD old = 0;
        if (!VirtualProtect(m.mem_, m.bytes_, PAGE_READONLY, &old)) return std::unexpected(win32_error("csr.seal: VirtualProtect(PAGE_READONLY)"));
#else
        if (mprotect(m.mem_, m.bytes_, PROT_READ) != 0) return std::unexpected(sys_error("csr.seal: mprotect(PROT_READ)"));
#endif
        m.nrows_ = nrows;
        m.ncols_ = ncols;
        m.nnz_ = nnz_claim;
        m.row_ptr_ = rp;
        m.col_idx_ = ci;
        m.val_ = v;
        m.digest_ = m.compute_digest();
        return m;
    }

    bool sealed() const noexcept { return mem_ != nullptr; }
    uint64_t nrows() const noexcept { return nrows_; }
    uint64_t ncols() const noexcept { return ncols_; }
    uint64_t nnz() const noexcept { return nnz_; }
    const uint32_t* row_ptr() const noexcept { return row_ptr_; }
    const uint32_t* col_idx() const noexcept { return col_idx_; }
    const float* val() const noexcept { return val_; }
    const void* image() const noexcept { return mem_; }
    size_t image_bytes() const noexcept { return bytes_; }
    const Digest& digest() const noexcept { return digest_; }
    // O(NNZ) re-hash of the sealed image (audit only; never needed on the call path).
    bool intact() const { return sealed() && compute_digest() == digest_; }

private:
    Digest compute_digest() const {
        Sha256 h;
        const uint64_t hdr[3] = {nrows_, ncols_, nnz_};
        h.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(hdr), sizeof(hdr)));
        h.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(row_ptr_), size_t(nrows_ + 1) * 4));
        h.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(col_idx_), size_t(nnz_) * 4));
        h.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(val_), size_t(nnz_) * 4));
        return h.finish();
    }
    void release() noexcept {
#ifdef _WIN32
        if (mem_) VirtualFree(mem_, 0, MEM_RELEASE);
#else
        if (mem_) munmap(mem_, bytes_);
#endif
        mem_ = nullptr;
    }
    void* mem_ = nullptr;
    size_t bytes_ = 0;
    uint64_t nrows_ = 0, ncols_ = 0, nnz_ = 0;
    const uint32_t* row_ptr_ = nullptr;
    const uint32_t* col_idx_ = nullptr;
    const float* val_ = nullptr;
    Digest digest_{};
};

// void spmv_csr_f32(sealed A, const float* X, uint64_t ncols, float* Y): Y = A * X
// O(1) checks only: the matrix was validated by SealedCsrMatrix::seal().
inline std::expected<void, std::string> ffi_call_spmv_csr_f32(const ExecutableUnit& u, const SealedCsrMatrix& A,
                                                              const float* X, uint64_t ncols, float* Y) {
    if (!u.loaded() || u.abi() != abi::KernelAbi::SpmvCsrF32) {
        return std::unexpected(std::string("ffi.ingress_gate: unit is not a verified spmv_csr_f32 unit"));
    }
    if (!A.sealed()) return std::unexpected(std::string("ffi.ingress_gate: matrix is not sealed (SealedCsrMatrix::seal)"));
    if (!ffi_detail::mxcsr_ftz_daz_off()) return std::unexpected(std::string(ffi_detail::kFtzDazRejected));
    if (ncols != A.ncols()) {
        return std::unexpected(std::format("ffi.ingress_gate: len(X) = {} != sealed NCols = {} (index<X> domain)", ncols, A.ncols()));
    }
    const uint64_t nrows = A.nrows();
    if (auto r = ffi_detail::check_region("X", X, ncols, u.required_align()); !r) return std::unexpected(r.error());
    if (nrows > 0) {
        if (auto r = ffi_detail::check_region("Y", Y, nrows, u.required_align()); !r) return std::unexpected(r.error());
    }
    if (!ffi_detail::disjoint_bytes(X, ncols * 4, Y, nrows * 4)) {
        return std::unexpected(std::string("ffi.ingress_gate: region.disjoint(X, Y) violated"));
    }
    if (!ffi_detail::disjoint_bytes(Y, nrows * 4, A.image(), A.image_bytes()) ||
        !ffi_detail::disjoint_bytes(X, ncols * 4, A.image(), A.image_bytes())) {
        return std::unexpected(std::string("ffi.ingress_gate: X / Y overlap the sealed CSR image"));
    }
    const abi::KernelCtx ctx{&abi::kRodata,
                             {nrows, ffi_detail::ptr_bits(A.row_ptr()), ffi_detail::ptr_bits(A.col_idx()),
                              ffi_detail::ptr_bits(A.val()), ffi_detail::ptr_bits(X), ffi_detail::ptr_bits(Y)}};
    _mm_lfence();
    invoke_unit(u.entry<SpmvRawFn>(), nrows, A.row_ptr(), A.col_idx(), &ctx);
    return {};
}

// =====================================================================================
// Phase 1.2: register-tiled gemm_f32 (6x16 micro-kernel + packed L1/L2 blocking)
// =====================================================================================
using GemmMicroRawFn = void (JOT_MS_ABI*)(const abi::GemmMicroCtx*);

// Reusable 64B-aligned packing buffers (MR = 6 A micro-panels, NR = 16 B micro-panels). A
// benchmark loop that passes the same workspace pays allocation / first-touch page faults once.
class GemmWorkspace {
public:
    GemmWorkspace() = default;
    GemmWorkspace(const GemmWorkspace&) = delete;
    GemmWorkspace& operator=(const GemmWorkspace&) = delete;
    ~GemmWorkspace() { release(); }

    bool reserve(size_t a_floats, size_t b_floats) {
        if (a_floats > a_cap_) {
            float* p = alloc(a_floats);
            if (!p) return false;
            plat::aligned_free(a_);
            a_ = p;
            a_cap_ = a_floats;
        }
        if (b_floats > b_cap_) {
            float* p = alloc(b_floats);
            if (!p) return false;
            plat::aligned_free(b_);
            b_ = p;
            b_cap_ = b_floats;
        }
        return true;
    }
    float* a() const noexcept { return a_; }
    float* b() const noexcept { return b_; }
    size_t a_capacity() const noexcept { return a_cap_; }
    size_t b_capacity() const noexcept { return b_cap_; }

private:
    static float* alloc(size_t n) {
        if (n == 0 || n > (SIZE_MAX - 64) / sizeof(float)) return nullptr;
        auto* p = static_cast<float*>(plat::aligned_malloc(n * sizeof(float), 64));
        if (p) std::memset(p, 0, n * sizeof(float));  // first touch now, never inside a timed call
        return p;
    }
    void release() noexcept {
        plat::aligned_free(a_);
        plat::aligned_free(b_);
        a_ = b_ = nullptr;
        a_cap_ = b_cap_ = 0;
    }
    float* a_ = nullptr;
    float* b_ = nullptr;
    size_t a_cap_ = 0, b_cap_ = 0;
};

namespace ffi_detail {

// a * b without wrapping, as an expected.
inline std::optional<uint64_t> mul_u64(uint64_t a, uint64_t b) {
    if (((a | b) >> 32) != 0 && a != 0 && b > UINT64_MAX / a) return std::nullopt;  // two 32-bit factors never wrap
    return a * b;
}
inline std::optional<uint64_t> add_u64(uint64_t a, uint64_t b) {
    if (b > UINT64_MAX - a) return std::nullopt;
    return a + b;
}
// Byte extent of a row-major rows x cols f32 matrix with leading dimension ld (rows, cols >= 1).
inline std::optional<uint64_t> matrix_bytes(uint64_t rows, uint64_t cols, uint64_t ld) {
    auto span = mul_u64(rows - 1, ld);
    if (!span) return std::nullopt;
    auto elems = add_u64(*span, cols);
    if (!elems) return std::nullopt;
    return mul_u64(*elems, 4);
}
inline bool range_ok(const void* p, uint64_t bytes) { return reinterpret_cast<uintptr_t>(p) <= UINTPTR_MAX - bytes; }

// Domain of the certified Higham postcondition: gamma_f32(K + 2) needs (K + 2) * 2^-24 < 1; the
// IR declares (and Tier 1/2 check) the safe half-range proof.size(K <= 2^23).
inline constexpr uint64_t kGemmMaxK = 8388608;
// alpha is applied after the K-step reduction: an extreme alpha lets the unscaled A*B products
// overflow / underflow although the scaled result is normal, outside the gamma_f32(K + 2) model.
inline bool gemm_scalars_ok(float alpha, float beta) noexcept {
    if (!std::isfinite(alpha) || !std::isfinite(beta)) return false;
    const float a = std::fabs(alpha);
    return alpha == 0.0f || (a >= 0x1p-60f && a <= 0x1p60f);
}
// The packed A micro-panel stride, rounded to 8 floats so every panel keeps proof.align(A_panel, 32).
inline constexpr size_t a_panel_stride(size_t kb) noexcept { return (6 * kb + 7) & ~size_t(7); }

}  // namespace ffi_detail

// gemm_micro_6x16_f32_raw(&ctx): one 6x16 tile, C_tile = alpha * A_panel * B_panel + beta * C_tile.
// Gate: the IR contract of examples/gemm_micro_6x16_f32.jots -- panels non-NULL and 32B aligned,
// C_tile non-NULL and aligned to the unit's proof.align, ldc >= 16 floats, no wrap, C rows disjoint
// from both panels, A_panel disjoint from B_panel, reserved == 0, flags in {0, 1} with
// flags == 1 exactly when beta == 0 (beta_is_zero), K <= 2^23, finite alpha / beta with alpha == 0
// or 2^-60 <= |alpha| <= 2^60, and MXCSR with FTZ = DAZ = 0 (fp.mode ftz_daz=off).
inline std::expected<void, std::string> ffi_call_gemm_micro_6x16_f32(const ExecutableUnit& u, const abi::GemmMicroCtx& ctx) {
    using namespace ffi_detail;
    if (!u.loaded() || u.abi() != abi::KernelAbi::GemmMicro6x16F32) {
        return std::unexpected(std::string("ffi.ingress_gate: unit is not a verified gemm_micro_6x16_f32 unit"));
    }
    if (ctx.reserved != 0 || (ctx.flags & ~uint64_t(1)) != 0) {
        return std::unexpected(std::string("ffi.ingress_gate: GemmMicroCtx.reserved must be 0 and flags must be 0 or 1"));
    }
    if ((ctx.flags == 1) != (ctx.beta == 0.0f)) {
        return std::unexpected(std::string("ffi.ingress_gate: GemmMicroCtx.flags must be 1 exactly when beta == 0"));
    }
    if (!gemm_scalars_ok(ctx.alpha, ctx.beta)) {
        return std::unexpected(std::string("ffi.ingress_gate: alpha / beta must be finite, alpha 0 or within [2^-60, 2^60]"));
    }
    if (!mxcsr_ftz_daz_off()) return std::unexpected(std::string("ffi.ingress_gate: MXCSR FTZ/DAZ set (fp.mode ftz_daz=off)"));
    if (ctx.K > kGemmMaxK) return std::unexpected(std::string("ffi.ingress_gate: K > 8388608 (proof.size)"));
    if (ctx.ldc_bytes < 64 || ctx.ldc_bytes % 4 != 0) {
        return std::unexpected(std::string("ffi.ingress_gate: ldc_bytes must be a multiple of 4 and >= 64 (ldc >= 16)"));
    }
    const uint64_t a_bytes = ctx.K * 24, b_bytes = ctx.K * 64;
    if (ctx.K > 0) {
        if (!ctx.A_panel || !ctx.B_panel) return std::unexpected(std::string("ffi.ingress_gate: A_panel / B_panel is NULL"));
        if (reinterpret_cast<uintptr_t>(ctx.A_panel) % 32 != 0 || reinterpret_cast<uintptr_t>(ctx.B_panel) % 32 != 0) {
            return std::unexpected(std::string("ffi.ingress_gate: A_panel / B_panel violate proof.align(.., 32)"));
        }
        if (!range_ok(ctx.A_panel, a_bytes) || !range_ok(ctx.B_panel, b_bytes)) {
            return std::unexpected(std::string("ffi.ingress_gate: panel extent wraps the address space"));
        }
        if (!disjoint_bytes(ctx.A_panel, a_bytes, ctx.B_panel, b_bytes)) {
            return std::unexpected(std::string("ffi.ingress_gate: A_panel overlaps B_panel (region.disjoint)"));
        }
    }
    if (!ctx.C_tile) return std::unexpected(std::string("ffi.ingress_gate: C_tile is NULL"));
    if (reinterpret_cast<uintptr_t>(ctx.C_tile) % u.required_align() != 0) {
        return std::unexpected(std::format("ffi.ingress_gate: C_tile violates proof.align(C_tile, {})", u.required_align()));
    }
    const auto c_span = mul_u64(ctx.ldc_bytes, 5);
    const auto c_bytes = c_span ? add_u64(*c_span, 64) : std::nullopt;
    if (!c_bytes || !range_ok(ctx.C_tile, *c_bytes)) return std::unexpected(std::string("ffi.ingress_gate: C_tile extent wraps"));
    if (ctx.K > 0 && (!disjoint_bytes(ctx.C_tile, *c_bytes, ctx.A_panel, a_bytes) || !disjoint_bytes(ctx.C_tile, *c_bytes, ctx.B_panel, b_bytes))) {
        return std::unexpected(std::string("ffi.ingress_gate: C_tile overlaps A_panel / B_panel (region.disjoint)"));
    }
    _mm_lfence();
    invoke_unit(u.entry<GemmMicroRawFn>(), &ctx);
    return {};
}

namespace ffi_detail {

// Packs rows [0, mb) x cols [0, kb) of A (leading dimension lda) into ceil(mb/6) MR = 6 micro-panels
// laid out k-major: panel p, step k -> 6 consecutive floats (rows 6p..6p+5, zero-padded past mb).
// Panel p starts at out + p * a_panel_stride(kb), a multiple of 32 bytes (proof.align(A_panel, 32)).
inline void pack_a_panel(const float* A, size_t lda, size_t mb, size_t kb, float* out) {
    const size_t stride = a_panel_stride(kb);
    for (size_t p = 0; p * 6 < mb; ++p) {
        const size_t rows = std::min<size_t>(6, mb - p * 6);
        float* dst = out + p * stride;
        const float* src = A + p * 6 * lda;
        if (rows == 6) {
            for (size_t k = 0; k < kb; ++k) {
                dst[6 * k + 0] = src[0 * lda + k];
                dst[6 * k + 1] = src[1 * lda + k];
                dst[6 * k + 2] = src[2 * lda + k];
                dst[6 * k + 3] = src[3 * lda + k];
                dst[6 * k + 4] = src[4 * lda + k];
                dst[6 * k + 5] = src[5 * lda + k];
            }
        } else {
            for (size_t k = 0; k < kb; ++k) {
                for (size_t i = 0; i < 6; ++i) dst[6 * k + i] = i < rows ? src[i * lda + k] : 0.0f;
            }
        }
    }
}

// Packs rows [0, kb) x cols [0, nb) of B (leading dimension ldb) into ceil(nb/16) NR = 16
// micro-panels: panel q, step k -> 16 consecutive floats (cols 16q..16q+15, zero-padded past nb).
inline void pack_b_panel(const float* B, size_t ldb, size_t kb, size_t nb, float* out) {
    for (size_t q = 0; q * 16 < nb; ++q) {
        const size_t cols = std::min<size_t>(16, nb - q * 16);
        float* dst = out + q * 16 * kb;
        const float* src = B + q * 16;
        for (size_t k = 0; k < kb; ++k) {
            std::memcpy(dst + 16 * k, src + k * ldb, cols * sizeof(float));
            for (size_t j = cols; j < 16; ++j) dst[16 * k + j] = 0.0f;
        }
    }
}

}  // namespace ffi_detail

// C[M x N] = alpha * A[M x K] * B[K x N] + beta * C   (row-major, leading dimensions lda / ldb / ldc)
//   beta == 0: C is never read (NaN / uninitialised C is overwritten), BLAS convention.
//   M == 0 || N == 0: no-op.  K == 0: C = beta * C (C = 0 when beta == 0).
// Blocking (Goto): jc over N by nc, pc over K by kc (B panel packed once per (jc, pc)), ic over
// M by mc (A panel packed per ic), then 6x16 micro-tiles. A tile goes straight to C when it is
// full (6x16) and its C base satisfies the unit's proof.align(C_tile, 32); every other tile runs on
// a 32B-aligned stack tile edge_c[6 * 16] whose valid [m_rem x n_rem] window alone is read from /
// written back to C -- zero out-of-bounds access even against PAGE_NOACCESS guard pages.
inline std::expected<void, std::string> ffi_call_gemm_f32(const ExecutableUnit& u, size_t M, size_t N, size_t K, float alpha,
                                                          const float* A, size_t lda, const float* B, size_t ldb, float beta,
                                                          float* C, size_t ldc, size_t mc = 72, size_t kc = 256, size_t nc = 192,
                                                          GemmWorkspace* ws = nullptr) {
    using namespace ffi_detail;
    if (!u.loaded() || u.abi() != abi::KernelAbi::GemmMicro6x16F32) {
        return std::unexpected(std::string("ffi.ingress_gate: unit is not a verified gemm_micro_6x16_f32 unit"));
    }
    if (mc < 6 || mc % 6 != 0 || mc > 6 * 1024 || nc < 16 || nc % 16 != 0 || nc > 16 * 1024 || kc < 1 || kc > 16384) {
        return std::unexpected(std::string("ffi.ingress_gate: blocking needs mc = 6*i, nc = 16*j (i, j <= 1024), 1 <= kc <= 16384"));
    }
    if (M == 0 || N == 0) return {};
    if (!gemm_scalars_ok(alpha, beta)) {
        return std::unexpected(std::string("ffi.ingress_gate: alpha / beta must be finite, alpha 0 or within [2^-60, 2^60]"));
    }
    if (!mxcsr_ftz_daz_off()) return std::unexpected(std::string("ffi.ingress_gate: MXCSR FTZ/DAZ set (fp.mode ftz_daz=off)"));
    if (!C) return std::unexpected(std::string("ffi.ingress_gate: C is NULL"));
    if (ldc < N) return std::unexpected(std::string("ffi.ingress_gate: ldc < N"));
    const auto c_bytes = matrix_bytes(M, N, ldc);
    if (!c_bytes || !range_ok(C, *c_bytes)) return std::unexpected(std::string("ffi.ingress_gate: C extent overflows / wraps"));
    if (K > 0) {
        if (!A || !B) return std::unexpected(std::string("ffi.ingress_gate: A / B is NULL"));
        if (lda < K) return std::unexpected(std::string("ffi.ingress_gate: lda < K"));
        if (ldb < N) return std::unexpected(std::string("ffi.ingress_gate: ldb < N"));
        if (K > UINT64_MAX / 64) return std::unexpected(std::string("ffi.ingress_gate: K > u64_max / 64"));
        const auto a_bytes = matrix_bytes(M, K, lda), b_bytes = matrix_bytes(K, N, ldb);
        if (!a_bytes || !range_ok(A, *a_bytes)) return std::unexpected(std::string("ffi.ingress_gate: A extent overflows / wraps"));
        if (!b_bytes || !range_ok(B, *b_bytes)) return std::unexpected(std::string("ffi.ingress_gate: B extent overflows / wraps"));
        // A == B (A * A) is allowed: both are read-only. C must be disjoint from both.
        if (!disjoint_bytes(C, *c_bytes, A, *a_bytes) || !disjoint_bytes(C, *c_bytes, B, *b_bytes)) {
            return std::unexpected(std::string("ffi.ingress_gate: C overlaps A or B (region.disjoint)"));
        }
        // A caller-supplied workspace is overwritten by packing: no operand may live inside it.
        if (ws) {
            const uint64_t wa = uint64_t(ws->a_capacity()) * sizeof(float), wb = uint64_t(ws->b_capacity()) * sizeof(float);
            const bool a_ok = !ws->a() || (disjoint_bytes(ws->a(), wa, A, *a_bytes) && disjoint_bytes(ws->a(), wa, B, *b_bytes) &&
                                           disjoint_bytes(ws->a(), wa, C, *c_bytes));
            const bool b_ok = !ws->b() || (disjoint_bytes(ws->b(), wb, A, *a_bytes) && disjoint_bytes(ws->b(), wb, B, *b_bytes) &&
                                           disjoint_bytes(ws->b(), wb, C, *c_bytes));
            if (!a_ok || !b_ok) return std::unexpected(std::string("ffi.ingress_gate: A, B or C overlaps the GemmWorkspace"));
        }
    }
    if (K == 0) {  // C = beta * C, never reading C when beta == 0
        for (size_t i = 0; i < M; ++i) {
            float* row = C + i * ldc;
            if (beta == 0.0f) {
                std::fill(row, row + N, 0.0f);
            } else {
                for (size_t j = 0; j < N; ++j) row[j] *= beta;
            }
        }
        return {};
    }
    static thread_local GemmWorkspace tls_ws;
    GemmWorkspace& W = ws ? *ws : tls_ws;
    const size_t mcb = std::min(mc, (M + 5) / 6 * 6), ncb = std::min(nc, (N + 15) / 16 * 16), kcb = std::min(kc, K);
    if (!W.reserve(mcb / 6 * a_panel_stride(kcb), ncb * kcb)) return std::unexpected(std::string("ffi.gemm: workspace allocation failed"));
    float* const Ap = W.a();
    float* const Bp = W.b();
    const GemmMicroRawFn kernel = u.entry<GemmMicroRawFn>();
    const uint32_t c_align = u.required_align();
    _mm_lfence();  // no speculative entry into the kernel with unchecked arguments

    alignas(64) abi::GemmMicroCtx ctx{};
    alignas(64) float edge_c[6 * 16];
    for (size_t jc = 0; jc < N; jc += nc) {
        const size_t nb = std::min(nc, N - jc);
        for (size_t pc = 0; pc < K; pc += kc) {
            const size_t kb = std::min(kc, K - pc);
            pack_b_panel(B + pc * ldb + jc, ldb, kb, nb, Bp);
            const float beta_eff = pc == 0 ? beta : 1.0f;
            const uint64_t flags = beta_eff == 0.0f ? 1u : 0u;
            for (size_t ic = 0; ic < M; ic += mc) {
                const size_t mb = std::min(mc, M - ic);
                pack_a_panel(A + ic * lda + pc, lda, mb, kb, Ap);
                for (size_t jr = 0; jr * 16 < nb; ++jr) {
                    const size_t n_rem = std::min<size_t>(16, nb - jr * 16);
                    for (size_t ir = 0; ir * 6 < mb; ++ir) {
                        const size_t m_rem = std::min<size_t>(6, mb - ir * 6);
                        float* ct = C + (ic + ir * 6) * ldc + jc + jr * 16;
                        ctx.A_panel = Ap + ir * a_panel_stride(kb);
                        ctx.B_panel = Bp + jr * 16 * kb;
                        ctx.K = kb;
                        ctx.alpha = alpha;
                        ctx.beta = beta_eff;
                        ctx.flags = flags;
                        ctx.reserved = 0;
                        const bool direct = m_rem == 6 && n_rem == 16 && reinterpret_cast<uintptr_t>(ct) % c_align == 0;
                        if (direct) {
                            ctx.C_tile = ct;
                            ctx.ldc_bytes = uint64_t(ldc) * 4;
                            invoke_unit(kernel, &ctx);
                            continue;
                        }
                        // Edge / misaligned tile: run on the aligned stack tile, touch only the valid window of C.
                        for (size_t i = 0; i < 6; ++i) {
                            for (size_t j = 0; j < 16; ++j) {
                                edge_c[i * 16 + j] = (flags == 0 && i < m_rem && j < n_rem) ? ct[i * ldc + j] : 0.0f;
                            }
                        }
                        ctx.C_tile = edge_c;
                        ctx.ldc_bytes = 64;
                        invoke_unit(kernel, &ctx);
                        for (size_t i = 0; i < m_rem; ++i) std::memcpy(ct + i * ldc, edge_c + i * 16, n_rem * sizeof(float));
                    }
                }
            }
        }
    }
    return {};
}

// =====================================================================================
// CycleTimer
// =====================================================================================
struct TimingStats {
    double median = 0, min = 0, p10 = 0, p90 = 0;  // TSC ticks, overhead subtracted
    size_t samples = 0;
    size_t migrated = 0;  // samples discarded because TSC_AUX (cpu id) changed
};

class CycleTimer {
public:
    CycleTimer() { calibrate(); }

    static uint64_t begin(unsigned& aux) noexcept {
        _mm_lfence();
        const uint64_t t = __rdtscp(&aux);
        _mm_lfence();
        return t;
    }
    static uint64_t end(unsigned& aux) noexcept {
        const uint64_t t = __rdtscp(&aux);
        _mm_lfence();
        return t;
    }

    double overhead() const noexcept { return overhead_; }
    double tsc_ghz() const noexcept { return tsc_ghz_; }
    double tsc_ghz_drift() const noexcept { return tsc_drift_; }  // relative difference of two calibrations

    template <class F>
    TimingStats measure(F&& f, size_t samples, size_t warmup) const {
        for (size_t i = 0; i < warmup; ++i) f();
        std::vector<double> v;
        v.reserve(samples);
        TimingStats st;
        for (size_t s = 0; s < samples; ++s) {
            unsigned a0 = 0, a1 = 0;
            const uint64_t t0 = begin(a0);
            f();
            const uint64_t t1 = end(a1);
            if (a0 != a1) {
                ++st.migrated;
                continue;
            }
            v.push_back(std::max(0.0, double(t1 - t0) - overhead_));
        }
        if (v.empty()) return st;
        std::sort(v.begin(), v.end());
        st.samples = v.size();
        st.min = v.front();
        st.median = v[v.size() / 2];
        st.p10 = v[v.size() / 10];
        st.p90 = v[v.size() * 9 / 10];
        return st;
    }

    // Block-interleaved measurement: ~50 rounds; in every round each candidate (rotating
    // start index) is re-warmed with untimed calls for at least `rewarm_us` microseconds
    // (and at least one call), followed by `samples/rounds` consecutive timed calls. Slow
    // drift (shared-L3 traffic, clock changes) is spread evenly over all candidates, while
    // each timed call still sees its own warm steady state. The time-based re-warm matters:
    // after a scalar predecessor the 256-bit execution units need tens of microseconds to
    // leave their power-gated / reduced-throughput state, which a single short warm-up call
    // does not cover (measured: the same verified unit was 25% slower at L2 when timed right
    // after the scalar MSVC baseline than when timed after another AVX2 kernel).
    std::vector<TimingStats> measure_interleaved(std::span<const std::function<void()>> fns, size_t samples,
                                                 size_t warmup, double rewarm_us = 250.0) const {
        const uint64_t rewarm_ticks = static_cast<uint64_t>(rewarm_us * 1e3 * tsc_ghz_);
        const size_t k = fns.size();
        for (size_t i = 0; i < warmup; ++i) {
            for (const auto& f : fns) f();
        }
        const size_t rounds = std::min<size_t>(50, std::max<size_t>(1, samples));
        const size_t block = (samples + rounds - 1) / rounds;
        std::vector<std::vector<double>> v(k);
        std::vector<TimingStats> st(k);
        for (auto& x : v) x.reserve(rounds * block);
        for (size_t r = 0; r < rounds; ++r) {
            for (size_t j = 0; j < k; ++j) {
                const size_t idx = (r + j) % k;
                // Re-warm after the previous candidate (time-based, untimed).
                unsigned aux = 0;
                const uint64_t w0 = begin(aux);
                do {
                    fns[idx]();
                } while (end(aux) - w0 < rewarm_ticks);
                for (size_t b = 0; b < block; ++b) {
                    unsigned a0 = 0, a1 = 0;
                    const uint64_t t0 = begin(a0);
                    fns[idx]();
                    const uint64_t t1 = end(a1);
                    if (a0 != a1) {
                        ++st[idx].migrated;
                        continue;
                    }
                    v[idx].push_back(std::max(0.0, double(t1 - t0) - overhead_));
                }
            }
        }
        for (size_t j = 0; j < k; ++j) {
            auto& x = v[j];
            if (x.empty()) continue;
            std::sort(x.begin(), x.end());
            st[j].samples = x.size();
            st[j].min = x.front();
            st[j].median = x[x.size() / 2];
            st[j].p10 = x[x.size() / 10];
            st[j].p90 = x[x.size() * 9 / 10];
        }
        return st;
    }

    // Measures TSC ticks per QPC second over ~`ms` milliseconds.
#ifndef _WIN32
    // Linux: TSC ticks per CLOCK_MONOTONIC_RAW second (raw hardware clock, no NTP slewing).
    static double measure_tsc_ghz(int ms) {
        auto now_ns = [] {
            timespec ts{};
            clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
            return int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
        };
        unsigned aux = 0;
        const int64_t q0 = now_ns();
        const uint64_t t0 = begin(aux);
        const int64_t target = int64_t(ms) * 1000000;
        int64_t q1 = q0;
        do {
            q1 = now_ns();
        } while (q1 - q0 < target);
        const uint64_t t1 = end(aux);
        return double(t1 - t0) / double(q1 - q0);
    }
#else
    static double measure_tsc_ghz(int ms) {
        LARGE_INTEGER f, q0, q1;
        QueryPerformanceFrequency(&f);
        unsigned aux = 0;
        QueryPerformanceCounter(&q0);
        const uint64_t t0 = begin(aux);
        const double target = double(f.QuadPart) * ms / 1000.0;
        do {
            QueryPerformanceCounter(&q1);
        } while (double(q1.QuadPart - q0.QuadPart) < target);
        const uint64_t t1 = end(aux);
        const double secs = double(q1.QuadPart - q0.QuadPart) / double(f.QuadPart);
        return double(t1 - t0) / secs / 1e9;
    }
#endif

private:
    void calibrate() {
        std::vector<double> v;
        v.reserve(4001);
        for (int i = 0; i < 4001; ++i) {
            unsigned a0 = 0, a1 = 0;
            const uint64_t t0 = begin(a0);
            const uint64_t t1 = end(a1);
            v.push_back(double(t1 - t0));
        }
        std::sort(v.begin(), v.end());
        overhead_ = v[v.size() / 2];
        const double g1 = measure_tsc_ghz(60);
        const double g2 = measure_tsc_ghz(60);
        tsc_ghz_ = (g1 + g2) / 2;
        tsc_drift_ = std::abs(g1 - g2) / tsc_ghz_;
    }
    double overhead_ = 0;
    double tsc_ghz_ = 1;
    double tsc_drift_ = 0;
};

// =====================================================================================
// Phase 2.1: generic verified FFI ingress gate (PHASE_2_1_SPEC.md section 4)
// =====================================================================================
// Calls ANY template-free `uop.lower(wave_ssa)` unit from C++ without a bespoke wrapper. The gate is
// driven by the unit's own IrContract (verify_ir of the exact IR the certificate is bound to):
//   0. unit loaded; contract.ir_hash == unit.ir_hash() (the contract describes THIS unit); contract_mac
//      authenticates every field the gate trusts (HMAC-SHA256 under a per-process key, minted only by
//      verify_ir: an edited len_expr / disjoint_pairs / ... copy is refused); lowering is wave_ssa (no
//      hand-written template ABI), no spill frame, no sealed index / csr_ptr regions (those are only
//      constructible through SealedCsrMatrix and its dedicated gate)
//   1. args.size() == contract.params.size() <= 7; every arg kind matches its @axiom type (scalar class
//      and value range for the declared width, read-only vs mutable region, element byte size)
//   2. every non-empty region: non-NULL, address % proof.align == 0 (and % the caller's claimed
//      alignment), count >= the evaluated region<T, Len> length, elem_size * count without 64-bit
//      overflow or address-space wrap
//   3. pairwise byte-disjointness of every req region.disjoint(a, b) pair
//   4. MXCSR FTZ = DAZ = 0 when fp.mode(.., ftz_daz=off); FP units (f32 / f64 result, parameter or region
//      element) also need round-to-nearest-even and all six SIMD exceptions masked
//   5. KernelCtx{&kRodata, arg[i] = raw}, rcx / rdx / r8 from abi.reg_graph in(...), r9 = &ctx (or
//      &kRodata for in(rodata=>r9) units), lfence, call through the trampoline of contract.ret_type.
//   6. egress (ffi.egress_gate): a gamma_f32 / gamma_f64 relative-error postcondition holds only without
//      overflow / underflow: a non-finite or subnormal result is refused in O(1); a zero l2 norm is
//      accepted only if every input element is zero (cold-path scan).
// Phase 2.3 (PHASE_2_3_SPEC section 1.1), decoded once into the per-thread ContractPlan (no per-call heap):
//   - an argument with arena_id != 0 must name a live arena and an active generation (borrow.expired_scope)
//   - req proof.borrow(R, exclusive): R is RegionMut and byte-disjoint from EVERY other region argument,
//     whether or not region.disjoint was declared (borrow.alias_conflict)
//   - an arena-backed region lies inside a live allocation slot of its arena bound to scope_gen, and va_max_bytes
//     does not overstate that slot's reserved VA (arena.contract_violation); both arena rules are one
//     ScopedVaArena::verify_region_fast query per argument
//   - req arena.reserve_va(R, max_bytes = B, align = A): R is RegionMut, address % A == 0 when non-NULL,
//     span <= B, arena-backed R reserves va_max_bytes >= B, span <= va_max_bytes (arena.contract_violation)
//   - req proof.pow2(P): P > 0 && (P & (P - 1)) == 0 (proof.pow2_violation)
// Hot path: steps that depend only on (contract, unit) are decided once per thread and remembered in a GatePlan --
// the contract by its MAC plus a comparison of EVERY authenticated field on every call, the unit by its never-reused
// load_id. Everything that depends on the arguments, the registry or MXCSR is checked on every call.
struct GenericArg {
    enum class Kind : uint8_t { ScalarU64, ScalarI64, ScalarF32, ScalarF64, ScalarBool, RegionRO, RegionMut };
    Kind kind = Kind::ScalarU64;
    uint64_t raw = 0;      // scalar bits (zero- / sign-extended to 64 bits, f32 in the low dword) or pointer address
    size_t elem_size = 0;  // region element byte size (0 for scalars)
    size_t count = 0;      // region element count (0 for scalars)
    uint32_t align = 1;    // caller-guaranteed alignment (power of two; checked against the actual address)
    // Phase 2.3: ScopedVaArena provenance (all 0 for memory that is not arena-backed).
    uint64_t arena_id = 0;     // owning arena: must be live (ScopedVaArena::verify_live) at the call
    uint64_t scope_gen = 0;    // generation the slice is bound to: must still be active at the call
    size_t va_max_bytes = 0;   // reserved VA bytes from raw (0: unknown / not reserved)

    // A constructor (not an aggregate initializer), so that MSVC builds arguments directly in the caller's array
    // instead of copying each one through a stack temporary (a failed store-to-load forward per argument).
    GenericArg() = default;
    JOT_FORCEINLINE GenericArg(Kind k, uint64_t bits, size_t elem_bytes, size_t n, uint32_t alignment, uint64_t arena, uint64_t gen,
                               size_t va_bytes) noexcept
        : kind(k), raw(bits), elem_size(elem_bytes), count(n), align(alignment), arena_id(arena), scope_gen(gen), va_max_bytes(va_bytes) {}

    static JOT_FORCEINLINE GenericArg u64(uint64_t v) { return GenericArg(Kind::ScalarU64, v, 0, 0, 1, 0, 0, 0); }
    static JOT_FORCEINLINE GenericArg i64(int64_t v) { return GenericArg(Kind::ScalarI64, uint64_t(v), 0, 0, 1, 0, 0, 0); }
    static JOT_FORCEINLINE GenericArg f32(float v) { return GenericArg(Kind::ScalarF32, uint64_t(std::bit_cast<uint32_t>(v)), 0, 0, 1, 0, 0, 0); }
    static JOT_FORCEINLINE GenericArg f64(double v) { return GenericArg(Kind::ScalarF64, std::bit_cast<uint64_t>(v), 0, 0, 1, 0, 0, 0); }
    static JOT_FORCEINLINE GenericArg boolean(bool v) { return GenericArg(Kind::ScalarBool, v ? 1u : 0u, 0, 0, 1, 0, 0, 0); }
    template <class T>
    static JOT_FORCEINLINE GenericArg region(const T* p, size_t n, uint32_t align = 1) {
        return GenericArg(Kind::RegionRO, uint64_t(reinterpret_cast<uintptr_t>(p)), sizeof(T), n, align, 0, 0, 0);
    }
    template <class T>
    static JOT_FORCEINLINE GenericArg region_mut(T* p, size_t n, uint32_t align = 1) {
        return GenericArg(Kind::RegionMut, uint64_t(reinterpret_cast<uintptr_t>(p)), sizeof(T), n, align, 0, 0, 0);
    }
    // Untyped region (e.g. an array of a @type struct): elem_size must equal the declared layout size.
    static GenericArg region_bytes(const void* p, size_t elem_size, size_t n, bool mut, uint32_t align = 1) {
        return GenericArg(mut ? Kind::RegionMut : Kind::RegionRO, uint64_t(reinterpret_cast<uintptr_t>(p)), elem_size, n, align, 0, 0, 0);
    }
    // Phase 2.3: arena-backed regions carry (arena_id, scope_gen, va_max_bytes), checked live by the gate.
    static GenericArg from_arena_desc(const ArenaArgDesc& d) {
        return GenericArg(d.exclusive ? Kind::RegionMut : Kind::RegionRO, d.raw, d.elem_size, d.count, d.align, d.arena_id, d.scope_gen,
                          d.va_max_bytes);
    }
    // Same value as from_arena_desc(s.as_shared_arg() / s.as_exclusive_arg()), built in place.
    template <class T>
    static JOT_FORCEINLINE GenericArg from_arena_ro(const ArenaSlice<T>& s) {
        return GenericArg(Kind::RegionRO, uint64_t(reinterpret_cast<uintptr_t>(s.ptr)), sizeof(T), s.count, s.align, s.arena_id,
                          s.scope_gen, s.va_max_bytes);
    }
    template <class T>
    static JOT_FORCEINLINE GenericArg from_arena_mut(const ArenaSlice<T>& s) {
        return GenericArg(Kind::RegionMut, uint64_t(reinterpret_cast<uintptr_t>(s.ptr)), sizeof(T), s.count, s.align, s.arena_id,
                          s.scope_gen, s.va_max_bytes);
    }
};

// Free-function spellings of GenericArg::from_arena_ro / from_arena_mut.
template <class T>
inline GenericArg make_arena_arg_ro(const ArenaSlice<T>& s) {
    return GenericArg::from_arena_ro(s);
}
template <class T>
inline GenericArg make_arena_arg_mut(const ArenaSlice<T>& s) {
    return GenericArg::from_arena_mut(s);
}

struct GenericResult {
    uint64_t gpr_bits = 0;   // rax (bool / i* / u*), normalized to the declared width (zero / sign extension)
    uint64_t xmm0_bits = 0;  // low 32 bits = f32, 64 bits = f64
};

namespace ffi_detail {

using GenericVoidFn = void (JOT_MS_ABI*)(uint64_t, uint64_t, uint64_t, const void*);
using GenericGprFn = uint64_t (JOT_MS_ABI*)(uint64_t, uint64_t, uint64_t, const void*);
using GenericF32Fn = float (JOT_MS_ABI*)(uint64_t, uint64_t, uint64_t, const void*);
using GenericF64Fn = double (JOT_MS_ABI*)(uint64_t, uint64_t, uint64_t, const void*);

// Evaluates a region length expression: a '+'-sum of terms, each a '*'-product of canonical decimal literals
// and unsigned / non-negative integer parameters, precompiled once per authenticated contract (ContractPlan).
// Anything else (unknown identifiers, '-', '/', parentheses), a negative signed parameter or a 64-bit
// overflow (left-to-right products) is not evaluable: the gate fails closed.
inline std::optional<uint64_t> eval_plan_len(const ContractPlan::Len& L, std::span<const GenericArg> args) {
    if (!L.ok) return std::nullopt;
    uint64_t sum = 0;
    for (const auto& term : L.terms) {
        uint64_t prod = 1;
        for (const ContractPlan::Atom& a : term) {
            uint64_t v = a.lit;
            if (a.arg >= 0) {
                v = args[size_t(a.arg)].raw;
                if (a.sgn && int64_t(v) < 0) return std::nullopt;
            }
            auto m = mul_u64(prod, v);
            if (!m) return std::nullopt;
            prod = *m;
        }
        auto s2 = add_u64(sum, prod);
        if (!s2) return std::nullopt;
        sum = *s2;
    }
    return sum;
}

// Normalizes rax to the declared integer result width (Win64 leaves bits above the width undefined).
inline uint64_t normalize_gpr(uint64_t v, ScalarTy t) {
    switch (t) {
        case ScalarTy::Bool: return v & 0xFFu;
        case ScalarTy::U8: return v & 0xFFu;
        case ScalarTy::U16: return v & 0xFFFFu;
        case ScalarTy::U32: return v & 0xFFFFFFFFu;
        case ScalarTy::I8: return uint64_t(int64_t(int8_t(uint8_t(v))));
        case ScalarTy::I16: return uint64_t(int64_t(int16_t(uint16_t(v))));
        case ScalarTy::I32: return uint64_t(int64_t(int32_t(uint32_t(v))));
        default: return v;
    }
}

}  // namespace ffi_detail

// The flag KernelCtx::watchdog_flag names when no SupervisoryWatchdog supervises the call (never null).
inline constexpr const uint64_t& kAlwaysZeroFlag = kWatchdogZeroFlag;

namespace ffi_detail {

// =====================================================================================
// GatePlan: what the generic gate derives once from an authenticated contract
// =====================================================================================

// Decoded per-parameter rule. `scalar_only` is all-ones for a scalar and 0 for a region, so one branch-free
// expression (arg_mismatch) covers kind, element size, stray metadata and value range.
struct GateParam {
    uint64_t elem_size = 0;       // declared region element bytes (0 for scalars)
    uint64_t scalar_only = 0;     // these GenericArg words must be zero: count, arena_id, scope_gen, va_max_bytes
    uint64_t range_bias = 0;      // (raw + range_bias) & range_mask == 0  <=>  raw fits the declared scalar width
    uint64_t range_mask = 0;
    uint64_t len_lit = 0;         // region length when len_arg == kLenLiteral
    uint32_t align_mask = 0;      // proof.align - 1
    int16_t len_arg = 0;          // >= 0: the length is this scalar argument; otherwise one of the two below
    bool len_signed = false;      // ... which is signed (a negative value is not a length)
    bool refused = false;         // sealed / index region or a zero element size: never callable through this gate
    GenericArg::Kind kind = GenericArg::Kind::ScalarU64;
    uint8_t slot = kNoSlot;       // 0 rcx, 1 rdx, 2 r8, kNoSlot: KernelCtx only

    static constexpr uint8_t kNoSlot = 3;
    static constexpr int16_t kLenLiteral = -1;  // one decimal literal
    static constexpr int16_t kLenGeneral = -2;  // eval_plan_len
};

enum class GateRet : uint8_t { Void, Gpr, F32, F64 };

// One authenticated string of a contract: its length and first 16 characters (`keep` masks the bytes past its end).
struct TextKey {
    static constexpr size_t kChars = 16;
    alignas(16) std::array<uint8_t, kChars> text{};
    alignas(16) std::array<uint8_t, kChars> keep{};
    uint64_t size = 0;
};

// The authenticated fields of one parameter, laid out for matches_contract().
struct ParamKey {
    TextKey name, elem_type, len_expr;
    uint64_t flags = 0;  // param_flags()
    uint64_t elem_size = 0;
    uint64_t elem_align = 0;
    uint32_t req_align = 0;
    int8_t in_gpr = 0;
};

struct GatePlan {
    Digest mac{};
    IrContract snapshot;        // the exact authenticated contract (hits compare every field with it or its keys)
    std::vector<ParamKey> param_keys;
    std::vector<std::pair<TextKey, TextKey>> disjoint_keys;  // in set order
    TextKey ret_type, ftz_daz, fp_mode, lowering, uop_template, module_name;
    bool has_long_text = false; // some keyed string exceeds TextKey::kChars: hits also run the TCB's same_contract
    ContractPlan plan;
    uint64_t bound_unit = 0;    // load_id of the unit whose certificate facts bind_unit matched with this contract,
    uint32_t bound_scratch = 0; // and the spill_scratch_bytes it used (the one such field outside the MAC)
    std::array<GateParam, abi::kKernelCtxMaxArgs> param{};
    std::array<uint8_t, abi::kKernelCtxMaxArgs> region_indices{};
    uint8_t region_count = 0;
    GateRet ret = GateRet::Void;
    ScalarTy ret_scalar = ScalarTy::U64;
    bool callable = false;      // arity, preconditions and alignments are all representable by this gate
    bool regs_ok = false;       // abi.reg_graph binds distinct rcx / rdx / r8 and ctx or rodata to r9
    bool r9_rodata = false;
    bool has_pow2 = false;
    bool has_exclusive_borrows = false;
    bool has_disjoint = false;
    bool has_arena_reqs = false;
    bool needs_egress_check = false;
    bool zero_needs_scan = false;  // l2 norm: an exact zero result is accepted only after scanning the inputs
    uint32_t mxcsr_mask = 0;    // the gate admits exactly (MXCSR & mxcsr_mask) == mxcsr_want
    uint32_t mxcsr_want = 0;
};

inline constexpr uint32_t kMxcsrFtzDaz = 0x8040u;      // FTZ (bit 15) | DAZ (bit 6)
inline constexpr uint32_t kMxcsrRounding = 0x6000u;    // 00 = round to nearest even
inline constexpr uint32_t kMxcsrExcMasks = 0x1F80u;    // all six SIMD exceptions masked

inline bool same_digest(const Digest& a, const Digest& b) noexcept {
    uint64_t x[4], y[4];
    static_assert(sizeof(x) == sizeof(Digest));
    std::memcpy(x, a.data(), sizeof(x));
    std::memcpy(y, b.data(), sizeof(y));
    return ((x[0] ^ y[0]) | (x[1] ^ y[1]) | (x[2] ^ y[2]) | (x[3] ^ y[3])) == 0;
}

// Every std::string owns at least 16 readable bytes at data(): an in-object buffer or a larger heap block.
static_assert(std::string().capacity() + 1 >= TextKey::kChars);

JOT_FORCEINLINE __m128i load_text(const std::string& s) noexcept {
#if defined(__SANITIZE_ADDRESS__)  // container annotations poison the bytes between size() and capacity()
    alignas(16) std::array<char, TextKey::kChars> t{};
    std::memcpy(t.data(), s.data(), std::min(s.size(), t.size()));
    return _mm_load_si128(reinterpret_cast<const __m128i*>(t.data()));
#else
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(s.data()));
#endif
}

inline TextKey make_text_key(const std::string& s) noexcept {
    TextKey k;
    k.size = s.size();
    for (size_t i = 0; i < s.size() && i < TextKey::kChars; ++i) {
        k.text[i] = uint8_t(s[i]);
        k.keep[i] = 0xFF;
    }
    return k;
}

// Folds s != k into (bytes, words): branch-free, no call. Complete for strings of at most TextKey::kChars characters.
JOT_FORCEINLINE void fold_text(const TextKey& k, const std::string& s, __m128i& bytes, uint64_t& words) noexcept {
    const __m128i d = _mm_xor_si128(load_text(s), _mm_load_si128(reinterpret_cast<const __m128i*>(k.text.data())));
    bytes = _mm_or_si128(bytes, _mm_and_si128(d, _mm_load_si128(reinterpret_cast<const __m128i*>(k.keep.data()))));
    words |= uint64_t(s.size()) ^ k.size;
}

// is_region, is_mut, is_sealed, is_index and scalar as one word (five adjacent bytes of the parameter).
JOT_FORCEINLINE uint64_t param_flags(const IrContract::IrParamSpec& p) noexcept {
    using S = IrContract::IrParamSpec;
    static_assert(offsetof(S, is_mut) == offsetof(S, is_region) + 1 && offsetof(S, is_sealed) == offsetof(S, is_region) + 2 &&
                  offsetof(S, is_index) == offsetof(S, is_region) + 3 && offsetof(S, scalar) == offsetof(S, is_region) + 4 &&
                  sizeof(ScalarTy) == 1 && sizeof(bool) == 1);
    uint32_t b = 0;
    std::memcpy(&b, reinterpret_cast<const std::byte*>(&p) + offsetof(S, is_region), sizeof(b));
    return uint64_t(b) | uint64_t(p.scalar) << 32;
}

inline bool same_fns(const IrContract& a, const IrContract& b) noexcept {
    for (size_t i = 0; i < a.fns.size(); ++i) {
        const auto &f = a.fns[i], &g = b.fns[i];
        if (f.stack_bound != g.stack_bound || f.params.size() != g.params.size() || f.name != g.name || f.ret_type != g.ret_type) return false;
        for (size_t k = 0; k < f.params.size(); ++k) {
            const auto &u = f.params[k], &v = g.params[k];
            if (u.is_region != v.is_region || u.is_mut != v.is_mut || u.scalar != v.scalar || u.name != v.name || u.type_text != v.type_text) {
                return false;
            }
        }
    }
    return true;
}

// The presented contract carries the plan's MAC and equals the authenticated contract in EVERY field that
// absorb_contract() (jot_tcb.hpp) binds -- the same verdict as contract_detail::same_authenticated_fields on the
// snapshot, without its ~25 out-of-line string comparisons. Must stay in step with absorb_contract().
inline bool matches_contract(const GatePlan& P, const IrContract& c) noexcept {
    const IrContract& a = P.snapshot;
    const size_t np = P.param_keys.size();
    if (c.params.size() != np || c.disjoint_pairs.size() != P.disjoint_keys.size() || c.fns.size() != a.fns.size() ||
        c.arena_reqs.size() != a.arena_reqs.size() || c.borrow_reqs.size() != a.borrow_reqs.size() ||
        c.pow2_params.size() != a.pow2_params.size()) {
        return false;
    }
    __m128i bytes = _mm_setzero_si128();
    uint64_t words = uint64_t(a.has_spill_frame != c.has_spill_frame) | uint64_t(a.ctx_gpr != c.ctx_gpr) |
                     uint64_t(a.rodata_gpr != c.rodata_gpr) | uint64_t(a.has_higham_gamma != c.has_higham_gamma) |
                     uint64_t(a.is_norm_l2 != c.is_norm_l2) | uint64_t(a.fp_unit != c.fp_unit) |
                     uint64_t(a.spill_auto != c.spill_auto) | uint64_t(a.spill_max_scratch ^ c.spill_max_scratch) |
                     uint64_t(a.has_call_graph != c.has_call_graph) | uint64_t(a.call_max_depth ^ c.call_max_depth) |
                     uint64_t(a.call_max_stack_bytes ^ c.call_max_stack_bytes) | uint64_t(a.granted_caps ^ c.granted_caps);
    const IrContract::IrParamSpec* p = c.params.data();
    const ParamKey* k = P.param_keys.data();
    for (size_t i = 0; i < np; ++i, ++p, ++k) {
        words |= (param_flags(*p) ^ k->flags) | (uint64_t(p->elem_size) ^ k->elem_size) | (uint64_t(p->elem_align) ^ k->elem_align) |
                 uint64_t(p->req_align ^ k->req_align) | uint64_t(p->in_gpr != k->in_gpr);
        fold_text(k->name, p->name, bytes, words);
        fold_text(k->elem_type, p->elem_type, bytes, words);
        fold_text(k->len_expr, p->len_expr, bytes, words);
    }
    fold_text(P.ret_type, c.ret_type, bytes, words);
    fold_text(P.ftz_daz, c.ftz_daz, bytes, words);
    fold_text(P.fp_mode, c.fp_mode, bytes, words);
    fold_text(P.lowering, c.lowering, bytes, words);
    fold_text(P.uop_template, c.uop_template, bytes, words);
    fold_text(P.module_name, c.module_name, bytes, words);
    if (!P.disjoint_keys.empty()) {
        auto x = c.disjoint_pairs.begin();
        for (const auto& [l, r] : P.disjoint_keys) {
            fold_text(l, x->first, bytes, words);
            fold_text(r, x->second, bytes, words);
            ++x;
        }
    }
    for (size_t i = 0; i < a.arena_reqs.size(); ++i) words |= uint64_t(!(a.arena_reqs[i] == c.arena_reqs[i]));
    for (size_t i = 0; i < a.borrow_reqs.size(); ++i) words |= uint64_t(!(a.borrow_reqs[i] == c.borrow_reqs[i]));
    for (size_t i = 0; i < a.pow2_params.size(); ++i) words |= uint64_t(a.pow2_params[i] ^ c.pow2_params[i]);
    if (words != 0 || !_mm_testz_si128(bytes, bytes) || !ct_memeq(P.mac, c.contract_mac) || !same_digest(a.ir_hash, c.ir_hash)) return false;
    if (!a.fns.empty() && !same_fns(a, c)) return false;
    if (a.const_pool != c.const_pool && !contract_detail::same_const_pool(a, c)) return false;  // Phase S2
    return !P.has_long_text || same_contract(a, c);
}

// Rule of a scalar parameter: bool is 0 / 1, u8 / u16 / u32 are zero-extended, i8 / i16 / i32 sign-extended, f32
// bits sit in the low dword, 64-bit types use every bit.
inline GateParam make_scalar_rule(ScalarTy t) noexcept {
    using K = GenericArg::Kind;
    GateParam q;
    q.scalar_only = ~uint64_t(0);
    q.kind = t == ScalarTy::Bool  ? K::ScalarBool
             : t == ScalarTy::F32 ? K::ScalarF32
             : t == ScalarTy::F64 ? K::ScalarF64
             : scalar_signed(t)   ? K::ScalarI64
                                  : K::ScalarU64;
    const unsigned bits = t == ScalarTy::Bool ? 1u : unsigned(scalar_size(t)) * 8u;
    if (bits < 64) {
        q.range_mask = ~uint64_t(0) << bits;
        if (scalar_signed(t)) q.range_bias = uint64_t(1) << (bits - 1);
    }
    return q;
}

// Win64 argument slot of an abi.reg_graph in(..) GPR: rcx 0, rdx 1, r8 2, anything else -1.
inline constexpr int gate_slot(int gpr) noexcept { return gpr == 1 ? 0 : gpr == 2 ? 1 : gpr == 8 ? 2 : -1; }

// Decodes an authenticated contract (contract_minted returned `plan` for it).
inline std::unique_ptr<GatePlan> make_gate_plan(const IrContract& c, const ContractPlan& plan) {
    using K = GenericArg::Kind;
    auto g = std::make_unique<GatePlan>();
    GatePlan& P = *g;
    P.mac = c.contract_mac;
    P.snapshot = c;
    P.plan = plan;
    auto key = [&P](const std::string& t) {
        P.has_long_text |= t.size() > TextKey::kChars;
        return make_text_key(t);
    };
    P.param_keys.reserve(c.params.size());
    for (const auto& p : c.params) {
        P.param_keys.push_back(ParamKey{key(p.name), key(p.elem_type), key(p.len_expr), param_flags(p), p.elem_size, p.elem_align,
                                        p.req_align, p.in_gpr});
    }
    P.disjoint_keys.reserve(c.disjoint_pairs.size());
    for (const auto& [l, r] : c.disjoint_pairs) P.disjoint_keys.emplace_back(key(l), key(r));
    P.ret_type = key(c.ret_type);
    P.ftz_daz = key(c.ftz_daz);
    P.fp_mode = key(c.fp_mode);
    P.lowering = key(c.lowering);
    P.uop_template = key(c.uop_template);
    P.module_name = key(c.module_name);
    P.callable = c.params.size() <= abi::kKernelCtxMaxArgs && plan.reqs_ok;
    P.regs_ok = (c.ctx_gpr < 0 || c.ctx_gpr == 9) && (c.rodata_gpr < 0 || c.rodata_gpr == 9) && !(c.ctx_gpr == 9 && c.rodata_gpr == 9);
    P.r9_rodata = c.rodata_gpr == 9;
    bool bound[3] = {false, false, false};  // rcx, rdx, r8
    for (size_t i = 0; i < c.params.size() && i < P.param.size(); ++i) {
        const auto& p = c.params[i];
        GateParam& q = P.param[i];
        if (!p.is_region) {
            q = make_scalar_rule(p.scalar);
        } else {
            P.region_indices[P.region_count++] = uint8_t(i);
            q.kind = p.is_mut ? K::RegionMut : K::RegionRO;
            q.elem_size = p.elem_size;
            q.refused = p.is_sealed || p.is_index || p.elem_size == 0;
            if (!std::has_single_bit(p.req_align)) P.callable = false;  // verify_ir admits powers of two only
            q.align_mask = p.req_align - 1;
            const ContractPlan::Len& L = plan.len[i];
            q.len_arg = GateParam::kLenGeneral;
            if (L.ok && L.terms.size() == 1 && L.terms[0].size() == 1) {
                const ContractPlan::Atom& a = L.terms[0][0];
                q.len_arg = a.arg >= 0 ? int16_t(a.arg) : GateParam::kLenLiteral;
                q.len_lit = a.lit;
                q.len_signed = a.sgn;
            }
        }
        if (p.in_gpr < 0) continue;
        const int slot = gate_slot(p.in_gpr);
        if (slot < 0 || bound[slot]) {
            P.regs_ok = false;
        } else {
            bound[slot] = true;
            q.slot = uint8_t(slot);
        }
    }
    for (const auto& r : plan.arena) {
        if (!std::has_single_bit(r.align)) P.callable = false;  // verify_ir admits powers of two only
    }
    if (plan.ret_void) {
        P.ret = GateRet::Void;
    } else if (plan.ret_scalar) {
        P.ret_scalar = *plan.ret_scalar;
        P.ret = P.ret_scalar == ScalarTy::F32 ? GateRet::F32 : P.ret_scalar == ScalarTy::F64 ? GateRet::F64 : GateRet::Gpr;
        P.needs_egress_check = c.has_higham_gamma && scalar_is_float(P.ret_scalar);
        P.zero_needs_scan = c.is_norm_l2;
    }
    P.has_pow2 = !plan.pow2.empty();
    P.has_exclusive_borrows = !plan.borrow.empty();
    P.has_disjoint = !plan.disjoint.empty();
    P.has_arena_reqs = !plan.arena.empty();
    if (plan.ftz_daz_off) P.mxcsr_mask |= kMxcsrFtzDaz;
    if (c.fp_unit) {
        P.mxcsr_mask |= kMxcsrRounding | kMxcsrExcMasks;
        P.mxcsr_want |= kMxcsrExcMasks;
    }
    return g;
}

// Per-thread plans of recently used contracts. t_last_plan is the most recently used one (constant-initialized:
// no dynamic TLS initialization check on the hot path); it is cleared before the cache that owns it goes away.
inline constinit thread_local GatePlan* t_last_plan = nullptr;

struct GatePlanCache {
    static constexpr size_t kEntries = 16;
    std::array<std::unique_ptr<GatePlan>, kEntries> slot;
    size_t next = 0;

    GatePlanCache() = default;
    GatePlanCache(const GatePlanCache&) = delete;
    GatePlanCache& operator=(const GatePlanCache&) = delete;
    ~GatePlanCache() { t_last_plan = nullptr; }
};

// The plan of a contract that verify_ir() minted with exactly these fields, nullptr for anything else.
JOT_NOINLINE inline GatePlan* find_gate_plan(const IrContract& contract) {
    thread_local GatePlanCache cache;
    for (const auto& p : cache.slot) {
        if (p && matches_contract(*p, contract)) return t_last_plan = p.get();
    }
    const ContractPlan* plan = contract_minted(contract);
    if (!plan) return nullptr;
    auto fresh = make_gate_plan(contract, *plan);
    auto& slot = cache.slot[cache.next++ % GatePlanCache::kEntries];
    t_last_plan = nullptr;
    slot = std::move(fresh);
    return t_last_plan = slot.get();
}

// Every gate rejection is built out of line: the hot path only tests and branches.
template <class... A>
[[nodiscard]] JOT_NOINLINE std::unexpected<std::string> refuse_raw(std::format_string<const A&...> f, const A&... a) {
    return std::unexpected<std::string>(std::format(f, a...));
}
template <class... A>
[[nodiscard]] JOT_NOINLINE std::unexpected<std::string> refuse(std::format_string<const A&...> f, const A&... a) {
    return std::unexpected<std::string>("ffi.ingress_gate: " + std::format(f, a...));
}

// Step 0 of the gate, run when this thread has not yet matched `contract` with `unit`: the contract describes exactly
// this verified, template-free unit. On success the pair is remembered in the plan (GatePlan::bound_unit).
JOT_NOINLINE inline std::expected<GatePlan*, std::string> bind_unit(const ExecutableUnit& unit, const IrContract& contract, bool supervised,
                                                                    bool has_watchdog_flag) {
    if (!unit.loaded()) return refuse("unit is not loaded");
    const abi::KernelAbi kind = unit.abi();
    if (kind != abi::KernelAbi::WaveGeneric && kind != abi::KernelAbi::DotF32 && kind != abi::KernelAbi::AxpyF32 &&
        kind != abi::KernelAbi::ClampSumF32) {
        return refuse("kernel ABI '{}' has no generic KernelCtx entry", abi::abi_name(kind));
    }
    if (unit.ir_hash() == Digest{} || contract.ir_hash != unit.ir_hash()) {
        return refuse("IrContract is not derived from the IR this unit's certificate is bound to");
    }
    // Every field below (params, lengths, disjointness, fp.mode, result type, register binding) is
    // trusted only if verify_ir() in this process minted exactly these values.
    GatePlan* plan = find_gate_plan(contract);
    if (!plan) return refuse("IrContract MAC does not authenticate its fields (not minted by verify_ir)");
    // (string-valued fields are pre-decoded in the authenticated plan, equal to the presented contract)
    if (!plan->plan.wave_ssa) return refuse("only template-free uop.lower(wave_ssa) units use the generic KernelCtx ABI");
    // Phase 2.4: the authenticated @cap.grant is exactly the one the certificate was verified under, and a unit with
    // any capability is entered only through ffi_call_wave_supervised (never an unsandboxed generic call).
    if (contract.granted_caps != unit.granted_caps()) {
        return refuse("IR @cap.grant({}) != certificate @cap.grant({})", cap_mask_text(contract.granted_caps),
                      cap_mask_text(unit.granted_caps()));
    }
    if (contract.granted_caps != 0 && !supervised) {
        return refuse("@cap.grant({}) units are entered through ffi_call_wave_supervised only", cap_mask_text(contract.granted_caps));
    }
    if (!has_watchdog_flag) return refuse("watchdog flag is null");
    // Phase 2.2: spill-frame / @module units share the KernelCtx entry (code + 0). The authenticated contract
    // and the unit's digest-bound, re-verified certificate must agree exactly on the frame, the call graph
    // and the function count: a leaf certificate never runs under a spill-frame contract or vice versa.
    if (contract.has_spill_frame != unit.uses_spill_frame()) {
        return refuse("{}", contract.has_spill_frame ? "IR declares abi.spill_frame but the certificate is a leaf (no spill frame)"
                                                     : "certificate has a spill frame but the IR declares a volatile-only leaf");
    }
    if (contract.has_call_graph != unit.uses_call_graph() || unit.ir_fn_count() != 1 + contract.fns.size()) {
        return refuse("IR module ({} @fn, call graph {}) != certificate ({} functions, call graph {})", contract.fns.size(),
                      contract.has_call_graph ? "on" : "off", unit.ir_fn_count(), unit.uses_call_graph() ? "on" : "off");
    }
    if (kind != abi::KernelAbi::WaveGeneric && (contract.has_spill_frame || contract.has_call_graph)) {
        return refuse("spill-frame / call-graph units are entered through the WaveGeneric ABI only");
    }
    // The certificate's measured frame and call graph must lie within the limits this contract declares
    // (the unit may have been certified under a looser IR that shares the same bytes).
    // Phase 4.3: local.buf areas come on top of the declared bounds, exactly as the certifier admits them: the entry's
    // own area on its scratch (one frame stays <= kSpillMaxFrame), and the areas along a call chain on the call graph's
    // and every @fn's stack bound, never above kCallGraphMaxStackLocal in total. The contract does not carry the call
    // graph, so a chain is bounded here by every area of the unit (the certificate proved the bound of the deepest chain).
    const uint64_t entry_local = contract.spill_auto ? contract.local_bytes : 0u;
    uint64_t fn_local = 0;
    for (const auto& f : contract.fns) fn_local += f.local_bytes;
    const uint64_t chain_local = uint64_t(contract.local_bytes) + fn_local;
    if (contract.has_spill_frame) {
        const uint32_t limit = contract.spill_auto ? contract.spill_max_scratch : contract.spill_scratch_bytes;
        const uint64_t room = entry_local != 0 ? std::min<uint64_t>(limit + entry_local, kSpillMaxFrame) : limit;
        if (unit.scratch_bytes() > room) {
            return refuse("certified frame uses {} B of scratch, above the IR's abi.spill_frame {}={}{}", unit.scratch_bytes(),
                          contract.spill_auto ? "max_scratch" : "scratch", limit,
                          entry_local ? std::format(" + {} B of local.buf", entry_local) : std::string());
        }
    }
    if (contract.has_call_graph) {
        if (unit.call_graph_depth() > contract.call_max_depth) {
            return refuse("certified call depth {} exceeds abi.call_graph(max_depth={})", unit.call_graph_depth(), contract.call_max_depth);
        }
        uint64_t limit = std::min(contract.call_max_stack_bytes, kCallGraphMaxStack);
        if (chain_local != 0) limit = std::min<uint64_t>(limit + chain_local, kCallGraphMaxStackLocal);
        if (unit.call_graph_max_stack() > limit) {
            return refuse("certified worst-case stack {} B exceeds abi.call_graph(max_stack_bytes={}){}", unit.call_graph_max_stack(),
                          contract.call_max_stack_bytes, chain_local ? std::format(" + {} B of local.buf", chain_local) : std::string());
        }
    }
    if (!contract.fns.empty()) {
        const auto& spans = unit.fn_spans();
        const auto& stack = unit.fn_stack_bytes();
        if (spans.size() - (unit.uses_cap_gate() ? 1u : 0u) != 1 + contract.fns.size() || stack.size() != spans.size()) {
            return refuse("certificate does not carry one verified span and stack bound per function");
        }
        for (size_t i = 0; i < contract.fns.size(); ++i) {
            const auto& f = contract.fns[i];
            const FunctionSpan& h = spans[i + 1];
            if (h.name != f.name || !h.has_spill_frame || !h.spill_auto || h.max_scratch != fn_span_max_scratch(f.stack_bound)) {
                return refuse("certified span '{}' is not @fn {} under its proof.stack_bound({}) frame policy", h.name, f.name, f.stack_bound);
            }
            const uint64_t bound = fn_local != 0 ? std::min<uint64_t>(uint64_t(f.stack_bound) + fn_local, kCallGraphMaxStackLocal) : f.stack_bound;
            if (stack[i + 1] > bound) {
                return refuse("@fn {} needs {} B of stack, above its proof.stack_bound({}){}", f.name, stack[i + 1], f.stack_bound,
                              fn_local ? std::format(" + {} B of local.buf", fn_local) : std::string());
            }
        }
    }
    if (!plan->plan.ret_void && !plan->plan.ret_scalar) return refuse("unsupported result type '{}'", contract.ret_type);
    plan->bound_unit = unit.load_id();
    plan->bound_scratch = contract.spill_scratch_bytes;
    return plan;
}

// ---- cold diagnostics: each names the first violated rule of a call the gate already refused; none can accept ----

JOT_NOINLINE inline std::unexpected<std::string> explain_arity(const IrContract& contract, const GatePlan& P, size_t nargs) {
    if (nargs != contract.params.size()) return refuse("{} arguments for {} @axiom parameters", nargs, contract.params.size());
    if (nargs > abi::kKernelCtxMaxArgs) return refuse("more than 12 parameters do not fit the KernelCtx (+ KernelCtxExt)");
    if (!P.plan.reqs_ok) return refuse("arena / borrow / pow2 precondition names no parameter of the required kind");
    return refuse("a proof.align / arena.reserve_va alignment is not a power of two");
}

JOT_NOINLINE inline std::unexpected<std::string> explain_expired(const IrContract& contract, std::span<const GenericArg> args, size_t i) {
    return refuse_raw("borrow.expired_scope: '{}' (arena {}, generation {}) outlived its arena scope", contract.params[i].name,
                      args[i].arena_id, args[i].scope_gen);
}

// Some argument does not match its @axiom parameter (expired arena arguments are named first).
JOT_NOINLINE inline std::unexpected<std::string> explain_args(const IrContract& contract, std::span<const GenericArg> args) {
    using K = GenericArg::Kind;
    for (size_t i = 0; i < args.size(); ++i) {
        const GenericArg& a = args[i];
        if ((a.arena_id != 0 || a.scope_gen != 0) && !ScopedVaArena::verify_live(a.arena_id, a.scope_gen)) return explain_expired(contract, args, i);
    }
    for (size_t i = 0; i < args.size(); ++i) {
        const GenericArg& a = args[i];
        const auto& p = contract.params[i];
        if (!p.is_region && (a.arena_id != 0 || a.va_max_bytes != 0)) return refuse("scalar '{}' carries arena region metadata", p.name);
        if (p.is_region) {
            if (p.is_sealed || p.is_index) return refuse("'{}' is a sealed index region (use the SealedCsrMatrix gate)", p.name);
            if (a.kind != (p.is_mut ? K::RegionMut : K::RegionRO)) {
                return refuse("'{}' expects a {} region", p.name, p.is_mut ? "mutable" : "read-only");
            }
            if (p.elem_size == 0 || a.elem_size != p.elem_size) {
                return refuse("'{}' element size {} != declared {} ({})", p.name, a.elem_size, p.elem_size, p.elem_type);
            }
            continue;
        }
        const ScalarTy t = p.scalar;
        const GateParam want = make_scalar_rule(t);
        if (a.kind != want.kind || a.elem_size != 0 || a.count != 0) {
            return refuse("'{}' expects a scalar {} argument", p.name, scalar_name(t));
        }
        if (((a.raw + want.range_bias) & want.range_mask) != 0) {
            return refuse("'{}' value 0x{:x} does not fit {}", p.name, a.raw, scalar_name(t));
        }
    }
    return refuse("arguments do not match the @axiom parameters");
}

// Region argument i violates its length, alignment or address rule (`len`: its evaluated declared length).
JOT_NOINLINE inline std::unexpected<std::string> explain_region(const IrContract& contract, const GenericArg& a, size_t i,
                                                                const std::optional<uint64_t>& len) {
    const auto& p = contract.params[i];
    if (!len) return refuse("length '{}' of '{}' is not evaluable from the scalar arguments", p.len_expr, p.name);
    if (a.count < *len) return refuse("'{}' has {} elements, but the unit accesses {}", p.name, a.count, *len);
    const auto nb = mul_u64(a.elem_size, a.count);
    if (!nb) return refuse("'{}': elem_size * count overflows 64 bits", p.name);
    const void* ptr = reinterpret_cast<const void*>(uintptr_t(a.raw));
    if (ptr == nullptr) return refuse("'{}' is NULL with {} elements", p.name, a.count);
    if (a.align == 0 || (a.align & (a.align - 1)) != 0) return refuse("'{}': claimed alignment {} is not a power of two", p.name, a.align);
    if (a.raw % p.req_align != 0) return refuse("'{}' = {} violates proof.align({}, {})", p.name, ptr, p.name, p.req_align);
    if (a.raw % a.align != 0) return refuse("'{}' = {} violates the caller-claimed alignment {}", p.name, ptr, a.align);
    return refuse("'{}' + {} bytes wraps the address space", p.name, *nb);
}

JOT_NOINLINE inline std::unexpected<std::string> explain_arena_req(const IrContract::ArenaReq& r, const std::string& n, const GenericArg& a,
                                                                   uint64_t bytes) {
    if (a.kind != GenericArg::Kind::RegionMut) return refuse_raw("arena.contract_violation: '{}' is not a mutable region", n);
    if (a.raw % r.align != 0) {
        return refuse_raw("arena.contract_violation: '{}' = 0x{:x} is not aligned to arena.reserve_va align = {}", n, a.raw, r.align);
    }
    if (bytes > r.max_bytes) return refuse_raw("arena.contract_violation: '{}' spans {} bytes > max_bytes = {}", n, bytes, r.max_bytes);
    if (a.arena_id != 0 && a.va_max_bytes < r.max_bytes) {
        return refuse_raw("arena.contract_violation: '{}' reserves {} VA bytes < max_bytes = {}", n, a.va_max_bytes, r.max_bytes);
    }
    return refuse_raw("arena.contract_violation: '{}' spans {} bytes > its {} reserved VA bytes", n, bytes, a.va_max_bytes);
}

JOT_NOINLINE inline std::unexpected<std::string> explain_mxcsr(const GatePlan& P, uint32_t csr) {
    if ((P.mxcsr_mask & csr & kMxcsrFtzDaz) != 0) return refuse_raw("{}", kFtzDazRejected);
    if ((csr & kMxcsrRounding) != 0) return refuse("MXCSR rounding control {} is not round-to-nearest-even", (csr >> 13) & 3u);
    return refuse("MXCSR exception masks 0x{:x} leave SIMD FP exceptions unmasked", (csr >> 7) & 0x3Fu);
}

JOT_NOINLINE inline std::unexpected<std::string> explain_regs(const IrContract& contract) {
    if (contract.ctx_gpr >= 0 && contract.ctx_gpr != 9) return refuse("abi.reg_graph binds ctx to a register other than r9");
    if (contract.rodata_gpr >= 0 && contract.rodata_gpr != 9) return refuse("abi.reg_graph binds rodata to a register other than r9");
    if (contract.ctx_gpr == 9 && contract.rodata_gpr == 9) return refuse("abi.reg_graph binds both ctx and rodata to r9");
    bool bound[3] = {false, false, false};
    for (const auto& p : contract.params) {
        if (p.in_gpr < 0) continue;
        const int slot = gate_slot(p.in_gpr);
        if (slot < 0 || bound[slot]) {
            return refuse("abi.reg_graph in({}=>...) is not one distinct Win64 argument register rcx / rdx / r8", p.name);
        }
        bound[slot] = true;
    }
    return refuse("abi.reg_graph is not enterable through the generic KernelCtx ABI");
}

// Result bits of an f32 / f64 that are neither zero, subnormal, infinite nor NaN (biased exponent 1 .. max - 1).
inline bool is_normal_result(uint64_t bits, bool f64) noexcept {
    return f64 ? ((bits >> 52) & 0x7FFu) - 1u < 0x7FEu : ((bits >> 23) & 0xFFu) - 1u < 0xFEu;
}

inline bool is_zero_result(uint64_t bits, bool f64) noexcept { return f64 ? (bits << 1) == 0 : uint32_t(bits << 1) == 0; }

// Egress verdict for a result that is not a normal number ("": accepted, which only an exact zero can be).
JOT_NOINLINE inline std::string check_egress(const IrContract& contract, std::span<const GenericArg> args, std::span<const uint64_t> lens,
                                             uint64_t xmm0_bits, bool f64) {
    const double res = f64 ? std::bit_cast<double>(xmm0_bits) : double(std::bit_cast<float>(uint32_t(xmm0_bits)));
    if (!std::isfinite(res)) return "ffi.egress_gate: non-finite result outside Higham domain";
    if (res != 0.0) return "ffi.egress_gate: subnormal result outside Higham relative-error domain";
    if (!contract.is_norm_l2) return {};
    // A zero l2 norm is exact only if every input element is zero: otherwise a square underflowed.
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& p = contract.params[i];
        if (!p.is_region || lens[i] == 0) continue;
        const void* base = reinterpret_cast<const void*>(uintptr_t(args[i].raw));
        bool nonzero = false;
        if (p.elem_type == "f64") {
            const double* v = static_cast<const double*>(base);
            for (uint64_t j = 0; j < lens[i] && !nonzero; ++j) nonzero = v[j] != 0.0;
        } else if (p.elem_type == "f32") {
            const float* v = static_cast<const float*>(base);
            for (uint64_t j = 0; j < lens[i] && !nonzero; ++j) nonzero = v[j] != 0.0f;
        }
        if (nonzero) return "ffi.egress_gate: intermediate underflow in norm_l2";
    }
    return {};
}

// The generic gate shared by ffi_call_wave_generic (Supervised = false, cap == nullptr) and ffi_call_wave_supervised
// (Supervised = true: KernelCtx::cap_ctx / region_bounds are populated from the validated arguments and the dispatcher
// serves exactly this KernelCtx on this thread for the duration of the call). watchdog_flag is never null.
template <bool Supervised>
inline std::expected<GenericResult, std::string> wave_generic_call(const ExecutableUnit& unit, const IrContract& contract,
                                                                   std::span<const GenericArg> args, [[maybe_unused]] CapContext* cap,
                                                                   const uint64_t* watchdog_flag) {
    // ---- 0. the contract describes exactly this verified, template-free unit. bind_unit decides that once; the
    //         decision stands for a later call only if the presented contract still carries the same MAC AND the same
    //         value in every authenticated field, and the unit is the same load() (see ExecutableUnit::load_id).
    GatePlan* plan = t_last_plan;
    if (plan == nullptr || !unit.loaded() || plan->bound_unit != unit.load_id() || plan->bound_scratch != contract.spill_scratch_bytes ||
        !matches_contract(*plan, contract) || (!Supervised && contract.granted_caps != 0) || watchdog_flag == nullptr) [[unlikely]] {
        auto b = bind_unit(unit, contract, Supervised, watchdog_flag != nullptr);
        if (!b) return std::unexpected(std::move(b.error()));
        plan = *b;
    }
    const GatePlan& P = *plan;

    // ---- 1. arity and per-argument kind / width ------------------------------------------
    const size_t n = args.size();
    if (n != contract.params.size() || !P.callable) [[unlikely]] return explain_arity(contract, P, n);
    uint64_t mismatch = 0, arena_backed = 0;
    for (size_t i = 0; i < n; ++i) {
        const GenericArg& a = args[i];
        const GateParam& p = P.param[i];
        arena_backed |= a.arena_id | a.scope_gen;
        mismatch |= uint64_t(a.kind != p.kind) | uint64_t(p.refused) | (uint64_t(a.elem_size) ^ p.elem_size) |
                    ((uint64_t(a.count) | a.arena_id | a.scope_gen | uint64_t(a.va_max_bytes)) & p.scalar_only) |
                    ((a.raw + p.range_bias) & p.range_mask);
    }
    if (mismatch != 0) [[unlikely]] return explain_args(contract, args);

    // Phase 2.3 (1): every arena-backed argument belongs to a live arena and an active (non-exited) scope, and
    // [raw, raw + elem_size * count) lies inside the committed live extent of one allocation slot of that arena bound
    // to scope_gen: one registry query per argument. An expired scope is reported here; a range outside its
    // allocation, or a claimed va_max_bytes above the VA the slot really reserves, in step 2a.
    uint32_t arena_outside = 0, arena_overstated = 0;
    std::array<size_t, abi::kKernelCtxMaxArgs> avail;
    if (arena_backed != 0) {
        for (size_t k = 0; k < P.region_count; ++k) {
            const size_t i = P.region_indices[k];
            const GenericArg& a = args[i];
            if (a.arena_id == 0 && a.scope_gen == 0) continue;
            avail[i] = 0;
            const auto nb = mul_u64(a.elem_size, a.count);  // an overflow is reported by step 2
            if (!nb || !ScopedVaArena::verify_region_fast(a.arena_id, a.scope_gen, uintptr_t(a.raw), size_t(*nb), avail[i])) [[unlikely]] {
                if (!ScopedVaArena::verify_live(a.arena_id, a.scope_gen)) return explain_expired(contract, args, i);
                arena_outside |= 1u << i;
                continue;
            }
            arena_overstated |= uint32_t(a.va_max_bytes > avail[i]) << i;
        }
    }

    // Phase 2.3 (4): req proof.pow2(P): P > 0 && (P & (P - 1)) == 0 (scalar kind / width checked above).
    if (P.has_pow2) {
        for (uint8_t pi : P.plan.pow2) {
            const uint64_t v = args[pi].raw;
            if (v == 0 || (v & (v - 1)) != 0) [[unlikely]] {
                return refuse_raw("proof.pow2_violation: '{}' = {} is not a power of two", contract.params[pi].name, v);
            }
        }
    }

    // ---- 2. regions: non-NULL, alignment, length, no overflow / wrap ------------------------
    std::array<uint64_t, abi::kKernelCtxMaxArgs> bytes, lens;  // written for every region before any use
    for (size_t k = 0; k < P.region_count; ++k) {
        const size_t i = P.region_indices[k];
        const GenericArg& a = args[i];
        const GateParam& p = P.param[i];
        uint64_t len = p.len_lit;
        if (p.len_arg >= 0) {
            len = args[size_t(p.len_arg)].raw;
            if (p.len_signed && int64_t(len) < 0) [[unlikely]] return explain_region(contract, a, i, std::nullopt);
        } else if (p.len_arg == GateParam::kLenGeneral) {
            const auto v = eval_plan_len(P.plan.len[i], args);
            if (!v) [[unlikely]] return explain_region(contract, a, i, std::nullopt);
            len = *v;
        }
        const auto nb = mul_u64(a.elem_size, a.count);
        if (a.count < len || !nb) [[unlikely]] return explain_region(contract, a, i, len);
        lens[i] = len;
        bytes[i] = *nb;
        if (a.count == 0) continue;
        const uint64_t claimed = uint64_t(a.align) - 1;
        if (a.raw == 0 || a.align == 0 || (a.align & claimed) != 0 || (a.raw & (p.align_mask | claimed)) != 0 ||
            a.raw > UINTPTR_MAX - *nb) [[unlikely]] {
            return explain_region(contract, a, i, len);
        }
    }

    // ---- 2a. Phase 2.3: arena provenance (decided by the registry query above) ------------------------------
    if ((arena_outside | arena_overstated) != 0) [[unlikely]] {
        const size_t i = size_t(std::countr_zero(arena_outside | arena_overstated));
        const GenericArg& a = args[i];
        if (((arena_outside >> i) & 1u) != 0) {
            return refuse_raw("arena.contract_violation: '{}' = 0x{:x} + {} bytes is not a live allocation of arena {} (generation {})",
                              contract.params[i].name, a.raw, bytes[i], a.arena_id, a.scope_gen);
        }
        return refuse_raw("arena.contract_violation: '{}' claims {} reserved VA bytes, but arena {} reserves only {}",
                          contract.params[i].name, a.va_max_bytes, a.arena_id, avail[i]);
    }

    // ---- 2b. Phase 2.3: req proof.borrow(R, exclusive): R is byte-disjoint from EVERY other region
    //          argument (checked before region.disjoint so an aliasing exclusive borrow is named as such) ----
    if (P.has_exclusive_borrows) {
        for (const IrContract::BorrowReq& b : P.plan.borrow) {  // exclusive borrows only
            const size_t ix = b.param_index;
            if (args[ix].kind != GenericArg::Kind::RegionMut) [[unlikely]] {
                return refuse_raw("borrow.alias_conflict: proof.borrow({}, exclusive) needs a mutable region", contract.params[ix].name);
            }
            const void* px = reinterpret_cast<const void*>(uintptr_t(args[ix].raw));
            for (size_t k = 0; k < P.region_count; ++k) {
                const size_t j = P.region_indices[k];
                if (j == ix) continue;
                if (!disjoint_bytes(px, bytes[ix], reinterpret_cast<const void*>(uintptr_t(args[j].raw)), bytes[j])) [[unlikely]] {
                    return refuse_raw("borrow.alias_conflict: exclusive '{}' overlaps '{}'", contract.params[ix].name, contract.params[j].name);
                }
            }
        }
    }
    // ---- 3. req region.disjoint(a, b) ------------------------------------------------------
    if (P.has_disjoint) {
        for (size_t d = 0; d < P.plan.disjoint.size(); ++d) {
            const auto [jx, jy] = P.plan.disjoint[d];
            if (jx < 0 || jy < 0) [[unlikely]] {
                return refuse("region.disjoint({}, {}) names no parameter", P.plan.disjoint_names[d].first, P.plan.disjoint_names[d].second);
            }
            const size_t ix = size_t(jx), iy = size_t(jy);
            const void* px = reinterpret_cast<const void*>(uintptr_t(args[ix].raw));
            const void* py = reinterpret_cast<const void*>(uintptr_t(args[iy].raw));
            if (!disjoint_bytes(px, bytes[ix], py, bytes[iy])) [[unlikely]] {
                return refuse("region.disjoint({}, {}) violated", P.plan.disjoint_names[d].first, P.plan.disjoint_names[d].second);
            }
        }
    }

    // ---- 3b. Phase 2.3: req arena.reserve_va(R, max_bytes = B, align = A): R mutable, aligned (a non-NULL empty
    //          region is checked too), span <= B, arena-backed R reserves >= B, span <= its reserved VA ------------
    if (P.has_arena_reqs) {
        for (const IrContract::ArenaReq& r : P.plan.arena) {
            const size_t ix = r.param_index;
            const GenericArg& a = args[ix];
            if (a.kind != GenericArg::Kind::RegionMut || (a.raw & (uint64_t(r.align) - 1)) != 0 || bytes[ix] > r.max_bytes ||
                (a.arena_id != 0 && a.va_max_bytes < r.max_bytes) || (a.va_max_bytes != 0 && bytes[ix] > a.va_max_bytes)) [[unlikely]] {
                return explain_arena_req(r, contract.params[ix].name, a, bytes[ix]);
            }
        }
    }

    // ---- 4. MXCSR: fp.mode ftz_daz=off; FP units also need round-to-nearest-even and every SIMD
    //         exception masked (the IEEE-754 / gamma error model of the proofs, no #XM traps). One masked compare
    //         over FTZ | DAZ | RC | exception masks, as far as this contract constrains them -------------------
    if (P.mxcsr_mask != 0) {
        const uint32_t csr = _mm_getcsr();
        if ((csr & P.mxcsr_mask) != P.mxcsr_want) [[unlikely]] return explain_mxcsr(P, csr);
    }

    // ---- 5. registers + context, lfence, call ---------------------------------------------------
    if (!P.regs_ok) [[unlikely]] return explain_regs(contract);
    // KernelCtx is an implicit-lifetime aggregate. A pure unit may read only rodata, arg[0..6], *watchdog_flag and
    // const_pool, so exactly the first cache line and the four host words below are initialized; a capability unit's dispatcher also
    // reads cap_args / region_bounds, so a supervised call starts from an all-zero context.
    // Phase 4.3: a unit with 8..12 parameters reads arg[7..11] from the KernelCtxExt tail (ctx + 320), zeroed here too.
    alignas(abi::KernelCtxExt) std::byte ctx_mem[sizeof(abi::KernelCtxExt)];
    std::memset(ctx_mem, 0, Supervised ? sizeof(abi::KernelCtx) : abi::kKernelCtxLegacyBytes);  // unused arg[] slots read as zero
    // Phase 4.4: a supervised call also zeroes the tail (cap_args[4..5] of the 5- / 6-argument capability operations).
    bool zero_tail = n > abi::kKernelCtxCoreArgs;
    if constexpr (Supervised) zero_tail = true;
    if (zero_tail) std::memset(ctx_mem + abi::kCtxArgExtOffset, 0, abi::kKernelCtxExtBytes - abi::kCtxArgExtOffset);
    abi::KernelCtx& ctx = *std::launder(reinterpret_cast<abi::KernelCtx*>(ctx_mem));
    ctx.rodata = &abi::kRodata;
    ctx.watchdog_flag = watchdog_flag;  // Phase 2.4: always a readable u64 (a static zero or the live watchdog flag)
    ctx.cap_ctx = nullptr;
    ctx.region_count = 0;
    // Phase S2: the authenticated, immutable @const pool (it equals the one of the plan; the caller's contract keeps it alive)
    ctx.const_pool = contract.const_pool ? contract.const_pool->bytes.data() : nullptr;
    uint64_t reg[4] = {0, 0, 0, 0};  // rcx, rdx, r8, (GateParam::kNoSlot: KernelCtx only, never passed)
    for (size_t i = 0; i < n; ++i) {
        std::memcpy(ctx_mem + abi::ctx_arg_offset(i), &args[i].raw, 8);
        reg[P.param[i].slot] = args[i].raw;
    }
    const void* r9 = P.r9_rodata ? static_cast<const void*>(&abi::kRodata) : static_cast<const void*>(&ctx);
    // Phase 2.4: supervised call -- the live region arguments (their declared extents, already validated above:
    // non-NULL, aligned, no wrap) become the only memory capability buffers may name; the host keeps its own copy.
    [[maybe_unused]] std::conditional_t<Supervised, std::optional<cap_detail::ActiveScope>, char> active{};
    if constexpr (Supervised) {
        if (P.r9_rodata) return refuse("a capability unit needs r9 = &KernelCtx (the gate reads cap_args from it)");
        uint32_t nr = 0;
        for (size_t k = 0; k < P.region_count; ++k) {
            const size_t i = P.region_indices[k];
            const auto& p = contract.params[i];
            if (lens[i] == 0) continue;
            if (nr >= abi::kKernelCtxMaxRegions) return refuse("more live regions than KernelCtx::region_bounds holds");
            const auto ext = mul_u64(lens[i], uint64_t(p.elem_size));
            if (!ext) return refuse("'{}': declared extent overflows 64 bits", p.name);
            ctx.region_bounds[nr] = abi::KernelCtx::RegionBound{uintptr_t(args[i].raw), size_t(*ext), p.is_mut};
            cap->regions[nr] = ctx.region_bounds[nr];
            ++nr;
        }
        ctx.region_count = nr;
        cap->region_count = nr;
        ctx.cap_ctx = cap;
        cap->ctx = &ctx;
        // Phase 4.6R: only a unit that uses local.buf gets a stack window (bind_unit checked the contract against the certificate)
        bool local = contract.local_bytes != 0;
        for (const auto& f : contract.fns) local = local || f.local_bytes != 0;
        cap->stack_bytes = local ? unit.call_graph_max_stack() : 0u;
        cap->stack_hi = cap->stack_lo = 0;
        cap->pool_lo = cap->pool_hi = uint64_t(reinterpret_cast<uintptr_t>(ctx.const_pool));  // Phase 4.7B
        if (contract.const_pool) cap->pool_hi += contract.const_pool->bytes.size() - kConstPoolSentinel;
        active.emplace(&ctx, cap);
    }
    const auto enter = [&](auto fn) {
        if constexpr (Supervised) {
            if (cap->stack_bytes != 0) return invoke_unit_tracked(&cap->stack_hi, fn, reg[0], reg[1], reg[2], r9);
        }
        return invoke_unit(fn, reg[0], reg[1], reg[2], r9);
    };
    // The plan is not touched after the call: a host callback of the unit could re-enter the gate on this thread.
    const GateRet ret = P.ret;
    const ScalarTy ret_scalar = P.ret_scalar;
    const bool egress = P.needs_egress_check, zero_needs_scan = P.zero_needs_scan;
    GenericResult out;
    _mm_lfence();  // no speculative entry into the unit with unchecked arguments
    switch (ret) {
        case GateRet::Void: enter(unit.entry<GenericVoidFn>()); break;
        case GateRet::F32:
            out.xmm0_bits = uint64_t(std::bit_cast<uint32_t>(enter(unit.entry<GenericF32Fn>())));
            break;
        case GateRet::F64:
            out.xmm0_bits = std::bit_cast<uint64_t>(enter(unit.entry<GenericF64Fn>()));
            break;
        case GateRet::Gpr:
            out.gpr_bits = normalize_gpr(enter(unit.entry<GenericGprFn>()), ret_scalar);
            break;
    }

    // ---- 6. egress: a Higham gamma_f32 / gamma_f64 relative-error postcondition holds only inside
    //         the no-overflow / no-underflow domain of the standard model. O(1) on the result; the
    //         input scan runs only on the rare zero-norm cold path. ----------------------------------
    if (egress && !is_normal_result(out.xmm0_bits, ret == GateRet::F64) &&
        (zero_needs_scan || !is_zero_result(out.xmm0_bits, ret == GateRet::F64))) [[unlikely]] {
        if (auto why = check_egress(contract, args, lens, out.xmm0_bits, ret == GateRet::F64); !why.empty()) return std::unexpected(std::move(why));
    }
    return out;
}

}  // namespace ffi_detail

// Phase 2.1 .. 2.3 generic gate. Phase 2.4: KernelCtx::watchdog_flag = &kAlwaysZeroFlag (never null), and a unit
// with any @cap.grant capability is refused (ffi_call_wave_supervised is its only entry).
inline std::expected<GenericResult, std::string> ffi_call_wave_generic(const ExecutableUnit& unit, const IrContract& contract,
                                                                        std::span<const GenericArg> args) {
    return ffi_detail::wave_generic_call<false>(unit, contract, args, nullptr, &kAlwaysZeroFlag);
}

// =====================================================================================
// Phase 2.4: supervised FFI ingress (PHASE_2_4_SPEC section 3)
// =====================================================================================
struct SupervisedResult {
    GenericResult value;
    WatchdogReport watchdog;
    CapTelemetry io;
};

// Every ffi_call_wave_generic check, plus:
//   * cap.policy_denied unless the host allows every capability the unit was granted ((granted & ~allowed) == 0)
//   * a CapContext (effective caps = granted & allowed, quotas, sandbox root, captured stdio, CLI args) and
//     KernelCtx::region_bounds from the validated region arguments; the dispatcher serves only this KernelCtx
//   * a SupervisoryWatchdog (deadline / cancel / quota) whose flag is KernelCtx::watchdog_flag, disarmed and joined
//     after the RX call returns
// This overload supervises with a caller-owned watchdog, so another thread can cancel() the running unit; the
// watchdog is finish()ed (disarmed and joined) before returning.
inline std::expected<SupervisedResult, std::string> ffi_call_wave_supervised(const ExecutableUnit& unit, const IrContract& contract,
                                                                             std::span<const GenericArg> args, const CapPolicy& policy,
                                                                             SupervisoryWatchdog& wd) {
    if ((contract.granted_caps & kFreestandingCapsMask) != 0) {  // Phase 4.9B: no hosted runtime has a Ring-0 HAL
        wd.finish();
        return std::unexpected(std::format("cap.policy_denied: @cap.grant({}) is freestanding: only jot build --format elf-kernel provides it",
                                           cap_mask_text(contract.granted_caps & kFreestandingCapsMask)));
    }
    if ((policy.allowed_caps & ~kHostedCapsMask) != 0) {
        wd.finish();
        return std::unexpected(std::format("cap.policy_denied: unknown capability bits 0x{:x} in CapPolicy::allowed_caps",
                                           policy.allowed_caps & ~kHostedCapsMask));
    }
    if ((contract.granted_caps & ~policy.allowed_caps) != 0) {
        wd.finish();
        return std::unexpected(std::format("cap.policy_denied: the unit requires @cap.grant({}), the host policy allows only {}",
                                           cap_mask_text(contract.granted_caps), cap_mask_text(policy.allowed_caps)));
    }
    CapContext cap;
    cap.policy = &policy;
    cap.effective_caps = contract.granted_caps & policy.allowed_caps;
    cap.watchdog = &wd;
    const auto& spans = unit.fn_spans();
    for (const ParallelSlot& w : unit.parallel_workers()) {  // Phase 4.4B: worker id -> verified helper entry
        const uint64_t entry = w.span < spans.size() && spans[w.span].offset < unit.size()
                                   ? uint64_t(reinterpret_cast<uintptr_t>(unit.address())) + spans[w.span].offset
                                   : 0;
        cap.parallel.push_back(CapContext::ParallelEntry{entry, w.in_bytes, w.out_bytes});
    }
    for (uint32_t sp : contract.ffi_cb_spans) {
        const uint64_t entry = sp < spans.size() && spans[sp].offset < unit.size()
                                   ? uint64_t(reinterpret_cast<uintptr_t>(unit.address())) + spans[sp].offset
                                   : 0;
        cap.ffi_callbacks.push_back(entry);
    }
    auto r = ffi_detail::wave_generic_call<true>(unit, contract, args, &cap, wd.raw_flag());
    const WatchdogReport report = wd.finish();
    if (!r) return std::unexpected(r.error());
    return SupervisedResult{*r, report, std::move(cap.telemetry)};
}

inline std::expected<SupervisedResult, std::string> ffi_call_wave_supervised(const ExecutableUnit& unit, const IrContract& contract,
                                                                             std::span<const GenericArg> args, const CapPolicy& policy,
                                                                             const WatchdogConfig& watchdog_cfg = {}) {
    SupervisoryWatchdog wd(watchdog_cfg);
    return ffi_call_wave_supervised(unit, contract, args, policy, wd);
}

// =====================================================================================
// ThermalSelfMonitor
// =====================================================================================
class ThermalSelfMonitor {
public:
    struct Reading {
        double core_ghz = 0;     // effective core clock from the verified add-chain probe
        double tsc_ghz = 0;      // TSC rate vs QPC wall clock (must stay constant: invariant TSC)
        double drop = 0;         // relative core-clock drop vs. baseline (>0 = slower)
        double tsc_wall_dev = 0; // relative TSC/wall deviation vs. calibration
        bool throttling = false;
    };

    ThermalSelfMonitor(const ExecutableUnit& probe, const CycleTimer& timer) : probe_(probe), timer_(timer) {
        baseline_ = core_ghz();
    }

    double baseline_core_ghz() const noexcept { return baseline_; }

    // Effective core GHz: 32 dependent 1-cycle adds per iteration => cycles = 32 * iters.
    double core_ghz() const {
        constexpr uint64_t kIters = 1u << 16;  // ~2.1M core cycles per probe
        const ProbeFn fn = probe_.entry<ProbeFn>();
        volatile uint64_t sink = 0;
        std::vector<double> ghz;
        for (int r = 0; r < 9; ++r) {
            unsigned a0 = 0, a1 = 0;
            const uint64_t t0 = CycleTimer::begin(a0);
            sink = sink + invoke_unit(fn, kIters, uint64_t{1});
            const uint64_t t1 = CycleTimer::end(a1);
            if (a0 != a1) continue;
            const double ns = double(t1 - t0) / timer_.tsc_ghz();
            ghz.push_back(double(32 * kIters) / ns);
        }
        if (ghz.empty()) return 0;
        std::sort(ghz.begin(), ghz.end());
        return ghz[ghz.size() / 2];
    }

    Reading sample() const {
        Reading r;
        r.core_ghz = core_ghz();
        r.tsc_ghz = CycleTimer::measure_tsc_ghz(20);
        r.drop = baseline_ > 0 ? 1.0 - r.core_ghz / baseline_ : 0;
        r.tsc_wall_dev = std::abs(r.tsc_ghz - timer_.tsc_ghz()) / timer_.tsc_ghz();
        r.throttling = r.drop > 0.05 || r.tsc_wall_dev > 0.01;
        return r;
    }

private:
    const ExecutableUnit& probe_;
    const CycleTimer& timer_;
    double baseline_ = 0;
};

}  // namespace jot
