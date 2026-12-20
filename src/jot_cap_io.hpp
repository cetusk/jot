// jot_cap_io.hpp -- capability-gated host I/O runtime (PHASE_2_4_SPEC sections 1-2; namespace jot)
//
// Verified machine code never executes syscall / sysenter / int / in / out and never takes an arbitrary
// indirect branch. A capability unit (@cap.grant(stdio, fs_read, ...)) reaches the host only through:
//
//   caller (verified, 16B-aligned spill frame)        __jot_cap_gate (24 canonical bytes, final span)
//     mov [ctx + 80 + 8*i], a_i   (cap_args[0..3])      sub  rsp, 40               ; Win64 home space
//     mov rdx, ctx                                      call qword ptr [rip + 6]   ; -> sealed RO slot
//     mov ecx, <CapOpId 1..8>     (B9 imm32)            add  rsp, 40
//     call __jot_cap_gate         (E8 rel32)            ret ; nop ; <8-byte slot = cap_dispatch_entry_addr()>
//
// The TCB proves every call site statically (op id granted, rsp aligned); the loader fills the slot with
// cap_dispatch_entry_addr() in the RW staging buffer and only then seals the page read+execute (W^X).
//
//   Windows  jot_cap_dispatch(uint32_t op_id, abi::KernelCtx* ctx)  -- an ordinary Win64 function.
//   Linux    jot_cap_dispatch_win64_thunk: a hand-written asm entry that takes the Win64 call (ecx, rdx),
//            saves the Win64 non-volatiles SysV may clobber (rsi, rdi, xmm6..xmm15) and calls the plain
//            SysV jot_cap_dispatch_impl -- GCC never generates ms_abi code for it.
//
// jot_cap_dispatch_impl re-checks everything at run time (defense in depth):
//   1. ctx is this thread's live supervised KernelCtx, ctx->cap_ctx its CapContext, and the region bounds in
//      the (unit-writable) KernelCtx still equal the host's own copy               -> cap.bad_context
//   2. op_id in 1..8 and required_cap_bit(op_id) in effective_caps = granted & allowed -> cap.permission_denied
//   3. io_ops < max_io_ops (else the watchdog, if any, trips QuotaExceeded)         -> cap.quota_exceeded
//   4. every (ptr, len) lies inside ONE live region argument; output buffers inside a writable one
//                                                                                    -> cap.buffer_bounds
//   5. io_bytes + len <= max_io_bytes before the transfer                           -> cap.quota_exceeded
//   6. fs paths: resolve_sandbox_path(fs_sandbox_root, path) (no absolute / drive / UNC / '..' / NUL /
//      device names; canonical result strictly inside the canonical root, symlinks resolved)
//                                                                                    -> cap.sandbox_denied
// Every failure returns UINT64_MAX and records the code in CapTelemetry::last_error. Nothing throws
// across the JIT frames (the dispatcher is noexcept and catches internally).
//
// The capability vocabulary itself (CapBit, kIoCapsMask, CapOpId, required_cap_bit) is pure data shared
// with the Minimal TCB, so it is defined next to the KernelCtx layout in jot_ir.hpp and used here.
#pragma once

#include "jot_ir.hpp"
#include "jot_watchdog.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include <immintrin.h>  // Phase 4.4B: _mm_getcsr / _mm_setcsr (a worker runs under the caller's MXCSR)

// ---- Phase 4.4B: the sealed parallel worker entry -------------------------------------------------------------------
// A cap.parallel_for worker is a verified @fn helper: internal convention rcx = begin, rdx = end, r8 = &In, r9 = &Out,
// r11 = extra, r10 = &KernelCtx (its own private copy), result in rax, Win64 non-volatiles preserved, rsp % 16 == 8 at
// entry. Only this trampoline enters it, with the address the host takes from the certificate's parallel table (code
// base + fn_spans[span].offset) -- the verified code itself never holds or branches to a function address.
//   sub rsp, 40 ; mov rax, rcx(Win64) | rdi(SysV) ; mov rcx, [rax+8] ; mov rdx, [rax+16] ; mov r8, [rax+24] ;
//   mov r9, [rax+32] ; mov r11, [rax+40] ; mov r10, [rax+48] ; call [rax] ; add rsp, 40 ; ret
namespace jot::cap_detail {
struct WorkerCall {
    uint64_t entry, begin, end, in, out, extra, ctx;
};
static_assert(sizeof(WorkerCall) == 56 && offsetof(WorkerCall, ctx) == 48);
}  // namespace jot::cap_detail
#ifndef _WIN32
extern "C" uint64_t jot_parallel_enter(const jot::cap_detail::WorkerCall* call);
asm(R"(
    .pushsection .text.jot_parallel_enter,"axG",@progbits,jot_parallel_enter,comdat
    .weak jot_parallel_enter
    .type jot_parallel_enter, @function
    .p2align 4
jot_parallel_enter:
    endbr64
    sub $40, %rsp
    mov %rdi, %rax
    mov 8(%rax), %rcx
    mov 16(%rax), %rdx
    mov 24(%rax), %r8
    mov 32(%rax), %r9
    mov 40(%rax), %r11
    mov 48(%rax), %r10
    call *(%rax)
    add $40, %rsp
    ret
    .size jot_parallel_enter, .-jot_parallel_enter
    .popsection
)");
#endif

namespace jot {

static_assert(kCapStdio == 1u && kCapFsRead == 2u && kCapFsWrite == 4u && kCapClock == 8u && kCapArgs == 16u &&
                  kCapWatchdog == 32u && kAllCapsMask == 63u,
              "PHASE_2_4_SPEC capability bit assignment");
static_assert(kCapEnv == 64u && kCapAlloc == 128u && kCapNet == 256u && kCapParallel == 512u && kCapFfi == 1024u &&
                  kIoCapsMask == (kKnownCapsMask & ~uint32_t(kCapWatchdog)),
              "PHASE_4_4_SPEC section 1 capability bit assignment");
static_assert(kOpStdioWrite == 1 && kOpStdioRead == 2 && kOpFsRead == 3 && kOpFsWrite == 4 && kOpClockNs == 5 && kOpArgsCopy == 6 &&
                  kOpArgsCount == 7 && kOpFsWriteExec == 8,
              "PHASE_2_4_SPEC / PHASE_S2_SPEC capability operation ids");

inline constexpr uint64_t kCapFailure = std::numeric_limits<uint64_t>::max();

// Host-side grant: the runtime effective mask is contract.granted_caps & allowed_caps, and
// ffi_call_wave_supervised refuses a unit that needs a capability the host did not allow.
// Phase 4.4 sealed outbound C-FFI (PHASE_4_4_SPEC section 5): a slot of CapPolicy::ffi_table is a host C function
// pointer with a per-argument policy. A buffer argument (ReadBuf / WriteBuf) names the scalar argument that carries its
// byte length; the dispatcher checks [ptr, ptr + len) against the live region bounds (a writable region for WriteBuf)
// before the call. An empty slot, a bad policy or a bounds violation returns UINT64_MAX (cap.ffi_denied / cap.buffer_bounds).
enum class FfiArgKind : uint8_t { Scalar, ReadBuf, WriteBuf };
struct FfiArgPolicy {
    FfiArgKind kind = FfiArgKind::Scalar;
    uint8_t len_idx = 0;  // ReadBuf / WriteBuf: the index (0..3) of the Scalar argument holding the buffer's byte length
};
using FfiFn = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t);  // the host's native C calling convention
struct FfiSlot {
    FfiFn fn = nullptr;
    std::array<FfiArgPolicy, 4> args{};
    std::string name;
};
inline constexpr size_t kFfiSlots = 64;
inline constexpr size_t kCapHandleSlots = 64;  // fd / arena / socket handles 1..64

struct CapPolicy {
    uint32_t allowed_caps = 0;
    std::filesystem::path fs_sandbox_root;  // required by fs_read / fs_write (empty: every file op is denied)
    uint64_t max_io_ops = 1024;
    uint64_t max_io_bytes = 1ULL << 20;
    bool capture_stdio = false;             // true: stdout -> CapTelemetry::stdout_captured, stdin <- stdin_data
    std::string stdin_data;
    std::vector<std::string> cli_args;      // cap.args_copy(idx, ...), cap.args_count()
    // ---- Phase 4.4 ----
    std::vector<std::string> env_allowlist;            // cap.env_get: names read from the live environment
    std::map<std::string, std::string> env_overrides;  // cap.env_get: fixed values (checked first; jot run --env K=V)
    uint64_t max_alloc_bytes = 64ULL << 20;            // cap.arena_*: committed bytes over every live arena
    bool net_loopback_only = true;                     // cap.net_*: 127.0.0.1 only (cap.sandbox_denied otherwise)
    std::array<FfiSlot, kFfiSlots> ffi_table{};        // cap.ffi_call slots 0..63 (empty: denied)
};

struct CapTelemetry {
    uint64_t io_ops = 0;
    uint64_t io_bytes = 0;
    std::string stdout_captured;
    std::string stderr_captured;  // Phase 4.4: cap.stderr_write under capture_stdio
    std::string last_error;  // the last failure code ("cap.permission_denied", ...), "" if none
};

// =====================================================================================
// Strict path sandbox
// =====================================================================================
namespace cap_detail {

inline bool same_component(const std::filesystem::path& a, const std::filesystem::path& b) {
#ifdef _WIN32
    const std::wstring x = a.native(), y = b.native();
    if (x.size() != y.size()) return false;
    for (size_t i = 0; i < x.size(); ++i) {
        wchar_t p = x[i], q = y[i];
        if (p >= L'A' && p <= L'Z') p = wchar_t(p - L'A' + L'a');
        if (q >= L'A' && q <= L'Z') q = wchar_t(q - L'A' + L'a');
        if (p != q) return false;
    }
    return true;
#else
    return a == b;
#endif
}

// Reserved Windows device names (CON, PRN, AUX, NUL, COM1..9, LPT1..9), with or without an extension.
// Rejected on every OS so a sandboxed program behaves identically everywhere.
inline bool device_name(std::string_view comp) {
    const size_t dot = comp.find('.');
    std::string stem(comp.substr(0, dot));
    for (char& ch : stem) {
        if (ch >= 'a' && ch <= 'z') ch = char(ch - 'a' + 'A');
    }
    while (!stem.empty() && (stem.back() == ' ')) stem.pop_back();
    if (stem == "CON" || stem == "PRN" || stem == "AUX" || stem == "NUL") return true;
    if (stem.size() == 4 && (stem.starts_with("COM") || stem.starts_with("LPT")) && stem[3] >= '1' && stem[3] <= '9') return true;
    return false;
}

}  // namespace cap_detail

// Resolves `rel_path` (bytes from verified code, interpreted as UTF-8) strictly inside `root`.
// Rejects: empty root / path, NUL bytes, a leading '/' or '\' (absolute, UNC, \\?\), any ':' (drive letters,
// NTFS streams), '..' components, reserved device names; then canonical(root) and weakly_canonical(root / rel)
// (symlinks in every existing prefix resolved) must satisfy result = canonical_root / c1 / ... / cn, n >= 1,
// compared component-wise (so /sandbox never admits /sandbox2) -- a symlink leading outside is rejected.
inline std::expected<std::filesystem::path, std::string> resolve_sandbox_path(const std::filesystem::path& root,
                                                                              std::string_view rel_path) {
    namespace fs = std::filesystem;
    auto deny = [](std::string why) { return std::unexpected(std::string("cap.sandbox_denied: ") + why); };
    if (root.empty()) return deny("no fs_sandbox_root configured");
    if (rel_path.empty()) return deny("empty path");
    if (rel_path.find('\0') != std::string_view::npos) return deny("embedded NUL byte");
    if (rel_path.front() == '/' || rel_path.front() == '\\') return deny("absolute / UNC path");
    if (rel_path.find(':') != std::string_view::npos) return deny("drive letter or stream separator ':'");
    size_t pos = 0;
    while (pos <= rel_path.size()) {
        size_t next = rel_path.find_first_of("/\\", pos);
        if (next == std::string_view::npos) next = rel_path.size();
        const std::string_view comp = rel_path.substr(pos, next - pos);
        if (comp == "..") return deny("'..' component");
        if (!comp.empty() && cap_detail::device_name(comp)) return deny("reserved device name");
        pos = next + 1;
    }
    try {
        std::error_code ec;
        const fs::path canon_root = fs::canonical(root, ec);
        if (ec || !fs::is_directory(canon_root, ec) || ec) return deny("fs_sandbox_root is not an existing directory");
        std::u8string u8(rel_path.size(), u8'\0');
        std::memcpy(u8.data(), rel_path.data(), rel_path.size());
        const fs::path rel(u8);
        if (rel.has_root_name() || rel.has_root_directory() || rel.is_absolute()) return deny("rooted path");
        const fs::path cand = fs::weakly_canonical(canon_root / rel, ec);
        if (ec) return deny("path cannot be canonicalized");
        auto ri = canon_root.begin(), ci = cand.begin();
        for (; ri != canon_root.end(); ++ri, ++ci) {
            if (ci == cand.end() || !cap_detail::same_component(*ri, *ci)) return deny("resolves outside the sandbox root");
        }
        size_t extra = 0;
        for (; ci != cand.end(); ++ci) {
            if (*ci == "..") return deny("resolves outside the sandbox root");
            if (!ci->empty() && *ci != ".") ++extra;
        }
        if (extra == 0) return deny("path names the sandbox root itself");
        return cand;
    } catch (const std::exception&) {
        return deny("invalid path encoding");
    }
}

// =====================================================================================
// CapContext: the host state of one supervised call (owned by ffi_call_wave_supervised)
// =====================================================================================
// Phase 4.4: the sealed per-call handle tables (fds, arenas, sockets: handles 1..64). Everything still open when the
// supervised call ends is closed / freed by the destructor (CapContext owns them).
struct CapResources {
#ifdef _WIN32
    using OsFile = HANDLE;
    using OsSock = SOCKET;
    static inline const OsFile kNoFile = INVALID_HANDLE_VALUE;
    static constexpr OsSock kNoSock = INVALID_SOCKET;
#else
    using OsFile = int;
    using OsSock = int;
    static constexpr OsFile kNoFile = -1;
    static constexpr OsSock kNoSock = -1;
#endif
    struct File {
        OsFile h = kNoFile;
        uint64_t flags = 0;
    };
    struct Arena {
        uint8_t* base = nullptr;
        uint64_t cur = 0, max = 0, committed = 0, reserved = 0;
    };
    struct Sock {
        OsSock s = kNoSock;
        uint8_t kind = 0;  // 1 TCP listener, 2 TCP stream, 3 UDP
    };
    std::array<File, kCapHandleSlots> files{};
    std::array<Arena, kCapHandleSlots> arenas{};
    std::array<Sock, kCapHandleSlots> socks{};
    uint64_t alloc_bytes = 0;
    CapResources() {
        for (File& f : files) f.h = kNoFile;
    }
    CapResources(const CapResources&) = delete;
    CapResources& operator=(const CapResources&) = delete;
    ~CapResources() { close_all(); }
    static void close_file(OsFile h) noexcept {
#ifdef _WIN32
        CloseHandle(h);
#else
        ::close(h);
#endif
    }
    static void close_sock(OsSock s) noexcept {
#ifdef _WIN32
        closesocket(s);
#else
        ::close(s);
#endif
    }
    static void free_arena(Arena& a) noexcept {
        if (!a.base) return;
#ifdef _WIN32
        VirtualFree(a.base, 0, MEM_RELEASE);
#else
        munmap(a.base, size_t(a.reserved));
#endif
        a = Arena{};
    }
    void close_all() noexcept {
        for (File& f : files) {
            if (f.h != kNoFile) close_file(f.h);
            f = File{};
            f.h = kNoFile;
        }
        for (Arena& a : arenas) free_arena(a);
        for (Sock& k : socks) {
            if (k.kind != 0) close_sock(k.s);
            k = Sock{};
        }
        alloc_bytes = 0;
    }
};

// ---- Phase 4.5 §3: the persistent cap.parallel_for worker pool ------------------------------------------------------------
// Owned by a CapContext and created by its first cap.parallel_for. Worker k (1 .. T-1) is a thread spawned the first time a
// call needs it and reused by every later call: a call publishes a new generation (gen_) after stamping the slot of every
// participating worker, wakes sleepers only when one is parked, runs k = 0 on the calling thread and waits for done_ ==
// T - 1 (2 000 _mm_pause() spins, then a condition variable). A parked worker spins the same 2 000 pauses before it sleeps.
// The destructor (i.e. ~CapContext) stops and joins every thread. Partitions, worker order and the wrapping sum are those of
// the per-call threads it replaces.
class ParallelPool {
public:
    using Job = void (*)(void* arg, uint64_t k);
    static constexpr int kSpin = 2000;

    ParallelPool() = default;
    ParallelPool(const ParallelPool&) = delete;
    ParallelPool& operator=(const ParallelPool&) = delete;
    ~ParallelPool() { shutdown(); }

    // job(arg, k) for every k < T (k = 0 on the caller); returns when all of them finished. false: a worker thread could
    // not be created (then no job ran).
    bool run(uint64_t T, Job job, void* arg) {
        if (T == 0) return true;
        const uint64_t need = T - 1;
        if (need >= kSlots) return false;
        try {
            while (threads_.size() < need) {
                const uint64_t k = threads_.size() + 1;
                const uint64_t seen = gen_.load(std::memory_order_acquire);
                threads_.emplace_back([this, k, seen] { loop(k, seen); });
                ++spawned_;
            }
        } catch (...) {
            return false;
        }
        job_.store(job, std::memory_order_relaxed);
        arg_.store(arg, std::memory_order_relaxed);
        need_.store(need, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        const uint64_t g = gen_.load(std::memory_order_relaxed) + 1;
        for (uint64_t k = 1; k <= need; ++k) slot_[k].store(g, std::memory_order_relaxed);
        gen_.store(g, std::memory_order_seq_cst);
        if (need != 0 && sleepers_.load(std::memory_order_seq_cst) != 0) {
            std::lock_guard<std::mutex> lk(m_);
            go_.notify_all();
        }
        job(arg, 0);
        for (int s = 0; done_.load(std::memory_order_acquire) != need; ++s) {
            if (s < kSpin) {
                _mm_pause();
                continue;
            }
            std::unique_lock<std::mutex> lk(m_);
            fin_.wait(lk, [&] { return done_.load(std::memory_order_acquire) == need; });
            break;
        }
        ++dispatches_;
        return true;
    }
    uint64_t threads() const noexcept { return threads_.size(); }        // live pool threads (workers 1 .. n)
    uint64_t spawned() const noexcept { return spawned_; }               // threads ever created (== threads())
    uint64_t dispatches() const noexcept { return dispatches_; }         // completed run() calls

private:
    static constexpr uint64_t kSlots = 64;  // > kParallelMaxThreads

    void loop(uint64_t k, uint64_t seen) {
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            for (int s = 0; g == seen && s < kSpin && !stop_.load(std::memory_order_relaxed); ++s) {
                _mm_pause();
                g = gen_.load(std::memory_order_acquire);
            }
            if (g == seen) {
                std::unique_lock<std::mutex> lk(m_);
                sleepers_.fetch_add(1, std::memory_order_seq_cst);
                go_.wait(lk, [&] { return gen_.load(std::memory_order_seq_cst) != seen || stop_.load(std::memory_order_seq_cst); });
                sleepers_.fetch_sub(1, std::memory_order_seq_cst);
                g = gen_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = g;
            if (slot_[k].load(std::memory_order_acquire) != g) continue;  // not a worker of this generation
            job_.load(std::memory_order_relaxed)(arg_.load(std::memory_order_relaxed), k);
            if (done_.fetch_add(1, std::memory_order_acq_rel) + 1 == need_.load(std::memory_order_relaxed)) {
                std::lock_guard<std::mutex> lk(m_);
                fin_.notify_one();
            }
        }
    }
    void shutdown() noexcept {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_.store(true, std::memory_order_seq_cst);
        }
        go_.notify_all();
        for (std::thread& t : threads_) {
            if (t.joinable()) t.join();
        }
        threads_.clear();
    }

    std::vector<std::thread> threads_;
    std::array<std::atomic<uint64_t>, kSlots> slot_{};
    std::atomic<uint64_t> gen_{0}, done_{0}, need_{0}, sleepers_{0};
    std::atomic<Job> job_{nullptr};
    std::atomic<void*> arg_{nullptr};
    std::atomic<bool> stop_{false};
    std::mutex m_;
    std::condition_variable go_, fin_;
    uint64_t spawned_ = 0, dispatches_ = 0;
};

struct CapContext {
    const CapPolicy* policy = nullptr;
    uint32_t effective_caps = 0;               // contract.granted_caps & policy.allowed_caps
    CapTelemetry telemetry;
    SupervisoryWatchdog* watchdog = nullptr;   // QuotaExceeded trips it
    const abi::KernelCtx* ctx = nullptr;       // the one KernelCtx this context serves
    std::array<abi::KernelCtx::RegionBound, abi::kKernelCtxMaxRegions> regions{};  // host copy (authoritative)
    uint32_t region_count = 0;
    size_t stdin_pos = 0;
    std::unique_ptr<CapResources> res;  // Phase 4.4: created by the first fd / arena / socket operation
    // Phase 4.4B: the unit's verified parallel worker table (worker id -> entry address, region extents), set by the
    // loader from the re-verified certificate; empty: every cap.parallel_for is denied
    struct ParallelEntry {
        uint64_t entry = 0;
        uint64_t in_bytes = 0, out_bytes = 0;
    };
    std::vector<ParallelEntry> parallel{};
    // Phase 4.5: the persistent worker pool and the per-call scratch it reuses (created by the first cap.parallel_for;
    // its destructor joins every worker thread)
    struct ParallelScratch {
        std::vector<abi::KernelCtxExt> ctxs;
        std::vector<cap_detail::WorkerCall> calls;
        std::vector<uint64_t> ret;
        unsigned csr = 0;
    };
    std::unique_ptr<ParallelScratch> parallel_scratch{};
    std::unique_ptr<ParallelPool> parallel_pool{};
};

namespace cap_detail {

// The (ctx, cap) pair of the supervised call running on this thread (set by ActiveScope for exactly the
// duration of the RX call). The dispatcher serves no other KernelCtx.
struct Active {
    const abi::KernelCtx* ctx = nullptr;
    CapContext* cap = nullptr;
};
inline Active& active() noexcept {
    thread_local Active a;
    return a;
}

class ActiveScope {
public:
    ActiveScope(const abi::KernelCtx* ctx, CapContext* cap) noexcept : prev_(active()) { active() = Active{ctx, cap}; }
    ~ActiveScope() { active() = prev_; }
    ActiveScope(const ActiveScope&) = delete;
    ActiveScope& operator=(const ActiveScope&) = delete;

private:
    Active prev_;
};

inline uint64_t fail(CapContext& c, const char* code) noexcept {
    try {
        c.telemetry.last_error = code;
    } catch (...) {
    }
    return kCapFailure;
}

// [ptr, ptr + len) lies inside one live region argument (and a writable one when `write`). len == 0 touches
// nothing and is always in bounds.
inline bool in_bounds(const CapContext& c, uint64_t ptr, uint64_t len, bool write) noexcept {
    if (len == 0) return true;
    if (ptr > std::numeric_limits<uint64_t>::max() - len) return false;
    for (uint32_t i = 0; i < c.region_count && i < abi::kKernelCtxMaxRegions; ++i) {
        const auto& r = c.regions[i];
        const uint64_t lo = uint64_t(r.base), n = uint64_t(r.bytes);
        if (n == 0 || lo > std::numeric_limits<uint64_t>::max() - n) continue;
        if (ptr >= lo && ptr + len <= lo + n && (!write || r.writable)) return true;
    }
    return false;
}

inline bool regions_intact(const CapContext& c, const abi::KernelCtx& k) noexcept {
    if (k.region_count != c.region_count || c.region_count > abi::kKernelCtxMaxRegions) return false;
    for (uint32_t i = 0; i < c.region_count; ++i) {
        const auto &a = k.region_bounds[i], &b = c.regions[i];
        if (a.base != b.base || a.bytes != b.bytes || a.writable != b.writable) return false;
    }
    return true;
}

inline uint64_t monotonic_ns() noexcept {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline uint64_t dispatch44(CapContext& c, uint32_t op_id, const std::array<uint64_t, abi::kCapArgsMax>& a) noexcept;

inline uint64_t dispatch(uint32_t op_id, abi::KernelCtx* ctx) noexcept {
    // ---- 1. this thread's live supervised context, unmodified bounds -------------------------
    const Active a = active();
    if (ctx == nullptr || a.cap == nullptr || ctx != a.ctx) {
        if (a.cap) return fail(*a.cap, "cap.bad_context");
        return kCapFailure;
    }
    CapContext& c = *a.cap;
    if (ctx->cap_ctx != static_cast<void*>(&c) || c.ctx != ctx || c.policy == nullptr || !regions_intact(c, *ctx)) {
        return fail(c, "cap.bad_context");
    }
    const CapPolicy& P = *c.policy;
    // ---- 2. permission -------------------------------------------------------------------------
    const uint32_t need = required_cap_bit(op_id);
    if (op_id < kCapOpMin || op_id > kCapOpLast || need == kCapNone || (need & c.effective_caps) == 0) {
        return fail(c, "cap.permission_denied");
    }
    // ---- 3. operation quota --------------------------------------------------------------------
    if (c.telemetry.io_ops >= P.max_io_ops) {
        if (c.watchdog) c.watchdog->trip_quota();
        return fail(c, "cap.quota_exceeded");
    }
    ++c.telemetry.io_ops;
    const uint64_t a0 = ctx->cap_args[0], a1 = ctx->cap_args[1], a2 = ctx->cap_args[2], a3 = ctx->cap_args[3];
    if (op_id >= kCapOpExtMin) {  // Phase 4.4: cap_args[4..5] live at ctx + 360 / 368 (the unit has the 384-byte context)
        std::array<uint64_t, abi::kCapArgsMax> w{a0, a1, a2, a3, 0, 0};
        if (cap_op_wide(op_id)) {
            const auto* ext = reinterpret_cast<const abi::KernelCtxExt*>(ctx);
            w[4] = ext->cap_args_ext[0];
            w[5] = ext->cap_args_ext[1];
        }
        return dispatch44(c, op_id, w);
    }
    auto bytes_ok = [&](uint64_t len) {
        if (len > P.max_io_bytes || c.telemetry.io_bytes > P.max_io_bytes - len) {
            if (c.watchdog) c.watchdog->trip_quota();
            return false;
        }
        return true;
    };
    auto ptr = [](uint64_t v) { return reinterpret_cast<uint8_t*>(uintptr_t(v)); };
    try {
        switch (op_id) {
            case kOpClockNs: return monotonic_ns();
            case kOpArgsCount: return P.cli_args.size();
            case kOpStdioWrite: {  // (buf, len) -> bytes written
                if (!in_bounds(c, a0, a1, false)) return fail(c, "cap.buffer_bounds");
                if (!bytes_ok(a1)) return fail(c, "cap.quota_exceeded");
                if (a1 != 0) {
                    if (P.capture_stdio) {
                        c.telemetry.stdout_captured.append(reinterpret_cast<const char*>(ptr(a0)), size_t(a1));
                    } else {
                        const size_t w = std::fwrite(ptr(a0), 1, size_t(a1), stdout);
                        std::fflush(stdout);
                        c.telemetry.io_bytes += w;
                        return w;
                    }
                }
                c.telemetry.io_bytes += a1;
                return a1;
            }
            case kOpStdioRead: {  // (buf, cap) -> bytes read (0: end of input)
                if (!in_bounds(c, a0, a1, true)) return fail(c, "cap.buffer_bounds");
                if (!bytes_ok(a1)) return fail(c, "cap.quota_exceeded");
                size_t n = 0;
                if (a1 != 0) {
                    if (P.capture_stdio) {
                        const size_t left = P.stdin_data.size() - std::min(c.stdin_pos, P.stdin_data.size());
                        n = std::min<size_t>(left, size_t(a1));
                        std::memcpy(ptr(a0), P.stdin_data.data() + c.stdin_pos, n);
                        c.stdin_pos += n;
                    } else {
                        n = std::fread(ptr(a0), 1, size_t(a1), stdin);
                    }
                }
                c.telemetry.io_bytes += n;
                return n;
            }
            case kOpFsRead:     // (path, path_len, out, out_cap) -> bytes read
            case kOpFsWrite:    // (path, path_len, data, data_len) -> bytes written
            case kOpFsWriteExec: {  // the same, and the file becomes executable (POSIX mode 0755; no such bit on Windows)
                const bool rd = op_id == kOpFsRead;
                if (!in_bounds(c, a0, a1, false) || !in_bounds(c, a2, a3, rd)) return fail(c, "cap.buffer_bounds");
                if (a1 == 0 || a1 > 4096) return fail(c, "cap.sandbox_denied");
                if (!bytes_ok(a3)) return fail(c, "cap.quota_exceeded");
                const auto path = resolve_sandbox_path(P.fs_sandbox_root, std::string_view(reinterpret_cast<const char*>(ptr(a0)), size_t(a1)));
                if (!path) return fail(c, "cap.sandbox_denied");
                if (rd) {
                    std::ifstream f(*path, std::ios::binary);
                    if (!f) return fail(c, "cap.io_error");
                    f.read(reinterpret_cast<char*>(ptr(a2)), std::streamsize(a3));
                    const uint64_t n = uint64_t(f.gcount());
                    if (f.bad()) return fail(c, "cap.io_error");
                    c.telemetry.io_bytes += n;
                    return n;
                }
                std::ofstream f(*path, std::ios::binary | std::ios::trunc);
                if (!f) return fail(c, "cap.io_error");
                f.write(reinterpret_cast<const char*>(ptr(a2)), std::streamsize(a3));
                f.flush();
                if (!f) return fail(c, "cap.io_error");
#ifndef _WIN32
                if (op_id == kOpFsWriteExec) {
                    std::error_code ec;
                    std::filesystem::permissions(*path, std::filesystem::perms(0755), std::filesystem::perm_options::replace, ec);
                    if (ec) return fail(c, "cap.io_error");
                }
#endif
                c.telemetry.io_bytes += a3;
                return a3;
            }
            case kOpArgsCopy: {  // (idx, out, out_cap) -> full byte length of cli_args[idx]; copies min(len, cap)
                if (!in_bounds(c, a1, a2, true)) return fail(c, "cap.buffer_bounds");
                if (a0 >= P.cli_args.size()) return fail(c, "cap.args_index");
                const std::string& s = P.cli_args[size_t(a0)];
                const size_t n = std::min<size_t>(s.size(), size_t(a2));
                if (!bytes_ok(n)) return fail(c, "cap.quota_exceeded");
                if (n != 0) std::memcpy(ptr(a1), s.data(), n);
                c.telemetry.io_bytes += n;
                return s.size();
            }
            default: return fail(c, "cap.permission_denied");
        }
    } catch (...) {
        return fail(c, "cap.io_error");
    }
}

// =====================================================================================
// Phase 4.4A operations (PHASE_4_4_SPEC sections 2-5): stderr, env, sleep, the sealed 64-slot fd table, fs metadata,
// handle-based dynamic arenas, TCP / UDP sockets and the allowlisted outbound C-FFI gate. Permission, the operation quota
// and the KernelCtx integrity were already checked by dispatch(); every buffer is checked here before any OS call.
// =====================================================================================
inline constexpr uint64_t kSleepMaxNs = 60'000'000'000ull;     // one cap.sleep_ns call sleeps at most 60 s
inline constexpr uint64_t kNetTimeoutMaxMs = 60'000;           // one blocking net call waits at most 60 s
inline constexpr uint64_t kArenaMaxBytes = uint64_t(1) << 32;  // 4 GiB per arena
inline constexpr uint64_t kNetTimeout = kCapFailure - 1;       // cap.net_recv / net_udp_recv_from: no data within the timeout
inline constexpr uint64_t kFsOpenRead = 1, kFsOpenWrite = 2, kFsOpenCreate = 4, kFsOpenTrunc = 8, kFsOpenAppend = 16;
inline constexpr uint64_t kIpLoopback = 0x7F000001u;

// The flags cap.fs_open accepts: known bits only, READ or WRITE, and CREATE / TRUNC / APPEND only together with WRITE.
inline constexpr bool fs_open_flags_ok(uint64_t f) noexcept {
    return (f & ~uint64_t(31)) == 0 && (f & 3) != 0 && ((f & 28) == 0 || (f & kFsOpenWrite) != 0);
}

#ifdef _WIN32
inline bool wsa_ready() noexcept {
    static const bool ok = [] {
        WSADATA d{};
        return WSAStartup(MAKEWORD(2, 2), &d) == 0;
    }();
    return ok;
}
using SockLen = int;
#else
using SockLen = socklen_t;
#endif

// ---- Phase 4.4B: cap.parallel_for --------------------------------------------------------------------------------------
#ifdef _WIN32
// The Windows trampoline: the bytes above (rcx form) in a private page sealed read+execute once.
inline uint64_t (*parallel_trampoline())(const WorkerCall*) {
    static uint64_t (*const fn)(const WorkerCall*) = []() -> uint64_t (*)(const WorkerCall*) {
        static constexpr uint8_t kCode[] = {0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xC8, 0x48, 0x8B, 0x48, 0x08, 0x48, 0x8B, 0x50, 0x10,
                                            0x4C, 0x8B, 0x40, 0x18, 0x4C, 0x8B, 0x48, 0x20, 0x4C, 0x8B, 0x58, 0x28, 0x4C, 0x8B, 0x50,
                                            0x30, 0xFF, 0x10, 0x48, 0x83, 0xC4, 0x28, 0xC3};
        void* mem = VirtualAlloc(nullptr, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (mem == nullptr) return nullptr;
        std::memset(mem, 0xCC, 4096);
        std::memcpy(mem, kCode, sizeof(kCode));
        DWORD old = 0;
        if (!VirtualProtect(mem, 4096, PAGE_EXECUTE_READ, &old) || !FlushInstructionCache(GetCurrentProcess(), mem, sizeof(kCode))) {
            VirtualFree(mem, 0, MEM_RELEASE);
            return nullptr;
        }
        return reinterpret_cast<uint64_t (*)(const WorkerCall*)>(mem);
    }();
    return fn;
}
inline uint64_t enter_worker(const WorkerCall& w) { return parallel_trampoline()(&w); }
inline bool parallel_ready() { return parallel_trampoline() != nullptr; }
#else
inline uint64_t enter_worker(const WorkerCall& w) { return jot_parallel_enter(&w); }
inline bool parallel_ready() { return true; }
#endif

// (worker id, count, threads, In, Out, extra) -> the wrapping u64 sum of the T worker results (count == 0: 0, nothing runs).
// The worker's extents come from the certificate's table: [In, In + in_bytes) inside one live region, [Out, Out + out_bytes)
// inside one writable region, the two byte ranges disjoint. Each worker gets a private copy of the KernelCtx (cap_ctx
// cleared: a pure worker never reaches the gate) and the caller's MXCSR; worker 0 runs on the calling thread.
inline uint64_t parallel_for(CapContext& c, const std::array<uint64_t, abi::kCapArgsMax>& a) noexcept {
    if (a[0] >= c.parallel.size()) return fail(c, "cap.parallel_denied");
    const CapContext::ParallelEntry& W = c.parallel[size_t(a[0])];
    const uint64_t in = a[3], out = a[4];
    if (W.entry == 0 || !in_bounds(c, in, W.in_bytes, false) || !in_bounds(c, out, W.out_bytes, true)) return fail(c, "cap.buffer_bounds");
    if (!(in + W.in_bytes <= out || out + W.out_bytes <= in)) return fail(c, "cap.parallel_alias");
    const uint64_t count = a[1];
    if (count == 0) return 0;
    if (c.watchdog != nullptr && c.watchdog->tripped()) return fail(c, "cap.watchdog_tripped");
    if (!parallel_ready()) return fail(c, "cap.parallel_spawn");
    const uint64_t T = parallel_threads(count, a[2], std::max(1u, std::thread::hardware_concurrency()));
    try {
        if (!c.parallel_scratch) c.parallel_scratch = std::make_unique<CapContext::ParallelScratch>();
        if (!c.parallel_pool) c.parallel_pool = std::make_unique<ParallelPool>();
        CapContext::ParallelScratch& S = *c.parallel_scratch;
        if (S.ctxs.size() < T) {
            S.ctxs.resize(size_t(T));
            S.calls.resize(size_t(T));
            S.ret.resize(size_t(T));
        }
        S.csr = _mm_getcsr();
        for (uint64_t k = 0; k < T; ++k) {
            std::memcpy(static_cast<void*>(&S.ctxs[size_t(k)]), c.ctx, sizeof(abi::KernelCtxExt));
            S.ctxs[size_t(k)].base.cap_ctx = nullptr;
            S.calls[size_t(k)] = WorkerCall{W.entry, parallel_bound(count, k, T), parallel_bound(count, k + 1, T), in, out, a[5],
                                            uint64_t(reinterpret_cast<uintptr_t>(&S.ctxs[size_t(k)]))};
            S.ret[size_t(k)] = 0;
        }
        const ParallelPool::Job job = [](void* arg, uint64_t k) {
            CapContext::ParallelScratch& J = *static_cast<CapContext::ParallelScratch*>(arg);
            _mm_setcsr(J.csr);
            J.ret[size_t(k)] = enter_worker(J.calls[size_t(k)]);
        };
        if (!c.parallel_pool->run(T, job, &S)) return fail(c, "cap.parallel_spawn");
        if (c.watchdog != nullptr && c.watchdog->tripped()) return fail(c, "cap.watchdog_tripped");
        uint64_t sum = 0;
        for (uint64_t k = 0; k < T; ++k) sum += S.ret[size_t(k)];
        return sum;
    } catch (...) {
        return fail(c, "cap.parallel_spawn");
    }
}

inline uint64_t dispatch44(CapContext& c, uint32_t op_id, const std::array<uint64_t, abi::kCapArgsMax>& a) noexcept {
    if (op_id == kOpParallelFor) return parallel_for(c, a);
    const CapPolicy& P = *c.policy;
    auto ptr = [](uint64_t v) { return reinterpret_cast<uint8_t*>(uintptr_t(v)); };
    auto bytes_ok = [&](uint64_t len) {
        if (len > P.max_io_bytes || c.telemetry.io_bytes > P.max_io_bytes - len) {
            if (c.watchdog) c.watchdog->trip_quota();
            return false;
        }
        return true;
    };
    auto tripped = [&] { return c.watchdog != nullptr && c.watchdog->tripped(); };
    try {
        auto res = [&]() -> CapResources& {
            if (!c.res) c.res = std::make_unique<CapResources>();
            return *c.res;
        };
        // a sandboxed path (1..4096 bytes, inside one region)
        auto path_arg = [&](uint64_t p, uint64_t n) -> std::expected<std::filesystem::path, const char*> {
            if (!in_bounds(c, p, n, false)) return std::unexpected("cap.buffer_bounds");
            if (n == 0 || n > 4096) return std::unexpected("cap.sandbox_denied");
            auto r = resolve_sandbox_path(P.fs_sandbox_root, std::string_view(reinterpret_cast<const char*>(ptr(p)), size_t(n)));
            if (!r) return std::unexpected("cap.sandbox_denied");
            return *r;
        };
        auto file = [&](uint64_t h) -> CapResources::File* {
            if (h < 1 || h > kCapHandleSlots || !c.res) return nullptr;
            CapResources::File& f = c.res->files[size_t(h - 1)];
            return f.h == CapResources::kNoFile ? nullptr : &f;
        };
        auto arena = [&](uint64_t h) -> CapResources::Arena* {
            if (h < 1 || h > kCapHandleSlots || !c.res) return nullptr;
            CapResources::Arena& r = c.res->arenas[size_t(h - 1)];
            return r.base ? &r : nullptr;
        };
        auto sock = [&](uint64_t h, uint8_t kind) -> CapResources::Sock* {  // kind 0: any
            if (h < 1 || h > kCapHandleSlots || !c.res) return nullptr;
            CapResources::Sock& k = c.res->socks[size_t(h - 1)];
            return k.kind != 0 && (kind == 0 || k.kind == kind) ? &k : nullptr;
        };
        auto addr_ok = [&](uint64_t ip, uint64_t port) { return ip <= 0xFFFFFFFFu && port <= 65535 && (!P.net_loopback_only || ip == kIpLoopback); };
        auto sockaddr_of = [](uint64_t ip, uint64_t port) {
            sockaddr_in sa{};
            sa.sin_family = AF_INET;
            sa.sin_port = htons(uint16_t(port));
            sa.sin_addr.s_addr = htonl(uint32_t(ip));
            return sa;
        };
        // poll one socket for `events` for at most timeout_ms (watchdog-interruptible in <= 5 ms slices): 1 ready, 0 timeout,
        // -1 error, -2 the watchdog tripped (Phase 4.4.5: reported as cap.watchdog_tripped, wait_fail)
        auto wait_sock = [&](CapResources::OsSock s, short events, uint64_t timeout_ms) -> int {
            const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::min(timeout_ms, kNetTimeoutMaxMs));
            for (;;) {
                if (tripped()) return -2;
                const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now()).count();
                const int slice = int(std::clamp<int64_t>(left, 0, 5));
#ifdef _WIN32
                WSAPOLLFD pf{s, events, 0};
                const int r = WSAPoll(&pf, 1, slice);
#else
                pollfd pf{s, events, 0};
                const int r = ::poll(&pf, 1, slice);
                if (r < 0 && errno == EINTR) continue;
#endif
                if (r < 0) return -1;
                if (r > 0) return 1;
                if (left <= 0) return 0;
            }
        };
        auto wait_fail = [&](int w) { return fail(c, w == -2 ? "cap.watchdog_tripped" : "cap.io_error"); };
        // Phase 4.4.5: a socket switched to non-blocking around one accept / send, so the call never blocks past its wait
        auto set_nonblocking = [](CapResources::OsSock s, bool on) {
#ifdef _WIN32
            u_long nb = on ? 1 : 0;
            ioctlsocket(s, FIONBIO, &nb);
#else
            const int fl = ::fcntl(s, F_GETFL, 0);
            if (fl >= 0) ::fcntl(s, F_SETFL, on ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK));
#endif
        };
        auto new_sock = [&](int type) -> CapResources::OsSock {
#ifdef _WIN32
            if (!wsa_ready()) return CapResources::kNoSock;
            return ::socket(AF_INET, type, type == SOCK_STREAM ? IPPROTO_TCP : IPPROTO_UDP);
#else
            return ::socket(AF_INET, type | SOCK_CLOEXEC, 0);
#endif
        };
        auto put_sock = [&](CapResources::OsSock s, uint8_t kind) -> uint64_t {
            CapResources& R = res();
            for (size_t i = 0; i < kCapHandleSlots; ++i) {
                if (R.socks[i].kind == 0) {
                    R.socks[i] = CapResources::Sock{s, kind};
                    return i + 1;
                }
            }
            CapResources::close_sock(s);
            return 0;
        };
        switch (op_id) {
            case kOpStderrWrite: {  // (buf, len) -> len (fd 2)
                if (!in_bounds(c, a[0], a[1], false)) return fail(c, "cap.buffer_bounds");
                if (!bytes_ok(a[1])) return fail(c, "cap.quota_exceeded");
                if (a[1] != 0) {
                    if (P.capture_stdio) {
                        c.telemetry.stderr_captured.append(reinterpret_cast<const char*>(ptr(a[0])), size_t(a[1]));
                    } else {
                        const size_t w = std::fwrite(ptr(a[0]), 1, size_t(a[1]), stderr);
                        std::fflush(stderr);
                        if (w != a[1]) return fail(c, "cap.io_error");
                    }
                }
                c.telemetry.io_bytes += a[1];
                return a[1];
            }
            case kOpEnvGet: {  // (name, name_len, out, out_cap) -> value length
                if (!in_bounds(c, a[0], a[1], false) || !in_bounds(c, a[2], a[3], true)) return fail(c, "cap.buffer_bounds");
                if (a[1] == 0 || a[1] > 4096) return fail(c, "cap.env_missing");  // Phase 4.4.5: before any allocation
                const std::string name(reinterpret_cast<const char*>(ptr(a[0])), size_t(a[1]));
                if (name.empty() || name.size() > 4096 || name.find('\0') != std::string::npos || name.find('=') != std::string::npos) {
                    return fail(c, "cap.env_missing");
                }
                std::optional<std::string> v;
                if (const auto it = P.env_overrides.find(name); it != P.env_overrides.end()) {
                    v = it->second;
                } else if (std::find(P.env_allowlist.begin(), P.env_allowlist.end(), name) != P.env_allowlist.end()) {
#ifdef _WIN32
                    char* buf = nullptr;
                    size_t len = 0;
                    if (_dupenv_s(&buf, &len, name.c_str()) == 0 && buf != nullptr) {
                        v = std::string(buf);
                        std::free(buf);
                    }
#else
                    if (const char* e = std::getenv(name.c_str())) v = std::string(e);
#endif
                } else {
                    return fail(c, "cap.env_missing");
                }
                if (!v) return fail(c, "cap.env_missing");
                if (v->size() > a[3]) return fail(c, "cap.buffer_bounds");
                if (!bytes_ok(v->size())) return fail(c, "cap.quota_exceeded");
                if (!v->empty()) std::memcpy(ptr(a[2]), v->data(), v->size());
                c.telemetry.io_bytes += v->size();
                return v->size();
            }
            case kOpSleepNs: {  // (ns) -> 0; at most 60 s, watchdog-interruptible in 5 ms slices
                const auto until = std::chrono::steady_clock::now() + std::chrono::nanoseconds(int64_t(std::min(a[0], kSleepMaxNs)));
                for (;;) {
                    if (tripped()) return fail(c, "cap.watchdog_tripped");
                    const auto now = std::chrono::steady_clock::now();
                    if (now >= until) return 0;
                    const std::chrono::steady_clock::duration left = until - now, slice = std::chrono::milliseconds(5);
                    std::this_thread::sleep_for(std::min(left, slice));
                }
            }
            case kOpFsOpen: {  // (path, path_len, flags) -> fd 1..64
                const uint64_t fl = a[2];
                if (!in_bounds(c, a[0], a[1], false)) return fail(c, "cap.buffer_bounds");
                if (!fs_open_flags_ok(fl)) return fail(c, "cap.bad_flags");
                if (((fl & kFsOpenRead) && !(c.effective_caps & kCapFsRead)) || ((fl & ~kFsOpenRead) && !(c.effective_caps & kCapFsWrite))) {
                    return fail(c, "cap.permission_denied");
                }
                auto path = path_arg(a[0], a[1]);
                if (!path) return fail(c, path.error());
                CapResources& R = res();
                size_t slot = kCapHandleSlots;
                for (size_t i = 0; i < kCapHandleSlots && slot == kCapHandleSlots; ++i) {
                    if (R.files[i].h == CapResources::kNoFile) slot = i;
                }
                if (slot == kCapHandleSlots) return fail(c, "cap.handles_exhausted");
                const bool wr = (fl & kFsOpenWrite) != 0, rd = (fl & kFsOpenRead) != 0;
                const bool create = (fl & kFsOpenCreate) != 0, trunc = (fl & kFsOpenTrunc) != 0;
#ifdef _WIN32
                const DWORD access = (rd ? GENERIC_READ : 0u) | (wr ? GENERIC_WRITE : 0u);
                const DWORD disp = create ? (trunc ? CREATE_ALWAYS : OPEN_ALWAYS) : (trunc ? TRUNCATE_EXISTING : OPEN_EXISTING);
                const HANDLE h = CreateFileW(path->c_str(), access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, disp,
                                             FILE_ATTRIBUTE_NORMAL, nullptr);
                if (h == INVALID_HANDLE_VALUE) return fail(c, "cap.io_error");
                if (GetFileType(h) != FILE_TYPE_DISK) {
                    CloseHandle(h);
                    return fail(c, "cap.io_error");
                }
#else
                const int mode = (rd && wr) ? O_RDWR : wr ? O_WRONLY : O_RDONLY;
                const int h = ::open(path->c_str(), mode | O_CLOEXEC | (create ? O_CREAT : 0) | (trunc ? O_TRUNC : 0) |
                                                        ((fl & kFsOpenAppend) ? O_APPEND : 0),
                                     0644);
                if (h < 0) return fail(c, "cap.io_error");
                struct stat sb {};
                if (::fstat(h, &sb) != 0 || !S_ISREG(sb.st_mode)) {
                    ::close(h);
                    return fail(c, "cap.io_error");
                }
#endif
                R.files[slot] = CapResources::File{h, fl};
                return slot + 1;
            }
            case kOpFsFdRead: {  // (fd, out, out_cap) -> bytes read (0: end of file)
                if (!in_bounds(c, a[1], a[2], true)) return fail(c, "cap.buffer_bounds");
                CapResources::File* f = file(a[0]);
                if (!f || !(f->flags & kFsOpenRead)) return fail(c, "cap.bad_handle");
                if (!bytes_ok(a[2])) return fail(c, "cap.quota_exceeded");
                uint64_t n = 0;
                if (a[2] != 0) {
#ifdef _WIN32
                    DWORD got = 0;
                    if (!ReadFile(f->h, ptr(a[1]), DWORD(std::min<uint64_t>(a[2], 1u << 30)), &got, nullptr)) return fail(c, "cap.io_error");
                    n = got;
#else
                    ssize_t r;
                    do r = ::read(f->h, ptr(a[1]), size_t(std::min<uint64_t>(a[2], 1u << 30)));
                    while (r < 0 && errno == EINTR);
                    if (r < 0) return fail(c, "cap.io_error");
                    n = uint64_t(r);
#endif
                }
                c.telemetry.io_bytes += n;
                return n;
            }
            case kOpFsFdWrite: {  // (fd, buf, len) -> len
                if (!in_bounds(c, a[1], a[2], false)) return fail(c, "cap.buffer_bounds");
                CapResources::File* f = file(a[0]);
                if (!f || !(f->flags & kFsOpenWrite)) return fail(c, "cap.bad_handle");
                if (!bytes_ok(a[2])) return fail(c, "cap.quota_exceeded");
                uint64_t done = 0;
#ifdef _WIN32
                if (f->flags & kFsOpenAppend) {
                    LARGE_INTEGER z{};
                    if (!SetFilePointerEx(f->h, z, nullptr, FILE_END)) return fail(c, "cap.io_error");
                }
#endif
                while (done < a[2]) {
                    const uint64_t chunk = std::min<uint64_t>(a[2] - done, 1u << 30);
#ifdef _WIN32
                    DWORD put = 0;
                    if (!WriteFile(f->h, ptr(a[1]) + done, DWORD(chunk), &put, nullptr) || put == 0) return fail(c, "cap.io_error");
                    done += put;
#else
                    const ssize_t r = ::write(f->h, ptr(a[1]) + done, size_t(chunk));
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) return fail(c, "cap.io_error");
                    done += uint64_t(r);
#endif
                }
                c.telemetry.io_bytes += a[2];
                return a[2];
            }
            case kOpFsSeek: {  // (fd, offset_i64, whence 0 SET / 1 CUR / 2 END) -> new absolute offset
                CapResources::File* f = file(a[0]);
                if (!f) return fail(c, "cap.bad_handle");
                if (a[2] > 2) return fail(c, "cap.bad_whence");
#ifdef _WIN32
                LARGE_INTEGER cur{}, off{}, end{};
                if (!SetFilePointerEx(f->h, off, &cur, FILE_CURRENT) || !GetFileSizeEx(f->h, &end)) return fail(c, "cap.io_error");
                const int64_t base = a[2] == 0 ? 0 : a[2] == 1 ? int64_t(cur.QuadPart) : int64_t(end.QuadPart);
#else
                const off_t cur = ::lseek(f->h, 0, SEEK_CUR);
                struct stat sb {};
                if (cur < 0 || ::fstat(f->h, &sb) != 0) return fail(c, "cap.io_error");
                const int64_t base = a[2] == 0 ? 0 : a[2] == 1 ? int64_t(cur) : int64_t(sb.st_size);
#endif
                const int64_t d = int64_t(a[1]);
                if ((d > 0 && base > INT64_MAX - d) || base + d < 0) return fail(c, "cap.bad_seek");
                const int64_t to = base + d;
#ifdef _WIN32
                off.QuadPart = to;
                if (!SetFilePointerEx(f->h, off, nullptr, FILE_BEGIN)) return fail(c, "cap.io_error");
#else
                if (::lseek(f->h, off_t(to), SEEK_SET) < 0) return fail(c, "cap.io_error");
#endif
                return uint64_t(to);
            }
            case kOpFsClose: {  // (fd) -> 0
                CapResources::File* f = file(a[0]);
                if (!f) return fail(c, "cap.bad_handle");
                CapResources::close_file(f->h);
                f->h = CapResources::kNoFile;
                f->flags = 0;
                return 0;
            }
            case kOpFsStat: {  // (path, path_len, meta: u64[4]) -> 0; meta = [size, kind 0 file / 1 dir / 2 other, mtime_ns, mode]
                if (!in_bounds(c, a[2], 32, true)) return fail(c, "cap.buffer_bounds");
                auto path = path_arg(a[0], a[1]);
                if (!path) return fail(c, path.error());
                std::error_code ec;
                const auto st = std::filesystem::status(*path, ec);
                if (ec || !std::filesystem::exists(st)) return fail(c, "cap.io_error");
                const bool reg = std::filesystem::is_regular_file(st), dir = std::filesystem::is_directory(st);
                const uint64_t size = reg ? uint64_t(std::filesystem::file_size(*path, ec)) : 0;
                if (ec) return fail(c, "cap.io_error");
                const auto ft = std::filesystem::last_write_time(*path, ec);
                if (ec) return fail(c, "cap.io_error");
                const auto sys = std::chrono::clock_cast<std::chrono::system_clock>(ft);
                const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(sys.time_since_epoch()).count();
                const uint64_t meta[4] = {size, reg ? 0u : dir ? 1u : 2u, uint64_t(std::max<int64_t>(ns, 0)), uint64_t(st.permissions()) & 07777u};
                std::memcpy(ptr(a[2]), meta, 32);
                return 0;
            }
            case kOpFsMkdir:
            case kOpFsRemove: {  // (path, path_len) -> 0
                auto path = path_arg(a[0], a[1]);
                if (!path) return fail(c, path.error());
                std::error_code ec;
                const bool ok = op_id == kOpFsMkdir ? std::filesystem::create_directory(*path, ec) : std::filesystem::remove(*path, ec);
                if (ec || !ok) return fail(c, "cap.io_error");
                return 0;
            }
            case kOpFsReaddir: {  // (path, path_len, out, out_cap) -> bytes; every name + '\n', byte-wise sorted, no . / ..
                if (!in_bounds(c, a[2], a[3], true)) return fail(c, "cap.buffer_bounds");
                // Phase 4.4.5: "." lists the sandbox root itself (every other path must name something inside it)
                std::expected<std::filesystem::path, const char*> path = std::unexpected("cap.sandbox_denied");
                if (in_bounds(c, a[0], a[1], false) && a[1] == 1 && *ptr(a[0]) == '.') {
                    std::error_code rc;
                    const std::filesystem::path root = P.fs_sandbox_root.empty() ? std::filesystem::path() : std::filesystem::canonical(P.fs_sandbox_root, rc);
                    if (root.empty() || rc || !std::filesystem::is_directory(root, rc) || rc) return fail(c, "cap.sandbox_denied");
                    path = root;
                } else {
                    path = path_arg(a[0], a[1]);
                }
                if (!path) return fail(c, path.error());
                std::error_code ec;
                std::vector<std::string> names;
                for (auto it = std::filesystem::directory_iterator(*path, ec); !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
                    const std::u8string u = it->path().filename().u8string();
                    names.emplace_back(reinterpret_cast<const char*>(u.data()), u.size());
                }
                if (ec) return fail(c, "cap.io_error");
                std::sort(names.begin(), names.end());
                std::string out;
                for (const std::string& n : names) out += n + '\n';
                if (out.size() > a[3]) return fail(c, "cap.buffer_bounds");
                if (!bytes_ok(out.size())) return fail(c, "cap.quota_exceeded");
                if (!out.empty()) std::memcpy(ptr(a[2]), out.data(), out.size());
                c.telemetry.io_bytes += out.size();
                return out.size();
            }
            // ---- handle-based dynamic arenas --------------------------------------------------------------------------
            case kOpArenaCreate: {  // (init_bytes, max_bytes) -> handle 1..64
                const uint64_t init = a[0], max = a[1];
                if (init == 0 || init > max || max > kArenaMaxBytes) return fail(c, "cap.alloc_args");
                CapResources& R = res();
                if (init > P.max_alloc_bytes || R.alloc_bytes > P.max_alloc_bytes - init) return fail(c, "cap.quota_exceeded");
                size_t slot = kCapHandleSlots;
                for (size_t i = 0; i < kCapHandleSlots && slot == kCapHandleSlots; ++i) {
                    if (!R.arenas[i].base) slot = i;
                }
                if (slot == kCapHandleSlots) return fail(c, "cap.handles_exhausted");
                const uint64_t reserve = ((max + 4095) & ~uint64_t(4095)) + 4096;  // + one inaccessible guard page
                const uint64_t commit = (init + 4095) & ~uint64_t(4095);
#ifdef _WIN32
                auto* base = static_cast<uint8_t*>(VirtualAlloc(nullptr, size_t(reserve), MEM_RESERVE, PAGE_NOACCESS));
                if (!base) return fail(c, "cap.out_of_memory");
                if (!VirtualAlloc(base, size_t(commit), MEM_COMMIT, PAGE_READWRITE)) {
                    VirtualFree(base, 0, MEM_RELEASE);
                    return fail(c, "cap.out_of_memory");
                }
#else
                void* m = ::mmap(nullptr, size_t(reserve), PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
                if (m == MAP_FAILED) return fail(c, "cap.out_of_memory");
                auto* base = static_cast<uint8_t*>(m);
                if (::mprotect(base, size_t(commit), PROT_READ | PROT_WRITE) != 0) {
                    ::munmap(base, size_t(reserve));
                    return fail(c, "cap.out_of_memory");
                }
#endif
                R.arenas[slot] = CapResources::Arena{base, init, max, commit, reserve};
                R.alloc_bytes += init;
                return slot + 1;
            }
            case kOpArenaGrow: {  // (handle, new_bytes) -> current bytes (monotone, zero-filled)
                CapResources::Arena* r = arena(a[0]);
                if (!r) return fail(c, "cap.bad_handle");
                if (a[1] <= r->cur) return r->cur;
                if (a[1] > r->max) return fail(c, "cap.alloc_args");
                const uint64_t more = a[1] - r->cur;
                if (more > P.max_alloc_bytes || c.res->alloc_bytes > P.max_alloc_bytes - more) return fail(c, "cap.quota_exceeded");
                const uint64_t commit = (a[1] + 4095) & ~uint64_t(4095);
                if (commit > r->committed) {
#ifdef _WIN32
                    if (!VirtualAlloc(r->base + r->committed, size_t(commit - r->committed), MEM_COMMIT, PAGE_READWRITE)) {
                        return fail(c, "cap.out_of_memory");
                    }
#else
                    if (::mprotect(r->base + r->committed, size_t(commit - r->committed), PROT_READ | PROT_WRITE) != 0) {
                        return fail(c, "cap.out_of_memory");
                    }
#endif
                    r->committed = commit;
                }
                c.res->alloc_bytes += more;
                r->cur = a[1];
                return r->cur;
            }
            case kOpArenaLen: {
                CapResources::Arena* r = arena(a[0]);
                return r ? r->cur : fail(c, "cap.bad_handle");
            }
            case kOpArenaRead:
            case kOpArenaWrite: {  // (handle, byte_off, buf, len) -> len; [off, off + len) inside the arena's current bytes
                const bool rd = op_id == kOpArenaRead;
                if (!in_bounds(c, a[2], a[3], rd)) return fail(c, "cap.buffer_bounds");
                CapResources::Arena* r = arena(a[0]);
                if (!r) return fail(c, "cap.bad_handle");
                if (a[1] > r->cur || a[3] > r->cur - a[1]) return fail(c, "cap.arena_bounds");
                if (a[3] != 0) {
                    if (rd) std::memcpy(ptr(a[2]), r->base + a[1], size_t(a[3]));
                    else std::memcpy(r->base + a[1], ptr(a[2]), size_t(a[3]));
                }
                return a[3];
            }
            case kOpArenaFree: {
                CapResources::Arena* r = arena(a[0]);
                if (!r) return fail(c, "cap.bad_handle");
                c.res->alloc_bytes -= r->cur;
                CapResources::free_arena(*r);
                return 0;
            }
            // ---- sockets -------------------------------------------------------------------------------------------------
            case kOpNetTcpListen:
            case kOpNetUdpBind: {  // (ip_u32, port) -> handle
                if (!addr_ok(a[0], a[1])) return fail(c, "cap.sandbox_denied");
                const bool tcp = op_id == kOpNetTcpListen;
                const CapResources::OsSock s = new_sock(tcp ? SOCK_STREAM : SOCK_DGRAM);
                if (s == CapResources::kNoSock) return fail(c, "cap.io_error");
#ifndef _WIN32
                const int one = 1;
                if (tcp) ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#endif
                const sockaddr_in sa = sockaddr_of(a[0], a[1]);
                if (::bind(s, reinterpret_cast<const sockaddr*>(&sa), sizeof(sa)) != 0 || (tcp && ::listen(s, 64) != 0)) {
                    CapResources::close_sock(s);
                    return fail(c, "cap.io_error");
                }
                const uint64_t h = put_sock(s, tcp ? 1 : 3);
                return h ? h : fail(c, "cap.handles_exhausted");
            }
            case kOpNetLocalPort: {
                CapResources::Sock* k = sock(a[0], 0);
                if (!k) return fail(c, "cap.bad_handle");
                sockaddr_in sa{};
                SockLen n = sizeof(sa);
                if (::getsockname(k->s, reinterpret_cast<sockaddr*>(&sa), &n) != 0) return fail(c, "cap.io_error");
                return ntohs(sa.sin_port);
            }
            case kOpNetTcpAccept: {  // (listen, timeout_ms) -> handle | 0 on timeout
                CapResources::Sock* k = sock(a[0], 1);
                if (!k) return fail(c, "cap.bad_handle");
                // Phase 4.4.5: a non-blocking accept after the watchdog-monitored wait (a connection reset between poll and
                // accept waits again instead of blocking); EINTR / EAGAIN retry while the timeout lasts
                const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::min(a[1], kNetTimeoutMaxMs));
                CapResources::OsSock s = CapResources::kNoSock;
                for (;;) {
                    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now()).count();
                    const int w = wait_sock(k->s, POLLIN, uint64_t(std::max<int64_t>(left, 0)));
                    if (w < 0) return wait_fail(w);
                    if (w == 0) return 0;
                    set_nonblocking(k->s, true);
                    s = ::accept(k->s, nullptr, nullptr);
#ifdef _WIN32
                    const bool again = s == CapResources::kNoSock && (WSAGetLastError() == WSAEWOULDBLOCK || WSAGetLastError() == WSAECONNRESET);
#else
                    const bool again = s == CapResources::kNoSock && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK || errno == ECONNABORTED);
#endif
                    set_nonblocking(k->s, false);
                    if (s != CapResources::kNoSock) break;
                    if (!again) return fail(c, "cap.io_error");
                    if (left <= 0) return 0;
                }
                set_nonblocking(s, false);  // Windows: an accepted socket inherits the listener's non-blocking mode
                const uint64_t h = put_sock(s, 2);
                return h ? h : fail(c, "cap.handles_exhausted");
            }
            case kOpNetTcpConnect: {  // (ip_u32, port, timeout_ms) -> handle
                if (!addr_ok(a[0], a[1]) || a[1] == 0) return fail(c, "cap.sandbox_denied");
                const CapResources::OsSock s = new_sock(SOCK_STREAM);
                if (s == CapResources::kNoSock) return fail(c, "cap.io_error");
                const sockaddr_in sa = sockaddr_of(a[0], a[1]);
#ifdef _WIN32
                u_long nb = 1;
                ioctlsocket(s, FIONBIO, &nb);
                const int cr = ::connect(s, reinterpret_cast<const sockaddr*>(&sa), sizeof(sa));
                const bool pending = cr != 0 && WSAGetLastError() == WSAEWOULDBLOCK;
#else
                const int fl = ::fcntl(s, F_GETFL, 0);
                ::fcntl(s, F_SETFL, fl | O_NONBLOCK);
                const int cr = ::connect(s, reinterpret_cast<const sockaddr*>(&sa), sizeof(sa));
                const bool pending = cr != 0 && errno == EINPROGRESS;
#endif
                if (cr != 0 && !pending) {
                    CapResources::close_sock(s);
                    return fail(c, "cap.io_error");
                }
                if (pending) {
                    int err = 0;
                    SockLen n = sizeof(err);
                    const int w = wait_sock(s, POLLOUT, a[2]);
                    if (w != 1 || ::getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&err), &n) != 0 || err != 0) {
                        CapResources::close_sock(s);
                        return wait_fail(w == -2 ? -2 : -1);
                    }
                }
#ifdef _WIN32
                nb = 0;
                ioctlsocket(s, FIONBIO, &nb);
#else
                ::fcntl(s, F_SETFL, fl);
#endif
                const uint64_t h = put_sock(s, 2);
                return h ? h : fail(c, "cap.handles_exhausted");
            }
            case kOpNetSend: {  // (sock, buf, len) -> len
                if (!in_bounds(c, a[1], a[2], false)) return fail(c, "cap.buffer_bounds");
                CapResources::Sock* k = sock(a[0], 2);
                if (!k) return fail(c, "cap.bad_handle");
                if (!bytes_ok(a[2])) return fail(c, "cap.quota_exceeded");
                // Phase 4.4.5: each chunk waits (watchdog-monitored, at most 60 s) for buffer space, then a non-blocking
                // send; a short write continues, EINTR / EAGAIN wait again
                uint64_t done = 0;
                while (done < a[2]) {
                    const int w = wait_sock(k->s, POLLOUT, kNetTimeoutMaxMs);
                    if (w < 0) return wait_fail(w);
                    if (w == 0) return fail(c, "cap.io_error");
                    const int chunk = int(std::min<uint64_t>(a[2] - done, 1u << 20));
#ifdef _WIN32
                    set_nonblocking(k->s, true);
                    const int r = ::send(k->s, reinterpret_cast<const char*>(ptr(a[1]) + done), chunk, 0);
                    const bool again = r < 0 && WSAGetLastError() == WSAEWOULDBLOCK;
                    set_nonblocking(k->s, false);
#else
                    const ssize_t r = ::send(k->s, ptr(a[1]) + done, size_t(chunk), MSG_NOSIGNAL | MSG_DONTWAIT);
                    const bool again = r < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK);
#endif
                    if (again) continue;
                    if (r <= 0) return fail(c, "cap.io_error");
                    done += uint64_t(r);
                }
                c.telemetry.io_bytes += a[2];
                return a[2];
            }
            case kOpNetRecv: {  // (sock, out, out_cap, timeout_ms) -> bytes | 0 EOF | UINT64_MAX - 1 timeout
                if (!in_bounds(c, a[1], a[2], true)) return fail(c, "cap.buffer_bounds");
                CapResources::Sock* k = sock(a[0], 2);
                if (!k) return fail(c, "cap.bad_handle");
                if (!bytes_ok(a[2])) return fail(c, "cap.quota_exceeded");
                if (a[2] == 0) return 0;
                const int w = wait_sock(k->s, POLLIN, a[3]);
                if (w < 0) return wait_fail(w);
                if (w == 0) return kNetTimeout;
                const int cap = int(std::min<uint64_t>(a[2], 1u << 20));
#ifdef _WIN32
                const int r = ::recv(k->s, reinterpret_cast<char*>(ptr(a[1])), cap, 0);
#else
                ssize_t r;
                do r = ::recv(k->s, ptr(a[1]), size_t(cap), 0);
                while (r < 0 && errno == EINTR);
#endif
                if (r < 0) return fail(c, "cap.io_error");
                c.telemetry.io_bytes += uint64_t(r);
                return uint64_t(r);
            }
            case kOpNetClose: {
                CapResources::Sock* k = sock(a[0], 0);
                if (!k) return fail(c, "cap.bad_handle");
                CapResources::close_sock(k->s);
                *k = CapResources::Sock{};
                return 0;
            }
            case kOpNetUdpSendTo: {  // (sock, ip_u32, port, buf, len) -> len
                if (!in_bounds(c, a[3], a[4], false)) return fail(c, "cap.buffer_bounds");
                CapResources::Sock* k = sock(a[0], 3);
                if (!k) return fail(c, "cap.bad_handle");
                if (!addr_ok(a[1], a[2]) || a[2] == 0) return fail(c, "cap.sandbox_denied");
                if (a[4] > 65507) return fail(c, "cap.io_error");
                if (!bytes_ok(a[4])) return fail(c, "cap.quota_exceeded");
                const sockaddr_in sa = sockaddr_of(a[1], a[2]);
#ifdef _WIN32
                const int r = ::sendto(k->s, reinterpret_cast<const char*>(ptr(a[3])), int(a[4]), 0, reinterpret_cast<const sockaddr*>(&sa), sizeof(sa));
#else
                const ssize_t r = ::sendto(k->s, ptr(a[3]), size_t(a[4]), 0, reinterpret_cast<const sockaddr*>(&sa), sizeof(sa));
#endif
                if (r < 0 || uint64_t(r) != a[4]) return fail(c, "cap.io_error");
                c.telemetry.io_bytes += a[4];
                return a[4];
            }
            case kOpNetUdpRecvFrom: {  // (sock, out, out_cap, peer: u64[2], timeout_ms) -> bytes | UINT64_MAX - 1 timeout
                if (!in_bounds(c, a[1], a[2], true) || !in_bounds(c, a[3], 16, true)) return fail(c, "cap.buffer_bounds");
                CapResources::Sock* k = sock(a[0], 3);
                if (!k) return fail(c, "cap.bad_handle");
                if (!bytes_ok(a[2])) return fail(c, "cap.quota_exceeded");
                const int w = wait_sock(k->s, POLLIN, a[4]);
                if (w < 0) return wait_fail(w);
                if (w == 0) return kNetTimeout;
                sockaddr_in sa{};
                SockLen n = sizeof(sa);
                const int cap = int(std::min<uint64_t>(a[2], 65535));
#ifdef _WIN32
                const int r = ::recvfrom(k->s, reinterpret_cast<char*>(ptr(a[1])), cap, 0, reinterpret_cast<sockaddr*>(&sa), &n);
#else
                const ssize_t r = ::recvfrom(k->s, ptr(a[1]), size_t(cap), 0, reinterpret_cast<sockaddr*>(&sa), &n);
#endif
                if (r < 0) return fail(c, "cap.io_error");
                const uint64_t peer[2] = {uint64_t(ntohl(sa.sin_addr.s_addr)), uint64_t(ntohs(sa.sin_port))};
                std::memcpy(ptr(a[3]), peer, 16);
                c.telemetry.io_bytes += uint64_t(r);
                return uint64_t(r);
            }
            // ---- sealed outbound C-FFI ------------------------------------------------------------------------------------
            case kOpFfiCall: {  // (slot, a0, a1, a2, a3) -> the C function's u64 result
                if (a[0] >= kFfiSlots || P.ffi_table[size_t(a[0])].fn == nullptr) return fail(c, "cap.ffi_denied");
                const FfiSlot& f = P.ffi_table[size_t(a[0])];
                for (size_t i = 0; i < 4; ++i) {
                    const FfiArgPolicy& q = f.args[i];
                    if (q.kind == FfiArgKind::Scalar) continue;
                    if (q.len_idx >= 4 || q.len_idx == i || f.args[q.len_idx].kind != FfiArgKind::Scalar) return fail(c, "cap.ffi_denied");
                    if (!in_bounds(c, a[1 + i], a[1 + q.len_idx], q.kind == FfiArgKind::WriteBuf)) return fail(c, "cap.buffer_bounds");
                }
                // Phase 4.4.5: a zero-length buffer is checked against nothing, so its raw pointer is never forwarded
                std::array<uint64_t, 4> v{a[1], a[2], a[3], a[4]};
                for (size_t i = 0; i < 4; ++i) {
                    if (f.args[i].kind != FfiArgKind::Scalar && a[1 + f.args[i].len_idx] == 0) v[i] = 0;
                }
                return f.fn(v[0], v[1], v[2], v[3]);
            }
            default: return fail(c, "cap.permission_denied");
        }
    } catch (...) {
        return fail(c, "cap.io_error");
    }
}

}  // namespace cap_detail
}  // namespace jot

// =====================================================================================
// Entry points reached from __jot_cap_gate's sealed slot
// =====================================================================================
#ifdef _WIN32
// Win64 ABI natively: ecx = op_id, rdx = ctx, 32 B home space provided by the gate's `sub rsp, 40`.
extern "C" inline uint64_t jot_cap_dispatch(uint32_t op_id, jot::abi::KernelCtx* ctx) noexcept {
    return jot::cap_detail::dispatch(op_id, ctx);
}
#else
// Plain System V function: never compiled as ms_abi. `used` forces its emission in every translation unit
// (the asm thunk below references it by name; COMDAT keeps one copy).
extern "C" __attribute__((used)) inline uint64_t jot_cap_dispatch_impl(uint32_t op_id, jot::abi::KernelCtx* ctx) noexcept {
    return jot::cap_detail::dispatch(op_id, ctx);
}
// Win64 -> SysV entry thunk (called by `call qword ptr [rip + 6]` in __jot_cap_gate with rsp % 16 == 8):
//   ecx = op_id, rdx = ctx  ->  edi = op_id, rsi = ctx. System V treats rsi, rdi and xmm6..xmm15 as volatile,
//   Win64 as non-volatile: they are saved here (rbx, rbp, r12..r15 are callee-saved in both ABIs).
//   push rdi; push rsi (rsp % 16 == 8); sub 168 (rsp % 16 == 0: movaps slots and the SysV call are aligned).
extern "C" void jot_cap_dispatch_win64_thunk();
asm(R"(
    .pushsection .text.jot_cap_dispatch_win64_thunk,"axG",@progbits,jot_cap_dispatch_win64_thunk,comdat
    .weak jot_cap_dispatch_win64_thunk
    .type jot_cap_dispatch_win64_thunk, @function
    .p2align 4
jot_cap_dispatch_win64_thunk:
    endbr64
    push %rdi
    push %rsi
    sub $168, %rsp
    movaps %xmm6, 0(%rsp)
    movaps %xmm7, 16(%rsp)
    movaps %xmm8, 32(%rsp)
    movaps %xmm9, 48(%rsp)
    movaps %xmm10, 64(%rsp)
    movaps %xmm11, 80(%rsp)
    movaps %xmm12, 96(%rsp)
    movaps %xmm13, 112(%rsp)
    movaps %xmm14, 128(%rsp)
    movaps %xmm15, 144(%rsp)
    mov %ecx, %edi
    mov %rdx, %rsi
    call jot_cap_dispatch_impl@PLT
    movaps 0(%rsp), %xmm6
    movaps 16(%rsp), %xmm7
    movaps 32(%rsp), %xmm8
    movaps 48(%rsp), %xmm9
    movaps 64(%rsp), %xmm10
    movaps 80(%rsp), %xmm11
    movaps 96(%rsp), %xmm12
    movaps 112(%rsp), %xmm13
    movaps 128(%rsp), %xmm14
    movaps 144(%rsp), %xmm15
    add $168, %rsp
    pop %rsi
    pop %rdi
    ret
    .size jot_cap_dispatch_win64_thunk, .-jot_cap_dispatch_win64_thunk
    .popsection
)");
#endif

namespace jot {

// The trusted address the loader writes into a capability unit's sealed slot before sealing it RX.
inline uint64_t cap_dispatch_entry_addr() noexcept {
#ifdef _WIN32
    return uint64_t(reinterpret_cast<uintptr_t>(&jot_cap_dispatch));
#else
    return uint64_t(reinterpret_cast<uintptr_t>(&jot_cap_dispatch_win64_thunk));
#endif
}

}  // namespace jot
