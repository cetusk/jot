// jot_cap_io.hpp -- capability-gated host I/O runtime (PHASE_2_4_SPEC sections 1-2; namespace jot)
//
// Verified machine code never executes syscall / sysenter / int / in / out and never takes an arbitrary
// indirect branch. A capability unit (@cap.grant(stdio, fs_read, ...)) reaches the host only through:
//
//   caller (verified, 16B-aligned spill frame)        __jot_cap_gate (24 canonical bytes, final span)
//     mov [ctx + 80 + 8*i], a_i   (cap_args[0..3])      sub  rsp, 40               ; Win64 home space
//     mov rdx, ctx                                      call qword ptr [rip + 6]   ; -> sealed RO slot
//     mov ecx, <CapOpId 1..53>    (B9 imm32)            add  rsp, 40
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
//   2. op_id in 1..54 or 64..71 and required_cap_bit(op_id) in effective_caps = granted & allowed -> cap.permission_denied
//   3. io_ops < max_io_ops (else the watchdog, if any, trips QuotaExceeded)         -> cap.quota_exceeded
//   4. every (ptr, len) lies inside ONE live region argument; output buffers inside a writable one. Phase 4.6R: for a unit
//      that uses local.buf also inside the verified frames on the stack, [stack_lo, stack_hi): from the rsp of the function
//      that called the gate up to, not including, the unit's own return address     -> cap.buffer_bounds
//      Phase 4.7A: a buffer slice (ptr, off, len) of the *_at operations: [ptr, ptr + off + len) lies inside one region
//   5. io_bytes + len <= max_io_bytes before the transfer                           -> cap.quota_exceeded
//   6. fs paths: SandboxFs (jot_cap_fs.hpp): no absolute / drive / UNC / '..' / NUL / device names, walked component by
//      component from the open root, no symbolic links or reparse points; data operations open regular files only
//                                                                                    -> cap.sandbox_denied
// Every failure returns UINT64_MAX and records the code in CapTelemetry::last_error. Nothing throws
// across the JIT frames (the dispatcher is noexcept and catches internally).
//
// The capability vocabulary itself (CapBit, kIoCapsMask, CapOpId, required_cap_bit) is pure data shared
// with the Minimal TCB, so it is defined next to the KernelCtx layout in jot_ir.hpp and used here.
#pragma once

#include "jot_ir.hpp"
#include "jot_io_ring.hpp"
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
#include <intrin.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#include <dlfcn.h>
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
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include "jot_cap_fs.hpp"  // after winsock2.h
#include "jot_cap_sys.hpp"
#include "jot_cap_proc.hpp"
#include "jot_cap_native.hpp"
#include "jot_cap_gpu.hpp"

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
static_assert(kCapRandom == 2048u && kCapTty == 4096u, "PHASE_4_7_SPEC section A1 capability bit assignment");
static_assert(kCapProc == 65536u && kCapExec == 131072u && kCapWin == 262144u && kCapMmap == 524288u && kCapGpu == 1048576u &&
                  kHostedCapsMask == 0x1F1FFFu,
              "PHASE_4_10C_SPEC / v0.1.2 / v0.1.4 capability bit assignment");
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
// Phase 4.6B: a writable buffer overlaps no other buffer of the call (cap.ffi_alias), every buffer has its element alignment
// (cap.ffi_align), buffer bytes count as I/O bytes, and while the function runs the thread's capability gate is closed: a
// callback that enters verified code again gets cap.reentrant from every operation.
enum class FfiArgKind : uint8_t { Scalar, ReadBuf, WriteBuf };
struct FfiArgPolicy {
    FfiArgKind kind = FfiArgKind::Scalar;
    uint8_t len_idx = 0;  // ReadBuf / WriteBuf: the index (0..3) of the Scalar argument holding the buffer's byte length
    uint32_t align = 1;   // ReadBuf / WriteBuf: alignment of the element type the function accesses (a power of two)
};
using FfiFn = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t);  // the host's native C calling convention
struct FfiSlot {
    FfiFn fn = nullptr;
    std::array<FfiArgPolicy, 4> args{};
    std::string name;
};
inline constexpr size_t kFfiSlots = 64;
inline constexpr size_t kCapHandleSlots = 64;  // slots of the fd, arena and socket tables (spec parity with standalone ExtState & CapHost)

// ---- Phase 4.7C (PHASE_4_7_SPEC section C6): deterministic capability record-and-replay (JOT-TRACE/1) ----------------------
// One gate call as the unit saw it: its sequence number, operation, u64 arguments (a pointer argument is recorded as 0: region
// addresses differ between runs), result, cap.last_error() word, the failure code string, the telemetry after it, and the bytes
// the host wrote into the unit's buffers ({argument index, bytes} of every written buffer argument, after the call).
struct CapTraceEntry {
    uint64_t seq = 0;
    uint32_t op = 0;
    std::array<uint64_t, abi::kCapArgsMax> args{};
    uint64_t ret = 0;
    uint64_t last_error_code = 0;
    std::string error{};
    uint64_t io_ops = 0, io_bytes = 0;
    std::vector<std::pair<uint8_t, std::string>> writes{};
};
// A recording (replay == false: the live dispatcher runs and every call is appended) or a replay (replay == true: no operating
// system side effect; every call returns the recorded result, error word and buffer bytes, in order). A replayed call whose
// operation or u64 arguments differ from the recording fails with cap.replay_divergence and sets `divergence`.
// Watchdog: the number of completed gate calls when the supervisor's flag was first seen set (UINT64_MAX: never) and its
// reason; the replay trips the flag with that reason at the same call (a deadline trip is therefore replayed at the granularity
// of gate calls; a quota trip happens inside a call and is exact).
struct CapTrace {
    bool replay = false;
    Digest merkle_root{};
    std::vector<std::string> cli_args{};
    std::vector<CapTraceEntry> entries{};
    uint64_t watchdog_seq = UINT64_MAX;
    uint8_t watchdog_reason = 0;
    // Phase 4.7.5: std::thread::hardware_concurrency() of the recording machine (0: no cap.parallel_for ran), the hw_threads
    // a replayed cap.parallel_for(.., threads = 0, ..) partitions by, so its worker sum is the recorded one on any machine
    uint32_t hw_threads = 0;
    size_t pos = 0;           // replay: the next entry
    std::string divergence{}; // replay: the first mismatch ("" none)
    uint64_t seq = 0;         // record: calls so far
    // Footer: what the recorded run ended with (compared bit for bit by a replay)
    uint64_t result_gpr = 0, result_xmm = 0;
    Digest stdout_sha{}, stderr_sha{};
    uint8_t watchdog_tripped = 0;
    uint8_t exit_code = 0;
};

// ---- JOT-TRACE/1 file format (little endian; every length-prefixed string is u32 length + bytes) -----------------------------
//   "JOT-TRACE/1\0"  merkle_root[32]  u32 argc { str }  u64 watchdog_seq  u8 watchdog_reason  u32 hw_threads (Phase 4.7.5)
//   u64 count { u64 seq  u32 op  u64 args[6]  u64 ret  u64 last_error_code  str error  u64 io_ops  u64 io_bytes
//               u32 writes { u8 arg  str bytes } }
//   u64 result_gpr  u64 result_xmm  stdout_sha[32]  stderr_sha[32]  u8 watchdog_tripped  u8 exit_code
//   sha256[32] of every byte before it
inline constexpr std::string_view kCapTraceMagic{"JOT-TRACE/1\0", 12};
inline std::string cap_trace_serialize(const CapTrace& t) {
    std::string o(kCapTraceMagic);
    auto u8 = [&](uint8_t v) { o.push_back(char(v)); };
    auto u32 = [&](uint32_t v) {
        for (int i = 0; i < 4; ++i) o.push_back(char(uint8_t(v >> (8 * i))));
    };
    auto u64 = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) o.push_back(char(uint8_t(v >> (8 * i))));
    };
    auto str = [&](std::string_view v) {
        u32(uint32_t(v.size()));
        o.append(v);
    };
    auto dig = [&](const Digest& d) { o.append(reinterpret_cast<const char*>(d.data()), d.size()); };
    dig(t.merkle_root);
    u32(uint32_t(t.cli_args.size()));
    for (const std::string& a : t.cli_args) str(a);
    u64(t.watchdog_seq);
    u8(t.watchdog_reason);
    u32(t.hw_threads);
    u64(t.entries.size());
    for (const CapTraceEntry& e : t.entries) {
        u64(e.seq);
        u32(e.op);
        for (uint64_t a : e.args) u64(a);
        u64(e.ret);
        u64(e.last_error_code);
        str(e.error);
        u64(e.io_ops);
        u64(e.io_bytes);
        u32(uint32_t(e.writes.size()));
        for (const auto& [k, b] : e.writes) {
            u8(k);
            str(b);
        }
    }
    u64(t.result_gpr);
    u64(t.result_xmm);
    dig(t.stdout_sha);
    dig(t.stderr_sha);
    u8(t.watchdog_tripped);
    u8(t.exit_code);
    dig(sha256(std::string_view(o)));
    return o;
}
// Parses and checks a JOT-TRACE/1 image (magic, every length, the trailing SHA-256); the result is a replay trace.
inline std::expected<CapTrace, std::string> cap_trace_parse(std::string_view in) {
    if (in.size() < kCapTraceMagic.size() + 32 || in.substr(0, kCapTraceMagic.size()) != kCapTraceMagic) {
        return std::unexpected(std::string("not a JOT-TRACE/1 log (bad magic)"));
    }
    const std::string_view body = in.substr(0, in.size() - 32);
    const Digest want = sha256(body);
    if (std::memcmp(want.data(), in.data() + body.size(), 32) != 0) return std::unexpected(std::string("JOT-TRACE/1 checksum mismatch (corrupt or edited log)"));
    size_t p = kCapTraceMagic.size();
    bool ok = true;
    auto need = [&](size_t n) {
        ok = ok && n <= body.size() - p;
        return ok;
    };
    auto u8 = [&]() -> uint8_t { return need(1) ? uint8_t(body[p++]) : uint8_t(0); };
    auto u32 = [&]() -> uint32_t {
        uint32_t v = 0;
        if (need(4)) {
            for (int i = 0; i < 4; ++i) v |= uint32_t(uint8_t(body[p++])) << (8 * i);
        }
        return v;
    };
    auto u64 = [&]() -> uint64_t {
        uint64_t v = 0;
        if (need(8)) {
            for (int i = 0; i < 8; ++i) v |= uint64_t(uint8_t(body[p++])) << (8 * i);
        }
        return v;
    };
    auto str = [&]() -> std::string {
        const uint32_t n = u32();
        if (!need(n)) return {};
        std::string v(body.substr(p, n));
        p += n;
        return v;
    };
    auto dig = [&]() -> Digest {
        Digest d{};
        if (need(32)) {
            std::memcpy(d.data(), body.data() + p, 32);
            p += 32;
        }
        return d;
    };
    CapTrace t;
    t.replay = true;
    t.merkle_root = dig();
    const uint32_t argc = u32();
    for (uint32_t i = 0; ok && i < argc; ++i) t.cli_args.push_back(str());
    t.watchdog_seq = u64();
    t.watchdog_reason = u8();
    t.hw_threads = u32();
    const uint64_t n = u64();
    if (ok && n > body.size() / 80) ok = false;  // each entry takes at least 80 bytes
    for (uint64_t i = 0; ok && i < n; ++i) {
        CapTraceEntry e;
        e.seq = u64();
        e.op = u32();
        for (uint64_t& a : e.args) a = u64();
        e.ret = u64();
        e.last_error_code = u64();
        e.error = str();
        e.io_ops = u64();
        e.io_bytes = u64();
        const uint32_t w = u32();
        for (uint32_t k = 0; ok && k < w; ++k) {
            const uint8_t arg = u8();
            e.writes.emplace_back(arg, str());
        }
        t.entries.push_back(std::move(e));
    }
    t.result_gpr = u64();
    t.result_xmm = u64();
    t.stdout_sha = dig();
    t.stderr_sha = dig();
    t.watchdog_tripped = u8();
    t.exit_code = u8();
    if (!ok || p != body.size()) return std::unexpected(std::string("JOT-TRACE/1 log is truncated or has trailing bytes"));
    return t;
}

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
    // Phase 4.6B: the most threads one cap.parallel_for runs on (the caller included). The partition depends on the thread
    // count, so a lower limit is visible to a unit that adds something per worker. 0 counts as 1.
    uint64_t max_parallel_threads = kParallelMaxThreads;
    CapTrace* trace = nullptr;  // Phase 4.7C: record or replay every gate call (jot run --record / --replay); nullptr: neither
    // ---- v0.1.2: native window policy ----
    bool win_force_headless = false;                      // force headless/offscreen mode even when flags == 0
    std::vector<std::array<uint64_t, 4>> win_seed_events; // deterministic injected input events [type, code, x, y]
};

struct CapTelemetry {
    uint64_t io_ops = 0;
    uint64_t io_bytes = 0;
    std::string stdout_captured;
    std::string stderr_captured;  // Phase 4.4: cap.stderr_write under capture_stdio
    std::string last_error;  // the last failure code ("cap.permission_denied", ...), "" if none (sticky: jot run's exit code 6)
    // Phase 4.7C: the cap.last_error() word, (CapErrKind << 32) | os_errno of the last operation; 0 after a success
    uint64_t last_error_code = 0;
    uint64_t failures = 0;   // failed operations (the dispatcher compares it around a call)
    bool timed_out = false;  // Phase 4.10C: the operation succeeded with 0 because its timeout passed (cap.proc_io): last_error reads Timeout
    // v0.1.2: native graphics/audio telemetry
    uint64_t win_frames = 0;
    uint64_t win_last_frame_hash = 0;
    uint64_t win_audio_samples = 0;
    // v0.1.4: zero-trust GPU telemetry
    uint64_t gpu_dispatches = 0;
    uint64_t gpu_threads = 0;
    // v0.2.8 / v0.3.1: zero-libc kernel async I/O ring (Linux io_uring / Windows IOCP) + fixed-buffer zero-copy telemetry
    uint64_t io_ring_ops = 0;
    uint64_t io_ring_fixed_ops = 0;
    uint8_t io_ring_backend = 0;  // 1=LinuxIoUring, 2=Win32Iocp, 3=PreadPwriteFallback
    bool io_ring_fixed_registered = false;
};

// =====================================================================================
// CapContext: the host state of one supervised call (owned by ffi_call_wave_supervised)
// =====================================================================================
// Phase 4.4: the sealed per-call handle tables of 64 slots each. File, arena and (Phase 4.7.5) socket handles carry their
// slot's generation (cap_handle()), so a closed handle never names a later entry. Everything still open when the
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
        uint64_t gen = 1;
    };
    struct Arena {
        uint8_t* base = nullptr;  // first accessible byte: one guard page behind the start of the reservation
        uint64_t cur = 0, max = 0, committed = 0, reserved = 0;
        uint64_t gen = 1;
    };
    static uint64_t page_bytes() noexcept {
        static const uint64_t n = [] {
#ifdef _WIN32
            SYSTEM_INFO si{};
            GetSystemInfo(&si);
            return uint64_t(si.dwPageSize);
#else
            const long p = ::sysconf(_SC_PAGESIZE);
            return p > 0 ? uint64_t(p) : uint64_t(4096);
#endif
        }();
        return n;
    }
    static uint64_t round_to_pages(uint64_t n) noexcept { return (n + page_bytes() - 1) & ~(page_bytes() - 1); }
    struct Sock {
        OsSock s = kNoSock;
        uint8_t kind = 0;  // 1 TCP listener, 2 TCP stream, 3 UDP
        uint64_t gen = 1;
    };
    std::array<File, kCapHandleSlots> files{};
    std::array<Arena, kCapHandleSlots> arenas{};
    std::array<Sock, kCapHandleSlots> socks{};
    // Phase 4.10C: child processes (killed and reaped with the context) and loaded pure-unit libraries
    std::array<cap_detail::ChildProc, kProcSlots> procs{};
    std::array<cap_detail::ExecModule, kExecSlots> execs{};
    // v0.1.2: native framebuffer windows and zero-copy read-only mmaps
    std::array<cap_detail::NativeWindow, kWinSlots> wins{};
    std::array<cap_detail::MmapView, kMmapSlots> mmaps{};
    // v0.1.4 / v0.5.3 (G-1): zero-trust device buffer & pre-loaded PTX module tables
    std::array<cap_detail::GpuBuffer, kGpuBufSlots> gpu_bufs{};
    std::array<cap_detail::GpuModule, cap_detail::kGpuModSlots> gpu_mods{};
    // v0.2.8: zero-libc kernel async I/O rings (Linux io_uring / Windows IOCP)
    std::array<cap_detail::IoRingSlot, cap_detail::kIoRingSlots> io_rings{};
    // v0.4.8: dynamic native library FFI handles (@cap.grant(ffi))
    struct FfiLib {
        void* h = nullptr;
        uint64_t gen = 1;
    };
    struct FfiSym {
        FfiFn fn = nullptr;
        uint32_t lib_slot = 0;
        uint64_t lib_gen = 0;
        uint64_t gen = 1;
    };
    std::array<FfiLib, kFfiLibSlots> ffi_libs{};
    std::array<FfiSym, kFfiSymSlots> ffi_syms{};
    uint64_t gpu_bytes = 0;
    uint64_t alloc_bytes = 0;  // committed bytes (whole pages) over every live arena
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
        VirtualFree(a.base - page_bytes(), 0, MEM_RELEASE);
#else
        munmap(a.base - page_bytes(), size_t(a.reserved));
#endif
        a = Arena{.gen = a.gen + 1};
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
        for (cap_detail::ChildProc& p : procs) p.close();
        for (cap_detail::ExecModule& m : execs) m.unload();
        for (cap_detail::NativeWindow& w : wins) w.close();
        for (cap_detail::MmapView& mm : mmaps) mm.close();
        for (cap_detail::GpuBuffer& g : gpu_bufs) g.free_slot();
        for (cap_detail::GpuModule& m : gpu_mods) m.unload_slot();
        for (cap_detail::IoRingSlot& r : io_rings) r.close();
        for (FfiSym& s : ffi_syms) {
            s.fn = nullptr;
            s.lib_slot = 0;
            s.lib_gen = 0;
            ++s.gen;
        }
        for (FfiLib& l : ffi_libs) {
            if (l.h != nullptr) {
#ifdef _WIN32
                FreeLibrary(static_cast<HMODULE>(l.h));
#else
                ::dlclose(l.h);
#endif
                l.h = nullptr;
                ++l.gen;
            }
        }
        gpu_bytes = 0;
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
    // Phase 4.6R: the stack window of cap.* buffers in local.buf areas. stack_bytes: the certified worst-case stack of the unit
    // when it uses local.buf, else 0 (no window). stack_hi: the address of the unit's return address while it runs, else 0.
    // stack_lo: set by the dispatcher on every call, clamped to [stack_hi - stack_bytes, stack_hi].
    uint32_t stack_bytes = 0;
    uint64_t stack_hi = 0, stack_lo = 0;
    // Phase 4.7B: the unit's immutable @const tables (without the pool's sentinel), set by the gate for the call that runs:
    // buffers the host only reads may lie in them.
    uint64_t pool_lo = 0, pool_hi = 0;
    size_t stdin_pos = 0;
    std::unique_ptr<CapResources> res;  // Phase 4.4: created by the first fd / arena / socket operation
    // Phase 4.4B: the unit's verified parallel worker table (worker id -> entry address, region extents), set by the
    // loader from the re-verified certificate; empty: every cap.parallel_for is denied
    struct ParallelEntry {
        uint64_t entry = 0;
        uint64_t in_bytes = 0, out_bytes = 0;
    };
    std::vector<ParallelEntry> parallel{};
    // v0.5.0 (P-3): user @fn C ABI callback addresses registered for cap.ffi_callback_addr(fn_name)
    std::vector<uint64_t> ffi_callbacks{};
    // Phase 4.5: the persistent worker pool and the per-call scratch it reuses (created by the first cap.parallel_for;
    // its destructor joins every worker thread)
    struct ParallelScratch {
        std::vector<abi::KernelCtxExt> ctxs;
        std::vector<cap_detail::WorkerCall> calls;
        std::vector<uint64_t> ret;
        unsigned csr = 0;
        const SupervisoryWatchdog* watchdog = nullptr;
    };
    std::unique_ptr<ParallelScratch> parallel_scratch{};
    std::unique_ptr<ParallelPool> parallel_pool{};
    std::unique_ptr<cap_detail::TtyState> tty{};  // Phase 4.7A: its destructor restores the terminal's mode
};

namespace cap_detail {

// The (ctx, cap) pair of the supervised call running on this thread (set by ActiveScope for exactly the
// duration of the RX call). The dispatcher serves no other KernelCtx.
struct Active {
    const abi::KernelCtx* ctx = nullptr;
    CapContext* cap = nullptr;
    bool in_ffi = false;  // a cap.ffi_call of this thread is running: every capability operation is refused
};
inline Active& active() noexcept {
    thread_local Active a;
    return a;
}

class ActiveScope {
public:
    ActiveScope(const abi::KernelCtx* ctx, CapContext* cap) noexcept : prev_(active()) { active() = Active{ctx, cap, prev_.in_ffi}; }
    ~ActiveScope() { active() = prev_; }
    ActiveScope(const ActiveScope&) = delete;
    ActiveScope& operator=(const ActiveScope&) = delete;

private:
    Active prev_;
};

// Closes the thread's capability gate while a host function called through cap.ffi_call runs.
class FfiScope {
public:
    FfiScope() noexcept { active().in_ffi = true; }
    ~FfiScope() { active().in_ffi = false; }
    FfiScope(const FfiScope&) = delete;
    FfiScope& operator=(const FfiScope&) = delete;
};

// Phase 4.7.5: the thread's OS error number (what fail() reports), and setting it back after a cleanup call that may change it
inline uint32_t os_error() noexcept {
#ifdef _WIN32
    return uint32_t(GetLastError());
#else
    return uint32_t(errno);
#endif
}
inline void set_os_error(uint32_t e) noexcept {
#ifdef _WIN32
    SetLastError(DWORD(e));
#else
    errno = int(e);
#endif
}
#ifdef _WIN32
inline constexpr uint32_t kOsTimedOut = 10060;  // WSAETIMEDOUT
#else
inline constexpr uint32_t kOsTimedOut = 110;    // ETIMEDOUT
#endif

inline uint64_t fail(CapContext& c, const char* code) noexcept {
    // Phase 4.7C: the structured word. The OS error number of the thread is cleared before every operation, so a code the
    // operating system caused carries the error of the failing call; a code the runtime decided itself carries none.
#ifdef _WIN32
    const uint32_t os = uint32_t(GetLastError());
    constexpr bool win = true;
#else
    const uint32_t os = uint32_t(errno);
    constexpr bool win = false;
#endif
    const bool from_os = cap_err_kind_of(code, 0, win) == kErrIoError;
    c.telemetry.last_error_code = cap_err_pack(cap_err_kind_of(code, from_os ? os : 0, win), from_os ? os : 0);
    ++c.telemetry.failures;
    try {
        c.telemetry.last_error = code;
    } catch (...) {
    }
    return kCapFailure;
}

// [ptr, ptr + len) lies inside one live region argument (and a writable one when `write`), inside the stack window of a
// unit that uses local.buf (always writable), or, for the host's reads only, inside the unit's @const tables. len == 0 touches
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
    if (!write && c.pool_lo < c.pool_hi && ptr >= c.pool_lo && ptr + len <= c.pool_hi) return true;
    return c.stack_bytes != 0 && ptr >= c.stack_lo && ptr + len <= c.stack_hi;
}

// The stack window of one capability call: `caller_rsp` is the rsp of the verified function that called __jot_cap_gate (above
// the gate's and the dispatcher's frames and return addresses), 0 when unknown: the window is then empty.
inline void open_stack_window(CapContext& c, uint64_t caller_rsp) noexcept {
    c.stack_lo = c.stack_hi;
    if (c.stack_bytes == 0 || c.stack_hi <= c.stack_bytes || caller_rsp == 0) return;
    c.stack_lo = std::clamp(caller_rsp, c.stack_hi - c.stack_bytes, c.stack_hi);
}

inline bool regions_intact(const CapContext& c, const abi::KernelCtx& k) noexcept {
    if (k.region_count != c.region_count || c.region_count > abi::kKernelCtxMaxRegions) return false;
    for (uint32_t i = 0; i < c.region_count; ++i) {
        const auto &a = k.region_bounds[i], &b = c.regions[i];
        if (a.base != b.base || a.bytes != b.bytes || a.writable != b.writable) return false;
    }
    return true;
}

// Phase 4.7A: the slice [ptr + off, ptr + off + len) of a buffer that starts at ptr (the base pointer verified code stores). The
// whole of [ptr, ptr + off + len) must lie inside one region, so an offset can neither wrap nor step into a neighbouring
// region: exactly the off + len <= |region| the verifier proves.
inline bool slice_in_bounds(const CapContext& c, uint64_t ptr, uint64_t off, uint64_t len, bool write) noexcept {
    return off <= std::numeric_limits<uint64_t>::max() - len && in_bounds(c, ptr, off + len, write);
}

inline uint64_t monotonic_ns() noexcept {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

// One read of at most `len` bytes from an open regular file (`all`: until `len` bytes or the end of the file), and a complete
// write. `done` counts what was transferred, also when the result is false.
inline bool file_read(OsFd::Raw h, uint8_t* to, uint64_t len, bool all, uint64_t& done) noexcept {
    while (done < len) {
        const uint64_t chunk = std::min<uint64_t>(len - done, 1u << 30);
#ifdef _WIN32
        DWORD got = 0;
        if (!ReadFile(h, to + done, DWORD(chunk), &got, nullptr)) return false;
#else
        const ssize_t got = ::read(h, to + done, size_t(chunk));
        if (got < 0 && errno == EINTR) continue;
        if (got < 0) return false;
#endif
        done += uint64_t(got);
        if (got == 0 || !all) break;
    }
    return true;
}
inline bool file_write(OsFd::Raw h, const uint8_t* from, uint64_t len, uint64_t& done) noexcept {
    while (done < len) {
        const uint64_t chunk = std::min<uint64_t>(len - done, 1u << 30);
#ifdef _WIN32
        DWORD put = 0;
        if (!WriteFile(h, from + done, DWORD(chunk), &put, nullptr) || put == 0) return false;
#else
        const ssize_t put = ::write(h, from + done, size_t(chunk));
        if (put < 0 && errno == EINTR) continue;
        if (put <= 0) return false;
#endif
        done += uint64_t(put);
    }
    return true;
}

inline uint64_t dispatch44(CapContext& c, uint32_t op_id, const std::array<uint64_t, abi::kCapArgsMax>& a) noexcept;
inline uint64_t dispatch_hi(CapContext& c, uint32_t op_id, const std::array<uint64_t, abi::kCapArgsMax>& a) noexcept;

inline uint64_t dispatch_live(uint32_t op_id, abi::KernelCtx* ctx, uint64_t caller_rsp) noexcept {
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
    if (a.in_ffi) return fail(c, "cap.reentrant");
    open_stack_window(c, caller_rsp);
    const CapPolicy& P = *c.policy;
    // ---- 2. permission -------------------------------------------------------------------------
    const uint32_t need = required_cap_bit(op_id);
    if (!cap_op_is_hosted(op_id) || need == kCapNone || (need & c.effective_caps) == 0) {
        return fail(c, "cap.permission_denied");
    }
    // ---- 3. operation quota --------------------------------------------------------------------
    // Phase 4.7 review: cap.last_error() only reads the word of the previous operation; it is neither refused by nor charged to
    // max_io_ops, so a unit that ran into the quota can still learn that it did (QuotaExceeded)
    if (op_id != kOpLastError) {
        if (c.telemetry.io_ops >= P.max_io_ops) {
            if (c.watchdog) c.watchdog->trip_quota();
            return fail(c, "cap.quota_exceeded");
        }
        ++c.telemetry.io_ops;
    }
    const uint64_t a0 = ctx->cap_args[0], a1 = ctx->cap_args[1], a2 = ctx->cap_args[2], a3 = ctx->cap_args[3];
    if (op_id >= kCapOpExtMin) {  // Phase 4.4: cap_args[4..5] live at ctx + 360 / 368 (the unit has the 384-byte context)
        std::array<uint64_t, abi::kCapArgsMax> w{a0, a1, a2, a3, 0, 0};
        if (cap_op_wide(op_id)) {
            const auto* ext = reinterpret_cast<const abi::KernelCtxExt*>(ctx);
            w[4] = ext->cap_args_ext[0];
            w[5] = ext->cap_args_ext[1];
        }
        return op_id >= kCapOpHiMin ? dispatch_hi(c, op_id, w) : dispatch44(c, op_id, w);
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
                        // cap.tty_read_key reads the descriptor itself: nothing may wait in a buffer of stdin
                        if (c.effective_caps & kCapTty) std::setvbuf(stdin, nullptr, _IONBF, 0);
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
                SandboxFs fs(P.fs_sandbox_root, std::string_view(reinterpret_cast<const char*>(ptr(a0)), size_t(a1)));
                const auto f = fs.open(rd ? SandboxFs::Open{.read = true} : SandboxFs::Open{.write = true, .create = true, .truncate = true});
                if (!f) return fail(c, f.error());
                uint64_t done = 0;
                const bool ok = rd ? file_read(f->get(), ptr(a2), a3, true, done) : file_write(f->get(), ptr(a2), a3, done);
                c.telemetry.io_bytes += done;
                if (!ok) return fail(c, "cap.io_error");
#ifndef _WIN32
                if (op_id == kOpFsWriteExec && ::fchmod(f->get(), 0755) != 0) return fail(c, "cap.io_error");
#endif
                return done;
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
inline constexpr uint64_t kFsOpenRead = 1, kFsOpenWrite = 2, kFsOpenCreate = 4, kFsOpenTrunc = 8, kFsOpenAppend = 16, kFsOpenExclLock = 32;
inline constexpr uint64_t kIpLoopback = 0x7F000001u;

// The flags cap.fs_open accepts: known bits only, READ or WRITE, CREATE / TRUNC / APPEND only together with WRITE, and optional EXCL_LOCK (32).
inline constexpr bool fs_open_flags_ok(uint64_t f) noexcept {
    return (f & ~uint64_t(63)) == 0 && (f & 3) != 0 && ((f & 28) == 0 || (f & kFsOpenWrite) != 0);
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
// Phase 4.6B: at most CapPolicy::max_parallel_threads threads. A worker that is about to start after the watchdog tripped
// does not; one that is running sees the trip in its own cap.watchdog_poll() (its KernelCtx copy keeps the flag).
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
    // Phase 4.7.5: a replay partitions by the recording machine's hardware_concurrency(); a recording notes this machine's
    unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    if (CapTrace* t = c.policy->trace; t != nullptr) {
        if (t->replay && t->hw_threads != 0) hw = t->hw_threads;
        else if (!t->replay) t->hw_threads = hw;
    }
    const uint64_t T = std::min(parallel_threads(count, a[2], hw), std::max<uint64_t>(c.policy->max_parallel_threads, 1));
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
        S.watchdog = c.watchdog;
        for (uint64_t k = 0; k < T; ++k) {
            std::memcpy(static_cast<void*>(&S.ctxs[size_t(k)]), c.ctx, sizeof(abi::KernelCtxExt));
            S.ctxs[size_t(k)].base.cap_ctx = nullptr;
            S.calls[size_t(k)] = WorkerCall{W.entry, parallel_bound(count, k, T), parallel_bound(count, k + 1, T), in, out, a[5],
                                            uint64_t(reinterpret_cast<uintptr_t>(&S.ctxs[size_t(k)]))};
            S.ret[size_t(k)] = 0;
        }
        const ParallelPool::Job job = [](void* arg, uint64_t k) {
            CapContext::ParallelScratch& J = *static_cast<CapContext::ParallelScratch*>(arg);
            if (J.watchdog != nullptr && J.watchdog->tripped()) return;  // the call reports cap.watchdog_tripped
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

inline uint64_t dispatch44(CapContext& c, uint32_t op_id, const std::array<uint64_t, abi::kCapArgsMax>& args) noexcept {
    if (op_id == kOpParallelFor) return parallel_for(c, args);
    // Phase 4.7A: a *_at operation is its base operation on the checked slice of the buffer
    std::array<uint64_t, abi::kCapArgsMax> a = args;
    if (const uint32_t base = slice_base_op(op_id); base != 0) {
        const std::string_view sig = cap_op_info(op_id)->sig;
        const size_t k = sig.find_first_of("rw");
        if (!slice_in_bounds(c, a[k], a[k + 1], a[k + 2], sig[k] == 'w')) return fail(c, "cap.buffer_bounds");
        a[k] += a[k + 1];
        for (size_t i = k + 1; i + 1 < a.size(); ++i) a[i] = a[i + 1];
        op_id = base;
    }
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
        // a sandboxed path (1..4096 bytes, inside one region); a length outside 1..4096 is an invalid argument (Phase 4.7
        // review: InvalidArg, as in the standalone runtime), not a path the sandbox judged
        auto path_arg = [&](uint64_t p, uint64_t n) -> std::expected<SandboxFs, const char*> {
            if (!in_bounds(c, p, n, false)) return std::unexpected("cap.buffer_bounds");
            if (n == 0 || n > 4096) return std::unexpected("cap.bad_path");
            return SandboxFs(P.fs_sandbox_root, std::string_view(reinterpret_cast<const char*>(ptr(p)), size_t(n)));
        };
        // the live table entry a handle names: its slot is in use and its generation is the slot's current one
        auto live = [&](auto& table, uint64_t h) {
            const uint64_t slot = cap_handle_slot(h);
            auto* x = slot >= 1 && slot <= kCapHandleSlots ? &table[size_t(slot - 1)] : nullptr;
            return x && h == cap_handle(x->gen, slot) ? x : nullptr;
        };
        auto file = [&](uint64_t h) -> CapResources::File* {
            CapResources::File* f = c.res ? live(c.res->files, h) : nullptr;
            return f && f->h != CapResources::kNoFile ? f : nullptr;
        };
        auto arena = [&](uint64_t h) -> CapResources::Arena* {
            CapResources::Arena* r = c.res ? live(c.res->arenas, h) : nullptr;
            return r && r->base ? r : nullptr;
        };
        auto sock = [&](uint64_t h, uint8_t kind) -> CapResources::Sock* {  // kind 0: any
            CapResources::Sock* k = c.res ? live(c.res->socks, h) : nullptr;
            return k && k->kind != 0 && (kind == 0 || k->kind == kind) ? k : nullptr;
        };
        auto addr_ok = [&](uint64_t ip, uint64_t port) { return ip <= 0xFFFFFFFFu && port <= 65535 && (!P.net_loopback_only || ip == kIpLoopback); };
        auto sockaddr_of = [](uint64_t ip, uint64_t port) {
            sockaddr_in sa{};
            sa.sin_family = AF_INET;
            sa.sin_port = htons(uint16_t(port));
            sa.sin_addr.s_addr = htonl(uint32_t(ip));
            return sa;
        };
        // Every socket is non-blocking for its whole life and every wait goes through poll(), so no socket call can block
        // past its operation's deadline. The deadline covers the operation, not one chunk of it: a peer that keeps the
        // transfer barely moving does not extend it.
        using Deadline = std::chrono::steady_clock::time_point;
        auto deadline_in = [](uint64_t timeout_ms) -> Deadline {
            return std::chrono::steady_clock::now() + std::chrono::milliseconds(std::min(timeout_ms, kNetTimeoutMaxMs));
        };
        // Waits for `events` until the deadline, watchdog-interruptible in <= 5 ms slices: 1 ready, 2 the socket is in an error
        // or hang-up state (one attempt reports what it is; waiting again would return at once, forever), 0 timeout, -1 error,
        // -2 the watchdog tripped (Phase 4.4.5: reported as cap.watchdog_tripped, wait_fail)
        auto wait_sock = [&](CapResources::OsSock s, short events, Deadline until) -> int {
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
                if (r < 0 || (r > 0 && (pf.revents & POLLNVAL) != 0)) return -1;
                if (r > 0) return (pf.revents & (POLLERR | POLLHUP)) != 0 ? 2 : 1;
                if (left <= 0) return 0;
            }
        };
        // Phase 4.7.5: a passed deadline (0) is ETIMEDOUT / WSAETIMEDOUT, so cap.last_error() reads Timeout, as in a standalone
        // executable
        auto wait_fail = [&](int w) {
            if (w == 0) set_os_error(kOsTimedOut);
            return fail(c, w == -2 ? "cap.watchdog_tripped" : "cap.io_error");
        };
        // The last socket call failed only because it would have blocked or was interrupted.
        auto would_block = [] {
#ifdef _WIN32
            return WSAGetLastError() == WSAEWOULDBLOCK;
#else
            return errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK;
#endif
        };
        // The same, or it reported something that is over already: a connection reset before accept(), an earlier datagram
        // nobody received.
        auto transient = [&] {
#ifdef _WIN32
            return would_block() || WSAGetLastError() == WSAECONNRESET;
#else
            return would_block() || errno == ECONNABORTED;
#endif
        };
        auto set_nonblocking = [](CapResources::OsSock s) {
#ifdef _WIN32
            u_long nb = 1;
            return ioctlsocket(s, long(FIONBIO), &nb) == 0;
#else
            const int fl = ::fcntl(s, F_GETFL, 0);
            return fl >= 0 && ::fcntl(s, F_SETFL, fl | O_NONBLOCK) == 0;
#endif
        };
        auto new_sock = [&](int type) -> CapResources::OsSock {
#ifdef _WIN32
            if (!wsa_ready()) return CapResources::kNoSock;
            const CapResources::OsSock s = WSASocketW(AF_INET, type, type == SOCK_STREAM ? IPPROTO_TCP : IPPROTO_UDP, nullptr, 0,
                                                      WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
#else
            const CapResources::OsSock s = ::socket(AF_INET, type | SOCK_CLOEXEC, 0);
#endif
            if (s != CapResources::kNoSock && !set_nonblocking(s)) {
                CapResources::close_sock(s);
                return CapResources::kNoSock;
            }
            return s;
        };
        auto put_sock = [&](CapResources::OsSock s, uint8_t kind) -> uint64_t {
            CapResources& R = res();
            for (size_t i = 0; i < kCapHandleSlots; ++i) {
                if (R.socks[i].kind == 0) {
                    R.socks[i] = CapResources::Sock{s, kind, R.socks[i].gen};
                    return cap_handle(R.socks[i].gen, i + 1);
                }
            }
            CapResources::close_sock(s);
            return 0;
        };
        switch (op_id) {
            case kOpStdioWrite: {  // cap.stdio_write_at: (buf + off, len) -> bytes written
                if (!in_bounds(c, a[0], a[1], false)) return fail(c, "cap.buffer_bounds");
                if (!bytes_ok(a[1])) return fail(c, "cap.quota_exceeded");
                uint64_t w = a[1];
                if (a[1] != 0 && P.capture_stdio) c.telemetry.stdout_captured.append(reinterpret_cast<const char*>(ptr(a[0])), size_t(a[1]));
                else if (a[1] != 0) w = std::fwrite(ptr(a[0]), 1, size_t(a[1]), stdout), std::fflush(stdout);
                c.telemetry.io_bytes += w;
                return w;
            }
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
                    const int wn = MultiByteToWideChar(CP_UTF8, 0, name.data(), int(name.size()), nullptr, 0);
                    if (wn > 0) {
                        std::wstring wname(size_t(wn), L'\0');
                        MultiByteToWideChar(CP_UTF8, 0, name.data(), int(name.size()), wname.data(), wn);
                        const DWORD need_w = GetEnvironmentVariableW(wname.c_str(), nullptr, 0);
                        if (need_w > 0) {
                            std::wstring wval(size_t(need_w), L'\0');
                            const DWORD got_w = GetEnvironmentVariableW(wname.c_str(), wval.data(), need_w);
                            if (got_w < need_w) {
                                if (got_w == 0) {
                                    v = std::string{};
                                } else {
                                    const int u8n = WideCharToMultiByte(CP_UTF8, 0, wval.data(), int(got_w), nullptr, 0, nullptr, nullptr);
                                    if (u8n > 0) {
                                        std::string u8v(size_t(u8n), '\0');
                                        WideCharToMultiByte(CP_UTF8, 0, wval.data(), int(got_w), u8v.data(), u8n, nullptr, nullptr);
                                        v = std::move(u8v);
                                    }
                                }
                            }
                        } else if (GetLastError() != ERROR_ENVVAR_NOT_FOUND) {
                            v = std::string{};
                        }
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
            case kOpFsOpen: {  // (path, path_len, flags) -> fd
                const uint64_t fl = a[2];
                if (!in_bounds(c, a[0], a[1], false)) return fail(c, "cap.buffer_bounds");
                if (!fs_open_flags_ok(fl)) return fail(c, "cap.bad_flags");
                if (((fl & kFsOpenRead) && !(c.effective_caps & kCapFsRead)) || ((fl & 30u) && !(c.effective_caps & kCapFsWrite))) {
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
                auto h = path->open({.read = (fl & kFsOpenRead) != 0,
                                     .write = (fl & kFsOpenWrite) != 0,
                                     .create = (fl & kFsOpenCreate) != 0,
                                     .truncate = (fl & kFsOpenTrunc) != 0,
                                     .append = (fl & kFsOpenAppend) != 0,
                                     .exclusive = (fl & kFsOpenExclLock) != 0,
                                     .mode = 0644});
                if (!h) return fail(c, h.error());
                R.files[slot].h = h->release();
                R.files[slot].flags = fl;
                return cap_handle(R.files[slot].gen, slot + 1);
            }
            case kOpFsFdRead: {  // (fd, out, out_cap) -> bytes read (0: end of file)
                if (!in_bounds(c, a[1], a[2], true)) return fail(c, "cap.buffer_bounds");
                CapResources::File* f = file(a[0]);
                if (!f || !(f->flags & kFsOpenRead)) return fail(c, "cap.bad_handle");
                if (!bytes_ok(a[2])) return fail(c, "cap.quota_exceeded");
                uint64_t n = 0;
                if (!file_read(f->h, ptr(a[1]), a[2], false, n)) return fail(c, "cap.io_error");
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
                const bool ok = file_write(f->h, ptr(a[1]), a[2], done);
                c.telemetry.io_bytes += done;
                return ok ? done : fail(c, "cap.io_error");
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
                if (c.res) {
                    for (cap_detail::IoRingSlot& r : c.res->io_rings) r.detach_fd(f->h);
                }
                CapResources::close_file(f->h);
                f->h = CapResources::kNoFile;
                f->flags = 0;
                ++f->gen;
                return 0;
            }
            case kOpFsStat: {  // (path, path_len, meta: u64[4]) -> 0; meta = [size, kind 0 file / 1 dir / 2 other, mtime_ns, mode]
                if (!in_bounds(c, a[2], 32, true)) return fail(c, "cap.buffer_bounds");
                auto path = path_arg(a[0], a[1]);
                if (!path) return fail(c, path.error());
                const auto m = path->stat();
                if (!m) return fail(c, m.error());
                const uint64_t meta[4] = {m->size, m->kind, m->mtime_ns, m->mode};
                std::memcpy(ptr(a[2]), meta, 32);
                return 0;
            }
            case kOpFsMkdir:
            case kOpFsRemove: {  // (path, path_len) -> 0
                auto path = path_arg(a[0], a[1]);
                if (!path) return fail(c, path.error());
                const char* e = op_id == kOpFsMkdir ? path->mkdir() : path->remove();
                return e ? fail(c, e) : 0;
            }
            case kOpFsReaddir: {  // (path, path_len, out, out_cap) -> bytes; every name + '\n', byte-wise sorted, no . / ..
                if (!in_bounds(c, a[2], a[3], true)) return fail(c, "cap.buffer_bounds");
                // Phase 4.4.5: "." lists the sandbox root itself (every other path must name something inside it)
                auto path = path_arg(a[0], a[1]);
                if (!path) return fail(c, path.error());
                auto names = path->list();
                if (!names) return fail(c, names.error());
                std::sort(names->begin(), names->end());
                std::string out;
                for (const std::string& n : *names) out += n + '\n';
                if (out.size() > a[3]) return fail(c, "cap.buffer_bounds");
                if (!bytes_ok(out.size())) return fail(c, "cap.quota_exceeded");
                if (!out.empty()) std::memcpy(ptr(a[2]), out.data(), out.size());
                c.telemetry.io_bytes += out.size();
                return out.size();
            }
            // ---- handle-based dynamic arenas --------------------------------------------------------------------------
            // max_alloc_bytes is charged with what an arena really commits: whole pages
            case kOpArenaCreate: {  // (init_bytes, max_bytes) -> handle
                const uint64_t init = a[0], max = a[1];
                if (init == 0 || init > max || max > kArenaMaxBytes) return fail(c, "cap.alloc_args");
                CapResources& R = res();
                const uint64_t page = CapResources::page_bytes(), commit = CapResources::round_to_pages(init);
                if (commit > P.max_alloc_bytes || R.alloc_bytes > P.max_alloc_bytes - commit) return fail(c, "cap.quota_exceeded");
                size_t slot = kCapHandleSlots;
                for (size_t i = 0; i < kCapHandleSlots && slot == kCapHandleSlots; ++i) {
                    if (!R.arenas[i].base) slot = i;
                }
                if (slot == kCapHandleSlots) return fail(c, "cap.handles_exhausted");
                const uint64_t reserve = CapResources::round_to_pages(max) + 2 * page;  // an inaccessible guard page on either side
#ifdef _WIN32
                void* m = VirtualAlloc(nullptr, size_t(reserve), MEM_RESERVE, PAGE_NOACCESS);
                if (!m) return fail(c, "cap.out_of_memory");
                auto* base = static_cast<uint8_t*>(m) + page;
                if (!VirtualAlloc(base, size_t(commit), MEM_COMMIT, PAGE_READWRITE)) {
                    VirtualFree(m, 0, MEM_RELEASE);
                    return fail(c, "cap.out_of_memory");
                }
#else
                void* m = ::mmap(nullptr, size_t(reserve), PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
                if (m == MAP_FAILED) return fail(c, "cap.out_of_memory");
                auto* base = static_cast<uint8_t*>(m) + page;
                if (::mprotect(base, size_t(commit), PROT_READ | PROT_WRITE) != 0) {
                    ::munmap(m, size_t(reserve));
                    return fail(c, "cap.out_of_memory");
                }
#endif
                R.arenas[slot] = CapResources::Arena{base, init, max, commit, reserve, R.arenas[slot].gen};
                R.alloc_bytes += commit;
                return cap_handle(R.arenas[slot].gen, slot + 1);
            }
            case kOpArenaGrow: {  // (handle, new_bytes) -> current bytes (monotone, zero-filled)
                CapResources::Arena* r = arena(a[0]);
                if (!r) return fail(c, "cap.bad_handle");
                if (a[1] <= r->cur) return r->cur;
                if (a[1] > r->max) return fail(c, "cap.alloc_args");
                const uint64_t commit = CapResources::round_to_pages(a[1]), more = commit - r->committed;
                if (more > P.max_alloc_bytes || c.res->alloc_bytes > P.max_alloc_bytes - more) return fail(c, "cap.quota_exceeded");
                if (commit > r->committed) {
#ifdef _WIN32
                    if (!VirtualAlloc(r->base + r->committed, size_t(more), MEM_COMMIT, PAGE_READWRITE)) {
                        return fail(c, "cap.out_of_memory");
                    }
#else
                    if (::mprotect(r->base + r->committed, size_t(more), PROT_READ | PROT_WRITE) != 0) {
                        return fail(c, "cap.out_of_memory");
                    }
#endif
                    r->committed = commit;
                    c.res->alloc_bytes += more;
                }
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
                c.res->alloc_bytes -= r->committed;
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
                const int one = 1;
#ifdef _WIN32
                // Without it another process may bind the same port with SO_REUSEADDR and take over the connections.
                if (::setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&one), sizeof(one)) != 0) {
                    CapResources::close_sock(s);
                    return fail(c, "cap.io_error");
                }
#else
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
                const Deadline until = deadline_in(a[1]);
                CapResources::OsSock s = CapResources::kNoSock;
                while (s == CapResources::kNoSock) {
                    const int w = wait_sock(k->s, POLLIN, until);
                    if (w < 0) return wait_fail(w);
                    if (w == 0) return 0;
#ifdef _WIN32
                    s = ::accept(k->s, nullptr, nullptr);
#else
                    s = ::accept4(k->s, nullptr, nullptr, SOCK_CLOEXEC);
#endif
                    if (s == CapResources::kNoSock && (w == 2 || !transient())) return fail(c, "cap.io_error");
                }
                if (!set_nonblocking(s)) {
                    CapResources::close_sock(s);
                    return fail(c, "cap.io_error");
                }
                const uint64_t h = put_sock(s, 2);
                return h ? h : fail(c, "cap.handles_exhausted");
            }
            case kOpNetTcpConnect: {  // (ip_u32, port, timeout_ms) -> handle
                if (!addr_ok(a[0], a[1]) || a[1] == 0) return fail(c, "cap.sandbox_denied");
                const CapResources::OsSock s = new_sock(SOCK_STREAM);
                if (s == CapResources::kNoSock) return fail(c, "cap.io_error");
                const sockaddr_in sa = sockaddr_of(a[0], a[1]);
                const int cr = ::connect(s, reinterpret_cast<const sockaddr*>(&sa), sizeof(sa));
#ifdef _WIN32
                const bool pending = cr != 0 && WSAGetLastError() == WSAEWOULDBLOCK;
#else
                const bool pending = cr != 0 && errno == EINPROGRESS;
#endif
                // Phase 4.7.5: the error of the connection, not what closing the socket left, is what fail() reports
                if (cr != 0 && !pending) {
                    const uint32_t e = os_error();
                    CapResources::close_sock(s);
                    set_os_error(e);
                    return fail(c, "cap.io_error");
                }
                if (pending) {
                    int err = 0;
                    SockLen n = sizeof(err);
                    const int w = wait_sock(s, POLLOUT, deadline_in(a[2]));
                    // a refused connection shows as POLLERR | POLLHUP; SO_ERROR decides
                    if (w < 1 || ::getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&err), &n) != 0 || err != 0) {
                        const uint32_t e = w == 0 ? kOsTimedOut : w < 1 || err == 0 ? os_error() : uint32_t(err);
                        CapResources::close_sock(s);
                        set_os_error(e);
                        return wait_fail(w == -2 ? -2 : -1);
                    }
                }
                const uint64_t h = put_sock(s, 2);
                return h ? h : fail(c, "cap.handles_exhausted");
            }
            case kOpNetSend: {  // (sock, buf, len) -> len
                if (!in_bounds(c, a[1], a[2], false)) return fail(c, "cap.buffer_bounds");
                CapResources::Sock* k = sock(a[0], 2);
                if (!k) return fail(c, "cap.bad_handle");
                if (!bytes_ok(a[2])) return fail(c, "cap.quota_exceeded");
                // At most 60 s for the whole buffer. What was sent is charged however the operation ends.
                const Deadline until = deadline_in(kNetTimeoutMaxMs);
                uint64_t done = 0;
                int w = 1;
                while (done < a[2]) {
                    w = wait_sock(k->s, POLLOUT, until);
                    if (w < 1) break;
                    const int chunk = int(std::min<uint64_t>(a[2] - done, 1u << 20));
#ifdef _WIN32
                    const int r = ::send(k->s, reinterpret_cast<const char*>(ptr(a[1]) + done), chunk, 0);
#else
                    const ssize_t r = ::send(k->s, ptr(a[1]) + done, size_t(chunk), MSG_NOSIGNAL);
#endif
                    if (r < 0 && w == 1 && would_block()) continue;
                    if (r <= 0) {
                        w = -1;
                        break;
                    }
                    done += uint64_t(r);
                }
                c.telemetry.io_bytes += done;
                return done == a[2] ? done : wait_fail(w);
            }
            case kOpNetRecv: {  // (sock, out, out_cap, timeout_ms) -> bytes | 0 EOF | UINT64_MAX - 1 timeout
                if (!in_bounds(c, a[1], a[2], true)) return fail(c, "cap.buffer_bounds");
                CapResources::Sock* k = sock(a[0], 2);
                if (!k) return fail(c, "cap.bad_handle");
                if (!bytes_ok(a[2])) return fail(c, "cap.quota_exceeded");
                if (a[2] == 0) return 0;
                const Deadline until = deadline_in(a[3]);
                const int cap = int(std::min<uint64_t>(a[2], 1u << 20));
                for (;;) {
                    const int w = wait_sock(k->s, POLLIN, until);
                    if (w < 0) return wait_fail(w);
                    if (w == 0) return kNetTimeout;
#ifdef _WIN32
                    const int r = ::recv(k->s, reinterpret_cast<char*>(ptr(a[1])), cap, 0);
#else
                    const ssize_t r = ::recv(k->s, ptr(a[1]), size_t(cap), 0);
#endif
                    if (r < 0 && w == 1 && would_block()) continue;
                    if (r < 0) return fail(c, "cap.io_error");
                    c.telemetry.io_bytes += uint64_t(r);
                    return uint64_t(r);
                }
            }
            case kOpNetClose: {
                CapResources::Sock* k = sock(a[0], 0);
                if (!k) return fail(c, "cap.bad_handle");
                CapResources::close_sock(k->s);
                *k = CapResources::Sock{.gen = k->gen + 1};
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
                const Deadline until = deadline_in(kNetTimeoutMaxMs);
                for (;;) {
                    const int w = wait_sock(k->s, POLLOUT, until);
                    if (w < 1) return wait_fail(w);
#ifdef _WIN32
                    const int r = ::sendto(k->s, reinterpret_cast<const char*>(ptr(a[3])), int(a[4]), 0, reinterpret_cast<const sockaddr*>(&sa), sizeof(sa));
#else
                    const ssize_t r = ::sendto(k->s, ptr(a[3]), size_t(a[4]), 0, reinterpret_cast<const sockaddr*>(&sa), sizeof(sa));
#endif
                    if (r < 0 && transient()) continue;  // the attempt consumed it; the deadline bounds the loop
                    if (r < 0 || uint64_t(r) != a[4]) return fail(c, "cap.io_error");
                    c.telemetry.io_bytes += a[4];
                    return a[4];
                }
            }
            case kOpNetUdpRecvFrom: {  // (sock, out, out_cap, peer: u64[2], timeout_ms) -> bytes | UINT64_MAX - 1 timeout
                if (!in_bounds(c, a[1], a[2], true) || !in_bounds(c, a[3], 16, true)) return fail(c, "cap.buffer_bounds");
                CapResources::Sock* k = sock(a[0], 3);
                if (!k) return fail(c, "cap.bad_handle");
                if (!bytes_ok(a[2])) return fail(c, "cap.quota_exceeded");
                const Deadline until = deadline_in(a[4]);
                const int cap = int(std::min<uint64_t>(a[2], 65535));
                for (;;) {
                    const int w = wait_sock(k->s, POLLIN, until);
                    if (w < 0) return wait_fail(w);
                    if (w == 0) return kNetTimeout;
                    sockaddr_in sa{};
                    SockLen n = sizeof(sa);
#ifdef _WIN32
                    const int r = ::recvfrom(k->s, reinterpret_cast<char*>(ptr(a[1])), cap, 0, reinterpret_cast<sockaddr*>(&sa), &n);
#else
                    const ssize_t r = ::recvfrom(k->s, ptr(a[1]), size_t(cap), 0, reinterpret_cast<sockaddr*>(&sa), &n);
#endif
                    if (r < 0 && transient()) continue;
                    if (r < 0) return fail(c, "cap.io_error");
                    const uint64_t peer[2] = {uint64_t(ntohl(sa.sin_addr.s_addr)), uint64_t(ntohs(sa.sin_port))};
                    std::memcpy(ptr(a[3]), peer, 16);
                    c.telemetry.io_bytes += uint64_t(r);
                    return uint64_t(r);
                }
            }
            // ---- Phase 4.7A ----------------------------------------------------------------------------------------------
            case kOpRandomBytes: {  // (out, len) -> len
                if (!in_bounds(c, a[0], a[1], true)) return fail(c, "cap.buffer_bounds");
                if (!bytes_ok(a[1])) return fail(c, "cap.quota_exceeded");
                if (!os_random(ptr(a[0]), a[1])) return fail(c, "cap.io_error");
                c.telemetry.io_bytes += a[1];
                return a[1];
            }
            case kOpClockWallNs: {  // () -> nanoseconds since 1970-01-01 UTC
                const auto t = wall_ns();
                return t ? *t : fail(c, "cap.io_error");
            }
            case kOpFsSync: {  // (fd) -> 0
                CapResources::File* f = file(a[0]);
                if (!f || !(f->flags & kFsOpenWrite)) return fail(c, "cap.bad_handle");
#ifdef _WIN32
                return FlushFileBuffers(f->h) ? 0 : fail(c, "cap.io_error");
#else
                int r = 0;
                while ((r = ::fsync(f->h)) != 0 && errno == EINTR) {}
                return r == 0 ? 0 : fail(c, "cap.io_error");
#endif
            }
            case kOpFsRename: {  // (old, old_len, new, new_len) -> 0
                auto from = path_arg(a[0], a[1]);
                if (!from) return fail(c, from.error());
                auto to = path_arg(a[2], a[3]);
                if (!to) return fail(c, to.error());
                const char* e = from->rename_to(*to);
                return e ? fail(c, e) : 0;
            }
            case kOpFsTruncate: {  // (fd, new_len) -> 0; bytes added are zero and charged; the position is at most new_len afterwards
                CapResources::File* f = file(a[0]);
                if (!f || !(f->flags & kFsOpenWrite)) return fail(c, "cap.bad_handle");
                if (a[1] > uint64_t(INT64_MAX)) return fail(c, "cap.bad_seek");
#ifdef _WIN32
                LARGE_INTEGER zero{}, pos{}, size{}, to{};
                to.QuadPart = int64_t(a[1]);
                if (!SetFilePointerEx(f->h, zero, &pos, FILE_CURRENT) || !GetFileSizeEx(f->h, &size)) return fail(c, "cap.io_error");
                const uint64_t now = uint64_t(size.QuadPart);
#else
                const off_t pos = ::lseek(f->h, 0, SEEK_CUR);
                struct stat sb{};
                if (pos < 0 || ::fstat(f->h, &sb) != 0) return fail(c, "cap.io_error");
                const uint64_t now = uint64_t(sb.st_size);
#endif
                const uint64_t growth = a[1] > now ? a[1] - now : 0;
                if (!bytes_ok(growth)) return fail(c, "cap.quota_exceeded");
#ifdef _WIN32
                const bool moved = SetFilePointerEx(f->h, to, nullptr, FILE_BEGIN) != 0, cut = moved && SetEndOfFile(f->h) != 0;
                const uint32_t cut_err = cut ? 0 : os_error();  // Phase 4.7.5B: the error of the failed cut, not of the seek back
                if (!cut || pos.QuadPart < to.QuadPart) {
                    if (!SetFilePointerEx(f->h, pos, nullptr, FILE_BEGIN) && cut) return fail(c, "cap.io_error");
                }
                if (!cut) {
                    set_os_error(cut_err);
                    return fail(c, "cap.io_error");
                }
#else
                int r = 0;
                while ((r = ::ftruncate(f->h, off_t(a[1]))) != 0 && errno == EINTR) {}
                if (r != 0 || (pos > off_t(a[1]) && ::lseek(f->h, off_t(a[1]), SEEK_SET) < 0)) return fail(c, "cap.io_error");
#endif
                c.telemetry.io_bytes += growth;
                return 0;
            }
            case kOpNetPoll: {  // (socks: {handle, events}[count], count, events_out: u64[count], timeout_ms) -> sockets with an event
                const uint64_t n = a[1];
                if (n > (kCapFailure >> 4) || !in_bounds(c, a[0], n * 16, false) || !in_bounds(c, a[2], n * 8, true)) return fail(c, "cap.buffer_bounds");
                if (n > kNetPollMax) return fail(c, "cap.poll_count");
                if (n == 0) return 0;
#ifdef _WIN32
                std::array<WSAPOLLFD, kNetPollMax> pf{};
#else
                std::array<pollfd, kNetPollMax> pf{};
#endif
                std::array<uint64_t, kNetPollMax> want{}, got{};
                for (uint64_t i = 0; i < n; ++i) {
                    uint64_t row[2];
                    std::memcpy(row, ptr(a[0] + 16 * i), 16);
                    const CapResources::Sock* k = sock(row[0], 0);
                    if (!k) return fail(c, "cap.bad_handle");
                    if ((row[1] & ~(kNetPollRead | kNetPollWrite)) != 0) return fail(c, "cap.bad_flags");
                    want[size_t(i)] = row[1];
                    pf[size_t(i)].fd = k->s;
                    pf[size_t(i)].events = short(((row[1] & kNetPollRead) ? POLLIN : 0) | ((row[1] & kNetPollWrite) ? POLLOUT : 0));
                }
                const Deadline until = deadline_in(a[3]);
                uint64_t ready = 0;
                for (;;) {
                    if (tripped()) return fail(c, "cap.watchdog_tripped");
                    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now()).count();
                    const int slice = int(std::clamp<int64_t>(left, 0, 5));
#ifdef _WIN32
                    const int r = WSAPoll(pf.data(), ULONG(n), slice);
#else
                    const int r = ::poll(pf.data(), nfds_t(n), slice);
                    if (r < 0 && errno == EINTR) continue;
#endif
                    if (r < 0) return fail(c, "cap.io_error");
                    for (uint64_t i = 0; r > 0 && i < n; ++i) {
                        const int ev = pf[size_t(i)].revents;
                        // a peer that hung up: a read returns at once (the end of the stream), so it counts as readable
                        const bool hup = (ev & POLLHUP) != 0;
                        got[size_t(i)] = (((ev & POLLIN) != 0 || hup) ? want[size_t(i)] & kNetPollRead : 0) | ((ev & POLLOUT) ? kNetPollWrite : 0) |
                                         ((ev & (POLLERR | POLLNVAL)) ? kNetPollErr : 0) | (hup ? kNetPollHup : 0);
                        ready += got[size_t(i)] != 0;
                    }
                    if (ready != 0 || left <= 0) break;
                }
                std::memcpy(ptr(a[2]), got.data(), size_t(n) * 8);
                return ready;
            }
            case kOpNetResolve: {  // (host, host_len, ips: u64[max], max) -> addresses stored (0: the name does not exist or has none)
                if (!in_bounds(c, a[0], a[1], false) || a[3] > (kCapFailure >> 3) || !in_bounds(c, a[2], a[3] * 8, true)) {
                    return fail(c, "cap.buffer_bounds");
                }
                if (a[1] == 0 || a[1] > kNetResolveHostMax) return fail(c, "cap.bad_host");
                const std::string host(reinterpret_cast<const char*>(ptr(a[0])), size_t(a[1]));
                std::vector<uint32_t> ips;
                if (is_localhost(host) || host == "127.0.0.1") {
                    ips.push_back(uint32_t(kIpLoopback));
                } else if (P.net_loopback_only) {
                    return fail(c, "cap.sandbox_denied");
                } else if (const auto ip = parse_ipv4(host)) {
                    ips.push_back(*ip);
                } else if (!host_name_ok(host)) {
                    return fail(c, "cap.bad_host");
                } else if (a[3] == 0) {
                    return 0;  // Phase 4.7.5B: no room for an address, so no lookup (the standalone runtime asks no server either)
                } else {
                    if (tripped()) return fail(c, "cap.watchdog_tripped");
#ifdef _WIN32
                    if (!wsa_ready()) return fail(c, "cap.io_error");
#endif
                    auto found = lookup_ipv4(host);
                    if (tripped()) return fail(c, "cap.watchdog_tripped");
                    if (!found) return fail(c, "cap.io_error");
                    ips = std::move(*found);
                }
                const uint64_t n = std::min<uint64_t>(ips.size(), a[3]);
                for (uint64_t i = 0; i < n; ++i) {
                    const uint64_t ip = ips[size_t(i)];
                    std::memcpy(ptr(a[2] + 8 * i), &ip, 8);
                }
                return n;
            }
            case kOpTtyMode: {  // (1 raw / 0 restore) -> 1 the terminal was switched, 0 no terminal (or nothing to restore)
                if (a[0] > 1) return fail(c, "cap.bad_flags");
                if (P.capture_stdio) return 0;
                if (!c.tty) c.tty = std::make_unique<TtyState>();
                const int r = a[0] != 0 ? c.tty->raw() : c.tty->restore();
                return r < 0 ? fail(c, "cap.io_error") : uint64_t(r);
            }
            case kOpTtyReadKey: {  // (timeout_ms) -> byte | UINT64_MAX - 1 timeout
                if (!bytes_ok(1)) return fail(c, "cap.quota_exceeded");
                int b = TtyState::kEnd;
                if (P.capture_stdio) {
                    if (c.stdin_pos < P.stdin_data.size()) b = uint8_t(P.stdin_data[c.stdin_pos++]);
                } else {
                    if (!c.tty) c.tty = std::make_unique<TtyState>();
                    const Deadline until = deadline_in(a[0]);
                    for (;;) {
                        if (tripped()) return fail(c, "cap.watchdog_tripped");
                        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now()).count();
                        b = c.tty->key(int(std::clamp<int64_t>(left, 0, 5)));
                        if (b != TtyState::kTimeout) break;
                        if (left <= 0) return kNetTimeout;
                    }
                }
                if (b < 0) return fail(c, "cap.io_error");
                ++c.telemetry.io_bytes;
                return uint64_t(b);
            }
            case kOpLastError: return c.telemetry.last_error_code;  // Phase 4.7C: read, never cleared by itself
            case kOpTtySize: {  // (out: {columns, rows}) -> 0
                if (!in_bounds(c, a[0], 16, true)) return fail(c, "cap.buffer_bounds");
                uint64_t wh[2] = {80, 24};
                if (!P.capture_stdio) TtyState::size(wh);
                std::memcpy(ptr(a[0]), wh, 16);
                return 0;
            }
            // ---- sealed outbound C-FFI ------------------------------------------------------------------------------------
            case kOpFfiCall: {  // (slot, a0, a1, a2, a3) -> the C function's u64 result
                if (a[0] >= kFfiSlots || P.ffi_table[size_t(a[0])].fn == nullptr) return fail(c, "cap.ffi_denied");
                const FfiSlot& f = P.ffi_table[size_t(a[0])];
                std::array<uint64_t, 4> v{a[1], a[2], a[3], a[4]}, len{};
                uint64_t total = 0;
                for (size_t i = 0; i < 4; ++i) {
                    const FfiArgPolicy& q = f.args[i];
                    if (q.kind == FfiArgKind::Scalar) continue;
                    if (q.len_idx >= 4 || q.len_idx == i || f.args[q.len_idx].kind != FfiArgKind::Scalar || !std::has_single_bit(q.align)) {
                        return fail(c, "cap.ffi_denied");
                    }
                    len[i] = a[1 + q.len_idx];
                    if (!in_bounds(c, v[i], len[i], q.kind == FfiArgKind::WriteBuf)) return fail(c, "cap.buffer_bounds");
                    // Phase 4.4.5: a zero-length buffer is checked against nothing, so its raw pointer is never forwarded
                    if (len[i] == 0) v[i] = 0;
                    if (v[i] % q.align != 0) return fail(c, "cap.ffi_align");
                    if (!bytes_ok(len[i]) || !bytes_ok(total + len[i])) return fail(c, "cap.quota_exceeded");
                    total += len[i];
                }
                for (size_t i = 0; i < 4; ++i) {  // a C function may assume that what it writes is not its input
                    if (f.args[i].kind != FfiArgKind::WriteBuf || len[i] == 0) continue;
                    for (size_t j = 0; j < 4; ++j) {
                        if (j != i && len[j] != 0 && v[i] < v[j] + len[j] && v[j] < v[i] + len[i]) return fail(c, "cap.ffi_alias");
                    }
                }
                c.telemetry.io_bytes += total;
                const FfiScope closed;
                return f.fn(v[0], v[1], v[2], v[3]);
            }
            default: return fail(c, "cap.permission_denied");
        }
    } catch (...) {
        return fail(c, "cap.io_error");
    }
}

// =====================================================================================
// Phase 4.10C operations (PHASE_4_10C_SPEC sections 2.2 and 2.3): child processes and the sealed loader. Permission, the
// operation quota and the KernelCtx integrity were already checked by dispatch_live().
// =====================================================================================
// One argument of a CallFrame that names memory, resolved to the addresses the kernel receives.
struct ExecSlice {
    uint64_t base = 0, len = 0;
    bool write = false;
    bool overlaps(const ExecSlice& o) const noexcept { return len != 0 && o.len != 0 && base < o.base + o.len && o.base < base + len; }
};
// CallFrame argument i of `f`. nullptr, or the failure code.
inline const char* exec_argument(CapContext& c, const uint64_t* f, uint64_t i, uint64_t& value, ExecSlice& s) noexcept {
    const uint64_t kind = f[4 + 4 * i], val = f[5 + 4 * i], off = f[6 + 4 * i], len = f[7 + 4 * i];
    s = ExecSlice{};
    value = val;
    switch (kind) {
        case kExecArgScalar:
        case kExecArgScalarFp: return off == 0 && len == 0 ? nullptr : "cap.exec_frame";
        case kExecArgRegion:
        case kExecArgRegionMut: {
            s.write = kind == kExecArgRegionMut;
            if (val >= c.region_count || val >= abi::kKernelCtxMaxRegions) return "cap.exec_frame";
            const auto& r = c.regions[size_t(val)];
            if (off > r.bytes || len > r.bytes - off || (s.write && !r.writable)) return "cap.buffer_bounds";
            s.base = uint64_t(r.base) + off;
            break;
        }
        case kExecArgArena:
        case kExecArgArenaMut: {
            s.write = kind == kExecArgArenaMut;
            const uint64_t slot = cap_handle_slot(val);
            const CapResources::Arena* r = c.res && slot >= 1 && slot <= kCapHandleSlots ? &c.res->arenas[size_t(slot - 1)] : nullptr;
            if (r == nullptr || r->base == nullptr || val != cap_handle(r->gen, slot)) return "cap.bad_handle";
            if (off > r->cur || len > r->cur - off) return "cap.buffer_bounds";
            s.base = uint64_t(uintptr_t(r->base)) + off;
            break;
        }
        default: return "cap.exec_frame";
    }
    s.len = len;
    value = s.base;
    return nullptr;
}

inline uint64_t exec_call(CapContext& c, uint64_t handle, uint64_t frame, uint64_t frame_bytes) noexcept {
    if (!in_bounds(c, frame, frame_bytes, true)) return fail(c, "cap.buffer_bounds");
    const uint64_t slot = cap_handle_slot(handle);
    const ExecModule* m = c.res && slot >= 1 && slot <= kExecSlots ? &c.res->execs[size_t(slot - 1)] : nullptr;
    if (m == nullptr || m->base == nullptr || handle != cap_handle(m->gen, slot)) return fail(c, "cap.bad_handle");
    uint64_t f[kExecFrameBytes / 8];
    if (frame_bytes < sizeof(f)) return fail(c, "cap.exec_frame");
    std::memcpy(f, reinterpret_cast<const void*>(uintptr_t(frame)), sizeof(f));
    const uint64_t argc = f[2];
    if (argc > kExecArgsMax || f[3] != 0) return fail(c, "cap.exec_frame");
    // The frame itself is a writable slice of the call: its results are stored after the kernel returned.
    std::array<ExecSlice, kExecArgsMax + 1> s{};
    std::array<uint64_t, kExecArgsMax> v{};
    s[kExecArgsMax] = ExecSlice{frame, sizeof(f), true};
    for (uint64_t i = 0; i < argc; ++i) {
        if (const char* e = exec_argument(c, f, i, v[size_t(i)], s[size_t(i)])) return fail(c, e);
    }
    for (size_t i = 0; i < s.size(); ++i) {
        for (size_t j = 0; j < s.size(); ++j) {
            if (i != j && s[i].write && s[i].overlaps(s[j])) return fail(c, "cap.exec_alias");
        }
    }
    if (c.watchdog != nullptr && c.watchdog->tripped()) return fail(c, "cap.watchdog_tripped");
    abi::KernelCtxExt child{};
    ExecCall call{.entry = m->entry, .r10 = m->pool};
    if (m->sysv) {  // integer and floating-point registers are numbered separately, what is left goes to the stack in order
        size_t ni = 0, nf = 0, ns = 0;
        for (size_t i = 0; i < argc; ++i) {
            const bool fp = f[4 + 4 * i] == kExecArgScalarFp;
            if (fp && nf < 8) call.xmm[nf++] = v[i];
            else if (!fp && ni < 6) call.gpr[ni++] = v[i];
            else call.stack[ns++] = v[i];
        }
    } else {  // rcx / xmm0, rdx / xmm1, r8 / xmm2, r9 / xmm3, then the stack behind the home space
        static constexpr size_t kReg[4] = {3, 2, 4, 5};
        for (size_t i = 0; i < argc; ++i) {
            if (i < 4) call.gpr[kReg[i]] = call.xmm[i] = v[i];
            else call.stack[i] = v[i];
        }
    }
    if (!m->stage1) {
        child.base.rodata = reinterpret_cast<const abi::JotRodata*>(uintptr_t(m->ro));
        child.base.const_pool = reinterpret_cast<const uint8_t*>(uintptr_t(m->pool));
        child.base.watchdog_flag = c.ctx->watchdog_flag;
        for (size_t i = 0; i < argc; ++i) {
            (i < abi::kKernelCtxCoreArgs ? child.base.arg[i] : child.arg_ext[i - abi::kKernelCtxCoreArgs]) = v[i];
            const uint64_t kind = f[4 + 4 * i];
            if (kind == kExecArgScalar || kind == kExecArgScalarFp || child.base.region_count >= abi::kKernelCtxMaxRegions) continue;
            child.base.region_bounds[child.base.region_count++] = {uintptr_t(s[i].base), size_t(s[i].len), s[i].write};
        }
        call.gpr[5] = uint64_t(reinterpret_cast<uintptr_t>(&child));
    }
    if (!exec_enter(call)) return fail(c, "cap.io_error");
    // A kernel without a result leaves whatever it computed last in rax, possibly an address inside a buffer it was handed:
    // no such value reaches the unit.
    const uint64_t rax = call.rax, here = uint64_t(reinterpret_cast<uintptr_t>(&call));
    bool address = m->holds(rax) || (rax >= here - (1u << 20) && rax < here + (1u << 16));
    for (const ExecSlice& q : s) address = address || (q.base != 0 && rax >= q.base && rax <= q.base + q.len);
    const uint64_t res[2] = {address ? 0 : rax, call.xmm0};
    std::memcpy(reinterpret_cast<void*>(uintptr_t(frame)), res, sizeof(res));
    return 0;
}

// v0.5.0 (P-3) + v0.5.1 (F-5 / C-2): 64 C ABI trampolines (up to 12 args + reentrant local.buf stack window) for arbitrary user @fn callbacks
struct FfiUserCbTable {
    static inline uint64_t targets[kFfiUserCbMax]{};
#ifdef _WIN32
    using JotFn = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t,
                               uint64_t, uint64_t, uint64_t, uint64_t,
                               uint64_t, uint64_t, uint64_t, uint64_t);
#else
    using JotFn = uint64_t(__attribute__((ms_abi)) *)(uint64_t, uint64_t, uint64_t, uint64_t,
                                                      uint64_t, uint64_t, uint64_t, uint64_t,
                                                      uint64_t, uint64_t, uint64_t, uint64_t);
#endif
    template <size_t K>
    static uint64_t tramp(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3,
                          uint64_t x4, uint64_t x5, uint64_t x6, uint64_t x7,
                          uint64_t x8, uint64_t x9, uint64_t x10, uint64_t x11) noexcept {
        const uint64_t addr = targets[K];
        if (!addr) return 0;
        volatile uint64_t frame_anchor = 0;
        const uint64_t cb_hi = reinterpret_cast<uintptr_t>(&frame_anchor);
        Active& act = active();
        uint64_t prev_hi = 0, prev_lo = 0;
        uint32_t prev_bytes = 0;
        const bool prev_ffi = act.in_ffi;
        if (act.cap != nullptr) {
            prev_hi = act.cap->stack_hi;
            prev_lo = act.cap->stack_lo;
            prev_bytes = act.cap->stack_bytes;
            act.cap->stack_hi = cb_hi;
            act.cap->stack_bytes = std::max<uint32_t>(prev_bytes, 65536u);
            act.cap->stack_lo = cb_hi;
            act.in_ffi = false;
        }
        const uint64_t rv = reinterpret_cast<JotFn>(uintptr_t(addr))(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11);
        if (act.cap != nullptr) {
            act.cap->stack_hi = prev_hi;
            act.cap->stack_lo = prev_lo;
            act.cap->stack_bytes = prev_bytes;
            act.in_ffi = prev_ffi;
        }
        return rv;
    }
    template <size_t... I>
    static uintptr_t entry_impl(size_t k, std::index_sequence<I...>) noexcept {
        using FnPtr = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t,
                                   uint64_t, uint64_t, uint64_t, uint64_t,
                                   uint64_t, uint64_t, uint64_t, uint64_t);
        static constexpr FnPtr kTramps[kFfiUserCbMax] = {&tramp<I>...};
        return k < kFfiUserCbMax ? reinterpret_cast<uintptr_t>(kTramps[k]) : 0;
    }
    static uintptr_t entry(size_t k) noexcept {
        return entry_impl(k, std::make_index_sequence<kFfiUserCbMax>{});
    }
};

inline uint64_t dispatch_hi(CapContext& c, uint32_t op_id, const std::array<uint64_t, abi::kCapArgsMax>& a) noexcept {
    using Deadline = std::chrono::steady_clock::time_point;
    const CapPolicy& P = *c.policy;
    const auto ptr = [](uint64_t v) { return reinterpret_cast<uint8_t*>(uintptr_t(v)); };
    const auto bytes_ok = [&](uint64_t len) {
        if (len > P.max_io_bytes || c.telemetry.io_bytes > P.max_io_bytes - len) {
            if (c.watchdog) c.watchdog->trip_quota();
            return false;
        }
        return true;
    };
    const auto tripped = [&] { return c.watchdog != nullptr && c.watchdog->tripped(); };
    const auto deadline_in = [](uint64_t ms) -> Deadline {
        return std::chrono::steady_clock::now() + std::chrono::milliseconds(std::min(ms, kProcTimeoutMaxMs));
    };
    // Between two looks at a child: micro-spin yield first for sub-ms IPC latency, then 1 ms sleep until deadline.
    uint32_t pause_spins = 0;
    const auto pause = [&](Deadline until) {
        if (std::chrono::steady_clock::now() >= until) return false;
        if (pause_spins < 64) {
            ++pause_spins;
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return true;
    };
    try {
        const auto res = [&]() -> CapResources& {
            if (!c.res) c.res = std::make_unique<CapResources>();
            return *c.res;
        };
        const auto proc = [&](uint64_t h) -> ChildProc* {
            const uint64_t slot = cap_handle_slot(h);
            ChildProc* p = c.res && slot >= 1 && slot <= kProcSlots ? &c.res->procs[size_t(slot - 1)] : nullptr;
            return p && p->used && h == cap_handle(p->gen, slot) ? p : nullptr;
        };
        switch (op_id) {
            case kOpProcSpawn: {  // (exe, exe_len, argv, argv_len, env, env_len) -> handle
                if (!in_bounds(c, a[0], a[1], false) || !in_bounds(c, a[2], a[3], false) || !in_bounds(c, a[4], a[5], false)) return fail(c, "cap.buffer_bounds");
                const auto text = [&](size_t k) { return std::string_view(reinterpret_cast<const char*>(ptr(a[k])), size_t(a[k + 1])); };
                if (a[1] == 0 || a[1] > kProcPathMax || text(0).find('\0') != std::string_view::npos) return fail(c, "cap.bad_path");
                if (a[3] > kProcPackMax || a[5] > kProcPackMax) return fail(c, "cap.proc_args");
                const std::vector<std::string> args = split_pack(text(2));
                std::optional<std::vector<std::string>> env;
                if (a[5] != 0) env = a[5] == 1 && *ptr(a[4]) == 0 ? std::vector<std::string>{} : split_pack(text(4));
                if (args.size() > kProcArgsMax || (env && env->size() > kProcArgsMax)) return fail(c, "cap.proc_args");
                for (const std::string& e : env ? *env : std::vector<std::string>{}) {
                    if (e.find('=') == std::string::npos || e.front() == '=') return fail(c, "cap.proc_args");
                }
                auto& T = res().procs;
                const auto it = std::ranges::find_if(T, [](const ChildProc& p) { return !p.used; });
                if (it == T.end()) return fail(c, "cap.handles_exhausted");
                if (const char* e = it->spawn(std::string(text(0)), args, env)) return fail(c, e);
                return cap_handle(it->gen, uint64_t(it - T.begin()) + 1);
            }
            case kOpProcIo: {  // (handle, stream_op, buf, len, timeout_ms)
                const uint64_t what = a[1], len = a[3];
                if (!in_bounds(c, a[2], len, true)) return fail(c, "cap.buffer_bounds");
                ChildProc* p = proc(a[0]);
                if (!p) return fail(c, "cap.bad_handle");
                if (what > kProcIoPoll || (what >= kProcIoCloseStdin && len != 0) || (what == kProcIoWrite && !p->stdin_open())) return fail(c, "cap.proc_stream");
                if (what == kProcIoCloseStdin) {
                    p->close_stdin();
                    return 0;
                }
                if (what != kProcIoPoll && !bytes_ok(len)) return fail(c, "cap.quota_exceeded");
                if (what != kProcIoPoll && len == 0) return 0;
                const Deadline until = deadline_in(a[4]);
                uint64_t done = 0;
                for (;;) {
                    if (tripped()) return fail(c, "cap.watchdog_tripped");
                    if (what == kProcIoPoll) {
                        uint64_t r = p->ended() ? kProcExited : 0;
                        for (int s = 1; s <= 2; ++s) {
                            if (p->stream_open(s) && p->readable(s, 0) != 0) r |= s == 1 ? kProcReadyOut : kProcReadyErr;
                        }
                        if (r != 0 || !pause(until)) return r;
                        continue;
                    }
                    if (what == kProcIoWrite) {
                        const int64_t n = p->write(ptr(a[2]) + done, len - done);
                        if (n < 0) {
                            c.telemetry.io_bytes += done;
                            return fail(c, "cap.io_error");
                        }
                        done += uint64_t(n);
                        if (done < len && (n > 0 || pause(until))) continue;
                        c.telemetry.io_bytes += done;
                        c.telemetry.timed_out = done == 0;
                        return done;
                    }
                    const int s = int(what);
                    int64_t n = p->readable(s, 0);
                    if (n > 0) n = p->read(s, ptr(a[2]), len);
                    else if (n == 0 && pause(until)) continue;
                    else if (n == 0) c.telemetry.timed_out = true;
                    else if (n == ChildProc::kEof) n = 0;
                    if (n < 0) return fail(c, "cap.io_error");
                    if (n == 0 && !c.telemetry.timed_out) p->end_stream(s);
                    c.telemetry.io_bytes += uint64_t(n);
                    return uint64_t(n);
                }
            }
            case kOpProcWait: {  // (handle, timeout_ms, out u64[2]) -> 0
                if (!in_bounds(c, a[2], 16, true)) return fail(c, "cap.buffer_bounds");
                ChildProc* p = proc(a[0]);
                if (!p) return fail(c, "cap.bad_handle");
                const Deadline until = deadline_in(a[1]);
                bool ended = p->ended();
                while (!ended && !tripped() && pause(until)) ended = p->ended();
                const uint64_t st[2] = {ended ? 1u : 0u, ended ? p->exit_code() : 0u};
                std::memcpy(ptr(a[2]), st, sizeof(st));
                return ended ? 0 : fail(c, tripped() ? "cap.watchdog_tripped" : "cap.timeout");
            }
            case kOpProcKill:
            case kOpProcClose: {
                ChildProc* p = proc(a[0]);
                if (!p) return fail(c, "cap.bad_handle");
                if (op_id == kOpProcKill) p->kill();
                else p->close();
                return 0;
            }
            case kOpExecLoad: {  // (image, len, expect, 64) -> handle
                if (!in_bounds(c, a[0], a[1], false) || !in_bounds(c, a[2], a[3], false)) return fail(c, "cap.buffer_bounds");
                if (a[3] != kExecExpectBytes) return fail(c, "cap.exec_expect");
                auto& T = res().execs;
                const auto it = std::ranges::find_if(T, [](const ExecModule& m) { return m.base == nullptr; });
                if (it == T.end()) return fail(c, "cap.handles_exhausted");
                const std::span<const uint8_t> img(ptr(a[0]), size_t(a[1]));
                const auto x = check_exec_image(img, ptr(a[2]));
                if (!x) return fail(c, x.error());
                if (const char* e = map_exec_image(img, *x, *it)) return fail(c, e);
                return cap_handle(it->gen, uint64_t(it - T.begin()) + 1);
            }
            case kOpExecCall: return exec_call(c, a[0], a[1], a[2]);
            case kOpExecFree: {
                const uint64_t slot = cap_handle_slot(a[0]);
                ExecModule* m = c.res && slot >= 1 && slot <= kExecSlots ? &c.res->execs[size_t(slot - 1)] : nullptr;
                if (m == nullptr || m->base == nullptr || a[0] != cap_handle(m->gen, slot)) return fail(c, "cap.bad_handle");
                m->unload();
                return 0;
            }
            // ---- v0.1.2: native graphics window, PCM audio, zero-copy mmap & lock-free atomics ----
            case kOpWinOpen: {  // (title, title_len, width, height, flags) -> handle
                if (!in_bounds(c, a[0], a[1], false)) return fail(c, "cap.buffer_bounds");
                if (a[1] > kWinTitleMax) return fail(c, "cap.win_args");
                auto& T = res().wins;
                const auto it = std::ranges::find_if(T, [](const NativeWindow& w) { return !w.used; });
                if (it == T.end()) return fail(c, "cap.handles_exhausted");
                const std::string_view title(a[1] ? reinterpret_cast<const char*>(ptr(a[0])) : "", size_t(a[1]));
                const uint64_t flags = a[4] | (P.win_force_headless ? 1ull : 0ull);
                if (a[2] == 0 || a[3] == 0 || a[2] > kWinMaxDim || a[3] > kWinMaxDim) return fail(c, "cap.win_args");
                if (const char* e = it->open(title, uint32_t(a[2]), uint32_t(a[3]), flags,
                                             P.win_seed_events.empty() ? nullptr : &P.win_seed_events)) {
                    return fail(c, e);
                }
                return cap_handle(it->gen, uint64_t(it - T.begin()) + 1);
            }
            case kOpWinPresent: {  // (handle, pixels:u32[], pixel_count) -> frame_count
                const uint64_t slot = cap_handle_slot(a[0]);
                NativeWindow* w = c.res && slot >= 1 && slot <= kWinSlots ? &c.res->wins[size_t(slot - 1)] : nullptr;
                if (w == nullptr || !w->used || a[0] != cap_handle(w->gen, slot)) return fail(c, "cap.bad_handle");
                const uint64_t req_pixels = uint64_t(w->width) * uint64_t(w->height);
                if (a[2] < req_pixels) return fail(c, "cap.buffer_bounds");
                if (a[2] > kWinMaxPixels || a[2] > (std::numeric_limits<uint64_t>::max() >> 2)) return fail(c, "cap.win_args");
                const uint64_t nbytes = a[2] << 2;
                if (!in_bounds(c, a[1], nbytes, false)) return fail(c, "cap.buffer_bounds");
                if (!bytes_ok(nbytes)) return fail(c, "cap.quota_exceeded");
                const uint64_t fc = w->present(reinterpret_cast<const uint32_t*>(uintptr_t(a[1])), a[2]);
                c.telemetry.io_bytes += nbytes;
                ++c.telemetry.win_frames;
                c.telemetry.win_last_frame_hash = w->last_frame_hash;
                return fc;
            }
            case kOpWinPollEvent: {  // (handle, out u64[4]) -> 0 none | 1 event | 2 closed
                if (!in_bounds(c, a[1], 32, true)) return fail(c, "cap.buffer_bounds");
                const uint64_t slot = cap_handle_slot(a[0]);
                NativeWindow* w = c.res && slot >= 1 && slot <= kWinSlots ? &c.res->wins[size_t(slot - 1)] : nullptr;
                if (w == nullptr || !w->used || a[0] != cap_handle(w->gen, slot)) return fail(c, "cap.bad_handle");
                uint64_t ev[4]{};
                const uint64_t st = w->poll_event(ev);
                std::memcpy(ptr(a[1]), ev, sizeof(ev));
                return st;
            }
            case kOpWinClose: {  // (handle) -> 0
                const uint64_t slot = cap_handle_slot(a[0]);
                NativeWindow* w = c.res && slot >= 1 && slot <= kWinSlots ? &c.res->wins[size_t(slot - 1)] : nullptr;
                if (w == nullptr || !w->used || a[0] != cap_handle(w->gen, slot)) return fail(c, "cap.bad_handle");
                w->close();
                return 0;
            }
            case kOpWinAudioWrite: {  // (handle, samples:i16[], sample_count) -> samples_written
                const uint64_t slot = cap_handle_slot(a[0]);
                NativeWindow* w = c.res && slot >= 1 && slot <= kWinSlots ? &c.res->wins[size_t(slot - 1)] : nullptr;
                if (w == nullptr || !w->used || a[0] != cap_handle(w->gen, slot)) return fail(c, "cap.bad_handle");
                if (a[2] > (std::numeric_limits<uint64_t>::max() >> 1)) return fail(c, "cap.win_args");
                const uint64_t nbytes = a[2] << 1;
                if (!in_bounds(c, a[1], nbytes, false)) return fail(c, "cap.buffer_bounds");
                if (!bytes_ok(nbytes)) return fail(c, "cap.quota_exceeded");
                const uint64_t written = w->write_audio(reinterpret_cast<const int16_t*>(uintptr_t(a[1])), a[2]);
                c.telemetry.io_bytes += nbytes;
                c.telemetry.win_audio_samples += written;
                return written;
            }
            case kOpMmapOpenRo: {  // (path, path_len) -> handle (policy-aware read-only mmap)
                if (!in_bounds(c, a[0], a[1], false)) return fail(c, "cap.buffer_bounds");
                if (a[1] == 0 || a[1] > 4096) return fail(c, "cap.bad_path");
                const std::string_view rel(reinterpret_cast<const char*>(ptr(a[0])), size_t(a[1]));
                SandboxFs::Result<OsFd> fd = [&]() {
                    if (!P.fs_sandbox_root.empty()) {
                        SandboxFs sf(P.fs_sandbox_root, rel);
                        return sf.open(SandboxFs::Open{.read = true});
                    }
                    return open_unconfined_ro(rel);
                }();
                if (!fd) return fail(c, fd.error());
                auto& T = res().mmaps;
                const auto it = std::ranges::find_if(T, [](const MmapView& m) { return !m.used; });
                if (it == T.end()) return fail(c, "cap.handles_exhausted");
                if (const char* e = it->open_from_fd(std::move(*fd))) return fail(c, e);
                return cap_handle(it->gen, uint64_t(it - T.begin()) + 1);
            }
            case kOpMmapSize: {  // (handle) -> file_size_bytes
                const uint64_t slot = cap_handle_slot(a[0]);
                const MmapView* m = c.res && slot >= 1 && slot <= kMmapSlots ? &c.res->mmaps[size_t(slot - 1)] : nullptr;
                if (m == nullptr || !m->used || a[0] != cap_handle(m->gen, slot)) return fail(c, "cap.bad_handle");
                return m->size;
            }
            case kOpMmapRead: {  // (handle, offset, out, len) -> bytes_read
                if (!in_bounds(c, a[2], a[3], true)) return fail(c, "cap.buffer_bounds");
                const uint64_t slot = cap_handle_slot(a[0]);
                const MmapView* m = c.res && slot >= 1 && slot <= kMmapSlots ? &c.res->mmaps[size_t(slot - 1)] : nullptr;
                if (m == nullptr || !m->used || a[0] != cap_handle(m->gen, slot)) return fail(c, "cap.bad_handle");
                const uint64_t off = a[1], len = a[3];
                if (off >= m->size || len == 0) return 0;
                const uint64_t avail = m->size - off;
                const uint64_t take = std::min(len, avail);
                if (!bytes_ok(take)) return fail(c, "cap.quota_exceeded");
                if (take != 0 && m->base != nullptr) std::memcpy(ptr(a[2]), m->base + off, size_t(take));
                c.telemetry.io_bytes += take;
                return take;
            }
            case kOpMmapClose: {  // (handle) -> 0
                const uint64_t slot = cap_handle_slot(a[0]);
                MmapView* m = c.res && slot >= 1 && slot <= kMmapSlots ? &c.res->mmaps[size_t(slot - 1)] : nullptr;
                if (m == nullptr || !m->used || a[0] != cap_handle(m->gen, slot)) return fail(c, "cap.bad_handle");
                m->close();
                return 0;
            }
            case kOpAtomicAdd: {  // (buf, off_bytes, delta) -> prev_u64
                if ((a[1] & 7u) != 0) return fail(c, "cap.atomic_align");
                if (!slice_in_bounds(c, a[0], a[1], 8, true)) return fail(c, "cap.buffer_bounds");
                if (((a[0] + a[1]) & 7u) != 0) return fail(c, "cap.atomic_align");
                std::atomic_ref<uint64_t> cell(*reinterpret_cast<uint64_t*>(uintptr_t(a[0] + a[1])));
                return cell.fetch_add(a[2], std::memory_order_seq_cst);
            }
            case kOpAtomicCas: {  // (buf, off_bytes, expected, desired) -> prev_u64
                if ((a[1] & 7u) != 0) return fail(c, "cap.atomic_align");
                if (!slice_in_bounds(c, a[0], a[1], 8, true)) return fail(c, "cap.buffer_bounds");
                if (((a[0] + a[1]) & 7u) != 0) return fail(c, "cap.atomic_align");
                std::atomic_ref<uint64_t> cell(*reinterpret_cast<uint64_t*>(uintptr_t(a[0] + a[1])));
                uint64_t exp = a[2];
                (void)cell.compare_exchange_strong(exp, a[3], std::memory_order_seq_cst);
                return exp;
            }
            // ---- v0.1.4: zero-trust host-to-GPU capability bridge (JOT-PTX-CERT/1 gated) ----
            case kOpGpuInfo: {  // (out_u64x4) -> 0
                if (!in_bounds(c, a[0], 32, true)) return fail(c, "cap.buffer_bounds");
                const uint64_t live_bytes = c.res ? c.res->gpu_bytes : 0;
                const uint64_t info[4] = {0, live_bytes, kGpuMaxBufBytes, c.telemetry.gpu_dispatches};
                std::memcpy(ptr(a[0]), info, 32);
                return 0;
            }
            case kOpGpuAlloc: {  // (bytes) -> handle
                if (a[0] == 0 || a[0] > kGpuMaxBufBytes) return fail(c, "cap.gpu_args");
                auto& R = res();
                if (a[0] > kGpuMaxTotalBytes - R.gpu_bytes) return fail(c, "cap.quota_exceeded");
                const auto it = std::ranges::find_if(R.gpu_bufs, [](const GpuBuffer& g) { return !g.used; });
                if (it == R.gpu_bufs.end()) return fail(c, "cap.handles_exhausted");
                it->bytes.assign(size_t(a[0]), 0);
                it->used = true;
                R.gpu_bytes += a[0];
                return cap_handle(it->gen, uint64_t(it - R.gpu_bufs.begin()) + 1);
            }
            case kOpGpuUpload: {  // (handle, dst_off, src_buf, len) -> bytes_uploaded
                if (!in_bounds(c, a[2], a[3], false)) return fail(c, "cap.buffer_bounds");
                const uint64_t slot = cap_handle_slot(a[0]);
                GpuBuffer* g = c.res && slot >= 1 && slot <= kGpuBufSlots ? &c.res->gpu_bufs[size_t(slot - 1)] : nullptr;
                if (g == nullptr || !g->used || a[0] != cap_handle(g->gen, slot)) return fail(c, "cap.bad_handle");
                if (a[1] > g->bytes.size() || a[3] > g->bytes.size() - a[1]) return fail(c, "cap.buffer_bounds");
                if (!bytes_ok(a[3])) return fail(c, "cap.quota_exceeded");
                if (a[3] != 0) std::memcpy(g->bytes.data() + a[1], ptr(a[2]), size_t(a[3]));
                c.telemetry.io_bytes += a[3];
                return a[3];
            }
            case kOpGpuDownload: {  // (handle, src_off, dst_buf, len) -> bytes_downloaded
                if (!in_bounds(c, a[2], a[3], true)) return fail(c, "cap.buffer_bounds");
                const uint64_t slot = cap_handle_slot(a[0]);
                const GpuBuffer* g = c.res && slot >= 1 && slot <= kGpuBufSlots ? &c.res->gpu_bufs[size_t(slot - 1)] : nullptr;
                if (g == nullptr || !g->used || a[0] != cap_handle(g->gen, slot)) return fail(c, "cap.bad_handle");
                if (a[1] > g->bytes.size() || a[3] > g->bytes.size() - a[1]) return fail(c, "cap.buffer_bounds");
                if (!bytes_ok(a[3])) return fail(c, "cap.quota_exceeded");
                if (a[3] != 0) std::memcpy(ptr(a[2]), g->bytes.data() + a[1], size_t(a[3]));
                c.telemetry.io_bytes += a[3];
                return a[3];
            }
            case kOpGpuFree: {  // (handle) -> 0
                const uint64_t slot = cap_handle_slot(a[0]);
                GpuBuffer* g = c.res && slot >= 1 && slot <= kGpuBufSlots ? &c.res->gpu_bufs[size_t(slot - 1)] : nullptr;
                if (g == nullptr || !g->used || a[0] != cap_handle(g->gen, slot)) return fail(c, "cap.bad_handle");
                c.res->gpu_bytes -= g->bytes.size();
                g->free_slot();
                return 0;
            }
            case kOpGpuDispatchPtx: {  // (ptx_buf, ptx_len, args_buf, arg_count, grid_packed, block_packed) -> total_threads
                if (!in_bounds(c, a[0], a[1], false)) return fail(c, "cap.buffer_bounds");
                if (a[3] > kGpuMaxArgs) return fail(c, "cap.gpu_args");
                if (!in_bounds(c, a[2], a[3] << 4, false)) return fail(c, "cap.buffer_bounds");
                auto& R = res();
                const std::string_view ptx(reinterpret_cast<const char*>(ptr(a[0])), size_t(a[1]));
                const auto dr = gpu_dispatch_certified_ptx(ptx, ptr(a[2]), a[3], a[4], a[5], R.gpu_bufs);
                if (!dr.ok) return fail(c, dr.err ? dr.err : "cap.gpu_trap");
                ++c.telemetry.gpu_dispatches;
                c.telemetry.gpu_threads += dr.threads;
                return dr.threads;
            }
            // ---- v0.5.3 (G-1): pre-loaded PTX module, low-overhead launch, sync, memset32, unload ----
            case kOpGpuLoadPtx: {  // (ptx_buf, ptx_len) -> mod_handle
                if (!in_bounds(c, a[0], a[1], false)) return fail(c, "cap.buffer_bounds");
                auto& R = res();
                const std::string_view ptx(reinterpret_cast<const char*>(ptr(a[0])), size_t(a[1]));
                const auto lr = gpu_load_certified_ptx(ptx, R.gpu_mods);
                if (!lr.ok) return fail(c, lr.err ? lr.err : "cap.gpu_cert_denied");
                return lr.handle;
            }
            case kOpGpuLaunch: {  // (mod_handle, args_buf, arg_count, grid_packed, block_packed) -> total_threads
                if (a[2] > kGpuMaxArgs) return fail(c, "cap.gpu_args");
                if (!in_bounds(c, a[1], a[2] << 4, false)) return fail(c, "cap.buffer_bounds");
                const uint64_t slot = cap_handle_slot(a[0]);
                const GpuModule* m = c.res && slot >= 1 && slot <= kGpuModSlots ? &c.res->gpu_mods[size_t(slot - 1)] : nullptr;
                if (m == nullptr || !m->used || a[0] != cap_handle(m->gen, slot)) return fail(c, "cap.bad_handle");
                auto& R = res();
                const auto dr = gpu_launch_certified_module(*m, ptr(a[1]), a[2], a[3], a[4], R.gpu_bufs);
                if (!dr.ok) return fail(c, dr.err ? dr.err : "cap.gpu_trap");
                ++c.telemetry.gpu_dispatches;
                c.telemetry.gpu_threads += dr.threads;
                return dr.threads;
            }
            case kOpGpuSync: {  // () -> 0
                return 0;
            }
            case kOpGpuMemset32: {  // (handle, off_bytes, val_u32, count) -> count
                const uint64_t slot = cap_handle_slot(a[0]);
                GpuBuffer* g = c.res && slot >= 1 && slot <= kGpuBufSlots ? &c.res->gpu_bufs[size_t(slot - 1)] : nullptr;
                if (g == nullptr || !g->used || a[0] != cap_handle(g->gen, slot)) return fail(c, "cap.bad_handle");
                if ((a[1] & 3u) != 0 || a[1] > g->bytes.size() || a[3] > (g->bytes.size() - a[1]) / 4u) {
                    return fail(c, "cap.buffer_bounds");
                }
                const uint32_t v32 = uint32_t(a[2] & 0xFFFFFFFFu);
                for (uint64_t i = 0; i < a[3]; ++i) {
                    std::memcpy(g->bytes.data() + a[1] + i * 4u, &v32, 4);
                }
                return a[3];
            }
            case kOpGpuUnload: {  // (mod_handle) -> 0
                const uint64_t slot = cap_handle_slot(a[0]);
                GpuModule* m = c.res && slot >= 1 && slot <= kGpuModSlots ? &c.res->gpu_mods[size_t(slot - 1)] : nullptr;
                if (m == nullptr || !m->used || a[0] != cap_handle(m->gen, slot)) return fail(c, "cap.bad_handle");
                m->unload_slot();
                return 0;
            }
            // ---- v0.2.8: zero-libc kernel async I/O ring (Linux io_uring / Windows IOCP) ----
            case kOpIoRingOpen: {  // (entries) -> ring_handle
                if (a[0] == 0 || a[0] > cap_detail::kIoRingMaxEntries) return fail(c, "cap.io_ring_args");
                auto& T = res().io_rings;
                const auto it = std::ranges::find_if(T, [](const cap_detail::IoRingSlot& r) { return !r.used; });
                if (it == T.end()) return fail(c, "cap.handles_exhausted");
                if (!it->open(uint32_t(a[0]))) return fail(c, "cap.io_error");
                c.telemetry.io_ring_backend = uint8_t(it->backend);
                return cap_handle(it->gen, uint64_t(it - T.begin()) + 1);
            }
            case kOpIoRingSubmitRead:
            case kOpIoRingSubmitWrite: {  // (ring, fd, buf, len, offset, tag) -> 1
                const bool is_wr = (op_id == kOpIoRingSubmitWrite);
                if (!in_bounds(c, a[2], a[3], !is_wr)) return fail(c, "cap.buffer_bounds");
                if (a[3] > 0x40000000ULL) return fail(c, "cap.io_ring_args");
                const uint64_t rslot = cap_handle_slot(a[0]);
                cap_detail::IoRingSlot* ring =
                    c.res && rslot >= 1 && rslot <= cap_detail::kIoRingSlots ? &c.res->io_rings[size_t(rslot - 1)] : nullptr;
                if (ring == nullptr || !ring->used || a[0] != cap_handle(ring->gen, rslot)) return fail(c, "cap.bad_handle");
                const uint64_t fslot = cap_handle_slot(a[1]);
                CapResources::File* f =
                    c.res && fslot >= 1 && fslot <= kCapHandleSlots ? &c.res->files[size_t(fslot - 1)] : nullptr;
                if (f == nullptr || f->h == CapResources::kNoFile || a[1] != cap_handle(f->gen, fslot) ||
                    (is_wr ? !(f->flags & kFsOpenWrite) : !(f->flags & kFsOpenRead))) {
                    return fail(c, "cap.bad_handle");
                }
                if (!bytes_ok(a[3])) return fail(c, "cap.quota_exceeded");
                if (!ring->submit_rw(f->h, (f->flags & kFsOpenRead) != 0, (f->flags & kFsOpenWrite) != 0,
                                     ptr(a[2]), uint32_t(a[3]), a[4], a[5], is_wr)) {
                    return fail(c, "cap.io_ring_full");
                }
                c.telemetry.io_bytes += a[3];
                ++c.telemetry.io_ring_ops;
                return 1;
            }
            case kOpIoRingWait: {  // (ring, out_events_u64x2, max_events, min_complete, timeout_ms) -> completed_count
                if (a[2] == 0 || a[2] > cap_detail::kIoRingMaxEntries) return fail(c, "cap.io_ring_args");
                if (!in_bounds(c, a[1], a[2] << 4, true)) return fail(c, "cap.buffer_bounds");
                const uint64_t rslot = cap_handle_slot(a[0]);
                cap_detail::IoRingSlot* ring =
                    c.res && rslot >= 1 && rslot <= cap_detail::kIoRingSlots ? &c.res->io_rings[size_t(rslot - 1)] : nullptr;
                if (ring == nullptr || !ring->used || a[0] != cap_handle(ring->gen, rslot)) return fail(c, "cap.bad_handle");
                const uint32_t tms = uint32_t(std::min<uint64_t>(a[4], 60000ULL));
                const uint32_t got = ring->wait(reinterpret_cast<cap_detail::IoRingEvent*>(ptr(a[1])),
                                                uint32_t(a[2]), uint32_t(std::min<uint64_t>(a[3], a[2])), tms);
                return uint64_t(got);
            }
            case kOpIoRingClose: {  // (ring) -> 0
                const uint64_t rslot = cap_handle_slot(a[0]);
                cap_detail::IoRingSlot* ring =
                    c.res && rslot >= 1 && rslot <= cap_detail::kIoRingSlots ? &c.res->io_rings[size_t(rslot - 1)] : nullptr;
                if (ring == nullptr || !ring->used || a[0] != cap_handle(ring->gen, rslot)) return fail(c, "cap.bad_handle");
                ring->close();
                return 0;
            }
            // ---- v0.3.1: fixed-buffer zero-copy registration (Linux IORING_REGISTER_BUFFERS / Windows IOCP pre-pinned) ----
            case kOpIoRingRegisterBuf: {  // (ring, buf, len) -> buf_idx
                if (a[2] == 0 || a[2] > 0x40000000ULL) return fail(c, "cap.io_ring_args");
                if (!in_bounds(c, a[1], a[2], true)) return fail(c, "cap.buffer_bounds");
                const uint64_t rslot = cap_handle_slot(a[0]);
                cap_detail::IoRingSlot* ring =
                    c.res && rslot >= 1 && rslot <= cap_detail::kIoRingSlots ? &c.res->io_rings[size_t(rslot - 1)] : nullptr;
                if (ring == nullptr || !ring->used || a[0] != cap_handle(ring->gen, rslot)) return fail(c, "cap.bad_handle");
                const int32_t idx = ring->register_buf(ptr(a[1]), uint32_t(a[2]));
                if (idx < 0) return fail(c, "cap.io_ring_full");
                c.telemetry.io_ring_fixed_registered = ring->fixed_kernel_registered;
                return uint64_t(idx);
            }
            case kOpIoRingSubmitFixedRead:
            case kOpIoRingSubmitFixedWrite: {  // (ring, fd, buf_idx, len, offset, tag) -> 1
                const bool is_wr = (op_id == kOpIoRingSubmitFixedWrite);
                if (a[2] >= cap_detail::kIoRingMaxRegBufs || a[3] > 0x40000000ULL) return fail(c, "cap.io_ring_args");
                const uint64_t rslot = cap_handle_slot(a[0]);
                cap_detail::IoRingSlot* ring =
                    c.res && rslot >= 1 && rslot <= cap_detail::kIoRingSlots ? &c.res->io_rings[size_t(rslot - 1)] : nullptr;
                if (ring == nullptr || !ring->used || a[0] != cap_handle(ring->gen, rslot)) return fail(c, "cap.bad_handle");
                if (a[2] >= ring->reg_buf_count || a[3] > ring->reg_bufs[size_t(a[2])].len) return fail(c, "cap.buffer_bounds");
                const uint64_t fslot = cap_handle_slot(a[1]);
                CapResources::File* f =
                    c.res && fslot >= 1 && fslot <= kCapHandleSlots ? &c.res->files[size_t(fslot - 1)] : nullptr;
                if (f == nullptr || f->h == CapResources::kNoFile || a[1] != cap_handle(f->gen, fslot) ||
                    (is_wr ? !(f->flags & kFsOpenWrite) : !(f->flags & kFsOpenRead))) {
                    return fail(c, "cap.bad_handle");
                }
                if (!ring->submit_fixed(f->h, (f->flags & kFsOpenRead) != 0, (f->flags & kFsOpenWrite) != 0,
                                        uint32_t(a[2]), uint32_t(a[3]), a[4], a[5], is_wr)) {
                    return fail(c, "cap.io_ring_full");
                }
                c.telemetry.io_bytes += a[3];
                ++c.telemetry.io_ring_ops;
                ++c.telemetry.io_ring_fixed_ops;
                return 1;
            }
            // ---- v0.4.8: dynamic native library FFI (@cap.grant(ffi), explicit untrusted boundary) -----------------
            case kOpFfiOpen: {  // (Path, path_len) -> lib_handle
                if (a[1] == 0 || a[1] > kProcPathMax) return fail(c, "cap.bad_path");
                if (!in_bounds(c, a[0], a[1], false)) return fail(c, "cap.buffer_bounds");
                std::string path(reinterpret_cast<const char*>(uintptr_t(a[0])), size_t(a[1]));
                if (path.find('\0') != std::string::npos) return fail(c, "cap.bad_path");
                CapResources& R = res();
                std::string open_path = path;
                if (!P.fs_sandbox_root.empty()) {
                    std::u8string u8(path.size(), u8'\0');
                    std::memcpy(u8.data(), path.data(), path.size());
                    const std::filesystem::path rel(u8);
                    if (rel.is_absolute()) return fail(c, "cap.sandbox_denied");
                    for (const auto& comp : rel) {
                        if (comp == "..") return fail(c, "cap.sandbox_denied");
                    }
                    const std::filesystem::path cand = P.fs_sandbox_root / rel;
                    std::error_code ec;
                    if (std::filesystem::exists(cand, ec)) {
                        const std::u8string cu8 = cand.u8string();
                        open_path.assign(reinterpret_cast<const char*>(cu8.data()), cu8.size());
                    }
                }
                void* h = nullptr;
#ifdef _WIN32
                const int wn = MultiByteToWideChar(CP_UTF8, 0, open_path.data(), int(open_path.size()), nullptr, 0);
                if (wn > 0) {
                    std::wstring wpath(size_t(wn), L'\0');
                    MultiByteToWideChar(CP_UTF8, 0, open_path.data(), int(open_path.size()), wpath.data(), wn);
                    h = static_cast<void*>(LoadLibraryW(wpath.c_str()));
                }
#else
                h = ::dlopen(open_path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
                if (h == nullptr) return fail(c, "cap.ffi_denied");
                // v0.5.1 (C-2): deduplicate already-open library handle to prevent slot exhaustion on repeated cap.ffi_open
                for (size_t i = 0; i < kFfiLibSlots; ++i) {
                    if (R.ffi_libs[i].h == h) {
#ifdef _WIN32
                        FreeLibrary(static_cast<HMODULE>(h));
#else
                        ::dlclose(h);
#endif
                        return cap_handle(R.ffi_libs[i].gen, uint64_t(i + 1));
                    }
                }
                size_t free_i = kFfiLibSlots;
                for (size_t i = 0; i < kFfiLibSlots; ++i) {
                    if (R.ffi_libs[i].h == nullptr) {
                        free_i = i;
                        break;
                    }
                }
                if (free_i == kFfiLibSlots) {
#ifdef _WIN32
                    FreeLibrary(static_cast<HMODULE>(h));
#else
                    ::dlclose(h);
#endif
                    return fail(c, "cap.handles_exhausted");
                }
                R.ffi_libs[free_i].h = h;
                return cap_handle(R.ffi_libs[free_i].gen, uint64_t(free_i + 1));
            }
            case kOpFfiSym: {  // (lib_handle, Sym, sym_len) -> sym_handle
                if (a[2] == 0 || a[2] > kFfiSymNameMax) return fail(c, "cap.invalid_arg");
                if (!in_bounds(c, a[1], a[2], false)) return fail(c, "cap.buffer_bounds");
                const uint64_t lslot = cap_handle_slot(a[0]);
                CapResources::FfiLib* lib =
                    c.res && lslot >= 1 && lslot <= kFfiLibSlots ? &c.res->ffi_libs[size_t(lslot - 1)] : nullptr;
                if (lib == nullptr || lib->h == nullptr || a[0] != cap_handle(lib->gen, lslot)) return fail(c, "cap.bad_handle");
                std::string name(reinterpret_cast<const char*>(uintptr_t(a[1])), size_t(a[2]));
                if (name.find('\0') != std::string::npos) return fail(c, "cap.invalid_arg");
                FfiFn fn = nullptr;
#ifdef _WIN32
                FARPROC p = GetProcAddress(static_cast<HMODULE>(lib->h), name.c_str());
                std::memcpy(&fn, &p, sizeof(fn));
#else
                void* p = ::dlsym(lib->h, name.c_str());
                std::memcpy(&fn, &p, sizeof(fn));
#endif
                if (fn == nullptr) return fail(c, "cap.ffi_denied");
                // v0.5.0 (P-3): deduplicate existing live (lib_slot, lib_gen, fn) entries so repeated lookups consume 0 extra slots
                for (size_t i = 0; i < kFfiSymSlots; ++i) {
                    const auto& e = c.res->ffi_syms[i];
                    if (e.fn == fn && e.lib_slot == uint32_t(lslot) && e.lib_gen == lib->gen) {
                        return cap_handle(e.gen, uint64_t(i + 1));
                    }
                }
                size_t free_i = kFfiSymSlots;
                for (size_t i = 0; i < kFfiSymSlots; ++i) {
                    if (c.res->ffi_syms[i].fn == nullptr) {
                        free_i = i;
                        break;
                    }
                }
                if (free_i == kFfiSymSlots) return fail(c, "cap.handles_exhausted");
                auto& s = c.res->ffi_syms[free_i];
                s.fn = fn;
                s.lib_slot = uint32_t(lslot);
                s.lib_gen = lib->gen;
                return cap_handle(s.gen, uint64_t(free_i + 1));
            }
            case kOpFfiCallU64: {  // (sym_handle, a0, a1, a2, a3) -> u64
                const uint64_t sslot = cap_handle_slot(a[0]);
                CapResources::FfiSym* sym =
                    c.res && sslot >= 1 && sslot <= kFfiSymSlots ? &c.res->ffi_syms[size_t(sslot - 1)] : nullptr;
                if (sym == nullptr || sym->fn == nullptr || a[0] != cap_handle(sym->gen, sslot)) return fail(c, "cap.bad_handle");
                if (sym->lib_slot < 1 || sym->lib_slot > kFfiLibSlots) return fail(c, "cap.bad_handle");
                const CapResources::FfiLib& lib = c.res->ffi_libs[size_t(sym->lib_slot - 1)];
                if (lib.h == nullptr || lib.gen != sym->lib_gen) return fail(c, "cap.bad_handle");
                const FfiScope closed;
                return sym->fn(a[1], a[2], a[3], a[4]);
            }
            case kOpFfiClose: {  // (lib_handle) -> 0
                const uint64_t lslot = cap_handle_slot(a[0]);
                CapResources::FfiLib* lib =
                    c.res && lslot >= 1 && lslot <= kFfiLibSlots ? &c.res->ffi_libs[size_t(lslot - 1)] : nullptr;
                if (lib == nullptr || lib->h == nullptr || a[0] != cap_handle(lib->gen, lslot)) return fail(c, "cap.bad_handle");
                const uint64_t closing_gen = lib->gen;
                for (CapResources::FfiSym& s : c.res->ffi_syms) {
                    if (s.fn != nullptr && s.lib_slot == uint32_t(lslot) && s.lib_gen == closing_gen) {
                        s.fn = nullptr;
                        s.lib_slot = 0;
                        s.lib_gen = 0;
                        ++s.gen;
                    }
                }
#ifdef _WIN32
                FreeLibrary(static_cast<HMODULE>(lib->h));
#else
                ::dlclose(lib->h);
#endif
                lib->h = nullptr;
                ++lib->gen;
                return 0;
            }
            // ---- v0.4.12: practical external FFI (12 mixed int/f64/ptr args, checked region ptr, C ABI callbacks, fn ptr call)
            case kOpFfiCallEx:
            case kOpFfiCallPtr: {  // (sym_or_ptr, Args:region<u64, N>, argc, fp_mask) -> u64
                if (a[2] > kFfiMaxArgs) return fail(c, "cap.invalid_arg");
                if (!in_bounds(c, a[1], a[2] << 3, false)) return fail(c, "cap.buffer_bounds");
                void* target = nullptr;
                if (op_id == kOpFfiCallEx) {
                    const uint64_t sslot = cap_handle_slot(a[0]);
                    CapResources::FfiSym* sym =
                        c.res && sslot >= 1 && sslot <= kFfiSymSlots ? &c.res->ffi_syms[size_t(sslot - 1)] : nullptr;
                    if (sym == nullptr || sym->fn == nullptr || a[0] != cap_handle(sym->gen, sslot)) return fail(c, "cap.bad_handle");
                    if (sym->lib_slot < 1 || sym->lib_slot > kFfiLibSlots) return fail(c, "cap.bad_handle");
                    const CapResources::FfiLib& lib = c.res->ffi_libs[size_t(sym->lib_slot - 1)];
                    if (lib.h == nullptr || lib.gen != sym->lib_gen) return fail(c, "cap.bad_handle");
                    std::memcpy(&target, &sym->fn, sizeof(target));
                } else {
                    if (a[0] == 0) return fail(c, "cap.invalid_arg");
                    target = reinterpret_cast<void*>(uintptr_t(a[0]));
                }
                uint64_t argv[kFfiMaxArgs]{};
                if (a[2] != 0) std::memcpy(argv, ptr(a[1]), size_t(a[2] << 3));
                const uint64_t fp_mask = a[3];
                const bool ret_fp = (fp_mask >> 63) != 0;
                const auto as_f64 = [](uint64_t bits) noexcept -> double {
                    double d = 0.0;
                    std::memcpy(&d, &bits, sizeof(d));
                    return d;
                };
                const auto from_f64 = [](double d) noexcept -> uint64_t {
                    uint64_t bits = 0;
                    std::memcpy(&bits, &d, sizeof(bits));
                    return bits;
                };
                const FfiScope closed;
#ifdef _WIN32
                // Win64 ABI: slots 0..3 use (rcx/xmm0..r9/xmm3); slots 4..11 are raw 8-byte stack slots regardless of int/f64.
                auto invoke_w64 = [&]<typename R, typename T0, typename T1, typename T2, typename T3>(T0 v0, T1 v1, T2 v2, T3 v3) -> uint64_t {
                    using Fn = R (*)(T0, T1, T2, T3, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
                    Fn fn = nullptr;
                    std::memcpy(&fn, &target, sizeof(fn));
                    const R r = fn(v0, v1, v2, v3, argv[4], argv[5], argv[6], argv[7], argv[8], argv[9], argv[10], argv[11]);
                    if constexpr (std::is_same_v<R, double>) return from_f64(r);
                    else return r;
                };
                auto dispatch_w64 = [&]<typename R>() -> uint64_t {
                    switch (fp_mask & 0xFu) {
                        case 0x0: return invoke_w64.template operator()<R>(argv[0], argv[1], argv[2], argv[3]);
                        case 0x1: return invoke_w64.template operator()<R>(as_f64(argv[0]), argv[1], argv[2], argv[3]);
                        case 0x2: return invoke_w64.template operator()<R>(argv[0], as_f64(argv[1]), argv[2], argv[3]);
                        case 0x3: return invoke_w64.template operator()<R>(as_f64(argv[0]), as_f64(argv[1]), argv[2], argv[3]);
                        case 0x4: return invoke_w64.template operator()<R>(argv[0], argv[1], as_f64(argv[2]), argv[3]);
                        case 0x5: return invoke_w64.template operator()<R>(as_f64(argv[0]), argv[1], as_f64(argv[2]), argv[3]);
                        case 0x6: return invoke_w64.template operator()<R>(argv[0], as_f64(argv[1]), as_f64(argv[2]), argv[3]);
                        case 0x7: return invoke_w64.template operator()<R>(as_f64(argv[0]), as_f64(argv[1]), as_f64(argv[2]), argv[3]);
                        case 0x8: return invoke_w64.template operator()<R>(argv[0], argv[1], argv[2], as_f64(argv[3]));
                        case 0x9: return invoke_w64.template operator()<R>(as_f64(argv[0]), argv[1], argv[2], as_f64(argv[3]));
                        case 0xA: return invoke_w64.template operator()<R>(argv[0], as_f64(argv[1]), argv[2], as_f64(argv[3]));
                        case 0xB: return invoke_w64.template operator()<R>(as_f64(argv[0]), as_f64(argv[1]), argv[2], as_f64(argv[3]));
                        case 0xC: return invoke_w64.template operator()<R>(argv[0], argv[1], as_f64(argv[2]), as_f64(argv[3]));
                        case 0xD: return invoke_w64.template operator()<R>(as_f64(argv[0]), argv[1], as_f64(argv[2]), as_f64(argv[3]));
                        case 0xE: return invoke_w64.template operator()<R>(argv[0], as_f64(argv[1]), as_f64(argv[2]), as_f64(argv[3]));
                        default:  return invoke_w64.template operator()<R>(as_f64(argv[0]), as_f64(argv[1]), as_f64(argv[2]), as_f64(argv[3]));
                    }
                };
                return ret_fp ? dispatch_w64.template operator()<double>() : dispatch_w64.template operator()<uint64_t>();
#else
                // SysV AMD64 ABI: up to 6 integer regs (rdi..r9), up to 8 FP regs (xmm0..xmm7), remaining args on stack in order.
                uint64_t gp[6]{}, stk[6]{};
                double fp[8]{};
                size_t ni = 0, nf = 0, ns = 0;
                for (uint64_t k = 0; k < a[2]; ++k) {
                    if (((fp_mask >> k) & 1u) != 0) {
                        if (nf < 8) fp[nf++] = as_f64(argv[k]);
                        else if (ns < 6) stk[ns++] = argv[k];
                    } else {
                        if (ni < 6) gp[ni++] = argv[k];
                        else if (ns < 6) stk[ns++] = argv[k];
                    }
                }
                if (ret_fp) {
                    using FnD = double (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                           double, double, double, double, double, double, double, double,
                                           uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
                    FnD fn = nullptr;
                    std::memcpy(&fn, &target, sizeof(fn));
                    return from_f64(fn(gp[0], gp[1], gp[2], gp[3], gp[4], gp[5],
                                       fp[0], fp[1], fp[2], fp[3], fp[4], fp[5], fp[6], fp[7],
                                       stk[0], stk[1], stk[2], stk[3], stk[4], stk[5]));
                }
                using FnU = uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                         double, double, double, double, double, double, double, double,
                                         uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
                FnU fn = nullptr;
                std::memcpy(&fn, &target, sizeof(fn));
                return fn(gp[0], gp[1], gp[2], gp[3], gp[4], gp[5],
                          fp[0], fp[1], fp[2], fp[3], fp[4], fp[5], fp[6], fp[7],
                          stk[0], stk[1], stk[2], stk[3], stk[4], stk[5]);
#endif
            }
            case kOpFfiRegionPtr: {  // (Buf:region_mut, byte_off, byte_len) -> checked host ptr u64
                if (a[1] > std::numeric_limits<uint64_t>::max() - a[2]) return fail(c, "cap.buffer_bounds");
                const uint64_t end_off = a[1] + a[2];
                if (end_off == 0) {
                    if (!in_bounds(c, a[0], 1, true)) return fail(c, "cap.buffer_bounds");
                } else if (!in_bounds(c, a[0], end_off, true)) {
                    return fail(c, "cap.buffer_bounds");
                }
                if (a[0] > std::numeric_limits<uint64_t>::max() - a[1]) return fail(c, "cap.buffer_bounds");
                return a[0] + a[1];
            }
            case kOpFfiCallbackAddr: {  // (mode: 0..3 built-in, 4..19 user @fn) -> certified C ABI trampoline fn ptr
                static const auto cmp_i64_asc = +[](const void* pa, const void* pb) noexcept -> int32_t {
                    int64_t va = 0, vb = 0;
                    std::memcpy(&va, pa, sizeof(va));
                    std::memcpy(&vb, pb, sizeof(vb));
                    return va < vb ? -1 : (va > vb ? 1 : 0);
                };
                static const auto cmp_i64_desc = +[](const void* pa, const void* pb) noexcept -> int32_t {
                    int64_t va = 0, vb = 0;
                    std::memcpy(&va, pa, sizeof(va));
                    std::memcpy(&vb, pb, sizeof(vb));
                    return va > vb ? -1 : (va < vb ? 1 : 0);
                };
                static const auto cb_add2 = +[](uint64_t x, uint64_t y) noexcept -> uint64_t { return x + y; };
                static const auto cb_store_ctx = +[](uint64_t* ctx, uint64_t v) noexcept -> uint64_t {
                    if (!ctx) return 0;
                    *ctx += v;
                    return *ctx;
                };
                uintptr_t addr = 0;
                if (a[0] < kFfiCallbackModes) {
                    switch (a[0]) {
                        case 0: addr = reinterpret_cast<uintptr_t>(cmp_i64_asc); break;
                        case 1: addr = reinterpret_cast<uintptr_t>(cmp_i64_desc); break;
                        case 2: addr = reinterpret_cast<uintptr_t>(cb_add2); break;
                        case 3: addr = reinterpret_cast<uintptr_t>(cb_store_ctx); break;
                        default: return fail(c, "cap.invalid_arg");
                    }
                    return uint64_t(addr);
                }
                const uint64_t uidx = a[0] - kFfiCallbackModes;
                if (uidx >= kFfiUserCbMax || uidx >= c.ffi_callbacks.size() || c.ffi_callbacks[size_t(uidx)] == 0) {
                    return fail(c, "cap.invalid_arg");
                }
                FfiUserCbTable::targets[size_t(uidx)] = c.ffi_callbacks[size_t(uidx)];
                return uint64_t(FfiUserCbTable::entry(size_t(uidx)));
            }
            case kOpSelfExePath: {  // (Out:region_mut<u8>, cap:u64) -> full UTF-8 byte length
                if (!in_bounds(c, a[0], a[1], true)) return fail(c, "cap.buffer_bounds");
                std::string path_u8;
#ifdef _WIN32
                std::wstring wbuf(32768, L'\0');
                const DWORD wn = GetModuleFileNameW(nullptr, wbuf.data(), DWORD(wbuf.size()));
                if (wn == 0 || wn >= wbuf.size()) return fail(c, "cap.io_error");
                const int u8n = WideCharToMultiByte(CP_UTF8, 0, wbuf.data(), int(wn), nullptr, 0, nullptr, nullptr);
                if (u8n <= 0) return fail(c, "cap.io_error");
                path_u8.resize(size_t(u8n));
                WideCharToMultiByte(CP_UTF8, 0, wbuf.data(), int(wn), path_u8.data(), u8n, nullptr, nullptr);
#else
                char buf[4096];
                const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
                if (n <= 0) return fail(c, "cap.io_error");
                path_u8.assign(buf, size_t(n));
#endif
                const uint64_t take = std::min<uint64_t>(path_u8.size(), a[1]);
                if (take != 0) std::memcpy(ptr(a[0]), path_u8.data(), size_t(take));
                c.telemetry.io_bytes += take;
                return uint64_t(path_u8.size());
            }
            case kOpCpuProbe: {  // (Out:region_mut<u8>, cap:u64) -> 128
                if (a[1] < 128) return fail(c, "cap.invalid_arg");
                if (!in_bounds(c, a[0], a[1], true)) return fail(c, "cap.buffer_bounds");
                uint8_t rec[128]{};
#if defined(_WIN32) || defined(__x86_64__) || defined(__i386__)
                auto do_cpuid = [](uint32_t r[4], uint32_t leaf, uint32_t sub) noexcept {
#ifdef _WIN32
                    int ir[4]{};
                    __cpuidex(ir, int(leaf), int(sub));
                    for (int i = 0; i < 4; ++i) r[i] = uint32_t(ir[i]);
#else
                    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
                };
                auto do_xgetbv0 = []() noexcept -> uint64_t {
#ifdef _WIN32
                    return uint64_t(_xgetbv(0));
#else
                    uint32_t lo = 0, hi = 0;
                    asm volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
                    return (uint64_t(hi) << 32) | uint64_t(lo);
#endif
                };
                uint32_t r[4]{};
                do_cpuid(r, 0, 0);
                const uint32_t max_std = r[0];
                std::memcpy(rec + 0, &r[1], 4);
                std::memcpy(rec + 4, &r[3], 4);
                std::memcpy(rec + 8, &r[2], 4);
                std::memcpy(rec + 120, &max_std, 4);
                do_cpuid(r, 0x80000000u, 0);
                const uint32_t max_ext = r[0];
                std::memcpy(rec + 124, &max_ext, 4);
                if (max_ext >= 0x80000004u) {
                    for (uint32_t i = 0; i < 3; ++i) {
                        do_cpuid(r, 0x80000002u + i, 0);
                        std::memcpy(rec + 16 + 16 * i, r, 16);
                    }
                }
                uint64_t isa = 0, xcr0 = 0;
                uint16_t logical = 1;
                if (max_std >= 1) {
                    do_cpuid(r, 1, 0);
                    const uint32_t ecx1 = r[2];
                    const uint32_t lcnt = (r[1] >> 16) & 0xFFu;
                    if (lcnt != 0) logical = uint16_t(lcnt);
                    if ((ecx1 >> 12) & 1u) isa |= 2u;  // fma3
                    const bool osxsave = ((ecx1 >> 27) & 1u) != 0;
                    const bool avx = ((ecx1 >> 28) & 1u) != 0;
                    if (osxsave) {
                        xcr0 = do_xgetbv0();
                        if (avx && (xcr0 & 0x6u) == 0x6u) isa |= 64u;  // ymm_os
                    }
                }
                if (max_std >= 7) {
                    do_cpuid(r, 7, 0);
                    const uint32_t ebx7 = r[1], edx7 = r[3];
                    if ((ebx7 >> 5) & 1u) isa |= 1u;   // avx2
                    if ((ebx7 >> 3) & 1u) isa |= 4u;   // bmi1
                    if ((ebx7 >> 8) & 1u) isa |= 8u;   // bmi2
                    if ((ebx7 >> 16) & 1u) {
                        isa |= 16u;                    // avx512f_hw
                        if ((xcr0 & 0xE6u) == 0xE6u) isa |= 32u;  // avx512_os
                    }
                    if ((edx7 >> 15) & 1u) isa |= 128u;  // hybrid
                }
                uint64_t l1d = 0, l2 = 0, l3 = 0;
                uint32_t line = 0, l1w = 0;
                uint16_t l2w = 0, l3w = 0, leaf_kind = 0;
                auto scan_cache = [&](uint32_t leaf, uint16_t kind) {
                    for (uint32_t sub = 0; sub < 32; ++sub) {
                        do_cpuid(r, leaf, sub);
                        const uint32_t type = r[0] & 0x1Fu;
                        if (type == 0) break;
                        const uint32_t level = (r[0] >> 5) & 7u;
                        const uint64_t ln = (r[1] & 0xFFFu) + 1;
                        const uint64_t parts = ((r[1] >> 12) & 0x3FFu) + 1;
                        const uint64_t ways = ((r[1] >> 22) & 0x3FFu) + 1;
                        const uint64_t sets = uint64_t(r[2]) + 1;
                        const uint64_t bytes = ways * parts * ln * sets;
                        if (level == 1 && type == 1) { l1d = bytes; line = uint32_t(ln); l1w = uint32_t(ways); }
                        else if (level == 2 && (type == 3 || type == 1)) { l2 = bytes; l2w = uint16_t(ways); }
                        else if (level == 3 && (type == 3 || type == 1)) { l3 = bytes; l3w = uint16_t(ways); }
                    }
                    if (l1d != 0) leaf_kind = kind;
                };
                if (max_std >= 4) scan_cache(4, 1);
                if (l1d == 0 && max_ext >= 0x8000001Du) scan_cache(0x8000001Du, 2);
                if (l1d == 0) { l1d = 32768; l2 = 262144; l3 = 8388608; line = 64; leaf_kind = 0; }
                const uint64_t line_w = uint64_t(line) | (uint64_t(l1w) << 32);
                const uint64_t topo = uint64_t(logical) | (uint64_t(l2w) << 16) | (uint64_t(l3w) << 32) | (uint64_t(leaf_kind) << 48);
                std::memcpy(rec + 64, &isa, 8);
                std::memcpy(rec + 72, &l1d, 8);
                std::memcpy(rec + 80, &l2, 8);
                std::memcpy(rec + 88, &l3, 8);
                std::memcpy(rec + 96, &line_w, 8);
                std::memcpy(rec + 104, &topo, 8);
                std::memcpy(rec + 112, &xcr0, 8);
#endif
                std::memcpy(ptr(a[0]), rec, 128);
                c.telemetry.io_bytes += 128;
                return 128;
            }
            default: return fail(c, "cap.permission_denied");
        }
    } catch (...) {
        return fail(c, "cap.io_error");
    }
}

// ---- Phase 4.7C: the dispatcher every gate call enters --------------------------------------------------------------------
// The live dispatcher above, plus the cap.last_error() word (0 after a success; kErrTimeout after a receive / key read that
// timed out, which is no failure), and record / replay (CapPolicy::trace).
// Phase 4.7.5: the buffer argument k of a variable-length read whose result counts what it stored (bytes; net_resolve: 8-byte
// addresses), so its snapshot is that prefix and not the whole capacity. args_copy / env_get return the full length and store
// min(length, capacity) of it.
inline bool trace_counted(uint32_t op, size_t k) noexcept {
    switch (op) {
        case kOpStdioRead: case kOpSelfExePath: case kOpCpuProbe: return k == 0;
        case kOpArgsCopy: case kOpFsFdRead: case kOpFsFdReadAt: case kOpNetRecv: case kOpNetRecvAt: case kOpNetUdpRecvFrom: return k == 1;
        case kOpFsRead: case kOpEnvGet: case kOpFsReaddir: case kOpNetResolve: case kOpProcIo: case kOpMmapRead: case kOpGpuDownload: return k == 2;
        default: return false;
    }
}
// Phase 4.10C: the kind 2 slice of CallFrame argument i of a cap.exec_call is recorded as buffer kTraceExecSlice + i.
inline constexpr size_t kTraceExecSlice = 8;
inline constexpr size_t kTraceBuffers = kTraceExecSlice + size_t(kExecArgsMax);
// The bytes [from, from + len) the host wrote into argument k of a call with result `ret` (false: none to record). Phase 4.7.5:
// the whole of [w[k], w[k] + off + len) lies in one region (slice_in_bounds: an offset neither wraps nor steps into a
// neighbouring region), 0 < len <= 2^32, and a counted read records only the prefix its result says it stored.
inline bool trace_buffer(const CapContext& c, uint32_t op, size_t k, const std::array<uint64_t, abi::kCapArgsMax>& w, uint64_t ret,
                         uint64_t& from, uint64_t& len) noexcept {
    const CapOpInfo* o = cap_op_info(op);
    if (op == kOpExecCall && k == 1) {  // the two result words; the rest of the CallFrame is the unit's own
        from = w[1];
        len = 16;
        return in_bounds(c, w[1], w[2], true) && w[2] >= kExecFrameBytes;
    }
    if (op == kOpExecCall && k >= kTraceExecSlice) {  // what the kernel stored through CallFrame argument k - kTraceExecSlice
        const uint64_t i = k - kTraceExecSlice;
        if (!in_bounds(c, w[1], w[2], true) || w[2] < kExecFrameBytes) return false;
        uint64_t f[kExecFrameBytes / 8], base = 0;
        std::memcpy(f, reinterpret_cast<const void*>(uintptr_t(w[1])), sizeof(f));
        ExecSlice s;
        // an arena has no life in a replay: its bytes reach the unit through cap.arena_read, which is recorded itself
        if (i >= kExecArgsMax || i >= f[2] || f[4 + 4 * i] != kExecArgRegionMut) return false;
        if (exec_argument(const_cast<CapContext&>(c), f, i, base, s) != nullptr) return false;
        from = s.base;
        len = s.len;
        return len != 0 && len <= (uint64_t(1) << 32);
    }
    if (op == kOpProcIo && w[1] != kProcIoRead && w[1] != kProcIoReadErr) return false;  // the buffer is input
    if (o == nullptr || k >= o->sig.size()) return false;
    const char kind = o->sig[k];
    if (op == kOpFfiCall) {  // a WriteBuf argument of the slot's policy, its length a Scalar argument
        if (k == 0 || k > 4 || c.policy == nullptr || w[0] >= kFfiSlots) return false;
        const FfiSlot& f = c.policy->ffi_table[size_t(w[0])];
        const FfiArgPolicy& q = f.args[k - 1];
        if (f.fn == nullptr || q.kind != FfiArgKind::WriteBuf || q.len_idx >= 4 || size_t(q.len_idx) + 1 == k ||
            f.args[q.len_idx].kind != FfiArgKind::Scalar) {
            return false;
        }
        from = w[k];
        len = w[size_t(q.len_idx) + 1];
        return len != 0 && len <= (uint64_t(1) << 32) && in_bounds(c, from, len, true);
    }
    if (!cap_kind_written(kind) || kind == 'O') return false;  // cap.parallel_for runs its pure workers in a replay, too
    const CapExtent e = cap_extent(op, o->sig, k);
    const uint64_t off = e.off >= 0 ? w[size_t(e.off)] : 0;
    uint64_t n = e.fixed;
    if (e.fixed == 0) {
        const uint64_t cnt = w[size_t(e.len)];
        if (cnt > (std::numeric_limits<uint64_t>::max() >> e.shift)) return false;
        n = cnt << e.shift;
    }
    if (!slice_in_bounds(c, w[k], off, n, true)) return false;
    if (trace_counted(op, k)) n = ret > (n >> e.shift) ? n : std::min(n, ret << e.shift);
    from = w[k] + off;
    len = n;
    return n != 0 && n <= (uint64_t(1) << 32);
}
inline std::array<uint64_t, abi::kCapArgsMax> trace_args(const abi::KernelCtx* ctx, uint32_t op) noexcept {
    std::array<uint64_t, abi::kCapArgsMax> w{};
    for (size_t k = 0; k < abi::kCapArgsCore; ++k) w[k] = ctx->cap_args[k];
    if (cap_op_wide(op)) {
        const auto* ext = reinterpret_cast<const abi::KernelCtxExt*>(ctx);
        w[4] = ext->cap_args_ext[0];
        w[5] = ext->cap_args_ext[1];
    }
    return w;
}
// The u64 arguments of a call as recorded: region / pointer arguments are 0. Phase 4.7.5: an ffi_call 'X' argument the slot's
// policy declares a Scalar is a value, recorded (and compared by a replay) like any u64 argument.
inline std::array<uint64_t, abi::kCapArgsMax> trace_scalars(const CapContext& c, uint32_t op, const std::array<uint64_t, abi::kCapArgsMax>& w) noexcept {
    std::array<uint64_t, abi::kCapArgsMax> r{};
    const CapOpInfo* o = cap_op_info(op);
    const FfiSlot* f = op == kOpFfiCall && c.policy != nullptr && w[0] < kFfiSlots ? &c.policy->ffi_table[size_t(w[0])] : nullptr;
    for (size_t k = 0; o != nullptr && k < o->sig.size() && k < r.size(); ++k) {
        if (o->sig[k] == 'u' || o->sig[k] == 'F') r[k] = w[k];
        else if (o->sig[k] == 'X' && f != nullptr && f->fn != nullptr && k >= 1 && k <= 4 && f->args[k - 1].kind == FfiArgKind::Scalar) r[k] = w[k];
    }
    return r;
}
inline void trace_watchdog(CapContext& c, CapTrace& t, uint64_t done) noexcept {
    if (t.replay || t.watchdog_seq != UINT64_MAX || c.watchdog == nullptr || !c.watchdog->tripped()) return;
    t.watchdog_seq = done;
    t.watchdog_reason = uint8_t(c.watchdog->reason());
}
inline uint64_t replay_one(CapContext& c, CapTrace& t, uint32_t op_id, const abi::KernelCtx* ctx, uint64_t caller_rsp) noexcept {
    if (t.watchdog_seq == t.pos && c.watchdog != nullptr) c.watchdog->trip_as(WatchdogReason(t.watchdog_reason));
    const auto w = trace_args(ctx, op_id);
    if (t.pos >= t.entries.size() || t.entries[t.pos].op != op_id || t.entries[t.pos].args != trace_scalars(c, op_id, w)) {
        if (t.divergence.empty()) {
            try {
                t.divergence = t.pos >= t.entries.size()
                                   ? std::format("call {}: cap.{} after the end of the recording ({} calls)", t.pos, cap_op_name(op_id), t.entries.size())
                                   : std::format("call {}: cap.{} where the recording has cap.{} (or other u64 arguments)", t.pos, cap_op_name(op_id),
                                                 cap_op_name(t.entries[t.pos].op));
            } catch (...) {
            }
        }
        ++t.pos;
        return fail(c, "cap.replay_divergence");
    }
    const CapTraceEntry& e = t.entries[t.pos++];
    if (op_id == kOpParallelFor) {  // pure, deterministic workers: run them; the sum must be the recorded one
        // Phase 4.7.5: with the caller's stack window (a local.buf In / Out is a live region of the gate call), and a different
        // sum is a divergence: the call fails at once instead of returning the recorded value over different Out bytes
        const uint64_t r = dispatch_live(op_id, const_cast<abi::KernelCtx*>(ctx), caller_rsp);
        if (r != e.ret) {
            if (t.divergence.empty()) {
                try {
                    t.divergence = std::format("call {}: cap.parallel_for returned {} (recorded {})", e.seq, r, e.ret);
                } catch (...) {
                }
            }
            return fail(c, "cap.replay_divergence");
        }
    }
    for (const auto& [k, bytes] : e.writes) {
        uint64_t from = 0, len = 0;
        if (!trace_buffer(c, op_id, k, w, e.ret, from, len) || len != bytes.size() || bytes.empty()) {
            if (t.divergence.empty()) {
                try {
                    t.divergence = std::format("call {}: cap.{} argument {} is not the recorded {}-byte buffer", e.seq, cap_op_name(op_id), k, bytes.size());
                } catch (...) {
                }
            }
            return fail(c, "cap.replay_divergence");
        }
        std::memcpy(reinterpret_cast<void*>(uintptr_t(from)), bytes.data(), bytes.size());
    }
    // captured output streams are telemetry, not a side effect: the replayed unit's own bytes
    const CapPolicy& P = *c.policy;
    if (P.capture_stdio && e.error.empty()) {
        // Phase 4.7.5: stdio_write_at's [buf + off, buf + off + n) as one slice of one region (no u64 wrap of buf + off)
        const uint64_t off = op_id == kOpStdioWriteAt ? w[1] : 0;
        const uint64_t n = op_id == kOpStdioWriteAt ? w[2] : w[1];
        const uint64_t base = w[0] + (slice_in_bounds(c, w[0], off, n, false) ? off : 0);
        if ((op_id == kOpStdioWrite || op_id == kOpStdioWriteAt || op_id == kOpStderrWrite) && slice_in_bounds(c, w[0], off, n, false) && n == e.ret) {
            try {
                (op_id == kOpStderrWrite ? c.telemetry.stderr_captured : c.telemetry.stdout_captured)
                    .append(reinterpret_cast<const char*>(uintptr_t(base)), size_t(n));
            } catch (...) {
            }
        }
    }
    c.telemetry.io_ops = e.io_ops;
    c.telemetry.io_bytes = e.io_bytes;
    if (!e.error.empty()) {
        ++c.telemetry.failures;
        try {
            c.telemetry.last_error = e.error;
        } catch (...) {
        }
    }
    if (op_id != kOpLastError || !e.error.empty()) c.telemetry.last_error_code = e.last_error_code;
    // a trip first seen after this call (a quota trip inside it, or a deadline before the next one) is replayed here
    if (t.watchdog_seq == t.pos && c.watchdog != nullptr) c.watchdog->trip_as(WatchdogReason(t.watchdog_reason));
    return e.ret;
}

inline uint64_t dispatch(uint32_t op_id, abi::KernelCtx* ctx, uint64_t caller_rsp = 0) noexcept {
    const Active a = active();
    CapContext* c = a.cap;
    CapTrace* t = c != nullptr && c->policy != nullptr && ctx == a.ctx && ctx != nullptr ? c->policy->trace : nullptr;
    if (t != nullptr && t->replay && !a.in_ffi && ctx->cap_ctx == static_cast<void*>(c) && c->ctx == ctx && regions_intact(*c, *ctx)) {
        open_stack_window(*c, caller_rsp);
        return replay_one(*c, *t, op_id, ctx, caller_rsp);
    }
    const bool is_ffi_call = op_id == kOpFfiCallU64 || op_id == kOpFfiCallEx || op_id == kOpFfiCallPtr;
    if (!is_ffi_call) {
#ifdef _WIN32
        SetLastError(0);
#else
        errno = 0;
#endif
    }
    if (t != nullptr) trace_watchdog(*c, *t, t->seq);
    const uint64_t failures = c != nullptr ? c->telemetry.failures : 0;
    if (c != nullptr) c->telemetry.timed_out = false;
    const uint64_t r = dispatch_live(op_id, ctx, caller_rsp);
    uint32_t ffi_os_err = 0;
    if (is_ffi_call) {
#ifdef _WIN32
        ffi_os_err = uint32_t(GetLastError());
#else
        ffi_os_err = uint32_t(errno);
#endif
    }
    if (c == nullptr) return r;
    // Phase 4.7.5: UINT64_MAX - 1 is a timeout only for the operations whose contract says so (a receive or a key read); any
    // other operation (cap.parallel_for's worker sum, cap.ffi_call's result) may return that value as an ordinary success
    const bool timed = op_id == kOpNetRecv || op_id == kOpNetRecvAt || op_id == kOpNetUdpRecvFrom || op_id == kOpTtyReadKey;
    if (c->telemetry.failures == failures && op_id != kOpLastError) {
        if (is_ffi_call) {
            c->telemetry.last_error_code = cap_err_pack(0, ffi_os_err);
        } else {
            c->telemetry.last_error_code = (timed && r == kNetTimeout) || c->telemetry.timed_out ? cap_err_pack(kErrTimeout, 0) : 0;
        }
    }
    if (t != nullptr && !t->replay) {
        try {
            CapTraceEntry e;
            e.seq = t->seq++;
            e.op = op_id;
            const auto w = trace_args(ctx, op_id);
            e.args = trace_scalars(*c, op_id, w);
            e.ret = r;
            e.last_error_code = c->telemetry.last_error_code;
            const bool failed = c->telemetry.failures != failures;
            if (failed) e.error = c->telemetry.last_error;
            e.io_ops = c->telemetry.io_ops;
            e.io_bytes = c->telemetry.io_bytes;
            // Phase 4.7.5: a failed or timed-out call stored nothing the unit may rely on: no buffer snapshot. Phase 4.10C:
            // except cap.proc_wait, which reports a child that still runs as a Timeout failure and [0] = 0
            const bool stored = (!failed && !(timed && r == kNetTimeout)) || op_id == kOpProcWait;
            for (size_t k = 0; k < (op_id == kOpExecCall ? kTraceBuffers : abi::kCapArgsMax) && stored; ++k) {
                uint64_t from = 0, len = 0;
                if (trace_buffer(*c, op_id, k, w, r, from, len)) e.writes.emplace_back(uint8_t(k), std::string(reinterpret_cast<const char*>(uintptr_t(from)), size_t(len)));
            }
            t->entries.push_back(std::move(e));
        } catch (...) {
        }
        trace_watchdog(*c, *t, t->seq);
    }
    if (is_ffi_call) {
#ifdef _WIN32
        SetLastError(DWORD(ffi_os_err));
#else
        errno = int(ffi_os_err);
#endif
    }
    return r;
}

}  // namespace cap_detail
}  // namespace jot

// =====================================================================================
// Entry points reached from __jot_cap_gate's sealed slot
// =====================================================================================
#ifdef _WIN32
// Win64 ABI natively: ecx = op_id, rdx = ctx, 32 B home space provided by the gate's `sub rsp, 40`.
// Phase 4.6R: above this function's return address lie the gate's 40 bytes and the gate's return address, then the caller's rsp.
extern "C" __declspec(noinline) inline uint64_t jot_cap_dispatch(uint32_t op_id, jot::abi::KernelCtx* ctx) noexcept {
    return jot::cap_detail::dispatch(op_id, ctx, uint64_t(reinterpret_cast<uintptr_t>(_AddressOfReturnAddress())) + 8 + 40 + 8);
}
#else
// Plain System V function: never compiled as ms_abi. `used` forces its emission in every translation unit
// (the asm thunk below references it by name; COMDAT keeps one copy).
extern "C" __attribute__((used)) inline uint64_t jot_cap_dispatch_impl(uint32_t op_id, jot::abi::KernelCtx* ctx, uint64_t caller_rsp) noexcept {
    return jot::cap_detail::dispatch(op_id, ctx, caller_rsp);
}
// Win64 -> SysV entry thunk (called by `call qword ptr [rip + 6]` in __jot_cap_gate with rsp % 16 == 8):
//   ecx = op_id, rdx = ctx  ->  edi = op_id, rsi = ctx. System V treats rsi, rdi and xmm6..xmm15 as volatile,
//   Win64 as non-volatile: they are saved here (rbx, rbp, r12..r15 are callee-saved in both ABIs).
//   push rdi; push rsi (rsp % 16 == 8); sub 168 (rsp % 16 == 0: movaps slots and the SysV call are aligned).
//   Phase 4.6R: rdx = the rsp of the gate's caller = rsp + 184 + our return address, the gate's 40 bytes and return address.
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
    lea 240(%rsp), %rdx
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
