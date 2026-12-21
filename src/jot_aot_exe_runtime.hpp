// jot_aot_exe_runtime.hpp -- Phase S1: the standalone executable runtime (namespace jot::aot::exe)
//
// Hand-assembled x86-64 machine code for the two pieces a standalone jot executable needs around a byte-identical
// verified body: the process entry `_start` and the capability dispatcher `__jot_cap_dispatch`. No C++ runtime, no libc,
// no external assembler: every instruction below goes through the small `Asm` encoder, and the image is a pure
// function of its ExeConfig.
//
//   Os::Linux    raw `syscall` only: read 0, write 1, close 3, mmap 9, mprotect 10, fchmod 91, clock_gettime 228,
//                exit_group 231, openat 257
//   Os::Windows  kernel32.dll only, through the IAT (kWinImports); every call site has 32 bytes of shadow space and a
//                16-byte aligned rsp
//
// Phase 4.4A: a unit that uses an operation 9..37 (ExeConfig::ext_ops != 0) gets the extended runtime: a 384-byte
// KernelCtx (cap_args[4..5] at +360 / +368), CapRuntimeState at 384, the ExtState tables (64 fds, 64 arenas, 64 sockets),
// handlers for exactly the operations it uses, and (Windows) the kernel32 imports kWinImportsExt; ws2_32.dll is loaded
// with LoadLibraryA / GetProcAddress on the first socket operation. Linux adds the raw syscalls fstat 5, poll 7, lseek 8,
// munmap 11, nanosleep 35, socket 41, connect 42, sendto 44, recvfrom 45, bind 49, listen 50, getsockname 51,
// setsockopt 54, getsockopt 55, fcntl 72, getdents64 217, mkdirat 258, newfstatat 262, unlinkat 263, accept4 288.
// A unit without such an operation keeps the Phase S1 / S2 image byte for byte.
//
// ---- _start ------------------------------------------------------------------------------------------------------------
//   1. user arguments: at most 64 (pointer, length) pairs of argv[1..] (Linux: the initial stack; Windows: the command
//      line split on blanks outside "..." quotes, the quotes themselves removed, no backslash escapes)
//   2. every region_mut parameter: align_up(bytes, 4096) zeroed read-write bytes + one inaccessible 4 KiB guard page
//   3. KernelCtx{rodata, arg[], watchdog_flag = &zero qword, cap_ctx = &CapRuntimeState, region_bounds[], region_count}
//      (and const_pool = the read-only copy of the unit's @const pool, if it has one) and the dispatcher's own copy of region_bounds
//   4. the Win64 entry registers of abi.reg_graph (rcx, rdx, r8; r9 = &KernelCtx | &kRodata), call __jot_body_<unit>
//   5. exit with the result normalized to its declared width (void: 0). A failed allocation exits with status 126.
//
// ---- __jot_cap_dispatch(ecx = op_id, rdx = &KernelCtx) -> rax (Win64 ABI) ------------------------------------------------
// Reached only through the sealed slot of __jot_cap_gate. It preserves every Win64 non-volatile register, touches no
// vector register, and re-checks on every call, in the order of jot_cap_io.hpp:
//   1. rdx == &standalone KernelCtx, cap_ctx and region_bounds / region_count unmodified
//   2. 1 <= op_id <= 8 and the operation's capability was granted (ExeConst::allowed_ops; the handler of an operation that
//      was not granted is not even emitted); an extended image (Phase 4.4.5B): 1 <= op_id <= 38, an operation 9..38 by its own
//      allowed_ops bit (allowed_ext_ops), cap.fs_open's flags by ExeConst::granted_caps, cap.arena_* by ExeConstExt::max_alloc_bytes
//   3. io_ops < max_io_ops
//   4. every buffer inside ONE region (writable for buffers the OS fills), with no address wrap (an empty buffer touches
//      nothing and is in bounds)
//   5. paths: 1..4096 bytes without NUL, copied into private memory before the OS sees them
//   6. io_bytes + len <= max_io_bytes
// Any failure returns UINT64_MAX (kCapFailure) and transfers nothing further.
#pragma once

#include "jot_tcb.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace jot::aot::exe {

enum class Os : uint8_t { Linux, Windows };

// ---- configuration ----------------------------------------------------------------------------------------------------
inline constexpr uint64_t kMaxIoOps = 65536;
inline constexpr uint64_t kMaxIoBytes = 256ull << 20;
inline constexpr uint32_t kMaxUserArgs = 64;
inline constexpr uint32_t kMaxPathBytes = 4096;
inline constexpr uint32_t kGuardBytes = 4096;
inline constexpr uint32_t kTokenStoreBytes = 128u << 10;  // >= any GetCommandLineA() string (32767 characters, <= 3 B each)
inline constexpr uint8_t kExitNoMemory = 126;             // _start could not provision the unit's memory / arguments

struct RegionProvision {
    uint8_t arg = 0;        // KernelCtx::arg index
    uint64_t bytes = 0;     // usable extent: KernelCtx::region_bounds[r].bytes
    uint64_t alloc() const noexcept { return (bytes + 4095) & ~uint64_t(4095); }
};
struct ScalarProvision {
    uint8_t arg = 0;
    uint64_t value = 0;
};

inline constexpr uint64_t kMaxAllocBytes = 512ull << 20;   // Phase 4.4: committed cap.arena_* bytes (jot build --max-alloc-mb)

// Phase 4.4B: one row of kParallelTable (.rodata): a cap.parallel_for worker, indexed by its worker id
struct ParallelRow {
    uint64_t offset = 0;     // the worker's verified span, from the start of the body
    uint64_t in_bytes = 0;   // extent of its In region parameter
    uint64_t out_bytes = 0;  // extent of its Out region_mut parameter
};
inline constexpr uint32_t kParallelBlockBytes = 512;           // per worker: WorkerBlock (128 B) + a private KernelCtxExt
inline constexpr uint64_t kParallelStackBytes = 8ull << 20;    // Linux worker stack (MAP_NORESERVE) / Windows reservation
inline constexpr uint32_t kParallelCloneFlags = 0x210F00u;     // CLONE_VM|FS|FILES|SIGHAND|THREAD|CHILD_CLEARTID

struct ExeConfig {
    uint32_t granted_caps = 0;
    uint64_t ext_ops = 0;                    // Phase 4.4: bit k set: the unit uses CapOpId k (9..38); 0: the Phase S1 image
    uint64_t max_io_ops = kMaxIoOps;         // ExeConst quotas (jot build --max-io-ops / --max-io-mb; UINT64_MAX: unlimited)
    uint64_t max_io_bytes = kMaxIoBytes;
    uint64_t max_alloc_bytes = kMaxAllocBytes;
    bool uses_cap_gate = false;
    std::vector<RegionProvision> regions;  // region_bounds order
    std::vector<ScalarProvision> scalars;  // capacities
    int8_t rcx_arg = -1, rdx_arg = -1, r8_arg = -1;  // abi.reg_graph bindings (parameter index or -1: zero)
    bool r9_rodata = false;
    bool ret_void = true;
    ScalarTy ret = ScalarTy::U64;
    // read-only data offsets (Sym::Ro)
    uint32_t ro_rodata = 0, ro_zero = 0, ro_const = 0;
    bool has_const_pool = false;           // Phase S2: the unit declares @const tables
    uint32_t ro_const_pool = 0;
    std::vector<ParallelRow> parallel{};   // Phase 4.4B: kParallelTable (worker id order)
    uint32_t ro_parallel = 0;              // its .rodata offset
    uint32_t ro_alloc = 0;                 // Phase 4.4.5B: .rodata offset of the max_alloc_bytes qword (extended images)
    // Phase 4.5 §3: cap.parallel_for runs on a persistent worker pool (PoolState after ExtState, kWinImportsPool). Phase 4.5B:
    // the Stage 1 DISPATCH_EXT_* blobs carry the same pool (stage1_ext_config), so every extended Stage 1 image has it too.
    bool persistent_pool = true;
};

// Read-only constants of the dispatcher (placed in .rodata / .rdata by the emitter).
struct ExeConst {
    uint64_t allowed_ops = 0;   // bit permission_op(op_id) set: the operation's capability was granted
    uint64_t granted_caps = 0;  // CapBit mask
    uint64_t max_io_ops = kMaxIoOps;
    uint64_t max_io_bytes = kMaxIoBytes;
};
static_assert(sizeof(ExeConst) == 32);
// Phase 4.4.5B: an extended image (ext_ops != 0) follows its ExeConst with the cap.arena_* budget, which the dispatcher reads at
// run time (ExeConfig::ro_alloc; a Stage 1 image keeps it in the last qword of its 320-byte start-up table, kStage1AllocRo).
struct ExeConstExt {
    ExeConst base;
    uint64_t max_alloc_bytes = kMaxAllocBytes;
};
static_assert(sizeof(ExeConstExt) == 40 && offsetof(ExeConstExt, max_alloc_bytes) == sizeof(ExeConst));

// The operation whose ExeConst::allowed_ops bit admits `op`. The mask keeps its Phase S1 layout (one bit per operation 1..6);
// a Phase S2 operation is admitted by the bit of the S1 operation with the same capability.
inline constexpr uint32_t permission_op(uint32_t op) noexcept {
    return op == kOpArgsCount ? uint32_t(kOpArgsCopy) : op == kOpFsWriteExec ? uint32_t(kOpFsWrite) : op;
}
static_assert([] {
    for (uint32_t op = kCapOpMin; op <= kCapOpMax; ++op) {
        if (permission_op(op) > kOpArgsCopy || required_cap_bit(permission_op(op)) != required_cap_bit(op)) return false;
    }
    return true;
}());
inline constexpr uint64_t allowed_ops(uint32_t granted_caps) noexcept {
    uint64_t m = 0;
    for (uint32_t op = kCapOpMin; op <= kOpArgsCopy; ++op) {
        if ((required_cap_bit(op) & granted_caps) != 0) m |= uint64_t(1) << op;
    }
    return m;
}
// Phase 4.4.5B: the ExeConst::allowed_ops of an extended image also sets bit op for every operation 9..38 one of whose
// capabilities was granted; its dispatcher tests that bit on every call (bits 1..8 keep their Phase S1 meaning).
inline constexpr uint64_t allowed_ext_ops(uint32_t granted_caps) noexcept {
    uint64_t m = 0;
    for (uint32_t op = kCapOpExtMin; op <= kCapOpLast; ++op) {
        if ((required_cap_bit(op) & granted_caps) != 0) m |= uint64_t(1) << op;
    }
    return m;
}
static_assert(allowed_ext_ops(kCapStdio) == (uint64_t(1) << kOpStderrWrite) && (allowed_ext_ops(kKnownCapsMask) >> kCapOpExtMin) == 0x3FFFFFFFu &&
              (allowed_ext_ops(kAllCapsMask) & (uint64_t(1) << kOpArenaCreate)) == 0 && (allowed_ops(kKnownCapsMask) >> kCapOpExtMin) == 0);

// ---- zero-initialized runtime data (.bss / .data) -----------------------------------------------------------------------
struct CapRuntimeState {
    uint64_t shadow[abi::kKernelCtxMaxRegions][3];  // expected region_bounds {base, bytes, writable}
    uint64_t region_count;
    uint64_t io_ops;
    uint64_t io_bytes;
    uint64_t argc_user;
    uint64_t argv_ptrs[kMaxUserArgs];
    uint64_t argv_lens[kMaxUserArgs];
    uint64_t scratch[4];                 // timespec
    uint8_t path_buf[kMaxPathBytes + 8]; // NUL-terminated private copy of the path
};
static_assert(std::is_standard_layout_v<CapRuntimeState>);
static_assert(sizeof(abi::KernelCtx::RegionBound) == 24 && offsetof(abi::KernelCtx::RegionBound, bytes) == 8 &&
              offsetof(abi::KernelCtx::RegionBound, writable) == 16);

inline constexpr uint32_t kCtxAt = 0;                             // KernelCtx (the data section is >= 64-byte aligned)
inline constexpr uint32_t kStateAt = sizeof(abi::KernelCtx);      // CapRuntimeState
inline constexpr uint32_t kTokensAt = kStateAt + sizeof(CapRuntimeState);  // Windows: unquoted argument bytes
static_assert(kStateAt % 64 == 0);
inline constexpr uint32_t data_bytes(Os os) noexcept { return kTokensAt + (os == Os::Windows ? kTokenStoreBytes : 0u); }

// ---- Phase 4.4A: the extended runtime state -------------------------------------------------------------------------------
inline constexpr uint32_t kExtSlots = 64;                // fd / arena / socket handles 1..64
inline constexpr uint32_t kExtNamesBytes = 64u << 10;    // cap.fs_readdir names (and the Windows cap.env_get value)
inline constexpr uint32_t kExtDentsBytes = 32u << 10;    // one getdents64 batch
enum Ws2 : uint32_t {
    kWs2Startup, kWs2Socket, kWs2Bind, kWs2Listen, kWs2Accept, kWs2Connect, kWs2Send, kWs2Recv, kWs2Sendto, kWs2Recvfrom,
    kWs2Closesocket, kWs2Getsockname, kWs2Select, kWs2Ioctlsocket, kWs2Count
};
inline constexpr std::array<std::string_view, kWs2Count> kWs2Names = {
    "WSAStartup", "socket", "bind", "listen", "accept", "connect", "send", "recv", "sendto", "recvfrom", "closesocket",
    "getsockname", "select", "ioctlsocket"};
struct ExtState {
    uint64_t fds[kExtSlots][2];     // {OS handle, cap.fs_open flags} (flags 0: free)
    uint64_t arenas[kExtSlots][4];  // {base, cur bytes, max bytes, committed bytes} (base 0: free)
    uint64_t socks[kExtSlots][2];   // {OS socket, kind 1 listen / 2 stream / 3 udp} (kind 0: free)
    uint64_t alloc_bytes;           // cur bytes over every live arena
    uint64_t envp;                  // Linux: the initial environment block
    uint64_t wsa_state;             // Windows: 0 not loaded, 1 ready, 2 failed
    uint64_t ws2[16];               // Windows: the ws2_32.dll entry points (Ws2 order)
    uint64_t sa[2];                 // sockaddr_in
    uint64_t salen;
    uint64_t tmp;
    uint64_t pfd;                   // Linux pollfd
    uint64_t fdr[2], fdw[2], fde[2];  // Windows one-socket fd_sets
    uint64_t tv;                    // Windows timeval
    uint64_t ts[2];                 // Linux timespec
    uint8_t stat[256];              // Linux struct stat | Windows WIN32_FILE_ATTRIBUTE_DATA
    uint8_t find[512];              // Windows WIN32_FIND_DATAA
    uint8_t wsadata[512];           // Windows WSADATA
    uint8_t dents[kExtDentsBytes];  // Linux getdents64 records
    uint8_t names[kExtNamesBytes];  // collected NUL-terminated directory entry names
};
static_assert(std::is_standard_layout_v<ExtState> && sizeof(ExtState) % 8 == 0);

// ---- Phase 4.5 §3: the persistent cap.parallel_for pool (an extended image with cfg.persistent_pool) ----------------------
// PoolState follows ExtState (64-byte aligned). The workspace (kParallelMaxThreads blocks of kParallelBlockBytes, mapped once)
// keeps one block per worker: the Phase 4.4B fields {entry, begin, end, In, Out, extra, &ctx, result, tid, mxcsr} plus
// {generation stamp, parked flag, event, first generation, &PoolState} and the private KernelCtxExt at +128. gen, done and
// main_sleep sit on their own cache lines; the futex words are their low 32 bits (Linux FUTEX_WAIT_PRIVATE / WAKE_PRIVATE).
struct PoolState {
    uint64_t ws;          // +0    workspace base (0: not mapped yet)
    uint64_t spawned;     // +8    live worker threads: workers 1 .. spawned
    uint64_t need;        // +16   workers of the current generation (T - 1)
    uint64_t done_event;  // +24   Windows: auto-reset event the calling thread parks on
    uint64_t shutdown;    // +32   reserved, always 0 (exit_group / ExitProcess end every parked worker)
    uint64_t dispatches;  // +40   completed generations
    uint64_t pad0[2];
    uint64_t gen;         // +64   generation counter (written by the calling thread only)
    uint64_t pad1[7];
    uint64_t done;        // +128  workers that finished the current generation (lock xadd)
    uint64_t pad2[7];
    uint64_t main_sleep;  // +192  1: the calling thread is parked (xchg)
    uint64_t pad3[7];
};
static_assert(sizeof(PoolState) == 256 && offsetof(PoolState, gen) == 64 && offsetof(PoolState, done) == 128 &&
              offsetof(PoolState, main_sleep) == 192 && offsetof(PoolState, done_event) == 24);
// Block fields added by the pool (the Phase 4.4B ones keep their offsets 0..72 and the KernelCtxExt copy at +128)
inline constexpr int32_t kPoolBlkGen = 80, kPoolBlkSleep = 88, kPoolBlkEvent = 96, kPoolBlkSeen = 104, kPoolBlkPool = 112;
inline constexpr int kPoolSpin = 2000;                 // _mm_pause() spins before a thread parks
inline constexpr uint32_t kFutexWaitPrivate = 128, kFutexWakePrivate = 129;

// Data block layout: KernelCtx | CapRuntimeState | (Windows) argument bytes | (extended) ExtState | (pool) PoolState
struct Layout {
    uint32_t state_at = kStateAt, tokens_at = kTokensAt, ext_at = 0, bytes = 0, pool_at = 0;
};
// `wide` (Phase 4.4.5): a parameter index >= 7 lives in the KernelCtxExt tail (ctx + 320 + 8k), so CapRuntimeState moves past
// it exactly as in an extended image; a non-extended unit with <= 7 parameters keeps the 320-byte layout byte for byte.
inline constexpr Layout exe_layout(Os os, bool ext, bool wide = false) noexcept {
    Layout L;
    L.state_at = ext || wide ? uint32_t(sizeof(abi::KernelCtxExt)) : kStateAt;
    L.tokens_at = L.state_at + uint32_t(sizeof(CapRuntimeState));
    const uint32_t end = L.tokens_at + (os == Os::Windows ? kTokenStoreBytes : 0u);
    L.ext_at = ext ? (end + 63u) & ~63u : 0u;
    L.bytes = ext ? L.ext_at + uint32_t(sizeof(ExtState)) : end;
    return L;
}
static_assert(sizeof(abi::KernelCtxExt) % 64 == 0 && exe_layout(Os::Linux, false).bytes == data_bytes(Os::Linux) &&
              exe_layout(Os::Windows, false).bytes == data_bytes(Os::Windows));
// Phase 4.4.5: the unit binds a KernelCtx argument >= 7 (arg[7..11] at ctx + 320 .. 352, abi::ctx_arg_offset)
inline bool wide_args(const ExeConfig& cfg) noexcept {
    for (const RegionProvision& r : cfg.regions) {
        if (r.arg >= abi::kKernelCtxCoreArgs) return true;
    }
    for (const ScalarProvision& s : cfg.scalars) {
        if (s.arg >= abi::kKernelCtxCoreArgs) return true;
    }
    for (const int8_t a : {cfg.rcx_arg, cfg.rdx_arg, cfg.r8_arg}) {
        if (a >= int8_t(abi::kKernelCtxCoreArgs)) return true;
    }
    return false;
}
inline bool uses_pool(const ExeConfig& cfg) noexcept;
inline Layout exe_layout(Os os, const ExeConfig& cfg) noexcept {
    Layout L = exe_layout(os, cfg.ext_ops != 0, wide_args(cfg));
    if (uses_pool(cfg)) {
        L.pool_at = (L.bytes + 63u) & ~63u;
        L.bytes = L.pool_at + uint32_t(sizeof(PoolState));
    }
    return L;
}
inline uint32_t data_bytes(Os os, const ExeConfig& cfg) noexcept { return exe_layout(os, cfg).bytes; }
inline uint32_t state_at(const ExeConfig& cfg) noexcept { return exe_layout(Os::Linux, cfg).state_at; }
// The layout the emitters below address (set for the duration of one build_text / emit_dispatch).
inline thread_local Layout t_layout = exe_layout(Os::Linux, false);
struct LayoutScope {
    Layout saved;
    explicit LayoutScope(const Layout& L) : saved(t_layout) { t_layout = L; }
    ~LayoutScope() { t_layout = saved; }
    LayoutScope(const LayoutScope&) = delete;
    LayoutScope& operator=(const LayoutScope&) = delete;
};

// ---- kernel32.dll imports (IAT slot order) -------------------------------------------------------------------------------
enum Import : uint32_t {
    kExitProcess, kVirtualAlloc, kGetStdHandle, kWriteFile, kReadFile, kCreateFileA, kCloseHandle, kGetCommandLineA,
    kQueryPerformanceCounter, kQueryPerformanceFrequency, kImportCount
};
inline constexpr std::array<std::string_view, kImportCount> kWinImports = {
    "ExitProcess", "VirtualAlloc", "GetStdHandle", "WriteFile", "ReadFile", "CreateFileA", "CloseHandle", "GetCommandLineA",
    "QueryPerformanceCounter", "QueryPerformanceFrequency"};
// Phase 4.4A: appended after kWinImports (only in an extended image)
enum ImportExt : uint32_t {
    kGetFileType = kImportCount, kSetFilePointerEx, kGetFileAttributesExA, kCreateDirectoryA, kDeleteFileA, kRemoveDirectoryA,
    kFindFirstFileA, kFindNextFileA, kFindClose, kSleep, kGetEnvironmentVariableA, kVirtualFree, kLoadLibraryA, kGetProcAddress,
    kImportCountExt
};
inline constexpr std::array<std::string_view, kImportCountExt> kWinImportsExt = {
    "ExitProcess", "VirtualAlloc", "GetStdHandle", "WriteFile", "ReadFile", "CreateFileA", "CloseHandle", "GetCommandLineA",
    "QueryPerformanceCounter", "QueryPerformanceFrequency", "GetFileType", "SetFilePointerEx", "GetFileAttributesExA",
    "CreateDirectoryA", "DeleteFileA", "RemoveDirectoryA", "FindFirstFileA", "FindNextFileA", "FindClose", "Sleep",
    "GetEnvironmentVariableA", "VirtualFree", "LoadLibraryA", "GetProcAddress"};
// Phase 4.4B: appended after kWinImportsExt (Stage 0: only in an image that uses cap.parallel_for; every extended Stage 1 image)
enum ImportPar : uint32_t { kCreateThread = kImportCountExt, kWaitForMultipleObjects, kGetActiveProcessorCount, kImportCountPar };
inline constexpr std::array<std::string_view, kImportCountPar> kWinImportsPar = [] {
    std::array<std::string_view, kImportCountPar> r{};
    for (size_t i = 0; i < kImportCountExt; ++i) r[i] = kWinImportsExt[i];
    r[kCreateThread] = "CreateThread";
    r[kWaitForMultipleObjects] = "WaitForMultipleObjects";
    r[kGetActiveProcessorCount] = "GetActiveProcessorCount";
    return r;
}();
// Phase 4.4B: the extended dispatchers the Stage 1 compiler embeds (stage1/emit_exe.jots DISPATCH_EXT_WIN / DISPATCH_EXT_LINUX):
// every Phase S1 / S2 operation and every extended one, ExeConst at .rodata + 0, kParallelTable at the marker offset
// kStage1ParallelRo (its fixup rows name Stage 1 symbol 4; every extended Stage 1 image has one, count 0 without workers) and the
// worker offsets relative to the entry function (Sym::Entry, Stage 1 symbol 3). Permission: ExeConst, the certificate and the gate.
inline constexpr uint32_t kStage1ParallelRo = 0x10000;
inline constexpr uint32_t kStage1AllocRo = 312;  // Phase 4.4.5B: word 39 of the Stage 1 start-up table (Work[3495])
inline ExeConfig stage1_ext_config() {
    ExeConfig c;
    c.granted_caps = 31;
    c.uses_cap_gate = true;
    for (uint32_t op = kCapOpExtMin; op <= kCapOpLast; ++op) c.ext_ops |= uint64_t(1) << op;
    c.ro_parallel = kStage1ParallelRo;
    c.ro_alloc = kStage1AllocRo;
    c.persistent_pool = true;  // Phase 4.5B: stage1/ carries the pool (PoolState, kWinImportsPool) in every extended image
    return c;
}
// Phase 4.5: appended after kWinImportsPar (only in an image whose cap.parallel_for runs on the persistent pool)
enum ImportPool : uint32_t { kCreateEventA = kImportCountPar, kSetEvent, kWaitForSingleObject, kImportCountPool };
inline constexpr std::array<std::string_view, kImportCountPool> kWinImportsPool = [] {
    std::array<std::string_view, kImportCountPool> r{};
    for (size_t i = 0; i < kImportCountPar; ++i) r[i] = kWinImportsPar[i];
    r[kCreateEventA] = "CreateEventA";
    r[kSetEvent] = "SetEvent";
    r[kWaitForSingleObject] = "WaitForSingleObject";
    return r;
}();
inline bool uses_parallel(const ExeConfig& cfg) noexcept { return ((cfg.ext_ops >> kOpParallelFor) & 1u) != 0; }
inline bool uses_pool(const ExeConfig& cfg) noexcept { return uses_parallel(cfg) && cfg.persistent_pool; }
// The kernel32 imports of an image, in IAT slot order.
inline std::span<const std::string_view> win_imports(const ExeConfig& cfg) noexcept {
    if (uses_pool(cfg)) return std::span<const std::string_view>(kWinImportsPool);
    if (uses_parallel(cfg)) return std::span<const std::string_view>(kWinImportsPar);
    return cfg.ext_ops != 0 ? std::span<const std::string_view>(kWinImportsExt) : std::span<const std::string_view>(kWinImports);
}

// =====================================================================================================================
// mini assembler
// =====================================================================================================================
enum Reg : int { rax = 0, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15 };
enum class Alu : uint8_t { Add = 0, Or = 1, And = 4, Sub = 5, Xor = 6, Cmp = 7 };
enum class CC : uint8_t { B = 2, AE = 3, E = 4, NE = 5, BE = 6, A = 7, S = 8, NS = 9, LE = 14 };
// Entry: the user entry function (only in a dispatcher assembled without a body: the Stage 1 DISPATCH_* blobs)
enum class Sym : uint8_t { Ro, Data, Iat, Entry };

struct RipFix {
    size_t at = 0;       // disp32 field (the next instruction starts at at + 4)
    Sym sym = Sym::Ro;
    uint32_t off = 0;    // offset inside the target block
};

struct M {               // [base + index * scale + disp]
    Reg base;
    int32_t disp = 0;
    int index = -1;
    int scale = 1;
};

class Asm {
public:
    using Label = size_t;
    std::vector<uint8_t> b;
    std::vector<RipFix> fixes;

    Label label() {
        pos_.push_back(kUnbound);
        return pos_.size() - 1;
    }
    void bind(Label l) { pos_[l] = b.size(); }
    Label here() {
        const Label l = label();
        bind(l);
        return l;
    }
    size_t offset(Label l) const { return pos_[l]; }
    bool resolve() {  // patches every rel32; false if a label was never bound
        for (const auto& [at, l] : rel_) {
            if (pos_[l] == kUnbound) return false;
            put32(at, uint32_t(int64_t(pos_[l]) - int64_t(at + 4)));
        }
        return true;
    }
    void align(size_t a) {
        while (b.size() % a != 0) u8(0xCC);
    }

    // ---- moves
    void mov(Reg d, Reg s) { rr(true, 0x8B, d, s); }
    void mov32(Reg d, Reg s) { rr(false, 0x8B, d, s); }              // zero-extends
    void imm(Reg d, uint64_t v) {                                    // shortest of xor / mov r32 / mov r64, simm32 / movabs
        if (v == 0) {
            rr(false, 0x31, d, d);
        } else if (v <= 0xFFFFFFFFull) {
            if (d & 8) u8(0x41);
            u8(0xB8u | unsigned(d & 7));
            u32(uint32_t(v));
        } else if (int64_t(v) < 0 && int64_t(v) >= -int64_t(0x80000000ll)) {
            rex(true, 0, 0, d);
            u8(0xC7);
            u8(0xC0u | unsigned(d & 7));
            u32(uint32_t(v));
        } else {
            rex(true, 0, 0, d);
            u8(0xB8u | unsigned(d & 7));
            u32(uint32_t(v));
            u32(uint32_t(v >> 32));
        }
    }
    void load(Reg d, const M& m) { rm(true, {0x8B}, d, m); }
    void load32(Reg d, const M& m) { rm(false, {0x8B}, d, m); }
    void load8(Reg d, const M& m) { rm(false, {0x0F, 0xB6}, d, m); }  // movzx r32, byte
    void store(const M& m, Reg s) { rm(true, {0x89}, s, m); }
    void store32(const M& m, Reg s) { rm(false, {0x89}, s, m); }
    void store8(const M& m, Reg s) {                                  // al / cl / dl / bl only (no REX needed)
        rm(false, {0x88}, s, m);
    }
    void store_imm(const M& m, int32_t v) {                           // mov qword [m], simm32
        rm(true, {0xC7}, 0, m);
        u32(uint32_t(v));
    }
    void lea(Reg d, const M& m) { rm(true, {0x8D}, d, m); }
    void lea(Reg d, Sym sym, uint32_t off) {                          // lea d, [rip + sym + off]
        rex(true, d, 0, 0);
        u8(0x8D);
        u8(0x05u | (unsigned(d & 7) << 3));
        fix(sym, off);
    }

    // ---- arithmetic / compares
    void alu(Alu op, Reg d, Reg s) { rr(true, uint8_t((unsigned(op) << 3) | 3u), d, s); }
    void alu(Alu op, Reg d, const M& m) { rm(true, {uint8_t((unsigned(op) << 3) | 3u)}, d, m); }
    void alu(Alu op, const M& m, Reg s) { rm(true, {uint8_t((unsigned(op) << 3) | 1u)}, s, m); }
    void alu(Alu op, Reg d, int32_t v) {
        rex(true, 0, 0, d);
        u8(0x81);
        u8(0xC0u | (unsigned(op) << 3) | unsigned(d & 7));
        u32(uint32_t(v));
    }
    void cmp8(const M& m, uint8_t v) {                                // cmp byte [m], imm8
        rm(false, {0x80}, 7, m);
        u8(v);
    }
    void test(Reg a, Reg c) { rr(true, 0x85, c, a); }
    void test32(Reg a, Reg c) { rr(false, 0x85, c, a); }
    void inc(Reg d) {
        rex(true, 0, 0, d);
        u8(0xFF);
        u8(0xC0u | unsigned(d & 7));
    }
    void cmov(CC c, Reg d, Reg s) {
        rex(true, d, 0, s);
        u8(0x0F);
        u8(0x40u | unsigned(c));
        u8(0xC0u | (unsigned(d & 7) << 3) | unsigned(s & 7));
    }
    void bt(const M& m, Reg bit) { rm(true, {0x0F, 0xA3}, bit, m); }  // CF = bit `bit` (< 64) of the qword [m]
    void mul(Reg s) { f7(4, s); }                                    // rdx:rax = rax * s
    void div(Reg s) { f7(6, s); }                                    // rax = rdx:rax / s

    // ---- control flow
    void jmp(Label l) {
        u8(0xE9);
        rel(l);
    }
    void jcc(CC c, Label l) {
        u8(0x0F);
        u8(0x80u | unsigned(c));
        rel(l);
    }
    void call(Label l) {
        u8(0xE8);
        rel(l);
    }
    void call_iat(uint32_t i) {                                       // call qword ptr [rip + IAT[i]]
        u8(0xFF);
        u8(0x15);
        fix(Sym::Iat, i * 8);
    }
    // ---- Phase 4.4A additions (used by the extended runtime only)
    void call_mem(const M& m) { rm(false, {0xFF}, 2, m); }            // call qword ptr [m]
    void lea(Reg d, Label l) {                                        // lea d, [rip + label]
        rex(true, d, 0, 0);
        u8(0x8D);
        u8(0x05u | (unsigned(d & 7) << 3));
        rel(l);
    }
    void test_imm(Reg r, int32_t v) {                                 // test r64, simm32
        rex(true, 0, 0, r);
        u8(0xF7);
        u8(0xC0u | unsigned(r & 7));
        u32(uint32_t(v));
    }
    void shl(Reg r, uint8_t n) { shift(4, r, n); }
    void shr(Reg r, uint8_t n) { shift(5, r, n); }
    void load16(Reg d, const M& m) { rm(false, {0x0F, 0xB7}, d, m); } // movzx r32, word
    void bswap32(Reg r) {
        if (r & 8) u8(0x41);
        u8(0x0F);
        u8(0xC8u | unsigned(r & 7));
    }
    void clear_teb_last_error() { raw({0x65, 0xC7, 0x04, 0x25, 0x68, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}); }
    void bytes(std::string_view s) {
        for (const char ch : s) u8(uint8_t(ch));
    }
    void push(Reg r) {
        if (r & 8) u8(0x41);
        u8(0x50u | unsigned(r & 7));
    }
    void pop(Reg r) {
        if (r & 8) u8(0x41);
        u8(0x58u | unsigned(r & 7));
    }
    void ret() { u8(0xC3); }
    void ud2() { raw({0x0F, 0x0B}); }
    void syscall() { raw({0x0F, 0x05}); }
    void rep_movsb() { raw({0xFC, 0xF3, 0xA4}); }                     // cld ; rep movsb
    // ---- Phase 4.4B additions (cap.parallel_for only)
    void ldmxcsr(const M& m) { rm(false, {0x0F, 0xAE}, 2, m); }
    void movdqu_store(const M& m, int x) {                            // movdqu [m], xmm x
        u8(0xF3);
        rm(false, {0x0F, 0x7F}, x, m);
    }
    void movdqu_load(int x, const M& m) {                             // movdqu xmm x, [m]
        u8(0xF3);
        rm(false, {0x0F, 0x6F}, x, m);
    }
    void stmxcsr(const M& m) { rm(false, {0x0F, 0xAE}, 3, m); }
    // ---- Phase 4.5 additions (the persistent cap.parallel_for pool only)
    void pause() { raw({0xF3, 0x90}); }
    void mfence() { raw({0x0F, 0xAE, 0xF0}); }
    void xchg(const M& m, Reg r) { rm(true, {0x87}, r, m); }          // xchg [m], r (implicitly locked)
    void lock_xadd(const M& m, Reg r) {                               // lock xadd [m], r
        u8(0xF0);
        rm(true, {0x0F, 0xC1}, r, m);
    }
    void dec(Reg d) {
        rex(true, 0, 0, d);
        u8(0xFF);
        u8(0xC8u | unsigned(d & 7));
    }
    void load_teb_last_error(Reg d) {                                 // mov r32, gs:[0x68] (TEB::LastErrorValue)
        u8(0x65);
        if (d & 8) u8(0x44);
        u8(0x8B);
        u8(0x04u | (unsigned(d & 7) << 3));
        u8(0x25);
        u32(0x68);
    }
    // rax <- rax normalized to the result width of `t` (zero- / sign-extended)
    void normalize_rax(ScalarTy t) {
        switch (t) {
            case ScalarTy::Bool:
            case ScalarTy::U8: raw({0x0F, 0xB6, 0xC0}); break;        // movzx eax, al
            case ScalarTy::U16: raw({0x0F, 0xB7, 0xC0}); break;       // movzx eax, ax
            case ScalarTy::U32: raw({0x8B, 0xC0}); break;             // mov eax, eax
            case ScalarTy::I8: raw({0x48, 0x0F, 0xBE, 0xC0}); break;  // movsx rax, al
            case ScalarTy::I16: raw({0x48, 0x0F, 0xBF, 0xC0}); break; // movsx rax, ax
            case ScalarTy::I32: raw({0x48, 0x63, 0xC0}); break;       // movsxd rax, eax
            case ScalarTy::I64:
            case ScalarTy::U64:
            case ScalarTy::F32:
            case ScalarTy::F64: break;
        }
    }

private:
    static constexpr size_t kUnbound = ~size_t(0);
    std::vector<size_t> pos_;
    std::vector<std::pair<size_t, Label>> rel_;

    void u8(uint64_t x) { b.push_back(uint8_t(x & 0xFFu)); }
    void u32(uint32_t x) {
        for (unsigned i = 0; i < 4; ++i) u8(x >> (8 * i));
    }
    void put32(size_t at, uint32_t x) {
        for (unsigned i = 0; i < 4; ++i) b[at + i] = uint8_t((x >> (8 * i)) & 0xFFu);
    }
    void raw(std::initializer_list<uint8_t> s) { b.insert(b.end(), s.begin(), s.end()); }
    void rel(Label l) {
        rel_.emplace_back(b.size(), l);
        u32(0);
    }
    void fix(Sym s, uint32_t off) {
        fixes.push_back(RipFix{b.size(), s, off});
        u32(0);
    }
    void rex(bool w, int reg, int index, int base) {
        const unsigned r = 0x40u | (w ? 8u : 0u) | ((reg & 8) ? 4u : 0u) | ((index & 8) ? 2u : 0u) | ((base & 8) ? 1u : 0u);
        if (r != 0x40u) u8(r);
    }
    void rr(bool w, uint8_t op, int reg, int rmr) {
        rex(w, reg, 0, rmr);
        u8(op);
        u8(0xC0u | (unsigned(reg & 7) << 3) | unsigned(rmr & 7));
    }
    void shift(int ext, Reg r, uint8_t n) {
        rex(true, 0, 0, r);
        u8(0xC1);
        u8(0xC0u | (unsigned(ext) << 3) | unsigned(r & 7));
        u8(n);
    }
    void f7(int ext, Reg s) {
        rex(true, 0, 0, s);
        u8(0xF7);
        u8(0xC0u | (unsigned(ext) << 3) | unsigned(s & 7));
    }
    void rm(bool w, std::initializer_list<uint8_t> op, int reg, const M& m) {  // always a disp8 / disp32 form
        const bool sib = m.index >= 0 || (m.base & 7) == 4;
        const bool d8 = m.disp >= -128 && m.disp <= 127;
        rex(w, reg, m.index >= 0 ? m.index : 0, m.base);
        raw(op);
        u8((d8 ? 0x40u : 0x80u) | (unsigned(reg & 7) << 3) | (sib ? 4u : unsigned(m.base & 7)));
        if (sib) {
            const unsigned ss = m.scale == 8 ? 3u : m.scale == 4 ? 2u : m.scale == 2 ? 1u : 0u;
            u8((ss << 6) | (unsigned((m.index >= 0 ? m.index : 4) & 7) << 3) | unsigned(m.base & 7));
        }
        if (d8) u8(uint64_t(uint32_t(m.disp)));
        else u32(uint32_t(m.disp));
    }
};

inline constexpr Asm::Label kNoLabel = ~Asm::Label(0);  // emit_dispatch without a body (DISPATCH_* comparisons)

// ---- field addresses relative to rbx = &standalone data block ---------------------------------------------------------------
inline constexpr int32_t kCapCtxAt = int32_t(offsetof(abi::KernelCtx, cap_ctx));
inline constexpr int32_t kCapArgsAt = int32_t(offsetof(abi::KernelCtx, cap_args));
inline constexpr int32_t kBoundsAt = int32_t(offsetof(abi::KernelCtx, region_bounds));
inline constexpr int32_t kCountAt = int32_t(offsetof(abi::KernelCtx, region_count));
inline constexpr int32_t kArgAt = int32_t(offsetof(abi::KernelCtx, arg));
inline M st(size_t field, int index = -1, int scale = 8) { return M{rbx, int32_t(t_layout.state_at + field), index, scale}; }

// =====================================================================================================================
// __jot_cap_dispatch
// =====================================================================================================================
// Frame (both systems): 8 pushes + sub rsp, 72 => rsp % 16 == 0 at every call:
//   [rsp + 0, 32) callee shadow space   [rsp + 32, 56) stack arguments 5..7   [rsp + 56, 72) two local qwords
// Registers: rbx = &data block, ebp = op id, then the OS handle / fd, r12..r15 = cap_args[0..3] (each read once).
inline void emit_dispatch(Asm& a, Os os, const ExeConfig& cfg, Asm::Label body_label = kNoLabel) {
    static constexpr Reg kSaved[8] = {rbx, rbp, rsi, rdi, r12, r13, r14, r15};
    const bool ext = cfg.ext_ops != 0;
    const Layout L = exe_layout(os, cfg);
    const LayoutScope scope(L);
    // Phase 4.4A: the extended frame adds cap_args[4..5] (kX0, kX1) and six local qwords
    const int32_t kFrame = ext ? 136 : 72;
    constexpr int32_t kLocal0 = 56, kLocal1 = 64, kX0 = 72, kX1 = 80, kL2 = 88, kL3 = 96, kL4 = 104, kL5 = 112, kL6 = 120;
    const bool win = os == Os::Windows;
    const uint64_t ops = allowed_ops(cfg.granted_caps);
    const auto granted = [&](uint32_t op) { return ((ops >> permission_op(op)) & 1u) != 0; };
    const Asm::Label fail = a.label(), leave = a.label(), bounds = a.label(), take_path = a.label();

    for (Reg r : kSaved) a.push(r);
    a.alu(Alu::Sub, rsp, kFrame);
    a.lea(rbx, Sym::Data, kCtxAt);
    a.mov32(rbp, rcx);

    // 1. the one standalone KernelCtx, unmodified
    a.alu(Alu::Cmp, rdx, rbx);
    a.jcc(CC::NE, fail);
    a.lea(rax, st(0));
    a.alu(Alu::Cmp, rax, M{rbx, kCapCtxAt});
    a.jcc(CC::NE, fail);
    a.load32(rax, M{rbx, kCountAt});
    a.alu(Alu::Cmp, rax, st(offsetof(CapRuntimeState, region_count)));
    a.jcc(CC::NE, fail);
    a.imm(rcx, 0);
    const Asm::Label cmp_loop = a.here();
    a.load(rax, M{rbx, kBoundsAt, rcx, 8});
    a.alu(Alu::Cmp, rax, st(offsetof(CapRuntimeState, shadow), rcx));
    a.jcc(CC::NE, fail);
    a.inc(rcx);
    a.alu(Alu::Cmp, rcx, int32_t(3 * abi::kKernelCtxMaxRegions));
    a.jcc(CC::B, cmp_loop);

    // 2. op_id in 1..8 (extended: 1..38) and granted: bit permission_op(op_id) of ExeConst::allowed_ops (an extended operation
    //    tests its own bit, allowed_ext_ops: the Stage 1 dispatcher has a handler for every operation)
    const Asm::Label perm_bit = a.label();
    a.lea(rax, M{rbp, -int32_t(kCapOpMin)});
    a.alu(Alu::Cmp, rax, int32_t((ext ? kCapOpLast : kCapOpMax) - kCapOpMin));
    a.jcc(CC::A, fail);
    a.lea(r11, Sym::Ro, cfg.ro_const);
    a.mov(rax, rbp);  // permission_op(op_id); an S2 operation that was not granted keeps its own, always clear, bit
    if (ext) {
        a.alu(Alu::Cmp, rbp, int32_t(kCapOpMax));
        a.jcc(CC::A, perm_bit);
    }
    for (uint32_t op = kCapOpMin; op <= kCapOpMax; ++op) {
        if (permission_op(op) == op || !granted(op)) continue;
        a.imm(rcx, permission_op(op));
        a.alu(Alu::Cmp, rbp, int32_t(op));
        a.cmov(CC::E, rax, rcx);
    }
    if (ext) a.bind(perm_bit);
    a.bt(M{r11, int32_t(offsetof(ExeConst, allowed_ops))}, rax);
    a.jcc(CC::AE, fail);

    // 3. operation quota
    a.load(rax, st(offsetof(CapRuntimeState, io_ops)));
    a.alu(Alu::Cmp, rax, M{r11, int32_t(offsetof(ExeConst, max_io_ops))});
    a.jcc(CC::AE, fail);
    a.inc(rax);
    a.store(st(offsetof(CapRuntimeState, io_ops)), rax);

    a.load(r12, M{rbx, kCapArgsAt + 0});
    a.load(r13, M{rbx, kCapArgsAt + 8});
    a.load(r14, M{rbx, kCapArgsAt + 16});
    a.load(r15, M{rbx, kCapArgsAt + 24});
    std::array<Asm::Label, kCapOpMax + 1> handler{};
    for (uint32_t op = kCapOpMin; op <= kCapOpMax; ++op) {
        if (!granted(op)) continue;
        handler[op] = a.label();
        a.alu(Alu::Cmp, rbp, int32_t(op));
        a.jcc(CC::E, handler[op]);
    }
    std::array<Asm::Label, kCapOpLast + 1> xh{};
    if (ext) {
        for (int k = 0; k < 2; ++k) {  // cap_args[4..5]
            a.load(rax, M{rbx, int32_t(abi::cap_arg_offset(size_t(abi::kCapArgsCore + k)))});
            a.store(M{rsp, k ? kX1 : kX0}, rax);
        }
        for (uint32_t op = kCapOpExtMin; op <= kCapOpLast; ++op) {
            if (((cfg.ext_ops >> op) & 1u) == 0) continue;
            xh[op] = a.label();
            a.alu(Alu::Cmp, rbp, int32_t(op));
            a.jcc(CC::E, xh[op]);
        }
    }
    a.jmp(fail);

    // ---- shared snippets ------------------------------------------------------------------------------------------------
    const auto check_buffer = [&](Reg ptr, Reg len, bool writable) {
        a.mov(rdi, ptr);
        a.mov(rsi, len);
        a.imm(rdx, writable ? 1 : 0);
        a.call(bounds);
        a.test32(rax, rax);
        a.jcc(CC::E, fail);
    };
    const auto check_bytes = [&](Reg len) {  // io_bytes + len <= max_io_bytes, without wrap
        a.load(rax, st(offsetof(CapRuntimeState, io_bytes)));
        a.alu(Alu::Add, rax, len);
        a.jcc(CC::B, fail);
        a.lea(r11, Sym::Ro, cfg.ro_const);
        a.alu(Alu::Cmp, rax, M{r11, int32_t(offsetof(ExeConst, max_io_bytes))});
        a.jcc(CC::A, fail);
    };
    const auto charge = [&](Reg n) { a.alu(Alu::Add, st(offsetof(CapRuntimeState, io_bytes)), n); };
    // rbp = GetStdHandle(id) | fd
    const auto std_handle = [&](uint32_t win_id, uint32_t fd) {
        if (!win) {
            a.imm(rbp, fd);
            return;
        }
        a.imm(rcx, win_id);
        a.call_iat(kGetStdHandle);
        a.mov(rbp, rax);
        a.lea(rax, M{rbp, -1});
        a.alu(Alu::Cmp, rax, -3);  // NULL (-> UINT64_MAX) and INVALID_HANDLE_VALUE (-> UINT64_MAX - 1) are no handles
        a.jcc(CC::A, fail);
    };
    // Windows: r8d = min(r15, 1 MiB): the DWORD length of one transfer
    const auto chunk = [&] {
        a.imm(r8, 1u << 20);
        a.alu(Alu::Cmp, r15, r8);
        a.cmov(CC::B, r8, r15);
    };
    // Writes [r14, r14 + r15) to rbp completely; falls through when done.
    const auto write_all = [&](Asm::Label on_error) {
        const Asm::Label loop = a.here(), done = a.label();
        a.test(r15, r15);
        a.jcc(CC::E, done);
        if (win) {
            chunk();
            a.mov(rcx, rbp);
            a.mov(rdx, r14);
            a.lea(r9, M{rsp, kLocal0});
            a.store_imm(M{rsp, kLocal0}, 0);
            a.store_imm(M{rsp, 32}, 0);  // lpOverlapped
            a.call_iat(kWriteFile);
            a.test32(rax, rax);
            a.jcc(CC::E, on_error);
            a.load32(rax, M{rsp, kLocal0});
        } else {
            a.imm(rax, 1);  // SYS_write
            a.mov(rdi, rbp);
            a.mov(rsi, r14);
            a.mov(rdx, r15);
            a.syscall();
            a.alu(Alu::Cmp, rax, -4);  // EINTR
            a.jcc(CC::E, loop);
        }
        a.test(rax, rax);
        a.jcc(CC::LE, on_error);  // an error, or no progress
        a.alu(Alu::Cmp, rax, r15);
        a.jcc(CC::A, on_error);
        a.alu(Alu::Add, r14, rax);
        a.alu(Alu::Sub, r15, rax);
        a.jmp(loop);
        a.bind(done);
    };
    // Reads from rbp into [r14, r14 + r15), r12 += bytes read; until full or EOF (one successful transfer when `once`).
    const auto read_some = [&](bool once, Asm::Label on_error) {
        const Asm::Label loop = a.here(), done = a.label();
        a.test(r15, r15);
        a.jcc(CC::E, done);
        if (win) {
            const Asm::Label ok = a.label();
            chunk();
            a.mov(rcx, rbp);
            a.mov(rdx, r14);
            a.lea(r9, M{rsp, kLocal0});
            a.store_imm(M{rsp, kLocal0}, 0);
            a.store_imm(M{rsp, 32}, 0);
            a.call_iat(kReadFile);
            a.test32(rax, rax);
            a.jcc(CC::NE, ok);
            a.load_teb_last_error(rax);
            a.alu(Alu::Cmp, rax, 109);  // ERROR_BROKEN_PIPE: the writer closed the pipe == end of input
            a.jcc(CC::E, done);
            a.alu(Alu::Cmp, rax, 38);   // ERROR_HANDLE_EOF
            a.jcc(CC::E, done);
            a.jmp(on_error);
            a.bind(ok);
            a.load32(rax, M{rsp, kLocal0});
        } else {
            a.imm(rax, 0);  // SYS_read
            a.mov(rdi, rbp);
            a.mov(rsi, r14);
            a.mov(rdx, r15);
            a.syscall();
            a.alu(Alu::Cmp, rax, -4);
            a.jcc(CC::E, loop);
        }
        a.test(rax, rax);
        a.jcc(CC::S, on_error);
        a.jcc(CC::E, done);
        a.alu(Alu::Cmp, rax, r15);
        a.jcc(CC::A, on_error);
        a.alu(Alu::Add, r12, rax);
        if (!once) {
            a.alu(Alu::Add, r14, rax);
            a.alu(Alu::Sub, r15, rax);
            a.jmp(loop);
        }
        a.bind(done);
    };
    // rbp = open(path_buf); fails out on error
    const auto open_path = [&](bool write, uint32_t mode = 0644) {
        if (win) {
            a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
            a.imm(rdx, write ? 0x40000000u : 0x80000000u);  // GENERIC_WRITE | GENERIC_READ
            a.imm(r8, write ? 1 : 7);                       // FILE_SHARE_READ | (READ | WRITE | DELETE)
            a.imm(r9, 0);
            a.store_imm(M{rsp, 32}, write ? 2 : 3);         // CREATE_ALWAYS | OPEN_EXISTING
            a.store_imm(M{rsp, 40}, 0x80);                  // FILE_ATTRIBUTE_NORMAL
            a.store_imm(M{rsp, 48}, 0);
            a.call_iat(kCreateFileA);
            a.alu(Alu::Cmp, rax, -1);                       // INVALID_HANDLE_VALUE
            a.jcc(CC::E, fail);
        } else {
            const Asm::Label again = a.here();
            a.imm(rax, 257);                                // SYS_openat
            a.imm(rdi, uint64_t(int64_t(-100)));            // AT_FDCWD
            a.lea(rsi, st(offsetof(CapRuntimeState, path_buf)));
            a.imm(rdx, write ? 0x241 : 0);                  // O_WRONLY | O_CREAT | O_TRUNC, or O_RDONLY
            a.imm(r10, write ? mode : 0);
            a.syscall();
            a.alu(Alu::Cmp, rax, -4);
            a.jcc(CC::E, again);
            a.test(rax, rax);
            a.jcc(CC::S, fail);
        }
        a.mov(rbp, rax);
    };
    const auto close_handle = [&](bool checked) {
        if (win) {
            a.mov(rcx, rbp);
            a.call_iat(kCloseHandle);
            if (checked) {
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
            }
        } else {
            a.imm(rax, 3);  // SYS_close (never retried: the descriptor is released even on EINTR)
            a.mov(rdi, rbp);
            a.syscall();
            if (checked) {
                const Asm::Label ok = a.label();
                a.alu(Alu::Cmp, rax, -4);
                a.jcc(CC::E, ok);
                a.test(rax, rax);
                a.jcc(CC::S, fail);
                a.bind(ok);
            }
        }
    };

    // ---- handlers -------------------------------------------------------------------------------------------------------
    if (granted(kOpStdioWrite)) {  // (buf, len) -> len
        a.bind(handler[kOpStdioWrite]);
        check_buffer(r12, r13, false);
        check_bytes(r13);
        std_handle(uint32_t(-11), 1);
        a.mov(r14, r12);
        a.mov(r15, r13);
        write_all(fail);
        charge(r13);
        a.mov(rax, r13);
        a.jmp(leave);
    }
    if (granted(kOpStdioRead)) {  // (buf, cap) -> bytes read, 0 at end of input
        a.bind(handler[kOpStdioRead]);
        check_buffer(r12, r13, true);
        check_bytes(r13);
        std_handle(uint32_t(-10), 0);
        a.mov(r14, r12);
        a.mov(r15, r13);
        a.imm(r12, 0);
        read_some(/*once=*/true, fail);
        charge(r12);
        a.mov(rax, r12);
        a.jmp(leave);
    }
    if (granted(kOpFsRead)) {  // (path, path_len, out, out_cap) -> bytes read
        const Asm::Label io_error = a.label();
        a.bind(handler[kOpFsRead]);
        check_buffer(r12, r13, false);
        check_buffer(r14, r15, true);
        a.call(take_path);
        check_bytes(r15);
        open_path(false);
        a.imm(r12, 0);
        read_some(/*once=*/false, io_error);
        close_handle(false);
        charge(r12);
        a.mov(rax, r12);
        a.jmp(leave);
        a.bind(io_error);
        close_handle(false);
        a.jmp(fail);
    }
    // (path, path_len, data, data_len) -> data_len; cap.fs_write_exec also gives the file mode 0755 (Linux)
    for (const uint32_t op : {uint32_t(kOpFsWrite), uint32_t(kOpFsWriteExec)}) {
        if (!granted(op)) continue;
        const bool exec = op == kOpFsWriteExec;
        const Asm::Label io_error = a.label();
        a.bind(handler[op]);
        check_buffer(r12, r13, false);
        check_buffer(r14, r15, false);
        a.call(take_path);
        check_bytes(r15);
        open_path(true, exec ? 0755 : 0644);
        a.mov(r12, r15);
        write_all(io_error);
        if (exec && !win) {                // an existing file keeps its mode across O_CREAT, and the umask filters a new one
            a.imm(rax, 91);                // SYS_fchmod
            a.mov(rdi, rbp);
            a.imm(rsi, 0755);
            a.syscall();
            a.test(rax, rax);
            a.jcc(CC::NE, io_error);
        }
        close_handle(true);
        charge(r12);
        a.mov(rax, r12);
        a.jmp(leave);
        a.bind(io_error);
        close_handle(false);
        a.jmp(fail);
    }
    if (granted(kOpClockNs)) {  // () -> monotonic nanoseconds
        a.bind(handler[kOpClockNs]);
        if (win) {
            a.lea(rcx, M{rsp, kLocal0});
            a.call_iat(kQueryPerformanceCounter);
            a.test32(rax, rax);
            a.jcc(CC::E, fail);
            a.lea(rcx, M{rsp, kLocal1});
            a.call_iat(kQueryPerformanceFrequency);
            a.test32(rax, rax);
            a.jcc(CC::E, fail);
            a.load(rax, M{rsp, kLocal0});
            a.imm(rcx, 1000000000);
            a.mul(rcx);                    // rdx:rax = qpc * 1e9 (128 bits)
            a.load(rcx, M{rsp, kLocal1});
            a.alu(Alu::Cmp, rdx, rcx);     // the quotient fits 64 bits (and the divisor is not zero)
            a.jcc(CC::AE, fail);
            a.div(rcx);
        } else {
            a.imm(rax, 228);               // SYS_clock_gettime
            a.imm(rdi, 1);                 // CLOCK_MONOTONIC
            a.lea(rsi, st(offsetof(CapRuntimeState, scratch)));
            a.syscall();
            a.test(rax, rax);
            a.jcc(CC::NE, fail);
            a.load(rax, st(offsetof(CapRuntimeState, scratch)));
            a.imm(rcx, 1000000000);
            a.mul(rcx);
            a.alu(Alu::Add, rax, st(offsetof(CapRuntimeState, scratch) + 8));
        }
        a.jmp(leave);
    }
    if (granted(kOpArgsCopy)) {  // (idx, out, out_cap) -> full length; copies min(length, out_cap)
        a.bind(handler[kOpArgsCopy]);
        check_buffer(r13, r14, true);
        a.alu(Alu::Cmp, r12, st(offsetof(CapRuntimeState, argc_user)));
        a.jcc(CC::AE, fail);
        a.load(r15, st(offsetof(CapRuntimeState, argv_lens), r12));
        a.mov(rbp, r15);
        a.alu(Alu::Cmp, r14, r15);
        a.cmov(CC::B, rbp, r14);           // rbp = min(length, out_cap)
        check_bytes(rbp);
        charge(rbp);
        a.load(rsi, st(offsetof(CapRuntimeState, argv_ptrs), r12));
        a.mov(rdi, r13);
        a.mov(rcx, rbp);
        a.rep_movsb();
        a.mov(rax, r15);
        a.jmp(leave);
    }
    if (granted(kOpArgsCount)) {  // () -> number of user arguments
        a.bind(handler[kOpArgsCount]);
        a.load(rax, st(offsetof(CapRuntimeState, argc_user)));
        a.jmp(leave);
    }

    // ---- Phase 4.4A handlers (ops 9..37): emitted only for the operations the unit uses ---------------------------------
    if (ext) {
        const auto ex = [&](size_t field, int index = -1, int scale = 8) { return M{rbx, int32_t(L.ext_at + field), index, scale}; };
        const auto has = [&](uint32_t op) { return ((cfg.ext_ops >> op) & 1u) != 0; };
        const auto sys = [&](uint32_t nr) {
            a.imm(rax, nr);
            a.syscall();
        };
        const auto ws2 = [&](uint32_t k) { a.call_mem(ex(offsetof(ExtState, ws2) + 8 * k)); };
        // rdi = &table[h - 1] for a handle 1..64, else fail (clobbers rax)
        const auto slot_of = [&](Reg h, size_t table, uint8_t shift) {
            a.lea(rax, M{h, -1});
            a.alu(Alu::Cmp, rax, int32_t(kExtSlots - 1));
            a.jcc(CC::A, fail);
            a.shl(rax, shift);
            a.lea(rdi, ex(table, rax, 1));
        };
        // rdi = &first free entry (its qword `key` is zero), rsi = its handle (index + 1); `full` when none is free
        const auto free_slot = [&](size_t table, uint8_t shift, int32_t key, Asm::Label full) {
            const Asm::Label found = a.label();
            a.imm(rsi, 0);
            const Asm::Label loop = a.here();
            a.mov(rax, rsi);
            a.shl(rax, shift);
            a.lea(rdi, ex(table, rax, 1));
            a.load(rax, M{rdi, key});
            a.test(rax, rax);
            a.jcc(CC::E, found);
            a.inc(rsi);
            a.alu(Alu::Cmp, rsi, int32_t(kExtSlots));
            a.jcc(CC::B, loop);
            a.jmp(full);
            a.bind(found);
            a.inc(rsi);
        };
        // fd entry {OS handle, open flags}: rdi = entry, rbp = OS handle; `need` = a required flag bit (0: any open fd)
        const auto fd_of = [&](Reg h, int32_t need) {
            slot_of(h, offsetof(ExtState, fds), 4);
            a.load(rax, M{rdi, 8});
            if (need) a.test_imm(rax, need);
            else a.test(rax, rax);
            a.jcc(CC::E, fail);
            a.load(rbp, M{rdi, 0});
        };
        // arena entry {base, cur, max, committed}: rdi = entry
        const auto arena_of = [&](Reg h) {
            slot_of(h, offsetof(ExtState, arenas), 5);
            a.load(rax, M{rdi, 0});
            a.test(rax, rax);
            a.jcc(CC::E, fail);
        };
        // socket entry {OS socket, kind 1 listen / 2 stream / 3 udp}: rdi = entry, rbp = OS socket
        const auto sock_of = [&](Reg h, int32_t kind) {
            slot_of(h, offsetof(ExtState, socks), 4);
            a.load(rax, M{rdi, 8});
            if (kind) {
                a.alu(Alu::Cmp, rax, kind);
                a.jcc(CC::NE, fail);
            } else {
                a.test(rax, rax);
                a.jcc(CC::E, fail);
            }
            a.load(rbp, M{rdi, 0});
        };
        // ip < 2^32, port < 2^16 (and != 0 for a destination)
        const auto addr_check = [&](Reg ip, Reg port, bool dest) {
            a.mov(rax, ip);
            a.shr(rax, 32);
            a.jcc(CC::NE, fail);
            a.alu(Alu::Cmp, port, 65535);
            a.jcc(CC::A, fail);
            if (dest) {
                a.test(port, port);
                a.jcc(CC::E, fail);
            }
        };
        // sockaddr_in {AF_INET, htons(port), htonl(ip), 0}
        const auto build_sa = [&](Reg ip, Reg port) {
            a.mov32(rax, ip);
            a.bswap32(rax);
            a.shl(rax, 32);
            a.mov(rcx, port);
            a.alu(Alu::And, rcx, 0xFF);
            a.shl(rcx, 24);
            a.alu(Alu::Or, rax, rcx);
            a.mov(rcx, port);
            a.shr(rcx, 8);
            a.alu(Alu::And, rcx, 0xFF);
            a.shl(rcx, 16);
            a.alu(Alu::Or, rax, rcx);
            a.alu(Alu::Or, rax, 2);
            a.store(ex(offsetof(ExtState, sa)), rax);
            a.store_imm(ex(offsetof(ExtState, sa) + 8), 0);
        };
        const Asm::Label ws2_ready = a.label(), strcmp_sub = a.label(), sock_close_fail = a.label();
        bool need_ws2 = false, need_strcmp = false, need_sock_close = false;
        // rbp = a new socket (fails out)
        const auto new_sock = [&](int type) {
            if (win) {
                need_ws2 = true;
                a.call(ws2_ready);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
                a.imm(rcx, 2);
                a.imm(rdx, uint32_t(type));
                a.imm(r8, type == 1 ? 6 : 17);
                ws2(kWs2Socket);
                a.alu(Alu::Cmp, rax, -1);
                a.jcc(CC::E, fail);
            } else {
                a.imm(rdi, 2);
                a.imm(rsi, uint32_t(type) | 0x80000u);  // SOCK_CLOEXEC
                a.imm(rdx, 0);
                sys(41);  // socket
                a.test(rax, rax);
                a.jcc(CC::S, fail);
            }
            a.mov(rbp, rax);
        };
        const auto close_sock = [&] {
            if (win) {
                a.mov(rcx, rbp);
                ws2(kWs2Closesocket);
            } else {
                a.mov(rdi, rbp);
                sys(3);
            }
        };
        // store rbp in a free socket slot of `kind`; rax = handle (full: close + fail)
        const auto put_sock = [&](int32_t kind) {
            need_sock_close = true;
            free_slot(offsetof(ExtState, socks), 4, 8, sock_close_fail);
            a.store(M{rdi, 0}, rbp);
            a.store_imm(M{rdi, 8}, kind);
            a.mov(rax, rsi);
            a.jmp(leave);
        };
        // rax = 1 when socket rbp is ready for `events` within min(ms, 60000) ms, 0 on timeout; leaves through `on_error`
        // (default: fail) on an error. Windows: `events` 1 waits for readability, 4 for a finished connect (writable; an
        // exception fails).
        const auto wait_sock = [&](Reg ms, int events, std::optional<Asm::Label> on_error = std::nullopt) {
            const Asm::Label err = on_error.value_or(fail);
            a.mov(rax, ms);
            a.imm(rcx, 60000);
            a.alu(Alu::Cmp, rax, rcx);
            a.cmov(CC::A, rax, rcx);
            if (win) {
                a.imm(rdx, 0);
                a.imm(rcx, 1000);
                a.div(rcx);
                a.store32(ex(offsetof(ExtState, tv)), rax);
                a.mov(rax, rdx);
                a.imm(rcx, 1000);
                a.mul(rcx);
                a.store32(ex(offsetof(ExtState, tv) + 4), rax);
                for (size_t set : {offsetof(ExtState, fdr), offsetof(ExtState, fdw), offsetof(ExtState, fde)}) {
                    a.store_imm(ex(set), 1);
                    a.store(ex(set + 8), rbp);
                }
                a.imm(rcx, 0);
                if (events == 1) {
                    a.lea(rdx, ex(offsetof(ExtState, fdr)));
                    a.imm(r8, 0);
                    a.imm(r9, 0);
                } else {
                    a.imm(rdx, 0);
                    a.lea(r8, ex(offsetof(ExtState, fdw)));
                    a.lea(r9, ex(offsetof(ExtState, fde)));
                }
                a.lea(rax, ex(offsetof(ExtState, tv)));
                a.store(M{rsp, 32}, rax);
                ws2(kWs2Select);
                a.normalize_rax(ScalarTy::I32);
                a.test(rax, rax);
                a.jcc(CC::S, err);
                if (events != 1) {
                    const Asm::Label done = a.label();
                    a.jcc(CC::E, done);
                    a.load32(rax, ex(offsetof(ExtState, fde)));
                    a.test32(rax, rax);
                    a.jcc(CC::NE, err);
                    a.load32(rax, ex(offsetof(ExtState, fdw)));
                    a.bind(done);
                }
            } else {
                a.store(M{rsp, kL6}, rax);
                a.imm(rax, uint32_t(events));
                a.shl(rax, 32);
                a.alu(Alu::Or, rax, rbp);
                a.store(ex(offsetof(ExtState, pfd)), rax);
                const Asm::Label again = a.here();
                a.lea(rdi, ex(offsetof(ExtState, pfd)));
                a.imm(rsi, 1);
                a.load(rdx, M{rsp, kL6});
                sys(7);  // poll
                a.alu(Alu::Cmp, rax, -4);
                a.jcc(CC::E, again);
                a.test(rax, rax);
                a.jcc(CC::S, err);
                if (events != 1) {
                    const Asm::Label done = a.label();
                    a.jcc(CC::E, done);
                    a.load(rax, ex(offsetof(ExtState, pfd)));
                    a.shr(rax, 48);
                    a.test_imm(rax, 0x18);  // POLLERR | POLLHUP
                    a.jcc(CC::NE, err);
                    a.imm(rax, 1);
                    a.bind(done);
                }
            }
        };

        if (has(kOpStderrWrite)) {  // (buf, len) -> len
            a.bind(xh[kOpStderrWrite]);
            check_buffer(r12, r13, false);
            check_bytes(r13);
            std_handle(uint32_t(-12), 2);
            a.mov(r14, r12);
            a.mov(r15, r13);
            write_all(fail);
            charge(r13);
            a.mov(rax, r13);
            a.jmp(leave);
        }
        if (has(kOpEnvGet)) {  // (name, name_len, out, out_cap) -> value length
            const Asm::Label got = a.label();
            a.bind(xh[kOpEnvGet]);
            check_buffer(r12, r13, false);
            check_buffer(r14, r15, true);
            a.call(take_path);  // 1..4096 bytes, no NUL
            {
                const Asm::Label loop = a.label(), ok = a.label();
                a.imm(rcx, 0);
                a.bind(loop);
                a.alu(Alu::Cmp, rcx, r13);
                a.jcc(CC::AE, ok);
                a.load8(rax, st(offsetof(CapRuntimeState, path_buf), rcx, 1));
                a.alu(Alu::Cmp, rax, '=');
                a.jcc(CC::E, fail);
                a.inc(rcx);
                a.jmp(loop);
                a.bind(ok);
            }
            if (win) {
                a.clear_teb_last_error();
                a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                a.lea(rdx, ex(offsetof(ExtState, names)));
                a.imm(r8, kExtNamesBytes);
                a.call_iat(kGetEnvironmentVariableA);
                a.mov32(rbp, rax);
                const Asm::Label nonzero = a.label();
                a.test(rbp, rbp);
                a.jcc(CC::NE, nonzero);
                a.load_teb_last_error(rax);
                a.alu(Alu::Cmp, rax, 203);  // ERROR_ENVVAR_NOT_FOUND
                a.jcc(CC::E, fail);
                a.bind(nonzero);
                a.alu(Alu::Cmp, rbp, int32_t(kExtNamesBytes));
                a.jcc(CC::AE, fail);
                a.lea(rsi, ex(offsetof(ExtState, names)));
            } else {
                const Asm::Label env_loop = a.label(), name_loop = a.label(), name_done = a.label(), next = a.label();
                a.load(r8, ex(offsetof(ExtState, envp)));
                a.test(r8, r8);
                a.jcc(CC::E, fail);
                a.bind(env_loop);
                a.load(rdi, M{r8, 0});
                a.test(rdi, rdi);
                a.jcc(CC::E, fail);
                a.imm(rcx, 0);
                a.bind(name_loop);
                a.alu(Alu::Cmp, rcx, r13);
                a.jcc(CC::AE, name_done);
                a.load8(rax, M{rdi, 0, rcx, 1});
                a.load8(rdx, st(offsetof(CapRuntimeState, path_buf), rcx, 1));
                a.alu(Alu::Cmp, rax, rdx);
                a.jcc(CC::NE, next);
                a.inc(rcx);
                a.jmp(name_loop);
                a.bind(name_done);
                a.load8(rax, M{rdi, 0, rcx, 1});
                a.alu(Alu::Cmp, rax, '=');
                a.jcc(CC::NE, next);
                a.lea(rsi, M{rdi, 1, rcx, 1});
                a.imm(rbp, 0);
                const Asm::Label len_loop = a.here();
                a.cmp8(M{rsi, 0, rbp, 1}, 0);
                a.jcc(CC::E, got);
                a.inc(rbp);
                a.jmp(len_loop);
                a.bind(next);
                a.alu(Alu::Add, r8, 8);
                a.jmp(env_loop);
            }
            a.bind(got);  // rsi = value, rbp = its length
            a.alu(Alu::Cmp, rbp, r15);
            a.jcc(CC::A, fail);
            check_bytes(rbp);
            charge(rbp);
            a.mov(rdi, r14);
            a.mov(rcx, rbp);
            a.rep_movsb();
            a.mov(rax, rbp);
            a.jmp(leave);
        }
        if (has(kOpSleepNs)) {  // (ns) -> 0, at most 60 s
            a.bind(xh[kOpSleepNs]);
            a.mov(rax, r12);
            a.imm(rcx, 60'000'000'000ull);
            a.alu(Alu::Cmp, rax, rcx);
            a.cmov(CC::A, rax, rcx);
            if (win) {
                a.alu(Alu::Add, rax, 999999);  // whole milliseconds, rounded up
                a.imm(rdx, 0);
                a.imm(rcx, 1000000);
                a.div(rcx);
                a.mov32(rcx, rax);
                a.call_iat(kSleep);
            } else {
                a.imm(rdx, 0);
                a.imm(rcx, 1000000000);
                a.div(rcx);
                a.store(ex(offsetof(ExtState, ts)), rax);
                a.store(ex(offsetof(ExtState, ts) + 8), rdx);
                const Asm::Label again = a.here();
                a.lea(rdi, ex(offsetof(ExtState, ts)));
                a.lea(rsi, ex(offsetof(ExtState, ts)));  // the remaining time on EINTR
                sys(35);  // nanosleep
                a.alu(Alu::Cmp, rax, -4);
                a.jcc(CC::E, again);
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
            }
            a.imm(rax, 0);
            a.jmp(leave);
        }
        if (has(kOpFsOpen)) {  // (path, path_len, flags) -> fd 1..64
            const Asm::Label bad_close = a.label(), flags_ok = a.label();
            a.bind(xh[kOpFsOpen]);
            check_buffer(r12, r13, false);
            a.mov(rax, r14);
            a.alu(Alu::And, rax, -32);
            a.jcc(CC::NE, fail);
            a.test_imm(r14, 3);
            a.jcc(CC::E, fail);
            a.test_imm(r14, 28);
            a.jcc(CC::E, flags_ok);
            a.test_imm(r14, 2);
            a.jcc(CC::E, fail);
            a.bind(flags_ok);
            {  // read needs fs_read, the write / create / truncate / append bits need fs_write: ExeConst::granted_caps
                const Asm::Label can_read = a.label(), can_write = a.label();
                a.lea(r11, Sym::Ro, cfg.ro_const);
                a.load(rax, M{r11, int32_t(offsetof(ExeConst, granted_caps))});
                a.test_imm(rax, int32_t(kCapFsRead));
                a.jcc(CC::NE, can_read);
                a.test_imm(r14, 1);
                a.jcc(CC::NE, fail);
                a.bind(can_read);
                a.test_imm(rax, int32_t(kCapFsWrite));
                a.jcc(CC::NE, can_write);
                a.test_imm(r14, -2);
                a.jcc(CC::NE, fail);
                a.bind(can_write);
            }
            a.call(take_path);
            free_slot(offsetof(ExtState, fds), 4, 8, fail);
            a.store(M{rsp, kL2}, rdi);
            a.store(M{rsp, kL3}, rsi);
            if (win) {
                a.imm(rdx, 0);
                const Asm::Label w1 = a.label(), w2 = a.label(), nocreate = a.label(), dd = a.label();
                a.test_imm(r14, 1);
                a.jcc(CC::E, w1);
                a.alu(Alu::Or, rdx, INT32_MIN);  // GENERIC_READ (a DWORD argument)
                a.bind(w1);
                a.test_imm(r14, 2);
                a.jcc(CC::E, w2);
                a.alu(Alu::Or, rdx, 0x40000000);            // GENERIC_WRITE
                a.bind(w2);
                a.test_imm(r14, 4);
                a.jcc(CC::E, nocreate);
                a.imm(rax, 4);                               // OPEN_ALWAYS
                a.test_imm(r14, 8);
                a.jcc(CC::E, dd);
                a.imm(rax, 2);                               // CREATE_ALWAYS
                a.jmp(dd);
                a.bind(nocreate);
                a.imm(rax, 3);                               // OPEN_EXISTING
                a.test_imm(r14, 8);
                a.jcc(CC::E, dd);
                a.imm(rax, 5);                               // TRUNCATE_EXISTING
                a.bind(dd);
                a.store(M{rsp, 32}, rax);
                a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                a.imm(r8, 7);                                // FILE_SHARE_READ | WRITE | DELETE
                a.imm(r9, 0);
                a.store_imm(M{rsp, 40}, 0x80);
                a.store_imm(M{rsp, 48}, 0);
                a.call_iat(kCreateFileA);
                a.alu(Alu::Cmp, rax, -1);
                a.jcc(CC::E, fail);
                a.mov(rbp, rax);
                a.mov(rcx, rbp);
                a.call_iat(kGetFileType);
                a.mov32(rax, rax);
                a.alu(Alu::Cmp, rax, 1);                     // FILE_TYPE_DISK
                a.jcc(CC::NE, bad_close);
            } else {
                a.mov32(rax, r14);
                a.alu(Alu::And, rax, 3);
                a.lea(rdx, M{rax, -1});                      // O_RDONLY 0 | O_WRONLY 1 | O_RDWR 2
                a.alu(Alu::Or, rdx, 0x80000);                // O_CLOEXEC
                for (const auto& [bit, flag] : {std::pair{4, 0x40}, std::pair{8, 0x200}, std::pair{16, 0x400}}) {
                    const Asm::Label skip = a.label();
                    a.test_imm(r14, bit);
                    a.jcc(CC::E, skip);
                    a.alu(Alu::Or, rdx, flag);               // O_CREAT | O_TRUNC | O_APPEND
                    a.bind(skip);
                }
                a.store(M{rsp, kL4}, rdx);
                const Asm::Label again = a.here();
                a.imm(rdi, uint64_t(int64_t(-100)));
                a.lea(rsi, st(offsetof(CapRuntimeState, path_buf)));
                a.load(rdx, M{rsp, kL4});
                a.imm(r10, 0644);
                sys(257);  // openat
                a.alu(Alu::Cmp, rax, -4);
                a.jcc(CC::E, again);
                a.test(rax, rax);
                a.jcc(CC::S, fail);
                a.mov(rbp, rax);
                a.mov(rdi, rbp);
                a.lea(rsi, ex(offsetof(ExtState, stat)));
                sys(5);  // fstat
                a.test(rax, rax);
                a.jcc(CC::NE, bad_close);
                a.load32(rax, ex(offsetof(ExtState, stat) + 24));
                a.alu(Alu::And, rax, 0xF000);
                a.alu(Alu::Cmp, rax, 0x8000);                // S_IFREG
                a.jcc(CC::NE, bad_close);
            }
            a.load(rdi, M{rsp, kL2});
            a.store(M{rdi, 0}, rbp);
            a.store(M{rdi, 8}, r14);
            a.load(rax, M{rsp, kL3});
            a.jmp(leave);
            a.bind(bad_close);
            close_handle(false);
            a.jmp(fail);
        }
        if (has(kOpFsFdRead)) {  // (fd, out, out_cap) -> bytes read (0: end of file)
            a.bind(xh[kOpFsFdRead]);
            check_buffer(r13, r14, true);
            fd_of(r12, 1);
            check_bytes(r14);
            a.imm(rax, 1u << 30);
            a.mov(r15, r14);
            a.alu(Alu::Cmp, r15, rax);
            a.cmov(CC::A, r15, rax);
            a.mov(r14, r13);
            a.imm(r12, 0);
            read_some(/*once=*/true, fail);
            charge(r12);
            a.mov(rax, r12);
            a.jmp(leave);
        }
        if (has(kOpFsFdWrite)) {  // (fd, buf, len) -> len
            a.bind(xh[kOpFsFdWrite]);
            check_buffer(r13, r14, false);
            fd_of(r12, 2);
            check_bytes(r14);
            if (win) {
                const Asm::Label noapp = a.label();
                a.load(rax, M{rdi, 8});
                a.test_imm(rax, 16);
                a.jcc(CC::E, noapp);
                a.mov(rcx, rbp);
                a.imm(rdx, 0);
                a.imm(r8, 0);
                a.imm(r9, 2);  // FILE_END
                a.call_iat(kSetFilePointerEx);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
                a.bind(noapp);
            }
            a.store(M{rsp, kL2}, r14);
            a.mov(r15, r14);
            a.mov(r14, r13);
            write_all(fail);
            a.load(rax, M{rsp, kL2});
            charge(rax);
            a.jmp(leave);
        }
        if (has(kOpFsSeek)) {  // (fd, offset_i64, whence 0 / 1 / 2) -> new absolute offset
            a.bind(xh[kOpFsSeek]);
            fd_of(r12, 0);
            a.alu(Alu::Cmp, r14, 2);
            a.jcc(CC::A, fail);
            if (win) {
                a.mov(rcx, rbp);
                a.mov(rdx, r13);
                a.lea(r8, M{rsp, kLocal0});
                a.mov(r9, r14);
                a.call_iat(kSetFilePointerEx);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
                a.load(rax, M{rsp, kLocal0});
            } else {
                a.mov(rdi, rbp);
                a.mov(rsi, r13);
                a.mov(rdx, r14);
                sys(8);  // lseek
            }
            a.test(rax, rax);
            a.jcc(CC::S, fail);
            a.jmp(leave);
        }
        if (has(kOpFsClose)) {  // (fd) -> 0
            a.bind(xh[kOpFsClose]);
            fd_of(r12, 0);
            a.store(M{rsp, kL2}, rdi);
            close_handle(false);
            a.load(rdi, M{rsp, kL2});
            a.store_imm(M{rdi, 0}, 0);
            a.store_imm(M{rdi, 8}, 0);
            a.imm(rax, 0);
            a.jmp(leave);
        }
        if (has(kOpFsStat)) {  // (path, path_len, meta u64[4]) -> 0; meta = [size, kind 0 / 1 / 2, mtime_ns, mode]
            a.bind(xh[kOpFsStat]);
            check_buffer(r12, r13, false);
            a.imm(r15, 32);
            check_buffer(r14, r15, true);
            a.call(take_path);
            const Asm::Label mz = a.label(), ms = a.label(), sz = a.label();
            if (win) {
                a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                a.imm(rdx, 0);  // GetFileExInfoStandard
                a.lea(r8, ex(offsetof(ExtState, stat)));
                a.call_iat(kGetFileAttributesExA);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
                a.load32(rcx, ex(offsetof(ExtState, stat)));
                a.imm(rax, 0777);
                a.imm(rdx, 0555);
                a.test_imm(rcx, 1);  // FILE_ATTRIBUTE_READONLY
                a.cmov(CC::NE, rax, rdx);
                a.store(M{r14, 24}, rax);
                a.imm(rdx, 0);
                a.imm(r8, 1);
                a.test_imm(rcx, 0x10);  // FILE_ATTRIBUTE_DIRECTORY
                a.cmov(CC::NE, rdx, r8);
                a.store(M{r14, 8}, rdx);
                a.imm(rax, 0);
                a.test(rdx, rdx);
                a.jcc(CC::NE, sz);
                a.load32(rax, ex(offsetof(ExtState, stat) + 28));
                a.shl(rax, 32);
                a.load32(r8, ex(offsetof(ExtState, stat) + 32));
                a.alu(Alu::Or, rax, r8);
                a.bind(sz);
                a.store(M{r14, 0}, rax);
                a.load(rax, ex(offsetof(ExtState, stat) + 20));  // ftLastWriteTime (100 ns since 1601)
                a.imm(rcx, 116444736000000000ull);
                a.alu(Alu::Sub, rax, rcx);
                a.jcc(CC::B, mz);
                a.imm(rcx, 100);
                a.mul(rcx);
                a.jmp(ms);
            } else {
                a.imm(rdi, uint64_t(int64_t(-100)));
                a.lea(rsi, st(offsetof(CapRuntimeState, path_buf)));
                a.lea(rdx, ex(offsetof(ExtState, stat)));
                a.imm(r10, 0);
                sys(262);  // newfstatat
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
                a.load32(rcx, ex(offsetof(ExtState, stat) + 24));  // st_mode
                a.mov(rax, rcx);
                a.alu(Alu::And, rax, 07777);
                a.store(M{r14, 24}, rax);
                a.mov(rax, rcx);
                a.alu(Alu::And, rax, 0xF000);
                a.imm(rdx, 2);
                a.imm(r8, 1);
                a.alu(Alu::Cmp, rax, 0x4000);
                a.cmov(CC::E, rdx, r8);
                a.imm(r8, 0);
                a.alu(Alu::Cmp, rax, 0x8000);
                a.cmov(CC::E, rdx, r8);
                a.store(M{r14, 8}, rdx);
                a.imm(rax, 0);
                a.test(rdx, rdx);
                a.jcc(CC::NE, sz);
                a.load(rax, ex(offsetof(ExtState, stat) + 48));  // st_size
                a.bind(sz);
                a.store(M{r14, 0}, rax);
                a.load(rax, ex(offsetof(ExtState, stat) + 88));  // st_mtim.tv_sec
                a.test(rax, rax);
                a.jcc(CC::S, mz);
                a.imm(rcx, 1000000000);
                a.mul(rcx);
                a.alu(Alu::Add, rax, ex(offsetof(ExtState, stat) + 96));
                a.jmp(ms);
            }
            a.bind(mz);
            a.imm(rax, 0);
            a.bind(ms);
            a.store(M{r14, 16}, rax);
            a.imm(rax, 0);
            a.jmp(leave);
        }
        if (has(kOpFsMkdir)) {  // (path, path_len) -> 0
            a.bind(xh[kOpFsMkdir]);
            check_buffer(r12, r13, false);
            a.call(take_path);
            if (win) {
                a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                a.imm(rdx, 0);
                a.call_iat(kCreateDirectoryA);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
            } else {
                a.imm(rdi, uint64_t(int64_t(-100)));
                a.lea(rsi, st(offsetof(CapRuntimeState, path_buf)));
                a.imm(rdx, 0755);
                sys(258);  // mkdirat
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
            }
            a.imm(rax, 0);
            a.jmp(leave);
        }
        if (has(kOpFsRemove)) {  // (path, path_len) -> 0: a file or an empty directory
            const Asm::Label ok = a.label();
            a.bind(xh[kOpFsRemove]);
            check_buffer(r12, r13, false);
            a.call(take_path);
            if (win) {
                a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                a.call_iat(kDeleteFileA);
                a.test32(rax, rax);
                a.jcc(CC::NE, ok);
                a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                a.call_iat(kRemoveDirectoryA);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
            } else {
                for (const uint32_t flag : {0u, 0x200u}) {  // unlink, then AT_REMOVEDIR
                    a.imm(rdi, uint64_t(int64_t(-100)));
                    a.lea(rsi, st(offsetof(CapRuntimeState, path_buf)));
                    a.imm(rdx, flag);
                    sys(263);  // unlinkat
                    a.test(rax, rax);
                    a.jcc(CC::E, ok);
                }
                a.jmp(fail);
            }
            a.bind(ok);
            a.imm(rax, 0);
            a.jmp(leave);
        }
        if (has(kOpFsReaddir)) {  // (path, path_len, out, out_cap) -> bytes: every name + '\n', byte-wise sorted, no . / ..
            need_strcmp = true;
            const Asm::Label collected = a.label(), overflow = a.label();
            a.bind(xh[kOpFsReaddir]);
            check_buffer(r12, r13, false);
            check_buffer(r14, r15, true);
            a.call(take_path);
            a.lea(rax, ex(offsetof(ExtState, names)));
            a.store(M{rsp, kL2}, rax);  // write cursor of the collected NUL-terminated names
            a.store_imm(M{rsp, kL3}, 0);  // output bytes
            // append the NUL-terminated name at r11 unless it is "." or ".."; jumps to `next` (clobbers rax, rdi)
            const auto take_name = [&](Asm::Label next) {
                const Asm::Label copy = a.label(), cl = a.label();
                a.load8(rax, M{r11, 0});
                a.alu(Alu::Cmp, rax, '.');
                a.jcc(CC::NE, copy);
                a.load8(rax, M{r11, 1});
                a.test32(rax, rax);
                a.jcc(CC::E, next);
                a.alu(Alu::Cmp, rax, '.');
                a.jcc(CC::NE, copy);
                a.load8(rax, M{r11, 2});
                a.test32(rax, rax);
                a.jcc(CC::E, next);
                a.bind(copy);
                a.load(rdi, M{rsp, kL2});
                a.bind(cl);
                a.lea(rax, ex(offsetof(ExtState, names) + kExtNamesBytes));
                a.alu(Alu::Cmp, rdi, rax);
                a.jcc(CC::AE, overflow);
                a.load8(rax, M{r11, 0});
                a.store8(M{rdi, 0}, rax);
                a.inc(rdi);
                a.inc(r11);
                a.load(rcx, M{rsp, kL3});
                a.inc(rcx);
                a.store(M{rsp, kL3}, rcx);
                a.test32(rax, rax);
                a.jcc(CC::NE, cl);
                a.store(M{rsp, kL2}, rdi);
                a.jmp(next);
            };
            if (win) {
                a.imm(rax, 0x2A5C);  // "\\*"
                a.store32(st(offsetof(CapRuntimeState, path_buf), r13, 1), rax);
                a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                a.lea(rdx, ex(offsetof(ExtState, find)));
                a.call_iat(kFindFirstFileA);
                a.alu(Alu::Cmp, rax, -1);
                a.jcc(CC::E, fail);
                a.mov(rbp, rax);
                const Asm::Label floop = a.here(), next = a.label();
                a.lea(r11, ex(offsetof(ExtState, find) + 44));  // cFileName
                take_name(next);
                a.bind(next);
                a.mov(rcx, rbp);
                a.lea(rdx, ex(offsetof(ExtState, find)));
                a.call_iat(kFindNextFileA);
                a.test32(rax, rax);
                a.jcc(CC::NE, floop);
                a.mov(rcx, rbp);
                a.call_iat(kFindClose);
                a.jmp(collected);
                a.bind(overflow);
                a.mov(rcx, rbp);
                a.call_iat(kFindClose);
                a.jmp(fail);
            } else {
                const Asm::Label again = a.here();
                a.imm(rdi, uint64_t(int64_t(-100)));
                a.lea(rsi, st(offsetof(CapRuntimeState, path_buf)));
                a.imm(rdx, 0x90000);  // O_RDONLY | O_DIRECTORY | O_CLOEXEC
                a.imm(r10, 0);
                sys(257);
                a.alu(Alu::Cmp, rax, -4);
                a.jcc(CC::E, again);
                a.test(rax, rax);
                a.jcc(CC::S, fail);
                a.mov(rbp, rax);
                const Asm::Label outer = a.here(), rec = a.label(), next = a.label(), done = a.label();
                a.mov(rdi, rbp);
                a.lea(rsi, ex(offsetof(ExtState, dents)));
                a.imm(rdx, kExtDentsBytes);
                sys(217);  // getdents64
                a.alu(Alu::Cmp, rax, -4);
                a.jcc(CC::E, outer);
                a.test(rax, rax);
                a.jcc(CC::S, overflow);
                a.jcc(CC::E, done);
                a.store(M{rsp, kL4}, rax);   // bytes in the buffer
                a.store_imm(M{rsp, kL5}, 0); // offset of the next record
                a.bind(rec);
                a.load(r9, M{rsp, kL5});
                a.alu(Alu::Cmp, r9, M{rsp, kL4});
                a.jcc(CC::AE, outer);
                a.lea(r10, ex(offsetof(ExtState, dents), r9, 1));
                a.load16(rdx, M{r10, 16});   // d_reclen
                a.alu(Alu::Add, r9, rdx);
                a.store(M{rsp, kL5}, r9);
                a.lea(r11, M{r10, 19});      // d_name
                take_name(next);
                a.bind(next);
                a.jmp(rec);
                a.bind(done);
                close_handle(false);
                a.jmp(collected);
                a.bind(overflow);
                close_handle(false);
                a.jmp(fail);
            }
            // emit in byte-wise order: each pass appends the smallest name greater than the last one appended
            a.bind(collected);
            a.load(r13, M{rsp, kL3});
            a.alu(Alu::Cmp, r13, r15);
            a.jcc(CC::A, fail);
            check_bytes(r13);
            a.imm(r12, 0);   // last appended name
            a.mov(r15, r14); // output cursor
            const Asm::Label pass = a.here(), scan = a.label(), pass_done = a.label(), all_done = a.label();
            a.imm(rbp, 0);   // best candidate of this pass
            a.lea(r8, ex(offsetof(ExtState, names)));
            a.bind(scan);
            a.alu(Alu::Cmp, r8, M{rsp, kL2});
            a.jcc(CC::AE, pass_done);
            {
                const Asm::Label vs_best = a.label(), take = a.label(), skip = a.label();
                a.test(r12, r12);
                a.jcc(CC::E, vs_best);
                a.mov(rdi, r8);
                a.mov(rsi, r12);
                a.call(strcmp_sub);
                a.test(rax, rax);
                a.jcc(CC::LE, skip);
                a.bind(vs_best);
                a.test(rbp, rbp);
                a.jcc(CC::E, take);
                a.mov(rdi, r8);
                a.mov(rsi, rbp);
                a.call(strcmp_sub);
                a.test(rax, rax);
                a.jcc(CC::NS, skip);
                a.bind(take);
                a.mov(rbp, r8);
                a.bind(skip);
                const Asm::Label l2 = a.here();
                a.load8(rax, M{r8, 0});
                a.inc(r8);
                a.test32(rax, rax);
                a.jcc(CC::NE, l2);
                a.jmp(scan);
            }
            a.bind(pass_done);
            a.test(rbp, rbp);
            a.jcc(CC::E, all_done);
            {
                const Asm::Label nl = a.label();
                a.mov(r8, rbp);
                const Asm::Label body = a.here();
                a.load8(rax, M{r8, 0});
                a.test32(rax, rax);
                a.jcc(CC::E, nl);
                a.store8(M{r15, 0}, rax);
                a.inc(r15);
                a.inc(r8);
                a.jmp(body);
                a.bind(nl);
                a.imm(rax, '\n');
                a.store8(M{r15, 0}, rax);
                a.inc(r15);
            }
            a.mov(r12, rbp);
            a.jmp(pass);
            a.bind(all_done);
            a.mov(rax, r15);
            a.alu(Alu::Sub, rax, r14);
            charge(rax);
            a.jmp(leave);
        }
        // ---- dynamic arenas: {base, cur, max, committed}; reserve = align(max) + one guard page ------------------------
        if (has(kOpArenaCreate)) {  // (init_bytes, max_bytes) -> handle 1..64
            const Asm::Label ok = a.label();
            a.bind(xh[kOpArenaCreate]);
            a.test(r12, r12);
            a.jcc(CC::E, fail);
            a.alu(Alu::Cmp, r12, r13);
            a.jcc(CC::A, fail);
            a.imm(rax, uint64_t(1) << 32);
            a.alu(Alu::Cmp, r13, rax);
            a.jcc(CC::A, fail);
            a.lea(rcx, Sym::Ro, cfg.ro_alloc);
            a.load(rcx, M{rcx, 0});  // ExeConstExt::max_alloc_bytes
            a.alu(Alu::Cmp, r12, rcx);
            a.jcc(CC::A, fail);
            a.mov(rax, rcx);
            a.alu(Alu::Sub, rax, r12);
            a.load(rdx, ex(offsetof(ExtState, alloc_bytes)));
            a.alu(Alu::Cmp, rdx, rax);
            a.jcc(CC::A, fail);
            free_slot(offsetof(ExtState, arenas), 5, 0, fail);
            a.store(M{rsp, kL2}, rdi);
            a.store(M{rsp, kL3}, rsi);
            a.lea(rax, M{r13, 4095});
            a.alu(Alu::And, rax, -4096);
            a.alu(Alu::Add, rax, 4096);
            a.store(M{rsp, kL4}, rax);  // reserve
            a.lea(rax, M{r12, 4095});
            a.alu(Alu::And, rax, -4096);
            a.store(M{rsp, kL5}, rax);  // commit
            if (win) {
                a.imm(rcx, 0);
                a.load(rdx, M{rsp, kL4});
                a.imm(r8, 0x2000);  // MEM_RESERVE
                a.imm(r9, 1);       // PAGE_NOACCESS
                a.call_iat(kVirtualAlloc);
                a.test(rax, rax);
                a.jcc(CC::E, fail);
                a.mov(rbp, rax);
                a.mov(rcx, rbp);
                a.load(rdx, M{rsp, kL5});
                a.imm(r8, 0x1000);  // MEM_COMMIT
                a.imm(r9, 4);       // PAGE_READWRITE
                a.call_iat(kVirtualAlloc);
                a.test(rax, rax);
                a.jcc(CC::NE, ok);
                a.mov(rcx, rbp);
                a.imm(rdx, 0);
                a.imm(r8, 0x8000);  // MEM_RELEASE
                a.call_iat(kVirtualFree);
                a.jmp(fail);
            } else {
                a.imm(rdi, 0);
                a.load(rsi, M{rsp, kL4});
                a.imm(rdx, 0);          // PROT_NONE
                a.imm(r10, 0x4022);     // MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE
                a.imm(r8, UINT64_MAX);
                a.imm(r9, 0);
                sys(9);  // mmap
                a.alu(Alu::Cmp, rax, -4096);
                a.jcc(CC::A, fail);
                a.mov(rbp, rax);
                a.mov(rdi, rbp);
                a.load(rsi, M{rsp, kL5});
                a.imm(rdx, 3);
                sys(10);  // mprotect
                a.test(rax, rax);
                a.jcc(CC::E, ok);
                a.mov(rdi, rbp);
                a.load(rsi, M{rsp, kL4});
                sys(11);  // munmap
                a.jmp(fail);
            }
            a.bind(ok);
            a.load(rdi, M{rsp, kL2});
            a.store(M{rdi, 0}, rbp);
            a.store(M{rdi, 8}, r12);
            a.store(M{rdi, 16}, r13);
            a.load(rax, M{rsp, kL5});
            a.store(M{rdi, 24}, rax);
            a.alu(Alu::Add, ex(offsetof(ExtState, alloc_bytes)), r12);
            a.load(rax, M{rsp, kL3});
            a.jmp(leave);
        }
        if (has(kOpArenaGrow)) {  // (handle, new_bytes) -> current bytes (monotone, zero-filled)
            const Asm::Label committed = a.label();
            a.bind(xh[kOpArenaGrow]);
            arena_of(r12);
            a.load(rax, M{rdi, 8});
            a.alu(Alu::Cmp, r13, rax);
            a.jcc(CC::BE, leave);  // rax = the current size
            a.load(rcx, M{rdi, 16});
            a.alu(Alu::Cmp, r13, rcx);
            a.jcc(CC::A, fail);
            a.mov(rsi, r13);
            a.alu(Alu::Sub, rsi, rax);  // more
            a.lea(rcx, Sym::Ro, cfg.ro_alloc);
            a.load(rcx, M{rcx, 0});  // ExeConstExt::max_alloc_bytes
            a.alu(Alu::Cmp, rsi, rcx);
            a.jcc(CC::A, fail);
            a.alu(Alu::Sub, rcx, rsi);
            a.load(rdx, ex(offsetof(ExtState, alloc_bytes)));
            a.alu(Alu::Cmp, rdx, rcx);
            a.jcc(CC::A, fail);
            a.store(M{rsp, kL2}, rdi);
            a.store(M{rsp, kL3}, rsi);
            a.lea(rax, M{r13, 4095});
            a.alu(Alu::And, rax, -4096);
            a.store(M{rsp, kL4}, rax);
            a.load(rcx, M{rdi, 24});
            a.alu(Alu::Cmp, rax, rcx);
            a.jcc(CC::BE, committed);
            a.load(r8, M{rsp, kL2});
            if (win) {
                a.load(rcx, M{r8, 0});
                a.alu(Alu::Add, rcx, M{r8, 24});
                a.load(rdx, M{rsp, kL4});
                a.alu(Alu::Sub, rdx, M{r8, 24});
                a.imm(r8, 0x1000);
                a.imm(r9, 4);
                a.call_iat(kVirtualAlloc);
                a.test(rax, rax);
                a.jcc(CC::E, fail);
            } else {
                a.load(rdi, M{r8, 0});
                a.alu(Alu::Add, rdi, M{r8, 24});
                a.load(rsi, M{rsp, kL4});
                a.alu(Alu::Sub, rsi, M{r8, 24});
                a.imm(rdx, 3);
                sys(10);
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
            }
            a.load(rdi, M{rsp, kL2});
            a.load(rax, M{rsp, kL4});
            a.store(M{rdi, 24}, rax);
            a.bind(committed);
            a.load(rdi, M{rsp, kL2});
            a.load(rax, M{rsp, kL3});
            a.alu(Alu::Add, ex(offsetof(ExtState, alloc_bytes)), rax);
            a.store(M{rdi, 8}, r13);
            a.mov(rax, r13);
            a.jmp(leave);
        }
        if (has(kOpArenaLen)) {
            a.bind(xh[kOpArenaLen]);
            arena_of(r12);
            a.load(rax, M{rdi, 8});
            a.jmp(leave);
        }
        for (const uint32_t op : {uint32_t(kOpArenaRead), uint32_t(kOpArenaWrite)}) {  // (handle, byte_off, buf, len) -> len
            if (!has(op)) continue;
            const bool rd = op == kOpArenaRead;
            a.bind(xh[op]);
            check_buffer(r14, r15, rd);
            arena_of(r12);
            a.load(rax, M{rdi, 8});
            a.alu(Alu::Cmp, r13, rax);
            a.jcc(CC::A, fail);
            a.alu(Alu::Sub, rax, r13);
            a.alu(Alu::Cmp, r15, rax);
            a.jcc(CC::A, fail);
            a.load(rax, M{rdi, 0});
            a.alu(Alu::Add, rax, r13);
            a.mov(rdi, rd ? r14 : rax);
            a.mov(rsi, rd ? rax : r14);
            a.mov(rcx, r15);
            a.rep_movsb();
            a.mov(rax, r15);
            a.jmp(leave);
        }
        if (has(kOpArenaFree)) {  // (handle) -> 0; the handle is dead afterwards
            a.bind(xh[kOpArenaFree]);
            arena_of(r12);
            a.load(rax, M{rdi, 8});
            a.alu(Alu::Sub, ex(offsetof(ExtState, alloc_bytes)), rax);
            a.store(M{rsp, kL2}, rdi);
            if (win) {
                a.load(rcx, M{rdi, 0});
                a.imm(rdx, 0);
                a.imm(r8, 0x8000);
                a.call_iat(kVirtualFree);
            } else {
                a.load(rsi, M{rdi, 16});
                a.alu(Alu::Add, rsi, 4095);
                a.alu(Alu::And, rsi, -4096);
                a.alu(Alu::Add, rsi, 4096);
                a.load(rdi, M{rdi, 0});
                sys(11);
            }
            a.load(rdi, M{rsp, kL2});
            for (int32_t q = 0; q < 32; q += 8) a.store_imm(M{rdi, q}, 0);
            a.imm(rax, 0);
            a.jmp(leave);
        }
        // ---- sockets ---------------------------------------------------------------------------------------------------
        for (const uint32_t op : {uint32_t(kOpNetTcpListen), uint32_t(kOpNetUdpBind)}) {  // (ip_u32, port) -> handle
            if (!has(op)) continue;
            const bool tcp = op == kOpNetTcpListen;
            need_sock_close = true;
            a.bind(xh[op]);
            addr_check(r12, r13, false);
            build_sa(r12, r13);
            new_sock(tcp ? 1 : 2);
            if (win) {
                a.mov(rcx, rbp);
                a.lea(rdx, ex(offsetof(ExtState, sa)));
                a.imm(r8, 16);
                ws2(kWs2Bind);
                a.test32(rax, rax);
                a.jcc(CC::NE, sock_close_fail);
                if (tcp) {
                    a.mov(rcx, rbp);
                    a.imm(rdx, 64);
                    ws2(kWs2Listen);
                    a.test32(rax, rax);
                    a.jcc(CC::NE, sock_close_fail);
                }
            } else {
                if (tcp) {
                    a.store_imm(ex(offsetof(ExtState, tmp)), 1);
                    a.mov(rdi, rbp);
                    a.imm(rsi, 1);   // SOL_SOCKET
                    a.imm(rdx, 2);   // SO_REUSEADDR
                    a.lea(r10, ex(offsetof(ExtState, tmp)));
                    a.imm(r8, 4);
                    sys(54);  // setsockopt
                }
                a.mov(rdi, rbp);
                a.lea(rsi, ex(offsetof(ExtState, sa)));
                a.imm(rdx, 16);
                sys(49);  // bind
                a.test(rax, rax);
                a.jcc(CC::NE, sock_close_fail);
                if (tcp) {
                    a.mov(rdi, rbp);
                    a.imm(rsi, 64);
                    sys(50);  // listen
                    a.test(rax, rax);
                    a.jcc(CC::NE, sock_close_fail);
                }
            }
            put_sock(tcp ? 1 : 3);
        }
        if (has(kOpNetLocalPort)) {  // (handle) -> the bound port
            a.bind(xh[kOpNetLocalPort]);
            sock_of(r12, 0);
            a.store_imm(ex(offsetof(ExtState, salen)), 16);
            if (win) {
                a.mov(rcx, rbp);
                a.lea(rdx, ex(offsetof(ExtState, sa)));
                a.lea(r8, ex(offsetof(ExtState, salen)));
                ws2(kWs2Getsockname);
                a.test32(rax, rax);
                a.jcc(CC::NE, fail);
            } else {
                a.mov(rdi, rbp);
                a.lea(rsi, ex(offsetof(ExtState, sa)));
                a.lea(rdx, ex(offsetof(ExtState, salen)));
                sys(51);  // getsockname
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
            }
            a.load8(rax, ex(offsetof(ExtState, sa) + 2));
            a.shl(rax, 8);
            a.load8(rcx, ex(offsetof(ExtState, sa) + 3));
            a.alu(Alu::Or, rax, rcx);
            a.jmp(leave);
        }
        if (has(kOpNetTcpAccept)) {  // (listen, timeout_ms) -> handle | 0 on timeout
            a.bind(xh[kOpNetTcpAccept]);
            sock_of(r12, 1);
            wait_sock(r13, 1);
            a.test(rax, rax);
            a.jcc(CC::E, leave);  // rax = 0
            if (win) {
                a.mov(rcx, rbp);
                a.imm(rdx, 0);
                a.imm(r8, 0);
                ws2(kWs2Accept);
                a.alu(Alu::Cmp, rax, -1);
                a.jcc(CC::E, fail);
            } else {
                a.mov(rdi, rbp);
                a.imm(rsi, 0);
                a.imm(rdx, 0);
                a.imm(r10, 0x80000);  // SOCK_CLOEXEC
                sys(288);  // accept4
                a.test(rax, rax);
                a.jcc(CC::S, fail);
            }
            a.mov(rbp, rax);
            put_sock(2);
        }
        if (has(kOpNetTcpConnect)) {  // (ip_u32, port, timeout_ms) -> handle
            const Asm::Label connected = a.label();
            need_sock_close = true;
            a.bind(xh[kOpNetTcpConnect]);
            addr_check(r12, r13, true);
            build_sa(r12, r13);
            new_sock(1);
            if (win) {
                a.store_imm(ex(offsetof(ExtState, tmp)), 1);
                a.mov(rcx, rbp);
                a.imm(rdx, 0x8004667Eu);  // FIONBIO
                a.lea(r8, ex(offsetof(ExtState, tmp)));
                ws2(kWs2Ioctlsocket);
                a.mov(rcx, rbp);
                a.lea(rdx, ex(offsetof(ExtState, sa)));
                a.imm(r8, 16);
                ws2(kWs2Connect);
                a.test32(rax, rax);
                a.jcc(CC::E, connected);
                a.load_teb_last_error(rax);
                a.alu(Alu::Cmp, rax, 10035);  // WSAEWOULDBLOCK
                a.jcc(CC::NE, sock_close_fail);
                wait_sock(r14, 4, sock_close_fail);
                a.test(rax, rax);
                a.jcc(CC::E, sock_close_fail);
                a.bind(connected);
                a.store_imm(ex(offsetof(ExtState, tmp)), 0);
                a.mov(rcx, rbp);
                a.imm(rdx, 0x8004667Eu);
                a.lea(r8, ex(offsetof(ExtState, tmp)));
                ws2(kWs2Ioctlsocket);
            } else {
                a.mov(rdi, rbp);
                a.imm(rsi, 3);  // F_GETFL
                sys(72);
                a.test(rax, rax);
                a.jcc(CC::S, sock_close_fail);
                a.store(M{rsp, kL5}, rax);
                a.mov(rdi, rbp);
                a.imm(rsi, 4);  // F_SETFL
                a.mov(rdx, rax);
                a.alu(Alu::Or, rdx, 0x800);  // O_NONBLOCK
                sys(72);
                a.mov(rdi, rbp);
                a.lea(rsi, ex(offsetof(ExtState, sa)));
                a.imm(rdx, 16);
                sys(42);  // connect
                a.test(rax, rax);
                a.jcc(CC::E, connected);
                a.alu(Alu::Cmp, rax, -115);  // EINPROGRESS
                a.jcc(CC::NE, sock_close_fail);
                wait_sock(r14, 4, sock_close_fail);
                a.test(rax, rax);
                a.jcc(CC::E, sock_close_fail);
                a.store_imm(ex(offsetof(ExtState, tmp)), 0);
                a.store_imm(ex(offsetof(ExtState, salen)), 4);
                a.mov(rdi, rbp);
                a.imm(rsi, 1);  // SOL_SOCKET
                a.imm(rdx, 4);  // SO_ERROR
                a.lea(r10, ex(offsetof(ExtState, tmp)));
                a.lea(r8, ex(offsetof(ExtState, salen)));
                sys(55);  // getsockopt
                a.test(rax, rax);
                a.jcc(CC::NE, sock_close_fail);
                a.load32(rax, ex(offsetof(ExtState, tmp)));
                a.test32(rax, rax);
                a.jcc(CC::NE, sock_close_fail);
                a.bind(connected);
                a.mov(rdi, rbp);
                a.imm(rsi, 4);
                a.load(rdx, M{rsp, kL5});
                sys(72);
            }
            put_sock(2);
        }
        if (has(kOpNetSend)) {  // (sock, buf, len) -> len
            a.bind(xh[kOpNetSend]);
            check_buffer(r13, r14, false);
            sock_of(r12, 2);
            check_bytes(r14);
            a.store(M{rsp, kL2}, r14);
            const Asm::Label loop = a.here(), done = a.label();
            a.test(r14, r14);
            a.jcc(CC::E, done);
            if (win) {
                a.imm(r8, 1u << 20);
                a.alu(Alu::Cmp, r14, r8);
                a.cmov(CC::B, r8, r14);
                a.mov(rcx, rbp);
                a.mov(rdx, r13);
                a.imm(r9, 0);
                ws2(kWs2Send);
                a.normalize_rax(ScalarTy::I32);
            } else {
                a.imm(rdx, 1u << 20);
                a.alu(Alu::Cmp, r14, rdx);
                a.cmov(CC::B, rdx, r14);
                a.mov(rdi, rbp);
                a.mov(rsi, r13);
                a.imm(r10, 0x4000);  // MSG_NOSIGNAL
                a.imm(r8, 0);
                a.imm(r9, 0);
                sys(44);  // sendto
                a.alu(Alu::Cmp, rax, -4);
                a.jcc(CC::E, loop);
            }
            a.test(rax, rax);
            a.jcc(CC::LE, fail);
            a.alu(Alu::Add, r13, rax);
            a.alu(Alu::Sub, r14, rax);
            a.jmp(loop);
            a.bind(done);
            a.load(rax, M{rsp, kL2});
            charge(rax);
            a.jmp(leave);
        }
        if (has(kOpNetRecv)) {  // (sock, out, out_cap, timeout_ms) -> bytes | 0 EOF | UINT64_MAX - 1 timeout
            const Asm::Label ready = a.label();
            a.bind(xh[kOpNetRecv]);
            check_buffer(r13, r14, true);
            sock_of(r12, 2);
            check_bytes(r14);
            a.imm(rax, 0);
            a.test(r14, r14);
            a.jcc(CC::E, leave);
            wait_sock(r15, 1);
            a.test(rax, rax);
            a.jcc(CC::NE, ready);
            a.imm(rax, UINT64_MAX - 1);
            a.jmp(leave);
            a.bind(ready);
            if (win) {
                a.imm(r8, 1u << 20);
                a.alu(Alu::Cmp, r14, r8);
                a.cmov(CC::B, r8, r14);
                a.mov(rcx, rbp);
                a.mov(rdx, r13);
                a.imm(r9, 0);
                ws2(kWs2Recv);
                a.normalize_rax(ScalarTy::I32);
            } else {
                const Asm::Label again = a.here();
                a.imm(rdx, 1u << 20);
                a.alu(Alu::Cmp, r14, rdx);
                a.cmov(CC::B, rdx, r14);
                a.mov(rdi, rbp);
                a.mov(rsi, r13);
                a.imm(r10, 0);
                a.imm(r8, 0);
                a.imm(r9, 0);
                sys(45);  // recvfrom
                a.alu(Alu::Cmp, rax, -4);
                a.jcc(CC::E, again);
            }
            a.test(rax, rax);
            a.jcc(CC::S, fail);
            a.mov(r12, rax);
            charge(r12);
            a.mov(rax, r12);
            a.jmp(leave);
        }
        if (has(kOpNetClose)) {  // (handle) -> 0
            a.bind(xh[kOpNetClose]);
            sock_of(r12, 0);
            a.store(M{rsp, kL2}, rdi);
            close_sock();
            a.load(rdi, M{rsp, kL2});
            a.store_imm(M{rdi, 0}, 0);
            a.store_imm(M{rdi, 8}, 0);
            a.imm(rax, 0);
            a.jmp(leave);
        }
        if (has(kOpNetUdpSendTo)) {  // (sock, ip_u32, port, buf, len) -> len
            a.bind(xh[kOpNetUdpSendTo]);
            a.load(rsi, M{rsp, kX0});
            check_buffer(r15, rsi, false);
            sock_of(r12, 3);
            addr_check(r13, r14, true);
            a.load(rsi, M{rsp, kX0});
            a.alu(Alu::Cmp, rsi, 65507);
            a.jcc(CC::A, fail);
            check_bytes(rsi);
            build_sa(r13, r14);
            if (win) {
                a.mov(rcx, rbp);
                a.mov(rdx, r15);
                a.load(r8, M{rsp, kX0});
                a.imm(r9, 0);
                a.lea(rax, ex(offsetof(ExtState, sa)));
                a.store(M{rsp, 32}, rax);
                a.store_imm(M{rsp, 40}, 16);
                ws2(kWs2Sendto);
                a.normalize_rax(ScalarTy::I32);
            } else {
                a.mov(rdi, rbp);
                a.mov(rsi, r15);
                a.load(rdx, M{rsp, kX0});
                a.imm(r10, 0);
                a.lea(r8, ex(offsetof(ExtState, sa)));
                a.imm(r9, 16);
                sys(44);
            }
            a.alu(Alu::Cmp, rax, M{rsp, kX0});
            a.jcc(CC::NE, fail);
            charge(rax);
            a.jmp(leave);
        }
        if (has(kOpNetUdpRecvFrom)) {  // (sock, out, out_cap, peer u64[2], timeout_ms) -> bytes | UINT64_MAX - 1 timeout
            const Asm::Label ready = a.label();
            a.bind(xh[kOpNetUdpRecvFrom]);
            check_buffer(r13, r14, true);
            a.imm(rcx, 16);
            check_buffer(r15, rcx, true);
            sock_of(r12, 3);
            check_bytes(r14);
            a.load(rsi, M{rsp, kX0});
            wait_sock(rsi, 1);
            a.test(rax, rax);
            a.jcc(CC::NE, ready);
            a.imm(rax, UINT64_MAX - 1);
            a.jmp(leave);
            a.bind(ready);
            a.store_imm(ex(offsetof(ExtState, salen)), 16);
            if (win) {
                a.imm(r8, 65535);
                a.alu(Alu::Cmp, r14, r8);
                a.cmov(CC::B, r8, r14);
                a.mov(rcx, rbp);
                a.mov(rdx, r13);
                a.imm(r9, 0);
                a.lea(rax, ex(offsetof(ExtState, sa)));
                a.store(M{rsp, 32}, rax);
                a.lea(rax, ex(offsetof(ExtState, salen)));
                a.store(M{rsp, 40}, rax);
                ws2(kWs2Recvfrom);
                a.normalize_rax(ScalarTy::I32);
            } else {
                a.imm(rdx, 65535);
                a.alu(Alu::Cmp, r14, rdx);
                a.cmov(CC::B, rdx, r14);
                a.mov(rdi, rbp);
                a.mov(rsi, r13);
                a.imm(r10, 0);
                a.lea(r8, ex(offsetof(ExtState, sa)));
                a.lea(r9, ex(offsetof(ExtState, salen)));
                sys(45);
            }
            a.test(rax, rax);
            a.jcc(CC::S, fail);
            a.mov(r12, rax);
            a.load32(rax, ex(offsetof(ExtState, sa) + 4));
            a.bswap32(rax);
            a.store(M{r15, 0}, rax);
            a.load8(rax, ex(offsetof(ExtState, sa) + 2));
            a.shl(rax, 8);
            a.load8(rcx, ex(offsetof(ExtState, sa) + 3));
            a.alu(Alu::Or, rax, rcx);
            a.store(M{r15, 8}, rax);
            charge(r12);
            a.mov(rax, r12);
            a.jmp(leave);
        }
        if (has(kOpParallelFor)) {  // (worker_id, count, threads, In, Out, extra) -> the wrapping sum of the worker results
            // Workspace (one VirtualAlloc / mmap per call): T blocks of 512 bytes {entry, begin, end, In, Out, extra, &ctx,
            // result, tid | 0, mxcsr, .., a private KernelCtxExt copy at +128 with cap_ctx = 0}, then (Windows) the thread
            // handles, (Linux) page-aligned: per spawned worker a PROT_NONE guard page + an 8 MiB MAP_NORESERVE stack.
            // Worker 0 runs on this thread; workers 1..T-1 on CreateThread / raw clone threads, joined before returning.
            constexpr int32_t bEntry = 0, bBegin = 8, bEnd = 16, bIn = 24, bOut = 32, bExtra = 40, bCtx = 48, bRes = 56,
                              bTid = 64, bCsr = 72, bCopy = 128;
            constexpr int32_t kCtxBytes = int32_t(sizeof(abi::KernelCtxExt));
            static_assert(bCopy + sizeof(abi::KernelCtxExt) <= kParallelBlockBytes && kParallelBlockBytes == 512);
            static_assert(kParallelMaxThreads * 8 <= 256 && kParallelMaxThreads * kParallelBlockBytes + 256 <= (1u << 30));
            const Asm::Label tramp = a.label(), child = a.label(), disjoint = a.label(), have_t = a.label(), fill = a.label(),
                             spawn = a.label(), spawn_fail = a.label(), spawned = a.label(), join = a.label(),
                             joined = a.label(), release = a.label();
            const auto blk = [&](Reg d, Reg k) {  // d = workspace + k * 512
                a.mov(d, k);
                a.shl(d, 9);
                a.alu(Alu::Add, d, M{rsp, kL2});
            };
            // rax = parallel_bound(count, k, T) = q * k + (r * k) / T without a 128-bit product (clobbers rcx, rdx, r9, r10)
            const auto bound = [&](Reg k) {
                a.mov(rax, r13);
                a.imm(rdx, 0);
                a.load(rcx, M{rsp, kL3});
                a.div(rcx);
                a.mov(r9, rdx);
                a.mul(k);
                a.mov(r10, rax);
                a.mov(rax, r9);
                a.mul(k);
                a.imm(rdx, 0);
                a.div(rcx);
                a.alu(Alu::Add, rax, r10);
            };
            a.bind(xh[kOpParallelFor]);
            // 1. worker id -> kParallelTable row (read-only: {count, rows}); In / Out inside the unit's regions, Out writable, disjoint
            a.lea(rdi, Sym::Ro, cfg.ro_parallel);
            a.alu(Alu::Cmp, r12, M{rdi, 0});
            a.jcc(CC::AE, fail);
            a.lea(rax, M{r12, 0, r12, 2});
            a.lea(rdi, M{rdi, 8, rax, 8});
            a.store(M{rsp, kLocal1}, rdi);
            a.load(rbp, M{rdi, 8});
            check_buffer(r15, rbp, false);
            a.load(rdi, M{rsp, kLocal1});
            a.load(rbp, M{rdi, 16});
            a.load(rcx, M{rsp, kX0});
            check_buffer(rcx, rbp, true);
            a.load(rdi, M{rsp, kLocal1});
            a.mov(rax, r15);
            a.alu(Alu::Add, rax, M{rdi, 8});
            a.load(rcx, M{rsp, kX0});
            a.alu(Alu::Cmp, rax, rcx);
            a.jcc(CC::BE, disjoint);
            a.mov(rax, rcx);
            a.alu(Alu::Add, rax, M{rdi, 16});
            a.alu(Alu::Cmp, rax, r15);
            a.jcc(CC::BE, disjoint);
            a.jmp(fail);
            a.bind(disjoint);
            a.imm(rax, 0);  // count == 0: nothing runs
            a.test(r13, r13);
            a.jcc(CC::E, leave);
            if (body_label != kNoLabel) a.lea(rax, body_label);  // row offsets: from the start of the body ...
            else a.lea(rax, Sym::Entry, 0);                       // ... or (Stage 1 blobs) from the entry function
            a.alu(Alu::Add, rax, M{rdi, 0});
            a.store(M{rsp, kLocal0}, rax);
            // 2. T = min(threads == 0 ? max(hw, 1) : threads, 32, count)
            a.mov(rax, r14);
            a.test(rax, rax);
            a.jcc(CC::NE, have_t);
            if (win) {
                a.imm(rcx, 0xFFFF);  // ALL_PROCESSOR_GROUPS
                a.call_iat(kGetActiveProcessorCount);
                a.mov32(rax, rax);
            } else {  // popcount of sched_getaffinity(0, 256, stat)
                const Asm::Label q = a.label(), bits = a.label(), next = a.label(), done = a.label();
                a.imm(rdi, 0);
                a.imm(rsi, 256);
                a.lea(rdx, ex(offsetof(ExtState, stat)));
                sys(204);
                a.mov(rcx, rax);
                a.imm(r8, 0);
                a.test(rcx, rcx);
                a.jcc(CC::LE, done);
                a.shr(rcx, 3);
                a.imm(r9, 0);
                a.bind(q);
                a.alu(Alu::Cmp, r9, rcx);
                a.jcc(CC::AE, done);
                a.load(rdx, ex(offsetof(ExtState, stat), r9, 8));
                a.bind(bits);
                a.test(rdx, rdx);
                a.jcc(CC::E, next);
                a.lea(rax, M{rdx, -1});
                a.alu(Alu::And, rdx, rax);
                a.inc(r8);
                a.jmp(bits);
                a.bind(next);
                a.inc(r9);
                a.jmp(q);
                a.bind(done);
                a.mov(rax, r8);
            }
            a.imm(rcx, 1);
            a.test(rax, rax);
            a.cmov(CC::E, rax, rcx);
            a.bind(have_t);
            a.imm(rcx, kParallelMaxThreads);
            a.alu(Alu::Cmp, rax, rcx);
            a.cmov(CC::A, rax, rcx);
            a.alu(Alu::Cmp, rax, r13);
            a.cmov(CC::A, rax, r13);
            a.store(M{rsp, kL3}, rax);
            if (L.pool_at != 0) {
                // ---- Phase 4.5 §3: the persistent pool. Workers 1 .. T-1 are threads spawned by the first call that needs
                // them and parked between calls; a call stamps the blocks of its workers with generation gen + 1, publishes it,
                // wakes the parked ones, runs worker 0 here and waits until done == T - 1 (kPoolSpin pauses, then parks).
                const auto po = [&](size_t field) { return M{rbx, int32_t(L.pool_at + field)}; };
                const Asm::Label have_ws = a.label(), pfill = a.label(), pspawn = a.label(), pspawned = a.label(), pwake = a.label(),
                                 pwoken = a.label(), pwait = a.label(), pspin = a.label(), ppark = a.label(), pdone = a.label(),
                                 wentry_linux = a.label(), wentry_win = a.label(), wloop = a.label(), wspin = a.label(), wpark = a.label(),
                                 wreload = a.label(), wgo = a.label();
                constexpr int32_t kWsBytes = int32_t(kParallelMaxThreads * kParallelBlockBytes);
                // 3. the workspace (mapped once) and, on Windows, the caller's done event
                a.load(rax, po(offsetof(PoolState, ws)));
                a.test(rax, rax);
                a.jcc(CC::NE, have_ws);
                if (win) {
                    a.imm(rcx, 0);
                    a.imm(rdx, 0);  // auto-reset
                    a.imm(r8, 0);   // not signaled
                    a.imm(r9, 0);
                    a.call_iat(kCreateEventA);
                    a.test(rax, rax);
                    a.jcc(CC::E, fail);
                    a.store(po(offsetof(PoolState, done_event)), rax);
                    a.imm(rcx, 0);
                    a.imm(rdx, uint64_t(kWsBytes));
                    a.imm(r8, 0x3000);  // MEM_COMMIT | MEM_RESERVE
                    a.imm(r9, 4);       // PAGE_READWRITE
                    a.call_iat(kVirtualAlloc);
                    a.test(rax, rax);
                    a.jcc(CC::E, fail);
                } else {
                    a.imm(rdi, 0);
                    a.imm(rsi, uint64_t(kWsBytes));
                    a.imm(rdx, 3);     // PROT_READ | PROT_WRITE
                    a.imm(r10, 0x22);  // MAP_PRIVATE | MAP_ANONYMOUS
                    a.imm(r8, UINT64_MAX);
                    a.imm(r9, 0);
                    sys(9);
                    a.alu(Alu::Cmp, rax, -4096);
                    a.jcc(CC::A, fail);
                }
                a.store(po(offsetof(PoolState, ws)), rax);
                a.bind(have_ws);
                a.store(M{rsp, kL2}, rax);
                // 4. every block of this call: [b_k, e_k), regions, extra, context copy, MXCSR, generation stamp gen + 1, &PoolState
                a.imm(rbp, 0);
                a.bind(pfill);
                blk(rdi, rbp);
                a.load(rax, M{rsp, kLocal0});
                a.store(M{rdi, bEntry}, rax);
                bound(rbp);
                a.store(M{rdi, bBegin}, rax);
                a.lea(rsi, M{rbp, 1});
                bound(rsi);
                a.store(M{rdi, bEnd}, rax);
                a.store(M{rdi, bIn}, r15);
                a.load(rax, M{rsp, kX0});
                a.store(M{rdi, bOut}, rax);
                a.load(rax, M{rsp, kX1});
                a.store(M{rdi, bExtra}, rax);
                a.lea(rax, M{rdi, bCopy});
                a.store(M{rdi, bCtx}, rax);
                a.store_imm(M{rdi, bRes}, 0);
                a.stmxcsr(M{rdi, bCsr});
                a.load(rax, po(offsetof(PoolState, gen)));
                a.inc(rax);
                a.store(M{rdi, kPoolBlkGen}, rax);
                a.lea(rax, po(0));
                a.store(M{rdi, kPoolBlkPool}, rax);
                a.lea(rdi, M{rdi, bCopy});
                a.lea(rsi, M{rbx, int32_t(kCtxAt)});
                a.imm(rcx, uint64_t(kCtxBytes));
                a.rep_movsb();
                a.store_imm(M{rdi, kCapCtxAt - kCtxBytes}, 0);
                a.inc(rbp);
                a.alu(Alu::Cmp, rbp, M{rsp, kL3});
                a.jcc(CC::B, pfill);
                // 5. spawn workers spawned + 1 .. T - 1 (once per process); each starts at the current generation
                a.load(rbp, po(offsetof(PoolState, spawned)));
                a.inc(rbp);
                a.bind(pspawn);
                a.alu(Alu::Cmp, rbp, M{rsp, kL3});
                a.jcc(CC::AE, pspawned);
                blk(r12, rbp);
                a.load(rax, po(offsetof(PoolState, gen)));
                a.store(M{r12, kPoolBlkSeen}, rax);
                a.store_imm(M{r12, kPoolBlkSleep}, 0);
                if (win) {
                    a.imm(rcx, 0);
                    a.imm(rdx, 0);
                    a.imm(r8, 0);
                    a.imm(r9, 0);
                    a.call_iat(kCreateEventA);
                    a.test(rax, rax);
                    a.jcc(CC::E, fail);
                    a.store(M{r12, kPoolBlkEvent}, rax);
                    a.imm(rcx, 0);
                    a.imm(rdx, kParallelStackBytes);
                    a.lea(r8, wentry_win);
                    a.mov(r9, r12);
                    a.store_imm(M{rsp, 32}, 0x10000);  // STACK_SIZE_PARAM_IS_A_RESERVATION
                    a.store_imm(M{rsp, 40}, 0);
                    a.call_iat(kCreateThread);
                    a.test(rax, rax);
                    a.jcc(CC::E, fail);
                    a.mov(rcx, rax);  // the thread runs on; its handle is not needed
                    a.call_iat(kCloseHandle);
                } else {
                    a.imm(rdi, 0);
                    a.imm(rsi, 4096 + kParallelStackBytes);
                    a.imm(rdx, 3);       // PROT_READ | PROT_WRITE
                    a.imm(r10, 0x4022);  // MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE
                    a.imm(r8, UINT64_MAX);
                    a.imm(r9, 0);
                    sys(9);
                    a.alu(Alu::Cmp, rax, -4096);
                    a.jcc(CC::A, fail);
                    a.mov(r13, rax);
                    a.mov(rdi, rax);
                    a.imm(rsi, 4096);
                    a.imm(rdx, 0);  // PROT_NONE guard page below the stack
                    sys(10);
                    a.test(rax, rax);
                    a.jcc(CC::NE, fail);
                    a.imm(rsi, 4096 + kParallelStackBytes - 16);
                    a.alu(Alu::Add, rsi, r13);
                    a.store(M{rsi, 0}, r12);  // the child takes its block from its new stack
                    a.store_imm(M{r12, bTid}, 1);
                    a.imm(rdi, kParallelCloneFlags);
                    a.imm(rdx, 0);
                    a.lea(r10, M{r12, bTid});
                    a.imm(r8, 0);
                    sys(56);  // clone
                    a.test(rax, rax);
                    a.jcc(CC::E, wentry_linux);
                    a.jcc(CC::S, fail);
                }
                a.store(po(offsetof(PoolState, spawned)), rbp);
                a.inc(rbp);
                a.jmp(pspawn);
                a.bind(pspawned);
                // 6. publish generation gen + 1 to need = T - 1 workers, then wake the parked ones
                a.load(rax, M{rsp, kL3});
                a.alu(Alu::Sub, rax, 1);
                a.store(po(offsetof(PoolState, need)), rax);
                a.store_imm(po(offsetof(PoolState, done)), 0);
                a.load(rax, po(offsetof(PoolState, gen)));
                a.inc(rax);
                a.store(po(offsetof(PoolState, gen)), rax);
                a.mfence();
                a.imm(rbp, 1);
                a.bind(pwake);
                a.alu(Alu::Cmp, rbp, M{rsp, kL3});
                a.jcc(CC::AE, pwoken);
                blk(r12, rbp);
                a.imm(rax, 0);
                a.xchg(M{r12, kPoolBlkSleep}, rax);
                a.inc(rbp);
                a.test(rax, rax);
                a.jcc(CC::E, pwake);
                if (win) {
                    a.load(rcx, M{r12, kPoolBlkEvent});
                    a.call_iat(kSetEvent);
                } else {
                    a.lea(rdi, M{r12, kPoolBlkSleep});
                    a.imm(rsi, kFutexWakePrivate);
                    a.imm(rdx, 1);
                    sys(202);
                }
                a.jmp(pwake);
                a.bind(pwoken);
                // 7. worker 0 on this thread, then wait for done == need
                a.load(rcx, M{rsp, kL2});
                a.call(tramp);
                a.bind(pwait);
                a.imm(rbp, kPoolSpin);
                a.bind(pspin);
                a.load(rax, po(offsetof(PoolState, done)));
                a.alu(Alu::Cmp, rax, po(offsetof(PoolState, need)));
                a.jcc(CC::E, pdone);
                a.pause();
                a.dec(rbp);
                a.jcc(CC::NE, pspin);
                a.imm(rax, 1);
                a.xchg(po(offsetof(PoolState, main_sleep)), rax);
                a.load(rax, po(offsetof(PoolState, done)));
                a.alu(Alu::Cmp, rax, po(offsetof(PoolState, need)));
                a.jcc(CC::NE, ppark);
                a.store_imm(po(offsetof(PoolState, main_sleep)), 0);
                a.jmp(pdone);
                a.bind(ppark);
                if (win) {
                    a.load(rcx, po(offsetof(PoolState, done_event)));
                    a.imm(rdx, 0xFFFFFFFFu);  // INFINITE
                    a.call_iat(kWaitForSingleObject);
                } else {
                    a.lea(rdi, po(offsetof(PoolState, main_sleep)));
                    a.imm(rsi, kFutexWaitPrivate);
                    a.imm(rdx, 1);
                    a.imm(r10, 0);
                    sys(202);
                }
                a.jmp(pwait);
                a.bind(pdone);
                a.load(rax, po(offsetof(PoolState, dispatches)));
                a.inc(rax);
                a.store(po(offsetof(PoolState, dispatches)), rax);
                // 8. the deterministic sum (worker order)
                a.imm(r13, 0);
                a.imm(rbp, 0);
                {
                    const Asm::Label sum = a.here();
                    blk(r12, rbp);
                    a.alu(Alu::Add, r13, M{r12, bRes});
                    a.inc(rbp);
                    a.alu(Alu::Cmp, rbp, M{rsp, kL3});
                    a.jcc(CC::B, sum);
                }
                a.mov(rax, r13);
                a.jmp(leave);
                // ---- a pool worker: r12 = its block, r13 = &PoolState, r15 = the last generation it has seen ----------
                if (win) {
                    a.bind(wentry_win);  // the thread start routine (rcx = block); never returns
                    a.alu(Alu::Sub, rsp, 40);
                    a.mov(r12, rcx);
                } else {
                    a.bind(wentry_linux);  // a clone child: rsp = its own stack, [rsp] = its block
                    a.load(r12, M{rsp, 0});
                }
                a.load(r13, M{r12, kPoolBlkPool});
                a.load(r15, M{r12, kPoolBlkSeen});
                a.bind(wloop);
                a.imm(rbp, kPoolSpin);
                a.bind(wspin);
                a.load(rax, M{r13, int32_t(offsetof(PoolState, gen))});
                a.alu(Alu::Cmp, rax, r15);
                a.jcc(CC::NE, wgo);
                a.pause();
                a.dec(rbp);
                a.jcc(CC::NE, wspin);
                a.imm(rax, 1);
                a.xchg(M{r12, kPoolBlkSleep}, rax);
                a.load(rax, M{r13, int32_t(offsetof(PoolState, gen))});
                a.alu(Alu::Cmp, rax, r15);
                a.jcc(CC::E, wpark);
                a.store_imm(M{r12, kPoolBlkSleep}, 0);
                a.jmp(wreload);
                a.bind(wpark);
                if (win) {
                    a.load(rcx, M{r12, kPoolBlkEvent});
                    a.imm(rdx, 0xFFFFFFFFu);  // INFINITE
                    a.call_iat(kWaitForSingleObject);
                } else {
                    a.lea(rdi, M{r12, kPoolBlkSleep});
                    a.imm(rsi, kFutexWaitPrivate);
                    a.imm(rdx, 1);
                    a.imm(r10, 0);
                    sys(202);
                }
                a.jmp(wloop);
                a.bind(wreload);
                a.load(rax, M{r13, int32_t(offsetof(PoolState, gen))});
                a.bind(wgo);
                a.mov(r15, rax);
                a.alu(Alu::Cmp, rax, M{r12, kPoolBlkGen});
                a.jcc(CC::NE, wloop);  // not a worker of this generation
                a.mov(rcx, r12);
                a.call(tramp);
                a.imm(rax, 1);
                a.lock_xadd(M{r13, int32_t(offsetof(PoolState, done))}, rax);
                a.inc(rax);
                a.alu(Alu::Cmp, rax, M{r13, int32_t(offsetof(PoolState, need))});
                a.jcc(CC::NE, wloop);
                a.imm(rax, 0);  // the last worker of the generation wakes the caller if it parked
                a.xchg(M{r13, int32_t(offsetof(PoolState, main_sleep))}, rax);
                a.test(rax, rax);
                a.jcc(CC::E, wloop);
                if (win) {
                    a.load(rcx, M{r13, int32_t(offsetof(PoolState, done_event))});
                    a.call_iat(kSetEvent);
                } else {
                    a.lea(rdi, M{r13, int32_t(offsetof(PoolState, main_sleep))});
                    a.imm(rsi, kFutexWakePrivate);
                    a.imm(rdx, 1);
                    sys(202);
                }
                a.jmp(wloop);
            } else {
                // 3. the workspace
                a.shl(rax, 9);
                a.alu(Alu::Add, rax, 256);
                if (!win) {
                    a.alu(Alu::Add, rax, 4095);
                    a.alu(Alu::And, rax, -4096);
                    a.store(M{rsp, kL6}, rax);  // block + handle bytes, page aligned
                    a.mov(r8, rax);
                    a.load(rax, M{rsp, kL3});
                    a.alu(Alu::Sub, rax, 1);
                    a.imm(rcx, 4096 + kParallelStackBytes);
                    a.mul(rcx);
                    a.alu(Alu::Add, rax, r8);
                }
                a.store(M{rsp, kL5}, rax);
                if (win) {
                    a.imm(rcx, 0);
                    a.mov(rdx, rax);
                    a.imm(r8, 0x3000);  // MEM_COMMIT | MEM_RESERVE
                    a.imm(r9, 4);       // PAGE_READWRITE
                    a.call_iat(kVirtualAlloc);
                    a.test(rax, rax);
                    a.jcc(CC::E, fail);
                } else {
                    a.imm(rdi, 0);
                    a.mov(rsi, rax);
                    a.imm(rdx, 3);       // PROT_READ | PROT_WRITE
                    a.imm(r10, 0x4022);  // MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE
                    a.imm(r8, UINT64_MAX);
                    a.imm(r9, 0);
                    sys(9);
                    a.alu(Alu::Cmp, rax, -4096);
                    a.jcc(CC::A, fail);
                }
                a.store(M{rsp, kL2}, rax);
                // 4. every block: [b_k, e_k), the regions, extra, a private context copy (cap_ctx = 0), this thread's MXCSR
                a.imm(rbp, 0);
                a.bind(fill);
                blk(rdi, rbp);
                a.load(rax, M{rsp, kLocal0});
                a.store(M{rdi, bEntry}, rax);
                bound(rbp);
                a.store(M{rdi, bBegin}, rax);
                a.lea(rsi, M{rbp, 1});
                bound(rsi);
                a.store(M{rdi, bEnd}, rax);
                a.store(M{rdi, bIn}, r15);
                a.load(rax, M{rsp, kX0});
                a.store(M{rdi, bOut}, rax);
                a.load(rax, M{rsp, kX1});
                a.store(M{rdi, bExtra}, rax);
                a.lea(rax, M{rdi, bCopy});
                a.store(M{rdi, bCtx}, rax);
                a.stmxcsr(M{rdi, bCsr});
                a.lea(rdi, M{rdi, bCopy});
                a.lea(rsi, M{rbx, int32_t(kCtxAt)});
                a.imm(rcx, uint64_t(kCtxBytes));
                a.rep_movsb();
                a.store_imm(M{rdi, kCapCtxAt - kCtxBytes}, 0);
                a.inc(rbp);
                a.alu(Alu::Cmp, rbp, M{rsp, kL3});
                a.jcc(CC::B, fill);
                // 5. workers 1..T-1 on their own threads (kL4 = spawned, kLocal1 = a spawn failed); r12 = block, rbp = k
                a.store_imm(M{rsp, kL4}, 0);
                a.store_imm(M{rsp, kLocal1}, 0);
                a.imm(rbp, 1);
                a.bind(spawn);
                a.alu(Alu::Cmp, rbp, M{rsp, kL3});
                a.jcc(CC::AE, spawned);
                blk(r12, rbp);
                if (win) {
                    a.imm(rcx, 0);
                    a.imm(rdx, kParallelStackBytes);
                    a.lea(r8, tramp);
                    a.mov(r9, r12);
                    a.store_imm(M{rsp, 32}, 0x10000);  // STACK_SIZE_PARAM_IS_A_RESERVATION
                    a.store_imm(M{rsp, 40}, 0);
                    a.call_iat(kCreateThread);
                    a.test(rax, rax);
                    a.jcc(CC::E, spawn_fail);
                    a.load(rcx, M{rsp, kL3});
                    a.shl(rcx, 9);
                    a.alu(Alu::Add, rcx, M{rsp, kL2});
                    a.load(rdx, M{rsp, kL4});
                    a.store(M{rcx, 0, rdx, 8}, rax);
                } else {
                    a.lea(rax, M{rbp, -1});
                    a.imm(rcx, 4096 + kParallelStackBytes);
                    a.mul(rcx);
                    a.alu(Alu::Add, rax, M{rsp, kL6});
                    a.alu(Alu::Add, rax, M{rsp, kL2});
                    a.mov(r13, rax);
                    a.mov(rdi, rax);
                    a.imm(rsi, 4096);
                    a.imm(rdx, 0);  // PROT_NONE guard page below the stack
                    sys(10);
                    a.test(rax, rax);
                    a.jcc(CC::NE, spawn_fail);
                    a.imm(rsi, 4096 + kParallelStackBytes - 16);
                    a.alu(Alu::Add, rsi, r13);
                    a.store(M{rsi, 0}, r12);     // the child pops its block from its new stack
                    a.store_imm(M{r12, bTid}, 1);  // cleared (and futex-woken) by the kernel when the thread exits
                    a.imm(rdi, kParallelCloneFlags);
                    a.imm(rdx, 0);
                    a.lea(r10, M{r12, bTid});
                    a.imm(r8, 0);
                    sys(56);  // clone
                    a.test(rax, rax);
                    a.jcc(CC::E, child);
                    a.jcc(CC::S, spawn_fail);
                }
                a.load(rax, M{rsp, kL4});
                a.inc(rax);
                a.store(M{rsp, kL4}, rax);
                a.inc(rbp);
                a.jmp(spawn);
                a.bind(spawn_fail);
                a.store_imm(M{rsp, kLocal1}, 1);
                a.bind(spawned);
                // 6. worker 0 here (not after a failed spawn), then join every spawned worker
                a.load(rax, M{rsp, kLocal1});
                a.test(rax, rax);
                a.jcc(CC::NE, join);
                a.load(rcx, M{rsp, kL2});
                a.call(tramp);
                a.bind(join);
                if (win) {
                    const Asm::Label close = a.label();
                    a.load(rcx, M{rsp, kL4});
                    a.test(rcx, rcx);
                    a.jcc(CC::E, joined);
                    a.load(rdx, M{rsp, kL3});
                    a.shl(rdx, 9);
                    a.alu(Alu::Add, rdx, M{rsp, kL2});
                    a.imm(r8, 1);           // bWaitAll
                    a.imm(r9, 0xFFFFFFFFu);  // INFINITE
                    a.call_iat(kWaitForMultipleObjects);
                    a.mov32(rax, rax);
                    a.alu(Alu::Cmp, rax, int32_t(kParallelMaxThreads));
                    a.jcc(CC::AE, fail);    // WAIT_FAILED: the workspace stays mapped (a worker may still run)
                    a.imm(rbp, 0);
                    a.bind(close);
                    a.load(rcx, M{rsp, kL3});
                    a.shl(rcx, 9);
                    a.alu(Alu::Add, rcx, M{rsp, kL2});
                    a.load(rcx, M{rcx, 0, rbp, 8});
                    a.call_iat(kCloseHandle);
                    a.inc(rbp);
                    a.alu(Alu::Cmp, rbp, M{rsp, kL4});
                    a.jcc(CC::B, close);
                } else {
                    const Asm::Label wait = a.label(), next = a.label();
                    a.imm(rbp, 1);  // workers 1..spawned
                    a.jmp(next);
                    a.bind(wait);
                    a.load32(rdx, M{r12, bTid});
                    a.test32(rdx, rdx);
                    const Asm::Label gone = a.label();
                    a.jcc(CC::E, gone);
                    a.lea(rdi, M{r12, bTid});
                    a.imm(rsi, 0);  // FUTEX_WAIT (the kernel's CLONE_CHILD_CLEARTID wake is not private)
                    a.imm(r10, 0);
                    sys(202);
                    a.jmp(wait);
                    a.bind(gone);
                    a.inc(rbp);
                    a.bind(next);
                    a.lea(rax, M{rbp, -1});
                    a.alu(Alu::Cmp, rax, M{rsp, kL4});
                    a.jcc(CC::AE, joined);
                    blk(r12, rbp);
                    a.jmp(wait);
                }
                a.bind(joined);
                // 7. the deterministic sum (worker order), release the workspace
                a.imm(r13, 0);
                a.load(rax, M{rsp, kLocal1});
                a.test(rax, rax);
                a.jcc(CC::NE, release);
                a.imm(rbp, 0);
                {
                    const Asm::Label sum = a.here();
                    blk(r12, rbp);
                    a.alu(Alu::Add, r13, M{r12, bRes});
                    a.inc(rbp);
                    a.alu(Alu::Cmp, rbp, M{rsp, kL3});
                    a.jcc(CC::B, sum);
                }
                a.bind(release);
                if (win) {
                    a.load(rcx, M{rsp, kL2});
                    a.imm(rdx, 0);
                    a.imm(r8, 0x8000);  // MEM_RELEASE
                    a.call_iat(kVirtualFree);
                } else {
                    a.load(rdi, M{rsp, kL2});
                    a.load(rsi, M{rsp, kL5});
                    sys(11);  // munmap
                }
                a.load(rax, M{rsp, kLocal1});
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
                a.mov(rax, r13);
                a.jmp(leave);
                if (!win) {  // a clone child: rsp = its own stack, [rsp] = its block; exit(0) clears and wakes bTid
                    a.bind(child);
                    a.load(rcx, M{rsp, 0});
                    a.call(tramp);
                    a.imm(rdi, 0);
                    sys(60);
                    a.ud2();
                }
            }
            // tramp(rcx = block): the worker call with the internal @fn convention (extra in r11 and, for a Stage 1 @fn, as its
            // fifth argument at [rsp]); preserves the Win64 non-volatiles, xmm6..xmm15 included (also the Windows thread start
            // routine: returns 0)
            constexpr int32_t kTrampFrame = 40 + 160;
            a.bind(tramp);
            for (Reg r : kSaved) a.push(r);
            a.alu(Alu::Sub, rsp, kTrampFrame);
            a.store(M{rsp, 32}, rcx);
            for (int x = 6; x < 16; ++x) a.movdqu_store(M{rsp, 40 + 16 * (x - 6)}, x);
            a.ldmxcsr(M{rcx, bCsr});
            a.mov(rax, rcx);
            a.load(rcx, M{rax, bBegin});
            a.load(rdx, M{rax, bEnd});
            a.load(r8, M{rax, bIn});
            a.load(r9, M{rax, bOut});
            a.load(r11, M{rax, bExtra});
            a.store(M{rsp, 0}, r11);
            a.load(r10, M{rax, bCtx});
            a.call_mem(M{rax, bEntry});
            a.load(rcx, M{rsp, 32});
            a.store(M{rcx, bRes}, rax);
            for (int x = 6; x < 16; ++x) a.movdqu_load(x, M{rsp, 40 + 16 * (x - 6)});
            a.imm(rax, 0);
            a.alu(Alu::Add, rsp, kTrampFrame);
            for (size_t i = std::size(kSaved); i-- > 0;) a.pop(kSaved[i]);
            a.ret();
        }
        if (has(kOpFfiCall)) {  // a standalone executable has no host function table: every slot is denied
            a.bind(xh[kOpFfiCall]);
            a.jmp(fail);
        }
        // ---- shared subroutines (reached only from the handlers above) --------------------------------------------------
        if (need_sock_close) {
            a.bind(sock_close_fail);
            close_sock();
            a.jmp(fail);
        }
        if (need_strcmp) {  // strcmp(rdi, rsi) -> rax < 0 / 0 / > 0, byte-wise unsigned (clobbers rcx, rdx)
            const Asm::Label l = a.label(), d = a.label();
            a.bind(strcmp_sub);
            a.imm(rcx, 0);
            a.bind(l);
            a.load8(rax, M{rdi, 0, rcx, 1});
            a.load8(rdx, M{rsi, 0, rcx, 1});
            a.alu(Alu::Cmp, rax, rdx);
            a.jcc(CC::NE, d);
            a.test32(rax, rax);
            a.jcc(CC::E, d);
            a.inc(rcx);
            a.jmp(l);
            a.bind(d);
            a.alu(Alu::Sub, rax, rdx);
            a.ret();
        }
        if (need_ws2) {  // ws2_ready() -> eax = 1 once ws2_32.dll is loaded and WSAStartup(2.2) succeeded (clobbers rdi)
            const Asm::Label ok = a.label(), bad = a.label(), dll = a.label();
            std::array<Asm::Label, kWs2Count> names{};
            for (auto& n : names) n = a.label();
            a.bind(ws2_ready);
            a.alu(Alu::Sub, rsp, 40);
            a.load(rax, ex(offsetof(ExtState, wsa_state)));
            a.alu(Alu::Cmp, rax, 1);
            a.jcc(CC::E, ok);
            a.test(rax, rax);
            a.jcc(CC::NE, bad);
            a.store_imm(ex(offsetof(ExtState, wsa_state)), 2);
            a.lea(rcx, dll);
            a.call_iat(kLoadLibraryA);
            a.test(rax, rax);
            a.jcc(CC::E, bad);
            a.mov(rdi, rax);
            for (uint32_t k = 0; k < kWs2Count; ++k) {
                a.mov(rcx, rdi);
                a.lea(rdx, names[k]);
                a.call_iat(kGetProcAddress);
                a.test(rax, rax);
                a.jcc(CC::E, bad);
                a.store(ex(offsetof(ExtState, ws2) + 8 * k), rax);
            }
            a.imm(rcx, 0x202);
            a.lea(rdx, ex(offsetof(ExtState, wsadata)));
            ws2(kWs2Startup);
            a.test32(rax, rax);
            a.jcc(CC::NE, bad);
            a.store_imm(ex(offsetof(ExtState, wsa_state)), 1);
            a.bind(ok);
            a.imm(rax, 1);
            a.alu(Alu::Add, rsp, 40);
            a.ret();
            a.bind(bad);
            a.imm(rax, 0);
            a.alu(Alu::Add, rsp, 40);
            a.ret();
            a.bind(dll);
            a.bytes("ws2_32.dll");
            a.bytes(std::string_view("\0", 1));
            for (uint32_t k = 0; k < kWs2Count; ++k) {
                a.bind(names[k]);
                a.bytes(kWs2Names[k]);
                a.bytes(std::string_view("\0", 1));
            }
        }
    }

    a.bind(fail);
    a.imm(rax, UINT64_MAX);
    a.bind(leave);
    a.alu(Alu::Add, rsp, kFrame);
    for (size_t i = std::size(kSaved); i-- > 0;) a.pop(kSaved[i]);
    a.ret();

    // bounds(rdi = ptr, rsi = len, edx = writable) -> eax = 1 if [ptr, ptr + len) lies inside one region; uses rcx r8..r10
    {
        const Asm::Label good = a.label(), bad = a.label(), next = a.label();
        a.bind(bounds);
        a.test(rsi, rsi);
        a.jcc(CC::E, good);
        a.mov(r8, rdi);
        a.alu(Alu::Add, r8, rsi);
        a.jcc(CC::B, bad);                 // ptr + len wraps
        a.imm(rcx, 0);
        const Asm::Label loop = a.here();
        a.alu(Alu::Cmp, rcx, st(offsetof(CapRuntimeState, region_count)));
        a.jcc(CC::AE, bad);
        a.lea(r9, M{rcx, 0, rcx, 2});      // 3 qwords per region
        a.lea(r9, st(offsetof(CapRuntimeState, shadow), r9));
        a.load(r10, M{r9, 0});
        a.alu(Alu::Cmp, rdi, r10);
        a.jcc(CC::B, next);
        a.alu(Alu::Add, r10, M{r9, 8});    // a mapped extent never wraps
        a.alu(Alu::Cmp, r8, r10);
        a.jcc(CC::A, next);
        a.test32(rdx, rdx);
        a.jcc(CC::E, good);
        a.load(rax, M{r9, 16});
        a.test(rax, rax);
        a.jcc(CC::NE, good);
        a.bind(next);
        a.inc(rcx);
        a.jmp(loop);
        a.bind(good);
        a.imm(rax, 1);
        a.ret();
        a.bind(bad);
        a.imm(rax, 0);
        a.ret();
    }
    // take_path(r12 = ptr, r13 = len, already in bounds): a NUL-terminated private copy in path_buf. On a bad length or an
    // embedded NUL it drops its return address and leaves through `fail`.
    const bool ext_path = ext && (((cfg.ext_ops >> kOpEnvGet) & 1u) != 0 || ((cfg.ext_ops >> kOpFsOpen) & 1u) != 0 ||
                                  ((cfg.ext_ops >> kOpFsStat) & 1u) != 0 || ((cfg.ext_ops >> kOpFsMkdir) & 1u) != 0 ||
                                  ((cfg.ext_ops >> kOpFsRemove) & 1u) != 0 || ((cfg.ext_ops >> kOpFsReaddir) & 1u) != 0);
    if (granted(kOpFsRead) || granted(kOpFsWrite) || ext_path) {
        const Asm::Label bad = a.label();
        a.bind(take_path);
        a.lea(rax, M{r13, -1});
        a.alu(Alu::Cmp, rax, int32_t(kMaxPathBytes - 1));
        a.jcc(CC::A, bad);
        a.imm(rcx, 0);
        const Asm::Label loop = a.here();
        a.load8(rax, M{r12, 0, rcx, 1});
        a.test32(rax, rax);
        a.jcc(CC::E, bad);
        a.store8(st(offsetof(CapRuntimeState, path_buf), rcx, 1), rax);
        a.inc(rcx);
        a.alu(Alu::Cmp, rcx, r13);
        a.jcc(CC::B, loop);
        a.imm(rax, 0);
        a.store8(st(offsetof(CapRuntimeState, path_buf), rcx, 1), rax);
        a.ret();
        a.bind(bad);
        a.alu(Alu::Add, rsp, 8);
        a.jmp(fail);
    } else {
        a.bind(take_path);  // unreachable: no path operation was granted
    }
}

// =====================================================================================================================
// _start
// =====================================================================================================================
// Splits the user arguments into CapRuntimeState::{argc_user, argv_ptrs, argv_lens}. rbx = &data block.
inline void emit_args_linux(Asm& a) {  // r12 = the initial stack pointer: [argc][argv0][argv1]..
    const Asm::Label done = a.label();
    a.load(r13, M{r12, 0});
    a.imm(r14, 0);
    const Asm::Label next = a.here();
    a.lea(rax, M{r14, 1});
    a.alu(Alu::Cmp, rax, r13);
    a.jcc(CC::AE, done);
    a.alu(Alu::Cmp, r14, int32_t(kMaxUserArgs));
    a.jcc(CC::AE, done);
    a.load(rsi, M{r12, 16, r14, 8});
    a.test(rsi, rsi);
    a.jcc(CC::E, done);
    a.imm(rax, 0);
    const Asm::Label len = a.here(), end = a.label();
    a.cmp8(M{rsi, 0, rax, 1}, 0);
    a.jcc(CC::E, end);
    a.inc(rax);
    a.jmp(len);
    a.bind(end);
    a.store(st(offsetof(CapRuntimeState, argv_ptrs), r14), rsi);
    a.store(st(offsetof(CapRuntimeState, argv_lens), r14), rax);
    a.inc(r14);
    a.jmp(next);
    a.bind(done);
    a.store(st(offsetof(CapRuntimeState, argc_user)), r14);
}

inline void emit_args_windows(Asm& a, Asm::Label no_memory) {
    const Asm::Label done = a.label();
    a.imm(r14, 0);
    a.call_iat(kGetCommandLineA);
    a.mov(rsi, rax);
    a.test(rsi, rsi);
    a.jcc(CC::E, done);
    a.lea(rdi, M{rbx, int32_t(t_layout.tokens_at)});    // next free token byte
    a.lea(r15, M{rdi, int32_t(kTokenStoreBytes)});      // end of the token store
    // argv[0]: up to the first blank outside quotes
    {
        const Asm::Label loop = a.label(), plain = a.label(), skipped = a.label();
        a.imm(rcx, 0);                                  // 1: inside "..."
        a.bind(loop);
        a.load8(rax, M{rsi, 0});
        a.test32(rax, rax);
        a.jcc(CC::E, done);
        a.alu(Alu::Cmp, rax, '"');
        a.jcc(CC::NE, plain);
        a.alu(Alu::Xor, rcx, 1);
        a.inc(rsi);
        a.jmp(loop);
        a.bind(plain);
        const Asm::Label advance = a.label();
        a.test32(rcx, rcx);
        a.jcc(CC::NE, advance);
        a.alu(Alu::Cmp, rax, ' ');
        a.jcc(CC::E, skipped);
        a.alu(Alu::Cmp, rax, '\t');
        a.jcc(CC::E, skipped);
        a.bind(advance);
        a.inc(rsi);
        a.jmp(loop);
        a.bind(skipped);
    }
    const Asm::Label token = a.here(), blank = a.label(), start = a.label();
    a.load8(rax, M{rsi, 0});
    a.test32(rax, rax);
    a.jcc(CC::E, done);
    a.alu(Alu::Cmp, rax, ' ');
    a.jcc(CC::E, blank);
    a.alu(Alu::Cmp, rax, '\t');
    a.jcc(CC::NE, start);
    a.bind(blank);
    a.inc(rsi);
    a.jmp(token);
    a.bind(start);
    a.alu(Alu::Cmp, r14, int32_t(kMaxUserArgs));
    a.jcc(CC::AE, done);
    a.mov(r12, rdi);
    a.imm(rcx, 0);
    {
        const Asm::Label loop = a.label(), plain = a.label(), keep = a.label(), end = a.label();
        a.bind(loop);
        a.load8(rax, M{rsi, 0});
        a.test32(rax, rax);
        a.jcc(CC::E, end);
        a.alu(Alu::Cmp, rax, '"');
        a.jcc(CC::NE, plain);
        a.alu(Alu::Xor, rcx, 1);
        a.inc(rsi);
        a.jmp(loop);
        a.bind(plain);
        a.test32(rcx, rcx);
        a.jcc(CC::NE, keep);
        a.alu(Alu::Cmp, rax, ' ');
        a.jcc(CC::E, end);
        a.alu(Alu::Cmp, rax, '\t');
        a.jcc(CC::E, end);
        a.bind(keep);
        a.alu(Alu::Cmp, rdi, r15);
        a.jcc(CC::AE, no_memory);
        a.store8(M{rdi, 0}, rax);
        a.inc(rdi);
        a.inc(rsi);
        a.jmp(loop);
        a.bind(end);
    }
    a.store(st(offsetof(CapRuntimeState, argv_ptrs), r14), r12);
    a.mov(rax, rdi);
    a.alu(Alu::Sub, rax, r12);
    a.store(st(offsetof(CapRuntimeState, argv_lens), r14), rax);
    a.inc(r14);
    a.jmp(token);
    a.bind(done);
    a.store(st(offsetof(CapRuntimeState, argc_user)), r14);
}

inline void emit_start(Asm& a, Os os, const ExeConfig& cfg, Asm::Label body) {
    const bool win = os == Os::Windows;
    const LayoutScope scope(exe_layout(os, cfg));
    const Asm::Label no_memory = a.label();
    const auto exit_with_rax = [&] {  // status = eax (Windows) | al (Linux)
        if (win) {
            a.mov32(rcx, rax);
            a.call_iat(kExitProcess);
        } else {
            a.mov32(rdi, rax);
            a.alu(Alu::And, rdi, 0xFF);
            a.imm(rax, 231);          // SYS_exit_group
            a.syscall();
        }
        a.ud2();
    };
    a.imm(rbp, 0);
    if (!win) a.mov(r12, rsp);
    a.alu(Alu::And, rsp, -64);        // 64-byte aligned frame; [rsp, rsp + 32) is every callee's shadow space
    a.alu(Alu::Sub, rsp, 64);
    a.lea(rbx, Sym::Data, kCtxAt);
    if (win) emit_args_windows(a, no_memory);
    else emit_args_linux(a);
    if (!win && cfg.ext_ops != 0) {  // Phase 4.4A cap.env_get: envp = &argv[argc + 1]
        a.load(rax, M{r12, 0});
        a.lea(rax, M{r12, 16, rax, 8});
        a.store(M{rbx, int32_t(t_layout.ext_at + offsetof(ExtState, envp))}, rax);
    }

    for (size_t r = 0; r < cfg.regions.size(); ++r) {
        const RegionProvision& R = cfg.regions[r];
        const uint64_t alloc = R.alloc();
        if (win) {
            a.imm(rcx, 0);
            a.imm(rdx, alloc + kGuardBytes);
            a.imm(r8, 0x2000);        // MEM_RESERVE
            a.imm(r9, 1);             // PAGE_NOACCESS
            a.call_iat(kVirtualAlloc);
            a.test(rax, rax);
            a.jcc(CC::E, no_memory);
            a.mov(r13, rax);
            a.mov(rcx, rax);
            a.imm(rdx, alloc);
            a.imm(r8, 0x1000);        // MEM_COMMIT
            a.imm(r9, 4);             // PAGE_READWRITE
            a.call_iat(kVirtualAlloc);
            a.test(rax, rax);
            a.jcc(CC::E, no_memory);
        } else {
            a.imm(rax, 9);            // SYS_mmap
            a.imm(rdi, 0);
            a.imm(rsi, alloc + kGuardBytes);
            a.imm(rdx, 3);            // PROT_READ | PROT_WRITE
            a.imm(r10, 0x22);         // MAP_PRIVATE | MAP_ANONYMOUS
            a.imm(r8, UINT64_MAX);
            a.imm(r9, 0);
            a.syscall();
            a.alu(Alu::Cmp, rax, -4096);
            a.jcc(CC::A, no_memory);
            a.mov(r13, rax);
            a.imm(rax, 10);           // SYS_mprotect
            a.imm(rdi, alloc);
            a.alu(Alu::Add, rdi, r13);
            a.imm(rsi, kGuardBytes);
            a.imm(rdx, 0);            // PROT_NONE
            a.syscall();
            a.test(rax, rax);
            a.jcc(CC::NE, no_memory);
        }
        a.store(M{rbx, abi::ctx_arg_offset(R.arg)}, r13);
        a.imm(rcx, R.bytes);
        a.imm(rdx, 1);                // writable
        for (const M& m : {M{rbx, kBoundsAt + 24 * int32_t(r)}, st(offsetof(CapRuntimeState, shadow) + 24 * r)}) {
            a.store(m, r13);
            a.store(M{m.base, m.disp + 8}, rcx);
            a.store(M{m.base, m.disp + 16}, rdx);
        }
    }
    for (const ScalarProvision& s : cfg.scalars) {
        a.imm(rax, s.value);
        a.store(M{rbx, abi::ctx_arg_offset(s.arg)}, rax);
    }
    a.imm(rax, cfg.regions.size());
    a.store32(M{rbx, kCountAt}, rax);
    a.store(st(offsetof(CapRuntimeState, region_count)), rax);
    a.lea(rax, Sym::Ro, cfg.ro_rodata);
    a.store(M{rbx, int32_t(offsetof(abi::KernelCtx, rodata))}, rax);
    a.lea(rax, Sym::Ro, cfg.ro_zero);
    a.store(M{rbx, int32_t(offsetof(abi::KernelCtx, watchdog_flag))}, rax);
    a.lea(rax, st(0));
    a.store(M{rbx, kCapCtxAt}, rax);
    if (cfg.has_const_pool) {
        a.lea(rax, Sym::Ro, cfg.ro_const_pool);
        a.store(M{rbx, abi::kCtxConstPoolOffset}, rax);
    }

    const auto bind_reg = [&](Reg r, int8_t arg) {
        if (arg >= 0) a.load(r, M{rbx, abi::ctx_arg_offset(size_t(arg))});
        else a.imm(r, 0);
    };
    bind_reg(rcx, cfg.rcx_arg);
    bind_reg(rdx, cfg.rdx_arg);
    bind_reg(r8, cfg.r8_arg);
    if (cfg.r9_rodata) a.lea(r9, Sym::Ro, cfg.ro_rodata);
    else a.lea(r9, M{rbx, int32_t(kCtxAt)});
    a.call(body);
    if (cfg.ret_void) a.imm(rax, 0);
    else a.normalize_rax(cfg.ret);
    exit_with_rax();

    a.bind(no_memory);
    a.imm(rax, kExitNoMemory);
    exit_with_rax();
}

// ---- the whole .text: _start | __jot_cap_dispatch | 64-byte aligned verified body -------------------------------------------
struct ExeText {
    std::vector<uint8_t> bytes;
    size_t start_off = 0, start_size = 0;
    size_t dispatch_off = 0, dispatch_size = 0;  // size 0: the unit has no capability gate
    size_t body_off = 0;
    std::vector<RipFix> fixes;
    bool ok = false;
};

// .text must be mapped on a page boundary. The absolute gate slot at body + slot_offset never straddles two pages, so a
// relocation block for one page covers it.
inline ExeText build_text(Os os, const ExeConfig& cfg, std::span<const uint8_t> code, size_t slot_offset) {
    ExeText T;
    Asm a;
    const Asm::Label body = a.label();
    emit_start(a, os, cfg, body);
    T.start_size = a.b.size();
    if (cfg.uses_cap_gate) {
        a.align(16);
        T.dispatch_off = a.b.size();
        emit_dispatch(a, os, cfg, body);
        T.dispatch_size = a.b.size() - T.dispatch_off;
    }
    a.align(64);
    if (cfg.uses_cap_gate && ((a.b.size() + slot_offset) & 0xFFF) > 0xFF8) a.b.insert(a.b.end(), 64, uint8_t(0xCC));
    a.bind(body);
    T.body_off = a.b.size();
    T.ok = a.resolve();
    T.bytes = std::move(a.b);
    T.bytes.insert(T.bytes.end(), code.begin(), code.end());
    T.fixes = std::move(a.fixes);
    return T;
}

// =====================================================================================================================
// Phase 4.2.5: the AArch64 Linux runtime of a standalone ARM64 executable (--arch arm64 --format elf-exe)
// =====================================================================================================================
// Pure @cap.grant(none) units only: the body has no capability gate, so the runtime is _start, which provisions the unit's
// memory, and __jot_cap_dispatch, the ONE place in the image that holds an `svc #0`. The verified body itself never
// contains svc / hvc / smc (the ARM64 Minimal TCB rejects them); it is copied byte-identically, 64-byte aligned.
//
// ---- _start (the initial sp is 16-byte aligned; argc / argv / envp are not consulted) -------------------------------------
//   1. every region_mut parameter r (at most 8): x19+r = mmap(0, align_up(bytes, 4096) + 4096, PROT_READ|PROT_WRITE,
//      MAP_PRIVATE|MAP_ANONYMOUS, -1, 0) (zeroed), then mprotect(x19+r + align_up(bytes, 4096), 4096, PROT_NONE): one
//      inaccessible guard page behind the region. A failed mmap / mprotect exits with status 126.
//   2. the AAPCS64 integer argument registers in parameter order: a region gets its base x19+r, a capacity its constant
//   3. bl __jot_body_<unit>; void: x0 = 0
//   4. exit_group(x0) (the kernel keeps the low 8 bits as the exit status); never returns
//
// ---- __jot_cap_dispatch(x8 = syscall number, x0..x5 = arguments) -> x0 ------------------------------------------------------
//   x8 must be one of read 63, write 64, openat 56, close 57, exit_group 94, mmap 222, mprotect 226, clock_gettime 113;
//   any other number returns -38 (-ENOSYS) without entering the kernel. Then `svc #0; ret`.
namespace a64 {

inline constexpr uint32_t kSysRead = 63, kSysWrite = 64, kSysOpenat = 56, kSysClose = 57, kSysExitGroup = 94, kSysMmap = 222,
                          kSysMprotect = 226, kSysClockGettime = 113;
inline constexpr std::array<uint32_t, 8> kAllowedSyscalls = {kSysRead,      kSysWrite, kSysOpenat,   kSysClose,
                                                             kSysExitGroup, kSysMmap,  kSysMprotect, kSysClockGettime};
inline constexpr uint32_t kMaxRegions = 8;  // x19 .. x26 hold the region bases across the body call
inline constexpr uint32_t kSvc0 = 0xD4000001u;

struct A64ExeConfig {
    std::vector<RegionProvision> regions;  // KernelCtx argument index + usable bytes
    std::vector<ScalarProvision> scalars;  // capacities
    std::vector<uint8_t> int_params;       // parameter index of x0, x1, ... (every parameter is an integer-class argument)
    bool ret_void = true;
};

struct A64Text {
    std::vector<uint8_t> bytes;
    size_t start_off = 0, start_size = 0;
    size_t dispatch_off = 0, dispatch_size = 0;
    size_t body_off = 0;
    bool ok = false;
};

class A64 {
public:
    std::vector<uint32_t> w;
    void ins(uint32_t x) { w.push_back(x); }
    size_t pc() const { return w.size(); }
    void movz(unsigned rd, uint16_t imm, unsigned hw) { ins(0xD2800000u | (hw << 21) | (uint32_t(imm) << 5) | rd); }
    void movk(unsigned rd, uint16_t imm, unsigned hw) { ins(0xF2800000u | (hw << 21) | (uint32_t(imm) << 5) | rd); }
    void movn(unsigned rd, uint16_t imm) { ins(0x92800000u | (uint32_t(imm) << 5) | rd); }
    void mov_imm(unsigned rd, uint64_t v) {  // movz + movk of every further non-zero halfword
        movz(rd, uint16_t(v), 0);
        for (unsigned hw = 1; hw < 4; ++hw) {
            if (const uint16_t h = uint16_t(v >> (16 * hw)); h != 0) movk(rd, h, hw);
        }
    }
    void mov(unsigned rd, unsigned rm) { ins(0xAA0003E0u | (rm << 16) | rd); }                   // orr xd, xzr, xm
    void add(unsigned rd, unsigned rn, unsigned rm) { ins(0x8B000000u | (rm << 16) | (rn << 5) | rd); }
    void cmn_4095(unsigned rn) { ins(0xB1000000u | (0xFFFu << 10) | (rn << 5) | 31); }          // adds xzr, xn, #4095
    void cmp_imm(unsigned rn, uint32_t imm12) { ins(0xF1000000u | (imm12 << 10) | (rn << 5) | 31); }  // subs xzr, xn, #imm
    size_t bcond(unsigned cond) { ins(0x54000000u | cond); return pc() - 1; }                       // target patched later
    size_t cbnz(unsigned rt) { ins(0xB5000000u | rt); return pc() - 1; }
    size_t bl() { ins(0x94000000u); return pc() - 1; }
    void b_self() { ins(0x14000000u); }  // b . (exit_group never returns)
    void svc0() { ins(kSvc0); }
    void ret() { ins(0xD65F03C0u); }
    void nop() { ins(0xD503201Fu); }
    void patch19(size_t at, size_t target) {
        const int64_t d = int64_t(target) - int64_t(at);
        w[at] |= (uint32_t(d) & 0x7FFFFu) << 5;
    }
    void patch26(size_t at, size_t target) {
        const int64_t d = int64_t(target) - int64_t(at);
        w[at] |= uint32_t(d) & 0x3FFFFFFu;
    }
};

// .text = _start | __jot_cap_dispatch (16-byte aligned) | body (64-byte aligned). A pure function of cfg and the body bytes.
inline A64Text build_text(const A64ExeConfig& cfg, std::span<const uint8_t> code) {
    A64Text T;
    if (cfg.regions.size() > kMaxRegions || cfg.int_params.size() > 8 || code.empty() || code.size() % 4 != 0) return T;
    A64 a;
    std::vector<size_t> to_fail, to_dispatch, to_body;
    auto call_dispatch = [&] { to_dispatch.push_back(a.bl()); };
    // 1. regions
    for (size_t r = 0; r < cfg.regions.size(); ++r) {
        const uint64_t alloc = cfg.regions[r].alloc();
        a.movz(0, 0, 0);
        a.mov_imm(1, alloc + kGuardBytes);
        a.movz(2, 3, 0);     // PROT_READ | PROT_WRITE
        a.movz(3, 0x22, 0);  // MAP_PRIVATE | MAP_ANONYMOUS
        a.movn(4, 0);        // fd = -1
        a.movz(5, 0, 0);
        a.movz(8, uint16_t(kSysMmap), 0);
        call_dispatch();
        a.cmn_4095(0);
        to_fail.push_back(a.bcond(2));  // b.hs fail: -4095 <= x0 <= -1
        a.mov(unsigned(19 + r), 0);
        a.mov_imm(1, alloc);
        a.add(0, 0, 1);      // guard page = base + align_up(bytes, 4096)
        a.mov_imm(1, kGuardBytes);
        a.movz(2, 0, 0);     // PROT_NONE
        a.movz(8, uint16_t(kSysMprotect), 0);
        call_dispatch();
        to_fail.push_back(a.cbnz(0));
    }
    // 2. AAPCS64 integer argument registers
    for (size_t k = 0; k < cfg.int_params.size(); ++k) {
        const uint8_t pi = cfg.int_params[k];
        bool done = false;
        for (size_t r = 0; r < cfg.regions.size() && !done; ++r) {
            if (cfg.regions[r].arg == pi) a.mov(unsigned(k), unsigned(19 + r)), done = true;
        }
        for (size_t q = 0; q < cfg.scalars.size() && !done; ++q) {
            if (cfg.scalars[q].arg == pi) a.mov_imm(unsigned(k), cfg.scalars[q].value), done = true;
        }
        if (!done) return T;  // make_exe_plan provisions every parameter
    }
    // 3. the verified body
    to_body.push_back(a.bl());
    if (cfg.ret_void) a.movz(0, 0, 0);
    // 4. exit_group(x0)
    a.movz(8, uint16_t(kSysExitGroup), 0);
    call_dispatch();
    a.b_self();
    const size_t fail = a.pc();
    a.movz(0, kExitNoMemory, 0);
    a.movz(8, uint16_t(kSysExitGroup), 0);
    call_dispatch();
    a.b_self();
    T.start_off = 0;
    T.start_size = 4 * a.pc();
    while (a.pc() % 4 != 0) a.nop();
    // __jot_cap_dispatch
    const size_t dispatch = a.pc();
    std::vector<size_t> to_svc;
    for (uint32_t nr : kAllowedSyscalls) {
        a.cmp_imm(8, nr);
        to_svc.push_back(a.bcond(0));  // b.eq svc
    }
    a.movn(0, 37);  // x0 = -38 (-ENOSYS): not on the allow-list, the kernel is never entered
    a.ret();
    const size_t svc = a.pc();
    a.svc0();
    a.ret();
    T.dispatch_off = 4 * dispatch;
    T.dispatch_size = 4 * (a.pc() - dispatch);
    while (a.pc() % 16 != 0) a.nop();
    const size_t body = a.pc();
    for (size_t at : to_fail) a.patch19(at, fail);
    for (size_t at : to_svc) a.patch19(at, svc);
    for (size_t at : to_dispatch) a.patch26(at, dispatch);
    for (size_t at : to_body) a.patch26(at, body);
    T.body_off = 4 * body;
    for (uint32_t x : a.w) {
        for (unsigned i = 0; i < 4; ++i) T.bytes.push_back(uint8_t(x >> (8 * i)));
    }
    T.bytes.insert(T.bytes.end(), code.begin(), code.end());
    // exactly one svc in the runtime: the dispatcher's
    size_t svcs = 0;
    for (uint32_t x : a.w) svcs += x == kSvc0;
    T.ok = svcs == 1;
    return T;
}

}  // namespace a64

}  // namespace jot::aot::exe
