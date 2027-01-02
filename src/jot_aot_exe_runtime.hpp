// jot_aot_exe_runtime.hpp -- Phase S1: the standalone executable runtime (namespace jot::aot::exe)
//
// Hand-assembled x86-64 machine code for the two pieces a standalone jot executable needs around a byte-identical
// verified body: the process entry `_start` and the capability dispatcher `__jot_cap_dispatch`. No C++ runtime, no libc,
// no external assembler: every instruction below goes through the small `Asm` encoder, and the image is a pure
// function of its ExeConfig.
//
//   Os::Linux    raw `syscall` only: read 0, write 1, close 3, mmap 9, mprotect 10, fchmod 91, clock_gettime 228,
//                exit_group 231, openat 257, fstat 5, mremap 25 for the gate slot (see _start, step 0) and madvise 28
//   Os::Windows  kernel32.dll only, through the IAT (kWinImports); every call site has 32 bytes of shadow space and a
//                16-byte aligned rsp
//
// Phase 4.4A: a unit that uses an operation 9..53 (ExeConfig::ext_ops != 0) gets the extended runtime: a 384-byte
// KernelCtx (cap_args[4..5] at +360 / +368), CapRuntimeState at 384, the ExtState tables (64 fds, 64 arenas, 64 sockets),
// handlers for exactly the operations it uses, and (Windows) the kernel32 imports kWinImportsExt; ws2_32.dll is loaded
// with LoadLibraryA / GetProcAddress on the first socket operation. Linux adds the raw syscalls poll 7, lseek 8,
// munmap 11, nanosleep 35, socket 41, connect 42, sendto 44, recvfrom 45, bind 49, listen 50, getsockname 51,
// setsockopt 54, getsockopt 55, getdents64 217, mkdirat 258, newfstatat 262, unlinkat 263, accept4 288.
//
// Phase 4.7A: operations 39..53. Linux adds the raw syscalls ioctl 16, fsync 74, ftruncate 77, renameat 264 and getrandom 318
// (else /dev/urandom); cap.net_resolve reads /etc/hosts and then asks the servers of /etc/resolv.conf over UDP itself. Windows
// finds the functions of kSysNames on first use (bcrypt.dll and advapi32.dll from the system directory only), so no image
// imports more than before. The console / terminal mode that cap.tty_mode(1) replaced is put back when the unit returns.
//
// Phase 4.6B, always active:
//   files      opened close-on-exec and admitted only when they are regular files on a disk (fstat S_ISREG | FILE_TYPE_DISK);
//              Windows also refuses reserved device names and the \\.\ and \\?\ namespaces in every path, and wildcards in the
//              path of cap.fs_readdir
//   sockets    non-blocking for their whole life; one deadline covers a whole operation, however slowly the peer moves (60 s
//              for cap.net_send and cap.net_udp_send_to, which take no timeout); a Windows listener is SO_EXCLUSIVEADDRUSE
//   handles    fd and arena handles are cap_handle(generation, slot): a closed handle never names the next user of its slot
//   memory     cap.arena_* is charged by the 4096-byte page; arenas and Linux regions have an inaccessible page on both sides
// and, only in an image built with an ExePolicy (jot build --sandbox / --net-loopback-only / --env-allow /
// --max-parallel-threads), whose read-only block the dispatcher reads from .rodata:
//   --sandbox  every path is relative to the root and is walked from an open handle of it: Linux openat(O_NOFOLLOW) one
//              component at a time, Windows NtCreateFile relative to the root handle with OBJ_DONT_REPARSE. "..", absolute
//              paths, drive letters, streams, symbolic links and reparse points are refused.
// Phase 4.8.5B: the dispatchers of a confined Stage 1 image (stage1_policy_config, cfg.dynamic_policy) carry every restriction
// and read which ones apply from the flags of that block at run time; every other image decides them when it is built.
//
// ---- _start ------------------------------------------------------------------------------------------------------------
//   0. Linux, a unit with a capability gate: the image is a static PIE without relocations, so the one absolute address in it
//      (the sealed gate slot) is set here: the page holding the slot is copied, completed, made read-execute and only then
//      moved over the original with mremap. No page is ever writable and executable. Failure exits with status 126.
//   1. user arguments: at most 64 (pointer, length) pairs of argv[1..] (Linux: the initial stack; Windows: the command
//      line split on blanks outside "..." quotes, the quotes themselves removed, no backslash escapes)
//   2. every region_mut parameter: align_up(bytes, 4096) zeroed read-write bytes + one inaccessible 4 KiB guard page (Linux:
//      one below the region as well)
//   3. KernelCtx{rodata, arg[], watchdog_flag = &zero qword, cap_ctx = &CapRuntimeState, region_bounds[], region_count}
//      (and const_pool = the read-only copy of the unit's @const pool, if it has one) and the dispatcher's own copy of region_bounds;
//      for a unit that uses local.buf also its stack window (Phase 4.6R)
//   4. the Win64 entry registers of abi.reg_graph (rcx, rdx, r8; r9 = &KernelCtx | &kRodata), call __jot_body_<unit>
//   5. exit with the result normalized to its declared width (void: 0). A failed allocation exits with status 126.
//
// ---- __jot_cap_dispatch(ecx = op_id, rdx = &KernelCtx) -> rax (Win64 ABI) ------------------------------------------------
// Reached only through the sealed slot of __jot_cap_gate. It preserves every Win64 non-volatile register, touches no
// vector register, and re-checks on every call, in the order of jot_cap_io.hpp:
//   1. rdx == &standalone KernelCtx, cap_ctx and region_bounds / region_count unmodified
//   2. 1 <= op_id <= 8 and the operation's capability was granted (ExeConst::allowed_ops; the handler of an operation that
//      was not granted is not even emitted); an extended image (Phase 4.4.5B): 1 <= op_id <= 53, an operation 9..53 by its own
//      allowed_ops bit (allowed_ext_ops), cap.fs_open's flags by ExeConst::granted_caps, cap.arena_* by ExeConstExt::max_alloc_bytes
//   3. io_ops < max_io_ops
//   4. every buffer inside ONE region (writable for buffers the OS fills), with no address wrap (an empty buffer touches
//      nothing and is in bounds); for a unit that uses local.buf also inside the frames of the verified functions on the stack:
//      from the rsp of the gate's caller up to the body's return address, at most the certified worst-case stack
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
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace jot::aot::exe {

enum class Os : uint8_t { Linux, Windows };

// ---- configuration ----------------------------------------------------------------------------------------------------
inline constexpr uint64_t kMaxIoOps = 16'777'216;  // Phase 4.7A; 65,536 before
inline constexpr uint64_t kMaxIoBytes = 256ull << 20;
inline constexpr uint32_t kMaxUserArgs = 64;
inline constexpr uint32_t kMaxPathBytes = 4096;
// Phase 4.7B, Linux: a region of these sizes gets madvise(MADV_NOHUGEPAGE). It is the first to hold a whole aligned 2 MiB, and
// with transparent_hugepage=always the first touch of that part would make 2 MiB resident at once. Larger regions keep huge pages.
inline constexpr uint64_t kSmallPagesMin = 2097152, kSmallPagesMax = 4194304;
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

// Phase 4.6B: the restrictions built into an executable (jot build). Without any, the image carries no policy block and runs
// with the user's own file system, network and environment, like any other command-line program.
struct ExePolicy {
    std::string sandbox_root;                             // cap.fs_*: the only directory tree; "": the file system
    bool net_loopback_only = false;                       // cap.net_*: addresses in 127.0.0.0/8 only
    std::optional<std::vector<std::string>> env_allow{};  // cap.env_get: these names only (byte-wise equal)
    uint32_t max_parallel_threads = 0;                    // cap.parallel_for: at most this many threads; 0: kParallelMaxThreads
    bool any() const noexcept { return !sandbox_root.empty() || net_loopback_only || env_allow.has_value() || max_parallel_threads != 0; }
};
// Its .rodata form: this header, then the NUL-terminated root, then the allowed names, each NUL-terminated, and an empty one.
struct ExePolicyBlock {
    uint32_t version = 1;
    uint32_t flags = 0;                 // 1 sandbox | 2 net | 4 env | 8 threads: which restrictions the dispatcher enforces
    uint32_t net_mask = 0;              // an address a is admitted when (a & net_mask) == net_prefix
    uint32_t net_prefix = 0;
    uint32_t max_parallel_threads = 0;
    uint32_t root_at = 0, root_len = 0; // offset from the start of the block, bytes without the NUL
    uint32_t env_at = 0;
};
static_assert(sizeof(ExePolicyBlock) == 32);

struct ExeConfig {
    uint32_t granted_caps = 0;
    uint64_t ext_ops = 0;                    // Phase 4.4: bit k set: the unit uses CapOpId k (9..53); 0: the Phase S1 image
    uint64_t ext_ops_hi = 0;                 // Phase 4.10C: bit k - 64 set: the unit uses CapOpId k (64..71)
    uint64_t ext_ops_v016 = 0;               // v0.1.6: bit k - 77 set: the unit uses CapOpId k (77..82: mmap + atomic)
    uint64_t ext_ops_v033 = 0;               // v0.3.3: bit k - 94 set: the unit uses CapOpId k (94..101: standalone io_ring)
    uint64_t ext_ops_v038 = 0;               // v0.3.8: bit k - 72 set: the unit uses CapOpId k (72..76: standalone win/audio)
    uint64_t ext_ops_v048 = 0;               // v0.4.8: bit k - 103 set: the unit uses CapOpId k (103..106: dynamic FFI)
    uint64_t hal_ops_v024 = 0;               // v0.2.4: bit 0 = kOpHalBlkRw, bit 1 = kOpHalFbBlit (zero impact on earlier kernels)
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
    // Phase 4.7B: an @const table may be the buffer of a read-only operation. The bytes of the unit's tables (without the pool's
    // sentinel), or where a Stage 1 image keeps that number (kStage1PoolBytesRo). Both 0: no buffer may lie in the pool.
    uint32_t const_pool_bytes = 0;
    uint32_t ro_pool_bytes = 0;
    std::vector<ParallelRow> parallel{};   // Phase 4.4B: kParallelTable (worker id order)
    uint32_t ro_parallel = 0;              // its .rodata offset
    uint32_t ro_alloc = 0;                 // Phase 4.4.5B: .rodata offset of the max_alloc_bytes qword (extended images)
    uint32_t ro_hi = 0;                    // Phase 4.10C: .rodata offset of its ExeConstHi (ext_ops_hi != 0)
    uint32_t ro_v016 = 0;                  // v0.1.6: .rodata offset of its ExeConstV016 (ext_ops_v016 != 0)
    uint32_t ro_v033 = 0;                  // v0.3.3: .rodata offset of its ExeConstV033 (ext_ops_v033 != 0)
    uint32_t ro_v038 = 0;                  // v0.3.8: .rodata offset of its ExeConstV038 (ext_ops_v038 != 0)
    uint32_t ro_v048 = 0;                  // v0.4.8: .rodata offset of its ExeConstV048 (ext_ops_v048 != 0)
    std::vector<uint32_t> ffi_cb_offsets{}; // v0.5.0 (P-3): code offsets of user @fn callbacks for cap.ffi_callback_addr
    // Phase 4.5 §3: cap.parallel_for runs on a persistent worker pool (PoolState after ExtState, kWinImportsPool). Phase 4.5B:
    // the Stage 1 DISPATCH_EXT_* blobs carry the same pool (stage1_ext_config), so every extended Stage 1 image has it too.
    bool persistent_pool = true;
    // Phase 4.6R: the unit uses local.buf: the certified worst-case stack bytes below its return address, all of them inside
    // [stack_min, stack_hi) of CapRuntimeState. 0: no local.buf, and no cap.* buffer may lie on the stack.
    uint32_t local_stack_bytes = 0;
    ExePolicy policy{};                    // Phase 4.6B
    uint32_t ro_policy = 0;                // .rodata offset of its ExePolicyBlock (policy.any())
    // Phase 4.8.5B: the ExePolicyBlock at ro_policy decides at run time (`policy` stays empty): the dispatcher tests its flags
    // where a restriction applies (both forms of each path operation), reads net_mask / net_prefix, the env allow-list
    // (env_at) and max_parallel_threads from it; a Windows image keeps NtState (stage1_policy_config)
    bool dynamic_policy = false;
    // v0.5.0: keep byte-for-byte parity with frozen v0.4.x stage1/ DISPATCH_EXT_* and tools/build DISPATCH_POL_*
    bool legacy_stage1_v04 = false;
};

// The policy block of an image, and the .rodata offsets of its two strings.
inline uint32_t policy_root_at(const ExeConfig& cfg) noexcept { return cfg.ro_policy + uint32_t(sizeof(ExePolicyBlock)); }
inline uint32_t policy_env_at(const ExeConfig& cfg) noexcept { return policy_root_at(cfg) + uint32_t(cfg.policy.sandbox_root.size()) + 1; }
inline std::vector<uint8_t> policy_bytes(const ExeConfig& cfg) {
    const ExePolicy& p = cfg.policy;
    ExePolicyBlock b;
    b.flags = (p.sandbox_root.empty() ? 0u : 1u) | (p.net_loopback_only ? 2u : 0u) | (p.env_allow ? 4u : 0u) | (p.max_parallel_threads ? 8u : 0u);
    if (p.net_loopback_only) b.net_mask = 0xFF000000u, b.net_prefix = 0x7F000000u;
    b.max_parallel_threads = p.max_parallel_threads;
    b.root_at = uint32_t(sizeof b);
    b.root_len = uint32_t(p.sandbox_root.size());
    b.env_at = policy_env_at(cfg) - cfg.ro_policy;
    std::vector<uint8_t> out;
    for (const uint32_t w : {b.version, b.flags, b.net_mask, b.net_prefix, b.max_parallel_threads, b.root_at, b.root_len, b.env_at}) {
        for (unsigned i = 0; i < 4; ++i) out.push_back(uint8_t(w >> (8 * i)));
    }
    const auto str = [&](std::string_view s) {
        out.insert(out.end(), s.begin(), s.end());
        out.push_back(0);
    };
    str(p.sandbox_root);
    if (p.env_allow) {
        for (const std::string& name : *p.env_allow) str(name);
    }
    str({});
    return out;
}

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
// Phase 4.4.5B: the ExeConst::allowed_ops of an extended image also sets bit op for every operation 9..53 one of whose
// capabilities was granted; its dispatcher tests that bit on every call (bits 1..8 keep their Phase S1 meaning).
inline constexpr uint64_t allowed_ext_ops(uint32_t granted_caps) noexcept {
    uint64_t m = 0;
    for (uint32_t op = kCapOpExtMin; op <= kCapOpHostedLast; ++op) {
        if ((required_cap_bit(op) & granted_caps) != 0) m |= uint64_t(1) << op;
    }
    return m;
}
static_assert(allowed_ext_ops(kCapStdio) == ((uint64_t(1) << kOpStderrWrite) | (uint64_t(1) << kOpStdioWriteAt) | (uint64_t(1) << kOpLastError)) &&
              (allowed_ext_ops(kHostedCapsMask) >> kCapOpExtMin) == 0x3FFFFFFFFFFFull && (allowed_ext_ops(kCapWatchdog) >> kOpLastError) == 0 &&
              (allowed_ext_ops(kAllCapsMask) & (uint64_t(1) << kOpArenaCreate)) == 0 && (allowed_ops(kHostedCapsMask) >> kCapOpExtMin) == 0);

// ---- zero-initialized runtime data (.bss / .data) -----------------------------------------------------------------------
struct CapRuntimeState {
    uint64_t shadow[abi::kKernelCtxMaxRegions][3];  // expected region_bounds {base, bytes, writable}
    uint64_t region_count;
    uint64_t io_ops;
    uint64_t io_bytes;
    uint64_t argc_user;
    uint64_t argv_ptrs[kMaxUserArgs];
    uint64_t argv_lens[kMaxUserArgs];
    uint64_t scratch[2];                 // timespec
    // Phase 4.6R: the part of the calling thread's stack that belongs to the verified body, for cap.* buffers in local.buf
    // areas. _start sets it only for a unit that uses local.buf (ExeConfig::local_stack_bytes); otherwise it stays [0, 0): empty.
    uint64_t stack_hi;                   // the address of the body's return address (exclusive end)
    uint64_t stack_min;                  // stack_hi - the certified worst-case stack bytes of the whole call graph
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
    kWs2Closesocket, kWs2Getsockname, kWs2Select, kWs2Ioctlsocket, kWs2Setsockopt, kWs2Poll, kWs2Getaddrinfo,
    kWs2Freeaddrinfo, kWs2Count
};
inline constexpr std::array<std::string_view, kWs2Count> kWs2Names = {
    "WSAStartup", "socket", "bind", "listen", "accept", "connect", "send", "recv", "sendto", "recvfrom", "closesocket",
    "getsockname", "select", "ioctlsocket", "setsockopt", "WSAPoll", "getaddrinfo", "freeaddrinfo"};
// Phase 4.7A: Windows functions found with GetProcAddress when an operation first needs them: of kernel32.dll below kSysKernel, then
// one of bcrypt.dll and one of advapi32.dll
enum SysFn : uint32_t {
    kSysLoadLibraryExA, kSysFlushFileBuffers, kSysMoveFileExA, kSysSetEndOfFile, kSysGetSystemTimeAsFileTime, kSysGetConsoleMode,
    kSysSetConsoleMode, kSysGetConsoleScreenBufferInfo, kSysWaitForSingleObject, kSysGetNumberOfConsoleInputEvents,
    kSysReadConsoleInputW, kSysPeekNamedPipe, kSysKernel, kSysBCryptGenRandom = kSysKernel, kSysRtlGenRandom, kSysCount
};
inline constexpr std::array<std::string_view, kSysCount> kSysNames = {
    "LoadLibraryExA", "FlushFileBuffers", "MoveFileExA", "SetEndOfFile", "GetSystemTimeAsFileTime", "GetConsoleMode",
    "SetConsoleMode", "GetConsoleScreenBufferInfo", "WaitForSingleObject", "GetNumberOfConsoleInputEvents", "ReadConsoleInputW",
    "PeekNamedPipe", "BCryptGenRandom", "SystemFunction036"};
struct ExtState {
    // Phase 4.6B: `closes` counts how often the slot was released; its next handle has generation closes + 1 (never 0)
    uint64_t fds[kExtSlots][2];     // {OS handle, u32 cap.fs_open flags (0: free) | u32 closes}
    uint64_t arenas[kExtSlots][4];  // {base, cur bytes, max bytes, closes} (base 0: free); page_up(cur) bytes are committed
    uint64_t socks[kExtSlots][2];   // {OS socket, u32 kind 1 listen / 2 stream / 3 udp (0: free) | u32 closes} (Phase 4.7.5)
    uint64_t alloc_bytes;           // committed bytes over every live arena
    uint64_t envp;                  // Linux: the initial environment block
    uint64_t wsa_state;             // Windows: 0 not loaded, 1 ready, 2 failed
    uint64_t ws2[kWs2Count];        // Windows: the ws2_32.dll entry points (Ws2 order)
    uint64_t sys[kSysCount];        // Windows: the functions of kSysNames found so far
    uint64_t sa[2];                 // sockaddr_in
    uint64_t salen;
    uint64_t tmp;
    uint64_t pfd;                   // Linux pollfd
    uint64_t fdr[2], fdw[2], fde[2];  // Windows one-socket fd_sets
    uint64_t tv;                    // Windows timeval
    uint64_t ts[2];                 // Linux timespec
    uint64_t deadline;              // Phase 4.6B: end of the running socket operation (now_ms)
    // Phase 4.7A: the terminal's mode before the first cap.tty_mode(1) (tty_saved != 0)
    uint64_t tty_saved;
    uint64_t tty_in[2], tty_out[2];  // Windows: {console handle, mode}; tty_out[0] = 0: stdout is no console
    uint8_t tty_termios[2][40];     // Linux: the kernel's struct termios (36 bytes), saved | being changed
    uint64_t tty_pending;           // Windows: the UTF-8 bytes of the last key not read yet, first byte lowest, and
    uint64_t tty_npending;          //   their number
    uint64_t tty_high;              // Windows: a high surrogate waiting for its low half
    uint64_t rename_dir;            // Linux --sandbox: 1 + the open parent directory of cap.fs_rename's old path
    uint64_t dns_servers[4];        // Linux cap.net_resolve: at most three IPv4 addresses, then their number
    uint64_t text_at, text_end;     //   the unread part of a text file in `dents`
    uint64_t polls[2 * kNetPollMax];  // cap.net_poll: struct pollfd (Linux, 8 bytes each) | WSAPOLLFD (16 bytes)
    uint8_t stat[256];              // Linux struct stat | Windows WIN32_FILE_ATTRIBUTE_DATA
    uint8_t find[512];              // Windows WIN32_FIND_DATAA
    uint8_t wsadata[512];           // Windows WSADATA
    uint8_t dents[kExtDentsBytes];  // Linux getdents64 records
    uint8_t names[kExtNamesBytes];  // collected NUL-terminated directory entry names
    // Phase 4.7C (appended: every offset above keeps its value, and the 64-byte aligned PoolState / NtState behind it too)
    uint64_t last_error;            // cap.last_error(): (CapErrKind << 32) | os error of the last operation, 0 after a success
    uint64_t err_kind;              // the CapErrKind a failure of the running operation is reported as (staged by the checks)
};
static_assert(std::is_standard_layout_v<ExtState> && sizeof(ExtState) % 8 == 0);
// Phase 4.7C: the two appended words stay inside the 64-byte granule the structure already ended in
static_assert((offsetof(ExtState, last_error) + 63) / 64 == (sizeof(ExtState) + 63) / 64);

// ---- Phase 4.6B: ExePolicy::sandbox_root on Windows -----------------------------------------------------------------------
enum Nt : uint32_t {
    kNtCreateFile, kNtQueryInformationFile, kNtSetInformationFile, kNtQueryDirectoryFile, kRtlMultiByteToUnicodeN,
    kRtlUnicodeToMultiByteN, kNtCount
};
inline constexpr std::array<std::string_view, kNtCount> kNtNames = {
    "NtCreateFile", "NtQueryInformationFile", "NtSetInformationFile", "NtQueryDirectoryFile", "RtlMultiByteToUnicodeN",
    "RtlUnicodeToMultiByteN"};
struct NtState {
    uint64_t state;               // 0 not loaded, 1 ready, 2 failed
    uint64_t fn[kNtCount];        // the ntdll.dll entry points (Nt order)
    uint64_t root;                // the sandbox root, open for the life of the process and not shared for deletion
    uint64_t name[2];             // UNICODE_STRING of the relative path
    uint64_t oa[6];               // OBJECT_ATTRIBUTES {48, root, &name, OBJ_CASE_INSENSITIVE | OBJ_DONT_REPARSE, 0, 0}
    uint64_t iosb[2];             // IO_STATUS_BLOCK
    uint64_t handle;
    uint64_t tmp;
    uint64_t info[8];             // FILE_NETWORK_OPEN_INFORMATION
    uint8_t narrow[1024];         // one directory entry name in the ANSI code page
    uint16_t path[kMaxPathBytes + 8];
};
static_assert(std::is_standard_layout_v<NtState> && sizeof(NtState) % 8 == 0);
inline bool nt_sandbox(Os os, const ExeConfig& cfg) noexcept {
    return os == Os::Windows && cfg.uses_cap_gate && (!cfg.policy.sandbox_root.empty() || cfg.dynamic_policy);
}

// ---- Phase 4.10C: operations 64..71 (cap.proc_* and cap.exec_*), see emit_dispatch_hi -------------------------------------
struct HiProc {
    uint64_t live, closes;  // closes: how often the slot was released; the handle in use has generation closes + 1
    uint64_t in, out, err;  // the parent's pipe ends: a HANDLE | fd + 1 (0: closed)
    uint64_t proc;          // the process HANDLE | the process id
    uint64_t ended, code;
};
struct HiExec {
    uint64_t base, closes;  // base 0: free
    uint64_t bytes;         // of the whole reservation
    uint64_t entry, ro, pool;
    uint64_t form;          // bit 0: the C ABI form of a Stage 1 library, bit 1: System V
    uint64_t spare;
};
static_assert(sizeof(HiProc) == 64 && sizeof(HiExec) == 64);
// Windows: the functions of kernel32.dll an image finds with GetProcAddress when it first needs one of them
enum HiFn : uint32_t {
    kHiVirtualProtect, kHiFlushInstructionCache, kHiVirtualQuery, kHiCreatePipe, kHiSetHandleInformation, kHiSetNamedPipeHandleState,
    kHiInitializeAttributes, kHiUpdateAttribute, kHiCreateProcessW, kHiMultiByteToWideChar, kHiCreateJobObjectA, kHiSetInformationJobObject,
    kHiAssignProcessToJobObject, kHiResumeThread,
    kHiTerminateProcess, kHiGetExitCodeProcess, kHiWaitForSingleObject, kHiPeekNamedPipe, kHiFnCount
};
inline constexpr std::array<std::string_view, kHiFnCount> kHiFnNames = {
    "VirtualProtect", "FlushInstructionCache", "VirtualQuery", "CreatePipe", "SetHandleInformation", "SetNamedPipeHandleState",
    "InitializeProcThreadAttributeList", "UpdateProcThreadAttribute", "CreateProcessW", "MultiByteToWideChar", "CreateJobObjectA", "SetInformationJobObject",
    "AssignProcessToJobObject", "ResumeThread", "TerminateProcess", "GetExitCodeProcess", "WaitForSingleObject", "PeekNamedPipe"};
struct HiState {
    HiProc procs[kProcSlots];
    HiExec execs[kExecSlots];
    uint8_t ctx[sizeof(abi::KernelCtxExt)];  // (64-byte aligned) the KernelCtxExt of the library being called
    uint64_t fn[kHiFnCount];          // Windows
    uint64_t ready;                   // Windows: every fn was found; Linux: SIGPIPE is ignored
    uint64_t job;                     // Windows: the job object that holds every child
    uint64_t arg4, arg5;              // cap_args[4..5]
    uint64_t slot;                    // the 1-based slot being filled
    uint64_t ts[2], deadline;         // monotonic milliseconds
    uint64_t spin_cnt;                // v0.5.0 (P-2): short micro-spin count before Sleep(1) in tick()
    uint64_t tmp[4];
    uint64_t pipe[2 * 4];             // {read end, write end} of each pipe: Windows HANDLE[4][2] | Linux int[4][2]
    uint64_t sec[3][4];               // cap.exec_load: the code, read-only and record sections = {va, offset, bytes, how many}
    uint64_t pe;                      //   1: a PE image, 0: ELF
    uint64_t rec, rec_end;            //   the text of the record
    uint64_t code, code_len;          //   the hashed code inside the image (address, bytes)
    uint64_t entry, pool, form;       //   the entry inside it, the @const pool inside the read-only data, HiExec::form
    uint64_t base, bytes, map_ro;     //   the new mapping: reservation, its bytes, the read-only data inside it
    uint8_t claimed[32], cert[32], digest[32];
    uint32_t sha_h[8], sha_w[64];
    uint8_t block[128];
    uint64_t frame[kExecFrameBytes / 8];  // cap.exec_call: the private copy of the CallFrame
    uint64_t slice[kExecArgsMax + 1][3];  //   {base, bytes, writable} of every argument; the last one is the CallFrame itself
    uint64_t val[kExecArgsMax];           //   what the kernel receives
    uint64_t gpr[6], fpr[8];              //   System V: rdi, rsi, rdx, rcx, r8, r9 and xmm0..7
    uint64_t rax, xmm0;
    uint8_t xmm[10][16];                  //   Linux: xmm6..15 of the caller, which System V code does not keep
    uint8_t startup[112], procinfo[24], jobinfo[144], attributes[256], mbi[48];  // Windows
    uint64_t ptrs[2][kProcArgsMax + 5];   // cap.proc_spawn: argv (argv[0] = exe) and the environment, each ends in 0
    uint8_t exe[kProcPathMax + 9];
    uint8_t pack[2][kProcPackMax + 8];    //   the private copies `ptrs` points into
    uint8_t cmd[69632];                   //   Windows: the command line, every argument quoted
    uint16_t wexe[kProcPathMax + 8];      //   v0.5.1 (F-2): UTF-16LE exe path for CreateProcessW
    uint16_t wcmd[kProcCmdMax + 16];      //   v0.5.1 (F-2): UTF-16LE command line for CreateProcessW
    uint16_t wenv[kProcPackMax + 8];      //   v0.5.1 (F-2): UTF-16LE Unicode environment block
};
static_assert(std::is_standard_layout_v<HiState> && sizeof(HiState) % 8 == 0 && offsetof(HiState, ctx) % 64 == 0 &&
              2 * kProcPathMax + 2 * kProcPackMax + 3 * (kProcArgsMax + 1) + 8 < sizeof(HiState::cmd));
// Read-only constants of emit_dispatch_hi (ExeConfig::ro_hi)
struct ExeConstHi {
    uint64_t allowed_ops = 0;   // bit k - 64 set: the image uses operation k and its capability was granted
    uint64_t policy_flags = 0;  // ExePolicyBlock::flags: the operations are refused unless it is 0 (no policy could confine them)
};
static_assert(sizeof(ExeConstHi) == 16);
inline constexpr uint64_t allowed_hi_ops(uint32_t granted_caps) noexcept {
    uint64_t m = 0;
    for (uint32_t op = kCapOpHiMin; op <= kCapOpAotHiLast; ++op) {
        if ((required_cap_bit(op) & granted_caps) != 0) m |= uint64_t(1) << (op - kCapOpHiMin);
    }
    return m;
}
static_assert(allowed_hi_ops(kCapProc) == 0x1F && allowed_hi_ops(kCapExec) == 0xE0 && allowed_hi_ops(kAllCapsMask) == 0);

// ---- v0.1.6: standalone zero-libc cap.mmap_* (77..80) + cap.atomic_* (81..82), see emit_dispatch_v016 ----------------------
struct V016Mmap {
    uint64_t live, closes;  // live != 0: occupied; handle generation = closes + 1
    uint64_t base, size;    // mapped read-only view (0 if 0-byte file) & file length in bytes
    uint64_t hmap;          // Windows: file-mapping HANDLE (0 on Linux or 0-byte file)
    uint64_t pad[3];
};
static_assert(sizeof(V016Mmap) == 64);
enum V016Fn : uint32_t {
    kV16GetFileSizeEx,
    kV16CreateFileMappingA,
    kV16MapViewOfFile,
    kV16UnmapViewOfFile,
    kV16MultiByteToWideChar,
    kV16CreateFileW,
    kV16FnCount
};
inline constexpr std::array<std::string_view, kV16FnCount> kV016FnNames = {
    "GetFileSizeEx", "CreateFileMappingA", "MapViewOfFile", "UnmapViewOfFile", "MultiByteToWideChar", "CreateFileW"};
struct V016State {
    V016Mmap mmaps[kMmapSlots];
    uint64_t fn[kV16FnCount];
    uint64_t ready, slot, tmp[4];
    uint8_t stat[256];
    uint8_t path[4104];
    uint16_t wpath[4104];  // v0.5.0 (P-2): UTF-16LE converted path for CreateFileW
};
static_assert(std::is_standard_layout_v<V016State> && sizeof(V016State) % 8 == 0);
struct ExeConstV016 {
    uint64_t allowed_ops = 0;   // bit k - 77 set: image uses CapOpId k (77..82) and capability granted
    uint64_t reserved = 0;
};
static_assert(sizeof(ExeConstV016) == 16);
inline constexpr uint64_t allowed_v016_ops(uint32_t granted_caps) noexcept {
    uint64_t m = 0;
    for (uint32_t op = kOpMmapOpenRo; op <= kOpAtomicCas; ++op) {
        if ((required_cap_bit(op) & granted_caps) != 0) m |= uint64_t(1) << (op - kOpMmapOpenRo);
    }
    return m;
}
static_assert(allowed_v016_ops(kCapMmap) == 0x0Fu && allowed_v016_ops(kCapParallel) == 0x30u);

// ---- v0.3.3: standalone zero-libc cap.io_ring_* (94..101: Linux io_uring 425/426/427 + Windows IOCP), emit_dispatch_v033 ---
inline constexpr uint32_t kV033RingSlots = 4;
inline constexpr uint32_t kV033RegBufs = 8;
inline constexpr uint32_t kV033PendCap = 16;
struct V033Ring {
    uint64_t live;              // +0   0 = free, 1 = occupied
    uint64_t closes;            // +8   generation = closes + 1
    uint64_t backend;           // +16  1 = Linux io_uring, 2 = Win32 IOCP, 3 = Linux pread/pwrite fallback
    uint64_t ring_fd;           // +24  Linux: io_uring fd | Windows: IOCP HANDLE
    uint64_t sq_ring;           // +32  Linux: mmap SQ/CQ ring base
    uint64_t sq_ring_len;       // +40
    uint64_t sqes;              // +48  Linux: mmap SQEs base
    uint64_t sqes_len;          // +56
    uint32_t sq_head_off;       // +64
    uint32_t sq_tail_off;       // +68
    uint32_t sq_mask_off;       // +72
    uint32_t sq_array_off;      // +76
    uint32_t cq_head_off;       // +80
    uint32_t cq_tail_off;       // +84
    uint32_t cq_mask_off;       // +88
    uint32_t cq_cqes_off;       // +92
    uint64_t fixed_count;       // +96  number of registered fixed buffers (0..8)
    uint64_t fixed_registered;  // +104 1 if kernel IORING_REGISTER_BUFFERS succeeded (or Win32 pinned)
    uint64_t pend_head;         // +112 fallback completion queue head
    uint64_t pend_tail;         // +120 fallback completion queue tail
    uint64_t fixed_iov[kV033RegBufs][2];  // +128..+255 ({base, len}: exact Linux struct iovec)
    uint64_t pend_ev[kV033PendCap][2];    // +256..+511 ({tag, bytes_or_err})
};
static_assert(sizeof(V033Ring) == 512 && offsetof(V033Ring, fixed_iov) == 128 && offsetof(V033Ring, pend_ev) == 256);
enum V033Fn : uint32_t { kV33CreateIocp, kV33PostIocp, kV33GetIocp, kV33FnCount };
inline constexpr std::array<std::string_view, kV33FnCount> kV033FnNames = {
    "CreateIoCompletionPort", "PostQueuedCompletionStatus", "GetQueuedCompletionStatus"};
struct V033State {
    V033Ring rings[kV033RingSlots];
    uint64_t fn[kV33FnCount];
    uint64_t ready;
    uint64_t slot;
    uint64_t params[16];  // 128 B scratch: Linux IoUringParams (120 B) or Win32 OVERLAPPED (32 B) + out words
    uint64_t args[6];     // saved cap args 0..5
};
static_assert(std::is_standard_layout_v<V033State> && sizeof(V033State) % 8 == 0);
struct ExeConstV033 {
    uint64_t allowed_ops = 0;  // bit k - 94 set: image uses CapOpId k (94..101) and capability granted
    uint64_t reserved = 0;
};
static_assert(sizeof(ExeConstV033) == 16);
inline constexpr uint64_t allowed_v033_ops(uint32_t granted_caps) noexcept {
    uint64_t m = 0;
    for (uint32_t op = kOpIoRingOpen; op <= kOpIoRingSubmitFixedWrite; ++op) {
        if ((required_cap_bit(op) & granted_caps) != 0) m |= uint64_t(1) << (op - kOpIoRingOpen);
    }
    return m;
}
static_assert(allowed_v033_ops(kCapFsRead | kCapFsWrite) == 0xFFu && allowed_v033_ops(kCapFsRead) == 0x7Bu);

// ---- v0.3.8 / v0.5.0 (P-2): standalone zero-libc cap.win_* (72..76: Unicode Win32 WndClass + IME + ring-buffered stereo/mono PCM audio)
inline constexpr uint32_t kV038WinSlots = 4;
inline constexpr uint32_t kV038EvRingCap = 32;
inline constexpr uint32_t kV038AudioSlots = 8;
struct V038AudioSlot {
    uint8_t whdr[48];  // +0..+47   WAVEHDR
    uint64_t buf_ptr;  // +48       VirtualAlloc PCM buffer
    uint64_t buf_cap;  // +56       allocated bytes
    uint64_t active;   // +64       1 = submitted to waveOut
    uint64_t pad;      // +72
};
static_assert(sizeof(V038AudioSlot) == 80);
struct V038Win {
    uint64_t live;           // +0    0 = free, 1 = occupied
    uint64_t closes;         // +8    generation = closes + 1
    uint64_t width;          // +16
    uint64_t height;         // +24
    uint64_t flags;          // +32   bit 0 = headless, bit 1 = pace_audio, bit 2 = stereo
    uint64_t frames;         // +40   presented frame count
    uint64_t last_hash;      // +48   FNV-1a 64-bit hash of last presented frame
    uint64_t audio_samples;  // +56   total PCM i16 samples written
    uint64_t hwnd;           // +64   Windows live HWND (0 when headless or Linux)
    uint64_t hdc;            // +72   Windows live HDC (0 when headless or Linux)
    uint64_t closed_flag;    // +80   1 if closed by user
    uint64_t hwo;            // +88   Windows HWAVEOUT handle (0 when unopened)
    uint64_t ev_head;        // +96   event ring head (consumer)
    uint64_t ev_tail;        // +104  event ring tail (producer)
    uint64_t aring_next;     // +112  next audio ring slot hint
    uint64_t pad0;           // +120
    uint64_t ev_buf[kV038EvRingCap][4];       // +128..+1151  (1024 B)
    V038AudioSlot aring[kV038AudioSlots];     // +1152..+1791 (640 B)
    uint64_t pad1[32];                        // +1792..+2047 (256 B)
};
static_assert(sizeof(V038Win) == 2048 && offsetof(V038Win, ev_buf) == 128 && offsetof(V038Win, aring) == 1152);
enum V038Fn : uint32_t {
    kV38GetEnvA,
    kV38MultiByteToWideChar,
    kV38GetModHandleW,
    kV38RegClassExW,
    kV38CreateWinExW,
    kV38DefWndProcW,
    kV38SetWinLongPtrW,
    kV38GetWinLongPtrW,
    kV38AdjWinRect,
    kV38ShowWin,
    kV38PeekMsgW,
    kV38TransMsg,
    kV38DispMsgW,
    kV38GetDC,
    kV38ReleaseDC,
    kV38DestroyWin,
    kV38IsWindow,
    kV38StretchDIBits,
    kV38WaveOutOpen,
    kV38WaveOutPrep,
    kV38WaveOutWrite,
    kV38WaveOutUnprep,
    kV38WaveOutReset,
    kV38WaveOutClose,
    kV38FnCount
};
struct V038State {
    V038Win wins[kV038WinSlots];  // 8192 B
    uint64_t fn[kV38FnCount];     // 192 B
    uint64_t ready;               // 0 = init, 2 = gui resolved
    uint64_t audio_ready;         // 0 = init, 1 = failed, 2 = winmm resolved
    uint64_t wndclass_reg;        // 1 once RegisterClassExW succeeded
    uint64_t args[6];             // 48 B
    uint32_t bmi[12];             // 48 B BITMAPINFOHEADER
    uint64_t msg[8];              // 64 B Win32 MSG
    uint8_t wc[80];               // 80 B WNDCLASSEXW
    uint32_t rect[4];             // 16 B RECT
    uint8_t wfex[24];             // 24 B WAVEFORMATEX
    uint8_t whdr[48];             // 48 B scratch WAVEHDR
    uint64_t ts[2];               // 16 B Linux timespec for nanosleep
    uint8_t title[264];           // NUL-terminated UTF-8 title (<= 256 B)
    uint16_t wtitle[264];         // UTF-16LE converted title
    uint8_t env_buf[16];          // JOT_HEADLESS buffer
};
static_assert(std::is_standard_layout_v<V038State> && sizeof(V038State) % 8 == 0);
struct ExeConstV038 {
    uint64_t allowed_ops = 0;  // bit k - 72 set: image uses CapOpId k (72..76) and kCapWin granted
    uint64_t reserved = 0;
};
static_assert(sizeof(ExeConstV038) == 16);
inline constexpr uint64_t allowed_v038_ops(uint32_t granted_caps) noexcept {
    uint64_t m = 0;
    for (uint32_t op = kOpWinOpen; op <= kOpWinAudioWrite; ++op) {
        if ((required_cap_bit(op) & granted_caps) != 0) m |= uint64_t(1) << (op - kOpWinOpen);
    }
    return m;
}
static_assert(allowed_v038_ops(kCapWin) == 0x1Fu && allowed_v038_ops(kCapStdio) == 0u);

// ---- v0.4.8 / v0.5.0 (P-2/P-3): standalone zero-libc dynamic FFI (103..110) + cap.self_exe_path (111), emit_dispatch_v048 --
inline constexpr uint32_t kV048LibSlots = 64;
inline constexpr uint32_t kV048SymSlots = 512;
struct V048Lib {
    uint64_t live;    // +0   0 = free, 1 = occupied
    uint64_t closes;  // +8   generation = closes + 1
    uint64_t hmod;    // +16  Win32 HMODULE
    uint64_t pad;     // +24
};
static_assert(sizeof(V048Lib) == 32);
struct V048Sym {
    uint64_t live;      // +0   0 = free, 1 = occupied
    uint64_t closes;    // +8   generation = closes + 1
    uint64_t fn;        // +16  resolved C ABI function pointer
    uint64_t lib_slot;  // +24  1..kV048LibSlots
    uint64_t lib_gen;   // +32  lib generation when resolved
    uint64_t pad[3];    // +40..+63
};
static_assert(sizeof(V048Sym) == 64);
struct V048GpuBuf {
    uint64_t live;    // +0   0 = free, 1 = host_buf, 2 = cuda_devptr
    uint64_t closes;  // +8   generation = closes + 1
    uint64_t ptr;     // +16  host pointer or CUdeviceptr
    uint64_t size;    // +24  allocated byte size
};
static_assert(sizeof(V048GpuBuf) == 32);
struct V048GpuMod {
    uint64_t live;    // +0   0 = free, 1 = verified_no_driver, 2 = cuda_loaded
    uint64_t closes;  // +8   generation = closes + 1
    uint64_t cu_mod;  // +16  CUmodule
    uint64_t cu_fn;   // +24  CUfunction
};
static_assert(sizeof(V048GpuMod) == 32);
inline constexpr uint32_t kV048GpuBufSlots = 32;
inline constexpr uint32_t kV048GpuModSlots = 32;
struct V048State {
    V048Lib libs[kV048LibSlots];       // 2048 B
    V048Sym syms[kV048SymSlots];       // 32768 B
    uint64_t free_lib_fn;              // cached kernel32!FreeLibrary
    uint64_t fn_get_mod_w;             // cached kernel32!GetModuleFileNameW
    uint64_t fn_wc2mb;                 // cached kernel32!WideCharToMultiByte
    uint64_t saved_ctx;                // &KernelCtx for user @fn C ABI callbacks
    uint64_t cb_targets[kFfiUserCbMax];// resolved code addresses for user @fn callbacks 0..63
    uint64_t args[6];                  // 48 B
    uint8_t path[4104];                // NUL-terminated library / self-exe UTF-8 path (<= 4095 B)
    uint16_t wpath[4104];              // UTF-16LE self-exe path scratch
    uint8_t sym[264];                  // NUL-terminated symbol name (<= 256 B)
    // v0.5.3 (G-1): standalone @cap.grant(gpu) runtime state (appended so all prior offsets are unchanged)
    V048GpuBuf gpu_bufs[kV048GpuBufSlots]; // 1024 B
    V048GpuMod gpu_mods[kV048GpuModSlots]; // 1024 B
    uint64_t gpu_fns[16];              // [0..12]=CUDA Driver API, [13]=GetEnvA, [14]=VirtualAlloc, [15]=VirtualFree
    uint64_t gpu_state;                // 0=uninit, 1=host_fallback, 2=cuda_ready
    uint64_t gpu_ctx;                  // CUcontext
    uint64_t gpu_dev;                  // CUdevice
    uint64_t gpu_bytes;                // live allocated bytes
    uint64_t gpu_dispatches;           // completed dispatches/launches
    uint64_t gpu_arg_vals[16];         // scalar or CUdeviceptr+off values for cuLaunchKernel
    uint64_t gpu_arg_ptrs[16];         // &gpu_arg_vals[i] array for cuLaunchKernel
    uint64_t gpu_seen_slot[16];        // non-aliasing check scratch
    uint64_t gpu_seen_off[16];         // non-aliasing check scratch
    uint64_t gpu_seen_rw[16];          // non-aliasing check scratch
    uint8_t gpu_entry[256];            // NUL-terminated .entry name
};
static_assert(std::is_standard_layout_v<V048State> && sizeof(V048State) % 8 == 0);
struct ExeConstV048 {
    uint64_t allowed_ops = 0;  // bits 0..14: CapOpId 103..117; bits 16..21: CapOpId 84..89
    uint64_t reserved = 0;     // v0.5.0 (P-3): (cb_count << 32) | rel_off_from_ro_v048 to uint64_t cb_offsets[cb_count]
};
static_assert(sizeof(ExeConstV048) == 16);
inline constexpr uint64_t allowed_v048_ops(uint32_t granted_caps) noexcept {
    uint64_t m = 0;
    for (uint32_t op = kOpFfiOpen; op <= kOpGpuUnload; ++op) {
        if ((required_cap_bit(op) & granted_caps) != 0) m |= uint64_t(1) << (op - kOpFfiOpen);
    }
    for (uint32_t op = kOpGpuInfo; op <= kOpGpuDispatchPtx; ++op) {
        if ((required_cap_bit(op) & granted_caps) != 0) m |= uint64_t(1) << (16u + (op - kOpGpuInfo));
    }
    return m;
}
static_assert(allowed_v048_ops(kCapFfi) == 0xFFu && allowed_v048_ops(kCapFsRead) == 0x100u &&
              allowed_v048_ops(kCapClock) == 0x200u &&
              allowed_v048_ops(kCapGpu) == 0x003F7C00u &&
              allowed_v048_ops(kCapFfi | kCapFsRead | kCapClock) == 0x3FFu && allowed_v048_ops(kCapStdio) == 0u);

// ---- Phase 4.5 §3: the persistent cap.parallel_for pool (an extended image with cfg.persistent_pool) ----------------------
// PoolState follows ExtState (64-byte aligned). The workspace (kParallelMaxThreads blocks of kParallelBlockBytes, mapped once)
// keeps one block per worker: the Phase 4.4B fields {entry, begin, end, In, Out, extra, &ctx, result, tid, mxcsr} plus
// {generation stamp, parked flag, event | stack, first generation, &PoolState, exit flag} and the private KernelCtxExt at +128. gen, done and
// main_sleep sit on their own cache lines; the futex words are their low 32 bits (Linux FUTEX_WAIT_PRIVATE / WAKE_PRIVATE).
struct PoolState {
    uint64_t ws;          // +0    workspace base (0: not mapped yet)
    uint64_t spawned;     // +8    live worker threads: workers 1 .. spawned
    uint64_t need;        // +16   workers of the current generation (T - 1)
    uint64_t done_event;  // +24   Windows: auto-reset event the calling thread parks on
    uint64_t shutdown;    // +32   reserved, always 0 (a worker is stopped by its own kPoolBlkExit; exit ends every parked one)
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
inline constexpr int32_t kPoolBlkGen = 80, kPoolBlkSleep = 88, kPoolBlkEvent = 96, kPoolBlkSeen = 104, kPoolBlkPool = 112,
                         kPoolBlkExit = 120;
inline constexpr int32_t kPoolBlkStack = kPoolBlkEvent;  // Linux: base of the stack mapping (its workers park on a futex, not an event)
inline constexpr int kPoolSpin = 2000;                 // _mm_pause() spins before a thread parks
inline constexpr uint32_t kFutexWaitPrivate = 128, kFutexWakePrivate = 129;

// Data block layout: KernelCtx | CapRuntimeState | (Windows) argument bytes | (extended) ExtState | (pool) PoolState |
// (Windows --sandbox) NtState | (Phase 4.10C: operations 64..71) HiState
struct Layout {
    uint32_t state_at = kStateAt, tokens_at = kTokensAt, ext_at = 0, bytes = 0, pool_at = 0, nt_at = 0, hi_at = 0, v016_at = 0,
             v033_at = 0, v038_at = 0, v048_at = 0;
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
    if (nt_sandbox(os, cfg)) {
        L.nt_at = (L.bytes + 63u) & ~63u;
        L.bytes = L.nt_at + uint32_t(sizeof(NtState));
    }
    if (cfg.ext_ops_hi != 0) {
        L.hi_at = (L.bytes + 63u) & ~63u;
        L.bytes = L.hi_at + uint32_t(sizeof(HiState));
    }
    if (cfg.ext_ops_v016 != 0) {
        L.v016_at = (L.bytes + 63u) & ~63u;
        L.bytes = L.v016_at + uint32_t(sizeof(V016State));
    }
    if (cfg.ext_ops_v033 != 0) {
        L.v033_at = (L.bytes + 63u) & ~63u;
        L.bytes = L.v033_at + uint32_t(sizeof(V033State));
    }
    if (cfg.ext_ops_v038 != 0) {
        L.v038_at = (L.bytes + 63u) & ~63u;
        L.bytes = L.v038_at + uint32_t(sizeof(V038State));
    }
    if (cfg.ext_ops_v048 != 0) {
        L.v048_at = (L.bytes + 63u) & ~63u;
        L.bytes = L.v048_at + uint32_t(sizeof(V048State));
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
    kQueryPerformanceCounter, kQueryPerformanceFrequency, kGetFileType, kImportCount
};
inline constexpr std::array<std::string_view, kImportCount> kWinImports = {
    "ExitProcess", "VirtualAlloc", "GetStdHandle", "WriteFile", "ReadFile", "CreateFileA", "CloseHandle", "GetCommandLineA",
    "QueryPerformanceCounter", "QueryPerformanceFrequency", "GetFileType"};
// Phase 4.4A: appended after kWinImports (only in an extended image)
enum ImportExt : uint32_t {
    kSetFilePointerEx = kImportCount, kGetFileAttributesExA, kCreateDirectoryA, kDeleteFileA, kRemoveDirectoryA,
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
inline constexpr uint32_t kStage1PoolRo = 320;       // Phase 4.7B: the constant pool behind the start-up table, and word 37 of the
inline constexpr uint32_t kStage1PoolBytesRo = 296;  // table (Work[3493]): its bytes. A program has at most 7 parameters, so the
                                                     // eighth scalar slot this word belongs to is never used
// The basic dispatchers (cap operations 1..8): stage1/runtime_x64.jots DISPATCH_WIN / DISPATCH_LINUX.
inline ExeConfig stage1_basic_config() {
    ExeConfig c;
    c.granted_caps = 31;
    c.ro_const_pool = kStage1PoolRo;
    c.ro_pool_bytes = kStage1PoolBytesRo;
    return c;
}
inline ExeConfig stage1_ext_config() {
    ExeConfig c = stage1_basic_config();
    c.uses_cap_gate = true;
    for (uint32_t op = kCapOpExtMin; op <= kCapOpHostedLast; ++op) c.ext_ops |= uint64_t(1) << op;
    c.ro_parallel = kStage1ParallelRo;
    c.ro_alloc = kStage1AllocRo;
    c.persistent_pool = true;  // Phase 4.5B: stage1/ carries the pool (PoolState, kWinImportsPool) in every extended image
    c.legacy_stage1_v04 = true;
    return c;
}
// Phase 4.8.5B: the dispatchers of a confined image of the pure-.jots builder (tools/jotbuild.jots DISPATCH_POL_WIN /
// DISPATCH_POL_LINUX): the extended ones whose ExePolicyBlock lies at the marker offset kStage1PolicyRo (its fixup rows name
// Stage 1 symbol 5, offsets relative to the block) and is read at run time; a Windows one keeps NtState behind PoolState.
inline constexpr uint32_t kStage1PolicyRo = 0x20000;
inline ExeConfig stage1_policy_config() {
    ExeConfig c = stage1_ext_config();
    c.legacy_stage1_v04 = false;  // tools/build/emit_exe.jots DISPATCH_POL_* carries the v0.5.0 P-2/P-3 dispatcher
    c.dynamic_policy = true;
    c.ro_policy = kStage1PolicyRo;
    return c;
}
// Phase 4.10C: the runtime of an image of the pure-.jots builder that uses cap.proc_* or cap.exec_* (tools/jotbuild.jots): the
// extended dispatcher DISPATCH_EXT_WIN / DISPATCH_EXT_LINUX, byte for byte, right behind the one of the operations 64..71
// (emit_dispatch_hi: tools/build DISPATCH_HI_WIN / DISPATCH_HI_LINUX, a whole number of 64-byte lines whose `base` is the byte
// behind them), whose ExeConstHi lies at the marker offset kStage1HiRo (fixup rows: Stage 1 symbol 5, relative to the block).
inline constexpr uint32_t kStage1HiRo = 0x30000;
inline ExeConfig stage1_tool_runtime_config() {
    ExeConfig c = stage1_ext_config();
    c.legacy_stage1_v04 = false;  // tools/build/emit_exe.jots carries the v0.5.0 P-2/P-3 dispatcher
    c.ext_ops_hi = 0xFF;
    c.ro_hi = kStage1HiRo;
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
    return cfg.ext_ops != 0 || nt_sandbox(Os::Windows, cfg) ? std::span<const std::string_view>(kWinImportsExt)
                                                            : std::span<const std::string_view>(kWinImports);
}

// =====================================================================================================================
// mini assembler
// =====================================================================================================================
enum Reg : int { rax = 0, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15 };
enum class Alu : uint8_t { Add = 0, Or = 1, And = 4, Sub = 5, Xor = 6, Cmp = 7 };
enum class CC : uint8_t { B = 2, AE = 3, E = 4, NE = 5, BE = 6, A = 7, S = 8, NS = 9, L = 12, LE = 14 };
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
        for (const auto& [at, l, add] : rel_) {
            if (pos_[l] == kUnbound) return false;
            put32(at, uint32_t(int64_t(pos_[l]) + add - int64_t(at + 4)));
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
    void test8(Sym s, uint32_t off, uint8_t v) {                      // test byte [rip + s + off], imm8
        u8(0xF6);
        u8(0x05);
        fix(s, off - 1);  // the immediate follows the disp32: the next instruction starts one byte later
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
    void call_reg(Reg r) {                                            // call r64
        if (r & 8) u8(0x41);
        u8(0xFF);
        u8(0xD0u | unsigned(r & 7));
    }
    void movq_xmm_gpr(int xmm, Reg r) {                               // movq xmm, r64
        u8(0x66);
        rex(true, xmm, 0, r);
        u8(0x0F);
        u8(0x6E);
        u8(0xC0u | (unsigned(xmm & 7) << 3) | unsigned(r & 7));
    }
    void movq_gpr_xmm(Reg r, int xmm) {                               // movq r64, xmm
        u8(0x66);
        rex(true, xmm, 0, r);
        u8(0x0F);
        u8(0x7E);
        u8(0xC0u | (unsigned(xmm & 7) << 3) | unsigned(r & 7));
    }
    void movsx16(Reg d, Reg s) {                                      // movsx r64, r16
        rex(true, d, 0, s);
        u8(0x0F);
        u8(0xBF);
        u8(0xC0u | (unsigned(d & 7) << 3) | unsigned(s & 7));
    }
    void setcc(CC c, Reg d) {                                         // setcc r8 (low regs rax..rbx)
        u8(0x0F);
        u8(0x90u | unsigned(c));
        u8(0xC0u | unsigned(d & 7));
    }
    void movzx8(Reg d, Reg s) {                                       // movzx r32, r8
        u8(0x0F);
        u8(0xB6);
        u8(0xC0u | (unsigned(d & 7) << 3) | unsigned(s & 7));
    }
    void lea(Reg d, Label l, int64_t add = 0) {                       // lea d, [rip + label + add]
        rex(true, d, 0, 0);
        u8(0x8D);
        u8(0x05u | (unsigned(d & 7) << 3));
        rel(l, add);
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
    void store16(const M& m, Reg s) {                                 // mov word [m], s
        u8(0x66);
        rm(false, {0x89}, s, m);
    }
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
    void cpuid() { raw({0x0F, 0xA2}); }
    void xgetbv() { raw({0x0F, 0x01, 0xD0}); }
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
    void lock_cmpxchg(const M& m, Reg r) {                            // lock cmpxchg [m], r (compares rax, writes r)
        u8(0xF0);
        rm(true, {0x0F, 0xB1}, r, m);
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
    void store_teb_last_error(Reg s) {                                // mov gs:[0x68], r32 (TEB::LastErrorValue)
        u8(0x65);
        if (s & 8) u8(0x44);
        u8(0x89);
        u8(0x04u | (unsigned(s & 7) << 3));
        u8(0x25);
        u32(0x68);
    }
    // ---- Phase 4.10C additions (emit_dispatch_hi only)
    void alu32(Alu op, Reg d, Reg s) { rr(false, uint8_t((unsigned(op) << 3) | 3u), d, s); }
    void alu32(Alu op, Reg d, const M& m) { rm(false, {uint8_t((unsigned(op) << 3) | 3u)}, d, m); }
    void alu32(Alu op, const M& m, Reg s) { rm(false, {uint8_t((unsigned(op) << 3) | 1u)}, s, m); }
    void ror32(Reg r, uint8_t n) { shift(1, r, n, false); }
    void shr32(Reg r, uint8_t n) { shift(5, r, n, false); }
    void load32s(Reg d, const M& m) { rm(true, {0x63}, d, m); }       // movsxd r64, dword
    void load8s(Reg d, const M& m) { rm(true, {0x0F, 0xBE}, d, m); }  // movsx r64, byte
    void lfence() { raw({0x0F, 0xAE, 0xE8}); }
    void vzeroupper() { raw({0xC5, 0xF8, 0x77}); }
    void movq_load(int x, const M& m) {                               // movq xmm x, [m]
        u8(0xF3);
        rm(false, {0x0F, 0x7E}, x, m);
    }
    void movq_store(const M& m, int x) {                              // movq [m], xmm x
        u8(0x66);
        rm(false, {0x0F, 0xD6}, x, m);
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
    struct Rel {
        size_t at;
        Label to;
        int64_t add;
    };
    std::vector<Rel> rel_;

    void u8(uint64_t x) { b.push_back(uint8_t(x & 0xFFu)); }
    void u32(uint32_t x) {
        for (unsigned i = 0; i < 4; ++i) u8(x >> (8 * i));
    }
    void put32(size_t at, uint32_t x) {
        for (unsigned i = 0; i < 4; ++i) b[at + i] = uint8_t((x >> (8 * i)) & 0xFFu);
    }
    void raw(std::initializer_list<uint8_t> s) { b.insert(b.end(), s.begin(), s.end()); }
    void rel(Label l, int64_t add = 0) {
        rel_.push_back({b.size(), l, add});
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
    void shift(int ext, Reg r, uint8_t n, bool wide = true) {
        rex(wide, 0, 0, r);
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

#ifndef JOT_GENESIS_ONLY
// Phase 4.7A: puts back the terminal mode cap.tty_mode(1) saved. rbx = &data block, rsp has shadow space; rax = 1 restored, 0
// nothing was saved, -1 refused. Clobbers r12 and the volatile registers.
inline void emit_tty_restore(Asm& a, Os os, uint32_t ext_at) {
    const auto ex = [&](size_t field) { return M{rbx, int32_t(ext_at + field)}; };
    const Asm::Label done = a.label(), bad = a.label(), ok = a.label();
    a.load(rax, ex(offsetof(ExtState, tty_saved)));
    a.test(rax, rax);
    a.jcc(CC::E, done);
    a.store_imm(ex(offsetof(ExtState, tty_saved)), 0);
    if (os == Os::Windows) {
        const Asm::Label no_out = a.label();
        a.load(rcx, ex(offsetof(ExtState, tty_in)));
        a.load(rdx, ex(offsetof(ExtState, tty_in) + 8));
        a.call_mem(ex(offsetof(ExtState, sys) + 8 * kSysSetConsoleMode));
        a.mov32(r12, rax);
        a.load(rcx, ex(offsetof(ExtState, tty_out)));
        a.test(rcx, rcx);
        a.jcc(CC::E, no_out);
        a.load(rdx, ex(offsetof(ExtState, tty_out) + 8));
        a.call_mem(ex(offsetof(ExtState, sys) + 8 * kSysSetConsoleMode));
        a.test32(rax, rax);
        a.jcc(CC::E, bad);
        a.bind(no_out);
        a.test32(r12, r12);
        a.jcc(CC::NE, ok);
    } else {
        a.imm(rax, 16);               // ioctl(0, TCSETS, &saved)
        a.imm(rdi, 0);
        a.imm(rsi, 0x5402);
        a.lea(rdx, ex(offsetof(ExtState, tty_termios)));
        a.syscall();
        a.test(rax, rax);
        a.jcc(CC::E, ok);
    }
    a.bind(bad);
    a.imm(rax, UINT64_MAX);
    a.jmp(done);
    a.bind(ok);
    a.imm(rax, 1);
    a.bind(done);
}
#endif

// bounds(rdi = ptr, rsi = len, edx = writable) -> eax = 1 if [ptr, ptr + len) lies inside one region, or (Phase 4.6R)
// inside the verified stack window of a unit that uses local.buf, or (Phase 4.7B, edx == 0 only) inside the unit's immutable
// @const tables; uses rcx r8..r10. Called at the dispatcher's own rsp only.
// (Its two users push the 8 non-volatile general registers and then subtract `frame` from rsp.)
inline void emit_bounds(Asm& a, const ExeConfig& cfg, Asm::Label bounds, int32_t frame) {
    const bool pool = cfg.const_pool_bytes != 0 || cfg.ro_pool_bytes != 0;
    const Asm::Label good = a.label(), bad = a.label(), next = a.label(), stack = a.label(), regions_done = pool ? a.label() : stack;
    a.bind(bounds);
    a.test(rsi, rsi);
    a.jcc(CC::E, good);
    a.mov(r8, rdi);
    a.alu(Alu::Add, r8, rsi);
    a.jcc(CC::B, bad);                 // ptr + len wraps
    a.imm(rcx, 0);
    const Asm::Label loop = a.here();
    a.alu(Alu::Cmp, rcx, st(offsetof(CapRuntimeState, region_count)));
    a.jcc(CC::AE, regions_done);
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
    if (pool) {
        a.bind(regions_done);
        a.test32(rdx, rdx);
        a.jcc(CC::NE, stack);          // the tables are never writable
        a.lea(r9, Sym::Ro, cfg.ro_const_pool);
        a.alu(Alu::Cmp, rdi, r9);
        a.jcc(CC::B, stack);
        if (cfg.ro_pool_bytes != 0) {
            a.lea(r10, Sym::Ro, cfg.ro_pool_bytes);
            a.alu(Alu::Add, r9, M{r10, 0});
        } else {
            a.lea(r9, M{r9, int32_t(cfg.const_pool_bytes)});
        }
        a.alu(Alu::Cmp, r8, r9);
        a.jcc(CC::BE, good);
    }
    // [max(rsp of the function that called the gate, stack_min), stack_hi): nothing of the gate, the dispatcher or _start.
    // That rsp is above: this return address, the frame, the 8 saved registers, the dispatcher's return address, the
    // gate's 40 bytes and the gate's return address.
    a.bind(stack);
    a.lea(rax, M{rsp, 8 + frame + 8 * 8 + 8 + 40 + 8});
    a.alu(Alu::Cmp, rdi, rax);
    a.jcc(CC::B, bad);
    a.alu(Alu::Cmp, rdi, st(offsetof(CapRuntimeState, stack_min)));
    a.jcc(CC::B, bad);
    a.alu(Alu::Cmp, r8, st(offsetof(CapRuntimeState, stack_hi)));
    a.jcc(CC::A, bad);                 // always taken while the window is [0, 0): r8 > 0
    a.bind(good);
    a.imm(rax, 1);
    a.ret();
    a.bind(bad);
    a.imm(rax, 0);
    a.ret();
}

// =====================================================================================================================
// __jot_cap_dispatch
// =====================================================================================================================
// Frame (both systems): 8 pushes + sub rsp, 72 => rsp % 16 == 0 at every call:
//   [rsp + 0, 32) callee shadow space   [rsp + 32, 56) stack arguments 5..7   [rsp + 56, 72) two local qwords
// Registers: rbx = &data block, ebp = op id, then the OS handle / fd, r12..r15 = cap_args[0..3] (each read once).
inline void emit_dispatch(Asm& a, Os os, const ExeConfig& cfg, [[maybe_unused]] Asm::Label body_label = kNoLabel) {
    static constexpr Reg kSaved[8] = {rbx, rbp, rsi, rdi, r12, r13, r14, r15};
    const bool ext = cfg.ext_ops != 0;
    const Layout L = exe_layout(os, cfg);
    const LayoutScope scope(L);
    // Phase 4.4A: the extended frame adds cap_args[4..5] (kX0, kX1) and six local qwords
    const int32_t kFrame = ext ? 136 : 72;
    constexpr int32_t kLocal0 = 56, kLocal1 = 64, kX0 = 72, kX1 = 80;
#ifndef JOT_GENESIS_ONLY
    constexpr int32_t kL2 = 88, kL3 = 96, kL4 = 104, kL5 = 112, kL6 = 120;
#endif
    const bool win = os == Os::Windows;
    const uint64_t ops = allowed_ops(cfg.granted_caps);
    const auto granted = [&](uint32_t op) { return ((ops >> permission_op(op)) & 1u) != 0; };
    const Asm::Label fail = a.label(), leave = a.label(), bounds = a.label(), take_path = a.label();
    // Phase 4.6B: shared by the path operations; emitted when used
    const ExePolicy& policy = cfg.policy;
    bool sandbox = !policy.sandbox_root.empty();  // Phase 4.8.5B (cfg.dynamic_policy): set while per_sandbox emits the confined form
    const Asm::Label check_name = a.label(), check_file = a.label(), walk_parent = a.label(), nt_open = a.label();
    bool need_name = false, need_file = false, need_walk = false, need_nt = false;
    [[maybe_unused]] const auto nt = [&](size_t field) { return M{rbx, int32_t(L.nt_at + field)}; };
    // Phase 4.8.5B (cfg.dynamic_policy): a jump to the returned label, to be bound behind the code that enforces restriction `bit`,
    // taken when the ExePolicyBlock does not set it (the flags are dead wherever it is used). Otherwise the label is never used.
    const auto unless_policy = [&](uint32_t bit) {
        const Asm::Label skip = a.label();
        if (cfg.dynamic_policy) {
            a.test8(Sym::Ro, cfg.ro_policy + uint32_t(offsetof(ExePolicyBlock, flags)), uint8_t(bit));
            a.jcc(CC::E, skip);
        }
        return skip;
    };
    // Phase 4.8.5B (cfg.dynamic_policy): a path operation is emitted twice, confined (sandbox set) and not; its entry `slot` tests
    // flag 1 of the block. `body` binds `slot` and ends in a jump, so neither form runs into the next. Otherwise it is emitted once.
    const auto per_sandbox = [&](Asm::Label& slot, const auto& body) {
        if (!cfg.dynamic_policy) {
            body();
            return;
        }
        const Asm::Label entry = slot;
        a.bind(entry);
        const Asm::Label plain = unless_policy(1);
        sandbox = true;
        slot = a.label();
        body();
        sandbox = false;
        slot = plain;
        body();
        slot = entry;
    };

    for (Reg r : kSaved) a.push(r);
    a.alu(Alu::Sub, rsp, kFrame);
    a.lea(rbx, Sym::Data, kCtxAt);
    a.mov32(rbp, rcx);
    // Phase 4.7C (extended images only, the basic dispatcher is unchanged): the kind a failure is reported as, staged by each
    // check before it runs; `fail_as(kind)` is a `fail` that reports `kind` whatever was staged.
    const auto xs = [&](size_t field) { return M{rbx, int32_t(L.ext_at + field)}; };
    const auto stage = [&](uint32_t kind) {
        if (ext) a.store_imm(xs(offsetof(ExtState, err_kind)), int32_t(kind));
    };
    std::array<Asm::Label, kCapErrKindCount> fail_k{};
    std::array<bool, kCapErrKindCount> fail_used{};
    const auto fail_as = [&](uint32_t kind) {
        if (!ext) return fail;
        if (!fail_used[kind]) fail_k[kind] = a.label();
        fail_used[kind] = true;
        return fail_k[kind];
    };
    // Phase 4.7.5: a receive or key read that timed out (kNetTimeout) leaves through leave_timeout, the only success that records
    // Timeout; every other success records 0
    const Asm::Label leave_keep = a.label(), leave_timeout = a.label();
    // Phase 4.7.5 (Windows --sandbox): eax = a failed NTSTATUS. Its Win32 code goes to TEB::LastErrorValue, where the Win32 call
    // would have left it (unknown statuses: 0), and a link met under OBJ_DONT_REPARSE is staged SandboxDenied (clobbers rax, rcx,
    // rdx, r8)
    [[maybe_unused]] const auto nt_error = [&] {
        a.mov32(rax, rax);
        a.imm(r8, 0);
        for (const auto& [status, code] : {std::pair<uint32_t, uint32_t>{0xC0000034u, 2}, {0xC000000Fu, 2}, {0xC000003Au, 3},
                                           {0xC0000022u, 5}, {0xC00000BAu, 5}, {0xC0000035u, 80}}) {
            a.imm(rcx, status);  // OBJECT_NAME_NOT_FOUND, NO_SUCH_FILE, OBJECT_PATH_NOT_FOUND, ACCESS_DENIED, FILE_IS_A_DIRECTORY,
            a.alu(Alu::Cmp, rax, rcx);  // OBJECT_NAME_COLLISION
            a.imm(rdx, code);    // (mov r32, imm32: the flags stay)
            a.cmov(CC::E, r8, rdx);
        }
        a.store_teb_last_error(r8);
        for (const uint32_t link : {0xC000050Bu, 0x80000603u}) {  // REPARSE_POINT_ENCOUNTERED, STOPPED_ON_SYMLINK
            const Asm::Label other = a.label();
            a.imm(rcx, link);
            a.alu(Alu::Cmp, rax, rcx);
            a.jcc(CC::NE, other);
            stage(kErrSandboxDenied);
            a.bind(other);
        }
    };
    stage(kErrBadContext);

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
    stage(kErrPermissionDenied);

    // 2. op_id in 1..8 (extended: 1..53) and granted: bit permission_op(op_id) of ExeConst::allowed_ops (an extended operation
    //    tests its own bit, allowed_ext_ops: the Stage 1 dispatcher has a handler for every operation)
    const Asm::Label perm_bit = a.label();
    a.lea(rax, M{rbp, -int32_t(kCapOpMin)});
    a.alu(Alu::Cmp, rax, int32_t((ext ? kCapOpHostedLast : kCapOpMax) - kCapOpMin));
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

    // 3. operation quota. Phase 4.7 review: cap.last_error() (extended images) is neither refused by nor charged to max_io_ops,
    //    so a unit that ran into the quota can still read QuotaExceeded
    stage(kErrQuotaExceeded);
    const Asm::Label quota_done = a.label();
    const bool exempt = ext && ((cfg.ext_ops >> kOpLastError) & 1u) != 0;
    if (exempt) {
        a.alu(Alu::Cmp, rbp, int32_t(kOpLastError));
        a.jcc(CC::E, quota_done);
    }
    a.load(rax, st(offsetof(CapRuntimeState, io_ops)));
    a.alu(Alu::Cmp, rax, M{r11, int32_t(offsetof(ExeConst, max_io_ops))});
    a.jcc(CC::AE, fail);
    a.inc(rax);
    a.store(st(offsetof(CapRuntimeState, io_ops)), rax);
    if (ext && win && !cfg.legacy_stage1_v04) a.clear_teb_last_error();
    if (exempt) a.bind(quota_done);
    stage(kErrIoError);  // from here on a failure is the operation's own: the OS error decides its kind, unless a check says otherwise
    if (ext && win && cfg.legacy_stage1_v04) a.clear_teb_last_error();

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
    std::array<Asm::Label, kCapOpHostedLast + 1> xh{};
    if (ext) {
        for (int k = 0; k < 2; ++k) {  // cap_args[4..5]
            a.load(rax, M{rbx, int32_t(abi::cap_arg_offset(size_t(abi::kCapArgsCore + k)))});
            a.store(M{rsp, k ? kX1 : kX0}, rax);
        }
        for (uint32_t op = kCapOpExtMin; op <= kCapOpHostedLast; ++op) {
            if (((cfg.ext_ops >> op) & 1u) == 0) continue;
            xh[op] = a.label();
            a.alu(Alu::Cmp, rbp, int32_t(op));
            a.jcc(CC::E, xh[op]);
        }
        for (const auto& [at, base] : kSliceOps) {  // Phase 4.7A: it continues in the handler of its base operation, used or not
            if (base >= kCapOpExtMin && ((cfg.ext_ops >> at) & 1u) != 0 && ((cfg.ext_ops >> base) & 1u) == 0) xh[base] = a.label();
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
        a.jcc(CC::E, fail_as(kErrBufferBounds));
    };
    const auto check_bytes = [&](Reg len) {  // io_bytes + len <= max_io_bytes, without wrap
        a.load(rax, st(offsetof(CapRuntimeState, io_bytes)));
        a.alu(Alu::Add, rax, len);
        a.jcc(CC::B, fail_as(kErrQuotaExceeded));
        a.lea(r11, Sym::Ro, cfg.ro_const);
        a.alu(Alu::Cmp, rax, M{r11, int32_t(offsetof(ExeConst, max_io_bytes))});
        a.jcc(CC::A, fail_as(kErrQuotaExceeded));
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
    // path_buf = the file system path (r12, r13), a legal name; with --sandbox on Linux also rbp = its open parent directory
    // and r12 = its last component there (drop_parent releases rbp). Phase 4.7 review: a reserved device name is refused on every
    // OS (check_name), as the host's SandboxFs does, so a Linux image cannot create or rename onto NUL, COM1, ...
    const auto fs_path = [&] {
        a.call(take_path);
        need_name = true;
        a.call(check_name);
        if (!win && sandbox) {
            need_walk = true;
            a.call(walk_parent);
        }
    };
    // Linux: rdi, rsi = the (directory, name) arguments of an *at system call for the path fs_path accepted
    const auto at_path = [&] {
        if (sandbox) {
            a.mov(rdi, rbp);
            a.mov(rsi, r12);
        } else {
            a.imm(rdi, uint64_t(int64_t(-100)));            // AT_FDCWD
            a.lea(rsi, st(offsetof(CapRuntimeState, path_buf)));
        }
    };
    const auto drop_parent = [&] {  // Linux --sandbox: close the parent directory; keeps rax (clobbers r8)
        if (!sandbox) return;
        a.mov(r8, rax);
        a.imm(rax, 3);
        a.mov(rdi, rbp);
        a.syscall();
        a.mov(rax, r8);
    };
    constexpr uint32_t kNoFollow = 0x20000;                 // O_NOFOLLOW
    // Windows --sandbox: rax = NtCreateFile(path_buf below the root), 0 on failure
    const auto nt_file = [&](uint32_t access, uint32_t share, uint32_t disposition, uint32_t options) {
        need_nt = true;
        a.imm(rcx, access);
        a.imm(rdx, share);
        a.imm(r8, disposition);
        a.imm(r9, options);
        a.call(nt_open);
    };
    const auto regular_file = [&] {  // rbp must be a regular file on a disk; otherwise it is closed and the call fails
        need_file = true;
        a.call(check_file);
    };
    const Asm::Label win_k32_fn = a.label(), win_u8_to_w = a.label(), win_w_to_u8 = a.label();
    (void)win_k32_fn; (void)win_u8_to_w; (void)win_w_to_u8;
    const bool win_utf8 = win && ext && !cfg.legacy_stage1_v04;
    // rbp = open(path_buf); fails out on error
    const auto open_path = [&](bool write, uint32_t mode = 0644) {
        if (win && sandbox) {
            // SYNCHRONIZE | GENERIC_*; FILE_OVERWRITE_IF | FILE_OPEN; FILE_SYNCHRONOUS_IO_NONALERT | FILE_NON_DIRECTORY_FILE
            nt_file(write ? 0x40100000u : 0x80100000u, write ? 1 : 3, write ? 5 : 1, 0x60);
            a.test(rax, rax);
            a.jcc(CC::E, fail);
        } else if (win_utf8) {
            const Asm::Label s_cfw = a.label(), do_cfw = a.label();
            a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
            a.lea(rdx, xs(offsetof(ExtState, dents)));
            a.imm(r8, 8192);
            a.call(win_u8_to_w);
            a.test32(rax, rax);
            a.jcc(CC::E, fail);
            a.lea(rcx, s_cfw);
            a.call(win_k32_fn);
            a.test(rax, rax);
            a.jcc(CC::E, fail);
            a.jmp(do_cfw);
            a.bind(s_cfw);
            a.bytes(std::string_view("CreateFileW\0", 12));
            a.bind(do_cfw);
            a.lea(rcx, xs(offsetof(ExtState, dents)));
            a.imm(rdx, write ? 0x40000000u : 0x80000000u);  // GENERIC_WRITE | GENERIC_READ
            a.imm(r8, write ? 1 : 3);                       // FILE_SHARE_READ | (READ | WRITE)
            a.imm(r9, 0);
            a.store_imm(M{rsp, 32}, write ? 2 : 3);         // CREATE_ALWAYS | OPEN_EXISTING
            a.store_imm(M{rsp, 40}, 0x80);                  // FILE_ATTRIBUTE_NORMAL
            a.store_imm(M{rsp, 48}, 0);
            a.call_reg(rax);
            a.alu(Alu::Cmp, rax, -1);                       // INVALID_HANDLE_VALUE
            a.jcc(CC::E, fail);
        } else if (win) {
            a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
            a.imm(rdx, write ? 0x40000000u : 0x80000000u);  // GENERIC_WRITE | GENERIC_READ
            a.imm(r8, write ? 1 : 3);                       // FILE_SHARE_READ | (READ | WRITE)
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
            at_path();
            // O_WRONLY | O_CREAT | O_TRUNC, or O_RDONLY; O_CLOEXEC | O_NOCTTY, and O_NONBLOCK: a FIFO must not wait for its peer
            a.imm(rdx, (write ? 0x241u : 0u) | 0x80900u | (sandbox ? kNoFollow : 0u));
            a.imm(r10, write ? mode : 0);
            a.syscall();
            a.alu(Alu::Cmp, rax, -4);
            a.jcc(CC::E, again);
            drop_parent();
            a.test(rax, rax);
            a.jcc(CC::S, fail);
        }
        a.mov(rbp, rax);
        regular_file();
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
    if (granted(kOpFsRead)) per_sandbox(handler[kOpFsRead], [&] {  // (path, path_len, out, out_cap) -> bytes read
        const Asm::Label io_error = a.label();
        a.bind(handler[kOpFsRead]);
        check_buffer(r12, r13, false);
        check_buffer(r14, r15, true);
        check_bytes(r15);
        fs_path();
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
    });
    // (path, path_len, data, data_len) -> data_len; cap.fs_write_exec also gives the file mode 0755 (Linux)
    for (const uint32_t op : {uint32_t(kOpFsWrite), uint32_t(kOpFsWriteExec)}) {
        if (!granted(op)) continue;
        per_sandbox(handler[op], [&] {
            const bool exec = op == kOpFsWriteExec;
            const Asm::Label io_error = a.label();
            a.bind(handler[op]);
            check_buffer(r12, r13, false);
            check_buffer(r14, r15, false);
            check_bytes(r15);
            fs_path();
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
        });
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
        a.jcc(CC::AE, fail_as(kErrInvalidArg));  // Phase 4.7.5: the host's cap.args_index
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

#ifndef JOT_GENESIS_ONLY
    // ---- Phase 4.4A handlers (ops 9..53): emitted only for the operations the unit uses ---------------------------------
    if (ext) {
        const auto ex = [&](size_t field, int index = -1, int scale = 8) { return M{rbx, int32_t(L.ext_at + field), index, scale}; };
        const auto has = [&](uint32_t op) {  // the unit uses the operation, or the *_at form that continues in its handler
            uint64_t uses = uint64_t(1) << op;
            for (const auto& [at, base] : kSliceOps) uses |= base == op ? uint64_t(1) << at : 0;
            return (cfg.ext_ops & uses) != 0;
        };
        const auto sys = [&](uint32_t nr) {
            a.imm(rax, nr);
            a.syscall();
        };
        const auto ws2 = [&](uint32_t k) { a.call_mem(ex(offsetof(ExtState, ws2) + 8 * k)); };
        // rdi = &table[h - 1] for a slot number 1..64, else fail (clobbers rax)
        const auto slot_of = [&](Reg h, size_t table, uint8_t shift) {
            if (h == rax) a.lea(rax, M{rax, -1});
            else a.lea(rax, M{h, -1});
            a.alu(Alu::Cmp, rax, int32_t(kExtSlots - 1));
            a.jcc(CC::A, fail_as(kErrBadHandle));
            a.shl(rax, shift);
            a.lea(rdi, ex(table, rax, 1));
        };
        // Phase 4.6B: rdi = the entry cap_handle(generation, slot) names, else fail; the entry counts its closes in the qword
        // or (`half`) dword at `closes` (clobbers rax, rcx)
        const auto tagged_slot = [&](Reg h, size_t table, uint8_t shift, int32_t closes, bool half) {
            a.mov32(rax, h);
            a.alu(Alu::And, rax, (1 << kCapHandleGenShift) - 1);
            slot_of(rax, table, shift);
            if (half) a.load32(rax, M{rdi, closes});
            else a.load(rax, M{rdi, closes});
            a.inc(rax);
            a.mov(rcx, h);
            a.shr(rcx, kCapHandleGenShift);
            a.alu(Alu::Cmp, rax, rcx);
            a.jcc(CC::NE, fail_as(kErrBadHandle));
        };
        // rax = the handle of slot rsi, whose entry is rdi
        const auto tagged_handle = [&](int32_t closes, bool half) {
            if (half) a.load32(rax, M{rdi, closes});
            else a.load(rax, M{rdi, closes});
            a.inc(rax);
            a.shl(rax, kCapHandleGenShift);
            a.alu(Alu::Or, rax, rsi);
        };
        // rax = r rounded up to whole pages
        const auto page_up = [&](Reg d, Reg r) {
            a.lea(d, M{r, 4095});
            a.alu(Alu::And, d, -4096);
        };
        // rdi = &first free entry (its qword or (`half`) dword `key` is zero), rsi = its slot (index + 1); `full` when none is free
        const auto free_slot = [&](size_t table, uint8_t shift, int32_t key, Asm::Label full, bool half = false) {
            const Asm::Label found = a.label();
            a.imm(rsi, 0);
            const Asm::Label loop = a.here();
            a.mov(rax, rsi);
            a.shl(rax, shift);
            a.lea(rdi, ex(table, rax, 1));
            if (half) a.load32(rax, M{rdi, key});
            else a.load(rax, M{rdi, key});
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
            tagged_slot(h, offsetof(ExtState, fds), 4, 12, true);
            a.load32(rax, M{rdi, 8});
            if (need) a.test_imm(rax, need);
            else a.test(rax, rax);
            a.jcc(CC::E, fail_as(kErrBadHandle));
            a.load(rbp, M{rdi, 0});
        };
        // arena entry {base, cur, max, closes}: rdi = entry
        const auto arena_of = [&](Reg h) {
            tagged_slot(h, offsetof(ExtState, arenas), 5, 24, false);
            a.load(rax, M{rdi, 0});
            a.test(rax, rax);
            a.jcc(CC::E, fail_as(kErrBadHandle));
        };
        // socket entry {OS socket, u32 kind 1 listen / 2 stream / 3 udp, u32 closes}: rdi = entry, rbp = OS socket. Phase 4.7.5:
        // a socket handle carries its slot's generation like a file or arena handle, so a closed one never names a later socket
        const auto sock_of = [&](Reg h, int32_t kind) {
            tagged_slot(h, offsetof(ExtState, socks), 4, 12, true);
            a.load32(rax, M{rdi, 8});
            if (kind) {
                a.alu(Alu::Cmp, rax, kind);
                a.jcc(CC::NE, fail_as(kErrBadHandle));
            } else {
                a.test(rax, rax);
                a.jcc(CC::E, fail_as(kErrBadHandle));
            }
            a.load(rbp, M{rdi, 0});
        };
        // ip < 2^32, port < 2^16 (and != 0 for a destination)
        const auto addr_check = [&](Reg ip, Reg port, bool dest) {
            a.mov(rax, ip);
            a.shr(rax, 32);
            a.jcc(CC::NE, fail_as(kErrSandboxDenied));
            a.alu(Alu::Cmp, port, 65535);
            a.jcc(CC::A, fail_as(kErrSandboxDenied));
            if (dest) {
                a.test(port, port);
                a.jcc(CC::E, fail_as(kErrSandboxDenied));
            }
            if (policy.net_loopback_only || cfg.dynamic_policy) {  // (Phase 4.8.5B: without flag 2, mask and prefix are 0)
                a.lea(r11, Sym::Ro, cfg.ro_policy);
                a.load32(rax, M{r11, int32_t(offsetof(ExePolicyBlock, net_mask))});
                a.alu(Alu::And, rax, ip);
                a.load32(rcx, M{r11, int32_t(offsetof(ExePolicyBlock, net_prefix))});
                a.alu(Alu::Cmp, rax, rcx);
                a.jcc(CC::NE, fail_as(kErrSandboxDenied));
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
        const Asm::Label ws2_ready = a.label(), strcmp_sub = a.label(), sock_close_fail = a.label(), set_nonblock = a.label(),
                         now_ms = a.label(), wait_ready = a.label(), retryable = a.label(), sock_full = a.label(),
                         wait_close_fail = a.label(), wait_fail = a.label();
        bool need_ws2 = false, need_strcmp = false, need_sock_close = false, need_wait = false, need_wait_fail = false;
        // rbp = a new non-blocking socket (fails out)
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
                a.imm(rsi, uint32_t(type) | 0x80800u);  // SOCK_CLOEXEC | SOCK_NONBLOCK
                a.imm(rdx, 0);
                sys(41);  // socket
                a.test(rax, rax);
                a.jcc(CC::S, fail);
            }
            a.mov(rbp, rax);
            if (win) a.call(set_nonblock);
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
            free_slot(offsetof(ExtState, socks), 4, 8, sock_full, true);  // Phase 4.7.5: the host's cap.handles_exhausted
            a.store(M{rdi, 0}, rbp);
            a.imm(rax, uint32_t(kind));
            a.store32(M{rdi, 8}, rax);
            tagged_handle(12, true);
            a.jmp(leave);
        };
        // Phase 4.6B: no socket call blocks; waiting happens in wait_ready until the operation's one deadline.
        // deadline = now + min(ms, 60000); wait_for(..) then gives rax = 1 ready, 2 ready in an error or hang-up state, 0 the deadline
        // passed, -1 failed.
        const auto set_deadline = [&](std::optional<Reg> ms) {
            need_wait = true;
            a.imm(rax, 60000);
            if (ms) {
                a.alu(Alu::Cmp, *ms, rax);
                a.cmov(CC::B, rax, *ms);
            }
            a.store(ex(offsetof(ExtState, deadline)), rax);
            a.call(now_ms);
            a.alu(Alu::Add, ex(offsetof(ExtState, deadline)), rax);
        };
        const auto wait_for = [&](bool write) {
            a.imm(rax, write ? 4 : 1);  // POLLOUT | POLLIN (Windows: the write | read set of select)
            a.call(wait_ready);
            a.test(rax, rax);
        };
        // Phase 4.7.5: rax = what wait_for gave, <= 0. A passed deadline (0) becomes ETIMEDOUT (Linux: rax = -110) or WSAETIMEDOUT
        // (Windows: the thread's last error), which `fail` reports as Timeout, as the host does
        const auto timed_out = [&] {
            const Asm::Label failed = a.label();
            a.test(rax, rax);
            a.jcc(CC::NE, failed);
            if (win) {
                a.imm(rcx, 10060);
                a.store_teb_last_error(rcx);
                a.imm(rax, uint64_t(-4096));
            } else {
                a.imm(rax, uint64_t(-110));
            }
            a.bind(failed);
        };
        // After a failed socket call (Linux: rax = -errno): `again` when it would have blocked or was interrupted, and, for
        // accept and datagrams (`transient`), when it reported something that is over already; falls through otherwise.
        const auto retry = [&](Asm::Label again, bool transient) {
            a.imm(rcx, transient ? 1 : 0);
            a.call(retryable);
            a.test32(rax, rax);
            a.jcc(CC::NE, again);
        };

        const auto no_wildcards = [&] {  // path_buf holds none of * ? < > " (clobbers rax, rcx)
            const Asm::Label loop = a.label(), plain = a.label();
            a.imm(rcx, 0);
            a.bind(loop);
            a.load8(rax, st(offsetof(CapRuntimeState, path_buf), rcx, 1));
            a.test32(rax, rax);
            a.jcc(CC::E, plain);
            for (const char ch : {'*', '?', '<', '>', '"'}) {
                a.alu(Alu::Cmp, rax, ch);
                a.jcc(CC::E, fail);
            }
            a.inc(rcx);
            a.jmp(loop);
            a.bind(plain);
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
            stage(kErrNotFound);  // Phase 4.7.5: every refusal of the name and a missing variable (the host's cap.env_missing)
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
            if (policy.env_allow || cfg.dynamic_policy) {  // path_buf must equal one of the names of the policy block
                const Asm::Label entry = a.label(), cmp = a.label(), skip = a.label(), allowed = unless_policy(4);
                if (cfg.dynamic_policy) {
                    a.lea(rsi, Sym::Ro, cfg.ro_policy);
                    a.load32(rax, M{rsi, int32_t(offsetof(ExePolicyBlock, env_at))});
                    a.alu(Alu::Add, rsi, rax);
                } else {
                    a.lea(rsi, Sym::Ro, policy_env_at(cfg));
                }
                a.bind(entry);
                a.cmp8(M{rsi, 0}, 0);
                a.jcc(CC::E, fail);
                a.imm(rcx, 0);
                a.bind(cmp);
                a.load8(rax, M{rsi, 0, rcx, 1});
                a.load8(rdx, st(offsetof(CapRuntimeState, path_buf), rcx, 1));
                a.alu(Alu::Cmp, rax, rdx);
                a.jcc(CC::NE, skip);
                a.test32(rax, rax);
                a.jcc(CC::E, allowed);
                a.inc(rcx);
                a.jmp(cmp);
                a.bind(skip);  // behind this name's NUL
                a.load8(rax, M{rsi, 0});
                a.inc(rsi);
                a.test32(rax, rax);
                a.jcc(CC::NE, skip);
                a.jmp(entry);
                a.bind(allowed);
            }
            if (win_utf8) {
                const Asm::Label s_gev = a.label(), do_gev = a.label(), nonzero = a.label(), env_done = a.label();
                a.clear_teb_last_error();
                a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                a.lea(rdx, ex(offsetof(ExtState, dents)));
                a.imm(r8, 4096);
                a.call(win_u8_to_w);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
                a.lea(rcx, s_gev);
                a.call(win_k32_fn);
                a.test(rax, rax);
                a.jcc(CC::E, fail);
                a.jmp(do_gev);
                a.bind(s_gev);
                a.bytes(std::string_view("GetEnvironmentVariableW\0", 24));
                a.bind(do_gev);
                a.lea(rcx, ex(offsetof(ExtState, dents)));
                a.lea(rdx, ex(offsetof(ExtState, dents) + 8192));
                a.imm(r8, 12288);
                a.call_reg(rax);
                a.mov32(rbp, rax);
                a.test(rbp, rbp);
                a.jcc(CC::NE, nonzero);
                a.load_teb_last_error(rax);
                a.alu(Alu::Cmp, rax, 203);  // ERROR_ENVVAR_NOT_FOUND
                a.jcc(CC::E, fail);
                a.jmp(env_done);
                a.bind(nonzero);
                a.alu(Alu::Cmp, rbp, 12288);
                a.jcc(CC::AE, fail_as(kErrIoError));
                a.lea(rcx, ex(offsetof(ExtState, dents) + 8192));
                a.mov(rdx, rbp);
                a.lea(r8, ex(offsetof(ExtState, names)));
                a.imm(r9, kExtNamesBytes);
                a.call(win_w_to_u8);
                a.mov32(rbp, rax);
                a.test(rbp, rbp);
                a.jcc(CC::E, fail_as(kErrIoError));
                a.bind(env_done);
                a.lea(rsi, ex(offsetof(ExtState, names)));
            } else if (win) {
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
                a.jcc(CC::AE, fail_as(kErrIoError));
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
            a.jcc(CC::A, fail_as(kErrBufferBounds));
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
        if (has(kOpFsOpen)) per_sandbox(xh[kOpFsOpen], [&] {  // (path, path_len, flags) -> fd 1..64
            const Asm::Label flags_ok = a.label();
            a.bind(xh[kOpFsOpen]);
            check_buffer(r12, r13, false);
            a.mov(rax, r14);
            a.alu(Alu::And, rax, cfg.legacy_stage1_v04 ? -32 : -64);  // v0.5.0 (P-2): bits 0..5 (bit 5 = 32 exclusive lock)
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
                a.test_imm(r14, cfg.legacy_stage1_v04 ? -2 : 30);
                a.jcc(CC::NE, fail);
                a.bind(can_write);
            }
            free_slot(offsetof(ExtState, fds), 4, 8, fail, true);
            a.store(M{rsp, kL2}, rdi);
            a.store(M{rsp, kL3}, rsi);
            fs_path();
            if (win) {
                // CreateFileW dispositions, or with --sandbox NtCreateFile's
                const uint32_t open_always = sandbox ? 3 : 4, create_always = sandbox ? 5 : 2, open_existing = sandbox ? 1 : 3,
                               truncate_existing = sandbox ? 4 : 5;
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
                a.imm(rax, open_always);
                a.test_imm(r14, 8);
                a.jcc(CC::E, dd);
                a.imm(rax, create_always);
                a.jmp(dd);
                a.bind(nocreate);
                a.imm(rax, open_existing);
                a.test_imm(r14, 8);
                a.jcc(CC::E, dd);
                a.imm(rax, truncate_existing);
                a.bind(dd);
                if (sandbox) {
                    need_nt = true;
                    a.alu(Alu::Or, rdx, 0x100000);           // SYNCHRONIZE
                    a.mov(rcx, rdx);
                    a.imm(rdx, 3);
                    if (!cfg.legacy_stage1_v04) {
                        a.imm(r11, 0);
                        a.test_imm(r14, 32);                 // exclusive lock: ShareAccess = 0
                        a.cmov(CC::NE, rdx, r11);
                    }
                    a.mov(r8, rax);
                    a.imm(r9, 0x60);
                    a.call(nt_open);
                    a.test(rax, rax);
                } else if (cfg.legacy_stage1_v04) {
                    a.store(M{rsp, 32}, rax);
                    a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                    a.imm(r8, 3);                            // FILE_SHARE_READ | FILE_SHARE_WRITE
                    a.imm(r9, 0);
                    a.store_imm(M{rsp, 40}, 0x80);
                    a.store_imm(M{rsp, 48}, 0);
                    a.call_iat(kCreateFileA);
                    a.alu(Alu::Cmp, rax, -1);
                } else {
                    // v0.5.0 (P-2): UTF-8 -> UTF-16LE via MultiByteToWideChar + CreateFileW (fallback CreateFileA)
                    const Asm::Label use_ansi = a.label(), cf_done = a.label(), s_k32 = a.label(), s_mb = a.label(), s_cfw = a.label();
                    a.mov(r12, rdx);                         // save dwDesiredAccess
                    a.mov(r13, rax);                         // save dwCreationDisposition
                    a.lea(rcx, s_k32);
                    a.call_iat(kLoadLibraryA);
                    a.test(rax, rax);
                    a.jcc(CC::E, use_ansi);
                    a.mov(r15, rax);                         // hKernel32
                    a.mov(rcx, r15);
                    a.lea(rdx, s_mb);
                    a.call_iat(kGetProcAddress);
                    a.test(rax, rax);
                    a.jcc(CC::E, use_ansi);
                    a.mov(rdi, rax);                         // pMultiByteToWideChar
                    a.mov(rcx, r15);
                    a.lea(rdx, s_cfw);
                    a.call_iat(kGetProcAddress);
                    a.test(rax, rax);
                    a.jcc(CC::E, use_ansi);
                    a.mov(rsi, rax);                         // pCreateFileW
                    // MultiByteToWideChar(CP_UTF8=65001, 0, path_buf, -1, ExtState::dents, 8192)
                    a.imm(rcx, 65001);
                    a.imm(rdx, 0);
                    a.lea(r8, st(offsetof(CapRuntimeState, path_buf)));
                    a.imm(r9, uint64_t(int64_t(-1)));
                    a.lea(rax, ex(offsetof(ExtState, dents)));
                    a.store(M{rsp, 32}, rax);
                    a.store_imm(M{rsp, 40}, 8192);
                    a.call_reg(rdi);
                    a.test32(rax, rax);
                    a.jcc(CC::E, use_ansi);
                    // CreateFileW(wpath, access=r12, share=(r14&32)?0:3, 0, disp=r13, 0x80, 0)
                    a.lea(rcx, ex(offsetof(ExtState, dents)));
                    a.mov(rdx, r12);
                    a.imm(r8, 3);
                    a.imm(r11, 0);
                    a.test_imm(r14, 32);
                    a.cmov(CC::NE, r8, r11);
                    a.imm(r9, 0);
                    a.store(M{rsp, 32}, r13);
                    a.store_imm(M{rsp, 40}, 0x80);
                    a.store_imm(M{rsp, 48}, 0);
                    a.call_reg(rsi);
                    a.jmp(cf_done);

                    a.bind(use_ansi);
                    a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                    a.mov(rdx, r12);
                    a.imm(r8, 3);
                    a.imm(r11, 0);
                    a.test_imm(r14, 32);
                    a.cmov(CC::NE, r8, r11);
                    a.imm(r9, 0);
                    a.store(M{rsp, 32}, r13);
                    a.store_imm(M{rsp, 40}, 0x80);
                    a.store_imm(M{rsp, 48}, 0);
                    a.call_iat(kCreateFileA);
                    a.jmp(cf_done);

                    a.bind(s_k32);
                    a.bytes(std::string_view("kernel32.dll\0", 13));
                    a.bind(s_mb);
                    a.bytes(std::string_view("MultiByteToWideChar\0", 20));
                    a.bind(s_cfw);
                    a.bytes(std::string_view("CreateFileW\0", 12));

                    a.bind(cf_done);
                    a.alu(Alu::Cmp, rax, -1);
                }
                a.jcc(CC::E, fail);
            } else {
                a.mov32(rax, r14);
                a.alu(Alu::And, rax, 3);
                a.lea(rdx, M{rax, -1});                      // O_RDONLY 0 | O_WRONLY 1 | O_RDWR 2
                a.alu(Alu::Or, rdx, int32_t(0x80900u | (sandbox ? kNoFollow : 0u)));  // O_CLOEXEC | O_NONBLOCK | O_NOCTTY
                for (const auto& [bit, flag] : {std::pair{4, 0x40}, std::pair{8, 0x200}, std::pair{16, 0x400}}) {
                    const Asm::Label skip = a.label();
                    a.test_imm(r14, bit);
                    a.jcc(CC::E, skip);
                    a.alu(Alu::Or, rdx, flag);               // O_CREAT | O_TRUNC | O_APPEND
                    a.bind(skip);
                }
                a.store(M{rsp, kL4}, rdx);
                const Asm::Label again = a.here();
                at_path();
                a.load(rdx, M{rsp, kL4});
                a.imm(r10, 0644);
                sys(257);  // openat
                a.alu(Alu::Cmp, rax, -4);
                a.jcc(CC::E, again);
                drop_parent();
                a.test(rax, rax);
                a.jcc(CC::S, fail);
                if (!cfg.legacy_stage1_v04) {
                    // v0.5.0 (P-2): exclusive non-blocking advisory lock when bit 32 is set
                    const Asm::Label no_lock = a.label();
                    a.test_imm(r14, 32);
                    a.jcc(CC::E, no_lock);
                    a.mov(rbp, rax);
                    a.mov(rdi, rbp);
                    a.imm(rsi, 6);  // LOCK_EX | LOCK_NB
                    sys(73);        // flock
                    a.test(rax, rax);
                    const Asm::Label lock_ok = a.label();
                    a.jcc(CC::NS, lock_ok);
                    a.mov(rdi, rbp);
                    sys(3);         // close
                    a.jmp(fail);
                    a.bind(lock_ok);
                    a.mov(rax, rbp);
                    a.bind(no_lock);
                }
            }
            a.mov(rbp, rax);
            regular_file();
            a.load(rdi, M{rsp, kL2});
            a.load(rsi, M{rsp, kL3});
            a.store(M{rdi, 0}, rbp);
            a.store32(M{rdi, 8}, r14);
            tagged_handle(12, true);
            a.jmp(leave);
        });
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
            a.load32(rax, M{rdi, 12});
            a.inc(rax);
            a.shl(rax, 32);
            a.store(M{rdi, 8}, rax);  // no flags: free; the next handle is one generation on
            a.imm(rax, 0);
            a.jmp(leave);
        }
        if (has(kOpFsStat)) per_sandbox(xh[kOpFsStat], [&] {  // (path, path_len, meta u64[4]) -> 0; meta = [size, kind 0 / 1 / 2, mtime_ns, mode]
            a.bind(xh[kOpFsStat]);
            check_buffer(r12, r13, false);
            a.imm(r15, 32);
            check_buffer(r14, r15, true);
            fs_path();
            const Asm::Label mz = a.label(), ms = a.label(), sz = a.label();
            if (win) {
                if (sandbox) {
                    nt_file(0x100080, 7, 1, 0x20);  // SYNCHRONIZE | FILE_READ_ATTRIBUTES, FILE_OPEN
                    a.test(rax, rax);
                    a.jcc(CC::E, fail);
                    a.mov(rbp, rax);
                    a.mov(rcx, rbp);
                    a.lea(rdx, nt(offsetof(NtState, iosb)));
                    a.lea(r8, nt(offsetof(NtState, info)));
                    a.imm(r9, 56);
                    a.store_imm(M{rsp, 32}, 34);  // FileNetworkOpenInformation
                    a.call_mem(nt(offsetof(NtState, fn) + 8 * kNtQueryInformationFile));
                    a.mov32(r15, rax);
                    close_handle(false);
                    a.test32(r15, r15);
                    a.jcc(CC::S, fail);
                    // as the WIN32_FILE_ATTRIBUTE_DATA read below
                    a.load32(rax, nt(offsetof(NtState, info) + 48));
                    a.store32(ex(offsetof(ExtState, stat)), rax);
                    a.load(rax, nt(offsetof(NtState, info) + 16));
                    a.store(ex(offsetof(ExtState, stat) + 20), rax);
                    a.load(rax, nt(offsetof(NtState, info) + 40));
                    a.store32(ex(offsetof(ExtState, stat) + 32), rax);
                    a.shr(rax, 32);
                    a.store32(ex(offsetof(ExtState, stat) + 28), rax);
                } else if (win_utf8) {
                    const Asm::Label s_gfa = a.label(), do_gfa = a.label();
                    a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                    a.lea(rdx, ex(offsetof(ExtState, dents)));
                    a.imm(r8, 8192);
                    a.call(win_u8_to_w);
                    a.test32(rax, rax);
                    a.jcc(CC::E, fail);
                    a.lea(rcx, s_gfa);
                    a.call(win_k32_fn);
                    a.test(rax, rax);
                    a.jcc(CC::E, fail);
                    a.jmp(do_gfa);
                    a.bind(s_gfa);
                    a.bytes(std::string_view("GetFileAttributesExW\0", 21));
                    a.bind(do_gfa);
                    a.lea(rcx, ex(offsetof(ExtState, dents)));
                    a.imm(rdx, 0);  // GetFileExInfoStandard
                    a.lea(r8, ex(offsetof(ExtState, stat)));
                    a.call_reg(rax);
                    a.test32(rax, rax);
                    a.jcc(CC::E, fail);
                } else {
                    a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                    a.imm(rdx, 0);  // GetFileExInfoStandard
                    a.lea(r8, ex(offsetof(ExtState, stat)));
                    a.call_iat(kGetFileAttributesExA);
                    a.test32(rax, rax);
                    a.jcc(CC::E, fail);
                }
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
                at_path();
                a.lea(rdx, ex(offsetof(ExtState, stat)));
                a.imm(r10, sandbox ? 0x100 : 0);  // AT_SYMLINK_NOFOLLOW
                sys(262);  // newfstatat
                drop_parent();
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
                a.load32(rcx, ex(offsetof(ExtState, stat) + 24));  // st_mode
                if (sandbox) {
                    a.mov(rax, rcx);
                    a.alu(Alu::And, rax, 0xF000);
                    a.alu(Alu::Cmp, rax, 0xA000);  // S_IFLNK
                    a.jcc(CC::E, fail);
                }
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
        });
        if (has(kOpFsMkdir)) per_sandbox(xh[kOpFsMkdir], [&] {  // (path, path_len) -> 0
            a.bind(xh[kOpFsMkdir]);
            check_buffer(r12, r13, false);
            fs_path();
            if (win && sandbox) {
                nt_file(0x100001, 3, 2, 0x21);  // FILE_CREATE, FILE_DIRECTORY_FILE
                a.test(rax, rax);
                a.jcc(CC::E, fail);
                a.mov(rbp, rax);
                close_handle(false);
            } else if (win_utf8) {
                const Asm::Label s_cdw = a.label(), do_cdw = a.label();
                a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                a.lea(rdx, ex(offsetof(ExtState, dents)));
                a.imm(r8, 8192);
                a.call(win_u8_to_w);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
                a.lea(rcx, s_cdw);
                a.call(win_k32_fn);
                a.test(rax, rax);
                a.jcc(CC::E, fail);
                a.jmp(do_cdw);
                a.bind(s_cdw);
                a.bytes(std::string_view("CreateDirectoryW\0", 17));
                a.bind(do_cdw);
                a.lea(rcx, ex(offsetof(ExtState, dents)));
                a.imm(rdx, 0);
                a.call_reg(rax);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
            } else if (win) {
                a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                a.imm(rdx, 0);
                a.call_iat(kCreateDirectoryA);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
            } else {
                at_path();
                a.imm(rdx, 0755);
                sys(258);  // mkdirat
                drop_parent();
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
            }
            a.imm(rax, 0);
            a.jmp(leave);
        });
        if (has(kOpFsRemove)) per_sandbox(xh[kOpFsRemove], [&] {  // (path, path_len) -> 0: a file or an empty directory
            const Asm::Label ok = a.label();
            a.bind(xh[kOpFsRemove]);
            check_buffer(r12, r13, false);
            fs_path();
            if (win && sandbox) {
                nt_file(0x110080, 7, 1, 0x20);  // DELETE | SYNCHRONIZE | FILE_READ_ATTRIBUTES, FILE_OPEN
                a.test(rax, rax);
                a.jcc(CC::E, fail);
                a.mov(rbp, rax);
                a.store_imm(nt(offsetof(NtState, tmp)), 1);
                a.mov(rcx, rbp);
                a.lea(rdx, nt(offsetof(NtState, iosb)));
                a.lea(r8, nt(offsetof(NtState, tmp)));
                a.imm(r9, 1);
                a.store_imm(M{rsp, 32}, 13);  // FileDispositionInformation: refused for a directory that is not empty
                a.call_mem(nt(offsetof(NtState, fn) + 8 * kNtSetInformationFile));
                a.mov32(r15, rax);
                close_handle(false);
                a.test32(r15, r15);
                a.jcc(CC::S, fail);
            } else if (win_utf8) {
                const Asm::Label s_dfw = a.label(), s_rdw = a.label(), do_rm = a.label();
                a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                a.lea(rdx, ex(offsetof(ExtState, dents)));
                a.imm(r8, 8192);
                a.call(win_u8_to_w);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
                a.jmp(do_rm);
                a.bind(s_dfw);
                a.bytes(std::string_view("DeleteFileW\0", 12));
                a.bind(s_rdw);
                a.bytes(std::string_view("RemoveDirectoryW\0", 17));
                a.bind(do_rm);
                a.lea(rcx, s_dfw);
                a.call(win_k32_fn);
                a.test(rax, rax);
                a.jcc(CC::E, fail);
                a.lea(rcx, ex(offsetof(ExtState, dents)));
                a.call_reg(rax);
                a.test32(rax, rax);
                a.jcc(CC::NE, ok);
                a.lea(rcx, s_rdw);
                a.call(win_k32_fn);
                a.test(rax, rax);
                a.jcc(CC::E, fail);
                a.lea(rcx, ex(offsetof(ExtState, dents)));
                a.call_reg(rax);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
            } else if (win) {
                a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                a.call_iat(kDeleteFileA);
                a.test32(rax, rax);
                a.jcc(CC::NE, ok);
                a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                a.call_iat(kRemoveDirectoryA);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
            } else {
                const Asm::Label removed = a.label();
                for (const uint32_t flag : {0u, 0x200u}) {  // unlink, then AT_REMOVEDIR; neither follows a link
                    at_path();
                    a.imm(rdx, flag);
                    sys(263);  // unlinkat
                    a.test(rax, rax);
                    a.jcc(CC::E, removed);
                }
                a.bind(removed);
                drop_parent();
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
            }
            a.bind(ok);
            a.imm(rax, 0);
            a.jmp(leave);
        });
        if (has(kOpFsReaddir)) per_sandbox(xh[kOpFsReaddir], [&] {  // (path, path_len, out, out_cap) -> bytes: every name + '\n', byte-wise sorted, no . / ..
            need_strcmp = true;
            const Asm::Label collected = a.label(), overflow = a.label();
            a.bind(xh[kOpFsReaddir]);
            check_buffer(r12, r13, false);
            check_buffer(r14, r15, true);
            fs_path();
            if (win) no_wildcards();  // FindFirstFileA would expand them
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
            if (win && sandbox) {
                const Asm::Label outer = a.label(), rec = a.label(), next = a.label(), done = a.label();
                nt_file(0x100001, 3, 1, 0x21);  // FILE_LIST_DIRECTORY | SYNCHRONIZE, FILE_OPEN, FILE_DIRECTORY_FILE
                a.test(rax, rax);
                a.jcc(CC::E, fail);
                a.mov(rbp, rax);
                a.bind(outer);
                a.mov(rcx, rbp);
                a.imm(rdx, 0);
                a.imm(r8, 0);
                a.imm(r9, 0);
                a.lea(rax, nt(offsetof(NtState, iosb)));
                a.store(M{rsp, 32}, rax);
                a.lea(rax, ex(offsetof(ExtState, dents)));
                a.store(M{rsp, 40}, rax);
                a.store_imm(M{rsp, 48}, int32_t(kExtDentsBytes));
                a.store_imm(M{rsp, 56}, 12);  // FileNamesInformation {u32 next, u32 index, u32 name bytes, u16 name[]}
                a.store_imm(M{rsp, 64}, 0);
                a.store_imm(M{rsp, 72}, 0);
                a.store_imm(M{rsp, 80}, 0);
                static_assert(kL2 == 88);     // the last stack argument ends where the locals in use begin
                a.call_mem(nt(offsetof(NtState, fn) + 8 * kNtQueryDirectoryFile));
                a.mov32(rax, rax);
                a.imm(rcx, 0x80000006u);      // STATUS_NO_MORE_FILES
                a.alu(Alu::Cmp, rax, rcx);
                a.jcc(CC::E, done);
                a.test32(rax, rax);
                a.jcc(CC::S, overflow);
                a.store_imm(M{rsp, kL5}, 0);
                a.bind(rec);
                a.load(r10, M{rsp, kL5});
                a.lea(r10, ex(offsetof(ExtState, dents), r10, 1));
                a.lea(rcx, nt(offsetof(NtState, narrow)));
                a.imm(rdx, sizeof(NtState::narrow) - 1);
                a.store_imm(nt(offsetof(NtState, tmp)), 0);
                a.lea(r8, nt(offsetof(NtState, tmp)));
                a.lea(r9, M{r10, 12});
                a.load32(rax, M{r10, 8});
                a.store(M{rsp, 32}, rax);
                a.call_mem(nt(offsetof(NtState, fn) + 8 * kRtlUnicodeToMultiByteN));
                a.test32(rax, rax);
                a.jcc(CC::S, overflow);
                a.lea(r11, nt(offsetof(NtState, narrow)));
                a.load32(rcx, nt(offsetof(NtState, tmp)));
                a.imm(rax, 0);
                a.store8(M{r11, 0, rcx, 1}, rax);
                take_name(next);
                a.bind(next);
                a.load(rcx, M{rsp, kL5});
                a.load32(rax, ex(offsetof(ExtState, dents), rcx, 1));
                a.test32(rax, rax);
                a.jcc(CC::E, outer);
                a.alu(Alu::Add, rcx, rax);
                a.store(M{rsp, kL5}, rcx);
                a.jmp(rec);
                a.bind(done);
                close_handle(false);
                a.jmp(collected);
                a.bind(overflow);
                close_handle(false);
                a.jmp(fail);
            } else if (win_utf8) {
                const Asm::Label s_ffw = a.label(), s_fnw = a.label(), do_ff = a.label();
                a.imm(rax, 0x2A5C);  // "\\*"
                a.store32(st(offsetof(CapRuntimeState, path_buf), r13, 1), rax);
                a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                a.lea(rdx, ex(offsetof(ExtState, dents) + 16384));
                a.imm(r8, 8192);
                a.call(win_u8_to_w);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
                a.jmp(do_ff);
                a.bind(s_ffw);
                a.bytes(std::string_view("FindFirstFileW\0", 15));
                a.bind(s_fnw);
                a.bytes(std::string_view("FindNextFileW\0", 14));
                a.bind(do_ff);
                a.lea(rcx, s_ffw);
                a.call(win_k32_fn);
                a.test(rax, rax);
                a.jcc(CC::E, fail);
                a.lea(rcx, ex(offsetof(ExtState, dents) + 16384));
                a.lea(rdx, ex(offsetof(ExtState, dents)));  // WIN32_FIND_DATAW (592 B)
                a.call_reg(rax);
                a.alu(Alu::Cmp, rax, -1);
                a.jcc(CC::E, fail);
                a.mov(rbp, rax);
                const Asm::Label floop = a.here(), next = a.label();
                a.lea(rcx, ex(offsetof(ExtState, dents) + 44));  // cFileName (UTF-16LE NUL-terminated)
                a.imm(rdx, uint64_t(int64_t(-1)));
                a.lea(r8, ex(offsetof(ExtState, find)));
                a.imm(r9, sizeof(ExtState::find));
                a.call(win_w_to_u8);
                a.test32(rax, rax);
                a.jcc(CC::E, overflow);
                a.lea(r11, ex(offsetof(ExtState, find)));
                take_name(next);
                a.bind(next);
                a.lea(rcx, s_fnw);
                a.call(win_k32_fn);
                a.test(rax, rax);
                a.jcc(CC::E, overflow);
                a.mov(rcx, rbp);
                a.lea(rdx, ex(offsetof(ExtState, dents)));
                a.call_reg(rax);
                a.test32(rax, rax);
                a.jcc(CC::NE, floop);
                a.mov(rcx, rbp);
                a.call_iat(kFindClose);
                a.jmp(collected);
                a.bind(overflow);
                a.mov(rcx, rbp);
                a.call_iat(kFindClose);
                a.jmp(fail);
            } else if (win) {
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
                at_path();
                a.imm(rdx, 0x90000u | (sandbox ? kNoFollow : 0u));  // O_RDONLY | O_DIRECTORY | O_CLOEXEC
                a.imm(r10, 0);
                sys(257);
                a.alu(Alu::Cmp, rax, -4);
                a.jcc(CC::E, again);
                drop_parent();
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
        });
        // ---- dynamic arenas: {base, cur, max, closes}; reserve = one guard page + page_up(max) + one guard page. The first
        // page_up(cur) bytes at base are committed, and it is those that count against ExeConstExt::max_alloc_bytes --------------
        if (has(kOpArenaCreate)) {  // (init_bytes, max_bytes) -> handle
            const Asm::Label ok = a.label();
            a.bind(xh[kOpArenaCreate]);
            a.test(r12, r12);
            a.jcc(CC::E, fail_as(kErrInvalidArg));  // Phase 4.7 review: the kinds of the host (cap.alloc_args, cap.quota_exceeded)
            a.alu(Alu::Cmp, r12, r13);
            a.jcc(CC::A, fail_as(kErrInvalidArg));
            a.imm(rax, uint64_t(1) << 32);
            a.alu(Alu::Cmp, r13, rax);
            a.jcc(CC::A, fail_as(kErrInvalidArg));
            page_up(rsi, r12);
            a.store(M{rsp, kL5}, rsi);  // commit
            a.lea(rcx, Sym::Ro, cfg.ro_alloc);
            a.load(rcx, M{rcx, 0});  // ExeConstExt::max_alloc_bytes
            a.alu(Alu::Cmp, rsi, rcx);
            a.jcc(CC::A, fail_as(kErrQuotaExceeded));
            a.alu(Alu::Sub, rcx, rsi);
            a.load(rdx, ex(offsetof(ExtState, alloc_bytes)));
            a.alu(Alu::Cmp, rdx, rcx);
            a.jcc(CC::A, fail_as(kErrQuotaExceeded));
            free_slot(offsetof(ExtState, arenas), 5, 0, fail_as(kErrQuotaExceeded));
            a.store(M{rsp, kL2}, rdi);
            a.store(M{rsp, kL3}, rsi);
            page_up(rax, r13);
            a.alu(Alu::Add, rax, 2 * 4096);
            a.store(M{rsp, kL4}, rax);  // reserve
            if (win) {
                a.imm(rcx, 0);
                a.load(rdx, M{rsp, kL4});
                a.imm(r8, 0x2000);  // MEM_RESERVE
                a.imm(r9, 1);       // PAGE_NOACCESS
                a.call_iat(kVirtualAlloc);
                a.test(rax, rax);
                a.jcc(CC::E, fail);
                a.lea(rbp, M{rax, 4096});
                a.mov(rcx, rbp);
                a.load(rdx, M{rsp, kL5});
                a.imm(r8, 0x1000);  // MEM_COMMIT
                a.imm(r9, 4);       // PAGE_READWRITE
                a.call_iat(kVirtualAlloc);
                a.test(rax, rax);
                a.jcc(CC::NE, ok);
                a.lea(rcx, M{rbp, -4096});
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
                a.lea(rbp, M{rax, 4096});
                a.mov(rdi, rbp);
                a.load(rsi, M{rsp, kL5});
                a.imm(rdx, 3);
                sys(10);  // mprotect
                a.test(rax, rax);
                a.jcc(CC::E, ok);
                a.lea(rdi, M{rbp, -4096});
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
            a.alu(Alu::Add, ex(offsetof(ExtState, alloc_bytes)), rax);
            a.load(rsi, M{rsp, kL3});
            tagged_handle(24, false);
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
            a.jcc(CC::A, fail_as(kErrInvalidArg));
            page_up(rsi, r13);
            page_up(rax, rax);          // committed so far
            a.alu(Alu::Sub, rsi, rax);  // more pages, in bytes
            a.jcc(CC::E, committed);
            a.lea(rcx, Sym::Ro, cfg.ro_alloc);
            a.load(rcx, M{rcx, 0});  // ExeConstExt::max_alloc_bytes
            a.alu(Alu::Cmp, rsi, rcx);
            a.jcc(CC::A, fail_as(kErrQuotaExceeded));
            a.alu(Alu::Sub, rcx, rsi);
            a.load(rdx, ex(offsetof(ExtState, alloc_bytes)));
            a.alu(Alu::Cmp, rdx, rcx);
            a.jcc(CC::A, fail_as(kErrQuotaExceeded));
            a.store(M{rsp, kL2}, rdi);
            a.store(M{rsp, kL3}, rsi);
            if (win) {
                a.mov(rcx, rax);
                a.alu(Alu::Add, rcx, M{rdi, 0});
                a.mov(rdx, rsi);
                a.imm(r8, 0x1000);
                a.imm(r9, 4);
                a.call_iat(kVirtualAlloc);
                a.test(rax, rax);
                a.jcc(CC::E, fail);
            } else {
                a.load(rdi, M{rdi, 0});
                a.alu(Alu::Add, rdi, rax);
                a.imm(rdx, 3);
                sys(10);
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
            }
            a.load(rax, M{rsp, kL3});
            a.alu(Alu::Add, ex(offsetof(ExtState, alloc_bytes)), rax);
            a.load(rdi, M{rsp, kL2});
            a.bind(committed);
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
            a.jcc(CC::A, fail_as(kErrBufferBounds));
            a.alu(Alu::Sub, rax, r13);
            a.alu(Alu::Cmp, r15, rax);
            a.jcc(CC::A, fail_as(kErrBufferBounds));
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
            page_up(rax, rax);
            a.alu(Alu::Sub, ex(offsetof(ExtState, alloc_bytes)), rax);
            a.store(M{rsp, kL2}, rdi);
            if (win) {
                a.load(rcx, M{rdi, 0});
                a.alu(Alu::Sub, rcx, 4096);
                a.imm(rdx, 0);
                a.imm(r8, 0x8000);
                a.call_iat(kVirtualFree);
            } else {
                a.load(rsi, M{rdi, 16});
                page_up(rsi, rsi);
                a.alu(Alu::Add, rsi, 2 * 4096);
                a.load(rdi, M{rdi, 0});
                a.alu(Alu::Sub, rdi, 4096);
                sys(11);
            }
            a.load(rdi, M{rsp, kL2});
            for (int32_t q = 0; q < 24; q += 8) a.store_imm(M{rdi, q}, 0);
            a.load(rax, M{rdi, 24});
            a.inc(rax);
            a.store(M{rdi, 24}, rax);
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
                {  // nobody else may bind the same address and port and take over its connections or (Phase 4.7.5, as on the
                   // host) its datagrams
                    a.store_imm(ex(offsetof(ExtState, tmp)), 1);
                    a.mov(rcx, rbp);
                    a.imm(rdx, 0xFFFF);       // SOL_SOCKET
                    a.imm(r8, 0xFFFFFFFBu);   // SO_EXCLUSIVEADDRUSE
                    a.lea(r9, ex(offsetof(ExtState, tmp)));
                    a.store_imm(M{rsp, 32}, 4);
                    ws2(kWs2Setsockopt);
                    a.test32(rax, rax);
                    a.jcc(CC::NE, sock_close_fail);
                }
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
            set_deadline(r13);
            const Asm::Label again = a.here(), accepted = a.label();
            wait_for(false);
            a.jcc(CC::S, fail);
            a.jcc(CC::E, leave);  // rax = 0
            if (win) {
                a.mov(rcx, rbp);
                a.imm(rdx, 0);
                a.imm(r8, 0);
                ws2(kWs2Accept);
                a.alu(Alu::Cmp, rax, -1);
                a.jcc(CC::NE, accepted);
            } else {
                a.mov(rdi, rbp);
                a.imm(rsi, 0);
                a.imm(rdx, 0);
                a.imm(r10, 0x80800);  // SOCK_CLOEXEC | SOCK_NONBLOCK
                sys(288);  // accept4
                a.test(rax, rax);
                a.jcc(CC::NS, accepted);
            }
            retry(again, true);
            a.jmp(fail);
            a.bind(accepted);
            a.mov(rbp, rax);
            if (win) a.call(set_nonblock);
            put_sock(2);
        }
        if (has(kOpNetTcpConnect)) {  // (ip_u32, port, timeout_ms) -> handle
            const Asm::Label connected = a.label();
            need_sock_close = need_wait_fail = true;
            a.bind(xh[kOpNetTcpConnect]);
            addr_check(r12, r13, true);
            build_sa(r12, r13);
            new_sock(1);
            set_deadline(r14);
            if (win) {
                a.mov(rcx, rbp);
                a.lea(rdx, ex(offsetof(ExtState, sa)));
                a.imm(r8, 16);
                ws2(kWs2Connect);
                a.test32(rax, rax);
                a.jcc(CC::E, connected);
                a.load_teb_last_error(rax);
                a.alu(Alu::Cmp, rax, 10035);  // WSAEWOULDBLOCK
                a.jcc(CC::NE, sock_close_fail);
                wait_for(true);
                a.jcc(CC::LE, wait_close_fail);
                a.alu(Alu::Cmp, rax, 1);      // a refused connection is in the exception set
                a.jcc(CC::E, connected);
                a.imm(rcx, 0);                // Phase 4.7.5: not the WSAEWOULDBLOCK of connect (Timeout); no OS number
                a.store_teb_last_error(rcx);
                a.jmp(sock_close_fail);
            } else {
                a.mov(rdi, rbp);
                a.lea(rsi, ex(offsetof(ExtState, sa)));
                a.imm(rdx, 16);
                sys(42);  // connect
                a.test(rax, rax);
                a.jcc(CC::E, connected);
                a.alu(Alu::Cmp, rax, -115);  // EINPROGRESS
                a.jcc(CC::NE, sock_close_fail);
                wait_for(true);
                a.jcc(CC::LE, wait_close_fail);
                a.store_imm(ex(offsetof(ExtState, tmp)), 0);
                a.store_imm(ex(offsetof(ExtState, salen)), 4);
                a.mov(rdi, rbp);
                a.imm(rsi, 1);  // SOL_SOCKET
                a.imm(rdx, 4);  // SO_ERROR: a refused connection shows here
                a.lea(r10, ex(offsetof(ExtState, tmp)));
                a.lea(r8, ex(offsetof(ExtState, salen)));
                sys(55);  // getsockopt
                a.test(rax, rax);
                a.jcc(CC::NE, sock_close_fail);
                a.load32(rcx, ex(offsetof(ExtState, tmp)));
                a.imm(rax, 0);
                a.alu(Alu::Sub, rax, rcx);    // Phase 4.7.5: -SO_ERROR, the errno `fail` reports
                a.jcc(CC::NE, sock_close_fail);
            }
            a.bind(connected);
            put_sock(2);
        }
        if (has(kOpNetSend)) {  // (sock, buf, len) -> len, within 60 s; what was sent is charged however the operation ends
            a.bind(xh[kOpNetSend]);
            check_buffer(r13, r14, false);
            sock_of(r12, 2);
            check_bytes(r14);
            a.store(M{rsp, kL2}, r14);
            set_deadline(std::nullopt);
            const Asm::Label loop = a.here(), done = a.label(), partial = a.label(), sent = a.label(), waited = a.label(),
                             more = a.label();
            a.test(r14, r14);
            a.jcc(CC::E, done);
            wait_for(true);
            a.jcc(CC::LE, waited);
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
            }
            a.test(rax, rax);
            a.jcc(CC::NS, sent);
            a.mov(r15, rax);  // Phase 4.7.5: r15 = what `fail` reports (Linux: -errno), kept across retry and charge
            retry(loop, false);
            a.jmp(partial);
            a.bind(sent);
            a.jcc(CC::NE, more);
            a.imm(r15, uint64_t(-4096));  // nothing sent, no system error
            a.jmp(partial);
            a.bind(more);
            a.alu(Alu::Add, r13, rax);
            a.alu(Alu::Sub, r14, rax);
            a.jmp(loop);
            a.bind(waited);  // 0: the deadline passed (ETIMEDOUT / WSAETIMEDOUT, as the host reports it), < 0: the wait failed
            timed_out();
            a.mov(r15, rax);
            a.bind(partial);
            a.load(rax, M{rsp, kL2});
            a.alu(Alu::Sub, rax, r14);
            charge(rax);
            a.mov(rax, r15);
            a.jmp(fail);
            a.bind(done);
            a.load(rax, M{rsp, kL2});
            charge(rax);
            a.jmp(leave);
        }
        if (has(kOpNetRecv)) {  // (sock, out, out_cap, timeout_ms) -> bytes | 0 EOF | UINT64_MAX - 1 timeout
            const Asm::Label ready = a.label(), again = a.label(), got = a.label();
            a.bind(xh[kOpNetRecv]);
            check_buffer(r13, r14, true);
            sock_of(r12, 2);
            check_bytes(r14);
            a.imm(rax, 0);
            a.test(r14, r14);
            a.jcc(CC::E, leave);
            set_deadline(r15);
            a.bind(again);
            wait_for(false);
            a.jcc(CC::S, fail);
            a.jcc(CC::NE, ready);
            a.jmp(leave_timeout);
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
                a.imm(rdx, 1u << 20);
                a.alu(Alu::Cmp, r14, rdx);
                a.cmov(CC::B, rdx, r14);
                a.mov(rdi, rbp);
                a.mov(rsi, r13);
                a.imm(r10, 0);
                a.imm(r8, 0);
                a.imm(r9, 0);
                sys(45);  // recvfrom
            }
            a.test(rax, rax);
            a.jcc(CC::NS, got);
            retry(again, false);
            a.jmp(fail);
            a.bind(got);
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
            a.load32(rax, M{rdi, 12});  // kind 0, one more close: the handle is dead
            a.inc(rax);
            a.shl(rax, 32);
            a.store(M{rdi, 8}, rax);
            a.imm(rax, 0);
            a.jmp(leave);
        }
        if (has(kOpNetUdpSendTo)) {  // (sock, ip_u32, port, buf, len) -> len, within 60 s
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
            set_deadline(std::nullopt);
            const Asm::Label again = a.here(), sent = a.label();
            wait_for(true);
            need_wait_fail = true;
            a.jcc(CC::LE, wait_fail);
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
            a.test(rax, rax);
            a.jcc(CC::NS, sent);
            retry(again, true);
            a.jmp(fail);
            a.bind(sent);
            a.alu(Alu::Cmp, rax, M{rsp, kX0});
            a.jcc(CC::NE, fail);
            charge(rax);
            a.jmp(leave);
        }
        if (has(kOpNetUdpRecvFrom)) {  // (sock, out, out_cap, peer u64[2], timeout_ms) -> bytes | UINT64_MAX - 1 timeout
            const Asm::Label ready = a.label(), again = a.label(), got = a.label();
            a.bind(xh[kOpNetUdpRecvFrom]);
            check_buffer(r13, r14, true);
            a.imm(rcx, 16);
            check_buffer(r15, rcx, true);
            sock_of(r12, 3);
            check_bytes(r14);
            a.load(rsi, M{rsp, kX0});
            set_deadline(rsi);
            a.bind(again);
            wait_for(false);
            a.jcc(CC::S, fail);
            a.jcc(CC::NE, ready);
            a.jmp(leave_timeout);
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
            a.jcc(CC::NS, got);
            retry(again, true);
            a.jmp(fail);
            a.bind(got);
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
            // 2. T = min(threads == 0 ? max(hw, 1) : threads, 32 | ExePolicy::max_parallel_threads, count)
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
            if (cfg.dynamic_policy) {  // Phase 4.8.5B: flag 8 of the block
                const Asm::Label all = unless_policy(8), have = a.label();
                a.lea(rcx, Sym::Ro, cfg.ro_policy);
                a.load32(rcx, M{rcx, int32_t(offsetof(ExePolicyBlock, max_parallel_threads))});
                a.jmp(have);
                a.bind(all);
                a.imm(rcx, kParallelMaxThreads);
                a.bind(have);
            } else if (policy.max_parallel_threads != 0) {  // 1 .. kParallelMaxThreads (make_exe_plan)
                a.lea(rcx, Sym::Ro, cfg.ro_policy);
                a.load32(rcx, M{rcx, int32_t(offsetof(ExePolicyBlock, max_parallel_threads))});
            } else {
                a.imm(rcx, kParallelMaxThreads);
            }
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
                                 wreload = a.label(), wgo = a.label(), wexit = a.label(), undo_event = a.label(), undo_spawn = a.label(),
                                 undo_new = a.label();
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
                    a.jcc(CC::E, undo_event);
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
                // 4. spawn workers spawned + 1 .. T - 1 (once per process); each starts at the current generation. Nothing of this
                // call is in any block yet: when one cannot start, its event or stack and every worker this call started before
                // it are released (undo_new), `spawned` is what it was, and the call fails before anything ran.
                a.load(rbp, po(offsetof(PoolState, spawned)));
                a.store(M{rsp, kL4}, rbp);
                a.inc(rbp);
                a.bind(pspawn);
                a.alu(Alu::Cmp, rbp, M{rsp, kL3});
                a.jcc(CC::AE, pspawned);
                blk(r12, rbp);
                a.lea(rax, po(0));
                a.store(M{r12, kPoolBlkPool}, rax);
                a.load(rax, po(offsetof(PoolState, gen)));
                a.store(M{r12, kPoolBlkSeen}, rax);
                a.store_imm(M{r12, kPoolBlkSleep}, 0);
                a.store_imm(M{r12, kPoolBlkExit}, 0);
                if (win) {
                    a.imm(rcx, 0);
                    a.imm(rdx, 0);
                    a.imm(r8, 0);
                    a.imm(r9, 0);
                    a.call_iat(kCreateEventA);
                    a.test(rax, rax);
                    a.jcc(CC::E, undo_new);
                    a.store(M{r12, kPoolBlkEvent}, rax);
                    a.imm(rcx, 0);
                    a.imm(rdx, kParallelStackBytes);
                    a.lea(r8, wentry_win);
                    a.mov(r9, r12);
                    a.store_imm(M{rsp, 32}, 0x10000);  // STACK_SIZE_PARAM_IS_A_RESERVATION
                    a.store_imm(M{rsp, 40}, 0);
                    a.call_iat(kCreateThread);
                    a.test(rax, rax);
                    a.jcc(CC::E, undo_spawn);
                    a.store(M{r12, bTid}, rax);  // the thread handle: undo_new waits on it
                } else {
                    a.imm(rdi, 0);
                    a.imm(rsi, 4096 + kParallelStackBytes);
                    a.imm(rdx, 3);       // PROT_READ | PROT_WRITE
                    a.imm(r10, 0x4022);  // MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE
                    a.imm(r8, UINT64_MAX);
                    a.imm(r9, 0);
                    sys(9);
                    a.alu(Alu::Cmp, rax, -4096);
                    a.jcc(CC::A, undo_new);
                    a.store(M{r12, kPoolBlkStack}, rax);
                    a.mov(rdi, rax);
                    a.imm(rsi, 4096);
                    a.imm(rdx, 0);  // PROT_NONE guard page below the stack
                    sys(10);
                    a.test(rax, rax);
                    a.jcc(CC::NE, undo_spawn);
                    a.imm(rsi, 4096 + kParallelStackBytes - 16);
                    a.alu(Alu::Add, rsi, M{r12, kPoolBlkStack});
                    a.store(M{rsi, 0}, r12);  // the child takes its block from its new stack
                    a.store_imm(M{r12, bTid}, 1);  // cleared (and futex-woken) by the kernel when the thread exits
                    a.imm(rdi, kParallelCloneFlags);
                    a.imm(rdx, 0);
                    a.lea(r10, M{r12, bTid});
                    a.imm(r8, 0);
                    sys(56);  // clone
                    a.test(rax, rax);
                    a.jcc(CC::E, wentry_linux);
                    a.jcc(CC::S, undo_spawn);
                }
                a.store(po(offsetof(PoolState, spawned)), rbp);
                a.inc(rbp);
                a.jmp(pspawn);
                a.bind(pspawned);
                // 5. every block of this call: [b_k, e_k), regions, extra, context copy, MXCSR, generation stamp gen + 1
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
                a.lea(rdi, M{rdi, bCopy});
                a.lea(rsi, M{rbx, int32_t(kCtxAt)});
                a.imm(rcx, uint64_t(kCtxBytes));
                a.rep_movsb();
                a.store_imm(M{rdi, kCapCtxAt - kCtxBytes}, 0);
                a.inc(rbp);
                a.alu(Alu::Cmp, rbp, M{rsp, kL3});
                a.jcc(CC::B, pfill);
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
                // Worker rbp (block r12) did not start: release its event / stack, then stop and release the workers this call did
                // start, spawned .. [kL4] + 1. Each one is spinning or parked: raise its exit flag, wake it, wait for its thread.
                const auto unmap_stack = [&] {
                    a.load(rdi, M{r12, kPoolBlkStack});
                    a.imm(rsi, 4096 + kParallelStackBytes);
                    sys(11);  // munmap
                };
                a.bind(undo_spawn);
                if (win) {
                    a.load(rcx, M{r12, kPoolBlkEvent});
                    a.call_iat(kCloseHandle);
                } else {
                    unmap_stack();
                }
                a.bind(undo_new);
                a.load(rbp, po(offsetof(PoolState, spawned)));
                a.alu(Alu::Cmp, rbp, M{rsp, kL4});
                a.jcc(CC::BE, fail);
                blk(r12, rbp);
                a.store_imm(M{r12, kPoolBlkExit}, 1);
                a.imm(rax, 0);
                a.xchg(M{r12, kPoolBlkSleep}, rax);  // orders the flag before the wake-up (the worker: sleep = 1, then the flag)
                if (win) {
                    a.load(rcx, M{r12, kPoolBlkEvent});
                    a.call_iat(kSetEvent);
                    a.load(rcx, M{r12, bTid});
                    a.imm(rdx, 0xFFFFFFFFu);  // INFINITE
                    a.call_iat(kWaitForSingleObject);
                    a.load(rcx, M{r12, bTid});
                    a.call_iat(kCloseHandle);
                    a.load(rcx, M{r12, kPoolBlkEvent});
                    a.call_iat(kCloseHandle);
                } else {
                    a.lea(rdi, M{r12, kPoolBlkSleep});
                    a.imm(rsi, kFutexWakePrivate);
                    a.imm(rdx, 1);
                    sys(202);
                    const Asm::Label gone = a.label(), alive = a.here();
                    a.load32(rdx, M{r12, bTid});
                    a.test32(rdx, rdx);
                    a.jcc(CC::E, gone);
                    a.lea(rdi, M{r12, bTid});
                    a.imm(rsi, 0);  // FUTEX_WAIT (the kernel's CLONE_CHILD_CLEARTID wake is not a private one)
                    a.imm(r10, 0);
                    sys(202);
                    a.jmp(alive);
                    a.bind(gone);
                    unmap_stack();
                }
                a.dec(rbp);
                a.store(po(offsetof(PoolState, spawned)), rbp);
                a.jmp(undo_new);
                if (win) {
                    a.bind(undo_event);
                    a.load(rcx, po(offsetof(PoolState, done_event)));
                    a.call_iat(kCloseHandle);
                    a.jmp(fail);
                }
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
                a.load(rax, M{r12, kPoolBlkExit});
                a.test(rax, rax);
                a.jcc(CC::NE, wexit);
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
                a.bind(wexit);  // only undo_new asks for it, before this worker ever ran anything
                a.imm(rax, 0);
                if (win) {
                    a.alu(Alu::Add, rsp, 40);
                    a.ret();
                } else {
                    a.mov(rdi, rax);
                    sys(60);  // exit(0): clears and wakes bTid
                    a.ud2();
                }
                a.bind(wpark);
                a.load(rax, M{r12, kPoolBlkExit});
                a.test(rax, rax);
                a.jcc(CC::NE, wexit);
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
        // ---- Phase 4.7A handlers -------------------------------------------------------------------------------------------
        const Asm::Label sys_fn = a.label(), parse_ip = a.label(), next_line = a.label();
        bool need_sys = false;
        // Windows: the function k of kSysNames is there; `missing` when the system has none (clobbers the volatile registers)
        const auto need_fn = [&](uint32_t k, Asm::Label missing) {
            need_sys = true;
            a.imm(rax, k);
            a.call(sys_fn);
            a.test(rax, rax);
            a.jcc(CC::E, missing);
        };
        const auto call_sys = [&](uint32_t k) { a.call_mem(ex(offsetof(ExtState, sys) + 8 * k)); };
        // the slice [ptr + off, ptr + off + len) of a buffer: [ptr, ptr + off + len) lies inside one region
        const auto check_slice = [&](Reg ptr, Reg off, Reg len, bool writable) {
            a.mov(rsi, off);
            a.alu(Alu::Add, rsi, len);
            a.jcc(CC::B, fail_as(kErrBufferBounds));
            check_buffer(ptr, rsi, writable);
        };
        if (has(kOpStdioWriteAt)) {  // (buf, off, len): cap.stdio_write(buf + off, len)
            a.bind(xh[kOpStdioWriteAt]);
            check_slice(r12, r13, r14, false);
            a.alu(Alu::Add, r12, r13);
            a.mov(r13, r14);
            a.jmp(granted(kOpStdioWrite) ? handler[kOpStdioWrite] : fail);
        }
        for (const auto& [at, base] : kSliceOps) {  // (handle, buf, off, len[, timeout_ms]): (handle, buf + off, len[, timeout_ms])
            if (base < kCapOpExtMin || !has(at)) continue;
            a.bind(xh[at]);
            check_slice(r13, r14, r15, at == kOpFsFdReadAt || at == kOpNetRecvAt);
            a.alu(Alu::Add, r13, r14);
            a.mov(r14, r15);
            a.load(r15, M{rsp, kX0});
            a.jmp(xh[base]);
        }
        if (has(kOpRandomBytes)) {  // (out, len) -> len
            const Asm::Label loop = a.label(), done = a.label();
            a.bind(xh[kOpRandomBytes]);
            check_buffer(r12, r13, true);
            check_bytes(r13);
            a.mov(r14, r12);
            a.mov(r15, r13);
            if (win) {
                const Asm::Label rtl = a.label(), next = a.label();
                a.bind(loop);
                a.test(r15, r15);
                a.jcc(CC::E, done);
                need_fn(kSysBCryptGenRandom, rtl);
                chunk();
                a.mov(rbp, r8);
                a.imm(rcx, 0);
                a.mov(rdx, r14);
                a.imm(r9, 2);  // BCRYPT_USE_SYSTEM_PREFERRED_RNG
                call_sys(kSysBCryptGenRandom);
                a.test32(rax, rax);
                a.jcc(CC::E, next);
                a.bind(rtl);
                need_fn(kSysRtlGenRandom, fail);
                chunk();
                a.mov(rbp, r8);
                a.mov(rcx, r14);
                a.mov(rdx, rbp);
                call_sys(kSysRtlGenRandom);
                a.normalize_rax(ScalarTy::U8);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
                a.bind(next);
                a.alu(Alu::Add, r14, rbp);
                a.alu(Alu::Sub, r15, rbp);
                a.jmp(loop);
            } else {
                const Asm::Label device = a.label(), name = a.label(), io_error = a.label();
                a.bind(loop);
                a.test(r15, r15);
                a.jcc(CC::E, done);
                a.mov(rdi, r14);
                a.imm(rsi, 1u << 20);
                a.alu(Alu::Cmp, r15, rsi);
                a.cmov(CC::B, rsi, r15);
                a.imm(rdx, 0);
                sys(318);  // getrandom
                a.alu(Alu::Cmp, rax, -4);
                a.jcc(CC::E, loop);
                a.test(rax, rax);
                a.jcc(CC::LE, device);
                a.alu(Alu::Add, r14, rax);
                a.alu(Alu::Sub, r15, rax);
                a.jmp(loop);
                a.bind(name);
                a.bytes(std::string_view("/dev/urandom\0", 13));
                a.bind(device);
                a.imm(rdi, uint64_t(int64_t(-100)));
                a.lea(rsi, name);
                a.imm(rdx, 0xA0000);  // O_RDONLY | O_CLOEXEC | O_NOFOLLOW
                a.imm(r10, 0);
                sys(257);
                a.test(rax, rax);
                a.jcc(CC::S, fail);
                a.mov(rbp, rax);
                a.imm(r12, 0);
                read_some(/*once=*/false, io_error);
                a.bind(io_error);
                close_handle(false);
                a.test(r15, r15);
                a.jcc(CC::NE, fail);
            }
            a.bind(done);
            charge(r13);
            a.mov(rax, r13);
            a.jmp(leave);
        }
        if (has(kOpClockWallNs)) {  // () -> nanoseconds since 1970-01-01 UTC
            const Asm::Label before_1970 = a.label();  // Phase 4.7.5B: a clock before 1970 reads 0, as the host's wall_ns()
            a.bind(xh[kOpClockWallNs]);
            if (win) {
                need_fn(kSysGetSystemTimeAsFileTime, fail);
                a.lea(rcx, M{rsp, kLocal0});
                call_sys(kSysGetSystemTimeAsFileTime);
                a.load(rax, M{rsp, kLocal0});
                a.imm(rcx, 116444736000000000ull);
                a.alu(Alu::Sub, rax, rcx);
                a.jcc(CC::B, before_1970);
                a.imm(rcx, 100);
                a.mul(rcx);
            } else {
                a.imm(rdi, 0);  // CLOCK_REALTIME
                a.lea(rsi, ex(offsetof(ExtState, ts)));
                sys(228);
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
                a.load(rax, ex(offsetof(ExtState, ts)));
                a.test(rax, rax);
                a.jcc(CC::S, before_1970);
                a.imm(rcx, 1000000000);
                a.mul(rcx);
                a.alu(Alu::Add, rax, ex(offsetof(ExtState, ts) + 8));
            }
            a.jmp(leave);
            a.bind(before_1970);
            a.imm(rax, 0);
            a.jmp(leave);
        }
        if (has(kOpFsSync)) {  // (fd) -> 0
            a.bind(xh[kOpFsSync]);
            fd_of(r12, 2);
            if (win) {
                need_fn(kSysFlushFileBuffers, fail);
                a.mov(rcx, rbp);
                call_sys(kSysFlushFileBuffers);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
            } else {
                const Asm::Label again = a.here();
                a.mov(rdi, rbp);
                sys(74);  // fsync
                a.alu(Alu::Cmp, rax, -4);
                a.jcc(CC::E, again);
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
            }
            a.imm(rax, 0);
            a.jmp(leave);
        }
        if (has(kOpFsTruncate)) {  // (fd, new_len) -> 0; growth is zero bytes and charged; the position is at most new_len afterwards
            const Asm::Label grown = a.label(), keep = a.label();
            a.bind(xh[kOpFsTruncate]);
            fd_of(r12, 2);
            a.test(r13, r13);
            a.jcc(CC::S, fail_as(kErrInvalidArg));  // Phase 4.7.5: the host's cap.bad_seek, after its cap.bad_handle
            const auto seek = [&](Reg to, int32_t out, uint32_t whence) {
                a.mov(rcx, rbp);
                a.mov(rdx, to);
                a.lea(r8, M{rsp, out});
                a.imm(r9, whence);
                a.call_iat(kSetFilePointerEx);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
            };
            if (win) {
                need_fn(kSysSetEndOfFile, fail);
                a.imm(r15, 0);
                seek(r15, kL2, 1);  // the position
                seek(r15, kL3, 2);  // the size
                a.load(r14, M{rsp, kL2});
                seek(r14, kLocal0, 0);
                a.load(rax, M{rsp, kL3});
            } else {
                a.mov(rdi, rbp);
                a.lea(rsi, ex(offsetof(ExtState, stat)));
                sys(5);  // fstat
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
                a.load(rax, ex(offsetof(ExtState, stat) + 48));
            }
            a.imm(r12, 0);
            a.alu(Alu::Cmp, r13, rax);
            a.jcc(CC::BE, grown);
            a.mov(r12, r13);
            a.alu(Alu::Sub, r12, rax);
            a.bind(grown);  // r12 = the bytes added
            check_bytes(r12);
            if (win) {
                const Asm::Label back = a.label();
                seek(r13, kLocal0, 0);
                a.mov(rcx, rbp);
                call_sys(kSysSetEndOfFile);
                a.mov32(r15, rax);
                a.test32(r15, r15);
                a.jcc(CC::E, back);
                a.alu(Alu::Cmp, r14, r13);
                a.jcc(CC::AE, keep);
                a.bind(back);
                seek(r14, kLocal0, 0);
                a.test32(r15, r15);
                a.jcc(CC::E, fail);
            } else {
                const Asm::Label again = a.here();
                a.mov(rdi, rbp);
                a.mov(rsi, r13);
                sys(77);  // ftruncate
                a.alu(Alu::Cmp, rax, -4);
                a.jcc(CC::E, again);
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
                a.mov(rdi, rbp);
                a.imm(rsi, 0);
                a.imm(rdx, 1);
                sys(8);  // lseek
                a.test(rax, rax);
                a.jcc(CC::S, fail);
                a.alu(Alu::Cmp, rax, r13);
                a.jcc(CC::BE, keep);
                a.mov(rdi, rbp);
                a.mov(rsi, r13);
                a.imm(rdx, 0);
                sys(8);
                a.test(rax, rax);
                a.jcc(CC::S, fail);
            }
            a.bind(keep);
            charge(r12);
            a.imm(rax, 0);
            a.jmp(leave);
        }
        if (has(kOpFsRename)) per_sandbox(xh[kOpFsRename], [&] {  // (old, old_len, new, new_len) -> 0; replaces an existing file, never a directory
            a.bind(xh[kOpFsRename]);
            check_buffer(r12, r13, false);
            check_buffer(r14, r15, false);
            const auto take = [&] {  // a judged copy of (r12, r13) in path_buf (Linux --sandbox: walked, see fs_path)
                fs_path();
                if (win) no_wildcards();
            };
            const auto keep_name = [&](const M& from) {  // names = the NUL-terminated string at `from`
                a.lea(rsi, from);
                a.lea(rdi, ex(offsetof(ExtState, names)));
                const Asm::Label copy = a.here();
                a.load8(rax, M{rsi, 0});
                a.store8(M{rdi, 0}, rax);
                a.inc(rsi);
                a.inc(rdi);
                a.test32(rax, rax);
                a.jcc(CC::NE, copy);
            };
            if (win && sandbox) {
                // Every name is opened below the root without following a link: the old entry itself, then the directory of the new
                // one. The entry is renamed to a single component inside that open directory.
                const Asm::Label scan = a.label(), split = a.label(), have_dir = a.label(), free_name = a.label(), close_old = a.label(),
                                 no_dir = a.label();
                constexpr size_t kInfo = offsetof(ExtState, names);
                // rax = NtCreateFile(NtState::name, access, 7, FILE_OPEN, options): its status (the frame's kLocal0..kX1 are arguments)
                const auto open_name = [&](uint32_t access, uint32_t options) {
                    static_assert(kL2 == 88);
                    a.lea(rcx, nt(offsetof(NtState, handle)));
                    a.imm(rdx, access);
                    a.lea(r8, nt(offsetof(NtState, oa)));
                    a.lea(r9, nt(offsetof(NtState, iosb)));
                    a.store_imm(M{rsp, 32}, 0);
                    a.store_imm(M{rsp, 40}, 0x80);
                    a.store_imm(M{rsp, 48}, 7);
                    a.store_imm(M{rsp, 56}, 1);
                    a.store_imm(M{rsp, 64}, int32_t(options));
                    a.store_imm(M{rsp, 72}, 0);
                    a.store_imm(M{rsp, 80}, 0);
                    a.call_mem(nt(offsetof(NtState, fn) + 8 * kNtCreateFile));
                    a.mov32(rax, rax);
                };
                const auto swap = [&] {  // (r12, r13) <-> (r14, r15)
                    a.mov(rax, r12);
                    a.mov(r12, r14);
                    a.mov(r14, rax);
                    a.mov(rax, r13);
                    a.mov(r13, r15);
                    a.mov(r15, rax);
                };
                swap();
                take();             // the new name is refused before the old one is opened
                swap();
                take();
                nt_file(0x110080, 7, 1, 0x20);  // DELETE | SYNCHRONIZE | FILE_READ_ATTRIBUTES, FILE_OPEN
                a.test(rax, rax);
                a.jcc(CC::E, fail);
                a.store(M{rsp, kL2}, rax);
                a.imm(rbp, 0);      // the directory of the new name, when it is not the root
                a.mov(r12, r14);
                a.mov(r13, r15);
                take();
                nt_file(0, 0, 0, 0);
                a.imm(r15, UINT64_MAX);
                a.test(rax, rax);
                a.jcc(CC::E, close_old);
                a.load16(r14, nt(offsetof(NtState, name)));  // its UTF-16 bytes, components joined by one backslash
                a.test(r14, r14);
                a.jcc(CC::E, close_old);                     // the root itself
                open_name(0x100080, 0x20);                   // SYNCHRONIZE | FILE_READ_ATTRIBUTES
                a.imm(rcx, 0xC0000034u);                     // STATUS_OBJECT_NAME_NOT_FOUND: nothing is replaced
                a.alu(Alu::Cmp, rax, rcx);
                a.jcc(CC::E, free_name);
                a.test32(rax, rax);
                a.mov(r15, rax);                             // Phase 4.7.5: the status `fail` reports (mov: the flags stay)
                a.jcc(CC::S, close_old);                     // no such directory, a link
                a.load(rcx, nt(offsetof(NtState, handle)));
                a.call_iat(kCloseHandle);
                a.bind(free_name);
                a.mov(r12, r14);                             // r12 = the bytes in front of the last component
                a.bind(scan);
                a.test(r12, r12);
                a.jcc(CC::E, split);
                a.load16(rax, M{rbx, int32_t(L.nt_at + offsetof(NtState, path)) - 2, r12, 1});
                a.alu(Alu::Cmp, rax, '\\');
                a.jcc(CC::E, split);
                a.alu(Alu::Sub, r12, 2);
                a.jmp(scan);
                a.bind(split);
                // FILE_RENAME_INFORMATION {u8 replace, HANDLE directory, u32 bytes, u16 name[]}
                a.mov(rcx, r14);
                a.alu(Alu::Sub, rcx, r12);
                a.store_imm(ex(kInfo), 1);
                a.store(ex(kInfo + 16), rcx);
                a.lea(r14, M{rcx, 24});                      // its size (never less than the structure)
                a.lea(rsi, M{rbx, int32_t(L.nt_at + offsetof(NtState, path)), r12, 1});
                a.lea(rdi, ex(kInfo + 20));
                a.rep_movsb();
                a.load(rax, nt(offsetof(NtState, root)));
                a.test(r12, r12);
                a.jcc(CC::E, have_dir);
                a.lea(rax, M{r12, -2});                      // without the backslash
                a.mov(rcx, rax);
                a.shl(rcx, 16);
                a.alu(Alu::Or, rax, rcx);
                a.store(nt(offsetof(NtState, name)), rax);
                open_name(0x100003, 0x21);                   // SYNCHRONIZE | FILE_LIST_DIRECTORY | FILE_ADD_FILE, FILE_DIRECTORY_FILE
                a.test32(rax, rax);
                a.mov(r15, rax);
                a.jcc(CC::S, close_old);
                a.load(rbp, nt(offsetof(NtState, handle)));
                a.mov(rax, rbp);
                a.bind(have_dir);
                a.store(ex(kInfo + 8), rax);
                a.load(rcx, M{rsp, kL2});
                a.lea(rdx, nt(offsetof(NtState, iosb)));
                a.lea(r8, ex(kInfo));
                a.mov(r9, r14);
                a.store_imm(M{rsp, 32}, 10);                 // FileRenameInformation
                a.call_mem(nt(offsetof(NtState, fn) + 8 * kNtSetInformationFile));
                a.mov32(r15, rax);
                a.bind(close_old);
                a.test(rbp, rbp);
                a.jcc(CC::E, no_dir);
                close_handle(false);
                a.bind(no_dir);
                a.load(rcx, M{rsp, kL2});
                a.call_iat(kCloseHandle);
                const Asm::Label renamed = a.label();
                a.test32(r15, r15);
                a.jcc(CC::NS, renamed);
                a.mov(rax, r15);                             // Phase 4.7.5: NotFound / AccessDenied / AlreadyExists / a link
                nt_error();
                a.jmp(fail);
                a.bind(renamed);
            } else if (win_utf8) {
                take();
                keep_name(st(offsetof(CapRuntimeState, path_buf)));
                a.mov(r12, r14);
                a.mov(r13, r15);
                take();
                a.lea(rcx, ex(offsetof(ExtState, names)));
                a.lea(rdx, ex(offsetof(ExtState, dents)));
                a.imm(r8, 8192);
                a.call(win_u8_to_w);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
                a.lea(rcx, st(offsetof(CapRuntimeState, path_buf)));
                a.lea(rdx, ex(offsetof(ExtState, dents) + 16384));
                a.imm(r8, 8192);
                a.call(win_u8_to_w);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
                need_fn(kSysMoveFileExA, fail);
                a.lea(rcx, ex(offsetof(ExtState, dents)));
                a.lea(rdx, ex(offsetof(ExtState, dents) + 16384));
                a.imm(r8, 9);  // MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH
                call_sys(kSysMoveFileExA);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
            } else if (win) {
                take();
                keep_name(st(offsetof(CapRuntimeState, path_buf)));
                a.mov(r12, r14);
                a.mov(r13, r15);
                take();
                need_fn(kSysMoveFileExA, fail);
                a.lea(rcx, ex(offsetof(ExtState, names)));
                a.lea(rdx, st(offsetof(CapRuntimeState, path_buf)));
                a.imm(r8, 9);  // MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH
                call_sys(kSysMoveFileExA);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
            } else {
                const Asm::Label absent = a.label(), refused = a.label(), finish = a.label();
                const auto close_old = [&] {  // the parent directory of the old path; keeps rax (clobbers r8)
                    const Asm::Label none = a.label();
                    a.mov(r8, rax);
                    a.load(rdi, ex(offsetof(ExtState, rename_dir)));
                    a.test(rdi, rdi);
                    a.jcc(CC::E, none);
                    a.store_imm(ex(offsetof(ExtState, rename_dir)), 0);
                    a.dec(rdi);
                    sys(3);
                    a.bind(none);
                    a.mov(rax, r8);
                };
                const auto kind_of = [&] {  // rax = newfstatat(rdi, rsi, .., AT_SYMLINK_NOFOLLOW), rcx = st_mode & S_IFMT
                    a.lea(rdx, ex(offsetof(ExtState, stat)));
                    a.imm(r10, 0x100);
                    sys(262);
                    a.load32(rcx, ex(offsetof(ExtState, stat) + 24));
                    a.alu(Alu::And, rcx, 0xF000);
                };
                if (sandbox) close_old();  // left open by a call whose new path was refused
                take();
                if (sandbox) {
                    const Asm::Label plain = a.label();
                    keep_name(M{r12, 0});
                    a.lea(rax, M{rbp, 1});
                    a.store(ex(offsetof(ExtState, rename_dir)), rax);
                    a.mov(rdi, rbp);
                    a.lea(rsi, ex(offsetof(ExtState, names)));
                    kind_of();
                    a.test(rax, rax);
                    a.jcc(CC::NE, finish);         // (rbp is the directory rename_dir closes)
                    a.alu(Alu::Cmp, rcx, 0xA000);  // S_IFLNK
                    a.jcc(CC::NE, plain);
                    stage(kErrSandboxDenied);      // Phase 4.7.5: the host's cap.sandbox_denied (rax = 1: no errno)
                    a.imm(rax, 1);
                    a.jmp(finish);
                    a.bind(plain);
                } else {
                    keep_name(st(offsetof(CapRuntimeState, path_buf)));
                }
                a.mov(r12, r14);
                a.mov(r13, r15);
                take();
                at_path();
                kind_of();
                a.alu(Alu::Cmp, rax, -2);  // ENOENT
                a.jcc(CC::E, absent);
                a.test(rax, rax);
                a.jcc(CC::NE, refused);
                a.imm(rax, 1);                 // Phase 4.7.5: refused, no errno (-1 would read as EPERM)
                a.alu(Alu::Cmp, rcx, 0x4000);  // S_IFDIR: the host's cap.io_error
                a.jcc(CC::E, refused);
                if (sandbox) {
                    const Asm::Label other = a.label();
                    a.alu(Alu::Cmp, rcx, 0xA000);
                    a.jcc(CC::NE, other);
                    stage(kErrSandboxDenied);  // a link: the host's cap.sandbox_denied
                    a.jmp(refused);
                    a.bind(other);
                }
                a.bind(absent);
                at_path();
                a.mov(rdx, rdi);
                a.mov(r10, rsi);
                if (sandbox) {
                    a.load(rdi, ex(offsetof(ExtState, rename_dir)));
                    a.dec(rdi);
                } else {
                    a.imm(rdi, uint64_t(int64_t(-100)));
                }
                a.lea(rsi, ex(offsetof(ExtState, names)));
                sys(264);  // renameat
                a.bind(refused);
                drop_parent();
                a.bind(finish);
                if (sandbox) close_old();
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
            }
            a.imm(rax, 0);
            a.jmp(leave);
        });
        if (has(kOpNetPoll)) {  // (socks: {handle, events}[count], count, events_out: u64[count], timeout_ms) -> sockets with an event
            constexpr int32_t kIn = 0x300, kErr = 5, kHup = 2;            // Windows: POLLIN, POLLERR | POLLNVAL, POLLHUP
            constexpr int32_t kLinuxIn = 1, kLinuxErr = 0x28, kLinuxHup = 0x10;
            a.bind(xh[kOpNetPoll]);
            a.mov(rcx, r13);
            a.shr(rcx, 60);
            a.jcc(CC::NE, fail_as(kErrBufferBounds));  // Phase 4.7 review: the kinds of the host's net_poll
            a.mov(rcx, r13);
            a.shl(rcx, 4);
            check_buffer(r12, rcx, false);
            a.mov(rcx, r13);
            a.shl(rcx, 3);
            check_buffer(r14, rcx, true);
            a.alu(Alu::Cmp, r13, int32_t(kNetPollMax));
            a.jcc(CC::A, fail_as(kErrInvalidArg));
            a.imm(rax, 0);
            a.test(r13, r13);
            a.jcc(CC::E, leave);
            a.imm(rbp, 0);
            {
                const Asm::Label row = a.here();
                a.mov(r8, rbp);
                a.shl(r8, 4);
                a.load(rsi, M{r12, 8, r8, 1});
                a.load(rdx, M{r12, 0, r8, 1});
                a.test_imm(rsi, ~3);
                a.jcc(CC::NE, fail_as(kErrInvalidArg));
                tagged_slot(rdx, offsetof(ExtState, socks), 4, 12, true);
                a.load32(rax, M{rdi, 8});
                a.test(rax, rax);
                a.jcc(CC::E, fail_as(kErrBadHandle));  // a closed (or never opened) socket
                a.load(rdx, M{rdi, 0});
                a.mov(rcx, rsi);
                a.alu(Alu::And, rcx, 2);
                a.alu(Alu::And, rsi, 1);
                if (win) {
                    a.shl(rcx, 3);
                    a.shl(rsi, 8);
                    a.lea(rsi, M{rsi, 0, rsi, 2});
                    a.alu(Alu::Or, rsi, rcx);
                    a.store(ex(offsetof(ExtState, polls), r8, 1), rdx);
                    a.store(ex(offsetof(ExtState, polls) + 8, r8, 1), rsi);
                } else {
                    a.shl(rcx, 1);
                    a.alu(Alu::Or, rsi, rcx);
                    a.shl(rsi, 32);
                    a.alu(Alu::Or, rsi, rdx);
                    a.store(ex(offsetof(ExtState, polls), rbp), rsi);
                }
                a.inc(rbp);
                a.alu(Alu::Cmp, rbp, r13);
                a.jcc(CC::B, row);
            }
            set_deadline(r15);
            const Asm::Label again = a.here(), left = a.label(), translate = a.label(), none = a.label();
            a.call(now_ms);
            a.load(r8, ex(offsetof(ExtState, deadline)));
            a.alu(Alu::Sub, r8, rax);
            a.jcc(CC::NS, left);
            a.imm(r8, 0);
            a.bind(left);
            if (win) {
                a.lea(rcx, ex(offsetof(ExtState, polls)));
                a.mov(rdx, r13);
                ws2(kWs2Poll);
                a.normalize_rax(ScalarTy::I32);
            } else {
                a.lea(rdi, ex(offsetof(ExtState, polls)));
                a.mov(rsi, r13);
                a.mov(rdx, r8);
                sys(7);
                a.alu(Alu::Cmp, rax, -4);
                a.jcc(CC::E, again);
            }
            a.test(rax, rax);
            a.jcc(CC::S, fail);
            a.imm(r12, 0);
            a.imm(rbp, 0);
            a.bind(translate);  // r8 = events, r9 = revents, rdx = the event word
            if (win) {
                a.mov(rcx, rbp);
                a.shl(rcx, 4);
                a.load16(r8, ex(offsetof(ExtState, polls) + 8, rcx, 1));
                a.load16(r9, ex(offsetof(ExtState, polls) + 10, rcx, 1));
            } else {
                a.load16(r8, ex(offsetof(ExtState, polls) + 4, rbp));
                a.load16(r9, ex(offsetof(ExtState, polls) + 6, rbp));
            }
            a.imm(rdx, 0);
            for (const auto& [mask, bit] : {std::pair{win ? kIn : kLinuxIn, int32_t(kNetPollRead)}, std::pair{win ? 0x10 : 4, int32_t(kNetPollWrite)},
                                            std::pair{win ? kErr : kLinuxErr, int32_t(kNetPollErr)}}) {
                a.mov(rax, rdx);
                a.alu(Alu::Or, rax, bit);
                a.test_imm(r9, mask);
                a.cmov(CC::NE, rdx, rax);
            }
            const Asm::Label stored = a.label();
            a.test_imm(r9, win ? kHup : kLinuxHup);
            a.jcc(CC::E, stored);
            a.alu(Alu::Or, rdx, int32_t(kNetPollHup));
            a.test_imm(r8, win ? kIn : kLinuxIn);  // the end of the stream is there to be read
            a.jcc(CC::E, stored);
            a.alu(Alu::Or, rdx, int32_t(kNetPollRead));
            a.bind(stored);
            a.store(M{r14, 0, rbp, 8}, rdx);
            a.test(rdx, rdx);
            a.jcc(CC::E, none);
            a.inc(r12);
            a.bind(none);
            a.inc(rbp);
            a.alu(Alu::Cmp, rbp, r13);
            a.jcc(CC::B, translate);
            a.mov(rax, r12);
            a.jmp(leave);
        }
        if (has(kOpNetResolve)) {  // (host, host_len, ips: u64[max], max) -> addresses stored (0: the name does not exist or has none)
            constexpr int32_t kLoopback = 0x7F000001;
            const Asm::Label not_literal = a.label(), one = a.label(), done = a.label(), name = a.label();
            const M host = ex(offsetof(ExtState, names));                // the NUL-terminated private copy
            const auto host_at = [&](Reg i, int32_t d = 0) { return M{host.base, host.disp + d, i, 1}; };
            const auto blank = [&](Asm::Label to) {                      // rax is a blank
                for (const char ch : {' ', '\t', '\r'}) {
                    a.alu(Alu::Cmp, rax, ch);
                    a.jcc(CC::E, to);
                }
            };
            const auto add_ip = [&] {                                    // rax joins the r12 addresses of ips (clobbers rcx)
                const Asm::Label loop = a.label(), put = a.label(), skip = a.label();
                a.alu(Alu::Cmp, r12, r15);
                a.jcc(CC::AE, skip);
                a.imm(rcx, 0);
                a.bind(loop);
                a.alu(Alu::Cmp, rcx, r12);
                a.jcc(CC::AE, put);
                a.alu(Alu::Cmp, rax, M{r14, 0, rcx, 8});
                a.jcc(CC::E, skip);
                a.inc(rcx);
                a.jmp(loop);
                a.bind(put);
                a.store(M{r14, 0, r12, 8}, rax);
                a.inc(r12);
                a.bind(skip);
            };
            a.bind(xh[kOpNetResolve]);
            check_buffer(r12, r13, false);
            a.mov(rcx, r15);
            a.shr(rcx, 61);
            a.jcc(CC::NE, fail_as(kErrBufferBounds));
            a.mov(rcx, r15);
            a.shl(rcx, 3);
            check_buffer(r14, rcx, true);
            a.lea(rax, M{r13, -1});
            a.alu(Alu::Cmp, rax, int32_t(kNetResolveHostMax - 1));
            a.jcc(CC::A, fail_as(kErrInvalidArg));  // Phase 4.7.5: the host's cap.bad_host
            a.lea(rdi, host);
            a.mov(rsi, r12);
            a.mov(rcx, r13);
            a.rep_movsb();
            a.imm(rax, 0);
            a.store8(M{rdi, 0}, rax);
            a.imm(r12, 0);  // the number of addresses
            a.lea(rsi, host);
            a.call(parse_ip);
            a.alu(Alu::Cmp, rax, -1);
            a.jcc(CC::E, not_literal);
            a.cmp8(M{rsi, 0}, 0);
            a.jcc(CC::E, one);
            const Asm::Label loopback = a.label();
            a.bind(not_literal);  // Phase 4.7.5B: "localhost" / "localhost." in any ASCII case (the host's is_localhost)
            a.load(rax, host);
            a.imm(rcx, 0x2020202020202020ull);  // to lower case: only letters reach these letters
            a.alu(Alu::Or, rax, rcx);
            a.imm(rcx, 0x736F686C61636F6Cull);  // "localhos"
            a.alu(Alu::Cmp, rax, rcx);
            a.jcc(CC::NE, name);
            a.load32(rax, M{host.base, host.disp + 8});
            a.alu(Alu::And, rax, 0xFFFF);
            a.alu(Alu::Or, rax, 0x20);
            a.alu(Alu::Cmp, rax, 't');           // "t\0"
            a.jcc(CC::E, loopback);
            a.load32(rax, M{host.base, host.disp + 8});
            a.alu(Alu::And, rax, 0xFFFFFF);
            a.alu(Alu::Or, rax, 0x20);
            a.alu(Alu::Cmp, rax, 0x2E74);        // "t.\0"
            a.jcc(CC::NE, name);
            a.bind(loopback);
            a.imm(rax, kLoopback);
            a.bind(one);
            if (policy.net_loopback_only || cfg.dynamic_policy) {  // "localhost" and "127.0.0.1", nothing else
                const Asm::Label any = unless_policy(2);
                a.imm(rcx, kLoopback);
                a.alu(Alu::Cmp, rax, rcx);
                a.jcc(CC::NE, fail_as(kErrSandboxDenied));
                a.bind(any);
            }
            add_ip();
            a.jmp(done);
            a.bind(name);
            if (cfg.dynamic_policy) {  // Phase 4.8.5B: a name is resolved unless flag 2 of the block is set
                a.test8(Sym::Ro, cfg.ro_policy + uint32_t(offsetof(ExePolicyBlock, flags)), 2);
                a.jcc(CC::NE, fail_as(kErrSandboxDenied));
            }
            if (policy.net_loopback_only) {
                a.jmp(fail_as(kErrSandboxDenied));
            } else {
                const Asm::Label bad_host = fail_as(kErrInvalidArg);  // the rules of host_name_ok: the host's cap.bad_host
                {  // the rules of host_name_ok (jot_cap_sys.hpp): rcx = position, r8 = bytes of the label, r9 = it is all digits so far,
                   // r10 = it starts with 0x, r11 = the previous byte
                    const Asm::Label loop = a.label(), dot = a.label(), inside = a.label(), next = a.label(), end = a.label();
                    a.imm(rcx, 0);
                    a.imm(r8, 0);
                    a.bind(loop);
                    a.load8(rax, host_at(rcx));
                    a.test32(rax, rax);
                    a.jcc(CC::E, end);
                    a.alu(Alu::Cmp, rax, '.');
                    a.jcc(CC::E, dot);
                    a.test(r8, r8);
                    a.jcc(CC::NE, inside);
                    a.imm(r9, 1);
                    a.imm(r10, 0);
                    a.bind(inside);
                    a.lea(rdx, M{rax, -'0'});
                    a.alu(Alu::Cmp, rdx, 9);
                    a.jcc(CC::BE, next);
                    a.imm(r9, 0);
                    a.alu(Alu::Cmp, rax, '-');
                    a.jcc(CC::E, next);
                    a.alu(Alu::Cmp, rax, '_');
                    a.jcc(CC::E, next);
                    a.lea(rdx, M{rax, 0});
                    a.alu(Alu::Or, rdx, 0x20);
                    a.alu(Alu::Sub, rdx, 'a');
                    a.alu(Alu::Cmp, rdx, 25);
                    a.jcc(CC::A, bad_host);
                    a.alu(Alu::Cmp, rdx, 'x' - 'a');
                    a.jcc(CC::NE, next);
                    a.alu(Alu::Cmp, r8, 1);
                    a.jcc(CC::NE, next);
                    a.alu(Alu::Cmp, r11, '0');
                    a.jcc(CC::NE, next);
                    a.imm(r10, 1);
                    a.bind(next);
                    a.mov(r11, rax);
                    a.inc(r8);
                    a.alu(Alu::Cmp, r8, 63);
                    a.jcc(CC::A, bad_host);
                    a.inc(rcx);
                    a.jmp(loop);
                    a.bind(dot);
                    a.test(r8, r8);
                    a.jcc(CC::E, bad_host);
                    a.inc(rcx);
                    a.load8(rax, host_at(rcx));
                    a.test32(rax, rax);
                    a.jcc(CC::E, end);  // the dot of an absolute name
                    a.imm(r8, 0);
                    a.jmp(loop);
                    a.bind(end);
                    a.test(r8, r8);
                    a.jcc(CC::E, bad_host);
                    a.alu(Alu::Or, r9, r10);
                    a.jcc(CC::NE, bad_host);  // some resolvers read a last label like these as an address
                }
                a.test(r15, r15);  // Phase 4.7.5B: no room for an address (max == 0): no lookup and no question, 0 found
                a.jcc(CC::E, done);
                if (win) {
                    const Asm::Label found = a.label(), node = a.label(), skip = a.label(), end = a.label();
                    need_ws2 = true;
                    a.call(ws2_ready);
                    a.test32(rax, rax);
                    a.jcc(CC::E, bad_host);
                    for (size_t q = 0; q < 48; q += 8) a.store_imm(ex(offsetof(ExtState, stat) + q), q == 8 ? 1 : 0);  // SOCK_STREAM
                    a.imm(rax, 2);
                    a.store32(ex(offsetof(ExtState, stat) + 4), rax);  // AF_INET
                    a.store_imm(ex(offsetof(ExtState, tmp)), 0);
                    a.lea(rcx, host);
                    a.imm(rdx, 0);
                    a.lea(r8, ex(offsetof(ExtState, stat)));
                    a.lea(r9, ex(offsetof(ExtState, tmp)));
                    ws2(kWs2Getaddrinfo);
                    a.mov32(rax, rax);
                    a.test32(rax, rax);
                    a.jcc(CC::E, found);
                    a.alu(Alu::Cmp, rax, 11001);  // WSAHOST_NOT_FOUND
                    a.jcc(CC::E, done);
                    a.alu(Alu::Cmp, rax, 11004);  // WSANO_DATA
                    a.jcc(CC::E, done);
                    a.jmp(fail);
                    a.bind(found);
                    a.load(rbp, ex(offsetof(ExtState, tmp)));
                    a.bind(node);  // ADDRINFOA {flags, family, type, protocol, u64 addrlen, canonname, addr, next}
                    a.test(rbp, rbp);
                    a.jcc(CC::E, end);
                    a.load32(rax, M{rbp, 4});
                    a.alu(Alu::Cmp, rax, 2);
                    a.jcc(CC::NE, skip);
                    a.load(rax, M{rbp, 16});
                    a.alu(Alu::Cmp, rax, 16);
                    a.jcc(CC::B, skip);
                    a.load(rsi, M{rbp, 32});
                    a.load32(rax, M{rsi, 4});
                    a.bswap32(rax);
                    add_ip();
                    a.bind(skip);
                    a.load(rbp, M{rbp, 40});
                    a.jmp(node);
                    a.bind(end);
                    a.load(rcx, ex(offsetof(ExtState, tmp)));
                    ws2(kWs2Freeaddrinfo);
                } else {
                    // /etc/hosts, then one question to each server of /etc/resolv.conf (at most 3, twice, 5 s each) over UDP
                    constexpr int32_t kQuery = kL2, kTry = kL3, kReply = kL4;
                    constexpr size_t kQ = offsetof(ExtState, find), kR = offsetof(ExtState, dents), kSrv = offsetof(ExtState, dns_servers);
                    const Asm::Label hosts_file = a.label(), resolv_file = a.label(), ask = a.label();
                    const auto open_text = [&](Asm::Label file, Asm::Label missing) {
                        a.imm(rdi, uint64_t(int64_t(-100)));
                        a.lea(rsi, file);
                        a.imm(rdx, 0x80900);  // O_RDONLY | O_CLOEXEC | O_NOCTTY | O_NONBLOCK
                        a.imm(r10, 0);
                        sys(257);
                        a.test(rax, rax);
                        a.jcc(CC::S, missing);
                        a.mov(rbp, rax);
                        a.store_imm(ex(offsetof(ExtState, text_at)), 0);
                        a.store_imm(ex(offsetof(ExtState, text_end)), 0);
                    };
                    const auto skip_blanks = [&] {  // rsi = the next byte that is no blank, also in rax
                        const Asm::Label loop = a.label(), step = a.label(), out = a.label();
                        a.bind(loop);
                        a.load8(rax, M{rsi, 0});
                        blank(step);
                        a.jmp(out);
                        a.bind(step);
                        a.inc(rsi);
                        a.jmp(loop);
                        a.bind(out);
                    };
                    {
                        const Asm::Label line = a.label(), eof = a.label(), token = a.label(), cmp = a.label(), end = a.label(), same = a.label(),
                                         other = a.label(), match = a.label(), servers = a.label();
                        open_text(hosts_file, servers);
                        a.bind(line);
                        a.call(next_line);
                        a.test(rax, rax);
                        a.jcc(CC::E, eof);
                        a.mov(rsi, rax);
                        skip_blanks();
                        a.call(parse_ip);
                        a.alu(Alu::Cmp, rax, -1);
                        a.jcc(CC::E, line);
                        a.mov(r13, rax);
                        a.load8(rax, M{rsi, 0});
                        blank(token);
                        a.jmp(line);
                        a.bind(token);
                        skip_blanks();
                        a.test32(rax, rax);
                        a.jcc(CC::E, line);
                        a.alu(Alu::Cmp, rax, '#');
                        a.jcc(CC::E, line);
                        a.imm(rcx, 0);
                        a.bind(cmp);  // the word at rsi against the host name, without regard to ASCII case and a final dot
                        a.load8(rax, M{rsi, 0, rcx, 1});
                        a.load8(rdx, host_at(rcx));
                        a.test32(rax, rax);
                        a.jcc(CC::E, end);
                        a.alu(Alu::Cmp, rax, '#');
                        a.jcc(CC::E, end);
                        blank(end);
                        a.alu(Alu::Cmp, rax, rdx);
                        a.jcc(CC::E, same);
                        a.mov(r8, rax);
                        a.alu(Alu::Xor, r8, rdx);
                        a.alu(Alu::Cmp, r8, 0x20);
                        a.jcc(CC::NE, other);
                        a.alu(Alu::Or, rdx, 0x20);
                        a.alu(Alu::Sub, rdx, 'a');
                        a.alu(Alu::Cmp, rdx, 25);
                        a.jcc(CC::A, other);
                        a.bind(same);
                        a.inc(rcx);
                        a.jmp(cmp);
                        a.bind(end);
                        a.test32(rdx, rdx);
                        a.jcc(CC::E, match);
                        a.alu(Alu::Cmp, rdx, '.');
                        a.jcc(CC::NE, other);
                        a.load8(rdx, host_at(rcx, 1));
                        a.test32(rdx, rdx);
                        a.jcc(CC::NE, other);
                        a.bind(match);
                        a.mov(rax, r13);
                        add_ip();
                        a.jmp(line);
                        a.bind(other);  // to the end of the word
                        a.load8(rax, M{rsi, 0});
                        a.test32(rax, rax);
                        a.jcc(CC::E, token);
                        a.alu(Alu::Cmp, rax, '#');
                        a.jcc(CC::E, token);
                        blank(token);
                        a.inc(rsi);
                        a.jmp(other);
                        a.bind(eof);
                        close_handle(false);
                        a.test(r12, r12);
                        a.jcc(CC::NE, done);
                        a.bind(servers);
                    }
                    {
                        const Asm::Label line = a.label(), eof = a.label(), value = a.label(), valid = a.label(), none = a.label();
                        a.store_imm(ex(kSrv + 24), 0);
                        open_text(resolv_file, none);
                        a.bind(line);
                        a.call(next_line);
                        a.test(rax, rax);
                        a.jcc(CC::E, eof);
                        a.mov(rsi, rax);
                        skip_blanks();  // Phase 4.7.5B: "  nameserver ..." as resolv(5) reads it
                        a.load(rax, M{rsi, 0});
                        a.imm(rcx, 0x76726573656D616Eull);  // "nameserv"
                        a.alu(Alu::Cmp, rax, rcx);
                        a.jcc(CC::NE, line);
                        a.load16(rax, M{rsi, 8});
                        a.alu(Alu::Cmp, rax, 0x7265);  // "er"
                        a.jcc(CC::NE, line);
                        a.lea(rsi, M{rsi, 10});
                        a.load8(rax, M{rsi, 0});
                        blank(value);
                        a.jmp(line);
                        a.bind(value);
                        skip_blanks();
                        a.call(parse_ip);
                        a.alu(Alu::Cmp, rax, -1);
                        a.jcc(CC::E, line);
                        a.mov(r13, rax);
                        a.load8(rax, M{rsi, 0});
                        a.test32(rax, rax);
                        a.jcc(CC::E, valid);
                        a.alu(Alu::Cmp, rax, '#');  // Phase 4.7.5B: "nameserver 10.0.0.1# note" / "...;note"
                        a.jcc(CC::E, valid);
                        a.alu(Alu::Cmp, rax, ';');
                        a.jcc(CC::E, valid);
                        blank(valid);
                        a.jmp(line);
                        a.bind(valid);
                        a.load(rcx, ex(kSrv + 24));
                        a.alu(Alu::Cmp, rcx, 3);
                        a.jcc(CC::AE, line);
                        a.store(ex(kSrv, rcx), r13);
                        a.inc(rcx);
                        a.store(ex(kSrv + 24), rcx);
                        a.jmp(line);
                        a.bind(eof);
                        close_handle(false);
                        a.bind(none);
                        a.load(rcx, ex(kSrv + 24));
                        a.test(rcx, rcx);
                        a.jcc(CC::NE, ask);
                        a.store_imm(ex(kSrv), kLoopback);  // the default of resolv.conf(5)
                        a.store_imm(ex(kSrv + 24), 1);
                        a.bind(ask);
                    }
                    {  // the question {id, RD, 1 question}, the name as labels, type A, class IN
                        const Asm::Label label = a.label(), ch = a.label(), sep = a.label();
                        a.imm(rax, 0x0000010000010000ull);
                        a.store(ex(kQ), rax);
                        a.store_imm(ex(kQ + 8), 0);
                        a.lea(rsi, host);
                        a.lea(rdi, ex(kQ + 12));
                        a.bind(label);
                        a.mov(r8, rdi);
                        a.inc(rdi);
                        a.bind(ch);
                        a.load8(rax, M{rsi, 0});
                        a.test32(rax, rax);
                        a.jcc(CC::E, sep);
                        a.inc(rsi);
                        a.alu(Alu::Cmp, rax, '.');
                        a.jcc(CC::E, sep);
                        a.store8(M{rdi, 0}, rax);
                        a.inc(rdi);
                        a.jmp(ch);
                        a.bind(sep);
                        a.lea(rax, M{rdi, -1});
                        a.alu(Alu::Sub, rax, r8);
                        a.store8(M{r8, 0}, rax);
                        a.cmp8(M{rsi, 0}, 0);
                        a.jcc(CC::NE, label);
                        a.imm(rax, 0);
                        a.store8(M{rdi, 0}, rax);
                        a.imm(rax, 0x01000100);
                        a.store32(M{rdi, 1}, rax);
                        a.lea(rax, ex(kQ));
                        a.alu(Alu::Sub, rdi, rax);
                        a.alu(Alu::Add, rdi, 5);
                        a.store(M{rsp, kQuery}, rdi);
                        a.store_imm(M{rsp, kTry}, 0);
                    }
                    const Asm::Label attempt = a.here(), first = a.label(), seeded = a.label(), give_up = a.label(), receive = a.label(),
                                     reply = a.label(), cmp = a.label(), rr = a.label(), nm = a.label(), ptr = a.label(),
                                     nul = a.label(), skip = a.label(), parsed = a.label(), same_byte = a.label();
                    a.load(rcx, M{rsp, kTry});
                    a.load(rdx, ex(kSrv + 24));
                    a.lea(rax, M{rdx, 0, rdx, 1});
                    a.alu(Alu::Cmp, rcx, rax);
                    a.jcc(CC::AE, fail);
                    a.lea(rax, M{rcx, 1});
                    a.store(M{rsp, kTry}, rax);
                    a.alu(Alu::Cmp, rcx, rdx);
                    a.jcc(CC::B, first);
                    a.alu(Alu::Sub, rcx, rdx);
                    a.bind(first);
                    a.load(r13, ex(kSrv, rcx));
                    a.lea(rdi, ex(offsetof(ExtState, tmp)));  // a new random ID for every question
                    a.imm(rsi, 2);
                    a.imm(rdx, 0);
                    sys(318);
                    a.alu(Alu::Cmp, rax, 2);
                    a.jcc(CC::E, seeded);
                    a.imm(rdi, 1);
                    a.lea(rsi, ex(offsetof(ExtState, ts)));
                    sys(228);
                    a.load(rax, ex(offsetof(ExtState, ts) + 8));
                    a.shr(rax, 4);
                    a.store(ex(offsetof(ExtState, tmp)), rax);
                    a.bind(seeded);
                    a.load16(rax, ex(offsetof(ExtState, tmp)));
                    a.store16(ex(kQ), rax);
                    a.imm(rdx, 53);
                    build_sa(r13, rdx);
                    new_sock(2);
                    a.mov(rdi, rbp);
                    a.lea(rsi, ex(offsetof(ExtState, sa)));
                    a.imm(rdx, 16);
                    sys(42);  // connect: datagrams from anybody else are not delivered
                    a.test(rax, rax);
                    a.jcc(CC::NE, give_up);
                    a.mov(rdi, rbp);
                    a.lea(rsi, ex(kQ));
                    a.load(rdx, M{rsp, kQuery});
                    a.imm(r10, 0x4000);  // MSG_NOSIGNAL
                    a.imm(r8, 0);
                    a.imm(r9, 0);
                    sys(44);
                    a.alu(Alu::Cmp, rax, M{rsp, kQuery});
                    a.jcc(CC::NE, give_up);
                    a.imm(r13, 5000);
                    set_deadline(r13);
                    a.bind(receive);
                    wait_for(false);
                    a.jcc(CC::LE, give_up);
                    a.mov(rdi, rbp);
                    a.lea(rsi, ex(kR));
                    a.imm(rdx, 4096);
                    a.imm(r10, 0);
                    a.imm(r8, 0);
                    a.imm(r9, 0);
                    sys(45);
                    a.test(rax, rax);
                    a.jcc(CC::NS, reply);
                    retry(receive, false);
                    a.bind(give_up);
                    close_sock();
                    a.jmp(attempt);
                    a.bind(reply);  // it must carry the ID and repeat the question
                    a.store(M{rsp, kReply}, rax);
                    a.load(rdx, M{rsp, kQuery});
                    a.alu(Alu::Cmp, rax, rdx);
                    a.jcc(CC::B, receive);
                    a.load16(rax, ex(kR));
                    a.load16(rcx, ex(kQ));
                    a.alu(Alu::Cmp, rax, rcx);
                    a.jcc(CC::NE, receive);
                    a.load8(rax, ex(kR + 2));
                    a.test_imm(rax, 0x80);  // QR
                    a.jcc(CC::E, receive);
                    a.load16(rax, ex(kR + 4));
                    a.alu(Alu::Cmp, rax, 0x100);
                    a.jcc(CC::NE, receive);
                    a.imm(rcx, 12);
                    a.bind(cmp);  // Phase 4.7.5B: the echoed question without regard to ASCII case (servers may use 0x20 mixed case)
                    a.load8(rax, ex(kR, rcx, 1));
                    a.load8(rsi, ex(kQ, rcx, 1));
                    a.alu(Alu::Cmp, rax, rsi);
                    a.jcc(CC::E, same_byte);
                    a.alu(Alu::Xor, rsi, rax);
                    a.alu(Alu::Cmp, rsi, 0x20);
                    a.jcc(CC::NE, receive);
                    a.alu(Alu::Or, rax, 0x20);
                    a.alu(Alu::Sub, rax, 'a');
                    a.alu(Alu::Cmp, rax, 25);
                    a.jcc(CC::A, receive);
                    a.bind(same_byte);
                    a.inc(rcx);
                    a.alu(Alu::Cmp, rcx, rdx);
                    a.jcc(CC::B, cmp);
                    close_sock();
                    a.imm(r12, 0);             // nothing of an earlier reply that was cut off
                    a.load8(rax, ex(kR + 3));
                    a.alu(Alu::And, rax, 15);  // RCODE
                    a.alu(Alu::Cmp, rax, 3);
                    a.jcc(CC::E, done);        // NXDOMAIN
                    a.test(rax, rax);
                    a.jcc(CC::NE, attempt);
                    a.lea(r8, ex(kR));
                    a.load(r9, M{rsp, kQuery});
                    a.load(r11, M{rsp, kReply});
                    a.load8(r10, M{r8, 6});
                    a.shl(r10, 8);
                    a.load8(rax, M{r8, 7});
                    a.alu(Alu::Or, r10, rax);
                    a.bind(rr);                // answer records: a name, {type, class, ttl, u16 length}, data
                    a.test(r10, r10);
                    a.jcc(CC::E, parsed);
                    a.dec(r10);
                    a.bind(nm);
                    a.alu(Alu::Cmp, r9, r11);
                    a.jcc(CC::AE, attempt);
                    a.load8(rax, M{r8, 0, r9, 1});
                    a.test32(rax, rax);
                    a.jcc(CC::E, nul);
                    a.alu(Alu::Cmp, rax, 0xC0);
                    a.jcc(CC::AE, ptr);
                    a.alu(Alu::Cmp, rax, 63);
                    a.jcc(CC::A, attempt);
                    a.lea(r9, M{r9, 1, rax, 1});
                    a.jmp(nm);
                    a.bind(ptr);
                    a.inc(r9);
                    a.bind(nul);
                    a.inc(r9);
                    a.lea(rcx, M{r9, 10});
                    a.alu(Alu::Cmp, rcx, r11);
                    a.jcc(CC::A, attempt);
                    a.load32(rdx, M{r8, 0, r9, 1});
                    a.load8(rsi, M{r8, 8, r9, 1});
                    a.shl(rsi, 8);
                    a.load8(rax, M{r8, 9, r9, 1});
                    a.alu(Alu::Or, rsi, rax);
                    a.mov(r9, rcx);
                    a.lea(rdi, M{r9, 0, rsi, 1});
                    a.alu(Alu::Cmp, rdi, r11);
                    a.jcc(CC::A, attempt);
                    a.alu(Alu::Cmp, rdx, 0x01000100);
                    a.jcc(CC::NE, skip);
                    a.alu(Alu::Cmp, rsi, 4);
                    a.jcc(CC::NE, skip);
                    a.load32(rax, M{r8, 0, r9, 1});
                    a.bswap32(rax);
                    add_ip();
                    a.bind(skip);
                    a.mov(r9, rdi);
                    a.jmp(rr);
                    a.bind(parsed);
                    a.test(r12, r12);
                    a.jcc(CC::NE, done);
                    a.load8(rax, ex(kR + 2));
                    a.test_imm(rax, 2);        // TC: an empty reply that was cut off says nothing
                    a.jcc(CC::NE, attempt);
                    a.jmp(done);
                    a.bind(hosts_file);
                    a.bytes(std::string_view("/etc/hosts\0", 11));
                    a.bind(resolv_file);
                    a.bytes(std::string_view("/etc/resolv.conf\0", 17));
                }
            }
            a.bind(done);
            a.mov(rax, r12);
            a.jmp(leave);
        }
        if (has(kOpTtyMode)) {  // (1 raw | 0 restore) -> 1 the terminal was switched, 0 no terminal (or nothing to restore)
            const Asm::Label raw = a.label(), none = a.label(), saved = a.label(), no_out = a.label();
            a.bind(xh[kOpTtyMode]);
            a.alu(Alu::Cmp, r12, 1);
            a.jcc(CC::A, fail_as(kErrInvalidArg));  // Phase 4.7 review: a mode outside {0, 1} (host: cap.bad_flags)
            a.jcc(CC::E, raw);
            emit_tty_restore(a, os, L.ext_at);
            a.jmp(leave);
            a.bind(raw);
            if (win) {
                need_fn(kSysGetConsoleMode, fail);
                need_fn(kSysSetConsoleMode, fail);
                a.store_imm(M{rsp, kLocal0}, 0);
                a.store_imm(M{rsp, kLocal1}, 0);
                a.imm(rcx, uint32_t(-10));
                a.call_iat(kGetStdHandle);
                a.mov(rbp, rax);
                a.mov(rcx, rbp);
                a.lea(rdx, M{rsp, kLocal0});
                call_sys(kSysGetConsoleMode);
                a.test32(rax, rax);
                a.jcc(CC::E, none);
                a.imm(rcx, uint32_t(-11));
                a.call_iat(kGetStdHandle);
                a.mov(r13, rax);
                a.mov(rcx, r13);
                a.lea(rdx, M{rsp, kLocal1});
                call_sys(kSysGetConsoleMode);
                a.test32(rax, rax);
                a.jcc(CC::NE, no_out);
                a.imm(r13, 0);  // stdout is no console
                a.bind(no_out);
                a.load(rax, ex(offsetof(ExtState, tty_saved)));
                a.test(rax, rax);
                a.jcc(CC::NE, saved);
                a.store_imm(ex(offsetof(ExtState, tty_saved)), 1);
                a.store(ex(offsetof(ExtState, tty_in)), rbp);
                a.load(rax, M{rsp, kLocal0});
                a.store(ex(offsetof(ExtState, tty_in) + 8), rax);
                a.store(ex(offsetof(ExtState, tty_out)), r13);
                a.load(rax, M{rsp, kLocal1});
                a.store(ex(offsetof(ExtState, tty_out) + 8), rax);
                a.bind(saved);
                a.mov(rcx, rbp);
                a.load(rdx, M{rsp, kLocal0});
                a.alu(Alu::And, rdx, ~7);      // ENABLE_PROCESSED_INPUT | ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT
                a.alu(Alu::Or, rdx, 0x200);    // ENABLE_VIRTUAL_TERMINAL_INPUT
                call_sys(kSysSetConsoleMode);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
                const Asm::Label switched = a.label();
                a.test(r13, r13);
                a.jcc(CC::E, switched);
                a.mov(rcx, r13);
                a.load(rdx, M{rsp, kLocal1});
                a.alu(Alu::Or, rdx, 5);        // ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING
                call_sys(kSysSetConsoleMode);
                a.test32(rax, rax);
                a.jcc(CC::NE, switched);
                a.load_teb_last_error(r13);    // Phase 4.7.5B: a partial switch is rolled back (the host's TtyState::raw),
                a.mov(rcx, rbp);               // keeping the error of the failed call
                a.load(rdx, M{rsp, kLocal0});
                call_sys(kSysSetConsoleMode);
                a.store_teb_last_error(r13);
                a.jmp(fail);
                a.bind(switched);
            } else {
                constexpr size_t kT = offsetof(ExtState, tty_termios) + 40;  // {iflag, oflag, cflag, lflag, u8 line, u8 cc[19]}
                a.imm(rdi, 0);
                a.imm(rsi, 0x5401);  // TCGETS
                a.lea(rdx, ex(kT));
                sys(16);             // ioctl
                a.test(rax, rax);
                a.jcc(CC::NE, none);
                a.load(rax, ex(offsetof(ExtState, tty_saved)));
                a.test(rax, rax);
                a.jcc(CC::NE, saved);
                for (size_t q = 0; q < 40; q += 8) {
                    a.load(rax, ex(kT + q));
                    a.store(ex(kT + q - 40), rax);
                }
                a.store_imm(ex(offsetof(ExtState, tty_saved)), 1);
                a.bind(saved);
                a.load32(rax, ex(kT));
                a.alu(Alu::And, rax, ~0x5EB);   // IGNBRK | BRKINT | PARMRK | ISTRIP | INLCR | IGNCR | ICRNL | IXON
                a.store32(ex(kT), rax);
                a.load32(rax, ex(kT + 12));
                a.alu(Alu::And, rax, ~0x804B);  // ISIG | ICANON | ECHO | ECHONL | IEXTEN
                a.store32(ex(kT + 12), rax);
                a.imm(rax, 0);
                a.store8(ex(kT + 17 + 5), rax);  // VTIME
                a.imm(rax, 1);
                a.store8(ex(kT + 17 + 6), rax);  // VMIN
                a.imm(rdi, 0);
                a.imm(rsi, 0x5402);  // TCSETS
                a.lea(rdx, ex(kT));
                sys(16);
                a.test(rax, rax);
                a.jcc(CC::NE, fail);
            }
            a.imm(rax, 1);
            a.jmp(leave);
            a.bind(none);
            a.imm(rax, 0);
            a.jmp(leave);
        }
        if (has(kOpTtyReadKey)) {  // (timeout_ms) -> byte | UINT64_MAX - 1 timeout
            const Asm::Label again = a.label(), timeout = a.label(), got = a.label();
            a.bind(xh[kOpTtyReadKey]);
            a.imm(r13, 1);
            check_bytes(r13);
            set_deadline(r12);
            if (win) {
                const Asm::Label pop = a.label(), left = a.label(), stream = a.label(), read = a.label(), wait = a.label(), low = a.label(),
                                 plain = a.label(), alone = a.label(), more = a.label(), lead = a.label(), ascii = a.label();
                for (const uint32_t k : {kSysGetConsoleMode, kSysWaitForSingleObject, kSysGetNumberOfConsoleInputEvents, kSysReadConsoleInputW,
                                         kSysPeekNamedPipe}) {
                    need_fn(k, fail);
                }
                a.imm(rcx, uint32_t(-10));
                a.call_iat(kGetStdHandle);
                a.mov(rbp, rax);
                a.bind(again);
                a.load(rcx, ex(offsetof(ExtState, tty_npending)));
                a.test(rcx, rcx);
                a.jcc(CC::NE, pop);
                a.call(now_ms);
                a.load(r13, ex(offsetof(ExtState, deadline)));  // r13 = the milliseconds left
                a.alu(Alu::Sub, r13, rax);
                a.jcc(CC::NS, left);
                a.imm(r13, 0);
                a.bind(left);
                a.mov(rcx, rbp);
                a.lea(rdx, M{rsp, kLocal0});
                call_sys(kSysGetConsoleMode);
                a.test32(rax, rax);
                a.jcc(CC::E, stream);
                a.mov(rcx, rbp);
                a.mov(rdx, r13);
                call_sys(kSysWaitForSingleObject);
                a.mov32(rax, rax);
                a.alu(Alu::Cmp, rax, 0x102);  // WAIT_TIMEOUT
                a.jcc(CC::E, timeout);
                a.test32(rax, rax);
                a.jcc(CC::NE, fail);
                a.store_imm(M{rsp, kLocal1}, 0);
                a.mov(rcx, rbp);
                a.lea(rdx, M{rsp, kLocal1});
                call_sys(kSysGetNumberOfConsoleInputEvents);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
                a.load32(rax, M{rsp, kLocal1});
                a.test32(rax, rax);
                a.jcc(CC::E, wait);
                a.mov(rcx, rbp);
                a.lea(rdx, ex(offsetof(ExtState, stat)));  // INPUT_RECORD
                a.imm(r8, 1);
                a.lea(r9, M{rsp, kLocal1});
                call_sys(kSysReadConsoleInputW);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
                a.load16(rax, ex(offsetof(ExtState, stat)));
                a.alu(Alu::Cmp, rax, 1);  // KEY_EVENT
                a.jcc(CC::NE, again);
                a.load32(rax, ex(offsetof(ExtState, stat) + 4));  // bKeyDown
                a.test32(rax, rax);
                a.jcc(CC::E, again);
                a.load16(rax, ex(offsetof(ExtState, stat) + 14));  // uChar
                a.test32(rax, rax);
                a.jcc(CC::E, again);
                a.lea(rcx, M{rax, -0xD800});
                a.alu(Alu::Cmp, rcx, 0x3FF);
                a.jcc(CC::A, low);
                a.store(ex(offsetof(ExtState, tty_high)), rax);
                a.jmp(again);
                a.bind(low);
                a.lea(rcx, M{rax, -0xDC00});
                a.alu(Alu::Cmp, rcx, 0x3FF);
                a.jcc(CC::A, plain);
                a.load(rax, ex(offsetof(ExtState, tty_high)));
                a.test(rax, rax);
                a.jcc(CC::E, alone);
                a.alu(Alu::Sub, rax, 0xD800);
                a.shl(rax, 10);
                a.lea(rax, M{rax, 0x10000, rcx, 1});
                a.jmp(plain);
                a.bind(alone);
                a.imm(rax, 0xFFFD);
                a.bind(plain);  // rax = the code point; rdx collects its UTF-8 bytes from the last to the first, rcx counts them
                a.store_imm(ex(offsetof(ExtState, tty_high)), 0);
                a.imm(rcx, 1);
                a.mov(rdx, rax);
                a.alu(Alu::Cmp, rax, 0x80);
                a.jcc(CC::B, ascii);
                a.imm(rdx, 0);
                a.imm(r8, 0x1F);  // the largest value the lead byte can hold
                a.bind(more);
                a.shl(rdx, 8);
                a.mov(r9, rax);
                a.alu(Alu::And, r9, 0x3F);
                a.alu(Alu::Or, r9, 0x80);
                a.alu(Alu::Or, rdx, r9);
                a.shr(rax, 6);
                a.inc(rcx);
                a.alu(Alu::Cmp, rax, r8);
                a.jcc(CC::BE, lead);
                a.shr(r8, 1);
                a.jmp(more);
                a.bind(lead);
                a.shl(rdx, 8);
                a.imm(r9, 0xFE);
                a.alu(Alu::Sub, r9, r8);
                a.alu(Alu::Sub, r9, r8);
                a.alu(Alu::Or, rax, r9);
                a.alu(Alu::Or, rdx, rax);
                a.bind(ascii);
                a.store(ex(offsetof(ExtState, tty_pending)), rdx);
                a.store(ex(offsetof(ExtState, tty_npending)), rcx);
                a.jmp(again);
                a.bind(pop);
                a.load(rax, ex(offsetof(ExtState, tty_pending)));
                a.mov(r12, rax);
                a.alu(Alu::And, r12, 0xFF);
                a.shr(rax, 8);
                a.store(ex(offsetof(ExtState, tty_pending)), rax);
                a.dec(rcx);
                a.store(ex(offsetof(ExtState, tty_npending)), rcx);
                a.jmp(got);
                a.bind(stream);  // a pipe or a file
                a.mov(rcx, rbp);
                a.call_iat(kGetFileType);
                a.alu(Alu::Cmp, rax, 3);  // FILE_TYPE_PIPE
                a.jcc(CC::NE, read);
                a.store_imm(M{rsp, kLocal1}, 0);
                a.mov(rcx, rbp);
                a.imm(rdx, 0);
                a.imm(r8, 0);
                a.imm(r9, 0);
                a.lea(rax, M{rsp, kLocal1});
                a.store(M{rsp, 32}, rax);
                a.store_imm(M{rsp, 40}, 0);
                call_sys(kSysPeekNamedPipe);
                a.test32(rax, rax);
                a.jcc(CC::E, fail);
                a.load32(rax, M{rsp, kLocal1});
                a.test32(rax, rax);
                a.jcc(CC::NE, read);
                a.bind(wait);
                a.test(r13, r13);
                a.jcc(CC::E, timeout);
                a.imm(rcx, 5);
                a.alu(Alu::Cmp, r13, rcx);
                a.cmov(CC::B, rcx, r13);
                a.call_iat(kSleep);
                a.jmp(again);
                a.bind(read);
                a.lea(r14, ex(offsetof(ExtState, tmp)));
                a.imm(r15, 1);
                a.imm(r12, 0);
                read_some(/*once=*/true, fail);
                a.test(r12, r12);
                a.jcc(CC::E, fail);
                a.load8(r12, ex(offsetof(ExtState, tmp)));
            } else {
                a.imm(rbp, 0);
                a.bind(again);
                wait_for(false);
                a.jcc(CC::S, fail);
                a.jcc(CC::E, timeout);
                a.imm(rdi, 0);
                a.lea(rsi, ex(offsetof(ExtState, tmp)));
                a.imm(rdx, 1);
                sys(0);  // read
                a.alu(Alu::Cmp, rax, -4);
                a.jcc(CC::E, again);
                a.alu(Alu::Cmp, rax, -11);
                a.jcc(CC::E, again);
                a.alu(Alu::Cmp, rax, 1);
                a.jcc(CC::NE, fail);
                a.load8(r12, ex(offsetof(ExtState, tmp)));
            }
            a.bind(got);
            a.imm(r13, 1);
            charge(r13);
            a.mov(rax, r12);
            a.jmp(leave);
            a.bind(timeout);
            a.jmp(leave_timeout);
        }
        if (has(kOpLastError)) {  // Phase 4.7C: () -> the word of the last operation, which it leaves as it is
            a.bind(xh[kOpLastError]);
            a.load(rax, ex(offsetof(ExtState, last_error)));
            a.jmp(leave_keep);
        }
        if (has(kOpTtySize)) {  // (out: {columns, rows}) -> 0; 80 x 24 when stdout is no terminal
            const Asm::Label known = a.label();
            a.bind(xh[kOpTtySize]);
            a.imm(rcx, 16);
            check_buffer(r12, rcx, true);
            a.imm(r13, 80);
            a.imm(r14, 24);
            if (win) {
                need_fn(kSysGetConsoleScreenBufferInfo, known);
                a.imm(rcx, uint32_t(-11));
                a.call_iat(kGetStdHandle);
                a.mov(rcx, rax);
                a.lea(rdx, ex(offsetof(ExtState, stat)));
                call_sys(kSysGetConsoleScreenBufferInfo);
                a.test32(rax, rax);
                a.jcc(CC::E, known);
                a.load16(rcx, ex(offsetof(ExtState, stat) + 14));  // srWindow {left, top, right, bottom} at +10
                a.load16(rax, ex(offsetof(ExtState, stat) + 10));
                a.alu(Alu::Sub, rcx, rax);
                a.load16(rdx, ex(offsetof(ExtState, stat) + 16));
                a.load16(rax, ex(offsetof(ExtState, stat) + 12));
                a.alu(Alu::Sub, rdx, rax);
                a.inc(rcx);
                a.inc(rdx);
            } else {
                a.imm(rdi, 1);
                a.imm(rsi, 0x5413);  // TIOCGWINSZ
                a.lea(rdx, ex(offsetof(ExtState, stat)));
                sys(16);
                a.test(rax, rax);
                a.jcc(CC::NE, known);
                a.load16(rcx, ex(offsetof(ExtState, stat) + 2));
                a.load16(rdx, ex(offsetof(ExtState, stat)));
            }
            a.test(rcx, rcx);
            a.jcc(CC::LE, known);
            a.test(rdx, rdx);
            a.jcc(CC::LE, known);
            a.mov(r13, rcx);
            a.mov(r14, rdx);
            a.bind(known);
            a.store(M{r12, 0}, r13);
            a.store(M{r12, 8}, r14);
            a.imm(rax, 0);
            a.jmp(leave);
        }
        if (has(kOpFfiCall)) {  // a standalone executable has no host function table: every slot is denied
            a.bind(xh[kOpFfiCall]);
            a.jmp(fail_as(kErrFfiDenied));  // Phase 4.7.5: the host's cap.ffi_denied
        }
        // ---- shared subroutines (reached only from the handlers above) --------------------------------------------------
        if (need_sock_close) {
            // Phase 4.7.5: what the failed call left (Linux: rax = -errno or -SO_ERROR; Windows: the thread's last error) is what
            // `fail` reports, not what closing the socket left
            if (need_wait_fail) {
                a.bind(wait_close_fail);
                timed_out();
                a.jmp(sock_close_fail);
            }
            a.bind(sock_full);
            stage(kErrQuotaExceeded);
            a.bind(sock_close_fail);
            if (win) a.load_teb_last_error(r15);
            else a.mov(r15, rax);
            close_sock();
            if (win) a.store_teb_last_error(r15);
            a.mov(rax, r15);
            a.jmp(fail);
        }
        if (need_wait_fail) {
            a.bind(wait_fail);
            timed_out();
            a.jmp(fail);
        }
        if (need_wait) {
            {  // now_ms() -> rax: monotonic milliseconds (clobbers the volatile registers)
                a.bind(now_ms);
                if (win) {
                    a.alu(Alu::Sub, rsp, 40);
                    a.lea(rcx, ex(offsetof(ExtState, ts)));
                    a.call_iat(kQueryPerformanceCounter);
                    a.lea(rcx, ex(offsetof(ExtState, ts) + 8));
                    a.call_iat(kQueryPerformanceFrequency);  // neither can fail on a supported Windows; the frequency is >= 1
                    a.load(rax, ex(offsetof(ExtState, ts)));
                    a.imm(rcx, 1000);
                    a.mul(rcx);
                    a.load(rcx, ex(offsetof(ExtState, ts) + 8));
                    a.div(rcx);
                    a.alu(Alu::Add, rsp, 40);
                } else {
                    a.imm(rdi, 1);  // CLOCK_MONOTONIC
                    a.lea(rsi, ex(offsetof(ExtState, ts)));
                    sys(228);
                    a.load(rax, ex(offsetof(ExtState, ts) + 8));
                    a.imm(rdx, 0);
                    a.imm(rcx, 1000000);
                    a.div(rcx);
                    a.mov(r8, rax);
                    a.load(rax, ex(offsetof(ExtState, ts)));
                    a.imm(rcx, 1000);
                    a.mul(rcx);
                    a.alu(Alu::Add, rax, r8);
                }
                a.ret();
            }
            {  // wait_ready(rbp = socket, eax = 1 read | 4 write) -> rax, see `wait_for`
                const Asm::Label again = a.label(), positive = a.label(), out = a.label();
                a.bind(wait_ready);
                a.alu(Alu::Sub, rsp, 56);
                a.store(M{rsp, 48}, rax);
                a.bind(again);
                a.call(now_ms);
                a.load(r10, ex(offsetof(ExtState, deadline)));  // r10 = the milliseconds left, at least 0
                a.alu(Alu::Sub, r10, rax);
                a.jcc(CC::NS, positive);
                a.imm(r10, 0);
                a.bind(positive);
                if (win) {
                    const Asm::Label write = a.label(), sets = a.label();
                    a.mov(rax, r10);
                    a.imm(rdx, 0);
                    a.imm(rcx, 1000);
                    a.div(rcx);
                    a.store32(ex(offsetof(ExtState, tv)), rax);
                    a.mov(rax, rdx);
                    a.mul(rcx);
                    a.store32(ex(offsetof(ExtState, tv) + 4), rax);
                    for (size_t set : {offsetof(ExtState, fdr), offsetof(ExtState, fdw), offsetof(ExtState, fde)}) {
                        a.store_imm(ex(set), 1);
                        a.store(ex(set + 8), rbp);
                    }
                    a.imm(rcx, 0);
                    a.load(rax, M{rsp, 48});
                    a.alu(Alu::Cmp, rax, 1);
                    a.jcc(CC::NE, write);
                    a.lea(rdx, ex(offsetof(ExtState, fdr)));
                    a.imm(r8, 0);
                    a.jmp(sets);
                    a.bind(write);
                    a.imm(rdx, 0);
                    a.lea(r8, ex(offsetof(ExtState, fdw)));
                    a.bind(sets);
                    a.lea(r9, ex(offsetof(ExtState, fde)));
                    a.lea(rax, ex(offsetof(ExtState, tv)));
                    a.store(M{rsp, 32}, rax);
                    ws2(kWs2Select);
                    a.normalize_rax(ScalarTy::I32);
                    a.test(rax, rax);
                    a.jcc(CC::LE, out);
                    a.load32(rcx, ex(offsetof(ExtState, fde)));  // the exception set: 1 when the socket is in it
                    a.lea(rax, M{rcx, 1});
                } else {
                    a.load(rax, M{rsp, 48});
                    a.shl(rax, 32);
                    a.alu(Alu::Or, rax, rbp);
                    a.store(ex(offsetof(ExtState, pfd)), rax);
                    a.lea(rdi, ex(offsetof(ExtState, pfd)));
                    a.imm(rsi, 1);
                    a.mov(rdx, r10);
                    sys(7);  // poll
                    a.alu(Alu::Cmp, rax, -4);
                    a.jcc(CC::E, again);
                    a.test(rax, rax);
                    a.jcc(CC::LE, out);
                    a.load(rcx, ex(offsetof(ExtState, pfd)));
                    a.shr(rcx, 48);
                    const Asm::Label valid = a.label();
                    a.test_imm(rcx, 0x20);  // POLLNVAL
                    a.jcc(CC::E, valid);
                    a.imm(rax, uint64_t(-4096));  // Phase 4.7.5: failed, but no errno (-1 would read as EPERM)
                    a.jmp(out);
                    a.bind(valid);
                    a.test_imm(rcx, 0x18);  // POLLERR | POLLHUP
                    a.imm(rcx, 2);          // (mov: keeps the flags)
                    a.imm(rax, 1);
                    a.cmov(CC::NE, rax, rcx);
                }
                a.bind(out);
                a.alu(Alu::Add, rsp, 56);
                a.ret();
            }
            {  // retryable(ecx = transient, Linux: rax = -errno) -> eax, see `retry`
                const Asm::Label yes = a.label(), no = a.label(), blocked = a.label();
                a.bind(retryable);
                if (win) {
                    a.load_teb_last_error(rax);
                    a.alu(Alu::Cmp, rax, 10035);  // WSAEWOULDBLOCK
                    a.jcc(CC::E, blocked);
                    a.alu(Alu::Cmp, rax, 10054);  // WSAECONNRESET
                } else {
                    a.alu(Alu::Cmp, rax, -4);     // EINTR
                    a.jcc(CC::E, yes);
                    a.alu(Alu::Cmp, rax, -11);    // EAGAIN
                    a.jcc(CC::E, blocked);
                    a.alu(Alu::Cmp, rax, -103);   // ECONNABORTED
                }
                a.jcc(CC::NE, no);
                a.mov32(rax, rcx);
                a.ret();
                a.bind(blocked);  // not when the socket reported an error or hang-up: waiting would return at once, forever
                if (win) {
                    a.load32(rcx, ex(offsetof(ExtState, fde)));
                    a.test32(rcx, rcx);
                } else {
                    a.load(rcx, ex(offsetof(ExtState, pfd)));
                    a.shr(rcx, 48);
                    a.test_imm(rcx, 0x18);
                }
                a.jcc(CC::NE, no);
                a.bind(yes);
                a.imm(rax, 1);
                a.ret();
                a.bind(no);
                a.imm(rax, 0);
                a.ret();
            }
        }
        if (need_sys) {  // sys_fn(eax = k) -> rax = the function kSysNames[k], 0: there is none (clobbers the volatile registers)
            const Asm::Label out = a.label(), other = a.label(), have = a.label(), skip = a.label(), ch = a.label(), found = a.label(),
                             names = a.label();
            const std::array<Asm::Label, 3> dll = {a.label(), a.label(), a.label()};
            a.bind(sys_fn);
            a.alu(Alu::Sub, rsp, 56);
            a.store(M{rsp, 40}, rax);
            a.load(rax, ex(offsetof(ExtState, sys), rax));
            a.test(rax, rax);
            a.jcc(CC::NE, out);
            a.load(rax, M{rsp, 40});
            a.alu(Alu::Cmp, rax, int32_t(kSysKernel));
            a.jcc(CC::AE, other);
            a.lea(rcx, dll[0]);
            a.call_iat(kLoadLibraryA);
            a.jmp(have);
            a.bind(other);  // LoadLibraryExA(name, NULL, LOAD_LIBRARY_SEARCH_SYSTEM32)
            a.imm(rax, kSysLoadLibraryExA);
            a.call(sys_fn);
            a.test(rax, rax);
            a.jcc(CC::E, out);
            a.lea(rcx, dll[1]);
            a.lea(rdx, dll[2]);
            a.load(r8, M{rsp, 40});
            a.alu(Alu::Cmp, r8, int32_t(kSysBCryptGenRandom));
            a.cmov(CC::NE, rcx, rdx);
            a.imm(rdx, 0);
            a.imm(r8, 0x800);
            call_sys(kSysLoadLibraryExA);
            a.bind(have);
            a.test(rax, rax);
            a.jcc(CC::E, out);
            a.mov(rcx, rax);
            a.lea(rdx, names);
            a.load(r8, M{rsp, 40});
            a.bind(skip);
            a.test(r8, r8);
            a.jcc(CC::E, found);
            a.bind(ch);
            a.load8(rax, M{rdx, 0});
            a.inc(rdx);
            a.test32(rax, rax);
            a.jcc(CC::NE, ch);
            a.dec(r8);
            a.jmp(skip);
            a.bind(found);
            a.call_iat(kGetProcAddress);
            a.load(rcx, M{rsp, 40});
            a.store(ex(offsetof(ExtState, sys), rcx), rax);
            a.bind(out);
            a.alu(Alu::Add, rsp, 56);
            a.ret();
            a.bind(dll[0]);
            a.bytes(std::string_view("kernel32.dll\0", 13));
            a.bind(dll[1]);
            a.bytes(std::string_view("bcrypt.dll\0", 11));
            a.bind(dll[2]);
            a.bytes(std::string_view("advapi32.dll\0", 13));
            a.bind(names);
            for (const std::string_view s : kSysNames) {
                if (win_utf8 && s == "MoveFileExA") a.bytes("MoveFileExW");
                else a.bytes(s);
                a.bytes(std::string_view("\0", 1));
            }
        }
        if (has(kOpNetResolve)) {  // parse_ip(rsi) -> rax = the address of the dotted quad at rsi (parse_ipv4), rsi behind it; -1: none
            const Asm::Label part = a.label(), digit = a.label(), end = a.label(), first = a.label(), bad = a.label();
            a.bind(parse_ip);
            a.imm(r8, 0);  // the address so far
            a.imm(r9, 4);
            a.bind(part);
            a.imm(rcx, 0);  // digits
            a.imm(rdx, 0);  // their value
            a.bind(digit);
            a.load8(rax, M{rsi, 0});
            a.lea(r11, M{rax, -'0'});
            a.alu(Alu::Cmp, r11, 9);
            a.jcc(CC::A, end);
            a.alu(Alu::Cmp, rcx, 3);
            a.jcc(CC::E, bad);
            a.test(rcx, rcx);
            a.jcc(CC::E, first);
            a.test(rdx, rdx);  // a leading zero: octal to some
            a.jcc(CC::E, bad);
            a.bind(first);
            a.lea(rdx, M{rdx, 0, rdx, 4});
            a.lea(rdx, M{r11, 0, rdx, 2});
            a.inc(rcx);
            a.inc(rsi);
            a.jmp(digit);
            a.bind(end);
            a.test(rcx, rcx);
            a.jcc(CC::E, bad);
            a.alu(Alu::Cmp, rdx, 255);
            a.jcc(CC::A, bad);
            a.shl(r8, 8);
            a.alu(Alu::Or, r8, rdx);
            a.dec(r9);
            const Asm::Label done = a.label();
            a.jcc(CC::E, done);
            a.alu(Alu::Cmp, rax, '.');
            a.jcc(CC::NE, bad);
            a.inc(rsi);
            a.jmp(part);
            a.bind(bad);
            a.imm(r8, UINT64_MAX);
            a.bind(done);
            a.mov(rax, r8);
            a.ret();
        }
        if (has(kOpNetResolve) && !win) {
            // next_line(rbp = a text file) -> rax = its next line, NUL-terminated in ExtState::dents, 0: the end, an error or a line
            // that does not fit (clobbers rcx, rdx, rsi, rdi, r8, r9, r11)
            const Asm::Label scan = a.label(), more = a.label(), found = a.label(), last = a.label(), none = a.label(), read = a.label();
            constexpr size_t kText = offsetof(ExtState, dents), kAt = offsetof(ExtState, text_at), kEnd = offsetof(ExtState, text_end);
            a.bind(next_line);
            a.load(r8, ex(kAt));
            a.load(r9, ex(kEnd));
            a.mov(rcx, r8);
            a.bind(scan);
            a.alu(Alu::Cmp, rcx, r9);
            a.jcc(CC::AE, more);
            a.cmp8(ex(kText, rcx, 1), '\n');
            a.jcc(CC::E, found);
            a.inc(rcx);
            a.jmp(scan);
            a.bind(found);
            a.imm(rax, 0);
            a.store8(ex(kText, rcx, 1), rax);
            a.inc(rcx);
            a.store(ex(kAt), rcx);
            a.lea(rax, ex(kText, r8, 1));
            a.ret();
            a.bind(more);  // the unfinished line moves to the front, and the file fills the rest
            a.mov(rcx, r9);
            a.alu(Alu::Sub, rcx, r8);
            a.mov(r9, rcx);
            a.lea(rsi, ex(kText, r8, 1));
            a.lea(rdi, ex(kText));
            a.rep_movsb();
            a.store_imm(ex(kAt), 0);
            a.store(ex(kEnd), r9);
            a.bind(read);
            a.imm(rdx, kExtDentsBytes - 1);
            a.alu(Alu::Sub, rdx, r9);
            a.jcc(CC::E, none);
            a.mov(rdi, rbp);
            a.lea(rsi, ex(kText, r9, 1));
            sys(0);
            a.alu(Alu::Cmp, rax, -4);
            a.jcc(CC::E, read);
            a.test(rax, rax);
            a.jcc(CC::LE, last);
            a.alu(Alu::Add, r9, rax);
            a.store(ex(kEnd), r9);
            a.imm(r8, 0);
            a.imm(rcx, 0);
            a.jmp(scan);
            a.bind(last);  // a last line without a line feed
            a.test(r9, r9);
            a.jcc(CC::E, none);
            a.imm(rax, 0);
            a.store8(ex(kText, r9, 1), rax);
            a.store(ex(kAt), r9);
            a.lea(rax, ex(kText));
            a.ret();
            a.bind(none);
            a.imm(rax, 0);
            a.ret();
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
        if (win && (need_ws2 || has(kOpNetTcpAccept))) {  // rbp = a socket: made non-blocking, or closed and the call fails
            const Asm::Label ok = a.label();
            a.bind(set_nonblock);
            a.alu(Alu::Sub, rsp, 40);
            a.store_imm(ex(offsetof(ExtState, tmp)), 1);
            a.mov(rcx, rbp);
            a.imm(rdx, 0x8004667Eu);  // FIONBIO
            a.lea(r8, ex(offsetof(ExtState, tmp)));
            ws2(kWs2Ioctlsocket);
            a.test32(rax, rax);
            a.jcc(CC::E, ok);
            close_sock();
            a.alu(Alu::Add, rsp, 48);
            a.jmp(fail);
            a.bind(ok);
            a.alu(Alu::Add, rsp, 40);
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
#endif  // JOT_GENESIS_ONLY: operations 9..53

    // Phase 4.7C: the reported kinds of `fail_as`
    for (uint32_t k = 0; k < kCapErrKindCount; ++k) {
        if (!fail_used[k]) continue;
        a.bind(fail_k[k]);
        stage(k);
        a.jmp(fail);
    }
    a.bind(fail);
    if (ext) a.mov(rcx, rax);  // Linux: -errno of a failed system call, if that is what led here
    a.imm(rax, UINT64_MAX);
    if (ext) {
        const Asm::Label record = a.label(), success = a.label(), no_os = a.label(), mapped = a.label();
        a.jmp(record);
        a.bind(leave);
        a.alu(Alu::Cmp, rax, -1);  // a handler that returns UINT64_MAX itself failed as well (no system call result in rcx)
        a.jcc(CC::NE, success);
        a.imm(rcx, 0);
        a.bind(record);
        // r8 = the staged kind; rcx = the OS error of an operation's own failure (kind IoError), else 0
        a.load(r8, xs(offsetof(ExtState, err_kind)));
        a.alu(Alu::Cmp, r8, int32_t(kErrIoError));
        a.jcc(CC::NE, no_os);
        if (win) {
            a.load_teb_last_error(rcx);
        } else {
            a.alu(Alu::Cmp, rcx, -4095);  // -4095 <= rcx <= -1 (unsigned: rcx >= 2^64 - 4095)
            a.jcc(CC::B, no_os);
            a.imm(r9, 0);
            a.alu(Alu::Sub, r9, rcx);
            a.mov(rcx, r9);
        }
        a.test32(rcx, rcx);
        a.jcc(CC::E, mapped);
        const auto map = [&](uint32_t e, uint32_t kind) {
            a.alu(Alu::Cmp, rcx, int32_t(e));
            a.imm(r9, kind);  // mov r9d, imm32: the flags stay
            a.cmov(CC::E, r8, r9);
        };
        for (const uint32_t e : kCapErrOsNumbers) {  // exactly the numbers cap_err_kind_of_os maps to a kind of its own
            if (const uint32_t k = cap_err_kind_of_os(e, win); k != kErrIoError) map(e, k);
        }
        a.jmp(mapped);
        a.bind(no_os);
        a.imm(rcx, 0);
        a.bind(mapped);
        a.shl(r8, 32);
        a.mov32(rcx, rcx);
        a.alu(Alu::Or, r8, rcx);
        a.store(xs(offsetof(ExtState, last_error)), r8);
        a.jmp(leave_keep);
        a.bind(leave_timeout);  // a receive / key read that timed out: kNetTimeout = UINT64_MAX - 1, Timeout
        a.imm(rax, UINT64_MAX - 1);
        a.imm(r8, cap_err_pack(kErrTimeout, 0));
        a.store(xs(offsetof(ExtState, last_error)), r8);
        a.jmp(leave_keep);
        a.bind(success);  // Phase 4.7.5: any other success is 0, whatever it returns (kNetTimeout of cap.ffi_call is no timeout)
        a.store_imm(xs(offsetof(ExtState, last_error)), 0);
    } else {
        a.bind(leave);
        a.bind(leave_timeout);  // (no handler of a basic dispatcher uses it)
    }
    a.bind(leave_keep);
    a.alu(Alu::Add, rsp, kFrame);
    for (size_t i = std::size(kSaved); i-- > 0;) a.pop(kSaved[i]);
    a.ret();

    emit_bounds(a, cfg, bounds, kFrame);
    // take_path(r12 = ptr, r13 = len, already in bounds): a NUL-terminated private copy in path_buf. On a bad length or an
    // embedded NUL it drops its return address and leaves through `fail`.
    const bool ext_path = ext && (((cfg.ext_ops >> kOpEnvGet) & 1u) != 0 || ((cfg.ext_ops >> kOpFsOpen) & 1u) != 0 ||
                                  ((cfg.ext_ops >> kOpFsStat) & 1u) != 0 || ((cfg.ext_ops >> kOpFsMkdir) & 1u) != 0 ||
                                  ((cfg.ext_ops >> kOpFsRemove) & 1u) != 0 || ((cfg.ext_ops >> kOpFsReaddir) & 1u) != 0 ||
                                  ((cfg.ext_ops >> kOpFsRename) & 1u) != 0);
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
        if (ext) {  // Phase 4.7.5: InvalidArg, unless the caller staged a kind of its own (cap.env_get: NotFound)
            const Asm::Label own = a.label();
            a.load(rax, xs(offsetof(ExtState, err_kind)));
            a.alu(Alu::Cmp, rax, int32_t(kErrIoError));
            a.jcc(CC::NE, own);
            stage(kErrInvalidArg);  // (behind the fail_as stubs: stage, then the common failure)
            a.bind(own);
        }
        a.jmp(fail);
    } else {
        a.bind(take_path);  // unreachable: no path operation was granted
    }
    // ---- Phase 4.6B: what every path and every opened file must pass --------------------------------------------------------
    const auto refuse = [&] {  // leave a subroutine through `fail`
        a.alu(Alu::Add, rsp, 8);
        a.jmp(fail);
    };
    if (need_name) {
        // check_name(path_buf): no device namespace (two separators, then '.' or '?') and no component that names a device: CON,
        // PRN, AUX, NUL, CONIN$, CONOUT$, CLOCK$, COM0..9 and LPT0..9 (or a superscript 1..3), whatever the case and whatever
        // follows a '.', ':' or trailing blanks. Bytes: a component that merely looks like one in a DBCS code page is refused too.
        const Asm::Label bad = a.label(), comp = a.label(), ch = a.label(), plain = a.label(), end = a.label(), rest = a.label(),
                         next = a.label(), done = a.label(), digit = a.label(), blank = a.label(), names = a.label();
        const auto pack = [](std::string_view s) {
            uint64_t v = 0;
            for (const char c : s) v = (v << 8) | uint8_t(c);
            return v;
        };
        const auto is = [&](std::initializer_list<int32_t> set, Asm::Label to) {
            for (const int32_t c : set) {
                a.alu(Alu::Cmp, rax, c);
                a.jcc(CC::E, to);
            }
        };
        a.bind(check_name);
        a.lea(rsi, st(offsetof(CapRuntimeState, path_buf)));
        {
            const Asm::Label one = a.label(), two = a.label();
            a.load8(rax, M{rsi, 0});
            is({'/', '\\'}, one);
            a.jmp(comp);
            a.bind(one);
            a.load8(rax, M{rsi, 1});
            is({'/', '\\'}, two);
            a.jmp(comp);
            a.bind(two);
            a.load8(rax, M{rsi, 2});
            is({'.', '?'}, bad);
        }
        a.bind(comp);
        a.imm(r8, 0);  // the component so far, upper case, one byte per character (the last eight), a run of blanks as one
        a.imm(rcx, 0); // blanks are pending
        a.bind(ch);
        a.load8(rax, M{rsi, 0});
        a.test32(rax, rax);
        a.jcc(CC::E, end);
        is({'/', '\\', ':', '.'}, end);
        a.inc(rsi);
        is({' '}, blank);
        a.test32(rcx, rcx);
        a.jcc(CC::E, names);
        a.shl(r8, 8);
        a.alu(Alu::Or, r8, ' ');
        a.imm(rcx, 0);
        a.bind(names);
        a.lea(rdx, M{rax, -'a'});
        a.alu(Alu::Cmp, rdx, 25);
        a.jcc(CC::A, plain);
        a.alu(Alu::Sub, rax, 32);
        a.bind(plain);
        a.shl(r8, 8);
        a.alu(Alu::Or, r8, rax);
        a.jmp(ch);
        a.bind(blank);
        a.imm(rcx, 1);
        a.jmp(ch);
        a.bind(end);
        for (const std::string_view s : {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$"}) {
            a.imm(rdx, pack(s));
            a.alu(Alu::Cmp, r8, rdx);
            a.jcc(CC::E, bad);
        }
        a.mov(rdx, r8);
        a.shr(rdx, 8);
        for (const std::string_view s : {"COM", "LPT", "COM\xC2", "LPT\xC2"}) {  // one digit (or a two-byte UTF-8 superscript)
            a.alu(Alu::Cmp, rdx, int32_t(pack(s)));
            a.jcc(CC::E, digit);
        }
        a.bind(rest);  // the extension or stream does not matter
        a.load8(rax, M{rsi, 0});
        a.test32(rax, rax);
        a.jcc(CC::E, done);
        a.inc(rsi);
        is({'/', '\\', ':'}, next);
        a.jmp(rest);
        a.bind(next);
        a.jmp(comp);
        a.bind(digit);
        a.mov(rax, r8);
        a.alu(Alu::And, rax, 0xFF);
        a.lea(rdx, M{rax, -'0'});
        a.alu(Alu::Cmp, rdx, 9);
        a.jcc(CC::BE, bad);
        is({0xB9, 0xB2, 0xB3}, bad);
        a.jmp(rest);
        a.bind(done);
        a.ret();
        a.bind(bad);
        stage(kErrSandboxDenied);
        refuse();
    }
    if (need_file) {  // check_file(rbp): returns for a regular file on a disk, else closes rbp and fails
        const Asm::Label bad = a.label();
        a.bind(check_file);
        if (win) {
            a.alu(Alu::Sub, rsp, 40);
            a.mov(rcx, rbp);
            a.call_iat(kGetFileType);
            a.alu(Alu::Add, rsp, 40);
            a.mov32(rax, rax);
            a.alu(Alu::Cmp, rax, 1);                     // FILE_TYPE_DISK
        } else {
            a.imm(rax, 5);                               // SYS_fstat into path_buf, which has served its purpose
            a.mov(rdi, rbp);
            a.lea(rsi, st(offsetof(CapRuntimeState, path_buf)));
            a.syscall();
            a.test(rax, rax);
            a.jcc(CC::NE, bad);
            a.load32(rax, st(offsetof(CapRuntimeState, path_buf) + 24));
            a.alu(Alu::And, rax, 0xF000);
            a.alu(Alu::Cmp, rax, 0x8000);                // S_IFREG
        }
        a.jcc(CC::NE, bad);
        a.ret();
        a.bind(bad);
        a.alu(Alu::Add, rsp, 8);
        close_handle(false);
        a.jmp(fail);
    }
#ifndef JOT_GENESIS_ONLY
    if (need_walk) {
        // walk_parent(path_buf) -> rbp = the directory that holds the last component (O_PATH), r12 = that component. Every step is
        // an openat relative to the previous one with O_NOFOLLOW, so neither a link nor a concurrent rename leads out of the root.
        constexpr uint32_t kDir = 0x200000u | 0x10000u | 0x80000u;  // O_PATH | O_DIRECTORY | O_CLOEXEC
        const Asm::Label bad = a.label(), bad_close = a.label(), comp = a.label(), have = a.label(), scan = a.label(), mid = a.label(),
                         skip = a.label(), enter = a.label(), last = a.label(), dots = a.label(), dot = a.label(), out = a.label(),
                         deny = a.label();
        a.bind(walk_parent);
        a.lea(r12, st(offsetof(CapRuntimeState, path_buf)));
        a.cmp8(M{r12, 0}, '/');
        a.jcc(CC::E, deny);
        a.imm(rax, 257);
        a.imm(rdi, uint64_t(int64_t(-100)));
        a.lea(rsi, Sym::Ro, policy_root_at(cfg));
        a.imm(rdx, kDir);
        a.imm(r10, 0);
        a.syscall();
        a.test(rax, rax);
        a.jcc(CC::S, bad);
        a.mov(rbp, rax);
        a.bind(comp);
        a.cmp8(M{r12, 0}, '/');
        a.jcc(CC::NE, have);
        a.inc(r12);
        a.jmp(comp);
        a.bind(have);
        a.mov(r13, r12);
        a.bind(scan);
        a.load8(rax, M{r13, 0});
        a.test32(rax, rax);
        a.jcc(CC::E, last);
        a.alu(Alu::Cmp, rax, '/');
        a.jcc(CC::E, mid);
        a.inc(r13);
        a.jmp(scan);
        a.bind(mid);
        a.imm(rax, 0);
        a.store8(M{r13, 0}, rax);
        a.bind(skip);
        a.inc(r13);
        a.cmp8(M{r13, 0}, '/');
        a.jcc(CC::E, skip);
        a.cmp8(M{r13, 0}, 0);
        a.jcc(CC::E, last);  // a trailing '/'
        a.call(dots);
        a.jcc(CC::E, bad_close);
        a.bind(enter);
        a.imm(rax, 257);
        a.mov(rdi, rbp);
        a.mov(rsi, r12);
        a.imm(rdx, kDir | kNoFollow);
        a.imm(r10, 0);
        a.syscall();
        a.mov(r8, rax);
        a.imm(rax, 3);
        a.mov(rdi, rbp);
        a.syscall();
        a.mov(rbp, r8);
        a.mov(rax, r8);  // Phase 4.7.5: the -errno of openat (ELOOP: a link), not what close left
        a.test(rbp, rbp);
        a.jcc(CC::S, bad);
        a.mov(r12, r13);
        a.jmp(comp);
        a.bind(last);
        a.call(dots);
        a.jcc(CC::NE, out);
        a.bind(bad_close);  // a ".." component
        a.imm(rax, 3);
        a.mov(rdi, rbp);
        a.syscall();
        a.bind(deny);       // Phase 4.7.5: refused by the rules (the host's cap.sandbox_denied), no errno
        stage(kErrSandboxDenied);
        refuse();
        a.bind(bad);        // rax = -errno of the failed openat
        refuse();
        a.bind(out);
        a.ret();
        a.bind(dots);  // ZF = the component at r12 is ".."
        a.load16(rax, M{r12, 0});
        a.alu(Alu::Cmp, rax, 0x2E2E);
        a.jcc(CC::NE, dot);
        a.cmp8(M{r12, 2}, 0);
        a.bind(dot);
        a.ret();
    }
    if (need_nt) {
        // nt_open(ecx = access, edx = share, r8d = disposition, r9d = options; path_buf with r13 bytes) -> rax = the handle, 0 on
        // failure. The path is converted to UTF-16 first and judged there: relative, no ':', no "..", no component that ends in a
        // dot or blank (Win32 would drop it); "." and repeated separators are removed. OBJ_DONT_REPARSE refuses every link and
        // junction on the way, and the open handle then keeps every directory above it in place.
        constexpr int32_t kAccess = 88, kShare = 96, kDisposition = 104, kOptions = 112, kNtFrame = 120;
        const Asm::Label ready = a.label(), bad = a.label(), out = a.label(), dll = a.label(), comp = a.label(), first = a.label(),
                         copy = a.label(), end = a.label(), kept = a.label(), done = a.label(), sep = a.label(), open = a.label(),
                         failed = a.label(), deny = a.label();
        std::array<Asm::Label, kNtCount> names{};
        for (auto& n : names) n = a.label();
        a.bind(nt_open);
        a.alu(Alu::Sub, rsp, kNtFrame);
        a.store(M{rsp, kAccess}, rcx);
        a.store(M{rsp, kShare}, rdx);
        a.store(M{rsp, kDisposition}, r8);
        a.store(M{rsp, kOptions}, r9);
        a.load(rax, nt(offsetof(NtState, state)));
        a.alu(Alu::Cmp, rax, 1);
        a.jcc(CC::E, ready);
        a.test(rax, rax);
        a.jcc(CC::NE, bad);
        a.store_imm(nt(offsetof(NtState, state)), 2);
        a.lea(rcx, dll);
        a.call_iat(kLoadLibraryA);
        a.test(rax, rax);
        a.jcc(CC::E, bad);
        a.mov(rdi, rax);
        for (uint32_t k = 0; k < kNtCount; ++k) {
            a.mov(rcx, rdi);
            a.lea(rdx, names[k]);
            a.call_iat(kGetProcAddress);
            a.test(rax, rax);
            a.jcc(CC::E, bad);
            a.store(nt(offsetof(NtState, fn) + 8 * k), rax);
        }
        if (win_utf8) {
            const Asm::Label s_cfw = a.label(), do_cfw = a.label();
            a.lea(rcx, Sym::Ro, policy_root_at(cfg));
            a.lea(rdx, nt(offsetof(NtState, path)));
            a.imm(r8, kMaxPathBytes);
            a.call(win_u8_to_w);
            a.test32(rax, rax);
            a.jcc(CC::E, bad);
            a.lea(rcx, s_cfw);
            a.call(win_k32_fn);
            a.test(rax, rax);
            a.jcc(CC::E, bad);
            a.jmp(do_cfw);
            a.bind(s_cfw);
            a.bytes(std::string_view("CreateFileW\0", 12));
            a.bind(do_cfw);
            a.lea(rcx, nt(offsetof(NtState, path)));
            a.imm(rdx, 0x100001);                    // SYNCHRONIZE | FILE_LIST_DIRECTORY
            a.imm(r8, 3);                            // not FILE_SHARE_DELETE
            a.imm(r9, 0);
            a.store_imm(M{rsp, 32}, 3);              // OPEN_EXISTING
            a.store_imm(M{rsp, 40}, 0x02000000);     // FILE_FLAG_BACKUP_SEMANTICS: a directory
            a.store_imm(M{rsp, 48}, 0);
            a.call_reg(rax);
        } else {
            a.lea(rcx, Sym::Ro, policy_root_at(cfg));
            a.imm(rdx, 0x100001);                    // SYNCHRONIZE | FILE_LIST_DIRECTORY
            a.imm(r8, 3);                            // not FILE_SHARE_DELETE
            a.imm(r9, 0);
            a.store_imm(M{rsp, 32}, 3);              // OPEN_EXISTING
            a.store_imm(M{rsp, 40}, 0x02000000);     // FILE_FLAG_BACKUP_SEMANTICS: a directory
            a.store_imm(M{rsp, 48}, 0);
            a.call_iat(kCreateFileA);
        }
        a.alu(Alu::Cmp, rax, -1);
        a.jcc(CC::E, bad);
        a.store(nt(offsetof(NtState, root)), rax);
        a.store(nt(offsetof(NtState, oa) + 8), rax);
        a.store_imm(nt(offsetof(NtState, oa)), 48);
        a.lea(rax, nt(offsetof(NtState, name)));
        a.store(nt(offsetof(NtState, oa) + 16), rax);
        a.store_imm(nt(offsetof(NtState, oa) + 24), 0x1040);  // OBJ_CASE_INSENSITIVE | OBJ_DONT_REPARSE
        a.lea(rax, nt(offsetof(NtState, path)));
        a.store(nt(offsetof(NtState, name) + 8), rax);
        a.store_imm(nt(offsetof(NtState, state)), 1);
        a.bind(ready);
        a.lea(rcx, nt(offsetof(NtState, path)));
        a.imm(rdx, 2 * kMaxPathBytes);
        a.store_imm(nt(offsetof(NtState, tmp)), 0);
        a.lea(r8, nt(offsetof(NtState, tmp)));
        a.lea(r9, st(offsetof(CapRuntimeState, path_buf)));
        a.store(M{rsp, 32}, r13);
        a.call_mem(nt(offsetof(NtState, fn) + 8 * kRtlMultiByteToUnicodeN));
        a.test32(rax, rax);
        a.jcc(CC::S, bad);
        const auto is_sep = [&](Asm::Label to) {
            a.load16(rax, M{rsi, 0});
            a.alu(Alu::Cmp, rax, '/');
            a.jcc(CC::E, to);
            a.alu(Alu::Cmp, rax, '\\');
            a.jcc(CC::E, to);
        };
        a.lea(r11, nt(offsetof(NtState, path)));  // the result is built in place: rsi reads, rdi writes, r8 = end
        a.mov(rsi, r11);
        a.mov(rdi, r11);
        a.load32(r8, nt(offsetof(NtState, tmp)));
        a.alu(Alu::Add, r8, r11);
        a.alu(Alu::Cmp, rsi, r8);
        a.jcc(CC::AE, deny);
        is_sep(deny);
        a.bind(comp);
        a.alu(Alu::Cmp, rsi, r8);
        a.jcc(CC::AE, done);
        is_sep(sep);
        a.mov(r10, rdi);                          // where to go back to when the component is "."
        a.alu(Alu::Cmp, rdi, r11);
        a.jcc(CC::E, first);
        a.imm(rax, '\\');
        a.store16(M{rdi, 0}, rax);
        a.lea(rdi, M{rdi, 2});
        a.bind(first);
        a.mov(r9, rdi);
        a.bind(copy);
        a.alu(Alu::Cmp, rsi, r8);
        a.jcc(CC::AE, end);
        is_sep(end);
        a.alu(Alu::Cmp, rax, ':');
        a.jcc(CC::E, deny);
        a.store16(M{rdi, 0}, rax);
        a.lea(rdi, M{rdi, 2});
        a.lea(rsi, M{rsi, 2});
        a.jmp(copy);
        a.bind(end);
        a.load16(rax, M{rdi, -2});
        a.alu(Alu::Cmp, rax, ' ');
        a.jcc(CC::E, deny);
        a.alu(Alu::Cmp, rax, '.');
        a.jcc(CC::NE, kept);
        a.alu(Alu::Sub, rdi, r9);
        a.alu(Alu::Cmp, rdi, 2);
        a.jcc(CC::NE, deny);                       // "..", "name."
        a.mov(rdi, r10);
        a.bind(kept);
        a.jmp(comp);
        a.bind(sep);
        a.lea(rsi, M{rsi, 2});
        a.jmp(comp);
        a.bind(done);
        a.alu(Alu::Sub, rdi, r11);                // no bytes: the root itself
        a.mov(rax, rdi);
        a.shl(rax, 16);
        a.alu(Alu::Or, rax, rdi);
        a.store(nt(offsetof(NtState, name)), rax);  // Length | MaximumLength
        a.bind(open);
        a.imm(rax, 1);
        a.load(rcx, M{rsp, kAccess});             // 0 (cap.fs_rename): the judged name in NtState::name is all that is wanted
        a.test(rcx, rcx);
        a.jcc(CC::E, out);
        a.lea(rcx, nt(offsetof(NtState, handle)));
        a.load(rdx, M{rsp, kAccess});
        a.lea(r8, nt(offsetof(NtState, oa)));
        a.lea(r9, nt(offsetof(NtState, iosb)));
        a.store_imm(M{rsp, 32}, 0);
        a.store_imm(M{rsp, 40}, 0x80);            // FILE_ATTRIBUTE_NORMAL
        for (const auto& [to, from] : {std::pair{48, kShare}, std::pair{56, kDisposition}, std::pair{64, kOptions}}) {
            a.load(rax, M{rsp, from});
            a.store(M{rsp, to}, rax);
        }
        a.store_imm(M{rsp, 72}, 0);
        a.store_imm(M{rsp, 80}, 0);
        a.call_mem(nt(offsetof(NtState, fn) + 8 * kNtCreateFile));
        a.test32(rax, rax);
        a.jcc(CC::S, failed);
        a.load(rax, nt(offsetof(NtState, handle)));
        a.jmp(out);
        a.bind(failed);  // Phase 4.7.5: the Win32 code of the status, as CreateFileW would leave it
        nt_error();
        a.jmp(bad);
        a.bind(deny);  // a name the rules refuse: the host's cap.sandbox_denied
        stage(kErrSandboxDenied);
        a.bind(bad);
        a.imm(rax, 0);
        a.bind(out);
        a.alu(Alu::Add, rsp, kNtFrame);
        a.ret();
        a.bind(dll);
        a.bytes("ntdll.dll");
        a.bytes(std::string_view("\0", 1));
        for (uint32_t k = 0; k < kNtCount; ++k) {
            a.bind(names[k]);
            if (win_utf8 && k == kRtlMultiByteToUnicodeN) a.bytes("RtlUTF8ToUnicodeN");
            else if (win_utf8 && k == kRtlUnicodeToMultiByteN) a.bytes("RtlUnicodeToUTF8N");
            else a.bytes(kNtNames[k]);
            a.bytes(std::string_view("\0", 1));
        }
    }
    if (win_utf8) {
        // v0.5.1 (F-2): shared Windows UTF-8 <-> UTF-16LE + kernel32 resolver helpers (preserve rbx, rbp, rsi, rdi, r12..r15)
        const Asm::Label s_k32 = a.label(), s_mb = a.label(), s_wc = a.label(), k_out = a.label(),
                         u2w_fail = a.label(), w2u_fail = a.label();
        a.bind(s_k32); a.bytes(std::string_view("kernel32.dll\0", 13));
        a.bind(s_mb);  a.bytes(std::string_view("MultiByteToWideChar\0", 20));
        a.bind(s_wc);  a.bytes(std::string_view("WideCharToMultiByte\0", 20));

        // win_k32_fn(rcx = proc_name) -> rax = proc_addr (or 0)
        a.bind(win_k32_fn);
        a.alu(Alu::Sub, rsp, 56);
        a.store(M{rsp, 40}, rcx);
        a.lea(rcx, s_k32);
        a.call_iat(kLoadLibraryA);
        a.test(rax, rax);
        a.jcc(CC::E, k_out);
        a.mov(rcx, rax);
        a.load(rdx, M{rsp, 40});
        a.call_iat(kGetProcAddress);
        a.bind(k_out);
        a.alu(Alu::Add, rsp, 56);
        a.ret();

        // win_u8_to_w(rcx = src_u8_z, rdx = dst_wbuf, r8 = dst_wchars) -> eax = wchars written (0 on failure)
        a.bind(win_u8_to_w);
        a.alu(Alu::Sub, rsp, 88);
        a.store(M{rsp, 56}, rcx);
        a.store(M{rsp, 64}, rdx);
        a.store(M{rsp, 72}, r8);
        a.lea(rcx, s_mb);
        a.call(win_k32_fn);
        a.test(rax, rax);
        a.jcc(CC::E, u2w_fail);
        a.imm(rcx, 65001);
        a.imm(rdx, 0);
        a.load(r8, M{rsp, 56});
        a.imm(r9, uint64_t(int64_t(-1)));
        a.load(r10, M{rsp, 64});
        a.store(M{rsp, 32}, r10);
        a.load(r10, M{rsp, 72});
        a.store(M{rsp, 40}, r10);
        a.call_reg(rax);
        a.bind(u2w_fail);
        a.alu(Alu::Add, rsp, 88);
        a.ret();

        // win_w_to_u8(rcx = src_w, rdx = src_wlen_or_neg1, r8 = dst_u8, r9 = dst_bytes) -> eax = bytes written (0 on failure)
        a.bind(win_w_to_u8);
        a.alu(Alu::Sub, rsp, 104);
        a.store(M{rsp, 64}, rcx);
        a.store(M{rsp, 72}, rdx);
        a.store(M{rsp, 80}, r8);
        a.store(M{rsp, 88}, r9);
        a.lea(rcx, s_wc);
        a.call(win_k32_fn);
        a.test(rax, rax);
        a.jcc(CC::E, w2u_fail);
        a.imm(rcx, 65001);
        a.imm(rdx, 0);
        a.load(r8, M{rsp, 64});
        a.load(r9, M{rsp, 72});
        a.load(r10, M{rsp, 80});
        a.store(M{rsp, 32}, r10);
        a.load(r10, M{rsp, 88});
        a.store(M{rsp, 40}, r10);
        a.store_imm(M{rsp, 48}, 0);
        a.store_imm(M{rsp, 56}, 0);
        a.call_reg(rax);
        a.bind(w2u_fail);
        a.alu(Alu::Add, rsp, 104);
        a.ret();
    }
#endif  // JOT_GENESIS_ONLY: --sandbox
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

inline void emit_args_windows(Asm& a, const ExeConfig& cfg, Asm::Label no_memory) {
    const Asm::Label done = a.label();
    a.imm(r14, 0);
    const bool wide_args = cfg.ext_ops != 0 && !cfg.legacy_stage1_v04;
    if (wide_args) {
        // v0.5.1 (F-2): GetCommandLineW() -> WideCharToMultiByte(CP_UTF8) into temporary VirtualAlloc buffer (fallback GetCommandLineA)
        const Asm::Label use_ansi = a.label(), have_cmd = a.label(), s_k32 = a.label(), s_gclw = a.label(), s_wc = a.label();
        a.imm(r13, 0);  // temporary UTF-8 buffer to VirtualFree at done
        a.lea(rcx, s_k32);
        a.call_iat(kLoadLibraryA);
        a.test(rax, rax);
        a.jcc(CC::E, use_ansi);
        a.mov(r15, rax);  // hKernel32
        a.mov(rcx, r15);
        a.lea(rdx, s_gclw);
        a.call_iat(kGetProcAddress);
        a.test(rax, rax);
        a.jcc(CC::E, use_ansi);
        a.mov(r12, rax);  // pGetCommandLineW
        a.mov(rcx, r15);
        a.lea(rdx, s_wc);
        a.call_iat(kGetProcAddress);
        a.test(rax, rax);
        a.jcc(CC::E, use_ansi);
        a.mov(r15, rax);  // pWideCharToMultiByte
        a.call_reg(r12);
        a.test(rax, rax);
        a.jcc(CC::E, use_ansi);
        a.mov(r12, rax);  // wchar_t* wcmd
        a.imm(rcx, 0);
        a.imm(rdx, kTokenStoreBytes);
        a.imm(r8, 0x3000);  // MEM_COMMIT | MEM_RESERVE
        a.imm(r9, 4);       // PAGE_READWRITE
        a.call_iat(kVirtualAlloc);
        a.test(rax, rax);
        a.jcc(CC::E, use_ansi);
        a.mov(r13, rax);
        a.imm(rcx, 65001);
        a.imm(rdx, 0);
        a.mov(r8, r12);
        a.imm(r9, uint64_t(int64_t(-1)));
        a.store(M{rsp, 32}, r13);
        a.store_imm(M{rsp, 40}, int32_t(kTokenStoreBytes));
        a.store_imm(M{rsp, 48}, 0);
        a.store_imm(M{rsp, 56}, 0);
        a.call_reg(r15);
        a.test32(rax, rax);
        a.jcc(CC::E, use_ansi);
        a.mov(rsi, r13);
        a.jmp(have_cmd);
        a.bind(s_k32);  a.bytes(std::string_view("kernel32.dll\0", 13));
        a.bind(s_gclw); a.bytes(std::string_view("GetCommandLineW\0", 16));
        a.bind(s_wc);   a.bytes(std::string_view("WideCharToMultiByte\0", 20));
        a.bind(use_ansi);
        a.call_iat(kGetCommandLineA);
        a.mov(rsi, rax);
        a.bind(have_cmd);
    } else {
        a.call_iat(kGetCommandLineA);
        a.mov(rsi, rax);
    }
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
    if (wide_args) {
        const Asm::Label no_free = a.label();
        a.test(r13, r13);
        a.jcc(CC::E, no_free);
        a.mov(rcx, r13);
        a.imm(rdx, 0);
        a.imm(r8, 0x8000);  // MEM_RELEASE
        a.call_iat(kVirtualFree);
        a.bind(no_free);
    }
    a.store(st(offsetof(CapRuntimeState, argc_user)), r14);
}

// `dispatch` and `slot` (the gate slot's offset in the body) are used by a Linux image with a capability gate.
inline void emit_start(Asm& a, Os os, const ExeConfig& cfg, Asm::Label body, Asm::Label dispatch, size_t slot) {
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
    if (win) emit_args_windows(a, cfg, no_memory);
    else emit_args_linux(a);
    if (!win && cfg.ext_ops != 0) {  // Phase 4.4A cap.env_get: envp = &argv[argc + 1]
        a.load(rax, M{r12, 0});
        a.lea(rax, M{r12, 16, rax, 8});
        a.store(M{rbx, int32_t(t_layout.ext_at + offsetof(ExtState, envp))}, rax);
    }

    if (!win && cfg.uses_cap_gate) {
        // Phase 4.6B: the image is position-independent, but the verified gate calls through an absolute 8-byte slot. A copy of the
        // page that holds it gets the run-time address of the dispatcher, becomes read-execute and replaces the page in one step.
        const auto call = [&](uint32_t nr) {
            a.imm(rax, nr);
            a.syscall();
        };
        a.imm(rdi, 0);
        a.imm(rsi, 4096);
        a.imm(rdx, 3);                // PROT_READ | PROT_WRITE
        a.imm(r10, 0x22);             // MAP_PRIVATE | MAP_ANONYMOUS
        a.imm(r8, UINT64_MAX);
        a.imm(r9, 0);
        call(9);                      // mmap
        a.alu(Alu::Cmp, rax, -4096);
        a.jcc(CC::A, no_memory);
        a.mov(r13, rax);
        a.lea(r14, body, int64_t(slot));
        a.mov(r15, r14);
        a.alu(Alu::And, r15, -4096);  // the page
        a.alu(Alu::Sub, r14, r15);
        a.mov(rdi, r13);
        a.mov(rsi, r15);
        a.imm(rcx, 4096);
        a.rep_movsb();
        a.lea(rax, dispatch);
        a.store(M{r13, 0, r14, 1}, rax);
        a.mov(rdi, r13);
        a.imm(rsi, 4096);
        a.imm(rdx, 5);                // PROT_READ | PROT_EXEC
        call(10);                     // mprotect
        a.test(rax, rax);
        a.jcc(CC::NE, no_memory);
        a.mov(rdi, r13);
        a.imm(rsi, 4096);
        a.imm(rdx, 4096);
        a.imm(r10, 3);                // MREMAP_MAYMOVE | MREMAP_FIXED
        a.mov(r8, r15);
        call(25);                     // mremap
        a.alu(Alu::Cmp, rax, r15);
        a.jcc(CC::NE, no_memory);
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
            a.imm(rsi, alloc + 2 * kGuardBytes);
            a.imm(rdx, 0);            // PROT_NONE
            a.imm(r10, 0x22);         // MAP_PRIVATE | MAP_ANONYMOUS
            a.imm(r8, UINT64_MAX);
            a.imm(r9, 0);
            a.syscall();
            a.alu(Alu::Cmp, rax, -4096);
            a.jcc(CC::A, no_memory);
            a.lea(r13, M{rax, int32_t(kGuardBytes)});
            a.imm(rax, 10);           // SYS_mprotect: everything between the two guard pages
            a.mov(rdi, r13);
            a.imm(rsi, alloc);
            a.imm(rdx, 3);            // PROT_READ | PROT_WRITE
            a.syscall();
            a.test(rax, rax);
            a.jcc(CC::NE, no_memory);
            if (R.bytes >= kSmallPagesMin && R.bytes <= kSmallPagesMax) {
                a.imm(rdx, 15);       // MADV_NOHUGEPAGE: advice only, a kernel without huge pages refuses it
                a.imm(rax, 28);       // SYS_madvise(r13, alloc, ..)
                a.syscall();
            }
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
    if (cfg.uses_cap_gate && cfg.local_stack_bytes != 0) {  // Phase 4.6R: the stack window of cap.* buffers in local.buf areas
        a.lea(rax, M{rsp, -8});       // where `call body` puts the return address
        a.store(st(offsetof(CapRuntimeState, stack_hi)), rax);
        a.alu(Alu::Sub, rax, int32_t(cfg.local_stack_bytes));
        a.store(st(offsetof(CapRuntimeState, stack_min)), rax);
    }
    a.call(body);
#ifndef JOT_GENESIS_ONLY
    if (cfg.uses_cap_gate && ((cfg.ext_ops >> kOpTtyMode) & 1u) != 0) {  // Phase 4.7A: leave the terminal as it was found
        a.mov(r13, rax);
        a.lea(rbx, Sym::Data, kCtxAt);
        emit_tty_restore(a, os, t_layout.ext_at);
        a.mov(rax, r13);
    }
#endif
    if (cfg.ret_void) a.imm(rax, 0);
    else a.normalize_rax(cfg.ret);
    exit_with_rax();

    a.bind(no_memory);
    a.imm(rax, kExitNoMemory);
    exit_with_rax();
}

#ifndef JOT_GENESIS_ONLY
// =====================================================================================================================
// Phase 4.10C: __jot_cap_dispatch of an image that uses cap.proc_* / cap.exec_* (operations 64..71)
// =====================================================================================================================
// The gate enters here. Any other operation id goes on to the dispatcher above (`base`), whose code does not change; 64..71 pass
// the same checks in the same order (context, permission, quota, buffers) and are served from HiState, which lies behind every
// other block of the zero-initialized data. The rules are those of the host (jot_cap_proc.hpp, dispatch_hi in jot_cap_io.hpp):
//   proc   CreateProcessA / fork + execve with three pipes and nothing else inherited; never a shell, never a .bat / .cmd file. A
//          child ends with this process: on Windows it is in a job object that is closed with it, on Linux it has
//          PR_SET_PDEATHSIG. Linux: from the first cap.proc_spawn on SIGPIPE is ignored, a write to a child that has gone fails.
//   exec   the sealed loader. The whole image is parsed with every offset checked. SHA-256 of the code == the record's digest ==
//          Expect64[0..32) and cert_digest == Expect64[32..64) are compared in constant time before a page is mapped, and the
//          code is hashed again in its private copy before that copy becomes [guard] RW -> RX [guard] with int3 behind its last
//          byte. The read-only data is a mapping of its own. No page is ever writable and executable; no address leaves here.
// Linux adds the raw syscalls rt_sigaction 13, dup2 33, getpid 39, fork 57, execve 59, wait4 61, kill 62, fcntl 72, getppid 110,
// prctl 157 and pipe2 293. Windows finds the functions of kHiFnNames on first use: no image imports more than before.
//
// Frame (both systems): 8 pushes + sub rsp, 136: [rsp, rsp + 32) callee shadow space, [rsp + 32, rsp + 128) stack arguments (a
// System V library finds its own from [rsp] on). Registers: rbx = &data block, r12..r15 = cap_args[0..3], rbp = a table entry.
inline void emit_dispatch_hi(Asm& a, Os os, const ExeConfig& cfg, Asm::Label base) {
    static constexpr Reg kSaved[8] = {rbx, rbp, rsi, rdi, r12, r13, r14, r15};
    static constexpr int32_t kFrame = 136;
    const Layout L = exe_layout(os, cfg);
    const LayoutScope scope(L);
    const bool win = os == Os::Windows;
    const auto has = [&](uint32_t op) { return ((cfg.ext_ops_hi >> (op - kCapOpHiMin)) & 1u) != 0; };
    const bool procs = has(kOpProcSpawn) || has(kOpProcIo) || has(kOpProcWait) || has(kOpProcKill) || has(kOpProcClose);
    const bool execs = has(kOpExecLoad) || has(kOpExecCall) || has(kOpExecFree);
    const auto hs = [&](size_t field, int index = -1, int scale = 8) { return M{rbx, int32_t(L.hi_at + field), index, scale}; };
    const auto xs = [&](size_t field) { return M{rbx, int32_t(L.ext_at + field)}; };
    const auto at = [](Reg r, size_t field) { return M{r, int32_t(field)}; };
    using H = HiState;
    const auto sys = [&](uint32_t nr) {
        a.imm(rax, nr);
        a.syscall();
    };
    const auto fn = [&](HiFn k) { a.call_mem(hs(offsetof(H, fn) + 8 * size_t(k))); };
    const auto cmp_j = [&](Reg r, int32_t v, CC c, Asm::Label to) {
        a.alu(Alu::Cmp, r, v);
        a.jcc(c, to);
    };
    const auto zero_j = [&](Reg r, Asm::Label to) {
        a.test(r, r);
        a.jcc(CC::E, to);
    };
    const auto set_j = [&](Reg r, Asm::Label to) {
        a.test(r, r);
        a.jcc(CC::NE, to);
    };
    const auto false_j = [&](Asm::Label to) {  // eax = BOOL
        a.test32(rax, rax);
        a.jcc(CC::E, to);
    };
    // The ways out. fail_as(kind) records (kind, 0); fail_os the error of the last system call (Linux: -errno in rax); done
    // returns 0, leave whatever rax holds, timed_out 0 with kErrTimeout.
    std::array<Asm::Label, kCapErrKindCount> fail_k{};
    std::array<bool, kCapErrKindCount> fail_used{};
    const auto fail_as = [&](uint32_t kind) {
        if (!fail_used[kind]) fail_k[kind] = a.label();
        fail_used[kind] = true;
        return fail_k[kind];
    };
    const Asm::Label fail_os = a.label(), done = a.label(), leave = a.label(), timed_out = a.label(), record = a.label(), out = a.label(),
                     bounds = a.label(), find = a.label(), vacant = a.label(), handle = a.label(), need_fn = a.label();
    const Asm::Label invalid = fail_as(kErrInvalidArg);

    // ---- entry: ecx = op id, rdx = &KernelCtx -----------------------------------------------------------------------------
    a.lea(rax, M{rcx, -int32_t(kCapOpHiMin)});
    a.mov32(rax, rax);
    cmp_j(rax, int32_t(kCapOpAotHiLast - kCapOpHiMin), CC::A, base);
    for (Reg r : kSaved) a.push(r);
    a.alu(Alu::Sub, rsp, kFrame);
    a.lea(rbx, Sym::Data, kCtxAt);
    a.mov32(rbp, rax);
    // 1. the one standalone KernelCtx, unmodified
    const Asm::Label bad_context = fail_as(kErrBadContext);
    a.alu(Alu::Cmp, rdx, rbx);
    a.jcc(CC::NE, bad_context);
    a.lea(rax, st(0));
    a.alu(Alu::Cmp, rax, M{rbx, kCapCtxAt});
    a.jcc(CC::NE, bad_context);
    a.load32(rax, M{rbx, kCountAt});
    a.alu(Alu::Cmp, rax, st(offsetof(CapRuntimeState, region_count)));
    a.jcc(CC::NE, bad_context);
    {
        a.imm(rcx, 0);
        const Asm::Label loop = a.here();
        a.load(rax, M{rbx, kBoundsAt, rcx, 8});
        a.alu(Alu::Cmp, rax, st(offsetof(CapRuntimeState, shadow), rcx));
        a.jcc(CC::NE, bad_context);
        a.inc(rcx);
        cmp_j(rcx, int32_t(3 * abi::kKernelCtxMaxRegions), CC::B, loop);
    }
    // 2. the capability was granted, and the image carries no ExePolicy
    a.lea(r11, Sym::Ro, cfg.ro_hi);
    a.bt(at(r11, offsetof(ExeConstHi, allowed_ops)), rbp);
    a.jcc(CC::AE, fail_as(kErrPermissionDenied));
    a.load(rax, at(r11, offsetof(ExeConstHi, policy_flags)));
    set_j(rax, fail_as(kErrPermissionDenied));
    // 3. operation quota
    a.lea(r11, Sym::Ro, cfg.ro_const);
    a.load(rax, st(offsetof(CapRuntimeState, io_ops)));
    a.alu(Alu::Cmp, rax, at(r11, offsetof(ExeConst, max_io_ops)));
    a.jcc(CC::AE, fail_as(kErrQuotaExceeded));
    a.inc(rax);
    a.store(st(offsetof(CapRuntimeState, io_ops)), rax);
    if (win) a.clear_teb_last_error();
    for (size_t k = 0; k < 4; ++k) a.load(kSaved[4 + k], M{rbx, abi::cap_arg_offset(k)});  // each argument is read once
    a.load(rax, M{rbx, abi::cap_arg_offset(4)});
    a.store(hs(offsetof(H, arg4)), rax);
    a.load(rax, M{rbx, abi::cap_arg_offset(5)});
    a.store(hs(offsetof(H, arg5)), rax);
    std::array<Asm::Label, kCapOpAotHiLast - kCapOpHiMin + 1> op{};
    for (uint32_t k = kCapOpHiMin; k <= kCapOpAotHiLast; ++k) {
        op[k - kCapOpHiMin] = a.label();
        if (has(k)) cmp_j(rbp, int32_t(k - kCapOpHiMin), CC::E, op[k - kCapOpHiMin]);
    }
    a.jmp(fail_as(kErrPermissionDenied));

    // ---- shared snippets ------------------------------------------------------------------------------------------------
    const auto in_bounds = [&](bool writable) {  // [rdi, rdi + rsi)
        a.imm(rdx, writable ? 1 : 0);
        a.call(bounds);
        false_j(fail_as(kErrBufferBounds));
    };
    const auto check_buffer = [&](Reg ptr, Reg len, bool writable) {
        a.mov(rdi, ptr);
        a.mov(rsi, len);
        in_bounds(writable);
    };
    const auto entry_of = [&](Reg h, size_t table, uint64_t slots) {  // rbp = the live entry of the handle in h
        a.mov(rdi, h);
        a.lea(rsi, hs(table));
        a.imm(rdx, slots);
        a.call(find);
        a.mov(rbp, rax);
        zero_j(rax, fail_as(kErrBadHandle));
    };
    const auto new_entry = [&](size_t table, uint64_t slots) {  // rbp = a free entry, HiState::slot its number
        a.lea(rsi, hs(table));
        a.imm(rdx, slots);
        a.call(vacant);
        a.mov(rbp, rax);
        zero_j(rax, fail_as(kErrQuotaExceeded));
    };
    const auto clear = [&](size_t field, size_t bytes) {  // whole qwords (clobbers rax, rcx)
        a.lea(rax, hs(field));
        a.imm(rcx, bytes / 8);
        const Asm::Label loop = a.here();
        a.store_imm(M{rax, -8, rcx, 8}, 0);
        a.dec(rcx);
        a.jcc(CC::NE, loop);
    };

    if (procs) {
        const Asm::Label now_ms = a.label(), tick = a.label(), ended = a.label(), kill = a.label(), drop = a.label(), peek = a.label(),
                         split = a.label(), quote = a.label();
        const auto until = [&](Reg ms) {  // HiState::deadline = now + min(ms, a day); ms is none of the volatile registers
            a.call(now_ms);
            a.imm(rdx, kProcTimeoutMaxMs);
            a.alu(Alu::Cmp, ms, rdx);
            a.cmov(CC::A, ms, rdx);
            a.alu(Alu::Add, rax, ms);
            a.store(hs(offsetof(H, deadline)), rax);
            a.store_imm(hs(offsetof(H, spin_cnt)), 0);
        };
        // ================================================================ cap.proc_spawn(exe, n, argv, n, env, n) -> handle
        if (has(kOpProcSpawn)) {
            constexpr size_t kArgv = offsetof(H, ptrs), kEnvp = kArgv + sizeof(H::ptrs[0]), kPack = offsetof(H, pack);
            const Asm::Label env_own = a.label(), entry = a.label(), key = a.label(), named = a.label(), checked = a.label(), undo = a.label();
            a.bind(op[kOpProcSpawn - kCapOpHiMin]);
            check_buffer(r12, r13, false);
            check_buffer(r14, r15, false);
            a.load(rdi, hs(offsetof(H, arg4)));
            a.load(rsi, hs(offsetof(H, arg5)));
            in_bounds(false);
            a.lea(rax, M{r13, -1});
            cmp_j(rax, int32_t(kProcPathMax - 1), CC::A, invalid);
            a.imm(rcx, 0);
            {
                const Asm::Label loop = a.here();
                a.load8(rax, M{r12, 0, rcx, 1});
                zero_j(rax, invalid);
                a.store8(hs(offsetof(H, exe), rcx, 1), rax);
                a.inc(rcx);
                a.alu(Alu::Cmp, rcx, r13);
                a.jcc(CC::B, loop);
            }
            a.imm(rax, 0);
            a.store8(hs(offsetof(H, exe), rcx, 1), rax);
            cmp_j(r15, int32_t(kProcPackMax), CC::A, invalid);
            a.load(rax, hs(offsetof(H, arg5)));
            cmp_j(rax, int32_t(kProcPackMax), CC::A, invalid);
            a.mov(rsi, r14);
            a.mov(rdx, r15);
            a.lea(rdi, hs(kPack));
            a.lea(r8, hs(kArgv + 8));
            a.call(split);
            cmp_j(rax, int32_t(kProcArgsMax), CC::A, invalid);
            a.lea(rax, hs(offsetof(H, exe)));
            a.store(hs(kArgv), rax);
            // the environment: 0 bytes inherits the one of this process, a single NUL is the empty one
            a.load(rsi, hs(offsetof(H, arg4)));
            a.load(rdx, hs(offsetof(H, arg5)));
            cmp_j(rdx, 1, CC::NE, env_own);
            a.load8(rax, M{rsi, 0});
            set_j(rax, env_own);
            a.imm(rdx, 0);
            a.bind(env_own);
            a.lea(rdi, hs(kPack + sizeof(H::pack[0])));
            a.lea(r8, hs(kEnvp));
            a.call(split);
            cmp_j(rax, int32_t(kProcArgsMax), CC::A, invalid);
            a.imm(rax, 0);
            a.store16(M{rdi, 0}, rax);  // Windows: the empty string that ends an environment block (two of them: an empty block)
            if (win) {
                a.lea(rax, hs(kPack + sizeof(H::pack[0])));
                a.mov(rcx, rdi);
                a.alu(Alu::Sub, rcx, rax);
                a.alu(Alu::Add, rcx, 2);
                a.store(hs(offsetof(H, arg4)), rcx);  // exact UTF-8 env block bytes including \0\0 (arg4 dead after split)
            }
            a.lea(rdx, hs(kEnvp));
            a.bind(entry);  // every entry is NAME=value with a name
            a.load(rsi, M{rdx, 0});
            zero_j(rsi, checked);
            a.load8(rax, M{rsi, 0});
            cmp_j(rax, '=', CC::E, invalid);
            a.bind(key);
            a.load8(rax, M{rsi, 0});
            zero_j(rax, invalid);
            cmp_j(rax, '=', CC::E, named);
            a.inc(rsi);
            a.jmp(key);
            a.bind(named);
            a.alu(Alu::Add, rdx, 8);
            a.jmp(entry);
            a.bind(checked);
            new_entry(offsetof(H, procs), kProcSlots);

            constexpr size_t kPipe = offsetof(H, pipe), kTmp = offsetof(H, tmp);
            if (win) {
                constexpr size_t kStd = offsetof(H, startup) + 80;  // hStdInput, hStdOutput, hStdError
                const Asm::Label trim = a.label(), cut = a.label(), trimmed = a.label(), is_bat = a.label(), not_batch = a.label(),
                                 clean = a.label(), no_pref = a.label(), arg = a.label(), args_done = a.label(),
                                 have_job = a.label(), each = a.label(), scan = a.label();
                // v0.5.0 (P-2): detect .bat / .cmd and launch via cmd.exe /c (lpApplicationName = NULL)
                a.imm(r15, 0);  // r15 = 1 if batch script
                a.lea(rsi, hs(offsetof(H, exe)));
                a.mov(rcx, r13);
                a.bind(trim);
                cmp_j(rcx, 4, CC::B, not_batch);
                a.load8(rax, M{rsi, -1, rcx, 1});
                cmp_j(rax, ' ', CC::E, cut);
                cmp_j(rax, '.', CC::NE, trimmed);
                a.bind(cut);
                a.dec(rcx);
                a.jmp(trim);
                a.bind(trimmed);
                a.load32(rax, M{rsi, -4, rcx, 1});
                a.imm(rdx, 0x20202000);
                a.alu(Alu::Or, rax, rdx);
                cmp_j(rax, 0x7461622E, CC::E, is_bat);  // ".bat"
                cmp_j(rax, 0x646D632E, CC::NE, not_batch);  // ".cmd"
                a.bind(is_bat);
                a.imm(r15, 1);
                a.bind(not_batch);
                a.bind(scan);  // no quote in the program name
                a.load8(rax, M{rsi, 0});
                zero_j(rax, clean);
                a.inc(rsi);
                cmp_j(rax, '"', CC::NE, scan);
                a.jmp(invalid);
                a.bind(clean);
                // v0.5.1 (F-1): when launching a .bat/.cmd via cmd.exe, reject shell metacharacters (& | < > ^ % ! " ( ) \r \n)
                {
                    const Asm::Label meta_ok = a.label(), exe_m = a.label(), exe_m_done = a.label(),
                                     arg_m_loop = a.label(), arg_m_ch = a.label(), arg_m_next = a.label();
                    zero_j(r15, meta_ok);
                    a.lea(rsi, hs(offsetof(H, exe)));
                    a.bind(exe_m);
                    a.load8(rax, M{rsi, 0});
                    zero_j(rax, exe_m_done);
                    for (uint8_t badc : {'&', '|', '<', '>', '^', '%', '!', '"', '\r', '\n'}) cmp_j(rax, badc, CC::E, invalid);
                    a.inc(rsi);
                    a.jmp(exe_m);
                    a.bind(exe_m_done);
                    a.lea(r12, hs(kArgv + 8));  // args[1..]
                    a.bind(arg_m_loop);
                    a.load(rsi, M{r12, 0});
                    zero_j(rsi, meta_ok);
                    a.bind(arg_m_ch);
                    a.load8(rax, M{rsi, 0});
                    zero_j(rax, arg_m_next);
                    for (uint8_t badc : {'&', '|', '<', '>', '^', '%', '!', '"', '(', ')', '\r', '\n'}) cmp_j(rax, badc, CC::E, invalid);
                    a.inc(rsi);
                    a.jmp(arg_m_ch);
                    a.bind(arg_m_next);
                    a.alu(Alu::Add, r12, 8);
                    a.jmp(arg_m_loop);
                    a.bind(meta_ok);
                }
                a.lea(rdi, hs(offsetof(H, cmd)));
                zero_j(r15, no_pref);
                // Prepend "cmd.exe /c \"" (12 bytes) before quoted args, closing '"' after args
                {
                    static constexpr std::string_view kCmdPre = "cmd.exe /c \"";
                    for (size_t i = 0; i < kCmdPre.size(); ++i) {
                        a.imm(rax, uint8_t(kCmdPre[i]));
                        a.store8(M{rdi, 0}, rax);
                        a.inc(rdi);
                    }
                }
                a.bind(no_pref);
                a.lea(r12, hs(kArgv));
                a.bind(arg);
                a.load(rsi, M{r12, 0});
                zero_j(rsi, args_done);
                a.call(quote);
                a.alu(Alu::Add, r12, 8);
                a.jmp(arg);
                a.bind(args_done);
                {
                    const Asm::Label no_closeq = a.label();
                    zero_j(r15, no_closeq);
                    a.imm(rax, '"');
                    a.store8(M{rdi, -1}, rax);
                    a.imm(rax, 0);
                    a.store8(M{rdi, 0}, rax);
                    a.inc(rdi);
                    const Asm::Label after_nul = a.label();
                    a.jmp(after_nul);
                    a.bind(no_closeq);
                    a.imm(rax, 0);
                    a.store8(M{rdi, -1}, rax);  // the blank behind the last argument
                    a.bind(after_nul);
                }
                a.store(hs(offsetof(H, tmp) + 24), r15);  // save is_batch across job/pipe setup
                a.lea(rax, hs(offsetof(H, cmd)));
                a.alu(Alu::Sub, rdi, rax);
                cmp_j(rdi, int32_t(kProcCmdMax), CC::A, invalid);  // with its NUL
                a.call(need_fn);
                false_j(fail_os);
                a.load(rax, hs(offsetof(H, job)));
                set_j(rax, have_job);
                a.imm(rcx, 0);
                a.imm(rdx, 0);
                fn(kHiCreateJobObjectA);
                zero_j(rax, fail_os);
                a.mov(r12, rax);
                a.store_imm(hs(offsetof(H, jobinfo) + 16), 0x2000);  // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                a.mov(rcx, rax);
                a.imm(rdx, 9);  // JobObjectExtendedLimitInformation
                a.lea(r8, hs(offsetof(H, jobinfo)));
                a.imm(r9, sizeof(H::jobinfo));
                fn(kHiSetInformationJobObject);
                false_j(fail_os);
                a.store(hs(offsetof(H, job)), r12);
                a.bind(have_job);
                clear(kPipe, sizeof(H::pipe));
                a.store_imm(hs(kTmp), 24);  // SECURITY_ATTRIBUTES {24, NULL, inherit}
                a.store_imm(hs(kTmp + 8), 0);
                a.store_imm(hs(kTmp + 16), 1);
                a.imm(r12, 0);
                a.bind(each);  // pipe r12: the child's end is the read end of pipe 0 and the write end of pipes 1 and 2
                a.mov(r14, r12);
                a.shl(r14, 4);
                a.lea(r14, hs(kPipe, r14, 1));
                a.mov(rcx, r14);
                a.lea(rdx, M{r14, 8});
                a.lea(r8, hs(kTmp));
                a.imm(r9, 65536);
                fn(kHiCreatePipe);
                false_j(undo);
                a.load(rcx, M{r14, 0});
                a.load(rax, M{r14, 8});
                a.test(r12, r12);
                a.cmov(CC::E, rcx, rax);
                a.imm(rdx, 1);  // HANDLE_FLAG_INHERIT
                a.imm(r8, 0);
                fn(kHiSetHandleInformation);
                false_j(undo);
                a.inc(r12);
                cmp_j(r12, 3, CC::B, each);
                a.store_imm(hs(kTmp), 1);  // PIPE_NOWAIT: cap.proc_io's timeout also bounds a write to a child that does not read
                a.load(rcx, hs(kPipe + 8));
                a.lea(rdx, hs(kTmp));
                a.imm(r8, 0);
                a.imm(r9, 0);
                fn(kHiSetNamedPipeHandleState);
                false_j(undo);
                // STARTUPINFOEXA: the three handles, which are all the child inherits
                clear(offsetof(H, startup), sizeof(H::startup));
                a.store_imm(hs(offsetof(H, startup)), int32_t(sizeof(H::startup)));
                a.imm(rax, 0x100);  // STARTF_USESTDHANDLES
                a.store32(hs(offsetof(H, startup) + 60), rax);
                for (size_t k = 0; k < 3; ++k) {
                    a.load(rax, hs(kPipe + 16 * k + (k == 0 ? 0 : 8)));
                    a.store(hs(kStd + 8 * k), rax);
                }
                a.lea(rcx, hs(offsetof(H, attributes)));
                a.store(hs(offsetof(H, startup) + 104), rcx);
                a.imm(rdx, 1);
                a.imm(r8, 0);
                a.lea(r9, hs(kTmp));
                a.store_imm(M{r9, 0}, int32_t(sizeof(H::attributes)));
                fn(kHiInitializeAttributes);
                false_j(undo);
                a.lea(rcx, hs(offsetof(H, attributes)));
                a.imm(rdx, 0);
                a.imm(r8, 0x20002);  // PROC_THREAD_ATTRIBUTE_HANDLE_LIST
                a.lea(r9, hs(kStd));
                a.store_imm(M{rsp, 32}, 24);
                a.store_imm(M{rsp, 40}, 0);
                a.store_imm(M{rsp, 48}, 0);
                fn(kHiUpdateAttribute);
                false_j(undo);
                // v0.5.1 (F-2): UTF-8 -> UTF-16LE conversion for CreateProcessW (exe, cmd, optional env block)
                {
                    const Asm::Label no_wexe = a.label(), no_wenv = a.label(), wenv_done = a.label();
                    a.load(rax, hs(offsetof(H, tmp) + 24));
                    set_j(rax, no_wexe);
                    a.imm(rcx, 65001);
                    a.imm(rdx, 0);
                    a.lea(r8, hs(offsetof(H, exe)));
                    a.imm(r9, uint64_t(int64_t(-1)));
                    a.lea(rax, hs(offsetof(H, wexe)));
                    a.store(M{rsp, 32}, rax);
                    a.store_imm(M{rsp, 40}, int32_t(kProcPathMax + 8));
                    fn(kHiMultiByteToWideChar);
                    false_j(undo);
                    a.bind(no_wexe);
                    a.imm(rcx, 65001);
                    a.imm(rdx, 0);
                    a.lea(r8, hs(offsetof(H, cmd)));
                    a.imm(r9, uint64_t(int64_t(-1)));
                    a.lea(rax, hs(offsetof(H, wcmd)));
                    a.store(M{rsp, 32}, rax);
                    a.store_imm(M{rsp, 40}, int32_t(kProcCmdMax + 16));
                    fn(kHiMultiByteToWideChar);
                    false_j(undo);
                    a.load(rax, hs(offsetof(H, arg5)));
                    zero_j(rax, no_wenv);
                    a.imm(rcx, 65001);
                    a.imm(rdx, 0);
                    a.lea(r8, hs(kPack + sizeof(H::pack[0])));
                    a.load(r9, hs(offsetof(H, arg4)));
                    a.lea(rax, hs(offsetof(H, wenv)));
                    a.store(M{rsp, 32}, rax);
                    a.store_imm(M{rsp, 40}, int32_t(kProcPackMax + 8));
                    fn(kHiMultiByteToWideChar);
                    false_j(undo);
                    a.lea(rax, hs(offsetof(H, wenv)));
                    a.store(M{rsp, 48}, rax);
                    a.store_imm(M{rsp, 40}, 0x80404);  // EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT | CREATE_SUSPENDED
                    a.jmp(wenv_done);
                    a.bind(no_wenv);
                    a.store_imm(M{rsp, 48}, 0);
                    a.store_imm(M{rsp, 40}, 0x80004);  // EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED
                    a.bind(wenv_done);
                }
                a.lea(rcx, hs(offsetof(H, wexe)));
                a.load(rax, hs(offsetof(H, tmp) + 24));
                a.imm(rdx, 0);
                a.test(rax, rax);
                a.cmov(CC::NE, rcx, rdx);  // .bat/.cmd: lpApplicationName = NULL so CreateProcessW runs cmd.exe /c
                a.lea(rdx, hs(offsetof(H, wcmd)));
                a.imm(r8, 0);
                a.imm(r9, 0);
                a.store_imm(M{rsp, 32}, 1);        // the handles of the list are inherited
                a.store_imm(M{rsp, 56}, 0);
                a.lea(rax, hs(offsetof(H, startup)));
                a.store(M{rsp, 64}, rax);
                a.lea(rax, hs(offsetof(H, procinfo)));
                a.store(M{rsp, 72}, rax);
                fn(kHiCreateProcessW);
                false_j(undo);
                {  // it runs only once it is in the job
                    const Asm::Label held = a.label();
                    a.load(rcx, hs(offsetof(H, job)));
                    a.load(rdx, hs(offsetof(H, procinfo)));
                    fn(kHiAssignProcessToJobObject);
                    a.test32(rax, rax);
                    a.jcc(CC::NE, held);
                    a.load_teb_last_error(rdi);
                    a.load(rcx, hs(offsetof(H, procinfo)));
                    a.imm(rdx, kProcKillCode);
                    fn(kHiTerminateProcess);
                    for (const size_t k : {0, 8}) {
                        a.load(rcx, hs(offsetof(H, procinfo) + k));
                        a.call_iat(kCloseHandle);
                    }
                    a.store_teb_last_error(rdi);
                    a.jmp(undo);
                    a.bind(held);
                }
                a.load(rcx, hs(offsetof(H, procinfo) + 8));
                fn(kHiResumeThread);
                a.load(rcx, hs(offsetof(H, procinfo) + 8));
                a.call_iat(kCloseHandle);
                for (size_t k = 0; k < 3; ++k) {
                    a.load(rcx, hs(kStd + 8 * k));
                    a.call_iat(kCloseHandle);
                    a.load(rax, hs(kPipe + 16 * k + (k == 0 ? 8 : 0)));
                    a.store(at(rbp, offsetof(HiProc, in) + 8 * k), rax);
                }
                a.load(rax, hs(offsetof(H, procinfo)));
                a.store(at(rbp, offsetof(HiProc, proc)), rax);
            } else {
                const Asm::Label each = a.label(), ignored = a.label(), child = a.label(), report = a.label(), reap = a.label(), started = a.label();
                a.imm(rax, UINT64_MAX);
                for (size_t k = 0; k < 4; ++k) a.store(hs(kPipe + 8 * k), rax);
                a.imm(r12, 0);
                a.bind(each);  // stdin, stdout, stderr and the errno of a failed execve
                a.lea(rdi, hs(kPipe, r12));
                a.imm(rsi, 0x80000);  // O_CLOEXEC
                sys(293);
                set_j(rax, undo);
                a.inc(r12);
                cmp_j(r12, 4, CC::B, each);
                a.load32(rdi, hs(kPipe + 4));
                a.imm(rsi, 4);        // F_SETFL
                a.imm(rdx, 0x800);    // O_NONBLOCK: cap.proc_io's timeout also bounds a write to a child that does not read
                sys(72);
                set_j(rax, undo);
                const auto sigpipe = [&](int32_t handler) {  // rt_sigaction(SIGPIPE, {handler, 0, 0, 0}, NULL, 8)
                    a.store_imm(hs(kTmp), handler);
                    for (size_t k = 1; k < 4; ++k) a.store_imm(hs(kTmp + 8 * k), 0);
                    a.imm(rdi, 13);
                    a.lea(rsi, hs(kTmp));
                    a.imm(rdx, 0);
                    a.imm(r10, 8);
                    sys(13);
                };
                a.load(rax, hs(offsetof(H, ready)));
                set_j(rax, ignored);
                sigpipe(1);  // SIG_IGN
                a.store_imm(hs(offsetof(H, ready)), 1);
                a.bind(ignored);
                sys(39);     // getpid
                a.mov(r14, rax);
                sys(57);     // fork
                a.test(rax, rax);
                a.jcc(CC::S, undo);
                a.jcc(CC::E, child);
                a.mov(r12, rax);
                for (size_t k = 0; k < 4; ++k) {  // the child's ends
                    const size_t f = kPipe + 8 * k + (k == 0 ? 0 : 4);
                    a.load32(rdi, hs(f));
                    sys(3);
                    a.imm(rax, UINT64_MAX);
                    a.store32(hs(f), rax);
                }
                a.store_imm(hs(kTmp), 0);
                const Asm::Label got = a.here();
                a.load32(rdi, hs(kPipe + 24));
                a.lea(rsi, hs(kTmp));
                a.imm(rdx, 4);
                sys(0);
                cmp_j(rax, -4, CC::E, got);
                a.test(rax, rax);
                a.jcc(CC::LE, started);  // the end of the pipe: execve succeeded
                a.load32(r15, hs(kTmp));
                a.bind(reap);
                a.mov(rdi, r12);
                a.imm(rsi, 0);
                a.imm(rdx, 0);
                a.imm(r10, 0);
                sys(61);
                cmp_j(rax, -4, CC::E, reap);
                a.imm(rax, 0);
                a.alu(Alu::Sub, rax, r15);
                a.jmp(undo);

                // ---- the child: its ends first move above 2 (the parent may run without standard streams), then onto 0, 1, 2
                a.bind(child);
                const auto above2 = [&](size_t field, Reg to) {
                    a.load32(rdi, hs(field));
                    a.imm(rsi, 1030);  // F_DUPFD_CLOEXEC
                    a.imm(rdx, 3);
                    sys(72);
                    a.mov(to, rax);
                };
                above2(kPipe + 28, rbp);
                above2(kPipe + 0, r12);
                above2(kPipe + 12, r13);
                above2(kPipe + 20, r15);
                for (int k = 0; k < 3; ++k) {
                    a.mov(rdi, k == 0 ? r12 : k == 1 ? r13 : r15);
                    a.imm(rsi, uint64_t(k));
                    sys(33);
                    a.test(rax, rax);
                    a.jcc(CC::S, report);
                }
                sigpipe(0);     // SIG_DFL
                a.imm(rdi, 1);  // PR_SET_PDEATHSIG
                a.imm(rsi, 9);
                a.imm(rdx, 0);
                sys(157);
                sys(110);       // getppid: the parent may have ended before that
                a.alu(Alu::Cmp, rax, r14);
                a.imm(rax, uint64_t(-3));  // -ESRCH (mov: the flags stay)
                a.jcc(CC::NE, report);
                a.lea(rdi, hs(offsetof(H, exe)));
                a.lea(rsi, hs(kArgv));
                a.lea(rdx, hs(kEnvp));
                a.load(rax, xs(offsetof(ExtState, envp)));
                a.load(rcx, hs(offsetof(H, arg5)));
                a.test(rcx, rcx);
                a.cmov(CC::E, rdx, rax);
                sys(59);
                a.bind(report);
                a.imm(rcx, 0);
                a.alu(Alu::Sub, rcx, rax);
                a.store(hs(kTmp), rcx);
                a.mov(rdi, rbp);
                a.lea(rsi, hs(kTmp));
                a.imm(rdx, 4);
                sys(1);
                a.imm(rdi, 127);
                sys(231);
                a.ud2();

                a.bind(started);
                a.load32(rdi, hs(kPipe + 24));
                sys(3);
                for (size_t k = 0; k < 3; ++k) {
                    a.load32(rax, hs(kPipe + 8 * k + (k == 0 ? 4 : 0)));
                    a.inc(rax);
                    a.store(at(rbp, offsetof(HiProc, in) + 8 * k), rax);
                }
                a.store(at(rbp, offsetof(HiProc, proc)), r12);
            }
            a.store_imm(at(rbp, offsetof(HiProc, ended)), 0);
            a.store_imm(at(rbp, offsetof(HiProc, code)), 0);
            a.store_imm(at(rbp, offsetof(HiProc, live)), 1);
            a.jmp(handle);

            const Asm::Label undo_one = a.label(), undo_next = a.label();
            a.bind(undo);  // closes what was opened; the error (Linux: rax) is reported
            a.mov(r15, rax);
            a.imm(r12, 0);
            a.bind(undo_one);
            if (win) {
                a.load(rcx, hs(kPipe, r12));
                zero_j(rcx, undo_next);
                a.load_teb_last_error(rdi);
                a.call_iat(kCloseHandle);
                a.store_teb_last_error(rdi);
            } else {
                a.load32(rdi, hs(kPipe, r12, 4));
                a.lea(rax, M{rdi, 1});
                a.shr(rax, 32);
                set_j(rax, undo_next);  // -1: not open
                sys(3);
            }
            a.bind(undo_next);
            a.inc(r12);
            cmp_j(r12, 8, CC::B, undo_one);
            a.mov(rax, r15);
            a.jmp(fail_os);
        }

        // ==================================================== cap.proc_io(handle, stream, buf, len, timeout_ms) -> bytes | ready
        if (has(kOpProcIo)) {
            constexpr int32_t kClose = int32_t(kProcIoCloseStdin);
            const Asm::Label data = a.label(), opened = a.label(), close_in = a.label(), ready = a.label(), write = a.label(), read = a.label();
            a.bind(op[kOpProcIo - kCapOpHiMin]);
            check_buffer(r14, r15, true);
            entry_of(r12, offsetof(H, procs), kProcSlots);
            cmp_j(r13, int32_t(kProcIoPoll), CC::A, invalid);
            cmp_j(r13, kClose, CC::B, data);
            set_j(r15, invalid);  // neither closing stdin nor a poll has a buffer
            cmp_j(r13, kClose, CC::E, close_in);
            a.jmp(ready);
            a.bind(data);
            set_j(r13, opened);
            a.load(rax, at(rbp, offsetof(HiProc, in)));
            zero_j(rax, invalid);
            a.bind(opened);
            a.load(rax, st(offsetof(CapRuntimeState, io_bytes)));
            a.alu(Alu::Add, rax, r15);
            a.jcc(CC::B, fail_as(kErrQuotaExceeded));
            a.lea(r11, Sym::Ro, cfg.ro_const);
            a.alu(Alu::Cmp, rax, at(r11, offsetof(ExeConst, max_io_bytes)));
            a.jcc(CC::A, fail_as(kErrQuotaExceeded));
            zero_j(r15, done);
            a.bind(ready);
            a.load(r12, hs(offsetof(H, arg4)));
            until(r12);
            zero_j(r13, write);
            cmp_j(r13, int32_t(kProcIoPoll), CC::NE, read);
            {  // poll: r12 = the mask
                const Asm::Label again = a.here(), alive = a.label(), some = a.label();
                a.imm(r12, 0);
                a.call(ended);
                zero_j(rax, alive);
                a.imm(r12, kProcExited);
                a.bind(alive);
                for (const auto& [field, bit] : {std::pair<size_t, uint64_t>{offsetof(HiProc, out), kProcReadyOut}, {offsetof(HiProc, err), kProcReadyErr}}) {
                    const Asm::Label none = a.label();
                    a.lea(rsi, at(rbp, field));
                    a.load(rax, M{rsi, 0});
                    zero_j(rax, none);  // its end was read
                    a.call(peek);
                    zero_j(rax, none);
                    a.alu(Alu::Or, r12, int32_t(bit));
                    a.bind(none);
                }
                set_j(r12, some);
                a.call(tick);
                set_j(rax, again);
                a.bind(some);
                a.mov(rax, r12);
                a.jmp(leave);
            }
            {  // write: r12 = bytes accepted
                const Asm::Label again = a.label(), full = a.label(), finish = a.label(), broken = a.label();
                a.bind(write);
                a.imm(r12, 0);
                a.bind(again);
                a.mov(r13, r15);
                a.alu(Alu::Sub, r13, r12);  // what is left
                a.imm(rax, win ? 65536u : 1u << 20);
                a.alu(Alu::Cmp, r13, rax);
                a.cmov(CC::A, r13, rax);
                if (win) {  // a pipe in PIPE_NOWAIT mode takes a write whole or not at all: smaller pieces fill what is left of it
                    const Asm::Label piece = a.here(), some = a.label();
                    a.load(rcx, at(rbp, offsetof(HiProc, in)));
                    a.lea(rdx, M{r14, 0, r12, 1});
                    a.mov(r8, r13);
                    a.lea(r9, hs(offsetof(H, tmp)));
                    a.store_imm(M{r9, 0}, 0);
                    a.store_imm(M{rsp, 32}, 0);
                    a.call_iat(kWriteFile);
                    false_j(broken);
                    a.load32(rax, hs(offsetof(H, tmp)));
                    set_j(rax, some);
                    a.shr(r13, 1);
                    a.jcc(CC::NE, piece);
                    a.jmp(full);
                    a.bind(some);
                } else {
                    a.load(rdi, at(rbp, offsetof(HiProc, in)));
                    a.dec(rdi);
                    a.lea(rsi, M{r14, 0, r12, 1});
                    a.mov(rdx, r13);
                    sys(1);
                    cmp_j(rax, -4, CC::E, again);  // EINTR
                    cmp_j(rax, -11, CC::E, full);  // EAGAIN
                    a.test(rax, rax);
                    a.jcc(CC::S, broken);
                }
                a.alu(Alu::Add, r12, rax);
                a.alu(Alu::Cmp, r12, r15);
                a.jcc(CC::B, again);
                a.bind(finish);
                a.alu(Alu::Add, st(offsetof(CapRuntimeState, io_bytes)), r12);
                a.mov(rax, r12);
                set_j(rax, leave);
                a.jmp(timed_out);
                a.bind(full);
                a.call(tick);
                set_j(rax, again);
                a.jmp(finish);
                a.bind(broken);  // the child no longer reads
                a.alu(Alu::Add, st(offsetof(CapRuntimeState, io_bytes)), r12);
                a.jmp(fail_os);
            }
            {  // read stream r13: r12 = &its pipe
                const Asm::Label again = a.label(), some = a.label(), end = a.label();
                a.bind(read);
                a.lea(r12, M{rbp, int32_t(offsetof(HiProc, in)), r13, 8});
                a.load(rax, M{r12, 0});
                zero_j(rax, done);  // its end was read before
                a.bind(again);
                a.mov(rsi, r12);
                a.call(peek);
                cmp_j(rax, 1, CC::E, some);
                cmp_j(rax, -1, CC::E, end);
                set_j(rax, fail_os);
                a.call(tick);
                set_j(rax, again);
                a.jmp(timed_out);
                a.bind(some);
                a.imm(rax, 1u << 20);
                a.alu(Alu::Cmp, r15, rax);
                a.cmov(CC::A, r15, rax);
                if (win) {
                    a.load(rcx, M{r12, 0});
                    a.mov(rdx, r14);
                    a.mov(r8, r15);
                    a.lea(r9, hs(offsetof(H, tmp)));
                    a.store_imm(M{r9, 0}, 0);
                    a.store_imm(M{rsp, 32}, 0);
                    a.call_iat(kReadFile);
                    false_j(fail_os);
                    a.load32(rax, hs(offsetof(H, tmp)));
                } else {
                    a.load(rdi, M{r12, 0});
                    a.dec(rdi);
                    a.mov(rsi, r14);
                    a.mov(rdx, r15);
                    sys(0);
                    cmp_j(rax, -4, CC::E, some);
                    a.test(rax, rax);
                    a.jcc(CC::S, fail_os);
                }
                zero_j(rax, end);
                a.alu(Alu::Add, st(offsetof(CapRuntimeState, io_bytes)), rax);
                a.jmp(leave);
                a.bind(end);
                a.mov(rsi, r12);
                a.call(drop);
                a.jmp(done);
            }
            a.bind(close_in);
            a.lea(rsi, at(rbp, offsetof(HiProc, in)));
            a.call(drop);
            a.jmp(done);
        }
        // ==================================================================== cap.proc_wait(handle, timeout_ms, out u64[2]) -> 0
        if (has(kOpProcWait)) {
            const Asm::Label again = a.label(), over = a.label();
            a.bind(op[kOpProcWait - kCapOpHiMin]);
            a.mov(rdi, r14);
            a.imm(rsi, 16);
            in_bounds(true);
            entry_of(r12, offsetof(H, procs), kProcSlots);
            until(r13);
            a.bind(again);
            a.call(ended);
            set_j(rax, over);
            a.call(tick);
            set_j(rax, again);
            a.store_imm(M{r14, 0}, 0);
            a.store_imm(M{r14, 8}, 0);
            a.jmp(fail_as(kErrTimeout));
            a.bind(over);
            a.store_imm(M{r14, 0}, 1);
            a.load(rax, at(rbp, offsetof(HiProc, code)));
            a.store(M{r14, 8}, rax);
            a.jmp(done);
        }
        // ========================================================================== cap.proc_kill(handle), cap.proc_close(handle)
        if (has(kOpProcKill)) {
            a.bind(op[kOpProcKill - kCapOpHiMin]);
            entry_of(r12, offsetof(H, procs), kProcSlots);
            a.call(kill);
            a.jmp(done);
        }
        if (has(kOpProcClose)) {
            a.bind(op[kOpProcClose - kCapOpHiMin]);
            entry_of(r12, offsetof(H, procs), kProcSlots);
            a.lea(rsi, at(rbp, offsetof(HiProc, in)));
            a.call(drop);
            a.call(kill);
            a.lea(rsi, at(rbp, offsetof(HiProc, out)));
            a.call(drop);
            a.lea(rsi, at(rbp, offsetof(HiProc, err)));
            a.call(drop);
            if (win) {
                a.load(rcx, at(rbp, offsetof(HiProc, proc)));
                a.call_iat(kCloseHandle);
            }
            a.store_imm(at(rbp, offsetof(HiProc, live)), 0);
            a.load(rax, at(rbp, offsetof(HiProc, closes)));
            a.inc(rax);
            a.store(at(rbp, offsetof(HiProc, closes)), rax);
            a.jmp(done);
        }

        // ---- subroutines (rbp = the HiProc; r12..r15 keep their values) ----------------------------------------------------
        a.bind(ended);  // -> rax = 1: the child has ended and HiProc::code is its exit code; 0: it runs
        {
            const Asm::Label yes = a.label(), no = a.label();
            a.alu(Alu::Sub, rsp, 40);
            a.load(rax, at(rbp, offsetof(HiProc, ended)));
            set_j(rax, yes);
            if (win) {
                a.load(rcx, at(rbp, offsetof(HiProc, proc)));
                a.imm(rdx, 0);
                fn(kHiWaitForSingleObject);
                a.test32(rax, rax);
                a.jcc(CC::NE, no);
                a.store_imm(hs(offsetof(H, tmp)), 0);
                a.load(rcx, at(rbp, offsetof(HiProc, proc)));
                a.lea(rdx, hs(offsetof(H, tmp)));
                fn(kHiGetExitCodeProcess);
                a.load32(rax, hs(offsetof(H, tmp)));
            } else {
                const Asm::Label have = a.label(), exited = a.label();
                a.load(rdi, at(rbp, offsetof(HiProc, proc)));
                a.lea(rsi, hs(offsetof(H, tmp)));
                a.store_imm(M{rsi, 0}, 0);
                a.imm(rdx, 1);  // WNOHANG
                a.imm(r10, 0);
                sys(61);
                zero_j(rax, no);
                cmp_j(rax, -4, CC::E, no);
                a.load32(rax, hs(offsetof(H, tmp)));
                a.mov(rcx, rax);
                a.alu(Alu::And, rcx, 0x7F);
                a.jcc(CC::E, exited);
                a.lea(rax, M{rcx, 128});  // ended by signal rcx
                a.jmp(have);
                a.bind(exited);
                a.shr(rax, 8);
                a.alu(Alu::And, rax, 0xFF);
                a.bind(have);
            }
            a.store(at(rbp, offsetof(HiProc, code)), rax);
            a.store_imm(at(rbp, offsetof(HiProc, ended)), 1);
            a.bind(yes);
            a.imm(rax, 1);
            a.alu(Alu::Add, rsp, 40);
            a.ret();
            a.bind(no);
            a.imm(rax, 0);
            a.alu(Alu::Add, rsp, 40);
            a.ret();
        }
        a.bind(kill);  // ends the child if it still runs, and reaps it
        {
            const Asm::Label over = a.label();
            a.alu(Alu::Sub, rsp, 40);
            a.call(ended);
            set_j(rax, over);
            if (win) {
                a.load(rcx, at(rbp, offsetof(HiProc, proc)));
                a.imm(rdx, kProcKillCode);
                fn(kHiTerminateProcess);
                a.load(rcx, at(rbp, offsetof(HiProc, proc)));
                a.imm(rdx, 0xFFFFFFFFu);
                fn(kHiWaitForSingleObject);
                a.call(ended);
            } else {
                a.load(rdi, at(rbp, offsetof(HiProc, proc)));
                a.imm(rsi, 9);
                sys(62);
                const Asm::Label wait = a.here();
                a.load(rdi, at(rbp, offsetof(HiProc, proc)));
                a.lea(rsi, hs(offsetof(H, tmp)));
                a.imm(rdx, 0);
                a.imm(r10, 0);
                sys(61);
                cmp_j(rax, -4, CC::E, wait);
                a.load32(rax, hs(offsetof(H, tmp)));
                a.mov(rcx, rax);
                a.shr(rax, 8);
                a.alu(Alu::And, rax, 0xFF);  // it may have exited by itself just before
                a.imm(rdx, kProcKillCode);
                a.test_imm(rcx, 0x7F);
                a.cmov(CC::NE, rax, rdx);
                a.store(at(rbp, offsetof(HiProc, code)), rax);
                a.store_imm(at(rbp, offsetof(HiProc, ended)), 1);
            }
            a.bind(over);
            a.alu(Alu::Add, rsp, 40);
            a.ret();
        }
        a.bind(drop);  // closes the pipe end at [rsi]
        {
            const Asm::Label closed = a.label();
            const Reg h = win ? rcx : rdi;
            a.load(h, M{rsi, 0});
            zero_j(h, closed);
            a.store_imm(M{rsi, 0}, 0);
            if (win) {
                a.alu(Alu::Sub, rsp, 40);
                a.call_iat(kCloseHandle);
                a.alu(Alu::Add, rsp, 40);
            } else {
                a.dec(rdi);
                sys(3);
            }
            a.bind(closed);
            a.ret();
        }
        a.bind(peek);  // the pipe at [rsi] -> rax = 1: bytes to read, 0: none yet, -1: its end, else an error (Linux: -errno)
        if (win) {
            const Asm::Label failed = a.label(), end = a.label();
            a.alu(Alu::Sub, rsp, 56);
            a.load(rcx, M{rsi, 0});
            a.imm(rdx, 0);
            a.imm(r8, 0);
            a.imm(r9, 0);
            a.store_imm(hs(offsetof(H, tmp)), 0);
            a.lea(rax, hs(offsetof(H, tmp)));
            a.store(M{rsp, 32}, rax);
            a.store_imm(M{rsp, 40}, 0);
            fn(kHiPeekNamedPipe);
            false_j(failed);
            a.load32(rcx, hs(offsetof(H, tmp)));
            a.imm(rax, 0);
            zero_j(rcx, end);
            a.inc(rax);
            a.jmp(end);
            a.bind(failed);
            a.load_teb_last_error(rcx);
            a.imm(rax, UINT64_MAX - 1);
            cmp_j(rcx, 109, CC::NE, end);  // ERROR_BROKEN_PIPE
            a.inc(rax);
            a.clear_teb_last_error();
            a.bind(end);
            a.alu(Alu::Add, rsp, 56);
            a.ret();
        } else {
            const Asm::Label end = a.label();
            a.load(rax, M{rsi, 0});
            a.dec(rax);
            a.imm(rcx, uint64_t(1) << 32);  // struct pollfd {fd, POLLIN, 0}
            a.alu(Alu::Or, rax, rcx);
            a.lea(rdi, hs(offsetof(H, tmp)));
            a.store(M{rdi, 0}, rax);
            a.imm(rsi, 1);
            a.imm(rdx, 0);
            sys(7);
            zero_j(rax, end);
            a.imm(rcx, 0);
            a.alu(Alu::Cmp, rax, -4);  // EINTR: look again
            a.cmov(CC::E, rax, rcx);
            cmp_j(rax, 1, CC::NE, end);
            a.load16(rcx, hs(offsetof(H, tmp) + 6));
            a.test_imm(rcx, 1);
            a.jcc(CC::NE, end);
            a.imm(rax, UINT64_MAX);
            a.bind(end);
            a.ret();
        }
        a.bind(tick);  // between two looks at a child: rax = 0 once HiState::deadline has passed, else 1 a millisecond later
        {
            const Asm::Label over = a.label();
            a.alu(Alu::Sub, rsp, 40);
            a.call(now_ms);
            a.mov(rcx, rax);
            a.imm(rax, 0);
            a.alu(Alu::Cmp, rcx, hs(offsetof(H, deadline)));
            a.jcc(CC::AE, over);
            if (win) {
                // v0.5.0 (P-2): 64 fast Sleep(0) yields before Sleep(1) for sub-ms cap.proc_io latency
                const Asm::Label do_slp = a.label();
                a.load(rax, hs(offsetof(H, spin_cnt)));
                a.imm(rcx, 1);
                cmp_j(rax, 64, CC::AE, do_slp);
                a.inc(rax);
                a.store(hs(offsetof(H, spin_cnt)), rax);
                a.imm(rcx, 0);
                a.bind(do_slp);
                a.call_iat(kSleep);
            } else {
                a.lea(rdi, hs(offsetof(H, ts)));
                a.store_imm(M{rdi, 0}, 0);
                a.store_imm(M{rdi, 8}, 1000000);
                a.imm(rsi, 0);
                sys(35);
            }
            a.imm(rax, 1);
            a.bind(over);
            a.alu(Alu::Add, rsp, 40);
            a.ret();
        }
        a.bind(now_ms);  // -> rax = monotonic milliseconds
        a.alu(Alu::Sub, rsp, 40);
        if (win) {
            a.lea(rcx, hs(offsetof(H, ts)));
            a.call_iat(kQueryPerformanceCounter);
            a.lea(rcx, hs(offsetof(H, ts) + 8));
            a.call_iat(kQueryPerformanceFrequency);
            a.load(rax, hs(offsetof(H, ts)));
            a.imm(rcx, 1000);
            a.mul(rcx);
            a.load(rcx, hs(offsetof(H, ts) + 8));
            a.div(rcx);
        } else {
            a.imm(rdi, 1);  // CLOCK_MONOTONIC
            a.lea(rsi, hs(offsetof(H, ts)));
            sys(228);
            a.load(rax, hs(offsetof(H, ts) + 8));
            a.imm(rdx, 0);
            a.imm(rcx, 1000000);
            a.div(rcx);
            a.mov(r8, rax);
            a.load(rax, hs(offsetof(H, ts)));
            a.imm(rcx, 1000);
            a.mul(rcx);
            a.alu(Alu::Add, rax, r8);
        }
        a.alu(Alu::Add, rsp, 40);
        a.ret();
        a.bind(split);  // copies [rsi, rsi + rdx) to rdi, stores the address of every NUL-terminated string in the copy at r8.. and
        {               // then 0 -> rax = how many (more than kProcArgsMax: too many), rdi = the end of the copy
            const Asm::Label next = a.label(), ch = a.label(), put = a.label(), over = a.label();
            a.alu(Alu::Add, rdx, rsi);
            a.imm(r9, 0);
            a.bind(next);
            a.alu(Alu::Cmp, rsi, rdx);
            a.jcc(CC::AE, over);
            cmp_j(r9, int32_t(kProcArgsMax), CC::A, over);
            a.store(M{r8, 0, r9, 8}, rdi);
            a.inc(r9);
            a.bind(ch);
            a.imm(rax, 0);
            a.alu(Alu::Cmp, rsi, rdx);
            a.jcc(CC::AE, put);  // the last string may lack its NUL
            a.load8(rax, M{rsi, 0});
            a.inc(rsi);
            a.bind(put);
            a.store8(M{rdi, 0}, rax);
            a.inc(rdi);
            set_j(rax, ch);
            a.jmp(next);
            a.bind(over);
            a.store_imm(M{r8, 0, r9, 8}, 0);
            a.mov(rax, r9);
            a.ret();
        }
        if (win) {
            a.bind(quote);  // appends the string at rsi and a blank to rdi the way the C runtime of the child splits its command
            {               // line again: always quoted, a run of backslashes doubled exactly when a quote follows it
                const Asm::Label ch = a.label(), end = a.label(), plain = a.label(), slash = a.label();
                const auto put = [&](char c) {
                    a.imm(rax, uint8_t(c));
                    a.store8(M{rdi, 0}, rax);
                    a.inc(rdi);
                };
                const auto slashes = [&] {  // rcx more of them
                    const Asm::Label one = a.here(), none = a.label();
                    zero_j(rcx, none);
                    put('\\');
                    a.dec(rcx);
                    a.jmp(one);
                    a.bind(none);
                };
                put('"');
                a.imm(rcx, 0);  // the backslashes just before
                a.bind(ch);
                a.load8(rdx, M{rsi, 0});
                a.inc(rsi);
                zero_j(rdx, end);
                cmp_j(rdx, '"', CC::NE, plain);
                a.inc(rcx);
                slashes();
                a.bind(plain);
                a.inc(rcx);
                cmp_j(rdx, '\\', CC::E, slash);
                a.imm(rcx, 0);
                a.bind(slash);
                a.store8(M{rdi, 0}, rdx);
                a.inc(rdi);
                a.jmp(ch);
                a.bind(end);
                slashes();
                put('"');
                put(' ');
                a.ret();
            }
        }
    }

    std::vector<std::pair<std::string, Asm::Label>> texts;  // literals behind the code, one label per distinct text
    if (execs) {
        const Asm::Label sha = a.label(), rd = a.label(), name_is = a.label(), line = a.label(), unhex = a.label(), same = a.label(), unmap = a.label();
        const auto text = [&](std::string s) {
            for (const auto& [t, l] : texts) {
                if (t == s) return l;
            }
            texts.emplace_back(std::move(s), a.label());
            return texts.back().second;
        };
        // =================================================================== cap.exec_load(image, n, expect64, 64) -> handle
        if (has(kOpExecLoad)) {
            constexpr size_t kText = offsetof(H, sec), kRo = kText + 32, kCert = kText + 64;  // {va, offset, bytes, how many}
            const Asm::Label elf = a.label(), sections = a.label(), stage1 = a.label(), bound = a.label();
            a.bind(op[kOpExecLoad - kCapOpHiMin]);
            check_buffer(r12, r13, false);
            check_buffer(r14, r15, false);
            cmp_j(r15, int32_t(kExecExpectBytes), CC::NE, invalid);
            a.store(hs(offsetof(H, arg4)), r12);
            new_entry(offsetof(H, execs), kExecSlots);
            a.lea(rax, M{r13, -512});
            cmp_j(rax, int32_t(kExecImageMax - 512), CC::A, invalid);
            clear(offsetof(H, sec), sizeof(H::sec));
            const auto field = [&](Reg from, int32_t disp) {  // rax = the 8 bytes at image offset from + disp (clobbers rcx)
                a.lea(rax, M{from, disp});
                a.call(rd);
            };
            const auto le8 = [](std::string_view s) {
                uint64_t v = 0;
                for (size_t k = 0; k < 8; ++k) v |= uint64_t(uint8_t(s[k])) << (8 * k);
                return v;
            };
            const auto low16 = [&](Reg r) { a.alu(Alu::And, r, 0xFFFF); };
            const auto is = [&](int32_t v) { cmp_j(rax, v, CC::NE, invalid); };
            // ---- the container: r12 = image, r13 = its bytes, r15 = section headers left, rsi = offset of the next one
            a.load32(rax, M{r12, 0});
            low16(rax);
            cmp_j(rax, 0x5A4D, CC::NE, elf);
            a.store_imm(hs(offsetof(H, pe)), 1);
            {
                a.load32(rdi, M{r12, 60});
                field(rdi, 0);
                a.mov32(rdx, rax);
                cmp_j(rdx, 0x4550, CC::NE, invalid);        // "PE\0\0"
                field(rdi, 4);
                a.mov(r15, rax);
                low16(rax);
                is(0x8664);
                a.shr(r15, 16);
                low16(r15);                                 // NumberOfSections
                a.lea(rax, M{r15, -1});
                cmp_j(rax, 15, CC::A, invalid);
                field(rdi, 20);
                a.mov(rsi, rax);
                low16(rsi);                                 // SizeOfOptionalHeader
                a.lea(rsi, M{rsi, 24, rdi, 1});
                a.test_imm(rax, 0x20000000);                // IMAGE_FILE_DLL
                a.jcc(CC::E, invalid);
                a.shr(rax, 32);
                low16(rax);
                is(0x20B);                                  // PE32+
                field(rdi, 24 + 120);
                set_j(rax, invalid);                        // a pure unit imports nothing
                const Asm::Label next = a.here(), skip = a.label(), take = a.label();
                field(rsi, 0);
                for (const auto& [name, to] : {std::pair<uint64_t, size_t>{le8(std::string_view(".text\0\0\0", 8)), kText},
                                               {le8(std::string_view(".rdata\0\0", 8)), kRo}, {le8(".jotcert"), kCert}}) {
                    a.lea(rdi, hs(to));
                    a.imm(rcx, name);
                    a.alu(Alu::Cmp, rax, rcx);
                    a.jcc(CC::E, take);
                }
                a.jmp(skip);
                a.bind(take);
                field(rsi, 8);
                a.mov32(rdx, rax);                          // VirtualSize
                a.shr(rax, 32);
                a.store(M{rdi, 0}, rax);
                field(rsi, 16);
                a.mov32(rcx, rax);                          // SizeOfRawData
                a.alu(Alu::Cmp, rcx, rdx);
                a.cmov(CC::B, rdx, rcx);
                a.shr(rax, 32);
                a.store(M{rdi, 8}, rax);
                a.store(M{rdi, 16}, rdx);
                a.alu(Alu::Add, rax, rdx);
                a.alu(Alu::Cmp, rax, r13);
                a.jcc(CC::A, invalid);
                a.load(rax, M{rdi, 24});
                a.inc(rax);
                a.store(M{rdi, 24}, rax);
                a.bind(skip);
                a.alu(Alu::Add, rsi, 40);
                a.dec(r15);
                a.jcc(CC::NE, next);
                a.jmp(sections);
            }
            a.bind(elf);
            a.store_imm(hs(offsetof(H, pe)), 0);
            {
                a.load(rax, M{r12, 0});
                a.shl(rax, 8);
                a.imm(rcx, 0x010102464C457F00ull);          // \x7F ELF, 64-bit, little-endian, version 1
                a.alu(Alu::Cmp, rax, rcx);
                a.jcc(CC::NE, invalid);
                a.load32(rax, M{r12, 16});
                is(0x3E0003);                               // ET_DYN, EM_X86_64
                a.load32(rax, M{r12, 56});
                a.shr(rax, 16);
                is(64);                                     // e_shentsize
                a.load32(r15, M{r12, 60});
                a.mov(rdi, r15);
                a.shr(rdi, 16);                             // e_shstrndx
                low16(r15);                                 // e_shnum
                a.lea(rax, M{r15, -1});
                cmp_j(rax, 31, CC::A, invalid);
                a.alu(Alu::Cmp, rdi, r15);
                a.jcc(CC::AE, invalid);
                a.load(rsi, M{r12, 40});
                a.alu(Alu::Cmp, rsi, r13);
                a.jcc(CC::A, invalid);
                a.mov(rax, r15);
                a.shl(rax, 6);
                a.alu(Alu::Add, rax, rsi);
                a.alu(Alu::Cmp, rax, r13);
                a.jcc(CC::A, invalid);
                a.shl(rdi, 6);
                a.alu(Alu::Add, rdi, rsi);
                field(rdi, 24);
                a.alu(Alu::Cmp, rax, r13);
                a.jcc(CC::A, invalid);
                a.mov(r8, rax);                             // the section names
                const Asm::Label next = a.here(), skip = a.label(), take = a.label();
                field(rsi, 0);
                a.mov32(r9, rax);
                a.alu(Alu::Add, r9, r8);
                for (const auto& [name, to] : {std::pair<std::string_view, size_t>{std::string_view(".text\0", 6), kText},
                                               {std::string_view(".rodata\0", 8), kRo}, {std::string_view(".note.jot.cert\0", 15), kCert}}) {
                    a.lea(rdi, hs(to));
                    a.lea(rdx, text(std::string(name)));
                    a.imm(rcx, name.size());
                    a.call(name_is);
                    a.jcc(CC::E, take);
                }
                a.jmp(skip);
                a.bind(take);
                for (int32_t k = 0; k < 3; ++k) {
                    field(rsi, 16 + 8 * k);
                    a.store(M{rdi, 8 * k}, rax);
                }
                a.alu(Alu::Cmp, rax, r13);
                a.jcc(CC::A, invalid);
                a.mov(rcx, r13);
                a.alu(Alu::Sub, rcx, rax);
                a.alu(Alu::Cmp, rcx, M{rdi, 8});
                a.jcc(CC::B, invalid);
                a.load(rax, M{rdi, 24});
                a.inc(rax);
                a.store(M{rdi, 24}, rax);
                a.bind(skip);
                a.alu(Alu::Add, rsi, 64);
                a.dec(r15);
                a.jcc(CC::NE, next);
            }
            a.bind(sections);
            for (const size_t s : {kText, kRo, kCert}) {
                a.load(rax, hs(s + 24));
                is(1);
            }
            a.load(rax, hs(kText + 16));
            zero_j(rax, invalid);
            a.load(rax, hs(kRo + 16));
            a.alu(Alu::Sub, rax, 64);
            cmp_j(rax, int32_t(kExecRodataMax - 64), CC::A, invalid);
            a.load(rax, hs(kRo));
            a.test_imm(rax, 63);
            a.jcc(CC::NE, invalid);
            // ---- the record: from its magic (behind at most a note header) to the first NUL or the end of the section
            {
                const Asm::Label try_at = a.label(), next = a.label(), found = a.label(), ch = a.label(), end = a.label();
                a.load(rsi, hs(kCert + 8));
                a.alu(Alu::Add, rsi, r12);
                a.load(rdi, hs(kCert + 16));
                a.imm(rcx, 74);
                a.alu(Alu::Cmp, rcx, rdi);
                a.cmov(CC::A, rcx, rdi);
                a.alu(Alu::Add, rdi, rsi);
                a.alu(Alu::Sub, rcx, 10);
                a.jcc(CC::S, invalid);
                a.alu(Alu::Add, rcx, rsi);                  // the last place it can begin
                a.imm(r8, le8("JOT-AOT/"));
                a.bind(try_at);
                a.alu(Alu::Cmp, r8, M{rsi, 0});
                a.jcc(CC::NE, next);
                a.load16(rax, M{rsi, 8});
                cmp_j(rax, 0x0A31, CC::E, found);           // "1\n"
                a.bind(next);
                a.inc(rsi);
                a.alu(Alu::Cmp, rsi, rcx);
                a.jcc(CC::BE, try_at);
                a.jmp(invalid);
                a.bind(found);
                a.store(hs(offsetof(H, rec)), rsi);
                a.bind(ch);
                a.alu(Alu::Cmp, rsi, rdi);
                a.jcc(CC::AE, end);
                a.load8(rax, M{rsi, 0});
                zero_j(rax, end);
                a.inc(rsi);
                a.jmp(ch);
                a.bind(end);
                a.store(hs(offsetof(H, rec_end)), rsi);
            }
            // rax = the value of the record's only line `key`, rdx its bytes (0: none, or a second one; rcx = how many)
            const auto value = [&](const std::string& key) {
                a.lea(rsi, text(key));
                a.imm(rcx, key.size());
                a.call(line);
            };
            const auto need_line = [&](const std::string& key, const std::string& v) {  // exactly one line `key`, and it is key + v
                value(key);
                zero_j(rax, invalid);
                cmp_j(rdx, int32_t(v.size()), CC::NE, invalid);
                for (size_t k = 0; k < v.size(); ++k) {
                    a.cmp8(M{rax, int32_t(k)}, uint8_t(v[k]));
                    a.jcc(CC::NE, invalid);
                }
            };
            const auto digest_of = [&](const std::string& key, size_t to, Asm::Label bad) {
                value(key);
                zero_j(rax, bad);
                cmp_j(rdx, 64, CC::NE, bad);
                a.mov(rsi, rax);
                a.lea(rdi, hs(to));
                a.call(unhex);
                zero_j(rax, bad);
            };
            {
                const Asm::Label is_elf = a.label(), format = a.label();
                a.load(rax, hs(offsetof(H, pe)));
                zero_j(rax, is_elf);
                need_line("format=", "dll");
                a.jmp(format);
                a.bind(is_elf);
                need_line("format=", "elf-so");
                a.bind(format);
            }
            digest_of("sha256_code=", offsetof(H, claimed), stage1);
            {  // ---- Stage 0: the code is the last code_bytes of .text, entered with rcx, rdx, r8, r9 = &KernelCtxExt
                const Asm::Label pure = a.label(), digit = a.label(), no_pool = a.label();
                value("granted_caps=");
                zero_j(rcx, pure);                          // such a line is only there when something is granted
                need_line("granted_caps=", "none");
                a.bind(pure);
                need_line("arch=", "x86_64");
                value("code_bytes=");
                zero_j(rax, invalid);
                a.lea(rcx, M{rdx, -1});
                cmp_j(rcx, 6, CC::A, invalid);
                a.alu(Alu::Add, rdx, rax);
                a.imm(rdi, 0);
                a.bind(digit);
                a.load8(rcx, M{rax, 0});
                a.alu(Alu::Sub, rcx, '0');
                cmp_j(rcx, 9, CC::A, invalid);
                a.lea(rdi, M{rdi, 0, rdi, 4});
                a.lea(rdi, M{rcx, 0, rdi, 2});              // 10 * n + digit
                a.inc(rax);
                a.alu(Alu::Cmp, rax, rdx);
                a.jcc(CC::B, digit);
                zero_j(rdi, invalid);
                a.load(rax, hs(kText + 16));
                a.alu(Alu::Sub, rax, rdi);
                a.jcc(CC::B, invalid);
                a.alu(Alu::Add, rax, hs(kText + 8));
                a.alu(Alu::Add, rax, r12);
                a.store(hs(offsetof(H, code)), rax);
                a.store(hs(offsetof(H, code_len)), rdi);
                a.store_imm(hs(offsetof(H, entry)), 0);
                a.store_imm(hs(offsetof(H, form)), 0);
                a.load(rcx, hs(kRo + 16));
                cmp_j(rcx, 2184, CC::B, invalid);
                a.imm(rax, 0);
                cmp_j(rcx, 2240, CC::BE, no_pool);          // JotRodata, the zero word, both digests, align 64: the @const pool
                a.imm(rax, 2240);
                a.bind(no_pool);
                a.store(hs(offsetof(H, pool)), rax);
                digest_of("cert_digest=", offsetof(H, cert), invalid);
                digest_of("record_sha256=", offsetof(H, digest), invalid);
                value("record_sha256=");                    // it covers every line before its own
                a.load(rsi, hs(offsetof(H, rec)));
                a.lea(rdx, M{rax, -14});
                a.alu(Alu::Sub, rdx, rsi);
                a.lea(rdi, hs(offsetof(H, frame)));
                a.call(sha);
                a.lea(rsi, hs(offsetof(H, frame)));
                a.lea(rdi, hs(offsetof(H, digest)));
                a.imm(r9, 0);
                a.call(same);
                set_j(r9, invalid);
                a.jmp(bound);
            }
            a.bind(stage1);
            {  // ---- Stage 1: the whole .text, whose code follows the C ABI of the container; the entry comes from the hashed bytes
                const Asm::Label is_elf = a.label(), have_stub = a.label(), plain = a.label(), rel32 = a.label(), have = a.label();
                digest_of("sha256_text=", offsetof(H, claimed), invalid);
                need_line("granted_caps=", "0");
                need_line("core_check=", "pass");
                a.load(rdi, hs(kText + 8));
                a.alu(Alu::Add, rdi, r12);
                a.store(hs(offsetof(H, code)), rdi);
                a.load(r15, hs(kText + 16));                // (>= 64 from here on)
                a.store(hs(offsetof(H, code_len)), r15);
                cmp_j(r15, 64, CC::B, invalid);
                a.store_imm(hs(offsetof(H, pool)), 0);
                a.load(rax, hs(offsetof(H, pe)));
                zero_j(rax, is_elf);
                a.load(rax, M{rdi, 0});                     // DllMain: mov eax, 1; ret
                a.shl(rax, 16);
                a.imm(rcx, 0xC300000001B80000ull);
                a.alu(Alu::Cmp, rax, rcx);
                a.jcc(CC::NE, invalid);
                a.imm(rsi, 16);                             // rsi = where the thunk would be, rdx = the entry without one
                a.imm(rdx, 64);
                a.store_imm(hs(offsetof(H, form)), 1);
                a.jmp(have_stub);
                a.bind(is_elf);
                a.imm(rsi, 0);
                a.imm(rdx, 0);
                a.store_imm(hs(offsetof(H, form)), 3);
                a.bind(have_stub);
                a.load32(rax, M{rdi, 0, rsi, 1});           // lea r10, [rip + pool] ; jmp body
                a.shl(rax, 40);
                a.shr(rax, 40);
                cmp_j(rax, 0x158D4C, CC::NE, plain);
                a.load32s(rax, M{rdi, 3, rsi, 1});
                a.lea(rax, M{rax, 7, rsi, 1});
                a.alu(Alu::Add, rax, hs(kText));
                a.alu(Alu::Sub, rax, hs(kRo));
                a.alu(Alu::Cmp, rax, hs(kRo + 16));
                a.jcc(CC::AE, invalid);
                a.store(hs(offsetof(H, pool)), rax);
                a.load8(rax, M{rdi, 7, rsi, 1});
                cmp_j(rax, 0xE9, CC::E, rel32);
                cmp_j(rax, 0xEB, CC::NE, invalid);
                a.load8s(rax, M{rdi, 8, rsi, 1});
                a.lea(rdx, M{rsi, 9, rax, 1});
                a.jmp(have);
                a.bind(rel32);
                a.load32s(rax, M{rdi, 8, rsi, 1});
                a.lea(rdx, M{rsi, 12, rax, 1});
                a.bind(have);
                a.lea(rax, M{rsi, 9});
                a.alu(Alu::Cmp, rdx, rax);
                a.jcc(CC::L, invalid);
                a.test_imm(rdx, 63);
                a.jcc(CC::NE, invalid);
                a.bind(plain);
                a.alu(Alu::Cmp, rdx, r15);
                a.jcc(CC::AE, invalid);
                a.store(hs(offsetof(H, entry)), rdx);
                a.load(rsi, hs(offsetof(H, rec)));
                a.load(rdx, hs(offsetof(H, rec_end)));
                a.alu(Alu::Sub, rdx, rsi);
                a.lea(rdi, hs(offsetof(H, cert)));
                a.call(sha);
            }
            // ---- both forms: the code holds no capability gate, whatever the record says, and is what everybody claims it is
            a.bind(bound);
            a.load(r12, hs(offsetof(H, code)));
            a.load(r13, hs(offsetof(H, code_len)));
            cmp_j(r13, int32_t(kExecTextMax), CC::A, invalid);
            {
                const Asm::Label scan = a.label(), next = a.label(), clean = a.label();
                a.imm(rcx, kCapGateBytes);
                a.imm(r8, 0x000615FF28EC8348ull);
                a.imm(r9, 0x90C328C483480000ull);
                a.bind(scan);
                a.alu(Alu::Cmp, rcx, r13);
                a.jcc(CC::A, clean);
                a.alu(Alu::Cmp, r8, M{r12, -int32_t(kCapGateBytes), rcx, 1});
                a.jcc(CC::NE, next);
                a.alu(Alu::Cmp, r9, M{r12, 8 - int32_t(kCapGateBytes), rcx, 1});
                a.jcc(CC::E, invalid);
                a.bind(next);
                a.alu(Alu::Add, rcx, 8);
                a.jmp(scan);
                a.bind(clean);
            }
            const auto compare = [&](size_t what, auto with) {  // r9 |= difference, over all 32 bytes
                a.lea(rsi, hs(what));
                if constexpr (std::is_same_v<decltype(with), M>) a.lea(rdi, with);
                else a.lea(rdi, hs(with));
                a.call(same);
            };
            const auto hash_code = [&](Reg from) {
                a.mov(rsi, from);
                a.mov(rdx, r13);
                a.lea(rdi, hs(offsetof(H, digest)));
                a.call(sha);
                a.imm(r9, 0);
                compare(offsetof(H, digest), offsetof(H, claimed));
            };
            hash_code(r12);
            compare(offsetof(H, digest), M{r14, 0});
            compare(offsetof(H, cert), M{r14, 32});
            set_j(r9, fail_as(kErrPermissionDenied));
            if (win) {  // System V code neither touches the stack page by page nor keeps rsi, rdi and xmm6..15
                a.load(rax, hs(offsetof(H, form)));
                cmp_j(rax, 3, CC::E, invalid);
            }
            // ---- [guard][code][guard][read-only data][guard]: r15 = the code in the mapping, r14 = the read-only data in it
            const auto pages = [&](Reg r) {
                a.alu(Alu::Add, r, 4095);
                a.alu(Alu::And, r, -4096);
            };
            const auto protect = [&](Reg ptr, Reg len, uint32_t windows, uint32_t linux_prot, Asm::Label failed) {
                if (win) {
                    a.mov(rcx, ptr);
                    a.mov(rdx, len);
                    a.imm(r8, windows);
                    a.lea(r9, hs(offsetof(H, tmp)));
                    fn(kHiVirtualProtect);
                    false_j(failed);
                } else {
                    a.mov(rdi, ptr);
                    a.mov(rsi, len);
                    a.imm(rdx, linux_prot);
                    sys(10);
                    set_j(rax, failed);
                }
            };
            const Asm::Label drop_os = a.label(), drop_memory = a.label(), changed = a.label();
            if (win) {
                a.call(need_fn);
                false_j(fail_os);
            }
            a.mov(rsi, r13);
            pages(rsi);
            a.load(rdi, hs(kRo + 16));
            pages(rdi);
            a.lea(r14, M{rsi, 2 * 4096});                   // offsets inside the reservation until its address is known
            a.lea(rax, M{r14, 4096, rdi, 1});
            a.store(hs(offsetof(H, bytes)), rax);
            a.store(hs(offsetof(H, ts)), rsi);              // the pages of the code and of the read-only data
            a.store(hs(offsetof(H, ts) + 8), rdi);
            if (win) {
                a.mov(rdx, rax);
                a.imm(rcx, 0);
                a.imm(r8, 0x2000);                          // MEM_RESERVE, PAGE_NOACCESS
                a.imm(r9, 1);
                a.call_iat(kVirtualAlloc);
                zero_j(rax, fail_as(kErrQuotaExceeded));
            } else {
                a.mov(rsi, rax);
                a.imm(rdi, 0);
                a.imm(rdx, 0);                              // PROT_NONE
                a.imm(r10, 0x4022);                         // MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE
                a.imm(r8, UINT64_MAX);
                a.imm(r9, 0);
                sys(9);
                cmp_j(rax, -4096, CC::A, fail_as(kErrQuotaExceeded));
            }
            a.store(hs(offsetof(H, base)), rax);
            a.lea(r15, M{rax, 4096});
            a.alu(Alu::Add, r14, rax);
            for (const auto& [ptr, pages_at] : {std::pair<Reg, size_t>{r15, offsetof(H, ts)}, {r14, offsetof(H, ts) + 8}}) {
                if (win) {
                    a.mov(rcx, ptr);
                    a.load(rdx, hs(pages_at));
                    a.imm(r8, 0x1000);                      // MEM_COMMIT, PAGE_READWRITE
                    a.imm(r9, 4);
                    a.call_iat(kVirtualAlloc);
                    zero_j(rax, drop_memory);
                } else {
                    a.load(rsi, hs(pages_at));
                    protect(ptr, rsi, 0, 3, drop_memory);
                }
            }
            a.mov(rdi, r15);
            a.mov(rsi, r12);
            a.mov(rcx, r13);
            a.rep_movsb();
            {
                const Asm::Label fill = a.label(), filled = a.label();
                a.load(rdx, hs(offsetof(H, ts)));
                a.alu(Alu::Add, rdx, r15);
                a.imm(rax, 0xCC);
                a.bind(fill);
                a.alu(Alu::Cmp, rdi, rdx);
                a.jcc(CC::AE, filled);
                a.store8(M{rdi, 0}, rax);
                a.inc(rdi);
                a.jmp(fill);
                a.bind(filled);
            }
            a.load(rsi, hs(kRo + 8));                       // (r12 no longer holds the image)
            a.alu(Alu::Add, rsi, hs(offsetof(H, arg4)));
            a.mov(rdi, r14);
            a.load(rcx, hs(kRo + 16));
            a.rep_movsb();
            hash_code(r15);                                 // the bytes that become executable are the bytes that were compared
            set_j(r9, changed);
            a.load(rsi, hs(offsetof(H, ts)));
            a.mov(r12, rsi);
            protect(r15, r12, 0x20, 5, drop_os);            // PAGE_EXECUTE_READ | PROT_READ | PROT_EXEC
            a.load(rsi, hs(offsetof(H, ts) + 8));
            a.mov(r13, rsi);
            protect(r14, r13, 0x02, 1, drop_os);            // PAGE_READONLY | PROT_READ
            if (win) {
                a.imm(rcx, UINT64_MAX);                     // GetCurrentProcess()
                a.mov(rdx, r15);
                a.mov(r8, r12);
                fn(kHiFlushInstructionCache);
                false_j(drop_os);
                a.mov(rcx, r15);
                a.lea(rdx, hs(offsetof(H, mbi)));
                a.imm(r8, sizeof(H::mbi));
                fn(kHiVirtualQuery);
                cmp_j(rax, int32_t(sizeof(H::mbi)), CC::NE, drop_os);
                a.load(rax, hs(offsetof(H, mbi) + 24));     // RegionSize
                a.alu(Alu::Cmp, rax, r12);
                a.jcc(CC::B, drop_os);
                a.load(rax, hs(offsetof(H, mbi) + 32));     // State = MEM_COMMIT, Protect = PAGE_EXECUTE_READ
                a.imm(rcx, 0x2000001000ull);
                a.alu(Alu::Cmp, rax, rcx);
                a.jcc(CC::NE, drop_os);
            }
            for (const auto& [from, to] : {std::pair<size_t, size_t>{offsetof(H, bytes), offsetof(HiExec, bytes)}, {offsetof(H, form), offsetof(HiExec, form)}}) {
                a.load(rax, hs(from));
                a.store(at(rbp, to), rax);
            }
            a.alu(Alu::Add, r15, hs(offsetof(H, entry)));
            a.store(at(rbp, offsetof(HiExec, entry)), r15);
            a.store(at(rbp, offsetof(HiExec, ro)), r14);
            a.alu(Alu::Add, r14, hs(offsetof(H, pool)));
            a.store(at(rbp, offsetof(HiExec, pool)), r14);
            a.load(rax, hs(offsetof(H, base)));
            a.store(at(rbp, offsetof(HiExec, base)), rax);
            a.jmp(handle);
            const auto drop_mapping = [&](Asm::Label from, Asm::Label then) {
                a.bind(from);
                a.load(rcx, hs(offsetof(H, base)));
                a.load(rdx, hs(offsetof(H, bytes)));
                a.mov(r15, rax);
                a.call(unmap);
                a.mov(rax, r15);
                a.jmp(then);
            };
            drop_mapping(drop_memory, fail_as(kErrQuotaExceeded));
            drop_mapping(changed, fail_as(kErrPermissionDenied));
            drop_mapping(drop_os, fail_os);

            a.bind(rd);  // rax = image offset -> rax = the 8 bytes there; outside the image: not a well-formed library (clobbers rcx)
            {
                const Asm::Label bad = a.label();
                a.lea(rcx, M{r13, -8});
                a.alu(Alu::Cmp, rax, rcx);
                a.jcc(CC::A, bad);
                a.load(rax, M{r12, 0, rax, 1});
                a.ret();
                a.bind(bad);
                a.alu(Alu::Add, rsp, 8);
                a.jmp(invalid);
            }
            a.bind(name_is);  // ZF = 1: the rcx bytes at image offset r9 are those at rdx (clobbers rax, rcx, r10, r11)
            {
                const Asm::Label no = a.label(), loop = a.label();
                a.lea(rax, M{r9, 0, rcx, 1});
                a.alu(Alu::Cmp, rax, r13);
                a.jcc(CC::A, no);
                a.lea(r10, M{r12, 0, r9, 1});
                a.bind(loop);
                a.load8(rax, M{rdx, -1, rcx, 1});
                a.load8(r11, M{r10, -1, rcx, 1});
                a.alu(Alu::Cmp, rax, r11);
                a.jcc(CC::NE, no);
                a.dec(rcx);
                a.jcc(CC::NE, loop);
                a.bind(no);
                a.ret();
            }
            a.bind(line);  // rsi = "key=", rcx = its bytes: see `value` (clobbers rdi, r8..r11)
            {
                const Asm::Label next = a.label(), eol = a.label(), have_eol = a.label(), match = a.label(), skip = a.label(), over = a.label(), one = a.label();
                a.load(r8, hs(offsetof(H, rec)));
                a.imm(r9, 0);                               // how many
                a.imm(r10, 0);                              // the value
                a.imm(rdx, 0);
                a.bind(next);
                a.load(rdi, hs(offsetof(H, rec_end)));
                a.alu(Alu::Cmp, r8, rdi);
                a.jcc(CC::AE, over);
                a.mov(r11, r8);
                a.bind(eol);
                a.cmp8(M{r11, 0}, '\n');
                a.jcc(CC::E, have_eol);
                a.inc(r11);
                a.alu(Alu::Cmp, r11, rdi);
                a.jcc(CC::B, eol);
                a.bind(have_eol);
                a.lea(rax, M{r8, 0, rcx, 1});
                a.alu(Alu::Cmp, rax, r11);
                a.jcc(CC::A, skip);
                a.push(r11);
                a.imm(rdi, 0);
                a.bind(match);
                a.load8(rax, M{rsi, 0, rdi, 1});
                a.load8(r11, M{r8, 0, rdi, 1});
                a.alu(Alu::Cmp, rax, r11);
                a.jcc(CC::NE, one);
                a.inc(rdi);
                a.alu(Alu::Cmp, rdi, rcx);
                a.jcc(CC::B, match);
                a.bind(one);
                a.pop(r11);
                a.jcc(CC::NE, skip);                        // (cmp rdi, rcx: equal behind the last byte)
                a.inc(r9);
                a.lea(r10, M{r8, 0, rcx, 1});
                a.mov(rdx, r11);
                a.alu(Alu::Sub, rdx, r10);
                a.bind(skip);
                a.lea(r8, M{r11, 1});
                a.jmp(next);
                a.bind(over);
                a.imm(rax, 0);
                a.alu(Alu::Cmp, r9, 1);
                a.cmov(CC::E, rax, r10);
                a.mov(rcx, r9);
                a.ret();
            }
            a.bind(unhex);  // 64 lower-case digits at rsi -> 32 bytes at rdi, rax = 1 (0: something else)
            {
                const Asm::Label digit = a.label(), nibble = a.label(), bad = a.label();
                a.imm(rcx, 0);
                a.bind(digit);
                a.load8(rax, M{rsi, 0, rcx, 1});
                a.alu(Alu::Sub, rax, '0');
                cmp_j(rax, 9, CC::BE, nibble);
                a.alu(Alu::Sub, rax, 'a' - '0');
                cmp_j(rax, 5, CC::A, bad);
                a.alu(Alu::Add, rax, 10);
                a.bind(nibble);
                a.shl(rdx, 4);
                a.alu(Alu::Or, rdx, rax);
                a.inc(rcx);
                a.test_imm(rcx, 1);
                a.jcc(CC::NE, digit);
                a.store8(M{rdi, 0}, rdx);
                a.inc(rdi);
                cmp_j(rcx, 64, CC::B, digit);
                a.imm(rax, 1);
                a.ret();
                a.bind(bad);
                a.imm(rax, 0);
                a.ret();
            }
            a.bind(same);  // r9 |= the difference of the 32 bytes at rsi and rdi; every byte is read whatever the first ones are
            for (int32_t k = 0; k < 32; k += 8) {
                a.load(rax, M{rsi, k});
                a.alu(Alu::Xor, rax, M{rdi, k});
                a.alu(Alu::Or, r9, rax);
            }
            a.ret();
            a.bind(sha);  // SHA-256 (FIPS 180-4) of [rsi, rsi + rdx) at rdi; r12..r15, rbx and rbp keep their values
            {
                constexpr size_t kH = offsetof(H, sha_h), kW = offsetof(H, sha_w), kBlock = offsetof(H, block);
                const Asm::Label compress = a.label(), iv = a.label(), rounds = a.label(), whole = a.label(), tail = a.label(), one = a.label(), last = a.label();
                for (const Reg r : {rbp, r12, r13, r14, rdi}) a.push(r);
                a.mov(r12, rsi);
                a.mov(r13, rdx);
                a.mov(rbp, rdx);
                a.lea(rdi, hs(kH));
                a.lea(rsi, iv);
                a.imm(rcx, 32);
                a.rep_movsb();
                a.bind(whole);
                cmp_j(r13, 64, CC::B, tail);
                a.mov(rsi, r12);
                a.call(compress);
                a.alu(Alu::Add, r12, 64);
                a.alu(Alu::Sub, r13, 64);
                a.jmp(whole);
                a.bind(tail);  // the rest, 0x80, zeros and the number of bits
                clear(kBlock, sizeof(H::block));
                a.lea(rdi, hs(kBlock));
                a.mov(rsi, r12);
                a.mov(rcx, r13);
                a.rep_movsb();
                a.imm(rax, 0x80);
                a.store8(M{rdi, 0}, rax);
                a.mov(rax, rbp);
                a.shl(rax, 3);
                a.bswap32(rax);  // at most 4 MiB: 32 bits hold it
                cmp_j(r13, 56, CC::B, one);
                a.store32(hs(kBlock + 124), rax);
                a.lea(rsi, hs(kBlock));
                a.call(compress);
                a.lea(rsi, hs(kBlock + 64));
                a.jmp(last);
                a.bind(one);
                a.store32(hs(kBlock + 60), rax);
                a.lea(rsi, hs(kBlock));
                a.bind(last);
                a.call(compress);
                a.pop(rdi);
                a.imm(rcx, 0);
                const Asm::Label word = a.here();
                a.load32(rax, hs(kH, rcx, 4));
                a.bswap32(rax);
                a.store32(M{rdi, 0, rcx, 4}, rax);
                a.inc(rcx);
                cmp_j(rcx, 8, CC::B, word);
                for (const Reg r : {r14, r13, r12, rbp}) a.pop(r);
                a.ret();

                a.bind(compress);  // the 64 bytes at rsi
                for (const Reg r : {rbp, r12, r13, r14, r15}) a.push(r);
                a.imm(rbp, 0);
                const Asm::Label load = a.here();
                a.load32(rax, M{rsi, 0, rbp, 4});
                a.bswap32(rax);
                a.store32(hs(kW, rbp, 4), rax);
                a.inc(rbp);
                cmp_j(rbp, 16, CC::B, load);
                const auto mix = [&](Reg from, Reg to, uint8_t r1, uint8_t r2, uint8_t r3, bool shift) {  // to = ror r1 ^ ror r2 ^ (ror | shr) r3
                    a.mov32(to, from);
                    a.ror32(to, r1);
                    a.mov32(rdx, from);
                    a.ror32(rdx, r2);
                    a.alu32(Alu::Xor, to, rdx);
                    a.mov32(rdx, from);
                    if (shift) a.shr32(rdx, r3);
                    else a.ror32(rdx, r3);
                    a.alu32(Alu::Xor, to, rdx);
                };
                const Asm::Label expand = a.here();
                a.load32(rax, hs(kW - 60, rbp, 4));
                mix(rax, rcx, 7, 18, 3, true);
                a.load32(rax, hs(kW - 8, rbp, 4));
                mix(rax, rsi, 17, 19, 10, true);
                a.alu32(Alu::Add, rcx, rsi);
                a.alu32(Alu::Add, rcx, hs(kW - 64, rbp, 4));
                a.alu32(Alu::Add, rcx, hs(kW - 28, rbp, 4));
                a.store32(hs(kW, rbp, 4), rcx);
                a.inc(rbp);
                cmp_j(rbp, 64, CC::B, expand);
                static constexpr Reg V[8] = {r8, r9, r10, r11, r12, r13, r14, r15};  // a .. h
                for (size_t k = 0; k < 8; ++k) a.load32(V[k], hs(kH + 4 * k));
                a.imm(rbp, 0);
                a.lea(rdi, rounds);
                const Asm::Label round = a.here();
                mix(r12, rsi, 6, 11, 25, false);
                a.alu32(Alu::Add, rsi, r15);
                a.mov32(rcx, r13);  // ch(e, f, g)
                a.alu32(Alu::Xor, rcx, r14);
                a.alu32(Alu::And, rcx, r12);
                a.alu32(Alu::Xor, rcx, r14);
                a.alu32(Alu::Add, rsi, rcx);
                a.alu32(Alu::Add, rsi, M{rdi, 0, rbp, 4});
                a.alu32(Alu::Add, rsi, hs(kW, rbp, 4));  // T1
                mix(r8, rax, 2, 13, 22, false);
                a.mov32(rcx, r8);   // maj(a, b, c)
                a.alu32(Alu::Or, rcx, r9);
                a.alu32(Alu::And, rcx, r10);
                a.mov32(rdx, r8);
                a.alu32(Alu::And, rdx, r9);
                a.alu32(Alu::Or, rcx, rdx);
                a.alu32(Alu::Add, rax, rcx);             // T2
                for (size_t k = 7; k > 0; --k) a.mov32(V[k], V[k - 1]);
                a.alu32(Alu::Add, r12, rsi);
                a.alu32(Alu::Add, rax, rsi);
                a.mov32(r8, rax);
                a.inc(rbp);
                cmp_j(rbp, 64, CC::B, round);
                for (size_t k = 0; k < 8; ++k) a.alu32(Alu::Add, hs(kH + 4 * k), V[k]);
                for (const Reg r : {r15, r14, r13, r12, rbp}) a.pop(r);
                a.ret();
                a.align(4);
                const auto words = [&](std::span<const uint32_t> w) {
                    for (const uint32_t x : w) {
                        for (int k = 0; k < 4; ++k) a.bytes(std::string_view(std::string(1, char(x >> (8 * k)))));
                    }
                };
                a.bind(iv);
                words(kSha256Iv);
                a.bind(rounds);
                words(kSha256K);
            }
        }

        // ======================================================================== cap.exec_call(handle, frame, frame_bytes) -> 0
        if (has(kOpExecCall)) {
            constexpr size_t kFrameAt = offsetof(H, frame), kSlice = offsetof(H, slice), kVal = offsetof(H, val);
            a.bind(op[kOpExecCall - kCapOpHiMin]);
            check_buffer(r13, r14, true);
            entry_of(r12, offsetof(H, execs), kExecSlots);
            cmp_j(r14, int32_t(kExecFrameBytes), CC::B, invalid);
            a.lea(rdi, hs(kFrameAt));
            a.mov(rsi, r13);
            a.imm(rcx, kExecFrameBytes);
            a.rep_movsb();
            a.load(r14, hs(kFrameAt + 16));  // argc
            cmp_j(r14, int32_t(kExecArgsMax), CC::A, invalid);
            a.load(rax, hs(kFrameAt + 24));  // flags
            set_j(rax, invalid);
            clear(kSlice, offsetof(H, rax) - kSlice);  // slice, val, gpr, fpr
            a.store(hs(kSlice + 24 * kExecArgsMax), r13);
            a.store_imm(hs(kSlice + 24 * kExecArgsMax + 8), int32_t(kExecFrameBytes));
            a.store_imm(hs(kSlice + 24 * kExecArgsMax + 16), 1);
            {  // ---- argument r12 = (kind, val, off, len) at rdi, its slice at r15
                const Asm::Label next = a.label(), arena = a.label(), scalar = a.label(), have = a.label(), over = a.label(), out_of = fail_as(kErrBufferBounds);
                a.imm(r12, 0);
                a.lea(rdi, hs(kFrameAt + 32));
                a.lea(r15, hs(kSlice));
                a.bind(next);
                a.alu(Alu::Cmp, r12, r14);
                a.jcc(CC::AE, over);
                a.load(rdx, M{rdi, 0});
                a.load(rax, M{rdi, 8});
                a.load(r8, M{rdi, 16});
                a.load(r9, M{rdi, 24});
                zero_j(rdx, scalar);
                cmp_j(rdx, int32_t(kExecArgScalarFp), CC::E, scalar);
                a.jcc(CC::A, invalid);
                // r10 = {base, bytes}, which must hold [off, off + len)
                cmp_j(rdx, int32_t(kExecArgArena), CC::AE, arena);
                a.alu(Alu::Cmp, rax, st(offsetof(CapRuntimeState, region_count)));
                a.jcc(CC::AE, invalid);
                a.lea(rax, M{rax, 0, rax, 2});
                a.lea(r10, st(offsetof(CapRuntimeState, shadow), rax));
                a.load(r11, M{r10, 8});
                cmp_j(rdx, int32_t(kExecArgRegion), CC::E, have);
                a.load(rcx, M{r10, 16});
                zero_j(rcx, out_of);
                a.jmp(have);
                a.bind(arena);
                {  // the live arena of handle rax: ExtState::arenas {base, bytes, max bytes, closes}
                    const Asm::Label bad = fail_as(kErrBadHandle);
                    a.mov(rcx, rax);
                    a.alu(Alu::And, rcx, 0xFFFF);
                    a.lea(r10, M{rcx, -1});
                    cmp_j(r10, int32_t(kExtSlots - 1), CC::A, bad);
                    a.shl(r10, 5);
                    a.lea(r10, M{rbx, int32_t(L.ext_at + offsetof(ExtState, arenas)), r10, 1});
                    a.load(r11, M{r10, 0});
                    zero_j(r11, bad);
                    a.load(r11, M{r10, 24});
                    a.inc(r11);
                    a.shl(r11, 16);
                    a.alu(Alu::Or, r11, rcx);
                    a.alu(Alu::Cmp, r11, rax);
                    a.jcc(CC::NE, bad);
                    a.load(r11, M{r10, 8});
                }
                a.bind(have);
                a.alu(Alu::Sub, r11, r8);
                a.jcc(CC::B, out_of);
                a.alu(Alu::Cmp, r9, r11);
                a.jcc(CC::A, out_of);
                a.load(rax, M{r10, 0});
                a.alu(Alu::Add, rax, r8);
                a.store(M{r15, 0}, rax);
                a.store(M{r15, 8}, r9);
                a.alu(Alu::And, rdx, 1);  // kinds 2 and 4 are written
                a.alu(Alu::Xor, rdx, 1);
                a.store(M{r15, 16}, rdx);
                const Asm::Label stored = a.label();
                a.jmp(stored);
                a.bind(scalar);
                a.alu(Alu::Or, r8, r9);
                set_j(r8, invalid);
                a.bind(stored);
                a.store(hs(kVal, r12), rax);
                a.alu(Alu::Add, rdi, 32);
                a.alu(Alu::Add, r15, 24);
                a.inc(r12);
                a.jmp(next);
                a.bind(over);
            }
            {  // ---- no writable slice touches another one: slice i (rdi) against every slice j (rsi)
                const Asm::Label i = a.label(), j = a.label(), next_i = a.label(), next_j = a.label();
                a.lea(r8, hs(kSlice + sizeof(H::slice)));
                a.lea(rdi, hs(kSlice));
                a.bind(i);
                a.load(rax, M{rdi, 16});
                zero_j(rax, next_i);
                a.load(r9, M{rdi, 0});
                a.load(r10, M{rdi, 8});
                zero_j(r10, next_i);
                a.alu(Alu::Add, r10, r9);
                a.lea(rsi, hs(kSlice));
                a.bind(j);
                a.alu(Alu::Cmp, rsi, rdi);
                a.jcc(CC::E, next_j);
                a.load(rax, M{rsi, 0});
                a.load(rcx, M{rsi, 8});
                zero_j(rcx, next_j);
                a.alu(Alu::Cmp, rax, r10);
                a.jcc(CC::AE, next_j);
                a.alu(Alu::Add, rcx, rax);
                a.alu(Alu::Cmp, r9, rcx);
                a.jcc(CC::B, fail_as(kErrFfiDenied));
                a.bind(next_j);
                a.alu(Alu::Add, rsi, 24);
                a.alu(Alu::Cmp, rsi, r8);
                a.jcc(CC::B, j);
                a.bind(next_i);
                a.alu(Alu::Add, rdi, 24);
                a.alu(Alu::Cmp, rdi, r8);
                a.jcc(CC::B, i);
            }
            const Asm::Label win64 = a.label(), stage0_done = a.label(), returned = a.label(), stage0 = a.label();
            if (!win) {
                for (int k = 0; k < 10; ++k) a.movdqu_store(hs(offsetof(H, xmm) + 16 * size_t(k)), 6 + k);
                a.load(rax, at(rbp, offsetof(HiExec, form)));
                a.test_imm(rax, 2);
                a.jcc(CC::E, win64);
                // System V: integer and floating-point registers are numbered separately, what is left goes to the stack in order
                const Asm::Label next = a.label(), fp = a.label(), memory = a.label(), stored = a.label(), over = a.label();
                a.imm(rcx, 0);  // argument
                a.imm(rdx, 0);  // integer registers used
                a.imm(r8, 0);   // vector registers used
                a.imm(r9, 0);   // stack words used
                a.lea(rdi, hs(kFrameAt + 32));
                a.bind(next);
                a.alu(Alu::Cmp, rcx, r14);
                a.jcc(CC::AE, over);
                a.load(rax, hs(kVal, rcx));
                a.load(rsi, M{rdi, 0});
                cmp_j(rsi, int32_t(kExecArgScalarFp), CC::E, fp);
                cmp_j(rdx, 6, CC::AE, memory);
                a.store(hs(offsetof(H, gpr), rdx), rax);
                a.inc(rdx);
                a.jmp(stored);
                a.bind(fp);
                cmp_j(r8, 8, CC::AE, memory);
                a.store(hs(offsetof(H, fpr), r8), rax);
                a.inc(r8);
                a.jmp(stored);
                a.bind(memory);
                a.store(M{rsp, 0, r9, 8}, rax);
                a.inc(r9);
                a.bind(stored);
                a.inc(rcx);
                a.alu(Alu::Add, rdi, 32);
                a.jmp(next);
                a.bind(over);
                for (int k = 0; k < 8; ++k) a.movq_load(k, hs(offsetof(H, fpr) + 8 * size_t(k)));
                static constexpr Reg kSysV[6] = {rdi, rsi, rdx, rcx, r8, r9};
                for (size_t k = 0; k < 6; ++k) a.load(kSysV[k], hs(offsetof(H, gpr) + 8 * k));
                a.load(r10, at(rbp, offsetof(HiExec, pool)));
                a.lfence();
                a.call_mem(at(rbp, offsetof(HiExec, entry)));
                a.jmp(returned);
            }
            a.bind(win64);
            for (size_t k = 4; k < kExecArgsMax; ++k) {
                a.load(rax, hs(kVal + 8 * k));
                a.store(M{rsp, int32_t(8 * k)}, rax);
            }
            a.load(r9, hs(kVal + 24));
            a.load(rax, at(rbp, offsetof(HiExec, form)));
            zero_j(rax, stage0);
            a.bind(stage0_done);
            for (int k = 0; k < 4; ++k) a.movq_load(k, hs(kVal + 8 * size_t(k)));
            a.load(rcx, hs(kVal));
            a.load(rdx, hs(kVal + 8));
            a.load(r8, hs(kVal + 16));
            a.load(r10, at(rbp, offsetof(HiExec, pool)));
            a.lfence();
            a.call_mem(at(rbp, offsetof(HiExec, entry)));
            a.bind(returned);
            a.store(hs(offsetof(H, rax)), rax);
            a.movq_store(hs(offsetof(H, xmm0)), 0);
            a.vzeroupper();
            if (!win) {
                for (int k = 0; k < 10; ++k) a.movdqu_load(6 + k, hs(offsetof(H, xmm) + 16 * size_t(k)));
            }
            {  // A kernel without a result leaves whatever it computed last in rax, possibly an address inside a buffer it was handed,
               // its own mapping, the runtime's data or the stack: no such value reaches the unit.
                const Asm::Label keep = a.label(), hide = a.label(), next = a.label();
                a.load(rax, hs(offsetof(H, rax)));
                const auto inside = [&](auto lo, auto bytes) {  // hide when lo <= rax <= lo + bytes
                    a.mov(rcx, rax);
                    a.alu(Alu::Sub, rcx, lo);
                    a.alu(Alu::Cmp, rcx, bytes);
                    a.jcc(CC::BE, hide);
                };
                inside(at(rbp, offsetof(HiExec, base)), at(rbp, offsetof(HiExec, bytes)));
                inside(rbx, int32_t(L.bytes));
                a.lea(rdx, M{rsp, -(1 << 20)});
                inside(rdx, int32_t((1 << 20) + (1 << 16)));
                a.lea(rsi, hs(kSlice));
                a.imm(rdi, 0);
                a.bind(next);
                a.load(rcx, M{rsi, 0});
                const Asm::Label unused = a.label();
                zero_j(rcx, unused);
                inside(M{rsi, 0}, M{rsi, 8});
                a.bind(unused);
                a.alu(Alu::Add, rsi, 24);
                a.inc(rdi);
                cmp_j(rdi, int32_t(kExecArgsMax + 1), CC::B, next);
                a.jmp(keep);
                a.bind(hide);
                a.imm(rax, 0);
                a.bind(keep);
            }
            a.store(M{r13, 0}, rax);
            a.load(rax, hs(offsetof(H, xmm0)));
            a.store(M{r13, 8}, rax);
            a.jmp(done);

            a.bind(stage0);  // the @wave form: r9 = &KernelCtxExt with the arguments and the bounds of every slice
            {
                const Asm::Label next = a.label(), skip = a.label(), over = a.label();
                constexpr size_t kCtx = offsetof(H, ctx);
                clear(kCtx, sizeof(H::ctx));
                a.load(rax, at(rbp, offsetof(HiExec, ro)));
                a.store(hs(kCtx + offsetof(abi::KernelCtx, rodata)), rax);
                a.load(rax, at(rbp, offsetof(HiExec, pool)));
                a.store(hs(kCtx + abi::kCtxConstPoolOffset), rax);
                a.load(rax, M{rbx, int32_t(offsetof(abi::KernelCtx, watchdog_flag))});
                a.store(hs(kCtx + offsetof(abi::KernelCtx, watchdog_flag)), rax);
                for (size_t k = 0; k < kExecArgsMax; ++k) {
                    a.load(rax, hs(kVal + 8 * k));
                    a.store(hs(kCtx + size_t(abi::ctx_arg_offset(k))), rax);
                }
                a.imm(rdi, 0);  // argument
                a.imm(rcx, 0);  // regions so far
                a.lea(rsi, hs(kSlice));
                a.lea(rdx, hs(kCtx + offsetof(abi::KernelCtx, region_bounds)));
                a.bind(next);
                a.alu(Alu::Cmp, rdi, r14);
                a.jcc(CC::AE, over);
                cmp_j(rcx, int32_t(abi::kKernelCtxMaxRegions), CC::AE, over);
                a.load(rax, M{rsi, 0});
                zero_j(rax, skip);
                a.store(M{rdx, 0}, rax);
                a.load(rax, M{rsi, 8});
                a.store(M{rdx, 8}, rax);
                a.load(rax, M{rsi, 16});
                a.store(M{rdx, 16}, rax);
                a.alu(Alu::Add, rdx, 24);
                a.inc(rcx);
                a.bind(skip);
                a.alu(Alu::Add, rsi, 24);
                a.inc(rdi);
                a.jmp(next);
                a.bind(over);
                a.store32(hs(kCtx + offsetof(abi::KernelCtx, region_count)), rcx);
                a.lea(r9, hs(kCtx));
                a.jmp(stage0_done);
            }
        }
        // =========================================================================================== cap.exec_free(handle) -> 0
        if (has(kOpExecFree)) {
            a.bind(op[kOpExecFree - kCapOpHiMin]);
            entry_of(r12, offsetof(H, execs), kExecSlots);
            a.load(rcx, at(rbp, offsetof(HiExec, base)));
            a.load(rdx, at(rbp, offsetof(HiExec, bytes)));
            a.call(unmap);
            a.store_imm(at(rbp, offsetof(HiExec, base)), 0);
            a.load(rax, at(rbp, offsetof(HiExec, closes)));
            a.inc(rax);
            a.store(at(rbp, offsetof(HiExec, closes)), rax);
            a.jmp(done);
        }
        a.bind(unmap);  // the reservation [rcx, rcx + rdx)
        if (win) {
            a.alu(Alu::Sub, rsp, 40);
            a.imm(rdx, 0);
            a.imm(r8, 0x8000);  // MEM_RELEASE
            a.call_iat(kVirtualFree);
            a.alu(Alu::Add, rsp, 40);
        } else {
            a.mov(rdi, rcx);
            a.mov(rsi, rdx);
            sys(11);
        }
        a.ret();
    }

    // ---- the ways out -----------------------------------------------------------------------------------------------------
    a.bind(handle);  // rbp = the entry that was filled, HiState::slot its number
    a.load(rax, at(rbp, offsetof(HiProc, closes)));
    a.inc(rax);
    a.shl(rax, 16);
    a.alu(Alu::Or, rax, hs(offsetof(H, slot)));
    a.jmp(leave);
    a.bind(timed_out);
    a.imm(rax, 0);
    a.imm(rcx, cap_err_pack(kErrTimeout, 0));
    a.jmp(out);
    a.bind(done);
    a.imm(rax, 0);
    a.bind(leave);
    a.imm(rcx, 0);
    a.jmp(out);
    for (uint32_t k = 0; k < kCapErrKindCount; ++k) {
        if (!fail_used[k]) continue;
        a.bind(fail_k[k]);
        a.imm(rcx, cap_err_pack(k, 0));
        a.jmp(record);
    }
    a.bind(fail_os);
    {
        if (win) {
            a.load_teb_last_error(rcx);
        } else {
            a.imm(rcx, 0);
            a.alu(Alu::Sub, rcx, rax);
        }
        a.imm(r8, kErrIoError);
        for (const uint32_t e : kCapErrOsNumbers) {
            const uint32_t k = cap_err_kind_of_os(e, win);
            if (k == kErrIoError) continue;
            a.imm(r9, k);
            a.alu(Alu::Cmp, rcx, int32_t(e));
            a.cmov(CC::E, r8, r9);
        }
        a.shl(r8, 32);
        a.alu(Alu::Or, rcx, r8);
    }
    a.bind(record);
    a.imm(rax, UINT64_MAX);
    a.bind(out);
    a.store(xs(offsetof(ExtState, last_error)), rcx);
    a.alu(Alu::Add, rsp, kFrame);
    for (size_t i = std::size(kSaved); i-- > 0;) a.pop(kSaved[i]);
    a.ret();
    emit_bounds(a, cfg, bounds, kFrame);

    a.bind(find);  // rdi = handle, rsi = table, rdx = its slots -> rax = the live entry or 0 (HiProc and HiExec begin alike)
    {
        const Asm::Label none = a.label();
        a.mov(rax, rdi);
        a.alu(Alu::And, rax, 0xFFFF);
        a.lea(rcx, M{rax, -1});
        a.alu(Alu::Cmp, rcx, rdx);
        a.jcc(CC::AE, none);
        a.shl(rcx, 6);
        a.alu(Alu::Add, rsi, rcx);
        a.load(rcx, M{rsi, 0});
        zero_j(rcx, none);
        a.load(rcx, M{rsi, 8});
        a.inc(rcx);
        a.shl(rcx, 16);
        a.alu(Alu::Or, rcx, rax);
        a.alu(Alu::Cmp, rcx, rdi);
        a.jcc(CC::NE, none);
        a.mov(rax, rsi);
        a.ret();
        a.bind(none);
        a.imm(rax, 0);
        a.ret();
    }
    a.bind(vacant);  // rsi = table, rdx = its slots -> rax = the first free entry or 0, HiState::slot
    {
        const Asm::Label found = a.label(), next = a.label();
        a.imm(rcx, 0);
        a.bind(next);
        a.inc(rcx);
        a.load(rax, M{rsi, 0});
        zero_j(rax, found);
        a.alu(Alu::Add, rsi, 64);
        a.alu(Alu::Cmp, rcx, rdx);
        a.jcc(CC::B, next);
        a.imm(rax, 0);
        a.ret();
        a.bind(found);
        a.store(hs(offsetof(H, slot)), rcx);
        a.mov(rax, rsi);
        a.ret();
    }
    a.bind(need_fn);  // Windows: finds the functions of kHiFnNames once -> rax = 0: one is missing (keeps r12..r15)
    if (win) {
        const Asm::Label next = a.label(), end = a.label(), names = a.label(), dll = a.label(), ch = a.label(), over = a.label();
        a.alu(Alu::Sub, rsp, 40);
        a.imm(rax, 1);
        a.load(rcx, hs(offsetof(H, ready)));
        set_j(rcx, end);
        a.push(r12);
        a.push(r13);
        a.push(r14);
        a.alu(Alu::Sub, rsp, 40);
        a.lea(rcx, dll);
        a.call_iat(kLoadLibraryA);
        zero_j(rax, over);
        a.mov(r12, rax);
        a.lea(r13, names);
        a.imm(r14, 0);
        a.bind(next);
        a.mov(rcx, r12);
        a.mov(rdx, r13);
        a.call_iat(kGetProcAddress);
        zero_j(rax, over);
        a.store(hs(offsetof(H, fn), r14), rax);
        a.bind(ch);
        a.load8(rax, M{r13, 0});
        a.inc(r13);
        set_j(rax, ch);
        a.inc(r14);
        cmp_j(r14, kHiFnCount, CC::B, next);
        a.store_imm(hs(offsetof(H, ready)), 1);
        a.imm(rax, 1);
        a.bind(over);
        a.alu(Alu::Add, rsp, 40);
        a.pop(r14);
        a.pop(r13);
        a.pop(r12);
        a.bind(end);
        a.alu(Alu::Add, rsp, 40);
        a.ret();
        a.bind(dll);
        a.bytes(std::string_view("kernel32.dll\0", 13));
        a.bind(names);
        for (const std::string_view s : kHiFnNames) {
            a.bytes(s);
            a.bytes(std::string_view("\0", 1));
        }
    }
    for (const auto& [t, l] : texts) {
        a.bind(l);
        a.bytes(t);
    }
}

// =====================================================================================================================
// v0.1.6: standalone zero-libc dispatcher for cap.mmap_* (77..80) + cap.atomic_* (81..82)
// =====================================================================================================================
// Placed in front of emit_dispatch_hi / emit_dispatch ONLY when cfg.ext_ops_v016 != 0 (zero byte impact on all
// existing Stage 0 / Stage 1 / DISPATCH_HI images!).
inline void emit_dispatch_v016(Asm& a, Os os, const ExeConfig& cfg, Asm::Label next_disp) {
    static constexpr Reg kSaved[8] = {rbx, rbp, rsi, rdi, r12, r13, r14, r15};
    static constexpr int32_t kFrame = 136;
    const Layout L = exe_layout(os, cfg);
    const LayoutScope scope(L);
    const bool win = os == Os::Windows;
    const auto has = [&](uint32_t op) { return ((cfg.ext_ops_v016 >> (op - kOpMmapOpenRo)) & 1u) != 0; };
    const auto vs = [&](size_t field, int index = -1, int scale = 8) { return M{rbx, int32_t(L.v016_at + field), index, scale}; };
    const auto xs = [&](size_t field) { return M{rbx, int32_t(L.ext_at + field)}; };
    const auto at = [](Reg r, size_t field) { return M{r, int32_t(field)}; };
    using V = V016State;
    const auto sys = [&](uint32_t nr) {
        a.imm(rax, nr);
        a.syscall();
    };
    const auto fn = [&](V016Fn k) { a.call_mem(vs(offsetof(V, fn) + 8 * size_t(k))); };
    const auto cmp_j = [&](Reg r, int32_t v, CC c, Asm::Label to) {
        a.alu(Alu::Cmp, r, v);
        a.jcc(c, to);
    };
    const auto zero_j = [&](Reg r, Asm::Label to) {
        a.test(r, r);
        a.jcc(CC::E, to);
    };
    const auto set_j = [&](Reg r, Asm::Label to) {
        a.test(r, r);
        a.jcc(CC::NE, to);
    };
    const auto false_j = [&](Asm::Label to) {
        a.test32(rax, rax);
        a.jcc(CC::E, to);
    };

    std::array<Asm::Label, kCapErrKindCount> fail_k{};
    std::array<bool, kCapErrKindCount> fail_used{};
    const auto fail_as = [&](uint32_t kind) {
        if (!fail_used[kind]) fail_k[kind] = a.label();
        fail_used[kind] = true;
        return fail_k[kind];
    };
    const Asm::Label fail_os = a.label(), done = a.label(), leave = a.label(), record = a.label(), out = a.label(),
                     bounds = a.label(), find = a.label(), vacant = a.label(), need_fn = a.label();
    const Asm::Label invalid = fail_as(kErrInvalidArg);

    // ---- entry: ecx = op id, rdx = &KernelCtx -----------------------------------------------------------------------
    a.lea(rax, M{rcx, -int32_t(kOpMmapOpenRo)});
    a.mov32(rax, rax);
    cmp_j(rax, int32_t(kOpAtomicCas - kOpMmapOpenRo), CC::A, next_disp);
    for (Reg r : kSaved) a.push(r);
    a.alu(Alu::Sub, rsp, kFrame);
    a.lea(rbx, Sym::Data, kCtxAt);
    a.mov32(rbp, rax);

    // 1. Validate KernelCtx & shadow region bounds
    const Asm::Label bad_context = fail_as(kErrBadContext);
    a.alu(Alu::Cmp, rdx, rbx);
    a.jcc(CC::NE, bad_context);
    a.lea(rax, st(0));
    a.alu(Alu::Cmp, rax, M{rbx, kCapCtxAt});
    a.jcc(CC::NE, bad_context);
    a.load32(rax, M{rbx, kCountAt});
    a.alu(Alu::Cmp, rax, st(offsetof(CapRuntimeState, region_count)));
    a.jcc(CC::NE, bad_context);
    {
        a.imm(rcx, 0);
        const Asm::Label loop = a.here();
        a.load(rax, M{rbx, kBoundsAt, rcx, 8});
        a.alu(Alu::Cmp, rax, st(offsetof(CapRuntimeState, shadow), rcx));
        a.jcc(CC::NE, bad_context);
        a.inc(rcx);
        cmp_j(rcx, int32_t(3 * abi::kKernelCtxMaxRegions), CC::B, loop);
    }

    // 2. Permission check (ExeConstV016::allowed_ops)
    a.lea(r11, Sym::Ro, cfg.ro_v016);
    a.bt(at(r11, offsetof(ExeConstV016, allowed_ops)), rbp);
    a.jcc(CC::AE, fail_as(kErrPermissionDenied));

    // 3. Operation quota
    a.lea(r11, Sym::Ro, cfg.ro_const);
    a.load(rax, st(offsetof(CapRuntimeState, io_ops)));
    a.alu(Alu::Cmp, rax, at(r11, offsetof(ExeConst, max_io_ops)));
    a.jcc(CC::AE, fail_as(kErrQuotaExceeded));
    a.inc(rax);
    a.store(st(offsetof(CapRuntimeState, io_ops)), rax);
    if (win) a.clear_teb_last_error();

    for (size_t k = 0; k < 4; ++k) a.load(kSaved[4 + k], M{rbx, abi::cap_arg_offset(k)});  // r12..r15

    std::array<Asm::Label, kOpAtomicCas - kOpMmapOpenRo + 1> op{};
    for (uint32_t k = kOpMmapOpenRo; k <= kOpAtomicCas; ++k) {
        op[k - kOpMmapOpenRo] = a.label();
        if (has(k)) cmp_j(rbp, int32_t(k - kOpMmapOpenRo), CC::E, op[k - kOpMmapOpenRo]);
    }
    a.jmp(fail_as(kErrPermissionDenied));

    const auto check_buf = [&](Reg p, Reg n, bool writable) {
        a.mov(rdi, p);
        a.mov(rsi, n);
        a.imm(rdx, writable ? 1 : 0);
        a.call(bounds);
        false_j(fail_as(kErrBufferBounds));
    };

    // ========================================================================= cap.atomic_add / cap.atomic_cas (81..82)
    if (has(kOpAtomicAdd) || has(kOpAtomicCas)) {
        const auto emit_atomic = [&](bool is_cas) {
            a.bind(op[(is_cas ? kOpAtomicCas : kOpAtomicAdd) - kOpMmapOpenRo]);
            // r12 = buf, r13 = off_bytes, r14 = delta/expected, r15 = desired
            a.mov(rax, r13);
            a.alu(Alu::And, rax, 7);
            set_j(rax, invalid);
            a.imm(rax, UINT64_MAX - 8);
            a.alu(Alu::Cmp, r13, rax);
            a.jcc(CC::A, fail_as(kErrBufferBounds));
            a.lea(rsi, M{r13, 8});
            a.mov(rdi, r12);
            a.imm(rdx, 1);
            a.call(bounds);
            false_j(fail_as(kErrBufferBounds));
            a.lea(rdi, M{r12, 0, r13, 1});
            a.mov(rax, rdi);
            a.alu(Alu::And, rax, 7);
            set_j(rax, invalid);
            a.mov(rax, r14);
            if (is_cas) a.lock_cmpxchg(M{rdi, 0}, r15);
            else a.lock_xadd(M{rdi, 0}, rax);
            a.jmp(leave);
        };
        if (has(kOpAtomicAdd)) emit_atomic(false);
        if (has(kOpAtomicCas)) emit_atomic(true);
    }

    // ========================================================================= cap.mmap_open_ro (77)
    if (has(kOpMmapOpenRo)) {
        a.bind(op[kOpMmapOpenRo - kOpMmapOpenRo]);
        // r12 = path_ptr, r13 = path_len
        zero_j(r13, invalid);
        cmp_j(r13, 4096, CC::A, invalid);
        check_buf(r12, r13, false);

        // v0.5.0 (P-2): policy-aware path validation:
        // Always reject embedded NUL; only reject leading '/', '\', ':', '..' when --sandbox is active (ExeConstV016::reserved & 1).
        const Asm::Label sb_denied = fail_as(kErrSandboxDenied);
        const Asm::Label cp_loop = a.label(), cp_done = a.label(), dot_ok = a.label(), no_sb_pre = a.label();
        a.lea(r11, Sym::Ro, cfg.ro_v016);
        a.load(r14, at(r11, offsetof(ExeConstV016, reserved)));  // r14 bit 0 = sandboxed
        a.test_imm(r14, 1);
        a.jcc(CC::E, no_sb_pre);
        a.load8(rax, M{r12, 0});
        cmp_j(rax, '/', CC::E, sb_denied);
        cmp_j(rax, '\\', CC::E, sb_denied);
        a.bind(no_sb_pre);
        a.imm(rcx, 0);
        a.lea(rdi, vs(offsetof(V, path)));
        a.bind(cp_loop);
        a.alu(Alu::Cmp, rcx, r13);
        a.jcc(CC::AE, cp_done);
        a.load8(rax, M{r12, 0, rcx, 1});
        zero_j(rax, sb_denied);
        a.test_imm(r14, 1);
        a.jcc(CC::E, dot_ok);
        cmp_j(rax, ':', CC::E, sb_denied);
        cmp_j(rax, '.', CC::NE, dot_ok);
        a.lea(rdx, M{rcx, 1});
        a.alu(Alu::Cmp, rdx, r13);
        a.jcc(CC::AE, dot_ok);
        a.load8(rdx, M{r12, 1, rcx, 1});
        cmp_j(rdx, '.', CC::E, sb_denied);
        a.bind(dot_ok);
        a.store8(M{rdi, 0, rcx, 1}, rax);
        a.inc(rcx);
        a.jmp(cp_loop);
        a.bind(cp_done);
        a.imm(rax, 0);
        a.store8(M{rdi, 0, rcx, 1}, rax);

        // Claim vacant slot
        a.lea(rsi, vs(offsetof(V, mmaps)));
        a.imm(rdx, kMmapSlots);
        a.call(vacant);
        zero_j(rax, fail_as(kErrQuotaExceeded));
        a.mov(rbp, rax);  // rbp = &V016Mmap

        if (win) {
            const Asm::Label close_fail = a.label(), unmap_close_fail = a.label(), zero_sz = a.label(), map_ok = a.label();
            a.call(need_fn);
            false_j(fail_os);
            // v0.5.0 (P-2): UTF-8 -> UTF-16LE MultiByteToWideChar + CreateFileW
            a.imm(rcx, 65001);
            a.imm(rdx, 0);
            a.lea(r8, vs(offsetof(V, path)));
            a.imm(r9, uint64_t(int64_t(-1)));
            a.lea(rax, vs(offsetof(V, wpath)));
            a.store(M{rsp, 32}, rax);
            a.store_imm(M{rsp, 40}, 4104);
            fn(kV16MultiByteToWideChar);
            false_j(fail_os);
            // CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ|FILE_SHARE_WRITE, 0, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, 0)
            a.lea(rcx, vs(offsetof(V, wpath)));
            a.imm(rdx, 0x80000000u);
            a.imm(r8, 3);
            a.imm(r9, 0);
            a.imm(rax, 3);
            a.store(M{rsp, 32}, rax);
            a.imm(rax, 0x80);
            a.store(M{rsp, 40}, rax);
            a.imm(rax, 0);
            a.store(M{rsp, 48}, rax);
            fn(kV16CreateFileW);
            a.alu(Alu::Cmp, rax, -1);
            a.jcc(CC::E, fail_os);
            a.mov(r14, rax);  // r14 = hFile

            // GetFileSizeEx(hFile, &tmp[0])
            a.mov(rcx, r14);
            a.lea(rdx, vs(offsetof(V, tmp)));
            fn(kV16GetFileSizeEx);
            false_j(close_fail);
            a.load(r15, vs(offsetof(V, tmp)));  // r15 = file_size
            zero_j(r15, zero_sz);

            // CreateFileMappingA(hFile, 0, PAGE_READONLY=2, 0, 0, 0)
            a.mov(rcx, r14);
            a.imm(rdx, 0);
            a.imm(r8, 2);
            a.imm(r9, 0);
            a.imm(rax, 0);
            a.store(M{rsp, 32}, rax);
            a.store(M{rsp, 40}, rax);
            fn(kV16CreateFileMappingA);
            zero_j(rax, close_fail);
            a.mov(r12, rax);  // r12 = hMap

            // CloseHandle(hFile)
            a.mov(rcx, r14);
            a.call_iat(kCloseHandle);

            // MapViewOfFile(hMap, FILE_MAP_READ=4, 0, 0, 0)
            a.mov(rcx, r12);
            a.imm(rdx, 4);
            a.imm(r8, 0);
            a.imm(r9, 0);
            a.imm(rax, 0);
            a.store(M{rsp, 32}, rax);
            fn(kV16MapViewOfFile);
            zero_j(rax, unmap_close_fail);
            a.store_imm(at(rbp, offsetof(V016Mmap, live)), 1);
            a.store(at(rbp, offsetof(V016Mmap, base)), rax);
            a.store(at(rbp, offsetof(V016Mmap, size)), r15);
            a.store(at(rbp, offsetof(V016Mmap, hmap)), r12);
            a.jmp(map_ok);

            a.bind(zero_sz);
            a.mov(rcx, r14);
            a.call_iat(kCloseHandle);
            a.store_imm(at(rbp, offsetof(V016Mmap, live)), 1);
            a.store_imm(at(rbp, offsetof(V016Mmap, base)), 0);
            a.store_imm(at(rbp, offsetof(V016Mmap, size)), 0);
            a.store_imm(at(rbp, offsetof(V016Mmap, hmap)), 0);
            a.jmp(map_ok);

            a.bind(close_fail);
            a.load_teb_last_error(r12);
            a.mov(rcx, r14);
            a.call_iat(kCloseHandle);
            a.store_teb_last_error(r12);
            a.jmp(fail_os);

            a.bind(unmap_close_fail);
            a.load_teb_last_error(r13);
            a.mov(rcx, r12);
            a.call_iat(kCloseHandle);
            a.store_teb_last_error(r13);
            a.jmp(fail_os);

            a.bind(map_ok);
        } else {
            const Asm::Label close_fail = a.label(), zero_sz = a.label(), map_ok = a.label();
            // openat(AT_FDCWD=-100, path, O_RDONLY|O_NOFOLLOW=0x20000, 0)
            a.imm(rdi, uint64_t(-100));
            a.lea(rsi, vs(offsetof(V, path)));
            a.imm(rdx, 0x20000);
            a.imm(r10, 0);
            sys(257);
            a.alu(Alu::Cmp, rax, -4096);
            a.jcc(CC::A, fail_os);
            a.mov(r14, rax);  // r14 = fd

            // fstat(fd, &stat)
            a.mov(rdi, r14);
            a.lea(rsi, vs(offsetof(V, stat)));
            sys(5);
            a.alu(Alu::Cmp, rax, -4096);
            a.jcc(CC::A, close_fail);
            a.load(r15, vs(offsetof(V, stat) + 48));  // st_size on x86-64 Linux
            zero_j(r15, zero_sz);

            // mmap(0, size, PROT_READ=1, MAP_PRIVATE=2, fd, 0)
            a.imm(rdi, 0);
            a.mov(rsi, r15);
            a.imm(rdx, 1);
            a.imm(r10, 2);
            a.mov(r8, r14);
            a.imm(r9, 0);
            sys(9);
            a.alu(Alu::Cmp, rax, -4096);
            a.jcc(CC::A, close_fail);
            a.mov(r12, rax);
            a.mov(rdi, r14);
            sys(3);  // close(fd)
            a.store_imm(at(rbp, offsetof(V016Mmap, live)), 1);
            a.store(at(rbp, offsetof(V016Mmap, base)), r12);
            a.store(at(rbp, offsetof(V016Mmap, size)), r15);
            a.store_imm(at(rbp, offsetof(V016Mmap, hmap)), 0);
            a.jmp(map_ok);

            a.bind(zero_sz);
            a.mov(rdi, r14);
            sys(3);
            a.store_imm(at(rbp, offsetof(V016Mmap, live)), 1);
            a.store_imm(at(rbp, offsetof(V016Mmap, base)), 0);
            a.store_imm(at(rbp, offsetof(V016Mmap, size)), 0);
            a.store_imm(at(rbp, offsetof(V016Mmap, hmap)), 0);
            a.jmp(map_ok);

            a.bind(close_fail);
            a.mov(r12, rax);
            a.mov(rdi, r14);
            sys(3);
            a.mov(rax, r12);
            a.jmp(fail_os);

            a.bind(map_ok);
        }
        // Return cap_handle(closes + 1, slot)
        a.load(rax, at(rbp, offsetof(V016Mmap, closes)));
        a.inc(rax);
        a.shl(rax, 16);
        a.alu(Alu::Or, rax, vs(offsetof(V, slot)));
        a.jmp(leave);
    }

    // ========================================================================= cap.mmap_size (78)
    if (has(kOpMmapSize)) {
        a.bind(op[kOpMmapSize - kOpMmapOpenRo]);
        a.mov(rdi, r12);
        a.lea(rsi, vs(offsetof(V, mmaps)));
        a.imm(rdx, kMmapSlots);
        a.call(find);
        zero_j(rax, fail_as(kErrBadHandle));
        a.load(rax, at(rax, offsetof(V016Mmap, size)));
        a.jmp(leave);
    }

    // ========================================================================= cap.mmap_read (79)
    if (has(kOpMmapRead)) {
        a.bind(op[kOpMmapRead - kOpMmapOpenRo]);
        // r12 = handle, r13 = off, r14 = out_ptr, r15 = len
        check_buf(r14, r15, true);
        a.mov(rdi, r12);
        a.lea(rsi, vs(offsetof(V, mmaps)));
        a.imm(rdx, kMmapSlots);
        a.call(find);
        zero_j(rax, fail_as(kErrBadHandle));
        a.mov(rbp, rax);
        zero_j(r15, done);
        a.load(rcx, at(rbp, offsetof(V016Mmap, size)));
        a.alu(Alu::Cmp, r13, rcx);
        a.jcc(CC::AE, done);
        a.alu(Alu::Sub, rcx, r13);  // avail = size - off
        a.alu(Alu::Cmp, rcx, r15);
        a.cmov(CC::A, rcx, r15);    // rcx = take = min(len, avail)
        // Quota check: io_bytes + take <= max_io_bytes
        a.lea(r11, Sym::Ro, cfg.ro_const);
        a.load(rax, st(offsetof(CapRuntimeState, io_bytes)));
        a.load(rdx, at(r11, offsetof(ExeConst, max_io_bytes)));
        a.alu(Alu::Sub, rdx, rax);
        a.alu(Alu::Cmp, rcx, rdx);
        a.jcc(CC::A, fail_as(kErrQuotaExceeded));
        a.alu(Alu::Add, rax, rcx);
        a.store(st(offsetof(CapRuntimeState, io_bytes)), rax);
        a.mov(rax, rcx);
        a.load(rsi, at(rbp, offsetof(V016Mmap, base)));
        a.alu(Alu::Add, rsi, r13);
        a.mov(rdi, r14);
        a.rep_movsb();
        a.jmp(leave);
    }

    // ========================================================================= cap.mmap_close (80)
    if (has(kOpMmapClose)) {
        a.bind(op[kOpMmapClose - kOpMmapOpenRo]);
        a.mov(rdi, r12);
        a.lea(rsi, vs(offsetof(V, mmaps)));
        a.imm(rdx, kMmapSlots);
        a.call(find);
        zero_j(rax, fail_as(kErrBadHandle));
        a.mov(rbp, rax);
        const Asm::Label no_base = a.label(), no_hmap = a.label();
        if (win) {
            a.load(rcx, at(rbp, offsetof(V016Mmap, base)));
            zero_j(rcx, no_base);
            fn(kV16UnmapViewOfFile);
            a.bind(no_base);
            a.load(rcx, at(rbp, offsetof(V016Mmap, hmap)));
            zero_j(rcx, no_hmap);
            a.call_iat(kCloseHandle);
            a.bind(no_hmap);
        } else {
            a.load(rdi, at(rbp, offsetof(V016Mmap, base)));
            zero_j(rdi, no_base);
            a.load(rsi, at(rbp, offsetof(V016Mmap, size)));
            sys(11);  // munmap
            a.bind(no_base);
        }
        a.store_imm(at(rbp, offsetof(V016Mmap, live)), 0);
        a.store_imm(at(rbp, offsetof(V016Mmap, base)), 0);
        a.store_imm(at(rbp, offsetof(V016Mmap, size)), 0);
        a.store_imm(at(rbp, offsetof(V016Mmap, hmap)), 0);
        a.load(rax, at(rbp, offsetof(V016Mmap, closes)));
        a.inc(rax);
        a.store(at(rbp, offsetof(V016Mmap, closes)), rax);
        a.jmp(done);
    }

    // ---- exit paths & helpers ---------------------------------------------------------------------------------------
    a.bind(done);
    a.imm(rax, 0);
    a.bind(leave);
    a.imm(rcx, 0);
    a.jmp(out);
    for (uint32_t k = 0; k < kCapErrKindCount; ++k) {
        if (!fail_used[k]) continue;
        a.bind(fail_k[k]);
        a.imm(rcx, cap_err_pack(k, 0));
        a.jmp(record);
    }
    a.bind(fail_os);
    {
        if (win) {
            a.load_teb_last_error(rcx);
        } else {
            a.imm(rcx, 0);
            a.alu(Alu::Sub, rcx, rax);
        }
        a.imm(r8, kErrIoError);
        for (const uint32_t e : kCapErrOsNumbers) {
            const uint32_t k = cap_err_kind_of_os(e, win);
            if (k == kErrIoError) continue;
            a.imm(r9, k);
            a.alu(Alu::Cmp, rcx, int32_t(e));
            a.cmov(CC::E, r8, r9);
        }
        a.shl(r8, 32);
        a.alu(Alu::Or, rcx, r8);
    }
    a.bind(record);
    a.imm(rax, UINT64_MAX);
    a.bind(out);
    a.store(xs(offsetof(ExtState, last_error)), rcx);
    a.alu(Alu::Add, rsp, kFrame);
    for (size_t i = std::size(kSaved); i-- > 0;) a.pop(kSaved[i]);
    a.ret();

    emit_bounds(a, cfg, bounds, kFrame);

    a.bind(find);
    {
        const Asm::Label none = a.label();
        a.mov(rax, rdi);
        a.alu(Alu::And, rax, 0xFFFF);
        a.lea(rcx, M{rax, -1});
        a.alu(Alu::Cmp, rcx, rdx);
        a.jcc(CC::AE, none);
        a.shl(rcx, 6);
        a.alu(Alu::Add, rsi, rcx);
        a.load(rcx, M{rsi, 0});
        zero_j(rcx, none);
        a.load(rcx, M{rsi, 8});
        a.inc(rcx);
        a.shl(rcx, 16);
        a.alu(Alu::Or, rcx, rax);
        a.alu(Alu::Cmp, rcx, rdi);
        a.jcc(CC::NE, none);
        a.mov(rax, rsi);
        a.ret();
        a.bind(none);
        a.imm(rax, 0);
        a.ret();
    }
    a.bind(vacant);
    {
        const Asm::Label found = a.label(), next = a.label();
        a.imm(rcx, 0);
        a.bind(next);
        a.inc(rcx);
        a.load(rax, M{rsi, 0});
        zero_j(rax, found);
        a.alu(Alu::Add, rsi, 64);
        a.alu(Alu::Cmp, rcx, rdx);
        a.jcc(CC::B, next);
        a.imm(rax, 0);
        a.ret();
        a.bind(found);
        a.store(vs(offsetof(V, slot)), rcx);
        a.mov(rax, rsi);
        a.ret();
    }
    a.bind(need_fn);
    if (win) {
        const Asm::Label next = a.label(), end = a.label(), names = a.label(), dll = a.label(), ch = a.label(), over = a.label();
        a.alu(Alu::Sub, rsp, 40);
        a.imm(rax, 1);
        a.load(rcx, vs(offsetof(V, ready)));
        set_j(rcx, end);
        a.push(r12);
        a.push(r13);
        a.push(r14);
        a.alu(Alu::Sub, rsp, 40);
        a.lea(rcx, dll);
        a.call_iat(kLoadLibraryA);
        zero_j(rax, over);
        a.mov(r12, rax);
        a.lea(r13, names);
        a.imm(r14, 0);
        a.bind(next);
        a.mov(rcx, r12);
        a.mov(rdx, r13);
        a.call_iat(kGetProcAddress);
        zero_j(rax, over);
        a.store(vs(offsetof(V, fn), r14), rax);
        a.bind(ch);
        a.load8(rax, M{r13, 0});
        a.inc(r13);
        set_j(rax, ch);
        a.inc(r14);
        cmp_j(r14, kV16FnCount, CC::B, next);
        a.store_imm(vs(offsetof(V, ready)), 1);
        a.imm(rax, 1);
        a.bind(over);
        a.alu(Alu::Add, rsp, 40);
        a.pop(r14);
        a.pop(r13);
        a.pop(r12);
        a.bind(end);
        a.alu(Alu::Add, rsp, 40);
        a.ret();
        a.bind(dll);
        a.bytes(std::string_view("kernel32.dll\0", 13));
        a.bind(names);
        for (const std::string_view s : kV016FnNames) {
            a.bytes(s);
            a.bytes(std::string_view("\0", 1));
        }
    }
}

// =====================================================================================================================
// v0.3.3: Standalone zero-libc cap.io_ring_* (94..101) — Linux io_uring (syscalls 425/426/427) / Windows IOCP
// Placed in front of emit_dispatch_v016 / emit_dispatch_hi / emit_dispatch ONLY when cfg.ext_ops_v033 != 0.
// =====================================================================================================================
inline void emit_dispatch_v033(Asm& a, Os os, const ExeConfig& cfg, Asm::Label next_disp) {
    static constexpr Reg kSaved[8] = {rbx, rbp, rsi, rdi, r12, r13, r14, r15};
    static constexpr int32_t kFrame = 136;
    const Layout L = exe_layout(os, cfg);
    const LayoutScope scope(L);
    const bool win = os == Os::Windows;
    const auto has = [&](uint32_t op) { return ((cfg.ext_ops_v033 >> (op - kOpIoRingOpen)) & 1u) != 0; };
    const auto rs = [&](size_t field, int index = -1, int scale = 8) { return M{rbx, int32_t(L.v033_at + field), index, scale}; };
    const auto xs = [&](size_t field, int index = -1, int scale = 1) { return M{rbx, int32_t(L.ext_at + field), index, scale}; };
    const auto at = [](Reg r, size_t field) { return M{r, int32_t(field)}; };
    using S = V033State;
    using R = V033Ring;
    const auto sys = [&](uint32_t nr) {
        a.imm(rax, nr);
        a.syscall();
    };
    const auto fn = [&](V033Fn k) { a.call_mem(rs(offsetof(S, fn) + 8 * size_t(k))); };
    const auto cmp_j = [&](Reg r, int32_t v, CC c, Asm::Label to) {
        a.alu(Alu::Cmp, r, v);
        a.jcc(c, to);
    };
    const auto zero_j = [&](Reg r, Asm::Label to) {
        a.test(r, r);
        a.jcc(CC::E, to);
    };
    const auto set_j = [&](Reg r, Asm::Label to) {
        a.test(r, r);
        a.jcc(CC::NE, to);
    };
    const auto false_j = [&](Asm::Label to) {
        a.test32(rax, rax);
        a.jcc(CC::E, to);
    };
    const auto mfence = [&]() { a.bytes(std::string_view("\x0F\xAE\xF0", 3)); };

    std::array<Asm::Label, kCapErrKindCount> fail_k{};
    std::array<bool, kCapErrKindCount> fail_used{};
    const auto fail_as = [&](uint32_t kind) {
        if (!fail_used[kind]) fail_k[kind] = a.label();
        fail_used[kind] = true;
        return fail_k[kind];
    };
    const Asm::Label fail_os = a.label(), done = a.label(), leave = a.label(), record = a.label(), out = a.label(),
                     bounds = a.label(), find_ring = a.label(), find_fd = a.label(), need_fn = a.label();
    const Asm::Label invalid = fail_as(kErrInvalidArg);
    const Asm::Label bad_handle = fail_as(kErrBadHandle);

    // ---- entry: ecx = op id, rdx = &KernelCtx -----------------------------------------------------------------------
    a.lea(rax, M{rcx, -int32_t(kOpIoRingOpen)});
    a.mov32(rax, rax);
    cmp_j(rax, int32_t(kOpIoRingSubmitFixedWrite - kOpIoRingOpen), CC::A, next_disp);
    for (Reg r : kSaved) a.push(r);
    a.alu(Alu::Sub, rsp, kFrame);
    a.lea(rbx, Sym::Data, kCtxAt);
    a.mov32(rbp, rax);

    // 1. Validate KernelCtx & shadow region bounds
    const Asm::Label bad_context = fail_as(kErrBadContext);
    a.alu(Alu::Cmp, rdx, rbx);
    a.jcc(CC::NE, bad_context);
    a.lea(rax, st(0));
    a.alu(Alu::Cmp, rax, M{rbx, kCapCtxAt});
    a.jcc(CC::NE, bad_context);
    a.load32(rax, M{rbx, kCountAt});
    a.alu(Alu::Cmp, rax, st(offsetof(CapRuntimeState, region_count)));
    a.jcc(CC::NE, bad_context);
    {
        a.imm(rcx, 0);
        const Asm::Label loop = a.here();
        a.load(rax, M{rbx, kBoundsAt, rcx, 8});
        a.alu(Alu::Cmp, rax, st(offsetof(CapRuntimeState, shadow), rcx));
        a.jcc(CC::NE, bad_context);
        a.inc(rcx);
        cmp_j(rcx, int32_t(3 * abi::kKernelCtxMaxRegions), CC::B, loop);
    }

    // 2. Permission check (ExeConstV033::allowed_ops)
    a.lea(r11, Sym::Ro, cfg.ro_v033);
    a.bt(at(r11, offsetof(ExeConstV033, allowed_ops)), rbp);
    a.jcc(CC::AE, fail_as(kErrPermissionDenied));

    // 3. Operation quota
    a.lea(r11, Sym::Ro, cfg.ro_const);
    a.load(rax, st(offsetof(CapRuntimeState, io_ops)));
    a.alu(Alu::Cmp, rax, at(r11, offsetof(ExeConst, max_io_ops)));
    a.jcc(CC::AE, fail_as(kErrQuotaExceeded));
    a.inc(rax);
    a.store(st(offsetof(CapRuntimeState, io_ops)), rax);
    if (win) a.clear_teb_last_error();

    // Snapshot all 6 capability arguments into V033State::args[0..5]
    for (size_t k = 0; k < 6; ++k) {
        a.load(rax, M{rbx, abi::cap_arg_offset(k)});
        a.store(rs(offsetof(S, args) + 8 * k), rax);
    }

    std::array<Asm::Label, kOpIoRingSubmitFixedWrite - kOpIoRingOpen + 1> op{};
    for (uint32_t k = kOpIoRingOpen; k <= kOpIoRingSubmitFixedWrite; ++k) {
        op[k - kOpIoRingOpen] = a.label();
        if (has(k)) cmp_j(rbp, int32_t(k - kOpIoRingOpen), CC::E, op[k - kOpIoRingOpen]);
    }
    a.jmp(fail_as(kErrPermissionDenied));

    const auto check_buf = [&](Reg p, Reg n, bool writable) {
        a.mov(rdi, p);
        a.mov(rsi, n);
        a.imm(rdx, writable ? 1 : 0);
        a.call(bounds);
        false_j(fail_as(kErrBufferBounds));
    };

    // ========================================================================= cap.io_ring_open (94)
    if (has(kOpIoRingOpen)) {
        a.bind(op[0]);
        a.load(r12, rs(offsetof(S, args)));  // entries
        zero_j(r12, invalid);
        cmp_j(r12, 64, CC::A, invalid);
        // Find free V033Ring slot (0..kV033RingSlots-1)
        const Asm::Label slot_ok = a.label(), slot_loop = a.label();
        a.imm(rcx, 0);
        a.lea(r15, rs(offsetof(S, rings)));
        a.bind(slot_loop);
        a.load(rax, at(r15, offsetof(R, live)));
        zero_j(rax, slot_ok);
        a.alu(Alu::Add, r15, int32_t(sizeof(R)));
        a.inc(rcx);
        cmp_j(rcx, int32_t(kV033RingSlots), CC::B, slot_loop);
        a.jmp(fail_as(kErrQuotaExceeded));

        a.bind(slot_ok);
        a.inc(rcx);  // 1-based slot
        a.store(rs(offsetof(S, slot)), rcx);
        // Zero ring fields from +16 to +255
        a.imm(rcx, 16);
        const Asm::Label zloop = a.here();
        a.store_imm(M{r15, 0, rcx, 1}, 0);
        a.alu(Alu::Add, rcx, 8);
        cmp_j(rcx, 256, CC::B, zloop);

        if (win) {
            a.call(need_fn);
            false_j(fail_os);
            a.imm(rcx, UINT64_MAX);  // INVALID_HANDLE_VALUE
            a.imm(rdx, 0);
            a.imm(r8, 0);
            a.imm(r9, 0);
            fn(kV33CreateIocp);
            zero_j(rax, fail_os);
            a.store(at(r15, offsetof(R, ring_fd)), rax);
            a.store_imm(at(r15, offsetof(R, backend)), 2);  // Win32Iocp
            a.store_imm(at(r15, offsetof(R, live)), 1);
        } else {
            const Asm::Label lin_fb = a.label(), lin_done = a.label(), lin_fail_unmap_sq = a.label(), lin_fail_close = a.label();
            // Zero 128-byte params scratch
            a.imm(rcx, 0);
            const Asm::Label pz = a.here();
            a.store_imm(rs(offsetof(S, params), rcx, 8), 0);
            a.inc(rcx);
            cmp_j(rcx, 16, CC::B, pz);
            // SYS_io_uring_setup(425, entries, &params)
            a.mov(rdi, r12);
            a.lea(rsi, rs(offsetof(S, params)));
            sys(425);
            a.test(rax, rax);
            a.jcc(CC::S, lin_fb);
            a.mov(r13, rax);  // ring_fd
            // Check IORING_FEAT_SINGLE_MMAP (bit 0 at params + 20)
            a.load32(rax, rs(offsetof(S, params) + 20));
            a.test_imm(rax, 1);
            a.jcc(CC::E, lin_fail_close);
            // sq_ring_sz = sq_off.array(+64) + sq_entries(+0)*4; cq_ring_sz = cq_off.cqes(+100) + cq_entries(+4)*16
            a.load32(rax, rs(offsetof(S, params) + 0));
            a.shl(rax, 2);
            a.load32(rcx, rs(offsetof(S, params) + 64));
            a.alu(Alu::Add, rax, rcx);
            a.load32(rdx, rs(offsetof(S, params) + 4));
            a.shl(rdx, 4);
            a.load32(rcx, rs(offsetof(S, params) + 100));
            a.alu(Alu::Add, rdx, rcx);
            a.alu(Alu::Cmp, rax, rdx);
            a.cmov(CC::B, rax, rdx);
            a.mov(r14, rax);  // ring_sz
            // mmap(0, ring_sz, PROT_READ|PROT_WRITE=3, MAP_SHARED|MAP_POPULATE=0x8001, ring_fd, 0)
            a.imm(rdi, 0);
            a.mov(rsi, r14);
            a.imm(rdx, 3);
            a.imm(r10, 0x8001);
            a.mov(r8, r13);
            a.imm(r9, 0);
            sys(9);
            a.imm(rcx, UINT64_MAX - 4095);
            a.alu(Alu::Cmp, rax, rcx);
            a.jcc(CC::A, lin_fail_close);
            a.store(at(r15, offsetof(R, sq_ring)), rax);
            a.store(at(r15, offsetof(R, sq_ring_len)), r14);
            // mmap sqes: sqes_sz = sq_entries * 64, offset = 0x10000000
            a.load32(rsi, rs(offsetof(S, params) + 0));
            a.shl(rsi, 6);
            a.mov(r14, rsi);
            a.imm(rdi, 0);
            a.imm(rdx, 3);
            a.imm(r10, 0x8001);
            a.mov(r8, r13);
            a.imm(r9, 0x10000000);
            sys(9);
            a.imm(rcx, UINT64_MAX - 4095);
            a.alu(Alu::Cmp, rax, rcx);
            a.jcc(CC::A, lin_fail_unmap_sq);
            a.store(at(r15, offsetof(R, sqes)), rax);
            a.store(at(r15, offsetof(R, sqes_len)), r14);
            a.store(at(r15, offsetof(R, ring_fd)), r13);
            // Copy 8 u32 ring offsets
            const auto cp_off = [&](size_t p_off, size_t r_off) {
                a.load32(rax, rs(offsetof(S, params) + p_off));
                a.store32(at(r15, r_off), rax);
            };
            cp_off(40, offsetof(R, sq_head_off));
            cp_off(44, offsetof(R, sq_tail_off));
            cp_off(48, offsetof(R, sq_mask_off));
            cp_off(64, offsetof(R, sq_array_off));
            cp_off(80, offsetof(R, cq_head_off));
            cp_off(84, offsetof(R, cq_tail_off));
            cp_off(88, offsetof(R, cq_mask_off));
            cp_off(100, offsetof(R, cq_cqes_off));
            a.store_imm(at(r15, offsetof(R, backend)), 1);  // LinuxIoUring
            a.store_imm(at(r15, offsetof(R, live)), 1);
            a.jmp(lin_done);

            a.bind(lin_fail_unmap_sq);
            a.load(rdi, at(r15, offsetof(R, sq_ring)));
            a.load(rsi, at(r15, offsetof(R, sq_ring_len)));
            sys(11);  // munmap
            a.bind(lin_fail_close);
            a.mov(rdi, r13);
            sys(3);   // close
            a.bind(lin_fb);
            a.store_imm(at(r15, offsetof(R, ring_fd)), -1);
            a.store_imm(at(r15, offsetof(R, backend)), 3);  // pread/pwrite fallback
            a.store_imm(at(r15, offsetof(R, live)), 1);
            a.bind(lin_done);
        }
        a.load(rax, at(r15, offsetof(R, closes)));
        a.inc(rax);
        a.shl(rax, kCapHandleGenShift);
        a.alu(Alu::Or, rax, rs(offsetof(S, slot)));
        a.jmp(leave);
    }

    // ========================================================================= cap.io_ring_register_buf (99)
    if (has(kOpIoRingRegisterBuf)) {
        a.bind(op[kOpIoRingRegisterBuf - kOpIoRingOpen]);
        a.load(rdi, rs(offsetof(S, args) + 0));
        a.call(find_ring);
        zero_j(rax, bad_handle);
        a.mov(r15, rax);
        a.load(r12, rs(offsetof(S, args) + 8));   // buf
        a.load(r13, rs(offsetof(S, args) + 16));  // len
        zero_j(r13, invalid);
        cmp_j(r13, 16777216, CC::A, invalid);
        check_buf(r12, r13, true);
        a.load(r14, at(r15, offsetof(R, fixed_count)));
        cmp_j(r14, int32_t(kV033RegBufs), CC::AE, fail_as(kErrQuotaExceeded));
        // Store fixed_iov[idx] = {buf, len}
        a.mov(rax, r14);
        a.shl(rax, 4);
        a.lea(rdi, at(r15, offsetof(R, fixed_iov)));
        a.alu(Alu::Add, rdi, rax);
        a.store(M{rdi, 0}, r12);
        a.store(M{rdi, 8}, r13);
        a.lea(rax, M{r14, 1});
        a.store(at(r15, offsetof(R, fixed_count)), rax);
        if (win) {
            a.store_imm(at(r15, offsetof(R, fixed_registered)), 1);
        } else {
            const Asm::Label skip_reg = a.label(), do_reg = a.label(), reg_fail = a.label();
            a.load(rax, at(r15, offsetof(R, backend)));
            cmp_j(rax, 1, CC::NE, skip_reg);
            a.load(rax, at(r15, offsetof(R, fixed_registered)));
            zero_j(rax, do_reg);
            a.load(rdi, at(r15, offsetof(R, ring_fd)));
            a.imm(rsi, 1);  // IORING_UNREGISTER_BUFFERS
            a.imm(rdx, 0);
            a.imm(r10, 0);
            sys(427);
            a.bind(do_reg);
            a.load(rdi, at(r15, offsetof(R, ring_fd)));
            a.imm(rsi, 0);  // IORING_REGISTER_BUFFERS
            a.lea(rdx, at(r15, offsetof(R, fixed_iov)));
            a.load(r10, at(r15, offsetof(R, fixed_count)));
            sys(427);
            a.test(rax, rax);
            a.jcc(CC::NE, reg_fail);
            a.store_imm(at(r15, offsetof(R, fixed_registered)), 1);
            a.jmp(skip_reg);
            a.bind(reg_fail);
            a.store_imm(at(r15, offsetof(R, fixed_registered)), 0);
            a.bind(skip_reg);
        }
        a.mov(rax, r14);
        a.jmp(leave);
    }

    // ========================================================================= submit_{read,write,fixed_read,fixed_write}
    const auto emit_submit = [&](uint32_t op_id, bool is_write, bool is_fixed) {
        a.bind(op[op_id - kOpIoRingOpen]);
        // args: 0=ring, 1=fd, 2=buf_or_idx, 3=len, 4=offset, 5=tag
        a.load(rdi, rs(offsetof(S, args) + 0));
        a.call(find_ring);
        zero_j(rax, bad_handle);
        a.mov(r15, rax);  // &ring
        a.load(rdi, rs(offsetof(S, args) + 8));
        a.imm(rsi, is_write ? 2 : 1);
        a.call(find_fd);
        a.mov(r14, rax);  // os_fd / HANDLE
        a.load(r13, rs(offsetof(S, args) + 24));  // len
        if (is_fixed) {
            a.load(rcx, rs(offsetof(S, args) + 16));  // buf_idx
            a.alu(Alu::Cmp, rcx, at(r15, offsetof(R, fixed_count)));
            a.jcc(CC::AE, invalid);
            a.store(rs(offsetof(S, params) + 112), rcx);  // save buf_idx
            a.shl(rcx, 4);
            a.lea(rdi, at(r15, offsetof(R, fixed_iov)));
            a.alu(Alu::Add, rdi, rcx);
            a.load(r12, M{rdi, 0});  // buf_ptr
            a.load(rax, M{rdi, 8});  // reg_len
            a.alu(Alu::Cmp, r13, rax);
            a.jcc(CC::A, fail_as(kErrBufferBounds));
        } else {
            a.load(r12, rs(offsetof(S, args) + 16));  // buf_ptr
            check_buf(r12, r13, !is_write);
        }
        // Check & update io_bytes quota
        a.lea(r11, Sym::Ro, cfg.ro_const);
        a.load(rax, st(offsetof(CapRuntimeState, io_bytes)));
        a.mov(rcx, rax);
        a.alu(Alu::Add, rcx, r13);
        a.jcc(CC::B, fail_as(kErrQuotaExceeded));
        a.alu(Alu::Cmp, rcx, at(r11, offsetof(ExeConst, max_io_bytes)));
        a.jcc(CC::A, fail_as(kErrQuotaExceeded));
        a.store(st(offsetof(CapRuntimeState, io_bytes)), rcx);

        if (win) {
            const Asm::Label rw_ok = a.label(), rw_post = a.label();
            // Zero 32-byte OVERLAPPED at params[0..3] and set Offset/OffsetHigh at params+16
            a.store_imm(rs(offsetof(S, params) + 0), 0);
            a.store_imm(rs(offsetof(S, params) + 8), 0);
            a.load(rax, rs(offsetof(S, args) + 32));  // offset
            a.store(rs(offsetof(S, params) + 16), rax);
            a.store_imm(rs(offsetof(S, params) + 24), 0);
            a.store_imm(rs(offsetof(S, params) + 32), 0);  // lpNumberOfBytes
            a.mov(rcx, r14);
            a.mov(rdx, r12);
            a.mov32(r8, r13);
            a.lea(r9, rs(offsetof(S, params) + 32));
            a.lea(rax, rs(offsetof(S, params) + 0));
            a.store(M{rsp, 32}, rax);
            a.call_iat(is_write ? kWriteFile : kReadFile);
            a.test32(rax, rax);
            a.jcc(CC::NE, rw_ok);
            // Error: post err_flag = 1 in lpOverlapped
            a.imm(rdx, 0);
            a.imm(r9, 1);
            a.jmp(rw_post);
            a.bind(rw_ok);
            a.load32(rdx, rs(offsetof(S, params) + 32));
            a.imm(r9, 0);
            a.bind(rw_post);
            a.load(rcx, at(r15, offsetof(R, ring_fd)));
            a.load(r8, rs(offsetof(S, args) + 40));  // tag
            fn(kV33PostIocp);
            false_j(fail_os);
            a.imm(rax, 1);
            a.jmp(leave);
        } else {
            const Asm::Label lin_fb = a.label(), sq_ok = a.label();
            a.load(rax, at(r15, offsetof(R, backend)));
            cmp_j(rax, 1, CC::NE, lin_fb);
            // Linux io_uring SQE submission
            a.load(rsi, at(r15, offsetof(R, sq_ring)));
            a.load32(rcx, at(r15, offsetof(R, sq_tail_off)));
            a.load32(r8, M{rsi, 0, rcx, 1});  // tail
            a.load32(rcx, at(r15, offsetof(R, sq_mask_off)));
            a.load32(r9, M{rsi, 0, rcx, 1});  // mask
            a.mov32(r10, r8);
            a.alu(Alu::And, r10, r9);         // slot = tail & mask
            a.mov(rdi, r10);
            a.shl(rdi, 6);
            a.alu(Alu::Add, rdi, at(r15, offsetof(R, sqes)));  // sqe = sqes + slot*64
            for (int32_t z = 0; z < 64; z += 8) a.store_imm(M{rdi, z}, 0);
            if (is_fixed) {
                const Asm::Label use_unreg = a.label(), op_set = a.label();
                a.load(rax, at(r15, offsetof(R, fixed_registered)));
                zero_j(rax, use_unreg);
                a.imm(rax, is_write ? 5 : 4);  // IORING_OP_WRITE_FIXED / READ_FIXED
                a.store8(M{rdi, 0}, rax);
                a.load(rax, rs(offsetof(S, params) + 112));
                a.store16(M{rdi, 40}, rax);    // sqe.buf_index
                a.jmp(op_set);
                a.bind(use_unreg);
                a.imm(rax, is_write ? 23 : 22);
                a.store8(M{rdi, 0}, rax);
                a.bind(op_set);
            } else {
                a.imm(rax, is_write ? 23 : 22);  // IORING_OP_WRITE / READ
                a.store8(M{rdi, 0}, rax);
            }
            a.store32(M{rdi, 4}, r14);                     // sqe.fd
            a.load(rax, rs(offsetof(S, args) + 32));
            a.store(M{rdi, 8}, rax);                       // sqe.off
            a.store(M{rdi, 16}, r12);                      // sqe.addr
            a.store32(M{rdi, 24}, r13);                    // sqe.len
            a.load(rax, rs(offsetof(S, args) + 40));
            a.store(M{rdi, 32}, rax);                      // sqe.user_data
            // sq_array[slot] = slot
            a.load32(rcx, at(r15, offsetof(R, sq_array_off)));
            a.alu(Alu::Add, rcx, rsi);
            a.store32(M{rcx, 0, r10, 4}, r10);
            mfence();
            a.inc(r8);
            a.load32(rcx, at(r15, offsetof(R, sq_tail_off)));
            a.store32(M{rsi, 0, rcx, 1}, r8);
            mfence();
            // SYS_io_uring_enter(426, ring_fd, 1, 0, 0, 0, 0)
            a.load(rdi, at(r15, offsetof(R, ring_fd)));
            a.imm(rsi, 1);
            a.imm(rdx, 0);
            a.imm(r10, 0);
            a.imm(r8, 0);
            a.imm(r9, 0);
            sys(426);
            a.test(rax, rax);
            a.jcc(CC::S, fail_os);
            a.imm(rax, 1);
            a.jmp(leave);

            a.bind(lin_fb);
            a.load(rcx, at(r15, offsetof(R, pend_tail)));
            a.mov(rax, rcx);
            a.alu(Alu::Sub, rax, at(r15, offsetof(R, pend_head)));
            cmp_j(rax, int32_t(kV033PendCap), CC::AE, fail_as(kErrQuotaExceeded));
            a.mov(rdi, r14);
            a.mov(rsi, r12);
            a.mov(rdx, r13);
            a.load(r10, rs(offsetof(S, args) + 32));
            sys(is_write ? 18 : 17);  // SYS_pwrite64 / SYS_pread64
            a.test(rax, rax);
            a.jcc(CC::NS, sq_ok);
            a.imm(rax, UINT64_MAX);
            a.bind(sq_ok);
            a.load(rcx, at(r15, offsetof(R, pend_tail)));
            a.mov(rdx, rcx);
            a.alu(Alu::And, rdx, kV033PendCap - 1);
            a.shl(rdx, 4);
            a.lea(rdi, at(r15, offsetof(R, pend_ev)));
            a.alu(Alu::Add, rdi, rdx);
            a.load(rsi, rs(offsetof(S, args) + 40));  // tag
            a.store(M{rdi, 0}, rsi);
            a.store(M{rdi, 8}, rax);
            a.inc(rcx);
            a.store(at(r15, offsetof(R, pend_tail)), rcx);
            a.imm(rax, 1);
            a.jmp(leave);
        }
    };
    if (has(kOpIoRingSubmitRead)) emit_submit(kOpIoRingSubmitRead, false, false);
    if (has(kOpIoRingSubmitWrite)) emit_submit(kOpIoRingSubmitWrite, true, false);
    if (has(kOpIoRingSubmitFixedRead)) emit_submit(kOpIoRingSubmitFixedRead, false, true);
    if (has(kOpIoRingSubmitFixedWrite)) emit_submit(kOpIoRingSubmitFixedWrite, true, true);

    // ========================================================================= cap.io_ring_wait (97)
    if (has(kOpIoRingWait)) {
        a.bind(op[kOpIoRingWait - kOpIoRingOpen]);
        // args: 0=ring, 1=Out, 2=max_events, 3=min_complete, 4=timeout_ms
        a.load(rdi, rs(offsetof(S, args) + 0));
        a.call(find_ring);
        zero_j(rax, bad_handle);
        a.mov(r15, rax);
        a.load(r12, rs(offsetof(S, args) + 8));   // Out
        a.load(r13, rs(offsetof(S, args) + 16));  // max_events
        zero_j(r13, invalid);
        cmp_j(r13, 64, CC::A, invalid);
        a.mov(rax, r13);
        a.shl(rax, 4);
        check_buf(r12, rax, true);
        a.load(r14, rs(offsetof(S, args) + 24));  // min_complete
        a.alu(Alu::Cmp, r14, r13);
        a.cmov(CC::A, r14, r13);

        if (win) {
            const Asm::Label wloop = a.label(), wdone = a.label(), wok = a.label();
            a.store_imm(rs(offsetof(S, params) + 64), 0);  // count = 0
            a.bind(wloop);
            a.load(rax, rs(offsetof(S, params) + 64));
            a.alu(Alu::Cmp, rax, r13);
            a.jcc(CC::AE, wdone);
            // wait_ms = (count < min_complete) ? timeout_ms : 0
            a.imm(rcx, 0);
            a.load(rdx, rs(offsetof(S, args) + 32));
            a.alu(Alu::Cmp, rax, r14);
            a.cmov(CC::B, rcx, rdx);
            a.store(M{rsp, 32}, rcx);  // 5th arg dwMilliseconds
            a.load(rcx, at(r15, offsetof(R, ring_fd)));
            a.lea(rdx, rs(offsetof(S, params) + 32));  // lpNumberOfBytesTransferred
            a.lea(r8, rs(offsetof(S, params) + 40));   // lpCompletionKey (tag)
            a.lea(r9, rs(offsetof(S, params) + 48));   // lpOverlapped (err flag)
            fn(kV33GetIocp);
            a.test32(rax, rax);
            a.jcc(CC::E, wdone);
            a.load(rcx, rs(offsetof(S, params) + 64));
            a.mov(rdi, rcx);
            a.shl(rdi, 4);
            a.alu(Alu::Add, rdi, r12);
            a.load(rax, rs(offsetof(S, params) + 40));  // tag
            a.store(M{rdi, 0}, rax);
            a.load32(rax, rs(offsetof(S, params) + 32));  // bytes
            a.load(rdx, rs(offsetof(S, params) + 48));    // err flag
            zero_j(rdx, wok);
            a.imm(rax, UINT64_MAX);
            a.bind(wok);
            a.store(M{rdi, 8}, rax);
            a.inc(rcx);
            a.store(rs(offsetof(S, params) + 64), rcx);
            a.jmp(wloop);
            a.bind(wdone);
            a.load(rax, rs(offsetof(S, params) + 64));
            a.jmp(leave);
        } else {
            const Asm::Label lin_fb = a.label(), skip_enter = a.label(), cq_loop = a.label(), cq_done = a.label(),
                             cq_pos = a.label(), fb_loop = a.label(), fb_done = a.label();
            a.load(rax, at(r15, offsetof(R, backend)));
            cmp_j(rax, 1, CC::NE, lin_fb);
            zero_j(r14, skip_enter);
            // SYS_io_uring_enter(426, ring_fd, 0, min_complete, IORING_ENTER_GETEVENTS=1, 0, 0)
            a.load(rdi, at(r15, offsetof(R, ring_fd)));
            a.imm(rsi, 0);
            a.mov(rdx, r14);
            a.imm(r10, 1);
            a.imm(r8, 0);
            a.imm(r9, 0);
            sys(426);
            a.bind(skip_enter);
            mfence();
            a.load(rsi, at(r15, offsetof(R, sq_ring)));
            a.load32(rcx, at(r15, offsetof(R, cq_head_off)));
            a.load32(r8, M{rsi, 0, rcx, 1});   // head
            a.load32(rcx, at(r15, offsetof(R, cq_tail_off)));
            a.load32(r9, M{rsi, 0, rcx, 1});   // tail
            a.load32(rcx, at(r15, offsetof(R, cq_mask_off)));
            a.load32(r10, M{rsi, 0, rcx, 1});  // mask
            a.load32(r11, at(r15, offsetof(R, cq_cqes_off)));
            a.alu(Alu::Add, r11, rsi);         // cqes ptr
            a.imm(rdx, 0);                     // count = 0
            a.bind(cq_loop);
            a.alu(Alu::Cmp, rdx, r13);
            a.jcc(CC::AE, cq_done);
            a.alu(Alu::Cmp, r8, r9);
            a.jcc(CC::E, cq_done);
            a.mov32(rcx, r8);
            a.alu(Alu::And, rcx, r10);
            a.shl(rcx, 4);
            a.load(rax, M{r11, 0, rcx, 1});    // cqe.user_data
            a.mov(rdi, rdx);
            a.shl(rdi, 4);
            a.store(M{r12, 0, rdi, 1}, rax);
            a.load32s(rax, M{r11, 8, rcx, 1}); // cqe.res (signed i32 -> i64)
            a.test(rax, rax);
            a.jcc(CC::NS, cq_pos);
            a.imm(rax, UINT64_MAX);
            a.bind(cq_pos);
            a.store(M{r12, 8, rdi, 1}, rax);
            a.inc(r8);
            a.inc(rdx);
            a.jmp(cq_loop);
            a.bind(cq_done);
            mfence();
            a.load32(rcx, at(r15, offsetof(R, cq_head_off)));
            a.store32(M{rsi, 0, rcx, 1}, r8);
            a.mov(rax, rdx);
            a.jmp(leave);

            a.bind(lin_fb);
            a.imm(rdx, 0);
            a.load(r8, at(r15, offsetof(R, pend_head)));
            a.load(r9, at(r15, offsetof(R, pend_tail)));
            a.bind(fb_loop);
            a.alu(Alu::Cmp, rdx, r13);
            a.jcc(CC::AE, fb_done);
            a.alu(Alu::Cmp, r8, r9);
            a.jcc(CC::E, fb_done);
            a.mov(rcx, r8);
            a.alu(Alu::And, rcx, kV033PendCap - 1);
            a.shl(rcx, 4);
            a.lea(rsi, at(r15, offsetof(R, pend_ev)));
            a.alu(Alu::Add, rsi, rcx);
            a.mov(rdi, rdx);
            a.shl(rdi, 4);
            a.load(rax, M{rsi, 0});
            a.store(M{r12, 0, rdi, 1}, rax);
            a.load(rax, M{rsi, 8});
            a.store(M{r12, 8, rdi, 1}, rax);
            a.inc(r8);
            a.inc(rdx);
            a.jmp(fb_loop);
            a.bind(fb_done);
            a.store(at(r15, offsetof(R, pend_head)), r8);
            a.mov(rax, rdx);
            a.jmp(leave);
        }
    }

    // ========================================================================= cap.io_ring_close (98)
    if (has(kOpIoRingClose)) {
        a.bind(op[kOpIoRingClose - kOpIoRingOpen]);
        a.load(rdi, rs(offsetof(S, args) + 0));
        a.call(find_ring);
        zero_j(rax, bad_handle);
        a.mov(r15, rax);
        if (win) {
            a.load(rcx, at(r15, offsetof(R, ring_fd)));
            a.call_iat(kCloseHandle);
        } else {
            const Asm::Label cl_skip = a.label(), cl_unreg_done = a.label();
            a.load(rax, at(r15, offsetof(R, backend)));
            cmp_j(rax, 1, CC::NE, cl_skip);
            a.load(rax, at(r15, offsetof(R, fixed_registered)));
            zero_j(rax, cl_unreg_done);
            a.load(rdi, at(r15, offsetof(R, ring_fd)));
            a.imm(rsi, 1);  // IORING_UNREGISTER_BUFFERS
            a.imm(rdx, 0);
            a.imm(r10, 0);
            sys(427);
            a.bind(cl_unreg_done);
            a.load(rdi, at(r15, offsetof(R, sqes)));
            a.load(rsi, at(r15, offsetof(R, sqes_len)));
            sys(11);  // munmap
            a.load(rdi, at(r15, offsetof(R, sq_ring)));
            a.load(rsi, at(r15, offsetof(R, sq_ring_len)));
            sys(11);  // munmap
            a.load(rdi, at(r15, offsetof(R, ring_fd)));
            sys(3);   // close
            a.bind(cl_skip);
        }
        a.store_imm(at(r15, offsetof(R, live)), 0);
        a.store_imm(at(r15, offsetof(R, backend)), 0);
        a.store_imm(at(r15, offsetof(R, fixed_count)), 0);
        a.store_imm(at(r15, offsetof(R, fixed_registered)), 0);
        a.load(rax, at(r15, offsetof(R, closes)));
        a.inc(rax);
        a.store(at(r15, offsetof(R, closes)), rax);
        a.jmp(done);
    }

    // ---- exit paths & helpers ---------------------------------------------------------------------------------------
    a.bind(done);
    a.imm(rax, 0);
    a.bind(leave);
    a.imm(rcx, 0);
    a.jmp(out);
    for (uint32_t k = 0; k < kCapErrKindCount; ++k) {
        if (!fail_used[k]) continue;
        a.bind(fail_k[k]);
        a.imm(rcx, cap_err_pack(k, 0));
        a.jmp(record);
    }
    a.bind(fail_os);
    {
        if (win) {
            a.load_teb_last_error(rcx);
        } else {
            a.imm(rcx, 0);
            a.alu(Alu::Sub, rcx, rax);
        }
        a.imm(r8, kErrIoError);
        for (const uint32_t e : kCapErrOsNumbers) {
            const uint32_t k = cap_err_kind_of_os(e, win);
            if (k == kErrIoError) continue;
            a.imm(r9, k);
            a.alu(Alu::Cmp, rcx, int32_t(e));
            a.cmov(CC::E, r8, r9);
        }
        a.shl(r8, 32);
        a.alu(Alu::Or, rcx, r8);
    }
    a.bind(record);
    a.imm(rax, UINT64_MAX);
    a.bind(out);
    a.store(xs(offsetof(ExtState, last_error)), rcx);
    a.alu(Alu::Add, rsp, kFrame);
    for (size_t i = std::size(kSaved); i-- > 0;) a.pop(kSaved[i]);
    a.ret();

    emit_bounds(a, cfg, bounds, kFrame);

    // find_ring(rdi = handle) -> rax = &V033Ring or 0
    a.bind(find_ring);
    {
        const Asm::Label none = a.label();
        a.mov(rax, rdi);
        a.alu(Alu::And, rax, 0xFFFF);
        a.lea(rcx, M{rax, -1});
        cmp_j(rcx, int32_t(kV033RingSlots), CC::AE, none);
        a.shl(rcx, 9);  // sizeof(V033Ring) == 512
        a.lea(rsi, rs(offsetof(S, rings)));
        a.alu(Alu::Add, rsi, rcx);
        a.load(rcx, M{rsi, 0});
        zero_j(rcx, none);
        a.load(rcx, M{rsi, 8});
        a.inc(rcx);
        a.shl(rcx, kCapHandleGenShift);
        a.alu(Alu::Or, rcx, rax);
        a.alu(Alu::Cmp, rcx, rdi);
        a.jcc(CC::NE, none);
        a.mov(rax, rsi);
        a.ret();
        a.bind(none);
        a.imm(rax, 0);
        a.ret();
    }

    // find_fd(rdi = fd_handle, esi = need_flag) -> rax = OS fd/HANDLE (or jumps to bad_handle after popping ret addr)
    a.bind(find_fd);
    {
        const Asm::Label fail_fd = a.label();
        a.mov32(rax, rdi);
        a.alu(Alu::And, rax, (1 << kCapHandleGenShift) - 1);
        a.dec(rax);
        cmp_j(rax, int32_t(kExtSlots), CC::AE, fail_fd);
        a.shl(rax, 4);
        a.lea(rcx, xs(offsetof(ExtState, fds), rax, 1));
        a.load32(rdx, M{rcx, 12});  // closes
        a.inc(rdx);
        a.mov(r8, rdi);
        a.shr(r8, kCapHandleGenShift);
        a.alu(Alu::Cmp, rdx, r8);
        a.jcc(CC::NE, fail_fd);
        a.load32(rdx, M{rcx, 8});   // open flags
        a.test(rdx, rsi);
        a.jcc(CC::E, fail_fd);
        a.load(rax, M{rcx, 0});
        a.ret();
        a.bind(fail_fd);
        a.alu(Alu::Add, rsp, 8);
        a.jmp(bad_handle);
    }

    a.bind(need_fn);
    if (win) {
        const Asm::Label next = a.label(), end = a.label(), names = a.label(), dll = a.label(), ch = a.label(), over = a.label();
        a.alu(Alu::Sub, rsp, 40);
        a.imm(rax, 1);
        a.load(rcx, rs(offsetof(S, ready)));
        set_j(rcx, end);
        a.push(r12);
        a.push(r13);
        a.push(r14);
        a.alu(Alu::Sub, rsp, 40);
        a.lea(rcx, dll);
        a.call_iat(kLoadLibraryA);
        zero_j(rax, over);
        a.mov(r12, rax);
        a.lea(r13, names);
        a.imm(r14, 0);
        a.bind(next);
        a.mov(rcx, r12);
        a.mov(rdx, r13);
        a.call_iat(kGetProcAddress);
        zero_j(rax, over);
        a.store(rs(offsetof(S, fn), r14), rax);
        a.bind(ch);
        a.load8(rax, M{r13, 0});
        a.inc(r13);
        set_j(rax, ch);
        a.inc(r14);
        cmp_j(r14, kV33FnCount, CC::B, next);
        a.store_imm(rs(offsetof(S, ready)), 1);
        a.imm(rax, 1);
        a.bind(over);
        a.alu(Alu::Add, rsp, 40);
        a.pop(r14);
        a.pop(r13);
        a.pop(r12);
        a.bind(end);
        a.alu(Alu::Add, rsp, 40);
        a.ret();
        a.bind(dll);
        a.bytes(std::string_view("kernel32.dll\0", 13));
        a.bind(names);
        for (const std::string_view s : kV033FnNames) {
            a.bytes(s);
            a.bytes(std::string_view("\0", 1));
        }
    }
}

// =====================================================================================================================
// v0.3.8: Standalone zero-libc cap.win_* (72..76) — Windows Win32 GDI (dynamic user32/gdi32) & Linux zero-libc FB/Audio
// Placed in front of emit_dispatch_v033 ONLY when cfg.ext_ops_v038 != 0 (zero byte impact on non-GUI binaries).
// =====================================================================================================================
inline void emit_dispatch_v038(Asm& a, Os os, const ExeConfig& cfg, Asm::Label next_disp) {
    static constexpr Reg kSaved[8] = {rbx, rbp, rsi, rdi, r12, r13, r14, r15};
    static constexpr int32_t kFrame = 136;
    const Layout L = exe_layout(os, cfg);
    const LayoutScope scope(L);
    const bool win = os == Os::Windows;
    const auto has = [&](uint32_t op) { return ((cfg.ext_ops_v038 >> (op - kOpWinOpen)) & 1u) != 0; };
    const auto ws = [&](size_t field, int index = -1, int scale = 8) { return M{rbx, int32_t(L.v038_at + field), index, scale}; };
    const auto xs = [&](size_t field, int index = -1, int scale = 1) { return M{rbx, int32_t(L.ext_at + field), index, scale}; };
    const auto at = [](Reg r, size_t field) { return M{r, int32_t(field)}; };
    using S = V038State;
    using W = V038Win;
    const auto fn = [&](V038Fn k) { a.call_mem(ws(offsetof(S, fn) + 8 * size_t(k))); };
    const auto cmp_j = [&](Reg r, int32_t v, CC c, Asm::Label to) {
        a.alu(Alu::Cmp, r, v);
        a.jcc(c, to);
    };
    const auto zero_j = [&](Reg r, Asm::Label to) {
        a.test(r, r);
        a.jcc(CC::E, to);
    };
    const auto set_j = [&](Reg r, Asm::Label to) {
        a.test(r, r);
        a.jcc(CC::NE, to);
    };
    const auto false_j = [&](Asm::Label to) {
        a.test32(rax, rax);
        a.jcc(CC::E, to);
    };

    std::array<Asm::Label, kCapErrKindCount> fail_k{};
    std::array<bool, kCapErrKindCount> fail_used{};
    const auto fail_as = [&](uint32_t kind) {
        if (!fail_used[kind]) fail_k[kind] = a.label();
        fail_used[kind] = true;
        return fail_k[kind];
    };
    const Asm::Label done = a.label(), leave = a.label(), record = a.label(), out = a.label(),
                     bounds = a.label(), find_win = a.label(), need_gui = a.label(), aot_wnd_proc = a.label();
    const Asm::Label invalid = fail_as(kErrInvalidArg);
    const Asm::Label bad_handle = fail_as(kErrBadHandle);

    // ---- entry: ecx = op id, rdx = &KernelCtx -----------------------------------------------------------------------
    a.lea(rax, M{rcx, -int32_t(kOpWinOpen)});
    a.mov32(rax, rax);
    cmp_j(rax, int32_t(kOpWinAudioWrite - kOpWinOpen), CC::A, next_disp);
    for (Reg r : kSaved) a.push(r);
    a.alu(Alu::Sub, rsp, kFrame);
    a.lea(rbx, Sym::Data, kCtxAt);
    a.mov32(rbp, rax);

    // 1. Validate KernelCtx & shadow region bounds
    const Asm::Label bad_context = fail_as(kErrBadContext);
    a.alu(Alu::Cmp, rdx, rbx);
    a.jcc(CC::NE, bad_context);
    a.lea(rax, st(0));
    a.alu(Alu::Cmp, rax, M{rbx, kCapCtxAt});
    a.jcc(CC::NE, bad_context);
    a.load32(rax, M{rbx, kCountAt});
    a.alu(Alu::Cmp, rax, st(offsetof(CapRuntimeState, region_count)));
    a.jcc(CC::NE, bad_context);
    {
        a.imm(rcx, 0);
        const Asm::Label loop = a.here();
        a.load(rax, M{rbx, kBoundsAt, rcx, 8});
        a.alu(Alu::Cmp, rax, st(offsetof(CapRuntimeState, shadow), rcx));
        a.jcc(CC::NE, bad_context);
        a.inc(rcx);
        cmp_j(rcx, int32_t(3 * abi::kKernelCtxMaxRegions), CC::B, loop);
    }

    // 2. Permission check (ExeConstV038::allowed_ops)
    a.lea(r11, Sym::Ro, cfg.ro_v038);
    a.bt(at(r11, offsetof(ExeConstV038, allowed_ops)), rbp);
    a.jcc(CC::AE, fail_as(kErrPermissionDenied));

    // 3. Operation quota
    a.lea(r11, Sym::Ro, cfg.ro_const);
    a.load(rax, st(offsetof(CapRuntimeState, io_ops)));
    a.alu(Alu::Cmp, rax, at(r11, offsetof(ExeConst, max_io_ops)));
    a.jcc(CC::AE, fail_as(kErrQuotaExceeded));
    a.inc(rax);
    a.store(st(offsetof(CapRuntimeState, io_ops)), rax);
    if (win) a.clear_teb_last_error();

    // Snapshot all 6 capability arguments into V038State::args[0..5]
    for (size_t k = 0; k < 6; ++k) {
        a.load(rax, M{rbx, abi::cap_arg_offset(k)});
        a.store(ws(offsetof(S, args) + 8 * k), rax);
    }

    std::array<Asm::Label, kOpWinAudioWrite - kOpWinOpen + 1> op{};
    for (uint32_t k = kOpWinOpen; k <= kOpWinAudioWrite; ++k) {
        op[k - kOpWinOpen] = a.label();
        if (has(k)) cmp_j(rbp, int32_t(k - kOpWinOpen), CC::E, op[k - kOpWinOpen]);
    }
    a.jmp(fail_as(kErrPermissionDenied));

    const auto check_buf = [&](Reg p, Reg n, bool writable) {
        a.mov(rdi, p);
        a.mov(rsi, n);
        a.imm(rdx, writable ? 1 : 0);
        a.call(bounds);
        false_j(fail_as(kErrBufferBounds));
    };

    // ========================================================================= cap.win_open (72)
    // args: (title, title_len, width, height, flags) -> handle
    if (has(kOpWinOpen)) {
        a.bind(op[0]);
        a.load(r12, ws(offsetof(S, args) + 0));   // title ptr
        a.load(r13, ws(offsetof(S, args) + 8));   // title len
        a.load(r14, ws(offsetof(S, args) + 16));  // width
        a.load(r15, ws(offsetof(S, args) + 24));  // height
        cmp_j(r13, 256, CC::A, invalid);
        check_buf(r12, r13, false);
        zero_j(r14, invalid);
        zero_j(r15, invalid);
        cmp_j(r14, 4096, CC::A, invalid);
        cmp_j(r15, 4096, CC::A, invalid);

        // Find free V038Win slot (0..kV038WinSlots-1)
        const Asm::Label slot_ok = a.label(), slot_loop = a.label();
        a.imm(rcx, 0);
        a.lea(rsi, ws(offsetof(S, wins)));
        a.bind(slot_loop);
        a.load(rax, at(rsi, offsetof(W, live)));
        zero_j(rax, slot_ok);
        a.alu(Alu::Add, rsi, int32_t(sizeof(W)));
        a.inc(rcx);
        cmp_j(rcx, int32_t(kV038WinSlots), CC::B, slot_loop);
        a.jmp(fail_as(kErrQuotaExceeded));

        a.bind(slot_ok);
        // Copy title into S::title[0..r13] and NUL-terminate
        a.mov(rdi, rsi);  // rdi = &V038Win
        a.mov(rbp, rcx);  // rbp = slot index (0..3)
        {
            const Asm::Label cloop = a.label(), cdone = a.label();
            a.imm(rcx, 0);
            a.bind(cloop);
            a.alu(Alu::Cmp, rcx, r13);
            a.jcc(CC::AE, cdone);
            a.load8(rax, M{r12, 0, rcx, 1});
            a.store8(ws(offsetof(S, title), rcx, 1), rax);
            a.inc(rcx);
            a.jmp(cloop);
            a.bind(cdone);
            a.imm(rax, 0);
            a.store8(ws(offsetof(S, title), rcx, 1), rax);
        }
        a.load(r12, ws(offsetof(S, args) + 32));  // flags
        a.store_imm(at(rdi, offsetof(W, live)), 1);
        a.store(at(rdi, offsetof(W, width)), r14);
        a.store(at(rdi, offsetof(W, height)), r15);
        a.store_imm(at(rdi, offsetof(W, frames)), 0);
        a.store_imm(at(rdi, offsetof(W, last_hash)), 0);
        a.store_imm(at(rdi, offsetof(W, audio_samples)), 0);
        a.store_imm(at(rdi, offsetof(W, hwnd)), 0);
        a.store_imm(at(rdi, offsetof(W, hdc)), 0);
        a.store_imm(at(rdi, offsetof(W, closed_flag)), 0);
        a.store_imm(at(rdi, offsetof(W, hwo)), 0);
        a.store_imm(at(rdi, offsetof(W, ev_head)), 0);
        a.store_imm(at(rdi, offsetof(W, ev_tail)), 0);
        a.store_imm(at(rdi, offsetof(W, aring_next)), 0);
        for (size_t sl = 0; sl < kV038AudioSlots; ++sl) {
            const size_t base = offsetof(W, aring) + sl * sizeof(V038AudioSlot);
            a.store_imm(at(rdi, base + offsetof(V038AudioSlot, buf_ptr)), 0);
            a.store_imm(at(rdi, base + offsetof(V038AudioSlot, buf_cap)), 0);
            a.store_imm(at(rdi, base + offsetof(V038AudioSlot, active)), 0);
        }

        if (win) {
            const Asm::Label headless_win = a.label(), opened = a.label(), class_ready = a.label(),
                             s_env = a.label(), s_cls_w = a.label();
            a.imm(rax, 1);
            a.test(r12, rax);
            a.jcc(CC::NE, headless_win);
            a.mov(r13, rdi);  // save &V038Win across Win32 calls
            a.call(need_gui);
            cmp_j(rax, 2, CC::B, headless_win);
            // Check JOT_HEADLESS environment variable
            a.lea(rcx, s_env);
            a.lea(rdx, ws(offsetof(S, env_buf)));
            a.imm(r8, 16);
            fn(kV38GetEnvA);
            zero_j(rax, opened);
            a.load8(rax, ws(offsetof(S, env_buf)));
            cmp_j(rax, int32_t('1'), CC::E, headless_win);

            a.bind(opened);
            // v0.5.0 (P-2): Register custom Unicode WNDCLASSEXW ("JotAotWinClass") with aot_wnd_proc
            a.load(rax, ws(offsetof(S, wndclass_reg)));
            set_j(rax, class_ready);
            a.imm(rax, 0);
            for (int off = 0; off < 80; off += 8) a.store(ws(offsetof(S, wc) + size_t(off)), rax);
            a.imm(rax, 80);
            a.store32(ws(offsetof(S, wc) + 0), rax);         // cbSize = 80
            a.lea(rax, aot_wnd_proc);
            a.store(ws(offsetof(S, wc) + 8), rax);           // lpfnWndProc = aot_wnd_proc
            a.imm(rcx, 0);
            fn(kV38GetModHandleW);
            a.store(ws(offsetof(S, wc) + 24), rax);          // hInstance = GetModuleHandleW(NULL)
            a.lea(rax, s_cls_w);
            a.store(ws(offsetof(S, wc) + 64), rax);          // lpszClassName = L"JotAotWinClass"
            a.lea(rcx, ws(offsetof(S, wc)));
            fn(kV38RegClassExW);
            a.store_imm(ws(offsetof(S, wndclass_reg)), 1);
            a.bind(class_ready);

            // Convert UTF-8 S::title -> UTF-16LE S::wtitle
            a.imm(rax, 0);
            a.store32(ws(offsetof(S, wtitle)), rax);
            a.imm(rcx, 65001);
            a.imm(rdx, 0);
            a.lea(r8, ws(offsetof(S, title)));
            a.imm(r9, uint64_t(int64_t(-1)));
            a.lea(rax, ws(offsetof(S, wtitle)));
            a.store(M{rsp, 32}, rax);
            a.store_imm(M{rsp, 40}, 264);
            fn(kV38MultiByteToWideChar);

            // AdjustWindowRect(&rect{0, 0, w, h}, WS_OVERLAPPEDWINDOW, FALSE)
            a.imm(rax, 0);
            a.store32(ws(offsetof(S, rect) + 0), rax);
            a.store32(ws(offsetof(S, rect) + 4), rax);
            a.store32(ws(offsetof(S, rect) + 8), r14);
            a.store32(ws(offsetof(S, rect) + 12), r15);
            a.lea(rcx, ws(offsetof(S, rect)));
            a.imm(rdx, 0x00CF0000u);  // WS_OVERLAPPEDWINDOW
            a.imm(r8, 0);
            fn(kV38AdjWinRect);

            // CreateWindowExW(0, L"JotAotWinClass", wtitle, WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, rw, rh, 0,0,hInst,0)
            a.imm(rcx, 0);
            a.lea(rdx, s_cls_w);
            a.lea(r8, ws(offsetof(S, wtitle)));
            a.imm(r9, 0x00CF0000u);  // WS_OVERLAPPEDWINDOW (resizable; shown after GWLP_USERDATA is set)
            a.imm(rax, 0x80000000u);
            a.store(M{rsp, 32}, rax);
            a.store(M{rsp, 40}, rax);
            a.load32(rax, ws(offsetof(S, rect) + 8));
            a.load32(rsi, ws(offsetof(S, rect) + 0));
            a.alu(Alu::Sub, rax, rsi);
            a.store(M{rsp, 48}, rax);
            a.load32(rax, ws(offsetof(S, rect) + 12));
            a.load32(rsi, ws(offsetof(S, rect) + 4));
            a.alu(Alu::Sub, rax, rsi);
            a.store(M{rsp, 56}, rax);
            a.imm(rax, 0);
            a.store(M{rsp, 64}, rax);
            a.store(M{rsp, 72}, rax);
            a.load(rax, ws(offsetof(S, wc) + 24));
            a.store(M{rsp, 80}, rax);
            a.imm(rax, 0);
            a.store(M{rsp, 88}, rax);
            fn(kV38CreateWinExW);
            zero_j(rax, headless_win);
            a.store(at(r13, offsetof(W, hwnd)), rax);
            // SetWindowLongPtrW(hwnd, GWLP_USERDATA=-21, &V038Win)
            a.mov(rcx, rax);
            a.imm(rdx, uint64_t(int64_t(-21)));
            a.mov(r8, r13);
            fn(kV38SetWinLongPtrW);
            a.load(rcx, at(r13, offsetof(W, hwnd)));
            fn(kV38GetDC);
            a.store(at(r13, offsetof(W, hdc)), rax);
            a.load(rcx, at(r13, offsetof(W, hwnd)));
            a.imm(rdx, 5);  // SW_SHOW
            fn(kV38ShowWin);
            a.mov(rdi, r13);
            a.store(at(rdi, offsetof(W, flags)), r12);
            const Asm::Label ret_h = a.label();
            a.jmp(ret_h);

            a.bind(headless_win);
            a.alu(Alu::Or, r12, 1);
            a.store(at(rdi, offsetof(W, flags)), r12);
            a.bind(ret_h);
            a.load(rax, at(rdi, offsetof(W, closes)));
            a.inc(rax);
            a.shl(rax, kCapHandleGenShift);
            a.lea(rcx, M{rbp, 1});
            a.alu(Alu::Or, rax, rcx);
            a.jmp(leave);

            a.bind(s_env);
            a.bytes(std::string_view("JOT_HEADLESS\0", 13));
            a.align(2);
            a.bind(s_cls_w);
            a.bytes(std::string_view("J\0o\0t\0A\0o\0t\0W\0i\0n\0C\0l\0a\0s\0s\0\0\0", 30));
        } else {
            a.alu(Alu::Or, r12, 1);  // Linux standalone zero-libc framebuffer mode
            a.store(at(rdi, offsetof(W, flags)), r12);
            a.load(rax, at(rdi, offsetof(W, closes)));
            a.inc(rax);
            a.shl(rax, kCapHandleGenShift);
            a.lea(rcx, M{rbp, 1});
            a.alu(Alu::Or, rax, rcx);
            a.jmp(leave);
        }
    }

    // ========================================================================= cap.win_present (73)
    // args: (handle, pixels:u32[], pixel_count) -> frame_count
    if (has(kOpWinPresent)) {
        a.bind(op[1]);
        a.load(rdi, ws(offsetof(S, args) + 0));
        a.call(find_win);
        zero_j(rax, bad_handle);
        a.mov(r15, rax);  // &V038Win
        a.load(r12, ws(offsetof(S, args) + 8));   // pixels ptr
        a.load(r13, ws(offsetof(S, args) + 16));  // pixel_count
        cmp_j(r13, 16777216, CC::A, invalid);
        a.load(rax, at(r15, offsetof(W, width)));
        a.load(rcx, at(r15, offsetof(W, height)));
        a.mul(rcx);
        a.alu(Alu::Cmp, r13, rax);
        a.jcc(CC::B, invalid);  // v0.5.0 (S-3): reject pixel_count < width * height before StretchDIBits/hash
        a.mov(r14, r13);
        a.shl(r14, 2);  // nbytes = pixel_count * 4
        check_buf(r12, r14, false);

        // Compute deterministic FNV-1a 64-bit hash over presented pixels
        {
            const Asm::Label hloop = a.label(), hdone = a.label();
            a.imm(rax, 0xCBF29CE484222325ULL);
            a.imm(rsi, 0x00000100000001B3ULL);
            a.imm(rcx, 0);
            a.bind(hloop);
            a.alu(Alu::Cmp, rcx, r13);
            a.jcc(CC::AE, hdone);
            a.load32(rdi, M{r12, 0, rcx, 4});
            a.alu(Alu::Xor, rax, rdi);
            a.mul(rsi);
            a.inc(rcx);
            a.jmp(hloop);
            a.bind(hdone);
            a.store(at(r15, offsetof(W, last_hash)), rax);
        }

        if (win) {
            const Asm::Label no_blit = a.label();
            a.load(rcx, at(r15, offsetof(W, hdc)));
            zero_j(rcx, no_blit);
            // Populate BITMAPINFOHEADER at S::bmi (40 bytes)
            a.imm(rax, 40);
            a.store32(ws(offsetof(S, bmi) + 0), rax);
            a.load(r8, at(r15, offsetof(W, width)));
            a.store32(ws(offsetof(S, bmi) + 4), r8);
            a.load(r9, at(r15, offsetof(W, height)));
            a.imm(rax, 0);
            a.alu(Alu::Sub, rax, r9);  // -height (top-down DIB)
            a.store32(ws(offsetof(S, bmi) + 8), rax);
            a.imm(rax, 0x00200001u);  // planes=1, bitCount=32
            a.store32(ws(offsetof(S, bmi) + 12), rax);
            a.imm(rax, 0);
            for (int off = 16; off < 40; off += 4) a.store32(ws(offsetof(S, bmi) + size_t(off)), rax);
            // StretchDIBits(hdc, 0, 0, w, h, 0, 0, w, h, pixels, &bmi, 0, SRCCOPY)
            a.imm(rdx, 0);
            a.imm(r8, 0);
            a.load(r9, at(r15, offsetof(W, width)));
            a.load(rax, at(r15, offsetof(W, height)));
            a.store(M{rsp, 32}, rax);
            a.imm(rax, 0);
            a.store(M{rsp, 40}, rax);
            a.store(M{rsp, 48}, rax);
            a.store(M{rsp, 56}, r9);
            a.load(rax, at(r15, offsetof(W, height)));
            a.store(M{rsp, 64}, rax);
            a.store(M{rsp, 72}, r12);
            a.lea(rax, ws(offsetof(S, bmi)));
            a.store(M{rsp, 80}, rax);
            a.imm(rax, 0);
            a.store(M{rsp, 88}, rax);
            a.imm(rax, 0x00CC0020u);  // SRCCOPY
            a.store(M{rsp, 96}, rax);
            fn(kV38StretchDIBits);
            a.bind(no_blit);
        }

        a.load(rax, at(r15, offsetof(W, frames)));
        a.inc(rax);
        a.store(at(r15, offsetof(W, frames)), rax);
        a.jmp(leave);
    }

    // ========================================================================= cap.win_poll_event (74)
    // args: (handle, out:u64[4]) -> 0 none | 1 event | 2 closed
    if (has(kOpWinPollEvent)) {
        a.bind(op[2]);
        a.load(r12, ws(offsetof(S, args) + 8));
        a.imm(r13, 32);
        check_buf(r12, r13, true);
        a.load(rdi, ws(offsetof(S, args) + 0));
        a.call(find_win);
        zero_j(rax, bad_handle);
        a.mov(r15, rax);
        a.imm(rax, 0);
        for (int off = 0; off < 32; off += 8) a.store(M{r12, off}, rax);
        if (win) {
            // v0.5.0 (P-2): Pump thread message queue with PeekMessageW(NULL) so IME windows receive messages,
            // dispatching into aot_wnd_proc which populates V038Win::ev_buf[32][4].
            const Asm::Label no_hwnd = a.label(), pump = a.label(), pump_done = a.label(),
                             pop_ev = a.label(), check_alive = a.label(), ret_quit = a.label();
            a.load(r14, at(r15, offsetof(W, hwnd)));
            zero_j(r14, no_hwnd);
            a.imm(rbp, 64);
            a.bind(pump);
            zero_j(rbp, pump_done);
            a.dec(rbp);
            a.lea(rcx, ws(offsetof(S, msg)));
            a.imm(rdx, 0);  // NULL hwnd: delivers IME candidate/composition messages too
            a.imm(r8, 0);
            a.imm(r9, 0);
            a.imm(rax, 1);  // PM_REMOVE
            a.store(M{rsp, 32}, rax);
            fn(kV38PeekMsgW);
            false_j(pump_done);
            a.lea(rcx, ws(offsetof(S, msg)));
            fn(kV38TransMsg);
            a.lea(rcx, ws(offsetof(S, msg)));
            fn(kV38DispMsgW);
            a.jmp(pump);

            a.bind(pump_done);
            a.load(rcx, at(r15, offsetof(W, ev_head)));
            a.alu(Alu::Cmp, rcx, at(r15, offsetof(W, ev_tail)));
            a.jcc(CC::E, check_alive);
            // Pop event at slot (rcx & 31)
            a.bind(pop_ev);
            a.mov(rdx, rcx);
            a.alu(Alu::And, rdx, 31);
            a.shl(rdx, 5);  // * 32 bytes per event
            a.lea(rsi, M{r15, int32_t(offsetof(W, ev_buf)), rdx, 1});
            for (int off = 0; off < 32; off += 8) {
                a.load(rax, M{rsi, off});
                a.store(M{r12, off}, rax);
            }
            a.inc(rcx);
            a.store(at(r15, offsetof(W, ev_head)), rcx);
            a.load(rax, M{r12, 0});
            cmp_j(rax, 6, CC::E, ret_quit);
            a.imm(rax, 1);
            a.jmp(leave);

            a.bind(ret_quit);
            a.store_imm(at(r15, offsetof(W, closed_flag)), 1);
            a.imm(rax, 2);
            a.jmp(leave);

            a.bind(check_alive);
            a.load(rax, at(r15, offsetof(W, closed_flag)));
            set_j(rax, ret_quit);
            a.mov(rcx, r14);
            fn(kV38IsWindow);
            set_j(rax, done);
            a.store_imm(M{r12, 0}, 6);
            a.jmp(ret_quit);
            a.bind(no_hwnd);
        }
        a.jmp(done);
    }

    // ========================================================================= cap.win_close (75)
    // args: (handle) -> 0
    if (has(kOpWinClose)) {
        a.bind(op[3]);
        a.load(rdi, ws(offsetof(S, args) + 0));
        a.call(find_win);
        zero_j(rax, bad_handle);
        a.mov(r15, rax);
        if (win) {
            const Asm::Label no_wo = a.label(), cl_loop = a.label(), cl_unprep_skip = a.label(),
                             cl_free_skip = a.label(), no_dc = a.label(), no_w = a.label();
            a.load(rcx, at(r15, offsetof(W, hwo)));
            zero_j(rcx, no_wo);
            a.load(rax, ws(offsetof(S, fn) + 8 * size_t(kV38WaveOutReset)));
            zero_j(rax, no_wo);
            fn(kV38WaveOutReset);
            // Unprepare and free all 8 audio ring slots
            a.imm(r12, 0);
            a.lea(r13, at(r15, offsetof(W, aring)));
            a.bind(cl_loop);
            a.load(rax, at(r13, offsetof(V038AudioSlot, active)));
            zero_j(rax, cl_unprep_skip);
            a.load(rcx, at(r15, offsetof(W, hwo)));
            a.mov(rdx, r13);
            a.imm(r8, 48);
            fn(kV38WaveOutUnprep);
            a.store_imm(at(r13, offsetof(V038AudioSlot, active)), 0);
            a.bind(cl_unprep_skip);
            a.load(rcx, at(r13, offsetof(V038AudioSlot, buf_ptr)));
            zero_j(rcx, cl_free_skip);
            a.imm(rdx, 0);
            a.imm(r8, 0x8000);  // MEM_RELEASE
            a.call_iat(kVirtualFree);
            a.store_imm(at(r13, offsetof(V038AudioSlot, buf_ptr)), 0);
            a.store_imm(at(r13, offsetof(V038AudioSlot, buf_cap)), 0);
            a.bind(cl_free_skip);
            a.alu(Alu::Add, r13, int32_t(sizeof(V038AudioSlot)));
            a.inc(r12);
            cmp_j(r12, int32_t(kV038AudioSlots), CC::B, cl_loop);
            a.load(rcx, at(r15, offsetof(W, hwo)));
            fn(kV38WaveOutClose);
            a.bind(no_wo);
            a.load(r14, at(r15, offsetof(W, hwnd)));
            a.load(rdx, at(r15, offsetof(W, hdc)));
            zero_j(rdx, no_dc);
            a.mov(rcx, r14);
            fn(kV38ReleaseDC);
            a.bind(no_dc);
            zero_j(r14, no_w);
            a.mov(rcx, r14);
            fn(kV38DestroyWin);
            a.bind(no_w);
        }
        a.store_imm(at(r15, offsetof(W, hwnd)), 0);
        a.store_imm(at(r15, offsetof(W, hdc)), 0);
        a.store_imm(at(r15, offsetof(W, hwo)), 0);
        a.store_imm(at(r15, offsetof(W, live)), 0);
        a.load(rax, at(r15, offsetof(W, closes)));
        a.inc(rax);
        a.store(at(r15, offsetof(W, closes)), rax);
        a.jmp(done);
    }

    // ========================================================================= cap.win_audio_write (76)
    // args: (handle, samples:i16[], sample_count) -> samples_written
    if (has(kOpWinAudioWrite)) {
        a.bind(op[4]);
        a.load(rdi, ws(offsetof(S, args) + 0));
        a.call(find_win);
        zero_j(rax, bad_handle);
        a.mov(r15, rax);
        a.load(r12, ws(offsetof(S, args) + 8));   // samples ptr
        a.load(r13, ws(offsetof(S, args) + 16));  // sample_count
        cmp_j(r13, 1048576, CC::A, invalid);
        a.mov(r14, r13);
        a.shl(r14, 1);  // nbytes = sample_count * 2
        check_buf(r12, r14, false);
        a.load(rax, at(r15, offsetof(W, audio_samples)));
        a.alu(Alu::Add, rax, r13);
        a.store(at(r15, offsetof(W, audio_samples)), rax);
        const Asm::Label audio_done = a.label();
        zero_j(r13, audio_done);
        if (win) {
            const Asm::Label try_pace = a.label(), have_winmm = a.label(), have_hwo = a.label(),
                             is_mono = a.label(), fmt_ready = a.label(),
                             reclaim_top = a.label(), reclaim_loop = a.label(), reclaim_next = a.label(),
                             pick_loop = a.label(), pick_found = a.label(),
                             buf_ok = a.label(), cp_loop = a.label(), cp_done = a.label(),
                             wmm_loop = a.label(), wmm_ch = a.label(), wmm_fail = a.label(),
                             dll_wmm = a.label(), wmm_names = a.label();
            a.load(rax, at(r15, offsetof(W, flags)));
            a.test_imm(rax, 1);  // headless bit
            a.jcc(CC::NE, try_pace);
            // Lazily load winmm.dll waveOut functions (kV38WaveOutOpen..kV38WaveOutClose)
            a.load(rax, ws(offsetof(S, audio_ready)));
            cmp_j(rax, 2, CC::E, have_winmm);
            cmp_j(rax, 1, CC::E, try_pace);
            a.lea(rcx, dll_wmm);
            a.call_iat(kLoadLibraryA);
            zero_j(rax, wmm_fail);
            a.mov(rsi, rax);
            a.lea(rdi, wmm_names);
            a.imm(rbp, int32_t(kV38WaveOutOpen));
            a.bind(wmm_loop);
            a.mov(rcx, rsi);
            a.mov(rdx, rdi);
            a.call_iat(kGetProcAddress);
            zero_j(rax, wmm_fail);
            a.store(ws(offsetof(S, fn), rbp), rax);
            a.bind(wmm_ch);
            a.load8(rax, M{rdi, 0});
            a.inc(rdi);
            set_j(rax, wmm_ch);
            a.inc(rbp);
            cmp_j(rbp, int32_t(kV38FnCount), CC::B, wmm_loop);
            a.store_imm(ws(offsetof(S, audio_ready)), 2);
            a.jmp(have_winmm);
            a.bind(wmm_fail);
            a.store_imm(ws(offsetof(S, audio_ready)), 1);
            a.jmp(try_pace);

            a.bind(have_winmm);
            a.load(rcx, at(r15, offsetof(W, hwo)));
            set_j(rcx, have_hwo);
            // v0.5.0 (P-2): Stereo (flags & 4) or Mono (default) 48 kHz 16-bit PCM
            a.load(rax, at(r15, offsetof(W, flags)));
            a.test_imm(rax, 4);
            a.jcc(CC::E, is_mono);
            // Stereo: tag=1, ch=2 (0x00020001), rate=48000, avg=192000, align=4, bits=16 (0x00100004)
            a.imm(rax, 0x00020001u);
            a.store32(ws(offsetof(S, wfex) + 0), rax);
            a.imm(rax, 48000);
            a.store32(ws(offsetof(S, wfex) + 4), rax);
            a.imm(rax, 192000);
            a.store32(ws(offsetof(S, wfex) + 8), rax);
            a.imm(rax, 0x00100004u);
            a.store32(ws(offsetof(S, wfex) + 12), rax);
            a.jmp(fmt_ready);
            a.bind(is_mono);
            a.imm(rax, 0x00010001u);
            a.store32(ws(offsetof(S, wfex) + 0), rax);
            a.imm(rax, 48000);
            a.store32(ws(offsetof(S, wfex) + 4), rax);
            a.imm(rax, 96000);
            a.store32(ws(offsetof(S, wfex) + 8), rax);
            a.imm(rax, 0x00100002u);
            a.store32(ws(offsetof(S, wfex) + 12), rax);
            a.bind(fmt_ready);
            a.imm(rax, 0);
            a.store(ws(offsetof(S, wfex) + 16), rax);
            a.lea(rcx, at(r15, offsetof(W, hwo)));
            a.imm(rdx, 0xFFFFFFFFu);  // WAVE_MAPPER
            a.lea(r8, ws(offsetof(S, wfex)));
            a.imm(r9, 0);
            a.imm(rax, 0);
            a.store(M{rsp, 32}, rax);
            a.store(M{rsp, 40}, rax);
            fn(kV38WaveOutOpen);
            set_j(rax, try_pace);  // MMSYSERR_NOERROR == 0

            // Non-blocking 8-slot WAVEHDR ring: reclaim completed slots, pick a free slot, submit without blocking
            a.bind(have_hwo);
            a.imm(rdi, 250);  // max wait ms if all 8 slots simultaneously in flight
            a.bind(reclaim_top);
            a.imm(rbp, 0);
            a.lea(rsi, at(r15, offsetof(W, aring)));
            a.bind(reclaim_loop);
            a.load(rax, at(rsi, offsetof(V038AudioSlot, active)));
            zero_j(rax, reclaim_next);
            a.load32(rax, M{rsi, 24});  // whdr.dwFlags bit 0 = WHDR_DONE
            a.test_imm(rax, 1);
            a.jcc(CC::E, reclaim_next);
            a.load(rcx, at(r15, offsetof(W, hwo)));
            a.mov(rdx, rsi);
            a.imm(r8, 48);
            fn(kV38WaveOutUnprep);
            a.store_imm(at(rsi, offsetof(V038AudioSlot, active)), 0);
            a.bind(reclaim_next);
            a.alu(Alu::Add, rsi, int32_t(sizeof(V038AudioSlot)));
            a.inc(rbp);
            cmp_j(rbp, int32_t(kV038AudioSlots), CC::B, reclaim_loop);

            // Pick first free slot
            a.imm(rbp, 0);
            a.lea(rsi, at(r15, offsetof(W, aring)));
            a.bind(pick_loop);
            a.load(rax, at(rsi, offsetof(V038AudioSlot, active)));
            zero_j(rax, pick_found);
            a.alu(Alu::Add, rsi, int32_t(sizeof(V038AudioSlot)));
            a.inc(rbp);
            cmp_j(rbp, int32_t(kV038AudioSlots), CC::B, pick_loop);
            zero_j(rdi, audio_done);
            a.dec(rdi);
            a.imm(rcx, 1);
            a.call_iat(kSleep);
            a.jmp(reclaim_top);

            a.bind(pick_found);
            // Ensure slot buffer capacity >= r14 bytes
            a.load(rax, at(rsi, offsetof(V038AudioSlot, buf_cap)));
            a.alu(Alu::Cmp, rax, r14);
            a.jcc(CC::AE, buf_ok);
            {
                const Asm::Label no_old = a.label();
                a.load(rcx, at(rsi, offsetof(V038AudioSlot, buf_ptr)));
                zero_j(rcx, no_old);
                a.imm(rdx, 0);
                a.imm(r8, 0x8000);
                a.call_iat(kVirtualFree);
                a.bind(no_old);
            }
            a.imm(rcx, 0);
            a.mov(rdx, r14);
            a.imm(r8, 0x3000);  // MEM_COMMIT | MEM_RESERVE
            a.imm(r9, 4);       // PAGE_READWRITE
            a.call_iat(kVirtualAlloc);
            zero_j(rax, try_pace);
            a.store(at(rsi, offsetof(V038AudioSlot, buf_ptr)), rax);
            a.store(at(rsi, offsetof(V038AudioSlot, buf_cap)), r14);

            a.bind(buf_ok);
            // Copy r14 bytes from r12 -> slot.buf_ptr
            a.load(rdi, at(rsi, offsetof(V038AudioSlot, buf_ptr)));
            a.imm(rcx, 0);
            a.bind(cp_loop);
            a.alu(Alu::Cmp, rcx, r14);
            a.jcc(CC::AE, cp_done);
            a.load8(rax, M{r12, 0, rcx, 1});
            a.store8(M{rdi, 0, rcx, 1}, rax);
            a.inc(rcx);
            a.jmp(cp_loop);
            a.bind(cp_done);

            // Prepare and submit WAVEHDR non-blocking
            a.imm(rax, 0);
            for (int off = 0; off < 48; off += 8) a.store(M{rsi, off}, rax);
            a.load(rax, at(rsi, offsetof(V038AudioSlot, buf_ptr)));
            a.store(M{rsi, 0}, rax);
            a.store32(M{rsi, 8}, r14);
            a.load(rcx, at(r15, offsetof(W, hwo)));
            a.mov(rdx, rsi);
            a.imm(r8, 48);
            fn(kV38WaveOutPrep);
            set_j(rax, try_pace);
            a.load(rcx, at(r15, offsetof(W, hwo)));
            a.mov(rdx, rsi);
            a.imm(r8, 48);
            fn(kV38WaveOutWrite);
            {
                const Asm::Label wr_ok = a.label();
                zero_j(rax, wr_ok);
                a.load(rcx, at(r15, offsetof(W, hwo)));
                a.mov(rdx, rsi);
                a.imm(r8, 48);
                fn(kV38WaveOutUnprep);
                a.jmp(audio_done);
                a.bind(wr_ok);
            }
            a.store_imm(at(rsi, offsetof(V038AudioSlot, active)), 1);
            a.jmp(audio_done);

            // Real-time pacing when (flags & 2) != 0 OR live window with no audio device
            a.bind(try_pace);
            a.load(rax, at(r15, offsetof(W, flags)));
            a.test_imm(rax, 2);
            const Asm::Label do_sleep = a.label();
            a.jcc(CC::NE, do_sleep);
            a.test_imm(rax, 1);
            a.jcc(CC::NE, audio_done);
            a.bind(do_sleep);
            a.mov(rax, r13);
            a.imm(rcx, 1000);
            a.mul(rcx);
            a.imm(rcx, 48000);
            a.imm(rdx, 96000);
            a.load(rsi, at(r15, offsetof(W, flags)));
            a.test_imm(rsi, 4);
            a.cmov(CC::NE, rcx, rdx);
            a.imm(rdx, 0);
            a.div(rcx);
            a.imm(rcx, 5000);
            a.alu(Alu::Cmp, rax, rcx);
            a.cmov(CC::A, rax, rcx);
            zero_j(rax, audio_done);
            a.mov(rcx, rax);
            a.call_iat(kSleep);
            a.jmp(audio_done);

            a.bind(dll_wmm);
            a.bytes(std::string_view("winmm.dll\0", 10));
            a.bind(wmm_names);
            static constexpr std::array<std::string_view, 6> kWmm = {
                "waveOutOpen", "waveOutPrepareHeader", "waveOutWrite", "waveOutUnprepareHeader", "waveOutReset", "waveOutClose"};
            for (const std::string_view s : kWmm) {
                a.bytes(s);
                a.bytes(std::string_view("\0", 1));
            }
        } else {
            // Linux standalone: real-time pacing via nanosleep (syscall 35) when (flags & 2) != 0
            a.load(rax, at(r15, offsetof(W, flags)));
            a.test_imm(rax, 2);
            a.jcc(CC::E, audio_done);
            a.mov(rax, r13);
            a.imm(rcx, 1000);
            a.mul(rcx);
            a.imm(rcx, 48000);
            a.div(rcx);
            a.imm(rcx, 5000);
            a.alu(Alu::Cmp, rax, rcx);
            a.cmov(CC::A, rax, rcx);
            zero_j(rax, audio_done);
            a.imm(rdx, 0);
            a.imm(rcx, 1000);
            a.div(rcx);  // rax = sec, rdx = rem_ms
            a.store(ws(offsetof(S, ts) + 0), rax);
            a.mov(rax, rdx);
            a.imm(rcx, 1000000);
            a.mul(rcx);
            a.store(ws(offsetof(S, ts) + 8), rax);
            a.imm(rax, 35);  // SYS_nanosleep
            a.lea(rdi, ws(offsetof(S, ts)));
            a.imm(rsi, 0);
            a.syscall();
        }
        a.bind(audio_done);
        a.mov(rax, r13);
        a.jmp(leave);
    }

    // ---- exit paths & helpers ---------------------------------------------------------------------------------------
    a.bind(done);
    a.imm(rax, 0);
    a.bind(leave);
    a.imm(rcx, 0);
    a.jmp(out);
    for (uint32_t k = 0; k < kCapErrKindCount; ++k) {
        if (!fail_used[k]) continue;
        a.bind(fail_k[k]);
        a.imm(rcx, cap_err_pack(k, 0));
        a.jmp(record);
    }
    a.bind(record);
    a.imm(rax, UINT64_MAX);
    a.bind(out);
    a.store(xs(offsetof(ExtState, last_error)), rcx);
    a.alu(Alu::Add, rsp, kFrame);
    for (size_t i = std::size(kSaved); i-- > 0;) a.pop(kSaved[i]);
    a.ret();

    emit_bounds(a, cfg, bounds, kFrame);

    // find_win(rdi = handle) -> rax = &V038Win or 0
    a.bind(find_win);
    {
        const Asm::Label none = a.label();
        a.mov(rax, rdi);
        a.alu(Alu::And, rax, 0xFFFF);
        a.lea(rcx, M{rax, -1});
        cmp_j(rcx, int32_t(kV038WinSlots), CC::AE, none);
        a.shl(rcx, 11);  // sizeof(V038Win) == 2048
        a.lea(rsi, ws(offsetof(S, wins)));
        a.alu(Alu::Add, rsi, rcx);
        a.load(rcx, M{rsi, 0});
        zero_j(rcx, none);
        a.load(rcx, M{rsi, 8});
        a.inc(rcx);
        a.shl(rcx, kCapHandleGenShift);
        a.alu(Alu::Or, rcx, rax);
        a.alu(Alu::Cmp, rcx, rdi);
        a.jcc(CC::NE, none);
        a.mov(rax, rsi);
        a.ret();
        a.bind(none);
        a.imm(rax, 0);
        a.ret();
    }

    // v0.5.0 (P-2): Custom Unicode WndProc(rcx=hwnd, edx=msg, r8=wp, r9=lp) -> LRESULT
    a.bind(aot_wnd_proc);
    if (win) {
        const Asm::Label call_def = a.label(), push_ev = a.label(), ret0 = a.label(),
                         w_close = a.label(), w_kd = a.label(), w_ku = a.label(), w_ch = a.label(),
                         w_mm = a.label(), w_ld = a.label(), w_lu = a.label(),
                         w_rd = a.label(), w_ru = a.label(), w_md = a.label(), w_mu = a.label(),
                         w_wh = a.label(), w_sz = a.label(), w_mouse = a.label();
        a.push(rbx);
        a.push(r12);
        a.push(r13);
        a.push(r14);
        a.push(r15);
        a.alu(Alu::Sub, rsp, 48);  // 5 pushes (40) + ret (8) + 48 = 96 (16B aligned + 32B shadow)
        a.lea(rbx, Sym::Data, kCtxAt);
        a.mov(r12, rcx);           // hwnd
        a.mov32(r13, rdx);         // msg
        a.mov(r14, r8);            // wp
        a.mov(r15, r9);            // lp
        // self = GetWindowLongPtrW(hwnd, GWLP_USERDATA=-21)
        a.mov(rcx, r12);
        a.imm(rdx, uint64_t(int64_t(-21)));
        fn(kV38GetWinLongPtrW);
        zero_j(rax, call_def);
        a.mov(rdi, rax);  // rdi = &V038Win
        cmp_j(r13, 0x0010, CC::E, w_close);  // WM_CLOSE
        cmp_j(r13, 0x0100, CC::E, w_kd);     // WM_KEYDOWN
        cmp_j(r13, 0x0101, CC::E, w_ku);     // WM_KEYUP
        cmp_j(r13, 0x0102, CC::E, w_ch);     // WM_CHAR
        cmp_j(r13, 0x0286, CC::E, w_ch);     // WM_IME_CHAR
        cmp_j(r13, 0x0200, CC::E, w_mm);     // WM_MOUSEMOVE
        cmp_j(r13, 0x0201, CC::E, w_ld);     // WM_LBUTTONDOWN
        cmp_j(r13, 0x0202, CC::E, w_lu);     // WM_LBUTTONUP
        cmp_j(r13, 0x0204, CC::E, w_rd);     // WM_RBUTTONDOWN
        cmp_j(r13, 0x0205, CC::E, w_ru);     // WM_RBUTTONUP
        cmp_j(r13, 0x0207, CC::E, w_md);     // WM_MBUTTONDOWN
        cmp_j(r13, 0x0208, CC::E, w_mu);     // WM_MBUTTONUP
        cmp_j(r13, 0x020A, CC::E, w_wh);     // WM_MOUSEWHEEL
        cmp_j(r13, 0x0005, CC::E, w_sz);     // WM_SIZE

        a.bind(call_def);
        a.mov(rcx, r12);
        a.mov(rdx, r13);
        a.mov(r8, r14);
        a.mov(r9, r15);
        fn(kV38DefWndProcW);
        a.alu(Alu::Add, rsp, 48);
        a.pop(r15); a.pop(r14); a.pop(r13); a.pop(r12); a.pop(rbx);
        a.ret();

        a.bind(w_close);
        a.store_imm(at(rdi, offsetof(W, closed_flag)), 1);
        a.imm(rcx, 6); a.imm(rdx, 0); a.imm(r8, 0); a.imm(r9, 0);
        a.jmp(push_ev);

        a.bind(w_kd);
        a.imm(rcx, 1); a.mov(rdx, r14); a.imm(r8, 0); a.imm(r9, 0);
        a.jmp(push_ev);

        a.bind(w_ku);
        a.imm(rcx, 2); a.mov(rdx, r14); a.imm(r8, 0); a.imm(r9, 0);
        a.jmp(push_ev);

        a.bind(w_ch);
        a.imm(rcx, 7); a.mov(rdx, r14); a.imm(r8, 0); a.imm(r9, 0);
        a.jmp(push_ev);

        a.bind(w_mm);
        a.imm(rcx, 3); a.mov(rdx, r14); a.jmp(w_mouse);
        a.bind(w_ld); a.imm(rcx, 4); a.imm(rdx, 1); a.jmp(w_mouse);
        a.bind(w_lu); a.imm(rcx, 5); a.imm(rdx, 1); a.jmp(w_mouse);
        a.bind(w_rd); a.imm(rcx, 4); a.imm(rdx, 2); a.jmp(w_mouse);
        a.bind(w_ru); a.imm(rcx, 5); a.imm(rdx, 2); a.jmp(w_mouse);
        a.bind(w_md); a.imm(rcx, 4); a.imm(rdx, 3); a.jmp(w_mouse);
        a.bind(w_mu); a.imm(rcx, 5); a.imm(rdx, 3);
        a.bind(w_mouse);
        a.movsx16(r8, r15);
        a.mov(rax, r15);
        a.shr(rax, 16);
        a.movsx16(r9, rax);
        a.jmp(push_ev);

        a.bind(w_wh);
        a.imm(rcx, 8);
        a.mov(rax, r14);
        a.shr(rax, 16);
        a.movsx16(rdx, rax);
        a.movsx16(r8, r15);
        a.mov(rax, r15);
        a.shr(rax, 16);
        a.movsx16(r9, rax);
        a.jmp(push_ev);

        a.bind(w_sz);
        a.imm(rcx, 9);
        a.mov(rdx, r15);
        a.alu(Alu::And, rdx, 0xFFFF);
        a.mov(r8, r15);
        a.shr(r8, 16);
        a.alu(Alu::And, r8, 0xFFFF);
        a.imm(r9, 0);

        // Push {rcx, rdx, r8, r9} into V038Win::ev_buf if ring not full (tail - head < 32)
        a.bind(push_ev);
        a.load(rax, at(rdi, offsetof(W, ev_tail)));
        a.load(rsi, at(rdi, offsetof(W, ev_head)));
        a.mov(r10, rax);
        a.alu(Alu::Sub, r10, rsi);
        cmp_j(r10, int32_t(kV038EvRingCap), CC::AE, ret0);
        a.mov(r10, rax);
        a.alu(Alu::And, r10, 31);
        a.shl(r10, 5);
        a.lea(rsi, M{rdi, int32_t(offsetof(W, ev_buf)), r10, 1});
        a.store(M{rsi, 0}, rcx);
        a.store(M{rsi, 8}, rdx);
        a.store(M{rsi, 16}, r8);
        a.store(M{rsi, 24}, r9);
        a.inc(rax);
        a.store(at(rdi, offsetof(W, ev_tail)), rax);

        a.bind(ret0);
        a.imm(rax, 0);
        a.alu(Alu::Add, rsp, 48);
        a.pop(r15); a.pop(r14); a.pop(r13); a.pop(r12); a.pop(rbx);
        a.ret();
    }

    a.bind(need_gui);
    if (win) {
        const Asm::Label end = a.label(), over = a.label(), k_loop = a.label(), k_ch = a.label(),
                         u_loop = a.label(), u_ch = a.label(),
                         dll_k = a.label(), dll_u = a.label(), dll_g = a.label(),
                         k_names = a.label(), u_names = a.label(), fn_dib = a.label();
        a.alu(Alu::Sub, rsp, 40);
        a.load(rax, ws(offsetof(S, ready)));
        cmp_j(rax, 2, CC::AE, end);
        a.push(r12);
        a.push(r13);
        a.push(r14);
        a.alu(Alu::Sub, rsp, 40);
        // 1. kernel32.dll -> 3 functions (indices 0..2)
        a.lea(rcx, dll_k);
        a.call_iat(kLoadLibraryA);
        zero_j(rax, over);
        a.mov(r12, rax);
        a.lea(r13, k_names);
        a.imm(r14, 0);
        a.bind(k_loop);
        a.mov(rcx, r12);
        a.mov(rdx, r13);
        a.call_iat(kGetProcAddress);
        zero_j(rax, over);
        a.store(ws(offsetof(S, fn), r14), rax);
        a.bind(k_ch);
        a.load8(rax, M{r13, 0});
        a.inc(r13);
        set_j(rax, k_ch);
        a.inc(r14);
        cmp_j(r14, int32_t(kV38RegClassExW), CC::B, k_loop);
        // 2. user32.dll -> 14 functions (indices kV38RegClassExW..kV38IsWindow)
        a.lea(rcx, dll_u);
        a.call_iat(kLoadLibraryA);
        zero_j(rax, over);
        a.mov(r12, rax);
        a.lea(r13, u_names);
        a.imm(r14, int32_t(kV38RegClassExW));
        a.bind(u_loop);
        a.mov(rcx, r12);
        a.mov(rdx, r13);
        a.call_iat(kGetProcAddress);
        zero_j(rax, over);
        a.store(ws(offsetof(S, fn), r14), rax);
        a.bind(u_ch);
        a.load8(rax, M{r13, 0});
        a.inc(r13);
        set_j(rax, u_ch);
        a.inc(r14);
        cmp_j(r14, int32_t(kV38StretchDIBits), CC::B, u_loop);
        // 3. gdi32.dll -> StretchDIBits
        a.lea(rcx, dll_g);
        a.call_iat(kLoadLibraryA);
        zero_j(rax, over);
        a.mov(rcx, rax);
        a.lea(rdx, fn_dib);
        a.call_iat(kGetProcAddress);
        zero_j(rax, over);
        a.store(ws(offsetof(S, fn) + 8 * size_t(kV38StretchDIBits)), rax);
        a.store_imm(ws(offsetof(S, ready)), 2);
        a.imm(rax, 2);
        a.bind(over);
        a.alu(Alu::Add, rsp, 40);
        a.pop(r14);
        a.pop(r13);
        a.pop(r12);
        a.bind(end);
        a.alu(Alu::Add, rsp, 40);
        a.ret();
        a.bind(dll_k);
        a.bytes(std::string_view("kernel32.dll\0", 13));
        a.bind(k_names);
        static constexpr std::array<std::string_view, 3> kK32 = {
            "GetEnvironmentVariableA", "MultiByteToWideChar", "GetModuleHandleW"};
        for (const std::string_view s : kK32) {
            a.bytes(s);
            a.bytes(std::string_view("\0", 1));
        }
        a.bind(dll_u);
        a.bytes(std::string_view("user32.dll\0", 11));
        a.bind(u_names);
        static constexpr std::array<std::string_view, 14> kU32 = {
            "RegisterClassExW", "CreateWindowExW", "DefWindowProcW", "SetWindowLongPtrW", "GetWindowLongPtrW",
            "AdjustWindowRect", "ShowWindow", "PeekMessageW", "TranslateMessage", "DispatchMessageW",
            "GetDC", "ReleaseDC", "DestroyWindow", "IsWindow"};
        for (const std::string_view s : kU32) {
            a.bytes(s);
            a.bytes(std::string_view("\0", 1));
        }
        a.bind(dll_g);
        a.bytes(std::string_view("gdi32.dll\0", 10));
        a.bind(fn_dib);
        a.bytes(std::string_view("StretchDIBits\0", 14));
    }
}

// =====================================================================================================================
// v0.4.8: standalone zero-libc dynamic FFI dispatcher for cap.ffi_{open,sym,call_u64,close} (103..106)
// Windows pe-exe: live kernel32!LoadLibraryA / GetProcAddress / FreeLibrary + direct Win64 C ABI call.
// Linux static zero-libc elf-exe: clean fail-closed kErrFfiDenied (use Stage 0 `jot run` for Linux dlopen).
// Placed in front of emit_dispatch_v038 ONLY when cfg.ext_ops_v048 != 0 (zero byte impact on non-FFI binaries).
// =====================================================================================================================
inline void emit_dispatch_v048(Asm& a, Os os, const ExeConfig& cfg, Asm::Label next_disp, Asm::Label body_label = kNoLabel) {
    static constexpr Reg kSaved[8] = {rbx, rbp, rsi, rdi, r12, r13, r14, r15};
    static constexpr int32_t kFrame = 168;
    const Layout L = exe_layout(os, cfg);
    const LayoutScope scope(L);
    const bool win = os == Os::Windows;
    const auto has = [&](uint32_t op) {
        const uint32_t bit = (op >= kOpGpuInfo && op <= kOpGpuDispatchPtx) ? (16u + (op - kOpGpuInfo)) : (op - kOpFfiOpen);
        return ((cfg.ext_ops_v048 >> bit) & 1u) != 0;
    };
    const bool has_gpu = (cfg.ext_ops_v048 & 0x003F7C00u) != 0;
    const auto fs = [&](size_t field, int index = -1, int scale = 8) { return M{rbx, int32_t(L.v048_at + field), index, scale}; };
    const auto xs = [&](size_t field, int index = -1, int scale = 1) { return M{rbx, int32_t(L.ext_at + field), index, scale}; };
    const auto at = [](Reg r, size_t field) { return M{r, int32_t(field)}; };
    using S = V048State;
    using Lib = V048Lib;
    using SymE = V048Sym;
    const auto cmp_j = [&](Reg r, int32_t v, CC c, Asm::Label to) {
        a.alu(Alu::Cmp, r, v);
        a.jcc(c, to);
    };
    const auto zero_j = [&](Reg r, Asm::Label to) {
        a.test(r, r);
        a.jcc(CC::E, to);
    };
    const auto false_j = [&](Asm::Label to) {
        a.test32(rax, rax);
        a.jcc(CC::E, to);
    };
    const auto sys = [&](int32_t nr) {
        a.imm(rax, nr);
        a.syscall();
    };

    std::array<Asm::Label, kCapErrKindCount> fail_k{};
    std::array<bool, kCapErrKindCount> fail_used{};
    const auto fail_as = [&](uint32_t kind) {
        if (!fail_used[kind]) fail_k[kind] = a.label();
        fail_used[kind] = true;
        return fail_k[kind];
    };
    const Asm::Label done = a.label(), leave = a.label(), record = a.label(), out = a.label(),
                     bounds = a.label(), find_lib = a.label(), find_sym = a.label();
    const Asm::Label invalid = fail_as(kErrInvalidArg);
    const Asm::Label bad_handle = fail_as(kErrBadHandle);
    const Asm::Label ffi_denied = fail_as(kErrFfiDenied);
    const Asm::Label check_buf_fail = fail_as(kErrBufferBounds);
    const auto check_buf = [&](Reg p, Reg n, bool writable) {
        a.mov(rdi, p);
        a.mov(rsi, n);
        a.imm(rdx, writable ? 1 : 0);
        a.call(bounds);
        false_j(check_buf_fail);
    };

    // ---- entry: ecx = op id, rdx = &KernelCtx -----------------------------------------------------------------------
    const Asm::Label op_in_range = a.label();
    a.lea(rax, M{rcx, -int32_t(kOpFfiOpen)});
    a.mov32(rax, rax);
    cmp_j(rax, int32_t(kOpGpuUnload - kOpFfiOpen), CC::BE, op_in_range);
    a.lea(rax, M{rcx, -int32_t(kOpGpuInfo)});
    a.mov32(rax, rax);
    cmp_j(rax, int32_t(kOpGpuDispatchPtx - kOpGpuInfo), CC::A, next_disp);
    a.alu(Alu::Add, rax, 16);
    a.bind(op_in_range);
    for (Reg r : kSaved) a.push(r);
    a.alu(Alu::Sub, rsp, kFrame);
    a.lea(rbx, Sym::Data, kCtxAt);
    a.mov32(rbp, rax);

    // 1. Validate KernelCtx & shadow region bounds
    const Asm::Label bad_context = fail_as(kErrBadContext);
    a.alu(Alu::Cmp, rdx, rbx);
    a.jcc(CC::NE, bad_context);
    a.lea(rax, st(0));
    a.alu(Alu::Cmp, rax, M{rbx, kCapCtxAt});
    a.jcc(CC::NE, bad_context);
    a.load32(rax, M{rbx, kCountAt});
    a.alu(Alu::Cmp, rax, st(offsetof(CapRuntimeState, region_count)));
    a.jcc(CC::NE, bad_context);
    {
        a.imm(rcx, 0);
        const Asm::Label loop = a.here();
        a.load(rax, M{rbx, kBoundsAt, rcx, 8});
        a.alu(Alu::Cmp, rax, st(offsetof(CapRuntimeState, shadow), rcx));
        a.jcc(CC::NE, bad_context);
        a.inc(rcx);
        cmp_j(rcx, int32_t(3 * abi::kKernelCtxMaxRegions), CC::B, loop);
    }

    // 2. Permission check (ExeConstV048::allowed_ops)
    a.lea(r11, Sym::Ro, cfg.ro_v048);
    a.bt(at(r11, offsetof(ExeConstV048, allowed_ops)), rbp);
    a.jcc(CC::AE, fail_as(kErrPermissionDenied));

    // 3. Operation quota
    a.lea(r11, Sym::Ro, cfg.ro_const);
    a.load(rax, st(offsetof(CapRuntimeState, io_ops)));
    a.alu(Alu::Cmp, rax, at(r11, offsetof(ExeConst, max_io_ops)));
    a.jcc(CC::AE, fail_as(kErrQuotaExceeded));
    a.inc(rax);
    a.store(st(offsetof(CapRuntimeState, io_ops)), rax);
    if (win) {
        // v0.5.0 (P-3): preserve TEB LastErrorValue across FFI calls so GetLastError() / cap.last_error() stay intact
        const Asm::Label skip_clr = a.label();
        cmp_j(rbp, int32_t(kOpFfiCallU64 - kOpFfiOpen), CC::E, skip_clr);
        cmp_j(rbp, int32_t(kOpFfiCallEx - kOpFfiOpen), CC::E, skip_clr);
        cmp_j(rbp, int32_t(kOpFfiCallPtr - kOpFfiOpen), CC::E, skip_clr);
        a.clear_teb_last_error();
        a.bind(skip_clr);
    }

    // Snapshot all 6 capability arguments into V048State::args[0..5]
    for (size_t k = 0; k < 6; ++k) {
        a.load(rax, M{rbx, abi::cap_arg_offset(k)});
        a.store(fs(offsetof(S, args) + 8 * k), rax);
    }

    std::array<Asm::Label, 22> op{};
    for (uint32_t k = kOpFfiOpen; k <= kOpGpuUnload; ++k) {
        const uint32_t bit = k - kOpFfiOpen;
        op[bit] = a.label();
        if (has(k)) cmp_j(rbp, int32_t(bit), CC::E, op[bit]);
    }
    for (uint32_t k = kOpGpuInfo; k <= kOpGpuDispatchPtx; ++k) {
        const uint32_t bit = 16u + (k - kOpGpuInfo);
        op[bit] = a.label();
        if (has(k)) cmp_j(rbp, int32_t(bit), CC::E, op[bit]);
    }
    a.jmp(fail_as(kErrPermissionDenied));

    if (!win) {
        // Static zero-libc Linux ELF has no dynamic linker for dlopen/dlsym; region_ptr, callback_addr, call_ptr, self_exe_path work natively.
        for (uint32_t k : {kOpFfiOpen, kOpFfiSym, kOpFfiCallU64, kOpFfiClose, kOpFfiCallEx}) {
            if (has(k)) {
                a.bind(op[k - kOpFfiOpen]);
                a.jmp(ffi_denied);
            }
        }
        // ===================================================================== Linux cap.ffi_region_ptr (108)
        if (has(kOpFfiRegionPtr)) {
            a.bind(op[5]);
            const Asm::Label len_ok = a.label();
            a.load(r12, fs(offsetof(S, args) + 0));
            a.load(r13, fs(offsetof(S, args) + 8));
            a.load(r14, fs(offsetof(S, args) + 16));
            a.mov(r15, r13);
            a.alu(Alu::Add, r15, r14);
            a.jcc(CC::B, check_buf_fail);
            a.test(r15, r15);
            a.jcc(CC::NE, len_ok);
            a.imm(r15, 1);
            a.bind(len_ok);
            check_buf(r12, r15, true);
            a.mov(rax, r12);
            a.alu(Alu::Add, rax, r13);
            a.jcc(CC::B, check_buf_fail);
            a.jmp(leave);
        }
        // ===================================================================== Linux cap.ffi_call_ptr (110)
        // SysV C ABI call: (fn_ptr, Args:region<u64, N>, argc, fp_mask) -> u64 (or f64 bits if fp_mask bit 63 set)
        if (has(kOpFfiCallPtr)) {
            a.bind(op[7]);
            const Asm::Label loop = a.label(), loop_done = a.label(), is_fp = a.label(),
                             gp_stk = a.label(), fp_stk = a.label(), next_arg = a.label(), ret_int = a.label();
            a.load(r14, fs(offsetof(S, args) + 0));
            zero_j(r14, invalid);
            a.load(r12, fs(offsetof(S, args) + 8));   // Args ptr
            a.load(r13, fs(offsetof(S, args) + 16));  // argc
            a.load(r15, fs(offsetof(S, args) + 24));  // fp_mask
            cmp_j(r13, int32_t(kFfiMaxArgs), CC::A, invalid);
            a.mov(rsi, r13);
            a.shl(rsi, 3);
            check_buf(r12, rsi, false);
            // Zero [rsp+0..159]: [0..47]=stack args, [48..95]=gp[0..5], [96..159]=fp[0..7]
            a.imm(rax, 0);
            for (int off = 0; off < 160; off += 8) a.store(M{rsp, off}, rax);
            a.imm(rcx, 0);  // i
            a.imm(r8, 0);   // gp_cnt
            a.imm(r9, 0);   // fp_cnt
            a.imm(r10, 0);  // stk_cnt
            a.bind(loop);
            a.alu(Alu::Cmp, rcx, r13);
            a.jcc(CC::AE, loop_done);
            a.load(rax, M{r12, 0, rcx, 8});
            a.bt(fs(offsetof(S, args) + 24), rcx);
            a.jcc(CC::B, is_fp);
            cmp_j(r8, 6, CC::AE, gp_stk);
            a.store(M{rsp, 48, r8, 8}, rax);
            a.inc(r8);
            a.jmp(next_arg);
            a.bind(gp_stk);
            cmp_j(r10, 6, CC::AE, next_arg);
            a.store(M{rsp, 0, r10, 8}, rax);
            a.inc(r10);
            a.jmp(next_arg);
            a.bind(is_fp);
            cmp_j(r9, 8, CC::AE, fp_stk);
            a.store(M{rsp, 96, r9, 8}, rax);
            a.inc(r9);
            a.jmp(next_arg);
            a.bind(fp_stk);
            cmp_j(r10, 6, CC::AE, next_arg);
            a.store(M{rsp, 0, r10, 8}, rax);
            a.inc(r10);
            a.bind(next_arg);
            a.inc(rcx);
            a.jmp(loop);
            a.bind(loop_done);
            // Load xmm0..xmm7 and SysV GP regs (rdi, rsi, rdx, rcx, r8, r9), al = fp_cnt
            for (int x = 0; x < 8; ++x) {
                a.load(rax, M{rsp, 96 + 8 * x});
                a.movq_xmm_gpr(x, rax);
            }
            a.mov(rax, r9);
            a.load(rdi, M{rsp, 48});
            a.load(rsi, M{rsp, 56});
            a.load(rdx, M{rsp, 64});
            a.load(rcx, M{rsp, 72});
            a.load(r8, M{rsp, 80});
            a.load(r9, M{rsp, 88});
            a.call_reg(r14);
            a.test(r15, r15);
            a.jcc(CC::NS, ret_int);
            a.movq_gpr_xmm(rax, 0);
            a.bind(ret_int);
            a.jmp(leave);
        }
        // ===================================================================== Linux cap.ffi_callback_addr (109)
        if (has(kOpFfiCallbackAddr)) {
            a.bind(op[6]);
            const Asm::Label m1 = a.label(), m2 = a.label(), m3 = a.label(), user_cb = a.label(),
                             cb0 = a.label(), cb1 = a.label(), cb2 = a.label(), cb3 = a.label(), cb3_z = a.label(),
                             tramp_common = a.label(), tramp_null = a.label();
            std::array<Asm::Label, kFfiUserCbMax> tramps{}, pick{};
            for (uint32_t k = 0; k < kFfiUserCbMax; ++k) {
                tramps[k] = a.label();
                pick[k] = a.label();
            }
            a.load(rax, fs(offsetof(S, args) + 0));
            cmp_j(rax, int32_t(kFfiCallbackModes), CC::AE, user_cb);
            cmp_j(rax, 1, CC::E, m1);
            cmp_j(rax, 2, CC::E, m2);
            cmp_j(rax, 3, CC::E, m3);
            a.lea(rax, cb0); a.jmp(leave);
            a.bind(m1); a.lea(rax, cb1); a.jmp(leave);
            a.bind(m2); a.lea(rax, cb2); a.jmp(leave);
            a.bind(m3); a.lea(rax, cb3); a.jmp(leave);

            a.bind(user_cb);
            a.alu(Alu::Sub, rax, int32_t(kFfiCallbackModes));
            cmp_j(rax, int32_t(kFfiUserCbMax), CC::AE, invalid);
            a.mov(r12, rax);
            a.lea(r11, Sym::Ro, cfg.ro_v048);
            a.load(rcx, at(r11, offsetof(ExeConstV048, reserved)));
            a.mov(rdx, rcx);
            a.shr(rdx, 32);
            a.alu(Alu::Cmp, r12, rdx);
            a.jcc(CC::AE, invalid);
            a.mov32(rcx, rcx);
            a.alu(Alu::Add, r11, rcx);
            a.load(rcx, M{r11, 0, r12, 8});
            zero_j(rcx, invalid);
            if (body_label != kNoLabel) a.lea(rdx, body_label);
            else a.lea(rdx, Sym::Entry, 0);
            a.alu(Alu::Add, rdx, rcx);
            a.store(fs(offsetof(S, cb_targets), r12, 8), rdx);
            for (uint32_t k = 0; k < kFfiUserCbMax; ++k) cmp_j(r12, int32_t(k), CC::E, pick[k]);
            a.jmp(invalid);
            for (uint32_t k = 0; k < kFfiUserCbMax; ++k) {
                a.bind(pick[k]);
                a.lea(rax, tramps[k]);
                a.jmp(leave);
            }
            // SysV built-in cb0..cb3 (rdi, rsi)
            a.bind(cb0);
            a.load(r8, M{rdi, 0});
            a.load(r9, M{rsi, 0});
            a.imm(rax, 0);
            a.imm(rcx, 0);
            a.alu(Alu::Cmp, r8, r9);
            a.setcc(CC::L, rcx);
            a.alu(Alu::Cmp, r9, r8);
            a.setcc(CC::L, rax);
            a.alu(Alu::Sub, rax, rcx);
            a.ret();
            a.bind(cb1);
            a.mov(r10, rdi);
            a.mov(rdi, rsi);
            a.mov(rsi, r10);
            a.jmp(cb0);
            a.bind(cb2);
            a.mov(rax, rdi);
            a.alu(Alu::Add, rax, rsi);
            a.ret();
            a.bind(cb3);
            a.test(rdi, rdi);
            a.jcc(CC::E, cb3_z);
            a.load(rax, M{rdi, 0});
            a.alu(Alu::Add, rax, rsi);
            a.store(M{rdi, 0}, rax);
            a.ret();
            a.bind(cb3_z);
            a.imm(rax, 0);
            a.ret();
            // SysV -> jot @fn (rcx, rdx, r8, r9; r10 = &KernelCtx) trampolines 0..15
            for (uint32_t k = 0; k < kFfiUserCbMax; ++k) {
                a.bind(tramps[k]);
                a.imm(rax, int64_t(k));
                a.jmp(tramp_common);
            }
            a.bind(tramp_common);
            // v0.5.1 (F-5): SysV C ABI -> jot @fn (0..12 args for BOTH Stage 0 kFnArgGpr & jotbuild stack ABI + reentrant local.buf stack window)
            a.push(rbx); a.push(rsi); a.push(rdi); a.push(r12); a.push(r13); a.push(r14); a.push(r15);
            a.alu(Alu::Sub, rsp, 96);
            a.store(M{rsp, 0}, r8);   // arg4
            a.store(M{rsp, 8}, r9);   // arg5
            for (int i = 0; i < 6; ++i) {
                a.load(r11, M{rsp, 160 + 8 * i});
                a.store(M{rsp, 16 + 8 * i}, r11);
            }
            a.mov(r9, rcx);
            a.mov(r8, rdx);
            a.mov(rdx, rsi);
            a.mov(rcx, rdi);
            a.lea(r10, Sym::Data, kCtxAt);
            a.load(rax, M{r10, int32_t(L.v048_at + offsetof(S, cb_targets)), rax, 8});
            zero_j(rax, tramp_null);
            a.load(r11, M{r10, int32_t(kStateAt + offsetof(CapRuntimeState, stack_hi))});
            a.store(M{rsp, 64}, r11);
            a.load(r11, M{r10, int32_t(kStateAt + offsetof(CapRuntimeState, stack_min))});
            a.store(M{rsp, 72}, r11);
            a.mov(r11, rsp);
            a.store(M{r10, int32_t(kStateAt + offsetof(CapRuntimeState, stack_hi))}, r11);
            a.alu(Alu::Sub, r11, 65536);
            a.store(M{r10, int32_t(kStateAt + offsetof(CapRuntimeState, stack_min))}, r11);
            a.load(r11, M{rsp, 0});
            a.load(rsi, M{rsp, 8});
            a.load(rdi, M{rsp, 16});
            a.load(rbx, M{rsp, 24});
            a.load(r12, M{rsp, 32});
            a.load(r13, M{rsp, 40});
            a.load(r14, M{rsp, 48});
            a.load(r15, M{rsp, 56});
            a.call_reg(rax);
            a.lea(r10, Sym::Data, kCtxAt);
            a.load(r11, M{rsp, 64});
            a.store(M{r10, int32_t(kStateAt + offsetof(CapRuntimeState, stack_hi))}, r11);
            a.load(r11, M{rsp, 72});
            a.store(M{r10, int32_t(kStateAt + offsetof(CapRuntimeState, stack_min))}, r11);
            a.alu(Alu::Add, rsp, 96);
            a.pop(r15); a.pop(r14); a.pop(r13); a.pop(r12); a.pop(rdi); a.pop(rsi); a.pop(rbx);
            a.ret();
            a.bind(tramp_null);
            a.imm(rax, 0);
            a.alu(Alu::Add, rsp, 96);
            a.pop(r15); a.pop(r14); a.pop(r13); a.pop(r12); a.pop(rdi); a.pop(rsi); a.pop(rbx);
            a.ret();
        }
        // ===================================================================== Linux cap.self_exe_path (111)
        if (has(kOpSelfExePath)) {
            a.bind(op[8]);
            const Asm::Label proc_exe = a.label(), cp_loop = a.label(), cp_done = a.label();
            a.load(r12, fs(offsetof(S, args) + 0));   // Out
            a.load(r13, fs(offsetof(S, args) + 8));   // cap
            check_buf(r12, r13, true);
            a.lea(rdi, proc_exe);
            a.lea(rsi, fs(offsetof(S, path)));
            a.imm(rdx, 4095);
            sys(89);  // readlink
            cmp_j(rax, 1, CC::L, fail_as(kErrIoError));
            a.mov(r14, rax);  // full len
            a.mov(r15, r14);
            a.alu(Alu::Cmp, r15, r13);
            a.cmov(CC::A, r15, r13);  // take = min(full, cap)
            a.imm(rcx, 0);
            a.bind(cp_loop);
            a.alu(Alu::Cmp, rcx, r15);
            a.jcc(CC::AE, cp_done);
            a.load8(rax, fs(offsetof(S, path), rcx, 1));
            a.store8(M{r12, 0, rcx, 1}, rax);
            a.inc(rcx);
            a.jmp(cp_loop);
            a.bind(cp_done);
            a.mov(rax, r14);
            a.jmp(leave);
            a.bind(proc_exe);
            a.bytes(std::string_view("/proc/self/exe\0", 15));
        }
    } else {

        // ===================================================================== cap.ffi_open (103)
        // args: (Path, path_len) -> lib_handle
        if (has(kOpFfiOpen)) {
            a.bind(op[0]);
            a.load(r12, fs(offsetof(S, args) + 0));
            a.load(r13, fs(offsetof(S, args) + 8));
            zero_j(r13, invalid);
            cmp_j(r13, int32_t(kProcPathMax), CC::A, invalid);
            check_buf(r12, r13, false);
            // Copy path, reject embedded NUL
            {
                const Asm::Label cloop = a.label(), cdone = a.label();
                a.imm(rcx, 0);
                a.bind(cloop);
                a.alu(Alu::Cmp, rcx, r13);
                a.jcc(CC::AE, cdone);
                a.load8(rax, M{r12, 0, rcx, 1});
                zero_j(rax, invalid);
                a.store8(fs(offsetof(S, path), rcx, 1), rax);
                a.inc(rcx);
                a.jmp(cloop);
                a.bind(cdone);
                a.imm(rax, 0);
                a.store8(fs(offsetof(S, path), rcx, 1), rax);
            }
            // v0.5.1 (F-2 / C-2): UTF-8 -> UTF-16LE LoadLibraryW (fallback LoadLibraryA) + handle deduplication
            const Asm::Label use_la = a.label(), got_hmod = a.label(), s_k32 = a.label(), s_mb = a.label(), s_llw = a.label(),
                             s_fl = a.label(), scan_loop = a.label(), scan_free = a.label(), scan_next = a.label(),
                             scan_done = a.label(), dedup_hit = a.label(), skip_dup_fl = a.label();
            a.lea(rcx, s_k32);
            a.call_iat(kLoadLibraryA);
            zero_j(rax, use_la);
            a.mov(r14, rax);  // hKernel32
            a.mov(rcx, r14);
            a.lea(rdx, s_mb);
            a.call_iat(kGetProcAddress);
            zero_j(rax, use_la);
            a.mov(r15, rax);  // pMultiByteToWideChar
            a.mov(rcx, r14);
            a.lea(rdx, s_llw);
            a.call_iat(kGetProcAddress);
            zero_j(rax, use_la);
            a.mov(r12, rax);  // pLoadLibraryW
            a.imm(rcx, 65001);
            a.imm(rdx, 0);
            a.lea(r8, fs(offsetof(S, path)));
            a.imm(r9, uint64_t(int64_t(-1)));
            a.lea(rax, fs(offsetof(S, wpath)));
            a.store(M{rsp, 32}, rax);
            a.store_imm(M{rsp, 40}, 4096);
            a.call_reg(r15);
            false_j(use_la);
            a.lea(rcx, fs(offsetof(S, wpath)));
            a.call_reg(r12);
            a.jmp(got_hmod);
            a.bind(s_k32); a.bytes(std::string_view("kernel32.dll\0", 13));
            a.bind(s_mb);  a.bytes(std::string_view("MultiByteToWideChar\0", 20));
            a.bind(s_llw); a.bytes(std::string_view("LoadLibraryW\0", 13));
            a.bind(s_fl);  a.bytes(std::string_view("FreeLibrary\0", 12));
            a.bind(use_la);
            a.lea(rcx, fs(offsetof(S, path)));
            a.call_iat(kLoadLibraryA);
            a.bind(got_hmod);
            zero_j(rax, ffi_denied);
            a.mov(r13, rax);  // loaded HMODULE

            // Scan V048Lib for existing handle with same HMODULE (dedup) and remember first free slot
            a.imm(r14, 0);  // first_free &V048Lib
            a.imm(r15, 0);  // first_free idx
            a.imm(rcx, 0);
            a.lea(rsi, fs(offsetof(S, libs)));
            a.bind(scan_loop);
            a.load(rax, at(rsi, offsetof(Lib, live)));
            zero_j(rax, scan_free);
            a.alu(Alu::Cmp, r13, at(rsi, offsetof(Lib, hmod)));
            a.jcc(CC::E, dedup_hit);
            a.jmp(scan_next);
            a.bind(scan_free);
            a.test(r14, r14);
            a.jcc(CC::NE, scan_next);
            a.mov(r14, rsi);
            a.mov(r15, rcx);
            a.bind(scan_next);
            a.alu(Alu::Add, rsi, int32_t(sizeof(Lib)));
            a.inc(rcx);
            cmp_j(rcx, int32_t(kV048LibSlots), CC::B, scan_loop);
            a.jmp(scan_done);

            a.bind(dedup_hit);
            // Release extra module reference via FreeLibrary and return existing handle
            a.mov(r14, rsi);
            a.mov(r15, rcx);
            a.load(rax, fs(offsetof(S, free_lib_fn)));
            a.test(rax, rax);
            a.jcc(CC::NE, skip_dup_fl);
            a.lea(rcx, s_k32);
            a.call_iat(kLoadLibraryA);
            zero_j(rax, skip_dup_fl);
            a.mov(rcx, rax);
            a.lea(rdx, s_fl);
            a.call_iat(kGetProcAddress);
            a.store(fs(offsetof(S, free_lib_fn)), rax);
            a.bind(skip_dup_fl);
            a.load(rax, fs(offsetof(S, free_lib_fn)));
            const Asm::Label dup_ret = a.label();
            zero_j(rax, dup_ret);
            a.mov(rcx, r13);
            a.call_reg(rax);
            a.bind(dup_ret);
            a.load(rax, at(r14, offsetof(Lib, closes)));
            a.inc(rax);
            a.shl(rax, kCapHandleGenShift);
            a.inc(r15);
            a.alu(Alu::Or, rax, r15);
            a.jmp(leave);

            a.bind(scan_done);
            zero_j(r14, fail_as(kErrQuotaExceeded));
            a.store_imm(at(r14, offsetof(Lib, live)), 1);
            a.store(at(r14, offsetof(Lib, hmod)), r13);
            a.load(rax, at(r14, offsetof(Lib, closes)));
            a.inc(rax);
            a.shl(rax, kCapHandleGenShift);
            a.inc(r15);
            a.alu(Alu::Or, rax, r15);
            a.jmp(leave);
        }

        // ===================================================================== cap.ffi_sym (104)
        // args: (lib_handle, Sym, sym_len) -> sym_handle
        if (has(kOpFfiSym)) {
            a.bind(op[1]);
            a.load(r12, fs(offsetof(S, args) + 8));   // Sym ptr
            a.load(r13, fs(offsetof(S, args) + 16));  // sym_len
            zero_j(r13, invalid);
            cmp_j(r13, int32_t(kFfiSymNameMax), CC::A, invalid);
            check_buf(r12, r13, false);
            a.load(rdi, fs(offsetof(S, args) + 0));
            a.call(find_lib);
            zero_j(rax, bad_handle);
            a.mov(r14, rax);  // &V048Lib
            // Copy symbol name, reject embedded NUL
            {
                const Asm::Label cloop = a.label(), cdone = a.label();
                a.imm(rcx, 0);
                a.bind(cloop);
                a.alu(Alu::Cmp, rcx, r13);
                a.jcc(CC::AE, cdone);
                a.load8(rax, M{r12, 0, rcx, 1});
                zero_j(rax, invalid);
                a.store8(fs(offsetof(S, sym), rcx, 1), rax);
                a.inc(rcx);
                a.jmp(cloop);
                a.bind(cdone);
                a.imm(rax, 0);
                a.store8(fs(offsetof(S, sym), rcx, 1), rax);
            }
            // Resolve symbol first, then deduplicate existing live (lib_slot, lib_gen, fn) or claim first free slot (P-3)
            a.load(rcx, at(r14, offsetof(Lib, hmod)));
            a.lea(rdx, fs(offsetof(S, sym)));
            a.call_iat(kGetProcAddress);
            zero_j(rax, ffi_denied);
            a.mov(r13, rax);  // fn ptr
            a.load(r8, fs(offsetof(S, args) + 0));
            a.alu(Alu::And, r8, 0xFFFF);  // lib_slot
            a.load(r9, at(r14, offsetof(Lib, closes)));
            a.inc(r9);                    // lib_gen

            const Asm::Label scan_loop = a.label(), scan_free = a.label(), scan_next = a.label(),
                             scan_done = a.label(), dedup_hit = a.label();
            a.imm(r12, 0);  // first_free &V048Sym (0 = none)
            a.imm(r15, 0);  // first_free idx
            a.imm(rcx, 0);
            a.lea(rsi, fs(offsetof(S, syms)));
            a.bind(scan_loop);
            a.load(rax, at(rsi, offsetof(SymE, live)));
            zero_j(rax, scan_free);
            a.alu(Alu::Cmp, r8, at(rsi, offsetof(SymE, lib_slot)));
            a.jcc(CC::NE, scan_next);
            a.alu(Alu::Cmp, r9, at(rsi, offsetof(SymE, lib_gen)));
            a.jcc(CC::NE, scan_next);
            a.alu(Alu::Cmp, r13, at(rsi, offsetof(SymE, fn)));
            a.jcc(CC::E, dedup_hit);
            a.jmp(scan_next);
            a.bind(scan_free);
            a.test(r12, r12);
            a.jcc(CC::NE, scan_next);
            a.mov(r12, rsi);
            a.mov(r15, rcx);
            a.bind(scan_next);
            a.alu(Alu::Add, rsi, int32_t(sizeof(SymE)));
            a.inc(rcx);
            cmp_j(rcx, int32_t(kV048SymSlots), CC::B, scan_loop);
            a.jmp(scan_done);

            a.bind(dedup_hit);
            a.load(rax, at(rsi, offsetof(SymE, closes)));
            a.inc(rax);
            a.shl(rax, kCapHandleGenShift);
            a.inc(rcx);
            a.alu(Alu::Or, rax, rcx);
            a.jmp(leave);

            a.bind(scan_done);
            zero_j(r12, fail_as(kErrQuotaExceeded));
            a.store_imm(at(r12, offsetof(SymE, live)), 1);
            a.store(at(r12, offsetof(SymE, fn)), r13);
            a.store(at(r12, offsetof(SymE, lib_slot)), r8);
            a.store(at(r12, offsetof(SymE, lib_gen)), r9);
            a.load(rax, at(r12, offsetof(SymE, closes)));
            a.inc(rax);
            a.shl(rax, kCapHandleGenShift);
            a.inc(r15);
            a.alu(Alu::Or, rax, r15);
            a.jmp(leave);
        }

        // ===================================================================== cap.ffi_call_u64 (105)
        // args: (sym_handle, a0, a1, a2, a3) -> u64
        if (has(kOpFfiCallU64)) {
            a.bind(op[2]);
            a.load(rdi, fs(offsetof(S, args) + 0));
            a.call(find_sym);
            zero_j(rax, bad_handle);
            a.mov(r14, rax);  // &V048Sym
            // Verify parent lib is still live with matching generation
            a.load(rcx, at(r14, offsetof(SymE, lib_slot)));
            a.lea(rdx, M{rcx, -1});
            cmp_j(rdx, int32_t(kV048LibSlots), CC::AE, bad_handle);
            a.shl(rdx, 5);  // sizeof(V048Lib) == 32
            a.lea(rsi, fs(offsetof(S, libs)));
            a.alu(Alu::Add, rsi, rdx);
            a.load(rcx, at(rsi, offsetof(Lib, live)));
            zero_j(rcx, bad_handle);
            a.load(rcx, at(rsi, offsetof(Lib, closes)));
            a.inc(rcx);
            a.alu(Alu::Cmp, rcx, at(r14, offsetof(SymE, lib_gen)));
            a.jcc(CC::NE, bad_handle);
            // Call fn(a0, a1, a2, a3) under Win64 C ABI (rsp is 16B-aligned with 168 B frame >= 32 B shadow)
            // Zero stack slots 4..7 so any callee expecting >4 args never reads uninitialized stack garbage.
            a.imm(rax, 0);
            for (int off = 32; off < 64; off += 8) a.store(M{rsp, off}, rax);
            a.load(rcx, fs(offsetof(S, args) + 8));
            a.load(rdx, fs(offsetof(S, args) + 16));
            a.load(r8, fs(offsetof(S, args) + 24));
            a.load(r9, fs(offsetof(S, args) + 32));
            a.call_mem(at(r14, offsetof(SymE, fn)));
            a.load_teb_last_error(rcx);
            a.jmp(out);
        }

        // ===================================================================== cap.ffi_close (106)
        // args: (lib_handle) -> 0
        if (has(kOpFfiClose)) {
            a.bind(op[3]);
            const Asm::Label have_fl = a.label(), skip_fl = a.label(), inv_loop = a.label(), inv_next = a.label(),
                             dll_k = a.label(), fn_fl = a.label();
            a.load(rdi, fs(offsetof(S, args) + 0));
            a.call(find_lib);
            zero_j(rax, bad_handle);
            a.mov(r14, rax);  // &V048Lib
            a.load(r12, fs(offsetof(S, args) + 0));
            a.alu(Alu::And, r12, 0xFFFF);  // lslot (1..16)
            a.load(r13, at(r14, offsetof(Lib, closes)));
            a.inc(r13);                    // closing_gen
            // Invalidate all V048Sym referencing (r12, r13)
            a.imm(rcx, 0);
            a.lea(rsi, fs(offsetof(S, syms)));
            a.bind(inv_loop);
            a.load(rax, at(rsi, offsetof(SymE, live)));
            zero_j(rax, inv_next);
            a.alu(Alu::Cmp, r12, at(rsi, offsetof(SymE, lib_slot)));
            a.jcc(CC::NE, inv_next);
            a.alu(Alu::Cmp, r13, at(rsi, offsetof(SymE, lib_gen)));
            a.jcc(CC::NE, inv_next);
            a.store_imm(at(rsi, offsetof(SymE, live)), 0);
            a.store_imm(at(rsi, offsetof(SymE, fn)), 0);
            a.load(rax, at(rsi, offsetof(SymE, closes)));
            a.inc(rax);
            a.store(at(rsi, offsetof(SymE, closes)), rax);
            a.bind(inv_next);
            a.alu(Alu::Add, rsi, int32_t(sizeof(SymE)));
            a.inc(rcx);
            cmp_j(rcx, int32_t(kV048SymSlots), CC::B, inv_loop);

            // Lazily resolve kernel32!FreeLibrary
            a.load(rax, fs(offsetof(S, free_lib_fn)));
            a.test(rax, rax);
            a.jcc(CC::NE, have_fl);
            a.lea(rcx, dll_k);
            a.call_iat(kLoadLibraryA);
            zero_j(rax, skip_fl);
            a.mov(rcx, rax);
            a.lea(rdx, fn_fl);
            a.call_iat(kGetProcAddress);
            zero_j(rax, skip_fl);
            a.store(fs(offsetof(S, free_lib_fn)), rax);
            a.bind(have_fl);
            a.load(rcx, at(r14, offsetof(Lib, hmod)));
            a.call_mem(fs(offsetof(S, free_lib_fn)));
            a.bind(skip_fl);
            a.store_imm(at(r14, offsetof(Lib, hmod)), 0);
            a.store_imm(at(r14, offsetof(Lib, live)), 0);
            a.load(rax, at(r14, offsetof(Lib, closes)));
            a.inc(rax);
            a.store(at(r14, offsetof(Lib, closes)), rax);
            a.jmp(done);
            a.bind(dll_k);
            a.bytes(std::string_view("kernel32.dll\0", 13));
            a.bind(fn_fl);
            a.bytes(std::string_view("FreeLibrary\0", 12));
        }

        // ===================================================================== cap.ffi_call_ex (107) & cap.ffi_call_ptr (110)
        // args: (sym_or_ptr, Args:region<u64, N>, argc, fp_mask) -> u64 (or f64 bits if fp_mask bit 63 set)
        if (has(kOpFfiCallEx) || has(kOpFfiCallPtr)) {
            const Asm::Label do_call_ex = a.label();
            if (has(kOpFfiCallEx)) {
                a.bind(op[4]);
                a.load(rdi, fs(offsetof(S, args) + 0));
                a.call(find_sym);
                zero_j(rax, bad_handle);
                a.mov(r14, rax);
                a.load(rcx, at(r14, offsetof(SymE, lib_slot)));
                a.lea(rdx, M{rcx, -1});
                cmp_j(rdx, int32_t(kV048LibSlots), CC::AE, bad_handle);
                a.shl(rdx, 5);
                a.lea(rsi, fs(offsetof(S, libs)));
                a.alu(Alu::Add, rsi, rdx);
                a.load(rcx, at(rsi, offsetof(Lib, live)));
                zero_j(rcx, bad_handle);
                a.load(rcx, at(rsi, offsetof(Lib, closes)));
                a.inc(rcx);
                a.alu(Alu::Cmp, rcx, at(r14, offsetof(SymE, lib_gen)));
                a.jcc(CC::NE, bad_handle);
                a.load(r14, at(r14, offsetof(SymE, fn)));
                a.jmp(do_call_ex);
            }
            if (has(kOpFfiCallPtr)) {
                a.bind(op[7]);
                a.load(r14, fs(offsetof(S, args) + 0));
                zero_j(r14, invalid);
            }
            a.bind(do_call_ex);
            const Asm::Label cp_loop = a.label(), cp_done = a.label(),
                             l0 = a.label(), l1 = a.label(), l2 = a.label(), l3 = a.label(),
                             reg_done = a.label(), ret_int = a.label();
            a.load(r12, fs(offsetof(S, args) + 8));   // Args ptr
            a.load(r13, fs(offsetof(S, args) + 16));  // argc
            a.load(r15, fs(offsetof(S, args) + 24));  // fp_mask
            cmp_j(r13, int32_t(kFfiMaxArgs), CC::A, invalid);
            a.mov(rsi, r13);
            a.shl(rsi, 3);
            check_buf(r12, rsi, false);
            // Zero stack arg slots [rsp+32..rsp+88] (args 4..11)
            a.imm(rax, 0);
            for (int off = 32; off < 96; off += 8) a.store(M{rsp, off}, rax);
            // Copy stack args 4..argc-1 to [rsp+32 + 8*(i-4)]
            a.imm(rcx, 4);
            a.lea(rdi, M{rsp, 32});
            a.bind(cp_loop);
            a.alu(Alu::Cmp, rcx, r13);
            a.jcc(CC::AE, cp_done);
            a.load(rax, M{r12, 0, rcx, 8});
            a.store(M{rdi, 0}, rax);
            a.alu(Alu::Add, rdi, 8);
            a.inc(rcx);
            a.jmp(cp_loop);
            a.bind(cp_done);
            // Load register args 0..3 into BOTH GP (rcx, rdx, r8, r9) and XMM (xmm0..xmm3) for Win64 mixed int/f64 ABI
            a.imm(rcx, 0); a.imm(rdx, 0); a.imm(r8, 0); a.imm(r9, 0);
            cmp_j(r13, 1, CC::B, reg_done);
            a.bind(l0);
            a.load(rcx, M{r12, 0});
            cmp_j(r13, 2, CC::B, reg_done);
            a.bind(l1);
            a.load(rdx, M{r12, 8});
            cmp_j(r13, 3, CC::B, reg_done);
            a.bind(l2);
            a.load(r8, M{r12, 16});
            cmp_j(r13, 4, CC::B, reg_done);
            a.bind(l3);
            a.load(r9, M{r12, 24});
            a.bind(reg_done);
            a.movq_xmm_gpr(0, rcx);
            a.movq_xmm_gpr(1, rdx);
            a.movq_xmm_gpr(2, r8);
            a.movq_xmm_gpr(3, r9);
            a.call_reg(r14);
            a.test(r15, r15);
            a.jcc(CC::NS, ret_int);
            a.movq_gpr_xmm(rax, 0);
            a.bind(ret_int);
            a.load_teb_last_error(rcx);
            a.jmp(out);
        }

        // ===================================================================== cap.ffi_region_ptr (108)
        // args: (Buf:region_mut, byte_off, byte_len) -> checked host ptr u64
        if (has(kOpFfiRegionPtr)) {
            a.bind(op[5]);
            const Asm::Label len_ok = a.label();
            const Asm::Label bfail = fail_as(kErrBufferBounds);
            a.load(r12, fs(offsetof(S, args) + 0));
            a.load(r13, fs(offsetof(S, args) + 8));
            a.load(r14, fs(offsetof(S, args) + 16));
            a.mov(r15, r13);
            a.alu(Alu::Add, r15, r14);
            a.jcc(CC::B, bfail);
            a.test(r15, r15);
            a.jcc(CC::NE, len_ok);
            a.imm(r15, 1);
            a.bind(len_ok);
            check_buf(r12, r15, true);
            a.mov(rax, r12);
            a.alu(Alu::Add, rax, r13);
            a.jcc(CC::B, bfail);
            a.jmp(leave);
        }

        // ===================================================================== cap.ffi_callback_addr (109)
        // args: (mode: 0..3 built-in, or 4..19 user @fn) -> certified Win64 C ABI trampoline fn ptr
        if (has(kOpFfiCallbackAddr)) {
            a.bind(op[6]);
            const Asm::Label m1 = a.label(), m2 = a.label(), m3 = a.label(), user_cb = a.label(),
                             cb0 = a.label(), cb1 = a.label(), cb2 = a.label(), cb3 = a.label(), cb3_z = a.label(),
                             tramp_common = a.label(), tramp_null = a.label();
            std::array<Asm::Label, kFfiUserCbMax> tramps{}, pick{};
            for (uint32_t k = 0; k < kFfiUserCbMax; ++k) {
                tramps[k] = a.label();
                pick[k] = a.label();
            }
            a.load(rax, fs(offsetof(S, args) + 0));
            cmp_j(rax, int32_t(kFfiCallbackModes), CC::AE, user_cb);
            cmp_j(rax, 1, CC::E, m1);
            cmp_j(rax, 2, CC::E, m2);
            cmp_j(rax, 3, CC::E, m3);
            a.lea(rax, cb0); a.jmp(leave);
            a.bind(m1); a.lea(rax, cb1); a.jmp(leave);
            a.bind(m2); a.lea(rax, cb2); a.jmp(leave);
            a.bind(m3); a.lea(rax, cb3); a.jmp(leave);

            a.bind(user_cb);
            a.alu(Alu::Sub, rax, int32_t(kFfiCallbackModes));
            cmp_j(rax, int32_t(kFfiUserCbMax), CC::AE, invalid);
            a.mov(r12, rax);  // idx 0..15
            a.lea(r11, Sym::Ro, cfg.ro_v048);
            a.load(rcx, at(r11, offsetof(ExeConstV048, reserved)));
            a.mov(rdx, rcx);
            a.shr(rdx, 32);   // cb_count
            a.alu(Alu::Cmp, r12, rdx);
            a.jcc(CC::AE, invalid);
            a.mov32(rcx, rcx);  // rel_off (16)
            a.alu(Alu::Add, r11, rcx);
            a.load(rcx, M{r11, 0, r12, 8});  // fn_off relative to body start
            zero_j(rcx, invalid);
            if (body_label != kNoLabel) a.lea(rdx, body_label);
            else a.lea(rdx, Sym::Entry, 0);
            a.alu(Alu::Add, rdx, rcx);
            a.store(fs(offsetof(S, cb_targets), r12, 8), rdx);
            for (uint32_t k = 0; k < kFfiUserCbMax; ++k) cmp_j(r12, int32_t(k), CC::E, pick[k]);
            a.jmp(invalid);
            for (uint32_t k = 0; k < kFfiUserCbMax; ++k) {
                a.bind(pick[k]);
                a.lea(rax, tramps[k]);
                a.jmp(leave);
            }

            // cb0: int32_t cmp_i64_asc(const int64_t* rcx, const int64_t* rdx)
            a.bind(cb0);
            a.load(r8, M{rcx, 0});
            a.load(r9, M{rdx, 0});
            a.imm(rax, 0);
            a.imm(rcx, 0);
            a.alu(Alu::Cmp, r8, r9);
            a.setcc(CC::L, rcx);
            a.alu(Alu::Cmp, r9, r8);
            a.setcc(CC::L, rax);
            a.alu(Alu::Sub, rax, rcx);
            a.ret();
            // cb1: int32_t cmp_i64_desc(const int64_t* rcx, const int64_t* rdx)
            a.bind(cb1);
            a.mov(r10, rcx);
            a.mov(rcx, rdx);
            a.mov(rdx, r10);
            a.jmp(cb0);
            // cb2: uint64_t cb_add2(uint64_t rcx, uint64_t rdx)
            a.bind(cb2);
            a.mov(rax, rcx);
            a.alu(Alu::Add, rax, rdx);
            a.ret();
            // cb3: uint64_t cb_store_ctx(uint64_t* rcx, uint64_t rdx)
            a.bind(cb3);
            a.test(rcx, rcx);
            a.jcc(CC::E, cb3_z);
            a.load(rax, M{rcx, 0});
            a.alu(Alu::Add, rax, rdx);
            a.store(M{rcx, 0}, rax);
            a.ret();
            a.bind(cb3_z);
            a.imm(rax, 0);
            a.ret();
            // Win64 C ABI -> jot @fn (rcx, rdx, r8, r9 already in place; r10 = &KernelCtx) trampolines 0..15
            for (uint32_t k = 0; k < kFfiUserCbMax; ++k) {
                a.bind(tramps[k]);
                a.imm(rax, int64_t(k));
                a.jmp(tramp_common);
            }
            a.bind(tramp_common);
            // v0.5.1 (F-5): Win64 C ABI -> jot @fn (0..12 args for BOTH Stage 0 kFnArgGpr & jotbuild stack ABI + reentrant local.buf stack window)
            a.push(rbx); a.push(rsi); a.push(rdi); a.push(r12); a.push(r13); a.push(r14); a.push(r15);
            a.alu(Alu::Sub, rsp, 96);
            for (int i = 0; i < 8; ++i) {
                a.load(r10, M{rsp, 192 + 8 * i});
                a.store(M{rsp, 8 * i}, r10);
            }
            a.lea(r10, Sym::Data, kCtxAt);
            a.load(rax, M{r10, int32_t(L.v048_at + offsetof(S, cb_targets)), rax, 8});
            zero_j(rax, tramp_null);
            a.load(r11, M{r10, int32_t(kStateAt + offsetof(CapRuntimeState, stack_hi))});
            a.store(M{rsp, 64}, r11);
            a.load(r11, M{r10, int32_t(kStateAt + offsetof(CapRuntimeState, stack_min))});
            a.store(M{rsp, 72}, r11);
            a.mov(r11, rsp);
            a.store(M{r10, int32_t(kStateAt + offsetof(CapRuntimeState, stack_hi))}, r11);
            a.alu(Alu::Sub, r11, 65536);
            a.store(M{r10, int32_t(kStateAt + offsetof(CapRuntimeState, stack_min))}, r11);
            a.load(r11, M{rsp, 0});
            a.load(rsi, M{rsp, 8});
            a.load(rdi, M{rsp, 16});
            a.load(rbx, M{rsp, 24});
            a.load(r12, M{rsp, 32});
            a.load(r13, M{rsp, 40});
            a.load(r14, M{rsp, 48});
            a.load(r15, M{rsp, 56});
            a.call_reg(rax);
            a.lea(r10, Sym::Data, kCtxAt);
            a.load(r11, M{rsp, 64});
            a.store(M{r10, int32_t(kStateAt + offsetof(CapRuntimeState, stack_hi))}, r11);
            a.load(r11, M{rsp, 72});
            a.store(M{r10, int32_t(kStateAt + offsetof(CapRuntimeState, stack_min))}, r11);
            a.alu(Alu::Add, rsp, 96);
            a.pop(r15); a.pop(r14); a.pop(r13); a.pop(r12); a.pop(rdi); a.pop(rsi); a.pop(rbx);
            a.ret();
            a.bind(tramp_null);
            a.imm(rax, 0);
            a.alu(Alu::Add, rsp, 96);
            a.pop(r15); a.pop(r14); a.pop(r13); a.pop(r12); a.pop(rdi); a.pop(rsi); a.pop(rbx);
            a.ret();
        }

        // ===================================================================== cap.self_exe_path (111)
        // args: (Out:region_mut<u8, N>, cap:u64) -> full UTF-8 byte length of current executable
        if (has(kOpSelfExePath)) {
            a.bind(op[8]);
            const Asm::Label have_fns = a.label(), dll_k = a.label(), fn_gmf = a.label(), fn_wc = a.label(),
                             cp_loop = a.label(), cp_done = a.label();
            const Asm::Label io_err = fail_as(kErrIoError);
            a.load(r12, fs(offsetof(S, args) + 0));   // Out
            a.load(r13, fs(offsetof(S, args) + 8));   // cap
            check_buf(r12, r13, true);
            a.load(rax, fs(offsetof(S, fn_wc2mb)));
            a.test(rax, rax);
            a.jcc(CC::NE, have_fns);
            a.lea(rcx, dll_k);
            a.call_iat(kLoadLibraryA);
            zero_j(rax, io_err);
            a.mov(r14, rax);
            a.mov(rcx, r14);
            a.lea(rdx, fn_gmf);
            a.call_iat(kGetProcAddress);
            zero_j(rax, io_err);
            a.store(fs(offsetof(S, fn_get_mod_w)), rax);
            a.mov(rcx, r14);
            a.lea(rdx, fn_wc);
            a.call_iat(kGetProcAddress);
            zero_j(rax, io_err);
            a.store(fs(offsetof(S, fn_wc2mb)), rax);
            a.bind(have_fns);
            // GetModuleFileNameW(NULL, wpath, 4095)
            a.imm(rcx, 0);
            a.lea(rdx, fs(offsetof(S, wpath)));
            a.imm(r8, 4095);
            a.call_mem(fs(offsetof(S, fn_get_mod_w)));
            a.mov32(rax, rax);
            zero_j(rax, io_err);
            cmp_j(rax, 4095, CC::AE, io_err);
            // WideCharToMultiByte(CP_UTF8=65001, 0, wpath, wn, path, 4095, NULL, NULL)
            a.mov(r9, rax);
            a.imm(rcx, 65001);
            a.imm(rdx, 0);
            a.lea(r8, fs(offsetof(S, wpath)));
            a.lea(rax, fs(offsetof(S, path)));
            a.store(M{rsp, 32}, rax);
            a.imm(rax, 4095);
            a.store(M{rsp, 40}, rax);
            a.imm(rax, 0);
            a.store(M{rsp, 48}, rax);
            a.store(M{rsp, 56}, rax);
            a.call_mem(fs(offsetof(S, fn_wc2mb)));
            cmp_j(rax, 1, CC::L, io_err);
            a.mov32(r14, rax);  // full UTF-8 byte len
            a.mov(r15, r14);
            a.alu(Alu::Cmp, r15, r13);
            a.cmov(CC::A, r15, r13);
            a.imm(rcx, 0);
            a.bind(cp_loop);
            a.alu(Alu::Cmp, rcx, r15);
            a.jcc(CC::AE, cp_done);
            a.load8(rax, fs(offsetof(S, path), rcx, 1));
            a.store8(M{r12, 0, rcx, 1}, rax);
            a.inc(rcx);
            a.jmp(cp_loop);
            a.bind(cp_done);
            a.mov(rax, r14);
            a.jmp(leave);
            a.bind(dll_k);
            a.bytes(std::string_view("kernel32.dll\0", 13));
            a.bind(fn_gmf);
            a.bytes(std::string_view("GetModuleFileNameW\0", 19));
            a.bind(fn_wc);
            a.bytes(std::string_view("WideCharToMultiByte\0", 20));
        }
    }

    // ========================================================================= OS-independent cap.cpu_probe (112)
    // Pure Ring-3 CPUID + XGETBV(0): writes 128-byte CpuProbeRecord to Out[0..127], returns 128.
    if (has(kOpCpuProbe)) {
        a.bind(op[9]);
        const Asm::Label no_brand = a.label(), brand_loop = a.label(),
                         no_leaf1 = a.label(), no_xsave = a.label(), no_ymm = a.label(),
                         no_leaf7 = a.label(), no_avx512 = a.label(),
                         try_amd_cache = a.label(), cache_done = a.label(),
                         scan_cache = a.label(), scan_loop = a.label(), scan_end = a.label(),
                         chk_l2 = a.label(), chk_l3 = a.label(), scan_next = a.label();
        a.load(r12, fs(offsetof(S, args) + 0));  // Out
        a.load(r13, fs(offsetof(S, args) + 8));  // cap
        cmp_j(r13, 128, CC::B, invalid);
        check_buf(r12, r13, true);
        a.imm(rax, 0);
        for (int off = 0; off < 128; off += 8) a.store(M{r12, off}, rax);
        a.mov(r15, rbx);  // preserve &KernelCtx across cpuid

        // Leaf 0: vendor + max_std_leaf (r14)
        a.imm(rax, 0); a.imm(rcx, 0); a.cpuid();
        a.mov32(r14, rax);
        a.store32(M{r12, 0}, rbx);
        a.store32(M{r12, 4}, rdx);
        a.store32(M{r12, 8}, rcx);
        a.store32(M{r12, 120}, r14);

        // Leaf 0x80000000: max_ext_leaf (r13) + brand string 0x80000002..0x80000004
        a.imm(rax, 0x80000000u); a.imm(rcx, 0); a.cpuid();
        a.mov32(r13, rax);
        a.store32(M{r12, 124}, r13);
        a.imm(rax, 0x80000004u);
        a.alu(Alu::Cmp, r13, rax);
        a.jcc(CC::B, no_brand);
        a.imm(r8, 0);
        a.bind(brand_loop);
        a.imm(rax, 0x80000002u);
        a.alu(Alu::Add, rax, r8);
        a.imm(rcx, 0);
        a.cpuid();
        a.mov(r9, r8);
        a.shl(r9, 4);
        a.store32(M{r12, 16, r9, 1}, rax);
        a.store32(M{r12, 20, r9, 1}, rbx);
        a.store32(M{r12, 24, r9, 1}, rcx);
        a.store32(M{r12, 28, r9, 1}, rdx);
        a.inc(r8);
        cmp_j(r8, 3, CC::B, brand_loop);
        a.bind(no_brand);

        // Default logical_cpus = 1 at [r12+104]
        a.imm(rax, 1);
        a.store16(M{r12, 104}, rax);

        // Leaf 1: logical_cpus, fma3, osxsave, avx, xgetbv(0) -> isa_mask in r9
        a.imm(r9, 0);
        cmp_j(r14, 1, CC::B, no_leaf1);
        a.imm(rax, 1); a.imm(rcx, 0); a.cpuid();
        a.mov32(r8, rcx);  // ecx1
        a.mov32(rax, rbx);
        a.shr(rax, 16);
        a.alu(Alu::And, rax, 0xFF);
        a.test(rax, rax);
        a.imm(rdx, 1);
        a.cmov(CC::E, rax, rdx);
        a.store16(M{r12, 104}, rax);
        // fma3: bit 12 of ecx1 -> bit 1 of isa
        a.mov(rax, r8);
        a.shr(rax, 12);
        a.alu(Alu::And, rax, 1);
        a.shl(rax, 1);
        a.alu(Alu::Or, r9, rax);
        // osxsave: bit 27 of ecx1
        a.test_imm(r8, 1 << 27);
        a.jcc(CC::E, no_xsave);
        a.imm(rcx, 0);
        a.xgetbv();
        a.mov32(rax, rax);
        a.mov32(rdx, rdx);
        a.shl(rdx, 32);
        a.alu(Alu::Or, rax, rdx);
        a.store(M{r12, 112}, rax);  // xcr0
        a.test_imm(r8, 1 << 28);    // avx
        a.jcc(CC::E, no_ymm);
        a.alu(Alu::And, rax, 6);
        cmp_j(rax, 6, CC::NE, no_ymm);
        a.alu(Alu::Or, r9, 64);     // ymm_os
        a.bind(no_ymm);
        a.bind(no_xsave);
        a.bind(no_leaf1);

        // Leaf 7 sub 0: avx2, bmi1, bmi2, avx512f_hw, avx512_os, hybrid
        cmp_j(r14, 7, CC::B, no_leaf7);
        a.imm(rax, 7); a.imm(rcx, 0); a.cpuid();
        a.mov32(r8, rbx);   // ebx7
        a.mov32(r10, rdx);  // edx7
        // avx2: bit 5 -> bit 0
        a.mov(rax, r8); a.shr(rax, 5); a.alu(Alu::And, rax, 1); a.alu(Alu::Or, r9, rax);
        // bmi1: bit 3 -> bit 2
        a.mov(rax, r8); a.shr(rax, 3); a.alu(Alu::And, rax, 1); a.shl(rax, 2); a.alu(Alu::Or, r9, rax);
        // bmi2: bit 8 -> bit 3
        a.mov(rax, r8); a.shr(rax, 8); a.alu(Alu::And, rax, 1); a.shl(rax, 3); a.alu(Alu::Or, r9, rax);
        // hybrid: edx7 bit 15 -> bit 7
        a.mov(rax, r10); a.shr(rax, 15); a.alu(Alu::And, rax, 1); a.shl(rax, 7); a.alu(Alu::Or, r9, rax);
        // avx512f_hw: bit 16 -> bit 4 (+ avx512_os bit 5 if (xcr0 & 0xE6) == 0xE6)
        a.test_imm(r8, 1 << 16);
        a.jcc(CC::E, no_avx512);
        a.alu(Alu::Or, r9, 16);
        a.load(rax, M{r12, 112});
        a.alu(Alu::And, rax, 0xE6);
        cmp_j(rax, 0xE6, CC::NE, no_avx512);
        a.alu(Alu::Or, r9, 32);
        a.bind(no_avx512);
        a.bind(no_leaf7);
        a.store(M{r12, 64}, r9);

        // Cache hierarchy: try Intel leaf 4, else AMD leaf 0x8000001D, else fallback
        cmp_j(r14, 4, CC::B, try_amd_cache);
        a.imm(rsi, 4);
        a.imm(rdi, 1);
        a.call(scan_cache);
        a.load(rax, M{r12, 72});
        a.test(rax, rax);
        a.jcc(CC::NE, cache_done);

        a.bind(try_amd_cache);
        a.imm(rax, 0x8000001Du);
        a.alu(Alu::Cmp, r13, rax);
        a.jcc(CC::B, cache_done);
        a.imm(rsi, 0x8000001Du);
        a.imm(rdi, 2);
        a.call(scan_cache);

        a.bind(cache_done);
        a.load(rax, M{r12, 72});
        a.test(rax, rax);
        const Asm::Label have_cache = a.label();
        a.jcc(CC::NE, have_cache);
        // Fallback cache sizes
        a.imm(rax, 32768); a.store(M{r12, 72}, rax);
        a.imm(rax, 262144); a.store(M{r12, 80}, rax);
        a.imm(rax, 8388608); a.store(M{r12, 88}, rax);
        a.imm(rax, 64); a.store32(M{r12, 96}, rax);
        a.bind(have_cache);

        a.mov(rbx, r15);  // restore &KernelCtx
        a.imm(rax, 128);
        a.jmp(leave);

        // Local helper scan_cache(rsi = leaf, rdi = leaf_kind); preserves r12..r15, rsi, rdi
        a.bind(scan_cache);
        a.imm(r8, 0);  // sub = 0..31
        a.bind(scan_loop);
        cmp_j(r8, 32, CC::AE, scan_end);
        a.mov32(rax, rsi);
        a.mov32(rcx, r8);
        a.cpuid();
        a.mov32(r9, rax);
        a.alu(Alu::And, r9, 0x1F);  // type
        zero_j(r9, scan_end);
        a.mov32(r10, rax);
        a.shr(r10, 5);
        a.alu(Alu::And, r10, 7);    // level
        // r11 = line = (ebx & 0xFFF) + 1; rax = ways = ((ebx >> 22) & 0x3FF) + 1
        a.mov32(r11, rbx);
        a.alu(Alu::And, r11, 0xFFF);
        a.inc(r11);
        a.mov32(rax, rbx);
        a.shr(rax, 12);
        a.alu(Alu::And, rax, 0x3FF);
        a.inc(rax);                 // parts
        a.mov32(rdx, rbx);
        a.shr(rdx, 22);
        a.alu(Alu::And, rdx, 0x3FF);
        a.inc(rdx);                 // ways
        a.mov(rbp, rdx);            // save ways in rbp (safe: dispatch already finished reading rbp)
        a.mul(rdx);                 // rax = parts * ways
        a.mul(r11);                 // rax = parts * ways * line
        a.mov32(rcx, rcx);
        a.inc(rcx);                 // sets = ecx + 1
        a.mul(rcx);                 // rax = total bytes
        // level 1 data (type == 1)
        cmp_j(r10, 1, CC::NE, chk_l2);
        cmp_j(r9, 1, CC::NE, scan_next);
        a.store(M{r12, 72}, rax);
        a.store32(M{r12, 96}, r11);   // line
        a.store32(M{r12, 100}, rbp);  // l1d_ways
        a.store16(M{r12, 110}, rdi);  // leaf_kind
        a.jmp(scan_next);
        a.bind(chk_l2);
        cmp_j(r10, 2, CC::NE, chk_l3);
        cmp_j(r9, 2, CC::E, scan_next);  // ignore instr-only
        a.store(M{r12, 80}, rax);
        a.store16(M{r12, 106}, rbp);  // l2_ways
        a.jmp(scan_next);
        a.bind(chk_l3);
        cmp_j(r10, 3, CC::NE, scan_next);
        cmp_j(r9, 2, CC::E, scan_next);
        a.store(M{r12, 88}, rax);
        a.store16(M{r12, 108}, rbp);  // l3_ways
        a.bind(scan_next);
        a.inc(r8);
        a.jmp(scan_loop);
        a.bind(scan_end);
        a.ret();
    }

    // ========================================================================= v0.5.3 (G-1): standalone @cap.grant(gpu)
    // Ops 84..89 (bits 16..21) and 113..117 (bits 10..14).
    // Windows: lazy nvcuda.dll init (skipped when CUDA_VISIBLE_DEVICES="-1") + host VirtualAlloc fallback.
    // Linux: static zero-libc mmap/munmap host fallback + zero-trust PTX verifier gate.
    if (has_gpu) {
        const Asm::Label gpu_init = a.label(), gpu_find_buf = a.label(), gpu_find_mod = a.label(),
                         gpu_ptx_gate = a.label(), gpu_prep_args = a.label(), gpu_unpack = a.label(),
                         gpu_io_err = fail_as(kErrIoError), gpu_perm_err = fail_as(kErrPermissionDenied),
                         gpu_quota_err = fail_as(kErrQuotaExceeded);

        // ---- cap.gpu_info (84 -> bit 16): (Out:u64[4]) -> 0
        if (has(kOpGpuInfo)) {
            a.bind(op[16]);
            a.load(r12, fs(offsetof(S, args) + 0));
            a.imm(r13, 32);
            check_buf(r12, r13, true);
            a.call(gpu_init);
            a.load(rax, fs(offsetof(S, gpu_state)));
            a.imm(rcx, 0);
            a.imm(rdx, 1);
            a.alu(Alu::Cmp, rax, 2);
            a.cmov(CC::E, rcx, rdx);
            a.store(M{r12, 0}, rcx);
            a.load(rax, fs(offsetof(S, gpu_bytes)));
            a.store(M{r12, 8}, rax);
            a.imm(rax, kGpuMaxBufBytes);
            a.store(M{r12, 16}, rax);
            a.load(rax, fs(offsetof(S, gpu_dispatches)));
            a.store(M{r12, 24}, rax);
            a.jmp(done);
        }

        // ---- cap.gpu_alloc (85 -> bit 17): (bytes) -> handle
        if (has(kOpGpuAlloc)) {
            a.bind(op[17]);
            const Asm::Label find_lp = a.label(), found = a.label(), do_host = a.label(), store_slot = a.label();
            a.load(r12, fs(offsetof(S, args) + 0));  // bytes
            zero_j(r12, invalid);
            a.imm(rax, kGpuMaxBufBytes);
            a.alu(Alu::Cmp, r12, rax);
            a.jcc(CC::A, invalid);
            a.imm(rax, kGpuMaxTotalBytes);
            a.load(rcx, fs(offsetof(S, gpu_bytes)));
            a.alu(Alu::Sub, rax, rcx);
            a.alu(Alu::Cmp, r12, rax);
            a.jcc(CC::A, gpu_quota_err);
            a.call(gpu_init);
            a.imm(r13, 0);
            a.bind(find_lp);
            cmp_j(r13, int32_t(kV048GpuBufSlots), CC::AE, gpu_quota_err);
            a.mov(rax, r13);
            a.shl(rax, 5);
            a.lea(r14, fs(offsetof(S, gpu_bufs)));
            a.alu(Alu::Add, r14, rax);
            a.load(rcx, M{r14, 0});
            zero_j(rcx, found);
            a.inc(r13);
            a.jmp(find_lp);
            a.bind(found);
            if (win) {
                a.load(rax, fs(offsetof(S, gpu_state)));
                cmp_j(rax, 2, CC::NE, do_host);
                a.lea(rcx, M{r14, 16});  // &devptr
                a.mov(rdx, r12);
                a.call_mem(fs(offsetof(S, gpu_fns) + 3 * 8));  // cuMemAlloc_v2
                a.test32(rax, rax);
                a.jcc(CC::NE, gpu_io_err);
                a.imm(r15, 2);
                a.jmp(store_slot);
                a.bind(do_host);
                a.imm(rcx, 0);
                a.mov(rdx, r12);
                a.imm(r8, 0x3000);  // MEM_COMMIT | MEM_RESERVE
                a.imm(r9, 0x04);    // PAGE_READWRITE
                a.call_mem(fs(offsetof(S, gpu_fns) + 14 * 8));  // VirtualAlloc
                zero_j(rax, gpu_io_err);
                a.store(M{r14, 16}, rax);
                a.imm(r15, 1);
            } else {
                a.bind(do_host);
                a.imm(rdi, 0);
                a.mov(rsi, r12);
                a.imm(rdx, 3);     // PROT_READ | PROT_WRITE
                a.imm(r10, 0x22);  // MAP_PRIVATE | MAP_ANONYMOUS
                a.imm(r8, UINT64_MAX);
                a.imm(r9, 0);
                sys(9);  // mmap
                a.imm(rcx, UINT64_C(0xFFFFFFFFFFFFF000));
                a.alu(Alu::Cmp, rax, rcx);
                a.jcc(CC::AE, gpu_io_err);
                a.store(M{r14, 16}, rax);
                a.imm(r15, 1);
            }
            a.bind(store_slot);
            a.store(M{r14, 0}, r15);
            a.store(M{r14, 24}, r12);
            a.load(rax, fs(offsetof(S, gpu_bytes)));
            a.alu(Alu::Add, rax, r12);
            a.store(fs(offsetof(S, gpu_bytes)), rax);
            a.load(rax, M{r14, 8});  // closes
            a.inc(rax);
            a.shl(rax, kCapHandleGenShift);
            a.lea(rcx, M{r13, 1});
            a.alu(Alu::Or, rax, rcx);
            a.jmp(leave);
        }

        // ---- cap.gpu_upload (86 -> bit 18) & cap.gpu_download (87 -> bit 19): (h, off, HostBuf, len) -> len
        if (has(kOpGpuUpload) || has(kOpGpuDownload)) {
            const Asm::Label up_dl = a.label(), cp_lp = a.label(), cp_done = a.label(),
                             do_cuda = a.label(), is_dl_c = a.label();
            if (has(kOpGpuUpload)) {
                a.bind(op[18]);
                a.imm(r15, 0);  // 0 = upload
                a.jmp(up_dl);
            }
            if (has(kOpGpuDownload)) {
                a.bind(op[19]);
                a.imm(r15, 1);  // 1 = download
            }
            a.bind(up_dl);
            a.load(rdi, fs(offsetof(S, args) + 0));   // handle
            a.call(gpu_find_buf);
            zero_j(rax, bad_handle);
            a.mov(r14, rax);                          // &V048GpuBuf
            a.load(r12, fs(offsetof(S, args) + 16));  // HostBuf
            a.load(r13, fs(offsetof(S, args) + 24));  // len
            a.mov(rdi, r12);
            a.mov(rsi, r13);
            a.mov(rdx, r15);  // writable iff download
            a.call(bounds);
            false_j(check_buf_fail);
            a.load(rcx, fs(offsetof(S, args) + 8));   // off
            a.load(rax, M{r14, 24});                  // buf.size
            a.alu(Alu::Cmp, rcx, rax);
            a.jcc(CC::A, check_buf_fail);
            a.alu(Alu::Sub, rax, rcx);
            a.alu(Alu::Cmp, r13, rax);
            a.jcc(CC::A, check_buf_fail);
            zero_j(r13, cp_done);
            a.load(r8, M{r14, 16});                   // buf.ptr
            a.alu(Alu::Add, r8, rcx);                 // buf.ptr + off
            if (win) {
                a.load(rax, M{r14, 0});
                cmp_j(rax, 2, CC::E, do_cuda);
            }
            // host memcpy loop
            a.imm(rcx, 0);
            a.bind(cp_lp);
            a.alu(Alu::Cmp, rcx, r13);
            a.jcc(CC::AE, cp_done);
            {
                const Asm::Label dl_b = a.label(), nxt_b = a.label();
                a.test(r15, r15);
                a.jcc(CC::NE, dl_b);
                a.load8(rax, M{r12, 0, rcx, 1});
                a.store8(M{r8, 0, rcx, 1}, rax);
                a.jmp(nxt_b);
                a.bind(dl_b);
                a.load8(rax, M{r8, 0, rcx, 1});
                a.store8(M{r12, 0, rcx, 1}, rax);
                a.bind(nxt_b);
            }
            a.inc(rcx);
            a.jmp(cp_lp);
            if (win) {
                a.bind(do_cuda);
                a.test(r15, r15);
                a.jcc(CC::NE, is_dl_c);
                a.mov(rcx, r8);
                a.mov(rdx, r12);
                a.mov(r8, r13);
                a.call_mem(fs(offsetof(S, gpu_fns) + 5 * 8));  // cuMemcpyHtoD_v2
                a.test32(rax, rax);
                a.jcc(CC::NE, gpu_io_err);
                a.jmp(cp_done);
                a.bind(is_dl_c);
                a.mov(rcx, r12);
                a.mov(rdx, r8);
                a.mov(r8, r13);
                a.call_mem(fs(offsetof(S, gpu_fns) + 6 * 8));  // cuMemcpyDtoH_v2
                a.test32(rax, rax);
                a.jcc(CC::NE, gpu_io_err);
            }
            a.bind(cp_done);
            a.mov(rax, r13);
            a.jmp(leave);
        }

        // ---- cap.gpu_free (88 -> bit 20): (h) -> 0
        if (has(kOpGpuFree)) {
            a.bind(op[20]);
            const Asm::Label free_host = a.label(), free_fin = a.label();
            a.load(rdi, fs(offsetof(S, args) + 0));
            a.call(gpu_find_buf);
            zero_j(rax, bad_handle);
            a.mov(r14, rax);
            if (win) {
                a.load(rax, M{r14, 0});
                cmp_j(rax, 2, CC::NE, free_host);
                a.load(rcx, M{r14, 16});
                a.call_mem(fs(offsetof(S, gpu_fns) + 4 * 8));  // cuMemFree_v2
                a.jmp(free_fin);
                a.bind(free_host);
                a.load(rcx, M{r14, 16});
                a.imm(rdx, 0);
                a.imm(r8, 0x8000);  // MEM_RELEASE
                a.call_mem(fs(offsetof(S, gpu_fns) + 15 * 8));  // VirtualFree
            } else {
                a.bind(free_host);
                a.load(rdi, M{r14, 16});
                a.load(rsi, M{r14, 24});
                sys(11);  // munmap
            }
            a.bind(free_fin);
            a.load(rax, fs(offsetof(S, gpu_bytes)));
            a.load(rcx, M{r14, 24});
            a.alu(Alu::Sub, rax, rcx);
            a.store(fs(offsetof(S, gpu_bytes)), rax);
            a.imm(rax, 0);
            a.store(M{r14, 0}, rax);
            a.store(M{r14, 16}, rax);
            a.store(M{r14, 24}, rax);
            a.load(rax, M{r14, 8});
            a.inc(rax);
            a.store(M{r14, 8}, rax);
            a.jmp(done);
        }

        // ---- cap.gpu_memset32 (116 -> bit 13): (h, off_bytes, val_u32, count) -> count
        if (has(kOpGpuMemset32)) {
            a.bind(op[13]);
            const Asm::Label ms_lp = a.label(), ms_done = a.label(), ms_cuda = a.label();
            a.load(rdi, fs(offsetof(S, args) + 0));
            a.call(gpu_find_buf);
            zero_j(rax, bad_handle);
            a.mov(r14, rax);
            a.load(r12, fs(offsetof(S, args) + 8));   // off
            a.load(r13, fs(offsetof(S, args) + 16));  // val_u32
            a.load(r15, fs(offsetof(S, args) + 24));  // count
            a.mov(rax, r12);
            a.alu(Alu::And, rax, 3);
            a.test(rax, rax);
            a.jcc(CC::NE, check_buf_fail);
            a.load(rax, M{r14, 24});                  // size
            a.alu(Alu::Cmp, r12, rax);
            a.jcc(CC::A, check_buf_fail);
            a.alu(Alu::Sub, rax, r12);
            a.shr(rax, 2);                            // max count
            a.alu(Alu::Cmp, r15, rax);
            a.jcc(CC::A, check_buf_fail);
            zero_j(r15, ms_done);
            a.load(r8, M{r14, 16});
            a.alu(Alu::Add, r8, r12);                 // dst ptr
            if (win) {
                a.load(rax, M{r14, 0});
                cmp_j(rax, 2, CC::E, ms_cuda);
            }
            a.imm(rcx, 0);
            a.bind(ms_lp);
            a.alu(Alu::Cmp, rcx, r15);
            a.jcc(CC::AE, ms_done);
            a.store32(M{r8, 0, rcx, 4}, r13);
            a.inc(rcx);
            a.jmp(ms_lp);
            if (win) {
                a.bind(ms_cuda);
                a.mov(rcx, r8);
                a.mov32(rdx, r13);
                a.mov(r8, r15);
                a.call_mem(fs(offsetof(S, gpu_fns) + 7 * 8));  // cuMemsetD32_v2
                a.test32(rax, rax);
                a.jcc(CC::NE, gpu_io_err);
            }
            a.bind(ms_done);
            a.mov(rax, r15);
            a.jmp(leave);
        }

        // ---- cap.gpu_sync (115 -> bit 12): () -> 0
        if (has(kOpGpuSync)) {
            a.bind(op[12]);
            a.call(gpu_init);
            if (win) {
                const Asm::Label sync_ok = a.label();
                a.load(rax, fs(offsetof(S, gpu_state)));
                cmp_j(rax, 2, CC::NE, sync_ok);
                a.call_mem(fs(offsetof(S, gpu_fns) + 12 * 8));  // cuCtxSynchronize
                a.test32(rax, rax);
                a.jcc(CC::NE, gpu_io_err);
                a.bind(sync_ok);
            }
            a.jmp(done);
        }

        // ---- cap.gpu_load_ptx (113 -> bit 10): (Ptx, len) -> mod_handle
        if (has(kOpGpuLoadPtx)) {
            a.bind(op[10]);
            const Asm::Label m_find = a.label(), m_found = a.label(), m_host = a.label(),
                             m_copy = a.label(), m_cdone = a.label(), m_store = a.label(), m_fail_va = a.label();
            a.load(r12, fs(offsetof(S, args) + 0));  // Ptx
            a.load(r13, fs(offsetof(S, args) + 8));  // len
            zero_j(r13, invalid);
            a.imm(rax, kGpuMaxPtxBytes);
            a.alu(Alu::Cmp, r13, rax);
            a.jcc(CC::A, invalid);
            check_buf(r12, r13, false);
            a.mov(rdi, r12);
            a.mov(rsi, r13);
            a.call(gpu_ptx_gate);
            false_j(gpu_perm_err);
            a.call(gpu_init);
            a.imm(r15, 0);
            a.bind(m_find);
            cmp_j(r15, int32_t(kV048GpuModSlots), CC::AE, gpu_quota_err);
            a.mov(rax, r15);
            a.shl(rax, 5);
            a.lea(r14, fs(offsetof(S, gpu_mods)));
            a.alu(Alu::Add, r14, rax);
            a.load(rcx, M{r14, 0});
            zero_j(rcx, m_found);
            a.inc(r15);
            a.jmp(m_find);
            a.bind(m_found);
            if (win) {
                a.load(rax, fs(offsetof(S, gpu_state)));
                cmp_j(rax, 2, CC::NE, m_host);
                // Allocate NUL-terminated copy for cuModuleLoadData
                a.imm(rcx, 0);
                a.lea(rdx, M{r13, 1});
                a.imm(r8, 0x3000);
                a.imm(r9, 0x04);
                a.call_mem(fs(offsetof(S, gpu_fns) + 14 * 8));  // VirtualAlloc
                zero_j(rax, gpu_io_err);
                a.mov(rdi, rax);  // temp buf
                a.imm(rcx, 0);
                a.bind(m_copy);
                a.alu(Alu::Cmp, rcx, r13);
                a.jcc(CC::AE, m_cdone);
                a.load8(rax, M{r12, 0, rcx, 1});
                a.store8(M{rdi, 0, rcx, 1}, rax);
                a.inc(rcx);
                a.jmp(m_copy);
                a.bind(m_cdone);
                a.imm(rax, 0);
                a.store8(M{rdi, 0, r13, 1}, rax);
                a.mov(rsi, rdi);  // save temp buf in rsi across call
                a.lea(rcx, M{r14, 16});  // &cu_mod
                a.mov(rdx, rdi);
                a.call_mem(fs(offsetof(S, gpu_fns) + 8 * 8));  // cuModuleLoadData
                a.mov(r12, rax);  // save rc
                a.mov(rcx, rsi);
                a.imm(rdx, 0);
                a.imm(r8, 0x8000);
                a.call_mem(fs(offsetof(S, gpu_fns) + 15 * 8));  // VirtualFree
                a.test32(r12, r12);
                a.jcc(CC::NE, m_fail_va);
                a.lea(rcx, M{r14, 24});  // &cu_fn
                a.load(rdx, M{r14, 16});  // cu_mod
                a.lea(r8, fs(offsetof(S, gpu_entry)));
                a.call_mem(fs(offsetof(S, gpu_fns) + 10 * 8));  // cuModuleGetFunction
                a.test32(rax, rax);
                a.jcc(CC::E, m_store);
                a.load(rcx, M{r14, 16});
                a.call_mem(fs(offsetof(S, gpu_fns) + 9 * 8));  // cuModuleUnload
                a.bind(m_fail_va);
                a.jmp(gpu_io_err);
                a.bind(m_store);
                a.imm(rax, 2);
                a.store(M{r14, 0}, rax);
                a.load(rax, M{r14, 8});
                a.inc(rax);
                a.shl(rax, kCapHandleGenShift);
                a.lea(rcx, M{r15, 1});
                a.alu(Alu::Or, rax, rcx);
                a.jmp(leave);
            }
            a.bind(m_host);
            a.imm(rax, 1);
            a.store(M{r14, 0}, rax);
            a.imm(rax, 0);
            a.store(M{r14, 16}, rax);
            a.store(M{r14, 24}, rax);
            a.load(rax, M{r14, 8});
            a.inc(rax);
            a.shl(rax, kCapHandleGenShift);
            a.lea(rcx, M{r15, 1});
            a.alu(Alu::Or, rax, rcx);
            a.jmp(leave);
        }

        // ---- cap.gpu_unload (117 -> bit 14): (mod_handle) -> 0
        if (has(kOpGpuUnload)) {
            a.bind(op[14]);
            const Asm::Label u_fin = a.label();
            a.load(rdi, fs(offsetof(S, args) + 0));
            a.call(gpu_find_mod);
            zero_j(rax, bad_handle);
            a.mov(r14, rax);
            if (win) {
                a.load(rax, M{r14, 0});
                cmp_j(rax, 2, CC::NE, u_fin);
                a.load(rcx, M{r14, 16});
                a.call_mem(fs(offsetof(S, gpu_fns) + 9 * 8));  // cuModuleUnload
            }
            a.bind(u_fin);
            a.imm(rax, 0);
            a.store(M{r14, 0}, rax);
            a.store(M{r14, 16}, rax);
            a.store(M{r14, 24}, rax);
            a.load(rax, M{r14, 8});
            a.inc(rax);
            a.store(M{r14, 8}, rax);
            a.jmp(done);
        }

        // ---- cap.gpu_launch (114 -> bit 11): (mod_h, Args, argc, grid_p, block_p) -> total_threads
        if (has(kOpGpuLaunch)) {
            a.bind(op[11]);
            a.load(rdi, fs(offsetof(S, args) + 0));
            a.call(gpu_find_mod);
            zero_j(rax, bad_handle);
            a.mov(r14, rax);  // &V048GpuMod
            a.load(r12, fs(offsetof(S, args) + 8));   // Args
            a.load(r13, fs(offsetof(S, args) + 16));  // argc
            cmp_j(r13, int32_t(kGpuMaxArgs), CC::A, invalid);
            a.mov(rax, r13);
            a.shl(rax, 4);
            check_buf(r12, rax, false);
            a.mov(rdi, r12);
            a.mov(rsi, r13);
            a.call(gpu_prep_args);  // rax: 0=ok, 1=invalid, 2=bad_handle, 3=check_buf_fail
            cmp_j(rax, 1, CC::E, invalid);
            cmp_j(rax, 2, CC::E, bad_handle);
            cmp_j(rax, 3, CC::E, check_buf_fail);
            a.load(rdi, fs(offsetof(S, args) + 24));  // grid_p
            a.imm(rsi, 0);
            a.call(gpu_unpack);
            zero_j(rax, invalid);
            a.mov(r12, rax);        // grid_total
            a.store(M{rsp, 96}, rcx);   // gx
            a.store(M{rsp, 104}, rdx);  // gy
            a.store(M{rsp, 112}, r8);   // gz
            a.load(rdi, fs(offsetof(S, args) + 32));  // block_p
            a.imm(rsi, 1);
            a.call(gpu_unpack);
            zero_j(rax, invalid);
            a.mov(r13, rax);        // block_total
            a.store(M{rsp, 120}, rcx);  // bx
            a.store(M{rsp, 128}, rdx);  // by
            a.store(M{rsp, 136}, r8);   // bz
            a.load(rax, M{r14, 0});
            cmp_j(rax, 2, CC::NE, gpu_io_err);  // no CUDA driver loaded
            if (win) {
                // cuLaunchKernel(f, gx, gy, gz, bx, by, bz, shared=0, stream=0, kernelParams, extra=0)
                a.load(rcx, M{r14, 24});    // f
                a.load(rdx, M{rsp, 96});    // gx
                a.load(r8, M{rsp, 104});    // gy
                a.load(r9, M{rsp, 112});    // gz
                a.load(rax, M{rsp, 120}); a.store(M{rsp, 32}, rax);  // bx
                a.load(rax, M{rsp, 128}); a.store(M{rsp, 40}, rax);  // by
                a.load(rax, M{rsp, 136}); a.store(M{rsp, 48}, rax);  // bz
                a.imm(rax, 0);
                a.store(M{rsp, 56}, rax);   // sharedMemBytes = 0
                a.store(M{rsp, 64}, rax);   // hStream = 0
                a.lea(rax, fs(offsetof(S, gpu_arg_ptrs)));
                a.store(M{rsp, 72}, rax);   // kernelParams
                a.imm(rax, 0);
                a.store(M{rsp, 80}, rax);   // extra = 0
                a.call_mem(fs(offsetof(S, gpu_fns) + 11 * 8));  // cuLaunchKernel
                a.test32(rax, rax);
                a.jcc(CC::NE, gpu_io_err);
                a.load(rax, fs(offsetof(S, gpu_dispatches)));
                a.inc(rax);
                a.store(fs(offsetof(S, gpu_dispatches)), rax);
                a.mov(rax, r12);
                a.mul(r13);
                a.jmp(leave);
            } else {
                a.jmp(gpu_io_err);
            }
        }

        // ---- cap.gpu_dispatch_ptx (89 -> bit 21): (Ptx, ptx_len, Args, argc, grid_p, block_p) -> total_threads
        if (has(kOpGpuDispatchPtx)) {
            a.bind(op[21]);
            a.load(r12, fs(offsetof(S, args) + 0));
            a.load(r13, fs(offsetof(S, args) + 8));
            zero_j(r13, invalid);
            a.imm(rax, kGpuMaxPtxBytes);
            a.alu(Alu::Cmp, r13, rax);
            a.jcc(CC::A, invalid);
            check_buf(r12, r13, false);
            a.mov(rdi, r12);
            a.mov(rsi, r13);
            a.call(gpu_ptx_gate);
            false_j(gpu_perm_err);
            a.load(r14, fs(offsetof(S, args) + 16));  // Args
            a.load(r15, fs(offsetof(S, args) + 24));  // argc
            cmp_j(r15, int32_t(kGpuMaxArgs), CC::A, invalid);
            a.mov(rax, r15);
            a.shl(rax, 4);
            check_buf(r14, rax, false);
            a.mov(rdi, r14);
            a.mov(rsi, r15);
            a.call(gpu_prep_args);
            cmp_j(rax, 1, CC::E, invalid);
            cmp_j(rax, 2, CC::E, bad_handle);
            cmp_j(rax, 3, CC::E, check_buf_fail);
            a.load(rdi, fs(offsetof(S, args) + 32));
            a.imm(rsi, 0);
            a.call(gpu_unpack);
            zero_j(rax, invalid);
            a.store(M{rsp, 96}, rcx); a.store(M{rsp, 104}, rdx); a.store(M{rsp, 112}, r8);
            a.store(M{rsp, 144}, rax);  // grid_total
            a.load(rdi, fs(offsetof(S, args) + 40));
            a.imm(rsi, 1);
            a.call(gpu_unpack);
            zero_j(rax, invalid);
            a.store(M{rsp, 120}, rcx); a.store(M{rsp, 128}, rdx); a.store(M{rsp, 136}, r8);
            a.store(M{rsp, 152}, rax);  // block_total
            a.call(gpu_init);
            a.load(rax, fs(offsetof(S, gpu_state)));
            cmp_j(rax, 2, CC::NE, gpu_io_err);
            if (win) {
                const Asm::Label d_cp = a.label(), d_cd = a.label(), d_fail = a.label(), d_unld = a.label();
                a.imm(rcx, 0);
                a.lea(rdx, M{r13, 1});
                a.imm(r8, 0x3000);
                a.imm(r9, 0x04);
                a.call_mem(fs(offsetof(S, gpu_fns) + 14 * 8));
                zero_j(rax, gpu_io_err);
                a.mov(rdi, rax);
                a.imm(rcx, 0);
                a.bind(d_cp);
                a.alu(Alu::Cmp, rcx, r13);
                a.jcc(CC::AE, d_cd);
                a.load8(rax, M{r12, 0, rcx, 1});
                a.store8(M{rdi, 0, rcx, 1}, rax);
                a.inc(rcx);
                a.jmp(d_cp);
                a.bind(d_cd);
                a.imm(rax, 0);
                a.store8(M{rdi, 0, r13, 1}, rax);
                a.mov(rsi, rdi);
                a.lea(rcx, M{rsp, 88});   // &tmp_mod
                a.mov(rdx, rdi);
                a.call_mem(fs(offsetof(S, gpu_fns) + 8 * 8));
                a.mov(r14, rax);
                a.mov(rcx, rsi);
                a.imm(rdx, 0);
                a.imm(r8, 0x8000);
                a.call_mem(fs(offsetof(S, gpu_fns) + 15 * 8));
                a.test32(r14, r14);
                a.jcc(CC::NE, d_fail);
                a.lea(rcx, M{rsp, 160});  // &tmp_fn (inside kFrame=168)
                a.load(rdx, M{rsp, 88});
                a.lea(r8, fs(offsetof(S, gpu_entry)));
                a.call_mem(fs(offsetof(S, gpu_fns) + 10 * 8));
                a.mov(r14, rax);
                a.test32(r14, r14);
                a.jcc(CC::NE, d_unld);
                a.load(rcx, M{rsp, 160});
                a.load(rdx, M{rsp, 96}); a.load(r8, M{rsp, 104}); a.load(r9, M{rsp, 112});
                a.load(rax, M{rsp, 120}); a.store(M{rsp, 32}, rax);
                a.load(rax, M{rsp, 128}); a.store(M{rsp, 40}, rax);
                a.load(rax, M{rsp, 136}); a.store(M{rsp, 48}, rax);
                a.imm(rax, 0); a.store(M{rsp, 56}, rax); a.store(M{rsp, 64}, rax);
                a.lea(rax, fs(offsetof(S, gpu_arg_ptrs))); a.store(M{rsp, 72}, rax);
                a.imm(rax, 0); a.store(M{rsp, 80}, rax);
                a.call_mem(fs(offsetof(S, gpu_fns) + 11 * 8));
                a.mov(r14, rax);
                a.test32(r14, r14);
                a.jcc(CC::NE, d_unld);
                a.call_mem(fs(offsetof(S, gpu_fns) + 12 * 8));
                a.mov(r14, rax);
                a.bind(d_unld);
                a.load(rcx, M{rsp, 88});
                a.call_mem(fs(offsetof(S, gpu_fns) + 9 * 8));
                a.test32(r14, r14);
                a.jcc(CC::NE, d_fail);
                a.load(rax, fs(offsetof(S, gpu_dispatches)));
                a.inc(rax);
                a.store(fs(offsetof(S, gpu_dispatches)), rax);
                a.load(rax, M{rsp, 144});
                a.load(rcx, M{rsp, 152});
                a.mul(rcx);
                a.jmp(leave);
                a.bind(d_fail);
                a.jmp(gpu_io_err);
            } else {
                a.jmp(gpu_io_err);
            }
        }

        // ---- Helper: gpu_init() (preserves r12..r15) ----
        a.bind(gpu_init);
        {
            const Asm::Label gi_fast_ret = a.label();
            a.load(rax, fs(offsetof(S, gpu_state)));
            a.test(rax, rax);
            a.jcc(CC::NE, gi_fast_ret);
            if (!win) {
                a.imm(rax, 1);
                a.store(fs(offsetof(S, gpu_state)), rax);
                a.bind(gi_fast_ret);
                a.ret();
            } else {
                const Asm::Label gi_fb = a.label(), gi_k = a.label(), gi_knames = a.label(),
                                 gi_env = a.label(), gi_cu = a.label(), gi_cnames = a.label(),
                                 gi_klp = a.label(), gi_clp = a.label(), gi_kadv = a.label(),
                                 gi_cadv = a.label(), gi_cu_init = a.label();
                a.push(r12); a.push(r13); a.push(r14); a.push(r15);
                a.alu(Alu::Sub, rsp, 40);
                // Resolve kernel32!GetEnvironmentVariableA, VirtualAlloc, VirtualFree -> gpu_fns[13..15]
                a.lea(rcx, gi_k);
                a.call_iat(kLoadLibraryA);
                zero_j(rax, gi_fb);
                a.mov(r12, rax);  // hKernel32
                a.lea(r13, gi_knames);
                a.imm(r14, 13);
                a.bind(gi_klp);
                cmp_j(r14, 16, CC::AE, gi_kadv);
                a.mov(rcx, r12);
                a.mov(rdx, r13);
                a.call_iat(kGetProcAddress);
                zero_j(rax, gi_fb);
                a.store(fs(offsetof(S, gpu_fns), r14, 8), rax);
                {
                    const Asm::Label sk = a.label();
                    a.bind(sk);
                    a.load8(rax, M{r13, 0});
                    a.inc(r13);
                    a.test(rax, rax);
                    a.jcc(CC::NE, sk);
                }
                a.inc(r14);
                a.jmp(gi_klp);
                a.bind(gi_kadv);
                // Check CUDA_VISIBLE_DEVICES == "-1"
                a.lea(rcx, gi_env);
                a.lea(rdx, fs(offsetof(S, sym)));
                a.imm(r8, 64);
                a.call_mem(fs(offsetof(S, gpu_fns) + 13 * 8));
                cmp_j(rax, 2, CC::NE, gi_cadv);
                a.load8(rax, fs(offsetof(S, sym)));
                cmp_j(rax, '-', CC::NE, gi_cadv);
                a.load8(rax, fs(offsetof(S, sym) + 1));
                cmp_j(rax, '1', CC::E, gi_fb);
                a.bind(gi_cadv);
                // LoadLibraryA("nvcuda.dll")
                a.lea(rcx, gi_cu);
                a.call_iat(kLoadLibraryA);
                zero_j(rax, gi_fb);
                a.mov(r12, rax);
                a.lea(r13, gi_cnames);
                a.imm(r14, 0);
                a.bind(gi_clp);
                cmp_j(r14, 13, CC::AE, gi_cu_init);
                a.mov(rcx, r12);
                a.mov(rdx, r13);
                a.call_iat(kGetProcAddress);
                zero_j(rax, gi_fb);
                a.store(fs(offsetof(S, gpu_fns), r14, 8), rax);
                {
                    const Asm::Label sk = a.label();
                    a.bind(sk);
                    a.load8(rax, M{r13, 0});
                    a.inc(r13);
                    a.test(rax, rax);
                    a.jcc(CC::NE, sk);
                }
                a.inc(r14);
                a.jmp(gi_clp);
                a.bind(gi_cu_init);
                // cuInit(0), cuDeviceGet(&dev, 0), cuCtxCreate_v2(&ctx, 0, dev)
                a.imm(rcx, 0);
                a.call_mem(fs(offsetof(S, gpu_fns) + 0 * 8));
                a.test32(rax, rax);
                a.jcc(CC::NE, gi_fb);
                a.lea(rcx, fs(offsetof(S, gpu_dev)));
                a.imm(rdx, 0);
                a.call_mem(fs(offsetof(S, gpu_fns) + 1 * 8));
                a.test32(rax, rax);
                a.jcc(CC::NE, gi_fb);
                a.lea(rcx, fs(offsetof(S, gpu_ctx)));
                a.imm(rdx, 0);
                a.load32(r8, fs(offsetof(S, gpu_dev)));
                a.call_mem(fs(offsetof(S, gpu_fns) + 2 * 8));
                a.test32(rax, rax);
                a.jcc(CC::NE, gi_fb);
                a.imm(rax, 2);
                a.store(fs(offsetof(S, gpu_state)), rax);
                a.alu(Alu::Add, rsp, 40);
                a.pop(r15); a.pop(r14); a.pop(r13); a.pop(r12);
                a.ret();
                a.bind(gi_fb);
                a.imm(rax, 1);
                a.store(fs(offsetof(S, gpu_state)), rax);
                a.alu(Alu::Add, rsp, 40);
                a.pop(r15); a.pop(r14); a.pop(r13); a.pop(r12);
                a.bind(gi_fast_ret);
                a.ret();
                a.bind(gi_k); a.bytes(std::string_view("kernel32.dll\0", 13));
                a.bind(gi_knames);
                for (std::string_view s : {"GetEnvironmentVariableA", "VirtualAlloc", "VirtualFree"}) {
                    a.bytes(s); a.bytes(std::string_view("\0", 1));
                }
                a.bind(gi_env); a.bytes(std::string_view("CUDA_VISIBLE_DEVICES\0", 21));
                a.bind(gi_cu); a.bytes(std::string_view("nvcuda.dll\0", 11));
                a.bind(gi_cnames);
                for (std::string_view s : {
                         "cuInit", "cuDeviceGet", "cuCtxCreate_v2", "cuMemAlloc_v2", "cuMemFree_v2",
                         "cuMemcpyHtoD_v2", "cuMemcpyDtoH_v2", "cuMemsetD32_v2", "cuModuleLoadData",
                         "cuModuleUnload", "cuModuleGetFunction", "cuLaunchKernel", "cuCtxSynchronize"}) {
                    a.bytes(s); a.bytes(std::string_view("\0", 1));
                }
            }
        }

        // ---- Helper: gpu_find_buf(rdi = handle) -> rax = &V048GpuBuf or 0 ----
        a.bind(gpu_find_buf);
        {
            const Asm::Label none = a.label();
            a.mov(rax, rdi);
            a.alu(Alu::And, rax, 0xFFFF);
            a.lea(rcx, M{rax, -1});
            cmp_j(rcx, int32_t(kV048GpuBufSlots), CC::AE, none);
            a.shl(rcx, 5);
            a.lea(rsi, fs(offsetof(S, gpu_bufs)));
            a.alu(Alu::Add, rsi, rcx);
            a.load(rcx, M{rsi, 0});
            zero_j(rcx, none);
            a.load(rcx, M{rsi, 8});
            a.inc(rcx);
            a.shl(rcx, kCapHandleGenShift);
            a.alu(Alu::Or, rcx, rax);
            a.alu(Alu::Cmp, rcx, rdi);
            a.jcc(CC::NE, none);
            a.mov(rax, rsi);
            a.ret();
            a.bind(none);
            a.imm(rax, 0);
            a.ret();
        }

        // ---- Helper: gpu_find_mod(rdi = handle) -> rax = &V048GpuMod or 0 ----
        a.bind(gpu_find_mod);
        {
            const Asm::Label none = a.label();
            a.mov(rax, rdi);
            a.alu(Alu::And, rax, 0xFFFF);
            a.lea(rcx, M{rax, -1});
            cmp_j(rcx, int32_t(kV048GpuModSlots), CC::AE, none);
            a.shl(rcx, 5);
            a.lea(rsi, fs(offsetof(S, gpu_mods)));
            a.alu(Alu::Add, rsi, rcx);
            a.load(rcx, M{rsi, 0});
            zero_j(rcx, none);
            a.load(rcx, M{rsi, 8});
            a.inc(rcx);
            a.shl(rcx, kCapHandleGenShift);
            a.alu(Alu::Or, rcx, rax);
            a.alu(Alu::Cmp, rcx, rdi);
            a.jcc(CC::NE, none);
            a.mov(rax, rsi);
            a.ret();
            a.bind(none);
            a.imm(rax, 0);
            a.ret();
        }

        // ---- Helper: gpu_unpack(rdi = packed, rsi = is_block) -> rax=total (>=1) or 0 on invalid, rcx=x, rdx=y, r8=z ----
        a.bind(gpu_unpack);
        {
            const Asm::Label y_ok = a.label(), z_ok = a.label(), is_blk = a.label(), u_bad = a.label();
            a.mov(rax, rdi);
            a.shr(rax, 60);
            a.test(rax, rax);
            a.jcc(CC::NE, u_bad);
            a.mov(rcx, rdi); a.alu(Alu::And, rcx, 0xFFFFF);
            zero_j(rcx, u_bad);
            a.mov(rdx, rdi); a.shr(rdx, 20); a.alu(Alu::And, rdx, 0xFFFFF);
            a.test(rdx, rdx); a.jcc(CC::NE, y_ok); a.imm(rdx, 1); a.bind(y_ok);
            a.mov(r8, rdi); a.shr(r8, 40); a.alu(Alu::And, r8, 0xFFFFF);
            a.test(r8, r8); a.jcc(CC::NE, z_ok); a.imm(r8, 1); a.bind(z_ok);
            cmp_j(r8, 64, CC::A, u_bad);
            a.test(rsi, rsi);
            a.jcc(CC::NE, is_blk);
            cmp_j(rcx, 65535, CC::A, u_bad);
            cmp_j(rdx, 65535, CC::A, u_bad);
            a.mov(rax, rcx); a.mul(rdx); a.mul(r8);
            a.imm(r9, uint64_t(1) << 20);
            a.alu(Alu::Cmp, rax, r9);
            a.jcc(CC::A, u_bad);
            a.ret();
            a.bind(is_blk);
            cmp_j(rcx, 1024, CC::A, u_bad);
            cmp_j(rdx, 1024, CC::A, u_bad);
            a.mov(rax, rcx); a.mul(rdx); a.mul(r8);
            cmp_j(rax, 1024, CC::A, u_bad);
            a.ret();
            a.bind(u_bad);
            a.imm(rax, 0);
            a.ret();
        }

        // ---- Helper: gpu_prep_args(rdi = Args, rsi = argc) -> rax: 0=ok, 1=invalid, 2=bad_handle, 3=check_buf_fail ----
        a.bind(gpu_prep_args);
        {
            const Asm::Label pa_lp = a.label(), pa_done = a.label(), pa_buf = a.label(),
                             pa_al_lp = a.label(), pa_al_ok = a.label(), pa_store = a.label(),
                             pa_err1 = a.label(), pa_err2 = a.label(), pa_err3 = a.label(), pa_ret = a.label();
            a.push(r12); a.push(r13); a.push(r14); a.push(r15);
            a.mov(r12, rdi);  // Args
            a.mov(r13, rsi);  // argc
            a.imm(r14, 0);    // i
            a.imm(r15, 0);    // seen_count
            a.bind(pa_lp);
            a.alu(Alu::Cmp, r14, r13);
            a.jcc(CC::AE, pa_done);
            a.mov(rax, r14);
            a.shl(rax, 4);
            a.load(rcx, M{r12, 0, rax, 1});             // rec[0] = kind_low | (byte_off << 8)
            a.load(rdx, M{r12, 8, rax, 1});             // rec[1] = val
            a.mov(r8, rcx); a.alu(Alu::And, r8, 0xFF);  // kind_low
            a.mov(r9, rcx); a.shr(r9, 8);               // byte_off
            cmp_j(r8, 5, CC::A, pa_err1);
            cmp_j(r8, 1, CC::E, pa_buf);
            cmp_j(r8, 2, CC::E, pa_buf);
            // scalar (0, 3, 4, 5)
            a.store(fs(offsetof(S, gpu_arg_vals), r14, 8), rdx);
            a.jmp(pa_store);
            a.bind(pa_buf);
            a.mov(rdi, rdx);
            a.push(r8); a.push(r9);
            a.call(gpu_find_buf);
            a.pop(r9); a.pop(r8);
            zero_j(rax, pa_err2);
            a.load(rcx, M{rax, 24});  // buf.size
            a.alu(Alu::Cmp, r9, rcx);
            a.jcc(CC::A, pa_err3);
            // aliasing check: same slot ptr & same byte_off with either rw
            a.imm(rcx, 0);
            a.bind(pa_al_lp);
            a.alu(Alu::Cmp, rcx, r15);
            a.jcc(CC::AE, pa_al_ok);
            {
                const Asm::Label nxt = a.label();
                a.load(r10, fs(offsetof(S, gpu_seen_slot), rcx, 8));
                a.alu(Alu::Cmp, r10, rax);
                a.jcc(CC::NE, nxt);
                a.load(r10, fs(offsetof(S, gpu_seen_off), rcx, 8));
                a.alu(Alu::Cmp, r10, r9);
                a.jcc(CC::NE, nxt);
                a.load(r10, fs(offsetof(S, gpu_seen_rw), rcx, 8));
                cmp_j(r8, 2, CC::E, pa_err1);
                a.test(r10, r10);
                a.jcc(CC::NE, pa_err1);
                a.bind(nxt);
            }
            a.inc(rcx);
            a.jmp(pa_al_lp);
            a.bind(pa_al_ok);
            a.store(fs(offsetof(S, gpu_seen_slot), r15, 8), rax);
            a.store(fs(offsetof(S, gpu_seen_off), r15, 8), r9);
            a.imm(rcx, 0); a.imm(rdx, 1);
            a.alu(Alu::Cmp, r8, 2);
            a.cmov(CC::E, rcx, rdx);
            a.store(fs(offsetof(S, gpu_seen_rw), r15, 8), rcx);
            a.inc(r15);
            a.load(rdx, M{rax, 16});  // buf.ptr
            a.alu(Alu::Add, rdx, r9); // + byte_off
            a.store(fs(offsetof(S, gpu_arg_vals), r14, 8), rdx);
            a.bind(pa_store);
            a.lea(rax, fs(offsetof(S, gpu_arg_vals), r14, 8));
            a.store(fs(offsetof(S, gpu_arg_ptrs), r14, 8), rax);
            a.inc(r14);
            a.jmp(pa_lp);
            a.bind(pa_done);
            a.imm(rax, 0);
            a.jmp(pa_ret);
            a.bind(pa_err1);
            a.imm(rax, 1);
            a.jmp(pa_ret);
            a.bind(pa_err2);
            a.imm(rax, 2);
            a.jmp(pa_ret);
            a.bind(pa_err3);
            a.imm(rax, 3);
            a.bind(pa_ret);
            a.pop(r15); a.pop(r14); a.pop(r13); a.pop(r12);
            a.ret();
        }

        // ---- Helper: gpu_ptx_gate(rdi = ptx_ptr, rsi = ptx_len) -> rax = 1 if valid & hazard-free else 0 ----
        // Also extracts NUL-terminated .entry <ident> into S::gpu_entry.
        a.bind(gpu_ptx_gate);
        {
            const Asm::Label pg_find = a.label(), pg_fail = a.label(), pg_ok = a.label(),
                             s_ver = a.label(), s_tgt = a.label(), s_ent = a.label(),
                             s_trap = a.label(), s_brk = a.label(), s_exit = a.label(),
                             s_vpf = a.label(), s_asf = a.label(),
                             ws_lp = a.label(), ws_inc = a.label(), ws_end = a.label(),
                             id_lp = a.label(), id_done = a.label();
            a.push(r12); a.push(r13); a.push(r14); a.push(r15);
            a.mov(r12, rdi);  // ptx
            a.mov(r13, rsi);  // len
            // Require .version, .target, .entry
            a.lea(r8, s_ver); a.imm(r9, 8); a.call(pg_find); cmp_j(rax, -1, CC::E, pg_fail);
            a.lea(r8, s_tgt); a.imm(r9, 7); a.call(pg_find); cmp_j(rax, -1, CC::E, pg_fail);
            a.lea(r8, s_ent); a.imm(r9, 6); a.call(pg_find); cmp_j(rax, -1, CC::E, pg_fail);
            a.mov(r14, rax);
            a.alu(Alu::Add, r14, 6);  // pos right after ".entry"
            // Reject forbidden hazards
            a.lea(r8, s_trap); a.imm(r9, 5); a.call(pg_find); cmp_j(rax, -1, CC::NE, pg_fail);
            a.lea(r8, s_brk);  a.imm(r9, 6); a.call(pg_find); cmp_j(rax, -1, CC::NE, pg_fail);
            a.lea(r8, s_exit); a.imm(r9, 5); a.call(pg_find); cmp_j(rax, -1, CC::NE, pg_fail);
            a.lea(r8, s_vpf);  a.imm(r9, 7); a.call(pg_find); cmp_j(rax, -1, CC::NE, pg_fail);
            a.lea(r8, s_asf);  a.imm(r9, 12); a.call(pg_find); cmp_j(rax, -1, CC::NE, pg_fail);
            // Skip whitespace after ".entry"
            a.bind(ws_lp);
            a.alu(Alu::Cmp, r14, r13);
            a.jcc(CC::AE, pg_fail);
            a.load8(rax, M{r12, 0, r14, 1});
            cmp_j(rax, ' ', CC::E, ws_inc);
            cmp_j(rax, '\t', CC::E, ws_inc);
            cmp_j(rax, '\r', CC::E, ws_inc);
            cmp_j(rax, '\n', CC::E, ws_inc);
            a.jmp(ws_end);
            a.bind(ws_inc);
            a.inc(r14);
            a.jmp(ws_lp);
            a.bind(ws_end);
            // Copy entry identifier [A-Za-z0-9_$] into S::gpu_entry
            a.imm(r15, 0);
            a.bind(id_lp);
            a.alu(Alu::Cmp, r14, r13);
            a.jcc(CC::AE, id_done);
            cmp_j(r15, 255, CC::AE, id_done);
            a.load8(rax, M{r12, 0, r14, 1});
            cmp_j(rax, '(', CC::E, id_done);
            cmp_j(rax, ' ', CC::LE, id_done);
            a.store8(fs(offsetof(S, gpu_entry), r15, 1), rax);
            a.inc(r14);
            a.inc(r15);
            a.jmp(id_lp);
            a.bind(id_done);
            zero_j(r15, pg_fail);
            a.imm(rax, 0);
            a.store8(fs(offsetof(S, gpu_entry), r15, 1), rax);
            a.bind(pg_ok);
            a.imm(rax, 1);
            a.pop(r15); a.pop(r14); a.pop(r13); a.pop(r12);
            a.ret();
            a.bind(pg_fail);
            a.imm(rax, 0);
            a.pop(r15); a.pop(r14); a.pop(r13); a.pop(r12);
            a.ret();
            // pg_find(r12=hay, r13=hlen, r8=needle, r9=nlen > 0) -> rax = index or -1
            a.bind(pg_find);
            {
                const Asm::Label flp = a.label(), ilp = a.label(), fmiss = a.label(), fnf = a.label();
                a.alu(Alu::Cmp, r13, r9);
                a.jcc(CC::B, fnf);
                a.mov(rcx, r13);
                a.alu(Alu::Sub, rcx, r9);
                a.imm(rax, 0);
                a.bind(flp);
                a.alu(Alu::Cmp, rax, rcx);
                a.jcc(CC::A, fnf);
                a.imm(rdx, 0);
                a.bind(ilp);
                a.mov(r10, rax);
                a.alu(Alu::Add, r10, rdx);
                a.load8(r10, M{r12, 0, r10, 1});
                a.load8(r11, M{r8, 0, rdx, 1});
                a.alu(Alu::Cmp, r10, r11);
                a.jcc(CC::NE, fmiss);
                a.inc(rdx);
                a.alu(Alu::Cmp, rdx, r9);
                a.jcc(CC::B, ilp);
                a.ret();  // found at rax
                a.bind(fmiss);
                a.inc(rax);
                a.jmp(flp);
                a.bind(fnf);
                a.imm(rax, UINT64_MAX);
                a.ret();
            }
            a.bind(s_ver); a.bytes(std::string_view(".version", 8));
            a.bind(s_tgt); a.bytes(std::string_view(".target", 7));
            a.bind(s_ent); a.bytes(std::string_view(".entry", 6));
            a.bind(s_trap); a.bytes(std::string_view("trap;", 5));
            a.bind(s_brk); a.bytes(std::string_view("brkpt;", 6));
            a.bind(s_exit); a.bytes(std::string_view("exit;", 5));
            a.bind(s_vpf); a.bytes(std::string_view("vprintf", 7));
            a.bind(s_asf); a.bytes(std::string_view("__assertfail", 12));
        }
    }

    // ---- exit paths & helpers ---------------------------------------------------------------------------------------
    a.bind(done);
    a.imm(rax, 0);
    a.bind(leave);
    a.imm(rcx, 0);
    a.jmp(out);
    for (uint32_t k = 0; k < kCapErrKindCount; ++k) {
        if (!fail_used[k]) continue;
        a.bind(fail_k[k]);
        a.imm(rcx, cap_err_pack(k, 0));
        a.jmp(record);
    }
    a.bind(record);
    a.imm(rax, UINT64_MAX);
    a.bind(out);
    a.store(xs(offsetof(ExtState, last_error)), rcx);
    a.alu(Alu::Add, rsp, kFrame);
    for (size_t i = std::size(kSaved); i-- > 0;) a.pop(kSaved[i]);
    a.ret();

    emit_bounds(a, cfg, bounds, kFrame);

    // find_lib(rdi = handle) -> rax = &V048Lib or 0
    a.bind(find_lib);
    {
        const Asm::Label none = a.label();
        a.mov(rax, rdi);
        a.alu(Alu::And, rax, 0xFFFF);
        a.lea(rcx, M{rax, -1});
        cmp_j(rcx, int32_t(kV048LibSlots), CC::AE, none);
        a.shl(rcx, 5);  // sizeof(V048Lib) == 32
        a.lea(rsi, fs(offsetof(S, libs)));
        a.alu(Alu::Add, rsi, rcx);
        a.load(rcx, M{rsi, 0});
        zero_j(rcx, none);
        a.load(rcx, M{rsi, 8});
        a.inc(rcx);
        a.shl(rcx, kCapHandleGenShift);
        a.alu(Alu::Or, rcx, rax);
        a.alu(Alu::Cmp, rcx, rdi);
        a.jcc(CC::NE, none);
        a.mov(rax, rsi);
        a.ret();
        a.bind(none);
        a.imm(rax, 0);
        a.ret();
    }

    // find_sym(rdi = handle) -> rax = &V048Sym or 0
    a.bind(find_sym);
    {
        const Asm::Label none = a.label();
        a.mov(rax, rdi);
        a.alu(Alu::And, rax, 0xFFFF);
        a.lea(rcx, M{rax, -1});
        cmp_j(rcx, int32_t(kV048SymSlots), CC::AE, none);
        a.shl(rcx, 6);  // sizeof(V048Sym) == 64
        a.lea(rsi, fs(offsetof(S, syms)));
        a.alu(Alu::Add, rsi, rcx);
        a.load(rcx, M{rsi, 0});
        zero_j(rcx, none);
        a.load(rcx, M{rsi, 8});
        a.inc(rcx);
        a.shl(rcx, kCapHandleGenShift);
        a.alu(Alu::Or, rcx, rax);
        a.alu(Alu::Cmp, rcx, rdi);
        a.jcc(CC::NE, none);
        a.mov(rax, rsi);
        a.ret();
        a.bind(none);
        a.imm(rax, 0);
        a.ret();
    }
}
#endif  // JOT_GENESIS_ONLY: operations 64..71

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
    const Asm::Label body = a.label(), dispatch = a.label();
    emit_start(a, os, cfg, body, dispatch, slot_offset);
    T.start_size = a.b.size();
    if (cfg.uses_cap_gate) {
        a.align(16);
        a.bind(dispatch);
        T.dispatch_off = a.b.size();
#ifndef JOT_GENESIS_ONLY
        if (cfg.ext_ops_v048 != 0) {  // v0.4.8 / v0.5.0: standalone zero-libc dynamic FFI (103..110) + self_exe_path (111)
            const Asm::Label next = a.label();
            emit_dispatch_v048(a, os, cfg, next, body);
            a.align(16);
            a.bind(next);
        }
        if (cfg.ext_ops_v038 != 0) {  // v0.3.8: standalone zero-libc cap.win_* (72..76: Win32 GDI / Linux FB & Audio)
            const Asm::Label next = a.label();
            emit_dispatch_v038(a, os, cfg, next);
            a.align(16);
            a.bind(next);
        }
        if (cfg.ext_ops_v033 != 0) {  // v0.3.3: standalone zero-libc cap.io_ring_* (94..101: io_uring / IOCP)
            const Asm::Label next = a.label();
            emit_dispatch_v033(a, os, cfg, next);
            a.align(16);
            a.bind(next);
        }
        if (cfg.ext_ops_v016 != 0) {  // v0.1.6: standalone zero-libc cap.mmap_* (77..80) + cap.atomic_* (81..82)
            const Asm::Label next = a.label();
            emit_dispatch_v016(a, os, cfg, next);
            a.align(16);
            a.bind(next);
        }
        if (cfg.ext_ops_hi != 0) {  // Phase 4.10C: the gate enters the dispatcher of the operations 64..71 in front of it
            const Asm::Label base = a.label();
            emit_dispatch_hi(a, os, cfg, base);
            a.align(16);
            a.bind(base);
        }
#endif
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

#ifndef JOT_GENESIS_ONLY
// =====================================================================================================================
// Phase 4.2.5: the AArch64 Linux runtime of a standalone ARM64 executable (--arch arm64 --format elf-exe)
// =====================================================================================================================
// Pure @cap.grant(none) units only: the body has no capability gate, so the runtime is _start, which provisions the unit's
// memory, and __jot_cap_dispatch, the ONE place in the image that holds an `svc #0`. The verified body itself never
// contains svc / hvc / smc (the ARM64 Minimal TCB rejects them); it is copied byte-identically, 64-byte aligned.
//
// ---- _start (the initial sp is 16-byte aligned; argc / argv / envp are not consulted) -------------------------------------
//   1. every region_mut parameter r (at most 8): x19+r = mmap(0, align_up(bytes, kGuard) + 2 * kGuard, PROT_NONE,
//      MAP_PRIVATE|MAP_ANONYMOUS, -1, 0) + kGuard, then mprotect(x19+r, align_up(bytes, kGuard), PROT_READ|PROT_WRITE): zeroed
//      bytes with an inaccessible guard on both sides. kGuard is 64 KiB, a whole number of pages for every AArch64 page size.
//      A failed mmap / mprotect exits with status 126.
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
inline constexpr uint64_t kGuard = 0x10000;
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
        const uint64_t alloc = (cfg.regions[r].bytes + kGuard - 1) & ~uint64_t(kGuard - 1);
        a.movz(0, 0, 0);
        a.mov_imm(1, alloc + 2 * kGuard);
        a.movz(2, 0, 0);     // PROT_NONE
        a.movz(3, 0x22, 0);  // MAP_PRIVATE | MAP_ANONYMOUS
        a.movn(4, 0);        // fd = -1
        a.movz(5, 0, 0);
        a.movz(8, uint16_t(kSysMmap), 0);
        call_dispatch();
        a.cmn_4095(0);
        to_fail.push_back(a.bcond(2));  // b.hs fail: -4095 <= x0 <= -1
        a.mov_imm(1, kGuard);
        a.add(0, 0, 1);
        a.mov(unsigned(19 + r), 0);
        a.mov_imm(1, alloc);
        a.movz(2, 3, 0);     // PROT_READ | PROT_WRITE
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
#endif  // JOT_GENESIS_ONLY: ARM64 runtime

}  // namespace jot::aot::exe
