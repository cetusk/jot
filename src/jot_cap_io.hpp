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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace jot {

static_assert(kCapStdio == 1u && kCapFsRead == 2u && kCapFsWrite == 4u && kCapClock == 8u && kCapArgs == 16u &&
                  kCapWatchdog == 32u && kIoCapsMask == 31u,
              "PHASE_2_4_SPEC capability bit assignment");
static_assert(kOpStdioWrite == 1 && kOpStdioRead == 2 && kOpFsRead == 3 && kOpFsWrite == 4 && kOpClockNs == 5 && kOpArgsCopy == 6 &&
                  kOpArgsCount == 7 && kOpFsWriteExec == 8,
              "PHASE_2_4_SPEC / PHASE_S2_SPEC capability operation ids");

inline constexpr uint64_t kCapFailure = std::numeric_limits<uint64_t>::max();

// Host-side grant: the runtime effective mask is contract.granted_caps & allowed_caps, and
// ffi_call_wave_supervised refuses a unit that needs a capability the host did not allow.
struct CapPolicy {
    uint32_t allowed_caps = 0;
    std::filesystem::path fs_sandbox_root;  // required by fs_read / fs_write (empty: every file op is denied)
    uint64_t max_io_ops = 1024;
    uint64_t max_io_bytes = 1ULL << 20;
    bool capture_stdio = false;             // true: stdout -> CapTelemetry::stdout_captured, stdin <- stdin_data
    std::string stdin_data;
    std::vector<std::string> cli_args;      // cap.args_copy(idx, ...), cap.args_count()
};

struct CapTelemetry {
    uint64_t io_ops = 0;
    uint64_t io_bytes = 0;
    std::string stdout_captured;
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
struct CapContext {
    const CapPolicy* policy = nullptr;
    uint32_t effective_caps = 0;               // contract.granted_caps & policy.allowed_caps
    CapTelemetry telemetry;
    SupervisoryWatchdog* watchdog = nullptr;   // QuotaExceeded trips it
    const abi::KernelCtx* ctx = nullptr;       // the one KernelCtx this context serves
    std::array<abi::KernelCtx::RegionBound, abi::kKernelCtxMaxRegions> regions{};  // host copy (authoritative)
    uint32_t region_count = 0;
    size_t stdin_pos = 0;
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
    if (op_id < kCapOpMin || op_id > kCapOpMax || need == kCapNone || (need & c.effective_caps) == 0) {
        return fail(c, "cap.permission_denied");
    }
    // ---- 3. operation quota --------------------------------------------------------------------
    if (c.telemetry.io_ops >= P.max_io_ops) {
        if (c.watchdog) c.watchdog->trip_quota();
        return fail(c, "cap.quota_exceeded");
    }
    ++c.telemetry.io_ops;
    const uint64_t a0 = ctx->cap_args[0], a1 = ctx->cap_args[1], a2 = ctx->cap_args[2], a3 = ctx->cap_args[3];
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
