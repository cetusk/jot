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
//      was not granted is not even emitted)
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

struct ExeConfig {
    uint32_t granted_caps = 0;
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
};

// Read-only constants of the dispatcher (placed in .rodata / .rdata by the emitter).
struct ExeConst {
    uint64_t allowed_ops = 0;   // bit permission_op(op_id) set: the operation's capability was granted
    uint64_t granted_caps = 0;  // CapBit mask
    uint64_t max_io_ops = kMaxIoOps;
    uint64_t max_io_bytes = kMaxIoBytes;
};
static_assert(sizeof(ExeConst) == 32);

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

// ---- kernel32.dll imports (IAT slot order) -------------------------------------------------------------------------------
enum Import : uint32_t {
    kExitProcess, kVirtualAlloc, kGetStdHandle, kWriteFile, kReadFile, kCreateFileA, kCloseHandle, kGetCommandLineA,
    kQueryPerformanceCounter, kQueryPerformanceFrequency, kImportCount
};
inline constexpr std::array<std::string_view, kImportCount> kWinImports = {
    "ExitProcess", "VirtualAlloc", "GetStdHandle", "WriteFile", "ReadFile", "CreateFileA", "CloseHandle", "GetCommandLineA",
    "QueryPerformanceCounter", "QueryPerformanceFrequency"};

// =====================================================================================================================
// mini assembler
// =====================================================================================================================
enum Reg : int { rax = 0, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15 };
enum class Alu : uint8_t { Add = 0, Or = 1, And = 4, Sub = 5, Xor = 6, Cmp = 7 };
enum class CC : uint8_t { B = 2, AE = 3, E = 4, NE = 5, BE = 6, A = 7, S = 8, LE = 14 };
enum class Sym : uint8_t { Ro, Data, Iat };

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
    void call_iat(Import i) {                                         // call qword ptr [rip + IAT[i]]
        u8(0xFF);
        u8(0x15);
        fix(Sym::Iat, uint32_t(i) * 8);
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

// ---- field addresses relative to rbx = &standalone data block ---------------------------------------------------------------
inline constexpr int32_t kCapCtxAt = int32_t(offsetof(abi::KernelCtx, cap_ctx));
inline constexpr int32_t kCapArgsAt = int32_t(offsetof(abi::KernelCtx, cap_args));
inline constexpr int32_t kBoundsAt = int32_t(offsetof(abi::KernelCtx, region_bounds));
inline constexpr int32_t kCountAt = int32_t(offsetof(abi::KernelCtx, region_count));
inline constexpr int32_t kArgAt = int32_t(offsetof(abi::KernelCtx, arg));
inline M st(size_t field, int index = -1, int scale = 8) { return M{rbx, int32_t(kStateAt + field), index, scale}; }

// =====================================================================================================================
// __jot_cap_dispatch
// =====================================================================================================================
// Frame (both systems): 8 pushes + sub rsp, 72 => rsp % 16 == 0 at every call:
//   [rsp + 0, 32) callee shadow space   [rsp + 32, 56) stack arguments 5..7   [rsp + 56, 72) two local qwords
// Registers: rbx = &data block, ebp = op id, then the OS handle / fd, r12..r15 = cap_args[0..3] (each read once).
inline void emit_dispatch(Asm& a, Os os, const ExeConfig& cfg) {
    static constexpr Reg kSaved[8] = {rbx, rbp, rsi, rdi, r12, r13, r14, r15};
    constexpr int32_t kFrame = 72, kLocal0 = 56, kLocal1 = 64;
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

    // 2. op_id in 1..8 and granted
    a.lea(rax, M{rbp, -int32_t(kCapOpMin)});
    a.alu(Alu::Cmp, rax, int32_t(kCapOpMax - kCapOpMin));
    a.jcc(CC::A, fail);
    a.lea(r11, Sym::Ro, cfg.ro_const);
    a.mov(rax, rbp);  // permission_op(op_id); an S2 operation that was not granted keeps its own, always clear, bit
    for (uint32_t op = kCapOpMin; op <= kCapOpMax; ++op) {
        if (permission_op(op) == op || !granted(op)) continue;
        a.imm(rcx, permission_op(op));
        a.alu(Alu::Cmp, rbp, int32_t(op));
        a.cmov(CC::E, rax, rcx);
    }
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
    if (granted(kOpFsRead) || granted(kOpFsWrite)) {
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
    a.lea(rdi, M{rbx, int32_t(kTokensAt)});             // next free token byte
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
        a.store(M{rbx, kArgAt + 8 * int32_t(R.arg)}, r13);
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
        a.store(M{rbx, kArgAt + 8 * int32_t(s.arg)}, rax);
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
        if (arg >= 0) a.load(r, M{rbx, kArgAt + 8 * int32_t(arg)});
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
        emit_dispatch(a, os, cfg);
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
