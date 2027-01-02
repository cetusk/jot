// jot_wave_compiler.hpp -- generic L2 @wave SSA compiler (UNTRUSTED; namespace jot)
//
// `@silicon { uop.lower(wave_ssa) }` units are compiled from their @wave SSA statements --
// no per-kernel template exists. Change an op (fadd -> fsub), the unroll factor, the operand
// order of fmin/fmax, or write a brand-new kernel, and this compiler lowers exactly that
// graph. Like the template encoder, everything produced here is re-decoded by the Minimal
// TCB: a compiler bug can only cause a rejection, never the execution of unverified bytes.
//
// Pipeline
//   1. parse      @axiom signature (params, region element types, sealed index<X> domains),
//                 abi.reg_graph (in/out/clobber register file), @wave SSA (typed, scoped,
//                 structured wave.for loops with iter/yield, single-assignment names)
//   2. lower      SSA -> MIR over virtual registers (two classes: 64-bit GPR, YMM/XMM):
//                 * innermost wave.for: pointer strength reduction (one cursor per region,
//                   [cursor + disp8] addressing, `dec cnt; jnz` macro-fused latch), U-times
//                   unrolled main loop + 1x cleanup loop; under fp.mode(bounded_reassoc)
//                   accumulator iter values (fadd / ffma chains) are split into U partial
//                   sums and tree-combined; under strict_ieee they stay one serial chain
//                 * outer wave.for: indexed [base + iv*es] addressing, `cmp iv, lim; jb`
//                 * cursor continuation: after a loop whose trip range is provably a multiple
//                   of its step, region[ub + c] is addressed from the final cursor
//                 * single-use load folding into fadd/fsub/fmul/fmin/fmax/ffma/select
//                 * vgatherdps: dst zeroed (inactive lanes = 0.0), mask copied into a fresh
//                   register (the gather clobbers it; all-true masks are re-materialized by
//                   vpcmpeqd before each gather) and the (dst, index, mask) 3-clique
//   3. allocate   liveness over the MIR CFG, exact interference bitsets (uint64_t adj[64]
//                 per register class), copy coalescing (iter / wave.yield / two-address
//                 ties; aggressive, then Briggs-conservative), exact DSATUR coloring with
//                 backtracking over the registers declared in abi.reg_graph (Win64
//                 volatiles only: 7 GPR + 6 YMM). Zero stack spills: when the graph is not
//                 colorable, a rematerializable value (parameter in the immutable
//                 KernelCtx, splat of a parameter, iota from rodata, constant) is split and
//                 re-loaded next to its uses or once in a loop preheader -- whichever candidate
//                 costs least under loop-weighted execution frequencies (relieve()).
//   4. emit       through the shared Asm/CodeBuffer, with a Silicon Provenance Map entry
//                 (exact @wave SSA statement + @axiom obligation) for every instruction.
//
// Phase 2.1 type system (src/jot_types.hpp): exact-width scalars (bool, i8..i64, u8..u64, f32,
// f64), v<8,f32> / v<4,f64> / v<8,i32|u32> / v<4,i64|u64>, mask<8> / mask<4>, and regions over
// any scalar, index<R>, csr_ptr<NNZ> or a verified @type struct / enum (element sizes such as 12
// or 16 bytes are strength-reduced to a cursor; no imul inside a leaf loop). Integer values live
// in 64-bit GPRs normalized to their width (unsigned / bool zero-extended, signed sign-extended),
// so one 64-bit compare orders every width; ops that can break the invariant (iadd / imul /
// shifts / bswap / casts) re-normalize with movzx / movsx / mov r32 / movsxd. Variable shift
// counts are precolored to rcx (cl) and reduced modulo the width; ctz / clz of a zero w-bit
// value return w. Float compares are ordered (vucomis + seta / setae; eq = ZF & !PF, ne = !ZF |
// PF); select.scalar is cmov (integers) or a 64-bit-lane vblendvpd (f32 / f64; a +0.0 third operand: vandpd).
//
// Opt-B (generic codegen quality; every unit, no IR change):
//   * a compare whose readers only branch or select is never materialized: it is fused with the jcc / cmovcc of
//     each reader (lazy() / branch() / select_into()); bool bit.and / bit.or / not trees short-circuit
//   * `%k = wave.if (%c1) { .. yield(%c2) } wave.else { yield(false) } ; wave.cond(%k)` exits on !%c1 or !%c2
//   * a wave.if inside a loop whose arms are <= 3 pure integer operations is if-converted to cmp ; cmovcc
//   * iadd / isub imm are three-address lea; loads, adds and logic of a straight-line run are shared (cse_)
//   * scalar FP parameters, constants and sign masks read inside a loop are loaded once at entry
//   * post-allocation peephole(): xor r, r for 0 where the flags are dead, test for cmp 0, imm32 moves,
//     redundant KernelCtx / spill-slot reloads and re-tests removed
//
// Phase 2.2 (docs/PHASE_2_2_SPEC.md):
//   * structured control flow: wave.if / wave.else (cmp; jcc or test; jz), wave.switch (cmp r, imm; je chains, zero
//     jump tables), wave.while with a hardware step-budget counter (proof.terminates(max_steps = ..)):
//     the loop exits when the budget is exhausted or wave.cond is false; the budget is decremented on
//     every backedge after the parallel copy of wave.yield into the iter values
//   * #DE-free division: udiv / urem / sdiv / srem.checked lower to one DivGuard pseudo-instruction that
//     emits exactly the TCB's canonical guard idiom (Asm::div_guarded / idiv_guarded) and yields the
//     fallback operand on a zero divisor or INT_MIN / -1
//   * spill-frame units (abi.spill_frame(auto, max_scratch=K) or the explicit form): the allocator adds
//     the Win64 callee-saved GPRs (rbx, rsi, rdi, rbp, r12..r15) and xmm6..xmm15, spills to typed
//     [rsp + disp] scratch slots (8 B GPR / scalar f32 / f64, 32 B unaligned vmovups YMM) and emits the
//     minimal canonical prologue / epilogue. Units without a frame use the volatile registers only and
//     never spill.
//   * @module: the entry @unit at offset 0 and every @fn (64-byte aligned, canonical nop padding) in one
//     buffer; call.direct is `call rel32` with the internal convention: k-th GPR-class argument (integer,
//     bool, region pointer) in rcx, rdx, r8, r9; k-th f32 / f64 argument in xmm0..xmm3; result in rax /
//     xmm0. Values live across a call are kept in callee-saved registers (scalars) or scratch slots
//     (256-bit values: the callee's vzeroupper clears every upper lane). compile_wave_unit() returns the
//     FunctionSpan list certify_unit() verifies.
//
// Phase 2.4 (docs/PHASE_2_4_SPEC.md): capability-gated I/O and cooperative watchdog polling.
//   * every cap.<op>(...) needs its capability in @cap.grant(...) (the compiler refuses to emit an ungranted
//     operation; the TCB independently re-proves every gate call site: cap.ungranted_op)
//   * I/O operations (stdio_write / stdio_read / fs_read / fs_write / clock_ns / args_copy) store their arguments
//     to KernelCtx::cap_args[0..3] ([ctx + 80 + 8*i]: region base pointers, u64 lengths / indices), set
//     rdx = &KernelCtx, and lower to `mov ecx, <CapOpId>; call rel32 __jot_cap_gate` (result in rax). The call
//     is modeled exactly like call.direct: it clobbers every Win64 volatile GPR, xmm0..5 and every upper ymm
//     lane, so values live across it stay in callee-saved registers or [rsp + disp] scratch slots, and the
//     spill frame keeps rsp 16-byte aligned at the call. The canonical 24-byte __jot_cap_gate
//     (emit_cap_gate_stub) is appended as the final 64-byte-aligned span of the buffer.
//   * %stop:bool = cap.watchdog_poll() is a pure load: mov r, [ctx + 64]; mov r, [r]; test; setne; movzx --
//     no call, no syscall: it works in zero-spill leaf units and spill-frame units alike.
//   * inside a @module whose @fn helpers use cap.* operations, the KernelCtx pointer travels as a hidden
//     argument in r10 on every call.direct (r10 must be declared in abi.reg_graph).
#pragma once

#include "jot_inline.hpp"  // Phase 4.5: deterministic @fn inlining (shared with the hybrid verifier's unit model)
#include "jot_tcb.hpp"  // FunctionSpan, spill-frame / call-graph IR helpers (the TCB never includes this file)
#include "jot_types.hpp"
#include "jot_x64_encoder.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace jot {
namespace wave {

using x64::Cond;

struct CompileError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

[[noreturn]] inline void fail(std::string msg) { throw CompileError(std::move(msg)); }

// =====================================================================================
// small text helpers (the compiler does not depend on the TCB's parser)
// =====================================================================================
inline std::string_view trim(std::string_view s) {
    while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
    while (!s.empty() && s.back() == ' ') s.remove_suffix(1);
    return s;
}

// Top-level comma split; parentheses always nest, angle brackets only when `angles`.
inline std::vector<std::string> split_top(std::string_view s, bool angles) {
    std::vector<std::string> out;
    int depth = 0;
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '(' || c == '[' || (angles && c == '<')) ++depth;
        else if (c == ')' || c == ']' || (angles && c == '>')) --depth;
        else if (c == ',' && depth == 0) {
            out.emplace_back(trim(s.substr(start, i - start)));
            start = i + 1;
        }
    }
    const std::string_view last = trim(s.substr(start));
    if (!last.empty() || !out.empty()) out.emplace_back(last);
    return out;
}

// "name(args)" -> (name, args). The whole text must be exactly one call.
inline std::optional<std::pair<std::string, std::vector<std::string>>> split_call(std::string_view s, bool angles) {
    s = trim(s);
    size_t open = std::string_view::npos;
    int adepth = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '<') ++adepth;
        if (s[i] == '>') --adepth;
        if (s[i] == '(' && adepth == 0) {
            open = i;
            break;
        }
    }
    if (open == std::string_view::npos || s.back() != ')') return std::nullopt;
    int depth = 0;
    for (size_t i = open; i < s.size(); ++i) {
        if (s[i] == '(') ++depth;
        if (s[i] == ')' && --depth == 0 && i + 1 != s.size()) return std::nullopt;
    }
    if (depth != 0) return std::nullopt;
    return std::pair{std::string(trim(s.substr(0, open))), split_top(s.substr(open + 1, s.size() - open - 2), angles)};
}

inline std::optional<int64_t> parse_int(std::string_view s) {
    s = trim(s);
    if (s.empty()) return std::nullopt;
    int64_t v = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec != std::errc() || r.ptr != s.data() + s.size()) return std::nullopt;
    return v;
}

inline bool is_ident(std::string_view s) {
    if (s.empty() || !((s[0] >= 'a' && s[0] <= 'z') || (s[0] >= 'A' && s[0] <= 'Z') || s[0] == '_')) return false;
    return std::all_of(s.begin(), s.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    });
}

inline std::optional<int> gpr_index(std::string_view t) {
    static constexpr std::string_view k[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                               "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};
    for (int i = 0; i < 16; ++i) {
        if (t == k[i]) return i;
    }
    return std::nullopt;
}

inline std::optional<int> vec_index(std::string_view t) {
    if ((t.starts_with("xmm") || t.starts_with("ymm") || t.starts_with("zmm")) && t.size() > 3) {
        if (auto n = parse_int(t.substr(3)); n && *n >= 0 && *n < 16) return int(*n);
    }
    return std::nullopt;
}

// =====================================================================================
// 1. SSA program
// =====================================================================================
// Value types. Integer scalars (and bool) live in a 64-bit GPR in NORMALIZED form: unsigned
// types and bool zero-extended, signed types sign-extended from their exact width; every
// operation that can leave stray high bits re-normalizes its result. f32 / f64 live in the
// low lane of an XMM register; SIMD values and masks occupy one YMM register.
enum class Ty : uint8_t {
    U64, F32, VF32, VU32, Mask,  // Phase 1
    Bool, I8, I16, I32, I64, U8, U16, U32, F64, V4F64, V8I32, V4I64, V4U64, Mask4,  // Phase 2.1
    V16F32, V8F64,  // v0.5.4 (M-3): AVX-512F 512-bit ZMM vectors
};

inline const char* ty_name(Ty t) {
    switch (t) {
        case Ty::U64: return "u64";
        case Ty::F32: return "f32";
        case Ty::VF32: return "v<8,f32>";
        case Ty::VU32: return "v<8,u32>";
        case Ty::Mask: return "mask<8>";
        case Ty::Bool: return "bool";
        case Ty::I8: return "i8";
        case Ty::I16: return "i16";
        case Ty::I32: return "i32";
        case Ty::I64: return "i64";
        case Ty::U8: return "u8";
        case Ty::U16: return "u16";
        case Ty::U32: return "u32";
        case Ty::F64: return "f64";
        case Ty::V4F64: return "v<4,f64>";
        case Ty::V8I32: return "v<8,i32>";
        case Ty::V4I64: return "v<4,i64>";
        case Ty::V4U64: return "v<4,u64>";
        case Ty::Mask4: return "mask<4>";
        case Ty::V16F32: return "v<16,f32>";
        case Ty::V8F64: return "v<8,f64>";
    }
    return "?";
}

// Phase 4.3: the internal @fn convention takes up to 12 parameters. The k-th GPR-class argument travels in
// kFnArgGpr[k] (Win64 argument registers first, then r11 and the callee-saved registers, r10 stays reserved for the
// hidden &KernelCtx of cap.* modules), the k-th f32 / f64 argument in xmm<k>. A callee-saved argument register is
// written by the caller (whose frame saves it) and saved / restored by the callee's canonical prologue / epilogue
// like any other non-volatile register it uses, so it is unchanged across the call -- no rsp-relative argument area,
// no address of the frame ever escapes (the Minimal TCB's abi.spill_rsp discipline is untouched).
inline constexpr size_t kFnMaxParams = 12;
inline constexpr int kFnArgGpr[kFnMaxParams] = {x64::RCX, x64::RDX, x64::R8,  x64::R9,  x64::R11, x64::RSI,
                                                x64::RDI, x64::RBX, x64::R12, x64::R13, x64::R14, x64::R15};
inline constexpr Ty kAllTys[] = {Ty::U64,  Ty::F32, Ty::VF32, Ty::VU32, Ty::Mask,  Ty::Bool,  Ty::I8,    Ty::I16,   Ty::I32,  Ty::I64,
                                 Ty::U8,   Ty::U16, Ty::U32,  Ty::F64,  Ty::V4F64, Ty::V8I32, Ty::V4I64, Ty::V4U64, Ty::Mask4,
                                 Ty::V16F32, Ty::V8F64};

inline std::optional<Ty> parse_ty(std::string_view s) {
    s = trim(s);
    for (Ty t : kAllTys) {
        if (s == ty_name(t)) return t;
    }
    return std::nullopt;
}

inline bool is_int(Ty t) {
    switch (t) {
        case Ty::U64: case Ty::I8: case Ty::I16: case Ty::I32: case Ty::I64: case Ty::U8: case Ty::U16: case Ty::U32: return true;
        default: return false;
    }
}
inline bool is_gpr_ty(Ty t) { return is_int(t) || t == Ty::Bool; }
inline bool vec_class(Ty t) { return !is_gpr_ty(t); }
inline bool is_signed(Ty t) { return t == Ty::I8 || t == Ty::I16 || t == Ty::I32 || t == Ty::I64; }
inline bool is_unsigned(Ty t) { return t == Ty::U8 || t == Ty::U16 || t == Ty::U32 || t == Ty::U64; }
inline unsigned int_bits(Ty t) {
    switch (t) {
        case Ty::Bool: case Ty::I8: case Ty::U8: return 8;
        case Ty::I16: case Ty::U16: return 16;
        case Ty::I32: case Ty::U32: return 32;
        default: return 64;
    }
}
inline bool is_fscalar(Ty t) { return t == Ty::F32 || t == Ty::F64; }
inline bool is_zmm(Ty t) { return t == Ty::V16F32 || t == Ty::V8F64; }
inline bool is_fvec(Ty t) { return t == Ty::VF32 || t == Ty::V4F64 || t == Ty::V16F32 || t == Ty::V8F64; }
inline bool is_float(Ty t) { return is_fscalar(t) || is_fvec(t); }
inline bool is_dbl(Ty t) { return t == Ty::F64 || t == Ty::V4F64 || t == Ty::V8F64; }
inline bool is_ivec(Ty t) { return t == Ty::VU32 || t == Ty::V8I32 || t == Ty::V4I64 || t == Ty::V4U64; }
inline bool is_mask(Ty t) { return t == Ty::Mask || t == Ty::Mask4; }
inline bool is_ymm(Ty t) { return is_fvec(t) || is_ivec(t) || is_mask(t); }

inline Ty ty_of(ScalarTy s) {
    switch (s) {
        case ScalarTy::Bool: return Ty::Bool;
        case ScalarTy::I8: return Ty::I8;
        case ScalarTy::I16: return Ty::I16;
        case ScalarTy::I32: return Ty::I32;
        case ScalarTy::I64: return Ty::I64;
        case ScalarTy::U8: return Ty::U8;
        case ScalarTy::U16: return Ty::U16;
        case ScalarTy::U32: return Ty::U32;
        case ScalarTy::U64: return Ty::U64;
        case ScalarTy::F32: return Ty::F32;
        case ScalarTy::F64: return Ty::F64;
    }
    return Ty::U64;
}

// Does the literal v fit the integer type t (normalized form == v)?
inline bool imm_fits(int64_t v, Ty t) {
    if (t == Ty::Bool) return v == 0 || v == 1;
    if (!is_int(t)) return false;
    const unsigned w = int_bits(t);
    if (is_signed(t)) return w == 64 || (v >= -(int64_t(1) << (w - 1)) && v < (int64_t(1) << (w - 1)));
    return v >= 0 && (w == 64 || v < (int64_t(1) << w));
}

enum class Op : uint8_t {
    ConstF32, ConstU64, Splat, Iota, AlignDown, Rem, IAdd, ISub,
    LoadScalar, StoreScalar, LoadVec, StoreVec, LoadMasked, StoreMasked, Gather,
    FAdd, FSub, FMul, FFma, FMin, FMax, Select, MaskLt, MaskAllTrue, ReduceAdd,
    For, Yield, Return, ReturnVoid,
    // Phase 2.1
    ConstInt, ConstF64, Iota4, MaskLt64, IMul, INeg, BitAnd, BitOr, BitXor, BitNot, Shl, Shr, Sar,
    Popcnt, Ctz, Clz, Bswap, Cmp, SelectScalar, FDiv, FSqrt, FAbs, FNeg, Cast, EnumStore,
    // Phase 2.2
    If, Switch, While, Call, DivChk,
    // Phase 2.4
    CapCall,       // cap.<io op>(...): uimm = CapOpId; args / arg_region as call.direct (region base pointers or u64)
    WatchdogPoll,  // cap.watchdog_poll() -> bool
    // 32-byte SIMD byte-slice masks over a region<u8>
    ByteAsciiMask32,  // bit k (0..31) == (S[i + k] & 0x80) != 0
    ByteEqMask32,     // bit k (0..31) == (S[i + k] == args[0])
    // Phase S2
    ConstLoad,     // const.load<T>(Table, idx): field_off = pool offset; uimm = element count; args[0] = idx
    // Phase 3.1 (store.vec_nt<8> is a StoreVec with SStmt::nt)
    FenceStore,    // fence.store(): sfence
    // Phase 3.2
    Prefetch,      // hint.prefetch_t0(R, idx): prefetcht0, no architectural effect, any address
    // Phase 3.3
    IDot,          // idot.i8x16(A, i, B, j): lane l = sum_{t<2} i32(A[i+2l+t]) * i32(B[j+2l+t]); index2 / region2: the B access
    ReduceMax,     // reduce.max over v<8,f32>: the reduce.add tree with fmax
    FExp,          // fexp.fast: kExpFast below, every step one IEEE operation or one exact i32 lane operation
    // Phase 4.1
    MaskLtF,       // mask.lt_f32(x, y): lane l = x_l < y_l (ordered: a NaN lane compares false)
    // Phase 4.3
    FRound,        // ffloor / fceil / ftrunc / fround: vround* with imm8 (uimm) 0x09 / 0x0A / 0x0B / 0x08
    LocalBuf,      // local.buf<T, N>(): (re)zero the local area of region `region` (a hidden local WParam)
    MulHi,         // imul.hi_u64 / imul.hi_i64 (kind 1: signed): the high 64 bits of the 128-bit product
    Rot,           // bit.rol / bit.ror (kind 1: ror) of u64 / u32, the count taken modulo the width
    MaskLtF64,     // mask.lt_f64(x, y): vcmppd LT_OQ (ordered: a NaN lane compares false)
    // v0.1.1: Language Core v2
    CallTable,     // call.table(%idx, [fn0, ...], args...): zero-indirect-branch static-allowlist CFI dispatch
    RegionSlice,   // region.slice[_mut](Parent, %off, Len): zero-copy bounds-proved sub-region view
    // v0.5.0 (P-4 / M-1): fast natural log & lane shuffle
    FLog,          // flog.fast: LogFast below, bit-exact across back ends (|err| < 1e-6 on (0, +inf))
    VecShuffle,    // vec.shuffle(v, imm8): lane permute within 128-bit lanes (f32/u32/i32) or 4-lane vpermpd (f64)
};

// v0.5.0 (P-4 / M-1): flog.fast(x), bit-for-bit identical across x86-64 / IR / pure tools:
//   xi = bits(x) - 0x3F3504F3 (sqrt(0.5)) ; ei = i32(xi) >> 23 ; m = bits(bits(x) - (ei << 23))  in [sqrt(0.5), sqrt(2))
//   y  = (m - 1) / (m + 1) ; y2 = y * y ; p = (((c7 * y2 + c5) * y2 + c3) * y2 + 2.0) * y
//   ln(x) = fma(float(ei), ln2, p)
struct LogFast {
    static constexpr uint32_t sqrt_half = 0x3F3504F3u;
    static constexpr uint32_t one = 0x3F800000u, two = 0x40000000u;
    static constexpr uint32_t c3 = 0x3F2AAAABu, c5 = 0x3ECCCCCDu, c7 = 0x3E924925u;
    static constexpr uint32_t ln2 = 0x3F317218u;
    static constexpr std::array<uint32_t, 7> all{sqrt_half, one, two, c3, c5, c7, ln2};
};

// fexp.fast(x), bit for bit the same on every back end (max / min return their second operand when one side is NaN):
//   x' = min(hi, max(lo, x)) ; k = min(127, fma(x', log2e, 3 * 2^22) - 3 * 2^22)        nearest integer, 2^k finite
//   r  = fma(k, -ln2_lo, fma(k, -ln2_hi, x'))                                           Cody-Waite, |r| <= ln2 / 2 (x <= 88.376)
//   p  = fma(fma(fma(fma(fma(c5, r, c4), r, c3), r, c2), r, 1), r, 1)                   degree-5 minimax
//   exp(x) = p * bits((i32(k) << 23) + bits(1.0f))
// Relative error over [-80, 80]: 1.79e-7 (every binary32 input).
struct ExpFast {
    static constexpr uint32_t lo = 0xC2AEAC4Fu, hi = 0x42B17218u;             // -87.33654f, 88.72284f
    static constexpr uint32_t log2e = 0x3FB8AA3Bu, magic = 0x4B400000u;       // 1.442695, 12582912
    static constexpr uint32_t k_max = 0x42FE0000u;                            // 127
    static constexpr uint32_t neg_ln2_hi = 0xBF317200u, neg_ln2_lo = 0xB5BFBE8Eu;
    static constexpr uint32_t c5 = 0x3C083128u, c4 = 0x3D2B9532u, c3 = 0x3E2AABD8u, c2 = 0x3EFFFEFEu, one = 0x3F800000u;
    static constexpr std::array<uint32_t, 12> all{lo, hi, log2e, magic, k_max, neg_ln2_hi, neg_ln2_lo, c5, c4, c3, c2, one};
};

enum class DivK : uint8_t { UDiv, URem, SDiv, SRem };

enum class CmpK : uint8_t { Eq, Ne, Lt, Le, Gt, Ge };
enum class CastK : uint8_t {
    Zext, Sext, Trunc, I32F32, I64F64, I64F32, I32F64, F32F64, F64F32, F32I32, F64I64, BitF32U32, BitU32F32, BitF64U64, BitU64F64,
    // Phase 4.3: unsigned conversions (exact / correctly rounded; saturating truncation) and lane-wise v<8,i32> <-> v<8,f32>
    U64F64, U32F32, U64F32, U32F64, F64U64, F32U32, F32U64, V8I32F32, V8F32I32,
    // v0.1.1: IEEE-754 binary16 (f16) and bfloat16 (bf16) bit-exact conversions (zero F16C dependency)
    F32BF16, BF16F32, F32F16, F16F32,
    // v0.5.0 (P-4 / M-1): f32 <-> f64 vector conversions
    V8F32LoV4F64, V8F32HiV4F64, V4F64V8F32,
};

struct Operand {
    // Table (Phase 4.7B): the @const table `id` as a read-only region<u8, size> argument of call.direct / cap.*
    enum class K : uint8_t { None, Val, Param, Imm, Table } k = K::None;
    int id = -1;
    int64_t imm = 0;
    bool is_val(int v) const { return k == K::Val && id == v; }
};

struct Index {
    Operand base;
    int64_t add = 0;
};

struct SStmt {
    Op op{};
    int dst = -1;
    std::vector<Operand> args;
    int region = -1;  // param index for memory ops
    Index index;
    int region2 = -1;        // idot.i8x16: the second access
    Index index2;
    uint32_t align = 4;
    bool nt = false;         // store.vec_nt<8>: non-temporal (weakly ordered until fence.store())
    Ty scalar_ty = Ty::U64;  // load.scalar / store.scalar / struct / enum memory element type (exact width)
    int64_t field_off = 0;   // struct field / enum tag / enum payload byte offset inside the element
    uint8_t elem_es = 0;     // struct.load_elem / store_elem with an SSA index (args.back()): sizeof(Elem), 0: none
    uint8_t kind = 0;        // CmpK / CastK
    Ty from_ty = Ty::U64;    // cmp / cast operand type
    std::vector<std::pair<int64_t, Ty>> fields;  // enum.store: (byte offset, type) per payload value
    uint32_t fbits = 0;
    uint64_t uimm = 0;
    // wave.for
    int iv = -1;
    Operand lb, ub;
    uint32_t step = 1, unroll = 1;
    std::vector<int> iters, results;
    std::vector<Operand> inits;
    std::vector<int> body;
    std::string text, obligation;
    // Phase 4.7C: source of the statement (Stmt::line / callee_line; source_file_table ids), provenance only
    uint32_t line = 0, inl_line = 0;
    uint16_t file_id = 0, inl_file_id = 0;
    // Phase 2.2: wave.if / wave.switch / wave.while / call.direct
    std::vector<int> body2;                                   // wave.else / wave.default arm; wave.while body after wave.cond
    std::vector<std::pair<int64_t, std::vector<int>>> cases;  // wave.switch arms (normalized literal, body)
    bool has_else = false;                                    // wave.else / wave.default present
    Operand cond;                                             // wave.while: wave.cond(%b)
    uint8_t steps_kind = 0;                                   // max_steps: 0 const, 1 param, 2 param + c, 3 param * c
    int steps_param = -1;
    uint64_t steps_const = 0;
    int callee = -1;                                          // call.direct / call.table: first module function index (>= 1)
    std::vector<int> call_targets;                            // call.table: 1-based module function indices [fn0, ...]
    std::vector<char> arg_region;                             // call.direct / call.table: argument i is a region base pointer
};

struct WParam {
    std::string name, type_text;
    // Gpr: integer / bool scalar, Fp: f32 / f64 scalar (KernelCtx only), Region: region<T, Len>
    enum class K : uint8_t { Gpr, Fp, Region } k = K::Gpr;
    Ty ty = Ty::U64;         // scalar parameter type
    bool mut = false;
    bool elem_f32 = false;   // region element f32
    uint32_t es = 4;         // region element byte size (sizeof(T); 12 for a 12-byte struct)
    std::optional<Ty> elem;  // scalar element type (u32 for index<..> / csr_ptr<..>); nullopt: @type
    const StructDecl* sdecl = nullptr;  // region<@type struct, ..>
    const EnumDecl* edecl = nullptr;    // region<@type enum, ..>
    bool is_index = false;   // region<index<X>, ...>
    int index_domain = -1;   // param index of X
    bool aligned32 = false;
    uint32_t req_align = 1;  // strongest req proof.align(name, k)
    bool sealed = false;
    int slot = 0;            // KernelCtx.arg[slot]
    int in_reg = -1;         // abi.reg_graph in(name=>reg)
    bool used = false;       // referenced by the @wave body
    bool scalar_use = false; // f32 / f64 parameter used as a register operand
    int fp_reg = -1;         // @fn: f32 / f64 parameter arrives in xmm<fp_reg>
    std::string elem_text;   // region element type text (call.direct argument compatibility)
    std::string len_text;    // region length expression (call.direct length binding)
    // Phase 4.3 local.buf<T, N>: a frame-resident region of the function (never an ABI parameter); its base is
    // `lea r, [rsp + 16X + local_off]`, its local area bytes local_size (sizeof(T) * N rounded up to 32)
    bool local = false;
    uint32_t local_off = 0, local_size = 0;
    // v0.1.1 region.slice[_mut](Parent, %off, Len): zero-copy sub-region view computed via lea
    bool slice = false;
    int slice_parent = -1;
};

// Signature of one @fn of a @module (call.direct type checking).
struct FnSig {
    struct Param {
        std::string name;
        bool region = false, mut = false;
        Ty ty = Ty::U64;        // scalar parameter type
        std::string elem;       // region element type text
        std::string len;        // region length expression (over this @fn's parameter names)
    };
    std::string name, ret_type;
    Ty ret_ty = Ty::U64;
    bool void_ret = false;
    std::vector<Param> params;
    uint32_t stack_bound = 0;
};

struct WValue {
    std::string name;
    Ty ty = Ty::U64;
    int def = -1;      // defining statement (-1: loop iv / iter / result)
    int uses = 0;
    bool zero_const = false;  // const 0.0 / splat of it: re-materialized at every use
    bool ones_const = false;  // mask.all_true: re-materialized at every use
};

struct AbiSpec {
    int ctx_reg = -1, rodata_reg = -1;
    std::vector<std::pair<std::string, int>> in;  // param name -> gpr
    int out_reg = -1;
    bool out_vec = false;
    uint16_t gprs = 0, vecs = 0;  // allocatable (declared & Win64 volatile; + callee-saved in spill-frame mode)
    std::string text;
    // Phase 2.2 canonical spill frame (abi.spill_frame): callee-saved registers + [rsp + disp] scratch slots
    bool spill = false;
    bool spill_auto = false;          // abi.spill_frame(auto, max_scratch=K)
    uint16_t save_gprs = 0, save_xmms = 0;  // explicit form: exactly these registers are saved
    uint32_t max_scratch = 0;         // auto: K; explicit: the declared scratch bytes
    bool call_graph = false;          // abi.call_graph(...) declared
    uint32_t call_max_depth = 0, call_max_stack = 0;  // abi.call_graph(max_depth = D, max_stack_bytes = S)
    uint16_t decl_gprs = 0, decl_vecs = 0;  // every register abi.reg_graph names (module-wide register file)
    uint32_t local_bytes = 0;         // Phase 4.3: local.buf area at [rsp + 16X, rsp + 16X + local_bytes)
};

struct Program {
    std::string unit;
    TypeRegistry types;    // verified @type struct / enum declarations (parse_and_verify_types)
    std::vector<WParam> params;
    std::string ret_type;  // "void" | bool | i8..i64 | u8..u64 | f32 | f64
    Ty ret_ty = Ty::U64;
    std::vector<WValue> values;
    std::vector<SStmt> stmts;
    std::vector<int> top;
    bool reassoc = false;
    std::string fp_text, size_text, writes_text, first_ensures, sig_text;
    AbiSpec abi;
    size_t dsb_align = 64;
    // v0.5.4 (M-3): @silicon[...] parameterization
    std::string silicon_target = "x86_64.avx2_golden_cove";
    bool allow_evex = false;
    uint32_t default_unroll = 4;
    // Phase 2.2 modules
    bool is_fn = false;        // @fn helper: arguments in registers, no KernelCtx / rodata
    int fn_index = 0;          // 0: entry @unit, i >= 1: the i-th @fn of the module
    std::vector<FnSig> fns;    // module @fn signatures (fns[i - 1] is function i)
    bool has_calls = false;    // call.direct present
    uint32_t stack_bound = 0;  // @fn proof.stack_bound(B)
    // Phase 2.4 capabilities
    uint32_t granted_caps = 0; // @cap.grant(...) of the unit / module (CapBit mask)
    uint32_t used_caps = 0;    // capabilities of this function's cap.* operations
    int cap_io_ops = 0;        // cap.* I/O operations (each a `call __jot_cap_gate`)
    int cap_polls = 0;         // cap.watchdog_poll() operations
    bool wide_cap_args = false; // Phase 4.4: a cap.* operation with more than 4 arguments (cap_args[4..5] at ctx + 360 / 368)
    bool hidden_ctx = false;   // @module: &KernelCtx is passed to / received by @fn helpers in r10
    // Phase S2
    // Phase 4.4B: the unit's parallel worker table (1-based @fn indices, worker id = position; tcb_detail rule) and
    // the workers this function's cap.parallel_for sites name
    std::vector<uint32_t> parallel_fns{};
    std::vector<uint32_t> parallel_used{};
    // v0.5.0 (P-3): 1-based @fn indices referenced by cap.ffi_callback_addr(fn_name)
    std::vector<uint32_t> ffi_cb_fns{};
    std::shared_ptr<const ConstPool> consts;  // @const tables of the unit / module (nullptr: none)
    std::vector<std::string> src_files;       // Phase 4.7C: source_file_table(ir) (provenance only)
    uint16_t src_file_id = 0;                 //   the file of this function's directive
    int const_loads = 0;       // const.load<T> operations and @const table arguments (each addresses KernelCtx::const_pool)
    int param_index(std::string_view n) const {
        for (size_t i = 0; i < params.size(); ++i) {
            if (params[i].name == n) return int(i);
        }
        return -1;
    }
};

// =====================================================================================
// 1a. parser
// =====================================================================================
class Parser {
public:
    explicit Parser(Program& p) : P(p) {}

    void parse(const UnitIR& ir) {
        const Directive* u = ir.find("unit");
        const Directive* ax = ir.find("axiom");
        const Directive* w = ir.find("wave");
        const Directive* si = ir.find("silicon");
        if (!u || !ax || !w || !si) fail("unit lacks @unit / @axiom / @wave / @silicon");
        P.unit = u->header;
        {
            TypeCheckResult tc = parse_and_verify_types(ir);
            if (!tc.ok) {
                const TypeDiagnostic& d = tc.diagnostics.front();
                fail(std::format("{}: {} ({})", d.where, d.message, d.code));
            }
            P.types = std::move(tc.registry);
        }
        {
            auto pool = build_const_pool(ir);
            if (!pool) fail(std::format("{}: {} ({})", pool.error().where, pool.error().message, pool.error().code));
            P.consts = std::move(*pool);
        }
        parse_axiom(*ax);
        parse_silicon(*si);
        parse_cap_grant(ir);
        parse_wave_header(w->header);
        parse_fn_sigs(ir);
        P.parallel_fns = tcb_detail::parallel_worker_fns(ir);  // Phase 4.4B
        P.ffi_cb_fns = tcb_detail::ffi_callback_fns(ir);       // v0.5.0 (P-3)
        P.src_files = source_file_table(ir);
        P.src_file_id = source_file_id(P.src_files, w->file);
        parse_body(w->body, "@wave");
    }

    // Phase 2.2: the index-th (1-based) @fn helper of a @module whose entry @unit was parsed into `entry`.
    // Internal convention: the k-th GPR-class parameter (integer, bool, region pointer) arrives in rcx, rdx,
    // r8, r9; the k-th f32 / f64 parameter in xmm0..xmm3; the result leaves in rax / xmm0. Every helper is
    // an automatic spill-frame function (its scratch bounded by fn_span_max_scratch(proof.stack_bound(B))).
    void parse_fn(const UnitIR& ir, const Program& entry, int index) {
        const Directive* d = nullptr;
        int k = 0;
        for (const Directive& x : ir.directives) {
            if (x.name == "fn" && ++k == index) d = &x;
        }
        if (!d || index < 1 || size_t(index) > entry.fns.size()) fail("internal: @fn index out of range");
        {
            TypeCheckResult tc = parse_and_verify_types(ir);
            if (!tc.ok) {
                const TypeDiagnostic& td = tc.diagnostics.front();
                fail(std::format("{}: {} ({})", td.where, td.message, td.code));
            }
            P.types = std::move(tc.registry);
        }
        P.is_fn = true;
        P.fn_index = index;
        P.fns = entry.fns;
        P.consts = entry.consts;
        const FnSig& f = P.fns[size_t(index - 1)];
        P.unit = f.name;
        P.ret_type = f.ret_type;
        P.ret_ty = f.ret_ty;
        P.stack_bound = f.stack_bound;
        P.fp_text = entry.fp_text;
        P.reassoc = entry.reassoc;
        P.size_text = entry.size_text;
        P.writes_text = entry.writes_text;
        P.first_ensures = std::format("@fn {}: proof.stack_bound({})", f.name, f.stack_bound);
        P.sig_text = d->header;
        P.dsb_align = entry.dsb_align;
        P.silicon_target = entry.silicon_target;
        P.allow_evex = entry.allow_evex;
        P.default_unroll = entry.default_unroll;
        P.granted_caps = entry.granted_caps;  // Phase 2.4: @cap.grant(...) is module-wide
        P.parallel_fns = entry.parallel_fns;
        P.ffi_cb_fns = entry.ffi_cb_fns;
        AbiSpec& A = P.abi;
        A.text = std::format("@fn {}: internal convention (rcx, rdx, r8, r9, r11, rsi, rdi, rbx, r12..r15 | xmm0..xmm11 -> rax | xmm0)", f.name);
        A.decl_gprs = entry.abi.decl_gprs;
        A.decl_vecs = entry.abi.decl_vecs;
        A.spill = true;
        A.spill_auto = true;
        A.max_scratch = fn_span_max_scratch(f.stack_bound);
        A.call_graph = entry.abi.call_graph;
        A.gprs = uint16_t(A.decl_gprs & (kVolatileGprMask | kSpillSavableGprs));
        A.vecs = A.decl_vecs;
        A.out_reg = f.void_ret ? -1 : 0;
        A.out_vec = !f.void_ret && is_fscalar(f.ret_ty);
        int ng = 0, nf = 0;
        if (f.params.size() > kFnMaxParams) fail(std::format("@fn {}: {} parameters (at most {})", f.name, f.params.size(), kFnMaxParams));
        for (const FnSig::Param& fp : f.params) {
            WParam wp;
            wp.name = fp.name;
            wp.slot = int(P.params.size());
            if (fp.region) {
                wp.type_text = std::format("{}<{}, {}>", fp.mut ? "region_mut" : "region", fp.elem, fp.len);
                region_elem(wp, fp.elem);
                wp.k = WParam::K::Region;
                wp.mut = fp.mut;
                wp.len_text = fp.len;
                if (wp.is_index || wp.type_text.find("csr_ptr<") != std::string::npos) {
                    fail(std::format("@fn {}: sealed index / csr_ptr regions are entry-only parameters", f.name));
                }
                wp.req_align = wp.sdecl ? uint32_t(wp.sdecl->align) : wp.edecl ? uint32_t(wp.edecl->align) : wp.es;
            } else {
                wp.type_text = std::string(ty_name(fp.ty));
                wp.ty = fp.ty;
                wp.k = is_fscalar(fp.ty) ? WParam::K::Fp : WParam::K::Gpr;
            }
            if (wp.k == WParam::K::Fp) {
                if (nf >= int(kFnMaxParams)) fail(std::format("@fn {}: more than {} f32 / f64 arguments (xmm0..xmm11)", f.name, kFnMaxParams));
                wp.fp_reg = nf++;
            } else {
                if (ng >= int(kFnMaxParams)) fail(std::format("@fn {}: more than {} GPR arguments", f.name, kFnMaxParams));
                wp.in_reg = kFnArgGpr[size_t(ng++)];
            }
            if (P.param_index(wp.name) >= 0) fail(std::format("@fn {}: duplicate parameter '{}'", f.name, wp.name));
            P.params.push_back(std::move(wp));
        }
        P.src_files = source_file_table(ir);  // Phase 4.7C
        P.src_file_id = source_file_id(P.src_files, d->file);
        parse_body(d->body, std::format("@fn {}", f.name));
    }

private:
    Program& P;
    std::map<std::string, int> names_;
    std::vector<std::vector<int>> scopes_;
    std::vector<char> visible_;

    static constexpr uint16_t kVolatileGprMask = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 8) | (1u << 9) | (1u << 10) | (1u << 11);

    // A body (entry @wave or @fn) is a block ending in its single top-level wave.return(_void).
    void parse_body(const std::vector<Stmt>& body, std::string_view where) {
        scopes_.emplace_back();
        parse_block(body, P.top, nullptr);
        if (P.top.empty()) fail(std::format("{} body is empty", where));
        const SStmt& last = P.stmts[size_t(P.top.back())];
        const bool void_ret = P.ret_type == "void";
        if (void_ret && last.op != Op::ReturnVoid) fail(std::format("{} of a '-> void' function must end with wave.return_void", where));
        if (!void_ret && last.op != Op::Return) fail(std::format("{} must end with wave.return(%value)", where));
        for (size_t i = 0; i + 1 < P.top.size(); ++i) {
            const Op o = P.stmts[size_t(P.top[i])].op;
            if (o == Op::Return || o == Op::ReturnVoid) fail("wave.return must be the last statement");
        }
    }

    // ---- @fn signatures of a @module (call.direct type checking) ----------------------------
    void parse_fn_sigs(const UnitIR& ir) {
        for (const Directive& d : ir.directives) {
            if (d.name != "fn") continue;
            const std::string_view hdr = d.header;
            const size_t arrow = hdr.rfind(" -> ");
            auto sig = arrow == std::string_view::npos ? std::nullopt : split_call(hdr.substr(0, arrow), true);
            if (!sig || !is_ident(sig->first)) fail(std::format("@fn {}: expected '<name>(p:T, ...) -> RetType'", d.header));
            FnSig f;
            f.name = sig->first;
            f.ret_type = std::string(trim(hdr.substr(arrow + 4)));
            if (f.ret_type == "void") {
                f.void_ret = true;
            } else if (const auto rs = parse_scalar(f.ret_type)) {
                f.ret_ty = ty_of(*rs);
            } else {
                fail(std::format("@fn {}: unsupported result type '{}'", f.name, f.ret_type));
            }
            for (const std::string& p : sig->second) {
                const size_t colon = p.find(':');
                if (colon == std::string::npos) fail(std::format("@fn {}: parameter '{}' lacks a type", f.name, p));
                FnSig::Param q;
                q.name = std::string(trim(std::string_view(p).substr(0, colon)));
                const std::string_view t = trim(std::string_view(p).substr(colon + 1));
                if ((t.starts_with("region<") || t.starts_with("region_mut<")) && t.back() == '>') {
                    q.region = true;
                    q.mut = t.starts_with("region_mut<");
                    const size_t o = t.find('<');
                    const auto targs = split_top(t.substr(o + 1, t.size() - o - 2), true);
                    if (targs.size() != 2) fail(std::format("@fn {}: region '{}' expects region<elem, len>", f.name, q.name));
                    q.elem = targs[0];
                    q.len = targs[1];
                } else if (const auto st = parse_scalar(t)) {
                    q.ty = ty_of(*st);
                } else {
                    fail(std::format("@fn {}: unsupported parameter type '{}'", f.name, t));
                }
                f.params.push_back(std::move(q));
            }
            if (d.body.empty()) fail(std::format("@fn {}: missing proof.stack_bound(<B>)", f.name));
            auto sb = split_call(d.body.front().head, false);
            const auto b = (sb && sb->first == "proof.stack_bound" && sb->second.size() == 1) ? parse_int(sb->second[0]) : std::nullopt;
            if (!b || *b < 0 || *b > int64_t(kFnStackBoundMax)) {
                fail(std::format("@fn {}: the first statement must be proof.stack_bound(<B>), 0 <= B <= {}", f.name, kFnStackBoundMax));
            }
            f.stack_bound = uint32_t(*b);
            for (const FnSig& g : P.fns) {
                if (g.name == f.name) fail(std::format("duplicate @fn '{}'", f.name));
            }
            P.fns.push_back(std::move(f));
        }
    }

    // Region element type of a parameter: scalar, index<X>, csr_ptr<NNZ> or a declared @type.
    void region_elem(WParam& wp, std::string_view e) {
        wp.elem_text = std::string(e);
        if (e.starts_with("csr_ptr<")) {
            wp.elem = Ty::U32;
        } else if (e.starts_with("index<") && e.back() == '>') {
            wp.is_index = true;
            wp.elem = Ty::U32;
            wp.index_domain = -2;  // resolved by parse_axiom
        } else if (const auto es = parse_scalar(e)) {
            wp.elem = ty_of(*es);
            wp.es = uint32_t(scalar_size(*es));
            wp.elem_f32 = *es == ScalarTy::F32;
        } else if (const StructDecl* sd = P.types.find_struct(e)) {
            wp.sdecl = sd;
            wp.es = uint32_t(sd->size);
        } else if (const EnumDecl* ed = P.types.find_enum(e)) {
            wp.edecl = ed;
            wp.es = uint32_t(ed->size);
        } else {
            fail(std::format("unsupported region element '{}' (scalar, index<R>, csr_ptr<NNZ> or declared @type)", e));
        }
    }

    // ---- @axiom ------------------------------------------------------------------------
    void parse_axiom(const Directive& ax) {
        const std::string_view hdr = ax.header;
        const size_t arrow = hdr.rfind(" -> ");
        if (arrow == std::string_view::npos) fail("@axiom signature lacks '-> type'");
        P.ret_type = std::string(trim(hdr.substr(arrow + 4)));
        if (P.ret_type != "void") {
            const auto rs = parse_scalar(P.ret_type);
            if (!rs) fail(std::format("unsupported result type '{}' (void | bool | i8..i64 | u8..u64 | f32 | f64)", P.ret_type));
            P.ret_ty = ty_of(*rs);
        }
        P.sig_text = std::string(hdr);
        auto sig = split_call(hdr.substr(0, arrow), true);
        if (!sig) fail("malformed @axiom signature");
        for (const std::string& p : sig->second) {
            const size_t colon = p.find(':');
            if (colon == std::string::npos) fail(std::format("parameter '{}' lacks a type", p));
            WParam wp;
            wp.name = std::string(trim(std::string_view(p).substr(0, colon)));
            wp.type_text = std::string(trim(std::string_view(p).substr(colon + 1)));
            wp.slot = int(P.params.size());
            const std::string_view t = wp.type_text;
            if (const auto st = parse_scalar(t)) {
                wp.k = scalar_is_float(*st) ? WParam::K::Fp : WParam::K::Gpr;
                wp.ty = ty_of(*st);
            } else if (t.starts_with("region<") || t.starts_with("region_mut<")) {
                wp.k = WParam::K::Region;
                wp.mut = t.starts_with("region_mut<");
                const size_t o = t.find('<');
                auto targs = split_top(t.substr(o + 1, t.size() - o - 2), true);
                if (targs.size() != 2) fail(std::format("region '{}' expects region<elem, len>", wp.name));
                region_elem(wp, targs[0]);
                wp.len_text = targs[1];
            } else {
                fail(std::format("unsupported parameter type '{}'", t));
            }
            if (P.param_index(wp.name) >= 0) fail(std::format("duplicate parameter '{}'", wp.name));
            P.params.push_back(std::move(wp));
        }
        if (P.params.size() > abi::kKernelCtxMaxArgs) fail("more than 12 parameters do not fit the KernelCtx (+ KernelCtxExt)");
        for (WParam& wp : P.params) {
            if (!wp.is_index) continue;
            const std::string_view t = wp.type_text;
            const size_t a = t.find("index<") + 6;
            const size_t b = t.find('>', a);
            wp.index_domain = P.param_index(trim(t.substr(a, b - a)));
            if (wp.index_domain < 0 || P.params[size_t(wp.index_domain)].k != WParam::K::Region ||
                !P.params[size_t(wp.index_domain)].elem_f32) {
                fail(std::format("index<...> of '{}' must name an f32 region parameter", wp.name));
            }
        }
        for (const Stmt& s : ax.body) {
            const std::string_view h = s.head;
            if (h.starts_with("fp.mode(")) {
                P.fp_text = s.head;
                if (h.find("ftz_daz=off") == std::string_view::npos) {
                    fail("generic @wave lowering never touches MXCSR: fp.mode(..., ftz_daz=off) required");
                }
                if (h.starts_with("fp.mode(bounded_reassoc")) P.reassoc = true;
                else if (!h.starts_with("fp.mode(strict_ieee")) fail(std::format("unsupported {}", s.head));
            } else if (h.starts_with("req proof.align(")) {
                auto c = split_call(h.substr(4), false);
                if (c && c->second.size() == 2) {
                    const int pi = P.param_index(c->second[0]);
                    const auto k = parse_int(c->second[1]);
                    if (pi >= 0 && k && *k >= 32) P.params[size_t(pi)].aligned32 = true;
                    if (pi >= 0 && k && *k > 0 && *k <= (int64_t(1) << 30)) {
                        P.params[size_t(pi)].req_align = std::max(P.params[size_t(pi)].req_align, uint32_t(*k));
                    }
                }
            } else if (h.starts_with("req proof.sealed(")) {
                auto c = split_call(h.substr(4), false);
                if (c && c->second.size() == 1) {
                    if (const int pi = P.param_index(c->second[0]); pi >= 0) P.params[size_t(pi)].sealed = true;
                }
            } else if (h.starts_with("req proof.size(") && P.size_text.empty()) {
                P.size_text = std::string(h.substr(4));
            } else if (h.starts_with("ensures ")) {
                if (P.first_ensures.empty()) P.first_ensures = s.head;
                if (h.find("writes(") != std::string_view::npos) P.writes_text = s.head;
            }
        }
        if (P.fp_text.empty()) fail("@axiom lacks fp.mode(...)");
        for (const WParam& wp : P.params) {
            if (wp.is_index && !wp.sealed) fail(std::format("index region '{}' must be sealed (req proof.sealed)", wp.name));
        }
    }

    // ---- @silicon: abi.reg_graph + code.dsb_align ----------------------------------------
    void parse_silicon(const Directive& si) {
        P.silicon_target = si.target;
        const SiliconSpec* sspec = lookup_silicon_target(si.target);
        if (!sspec) fail(std::format("unknown @silicon target '{}'", si.target));
        P.dsb_align = sspec->default_dsb_align;
        P.default_unroll = sspec->default_fma_unroll;
        for (const Stmt& s : si.body) {
            if (s.head.starts_with("proof.hazard_free(")) {
                if (sspec->allow_evex && s.head.find("evex_avx512f") != std::string::npos &&
                    s.head.find("no_evex") == std::string::npos) {
                    P.allow_evex = true;
                }
            }
            if (s.head.starts_with("code.dsb_align(")) {
                if (s.head == "code.dsb_align(auto)") P.dsb_align = sspec->default_dsb_align;
                else if (s.head == "code.dsb_align(32)") P.dsb_align = 32;
                else if (s.head == "code.dsb_align(64)") P.dsb_align = 64;
                else fail("code.dsb_align(32|64|auto) expected");
            }
            // Phase 2.2: canonical spill frame (explicit Phase 1.2 form or compiler-synthesized auto form)
            if (s.head.starts_with("abi.spill_frame")) {
                if (P.abi.spill) fail("at most one abi.spill_frame(...)");
                P.abi.spill = true;
                if (tcb_detail::is_spill_frame_auto(s.head)) {
                    auto k = tcb_detail::parse_spill_frame_auto(s.head);
                    if (!k) fail(std::format("abi.spill_frame: {}", k.error()));
                    P.abi.spill_auto = true;
                    P.abi.max_scratch = *k;
                } else {
                    auto f = tcb_detail::parse_spill_frame(s.head);
                    if (!f) fail(std::format("abi.spill_frame: {}", f.error()));
                    P.abi.save_gprs = f->gprs;
                    P.abi.save_xmms = f->xmms;
                    P.abi.max_scratch = f->scratch;
                }
            }
            if (s.head.starts_with("abi.call_graph")) {
                auto g = tcb_detail::parse_call_graph(s.head);
                if (!g) fail(std::format("abi.call_graph: {}", g.error()));
                P.abi.call_graph = true;
                P.abi.call_max_depth = g->first;
                P.abi.call_max_stack = g->second;
            }
            if (!s.head.starts_with("abi.reg_graph ")) continue;
            AbiSpec& A = P.abi;
            A.text = s.head;
            const std::string_view h = s.head;
            auto group = [&](std::string_view key) -> std::optional<std::string_view> {
                const size_t a = h.find(key);
                if (a == std::string_view::npos) return std::nullopt;
                const size_t b = h.find(')', a);
                if (b == std::string_view::npos) return std::nullopt;
                return h.substr(a + key.size(), b - a - key.size());
            };
            uint16_t declared_g = 0, declared_v = 0;
            auto declare = [&](std::string_view reg) {
                if (auto g = gpr_index(reg)) declared_g |= uint16_t(1u << *g);
                if (auto v = vec_index(reg)) declared_v |= uint16_t(1u << *v);
            };
            if (auto in = group(" in(")) {
                for (const std::string& e : split_top(*in, false)) {
                    const size_t arrow = e.find("=>");
                    if (arrow == std::string::npos) fail(std::format("abi.reg_graph in(): '{}' lacks '=>'", e));
                    const std::string name(trim(std::string_view(e).substr(0, arrow)));
                    const std::string reg(trim(std::string_view(e).substr(arrow + 2)));
                    auto g = gpr_index(reg);
                    if (!g) fail(std::format("abi.reg_graph in(): '{}' is not a GPR", reg));
                    declare(reg);
                    if (name == "ctx") A.ctx_reg = *g;
                    else if (name == "rodata") A.rodata_reg = *g;
                    else A.in.emplace_back(name, *g);
                }
            }
            if (auto out = group(" out(")) {
                const std::string_view o = trim(*out);
                if (o != "none") {
                    const size_t arrow = o.find("=>");
                    if (arrow == std::string_view::npos) fail("abi.reg_graph out(name=>reg) expected");
                    const std::string_view reg = trim(o.substr(arrow + 2));
                    if (auto g = gpr_index(reg)) A.out_reg = *g;
                    else if (auto v = vec_index(reg)) {
                        A.out_reg = *v;
                        A.out_vec = true;
                    } else {
                        fail(std::format("abi.reg_graph out(): unknown register '{}'", reg));
                    }
                    declare(reg);
                }
            }
            // clobber(...) and (spill-frame units) save(...): every register the code may use
            for (const std::string_view key : {std::string_view(" clobber("), std::string_view(" save(")}) {
                const auto cl = group(key);
                if (!cl) continue;
                for (const std::string& e : split_top(*cl, false)) {
                    const size_t dots = e.find("..");
                    if (dots != std::string::npos) {
                        auto a = vec_index(trim(std::string_view(e).substr(0, dots)));
                        auto b = vec_index(trim(std::string_view(e).substr(dots + 2)));
                        if (!a || !b || *a > *b) fail(std::format("abi.reg_graph clobber(): bad range '{}'", e));
                        for (int r = *a; r <= *b; ++r) declared_v |= uint16_t(1u << r);
                    } else {
                        declare(e);
                    }
                }
            }
            constexpr uint16_t kVolatileGpr = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 8) | (1u << 9) | (1u << 10) | (1u << 11);
            constexpr uint16_t kVolatileVec = 0x003F;
            A.gprs = uint16_t(declared_g & kVolatileGpr);
            A.vecs = uint16_t(declared_v & kVolatileVec);
            A.decl_gprs = declared_g;
            A.decl_vecs = declared_v;
        }
        if (P.abi.text.empty()) fail("@silicon lacks abi.reg_graph");
        if (P.abi.spill) {
            // Spill-frame units also allocate the Win64 callee-saved registers abi.reg_graph declares: any of
            // rbx, rbp, rsi, rdi, r12..r15 / xmm6..xmm15 (auto frame), or exactly the saved ones (explicit frame).
            AbiSpec& A = P.abi;
            const uint16_t sg = A.spill_auto ? kSpillSavableGprs : A.save_gprs;
            const uint16_t sv = A.spill_auto ? kNonvolatileVecs : A.save_xmms;
            A.gprs = uint16_t(A.decl_gprs & (kVolatileGprMask | sg));
            A.vecs = uint16_t(A.decl_vecs & (0x003Fu | sv));
        }
        for (const auto& [name, reg] : P.abi.in) {
            const int pi = P.param_index(name);
            if (pi < 0) fail(std::format("abi.reg_graph in(): '{}' is not a parameter", name));
            if (P.params[size_t(pi)].k == WParam::K::Fp) fail("f32 / f64 parameters travel in the KernelCtx, not in a GPR");
            P.params[size_t(pi)].in_reg = reg;
        }
        const bool void_ret = P.ret_type == "void";
        if (void_ret != (P.abi.out_reg < 0)) fail("abi.reg_graph out(...) does not match the @axiom result type");
        if (!void_ret && is_fscalar(P.ret_ty) != P.abi.out_vec) fail("abi.reg_graph out register class mismatch");
        if (!void_ret && P.abi.out_reg != 0) fail("results are returned in rax / xmm0 (Win64)");
    }

    // Phase 2.4: @cap.grant(none | c1, c2, ...) -> granted capability mask (the TCB's own lattice parser; every
    // malformed grant fails compilation exactly as verify_ir rejects it).
    void parse_cap_grant(const UnitIR& ir) {
        const Directive* c = ir.find("cap.grant");
        if (!c) return;
        std::string err;
        const auto m = tcb_detail::parse_cap_grant(c->header, [&](std::string code, std::string msg) {
            if (err.empty()) err = std::format("{} ({})", msg, code);
        });
        if (!m || c->has_block || !c->target.empty()) {
            fail(std::format("@cap.grant{}: {}", c->header, err.empty() ? std::string("malformed capability grant") : err));
        }
        P.granted_caps = *m;
    }

    void parse_wave_header(std::string_view h) {
        // pipe<W=8>(N, A, B) verifies_algebraic(spec)
        const size_t open = h.find('(');
        const size_t close = h.find(')', open);
        if (open == std::string_view::npos || close == std::string_view::npos) fail("malformed @wave header");
        const auto names = split_top(h.substr(open + 1, close - open - 1), false);
        if (names.size() != P.params.size()) fail("@wave parameter list does not match the @axiom signature");
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] != P.params[i].name) fail(std::format("@wave parameter '{}' != @axiom '{}'", names[i], P.params[i].name));
        }
    }

    // ---- values & scopes ---------------------------------------------------------------
    int define(std::string_view name, Ty ty, int def_stmt) {
        if (name.size() < 2 || name[0] != '%' || !is_ident(name.substr(1))) fail(std::format("bad SSA name '{}'", name));
        if (names_.count(std::string(name))) fail(std::format("SSA value '{}' defined twice", name));
        const int id = int(P.values.size());
        P.values.push_back(WValue{std::string(name), ty, def_stmt, 0, false, false});
        names_.emplace(std::string(name), id);
        visible_.push_back(1);
        scopes_.back().push_back(id);
        return id;
    }

    int lookup(std::string_view name) {
        auto it = names_.find(std::string(trim(name)));
        if (it == names_.end() || !visible_[size_t(it->second)]) fail(std::format("unknown or out-of-scope SSA value '{}'", name));
        return it->second;
    }

    Operand operand(std::string_view s) {
        s = trim(s);
        Operand o;
        if (!s.empty() && s[0] == '%') {
            o.k = Operand::K::Val;
            o.id = lookup(s);
            P.values[size_t(o.id)].uses++;
        } else if (auto n = parse_int(s)) {
            o.k = Operand::K::Imm;
            o.imm = *n;
        } else if (const int pi = P.param_index(s); pi >= 0) {
            if (P.params[size_t(pi)].k == WParam::K::Region) fail(std::format("region '{}' used as a value", s));
            o.k = Operand::K::Param;
            o.id = pi;
            P.params[size_t(pi)].used = true;
        } else {
            fail(std::format("unknown operand '{}'", s));
        }
        return o;
    }

    Ty operand_ty(const Operand& o) const {
        if (o.k == Operand::K::Val) return P.values[size_t(o.id)].ty;
        if (o.k == Operand::K::Param) return P.params[size_t(o.id)].ty;
        return Ty::U64;
    }

    // An integer literal takes the type its position requires (it must fit that type exactly).
    Operand typed(std::string_view s, Ty want, std::string_view ctx) {
        if (want == Ty::U64) {
            if (const auto u = tcb_detail::parse_u64_literal(trim(s))) return Operand{Operand::K::Imm, -1, std::bit_cast<int64_t>(*u)};
        }
        Operand o = operand(s);
        if (o.k == Operand::K::Imm && (is_int(want) || want == Ty::Bool)) {
            if (!imm_fits(o.imm, want)) fail(std::format("{}: literal '{}' does not fit {}", ctx, s, ty_name(want)));
            return o;
        }
        const Ty t = operand_ty(o);
        if (t != want) fail(std::format("{}: operand '{}' is {}, expected {}", ctx, s, ty_name(t), ty_name(want)));
        if (is_fscalar(want) && o.k == Operand::K::Param) P.params[size_t(o.id)].scalar_use = true;
        return o;
    }

    // Operand of any type in `ok` (a literal is typed as `lit`, when that type is allowed).
    Operand typed_any(std::string_view s, bool (*ok)(Ty), std::string_view ctx, std::string_view what) {
        Operand o = operand(s);
        if (o.k == Operand::K::Imm) fail(std::format("{}: literal '{}' needs a typed operand ({})", ctx, s, what));
        const Ty t = operand_ty(o);
        if (!ok(t)) fail(std::format("{}: operand '{}' is {}, expected {}", ctx, s, ty_name(t), what));
        if (is_fscalar(t) && o.k == Operand::K::Param) P.params[size_t(o.id)].scalar_use = true;
        return o;
    }

    bool is_region_name(std::string_view s) const {
        const int pi = P.param_index(trim(s));
        return pi >= 0 && P.params[size_t(pi)].k == WParam::K::Region;
    }
    // Phase 4.7B: an @const table where a read-only region<u8, ..> argument is expected
    std::optional<Operand> table_arg(std::string_view s) {
        if (!P.consts || P.param_index(trim(s)) >= 0) return std::nullopt;
        for (size_t i = 0; i < P.consts->tables.size(); ++i) {
            if (P.consts->tables[i].name != trim(s)) continue;
            ++P.const_loads;
            return Operand{Operand::K::Table, int(i)};
        }
        return std::nullopt;
    }
    int region(std::string_view s) {
        const int pi = P.param_index(trim(s));
        if (pi < 0 || P.params[size_t(pi)].k != WParam::K::Region) fail(std::format("'{}' is not a region parameter", s));
        P.params[size_t(pi)].used = true;
        return pi;
    }

    Index index(std::string_view s) {
        s = trim(s);
        Index ix;
        const size_t plus = s.find(" + ");
        std::string_view base = s;
        if (plus != std::string_view::npos) {
            auto c = parse_int(s.substr(plus + 3));
            if (!c) fail(std::format("index '{}': only '<value> + <integer>' is supported", s));
            ix.add = *c;
            base = s.substr(0, plus);
        }
        ix.base = operand(base);
        if (!is_unsigned(operand_ty(ix.base))) fail(std::format("index '{}' must be an unsigned integer (u8..u64)", s));
        if (ix.base.k == Operand::K::Imm) {
            ix.add += ix.base.imm;
            ix.base = Operand{};
        }
        if (ix.add < 0 || ix.add > (1 << 27)) fail(std::format("index offset of '{}' out of range", s));
        return ix;
    }

    static uint32_t parse_align(std::string_view s) {
        s = trim(s);
        if (s == "align=64") return 64;
        if (s == "align=32") return 32;
        if (s == "align=4") return 4;
        if (s == "align=8") return 8;
        if (s == "align=16") return 16;
        fail(std::format("expected align=64|32|16|8|4, got '{}'", s));
    }

    // Vector access alignment claim: 32 needs proof.align(R, >= 32); 64 needs proof.align(R, >= 64); smaller claims need the
    // region's proven alignment to cover them (the emitted access is unaligned either way).
    void check_align(const WParam& r, uint32_t a, std::string_view op) const {
        if (a == 64 && r.req_align < 64) fail(std::format("align=64 {} on a region without proof.align(.., 64)", op));
        if (a == 32 && !r.aligned32) fail(std::format("align=32 {} on a region without proof.align(.., 32)", op));
        if (a != 32 && a != 64 && a > r.req_align && a > 4) fail(std::format("{}: align={} exceeds proof.align({}, {})", op, a, r.name, r.req_align));
    }

    // Scalar memory element of a region (index<..> / csr_ptr<..> elements are u32).
    Ty region_scalar(const WParam& r, std::string_view op) const {
        if (!r.elem) fail(std::format("{}: region '{}' has a @type element ({}); use struct.* / enum.*", op, r.name, r.type_text));
        return *r.elem;
    }

    // Phase 4.3: %name:local_mut<T, N> = local.buf<T, N>() -- a hidden region parameter living in the frame
    void parse_local_buf(int id, std::string_view name, std::string_view ty, std::string_view rhs) {
        auto squash = [](std::string_view x) {
            std::string o;
            for (char ch : x) {
                if (ch != ' ') o.push_back(ch);
            }
            return o;
        };
        const std::string lt = squash(ty), rt = squash(rhs);
        if (!lt.starts_with("local_mut<") || !rt.ends_with(">()") || lt.substr(9) != rt.substr(9, rt.size() - 11)) {
            fail(std::format("'{} = {}': expected %name:local_mut<T, N> = local.buf<T, N>()", name, rhs));
        }
        if (name.size() < 2 || name[0] != '%' || !is_ident(name.substr(1))) fail(std::format("bad local.buf name '{}'", name));
        if (P.param_index(name) >= 0 || names_.count(std::string(name))) fail(std::format("'{}' is declared twice", name));
        const auto targs = split_top(std::string_view(lt).substr(10, lt.size() - 11), true);
        if (targs.size() != 2) fail(std::format("local.buf: expected <T, N> in '{}'", ty));
        const auto n = parse_int(targs[1]);
        WParam wp;
        wp.name = std::string(name);
        wp.k = WParam::K::Region;
        wp.mut = true;
        wp.local = true;
        if (targs[0].starts_with("index<") || targs[0].starts_with("csr_ptr<") || parse_vec(targs[0])) {
            fail(std::format("local.buf<{}, ..>: T must be a scalar or a declared @type", targs[0]));
        }
        region_elem(wp, targs[0]);
        if (!n || *n < 1 || uint64_t(*n) * wp.es > kLocalBufMaxBytes) {
            fail(std::format("local.buf<{}, {}>: 1 <= N and sizeof(T) * N <= {} B", targs[0], targs[1], kLocalBufMaxBytes));
        }
        wp.type_text = std::format("region_mut<{}, {}>", targs[0], *n);
        wp.elem_text = targs[0];
        wp.len_text = std::to_string(*n);
        wp.aligned32 = false;  // rsp + 16X + off: 16-byte aligned (canonical frame), 32 never claimed
        wp.local_off = P.abi.local_bytes;
        wp.local_size = uint32_t((uint64_t(*n) * wp.es + 31) / 32 * 32);
        wp.req_align = 16;
        P.abi.local_bytes += wp.local_size;
        wp.slot = -1;
        const int pi = int(P.params.size());
        P.params.push_back(std::move(wp));
        SStmt& s = P.stmts[size_t(id)];
        s.op = Op::LocalBuf;
        s.region = pi;
        P.params[size_t(pi)].used = true;
        s.obligation = std::format("local.buf {}: {} B zeroed in the frame's local area at [rsp + 16X + {}]", name,
                                   P.params[size_t(pi)].local_size, P.params[size_t(pi)].local_off);
    }

    // v0.1.1: %name:region[_mut]<T, Len> = region.slice[_mut](Parent, %off, Len) -- zero-copy sub-region view
    void parse_region_slice(int id, std::string_view name, std::string_view ty, std::string_view rhs) {
        auto squash = [](std::string_view x) {
            std::string o;
            for (char ch : x) {
                if (ch != ' ') o.push_back(ch);
            }
            return o;
        };
        const bool is_mut = rhs.starts_with("region.slice_mut(");
        const bool is_ro = rhs.starts_with("region.slice(");
        if (!is_mut && !is_ro) fail(std::format("'{} = {}': expected region.slice or region.slice_mut", name, rhs));
        const std::string lt = squash(ty);
        const size_t open = lt.find('<'), comma = lt.rfind(',');
        if (open == std::string::npos || comma == std::string::npos || !lt.ends_with(">") ||
            (is_mut && !lt.starts_with("region_mut<")) || (is_ro && !lt.starts_with("region<"))) {
            fail(std::format("'{} = {}': expected %name:region[_mut]<T, Len> = region.slice[_mut](Parent, %off, Len)", name, rhs));
        }
        if (name.size() < 2 || name[0] != '%' || !is_ident(name.substr(1))) fail(std::format("bad region.slice name '{}'", name));
        if (P.param_index(name) >= 0 || names_.count(std::string(name))) fail(std::format("'{}' is declared twice", name));
        auto c = split_call(rhs, false);
        if (!c || c->second.size() != 3) fail(std::format("malformed '{}'", rhs));
        const std::string elem = lt.substr(open + 1, comma - open - 1);
        const std::string len_s = lt.substr(comma + 1, lt.size() - comma - 2);
        const auto n = parse_int(len_s);
        const auto arg_n = parse_int(trim(c->second[2]));
        if (!n || !arg_n || *n < 1 || *n != *arg_n || *n > (int64_t(1) << 32)) {
            fail(std::format("{}: slice length must be a matching literal in [1, 2^32]", c->first));
        }
        const int parent_pi = region(c->second[0]);
        const WParam& parent = P.params[size_t(parent_pi)];
        if (is_mut && !parent.mut) {
            fail(std::format("region.slice_mut: parent '{}' is read-only (ir.slice_mutable)", parent.name));
        }
        if (squash(parent.elem_text) != squash(elem)) {
            fail(std::format("{}: element type '{}' != parent '{}' element '{}'", c->first, elem, parent.name, parent.elem_text));
        }
        const Operand off = typed(c->second[1], Ty::U64, c->first);
        WParam wp;
        wp.name = std::string(name);
        wp.k = WParam::K::Region;
        wp.mut = is_mut;
        wp.elem_f32 = parent.elem_f32;
        wp.es = parent.es;
        wp.elem = parent.elem;
        wp.sdecl = parent.sdecl;
        wp.edecl = parent.edecl;
        wp.is_index = parent.is_index;
        wp.index_domain = parent.index_domain;
        wp.aligned32 = false;
        wp.req_align = 1;
        wp.type_text = std::format("{}<{}, {}>", is_mut ? "region_mut" : "region", elem, *n);
        wp.elem_text = parent.elem_text;
        wp.len_text = std::to_string(*n);
        wp.local = parent.local;
        wp.slice = true;
        wp.slice_parent = parent_pi;
        wp.slot = -1;
        wp.used = true;
        const int pi = int(P.params.size());
        P.params.push_back(std::move(wp));
        SStmt& s = P.stmts[size_t(id)];
        s.op = Op::RegionSlice;
        s.region = pi;
        s.args.push_back(off);
        s.uimm = uint64_t(*n);
        s.obligation = std::format("region.slice {}: [{} .. {} + {}) inside {}", name, trim(c->second[1]), trim(c->second[1]), *n, P.params[size_t(parent_pi)].name);
    }

    // Phase 4.3: a scalar addressed by a field path (nested struct fields `a.b`, literal array elements `a[2]`)
    StructField struct_field(const WParam& r, std::string_view f, std::string_view op) const {
        if (!r.sdecl) fail(std::format("{}: region '{}' is not a region of a @type struct", op, r.name));
        std::string why;
        const auto ref = P.types.resolve_field_path(*r.sdecl, trim(f), &why);
        if (!ref) fail(std::format("{}: {}", op, why));
        if (!parse_scalar(ref->type_name)) {
            fail(std::format("{}: field path '{}' names a {} (load / store its scalar fields or elements)", op, trim(f), ref->type_name));
        }
        StructField x;
        x.name = std::string(trim(f));
        x.type_name = ref->type_name;
        x.offset = ref->offset;
        return x;
    }
    // struct.load_elem / struct.store_elem: the element path `path[k]` of an array<Elem,K> field, k a literal 0..K-1
    static std::string elem_path(std::string_view path, std::string_view k, std::string_view op) {
        const std::string_view kt = trim(k);
        if (kt.empty() || kt.size() > 4 || !std::all_of(kt.begin(), kt.end(), [](char c) { return c >= '0' && c <= '9'; })) {
            fail(std::format("{}: the element index '{}' must be a literal 0..K-1 or an SSA value %k under proof.bounds(%k < K)", op, kt));
        }
        return std::format("{}[{}]", trim(path), kt);
    }

    // Phase 4.7B: an SSA element index %k < K (check_elem_index saw the witness, the hybrid verifier proves it): the access is
    // `path[0]` plus %k * sizeof(Elem). Returns path[0]; %k becomes the last operand once the others are bound.
    std::string elem_base(SStmt& s, const WParam& r, std::string_view path, std::string_view k, std::string_view op) {
        const std::string first = elem_path(path, trim(k).starts_with('%') ? std::string_view("0") : k, op);
        if (!trim(k).starts_with('%')) return first;
        s.elem_es = uint8_t(scalar_size(*parse_scalar(struct_field(r, first, op).type_name)));
        return first;
    }
    void elem_operand(SStmt& s, std::string_view k, std::string_view op) {
        if (s.elem_es != 0) s.args.push_back(typed_any(k, is_unsigned, op, "an unsigned element index"));
    }

    const EnumVariant& enum_variant(const WParam& r, std::string_view v, std::string_view op) const {
        if (!r.edecl) fail(std::format("{}: region '{}' is not a region of a @type enum", op, r.name));
        const EnumVariant* x = r.edecl->find_variant(trim(v));
        if (!x) fail(std::format("{}: enum {} has no variant '{}'", op, r.edecl->name, v));
        return *x;
    }

    static void expect_args(const std::vector<std::string>& a, size_t n, std::string_view op) {
        if (a.size() != n) fail(std::format("{} takes {} operands", op, n));
    }

    // ---- statements --------------------------------------------------------------------
    // Innermost enclosing block context: a wave.for / wave.while body or a wave.if / wave.switch arm.
    // wave.yield always targets it (loop iter values / arm results); it must be the block's last statement.
    struct LoopCtx {
        enum class K : uint8_t { For, While, Arm };
        int stmt;
        std::string affine, terminates;
        bool yielded = false;
        K kind = K::For;
        std::vector<Ty> ytys{};             // wave.yield operand types (exact)
        bool cond_seen = false;           // wave.while: wave.cond(%b) parsed
        std::vector<int>* after = nullptr;  // wave.while: statements after wave.cond go here
    };

    void parse_block(const std::vector<Stmt>& src, std::vector<int>& out0, LoopCtx* loop) {
        std::string last_affine = loop ? loop->affine : std::string();
        std::vector<int>* out = &out0;
        for (size_t si = 0; si < src.size(); ++si) {
            const Stmt& s = src[si];
            const std::string_view h = s.head;
            // Phase 4.7C: every statement this source statement adds (and that no nested one claimed) gets its line
            struct LineStamp {
                Program& P;
                const Stmt& s;
                size_t from;
                ~LineStamp() {
                    for (size_t k = from; k < P.stmts.size(); ++k) {
                        SStmt& x = P.stmts[k];
                        if (x.line != 0 || s.line == 0) continue;
                        x.line = uint32_t(s.line);
                        x.file_id = P.src_file_id;
                        x.inl_line = uint32_t(s.callee_line);
                        x.inl_file_id = s.callee_line != 0 ? source_file_id(P.src_files, s.callee_file) : uint16_t(0);
                    }
                }
            } stamp{P, s, P.stmts.size()};
            if (h.starts_with("proof.")) {
                if (s.has_block) fail("proof statements take no block");
                if (h.starts_with("proof.affine_bounds(")) last_affine = s.head;
                if (h.starts_with("proof.bounds(")) {
                    check_bounds_witness(h);
                    last_affine = s.head;  // the memory obligation of every later access of this block
                }
                continue;
            }
            if (loop && loop->yielded) {
                fail(loop->kind == LoopCtx::K::Arm ? "wave.yield must be the last statement of a wave.if / wave.switch arm"
                                                   : "wave.yield must be the last statement of a loop body");
            }
            if (h.starts_with("wave.for ")) {
                if (!s.has_block) fail("wave.for requires a block");
                out->push_back(parse_for(s));
                continue;
            }
            if (h.starts_with("wave.if ") || h == "wave.if") {
                out->push_back(parse_if(src, si, last_affine));
                continue;
            }
            if (h == "wave.else") fail("wave.else must immediately follow a wave.if block");
            if (h.starts_with("wave.switch ") || h == "wave.switch") {
                out->push_back(parse_switch(s, last_affine));
                continue;
            }
            if (h.starts_with("wave.case ") || h == "wave.default") fail(std::format("'{}' outside a wave.switch", h));
            if (h.starts_with("wave.while ") || h == "wave.while") {
                out->push_back(parse_while(s, last_affine));
                continue;
            }
            if (h.starts_with("wave.cond(")) {
                if (!loop || loop->kind != LoopCtx::K::While || loop->cond_seen || s.has_block) {
                    fail("wave.cond(%b) must appear exactly once, directly inside a wave.while body");
                }
                auto c = split_call(h, false);
                if (!c || c->second.size() != 1) fail("wave.cond(%b) expected");
                P.stmts[size_t(loop->stmt)].cond = typed(c->second[0], Ty::Bool, "wave.cond");
                loop->cond_seen = true;
                out = loop->after;
                continue;
            }
            if (s.has_block) fail(std::format("unexpected block on '{}'", s.head));
            const int id = int(P.stmts.size());
            P.stmts.emplace_back();
            P.stmts[size_t(id)].text = s.head;
            parse_simple(id, h, loop, last_affine);
            out->push_back(id);
        }
        if (loop && !loop->yielded && !loop->ytys.empty()) {
            fail(loop->kind == LoopCtx::K::For   ? "wave.for with iter(...) must end with wave.yield(...)"
                 : loop->kind == LoopCtx::K::While ? "wave.while with iter(...) must end with wave.yield(...)"
                                                   : "a value-producing wave.if / wave.switch arm must end with wave.yield(...)");
        }
    }

    // Phase 2.3: proof.bounds(<idx> < <len>) -- runtime-index bounds witness of a computed index (bitmask-wrapped
    // hash slot, ring position, push cursor, nested sort index). Exactly one strict '<'; both sides are
    // '+' / '-' / '*' expressions over decimal literals, integer @wave / @fn parameters and SSA values that are
    // in scope at the witness; the left side names at least one SSA value. The witness itself emits no code:
    // it becomes the obligation (Silicon Provenance Map layer 0) of every later memory access of its block.
    void check_bounds_witness(std::string_view h) {
        auto c = split_call(h, false);
        if (!c || c->first != "proof.bounds" || c->second.size() != 1) fail(std::format("'{}': expected proof.bounds(<idx> < <len>)", h));
        const std::string_view e = trim(c->second[0]);
        const size_t lt = e.find('<');
        if (lt == std::string_view::npos || e.find('<', lt + 1) != std::string_view::npos || (lt + 1 < e.size() && e[lt + 1] == '=')) {
            fail(std::format("'{}': proof.bounds needs exactly one strict '<' (<idx> < <len>)", h));
        }
        auto side = [&](std::string_view x, bool lhs) {
            x = trim(x);
            if (x.empty()) fail(std::format("'{}': empty side of proof.bounds", h));
            bool value = false, operand = false;
            int depth = 0;
            for (size_t i = 0; i < x.size();) {
                const char ch = x[i];
                if (ch == ' ') {
                    ++i;
                    continue;
                }
                if (ch == '(') {
                    if (operand) fail(std::format("'{}': '(' after an operand in proof.bounds expression '{}'", h, x));
                    ++depth;
                    ++i;
                    continue;
                }
                if (ch == ')') {
                    if (!operand || depth == 0) {
                        fail(std::format("'{}': empty or unbalanced parentheses in proof.bounds expression '{}'", h, x));
                    }
                    --depth;
                    ++i;
                    continue;
                }
                if (ch == '+' || ch == '-' || ch == '*') {
                    if (!operand) fail(std::format("'{}': operator '{}' without a left operand", h, ch));
                    operand = false;
                    ++i;
                    continue;
                }
                size_t j = i + (ch == '%' ? 1 : 0);
                while (j < x.size() && (std::isalnum(static_cast<unsigned char>(x[j])) || x[j] == '_')) ++j;
                const std::string_view tok = x.substr(i, j - i);
                if (tok.empty() || operand) fail(std::format("'{}': malformed proof.bounds expression '{}'", h, x));
                if (tok.front() == '%') {
                    const int v = lookup(tok);  // in scope here (no use is counted: the witness emits no code)
                    if (!is_int(P.values[size_t(v)].ty)) fail(std::format("'{}': {} is not an integer value", h, tok));
                    value = true;
                } else if (tok.front() >= '0' && tok.front() <= '9') {
                    if (!parse_int(tok)) fail(std::format("'{}': malformed literal '{}'", h, tok));
                } else {
                    const int pi = P.param_index(tok);
                    if (pi < 0 || P.params[size_t(pi)].k != WParam::K::Gpr || !is_int(P.params[size_t(pi)].ty)) {
                        fail(std::format("'{}': '{}' is neither an SSA value nor an integer parameter", h, tok));
                    }
                }
                operand = true;
                i = j;
            }
            if (!operand) fail(std::format("'{}': proof.bounds expression '{}' ends with an operator", h, x));
            if (depth != 0) fail(std::format("'{}': unbalanced parentheses in proof.bounds expression '{}'", h, x));
            (void)lhs;
            (void)value;
        };
        side(e.substr(0, lt), true);
        side(e.substr(lt + 1), false);
    }

    // "-> (%r0:T0, %r1:T1)" (types mandatory: an arm result has no init to infer it from)
    std::vector<std::pair<std::string, Ty>> typed_results(std::string_view rest, std::string_view what) {
        std::vector<std::pair<std::string, Ty>> out;
        rest = trim(rest);
        if (rest.empty()) return out;
        if (!rest.starts_with("-> (") || rest.back() != ')') fail(std::format("{}: expected '-> (%r:T, ...)'", what));
        for (const std::string& r : split_top(rest.substr(4, rest.size() - 5), true)) {
            const size_t colon = r.find(':');
            if (colon == std::string::npos) fail(std::format("{}: result '{}' needs a type (%r:T)", what, r));
            const auto t = parse_ty(std::string_view(r).substr(colon + 1));
            if (!t) fail(std::format("{}: unknown result type in '{}'", what, r));
            out.emplace_back(r.substr(0, colon), *t);
        }
        if (out.empty()) fail(std::format("{}: empty result list", what));
        return out;
    }

    // One arm of a wave.if / wave.switch: its own scope; yields exactly `ytys`.
    std::vector<int> parse_arm(const Stmt& src, int id, const std::vector<Ty>& ytys, const std::string& affine) {
        if (!src.has_block) fail(std::format("'{}' requires a block", src.head));
        LoopCtx arm{id, affine, src.head, false, LoopCtx::K::Arm, ytys};
        std::vector<int> body;
        scopes_.emplace_back();
        parse_block(src.body, body, &arm);
        for (int v : scopes_.back()) visible_[size_t(v)] = 0;
        scopes_.pop_back();
        return body;
    }

    // wave.if (%c) [-> (%r:T, ...)] { ... } [wave.else { ... }]   (consumes the sibling wave.else)
    int parse_if(const std::vector<Stmt>& src, size_t& si, const std::string& affine) {
        const Stmt& s = src[si];
        const std::string_view h = s.head;
        const size_t close = h.find(')');
        if (!h.starts_with("wave.if (") || close == std::string_view::npos || !s.has_block) {
            fail(std::format("'{}': expected 'wave.if (%cond) [-> (...)] {{ ... }}'", h));
        }
        const int id = int(P.stmts.size());
        P.stmts.emplace_back();
        P.stmts[size_t(id)].op = Op::If;
        P.stmts[size_t(id)].text = s.head;
        P.stmts[size_t(id)].obligation = "structured wave.if (reconverges at the join)";
        const Operand c = typed(h.substr(9, close - 9), Ty::Bool, "wave.if");
        P.stmts[size_t(id)].args.push_back(c);
        const auto res = typed_results(h.substr(close + 1), "wave.if");
        std::vector<Ty> ytys;
        for (const auto& r : res) ytys.push_back(r.second);
        std::vector<int> then_body = parse_arm(s, id, ytys, affine);
        P.stmts[size_t(id)].body = std::move(then_body);
        if (si + 1 < src.size() && src[si + 1].head == "wave.else") {
            ++si;
            std::vector<int> else_body = parse_arm(src[si], id, ytys, affine);
            P.stmts[size_t(id)].body2 = std::move(else_body);
            P.stmts[size_t(id)].has_else = true;
        } else if (!res.empty()) {
            fail(std::format("'{}': a value-producing wave.if requires a wave.else block", h));
        }
        for (const auto& [name, t] : res) {
            const int r = define(name, t, -1);
            P.stmts[size_t(id)].results.push_back(r);
        }
        return id;
    }

    // wave.switch (%t) [-> (%r:T, ...)] { wave.case <lit> { .. } ... [wave.default { .. }] }
    int parse_switch(const Stmt& s, const std::string& affine) {
        const std::string_view h = s.head;
        const size_t close = h.find(')');
        if (!h.starts_with("wave.switch (") || close == std::string_view::npos || !s.has_block) {
            fail(std::format("'{}': expected 'wave.switch (%tag) [-> (...)] {{ wave.case .. }}'", h));
        }
        const int id = int(P.stmts.size());
        P.stmts.emplace_back();
        P.stmts[size_t(id)].op = Op::Switch;
        P.stmts[size_t(id)].text = s.head;
        P.stmts[size_t(id)].obligation = "structured wave.switch: cmp / je chain (zero jump tables)";
        const Operand t = typed_any(h.substr(13, close - 13), is_int, "wave.switch", "an integer scalar (u8..u64, i8..i64)");
        const Ty tt = operand_ty(t);
        P.stmts[size_t(id)].args.push_back(t);
        P.stmts[size_t(id)].from_ty = tt;
        const auto res = typed_results(h.substr(close + 1), "wave.switch");
        std::vector<Ty> ytys;
        for (const auto& r : res) ytys.push_back(r.second);
        std::set<uint64_t> lits;
        for (size_t k = 0; k < s.body.size(); ++k) {
            const Stmt& arm = s.body[k];
            if (arm.head == "wave.default") {
                if (k + 1 != s.body.size()) fail("wave.default must be the last wave.switch arm");
                std::vector<int> b = parse_arm(arm, id, ytys, affine);
                P.stmts[size_t(id)].body2 = std::move(b);
                P.stmts[size_t(id)].has_else = true;
            } else if (arm.head.starts_with("wave.case ")) {
                const uint64_t v = int_literal(std::string_view(arm.head).substr(10), tt, "wave.case");
                if (!lits.insert(v).second) fail(std::format("'{}': duplicate wave.case literal", arm.head));
                std::vector<int> b = parse_arm(arm, id, ytys, affine);
                P.stmts[size_t(id)].cases.emplace_back(int64_t(v), std::move(b));
            } else {
                fail(std::format("'{}': only wave.case <lit> / wave.default may appear in wave.switch", arm.head));
            }
        }
        if (!res.empty() && !P.stmts[size_t(id)].has_else) fail(std::format("'{}': a value-producing wave.switch requires wave.default", h));
        if (P.stmts[size_t(id)].cases.empty() && !P.stmts[size_t(id)].has_else) fail("wave.switch without arms");
        for (const auto& [name, ty] : res) {
            const int r = define(name, ty, -1);
            P.stmts[size_t(id)].results.push_back(r);
        }
        return id;
    }

    // proof.terminates(max_steps = <const 1..2^40 | u64 param | param + const | param * const>)
    void parse_max_steps(SStmt& W, std::string_view e) {
        e = trim(e);
        auto konst = [](std::string_view t) -> std::optional<uint64_t> {
            t = trim(t);
            if (t.empty() || (t.size() > 1 && t.front() == '0')) return std::nullopt;
            const auto v = parse_int(t);
            if (!v || *v < 1 || uint64_t(*v) > kWhileMaxSteps) return std::nullopt;
            return uint64_t(*v);
        };
        auto u64_param = [&](std::string_view n) -> int {
            const int pi = P.param_index(trim(n));
            if (pi < 0 || P.params[size_t(pi)].k != WParam::K::Gpr || P.params[size_t(pi)].ty != Ty::U64) return -1;
            P.params[size_t(pi)].used = true;
            return pi;
        };
        if (const auto c = konst(e)) {
            W.steps_kind = 0;
            W.steps_const = *c;
            return;
        }
        for (const char op : {'+', '*'}) {
            const size_t p = e.find(op);
            if (p == std::string_view::npos) continue;
            const int pi = u64_param(e.substr(0, p));
            const auto c = konst(e.substr(p + 1));
            if (pi < 0 || !c) break;
            W.steps_kind = op == '+' ? 2 : 3;
            W.steps_param = pi;
            W.steps_const = *c;
            return;
        }
        if (const int pi = u64_param(e); pi >= 0 && e.find_first_of("+*") == std::string_view::npos) {
            W.steps_kind = 1;
            W.steps_param = pi;
            return;
        }
        fail(std::format("proof.terminates(max_steps = {}): expected a constant in [1, 2^40], a u64 parameter, "
                         "or parameter + / * constant", e));
    }

    // wave.while [iter(%a = %x, ...) -> (%r, ...)] { proof.terminates(max_steps = E) ; header ; wave.cond(%b) ; body ; wave.yield(..) }
    int parse_while(const Stmt& src, const std::string& affine) {
        if (!src.has_block) fail("wave.while requires a block");
        const int id = int(P.stmts.size());
        P.stmts.emplace_back();
        P.stmts[size_t(id)].op = Op::While;
        P.stmts[size_t(id)].text = src.head;
        std::string_view h = trim(std::string_view(src.head).substr(10));
        std::vector<std::pair<std::string, std::string>> iters;
        std::vector<std::string> results;
        if (h.starts_with("iter(")) {
            const size_t arrow = h.find(" -> (");
            if (arrow == std::string_view::npos || h.back() != ')') fail("wave.while: iter(...) -> (...) expected");
            for (const std::string& e : split_top(h.substr(5, arrow - 6), false)) {
                const size_t eq = e.find(" = ");
                if (eq == std::string::npos) fail("wave.while: iter(%a = %init) expected");
                iters.emplace_back(e.substr(0, eq), e.substr(eq + 3));
            }
            for (const std::string& r : split_top(h.substr(arrow + 5, h.size() - arrow - 6), false)) results.push_back(r);
            if (results.size() != iters.size()) fail("wave.while: result count != iter count");
        } else if (!h.empty()) {
            fail(std::format("wave.while: unexpected '{}'", h));
        }
        if (src.body.empty() || !src.body.front().head.starts_with("proof.terminates(max_steps = ")) {
            fail("wave.while must begin with proof.terminates(max_steps = <expr>)");
        }
        {
            auto c = split_call(src.body.front().head, false);
            if (!c || c->second.size() != 1) fail("malformed proof.terminates(max_steps = <expr>)");
            parse_max_steps(P.stmts[size_t(id)], std::string_view(c->second[0]).substr(12));
            P.stmts[size_t(id)].obligation = src.body.front().head;
        }
        std::vector<Operand> inits;
        for (const auto& it : iters) {
            inits.push_back(operand(it.second));
            const Operand& o = inits.back();
            if (o.k == Operand::K::Param && P.params[size_t(o.id)].k == WParam::K::Fp) P.params[size_t(o.id)].scalar_use = true;
        }
        scopes_.emplace_back();
        std::vector<int> iv;
        std::vector<Ty> tys;
        for (size_t i = 0; i < iters.size(); ++i) {
            const size_t colon = iters[i].first.find(':');
            Ty t = operand_ty(inits[i]);
            std::string nm = iters[i].first;
            if (colon != std::string::npos) {
                auto dt = parse_ty(std::string_view(nm).substr(colon + 1));
                if (dt && inits[i].k == Operand::K::Imm && imm_fits(inits[i].imm, *dt)) t = *dt;
                if (!dt || *dt != t) fail(std::format("iter '{}' type does not match its init", nm));
                nm = nm.substr(0, colon);
            }
            iv.push_back(define(nm, t, -1));
            tys.push_back(t);
        }
        {
            SStmt& W = P.stmts[size_t(id)];
            W.inits = inits;
            W.iters = iv;
        }
        std::vector<int> head, body;
        LoopCtx lc{id, affine, P.stmts[size_t(id)].obligation, false, LoopCtx::K::While, tys};
        lc.after = &body;
        parse_block(src.body, head, &lc);
        if (!lc.cond_seen) fail("wave.while must contain wave.cond(%b)");
        P.stmts[size_t(id)].body = std::move(head);
        P.stmts[size_t(id)].body2 = std::move(body);
        for (int v : scopes_.back()) visible_[size_t(v)] = 0;
        scopes_.pop_back();
        for (size_t i = 0; i < results.size(); ++i) {
            const int r = define(results[i], tys[i], -1);
            P.stmts[size_t(id)].results.push_back(r);
        }
        return id;
    }

    std::string mem_obligation(int region, const std::string& affine) const {
        const WParam& r = P.params[size_t(region)];
        std::string o = affine.empty() ? std::string("@axiom region bound") : affine;
        o += std::format("; {}:{}", r.name, r.type_text);
        if (r.sealed) o += std::format("; req proof.sealed({})", r.name);
        if (r.mut && !P.writes_text.empty()) o += "; " + P.writes_text;
        return o;
    }

    // Literal of an integer constant: canonical decimal (an optional '-' for signed types), fits t.
    static uint64_t int_literal(std::string_view s, Ty t, std::string_view op) {
        s = trim(s);
        const bool neg = !s.empty() && s.front() == '-';
        uint64_t mag = 0;
        const std::string_view digits = neg ? s.substr(1) : s;
        const auto r = std::from_chars(digits.data(), digits.data() + digits.size(), mag);
        if (digits.empty() || r.ec != std::errc() || r.ptr != digits.data() + digits.size() || (digits.size() > 1 && digits[0] == '0')) {
            fail(std::format("{}: malformed integer literal '{}'", op, s));
        }
        const unsigned w = int_bits(t);
        if (is_signed(t)) {
            const uint64_t lim = uint64_t(1) << (w - 1);  // |min|
            if ((neg && mag > lim) || (!neg && mag >= lim)) fail(std::format("{}: literal '{}' does not fit {}", op, s, ty_name(t)));
            return neg ? uint64_t(0) - mag : mag;  // two's complement, sign-extended to 64 bits
        }
        if (neg || (w < 64 && mag >> w) != 0) fail(std::format("{}: literal '{}' does not fit {}", op, s, ty_name(t)));
        return mag;
    }

    static Ty vec_for(Ty elem, unsigned lanes) {
        if (lanes == 16) {
            if (elem == Ty::F32) return Ty::V16F32;
        } else if (lanes == 8) {
            if (elem == Ty::F32) return Ty::VF32;
            if (elem == Ty::F64) return Ty::V8F64;
            if (elem == Ty::U32) return Ty::VU32;
            if (elem == Ty::I32) return Ty::V8I32;
        } else {
            if (elem == Ty::F64) return Ty::V4F64;
            if (elem == Ty::U64) return Ty::V4U64;
            if (elem == Ty::I64) return Ty::V4I64;
        }
        return Ty::Bool;  // none
    }

    void parse_simple(int id, std::string_view h, LoopCtx* loop, const std::string& affine) {
        auto st = [&]() -> SStmt& { return P.stmts[size_t(id)]; };
        // ---- non-defining statements --------------------------------------------------
        if (h == "wave.return_void") {
            if (loop) fail("wave.return inside a loop or a wave.if / wave.switch arm");
            st().op = Op::ReturnVoid;
            st().obligation = P.first_ensures;
            return;
        }
        if (h.starts_with("wave.return(")) {
            if (loop) fail("wave.return inside a loop or a wave.if / wave.switch arm");
            auto c = split_call(h, false);
            if (!c || c->second.size() != 1) fail("wave.return(%v) expected");
            if (P.ret_type == "void") fail("wave.return(%v) in a '-> void' unit (use wave.return_void)");
            st().op = Op::Return;
            st().args.push_back(typed(c->second[0], P.ret_ty, "wave.return"));
            st().obligation = P.first_ensures;
            return;
        }
        if (h.starts_with("wave.yield(")) {
            if (!loop) fail("wave.yield outside a wave.for / wave.while body or a wave.if / wave.switch arm");
            auto c = split_call(h, false);
            if (loop->kind == LoopCtx::K::Arm && loop->ytys.empty()) fail("wave.yield in a wave.if / wave.switch without results");
            if (loop->kind == LoopCtx::K::While && !loop->cond_seen) fail("wave.yield before wave.cond in a wave.while");
            if (!c || c->second.size() != loop->ytys.size()) {
                fail(loop->kind == LoopCtx::K::Arm ? "wave.yield arity does not match the -> (...) results"
                                                   : "wave.yield arity does not match iter(...)");
            }
            std::vector<Operand> ys;
            for (size_t i = 0; i < c->second.size(); ++i) {
                ys.push_back(typed(c->second[i], loop->ytys[i], "wave.yield"));
            }
            st().op = Op::Yield;
            st().args = std::move(ys);
            st().obligation = loop->terminates;
            loop->yielded = true;
            return;
        }
        if (h.starts_with("call.direct(")) {  // void form
            auto c = split_call(h, true);
            if (!c || c->first != "call.direct") fail(std::format("malformed '{}'", h));
            parse_call_direct(st(), c->second, std::nullopt);
            return;
        }
        if (h.starts_with("call.table(")) {  // v0.1.1 void form
            auto c = split_call(h, true);
            if (!c || c->first != "call.table") fail(std::format("malformed '{}'", h));
            parse_call_table(st(), c->second, std::nullopt);
            return;
        }
        if (h.starts_with("cap.")) {  // Phase 2.4 statement form (the u64 result is discarded)
            auto c = split_call(h, false);
            if (!c) fail(std::format("malformed '{}'", h));
            parse_cap(st(), c->first, c->second, std::nullopt);
            return;
        }
        if (h == "fence.store()") {  // the Minimal TCB proves that it immediately precedes the epilogue of every function with NT stores
            SStmt& s = st();
            s.op = Op::FenceStore;
            s.obligation = "fenced(writes): earlier non-temporal stores are globally visible before return";
            return;
        }
        if (h.starts_with("hint.prefetch_t0(")) {  // never faults, never writes: the index needs no bounds witness
            auto c = split_call(h, false);
            if (!c || c->first != "hint.prefetch_t0") fail(std::format("malformed '{}'", h));
            expect_args(c->second, 2, c->first);
            SStmt& s = st();
            s.op = Op::Prefetch;
            s.region = region(c->second[0]);
            s.index = index(c->second[1]);
            s.obligation = "prefetcht0 is a hint: no fault, no write, no access obligation";
            return;
        }
        if (h.starts_with("store.vec<16>(") || h.starts_with("store.vec<8>(") || h.starts_with("store.vec<4>(") || h.starts_with("store.vec_nt<8>(") || h.starts_with("store.masked<8>(") ||
            h.starts_with("store.masked<4>(") || h.starts_with("store.scalar(") || h.starts_with("store.scalar<") ||
            h.starts_with("struct.store_field(") || h.starts_with("struct.store_elem(") || h.starts_with("enum.store(")) {
            auto c = split_call(h, false);
            if (!c) fail(std::format("malformed '{}'", h));
            const std::string& nm = c->first;
            auto& a = c->second;
            SStmt& s = st();
            if (nm == "store.vec_nt<8>") {  // the 32-byte alignment vmovntps faults without is an @axiom witness, never a claim
                expect_args(a, 3, nm);
                s.op = Op::StoreVec;
                s.nt = true;
                s.align = 32;
                s.region = region(a[0]);
                s.index = index(a[1]);
                const WParam& r = P.params[size_t(s.region)];
                if (!r.mut) fail(std::format("{}: region '{}' is not region_mut", nm, r.name));
                if (!r.elem_f32) fail("store.vec_nt<8> supports f32 regions");
                if (!r.aligned32) fail(std::format("{} on region '{}' without proof.align({}, 32)", nm, r.name, r.name));
                s.scalar_ty = *r.elem;
                s.args.insert(s.args.begin(), typed(a[2], Ty::VF32, nm));
            } else if (nm == "store.vec<16>" || nm == "store.vec<8>" || nm == "store.vec<4>") {
                expect_args(a, 4, nm);
                s.op = Op::StoreVec;
                s.region = region(a[0]);
                s.index = index(a[1]);
                s.align = parse_align(a[3]);
                const WParam& r = P.params[size_t(s.region)];
                if (!r.mut) fail(std::format("{}: region '{}' is not region_mut", nm, r.name));
                const unsigned lanes = nm == "store.vec<16>" ? 16 : nm == "store.vec<8>" ? 8 : 4;
                const Ty vt = r.elem ? vec_for(*r.elem, lanes) : Ty::Bool;
                if (vt == Ty::Bool) fail(lanes == 16 ? "store.vec<16> supports f32 regions" : lanes == 8 ? "store.vec<8> supports f32 / f64 / i32 / u32 regions" : "store.vec<4> supports f64 / i64 / u64 regions");
                if (is_zmm(vt) && !P.allow_evex) fail(std::format("{} requires @silicon[x86_64.avx512_*] + evex_avx512f", nm));
                check_align(r, s.align, "store");
                s.scalar_ty = *r.elem;
                s.args.insert(s.args.begin(), typed(a[2], vt, nm));
            } else if (nm == "store.masked<8>" || nm == "store.masked<4>") {
                expect_args(a, 4, nm);
                s.op = Op::StoreMasked;
                s.region = region(a[0]);
                s.index = index(a[1]);
                const WParam& r = P.params[size_t(s.region)];
                if (!r.mut) fail(std::format("{}: region '{}' is not region_mut", nm, r.name));
                const bool eight = nm == "store.masked<8>";
                if (eight && !r.elem_f32) fail("store.masked<8> supports f32 regions");
                if (!eight && r.elem != Ty::F64) fail("store.masked<4> supports f64 regions");
                s.scalar_ty = *r.elem;
                s.args.push_back(typed(a[2], eight ? Ty::Mask : Ty::Mask4, nm));
                s.args.push_back(typed(a[3], eight ? Ty::VF32 : Ty::V4F64, nm));
            } else if (nm == "store.scalar" || nm.starts_with("store.scalar<")) {
                expect_args(a, 3, nm);
                s.op = Op::StoreScalar;
                s.region = region(a[0]);
                s.index = index(a[1]);
                const WParam& r = P.params[size_t(s.region)];
                if (!r.mut) fail(std::format("{}: region '{}' is not region_mut", nm, r.name));
                const Ty et = region_scalar(r, nm);
                if (nm != "store.scalar") {
                    const auto t = parse_ty(std::string_view(nm).substr(13, nm.size() - 14));
                    if (!t || *t != et) fail(std::format("{} does not match region '{}' ({})", nm, r.name, r.type_text));
                }
                s.scalar_ty = et;
                s.args.push_back(typed(a[2], et, nm));
            } else if (nm == "struct.store_field" || nm == "struct.store_elem") {
                std::string k;
                if (nm == "struct.store_elem") {  // struct.store_elem(R, %i, path, k, %v) == struct.store_field(R, %i, path[k], %v)
                    expect_args(a, 5, nm);
                    k = a[3];
                    a.erase(a.begin() + 3);
                }
                expect_args(a, 4, nm);
                s.op = Op::StoreScalar;
                s.region = region(a[0]);
                s.index = index(a[1]);
                const WParam& r = P.params[size_t(s.region)];
                if (!r.mut) fail(std::format("{}: region '{}' is not region_mut", nm, r.name));
                if (!k.empty()) a[2] = elem_base(s, r, a[2], k, nm);
                const StructField& f = struct_field(r, a[2], nm);
                s.scalar_ty = ty_of(*parse_scalar(f.type_name));
                s.field_off = int64_t(f.offset);
                s.args.push_back(typed(a[3], s.scalar_ty, nm));
                elem_operand(s, k, nm);
            } else {  // enum.store(R, %idx, Variant[, %v0, ...])
                if (a.size() < 3) fail("enum.store(R, %idx, Variant[, %v0, ...]) expected");
                s.op = Op::EnumStore;
                s.region = region(a[0]);
                s.index = index(a[1]);
                const WParam& r = P.params[size_t(s.region)];
                if (!r.mut) fail(std::format("{}: region '{}' is not region_mut", nm, r.name));
                const EnumVariant& v = enum_variant(r, a[2], nm);
                if (a.size() - 3 != v.fields.size()) {
                    fail(std::format("enum.store: variant {}::{} takes {} payload values, got {}", r.edecl->name, v.name, v.fields.size(), a.size() - 3));
                }
                s.scalar_ty = ty_of(r.edecl->tag_type);
                s.field_off = int64_t(r.edecl->tag_offset);
                s.uimm = v.tag;
                for (size_t i = 0; i < v.fields.size(); ++i) {
                    const EnumVariantField& f = v.fields[i];
                    const auto ft = parse_scalar(f.type_name);
                    if (!ft) fail(std::format("enum.store: payload field '{}' is a nested @type", f.name));
                    s.fields.emplace_back(int64_t(r.edecl->payload_offset + f.offset), ty_of(*ft));
                    s.args.push_back(typed(a[3 + i], ty_of(*ft), nm));
                }
            }
            s.obligation = mem_obligation(s.region, affine);
            return;
        }
        // ---- definitions: %name:type = op(args) ---------------------------------------
        const size_t eq = h.find(" = ");
        if (h.empty() || h[0] != '%' || eq == std::string_view::npos) fail(std::format("unknown @wave statement '{}'", h));
        const std::string_view lhs = h.substr(0, eq);
        const size_t colon = lhs.find(':');
        if (colon == std::string_view::npos) fail(std::format("'{}': SSA definitions need a type (%name:type)", lhs));
        if (h.substr(eq + 3).starts_with("local.buf<")) {
            parse_local_buf(id, lhs.substr(0, colon), lhs.substr(colon + 1), h.substr(eq + 3));
            return;
        }
        if (h.substr(eq + 3).starts_with("region.slice(") || h.substr(eq + 3).starts_with("region.slice_mut(")) {
            parse_region_slice(id, lhs.substr(0, colon), lhs.substr(colon + 1), h.substr(eq + 3));
            return;
        }
        const auto ty = parse_ty(lhs.substr(colon + 1));
        if (!ty) fail(std::format("unknown type '{}'", lhs.substr(colon + 1)));
        auto c = split_call(h.substr(eq + 3), false);
        if (!c) fail(std::format("malformed operation '{}'", h.substr(eq + 3)));
        const std::string& op = c->first;
        auto& a = c->second;
        SStmt& s = st();
        s.obligation = P.fp_text;
        auto result = [&](Ty want) {
            if (*ty != want) fail(std::format("{} produces {}, declared {}", op, ty_name(want), ty_name(*ty)));
        };
        auto two = [&](Ty t) {
            s.args.push_back(typed(a[0], t, op));
            s.args.push_back(typed(a[1], t, op));
        };
        if (op == "const.f32") {
            expect_args(a, 1, op);
            result(Ty::F32);
            s.op = Op::ConstF32;
            const std::string str(trim(a[0]));
            float f = 0;
            const auto r = std::from_chars(str.data(), str.data() + str.size(), f);
            if (r.ec != std::errc() || r.ptr != str.data() + str.size()) fail(std::format("bad f32 literal '{}'", str));
            s.fbits = std::bit_cast<uint32_t>(f);
        } else if (op == "const.f64") {
            expect_args(a, 1, op);
            result(Ty::F64);
            s.op = Op::ConstF64;
            const std::string str(trim(a[0]));
            double d = 0;
            const auto r = std::from_chars(str.data(), str.data() + str.size(), d);
            if (r.ec != std::errc() || r.ptr != str.data() + str.size()) fail(std::format("bad f64 literal '{}'", str));
            s.uimm = std::bit_cast<uint64_t>(d);
        } else if (op == "const.u64") {
            expect_args(a, 1, op);
            result(Ty::U64);
            s.op = Op::ConstU64;
            s.uimm = int_literal(a[0], Ty::U64, op);
            s.obligation = P.size_text;
        } else if (op == "const.len") {  // Phase S2: the byte length of an @const table
            expect_args(a, 1, op);
            result(Ty::U64);
            s.op = Op::ConstU64;
            s.uimm = const_table(a[0], op).size;
            s.obligation = std::format("@const {}: declared length", trim(a[0]));
        } else if (op.starts_with("const.load<")) {
            expect_args(a, 2, op);
            const auto et = op.back() == '>' ? parse_ty(std::string_view(op).substr(11, op.size() - 12)) : std::nullopt;
            if (!et || !is_unsigned(*et) || *et == Ty::Bool) fail(std::format("{}: the element type must be u8, u16, u32 or u64", op));
            result(*et);
            const ConstTable& t = const_table(a[0], op);
            const uint32_t n = t.elems(int_bits(*et) / 8);
            if (n == 0) fail(std::format("{}: table '{}' ({} B) does not hold whole {} elements", op, t.name, t.size, ty_name(*et)));
            s.op = Op::ConstLoad;
            s.scalar_ty = *et;
            s.field_off = t.offset;
            s.uimm = n;
            if (const auto k = tcb_detail::parse_u64_literal(a[1])) {  // the full u64 range (an index >= n reads nothing)
                s.args.push_back(Operand{Operand::K::Imm, -1, std::bit_cast<int64_t>(*k)});
            } else {
                s.args.push_back(typed(a[1], Ty::U64, op));
            }
            ++P.const_loads;
            s.obligation = std::format("@const {}: index < {} ? const_pool[{} + index * {}] : 0 (no read out of range)", t.name, n, t.offset,
                                       int_bits(*et) / 8);
        } else if (op == "const.bool") {
            expect_args(a, 1, op);
            result(Ty::Bool);
            s.op = Op::ConstInt;
            if (trim(a[0]) != "true" && trim(a[0]) != "false") fail("const.bool(true|false) expected");
            s.uimm = trim(a[0]) == "true" ? 1 : 0;
        } else if (op.starts_with("const.") && parse_ty(std::string_view(op).substr(6)) &&
                   is_int(*parse_ty(std::string_view(op).substr(6)))) {
            expect_args(a, 1, op);
            const Ty t = *parse_ty(std::string_view(op).substr(6));
            result(t);
            s.op = Op::ConstInt;
            s.uimm = int_literal(a[0], t, op);
        } else if (op == "splat<16,f32>" || op == "splat<8,f64>" || op == "splat<8,f32>" || op == "splat<4,f64>" || op == "splat<8,i32>" || op == "splat<8,u32>") {
            expect_args(a, 1, op);
            const Ty vt = op == "splat<16,f32>" ? Ty::V16F32 : op == "splat<8,f64>" ? Ty::V8F64
                        : op == "splat<8,f32>" ? Ty::VF32 : op == "splat<4,f64>" ? Ty::V4F64
                        : op == "splat<8,i32>" ? Ty::V8I32 : Ty::VU32;
            if (is_zmm(vt) && !P.allow_evex) fail(std::format("{} requires @silicon[x86_64.avx512_*] + evex_avx512f", op));
            const Ty et = (vt == Ty::VF32 || vt == Ty::V16F32) ? Ty::F32
                        : (vt == Ty::V4F64 || vt == Ty::V8F64) ? Ty::F64
                        : vt == Ty::V8I32 ? Ty::I32 : Ty::U32;
            result(vt);
            s.op = Op::Splat;
            Operand o = operand(a[0]);
            if (o.k == Operand::K::Imm ? !imm_fits(o.imm, et) : operand_ty(o) != et) {
                fail(std::format("{} expects an {} operand", op, ty_name(et)));
            }
            s.args.push_back(o);
        } else if (op == "iota<8>") {
            expect_args(a, 0, op);
            if (*ty != Ty::V8I32) result(Ty::VU32);
            s.op = Op::Iota;
            s.obligation = "rodata.lane_iota == [0..7] (verify_rodata)";
        } else if (op == "iota<4>") {
            expect_args(a, 0, op);
            if (*ty != Ty::V4I64) result(Ty::V4U64);
            s.op = Op::Iota4;
            s.obligation = "rodata.lane_iota[0..3] == [0..3] (verify_rodata), vpmovsxdq -> qword lanes";
        } else if (op == "idx.align_down" || op == "idx.rem") {
            expect_args(a, 2, op);
            result(Ty::U64);
            s.op = op == "idx.rem" ? Op::Rem : Op::AlignDown;
            s.args.push_back(typed(a[0], Ty::U64, op));
            auto k = parse_int(a[1]);
            if (!k || *k < 1 || *k > (int64_t(1) << 30) || (*k & (*k - 1)) != 0) fail(std::format("{}: K must be a power of two <= 2^30", op));
            s.uimm = uint64_t(*k);
            s.obligation = P.size_text;
        } else if (op == "iadd" || op == "isub" || op == "imul") {
            expect_args(a, 2, op);
            const bool q4 = (*ty == Ty::V4I64 || *ty == Ty::V4U64) && op != "imul";  // Phase 4.3: vpaddq / vpsubq
            if (!is_int(*ty) && *ty != Ty::VU32 && *ty != Ty::V8I32 && !q4) {
                fail(std::format("{} is an integer scalar / v<8,i32> / v<8,u32> op (iadd / isub also v<4,i64> / v<4,u64>)", op));
            }
            s.op = op == "iadd" ? Op::IAdd : op == "isub" ? Op::ISub : Op::IMul;
            two(*ty);
            s.obligation = P.size_text;
        } else if (op == "ineg") {
            expect_args(a, 1, op);
            if (!is_int(*ty)) fail("ineg is an integer scalar op");
            s.op = Op::INeg;
            s.args.push_back(typed(a[0], *ty, op));
            s.obligation = P.size_text;
        } else if (op == "bit.and" || op == "bit.or" || op == "bit.xor") {
            expect_args(a, 2, op);
            if (!is_gpr_ty(*ty) && !is_ivec(*ty) && !is_mask(*ty)) fail(std::format("{} is an integer / bool / SIMD-integer / mask op", op));
            s.op = op == "bit.and" ? Op::BitAnd : op == "bit.or" ? Op::BitOr : Op::BitXor;
            two(*ty);
            s.obligation = P.size_text;
        } else if (op == "bit.not") {
            expect_args(a, 1, op);
            if (!is_gpr_ty(*ty)) fail("bit.not is an integer / bool scalar op");
            s.op = Op::BitNot;
            s.args.push_back(typed(a[0], *ty, op));
            s.obligation = P.size_text;
        } else if (op == "bit.shl" || op == "bit.shr" || op == "bit.sar") {
            expect_args(a, 2, op);
            if (*ty == Ty::VU32 || *ty == Ty::V8I32) {
                s.op = op == "bit.shl" ? Op::Shl : op == "bit.shr" ? Op::Shr : Op::Sar;
                s.args.push_back(typed(a[0], *ty, op));
                Operand k = operand(a[1]);
                if (k.k != Operand::K::Imm || k.imm < 0 || k.imm >= 32) {
                    fail(std::format("{}: vector shift count must be an immediate in [0, 31]", op));
                }
                s.args.push_back(k);
                s.obligation = "exact: lane-wise 32-bit immediate shift";
            } else {
                if (!is_int(*ty)) fail(std::format("{} is an integer scalar / v<8,u32> / v<8,i32> op", op));
                s.op = op == "bit.shl" ? Op::Shl : op == "bit.shr" ? Op::Shr : Op::Sar;
                s.args.push_back(typed(a[0], *ty, op));
                Operand k = operand(a[1]);
                if (k.k == Operand::K::Imm) {
                    if (k.imm < 0 || k.imm >= int64_t(int_bits(*ty))) fail(std::format("{}: shift count {} outside [0, {})", op, k.imm, int_bits(*ty)));
                } else if (!is_unsigned(operand_ty(k))) {
                    fail(std::format("{}: the shift count must be an unsigned integer (taken modulo {})", op, int_bits(*ty)));
                }
                s.args.push_back(k);
                s.obligation = P.size_text;
            }
        } else if (op == "bit.rol" || op == "bit.ror") {  // Phase 4.3: rotates of u64 / u32, the count masked to 6 / 5 bits
            expect_args(a, 2, op);
            if (*ty != Ty::U64 && *ty != Ty::U32) fail(std::format("{} is defined on u64 / u32 (declared {})", op, ty_name(*ty)));
            s.op = Op::Rot;
            s.kind = uint8_t(op == "bit.ror" ? 1 : 0);
            s.args.push_back(typed(a[0], *ty, op));
            Operand k = operand(a[1]);
            if (k.k == Operand::K::Imm) {
                if (k.imm < 0) fail(std::format("{}: negative rotate count {}", op, k.imm));
                k.imm &= int64_t(int_bits(*ty) - 1);
            } else if (!is_unsigned(operand_ty(k))) {
                fail(std::format("{}: the rotate count must be an unsigned integer (taken modulo {})", op, int_bits(*ty)));
            }
            s.args.push_back(k);
            s.obligation = "exact: rotate of the w-bit pattern, count mod w";
        } else if (op == "imul.hi_u64" || op == "imul.hi_i64") {  // Phase 4.3: mul / imul r64 -> rdx
            expect_args(a, 2, op);
            const bool sg = op == "imul.hi_i64";
            result(sg ? Ty::I64 : Ty::U64);
            s.op = Op::MulHi;
            s.kind = uint8_t(sg ? 1 : 0);
            two(*ty);
            s.obligation = sg ? "exact: floor(a * b / 2^64), signed 128-bit product" : "exact: floor(a * b / 2^64), unsigned 128-bit product";
        } else if (op == "ffloor" || op == "fceil" || op == "ftrunc" || op == "fround") {  // Phase 4.3: vround*
            expect_args(a, 1, op);
            if (!is_float(*ty)) fail(std::format("{} is f32 / f64 / v<8,f32> / v<4,f64>", op));
            s.op = Op::FRound;
            s.uimm = op == "fround" ? 0x08 : op == "ffloor" ? 0x09 : op == "fceil" ? 0x0A : 0x0B;
            s.args.push_back(typed(a[0], *ty, op));
            s.obligation = "exact: IEEE-754 roundToIntegral (nearest-even / floor / ceil / trunc), no exception";
        } else if (op == "bit.popcnt" || op == "bit.ctz" || op == "bit.clz" || op == "bit.bswap") {
            expect_args(a, 1, op);
            if (!is_int(*ty)) fail(std::format("{} is an integer scalar op", op));
            s.op = op == "bit.popcnt" ? Op::Popcnt : op == "bit.ctz" ? Op::Ctz : op == "bit.clz" ? Op::Clz : Op::Bswap;
            s.args.push_back(typed(a[0], *ty, op));
            s.obligation = P.size_text;
        } else if (op == "cmp.eq" || op == "cmp.ne" || op == "cmp.lt" || op == "cmp.le" || op == "cmp.gt" || op == "cmp.ge") {
            expect_args(a, 2, op);
            result(Ty::Bool);
            s.op = Op::Cmp;
            static constexpr std::string_view kCmp[] = {"cmp.eq", "cmp.ne", "cmp.lt", "cmp.le", "cmp.gt", "cmp.ge"};
            s.kind = uint8_t(std::find(std::begin(kCmp), std::end(kCmp), op) - std::begin(kCmp));
            auto ok_cmp = [](Ty t) { return is_gpr_ty(t) || is_fscalar(t); };
            const Operand o0 = operand(a[0]), o1 = operand(a[1]);
            Operand x, y;
            if (o0.k == Operand::K::Imm && o1.k == Operand::K::Imm) {
                s.from_ty = (o0.imm < 0 || o1.imm < 0) ? Ty::I64 : Ty::U64;
                x = typed(a[0], s.from_ty, op);
                y = typed(a[1], s.from_ty, op);
            } else if (o0.k == Operand::K::Imm) {
                y = typed_any(a[1], ok_cmp, op, "an integer / bool / f32 / f64 scalar");
                s.from_ty = operand_ty(y);
                x = typed(a[0], s.from_ty, op);
            } else {
                x = typed_any(a[0], ok_cmp, op, "an integer / bool / f32 / f64 scalar");
                s.from_ty = operand_ty(x);
                y = typed(a[1], s.from_ty, op);
            }
            if (s.from_ty == Ty::Bool && s.kind > uint8_t(CmpK::Ne)) fail(std::format("{}: bool supports cmp.eq / cmp.ne only", op));
            s.args.push_back(x);
            s.args.push_back(y);
        } else if (op == "select.scalar") {
            expect_args(a, 3, op);
            if (!is_gpr_ty(*ty) && !is_fscalar(*ty)) fail("select.scalar selects integer / bool / f32 / f64 scalars");
            s.op = Op::SelectScalar;
            s.args.push_back(typed(a[0], Ty::Bool, op));
            s.args.push_back(typed(a[1], *ty, op));
            s.args.push_back(typed(a[2], *ty, op));
        } else if (op == "fadd" || op == "fsub" || op == "fmul" || op == "fmin" || op == "fmax" || op == "fdiv") {
            expect_args(a, 2, op);
            if (!is_float(*ty)) fail(std::format("{} is f32 / f64 / v<8,f32> / v<4,f64>", op));
            s.op = op == "fadd" ? Op::FAdd : op == "fsub" ? Op::FSub : op == "fmul" ? Op::FMul : op == "fmin" ? Op::FMin : op == "fmax" ? Op::FMax : Op::FDiv;
            two(*ty);
        } else if (op == "ffma") {
            expect_args(a, 3, op);
            if (!is_float(*ty)) fail("ffma is f32 / f64 / v<8,f32> / v<4,f64>");
            s.op = Op::FFma;
            for (int i = 0; i < 3; ++i) s.args.push_back(typed(a[size_t(i)], *ty, op));
        } else if (op == "fsqrt" || op == "fabs" || op == "fneg") {
            expect_args(a, 1, op);
            if (!is_float(*ty)) fail(std::format("{} is f32 / f64 / v<8,f32> / v<4,f64>", op));
            s.op = op == "fsqrt" ? Op::FSqrt : op == "fabs" ? Op::FAbs : Op::FNeg;
            s.args.push_back(typed(a[0], *ty, op));
        } else if (op == "select" || op == "select.vec") {  // Phase 4.3: select.vec spells the same operation
            expect_args(a, 3, op);
            if (*ty != Ty::VF32 && *ty != Ty::V4F64 && *ty != Ty::VU32 && *ty != Ty::V8I32) result(Ty::VF32);
            s.op = Op::Select;
            s.args.push_back(typed(a[0], *ty == Ty::V4F64 ? Ty::Mask4 : Ty::Mask, op));
            s.args.push_back(typed(a[1], *ty, op));
            s.args.push_back(typed(a[2], *ty, op));
        } else if (op == "mask.lt_u32" || op == "mask.lt_u64") {
            expect_args(a, 2, op);
            const bool q = op == "mask.lt_u64";
            result(q ? Ty::Mask4 : Ty::Mask);
            s.op = q ? Op::MaskLt64 : Op::MaskLt;
            const Operand io = operand(a[0]);
            const Ty it = operand_ty(io);
            if (io.k != Operand::K::Val || (q ? (it != Ty::V4U64 && it != Ty::V4I64) : (it != Ty::VU32 && it != Ty::V8I32))) {
                fail(std::format("{}: operand '{}' is {}, expected {}", op, a[0], ty_name(it), q ? "v<4,u64>" : "v<8,u32>"));
            }
            s.args.push_back(io);
            s.args.push_back(typed(a[1], Ty::U64, op));
            const WValue& v = P.values[size_t(s.args[0].id)];
            if (v.def < 0 || P.stmts[size_t(v.def)].op != (q ? Op::Iota4 : Op::Iota)) {
                fail(q ? "mask.lt_u64: the vector operand must be iota<4>() (lanes compared as signed qwords)"
                       : "mask.lt_u32: the vector operand must be iota<8>() (lanes compared as signed dwords)");
            }
            s.obligation = affine.empty() ? P.size_text : affine;
        } else if (op == "mask.lt_f32") {
            expect_args(a, 2, op);
            result(Ty::Mask);
            s.op = Op::MaskLtF;
            s.args.push_back(typed(a[0], Ty::VF32, op));
            s.args.push_back(typed(a[1], Ty::VF32, op));
            s.obligation = "exact: lane l = x_l < y_l, ordered (NaN compares false)";
        } else if (op == "mask.lt_f64") {  // Phase 4.3: vcmppd LT_OQ
            expect_args(a, 2, op);
            result(Ty::Mask4);
            s.op = Op::MaskLtF64;
            s.args.push_back(typed(a[0], Ty::V4F64, op));
            s.args.push_back(typed(a[1], Ty::V4F64, op));
            s.obligation = "exact: lane l = x_l < y_l, ordered (NaN compares false)";
        } else if (op == "mask.all_true<8>" || op == "mask.all_true<4>") {
            expect_args(a, 0, op);
            result(op == "mask.all_true<8>" ? Ty::Mask : Ty::Mask4);
            s.op = Op::MaskAllTrue;
        } else if (op == "reduce.add") {
            expect_args(a, 1, op);
            if (*ty != Ty::F64 && *ty != Ty::I32) result(Ty::F32);
            s.op = Op::ReduceAdd;
            const Operand arg0 = operand(a[0]);
            const Ty aty = operand_ty(arg0);
            const bool is_z = (*ty == Ty::F32 && aty == Ty::V16F32) || (*ty == Ty::F64 && aty == Ty::V8F64);
            if (is_z && !P.allow_evex) fail("reduce.add on 512-bit vector requires @silicon[x86_64.avx512_*] + evex_avx512f");
            const Ty want = is_z ? aty : (*ty == Ty::F64 ? Ty::V4F64 : *ty == Ty::I32 ? Ty::V8I32 : Ty::VF32);
            s.args.push_back(typed(a[0], want, op));
            if (*ty == Ty::I32) s.obligation = "exact: the sum of the 8 lanes mod 2^32";
            else
            s.obligation = P.fp_text +
                           (want == Ty::V8F64 ? "; reduce.add tree 8->4->1; "
                            : want == Ty::V16F32 ? "; reduce.add tree 16->8->1; "
                            : *ty == Ty::F64 ? "; reduce.add tree (v0+v2)+(v1+v3); "
                            : "; reduce.add tree ((v0+v4)+(v2+v6))+((v1+v5)+(v3+v7)); ") +
                           P.first_ensures;
        } else if (op == "reduce.max") {
            expect_args(a, 1, op);
            if (*ty != Ty::F64) result(Ty::F32);
            s.op = Op::ReduceMax;
            const Operand arg0 = operand(a[0]);
            const Ty aty = operand_ty(arg0);
            const bool is_z = (*ty == Ty::F32 && aty == Ty::V16F32) || (*ty == Ty::F64 && aty == Ty::V8F64);
            if (is_z && !P.allow_evex) fail("reduce.max on 512-bit vector requires @silicon[x86_64.avx512_*] + evex_avx512f");
            const Ty want = is_z ? aty : (*ty == Ty::F64 ? Ty::V4F64 : Ty::VF32);
            s.args.push_back(typed(a[0], want, op));
            s.obligation = want == Ty::V8F64 ? "exact: reduce.max tree 8->4->1"
                         : want == Ty::V16F32 ? "exact: reduce.max tree 16->8->1"
                         : *ty == Ty::F64 ? "exact: reduce.max tree fmax(fmax(v0, v2), fmax(v1, v3))"
                                          : "exact: reduce.max tree fmax(fmax(m0, m2), fmax(m1, m3)), m_l = fmax(v_l, v_(l+4))";
        } else if (op == "fexp.fast") {
            expect_args(a, 1, op);
            if (*ty != Ty::F32) result(Ty::VF32);
            s.op = Op::FExp;
            s.args.push_back(typed(a[0], *ty, op));
            s.obligation = "fexp.fast: Cody-Waite reduction + degree-5 minimax, |error| <= 2e-6 * exp(x) over [-80, 80]";
        } else if (op == "flog.fast") {
            expect_args(a, 1, op);
            if (*ty != Ty::F32) result(Ty::VF32);
            s.op = Op::FLog;
            s.args.push_back(typed(a[0], *ty, op));
            s.obligation = "flog.fast: exponent split + degree-7 artanh minimax, |error| < 1e-6 over (0, +inf)";
        } else if (op == "vec.shuffle") {
            expect_args(a, 2, op);
            if (*ty != Ty::VF32 && *ty != Ty::VU32 && *ty != Ty::V8I32 && *ty != Ty::V4F64) {
                fail("vec.shuffle expects v<8,f32> / v<8,u32> / v<8,i32> / v<4,f64>");
            }
            s.op = Op::VecShuffle;
            s.args.push_back(typed(a[0], *ty, op));
            Operand k = operand(a[1]);
            if (k.k != Operand::K::Imm || k.imm < 0 || k.imm > 255) fail("vec.shuffle: immediate control mask must be in [0, 255]");
            s.uimm = uint64_t(k.imm);
            s.obligation = "exact: lane permute by 8-bit immediate control";
        } else if (op == "idot.i8x16") {
            expect_args(a, 4, op);
            result(Ty::V8I32);
            s.op = Op::IDot;
            s.region = region(a[0]);
            s.index = index(a[1]);
            s.region2 = region(a[2]);
            s.index2 = index(a[3]);
            for (const int rg : {s.region, s.region2}) {
                const WParam& r = P.params[size_t(rg)];
                if (r.elem != Ty::I8 || r.es != 1) fail(std::format("{} needs region<i8, Len> operands, '{}' is {}", op, r.name, r.type_text));
            }
            s.scalar_ty = Ty::I8;
            s.obligation = mem_obligation(s.region, affine) + "; " + mem_obligation(s.region2, affine) + "; exact in i32 (no saturation)";
        } else if (op.starts_with("load.scalar<")) {
            expect_args(a, 2, op);
            s.op = Op::LoadScalar;
            s.region = region(a[0]);
            s.index = index(a[1]);
            const WParam& r = P.params[size_t(s.region)];
            const auto et = parse_ty(std::string_view(op).substr(12, op.size() - 13));
            if (!et || !r.elem || *et != *r.elem || !(is_gpr_ty(*et) || is_fscalar(*et))) {
                fail(std::format("{} does not match region '{}' ({})", op, r.name, r.type_text));
            }
            // Phase 1: load.scalar<u32> may define a u64 (a zero-extending load == cast.zext<u64>).
            if (!(*et == Ty::U32 && *ty == Ty::U64)) result(*et);
            s.scalar_ty = *et;
            s.obligation = mem_obligation(s.region, affine);
        } else if (op == "byte.ascii_mask32" || op == "byte.eq_mask32") {
            // 32-byte slice mask: verify_ir requires the dominating proof.bounds(%idx + 31 < Len) witness
            const bool is_eq = op == "byte.eq_mask32";
            expect_args(a, is_eq ? 3 : 2, op);
            result(Ty::U32);
            s.op = is_eq ? Op::ByteEqMask32 : Op::ByteAsciiMask32;
            s.region = region(a[0]);
            s.index = index(a[1]);
            const WParam& r = P.params[size_t(s.region)];
            if (r.elem != Ty::U8 || r.es != 1) fail(std::format("{} needs a region<u8, Len>, '{}' is {}", op, r.name, r.type_text));
            if (s.index.base.k != Operand::K::Val) fail(std::format("{}: the index must be %idx or %idx + <literal>", op));
            s.scalar_ty = Ty::U8;
            if (is_eq) s.args.push_back(typed(a[2], Ty::U8, op));
            s.obligation = mem_obligation(s.region, affine);
        } else if (op == "load.vec<16>" || op == "load.vec<8>" || op == "load.vec<4>") {
            expect_args(a, 3, op);
            s.op = Op::LoadVec;
            s.region = region(a[0]);
            s.index = index(a[1]);
            s.align = parse_align(a[2]);
            const WParam& r = P.params[size_t(s.region)];
            const unsigned lanes = op == "load.vec<16>" ? 16 : op == "load.vec<8>" ? 8 : 4;
            if (lanes == 16 && r.elem != Ty::F32) fail("load.vec<16> needs an f32 region");
            if (lanes == 8 && r.es != 4 && r.elem != Ty::F64) fail("load.vec<8> needs a 32-bit or f64 element region");
            if (lanes == 4 && r.es != 8) fail("load.vec<4> needs a 64-bit element region");
            const Ty vt = r.elem ? vec_for(*r.elem, lanes) : Ty::Bool;
            if (vt == Ty::Bool) fail(std::format("{}: unsupported element type of '{}'", op, r.name));
            if (is_zmm(vt) && !P.allow_evex) fail(std::format("{} requires @silicon[x86_64.avx512_*] + evex_avx512f", op));
            if (!(vt == Ty::VU32 && *ty == Ty::V8I32)) result(vt);
            check_align(r, s.align, "load");
            s.scalar_ty = *r.elem;
            s.obligation = mem_obligation(s.region, affine);
        } else if (op == "load.masked<8>" || op == "load.masked<4>") {
            expect_args(a, 3, op);
            s.op = Op::LoadMasked;
            s.region = region(a[0]);
            s.index = index(a[1]);
            const WParam& r = P.params[size_t(s.region)];
            const bool eight = op == "load.masked<8>";
            s.args.push_back(typed(a[2], eight ? Ty::Mask : Ty::Mask4, op));
            if (eight && r.es != 4) fail("load.masked<8> needs a 32-bit element region");
            if (!eight && r.elem != Ty::F64) fail("load.masked<4> needs an f64 region");
            const Ty vt = r.elem ? vec_for(*r.elem, eight ? 8 : 4) : Ty::Bool;
            if (!(vt == Ty::VU32 && *ty == Ty::V8I32)) result(vt);
            s.scalar_ty = *r.elem;
            s.obligation = mem_obligation(s.region, affine) + " (fault-suppressed: masked-off lanes never touch memory)";
        } else if (op == "gather<8>") {
            expect_args(a, 3, op);
            result(Ty::VF32);
            s.op = Op::Gather;
            s.region = region(a[0]);
            s.args.push_back(typed(a[1], Ty::VU32, op));
            s.args.push_back(typed(a[2], Ty::Mask, op));
            // Sealed domain proof: the index vector must come from a load of a sealed
            // region<index<R>, ...> whose domain is exactly the gathered region R.
            const WValue& iv = P.values[size_t(s.args[0].id)];
            const SStmt* d = iv.def >= 0 ? &P.stmts[size_t(iv.def)] : nullptr;
            if (!d || (d->op != Op::LoadVec && d->op != Op::LoadMasked) ||
                P.params[size_t(d->region)].index_domain != s.region) {
                fail(std::format("gather<8>({}, {}, ..): the index vector must be loaded from a sealed region<index<{}>, ..>",
                                 a[0], a[1], a[0]));
            }
            if (d->op == Op::LoadMasked && !(d->args[0].k == s.args[1].k && d->args[0].id == s.args[1].id)) {
                fail("gather<8>: an index vector from load.masked must be gathered under the same mask");
            }
            const WParam& ir = P.params[size_t(d->region)];
            s.obligation = std::format("req proof.sealed({}); {}:{} => every lane < len({}) (SealedCsrMatrix)", ir.name, ir.name,
                                       ir.type_text, a[0]);
        } else if (op == "struct.load_field" || op == "struct.load_elem") {
            std::string k;
            if (op == "struct.load_elem") {  // struct.load_elem(R, %i, path, k) == struct.load_field(R, %i, path[k])
                expect_args(a, 4, op);
                k = a[3];
                a.pop_back();
            }
            expect_args(a, 3, op);
            s.op = Op::LoadScalar;
            s.region = region(a[0]);
            s.index = index(a[1]);
            const WParam& r = P.params[size_t(s.region)];
            if (!k.empty()) a[2] = elem_base(s, r, a[2], k, op);
            elem_operand(s, k, op);
            const StructField& f = struct_field(r, a[2], op);
            s.scalar_ty = ty_of(*parse_scalar(f.type_name));
            s.field_off = int64_t(f.offset);
            result(s.scalar_ty);
            s.obligation = mem_obligation(s.region, affine) + std::format("; {}.{} @offset({})", r.sdecl->name, f.name, f.offset);
        } else if (op == "enum.tag") {
            expect_args(a, 2, op);
            s.op = Op::LoadScalar;
            s.region = region(a[0]);
            s.index = index(a[1]);
            const WParam& r = P.params[size_t(s.region)];
            if (!r.edecl) fail(std::format("enum.tag: region '{}' is not a region of a @type enum", r.name));
            s.scalar_ty = ty_of(r.edecl->tag_type);
            s.field_off = int64_t(r.edecl->tag_offset);
            result(s.scalar_ty);
            s.obligation = mem_obligation(s.region, affine) + std::format("; {} tag @offset({})", r.edecl->name, r.edecl->tag_offset);
        } else if (op == "enum.payload") {
            expect_args(a, 4, op);
            s.op = Op::LoadScalar;
            s.region = region(a[0]);
            s.index = index(a[1]);
            const WParam& r = P.params[size_t(s.region)];
            const EnumVariant& v = enum_variant(r, a[2], op);
            const EnumVariantField* f = nullptr;
            for (const EnumVariantField& x : v.fields) {
                if (x.name == trim(a[3])) f = &x;
            }
            if (!f) fail(std::format("enum.payload: variant {}::{} has no field '{}'", r.edecl->name, v.name, a[3]));
            const auto ft = parse_scalar(f->type_name);
            if (!ft) fail(std::format("enum.payload: field '{}' is a nested @type", f->name));
            s.scalar_ty = ty_of(*ft);
            s.field_off = int64_t(r.edecl->payload_offset + f->offset);
            result(s.scalar_ty);
            s.obligation = mem_obligation(s.region, affine) +
                           std::format("; {}::{}.{} @offset({}) (inside the {}-byte element)", r.edecl->name, v.name, f->name,
                                       s.field_off, r.edecl->size);
        } else if (op == "udiv.checked" || op == "urem.checked" || op == "sdiv.checked" || op == "srem.checked") {
            expect_args(a, 3, op);
            const bool sg = op[0] == 's';
            if (sg ? (*ty != Ty::I32 && *ty != Ty::I64) : (*ty != Ty::U32 && *ty != Ty::U64)) {
                fail(std::format("{} is defined on {} (declared {})", op, sg ? "i32 / i64" : "u32 / u64", ty_name(*ty)));
            }
            s.op = Op::DivChk;
            s.kind = uint8_t(op == "udiv.checked" ? DivK::UDiv : op == "urem.checked" ? DivK::URem : op == "sdiv.checked" ? DivK::SDiv : DivK::SRem);
            for (int i = 0; i < 3; ++i) s.args.push_back(typed(a[size_t(i)], *ty, op));
            s.obligation = sg ? "#DE-free: divisor == 0 or (INT_MIN, -1) -> fallback (test / cmp -1 / INT_MIN guard)"
                              : "#DE-free: divisor == 0 -> fallback (test; jz guard, xor edx, edx)";
        } else if (op == "call.direct") {
            parse_call_direct(s, a, *ty);
        } else if (op == "call.table") {
            parse_call_table(s, a, *ty);
        } else if (op.starts_with("cap.")) {
            parse_cap(s, op, a, *ty);
        } else if (op.starts_with("cast.zext<") || op.starts_with("cast.sext<") || op.starts_with("cast.trunc<")) {
            expect_args(a, 1, op);
            const size_t lt = op.find('<');
            const auto t = parse_ty(std::string_view(op).substr(lt + 1, op.size() - lt - 2));
            if (!t || !is_int(*t) || op.back() != '>') fail(std::format("{}: target must be an integer type", op));
            result(*t);
            s.op = Op::Cast;
            s.kind = uint8_t(op.starts_with("cast.zext<") ? CastK::Zext : op.starts_with("cast.sext<") ? CastK::Sext : CastK::Trunc);
            const CastK k = CastK(s.kind);
            const Operand x = typed_any(a[0], is_gpr_ty, op, "an integer / bool scalar");
            s.from_ty = operand_ty(x);
            const unsigned ws = int_bits(s.from_ty), wt = int_bits(*t);
            if (k == CastK::Sext && s.from_ty == Ty::Bool) fail("cast.sext: bool has no sign (use cast.zext)");
            if (k != CastK::Trunc && wt < ws) fail(std::format("{}: {} is narrower than the operand {}", op, ty_name(*t), ty_name(s.from_ty)));
            if (k == CastK::Trunc && (wt > ws || s.from_ty == Ty::Bool)) fail(std::format("{}: {} is wider than the operand {}", op, ty_name(*t), ty_name(s.from_ty)));
            s.args.push_back(x);
        } else if (op.starts_with("cast.") || op.starts_with("bitcast.")) {
            expect_args(a, 1, op);
            struct C {
                std::string_view name;
                CastK k;
                Ty from, to;
            };
            static constexpr C kCasts[] = {
                {"cast.i32_to_f32", CastK::I32F32, Ty::I32, Ty::F32},       {"cast.i64_to_f64", CastK::I64F64, Ty::I64, Ty::F64},
                {"cast.i64_to_f32", CastK::I64F32, Ty::I64, Ty::F32},
                {"cast.i32_to_f64", CastK::I32F64, Ty::I32, Ty::F64},       {"cast.f32_to_f64", CastK::F32F64, Ty::F32, Ty::F64},
                {"cast.f64_to_f32", CastK::F64F32, Ty::F64, Ty::F32},       {"cast.f32_to_i32_trunc", CastK::F32I32, Ty::F32, Ty::I32},
                {"cast.f64_to_i64_trunc", CastK::F64I64, Ty::F64, Ty::I64}, {"bitcast.f32_u32", CastK::BitF32U32, Ty::F32, Ty::U32},
                {"bitcast.u32_f32", CastK::BitU32F32, Ty::U32, Ty::F32},    {"bitcast.f64_u64", CastK::BitF64U64, Ty::F64, Ty::U64},
                {"bitcast.u64_f64", CastK::BitU64F64, Ty::U64, Ty::F64},
                // Phase 4.3
                {"cast.u64_to_f64", CastK::U64F64, Ty::U64, Ty::F64},       {"cast.u32_to_f32", CastK::U32F32, Ty::U32, Ty::F32},
                {"cast.u64_to_f32", CastK::U64F32, Ty::U64, Ty::F32},       {"cast.u32_to_f64", CastK::U32F64, Ty::U32, Ty::F64},
                {"cast.f64_to_u64_trunc", CastK::F64U64, Ty::F64, Ty::U64}, {"cast.f32_to_u32_trunc", CastK::F32U32, Ty::F32, Ty::U32},
                {"cast.f32_to_u64_trunc", CastK::F32U64, Ty::F32, Ty::U64},
                {"cast.bitcast_f32_to_u32", CastK::BitF32U32, Ty::F32, Ty::U32}, {"cast.bitcast_u32_to_f32", CastK::BitU32F32, Ty::U32, Ty::F32},
                {"cast.bitcast_f64_to_u64", CastK::BitF64U64, Ty::F64, Ty::U64}, {"cast.bitcast_u64_to_f64", CastK::BitU64F64, Ty::U64, Ty::F64},
                {"cast.v8i32_to_v8f32", CastK::V8I32F32, Ty::V8I32, Ty::VF32}, {"cast.v8f32_to_v8i32_trunc", CastK::V8F32I32, Ty::VF32, Ty::V8I32},
                // v0.1.1: IEEE-754 binary16 (f16) & bfloat16 (bf16) scalar conversions
                {"cast.f32_to_bf16", CastK::F32BF16, Ty::F32, Ty::U16},     {"cast.bf16_to_f32", CastK::BF16F32, Ty::U16, Ty::F32},
                {"cast.f32_to_f16", CastK::F32F16, Ty::F32, Ty::U16},       {"cast.f16_to_f32", CastK::F16F32, Ty::U16, Ty::F32},
                // v0.5.0 (P-4 / M-1): f32 <-> f64 vector conversions
                {"cast.v8f32_lo_to_v4f64", CastK::V8F32LoV4F64, Ty::VF32, Ty::V4F64},
                {"cast.v8f32_hi_to_v4f64", CastK::V8F32HiV4F64, Ty::VF32, Ty::V4F64},
                {"cast.v4f64_to_v8f32", CastK::V4F64V8F32, Ty::V4F64, Ty::VF32},
            };
            const C* cv = nullptr;
            for (const C& x : kCasts) {
                if (x.name == op) cv = &x;
            }
            if (!cv) fail(std::format("unknown @wave operation '{}'", op));
            result(cv->to);
            s.op = Op::Cast;
            s.kind = uint8_t(cv->k);
            s.from_ty = cv->from;
            s.args.push_back(typed(a[0], cv->from, op));
        } else {
            fail(std::format("unknown @wave operation '{}'", op));
        }
        s.dst = define(lhs.substr(0, colon), *ty, id);
        WValue& v = P.values[size_t(s.dst)];
        if (s.op == Op::ConstF32 && s.fbits == 0) v.zero_const = true;
        if (s.op == Op::ConstF64 && s.uimm == 0) v.zero_const = true;
        if (s.op == Op::Splat && s.args[0].k == Operand::K::Val && P.values[size_t(s.args[0].id)].zero_const) v.zero_const = true;
        if (s.op == Op::MaskAllTrue) v.ones_const = true;
    }

    const ConstTable& const_table(std::string_view name, std::string_view op) const {
        const ConstTable* t = P.consts ? P.consts->find(trim(name)) : nullptr;
        if (!t) fail(std::format("{}: '{}' is not an @const table", op, trim(name)));
        return *t;
    }

    // Phase 2.4: cap.<op>(...). Argument kinds: 'R' a region parameter (its base pointer; any element type, the
    // lengths are byte counts), 'W' a region_mut parameter (the host writes into it), 'u' a u64 operand; 'r' / 'w' the same
    // regions followed by an offset and a length (Phase 4.7A: the base pointer is stored, the host adds the offset). The
    // operation's capability must be granted by @cap.grant(...): the compiler never emits an ungranted call.
    void parse_cap(SStmt& s, std::string_view op, const std::vector<std::string>& a, std::optional<Ty> result) {
        // Phase 4.4: the operation table is jot_ir.hpp's kCapOps (ids 1..63, argument kinds u / R / W / Q / P / X / F / I / O / r / w).
        struct Sig {
            uint32_t id;    // CapOpId (0: cap.watchdog_poll, no gate call)
            uint32_t bit;   // required CapBit (several: any one of them)
            std::string_view args;
        };
        std::optional<Sig> found;
        if (op == "cap.watchdog_poll") found = Sig{0, kCapWatchdog, ""};
        else if (op.starts_with("cap.")) {
            if (const CapOpInfo* o = cap_op_info(op.substr(4))) found = Sig{o->id, o->bits, o->sig};
        }
        if (!found) fail(std::format("unknown capability operation '{}' (cap.ungranted_op)", op));
        const Sig* sig = &*found;
        if (a.size() != sig->args.size()) fail(std::format("{} takes exactly {} argument(s)", op, sig->args.size()));
        if ((sig->bit & P.granted_caps) == 0) {
            fail(std::format("{} requires @cap.grant({}), the unit grants @cap.grant({}) (cap.ungranted_op)", op, cap_mask_text(sig->bit),
                             cap_mask_text(P.granted_caps)));
        }
        P.used_caps |= cap_used_bits(sig->bit, P.granted_caps);
        if (sig->id == 0) {
            if (!result || *result != Ty::Bool) fail(std::format("{} defines a bool (%stop:bool = {}())", op, op));
            s.op = Op::WatchdogPoll;
            ++P.cap_polls;
            s.obligation = std::format("@cap.grant({}): cap.watchdog_poll = (*KernelCtx::watchdog_flag != 0) -- two loads, no call, "
                                       "no syscall (SupervisoryWatchdog trip flag, never null)",
                                       cap_mask_text(P.granted_caps));
            return;
        }
        if (result && *result != Ty::U64) fail(std::format("{} returns u64, declared {}", op, ty_name(*result)));
        s.op = Op::CapCall;
        s.uimm = sig->id;
        ++P.cap_io_ops;
        if (sig->args.size() > abi::kCapArgsCore) P.wide_cap_args = true;
        if (sig->id == kOpParallelFor) {
            if (trim(a[3]) == trim(a[4])) fail(std::format("{}: SharedIn and MutOut alias ('{}') (cap.parallel_alias)", op, trim(a[3])));
        }
        for (size_t i = 0; i < a.size(); ++i) {
            const char k = sig->args[i];
            if (k == 'F') {  // Phase 4.4B: the worker id (its row in the read-only kParallelTable), never an address
                const std::string wn(trim(a[i]));
                int fi = -1;
                for (size_t j = 0; j < P.fns.size(); ++j) {
                    if (P.fns[j].name == wn) fi = int(j);
                }
                if (fi < 0) fail(std::format("{}: worker '{}' is not an @fn of this module (cap.parallel_worker)", op, wn));
                const FnSig& w = P.fns[size_t(fi)];
                const auto lit = [](const std::string& t) { return !t.empty() && std::all_of(t.begin(), t.end(), [](char ch) { return ch >= '0' && ch <= '9'; }); };
                const bool ok = !w.void_ret && w.ret_ty == Ty::U64 && w.params.size() == 5 && !w.params[0].region && w.params[0].ty == Ty::U64 &&
                                !w.params[1].region && w.params[1].ty == Ty::U64 && w.params[2].region && !w.params[2].mut && lit(w.params[2].len) &&
                                w.params[3].region && w.params[3].mut && lit(w.params[3].len) && !w.params[4].region && w.params[4].ty == Ty::U64;
                if (!ok) {
                    fail(std::format("{}: worker '{}' must be (begin:u64, end:u64, In:region<T1, N1>, Out:region_mut<T2, N2>, extra:u64) -> u64 "
                                     "with literal N1, N2 (cap.parallel_worker)",
                                     op, wn));
                }
                const auto at = std::find(P.parallel_fns.begin(), P.parallel_fns.end(), uint32_t(fi + 1));
                if (at == P.parallel_fns.end()) fail("internal: parallel worker table");
                s.args.push_back(Operand{Operand::K::Imm, -1, int64_t(at - P.parallel_fns.begin())});
                s.arg_region.push_back(0);
                if (std::find(P.parallel_used.begin(), P.parallel_used.end(), uint32_t(fi + 1)) == P.parallel_used.end()) {
                    P.parallel_used.push_back(uint32_t(fi + 1));
                }
                continue;
            }
            if (sig->id == kOpFfiCallbackAddr && i == 0) {
                const std::string cbn(trim(a[i]));
                int fi = -1;
                for (size_t j = 0; j < P.fns.size(); ++j) {
                    if (P.fns[j].name == cbn) fi = int(j);
                }
                if (fi >= 0) {
                    const FnSig& w = P.fns[size_t(fi)];
                    bool ok = w.params.size() <= kFfiMaxArgs;
                    for (const auto& p : w.params) {
                        if (p.region) ok = false;
                    }
                    if (!ok) {
                        fail(std::format("{}: user @fn '{}' must take 0..{} scalar args (cap.ffi_callback)", op, cbn, kFfiMaxArgs));
                    }
                    const auto at = std::find(P.ffi_cb_fns.begin(), P.ffi_cb_fns.end(), uint32_t(fi + 1));
                    if (at == P.ffi_cb_fns.end()) fail("internal: ffi callback table");
                    s.args.push_back(Operand{Operand::K::Imm, -1, int64_t(kFfiCallbackModes + uint64_t(at - P.ffi_cb_fns.begin()))});
                    s.arg_region.push_back(0);
                    continue;
                }
            }
            if (k == 'u' || (k == 'X' && !is_region_name(a[i]) && !(P.consts && P.consts->find(trim(a[i]))))) {
                s.args.push_back(typed(a[i], Ty::U64, op));
                s.arg_region.push_back(0);
                continue;
            }
            if (const auto t = table_arg(a[i])) {  // const_pool + its offset; the host checks the length against the immutable pool
                if (!cap_kind_read(k)) fail(std::format("{}: @const table '{}' is immutable, the host may write this argument (ir.const_mutable)", op, trim(a[i])));
                s.args.push_back(*t);
                s.arg_region.push_back(1);
                continue;
            }
            const int pi = region(a[i]);
            if (cap_kind_written(k) && !P.params[size_t(pi)].mut) {
                fail(std::format("{}: region '{}' is written by the host and must be region_mut", op, trim(a[i])));
            }
            s.args.push_back(Operand{Operand::K::Param, pi});
            s.arg_region.push_back(1);
        }
        s.obligation = std::format("@cap.grant({}): {} -> KernelCtx.cap_args[0..{}), rdx = &KernelCtx, mov ecx, {} ; call __jot_cap_gate "
                                   "(sealed 24-byte gate; host re-checks permission, quota, region bounds and sandbox)",
                                   cap_mask_text(P.granted_caps), op, a.size(), sig->id);
    }

    // call.direct(<fn>, a0, a1, ...): a @fn of this @module. Scalar arguments are typed exactly by the
    // callee signature; a region argument names a region parameter of the caller with the same element
    // type, compatible mutability (region_mut is needed for a region_mut parameter) and the same length
    // once the callee's parameter names in its length expression are bound to the call's arguments, or a literal length >= the
    // callee's literal one (Phase 4.7B: region<T, 1024> where region<T, 256> is expected).
    void parse_call_direct(SStmt& s, const std::vector<std::string>& a, std::optional<Ty> result) {
        if (a.empty()) fail("call.direct(<fn>, args...) expected");
        const std::string callee(trim(a[0]));
        int fi = -1;
        for (size_t i = 0; i < P.fns.size(); ++i) {
            if (P.fns[i].name == callee) fi = int(i);
        }
        if (fi < 0) fail(std::format("call.direct: '{}' is not a @fn of this @module", callee));
        const FnSig& f = P.fns[size_t(fi)];
        if (a.size() - 1 != f.params.size()) {
            fail(std::format("call.direct({}): {} arguments for {} parameters", callee, a.size() - 1, f.params.size()));
        }
        auto squash = [](std::string_view x) {
            std::string o;
            for (char ch : x) {
                if (ch != ' ') o.push_back(ch);
            }
            return o;
        };
        auto ident_char = [](char ch) { return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_'; };
        s.op = Op::Call;
        s.callee = fi + 1;
        for (size_t i = 0; i < f.params.size(); ++i) {
            const FnSig::Param& q = f.params[i];
            const std::string_view arg = trim(a[i + 1]);
            if (q.region) {
                const std::optional<Operand> table = table_arg(arg);  // Phase 4.7B: an immutable region<u8, size>
                const int pi = table ? -1 : region(arg);
                WParam tr;
                if (table) {
                    tr.elem_text = "u8";
                    tr.len_text = std::to_string(P.consts->tables[size_t(table->id)].size);
                    if (q.mut) fail(std::format("call.direct({}): parameter '{}' is region_mut, the @const table '{}' is immutable (ir.const_mutable)", callee, q.name, arg));
                }
                const WParam& r = table ? tr : P.params[size_t(pi)];
                if (squash(r.elem_text) != squash(q.elem)) {
                    fail(std::format("call.direct({}): region '{}' has element {}, parameter '{}' expects {}", callee, arg, r.elem_text, q.name, q.elem));
                }
                if (q.mut && !r.mut) fail(std::format("call.direct({}): parameter '{}' is region_mut, '{}' is read-only", callee, q.name, arg));
                // bind the callee's length expression to the call's arguments
                std::string bound;
                for (size_t c = 0; c < q.len.size();) {
                    if (ident_char(q.len[c]) && !(q.len[c] >= '0' && q.len[c] <= '9')) {
                        size_t e = c;
                        while (e < q.len.size() && ident_char(q.len[e])) ++e;
                        const std::string id = q.len.substr(c, e - c);
                        bool sub = false;
                        for (size_t j = 0; j < f.params.size(); ++j) {
                            if (f.params[j].name == id) {
                                bound += std::string(trim(a[j + 1]));
                                sub = true;
                            }
                        }
                        if (!sub) bound += id;
                        c = e;
                    } else {
                        bound.push_back(q.len[c++]);
                    }
                }
                // Phase 4.7B: a longer region is a region of the shorter length too (both literal)
                const auto have = tcb_detail::parse_uint(r.len_text), need = tcb_detail::parse_uint(bound);
                if (squash(bound) != squash(r.len_text) && !(have && need && *have >= *need)) {
                    fail(std::format("call.direct({}): region '{}' has length {}, parameter '{}' is bound to length {}", callee, arg,
                                     r.len_text, q.name, bound));
                }
                s.args.push_back(table ? *table : Operand{Operand::K::Param, pi});
                s.arg_region.push_back(1);
            } else {
                s.args.push_back(typed(arg, q.ty, "call.direct"));
                s.arg_region.push_back(0);
            }
        }
        if (result) {
            if (f.void_ret) fail(std::format("call.direct({}): '{}' returns void", callee, callee));
            if (*result != f.ret_ty) fail(std::format("call.direct({}) returns {}, declared {}", callee, ty_name(f.ret_ty), ty_name(*result)));
        }
        P.has_calls = true;
        s.obligation = std::format("call.direct {} (abi.call_graph: acyclic, depth / stack bounded; @fn proof.stack_bound({}))", f.name,
                                   f.stack_bound);
    }

    // v0.1.1: call.table(%idx, [fn0, fn1, ...], args...): zero-indirect-branch static-allowlist CFI dispatch.
    // All targets in [fn0, ...] must be @fns of this @module with identical signatures; %idx must be u64 < K (proven by Tier 2).
    void parse_call_table(SStmt& s, const std::vector<std::string>& a, std::optional<Ty> result) {
        if (a.size() < 2) fail("call.table(%idx, [fn0, ...], args...) expected");
        const Operand idx_op = typed(a[0], Ty::U64, "call.table");
        const std::string_view tbl = trim(a[1]);
        if (tbl.size() < 2 || tbl.front() != '[' || tbl.back() != ']') {
            fail(std::format("call.table: target list '{}' must be [fn0, ...]", tbl));
        }
        const auto tnames = split_top(tbl.substr(1, tbl.size() - 2), false);
        if (tnames.empty() || tnames.size() > 64) fail("call.table: target list must contain 1..64 @fn names");
        auto squash = [](std::string_view x) {
            std::string o;
            for (char ch : x) {
                if (ch != ' ') o.push_back(ch);
            }
            return o;
        };
        std::vector<int> targets;
        const FnSig* first = nullptr;
        for (const std::string& tn : tnames) {
            int fi = -1;
            for (size_t i = 0; i < P.fns.size(); ++i) {
                if (P.fns[i].name == tn) fi = int(i);
            }
            if (fi < 0) fail(std::format("call.table: '{}' is not a @fn of this @module", tn));
            const FnSig& f = P.fns[size_t(fi)];
            if (!first) {
                first = &f;
            } else {
                bool same = f.void_ret == first->void_ret && (f.void_ret || f.ret_ty == first->ret_ty) && f.params.size() == first->params.size();
                for (size_t pi = 0; same && pi < first->params.size(); ++pi) {
                    const auto& p0 = first->params[pi];
                    const auto& p1 = f.params[pi];
                    same = p0.region == p1.region && p0.mut == p1.mut &&
                           (p0.region ? (squash(p0.elem) == squash(p1.elem) && squash(p0.len) == squash(p1.len)) : p0.ty == p1.ty);
                }
                if (!same) fail(std::format("call.table: target '{}' signature differs from '{}'", f.name, first->name));
            }
            targets.push_back(fi + 1);
        }
        std::vector<std::string> synth;
        synth.push_back(first->name);
        for (size_t i = 2; i < a.size(); ++i) synth.push_back(a[i]);
        parse_call_direct(s, synth, result);
        s.op = Op::CallTable;
        s.call_targets = std::move(targets);
        s.args.insert(s.args.begin(), idx_op);  // s.args[0] = idx; s.args[1..] = call arguments matching s.arg_region[0..]
        s.obligation = std::format("call.table[{}] (static CFI allowlist, 0 indirect branches, idx < {})", s.call_targets.size(), s.call_targets.size());
    }

    // wave.for %iv = LB to UB step S [unroll(U)] [iter(%a = %x, ...) -> (%r, ...)]
    int parse_for(const Stmt& src) {
        const int id = int(P.stmts.size());
        P.stmts.emplace_back();
        P.stmts[size_t(id)].text = src.head;
        P.stmts[size_t(id)].op = Op::For;
        std::string_view h = std::string_view(src.head).substr(9);
        auto take_until = [&](std::string_view sep) {
            const size_t p = h.find(sep);
            if (p == std::string_view::npos) fail(std::format("wave.for: expected '{}' in '{}'", sep, src.head));
            const std::string_view r = h.substr(0, p);
            h = h.substr(p + sep.size());
            return trim(r);
        };
        const std::string_view iv = take_until(" = ");
        const std::string_view lb = take_until(" to ");
        const std::string_view ub = take_until(" step ");
        size_t sp = h.find(' ');
        const std::string_view step = sp == std::string_view::npos ? h : h.substr(0, sp);
        h = sp == std::string_view::npos ? std::string_view() : h.substr(sp + 1);
        auto S = parse_int(step);
        if (!S || *S < 1 || *S > 64 || (*S & (*S - 1)) != 0) fail("wave.for: step must be a power of two in [1, 64]");
        uint32_t U = 1;
        if (h.starts_with("unroll(")) {
            const size_t e = h.find(')');
            const std::string_view uarg = trim(h.substr(7, e - 7));
            if (uarg == "auto") {
                U = P.default_unroll;
            } else {
                auto u = parse_int(uarg);
                if (!u || (*u != 1 && *u != 2 && *u != 4 && *u != 8)) fail("wave.for: unroll(1|2|4|8|auto) expected");
                U = uint32_t(*u);
            }
            h = trim(h.substr(e + 1));
        }
        std::vector<std::pair<std::string, std::string>> iters;
        std::vector<std::string> results;
        if (h.starts_with("iter(")) {
            const size_t arrow = h.find(" -> (");
            if (arrow == std::string_view::npos || h.back() != ')') fail("wave.for: iter(...) -> (...) expected");
            const std::string_view it = h.substr(5, arrow - 6);
            for (const std::string& e : split_top(it, false)) {
                const size_t eq = e.find(" = ");
                if (eq == std::string::npos) fail("wave.for: iter(%a = %init) expected");
                iters.emplace_back(e.substr(0, eq), e.substr(eq + 3));
            }
            for (const std::string& r : split_top(h.substr(arrow + 5, h.size() - arrow - 6), false)) results.push_back(r);
            if (results.size() != iters.size()) fail("wave.for: result count != iter count");
            h = {};
        }
        if (!trim(h).empty()) fail(std::format("wave.for: unexpected '{}'", h));

        SStmt tmp;
        tmp.step = uint32_t(*S);
        tmp.unroll = U;
        tmp.lb = operand(lb);
        tmp.ub = operand(ub);
        if (operand_ty(tmp.lb) != Ty::U64 || operand_ty(tmp.ub) != Ty::U64) fail("wave.for bounds must be u64");
        if (tmp.lb.k == Operand::K::Imm && tmp.lb.imm < 0) fail("wave.for: negative lower bound");
        if (tmp.ub.k == Operand::K::Imm && tmp.ub.imm < 0) fail("wave.for: negative upper bound");
        for (const auto& [name, init] : iters) {
            tmp.inits.push_back(operand(init));
            const Operand& o = tmp.inits.back();
            if (o.k == Operand::K::Param && P.params[size_t(o.id)].k == WParam::K::Fp) P.params[size_t(o.id)].scalar_use = true;
        }
        // body scope: iv + iter values
        scopes_.emplace_back();
        tmp.iv = define(iv, Ty::U64, -1);
        for (size_t i = 0; i < iters.size(); ++i) {
            const size_t colon = iters[i].first.find(':');
            Ty t = operand_ty(tmp.inits[i]);
            std::string nm = iters[i].first;
            if (colon != std::string::npos) {
                auto dt = parse_ty(std::string_view(nm).substr(colon + 1));
                if (dt && tmp.inits[i].k == Operand::K::Imm && imm_fits(tmp.inits[i].imm, *dt)) t = *dt;
                if (!dt || *dt != t) fail(std::format("iter '{}' type does not match its init", nm));
                nm = nm.substr(0, colon);
            }
            tmp.iters.push_back(define(nm, t, -1));
        }
        LoopCtx lc{id, {}, {}, false};
        for (int v : tmp.iters) lc.ytys.push_back(P.values[size_t(v)].ty);
        for (const Stmt& b : src.body) {
            if (b.head.starts_with("proof.terminates(") && lc.terminates.empty()) lc.terminates = b.head;
            if (b.head.starts_with("proof.affine_bounds(") && lc.affine.empty()) lc.affine = b.head;
        }
        {
            SStmt& L = P.stmts[size_t(id)];
            L.step = tmp.step;
            L.unroll = tmp.unroll;
            L.lb = tmp.lb;
            L.ub = tmp.ub;
            L.inits = tmp.inits;
            L.iv = tmp.iv;
            L.iters = tmp.iters;
            L.obligation = lc.terminates.empty() ? std::string("proof.terminates") : lc.terminates;
        }
        std::vector<int> body;
        parse_block(src.body, body, &lc);
        P.stmts[size_t(id)].body = std::move(body);
        // close the body scope: only the results stay visible
        for (int v : scopes_.back()) visible_[size_t(v)] = 0;
        scopes_.pop_back();
        for (size_t i = 0; i < results.size(); ++i) {
            const int r = define(results[i], P.values[size_t(tmp.iters[i])].ty, -1);
            P.stmts[size_t(id)].results.push_back(r);
        }
        return id;
    }
};

// =====================================================================================
// 2. MIR (machine IR over virtual registers)
// =====================================================================================
enum class MOp : uint8_t {
    Entry, Label, Jmp, Jcc, Ret, LoopMark,
    Mov, MovImm, LoadQ, LoadD, StoreQ, StoreD, Lea, Alu, AluI, CmpRR, TestRR, Shr, Dec, Inc,
    VCopy, VZero, VOnes, VLoad, VLoadDQ, VStore, VLoadSS, VStoreSS, VBcastMem, VBcastReg, VMovD, VPBcastD,
    VPCmpGtD, VMaskLoad, VPMaskLoad, VMaskStore, VGather, VBin, VBinSS, VFma, VBlend, VExtract, VShuf,
    // Phase 2.1 (GPR)
    LoadInt,    // sub: ExtK-like load kind (movzx/movsx m8/m16, mov r32 m32, movsxd m32, mov r64 m64)
    StoreInt,   // sub: width in bytes (1, 2, 4, 8)
    Ext,        // sub: ExtK (movzx/movsx r8/r16, mov r32 r32, movsxd r32)
    Setcc,      // sub: condition (low byte of def; an Ext ZX8 follows)
    Cmov,       // rmw, sub: condition
    Neg, Not, Bswap,           // rmw
    ShiftI,     // rmw, sub: group-2 digit (4 shl, 5 shr, 7 sar), imm: count
    ShiftCL,    // rmw, sub: digit, u0: count (precolored rcx)
    ShiftX,     // def = u0 shl / shr / sar (u1 mod 64), sub: digit (BMI2 shlx / shrx / sarx r64)
    Imul,       // rmw, u0: source
    ImulI,      // def = u0 * imm
    BitUn,      // sub: 0 popcnt, 1 tzcnt (l: r64, else r32), 2 lzcnt
    // Phase 2.1 (vector / FP)
    VMovQ, VMovToGp, VLoadSD, VStoreSD, VBcastMemSD, VBcastRegSD, VPBcastQ, VPCmpGtQ, VPMovSxDQ,
    VLoadPD, VStorePD, VMaskLoadPD, VMaskStorePD, VSqrt, VCvtSI, VCvtF, VCvtT, VPInt, Ucomis,
    VPBcastB,    // ymm = 32 x the low byte of xmm u0
    VPCmpEqB,    // ymm = per-byte (u0 == [m] | u1) ? 0xFF : 0
    VPMovMskB,   // r32 = the 32 byte sign bits of ymm u0 (zero-extends)
    VMovMskPS,   // r32 = the 8 f32 lane sign bits of ymm u0 (zero-extends)
    // Phase 2.2
    Call,        // call rel32 to @fn imm (1-based); ex: fixed argument registers; def: fixed rax / xmm0 result (or -1)
    DivGuard,    // u0: dividend (fixed rax), u1: divisor; def: quotient (rax) / remainder (rdx); defs_extra: the other
                 // of rax / rdx (+ the INT_MIN scratch, signed); sub: signed; l: 64-bit; label: skip (fallback path)
    SpillLoad,   // def <- [rsp + 16*X + imm]; sub: 0 GPR (8 B), 1 scalar f32 / f64 (8 B, vmovsd), 2 YMM (32 B, vmovups)
    SpillStore,  // [rsp + 16*X + imm] <- u0; sub as SpillLoad
    // Phase 2.4
    CapCall,     // `mov ecx, imm ; call __jot_cap_gate` (imm = CapOpId); ex: rdx = &KernelCtx; def: fixed rax result
    // Opt-B
    CmpMem,      // 64-bit compare with a folded region load; sub: 0 cmp [m], u0 ; 1 cmp u0, [m]
    // Phase 3.1
    VStoreNT,    // vmovntps [m], ymm u0 (32-byte aligned)
    SFence,
    // Phase 3.2
    Prefetch,    // prefetcht0 [m]
    // Phase 3.3
    VPMovSxBW,   // ymm = 16 x sign-extended i8 [m]
    VPSllDI,     // ymm = u0 << imm per dword
    VCvtTPS2DQ,  // ymm = 8 x i32 trunc(f32 u0)
    VCvtDQ2PS,   // ymm = 8 x f32(i32 u0)
    VPShufD,     // xmm = vpshufd(u0, imm)
    VCmpPS,      // ymm = per lane (u0 <pred imm> u1) ? all ones : 0  (Phase 4.1: 0x11 LT_OQ)
    VExtractI,   // xmm = upper 128 bits of the integer ymm u0
    // Phase S2
    ConstLoad,   // Asm::const_load: def (early clobber) <- u0 < imm ? T const_pool[off + u0 * sub] : 0; u1: &KernelCtx ;
                 // m.disp: off ; sub: element bytes
    ConstPtr,    // Asm::const_ptr: def <- const_pool + m.disp (a table of the pool); u1: &KernelCtx
    // Phase 4.3
    VRound,      // vround{ss,sd,ps,pd} def, u0, u0, sub (imm8 0x08..0x0B); l: packed (VEX.L), dbl
    MulHi,       // mul / imul u1 (one operand): u0 fixed rax, def fixed rdx (high half), defs_extra: rax (low half); sub: signed
    LocalLea,    // def = rsp + 16*X + imm: the base of a local.buf (its local-area offset imm)
    LocalStore,  // [rsp + 16*X + imm] <- ymm u0 (vmovups, 32 B): local.buf zero initialization
    // v0.5.0 (P-4 / M-1): SIMD shifts, f32<->f64 conversions, shuffles
    VPSrlDI,     // ymm = u0 >> imm per dword (logical)
    VPSraDI,     // ymm = u0 >> imm per dword (arithmetic)
    VCvtPS2PD,   // ymm = 4 x f64(xmm u0)
    VCvtPD2PS,   // xmm = 4 x f32(ymm u0) (upper 128 zeroed)
    VPermIlPS,   // ymm = vpermilps(u0, imm8)
    VPermPD,     // ymm = vpermpd(u0, imm8)
    // v0.5.4 (M-3): AVX-512F 512-bit ZMM upper-half extract
    VExtractZ,   // ymm = vextractf64x4(zmm u0, 1)
};

enum class ExtK : uint8_t { ZX8, SX8, ZX16, SX16, ZX32, SX32, Q64 };

// VZero: vxorps ; ImmF: a scalar f32 / f64 bit pattern through a GPR (mov r, imm ; vmovd / vmovq)
// ImmBcast: 8 copies of a 32-bit pattern (mov r, imm ; vmovd ; vbroadcastss)
enum class Remat : uint8_t { None, CtxQword, CtxF32, CtxBcast, Iota, Imm, CtxF64, CtxBcastSD, Iota4, VZero, ImmF32, ImmF64, ImmBcast };

struct VReg {
    bool vec = false;
    int fixed = -1;  // precolored physical register
    Remat remat = Remat::None;
    int32_t off = 0;   // KernelCtx offset (Ctx*) ; Imm: see imm
    int64_t imm = 0;
    int level = 0;     // remat split level already applied
    // Phase 2.2
    bool narrow = false;    // scalar f32 / f64 value: only the low 64 bits are live (xmm6..15 survive a call)
    bool zmm = false;       // v0.5.4 (M-3): 512-bit ZMM vector register (v<16,f32> / v<8,f64>)
    uint16_t forbid = 0;    // physical registers this vreg may never occupy (e.g. a divisor: rax, rdx)
    bool no_spill = false;  // spill temporary (never spilled again)
    bool counter = false;   // Opt-B: loop induction value / bound / step budget (Tier 3 ranks the register itself)
};

struct MMem {
    int base = -1, index = -1;
    uint8_t scale = 1;
    int32_t disp = 0;
};

struct MInst {
    MOp op{};
    int def = -1;
    bool rmw = false;  // def is also read (two-address / merge)
    std::array<int, 3> u{-1, -1, -1};
    int clob = -1;     // additionally overwritten (vgatherdps mask)
    bool has_mem = false;
    MMem m{};
    int64_t imm = 0;
    uint8_t sub = 0;   // ALU digit / VEX opcode / condition
    bool l = true;     // VEX.L / 64-bit operand size for GPR ops
    int label = -1;
    int prov = -1;
    int loop = -1;
    bool align = false;
    int tag = -1;      // loop record: Label (start) / back-edge Jcc (end)
    std::vector<int> defs_extra{};  // Entry: fixed parameter registers
    bool dbl = false;  // f64 / v<4,f64> / v<8,f64> form (pd / sd) of an FP instruction
    bool zmm = false;  // v0.5.4 (M-3): 512-bit EVEX ZMM form
    std::vector<int> ex{};  // Phase 2.2: additional uses (call.direct argument registers)
    bool literal_cmp = false;  // Opt-B: keep `cmp r, 0` (the only compare of a one-literal wave.switch dispatch)
    bool flags_dead = false;   // Opt-B (peephole()): no later instruction reads the flags this one would overwrite
    bool skip = false;         // Opt-B (peephole()): redundant after register allocation, not encoded
};

struct MLoop {
    int parent = -1;
    bool leaf = false;
    std::string name;
};

struct Prov {
    std::string l2, l0;
    uint32_t line = 0, inl_line = 0;  // Phase 4.7C: the source of the statement being lowered
    uint16_t file_id = 0, inl_file_id = 0;
};

// =====================================================================================
// 2a. lowering
// =====================================================================================
class Lowerer {
public:
    // thrifty: none of the Opt-B forms that lengthen a live range (fused compares, shared expressions, loop-invariant
    // FP values in registers, if-conversion). compile_wave_unit() retries with it when no allocation exists otherwise.
    explicit Lowerer(const Program& p, bool thrifty = false) : P(p), thrifty_(thrifty) {}

    std::vector<MInst> code;
    std::vector<VReg> vregs;
    std::vector<MLoop> loops;
    std::vector<Prov> prov;
    std::vector<std::string> loop_names;  // per loop tag
    int n_labels = 0;
    int ctx = -1, rodata = -1;
    int ctx_fixed = -1, rodata_fixed = -1;  // the precolored r9 entry vregs ctx / rodata are copied from

    void lower() {
        val_vreg_.assign(P.values.size(), -1);
        isum_.clear();
        local_pow2_.clear();
        pow2_vec_.clear();
        movmsk_src_.clear();
        local_movmsk_.clear();
        movmsk_lanes_.clear();
        fold_.assign(P.values.size(), -1);
        param_vreg_.assign(P.params.size(), -1);
        plan();
        // ---- entry: fixed ABI registers -> virtual registers ------------------------------
        cur_prov_ = add_prov(P.abi.text, P.abi.spill ? "abi.spill_frame: canonical Win64 prologue (callee-saved pushes, sub rsp, xmm saves)"
                                                     : "abi.reg_graph: Win64 volatile leaf (zero stack traffic)");
        MInst e;
        e.op = MOp::Entry;
        std::vector<std::pair<int, int>> moves;  // (vreg, fixed)
        auto fixed_gpr = [&](int phys) {
            const int f = new_vreg(false);
            vregs[size_t(f)].fixed = phys;
            e.defs_extra.push_back(f);
            return f;
        };
        int fctx = -1, frod = -1, fhid = -1;
        if (P.abi.ctx_reg >= 0) fctx = fixed_gpr(P.abi.ctx_reg);
        if (P.abi.rodata_reg >= 0) frod = fixed_gpr(P.abi.rodata_reg);
        if (P.is_fn && P.hidden_ctx) fhid = fixed_gpr(x64::R10);  // Phase 2.4: &KernelCtx of the caller (hidden r10)
        std::vector<int> fparam(P.params.size(), -1);
        for (size_t i = 0; i < P.params.size(); ++i) {
            if (P.params[i].in_reg >= 0) {
                fparam[i] = fixed_gpr(P.params[i].in_reg);
            } else if (P.params[i].fp_reg >= 0) {  // @fn f32 / f64 argument register
                const int f = new_vreg(true);
                vregs[size_t(f)].fixed = P.params[i].fp_reg;
                vregs[size_t(f)].narrow = true;
                e.defs_extra.push_back(f);
                fparam[i] = f;
            }
        }
        emit(std::move(e));
        if (fctx >= 0) ctx = mov_from(fctx);
        if (frod >= 0) rodata = mov_from(frod);
        ctx_fixed = fctx;
        rodata_fixed = frod;
        // Phase 2.4: the KernelCtx capability operations address (never `ctx` inside a @fn: its parameters are
        // registers, not KernelCtx slots, so no parameter is ever folded or rematerialized from it).
        cap_ctx_ = fhid >= 0 ? mov_from(fhid) : ctx;
        // Phase 4.5: &KernelCtx never lives in rax. A call result is defined there, and the hybrid verifier's KernelCtx
        // flow (bind_const_sites) conservatively keeps a volatile register's pre-call taint across the call, so a ctx
        // copy left in rax before a call.direct would taint the returned value (and every store derived from it).
        for (const int v : {ctx, cap_ctx_}) {
            if (v >= 0) vregs[size_t(v)].forbid = uint16_t(vregs[size_t(v)].forbid | (1u << x64::RAX));
        }
        for (size_t i = 0; i < P.params.size(); ++i) {
            const WParam& wp = P.params[i];
            if (!wp.used || wp.slice) continue;
            if (wp.local) {  // Phase 4.3: lea r, [rsp + 16X + off] (the TCB admits it only inside the local area)
                cur_prov_ = add_prov(std::format("local.buf {} : {}", wp.name, wp.type_text), "abi.spill_frame(auto): frame local area");
                const int v = new_vreg(false);
                emit(MInst{.op = MOp::LocalLea, .def = v, .imm = int64_t(wp.local_off)});
                param_vreg_[i] = v;
                continue;
            }
            const int32_t off = abi::ctx_arg_offset(size_t(wp.slot));
            cur_prov_ = add_prov(std::format("param {} : {}", wp.name, wp.type_text),
                                 fparam[i] >= 0 ? P.abi.text : std::format("abi.reg_graph ctx: immutable KernelCtx.arg[{}]", wp.slot));
            if (fparam[i] >= 0) {
                const int v = mov_from(fparam[i]);
                if (wp.k == WParam::K::Fp) vregs[size_t(v)].narrow = true;
                else if (ctx >= 0) set_remat(v, Remat::CtxQword, off);
                param_vreg_[i] = v;
            } else if (wp.k == WParam::K::Fp) {
                if (!wp.scalar_use && !fp_loop_param_[i]) continue;  // splats broadcast straight from the KernelCtx
                if (ctx < 0) fail(std::format("parameter '{}' is neither in a register nor in a KernelCtx", wp.name));
                const bool d = wp.ty == Ty::F64;
                const int v = new_vreg(true);
                MInst m{.op = d ? MOp::VLoadSD : MOp::VLoadSS, .def = v};
                m.has_mem = true;
                m.m = MMem{ctx, -1, 1, off};
                emit(std::move(m));
                set_remat(v, d ? Remat::CtxF64 : Remat::CtxF32, off);
                vregs[size_t(v)].narrow = true;
                param_vreg_[i] = v;
            } else {
                if (ctx < 0) fail(std::format("parameter '{}' is neither in a register nor in a KernelCtx", wp.name));
                const int v = new_vreg(false);
                MInst m{.op = MOp::LoadQ, .def = v};
                m.has_mem = true;
                m.m = MMem{ctx, -1, 1, off};
                emit(std::move(m));
                set_remat(v, Remat::CtxQword, off);
                param_vreg_[i] = v;
            }
        }
        hoist_constants();
        lower_block(P.top, nullptr);
        // ---- epilogue -----------------------------------------------------------------
        cur_prov_ = add_prov("wave.return", "proof.hazard_free(vzeroupper_before_ret): no AVX-SSE transition for the caller");
        MInst r{.op = MOp::Ret};
        r.u[0] = ret_vreg_;
        emit(std::move(r));
    }

    int add_prov(std::string l2, std::string l0) {
        prov.push_back(Prov{std::move(l2), std::move(l0)});
        if (cur_src_ >= 0 && size_t(cur_src_) < P.stmts.size()) {
            const SStmt& s = P.stmts[size_t(cur_src_)];
            Prov& p = prov.back();
            p.line = s.line;
            p.file_id = s.file_id;
            p.inl_line = s.inl_line;
            p.inl_file_id = s.inl_file_id;
        }
        return int(prov.size() - 1);
    }

private:
    const Program& P;
    const bool thrifty_;
    std::vector<int> val_vreg_;
    std::map<int, int> isum_;  // reduce.add of i32 lanes: its gpr -> the xmm register with the same value in lane 0
    std::map<int, uint8_t> local_pow2_;  // top-level local.buf<f32,8> -> bitmask of lanes 0..7 holding exact 2^k
    std::map<int, bool> pow2_vec_;       // SSA value -> true if loaded [1,2,4,8,16,32,64,128] f32 lane weights
    std::map<int, int> movmsk_src_;      // SSA value of select/cvt -> mask<8> SSA value for vmovmskps lowering
    struct LocalMovMsk {
        int mask_val = -1, home_stmt = -1, home_arm = 0;
    };
    std::map<int, LocalMovMsk> local_movmsk_;        // local.buf<i32,8> -> active mask<8> stored at [0..7] in same block
    std::map<int, std::pair<int, uint8_t>> movmsk_lanes_;  // i32 SSA value -> (mask<8> SSA value, lane bitmask)
    bool unrolled_ = false;    // inside the main loop of an unroll(U > 1)
    std::vector<int> fold_;  // value -> load statement folded into its single user
    std::vector<int> param_vreg_;
    std::map<std::pair<int, int>, int> cont_;  // (region, ub value) -> final cursor
    std::map<std::pair<int, int64_t>, int> bcast_;  // byte.eq_mask32 needle (operand kind, id / literal) -> its ymm broadcast
    int cur_prov_ = -1;
    int cur_src_ = -1;  // Phase 4.7C: the statement being lowered (its source line goes into every Prov made meanwhile)
    int cur_loop_ = -1;
    int ret_vreg_ = -1;
    std::vector<int>* yield_sink_ = nullptr;  // wave.while body / wave.if / wave.switch arm: where wave.yield goes
    std::map<std::pair<int, int>, int> stride_cse_;  // Phase 2.3: (index vreg, m) -> lea-scaled vreg of the current run
    int cap_ctx_ = -1;  // Phase 2.4: &KernelCtx for cap.* operations (entry: ctx; @fn: the hidden r10 argument)
    // ---- Opt-B plan (plan()): facts about the whole statement tree, derived once before lowering ----------------
    struct Home {
        int stmt = -1, arm = 0;  // enclosing statement (-1: top level) ; arm 0 body, 1 body2, 2 + k cases[k]
        bool operator==(const Home&) const = default;
    };
    std::vector<std::vector<int>> users_;  // value -> statements reading it (one entry per operand)
    std::vector<Home> home_;               // statement -> its block
    std::vector<int> depth_;               // statement -> loop nesting depth
    std::vector<int8_t> lazy_;             // bool value -> 1: never materialized, evaluated into flags at its users
    bool flow_ = false;                    // the unit has wave.if / wave.while / wave.switch
    std::vector<char> cond_if_;            // wave.if folded into the exit test of its wave.while header
    std::vector<char> tail_yield_;         // the wave.yield of a folded arm: a direct exit test
    std::vector<char> fp_loop_param_;      // f32 / f64 parameter read by a scalar FP operation inside a loop
    std::map<std::pair<uint64_t, bool>, int> fmask_;  // (sign / abs mask bits, f64) -> loop-invariant mask register
    int zero_vreg_ = -1;                   // shared +0.0 for uses inside loops
    int while_exit_ = -1;                  // exit label of the wave.while whose header is being lowered
    // Available pure expressions and loads of the current straight-line run (extended over not-taken branches).
    struct ExprKey {
        int op = 0, a = -1, b = -1;
        int64_t imm = 0;
        int scale = 0;
        auto operator<=>(const ExprKey&) const = default;
    };
    std::map<ExprKey, int> cse_;
    std::map<uint32_t, int> exp_const_;  // fexp.fast constant -> its broadcast in front of the first loop
    std::set<int> dead_;  // index values replaced by the affine cursors of the leaf loop being lowered

    struct Copy {
        int iv_val = -1;
        std::map<int, int> cursor;  // region -> cursor vreg
        struct Affine {
            int cursor = -1;        // cursor vreg of the address group
            int64_t coef = 0, add = 0;
        };
        std::map<std::pair<int, int>, Affine> affine;  // (region, index value) -> cursor + es * (add + coef * elem_off)
        int64_t elem_off = 0;
        int iv_vreg = -1;
        std::vector<int> yields;
        bool leaf = false;
    };

    int new_vreg(bool vec) {
        vregs.push_back(VReg{vec});
        return int(vregs.size() - 1);
    }
    int new_label() { return n_labels++; }

    void set_remat(int v, Remat k, int32_t off, int64_t imm = 0) {
        vregs[size_t(v)].remat = k;
        vregs[size_t(v)].off = off;
        vregs[size_t(v)].imm = imm;
    }

    void emit(MInst m) {
        if (m.prov < 0) m.prov = cur_prov_;
        m.loop = cur_loop_;
        if (!stride_cse_.empty()) stride_cse_kill(m);
        if (!cse_.empty()) cse_kill(m);
        code.push_back(std::move(m));
    }

    // ---- Opt-B: expression availability ---------------------------------------------------------
    static constexpr int kCseLoad = 1000;  // ExprKey::op of a region load: kCseLoad + its scalar type
    static bool writes_region(const MInst& m) {
        switch (m.op) {
            case MOp::StoreQ: case MOp::StoreD: case MOp::StoreInt: case MOp::VStore: case MOp::VStoreSS: case MOp::VStoreSD:
            case MOp::VStorePD: case MOp::VStoreNT: case MOp::VMaskStore: case MOp::VMaskStorePD: case MOp::Call: case MOp::CapCall:
            case MOp::LocalStore: return true;
            default: return false;
        }
    }
    // A fact survives a not-taken conditional branch (its block dominates the fall-through path) but no join, and
    // no redefinition of a register it names; a store or a call additionally ends every load fact (any region may alias).
    void cse_kill(const MInst& m) {
        switch (m.op) {
            case MOp::Entry: case MOp::Label: case MOp::Jmp: case MOp::Ret: case MOp::LoopMark: case MOp::DivGuard:
                cse_.clear();
                return;
            default: break;
        }
        if (writes_region(m)) std::erase_if(cse_, [](const auto& e) { return e.first.op >= kCseLoad; });
        auto kill = [&](int d) {
            if (d >= 0) std::erase_if(cse_, [&](const auto& e) { return e.first.a == d || e.first.b == d || e.second == d; });
        };
        kill(m.def);
        kill(m.clob);
        for (int d : m.defs_extra) kill(d);
    }
    int cse_find(const ExprKey& k) const {
        if (thrifty_) return -1;
        const auto it = cse_.find(k);
        return it == cse_.end() ? -1 : it->second;
    }

    // ---- Opt-B: plan ------------------------------------------------------------------------------
    void plan() {
        users_.assign(P.values.size(), {});
        home_.assign(P.stmts.size(), {});
        depth_.assign(P.stmts.size(), 0);
        lazy_.assign(P.values.size(), -1);
        cond_if_.assign(P.stmts.size(), 0);
        tail_yield_.assign(P.stmts.size(), 0);
        fp_loop_param_.assign(P.params.size(), 0);
        plan_block(P.top, Home{}, 0);
        if (thrifty_) {
            fp_loop_param_.assign(P.params.size(), 0);
            return;
        }
        flow_ = std::any_of(P.stmts.begin(), P.stmts.end(), [](const SStmt& s) { return s.op == Op::If || s.op == Op::While || s.op == Op::Switch; });
        for (const SStmt& w : P.stmts) {
            if (w.op == Op::While) plan_tail(w.body, w.cond);
        }
    }
    void plan_block(const std::vector<int>& block, Home h, int depth) {
        for (int id : block) {
            const SStmt& s = P.stmts[size_t(id)];
            home_[size_t(id)] = h;
            depth_[size_t(id)] = depth;
            auto use = [&](const Operand& o) {
                if (o.k == Operand::K::Val) users_[size_t(o.id)].push_back(id);
            };
            for (const Operand& o : s.args) use(o);
            for (const Operand& o : s.inits) use(o);
            use(s.index.base);
            use(s.index2.base);
            use(s.lb);
            use(s.ub);
            use(s.cond);
            if (depth > 0 && (s.op == Op::FAdd || s.op == Op::FSub || s.op == Op::FMul || s.op == Op::FMin || s.op == Op::FMax ||
                              s.op == Op::FDiv || s.op == Op::FFma)) {
                for (const Operand& o : s.args) {
                    if (o.k == Operand::K::Param && P.params[size_t(o.id)].k == WParam::K::Fp) fp_loop_param_[size_t(o.id)] = 1;
                }
            }
            const int d = depth + (s.op == Op::For || s.op == Op::While ? 1 : 0);
            plan_block(s.body, Home{id, 0}, d);
            plan_block(s.body2, Home{id, 1}, d);
            for (size_t k = 0; k < s.cases.size(); ++k) plan_block(s.cases[k].second, Home{id, 2 + int(k)}, d);
        }
    }

    const SStmt* def_of(const Operand& o) const {
        if (o.k != Operand::K::Val || P.values[size_t(o.id)].def < 0) return nullptr;
        return &P.stmts[size_t(P.values[size_t(o.id)].def)];
    }
    bool is_const(const Operand& o, int64_t v) const {
        if (o.k == Operand::K::Imm) return o.imm == v;
        const SStmt* d = def_of(o);
        return d && (d->op == Op::ConstInt || d->op == Op::ConstU64) && int64_t(d->uimm) == v;
    }
    // An arm that only yields the literal false.
    bool false_arm(const std::vector<int>& body) const {
        if (body.empty()) return false;
        for (size_t i = 0; i + 1 < body.size(); ++i) {
            if (P.stmts[size_t(body[i])].op != Op::ConstInt) return false;
        }
        const SStmt& y = P.stmts[size_t(body.back())];
        return y.op == Op::Yield && y.args.size() == 1 && is_const(y.args[0], 0);
    }
    // Short-circuit wave.while header: `%k = wave.if (%c1) { .. yield(%c2) } wave.else { yield(false) }` as the last
    // statement before wave.cond(%k) (or before the yield of an already folded arm) is the conjunction %c1 && %c2:
    // both tests branch straight to the loop exit.
    void plan_tail(const std::vector<int>& block, const Operand& cond) {
        size_t n = block.size();
        while (n > 0 && P.stmts[size_t(block[n - 1])].op == Op::Yield) --n;
        if (n == 0 || cond.k != Operand::K::Val) return;
        const int id = block[n - 1];
        const SStmt& s = P.stmts[size_t(id)];
        if (s.op != Op::If || !s.has_else || s.results.size() != 1 || s.results[0] != cond.id || P.values[size_t(cond.id)].uses != 1) return;
        const bool then_false = false_arm(s.body);
        if (!then_false && !false_arm(s.body2)) return;
        const std::vector<int>& arm = then_false ? s.body2 : s.body;
        if (arm.empty() || P.stmts[size_t(arm.back())].op != Op::Yield) return;
        cond_if_[size_t(id)] = 1;
        tail_yield_[size_t(arm.back())] = 1;
        plan_tail(arm, P.stmts[size_t(arm.back())].args[0]);
    }

    static bool is_bool_not(const SStmt& d, const Program& prog) {
        if (d.op == Op::BitNot) return true;
        return d.op == Op::BitXor && d.args[1].k == Operand::K::Imm && d.args[1].imm == 1 && prog.values[size_t(d.dst)].ty == Ty::Bool;
    }
    // The flags of one compare decide the value (an IEEE eq / ne needs ZF and PF: two conditions).
    static bool flag_cmp(const SStmt& d) {
        return d.op == Op::Cmp && !(is_fscalar(d.from_ty) && (CmpK(d.kind) == CmpK::Eq || CmpK(d.kind) == CmpK::Ne));
    }
    // A bool whose every reader consumes flags -- wave.cond, wave.if, an integer select.scalar, or a bool bit.and / bit.or /
    // not that is itself such a value -- is never materialized: each reader re-evaluates the (pure) compare right where
    // it branches or selects. Readers may sit in nested wave.if / wave.switch arms, never in a deeper or outer loop.
    bool lazy(int v) {
        int8_t& memo = lazy_[size_t(v)];
        if (memo >= 0) return memo != 0;
        memo = 0;
        if (thrifty_) return false;
        const WValue& w = P.values[size_t(v)];
        if (w.ty != Ty::Bool || w.def < 0) return false;
        const SStmt& d = P.stmts[size_t(w.def)];
        const bool cmp_leaf = flag_cmp(d);
        // Compound conditions (which may test an inverse) only in units with structured control flow: elsewhere the verifier
        // binds every predicate and every bool bit.* operation to its own setcc / cmovcc / ALU instruction.
        const bool tree = flow_ && (d.op == Op::BitAnd || d.op == Op::BitOr || is_bool_not(d, P));
        const std::vector<int>& us = users_[size_t(v)];
        if ((!cmp_leaf && !tree) || us.empty() || int(us.size()) != w.uses || us.size() > (cmp_leaf ? 3u : 1u)) {
            // a two-compare conjunction / disjunction tested by up to three wave.if (two fused branches each)
            const bool tests = tree && us.size() <= 3 && int(us.size()) == w.uses && leaves(v) <= 2 &&
                               std::all_of(us.begin(), us.end(), [&](int u) { return P.stmts[size_t(u)].op == Op::If; });
            if (!tests) return false;
        }
        for (int u : us) {
            const SStmt& c = P.stmts[size_t(u)];
            Home at = home_[size_t(u)];
            switch (c.op) {
                case Op::If: break;
                case Op::While:
                    if (!c.cond.is_val(v)) return false;
                    at = Home{u, 0};
                    break;
                case Op::Yield:
                    if (!tail_yield_[size_t(u)]) return false;
                    break;
                case Op::SelectScalar:
                    if (!is_gpr_ty(P.values[size_t(c.dst)].ty) || !c.args[0].is_val(v) || c.args[1].is_val(v) || c.args[2].is_val(v)) return false;
                    if (tree && leaves(v) > 3) return false;
                    break;
                case Op::BitAnd: case Op::BitOr: case Op::BitXor: case Op::BitNot:
                    if (c.dst < 0 || !lazy(c.dst)) return false;
                    break;
                default: return false;
            }
            while (at != home_[size_t(w.def)]) {
                if (at.stmt < 0) return false;
                const Op o = P.stmts[size_t(at.stmt)].op;
                if (o == Op::While && at.arm == 1) {  // the header of the same iteration dominates the body
                    at.arm = 0;
                    continue;
                }
                if (o != Op::If && o != Op::Switch) return false;
                at = home_[size_t(at.stmt)];
            }
        }
        memo = 1;
        return true;
    }
    int leaves(int v) const {
        const int def = P.values[size_t(v)].def;
        if (def < 0) return 1;
        const SStmt& d = P.stmts[size_t(def)];
        if (d.op != Op::BitAnd && d.op != Op::BitOr && d.op != Op::BitXor && d.op != Op::BitNot) return 1;
        int n = 0;
        for (const Operand& o : d.args) n += o.k == Operand::K::Val ? leaves(o.id) : 0;
        return std::max(n, 1);
    }
    const SStmt* lazy_def(const Operand& o) {
        return o.k == Operand::K::Val && lazy(o.id) ? def_of(o) : nullptr;
    }

    // Loop-invariant scalar FP constants and the +0.0 register live in front of the first loop; what stays unused is
    // deleted by dce(), and the allocator re-splits a value (Remat::ImmF* / VZero) when registers run short.
    int fp_imm(uint64_t bits, bool dbl) {
        const int x = vmov_from_gpr(mov_imm(int64_t(bits)), dbl);
        set_remat(x, dbl ? Remat::ImmF64 : Remat::ImmF32, 0, int64_t(bits));
        vregs[size_t(x)].narrow = true;
        return x;
    }
    int bcast_imm(uint32_t bits) {
        MInst m{.op = MOp::VBcastReg, .def = new_vreg(true)};
        m.u[0] = vmov_from_gpr(mov_imm(int64_t(bits)), false);
        const int y = m.def;
        emit(std::move(m));
        set_remat(y, Remat::ImmBcast, 0, int64_t(bits));
        return y;
    }
    int exp_const(uint32_t bits) {
        const auto it = exp_const_.find(bits);
        return it != exp_const_.end() ? it->second : bcast_imm(bits);
    }
    int log_const(uint32_t bits) {
        const auto it = exp_const_.find(bits);
        return it != exp_const_.end() ? it->second : bcast_imm(bits);
    }
    // v0.5.0 (P-4 / M-1): flog.fast (struct LogFast): 8 lanes; scalar form is lane 0 of the same instruction sequence.
    int log_fast(int x) {
        using L = LogFast;
        auto bin = [&](uint8_t opc, int a, int b) {
            MInst m{.op = MOp::VBin, .def = new_vreg(true), .sub = opc};
            m.u[0] = a;
            m.u[1] = b;
            const int d = m.def;
            emit(std::move(m));
            return d;
        };
        auto fma = [&](int a, int b, int c) {
            const int d = mov_from(c);
            MInst m{.op = MOp::VFma, .def = d, .rmw = true, .sub = 1};
            m.u[0] = a;
            m.u[1] = b;
            emit(std::move(m));
            return d;
        };
        auto unary_v = [&](MOp op, int a, int64_t imm) {
            MInst m{.op = op, .def = new_vreg(true), .imm = imm};
            m.u[0] = a;
            const int d = m.def;
            emit(std::move(m));
            return d;
        };
        const int xi = vpint(1, 0xFA, x, log_const(L::sqrt_half));         // bits(x) - 0x3F3504F3
        const int ei = unary_v(MOp::VPSraDI, xi, 23);                      // arithmetic >> 23
        const int m = vpint(1, 0xFA, x, unary_v(MOp::VPSllDI, ei, 23));    // bits(x) - (ei << 23)
        const int ef = unary_v(MOp::VCvtDQ2PS, ei, 0);                     // float(ei)
        const int one = log_const(L::one);
        const int y = bin(0x5E, bin(0x5C, m, one), bin(0x58, m, one));     // (m - 1) / (m + 1)
        const int y2 = bin(0x59, y, y);
        int p = log_const(L::c7);
        for (const uint32_t q : {L::c5, L::c3, L::two}) p = fma(p, y2, log_const(q));
        return fma(ef, log_const(L::ln2), bin(0x59, p, y));
    }
    // fexp.fast (struct ExpFast): 8 lanes; the scalar form is lane 0 of the same instruction sequence.
    int exp_fast(int x) {
        using E = ExpFast;
        auto bin = [&](uint8_t opc, int a, int b) {
            MInst m{.op = MOp::VBin, .def = new_vreg(true), .sub = opc};
            m.u[0] = a;
            m.u[1] = b;
            const int d = m.def;
            emit(std::move(m));
            return d;
        };
        auto fma = [&](int a, int b, int c) {  // a fresh copy of c accumulates a * b
            const int d = mov_from(c);
            MInst m{.op = MOp::VFma, .def = d, .rmw = true, .sub = 1};
            m.u[0] = a;
            m.u[1] = b;
            emit(std::move(m));
            return d;
        };
        auto unary_v = [&](MOp op, int a, int64_t imm) {
            MInst m{.op = op, .def = new_vreg(true), .imm = imm};
            m.u[0] = a;
            const int d = m.def;
            emit(std::move(m));
            return d;
        };
        const int lo = bin(0x5F, exp_const(E::lo), x);
        const int c = bin(0x5D, exp_const(E::hi), lo);
        const int magic = exp_const(E::magic);
        const int t = fma(c, exp_const(E::log2e), magic);
        const int k = bin(0x5D, exp_const(E::k_max), bin(0x5C, t, magic));
        const int r = fma(k, exp_const(E::neg_ln2_lo), fma(k, exp_const(E::neg_ln2_hi), c));
        int p = exp_const(E::c5);
        const int one = exp_const(E::one);
        for (const uint32_t q : {E::c4, E::c3, E::c2}) p = fma(p, r, exp_const(q));
        p = fma(fma(p, r, one), r, one);
        const int e = vpint(1, 0xFE, unary_v(MOp::VPSllDI, unary_v(MOp::VCvtTPS2DQ, k, 0), 23), one);
        return bin(0x59, p, e);
    }
    void hoist_constants() {
        if (thrifty_) return;
        for (size_t id = 0; id < P.stmts.size(); ++id) {
            if (P.stmts[id].op != Op::FExp) continue;
            cur_prov_ = add_prov("fexp.fast constants   [loop-invariant]", P.stmts[id].obligation);
            for (const uint32_t bits : ExpFast::all) exp_const_[bits] = bcast_imm(bits);
            break;
        }
        for (size_t id = 0; id < P.stmts.size(); ++id) {
            if (P.stmts[id].op != Op::FLog) continue;
            cur_prov_ = add_prov("flog.fast constants   [loop-invariant]", P.stmts[id].obligation);
            for (const uint32_t bits : LogFast::all) {
                if (!exp_const_.contains(bits)) exp_const_[bits] = bcast_imm(bits);
            }
            break;
        }
        for (size_t id = 0; id < P.stmts.size(); ++id) {
            const SStmt& s = P.stmts[id];
            if (depth_[id] == 0 || s.dst < 0) continue;
            const bool dbl = P.values[size_t(s.dst)].ty == Ty::F64;
            if ((s.op == Op::ConstF32 && s.fbits != 0) || (s.op == Op::ConstF64 && s.uimm != 0)) {
                cur_prov_ = add_prov(s.text + "   [loop-invariant constant]", s.obligation);
                val_vreg_[size_t(s.dst)] = fp_imm(s.op == Op::ConstF32 ? uint64_t(s.fbits) : s.uimm, s.op == Op::ConstF64);
            } else if ((s.op == Op::FAbs || s.op == Op::FNeg) && is_fscalar(P.values[size_t(s.dst)].ty)) {
                const uint64_t bits = sign_mask(s.op == Op::FAbs, dbl);
                if (fmask_.contains({bits, dbl})) continue;
                cur_prov_ = add_prov(s.text + "   [loop-invariant sign mask]", s.obligation);
                fmask_[{bits, dbl}] = fp_imm(bits, dbl);
            }
        }
        cur_prov_ = add_prov("const 0.0   [loop-invariant]", "fp.mode: +0.0 is the all-zero bit pattern");
        zero_vreg_ = vzero();
        set_remat(zero_vreg_, Remat::VZero, 0);
    }
    static uint64_t sign_mask(bool abs, bool dbl) {
        return dbl ? (abs ? 0x7FFFFFFFFFFFFFFFull : 0x8000000000000000ull) : (abs ? 0x7FFFFFFFull : 0x80000000ull);
    }

    int mov_from(int src) {
        const bool vec = vregs[size_t(src)].vec;
        const bool z = vregs[size_t(src)].zmm;
        const int d = new_vreg(vec);
        vregs[size_t(d)].zmm = z;
        MInst m{.op = vec ? MOp::VCopy : MOp::Mov, .def = d, .zmm = z};
        m.u[0] = src;
        emit(std::move(m));
        return d;
    }
    void copy_into(int dst, int src) {
        const bool z = vregs[size_t(dst)].zmm || vregs[size_t(src)].zmm;
        if (z) vregs[size_t(dst)].zmm = true;
        MInst m{.op = vregs[size_t(dst)].vec ? MOp::VCopy : MOp::Mov, .def = dst, .zmm = z};
        m.u[0] = src;
        emit(std::move(m));
    }
    int mov_imm(int64_t v) {
        const int d = new_vreg(false);
        MInst m{.op = MOp::MovImm, .def = d, .imm = v};
        emit(std::move(m));
        set_remat(d, Remat::Imm, 0, v);
        return d;
    }
    void label(int l, bool align = false, int tag = -1) {
        MInst m{.op = MOp::Label};
        m.label = l;
        m.align = align;
        m.tag = tag;
        emit(std::move(m));
    }
    void jmp(int l) {
        MInst m{.op = MOp::Jmp};
        m.label = l;
        emit(std::move(m));
    }
    void jcc(Cond c, int l, int tag = -1) {
        MInst m{.op = MOp::Jcc};
        m.sub = uint8_t(c);
        m.label = l;
        m.tag = tag;
        emit(std::move(m));
    }
    void alu_i(uint8_t digit, int d, int64_t imm, bool w64 = true) {
        MInst m{.op = MOp::AluI, .def = d, .rmw = true, .imm = imm, .sub = digit, .l = w64};
        emit(std::move(m));
    }
    void alu_r(uint8_t digit, int d, int s) {
        MInst m{.op = MOp::Alu, .def = d, .rmw = true, .sub = digit};
        m.u[0] = s;
        emit(std::move(m));
    }
    void shr(int d, int64_t k) {
        MInst m{.op = MOp::Shr, .def = d, .rmw = true, .imm = k};
        emit(std::move(m));
    }
    void test(int a) {
        MInst m{.op = MOp::TestRR};
        m.u[0] = a;
        emit(std::move(m));
    }
    void cmp(int a, int b) {
        MInst m{.op = MOp::CmpRR};
        m.u[0] = a;
        m.u[1] = b;
        emit(std::move(m));
    }
    int vzero() {
        const int d = new_vreg(true);
        emit(MInst{.op = MOp::VZero, .def = d});
        return d;
    }
    int vones() {
        const int d = new_vreg(true);
        emit(MInst{.op = MOp::VOnes, .def = d});
        return d;
    }

    // ---- operand access -------------------------------------------------------------------
    int gpr_of(const Operand& o) {
        switch (o.k) {
            case Operand::K::Imm: return mov_imm(o.imm);
            case Operand::K::Param: return param_vreg_[size_t(o.id)];
            case Operand::K::Val: return value(o.id);
            default: fail("missing operand");
        }
    }

    int value(int v) {
        const WValue& w = P.values[size_t(v)];
        if (w.zero_const) return cur_loop_ >= 0 && zero_vreg_ >= 0 ? zero_vreg_ : vzero();
        if (w.ones_const) return vones();
        if (fold_[size_t(v)] >= 0) fail(std::format("internal: folded load {} used as a register", w.name));
        const int r = val_vreg_[size_t(v)];
        if (r < 0) fail(std::format("internal: value {} has no register", w.name));
        return r;
    }

    // byte.eq_mask32: the needle byte broadcast to 32 lanes (vmovd ; vpbroadcastb), one register per distinct operand.
    static std::pair<int, int64_t> bcast_key(const Operand& o) {
        return {int(o.k), o.k == Operand::K::Imm ? o.imm : int64_t(o.id)};
    }
    int byte_bcast(const Operand& o) {
        if (const auto it = bcast_.find(bcast_key(o)); it != bcast_.end()) return it->second;
        const int y = new_vreg(true);
        MInst m{.op = MOp::VPBcastB, .def = y};
        m.u[0] = vmov_from_gpr(gpr_of(o), false);
        emit(std::move(m));
        return y;
    }
    // Loop preheader: every needle a byte.eq_mask32 of the loop nest reads and the loop does not define is broadcast once,
    // in front of the loop. The caller restores bcast_ where the preheader stops dominating.
    void hoist_bcasts(const std::vector<int>& body) {
        for (int id : body) {
            const SStmt& s = P.stmts[size_t(id)];
            if (s.op == Op::ByteEqMask32) {
                const Operand& o = s.args[0];
                if (bcast_.contains(bcast_key(o)) || (o.k == Operand::K::Val && val_vreg_[size_t(o.id)] < 0)) continue;
                const int saved = std::exchange(cur_prov_, add_prov(s.text + "   [loop-invariant needle broadcast]", s.obligation));
                const int y = byte_bcast(o);
                bcast_[bcast_key(o)] = y;
                cur_prov_ = saved;
            }
            hoist_bcasts(s.body);
            hoist_bcasts(s.body2);
            for (const auto& cs : s.cases) hoist_bcasts(cs.second);
        }
    }

    int vec_of(const Operand& o) {
        if (o.k == Operand::K::Param) {
            const int r = param_vreg_[size_t(o.id)];
            if (r < 0) fail("internal: f32 parameter not materialized");
            return r;
        }
        return value(o.id);
    }

    int region_base(int region) {
        const int r = param_vreg_[size_t(region)];
        if (r < 0) fail(std::format("internal: region {} has no base register", P.params[size_t(region)].name));
        return r;
    }

    // [base + idx * es + disp]: es in {1, 2, 4, 8} is a SIB scale. Phase 2.3: es = m * s with m in {3, 5, 9}
    // and s in {1, 2, 4, 8} (6, 10, 12, 18, 20, 24 -- a 24-byte HashSlot --, 36, 40, 72 bytes) is one
    // `lea t, [idx + idx*(m-1)]` feeding the SIB scale s, shared by every later access of the same index in the
    // same straight-line run (see stride_cse_). Any other element size (a 16-byte enum, a 48-byte struct)
    // scales the index once per access with imul. Leaf loops address their iv through strength-reduced
    // cursors instead; a computed index (bit.and / iadd / imul / iter value) takes this path anywhere.
    MMem scaled(int base, int idx, int64_t es, int32_t disp) {
        if (es == 1 || es == 2 || es == 4 || es == 8) return MMem{base, idx, uint8_t(es), disp};
        for (const int64_t m : {int64_t(3), int64_t(5), int64_t(9)}) {
            const int64_t s = es % m == 0 ? es / m : 0;
            if (s == 1 || s == 2 || s == 4 || s == 8) return MMem{base, stride_lea(idx, m), uint8_t(s), disp};
        }
        const int t = new_vreg(false);
        MInst m{.op = MOp::ImulI, .def = t, .imm = es};
        m.u[0] = idx;
        emit(std::move(m));
        return MMem{base, t, 1, disp};
    }

    // t = idx * m (m in {3, 5, 9}) as `lea t, [idx + idx*(m-1)]`, reused while (idx, m) is still valid.
    int stride_lea(int idx, int64_t m) {
        const std::pair<int, int> key{idx, int(m)};
        if (auto it = stride_cse_.find(key); it != stride_cse_.end()) return it->second;
        const int t = new_vreg(false);
        MInst l{.op = MOp::Lea, .def = t};
        l.has_mem = true;
        l.m = MMem{idx, idx, uint8_t(m - 1), 0};
        emit(std::move(l));
        stride_cse_.emplace(key, t);
        return t;
    }
    // A cached `lea` dominates its reuses only inside one straight-line run: any label, branch, call, guarded
    // division or loop marker ends the run, and any redefinition of the index or of the scaled register
    // (iter / latch parallel copies, rmw updates) drops the entry.
    void stride_cse_kill(const MInst& m) {
        switch (m.op) {
            case MOp::Entry: case MOp::Label: case MOp::Jmp: case MOp::Jcc: case MOp::Ret: case MOp::LoopMark:
            case MOp::Call: case MOp::DivGuard: case MOp::CapCall:
                stride_cse_.clear();
                return;
            default: break;
        }
        auto kill = [&](int d) {
            if (d < 0) return;
            std::erase_if(stride_cse_, [&](const auto& e) { return e.first.first == d || e.second == d; });
        };
        kill(m.def);
        kill(m.clob);
        for (int d : m.defs_extra) kill(d);
    }

    // the memory operand of a scalar access, SSA element index included (Phase 4.7B): the access of path[0] is the same one
    // as for a literal element, then %k * sizeof(Elem) is its (free) index; an operand that already has an index becomes a
    // pointer first (lea p, [base + i * s + off] ; [p + k * es])
    MMem access(const SStmt& s, const Copy* c) {
        const MMem m = mem(s.region, s.index, c, s.field_off);
        if (s.elem_es == 0) return m;
        const int k = gpr_of(s.args.back());
        if (m.index < 0) return MMem{m.base, k, s.elem_es, m.disp};
        const int p = new_vreg(false);
        MInst l{.op = MOp::Lea, .def = p};
        l.has_mem = true;
        l.m = m;
        emit(std::move(l));
        return MMem{p, k, s.elem_es, 0};
    }

    // Phase 4.7B: the base pointer of a region argument: a region parameter, a local.buf or an @const table of the pool
    int region_arg(const Operand& o) {
        if (o.k != Operand::K::Table) return region_base(o.id);
        if (cap_ctx_ < 0) fail("an @const table argument needs the KernelCtx (abi.reg_graph in(ctx=>r9))");
        const int d = new_vreg(false);
        MInst m{.op = MOp::ConstPtr, .def = d};
        m.u[1] = cap_ctx_;
        m.m.disp = int32_t(P.consts->tables[size_t(o.id)].offset);
        emit(std::move(m));
        return d;
    }

    MMem mem(int region, const Index& ix, const Copy* c, int64_t field_off = 0) {
        const WParam& rp = P.params[size_t(region)];
        const int64_t es = rp.es;
        auto disp = [&](int64_t elems) {
            const int64_t d = elems * es + field_off;
            if (d < INT32_MIN || d > INT32_MAX) fail("address displacement exceeds disp32");
            return int32_t(d);
        };
        if (ix.base.k == Operand::K::None) return MMem{region_base(region), -1, 1, disp(ix.add)};
        if (ix.base.k == Operand::K::Val) {
            const int v = ix.base.id;
            if (c && c->leaf && v == c->iv_val) {
                if (auto it = c->cursor.find(region); it != c->cursor.end()) {
                    return MMem{it->second, -1, 1, disp(ix.add + c->elem_off)};
                }
                if (c->iv_vreg < 0) fail("internal: leaf iv not materialized");
                return scaled(region_base(region), c->iv_vreg, es, disp(ix.add));
            }
            if (c && c->leaf) {
                if (auto it = c->affine.find({region, v}); it != c->affine.end()) {
                    return MMem{it->second.cursor, -1, 1, disp(ix.add + it->second.add + it->second.coef * c->elem_off)};
                }
            }
            if (auto it = cont_.find({region, v}); it != cont_.end()) return MMem{it->second, -1, 1, disp(ix.add)};
            return scaled(region_base(region), value(v), es, disp(ix.add));
        }
        return scaled(region_base(region), param_vreg_[size_t(ix.base.id)], es, disp(ix.add));
    }

    // A scalar f32 / f64 parameter that lives only in the immutable KernelCtx is folded as the
    // r/m operand of a scalar FP instruction (vmulss xmm, xmm, dword [ctx + 8 + 8*slot]).
    bool param_mem(const Operand& o, MMem& m) const {
        if (o.k != Operand::K::Param || ctx < 0) return false;
        const WParam& wp = P.params[size_t(o.id)];
        if (wp.k != WParam::K::Fp) return false;
        m = MMem{ctx, -1, 1, abi::ctx_arg_offset(size_t(wp.slot))};
        return true;
    }

    // Inside a loop the parameter is a register operand instead (loaded once at entry); the allocator folds it back
    // into this r/m position when no register is left for it.
    bool fp_param(const Operand& o) const {
        MMem m;
        return param_mem(o, m);
    }

    // ---- folding ------------------------------------------------------------------------
    // splat<8,f32>(load.scalar<f32>(..)) / splat<4,f64>(load.scalar<f64>(..)): the single-use load becomes the m32 / m64
    // operand of vbroadcastss / vbroadcastsd when no store, call or nested block lies between the two.
    void plan_splat_fold(const std::vector<int>& block, size_t i) {
        const SStmt& ld = P.stmts[size_t(block[i])];
        if (ld.op != Op::LoadScalar || !is_fscalar(ld.scalar_ty) || ld.dst < 0 || P.values[size_t(ld.dst)].uses != 1) return;
        for (size_t j = i + 1; j < block.size(); ++j) {
            const SStmt& us = P.stmts[size_t(block[j])];
            if (us.op == Op::Splat && us.args[0].is_val(ld.dst)) {
                fold_[size_t(ld.dst)] = block[i];
                return;
            }
            switch (us.op) {
                case Op::For: case Op::While: case Op::If: case Op::Switch: case Op::Call: case Op::CallTable: case Op::CapCall: case Op::StoreScalar:
                case Op::StoreVec: case Op::StoreMasked: case Op::EnumStore: return;
                default: break;
            }
        }
    }

    // A single-use v<8,f32> load folds into its user's memory operand when the user is a
    // later statement of the same block and no store to the same region lies in between.
    void plan_folds(const std::vector<int>& block) {
        for (size_t i = 0; i < block.size(); ++i) {
            const SStmt& ld = P.stmts[size_t(block[i])];
            plan_cmp_fold(block, i);
            plan_splat_fold(block, i);
            if (ld.op != Op::LoadVec || !is_fvec(P.values[size_t(ld.dst)].ty) || P.values[size_t(ld.dst)].uses != 1) continue;
            for (size_t j = i + 1; j < block.size(); ++j) {
                const SStmt& us = P.stmts[size_t(block[j])];
                if ((us.op == Op::StoreVec || us.op == Op::StoreMasked || us.op == Op::StoreScalar || us.op == Op::EnumStore) &&
                    us.region == ld.region) {
                    bool uses_here = false;
                    for (const Operand& o : us.args) uses_here |= o.is_val(ld.dst);
                    if (!uses_here) break;
                }
                // Phase 2.4: the host (or a callee) may write any region_mut during a call: never fold across it
                if (us.op == Op::CapCall || us.op == Op::Call) break;
                bool found = false;
                for (size_t k = 0; k < us.args.size(); ++k) found |= us.args[k].is_val(ld.dst);
                if (!found) {
                    // a nested block may store to the region (or use the load): never fold across it
                    if (us.op == Op::For || us.op == Op::If || us.op == Op::Switch || us.op == Op::While) break;
                    continue;
                }
                bool other_folded = false;
                for (const Operand& o : us.args) other_folded |= o.k == Operand::K::Val && o.id != ld.dst && fold_[size_t(o.id)] >= 0;
                if (other_folded) break;  // one memory operand per instruction
                const bool commutative2 = us.op == Op::FAdd || us.op == Op::FMul;
                const bool src2_only = us.op == Op::FSub || us.op == Op::FMin || us.op == Op::FMax || us.op == Op::FDiv;
                bool ok = false;
                if (us.op == Op::FFma) ok = (us.args[0].is_val(ld.dst) || us.args[1].is_val(ld.dst)) && !us.args[2].is_val(ld.dst);
                else if (commutative2) ok = !(us.args[0].is_val(ld.dst) && us.args[1].is_val(ld.dst));
                else if (src2_only) ok = us.args[1].is_val(ld.dst) && !us.args[0].is_val(ld.dst);
                else if (us.op == Op::Select) ok = us.args[1].is_val(ld.dst) && !us.args[2].is_val(ld.dst);
                if (ok && us.dst >= 0 && P.values[size_t(us.dst)].ty == P.values[size_t(ld.dst)].ty) fold_[size_t(ld.dst)] = block[i];
                break;
            }
        }
    }

    bool folded(const Operand& o) const { return o.k == Operand::K::Val && fold_[size_t(o.id)] >= 0; }

    MMem folded_mem(const Operand& o, const Copy* c) {
        const SStmt& ld = P.stmts[size_t(fold_[size_t(o.id)])];
        return access(ld, c);
    }

    // ---- Phase 2.1 GPR helpers --------------------------------------------------------------
    // d = ext(src); src < 0: in place (d = ext(d)).
    void ext(int d, ExtK k, int src = -1) {
        MInst m{.op = MOp::Ext, .def = d, .rmw = src < 0, .sub = uint8_t(k)};
        if (src >= 0) m.u[0] = src;
        emit(std::move(m));
    }
    static ExtK zext_of(unsigned w) { return w == 8 ? ExtK::ZX8 : w == 16 ? ExtK::ZX16 : ExtK::ZX32; }
    static ExtK sext_of(unsigned w) { return w == 8 ? ExtK::SX8 : w == 16 ? ExtK::SX16 : ExtK::SX32; }
    // Re-normalizes the low int_bits(t) bits of d: zero-extended (unsigned / bool) or sign-extended (signed).
    void normalize(int d, Ty t) {
        if (int_bits(t) == 64) return;
        ext(d, is_signed(t) ? sext_of(int_bits(t)) : zext_of(int_bits(t)));
    }
    int gpr_copy(const Operand& o) {
        const int d = new_vreg(false);
        if (o.k == Operand::K::Imm) emit(MInst{.op = MOp::MovImm, .def = d, .imm = o.imm});
        else copy_into(d, gpr_of(o));
        return d;
    }
    // a + b / a - b as one three-address `lea` (flag-neutral; the emitter shortens it to `add` when d == a), or mov ; sub.
    int add_sub(bool add, Operand a, Operand b, Ty t) {
        int64_t k = 0;
        if (add && imm32(a) && !imm32(b)) std::swap(a, b);
        const bool ik = imm32(b, &k) && (add || k != INT32_MIN);
        const int ra = gpr_of(a), rb = ik ? -1 : gpr_of(b);
        ExprKey key{add ? int(Op::IAdd) : int(Op::ISub), ra, rb, add ? k : -k, int(t)};
        if (ik) key.op = int(Op::IAdd);
        else if (add && ra > rb) std::swap(key.a, key.b);
        if (const int r = cse_find(key); r >= 0) return r;
        const int d = new_vreg(false);
        if (ik || add) {
            MInst m{.op = MOp::Lea, .def = d};
            m.has_mem = true;
            m.m = MMem{ra, rb, 1, ik ? int32_t(key.imm) : 0};
            emit(std::move(m));
        } else {
            copy_into(d, ra);
            alu_r(5, d, rb);
        }
        normalize(d, t);
        cse_[key] = d;
        return d;
    }
    void unary(MOp op, int d) { emit(MInst{.op = op, .def = d, .rmw = true}); }
    void shift_i(uint8_t digit, int d, int64_t k) { emit(MInst{.op = MOp::ShiftI, .def = d, .rmw = true, .imm = k, .sub = digit}); }
    void setcc(Cond c, int d) { emit(MInst{.op = MOp::Setcc, .def = d, .sub = uint8_t(c)}); }
    // An immediate operand, or a const.<int> value, whose normalized 64-bit value is a sign-extended
    // imm32: folded into the instruction (no register, so no pressure inside loops).
    bool imm32(const Operand& o, int64_t* out = nullptr) const {
        int64_t v = 0;
        if (o.k == Operand::K::Imm) {
            v = o.imm;
        } else if (o.k == Operand::K::Val && P.values[size_t(o.id)].def >= 0) {
            const SStmt& d = P.stmts[size_t(P.values[size_t(o.id)].def)];
            if (d.op != Op::ConstInt && d.op != Op::ConstU64) return false;
            v = int64_t(d.uimm);
        } else {
            return false;
        }
        if (v < INT32_MIN || v > INT32_MAX) return false;
        if (out) *out = v;
        return true;
    }
    // Variable shift count: precolored rcx (cl), taken modulo the operand width.
    int rcx_count(const Operand& k, unsigned w) {
        if (!(P.abi.gprs & (1u << x64::RCX))) fail("variable shift counts live in cl: declare rcx in abi.reg_graph");
        const int cnt = new_vreg(false);
        vregs[size_t(cnt)].fixed = x64::RCX;
        copy_into(cnt, gpr_of(k));
        if (w < 64) alu_i(4, cnt, int64_t(w - 1), false);
        return cnt;
    }
    void shift(uint8_t digit, int d, const Operand& k, unsigned w) {
        if (k.k == Operand::K::Imm) {
            if (k.imm != 0) shift_i(digit, d, k.imm);
            return;
        }
        const int cnt = rcx_count(k, w);
        MInst m{.op = MOp::ShiftCL, .def = d, .rmw = true, .sub = digit};
        m.u[0] = cnt;
        emit(std::move(m));
    }
    // The sign-extended bytes of one idot.i8x16 operand: a row shared by several dot products is loaded once.
    int load_sxbw(int region, const Index& ix, const Copy* c) {
        const MMem mm = mem(region, ix, c);
        const ExprKey key{kCseLoad + 500, mm.base, mm.index, mm.disp, mm.scale};
        if (const int r = cse_find(key); r >= 0) return r;
        MInst m{.op = MOp::VPMovSxBW, .def = new_vreg(true)};
        m.has_mem = true;
        m.m = mm;
        const int d = m.def;
        emit(std::move(m));
        return cse_[key] = d;
    }
    int vpint(uint8_t map, uint8_t opc, int a, int b, bool l = true) {
        const int d = new_vreg(true);
        MInst m{.op = MOp::VPInt, .def = d, .imm = map, .sub = opc, .l = l};
        m.u[0] = a;
        m.u[1] = b;
        emit(std::move(m));
        return d;
    }
    // v0.5.0 (P-4): compact branchless 0-ULP exact u64 -> f64/f32 (10 insts, zero memory loads).
    // If x < 2^63 (signed >= 0): vcvtsi2s{d,s}(x).
    // If x >= 2^63 (signed < 0): 2 * vcvtsi2s{d,s}((x >> 1) | (x & 1)) (sticky bit preserves exact tie-to-even).
    int u64_to_fp(int x, bool dbl) {
        const int t = mov_from(x);
        shr(t, 1);
        const int lsb = mov_from(x);
        alu_i(4, lsb, 1);
        alu_r(1, t, lsb);
        test(x);
        MInst cm{.op = MOp::Cmov, .def = t, .rmw = true, .sub = uint8_t(Cond::GE)};
        cm.u[0] = x;
        emit(std::move(cm));
        const int d = new_vreg(true);
        MInst cv{.op = MOp::VCvtSI, .def = d, .sub = uint8_t(dbl ? 1 : 0), .l = true};
        cv.u[0] = t;
        emit(std::move(cv));
        const int d2 = new_vreg(true);
        MInst ad{.op = MOp::VBinSS, .def = d2, .sub = 0x58, .l = false, .dbl = dbl};
        ad.u[0] = d;
        ad.u[1] = d;
        emit(std::move(ad));
        const int mk = vmov_from_gpr(x, true);
        const int r = new_vreg(true);
        MInst bl{.op = MOp::VBlend, .def = r, .l = false, .dbl = true};
        bl.u[0] = d;
        bl.u[1] = d2;
        bl.u[2] = mk;
        emit(std::move(bl));
        return r;
    }
    int vmov_from_gpr(int g, bool q) {
        const int x = new_vreg(true);
        MInst m{.op = q ? MOp::VMovQ : MOp::VMovD, .def = x};
        m.u[0] = g;
        emit(std::move(m));
        return x;
    }
    void store_scalar(Ty t, int src_vreg, MMem mm) {
        MOp op = MOp::StoreInt;
        uint8_t w = uint8_t(int_bits(t) / 8);
        if (t == Ty::F32) op = MOp::VStoreSS;
        else if (t == Ty::F64) op = MOp::VStoreSD;
        else if (w == 4) op = MOp::StoreD;
        else if (w == 8) op = MOp::StoreQ;
        MInst m{.op = op, .sub = w};
        m.u[0] = src_vreg;
        m.has_mem = true;
        m.m = mm;
        emit(std::move(m));
    }

    // ---- Opt-B: compare fusion ----------------------------------------------------------------
    static Cond negate(Cond c) { return Cond(uint8_t(c) ^ 1u); }

    // Emits the compare of a flag_cmp() statement and returns the condition under which it holds.
    Cond emit_flags(const SStmt& s, const Copy* c) {
        const CmpK k = CmpK(s.kind);
        if (is_fscalar(s.from_ty)) {  // ordered: lt / le swap the operands so that NaN (CF = ZF = 1) reads as false
            const bool swap = k == CmpK::Lt || k == CmpK::Le;
            MInst m{.op = MOp::Ucomis, .dbl = s.from_ty == Ty::F64};
            m.u[0] = vec_of(s.args[swap ? 1 : 0]);
            m.u[1] = vec_of(s.args[swap ? 0 : 1]);
            emit(std::move(m));
            return k == CmpK::Gt || k == CmpK::Lt ? Cond::A : Cond::AE;
        }
        // normalized 64-bit operands: one 64-bit compare orders every width correctly
        int64_t kv = 0;
        if (folded(s.args[0]) || folded(s.args[1])) {
            const size_t f = folded(s.args[0]) ? 0 : 1;
            MInst m{.op = MOp::CmpMem, .sub = uint8_t(f)};
            m.has_mem = true;
            m.m = folded_mem(s.args[f], c);
            m.u[0] = gpr_of(s.args[1 - f]);
            emit(std::move(m));
        } else if (const int a = gpr_of(s.args[0]); imm32(s.args[1], &kv)) {
            MInst m{.op = MOp::AluI, .imm = kv, .sub = 7};
            m.u[0] = a;
            emit(std::move(m));
        } else {
            cmp(a, gpr_of(s.args[1]));
        }
        static constexpr Cond kU[] = {Cond::Z, Cond::NZ, Cond::B, Cond::BE, Cond::A, Cond::AE};
        static constexpr Cond kS[] = {Cond::Z, Cond::NZ, Cond::L, Cond::LE, Cond::G, Cond::GE};
        return is_signed(s.from_ty) ? kS[s.kind] : kU[s.kind];
    }
    Cond emit_lazy_cmp(const SStmt& d, const Copy* c) {
        const int saved = std::exchange(cur_prov_, add_prov(d.text, d.obligation));
        const Cond cc = emit_flags(d, c);
        cur_prov_ = saved;
        return cc;
    }

    // Jumps to `l` iff the bool `b` equals `when`; falls through otherwise (short-circuit over lazy and / or / not).
    void branch(const Operand& b, bool when, int l, const Copy* c) {
        const SStmt* d = lazy_def(b);
        if (!d) {
            test(gpr_of(b));
            jcc(when ? Cond::NZ : Cond::Z, l);
        } else if (d->op == Op::Cmp) {
            const Cond cc = emit_lazy_cmp(*d, c);
            jcc(when ? cc : negate(cc), l);
        } else if (d->op == Op::BitXor || d->op == Op::BitNot) {
            branch(d->args[0], !when, l, c);
        } else if ((d->op == Op::BitOr) == when) {
            branch(d->args[0], when, l, c);
            branch(d->args[1], when, l, c);
        } else {
            const int skip = new_label();
            branch(d->args[0], !when, skip, c);
            branch(d->args[1], when, l, c);
            label(skip);
        }
    }

    // d := (b == when) ? src : d
    void select_into(int d, const Operand& b, int src, bool when, const Copy* c) {
        auto cmov = [&](Cond cc) {
            MInst m{.op = MOp::Cmov, .def = d, .rmw = true, .sub = uint8_t(cc)};
            m.u[0] = src;
            emit(std::move(m));
        };
        const SStmt* e = lazy_def(b);
        if (!e) {
            test(gpr_of(b));
            cmov(when ? Cond::NZ : Cond::Z);
        } else if (e->op == Op::Cmp) {
            const Cond cc = emit_lazy_cmp(*e, c);
            cmov(when ? cc : negate(cc));
        } else if (e->op == Op::BitXor || e->op == Op::BitNot) {
            select_into(d, e->args[0], src, !when, c);
        } else if ((e->op == Op::BitOr) == when) {
            select_into(d, e->args[0], src, when, c);
            select_into(d, e->args[1], src, when, c);
        } else {
            const int t = mov_from(d);
            select_into(t, e->args[1], src, when, c);
            select_into(d, e->args[0], t, when, c);
        }
    }

    // A single-use 64-bit integer load read by one compare of the same block, with no store, call or nested block in
    // between, folds into `cmp [m], r`. Only register-starved leaf units: a spill-frame unit prefers the reusable load.
    void plan_cmp_fold(const std::vector<int>& block, size_t i) {
        const SStmt& ld = P.stmts[size_t(block[i])];
        if (thrifty_ || P.abi.spill || ld.op != Op::LoadScalar || int_bits(ld.scalar_ty) != 64 || !is_int(ld.scalar_ty)) return;
        if (P.values[size_t(ld.dst)].uses != 1 || users_[size_t(ld.dst)].size() != 1) return;
        int at = users_[size_t(ld.dst)][0];
        const SStmt& cm = P.stmts[size_t(at)];
        if (cm.op != Op::Cmp || home_[size_t(at)] != home_[size_t(block[i])]) return;
        const Operand& other = cm.args[cm.args[0].is_val(ld.dst) ? 1 : 0];
        if (imm32(other) || folded(other)) return;
        if (lazy(cm.dst)) {  // the compare is evaluated at its reader
            if (users_[size_t(cm.dst)].size() != 1) return;
            at = users_[size_t(cm.dst)][0];
            const Op r = P.stmts[size_t(at)].op;
            if (r != Op::If && r != Op::SelectScalar && r != Op::While && r != Op::Yield) return;
        }
        for (size_t j = i + 1; j < block.size() && block[j] != at; ++j) {
            switch (P.stmts[size_t(block[j])].op) {
                case Op::For: case Op::While: case Op::If: case Op::Switch: case Op::Call: case Op::CallTable: case Op::CapCall: case Op::DivChk:
                case Op::StoreScalar: case Op::StoreVec: case Op::StoreMasked: case Op::EnumStore: return;
                default: break;
            }
        }
        fold_[size_t(ld.dst)] = block[i];
    }

    // ---- statements -------------------------------------------------------------------------
    void lower_block(const std::vector<int>& block, Copy* c) {
        plan_folds(block);
        for (int id : block) lower_stmt(id, c);
    }

    void lower_stmt(int id, Copy* c) {
        struct SrcScope {
            int& cur;
            int saved;
            ~SrcScope() { cur = saved; }
        } src_scope{cur_src_, std::exchange(cur_src_, id)};
        const SStmt& s = P.stmts[size_t(id)];
        if (s.op == Op::For) {
            lower_for(id, c);
            return;
        }
        if (s.op == Op::If || s.op == Op::Switch) {
            lower_branch(id, c);
            return;
        }
        if (s.op == Op::While) {
            lower_while(id, c);
            return;
        }
        if (s.dst >= 0 && (lazy(s.dst) || (s.op == Op::LoadScalar && fold_[size_t(s.dst)] >= 0))) return;  // evaluated at its reader
        if (s.dst >= 0 && dead_.contains(s.dst)) return;  // strength-reduced
        if (!thrifty_ && depth_[size_t(id)] > 0 && (s.op == Op::ConstF32 || s.op == Op::ConstF64)) return;  // hoist_constants()
        std::string l2 = s.text;
        if (c && c->leaf && c->elem_off != 0) l2 += std::format("   [unrolled copy +{}]", c->elem_off);
        cur_prov_ = add_prov(std::move(l2), s.obligation);
        const Ty dty = s.dst >= 0 ? P.values[size_t(s.dst)].ty : Ty::U64;
        auto def_g = [&](int r) {
            val_vreg_[size_t(s.dst)] = r;
            if (is_fscalar(dty)) vregs[size_t(r)].narrow = true;
        };
        switch (s.op) {
            case Op::ConstF32: {
                if (s.fbits == 0) return;  // zero_const: re-materialized at every use
                def_g(fp_imm(s.fbits, false));
                return;
            }
            case Op::ConstF64: {
                if (s.uimm == 0) return;  // zero_const
                def_g(fp_imm(s.uimm, true));
                return;
            }
            case Op::ConstU64: def_g(mov_imm(int64_t(s.uimm))); return;
            case Op::ConstInt: def_g(mov_imm(int64_t(s.uimm))); return;
            case Op::Splat: {
                const WValue& dv = P.values[size_t(s.dst)];
                if (dv.zero_const) return;
                const bool z = is_zmm(dty);
                const bool d = is_dbl(dty);
                const int y = new_vreg(true);
                vregs[size_t(y)].zmm = z;
                if (dty == Ty::VU32 || dty == Ty::V8I32) {
                    MInst bc{.op = MOp::VPBcastD, .def = y};
                    bc.u[0] = vmov_from_gpr(gpr_of(s.args[0]), false);
                    emit(std::move(bc));
                } else if (s.args[0].k == Operand::K::Param && ctx >= 0) {
                    const int32_t off = abi::ctx_arg_offset(size_t(P.params[size_t(s.args[0].id)].slot));
                    if (ctx < 0) fail("splat of a parameter needs a KernelCtx");
                    MInst m{.op = d ? MOp::VBcastMemSD : MOp::VBcastMem, .def = y, .zmm = z};
                    m.has_mem = true;
                    m.m = MMem{ctx, -1, 1, off};
                    emit(std::move(m));
                    set_remat(y, d ? Remat::CtxBcastSD : Remat::CtxBcast, off);
                } else if (folded(s.args[0])) {
                    MInst m{.op = d ? MOp::VBcastMemSD : MOp::VBcastMem, .def = y, .zmm = z};
                    m.has_mem = true;
                    m.m = folded_mem(s.args[0], c);
                    emit(std::move(m));
                } else {
                    MInst m{.op = d ? MOp::VBcastRegSD : MOp::VBcastReg, .def = y, .zmm = z};
                    m.u[0] = vec_of(s.args[0]);
                    emit(std::move(m));
                }
                def_g(y);
                return;
            }
            case Op::Iota: def_g(load_iota()); return;
            case Op::Iota4: def_g(load_iota4()); return;
            case Op::AlignDown:
            case Op::Rem: {
                const int t = new_vreg(false);
                if (s.args[0].k == Operand::K::Imm) {
                    MInst m{.op = MOp::MovImm, .def = t, .imm = s.args[0].imm};
                    emit(std::move(m));
                } else {
                    copy_into(t, gpr_of(s.args[0]));
                }
                if (s.op == Op::AlignDown) alu_i(4, t, -int64_t(s.uimm));
                else alu_i(4, t, int64_t(s.uimm - 1));
                def_g(t);
                return;
            }
            case Op::IAdd:
            case Op::ISub: {
                if (vec_class(dty)) {
                    const bool q = dty == Ty::V4I64 || dty == Ty::V4U64;  // Phase 4.3: vpaddq / vpsubq
                    def_g(vpint(1, s.op == Op::IAdd ? (q ? 0xD4 : 0xFE) : (q ? 0xFB : 0xFA), vec_of(s.args[0]), vec_of(s.args[1])));
                    return;
                }
                if (s.op == Op::IAdd && dty == Ty::I32 && s.args[0].k == Operand::K::Val && s.args[1].k == Operand::K::Val) {
                    const auto ia = movmsk_lanes_.find(s.args[0].id), ib = movmsk_lanes_.find(s.args[1].id);
                    if (ia != movmsk_lanes_.end() && ib != movmsk_lanes_.end() &&
                        ia->second.first == ib->second.first && (ia->second.second & ib->second.second) == 0u) {
                        const uint8_t combined = uint8_t(ia->second.second | ib->second.second);
                        movmsk_lanes_[s.dst] = {ia->second.first, combined};
                        if (combined == 0xFFu) {
                            const int d = new_vreg(false);
                            MInst m{.op = MOp::VMovMskPS, .def = d};
                            m.u[0] = vec_of(Operand{Operand::K::Val, ia->second.first, 0});
                            emit(std::move(m));
                            def_g(d);
                            return;
                        }
                    }
                }
                def_g(add_sub(s.op == Op::IAdd, s.args[0], s.args[1], dty));
                return;
            }
            case Op::IMul: {
                if (vec_class(dty)) {
                    def_g(vpint(2, 0x40, vec_of(s.args[0]), vec_of(s.args[1])));
                    return;
                }
                Operand a = s.args[0], b = s.args[1];
                if (imm32(a) && !imm32(b)) std::swap(a, b);
                const int t = new_vreg(false);
                int64_t k = 0;
                if (imm32(b, &k) && (k == 3 || k == 5 || k == 9)) {  // lea t, [a + a * (k - 1)]
                    MInst m{.op = MOp::Lea, .def = t};
                    m.has_mem = true;
                    m.m.base = m.m.index = gpr_of(a);
                    m.m.scale = uint8_t(k - 1);
                    emit(std::move(m));
                } else if (imm32(b, &k)) {
                    MInst m{.op = MOp::ImulI, .def = t, .imm = k};
                    m.u[0] = gpr_of(a);
                    emit(std::move(m));
                } else {
                    copy_into(t, gpr_of(a));
                    MInst m{.op = MOp::Imul, .def = t, .rmw = true};
                    m.u[0] = gpr_of(b);
                    emit(std::move(m));
                }
                normalize(t, dty);
                def_g(t);
                return;
            }
            case Op::INeg: {
                const int t = gpr_copy(s.args[0]);
                unary(MOp::Neg, t);
                normalize(t, dty);
                def_g(t);
                return;
            }
            case Op::BitAnd:
            case Op::BitOr:
            case Op::BitXor: {
                if (vec_class(dty)) {
                    const uint8_t opc = s.op == Op::BitAnd ? 0xDB : s.op == Op::BitOr ? 0xEB : 0xEF;
                    def_g(vpint(1, opc, vec_of(s.args[0]), vec_of(s.args[1])));
                    return;
                }
                if (s.op == Op::BitOr && dty == Ty::I32 && s.args[0].k == Operand::K::Val && s.args[1].k == Operand::K::Val) {
                    const auto ia = movmsk_lanes_.find(s.args[0].id), ib = movmsk_lanes_.find(s.args[1].id);
                    if (ia != movmsk_lanes_.end() && ib != movmsk_lanes_.end() && ia->second.first == ib->second.first) {
                        const uint8_t combined = uint8_t(ia->second.second | ib->second.second);
                        movmsk_lanes_[s.dst] = {ia->second.first, combined};
                        if (combined == 0xFFu) {
                            const int d = new_vreg(false);
                            MInst m{.op = MOp::VMovMskPS, .def = d};
                            m.u[0] = vec_of(Operand{Operand::K::Val, ia->second.first, 0});
                            emit(std::move(m));
                            def_g(d);
                            return;
                        }
                    }
                }
                // and / or / xor of normalized operands is normalized (zero- or sign-extension is kept)
                const uint8_t digit = s.op == Op::BitAnd ? 4 : s.op == Op::BitOr ? 1 : 6;
                int64_t k = 0;
                const bool ik = imm32(s.args[1], &k);
                const int a = gpr_of(s.args[0]), b = ik ? -1 : gpr_of(s.args[1]);
                const ExprKey key{int(s.op), b >= 0 ? std::min(a, b) : a, b >= 0 ? std::max(a, b) : -1, k, 0};
                if (const int r = cse_find(key); r >= 0) {
                    def_g(r);
                    return;
                }
                const int t = mov_from(a);
                if (ik) alu_i(digit, t, k);
                else alu_r(digit, t, b);
                cse_[key] = t;
                def_g(t);
                return;
            }
            case Op::BitNot: {
                const int t = gpr_copy(s.args[0]);
                if (dty == Ty::Bool) {
                    alu_i(6, t, 1);  // logical not of 0 / 1
                } else {
                    unary(MOp::Not, t);
                    if (is_unsigned(dty)) normalize(t, dty);  // ~ of a sign-extended value stays sign-extended
                }
                def_g(t);
                return;
            }
            case Op::Shl:
            case Op::Shr:
            case Op::Sar: {
                if (dty == Ty::VU32 || dty == Ty::V8I32) {
                    const MOp mop = s.op == Op::Shl ? MOp::VPSllDI : s.op == Op::Shr ? MOp::VPSrlDI : MOp::VPSraDI;
                    MInst m{.op = mop, .def = new_vreg(true), .imm = s.args[1].imm};
                    m.u[0] = vec_of(s.args[0]);
                    const int d = m.def;
                    emit(std::move(m));
                    def_g(d);
                    return;
                }
                const unsigned w = int_bits(dty);
                if (w == 64 && s.args[1].k != Operand::K::Imm) {
                    const int d = new_vreg(false);
                    MInst m{.op = MOp::ShiftX, .def = d, .sub = uint8_t(s.op == Op::Shl ? 4 : s.op == Op::Shr ? 5 : 7)};
                    m.u[0] = gpr_of(s.args[0]);
                    m.u[1] = gpr_of(s.args[1]);
                    emit(std::move(m));
                    def_g(d);
                    return;
                }
                const int t = gpr_copy(s.args[0]);
                if (s.op == Op::Shl) {
                    shift(4, t, s.args[1], w);
                    normalize(t, dty);
                } else if (s.op == Op::Shr) {  // logical shift of the w-bit pattern
                    const bool fix = is_signed(dty) && w < 64;
                    if (fix) ext(t, zext_of(w));
                    shift(5, t, s.args[1], w);
                    if (fix) normalize(t, dty);
                } else {  // arithmetic shift of the w-bit pattern
                    const bool fix = is_unsigned(dty) && w < 64;
                    if (fix) ext(t, sext_of(w));
                    shift(7, t, s.args[1], w);
                    if (fix) normalize(t, dty);
                }
                def_g(t);
                return;
            }
            case Op::Popcnt:
            case Op::Clz: {
                const unsigned w = int_bits(dty);
                int x = gpr_of(s.args[0]);
                if (is_signed(dty) && w < 64) {  // count over the w-bit pattern, not the sign extension
                    const int z = new_vreg(false);
                    ext(z, zext_of(w), x);
                    x = z;
                }
                const int d = new_vreg(false);
                MInst m{.op = MOp::BitUn, .def = d, .sub = uint8_t(s.op == Op::Popcnt ? 0 : 2)};
                m.u[0] = x;
                emit(std::move(m));
                if (s.op == Op::Clz && w < 64) alu_i(5, d, int64_t(64 - w));
                def_g(d);
                return;
            }
            case Op::Ctz: {
                const unsigned w = int_bits(dty);
                int x = gpr_of(s.args[0]);
                if (w < 32) {  // tzcnt(x | 1 << w): a zero input counts exactly w (tzcnt r32 / r64 do so by themselves)
                    const int t = gpr_copy(s.args[0]);
                    alu_i(1, t, int64_t(1) << w);
                    x = t;
                }
                const int d = new_vreg(false);
                MInst m{.op = MOp::BitUn, .def = d, .sub = 1, .l = w != 32};
                m.u[0] = x;
                emit(std::move(m));
                def_g(d);
                return;
            }
            case Op::Bswap: {
                const unsigned w = int_bits(dty);
                const int t = gpr_copy(s.args[0]);
                if (w > 8) {
                    unary(MOp::Bswap, t);
                    if (w < 64) shift_i(5, t, int64_t(64 - w));
                    if (is_signed(dty)) normalize(t, dty);
                }
                def_g(t);
                return;
            }
            case Op::Cmp: {
                const Ty t = s.from_ty;
                const CmpK k = CmpK(s.kind);
                const int d = new_vreg(false);
                if (is_fscalar(t)) {
                    // vucomiss / vucomisd: unordered sets ZF = PF = CF = 1. Ordered lt / le / gt / ge
                    // (false on NaN) via seta / setae (operands swapped for lt / le); eq = ZF & !PF,
                    // ne = !ZF | PF (true on NaN), exactly IEEE-754 == / !=.
                    if (flag_cmp(s)) {
                        setcc(emit_flags(s, c), d);
                    } else {
                        MInst m{.op = MOp::Ucomis, .dbl = t == Ty::F64};
                        m.u[0] = vec_of(s.args[0]);
                        m.u[1] = vec_of(s.args[1]);
                        emit(std::move(m));
                        const int p = new_vreg(false);
                        setcc(k == CmpK::Eq ? Cond::Z : Cond::NZ, d);
                        setcc(k == CmpK::Eq ? Cond::NP : Cond::P, p);
                        alu_r(k == CmpK::Eq ? 4 : 1, d, p);
                    }
                } else {
                    setcc(emit_flags(s, c), d);
                }
                ext(d, ExtK::ZX8);
                def_g(d);
                return;
            }
            case Op::SelectScalar: {
                if (is_gpr_ty(dty)) {  // mov d, b ; cmp / test ; cmovcc d, a
                    const int ra = gpr_of(s.args[1]), rb = gpr_of(s.args[2]);
                    const int d = mov_from(rb);
                    select_into(d, s.args[0], ra, true, c);
                    def_g(d);
                } else if (s.args[2].k == Operand::K::Val && P.values[size_t(s.args[2].id)].zero_const) {
                    // c ? a : +0.0  ==  a & -c (all-ones / zero qword): no +0.0 register, no blend
                    const int ra = vec_of(s.args[1]);
                    const int mk = gpr_copy(s.args[0]);
                    unary(MOp::Neg, mk);
                    const int x = vmov_from_gpr(mk, true);
                    const int d = new_vreg(true);
                    MInst m{.op = MOp::VBin, .def = d, .sub = 0x54, .l = false, .dbl = true};
                    m.u[0] = ra;
                    m.u[1] = x;
                    emit(std::move(m));
                    def_g(d);
                } else {  // mask = -c (all-ones / zero qword) ; vblendvpd d, b, a, mask
                    const int ra = vec_of(s.args[1]), rb = vec_of(s.args[2]);
                    const int mk = gpr_copy(s.args[0]);
                    unary(MOp::Neg, mk);
                    const int x = vmov_from_gpr(mk, true);
                    const int d = new_vreg(true);
                    MInst m{.op = MOp::VBlend, .def = d, .l = false, .dbl = true};
                    m.u[0] = rb;
                    m.u[1] = ra;
                    m.u[2] = x;
                    emit(std::move(m));
                    def_g(d);
                }
                return;
            }
            case Op::LoadScalar: {
                if (s.scalar_ty == Ty::I32 && s.region >= 0 && P.params[size_t(s.region)].local) {
                    const auto it = local_movmsk_.find(s.region);
                    const int64_t lane = s.index.base.k == Operand::K::None ? s.index.add
                                       : s.index.base.k == Operand::K::Imm  ? s.index.base.imm + s.index.add
                                                                            : -1;
                    if (it != local_movmsk_.end() && lane >= 0 && lane < 8 &&
                        it->second.home_stmt == home_[size_t(id)].stmt && it->second.home_arm == home_[size_t(id)].arm) {
                        movmsk_lanes_[s.dst] = {it->second.mask_val, uint8_t(1u << lane)};
                    }
                }
                const Ty t = s.scalar_ty;
                const MMem mm = access(s, c);
                const bool f = is_fscalar(t);
                const ExprKey key{kCseLoad + int(t), mm.base, mm.index, mm.disp, mm.scale};
                if (const int r = cse_find(key); r >= 0) {
                    def_g(r);
                    return;
                }
                const int d = new_vreg(f);
                MInst m{.def = d};
                if (t == Ty::F32) m.op = MOp::VLoadSS;
                else if (t == Ty::F64) m.op = MOp::VLoadSD;
                else if (t == Ty::U32) m.op = MOp::LoadD;                   // mov r32, m32 (zero-extends)
                else if (t == Ty::U64 || t == Ty::I64) m.op = MOp::LoadQ;
                else {
                    m.op = MOp::LoadInt;
                    m.sub = uint8_t(t == Ty::I32 ? ExtK::SX32 : is_signed(t) ? sext_of(int_bits(t)) : zext_of(int_bits(t)));
                }
                m.has_mem = true;
                m.m = mm;
                emit(std::move(m));
                if (t == Ty::Bool) {
                    // A bool region byte is untrusted memory: canonicalize any non-zero byte to 1
                    // (test r, r ; setnz r8 ; movzx r64, r8) so no value other than 0 / 1 escapes.
                    const int b = new_vreg(false);
                    test(d);
                    setcc(Cond::NZ, b);
                    ext(b, ExtK::ZX8);
                    cse_[key] = b;
                    def_g(b);
                    return;
                }
                cse_[key] = d;
                def_g(d);
                return;
            }
            case Op::ByteAsciiMask32: {  // vmovdqu ymm, [S + i] ; vpmovmskb r32, ymm
                const int y = new_vreg(true);
                MInst ld{.op = MOp::VLoadDQ, .def = y};
                ld.has_mem = true;
                ld.m = mem(s.region, s.index, c);
                emit(std::move(ld));
                const int d = new_vreg(false);
                MInst mk{.op = MOp::VPMovMskB, .def = d};
                mk.u[0] = y;
                emit(std::move(mk));
                def_g(d);
                return;
            }
            case Op::ByteEqMask32: {  // vpcmpeqb ymm, needle, [S + i] ; vpmovmskb r32, ymm
                const int needle = byte_bcast(s.args[0]);
                const int y = new_vreg(true);
                MInst cm{.op = MOp::VPCmpEqB, .def = y};
                cm.u[0] = needle;
                cm.has_mem = true;
                cm.m = mem(s.region, s.index, c);
                emit(std::move(cm));
                const int d = new_vreg(false);
                MInst mk{.op = MOp::VPMovMskB, .def = d};
                mk.u[0] = y;
                emit(std::move(mk));
                def_g(d);
                return;
            }
            case Op::StoreScalar: {
                if (s.region >= 0 && P.params[size_t(s.region)].local) {
                    local_movmsk_.erase(s.region);
                    const int64_t lane = s.index.base.k == Operand::K::None ? s.index.add
                                       : s.index.base.k == Operand::K::Imm  ? s.index.base.imm + s.index.add
                                                                            : -1;
                    bool matched = false;
                    if (home_[size_t(id)].stmt == -1 && s.scalar_ty == Ty::F32 && lane >= 0 && lane < 8 &&
                        s.args[0].k == Operand::K::Val) {
                        const int ds = P.values[size_t(s.args[0].id)].def;
                        if (ds >= 0 && P.stmts[size_t(ds)].op == Op::ConstF32 &&
                            P.stmts[size_t(ds)].fbits == (0x3F800000u + (uint32_t(lane) << 23))) {
                            local_pow2_[s.region] = uint8_t(local_pow2_[s.region] | (1u << lane));
                            matched = true;
                        }
                    }
                    if (!matched) local_pow2_.erase(s.region);
                }
                const Ty t = s.scalar_ty;
                const int v = is_fscalar(t) ? vec_of(s.args[0]) : gpr_of(s.args[0]);
                store_scalar(t, v, access(s, c));
                return;
            }
            case Op::EnumStore: {
                store_scalar(s.scalar_ty, mov_imm(int64_t(s.uimm)), mem(s.region, s.index, c, s.field_off));
                for (size_t i = 0; i < s.fields.size(); ++i) {
                    const Ty t = s.fields[i].second;
                    const int v = is_fscalar(t) ? vec_of(s.args[i]) : gpr_of(s.args[i]);
                    store_scalar(t, v, mem(s.region, s.index, c, s.fields[i].first));
                }
                return;
            }
            case Op::LoadVec: {
                if (home_[size_t(id)].stmt == -1 && dty == Ty::VF32 && s.region >= 0 && P.params[size_t(s.region)].local &&
                    ((s.index.base.k == Operand::K::None && s.index.add == 0) ||
                     (s.index.base.k == Operand::K::Imm && s.index.base.imm + s.index.add == 0))) {
                    const auto it = local_pow2_.find(s.region);
                    if (it != local_pow2_.end() && it->second == 0xFFu) pow2_vec_[s.dst] = true;
                }
                if (fold_[size_t(s.dst)] >= 0) return;  // emitted as the user's memory operand
                const bool z = is_zmm(dty);
                const int t = new_vreg(true);
                vregs[size_t(t)].zmm = z;
                MInst m{.op = (dty == Ty::VF32 || dty == Ty::V16F32) ? MOp::VLoad
                            : (dty == Ty::V4F64 || dty == Ty::V8F64) ? MOp::VLoadPD
                                                                     : MOp::VLoadDQ,
                        .def = t, .zmm = z};
                m.has_mem = true;
                m.m = mem(s.region, s.index, c);
                emit(std::move(m));
                def_g(t);
                return;
            }
            case Op::StoreVec: {
                if (s.region >= 0 && P.params[size_t(s.region)].local) {
                    local_pow2_.erase(s.region);
                    local_movmsk_.erase(s.region);
                    const bool at0 = (s.index.base.k == Operand::K::None && s.index.add == 0) ||
                                     (s.index.base.k == Operand::K::Imm && s.index.base.imm + s.index.add == 0);
                    if (at0 && s.scalar_ty == Ty::I32 && s.args[0].k == Operand::K::Val) {
                        if (const auto it = movmsk_src_.find(s.args[0].id); it != movmsk_src_.end()) {
                            local_movmsk_[s.region] = LocalMovMsk{it->second, home_[size_t(id)].stmt, home_[size_t(id)].arm};
                        }
                    }
                }
                const bool z = s.args[0].k == Operand::K::Val && is_zmm(P.values[size_t(s.args[0].id)].ty);
                MInst m{.op = s.nt ? MOp::VStoreNT : s.scalar_ty == Ty::F64 ? MOp::VStorePD : MOp::VStore, .zmm = z};
                m.u[0] = vec_of(s.args[0]);
                m.has_mem = true;
                m.m = mem(s.region, s.index, c);
                emit(std::move(m));
                return;
            }
            case Op::FenceStore: emit(MInst{.op = MOp::SFence}); return;
            case Op::Prefetch: {
                MInst m{.op = MOp::Prefetch};
                m.has_mem = true;
                m.m = mem(s.region, s.index, c);
                emit(std::move(m));
                return;
            }
            case Op::LoadMasked: {
                const int t = new_vreg(true);
                MInst m{.op = s.scalar_ty == Ty::F64 ? MOp::VMaskLoadPD : P.params[size_t(s.region)].elem_f32 ? MOp::VMaskLoad : MOp::VPMaskLoad,
                        .def = t};
                m.u[0] = vec_of(s.args[0]);
                m.has_mem = true;
                m.m = mem(s.region, s.index, c);
                emit(std::move(m));
                def_g(t);
                return;
            }
            case Op::StoreMasked: {
                MInst m{.op = s.scalar_ty == Ty::F64 ? MOp::VMaskStorePD : MOp::VMaskStore};
                m.u[0] = vec_of(s.args[0]);
                m.u[1] = vec_of(s.args[1]);
                m.has_mem = true;
                m.m = mem(s.region, s.index, c);
                emit(std::move(m));
                return;
            }
            case Op::Gather: {
                // mask: re-materialized all-ones, or a private copy (vgatherdps zeroes it)
                const WValue& mv = P.values[size_t(s.args[1].id)];
                int mk = -1;
                if (mv.ones_const) {
                    mk = vones();
                } else {
                    mk = new_vreg(true);
                    copy_into(mk, vec_of(s.args[1]));
                }
                const int idx = vec_of(s.args[0]);
                const int g = vzero();  // inactive lanes are 0.0 (and no false dependency)
                MInst m{.op = MOp::VGather, .def = g, .rmw = true};
                m.u[0] = idx;
                m.clob = mk;
                m.has_mem = true;
                m.m = MMem{region_base(s.region), -1, 4, 0};
                emit(std::move(m));
                def_g(g);
                return;
            }
            case Op::FAdd:
            case Op::FSub:
            case Op::FMul:
            case Op::FMin:
            case Op::FMax:
            case Op::FDiv: {
                const bool packed = is_fvec(dty);
                const bool z = is_zmm(dty);
                static constexpr uint8_t kOpc[] = {0x58, 0x5C, 0x59, 0x5D, 0x5F, 0x5E};
                const uint8_t opc = kOpc[s.op == Op::FAdd ? 0 : s.op == Op::FSub ? 1 : s.op == Op::FMul ? 2 : s.op == Op::FMin ? 3 : s.op == Op::FMax ? 4 : 5];
                const bool comm = s.op == Op::FAdd || s.op == Op::FMul;
                Operand a = s.args[0], b = s.args[1];
                MMem pm;
                if (folded(a) && !folded(b) && comm) std::swap(a, b);
                if (!packed && comm && fp_param(a) && !fp_param(b)) std::swap(a, b);
                const int d = new_vreg(true);
                vregs[size_t(d)].zmm = z;
                MInst m{.op = packed ? MOp::VBin : MOp::VBinSS, .def = d, .sub = opc, .l = packed, .dbl = is_dbl(dty), .zmm = z};
                m.u[0] = vec_of(a);
                if (folded(b)) {
                    m.has_mem = true;
                    m.m = folded_mem(b, c);
                } else if (!packed && (cur_loop_ < 0 || thrifty_) && param_mem(b, pm)) {
                    m.has_mem = true;
                    m.m = pm;
                } else {
                    m.u[1] = vec_of(b);
                }
                emit(std::move(m));
                def_g(d);
                return;
            }
            case Op::FFma: {
                const bool packed = is_fvec(dty);
                const bool z = is_zmm(dty);
                Operand a = s.args[0], b = s.args[1];
                MMem pm;
                if (folded(a) && !folded(b)) std::swap(a, b);
                if (!packed && fp_param(a) && !fp_param(b)) std::swap(a, b);
                const int t = new_vreg(true);
                vregs[size_t(t)].zmm = z;
                const bool zero_addend = s.args[2].k == Operand::K::Val && P.values[size_t(s.args[2].id)].zero_const;
                if (zero_addend) emit(MInst{.op = MOp::VZero, .def = t});
                else copy_into(t, vec_of(s.args[2]));
                MInst m{.op = MOp::VFma, .def = t, .rmw = true, .l = packed, .dbl = is_dbl(dty), .zmm = z};
                m.sub = packed ? 1 : 0;
                m.u[0] = vec_of(a);
                if (folded(b)) {
                    m.has_mem = true;
                    m.m = folded_mem(b, c);
                } else if (!packed && (cur_loop_ < 0 || thrifty_) && param_mem(b, pm)) {
                    m.has_mem = true;
                    m.m = pm;
                } else {
                    m.u[1] = vec_of(b);
                }
                emit(std::move(m));
                def_g(t);
                return;
            }
            case Op::FSqrt: {
                const bool z = is_zmm(dty);
                const int d = new_vreg(true);
                vregs[size_t(d)].zmm = z;
                MInst m{.op = MOp::VSqrt, .def = d, .l = is_fvec(dty), .dbl = is_dbl(dty), .zmm = z};
                m.u[0] = vec_of(s.args[0]);
                emit(std::move(m));
                def_g(d);
                return;
            }
            case Op::FAbs:
            case Op::FNeg: {
                // and with ~sign / xor with sign: the mask is built from an immediate (no rodata)
                const bool dbl = is_dbl(dty), packed = is_fvec(dty), abs = s.op == Op::FAbs;
                const uint64_t bits = sign_mask(abs, dbl);
                const auto hoisted = packed ? fmask_.end() : fmask_.find({bits, dbl});
                int mk = hoisted != fmask_.end() && cur_loop_ >= 0 ? hoisted->second : vmov_from_gpr(mov_imm(int64_t(bits)), dbl);
                if (packed) {
                    const int y = new_vreg(true);
                    MInst bc{.op = dbl ? MOp::VBcastRegSD : MOp::VPBcastD, .def = y};
                    bc.u[0] = mk;
                    emit(std::move(bc));
                    mk = y;
                }
                const int d = new_vreg(true);
                MInst m{.op = MOp::VBin, .def = d, .sub = uint8_t(abs ? 0x54 : 0x57), .l = packed, .dbl = dbl};
                m.u[0] = vec_of(s.args[0]);
                m.u[1] = mk;
                emit(std::move(m));
                def_g(d);
                return;
            }
            case Op::Select: {  // m ? x : y  ==  vblendvps / vblendvpd d, y, x, m
                if (dty == Ty::VF32 && s.args[0].k == Operand::K::Val &&
                    s.args[1].k == Operand::K::Val && pow2_vec_.count(s.args[1].id) &&
                    s.args[2].k == Operand::K::Val && P.values[size_t(s.args[2].id)].zero_const) {
                    movmsk_src_[s.dst] = s.args[0].id;
                }
                const int d = new_vreg(true);
                MInst m{.op = MOp::VBlend, .def = d, .dbl = dty == Ty::V4F64};
                m.u[0] = vec_of(s.args[2]);
                m.u[2] = vec_of(s.args[0]);
                if (folded(s.args[1])) {
                    m.has_mem = true;
                    m.m = folded_mem(s.args[1], c);
                } else {
                    m.u[1] = vec_of(s.args[1]);
                }
                emit(std::move(m));
                def_g(d);
                return;
            }
            case Op::MaskLt:
            case Op::MaskLt64: {
                // lanes (iota: 0..7 dwords / 0..3 qwords, signed) < s  ==  vpcmpgt{d,q}(broadcast(s), iota).
                // s must fit a positive dword: idx.rem / small constants do by construction,
                // anything else is clamped to 0x7fffffff first (same mask for lanes 0..7).
                const bool q = s.op == Op::MaskLt64;
                const Operand& so = s.args[1];
                int sr = gpr_of(so);
                bool small = so.k == Operand::K::Imm && so.imm >= 0 && so.imm <= 0x7fffffff;
                if (so.k == Operand::K::Val) {
                    const WValue& sv = P.values[size_t(so.id)];
                    const SStmt* d = sv.def >= 0 ? &P.stmts[size_t(sv.def)] : nullptr;
                    small = d && ((d->op == Op::Rem && d->uimm <= 0x80000000ull) || (d->op == Op::ConstU64 && d->uimm <= 0x7fffffffull));
                }
                if (!small) {
                    const int t = new_vreg(false);
                    copy_into(t, sr);
                    MInst cm{.op = MOp::AluI, .imm = 0x7fffffff, .sub = 7};
                    cm.u[0] = t;
                    emit(std::move(cm));
                    const int ok = new_label();
                    jcc(Cond::BE, ok);
                    emit(MInst{.op = MOp::MovImm, .def = t, .imm = 0x7fffffff});
                    label(ok);
                    sr = t;
                }
                const int x = vmov_from_gpr(sr, q);
                const int y = new_vreg(true);
                MInst bc{.op = q ? MOp::VPBcastQ : MOp::VPBcastD, .def = y};
                bc.u[0] = x;
                emit(std::move(bc));
                const int mk = new_vreg(true);
                MInst cmpm{.op = q ? MOp::VPCmpGtQ : MOp::VPCmpGtD, .def = mk};
                cmpm.u[0] = y;
                cmpm.u[1] = vec_of(s.args[0]);
                emit(std::move(cmpm));
                def_g(mk);
                return;
            }
            case Op::MaskLtF:
            case Op::MaskLtF64: {
                const int d = new_vreg(true);
                MInst m{.op = MOp::VCmpPS, .def = d, .imm = 0x11, .dbl = s.op == Op::MaskLtF64};
                m.u[0] = vec_of(s.args[0]);
                m.u[1] = vec_of(s.args[1]);
                emit(std::move(m));
                def_g(d);
                return;
            }
            // ---- Phase 4.3 ----------------------------------------------------------------------
            case Op::FRound: {
                const int d = new_vreg(true);
                MInst m{.op = MOp::VRound, .def = d, .sub = uint8_t(s.uimm), .l = is_fvec(dty), .dbl = is_dbl(dty)};
                m.u[0] = vec_of(s.args[0]);
                emit(std::move(m));
                def_g(d);
                return;
            }
            case Op::MulHi: {
                // rax = a ; mul / imul b ; result = rdx (rax holds the low half, discarded)
                const uint16_t kRaxRdx = uint16_t((1u << x64::RAX) | (1u << x64::RDX));
                if ((P.abi.gprs & kRaxRdx) != kRaxRdx) fail("imul.hi_* writes rdx:rax: declare rax and rdx in abi.reg_graph");
                const int ax = new_vreg(false);
                vregs[size_t(ax)].fixed = x64::RAX;
                copy_into(ax, gpr_of(s.args[0]));
                const int b = gpr_copy(s.args[1]);
                vregs[size_t(b)].forbid = kRaxRdx;
                const int hi = new_vreg(false), lo = new_vreg(false);
                vregs[size_t(hi)].fixed = x64::RDX;
                vregs[size_t(lo)].fixed = x64::RAX;
                MInst m{.op = MOp::MulHi, .def = hi, .sub = uint8_t(s.kind)};
                m.u[0] = ax;
                m.u[1] = b;
                m.defs_extra.push_back(lo);
                emit(std::move(m));
                def_g(mov_from(hi));
                return;
            }
            case Op::Rot: {
                const bool w64 = int_bits(dty) == 64;
                const uint8_t digit = uint8_t(s.kind == 1 ? 1 : 0);
                const int t = gpr_copy(s.args[0]);
                const Operand& k = s.args[1];
                if (k.k == Operand::K::Imm) {
                    if (k.imm != 0) emit(MInst{.op = MOp::ShiftI, .def = t, .rmw = true, .imm = k.imm, .sub = digit, .l = w64});
                } else {
                    const int cnt = rcx_count(k, 64);  // the hardware masks the count to 6 (r64) / 5 (r32) bits
                    MInst m{.op = MOp::ShiftCL, .def = t, .rmw = true, .sub = digit, .l = w64};
                    m.u[0] = cnt;
                    emit(std::move(m));
                }
                def_g(t);
                return;
            }
            case Op::MaskAllTrue: return;  // re-materialized at every use
            case Op::IDot: {  // vpmovsxbw x 2 ; vpmaddwd: |pair sum| <= 2 * 128 * 128 = 2^15, exact in i32
                const int x = load_sxbw(s.region, s.index, c), y = load_sxbw(s.region2, s.index2, c);
                def_g(vpint(1, 0xF5, x, y));
                return;
            }
            case Op::FExp: def_g(exp_fast(vec_of(s.args[0]))); return;
            case Op::FLog: def_g(log_fast(vec_of(s.args[0]))); return;
            case Op::VecShuffle: {
                const int d = new_vreg(true);
                const MOp mop = dty == Ty::V4F64 ? MOp::VPermPD : dty == Ty::VF32 ? MOp::VPermIlPS : MOp::VPShufD;
                MInst m{.op = mop, .def = d, .imm = int64_t(s.uimm), .sub = uint8_t(mop == MOp::VPShufD ? 1 : 0)};
                m.u[0] = vec_of(s.args[0]);
                emit(std::move(m));
                def_g(d);
                return;
            }
            case Op::ReduceAdd:
            case Op::ReduceMax: {
                if (dty == Ty::I32) {
                    if (s.args[0].k == Operand::K::Val) {
                        if (const auto it = movmsk_src_.find(s.args[0].id); it != movmsk_src_.end()) {
                            const int d = new_vreg(false);
                            MInst m{.op = MOp::VMovMskPS, .def = d};
                            m.u[0] = vec_of(Operand{Operand::K::Val, it->second, 0});
                            emit(std::move(m));
                            def_g(d);
                            return;
                        }
                    }
                    int v = vec_of(s.args[0]);
                    for (const int k : {-1, 0x4E, 0xB1}) {  // fold the upper half, the upper qword, the odd dword
                        MInst m{.op = k < 0 ? MOp::VExtractI : MOp::VPShufD, .def = new_vreg(true), .imm = std::max(k, 0)};
                        m.u[0] = v;
                        const int h = m.def;
                        emit(std::move(m));
                        v = vpint(1, 0xFE, v, h, false);
                    }
                    const int d = new_vreg(false);
                    MInst m{.op = MOp::VMovToGp, .def = d, .sub = 4};
                    m.u[0] = v;
                    emit(std::move(m));
                    ext(d, ExtK::SX32);
                    isum_[d] = v;
                    def_g(d);
                    return;
                }
                const uint8_t opc = s.op == Op::ReduceMax ? 0x5F : 0x58;
                const bool dbl = dty == Ty::F64;
                int src = vec_of(s.args[0]);
                if (s.args[0].k == Operand::K::Val && is_zmm(P.values[size_t(s.args[0].id)].ty)) {
                    // Fold 512-bit ZMM -> 256-bit YMM via vextractf64x4 ymm, zmm, 1 + 256-bit vadd/vmax
                    const int zhi = new_vreg(true);
                    MInst ez{.op = MOp::VExtractZ, .def = zhi};
                    ez.u[0] = src;
                    emit(std::move(ez));
                    const int yfolded = new_vreg(true);
                    MInst af{.op = MOp::VBin, .def = yfolded, .sub = opc, .l = true, .dbl = dbl};
                    af.u[0] = src;
                    af.u[1] = zhi;
                    emit(std::move(af));
                    src = yfolded;
                }
                const int t1 = new_vreg(true);
                MInst ex{.op = MOp::VExtract, .def = t1};
                ex.u[0] = src;
                emit(std::move(ex));
                const int d1 = new_vreg(true);
                MInst a1{.op = MOp::VBin, .def = d1, .sub = opc, .l = false, .dbl = dbl};
                a1.u[0] = src;
                a1.u[1] = t1;
                emit(std::move(a1));
                int last = d1;
                if (!dbl) {
                    const int t2 = new_vreg(true);
                    MInst s1{.op = MOp::VShuf, .def = t2, .imm = 0x0E};
                    s1.u[0] = d1;
                    emit(std::move(s1));
                    const int d2 = new_vreg(true);
                    MInst a2{.op = MOp::VBin, .def = d2, .sub = opc, .l = false};
                    a2.u[0] = d1;
                    a2.u[1] = t2;
                    emit(std::move(a2));
                    last = d2;
                }
                const int t3 = new_vreg(true);
                MInst s2{.op = MOp::VShuf, .def = t3, .imm = 0x01, .dbl = dbl};
                s2.u[0] = last;
                emit(std::move(s2));
                const int d3 = new_vreg(true);
                MInst a3{.op = MOp::VBinSS, .def = d3, .sub = opc, .l = false, .dbl = dbl};
                a3.u[0] = last;
                a3.u[1] = t3;
                emit(std::move(a3));
                def_g(d3);
                return;
            }
            case Op::Cast: {
                const CastK k = CastK(s.kind);
                switch (k) {
                    case CastK::Zext: {
                        const unsigned ws = int_bits(s.from_ty), wt = int_bits(dty);
                        const int t = gpr_copy(s.args[0]);
                        if (is_signed(s.from_ty) && ws < 64) ext(t, zext_of(ws));
                        if (wt == ws && is_signed(dty)) normalize(t, dty);
                        def_g(t);
                        return;
                    }
                    case CastK::Sext: {
                        const unsigned ws = int_bits(s.from_ty);
                        const int t = gpr_copy(s.args[0]);
                        if (is_unsigned(s.from_ty) && ws < 64) ext(t, sext_of(ws));
                        if (is_unsigned(dty)) normalize(t, dty);
                        def_g(t);
                        return;
                    }
                    case CastK::Trunc: {
                        const int t = gpr_copy(s.args[0]);
                        if (dty != s.from_ty) normalize(t, dty);
                        def_g(t);
                        return;
                    }
                    case CastK::I32F32:
                    case CastK::I64F64:
                    case CastK::I64F32:
                    case CastK::I32F64: {
                        if (unrolled_ && k == CastK::I32F32 && s.args[0].k == Operand::K::Val) {  // a sum of lanes is still in its xmm register
                            const auto sum = isum_.find(val_vreg_[size_t(s.args[0].id)]);
                            if (sum != isum_.end()) {
                                MInst m{.op = MOp::VCvtDQ2PS, .def = new_vreg(true)};
                                m.u[0] = sum->second;
                                const int f = m.def;
                                emit(std::move(m));
                                def_g(f);
                                return;
                            }
                        }
                        const int d = new_vreg(true);
                        MInst m{.op = MOp::VCvtSI, .def = d, .sub = uint8_t((k == CastK::I32F32 || k == CastK::I64F32) ? 0 : 1), .l = (k == CastK::I64F64 || k == CastK::I64F32)};
                        m.u[0] = gpr_of(s.args[0]);
                        emit(std::move(m));
                        def_g(d);
                        return;
                    }
                    case CastK::F32F64:
                    case CastK::F64F32: {
                        const int d = new_vreg(true);
                        MInst m{.op = MOp::VCvtF, .def = d, .sub = uint8_t(k == CastK::F32F64 ? 0 : 1)};
                        m.u[0] = vec_of(s.args[0]);
                        emit(std::move(m));
                        def_g(d);
                        return;
                    }
                    case CastK::F32I32:
                    case CastK::F64I64: {
                        // truncation toward zero; NaN / out of range give the x86 integer indefinite
                        // value (INT32_MIN / INT64_MIN): defined, never a trap
                        const int d = new_vreg(false);
                        MInst m{.op = MOp::VCvtT, .def = d, .sub = uint8_t(k == CastK::F32I32 ? 0 : 1), .l = k == CastK::F64I64};
                        m.u[0] = vec_of(s.args[0]);
                        emit(std::move(m));
                        if (k == CastK::F32I32) ext(d, ExtK::SX32);
                        def_g(d);
                        return;
                    }
                    case CastK::BitF32U32:
                    case CastK::BitF64U64: {
                        const int d = new_vreg(false);
                        MInst m{.op = MOp::VMovToGp, .def = d, .sub = uint8_t(k == CastK::BitF32U32 ? 4 : 8)};
                        m.u[0] = vec_of(s.args[0]);
                        emit(std::move(m));
                        def_g(d);
                        return;
                    }
                    case CastK::BitU32F32:
                    case CastK::BitU64F64: def_g(vmov_from_gpr(gpr_of(s.args[0]), k == CastK::BitU64F64)); return;
                    // ---- Phase 4.3 ----------------------------------------------------------------
                    case CastK::U32F32:
                    case CastK::U32F64: {  // a zero-extended u32 is a non-negative i64: one exact / correctly rounded vcvtsi2s{s,d} r64
                        const int d = new_vreg(true);
                        MInst m{.op = MOp::VCvtSI, .def = d, .sub = uint8_t(k == CastK::U32F32 ? 0 : 1), .l = true};
                        m.u[0] = gpr_of(s.args[0]);
                        emit(std::move(m));
                        def_g(d);
                        return;
                    }
                    case CastK::U64F64: def_g(u64_to_fp(gpr_of(s.args[0]), true)); return;
                    case CastK::U64F32: def_g(u64_to_fp(gpr_of(s.args[0]), false)); return;
                    case CastK::F32U64:
                    case CastK::F64U64:
                    case CastK::F32U32: {
                        // !(x >= 1) (NaN, negative, < 1) -> 0 ; x >= 2^64 / 2^32 -> all ones ; x >= 2^63 (f64) -> trunc(x - 2^63) + 2^63
                        const bool dbl = k != CastK::F32U32;
                        int x = vec_of(s.args[0]);
                        if (k == CastK::F32U64) {
                            const int xd = new_vreg(true);
                            MInst cv{.op = MOp::VCvtF, .def = xd, .sub = 0};
                            cv.u[0] = x;
                            emit(std::move(cv));
                            x = xd;
                        }
                        const int one = vmov_from_gpr(mov_imm(dbl ? int64_t(0x3FF0000000000000ll) : int64_t(0x3F800000)), dbl);
                        const int top = vmov_from_gpr(mov_imm(dbl ? int64_t(0x43F0000000000000ll) : int64_t(0x4F800000)), dbl);
                        const int ones = mov_imm(dbl ? -1 : int64_t(0xFFFFFFFFll));
                        const int zero = mov_imm(0);
                        const int t = new_vreg(false);
                        {
                            MInst m{.op = MOp::VCvtT, .def = t, .sub = uint8_t(dbl ? 1 : 0), .l = true};
                            m.u[0] = x;
                            emit(std::move(m));
                        }
                        auto ucom = [&](int a, int b) {
                            MInst m{.op = MOp::Ucomis, .dbl = dbl};
                            m.u[0] = a;
                            m.u[1] = b;
                            emit(std::move(m));
                        };
                        auto cmov = [&](Cond cc, int src) {
                            MInst m{.op = MOp::Cmov, .def = t, .rmw = true, .sub = uint8_t(cc)};
                            m.u[0] = src;
                            emit(std::move(m));
                        };
                        if (dbl) {
                            // x + (-2^63) is exact for x in [2^63, 2^64); trunc of it is in [0, 2^63), so + 2^63 sets bit 63 only
                            const int c63 = vmov_from_gpr(mov_imm(int64_t(0x43E0000000000000ll)), true);
                            const int m63 = vmov_from_gpr(mov_imm(int64_t(0xC3E0000000000000ull)), true);
                            const int y = new_vreg(true);
                            MInst sb{.op = MOp::VBinSS, .def = y, .sub = 0x58, .l = false, .dbl = true};
                            sb.u[0] = x;
                            sb.u[1] = m63;
                            emit(std::move(sb));
                            const int t2 = new_vreg(false);
                            MInst cv{.op = MOp::VCvtT, .def = t2, .sub = 1, .l = true};
                            cv.u[0] = y;
                            emit(std::move(cv));
                            alu_r(0, t2, mov_imm(INT64_MIN));
                            ucom(x, c63);
                            cmov(Cond::AE, t2);
                        }
                        ucom(x, top);
                        cmov(Cond::AE, ones);
                        ucom(x, one);
                        cmov(Cond::B, zero);
                        def_g(t);
                        return;
                    }
                    case CastK::V8I32F32:
                    case CastK::V8F32I32: {
                        if (k == CastK::V8F32I32 && s.args[0].k == Operand::K::Val) {
                            if (const auto it = movmsk_src_.find(s.args[0].id); it != movmsk_src_.end()) {
                                movmsk_src_[s.dst] = it->second;
                            }
                        }
                        MInst m{.op = k == CastK::V8I32F32 ? MOp::VCvtDQ2PS : MOp::VCvtTPS2DQ, .def = new_vreg(true)};
                        m.u[0] = vec_of(s.args[0]);
                        const int d = m.def;
                        emit(std::move(m));
                        def_g(d);
                        return;
                    }
                    case CastK::V8F32LoV4F64:
                    case CastK::V8F32HiV4F64: {
                        int src = vec_of(s.args[0]);
                        if (k == CastK::V8F32HiV4F64) {
                            const int hi = new_vreg(true);
                            MInst ex{.op = MOp::VExtract, .def = hi};
                            ex.u[0] = src;
                            emit(std::move(ex));
                            src = hi;
                        }
                        const int d = new_vreg(true);
                        MInst m{.op = MOp::VCvtPS2PD, .def = d};
                        m.u[0] = src;
                        emit(std::move(m));
                        def_g(d);
                        return;
                    }
                    case CastK::V4F64V8F32: {
                        const int d = new_vreg(true);
                        MInst m{.op = MOp::VCvtPD2PS, .def = d};
                        m.u[0] = vec_of(s.args[0]);
                        emit(std::move(m));
                        def_g(d);
                        return;
                    }
                    // ---- v0.1.1: branchless bit-exact IEEE-754 bf16 & f16 conversions (no F16C required) ----
                    case CastK::BF16F32: {
                        const int x = mov_from(gpr_of(s.args[0]));
                        ext(x, ExtK::ZX16);
                        emit(MInst{.op = MOp::ShiftI, .def = x, .rmw = true, .imm = 16, .sub = 4});  // shl x, 16
                        def_g(vmov_from_gpr(x, false));
                        return;
                    }
                    case CastK::F32BF16: {
                        const int u = new_vreg(false);
                        {
                            MInst m{.op = MOp::VMovToGp, .def = u, .sub = 4};
                            m.u[0] = vec_of(s.args[0]);
                            emit(std::move(m));
                        }
                        const int qnan = mov_from(u);
                        shr(qnan, 16);
                        alu_i(1, qnan, 0x0040);  // quiet NaN: (u >> 16) | 0x0040
                        const int lsb = mov_from(u);
                        shr(lsb, 16);
                        alu_i(4, lsb, 1);
                        const int res = mov_from(u);
                        alu_i(0, res, 0x7FFF);
                        alu_r(0, res, lsb);
                        shr(res, 16);
                        const int ax = mov_from(u);
                        alu_r(4, ax, mov_imm(0x7FFFFFFF));
                        cmp(ax, mov_imm(0x7F800000));
                        {
                            MInst cm{.op = MOp::Cmov, .def = res, .rmw = true, .sub = uint8_t(Cond::A)};
                            cm.u[0] = qnan;
                            emit(std::move(cm));
                        }
                        ext(res, ExtK::ZX16);
                        def_g(res);
                        return;
                    }
                    case CastK::F16F32: {
                        const int h = mov_from(gpr_of(s.args[0]));
                        ext(h, ExtK::ZX16);
                        const int sign = mov_from(h);
                        alu_i(4, sign, 0x8000);
                        emit(MInst{.op = MOp::ShiftI, .def = sign, .rmw = true, .imm = 16, .sub = 4});
                        const int exp = mov_from(h);
                        shr(exp, 10);
                        alu_i(4, exp, 0x1F);
                        const int mant = mov_from(h);
                        alu_i(4, mant, 0x03FF);
                        const int msh = mov_from(mant);
                        emit(MInst{.op = MOp::ShiftI, .def = msh, .rmw = true, .imm = 13, .sub = 4});
                        // normal: ((exp + 112) << 23) | (mant << 13)
                        const int res = mov_from(exp);
                        alu_i(0, res, 112);
                        emit(MInst{.op = MOp::ShiftI, .def = res, .rmw = true, .imm = 23, .sub = 4});
                        alu_r(1, res, msh);
                        // exp == 31: Inf (mant == 0) or quiet NaN (0x7FC00000 | (mant << 13))
                        const int qn = mov_from(msh);
                        alu_r(1, qn, mov_imm(0x7FC00000));
                        const int inf = mov_imm(0x7F800000);
                        test(mant);
                        {
                            MInst cm{.op = MOp::Cmov, .def = qn, .rmw = true, .sub = uint8_t(Cond::Z)};
                            cm.u[0] = inf;
                            emit(std::move(cm));
                        }
                        cmp(exp, mov_imm(31));
                        {
                            MInst cm{.op = MOp::Cmov, .def = res, .rmw = true, .sub = uint8_t(Cond::Z)};
                            cm.u[0] = qn;
                            emit(std::move(cm));
                        }
                        // exp == 0: exact float(mant) * 2^-24 (handles both +/-0 and all 1023 subnormals)
                        const int fm = new_vreg(true);
                        {
                            MInst cv{.op = MOp::VCvtSI, .def = fm, .sub = 0, .l = true};
                            cv.u[0] = mant;
                            emit(std::move(cv));
                        }
                        const int fsub = new_vreg(true);
                        {
                            MInst mul{.op = MOp::VBinSS, .def = fsub, .sub = 0x59, .dbl = false};
                            mul.u[0] = fm;
                            mul.u[1] = vmov_from_gpr(mov_imm(0x33800000), false);
                            emit(std::move(mul));
                        }
                        const int sub_u = new_vreg(false);
                        {
                            MInst mv{.op = MOp::VMovToGp, .def = sub_u, .sub = 4};
                            mv.u[0] = fsub;
                            emit(std::move(mv));
                        }
                        test(exp);
                        {
                            MInst cm{.op = MOp::Cmov, .def = res, .rmw = true, .sub = uint8_t(Cond::Z)};
                            cm.u[0] = sub_u;
                            emit(std::move(cm));
                        }
                        alu_r(1, res, sign);
                        def_g(vmov_from_gpr(res, false));
                        return;
                    }
                    case CastK::F32F16: {
                        const int u = new_vreg(false);
                        {
                            MInst m{.op = MOp::VMovToGp, .def = u, .sub = 4};
                            m.u[0] = vec_of(s.args[0]);
                            emit(std::move(m));
                        }
                        const int sign = mov_from(u);
                        shr(sign, 16);
                        alu_i(4, sign, 0x8000);
                        const int ax = mov_from(u);
                        alu_r(4, ax, mov_imm(0x7FFFFFFF));
                        // normal RNE: t = ax - 0x38000000; body = (t + 0xFFF + ((t >> 13) & 1)) >> 13
                        const int t = mov_from(ax);
                        alu_r(5, t, mov_imm(0x38000000));
                        const int lsb = mov_from(t);
                        shr(lsb, 13);
                        alu_i(4, lsb, 1);
                        const int body = mov_from(t);
                        alu_i(0, body, 0x0FFF);
                        alu_r(0, body, lsb);
                        shr(body, 13);
                        // subnormal / underflow RNE (ax < 0x38800000): bitcast(|x| + 0.5f) - 0x3F000000
                        const int fsum = new_vreg(true);
                        {
                            MInst add{.op = MOp::VBinSS, .def = fsum, .sub = 0x58, .dbl = false};
                            add.u[0] = vmov_from_gpr(ax, false);
                            add.u[1] = vmov_from_gpr(mov_imm(0x3F000000), false);
                            emit(std::move(add));
                        }
                        const int sub_b = new_vreg(false);
                        {
                            MInst mv{.op = MOp::VMovToGp, .def = sub_b, .sub = 4};
                            mv.u[0] = fsum;
                            emit(std::move(mv));
                        }
                        alu_r(5, sub_b, mov_imm(0x3F000000));
                        cmp(ax, mov_imm(0x38800000));
                        {
                            MInst cm{.op = MOp::Cmov, .def = body, .rmw = true, .sub = uint8_t(Cond::B)};
                            cm.u[0] = sub_b;
                            emit(std::move(cm));
                        }
                        // overflow / Inf (ax >= 0x47800000) -> 0x7C00
                        const int inf_b = mov_imm(0x7C00);
                        cmp(ax, mov_imm(0x47800000));
                        {
                            MInst cm{.op = MOp::Cmov, .def = body, .rmw = true, .sub = uint8_t(Cond::AE)};
                            cm.u[0] = inf_b;
                            emit(std::move(cm));
                        }
                        // NaN (ax > 0x7F800000) -> 0x7E00 | ((ax >> 13) & 0x01FF)
                        const int nan_b = mov_from(ax);
                        shr(nan_b, 13);
                        alu_i(4, nan_b, 0x01FF);
                        alu_i(1, nan_b, 0x7E00);
                        cmp(ax, mov_imm(0x7F800000));
                        {
                            MInst cm{.op = MOp::Cmov, .def = body, .rmw = true, .sub = uint8_t(Cond::A)};
                            cm.u[0] = nan_b;
                            emit(std::move(cm));
                        }
                        alu_r(1, body, sign);
                        ext(body, ExtK::ZX16);
                        def_g(body);
                        return;
                    }
                }
                return;
            }
            case Op::Yield: {
                std::vector<int>* ys = yield_sink_;
                if (!ys) {
                    if (!c) fail("internal: yield outside a loop");
                    ys = &c->yields;
                }
                ys->clear();
                for (const Operand& o : s.args) {
                    const bool vec = (o.k == Operand::K::Val && vec_class(P.values[size_t(o.id)].ty)) ||
                                     (o.k == Operand::K::Param && P.params[size_t(o.id)].k == WParam::K::Fp);
                    ys->push_back(vec ? vec_of(o) : gpr_of(o));
                }
                return;
            }
            case Op::Return: {
                const bool f = is_fscalar(P.ret_ty);
                ret_vreg_ = new_vreg(f);
                vregs[size_t(ret_vreg_)].fixed = P.abi.out_reg;
                vregs[size_t(ret_vreg_)].narrow = f;
                copy_into(ret_vreg_, f ? vec_of(s.args[0]) : gpr_of(s.args[0]));
                return;
            }
            case Op::ReturnVoid: return;
            case Op::LocalBuf: {  // deterministic zero initialization: vxorps + one vmovups per 32 bytes (no rep stos)
                local_pow2_.erase(s.region);
                local_movmsk_.erase(s.region);
                const WParam& wp = P.params[size_t(s.region)];
                const int z = new_vreg(true);
                emit(MInst{.op = MOp::VZero, .def = z});
                for (uint32_t off = 0; off < wp.local_size; off += 32) {
                    MInst m{.op = MOp::LocalStore, .imm = int64_t(wp.local_off + off)};
                    m.u[0] = z;
                    emit(std::move(m));
                }
                return;
            }
            case Op::For: return;
            case Op::If:
            case Op::Switch:
            case Op::While: return;  // dispatched above
            case Op::Call: {
                // Internal convention: k-th GPR-class argument in rcx, rdx, r8, r9; k-th f32 / f64 in xmm0..xmm3.
                // All argument values are computed first, then copied into their fixed registers right before
                // the call (each fixed register lives only up to the call).
                static constexpr const int* kArgG = kFnArgGpr;
                const FnSig& f = P.fns[size_t(s.callee - 1)];
                std::vector<std::pair<int, int>> moves;  // (src vreg, fixed register)
                int ng = 0, nf = 0;
                for (size_t i = 0; i < s.args.size(); ++i) {
                    const Operand& o = s.args[i];
                    if (s.arg_region[i]) moves.emplace_back(region_arg(o), -1 - kArgG[ng++]);
                    else if (is_fscalar(f.params[i].ty)) moves.emplace_back(vec_of(o), nf++);
                    else moves.emplace_back(gpr_of(o), -1 - kArgG[ng++]);
                }
                // Phase 2.4: a @module whose helpers use cap.* operations hands &KernelCtx down in r10.
                if (P.hidden_ctx) {
                    if (cap_ctx_ < 0) fail("internal: hidden KernelCtx argument without a KernelCtx");
                    moves.emplace_back(cap_ctx_, -1 - int(x64::R10));
                }
                MInst m{.op = MOp::Call, .imm = s.callee};
                for (const auto& [src, reg] : moves) {
                    const bool vec = reg >= 0;
                    const int fv = new_vreg(vec);
                    vregs[size_t(fv)].fixed = vec ? reg : -1 - reg;
                    vregs[size_t(fv)].narrow = vec;
                    copy_into(fv, src);
                    m.ex.push_back(fv);
                }
                int res = -1;
                if (!f.void_ret) {
                    res = new_vreg(is_fscalar(f.ret_ty));
                    vregs[size_t(res)].fixed = 0;  // rax / xmm0
                    vregs[size_t(res)].narrow = is_fscalar(f.ret_ty);
                    m.def = res;
                }
                emit(std::move(m));
                if (s.dst >= 0) def_g(mov_from(res));
                return;
            }
            case Op::CallTable: {
                // v0.1.1: zero-indirect-branch direct-call cascade (preserves no_indirect_branch & wx_cfi in JOT-CERT/6)
                static constexpr const int* kArgG = kFnArgGpr;
                const FnSig& f = P.fns[size_t(s.callee - 1)];
                const int idx_v = gpr_of(s.args[0]);
                std::vector<std::pair<int, int>> arg_moves;
                int ng = 0, nf = 0;
                for (size_t i = 0; i < f.params.size(); ++i) {
                    const Operand& o = s.args[i + 1];
                    if (s.arg_region[i]) arg_moves.emplace_back(region_arg(o), -1 - kArgG[ng++]);
                    else if (is_fscalar(f.params[i].ty)) arg_moves.emplace_back(vec_of(o), nf++);
                    else arg_moves.emplace_back(gpr_of(o), -1 - kArgG[ng++]);
                }
                if (P.hidden_ctx) {
                    if (cap_ctx_ < 0) fail("internal: hidden KernelCtx argument without a KernelCtx");
                    arg_moves.emplace_back(cap_ctx_, -1 - int(x64::R10));
                }
                int res_v = -1;
                if (!f.void_ret) {
                    res_v = new_vreg(is_fscalar(f.ret_ty));
                    if (is_fscalar(f.ret_ty)) vregs[size_t(res_v)].narrow = true;
                }
                const int end_lbl = new_label();
                const size_t K = s.call_targets.size();
                for (size_t k = 0; k < K; ++k) {
                    int next_lbl = -1;
                    if (k + 1 < K) {
                        next_lbl = new_label();
                        cmp(idx_v, mov_imm(int64_t(k)));
                        jcc(Cond::NZ, next_lbl);
                    }
                    MInst m{.op = MOp::Call, .imm = s.call_targets[k]};
                    for (const auto& [src, reg] : arg_moves) {
                        const bool vec = reg >= 0;
                        const int fv = new_vreg(vec);
                        vregs[size_t(fv)].fixed = vec ? reg : -1 - reg;
                        vregs[size_t(fv)].narrow = vec;
                        copy_into(fv, src);
                        m.ex.push_back(fv);
                    }
                    int cres = -1;
                    if (!f.void_ret) {
                        cres = new_vreg(is_fscalar(f.ret_ty));
                        vregs[size_t(cres)].fixed = 0;
                        vregs[size_t(cres)].narrow = is_fscalar(f.ret_ty);
                        m.def = cres;
                    }
                    emit(std::move(m));
                    if (!f.void_ret) copy_into(res_v, cres);
                    if (k + 1 < K) {
                        jmp(end_lbl);
                        label(next_lbl);
                    }
                }
                label(end_lbl);
                if (s.dst >= 0) def_g(res_v);
                return;
            }
            case Op::RegionSlice: {
                // v0.1.1: zero-copy sub-region view base = base(parent) + off * sizeof(T)
                const WParam& wp = P.params[size_t(s.region)];
                const int base = region_base(wp.slice_parent);
                const Operand& off = s.args[0];
                int d = -1;
                if (off.k == Operand::K::Imm) {
                    const int64_t boff = off.imm * int64_t(wp.es);
                    if (boff == 0) {
                        d = mov_from(base);
                    } else if (boff >= INT32_MIN && boff <= INT32_MAX) {
                        d = new_vreg(false);
                        MInst l{.op = MOp::Lea, .def = d};
                        l.has_mem = true;
                        l.m = MMem{base, -1, 1, int32_t(boff)};
                        emit(std::move(l));
                    } else {
                        d = mov_from(base);
                        alu_r(0, d, mov_imm(boff));
                    }
                } else {
                    d = new_vreg(false);
                    MInst l{.op = MOp::Lea, .def = d};
                    l.has_mem = true;
                    l.m = scaled(base, gpr_of(off), int64_t(wp.es), 0);
                    emit(std::move(l));
                }
                param_vreg_[size_t(s.region)] = d;
                return;
            }
            case Op::CapCall: {
                // [ctx + 80 + 8*i] <- argument i (region base pointer / u64) ; rdx = &KernelCtx ;
                // mov ecx, <CapOpId> ; call __jot_cap_gate ; result in rax. The call clobbers every Win64 volatile
                // register (allocator: exactly like call.direct), so live values survive in callee-saved
                // registers or [rsp + disp] scratch slots.
                if (cap_ctx_ < 0) fail(std::format("{}: capability operations need the KernelCtx (abi.reg_graph in(ctx=>r9))", s.text));
                for (size_t i = 0; i < s.args.size(); ++i) {
                    const int v = s.arg_region[i] ? region_arg(s.args[i]) : gpr_of(s.args[i]);
                    MInst st{.op = MOp::StoreQ};
                    st.u[0] = v;
                    st.has_mem = true;
                    st.m = MMem{cap_ctx_, -1, 1, abi::cap_arg_offset(i)};  // Phase 4.4: cap_args[4..5] at ctx + 360 / 368
                    emit(std::move(st));
                }
                const int rdx = new_vreg(false);
                vregs[size_t(rdx)].fixed = x64::RDX;
                copy_into(rdx, cap_ctx_);
                const int res = new_vreg(false);
                vregs[size_t(res)].fixed = x64::RAX;
                MInst m{.op = MOp::CapCall, .def = res, .imm = int64_t(s.uimm)};
                m.ex.push_back(rdx);
                emit(std::move(m));
                if (s.dst >= 0) def_g(mov_from(res));
                return;
            }
            case Op::ConstLoad: {
                if (cap_ctx_ < 0) fail(std::format("{}: const.load needs the KernelCtx (abi.reg_graph in(ctx=>r9))", s.text));
                const int d = new_vreg(false);
                MInst m{.op = MOp::ConstLoad, .def = d, .imm = int64_t(s.uimm), .sub = uint8_t(int_bits(s.scalar_ty) / 8)};
                m.u[0] = gpr_of(s.args[0]);
                m.u[1] = cap_ctx_;
                m.m.disp = int32_t(s.field_off);
                emit(std::move(m));
                def_g(d);
                return;
            }
            case Op::WatchdogPoll: {
                // p = [ctx + 64] (KernelCtx::watchdog_flag, immutable for the call) ; v = [p] ; test v, v ;
                // setne d8 ; movzx d, d8 -- a canonical 0 / 1 bool, re-read on every poll.
                if (cap_ctx_ < 0) fail(std::format("{}: cap.watchdog_poll() needs the KernelCtx (abi.reg_graph in(ctx=>r9))", s.text));
                const int p = new_vreg(false);
                MInst lp{.op = MOp::LoadQ, .def = p};
                lp.has_mem = true;
                lp.m = MMem{cap_ctx_, -1, 1, abi::kCtxWatchdogFlagOffset};
                emit(std::move(lp));
                if (cap_ctx_ == ctx) set_remat(p, Remat::CtxQword, abi::kCtxWatchdogFlagOffset);
                const int v = new_vreg(false);
                MInst lv{.op = MOp::LoadQ, .def = v};
                lv.has_mem = true;
                lv.m = MMem{p, -1, 1, 0};
                emit(std::move(lv));
                const int d = new_vreg(false);
                test(v);
                setcc(Cond::NZ, d);
                ext(d, ExtK::ZX8);
                def_g(d);
                return;
            }
            case Op::DivChk: {
                // r = fallback ; rax = a ; d = b (never rax / rdx) ; guarded div / idiv (jz / je -> skip) ; r = rax | rdx ; skip:
                const DivK k = DivK(s.kind);
                const bool sg = k == DivK::SDiv || k == DivK::SRem, rem = k == DivK::URem || k == DivK::SRem;
                const bool w64 = int_bits(dty) == 64;
                const uint16_t kRaxRdx = uint16_t((1u << x64::RAX) | (1u << x64::RDX));
                const int r = gpr_copy(s.args[2]);
                const int dv = new_vreg(false);
                vregs[size_t(dv)].fixed = x64::RAX;
                copy_into(dv, gpr_of(s.args[0]));
                const int d = gpr_copy(s.args[1]);
                vregs[size_t(d)].forbid = kRaxRdx;
                const int q = new_vreg(false), rr = new_vreg(false);
                vregs[size_t(q)].fixed = x64::RAX;
                vregs[size_t(rr)].fixed = x64::RDX;
                const int skip = new_label();
                MInst m{.op = MOp::DivGuard, .def = rem ? rr : q, .sub = uint8_t(sg ? 1 : 0), .l = w64};
                m.label = skip;
                m.u[0] = dv;
                m.u[1] = d;
                m.defs_extra.push_back(rem ? q : rr);
                if (sg) {
                    const int t = new_vreg(false);
                    vregs[size_t(t)].forbid = kRaxRdx;
                    m.defs_extra.push_back(t);
                }
                emit(std::move(m));
                // The quotient / remainder leaves rax / rdx through a register copy (`mov t, rax|rdx` right after the
                // div: the hybrid's checked-division binding), never through a spill store of the result r.
                const int out = new_vreg(false);
                vregs[size_t(out)].forbid = kRaxRdx;
                vregs[size_t(out)].no_spill = true;
                copy_into(out, rem ? rr : q);
                copy_into(r, out);
                label(skip);
                if (sg && !w64) normalize(r, dty);  // idiv r32 leaves eax / edx zero-extended: re-sign-extend
                def_g(r);
                return;
            }
        }
    }

    // ---- Phase 2.2 structured control flow ------------------------------------------------------
    // One arm of a wave.if / wave.switch: its wave.yield values are copied into the shared result
    // registers `res` (each arm defines every result, so the values reconverge at the join).
    void lower_arm(const std::vector<int>& body, Copy* c, const std::vector<int>& res) {
        std::vector<int>* saved_sink = yield_sink_;
        const auto saved_cont = cont_;  // cursor continuations established inside an arm are arm-local
        const auto saved_bcast = bcast_;
        std::vector<int> ys;
        yield_sink_ = &ys;
        lower_block(body, c);
        yield_sink_ = saved_sink;
        cont_ = saved_cont;
        bcast_ = saved_bcast;
        if (ys.size() != res.size()) fail("internal: arm yield arity");
        for (size_t j = 0; j < res.size(); ++j) copy_into(res[j], ys[j]);
    }

    std::vector<int> result_regs(const SStmt& s) {
        std::vector<int> res;
        for (int v : s.results) {
            const Ty t = P.values[size_t(v)].ty;
            const int r = new_vreg(vec_class(t));
            vregs[size_t(r)].narrow = is_fscalar(t);
            res.push_back(r);
        }
        return res;
    }

    //   wave.if      cmp a, b ; j!cc else (or test c, c ; jz else) ; <then> ; jmp join ; else: <else> ; join:
    //   wave.switch  cmp t, lit_k ; je case_k ... ; <default> ; jmp join ; case_k: <arm> ; jmp join ... join:
    void lower_branch(int id, Copy* c) {
        const SStmt& s = P.stmts[size_t(id)];
        if (cond_if_[size_t(id)]) {
            lower_cond_if(id, c);
            return;
        }
        if (s.op == Op::If && lower_selected(id, c)) return;
        cur_prov_ = add_prov(s.text, s.obligation);
        const std::vector<int> res = result_regs(s);
        const int ljoin = new_label();
        if (s.op == Op::If) {
            const int lelse = s.has_else ? new_label() : ljoin;
            branch(s.args[0], false, lelse, c);
            lower_arm(s.body, c, res);
            if (s.has_else) {
                cur_prov_ = add_prov(s.text + "   [wave.else]", s.obligation);
                jmp(ljoin);
                label(lelse);
                lower_arm(s.body2, c, res);
            }
        } else {
            const int t = gpr_of(s.args[0]);
            std::vector<int> lcase;
            for (const auto& [lit, body] : s.cases) {
                (void)body;
                lcase.push_back(new_label());
                int64_t k = lit;
                if (k >= INT32_MIN && k <= INT32_MAX) {
                    MInst cm{.op = MOp::AluI, .imm = k, .sub = 7, .literal_cmp = s.cases.size() == 1};
                    cm.u[0] = t;
                    emit(std::move(cm));
                } else {
                    cmp(t, mov_imm(k));
                }
                jcc(Cond::Z, lcase.back());
            }
            if (s.has_else) {
                cur_prov_ = add_prov(s.text + "   [wave.default]", s.obligation);
                lower_arm(s.body2, c, res);
            }
            for (size_t k = 0; k < s.cases.size(); ++k) {
                jmp(ljoin);
                cur_prov_ = add_prov(std::format("{}   [wave.case {}]", s.text, int64_t(s.cases[k].first)), s.obligation);
                label(lcase[k]);
                lower_arm(s.cases[k].second, c, res);
            }
        }
        label(ljoin);
        for (size_t j = 0; j < res.size(); ++j) val_vreg_[size_t(s.results[j])] = res[j];
    }

    // `%k = wave.if (%c1) { .. yield(%c2) } wave.else { yield(false) }` feeding wave.cond: !%c1 -> exit ; <arm> ; !%c2 -> exit
    void lower_cond_if(int id, Copy* c) {
        const SStmt& s = P.stmts[size_t(id)];
        cur_prov_ = add_prov(s.text + "   [short-circuit wave.cond]", s.obligation);
        const bool then_false = false_arm(s.body);
        branch(s.args[0], then_false, while_exit_, c);
        std::vector<int> arm = then_false ? s.body2 : s.body;
        const SStmt& y = P.stmts[size_t(arm.back())];
        arm.pop_back();
        lower_block(arm, c);
        cur_prov_ = add_prov(y.text + "   [wave.cond: exit when false]", y.obligation);
        cond_exit(y.args[0], arm, c);
    }
    void cond_exit(const Operand& cond, const std::vector<int>& block, Copy* c) {
        if (!block.empty() && cond_if_[size_t(block.back())] && cond.is_val(P.stmts[size_t(block.back())].results[0])) return;
        branch(cond, false, while_exit_, c);
    }

    // ---- Opt-B: if-conversion ------------------------------------------------------------------
    // A value-producing wave.if inside a loop whose arms are at most three flag-free integer operations in total has no
    // side effect to skip: both arms are evaluated and cmovcc picks the results (no mispredicted branch).
    //   <non-lea arm operations> ; cmp ; { [lea src] ; mov d, base ; cmovcc d, src }*
    bool lower_selected(int id, Copy* c) {
        const SStmt& s = P.stmts[size_t(id)];
        if (thrifty_ || cur_loop_ < 0 || !s.has_else || s.results.empty() || s.body.empty() || s.body2.empty()) return false;
        int ops = 0;
        auto cheap = [&](const std::vector<int>& arm) {
            for (size_t i = 0; i + 1 < arm.size(); ++i) {
                const SStmt& a = P.stmts[size_t(arm[i])];
                switch (a.op) {
                    case Op::ConstInt: case Op::ConstU64: break;
                    case Op::IAdd: case Op::ISub: case Op::BitAnd: case Op::BitOr: case Op::BitXor:
                        if (lazy(a.dst)) return false;
                        ++ops;
                        break;
                    default: return false;
                }
            }
            return P.stmts[size_t(arm.back())].op == Op::Yield;
        };
        if (!cheap(s.body) || !cheap(s.body2) || ops > 3) return false;
        for (int r : s.results) {
            if (!is_gpr_ty(P.values[size_t(r)].ty)) return false;
        }
        const SStmt* cond = lazy_def(s.args[0]);
        if (cond && cond->op != Op::Cmp && s.results.size() > 1) return false;  // a compound test would be re-evaluated
        const SStmt& ty = P.stmts[size_t(s.body.back())];
        const SStmt& ey = P.stmts[size_t(s.body2.back())];
        // an iter value kept by one arm is the base: its register is simply left alone
        auto is_iter = [&](const Operand& o) { return o.k == Operand::K::Val && P.values[size_t(o.id)].def < 0; };
        struct Sel {
            Operand base, src;
            bool when = true;
            int sunk = -1;  // a lea-able single-use operation evaluated right before its cmov
            size_t j = 0;
        };
        std::vector<Sel> sel;
        for (size_t j = 0; j < s.results.size(); ++j) {
            Sel e{ey.args[j], ty.args[j], true, -1, j};
            if (is_iter(ty.args[j]) && !is_iter(ey.args[j])) e = Sel{ty.args[j], ey.args[j], false, -1, j};
            const SStmt* d = def_of(e.src);
            int64_t k = 0;
            if (d && (d->op == Op::IAdd || (d->op == Op::ISub && imm32(d->args[1], &k) && k != INT32_MIN)) &&
                P.values[size_t(d->dst)].uses == 1) {
                const int sid = P.values[size_t(d->dst)].def;
                const int in = home_[size_t(sid)].stmt;
                if (in == id) e.sunk = sid;
            }
            sel.push_back(e);
        }
        std::stable_sort(sel.begin(), sel.end(), [](const Sel& a, const Sel& b) { return (a.sunk < 0) > (b.sunk < 0); });
        for (const std::vector<int>* arm : {&s.body, &s.body2}) {
            for (size_t i = 0; i + 1 < arm->size(); ++i) {
                const int sid = (*arm)[i];
                if (std::none_of(sel.begin(), sel.end(), [&](const Sel& e) { return e.sunk == sid; })) lower_stmt(sid, c);
            }
        }
        std::vector<int> src(sel.size(), -1);
        for (size_t q = 0; q < sel.size(); ++q) {
            if (sel[q].sunk < 0) src[q] = gpr_of(sel[q].src);
        }
        cur_prov_ = add_prov(s.text + "   [if-converted]", s.obligation);
        const std::vector<int> res = result_regs(s);
        Cond cc = Cond::NZ;
        const bool compound = cond && cond->op != Op::Cmp;
        if (cond && !compound) cc = emit_lazy_cmp(*cond, c);
        else if (!compound) test(gpr_of(s.args[0]));
        for (size_t q = 0; q < sel.size(); ++q) {
            const Sel& e = sel[q];
            if (e.sunk >= 0) {
                lower_stmt(e.sunk, c);
                src[q] = gpr_of(e.src);
                cur_prov_ = add_prov(s.text + "   [if-converted]", s.obligation);
            }
            const int d = res[e.j];
            copy_into(d, gpr_of(e.base));
            if (compound) {
                select_into(d, s.args[0], src[q], e.when, c);
            } else {
                MInst m{.op = MOp::Cmov, .def = d, .rmw = true, .sub = uint8_t(e.when ? cc : negate(cc))};
                m.u[0] = src[q];
                emit(std::move(m));
            }
        }
        for (size_t j = 0; j < res.size(); ++j) val_vreg_[size_t(s.results[j])] = res[j];
        return true;
    }

    //   rem = max_steps ; [test rem ; jz exit] ; head: <header> ; !b -> exit ; <body> ;
    //   iters := yields (parallel copy) ; dec rem ; jnz head ; exit:
    // Every completed iteration consumes one unit of the hardware step budget: header and body run at most
    // max_steps times, and the loop exits with the current iter values when %b is false or the budget is 0.
    void lower_while(int id, Copy* c) {
        const SStmt& W = P.stmts[size_t(id)];
        cur_prov_ = add_prov(W.text + "   [preheader: iter values, step budget]", W.obligation);
        const auto saved_bcast = bcast_;
        hoist_bcasts(W.body);
        hoist_bcasts(W.body2);
        const size_t nit = W.iters.size();
        std::vector<int> it(nit);
        for (size_t j = 0; j < nit; ++j) it[j] = init_value(W.inits[j], P.values[size_t(W.iters[j])].ty);
        const int rem = new_vreg(false);
        vregs[size_t(rem)].counter = true;
        const int lexit = new_label(), lhead = new_label();
        if (W.steps_kind == 0) {
            emit(MInst{.op = MOp::MovImm, .def = rem, .imm = int64_t(W.steps_const)});
        } else {
            const int pv = param_vreg_[size_t(W.steps_param)];
            if (pv < 0) fail("internal: max_steps parameter not materialized");
            if (W.steps_kind == 1) {
                copy_into(rem, pv);
            } else {
                // saturating param + c / param * c (an overflowing budget clamps to 2^64 - 1)
                const int sat = new_vreg(false);
                emit(MInst{.op = MOp::MovImm, .def = sat, .imm = -1});
                const bool wide = W.steps_const > uint64_t(INT32_MAX);  // beyond an imm32: the constant in a register first
                if (wide) {
                    emit(MInst{.op = MOp::MovImm, .def = rem, .imm = int64_t(W.steps_const)});
                    MInst m{.op = W.steps_kind == 2 ? MOp::Alu : MOp::Imul, .def = rem, .rmw = true, .sub = 0};
                    m.u[0] = pv;
                    emit(std::move(m));
                } else if (W.steps_kind == 2) {
                    copy_into(rem, pv);
                    alu_i(0, rem, int64_t(W.steps_const));
                } else {
                    MInst m{.op = MOp::ImulI, .def = rem, .imm = int64_t(W.steps_const)};
                    m.u[0] = pv;
                    emit(std::move(m));
                }
                MInst cm{.op = MOp::Cmov, .def = rem, .rmw = true, .sub = uint8_t(W.steps_kind == 2 ? Cond::B : Cond::O)};
                cm.u[0] = sat;
                emit(std::move(cm));
            }
            test(rem);
            jcc(Cond::Z, lexit);
        }
        const int loop = new_loop(false, W.text);
        const int saved_loop = cur_loop_;
        cur_loop_ = loop;
        emit(MInst{.op = MOp::LoopMark, .imm = loop});
        const int tag = int(loop_names.size());
        loop_names.push_back(std::format("{} [step budget]", W.text.substr(0, W.text.find(" -> "))));
        label(lhead, true, tag);
        for (size_t j = 0; j < nit; ++j) val_vreg_[size_t(W.iters[j])] = it[j];
        std::vector<int>* saved_sink = yield_sink_;
        const auto saved_cont = cont_;
        std::vector<int> ys;
        yield_sink_ = &ys;
        const int saved_exit = std::exchange(while_exit_, lexit);
        lower_block(W.body, c);
        while_exit_ = lexit;
        cur_prov_ = add_prov(W.text + "   [wave.cond: exit when false]", W.obligation);
        cond_exit(W.cond, W.body, c);
        while_exit_ = saved_exit;
        lower_block(W.body2, c);
        yield_sink_ = saved_sink;
        cont_ = saved_cont;
        cur_prov_ = add_prov(W.text + "   [latch: parallel copy of wave.yield, dec budget; jnz]", W.obligation);
        if (nit) {
            if (ys.size() != nit) fail("internal: wave.while yield arity");
            parallel_copy(it, ys);
        }
        emit(MInst{.op = MOp::Dec, .def = rem, .rmw = true});
        jcc(Cond::NZ, lhead, tag);
        cur_loop_ = saved_loop;
        label(lexit);
        bcast_ = saved_bcast;
        for (size_t j = 0; j < nit; ++j) {
            val_vreg_[size_t(W.iters[j])] = -1;
            val_vreg_[size_t(W.results[j])] = it[j];
        }
    }

    int rodata_base() {
        if (rodata >= 0) return rodata;
        if (ctx < 0) fail("iota<8>() / iota<4>() need rodata=>reg or a KernelCtx");
        const int base = new_vreg(false);
        MInst lq{.op = MOp::LoadQ, .def = base};
        lq.has_mem = true;
        lq.m = MMem{ctx, -1, 1, 0};
        emit(std::move(lq));
        set_remat(base, Remat::CtxQword, 0);
        return base;
    }

    int load_iota() {
        const int y = new_vreg(true);
        const int base = rodata_base();
        MInst m{.op = MOp::VLoadDQ, .def = y};
        m.has_mem = true;
        m.m = MMem{base, -1, 1, abi::kIotaOffset};
        emit(std::move(m));
        set_remat(y, Remat::Iota, 0);
        return y;
    }

    // iota<4>: qword lanes [0, 1, 2, 3] = vpmovsxdq of rodata.lane_iota[0..3] (no rodata ABI change)
    int load_iota4() {
        const int y = new_vreg(true);
        const int base = rodata_base();
        MInst m{.op = MOp::VPMovSxDQ, .def = y};
        m.has_mem = true;
        m.m = MMem{base, -1, 1, abi::kIotaOffset};
        emit(std::move(m));
        set_remat(y, Remat::Iota4, 0);
        return y;
    }

    // ---- loops ----------------------------------------------------------------------------
    // Any loop (wave.for / wave.while) nested anywhere inside `body` (through wave.if / wave.switch arms).
    bool contains_for(const std::vector<int>& body) const {
        for (int id : body) {
            const SStmt& s = P.stmts[size_t(id)];
            if (s.op == Op::For || s.op == Op::While) return true;
            if (s.op == Op::If || s.op == Op::Switch) {
                if (contains_for(s.body) || contains_for(s.body2)) return true;
                for (const auto& cs : s.cases) {
                    if (contains_for(cs.second)) return true;
                }
            }
        }
        return false;
    }

    // (ub - lb) is a multiple of step: ub = align_down(_, K) with lb == 0 (mod step), or
    // ub = iadd(lb, align_down(_, K)), with step | K.
    bool divisible(const SStmt& L) const {
        if (L.step == 1) return true;
        auto align_k = [&](const Operand& o) -> uint64_t {
            if (o.k != Operand::K::Val) return 0;
            const WValue& v = P.values[size_t(o.id)];
            if (v.def < 0) return 0;
            const SStmt& d = P.stmts[size_t(v.def)];
            return d.op == Op::AlignDown ? d.uimm : 0;
        };
        auto same = [](const Operand& a, const Operand& b) {
            return a.k == b.k && (a.k == Operand::K::Imm ? a.imm == b.imm : a.id == b.id);
        };
        if (const uint64_t k = align_k(L.ub); k && k % L.step == 0 && L.lb.k == Operand::K::Imm && L.lb.imm % L.step == 0) return true;
        if (L.ub.k == Operand::K::Val && P.values[size_t(L.ub.id)].def >= 0) {
            const SStmt& d = P.stmts[size_t(P.values[size_t(L.ub.id)].def)];
            if (d.op == Op::IAdd) {
                for (int i = 0; i < 2; ++i) {
                    const uint64_t k = align_k(d.args[size_t(1 - i)]);
                    if (same(d.args[size_t(i)], L.lb) && k && k % L.step == 0) return true;
                }
            }
        }
        return false;
    }

    // Partial sums only pay while they stay in registers: a loop whose floating-point iter values would need more than
    // kMaxPartialSums registers (the 12 accumulators of a 6x16 tile at unroll(2)) keeps its sequential accumulators.
    static constexpr size_t kMaxPartialSums = 12;
    bool split_fits(const SStmt& L) const {
        size_t n = 0;
        for (const int v : L.iters) n += is_float(P.values[size_t(v)].ty) ? 1u : 0u;
        return n * L.unroll <= kMaxPartialSums;
    }

    // iter value j is an accumulator: yield = fadd(acc, t) | fadd(t, acc) | ffma(a, b, acc),
    // acc used exactly once (by that statement).
    bool splittable(const SStmt& L, size_t j) const {
        if (!P.reassoc || L.unroll == 1 || !split_fits(L)) return false;
        const int acc = L.iters[j];
        const Ty t = P.values[size_t(acc)].ty;
        if (!is_float(t)) return false;
        if (P.values[size_t(acc)].uses != 1) return false;
        const SStmt& y = P.stmts[size_t(L.body.back())];
        if (y.op != Op::Yield || y.args[j].k != Operand::K::Val) return false;
        const WValue& yv = P.values[size_t(y.args[j].id)];
        if (yv.def < 0) return false;
        const SStmt& d = P.stmts[size_t(yv.def)];
        if (d.op == Op::FAdd) return d.args[0].is_val(acc) || d.args[1].is_val(acc);
        if (d.op == Op::FFma) return d.args[2].is_val(acc) && !d.args[0].is_val(acc) && !d.args[1].is_val(acc);
        return false;
    }

    void iv_uses(const SStmt& L, std::set<int>& regions, int& value_uses) const {
        int addr = 0;
        auto walk = [&](auto&& self, const std::vector<int>& body) -> void {
            for (int id : body) {
                const SStmt& s = P.stmts[size_t(id)];
                const bool memop = s.op == Op::LoadScalar || s.op == Op::StoreScalar || s.op == Op::LoadVec ||
                                   s.op == Op::StoreVec || s.op == Op::LoadMasked || s.op == Op::StoreMasked || s.op == Op::EnumStore ||
                                   s.op == Op::ByteAsciiMask32 || s.op == Op::ByteEqMask32 || s.op == Op::Prefetch;
                if ((memop || s.op == Op::IDot) && s.index.base.is_val(L.iv)) {
                    regions.insert(s.region);
                    ++addr;
                }
                if (s.op == Op::IDot && s.index2.base.is_val(L.iv)) {
                    regions.insert(s.region2);
                    ++addr;
                }
                if (s.op == Op::If || s.op == Op::Switch) {  // arms of a leaf loop share its cursors
                    self(self, s.body);
                    self(self, s.body2);
                    for (const auto& cs : s.cases) self(self, cs.second);
                }
            }
        };
        walk(walk, L.body);
        value_uses = P.values[size_t(L.iv)].uses - addr;
    }

    // ---- affine cursors (Phase 3.1) -------------------------------------------------------------
    // index = coef * iv + sum(inv) + add (mod 2^64), inv: values / parameters defined outside the loop
    struct AffineIndex {
        int64_t coef = 0, add = 0;
        std::vector<std::pair<int, int>> inv;  // (operand kind, id), sorted
    };
    std::optional<AffineIndex> affine_index(const Operand& o, int iv, const std::set<int>& inside, int depth = 0) const {
        AffineIndex r;
        if (o.k == Operand::K::Imm) {
            r.add = o.imm;
            return r;
        }
        if (o.k == Operand::K::Param) {
            r.inv.emplace_back(int(o.k), o.id);
            return r;
        }
        if (o.k != Operand::K::Val || depth > 8) return std::nullopt;
        const WValue& v = P.values[size_t(o.id)];
        if (v.ty != Ty::U64) return std::nullopt;
        if (o.id == iv) {
            r.coef = 1;
            return r;
        }
        if (!inside.contains(o.id)) {
            r.inv.emplace_back(int(o.k), o.id);
            return r;
        }
        if (v.def < 0) return std::nullopt;  // an iter value
        const SStmt& d = P.stmts[size_t(v.def)];
        int64_t k = 0;
        if (d.op == Op::ConstInt || d.op == Op::ConstU64) {
            r.add = int64_t(d.uimm);
            return small(r) ? std::optional(r) : std::nullopt;
        }
        if (d.op == Op::IAdd || d.op == Op::ISub) {
            const auto a = affine_index(d.args[0], iv, inside, depth + 1), b = affine_index(d.args[1], iv, inside, depth + 1);
            if (!a || !b || (d.op == Op::ISub && (b->coef != 0 || !b->inv.empty()))) return std::nullopt;
            r.coef = a->coef + b->coef;
            r.add = d.op == Op::IAdd ? a->add + b->add : a->add - b->add;
            r.inv = a->inv;
            r.inv.insert(r.inv.end(), b->inv.begin(), b->inv.end());
            std::ranges::sort(r.inv);
        } else if (d.op == Op::IMul && (imm32(d.args[1], &k) || imm32(d.args[0], &k))) {
            const auto a = affine_index(d.args[imm32(d.args[1]) ? 0 : 1], iv, inside, depth + 1);
            if (!a || !a->inv.empty()) return std::nullopt;
            r.coef = a->coef * k;
            r.add = a->add * k;
        } else if (d.op == Op::Shl && d.args[1].k == Operand::K::Imm && d.args[1].imm < 16) {
            const auto a = affine_index(d.args[0], iv, inside, depth + 1);
            if (!a || !a->inv.empty()) return std::nullopt;
            r.coef = a->coef << d.args[1].imm;
            r.add = a->add * (int64_t(1) << d.args[1].imm);
        } else {
            return std::nullopt;
        }
        return small(r) ? std::optional(r) : std::nullopt;
    }
    static bool small(const AffineIndex& a) {
        constexpr int64_t k = int64_t(1) << 20;
        return a.coef >= 0 && a.coef <= k && a.add > -k && a.add < k && a.inv.size() <= 4;
    }

    static bool is_access(const SStmt& s) {
        return s.op == Op::LoadScalar || s.op == Op::StoreScalar || s.op == Op::LoadVec || s.op == Op::StoreVec || s.op == Op::LoadMasked ||
               s.op == Op::StoreMasked || s.op == Op::Prefetch || s.op == Op::IDot;
    }
    // (region, index) of every access of an is_access() statement
    static std::array<std::pair<int, const Index*>, 2> accesses(const SStmt& s) {
        return {{{s.region, &s.index}, {s.op == Op::IDot ? s.region2 : -1, &s.index2}}};
    }

    // Strength reduction of every access of a leaf vector loop whose index is an affine function of the iv other than
    // the iv itself (A[%row + %k], Pack[%panel + %k * 6 + r]): one pointer per (region, coefficient, invariant part),
    // advanced by coef * step * es per iteration. The index arithmetic nothing else reads is never lowered (no imul,
    // no lea inside the loop). Only units with a spill frame have the registers for it.
    struct AffineGroup {
        int region = -1;
        AffineIndex ix;
        int cursor = -1;
    };
    std::vector<AffineGroup> plan_affine(const SStmt& L, Copy& c, std::set<int>& dead, int& value_uses) const {
        std::vector<AffineGroup> groups;
        if (thrifty_ || !P.abi.spill) return groups;
        std::set<int> inside;
        std::vector<int> stmts;
        bool vec = false;
        auto walk = [&](auto&& self, const std::vector<int>& body) -> void {
            for (int id : body) {
                const SStmt& s = P.stmts[size_t(id)];
                stmts.push_back(id);
                if (s.dst >= 0) inside.insert(s.dst);
                for (int r : s.results) inside.insert(r);
                vec = vec || s.op == Op::LoadVec || s.op == Op::StoreVec || s.op == Op::IDot || (is_access(s) && P.params[size_t(s.region)].elem && is_float(*P.params[size_t(s.region)].elem));
                self(self, s.body);
                self(self, s.body2);
                for (const auto& cs : s.cases) self(self, cs.second);
            }
        };
        walk(walk, L.body);
        for (int v : L.iters) inside.insert(v);
        if (!vec) return groups;
        for (int id : stmts) {
            const SStmt& s = P.stmts[size_t(id)];
            if (!is_access(s)) continue;
            for (const auto& [region, ix] : accesses(s)) {
                if (region < 0 || ix->base.k != Operand::K::Val || ix->base.id == L.iv) continue;
                const std::pair<int, int> key{region, ix->base.id};
                if (c.affine.contains(key)) continue;
                const auto a = affine_index(ix->base, L.iv, inside);
                if (!a || a->coef == 0) continue;
                auto it = std::ranges::find_if(groups, [&](const AffineGroup& g) { return g.region == region && g.ix.coef == a->coef && g.ix.inv == a->inv; });
                if (it == groups.end()) {
                    groups.push_back(AffineGroup{region, *a, -1});
                    it = groups.end() - 1;
                }
                c.affine[key] = Copy::Affine{int(it - groups.begin()), a->coef, a->add};
            }
        }
        // index arithmetic read by nothing but strength-reduced accesses (and other such arithmetic)
        for (int id : stmts) {
            const SStmt& s = P.stmts[size_t(id)];
            if (s.dst >= 0 && P.values[size_t(s.dst)].ty == Ty::U64 &&
                (s.op == Op::IAdd || s.op == Op::ISub || s.op == Op::IMul || s.op == Op::Shl || s.op == Op::ConstInt || s.op == Op::ConstU64)) {
                dead.insert(s.dst);
            }
        }
        for (bool changed = true; changed;) {
            changed = false;
            for (int id : stmts) {
                const SStmt& s = P.stmts[size_t(id)];
                if (s.dst >= 0 && dead.contains(s.dst)) continue;
                auto keep = [&](const Operand& o) {
                    if (o.k == Operand::K::Val && dead.erase(o.id)) changed = true;
                };
                for (const Operand& o : s.args) keep(o);
                for (const Operand& o : s.inits) keep(o);
                keep(s.lb);
                keep(s.ub);
                keep(s.cond);
                for (const auto& [region, ix] : accesses(s)) {
                    if (!is_access(s) || ix->base.k != Operand::K::Val || !c.affine.contains({region, ix->base.id})) keep(ix->base);
                }
            }
        }
        for (int id : stmts) {
            const SStmt& s = P.stmts[size_t(id)];
            if (s.dst < 0 || !dead.contains(s.dst)) continue;
            for (const Operand& o : s.args) value_uses -= o.is_val(L.iv) ? 1 : 0;
        }
        return groups;
    }

    // p = region + es * (coef * lb + sum(inv))
    int affine_cursor(const SStmt& L, const AffineGroup& g) {
        int idx = -1;
        for (const auto& [k, id] : g.ix.inv) {
            const int v = k == int(Operand::K::Param) ? param_vreg_[size_t(id)] : value(id);
            if (idx < 0) {
                idx = v;
                continue;
            }
            MInst m{.op = MOp::Lea, .def = new_vreg(false)};
            m.has_mem = true;
            m.m = MMem{idx, v, 1, 0};
            idx = m.def;
            emit(std::move(m));
        }
        const int64_t es = P.params[size_t(g.region)].es;
        int64_t off = 0;
        if (L.lb.k == Operand::K::Imm) {
            off = L.lb.imm * g.ix.coef * es;
            if (off < 0 || off > INT32_MAX) fail("loop lower bound offset exceeds disp32");
        } else {
            int t = gpr_of(L.lb);
            if (g.ix.coef != 1) {
                MInst m{.op = MOp::ImulI, .def = new_vreg(false), .imm = g.ix.coef};
                m.u[0] = t;
                t = m.def;
                emit(std::move(m));
            }
            if (idx >= 0) {
                MInst m{.op = MOp::Lea, .def = new_vreg(false)};
                m.has_mem = true;
                m.m = MMem{idx, t, 1, 0};
                t = m.def;
                emit(std::move(m));
            }
            idx = t;
        }
        const int p = new_vreg(false);
        if (idx < 0 && off == 0) {
            copy_into(p, region_base(g.region));
            return p;
        }
        MInst m{.op = MOp::Lea, .def = p};
        m.has_mem = true;
        m.m = idx < 0 ? MMem{region_base(g.region), -1, 1, int32_t(off)} : scaled(region_base(g.region), idx, es, int32_t(off));
        emit(std::move(m));
        return p;
    }

    int new_loop(bool leaf, std::string name) {
        loops.push_back(MLoop{cur_loop_, leaf, std::move(name)});
        return int(loops.size() - 1);
    }

    void lower_for(int id, Copy* outer) {
        const SStmt& L = P.stmts[size_t(id)];
        const bool leaf = !contains_for(L.body);
        if (!leaf && L.unroll != 1) fail("unroll(U > 1) is only supported on innermost wave.for loops");
        const auto saved_bcast = bcast_;
        hoist_bcasts(L.body);
        if (leaf) lower_leaf(id, outer);
        else lower_outer(id, outer);
        bcast_ = saved_bcast;
    }

    // Outer-loop latch: every source is first copied to a fresh temporary (always simultaneous).
    void yield_parallel_copy(const std::vector<int>& dst, const std::vector<int>& src) {
        if (dst.size() == 1) {
            copy_into(dst[0], src[0]);
            return;
        }
        std::vector<int> tmp;
        for (int s : src) tmp.push_back(mov_from(s));
        for (size_t i = 0; i < dst.size(); ++i) copy_into(dst[i], tmp[i]);
    }
    // Simultaneous assignment dst[i] := src[i] (all sources read before any destination is written),
    // e.g. wave.yield(%b, %a) for iter(%a, %b). Acyclic copies are emitted in reverse topological
    // order (a destination is written only once no pending copy still reads it); each remaining cycle
    // is broken by saving one destination into a fresh scratch register (GPR or XMM by class).
    void parallel_copy(const std::vector<int>& dst, const std::vector<int>& src) {
        if (dst.size() == 1) {
            copy_into(dst[0], src[0]);
            return;
        }
        std::vector<std::pair<int, int>> pend;  // (dst, src)
        for (size_t i = 0; i < dst.size(); ++i) {
            if (dst[i] != src[i]) pend.emplace_back(dst[i], src[i]);
        }
        while (!pend.empty()) {
            bool progressed = false;
            for (size_t i = 0; i < pend.size(); ++i) {
                const int d = pend[i].first;
                const bool read = std::any_of(pend.begin(), pend.end(), [&](const auto& q) { return q.second == d; });
                if (read) continue;
                copy_into(d, pend[i].second);
                pend.erase(pend.begin() + std::ptrdiff_t(i));
                progressed = true;
                break;
            }
            if (progressed) continue;
            // Every pending destination is still read: a cycle. Save one destination's old value.
            const int d = pend.front().first;
            const int t = mov_from(d);
            for (auto& q : pend) {
                if (q.second == d) q.second = t;
            }
        }
    }

    int init_value(const Operand& o, Ty t) {
        if (is_gpr_ty(t)) {
            const int d = new_vreg(false);
            if (o.k == Operand::K::Imm) emit(MInst{.op = MOp::MovImm, .def = d, .imm = o.imm});
            else copy_into(d, gpr_of(o));
            return d;
        }
        const int d = new_vreg(true);
        vregs[size_t(d)].narrow = is_fscalar(t);
        vregs[size_t(d)].zmm = is_zmm(t);
        if (o.k == Operand::K::Val && P.values[size_t(o.id)].zero_const) emit(MInst{.op = MOp::VZero, .def = d});
        else copy_into(d, vec_of(o));
        return d;
    }

    void lower_leaf(int id, Copy* outer) {
        const SStmt& L = P.stmts[size_t(id)];
        const uint32_t S = L.step, U = L.unroll;
        cur_prov_ = add_prov(L.text + "   [preheader: cursors, trip count]", L.obligation);
        std::set<int> regions;
        int value_uses = 0;
        iv_uses(L, regions, value_uses);
        // ---- cursors: one strength-reduced pointer per region indexed by the iv ------------
        Copy c;
        c.leaf = true;
        c.iv_val = L.iv;
        for (int r : regions) {
            const int64_t es = P.params[size_t(r)].es;
            const int p = new_vreg(false);
            if (L.lb.k == Operand::K::Imm && L.lb.imm == 0) {
                copy_into(p, region_base(r));
            } else if (L.lb.k == Operand::K::Imm) {
                const int64_t off = L.lb.imm * es;
                if (off < INT32_MIN || off > INT32_MAX) fail("loop lower bound offset exceeds disp32");
                MInst m{.op = MOp::Lea, .def = p};
                m.has_mem = true;
                m.m = MMem{region_base(r), -1, 1, int32_t(off)};
                emit(std::move(m));
            } else {
                MInst m{.op = MOp::Lea, .def = p};
                m.has_mem = true;
                m.m = scaled(region_base(r), gpr_of(L.lb), es, 0);
                emit(std::move(m));
            }
            c.cursor[r] = p;
        }
        std::set<int> dead;
        std::vector<AffineGroup> groups = plan_affine(L, c, dead, value_uses);
        for (AffineGroup& g : groups) g.cursor = affine_cursor(L, g);
        for (auto& [key, a] : c.affine) a.cursor = groups[size_t(a.cursor)].cursor;
        const std::set<int> saved_dead = std::exchange(dead_, dead);
        int ivr = -1;
        if (value_uses > 0) ivr = init_value(L.lb, Ty::U64);
        // ---- iter values (split accumulators: U partial sums, copies 1.. start at +0.0) ----
        const size_t nit = L.iters.size();
        std::vector<std::vector<int>> acc(nit);
        std::vector<char> split(nit, 0);
        for (size_t j = 0; j < nit; ++j) {
            split[j] = splittable(L, j);
            const Ty t = P.values[size_t(L.iters[j])].ty;
            acc[j].push_back(init_value(L.inits[j], t));
            if (split[j]) {
                for (uint32_t u = 1; u < U; ++u) {
                    const int zv = vzero();
                    vregs[size_t(zv)].zmm = is_zmm(t);
                    acc[j].push_back(zv);
                }
            }
        }
        // ---- trip counts: d = ub - lb (unsigned; ub <= lb runs zero trips) -----------------
        const int lexit = new_label(), lmain = new_label(), lmid = new_label(), lclean = new_label();
        const int d = new_vreg(false);
        if (L.ub.k == Operand::K::Imm) emit(MInst{.op = MOp::MovImm, .def = d, .imm = L.ub.imm});
        else copy_into(d, gpr_of(L.ub));
        if (L.lb.k == Operand::K::Imm && L.lb.imm == 0) {
            test(d);
            jcc(Cond::Z, lexit);
        } else {
            if (L.lb.k == Operand::K::Imm) alu_i(5, d, L.lb.imm);
            else alu_r(5, d, gpr_of(L.lb));
            jcc(Cond::BE, lexit);
        }
        const int loop = new_loop(true, L.text);
        const int saved_loop = cur_loop_;
        cur_loop_ = loop;
        emit(MInst{.op = MOp::LoopMark, .imm = loop});
        int c2 = -1;
        if (U > 1) {
            c2 = mov_from(d);
            if (S > 1) shr(c2, std::countr_zero(S));
            alu_i(4, c2, int64_t(U - 1), false);
        }
        const int cnt = mov_from(d);
        vregs[size_t(cnt)].counter = true;
        if (c2 >= 0) vregs[size_t(c2)].counter = true;
        // step 1 x 1: cnt == d, and the preheader guard already proved d != 0
        if (const int sh = std::countr_zero(S * U); sh > 0) {
            shr(cnt, sh);
            jcc(Cond::Z, U > 1 ? lmid : lexit);
        }
        // ---- main loop ------------------------------------------------------------------
        const int tag = int(loop_names.size());
        loop_names.push_back(std::format("{} [main x{}]", L.text.substr(0, L.text.find(" step ")), U));
        label(lmain, true, tag);
        std::vector<int> cur(nit);
        for (size_t j = 0; j < nit; ++j) cur[j] = acc[j][0];
        unrolled_ = U > 1;
        for (uint32_t u = 0; u < U; ++u) {
            c.elem_off = int64_t(u) * S;
            if (ivr >= 0) {
                if (u == 0) {
                    c.iv_vreg = ivr;
                } else {
                    c.iv_vreg = new_vreg(false);
                    MInst m{.op = MOp::Lea, .def = c.iv_vreg};
                    m.has_mem = true;
                    m.m = MMem{ivr, -1, 1, int32_t(u * S)};
                    emit(std::move(m));
                }
                // direct SSA uses of the leaf iv (e.g. iadd(%i, k)) read this copy's register
                val_vreg_[size_t(L.iv)] = c.iv_vreg;
            }
            for (size_t j = 0; j < nit; ++j) val_vreg_[size_t(L.iters[j])] = split[j] ? acc[j][u] : cur[j];
            std::vector<int>* saved_sink = std::exchange(yield_sink_, nullptr);
            lower_block(L.body, &c);
            yield_sink_ = saved_sink;
            cur_prov_ = add_prov(L.text + "   [wave.yield]", L.obligation);
            {
                std::vector<int> pd, ps;
                for (size_t j = 0; j < nit; ++j) {
                    if (split[j]) {
                        pd.push_back(acc[j][u]);
                        ps.push_back(c.yields[j]);
                    }
                }
                parallel_copy(pd, ps);
                for (size_t j = 0; j < nit; ++j) {
                    if (!split[j]) cur[j] = c.yields[j];
                }
            }
        }
        unrolled_ = false;
        cur_prov_ = add_prov(L.text + "   [latch: cursors += step*unroll, dec; jnz]", L.obligation);
        {
            std::vector<int> pd, ps;
            for (size_t j = 0; j < nit; ++j) {
                if (!split[j]) {
                    pd.push_back(acc[j][0]);
                    ps.push_back(cur[j]);
                }
            }
            parallel_copy(pd, ps);
        }
        for (const auto& [r, p] : c.cursor) alu_i(0, p, int64_t(S) * U * P.params[size_t(r)].es);
        for (const AffineGroup& g : groups) alu_i(0, g.cursor, int64_t(S) * U * g.ix.coef * P.params[size_t(g.region)].es);
        if (ivr >= 0) alu_i(0, ivr, int64_t(S) * U);
        emit(MInst{.op = MOp::Dec, .def = cnt, .rmw = true});
        jcc(Cond::NZ, lmain, tag);
        // ---- combine partial sums + 1x cleanup loop ------------------------------------
        if (U > 1) {
            label(lmid);
            for (size_t j = 0; j < nit; ++j) {
                if (!split[j]) continue;
                cur_prov_ = add_prov(L.text + "   [combine partial sums: pairwise fadd tree]", P.fp_text);
                const Ty at = P.values[size_t(L.iters[j])].ty;
                const bool packed = is_fvec(at);
                const bool z = is_zmm(at);
                for (uint32_t w = 1; w < U; w *= 2) {
                    for (uint32_t u = 0; u + w < U; u += 2 * w) {
                        MInst m{.op = packed ? MOp::VBin : MOp::VBinSS, .def = acc[j][u], .sub = 0x58, .l = packed, .dbl = is_dbl(at), .zmm = z};
                        m.u[0] = acc[j][u];
                        m.u[1] = acc[j][u + w];
                        emit(std::move(m));
                    }
                }
            }
            cur_prov_ = add_prov(L.text + "   [cleanup: (trips mod unroll) x 1]", L.obligation);
            test(c2);
            jcc(Cond::Z, lexit);
            label(lclean);
            c.elem_off = 0;
            c.iv_vreg = ivr;
            if (ivr >= 0) val_vreg_[size_t(L.iv)] = ivr;
            for (size_t j = 0; j < nit; ++j) val_vreg_[size_t(L.iters[j])] = acc[j][0];
            std::vector<int>* saved_sink = std::exchange(yield_sink_, nullptr);
            lower_block(L.body, &c);
            yield_sink_ = saved_sink;
            cur_prov_ = add_prov(L.text + "   [cleanup latch]", L.obligation);
            {
                std::vector<int> pd;
                for (size_t j = 0; j < nit; ++j) pd.push_back(acc[j][0]);
                parallel_copy(pd, c.yields);
            }
            for (const auto& [r, p] : c.cursor) alu_i(0, p, int64_t(S) * P.params[size_t(r)].es);
            for (const AffineGroup& g : groups) alu_i(0, g.cursor, int64_t(S) * g.ix.coef * P.params[size_t(g.region)].es);
            if (ivr >= 0) alu_i(0, ivr, int64_t(S));
            emit(MInst{.op = MOp::Dec, .def = c2, .rmw = true});
            jcc(Cond::NZ, lclean);
        }
        dead_ = saved_dead;
        cur_loop_ = saved_loop;
        label(lexit);
        val_vreg_[size_t(L.iv)] = -1;  // the iv is not in scope after its loop
        for (size_t j = 0; j < nit; ++j) val_vreg_[size_t(L.results[j])] = acc[j][0];
        // cursor continuation: final cursor == region + es * ub when (ub - lb) % step == 0 AND the loop
        // cannot be zero-trip with ub < lb (a zero-trip loop leaves the cursor at region + es * lb).
        // lb <= ub is static for lb == 0 (every index is u64) and for ub = iadd(lb, d) (ub - lb == d: the CSR row form
        // %k8 = iadd(%kb, %len8), monotone by the sealed row_ptr invariant). Never for a constant lb > 0 (e.g. lb = 1, ub = 0).
        const bool lb_le_ub = [&] {
            if (L.lb.k == Operand::K::Imm) return L.lb.imm == 0;
            if (L.ub.k != Operand::K::Val || L.lb.k != Operand::K::Val) return false;
            const WValue& u = P.values[size_t(L.ub.id)];
            if (u.def < 0) return false;
            const SStmt& d = P.stmts[size_t(u.def)];
            return d.op == Op::IAdd && !d.args.empty() && d.args[0].k == Operand::K::Val && d.args[0].id == L.lb.id;
        }();
        if (divisible(L) && L.ub.k == Operand::K::Val && lb_le_ub) {
            for (const auto& [r, p] : c.cursor) cont_[{r, L.ub.id}] = p;
        }
        (void)outer;
    }

    void lower_outer(int id, Copy* outer) {
        const SStmt& L = P.stmts[size_t(id)];
        const uint32_t S = L.step;
        cur_prov_ = add_prov(L.text + "   [preheader]", L.obligation);
        const int ivr = init_value(L.lb, Ty::U64);
        const size_t nit = L.iters.size();
        std::vector<int> it(nit);
        for (size_t j = 0; j < nit; ++j) it[j] = init_value(L.inits[j], P.values[size_t(L.iters[j])].ty);
        const bool div = divisible(L);
        int lim = -1;
        if (L.ub.k == Operand::K::Imm) {
            lim = mov_imm(div ? L.ub.imm : L.ub.imm - int64_t(S - 1));
        } else if (div) {
            lim = gpr_of(L.ub);
        } else {
            lim = new_vreg(false);
            MInst m{.op = MOp::Lea, .def = lim};
            m.has_mem = true;
            m.m = MMem{gpr_of(L.ub), -1, 1, -int32_t(S - 1)};
            emit(std::move(m));
        }
        vregs[size_t(ivr)].counter = vregs[size_t(lim)].counter = true;
        const int lexit = new_label(), lhead = new_label();
        cmp(ivr, lim);
        jcc(div ? Cond::AE : Cond::GE, lexit);
        const int loop = new_loop(false, L.text);
        const int saved = cur_loop_;
        cur_loop_ = loop;
        emit(MInst{.op = MOp::LoopMark, .imm = loop});
        label(lhead);
        Copy c;
        c.leaf = false;
        c.iv_val = L.iv;
        val_vreg_[size_t(L.iv)] = ivr;
        for (size_t j = 0; j < nit; ++j) val_vreg_[size_t(L.iters[j])] = it[j];
        std::vector<int>* saved_sink = std::exchange(yield_sink_, nullptr);
        const auto saved_cont = cont_;  // continuations of inner loops are only valid inside this body
        lower_block(L.body, &c);
        yield_sink_ = saved_sink;
        cont_ = saved_cont;
        cur_prov_ = add_prov(L.text + "   [wave.yield + latch: iv += step; cmp iv, lim; jb]", L.obligation);
        if (nit) yield_parallel_copy(it, c.yields);
        if (S == 1) emit(MInst{.op = MOp::Inc, .def = ivr, .rmw = true});
        else alu_i(0, ivr, int64_t(S));
        // the limit may have been re-materialized: re-read it through gpr_of only when it is a value
        cmp(ivr, lim);
        jcc(div ? Cond::B : Cond::L, lhead);
        cur_loop_ = saved;
        label(lexit);
        for (size_t j = 0; j < nit; ++j) val_vreg_[size_t(L.results[j])] = it[j];
        (void)outer;
    }
};

// =====================================================================================
// 3. register allocation: liveness, interference bitsets, coalescing, exact coloring,
//    rematerialization splitting (leaf units: zero stack spills) and, in spill-frame units,
//    callee-saved registers + [rsp + disp] spill slots
// =====================================================================================
// Fixed-capacity bitset over class-local node indices (iteration in ascending index order, exactly as
// the single uint64_t of the Phase 1 .. 2.1 allocator: leaf units keep their 64-node limit).
struct NodeSet {
    static constexpr int kWords = 16;
    std::array<uint64_t, kWords> w{};
    void set(int i) { w[size_t(i >> 6)] |= uint64_t(1) << (i & 63); }
    void reset(int i) { w[size_t(i >> 6)] &= ~(uint64_t(1) << (i & 63)); }
    bool test(int i) const { return ((w[size_t(i >> 6)] >> (i & 63)) & 1u) != 0; }
    int count() const {
        int n = 0;
        for (uint64_t x : w) n += std::popcount(x);
        return n;
    }
    NodeSet& operator|=(const NodeSet& o) {
        for (int k = 0; k < kWords; ++k) w[size_t(k)] |= o.w[size_t(k)];
        return *this;
    }
    NodeSet operator|(const NodeSet& o) const {
        NodeSet r = *this;
        return r |= o;
    }
    NodeSet operator&(const NodeSet& o) const {
        NodeSet r;
        for (int k = 0; k < kWords; ++k) r.w[size_t(k)] = w[size_t(k)] & o.w[size_t(k)];
        return r;
    }
    NodeSet minus(const NodeSet& o) const {
        NodeSet r;
        for (int k = 0; k < kWords; ++k) r.w[size_t(k)] = w[size_t(k)] & ~o.w[size_t(k)];
        return r;
    }
    bool operator==(const NodeSet&) const = default;
    template <class F>
    void each(F&& f) const {
        for (int k = 0; k < kWords; ++k) {
            uint64_t x = w[size_t(k)];
            while (x) {
                const int b = std::countr_zero(x);
                x &= x - 1;
                f(k * 64 + b);
            }
        }
    }
};

class Allocator {
public:
    Allocator(Lowerer& lw, const AbiSpec& abi) : L(lw), A(abi) {}

    std::vector<int> phys;  // vreg -> physical register
    int remat_splits = 0;
    std::string ra_summary;
    // Phase 2.2 spill-frame results (A.spill): canonical frame of this function
    int spills = 0;               // virtual registers moved to [rsp + disp] slots
    uint32_t slot_bytes = 0;      // bytes of spill slots in use
    uint32_t scratch = 0;         // scratch area (16-byte multiple; explicit frame: the declared scratch)
    uint16_t save_gprs = 0, save_xmms = 0;
    uint32_t frame_bytes = 0;     // `sub rsp, frame_bytes`
    bool has_call = false;

    // A graph that colors at once is done. Otherwise the same MIR is allocated with each relief strategy and the cheapest
    // result under the loop-weighted frequencies is kept; Range (longest live range first) is the last resort.
    void run() {
        std::vector<MInst> code0 = L.code;
        const std::vector<VReg> vregs0 = L.vregs;
        const size_t prov0 = L.prov.size();
        std::string error;
        auto attempt = [&](Strategy st) {
            L.code = code0;
            L.vregs = vregs0;
            L.prov.resize(prov0);
            remat_splits = spills = 0;
            slot_bytes = 0;
            strategy_ = st;
            try {
                return allocate();
            } catch (const std::exception& e) {
                error = e.what();
                return false;
            }
        };
        build();
        large_ = std::max(nv_[0], nv_[1]) > kLarge;
        if (large_) {
            if (attempt(Strategy::Single) || attempt(Strategy::Range)) return;
            throw std::runtime_error(error);
        }
        std::optional<std::pair<double, Strategy>> best;
        Strategy last = Strategy::Single;
        for (const Strategy st : {Strategy::Single, Strategy::Bundle}) {
            if (st == Strategy::Bundle && !bundles_) break;
            last = st;
            if (!attempt(st)) continue;
            if (remat_splits == 0 && spills == 0) return;
            if (const double c = weighted_cost(); !best || c < best->first) best = {c, st};
        }
        if (best) {
            // A spilling unit is also tried with its short compare operands computed at their compare (sink_operands)
            if (A.spill) {
                std::vector<MInst> sunk = code0;
                if (sink_operands(sunk)) {
                    const std::vector<MInst> plain = std::exchange(code0, std::move(sunk));
                    const auto before = best;
                    for (const Strategy st : {Strategy::Single, Strategy::Bundle}) {
                        if (st == Strategy::Bundle && !bundles_) break;
                        if (!attempt(st)) continue;
                        last = st;
                        if (const double c = weighted_cost(); c < best->first) best = {c, st};
                    }
                    if (best != before) {
                        if (best->second == last || attempt(best->second)) return;
                    }
                    code0 = plain;
                    attempt(best->second);
                    return;
                }
            }
            if (best->second == last || attempt(best->second)) return;
        } else if (attempt(Strategy::Range)) {
            return;
        }
        throw std::runtime_error(error);
    }

    // Total stack bytes of the frame below the return address: pushes + sub rsp.
    uint32_t stack_bytes() const { return frame_bytes + 8u * uint32_t(std::popcount(save_gprs)); }

    template <class F>
    void for_uses(const MInst& m, F&& f) const {
        if (m.rmw && m.def >= 0) f(m.def);
        for (int x : m.u) {
            if (x >= 0) f(x);
        }
        if (m.has_mem) {
            if (m.m.base >= 0) f(m.m.base);
            if (m.m.index >= 0) f(m.m.index);
        }
        if (m.clob >= 0) f(m.clob);
        for (int x : m.ex) f(x);
    }
    template <class F>
    void for_defs(const MInst& m, F&& f) const {
        if (m.def >= 0) f(m.def);
        if (m.clob >= 0) f(m.clob);
        for (int x : m.defs_extra) f(x);
    }

private:
    Lowerer& L;
    const AbiSpec& A;
    // per class (0 = GPR, 1 = VEC)
    std::array<int, 2> nv_{};
    std::vector<int> local_;                 // vreg -> class-local index (-1 if unused)
    std::array<std::vector<int>, 2> global_; // class-local -> vreg
    std::array<std::vector<NodeSet>, 2> adj_;
    std::vector<int> range_len_;
    std::array<std::vector<NodeSet>, 2> live_;  // per class: the values live before every instruction
    std::array<long, 2> excess_{};           // per class: sum over all instructions of (live values - registers), if positive
    std::vector<uint16_t> cross_;            // vreg -> registers clobbered by a call.direct it is live across
    std::vector<std::pair<int, int>> copies_[2];
    int coalesced_ = 0;

    static constexpr uint16_t kVolatileGprs = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 8) | (1u << 9) | (1u << 10) | (1u << 11);

    int cls(int v) const { return L.vregs[size_t(v)].vec ? 1 : 0; }

    static bool pure(const MInst& m) {
        switch (m.op) {
            case MOp::Mov: case MOp::MovImm: case MOp::LoadQ: case MOp::LoadD: case MOp::Lea: case MOp::Shr:
            case MOp::VCopy: case MOp::VZero: case MOp::VOnes: case MOp::VLoad: case MOp::VLoadDQ: case MOp::VLoadSS:
            case MOp::VBcastMem: case MOp::VBcastReg: case MOp::VMovD: case MOp::VPBcastD: case MOp::VPCmpGtD:
            case MOp::VMaskLoad: case MOp::VPMaskLoad: case MOp::VBin: case MOp::VBinSS: case MOp::VFma: case MOp::VBlend:
            case MOp::VExtract: case MOp::VShuf: case MOp::Alu: case MOp::AluI:
            case MOp::LoadInt: case MOp::Ext: case MOp::Setcc: case MOp::Cmov: case MOp::Neg: case MOp::Not:
            case MOp::Bswap: case MOp::ShiftI: case MOp::ShiftCL: case MOp::ShiftX: case MOp::Imul: case MOp::ImulI: case MOp::BitUn:
            case MOp::VMovQ: case MOp::VMovToGp: case MOp::VLoadSD: case MOp::VBcastMemSD: case MOp::VBcastRegSD:
            case MOp::VPBcastQ: case MOp::VPCmpGtQ: case MOp::VPMovSxDQ: case MOp::VLoadPD: case MOp::VMaskLoadPD:
            case MOp::VSqrt: case MOp::VCvtSI: case MOp::VCvtF: case MOp::VCvtT: case MOp::VPInt: case MOp::SpillLoad:
            case MOp::VPBcastB: case MOp::VPCmpEqB: case MOp::VPMovMskB: case MOp::VMovMskPS: case MOp::ConstLoad: case MOp::ConstPtr:
            case MOp::VPMovSxBW: case MOp::VPSllDI: case MOp::VCvtTPS2DQ: case MOp::VCvtDQ2PS: case MOp::VPShufD: case MOp::VExtractI:
            case MOp::VPSrlDI: case MOp::VPSraDI: case MOp::VCvtPS2PD: case MOp::VCvtPD2PS: case MOp::VPermIlPS: case MOp::VPermPD:
            case MOp::VCmpPS: case MOp::VRound: case MOp::MulHi: case MOp::LocalLea: case MOp::VExtractZ:
                return m.def >= 0;
            default: return false;
        }
    }

    // Moves `mov t, x ; <shift / and / or / xor / add / sub t, imm>..` down to the compare that first reads t when the
    // whole life of t is one extended basic block (conditional branches only, no label) and x is read after the pair
    // anyway: t then lives for the compare alone. The insertion point is a flag-killing compare, so no flags are lost.
    bool sink_operands(std::vector<MInst>& code) const {
        auto immediate = [](const MInst& m) {
            return m.rmw && m.u[0] < 0 && !m.has_mem && m.clob < 0 && (m.op == MOp::ShiftI || (m.op == MOp::AluI && m.sub != 7 && m.sub != 2 && m.sub != 3));
        };
        auto compare = [](const MInst& m) { return m.op == MOp::CmpRR || m.op == MOp::TestRR || (m.op == MOp::AluI && m.sub == 7); };
        bool any = false;
        for (size_t i = code.size(); i-- > 0;) {
            const MInst& mv = code[i];
            if (mv.op != MOp::Mov || mv.def < 0 || mv.u[0] < 0 || mv.has_mem) continue;
            const int t = mv.def, x = mv.u[0];
            if (L.vregs[size_t(t)].fixed >= 0 || L.vregs[size_t(x)].fixed >= 0 || t == x) continue;
            size_t e = i + 1;
            while (e < code.size() && code[e].def == t && immediate(code[e])) ++e;
            if (e == i + 1) continue;
            size_t first = SIZE_MAX, x_last = 0, label = SIZE_MAX;
            bool ok = true;
            for (size_t j = 0; j < code.size() && ok; ++j) {
                if (j >= i && j < e) continue;
                const MInst& m = code[j];
                if (j >= e && label == SIZE_MAX && (m.op == MOp::Label || m.op == MOp::Jmp || m.op == MOp::Ret)) label = j;
                for_defs(m, [&](int v) { ok = ok && v != t && !(v == x && j >= e && label == SIZE_MAX); });
                for_uses(m, [&](int v) {
                    if (v == t) {
                        ok = ok && j >= e && label == SIZE_MAX;
                        if (first == SIZE_MAX) first = j;
                    }
                    if (v == x && j >= e) x_last = j;
                });
            }
            if (!ok || first == SIZE_MAX || first == e || x_last < e || !compare(code[first])) continue;
            std::rotate(code.begin() + std::ptrdiff_t(i), code.begin() + std::ptrdiff_t(e), code.begin() + std::ptrdiff_t(first));
            any = true;
        }
        return any;
    }

    void dce() {
        for (;;) {
            std::vector<int> uses(L.vregs.size(), 0);
            for (const MInst& m : L.code) for_uses(m, [&](int v) { ++uses[size_t(v)]; });
            bool changed = false;
            std::vector<MInst> out;
            out.reserve(L.code.size());
            for (size_t i = 0; i < L.code.size(); ++i) {
                const MInst& m = L.code[i];
                const bool flags_feed = i + 1 < L.code.size() && L.code[i + 1].op == MOp::Jcc;
                // rmw defs read themselves: dead iff no OTHER instruction reads the register
                const int self = (m.rmw && m.def >= 0) ? 1 : 0;
                if (pure(m) && !flags_feed && uses[size_t(m.def)] - self == 0) {
                    changed = true;
                    continue;
                }
                out.push_back(m);
            }
            L.code = std::move(out);
            if (!changed) return;
        }
    }

    // ---- liveness + interference --------------------------------------------------------
    // A block ends after a branch (jcc / jmp / ret) and after the guarded-division pseudo-instruction
    // (its jz / je to the fallback label is a conditional branch).
    static bool ends_block(const MInst& m) { return m.op == MOp::Jcc || m.op == MOp::Jmp || m.op == MOp::Ret || m.op == MOp::DivGuard; }

    void build() {
        local_.assign(L.vregs.size(), -1);
        nv_ = {0, 0};
        global_[0].clear();
        global_[1].clear();
        const int cap = A.spill ? NodeSet::kWords * 64 : 64;
        auto touch = [&](int v) {
            if (local_[size_t(v)] >= 0) return;
            const int c = cls(v);
            if (nv_[size_t(c)] >= cap) {
                if (!A.spill) {
                    fail(std::format("wave.ra: more than 64 virtual {} registers (exact uint64_t[64] interference "
                                     "bitsets); lower the unroll factor", c ? "vector" : "general-purpose"));
                }
                fail(std::format("wave.ra: more than {} virtual {} registers in one function", cap, c ? "vector" : "general-purpose"));
            }
            local_[size_t(v)] = nv_[size_t(c)]++;
            global_[size_t(c)].push_back(v);
        };
        for (const MInst& m : L.code) {
            for_uses(m, touch);
            for_defs(m, touch);
        }
        // basic blocks
        const size_t n = L.code.size();
        std::vector<size_t> starts;
        std::vector<int> block_of(n, -1);
        std::map<int, int> label_block;
        for (size_t i = 0; i < n; ++i) {
            const MInst& m = L.code[i];
            const bool start = i == 0 || m.op == MOp::Label || (i > 0 && ends_block(L.code[i - 1]));
            if (start) starts.push_back(i);
            block_of[i] = int(starts.size() - 1);
            if (m.op == MOp::Label) label_block[m.label] = block_of[i];
        }
        const size_t nb = starts.size();
        std::vector<std::vector<int>> succ(nb);
        for (size_t b = 0; b < nb; ++b) {
            const size_t end = b + 1 < nb ? starts[b + 1] : n;
            const MInst& last = L.code[end - 1];
            if (last.op == MOp::Jcc || last.op == MOp::Jmp || last.op == MOp::DivGuard) succ[b].push_back(label_block.at(last.label));
            if (last.op != MOp::Jmp && last.op != MOp::Ret && b + 1 < nb) succ[b].push_back(int(b + 1));
        }
        using Bits = std::array<NodeSet, 2>;
        auto lidx = [&](int v) { return local_[size_t(v)]; };
        std::vector<Bits> gen(nb, Bits{}), kill(nb, Bits{}), in(nb, Bits{}), out(nb, Bits{});
        for (size_t b = 0; b < nb; ++b) {
            const size_t end = b + 1 < nb ? starts[b + 1] : n;
            for (size_t i = starts[b]; i < end; ++i) {
                const MInst& m = L.code[i];
                for_uses(m, [&](int v) {
                    if (!kill[b][size_t(cls(v))].test(lidx(v))) gen[b][size_t(cls(v))].set(lidx(v));
                });
                for_defs(m, [&](int v) { kill[b][size_t(cls(v))].set(lidx(v)); });
            }
        }
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t bi = nb; bi-- > 0;) {
                Bits o{};
                for (int s : succ[bi]) {
                    o[0] |= in[size_t(s)][0];
                    o[1] |= in[size_t(s)][1];
                }
                Bits ni{o[0].minus(kill[bi][0]) | gen[bi][0], o[1].minus(kill[bi][1]) | gen[bi][1]};
                if (ni != in[bi] || o != out[bi]) {
                    in[bi] = ni;
                    out[bi] = o;
                    changed = true;
                }
            }
        }
        for (int c = 0; c < 2; ++c) adj_[size_t(c)].assign(size_t(nv_[size_t(c)]), NodeSet{});
        range_len_.assign(L.vregs.size(), 0);
        cross_.assign(L.vregs.size(), 0);
        copies_[0].clear();
        copies_[1].clear();
        excess_ = {0, 0};
        for (auto& l : live_) l.assign(n, NodeSet{});
        auto edge = [&](int a, int b) {
            if (a == b || cls(a) != cls(b)) return;
            const int c = cls(a);
            adj_[size_t(c)][size_t(lidx(a))].set(lidx(b));
            adj_[size_t(c)][size_t(lidx(b))].set(lidx(a));
        };
        for (size_t b = 0; b < nb; ++b) {
            const size_t end = b + 1 < nb ? starts[b + 1] : n;
            Bits live = out[b];
            for (size_t i = end; i-- > starts[b];) {
                const MInst& m = L.code[i];
                const bool is_copy = m.op == MOp::Mov || m.op == MOp::VCopy;
                if (m.op == MOp::Call || m.op == MOp::CapCall) {
                    // Win64 call clobbers: every volatile GPR / xmm0..5, and the upper 128 bits of every ymm
                    // (the callee's vzeroupper; the host dispatcher behind __jot_cap_gate is a Win64 function).
                    // Values live across the call avoid them.
                    for (int c = 0; c < 2; ++c) {
                        live[size_t(c)].each([&](int k) {
                            const int v = global_[size_t(c)][size_t(k)];
                            if (v == m.def) return;
                            const VReg& r = L.vregs[size_t(v)];
                            cross_[size_t(v)] |= !r.vec ? kVolatileGprs : r.narrow ? uint16_t(0x003F) : uint16_t(0xFFFF);
                        });
                        const int across = live[size_t(c)].count() - (m.def >= 0 && cls(m.def) == c && live[size_t(c)].test(lidx(m.def)) ? 1 : 0);
                        const int keep = std::popcount(uint32_t((c ? A.vecs : A.gprs) & ~(c ? 0x003Fu : uint32_t(kVolatileGprs))));
                        excess_[size_t(c)] += std::max(0, across - keep);
                    }
                }
                for_defs(m, [&](int d) {
                    const int c = cls(d);
                    NodeSet lv = live[size_t(c)];
                    if (is_copy && m.u[0] >= 0) lv.reset(lidx(m.u[0]));
                    lv.each([&](int k) { edge(d, global_[size_t(c)][size_t(k)]); });
                });
                // all defs of one instruction are written together
                std::vector<int> ds;
                for_defs(m, [&](int d) { ds.push_back(d); });
                for (size_t x = 0; x < ds.size(); ++x) {
                    for (size_t y = x + 1; y < ds.size(); ++y) edge(ds[x], ds[y]);
                }
                if (m.op == MOp::VGather) {  // hardware #UD unless dst, index, mask pairwise differ
                    edge(m.def, m.u[0]);
                    edge(m.def, m.clob);
                    edge(m.u[0], m.clob);
                }
                if (m.op == MOp::ConstLoad) {  // the result is written before the index and the context are read
                    edge(m.def, m.u[0]);
                    edge(m.def, m.u[1]);
                }
                if (m.op == MOp::DivGuard && m.sub) edge(m.defs_extra.back(), m.u[1]);  // INT_MIN scratch != divisor
                if (is_copy && m.u[0] >= 0 && cls(m.def) == cls(m.u[0])) copies_[size_t(cls(m.def))].emplace_back(m.def, m.u[0]);
                for_defs(m, [&](int d) { live[size_t(cls(d))].reset(lidx(d)); });
                for_uses(m, [&](int v) { live[size_t(cls(v))].set(lidx(v)); });
                for (int c = 0; c < 2; ++c) {
                    live_[size_t(c)][i] = live[size_t(c)];
                    live[size_t(c)].each([&](int k) { ++range_len_[size_t(global_[size_t(c)][size_t(k)])]; });
                    excess_[size_t(c)] += std::max(0, live[size_t(c)].count() - std::popcount(uint32_t(c ? A.vecs : A.gprs)));
                }
            }
        }
    }

    // ---- coalescing + exact coloring ----------------------------------------------------
    int failed_class_ = -1;
    bool probing_ = false;  // relieve(): bound the search for a coloring of a speculative split

    // vreg -> member of the clique that ruled out the last coloring (empty: the bounded search gave up). Only a relief that
    // takes one of them out of the registers can help.
    std::vector<char> obstacle_;

    bool color_all(bool conservative) {
        obstacle_.clear();
        phys.assign(L.vregs.size(), -1);
        coalesced_ = 0;
        for (int c = 0; c < 2; ++c) {
            if (!color_class(c, conservative)) {
                failed_class_ = c;
                return false;
            }
        }
        return true;
    }

    // Allocation order: registers that need no REX prefix first; callee-saved registers (spill-frame
    // units only) last, so a push / pop pair is paid only when the volatile file is exhausted.
    std::vector<int> reg_order(int c) const {
        static constexpr int kOrderG[] = {0, 1, 2, 8, 9, 10, 11};
        static constexpr int kOrderV[] = {0, 1, 2, 3, 4, 5};
        static constexpr int kSpillG[] = {0, 1, 2, 8, 9, 10, 11, 3, 6, 7, 5, 12, 13, 14, 15};
        static constexpr int kSpillV[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        const uint16_t avail = c ? A.vecs : A.gprs;
        std::vector<int> regs;
        auto take = [&](const auto& order) {
            for (int r : order) {
                if (avail & (1u << r)) regs.push_back(r);
            }
        };
        if (A.spill) {
            if (c == 0) take(kSpillG);
            else take(kSpillV);
        } else {
            if (c == 0) take(kOrderG);
            else take(kOrderV);
        }
        return regs;
    }

    bool color_class(int c, bool conservative) {
        const int nv = nv_[size_t(c)];
        if (nv == 0) return true;
        const uint16_t avail = c ? A.vecs : A.gprs;
        const std::vector<int> regs = reg_order(c);
        uint32_t regmask = 0;
        for (int r : regs) regmask |= 1u << r;
        const int K = int(regs.size());
        std::vector<int> parent(static_cast<size_t>(nv));
        for (int i = 0; i < nv; ++i) parent[size_t(i)] = i;
        auto find = [&](int x) {
            while (parent[size_t(x)] != x) x = parent[size_t(x)];
            return x;
        };
        std::vector<NodeSet> g = adj_[size_t(c)];
        std::vector<int> fixed(size_t(nv), -1);
        std::vector<uint32_t> forbid(size_t(nv), 0);
        for (int i = 0; i < nv; ++i) {
            const int gv = global_[size_t(c)][size_t(i)];
            const int f = L.vregs[size_t(gv)].fixed;
            if (f >= 0) {
                if (!(avail & (1u << f))) fail(std::format("wave.ra: ABI register {} is not declared in abi.reg_graph", f));
                fixed[size_t(i)] = f;
            }
            forbid[size_t(i)] = uint32_t(L.vregs[size_t(gv)].forbid) | uint32_t(cross_[size_t(gv)]);
        }
        // copies inside loops first (deeper loops weigh more)
        auto& cps = copies_[size_t(c)];
        std::vector<std::pair<int, int>> order;
        for (const auto& [d, s] : cps) order.emplace_back(local_[size_t(d)], local_[size_t(s)]);
        NodeSet alive;
        for (int i = 0; i < nv; ++i) alive.set(i);
        for (const auto& [a0, b0] : order) {
            const int a = find(a0), b = find(b0);
            if (a == b) continue;
            if (g[size_t(a)].test(b)) continue;
            const int fa = fixed[size_t(a)], fb = fixed[size_t(b)];
            if (fa >= 0 && fb >= 0 && fa != fb) continue;
            const int fc = fa >= 0 ? fa : fb;
            const uint32_t fm = forbid[size_t(a)] | forbid[size_t(b)];
            if (fc >= 0 && ((fm >> fc) & 1u)) continue;  // the merged value could not keep its ABI register
            if ((regmask & ~fm) == 0) continue;          // ... or any register at all
            if (fc >= 0) {
                bool clash = false;
                (g[size_t(a)] | g[size_t(b)]).each([&](int k) { clash |= fixed[size_t(k)] == fc; });
                if (clash) continue;
            }
            if (conservative) {  // Briggs: fewer than K significant-degree neighbours
                int sig = 0;
                (g[size_t(a)] | g[size_t(b)]).each([&](int k) { sig += (g[size_t(k)] & alive).count() >= K; });
                if (sig >= K) continue;
            }
            // merge b into a
            parent[size_t(b)] = a;
            g[size_t(a)] |= g[size_t(b)];
            g[size_t(b)].each([&](int k) {
                g[size_t(k)].reset(b);
                g[size_t(k)].set(a);
            });
            g[size_t(b)] = NodeSet{};
            alive.reset(b);
            fixed[size_t(a)] = fc;
            forbid[size_t(a)] = fm;
            ++coalesced_;
        }
        // exact DSATUR with backtracking over the representatives
        std::vector<int> nodes;
        for (int i = 0; i < nv; ++i) {
            if (find(i) == i) nodes.push_back(i);
        }
        std::vector<int> col(size_t(nv), -1);
        for (int i : nodes) col[size_t(i)] = fixed[size_t(i)];
        for (int i : nodes) {
            if (col[size_t(i)] < 0) continue;
            if ((forbid[size_t(i)] >> col[size_t(i)]) & 1u) return false;
            bool clash = false;
            g[size_t(i)].each([&](int k) { clash |= col[size_t(k)] == col[size_t(i)]; });
            if (clash) return false;
        }
        NodeSet clash;
        if (uncolorable(g, nodes, col, forbid, regmask, clash)) {  // no coloring exists: skip the bounded search
            obstacle_.assign(L.vregs.size(), 0);
            for (int i = 0; i < nv; ++i) obstacle_[size_t(global_[size_t(c)][size_t(i)])] = clash.test(find(i));
            return false;
        }
        // Loop-invariant scalar constants and parameters fill the volatile file from the top: temporaries keep the low registers.
        std::vector<char> pinned(size_t(nv), c == 1);
        for (int i = 0; i < nv; ++i) {
            const Remat rk = L.vregs[size_t(global_[size_t(c)][size_t(i)])].remat;
            if (rk != Remat::CtxF32 && rk != Remat::CtxF64 && rk < Remat::VZero) pinned[size_t(find(i))] = 0;
        }
        std::vector<int> regs_top = regs;
        std::reverse(regs_top.begin(), std::partition_point(regs_top.begin(), regs_top.end(), [](int r) { return r < 6; }));
        long steps = 0;
        const long step_limit = probing_ ? 10 * nv + 200 : A.spill ? 50000 : 200000;
        // Registers of the colored neighbours of every node, kept incrementally: a count per register and the mask of the
        // non-zero counts; blocked[i] = used[i] | (forbid[i] & regmask) orders the search.
        std::vector<std::array<uint16_t, 16>> taken(size_t(nv), std::array<uint16_t, 16>{});
        std::vector<uint32_t> used(size_t(nv), 0);
        std::vector<int> sat(size_t(nv), 0), deg(size_t(nv), 0);
        auto mark = [&](int i, int color, bool on) {
            g[size_t(i)].each([&](int k) {
                uint16_t& n = taken[size_t(k)][size_t(color)];
                n = uint16_t(on ? n + 1 : n - 1);
                if (n == uint16_t(on ? 1 : 0)) {
                    used[size_t(k)] ^= 1u << color;
                    sat[size_t(k)] = std::popcount(used[size_t(k)] | (forbid[size_t(k)] & regmask));
                }
            });
        };
        for (int i : nodes) {
            deg[size_t(i)] = g[size_t(i)].count();
            sat[size_t(i)] = std::popcount(forbid[size_t(i)] & regmask);
        }
        for (int i : nodes) {
            if (col[size_t(i)] >= 0) mark(i, col[size_t(i)], true);
        }
        std::vector<int> open;  // the uncolored nodes, in node order
        for (int i : nodes) {
            if (col[size_t(i)] < 0) open.push_back(i);
        }
        std::function<bool()> solve = [&]() -> bool {
            if (++steps > step_limit) return false;
            int best = -1, best_sat = -1, best_deg = -1;
            for (int i : open) {
                const int d = deg[size_t(i)], n = sat[size_t(i)];
                if (col[size_t(i)] < 0 && (n > best_sat || (n == best_sat && d > best_deg))) {
                    best = i;
                    best_sat = n;
                    best_deg = d;
                }
            }
            if (best < 0) return true;
            const uint32_t blocked = used[size_t(best)] | forbid[size_t(best)];
            for (int r : pinned[size_t(best)] ? regs_top : regs) {
                if (blocked & (1u << r)) continue;
                col[size_t(best)] = r;
                mark(best, r, true);
                if (solve()) return true;
                mark(best, r, false);
                col[size_t(best)] = -1;
            }
            return false;
        };
        if (!solve()) return false;
        for (int i = 0; i < nv; ++i) phys[size_t(global_[size_t(c)][size_t(i)])] = col[size_t(find(i))];
        return true;
    }

    // True only when no coloring exists: some register set S and a clique of more than |S| uncolored values that may only take
    // registers of S. A value's registers are the file without those it must avoid and those its fixed neighbours hold; S runs
    // over the whole file and over every register set of some value (values live across a call: the callee-saved registers).
    static bool uncolorable(const std::vector<NodeSet>& g, const std::vector<int>& nodes, const std::vector<int>& col,
                            const std::vector<uint32_t>& forbid, uint32_t file, NodeSet& clash) {
        if (larger_clique(g, nodes, std::popcount(file), clash)) return true;
        std::vector<std::pair<uint32_t, int>> may;  // (registers, value)
        std::set<uint32_t> sets;
        for (int i : nodes) {
            if (col[size_t(i)] >= 0) continue;
            uint32_t m = file & ~forbid[size_t(i)];
            g[size_t(i)].each([&](int k) {
                if (col[size_t(k)] >= 0) m &= ~(1u << col[size_t(k)]);
            });
            if (m == 0) {
                clash = NodeSet{};
                clash.set(i);
                return true;
            }
            may.emplace_back(m, i);
            sets.insert(m);
        }
        for (const uint32_t s : sets) {
            NodeSet in;
            std::vector<int> members;
            for (const auto& [m, i] : may) {
                if ((m & ~s) != 0) continue;
                in.set(i);
                members.push_back(i);
            }
            const int k = std::popcount(s);
            if (int(members.size()) > k && larger_clique(g, members, k, clash, &in)) return true;
        }
        return false;
    }

    // A clique of more than k nodes (`clique`), found greedily from every node (false: none found, which proves nothing).
    static bool larger_clique(const std::vector<NodeSet>& g, const std::vector<int>& nodes, int k, NodeSet& clique, const NodeSet* within = nullptr) {
        for (int s : nodes) {
            NodeSet cand = within != nullptr ? g[size_t(s)] & *within : g[size_t(s)];
            int n = 1;
            clique = NodeSet{};
            clique.set(s);
            for (int left = cand.count(); left > 0 && n + left > k;) {
                int best = -1, most = -1;
                cand.each([&](int v) {
                    const int d = (g[size_t(v)] & cand).count();
                    if (d > most) {
                        best = v;
                        most = d;
                    }
                });
                clique.set(best);
                cand = cand & g[size_t(best)];
                left = most;
                ++n;
            }
            if (n > k) return true;
        }
        return false;
    }

    // ---- Phase 2.2: spill-frame allocation ------------------------------------------------
    // Rounds of: color; else relieve(): rematerialize values or (spill-frame units) move one to a typed [rsp + disp] slot
    // (spill everywhere: a reload before every use, a store after every definition, each through a fresh
    // short-lived temporary). The frame (callee-saved pushes actually used, xmm6..15 saves, scratch) is
    // derived from the final coloring.
    // Scratch bytes the frame may carry: auto K (a multiple of 8; the 0 / 8 alignment pad is not scratch)
    // or the declared explicit scratch.
    // A large function shares its slots after the coloring (share_slots); until then it may hand out more of them.
    uint32_t scratch_limit() const { return large_ ? 4 * A.max_scratch : A.max_scratch; }

    bool allocate() {
        for (int round = 0; round < (A.spill ? 2048 : 96); ++round) {
            dce();
            build();
            if (color_all(false) || color_all(true)) {
                ra_summary = std::format("{} GPR + {} YMM vregs, {} copies coalesced, {} remat splits, ", nv_[0], nv_[1], coalesced_, remat_splits);
                if (!A.spill) {
                    ra_summary += "0 stack spills";
                    return true;
                }
                if (large_) share_slots();
                finish_frame();
                ra_summary += std::format("{} stack spills ({} B spill slots); frame: {} callee-saved pushes, {} xmm saves, sub rsp, {}", spills,
                                          slot_bytes, std::popcount(save_gprs), std::popcount(save_xmms), frame_bytes);
                return true;
            }
            if (!A.spill) {
                if (relieve()) continue;
                fail(std::format("wave.ra: register pressure exceeds the declared Win64 volatile file ({} GPR + {} YMM) "
                                 "with zero spills and no rematerializable value left",
                                 std::popcount(A.gprs), std::popcount(A.vecs)));
            }
            // a value no register can hold goes to memory first; then whatever costs least (relieve), and the
            // longest-range value as the last resort
            if (spill_one(true) || relieve() || spill_one(false)) continue;
            fail(std::format("wave.ra: register pressure exceeds the declared register file ({} GPR + {} YMM incl. callee-saved) "
                             "and no spillable or rematerializable value is left",
                             std::popcount(A.gprs), std::popcount(A.vecs)));
        }
        fail(A.spill ? "wave.ra: spill-frame allocation did not converge" : "wave.ra: allocation did not converge");
        return false;
    }

    // Loop-weighted instruction count of the allocated code (coalesced copies are free, frame memory costs extra).
    double weighted_cost() const {
        const std::vector<double> freq = frequencies();
        double cost = 12.0 * spills;  // every slot: frame bytes, store-forwarded data
        for (size_t i = 0; i < L.code.size(); ++i) {
            const MInst& m = L.code[i];
            if (m.op == MOp::Label || m.op == MOp::LoopMark || m.op == MOp::Entry) continue;
            if ((m.op == MOp::Mov || m.op == MOp::VCopy) && phys[size_t(m.def)] == phys[size_t(m.u[0])]) continue;
            const bool slot = m.op == MOp::SpillStore || m.op == MOp::SpillLoad;
            cost += freq[i] * (slot ? 2.0 : m.has_mem ? 1.5 : 1.0);  // an immutable KernelCtx reload beats frame traffic
        }
        return cost;
    }

    bool spill_one(bool forced_only) {
        const int c = failed_class_ < 0 ? 0 : failed_class_;
        const uint32_t avail = c ? A.vecs : A.gprs;
        std::vector<int> occ(L.vregs.size(), 0);
        for (const MInst& m : L.code) {
            for_uses(m, [&](int v) { ++occ[size_t(v)]; });
            for_defs(m, [&](int v) { ++occ[size_t(v)]; });
        }
        std::vector<char> extra(L.vregs.size(), 0);  // written as a side effect (division scratch): never spilled
        for (const MInst& m : L.code) {
            for (int x : m.defs_extra) extra[size_t(x)] = 1;
        }
        int best = -1;
        double best_score = -1;
        bool best_forced = false;
        for (size_t v = 0; v < L.vregs.size(); ++v) {
            const VReg& r = L.vregs[v];
            if (local_.size() <= v || local_[v] < 0 || cls(int(v)) != c || r.fixed >= 0 || r.no_spill || extra[v]) continue;
            // a value no register can hold (e.g. a 256-bit value live across a call) must live in memory
            const bool forced = (avail & ~(uint32_t(r.forbid) | uint32_t(cross_[v]))) == 0;
            const double score = double(range_len_[v]) / double(1 + occ[v]) * (r.counter ? 1e-6 : 1.0);
            if ((forced && !best_forced) || ((forced == best_forced) && score > best_score)) {
                best = int(v);
                best_score = score;
                best_forced = forced;
            }
        }
        if (best < 0 || (forced_only && !best_forced)) return false;
        spill_vreg(best);
        return true;
    }

    static bool compares(const MInst& m) {
        return m.op == MOp::Jcc || m.op == MOp::TestRR || m.op == MOp::CmpRR || (m.op == MOp::AluI && m.sub == 7);
    }

    void spill_vreg(int v) {
        const VReg o = L.vregs[size_t(v)];
        const uint8_t kind = !o.vec ? 0 : o.narrow ? 1 : o.zmm ? 3 : 2;
        const uint32_t size = kind == 3 ? 64u : kind == 2 ? 32u : 8u;
        const uint32_t off = (slot_bytes + size - 1) / size * size;
        slot_bytes = off + size;
        const uint32_t need = (slot_bytes + 7u) & ~7u;
        if (need > scratch_limit()) {
            fail(std::format("wave.ra: {} B of spill slots exceed abi.spill_frame {}={} (raise it or lower the register pressure)", need,
                             A.spill_auto ? "max_scratch" : "scratch", A.max_scratch));
        }
        std::vector<MInst> out;
        out.reserve(L.code.size() + 16);
        int run = -1;  // the reload shared by a run of compares and branches (a wave.switch dispatch chain)
        for (MInst& m : L.code) {
            bool used = false;
            for_uses(m, [&](int x) { used |= x == v; });
            const bool defd = m.def == v || m.clob == v;
            if (!used && !defd) {
                if (!compares(m)) run = -1;
                out.push_back(std::move(m));
                continue;
            }
            const bool share = run >= 0 && used && !defd;
            if (!share) {
                L.vregs.push_back(VReg{o.vec});
                L.vregs.back().narrow = o.narrow;
                L.vregs.back().zmm = o.zmm;
                L.vregs.back().forbid = o.forbid;
                L.vregs.back().no_spill = true;
            }
            const int t = share ? run : int(L.vregs.size() - 1);
            run = used && !defd && compares(m) ? t : -1;
            const int prov = m.prov, loop = m.loop;
            if (used && !share) {
                MInst ld{.op = MOp::SpillLoad, .def = t, .imm = int64_t(off), .sub = kind};
                ld.prov = prov;
                ld.loop = loop;
                out.push_back(std::move(ld));
            }
            if (m.def == v) m.def = t;
            if (m.clob == v) m.clob = t;
            for (int& x : m.u) {
                if (x == v) x = t;
            }
            for (int& x : m.ex) {
                if (x == v) x = t;
            }
            if (m.has_mem) {
                if (m.m.base == v) m.m.base = t;
                if (m.m.index == v) m.m.index = t;
            }
            out.push_back(std::move(m));
            if (defd) {
                MInst st{.op = MOp::SpillStore, .imm = int64_t(off), .sub = kind};
                st.u[0] = t;
                st.prov = prov;
                st.loop = loop;
                out.push_back(std::move(st));
            }
        }
        L.code = std::move(out);
        ++spills;
    }

    // Slots of values that are never live together get the same place: backward liveness over the slots, then the lowest
    // free offset for each, vectors first.
    void share_slots() {
        std::map<int64_t, uint32_t> size;
        for (const MInst& m : L.code) {
            if (m.op == MOp::SpillLoad || m.op == MOp::SpillStore) size[m.imm] = m.sub == 3 ? 64u : m.sub == 2 ? 32u : 8u;
        }
        std::map<int64_t, std::set<int64_t>> clash;
        std::map<int, std::set<int64_t>> at;  // live slots at every label
        for (bool changed = true; changed;) {
            changed = false;
            std::set<int64_t> live;
            for (size_t i = L.code.size(); i-- > 0;) {
                const MInst& m = L.code[i];
                if (m.op == MOp::Ret || m.op == MOp::Jmp) live.clear();
                if (m.op == MOp::Jmp || m.op == MOp::Jcc || m.op == MOp::DivGuard) live.insert(at[m.label].begin(), at[m.label].end());
                if (m.op == MOp::Label && at[m.label] != live) {
                    at[m.label] = live;
                    changed = true;
                }
                if (m.op == MOp::SpillLoad) live.insert(m.imm);
                if (m.op == MOp::SpillStore) {
                    live.erase(m.imm);
                    for (const int64_t k : live) {
                        clash[k].insert(m.imm);
                        clash[m.imm].insert(k);
                    }
                }
            }
        }
        std::map<int64_t, int64_t> place;
        slot_bytes = 0;
        for (const uint32_t bytes : {32u, 8u}) {
            for (const auto& [slot, n] : size) {
                if (n != bytes) continue;
                int64_t to = 0;
                const auto taken = [&](int64_t k) {
                    const auto it = place.find(k);
                    return it != place.end() && it->second < to + int64_t(n) && to < it->second + int64_t(size[k]);
                };
                while (std::ranges::any_of(clash[slot], taken)) to += n;
                place[slot] = to;
                slot_bytes = std::max(slot_bytes, uint32_t(to) + n);
            }
        }
        for (MInst& m : L.code) {
            if (m.op == MOp::SpillLoad || m.op == MOp::SpillStore) m.imm = place[m.imm];
        }
        if (slot_bytes > A.max_scratch) {
            fail(std::format("wave.ra: {} B of spill slots exceed abi.spill_frame {}={} (raise it or lower the register pressure)", slot_bytes,
                             A.spill_auto ? "max_scratch" : "scratch", A.max_scratch));
        }
    }

    // Canonical frame of the final coloring (jot_tcb.hpp verify_spill_frame):
    //   auto      P = used callee-saved GPRs, X = used xmm6..15, scratch = spill slots (8-byte rounded)
    //   explicit  exactly the declared save_gpr / save_xmm / scratch
    //   frame = 16X + scratch + pad with pad = (8 + 8P + scratch) % 16 (spill_frame_bytes), or 0 without xmm
    //   saves and scratch -- then 8 when a call needs (8 + 8P + frame) % 16 == 0 at the call site (P even).
    void finish_frame() {
        uint16_t used_g = 0, used_v = 0;
        for (size_t v = 0; v < L.vregs.size(); ++v) {
            if (local_.size() <= v || local_[v] < 0 || phys[v] < 0) continue;
            if (cls(int(v))) used_v |= uint16_t(1u << phys[v]);
            else used_g |= uint16_t(1u << phys[v]);
        }
        has_call = std::any_of(L.code.begin(), L.code.end(), [](const MInst& m) { return m.op == MOp::Call || m.op == MOp::CapCall; });
        const uint32_t slots = (slot_bytes + 7u) & ~7u;
        if (A.spill_auto) {
            save_gprs = uint16_t(used_g & kSpillSavableGprs);
            save_xmms = uint16_t(used_v & kNonvolatileVecs);
            scratch = A.local_bytes + slots;  // Phase 4.3: local area [16X, 16X + L), spill slots above it
        } else {
            if (A.local_bytes != 0) fail("local.buf requires abi.spill_frame(auto, max_scratch=K)");
            save_gprs = A.save_gprs;
            save_xmms = A.save_xmms;
            scratch = A.max_scratch;
        }
        const unsigned P = unsigned(std::popcount(save_gprs)), X = unsigned(std::popcount(save_xmms));
        if (X == 0 && scratch == 0) frame_bytes = (A.spill_auto && has_call && P % 2 == 0) ? 8u : 0u;
        else frame_bytes = spill_frame_bytes(save_gprs, save_xmms, scratch);
        if (frame_bytes > kSpillMaxFrame) fail(std::format("wave.ra: frame of {} B exceeds {} B", frame_bytes, kSpillMaxFrame));
        if (has_call && (8u + 8u * P + frame_bytes) % 16u != 0) {
            fail("call.direct needs rsp 16-byte aligned at the call site: the explicit abi.spill_frame saves an even number of "
                 "GPRs with no xmm saves and no scratch (use abi.spill_frame(auto, ..))");
        }
    }

    // ---- rematerialization splitting ------------------------------------------------------
    // Emits the remat definition of `kind` into a fresh vreg (inserted at `pos`).
    // `o` is a copy: every vr() below grows L.vregs, which would invalidate a
    // reference into the old allocation (read again for provenance after it).
    size_t inserted_ = 0;  // instructions added by the last remat_at()
    int remat_at(std::vector<MInst>& code, size_t pos, int src, int loop, int prov) {
        const VReg o = L.vregs[size_t(src)];
        std::vector<MInst> seq;
        auto vr = [&](bool vec) {
            L.vregs.push_back(VReg{vec});
            L.vregs.back().narrow = o.narrow;
            L.vregs.back().forbid = o.forbid;
            L.vregs.back().remat = o.remat;
            L.vregs.back().off = o.off;
            L.vregs.back().imm = o.imm;
            L.vregs.back().counter = o.counter;
            return int(L.vregs.size() - 1);
        };
        int nv = -1;
        switch (o.remat) {
            case Remat::CtxQword: {
                nv = vr(false);
                MInst m{.op = MOp::LoadQ, .def = nv};
                m.has_mem = true;
                m.m = MMem{L.ctx, -1, 1, o.off};
                seq.push_back(m);
                break;
            }
            case Remat::CtxF32: {
                nv = vr(true);
                MInst m{.op = MOp::VLoadSS, .def = nv};
                m.has_mem = true;
                m.m = MMem{L.ctx, -1, 1, o.off};
                seq.push_back(m);
                break;
            }
            case Remat::CtxBcast: {
                nv = vr(true);
                L.vregs[size_t(nv)].zmm = o.zmm;
                MInst m{.op = MOp::VBcastMem, .def = nv, .zmm = o.zmm};
                m.has_mem = true;
                m.m = MMem{L.ctx, -1, 1, o.off};
                seq.push_back(m);
                break;
            }
            case Remat::CtxF64: {
                nv = vr(true);
                MInst m{.op = MOp::VLoadSD, .def = nv};
                m.has_mem = true;
                m.m = MMem{L.ctx, -1, 1, o.off};
                seq.push_back(m);
                break;
            }
            case Remat::CtxBcastSD: {
                nv = vr(true);
                L.vregs[size_t(nv)].zmm = o.zmm;
                MInst m{.op = MOp::VBcastMemSD, .def = nv, .zmm = o.zmm};
                m.has_mem = true;
                m.m = MMem{L.ctx, -1, 1, o.off};
                seq.push_back(m);
                break;
            }
            case Remat::Imm: {
                nv = vr(false);
                seq.push_back(MInst{.op = MOp::MovImm, .def = nv, .imm = o.imm});
                break;
            }
            case Remat::Iota:
            case Remat::Iota4: {
                int base = L.rodata;
                if (base < 0) {
                    L.vregs.push_back(VReg{false});
                    L.vregs.back().remat = Remat::CtxQword;
                    base = int(L.vregs.size() - 1);
                    MInst lq{.op = MOp::LoadQ, .def = base};
                    lq.has_mem = true;
                    lq.m = MMem{L.ctx, -1, 1, 0};
                    seq.push_back(lq);
                }
                nv = vr(true);
                MInst m{.op = o.remat == Remat::Iota4 ? MOp::VPMovSxDQ : MOp::VLoadDQ, .def = nv};
                m.has_mem = true;
                m.m = MMem{base, -1, 1, abi::kIotaOffset};
                seq.push_back(m);
                break;
            }
            case Remat::VZero: {
                nv = vr(true);
                seq.push_back(MInst{.op = MOp::VZero, .def = nv});
                break;
            }
            case Remat::ImmBcast: {
                L.vregs.push_back(VReg{false});
                const int g = int(L.vregs.size() - 1);
                seq.push_back(MInst{.op = MOp::MovImm, .def = g, .imm = o.imm});
                L.vregs.push_back(VReg{true});
                MInst m{.op = MOp::VMovD, .def = int(L.vregs.size() - 1)};
                m.u[0] = g;
                seq.push_back(m);
                nv = vr(true);
                MInst b{.op = MOp::VBcastReg, .def = nv};
                b.u[0] = m.def;
                seq.push_back(b);
                break;
            }
            case Remat::ImmF32:
            case Remat::ImmF64: {
                L.vregs.push_back(VReg{false});
                const int g = int(L.vregs.size() - 1);
                seq.push_back(MInst{.op = MOp::MovImm, .def = g, .imm = o.imm});
                nv = vr(true);
                MInst m{.op = o.remat == Remat::ImmF64 ? MOp::VMovQ : MOp::VMovD, .def = nv};
                m.u[0] = g;
                seq.push_back(m);
                break;
            }
            case Remat::None: fail("internal: remat of a non-rematerializable value");
        }
        const int p = L.add_prov(std::format("remat: {} (re-derived from immutable {}; zero stack spills)",
                                             L.prov[size_t(prov)].l2.substr(0, 60),
                                             o.remat == Remat::Imm || o.remat >= Remat::VZero ? "immediate" : (o.remat == Remat::Iota || o.remat == Remat::Iota4) ? "rodata.lane_iota" : "KernelCtx"),
                                 L.prov[size_t(prov)].l0);
        for (MInst& m : seq) {
            m.prov = p;
            m.loop = loop;
        }
        code.insert(code.begin() + std::ptrdiff_t(pos), seq.begin(), seq.end());
        inserted_ = seq.size();
        return nv;
    }

    // One way to shorten a live range. group 0: spill to a slot ; 1: one remat per innermost loop, every other use its
    // own ; 2: one remat per use (a scalar FP parameter folds into its user's memory operand) ; 3: one remat per loop.
    struct Relief {
        int v = -1, group = 0;
        double cost = 0;
        std::vector<std::pair<int, int>> also{};  // further (value, group) splits applied together with this one
    };

    // Estimated executions of every instruction: 8^(number of loops around it; a loop spans label .. back edge).
    std::vector<double> frequencies() const {
        const std::vector<MInst>& code = L.code;
        std::map<int, size_t> at;
        for (size_t i = 0; i < code.size(); ++i) {
            if (code[i].op == MOp::Label) at[code[i].label] = i;
        }
        std::vector<double> f(code.size(), 1.0);
        for (size_t i = 0; i < code.size(); ++i) {
            if (code[i].op != MOp::Jcc) continue;
            const auto it = at.find(code[i].label);
            if (it == at.end() || it->second > i) continue;
            for (size_t k = it->second; k <= i; ++k) f[k] *= 8.0;
        }
        return f;
    }
    bool innermost(int loop) const {
        return loop >= 0 && std::none_of(L.loops.begin(), L.loops.end(), [&](const MLoop& l) { return l.parent == loop; });
    }
    // The loop in whose preheader a use inside `loop` shares its remat (-1: the use gets its own).
    int shared_loop(int loop, int def_loop, int group) const {
        if (loop < 0 || loop == def_loop || group == 2) return -1;
        return group == 3 || innermost(loop) ? loop : -1;
    }
    size_t loop_mark(int loop) const {
        for (size_t i = 0; i < L.code.size(); ++i) {
            if (L.code[i].op == MOp::LoopMark && L.code[i].imm == loop) return i;
        }
        fail("internal: loop mark missing");
        return 0;
    }
    // vmulss x, a, s  ->  vmulss x, a, dword [ctx + off]: the reload costs no register and no extra instruction.
    bool foldable(const MInst& m, int v) const {
        const Remat rk = L.vregs[size_t(v)].remat;
        if ((rk != Remat::CtxF32 && rk != Remat::CtxF64) || m.has_mem || m.def == v) return false;
        if (m.op == MOp::VBinSS) return m.u[0] != m.u[1] && (m.u[1] == v || (m.u[0] == v && (m.sub == 0x58 || m.sub == 0x59)));
        return m.op == MOp::VFma && !m.l && m.u[0] != m.u[1] && (m.u[0] == v || m.u[1] == v);
    }

    std::vector<Relief> reliefs() const {
        const std::vector<MInst>& code = L.code;
        const std::vector<double> freq = frequencies();
        const size_t nv = L.vregs.size();
        struct Info {
            std::vector<size_t> uses;
            size_t def = SIZE_MAX;
            int defs = 0;
            double def_cost = 0;
            bool extra = false;
        };
        std::vector<Info> info(nv);
        for (size_t i = 0; i < code.size(); ++i) {
            for_uses(code[i], [&](int v) {
                auto& u = info[size_t(v)].uses;
                if (u.empty() || u.back() != i) u.push_back(i);
            });
            for_defs(code[i], [&](int v) {
                Info& f = info[size_t(v)];
                f.def = i;
                ++f.defs;
                f.def_cost += freq[i];
            });
            for (int v : code[i].defs_extra) info[size_t(v)].extra = true;
        }
        std::vector<Relief> out;
        for (size_t v = 0; v < nv && v < local_.size(); ++v) {
            const VReg& r = L.vregs[v];
            const Info& f = info[v];
            if (local_[v] < 0 || cls(int(v)) != failed_class_ || r.fixed >= 0 || f.uses.empty()) continue;
            const bool ctx_kind = r.remat == Remat::CtxQword || r.remat == Remat::CtxF32 || r.remat == Remat::CtxBcast ||
                                  r.remat == Remat::CtxF64 || r.remat == Remat::CtxBcastSD;
            if (r.remat != Remat::None && r.level < 2 && f.defs == 1 && !code[f.def].rmw && !(ctx_kind && L.ctx < 0)) {
                for (int group : {1, 3, 2}) {
                    if (group != 2 && r.level >= 1) continue;
                    double cost = -0.5 * freq[f.def];  // the original definition becomes dead
                    std::set<int> shared;
                    for (size_t u : f.uses) {
                        const int l = shared_loop(code[u].loop, code[f.def].loop, group);
                        if (l < 0) cost += freq[u] * (foldable(code[u], int(v)) ? 0.5 : 1.0) + 0.01;
                        else if (shared.insert(l).second) cost += freq[loop_mark(l)] + 0.01;
                    }
                    if (group != 2 && shared.empty()) continue;  // identical to one remat per use
                    out.push_back(Relief{int(v), group, std::max(cost, 0.01)});
                }
            }
            // the KernelCtx pointer stays in a register: from a slot every parameter re-read would take two loads
            const bool pointer = int(v) == L.ctx && strategy_ != Strategy::Range;
            if (A.spill && !r.no_spill && !r.counter && !f.extra && !pointer) {
                const uint32_t size = !r.vec || r.narrow ? 8u : r.zmm ? 64u : 32u;
                if ((slot_bytes + size - 1) / size * size + size > scratch_limit()) continue;
                double cost = f.def_cost;
                for (size_t u : f.uses) cost += freq[u];
                if (large_ && size == 32u) cost *= 4.0;  // its vectors stay in registers, its scalars go to memory
                out.push_back(Relief{int(v), 0, 2.0 * cost + 4.0});  // stores and a frame slot: dearer than a re-derivation
            }
        }
        // Re-reading one KernelCtx value frees its register but keeps the KernelCtx pointer live instead: the gain only
        // shows once several values give theirs up together. Offer the k cheapest as one candidate
        // (once with preheader remats, which stay live across a loop, once with a remat at every use, which do not).
        const size_t singles = out.size();
        for (const int shared : {1, 2}) {
            std::map<int, Relief> per_value;
            for (size_t q = 0; q < singles; ++q) {
                const Relief& r = out[q];
                if (r.group == 0 || (shared == 2 && r.group != 2) || L.vregs[size_t(r.v)].remat != Remat::CtxQword) continue;
                const auto [it, fresh] = per_value.emplace(r.v, r);
                if (!fresh && r.cost < it->second.cost) it->second = r;
            }
            std::vector<Relief> ctx;
            for (const auto& [v, r] : per_value) ctx.push_back(r);
            if (ctx.size() >= 2) bundles_ = true;
            if (strategy_ != Strategy::Bundle) break;
            std::stable_sort(ctx.begin(), ctx.end(), [](const Relief& a, const Relief& b) { return a.cost < b.cost; });
            for (size_t k = 2; k <= std::min<size_t>(ctx.size(), 7); ++k) {
                Relief r = ctx[0];
                for (size_t n = 1; n < k; ++n) {
                    r.cost += ctx[n].cost;
                    r.also.emplace_back(ctx[n].v, ctx[n].group);
                }
                out.push_back(std::move(r));
            }
        }
        std::stable_sort(out.begin(), out.end(), [](const Relief& a, const Relief& b) { return a.cost < b.cost; });
        return out;
    }
    bool apply(const Relief& r) {
        if (r.group == 0) {
            spill_vreg(r.v);
            return true;
        }
        bool any = split(r.v, r.group);
        for (const auto& [v, group] : r.also) any = split(v, group) || any;
        return any;
    }

    // Cost-based choice. The cheapest single relief that makes the graph colorable wins; when none does, the one that
    // removes most excess register pressure per unit of cost is applied and the caller iterates.
    // Single: one value at a time. Bundle: also several KernelCtx values at once. Range: longest live range first, never
    // trading cost against pressure.
    enum class Strategy : uint8_t { Single, Bundle, Range };
    Strategy strategy_ = Strategy::Single;
    mutable bool bundles_ = false;  // the unit has values a Bundle attempt could treat differently
    // A function with more values of one class than this is allocated with one strategy, relieve() takes several values per
    // round, and values that never live at the same time share a slot.
    static constexpr int kLarge = 448;
    bool large_ = false;
    static constexpr size_t kProbes = 8;  // relieve(): candidates evaluated on the rewritten code (dce + build), per round

    // What a relief is expected to gain, read off the live sets of the current code: the excess pressure its class loses and
    // the interference edges that go away. relieve() ranks every candidate by it and rewrites the code only for the best few.
    struct Gain {
        long excess = 0, edges = 0;
    };
    class Forecast {
    public:
        explicit Forecast(const Allocator& ra) : R(ra), c_(size_t(ra.failed_class_)), code_(ra.L.code) {
            const size_t n = code_.size();
            const uint32_t file = c_ ? R.A.vecs : R.A.gprs;
            regs_ = std::popcount(file);
            keep_ = std::popcount(file & ~(c_ ? 0x003Fu : uint32_t(kVolatileGprs)));
            in_.resize(n);
            across_.assign(n, 0);
            drop_.assign(n, 0);
            base_.assign(n, 0);
            range_.resize(size_t(R.nv_[c_]));
            uses_.resize(range_.size());
            defs_.resize(range_.size());
            for (size_t i = 0; i < n; ++i) {
                const MInst& m = code_[i];
                in_[i] = R.live_[c_][i].count();
                R.live_[c_][i].each([&](int k) { range_[size_t(k)].push_back(int(i)); });
                R.for_uses(m, [&](int v) { note(uses_, v, i); });
                R.for_defs(m, [&](int v) { note(defs_, v, i); });
            }
            for (size_t i = 0; i < n; ++i) {
                const MInst& m = code_[i];
                if ((m.op == MOp::Call || m.op == MOp::CapCall) && i + 1 < n) {
                    across_[i] = in_[i + 1] - (m.def >= 0 && R.cls(m.def) == int(c_) && live(m.def, i + 1) ? 1 : 0);
                }
            }
        }

        Gain operator()(const Relief& r, bool edges) {
            Gain g;
            split(r.v, r.group, g, edges);
            for (const auto& [v, group] : r.also) split(v, group, g, edges);
            for (const int i : touched_) {
                const size_t p = size_t(i);
                const int d = drop_[p] - base_[p];
                g.excess += over(in_[p], regs_) - over(in_[p] - d, regs_);
                if (across_[p] != 0) g.excess += over(across_[p], keep_) - over(across_[p] - d, keep_);
                drop_[p] = base_[p] = 0;
            }
            touched_.clear();
            return g;
        }

    private:
        const Allocator& R;
        size_t c_;
        const std::vector<MInst>& code_;
        int regs_ = 0, keep_ = 0;
        std::vector<int> in_, across_;               // live values before every instruction, across every call
        std::vector<std::vector<int>> range_, uses_, defs_;  // per value, ascending
        std::vector<int> drop_, base_, touched_;     // values leaving an instruction, the base pointer joining it

        static long over(int n, int k) { return std::max(0, n - k); }
        bool live(int v, size_t i) const { return R.live_[size_t(R.cls(v))][i].test(R.local_[size_t(v)]); }
        void note(std::vector<std::vector<int>>& at, int v, size_t i) {
            if (R.cls(v) != int(c_)) return;
            auto& l = at[size_t(R.local_[size_t(v)])];
            if (l.empty() || l.back() != int(i)) l.push_back(int(i));
        }

        void split(int v, int group, Gain& g, bool edges) {
            const size_t k = size_t(R.local_[size_t(v)]);
            const std::vector<int>& uses = uses_[k];
            const VReg& o = R.L.vregs[size_t(v)];
            long fresh = 0;  // interference edges of the temporaries
            // the loops that share one copy, and the uses that take their own
            std::map<int, NodeSet> shared;
            std::vector<std::pair<int, int>> own;  // [first, last] use: a dispatch chain of compares shares its copy
            const int def_loop = defs_[k].empty() ? -1 : code_[size_t(defs_[k].front())].loop;
            for (const int u : uses) {
                const int l = group == 0 ? -1 : R.shared_loop(code_[size_t(u)].loop, def_loop, group);
                if (l >= 0) shared.emplace(l, NodeSet{});
                else if (group != 0 && R.foldable(code_[size_t(u)], v)) continue;
                else if (!own.empty() && std::all_of(code_.begin() + own.back().second, code_.begin() + u + (group == 0 ? 1 : 0), compares)) own.back().second = u;
                else own.emplace_back(u, u);
            }
            int base = -1;
            if (group != 0 && c_ == 0) {
                if (o.remat == Remat::Iota || o.remat == Remat::Iota4) base = R.L.rodata >= 0 ? R.L.rodata : R.L.ctx;
                else if (o.remat != Remat::Imm && o.remat < Remat::VZero) base = R.L.ctx;
            }
            const bool pointer = base >= 0 && size_t(base) < R.local_.size() && R.local_[size_t(base)] >= 0;
            auto at = own.begin();
            for (const int i : range_[k]) {
                int l = code_[size_t(i)].loop;
                while (l >= 0 && !shared.contains(l)) l = R.L.loops[size_t(l)].parent;
                if (l >= 0) {
                    if (edges) shared[l] |= R.live_[c_][size_t(i)];
                    continue;  // its copy lives here instead
                }
                while (at != own.end() && at->second < i) ++at;
                if (at != own.end() && at->first <= i) continue;
                if (drop_[size_t(i)]++ == 0) touched_.push_back(i);
                if (base >= 0 && !(pointer && live(base, size_t(i)))) base_[size_t(i)] = 1;
            }
            for (const auto& [first, last] : own) {
                g.excess -= over(in_[size_t(first)] - 1, regs_);  // the reload in front of the use
                if (!edges) continue;
                NodeSet seen = R.live_[c_][size_t(first)];
                for (int i = first + 1; i <= last; ++i) seen |= R.live_[c_][size_t(i)];
                if (group == 0 && std::ranges::binary_search(defs_[k], last) && size_t(last) + 1 < in_.size()) seen |= R.live_[c_][size_t(last) + 1];
                fresh += seen.count() - 1;
            }
            for (const auto& [l, seen] : shared) {
                const size_t mark = R.loop_mark(l);
                g.excess -= over(in_[mark] - 1, regs_);
                if (edges) fresh += std::max(0, seen.count() - 1);
            }
            if (group == 0) {
                for (const int d : defs_[k]) {
                    if (size_t(d) + 1 >= in_.size()) continue;
                    g.excess -= over(in_[size_t(d) + 1], regs_);  // the store behind the definition
                    if (edges && !std::ranges::binary_search(uses, d)) fresh += in_[size_t(d) + 1] - 1;
                }
            }
            if (edges) g.edges += 2 * (R.adj_[c_][k].count() - fresh);
        }
    };
    bool relieve() {
        if (failed_class_ < 0) return false;
        std::vector<Relief> cand = reliefs();
        if (strategy_ == Strategy::Range) {
            std::erase_if(cand, [](const Relief& r) { return r.group == 3; });
            std::stable_sort(cand.begin(), cand.end(), [&](const Relief& a, const Relief& b) {
                const int la = L.vregs[size_t(a.v)].level, lb = L.vregs[size_t(b.v)].level;
                if (la != lb) return la < lb;
                if (a.v != b.v && range_len_[size_t(a.v)] != range_len_[size_t(b.v)]) return range_len_[size_t(a.v)] > range_len_[size_t(b.v)];
                return a.v != b.v ? a.v < b.v : a.group < b.group;
            });
        }
        const size_t c = size_t(failed_class_);
        const long excess0 = excess_[c];
        const std::vector<MInst> code0 = L.code;
        const std::vector<VReg> vregs0 = L.vregs;
        const size_t prov0 = L.prov.size();
        const int splits0 = remat_splits, spills0 = spills, failed0 = failed_class_;
        const uint32_t slots0 = slot_bytes;
        auto restore = [&] {
            L.code = code0;
            L.vregs = vregs0;
            L.prov.resize(prov0);
            remat_splits = splits0;
            spills = spills0;
            slot_bytes = slots0;
            failed_class_ = failed0;
        };
        // Rank every candidate by its forecast. Rewritten and colored are only the cheapest ones that are expected to bring the
        // pressure down to the register file and that break the clique in the way.
        struct Scored {
            double score = 0;
            long gain = 0;
            const Relief* r = nullptr;
        };
        std::vector<Scored> scored;
        std::vector<const Relief*> probes;
        {
            const auto breaks = [&](int v) { return obstacle_.empty() || obstacle_[size_t(v)] != 0; };
            Forecast forecast(*this);
            for (const Relief& r : cand) {
                const Gain g = forecast(r, excess0 == 0);
                const long gain = excess0 > 0 ? g.excess : g.edges;
                if (gain > 0) scored.push_back({double(gain) / r.cost, gain, &r});
                if (probes.size() < kProbes && excess_[1 - c] == 0 && g.excess >= excess0 &&
                    (breaks(r.v) || std::ranges::any_of(r.also, [&](const auto& q) { return breaks(q.first); }))) {
                    probes.push_back(&r);
                }
            }
        }
        std::stable_sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b) { return a.score > b.score; });
        for (const Relief* r : probes) {
            if (apply(*r)) {
                dce();
                build();
                probing_ = true;
                const bool ok = excess_[0] == 0 && excess_[1] == 0 && (color_all(false) || color_all(true));
                probing_ = false;
                if (ok) return true;
            }
            restore();
        }
        if (large_ && excess0 > 0 && !scored.empty() && strategy_ != Strategy::Range) {
            // the best values of this round together, up to a quarter of the excess pressure
            std::set<int> done;
            long gain = 0;
            for (const Scored& k : scored) {
                if (!done.empty() && gain * 4 >= excess0) break;
                if (done.insert(k.r->v).second && apply(*k.r)) gain += k.gain;
            }
            return true;
        }
        if (strategy_ != Strategy::Range) {
            for (const Scored& s : scored) {
                if (apply(*s.r)) return true;
                restore();
            }
        }
        for (const Relief& r : cand) {
            if (apply(r)) return true;
            restore();
        }
        return false;
    }

    // A remat re-reads the KernelCtx (or rodata) base register. Its entry copy `base <- r9` is deleted by
    // dce() while nothing else reads it; restore it right after Entry before the first remat uses it.
    void ensure_base_def(int base, int fixed) {
        if (base < 0 || fixed < 0) return;
        for (const MInst& m : L.code) {
            if (m.def == base) return;
        }
        size_t at = 0;
        while (at < L.code.size() && L.code[at].op != MOp::Entry) ++at;
        if (at == L.code.size()) fail("internal: entry instruction missing");
        MInst m{.op = MOp::Mov, .def = base};
        m.u[0] = fixed;
        m.prov = L.code[at].prov;
        m.loop = L.code[at].loop;
        L.code.insert(L.code.begin() + std::ptrdiff_t(at + 1), m);
    }

    // Splits the live range of a rematerializable value (Relief::group 1 .. 3).
    bool split(int v, int group) {
        const int level = group == 2 ? 2 : 1;
        {
            const Remat rk = L.vregs[size_t(v)].remat;
            if (rk == Remat::Iota || rk == Remat::Iota4) {
                if (L.rodata >= 0) ensure_base_def(L.rodata, L.rodata_fixed);
                else ensure_base_def(L.ctx, L.ctx_fixed);
            } else if (rk != Remat::Imm && rk != Remat::None && rk < Remat::VZero) {
                ensure_base_def(L.ctx, L.ctx_fixed);
            }
        }
        std::vector<MInst>& code = L.code;
        // locate the (single) definition and the uses
        std::vector<size_t> uses;
        size_t def_pos = SIZE_MAX;
        for (size_t i = 0; i < code.size(); ++i) {
            bool u = false;
            for_uses(code[i], [&](int x) { u |= x == v; });
            if (u) uses.push_back(i);
            if (code[i].def == v && !code[i].rmw) def_pos = i;
        }
        if (uses.empty() || def_pos == SIZE_MAX) return false;
        for (size_t i = 0; i < code.size(); ++i) {
            if (code[i].def == v && code[i].rmw) return false;  // redefined (not a pure value)
        }
        // plan insertion points (positions refer to the current vector, processed descending)
        struct Plan {
            size_t pos;
            std::vector<size_t> users;
            int loop;
        };
        std::vector<Plan> plans;
        std::map<int, size_t> leaf_plan;
        for (size_t ui : uses) {
            const int lf = shared_loop(code[ui].loop, code[def_pos].loop, group);
            if (lf >= 0) {
                auto it = leaf_plan.find(lf);
                if (it == leaf_plan.end()) {
                    leaf_plan[lf] = plans.size();
                    plans.push_back(Plan{loop_mark(lf) + 1, {ui}, lf});
                } else {
                    plans[it->second].users.push_back(ui);
                }
            } else if (!plans.empty() && plans.back().pos == plans.back().users[0] &&
                       std::all_of(code.begin() + std::ptrdiff_t(plans.back().pos), code.begin() + std::ptrdiff_t(ui), compares)) {
                plans.back().users.push_back(ui);  // one remat per wave.switch dispatch chain
            } else {
                plans.push_back(Plan{ui, {ui}, code[ui].loop});
            }
        }
        // a split that only recreates the same live range buys nothing
        if (plans.size() == 1 && plans[0].pos == def_pos + 1) {
            L.vregs[size_t(v)].level = level;
            return false;
        }
        const int prov = code[def_pos].prov;
        std::sort(plans.begin(), plans.end(), [](const Plan& a, const Plan& b) { return a.pos > b.pos; });
        for (const Plan& p : plans) {
            if (p.users.size() == 1 && p.pos == p.users[0] && foldable(code[p.pos], v)) {
                MInst& m = code[p.pos];
                if (m.u[0] == v) std::swap(m.u[0], m.u[1]);
                m.u[1] = -1;
                m.has_mem = true;
                m.m = MMem{L.ctx, -1, 1, L.vregs[size_t(v)].off};
                continue;
            }
            // rename first (indices at/after p.pos shift once the remat is inserted)
            const int nv = remat_at(code, p.pos, v, p.loop, prov);
            const size_t shift = inserted_;
            for (size_t ui : p.users) {
                MInst& m = code[ui >= p.pos ? ui + shift : ui];
                for (int& x : m.u) {
                    if (x == v) x = nv;
                }
                if (m.has_mem) {
                    if (m.m.base == v) m.m.base = nv;
                    if (m.m.index == v) m.m.index = nv;
                }
                if (m.clob == v) m.clob = nv;
                for (int& x : m.ex) {
                    if (x == v) x = nv;
                }
            }
            L.vregs[size_t(nv)].level = level;
        }
        L.vregs[size_t(v)].level = level;
        ++remat_splits;
        return true;
    }
};

// =====================================================================================
// 4. emission
// =====================================================================================
struct AbiShape {
    abi::KernelAbi tag;
    std::string_view sig;   // parameter kinds -> result
    std::string_view regs;  // positional register binding
};

// Gated FFI shapes (src/jot_runtime_win64.hpp). A unit matching none of them still compiles
// and certifies (KernelAbi::WaveGeneric) but has no FFI ingress gate.
inline constexpr AbiShape kShapes[] = {
    {abi::KernelAbi::DotF32, "u64,f32*,f32*->f32", "p0=1,p1=2,p2=8,rodata=9"},
    {abi::KernelAbi::AxpyF32, "u64,f32*,f32*mut,f32->void", "p0=1,p1=2,p2=8,ctx=9"},
    {abi::KernelAbi::ClampSumF32, "u64,f32*,f32,f32->f32", "p0=1,p1=2,ctx=9"},
    {abi::KernelAbi::SpmvCsrF32, "u64,csr_ptr*,index<p4>*,f32*,f32*,f32*mut->void", "p0=1,p1=2,p2=8,ctx=9"},
};

inline abi::KernelAbi resolve_abi(const Program& P) {
    // Phase 2.2: spill-frame units and modules are only reachable through the generic gate (the gated
    // leaf ABIs reject any certificate with a frame, a call graph or more than one function).
    if (P.abi.spill || P.abi.call_graph || !P.fns.empty()) return abi::KernelAbi::WaveGeneric;
    // Phase 2.4: capability units are entered through ffi_call_wave_supervised (WaveGeneric) only.
    if (P.granted_caps != 0) return abi::KernelAbi::WaveGeneric;
    // Phase S2: only the generic gate provides KernelCtx::const_pool.
    if (P.consts) return abi::KernelAbi::WaveGeneric;
    std::string sig, regs;
    for (size_t i = 0; i < P.params.size(); ++i) {
        const WParam& w = P.params[i];
        if (i) sig += ',';
        if (w.k != WParam::K::Region) sig += ty_name(w.ty);
        else if (w.is_index) sig += std::format("index<p{}>*", w.index_domain);
        else if (w.type_text.find("csr_ptr<") != std::string::npos) sig += "csr_ptr*";
        else if (w.sdecl) sig += w.sdecl->name + "*" + (w.mut ? "mut" : "");
        else if (w.edecl) sig += w.edecl->name + "*" + (w.mut ? "mut" : "");
        else sig += std::string(ty_name(*w.elem)) + "*" + (w.mut ? "mut" : "");
    }
    sig += "->" + P.ret_type;
    for (size_t i = 0; i < P.params.size(); ++i) {
        if (P.params[i].in_reg >= 0) regs += std::format("{}p{}={}", regs.empty() ? "" : ",", i, P.params[i].in_reg);
    }
    if (P.abi.rodata_reg >= 0) regs += std::format("{}rodata={}", regs.empty() ? "" : ",", P.abi.rodata_reg);
    if (P.abi.ctx_reg >= 0) regs += std::format("{}ctx={}", regs.empty() ? "" : ",", P.abi.ctx_reg);
    for (const AbiShape& s : kShapes) {
        if (s.sig == sig && s.regs == regs) return s.tag;
    }
    return abi::KernelAbi::WaveGeneric;
}

inline const char* op_name(uint8_t opc, bool packed, bool dbl = false) {
    auto pick = [&](const char* ps, const char* ss, const char* pd, const char* sd) { return dbl ? (packed ? pd : sd) : (packed ? ps : ss); };
    switch (opc) {
        case 0x58: return pick("vaddps", "vaddss", "vaddpd", "vaddsd");
        case 0x59: return pick("vmulps", "vmulss", "vmulpd", "vmulsd");
        case 0x5C: return pick("vsubps", "vsubss", "vsubpd", "vsubsd");
        case 0x5D: return pick("vminps", "vminss", "vminpd", "vminsd");
        case 0x5E: return pick("vdivps", "vdivss", "vdivpd", "vdivsd");
        case 0x5F: return pick("vmaxps", "vmaxss", "vmaxpd", "vmaxsd");
        case 0x54: return dbl ? "vandpd" : "vandps";  // fabs: packed form (also on xmm scalars)
        case 0x57: return dbl ? "vxorpd" : "vxorps";  // fneg
        default: fail("internal: unknown FP opcode");
    }
}

inline const char* vpint_name(uint8_t map, uint8_t opc) {
    if (map == 2 && opc == 0x40) return "vpmulld";
    if (map == 1) {
        switch (opc) {
            case 0xFE: return "vpaddd";
            case 0xD4: return "vpaddq";
            case 0xFB: return "vpsubq";
            case 0xF5: return "vpmaddwd";
            case 0xFA: return "vpsubd";
            case 0xDB: return "vpand";
            case 0xEB: return "vpor";
            case 0xEF: return "vpxor";
            default: break;
        }
    }
    fail("internal: unknown SIMD integer opcode");
}

// Emits one function (the entry @unit or one @fn helper) into `b`. Leaf units (no abi.spill_frame) are
// emitted exactly as in Phase 2.1; spill-frame functions get the canonical prologue at Entry and the
// canonical epilogue at Ret (jot_tcb.hpp verify_spill_frame), [rsp + 16X + off] slot moves, direct calls
// to `fn_labels[callee]` and the TCB's guarded div / idiv idioms.
// Opt-B: post-allocation peepholes. Marks (never reorders) instructions over physical registers:
//   * flags liveness, so that emit_function may pick flag-writing short forms (xor r, r ; add for lea) where no reader is left;
//   * `test r, r` right behind the and / or / xor that already set the same flags, and a jmp to the next instruction;
//   * reloads of an immutable KernelCtx argument slot or of a spill slot a register still holds, within an extended
//     basic block (facts end at every label; a call ends those of the volatile registers).
inline void peephole(Lowerer& L, const Allocator& RA) {
    std::vector<MInst>& code = L.code;
    auto ph = [&](int v) { return RA.phys[size_t(v)]; };
    // ---- backward: flags. bit 0: CF is read later, bit 1: any other flag is ----------------------
    unsigned live = 0;
    for (size_t i = code.size(); i-- > 0;) {
        MInst& m = code[i];
        m.flags_dead = live == 0;
        switch (m.op) {
            case MOp::Label: case MOp::Jmp: case MOp::Ret: case MOp::Entry: case MOp::Call: case MOp::CapCall: case MOp::DivGuard:
            case MOp::CmpRR: case MOp::CmpMem: case MOp::TestRR: case MOp::Ucomis: case MOp::Shr: case MOp::Neg:
            case MOp::Imul: case MOp::ImulI: case MOp::ConstLoad: case MOp::MulHi: live = 0; break;
            case MOp::Alu: case MOp::AluI: live = m.sub == 2 || m.sub == 3 ? 3u : 0u; break;
            case MOp::ShiftI:
                if (m.imm != 0) live = 0;
                break;
            case MOp::Dec: case MOp::Inc: live &= 1u; break;
            case MOp::Jcc: case MOp::Setcc: case MOp::Cmov:
                switch (x64::Cond(m.sub)) {
                    case x64::Cond::B: case x64::Cond::AE: live |= 1u; break;
                    case x64::Cond::BE: case x64::Cond::A: live |= 3u; break;
                    default: live |= 2u; break;
                }
                break;
            default: break;
        }
    }
    // ---- forward: redundant instructions ----------------------------------------------------------
    struct Fact {
        int kind = -1;  // -1: none ; 0: KernelCtx argument slot (op tells the load form) ; 1: spill slot
        int op = 0;
        int64_t off = 0;
        int vreg = -1;
        bool operator==(const Fact& o) const { return kind == o.kind && op == o.op && off == o.off; }
    };
    std::array<std::array<Fact, 16>, 2> held{};
    auto cls = [&](int v) { return L.vregs[size_t(v)].vec ? size_t(1) : size_t(0); };
    const MInst* prev = nullptr;  // the previous encoded instruction of the straight-line run
    int cmp_at = -1;              // a `cmp r, imm` whose flags and operand still hold
    int zf_at = -1;               // an `and / or / xor r, ..` (64-bit) whose result and ZF / SF still hold
    for (size_t i = 0; i < code.size(); ++i) {
        MInst& m = code[i];
        if (m.op == MOp::Label) {
            held = {};
            prev = nullptr;
            cmp_at = zf_at = -1;
            continue;
        }
        // instructions that leave the flags alone in every encoding
        const bool neutral = m.op == MOp::Mov || (m.op == MOp::MovImm && m.imm != 0) || m.op == MOp::LoadQ || m.op == MOp::LoadD ||
                             m.op == MOp::LoadInt || m.op == MOp::Cmov || m.op == MOp::Setcc || m.op == MOp::SpillLoad ||
                             m.op == MOp::SpillStore || m.op == MOp::ShiftX || m.op == MOp::Jcc;
        // a repeated `cmp r, imm` with only flag-neutral instructions (mov / load / cmovcc / setcc) since the first one
        if (m.op == MOp::AluI && m.sub == 7 && !m.has_mem) {
            if (cmp_at >= 0) {
                const MInst& q = code[size_t(cmp_at)];
                if (q.imm == m.imm && q.l == m.l && ph(q.def >= 0 ? q.def : q.u[0]) == ph(m.def >= 0 ? m.def : m.u[0])) {
                    m.skip = true;
                    continue;
                }
            }
            cmp_at = int(i);
        } else if (cmp_at >= 0) {
            const MInst& q = code[size_t(cmp_at)];
            const int r = ph(q.def >= 0 ? q.def : q.u[0]);
            bool keep = neutral;
            RA.for_defs(m, [&](int d) { keep = keep && !(cls(d) == 0 && ph(d) == r); });
            if (!keep) cmp_at = -1;
        }
        if (m.op == MOp::Jmp) {
            size_t j = i + 1;
            while (j < code.size() && (code[j].op == MOp::LoopMark || (code[j].op == MOp::Label && code[j].label != m.label))) ++j;
            m.skip = j < code.size() && code[j].op == MOp::Label;
            prev = nullptr;
            continue;
        }
        // `test r, r` with only flag-neutral instructions since the and / or / xor that produced r
        if (m.op == MOp::TestRR && m.u[0] == m.u[1] && m.l && zf_at >= 0 && ph(code[size_t(zf_at)].def) == ph(m.u[0])) {
            m.skip = true;
            continue;
        }
        if ((m.op == MOp::Alu || m.op == MOp::AluI) && m.l && m.def >= 0 && (m.sub == 1 || m.sub == 4 || m.sub == 6)) {
            zf_at = int(i);
        } else if (zf_at >= 0) {
            const int r = ph(code[size_t(zf_at)].def);
            bool keep = neutral;
            RA.for_defs(m, [&](int d) { keep = keep && !(cls(d) == 0 && ph(d) == r); });
            if (!keep) zf_at = -1;
        }
        if (m.op == MOp::TestRR && prev && (prev->op == MOp::Alu || prev->op == MOp::AluI) && prev->l && prev->def >= 0 &&
            (prev->sub == 1 || prev->sub == 4 || prev->sub == 6) && ph(prev->def) == ph(m.u[0])) {
            m.skip = true;
            continue;
        }
        Fact f;
        if ((m.op == MOp::LoadQ || m.op == MOp::VLoadSS || m.op == MOp::VLoadSD) && L.ctx >= 0 && m.m.base == L.ctx && m.m.index < 0 &&
            abi::ctx_arg_index(m.m.disp, abi::kKernelCtxMaxArgs) >= 0) {
            f = Fact{0, int(m.op), m.m.disp, m.def};
        } else if (m.op == MOp::SpillLoad) {
            f = Fact{1, m.sub, m.imm, m.def};
        }
        if (f.kind >= 0 && !L.vregs[size_t(m.def)].counter) {
            const size_t c = cls(m.def);
            int src = -1;
            for (int r = 0; r < 16; ++r) {
                if (held[c][size_t(r)] == f && (src < 0 || r == ph(m.def))) src = r;
            }
            if (src == ph(m.def)) {
                m.skip = true;
                continue;
            }
            if (src >= 0) {  // a register-to-register copy instead of the reload
                const int from = held[c][size_t(src)].vreg;
                MInst mv{.op = c ? MOp::VCopy : MOp::Mov, .def = m.def, .prov = m.prov, .loop = m.loop, .zmm = c && (L.vregs[size_t(m.def)].zmm || L.vregs[size_t(from)].zmm), .flags_dead = m.flags_dead};
                mv.u[0] = from;
                m = std::move(mv);
            }
        }
        if (m.op == MOp::Mov || m.op == MOp::VCopy) {
            if (ph(m.def) == ph(m.u[0])) continue;  // not encoded
            f = held[cls(m.def)][size_t(ph(m.u[0]))];
            f.vreg = m.def;
        }
        RA.for_defs(m, [&](int d) { held[cls(d)][size_t(ph(d))] = Fact{}; });
        if (m.op == MOp::Call || m.op == MOp::CapCall || m.op == MOp::DivGuard) {
            for (int r : {0, 1, 2, 8, 9, 10, 11}) held[0][size_t(r)] = Fact{};
            held[1] = {};
        }
        if (f.kind >= 0) held[cls(m.def)][size_t(ph(m.def))] = f;
        if (m.op == MOp::SpillStore) {
            for (auto& file : held) {
                for (Fact& x : file) {
                    if (x.kind == 1 && x.off < m.imm + 64 && m.imm < x.off + 64) x = Fact{};
                }
            }
            held[cls(m.u[0])][size_t(ph(m.u[0]))] = Fact{1, m.sub, m.imm, m.u[0]};
        }
        prev = m.op == MOp::Jcc ? nullptr : &m;
    }
}

inline void emit_function(CodeBuffer& b, const Program& P, Lowerer& L, const Allocator& RA,
                          const std::vector<CodeBuffer::Label>& fn_labels, std::vector<RegimeLoop>& loops,
                          const CodeBuffer::Label* cap_gate = nullptr) {
    using namespace x64;
    peephole(L, RA);
    Asm a(b);
    std::vector<CodeBuffer::Label> labels;
    for (int i = 0; i < L.n_labels; ++i) labels.push_back(b.new_label());
    auto R = [&](int v) {
        const int p = RA.phys[size_t(v)];
        if (p < 0) fail("internal: unallocated virtual register");
        return uint8_t(p);
    };
    auto M = [&](const MMem& m) {
        Mem x{R(m.base)};
        if (m.index >= 0) {
            x.index = int8_t(R(m.index));
            x.scale = m.scale;
        }
        x.disp = m.disp;
        return x;
    };
    auto rm = [&](const MInst& m, int ui) { return m.has_mem ? RM::m(M(m.m)) : RM::r(R(m.u[size_t(ui)])); };
    const int32_t local_base = 16 * std::popcount(RA.save_xmms);                    // Phase 4.3: local.buf area
    const int32_t slot_base = local_base + int32_t(P.abi.local_bytes);              // spill slots start above it
    std::map<int, size_t> loop_start;
    for (const MInst& m : L.code) {
        if (m.skip) continue;
        const Prov& pv = L.prov[size_t(m.prov)];
        b.context(pv.l2, pv.l0);
        b.context_src(pv.line, pv.file_id, pv.inl_line, pv.inl_file_id);
        switch (m.op) {
            case MOp::Entry:
                if (P.abi.spill) a.spill_prologue(RA.save_gprs, RA.save_xmms, RA.frame_bytes);
                break;
            case MOp::LoopMark: break;
            case MOp::Label:
                if (m.align) b.align(P.dsb_align, "code.dsb_align: wave.for main loop entry");
                b.bind(labels[size_t(m.label)]);
                if (m.tag >= 0) loop_start[m.tag] = b.bytes.size();
                break;
            case MOp::Jmp: b.jmp_auto(labels[size_t(m.label)], "jmp"); break;
            case MOp::Jcc: {
                const Cond c = Cond(m.sub);
                b.jcc_auto(c, labels[size_t(m.label)], std::format("j{}", cond_name(c)));
                if (m.tag >= 0) {
                    const size_t s = loop_start.at(m.tag);
                    loops.push_back(RegimeLoop{L.loop_names[size_t(m.tag)], s, b.bytes.size() - s});
                }
                break;
            }
            case MOp::Ret:
                if (P.abi.spill) {
                    a.spill_epilogue(RA.save_gprs, RA.save_xmms, RA.frame_bytes, true);
                } else {
                    a.vzeroupper();
                    a.ret();
                }
                break;
            // ---- Phase 2.2 -----------------------------------------------------------------
            case MOp::Call:
                if (m.imm < 1 || size_t(m.imm) >= fn_labels.size()) fail("internal: call.direct target out of range");
                a.call_rel32(fn_labels[size_t(m.imm)]);
                break;
            case MOp::CapCall:  // Phase 2.4: `mov ecx, <CapOpId>` (B9 id) immediately followed by `call rel32 __jot_cap_gate`
                if (!cap_gate) fail("internal: capability call without a __jot_cap_gate");
                if (R(m.def) != RAX || m.ex.size() != 1 || R(m.ex[0]) != RDX) fail("internal: capability call registers (rdx = ctx, rax = result)");
                if (m.imm < int64_t(kCapOpMin) || m.imm > int64_t(kCapOpLast)) fail("internal: capability operation id out of range");
                emit_cap_call(a, *cap_gate, uint32_t(m.imm));
                break;
            case MOp::ConstLoad: a.const_load(R(m.def), R(m.u[0]), R(m.u[1]), uint32_t(m.imm), m.sub, uint32_t(m.m.disp)); break;
            case MOp::ConstPtr: a.const_ptr(R(m.def), R(m.u[1]), uint32_t(m.m.disp)); break;
            case MOp::DivGuard:
                if (R(m.u[0]) != RAX) fail("internal: guarded division dividend not in rax");
                if (m.sub) a.idiv_guarded(R(m.u[1]), R(m.defs_extra.back()), m.l, labels[size_t(m.label)]);
                else a.div_guarded(R(m.u[1]), m.l, labels[size_t(m.label)]);
                break;
            case MOp::SpillLoad:
                if (m.sub == 0) a.mov_load_r64_rsp(R(m.def), slot_base + int32_t(m.imm));
                else if (m.sub == 1) a.vmovsd_load_rsp(R(m.def), slot_base + int32_t(m.imm));
                else if (m.sub == 3) a.vmovups_load_rsp_z(R(m.def), slot_base + int32_t(m.imm));
                else a.vmovups_load_rsp(R(m.def), slot_base + int32_t(m.imm));
                break;
            case MOp::SpillStore:
                if (m.sub == 0) a.mov_store_rsp_r64(slot_base + int32_t(m.imm), R(m.u[0]));
                else if (m.sub == 1) a.vmovsd_store_rsp(slot_base + int32_t(m.imm), R(m.u[0]));
                else if (m.sub == 3) a.vmovups_store_rsp_z(slot_base + int32_t(m.imm), R(m.u[0]));
                else a.vmovups_store_rsp(slot_base + int32_t(m.imm), R(m.u[0]));
                break;
            case MOp::Mov:
                if (R(m.def) != R(m.u[0])) a.mov_rr64(R(m.def), R(m.u[0]));
                break;
            case MOp::MovImm:
                if (m.imm == 0 && m.flags_dead) a.xor_rr32(R(m.def), R(m.def));
                else if (m.imm >= 0 && m.imm <= 0xFFFFFFFFll) a.mov_r32_imm32(R(m.def), uint32_t(m.imm));
                else if (m.imm < 0 && m.imm >= INT32_MIN) a.mov_r64_simm32(R(m.def), int32_t(m.imm));
                else a.mov_r64_imm64(R(m.def), uint64_t(m.imm));
                break;
            case MOp::LoadQ: a.mov_r64_mem(R(m.def), M(m.m)); break;
            case MOp::LoadD: a.mov_r32_mem(R(m.def), M(m.m)); break;
            case MOp::StoreQ: a.mov_mem_r(M(m.m), R(m.u[0]), true); break;
            case MOp::StoreD: a.mov_mem_r(M(m.m), R(m.u[0]), false); break;
            case MOp::Lea: {
                const Mem x = M(m.m);
                const uint8_t d = R(m.def);
                if (x.index < 0 && x.disp == 0) {
                    if (d != x.base) a.mov_rr64(d, x.base);
                } else if (m.flags_dead && x.index < 0 && x.base == d) {
                    a.grp1_imm(0, d, x.disp, true);
                } else if (m.flags_dead && x.index >= 0 && x.scale == 1 && x.disp == 0 && (x.base == d || uint8_t(x.index) == d)) {
                    a.alu_rr(0x01, "add", d, x.base == d ? uint8_t(x.index) : uint8_t(x.base), true);
                } else {
                    a.lea_r64(d, x);
                }
                break;
            }
            case MOp::Alu: {
                static constexpr uint8_t kOpc[8] = {0x01, 0x09, 0x11, 0x19, 0x21, 0x29, 0x31, 0x39};
                static constexpr const char* kName[8] = {"add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"};
                a.alu_rr(kOpc[m.sub & 7], kName[m.sub & 7], R(m.def), R(m.u[0]), m.l);
                break;
            }
            case MOp::AluI:
                if (m.sub == 7 && m.imm == 0 && m.l && !m.literal_cmp) {  // cmp r, 0: the same flags as test r, r
                    a.test_rr64(R(m.u[0]), R(m.u[0]));
                    break;
                }
                a.grp1_imm(m.sub, m.def >= 0 ? R(m.def) : R(m.u[0]), m.imm, m.l); break;
            case MOp::CmpRR: a.cmp_rr64(R(m.u[0]), R(m.u[1])); break;
            case MOp::CmpMem:
                if (m.sub == 0) a.cmp_mem_r64(M(m.m), R(m.u[0]));
                else a.cmp_r64_mem(R(m.u[0]), M(m.m));
                break;
            case MOp::TestRR: a.test_rr64(R(m.u[0]), R(m.u[0])); break;
            case MOp::Shr: a.shr_ri64(R(m.def), uint8_t(m.imm)); break;
            case MOp::Dec: a.dec_r(R(m.def), true); break;
            case MOp::Inc: a.inc_r(R(m.def), true); break;
            case MOp::VCopy:
                if (R(m.def) != R(m.u[0])) {
                    if (m.zmm) a.vmovaps_rr_z(R(m.def), R(m.u[0]));
                    else a.vmovaps_rr(R(m.def), R(m.u[0]), true);
                }
                break;
            case MOp::VZero: a.vxorps(R(m.def), R(m.def), R(m.def), false); break;
            case MOp::LocalLea: a.lea_r64(R(m.def), Asm::rsp_mem(local_base + int32_t(m.imm))); break;
            case MOp::LocalStore: a.vmovups_store_rsp(local_base + int32_t(m.imm), R(m.u[0])); break;
            case MOp::VOnes: a.vpcmpeqd_allones(R(m.def)); break;
            case MOp::VLoad:
                if (m.zmm) a.vmovups_load_z(R(m.def), M(m.m));
                else a.vmovups_load(R(m.def), M(m.m));
                break;
            case MOp::VLoadDQ: a.vmovdqu_load(R(m.def), M(m.m)); break;
            case MOp::VStore:
                if (m.zmm) a.vmovups_store_z(M(m.m), R(m.u[0]));
                else a.vmovups_store(M(m.m), R(m.u[0]));
                break;
            case MOp::VStoreNT: a.vmovntps_store(M(m.m), R(m.u[0])); break;
            case MOp::SFence: a.sfence(); break;
            case MOp::Prefetch: a.prefetcht0(M(m.m)); break;
            case MOp::VLoadSS: a.vmovss_load(R(m.def), M(m.m)); break;
            case MOp::VStoreSS: a.vmovss_store(M(m.m), R(m.u[0])); break;
            case MOp::VBcastMem:
                if (m.zmm) a.vbroadcastss_z(R(m.def), RM::m(M(m.m)));
                else a.vbroadcastss(R(m.def), M(m.m));
                break;
            case MOp::VBcastReg:
                if (m.zmm) a.vbroadcastss_z(R(m.def), RM::r(R(m.u[0])));
                else a.vbroadcastss_rr(R(m.def), R(m.u[0]));
                break;
            case MOp::VMovD: a.vmovd_from_gp32(R(m.def), R(m.u[0])); break;
            case MOp::VPBcastD: a.vpbroadcastd(R(m.def), R(m.u[0])); break;
            case MOp::VCmpPS:
                if (m.dbl) a.vcmppd(R(m.def), R(m.u[0]), RM::r(R(m.u[1])), uint8_t(m.imm), true);
                else a.vcmpps(R(m.def), R(m.u[0]), R(m.u[1]), uint8_t(m.imm));
                break;
            case MOp::VRound: a.vround(R(m.def), R(m.u[0]), RM::r(R(m.u[0])), m.sub, m.l, m.dbl, m.l); break;
            case MOp::MulHi:
                if (R(m.u[0]) != RAX || R(m.def) != RDX || R(m.defs_extra.front()) != RAX) fail("internal: imul.hi operands not in rdx:rax");
                if (m.sub) a.imul1_r64(R(m.u[1]));
                else a.mul_r64(R(m.u[1]));
                break;
            case MOp::VPCmpGtD: a.vpcmpgtd(R(m.def), R(m.u[0]), rm(m, 1)); break;
            case MOp::VMaskLoad: a.vmaskmovps_load(R(m.def), R(m.u[0]), M(m.m)); break;
            case MOp::VPMaskLoad: a.vpmaskmovd_load(R(m.def), R(m.u[0]), M(m.m)); break;
            case MOp::VMaskStore: a.vmaskmovps_store(M(m.m), R(m.u[0]), R(m.u[1])); break;
            case MOp::VGather: a.vgatherdps(R(m.def), R(m.m.base), R(m.u[0]), 4, m.m.disp, R(m.clob), true); break;
            case MOp::VBin: {
                const char* nm = op_name(m.sub, true, m.dbl);
                if (m.zmm) {
                    if (m.dbl) a.vpd_op_z(nm, m.sub, R(m.def), R(m.u[0]), rm(m, 1));
                    else a.vps_op_z(nm, m.sub, R(m.def), R(m.u[0]), rm(m, 1));
                } else if (m.dbl) {
                    a.vpd_op(nm, m.sub, R(m.def), R(m.u[0]), rm(m, 1), m.l);
                } else {
                    a.vps_op(nm, m.sub, R(m.def), R(m.u[0]), rm(m, 1), m.l);
                }
                break;
            }
            case MOp::VBinSS: {
                const char* nm = op_name(m.sub, false, m.dbl);
                if (m.dbl) a.vsd_op(nm, m.sub, R(m.def), R(m.u[0]), rm(m, 1));
                else a.vss_op(nm, m.sub, R(m.def), R(m.u[0]), rm(m, 1));
                break;
            }
            case MOp::VFma:
                if (m.zmm) {
                    if (m.dbl) a.vfmadd231pd_z(R(m.def), R(m.u[0]), rm(m, 1));
                    else a.vfmadd231ps_z(R(m.def), R(m.u[0]), rm(m, 1));
                } else if (!m.dbl) a.vfmadd231(R(m.def), R(m.u[0]), rm(m, 1), m.sub == 1, m.l);
                else if (m.sub == 1) a.vfmadd231pd(R(m.def), R(m.u[0]), rm(m, 1), m.l);
                else a.vfmadd231sd(R(m.def), R(m.u[0]), rm(m, 1));
                break;
            case MOp::VBlend:
                if (m.dbl) a.vblendvpd(R(m.def), R(m.u[0]), rm(m, 1), R(m.u[2]), m.l);
                else a.vblendvps(R(m.def), R(m.u[0]), rm(m, 1), R(m.u[2]));
                break;
            case MOp::VExtract: a.vextractf128(R(m.def), R(m.u[0]), 1); break;
            case MOp::VExtractZ: a.vextractf64x4(R(m.def), R(m.u[0]), 1); break;
            case MOp::VShuf:
                if (m.dbl) a.vshufpd(R(m.def), R(m.u[0]), RM::r(R(m.u[0])), uint8_t(m.imm), false);
                else a.vshufps(R(m.def), R(m.u[0]), R(m.u[0]), uint8_t(m.imm), false);
                break;
            // ---- Phase 2.1 -----------------------------------------------------------------
            case MOp::LoadInt:
                switch (ExtK(m.sub)) {
                    case ExtK::ZX8: a.movzx_r64_m8(R(m.def), M(m.m)); break;
                    case ExtK::SX8: a.movsx_r64_m8(R(m.def), M(m.m)); break;
                    case ExtK::ZX16: a.movzx_r64_m16(R(m.def), M(m.m)); break;
                    case ExtK::SX16: a.movsx_r64_m16(R(m.def), M(m.m)); break;
                    case ExtK::ZX32: a.mov_r32_mem(R(m.def), M(m.m)); break;
                    case ExtK::SX32: a.movsxd_r64_rm32(R(m.def), RM::m(M(m.m))); break;
                    case ExtK::Q64: a.mov_r64_mem(R(m.def), M(m.m)); break;
                }
                break;
            case MOp::StoreInt:
                if (m.sub == 1) a.mov_mem_r8(M(m.m), R(m.u[0]));
                else if (m.sub == 2) a.mov_mem_r16(M(m.m), R(m.u[0]));
                else a.mov_mem_r(M(m.m), R(m.u[0]), m.sub == 8);
                break;
            case MOp::Ext: {
                const uint8_t d = R(m.def), s = m.rmw ? d : R(m.u[0]);
                switch (ExtK(m.sub)) {
                    case ExtK::ZX8: a.movzx_r64_r8(d, s); break;
                    case ExtK::SX8: a.movsx_r64_r8(d, s); break;
                    case ExtK::ZX16: a.movzx_r64_r16(d, s); break;
                    case ExtK::SX16: a.movsx_r64_r16(d, s); break;
                    case ExtK::ZX32: a.mov_rr32(d, s); break;
                    case ExtK::SX32: a.movsxd_r64_rm32(d, RM::r(s)); break;
                    case ExtK::Q64:
                        if (d != s) a.mov_rr64(d, s);
                        break;
                }
                break;
            }
            case MOp::Setcc: a.setcc_r8(Cond(m.sub), R(m.def)); break;
            case MOp::Cmov: a.cmovcc_rr64(Cond(m.sub), R(m.def), R(m.u[0])); break;
            case MOp::Neg: a.neg_r64(R(m.def)); break;
            case MOp::Not: a.not_r64(R(m.def)); break;
            case MOp::Bswap: a.bswap_r64(R(m.def)); break;
            case MOp::ShiftI: {
                static constexpr const char* kSh[8] = {"rol", "ror", "rcl", "rcr", "shl", "shr", "sal", "sar"};
                if (!m.l) a.shift_ri32(m.sub, kSh[m.sub & 7], R(m.def), uint8_t(m.imm));
                else a.shift_ri64(m.sub, kSh[m.sub & 7], R(m.def), uint8_t(m.imm));
                break;
            }
            case MOp::ShiftX: a.shift_x64(m.sub, R(m.def), R(m.u[0]), R(m.u[1])); break;
            case MOp::ShiftCL: {
                static constexpr const char* kSh[8] = {"rol", "ror", "rcl", "rcr", "shl", "shr", "sal", "sar"};
                if (R(m.u[0]) != RCX) fail("internal: variable shift count not in rcx");
                if (!m.l) a.shift_cl32(m.sub, kSh[m.sub & 7], R(m.def));
                else a.shift_cl64(m.sub, kSh[m.sub & 7], R(m.def));
                break;
            }
            case MOp::Imul: a.imul_rr64(R(m.def), R(m.u[0])); break;
            case MOp::ImulI:
                if (m.imm < INT32_MIN || m.imm > INT32_MAX) fail("internal: imul immediate exceeds imm32");
                a.imul_rri64(R(m.def), R(m.u[0]), int32_t(m.imm));
                break;
            case MOp::BitUn:
                if (m.sub == 0) a.popcnt_r64(R(m.def), R(m.u[0]));
                else if (m.sub == 1 && !m.l) a.tzcnt_r32(R(m.def), R(m.u[0]));
                else if (m.sub == 1) a.tzcnt_r64(R(m.def), R(m.u[0]));
                else a.lzcnt_r64(R(m.def), R(m.u[0]));
                break;
            case MOp::VMovQ: a.vmovq_from_gp64(R(m.def), R(m.u[0])); break;
            case MOp::VMovToGp:
                if (m.sub == 4) a.vmovd_to_gp32(R(m.def), R(m.u[0]));
                else a.vmovq_to_gp64(R(m.def), R(m.u[0]));
                break;
            case MOp::VLoadSD: a.vmovsd_load(R(m.def), M(m.m)); break;
            case MOp::VStoreSD: a.vmovsd_store(M(m.m), R(m.u[0])); break;
            case MOp::VBcastMemSD:
                if (m.zmm) a.vbroadcastsd_z(R(m.def), RM::m(M(m.m)));
                else a.vbroadcastsd(R(m.def), RM::m(M(m.m)));
                break;
            case MOp::VBcastRegSD:
                if (m.zmm) a.vbroadcastsd_z(R(m.def), RM::r(R(m.u[0])));
                else a.vbroadcastsd(R(m.def), RM::r(R(m.u[0])));
                break;
            case MOp::VPBcastQ: a.vpbroadcastq(R(m.def), RM::r(R(m.u[0])), true); break;
            case MOp::VPCmpGtQ: a.vpcmpgtq(R(m.def), R(m.u[0]), rm(m, 1), true); break;
            case MOp::VPBcastB: a.vpbroadcastb(R(m.def), RM::r(R(m.u[0]))); break;
            case MOp::VPCmpEqB: a.vpcmpeqb(R(m.def), R(m.u[0]), rm(m, 1)); break;
            case MOp::VPMovMskB: a.vpmovmskb(R(m.def), R(m.u[0])); break;
            case MOp::VMovMskPS: a.vmovmskps(R(m.def), R(m.u[0])); break;
            case MOp::VPMovSxDQ: a.vpmovsxdq(R(m.def), RM::m(M(m.m)), true); break;
            case MOp::VLoadPD:
                if (m.zmm) a.vmovupd_load_z(R(m.def), M(m.m));
                else a.vmovupd_load(R(m.def), M(m.m), true);
                break;
            case MOp::VStorePD:
                if (m.zmm) a.vmovupd_store_z(M(m.m), R(m.u[0]));
                else a.vmovupd_store(M(m.m), R(m.u[0]), true);
                break;
            case MOp::VMaskLoadPD: a.vmaskmovpd_load(R(m.def), R(m.u[0]), M(m.m), true); break;
            case MOp::VMaskStorePD: a.vmaskmovpd_store(M(m.m), R(m.u[0]), R(m.u[1]), true); break;
            case MOp::VSqrt:
                if (m.zmm) {
                    if (m.dbl) a.vsqrtpd_z(R(m.def), RM::r(R(m.u[0])));
                    else a.vsqrtps_z(R(m.def), RM::r(R(m.u[0])));
                } else if (m.l) {
                    if (m.dbl) a.vsqrtpd(R(m.def), RM::r(R(m.u[0])), true);
                    else a.vsqrtps(R(m.def), RM::r(R(m.u[0])), true);
                } else if (m.dbl) {
                    a.vsqrtsd(R(m.def), R(m.u[0]), RM::r(R(m.u[0])));
                } else {
                    a.vsqrtss(R(m.def), R(m.u[0]), RM::r(R(m.u[0])));
                }
                break;
            case MOp::VCvtSI:
                // the merge source is the destination itself: bits above the scalar are don't-care
                if (m.sub == 0) a.vcvtsi2ss(R(m.def), R(m.def), RM::r(R(m.u[0])), m.l);
                else a.vcvtsi2sd(R(m.def), R(m.def), RM::r(R(m.u[0])), m.l);
                break;
            case MOp::VCvtF:
                if (m.sub == 0) a.vcvtss2sd(R(m.def), R(m.u[0]), RM::r(R(m.u[0])));
                else a.vcvtsd2ss(R(m.def), R(m.u[0]), RM::r(R(m.u[0])));
                break;
            case MOp::VCvtT:
                if (m.sub == 0) a.vcvttss2si(R(m.def), RM::r(R(m.u[0])), m.l);
                else a.vcvttsd2si(R(m.def), RM::r(R(m.u[0])), m.l);
                break;
            case MOp::VPInt: a.vpi_op(vpint_name(uint8_t(m.imm), m.sub), uint8_t(m.imm), m.sub, R(m.def), R(m.u[0]), rm(m, 1), m.l); break;
            case MOp::VPMovSxBW: a.vpmovsxbw(R(m.def), RM::m(M(m.m))); break;
            case MOp::VPSllDI: a.vpslld_imm(R(m.def), R(m.u[0]), uint8_t(m.imm)); break;
            case MOp::VPSrlDI: a.vpsrld_imm(R(m.def), R(m.u[0]), uint8_t(m.imm)); break;
            case MOp::VPSraDI: a.vpsrad_imm(R(m.def), R(m.u[0]), uint8_t(m.imm)); break;
            case MOp::VCvtTPS2DQ: a.vcvttps2dq(R(m.def), R(m.u[0])); break;
            case MOp::VCvtDQ2PS: a.vcvtdq2ps(R(m.def), R(m.u[0])); break;
            case MOp::VCvtPS2PD: a.vcvtps2pd(R(m.def), R(m.u[0])); break;
            case MOp::VCvtPD2PS: a.vcvtpd2ps(R(m.def), R(m.u[0])); break;
            case MOp::VPShufD: a.vpshufd(R(m.def), R(m.u[0]), uint8_t(m.imm), m.sub != 0); break;
            case MOp::VPermIlPS: a.vpermilps_imm(R(m.def), R(m.u[0]), uint8_t(m.imm)); break;
            case MOp::VPermPD: a.vpermpd_imm(R(m.def), R(m.u[0]), uint8_t(m.imm)); break;
            case MOp::VExtractI: a.vextracti128(R(m.def), R(m.u[0]), 1); break;
            case MOp::Ucomis:
                if (m.dbl) a.vucomisd(R(m.u[0]), RM::r(R(m.u[1])));
                else a.vucomiss(R(m.u[0]), RM::r(R(m.u[1])));
                break;
        }
    }
}

inline CompiledKernel emit_kernel(const Program& P, Lowerer& L, const Allocator& RA) {
    CodeBuffer b;
    std::vector<RegimeLoop> loops;
    emit_function(b, P, L, RA, {}, loops);
    b.finalize();
    CompiledKernel k;
    k.code = std::move(b.bytes);
    k.provenance = std::move(b.provenance);
    k.src_files = P.src_files;  // Phase 4.7C
    if (!loops.empty()) {
        k.hot_loop_offset = loops.front().offset;
        k.hot_loop_bytes = loops.front().bytes;
    }
    k.loops = std::move(loops);
    return k;
}

// ---- Phase 2.2 module driver ---------------------------------------------------------------
// Per-function telemetry of a compiled unit (entry first, then every @fn in declaration order).
struct FnStats {
    std::string name;
    uint32_t offset = 0, size = 0;
    int spills = 0, remat_splits = 0;
    uint32_t slot_bytes = 0, frame_bytes = 0;
    uint16_t save_gprs = 0, save_xmms = 0;
    uint32_t stack_bytes = 0;      // transitive worst case below the return address (frame + pushes + callees)
    uint32_t stack_bound = 0;      // @fn proof.stack_bound(B) (UINT32_MAX for the entry unit)
    uint32_t depth = 0;            // worst-case call depth below this function
    std::vector<int> callees;      // direct callees (1-based @fn indices)
    std::string ra_summary;
    // Phase 2.4
    uint32_t cap_calls = 0;        // `call __jot_cap_gate` sites (after unrolling)
    uint32_t watchdog_polls = 0;   // cap.watchdog_poll() statements
};

}  // namespace wave

// A compiled @wave unit or @module: the code buffer (entry function at offset 0, every @fn 64-byte aligned
// behind it with canonical nop padding) plus the FunctionSpan list certify_unit verifies it under.
struct CompiledUnit {
    CompiledKernel kernel;
    std::vector<FunctionSpan> fn_spans;  // empty: single-function unit without abi.call_graph
    std::vector<wave::FnStats> fns;
    uint32_t call_depth = 0;             // worst-case call depth from the entry
    uint32_t call_stack_bytes = 0;       // worst-case stack below the entry's return address
    // Phase 2.4 capability facts (the TCB re-derives every one of them from the bytes)
    uint32_t granted_caps = 0;           // @cap.grant(...)
    uint32_t used_caps = 0;              // I/O capabilities of the emitted gate call sites (= JOT-CERT/6 used_caps)
    bool uses_watchdog = false;          // @cap.grant(.. watchdog ..) (= JOT-CERT/6 uses_watchdog)
    bool uses_cap_gate = false;          // the buffer ends with the canonical 24-byte __jot_cap_gate span
    uint32_t cap_gate_offset = 0;        // its 64-byte-aligned offset (0 without a gate)
    uint32_t cap_calls = 0;              // `mov ecx, <op>; call __jot_cap_gate` sites in the whole buffer
    uint32_t watchdog_polls = 0;         // cap.watchdog_poll() statements of the unit / module
};

// pass_ctx (jot verify --only): call.direct passes &KernelCtx in r10 although no @fn of `ir0` needs it, as in the module `ir0` was
// taken from.
inline std::expected<CompiledUnit, std::string> compile_wave_unit(const UnitIR& ir0, bool pass_ctx = false) {
    try {
        // Phase 4.5 §2: small leaf @fn call.direct sites -> their renamed bodies (jot_inline.hpp; the hybrid verifier's unit
        // model applies the same deterministic rewrite). Every @fn body is still emitted: the FunctionSpan layout is unchanged.
        const std::optional<inl::Result> inlined = inline_module_calls(ir0);
        const UnitIR& ir = inlined ? inlined->ir : ir0;
        // Phase 4.3: an SSA element index of struct.load_elem / store_elem needs its witness (check_elem_index)
        {
            const TypeCheckResult tc = parse_and_verify_types(ir);
            (void)check_elem_index(ir, tc.registry, [](const std::string& where, const std::string& m) { wave::fail(std::format("{}: {}", where, m)); });
        }
        // Programs / lowerers / allocators are heap-pinned: Lowerer and Allocator keep references into them
        // (and the Program's TypeRegistry hands out stable StructDecl pointers).
        std::vector<std::unique_ptr<wave::Program>> progs;
        progs.push_back(std::make_unique<wave::Program>());
        wave::Parser(*progs.front()).parse(ir);
        const wave::Program& E = *progs.front();
        const size_t n = E.fns.size();
        for (size_t i = 1; i <= n; ++i) {
            progs.push_back(std::make_unique<wave::Program>());
            try {
                wave::Parser(*progs.back()).parse_fn(ir, E, int(i));
            } catch (const std::exception& e) {
                const std::string tag = "@fn " + E.fns[i - 1].name;
                if (std::string_view(e.what()).find(tag) != std::string_view::npos) throw;
                wave::fail(std::format("{}: {}", tag, e.what()));
            }
        }
        const bool module = n > 0;
        bool any_call = false;
        for (const auto& p : progs) any_call = any_call || p->has_calls;
        if (any_call && !E.abi.call_graph) wave::fail("call.direct requires abi.call_graph(max_depth = D, max_stack_bytes = S, acyclic = true)");
        if (E.has_calls && !E.abi.spill) {
            wave::fail("call.direct in the entry unit requires abi.spill_frame (the call needs a 16-byte aligned rsp)");
        }
        // ---- Phase 2.4: capability operations ----------------------------------------------------------
        uint32_t used_caps = 0;
        int cap_io = 0;
        bool fn_caps = false;
        for (size_t i = 0; i < progs.size(); ++i) {
            used_caps |= progs[i]->used_caps;
            cap_io += progs[i]->cap_io_ops;
            fn_caps = fn_caps || (i > 0 && (progs[i]->cap_io_ops > 0 || progs[i]->cap_polls > 0));
        }
        if ((used_caps & ~E.granted_caps) != 0) {
            wave::fail(std::format("cap.ungranted_op: the unit uses @cap.grant({}) operations but grants only @cap.grant({})",
                                   cap_mask_text(used_caps), cap_mask_text(E.granted_caps)));
        }
        if ((E.cap_io_ops > 0 || E.cap_polls > 0 || fn_caps) && E.abi.ctx_reg < 0) {
            wave::fail("cap.* operations address the KernelCtx: abi.reg_graph must bind in(ctx=>r9)");
        }
        if (E.cap_io_ops > 0 && !E.abi.spill) {
            wave::fail("cap.* I/O operations call __jot_cap_gate and require abi.spill_frame (16-byte aligned rsp at the call)");
        }
        constexpr uint16_t kCapCallRegs = uint16_t((1u << x64::RAX) | (1u << x64::RCX) | (1u << x64::RDX));
        if (cap_io > 0 && (E.abi.decl_gprs & kCapCallRegs) != kCapCallRegs) {
            wave::fail("cap.* I/O operations use rax (result), rcx (operation id) and rdx (&KernelCtx): declare them in abi.reg_graph");
        }
        if (fn_caps) {
            // @fn helpers have no KernelCtx of their own: every call.direct of the module passes it in r10.
            if ((E.abi.decl_gprs & (1u << x64::R10)) == 0) {
                wave::fail("@fn helpers with cap.* operations receive &KernelCtx in r10: declare r10 in abi.reg_graph");
            }
            for (auto& p : progs) p->hidden_ctx = true;
        }
        // ---- Phase S2: const.load addresses KernelCtx::const_pool ------------------------------------------
        bool const_load = false, fn_const = false;
        for (size_t i = 0; i < progs.size(); ++i) {
            const_load = const_load || progs[i]->const_loads > 0;
            fn_const = fn_const || (i > 0 && progs[i]->const_loads > 0);
        }
        if (const_load && E.abi.ctx_reg < 0) wave::fail("const.load / an @const table argument addresses the KernelCtx: abi.reg_graph must bind in(ctx=>r9)");
        if (fn_const) {
            if ((E.abi.decl_gprs & (1u << x64::R10)) == 0) {
                wave::fail("@fn helpers with const.load or an @const table argument receive &KernelCtx in r10: declare r10 in abi.reg_graph");
            }
            for (auto& p : progs) p->hidden_ctx = true;
        }
        if (pass_ctx && E.abi.ctx_reg >= 0 && (E.abi.decl_gprs & (1u << x64::R10)) != 0) {
            for (auto& p : progs) p->hidden_ctx = true;
        }
        std::vector<std::unique_ptr<wave::Lowerer>> lows;
        std::vector<std::unique_ptr<wave::Allocator>> ras;
        for (size_t i = 0; i < progs.size(); ++i) {
            auto build = [&](bool thrifty) {
                auto low = std::make_unique<wave::Lowerer>(*progs[i], thrifty);
                low->lower();
                auto ra = std::make_unique<wave::Allocator>(*low, progs[i]->abi);
                ra->run();
                lows.push_back(std::move(low));
                ras.push_back(std::move(ra));
            };
            try {
                try {
                    build(false);
                } catch (const std::exception&) {  // no allocation: retry without the pressure-raising forms
                    build(true);
                }
            } catch (const std::exception& e) {
                if (i == 0) throw;
                wave::fail(std::format("@fn {}: {}", progs[i]->unit, e.what()));
            }
        }
        // [rsp + disp] spill stores land in the function's own verified scratch area: the TCB keeps them out of
        // writes_memory (caller-region stores only), so a read-only unit may spill like any other.
        // static call graph (the TCB re-derives it from the bytes): acyclic, depth, transitive stack
        std::vector<wave::FnStats> st(progs.size());
        for (size_t i = 0; i < progs.size(); ++i) {
            wave::FnStats& f = st[i];
            const wave::Allocator& RA = *ras[i];
            f.name = progs[i]->unit;
            f.spills = RA.spills;
            f.remat_splits = RA.remat_splits;
            f.slot_bytes = RA.slot_bytes;
            f.frame_bytes = RA.frame_bytes;
            f.save_gprs = RA.save_gprs;
            f.save_xmms = RA.save_xmms;
            f.stack_bound = i == 0 ? UINT32_MAX : progs[i]->stack_bound;
            f.ra_summary = RA.ra_summary;
            for (const wave::MInst& m : lows[i]->code) {
                if (m.op == wave::MOp::Call && std::find(f.callees.begin(), f.callees.end(), int(m.imm)) == f.callees.end()) {
                    f.callees.push_back(int(m.imm));
                }
                if (m.op == wave::MOp::CapCall) ++f.cap_calls;
            }
            f.watchdog_polls = uint32_t(progs[i]->cap_polls);
        }
        uint32_t cap_calls = 0;
        for (const wave::FnStats& f : st) cap_calls += f.cap_calls;
        std::vector<uint8_t> color(progs.size(), 0);
        auto dfs = [&](auto&& self, size_t i) -> void {
            color[i] = 1;
            uint64_t smax = 0, dmax = 0;
            for (int j : st[i].callees) {
                if (color[size_t(j)] == 1) wave::fail(std::format("call graph cycle: '{}' -> '{}' (recursion is never verified)", st[i].name, st[size_t(j)].name));
                if (color[size_t(j)] == 0) self(self, size_t(j));
                smax = std::max<uint64_t>(smax, 8u + st[size_t(j)].stack_bytes);
                dmax = std::max<uint64_t>(dmax, 1u + st[size_t(j)].depth);
            }
            if (st[i].cap_calls > 0) {  // Phase 2.4: the gate is a callee (return address + its 40 B frame)
                smax = std::max<uint64_t>(smax, 8u + kCapGateFrameBytes);
                dmax = std::max<uint64_t>(dmax, 1u);
            }
            st[i].stack_bytes = uint32_t(std::min<uint64_t>(ras[i]->stack_bytes() + smax, UINT32_MAX));
            st[i].depth = uint32_t(dmax);
            color[i] = 2;
        };
        for (size_t i = 0; i < progs.size(); ++i) {
            if (color[i] == 0) dfs(dfs, i);
        }
        // Phase 4.4B: a cap.parallel_for worker reaches no cap.* operation (gate call or watchdog poll) through any call
        std::set<uint32_t> workers;  // Phase 4.7B: a cap.parallel_for of an @fn helper counts as well
        for (const auto& p : progs) workers.insert(p->parallel_used.begin(), p->parallel_used.end());
        for (uint32_t w : workers) {
            std::vector<uint8_t> seen(progs.size(), 0);
            std::vector<size_t> todo{size_t(w)};
            seen[w] = 1;
            while (!todo.empty()) {
                const size_t f = todo.back();
                todo.pop_back();
                if (st[f].cap_calls > 0 || st[f].watchdog_polls > 0) {
                    wave::fail(std::format("cap.parallel_for: worker '{}' must be pure (@cap.grant(none)), but '{}' performs a cap.* operation "
                                           "(cap.parallel_impure)",
                                           st[w].name, st[f].name));
                }
                for (int j : st[f].callees) {
                    if (!seen[size_t(j)]) {
                        seen[size_t(j)] = 1;
                        todo.push_back(size_t(j));
                    }
                }
            }
        }
        // Phase 4.3: local.buf bytes along the deepest chain are added to the declared bounds (the TCB's rule)
        std::vector<uint64_t> lreach(progs.size(), 0);
        std::vector<char> lseen(progs.size(), 0);
        auto lr = [&](auto&& self, size_t i) -> uint64_t {
            if (lseen[i]) return lreach[i];
            lseen[i] = 1;
            uint64_t m = 0;
            for (int j : st[i].callees) m = std::max(m, self(self, size_t(j)));
            return lreach[i] = uint64_t(progs[i]->abi.local_bytes) + m;
        };
        for (size_t i = 0; i < progs.size(); ++i) lr(lr, i);
        std::vector<uint64_t> fn_limit(progs.size(), 0);
        for (size_t i = 1; i < progs.size(); ++i) {
            fn_limit[i] = lreach[i] != 0 ? std::min<uint64_t>(uint64_t(st[i].stack_bound) + lreach[i], kCallGraphMaxStackLocal) : st[i].stack_bound;
        }
        const uint32_t call_max_stack =
            lreach[0] != 0 ? uint32_t(std::min<uint64_t>(uint64_t(E.abi.call_max_stack) + lreach[0], kCallGraphMaxStackLocal)) : E.abi.call_max_stack;
        for (size_t i = 1; i < progs.size(); ++i) {
            if (st[i].stack_bytes > fn_limit[i]) {
                wave::fail(std::format("@fn {}: needs {} B of stack below its return address (frame {} B + {} pushes + deepest callee chain), "
                                 "above its proof.stack_bound({})",
                                 st[i].name, st[i].stack_bytes, st[i].frame_bytes, std::popcount(st[i].save_gprs), st[i].stack_bound));
            }
        }
        if (E.abi.call_graph) {
            if (st[0].depth > E.abi.call_max_depth) {
                wave::fail(std::format("worst-case call depth {} exceeds abi.call_graph(max_depth={})", st[0].depth, E.abi.call_max_depth));
            }
            if (st[0].stack_bytes > call_max_stack) {
                wave::fail(std::format("worst-case stack of {} B exceeds abi.call_graph(max_stack_bytes={}{})", st[0].stack_bytes, E.abi.call_max_stack,
                                       lreach[0] != 0 ? std::format(" + {} B local.buf", lreach[0]) : std::string()));
            }
        }
        // emission: entry at offset 0, then each @fn on a 64-byte boundary (canonical nop padding)
        CodeBuffer b;
        std::vector<CodeBuffer::Label> fn_labels;
        fn_labels.push_back(b.new_label());  // index 0: the entry (never a call target)
        for (size_t i = 1; i < progs.size(); ++i) fn_labels.push_back(b.new_label());
        std::vector<RegimeLoop> loops;
        const bool gate = cap_calls > 0;  // Phase 2.4: emitted only when a capability call site exists
        std::optional<CodeBuffer::Label> gate_label;
        if (gate) gate_label = b.new_label();
        for (size_t i = 0; i < progs.size(); ++i) {
            if (i > 0) {
                b.context(std::format("@module: @fn {} entry", st[i].name), "code.align(64): canonical multi-byte nop padding between functions");
                b.align(64, std::format("@module: @fn {} 64-byte aligned", st[i].name));
            }
            st[i].offset = uint32_t(b.bytes.size());
            b.bind(fn_labels[i]);
            wave::emit_function(b, *progs[i], *lows[i], *ras[i], fn_labels, loops, gate_label ? &*gate_label : nullptr);
            st[i].size = uint32_t(b.bytes.size()) - st[i].offset;
        }
        uint32_t gate_offset = 0;
        if (gate) {
            b.context(std::format("@cap.grant({}): __jot_cap_gate", cap_mask_text(E.granted_caps)),
                      "code.align(64): canonical multi-byte nop padding before the sealed capability gate (final span)");
            gate_offset = emit_cap_gate_stub(b, *gate_label);
            if (uint64_t(gate_offset) + kCapGateBytes != b.bytes.size()) wave::fail("internal: __jot_cap_gate is not the final span");
        }
        b.finalize();
        CompiledUnit u;
        CompiledKernel& k = u.kernel;
        k.code = std::move(b.bytes);
        k.provenance = std::move(b.provenance);
        k.src_files = progs.empty() ? std::vector<std::string>{} : progs[0]->src_files;  // Phase 4.7C
        if (!loops.empty()) {
            k.hot_loop_offset = loops.front().offset;
            k.hot_loop_bytes = loops.front().bytes;
        }
        k.loops = std::move(loops);
        k.unit_name = E.unit;
        k.template_name = "uop.lower(wave_ssa)";
        k.abi = wave::resolve_abi(E);
        k.regime_plan.clear();
        k.ra_summary = ras[0]->ra_summary;
        for (size_t i = 1; i < progs.size(); ++i) k.ra_summary += std::format("; @fn {}: {}", st[i].name, st[i].ra_summary);
        if (module || E.abi.call_graph || gate) {
            const wave::AbiSpec& A = E.abi;
            u.fn_spans.push_back(FunctionSpan{E.unit, 0, st[0].size, A.spill, A.spill_auto, A.max_scratch,
                                              A.save_gprs, A.save_xmms, A.spill_auto ? A.local_bytes : 0u});
            for (size_t i = 1; i < progs.size(); ++i) {
                u.fn_spans.push_back(FunctionSpan{st[i].name, st[i].offset, st[i].size, true, true,
                                                  fn_span_max_scratch(st[i].stack_bound), 0, 0, progs[i]->abi.local_bytes});
            }
            // Phase 2.4: the sealed gate is the final span (verified byte-for-byte, never decoded as user code).
            if (gate) u.fn_spans.push_back(FunctionSpan{std::string(kCapGateSpanName), gate_offset, kCapGateBytes, false, false, 0, 0, 0});
        }
        u.call_depth = st[0].depth;
        u.call_stack_bytes = st[0].stack_bytes;
        u.granted_caps = E.granted_caps;
        u.used_caps = used_caps & kIoCapsMask;  // cap.watchdog_poll is a plain load (watchdog_polls), not a gate site
        u.uses_watchdog = (E.granted_caps & kCapWatchdog) != 0;
        u.uses_cap_gate = gate;
        u.cap_gate_offset = gate_offset;
        u.cap_calls = cap_calls;
        for (const wave::FnStats& f : st) u.watchdog_polls += f.watchdog_polls;
        u.fns = std::move(st);
        return u;
    } catch (const std::exception& e) {
        return std::unexpected(std::format("wave compiler: {}", e.what()));
    }
}

inline std::expected<CompiledKernel, std::string> compile_wave(const UnitIR& ir) {
    auto u = compile_wave_unit(ir);
    if (!u) return std::unexpected(std::move(u.error()));
    return std::move(u->kernel);
}

}  // namespace jot
