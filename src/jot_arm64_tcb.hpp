// jot_arm64_tcb.hpp -- Independent Minimal ARM64 (AArch64 / NEON) TCB + architectural emulator
//
// Untrusted generator x trusted verifier, second ISA. Nothing in this file includes or calls
// an encoder (neither jot_arm64_encoder.hpp nor jot_x64_encoder.hpp): it depends only on
// jot_ir.hpp (SHA-256, Digest) and jot_tcb.hpp (Diagnostic). It consists of:
//
//   1. verify_arm64_machine_code() -- an independent decoder for fixed 32-bit little-endian
//      AArch64 words that accepts ONLY a whitelisted subset and runs the hazard / ABI / CFI
//      filter, producing a SHA-256 bound Arm64Certificate. The default policy is the zero-stack
//      AAPCS64 leaf ("JOT-ARM64-CERT/1", unchanged); an Arm64VerifyPolicy opts into verified
//      structured spill frames and a static multi-function call graph ("JOT-ARM64-CERT/2").
//   2. emulate_arm64() -- a deterministic architectural interpreter for exactly that subset
//      (bounds- and permission-checked memory regions, a private guard-checked stack, a shadow
//      call stack, AAPCS64 callee-saved canaries checked on EVERY return, exact IEEE-754 binary32 /
//      binary64 semantics incl. fused FMLA/FMADD, FMINNM/FMAXNM, NaN-propagating FMIN/FMAX,
//      FCMP/FCSEL, SCVTF/FCVTZS/FCVT; FPCR = 0: round-to-nearest, no flush-to-zero, no default-NaN).
//      The host MXCSR is forced to FTZ = DAZ = 0 for the duration of emulation.
//
// Whitelisted subset (everything else is a hard reject):
//   integer   movz/movn/movk, add/sub/adds/subs (imm12, shifted reg), and/orr/eor/orn(mvn) (bitmask imm,
//             shifted reg; `mov` = orr Xd, xzr, Xm), ubfm (lsl/lsr/ubfx/uxtb/uxth), sbfm (asr/sxtb/sxth/sxtw),
//             cmp/cmn, csel, csinc (cset/cinc), udiv/sdiv, lslv/lsrv/asrv, madd/msub (mul), smulh/umulh,
//             rbit/rev/clz, nop, prfm (unsigned imm offset)
//   branches  b, b.cond (EQ..AL), cbz, cbnz, ret (0xD65F03C0 exactly); bl rel26 (call-graph policy only)
//   ld/st     ldr/str q (128b), d (64b FP), s (32b FP), x (64b), w (32b), h (ldrh/strh), b (ldrb/strb) with a GPR
//             base and unsigned-imm offset, register offset (uxtw/lsl/sxtw/sxtx) or post-index; [sp, #uimm] and
//             stp/ldp x|d [sp, #imm] only inside a verified spill frame
//   NEON      4S / 2D: fadd fsub fmul fdiv fmla fminnm fmaxnm fmin fmax faddp fcmgt fsqrt fabs fneg, add sub cmhi
//             cmgt (4s/2d), mul (4s); 16B: eor orr(mov) and bsl mvn; 8B: cnt, addv b; dup (element / general,
//             s / d), ins (general / element, s / d), umov (w <- s, x <- d), movi v.2d #ones, faddp s / d (pairwise)
//             16B bytes (byte.ascii_mask32 / byte.eq_mask32): cmeq, addp, cmlt #0, dup v.16b, w
//             Phase 3.3 (idot.i8x16, fexp.fast): smull / smull2 (8h), saddlp (4s <- 8h), addv s, fcvtzs (4s), shl #imm (4s)
//   scalar FP fadd fsub fmul fdiv fmadd fminnm fmaxnm fmin fmax fabs fneg fsqrt fcmp fcsel (s / d), fmov (s<-s,
//             d<-d, s<-w, w<-s, d<-x, x<-d), fcvt (s<->d), scvtf (s / d <- x), fcvtzs (x <- s / d)
//
// Hard rejections (diagnostic code):
//   svc / hvc / smc -> hazard.syscall          brk / hlt / udf -> hazard.trap
//   msr / mrs / sys / ic / tlbi / at / eret / dcps / wfi / wfe -> hazard.privileged
//   dc (cache maintenance by VA / set-way: dc civac, dc cvac, ...)  -> hazard.rowhammer
//   br / braa / ret Xn (n != 30) / retaa / retab                     -> hazard.indirect_branch
//   blr / blraa; bl outside the call-graph policy                    -> abi.call
//   adr / adrp / ldr (literal) / prfm (literal)                      -> abi.pc_relative (except adr into the policy's
//                                                                       constant pool, see below)
//   x19..x29, x30 (lr; only the implicit read of `ret`), v8..v15     -> abi.nonvolatile_reg (unless saved by
//                                                                       the span's verified frame)
//   x18 (platform register: TEB on Windows-on-ARM, reserved on Apple) -> abi.platform_reg
//   sp in any SP-encoded operand slot, ldp/stp/extended-reg on sp     -> abi.stack (leaf spans)
//   branch target outside [0, size) or not 4-byte aligned            -> cfi.branch_out_of_bounds
//   final instruction not ret                                        -> abi.no_ret
//   empty code / size % 4 != 0                                       -> abi.empty / decode.truncated
//   unallocated or #UNPREDICTABLE encodings (e.g. post-index Rt == Rn) -> decode.unallocated /
//   decode.unpredictable; anything else outside the subset           -> isa.unsupported
//
// Verified structured spill frame (Arm64VerifyPolicy::allow_frame, per span has_frame):
//   prologue   sub sp, sp, #F (16 <= F <= 4096, F % 16 == 0: abi.frame_unaligned / abi.frame_too_large), then
//              the saved registers in canonical order: ascending GPRs of {x19..x30} as stp pairs at [sp, #0],
//              [sp, #16], ... (a final odd one as str), then ascending d8..d15 the same way, continuing the
//              offsets (abi.frame_prologue). saved_end = align16(8 * #saved).
//   body       [sp, #imm] ldr/str only, every access inside the scratch area [saved_end, F) (abi.stack_oob);
//              any other sp operand (add x, sp, #k; ldp/stp in the body; sp-based post-index / register offset)
//              is a stack-address escape (abi.stack_escape); callee-saved registers only when saved
//              (abi.nonvolatile_reg); F - saved_end <= max_scratch (abi.frame_scratch)
//   epilogue   every ret is preceded by the exact reverse sequence: ldp/ldr d (reverse), ldp/ldr x (reverse),
//              add sp, sp, #F (abi.frame_epilogue); no branch may enter the prologue or the middle of an
//              epilogue (cfi.frame_entry)
// Multi-function call graph (Arm64VerifyPolicy::call_graph): every span is a function (spans[0] = entry at offset
//   0, helpers 16-byte aligned, nop padding between spans: abi.span_gap); branches stay inside their span
//   (cfi.cross_span_branch); bl only from a framed span that saves x30 (abi.call_without_lr) to the exact start
//   of a helper span j >= 1 (cfi.arm64_call_target); 3-colour DFS acyclicity (cfi.arm64_call_cycle), depth <=
//   max_depth (cfi.arm64_call_depth), worst-case stack sum(F) <= max_stack_bytes <= 16384 (abi.arm64_stack_bound;
//   the x86-64 call-graph cap, while every single frame stays <= 4096).
// Constant pool (Arm64VerifyPolicy::pool_offset / pool_size, the read-only @const tables of the unit): the tail
//   [pool_offset, pool_offset + pool_size) of the buffer is data. It starts right behind the last ret, ends with the buffer
//   (abi.pool) and is never decoded, branched to or fallen into; every span and every branch target lies in front of it. `adr`
//   may form addresses inside of it and nowhere else. Its bounds are part of the certificate; stores into it fail.
#pragma once

#include "jot_ir.hpp"
#include "jot_tcb.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <immintrin.h>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace jot {

enum class Arm64Flow : uint8_t { Seq, Branch, CondBranch, Ret, Call };

inline const char* arm64_flow_name(Arm64Flow f) {
    switch (f) {
        case Arm64Flow::Seq: return "seq";
        case Arm64Flow::Branch: return "b";
        case Arm64Flow::CondBranch: return "bcc";
        case Arm64Flow::Ret: return "ret";
        case Arm64Flow::Call: return "bl";
    }
    return "?";
}

// The listing text of one word of a constant pool.
inline std::string arm64_pool_word(uint32_t w) { return std::format(".word 0x{:08x}", w); }

struct Arm64DecodedInst {
    size_t offset = 0;
    uint32_t word = 0;
    std::string mnemonic;      // full TCB disassembly, e.g. "fmla v16.4s, v24.4s, v28.4s"
    Arm64Flow flow = Arm64Flow::Seq;
    int64_t target = -1;       // absolute byte target of b / b.cond / cbz / cbnz / bl
    uint32_t used_gprs = 0;    // bit r = x<r>/w<r> referenced (xzr/wzr are not registers)
    uint32_t used_vecs = 0;    // bit r = v<r>/q<r>/d<r>/s<r> referenced
    bool writes_mem = false;   // a store into a caller region ([sp, #imm] spill stores are frame-private)
};

// One function of a verified code buffer (multi-function @module or a single framed unit).
struct Arm64FunctionSpan {
    std::string name;
    uint32_t offset = 0;
    uint32_t size = 0;
    bool has_frame = false;    // AAPCS64 verified structured spill frame
    uint32_t max_scratch = 0;  // bound on the [sp, #imm] scratch area F - saved_end
};

// Phase 4.2.5: what a unit declared for real time, and what the static WCET analysis may assume about its arguments.
// Derived from the IR alone (arm64_rt_policy) and bound into the JOT-ARM64-CERT/2 digest iff declared.
struct Arm64RtPolicy {
    bool zero_alloc = false;              // req proof.zero_alloc()
    uint64_t wcet_budget = 0;             // req proof.wcet_cycles(N); 0: not declared
    uint32_t granted_caps = 0;            // @cap.grant(..) mask of the unit
    std::array<uint64_t, 31> gpr_max{};   // largest entry value of x<r> (UINT64_MAX: unknown)
    Arm64RtPolicy() { gpr_max.fill(UINT64_MAX); }
    bool any() const { return zero_alloc || wcet_budget != 0; }
    bool operator==(const Arm64RtPolicy&) const = default;
};

// Opt-in verification policy. The default (no frame, no call graph, no spans) is the zero-stack leaf.
struct Arm64VerifyPolicy {
    bool allow_frame = false;
    bool call_graph = false;
    uint32_t max_depth = 0;
    uint32_t max_stack_bytes = 0;            // <= kArm64MaxStackBytes (16384, cumulative along the deepest chain)
    std::vector<Arm64FunctionSpan> spans;    // empty: one span [0, size) without a frame
    uint32_t pool_offset = 0, pool_size = 0;  // @const tables behind the code (pool_size 0: none)
    Arm64RtPolicy rt{};                         // Phase 4.2.5: req proof.zero_alloc() / proof.wcet_cycles(N) (JOT-ARM64-CERT/2)
    bool extended() const { return allow_frame || call_graph || !spans.empty() || pool_size != 0 || rt.any(); }
};

inline constexpr uint32_t kArm64MaxFrameBytes = 4096;   // one frame: sub sp, sp, #F with F <= 4096
inline constexpr uint32_t kArm64MaxStackBytes = 16384;  // worst-case call-graph stack (sum of frames), as x86-64's abi.call_graph cap

// Per-span verification facts (bound into the JOT-ARM64-CERT/2 digest).
struct Arm64SpanCert {
    std::string name;
    uint32_t offset = 0, size = 0;
    bool has_frame = false;
    uint32_t frame_bytes = 0;   // F
    uint32_t saved_end = 0;     // align16(8 * saved registers)
    uint32_t saved_gprs = 0;    // bit r: x<r> saved by the prologue
    uint32_t saved_vecs = 0;    // bit r: d<r> saved by the prologue
    uint32_t max_scratch = 0;
    uint32_t prologue_insts = 0;
    uint32_t stack_bytes = 0;   // worst case below the caller's sp (own frame + deepest callee chain)
    uint32_t depth = 0;         // call depth below this span
    std::vector<uint32_t> callees;
};

struct Arm64Certificate {
    Digest sha256_code{};
    Digest sha256_ir{};
    uint64_t code_size = 0;
    uint64_t inst_count = 0;
    uint32_t used_gprs = 0;
    uint32_t used_vecs = 0;
    bool writes_memory = false;
    bool verified = false;
    std::vector<Diagnostic> diagnostics;
    std::vector<Arm64DecodedInst> listing;
    // ---- JOT-ARM64-CERT/2 (extended policy only; all zero / empty for the legacy leaf) ----
    bool extended = false;
    bool call_graph = false;
    uint32_t fn_count = 1;
    uint32_t call_graph_depth = 0;
    uint32_t call_graph_max_stack = 0;
    bool has_frame = false;      // entry span
    uint32_t frame_bytes = 0;    // entry span F
    uint32_t saved_gprs = 0;     // entry span
    uint32_t saved_vecs = 0;     // entry span
    uint32_t policy_max_depth = 0, policy_max_stack = 0;
    std::vector<Arm64SpanCert> spans;
    uint32_t pool_offset = 0, pool_size = 0;  // constant pool behind the code (hashed if there is one)
    // ---- Phase 4.2.5 real time (JOT-ARM64-CERT/2; hashed iff rt.any()) ----
    Arm64RtPolicy rt{};                  // the policy the certificate was verified under
    uint64_t wcet_upper_cycles = 0;    // proven upper bound of one invocation (0: not analysed / not derivable)
    Digest cert_digest{};
};

inline Digest compute_arm64_cert_digest(const Arm64Certificate& c) {
    Sha256 h;
    h.update(c.extended ? "JOT-ARM64-CERT/2" : "JOT-ARM64-CERT/1");
    h.update(c.sha256_code);
    h.update(c.sha256_ir);
    h.update_u64(c.code_size);
    h.update_u64(c.inst_count);
    h.update_u32(c.used_gprs);
    h.update_u32(c.used_vecs);
    h.update_u8(c.writes_memory ? 1 : 0);
    h.update_u8(c.verified ? 1 : 0);
    h.update_u32(static_cast<uint32_t>(c.diagnostics.size()));
    for (const Diagnostic& d : c.diagnostics) {
        ir_detail::hash_str(h, d.code);
        ir_detail::hash_str(h, d.where);
        ir_detail::hash_str(h, d.message);
    }
    h.update_u32(static_cast<uint32_t>(c.listing.size()));
    for (const Arm64DecodedInst& i : c.listing) {
        h.update_u64(i.offset);
        h.update_u32(i.word);
        ir_detail::hash_str(h, i.mnemonic);
        h.update_u8(static_cast<uint8_t>(i.flow));
        h.update_u64(static_cast<uint64_t>(i.target));
        h.update_u32(i.used_gprs);
        h.update_u32(i.used_vecs);
        h.update_u8(i.writes_mem ? 1 : 0);
    }
    if (c.extended) {
        h.update_u8(c.call_graph ? 1 : 0);
        h.update_u32(c.fn_count);
        h.update_u32(c.call_graph_depth);
        h.update_u32(c.call_graph_max_stack);
        h.update_u8(c.has_frame ? 1 : 0);
        h.update_u32(c.frame_bytes);
        h.update_u32(c.saved_gprs);
        h.update_u32(c.saved_vecs);
        h.update_u32(c.policy_max_depth);
        h.update_u32(c.policy_max_stack);
        h.update_u32(static_cast<uint32_t>(c.spans.size()));
        for (const Arm64SpanCert& s : c.spans) {
            ir_detail::hash_str(h, s.name);
            h.update_u32(s.offset);
            h.update_u32(s.size);
            h.update_u8(s.has_frame ? 1 : 0);
            h.update_u32(s.frame_bytes);
            h.update_u32(s.saved_end);
            h.update_u32(s.saved_gprs);
            h.update_u32(s.saved_vecs);
            h.update_u32(s.max_scratch);
            h.update_u32(s.prologue_insts);
            h.update_u32(s.stack_bytes);
            h.update_u32(s.depth);
            h.update_u32(static_cast<uint32_t>(s.callees.size()));
            for (uint32_t k : s.callees) h.update_u32(k);
        }
    }
    if (c.pool_offset != 0 || c.pool_size != 0) {  // both formats; without a pool the digest stays that of a certificate without one
        h.update("const-pool");
        h.update_u32(c.pool_offset);
        h.update_u32(c.pool_size);
    }
    if (c.extended && c.rt.any()) {  // Phase 4.2.5: without real-time requirements the digest is unchanged
        h.update("rt-wcet");
        h.update_u8(c.rt.zero_alloc ? 1 : 0);
        h.update_u64(c.rt.wcet_budget);
        h.update_u32(c.rt.granted_caps);
        for (uint64_t m : c.rt.gpr_max) h.update_u64(m);
        h.update_u64(c.wcet_upper_cycles);
    }
    return h.finish();
}

// A legacy certificate (JOT-ARM64-CERT/1) never has a constant pool, whatever its digest says. The real-time fields are
// hashed only when real-time requirements were declared (extended && rt.any()); every other certificate carries the
// default policy and no WCET bound, so an injected rt.* or wcet_upper_cycles can never ride along unhashed.
inline bool arm64_certificate_intact(const Arm64Certificate& c) {
    if (!c.extended && (c.pool_offset != 0 || c.pool_size != 0)) return false;
    if (!(c.extended && c.rt.any()) && (c.rt != Arm64RtPolicy{} || c.wcet_upper_cycles != 0)) return false;
    return compute_arm64_cert_digest(c) == c.cert_digest;
}

// AAPCS64 register classes enforced by the TCB.
inline constexpr uint32_t kArm64CalleeSavedGprs = 0x3FF80000u;  // x19..x28 + x29 (fp)
inline constexpr uint32_t kArm64LinkReg = 1u << 30;             // x30 (lr)
inline constexpr uint32_t kArm64PlatformReg = 1u << 18;         // x18
inline constexpr uint32_t kArm64CalleeSavedVecs = 0x0000FF00u;  // v8..v15
inline constexpr uint32_t kArm64VolatileGprs = 0x0003FFFFu;     // x0..x17
inline constexpr uint32_t kArm64VolatileVecs = 0xFFFF00FFu;     // v0..v7, v16..v31

namespace arm64_detail {

enum class Op : uint8_t {
    Invalid,
    Adr,                    // adr xd, <constant pool>: imm = byte offset in the code buffer
    MovWide, AddSubImm, AddSubReg, LogImm, LogReg, Ubfm, Sbfm, Csel, Csinc, Nop, Dmb, Prfm,
    DivUS, ShiftV, MaddSub, Mulh, Rbit, Rev, Clz,
    B, Bcond, Cbz, Ret, Bl,
    LdSt, LdpStp,
    V3,                     // vector three-same (vk: VK)
    V2,                     // vector two-register misc (vk: VK)
    DupElem, DupGen, InsGen, InsElem, Umov, MoviOnes, FaddpS, Addv8b, Addv4s, ShlV,
    // scalar FP (fd: double)
    FaddS, FsubS, FmulS, FdivS, FmaddS, FminnmS, FmaxnmS, FminS, FmaxS, FmovSS, FmovSW, FmovWS,
    FabsS, FnegS, FsqrtS, FcvtSD, FcvtDS, Fcmp, Fcsel, Scvtf, Fcvtzs, FmovXD, FmovDX,
};

// vector op kinds (V3 / V2)
enum class VK : uint8_t {
    Fadd, Fsub, Fmul, Fdiv, Fmla, Fminnm, Fmaxnm, Fmin, Fmax, Faddp, Fcmgt,
    Add, Sub, Mul, Cmhi, Cmgt, And, Orr, Eor, Bsl,
    Fsqrt, Fabs, Fneg, Not, Cnt,
    CmeqB, AddpB, CmltB0,   // 16 byte lanes
    Smull, Smull2, Saddlp, FcvtzsV,  // Phase 3.3: 8b / 16b -> 8h, 8h -> 4s, 4s -> 4s
};

enum class AddrMode : uint8_t { UImm, Reg, Post, Pre };

struct Inst {
    Op op = Op::Invalid;
    bool sf = true;            // 64-bit integer operation
    uint8_t rd = 0, rn = 0, rm = 0, ra = 0, rt2 = 0;
    uint8_t opc = 0;           // movwide opc / logical opc / div,shift,1-src opcode
    bool sub = false, setflags = false;
    bool neg = false;          // logical: N (orn) ; maddsub: msub ; mulh: unsigned
    uint8_t shift = 0, amount = 0;
    uint64_t imm = 0;          // decoded immediate
    uint8_t immr = 0, imms = 0;
    uint8_t cond = 0;
    int64_t boff = 0;          // branch byte displacement
    // load / store
    bool load = false, vreg = false;
    uint8_t width = 0;         // access bytes: 1, 2, 4, 8, 16
    AddrMode am = AddrMode::UImm;
    int64_t ofs = 0;           // uimm (scaled) or post-index displacement / pair offset
    uint8_t ext = 0, ext_shift = 0;
    uint8_t lane = 0, lane2 = 0;
    // SIMD / FP
    VK vk = VK::Fadd;
    bool fd = false;           // binary64 (d / 2d) form
    bool b16 = false;          // 16b logical / bytewise form
    // TCB view
    std::string mnem;
    uint32_t gprs = 0, vecs = 0;
    bool sp = false, writes_mem = false;
    bool sp_base = false;      // load / store / pair with base sp
    std::string code, msg;     // non-empty code: rejected
};

inline uint32_t bits(uint32_t w, int hi, int lo) { return (w >> lo) & ((1u << (hi - lo + 1)) - 1u); }

inline int64_t sext(uint64_t v, int n) {
    const uint64_t m = uint64_t(1) << (n - 1);
    v &= (n == 64) ? ~uint64_t(0) : ((uint64_t(1) << n) - 1);
    return static_cast<int64_t>((v ^ m) - m);
}

inline uint64_t ones(unsigned n) { return n >= 64 ? ~uint64_t(0) : ((uint64_t(1) << n) - 1); }

inline const char* kCondName[16] = {"eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc",
                                    "hi", "ls", "ge", "lt", "gt", "le", "al", "nv"};

inline std::string gname(unsigned r, bool sf) {
    if (r == 31) return sf ? "xzr" : "wzr";
    return std::format("{}{}", sf ? 'x' : 'w', r);
}
inline std::string spname(unsigned r, bool sf) {
    if (r == 31) return sf ? "sp" : "wsp";
    return gname(r, sf);
}

// DecodeBitMasks (logical immediate). Returns false for reserved encodings.
inline bool decode_bitmask(bool sf, unsigned N, unsigned immr, unsigned imms, uint64_t& out) {
    const unsigned combined = (N << 6) | (~imms & 0x3Fu);
    if (combined == 0) return false;
    const int len = std::bit_width(combined) - 1;
    if (len < 1) return false;
    if (!sf && N) return false;
    const unsigned levels = unsigned(ones(unsigned(len)));
    if ((imms & levels) == levels) return false;
    const unsigned S = imms & levels, R = immr & levels;
    const unsigned esize = 1u << len;
    const uint64_t welem = ones(S + 1);
    const uint64_t emask = ones(esize);
    uint64_t rot = welem;
    if (R != 0) rot = ((welem >> R) | (welem << (esize - R))) & emask;
    uint64_t v = 0;
    for (unsigned i = 0; i < 64; i += esize) v |= rot << i;
    out = sf ? v : (v & 0xFFFFFFFFull);
    return true;
}

struct Dec {
    Inst I;
    void g(unsigned r) {
        if (r != 31) I.gprs |= 1u << r;
    }
    void gsp(unsigned r) {  // SP-encoded operand slot
        if (r == 31) I.sp = true;
        else I.gprs |= 1u << r;
    }
    void v(unsigned r) { I.vecs |= 1u << r; }
    Inst& reject(std::string code, std::string mnem, std::string msg) {
        I.op = Op::Invalid;
        I.code = std::move(code);
        I.mnem = std::move(mnem);
        I.msg = std::move(msg);
        return I;
    }
};

inline std::string vreg_q(unsigned r) { return std::format("v{}.4s", r); }
inline std::string varr(unsigned r, bool d) { return std::format("v{}.{}", r, d ? "2d" : "4s"); }
inline char fpc(bool d) { return d ? 'd' : 's'; }

inline const char* vk_name(VK k) {
    switch (k) {
        case VK::Fadd: return "fadd";
        case VK::Fsub: return "fsub";
        case VK::Fmul: return "fmul";
        case VK::Fdiv: return "fdiv";
        case VK::Fmla: return "fmla";
        case VK::Fminnm: return "fminnm";
        case VK::Fmaxnm: return "fmaxnm";
        case VK::Fmin: return "fmin";
        case VK::Fmax: return "fmax";
        case VK::Faddp: return "faddp";
        case VK::Fcmgt: return "fcmgt";
        case VK::Add: return "add";
        case VK::Sub: return "sub";
        case VK::Mul: return "mul";
        case VK::Cmhi: return "cmhi";
        case VK::Cmgt: return "cmgt";
        case VK::And: return "and";
        case VK::Orr: return "orr";
        case VK::Eor: return "eor";
        case VK::Bsl: return "bsl";
        case VK::Fsqrt: return "fsqrt";
        case VK::Fabs: return "fabs";
        case VK::Fneg: return "fneg";
        case VK::Not: return "mvn";
        case VK::Cnt: return "cnt";
        case VK::CmeqB: return "cmeq";
        case VK::AddpB: return "addp";
        case VK::CmltB0: return "cmlt";
        case VK::Smull: return "smull";
        case VK::Smull2: return "smull2";
        case VK::Saddlp: return "saddlp";
        case VK::FcvtzsV: return "fcvtzs";
    }
    return "?";
}

inline Inst decode(uint32_t w, int64_t pc) {
    Dec D;
    Inst& I = D.I;
    const unsigned rd = bits(w, 4, 0), rn = bits(w, 9, 5), rm = bits(w, 20, 16);
    I.rd = uint8_t(rd);
    I.rn = uint8_t(rn);
    I.rm = uint8_t(rm);

    if (w == 0xD503201Fu) {
        I.op = Op::Nop;
        I.mnem = "nop";
        return I;
    }
    if (w == 0xD5033ABFu) {  // the store fence of fence.store(): the one barrier of the subset, no register or memory effect
        I.op = Op::Dmb;
        I.mnem = "dmb ishst";
        return I;
    }
    if (w == 0xD65F03C0u) {
        I.op = Op::Ret;
        I.mnem = "ret";
        return I;
    }
    if ((w & 0xFFFF0000u) == 0) {
        return D.reject("hazard.trap", std::format("udf #{}", w & 0xFFFFu), "permanently undefined (udf) traps");
    }
    // ---------------------------------------------------------------- exception generation
    if ((w & 0xFF000000u) == 0xD4000000u) {
        const unsigned opc = bits(w, 23, 21), ll = bits(w, 1, 0), imm16 = bits(w, 20, 5);
        if (opc == 0 && ll == 1) return D.reject("hazard.syscall", std::format("svc #{}", imm16), "supervisor call forbidden by @cap.grant(none)");
        if (opc == 0 && ll == 2) return D.reject("hazard.syscall", std::format("hvc #{}", imm16), "hypervisor call forbidden by @cap.grant(none)");
        if (opc == 0 && ll == 3) return D.reject("hazard.syscall", std::format("smc #{}", imm16), "secure monitor call forbidden by @cap.grant(none)");
        if (opc == 1) return D.reject("hazard.trap", std::format("brk #{}", imm16), "breakpoint trap is not allowed in a verified unit");
        if (opc == 2) return D.reject("hazard.trap", std::format("hlt #{}", imm16), "halting debug trap is not allowed in a verified unit");
        if (opc == 5) return D.reject("hazard.privileged", "dcps", "debug state change is privileged");
        return D.reject("decode.unallocated", std::format(".word 0x{:08x}", w), "unallocated exception-generation encoding");
    }
    // ---------------------------------------------------------------- system
    if ((w & 0xFFC00000u) == 0xD5000000u) {
        const unsigned L = bits(w, 21, 21), op0 = bits(w, 20, 19), op1 = bits(w, 18, 16), crn = bits(w, 15, 12),
                       crm = bits(w, 11, 8), op2 = bits(w, 7, 5);
        if (op0 == 1) {
            if (crn == 7) {
                const bool ic = (crm == 1 || crm == 5), at = (crm == 8 || crm == 9);
                if (ic) return D.reject("hazard.privileged", "ic", "instruction-cache maintenance (sys) is outside the verified subset");
                if (at) return D.reject("hazard.privileged", "at", "address translation (sys) is privileged");
                std::string name = "dc";
                if (op1 == 3 && crm == 14 && op2 == 1) name = "dc civac";
                else if (op1 == 3 && crm == 10 && op2 == 1) name = "dc cvac";
                else if (op1 == 3 && crm == 11 && op2 == 1) name = "dc cvau";
                else if (op1 == 0 && crm == 6) name = "dc ivac";
                else if (op1 == 3 && crm == 4 && op2 == 1) name = "dc zva";
                return D.reject("hazard.rowhammer", name, "data-cache maintenance by VA/set-way is a Rowhammer / cache side-channel primitive");
            }
            if (crn == 8) return D.reject("hazard.privileged", "tlbi", "TLB maintenance is privileged");
            return D.reject("hazard.privileged", L ? "sysl" : "sys", "system instruction is outside the verified subset");
        }
        if (op0 >= 2) {
            return D.reject("hazard.privileged", L ? std::format("mrs {}", gname(rd, true)) : std::format("msr ..., {}", gname(rd, true)),
                            "system-register access (msr/mrs) is forbidden");
        }
        if (crn == 4) return D.reject("hazard.privileged", "msr (immediate)", "PSTATE write (msr immediate) is forbidden");
        if (crn == 2) {
            const unsigned hint = (crm << 3) | op2;
            if (hint == 2 || hint == 3) return D.reject("hazard.privileged", hint == 2 ? "wfe" : "wfi", "wait-for-event/interrupt hint is not allowed");
            return D.reject("isa.unsupported", std::format("hint #{}", hint), "hint instruction outside the verified subset (only nop)");
        }
        if (crn == 3) return D.reject("isa.unsupported", "barrier", "barrier / clrex outside the verified subset (only dmb ishst)");
        return D.reject("decode.unallocated", std::format(".word 0x{:08x}", w), "unallocated system encoding");
    }
    // ---------------------------------------------------------------- branch (register)
    if ((w & 0xFE000000u) == 0xD6000000u) {
        const unsigned opc = bits(w, 24, 21), op3 = bits(w, 15, 10);
        switch (opc) {
            case 0: return D.reject("hazard.indirect_branch", std::format("br {}", gname(rn, true)), "indirect branch (Spectre v2 / CFI)");
            case 1: return D.reject("abi.call", std::format("blr {}", gname(rn, true)), "indirect call: verified units are leaf functions");
            case 2:
                if (op3 == 2) return D.reject("hazard.indirect_branch", "retaa", "pointer-authenticated return is outside the verified subset");
                if (op3 == 3) return D.reject("hazard.indirect_branch", "retab", "pointer-authenticated return is outside the verified subset");
                return D.reject("hazard.indirect_branch", std::format("ret {}", gname(rn, true)),
                                "ret through a register other than x30 is an indirect branch");
            case 4: return D.reject("hazard.privileged", "eret", "exception return is privileged");
            case 5: return D.reject("hazard.privileged", "drps", "debug restore is privileged");
            case 8: return D.reject("hazard.indirect_branch", "braa", "authenticated indirect branch");
            case 9: return D.reject("abi.call", "blraa", "authenticated indirect call");
            default: return D.reject("hazard.indirect_branch", std::format(".word 0x{:08x}", w), "branch-register class encoding");
        }
    }
    // ---------------------------------------------------------------- b / bl
    if ((w & 0x7C000000u) == 0x14000000u) {
        const int64_t off = sext(bits(w, 25, 0), 26) * 4;
        I.boff = off;
        if (w >> 31) {
            I.op = Op::Bl;  // admitted only under the call-graph policy (verify_arm64_machine_code)
            I.mnem = std::format("bl 0x{:04x}", pc + off);
            return I;
        }
        I.op = Op::B;
        I.mnem = std::format("b 0x{:04x}", pc + off);
        return I;
    }
    // ---------------------------------------------------------------- b.cond
    if ((w & 0xFF000000u) == 0x54000000u) {
        if (bits(w, 4, 4)) return D.reject("isa.unsupported", "bc.cond", "consistent conditional branch (FEAT_HBC) outside the subset");
        I.cond = uint8_t(bits(w, 3, 0));
        I.boff = sext(bits(w, 23, 5), 19) * 4;
        if (I.cond == 15) return D.reject("isa.unsupported", "b.nv", "b.nv is outside the verified subset");
        I.op = Op::Bcond;
        I.mnem = std::format("b.{} 0x{:04x}", kCondName[I.cond], pc + I.boff);
        return I;
    }
    // ---------------------------------------------------------------- cbz / cbnz / tbz
    if ((w & 0x7E000000u) == 0x34000000u) {
        I.sf = (w >> 31) != 0;
        I.sub = bits(w, 24, 24) != 0;  // cbnz
        I.boff = sext(bits(w, 23, 5), 19) * 4;
        I.op = Op::Cbz;
        D.g(rd);
        I.mnem = std::format("{} {}, 0x{:04x}", I.sub ? "cbnz" : "cbz", gname(rd, I.sf), pc + I.boff);
        return I;
    }
    if ((w & 0x7E000000u) == 0x36000000u) return D.reject("isa.unsupported", "tbz/tbnz", "test-bit branch outside the verified subset");
    // ---------------------------------------------------------------- pc-relative
    if ((w & 0x1F000000u) == 0x10000000u) {
        return D.reject("abi.pc_relative", std::format("{} {}", (w >> 31) ? "adrp" : "adr", gname(rd, true)),
                        "PC-relative address formation (data must never live inside a code unit)");
    }
    if ((w & 0x3B000000u) == 0x18000000u) {
        return D.reject("abi.pc_relative", "ldr (literal)", "PC-relative literal load (data must never live inside a code unit)");
    }
    // ---------------------------------------------------------------- load / store pair
    if ((w & 0x3A000000u) == 0x28000000u) {
        const unsigned opc = bits(w, 31, 30), V = bits(w, 26, 26), mode = bits(w, 24, 23), L = bits(w, 22, 22);
        const bool xform = opc == 2 && V == 0, dform = opc == 1 && V == 1;
        if (rn == 31 && xform && ((mode == 3 && L == 0) || (mode == 1 && L != 0))) {
            // stp x, x, [sp, #imm7*8]! (pre-index) / ldp x, x, [sp], #imm7*8 (post-index): sp write-back. Only the
            // canonical `stp x29, x30, [sp, #-F]!` prologue / `ldp x29, x30, [sp], #F` epilogue of a verified frame uses it.
            const unsigned rt2 = bits(w, 14, 10);
            I.op = Op::LdpStp;
            I.load = L != 0;
            I.am = mode == 3 ? AddrMode::Pre : AddrMode::Post;
            I.width = 8;
            I.rt2 = uint8_t(rt2);
            I.ofs = sext(bits(w, 21, 15), 7) * 8;
            I.sp_base = true;
            I.sp = true;
            if (I.load && rt2 == rd) {
                return D.reject("decode.unpredictable", std::format("ldp x{0}, x{0}, [sp], #{1}", rd, I.ofs),
                                "ldp with Rt == Rt2 is CONSTRAINED UNPREDICTABLE");
            }
            D.g(rd);
            D.g(rt2);
            I.mnem = I.am == AddrMode::Pre ? std::format("stp {}, {}, [sp, #{}]!", gname(rd, true), gname(rt2, true), I.ofs)
                                           : std::format("ldp {}, {}, [sp], #{}", gname(rd, true), gname(rt2, true), I.ofs);
            return I;
        }
        if (rn == 31 && mode == 2 && (xform || dform)) {
            // stp / ldp x|d, [sp, #imm7*8] (signed offset): only legal inside a verified spill frame
            const unsigned rt2 = bits(w, 14, 10);
            I.op = Op::LdpStp;
            I.load = L != 0;
            I.vreg = dform;
            I.width = 8;
            I.rt2 = uint8_t(rt2);
            I.ofs = sext(bits(w, 21, 15), 7) * 8;
            I.sp_base = true;
            if (I.load && rt2 == rd) {
                return D.reject("decode.unpredictable", std::format("ldp {0}{1}, {0}{1}, [sp]", dform ? 'd' : 'x', rd),
                                "ldp with Rt == Rt2 is CONSTRAINED UNPREDICTABLE");
            }
            if (dform) {
                D.v(rd);
                D.v(rt2);
            } else {
                D.g(rd);
                D.g(rt2);
            }
            const std::string r1 = dform ? std::format("d{}", rd) : gname(rd, true), r2 = dform ? std::format("d{}", rt2) : gname(rt2, true);
            I.mnem = I.ofs ? std::format("{} {}, {}, [sp, #{}]", I.load ? "ldp" : "stp", r1, r2, I.ofs)
                           : std::format("{} {}, {}, [sp]", I.load ? "ldp" : "stp", r1, r2);
            return I;
        }
        if (rn == 31) return D.reject("abi.stack", (w & (1u << 22)) ? "ldp [sp]" : "stp [sp]", "stack access: verified units are zero-stack leaves");
        return D.reject("isa.unsupported", (w & (1u << 22)) ? "ldp" : "stp", "load/store pair outside the verified subset");
    }
    // ---------------------------------------------------------------- load / store register
    const bool ld_uimm = (w & 0x3B000000u) == 0x39000000u;
    const bool ld_other = (w & 0x3B200000u) == 0x38000000u;
    const bool ld_reg = (w & 0x3B200C00u) == 0x38200800u;
    if (ld_uimm || ld_other || ld_reg) {
        const unsigned size = bits(w, 31, 30), V = bits(w, 26, 26), opc = bits(w, 23, 22);
        const unsigned rt = rd;
        const bool prfm = size == 3 && V == 0 && opc == 2;
        if (rn == 31 && (!ld_uimm || prfm)) {
            return D.reject("abi.stack", std::format(".word 0x{:08x} ([sp])", w), "sp-based memory access: verified units are zero-stack leaves");
        }
        if (ld_other) {
            const unsigned mode = bits(w, 11, 10);
            if (mode == 0) return D.reject("isa.unsupported", "ldur/stur", "unscaled-offset form outside the verified subset");
            if (mode == 2) return D.reject("isa.unsupported", "ldtr/sttr", "unprivileged load/store outside the verified subset");
            if (mode == 3) return D.reject("isa.unsupported", "ldr/str (pre-index)", "pre-index form outside the verified subset");
        }
        // prfm (unsigned immediate only)
        if (prfm) {
            if (!ld_uimm) return D.reject("isa.unsupported", "prfm (register)", "only prfm [Xn, #uimm] is in the verified subset");
            const unsigned type = bits(rt, 4, 3), target = bits(rt, 2, 1);
            if (type == 3 || target == 3) return D.reject("isa.unsupported", std::format("prfm #{}", rt), "reserved prefetch operation");
            I.op = Op::Prfm;
            I.ofs = int64_t(bits(w, 21, 10)) * 8;
            D.g(rn);
            static const char* kType[3] = {"pld", "pli", "pst"};
            I.mnem = std::format("prfm {}l{}{}, [{}, #{}]", kType[type], target + 1, (rt & 1) ? "strm" : "keep", gname(rn, true), I.ofs);
            return I;
        }
        unsigned scale = 0;
        char rc = 0;
        const char* sfx = "";
        if (V == 1 && size == 0 && (opc == 2 || opc == 3)) {
            scale = 4, rc = 'q', I.load = (opc == 3);
        } else if (V == 1 && size == 2 && opc <= 1) {
            scale = 2, rc = 's', I.load = (opc == 1);
        } else if (V == 1 && size == 3 && opc <= 1) {
            scale = 3, rc = 'd', I.load = (opc == 1);
        } else if (V == 0 && size == 2 && opc <= 1) {
            scale = 2, rc = 'w', I.load = (opc == 1);
        } else if (V == 0 && size == 3 && opc <= 1) {
            scale = 3, rc = 'x', I.load = (opc == 1);
        } else if (V == 0 && size == 1 && opc <= 1) {
            scale = 1, rc = 'w', I.load = (opc == 1), sfx = "h";
        } else if (V == 0 && size == 0 && opc <= 1) {
            scale = 0, rc = 'w', I.load = (opc == 1), sfx = "b";
        } else {
            return D.reject("isa.unsupported", std::format(".word 0x{:08x} (ld/st size={} V={} opc={})", w, size, V, opc),
                            "load/store data type outside the verified subset (q, d, s, x, w, h, b only)");
        }
        I.op = Op::LdSt;
        I.vreg = (V == 1);
        I.width = uint8_t(1u << scale);
        I.sf = (rc == 'x');
        I.sp_base = rn == 31;
        I.writes_mem = !I.load && !I.sp_base;
        const std::string tname = I.vreg ? std::format("{}{}", rc, rt) : gname(rt, rc == 'x');
        if (I.vreg) D.v(rt);
        else D.g(rt);
        if (!I.sp_base) D.g(rn);
        const std::string mn = std::format("{}{}", I.load ? "ldr" : "str", sfx);
        const std::string base = I.sp_base ? std::string("sp") : gname(rn, true);
        if (ld_uimm) {
            I.am = AddrMode::UImm;
            I.ofs = int64_t(bits(w, 21, 10)) << scale;
            I.mnem = I.ofs ? std::format("{} {}, [{}, #{}]", mn, tname, base, I.ofs) : std::format("{} {}, [{}]", mn, tname, base);
        } else if (ld_other) {
            I.am = AddrMode::Post;
            I.ofs = sext(bits(w, 20, 12), 9);
            if (!I.vreg && rt == rn) {
                return D.reject("decode.unpredictable", std::format("{} {}, [{}], #{}", mn, tname, gname(rn, true), I.ofs),
                                "post-index writeback with Rt == Rn is CONSTRAINED UNPREDICTABLE");
            }
            I.mnem = std::format("{} {}, [{}], #{}", mn, tname, gname(rn, true), I.ofs);
        } else {
            I.am = AddrMode::Reg;
            const unsigned option = bits(w, 15, 13), S = bits(w, 12, 12);
            if (option != 2 && option != 3 && option != 6 && option != 7) {
                return D.reject("decode.unallocated", std::format("{} (reg, option={})", mn, option), "reserved register-offset extend option");
            }
            I.ext = uint8_t(option);
            I.ext_shift = uint8_t(S ? scale : 0);
            D.g(rm);
            static const char* kExt[8] = {"", "", "uxtw", "lsl", "", "", "sxtw", "sxtx"};
            const std::string idx = gname(rm, (option & 1) != 0);
            if (option == 3 && !S) I.mnem = std::format("{} {}, [{}, {}]", mn, tname, gname(rn, true), idx);
            else if (S) I.mnem = std::format("{} {}, [{}, {}, {} #{}]", mn, tname, gname(rn, true), idx, kExt[option], scale);
            else I.mnem = std::format("{} {}, [{}, {}, {}]", mn, tname, gname(rn, true), idx, kExt[option]);
        }
        return I;
    }
    if ((w & 0x0A000000u) == 0x08000000u) {
        return D.reject("isa.unsupported", std::format(".word 0x{:08x} (load/store)", w), "load/store class outside the verified subset");
    }
    // ---------------------------------------------------------------- data processing (immediate)
    if ((w & 0x1F800000u) == 0x11000000u) {  // add/sub immediate
        I.op = Op::AddSubImm;
        I.sf = (w >> 31) != 0;
        I.sub = bits(w, 30, 30) != 0;
        I.setflags = bits(w, 29, 29) != 0;
        const unsigned sh = bits(w, 22, 22);
        I.imm = uint64_t(bits(w, 21, 10)) << (sh ? 12 : 0);
        D.gsp(rn);
        if (I.setflags) D.g(rd);
        else D.gsp(rd);
        const char* base = I.sub ? "sub" : "add";
        const std::string imm = sh ? std::format("#{}, lsl #12", bits(w, 21, 10)) : std::format("#{}", I.imm);
        if (I.setflags && rd == 31) I.mnem = std::format("{} {}, {}", I.sub ? "cmp" : "cmn", spname(rn, I.sf), imm);
        else I.mnem = std::format("{}{} {}, {}, {}", base, I.setflags ? "s" : "", I.setflags ? gname(rd, I.sf) : spname(rd, I.sf), spname(rn, I.sf), imm);
        return I;
    }
    if ((w & 0x1F800000u) == 0x11800000u) return D.reject("isa.unsupported", "addg/subg", "tagged add/sub outside the verified subset");
    if ((w & 0x1F800000u) == 0x12000000u) {  // logical immediate
        I.sf = (w >> 31) != 0;
        I.opc = uint8_t(bits(w, 30, 29));
        const unsigned N = bits(w, 22, 22);
        I.immr = uint8_t(bits(w, 21, 16));
        I.imms = uint8_t(bits(w, 15, 10));
        // ANDS (immediate) is verified only as its TST alias (Rd = xzr / wzr): flags-only, no register written.
        if (I.opc == 3 && rd != 31) return D.reject("isa.unsupported", "ands (immediate)", "only the tst alias of ands (rd = zr) is in the verified subset");
        if (!I.sf && N != 0) return D.reject("decode.unallocated", "logical (immediate, 32-bit, N=1)", "reserved logical-immediate encoding");
        if (!decode_bitmask(I.sf, N, I.immr, I.imms, I.imm)) {
            return D.reject("decode.unallocated", "and/orr/eor/tst (immediate)", "reserved logical-immediate bitmask encoding");
        }
        I.op = Op::LogImm;
        D.g(rn);
        if (I.opc == 3) {
            I.setflags = true;
            I.mnem = std::format("tst {}, #0x{:x}", gname(rn, I.sf), I.imm);
            return I;
        }
        D.gsp(rd);
        static const char* kL[3] = {"and", "orr", "eor"};
        I.mnem = std::format("{} {}, {}, #0x{:x}", kL[I.opc], spname(rd, I.sf), gname(rn, I.sf), I.imm);
        return I;
    }
    if ((w & 0x1F800000u) == 0x12800000u) {  // move wide
        I.sf = (w >> 31) != 0;
        I.opc = uint8_t(bits(w, 30, 29));
        const unsigned hw = bits(w, 22, 21), imm16 = bits(w, 20, 5);
        if (I.opc == 1) return D.reject("decode.unallocated", "movwide opc=01", "unallocated move-wide encoding");
        if (!I.sf && hw >= 2) return D.reject("decode.unallocated", "movwide (32-bit, hw>=2)", "unallocated move-wide shift");
        I.op = Op::MovWide;
        I.amount = uint8_t(hw * 16);
        I.imm = uint64_t(imm16);
        D.g(rd);
        static const char* kM[4] = {"movn", "?", "movz", "movk"};
        I.mnem = hw ? std::format("{} {}, #0x{:x}, lsl #{}", kM[I.opc], gname(rd, I.sf), imm16, hw * 16)
                    : std::format("{} {}, #0x{:x}", kM[I.opc], gname(rd, I.sf), imm16);
        return I;
    }
    if ((w & 0x1F800000u) == 0x13000000u) {  // bitfield
        I.sf = (w >> 31) != 0;
        const unsigned opc = bits(w, 30, 29), N = bits(w, 22, 22);
        I.immr = uint8_t(bits(w, 21, 16));
        I.imms = uint8_t(bits(w, 15, 10));
        if (opc == 1 || opc == 3) return D.reject("isa.unsupported", "bfm", "only ubfm / sbfm are in the verified subset");
        if (N != (I.sf ? 1u : 0u) || (!I.sf && (I.immr >= 32 || I.imms >= 32))) {
            return D.reject("decode.unallocated", opc == 2 ? "ubfm" : "sbfm", "reserved bitfield encoding");
        }
        D.g(rn);
        D.g(rd);
        const unsigned ds = I.sf ? 64 : 32;
        if (opc == 2) {
            I.op = Op::Ubfm;
            if (!I.sf && I.immr == 0 && (I.imms == 7 || I.imms == 15)) I.mnem = std::format("{} {}, {}", I.imms == 7 ? "uxtb" : "uxth", gname(rd, false), gname(rn, false));
            else if (I.imms == ds - 1) I.mnem = std::format("lsr {}, {}, #{}", gname(rd, I.sf), gname(rn, I.sf), I.immr);
            else if (I.imms + 1u == I.immr) I.mnem = std::format("lsl {}, {}, #{}", gname(rd, I.sf), gname(rn, I.sf), ds - 1 - I.imms);
            else if (I.imms >= I.immr) I.mnem = std::format("ubfx {}, {}, #{}, #{}", gname(rd, I.sf), gname(rn, I.sf), I.immr, I.imms - I.immr + 1);
            else I.mnem = std::format("ubfm {}, {}, #{}, #{}", gname(rd, I.sf), gname(rn, I.sf), I.immr, I.imms);
        } else {
            I.op = Op::Sbfm;
            if (I.imms == ds - 1) I.mnem = std::format("asr {}, {}, #{}", gname(rd, I.sf), gname(rn, I.sf), I.immr);
            else if (I.immr == 0 && (I.imms == 7 || I.imms == 15 || (I.sf && I.imms == 31)))
                I.mnem = std::format("{} {}, {}", I.imms == 7 ? "sxtb" : I.imms == 15 ? "sxth" : "sxtw", gname(rd, I.sf), gname(rn, false));
            else if (I.imms >= I.immr) I.mnem = std::format("sbfx {}, {}, #{}, #{}", gname(rd, I.sf), gname(rn, I.sf), I.immr, I.imms - I.immr + 1);
            else I.mnem = std::format("sbfm {}, {}, #{}, #{}", gname(rd, I.sf), gname(rn, I.sf), I.immr, I.imms);
        }
        return I;
    }
    if ((w & 0x1F800000u) == 0x13800000u) return D.reject("isa.unsupported", "extr", "extract outside the verified subset");
    // ---------------------------------------------------------------- data processing (register)
    if ((w & 0x1F000000u) == 0x0A000000u) {  // logical shifted register
        I.sf = (w >> 31) != 0;
        I.opc = uint8_t(bits(w, 30, 29));
        I.shift = uint8_t(bits(w, 23, 22));
        I.amount = uint8_t(bits(w, 15, 10));
        I.neg = bits(w, 21, 21) != 0;
        // ANDS (shifted register) is verified only as its TST alias (Rd = xzr / wzr): flags-only, no register written.
        if ((I.opc == 3 && (I.neg || rd != 31)) || (I.neg && I.opc != 1 && I.opc != 3)) {
            return D.reject("isa.unsupported", "ands/bic/bics/eon", "only and/orr/eor/orn (register) and the tst alias of ands are in the verified subset");
        }
        if (!I.sf && I.amount >= 32) return D.reject("decode.unallocated", "logical (32-bit, imm6>=32)", "reserved shift amount");
        I.op = Op::LogReg;
        D.g(rn);
        D.g(rm);
        D.g(rd);
        if (I.opc == 3) {
            static const char* kS3[4] = {"lsl", "lsr", "asr", "ror"};
            I.setflags = true;
            I.mnem = I.amount ? std::format("tst {}, {}, {} #{}", gname(rn, I.sf), gname(rm, I.sf), kS3[I.shift], I.amount)
                              : std::format("tst {}, {}", gname(rn, I.sf), gname(rm, I.sf));
            return I;
        }
        static const char* kL[3] = {"and", "orr", "eor"};
        static const char* kS[4] = {"lsl", "lsr", "asr", "ror"};
        const char* nm = I.neg ? "orn" : kL[I.opc];
        if (I.neg && rn == 31 && I.amount == 0) I.mnem = std::format("mvn {}, {}", gname(rd, I.sf), gname(rm, I.sf));
        else if (!I.neg && I.opc == 1 && rn == 31 && I.amount == 0) I.mnem = std::format("mov {}, {}", gname(rd, I.sf), gname(rm, I.sf));
        else if (I.amount) I.mnem = std::format("{} {}, {}, {}, {} #{}", nm, gname(rd, I.sf), gname(rn, I.sf), gname(rm, I.sf), kS[I.shift], I.amount);
        else I.mnem = std::format("{} {}, {}, {}", nm, gname(rd, I.sf), gname(rn, I.sf), gname(rm, I.sf));
        return I;
    }
    if ((w & 0x1F200000u) == 0x0B000000u) {  // add/sub shifted register
        I.sf = (w >> 31) != 0;
        I.sub = bits(w, 30, 30) != 0;
        I.setflags = bits(w, 29, 29) != 0;
        I.shift = uint8_t(bits(w, 23, 22));
        I.amount = uint8_t(bits(w, 15, 10));
        if (I.shift == 3) return D.reject("decode.unallocated", "add/sub (shift=ror)", "reserved shift type");
        if (!I.sf && I.amount >= 32) return D.reject("decode.unallocated", "add/sub (32-bit, imm6>=32)", "reserved shift amount");
        I.op = Op::AddSubReg;
        D.g(rn);
        D.g(rm);
        D.g(rd);
        static const char* kS[3] = {"lsl", "lsr", "asr"};
        const std::string sh = I.amount ? std::format(", {} #{}", kS[I.shift], I.amount) : std::string();
        if (I.setflags && rd == 31) I.mnem = std::format("{} {}, {}{}", I.sub ? "cmp" : "cmn", gname(rn, I.sf), gname(rm, I.sf), sh);
        else I.mnem = std::format("{}{} {}, {}, {}{}", I.sub ? "sub" : "add", I.setflags ? "s" : "", gname(rd, I.sf), gname(rn, I.sf), gname(rm, I.sf), sh);
        return I;
    }
    if ((w & 0x1F200000u) == 0x0B200000u) {
        if (rn == 31 || rd == 31) return D.reject("abi.stack", "add/sub (extended register, sp)", "sp arithmetic: verified units are zero-stack leaves");
        return D.reject("isa.unsupported", "add/sub (extended register)", "extended-register form outside the verified subset");
    }
    if ((w & 0x1FE00000u) == 0x1A800000u) {  // conditional select
        const unsigned op = bits(w, 30, 29), o2 = bits(w, 11, 10);
        if (op != 0 || o2 > 1) return D.reject("isa.unsupported", "csinv/csneg", "only csel / csinc are in the verified subset");
        I.sf = (w >> 31) != 0;
        I.cond = uint8_t(bits(w, 15, 12));
        D.g(rn);
        D.g(rm);
        D.g(rd);
        if (o2 == 0) {
            I.op = Op::Csel;
            I.mnem = std::format("csel {}, {}, {}, {}", gname(rd, I.sf), gname(rn, I.sf), gname(rm, I.sf), kCondName[I.cond]);
        } else {
            I.op = Op::Csinc;
            if (rn == 31 && rm == 31 && I.cond < 14) I.mnem = std::format("cset {}, {}", gname(rd, I.sf), kCondName[I.cond ^ 1u]);
            else if (rn == rm && I.cond < 14) I.mnem = std::format("cinc {}, {}, {}", gname(rd, I.sf), gname(rn, I.sf), kCondName[I.cond ^ 1u]);
            else I.mnem = std::format("csinc {}, {}, {}, {}", gname(rd, I.sf), gname(rn, I.sf), gname(rm, I.sf), kCondName[I.cond]);
        }
        return I;
    }
    if ((w & 0x7FE00000u) == 0x1AC00000u) {  // data processing (2 source)
        I.sf = (w >> 31) != 0;
        const unsigned opcode = bits(w, 15, 10);
        I.opc = uint8_t(opcode);
        D.g(rn);
        D.g(rm);
        D.g(rd);
        if (opcode == 2 || opcode == 3) {
            I.op = Op::DivUS;
            I.mnem = std::format("{} {}, {}, {}", opcode == 2 ? "udiv" : "sdiv", gname(rd, I.sf), gname(rn, I.sf), gname(rm, I.sf));
            return I;
        }
        if (opcode >= 8 && opcode <= 10) {
            I.op = Op::ShiftV;
            static const char* kS[3] = {"lsl", "lsr", "asr"};
            I.mnem = std::format("{} {}, {}, {}", kS[opcode - 8], gname(rd, I.sf), gname(rn, I.sf), gname(rm, I.sf));
            return I;
        }
        return D.reject("isa.unsupported", std::format("dp2 (opcode={})", opcode), "2-source operation outside the verified subset");
    }
    if ((w & 0x7FFF0000u) == 0x5AC00000u) {  // data processing (1 source)
        I.sf = (w >> 31) != 0;
        const unsigned opcode = bits(w, 15, 10);
        D.g(rn);
        D.g(rd);
        if (opcode == 0) {
            I.op = Op::Rbit;
            I.mnem = std::format("rbit {}, {}", gname(rd, I.sf), gname(rn, I.sf));
            return I;
        }
        if (opcode == 3 && I.sf) {
            I.op = Op::Rev;
            I.mnem = std::format("rev {}, {}", gname(rd, true), gname(rn, true));
            return I;
        }
        if (opcode == 4) {
            I.op = Op::Clz;
            I.mnem = std::format("clz {}, {}", gname(rd, I.sf), gname(rn, I.sf));
            return I;
        }
        return D.reject("isa.unsupported", std::format("dp1 (opcode={})", opcode), "1-source operation outside the verified subset");
    }
    if ((w & 0x7F000000u) == 0x1B000000u) {  // data processing (3 source)
        I.sf = (w >> 31) != 0;
        const unsigned op31 = bits(w, 23, 21), o0 = bits(w, 15, 15), ra = bits(w, 14, 10);
        I.ra = uint8_t(ra);
        D.g(rn);
        D.g(rm);
        D.g(rd);
        if (op31 == 0) {
            I.op = Op::MaddSub;
            I.neg = o0 != 0;
            D.g(ra);
            if (ra == 31) I.mnem = std::format("{} {}, {}, {}", o0 ? "mneg" : "mul", gname(rd, I.sf), gname(rn, I.sf), gname(rm, I.sf));
            else I.mnem = std::format("{} {}, {}, {}, {}", o0 ? "msub" : "madd", gname(rd, I.sf), gname(rn, I.sf), gname(rm, I.sf), gname(ra, I.sf));
            return I;
        }
        if ((op31 == 2 || op31 == 6) && I.sf && o0 == 0 && ra == 31) {
            I.op = Op::Mulh;
            I.neg = op31 == 6;  // unsigned
            I.mnem = std::format("{} {}, {}, {}", op31 == 6 ? "umulh" : "smulh", gname(rd, true), gname(rn, true), gname(rm, true));
            return I;
        }
        return D.reject("isa.unsupported", "dp3", "3-source operation outside the verified subset (madd/msub/smulh/umulh)");
    }
    // ---------------------------------------------------------------- SIMD & FP
    struct Same3 {
        uint32_t value;
        VK k;
        bool dbl, b16;
    };
    static constexpr Same3 kSame3[] = {
        {0x4E20D400u, VK::Fadd, false, false},   {0x4E60D400u, VK::Fadd, true, false},
        {0x4EA0D400u, VK::Fsub, false, false},   {0x4EE0D400u, VK::Fsub, true, false},
        {0x6E20DC00u, VK::Fmul, false, false},   {0x6E60DC00u, VK::Fmul, true, false},
        {0x6E20FC00u, VK::Fdiv, false, false},   {0x6E60FC00u, VK::Fdiv, true, false},
        {0x4E20CC00u, VK::Fmla, false, false},   {0x4E60CC00u, VK::Fmla, true, false},
        {0x4EA0C400u, VK::Fminnm, false, false}, {0x4EE0C400u, VK::Fminnm, true, false},
        {0x4E20C400u, VK::Fmaxnm, false, false}, {0x4E60C400u, VK::Fmaxnm, true, false},
        {0x4EA0F400u, VK::Fmin, false, false},   {0x4EE0F400u, VK::Fmin, true, false},
        {0x4E20F400u, VK::Fmax, false, false},   {0x4E60F400u, VK::Fmax, true, false},
        {0x6E20D400u, VK::Faddp, false, false},  {0x6E60D400u, VK::Faddp, true, false},
        {0x6EA0E400u, VK::Fcmgt, false, false},  {0x6EE0E400u, VK::Fcmgt, true, false},
        {0x4EA08400u, VK::Add, false, false},    {0x4EE08400u, VK::Add, true, false},
        {0x6EA08400u, VK::Sub, false, false},    {0x6EE08400u, VK::Sub, true, false},
        {0x4EA09C00u, VK::Mul, false, false},
        {0x6EA03400u, VK::Cmhi, false, false},   {0x6EE03400u, VK::Cmhi, true, false},
        {0x4EA03400u, VK::Cmgt, false, false},   {0x4EE03400u, VK::Cmgt, true, false},
        {0x6E201C00u, VK::Eor, false, true},     {0x4EA01C00u, VK::Orr, false, true},
        {0x4E201C00u, VK::And, false, true},     {0x6E601C00u, VK::Bsl, false, true},
        {0x6E208C00u, VK::CmeqB, false, true},   {0x4E20BC00u, VK::AddpB, false, true},
        {0x0E20C000u, VK::Smull, false, false},  {0x4E20C000u, VK::Smull2, false, false},
    };
    for (const Same3& s : kSame3) {
        if ((w & 0xFFE0FC00u) == s.value) {
            I.op = Op::V3;
            I.vk = s.k;
            I.fd = s.dbl;
            I.b16 = s.b16;
            D.v(rd);
            D.v(rn);
            D.v(rm);
            if (s.b16) {
                if (s.k == VK::Orr && rn == rm) I.mnem = std::format("mov v{}.16b, v{}.16b", rd, rn);
                else I.mnem = std::format("{} v{}.16b, v{}.16b, v{}.16b", vk_name(s.k), rd, rn, rm);
            } else if (s.k == VK::Smull || s.k == VK::Smull2) {
                I.mnem = std::format("{0} v{1}.8h, v{2}.{4}, v{3}.{4}", vk_name(s.k), rd, rn, rm, s.k == VK::Smull ? "8b" : "16b");
            } else {
                I.mnem = std::format("{} {}, {}, {}", vk_name(s.k), varr(rd, s.dbl), varr(rn, s.dbl), varr(rm, s.dbl));
            }
            return I;
        }
    }
    struct Misc2 {
        uint32_t value;
        VK k;
        bool dbl;
    };
    static constexpr Misc2 kMisc2[] = {
        {0x6EA1F800u, VK::Fsqrt, false}, {0x6EE1F800u, VK::Fsqrt, true}, {0x4EA0F800u, VK::Fabs, false}, {0x4EE0F800u, VK::Fabs, true},
        {0x6EA0F800u, VK::Fneg, false},  {0x6EE0F800u, VK::Fneg, true},  {0x6E205800u, VK::Not, false},  {0x0E205800u, VK::Cnt, false},
        {0x4E20A800u, VK::CmltB0, false}, {0x4E602800u, VK::Saddlp, false}, {0x4EA1B800u, VK::FcvtzsV, false},
    };
    for (const Misc2& s : kMisc2) {
        if ((w & 0xFFFFFC00u) == s.value) {
            I.op = Op::V2;
            I.vk = s.k;
            I.fd = s.dbl;
            D.v(rd);
            D.v(rn);
            if (s.k == VK::Not) I.mnem = std::format("mvn v{}.16b, v{}.16b", rd, rn);
            else if (s.k == VK::Cnt) I.mnem = std::format("cnt v{}.8b, v{}.8b", rd, rn);
            else if (s.k == VK::CmltB0) I.mnem = std::format("cmlt v{}.16b, v{}.16b, #0", rd, rn);
            else if (s.k == VK::Saddlp) I.mnem = std::format("saddlp v{}.4s, v{}.8h", rd, rn);
            else I.mnem = std::format("{} {}, {}", vk_name(s.k), varr(rd, s.dbl), varr(rn, s.dbl));
            return I;
        }
    }
    if ((w & 0xFFFFFC00u) == 0x0E31B800u) {  // addv b, v.8b
        I.op = Op::Addv8b;
        D.v(rd);
        D.v(rn);
        I.mnem = std::format("addv b{}, v{}.8b", rd, rn);
        return I;
    }
    if ((w & 0xFFFFFC00u) == 0x4EB1B800u) {  // addv s, v.4s
        I.op = Op::Addv4s;
        D.v(rd);
        D.v(rn);
        I.mnem = std::format("addv s{}, v{}.4s", rd, rn);
        return I;
    }
    if ((w & 0xFFE0FC00u) == 0x4F205400u) {  // shl v.4s, v.4s, #k  (immh:immb = 32 + k)
        I.op = Op::ShlV;
        I.amount = uint8_t(rm);
        D.v(rd);
        D.v(rn);
        I.mnem = std::format("shl v{}.4s, v{}.4s, #{}", rd, rn, rm);
        return I;
    }
    if ((w & 0xFFFFFFE0u) == 0x6F07E7E0u) {  // movi v.2d, #0xffffffffffffffff
        I.op = Op::MoviOnes;
        D.v(rd);
        I.mnem = std::format("movi v{}.2d, #0xffffffffffffffff", rd);
        return I;
    }
    const unsigned imm5 = bits(w, 20, 16);
    // element size of an imm5 copy field: 4 (S: xx100) or 8 (D: x1000); 0 otherwise
    auto lane_of = [&](unsigned i5, uint8_t& lane) -> unsigned {
        if ((i5 & 7u) == 4u) {
            lane = uint8_t(i5 >> 3);
            return 4;
        }
        if ((i5 & 15u) == 8u) {
            lane = uint8_t(i5 >> 4);
            return 8;
        }
        return 0;
    };
    if ((w & 0xFFE0FC00u) == 0x4E000400u) {  // dup (element)
        const unsigned es = lane_of(imm5, I.lane);
        if (es == 0) return D.reject("isa.unsupported", "dup (element, non-4S/2D)", "only dup v.4s, v.s[i] / dup v.2d, v.d[i] are in the verified subset");
        I.op = Op::DupElem;
        I.fd = es == 8;
        D.v(rd);
        D.v(rn);
        I.mnem = I.fd ? std::format("dup v{}.2d, v{}.d[{}]", rd, rn, I.lane) : std::format("dup {}, v{}.s[{}]", vreg_q(rd), rn, I.lane);
        return I;
    }
    if ((w & 0xFFE0FC00u) == 0x4E000C00u) {  // dup (general)
        if (imm5 != 1u && imm5 != 4u && imm5 != 8u) {
            return D.reject("isa.unsupported", "dup (general, non-16B/4S/2D)", "only dup v.16b, w / dup v.4s, w / dup v.2d, x are in the verified subset");
        }
        I.op = Op::DupGen;
        I.fd = imm5 == 8u;
        I.b16 = imm5 == 1u;
        D.v(rd);
        D.g(rn);
        I.mnem = I.b16  ? std::format("dup v{}.16b, {}", rd, gname(rn, false))
                 : I.fd ? std::format("dup v{}.2d, {}", rd, gname(rn, true))
                        : std::format("dup {}, {}", vreg_q(rd), gname(rn, false));
        return I;
    }
    if ((w & 0xFFE0FC00u) == 0x4E001C00u) {  // ins (general)
        const unsigned es = lane_of(imm5, I.lane);
        if (es == 0) return D.reject("isa.unsupported", "ins (general, non-S/D)", "only ins v.s[i], w / ins v.d[i], x are in the verified subset");
        I.op = Op::InsGen;
        I.fd = es == 8;
        D.v(rd);
        D.g(rn);
        I.mnem = I.fd ? std::format("mov v{}.d[{}], {}", rd, I.lane, gname(rn, true)) : std::format("mov v{}.s[{}], {}", rd, I.lane, gname(rn, false));
        return I;
    }
    if ((w & 0xFFE08400u) == 0x6E000400u) {  // ins (element)
        const unsigned imm4 = bits(w, 14, 11);
        const unsigned es = lane_of(imm5, I.lane);
        if (es == 4 && (imm4 & 3u) == 0) {
            I.lane2 = uint8_t(imm4 >> 2);
        } else if (es == 8 && (imm4 & 7u) == 0) {
            I.lane2 = uint8_t(imm4 >> 3);
        } else {
            return D.reject("isa.unsupported", "ins (element, non-S/D)", "only ins v.s[i], v.s[j] / ins v.d[i], v.d[j] are in the verified subset");
        }
        I.op = Op::InsElem;
        I.fd = es == 8;
        D.v(rd);
        D.v(rn);
        I.mnem = std::format("mov v{}.{}[{}], v{}.{}[{}]", rd, I.fd ? 'd' : 's', I.lane, rn, I.fd ? 'd' : 's', I.lane2);
        return I;
    }
    if ((w & 0xFFE0FC00u) == 0x0E003C00u) {  // umov w, v.s[i]
        uint8_t lane = 0;
        if (lane_of(imm5, lane) != 4) return D.reject("isa.unsupported", "umov (non-S)", "only umov w, v.s[i] is in the verified subset");
        I.lane = lane;
        I.op = Op::Umov;
        D.g(rd);
        D.v(rn);
        I.sf = false;
        I.mnem = std::format("mov {}, v{}.s[{}]", gname(rd, false), rn, I.lane);
        return I;
    }
    if ((w & 0xFFE0FC00u) == 0x4E003C00u) {  // umov x, v.d[i]
        uint8_t lane = 0;
        if (lane_of(imm5, lane) != 8) return D.reject("isa.unsupported", "umov (Q, non-D)", "only umov x, v.d[i] is in the verified subset");
        I.lane = lane;
        I.op = Op::Umov;
        D.g(rd);
        D.v(rn);
        I.sf = true;
        I.mnem = std::format("mov {}, v{}.d[{}]", gname(rd, true), rn, I.lane);
        return I;
    }
    if ((w & 0xFFFFFC00u) == 0x7E30D800u || (w & 0xFFFFFC00u) == 0x7E70D800u) {  // faddp s, v.2s / faddp d, v.2d
        I.op = Op::FaddpS;
        I.fd = (w & 0x00400000u) != 0;
        D.v(rd);
        D.v(rn);
        I.mnem = I.fd ? std::format("faddp d{}, v{}.2d", rd, rn) : std::format("faddp s{}, v{}.2s", rd, rn);
        return I;
    }
    // ---- scalar floating point (type 00: single, 01: double)
    const unsigned ftype = bits(w, 23, 22);
    if ((w & 0xFF200C00u) == 0x1E200800u && ftype <= 1) {  // FP 2-source
        const unsigned opcode = bits(w, 15, 12);
        I.fd = ftype == 1;
        const char* nm = nullptr;
        switch (opcode) {
            case 0: I.op = Op::FmulS, nm = "fmul"; break;
            case 1: I.op = Op::FdivS, nm = "fdiv"; break;
            case 2: I.op = Op::FaddS, nm = "fadd"; break;
            case 3: I.op = Op::FsubS, nm = "fsub"; break;
            case 4: I.op = Op::FmaxS, nm = "fmax"; break;
            case 5: I.op = Op::FminS, nm = "fmin"; break;
            case 6: I.op = Op::FmaxnmS, nm = "fmaxnm"; break;
            case 7: I.op = Op::FminnmS, nm = "fminnm"; break;
            default:
                I.op = Op::Invalid;
                return D.reject("isa.unsupported", std::format("fp2 {} (opcode={})", fpc(I.fd), opcode), "fnmul is outside the verified subset");
        }
        D.v(rd);
        D.v(rn);
        D.v(rm);
        I.mnem = std::format("{} {}{}, {}{}, {}{}", nm, fpc(I.fd), rd, fpc(I.fd), rn, fpc(I.fd), rm);
        return I;
    }
    if ((w & 0xFFA08000u) == 0x1F000000u) {  // fmadd s / d
        I.op = Op::FmaddS;
        I.fd = (w & 0x00400000u) != 0;
        I.ra = uint8_t(bits(w, 14, 10));
        D.v(rd);
        D.v(rn);
        D.v(rm);
        D.v(I.ra);
        I.mnem = std::format("fmadd {0}{1}, {0}{2}, {0}{3}, {0}{4}", fpc(I.fd), rd, rn, rm, I.ra);
        return I;
    }
    if ((w & 0xFF207C00u) == 0x1E204000u && ftype <= 1) {  // FP 1-source
        const unsigned opcode = bits(w, 20, 15);
        I.fd = ftype == 1;
        D.v(rd);
        D.v(rn);
        const char c = fpc(I.fd);
        switch (opcode) {
            case 0: I.op = Op::FmovSS; I.mnem = std::format("fmov {}{}, {}{}", c, rd, c, rn); return I;
            case 1: I.op = Op::FabsS; I.mnem = std::format("fabs {}{}, {}{}", c, rd, c, rn); return I;
            case 2: I.op = Op::FnegS; I.mnem = std::format("fneg {}{}, {}{}", c, rd, c, rn); return I;
            case 3: I.op = Op::FsqrtS; I.mnem = std::format("fsqrt {}{}, {}{}", c, rd, c, rn); return I;
            case 4:
                if (!I.fd) break;
                I.op = Op::FcvtDS;  // s <- d
                I.mnem = std::format("fcvt s{}, d{}", rd, rn);
                return I;
            case 5:
                if (I.fd) break;
                I.op = Op::FcvtSD;  // d <- s
                I.mnem = std::format("fcvt d{}, s{}", rd, rn);
                return I;
            default: break;
        }
        I.op = Op::Invalid;
        return D.reject("isa.unsupported", std::format("fp1 {} (opcode={})", c, opcode), "FP 1-source operation outside the verified subset");
    }
    if ((w & 0xFF20FC1Fu) == 0x1E202000u && ftype <= 1) {  // fcmp s / d (register)
        I.op = Op::Fcmp;
        I.fd = ftype == 1;
        D.v(rn);
        D.v(rm);
        I.mnem = std::format("fcmp {0}{1}, {0}{2}", fpc(I.fd), rn, rm);
        return I;
    }
    if ((w & 0xFF200C00u) == 0x1E200C00u && ftype <= 1) {  // fcsel
        I.op = Op::Fcsel;
        I.fd = ftype == 1;
        I.cond = uint8_t(bits(w, 15, 12));
        D.v(rd);
        D.v(rn);
        D.v(rm);
        I.mnem = std::format("fcsel {0}{1}, {0}{2}, {0}{3}, {4}", fpc(I.fd), rd, rn, rm, kCondName[I.cond]);
        return I;
    }
    if ((w & 0x7F3FFC00u) == 0x1E220000u && ftype <= 1 && (w >> 31)) {  // scvtf s|d, x
        I.op = Op::Scvtf;
        I.fd = ftype == 1;
        D.v(rd);
        D.g(rn);
        I.mnem = std::format("scvtf {}{}, {}", fpc(I.fd), rd, gname(rn, true));
        return I;
    }
    if ((w & 0x7F3FFC00u) == 0x1E380000u && ftype <= 1 && (w >> 31)) {  // fcvtzs x, s|d
        I.op = Op::Fcvtzs;
        I.fd = ftype == 1;
        D.g(rd);
        D.v(rn);
        I.mnem = std::format("fcvtzs {}, {}{}", gname(rd, true), fpc(I.fd), rn);
        return I;
    }
    if ((w & 0xFFFFFC00u) == 0x9E670000u) {
        I.op = Op::FmovDX;
        D.v(rd);
        D.g(rn);
        I.mnem = std::format("fmov d{}, {}", rd, gname(rn, true));
        return I;
    }
    if ((w & 0xFFFFFC00u) == 0x9E660000u) {
        I.op = Op::FmovXD;
        D.g(rd);
        D.v(rn);
        I.mnem = std::format("fmov {}, d{}", gname(rd, true), rn);
        return I;
    }
    if ((w & 0xFFFFFC00u) == 0x1E270000u) {
        I.op = Op::FmovSW;
        D.v(rd);
        D.g(rn);
        I.mnem = std::format("fmov s{}, {}", rd, gname(rn, false));
        return I;
    }
    if ((w & 0xFFFFFC00u) == 0x1E260000u) {
        I.op = Op::FmovWS;
        I.sf = false;
        D.g(rd);
        D.v(rn);
        I.mnem = std::format("fmov {}, s{}", gname(rd, false), rn);
        return I;
    }
    if ((w & 0x0E000000u) == 0x0E000000u) {
        return D.reject("isa.unsupported", std::format(".word 0x{:08x} (simd/fp)", w), "SIMD/FP encoding outside the verified subset");
    }
    return D.reject("isa.unsupported", std::format(".word 0x{:08x}", w), "encoding outside the verified AArch64 subset");
}

// decode(), except that `adr` to a byte of the constant pool [lo, hi) of the buffer is an instruction, too.
inline Inst decode_with_pool(uint32_t w, int64_t pc, int64_t lo, int64_t hi) {
    const int64_t target = pc + sext((uint64_t(bits(w, 23, 5)) << 2) | bits(w, 30, 29), 21);
    if ((w & 0x9F000000u) != 0x10000000u || bits(w, 4, 0) == 31 || target < lo || target >= hi) return decode(w, pc);
    Dec D;
    D.I.op = Op::Adr;
    D.I.rd = uint8_t(bits(w, 4, 0));
    D.I.imm = uint64_t(target);
    D.g(D.I.rd);
    D.I.mnem = std::format("adr {}, 0x{:04x}", gname(D.I.rd, true), target);
    return D.I;
}

inline uint32_t read_word(std::span<const uint8_t> code, size_t off) {
    return uint32_t(code[off]) | (uint32_t(code[off + 1]) << 8) | (uint32_t(code[off + 2]) << 16) | (uint32_t(code[off + 3]) << 24);
}

// ---- verified spill frame recognition (shared by the verifier and the emulator) -----------------
struct FrameSave {
    bool vec = false;
    uint8_t r1 = 0, r2 = 0;
    bool pair = false;
    uint32_t off = 0;
};

inline bool is_sub_sp(const Inst& I, bool sub) {
    return I.op == Op::AddSubImm && I.sf && I.sub == sub && !I.setflags && I.rd == 31 && I.rn == 31;
}

// Canonical frame-record prologue `stp x29, x30, [sp, #-F]!` (allocates the whole F-byte frame and saves fp / lr at
// [sp, #0]) and its epilogue `ldp x29, x30, [sp], #F`.
inline bool is_fp_lr_push(const Inst& I) {
    return I.op == Op::LdpStp && !I.load && !I.vreg && I.am == AddrMode::Pre && I.rd == 29 && I.rt2 == 30 && I.ofs < 0;
}
inline bool is_fp_lr_pop(const Inst& I, uint32_t F) {
    return I.op == Op::LdpStp && I.load && !I.vreg && I.am == AddrMode::Post && I.rd == 29 && I.rt2 == 30 && I.ofs == int64_t(F);
}

// ---- Phase 4.2.5: static WCET of one verified span (JOT-ARM64-CERT/2) --------------------------------------------
// The AArch64 counterpart of the x86-64 WcetAnalyzer (jot_tcb.hpp), on the TCB's own decode of the bytes:
//
//   ranges   an interval analysis of x0..x30 and the 8-byte [sp, #imm] spill slots (unsigned 64-bit [lo, hi], refined by
//            cbz / cbnz and the unsigned / equality conditions of 64-bit cmp / subs), started from the req proof.size
//            bounds of the AAPCS64 argument registers (helpers: nothing known), widened at loop heads. A loop must end in
//            one of the three counted latches the compiler emits, with no other write to the counter in the loop:
//              subs xC, xC, #1 ; b.ne head       H = max xC at entry, xC >= 1 proven on every entry edge
//              sub  xC, xC, #1 ; cbnz xC, head   (the same)
//              add  iv, iv, #s ... cmp iv, lim|#lim ; b.lo head   (the add dominates the latch, lim invariant)
//                                                H = max(1, ceil((max lim - min iv) / s)), lim, iv < 2^63
//            A counter that may be 0 on entry wraps around (2^64 iterations): wcet.unbounded_loop. So is every loop whose
//            bound does not follow from constants and req proof.size: IR witnesses are never trusted.
//   paths    the most expensive forward path; every backward branch spans [head, latch], and a branch from outside into the
//            interior of a loop (an irreducible cycle) is wcet.unbounded_loop (plus wcet.irreducible). Innermost first, a
//            loop costs (H - 1) * (most expensive path from head through latch), charged on entry to the head.
//
// Cost model (cycles of a Neoverse-V2-class core, L1-resident data, no overlap or speculation credit): integer ALU / move /
// logical / bitfield / csel / adr / nop / b / b.cond / cbz / ret 1; mul / madd / msub 2; smulh / umulh 3; udiv / sdiv 20;
// loads and stores (single, pair) 2; prfm 1; dmb 16; NEON and scalar FP arithmetic, compares, conversions and lane moves 2;
// fdiv / fsqrt (scalar, vector) 16; bl 2 + wcet(callee).
inline constexpr uint64_t kArm64WcetMaxIters = 1'000'000'000'000ull;  // more iterations than any admissible budget

inline uint64_t arm64_wcet_cost(const Inst& I) {
    switch (I.op) {
        case Op::MaddSub: return 2;
        case Op::Mulh: return 3;
        case Op::DivUS: return 20;
        case Op::LdSt:
        case Op::LdpStp: return 2;
        case Op::Prfm: return 1;
        case Op::Dmb: return 16;
        case Op::FdivS:
        case Op::FsqrtS: return 16;
        case Op::V3: return I.vk == VK::Fdiv ? 16 : 2;
        case Op::V2: return I.vk == VK::Fsqrt ? 16 : 2;
        case Op::DupElem: case Op::DupGen: case Op::InsGen: case Op::InsElem: case Op::Umov: case Op::MoviOnes: case Op::FaddpS:
        case Op::Addv8b: case Op::Addv4s: case Op::ShlV: case Op::FaddS: case Op::FsubS: case Op::FmulS: case Op::FmaddS:
        case Op::FminnmS: case Op::FmaxnmS: case Op::FminS: case Op::FmaxS: case Op::FmovSS: case Op::FmovSW: case Op::FmovWS:
        case Op::FabsS: case Op::FnegS: case Op::FcvtSD: case Op::FcvtDS: case Op::Fcmp: case Op::Fcsel: case Op::Scvtf:
        case Op::Fcvtzs: case Op::FmovXD: case Op::FmovDX: return 2;
        default: return 1;
    }
}

class Arm64WcetAnalyzer {
public:
    struct Result {
        uint64_t cycles = 0;  // meaningful iff diagnostics is empty
        std::vector<Diagnostic> diagnostics;
    };

    // insts[k0, k1): one verified span (absolute byte offset 4k). call_cost[k]: 2 + wcet(callee) of the bl at k.
    // entry: the argument facts (nullptr: a helper, nothing is known about its arguments).
    Arm64WcetAnalyzer(const std::vector<Inst>& insts, size_t k0, size_t k1, const std::map<size_t, uint64_t>& call_cost, const Arm64RtPolicy* entry,
                      std::string_view name)
        : I_(insts), k0_(k0), n_(k1 - k0), calls_(call_cost), entry_(entry), name_(name) {}

    Result run() {
        if (n_ == 0) return std::move(R_);
        tgt_.assign(n_, SIZE_MAX);
        for (size_t i = 0; i < n_; ++i) {
            const Inst& x = at(i);
            if (x.op != Op::B && x.op != Op::Bcond && x.op != Op::Cbz) continue;
            const int64_t t = int64_t(k0_ + i) + x.boff / 4;
            if ((x.boff & 3) != 0 || t < int64_t(k0_) || t >= int64_t(k0_ + n_)) {
                irreducible(i, "branch target is not an instruction of the function");
                return std::move(R_);
            }
            tgt_[i] = size_t(t) - k0_;
            if (tgt_[i] <= i) heads_[tgt_[i]].push_back(i);
        }
        for (const auto& [h, ls] : heads_) {
            for (size_t i = 0; i < n_; ++i) {
                if (tgt_[i] != SIZE_MAX && tgt_[i] > h && tgt_[i] <= ls.back() && (i < h || i > ls.back())) {
                    irreducible(i, std::format("branch into the interior of the loop at pc=0x{:04x} (irreducible cycle)", pc(h)));
                    return std::move(R_);
                }
            }
        }
        extra_.assign(n_, 0);
        if (!heads_.empty()) ranges();
        if (!converged_) {
            diag("wcet.unbounded_loop", 0, std::format("function '{}': the interval analysis did not converge: no iteration bound is derived", name_));
            return std::move(R_);
        }
        // Innermost first: a nested head lies behind its outer head.
        for (auto it = heads_.rbegin(); it != heads_.rend(); ++it) {
            const size_t h = it->first, last = it->second.back();
            std::string why;
            const std::optional<uint64_t> H = it->second.size() == 1 ? iterations(h, last, why) : std::nullopt;
            if (!H || *H > kArm64WcetMaxIters) {
                if (why.empty() && H) why = std::format("its counter may reach {} (more than {} iterations)", *H, kArm64WcetMaxIters);
                if (why.empty()) why = it->second.size() == 1 ? "its latch is not a counted latch" : "it has more than one latch";
                diag("wcet.unbounded_loop", last,
                     std::format("function '{}': the loop at pc=0x{:04x} has no statically derivable finite iteration bound ({}; its counter must "
                                 "follow from constants and req proof.size(<parameter> <= <C>))", name_, pc(h), why));
                continue;
            }
            if (*H != 0) extra_[h] = sat(*H - 1, paths(h, last)[last]);
        }
        if (!R_.diagnostics.empty()) return std::move(R_);
        const std::vector<uint64_t> d = paths(0, n_ - 1);
        for (size_t i = 0; i < n_; ++i) {
            if (at(i).op == Op::Ret) R_.cycles = std::max(R_.cycles, d[i]);
        }
        return std::move(R_);
    }

private:
    static constexpr uint64_t kTop = UINT64_MAX;
    const std::vector<Inst>& I_;
    size_t k0_, n_;
    const std::map<size_t, uint64_t>& calls_;
    const Arm64RtPolicy* entry_;
    std::string name_;
    Result R_;
    std::vector<size_t> tgt_;                       // branch target (local index; SIZE_MAX: not a branch)
    std::map<size_t, std::vector<size_t>> heads_;  // loop head -> its latches, ascending
    std::vector<uint64_t> extra_;                   // loop head: cycles of its repeated iterations
    bool converged_ = true;                         // the interval fixpoint was reached (fail closed otherwise)

    const Inst& at(size_t i) const { return I_[k0_ + i]; }
    size_t pc(size_t i) const { return 4 * (k0_ + i); }
    static uint64_t add_sat(uint64_t a, uint64_t b) { return a > kTop - b ? kTop : a + b; }
    static uint64_t sat(uint64_t a, uint64_t b) { return a != 0 && b > kTop / a ? kTop : a * b; }

    void diag(const char* code, size_t i, std::string msg) {
        R_.diagnostics.push_back(Diagnostic{code, std::format("pc=0x{:04x}", pc(i)), std::move(msg)});
    }
    void irreducible(size_t i, const std::string& msg) {
        diag("wcet.unbounded_loop", i, std::format("function '{}': {}: no finite iteration bound exists for an irreducible cycle", name_, msg));
        diag("wcet.irreducible", i, std::format("function '{}': {}", name_, msg));
    }

    // successors of i inside the span (forward / backward), the branch target first
    std::vector<size_t> succ(size_t i) const {
        std::vector<size_t> s;
        const Op op = at(i).op;
        if (tgt_[i] != SIZE_MAX) s.push_back(tgt_[i]);
        if (op != Op::B && op != Op::Ret && i + 1 < n_ && tgt_[i] != i + 1) s.push_back(i + 1);
        return s;
    }

    // Most expensive forward path from instruction a to every k in [a, b], k included (0: not reachable from a).
    std::vector<uint64_t> paths(size_t a, size_t b) const {
        std::vector<uint64_t> d(n_, 0);
        std::vector<char> seen(n_, 0);
        seen[a] = 1;
        for (size_t k = a; k <= b; ++k) {
            if (!seen[k]) continue;
            const auto c = calls_.find(k0_ + k);
            d[k] = add_sat(add_sat(d[k], extra_[k]), c != calls_.end() ? c->second : arm64_wcet_cost(at(k)));
            for (size_t t : succ(k)) {
                if (t <= k || t > b) continue;
                seen[t] = 1;
                d[t] = std::max(d[t], d[k]);
            }
        }
        return d;
    }

    // ---- interval domain -----------------------------------------------------------------------------------------
    struct Val {
        uint64_t lo = 0, hi = kTop;
        bool operator==(const Val&) const = default;
        static Val range(uint64_t l, uint64_t h) { return Val{l, h}; }
        static Val exact(uint64_t v) { return Val{v, v}; }
    };
    struct Flags {  // what NZCV says: nothing, `a ? b` of a 64-bit cmp / subs, or Z == (a == 0)
        enum Kind : uint8_t { None, Cmp, Zero } kind = None;
        int a = -1, b = -1;  // registers; b < 0: the interval bv
        Val bv{};
        bool operator==(const Flags&) const = default;
    };
    struct State {
        bool reach = false;
        std::array<Val, 31> r{};
        std::map<int64_t, Val> slot;
        Flags f;
        bool operator==(const State&) const = default;
    };
    std::vector<State> in_;
    State init_{};  // the state on function entry (flows into instruction 0)

    static Val join(const Val& a, const Val& b) { return Val::range(std::min(a.lo, b.lo), std::max(a.hi, b.hi)); }
    static State join(const State& a, const State& b) {
        if (!a.reach) return b;
        if (!b.reach) return a;
        State o;
        o.reach = true;
        for (size_t i = 0; i < 31; ++i) o.r[i] = join(a.r[i], b.r[i]);
        for (const auto& [k, v] : a.slot) {
            if (const auto it = b.slot.find(k); it != b.slot.end()) o.slot.emplace(k, join(v, it->second));
        }
        if (a.f == b.f) o.f = a.f;
        return o;
    }
    static Val widen(const Val& o, const Val& n) { return Val::range(n.lo < o.lo ? 0 : o.lo, n.hi > o.hi ? kTop : o.hi); }
    static State widen(const State& o, const State& n) {
        if (!o.reach) return n;
        State w = n;
        for (size_t i = 0; i < 31; ++i) w.r[i] = widen(o.r[i], n.r[i]);
        w.slot.clear();
        for (const auto& [k, v] : n.slot) {
            if (const auto it = o.slot.find(k); it != o.slot.end()) w.slot.emplace(k, widen(it->second, v));
        }
        if (!(o.f == n.f)) w.f = Flags{};
        return w;
    }

    static Val trunc32(const Val& v) { return v.hi <= UINT32_MAX ? v : Val::range(0, UINT32_MAX); }
    static uint64_t ones(uint64_t v) { return v == 0 ? 0 : kTop >> std::countl_zero(v); }  // smallest 2^k - 1 >= v
    static Val add(const Val& a, const Val& b) { return a.hi > kTop - b.hi ? Val{} : Val::range(a.lo + b.lo, a.hi + b.hi); }
    static Val sub(const Val& a, const Val& b) { return a.lo < b.hi ? Val{} : Val::range(a.lo - b.hi, a.hi - b.lo); }
    static Val mul(const Val& a, const Val& b) { return a.hi != 0 && b.hi > kTop / a.hi ? Val{} : Val::range(a.lo * b.lo, a.hi * b.hi); }
    static Val shl(const Val& a, unsigned k) { return k >= 64 || a.hi > (kTop >> k) ? Val{} : Val::range(a.lo << k, a.hi << k); }
    static Val shr(const Val& a, unsigned k) { return k >= 64 ? Val::exact(0) : Val::range(a.lo >> k, a.hi >> k); }

    static void set(State& s, unsigned r, Val v, bool sf) {
        if (r >= 31) return;  // xzr / sp
        if (s.f.a == int(r) || s.f.b == int(r)) s.f = Flags{};
        s.r[r] = sf ? v : trunc32(v);
    }
    static Val get(const State& s, unsigned r, bool sf) {
        if (r >= 31) return Val::exact(0);  // xzr
        return sf ? s.r[r] : trunc32(s.r[r]);
    }
    static void drop_slots(State& s, int64_t lo, int64_t bytes) {
        for (auto it = s.slot.begin(); it != s.slot.end();) {
            if (it->first < lo + bytes && lo < it->first + 8) it = s.slot.erase(it);
            else ++it;
        }
    }
    // Register r is known to lie in [lo, hi] as well; false: impossible.
    static bool refine(State& s, int r, uint64_t lo, uint64_t hi) {
        if (r < 0 || r >= 31) return lo == 0;  // xzr == 0
        Val& v = s.r[size_t(r)];
        v.lo = std::max(v.lo, lo);
        v.hi = std::min(v.hi, hi);
        return v.lo <= v.hi;
    }
    // Assumes condition cc holds (false: impossible). Only unsigned and equality conditions of 64-bit comparisons refine.
    static bool assume(State& s, unsigned cc) {
        const Flags f = s.f;
        if (f.kind == Flags::None) return true;
        if (f.kind == Flags::Zero) {
            if (cc == 0) return refine(s, f.a, 0, 0);
            if (cc == 1) return refine(s, f.a, 1, kTop);
            return true;
        }
        const Val a = get(s, unsigned(f.a), true), b = f.b >= 0 ? get(s, unsigned(f.b), true) : f.bv;
        auto both = [&](uint64_t alo, uint64_t ahi, uint64_t blo, uint64_t bhi) { return refine(s, f.a, alo, ahi) && (f.b < 0 || refine(s, f.b, blo, bhi)); };
        switch (cc) {
            case 0: return both(b.lo, b.hi, a.lo, a.hi);                                       // eq
            case 1:                                                                             // ne
                if (b.lo == b.hi && a.lo == b.lo) return a.lo != kTop && refine(s, f.a, a.lo + 1, kTop);
                return true;
            case 2: return both(b.lo, kTop, 0, a.hi);                                          // hs: a >= b
            case 3: return b.hi != 0 && a.lo != kTop && both(0, b.hi - 1, a.lo + 1, kTop);    // lo: a < b
            case 8: return b.lo != kTop && a.hi != 0 && both(b.lo + 1, kTop, 0, a.hi - 1);    // hi: a > b
            case 9: return both(0, b.hi, a.lo, kTop);                                          // ls: a <= b
            default: return true;
        }
    }

    // The registers instruction x may write (sp and xzr excluded), conservatively.
    static uint32_t writes(const Inst& x) {
        auto one = [](unsigned r) { return r < 31 ? (1u << r) : 0u; };
        switch (x.op) {
            case Op::B: case Op::Bcond: case Op::Cbz: case Op::Ret: case Op::Nop: case Op::Dmb: case Op::Prfm: case Op::DupGen: case Op::InsGen:
            case Op::FmovSW: case Op::FmovDX: case Op::Scvtf: case Op::V3: case Op::V2: case Op::DupElem: case Op::InsElem: case Op::MoviOnes:
            case Op::FaddpS: case Op::Addv8b: case Op::Addv4s: case Op::ShlV: case Op::FaddS: case Op::FsubS: case Op::FmulS: case Op::FdivS:
            case Op::FmaddS: case Op::FminnmS: case Op::FmaxnmS: case Op::FminS: case Op::FmaxS: case Op::FmovSS: case Op::FabsS: case Op::FnegS:
            case Op::FsqrtS: case Op::FcvtSD: case Op::FcvtDS: case Op::Fcmp: case Op::Fcsel: return 0;
            case Op::Bl: return 0x3FFFFu | (1u << 30);  // x0..x17 (AAPCS64 caller-saved) and lr
            case Op::LdSt: return ((x.load && !x.vreg) ? one(x.rd) : 0u) | ((x.am == AddrMode::Post || x.am == AddrMode::Pre) && !x.sp_base ? one(x.rn) : 0u);
            case Op::LdpStp: return x.load && !x.vreg ? one(x.rd) | one(x.rt2) : 0u;
            case Op::AddSubImm: case Op::AddSubReg: case Op::LogImm: case Op::LogReg:
                return x.setflags && x.rd == 31 ? 0u : one(x.rd);
            case Op::Adr: case Op::MovWide: case Op::Ubfm: case Op::Sbfm: case Op::Csel: case Op::Csinc: case Op::DivUS: case Op::ShiftV:
            case Op::MaddSub: case Op::Mulh: case Op::Rbit: case Op::Rev: case Op::Clz: case Op::Umov: case Op::FmovWS: case Op::FmovXD:
            case Op::Fcvtzs: return one(x.rd);
            default: return x.gprs & 0x7FFFFFFFu;
        }
    }

    // Transfer of one instruction. Anything not modelled sends every register it may write to the full range.
    void step(State& s, size_t i) const {
        const Inst& x = at(i);
        const bool sf = x.sf;
        auto havoc = [&](uint32_t m) {
            for (unsigned r = 0; r < 31; ++r) {
                if ((m >> r) & 1u) set(s, r, Val{}, true);
            }
        };
        switch (x.op) {
            case Op::MovWide: {
                const uint64_t sh = x.imm << x.amount;
                if (x.opc == 2) set(s, x.rd, Val::exact(sf ? sh : (sh & 0xFFFFFFFFull)), sf);
                else if (x.opc == 0) set(s, x.rd, Val::exact(sf ? ~sh : (~sh & 0xFFFFFFFFull)), sf);
                else {
                    const Val o = get(s, x.rd, sf);
                    const uint64_t keep = ~(uint64_t(0xFFFF) << x.amount);
                    set(s, x.rd, o.lo == o.hi ? Val::exact((o.lo & keep) | sh) : Val{}, sf);
                }
                return;
            }
            case Op::AddSubImm: {
                if (x.rd == 31 && !x.setflags) return;  // sp arithmetic: frame only
                const Val a = x.rn == 31 ? Val{} : get(s, x.rn, sf), b = Val::exact(x.imm);
                const Val v = x.sub ? sub(a, b) : add(a, b);
                if (x.setflags) {
                    if (x.rd != 31) set(s, x.rd, v, sf);
                    s.f = Flags{};
                    if (x.sub && sf && x.rn != 31) {
                        if (x.rd == x.rn) s.f = Flags{Flags::Zero, int(x.rd), -1, Val{}};
                        else s.f = Flags{Flags::Cmp, int(x.rn), -1, b};
                    }
                    return;
                }
                set(s, x.rd, v, sf);
                return;
            }
            case Op::AddSubReg: {
                const Val a = get(s, x.rn, sf);
                Val b = get(s, x.rm, sf);
                if (x.amount != 0) b = x.shift == 0 ? shl(b, x.amount) : x.shift == 1 ? shr(b, x.amount) : Val{};
                if (!sf && b.hi > UINT32_MAX) b = Val{};
                const Val v = x.sub ? sub(a, b) : add(a, b);
                if (x.setflags) {
                    if (x.rd != 31) set(s, x.rd, v, sf);
                    s.f = Flags{};
                    if (x.sub && sf && x.amount == 0 && x.rn != 31) {
                        if (x.rd == x.rn) s.f = Flags{Flags::Zero, int(x.rd), -1, Val{}};
                        else if (x.rm == 31) s.f = Flags{Flags::Cmp, int(x.rn), -1, Val::exact(0)};
                        else if (x.rd != x.rm) s.f = Flags{Flags::Cmp, int(x.rn), int(x.rm), Val{}};
                    }
                    return;
                }
                set(s, x.rd, v, sf);
                return;
            }
            case Op::LogImm:
            case Op::LogReg: {
                if (x.setflags) {  // tst: flags only
                    s.f = Flags{};
                    return;
                }
                const Val a = get(s, x.rn, sf);
                Val b = x.op == Op::LogImm ? Val::exact(sf ? x.imm : (x.imm & 0xFFFFFFFFull)) : get(s, x.rm, sf);
                if (x.op == Op::LogReg && x.amount != 0) b = x.shift == 0 ? shl(b, x.amount) : x.shift == 1 ? shr(b, x.amount) : Val{};
                if (x.op == Op::LogReg && x.neg) {
                    set(s, x.rd, Val{}, sf);
                    return;
                }
                if (x.opc == 1 && x.rn == 31) set(s, x.rd, b, sf);                                     // mov
                else if (x.opc == 0) set(s, x.rd, Val::range(0, std::min(a.hi, b.hi)), sf);            // and
                else set(s, x.rd, Val::range(x.opc == 1 ? std::max(a.lo, b.lo) : 0, ones(a.hi | b.hi)), sf);  // orr / eor
                return;
            }
            case Op::Ubfm: {
                const unsigned ds = sf ? 64 : 32;
                const Val a = get(s, x.rn, sf);
                if (x.imms == ds - 1) set(s, x.rd, shr(a, x.immr), sf);  // lsr
                else if (x.imms + 1u == x.immr) {                        // lsl
                    const Val v = shl(a, ds - 1 - x.imms);
                    set(s, x.rd, !sf && v.hi > UINT32_MAX ? Val::range(0, UINT32_MAX) : v, sf);
                } else if (x.imms >= x.immr) {                           // ubfx: (a >> immr) & ones(width)
                    const uint64_t field = ones(uint64_t(1) << (x.imms - x.immr)) | (uint64_t(1) << (x.imms - x.immr));
                    const Val v = shr(a, x.immr);
                    set(s, x.rd, v.hi <= field ? v : Val::range(0, field), sf);
                } else {
                    set(s, x.rd, Val::range(0, sf ? kTop : UINT32_MAX), sf);
                }
                return;
            }
            case Op::Csel: set(s, x.rd, join(get(s, x.rn, sf), get(s, x.rm, sf)), sf); return;
            case Op::Csinc: set(s, x.rd, join(get(s, x.rn, sf), add(get(s, x.rm, sf), Val::exact(1))), sf); return;
            case Op::DivUS: {
                const Val a = get(s, x.rn, sf), b = get(s, x.rm, sf);
                if (x.opc != 2) set(s, x.rd, Val{}, sf);
                else set(s, x.rd, b.lo >= 1 ? Val::range(a.lo / b.hi, a.hi / b.lo) : Val::range(0, a.hi), sf);  // x / 0 = 0
                return;
            }
            case Op::ShiftV: set(s, x.rd, x.opc == 9 ? Val::range(0, get(s, x.rn, sf).hi) : Val{}, sf); return;
            case Op::MaddSub: set(s, x.rd, x.neg ? Val{} : add(mul(get(s, x.rn, sf), get(s, x.rm, sf)), get(s, x.ra, sf)), sf); return;
            case Op::Clz: set(s, x.rd, Val::range(0, sf ? 64 : 32), sf); return;
            case Op::LdSt: {
                if (x.sp_base && x.am == AddrMode::UImm) {
                    if (x.load && !x.vreg) {
                        const auto it = x.width == 8 ? s.slot.find(x.ofs) : s.slot.end();
                        set(s, x.rd, it != s.slot.end() ? it->second : x.width < 8 ? Val::range(0, ones(uint64_t(1) << (8 * x.width - 1))) : Val{}, true);
                    } else if (!x.load) {
                        drop_slots(s, x.ofs, x.width);
                        if (!x.vreg && x.width == 8) s.slot[x.ofs] = get(s, x.rd, true);
                    }
                    return;
                }
                havoc(writes(x));
                if (x.load && !x.vreg && x.width < 8) set(s, x.rd, Val::range(0, ones(uint64_t(1) << (8 * x.width - 1))), true);
                return;
            }
            case Op::LdpStp:
                if (!x.load && x.sp_base) drop_slots(s, x.ofs, 2 * int64_t(x.width));
                havoc(writes(x));
                return;
            case Op::Bl:
                havoc(writes(x));
                s.f = Flags{};
                return;
            case Op::Fcmp:  // NZCV of a floating-point compare
                s.f = Flags{};
                return;
            default: havoc(writes(x)); return;
        }
    }

    // The state on the edge i -> t (nullopt: the edge cannot be taken). A conditional branch to the next instruction
    // has one edge that refines nothing.
    std::optional<State> edge(const State& out, size_t i, size_t t) const {
        const Inst& x = at(i);
        State s = out;
        if (tgt_[i] == i + 1) return s;
        const bool taken = tgt_[i] == t;
        if (x.op == Op::Cbz) {
            const bool zero = taken != x.sub;  // cbz taken / cbnz not taken: the tested register is 0
            // a 32-bit test says something about the 64-bit register only when its upper half is known to be 0
            const bool exact = x.sf || (x.rd < 31 && s.r[x.rd].hi <= UINT32_MAX);
            if (exact && !(zero ? refine(s, x.rd, 0, 0) : refine(s, x.rd, 1, kTop))) return std::nullopt;
        } else if (x.op == Op::Bcond && x.cond < 14) {
            if (!assume(s, taken ? x.cond : x.cond ^ 1u)) return std::nullopt;
        }
        return s;
    }

    void ranges() {
        in_.assign(n_, State{});
        init_ = State{};
        init_.reach = true;
        for (unsigned r = 0; r < 31; ++r) init_.r[r] = Val::range(0, entry_ ? entry_->gpr_max[r] : kTop);
        in_[0] = init_;
        std::vector<uint32_t> visits(n_, 0);
        std::set<size_t> work{0};
        size_t guard = 0;
        while (!work.empty() && ++guard < 4'000'000) {
            const size_t i = *work.begin();
            work.erase(work.begin());
            State out = in_[i];
            step(out, i);
            for (size_t t : succ(i)) {
                const std::optional<State> es = edge(out, i, t);
                if (!es) continue;
                State nx = join(in_[t], *es);
                if (heads_.count(t) && ++visits[t] > 3) nx = widen(in_[t], nx);
                if (!(nx == in_[t])) {
                    in_[t] = std::move(nx);
                    work.insert(t);
                }
            }
        }
        converged_ = work.empty();
    }

    // Header executions of the loop [h, last] per entry (nullopt: not derivable; `why` says why).
    std::optional<uint64_t> iterations(size_t h, size_t last, std::string& why) const {
        if (last < h + 1) return std::nullopt;
        // the join of every edge that enters the head from in front of the loop, and the function entry itself when
        // the head is instruction 0 (the call falls straight into the loop)
        State entry = h == 0 ? init_ : State{};
        for (size_t i = 0; i < h; ++i) {
            if (!in_[i].reach) continue;
            State out = in_[i];
            step(out, i);
            for (size_t t : succ(i)) {
                if (t != h) continue;
                if (const auto es = edge(out, i, t)) entry = join(entry, *es);
            }
        }
        if (!entry.reach) return 0;  // never entered
        const Inst& L = at(last);
        const Inst& P = at(last - 1);
        auto written_in = [&](size_t a, size_t b, unsigned r) {  // some instruction of [a, b] may write x<r>
            for (size_t i = a; i <= b && i < n_; ++i) {
                if ((writes(at(i)) >> r) & 1u) return true;
            }
            return false;
        };
        // Instruction p in [h, last) dominates the latch: every path from the head to the latch executes p (no forward
        // edge from [h, p) lands in (p, last]; branches from outside into the loop are already irreducible).
        auto dominates_latch = [&](size_t p) {
            for (size_t i = h; i < p; ++i) {
                for (size_t t : succ(i)) {
                    if (t > p && t <= last) return false;
                }
            }
            return true;
        };
        // subs xC, xC, #1 ; b.ne head   |   sub xC, xC, #1 ; cbnz xC, head
        const bool subs_ne = L.op == Op::Bcond && L.cond == 1 && P.op == Op::AddSubImm && P.sub && P.setflags && P.sf && P.imm == 1 && P.rd == P.rn && P.rd < 31;
        const bool sub_cbnz = L.op == Op::Cbz && L.sub && L.sf && P.op == Op::AddSubImm && P.sub && !P.setflags && P.sf && P.imm == 1 && P.rd == P.rn &&
                              P.rd == L.rd && P.rd < 31;
        if (subs_ne || sub_cbnz) {
            const unsigned c = P.rd;
            if (!dominates_latch(last - 1)) {
                why = std::format("the decrement of x{} at pc=0x{:04x} can be skipped on the way to the latch", c, pc(last - 1));
                return std::nullopt;
            }
            if (last >= 2 && h <= last - 2 && written_in(h, last - 2, c)) {
                why = std::format("x{} is written inside the loop besides its latch", c);
                return std::nullopt;
            }
            const Val v = entry.r[c];
            if (v.lo == 0) {
                why = std::format("the counter x{} may be 0 on entry: the decrement wraps around to 2^64 - 1", c);
                return std::nullopt;
            }
            return v.hi;
        }
        // add iv, iv, #s ... cmp iv, lim ; b.lo head
        const bool cmp_reg = P.op == Op::AddSubReg && P.sub && P.setflags && P.sf && P.rd == 31 && P.amount == 0 && P.rn < 31 && P.rm < 31;
        const bool cmp_imm = P.op == Op::AddSubImm && P.sub && P.setflags && P.sf && P.rd == 31 && P.rn < 31;
        if (L.op == Op::Bcond && L.cond == 3 && (cmp_reg || cmp_imm)) {
            const unsigned iv = P.rn;
            size_t p = SIZE_MAX;
            for (size_t i = h; i + 1 < last; ++i) {
                if (!((writes(at(i)) >> iv) & 1u)) continue;
                const Inst& A = at(i);
                if (p != SIZE_MAX || A.op != Op::AddSubImm || A.sub || A.setflags || !A.sf || A.rd != iv || A.rn != iv || A.imm == 0) {
                    why = std::format("x{0} is not advanced by exactly one add x{0}, x{0}, #s in the loop", iv);
                    return std::nullopt;
                }
                p = i;
            }
            if (p == SIZE_MAX) {
                why = std::format("x{} is never advanced in the loop", iv);
                return std::nullopt;
            }
            if (!dominates_latch(p)) {  // the add dominates the compare and the latch
                why = std::format("the advance of x{} at pc=0x{:04x} can be skipped", iv, pc(p));
                return std::nullopt;
            }
            if (!dominates_latch(last - 1)) {  // the compare dominates the latch: no stale NZCV reaches the b.lo
                why = std::format("the compare of x{} at pc=0x{:04x} can be skipped on the way to the latch", iv, pc(last - 1));
                return std::nullopt;
            }
            if (cmp_reg && written_in(h, last, P.rm)) {
                why = std::format("the limit x{} changes inside the loop", P.rm);
                return std::nullopt;
            }
            const Val lim = cmp_reg ? entry.r[P.rm] : Val::exact(P.imm), v = entry.r[iv];
            if (lim.hi >= (uint64_t(1) << 63) || v.hi >= (uint64_t(1) << 63)) {
                why = "the induction variable or its limit is not below 2^63";
                return std::nullopt;
            }
            const uint64_t s = at(p).imm;
            return lim.hi > v.lo ? std::max<uint64_t>(1, (lim.hi - v.lo + s - 1) / s) : 1;
        }
        return std::nullopt;
    }
};

}  // namespace arm64_detail

// =====================================================================================
// 1. verify_arm64_machine_code
// =====================================================================================
inline Arm64Certificate verify_arm64_machine_code(std::span<const uint8_t> code, const Digest& ir_hash, const Arm64VerifyPolicy& policy) {
    using namespace arm64_detail;
    Arm64Certificate cert;
    cert.sha256_code = sha256(code);
    cert.sha256_ir = ir_hash;
    cert.code_size = code.size();
    cert.extended = policy.extended();
    auto add = [&](std::string c, std::string where, std::string msg) {
        cert.diagnostics.push_back(Diagnostic{std::move(c), std::move(where), std::move(msg)});
    };
    auto at = [](size_t off) { return std::format("pc=0x{:04x}", off); };
    if (code.empty()) add("abi.empty", "unit", "empty code unit");
    if (code.size() % 4 != 0) {
        add("decode.truncated", std::format("pc=0x{:04x}", code.size() & ~size_t(3)),
            std::format("code size {} is not a multiple of 4 (AArch64 instructions are fixed 32-bit words)", code.size()));
    }
    const uint64_t pool_lo = policy.pool_offset, pool_hi = pool_lo + policy.pool_size;
    const bool has_pool = policy.pool_size != 0 && pool_lo != 0 && pool_lo % 4 == 0 && policy.pool_size % 4 == 0 && pool_hi == code.size();
    if (policy.pool_size != 0 && !has_pool) {
        add("abi.pool", "policy", std::format("constant pool [{}, {}) is not the 4-byte aligned tail of a code unit of {} B", pool_lo, pool_hi, code.size()));
    }
    if (has_pool) {
        cert.pool_offset = policy.pool_offset;
        cert.pool_size = policy.pool_size;
    }
    const size_t n = (has_pool ? size_t(pool_lo) : code.size()) / 4;  // instructions: everything in front of the pool
    std::vector<Inst> insts;
    insts.reserve(n);
    for (size_t k = 0; k < n; ++k) {
        insts.push_back(decode_with_pool(read_word(code, 4 * k), static_cast<int64_t>(4 * k), int64_t(has_pool ? pool_lo : 0), int64_t(has_pool ? pool_hi : 0)));
    }

    // ---- span table (extended policy) ---------------------------------------------------------
    std::vector<Arm64FunctionSpan> spans = policy.spans;
    if (cert.extended && spans.empty()) spans.push_back(Arm64FunctionSpan{"entry", 0, uint32_t(n * 4), false, 0});
    std::vector<int> span_of(n, -1);  // instruction -> span index (-1: padding / legacy)
    bool spans_ok = true;
    if (cert.extended) {
        if (policy.max_stack_bytes > kArm64MaxStackBytes) {
            add("abi.arm64_stack_bound", "policy", std::format("max_stack_bytes {} exceeds {}", policy.max_stack_bytes, kArm64MaxStackBytes));
        }
        uint64_t prev_end = 0;
        for (size_t j = 0; j < spans.size(); ++j) {
            const Arm64FunctionSpan& s = spans[j];
            const uint64_t end = uint64_t(s.offset) + s.size;
            std::string bad;
            if (s.size == 0 || s.size % 4 != 0 || s.offset % 4 != 0) bad = "empty or misaligned span";
            else if (end > n * 4) bad = "span exceeds the code buffer";
            else if (j == 0 && s.offset != 0) bad = "the entry span must start at offset 0";
            else if (j > 0 && s.offset % 16 != 0) bad = "helper spans must be 16-byte aligned";
            else if (j > 0 && s.offset < prev_end) bad = "spans overlap or are not sorted";
            else if (s.has_frame && !policy.allow_frame) bad = "span declares a frame but the policy forbids frames";
            if (!bad.empty()) {
                add(s.has_frame && !policy.allow_frame ? "abi.stack" : "abi.span", s.name, bad);
                spans_ok = false;
                continue;
            }
            for (uint64_t o = s.offset; o < end; o += 4) span_of[size_t(o / 4)] = int(j);
            prev_end = end;
        }
        if (spans.size() > 1 && !policy.call_graph) {
            add("abi.call", "policy", "a multi-function buffer requires the call-graph policy");
        }
        for (size_t k = 0; k < n && spans_ok; ++k) {
            if (span_of[k] < 0 && insts[k].op != Op::Nop) {
                add("abi.span_gap", at(4 * k), std::format("{}: only nop padding may lie between verified spans", insts[k].mnem));
            }
        }
    }

    // ---- per-span frame analysis --------------------------------------------------------------
    cert.spans.resize(cert.extended ? spans.size() : 0);
    std::vector<char> frame_inst(n, 0);   // prologue / epilogue instruction (exempt from body checks)
    std::vector<char> epi_mid(n, 0);      // inside an epilogue after its first instruction (no branch may land)
    std::vector<char> pro_inst(n, 0);
    for (size_t j = 0; j < cert.spans.size() && spans_ok; ++j) {
        const Arm64FunctionSpan& s = spans[j];
        Arm64SpanCert& sc = cert.spans[j];
        sc.name = s.name;
        sc.offset = s.offset;
        sc.size = s.size;
        sc.has_frame = s.has_frame;
        sc.max_scratch = s.max_scratch;
        if (!s.has_frame) continue;
        const size_t k0 = s.offset / 4, k1 = (s.offset + s.size) / 4;
        const std::string where = at(s.offset);
        // Two canonical frame forms: `sub sp, sp, #F` + ascending saves, or the frame record `stp x29, x30, [sp, #-F]!`
        // (fp / lr at [sp, #0]) + ascending saves of x19..x28 / d8..d15 from [sp, #16].
        const bool fp_lr = is_fp_lr_push(insts[k0]);
        if (!fp_lr && !is_sub_sp(insts[k0], true)) {
            add("abi.frame_prologue", where,
                std::format("{}: a framed span must begin with sub sp, sp, #F or stp x29, x30, [sp, #-F]!", insts[k0].mnem));
            continue;
        }
        const uint32_t F = fp_lr ? uint32_t(-insts[k0].ofs) : uint32_t(insts[k0].imm);
        sc.frame_bytes = F;
        if (F % 16 != 0 || F == 0) add("abi.frame_unaligned", where, std::format("frame of {} B keeps sp unaligned (16-byte AAPCS64 alignment)", F));
        if (F > kArm64MaxFrameBytes) add("abi.frame_too_large", where, std::format("frame of {} B exceeds {} B", F, kArm64MaxFrameBytes));
        pro_inst[k0] = frame_inst[k0] = 1;
        // canonical saves: ascending GPRs (x19..x30) then ascending d8..d15, pairs, contiguous offsets from 0
        std::vector<FrameSave> saves;
        uint32_t off = 0;
        int last_g = 18, last_v = 7;
        const int max_g = fp_lr ? 28 : 30;  // the frame record already holds x29 / x30
        bool in_vec = false, odd_g = false, odd_v = false, bad = false;
        if (fp_lr) {
            sc.saved_gprs |= (1u << 29) | (1u << 30);
            off = 16;
        }
        size_t k = k0 + 1;
        for (; k < k1; ++k) {
            const Inst& I = insts[k];
            const bool is_store_pair = I.op == Op::LdpStp && !I.load && I.am == AddrMode::UImm;
            const bool is_store_one = I.op == Op::LdSt && !I.load && I.sp_base && I.am == AddrMode::UImm && I.width == 8;
            if (!is_store_pair && !is_store_one) break;
            if (is_store_one) {
                // A single str [sp, #imm] that is not the next canonical save ends the prologue: it is a body
                // spill and is checked by the body rules (scratch bounds, callee-saved use) like any other.
                const bool v = I.vreg;
                const int last = v ? last_v : last_g;
                const bool canon = (v || !in_vec) && !(v ? odd_v : odd_g) && uint64_t(I.ofs) == off && int(I.rd) > last &&
                                   (v ? (I.rd >= 8 && I.rd <= 15) : (I.rd >= 19 && int(I.rd) <= max_g));
                if (!canon) break;
            }
            const bool vec = I.vreg;
            if (vec && !in_vec) in_vec = true;
            if (!vec && in_vec) {
                bad = true;
                break;
            }
            if ((vec ? odd_v : odd_g) || uint64_t(I.ofs) != off) {
                bad = true;
                break;
            }
            const unsigned r1 = I.rd, r2 = is_store_pair ? I.rt2 : 0;
            auto next_ok = [&](unsigned r) { return vec ? (int(r) > last_v && r >= 8 && r <= 15) : (int(r) > last_g && r >= 19 && int(r) <= max_g); };
            if (!next_ok(r1)) {
                bad = true;
                break;
            }
            (vec ? last_v : last_g) = int(r1);
            if (is_store_pair) {
                if (!next_ok(r2)) {
                    bad = true;
                    break;
                }
                (vec ? last_v : last_g) = int(r2);
            } else {
                (vec ? odd_v : odd_g) = true;
            }
            saves.push_back(FrameSave{vec, uint8_t(r1), uint8_t(r2), is_store_pair, off});
            (vec ? sc.saved_vecs : sc.saved_gprs) |= (1u << r1) | (is_store_pair ? (1u << r2) : 0u);
            off += is_store_pair ? 16 : 8;
            pro_inst[k] = frame_inst[k] = 1;
        }
        if (bad) add("abi.frame_prologue", at(4 * k), std::format("{}: non-canonical callee-saved store in the prologue", insts[k].mnem));
        sc.prologue_insts = uint32_t(k - k0);
        sc.saved_end = (off + 15u) & ~15u;
        if (sc.saved_end > F) add("abi.frame_prologue", where, std::format("saved area {} B exceeds the frame of {} B", sc.saved_end, F));
        else if (F - sc.saved_end > s.max_scratch) {
            add("abi.frame_scratch", where, std::format("scratch area {} B exceeds the declared max_scratch {} B", F - sc.saved_end, s.max_scratch));
        }
        // every ret: canonical reverse epilogue
        for (size_t r = k0; r < k1; ++r) {
            if (insts[r].op != Op::Ret) continue;
            const size_t need = saves.size() + 1;  // restores + (add sp, sp, #F | ldp x29, x30, [sp], #F)
            bool ok = r >= k0 + sc.prologue_insts + need;
            if (ok) {
                const Inst& A = insts[r - 1];
                ok = fp_lr ? is_fp_lr_pop(A, F) : (is_sub_sp(A, false) && A.imm == F);
                for (size_t q = 0; ok && q < saves.size(); ++q) {
                    const FrameSave& fs = saves[q];  // restored at r - 1 - (q + 1): reverse order
                    const Inst& L = insts[r - 2 - q];
                    ok = L.load && L.sp_base && L.vreg == fs.vec && uint64_t(L.ofs) == fs.off && L.rd == fs.r1 && L.am == AddrMode::UImm &&
                         (fs.pair ? (L.op == Op::LdpStp && L.rt2 == fs.r2) : (L.op == Op::LdSt && L.width == 8));
                }
            }
            if (!ok) {
                add("abi.frame_epilogue", at(4 * r),
                    "ret is not preceded by the canonical reverse epilogue (restores + add sp, sp, #F | ldp x29, x30, [sp], #F)");
                continue;
            }
            const size_t e0 = r - need;
            for (size_t q = e0; q <= r; ++q) {
                frame_inst[q] = 1;
                if (q > e0) epi_mid[q] = 1;
            }
        }
    }

    // ---- per-instruction ABI / hazard filter --------------------------------------------------
    for (size_t k = 0; k < n; ++k) {
        const size_t off = 4 * k;
        const Inst& I = insts[k];
        Arm64DecodedInst d;
        d.offset = off;
        d.word = read_word(code, off);
        d.mnemonic = I.mnem;
        d.used_gprs = I.gprs;
        d.used_vecs = I.vecs;
        d.writes_mem = I.writes_mem;
        const std::string where = at(off);
        const int sj = cert.extended ? span_of[k] : -1;
        const Arm64SpanCert* sc = sj >= 0 && size_t(sj) < cert.spans.size() ? &cert.spans[size_t(sj)] : nullptr;
        const bool framed = sc && sc->has_frame;
        if (!I.code.empty()) {
            add(I.code, where, std::format("{}: {}", I.mnem, I.msg));
        } else {
            switch (I.op) {
                case Op::B: d.flow = Arm64Flow::Branch, d.target = static_cast<int64_t>(off) + I.boff; break;
                case Op::Bcond:
                case Op::Cbz: d.flow = Arm64Flow::CondBranch, d.target = static_cast<int64_t>(off) + I.boff; break;
                case Op::Ret: d.flow = Arm64Flow::Ret; break;
                case Op::Bl:
                    if (policy.call_graph) d.flow = Arm64Flow::Call, d.target = static_cast<int64_t>(off) + I.boff;
                    break;
                default: break;
            }
            const bool in_frame_seq = frame_inst[k] != 0;
            if (I.op == Op::Bl) {
                if (!policy.call_graph) {
                    add("abi.call", where, std::format("{}: direct call: verified units are leaf functions", I.mnem));
                } else if (!framed || !(sc->saved_gprs & kArm64LinkReg)) {
                    add("abi.call_without_lr", where, std::format("{}: bl needs a verified frame that saves x30 (lr)", I.mnem));
                }
            }
            if (!framed) {
                if (I.sp || I.sp_base) add("abi.stack", where, std::format("{}: sp operand (verified units are zero-stack leaves)", I.mnem));
            } else if (!in_frame_seq) {
                if (I.op == Op::LdSt && I.sp_base) {
                    const uint64_t lo = sc->saved_end, hi = sc->frame_bytes;
                    if (I.am != AddrMode::UImm) {
                        add("abi.stack_escape", where, std::format("{}: only [sp, #imm] addressing is verified", I.mnem));
                    } else if (uint64_t(I.ofs) < lo || uint64_t(I.ofs) + I.width > hi) {
                        add("abi.stack_oob", where, std::format("{}: [sp, #{}] +{} lies outside the scratch area [{}, {})", I.mnem, I.ofs, I.width, lo, hi));
                    }
                } else if (I.sp || I.sp_base) {
                    add("abi.stack_escape", where, std::format("{}: sp escapes the verified frame (only [sp, #imm] scratch accesses)", I.mnem));
                }
            }
            const uint32_t allowed_g = framed ? (sc->saved_gprs & kArm64CalleeSavedGprs) : 0u;
            const uint32_t allowed_v = framed ? sc->saved_vecs : 0u;
            for (unsigned r = 19; r <= 29; ++r) {
                if (((I.gprs >> r) & 1u) && !(in_frame_seq || ((allowed_g >> r) & 1u))) {
                    add("abi.nonvolatile_reg", where, std::format("{}: references AAPCS64 callee-saved register x{}{}", I.mnem, r, r == 29 ? " (fp)" : ""));
                }
            }
            if ((I.gprs & kArm64LinkReg) && !in_frame_seq) add("abi.nonvolatile_reg", where, std::format("{}: references x30 (lr) outside the implicit ret", I.mnem));
            if (I.gprs & kArm64PlatformReg) add("abi.platform_reg", where, std::format("{}: references x18 (platform register)", I.mnem));
            for (unsigned r = 8; r <= 15; ++r) {
                if (((I.vecs >> r) & 1u) && !(in_frame_seq || ((allowed_v >> r) & 1u))) {
                    add("abi.nonvolatile_reg", where, std::format("{}: references AAPCS64 callee-saved SIMD register v{}", I.mnem, r));
                }
            }
            cert.used_gprs |= I.gprs;
            cert.used_vecs |= I.vecs;
            cert.writes_memory = cert.writes_memory || I.writes_mem;
        }
        cert.listing.push_back(std::move(d));
    }
    cert.inst_count = cert.listing.size();

    // ---- control flow -------------------------------------------------------------------------
    for (size_t k = 0; k < cert.listing.size(); ++k) {
        const Arm64DecodedInst& i = cert.listing[k];
        if (i.flow != Arm64Flow::Branch && i.flow != Arm64Flow::CondBranch && i.flow != Arm64Flow::Call) continue;
        if (i.target < 0 || i.target >= static_cast<int64_t>(n * 4) || (i.target & 3) != 0) {
            add("cfi.branch_out_of_bounds", std::format("pc=0x{:04x}", i.offset),
                std::format("{}: target {} lies outside [0, {}) or is not 4-byte aligned", i.mnemonic, i.target, n * 4));
            continue;
        }
        if (!cert.extended) continue;
        const size_t t = size_t(i.target / 4);
        if (i.flow == Arm64Flow::Call) {
            bool hit = false;
            for (size_t j = 1; j < spans.size(); ++j) hit = hit || int64_t(spans[j].offset) == i.target;
            if (!hit) add("cfi.arm64_call_target", at(i.offset), std::format("{}: bl must target the exact start of a helper span (j >= 1)", i.mnemonic));
            continue;
        }
        if (span_of[t] != span_of[k]) {
            add("cfi.cross_span_branch", at(i.offset), std::format("{}: branch leaves its function span", i.mnemonic));
        } else if (pro_inst[t] || epi_mid[t]) {
            add("cfi.frame_entry", at(i.offset), std::format("{}: branch into a prologue or the middle of an epilogue", i.mnemonic));
        }
    }
    if (!cert.listing.empty() && cert.listing.back().flow != Arm64Flow::Ret) {
        add("abi.no_ret", std::format("pc=0x{:04x}", cert.listing.back().offset), "final instruction must be ret (no fall-through out of the unit)");
    }

    // ---- static call graph --------------------------------------------------------------------
    if (cert.extended && spans_ok) {
        for (size_t j = 0; j < spans.size(); ++j) {
            const size_t last = (spans[j].offset + spans[j].size) / 4 - 1;
            if (insts[last].op != Op::Ret) add("abi.no_ret", at(4 * last), std::format("span '{}' must end with ret", spans[j].name));
        }
        for (size_t k = 0; k < n; ++k) {
            if (insts[k].op != Op::Bl || span_of[k] < 0) continue;
            const int64_t tgt = int64_t(4 * k) + insts[k].boff;
            for (size_t j = 1; j < spans.size(); ++j) {
                if (int64_t(spans[j].offset) != tgt) continue;
                auto& cl = cert.spans[size_t(span_of[k])].callees;
                if (std::find(cl.begin(), cl.end(), uint32_t(j)) == cl.end()) cl.push_back(uint32_t(j));
            }
        }
        std::vector<uint8_t> color(spans.size(), 0);
        bool cycle = false;
        auto dfs = [&](auto&& self, size_t i) -> void {
            color[i] = 1;
            uint64_t smax = 0, dmax = 0;
            for (uint32_t j : cert.spans[i].callees) {
                if (color[j] == 1) {
                    if (!cycle) {
                        add("cfi.arm64_call_cycle", cert.spans[i].name,
                            std::format("call graph cycle '{}' -> '{}' (recursion is never verified)", cert.spans[i].name, cert.spans[j].name));
                    }
                    cycle = true;
                    continue;
                }
                if (color[j] == 0) self(self, j);
                smax = std::max<uint64_t>(smax, cert.spans[j].stack_bytes);
                dmax = std::max<uint64_t>(dmax, 1u + uint64_t(cert.spans[j].depth));
            }
            cert.spans[i].stack_bytes = uint32_t(std::min<uint64_t>(cert.spans[i].frame_bytes + smax, UINT32_MAX));
            cert.spans[i].depth = uint32_t(dmax);
            color[i] = 2;
        };
        for (size_t i = 0; i < spans.size(); ++i) {
            if (color[i] == 0) dfs(dfs, i);
        }
        cert.fn_count = uint32_t(spans.size());
        cert.call_graph = policy.call_graph;
        cert.policy_max_depth = policy.max_depth;
        cert.policy_max_stack = policy.max_stack_bytes;
        if (!cert.spans.empty()) {
            const Arm64SpanCert& e = cert.spans.front();
            cert.call_graph_depth = e.depth;
            cert.call_graph_max_stack = e.stack_bytes;
            cert.has_frame = e.has_frame;
            cert.frame_bytes = e.frame_bytes;
            cert.saved_gprs = e.saved_gprs;
            cert.saved_vecs = e.saved_vecs;
            if (!cycle && policy.call_graph && e.depth > policy.max_depth) {
                add("cfi.arm64_call_depth", e.name, std::format("worst-case call depth {} exceeds max_depth {}", e.depth, policy.max_depth));
            }
            // a single frame is <= kArm64MaxFrameBytes (abi.frame_too_large); the chain sum is bounded by the declared budget
            // (<= kArm64MaxStackBytes), and without a call graph the entry span is the only frame
            const uint32_t bound = policy.call_graph ? std::min(policy.max_stack_bytes, kArm64MaxStackBytes) : kArm64MaxFrameBytes;
            if (!cycle && e.stack_bytes > bound) {
                add("abi.arm64_stack_bound", e.name, std::format("worst-case stack {} B exceeds the bound {} B", e.stack_bytes, bound));
            }
        }
    }

    // ---- real-time contract: zero_alloc capability gate + static WCET (JOT-ARM64-CERT/2) ------------------------
    if (cert.extended && policy.rt.any()) cert.rt = policy.rt;  // otherwise the (unhashed) default
    if (policy.rt.zero_alloc && (policy.rt.granted_caps & ~kRtAllowedCaps) != 0) {
        add("rt.forbidden_cap", "unit",
            std::format("zero_alloc unit is granted capabilities outside clock/watchdog: {}", cap_mask_text(policy.rt.granted_caps & ~kRtAllowedCaps)));
    }
    if (policy.rt.wcet_budget != 0 && cert.extended && spans_ok && cert.diagnostics.empty()) {
        // bottom-up over the (acyclic, verified) call graph: a bl costs 2 + the WCET of its callee span
        std::vector<std::optional<uint64_t>> span_wcet(spans.size());
        bool wcet_failed = false;
        auto span_cost = [&](auto&& self, size_t j) -> uint64_t {
            if (span_wcet[j]) return *span_wcet[j];
            const size_t k0 = spans[j].offset / 4, k1 = (spans[j].offset + spans[j].size) / 4;
            std::map<size_t, uint64_t> call_cost;
            for (size_t k = k0; k < k1; ++k) {
                if (insts[k].op != Op::Bl) continue;
                const int64_t tgt = int64_t(4 * k) + insts[k].boff;
                uint64_t c = UINT64_MAX;
                for (size_t m = 1; m < spans.size(); ++m) {
                    if (int64_t(spans[m].offset) == tgt) {
                        const uint64_t w = self(self, m);
                        c = w >= UINT64_MAX - 2 ? UINT64_MAX : w + 2;
                    }
                }
                call_cost[k] = c;
            }
            Arm64WcetAnalyzer a(insts, k0, k1, call_cost, j == 0 ? &policy.rt : nullptr, spans[j].name);
            Arm64WcetAnalyzer::Result r = a.run();
            if (!r.diagnostics.empty()) {
                if (!wcet_failed) {
                    for (Diagnostic& d : r.diagnostics) cert.diagnostics.push_back(std::move(d));
                }
                wcet_failed = true;
                r.cycles = UINT64_MAX;
            }
            span_wcet[j] = r.cycles;
            return r.cycles;
        };
        const uint64_t w = span_cost(span_cost, 0);
        if (!wcet_failed) {
            cert.wcet_upper_cycles = w;
            if (w > policy.rt.wcet_budget) {
                add("wcet.budget_exceeded", spans[0].name,
                    std::format("worst-case execution time {} cycles exceeds the proof.wcet_cycles budget {}", w, policy.rt.wcet_budget));
            }
        }
    }
    cert.verified = cert.diagnostics.empty();
    // the words of the constant pool end the listing; they are data and not counted as instructions
    for (size_t off = cert.pool_offset; has_pool && off + 4 <= code.size(); off += 4) {
        Arm64DecodedInst d;
        d.offset = off;
        d.word = read_word(code, off);
        d.mnemonic = arm64_pool_word(d.word);
        cert.listing.push_back(std::move(d));
    }
    cert.cert_digest = compute_arm64_cert_digest(cert);
    return cert;
}

// Legacy zero-stack leaf verification (JOT-ARM64-CERT/1, byte-identical to Phase 2.0).
inline Arm64Certificate verify_arm64_machine_code(std::span<const uint8_t> code, const Digest& ir_hash = Digest{}) {
    return verify_arm64_machine_code(code, ir_hash, Arm64VerifyPolicy{});
}

// =====================================================================================
// 2. Deterministic AArch64 NEON architectural emulator
// =====================================================================================
struct Arm64MemRegion {
    std::string name;
    uint64_t base = 0;
    std::vector<uint8_t> data;
    bool writable = false;
};

struct Arm64EmuState {
    std::array<uint64_t, 31> x{};
    uint64_t sp = 0;
    std::array<std::array<uint32_t, 4>, 32> v{};
    bool N = false, Z = false, C = false, V = false;
    uint64_t steps = 0;
    uint32_t max_call_depth = 0;   // deepest bl nesting observed
    uint64_t min_sp = 0;           // lowest sp observed (stack high-water mark = initial sp - min_sp)
};

// Deterministic AAPCS64 canaries planted before execution and checked on ret.
inline uint64_t arm64_gpr_canary(unsigned r) { return 0xC0DE5AFE00000000ull ^ (uint64_t(r) * 0x9E3779B97F4A7C15ull); }
inline constexpr uint64_t kArm64SpCanary = 0x00007FFFFFFF0000ull;   // 16B aligned, never mapped
inline constexpr uint64_t kArm64LrCanary = 0x00007FF7DEAD0000ull;   // caller return address sentinel
inline constexpr uint64_t kArm64CodeBase = 0x00006FF000000000ull;   // where adr sees the code buffer (only its pool is mapped)
inline constexpr uint64_t kArm64StackBytes = 8192;                  // emulator stack below kArm64SpCanary
inline uint32_t arm64_vec_canary(unsigned r, unsigned lane) { return 0x5EED0000u ^ (r << 8) ^ (lane * 0x01010101u) ^ 0xA5A50000u; }

namespace arm64_detail {

template <class U>
struct FpT;
template <>
struct FpT<uint32_t> {
    using F = float;
    static constexpr uint32_t kExp = 0x7F800000u, kMan = 0x007FFFFFu, kQuiet = 0x00400000u, kAbs = 0x7FFFFFFFu, kDefaultNaN = 0x7FC00000u;
};
template <>
struct FpT<uint64_t> {
    using F = double;
    static constexpr uint64_t kExp = 0x7FF0000000000000ull, kMan = 0x000FFFFFFFFFFFFFull, kQuiet = 0x0008000000000000ull,
                              kAbs = 0x7FFFFFFFFFFFFFFFull, kDefaultNaN = 0x7FF8000000000000ull;
};

inline float f32(uint32_t b) { return std::bit_cast<float>(b); }
inline uint32_t u32(float f) { return std::bit_cast<uint32_t>(f); }
template <class U>
inline bool is_nan(U b) {
    return (b & FpT<U>::kExp) == FpT<U>::kExp && (b & FpT<U>::kMan) != 0;
}
template <class U>
inline bool is_snan(U b) {
    return is_nan(b) && (b & FpT<U>::kQuiet) == 0;
}
inline constexpr uint32_t kDefaultNaN = 0x7FC00000u;

template <class U>
inline typename FpT<U>::F fval(U b) {
    return std::bit_cast<typename FpT<U>::F>(b);
}

// FPProcessNaNs (FPCR.DN = 0): first signalling NaN (quietened), else first quiet NaN.
template <class U>
inline bool process_nans(U a, U b, U& out) {
    if (is_snan(a)) return out = U(a | FpT<U>::kQuiet), true;
    if (is_snan(b)) return out = U(b | FpT<U>::kQuiet), true;
    if (is_nan(a)) return out = a, true;
    if (is_nan(b)) return out = b, true;
    return false;
}

template <class F>
inline auto fp_result(F r) {
    using U = std::conditional_t<sizeof(F) == 4, uint32_t, uint64_t>;
    const U b = std::bit_cast<U>(r);
    return is_nan(b) ? FpT<U>::kDefaultNaN : b;  // NaN generated by an invalid operation: default NaN
}

template <class U>
inline U fp_add(U a, U b) {
    U n;
    if (process_nans(a, b, n)) return n;
    return fp_result(fval(a) + fval(b));
}
template <class U>
inline U fp_sub(U a, U b) {
    U n;
    if (process_nans(a, b, n)) return n;
    return fp_result(fval(a) - fval(b));
}
template <class U>
inline U fp_mul(U a, U b) {
    U n;
    if (process_nans(a, b, n)) return n;
    return fp_result(fval(a) * fval(b));
}
template <class U>
inline U fp_div(U a, U b) {
    U n;
    if (process_nans(a, b, n)) return n;
    return fp_result(fval(a) / fval(b));
}
template <class U>
inline U fp_sqrt(U a) {
    if (is_snan(a)) return U(a | FpT<U>::kQuiet);
    if (is_nan(a)) return a;
    return fp_result(std::sqrt(fval(a)));
}
// FPMulAdd(addend, op1, op2) = addend + op1 * op2, a single rounding.
template <class U>
inline U fp_muladd(U addend, U op1, U op2) {
    constexpr U inf_bits = FpT<U>::kExp, abs_mask = FpT<U>::kAbs;
    const bool inf_zero = ((op1 & abs_mask) == inf_bits && (op2 & abs_mask) == 0) || ((op2 & abs_mask) == inf_bits && (op1 & abs_mask) == 0);
    if (is_snan(addend)) return U(addend | FpT<U>::kQuiet);
    if (is_snan(op1)) return U(op1 | FpT<U>::kQuiet);
    if (is_snan(op2)) return U(op2 | FpT<U>::kQuiet);
    if (is_nan(addend)) return inf_zero ? FpT<U>::kDefaultNaN : addend;
    if (is_nan(op1)) return op1;
    if (is_nan(op2)) return op2;
    return fp_result(std::fma(fval(op1), fval(op2), fval(addend)));
}
// FPMinNum / FPMaxNum (IEEE 754-2008 minNum / maxNum; -0 < +0).
template <class U>
inline U fp_minmaxnum(U a, U b, bool is_max) {
    const bool qa = is_nan(a) && !is_snan(a), qb = is_nan(b) && !is_snan(b);
    if (qa && !is_nan(b)) return b;
    if (qb && !is_nan(a)) return a;
    U n;
    if (process_nans(a, b, n)) return n;
    const auto fa = fval(a), fb = fval(b);
    if (fa == fb) {  // equal values incl. +0 / -0
        return is_max ? U(a & b) : U(a | b);  // max(+0,-0)=+0 (sign AND), min(+0,-0)=-0 (sign OR)
    }
    return is_max ? (fa > fb ? a : b) : (fa < fb ? a : b);
}

// FPMin / FPMax (AArch64 FMIN / FMAX): any NaN operand propagates (signalling NaNs first, quietened);
// otherwise the IEEE minimum / maximum with -0 < +0.
template <class U>
inline U fp_minmax(U a, U b, bool is_max) {
    U n;
    if (process_nans(a, b, n)) return n;
    const auto fa = fval(a), fb = fval(b);
    if (fa == fb) return is_max ? U(a & b) : U(a | b);
    return is_max ? (fa > fb ? a : b) : (fa < fb ? a : b);
}

// FPCompare -> NZCV (unordered: 0011, equal: 0110, less: 1000, greater: 0010).
template <class U>
inline uint8_t fp_compare(U a, U b) {
    if (is_nan(a) || is_nan(b)) return 0x3;
    const auto fa = fval(a), fb = fval(b);
    if (fa == fb) return 0x6;
    return fa < fb ? 0x8 : 0x2;
}

// FPToFixed (round toward zero, saturating; NaN -> 0) to a signed 64-bit integer.
template <class U>
inline uint64_t fp_to_s64(U a) {
    if (is_nan(a)) return 0;
    const auto f = fval(a);
    using F = decltype(f);
    if (f >= F(9223372036854775808.0)) return uint64_t(INT64_MAX);
    if (f < F(-9223372036854775808.0)) return uint64_t(INT64_MIN);
    return uint64_t(int64_t(f));
}

// AArch64 FPCR = 0 means no flush-to-zero AND round-to-nearest-even (FPCR.RMode = 0b00); the host evaluates
// binary32 / binary64 arithmetic with SSE, so the emulator runs with MXCSR.FTZ = MXCSR.DAZ = 0 and MXCSR.RC = 00
// (round to nearest, ties to even) whatever rounding mode the caller installed, and restores the caller's MXCSR
// on every exit.
class HostFpcrZeroGuard {
public:
    static constexpr unsigned kFtzDaz = 0x8040u;        // MXCSR.FTZ (bit 15) | MXCSR.DAZ (bit 6)
    static constexpr unsigned kRoundingControl = 0x6000u;  // MXCSR.RC (bits 13..14); 00 = round to nearest even
    HostFpcrZeroGuard() noexcept : saved_(_mm_getcsr()) { _mm_setcsr(saved_ & ~(kFtzDaz | kRoundingControl)); }
    ~HostFpcrZeroGuard() { _mm_setcsr(saved_); }
    HostFpcrZeroGuard(const HostFpcrZeroGuard&) = delete;
    HostFpcrZeroGuard& operator=(const HostFpcrZeroGuard&) = delete;

private:
    unsigned saved_;
};

inline bool cond_holds(const Arm64EmuState& s, unsigned cond) {
    bool r = false;
    switch (cond >> 1) {
        case 0: r = s.Z; break;
        case 1: r = s.C; break;
        case 2: r = s.N; break;
        case 3: r = s.V; break;
        case 4: r = s.C && !s.Z; break;
        case 5: r = s.N == s.V; break;
        case 6: r = (s.N == s.V) && !s.Z; break;
        default: return true;  // AL
    }
    return (cond & 1u) ? !r : r;
}

inline uint64_t dlane(const std::array<uint32_t, 4>& q, unsigned i) { return uint64_t(q[2 * i]) | (uint64_t(q[2 * i + 1]) << 32); }
inline void set_dlane(std::array<uint32_t, 4>& q, unsigned i, uint64_t v) {
    q[2 * i] = uint32_t(v);
    q[2 * i + 1] = uint32_t(v >> 32);
}

// AAPCS64 callee-saved snapshot (checked on every return: x19..x29, sp, d8..d15 low 64 bits).
struct CalleeSnapshot {
    uint64_t ret = 0;
    std::array<uint64_t, 11> x{};
    uint64_t sp = 0;
    std::array<uint64_t, 8> d{};
};

}  // namespace arm64_detail

// Runs `code` (which must be certified by `cert`) on `state` with the given memory regions.
// The caller supplies arguments in x0..x7 / v0..v7; x18..x29, x30 (lr), sp and v8..v15 are
// overwritten with deterministic canaries and checked bit-for-bit when the outermost ret executes
// (v8..v15: the low 64 bits AAPCS64 preserves). Framed units run on a private 8 KiB stack below sp
// (every [sp, #imm] access is bounds-checked against it); every bl pushes a shadow-stack record whose
// return address and callee-saved registers are re-checked at the matching ret.
// Returns the number of retired instructions, or a Diagnostic (emu.* code) on any violation.
inline std::expected<uint64_t, Diagnostic> emulate_arm64(std::span<const uint8_t> code, const Arm64Certificate& cert,
                                                         Arm64EmuState& state, std::vector<Arm64MemRegion>& mem,
                                                         uint64_t max_steps = 1'000'000) {
    using namespace arm64_detail;
    const HostFpcrZeroGuard fpcr_zero;  // FPCR.FZ = 0: subnormals are never flushed by the host
    auto fail = [&](std::string c, uint64_t pc, std::string msg) -> std::unexpected<Diagnostic> {
        return std::unexpected(Diagnostic{std::move(c), std::format("pc=0x{:04x}", pc), std::move(msg)});
    };
    if (!cert.verified) return fail("emu.unverified", 0, "certificate is not verified: refusing to execute");
    if (!arm64_certificate_intact(cert)) return fail("emu.cert_tampered", 0, "certificate digest does not match its fields");
    if (sha256(code) != cert.sha256_code || code.size() != cert.code_size) {
        return fail("emu.code_mismatch", 0, "code bytes do not match the certified SHA-256");
    }
    const size_t n = (cert.pool_size != 0 ? size_t(cert.pool_offset) : code.size()) / 4;
    std::vector<Inst> prog;
    prog.reserve(n);
    for (size_t k = 0; k < n; ++k) {
        prog.push_back(decode_with_pool(read_word(code, 4 * k), static_cast<int64_t>(4 * k), int64_t(cert.pool_offset), int64_t(cert.pool_offset) + int64_t(cert.pool_size)));
        if (prog.back().op == Op::Invalid) return fail("emu.decode", 4 * k, "certified word failed to decode");
    }
    Arm64MemRegion pool{"const_pool", kArm64CodeBase + cert.pool_offset, {}, false};
    if (cert.pool_size != 0) pool.data.assign(code.begin() + cert.pool_offset, code.end());
    // Plant canaries.
    for (unsigned r = 18; r <= 29; ++r) state.x[r] = arm64_gpr_canary(r);
    state.x[30] = kArm64LrCanary;
    state.sp = kArm64SpCanary;
    state.min_sp = state.sp;
    state.max_call_depth = 0;
    for (unsigned r = 8; r <= 15; ++r) {
        for (unsigned l = 0; l < 4; ++l) state.v[r][l] = arm64_vec_canary(r, l);
    }
    state.steps = 0;
    // private stack: [kArm64SpCanary - kArm64StackBytes, kArm64SpCanary), poisoned
    std::vector<uint8_t> stack(cert.extended ? size_t(kArm64StackBytes) : 0, uint8_t(0xCD));
    const uint64_t stack_lo = kArm64SpCanary - kArm64StackBytes;
    std::vector<CalleeSnapshot> calls;

    auto rg = [&](unsigned r, bool sf) -> uint64_t {
        if (r == 31) return 0;
        return sf ? state.x[r] : (state.x[r] & 0xFFFFFFFFull);
    };
    auto wg = [&](unsigned r, uint64_t val, bool sf) {
        if (r != 31) state.x[r] = sf ? val : (val & 0xFFFFFFFFull);
    };
    auto wq = [&](unsigned r, const std::array<uint32_t, 4>& q) { state.v[r] = q; };
    auto ws = [&](unsigned r, uint32_t s) { state.v[r] = {s, 0u, 0u, 0u}; };
    auto wd = [&](unsigned r, uint64_t d) { state.v[r] = {uint32_t(d), uint32_t(d >> 32), 0u, 0u}; };
    auto rd64 = [&](unsigned r) { return dlane(state.v[r], 0); };
    auto find = [&](uint64_t addr, unsigned width) -> Arm64MemRegion* {
        if (addr > std::numeric_limits<uint64_t>::max() - width) return nullptr;
        for (Arm64MemRegion& m : mem) {
            if (addr >= m.base && addr - m.base <= m.data.size() && m.data.size() - (addr - m.base) >= width) return &m;
        }
        if (addr >= pool.base && addr - pool.base <= pool.data.size() && pool.data.size() - (addr - pool.base) >= width) return &pool;
        return nullptr;
    };
    auto shift_val = [](uint64_t v, unsigned type, unsigned amt, bool sf) -> uint64_t {
        const unsigned ds = sf ? 64 : 32;
        v = sf ? v : (v & 0xFFFFFFFFull);
        if (amt == 0) return v;
        uint64_t r = 0;
        switch (type) {
            case 0: r = v << amt; break;
            case 1: r = v >> amt; break;
            case 2: r = static_cast<uint64_t>(sext(v, int(ds)) >> amt); break;
            default: r = (v >> amt) | (v << (ds - amt)); break;
        }
        return sf ? r : (r & 0xFFFFFFFFull);
    };
    auto add_with_carry = [&](uint64_t a, uint64_t b, bool carry_in, bool sf, bool setflags) -> uint64_t {
        if (sf) {
            const uint64_t r1 = a + b, r = r1 + (carry_in ? 1u : 0u);
            if (setflags) {
                state.N = (r >> 63) != 0;
                state.Z = r == 0;
                state.C = (r1 < a) || (r < r1);
                state.V = (((~(a ^ b)) & (a ^ r)) >> 63) != 0;
            }
            return r;
        }
        const uint32_t a32 = uint32_t(a), b32 = uint32_t(b);
        const uint64_t wide = uint64_t(a32) + uint64_t(b32) + (carry_in ? 1u : 0u);
        const uint32_t r = uint32_t(wide);
        if (setflags) {
            state.N = (r >> 31) != 0;
            state.Z = r == 0;
            state.C = (wide >> 32) != 0;
            state.V = (((~(a32 ^ b32)) & (a32 ^ r)) >> 31) != 0;
        }
        return r;
    };
    auto snapshot = [&](uint64_t ret) {
        CalleeSnapshot s;
        s.ret = ret;
        for (unsigned r = 19; r <= 29; ++r) s.x[r - 19] = state.x[r];
        s.sp = state.sp;
        for (unsigned r = 8; r <= 15; ++r) s.d[r - 8] = dlane(state.v[r], 0);
        return s;
    };
    // sp-relative (frame scratch / saved area) or GPR-based (caller regions) access
    auto locate = [&](const Inst& I, uint64_t addr, unsigned width, uint64_t pc, uint8_t*& p, bool& writable) -> std::expected<void, Diagnostic> {
        if (I.sp_base) {
            if (addr < stack_lo || addr > kArm64SpCanary - width || stack.empty()) {
                return fail("emu.stack_oob", pc, std::format("{}: [0x{:x}, +{}) is outside the verified stack", I.mnem, addr, width));
            }
            p = stack.data() + (addr - stack_lo);
            writable = true;
            return {};
        }
        Arm64MemRegion* m = find(addr, width);
        if (!m) {
            return fail(I.load ? "emu.oob_read" : "emu.oob_write", pc, std::format("{}: [0x{:x}, +{}) is outside every mapped region", I.mnem, addr, width));
        }
        if (!I.load && !m->writable) return fail("emu.readonly_write", pc, std::format("{}: store into read-only region '{}'", I.mnem, m->name));
        p = m->data.data() + (addr - m->base);
        writable = m->writable;
        return {};
    };

    uint64_t pc = 0;
    for (;;) {
        if (state.steps >= max_steps) return fail("emu.step_limit", pc, std::format("step limit {} exhausted (non-termination?)", max_steps));
        if ((pc & 3) != 0 || pc / 4 >= n) return fail("emu.pc_out_of_bounds", pc, "control left the code unit");
        const Inst& I = prog[size_t(pc / 4)];
        ++state.steps;
        uint64_t next = pc + 4;
        switch (I.op) {
            case Op::Nop:
            case Op::Dmb:          // one observer: every earlier store is already visible
            case Op::Prfm: break;  // prefetch hints never fault
            case Op::Adr: wg(I.rd, kArm64CodeBase + I.imm, true); break;
            case Op::Ret: {
                if (!calls.empty()) {
                    const CalleeSnapshot& s = calls.back();
                    if (state.x[30] != s.ret) return fail("emu.return_mismatch", pc, "x30 (lr) does not hold the return address of the matching bl");
                    for (unsigned r = 19; r <= 29; ++r) {
                        if (state.x[r] != s.x[r - 19]) return fail("emu.callee_saved_clobbered", pc, std::format("callee clobbered x{}", r));
                    }
                    if (state.sp != s.sp) return fail("emu.callee_saved_clobbered", pc, "callee did not restore sp");
                    for (unsigned r = 8; r <= 15; ++r) {
                        if (dlane(state.v[r], 0) != s.d[r - 8]) return fail("emu.callee_saved_clobbered", pc, std::format("callee clobbered d{}", r));
                    }
                    next = state.x[30];
                    calls.pop_back();
                    break;
                }
                for (unsigned r = 18; r <= 29; ++r) {
                    if (state.x[r] != arm64_gpr_canary(r)) return fail("emu.callee_saved_clobbered", pc, std::format("x{} changed", r));
                }
                if (state.x[30] != kArm64LrCanary) return fail("emu.callee_saved_clobbered", pc, "x30 (lr) changed");
                if (state.sp != kArm64SpCanary) return fail("emu.callee_saved_clobbered", pc, "sp changed");
                for (unsigned r = 8; r <= 15; ++r) {
                    for (unsigned l = 0; l < 2; ++l) {
                        if (state.v[r][l] != arm64_vec_canary(r, l)) return fail("emu.callee_saved_clobbered", pc, std::format("v{} changed", r));
                    }
                }
                return state.steps;
            }
            case Op::Bl: {
                if (calls.size() >= 64) return fail("emu.call_depth", pc, "call depth exceeds 64");
                calls.push_back(snapshot(pc + 4));
                state.max_call_depth = std::max<uint32_t>(state.max_call_depth, uint32_t(calls.size()));
                state.x[30] = pc + 4;
                next = uint64_t(int64_t(pc) + I.boff);
                break;
            }
            case Op::B: next = uint64_t(int64_t(pc) + I.boff); break;
            case Op::Bcond:
                if (cond_holds(state, I.cond)) next = uint64_t(int64_t(pc) + I.boff);
                break;
            case Op::Cbz: {
                const bool zero = rg(I.rd, I.sf) == 0;
                if (zero != I.sub) next = uint64_t(int64_t(pc) + I.boff);
                break;
            }
            case Op::MovWide: {
                const uint64_t sh = I.imm << I.amount;
                uint64_t r = 0;
                if (I.opc == 0) r = ~sh;
                else if (I.opc == 2) r = sh;
                else r = (rg(I.rd, I.sf) & ~(uint64_t(0xFFFF) << I.amount)) | sh;
                wg(I.rd, r, I.sf);
                break;
            }
            case Op::AddSubImm: {
                const uint64_t a = I.rn == 31 ? state.sp : rg(I.rn, I.sf);
                const uint64_t r = I.sub ? add_with_carry(a, ~I.imm, true, I.sf, I.setflags) : add_with_carry(a, I.imm, false, I.sf, I.setflags);
                if (I.rd == 31 && !I.setflags) {
                    if (!I.sf || (r & 15) != 0) return fail("emu.sp_unaligned", pc, std::format("{}: sp must stay 16-byte aligned", I.mnem));
                    state.sp = r;
                    state.min_sp = std::min(state.min_sp, r);
                } else {
                    wg(I.rd, r, I.sf);
                }
                break;
            }
            case Op::AddSubReg: {
                const uint64_t a = rg(I.rn, I.sf), b = shift_val(rg(I.rm, I.sf), I.shift, I.amount, I.sf);
                const uint64_t r = I.sub ? add_with_carry(a, ~b, true, I.sf, I.setflags) : add_with_carry(a, b, false, I.sf, I.setflags);
                wg(I.rd, r, I.sf);
                break;
            }
            case Op::LogImm:
            case Op::LogReg: {
                const uint64_t a = rg(I.rn, I.sf);
                uint64_t b = I.op == Op::LogImm ? I.imm : shift_val(rg(I.rm, I.sf), I.shift, I.amount, I.sf);
                if (I.neg) b = I.sf ? ~b : (~b & 0xFFFFFFFFull);
                const uint64_t r = (I.opc == 0 || I.opc == 3) ? (a & b) : I.opc == 1 ? (a | b) : (a ^ b);
                if (I.setflags) {  // ANDS / TST: N, Z from the result; C = V = 0. Rd is the zero register.
                    state.N = ((r >> (I.sf ? 63 : 31)) & 1u) != 0;
                    state.Z = r == 0;
                    state.C = false;
                    state.V = false;
                }
                wg(I.rd, r, I.sf);
                break;
            }
            case Op::Ubfm:
            case Op::Sbfm: {
                const uint64_t src = rg(I.rn, I.sf);
                const unsigned ds = I.sf ? 64 : 32;
                uint64_t r;
                unsigned top;  // index of the field's most significant bit in the result
                if (I.imms >= I.immr) {
                    r = (src >> I.immr) & ones(unsigned(I.imms - I.immr + 1));
                    top = unsigned(I.imms - I.immr);
                } else {
                    r = (src & ones(unsigned(I.imms + 1))) << (ds - I.immr);
                    top = unsigned(ds - I.immr + I.imms);
                }
                if (I.op == Op::Sbfm && ((r >> top) & 1u)) r |= ~ones(top + 1);
                wg(I.rd, r & ones(ds), I.sf);
                break;
            }
            case Op::Csel: wg(I.rd, cond_holds(state, I.cond) ? rg(I.rn, I.sf) : rg(I.rm, I.sf), I.sf); break;
            case Op::Csinc: wg(I.rd, cond_holds(state, I.cond) ? rg(I.rn, I.sf) : rg(I.rm, I.sf) + 1, I.sf); break;
            case Op::DivUS: {
                const uint64_t a = rg(I.rn, I.sf), b = rg(I.rm, I.sf);
                uint64_t r = 0;
                if (b != 0) {
                    if (I.opc == 2) {
                        r = a / b;
                    } else if (I.sf) {
                        const int64_t sa = int64_t(a), sb = int64_t(b);
                        r = (sa == INT64_MIN && sb == -1) ? a : uint64_t(sa / sb);
                    } else {
                        const int32_t sa = int32_t(uint32_t(a)), sb = int32_t(uint32_t(b));
                        r = (sa == INT32_MIN && sb == -1) ? a : uint64_t(uint32_t(sa / sb));
                    }
                }
                wg(I.rd, r, I.sf);
                break;
            }
            case Op::ShiftV: {
                const unsigned ds = I.sf ? 64 : 32;
                const unsigned amt = unsigned(rg(I.rm, I.sf) % ds);
                wg(I.rd, shift_val(rg(I.rn, I.sf), unsigned(I.opc - 8), amt, I.sf), I.sf);
                break;
            }
            case Op::MaddSub: {
                const uint64_t p = rg(I.rn, I.sf) * rg(I.rm, I.sf);
                const uint64_t a = rg(I.ra, I.sf);
                wg(I.rd, I.neg ? a - p : a + p, I.sf);
                break;
            }
            case Op::Mulh: {
                const uint64_t a = rg(I.rn, true), b = rg(I.rm, true);
                uint64_t hi = 0;
                if (I.neg) {
                    const uint64_t al = a & 0xFFFFFFFFull, ah = a >> 32, bl = b & 0xFFFFFFFFull, bh = b >> 32;
                    const uint64_t ll = al * bl, lh = al * bh, hl = ah * bl, hh = ah * bh;
                    const uint64_t mid = (ll >> 32) + (lh & 0xFFFFFFFFull) + (hl & 0xFFFFFFFFull);
                    hi = hh + (lh >> 32) + (hl >> 32) + (mid >> 32);
                } else {
                    const uint64_t al = a & 0xFFFFFFFFull, ah = a >> 32, bl = b & 0xFFFFFFFFull, bh = b >> 32;
                    const uint64_t ll = al * bl, lh = al * bh, hl = ah * bl, hh = ah * bh;
                    const uint64_t mid = (ll >> 32) + (lh & 0xFFFFFFFFull) + (hl & 0xFFFFFFFFull);
                    hi = hh + (lh >> 32) + (hl >> 32) + (mid >> 32);
                    if (int64_t(a) < 0) hi -= b;  // signed correction of the unsigned high product
                    if (int64_t(b) < 0) hi -= a;
                }
                wg(I.rd, hi, true);
                break;
            }
            case Op::Rbit: {
                uint64_t v = rg(I.rn, I.sf), r = 0;
                const unsigned ds = I.sf ? 64 : 32;
                for (unsigned b = 0; b < ds; ++b) r |= ((v >> b) & 1u) << (ds - 1 - b);
                wg(I.rd, r, I.sf);
                break;
            }
            case Op::Rev: wg(I.rd, std::byteswap(rg(I.rn, true)), true); break;
            case Op::Clz: {
                const uint64_t v = rg(I.rn, I.sf);
                wg(I.rd, I.sf ? uint64_t(std::countl_zero(v)) : uint64_t(std::countl_zero(uint32_t(v))), I.sf);
                break;
            }
            case Op::LdSt: {
                const uint64_t base = I.sp_base ? state.sp : state.x[I.rn];
                uint64_t addr = base;
                if (I.am == AddrMode::UImm) {
                    addr = base + uint64_t(I.ofs);
                } else if (I.am == AddrMode::Reg) {
                    uint64_t idx = rg(I.rm, (I.ext & 1u) != 0);
                    if (I.ext == 6) idx = static_cast<uint64_t>(sext(idx, 32));
                    addr = base + (idx << I.ext_shift);
                }
                uint8_t* p = nullptr;
                bool writable = false;
                if (auto r = locate(I, addr, I.width, pc, p, writable); !r) return std::unexpected(r.error());
                if (I.load) {
                    if (I.vreg && I.width == 16) {
                        std::array<uint32_t, 4> q;
                        std::memcpy(q.data(), p, 16);
                        wq(I.rd, q);
                    } else if (I.vreg && I.width == 8) {
                        uint64_t d;
                        std::memcpy(&d, p, 8);
                        wd(I.rd, d);
                    } else if (I.vreg) {
                        uint32_t s;
                        std::memcpy(&s, p, 4);
                        ws(I.rd, s);
                    } else {
                        uint64_t x = 0;
                        std::memcpy(&x, p, I.width);
                        wg(I.rd, x, I.width == 8);
                    }
                } else {
                    if (I.vreg) {
                        std::memcpy(p, state.v[I.rd].data(), I.width);
                    } else {
                        const uint64_t x = rg(I.rd, true);
                        std::memcpy(p, &x, I.width);
                    }
                }
                if (I.am == AddrMode::Post) state.x[I.rn] = base + uint64_t(I.ofs);
                break;
            }
            case Op::LdpStp: {
                // signed offset / pre-index: sp + ofs ; post-index: sp (sp += ofs afterwards). Write-back keeps sp 16-aligned.
                const uint64_t addr = I.am == AddrMode::Post ? state.sp : state.sp + uint64_t(I.ofs);
                if (I.am == AddrMode::Pre || I.am == AddrMode::Post) {
                    const uint64_t nsp = state.sp + uint64_t(I.ofs);
                    if ((nsp & 15) != 0) return fail("emu.sp_unaligned", pc, std::format("{}: sp must stay 16-byte aligned", I.mnem));
                }
                uint8_t* p = nullptr;
                bool writable = false;
                if (auto r = locate(I, addr, 16, pc, p, writable); !r) return std::unexpected(r.error());
                if (I.load) {
                    uint64_t a, b;
                    std::memcpy(&a, p, 8);
                    std::memcpy(&b, p + 8, 8);
                    if (I.vreg) {
                        wd(I.rd, a);
                        wd(I.rt2, b);
                    } else {
                        wg(I.rd, a, true);
                        wg(I.rt2, b, true);
                    }
                } else {
                    const uint64_t a = I.vreg ? rd64(I.rd) : rg(I.rd, true), b = I.vreg ? rd64(I.rt2) : rg(I.rt2, true);
                    std::memcpy(p, &a, 8);
                    std::memcpy(p + 8, &b, 8);
                }
                if (I.am == AddrMode::Pre || I.am == AddrMode::Post) {
                    state.sp += uint64_t(I.ofs);
                    state.min_sp = std::min(state.min_sp, state.sp);
                }
                break;
            }
            case Op::DupElem: {
                if (I.fd) {
                    const uint64_t e = dlane(state.v[I.rn], I.lane);
                    std::array<uint32_t, 4> q{};
                    set_dlane(q, 0, e);
                    set_dlane(q, 1, e);
                    wq(I.rd, q);
                } else {
                    const uint32_t e = state.v[I.rn][I.lane];
                    wq(I.rd, {e, e, e, e});
                }
                break;
            }
            case Op::DupGen: {
                if (I.fd) {
                    const uint64_t e = rg(I.rn, true);
                    std::array<uint32_t, 4> q{};
                    set_dlane(q, 0, e);
                    set_dlane(q, 1, e);
                    wq(I.rd, q);
                } else if (I.b16) {
                    const uint32_t e = uint32_t(rg(I.rn, false) & 0xFFu) * 0x01010101u;
                    wq(I.rd, {e, e, e, e});
                } else {
                    const uint32_t e = uint32_t(rg(I.rn, false));
                    wq(I.rd, {e, e, e, e});
                }
                break;
            }
            case Op::MoviOnes: wq(I.rd, {~0u, ~0u, ~0u, ~0u}); break;
            case Op::V3: {
                const auto a = state.v[I.rn];
                const auto b = state.v[I.rm];
                const auto d = state.v[I.rd];
                std::array<uint32_t, 4> r{};
                if (I.vk == VK::CmeqB || I.vk == VK::AddpB) {  // 16 byte lanes
                    std::array<uint8_t, 16> x{}, y{}, o{};
                    std::memcpy(x.data(), a.data(), 16);
                    std::memcpy(y.data(), b.data(), 16);
                    for (unsigned l = 0; l < 16; ++l) {
                        if (I.vk == VK::CmeqB) o[l] = x[l] == y[l] ? 0xFF : 0;
                        else o[l] = l < 8 ? uint8_t(x[2 * l] + x[2 * l + 1]) : uint8_t(y[2 * (l - 8)] + y[2 * (l - 8) + 1]);
                    }
                    std::memcpy(r.data(), o.data(), 16);
                } else if (I.vk == VK::Smull || I.vk == VK::Smull2) {  // 8 signed byte products, each within i16
                    for (unsigned l = 0; l < 8; ++l) {
                        const unsigned k = l + (I.vk == VK::Smull2 ? 8 : 0), sh = 8 * (k % 4);
                        const int32_t p = int32_t(int8_t(a[k / 4] >> sh)) * int32_t(int8_t(b[k / 4] >> sh));
                        r[l / 2] |= uint32_t(uint16_t(int16_t(p))) << (16 * (l % 2));
                    }
                } else if (I.b16) {
                    for (unsigned l = 0; l < 4; ++l) {
                        switch (I.vk) {
                            case VK::And: r[l] = a[l] & b[l]; break;
                            case VK::Orr: r[l] = a[l] | b[l]; break;
                            case VK::Eor: r[l] = a[l] ^ b[l]; break;
                            default: r[l] = (d[l] & a[l]) | (~d[l] & b[l]); break;  // bsl: d = d ? n : m (bitwise)
                        }
                    }
                } else if (I.fd) {
                    for (unsigned l = 0; l < 2; ++l) {
                        const uint64_t x = dlane(a, l), y = dlane(b, l), z = dlane(d, l);
                        uint64_t o = 0;
                        switch (I.vk) {
                            case VK::Fadd: o = fp_add(x, y); break;
                            case VK::Fsub: o = fp_sub(x, y); break;
                            case VK::Fmul: o = fp_mul(x, y); break;
                            case VK::Fdiv: o = fp_div(x, y); break;
                            case VK::Fmla: o = fp_muladd(z, x, y); break;
                            case VK::Fminnm: o = fp_minmaxnum(x, y, false); break;
                            case VK::Fmaxnm: o = fp_minmaxnum(x, y, true); break;
                            case VK::Fmin: o = fp_minmax(x, y, false); break;
                            case VK::Fmax: o = fp_minmax(x, y, true); break;
                            case VK::Faddp: o = l == 0 ? fp_add(dlane(a, 0), dlane(a, 1)) : fp_add(dlane(b, 0), dlane(b, 1)); break;
                            case VK::Fcmgt: o = fp_compare(x, y) == 0x2 ? ~uint64_t(0) : 0; break;
                            case VK::Add: o = x + y; break;
                            case VK::Sub: o = x - y; break;
                            case VK::Cmhi: o = x > y ? ~uint64_t(0) : 0; break;
                            case VK::Cmgt: o = int64_t(x) > int64_t(y) ? ~uint64_t(0) : 0; break;
                            default: return fail("emu.decode", pc, "invalid 2d vector operation");
                        }
                        set_dlane(r, l, o);
                    }
                } else {
                    for (unsigned l = 0; l < 4; ++l) {
                        const uint32_t x = a[l], y = b[l], z = d[l];
                        switch (I.vk) {
                            case VK::Fadd: r[l] = fp_add(x, y); break;
                            case VK::Fsub: r[l] = fp_sub(x, y); break;
                            case VK::Fmul: r[l] = fp_mul(x, y); break;
                            case VK::Fdiv: r[l] = fp_div(x, y); break;
                            case VK::Fmla: r[l] = fp_muladd(z, x, y); break;
                            case VK::Fminnm: r[l] = fp_minmaxnum(x, y, false); break;
                            case VK::Fmaxnm: r[l] = fp_minmaxnum(x, y, true); break;
                            case VK::Fmin: r[l] = fp_minmax(x, y, false); break;
                            case VK::Fmax: r[l] = fp_minmax(x, y, true); break;
                            case VK::Faddp: r[l] = l < 2 ? fp_add(a[2 * l], a[2 * l + 1]) : fp_add(b[2 * (l - 2)], b[2 * (l - 2) + 1]); break;
                            case VK::Fcmgt: r[l] = fp_compare(x, y) == 0x2 ? ~0u : 0u; break;
                            case VK::Add: r[l] = x + y; break;
                            case VK::Sub: r[l] = x - y; break;
                            case VK::Mul: r[l] = x * y; break;
                            case VK::Cmhi: r[l] = x > y ? ~0u : 0u; break;
                            case VK::Cmgt: r[l] = int32_t(x) > int32_t(y) ? ~0u : 0u; break;
                            default: return fail("emu.decode", pc, "invalid 4s vector operation");
                        }
                    }
                }
                wq(I.rd, r);
                break;
            }
            case Op::V2: {
                const auto a = state.v[I.rn];
                std::array<uint32_t, 4> r{};
                if (I.vk == VK::CmltB0) {  // 0xFF in every byte lane whose sign bit is set
                    for (unsigned l = 0; l < 4; ++l) r[l] = ((a[l] >> 7) & 0x01010101u) * 0xFFu;
                } else if (I.vk == VK::Saddlp) {
                    for (unsigned l = 0; l < 4; ++l) r[l] = uint32_t(int32_t(int16_t(a[l])) + int32_t(int16_t(a[l] >> 16)));
                } else if (I.vk == VK::FcvtzsV) {  // towards zero, saturating; a NaN gives 0
                    for (unsigned l = 0; l < 4; ++l) {
                        const float v = std::bit_cast<float>(a[l]);
                        r[l] = v != v ? 0u : v >= 0x1p31f ? 0x7FFFFFFFu : v < -0x1p31f ? 0x80000000u : uint32_t(int32_t(v));
                    }
                } else if (I.vk == VK::Not) {
                    for (unsigned l = 0; l < 4; ++l) r[l] = ~a[l];
                } else if (I.vk == VK::Cnt) {
                    for (unsigned l = 0; l < 2; ++l) {
                        uint32_t o = 0;
                        for (unsigned b = 0; b < 4; ++b) o |= uint32_t(std::popcount(uint8_t(a[l] >> (8 * b)))) << (8 * b);
                        r[l] = o;
                    }
                } else if (I.fd) {
                    for (unsigned l = 0; l < 2; ++l) {
                        const uint64_t x = dlane(a, l);
                        set_dlane(r, l, I.vk == VK::Fsqrt ? fp_sqrt(x) : I.vk == VK::Fabs ? (x & ~(uint64_t(1) << 63)) : (x ^ (uint64_t(1) << 63)));
                    }
                } else {
                    for (unsigned l = 0; l < 4; ++l) {
                        const uint32_t x = a[l];
                        r[l] = I.vk == VK::Fsqrt ? fp_sqrt(x) : I.vk == VK::Fabs ? (x & 0x7FFFFFFFu) : (x ^ 0x80000000u);
                    }
                }
                wq(I.rd, r);
                break;
            }
            case Op::Addv8b: {
                const auto a = state.v[I.rn];
                uint32_t s = 0;
                for (unsigned l = 0; l < 2; ++l) {
                    for (unsigned b = 0; b < 4; ++b) s += (a[l] >> (8 * b)) & 0xFFu;
                }
                ws(I.rd, s & 0xFFu);
                break;
            }
            case Op::Addv4s: {
                const auto a = state.v[I.rn];
                ws(I.rd, a[0] + a[1] + a[2] + a[3]);
                break;
            }
            case Op::ShlV: {
                auto a = state.v[I.rn];
                for (uint32_t& x : a) x <<= I.amount;
                wq(I.rd, a);
                break;
            }
            case Op::FaddpS: {
                if (I.fd) wd(I.rd, fp_add(dlane(state.v[I.rn], 0), dlane(state.v[I.rn], 1)));
                else ws(I.rd, fp_add(state.v[I.rn][0], state.v[I.rn][1]));
                break;
            }
            case Op::InsGen: {
                if (I.fd) set_dlane(state.v[I.rd], I.lane, rg(I.rn, true));
                else state.v[I.rd][I.lane] = uint32_t(rg(I.rn, false));
                break;
            }
            case Op::InsElem: {
                if (I.fd) {
                    const uint64_t e = dlane(state.v[I.rn], I.lane2);
                    set_dlane(state.v[I.rd], I.lane, e);
                } else {
                    const uint32_t e = state.v[I.rn][I.lane2];
                    state.v[I.rd][I.lane] = e;
                }
                break;
            }
            case Op::Umov: wg(I.rd, I.sf ? dlane(state.v[I.rn], I.lane) : state.v[I.rn][I.lane], I.sf); break;
            case Op::FaddS:
            case Op::FsubS:
            case Op::FmulS:
            case Op::FdivS:
            case Op::FminnmS:
            case Op::FmaxnmS:
            case Op::FminS:
            case Op::FmaxS: {
                if (I.fd) {
                    const uint64_t a = rd64(I.rn), b = rd64(I.rm);
                    uint64_t r = 0;
                    switch (I.op) {
                        case Op::FaddS: r = fp_add(a, b); break;
                        case Op::FsubS: r = fp_sub(a, b); break;
                        case Op::FmulS: r = fp_mul(a, b); break;
                        case Op::FdivS: r = fp_div(a, b); break;
                        case Op::FminnmS: r = fp_minmaxnum(a, b, false); break;
                        case Op::FmaxnmS: r = fp_minmaxnum(a, b, true); break;
                        case Op::FminS: r = fp_minmax(a, b, false); break;
                        default: r = fp_minmax(a, b, true); break;
                    }
                    wd(I.rd, r);
                } else {
                    const uint32_t a = state.v[I.rn][0], b = state.v[I.rm][0];
                    uint32_t r = 0;
                    switch (I.op) {
                        case Op::FaddS: r = fp_add(a, b); break;
                        case Op::FsubS: r = fp_sub(a, b); break;
                        case Op::FmulS: r = fp_mul(a, b); break;
                        case Op::FdivS: r = fp_div(a, b); break;
                        case Op::FminnmS: r = fp_minmaxnum(a, b, false); break;
                        case Op::FmaxnmS: r = fp_minmaxnum(a, b, true); break;
                        case Op::FminS: r = fp_minmax(a, b, false); break;
                        default: r = fp_minmax(a, b, true); break;
                    }
                    ws(I.rd, r);
                }
                break;
            }
            case Op::FmaddS: {
                if (I.fd) wd(I.rd, fp_muladd(rd64(I.ra), rd64(I.rn), rd64(I.rm)));
                else ws(I.rd, fp_muladd(state.v[I.ra][0], state.v[I.rn][0], state.v[I.rm][0]));
                break;
            }
            case Op::FmovSS: {
                if (I.fd) wd(I.rd, rd64(I.rn));
                else ws(I.rd, state.v[I.rn][0]);
                break;
            }
            case Op::FabsS: {
                if (I.fd) wd(I.rd, rd64(I.rn) & ~(uint64_t(1) << 63));
                else ws(I.rd, state.v[I.rn][0] & 0x7FFFFFFFu);
                break;
            }
            case Op::FnegS: {
                if (I.fd) wd(I.rd, rd64(I.rn) ^ (uint64_t(1) << 63));
                else ws(I.rd, state.v[I.rn][0] ^ 0x80000000u);
                break;
            }
            case Op::FsqrtS: {
                if (I.fd) wd(I.rd, fp_sqrt(rd64(I.rn)));
                else ws(I.rd, fp_sqrt(state.v[I.rn][0]));
                break;
            }
            case Op::FcvtSD: {  // d <- s
                const uint32_t a = state.v[I.rn][0];
                if (is_nan(a)) {
                    const uint64_t q = (uint64_t(a & 0x80000000u) << 32) | 0x7FF8000000000000ull | (uint64_t(a & 0x003FFFFFu) << 29);
                    wd(I.rd, q);
                } else {
                    wd(I.rd, std::bit_cast<uint64_t>(double(f32(a))));
                }
                break;
            }
            case Op::FcvtDS: {  // s <- d
                const uint64_t a = rd64(I.rn);
                if (is_nan(a)) {
                    const uint32_t q = uint32_t((a >> 32) & 0x80000000u) | 0x7FC00000u | uint32_t((a >> 29) & 0x003FFFFFu);
                    ws(I.rd, q);
                } else {
                    ws(I.rd, u32(float(std::bit_cast<double>(a))));
                }
                break;
            }
            case Op::Fcmp: {
                const uint8_t f = I.fd ? fp_compare(rd64(I.rn), rd64(I.rm)) : fp_compare(state.v[I.rn][0], state.v[I.rm][0]);
                state.N = (f & 8) != 0;
                state.Z = (f & 4) != 0;
                state.C = (f & 2) != 0;
                state.V = (f & 1) != 0;
                break;
            }
            case Op::Fcsel: {
                const unsigned src = cond_holds(state, I.cond) ? I.rn : I.rm;
                if (I.fd) wd(I.rd, rd64(src));
                else ws(I.rd, state.v[src][0]);
                break;
            }
            case Op::Scvtf: {
                const int64_t v = int64_t(rg(I.rn, true));
                if (I.fd) wd(I.rd, std::bit_cast<uint64_t>(double(v)));
                else ws(I.rd, u32(float(v)));
                break;
            }
            case Op::Fcvtzs: wg(I.rd, I.fd ? fp_to_s64(rd64(I.rn)) : fp_to_s64(state.v[I.rn][0]), true); break;
            case Op::FmovSW: ws(I.rd, uint32_t(rg(I.rn, false))); break;
            case Op::FmovWS: wg(I.rd, state.v[I.rn][0], false); break;
            case Op::FmovDX: wd(I.rd, rg(I.rn, true)); break;
            case Op::FmovXD: wg(I.rd, rd64(I.rn), true); break;
            case Op::Invalid: return fail("emu.decode", pc, "invalid instruction reached");
        }
        pc = next;
    }
}

}  // namespace jot
