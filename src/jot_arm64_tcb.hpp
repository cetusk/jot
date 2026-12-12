// jot_arm64_tcb.hpp -- Independent Minimal ARM64 (AArch64 / NEON) TCB + architectural emulator
//
// Untrusted generator x trusted verifier, second ISA. Nothing in this file includes or calls
// an encoder (neither jot_arm64_encoder.hpp nor jot_x64_encoder.hpp): it depends only on
// jot_ir.hpp (SHA-256, Digest) and jot_tcb.hpp (Diagnostic). It consists of:
//
//   1. verify_arm64_machine_code() -- an independent decoder for fixed 32-bit little-endian
//      AArch64 words that accepts ONLY a small whitelisted subset and runs the hazard / ABI /
//      CFI filter, producing a SHA-256 bound Arm64Certificate ("JOT-ARM64-CERT/1").
//   2. emulate_arm64() -- a deterministic architectural interpreter for exactly that subset
//      (bounds- and permission-checked memory regions, AAPCS64 callee-saved canaries, exact
//      IEEE-754 binary32 semantics incl. fused FMLA/FMADD, FMINNM/FMAXNM and NaN-propagating
//      FMIN/FMAX, AArch64 NaN propagation with FPCR = 0: round-to-nearest, no flush-to-zero, no
//      default-NaN). The host MXCSR is forced to FTZ = DAZ = 0 for the duration of emulation.
//
// Whitelisted subset (everything else is a hard reject):
//   integer   movz/movn/movk, add/sub/adds/subs (imm12, shifted reg), and/orr/eor (bitmask imm,
//             shifted reg; `mov` = orr Xd, xzr, Xm), ubfm (lsl/lsr/ubfx), cmp, csel, nop,
//             prfm (unsigned imm offset)
//   branches  b, b.cond (EQ..AL), cbz, cbnz, ret (0xD65F03C0 exactly)
//   ld/st     ldr/str q (128b), s (32b FP), w (32b), x (64b) with a GPR base (never sp) and
//             unsigned-imm offset, register offset (uxtw/lsl/sxtw/sxtx) or post-index
//   NEON 4S   dup (element / general), eor 16b, orr 16b (mov), fadd, fsub, fmul, fmla, fminnm,
//             fmaxnm, fmin, fmax, faddp (vector), faddp s (pairwise scalar), ins (general / element), umov
//   scalar FP fadd, fsub, fmul, fmadd, fminnm, fmaxnm, fmin, fmax (s), fmov s<-s, s<-w, w<-s
//
// Hard rejections (diagnostic code):
//   svc / hvc / smc -> hazard.syscall          brk / hlt / udf -> hazard.trap
//   msr / mrs / sys / ic / tlbi / at / eret / dcps / wfi / wfe -> hazard.privileged
//   dc (cache maintenance by VA / set-way: dc civac, dc cvac, ...)  -> hazard.rowhammer
//   br / braa / ret Xn (n != 30) / retaa / retab                     -> hazard.indirect_branch
//   bl / blr / blraa                                                 -> abi.call
//   adr / adrp / ldr (literal) / prfm (literal)                      -> abi.pc_relative
//   x19..x29, x30 (lr; only the implicit read of `ret`), v8..v15     -> abi.nonvolatile_reg
//   x18 (platform register: TEB on Windows-on-ARM, reserved on Apple) -> abi.platform_reg
//   sp in any SP-encoded operand slot, ldp/stp/extended-reg on sp     -> abi.stack
//   branch target outside [0, size) or not 4-byte aligned            -> cfi.branch_out_of_bounds
//   final instruction not ret                                        -> abi.no_ret
//   empty code / size % 4 != 0                                       -> abi.empty / decode.truncated
//   unallocated or #UNPREDICTABLE encodings (e.g. post-index Rt == Rn) -> decode.unallocated /
//   decode.unpredictable; anything else outside the subset           -> isa.unsupported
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
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace jot {

enum class Arm64Flow : uint8_t { Seq, Branch, CondBranch, Ret };

inline const char* arm64_flow_name(Arm64Flow f) {
    switch (f) {
        case Arm64Flow::Seq: return "seq";
        case Arm64Flow::Branch: return "b";
        case Arm64Flow::CondBranch: return "bcc";
        case Arm64Flow::Ret: return "ret";
    }
    return "?";
}

struct Arm64DecodedInst {
    size_t offset = 0;
    uint32_t word = 0;
    std::string mnemonic;      // full TCB disassembly, e.g. "fmla v16.4s, v24.4s, v28.4s"
    Arm64Flow flow = Arm64Flow::Seq;
    int64_t target = -1;       // absolute byte target of b / b.cond / cbz / cbnz
    uint32_t used_gprs = 0;    // bit r = x<r>/w<r> referenced (xzr/wzr are not registers)
    uint32_t used_vecs = 0;    // bit r = v<r>/q<r>/s<r> referenced
    bool writes_mem = false;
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
    Digest cert_digest{};
};

inline Digest compute_arm64_cert_digest(const Arm64Certificate& c) {
    Sha256 h;
    h.update("JOT-ARM64-CERT/1");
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
    return h.finish();
}

inline bool arm64_certificate_intact(const Arm64Certificate& c) { return compute_arm64_cert_digest(c) == c.cert_digest; }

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
    MovWide, AddSubImm, AddSubReg, LogImm, LogReg, Ubfm, Csel, Nop, Prfm,
    B, Bcond, Cbz, Ret,
    LdSt,
    DupElem, DupGen, Eor16b, Orr16b, Fadd4s, Fsub4s, Fmul4s, Fmla4s, Fminnm4s, Fmaxnm4s, Fmin4s, Fmax4s, Faddp4s, FaddpS,
    InsGen, InsElem, Umov,
    FaddS, FsubS, FmulS, FmaddS, FminnmS, FmaxnmS, FminS, FmaxS, FmovSS, FmovSW, FmovWS,
};

enum class AddrMode : uint8_t { UImm, Reg, Post };

struct Inst {
    Op op = Op::Invalid;
    bool sf = true;            // 64-bit integer operation
    uint8_t rd = 0, rn = 0, rm = 0, ra = 0;
    uint8_t opc = 0;           // movwide opc / logical opc
    bool sub = false, setflags = false;
    uint8_t shift = 0, amount = 0;
    uint64_t imm = 0;          // decoded immediate
    uint8_t immr = 0, imms = 0;
    uint8_t cond = 0;
    int64_t boff = 0;          // branch byte displacement
    // load / store
    bool load = false, vreg = false;
    uint8_t width = 0;         // access bytes: 4, 8, 16
    AddrMode am = AddrMode::UImm;
    int64_t ofs = 0;           // uimm (scaled) or post-index displacement
    uint8_t ext = 0, ext_shift = 0;
    uint8_t lane = 0, lane2 = 0;
    // TCB view
    std::string mnem;
    uint32_t gprs = 0, vecs = 0;
    bool sp = false, writes_mem = false;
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
        if (crn == 3) return D.reject("isa.unsupported", "barrier", "barrier / clrex outside the verified subset");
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
        if (w >> 31) return D.reject("abi.call", std::format("bl 0x{:04x}", pc + off), "direct call: verified units are leaf functions");
        I.op = Op::B;
        I.boff = off;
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
        if (rn == 31) return D.reject("abi.stack", std::format(".word 0x{:08x} ([sp])", w), "sp-based memory access: verified units are zero-stack leaves");
        if (ld_other) {
            const unsigned mode = bits(w, 11, 10);
            if (mode == 0) return D.reject("isa.unsupported", "ldur/stur", "unscaled-offset form outside the verified subset");
            if (mode == 2) return D.reject("isa.unsupported", "ldtr/sttr", "unprivileged load/store outside the verified subset");
            if (mode == 3) return D.reject("isa.unsupported", "ldr/str (pre-index)", "pre-index form outside the verified subset");
        }
        // prfm (unsigned immediate only)
        if (size == 3 && V == 0 && opc == 2) {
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
        if (V == 1 && size == 0 && (opc == 2 || opc == 3)) {
            scale = 4, rc = 'q', I.load = (opc == 3);
        } else if (V == 1 && size == 2 && opc <= 1) {
            scale = 2, rc = 's', I.load = (opc == 1);
        } else if (V == 0 && size == 2 && opc <= 1) {
            scale = 2, rc = 'w', I.load = (opc == 1);
        } else if (V == 0 && size == 3 && opc <= 1) {
            scale = 3, rc = 'x', I.load = (opc == 1);
        } else {
            return D.reject("isa.unsupported", std::format(".word 0x{:08x} (ld/st size={} V={} opc={})", w, size, V, opc),
                            "load/store data type outside the verified subset (q, s, w, x only)");
        }
        I.op = Op::LdSt;
        I.vreg = (V == 1);
        I.width = uint8_t(1u << scale);
        I.sf = (rc == 'x');
        I.writes_mem = !I.load;
        const std::string tname = I.vreg ? std::format("{}{}", rc, rt) : gname(rt, rc == 'x');
        if (I.vreg) D.v(rt);
        else D.g(rt);
        D.g(rn);
        const char* mn = I.load ? "ldr" : "str";
        if (ld_uimm) {
            I.am = AddrMode::UImm;
            I.ofs = int64_t(bits(w, 21, 10)) << scale;
            I.mnem = I.ofs ? std::format("{} {}, [{}, #{}]", mn, tname, gname(rn, true), I.ofs)
                           : std::format("{} {}, [{}]", mn, tname, gname(rn, true));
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
        if (I.opc == 3) return D.reject("isa.unsupported", "ands/tst (immediate)", "ands is outside the verified subset");
        if (!decode_bitmask(I.sf, N, I.immr, I.imms, I.imm)) {
            return D.reject("decode.unallocated", "and/orr/eor (immediate)", "reserved logical-immediate bitmask encoding");
        }
        I.op = Op::LogImm;
        D.g(rn);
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
        if (opc != 2) return D.reject("isa.unsupported", opc == 0 ? "sbfm" : "bfm", "only ubfm (lsl/lsr/ubfx) is in the verified subset");
        if (N != (I.sf ? 1u : 0u) || (!I.sf && (I.immr >= 32 || I.imms >= 32))) {
            return D.reject("decode.unallocated", "ubfm", "reserved bitfield encoding");
        }
        I.op = Op::Ubfm;
        D.g(rn);
        D.g(rd);
        const unsigned ds = I.sf ? 64 : 32;
        if (I.imms == ds - 1) I.mnem = std::format("lsr {}, {}, #{}", gname(rd, I.sf), gname(rn, I.sf), I.immr);
        else if (I.imms + 1u == I.immr) I.mnem = std::format("lsl {}, {}, #{}", gname(rd, I.sf), gname(rn, I.sf), ds - 1 - I.imms);
        else if (I.imms >= I.immr) I.mnem = std::format("ubfx {}, {}, #{}, #{}", gname(rd, I.sf), gname(rn, I.sf), I.immr, I.imms - I.immr + 1);
        else I.mnem = std::format("ubfm {}, {}, #{}, #{}", gname(rd, I.sf), gname(rn, I.sf), I.immr, I.imms);
        return I;
    }
    if ((w & 0x1F800000u) == 0x13800000u) return D.reject("isa.unsupported", "extr", "extract outside the verified subset");
    // ---------------------------------------------------------------- data processing (register)
    if ((w & 0x1F000000u) == 0x0A000000u) {  // logical shifted register
        I.sf = (w >> 31) != 0;
        I.opc = uint8_t(bits(w, 30, 29));
        I.shift = uint8_t(bits(w, 23, 22));
        I.amount = uint8_t(bits(w, 15, 10));
        if (I.opc == 3 || bits(w, 21, 21)) return D.reject("isa.unsupported", "ands/bic/orn/eon", "only and/orr/eor (register) are in the verified subset");
        if (!I.sf && I.amount >= 32) return D.reject("decode.unallocated", "logical (32-bit, imm6>=32)", "reserved shift amount");
        I.op = Op::LogReg;
        D.g(rn);
        D.g(rm);
        D.g(rd);
        static const char* kL[3] = {"and", "orr", "eor"};
        static const char* kS[4] = {"lsl", "lsr", "asr", "ror"};
        if (I.opc == 1 && rn == 31 && I.amount == 0) I.mnem = std::format("mov {}, {}", gname(rd, I.sf), gname(rm, I.sf));
        else if (I.amount) I.mnem = std::format("{} {}, {}, {}, {} #{}", kL[I.opc], gname(rd, I.sf), gname(rn, I.sf), gname(rm, I.sf), kS[I.shift], I.amount);
        else I.mnem = std::format("{} {}, {}, {}", kL[I.opc], gname(rd, I.sf), gname(rn, I.sf), gname(rm, I.sf));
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
        if (bits(w, 30, 29) != 0 || bits(w, 11, 10) != 0) return D.reject("isa.unsupported", "csinc/csinv/csneg", "only csel is in the verified subset");
        I.op = Op::Csel;
        I.sf = (w >> 31) != 0;
        I.cond = uint8_t(bits(w, 15, 12));
        D.g(rn);
        D.g(rm);
        D.g(rd);
        I.mnem = std::format("csel {}, {}, {}, {}", gname(rd, I.sf), gname(rn, I.sf), gname(rm, I.sf), kCondName[I.cond]);
        return I;
    }
    // ---------------------------------------------------------------- SIMD & FP
    struct Same3 {
        uint32_t value;
        Op op;
        const char* name;
        bool b16;
    };
    static constexpr Same3 kSame3[] = {
        {0x4E20D400u, Op::Fadd4s, "fadd", false},   {0x4EA0D400u, Op::Fsub4s, "fsub", false},
        {0x6E20DC00u, Op::Fmul4s, "fmul", false},   {0x4E20CC00u, Op::Fmla4s, "fmla", false},
        {0x4EA0C400u, Op::Fminnm4s, "fminnm", false}, {0x4E20C400u, Op::Fmaxnm4s, "fmaxnm", false},
        {0x4EA0F400u, Op::Fmin4s, "fmin", false},     {0x4E20F400u, Op::Fmax4s, "fmax", false},
        {0x6E20D400u, Op::Faddp4s, "faddp", false}, {0x6E201C00u, Op::Eor16b, "eor", true},
        {0x4EA01C00u, Op::Orr16b, "orr", true},
    };
    for (const Same3& s : kSame3) {
        if ((w & 0xFFE0FC00u) == s.value) {
            I.op = s.op;
            D.v(rd);
            D.v(rn);
            D.v(rm);
            if (s.b16) {
                if (s.op == Op::Orr16b && rn == rm) I.mnem = std::format("mov v{}.16b, v{}.16b", rd, rn);
                else I.mnem = std::format("{} v{}.16b, v{}.16b, v{}.16b", s.name, rd, rn, rm);
            } else {
                I.mnem = std::format("{} {}, {}, {}", s.name, vreg_q(rd), vreg_q(rn), vreg_q(rm));
            }
            return I;
        }
    }
    const unsigned imm5 = bits(w, 20, 16);
    auto s_lane = [&](unsigned i5, uint8_t& lane) -> bool {
        if ((i5 & 7u) != 4u) return false;
        lane = uint8_t(i5 >> 3);
        return true;
    };
    if ((w & 0xFFE0FC00u) == 0x4E000400u) {  // dup (element)
        if (!s_lane(imm5, I.lane)) return D.reject("isa.unsupported", "dup (element, non-4S)", "only dup v.4s, v.s[i] is in the verified subset");
        I.op = Op::DupElem;
        D.v(rd);
        D.v(rn);
        I.mnem = std::format("dup {}, v{}.s[{}]", vreg_q(rd), rn, I.lane);
        return I;
    }
    if ((w & 0xFFE0FC00u) == 0x4E000C00u) {  // dup (general)
        if (imm5 != 4u) return D.reject("isa.unsupported", "dup (general, non-4S)", "only dup v.4s, w is in the verified subset");
        I.op = Op::DupGen;
        D.v(rd);
        D.g(rn);
        I.mnem = std::format("dup {}, {}", vreg_q(rd), gname(rn, false));
        return I;
    }
    if ((w & 0xFFE0FC00u) == 0x4E001C00u) {  // ins (general)
        if (!s_lane(imm5, I.lane)) return D.reject("isa.unsupported", "ins (general, non-S)", "only ins v.s[i], w is in the verified subset");
        I.op = Op::InsGen;
        D.v(rd);
        D.g(rn);
        I.mnem = std::format("mov v{}.s[{}], {}", rd, I.lane, gname(rn, false));
        return I;
    }
    if ((w & 0xFFE08400u) == 0x6E000400u) {  // ins (element)
        const unsigned imm4 = bits(w, 14, 11);
        if (!s_lane(imm5, I.lane) || (imm4 & 3u) != 0) return D.reject("isa.unsupported", "ins (element, non-S)", "only ins v.s[i], v.s[j] is in the verified subset");
        I.lane2 = uint8_t(imm4 >> 2);
        I.op = Op::InsElem;
        D.v(rd);
        D.v(rn);
        I.mnem = std::format("mov v{}.s[{}], v{}.s[{}]", rd, I.lane, rn, I.lane2);
        return I;
    }
    if ((w & 0xFFE0FC00u) == 0x0E003C00u) {  // umov w, v.s[i]
        if (!s_lane(imm5, I.lane)) return D.reject("isa.unsupported", "umov (non-S)", "only umov w, v.s[i] is in the verified subset");
        I.op = Op::Umov;
        D.g(rd);
        D.v(rn);
        I.sf = false;
        I.mnem = std::format("mov {}, v{}.s[{}]", gname(rd, false), rn, I.lane);
        return I;
    }
    if ((w & 0xFFFFFC00u) == 0x7E30D800u) {  // faddp s, v.2s
        I.op = Op::FaddpS;
        D.v(rd);
        D.v(rn);
        I.mnem = std::format("faddp s{}, v{}.2s", rd, rn);
        return I;
    }
    if ((w & 0xFFE00C00u) == 0x1E200800u) {  // scalar FP 2-source (single)
        const unsigned opcode = bits(w, 15, 12);
        const char* nm = nullptr;
        switch (opcode) {
            case 0: I.op = Op::FmulS, nm = "fmul"; break;
            case 2: I.op = Op::FaddS, nm = "fadd"; break;
            case 3: I.op = Op::FsubS, nm = "fsub"; break;
            case 4: I.op = Op::FmaxS, nm = "fmax"; break;
            case 5: I.op = Op::FminS, nm = "fmin"; break;
            case 6: I.op = Op::FmaxnmS, nm = "fmaxnm"; break;
            case 7: I.op = Op::FminnmS, nm = "fminnm"; break;
            default:
                I.op = Op::Invalid;
                return D.reject("isa.unsupported", std::format("fp2 s (opcode={})", opcode), "fdiv/fnmul are outside the verified subset");
        }
        D.v(rd);
        D.v(rn);
        D.v(rm);
        I.mnem = std::format("{} s{}, s{}, s{}", nm, rd, rn, rm);
        return I;
    }
    if ((w & 0xFFE08000u) == 0x1F000000u) {  // fmadd s
        I.op = Op::FmaddS;
        I.ra = uint8_t(bits(w, 14, 10));
        D.v(rd);
        D.v(rn);
        D.v(rm);
        D.v(I.ra);
        I.mnem = std::format("fmadd s{}, s{}, s{}, s{}", rd, rn, rm, I.ra);
        return I;
    }
    if ((w & 0xFFFFFC00u) == 0x1E204000u) {
        I.op = Op::FmovSS;
        D.v(rd);
        D.v(rn);
        I.mnem = std::format("fmov s{}, s{}", rd, rn);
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

inline uint32_t read_word(std::span<const uint8_t> code, size_t off) {
    return uint32_t(code[off]) | (uint32_t(code[off + 1]) << 8) | (uint32_t(code[off + 2]) << 16) | (uint32_t(code[off + 3]) << 24);
}

}  // namespace arm64_detail

// =====================================================================================
// 1. verify_arm64_machine_code
// =====================================================================================
inline Arm64Certificate verify_arm64_machine_code(std::span<const uint8_t> code, const Digest& ir_hash = Digest{}) {
    using namespace arm64_detail;
    Arm64Certificate cert;
    cert.sha256_code = sha256(code);
    cert.sha256_ir = ir_hash;
    cert.code_size = code.size();
    auto add = [&](std::string c, std::string where, std::string msg) {
        cert.diagnostics.push_back(Diagnostic{std::move(c), std::move(where), std::move(msg)});
    };
    if (code.empty()) add("abi.empty", "unit", "empty code unit");
    if (code.size() % 4 != 0) {
        add("decode.truncated", std::format("pc=0x{:04x}", code.size() & ~size_t(3)),
            std::format("code size {} is not a multiple of 4 (AArch64 instructions are fixed 32-bit words)", code.size()));
    }
    const size_t n = code.size() / 4;
    for (size_t k = 0; k < n; ++k) {
        const size_t off = 4 * k;
        const uint32_t w = read_word(code, off);
        const Inst I = decode(w, static_cast<int64_t>(off));
        Arm64DecodedInst d;
        d.offset = off;
        d.word = w;
        d.mnemonic = I.mnem;
        d.used_gprs = I.gprs;
        d.used_vecs = I.vecs;
        d.writes_mem = I.writes_mem;
        const std::string where = std::format("pc=0x{:04x}", off);
        if (!I.code.empty()) {
            add(I.code, where, std::format("{}: {}", I.mnem, I.msg));
        } else {
            switch (I.op) {
                case Op::B: d.flow = Arm64Flow::Branch, d.target = static_cast<int64_t>(off) + I.boff; break;
                case Op::Bcond:
                case Op::Cbz: d.flow = Arm64Flow::CondBranch, d.target = static_cast<int64_t>(off) + I.boff; break;
                case Op::Ret: d.flow = Arm64Flow::Ret; break;
                default: break;
            }
            if (I.sp) add("abi.stack", where, std::format("{}: sp operand (verified units are zero-stack leaves)", I.mnem));
            for (unsigned r = 19; r <= 29; ++r) {
                if ((I.gprs >> r) & 1u) {
                    add("abi.nonvolatile_reg", where, std::format("{}: references AAPCS64 callee-saved register x{}{}", I.mnem, r, r == 29 ? " (fp)" : ""));
                }
            }
            if (I.gprs & kArm64LinkReg) add("abi.nonvolatile_reg", where, std::format("{}: references x30 (lr) outside the implicit ret", I.mnem));
            if (I.gprs & kArm64PlatformReg) add("abi.platform_reg", where, std::format("{}: references x18 (platform register)", I.mnem));
            for (unsigned r = 8; r <= 15; ++r) {
                if ((I.vecs >> r) & 1u) {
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
    for (const Arm64DecodedInst& i : cert.listing) {
        if (i.flow != Arm64Flow::Branch && i.flow != Arm64Flow::CondBranch) continue;
        if (i.target < 0 || i.target >= static_cast<int64_t>(n * 4) || (i.target & 3) != 0) {
            add("cfi.branch_out_of_bounds", std::format("pc=0x{:04x}", i.offset),
                std::format("{}: target {} lies outside [0, {}) or is not 4-byte aligned", i.mnemonic, i.target, n * 4));
        }
    }
    if (!cert.listing.empty() && cert.listing.back().flow != Arm64Flow::Ret) {
        add("abi.no_ret", std::format("pc=0x{:04x}", cert.listing.back().offset), "final instruction must be ret (no fall-through out of the unit)");
    }
    cert.verified = cert.diagnostics.empty();
    cert.cert_digest = compute_arm64_cert_digest(cert);
    return cert;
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
};

// Deterministic AAPCS64 canaries planted before execution and checked on ret.
inline uint64_t arm64_gpr_canary(unsigned r) { return 0xC0DE5AFE00000000ull ^ (uint64_t(r) * 0x9E3779B97F4A7C15ull); }
inline constexpr uint64_t kArm64SpCanary = 0x00007FFFFFFF0000ull;   // 16B aligned, never mapped
inline constexpr uint64_t kArm64LrCanary = 0x00007FF7DEAD0000ull;   // caller return address sentinel
inline uint32_t arm64_vec_canary(unsigned r, unsigned lane) { return 0x5EED0000u ^ (r << 8) ^ (lane * 0x01010101u) ^ 0xA5A50000u; }

namespace arm64_detail {

inline float f32(uint32_t b) { return std::bit_cast<float>(b); }
inline uint32_t u32(float f) { return std::bit_cast<uint32_t>(f); }
inline bool is_nan(uint32_t b) { return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0; }
inline bool is_snan(uint32_t b) { return is_nan(b) && (b & 0x00400000u) == 0; }
inline constexpr uint32_t kDefaultNaN = 0x7FC00000u;

// FPProcessNaNs (FPCR.DN = 0): first signalling NaN (quietened), else first quiet NaN.
inline bool process_nans(uint32_t a, uint32_t b, uint32_t& out) {
    if (is_snan(a)) return out = a | 0x00400000u, true;
    if (is_snan(b)) return out = b | 0x00400000u, true;
    if (is_nan(a)) return out = a, true;
    if (is_nan(b)) return out = b, true;
    return false;
}

inline uint32_t fp_result(float r) {
    const uint32_t b = u32(r);
    return is_nan(b) ? kDefaultNaN : b;  // NaN generated by an invalid operation: default NaN
}

inline uint32_t fp_add(uint32_t a, uint32_t b) {
    uint32_t n;
    if (process_nans(a, b, n)) return n;
    return fp_result(f32(a) + f32(b));
}
inline uint32_t fp_sub(uint32_t a, uint32_t b) {
    uint32_t n;
    if (process_nans(a, b, n)) return n;
    return fp_result(f32(a) - f32(b));
}
inline uint32_t fp_mul(uint32_t a, uint32_t b) {
    uint32_t n;
    if (process_nans(a, b, n)) return n;
    return fp_result(f32(a) * f32(b));
}
// FPMulAdd(addend, op1, op2) = addend + op1 * op2, a single rounding.
inline uint32_t fp_muladd(uint32_t addend, uint32_t op1, uint32_t op2) {
    const bool inf_zero = ((op1 & 0x7FFFFFFFu) == 0x7F800000u && (op2 & 0x7FFFFFFFu) == 0) ||
                          ((op2 & 0x7FFFFFFFu) == 0x7F800000u && (op1 & 0x7FFFFFFFu) == 0);
    if (is_snan(addend)) return addend | 0x00400000u;
    if (is_snan(op1)) return op1 | 0x00400000u;
    if (is_snan(op2)) return op2 | 0x00400000u;
    if (is_nan(addend)) return inf_zero ? kDefaultNaN : addend;
    if (is_nan(op1)) return op1;
    if (is_nan(op2)) return op2;
    return fp_result(std::fma(f32(op1), f32(op2), f32(addend)));
}
// FPMinNum / FPMaxNum (IEEE 754-2008 minNum / maxNum; -0 < +0).
inline uint32_t fp_minmaxnum(uint32_t a, uint32_t b, bool is_max) {
    const bool qa = is_nan(a) && !is_snan(a), qb = is_nan(b) && !is_snan(b);
    if (qa && !is_nan(b)) return b;
    if (qb && !is_nan(a)) return a;
    uint32_t n;
    if (process_nans(a, b, n)) return n;
    const float fa = f32(a), fb = f32(b);
    if (fa == fb) {  // equal values incl. +0 / -0
        return is_max ? (a & b) : (a | b);  // max(+0,-0)=+0 (sign AND), min(+0,-0)=-0 (sign OR)
    }
    return is_max ? (fa > fb ? a : b) : (fa < fb ? a : b);
}

// FPMin / FPMax (AArch64 FMIN / FMAX): any NaN operand propagates (signalling NaNs first, quietened);
// otherwise the IEEE minimum / maximum with -0 < +0.
inline uint32_t fp_minmax(uint32_t a, uint32_t b, bool is_max) {
    uint32_t n;
    if (process_nans(a, b, n)) return n;
    const float fa = f32(a), fb = f32(b);
    if (fa == fb) return is_max ? (a & b) : (a | b);
    return is_max ? (fa > fb ? a : b) : (fa < fb ? a : b);
}

// AArch64 FPCR = 0 means no flush-to-zero; the host evaluates binary32 arithmetic with SSE, so the
// emulator runs with MXCSR.FTZ = MXCSR.DAZ = 0 and restores the caller's MXCSR on every exit.
class HostFpcrZeroGuard {
public:
    HostFpcrZeroGuard() noexcept : saved_(_mm_getcsr()) { _mm_setcsr(saved_ & ~0x8040u); }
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

}  // namespace arm64_detail

// Runs `code` (which must be certified by `cert`) on `state` with the given memory regions.
// The caller supplies arguments in x0..x7 / v0..v7; x18..x29, x30 (lr), sp and v8..v15 are
// overwritten with deterministic canaries and checked bit-for-bit when ret executes.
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
    const size_t n = code.size() / 4;
    std::vector<Inst> prog;
    prog.reserve(n);
    for (size_t k = 0; k < n; ++k) {
        prog.push_back(decode(read_word(code, 4 * k), static_cast<int64_t>(4 * k)));
        if (prog.back().op == Op::Invalid) return fail("emu.decode", 4 * k, "certified word failed to decode");
    }
    // Plant canaries.
    for (unsigned r = 18; r <= 29; ++r) state.x[r] = arm64_gpr_canary(r);
    state.x[30] = kArm64LrCanary;
    state.sp = kArm64SpCanary;
    for (unsigned r = 8; r <= 15; ++r) {
        for (unsigned l = 0; l < 4; ++l) state.v[r][l] = arm64_vec_canary(r, l);
    }
    state.steps = 0;

    auto rg = [&](unsigned r, bool sf) -> uint64_t {
        if (r == 31) return 0;
        return sf ? state.x[r] : (state.x[r] & 0xFFFFFFFFull);
    };
    auto wg = [&](unsigned r, uint64_t val, bool sf) {
        if (r != 31) state.x[r] = sf ? val : (val & 0xFFFFFFFFull);
    };
    auto wq = [&](unsigned r, const std::array<uint32_t, 4>& q) { state.v[r] = q; };
    auto ws = [&](unsigned r, uint32_t s) { state.v[r] = {s, 0u, 0u, 0u}; };
    auto find = [&](uint64_t addr, unsigned width) -> Arm64MemRegion* {
        if (addr > std::numeric_limits<uint64_t>::max() - width) return nullptr;
        for (Arm64MemRegion& m : mem) {
            if (addr >= m.base && addr - m.base <= m.data.size() && m.data.size() - (addr - m.base) >= width) return &m;
        }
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

    uint64_t pc = 0;
    for (;;) {
        if (state.steps >= max_steps) return fail("emu.step_limit", pc, std::format("step limit {} exhausted (non-termination?)", max_steps));
        if ((pc & 3) != 0 || pc / 4 >= n) return fail("emu.pc_out_of_bounds", pc, "control left the code unit");
        const Inst& I = prog[size_t(pc / 4)];
        ++state.steps;
        uint64_t next = pc + 4;
        switch (I.op) {
            case Op::Nop:
            case Op::Prfm: break;  // prefetch hints never fault
            case Op::Ret: {
                for (unsigned r = 18; r <= 29; ++r) {
                    if (state.x[r] != arm64_gpr_canary(r)) return fail("emu.callee_saved_clobbered", pc, std::format("x{} changed", r));
                }
                if (state.x[30] != kArm64LrCanary) return fail("emu.callee_saved_clobbered", pc, "x30 (lr) changed");
                if (state.sp != kArm64SpCanary) return fail("emu.callee_saved_clobbered", pc, "sp changed");
                for (unsigned r = 8; r <= 15; ++r) {
                    for (unsigned l = 0; l < 4; ++l) {
                        if (state.v[r][l] != arm64_vec_canary(r, l)) return fail("emu.callee_saved_clobbered", pc, std::format("v{} changed", r));
                    }
                }
                return state.steps;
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
                const uint64_t a = rg(I.rn, I.sf);
                const uint64_t r = I.sub ? add_with_carry(a, ~I.imm, true, I.sf, I.setflags) : add_with_carry(a, I.imm, false, I.sf, I.setflags);
                wg(I.rd, r, I.sf);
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
                const uint64_t b = I.op == Op::LogImm ? I.imm : shift_val(rg(I.rm, I.sf), I.shift, I.amount, I.sf);
                const uint64_t r = I.opc == 0 ? (a & b) : I.opc == 1 ? (a | b) : (a ^ b);
                wg(I.rd, r, I.sf);
                break;
            }
            case Op::Ubfm: {
                const uint64_t src = rg(I.rn, I.sf);
                const unsigned ds = I.sf ? 64 : 32;
                uint64_t r;
                if (I.imms >= I.immr) r = (src >> I.immr) & ones(unsigned(I.imms - I.immr + 1));
                else r = (src & ones(unsigned(I.imms + 1))) << (ds - I.immr);
                wg(I.rd, r, I.sf);
                break;
            }
            case Op::Csel: wg(I.rd, cond_holds(state, I.cond) ? rg(I.rn, I.sf) : rg(I.rm, I.sf), I.sf); break;
            case Op::LdSt: {
                const uint64_t base = state.x[I.rn];
                uint64_t addr = base;
                if (I.am == AddrMode::UImm) {
                    addr = base + uint64_t(I.ofs);
                } else if (I.am == AddrMode::Reg) {
                    uint64_t idx = rg(I.rm, (I.ext & 1u) != 0);
                    if (I.ext == 6) idx = static_cast<uint64_t>(sext(idx, 32));
                    addr = base + (idx << I.ext_shift);
                }
                Arm64MemRegion* m = find(addr, I.width);
                if (!m) {
                    return fail(I.load ? "emu.oob_read" : "emu.oob_write", pc,
                                std::format("{}: [0x{:x}, +{}) is outside every mapped region", I.mnem, addr, I.width));
                }
                uint8_t* p = m->data.data() + (addr - m->base);
                if (I.load) {
                    if (I.vreg && I.width == 16) {
                        std::array<uint32_t, 4> q;
                        std::memcpy(q.data(), p, 16);
                        wq(I.rd, q);
                    } else if (I.vreg) {
                        uint32_t s;
                        std::memcpy(&s, p, 4);
                        ws(I.rd, s);
                    } else if (I.width == 8) {
                        uint64_t x;
                        std::memcpy(&x, p, 8);
                        wg(I.rd, x, true);
                    } else {
                        uint32_t x;
                        std::memcpy(&x, p, 4);
                        wg(I.rd, x, false);
                    }
                } else {
                    if (!m->writable) {
                        return fail("emu.readonly_write", pc, std::format("{}: store into read-only region '{}'", I.mnem, m->name));
                    }
                    if (I.vreg && I.width == 16) {
                        std::memcpy(p, state.v[I.rd].data(), 16);
                    } else if (I.vreg) {
                        std::memcpy(p, &state.v[I.rd][0], 4);
                    } else if (I.width == 8) {
                        const uint64_t x = rg(I.rd, true);
                        std::memcpy(p, &x, 8);
                    } else {
                        const uint32_t x = uint32_t(rg(I.rd, false));
                        std::memcpy(p, &x, 4);
                    }
                }
                if (I.am == AddrMode::Post) state.x[I.rn] = base + uint64_t(I.ofs);
                break;
            }
            case Op::DupElem: {
                const uint32_t e = state.v[I.rn][I.lane];
                wq(I.rd, {e, e, e, e});
                break;
            }
            case Op::DupGen: {
                const uint32_t e = uint32_t(rg(I.rn, false));
                wq(I.rd, {e, e, e, e});
                break;
            }
            case Op::Eor16b:
            case Op::Orr16b: {
                std::array<uint32_t, 4> r;
                for (unsigned l = 0; l < 4; ++l) {
                    r[l] = I.op == Op::Eor16b ? (state.v[I.rn][l] ^ state.v[I.rm][l]) : (state.v[I.rn][l] | state.v[I.rm][l]);
                }
                wq(I.rd, r);
                break;
            }
            case Op::Fadd4s:
            case Op::Fsub4s:
            case Op::Fmul4s:
            case Op::Fmla4s:
            case Op::Fminnm4s:
            case Op::Fmaxnm4s:
            case Op::Fmin4s:
            case Op::Fmax4s: {
                std::array<uint32_t, 4> r;
                const auto& a = state.v[I.rn];
                const auto& b = state.v[I.rm];
                const auto& d = state.v[I.rd];
                for (unsigned l = 0; l < 4; ++l) {
                    switch (I.op) {
                        case Op::Fadd4s: r[l] = fp_add(a[l], b[l]); break;
                        case Op::Fsub4s: r[l] = fp_sub(a[l], b[l]); break;
                        case Op::Fmul4s: r[l] = fp_mul(a[l], b[l]); break;
                        case Op::Fmla4s: r[l] = fp_muladd(d[l], a[l], b[l]); break;
                        case Op::Fminnm4s: r[l] = fp_minmaxnum(a[l], b[l], false); break;
                        case Op::Fmin4s: r[l] = fp_minmax(a[l], b[l], false); break;
                        case Op::Fmax4s: r[l] = fp_minmax(a[l], b[l], true); break;
                        default: r[l] = fp_minmaxnum(a[l], b[l], true); break;
                    }
                }
                wq(I.rd, r);
                break;
            }
            case Op::Faddp4s: {
                const auto a = state.v[I.rn];
                const auto b = state.v[I.rm];
                wq(I.rd, {fp_add(a[0], a[1]), fp_add(a[2], a[3]), fp_add(b[0], b[1]), fp_add(b[2], b[3])});
                break;
            }
            case Op::FaddpS: ws(I.rd, fp_add(state.v[I.rn][0], state.v[I.rn][1])); break;
            case Op::InsGen: state.v[I.rd][I.lane] = uint32_t(rg(I.rn, false)); break;
            case Op::InsElem: {
                const uint32_t e = state.v[I.rn][I.lane2];
                state.v[I.rd][I.lane] = e;
                break;
            }
            case Op::Umov: wg(I.rd, state.v[I.rn][I.lane], false); break;
            case Op::FaddS: ws(I.rd, fp_add(state.v[I.rn][0], state.v[I.rm][0])); break;
            case Op::FsubS: ws(I.rd, fp_sub(state.v[I.rn][0], state.v[I.rm][0])); break;
            case Op::FmulS: ws(I.rd, fp_mul(state.v[I.rn][0], state.v[I.rm][0])); break;
            case Op::FmaddS: ws(I.rd, fp_muladd(state.v[I.ra][0], state.v[I.rn][0], state.v[I.rm][0])); break;
            case Op::FminnmS: ws(I.rd, fp_minmaxnum(state.v[I.rn][0], state.v[I.rm][0], false)); break;
            case Op::FmaxnmS: ws(I.rd, fp_minmaxnum(state.v[I.rn][0], state.v[I.rm][0], true)); break;
            case Op::FminS: ws(I.rd, fp_minmax(state.v[I.rn][0], state.v[I.rm][0], false)); break;
            case Op::FmaxS: ws(I.rd, fp_minmax(state.v[I.rn][0], state.v[I.rm][0], true)); break;
            case Op::FmovSS: ws(I.rd, state.v[I.rn][0]); break;
            case Op::FmovSW: ws(I.rd, uint32_t(rg(I.rn, false))); break;
            case Op::FmovWS: wg(I.rd, state.v[I.rn][0], false); break;
            case Op::Invalid: return fail("emu.decode", pc, "invalid instruction reached");
        }
        pc = next;
    }
}

}  // namespace jot
