// jot_arm64_encoder.hpp -- 100% custom AArch64 (ARM64 NEON / ASIMD) cross-ISA compiler (namespace jot)
//
// UNTRUSTED candidate generator for the `arm64.neon_neoverse_v2` target. Zero LLVM, zero
// external dependencies. Everything emitted here is re-decoded by the independent ARM64
// Minimal TCB (jot_arm64_tcb.hpp) and executed only on its certified architectural emulator.
//
//   * Arm64CodeBuffer / Arm64Asm: little-endian 32-bit instruction emitter with labels,
//     PC-relative fix-ups for b (imm26), b.cond / cbz / cbnz (imm19) with range checks, and a
//     Silicon Provenance Map entry (L2 @wave statement + L0 @axiom obligation) per word.
//   * compile_unit_arm64(UnitIR): retargets the ISA-independent Layer 0 (@axiom) + Layer 1
//     (@topology) + Layer 2 (@wave) of an existing x86-64 `.jots` unit to AArch64 NEON
//     (W = 4 f32 lanes per 128-bit q register). No ARM64-specific `.jots` is needed: the
//     @silicon[x86_64...] block is ignored, the kernel family is recognised from the @axiom
//     signature + @wave dataflow, and the lowering parameters are DERIVED from the IR:
//       - elementwise units (axpy): unroll U from @wave `unroll(U)`   -> 4*U floats / iter
//       - reductions (clamp_sum, dot, spmv): K = L / 4 accumulators, where L is the lane-chain
//         divisor of the @axiom Higham bound gamma_f32(ceil_div(n, L) + c). The ARM64 rounding
//         depth is  ceil(n/L) [main chains] + 1 [remainder ladder] + log2(K) [accumulator tree]
//         + 2 [faddp 4->1] + 1 [scalar tail merge]  and the compiler refuses the unit unless
//         log2(K) + 4 <= c, so the L0 bound holds for EVERY n, not just the tested ones.
//     Every unit: main loop (4K or 4U floats / iter) -> remainder ladder of 4-wide blocks ->
//     <= 3-element scalar tail. Zero over-reads: every access lies inside [base, base + n).
//     AAPCS64 leaf, zero stack, volatile registers only (x0..x17, v0..v7, v16..v31).
//       axpy_f32 / axpy_f32_aot  x0=N, x1=X, x2=Y, s0=alpha                       -> void
//       clamp_sum_f32            x0=N, x1=A, s0=lo, s1=hi                         -> s0
//       wave_dot_f32 / dot_f32   x0=N, x1=A, x2=B                                 -> s0
//       spmv_csr_f32             x0=NRows, x1=row_ptr, x2=col_idx, x3=val, x4=X, x5=Y -> void
//   * validate_arm64_unit(UnitIR): compile -> verify_arm64_machine_code -> emulate_arm64 over
//     N in {0,1,2,3,4,5,7,8,15,16,33,65} (plus CSR matrices for spmv) with exact-sized memory
//     regions, IEEE-exact / Higham-bounded oracles and AAPCS64 callee-saved canary checks.
#pragma once

#include "jot_arm64_tcb.hpp"
#include "jot_ir.hpp"
#include "jot_x64_encoder.hpp"  // ProvenanceEntry (shared Silicon Provenance Map record)

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace jot {

inline constexpr std::string_view kArm64Target = "arm64.neon_neoverse_v2";

namespace a64 {

enum Cond : uint8_t { EQ = 0, NE, HS, LO, MI, PL, VS, VC, HI, LS, GE, LT, GT, LE, AL };
inline constexpr uint8_t ZR = 31;

inline const char* cond_name(Cond c) {
    static const char* k[15] = {"eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al"};
    return k[c];
}
inline std::string gx(unsigned r) { return r == 31 ? "xzr" : std::format("x{}", r); }
inline std::string gw(unsigned r) { return r == 31 ? "wzr" : std::format("w{}", r); }
inline std::string g(unsigned r, bool sf) { return sf ? gx(r) : gw(r); }
inline std::string v4(unsigned r) { return std::format("v{}.4s", r); }

inline void need(bool ok, const char* what) {
    if (!ok) throw std::logic_error(what);
}
inline uint32_t R(unsigned r) {
    need(r < 32, "register index out of range");
    return r;
}

}  // namespace a64

class Arm64CodeBuffer {
public:
    struct Label {
        int id = -1;
    };
    enum class Fix : uint8_t { Imm26, Imm19 };

    std::vector<uint8_t> bytes;
    std::vector<ProvenanceEntry> provenance;

    Label new_label() {
        labels_.push_back(-1);
        return Label{static_cast<int>(labels_.size() - 1)};
    }
    void bind(Label l) {
        if (labels_.at(size_t(l.id)) != -1) throw std::logic_error("label bound twice");
        labels_[size_t(l.id)] = static_cast<int64_t>(bytes.size());
    }
    int64_t label_pos(Label l) const { return labels_.at(size_t(l.id)); }
    size_t pc() const { return bytes.size(); }

    void context(std::string layer2, std::string layer0) {
        l2_ = std::move(layer2);
        l0_ = std::move(layer0);
    }

    void emit(uint32_t word, std::string desc) {
        provenance.push_back(ProvenanceEntry{bytes.size(), l2_, l0_, std::move(desc)});
        for (int i = 0; i < 4; ++i) bytes.push_back(uint8_t(word >> (8 * i)));
    }
    void emit_fix(uint32_t word, Label l, Fix kind, std::string desc) {
        fixups_.push_back(FixUp{bytes.size(), l.id, kind});
        emit(word, std::move(desc));
    }

    // Resolves every PC-relative fix-up (range checked); call once after the last emit.
    void finalize() {
        for (const FixUp& f : fixups_) {
            const int64_t tgt = labels_.at(size_t(f.label));
            if (tgt < 0) throw std::logic_error("branch to unbound label");
            const int64_t delta = tgt - static_cast<int64_t>(f.pos);
            if (delta % 4 != 0) throw std::logic_error("misaligned branch delta");
            const int64_t imm = delta / 4;
            uint32_t w = uint32_t(bytes[f.pos]) | (uint32_t(bytes[f.pos + 1]) << 8) | (uint32_t(bytes[f.pos + 2]) << 16) |
                         (uint32_t(bytes[f.pos + 3]) << 24);
            if (f.kind == Fix::Imm26) {
                if (imm < -(int64_t(1) << 25) || imm >= (int64_t(1) << 25)) throw std::logic_error("b target out of imm26 range");
                w |= uint32_t(imm) & 0x03FFFFFFu;
            } else {
                if (imm < -(int64_t(1) << 18) || imm >= (int64_t(1) << 18)) throw std::logic_error("b.cond/cbz target out of imm19 range");
                w |= (uint32_t(imm) & 0x7FFFFu) << 5;
            }
            for (int i = 0; i < 4; ++i) bytes[f.pos + size_t(i)] = uint8_t(w >> (8 * i));
            for (ProvenanceEntry& p : provenance) {
                if (p.pc_offset == f.pos) p.asm_desc += std::format(" 0x{:04x}", tgt);
            }
        }
        fixups_.clear();
    }

private:
    struct FixUp {
        size_t pos;
        int label;
        Fix kind;
    };
    std::vector<int64_t> labels_;
    std::vector<FixUp> fixups_;
    std::string l2_, l0_;
};

// Typed AArch64 assembler over Arm64CodeBuffer. Only encodings in the TCB whitelist exist here.
class Arm64Asm {
public:
    using Label = Arm64CodeBuffer::Label;
    explicit Arm64Asm(Arm64CodeBuffer& b) : b_(b) {}

    // ---- integer ------------------------------------------------------------------------
    void movz(unsigned rd, uint16_t imm16, unsigned hw = 0) {
        b_.emit(0xD2800000u | (uint32_t(hw & 3) << 21) | (uint32_t(imm16) << 5) | a64::R(rd),
                (hw & 3) != 0 ? std::format("movz {}, #0x{:x}, lsl #{}", a64::gx(rd), imm16, (hw & 3) * 16)
                              : std::format("movz {}, #0x{:x}", a64::gx(rd), imm16));
    }
    void add_imm(unsigned rd, unsigned rn, uint32_t imm12, bool sf = true) { addsub_imm(false, false, rd, rn, imm12, sf); }
    void sub_imm(unsigned rd, unsigned rn, uint32_t imm12, bool sf = true) { addsub_imm(true, false, rd, rn, imm12, sf); }
    void subs_imm(unsigned rd, unsigned rn, uint32_t imm12, bool sf = true) { addsub_imm(true, true, rd, rn, imm12, sf); }
    void cmp_imm(unsigned rn, uint32_t imm12, bool lsl12 = false) {
        a64::need(imm12 < 4096, "cmp imm12 out of range");
        b_.emit(0xF100001Fu | (lsl12 ? (1u << 22) : 0u) | (imm12 << 10) | (a64::R(rn) << 5),
                lsl12 ? std::format("cmp {}, #{}, lsl #12", a64::gx(rn), imm12) : std::format("cmp {}, #{}", a64::gx(rn), imm12));
    }
    void add_reg(unsigned rd, unsigned rn, unsigned rm, unsigned lsl = 0) { addsub_reg(false, rd, rn, rm, lsl); }
    void sub_reg(unsigned rd, unsigned rn, unsigned rm, unsigned lsl = 0) { addsub_reg(true, rd, rn, rm, lsl); }
    void mov(unsigned rd, unsigned rm) {  // orr xd, xzr, xm
        b_.emit(0xAA0003E0u | (a64::R(rm) << 16) | a64::R(rd), std::format("mov {}, {}", a64::gx(rd), a64::gx(rm)));
    }
    // and xd, xn, #(2^k - 1)
    void and_lowmask(unsigned rd, unsigned rn, unsigned k) {
        a64::need(k >= 1 && k <= 63, "and mask width");
        b_.emit(0x92400000u | (uint32_t(k - 1) << 10) | (a64::R(rn) << 5) | a64::R(rd),
                std::format("and {}, {}, #0x{:x}", a64::gx(rd), a64::gx(rn), (uint64_t(1) << k) - 1));
    }
    void lsr_imm(unsigned rd, unsigned rn, unsigned sh) {  // ubfm xd, xn, #sh, #63
        a64::need(sh < 64, "lsr amount");
        b_.emit(0xD340FC00u | (uint32_t(sh) << 16) | (a64::R(rn) << 5) | a64::R(rd), std::format("lsr {}, {}, #{}", a64::gx(rd), a64::gx(rn), sh));
    }
    void ubfx(unsigned rd, unsigned rn, unsigned lsb, unsigned width) {  // ubfm xd, xn, #lsb, #lsb+width-1
        a64::need(width >= 1 && lsb + width <= 64, "ubfx field");
        b_.emit(0xD3400000u | (uint32_t(lsb) << 16) | (uint32_t(lsb + width - 1) << 10) | (a64::R(rn) << 5) | a64::R(rd),
                std::format("ubfx {}, {}, #{}, #{}", a64::gx(rd), a64::gx(rn), lsb, width));
    }
    void nop() { b_.emit(0xD503201Fu, "nop"); }
    // prfm pldl1keep / pstl1keep, [xn, #off]
    void prfm(bool store, unsigned rn, uint32_t off) {
        a64::need(off % 8 == 0 && off / 8 < 4096, "prfm offset");
        const uint32_t op = store ? 0x10u : 0x00u;
        b_.emit(0xF9800000u | ((off / 8) << 10) | (a64::R(rn) << 5) | op,
                std::format("prfm {}l1keep, [{}, #{}]", store ? "pst" : "pld", a64::gx(rn), off));
    }

    // ---- branches -----------------------------------------------------------------------
    void b(Label l) { b_.emit_fix(0x14000000u, l, Arm64CodeBuffer::Fix::Imm26, "b"); }
    void b_cond(a64::Cond c, Label l) {
        b_.emit_fix(0x54000000u | uint32_t(c), l, Arm64CodeBuffer::Fix::Imm19, std::format("b.{}", a64::cond_name(c)));
    }
    void cbz(unsigned rt, Label l) { b_.emit_fix(0xB4000000u | a64::R(rt), l, Arm64CodeBuffer::Fix::Imm19, std::format("cbz {},", a64::gx(rt))); }
    void cbnz(unsigned rt, Label l) { b_.emit_fix(0xB5000000u | a64::R(rt), l, Arm64CodeBuffer::Fix::Imm19, std::format("cbnz {},", a64::gx(rt))); }
    void ret() { b_.emit(0xD65F03C0u, "ret"); }

    // ---- loads / stores -----------------------------------------------------------------
    enum class T : uint8_t { Q, S, W, X };
    void ldr(T t, unsigned rt, unsigned rn, uint32_t off = 0) { ldst_uimm(true, t, rt, rn, off); }
    void str(T t, unsigned rt, unsigned rn, uint32_t off = 0) { ldst_uimm(false, t, rt, rn, off); }
    void ldr_post(T t, unsigned rt, unsigned rn, int32_t inc) { ldst_post(true, t, rt, rn, inc); }
    void str_post(T t, unsigned rt, unsigned rn, int32_t inc) { ldst_post(false, t, rt, rn, inc); }
    // ldr s<t>, [xn, w<m>, uxtw #2]
    void ldr_s_uxtw2(unsigned st, unsigned rn, unsigned wm) {
        b_.emit(0xBC605800u | (a64::R(wm) << 16) | (a64::R(rn) << 5) | a64::R(st),
                std::format("ldr s{}, [{}, {}, uxtw #2]", st, a64::gx(rn), a64::gw(wm)));
    }

    // ---- NEON 4S ------------------------------------------------------------------------
    void dup_lane0(unsigned vd, unsigned vn) {
        b_.emit(0x4E040400u | (a64::R(vn) << 5) | a64::R(vd), std::format("dup {}, v{}.s[0]", a64::v4(vd), vn));
    }
    void zero_q(unsigned vd) {
        b_.emit(0x6E201C00u | (a64::R(vd) << 16) | (vd << 5) | vd, std::format("eor v{0}.16b, v{0}.16b, v{0}.16b", vd));
    }
    void fadd4(unsigned d, unsigned n, unsigned m) { three(0x4E20D400u, "fadd", d, n, m); }
    void fmla4(unsigned d, unsigned n, unsigned m) { three(0x4E20CC00u, "fmla", d, n, m); }
    void fminnm4(unsigned d, unsigned n, unsigned m) { three(0x4EA0C400u, "fminnm", d, n, m); }
    void fmaxnm4(unsigned d, unsigned n, unsigned m) { three(0x4E20C400u, "fmaxnm", d, n, m); }
    // NaN-propagating FMIN / FMAX (x86 vminps / vmaxps parity for a quiet NaN data operand).
    void fmin4(unsigned d, unsigned n, unsigned m) { three(0x4EA0F400u, "fmin", d, n, m); }
    void fmax4(unsigned d, unsigned n, unsigned m) { three(0x4E20F400u, "fmax", d, n, m); }
    void faddp4(unsigned d, unsigned n, unsigned m) { three(0x6E20D400u, "faddp", d, n, m); }
    void faddp_s(unsigned sd, unsigned vn) {
        b_.emit(0x7E30D800u | (a64::R(vn) << 5) | a64::R(sd), std::format("faddp s{}, v{}.2s", sd, vn));
    }
    void ins_elem(unsigned vd, unsigned lane, unsigned vn, unsigned lane2) {
        a64::need(lane < 4 && lane2 < 4, "ins lane");
        b_.emit(0x6E000400u | (((lane << 3) | 4u) << 16) | ((lane2 << 2) << 11) | (a64::R(vn) << 5) | a64::R(vd),
                std::format("mov v{}.s[{}], v{}.s[{}]", vd, lane, vn, lane2));
    }

    // ---- scalar FP ----------------------------------------------------------------------
    void fadd_s(unsigned d, unsigned n, unsigned m) { fp2(0x2, "fadd", d, n, m); }
    void fminnm_s(unsigned d, unsigned n, unsigned m) { fp2(0x7, "fminnm", d, n, m); }
    void fmaxnm_s(unsigned d, unsigned n, unsigned m) { fp2(0x6, "fmaxnm", d, n, m); }
    void fmin_s(unsigned d, unsigned n, unsigned m) { fp2(0x5, "fmin", d, n, m); }
    void fmax_s(unsigned d, unsigned n, unsigned m) { fp2(0x4, "fmax", d, n, m); }
    // fmadd sd, sn, sm, sa :  sd = sa + sn * sm (single rounding)
    void fmadd_s(unsigned d, unsigned n, unsigned m, unsigned a) {
        b_.emit(0x1F000000u | (a64::R(m) << 16) | (a64::R(a) << 10) | (a64::R(n) << 5) | a64::R(d),
                std::format("fmadd s{}, s{}, s{}, s{}", d, n, m, a));
    }
    void fmov_s_wzr(unsigned d) { b_.emit(0x1E2703E0u | a64::R(d), std::format("fmov s{}, wzr", d)); }

private:
    void addsub_imm(bool sub, bool s, unsigned rd, unsigned rn, uint32_t imm12, bool sf) {
        a64::need(imm12 < 4096, "add/sub imm12 out of range");
        const uint32_t w = (sf ? 0x80000000u : 0u) | (sub ? 0x40000000u : 0u) | (s ? 0x20000000u : 0u) | 0x11000000u | (imm12 << 10) |
                           (a64::R(rn) << 5) | a64::R(rd);
        b_.emit(w, std::format("{}{} {}, {}, #{}", sub ? "sub" : "add", s ? "s" : "", a64::g(rd, sf), a64::g(rn, sf), imm12));
    }
    void addsub_reg(bool sub, unsigned rd, unsigned rn, unsigned rm, unsigned lsl) {
        a64::need(lsl < 64, "shift amount");
        const uint32_t w = 0x8B000000u | (sub ? 0x40000000u : 0u) | (a64::R(rm) << 16) | (uint32_t(lsl) << 10) | (a64::R(rn) << 5) | a64::R(rd);
        b_.emit(w, lsl ? std::format("{} {}, {}, {}, lsl #{}", sub ? "sub" : "add", a64::gx(rd), a64::gx(rn), a64::gx(rm), lsl)
                       : std::format("{} {}, {}, {}", sub ? "sub" : "add", a64::gx(rd), a64::gx(rn), a64::gx(rm)));
    }
    static uint32_t tbits(T t, bool load, unsigned& scale, char& rc) {
        switch (t) {
            case T::Q: scale = 4, rc = 'q'; return 0x04000000u | (load ? 0x00C00000u : 0x00800000u);
            case T::S: scale = 2, rc = 's'; return 0x84000000u | (load ? 0x00400000u : 0u);
            case T::W: scale = 2, rc = 'w'; return 0x80000000u | (load ? 0x00400000u : 0u);
            case T::X: scale = 3, rc = 'x'; return 0xC0000000u | (load ? 0x00400000u : 0u);
        }
        return 0;
    }
    void ldst_uimm(bool load, T t, unsigned rt, unsigned rn, uint32_t off) {
        unsigned scale = 0;
        char rc = 0;
        const uint32_t tb = tbits(t, load, scale, rc);
        a64::need(rn != 31, "sp base is forbidden");
        a64::need(off % (1u << scale) == 0 && (off >> scale) < 4096, "ldr/str unsigned offset out of range");
        b_.emit(0x39000000u | tb | ((off >> scale) << 10) | (a64::R(rn) << 5) | a64::R(rt),
                off ? std::format("{} {}{}, [{}, #{}]", load ? "ldr" : "str", rc, rt, a64::gx(rn), off)
                    : std::format("{} {}{}, [{}]", load ? "ldr" : "str", rc, rt, a64::gx(rn)));
    }
    void ldst_post(bool load, T t, unsigned rt, unsigned rn, int32_t inc) {
        unsigned scale = 0;
        char rc = 0;
        const uint32_t tb = tbits(t, load, scale, rc);
        a64::need(rn != 31, "sp base is forbidden");
        a64::need(inc >= -256 && inc <= 255, "post-index imm9 out of range");
        a64::need(t == T::Q || t == T::S || rt != rn, "post-index Rt == Rn is unpredictable");
        b_.emit(0x38000400u | tb | ((uint32_t(inc) & 0x1FFu) << 12) | (a64::R(rn) << 5) | a64::R(rt),
                std::format("{} {}{}, [{}], #{}", load ? "ldr" : "str", rc, rt, a64::gx(rn), inc));
    }
    void three(uint32_t base, const char* nm, unsigned d, unsigned n, unsigned m) {
        b_.emit(base | (a64::R(m) << 16) | (a64::R(n) << 5) | a64::R(d), std::format("{} {}, {}, {}", nm, a64::v4(d), a64::v4(n), a64::v4(m)));
    }
    void fp2(uint32_t opcode, const char* nm, unsigned d, unsigned n, unsigned m) {
        b_.emit(0x1E200800u | (a64::R(m) << 16) | (opcode << 12) | (a64::R(n) << 5) | a64::R(d), std::format("{} s{}, s{}, s{}", nm, d, n, m));
    }
    Arm64CodeBuffer& b_;
};

// =====================================================================================
// Compiled kernel
// =====================================================================================
enum class Arm64KernelAbi : uint8_t { AxpyF32 = 1, ClampSumF32 = 2, DotF32 = 3, SpmvCsrF32 = 4 };

inline const char* arm64_abi_name(Arm64KernelAbi a) {
    switch (a) {
        case Arm64KernelAbi::AxpyF32: return "axpy_f32(x0=N, x1=X, x2=Y, s0=alpha) -> void";
        case Arm64KernelAbi::ClampSumF32: return "clamp_sum_f32(x0=N, x1=A, s0=lo, s1=hi) -> s0";
        case Arm64KernelAbi::DotF32: return "dot_f32(x0=N, x1=A, x2=B) -> s0";
        case Arm64KernelAbi::SpmvCsrF32: return "spmv_csr_f32(x0=NRows, x1=row_ptr, x2=col_idx, x3=val, x4=X, x5=Y) -> void";
    }
    return "?";
}

struct Arm64CompiledKernel {
    std::string unit_name;
    std::string target = std::string(kArm64Target);
    std::string lowering;              // e.g. "dot.neon4s.acc8.ladder.scalar_tail"
    Arm64KernelAbi abi = Arm64KernelAbi::DotF32;
    std::vector<uint8_t> code;
    std::vector<ProvenanceEntry> provenance;
    size_t hot_loop_offset = 0;
    size_t hot_loop_bytes = 0;
    uint32_t vector_width_f32 = 4;
    uint32_t accumulators = 0;         // K (reductions) or 0 (elementwise)
    uint32_t floats_per_iter = 0;      // main-loop elements per iteration
    uint32_t higham_L = 0, higham_c = 0;  // parsed L0 bound gamma_f32(ceil_div(n, L) + c), 0 if none
    uint32_t arm64_depth_extra = 0;    // rounding depth of the lowering beyond ceil(n/L)
    std::string summary;               // human-readable lowering plan
};

namespace arm64_compile {

using a64::ZR;
using T = Arm64Asm::T;

inline std::string_view trim(std::string_view s) {
    while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
    while (!s.empty() && s.back() == ' ') s.remove_suffix(1);
    return s;
}

// Top-level comma split that respects (), <> nesting.
inline std::vector<std::string> split_top(std::string_view s) {
    std::vector<std::string> out;
    int depth = 0;
    std::string cur;
    for (char c : s) {
        if (c == '(' || c == '<') ++depth;
        if (c == ')' || c == '>') --depth;
        if (c == ',' && depth == 0) {
            out.emplace_back(trim(cur));
            cur.clear();
            continue;
        }
        cur.push_back(c);
    }
    if (!trim(cur).empty()) out.emplace_back(trim(cur));
    return out;
}

struct Param {
    std::string name, type;
};

struct Signature {
    std::vector<Param> params;
    std::string ret;
};

inline std::optional<Signature> parse_signature(const Directive& ax) {
    const std::string& h = ax.header;
    const size_t open = h.find('('), arrow = h.rfind("->");
    if (open == std::string::npos || arrow == std::string::npos) return std::nullopt;
    const size_t close = h.rfind(')', arrow);
    if (close == std::string::npos || close < open) return std::nullopt;
    Signature s;
    for (const std::string& p : split_top(std::string_view(h).substr(open + 1, close - open - 1))) {
        const size_t colon = p.find(':');
        if (colon == std::string::npos) return std::nullopt;
        s.params.push_back(Param{std::string(trim(std::string_view(p).substr(0, colon))), std::string(trim(std::string_view(p).substr(colon + 1)))});
    }
    s.ret = std::string(trim(std::string_view(h).substr(arrow + 2)));
    return s;
}

inline void collect(const std::vector<Stmt>& body, std::vector<const Stmt*>& out) {
    for (const Stmt& s : body) {
        out.push_back(&s);
        collect(s.body, out);
    }
}

struct UnitView {
    std::string name;
    Signature sig;
    std::string fp_mode;
    std::vector<std::string> ensures;
    std::vector<std::string> reqs;  // @axiom `req ...` clauses (without the "req " prefix)
    std::vector<const Stmt*> wave;  // every @wave statement (pre-order)
    std::vector<std::string> topology;
    bool aot = false;

    const Stmt* find_wave(std::string_view needle) const {
        for (const Stmt* s : wave) {
            if (s->head.find(needle) != std::string::npos) return s;
        }
        return nullptr;
    }
    std::string wave_head(std::string_view needle, std::string_view fallback) const {
        const Stmt* s = find_wave(needle);
        return s ? s->head : std::string(fallback);
    }
    std::string ensure_with(std::string_view needle) const {
        for (const std::string& e : ensures) {
            if (e.find(needle) != std::string::npos) return e;
        }
        return ensures.empty() ? std::string("ensures (none)") : ensures.front();
    }
};

inline std::expected<UnitView, std::string> view_of(const UnitIR& ir) {
    UnitView v;
    const Directive* unit = ir.find("unit");
    const Directive* ax = ir.find("axiom");
    const Directive* wave = ir.find("wave");
    if (!unit || !ax || !wave) return std::unexpected(std::string("arm64: unit lacks @unit, @axiom or @wave"));
    if (ir.count("axiom") != 1 || ir.count("wave") != 1) return std::unexpected(std::string("arm64: expected exactly one @axiom and one @wave"));
    v.name = unit->header;
    auto sig = parse_signature(*ax);
    if (!sig) return std::unexpected(std::format("arm64: cannot parse @axiom signature '{}'", ax->header));
    v.sig = std::move(*sig);
    for (const Stmt& s : ax->body) {
        if (s.head.starts_with("fp.mode(")) v.fp_mode = s.head;
        if (s.head.starts_with("ensures ")) v.ensures.push_back(s.head);
        if (s.head.starts_with("req ")) v.reqs.emplace_back(trim(std::string_view(s.head).substr(4)));
    }
    if (const Directive* topo = ir.find("topology")) {
        for (const Stmt& s : topo->body) v.topology.push_back(s.head);
    }
    collect(wave->body, v.wave);
    for (const Directive& d : ir.directives) {
        if (d.name != "silicon") continue;
        for (const Stmt& s : d.body) {
            if (s.head.find("aot_regime") != std::string::npos) v.aot = true;
        }
    }
    if (v.name.ends_with("_aot")) v.aot = true;
    return v;
}

inline std::vector<std::string> param_types(const Signature& s) {
    std::vector<std::string> t;
    for (const Param& p : s.params) t.push_back(p.type);
    return t;
}

// Parses gamma_f32(ceil_div(<n>, L) + c) from an ensures clause. Both numbers are parsed as
// uint64_t with overflow detection; L must be a power of two in [4, 1024] and c <= 1024, so no
// out-of-range divisor can wrap (e.g. 2^32 + 32 must never be read as 32).
inline bool parse_higham(std::string_view e, uint32_t& L, uint32_t& c) {
    const size_t g = e.find("gamma_f32(ceil_div(");
    if (g == std::string_view::npos) return false;
    size_t p = e.find(',', g);
    if (p == std::string_view::npos) return false;
    ++p;
    while (p < e.size() && e[p] == ' ') ++p;
    auto number = [&](size_t& q, uint64_t& out) {
        const size_t q0 = q;
        out = 0;
        while (q < e.size() && e[q] >= '0' && e[q] <= '9') {
            const uint64_t d = uint64_t(e[q++] - '0');
            if (out > (UINT64_MAX - d) / 10) return false;  // u64 overflow
            out = out * 10 + d;
        }
        return q > q0 && q - q0 <= 19;
    };
    uint64_t l = 0, cc = 0;
    size_t q = p;
    if (!number(q, l) || q >= e.size() || e[q] != ')') return false;
    ++q;
    while (q < e.size() && e[q] == ' ') ++q;
    if (q >= e.size() || e[q] != '+') return false;
    ++q;
    while (q < e.size() && e[q] == ' ') ++q;
    if (!number(q, cc)) return false;
    if (l < 4 || l > 1024 || !std::has_single_bit(l) || cc > 1024) return false;
    L = uint32_t(l);
    c = uint32_t(cc);
    return true;
}

// K accumulators (K = L/4) are admissible iff K is a power of two in [1, 8] and the lowering's
// rounding depth  log2(K) + 4  fits under the IR's additive constant c.
inline std::expected<uint32_t, std::string> accumulators_from_bound(const UnitView& v, uint32_t& L, uint32_t& c) {
    const std::string e = v.ensure_with("gamma_f32(");
    if (!parse_higham(e, L, c)) {
        return std::unexpected(std::format(
            "arm64: no admissible Higham bound gamma_f32(ceil_div(n, L) + c) (L a power of two in [4, 1024], c <= 1024) in @axiom ensures of '{}'",
            v.name));
    }
    if (L % 4 != 0 || L / 4 == 0 || L / 4 > 8 || !std::has_single_bit(L / 4)) {
        return std::unexpected(std::format("arm64: Higham lane divisor L={} needs L/4 in {{1,2,4,8}} NEON accumulators", L));
    }
    const uint32_t K = L / 4;
    const uint32_t depth = uint32_t(std::countr_zero(K)) + 4;
    if (depth > c) {
        return std::unexpected(std::format("arm64: reduction depth log2({}) + 4 = {} exceeds the @axiom bound constant c = {}", K, depth, c));
    }
    return K;
}

// ---------------------------------------------------------------------------- IR semantics
// The NEON lowerings are fixed kernel families. Before emitting one, the @axiom postcondition and
// the @wave SSA dataflow are matched EXACTLY against that family's semantics (operand roles,
// sources, masks and indices), so an IR that merely mentions the right operators is refused.
struct CallExpr {
    std::string name;
    std::vector<std::string> args;
};

// "name(args...)" (the call must span the whole string, apart from a trailing " <suffix>").
inline std::optional<CallExpr> parse_call_expr(std::string_view s, std::string_view* rest = nullptr) {
    s = trim(s);
    const size_t open = s.find('(');
    if (open == std::string_view::npos || open == 0) return std::nullopt;
    const std::string_view name = s.substr(0, open);
    if (name.find(' ') != std::string_view::npos || name.front() == '%') return std::nullopt;
    int depth = 0;
    size_t close = std::string_view::npos;
    for (size_t i = open; i < s.size(); ++i) {
        if (s[i] == '(') ++depth;
        if (s[i] == ')' && --depth == 0) {
            close = i;
            break;
        }
    }
    if (close == std::string_view::npos) return std::nullopt;
    const std::string_view tail = trim(s.substr(close + 1));
    if (rest) *rest = tail;
    else if (!tail.empty()) return std::nullopt;
    return CallExpr{std::string(name), split_top(s.substr(open + 1, close - open - 1))};
}

class WaveSsa {
public:
    explicit WaveSsa(const UnitView& v) {
        for (const Stmt* st : v.wave) {
            const std::string& h = st->head;
            const size_t eq = h.find(" = ");
            if (!h.starts_with("%") || eq == std::string::npos) continue;
            const size_t colon = h.find(':');
            const size_t end = colon != std::string::npos && colon < eq ? colon : eq;
            const std::string name(trim(std::string_view(h).substr(0, end)));
            if (defs_.count(name)) multiply_defined_.insert(name);
            defs_[name] = std::string(trim(std::string_view(h).substr(eq + 3)));
        }
    }
    // The defining call of an SSA name (single static definition only), or the inline call itself.
    std::optional<CallExpr> call(std::string_view expr) const {
        const std::string e(trim(expr));
        if (e.starts_with("%")) {
            auto it = defs_.find(e);
            if (it == defs_.end() || multiply_defined_.count(e)) return std::nullopt;
            return parse_call_expr(it->second);
        }
        return parse_call_expr(e);
    }

private:
    std::map<std::string, std::string, std::less<>> defs_;
    std::set<std::string, std::less<>> multiply_defined_;
};

inline bool is_load_name(std::string_view n) {
    return n.starts_with("load.vec<") || n.starts_with("load.masked<") || n == "load_tile4" || n == "load" || n == "masked_load";
}
inline bool is_masked_load_name(std::string_view n) { return n.starts_with("load.masked<") || n == "masked_load"; }

// expr is a load of `region` at index `idx` (and under `mask` for the masked forms).
inline bool loads_from(const WaveSsa& ssa, std::string_view expr, std::string_view region, std::string_view idx, std::string_view mask) {
    const auto c = ssa.call(expr);
    if (!c || !is_load_name(c->name) || c->args.size() < 2 || c->args[0] != region || c->args[1] != idx) return false;
    if (is_masked_load_name(c->name)) return c->args.size() == 3 && !mask.empty() && c->args[2] == mask;
    return mask.empty();
}

inline bool is_splat_of(const WaveSsa& ssa, std::string_view expr, std::string_view param) {
    const auto c = ssa.call(expr);
    return c && c->name.starts_with("splat") && c->args.size() == 1 && c->args[0] == param;
}

inline bool has_req(const UnitView& v, std::string_view clause) { return std::ranges::find(v.reqs, clause) != v.reqs.end(); }

// axpy / axpy_aot: every store to Y is store(Y, d, ffma(splat(alpha), load(X, d), load(Y, d))) (same
// load / store form, index and mask), with at least one full-vector and one masked store.
inline std::expected<void, std::string> check_axpy_semantics(const UnitView& v) {
    static constexpr std::string_view kPost = "ensures forall(i in 0..N: Y'[i] == fma(alpha, X[i], Y[i]))";
    if (std::ranges::find(v.ensures, kPost) == v.ensures.end()) {
        return std::unexpected(std::format("arm64: '{}' lacks the exact postcondition '{}'", v.name, kPost));
    }
    if (std::ranges::find(v.ensures, std::string_view("ensures writes(Y)")) == v.ensures.end()) {
        return std::unexpected(std::format("arm64: '{}' lacks 'ensures writes(Y)'", v.name));
    }
    const WaveSsa ssa(v);
    size_t full = 0, masked = 0;
    for (const Stmt* st : v.wave) {
        std::string_view rest;
        const auto c = parse_call_expr(st->head, &rest);
        if (!c) continue;
        const std::string& n = c->name;
        const bool store = n.starts_with("store.vec<") || n.starts_with("store.masked<") || n == "store_tile4" || n == "store" || n == "masked_store";
        if (!store) {
            if (n.starts_with("store")) return std::unexpected(std::format("arm64: '{}' store form '{}' is outside the axpy family", v.name, n));
            continue;
        }
        const bool is_masked = n.starts_with("store.masked<") || n == "masked_store";
        const size_t vi = is_masked ? 3 : 2;
        if (c->args.size() <= vi || c->args[0] != "Y") return std::unexpected(std::format("arm64: '{}' stores outside Y: {}", v.name, st->head));
        const std::string& idx = c->args[1];
        const std::string mask = is_masked ? c->args[2] : std::string();
        const auto f = ssa.call(c->args[vi]);
        const bool ok = f && f->name == "ffma" && f->args.size() == 3 && is_splat_of(ssa, f->args[0], "alpha") &&
                        loads_from(ssa, f->args[1], "X", idx, mask) && loads_from(ssa, f->args[2], "Y", idx, mask);
        if (!ok) {
            return std::unexpected(std::format("arm64: '{}' store is not store(Y, d, ffma(splat(alpha), load(X, d), load(Y, d))): {}", v.name, st->head));
        }
        (is_masked ? masked : full) += 1;
    }
    if (full == 0 || masked == 0) return std::unexpected(std::format("arm64: '{}' @wave lacks a full-vector and a masked-tail fma store to Y", v.name));
    return {};
}

// clamp_sum: every accumulation fadd(acc, t) adds t = fmin(splat(hi), fmax(splat(lo), load(A, ..)))
// (the masked tail through select(%m, t, zero)).
inline std::expected<void, std::string> check_clamp_semantics(const UnitView& v) {
    const WaveSsa ssa(v);
    size_t adds = 0;
    for (const Stmt* st : v.wave) {
        const size_t eq = st->head.find(" = ");
        if (!st->head.starts_with("%") || eq == std::string::npos) continue;
        const auto c = parse_call_expr(std::string_view(st->head).substr(eq + 3));
        if (!c || c->name != "fadd") continue;
        if (c->args.size() != 2) return std::unexpected(std::format("arm64: '{}' malformed fadd: {}", v.name, st->head));
        auto t = ssa.call(c->args[1]);
        std::string mask;
        if (t && t->name == "select" && t->args.size() == 3) {
            mask = t->args[0];
            t = ssa.call(t->args[1]);
        }
        const auto mx = t && t->name == "fmin" && t->args.size() == 2 && is_splat_of(ssa, t->args[0], "hi") ? ssa.call(t->args[1]) : std::nullopt;
        const bool ok = mx && mx->name == "fmax" && mx->args.size() == 2 && is_splat_of(ssa, mx->args[0], "lo") && [&] {
            const auto ld = ssa.call(mx->args[1]);
            if (!ld || !is_load_name(ld->name) || ld->args.size() < 2 || ld->args[0] != "A") return false;
            return is_masked_load_name(ld->name) ? ld->args.size() == 3 && ld->args[2] == mask : mask.empty();
        }();
        if (!ok) {
            return std::unexpected(std::format("arm64: '{}' accumulates a term that is not fmin(splat(hi), fmax(splat(lo), load(A, i))): {}", v.name, st->head));
        }
        ++adds;
    }
    if (adds < 2) return std::unexpected(std::format("arm64: '{}' @wave lacks the main and masked-tail clamp accumulations", v.name));
    return {};
}

// dot: every fma accumulates load(A, d) * load(B, d) (two distinct operands, same index and mask).
inline std::expected<void, std::string> check_dot_semantics(const UnitView& v) {
    const WaveSsa ssa(v);
    size_t fmas = 0;
    auto check = [&](const CallExpr& f, const std::string& where) -> std::expected<void, std::string> {
        if (f.args.size() != 3) return std::unexpected(std::format("arm64: '{}' malformed fma: {}", v.name, where));
        // ffma(a, b, acc) (wave SSA) / fma(acc, a, b), fma_tile4(acc, a, b) (template form)
        const bool acc_first = f.name != "ffma";
        const std::string& x = f.args[acc_first ? 1 : 0];
        const std::string& y = f.args[acc_first ? 2 : 1];
        const auto lx = ssa.call(x), ly = ssa.call(y);
        bool ok = lx && ly && is_load_name(lx->name) && lx->name == ly->name && lx->args.size() >= 2 && ly->args.size() == lx->args.size() &&
                  lx->args[1] == ly->args[1] && ((lx->args[0] == "A" && ly->args[0] == "B") || (lx->args[0] == "B" && ly->args[0] == "A"));
        if (ok && is_masked_load_name(lx->name)) ok = lx->args.size() == 3 && lx->args[2] == ly->args[2];
        if (!ok) return std::unexpected(std::format("arm64: '{}' fma does not multiply load(A, d) by load(B, d): {}", v.name, where));
        ++fmas;
        return {};
    };
    for (const Stmt* st : v.wave) {
        const size_t eq = st->head.find(" = ");
        if (!st->head.starts_with("%") || eq == std::string::npos) continue;
        const auto c = parse_call_expr(std::string_view(st->head).substr(eq + 3));
        if (!c || !(c->name == "ffma" || c->name == "fma" || c->name == "fma_tile4")) continue;
        if (auto r = check(*c, st->head); !r) return r;
    }
    if (fmas == 0) return std::unexpected(std::format("arm64: '{}' @wave has no A*B fma accumulation", v.name));
    return {};
}

// spmv: sealed CSR witnesses; every ffma is val[k] * gather(X, col_idx[k]) at one index k; every store
// is store.scalar(Y, %r, reduce.add(<ffma accumulator>)).
inline std::expected<void, std::string> check_spmv_semantics(const UnitView& v) {
    for (std::string_view r : {"row_ptr", "col_idx", "val"}) {
        if (!has_req(v, std::format("proof.sealed({})", r))) {
            return std::unexpected(std::format("arm64: '{}' lacks the witness 'req proof.sealed({})' for its unchecked CSR accesses", v.name, r));
        }
    }
    const WaveSsa ssa(v);
    auto ffma_ok = [&](std::string_view expr) {
        const auto f = ssa.call(expr);
        if (!f || f->name != "ffma" || f->args.size() != 3) return false;
        const auto vl = ssa.call(f->args[0]), g = ssa.call(f->args[1]);
        if (!vl || !g || !is_load_name(vl->name) || vl->args.size() < 2 || vl->args[0] != "val") return false;
        if (!g->name.starts_with("gather<") || g->args.size() != 3 || g->args[0] != "X") return false;
        const auto ci = ssa.call(g->args[1]);
        if (!ci || ci->name != vl->name || ci->args.size() != vl->args.size() || ci->args[0] != "col_idx" || ci->args[1] != vl->args[1]) return false;
        if (is_masked_load_name(vl->name)) return vl->args.size() == 3 && ci->args[2] == vl->args[2] && g->args[2] == vl->args[2];
        return true;
    };
    size_t fmas = 0, stores = 0;
    for (const Stmt* st : v.wave) {
        const size_t eq = st->head.find(" = ");
        if (st->head.starts_with("%") && eq != std::string::npos) {
            const auto c = parse_call_expr(std::string_view(st->head).substr(eq + 3));
            if (c && c->name == "ffma") {
                if (!ffma_ok(std::string_view(st->head).substr(eq + 3))) {
                    return std::unexpected(std::format("arm64: '{}' ffma is not val[k] * X[col_idx[k]]: {}", v.name, st->head));
                }
                ++fmas;
            }
            continue;
        }
        const auto c = parse_call_expr(st->head);
        if (!c || !c->name.starts_with("store")) continue;
        bool ok = c->name == "store.scalar" && c->args.size() == 3 && c->args[0] == "Y" && c->args[1] == "%r";
        if (ok) {
            const auto red = ssa.call(c->args[2]);
            ok = red && red->name == "reduce.add" && red->args.size() == 1 && ffma_ok(red->args[0]);
        }
        if (!ok) return std::unexpected(std::format("arm64: '{}' store is not store.scalar(Y, %r, reduce.add(<row dot>)): {}", v.name, st->head));
        ++stores;
    }
    if (fmas < 2 || stores != 1) return std::unexpected(std::format("arm64: '{}' @wave is not one row-dot store per CSR row", v.name));
    return {};
}

inline const std::string kAbiL0 = "abi.aapcs64 leaf: volatile x0..x17 / v0..v7, v16..v31 only, zero stack";

// ---------------------------------------------------------------------------- axpy
inline Arm64CompiledKernel emit_axpy(const UnitView& v, uint32_t U) {
    Arm64CodeBuffer cb;
    Arm64Asm a(cb);
    Arm64CompiledKernel k;
    const std::string l0_fma = v.ensure_with("fma(");
    const std::string l0_disj = "req region.disjoint(X, Y)";
    const std::string w_splat = v.wave_head("splat", "%va = splat(alpha)");
    const std::string w_loop = v.wave_head("wave.for", "wave.for %i");
    const std::string w_ldx = v.wave_head("load.vec<8>(X", "load X");
    const std::string w_ldy = v.wave_head("load.vec<8>(Y", "load Y");
    const std::string w_fma = v.wave_head("ffma(%va, %x, %y)", "ffma");
    const std::string w_st = v.wave_head("store.vec", "store Y");
    const std::string w_tail = v.wave_head("store.masked", "masked tail");
    const std::string w_ret = v.wave_head("wave.return", "wave.return_void");
    const unsigned rX = 1, rY = 2, rN = 0, rC = 3;
    const unsigned vA = 1;  // splat(alpha)
    const unsigned FPI = 4 * U;
    const unsigned log2fpi = unsigned(std::countr_zero(FPI));

    cb.context(w_splat, "@axiom alpha:f32 (s0) -> broadcast operand of fma(alpha, X[i], Y[i])");
    a.dup_lane0(vA, 0);
    cb.context(w_loop, std::format("proof.terminates: {} main iterations of {} floats", "N >> " + std::to_string(log2fpi), FPI));
    a.lsr_imm(rC, rN, log2fpi);
    auto L_vec = cb.new_label(), L_tail = cb.new_label(), L_ret = cb.new_label();
    auto L_main = cb.new_label(), L_vloop = cb.new_label(), L_sloop = cb.new_label();
    a.cbz(rC, L_vec);
    // Provenance of the unrolled main loop: U q-registers = FPI floats = 16*U bytes per iteration.
    const std::string bounds_x = std::format("proof.affine_bounds(%i + {} < N): X[i..i+{}) in bounds", FPI - 1, FPI);
    const std::string bounds_y = std::format("proof.affine_bounds(%i + {} < N): Y[i..i+{}) in bounds", FPI - 1, FPI);
    const std::string cursor_step = std::format("pointer strength reduction (cursor += {} B)", 16 * U);
    auto main_body = [&](bool prefetch) {
        cb.context(w_ldx, bounds_x);
        if (prefetch) {
            cb.context("tier.residency(X/Y, l2_stream) AOT regime: prfm ahead", "@topology regime N > 4096: prefetch 512 B ahead");
            a.prfm(false, rX, 512);
            a.prfm(true, rY, 512);
        }
        cb.context(w_ldx, bounds_x);
        for (unsigned u = 0; u < U; ++u) a.ldr(T::Q, 16 + u, rX, 16 * u);
        cb.context(w_ldy, bounds_y);
        for (unsigned u = 0; u < U; ++u) a.ldr(T::Q, 24 + u, rY, 16 * u);
        cb.context(w_fma, l0_fma);
        for (unsigned u = 0; u < U; ++u) a.fmla4(24 + u, 16 + u, vA);
        cb.context(w_st, "ensures writes(Y); " + l0_disj);
        for (unsigned u = 0; u < U; ++u) a.str(T::Q, 24 + u, rY, 16 * u);
        cb.context(w_loop, cursor_step);
        a.add_imm(rX, rX, 16 * U);
        a.add_imm(rY, rY, 16 * U);
        a.subs_imm(rC, rC, 1);
    };
    if (v.aot) {
        auto L_pf = cb.new_label(), L_pf_loop = cb.new_label();
        cb.context("@topology AOT regime dispatch on N", "tier.residency: L1 (N <= 4096) vs L2/DRAM streaming (N > 4096)");
        a.cmp_imm(rN, 1, true);  // cmp x0, #4096
        a.b_cond(a64::HI, L_pf);
        cb.bind(L_main);
        k.hot_loop_offset = cb.pc();
        main_body(false);
        a.b_cond(a64::NE, L_main);
        k.hot_loop_bytes = cb.pc() - k.hot_loop_offset;
        a.b(L_vec);
        cb.bind(L_pf);
        cb.bind(L_pf_loop);
        main_body(true);
        a.b_cond(a64::NE, L_pf_loop);
    } else {
        cb.bind(L_main);
        k.hot_loop_offset = cb.pc();
        main_body(false);
        a.b_cond(a64::NE, L_main);
        k.hot_loop_bytes = cb.pc() - k.hot_loop_offset;
    }
    // 4-wide cleanup loop: (N >> 2) & (U - 1) vectors (elementwise: no accumulation depth)
    cb.bind(L_vec);
    cb.context(w_tail, "proof.affine_bounds: 4-wide remainder blocks lie below align_down(N, 4)");
    if (U > 1) {
        a.ubfx(rC, rN, 2, unsigned(std::countr_zero(U)));
        a.cbz(rC, L_tail);
        cb.bind(L_vloop);
        a.ldr_post(T::Q, 16, rX, 16);
        a.ldr(T::Q, 24, rY);
        cb.context(w_fma, l0_fma);
        a.fmla4(24, 16, vA);
        cb.context(w_tail, "ensures writes(Y)");
        a.str_post(T::Q, 24, rY, 16);
        a.subs_imm(rC, rC, 1);
        a.b_cond(a64::NE, L_vloop);
    }
    // scalar tail: N & 3 elements, exactly fma(alpha, X[i], Y[i]) (zero over-read)
    cb.bind(L_tail);
    cb.context(w_tail, "proof.affine_bounds(masked(%m, %n8 + lane) < N): scalar tail, zero over-read");
    a.and_lowmask(rC, rN, 2);
    a.cbz(rC, L_ret);
    cb.bind(L_sloop);
    a.ldr_post(T::S, 16, rX, 4);
    a.ldr(T::S, 24, rY);
    cb.context(w_fma, l0_fma);
    a.fmadd_s(24, 0, 16, 24);
    cb.context(w_tail, "ensures writes(Y)");
    a.str_post(T::S, 24, rY, 4);
    a.subs_imm(rC, rC, 1);
    a.b_cond(a64::NE, L_sloop);
    cb.bind(L_ret);
    cb.context(w_ret, kAbiL0);
    a.ret();
    cb.finalize();
    k.code = std::move(cb.bytes);
    k.provenance = std::move(cb.provenance);
    k.abi = Arm64KernelAbi::AxpyF32;
    k.floats_per_iter = FPI;
    k.lowering = std::format("axpy.neon4s.u{}{}.v4_cleanup.scalar_tail", U, v.aot ? ".aot_regime_prfm" : "");
    k.summary = std::format("elementwise fma(alpha, X, Y): {}x unrolled q-register main loop ({} floats/iter){}, 4-wide cleanup loop, "
                            "<=3 scalar fmadd tail; strict_ieee (one fused rounding per element, no reassociation)",
                            U, FPI, v.aot ? ", AOT regime dispatch (N > 4096: prfm pldl1keep/pstl1keep +512 B)" : "");
    return k;
}

// ---------------------------------------------------------------------------- reductions
struct RedSpec {
    bool clamp = false;  // clamp_sum: acc += clamp(A[i]); else dot: acc = fma(A[i], B[i], acc)
    uint32_t K = 4;
};

// Tree-combines accumulator vectors v16..v16+K-1 into v16, then lanes into s16.
inline void reduce_tree(Arm64CodeBuffer& cb, Arm64Asm& a, uint32_t K, const std::string& l2, const std::string& l0) {
    cb.context(l2, l0);
    for (uint32_t step = 1; step < K; step *= 2) {
        for (uint32_t j = 0; j + step < K; j += 2 * step) a.fadd4(16 + j, 16 + j, 16 + j + step);
    }
    a.faddp4(16, 16, 16);
    a.faddp_s(16, 16);
}

inline Arm64CompiledKernel emit_reduction(const UnitView& v, const RedSpec& rs) {
    Arm64CodeBuffer cb;
    Arm64Asm a(cb);
    Arm64CompiledKernel k;
    const uint32_t K = rs.K;
    const unsigned rN = 0, rA = 1, rB = 2, rC = 3;
    const unsigned vLo = 2, vHi = 3;
    const std::string l0_bound = v.ensure_with("gamma_f32(");
    const std::string w_loop = v.wave_head("wave.", "wave loop");
    const std::string w_lda = rs.clamp ? v.wave_head("load.vec<8>(A", "load A") : v.wave_head("(A,", "load A");
    const std::string w_ldb = v.wave_head("(B,", "load B");
    const std::string w_op = rs.clamp ? v.wave_head("fadd(%acc", "fadd") : v.wave_head("fma", "ffma");
    const std::string w_max = v.wave_head("fmax(", "fmax(lo, a)");
    const std::string w_min = v.wave_head("fmin(", "fmin(hi, c0)");
    const std::string w_red = v.wave_head("reduce", v.wave_head("tree_reduce", "reduce.add"));
    const std::string w_tail = v.wave_head("masked", "masked tail");
    const std::string w_ret = v.wave_head("return", "wave.return");
    const std::string l0_clamp = "axiom.grounding clamp: c(x) == fmin(hi, fmax(lo, x)) (exact; NaN-propagating FMIN/FMAX = x86 vminps/vmaxps on a NaN datum)";
    const unsigned FPI = 4 * K;
    const unsigned log2fpi = unsigned(std::countr_zero(FPI));

    auto clamp_q = [&](unsigned q) {
        cb.context(w_max, l0_clamp);
        a.fmax4(q, vLo, q);
        cb.context(w_min, l0_clamp);
        a.fmin4(q, vHi, q);
    };
    if (rs.clamp) {
        cb.context(v.wave_head("splat<8,f32>(lo)", "%vlo = splat(lo)"), "@axiom lo:f32 (s0)");
        a.dup_lane0(vLo, 0);
        cb.context(v.wave_head("splat<8,f32>(hi)", "%vhi = splat(hi)"), "@axiom hi:f32 (s1)");
        a.dup_lane0(vHi, 1);
    }
    cb.context(v.wave_head("splat", "%zv = splat(+0.0)"), std::format("{} partial sums (K = L/4 = {}) start at +0.0", K, K));
    for (uint32_t j = 0; j < K; ++j) a.zero_q(16 + j);
    cb.context(w_loop, std::format("proof.terminates: N >> {} main iterations of {} floats", log2fpi, FPI));
    a.lsr_imm(rC, rN, log2fpi);
    auto L_clean = cb.new_label(), L_red = cb.new_label(), L_main = cb.new_label();
    a.cbz(rC, L_clean);
    cb.bind(L_main);
    k.hot_loop_offset = cb.pc();
    // A -> v0..v7 (dot) / v24..v31 (clamp), B -> v24..v31 (dot)
    for (uint32_t j = 0; j < K; ++j) {
        cb.context(w_lda, "proof.affine_bounds(%i + 4K - 1 < N): A block in bounds");
        a.ldr(T::Q, rs.clamp ? 24 + j : j, rA, 16 * j);
        if (!rs.clamp) {
            cb.context(w_ldb, "proof.affine_bounds(%i + 4K - 1 < N): B block in bounds; req region.disjoint(A, B)");
            a.ldr(T::Q, 24 + j, rB, 16 * j);
        }
    }
    for (uint32_t j = 0; j < K; ++j) {
        if (rs.clamp) {
            clamp_q(24 + j);
            cb.context(w_op, l0_bound);
            a.fadd4(16 + j, 16 + j, 24 + j);
        } else {
            cb.context(w_op, l0_bound);
            a.fmla4(16 + j, j, 24 + j);
        }
    }
    cb.context(w_loop, std::format("pointer strength reduction (cursor += {} B)", 16 * K));
    a.add_imm(rA, rA, 16 * K);
    if (!rs.clamp) a.add_imm(rB, rB, 16 * K);
    a.subs_imm(rC, rC, 1);
    a.b_cond(a64::NE, L_main);
    k.hot_loop_bytes = cb.pc() - k.hot_loop_offset;
    // Remainder ladder: (N >> 2) & (K-1) 4-wide blocks, block j into accumulator j (depth +1).
    cb.bind(L_clean);
    if (K > 1) {
        cb.context(w_tail, "remainder ladder: each accumulator receives <= 1 extra block (Higham depth +1)");
        a.ubfx(rC, rN, 2, unsigned(std::countr_zero(K)));
        a.cbz(rC, L_red);
        for (uint32_t j = 0; j + 1 < K; ++j) {
            cb.context(w_lda, "proof.affine_bounds: block below align_down(N, 4)");
            a.ldr_post(T::Q, 24, rA, 16);
            if (!rs.clamp) {
                cb.context(w_ldb, "proof.affine_bounds: block below align_down(N, 4)");
                a.ldr_post(T::Q, 25, rB, 16);
            }
            if (rs.clamp) {
                clamp_q(24);
                cb.context(w_op, l0_bound);
                a.fadd4(16 + j, 16 + j, 24);
            } else {
                cb.context(w_op, l0_bound);
                a.fmla4(16 + j, 24, 25);
            }
            if (j + 2 < K) {
                cb.context(w_tail, "remainder ladder");
                a.subs_imm(rC, rC, 1);
                a.b_cond(a64::EQ, L_red);
            }
        }
    }
    cb.bind(L_red);
    reduce_tree(cb, a, K, w_red, std::format("{}: tree depth log2({}) + 2", l0_bound, K));
    // Scalar tail: N & 3 elements into s17 (separate chain, depth <= 3), merged once.
    auto L_fin = cb.new_label(), L_s = cb.new_label();
    cb.context(w_tail, "proof.affine_bounds(masked(%m, align_down(N, W) + lane) < N): scalar tail, zero over-read");
    a.fmov_s_wzr(17);
    a.and_lowmask(rC, rN, 2);
    a.cbz(rC, L_fin);
    cb.bind(L_s);
    a.ldr_post(T::S, 24, rA, 4);
    if (rs.clamp) {
        cb.context(w_max, l0_clamp);
        a.fmax_s(24, 0, 24);
        cb.context(w_min, l0_clamp);
        a.fmin_s(24, 1, 24);
        cb.context(w_op, l0_bound);
        a.fadd_s(17, 17, 24);
    } else {
        a.ldr_post(T::S, 25, rB, 4);
        cb.context(w_op, l0_bound);
        a.fmadd_s(17, 24, 25, 17);
    }
    cb.context(w_tail, "scalar tail");
    a.subs_imm(rC, rC, 1);
    a.b_cond(a64::NE, L_s);
    cb.bind(L_fin);
    cb.context(w_red, l0_bound + " (final merge: depth +1)");
    a.fadd_s(0, 16, 17);
    cb.context(w_ret, kAbiL0 + "; result in s0");
    a.ret();
    cb.finalize();
    k.code = std::move(cb.bytes);
    k.provenance = std::move(cb.provenance);
    k.abi = rs.clamp ? Arm64KernelAbi::ClampSumF32 : Arm64KernelAbi::DotF32;
    k.accumulators = K;
    k.floats_per_iter = FPI;
    k.arm64_depth_extra = uint32_t(std::countr_zero(K)) + 4;
    k.lowering = std::format("{}.neon4s.acc{}.ladder.scalar_tail", rs.clamp ? "clamp_sum" : "dot", K);
    k.summary = std::format("{}: {} q-accumulators ({} floats/iter, K = L/4 from the @axiom Higham bound), remainder ladder "
                            "(<=1 block per accumulator), fadd tree + 2x faddp, <=3-element scalar tail chain merged once; "
                            "rounding depth ceil(N/{}) + {} <= bound",
                            rs.clamp ? "clamp_sum (NaN-propagating fmax/fmin clamp, fadd accumulate)" : "dot (fmla accumulate)", K, FPI, 4 * K,
                            k.arm64_depth_extra);
    return k;
}

// ---------------------------------------------------------------------------- spmv
inline Arm64CompiledKernel emit_spmv(const UnitView& v, uint32_t K) {
    Arm64CodeBuffer cb;
    Arm64Asm a(cb);
    Arm64CompiledKernel k;
    // x0 NRows (row counter), x1 row_ptr cursor, x2 col_idx, x3 val, x4 X, x5 Y cursor
    // x6 kb, x7 ke, x8 len, x9 &col_idx[k], x10 &val[k], x11 count, x12..x15 gathered indices
    const unsigned rRows = 0, rRp = 1, rCi = 2, rVal = 3, rX = 4, rY = 5, rKb = 6, rKe = 7, rLen = 8, rPc = 9, rPv = 10, rCnt = 11;
    const std::string l0_bound = v.ensure_with("gamma_f32(");
    const std::string w_row = v.wave_head("wave.for %r", "wave.for %r = 0 to NRows");
    const std::string w_k0 = v.wave_head("load.scalar<u32>(row_ptr, 0)", "%k0 = row_ptr[0]");
    const std::string w_ke = v.wave_head("load.scalar<u32>(row_ptr, %r + 1)", "%ke = row_ptr[r+1]");
    const std::string w_len = v.wave_head("isub(", "%len = ke - kb");
    const std::string w_kloop = v.wave_head("wave.for %k", "wave.for %k");
    const std::string w_ci = v.wave_head("load.vec<8>(col_idx", "load col_idx");
    const std::string w_g = v.wave_head("gather<8>(X, %ci", "gather X");
    const std::string w_vv = v.wave_head("load.vec<8>(val", "load val");
    const std::string w_fma = v.wave_head("ffma(%vv", "ffma");
    const std::string w_red = v.wave_head("reduce.add", "reduce.add");
    const std::string w_st = v.wave_head("store.scalar(Y", "store Y[r]");
    const std::string w_tail = v.wave_head("gather<8>(X, %ct", "masked gather tail");
    const std::string w_yield = v.wave_head("wave.yield(%ke)", "wave.yield(%ke)");
    const std::string l0_sealed = "req proof.sealed(row_ptr/col_idx/val): indices validated at seal time";
    auto L_ret = cb.new_label(), L_row = cb.new_label(), L_clean = cb.new_label(), L_red = cb.new_label(), L_k = cb.new_label();
    auto L_t = cb.new_label(), L_store = cb.new_label();

    cb.context(w_row, "oracle: spec(0, ...) == Y (no row, no store)");
    a.cbz(rRows, L_ret);
    cb.context(w_k0, l0_sealed);
    a.ldr_post(T::W, rKb, rRp, 4);
    cb.bind(L_row);
    cb.context(w_ke, "proof.affine_bounds(%r + 1 < NRows + 1)");
    a.ldr_post(T::W, rKe, rRp, 4);
    cb.context(w_len, l0_sealed + " (row_ptr monotone)");
    a.sub_reg(rLen, rKe, rKb);
    cb.context(w_kloop, "cursor = &col_idx[kb], &val[kb]");
    a.add_reg(rPc, rCi, rKb, 2);
    a.add_reg(rPv, rVal, rKb, 2);
    cb.context(v.wave_head("iter(%acc = %zv)", "%acc = %zv"), std::format("{} partial sums (K = L/4 = {})", K, K));
    for (uint32_t j = 0; j < K; ++j) a.zero_q(16 + j);
    cb.context(w_kloop, std::format("proof.terminates(steps = row_len(r) / {})", 4 * K));
    a.lsr_imm(rCnt, rLen, unsigned(std::countr_zero(4 * K)));
    a.cbz(rCnt, L_clean);
    auto gather_block = [&](unsigned acc, unsigned off, bool post) {
        // 4 column indices -> 4 scalar gathers -> one q vector, then val block, fmla.
        cb.context(w_ci, "proof.affine_bounds(%k + 3 < NNZ)");
        if (post) {
            for (unsigned l = 0; l < 4; ++l) a.ldr(T::W, 12 + l, rPc, 4 * l);
        } else {
            for (unsigned l = 0; l < 4; ++l) a.ldr(T::W, 12 + l, rPc, off + 4 * l);
        }
        cb.context(post ? w_tail : w_g, "col_idx: index<X> (sealed): X[col] in bounds");
        for (unsigned l = 0; l < 4; ++l) a.ldr_s_uxtw2(24 + l, rX, 12 + l);
        for (unsigned l = 1; l < 4; ++l) a.ins_elem(24, l, 24 + l, 0);
        cb.context(w_vv, "proof.affine_bounds(%k + 3 < NNZ)");
        if (post) {
            a.ldr_post(T::Q, 28, rPv, 16);
            cb.context(w_ci, "cursor += 16 B");
            a.add_imm(rPc, rPc, 16);
        } else {
            a.ldr(T::Q, 28, rPv, off);
        }
        cb.context(w_fma, l0_bound);
        a.fmla4(acc, 28, 24);
    };
    cb.bind(L_k);
    k.hot_loop_offset = cb.pc();
    for (uint32_t j = 0; j < K; ++j) gather_block(16 + j, 16 * j, false);
    cb.context(w_kloop, std::format("pointer strength reduction (cursor += {} B)", 16 * K));
    a.add_imm(rPc, rPc, 16 * K);
    a.add_imm(rPv, rPv, 16 * K);
    a.subs_imm(rCnt, rCnt, 1);
    a.b_cond(a64::NE, L_k);
    k.hot_loop_bytes = cb.pc() - k.hot_loop_offset;
    cb.bind(L_clean);
    if (K > 1) {
        cb.context(w_tail, "remainder ladder: each accumulator receives <= 1 extra block (Higham depth +1)");
        a.ubfx(rCnt, rLen, 2, unsigned(std::countr_zero(K)));
        a.cbz(rCnt, L_red);
        for (uint32_t j = 0; j + 1 < K; ++j) {
            gather_block(16 + j, 0, true);
            if (j + 2 < K) {
                cb.context(w_tail, "remainder ladder");
                a.subs_imm(rCnt, rCnt, 1);
                a.b_cond(a64::EQ, L_red);
            }
        }
    }
    cb.bind(L_red);
    reduce_tree(cb, a, K, w_red, std::format("{}: tree depth log2({}) + 2", l0_bound, K));
    cb.context(w_tail, "proof.affine_bounds(masked(%m, %k8 + lane) < NNZ): scalar tail, zero over-read");
    a.fmov_s_wzr(17);
    a.and_lowmask(rCnt, rLen, 2);
    a.cbz(rCnt, L_store);
    cb.bind(L_t);
    a.ldr_post(T::W, 12, rPc, 4);
    a.ldr_s_uxtw2(24, rX, 12);
    a.ldr_post(T::S, 28, rPv, 4);
    cb.context(w_fma, l0_bound);
    a.fmadd_s(17, 28, 24, 17);
    cb.context(w_tail, "scalar tail");
    a.subs_imm(rCnt, rCnt, 1);
    a.b_cond(a64::NE, L_t);
    cb.bind(L_store);
    cb.context(w_red, l0_bound + " (final merge: depth +1)");
    a.fadd_s(16, 16, 17);
    cb.context(w_st, "ensures writes(Y); req region.disjoint(X, Y)");
    a.str_post(T::S, 16, rY, 4);
    cb.context(w_yield, "kb' = ke (CSR row chaining)");
    a.mov(rKb, rKe);
    cb.context(w_row, "proof.terminates(steps = NRows)");
    a.subs_imm(rRows, rRows, 1);
    a.b_cond(a64::NE, L_row);
    cb.bind(L_ret);
    cb.context(v.wave_head("wave.return_void", "wave.return_void"), kAbiL0);
    a.ret();
    cb.finalize();
    k.code = std::move(cb.bytes);
    k.provenance = std::move(cb.provenance);
    k.abi = Arm64KernelAbi::SpmvCsrF32;
    k.accumulators = K;
    k.floats_per_iter = 4 * K;
    k.arm64_depth_extra = uint32_t(std::countr_zero(K)) + 4;
    k.lowering = std::format("spmv_csr.neon4s.acc{}.scalar_gather.ladder.scalar_tail", K);
    k.summary = std::format("CSR SpMV: per row, {} q-accumulators over 4-wide blocks ({} nnz/iter) of scalar-gathered X[col_idx[k]] "
                            "(ldr s, [X, w, uxtw #2] + ins), fmla with val; remainder ladder, <=3-element scalar fmadd tail; "
                            "rounding depth ceil(row_len/{}) + {} <= bound",
                            K, 4 * K, 4 * K, k.arm64_depth_extra);
    return k;
}

}  // namespace arm64_compile

// =====================================================================================
// compile_unit_arm64
// =====================================================================================
inline std::expected<Arm64CompiledKernel, std::string> compile_unit_arm64(const UnitIR& ir) {
    using namespace arm64_compile;
    auto vw = view_of(ir);
    if (!vw) return std::unexpected(vw.error());
    const UnitView& v = *vw;
    const std::vector<std::string> pt = param_types(v.sig);
    auto has = [&](std::string_view needle) { return v.find_wave(needle) != nullptr; };
    const bool reassoc = v.fp_mode.find("bounded_reassoc") != std::string::npos;
    const bool ftz_off = v.fp_mode.find("ftz_daz=off") != std::string::npos;
    if (!ftz_off) return std::unexpected(std::format("arm64: '{}' requires fp.mode(..., ftz_daz=off) (FPCR.FZ = 0)", v.name));
    try {
        Arm64CompiledKernel k;
        if (pt == std::vector<std::string>{"u64", "region<f32,N>", "region_mut<f32,N>", "f32"} && v.sig.ret == "void") {
            // axpy family: Y' = fma(alpha, X, Y) elementwise
            // store forms: store.vec / store.masked (@wave SSA) or store_tile4 / store / masked_store (AOT units)
            if (!has("ffma(") || !(has("store.") || has("store_tile4(") || has("store(")) || !has("splat")) {
                return std::unexpected(std::format("arm64: '{}' has an axpy signature but its @wave is not splat/ffma/store", v.name));
            }
            if (auto sem = check_axpy_semantics(v); !sem) return std::unexpected(sem.error());
            uint32_t U = 4;
            if (const Stmt* loop = v.find_wave("unroll(")) {
                const size_t p = loop->head.find("unroll(") + 7;
                U = 0;
                for (size_t q = p; q < loop->head.size() && loop->head[q] >= '0' && loop->head[q] <= '9'; ++q) U = U * 10 + uint32_t(loop->head[q] - '0');
            }
            if (U == 0 || U > 8 || !std::has_single_bit(U)) return std::unexpected(std::format("arm64: unroll({}) must be 1, 2, 4 or 8", U));
            k = emit_axpy(v, U);
        } else if (pt == std::vector<std::string>{"u64", "region<f32,N>", "f32", "f32"} && v.sig.ret == "f32") {
            // clamp_sum: sum fmin(hi, fmax(lo, A[i])); operand order verified against @wave
            const Stmt* slo = v.find_wave("splat<8,f32>(lo)");
            const Stmt* shi = v.find_wave("splat<8,f32>(hi)");
            if (!slo || !shi || !has("fmax(") || !has("fmin(") || !has("fadd(") || !has("reduce.add(")) {
                return std::unexpected(std::format("arm64: '{}' @wave is not the splat(lo/hi) / fmax / fmin / fadd / reduce.add clamp-sum graph", v.name));
            }
            auto ssa = [](const Stmt* s) { return s->head.substr(0, s->head.find(':')); };
            if (!has("fmax(" + ssa(slo) + ",") || !has("fmin(" + ssa(shi) + ",")) {
                return std::unexpected(std::format("arm64: '{}' clamp must be fmin({}, fmax({}, a))", v.name, ssa(shi), ssa(slo)));
            }
            if (auto sem = check_clamp_semantics(v); !sem) return std::unexpected(sem.error());
            if (!reassoc) return std::unexpected(std::format("arm64: '{}' reduction needs fp.mode(bounded_reassoc, ...)", v.name));
            uint32_t L = 0, c = 0;
            auto K = accumulators_from_bound(v, L, c);
            if (!K) return std::unexpected(K.error());
            k = emit_reduction(v, RedSpec{true, *K});
            k.higham_L = L;
            k.higham_c = c;
        } else if (pt == std::vector<std::string>{"u64", "region<f32,N>", "region<f32,N>"} && v.sig.ret == "f32") {
            // dot family: sum A[i] * B[i]
            if (!(has("ffma(") || has("fma(") || has("fma_tile4(")) || !(has("reduce.add(") || has("tree_reduce("))) {
                return std::unexpected(std::format("arm64: '{}' @wave is not an fma-accumulate / reduce graph", v.name));
            }
            if (v.ensure_with("real(A[i]) * real(B[i])").find("real(A[i]) * real(B[i])") == std::string::npos) {
                return std::unexpected(std::format("arm64: '{}' ensures is not the dot-product Higham contract", v.name));
            }
            if (auto sem = check_dot_semantics(v); !sem) return std::unexpected(sem.error());
            if (!reassoc) return std::unexpected(std::format("arm64: '{}' reduction needs fp.mode(bounded_reassoc, ...)", v.name));
            uint32_t L = 0, c = 0;
            auto K = accumulators_from_bound(v, L, c);
            if (!K) return std::unexpected(K.error());
            k = emit_reduction(v, RedSpec{false, *K});
            k.higham_L = L;
            k.higham_c = c;
        } else if (pt.size() == 6 && pt[0] == "u64" && pt[1].starts_with("region<csr_ptr<") && pt[2].starts_with("region<index<") &&
                   pt[3].starts_with("region<f32,") && pt[4].starts_with("region<f32,") && pt[5].starts_with("region_mut<f32,") && v.sig.ret == "void") {
            if (!has("gather<") || !has("ffma(") || !has("store.scalar(") || !has("reduce.add(")) {
                return std::unexpected(std::format("arm64: '{}' @wave is not the CSR gather / ffma / reduce / store graph", v.name));
            }
            if (auto sem = check_spmv_semantics(v); !sem) return std::unexpected(sem.error());
            if (!reassoc) return std::unexpected(std::format("arm64: '{}' reduction needs fp.mode(bounded_reassoc, ...)", v.name));
            uint32_t L = 0, c = 0;
            auto K = accumulators_from_bound(v, L, c);
            if (!K) return std::unexpected(K.error());
            k = emit_spmv(v, *K);
            k.higham_L = L;
            k.higham_c = c;
        } else if (has("fma_tile6x16(")) {
            return std::unexpected(std::format(
                "arm64: no zero-spill {} lowering for '{}': a 6x16 f32 register tile at W=4 needs 24 q accumulators + 4 B + >=1 A "
                "operand registers = 29 > 24 AAPCS64 volatile SIMD registers (v0..v7, v16..v31); v8..v15 are callee-saved and the "
                "ARM64 TCB forbids sp, so the unit is refused rather than spilled",
                kArm64Target, v.name));
        } else {
            std::string sig;
            for (const std::string& t : pt) sig += (sig.empty() ? "" : ", ") + t;
            return std::unexpected(std::format("arm64: no {} lowering for '{}' (signature ({}) -> {})", kArm64Target, v.name, sig, v.sig.ret));
        }
        k.unit_name = v.name;
        return k;
    } catch (const std::exception& e) {
        return std::unexpected(std::format("arm64 encoder invariant violated: {}", e.what()));
    }
}

// =====================================================================================
// validate_arm64_unit: compile -> TCB -> emulator across edge sizes
// =====================================================================================
struct Arm64ValidationCase {
    uint64_t n = 0;          // N (or NRows for spmv)
    uint64_t nnz = 0;        // spmv only
    bool ok = false;
    double max_err = 0.0;    // max |result - exact|
    double max_ratio = 0.0;  // max |err| / Higham bound (exact units: 0 when bit-identical)
    uint64_t steps = 0;
    std::string detail;
};

struct Arm64ValidationReport {
    std::string unit;
    std::string lowering;
    size_t code_bytes = 0;
    size_t inst_count = 0;
    bool tcb_verified = false;
    std::vector<Diagnostic> tcb_diagnostics;
    std::string cert_digest_hex;
    bool callee_saved_ok = false;
    std::vector<Arm64ValidationCase> cases;
    bool all_ok = false;

    size_t passed() const {
        return size_t(std::count_if(cases.begin(), cases.end(), [](const Arm64ValidationCase& c) { return c.ok; }));
    }
};

inline constexpr uint64_t kArm64EdgeSizes[] = {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 33, 65};

namespace arm64_validate {

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return uint32_t(s >> 33);
    }
    float unit() { return float(next() % 20001u) / 10000.0f - 1.0f; }  // [-1, 1] on a 1e-4 grid
};

inline double gamma_f32(double k) {
    const double u = std::ldexp(1.0, -24);
    return k * u / (1.0 - k * u);
}

inline std::vector<uint8_t> bytes_of(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 4);
    if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}
inline std::vector<uint8_t> bytes_of(const std::vector<uint32_t>& v) {
    std::vector<uint8_t> b(v.size() * 4);
    if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}
inline std::vector<float> floats_of(const std::vector<uint8_t>& b) {
    std::vector<float> v(b.size() / 4);
    if (!v.empty()) std::memcpy(v.data(), b.data(), b.size());
    return v;
}

// Exact-sized regions at well separated bases (any 1-byte over-read / over-write faults).
inline uint64_t region_base(unsigned i) { return 0x0000100000000000ull + uint64_t(i) * 0x0000000100000000ull; }

// AArch64 FMAX / FMIN (NaN-propagating), the clamp operators of the NEON clamp_sum lowering.
inline float fmax_a64(float a, float b) {
    return std::bit_cast<float>(arm64_detail::fp_minmax(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b), true));
}
inline float fmin_a64(float a, float b) {
    return std::bit_cast<float>(arm64_detail::fp_minmax(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b), false));
}

}  // namespace arm64_validate

inline std::expected<Arm64ValidationReport, std::string> validate_arm64_unit(const UnitIR& ir) {
    using namespace arm64_validate;
    auto k = compile_unit_arm64(ir);
    if (!k) return std::unexpected(k.error());
    Arm64ValidationReport rep;
    rep.unit = k->unit_name;
    rep.lowering = k->lowering;
    rep.code_bytes = k->code.size();
    const Arm64Certificate cert = verify_arm64_machine_code(k->code, merkle_root(ir));
    rep.inst_count = cert.inst_count;
    rep.tcb_verified = cert.verified;
    rep.tcb_diagnostics = cert.diagnostics;
    rep.cert_digest_hex = to_hex(cert.cert_digest);
    rep.callee_saved_ok = true;
    if (!cert.verified) return rep;

    auto run = [&](Arm64EmuState& st, std::vector<Arm64MemRegion>& mem, Arm64ValidationCase& c) -> bool {
        auto r = emulate_arm64(k->code, cert, st, mem);
        if (!r) {
            c.detail = std::format("{} at {}: {}", r.error().code, r.error().where, r.error().message);
            if (r.error().code == "emu.callee_saved_clobbered") rep.callee_saved_ok = false;
            return false;
        }
        c.steps = *r;
        return true;
    };
    const double L = double(k->higham_L), cc = double(k->higham_c);

    if (k->abi == Arm64KernelAbi::SpmvCsrF32) {
        for (uint64_t rows : kArm64EdgeSizes) {
            Arm64ValidationCase c;
            c.n = rows;
            Lcg g(rows * 7 + 3);
            const uint32_t ncols = 50;
            std::vector<uint32_t> rp(size_t(rows) + 1, 0), ci;
            std::vector<float> val, X(ncols), Y(size_t(rows), 0.0f);
            for (uint64_t r = 0; r < rows; ++r) {
                const uint32_t len = uint32_t((r * 7 + 3) % 37);  // 0..36 nnz per row: every remainder class
                for (uint32_t t = 0; t < len; ++t) {
                    ci.push_back(g.next() % ncols);
                    val.push_back(g.unit());
                }
                rp[size_t(r) + 1] = uint32_t(ci.size());
            }
            for (float& x : X) x = g.unit();
            for (float& y : Y) y = 123.0f;  // poison: every row must be overwritten
            c.nnz = ci.size();
            std::vector<Arm64MemRegion> mem = {{"row_ptr", region_base(0), bytes_of(rp), false},
                                               {"col_idx", region_base(1), bytes_of(ci), false},
                                               {"val", region_base(2), bytes_of(val), false},
                                               {"X", region_base(3), bytes_of(X), false},
                                               {"Y", region_base(4), bytes_of(Y), true}};
            Arm64EmuState st;
            st.x[0] = rows;
            for (unsigned i = 0; i < 5; ++i) st.x[1 + i] = region_base(i);
            if (run(st, mem, c)) {
                const std::vector<float> out = floats_of(mem[4].data);
                c.ok = true;
                for (uint64_t r = 0; r < rows; ++r) {
                    double exact = 0.0, absum = 0.0;
                    const uint32_t len = rp[size_t(r) + 1] - rp[size_t(r)];
                    for (uint32_t t = rp[size_t(r)]; t < rp[size_t(r) + 1]; ++t) {
                        const double p = double(val[t]) * double(X[ci[t]]);
                        exact += p;
                        absum += std::fabs(p);
                    }
                    const double err = std::fabs(double(out[size_t(r)]) - exact);
                    const double bound = gamma_f32(std::ceil(double(len) / L) + cc) * absum;
                    c.max_err = std::max(c.max_err, err);
                    if (bound > 0) c.max_ratio = std::max(c.max_ratio, err / bound);
                    if (err > bound) {
                        c.ok = false;
                        c.detail = std::format("row {}: |err| {:.3e} > Higham bound {:.3e}", r, err, bound);
                    }
                }
            }
            rep.cases.push_back(std::move(c));
        }
    } else {
        std::vector<uint64_t> sizes(std::begin(kArm64EdgeSizes), std::end(kArm64EdgeSizes));
        if (k->lowering.find("aot_regime") != std::string::npos) {
            sizes.push_back(4096);
            sizes.push_back(4100);  // crosses the AOT regime threshold (prfm loop)
        }
        for (uint64_t N : sizes) {
            Arm64ValidationCase c;
            c.n = N;
            Lcg g(N * 31 + 17);
            std::vector<float> A(static_cast<size_t>(N)), B(static_cast<size_t>(N));
            for (float& x : A) x = g.unit();
            for (float& x : B) x = g.unit();
            Arm64EmuState st;
            st.x[0] = N;
            st.x[1] = region_base(0);
            st.x[2] = region_base(1);
            if (k->abi == Arm64KernelAbi::AxpyF32) {
                const float alpha = 0.7314f;
                std::vector<Arm64MemRegion> mem = {{"X", region_base(0), bytes_of(A), false}, {"Y", region_base(1), bytes_of(B), true}};
                st.v[0] = {std::bit_cast<uint32_t>(alpha), 0u, 0u, 0u};
                if (run(st, mem, c)) {
                    const std::vector<float> out = floats_of(mem[1].data);
                    c.ok = true;
                    for (size_t i = 0; i < size_t(N); ++i) {
                        const float want = std::fma(alpha, A[i], B[i]);
                        if (std::bit_cast<uint32_t>(out[i]) != std::bit_cast<uint32_t>(want)) {
                            c.ok = false;
                            c.max_err = std::max(c.max_err, std::fabs(double(out[i]) - double(want)));
                            c.detail = std::format("Y[{}] = {} != fma(alpha, X, Y) = {} (strict_ieee requires bit equality)", i, out[i], want);
                        }
                    }
                }
            } else {
                const bool clamp = k->abi == Arm64KernelAbi::ClampSumF32;
                const float lo = -0.75f, hi = 0.875f;
                std::vector<Arm64MemRegion> mem = {{"A", region_base(0), bytes_of(A), false}};
                if (!clamp) mem.push_back({"B", region_base(1), bytes_of(B), false});
                if (clamp) {
                    st.v[0] = {std::bit_cast<uint32_t>(lo), 0u, 0u, 0u};
                    st.v[1] = {std::bit_cast<uint32_t>(hi), 0u, 0u, 0u};
                }
                if (run(st, mem, c)) {
                    const float res = std::bit_cast<float>(st.v[0][0]);
                    double exact = 0.0, absum = 0.0;
                    for (size_t i = 0; i < size_t(N); ++i) {
                        const double t = clamp ? double(fmin_a64(hi, fmax_a64(lo, A[i]))) : double(A[i]) * double(B[i]);
                        exact += t;
                        absum += std::fabs(t);
                    }
                    const double err = std::fabs(double(res) - exact);
                    const double bound = gamma_f32(std::ceil(double(N) / L) + cc) * absum;
                    c.max_err = err;
                    c.max_ratio = bound > 0 ? err / bound : 0.0;
                    c.ok = err <= bound && (N != 0 || std::bit_cast<uint32_t>(res) == 0u);  // oracle: spec(0) == +0.0
                    if (!c.ok) c.detail = std::format("result {} vs exact {:.9g}: |err| {:.3e} > bound {:.3e}", res, exact, err, bound);
                }
            }
            rep.cases.push_back(std::move(c));
        }
    }
    rep.all_ok = rep.tcb_verified && rep.callee_saved_ok && !rep.cases.empty() &&
                 std::all_of(rep.cases.begin(), rep.cases.end(), [](const Arm64ValidationCase& c) { return c.ok; });
    return rep;
}

// =====================================================================================
// Phase 2.5 -- full-whitelist assembler for the generic @wave -> AArch64 compiler
// =====================================================================================
// Every method emits exactly one whitelisted word whose provenance text is the TCB's own
// disassembly of it (jot_arm64_wave_compiler.hpp re-checks 100% encoder / TCB agreement).
// The legacy Arm64Asm above stays byte-identical for the six Phase 2.0 template kernels.
namespace a64 {

// AArch64 logical-immediate (N:immr:imms) encoding of `imm`, or nullopt when not encodable.
inline std::optional<uint32_t> encode_bitmask(uint64_t imm, bool sf) {
    if (!sf) {
        if (imm > 0xFFFFFFFFull) return std::nullopt;
        imm |= imm << 32;
    }
    if (imm == 0 || imm == ~uint64_t(0)) return std::nullopt;
    unsigned size = 64;
    while (size > 2) {
        const unsigned half = size / 2;
        const uint64_t mask = (uint64_t(1) << half) - 1;
        if ((imm & mask) != ((imm >> half) & mask)) break;
        size = half;
    }
    const uint64_t emask = size == 64 ? ~uint64_t(0) : ((uint64_t(1) << size) - 1);
    const uint64_t elem = imm & emask;
    const unsigned c = unsigned(std::popcount(elem));
    if (c == 0 || c == size) return std::nullopt;
    const uint64_t run = (c == 64) ? ~uint64_t(0) : ((uint64_t(1) << c) - 1);
    for (unsigned r = 0; r < size; ++r) {
        const uint64_t rot = r == 0 ? run : (((run >> r) | (run << (size - r))) & emask);
        if (rot != elem) continue;
        const unsigned N = size == 64 ? 1u : 0u;
        const unsigned prefix = size == 64 ? 0u : ((0x3Fu << (std::countr_zero(size) + 1)) & 0x3Fu);
        const unsigned imms = prefix | (c - 1);
        if (!sf && N) return std::nullopt;
        return (N << 12) | (r << 6) | imms;
    }
    return std::nullopt;
}

inline const char* cname(unsigned c) {
    static const char* k[16] = {"eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al", "nv"};
    return k[c & 15u];
}

}  // namespace a64

class Arm64GenAsm {
public:
    using Label = Arm64CodeBuffer::Label;
    enum class M : uint8_t { B, H, W, X, S, D, Q };  // memory access type
    explicit Arm64GenAsm(Arm64CodeBuffer& b) : b_(b) {}

    Arm64CodeBuffer& buf() { return b_; }
    void emit(uint32_t w, std::string desc) { b_.emit(w, std::move(desc)); }

    // ---- moves / immediates ---------------------------------------------------------------
    void movz(unsigned rd, uint32_t imm16, unsigned hw) { movw(0xD2800000u, "movz", rd, imm16, hw); }
    void movn(unsigned rd, uint32_t imm16, unsigned hw) { movw(0x92800000u, "movn", rd, imm16, hw); }
    void movk(unsigned rd, uint32_t imm16, unsigned hw) { movw(0xF2800000u, "movk", rd, imm16, hw); }
    // Shortest movz / movn + movk sequence for a 64-bit constant.
    void mov_imm(unsigned rd, uint64_t v) {
        int zeros = 0, ones = 0;
        for (unsigned h = 0; h < 4; ++h) {
            const uint32_t c = uint32_t(v >> (16 * h)) & 0xFFFFu;
            zeros += c == 0 ? 1 : 0;
            ones += c == 0xFFFFu ? 1 : 0;
        }
        const bool inv = ones > zeros;
        const uint32_t skip = inv ? 0xFFFFu : 0u;
        bool first = true;
        for (unsigned h = 0; h < 4; ++h) {
            const uint32_t c = uint32_t(v >> (16 * h)) & 0xFFFFu;
            if (c == skip) continue;
            if (first) {
                if (inv) movn(rd, (~c) & 0xFFFFu, h);
                else movz(rd, c, h);
                first = false;
            } else {
                movk(rd, c, h);
            }
        }
        if (first) {  // 0 or all-ones
            if (inv) movn(rd, 0, 0);
            else movz(rd, 0, 0);
        }
    }
    void mov(unsigned rd, unsigned rm) { log_reg(0xAA000000u, "orr", rd, a64::ZR, rm, true); }   // orr xd, xzr, xm
    void mov_w(unsigned rd, unsigned rm) { log_reg(0x2A000000u, "orr", rd, a64::ZR, rm, false); }  // zero-extends 32 -> 64
    // adr xd, label (a multiple of 4 away: immlo = 0, immhi is the word displacement)
    void adr(unsigned rd, Label l) { b_.emit_fix(0x10000000u | a64::R(rd), l, Arm64CodeBuffer::Fix::Imm19, std::format("adr {},", a64::gx(rd))); }

    // ---- add / sub ------------------------------------------------------------------------
    void add_imm(unsigned rd, unsigned rn, uint32_t imm12) { addsub_imm(false, false, rd, rn, imm12); }
    void sub_imm(unsigned rd, unsigned rn, uint32_t imm12) { addsub_imm(true, false, rd, rn, imm12); }
    void subs_imm(unsigned rd, unsigned rn, uint32_t imm12) { addsub_imm(true, true, rd, rn, imm12); }
    void adds_imm(unsigned rd, unsigned rn, uint32_t imm12) { addsub_imm(false, true, rd, rn, imm12); }
    void cmp_imm(unsigned rn, uint32_t imm12) { addsub_imm(true, true, a64::ZR, rn, imm12); }
    void cmn_imm(unsigned rn, uint32_t imm12) { addsub_imm(false, true, a64::ZR, rn, imm12); }
    void sub_sp(uint32_t imm12) { addsub_imm(true, false, 31, 31, imm12, true); }
    void add_sp(uint32_t imm12) { addsub_imm(false, false, 31, 31, imm12, true); }
    // shift: 0 lsl, 1 lsr, 2 asr
    void add(unsigned rd, unsigned rn, unsigned rm, unsigned shift = 0, unsigned amt = 0) { addsub_reg(false, false, rd, rn, rm, shift, amt); }
    void sub(unsigned rd, unsigned rn, unsigned rm, unsigned shift = 0, unsigned amt = 0) { addsub_reg(true, false, rd, rn, rm, shift, amt); }
    void subs(unsigned rd, unsigned rn, unsigned rm) { addsub_reg(true, true, rd, rn, rm, 0, 0); }
    void adds(unsigned rd, unsigned rn, unsigned rm) { addsub_reg(false, true, rd, rn, rm, 0, 0); }
    void cmp(unsigned rn, unsigned rm, unsigned shift = 0, unsigned amt = 0) { addsub_reg(true, true, a64::ZR, rn, rm, shift, amt); }
    void neg(unsigned rd, unsigned rm) { addsub_reg(true, false, rd, a64::ZR, rm, 0, 0); }

    // ---- logical --------------------------------------------------------------------------
    void and_(unsigned rd, unsigned rn, unsigned rm) { log_reg(0x8A000000u, "and", rd, rn, rm, true); }
    void orr(unsigned rd, unsigned rn, unsigned rm) { log_reg(0xAA000000u, "orr", rd, rn, rm, true); }
    void eor(unsigned rd, unsigned rn, unsigned rm) { log_reg(0xCA000000u, "eor", rd, rn, rm, true); }
    void mvn(unsigned rd, unsigned rm) {  // orn xd, xzr, xm
        b_.emit(0xAA200000u | (a64::R(rm) << 16) | (31u << 5) | a64::R(rd), std::format("mvn {}, {}", a64::gx(rd), a64::gx(rm)));
    }
    // and / orr / eor xd, xn, #imm (logical immediate); false when `imm` is not encodable
    bool and_imm(unsigned rd, unsigned rn, uint64_t imm) { return log_imm(0x92000000u, "and", rd, rn, imm); }
    bool orr_imm(unsigned rd, unsigned rn, uint64_t imm) { return log_imm(0xB2000000u, "orr", rd, rn, imm); }
    bool eor_imm(unsigned rd, unsigned rn, uint64_t imm) { return log_imm(0xD2000000u, "eor", rd, rn, imm); }

    // ---- bitfield -------------------------------------------------------------------------
    void lsl_imm(unsigned rd, unsigned rn, unsigned k) {
        a64::need(k >= 1 && k <= 63, "lsl amount");
        b_.emit(0xD3400000u | (((64u - k) & 63u) << 16) | ((63u - k) << 10) | (a64::R(rn) << 5) | a64::R(rd),
                std::format("lsl {}, {}, #{}", a64::gx(rd), a64::gx(rn), k));
    }
    void lsr_imm(unsigned rd, unsigned rn, unsigned k) {
        a64::need(k <= 63, "lsr amount");
        b_.emit(0xD340FC00u | (k << 16) | (a64::R(rn) << 5) | a64::R(rd), std::format("lsr {}, {}, #{}", a64::gx(rd), a64::gx(rn), k));
    }
    void asr_imm(unsigned rd, unsigned rn, unsigned k) {
        a64::need(k <= 63, "asr amount");
        b_.emit(0x9340FC00u | (k << 16) | (a64::R(rn) << 5) | a64::R(rd), std::format("asr {}, {}, #{}", a64::gx(rd), a64::gx(rn), k));
    }
    void uxtb(unsigned rd, unsigned rn) { b_.emit(0x53001C00u | (a64::R(rn) << 5) | a64::R(rd), std::format("uxtb {}, {}", a64::gw(rd), a64::gw(rn))); }
    void uxth(unsigned rd, unsigned rn) { b_.emit(0x53003C00u | (a64::R(rn) << 5) | a64::R(rd), std::format("uxth {}, {}", a64::gw(rd), a64::gw(rn))); }
    void sxtb(unsigned rd, unsigned rn) { b_.emit(0x93401C00u | (a64::R(rn) << 5) | a64::R(rd), std::format("sxtb {}, {}", a64::gx(rd), a64::gw(rn))); }
    void sxth(unsigned rd, unsigned rn) { b_.emit(0x93403C00u | (a64::R(rn) << 5) | a64::R(rd), std::format("sxth {}, {}", a64::gx(rd), a64::gw(rn))); }
    void sxtw(unsigned rd, unsigned rn) { b_.emit(0x93407C00u | (a64::R(rn) << 5) | a64::R(rd), std::format("sxtw {}, {}", a64::gx(rd), a64::gw(rn))); }

    // ---- conditional select / multiply / divide / bit ops ------------------------------------
    void csel(unsigned rd, unsigned rn, unsigned rm, a64::Cond c) {
        b_.emit(0x9A800000u | (a64::R(rm) << 16) | (uint32_t(c) << 12) | (a64::R(rn) << 5) | a64::R(rd),
                std::format("csel {}, {}, {}, {}", a64::gx(rd), a64::gx(rn), a64::gx(rm), a64::cname(c)));
    }
    // cset xd, c == csinc xd, xzr, xzr, !c. AL has no CSET alias: inverting AL (0b1110) gives NV (0b1111), which
    // AArch64 evaluates as "always true" too, so csinc would select xzr (0) instead of 1. The always-true condition
    // therefore materializes the constant 1 directly.
    void cset(unsigned rd, a64::Cond c) {
        a64::need(uint32_t(c) <= 15u, "cset condition");
        if ((uint32_t(c) & 0xEu) == 0xEu) {  // AL / NV: always true
            movz(rd, 1, 0);
            return;
        }
        b_.emit(0x9A9F07E0u | ((uint32_t(c) ^ 1u) << 12) | a64::R(rd), std::format("cset {}, {}", a64::gx(rd), a64::cname(c)));
    }
    void udiv(unsigned rd, unsigned rn, unsigned rm) { dp2(0x0800u, "udiv", rd, rn, rm); }
    void sdiv(unsigned rd, unsigned rn, unsigned rm) { dp2(0x0C00u, "sdiv", rd, rn, rm); }
    void lslv(unsigned rd, unsigned rn, unsigned rm) { dp2(0x2000u, "lsl", rd, rn, rm); }
    void lsrv(unsigned rd, unsigned rn, unsigned rm) { dp2(0x2400u, "lsr", rd, rn, rm); }
    void asrv(unsigned rd, unsigned rn, unsigned rm) { dp2(0x2800u, "asr", rd, rn, rm); }
    void mul(unsigned rd, unsigned rn, unsigned rm) {
        b_.emit(0x9B007C00u | (a64::R(rm) << 16) | (a64::R(rn) << 5) | a64::R(rd), std::format("mul {}, {}, {}", a64::gx(rd), a64::gx(rn), a64::gx(rm)));
    }
    void madd(unsigned rd, unsigned rn, unsigned rm, unsigned ra) { dp3(0x9B000000u, "madd", rd, rn, rm, ra); }
    void msub(unsigned rd, unsigned rn, unsigned rm, unsigned ra) { dp3(0x9B008000u, "msub", rd, rn, rm, ra); }
    void smulh(unsigned rd, unsigned rn, unsigned rm) {
        b_.emit(0x9B407C00u | (a64::R(rm) << 16) | (a64::R(rn) << 5) | a64::R(rd), std::format("smulh {}, {}, {}", a64::gx(rd), a64::gx(rn), a64::gx(rm)));
    }
    void rbit(unsigned rd, unsigned rn) { dp1(0xDAC00000u, "rbit", rd, rn); }
    void rev(unsigned rd, unsigned rn) { dp1(0xDAC00C00u, "rev", rd, rn); }
    void clz(unsigned rd, unsigned rn) { dp1(0xDAC01000u, "clz", rd, rn); }
    void dmb_ishst() { b_.emit(0xD5033ABFu, "dmb ishst"); }
    void prfm(unsigned rn, uint32_t off) {  // prfm pldl1keep, [xn, #off]
        a64::need(uimm_ok(M::X, off), "prfm offset");
        b_.emit(0xF9800000u | ((off / 8) << 10) | (a64::R(rn) << 5), std::format("prfm pldl1keep, [{}, #{}]", a64::gx(rn), off));
    }
    void nop() { b_.emit(0xD503201Fu, "nop"); }

    // ---- branches -------------------------------------------------------------------------
    void b(Label l) { b_.emit_fix(0x14000000u, l, Arm64CodeBuffer::Fix::Imm26, "b"); }
    void bl(Label l) { b_.emit_fix(0x94000000u, l, Arm64CodeBuffer::Fix::Imm26, "bl"); }
    void b_cond(a64::Cond c, Label l) { b_.emit_fix(0x54000000u | uint32_t(c), l, Arm64CodeBuffer::Fix::Imm19, std::format("b.{}", a64::cname(c))); }
    void cbz(unsigned rt, Label l) { b_.emit_fix(0xB4000000u | a64::R(rt), l, Arm64CodeBuffer::Fix::Imm19, std::format("cbz {},", a64::gx(rt))); }
    void cbnz(unsigned rt, Label l) { b_.emit_fix(0xB5000000u | a64::R(rt), l, Arm64CodeBuffer::Fix::Imm19, std::format("cbnz {},", a64::gx(rt))); }
    void ret() { b_.emit(0xD65F03C0u, "ret"); }

    // ---- loads / stores ([xn | sp, #uimm]) ---------------------------------------------------
    static unsigned width(M m) {
        switch (m) {
            case M::B: return 1;
            case M::H: return 2;
            case M::W: case M::S: return 4;
            case M::X: case M::D: return 8;
            case M::Q: return 16;
        }
        return 1;
    }
    // Is [base, #off] encodable for an access of type m?
    static bool uimm_ok(M m, int64_t off) {
        const int64_t w = int64_t(width(m));
        return off >= 0 && off % w == 0 && off / w < 4096;
    }
    void ldr(M m, unsigned rt, unsigned rn, uint32_t off = 0) { ldst(true, m, rt, rn, off); }
    void str(M m, unsigned rt, unsigned rn, uint32_t off = 0) { ldst(false, m, rt, rn, off); }
    // ldr s<t>, [xn, w<m>, uxtw #2]
    void ldr_s_uxtw2(unsigned st, unsigned rn, unsigned wm) {
        b_.emit(0xBC605800u | (a64::R(wm) << 16) | (a64::R(rn) << 5) | a64::R(st), std::format("ldr s{}, [{}, {}, uxtw #2]", st, a64::gx(rn), a64::gw(wm)));
    }
    // stp / ldp x|d, [sp, #off]  (verified spill-frame prologue / epilogue only)
    void stp_sp(bool vec, unsigned r1, unsigned r2, uint32_t off) { pair(false, vec, r1, r2, off); }
    void ldp_sp(bool vec, unsigned r1, unsigned r2, uint32_t off) { pair(true, vec, r1, r2, off); }

    // ---- NEON -----------------------------------------------------------------------------
    // three-same 4s / 2d arithmetic (base = the 4s encoding; dbl adds bit 22)
    void v3(uint32_t base4s, const char* nm, unsigned d, unsigned n, unsigned m, bool dbl) {
        const uint32_t base = base4s | (dbl ? 0x00400000u : 0u);
        b_.emit(base | (a64::R(m) << 16) | (a64::R(n) << 5) | a64::R(d), std::format("{} {}, {}, {}", nm, arr(d, dbl), arr(n, dbl), arr(m, dbl)));
    }
    void fadd_v(unsigned d, unsigned n, unsigned m, bool dbl) { v3(0x4E20D400u, "fadd", d, n, m, dbl); }
    void fsub_v(unsigned d, unsigned n, unsigned m, bool dbl) { v3(0x4EA0D400u, "fsub", d, n, m, dbl); }
    void fmul_v(unsigned d, unsigned n, unsigned m, bool dbl) { v3(0x6E20DC00u, "fmul", d, n, m, dbl); }
    void fdiv_v(unsigned d, unsigned n, unsigned m, bool dbl) { v3(0x6E20FC00u, "fdiv", d, n, m, dbl); }
    void fmla_v(unsigned d, unsigned n, unsigned m, bool dbl) { v3(0x4E20CC00u, "fmla", d, n, m, dbl); }
    void faddp_v(unsigned d, unsigned n, unsigned m, bool dbl) { v3(0x6E20D400u, "faddp", d, n, m, dbl); }
    void fcmgt_v(unsigned d, unsigned n, unsigned m, bool dbl) { v3(0x6EA0E400u, "fcmgt", d, n, m, dbl); }
    void add_v(unsigned d, unsigned n, unsigned m, bool dbl) { v3(0x4EA08400u, "add", d, n, m, dbl); }
    void sub_v(unsigned d, unsigned n, unsigned m, bool dbl) { v3(0x6EA08400u, "sub", d, n, m, dbl); }
    void mul_4s(unsigned d, unsigned n, unsigned m) { v3(0x4EA09C00u, "mul", d, n, m, false); }
    void cmgt_v(unsigned d, unsigned n, unsigned m, bool dbl) { v3(0x4EA03400u, "cmgt", d, n, m, dbl); }
    void cmhi_v(unsigned d, unsigned n, unsigned m, bool dbl) { v3(0x6EA03400u, "cmhi", d, n, m, dbl); }
    void and_16b(unsigned d, unsigned n, unsigned m) { v16(0x4E201C00u, "and", d, n, m); }
    void orr_16b(unsigned d, unsigned n, unsigned m) { v16(0x4EA01C00u, "orr", d, n, m); }
    void eor_16b(unsigned d, unsigned n, unsigned m) { v16(0x6E201C00u, "eor", d, n, m); }
    void bsl_16b(unsigned d, unsigned n, unsigned m) { v16(0x6E601C00u, "bsl", d, n, m); }
    void mov_16b(unsigned d, unsigned n) {
        b_.emit(0x4EA01C00u | (a64::R(n) << 16) | (n << 5) | a64::R(d), std::format("mov v{}.16b, v{}.16b", d, n));
    }
    void zero_q(unsigned d) { v16(0x6E201C00u, "eor", d, d, d); }
    void cmeq_16b(unsigned d, unsigned n, unsigned m) { v16(0x6E208C00u, "cmeq", d, n, m); }
    void addp_16b(unsigned d, unsigned n, unsigned m) { v16(0x4E20BC00u, "addp", d, n, m); }
    void cmlt0_16b(unsigned d, unsigned n) {  // cmlt vd.16b, vn.16b, #0: 0xFF where the byte's sign bit is set
        b_.emit(0x4E20A800u | (a64::R(n) << 5) | a64::R(d), std::format("cmlt v{}.16b, v{}.16b, #0", d, n));
    }
    // Phase 3.3: widening i8 products, pairwise i16 -> i32 sums, i32 reduction, f32 -> i32 truncation, lane shift
    void smull_8h(unsigned d, unsigned n, unsigned m, bool hi) {  // smull vd.8h, vn.8b, vm.8b / smull2 vd.8h, vn.16b, vm.16b
        b_.emit((hi ? 0x4E20C000u : 0x0E20C000u) | (a64::R(m) << 16) | (a64::R(n) << 5) | a64::R(d),
                std::format("smull{0} v{1}.8h, v{2}.{4}, v{3}.{4}", hi ? "2" : "", d, n, m, hi ? "16b" : "8b"));
    }
    void saddlp_4s(unsigned d, unsigned n) { b_.emit(0x4E602800u | (a64::R(n) << 5) | a64::R(d), std::format("saddlp v{}.4s, v{}.8h", d, n)); }
    void addv_4s(unsigned d, unsigned n) { b_.emit(0x4EB1B800u | (a64::R(n) << 5) | a64::R(d), std::format("addv s{}, v{}.4s", d, n)); }
    void fcvtzs_4s(unsigned d, unsigned n) { v2(0x4EA1B800u, "fcvtzs", d, n, false); }
    void shl_4s(unsigned d, unsigned n, unsigned k) {
        a64::need(k < 32, "shl amount");
        b_.emit(0x4F205400u | (k << 16) | (a64::R(n) << 5) | a64::R(d), std::format("shl v{}.4s, v{}.4s, #{}", d, n, k));
    }
    void dup_gen_16b(unsigned d, unsigned rn) {  // dup vd.16b, wn (the low byte)
        b_.emit(0x4E010C00u | (a64::R(rn) << 5) | a64::R(d), std::format("dup v{}.16b, {}", d, a64::gw(rn)));
    }
    void mvn_16b(unsigned d, unsigned n) { b_.emit(0x6E205800u | (a64::R(n) << 5) | a64::R(d), std::format("mvn v{}.16b, v{}.16b", d, n)); }
    void fsqrt_v(unsigned d, unsigned n, bool dbl) { v2(0x6EA1F800u, "fsqrt", d, n, dbl); }
    void fabs_v(unsigned d, unsigned n, bool dbl) { v2(0x4EA0F800u, "fabs", d, n, dbl); }
    void fneg_v(unsigned d, unsigned n, bool dbl) { v2(0x6EA0F800u, "fneg", d, n, dbl); }
    void cnt_8b(unsigned d, unsigned n) { b_.emit(0x0E205800u | (a64::R(n) << 5) | a64::R(d), std::format("cnt v{}.8b, v{}.8b", d, n)); }
    void addv_8b(unsigned d, unsigned n) { b_.emit(0x0E31B800u | (a64::R(n) << 5) | a64::R(d), std::format("addv b{}, v{}.8b", d, n)); }
    void movi_ones(unsigned d) { b_.emit(0x6F07E7E0u | a64::R(d), std::format("movi v{}.2d, #0xffffffffffffffff", d)); }
    void faddp_pair(unsigned d, unsigned n, bool dbl) {  // faddp s, v.2s / faddp d, v.2d
        b_.emit((dbl ? 0x7E70D800u : 0x7E30D800u) | (a64::R(n) << 5) | a64::R(d),
                dbl ? std::format("faddp d{}, v{}.2d", d, n) : std::format("faddp s{}, v{}.2s", d, n));
    }
    void dup_elem(unsigned d, unsigned n, unsigned lane, bool dbl) {
        a64::need(lane < (dbl ? 2u : 4u), "dup lane");
        const uint32_t imm5 = dbl ? (8u | (lane << 4)) : (4u | (lane << 3));
        b_.emit(0x4E000400u | (imm5 << 16) | (a64::R(n) << 5) | a64::R(d),
                dbl ? std::format("dup v{}.2d, v{}.d[{}]", d, n, lane) : std::format("dup v{}.4s, v{}.s[{}]", d, n, lane));
    }
    void dup_gen(unsigned d, unsigned rn, bool dbl) {
        b_.emit((dbl ? 0x4E080C00u : 0x4E040C00u) | (a64::R(rn) << 5) | a64::R(d),
                dbl ? std::format("dup v{}.2d, {}", d, a64::gx(rn)) : std::format("dup v{}.4s, {}", d, a64::gw(rn)));
    }
    void ins_gen(unsigned d, unsigned lane, unsigned rn, bool dbl) {
        a64::need(lane < (dbl ? 2u : 4u), "ins lane");
        const uint32_t imm5 = dbl ? (8u | (lane << 4)) : (4u | (lane << 3));
        b_.emit(0x4E001C00u | (imm5 << 16) | (a64::R(rn) << 5) | a64::R(d),
                dbl ? std::format("mov v{}.d[{}], {}", d, lane, a64::gx(rn)) : std::format("mov v{}.s[{}], {}", d, lane, a64::gw(rn)));
    }
    void ins_elem(unsigned d, unsigned lane, unsigned n, unsigned lane2, bool dbl) {
        a64::need(lane < (dbl ? 2u : 4u) && lane2 < (dbl ? 2u : 4u), "ins lane");
        const uint32_t imm5 = dbl ? (8u | (lane << 4)) : (4u | (lane << 3));
        const uint32_t imm4 = dbl ? (lane2 << 3) : (lane2 << 2);
        b_.emit(0x6E000400u | (imm5 << 16) | (imm4 << 11) | (a64::R(n) << 5) | a64::R(d),
                std::format("mov v{}.{}[{}], v{}.{}[{}]", d, dbl ? 'd' : 's', lane, n, dbl ? 'd' : 's', lane2));
    }
    void umov(unsigned rd, unsigned n, unsigned lane, bool dbl) {  // mov w, v.s[i] / mov x, v.d[i]
        a64::need(lane < (dbl ? 2u : 4u), "umov lane");
        const uint32_t imm5 = dbl ? (8u | (lane << 4)) : (4u | (lane << 3));
        b_.emit((dbl ? 0x4E003C00u : 0x0E003C00u) | (imm5 << 16) | (a64::R(n) << 5) | a64::R(rd),
                dbl ? std::format("mov {}, v{}.d[{}]", a64::gx(rd), n, lane) : std::format("mov {}, v{}.s[{}]", a64::gw(rd), n, lane));
    }

    // ---- scalar FP (s / d) ----------------------------------------------------------------------
    void fp2(uint32_t opcode, const char* nm, unsigned d, unsigned n, unsigned m, bool dbl) {
        b_.emit(0x1E200800u | (dbl ? 0x00400000u : 0u) | (a64::R(m) << 16) | (opcode << 12) | (a64::R(n) << 5) | a64::R(d),
                std::format("{} {}{}, {}{}, {}{}", nm, fc(dbl), d, fc(dbl), n, fc(dbl), m));
    }
    void fmul_s(unsigned d, unsigned n, unsigned m, bool dbl) { fp2(0, "fmul", d, n, m, dbl); }
    void fdiv_s(unsigned d, unsigned n, unsigned m, bool dbl) { fp2(1, "fdiv", d, n, m, dbl); }
    void fadd_s(unsigned d, unsigned n, unsigned m, bool dbl) { fp2(2, "fadd", d, n, m, dbl); }
    void fsub_s(unsigned d, unsigned n, unsigned m, bool dbl) { fp2(3, "fsub", d, n, m, dbl); }
    void fmadd_s(unsigned d, unsigned n, unsigned m, unsigned a, bool dbl) {
        b_.emit(0x1F000000u | (dbl ? 0x00400000u : 0u) | (a64::R(m) << 16) | (a64::R(a) << 10) | (a64::R(n) << 5) | a64::R(d),
                std::format("fmadd {0}{1}, {0}{2}, {0}{3}, {0}{4}", fc(dbl), d, n, m, a));
    }
    void fp1(uint32_t opcode, const char* nm, unsigned d, unsigned n, bool dbl) {
        b_.emit(0x1E204000u | (dbl ? 0x00400000u : 0u) | (opcode << 15) | (a64::R(n) << 5) | a64::R(d),
                std::format("{} {}{}, {}{}", nm, fc(dbl), d, fc(dbl), n));
    }
    void fmov_s(unsigned d, unsigned n, bool dbl) { fp1(0, "fmov", d, n, dbl); }
    void fabs_s(unsigned d, unsigned n, bool dbl) { fp1(1, "fabs", d, n, dbl); }
    void fneg_s(unsigned d, unsigned n, bool dbl) { fp1(2, "fneg", d, n, dbl); }
    void fsqrt_s(unsigned d, unsigned n, bool dbl) { fp1(3, "fsqrt", d, n, dbl); }
    void fcvt_d_s(unsigned d, unsigned n) { b_.emit(0x1E22C000u | (a64::R(n) << 5) | a64::R(d), std::format("fcvt d{}, s{}", d, n)); }
    void fcvt_s_d(unsigned d, unsigned n) { b_.emit(0x1E624000u | (a64::R(n) << 5) | a64::R(d), std::format("fcvt s{}, d{}", d, n)); }
    void fcmp(unsigned n, unsigned m, bool dbl) {
        b_.emit(0x1E202000u | (dbl ? 0x00400000u : 0u) | (a64::R(m) << 16) | (a64::R(n) << 5), std::format("fcmp {0}{1}, {0}{2}", fc(dbl), n, m));
    }
    void fcsel(unsigned d, unsigned n, unsigned m, a64::Cond c, bool dbl) {
        b_.emit(0x1E200C00u | (dbl ? 0x00400000u : 0u) | (a64::R(m) << 16) | (uint32_t(c) << 12) | (a64::R(n) << 5) | a64::R(d),
                std::format("fcsel {0}{1}, {0}{2}, {0}{3}, {4}", fc(dbl), d, n, m, a64::cname(c)));
    }
    void scvtf(unsigned d, unsigned rn, bool dbl) {
        b_.emit((dbl ? 0x9E620000u : 0x9E220000u) | (a64::R(rn) << 5) | a64::R(d), std::format("scvtf {}{}, {}", fc(dbl), d, a64::gx(rn)));
    }
    void fcvtzs(unsigned rd, unsigned n, bool dbl) {
        b_.emit((dbl ? 0x9E780000u : 0x9E380000u) | (a64::R(n) << 5) | a64::R(rd), std::format("fcvtzs {}, {}{}", a64::gx(rd), fc(dbl), n));
    }
    void fmov_d_x(unsigned d, unsigned rn) { b_.emit(0x9E670000u | (a64::R(rn) << 5) | a64::R(d), std::format("fmov d{}, {}", d, a64::gx(rn))); }
    void fmov_x_d(unsigned rd, unsigned n) { b_.emit(0x9E660000u | (a64::R(n) << 5) | a64::R(rd), std::format("fmov {}, d{}", a64::gx(rd), n)); }
    void fmov_s_w(unsigned d, unsigned rn) { b_.emit(0x1E270000u | (a64::R(rn) << 5) | a64::R(d), std::format("fmov s{}, {}", d, a64::gw(rn))); }
    void fmov_w_s(unsigned rd, unsigned n) { b_.emit(0x1E260000u | (a64::R(n) << 5) | a64::R(rd), std::format("fmov {}, s{}", a64::gw(rd), n)); }

private:
    static char fc(bool dbl) { return dbl ? 'd' : 's'; }
    static std::string arr(unsigned r, bool dbl) { return std::format("v{}.{}", r, dbl ? "2d" : "4s"); }
    static std::string spx(unsigned r) { return r == 31 ? std::string("sp") : a64::gx(r); }
    void movw(uint32_t base, const char* nm, unsigned rd, uint32_t imm16, unsigned hw) {
        a64::need(imm16 <= 0xFFFFu && hw < 4, "move-wide immediate");
        b_.emit(base | (uint32_t(hw) << 21) | (imm16 << 5) | a64::R(rd),
                hw ? std::format("{} {}, #0x{:x}, lsl #{}", nm, a64::gx(rd), imm16, hw * 16) : std::format("{} {}, #0x{:x}", nm, a64::gx(rd), imm16));
    }
    void addsub_imm(bool sub, bool s, unsigned rd, unsigned rn, uint32_t imm12, bool spform = false) {
        a64::need(imm12 < 4096, "add/sub imm12 out of range");
        const uint32_t w = 0x91000000u | (sub ? 0x40000000u : 0u) | (s ? 0x20000000u : 0u) | (imm12 << 10) | (a64::R(rn) << 5) | a64::R(rd);
        std::string d;
        if (s && rd == 31) d = std::format("{} {}, #{}", sub ? "cmp" : "cmn", spx(rn), imm12);
        else if (s) d = std::format("{}s {}, {}, #{}", sub ? "sub" : "add", a64::gx(rd), spx(rn), imm12);
        else d = std::format("{} {}, {}, #{}", sub ? "sub" : "add", spx(rd), spx(rn), imm12);
        (void)spform;
        b_.emit(w, std::move(d));
    }
    void addsub_reg(bool sub, bool s, unsigned rd, unsigned rn, unsigned rm, unsigned shift, unsigned amt) {
        a64::need(shift < 3 && amt < 64, "add/sub shift");
        const uint32_t w = 0x8B000000u | (sub ? 0x40000000u : 0u) | (s ? 0x20000000u : 0u) | (uint32_t(shift) << 22) | (a64::R(rm) << 16) |
                           (uint32_t(amt) << 10) | (a64::R(rn) << 5) | a64::R(rd);
        static const char* kS[3] = {"lsl", "lsr", "asr"};
        const std::string sh = amt ? std::format(", {} #{}", kS[shift], amt) : std::string();
        if (s && rd == 31) b_.emit(w, std::format("{} {}, {}{}", sub ? "cmp" : "cmn", a64::gx(rn), a64::gx(rm), sh));
        else b_.emit(w, std::format("{}{} {}, {}, {}{}", sub ? "sub" : "add", s ? "s" : "", a64::gx(rd), a64::gx(rn), a64::gx(rm), sh));
    }
    void log_reg(uint32_t base, const char* nm, unsigned rd, unsigned rn, unsigned rm, bool sf) {
        const uint32_t w = base | (a64::R(rm) << 16) | (a64::R(rn) << 5) | a64::R(rd);
        if (std::string_view(nm) == "orr" && rn == 31) b_.emit(w, std::format("mov {}, {}", a64::g(rd, sf), a64::g(rm, sf)));
        else b_.emit(w, std::format("{} {}, {}, {}", nm, a64::g(rd, sf), a64::g(rn, sf), a64::g(rm, sf)));
    }
    bool log_imm(uint32_t base, const char* nm, unsigned rd, unsigned rn, uint64_t imm) {
        const auto e = a64::encode_bitmask(imm, true);
        if (!e) return false;
        a64::need(rd != 31, "logical immediate into sp");
        b_.emit(base | (*e << 10) | (a64::R(rn) << 5) | a64::R(rd), std::format("{} {}, {}, #0x{:x}", nm, a64::gx(rd), a64::gx(rn), imm));
        return true;
    }
    void dp1(uint32_t base, const char* nm, unsigned rd, unsigned rn) {
        b_.emit(base | (a64::R(rn) << 5) | a64::R(rd), std::format("{} {}, {}", nm, a64::gx(rd), a64::gx(rn)));
    }
    void dp2(uint32_t opc, const char* nm, unsigned rd, unsigned rn, unsigned rm) {
        b_.emit(0x9AC00000u | opc | (a64::R(rm) << 16) | (a64::R(rn) << 5) | a64::R(rd), std::format("{} {}, {}, {}", nm, a64::gx(rd), a64::gx(rn), a64::gx(rm)));
    }
    void dp3(uint32_t base, const char* nm, unsigned rd, unsigned rn, unsigned rm, unsigned ra) {
        b_.emit(base | (a64::R(rm) << 16) | (a64::R(ra) << 10) | (a64::R(rn) << 5) | a64::R(rd),
                std::format("{} {}, {}, {}, {}", nm, a64::gx(rd), a64::gx(rn), a64::gx(rm), a64::gx(ra)));
    }
    void v16(uint32_t base, const char* nm, unsigned d, unsigned n, unsigned m) {
        if (base == 0x4EA01C00u && n == m) {
            mov_16b(d, n);
            return;
        }
        b_.emit(base | (a64::R(m) << 16) | (a64::R(n) << 5) | a64::R(d), std::format("{} v{}.16b, v{}.16b, v{}.16b", nm, d, n, m));
    }
    void v2(uint32_t base4s, const char* nm, unsigned d, unsigned n, bool dbl) {
        b_.emit(base4s | (dbl ? 0x00400000u : 0u) | (a64::R(n) << 5) | a64::R(d), std::format("{} {}, {}", nm, arr(d, dbl), arr(n, dbl)));
    }
    void ldst(bool load, M m, unsigned rt, unsigned rn, uint32_t off) {
        a64::need(uimm_ok(m, int64_t(off)), "ldr/str unsigned offset out of range");
        uint32_t base = 0;
        std::string t, mn = load ? "ldr" : "str";
        switch (m) {
            case M::B: base = 0x39000000u, t = a64::gw(rt), mn += "b"; break;
            case M::H: base = 0x79000000u, t = a64::gw(rt), mn += "h"; break;
            case M::W: base = 0xB9000000u, t = a64::gw(rt); break;
            case M::X: base = 0xF9000000u, t = a64::gx(rt); break;
            case M::S: base = 0xBD000000u, t = std::format("s{}", rt); break;
            case M::D: base = 0xFD000000u, t = std::format("d{}", rt); break;
            case M::Q: base = 0x3D800000u, t = std::format("q{}", rt); break;
        }
        if (load) base |= 0x00400000u;
        const uint32_t scaled = off / width(m);
        b_.emit(base | (scaled << 10) | (a64::R(rn) << 5) | a64::R(rt),
                off ? std::format("{} {}, [{}, #{}]", mn, t, spx(rn), off) : std::format("{} {}, [{}]", mn, t, spx(rn)));
    }
    void pair(bool load, bool vec, unsigned r1, unsigned r2, uint32_t off) {
        a64::need(off % 8 == 0 && off / 8 < 64, "stp/ldp offset");
        const uint32_t base = (vec ? 0x6D000000u : 0xA9000000u) | (load ? 0x00400000u : 0u);
        const std::string a = vec ? std::format("d{}", r1) : a64::gx(r1), b = vec ? std::format("d{}", r2) : a64::gx(r2);
        b_.emit(base | ((off / 8) << 15) | (a64::R(r2) << 10) | (31u << 5) | a64::R(r1),
                off ? std::format("{} {}, {}, [sp, #{}]", load ? "ldp" : "stp", a, b, off) : std::format("{} {}, {}, [sp]", load ? "ldp" : "stp", a, b));
    }
    Arm64CodeBuffer& b_;
};

}  // namespace jot
