// jot_x64_encoder.hpp -- 100% custom x86-64 + VEX (AVX2/FMA3) encoder (namespace jot)
//
// UNTRUSTED candidate generator. Everything emitted here is re-decoded and filtered by
// the independent Minimal TCB (jot_tcb.hpp) before it may be mapped executable.
//
//   * CodeBuffer: byte emitter, VEX2/VEX3 selection, ModRM/SIB/disp encoding, labels
//     with rel8/rel32 fix-ups (range checked), Intel-recommended multi-byte NOP padding
//     for 32B/64B loop-entry alignment, and the Silicon Provenance Map side-car.
//   * Kernel templates (pure Win64 volatile-only leaf functions, zero stack traffic):
//       dot_f32_raw          (rcx=N, rdx=A, r8=B, r9=&rodata)   -> xmm0
//       filter_gt_f32_raw    (rcx=N, rdx=A, r8=out, r9=&ctx)    -> rax
//       probe_add_chain      (rcx=iters, rdx=addend)            -> rax  (runtime clock probe)
//   * compile_unit(UnitIR): selects the template named by `uop.template(...)` in the
//     @silicon block, checks that the IR's abi.reg_graph matches the template exactly,
//     and honours code.dsb_align(32|64).
#pragma once

#include "jot_ir.hpp"

#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace jot {

struct ProvenanceEntry {
    size_t pc_offset;
    std::string layer2_op;     // L2 wave operation this instruction realises
    std::string layer0_axiom;  // L0 axiom / obligation it serves
    std::string asm_desc;      // encoder's own rendering (cross-checked by the TCB listing)
};

namespace x64 {

enum Gp : uint8_t { RAX = 0, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15 };
enum class Cond : uint8_t { Z = 0x4, NZ = 0x5 };

struct Mem {
    uint8_t base;
    int8_t index = -1;
    uint8_t scale = 1;
    int32_t disp = 0;
};

// Register-or-memory operand.
struct RM {
    bool is_mem = false;
    uint8_t reg = 0;
    Mem mem{0};
    static RM r(uint8_t reg) { return RM{false, reg, Mem{0}}; }
    static RM m(Mem mem) { return RM{true, 0, mem}; }
};

inline constexpr const char* kGp64[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                          "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};
inline constexpr const char* kGp32[16] = {"eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi",
                                          "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d"};

inline std::string vname(uint8_t r, bool l) { return std::format("{}{}", l ? "ymm" : "xmm", r); }

inline std::string mem_text(const Mem& m) {
    std::string s = "[";
    s += kGp64[m.base];
    if (m.index >= 0) s += std::format("+{}*{}", kGp64[m.index], m.scale);
    if (m.disp > 0) s += std::format("+0x{:x}", m.disp);
    if (m.disp < 0) s += std::format("-0x{:x}", -int64_t(m.disp));
    return s + "]";
}

}  // namespace x64

class CodeBuffer {
public:
    struct Label {
        int id = -1;
    };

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

    // Provenance context for the instructions that follow.
    void context(std::string layer2, std::string layer0) {
        l2_ = std::move(layer2);
        l0_ = std::move(layer0);
    }

    // Begins one instruction: records its PC in the provenance map.
    void inst(std::string asm_desc) {
        provenance.push_back(ProvenanceEntry{bytes.size(), l2_, l0_, std::move(asm_desc)});
    }

    void u8(uint8_t b) { bytes.push_back(b); }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) u8(uint8_t(v >> (8 * i)));
    }

    // --- encoding primitives ----------------------------------------------------------
    // ModRM + SIB + displacement for `reg` (3 low bits used) and an r/m operand.
    void modrm(uint8_t reg, const x64::RM& rm) {
        const uint8_t r3 = uint8_t((reg & 7u) << 3);
        if (!rm.is_mem) {
            u8(uint8_t(0xC0 | r3 | (rm.reg & 7u)));
            return;
        }
        const x64::Mem& m = rm.mem;
        const uint8_t base = m.base & 7u;
        const bool need_sib = m.index >= 0 || base == 4;
        uint8_t mod = 0;
        if (m.disp != 0 || base == 5) mod = (m.disp >= -128 && m.disp <= 127) ? 1 : 2;
        if (need_sib) {
            u8(uint8_t((mod << 6) | r3 | 4u));
            uint8_t ss = 0;
            switch (m.scale) {
                case 1: ss = 0; break;
                case 2: ss = 1; break;
                case 4: ss = 2; break;
                case 8: ss = 3; break;
                default: throw std::logic_error("invalid SIB scale");
            }
            const uint8_t idx = m.index >= 0 ? uint8_t(m.index & 7) : uint8_t(4);
            if (m.index == x64::RSP) throw std::logic_error("rsp cannot be an index");
            u8(uint8_t((ss << 6) | (idx << 3) | base));
        } else {
            u8(uint8_t((mod << 6) | r3 | base));
        }
        if (mod == 1) u8(uint8_t(int8_t(m.disp)));
        if (mod == 2) u32(uint32_t(m.disp));
    }

    // VEX-encoded instruction. map: 1=0F 2=0F38 3=0F3A; pp: 0=none 1=66 2=F3 3=F2.
    void vex(uint8_t map, uint8_t pp, bool w, bool l, uint8_t opcode, uint8_t reg, uint8_t vvvv, const x64::RM& rm,
             std::optional<uint8_t> imm = std::nullopt) {
        const uint8_t R = (reg >> 3) & 1u;
        const uint8_t X = (rm.is_mem && rm.mem.index >= 0) ? uint8_t((rm.mem.index >> 3) & 1) : uint8_t(0);
        const uint8_t B = rm.is_mem ? uint8_t((rm.mem.base >> 3) & 1u) : uint8_t((rm.reg >> 3) & 1u);
        const uint8_t tail = uint8_t((((~vvvv) & 15u) << 3) | (l ? 4u : 0u) | (pp & 3u));
        if (map == 1 && !w && !X && !B) {
            u8(0xC5);
            u8(uint8_t(((R ^ 1u) << 7) | tail));
        } else {
            u8(0xC4);
            u8(uint8_t(((R ^ 1u) << 7) | ((X ^ 1u) << 6) | ((B ^ 1u) << 5) | (map & 0x1Fu)));
            u8(uint8_t((w ? 0x80u : 0u) | tail));
        }
        u8(opcode);
        modrm(reg, rm);
        if (imm) u8(*imm);
    }

    // Legacy-encoded instruction with optional mandatory prefix and REX.
    void legacy(std::optional<uint8_t> prefix, bool w, std::initializer_list<uint8_t> opcode, uint8_t reg,
                const x64::RM& rm) {
        if (prefix) u8(*prefix);
        const uint8_t R = (reg >> 3) & 1u;
        const uint8_t X = (rm.is_mem && rm.mem.index >= 0) ? uint8_t((rm.mem.index >> 3) & 1) : uint8_t(0);
        const uint8_t B = rm.is_mem ? uint8_t((rm.mem.base >> 3) & 1u) : uint8_t((rm.reg >> 3) & 1u);
        const uint8_t rex = uint8_t(0x40u | (w ? 8u : 0u) | (R << 2) | (X << 1) | B);
        if (rex != 0x40) u8(rex);
        for (uint8_t b : opcode) u8(b);
        modrm(reg, rm);
    }

    // --- branches --------------------------------------------------------------------
    void jcc(x64::Cond c, Label target, bool short_form, std::string desc) {
        inst(std::move(desc));
        if (short_form) {
            u8(uint8_t(0x70 | uint8_t(c)));
            add_fixup(target, 1);
        } else {
            u8(0x0F);
            u8(uint8_t(0x80 | uint8_t(c)));
            add_fixup(target, 4);
        }
    }

    // Pads with Intel-recommended multi-byte NOPs until bytes.size() % boundary == 0.
    void align(size_t boundary, const std::string& why) {
        static constexpr uint8_t kNops[9][9] = {
            {0x90},
            {0x66, 0x90},
            {0x0F, 0x1F, 0x00},
            {0x0F, 0x1F, 0x40, 0x00},
            {0x0F, 0x1F, 0x44, 0x00, 0x00},
            {0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00},
            {0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00},
            {0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00},
            {0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00},
        };
        size_t pad = (boundary - bytes.size() % boundary) % boundary;
        while (pad != 0) {
            const size_t n = pad > 9 ? 9 : pad;
            inst(std::format("nop{} ; {}", n == 1 ? std::string() : std::format(" ({}B)", n), why));
            for (size_t i = 0; i < n; ++i) u8(kNops[n - 1][i]);
            pad -= n;
        }
    }

    // Resolves every fix-up; throws if a label is unbound or a rel8 is out of range.
    void finalize() {
        for (const Fixup& f : fixups_) {
            const int64_t target = labels_.at(size_t(f.label));
            if (target < 0) throw std::logic_error("unbound label");
            const int64_t rel = target - static_cast<int64_t>(f.end);
            if (f.size == 1) {
                if (rel < -128 || rel > 127) throw std::logic_error(std::format("rel8 out of range ({})", rel));
                bytes[f.pos] = uint8_t(int8_t(rel));
            } else {
                const uint32_t v = uint32_t(int32_t(rel));
                for (int i = 0; i < 4; ++i) bytes[f.pos + size_t(i)] = uint8_t(v >> (8 * i));
            }
        }
        fixups_.clear();
    }

private:
    struct Fixup {
        size_t pos;
        size_t size;
        size_t end;
        int label;
    };
    std::vector<int64_t> labels_;
    std::vector<Fixup> fixups_;
    std::string l2_, l0_;

    void add_fixup(Label l, size_t size) {
        fixups_.push_back(Fixup{bytes.size(), size, bytes.size() + size, l.id});
        for (size_t i = 0; i < size; ++i) u8(0);
    }
};

// =====================================================================================
// Instruction emitters (exactly the subset the kernels need; each records provenance)
// =====================================================================================
class Asm {
public:
    explicit Asm(CodeBuffer& b) : b_(b) {}
    using RM = x64::RM;
    using Mem = x64::Mem;

    // ---- AVX / AVX2 / FMA3 ------------------------------------------------------------
    void vxorps(uint8_t d, uint8_t a, uint8_t c, bool l) {
        b_.inst(std::format("vxorps {}, {}, {}", x64::vname(d, l), x64::vname(a, l), x64::vname(c, l)));
        b_.vex(1, 0, false, l, 0x57, d, a, RM::r(c));
    }
    void vaddps(uint8_t d, uint8_t a, uint8_t c, bool l) {
        b_.inst(std::format("vaddps {}, {}, {}", x64::vname(d, l), x64::vname(a, l), x64::vname(c, l)));
        b_.vex(1, 0, false, l, 0x58, d, a, RM::r(c));
    }
    void vaddss(uint8_t d, uint8_t a, uint8_t c) {
        b_.inst(std::format("vaddss xmm{}, xmm{}, xmm{}", d, a, c));
        b_.vex(1, 2, false, false, 0x58, d, a, RM::r(c));
    }
    void vmovaps_load(uint8_t d, Mem m) {
        b_.inst(std::format("vmovaps ymm{}, {}", d, x64::mem_text(m)));
        b_.vex(1, 0, false, true, 0x28, d, 0, RM::m(m));
    }
    void vmovups_store(Mem m, uint8_t s) {
        b_.inst(std::format("vmovups {}, ymm{}", x64::mem_text(m), s));
        b_.vex(1, 0, false, true, 0x11, s, 0, RM::m(m));
    }
    void vfmadd231ps(uint8_t acc, uint8_t a, RM bsrc) {
        b_.inst(std::format("vfmadd231ps ymm{}, ymm{}, {}", acc, a,
                            bsrc.is_mem ? x64::mem_text(bsrc.mem) : x64::vname(bsrc.reg, true)));
        b_.vex(2, 1, false, true, 0xB8, acc, a, bsrc);
    }
    void vextractf128(uint8_t dst_xmm, uint8_t src_ymm, uint8_t imm) {
        b_.inst(std::format("vextractf128 xmm{}, ymm{}, {}", dst_xmm, src_ymm, imm));
        b_.vex(3, 1, false, true, 0x19, src_ymm, 0, RM::r(dst_xmm), imm);
    }
    void vshufps(uint8_t d, uint8_t a, uint8_t c, uint8_t imm, bool l) {
        b_.inst(std::format("vshufps {}, {}, {}, 0x{:02x}", x64::vname(d, l), x64::vname(a, l), x64::vname(c, l), imm));
        b_.vex(1, 0, false, l, 0xC6, d, a, RM::r(c), imm);
    }
    void vmovd_from_gp32(uint8_t xmm, uint8_t gp) {
        b_.inst(std::format("vmovd xmm{}, {}", xmm, x64::kGp32[gp]));
        b_.vex(1, 1, false, false, 0x6E, xmm, 0, RM::r(gp));
    }
    void vpbroadcastd(uint8_t ymm, uint8_t xmm) {
        b_.inst(std::format("vpbroadcastd ymm{}, xmm{}", ymm, xmm));
        b_.vex(2, 1, false, true, 0x58, ymm, 0, RM::r(xmm));
    }
    void vpcmpgtd(uint8_t d, uint8_t a, RM c) {
        b_.inst(std::format("vpcmpgtd ymm{}, ymm{}, {}", d, a, c.is_mem ? x64::mem_text(c.mem) : x64::vname(c.reg, true)));
        b_.vex(1, 1, false, true, 0x66, d, a, c);
    }
    void vmaskmovps_load(uint8_t d, uint8_t mask, Mem m) {
        b_.inst(std::format("vmaskmovps ymm{}, ymm{}, {}", d, mask, x64::mem_text(m)));
        b_.vex(2, 1, false, true, 0x2C, d, mask, RM::m(m));
    }
    void vmaskmovps_store(Mem m, uint8_t mask, uint8_t s) {
        b_.inst(std::format("vmaskmovps {}, ymm{}, ymm{}", x64::mem_text(m), mask, s));
        b_.vex(2, 1, false, true, 0x2E, s, mask, RM::m(m));
    }
    void vbroadcastss(uint8_t d, Mem m) {
        b_.inst(std::format("vbroadcastss ymm{}, dword {}", d, x64::mem_text(m)));
        b_.vex(2, 1, false, true, 0x18, d, 0, RM::m(m));
    }
    void vcmpps(uint8_t d, uint8_t a, uint8_t c, uint8_t pred) {
        b_.inst(std::format("vcmpps ymm{}, ymm{}, ymm{}, 0x{:02x}", d, a, c, pred));
        b_.vex(1, 0, false, true, 0xC2, d, a, RM::r(c), pred);
    }
    void vmovmskps(uint8_t gp, uint8_t ymm) {
        b_.inst(std::format("vmovmskps {}, ymm{}", x64::kGp32[gp], ymm));
        b_.vex(1, 0, false, true, 0x50, gp, 0, RM::r(ymm));
    }
    void vpmovzxbd(uint8_t d, Mem m) {
        b_.inst(std::format("vpmovzxbd ymm{}, qword {}", d, x64::mem_text(m)));
        b_.vex(2, 1, false, true, 0x31, d, 0, RM::m(m));
    }
    void vpermps(uint8_t d, uint8_t idx, uint8_t src) {
        b_.inst(std::format("vpermps ymm{}, ymm{}, ymm{}", d, idx, src));
        b_.vex(2, 1, false, true, 0x16, d, idx, RM::r(src));
    }
    void vzeroupper() {
        b_.inst("vzeroupper");
        b_.u8(0xC5);
        b_.u8(0xF8);
        b_.u8(0x77);
    }

    // ---- general purpose --------------------------------------------------------------
    void test_rr64(uint8_t a, uint8_t c) {
        b_.inst(std::format("test {}, {}", x64::kGp64[a], x64::kGp64[c]));
        b_.legacy(std::nullopt, true, {0x85}, c, RM::r(a));
    }
    void xor_rr32(uint8_t a, uint8_t c) {
        b_.inst(std::format("xor {}, {}", x64::kGp32[a], x64::kGp32[c]));
        b_.legacy(std::nullopt, false, {0x31}, c, RM::r(a));
    }
    void mov_rr64(uint8_t d, uint8_t s) {
        b_.inst(std::format("mov {}, {}", x64::kGp64[d], x64::kGp64[s]));
        b_.legacy(std::nullopt, true, {0x89}, s, RM::r(d));
    }
    void mov_r64_mem(uint8_t d, Mem m) {
        b_.inst(std::format("mov {}, qword {}", x64::kGp64[d], x64::mem_text(m)));
        b_.legacy(std::nullopt, true, {0x8B}, d, RM::m(m));
    }
    void sub_rr64(uint8_t d, uint8_t s) {
        b_.inst(std::format("sub {}, {}", x64::kGp64[d], x64::kGp64[s]));
        b_.legacy(std::nullopt, true, {0x29}, s, RM::r(d));
    }
    // Group-1 / group-2 with imm8 (sign-extended for group 1).
    void grp1_imm8(uint8_t digit, uint8_t d, int8_t imm, bool w64) {
        static constexpr const char* kN[8] = {"add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"};
        b_.inst(std::format("{} {}, {}", kN[digit], w64 ? x64::kGp64[d] : x64::kGp32[d], int(imm)));
        b_.legacy(std::nullopt, w64, {0x83}, digit, RM::r(d));
        b_.u8(uint8_t(imm));
    }
    void shr_ri64(uint8_t d, uint8_t imm) {
        b_.inst(std::format("shr {}, {}", x64::kGp64[d], imm));
        b_.legacy(std::nullopt, true, {0xC1}, 5, RM::r(d));
        b_.u8(imm);
    }
    void dec_r(uint8_t d, bool w64) {
        b_.inst(std::format("dec {}", w64 ? x64::kGp64[d] : x64::kGp32[d]));
        b_.legacy(std::nullopt, w64, {0xFF}, 1, RM::r(d));
    }
    void add_rr64(uint8_t d, uint8_t s) {
        b_.inst(std::format("add {}, {}", x64::kGp64[d], x64::kGp64[s]));
        b_.legacy(std::nullopt, true, {0x01}, s, RM::r(d));
    }
    void and_rr32(uint8_t d, uint8_t s) {
        b_.inst(std::format("and {}, {}", x64::kGp32[d], x64::kGp32[s]));
        b_.legacy(std::nullopt, false, {0x21}, s, RM::r(d));
    }
    void popcnt_r32(uint8_t d, uint8_t s) {
        b_.inst(std::format("popcnt {}, {}", x64::kGp32[d], x64::kGp32[s]));
        b_.legacy(uint8_t(0xF3), false, {0x0F, 0xB8}, d, RM::r(s));
    }
    void lea_r64(uint8_t d, Mem m) {
        b_.inst(std::format("lea {}, {}", x64::kGp64[d], x64::mem_text(m)));
        b_.legacy(std::nullopt, true, {0x8D}, d, RM::m(m));
    }
    void ret() {
        b_.inst("ret");
        b_.u8(0xC3);
    }

private:
    CodeBuffer& b_;
};

// =====================================================================================
// Compiled kernel + templates
// =====================================================================================
struct CompiledKernel {
    std::string unit_name;
    std::string template_name;
    abi::KernelAbi abi = abi::KernelAbi::DotF32;
    std::vector<uint8_t> code;
    std::vector<ProvenanceEntry> provenance;
    size_t hot_loop_offset = 0;
    size_t hot_loop_bytes = 0;
};

namespace templates {

using namespace x64;

inline constexpr std::string_view kDotAbi =
    "abi.reg_graph in(N=>rcx, A=>rdx, B=>r8, rodata=>r9) out(result=>xmm0) "
    "clobber(rax, rcx, rdx, r8, r9, ymm0..ymm5) preserve(win64_nonvolatile)";
inline constexpr std::string_view kFilterAbi =
    "abi.reg_graph in(N=>rcx, A=>rdx, out=>r8, ctx=>r9) out(count=>rax) "
    "clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) preserve(win64_nonvolatile)";

// dot_f32_raw: rcx=N, rdx=A (32B aligned), r8=B (32B aligned), r9=&JotRodata -> xmm0
//   ymm0..3 accumulators, ymm4/ymm5 loads & masks. Volatile-only leaf, zero stack use.
inline CompiledKernel dot_f32(size_t loop_align) {
    CodeBuffer b;
    Asm a(b);
    auto done = b.new_label(), chunk8 = b.new_label(), loop32 = b.new_label(), loop8 = b.new_label(),
         tail = b.new_label(), reduce = b.new_label();
    constexpr int8_t kStep = -128;  // sub reg, -128 == add reg, 128 with an imm8 encoding

    b.context("ret 0 when N == 0", "axiom.grounding oracle: spec(0,A,B) == +0.0 (A, B untouched)");
    a.vxorps(0, 0, 0, false);
    a.test_rr64(RCX, RCX);
    b.jcc(Cond::Z, done, false, "jz .done");

    b.context("%acc[0..3] = 0", "fp.mode(bounded_reassoc): 4x8 independent partial sums");
    a.vxorps(1, 1, 1, false);
    a.vxorps(2, 2, 2, false);
    a.vxorps(3, 3, 3, false);
    b.context("wave.loop %i: steps = N / (4*W)", "proof.terminates(steps = N / (4*W))");
    a.mov_rr64(RAX, RCX);
    a.shr_ri64(RAX, 5);
    b.jcc(Cond::Z, chunk8, false, "jz .chunk8");
    b.align(loop_align, "code.dsb_align: hot loop entry");

    b.bind(loop32);
    const size_t loop_start = b.bytes.size();
    b.context("wave.loop %i: fma_tile4(%acc, load_tile4(A,%i), load_tile4(B,%i))",
              "proof.affine_bounds(%i + 4*W - 1 < N); req proof.align(A|B, 32)");
    a.vmovaps_load(4, Mem{RDX, -1, 1, 0});
    a.vmovaps_load(5, Mem{RDX, -1, 1, 32});
    a.vfmadd231ps(0, 4, RM::m(Mem{R8, -1, 1, 0}));
    a.vfmadd231ps(1, 5, RM::m(Mem{R8, -1, 1, 32}));
    a.vmovaps_load(4, Mem{RDX, -1, 1, 64});
    a.vmovaps_load(5, Mem{RDX, -1, 1, 96});
    a.vfmadd231ps(2, 4, RM::m(Mem{R8, -1, 1, 64}));
    a.vfmadd231ps(3, 5, RM::m(Mem{R8, -1, 1, 96}));
    b.context("wave.loop %i: %i += 4*W", "proof.terminates(steps = N / (4*W))");
    a.grp1_imm8(5, RDX, kStep, true);
    a.grp1_imm8(5, R8, kStep, true);
    a.dec_r(RAX, true);
    b.jcc(Cond::NZ, loop32, true, "jnz .loop32");
    const size_t loop_end = b.bytes.size();

    b.bind(chunk8);
    b.context("wave.loop %j: steps = (N mod 4W) / W", "proof.terminates(steps = (N mod (4*W)) / W)");
    a.mov_rr64(RAX, RCX);
    a.shr_ri64(RAX, 3);
    a.grp1_imm8(4, RAX, 3, false);
    b.jcc(Cond::Z, tail, true, "jz .tail");
    b.bind(loop8);
    b.context("wave.loop %j: %acc[0] = fma(%acc[0], load(A,%j), load(B,%j))", "proof.affine_bounds(%j + W - 1 < N)");
    a.vmovaps_load(4, Mem{RDX, -1, 1, 0});
    a.vfmadd231ps(0, 4, RM::m(Mem{R8, -1, 1, 0}));
    a.grp1_imm8(0, RDX, 32, true);
    a.grp1_imm8(0, R8, 32, true);
    a.dec_r(RAX, false);
    b.jcc(Cond::NZ, loop8, true, "jnz .loop8");

    b.bind(tail);
    b.context("tree_reduce stage 0: %acc[2] += %acc[3]", "ensures |err| <= gamma_f32(ceil_div(N,32)+8) * sum|A*B|");
    a.vaddps(2, 2, 3, true);
    b.context("%m = lane_lt(iota<W>, N mod W)", "proof.affine_bounds(masked(%m, align_down(N,W)+lane) < N)");
    a.grp1_imm8(4, RCX, 7, false);
    b.jcc(Cond::Z, reduce, true, "jz .reduce");
    a.vmovd_from_gp32(4, RCX);
    a.vpbroadcastd(4, 4);
    a.vpcmpgtd(4, 4, RM::m(Mem{R9, -1, 1, abi::kIotaOffset}));
    b.context("masked_load(A|B, align_down(N,W), %m)  [fault-suppressed vmaskmovps]",
              "region<f32,N>: zero bytes read past A[N-1] / B[N-1]");
    a.vmaskmovps_load(5, 4, Mem{RDX, -1, 1, 0});
    a.vmaskmovps_load(3, 4, Mem{R8, -1, 1, 0});
    b.context("%acc[1] = fma(%acc[1], masked A, masked B)", "ensures dot bound (tail term)");
    a.vfmadd231ps(1, 5, RM::r(3));

    b.bind(reduce);
    b.context("tree_reduce(%acc[0..3]) -> f32", "ensures |err| <= gamma_f32(ceil_div(N,32)+8) * sum|A*B|");
    a.vaddps(0, 0, 1, true);
    a.vaddps(0, 0, 2, true);
    a.vextractf128(1, 0, 1);
    a.vaddps(0, 0, 1, false);
    a.vshufps(1, 0, 0, 0x0E, false);
    a.vaddps(0, 0, 1, false);
    a.vshufps(1, 0, 0, 0x01, false);
    a.vaddss(0, 0, 1);

    b.bind(done);
    b.context("return", "proof.hazard_free(vzeroupper_before_ret): no AVX-SSE transition penalty for caller");
    a.vzeroupper();
    a.ret();
    b.finalize();

    CompiledKernel k;
    k.abi = abi::KernelAbi::DotF32;
    k.code = std::move(b.bytes);
    k.provenance = std::move(b.provenance);
    k.hot_loop_offset = loop_start;
    k.hot_loop_bytes = loop_end - loop_start;
    return k;
}

// filter_gt_f32_raw: rcx=N, rdx=A (32B aligned), r8=out, r9=&FilterCtx{thr, rodata} -> rax=count
//   ymm5 = broadcast(thr); r10 = rodata; r11 = out start; r9 = 8-block count.
inline CompiledKernel filter_gt_f32(size_t loop_align) {
    CodeBuffer b;
    Asm a(b);
    auto done = b.new_label(), loop8 = b.new_label(), tail = b.new_label(), finish = b.new_label();
    constexpr uint8_t kCmpGtOq = 0x1E;
    const int32_t lut = abi::kLutOffset;

    b.context("ret 0 when N == 0", "axiom.grounding oracle: spec(0,A,out,thr) == 0 (A, out untouched)");
    a.xor_rr32(RAX, RAX);
    a.test_rr64(RCX, RCX);
    b.jcc(Cond::Z, done, false, "jz .done");
    b.context("broadcast(thr); bind rodata", "abi.reg_graph ctx=>r9 {thr@0, rodata@8}");
    a.vbroadcastss(5, Mem{R9, -1, 1, 0});
    a.mov_r64_mem(R10, Mem{R9, -1, 1, 8});
    a.mov_rr64(R11, R8);
    b.context("wave.loop %i: steps = N / W", "proof.terminates(steps = N / W)");
    a.mov_rr64(R9, RCX);
    a.shr_ri64(R9, 3);
    b.jcc(Cond::Z, tail, false, "jz .tail");
    b.align(loop_align, "code.dsb_align: hot loop entry");

    b.bind(loop8);
    const size_t loop_start = b.bytes.size();
    b.context("wave.loop %i: %m = ctrl.select(cmp_gt_oq(load(A,%i), thr))",
              "proof.affine_bounds(%i + W - 1 < N); ensures result == count(A[i] > thr)");
    a.vmovaps_load(0, Mem{RDX, -1, 1, 0});
    a.vcmpps(1, 0, 5, kCmpGtOq);
    a.vmovmskps(RAX, 1);
    b.context("wave.loop %i: compress(load(A,%i), %m) via 2KB L1D LUT + vpermps",
              "ensures prefix(out, result) == stable_compact(A, A[i] > thr)");
    a.vpmovzxbd(2, Mem{R10, RAX, 8, lut});
    a.vpermps(3, 2, 0);
    b.context("wave.loop %i: store(out, %cnt, ...) unmasked 32B",
              "proof.affine_bounds(%cnt + W - 1 < N) from proof.invariant(%cnt <= %i)");
    a.vmovups_store(Mem{R8, -1, 1, 0}, 3);
    b.context("wave.loop %i: %cnt += popcnt(%m); %i += W", "proof.terminates(steps = N / W)");
    a.popcnt_r32(RAX, RAX);
    a.lea_r64(R8, Mem{R8, RAX, 4, 0});
    a.grp1_imm8(0, RDX, 32, true);
    a.dec_r(R9, true);
    b.jcc(Cond::NZ, loop8, true, "jnz .loop8");
    const size_t loop_end = b.bytes.size();

    b.bind(tail);
    b.context("%r = lane_lt(iota<W>, N mod W)", "proof.affine_bounds(masked(%r, align_down(N,W)+lane) < N)");
    a.grp1_imm8(4, RCX, 7, false);
    b.jcc(Cond::Z, finish, true, "jz .finish");
    a.vmovd_from_gp32(4, RCX);
    a.vpbroadcastd(4, 4);
    a.vpcmpgtd(4, 4, RM::m(Mem{R10, -1, 1, abi::kIotaOffset}));
    b.context("masked_load(A, align_down(N,W), %r)  [fault-suppressed vmaskmovps]",
              "region<f32,N>: zero bytes read past A[N-1]");
    a.vmaskmovps_load(0, 4, Mem{RDX, -1, 1, 0});
    b.context("%m = and(%r, cmp_gt_oq(...))", "ensures result == count(A[i] > thr) (masked lanes excluded)");
    a.vcmpps(1, 0, 5, kCmpGtOq);
    a.vmovmskps(RAX, 1);
    a.vmovmskps(R9, 4);
    a.and_rr32(RAX, R9);
    b.context("compress(masked A, %m)", "ensures prefix(out, result) == stable_compact(A, A[i] > thr)");
    a.vpmovzxbd(2, Mem{R10, RAX, 8, lut});
    a.vpermps(3, 2, 0);
    a.popcnt_r32(RAX, RAX);
    b.context("masked_store(out, %cnt, lane_lt(iota<W>, popcnt(%m)))",
              "proof.affine_bounds(masked(..., %cnt + lane) < N): zero bytes written past out[cnt+k-1]");
    a.vmovd_from_gp32(4, RAX);
    a.vpbroadcastd(4, 4);
    a.vpcmpgtd(4, 4, RM::m(Mem{R10, -1, 1, abi::kIotaOffset}));
    a.vmaskmovps_store(Mem{R8, -1, 1, 0}, 4, 3);
    a.lea_r64(R8, Mem{R8, RAX, 4, 0});

    b.bind(finish);
    b.context("return %cnt", "ensures result == count(i in 0..N: A[i] > thr)");
    a.mov_rr64(RAX, R8);
    a.sub_rr64(RAX, R11);
    a.shr_ri64(RAX, 2);

    b.bind(done);
    b.context("return", "proof.hazard_free(vzeroupper_before_ret)");
    a.vzeroupper();
    a.ret();
    b.finalize();

    CompiledKernel k;
    k.abi = abi::KernelAbi::FilterGtF32;
    k.code = std::move(b.bytes);
    k.provenance = std::move(b.provenance);
    k.hot_loop_offset = loop_start;
    k.hot_loop_bytes = loop_end - loop_start;
    return k;
}

// probe_add_chain: rcx=iters (>0), rdx=addend -> rax. 32 dependent 1-cycle adds per
// iteration: elapsed core cycles == 32 * iters (used by the runtime clock self-monitor).
inline CompiledKernel probe_add_chain() {
    CodeBuffer b;
    Asm a(b);
    auto loop = b.new_label();
    b.context("probe: zero chain", "runtime.thermal_self_monitor");
    a.xor_rr32(RAX, RAX);
    b.align(32, "probe loop entry");
    b.bind(loop);
    const size_t loop_start = b.bytes.size();
    b.context("probe: 32 x dependent add (1 core cycle each)", "runtime.thermal_self_monitor");
    for (int i = 0; i < 32; ++i) a.add_rr64(RAX, RDX);
    a.dec_r(RCX, true);
    b.jcc(Cond::NZ, loop, true, "jnz .loop");
    const size_t loop_end = b.bytes.size();
    b.context("return", "runtime.thermal_self_monitor");
    a.ret();
    b.finalize();
    CompiledKernel k;
    k.unit_name = "probe_add_chain";
    k.template_name = "runtime.probe_add_chain";
    k.abi = abi::KernelAbi::ProbeAddChain;
    k.code = std::move(b.bytes);
    k.provenance = std::move(b.provenance);
    k.hot_loop_offset = loop_start;
    k.hot_loop_bytes = loop_end - loop_start;
    return k;
}

}  // namespace templates

// Selects and instantiates the template named by the IR. The TCB still re-verifies the
// result: a bug or a malicious template here can only cause a rejection, never execution.
inline std::expected<CompiledKernel, std::string> compile_unit(const UnitIR& ir) {
    const Directive* unit = ir.find("unit");
    const Directive* si = ir.find("silicon");
    if (!unit || !si) return std::unexpected(std::string("IR lacks @unit or @silicon"));
    std::string tmpl, reg_graph;
    size_t align = 0;
    for (const Stmt& s : si->body) {
        auto arg_of = [&](std::string_view prefix) -> std::optional<std::string> {
            if (s.head.size() > prefix.size() + 1 && s.head.starts_with(prefix) && s.head.back() == ')') {
                return s.head.substr(prefix.size(), s.head.size() - prefix.size() - 1);
            }
            return std::nullopt;
        };
        if (auto t = arg_of("uop.template(")) tmpl = *t;
        if (auto t = arg_of("code.dsb_align(")) align = (*t == "64") ? 64 : (*t == "32") ? 32 : 0;
        if (s.head.starts_with("abi.reg_graph ")) reg_graph = s.head;
    }
    if (align == 0) return std::unexpected(std::string("code.dsb_align(32|64) missing"));
    // fp.mode must be one the template actually honours: templates never touch MXCSR
    // (ftz_daz=off), and only the dot template reassociates (needs bounded_reassoc).
    std::string fp_mode;
    if (const Directive* ax = ir.find("axiom")) {
        for (const Stmt& s : ax->body) {
            if (s.head.starts_with("fp.mode(")) fp_mode = s.head;
        }
    }
    try {
        CompiledKernel k;
        std::string_view expected_abi;
        if (tmpl == "dot_f32.fma4x8.masked_tail") {
            if (fp_mode != "fp.mode(bounded_reassoc, ftz_daz=off)") {
                return std::unexpected(std::format("template '{}' reassociates and leaves MXCSR untouched: "
                                                   "requires fp.mode(bounded_reassoc, ftz_daz=off), IR has '{}'", tmpl, fp_mode));
            }
            k = templates::dot_f32(align);
            expected_abi = templates::kDotAbi;
        } else if (tmpl == "filter_gt_f32.lut_vpermps.masked_tail") {
            if (fp_mode != "fp.mode(strict_ieee, ftz_daz=off)" && fp_mode != "fp.mode(bounded_reassoc, ftz_daz=off)") {
                return std::unexpected(std::format("template '{}' leaves MXCSR untouched: requires ftz_daz=off, IR has '{}'",
                                                   tmpl, fp_mode));
            }
            k = templates::filter_gt_f32(align);
            expected_abi = templates::kFilterAbi;
        } else {
            return std::unexpected(std::format("unknown uop.template '{}'", tmpl));
        }
        if (reg_graph != expected_abi) {
            return std::unexpected(std::format("abi.reg_graph does not match template '{}':\n  ir:       {}\n  template: {}",
                                               tmpl, reg_graph, expected_abi));
        }
        k.unit_name = unit->header;
        k.template_name = tmpl;
        return k;
    } catch (const std::exception& e) {
        return std::unexpected(std::format("encoder invariant violated: {}", e.what()));
    }
}

}  // namespace jot
