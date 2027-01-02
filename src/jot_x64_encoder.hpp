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
//       filter_gt_f32_raw    (rcx=N, rdx=A, r8=out, r9=&ctx)    -> rax, four lowerings:
//         filter_gt_f32.lut_vpermps.masked_tail          v0.1 baseline (1x 8-float loop)
//         filter_gt_f32.lut_vpermps.c1_unroll2_prefetch  C1: 2x + bounded out-prefetch regimes
//         filter_gt_f32.lut_vpermps.a1_l1d_staging       A1: 4 KiB out-suffix staging + vmovaps flush
//         filter_gt_f32.lut_vpermps.aot_regime           v0.1.1 default: bake-off winner plan
//       probe_add_chain      (rcx=iters, rdx=addend)            -> rax  (runtime clock probe)
//       axpy_f32_aot         (rcx=N, rdx=X, r8=Y, r9=&KernelCtx) -> void  (Phase 2, three AOT cache
//                            regimes incl. vmovntps DRAM streaming; exits through sfence; vzeroupper; ret)
//   * Phase 2.2 primitives: call rel32 (E8) to helper entries, the canonical #DE-free div / idiv
//     guards (div_guarded / idiv_guarded), cqo / cdq, and canonical spill-frame prologue / epilogue
//     plus [rsp + disp] GPR / f32 / f64 / 32B-vector scratch slot moves.
//   * compile_unit(UnitIR): selects the template named by `uop.template(...)` in the
//     @silicon block, checks that the IR's abi.reg_graph matches the template exactly,
//     and honours code.dsb_align(32|64).
#pragma once

#include "jot_ir.hpp"

#include <bit>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <optional>
#include <span>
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
    // Phase 4.7C (PHASE_4_7_SPEC section C3), non-semantic: never part of merkle_root or cert_digest. The .jots line of the
    // statement (Stmt::line; 0: none, e.g. padding and the gate) and its file (source_file_table index, 0: the entry file);
    // for a statement inline_module_calls() copied in, src_line is the call site and inl_line / inl_file_id the callee's line.
    uint32_t src_line = 0;
    uint16_t src_file_id = 0;
    uint16_t inl_file_id = 0;
    uint32_t inl_line = 0;
};

namespace x64 {

enum Gp : uint8_t { RAX = 0, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15 };
// Unsigned conditions (B/AE/BE/A) drive the AOT regime dispatch on N; signed conditions
// (L/GE/LE/G) guard generic @wave loops whose limit may be negative (ub - (step - 1)).
// Phase 2.1 adds O/NO/S/NS/P/NP (setcc / cmovcc on vucomiss/vucomisd flags: PF = unordered).
enum class Cond : uint8_t {
    O = 0x0, NO = 0x1, B = 0x2, AE = 0x3, Z = 0x4, NZ = 0x5, BE = 0x6, A = 0x7,
    S = 0x8, NS = 0x9, P = 0xA, NP = 0xB, L = 0xC, GE = 0xD, LE = 0xE, G = 0xF
};

inline const char* cond_name(Cond c) {
    switch (c) {
        case Cond::O: return "o";
        case Cond::NO: return "no";
        case Cond::S: return "s";
        case Cond::NS: return "ns";
        case Cond::P: return "p";
        case Cond::NP: return "np";
        case Cond::B: return "b";
        case Cond::AE: return "ae";
        case Cond::Z: return "z";
        case Cond::NZ: return "nz";
        case Cond::BE: return "be";
        case Cond::A: return "a";
        case Cond::L: return "l";
        case Cond::GE: return "ge";
        case Cond::LE: return "le";
        case Cond::G: return "g";
    }
    return "?";
}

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
inline constexpr const char* kGp16[16] = {"ax",  "cx",  "dx",   "bx",   "sp",   "bp",   "si",   "di",
                                          "r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w"};
// Byte registers as encoded WITH a REX prefix (4..7 = spl..dil, never ah..bh): the encoder always
// emits REX for byte operands 4..7 so the encoding is unambiguous.
inline constexpr const char* kGp8[16] = {"al",  "cl",  "dl",   "bl",   "spl",  "bpl",  "sil",  "dil",
                                         "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b"};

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

    // Provenance context for the instructions that follow (Phase 4.7C: no source line until context_src()).
    void context(std::string layer2, std::string layer0) {
        l2_ = std::move(layer2);
        l0_ = std::move(layer0);
        src_line_ = inl_line_ = 0;
        src_file_ = inl_file_ = 0;
    }
    void context_src(uint32_t line, uint16_t file, uint32_t inl_line, uint16_t inl_file) {
        src_line_ = line;
        src_file_ = file;
        inl_line_ = inl_line;
        inl_file_ = inl_file;
    }

    // Begins one instruction: records its PC in the provenance map.
    void inst(std::string asm_desc) {
        provenance.push_back(ProvenanceEntry{bytes.size(), l2_, l0_, std::move(asm_desc)});
        ProvenanceEntry& p = provenance.back();
        p.src_line = src_line_;
        p.src_file_id = src_file_;
        p.inl_line = inl_line_;
        p.inl_file_id = inl_file_;
    }

    void u8(uint8_t b) { bytes.push_back(b); }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) u8(uint8_t(v >> (8 * i)));
    }

    // --- encoding primitives ----------------------------------------------------------
    // ModRM + SIB + displacement for `reg` (3 low bits used) and an r/m operand.
    void modrm(uint8_t reg, const x64::RM& rm, int32_t disp8_scale = 1) {
        const uint8_t r3 = uint8_t((reg & 7u) << 3);
        if (!rm.is_mem) {
            u8(uint8_t(0xC0 | r3 | (rm.reg & 7u)));
            return;
        }
        const x64::Mem& m = rm.mem;
        const uint8_t base = m.base & 7u;
        const bool need_sib = m.index >= 0 || base == 4;
        uint8_t mod = 0;
        int32_t d8 = 0;
        if (m.disp != 0 || base == 5) {
            if (disp8_scale > 0 && (m.disp % disp8_scale) == 0 && (m.disp / disp8_scale) >= -128 &&
                (m.disp / disp8_scale) <= 127) {
                mod = 1;
                d8 = m.disp / disp8_scale;
            } else {
                mod = 2;
            }
        }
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
        if (mod == 1) u8(uint8_t(int8_t(d8)));
        if (mod == 2) u32(uint32_t(m.disp));
    }

    // VSIB ModRM + SIB + displacement: SIB.index names VECTOR register `vsib_vec_idx` (index
    // 100b is ymm4 -- unlike modrm(), where it would mean "no index"). The base must be a GPR;
    // the no-base [disp32] form is never produced (and rejected by the TCB).
    void modrm_vsib(uint8_t reg, uint8_t base_gpr, uint8_t vsib_vec_idx, uint8_t scale, int32_t disp) {
        uint8_t ss = 0;
        switch (scale) {
            case 1: ss = 0; break;
            case 2: ss = 1; break;
            case 4: ss = 2; break;
            case 8: ss = 3; break;
            default: throw std::logic_error("invalid VSIB scale");
        }
        const uint8_t base = base_gpr & 7u;
        uint8_t mod = 0;
        if (disp != 0 || base == 5) mod = (disp >= -128 && disp <= 127) ? 1 : 2;
        u8(uint8_t((mod << 6) | ((reg & 7u) << 3) | 4u));
        u8(uint8_t((ss << 6) | ((vsib_vec_idx & 7u) << 3) | base));
        if (mod == 1) u8(uint8_t(int8_t(disp)));
        if (mod == 2) u32(uint32_t(disp));
    }

    // VEX3 + VSIB operand (gathers live in map 0F38, so VEX2 is never applicable).
    void vex_vsib(uint8_t map, uint8_t pp, bool w, bool l, uint8_t opcode, uint8_t reg, uint8_t vvvv, uint8_t base_gpr,
                  uint8_t vsib_vec_idx, uint8_t scale, int32_t disp) {
        const uint8_t R = (reg >> 3) & 1u, X = (vsib_vec_idx >> 3) & 1u, B = (base_gpr >> 3) & 1u;
        u8(0xC4);
        u8(uint8_t(((R ^ 1u) << 7) | ((X ^ 1u) << 6) | ((B ^ 1u) << 5) | (map & 0x1Fu)));
        u8(uint8_t((w ? 0x80u : 0u) | (((~vvvv) & 15u) << 3) | (l ? 4u : 0u) | (pp & 3u)));
        u8(opcode);
        modrm_vsib(reg, base_gpr, vsib_vec_idx, scale, disp);
    }

    // Backward branches pick rel8 when the (already bound) target is in range; forward
    // branches always use rel32 (their distance is unknown at emission time).
    void jcc_auto(x64::Cond c, Label target, std::string desc) {
        const int64_t t = labels_.at(size_t(target.id));
        jcc(c, target, t >= 0 && static_cast<int64_t>(bytes.size()) + 2 - t <= 128, std::move(desc));
    }
    void jmp_auto(Label target, std::string desc) {
        const int64_t t = labels_.at(size_t(target.id));
        jmp(target, t >= 0 && static_cast<int64_t>(bytes.size()) + 2 - t <= 128, std::move(desc));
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

    // v0.5.4 (M-3): Audited AVX-512F 512-bit EVEX instruction (ZMM0..ZMM15, unmasked k0, no SAE/broadcast).
    // P0: [R X B R'=1 0 0 mm(1:0)], P1: [W vvvv(3:0) 1 pp(1:0)], P2: 0x48 (z=0, L'L=10 [512b], b=0, V'=1, aaa=000).
    static int32_t evex_disp8_scale(uint8_t map, uint8_t pp, bool w, uint8_t opcode) noexcept {
        if (map == 2 && pp == 1 && opcode == 0x18 && !w) return 4;   // vbroadcastss zmm, m32 (Tuple1 Scalar 32b)
        if (map == 2 && pp == 1 && opcode == 0x19 && w) return 8;    // vbroadcastsd zmm, m64 (Tuple1 Scalar 64b)
        if (map == 3 && pp == 1 && opcode == 0x1B && w) return 32;   // vextractf64x4 m256, zmm, imm8 (Tuple4)
        return 64;                                                    // Full Vector (512b)
    }

    void evex(uint8_t map, uint8_t pp, bool w, uint8_t opcode, uint8_t reg, uint8_t vvvv, const x64::RM& rm,
              std::optional<uint8_t> imm = std::nullopt) {
        if (reg >= 16 || vvvv >= 16 || (!rm.is_mem && rm.reg >= 16)) {
            throw std::logic_error("EVEX subset restricts registers to zmm0..zmm15");
        }
        const uint8_t R = (reg >> 3) & 1u;
        const uint8_t X = (rm.is_mem && rm.mem.index >= 0) ? uint8_t((rm.mem.index >> 3) & 1) : uint8_t(0);
        const uint8_t B = rm.is_mem ? uint8_t((rm.mem.base >> 3) & 1u) : uint8_t((rm.reg >> 3) & 1u);
        u8(0x62);
        u8(uint8_t(((R ^ 1u) << 7) | ((X ^ 1u) << 6) | ((B ^ 1u) << 5) | 0x10u | (map & 3u)));
        u8(uint8_t((w ? 0x80u : 0u) | (((~vvvv) & 15u) << 3) | 0x04u | (pp & 3u)));
        u8(0x48);  // z=0, L'L=10 (512-bit ZMM), b=0, V'=1, aaa=000
        u8(opcode);
        modrm(reg, rm, evex_disp8_scale(map, pp, w, opcode));
        if (imm) u8(*imm);
    }

    // Legacy-encoded instruction with optional mandatory prefix and REX. force_rex emits a bare
    // REX (0x40) as well, so byte-register operands 4..7 name spl..dil instead of ah..bh.
    void legacy(std::optional<uint8_t> prefix, bool w, std::initializer_list<uint8_t> opcode, uint8_t reg,
                const x64::RM& rm, bool force_rex = false) {
        if (prefix) u8(*prefix);
        const uint8_t R = (reg >> 3) & 1u;
        const uint8_t X = (rm.is_mem && rm.mem.index >= 0) ? uint8_t((rm.mem.index >> 3) & 1) : uint8_t(0);
        const uint8_t B = rm.is_mem ? uint8_t((rm.mem.base >> 3) & 1u) : uint8_t((rm.reg >> 3) & 1u);
        const uint8_t rex = uint8_t(0x40u | (w ? 8u : 0u) | (R << 2) | (X << 1) | B);
        if (rex != 0x40 || force_rex) u8(rex);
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

    // Unconditional relative jump: EB cb (short) / E9 cd (near).
    void jmp(Label target, bool short_form, std::string desc) {
        inst(std::move(desc));
        u8(short_form ? 0xEB : 0xE9);
        add_fixup(target, short_form ? 1 : 4);
    }

    // Phase 2.2 direct call: E8 cd (canonical 5-byte form) to a label bound at a helper function entry.
    void call(Label target, std::string desc) {
        inst(std::move(desc));
        u8(0xE8);
        add_fixup(target, 4);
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
    uint32_t src_line_ = 0, inl_line_ = 0;
    uint16_t src_file_ = 0, inl_file_ = 0;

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
    void vmovaps_store(Mem m, uint8_t s) {  // VEX.256.0F 29 /r (32B-aligned store, #GP otherwise)
        b_.inst(std::format("vmovaps {}, ymm{}", x64::mem_text(m), s));
        b_.vex(1, 0, false, true, 0x29, s, 0, RM::m(m));
    }
    void vmovntps_store(Mem m, uint8_t s) {  // VEX.256.0F 2B /r (32B-aligned non-temporal store, #GP otherwise)
        b_.inst(std::format("vmovntps {}, ymm{}", x64::mem_text(m), s));
        b_.vex(1, 0, false, true, 0x2B, s, 0, RM::m(m));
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
    void vmovq_from_gp64(uint8_t xmm, uint8_t gp) {  // VEX.128.66.0F.W1 6E /r
        b_.inst(std::format("vmovq xmm{}, {}", xmm, x64::kGp64[gp]));
        b_.vex(1, 1, true, false, 0x6E, xmm, 0, RM::r(gp));
    }
    void vmovq_to_gp64(uint8_t gp, uint8_t xmm) {  // VEX.128.66.0F.W1 7E /r
        b_.inst(std::format("vmovq {}, xmm{}", x64::kGp64[gp], xmm));
        b_.vex(1, 1, true, false, 0x7E, xmm, 0, RM::r(gp));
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

    // ---- Phase 1 generic @wave lowering helpers ------------------------------------------
    static std::string rm_text(const RM& r, bool l) { return r.is_mem ? x64::mem_text(r.mem) : x64::vname(r.reg, l); }

    // Packed single binary op (map 0F, pp none): vaddps 58, vmulps 59, vsubps 5C, vminps 5D, vmaxps 5F.
    void vps_op(const char* name, uint8_t opcode, uint8_t d, uint8_t a, RM c, bool l) {
        b_.inst(std::format("{} {}, {}, {}", name, x64::vname(d, l), x64::vname(a, l), rm_text(c, l)));
        b_.vex(1, 0, false, l, opcode, d, a, c);
    }
    void vaddps(uint8_t d, uint8_t a, RM c, bool l) { vps_op("vaddps", 0x58, d, a, c, l); }
    void vmulps(uint8_t d, uint8_t a, RM c, bool l) { vps_op("vmulps", 0x59, d, a, c, l); }
    void vsubps(uint8_t d, uint8_t a, RM c, bool l) { vps_op("vsubps", 0x5C, d, a, c, l); }
    void vminps(uint8_t d, uint8_t a, RM c, bool l) { vps_op("vminps", 0x5D, d, a, c, l); }
    void vmaxps(uint8_t d, uint8_t a, RM c, bool l) { vps_op("vmaxps", 0x5F, d, a, c, l); }
    // Scalar single binary op (map 0F, pp F3): vaddss 58, vmulss 59, vsubss 5C, vminss 5D, vmaxss 5F.
    void vss_op(const char* name, uint8_t opcode, uint8_t d, uint8_t a, RM c) {
        b_.inst(std::format("{} xmm{}, xmm{}, {}", name, d, a, c.is_mem ? "dword " + x64::mem_text(c.mem) : x64::vname(c.reg, false)));
        b_.vex(1, 2, false, false, opcode, d, a, c);
    }
    // vfmadd231ps/ss: acc = a * src3 + acc (one rounding).
    void vfmadd231(uint8_t acc, uint8_t a, RM src3, bool packed, bool l) {
        b_.inst(std::format("{} {}, {}, {}", packed ? "vfmadd231ps" : "vfmadd231ss", x64::vname(acc, l), x64::vname(a, l),
                            rm_text(src3, l)));
        b_.vex(2, 1, false, packed && l, uint8_t(packed ? 0xB8 : 0xB9), acc, a, src3);
    }
    void vmovups_load(uint8_t d, Mem m, bool l = true) {  // VEX.256.0F 10 /r (no alignment requirement)
        b_.inst(std::format("vmovups {}, {}", x64::vname(d, l), x64::mem_text(m)));
        b_.vex(1, 0, false, l, 0x10, d, 0, RM::m(m));
    }
    void vmovdqu_load(uint8_t d, Mem m) {  // VEX.256.F3.0F 6F /r
        b_.inst(std::format("vmovdqu ymm{}, {}", d, x64::mem_text(m)));
        b_.vex(1, 2, false, true, 0x6F, d, 0, RM::m(m));
    }
    void vmovaps_rr(uint8_t d, uint8_t s, bool l) {  // register copy (move elimination)
        b_.inst(std::format("vmovaps {}, {}", x64::vname(d, l), x64::vname(s, l)));
        b_.vex(1, 0, false, l, 0x28, d, 0, RM::r(s));
    }
    void vmovss_load(uint8_t d, Mem m) {  // VEX.LIG.F3.0F 10 /r (vvvv = 1111b), zeroes bits 32..255
        b_.inst(std::format("vmovss xmm{}, dword {}", d, x64::mem_text(m)));
        b_.vex(1, 2, false, false, 0x10, d, 0, RM::m(m));
    }
    void vmovss_store(Mem m, uint8_t s) {  // VEX.LIG.F3.0F 11 /r (vvvv = 1111b)
        b_.inst(std::format("vmovss dword {}, xmm{}", x64::mem_text(m), s));
        b_.vex(1, 2, false, false, 0x11, s, 0, RM::m(m));
    }
    void vbroadcastss_rr(uint8_t d, uint8_t s) {  // AVX2 VEX.256.66.0F38.W0 18 /r (register source)
        b_.inst(std::format("vbroadcastss ymm{}, xmm{}", d, s));
        b_.vex(2, 1, false, true, 0x18, d, 0, RM::r(s));
    }
    void vpcmpeqd(uint8_t d, uint8_t a, uint8_t c) {  // vpcmpeqd d, d, d == all-ones idiom
        b_.inst(std::format("vpcmpeqd ymm{}, ymm{}, ymm{}", d, a, c));
        b_.vex(1, 1, false, true, 0x76, d, a, RM::r(c));
    }
    void vpcmpeqd_allones(uint8_t d) { vpcmpeqd(d, d, d); }
    void vpmaskmovd_load(uint8_t d, uint8_t mask, Mem m) {  // VEX.256.66.0F38.W0 8C /r (fault-suppressed)
        b_.inst(std::format("vpmaskmovd ymm{}, ymm{}, {}", d, mask, x64::mem_text(m)));
        b_.vex(2, 1, false, true, 0x8C, d, mask, RM::m(m));
    }
    void vblendvps(uint8_t d, uint8_t a, RM c, uint8_t mask) {  // d = mask ? c : a
        b_.inst(std::format("vblendvps ymm{}, ymm{}, {}, ymm{}", d, a, rm_text(c, true), mask));
        b_.vex(3, 1, false, true, 0x4A, d, a, c, uint8_t(mask << 4));
    }
    // vgatherdps dst, [base + vidx*scale + disp], mask  (VEX.128/256.66.0F38.W0 92 /r).
    // Hardware: dst, mask and vidx must be pairwise distinct (#UD); mask is zeroed on completion.
    void vgatherdps(uint8_t dst, uint8_t base_gpr, uint8_t vsib_idx, uint8_t scale, int32_t disp, uint8_t mask, bool l) {
        if (dst == mask || dst == vsib_idx || mask == vsib_idx) throw std::logic_error("vgatherdps: dst/mask/index must differ");
        std::string addr = std::format("[{}+{}*{}", x64::kGp64[base_gpr], x64::vname(vsib_idx, l), scale);
        if (disp > 0) addr += std::format("+0x{:x}", disp);
        if (disp < 0) addr += std::format("-0x{:x}", -int64_t(disp));
        b_.inst(std::format("vgatherdps {}, {}], {}", x64::vname(dst, l), addr, x64::vname(mask, l)));
        b_.vex_vsib(2, 1, false, l, 0x92, dst, mask, base_gpr, vsib_idx, scale, disp);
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
    // Group-1 with imm32 (81 /digit id; sign-extended to 64 bits when w64).
    void grp1_imm32(uint8_t digit, uint8_t d, int32_t imm, bool w64) {
        static constexpr const char* kN[8] = {"add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"};
        b_.inst(std::format("{} {}, {}", kN[digit], w64 ? x64::kGp64[d] : x64::kGp32[d], imm));
        b_.legacy(std::nullopt, w64, {0x81}, digit, RM::r(d));
        b_.u32(uint32_t(imm));
    }
    void mov_r32_imm32(uint8_t d, uint32_t imm) {  // B8+rd id (zero-extends into the 64-bit register)
        b_.inst(std::format("mov {}, {}", x64::kGp32[d], imm));
        if (d >= 8) b_.u8(0x41);
        b_.u8(uint8_t(0xB8 + (d & 7)));
        b_.u32(imm);
    }
    void test_ri32(uint8_t d, uint32_t imm) {  // F7 /0 id
        b_.inst(std::format("test {}, {}", x64::kGp32[d], imm));
        b_.legacy(std::nullopt, false, {0xF7}, 0, RM::r(d));
        b_.u32(imm);
    }
    void prefetcht0(Mem m) {  // 0F 18 /1 (hint: never faults, never writes)
        b_.inst(std::format("prefetcht0 {}", x64::mem_text(m)));
        b_.legacy(std::nullopt, false, {0x0F, 0x18}, 1, RM::m(m));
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
    void sfence() {  // 0F AE F8: orders every earlier (incl. non-temporal) store before later stores
        b_.inst("sfence");
        b_.u8(0x0F);
        b_.u8(0xAE);
        b_.u8(0xF8);
    }

    // ---- Phase 1 generic @wave lowering helpers (GPR) ---------------------------------------
    void mov_r32_mem(uint8_t d, Mem m) {  // 8B /r: zero-extends the dword into the 64-bit register
        b_.inst(std::format("mov {}, dword {}", x64::kGp32[d], x64::mem_text(m)));
        b_.legacy(std::nullopt, false, {0x8B}, d, RM::m(m));
    }
    void mov_mem_r(Mem m, uint8_t s, bool w64) {  // 89 /r store
        b_.inst(std::format("mov {} {}, {}", w64 ? "qword" : "dword", x64::mem_text(m), w64 ? x64::kGp64[s] : x64::kGp32[s]));
        b_.legacy(std::nullopt, w64, {0x89}, s, RM::m(m));
    }
    void mov_r64_imm64(uint8_t d, uint64_t imm) {  // REX.W B8+rd io
        b_.inst(std::format("mov {}, 0x{:x}", x64::kGp64[d], imm));
        b_.u8(uint8_t(0x48 | ((d >> 3) & 1u)));
        b_.u8(uint8_t(0xB8 + (d & 7)));
        for (int i = 0; i < 8; ++i) b_.u8(uint8_t(imm >> (8 * i)));
    }
    void mov_r64_simm32(uint8_t d, int32_t imm) {  // REX.W C7 /0 id (sign-extended: 3 bytes shorter than mov r64, imm64)
        b_.inst(std::format("mov {}, {}", x64::kGp64[d], imm));
        b_.legacy(std::nullopt, true, {0xC7}, 0, RM::r(d));
        b_.u32(uint32_t(imm));
    }
    void cmp_mem_r64(Mem m, uint8_t s) {  // REX.W 39 /r
        b_.inst(std::format("cmp qword {}, {}", x64::mem_text(m), x64::kGp64[s]));
        b_.legacy(std::nullopt, true, {0x39}, s, RM::m(m));
    }
    void cmp_r64_mem(uint8_t a, Mem m) {  // REX.W 3B /r
        b_.inst(std::format("cmp {}, qword {}", x64::kGp64[a], x64::mem_text(m)));
        b_.legacy(std::nullopt, true, {0x3B}, a, RM::m(m));
    }
    void alu_rr(uint8_t opc, const char* name, uint8_t d, uint8_t s, bool w64) {
        b_.inst(std::format("{} {}, {}", name, w64 ? x64::kGp64[d] : x64::kGp32[d], w64 ? x64::kGp64[s] : x64::kGp32[s]));
        b_.legacy(std::nullopt, w64, {opc}, s, RM::r(d));
    }
    void add_rr32(uint8_t d, uint8_t s) { alu_rr(0x01, "add", d, s, false); }
    void sub_rr32(uint8_t d, uint8_t s) { alu_rr(0x29, "sub", d, s, false); }
    void cmp_rr64(uint8_t a, uint8_t c) { alu_rr(0x39, "cmp", a, c, true); }
    void cmp_rr32(uint8_t a, uint8_t c) { alu_rr(0x39, "cmp", a, c, false); }
    void shl_ri64(uint8_t d, uint8_t imm) {
        b_.inst(std::format("shl {}, {}", x64::kGp64[d], imm));
        b_.legacy(std::nullopt, true, {0xC1}, 4, RM::r(d));
        b_.u8(imm);
    }
    void inc_r(uint8_t d, bool w64) {
        b_.inst(std::format("inc {}", w64 ? x64::kGp64[d] : x64::kGp32[d]));
        b_.legacy(std::nullopt, w64, {0xFF}, 0, RM::r(d));
    }
    // Group-1 op with the shortest immediate form (imm8 sign-extended, else imm32).
    void grp1_imm(uint8_t digit, uint8_t d, int64_t imm, bool w64) {
        if (imm >= -128 && imm <= 127) grp1_imm8(digit, d, int8_t(imm), w64);
        else if (imm >= INT32_MIN && imm <= INT32_MAX) grp1_imm32(digit, d, int32_t(imm), w64);
        else throw std::logic_error("group-1 immediate exceeds imm32");
    }

    // ---- Phase 1.2 canonical structured frame (abi.spill_frame) --------------------------
    void push_r64(uint8_t r) {  // 50+r / 41 50+r
        b_.inst(std::format("push {}", x64::kGp64[r]));
        if (r >= 8) b_.u8(0x41);
        b_.u8(uint8_t(0x50 + (r & 7)));
    }
    void pop_r64(uint8_t r) {  // 58+r / 41 58+r
        b_.inst(std::format("pop {}", x64::kGp64[r]));
        if (r >= 8) b_.u8(0x41);
        b_.u8(uint8_t(0x58 + (r & 7)));
    }
    void sub_rsp_imm(uint32_t bytes) { grp1_imm(5, x64::RSP, int64_t(bytes), true); }  // 48 83 EC ib | 48 81 EC id
    void add_rsp_imm(uint32_t bytes) { grp1_imm(0, x64::RSP, int64_t(bytes), true); }  // 48 83 C4 ib | 48 81 C4 id
    void vmovaps_store_xmm128(Mem m, uint8_t s) {  // VEX.128.0F 29 /r (16B-aligned store)
        b_.inst(std::format("vmovaps {}, xmm{}", x64::mem_text(m), s));
        b_.vex(1, 0, false, false, 0x29, s, 0, RM::m(m));
    }
    void vmovaps_load_xmm128(uint8_t d, Mem m) {  // VEX.128.0F 28 /r (16B-aligned load, zeroes bits 255:128)
        b_.inst(std::format("vmovaps xmm{}, {}", d, x64::mem_text(m)));
        b_.vex(1, 0, false, false, 0x28, d, 0, RM::m(m));
    }
    void test_r64_imm32(uint8_t d, int32_t imm) {  // REX.W F7 /0 id
        b_.inst(std::format("test {}, {}", x64::kGp64[d], imm));
        b_.legacy(std::nullopt, true, {0xF7}, 0, RM::r(d));
        b_.u32(uint32_t(imm));
    }

    // =====================================================================================
    // Phase 2.1 primitives (PHASE_2_1_SPEC 2.1). Every provenance string starts with the exact
    // mnemonic the Minimal TCB decoder assigns (setcc / cmovcc carry the condition after ';').
    // =====================================================================================
    static std::string rm_text_w(const RM& r, bool l, const char* width) {
        return r.is_mem ? std::format("{} {}", width, x64::mem_text(r.mem)) : x64::vname(r.reg, l);
    }
    static std::string gp_text(const RM& r, bool w64, const char* mw) {
        return r.is_mem ? std::format("{} {}", mw, x64::mem_text(r.mem)) : (w64 ? x64::kGp64[r.reg] : x64::kGp32[r.reg]);
    }

    // ---- f64 / f32 moves ------------------------------------------------------------------
    void vmovapd_load(uint8_t d, Mem m, bool l = true) {  // VEX.66.0F 28 /r (aligned: #GP otherwise)
        b_.inst(std::format("vmovapd {}, {}", x64::vname(d, l), x64::mem_text(m)));
        b_.vex(1, 1, false, l, 0x28, d, 0, RM::m(m));
    }
    void vmovapd_store(Mem m, uint8_t s, bool l = true) {  // VEX.66.0F 29 /r
        b_.inst(std::format("vmovapd {}, {}", x64::mem_text(m), x64::vname(s, l)));
        b_.vex(1, 1, false, l, 0x29, s, 0, RM::m(m));
    }
    void vmovupd_load(uint8_t d, Mem m, bool l = true) {  // VEX.66.0F 10 /r
        b_.inst(std::format("vmovupd {}, {}", x64::vname(d, l), x64::mem_text(m)));
        b_.vex(1, 1, false, l, 0x10, d, 0, RM::m(m));
    }
    void vmovupd_store(Mem m, uint8_t s, bool l = true) {  // VEX.66.0F 11 /r
        b_.inst(std::format("vmovupd {}, {}", x64::mem_text(m), x64::vname(s, l)));
        b_.vex(1, 1, false, l, 0x11, s, 0, RM::m(m));
    }
    void vmovsd_load(uint8_t d, Mem m) {  // VEX.LIG.F2.0F 10 /r (vvvv = 1111b), zeroes bits 64..255
        b_.inst(std::format("vmovsd xmm{}, qword {}", d, x64::mem_text(m)));
        b_.vex(1, 3, false, false, 0x10, d, 0, RM::m(m));
    }
    void vmovsd_store(Mem m, uint8_t s) {  // VEX.LIG.F2.0F 11 /r (vvvv = 1111b), writes 8 bytes
        b_.inst(std::format("vmovsd qword {}, xmm{}", x64::mem_text(m), s));
        b_.vex(1, 3, false, false, 0x11, s, 0, RM::m(m));
    }
    void vmovsd_rr(uint8_t d, uint8_t a, uint8_t c) {  // d = {c[63:0], a[127:64]}
        b_.inst(std::format("vmovsd xmm{}, xmm{}, xmm{}", d, a, c));
        b_.vex(1, 3, false, false, 0x10, d, a, RM::r(c));
    }
    void vmovss_rr(uint8_t d, uint8_t a, uint8_t c) {  // d = {c[31:0], a[127:32]}
        b_.inst(std::format("vmovss xmm{}, xmm{}, xmm{}", d, a, c));
        b_.vex(1, 2, false, false, 0x10, d, a, RM::r(c));
    }

    // ---- packed / scalar FP arithmetic --------------------------------------------------
    // Packed double binary op (map 0F, pp 66).
    void vpd_op(const char* name, uint8_t opcode, uint8_t d, uint8_t a, RM c, bool l) {
        b_.inst(std::format("{} {}, {}, {}", name, x64::vname(d, l), x64::vname(a, l), rm_text(c, l)));
        b_.vex(1, 1, false, l, opcode, d, a, c);
    }
    // Scalar double binary op (map 0F, pp F2, L=0).
    void vsd_op(const char* name, uint8_t opcode, uint8_t d, uint8_t a, RM c) {
        b_.inst(std::format("{} xmm{}, xmm{}, {}", name, d, a, rm_text_w(c, false, "qword")));
        b_.vex(1, 3, false, false, opcode, d, a, c);
    }
    void vaddpd(uint8_t d, uint8_t a, RM c, bool l) { vpd_op("vaddpd", 0x58, d, a, c, l); }
    void vsubpd(uint8_t d, uint8_t a, RM c, bool l) { vpd_op("vsubpd", 0x5C, d, a, c, l); }
    void vmulpd(uint8_t d, uint8_t a, RM c, bool l) { vpd_op("vmulpd", 0x59, d, a, c, l); }
    void vdivpd(uint8_t d, uint8_t a, RM c, bool l) { vpd_op("vdivpd", 0x5E, d, a, c, l); }
    void vminpd(uint8_t d, uint8_t a, RM c, bool l) { vpd_op("vminpd", 0x5D, d, a, c, l); }
    void vmaxpd(uint8_t d, uint8_t a, RM c, bool l) { vpd_op("vmaxpd", 0x5F, d, a, c, l); }
    void vxorpd(uint8_t d, uint8_t a, RM c, bool l) { vpd_op("vxorpd", 0x57, d, a, c, l); }
    void vandpd(uint8_t d, uint8_t a, RM c, bool l) { vpd_op("vandpd", 0x54, d, a, c, l); }
    void vandnpd(uint8_t d, uint8_t a, RM c, bool l) { vpd_op("vandnpd", 0x55, d, a, c, l); }
    void vhaddpd(uint8_t d, uint8_t a, RM c, bool l) { vpd_op("vhaddpd", 0x7C, d, a, c, l); }
    void vaddsd(uint8_t d, uint8_t a, RM c) { vsd_op("vaddsd", 0x58, d, a, c); }
    void vsubsd(uint8_t d, uint8_t a, RM c) { vsd_op("vsubsd", 0x5C, d, a, c); }
    void vmulsd(uint8_t d, uint8_t a, RM c) { vsd_op("vmulsd", 0x59, d, a, c); }
    void vdivsd(uint8_t d, uint8_t a, RM c) { vsd_op("vdivsd", 0x5E, d, a, c); }
    void vminsd(uint8_t d, uint8_t a, RM c) { vsd_op("vminsd", 0x5D, d, a, c); }
    void vmaxsd(uint8_t d, uint8_t a, RM c) { vsd_op("vmaxsd", 0x5F, d, a, c); }
    void vsqrtsd(uint8_t d, uint8_t a, RM c) { vsd_op("vsqrtsd", 0x51, d, a, c); }  // d = {sqrt(c[63:0]), a[127:64]}
    void vsubss(uint8_t d, uint8_t a, RM c) { vss_op("vsubss", 0x5C, d, a, c); }
    void vmulss(uint8_t d, uint8_t a, RM c) { vss_op("vmulss", 0x59, d, a, c); }
    void vdivss(uint8_t d, uint8_t a, RM c) { vss_op("vdivss", 0x5E, d, a, c); }
    void vminss(uint8_t d, uint8_t a, RM c) { vss_op("vminss", 0x5D, d, a, c); }
    void vmaxss(uint8_t d, uint8_t a, RM c) { vss_op("vmaxss", 0x5F, d, a, c); }
    void vsqrtss(uint8_t d, uint8_t a, RM c) { vss_op("vsqrtss", 0x51, d, a, c); }
    void vdivps(uint8_t d, uint8_t a, RM c, bool l) { vps_op("vdivps", 0x5E, d, a, c, l); }
    void vsqrtps(uint8_t d, RM c, bool l) {  // VEX.0F 51 /r (vvvv = 1111b)
        b_.inst(std::format("vsqrtps {}, {}", x64::vname(d, l), rm_text(c, l)));
        b_.vex(1, 0, false, l, 0x51, d, 0, c);
    }
    void vsqrtpd(uint8_t d, RM c, bool l) {  // VEX.66.0F 51 /r (vvvv = 1111b)
        b_.inst(std::format("vsqrtpd {}, {}", x64::vname(d, l), rm_text(c, l)));
        b_.vex(1, 1, false, l, 0x51, d, 0, c);
    }
    void vblendvpd(uint8_t d, uint8_t a, RM c, uint8_t mask, bool l = true) {  // d = mask(MSB/lane) ? c : a
        b_.inst(std::format("vblendvpd {}, {}, {}, {}", x64::vname(d, l), x64::vname(a, l), rm_text(c, l), x64::vname(mask, l)));
        b_.vex(3, 1, false, l, 0x4B, d, a, c, uint8_t(mask << 4));
    }
    void vfmadd231pd(uint8_t acc, uint8_t a, RM src3, bool l = true) {  // VEX.66.0F38.W1 B8: acc = a * src3 + acc
        b_.inst(std::format("vfmadd231pd {}, {}, {}", x64::vname(acc, l), x64::vname(a, l), rm_text(src3, l)));
        b_.vex(2, 1, true, l, 0xB8, acc, a, src3);
    }
    void vfmadd231sd(uint8_t acc, uint8_t a, RM src3) {  // VEX.LIG.66.0F38.W1 B9
        b_.inst(std::format("vfmadd231sd xmm{}, xmm{}, {}", acc, a, rm_text_w(src3, false, "qword")));
        b_.vex(2, 1, true, false, 0xB9, acc, a, src3);
    }

    // ---- v0.5.4 (M-3): AVX-512F 512-bit ZMM emitters (EVEX, zmm0..zmm15, unmasked) ------
    static std::string zname(uint8_t r) { return std::format("zmm{}", r); }
    static std::string rm_text_z(const RM& r) { return r.is_mem ? x64::mem_text(r.mem) : zname(r.reg); }

    void vmovups_load_z(uint8_t d, Mem m) {
        b_.inst(std::format("vmovups {}, {}", zname(d), x64::mem_text(m)));
        b_.evex(1, 0, false, 0x10, d, 0, RM::m(m));
    }
    void vmovups_store_z(Mem m, uint8_t s) {
        b_.inst(std::format("vmovups {}, {}", x64::mem_text(m), zname(s)));
        b_.evex(1, 0, false, 0x11, s, 0, RM::m(m));
    }
    void vmovupd_load_z(uint8_t d, Mem m) {
        b_.inst(std::format("vmovupd {}, {}", zname(d), x64::mem_text(m)));
        b_.evex(1, 1, true, 0x10, d, 0, RM::m(m));
    }
    void vmovupd_store_z(Mem m, uint8_t s) {
        b_.inst(std::format("vmovupd {}, {}", x64::mem_text(m), zname(s)));
        b_.evex(1, 1, true, 0x11, s, 0, RM::m(m));
    }
    void vmovaps_rr_z(uint8_t d, uint8_t s) {
        b_.inst(std::format("vmovaps {}, {}", zname(d), zname(s)));
        b_.evex(1, 0, false, 0x28, d, 0, RM::r(s));
    }
    void vpxord_zero_z(uint8_t d) {
        b_.inst(std::format("vpxord {}, {}, {}", zname(d), zname(d), zname(d)));
        b_.evex(1, 1, false, 0xEF, d, d, RM::r(d));
    }
    void vbroadcastss_z(uint8_t d, RM src) {
        b_.inst(std::format("vbroadcastss {}, {}", zname(d), src.is_mem ? "dword " + x64::mem_text(src.mem) : x64::vname(src.reg, false)));
        b_.evex(2, 1, false, 0x18, d, 0, src);
    }
    void vbroadcastsd_z(uint8_t d, RM src) {
        b_.inst(std::format("vbroadcastsd {}, {}", zname(d), src.is_mem ? "qword " + x64::mem_text(src.mem) : x64::vname(src.reg, false)));
        b_.evex(2, 1, true, 0x19, d, 0, src);
    }
    void vps_op_z(const char* name, uint8_t opcode, uint8_t d, uint8_t a, RM c) {
        b_.inst(std::format("{} {}, {}, {}", name, zname(d), zname(a), rm_text_z(c)));
        b_.evex(1, 0, false, opcode, d, a, c);
    }
    void vpd_op_z(const char* name, uint8_t opcode, uint8_t d, uint8_t a, RM c) {
        b_.inst(std::format("{} {}, {}, {}", name, zname(d), zname(a), rm_text_z(c)));
        b_.evex(1, 1, true, opcode, d, a, c);
    }
    void vsqrtps_z(uint8_t d, RM c) {
        b_.inst(std::format("vsqrtps {}, {}", zname(d), rm_text_z(c)));
        b_.evex(1, 0, false, 0x51, d, 0, c);
    }
    void vsqrtpd_z(uint8_t d, RM c) {
        b_.inst(std::format("vsqrtpd {}, {}", zname(d), rm_text_z(c)));
        b_.evex(1, 1, true, 0x51, d, 0, c);
    }
    void vfmadd231ps_z(uint8_t acc, uint8_t a, RM src3) {
        b_.inst(std::format("vfmadd231ps {}, {}, {}", zname(acc), zname(a), rm_text_z(src3)));
        b_.evex(2, 1, false, 0xB8, acc, a, src3);
    }
    void vfmadd231pd_z(uint8_t acc, uint8_t a, RM src3) {
        b_.inst(std::format("vfmadd231pd {}, {}, {}", zname(acc), zname(a), rm_text_z(src3)));
        b_.evex(2, 1, true, 0xB8, acc, a, src3);
    }
    void vextractf64x4(uint8_t dst_ymm, uint8_t src_zmm, uint8_t imm) {
        b_.inst(std::format("vextractf64x4 ymm{}, {}, {}", dst_ymm, zname(src_zmm), imm));
        b_.evex(3, 1, true, 0x1B, src_zmm, 0, RM::r(dst_ymm), imm);
    }
    void vmovups_load_rsp_z(uint8_t d, int32_t disp) { vmovups_load_z(d, rsp_mem(disp)); }
    void vmovups_store_rsp_z(int32_t disp, uint8_t s) { vmovups_store_z(rsp_mem(disp), s); }
    void vfmadd231ss(uint8_t acc, uint8_t a, RM src3) {  // VEX.LIG.66.0F38.W0 B9
        b_.inst(std::format("vfmadd231ss xmm{}, xmm{}, {}", acc, a, rm_text_w(src3, false, "dword")));
        b_.vex(2, 1, false, false, 0xB9, acc, a, src3);
    }
    void vbroadcastsd(uint8_t d, RM src) {  // VEX.256.66.0F38.W0 19 /r (m64 or xmm source)
        b_.inst(std::format("vbroadcastsd ymm{}, {}", d, rm_text_w(src, false, "qword")));
        b_.vex(2, 1, false, true, 0x19, d, 0, src);
    }
    void vmaskmovpd_load(uint8_t d, uint8_t mask, Mem m, bool l = true) {  // VEX.66.0F38.W0 2D (fault-suppressed)
        b_.inst(std::format("vmaskmovpd {}, {}, {}", x64::vname(d, l), x64::vname(mask, l), x64::mem_text(m)));
        b_.vex(2, 1, false, l, 0x2D, d, mask, RM::m(m));
    }
    void vmaskmovpd_store(Mem m, uint8_t mask, uint8_t s, bool l = true) {  // VEX.66.0F38.W0 2F
        b_.inst(std::format("vmaskmovpd {}, {}, {}", x64::mem_text(m), x64::vname(mask, l), x64::vname(s, l)));
        b_.vex(2, 1, false, l, 0x2F, s, mask, RM::m(m));
    }
    void vucomiss(uint8_t a, RM c) {  // VEX.LIG.0F.WIG 2E (flags only; encoded L=0, W=0)
        b_.inst(std::format("vucomiss xmm{}, {}", a, rm_text_w(c, false, "dword")));
        b_.vex(1, 0, false, false, 0x2E, a, 0, c);
    }
    void vucomisd(uint8_t a, RM c) {  // VEX.LIG.66.0F.WIG 2E
        b_.inst(std::format("vucomisd xmm{}, {}", a, rm_text_w(c, false, "qword")));
        b_.vex(1, 1, false, false, 0x2E, a, 0, c);
    }
    // Phase 4.3: SSE4.1 rounding, VEX.66.0F3A 08 ps / 09 pd / 0A ss / 0B sd ib; imm8 0x08..0x0B (nearest-even, floor, ceil,
    // trunc with the precision exception suppressed). Scalar forms merge the upper lanes from `a`.
    void vround(uint8_t d, uint8_t a, RM c, uint8_t imm, bool packed, bool dbl, bool l) {
        const uint8_t op = uint8_t(packed ? (dbl ? 0x09 : 0x08) : (dbl ? 0x0B : 0x0A));
        const char* name = packed ? (dbl ? "vroundpd" : "vroundps") : (dbl ? "vroundsd" : "vroundss");
        if (packed) {
            b_.inst(std::format("{} {}, {}, 0x{:02x}", name, x64::vname(d, l), rm_text(c, l), imm));
            b_.vex(3, 1, false, l, op, d, 0, c, imm);
        } else {
            b_.inst(std::format("{} xmm{}, xmm{}, {}, 0x{:02x}", name, d, a, rm_text_w(c, false, dbl ? "qword" : "dword"), imm));
            b_.vex(3, 1, false, false, op, d, a, c, imm);
        }
    }
    void vcmppd(uint8_t d, uint8_t a, RM c, uint8_t pred, bool l) {  // VEX.66.0F C2 /r ib
        b_.inst(std::format("vcmppd {}, {}, {}, 0x{:02x}", x64::vname(d, l), x64::vname(a, l), rm_text(c, l), pred));
        b_.vex(1, 1, false, l, 0xC2, d, a, c, pred);
    }
    void vshufpd(uint8_t d, uint8_t a, RM c, uint8_t imm, bool l) {  // VEX.66.0F C6 /r ib
        b_.inst(std::format("vshufpd {}, {}, {}, 0x{:02x}", x64::vname(d, l), x64::vname(a, l), rm_text(c, l), imm));
        b_.vex(1, 1, false, l, 0xC6, d, a, c, imm);
    }

    // ---- conversions (VEX.LIG, encoded L=0) ------------------------------------------------
    void vcvtsi2ss(uint8_t d, uint8_t a, RM src, bool w64) {  // VEX.F3.0F.W0|W1 2A
        b_.inst(std::format("vcvtsi2ss xmm{}, xmm{}, {}", d, a, gp_text(src, w64, w64 ? "qword" : "dword")));
        b_.vex(1, 2, w64, false, 0x2A, d, a, src);
    }
    void vcvtsi2sd(uint8_t d, uint8_t a, RM src, bool w64) {  // VEX.F2.0F.W0|W1 2A
        b_.inst(std::format("vcvtsi2sd xmm{}, xmm{}, {}", d, a, gp_text(src, w64, w64 ? "qword" : "dword")));
        b_.vex(1, 3, w64, false, 0x2A, d, a, src);
    }
    void vcvtss2sd(uint8_t d, uint8_t a, RM c) {  // VEX.F3.0F 5A
        b_.inst(std::format("vcvtss2sd xmm{}, xmm{}, {}", d, a, rm_text_w(c, false, "dword")));
        b_.vex(1, 2, false, false, 0x5A, d, a, c);
    }
    void vcvtsd2ss(uint8_t d, uint8_t a, RM c) {  // VEX.F2.0F 5A
        b_.inst(std::format("vcvtsd2ss xmm{}, xmm{}, {}", d, a, rm_text_w(c, false, "qword")));
        b_.vex(1, 3, false, false, 0x5A, d, a, c);
    }
    void vcvttss2si(uint8_t gp, RM c, bool w64) {  // VEX.F3.0F.W0|W1 2C (truncating; NaN / overflow -> INT_MIN)
        b_.inst(std::format("vcvttss2si {}, {}", w64 ? x64::kGp64[gp] : x64::kGp32[gp], rm_text_w(c, false, "dword")));
        b_.vex(1, 2, w64, false, 0x2C, gp, 0, c);
    }
    void vcvttsd2si(uint8_t gp, RM c, bool w64) {  // VEX.F2.0F.W0|W1 2C
        b_.inst(std::format("vcvttsd2si {}, {}", w64 ? x64::kGp64[gp] : x64::kGp32[gp], rm_text_w(c, false, "qword")));
        b_.vex(1, 3, w64, false, 0x2C, gp, 0, c);
    }

    // ---- SIMD integer / mask<4> -----------------------------------------------------------
    void vpi_op(const char* name, uint8_t map, uint8_t opcode, uint8_t d, uint8_t a, RM c, bool l) {
        b_.inst(std::format("{} {}, {}, {}", name, x64::vname(d, l), x64::vname(a, l), rm_text(c, l)));
        b_.vex(map, 1, false, l, opcode, d, a, c);
    }
    void vpaddd(uint8_t d, uint8_t a, RM c, bool l = true) { vpi_op("vpaddd", 1, 0xFE, d, a, c, l); }
    void vpsubd(uint8_t d, uint8_t a, RM c, bool l = true) { vpi_op("vpsubd", 1, 0xFA, d, a, c, l); }
    void vpand(uint8_t d, uint8_t a, RM c, bool l = true) { vpi_op("vpand", 1, 0xDB, d, a, c, l); }
    void vpor(uint8_t d, uint8_t a, RM c, bool l = true) { vpi_op("vpor", 1, 0xEB, d, a, c, l); }
    void vpxor(uint8_t d, uint8_t a, RM c, bool l = true) { vpi_op("vpxor", 1, 0xEF, d, a, c, l); }
    void vpmulld(uint8_t d, uint8_t a, RM c, bool l = true) { vpi_op("vpmulld", 2, 0x40, d, a, c, l); }
    // Phase 3.3 (idot.i8x16, fexp.fast, reduce.add of v<8,i32>)
    void vpmovsxbw(uint8_t d, RM src) {  // VEX.256.66.0F38.WIG 20 /r: 16 x i8 (m128 or xmm) -> 16 x i16
        b_.inst(std::format("vpmovsxbw ymm{}, {}", d, rm_text_w(src, false, "xmmword")));
        b_.vex(2, 1, false, true, 0x20, d, 0, src);
    }
    void vpslld_imm(uint8_t d, uint8_t s, uint8_t imm) {  // VEX.256.66.0F.WIG 72 /6 ib (vvvv = destination)
        b_.inst(std::format("vpslld ymm{}, ymm{}, {}", d, s, imm));
        b_.vex(1, 1, false, true, 0x72, 6, d, RM::r(s), imm);
    }
    void vpsrld_imm(uint8_t d, uint8_t s, uint8_t imm) {  // VEX.256.66.0F.WIG 72 /2 ib (vvvv = destination)
        b_.inst(std::format("vpsrld ymm{}, ymm{}, {}", d, s, imm));
        b_.vex(1, 1, false, true, 0x72, 2, d, RM::r(s), imm);
    }
    void vpsrad_imm(uint8_t d, uint8_t s, uint8_t imm) {  // VEX.256.66.0F.WIG 72 /4 ib (vvvv = destination)
        b_.inst(std::format("vpsrad ymm{}, ymm{}, {}", d, s, imm));
        b_.vex(1, 1, false, true, 0x72, 4, d, RM::r(s), imm);
    }
    void vcvtdq2ps(uint8_t d, uint8_t s) {  // VEX.256.0F.WIG 5B /r
        b_.inst(std::format("vcvtdq2ps ymm{}, ymm{}", d, s));
        b_.vex(1, 0, false, true, 0x5B, d, 0, RM::r(s));
    }
    void vcvttps2dq(uint8_t d, uint8_t s) {  // VEX.256.F3.0F.WIG 5B /r
        b_.inst(std::format("vcvttps2dq ymm{}, ymm{}", d, s));
        b_.vex(1, 2, false, true, 0x5B, d, 0, RM::r(s));
    }
    void vcvtps2pd(uint8_t d, uint8_t s) {  // VEX.256.0F.WIG 5A /r (ymm <- xmm)
        b_.inst(std::format("vcvtps2pd ymm{}, xmm{}", d, s));
        b_.vex(1, 0, false, true, 0x5A, d, 0, RM::r(s));
    }
    void vcvtpd2ps(uint8_t d, uint8_t s) {  // VEX.256.66.0F.WIG 5A /r (xmm <- ymm)
        b_.inst(std::format("vcvtpd2ps xmm{}, ymm{}", d, s));
        b_.vex(1, 1, false, true, 0x5A, d, 0, RM::r(s));
    }
    void vpshufd(uint8_t d, uint8_t s, uint8_t imm, bool l = false) {  // VEX.128/256.66.0F.WIG 70 /r ib
        b_.inst(std::format("vpshufd {}, {}, 0x{:02x}", x64::vname(d, l), x64::vname(s, l), imm));
        b_.vex(1, 1, false, l, 0x70, d, 0, RM::r(s), imm);
    }
    void vpermilps_imm(uint8_t d, uint8_t s, uint8_t imm) {  // VEX.256.66.0F3A.W0 04 /r ib
        b_.inst(std::format("vpermilps ymm{}, ymm{}, 0x{:02x}", d, s, imm));
        b_.vex(3, 1, false, true, 0x04, d, 0, RM::r(s), imm);
    }
    void vpermpd_imm(uint8_t d, uint8_t s, uint8_t imm) {  // VEX.256.66.0F3A.W1 01 /r ib
        b_.inst(std::format("vpermpd ymm{}, ymm{}, 0x{:02x}", d, s, imm));
        b_.vex(3, 1, true, true, 0x01, d, 0, RM::r(s), imm);
    }
    void vinsertf128(uint8_t d, uint8_t a, uint8_t b, uint8_t imm) {  // VEX.256.66.0F3A.W0 18 /r ib
        b_.inst(std::format("vinsertf128 ymm{}, ymm{}, xmm{}, {}", d, a, b, imm));
        b_.vex(3, 1, false, true, 0x18, d, a, RM::r(b), imm);
    }
    void vextracti128(uint8_t dst_xmm, uint8_t src_ymm, uint8_t imm) {  // VEX.256.66.0F3A.W0 39 /r ib
        b_.inst(std::format("vextracti128 xmm{}, ymm{}, {}", dst_xmm, src_ymm, imm));
        b_.vex(3, 1, false, true, 0x39, src_ymm, 0, RM::r(dst_xmm), imm);
    }
    void vpcmpgtq(uint8_t d, uint8_t a, RM c, bool l = true) { vpi_op("vpcmpgtq", 2, 0x37, d, a, c, l); }
    void vpmovsxbd(uint8_t d, RM src, bool l = true) {  // VEX.66.0F38 21: m32 (xmm) / m64 (ymm)
        b_.inst(std::format("vpmovsxbd {}, {}", x64::vname(d, l), rm_text_w(src, false, l ? "qword" : "dword")));
        b_.vex(2, 1, false, l, 0x21, d, 0, src);
    }
    void vpmovsxdq(uint8_t d, RM src, bool l = true) {  // VEX.66.0F38 25: m64 (xmm) / m128 (ymm)
        b_.inst(std::format("vpmovsxdq {}, {}", x64::vname(d, l), rm_text_w(src, false, l ? "xmmword" : "qword")));
        b_.vex(2, 1, false, l, 0x25, d, 0, src);
    }
    void vpbroadcastq(uint8_t d, RM src, bool l = true) {  // VEX.66.0F38.W0 59 (m64 or xmm source)
        b_.inst(std::format("vpbroadcastq {}, {}", x64::vname(d, l), rm_text_w(src, false, "qword")));
        b_.vex(2, 1, false, l, 0x59, d, 0, src);
    }

    // ---- BMI2 three-operand shifts: d = s << / >> (cnt mod 64), flags and cl untouched ----
    // digit: the group-2 digit of the operation (4 shl, 5 shr, 7 sar). VEX.LZ.0F38.W1 F7 /r, pp 66 / F2 / F3.
    void shift_x64(uint8_t digit, uint8_t d, uint8_t s, uint8_t cnt) {
        const char* name = digit == 4 ? "shlx" : digit == 5 ? "shrx" : "sarx";
        b_.inst(std::format("{} {}, {}, {}", name, x64::kGp64[d], x64::kGp64[s], x64::kGp64[cnt]));
        b_.vex(2, uint8_t(digit == 4 ? 1 : digit == 5 ? 3 : 2), true, false, 0xF7, d, cnt, RM::r(s));
    }

    // ---- SIMD bytes (byte.ascii_mask32 / byte.eq_mask32) ------------------------------------
    void vpmovmskb(uint8_t gp, uint8_t ymm) {  // VEX.256.66.0F D7 /r: r32 = the 32 byte sign bits (zero-extends to 64)
        b_.inst(std::format("vpmovmskb {}, ymm{}", x64::kGp32[gp], ymm));
        b_.vex(1, 1, false, true, 0xD7, gp, 0, RM::r(ymm));
    }
    void vpcmpeqb(uint8_t d, uint8_t a, RM c) { vpi_op("vpcmpeqb", 1, 0x74, d, a, c, true); }  // VEX.256.66.0F 74 /r
    void vpbroadcastb(uint8_t d, RM src) {  // VEX.256.66.0F38.W0 78 /r (m8 or xmm source)
        b_.inst(std::format("vpbroadcastb ymm{}, {}", d, rm_text_w(src, false, "byte")));
        b_.vex(2, 1, false, true, 0x78, d, 0, src);
    }

    // ---- legacy integer: byte / word / sign- & zero-extension ----------------------------
    void mov_r8_mem(uint8_t d, Mem m) {  // 8A /r (byte load; upper 56 bits of d unchanged)
        b_.inst(std::format("mov {}, byte {}", x64::kGp8[d], x64::mem_text(m)));
        b_.legacy(std::nullopt, false, {0x8A}, d, RM::m(m), d >= 4 && d < 8);
    }
    void mov_mem_r8(Mem m, uint8_t s) {  // 88 /r (byte store)
        b_.inst(std::format("mov byte {}, {}", x64::mem_text(m), x64::kGp8[s]));
        b_.legacy(std::nullopt, false, {0x88}, s, RM::m(m), s >= 4 && s < 8);
    }
    void mov_r16_mem(uint8_t d, Mem m) {  // 66 8B /r
        b_.inst(std::format("mov {}, word {}", x64::kGp16[d], x64::mem_text(m)));
        b_.legacy(uint8_t(0x66), false, {0x8B}, d, RM::m(m));
    }
    void mov_mem_r16(Mem m, uint8_t s) {  // 66 89 /r
        b_.inst(std::format("mov word {}, {}", x64::mem_text(m), x64::kGp16[s]));
        b_.legacy(uint8_t(0x66), false, {0x89}, s, RM::m(m));
    }
    void movzx_r64_m8(uint8_t d, Mem m) {  // REX.W 0F B6 /r
        b_.inst(std::format("movzx {}, byte {}", x64::kGp64[d], x64::mem_text(m)));
        b_.legacy(std::nullopt, true, {0x0F, 0xB6}, d, RM::m(m));
    }
    void movzx_r64_m16(uint8_t d, Mem m) {  // REX.W 0F B7 /r
        b_.inst(std::format("movzx {}, word {}", x64::kGp64[d], x64::mem_text(m)));
        b_.legacy(std::nullopt, true, {0x0F, 0xB7}, d, RM::m(m));
    }
    void movzx_r64_r8(uint8_t d, uint8_t s) {  // REX.W 0F B6 /r (register form; REX present: 4..7 = spl..dil)
        b_.inst(std::format("movzx {}, {}", x64::kGp64[d], x64::kGp8[s]));
        b_.legacy(std::nullopt, true, {0x0F, 0xB6}, d, RM::r(s));
    }
    void movzx_r64_r16(uint8_t d, uint8_t s) {  // REX.W 0F B7 /r (register form)
        b_.inst(std::format("movzx {}, {}", x64::kGp64[d], x64::kGp16[s]));
        b_.legacy(std::nullopt, true, {0x0F, 0xB7}, d, RM::r(s));
    }
    void movsx_r64_r8(uint8_t d, uint8_t s) {  // REX.W 0F BE /r (register form)
        b_.inst(std::format("movsx {}, {}", x64::kGp64[d], x64::kGp8[s]));
        b_.legacy(std::nullopt, true, {0x0F, 0xBE}, d, RM::r(s));
    }
    void movsx_r64_r16(uint8_t d, uint8_t s) {  // REX.W 0F BF /r (register form)
        b_.inst(std::format("movsx {}, {}", x64::kGp64[d], x64::kGp16[s]));
        b_.legacy(std::nullopt, true, {0x0F, 0xBF}, d, RM::r(s));
    }
    void mov_rr32(uint8_t d, uint8_t s) {  // 89 /r (W0): zero-extends the dword (never elided, even if d == s)
        alu_rr(0x89, "mov", d, s, false);
    }
    void vmovd_to_gp32(uint8_t gp, uint8_t xmm) {  // VEX.128.66.0F.W0 7E /r
        b_.inst(std::format("vmovd {}, xmm{}", x64::kGp32[gp], xmm));
        b_.vex(1, 1, false, false, 0x7E, xmm, 0, RM::r(gp));
    }
    void movsx_r64_m8(uint8_t d, Mem m) {  // REX.W 0F BE /r
        b_.inst(std::format("movsx {}, byte {}", x64::kGp64[d], x64::mem_text(m)));
        b_.legacy(std::nullopt, true, {0x0F, 0xBE}, d, RM::m(m));
    }
    void movsx_r64_m16(uint8_t d, Mem m) {  // REX.W 0F BF /r
        b_.inst(std::format("movsx {}, word {}", x64::kGp64[d], x64::mem_text(m)));
        b_.legacy(std::nullopt, true, {0x0F, 0xBF}, d, RM::m(m));
    }
    void movsxd_r64_rm32(uint8_t d, RM src) {  // REX.W 63 /r
        b_.inst(std::format("movsxd {}, {}", x64::kGp64[d], gp_text(src, false, "dword")));
        b_.legacy(std::nullopt, true, {0x63}, d, src);
    }

    // ---- legacy integer arithmetic / bit ops (64-bit) -----------------------------------
    void imul_rr64(uint8_t d, uint8_t s) {  // REX.W 0F AF /r: d = d * s (low 64 bits)
        b_.inst(std::format("imul {}, {}", x64::kGp64[d], x64::kGp64[s]));
        b_.legacy(std::nullopt, true, {0x0F, 0xAF}, d, RM::r(s));
    }
    void imul_rri64(uint8_t d, uint8_t s, int32_t imm) {  // REX.W 6B /r ib | REX.W 69 /r id: d = s * imm
        b_.inst(std::format("imul {}, {}, {}", x64::kGp64[d], x64::kGp64[s], imm));
        if (imm >= -128 && imm <= 127) {
            b_.legacy(std::nullopt, true, {0x6B}, d, RM::r(s));
            b_.u8(uint8_t(int8_t(imm)));
        } else {
            b_.legacy(std::nullopt, true, {0x69}, d, RM::r(s));
            b_.u32(uint32_t(imm));
        }
    }
    void neg_r64(uint8_t d) {  // REX.W F7 /3
        b_.inst(std::format("neg {}", x64::kGp64[d]));
        b_.legacy(std::nullopt, true, {0xF7}, 3, RM::r(d));
    }
    void not_r64(uint8_t d) {  // REX.W F7 /2
        b_.inst(std::format("not {}", x64::kGp64[d]));
        b_.legacy(std::nullopt, true, {0xF7}, 2, RM::r(d));
    }
    // Shift by cl (REX.W D3 /digit): the count register is rcx (masked to 6 bits by hardware).
    void shift_cl64(uint8_t digit, const char* name, uint8_t d) {
        b_.inst(std::format("{} {}, cl", name, x64::kGp64[d]));
        b_.legacy(std::nullopt, true, {0xD3}, digit, RM::r(d));
    }
    void shl_rcx(uint8_t d) { shift_cl64(4, "shl", d); }
    void shr_rcx(uint8_t d) { shift_cl64(5, "shr", d); }
    void sar_rcx(uint8_t d) { shift_cl64(7, "sar", d); }
    void shift_ri64(uint8_t digit, const char* name, uint8_t d, uint8_t imm) {  // REX.W C1 /digit ib
        b_.inst(std::format("{} {}, {}", name, x64::kGp64[d], imm));
        b_.legacy(std::nullopt, true, {0xC1}, digit, RM::r(d));
        b_.u8(imm);
    }
    void sar_ri64(uint8_t d, uint8_t imm) { shift_ri64(7, "sar", d, imm); }
    // Phase 4.3: 32-bit rotates (bit.rol / bit.ror of u32: the count is masked to 5 bits, the result zero-extends).
    void shift_ri32(uint8_t digit, const char* name, uint8_t d, uint8_t imm) {  // C1 /digit ib
        b_.inst(std::format("{} {}, {}", name, x64::kGp32[d], imm));
        b_.legacy(std::nullopt, false, {0xC1}, digit, RM::r(d));
        b_.u8(imm);
    }
    void shift_cl32(uint8_t digit, const char* name, uint8_t d) {  // D3 /digit
        b_.inst(std::format("{} {}, cl", name, x64::kGp32[d]));
        b_.legacy(std::nullopt, false, {0xD3}, digit, RM::r(d));
    }
    // Phase 4.3: one-operand 128-bit products (imul.hi_u64 / imul.hi_i64): rdx:rax = rax * s.
    void mul_r64(uint8_t s) {  // REX.W F7 /4
        b_.inst(std::format("mul {}", x64::kGp64[s]));
        b_.legacy(std::nullopt, true, {0xF7}, 4, RM::r(s));
    }
    void imul1_r64(uint8_t s) {  // REX.W F7 /5
        b_.inst(std::format("imul {}", x64::kGp64[s]));
        b_.legacy(std::nullopt, true, {0xF7}, 5, RM::r(s));
    }

    void rol_ri64(uint8_t d, uint8_t imm) { shift_ri64(0, "rol", d, imm); }
    void ror_ri64(uint8_t d, uint8_t imm) { shift_ri64(1, "ror", d, imm); }
    void tzcnt_r64(uint8_t d, uint8_t s) {  // F3 REX.W 0F BC (BMI1)
        b_.inst(std::format("tzcnt {}, {}", x64::kGp64[d], x64::kGp64[s]));
        b_.legacy(uint8_t(0xF3), true, {0x0F, 0xBC}, d, RM::r(s));
    }
    void tzcnt_r32(uint8_t d, uint8_t s) {  // F3 0F BC (BMI1): a zero dword counts 32
        b_.inst(std::format("tzcnt {}, {}", x64::kGp32[d], x64::kGp32[s]));
        b_.legacy(uint8_t(0xF3), false, {0x0F, 0xBC}, d, RM::r(s));
    }
    void lzcnt_r64(uint8_t d, uint8_t s) {  // F3 REX.W 0F BD (LZCNT)
        b_.inst(std::format("lzcnt {}, {}", x64::kGp64[d], x64::kGp64[s]));
        b_.legacy(uint8_t(0xF3), true, {0x0F, 0xBD}, d, RM::r(s));
    }
    void popcnt_r64(uint8_t d, uint8_t s) {  // F3 REX.W 0F B8
        b_.inst(std::format("popcnt {}, {}", x64::kGp64[d], x64::kGp64[s]));
        b_.legacy(uint8_t(0xF3), true, {0x0F, 0xB8}, d, RM::r(s));
    }
    void bswap_r64(uint8_t d) {  // REX.W 0F C8+rd
        b_.inst(std::format("bswap {}", x64::kGp64[d]));
        b_.u8(uint8_t(0x48 | ((d >> 3) & 1u)));
        b_.u8(0x0F);
        b_.u8(uint8_t(0xC8 + (d & 7)));
    }
    void setcc_r8(x64::Cond c, uint8_t d) {  // 0F 90+cc /0 (writes the low byte only)
        b_.inst(std::format("setcc {} ; set{}", x64::kGp8[d], x64::cond_name(c)));
        b_.legacy(std::nullopt, false, {0x0F, uint8_t(0x90 | uint8_t(c))}, 0, RM::r(d), d >= 4 && d < 8);
    }
    void cmovcc_rr64(x64::Cond c, uint8_t d, uint8_t s) {  // REX.W 0F 40+cc /r: d = cc ? s : d (branchless)
        b_.inst(std::format("cmovcc {}, {} ; cmov{}", x64::kGp64[d], x64::kGp64[s], x64::cond_name(c)));
        b_.legacy(std::nullopt, true, {0x0F, uint8_t(0x40 | uint8_t(c))}, d, RM::r(s));
    }

    // =====================================================================================
    // Phase 2.2 primitives (PHASE_2_2_SPEC 2-4). Provenance text starts with the TCB's mnemonic.
    // =====================================================================================
    // ---- direct calls ---------------------------------------------------------------------
    // E8 rel32 to a label bound at the entry of a helper function in the same buffer.
    void call_rel32(const CodeBuffer::Label& target) { b_.call(target, std::format("call fn_L{}", target.id)); }

    // ---- integer division (raw: the TCB admits them only behind the canonical #DE guard) ----
    void div_r64(uint8_t r) {  // REX.W F7 /6: rdx:rax / r -> rax (quotient), rdx (remainder)
        b_.inst(std::format("div {}", x64::kGp64[r]));
        b_.legacy(std::nullopt, true, {0xF7}, 6, RM::r(r));
    }
    void div_r32(uint8_t r) {  // F7 /6: edx:eax / r32
        b_.inst(std::format("div {}", x64::kGp32[r]));
        b_.legacy(std::nullopt, false, {0xF7}, 6, RM::r(r));
    }
    void idiv_r64(uint8_t r) {  // REX.W F7 /7
        b_.inst(std::format("idiv {}", x64::kGp64[r]));
        b_.legacy(std::nullopt, true, {0xF7}, 7, RM::r(r));
    }
    void idiv_r32(uint8_t r) {  // F7 /7
        b_.inst(std::format("idiv {}", x64::kGp32[r]));
        b_.legacy(std::nullopt, false, {0xF7}, 7, RM::r(r));
    }
    void cqo() {  // REX.W 99: rdx = sign(rax)
        b_.inst("cqo");
        b_.u8(0x48);
        b_.u8(0x99);
    }
    void cdq() {  // 99: edx = sign(eax)
        b_.inst("cdq");
        b_.u8(0x99);
    }
    void test_rr32(uint8_t a, uint8_t c) {  // 85 /r
        b_.inst(std::format("test {}, {}", x64::kGp32[a], x64::kGp32[c]));
        b_.legacy(std::nullopt, false, {0x85}, c, RM::r(a));
    }
    // The TCB's canonical #DE-free guards (jot_tcb.hpp check_div_guards). `skip` is bound by the caller
    // strictly after the division (the fallback path); rax / eax holds the dividend.
    //   test r, r ; jz skip ; xor edx, edx ; div r
    void div_guarded(uint8_t r, bool w64, CodeBuffer::Label skip) {
        if (r == x64::RAX || r == x64::RDX || r == x64::RSP) throw std::logic_error("div_guarded: divisor must not be rax / rdx / rsp");
        if (w64) test_rr64(r, r);
        else test_rr32(r, r);
        b_.jcc(x64::Cond::Z, skip, false, "jz div.skip");
        xor_rr32(x64::RDX, x64::RDX);
        if (w64) div_r64(r);
        else div_r32(r);
    }
    //   test r, r ; jz skip ; cmp r, -1 ; jne do ; mov t, INT_MIN ; cmp rax, t ; je skip ; do: cqo|cdq ; idiv r
    void idiv_guarded(uint8_t r, uint8_t tmp, bool w64, CodeBuffer::Label skip) {
        if (r == x64::RAX || r == x64::RDX || r == x64::RSP || tmp == x64::RAX || tmp == x64::RDX || tmp == x64::RSP || tmp == r) {
            throw std::logic_error("idiv_guarded: divisor / scratch must be distinct and not rax / rdx / rsp");
        }
        const CodeBuffer::Label do_div = b_.new_label();
        if (w64) test_rr64(r, r);
        else test_rr32(r, r);
        b_.jcc(x64::Cond::Z, skip, false, "jz idiv.skip");
        grp1_imm8(7, r, -1, w64);
        b_.jcc(x64::Cond::NZ, do_div, true, "jne idiv.do");
        if (w64) {
            mov_r64_imm64(tmp, 0x8000000000000000ull);
            cmp_rr64(x64::RAX, tmp);
        } else {
            mov_r32_imm32(tmp, 0x80000000u);
            cmp_rr32(x64::RAX, tmp);
        }
        b_.jcc(x64::Cond::Z, skip, false, "je idiv.skip");
        b_.bind(do_div);
        if (w64) {
            cqo();
            idiv_r64(r);
        } else {
            cdq();
            idiv_r32(r);
        }
    }

    // Phase S2 const.load<T>: d = idx < count ? zext(T at const_pool[off + idx * width]) : 0. The pool pointer lives in d for
    // one instruction only, and an index out of range reads no memory.
    //   xor d, d ; cmp idx, count ; jae skip ; mov d, [ctx + 312] ; movzx | mov d, T [d + idx * width + off] ; skip:
    void const_load(uint8_t d, uint8_t idx, uint8_t ctx, uint32_t count, uint8_t width, uint32_t off) {
        if (d == idx || d == ctx || d == x64::RSP || idx == x64::RSP || ctx == x64::RSP) {
            throw std::logic_error("const_load: result, index and context must be distinct general registers");
        }
        const CodeBuffer::Label skip = b_.new_label();
        xor_rr32(d, d);
        grp1_imm(7, idx, int64_t(count), true);
        b_.jcc(x64::Cond::AE, skip, true, "jae const.skip");
        mov_r64_mem(d, Mem{ctx, -1, 1, abi::kCtxConstPoolOffset});
        const Mem e{d, int8_t(idx), width, int32_t(off)};
        if (width == 1) movzx_r64_m8(d, e);
        else if (width == 2) movzx_r64_m16(d, e);
        else if (width == 4) mov_r32_mem(d, e);
        else mov_r64_mem(d, e);
        b_.bind(skip);
    }

    // Phase 4.7B @const table argument: d = const_pool + off, the immutable bytes of one table. Two contiguous instructions:
    //   mov d, [ctx + 312] ; lea d, [d + off]
    void const_ptr(uint8_t d, uint8_t ctx, uint32_t off) {
        if (d == x64::RSP || ctx == x64::RSP) throw std::logic_error("const_ptr: general registers expected");
        mov_r64_mem(d, Mem{ctx, -1, 1, abi::kCtxConstPoolOffset});
        lea_r64(d, Mem{d, -1, 1, int32_t(off)});
    }

    // ---- canonical spill frame: prologue / epilogue and [rsp + disp] scratch slots ------------
    void sub_rsp_imm32(uint32_t bytes) { grp1_imm32(5, x64::RSP, int32_t(bytes), true); }  // REX.W 81 /5 id
    void add_rsp_imm32(uint32_t bytes) { grp1_imm32(0, x64::RSP, int32_t(bytes), true); }  // REX.W 81 /0 id
    static Mem rsp_mem(int32_t disp) { return Mem{x64::RSP, -1, 1, disp}; }
    void vmovaps_store_rsp(int32_t disp, uint8_t xmm) { vmovaps_store_xmm128(rsp_mem(disp), xmm); }  // 16B-aligned slot
    void vmovaps_load_rsp(uint8_t xmm, int32_t disp) { vmovaps_load_xmm128(xmm, rsp_mem(disp)); }
    void mov_store_rsp_r64(int32_t disp, uint8_t r) { mov_mem_r(rsp_mem(disp), r, true); }  // 8B GPR slot
    void mov_load_r64_rsp(uint8_t r, int32_t disp) { mov_r64_mem(r, rsp_mem(disp)); }
    void vmovsd_store_rsp(int32_t disp, uint8_t xmm) { vmovsd_store(rsp_mem(disp), xmm); }  // 8B f64 slot
    void vmovsd_load_rsp(uint8_t xmm, int32_t disp) { vmovsd_load(xmm, rsp_mem(disp)); }
    void vmovss_store_rsp(int32_t disp, uint8_t xmm) { vmovss_store(rsp_mem(disp), xmm); }  // 4B f32 (8B slot)
    void vmovss_load_rsp(uint8_t xmm, int32_t disp) { vmovss_load(xmm, rsp_mem(disp)); }
    // 32B unaligned vector slots (safe on the 16-byte-aligned rsp of a canonical frame).
    void vmovupd_store_rsp(int32_t disp, uint8_t ymm) { vmovupd_store(rsp_mem(disp), ymm, true); }
    void vmovupd_load_rsp(uint8_t ymm, int32_t disp) { vmovupd_load(ymm, rsp_mem(disp), true); }
    void vmovups_store_rsp(int32_t disp, uint8_t ymm) { vmovups_store(rsp_mem(disp), ymm); }
    void vmovups_load_rsp(uint8_t ymm, int32_t disp) { vmovups_load(ymm, rsp_mem(disp), true); }
    void vmovdqu_store_rsp(int32_t disp, uint8_t ymm) {  // VEX.256.F3.0F 7F /r
        b_.inst(std::format("vmovdqu {}, ymm{}", x64::mem_text(rsp_mem(disp)), ymm));
        b_.vex(1, 2, false, true, 0x7F, ymm, 0, RM::m(rsp_mem(disp)));
    }
    void vmovdqu_load_rsp(uint8_t ymm, int32_t disp) { vmovdqu_load(ymm, rsp_mem(disp)); }

    // Canonical Win64 frame (jot_tcb.hpp verify_spill_frame): pushes of the saved callee-saved GPRs in
    // ascending register order, sub rsp, F (iff F > 0), then vmovaps [rsp + 16t], xmm(6..15 ascending).
    // F = 16*X + scratch + pad unless X == scratch == 0 (then 0), with pad = (8 + 8*P + scratch) % 16 for a
    // scratch that is a multiple of 8, so (8 + 8*P + F) % 16 == 0: rsp is 16-byte aligned after the prologue
    // (an 8-byte scratch request with P even needs no pad; with P odd it needs 8).
    static uint32_t frame_bytes(uint16_t gprs, uint16_t xmms, uint32_t scratch) {
        const unsigned P = unsigned(std::popcount(gprs)), X = unsigned(std::popcount(xmms));
        if (X == 0 && scratch == 0) return 0;
        return 16u * X + scratch + (8u + 8u * P + scratch) % 16u;
    }
    void spill_prologue(uint16_t gprs, uint16_t xmms, uint32_t frame) {
        for (uint8_t r = 0; r < 16; ++r) {
            if ((gprs >> r) & 1u) push_r64(r);
        }
        if (frame) sub_rsp_imm(frame);
        int32_t slot = 0;
        for (uint8_t x = 6; x < 16; ++x) {
            if ((xmms >> x) & 1u) vmovaps_store_rsp(16 * slot++, x);
        }
    }
    // Emitted before EVERY ret: [vzeroupper] ; vmovaps restores ; add rsp, F ; pops (reverse) ; ret.
    void spill_epilogue(uint16_t gprs, uint16_t xmms, uint32_t frame, bool vzeroupper_first) {
        if (vzeroupper_first) vzeroupper();
        int32_t slot = 0;
        for (uint8_t x = 6; x < 16; ++x) {
            if ((xmms >> x) & 1u) vmovaps_load_rsp(x, 16 * slot++);
        }
        if (frame) add_rsp_imm(frame);
        for (int r = 15; r >= 0; --r) {
            if ((gprs >> r) & 1u) pop_r64(uint8_t(r));
        }
        ret();
    }

private:
    CodeBuffer& b_;
};

// =====================================================================================
// Compiled kernel + templates
// =====================================================================================
// =====================================================================================
// Phase 2.4: the canonical capability gate (PHASE_2_4_SPEC section 2)
// =====================================================================================
// emit_cap_gate_stub() pads to a 64-byte boundary with canonical nops, binds `gate` and emits the exact
// 24-byte __jot_cap_gate. It must be the LAST thing in the buffer: the caller records the returned offset as
// the final FunctionSpan "__jot_cap_gate" (size 24). The 8-byte slot stays zero here; only the loader fills it
// (with cap_dispatch_entry_addr()) in the RW staging buffer before sealing the page read+execute.
//   48 83 ec 28 | ff 15 06 00 00 00 | 48 83 c4 28 | c3 | 90 | 00 x 8
inline constexpr uint8_t kCapGateStubBytes[16] = {0x48, 0x83, 0xEC, 0x28, 0xFF, 0x15, 0x06, 0x00,
                                                  0x00, 0x00, 0x48, 0x83, 0xC4, 0x28, 0xC3, 0x90};

inline uint32_t emit_cap_gate_stub(CodeBuffer& b, CodeBuffer::Label gate) {
    b.align(64, "__jot_cap_gate entry (64-byte aligned final span)");
    const size_t off = b.bytes.size();
    b.bind(gate);
    b.context("cap.gate", "PHASE_2_4_SPEC 2: sealed capability gate");
    auto put = [&](std::string desc, std::initializer_list<uint8_t> bytes) {
        b.inst(std::move(desc));
        for (uint8_t v : bytes) b.u8(v);
    };
    put("sub rsp, 40 ; __jot_cap_gate: 32 B home space, rsp % 16 == 0 at the host call", {0x48, 0x83, 0xEC, 0x28});
    put("call qword ptr [rip+6] ; sealed slot -> jot_cap_dispatch", {0xFF, 0x15, 0x06, 0x00, 0x00, 0x00});
    put("add rsp, 40", {0x48, 0x83, 0xC4, 0x28});
    put("ret", {0xC3});
    put("nop ; pad the slot to an 8-byte boundary", {0x90});
    put(".quad 0 ; sealed read-only dispatch slot (loader-filled before RX sealing)", {0, 0, 0, 0, 0, 0, 0, 0});
    return uint32_t(off);
}

// One capability call site: `mov ecx, <op>` (B9 id, via Asm::mov_r32_imm32) immediately followed by
// `call __jot_cap_gate` (E8 rel32, via Asm::call_rel32). The caller has already stored the operation's
// arguments into KernelCtx::cap_args[0..3] and set rdx = &KernelCtx, from a 16-byte-aligned spill frame.
inline void emit_cap_call(Asm& a, const CodeBuffer::Label& gate, uint32_t op_id) {
    a.mov_r32_imm32(x64::RCX, op_id);
    a.call_rel32(gate);
}

struct RegimeLoop {
    std::string name;
    size_t offset = 0;
    size_t bytes = 0;
};

struct CompiledKernel {
    std::string unit_name;
    std::string template_name;
    abi::KernelAbi abi = abi::KernelAbi::DotF32;
    std::vector<uint8_t> code;
    std::vector<ProvenanceEntry> provenance;
    size_t hot_loop_offset = 0;
    size_t hot_loop_bytes = 0;
    std::vector<RegimeLoop> loops;  // every DSB-aligned loop of the unit (regime kernels)
    std::string regime_plan;        // human-readable AOT regime table (regime kernels)
    std::string ra_summary;         // register-allocation report (generic @wave lowering)
    std::vector<std::string> src_files{};  // Phase 4.7C: ProvenanceEntry::src_file_id -> file ("" = the entry file); non-semantic
};

#ifndef JOT_GENESIS_ONLY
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

// =====================================================================================
// filter_gt_f32 v0.1.1: AOT regime dispatch inside ONE verified unit
// =====================================================================================
// Same ABI and register contract as v0.1 (kFilterAbi): GP {rax, rcx, rdx, r8..r11},
// vector {ymm0..ymm5}; volatile-only leaf, zero stack traffic, ends in vzeroupper; ret.
//
// The unit branches once on N (unsigned compares against AOT thresholds) into one of the
// following regime strategies, all of which converge on a shared cleanup:
//
//   Direct        2x-unrolled 16-float LUT/vpermps loop, unaligned vmovups straight to out.
//   Prefetch(D)   same body + prefetcht0 [r8 + D]; runs (N-128)/16 iterations, so the last
//                 8 x 16 = 128 floats always go through the non-prefetch loop and the
//                 prefetched address r8 + D (D <= 512 B = 128 floats) is strictly inside
//                 out[0..N): cnt + D/4 <= i + 128 < N on every prefetching iteration.
//   Staging      (A1) output-suffix L1D-hot staging: scratch = (out + 4N - 4096) & -64
//                 lies inside out[0..N). Tiles of 1008 floats (63 x 16) are compacted into
//                 scratch, then flushed to out with 32B-aligned vmovaps (4 x 32B bursts +
//                 32B singles); the < 8 float remainder is carried to scratch[0..7]. Runs
//                 while remaining >= 2048, so every flushed byte lies below the scratch:
//                 flush_end <= cnt <= i <= N - 1040 < scratch index >= N - 1039.
//
//   shared cleanup: Direct loop over remaining/16, one 8-float chunk if (remaining & 8),
//                   then the v0.1 vmaskmovps masked tail (1..7) -> rax = count.
//
// Register map: rcx = remaining floats (N mod 16 invariant: every regime consumes
// multiples of 16), rdx = A cursor, r8 = out cursor, r10 = rodata, r11 = loop counter
// (staging: scratch write cursor), r9 = 2nd mask (staging: tile counter), rax = mask.
// out_start lives in xmm4 (vmovq) while the loops run; staging parks it in xmm3 and keeps
// scratch_base in xmm4, restoring out_start to xmm4 before the shared cleanup.
namespace filter_regime {

enum class Strategy : uint8_t { Direct, Prefetch256, Prefetch512, Staging };

struct Range {
    uint64_t max_n;  // inclusive upper bound of N for this regime (last range: UINT64_MAX)
    Strategy strategy;
};

inline constexpr uint64_t kStagingMinN = 2048;  // remaining >= 2048 keeps flushes below the scratch
inline constexpr int32_t kStagingTile = 1008;   // 63 x 16 floats per staging tile
inline constexpr uint32_t kStagingIters = 63;

inline const char* strategy_name(Strategy s) {
    switch (s) {
        case Strategy::Direct: return "direct_2x";
        case Strategy::Prefetch256: return "direct_2x+prefetcht0[out+256]";
        case Strategy::Prefetch512: return "direct_2x+prefetcht0[out+512]";
        case Strategy::Staging: return "l1d_suffix_staging+aligned_flush";
    }
    return "?";
}

}  // namespace filter_regime

// Emits one 2x-unrolled 16-float block (pure Win64 volatile registers, ymm0..ymm3 work).
inline void emit_filter_block16(CodeBuffer& b, Asm& a, int32_t prefetch_disp, CodeBuffer::Label loop) {
    using namespace x64;
    constexpr uint8_t kCmpGtOq = 0x1E;
    const int32_t lut = abi::kLutOffset;
    if (prefetch_disp != 0) {
        b.context(std::format("hint.prefetch_t0(out, %cnt + {})", prefetch_disp / 4),
                  "proof.affine_bounds(%cnt + D/4 < N): prefetch only while %i + 2*W + 128 <= N (never faults, never writes)");
        a.prefetcht0(Mem{R8, -1, 1, prefetch_disp});
    }
    b.context("wave.loop %i: %m0,%m1 = ctrl.select(cmp_gt_oq(load(A,%i | %i+W), thr))",
              "proof.affine_bounds(%i + 2*W - 1 < N); ensures result == count(A[i] > thr)");
    a.vmovaps_load(0, Mem{RDX, -1, 1, 0});
    a.vmovaps_load(1, Mem{RDX, -1, 1, 32});
    a.vcmpps(2, 0, 5, kCmpGtOq);
    a.vcmpps(3, 1, 5, kCmpGtOq);
    a.vmovmskps(RAX, 2);
    a.vmovmskps(R9, 3);
    b.context("wave.loop %i: compress(load(A,%i | %i+W), %m0 | %m1) via 2KB L1D LUT + vpermps",
              "ensures prefix(out, result) == stable_compact(A, A[i] > thr)");
    a.vpmovzxbd(2, Mem{R10, RAX, 8, lut});
    a.vpmovzxbd(3, Mem{R10, R9, 8, lut});
    a.vpermps(0, 2, 0);
    a.vpermps(1, 3, 1);
    a.popcnt_r32(RAX, RAX);
    a.popcnt_r32(R9, R9);
    b.context("wave.loop %i: store(out, %cnt, ...); store(out, %cnt + popcnt(%m0), ...) unmasked 32B",
              "proof.affine_bounds(%cnt + 2*W - 1 < N) from proof.invariant(%cnt <= %i)");
    a.vmovups_store(Mem{R8, -1, 1, 0}, 0);
    a.vmovups_store(Mem{R8, RAX, 4, 0}, 1);
    b.context("wave.loop %i: %cnt += popcnt(%m0) + popcnt(%m1); %i += 2*W", "proof.terminates(steps = N / (2*W))");
    a.add_rr64(RAX, R9);
    a.lea_r64(R8, Mem{R8, RAX, 4, 0});
    a.grp1_imm8(0, RDX, 64, true);
    a.dec_r(R11, true);
    b.jcc(Cond::NZ, loop, true, "jnz .loop16");
}

inline CompiledKernel filter_gt_f32_regime(size_t loop_align, std::span<const filter_regime::Range> plan) {
    using namespace x64;
    using filter_regime::Strategy;
    if (plan.empty() || plan.back().max_n != UINT64_MAX) throw std::logic_error("regime plan must cover all N");
    if (plan.front().strategy != Strategy::Direct) throw std::logic_error("first regime must be Direct");
    for (size_t r = 1; r < plan.size(); ++r) {
        const uint64_t lo = plan[r - 1].max_n + 1;
        if (plan[r].max_n <= plan[r - 1].max_n) throw std::logic_error("regime bounds must increase");
        if (plan[r - 1].max_n > 0x7FFFFFFFull) throw std::logic_error("regime bound exceeds imm32");
        if (plan[r].strategy == Strategy::Staging && lo < filter_regime::kStagingMinN) {
            throw std::logic_error("staging regime needs N >= 2048");
        }
        if ((plan[r].strategy == Strategy::Prefetch256 || plan[r].strategy == Strategy::Prefetch512) && lo < 256) {
            throw std::logic_error("prefetch regime needs N >= 256");
        }
    }

    CodeBuffer b;
    Asm a(b);
    constexpr uint8_t kCmpGtOq = 0x1E;
    const int32_t lut = abi::kLutOffset;
    std::vector<RegimeLoop> loops;
    auto done = b.new_label(), direct_setup = b.new_label(), direct_loop = b.new_label(), odd8 = b.new_label(),
         tail = b.new_label(), finish = b.new_label();
    std::vector<CodeBuffer::Label> regime_entry;
    for (const auto& r : plan) regime_entry.push_back(r.strategy == Strategy::Direct ? direct_setup : b.new_label());

    // ---- prologue ---------------------------------------------------------------------
    b.context("ret 0 when N == 0", "axiom.grounding oracle: spec(0,A,out,thr) == 0 (A, out untouched)");
    a.xor_rr32(RAX, RAX);
    a.test_rr64(RCX, RCX);
    b.jcc(Cond::Z, done, false, "jz .done");
    b.context("broadcast(thr); bind rodata; park out_start", "abi.reg_graph ctx=>r9 {thr@0, rodata@8}; out_start => xmm4");
    a.vbroadcastss(5, Mem{R9, -1, 1, 0});
    a.mov_r64_mem(R10, Mem{R9, -1, 1, 8});
    a.vmovq_from_gp64(4, R8);

    // ---- AOT regime dispatch (unsigned compares on N) -------------------------------------
    b.context("regime.aot(N): select strategy by AOT-specialised N thresholds", "wave.regime: one verified unit, all paths converge");
    for (size_t r = 0; r + 1 < plan.size(); ++r) {
        a.grp1_imm32(7, RCX, int32_t(plan[r].max_n), true);
        b.jcc(Cond::BE, regime_entry[r], false, std::format("jbe .regime{}", r));
    }
    // Non-direct regimes are emitted widest-first, so the last regime is the fall-through.
    if (plan.back().strategy == Strategy::Direct) b.jmp(direct_setup, false, "jmp .direct_setup");

    // ---- non-direct regimes ------------------------------------------------------------------
    for (size_t r = plan.size() - 1; r >= 1; --r) {
        const Strategy st = plan[r].strategy;
        if (st == Strategy::Direct) continue;
        if (st == Strategy::Prefetch256 || st == Strategy::Prefetch512) {
            const int32_t disp = st == Strategy::Prefetch256 ? 256 : 512;
            auto loop = b.new_label();
            b.bind(regime_entry[r]);
            b.context("wave.loop %i (prefetch window): steps = (N - 128) / (2*W)",
                      "proof.terminates(steps = N / (2*W)); last 128 floats reserved for the non-prefetch loop");
            a.lea_r64(R11, Mem{RCX, -1, 1, -128});
            a.shr_ri64(R11, 4);
            b.align(loop_align, "code.dsb_align: prefetch regime loop entry");
            b.bind(loop);
            const size_t start = b.bytes.size();
            emit_filter_block16(b, a, disp, loop);
            loops.push_back(RegimeLoop{std::format("loop16.prefetch{}", disp), start, b.bytes.size() - start});
            b.context("wave.loop %i: remaining 8 x 2W floats without prefetch", "proof.terminates(steps = 8)");
            a.mov_r32_imm32(R11, 8);
            b.jmp(direct_loop, false, "jmp .direct_loop");
            continue;
        }
        // ---- Staging (A1) -------------------------------------------------------------------
        auto tile = b.new_label(), stage = b.new_label(), f128 = b.new_label(), f32 = b.new_label(),
             f32loop = b.new_label(), carry = b.new_label();
        b.bind(regime_entry[r]);
        b.context("staging: scratch = align_down(out + 4N - 4096, 64)  (output suffix, L1D hot)",
                  "proof.affine_bounds(scratch + 4096 - 1 < out + 4N): scratch is inside out[0..N); out_start => xmm3, scratch => xmm4");
        a.vmovq_from_gp64(3, R8);
        a.lea_r64(R11, Mem{R8, RCX, 4, -4096});
        a.grp1_imm8(4, R11, -64, true);
        a.vmovq_from_gp64(4, R11);
        b.bind(tile);
        b.context("staging tile: 63 x 2W floats compacted into scratch", "proof.terminates(steps = 63)");
        a.mov_r32_imm32(R9, filter_regime::kStagingIters);
        b.align(loop_align, "code.dsb_align: staging loop entry");
        b.bind(stage);
        const size_t start = b.bytes.size();
        b.context("staging %i: compress(load(A,%i), %m0) -> scratch[%s]",
                  "proof.affine_bounds(%s + W - 1 < 1015): scratch writes stay below scratch + 4060 B");
        a.vmovaps_load(0, Mem{RDX, -1, 1, 0});
        a.vmovaps_load(1, Mem{RDX, -1, 1, 32});
        a.vcmpps(2, 0, 5, kCmpGtOq);
        a.vmovmskps(RAX, 2);
        a.vpmovzxbd(2, Mem{R10, RAX, 8, lut});
        a.vpermps(0, 2, 0);
        a.vmovups_store(Mem{R11, -1, 1, 0}, 0);
        a.popcnt_r32(RAX, RAX);
        a.lea_r64(R11, Mem{R11, RAX, 4, 0});
        b.context("staging %i: compress(load(A,%i+W), %m1) -> scratch[%s]", "ensures prefix(out, result) == stable_compact(A, A[i] > thr)");
        a.vcmpps(2, 1, 5, kCmpGtOq);
        a.vmovmskps(RAX, 2);
        a.vpmovzxbd(2, Mem{R10, RAX, 8, lut});
        a.vpermps(1, 2, 1);
        a.vmovups_store(Mem{R11, -1, 1, 0}, 1);
        a.popcnt_r32(RAX, RAX);
        a.lea_r64(R11, Mem{R11, RAX, 4, 0});
        a.grp1_imm8(0, RDX, 64, true);
        a.dec_r(R9, false);
        b.jcc(Cond::NZ, stage, true, "jnz .stage");
        loops.push_back(RegimeLoop{"loop16.staging", start, b.bytes.size() - start});

        b.context("flush: 128B bursts scratch -> out (32B-aligned vmovaps)",
                  "proof.align(out_cursor, 32): out_start 32B-aligned, advances by 32B multiples; flush_end <= %cnt <= %i < scratch");
        a.vmovq_to_gp64(RAX, 4);
        a.mov_rr64(R9, R11);
        a.sub_rr64(R9, RAX);
        a.shr_ri64(R9, 7);
        b.jcc(Cond::Z, f32, true, "jz .flush32");
        b.bind(f128);
        a.vmovaps_load(0, Mem{RAX, -1, 1, 0});
        a.vmovaps_store(Mem{R8, -1, 1, 0}, 0);
        a.vmovaps_load(1, Mem{RAX, -1, 1, 32});
        a.vmovaps_store(Mem{R8, -1, 1, 32}, 1);
        a.vmovaps_load(2, Mem{RAX, -1, 1, 64});
        a.vmovaps_store(Mem{R8, -1, 1, 64}, 2);
        a.vmovaps_load(0, Mem{RAX, -1, 1, 96});
        a.vmovaps_store(Mem{R8, -1, 1, 96}, 0);
        a.grp1_imm8(5, RAX, -128, true);
        a.grp1_imm8(5, R8, -128, true);
        a.dec_r(R9, true);
        b.jcc(Cond::NZ, f128, true, "jnz .flush128");
        b.bind(f32);
        b.context("flush: 32B singles scratch -> out (32B-aligned vmovaps)", "proof.align(out_cursor, 32)");
        a.mov_rr64(R9, R11);
        a.sub_rr64(R9, RAX);
        a.shr_ri64(R9, 5);
        b.jcc(Cond::Z, carry, true, "jz .carry");
        b.bind(f32loop);
        a.vmovaps_load(0, Mem{RAX, -1, 1, 0});
        a.vmovaps_store(Mem{R8, -1, 1, 0}, 0);
        a.grp1_imm8(0, RAX, 32, true);
        a.grp1_imm8(0, R8, 32, true);
        a.dec_r(R9, true);
        b.jcc(Cond::NZ, f32loop, true, "jnz .flush32");
        b.bind(carry);
        b.context("carry: scratch[0..7] = scratch[flushed .. flushed + 8)  (< 8 live floats)",
                  "proof.affine_bounds(flushed + W - 1 < 1023): carry read stays inside scratch");
        a.vmovaps_load(0, Mem{RAX, -1, 1, 0});
        a.vmovq_to_gp64(R9, 4);
        a.vmovaps_store(Mem{R9, -1, 1, 0}, 0);
        a.sub_rr64(R11, RAX);
        a.add_rr64(R11, R9);
        b.context("staging: remaining -= 1008; continue while remaining >= 2048",
                  "proof.terminates(steps = N / 1008); proof.invariant(remaining mod 16 == N mod 16)");
        a.grp1_imm32(5, RCX, filter_regime::kStagingTile, true);
        a.grp1_imm32(7, RCX, int32_t(filter_regime::kStagingMinN), true);
        b.jcc(Cond::AE, tile, false, "jae .tile");
        b.context("drain carry: out[cursor .. cursor + 8) = scratch[0..7]; cursor += carry",
                  "proof.affine_bounds(%cnt + W - 1 < N): cursor + 8 <= %cnt + 8 <= %i + 8 < N; scratch dead afterwards");
        a.vmovq_to_gp64(R9, 4);
        a.vmovaps_load(0, Mem{R9, -1, 1, 0});
        a.vmovaps_store(Mem{R8, -1, 1, 0}, 0);
        a.sub_rr64(R11, R9);
        a.add_rr64(R8, R11);
        b.context("staging -> direct cleanup: out_start => xmm4", "abi: out_start preserved for result");
        a.vmovq_to_gp64(R11, 3);
        a.vmovq_from_gp64(4, R11);
        b.jmp(direct_setup, false, "jmp .direct_setup");
    }

    // ---- shared cleanup: direct 2x loop ---------------------------------------------------
    b.bind(direct_setup);
    b.context("wave.loop %i: steps = remaining / (2*W)", "proof.terminates(steps = N / (2*W))");
    a.mov_rr64(R11, RCX);
    a.shr_ri64(R11, 4);
    b.jcc(Cond::Z, odd8, false, "jz .odd8");
    b.align(loop_align, "code.dsb_align: direct loop entry");
    b.bind(direct_loop);
    const size_t dstart = b.bytes.size();
    emit_filter_block16(b, a, 0, direct_loop);
    loops.insert(loops.begin(), RegimeLoop{"loop16.direct", dstart, b.bytes.size() - dstart});

    // ---- one 8-float chunk ---------------------------------------------------------------------
    b.bind(odd8);
    b.context("odd chunk: if (remaining & W) one W-float block", "proof.affine_bounds(align_down(N, 2*W) + W - 1 < N)");
    a.test_ri32(RCX, 8);
    b.jcc(Cond::Z, tail, true, "jz .tail");
    a.vmovaps_load(0, Mem{RDX, -1, 1, 0});
    a.vcmpps(1, 0, 5, kCmpGtOq);
    a.vmovmskps(RAX, 1);
    a.vpmovzxbd(2, Mem{R10, RAX, 8, lut});
    a.vpermps(3, 2, 0);
    a.vmovups_store(Mem{R8, -1, 1, 0}, 3);
    a.popcnt_r32(RAX, RAX);
    a.lea_r64(R8, Mem{R8, RAX, 4, 0});
    a.grp1_imm8(0, RDX, 32, true);

    // ---- v0.1 masked tail ------------------------------------------------------------------------
    b.bind(tail);
    b.context("%r = lane_lt(iota<W>, N mod W); restore out_start", "proof.affine_bounds(masked(%r, align_down(N,W)+lane) < N)");
    a.vmovq_to_gp64(R11, 4);
    a.grp1_imm8(4, RCX, 7, false);
    b.jcc(Cond::Z, finish, true, "jz .finish");
    a.vmovd_from_gp32(4, RCX);
    a.vpbroadcastd(4, 4);
    a.vpcmpgtd(4, 4, RM::m(Mem{R10, -1, 1, abi::kIotaOffset}));
    b.context("masked_load(A, align_down(N,W), %r)  [fault-suppressed vmaskmovps]", "region<f32,N>: zero bytes read past A[N-1]");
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
    // Hot loop = the loop of the widest regime (last range); the direct loop when single-regime.
    const RegimeLoop* hot = &loops.front();
    for (const RegimeLoop& l : loops) {
        if ((plan.back().strategy == Strategy::Staging && l.name == "loop16.staging") ||
            (plan.back().strategy == Strategy::Prefetch512 && l.name == "loop16.prefetch512") ||
            (plan.back().strategy == Strategy::Prefetch256 && l.name == "loop16.prefetch256")) {
            hot = &l;
        }
    }
    k.hot_loop_offset = hot->offset;
    k.hot_loop_bytes = hot->bytes;
    k.loops = std::move(loops);
    uint64_t lo = 0;
    for (const auto& r : plan) {
        if (!k.regime_plan.empty()) k.regime_plan += "; ";
        k.regime_plan += r.max_n == UINT64_MAX ? std::format("N>={}: {}", lo, filter_regime::strategy_name(r.strategy))
                                               : std::format("N={}..{}: {}", lo, r.max_n, filter_regime::strategy_name(r.strategy));
        lo = r.max_n + 1;
    }
    return k;
}

// Regime plans (AOT thresholds on N).
namespace filter_plans {
using filter_regime::Range;
using filter_regime::Strategy;
// C1: 2x unrolled direct + bounded output prefetch.
inline constexpr Range kC1[] = {{7168, Strategy::Direct}, {196608, Strategy::Prefetch256}, {UINT64_MAX, Strategy::Prefetch512}};
// A1: output-suffix 4 KiB L1D-hot staging + 128B/32B aligned vmovaps flush.
inline constexpr Range kA1[] = {{2047, Strategy::Direct}, {UINT64_MAX, Strategy::Staging}};
// AOT default (v0.1.1): the empirically fastest TCB-verified regime combination, measured
// on Golden Cove (i7-12700K P-core: 48 KiB L1D, 1.25 MiB L2) with block-interleaved timing:
//   N <= 4096      direct 2x        A + out fit L1D; prefetch measured neutral up to N = 5120
//   N <= 196608    2x + prefetch256 out streams from L2: 1.5x faster than direct at 50%
//                                   selectivity from N = 16K up; break-even (geomean over
//                                   10/50/90%) at 196608, prefetch measured ahead from N = 6144
//   N >  196608    direct 2x        L2 overflows: prefetcht0 competes with demand misses for
//                                   L1D fill buffers (prefetch256/512 lose up to 1.24x at L3)
// A1 staging never won outside L3 at 50% (where plain direct 2x is within 1%).
inline constexpr Range kAot[] = {{4096, Strategy::Direct}, {196608, Strategy::Prefetch256}, {UINT64_MAX, Strategy::Direct}};
}  // namespace filter_plans

// Template registry for every filter_gt_f32 lowering (all share kFilterAbi).
inline constexpr std::string_view kFilterV01 = "filter_gt_f32.lut_vpermps.masked_tail";
inline constexpr std::string_view kFilterC1 = "filter_gt_f32.lut_vpermps.c1_unroll2_prefetch";
inline constexpr std::string_view kFilterA1 = "filter_gt_f32.lut_vpermps.a1_l1d_staging";
inline constexpr std::string_view kFilterAot = "filter_gt_f32.lut_vpermps.aot_regime";

inline CompiledKernel filter_gt_f32_c1(size_t loop_align) { return filter_gt_f32_regime(loop_align, filter_plans::kC1); }
inline CompiledKernel filter_gt_f32_a1(size_t loop_align) { return filter_gt_f32_regime(loop_align, filter_plans::kA1); }
inline CompiledKernel filter_gt_f32_aot(size_t loop_align) { return filter_gt_f32_regime(loop_align, filter_plans::kAot); }

inline std::optional<CompiledKernel> filter_template(std::string_view name, size_t loop_align) {
    if (name == kFilterV01) return filter_gt_f32(loop_align);
    if (name == kFilterC1) return filter_gt_f32_c1(loop_align);
    if (name == kFilterA1) return filter_gt_f32_a1(loop_align);
    if (name == kFilterAot) return filter_gt_f32_aot(loop_align);
    return std::nullopt;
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


// =====================================================================================
// Phase 1.2: 6x16 register-tiled f32 GEMM micro-kernel (canonical abi.spill_frame unit)
// =====================================================================================
inline constexpr std::string_view kGemmMicroTemplate = "gemm_micro_6x16_f32.avx2_fma";
inline constexpr std::string_view kGemmMicroAbi =
    "abi.reg_graph in(ctx=>rcx) out(none) clobber(rax, rdx, r8, r9, r10, r11, ymm0..ymm5) "
    "save(rbx, rsi, rdi, ymm6..ymm15) preserve(win64_nonvolatile)";
inline constexpr std::string_view kGemmMicroFrame =
    "abi.spill_frame(save_gpr=[rbx, rsi, rdi], save_xmm=[xmm6..xmm15], scratch=0)";
inline constexpr uint32_t kGemmMicroFrameBytes = 160;  // 16 * 10 xmm slots, P = 3 (odd): no pad
// The one @wave program this template implements (one statement per line, two-space nesting):
// the K-step fma chain, ONE scale by alpha, then C' = acc (beta_is_zero) or fma(beta, C, acc).
inline constexpr std::string_view kGemmMicroWaveHeader =
    "pipe<W=8>(K, A_panel, B_panel, C_tile, ldc, alpha, beta) verifies_algebraic(spec)";
inline constexpr std::string_view kGemmMicroWave =
    "%acc[0..11]:v<W,f32> = splat(+0.0)\n"
    "wave.loop iv(%k = 0 .. K step 1) {\n"
    "  proof.terminates(steps = K)\n"
    "  proof.affine_bounds(6*%k + 5 < 6*K)\n"
    "  proof.affine_bounds(16*%k + 15 < 16*K)\n"
    "  %acc[0..11]:v<W,f32> = fma_tile6x16(%acc[0..11], broadcast6(A_panel, 6*%k), load_tile2(B_panel, 16*%k))\n"
    "}\n"
    "%acc[0..11]:v<W,f32> = fmul(%acc[0..11], broadcast(alpha))\n"
    "wave.if(beta_is_zero) {\n"
    "  store_tile6x16(C_tile, ldc, %acc[0..11])\n"
    "}\n"
    "wave.if(not beta_is_zero) {\n"
    "  store_tile6x16(C_tile, ldc, ffma(broadcast(beta), load_tile6x16(C_tile, ldc), %acc[0..11]))\n"
    "}\n"
    "wave.return_void\n";

// Renders statements one per line in the kGemmMicroWave layout.
inline void render_stmts(const std::vector<Stmt>& body, size_t depth, std::string& out) {
    for (const Stmt& s : body) {
        out.append(depth * 2, ' ');
        out += s.head;
        if (s.has_block) {
            out += " {\n";
            render_stmts(s.body, depth + 1, out);
            out.append(depth * 2, ' ');
            out += '}';
        }
        out += '\n';
    }
}

inline bool gemm_schedule_valid(const abi::GemmSchedule& s) {
    return (s.k_unroll == 1 || s.k_unroll == 2 || s.k_unroll == 4) && (s.a_bcast_regs == 1 || s.a_bcast_regs == 2) &&
           s.issue_order <= 2 && s.prefetch_a_bytes <= 4096 && s.prefetch_b_bytes <= 4096;
}

// gemm_micro_6x16_f32_raw(rcx = &abi::GemmMicroCtx) -> void
//   C[r, c] = alpha * sum_k A_panel[6k + r] * B_panel[16k + c] + beta * C[r, c]   (r < 6, c < 16)
//   (flags & 1: beta_is_zero -- C is never read, so NaN / uninitialised C is overwritten exactly)
//
//   frame : push rbx, rsi, rdi; sub rsp, 160; vmovaps [rsp + 16*i], xmm(6+i)  i = 0..9
//   regs  : ymm4..ymm15 accumulators (row r -> ymm(4+2r) cols 0..7, ymm(5+2r) cols 8..15)
//           ymm0, ymm1 B_panel[k, 0..7 | 8..15]; ymm2 (, ymm3) vbroadcastss A_panel[6k + r]
//           rcx = &ctx (never written), rdx = A cursor, r8 = B cursor, r9 = K, rax = trip counter
//   store : r10 = C, r11 = ldc_bytes; rows 1..5 = rax, rbx, rsi, rdi, rdx via lea (zero imul)
inline CompiledKernel emit_gemm_micro_6x16_f32(const abi::GemmSchedule& sched = {}, size_t loop_align = 64) {
    if (!gemm_schedule_valid(sched)) throw std::logic_error("invalid GemmSchedule");
    if (loop_align == 0 || (loop_align & (loop_align - 1)) != 0 || loop_align > 64) throw std::logic_error("invalid loop alignment");
    constexpr int32_t kA = 0, kB = 8, kC = 16, kK = 24, kLdc = 32, kAlpha = 40, kBeta = 44, kFlags = 48;
    const unsigned U = sched.k_unroll;
    const unsigned log2u = U == 4 ? 2u : U == 2 ? 1u : 0u;
    CodeBuffer b;
    Asm a(b);
    auto acc = [](unsigned r, unsigned h) { return uint8_t(4 + 2 * r + h); };
    auto bcast_reg = [&](unsigned r) { return uint8_t(sched.a_bcast_regs == 2 ? 2 + (r & 1u) : 2); };
    auto loopU = b.new_label(), cleanup = b.new_label(), loop1 = b.new_label(), store = b.new_label(),
         beta_zero = b.new_label(), done = b.new_label();

    // ---- canonical prologue ------------------------------------------------------------
    b.context("abi.spill_frame prologue", "abi.spill_frame(save_gpr=[rbx, rsi, rdi], save_xmm=[xmm6..xmm15], scratch=0)");
    a.push_r64(RBX);
    a.push_r64(RSI);
    a.push_r64(RDI);
    a.sub_rsp_imm(kGemmMicroFrameBytes);
    for (uint8_t i = 0; i < 10; ++i) a.vmovaps_store_xmm128(Mem{RSP, -1, 1, 16 * i}, uint8_t(6 + i));

    // ---- context + accumulators ------------------------------------------------------------
    b.context("bind GemmMicroCtx {A_panel@0, B_panel@8, K@24}", "abi.reg_graph in(ctx=>rcx)");
    a.mov_r64_mem(RDX, Mem{RCX, -1, 1, kA});
    a.mov_r64_mem(R8, Mem{RCX, -1, 1, kB});
    a.mov_r64_mem(R9, Mem{RCX, -1, 1, kK});
    b.context("%acc[0..11] = 0", "fp.mode(bounded_reassoc): 12 independent 8-lane k-ordered fma chains");
    for (uint8_t r = 4; r < 16; ++r) a.vxorps(r, r, r, false);  // VEX.128 zeroes bits 255:128 as well

    // One k step: 2 B loads, 6 (or 12 for col-split) A broadcasts, 12 FMAs.
    auto k_step = [&](unsigned u, bool prefetch) {
        const int32_t ao = int32_t(24 * u), bo = int32_t(64 * u);
        if (prefetch) {
            b.context("hint.prefetch_t0(panels)", "prefetch is a non-faulting hint: no access obligation");
            if (u == 0 && sched.prefetch_a_bytes) {
                a.prefetcht0(Mem{RDX, -1, 1, int32_t(sched.prefetch_a_bytes)});
                if (24 * U > 64) a.prefetcht0(Mem{RDX, -1, 1, int32_t(sched.prefetch_a_bytes) + 64});
            }
            if (sched.prefetch_b_bytes) a.prefetcht0(Mem{R8, -1, 1, int32_t(sched.prefetch_b_bytes) + bo});
        }
        b.context(std::format("wave.loop %k (+{}): %acc[r][h] = fma(broadcast(A_panel[6k+r]), B_panel[16k+8h..], %acc[r][h])", u),
                  "proof.affine_bounds(6*%k + 5 < 6*K); proof.affine_bounds(16*%k + 15 < 16*K); req proof.align(B_panel, 32)");
        auto load_b = [&](unsigned h) { a.vmovaps_load(uint8_t(h), Mem{R8, -1, 1, bo + int32_t(32 * h)}); };
        auto bcast = [&](unsigned r) { a.vbroadcastss(bcast_reg(r), Mem{RDX, -1, 1, ao + int32_t(4 * r)}); };
        auto fma = [&](unsigned r, unsigned h) { a.vfmadd231ps(acc(r, h), bcast_reg(r), RM::r(uint8_t(h))); };
        if (sched.hoist_b_loads) {
            load_b(0);
            load_b(1);
        }
        bool b0 = sched.hoist_b_loads, b1 = sched.hoist_b_loads;
        auto need = [&](unsigned h) {
            bool& loaded = h == 0 ? b0 : b1;
            if (!loaded) load_b(h);
            loaded = true;
        };
        if (sched.issue_order == 1) {  // col-split: all rows x B0, then all rows x B1 (re-broadcast)
            for (unsigned h = 0; h < 2; ++h) {
                for (unsigned r = 0; r < 6; ++r) {
                    bcast(r);
                    need(h);
                    fma(r, h);
                }
            }
        } else if (sched.issue_order == 2 && sched.a_bcast_regs == 2) {  // paired-2row
            for (unsigned p = 0; p < 3; ++p) {
                bcast(2 * p);
                bcast(2 * p + 1);
                for (unsigned h = 0; h < 2; ++h) {
                    need(h);
                    fma(2 * p, h);
                    fma(2 * p + 1, h);
                }
            }
        } else {  // row-major (paired-2row with one broadcast register degenerates to this)
            for (unsigned r = 0; r < 6; ++r) {
                bcast(r);
                for (unsigned h = 0; h < 2; ++h) {
                    need(h);
                    fma(r, h);
                }
            }
        }
    };

    // ---- unrolled main loop: K / U trips --------------------------------------------------
    b.context(std::format("wave.loop %k: steps = K / {}", U), "proof.terminates(steps = K)");
    a.mov_rr64(RAX, R9);
    if (log2u) {
        a.shr_ri64(RAX, uint8_t(log2u));
        b.jcc(Cond::Z, cleanup, false, "jz .cleanup");
    } else {
        a.test_rr64(RAX, RAX);
        b.jcc(Cond::Z, store, false, "jz .store");
    }
    b.align(loop_align, "code.dsb_align: hot loop entry");
    b.bind(loopU);
    const size_t loop_start = b.bytes.size();
    for (unsigned u = 0; u < U; ++u) k_step(u, true);
    b.context(std::format("wave.loop %k: %k += {}", U), "proof.terminates(steps = K)");
    a.grp1_imm(0, RDX, int64_t(24 * U), true);
    a.grp1_imm(0, R8, int64_t(64 * U), true);
    a.dec_r(RAX, true);
    b.jcc_auto(Cond::NZ, loopU, "jnz .loopU");
    const size_t loop_end = b.bytes.size();

    // ---- 1x cleanup loop: K mod U trips -------------------------------------------------------
    if (log2u) {
        b.bind(cleanup);
        b.context(std::format("wave.loop %k: steps = K mod {}", U), "proof.terminates(steps = K)");
        a.mov_rr64(RAX, R9);
        a.grp1_imm8(4, RAX, int8_t(U - 1), false);  // and eax, U-1 (zero-extends; ZF = (K mod U == 0))
        b.jcc(Cond::Z, store, false, "jz .store");
        b.bind(loop1);
        k_step(0, false);
        a.grp1_imm8(0, RDX, 24, true);
        a.grp1_imm8(0, R8, 64, true);
        a.dec_r(RAX, true);
        b.jcc_auto(Cond::NZ, loop1, "jnz .loop1");
    }

    // ---- store epilogue: alpha scale, then beta == 0 / beta != 0 ------------------------------
    b.bind(store);
    b.context("%acc[0..11] = fmul(%acc, broadcast(alpha))", "ensures |err| <= gamma_f32(K + 2) * (|alpha| sum|A*B| + |beta C|)");
    a.vbroadcastss(0, Mem{RCX, -1, 1, kAlpha});
    for (uint8_t r = 4; r < 16; ++r) a.vmulps(r, r, RM::r(0), true);
    b.context("C row pointers: C + r*ldc_bytes (lea, zero imul)", "req proof.size(ldc >= 16): rows of C_tile");
    a.mov_r64_mem(R10, Mem{RCX, -1, 1, kC});
    a.mov_r64_mem(R11, Mem{RCX, -1, 1, kLdc});
    a.lea_r64(RAX, Mem{R10, R11, 1, 0});
    a.lea_r64(RBX, Mem{R10, R11, 2, 0});
    a.lea_r64(RSI, Mem{RAX, R11, 2, 0});
    a.lea_r64(RDI, Mem{R10, R11, 4, 0});
    a.lea_r64(RDX, Mem{RAX, R11, 4, 0});
    const uint8_t rows[6] = {R10, RAX, RBX, RSI, RDI, RDX};
    b.context("wave.if(flags & 1): beta_is_zero -> never read C_tile", "ensures beta == 0 => C' independent of C (NaN-safe)");
    a.mov_r32_mem(R8, Mem{RCX, -1, 1, kFlags});
    a.test_ri32(R8, 1);
    b.jcc(Cond::NZ, beta_zero, false, "jnz .beta_zero");
    b.context("store_tile6x16(C_tile, ldc, ffma(broadcast(beta), C_tile, %acc))", "ensures C' = alpha*A*B + beta*C (one rounding per fma)");
    a.vbroadcastss(1, Mem{RCX, -1, 1, kBeta});
    for (unsigned r = 0; r < 6; ++r) {
        for (unsigned h = 0; h < 2; ++h) {
            a.vfmadd231ps(acc(r, h), 1, RM::m(Mem{rows[r], -1, 1, int32_t(32 * h)}));
            a.vmovups_store(Mem{rows[r], -1, 1, int32_t(32 * h)}, acc(r, h));
        }
    }
    b.jmp(done, false, "jmp .done");
    b.bind(beta_zero);
    b.context("store_tile6x16(C_tile, ldc, %acc)", "ensures beta_is_zero => C' = alpha*A*B (C never read)");
    for (unsigned r = 0; r < 6; ++r) {
        for (unsigned h = 0; h < 2; ++h) a.vmovups_store(Mem{rows[r], -1, 1, int32_t(32 * h)}, acc(r, h));
    }

    // ---- canonical epilogue (single ret; both store paths join at vzeroupper) ---------------
    b.bind(done);
    b.context("abi.spill_frame epilogue", "proof.hazard_free(vzeroupper_before_ret); Win64 callee-saved state restored");
    a.vzeroupper();
    for (uint8_t i = 0; i < 10; ++i) a.vmovaps_load_xmm128(uint8_t(6 + i), Mem{RSP, -1, 1, 16 * i});
    a.add_rsp_imm(kGemmMicroFrameBytes);
    a.pop_r64(RDI);
    a.pop_r64(RSI);
    a.pop_r64(RBX);
    a.ret();
    b.finalize();

    CompiledKernel k;
    k.unit_name = "gemm_micro_6x16_f32";
    k.template_name = std::string(kGemmMicroTemplate);
    k.abi = abi::KernelAbi::GemmMicro6x16F32;
    k.code = std::move(b.bytes);
    k.provenance = std::move(b.provenance);
    k.hot_loop_offset = loop_start;
    k.hot_loop_bytes = loop_end - loop_start;
    k.regime_plan = std::format("k_unroll={} a_bcast_regs={} issue_order={} hoist_b={} prefetch_a={} prefetch_b={}", sched.k_unroll,
                                sched.a_bcast_regs, sched.issue_order, sched.hoist_b_loads ? 1 : 0, sched.prefetch_a_bytes,
                                sched.prefetch_b_bytes);
    return k;
}

// =====================================================================================
// Phase 1.2 silicon micro-probes (runtime units: verified by verify_machine_code, no IR)
// =====================================================================================
// mov eax, 0x3f800000; vmovd xmm<d>, eax; vpbroadcastd ymm<d>, xmm<d>: all lanes = 1.0f, no rodata.
inline void splat_one_f32(Asm& a, uint8_t d) {
    a.mov_r32_imm32(RAX, 0x3F800000u);
    a.vmovd_from_gp32(d, RAX);
    a.vpbroadcastd(d, d);
}

// probe_fma_latency(rcx = iters) -> xmm0. Leaf unit: 8 dependent vfmadd231ps ymm0, ymm1, ymm0
// per iteration (ymm1 = 0.0, ymm0 = 1.0 stays exactly 1.0): elapsed ~= 8 * iters * fma latency.
inline CompiledKernel probe_fma_latency() {
    CodeBuffer b;
    Asm a(b);
    auto loop = b.new_label(), done = b.new_label();
    b.context("probe: ymm0 = 1.0, ymm1 = 0.0", "silicon.probe.fma_latency");
    splat_one_f32(a, 0);
    a.vxorps(1, 1, 1, false);
    a.test_rr64(RCX, RCX);
    b.jcc(Cond::Z, done, false, "jz .done");
    b.align(32, "probe loop entry");
    b.bind(loop);
    const size_t loop_start = b.bytes.size();
    b.context("probe: 8 x dependent vfmadd231ps (one chain)", "silicon.probe.fma_latency");
    for (int i = 0; i < 8; ++i) a.vfmadd231ps(0, 1, RM::r(0));
    a.dec_r(RCX, true);
    b.jcc(Cond::NZ, loop, true, "jnz .loop");
    const size_t loop_end = b.bytes.size();
    b.bind(done);
    b.context("return xmm0", "proof.hazard_free(vzeroupper_before_ret)");
    a.vzeroupper();
    a.ret();
    b.finalize();
    CompiledKernel k;
    k.unit_name = "probe_fma_latency";
    k.template_name = "runtime.probe_fma_latency";
    k.abi = abi::KernelAbi::ProbeFmaLatency;
    k.code = std::move(b.bytes);
    k.provenance = std::move(b.provenance);
    k.hot_loop_offset = loop_start;
    k.hot_loop_bytes = loop_end - loop_start;
    return k;
}

// probe_fma_throughput(rcx = iters) -> xmm0. Spill-frame unit saving xmm6..xmm10 (P = 0,
// frame = 16*5 + 8 = 88 B): 10 independent chains vfmadd231ps ymmK, ymm10, ymm10 (K = 0..9),
// ymm10 = 0.0, ymm0..9 = 1.0 (stay exactly 1.0): elapsed ~= 10 * iters / FMA issue rate.
inline CompiledKernel probe_fma_throughput() {
    CodeBuffer b;
    Asm a(b);
    auto loop = b.new_label(), done = b.new_label();
    constexpr uint32_t kFrame = 88;
    b.context("abi.spill_frame prologue", "abi.spill_frame(save_gpr=[], save_xmm=[xmm6..xmm10], scratch=0)");
    a.sub_rsp_imm(kFrame);
    for (uint8_t i = 0; i < 5; ++i) a.vmovaps_store_xmm128(Mem{RSP, -1, 1, 16 * i}, uint8_t(6 + i));
    b.context("probe: ymm0..9 = 1.0, ymm10 = 0.0", "silicon.probe.fma_throughput");
    splat_one_f32(a, 0);
    for (uint8_t r = 1; r < 10; ++r) a.vmovaps_rr(r, 0, true);
    a.vxorps(10, 10, 10, false);
    a.test_rr64(RCX, RCX);
    b.jcc(Cond::Z, done, false, "jz .done");
    b.align(32, "probe loop entry");
    b.bind(loop);
    const size_t loop_start = b.bytes.size();
    b.context("probe: 10 independent vfmadd231ps chains", "silicon.probe.fma_throughput");
    for (uint8_t r = 0; r < 10; ++r) a.vfmadd231ps(r, 10, RM::r(10));
    a.dec_r(RCX, true);
    b.jcc(Cond::NZ, loop, true, "jnz .loop");
    const size_t loop_end = b.bytes.size();
    b.bind(done);
    b.context("abi.spill_frame epilogue", "proof.hazard_free(vzeroupper_before_ret); xmm6..xmm10 restored");
    a.vzeroupper();
    for (uint8_t i = 0; i < 5; ++i) a.vmovaps_load_xmm128(uint8_t(6 + i), Mem{RSP, -1, 1, 16 * i});
    a.add_rsp_imm(kFrame);
    a.ret();
    b.finalize();
    CompiledKernel k;
    k.unit_name = "probe_fma_throughput";
    k.template_name = "runtime.probe_fma_throughput";
    k.abi = abi::KernelAbi::ProbeFmaThroughput;
    k.code = std::move(b.bytes);
    k.provenance = std::move(b.provenance);
    k.hot_loop_offset = loop_start;
    k.hot_loop_bytes = loop_end - loop_start;
    return k;
}

// probe_load_bw(rcx = buf (32B aligned), rdx = bytes, r8 = reps) -> xmm0. Leaf unit: reps x
// sweep of floor(bytes / 128) blocks with 4 x vmovaps 32B loads each; reads only
// [buf, buf + 128 * floor(bytes / 128)) and never writes memory.
inline CompiledKernel probe_load_bw(size_t loop_align = 64) {
    CodeBuffer b;
    Asm a(b);
    auto outer = b.new_label(), inner = b.new_label(), done = b.new_label();
    b.context("probe: zero sinks", "silicon.probe.load_bw");
    for (uint8_t r = 0; r < 5; ++r) a.vxorps(r, r, r, false);
    a.test_rr64(R8, R8);
    b.jcc(Cond::Z, done, false, "jz .done");
    a.mov_rr64(RAX, RDX);
    a.shr_ri64(RAX, 7);
    b.jcc(Cond::Z, done, false, "jz .done");
    b.bind(outer);
    a.mov_rr64(R9, RCX);
    a.mov_rr64(R10, RAX);
    b.align(loop_align, "probe inner loop entry");
    b.bind(inner);
    const size_t loop_start = b.bytes.size();
    b.context("probe: 4 x vmovaps 32B load per 128B block", "silicon.probe.load_bw: reads [buf, buf + 128*floor(bytes/128))");
    for (uint8_t i = 0; i < 4; ++i) a.vmovaps_load(uint8_t(1 + i), Mem{R9, -1, 1, 32 * i});
    a.grp1_imm(0, R9, 128, true);
    a.dec_r(R10, true);
    b.jcc_auto(Cond::NZ, inner, "jnz .inner");
    const size_t loop_end = b.bytes.size();
    a.dec_r(R8, true);
    b.jcc_auto(Cond::NZ, outer, "jnz .outer");
    b.bind(done);
    b.context("return xmm0 = sum of the last loaded blocks", "proof.hazard_free(vzeroupper_before_ret)");
    a.vaddps(0, 1, 2, true);
    a.vaddps(0, 0, 3, true);
    a.vaddps(0, 0, 4, true);
    a.vzeroupper();
    a.ret();
    b.finalize();
    CompiledKernel k;
    k.unit_name = "probe_load_bw";
    k.template_name = "runtime.probe_load_bw";
    k.abi = abi::KernelAbi::ProbeLoadBw;
    k.code = std::move(b.bytes);
    k.provenance = std::move(b.provenance);
    k.hot_loop_offset = loop_start;
    k.hot_loop_bytes = loop_end - loop_start;
    return k;
}

// =====================================================================================
// Phase 2: axpy_f32 AOT cache-regime multi-versioning with non-temporal streaming stores
// =====================================================================================
// Same ABI and register contract as the template-free axpy_f32 unit (kAxpyAotAbi):
//   rcx = N, rdx = X (32B aligned), r8 = Y (32B aligned), r9 = &KernelCtx{rodata@0, N@8, X@16,
//   Y@24, alpha@32}. Volatile-only leaf, zero stack traffic: GP {rax, rcx, rdx, r8..r11},
//   vector {ymm0..ymm5}. Y[i] = fma(alpha, X[i], Y[i]) with ONE rounding per element
//   (vfmadd231ps acc = Y, a = broadcast(alpha), src = X): bit-identical to std::fma.
//
// One unsigned compare chain on N selects the regime (AOT thresholds); every regime consumes
// whole 32-float blocks, so rcx keeps N mod 32 invariant and all paths converge on a shared
// 1x (8-float) cleanup and a vmaskmovps masked tail:
//
//   L1       N <= 4096              4x unrolled vmovaps load / vfmadd231ps / vmovaps store
//   L2/L3    4096 < N <= 2097152    same + prefetcht0 [X + 512] / [Y + 512] for the first
//                                   (N - 144) / 32 blocks: every prefetched line lies strictly
//                                   inside X[0..N) / Y[0..N) (i + 32 + 144 <= N), the remaining
//                                   blocks run through the L1 loop
//   DRAM     N > 2097152            4x unrolled with vmovntps streaming stores to Y (RFO-free,
//                                   tier.residency(Y, nt_bypass)); then the shared cleanup
//
// Exit: every path (including the N == 0 fast exit) enters `sfence; vzeroupper; ret` at the
// sfence, so weakly-ordered non-temporal stores are globally visible before the caller resumes.
inline constexpr std::string_view kAxpyAotTemplate = "axpy_f32.aot_regime_nt";
inline constexpr std::string_view kAxpyAotAbi =
    "abi.reg_graph in(N=>rcx, X=>rdx, Y=>r8, ctx=>r9) out(none) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
    "preserve(win64_nonvolatile)";
inline constexpr uint64_t kAxpyAotL1MaxN = 4096;        // X + Y = 32 KiB fit the 48 KiB L1D
inline constexpr uint64_t kAxpyAotL2MaxN = 2097152;     // 8 MiB per vector: above it, stream Y to DRAM
inline constexpr int32_t kAxpyAotPrefetchBytes = 512;   // 128 floats ahead
inline constexpr int32_t kAxpyAotPrefetchSlack = 144;   // floats kept out of the prefetch loop
inline constexpr int32_t kAxpyAotAlphaOffset = abi::kCtxArgOffset + 3 * 8;  // KernelCtx.arg[3]
inline constexpr std::string_view kAxpyAotWaveHeader = "pipe<W=8>(N, X, Y, alpha) verifies_algebraic(spec)";
inline constexpr std::string_view kAxpyAotWave =
    "%va:v<8,f32> = splat<8,f32>(alpha)\n"
    "regime.aot(N) {\n"
    "  regime(N <= 4096, l1_direct)\n"
    "  regime(4096 < N <= 2097152, prefetch_t0(X | Y, %i + 128))\n"
    "  regime(2097152 < N, nt_stream(Y))\n"
    "}\n"
    "wave.loop iv(%i = 0 .. align_down(N, 4*W) step 4*W) unroll(4) {\n"
    "  proof.terminates(steps = N / (4*W))\n"
    "  proof.affine_bounds(%i + 4*W - 1 < N)\n"
    "  hint.prefetch_t0(X | Y, %i + 128) when(regime == 1 and %i + 4*W + 144 <= N) {\n"
    "    proof.affine_bounds(%i + 143 < N)\n"
    "  }\n"
    "  store_tile4(Y, %i, ffma(%va, load_tile4(X, %i), load_tile4(Y, %i))) nt_when(regime == 2)\n"
    "}\n"
    "wave.loop iv(%j = align_down(N, 4*W) .. align_down(N, W) step W) {\n"
    "  proof.terminates(steps = (N mod (4*W)) / W)\n"
    "  proof.affine_bounds(%j + W - 1 < N)\n"
    "  store(Y, %j, ffma(%va, load(X, %j), load(Y, %j)))\n"
    "}\n"
    "%m:mask<W> = lane_lt(iota<W>, N mod W)\n"
    "proof.affine_bounds(masked(%m, align_down(N, W) + lane) < N)\n"
    "masked_store(Y, align_down(N, W), %m, ffma(%va, masked_load(X, align_down(N, W), %m), masked_load(Y, align_down(N, W), %m)))\n"
    "fence.store(Y)\n"
    "wave.return_void\n";

// One 32-float block: Y[i..i+32) = fma(alpha, X[i..i+32), Y[i..i+32)). nt: vmovntps stores.
inline void emit_axpy_block32(CodeBuffer& b, Asm& a, bool nt, bool prefetch, CodeBuffer::Label loop) {
    using namespace x64;
    if (prefetch) {
        b.context("hint.prefetch_t0(X | Y, %i + 128)",
                  "proof.affine_bounds(%i + 143 < N): prefetch only while %i + 4*W + 144 <= N (never faults, never writes)");
        a.prefetcht0(Mem{RDX, -1, 1, kAxpyAotPrefetchBytes});
        a.prefetcht0(Mem{R8, -1, 1, kAxpyAotPrefetchBytes});
    }
    b.context("wave.loop %i: %y[0..3] = load_tile4(Y, %i)", "proof.affine_bounds(%i + 4*W - 1 < N); req proof.align(Y, 32)");
    for (uint8_t t = 0; t < 4; ++t) a.vmovaps_load(t, Mem{R8, -1, 1, 32 * t});
    b.context("wave.loop %i: %y[t] = ffma(%va, load(X, %i + 8t), %y[t])",
              "ensures Y'[i] == fma(alpha, X[i], Y[i]) (one rounding); proof.affine_bounds(%i + 4*W - 1 < N)");
    for (uint8_t t = 0; t < 4; ++t) a.vfmadd231ps(t, 5, RM::m(Mem{RDX, -1, 1, 32 * t}));
    if (nt) {
        b.context("wave.loop %i: store_tile4(Y, %i, %y) non-temporal (tier.residency(Y, nt_bypass))",
                  "req proof.align(Y, 32); ensures writes(Y); fenced by sfence before ret");
        for (uint8_t t = 0; t < 4; ++t) a.vmovntps_store(Mem{R8, -1, 1, 32 * t}, t);
    } else {
        b.context("wave.loop %i: store_tile4(Y, %i, %y)", "req proof.align(Y, 32); ensures writes(Y)");
        for (uint8_t t = 0; t < 4; ++t) a.vmovaps_store(Mem{R8, -1, 1, 32 * t}, t);
    }
    b.context("wave.loop %i: %i += 4*W", "proof.terminates(steps = N / (4*W))");
    a.grp1_imm8(5, RDX, -128, true);
    a.grp1_imm8(5, R8, -128, true);
    a.dec_r(RAX, true);
    b.jcc_auto(Cond::NZ, loop, "jnz .loop32");
}

inline CompiledKernel axpy_f32_aot(size_t loop_align = 64) {
    using namespace x64;
    if (loop_align == 0 || (loop_align & (loop_align - 1)) != 0 || loop_align > 64) throw std::logic_error("invalid loop alignment");
    CodeBuffer b;
    Asm a(b);
    std::vector<RegimeLoop> loops;
    auto fenced_exit = b.new_label(), l1 = b.new_label(), l2 = b.new_label(), l1_loop = b.new_label(), l2_loop = b.new_label(),
         nt_loop = b.new_label(), cleanup = b.new_label(), c1_loop = b.new_label(), tail = b.new_label();

    // ---- prologue -------------------------------------------------------------------------
    b.context("return when N == 0 (through the fenced exit)", "axiom.grounding oracle: spec(0,X,Y,a) == Y (X, Y untouched)");
    a.test_rr64(RCX, RCX);
    b.jcc(Cond::Z, fenced_exit, false, "jz .exit");
    b.context("%va = splat<8,f32>(alpha); bind rodata", "abi.reg_graph ctx=>r9 {rodata@0, alpha@32}");
    a.vbroadcastss(5, Mem{R9, -1, 1, kAxpyAotAlphaOffset});
    a.mov_r64_mem(R10, Mem{R9, -1, 1, 0});

    // ---- AOT regime dispatch (unsigned compares on N) ---------------------------------------
    b.context("regime.aot(N): select the cache regime by AOT-specialised N thresholds", "wave.regime: one verified unit, all paths converge");
    a.grp1_imm32(7, RCX, int32_t(kAxpyAotL1MaxN), true);
    b.jcc(Cond::BE, l1, false, "jbe .l1");
    a.grp1_imm32(7, RCX, int32_t(kAxpyAotL2MaxN), true);
    b.jcc(Cond::BE, l2, false, "jbe .l2");

    // ---- DRAM regime: vmovntps streaming ----------------------------------------------------------
    b.context("regime(2097152 < N): wave.loop %i: steps = N / (4*W)", "proof.terminates(steps = N / (4*W)); N > 2097152 => steps > 0");
    a.mov_rr64(RAX, RCX);
    a.shr_ri64(RAX, 5);
    b.align(loop_align, "code.dsb_align: nt_stream regime loop entry");
    b.bind(nt_loop);
    {
        const size_t start = b.bytes.size();
        emit_axpy_block32(b, a, true, false, nt_loop);
        loops.push_back(RegimeLoop{"loop32.nt_stream", start, b.bytes.size() - start});
    }
    b.context("nt_stream -> shared cleanup (rcx = N: N mod 32 floats remain)", "proof.invariant(remaining mod 32 == N mod 32)");
    b.jmp(cleanup, false, "jmp .cleanup");

    // ---- L2/L3 regime: bounded prefetch window ---------------------------------------------------
    b.bind(l2);
    b.context("regime(4096 < N <= 2097152): wave.loop %i (prefetch window): steps = (N - 144) / (4*W)",
              "proof.terminates(steps = N / (4*W)); last >= 144 floats reserved for the non-prefetch loop");
    a.lea_r64(RAX, Mem{RCX, -1, 1, -kAxpyAotPrefetchSlack});
    a.shr_ri64(RAX, 5);
    a.mov_rr64(R11, RAX);
    a.shl_ri64(R11, 5);
    a.sub_rr64(RCX, R11);
    b.align(loop_align, "code.dsb_align: prefetch regime loop entry");
    b.bind(l2_loop);
    {
        const size_t start = b.bytes.size();
        emit_axpy_block32(b, a, false, true, l2_loop);
        loops.push_back(RegimeLoop{"loop32.prefetch512", start, b.bytes.size() - start});
    }

    // ---- L1 regime (also the remainder of the L2 regime) -------------------------------------------
    b.bind(l1);
    b.context("regime(N <= 4096): wave.loop %i: steps = remaining / (4*W)", "proof.terminates(steps = N / (4*W))");
    a.mov_rr64(RAX, RCX);
    a.shr_ri64(RAX, 5);
    b.jcc(Cond::Z, cleanup, false, "jz .cleanup");
    b.align(loop_align, "code.dsb_align: l1 regime loop entry");
    b.bind(l1_loop);
    {
        const size_t start = b.bytes.size();
        emit_axpy_block32(b, a, false, false, l1_loop);
        loops.insert(loops.begin(), RegimeLoop{"loop32.l1", start, b.bytes.size() - start});
    }

    // ---- shared 1x cleanup: (N mod 32) / 8 blocks of W ---------------------------------------------
    b.bind(cleanup);
    b.context("wave.loop %j: steps = (N mod (4*W)) / W", "proof.terminates(steps = (N mod (4*W)) / W)");
    a.mov_rr64(RAX, RCX);
    a.shr_ri64(RAX, 3);
    a.grp1_imm8(4, RAX, 3, false);
    b.jcc(Cond::Z, tail, false, "jz .tail");
    b.bind(c1_loop);
    b.context("wave.loop %j: store(Y, %j, ffma(%va, load(X, %j), load(Y, %j)))",
              "proof.affine_bounds(%j + W - 1 < N); req proof.align(X|Y, 32); ensures Y'[i] == fma(alpha, X[i], Y[i])");
    a.vmovaps_load(0, Mem{R8, -1, 1, 0});
    a.vfmadd231ps(0, 5, RM::m(Mem{RDX, -1, 1, 0}));
    a.vmovaps_store(Mem{R8, -1, 1, 0}, 0);
    a.grp1_imm8(0, RDX, 32, true);
    a.grp1_imm8(0, R8, 32, true);
    a.dec_r(RAX, false);
    b.jcc_auto(Cond::NZ, c1_loop, "jnz .cleanup8");

    // ---- masked tail ---------------------------------------------------------------------------------
    b.bind(tail);
    b.context("%m = lane_lt(iota<W>, N mod W)", "proof.affine_bounds(masked(%m, align_down(N, W) + lane) < N)");
    a.grp1_imm8(4, RCX, 7, false);
    b.jcc(Cond::Z, fenced_exit, false, "jz .exit");
    a.vmovd_from_gp32(4, RCX);
    a.vpbroadcastd(4, 4);
    a.vpcmpgtd(4, 4, RM::m(Mem{R10, -1, 1, abi::kIotaOffset}));
    b.context("masked_load(Y | X, align_down(N, W), %m)  [fault-suppressed vmaskmovps]",
              "region<f32,N>: zero bytes read past X[N-1] / Y[N-1]");
    a.vmaskmovps_load(0, 4, Mem{R8, -1, 1, 0});
    a.vmaskmovps_load(1, 4, Mem{RDX, -1, 1, 0});
    b.context("masked_store(Y, align_down(N, W), %m, ffma(%va, X, Y))",
              "ensures Y'[i] == fma(alpha, X[i], Y[i]); zero bytes written past Y[N-1]");
    a.vfmadd231ps(0, 5, RM::r(1));
    a.vmaskmovps_store(Mem{R8, -1, 1, 0}, 4, 0);

    // ---- fenced exit (single entry point: the sfence) --------------------------------------------------
    b.bind(fenced_exit);
    b.context("fence.store(Y): sfence; return", "abi.sfence_before_ret: non-temporal stores globally visible; vzeroupper_before_ret");
    a.sfence();
    a.vzeroupper();
    a.ret();
    b.finalize();

    CompiledKernel k;
    k.unit_name = "axpy_f32_aot";
    k.template_name = std::string(kAxpyAotTemplate);
    k.abi = abi::KernelAbi::AxpyF32;
    k.code = std::move(b.bytes);
    k.provenance = std::move(b.provenance);
    const RegimeLoop* hot = &loops.front();
    for (const RegimeLoop& l : loops) {
        if (l.name == "loop32.nt_stream") hot = &l;
    }
    k.hot_loop_offset = hot->offset;
    k.hot_loop_bytes = hot->bytes;
    k.loops = std::move(loops);
    k.regime_plan = std::format("N=0..{}: l1_direct_4x; N={}..{}: 4x+prefetcht0[X|Y+{}]; N>={}: 4x+vmovntps(Y) nt_stream; "
                                "exit sfence;vzeroupper;ret",
                                kAxpyAotL1MaxN, kAxpyAotL1MaxN + 1, kAxpyAotL2MaxN, kAxpyAotPrefetchBytes, kAxpyAotL2MaxN + 1);
    return k;
}

}  // namespace templates

using templates::emit_gemm_micro_6x16_f32;

// Generic @wave SSA compiler (src/jot_wave_compiler.hpp, included at the end of this file).
inline std::expected<CompiledKernel, std::string> compile_wave(const UnitIR& ir);

// Selects and instantiates the template named by the IR -- or, for `uop.lower(wave_ssa)`,
// compiles the unit's @wave SSA graph directly. The TCB still re-verifies the result: a bug
// or a malicious template / compiler here can only cause a rejection, never execution.
inline std::expected<CompiledKernel, std::string> compile_unit(const UnitIR& ir) {
    const Directive* unit = ir.find("unit");
    const Directive* si = ir.find("silicon");
    if (!unit || !si) return std::unexpected(std::string("IR lacks @unit or @silicon"));
    size_t n_tmpl = 0, n_lower = 0;
    for (const Stmt& s : si->body) {
        n_tmpl += s.head.starts_with("uop.template(");
        n_lower += s.head.starts_with("uop.lower(");
    }
    if (n_lower != 0) {
        if (n_tmpl != 0 || n_lower != 1) {
            return std::unexpected(std::string("@silicon must declare exactly one of uop.template(...) / uop.lower(wave_ssa)"));
        }
        return compile_wave(ir);
    }
    std::string tmpl, reg_graph;
    std::vector<std::string> spill_frames;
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
        if (s.head.starts_with("abi.spill_frame")) spill_frames.push_back(s.head);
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
        } else if (tmpl == templates::kGemmMicroTemplate) {
            if (fp_mode != "fp.mode(bounded_reassoc, ftz_daz=off)") {
                return std::unexpected(std::format("template '{}' contracts into FMA and leaves MXCSR untouched: "
                                                   "requires fp.mode(bounded_reassoc, ftz_daz=off), IR has '{}'", tmpl, fp_mode));
            }
            if (spill_frames.size() != 1 || spill_frames[0] != templates::kGemmMicroFrame) {
                return std::unexpected(std::format("template '{}' requires exactly '{}'", tmpl, templates::kGemmMicroFrame));
            }
            // The template emits one fixed program: refuse any @wave it does not implement
            // (e.g. scaling by beta instead of alpha, or a different trip witness).
            const Directive* wave = ir.find("wave");
            std::string body;
            if (wave) templates::render_stmts(wave->body, 0, body);
            if (ir.count("wave") != 1 || wave->header != templates::kGemmMicroWaveHeader || body != templates::kGemmMicroWave) {
                return std::unexpected(std::format("template '{}' implements exactly the canonical 6x16 @wave program "
                                                   "(fma chain, fmul by broadcast(alpha), beta_is_zero / ffma(broadcast(beta), C) stores)",
                                                   tmpl));
            }
            k = templates::emit_gemm_micro_6x16_f32({}, align);
            expected_abi = templates::kGemmMicroAbi;
        } else if (tmpl == templates::kAxpyAotTemplate) {
            // One rounding per element (vfmadd231ps) and MXCSR untouched: strict_ieee, ftz_daz=off only.
            if (fp_mode != "fp.mode(strict_ieee, ftz_daz=off)") {
                return std::unexpected(std::format("template '{}' computes fma(alpha, X[i], Y[i]) exactly and leaves MXCSR "
                                                   "untouched: requires fp.mode(strict_ieee, ftz_daz=off), IR has '{}'", tmpl, fp_mode));
            }
            const Directive* wave = ir.find("wave");
            std::string body;
            if (wave) templates::render_stmts(wave->body, 0, body);
            if (ir.count("wave") != 1 || wave->header != templates::kAxpyAotWaveHeader || body != templates::kAxpyAotWave) {
                return std::unexpected(std::format("template '{}' implements exactly the canonical three-regime axpy @wave program "
                                                   "(l1_direct / prefetch_t0 / nt_stream, 1x cleanup, masked tail, fence.store)", tmpl));
            }
            k = templates::axpy_f32_aot(align);
            expected_abi = templates::kAxpyAotAbi;
        } else if (auto fk = templates::filter_template(tmpl, align)) {
            if (fp_mode != "fp.mode(strict_ieee, ftz_daz=off)" && fp_mode != "fp.mode(bounded_reassoc, ftz_daz=off)") {
                return std::unexpected(std::format("template '{}' leaves MXCSR untouched: requires ftz_daz=off, IR has '{}'",
                                                   tmpl, fp_mode));
            }
            k = std::move(*fk);
            expected_abi = templates::kFilterAbi;
        } else {
            return std::unexpected(std::format("unknown uop.template '{}'", tmpl));
        }
        if (tmpl != templates::kGemmMicroTemplate && !spill_frames.empty()) {
            return std::unexpected(std::format("template '{}' is a zero-stack leaf: abi.spill_frame is not allowed", tmpl));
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
#endif  // JOT_GENESIS_ONLY: kernel templates, compile_unit

}  // namespace jot

#include "jot_wave_compiler.hpp"
