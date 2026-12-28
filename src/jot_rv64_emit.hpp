// jot_rv64_emit.hpp -- v0.2.1 Untrusted Generic @wave -> RISC-V 64 (RV64GC + RVV 1.0) Compiler & Zero-Linker EM_RISCV ELF64 Emitter
//
// Zero external assembler, linker, or LLVM dependency.
// Every emitted machine-code buffer is independently verified by jot_rv64_tcb.hpp (JOT-RV64-CERT/1)
// before being wrapped into EM_RISCV ELF64 (elf-obj / elf-so / elf-exe) or executed in emulate_rv64().
#pragma once

#include "jot_ir.hpp"
#include "jot_rv64_tcb.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace jot::rv64 {

enum class RvValType : uint8_t {
    Void,
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
    V8F32,
    V4F64,
    V8U32,
    V4U64,
    Mask8,
    Mask4,
    Region,
    RegionMut
};

struct RvParamInfo {
    std::string name;
    RvValType type = RvValType::U64;
    RvValType elem_type = RvValType::U8;  // for Region / RegionMut
    uint32_t reg_index = 0;               // LP64D a0..a7 (10..17) or fa0..fa7 (10..17)
    bool is_fp_reg = false;
};

struct Rv64CompiledUnit {
    std::string unit;
    std::string symbol;
    std::string lowering = "generic @wave -> RV64IMFD + RVV 1.0 (VLEN=256)";
    RvValType ret_type = RvValType::Void;
    std::vector<RvParamInfo> params;
    std::vector<uint8_t> code;
    Rv64VerifyPolicy policy;
    Rv64Certificate cert;
};

// ============================================================================
// 1. Minimal RV64IMFD + RVV 1.0 Machine-Code Assembler (32-bit LE instructions)
// ============================================================================
class Rv64Asm {
public:
    std::vector<uint8_t> buf;

    size_t pos() const noexcept { return buf.size(); }

    void emit32(uint32_t w) {
        buf.push_back(uint8_t(w & 0xFFu));
        buf.push_back(uint8_t((w >> 8) & 0xFFu));
        buf.push_back(uint8_t((w >> 16) & 0xFFu));
        buf.push_back(uint8_t((w >> 24) & 0xFFu));
    }

    void patch32(size_t off, uint32_t w) {
        buf[off] = uint8_t(w & 0xFFu);
        buf[off + 1] = uint8_t((w >> 8) & 0xFFu);
        buf[off + 2] = uint8_t((w >> 16) & 0xFFu);
        buf[off + 3] = uint8_t((w >> 24) & 0xFFu);
    }

    static uint32_t enc_r(uint32_t opc, uint32_t rd, uint32_t f3, uint32_t rs1, uint32_t rs2, uint32_t f7) noexcept {
        return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | opc;
    }
    static uint32_t enc_i(uint32_t opc, uint32_t rd, uint32_t f3, uint32_t rs1, int32_t imm) noexcept {
        return ((uint32_t(imm) & 0xFFFu) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | opc;
    }
    static uint32_t enc_s(uint32_t opc, uint32_t f3, uint32_t rs1, uint32_t rs2, int32_t imm) noexcept {
        const uint32_t u = uint32_t(imm) & 0xFFFu;
        return ((u >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((u & 0x1Fu) << 7) | opc;
    }
    static uint32_t enc_b(uint32_t f3, uint32_t rs1, uint32_t rs2, int32_t off) noexcept {
        const uint32_t u = uint32_t(off);
        return (((u >> 12) & 1u) << 31) | (((u >> 5) & 0x3Fu) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
               (((u >> 1) & 0xFu) << 8) | (((u >> 11) & 1u) << 7) | 0x63u;
    }
    static uint32_t enc_j(uint32_t rd, int32_t off) noexcept {
        const uint32_t u = uint32_t(off);
        return (((u >> 20) & 1u) << 31) | (((u >> 1) & 0x3FFu) << 21) | (((u >> 11) & 1u) << 20) |
               (((u >> 12) & 0xFFu) << 12) | (rd << 7) | 0x6Fu;
    }
    static uint32_t enc_u(uint32_t opc, uint32_t rd, uint32_t imm20) noexcept {
        return (imm20 & 0xFFFFF000u) | (rd << 7) | opc;
    }

    // RV64I / M
    void ret() { emit32(0x00008067u); }
    void lui(uint32_t rd, uint32_t hi20_shifted) { emit32(enc_u(0x37u, rd, hi20_shifted)); }
    void addi(uint32_t rd, uint32_t rs1, int32_t imm) { emit32(enc_i(0x13u, rd, 0, rs1, imm)); }
    void slti(uint32_t rd, uint32_t rs1, int32_t imm) { emit32(enc_i(0x13u, rd, 2, rs1, imm)); }
    void sltiu(uint32_t rd, uint32_t rs1, int32_t imm) { emit32(enc_i(0x13u, rd, 3, rs1, imm)); }
    void xori(uint32_t rd, uint32_t rs1, int32_t imm) { emit32(enc_i(0x13u, rd, 4, rs1, imm)); }
    void ori(uint32_t rd, uint32_t rs1, int32_t imm) { emit32(enc_i(0x13u, rd, 6, rs1, imm)); }
    void andi(uint32_t rd, uint32_t rs1, int32_t imm) { emit32(enc_i(0x13u, rd, 7, rs1, imm)); }
    void slli(uint32_t rd, uint32_t rs1, uint32_t sh) { emit32(enc_i(0x13u, rd, 1, rs1, int32_t(sh & 63u))); }
    void srli(uint32_t rd, uint32_t rs1, uint32_t sh) { emit32(enc_i(0x13u, rd, 5, rs1, int32_t(sh & 63u))); }
    void srai(uint32_t rd, uint32_t rs1, uint32_t sh) { emit32(enc_i(0x13u, rd, 5, rs1, int32_t(0x400u | (sh & 63u)))); }
    void addiw(uint32_t rd, uint32_t rs1, int32_t imm) { emit32(enc_i(0x1Bu, rd, 0, rs1, imm)); }
    void mv(uint32_t rd, uint32_t rs1) { if (rd != rs1) addi(rd, rs1, 0); }

    void add(uint32_t rd, uint32_t a, uint32_t b) { emit32(enc_r(0x33u, rd, 0, a, b, 0x00u)); }
    void sub(uint32_t rd, uint32_t a, uint32_t b) { emit32(enc_r(0x33u, rd, 0, a, b, 0x20u)); }
    void sll(uint32_t rd, uint32_t a, uint32_t b) { emit32(enc_r(0x33u, rd, 1, a, b, 0x00u)); }
    void slt(uint32_t rd, uint32_t a, uint32_t b) { emit32(enc_r(0x33u, rd, 2, a, b, 0x00u)); }
    void sltu(uint32_t rd, uint32_t a, uint32_t b) { emit32(enc_r(0x33u, rd, 3, a, b, 0x00u)); }
    void xor_(uint32_t rd, uint32_t a, uint32_t b) { emit32(enc_r(0x33u, rd, 4, a, b, 0x00u)); }
    void srl(uint32_t rd, uint32_t a, uint32_t b) { emit32(enc_r(0x33u, rd, 5, a, b, 0x00u)); }
    void sra(uint32_t rd, uint32_t a, uint32_t b) { emit32(enc_r(0x33u, rd, 5, a, b, 0x20u)); }
    void or_(uint32_t rd, uint32_t a, uint32_t b) { emit32(enc_r(0x33u, rd, 6, a, b, 0x00u)); }
    void and_(uint32_t rd, uint32_t a, uint32_t b) { emit32(enc_r(0x33u, rd, 7, a, b, 0x00u)); }
    void mul(uint32_t rd, uint32_t a, uint32_t b) { emit32(enc_r(0x33u, rd, 0, a, b, 0x01u)); }
    void div_(uint32_t rd, uint32_t a, uint32_t b) { emit32(enc_r(0x33u, rd, 4, a, b, 0x01u)); }
    void divu(uint32_t rd, uint32_t a, uint32_t b) { emit32(enc_r(0x33u, rd, 5, a, b, 0x01u)); }
    void rem(uint32_t rd, uint32_t a, uint32_t b) { emit32(enc_r(0x33u, rd, 6, a, b, 0x01u)); }
    void remu(uint32_t rd, uint32_t a, uint32_t b) { emit32(enc_r(0x33u, rd, 7, a, b, 0x01u)); }

    void lb(uint32_t rd, uint32_t rs1, int32_t off) { emit32(enc_i(0x03u, rd, 0, rs1, off)); }
    void lh(uint32_t rd, uint32_t rs1, int32_t off) { emit32(enc_i(0x03u, rd, 1, rs1, off)); }
    void lw(uint32_t rd, uint32_t rs1, int32_t off) { emit32(enc_i(0x03u, rd, 2, rs1, off)); }
    void ld(uint32_t rd, uint32_t rs1, int32_t off) { emit32(enc_i(0x03u, rd, 3, rs1, off)); }
    void lbu(uint32_t rd, uint32_t rs1, int32_t off) { emit32(enc_i(0x03u, rd, 4, rs1, off)); }
    void lhu(uint32_t rd, uint32_t rs1, int32_t off) { emit32(enc_i(0x03u, rd, 5, rs1, off)); }
    void lwu(uint32_t rd, uint32_t rs1, int32_t off) { emit32(enc_i(0x03u, rd, 6, rs1, off)); }
    void sb(uint32_t rs2, uint32_t rs1, int32_t off) { emit32(enc_s(0x23u, 0, rs1, rs2, off)); }
    void sh(uint32_t rs2, uint32_t rs1, int32_t off) { emit32(enc_s(0x23u, 1, rs1, rs2, off)); }
    void sw(uint32_t rs2, uint32_t rs1, int32_t off) { emit32(enc_s(0x23u, 2, rs1, rs2, off)); }
    void sd(uint32_t rs2, uint32_t rs1, int32_t off) { emit32(enc_s(0x23u, 3, rs1, rs2, off)); }

    void flw(uint32_t fd, uint32_t rs1, int32_t off) { emit32(enc_i(0x07u, fd, 2, rs1, off)); }
    void fld(uint32_t fd, uint32_t rs1, int32_t off) { emit32(enc_i(0x07u, fd, 3, rs1, off)); }
    void fsw(uint32_t fs2, uint32_t rs1, int32_t off) { emit32(enc_s(0x27u, 2, rs1, fs2, off)); }
    void fsd(uint32_t fs2, uint32_t rs1, int32_t off) { emit32(enc_s(0x27u, 3, rs1, fs2, off)); }

    // Materialize arbitrary signed/unsigned 64-bit constant into rd (zero data pool loads)
    void li32(uint32_t rd, int32_t val) {
        if (val >= -2048 && val <= 2047) {
            addi(rd, 0, val);
            return;
        }
        const int32_t lo = (val << 20) >> 20;
        const uint32_t hi = uint32_t(val - lo);
        lui(rd, hi);
        if (lo != 0) addiw(rd, rd, lo);
    }
    void li64(uint32_t rd, uint64_t val) {
        const int64_t sv = int64_t(val);
        if (sv >= -2048 && sv <= 2047) {
            addi(rd, 0, int32_t(sv));
            return;
        }
        if (sv >= INT32_MIN && sv <= INT32_MAX) {
            li32(rd, int32_t(sv));
            return;
        }
        // Split into upper 32 + 3 chunks of 11/11/10 bits cleanly
        const uint32_t hi32 = uint32_t(val >> 32);
        li32(rd, int32_t(hi32));
        slli(rd, rd, 11);
        ori(rd, rd, int32_t((val >> 21) & 0x7FFu));
        slli(rd, rd, 11);
        ori(rd, rd, int32_t((val >> 10) & 0x7FFu));
        slli(rd, rd, 10);
        ori(rd, rd, int32_t(val & 0x3FFu));
    }

    // RV64FD
    void opfp(uint32_t f5, uint32_t fmt, uint32_t rd, uint32_t rs1, uint32_t rs2, uint32_t f3 = 0) {
        emit32(enc_r(0x53u, rd, f3, rs1, rs2, (f5 << 2) | fmt));
    }
    void fmadd(uint32_t fmt, uint32_t rd, uint32_t rs1, uint32_t rs2, uint32_t rs3) {
        emit32((rs3 << 27) | (fmt << 25) | (rs2 << 20) | (rs1 << 15) | (0u << 12) | (rd << 7) | 0x43u);
    }
    void fmv_w_x(uint32_t fd, uint32_t rs1) { opfp(0x1Eu, 0, fd, rs1, 0, 0); }
    void fmv_d_x(uint32_t fd, uint32_t rs1) { opfp(0x1Eu, 1, fd, rs1, 0, 0); }
    void fmv_x_w(uint32_t rd, uint32_t fs1) { opfp(0x1Cu, 0, rd, fs1, 0, 0); }
    void fmv_x_d(uint32_t rd, uint32_t fs1) { opfp(0x1Cu, 1, rd, fs1, 0, 0); }
    void fmv_s(uint32_t fd, uint32_t fs1) { if (fd != fs1) opfp(0x04u, 0, fd, fs1, fs1, 0); }
    void fmv_d(uint32_t fd, uint32_t fs1) { if (fd != fs1) opfp(0x04u, 1, fd, fs1, fs1, 0); }

    // RVV 1.0 (e32/e64, m2, tu, mu — VLA across VLEN=128/256/512+ with tail-undisturbed masked ops)
    void vsetivli(uint32_t rd, uint32_t uimm5, bool is_e64) {
        const uint32_t vtypei = ((is_e64 ? 3u : 2u) << 3) | 1u;  // tu, mu, e32/e64, m2
        emit32((3u << 30) | (vtypei << 20) | ((uimm5 & 0x1Fu) << 15) | (7u << 12) | (rd << 7) | 0x57u);
    }
    void vsetvli(uint32_t rd, uint32_t rs1, bool is_e64) {
        const uint32_t vtypei = ((is_e64 ? 3u : 2u) << 3) | 1u;  // tu, mu, e32/e64, m2
        emit32((0u << 31) | (vtypei << 20) | (rs1 << 15) | (7u << 12) | (rd << 7) | 0x57u);
    }
    void vle(uint32_t vd, uint32_t rs1, bool is_e64) {
        emit32((0x020u << 20) | (rs1 << 15) | ((is_e64 ? 7u : 6u) << 12) | (vd << 7) | 0x07u);
    }
    void vse(uint32_t vs3, uint32_t rs1, bool is_e64) {
        emit32((0x020u << 20) | (rs1 << 15) | ((is_e64 ? 7u : 6u) << 12) | (vs3 << 7) | 0x27u);
    }
    void opv(uint32_t f6, bool vm, uint32_t vs2, uint32_t rs1, uint32_t f3, uint32_t vd) {
        emit32((f6 << 26) | ((vm ? 1u : 0u) << 25) | (vs2 << 20) | (rs1 << 15) | (f3 << 12) | (vd << 7) | 0x57u);
    }

    size_t emit_branch_placeholder(uint32_t f3, uint32_t rs1, uint32_t rs2) {
        const size_t at = pos();
        emit32(enc_b(f3, rs1, rs2, 0));
        return at;
    }
    void patch_branch(size_t at, size_t target) {
        const uint32_t old = detail::rd_u32(buf, at);
        const uint32_t f3 = (old >> 12) & 0x7u;
        const uint32_t rs1 = (old >> 15) & 0x1Fu;
        const uint32_t rs2 = (old >> 20) & 0x1Fu;
        patch32(at, enc_b(f3, rs1, rs2, int32_t(int64_t(target) - int64_t(at))));
    }
    size_t emit_j_placeholder() {
        const size_t at = pos();
        emit32(enc_j(0, 0));
        return at;
    }
    void patch_j(size_t at, size_t target) { patch32(at, enc_j(0, int32_t(int64_t(target) - int64_t(at)))); }
};

namespace detail {

inline std::string_view trim_sv(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.remove_suffix(1);
    return s;
}

inline std::vector<std::string> split_top_args(std::string_view s) {
    std::vector<std::string> out;
    int dep = 0;
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '(' || c == '<' || c == '[') ++dep;
        else if (c == ')' || c == '>' || c == ']') --dep;
        else if (c == ',' && dep == 0) {
            out.emplace_back(trim_sv(s.substr(start, i - start)));
            start = i + 1;
        }
    }
    const auto tail = trim_sv(s.substr(start));
    if (!tail.empty()) out.emplace_back(tail);
    return out;
}

inline std::optional<RvValType> parse_rv_type(std::string_view t) {
    t = trim_sv(t);
    if (t == "void") return RvValType::Void;
    if (t == "bool") return RvValType::Bool;
    if (t == "u8") return RvValType::U8;
    if (t == "i8") return RvValType::I8;
    if (t == "u16") return RvValType::U16;
    if (t == "i16") return RvValType::I16;
    if (t == "u32") return RvValType::U32;
    if (t == "i32") return RvValType::I32;
    if (t == "u64") return RvValType::U64;
    if (t == "i64") return RvValType::I64;
    if (t == "f32") return RvValType::F32;
    if (t == "f64") return RvValType::F64;
    if (t == "v<8,f32>") return RvValType::V8F32;
    if (t == "v<4,f64>") return RvValType::V4F64;
    if (t == "v<8,u32>" || t == "v<8,i32>") return RvValType::V8U32;
    if (t == "v<4,u64>" || t == "v<4,i64>") return RvValType::V4U64;
    if (t == "mask<8>") return RvValType::Mask8;
    if (t == "mask<4>") return RvValType::Mask4;
    return std::nullopt;
}

inline bool is_vec_type(RvValType t) noexcept {
    return t == RvValType::V8F32 || t == RvValType::V4F64 || t == RvValType::V8U32 || t == RvValType::V4U64;
}
inline bool is_fp_scalar(RvValType t) noexcept { return t == RvValType::F32 || t == RvValType::F64; }
inline bool is_mask_type(RvValType t) noexcept { return t == RvValType::Mask8 || t == RvValType::Mask4; }
inline uint32_t elem_bytes(RvValType t) noexcept {
    switch (t) {
        case RvValType::Bool:
        case RvValType::U8:
        case RvValType::I8: return 1;
        case RvValType::U16:
        case RvValType::I16: return 2;
        case RvValType::U32:
        case RvValType::I32:
        case RvValType::F32: return 4;
        default: return 8;
    }
}

struct ParsedCall {
    std::string name;
    std::vector<std::string> args;
};

inline std::optional<ParsedCall> parse_rv_call(std::string_view s) {
    s = trim_sv(s);
    const size_t lp = s.find('(');
    if (lp == std::string_view::npos || !s.ends_with(")")) return std::nullopt;
    ParsedCall c;
    c.name = std::string(trim_sv(s.substr(0, lp)));
    c.args = split_top_args(s.substr(lp + 1, s.size() - lp - 2));
    return c;
}

class Rv64Compiler {
public:
    explicit Rv64Compiler(const UnitIR& ir) : ir_(ir) {}

    std::expected<Rv64CompiledUnit, std::string> compile() {
        Rv64CompiledUnit out;
        const Directive* du = ir_.find("unit");
        const Directive* dax = ir_.find("axiom");
        const Directive* dw = ir_.find("wave");
        if (!du || !dax || !dw) return std::unexpected("rv64: missing @unit, @axiom, or @wave");
        out.unit = std::string(trim_sv(du->header));
        out.symbol = "jot_" + out.unit;

        for (const Directive& d : ir_.directives) {
            if (d.name == "cap.grant" && trim_sv(d.header) != "(none)") {
                return std::unexpected("rv64: only pure @cap.grant(none) units are supported");
            }
            if (d.name == "fn") return std::unexpected("rv64: @fn multi-function call graphs not yet supported");
        }
        if (const Directive* dt = ir_.find("topology")) {
            for (const Stmt& s : dt->body) {
                if (trim_sv(s.head).starts_with("gpu.block(")) return std::unexpected("rv64: gpu.block unit has no CPU lowering");
            }
        }

        // Parse @axiom signature & RT contracts
        if (auto r = parse_axiom(*dax, out); !r) return std::unexpected(r.error());

        // Pre-scan statement use counts so vector/scalar registers are reclaimed promptly without spilling
        scan_uses(dw->body);

        // Build body into a temporary assembler so we know exact callee-saved regs + stack spill frame
        Rv64Asm body;
        a_ = &body;

        // Bind incoming LP64D arguments (move volatile a0..a7 / fa0..fa7 into saved regs s0..s7 / fs0..fs7
        // so loops and expressions never clobber arguments).
        for (const RvParamInfo& p : out.params) {
            ValLoc loc;
            loc.type = p.type;
            loc.elem_type = p.elem_type;
            if (p.is_fp_reg) {
                const uint32_t sr = alloc_saved_fpr();
                if (p.type == RvValType::F32) a_->fmv_s(sr, p.reg_index);
                else a_->fmv_d(sr, p.reg_index);
                loc.reg = sr;
            } else {
                const uint32_t sr = alloc_saved_gpr();
                a_->mv(sr, p.reg_index);
                loc.reg = sr;
            }
            vals_[p.name] = loc;
        }

        // Compile @wave body statements
        if (auto r = emit_stmts(dw->body, nullptr); !r) return std::unexpected(r.error());

        // Assemble final code with verified canonical prologue/epilogue if any saved regs or spills were used
        const size_t nsaved = used_saved_gprs_.size() + used_saved_fprs_.size();
        const uint32_t saved_bytes = uint32_t(nsaved * 8u);
        const uint32_t raw_frame = saved_bytes + spill_bytes_;
        const uint32_t frame_bytes = raw_frame == 0 ? 0u : ((raw_frame + 15u) & ~15u);

        Rv64Asm final_asm;
        if (frame_bytes > 0) {
            final_asm.addi(2, 2, -int32_t(frame_bytes));
            int32_t soff = 0;
            for (uint32_t g : used_saved_gprs_) { final_asm.sd(g, 2, soff); soff += 8; }
            for (uint32_t f : used_saved_fprs_) { final_asm.fsd(f, 2, soff); soff += 8; }
        }
        const size_t prologue_bytes = final_asm.pos();
        // Relocate spill offsets inside body (they were encoded relative to 0 -> shift by saved_bytes!)
        if (saved_bytes > 0) {
            for (const SpillPatch& sp : spill_patches_) {
                const uint32_t w = rd_u32(body.buf, sp.off);
                const int32_t new_off = sp.slot_off + int32_t(saved_bytes);
                if (sp.is_store) {
                    const uint32_t opc = w & 0x7Fu;
                    const uint32_t f3 = (w >> 12) & 0x7u;
                    const uint32_t rs1 = (w >> 15) & 0x1Fu;
                    const uint32_t rs2 = (w >> 20) & 0x1Fu;
                    body.patch32(sp.off, Rv64Asm::enc_s(opc, f3, rs1, rs2, new_off));
                } else {
                    const uint32_t opc = w & 0x7Fu;
                    const uint32_t rd = (w >> 7) & 0x1Fu;
                    const uint32_t f3 = (w >> 12) & 0x7u;
                    const uint32_t rs1 = (w >> 15) & 0x1Fu;
                    body.patch32(sp.off, Rv64Asm::enc_i(opc, rd, f3, rs1, new_off));
                }
            }
        }
        final_asm.buf.insert(final_asm.buf.end(), body.buf.begin(), body.buf.end());
        // Patch return jump(s) to unified epilogue
        const size_t epilogue_pc = final_asm.pos();
        for (size_t joff : ret_jumps_) {
            final_asm.patch_j(prologue_bytes + joff, epilogue_pc);
        }
        if (frame_bytes > 0) {
            int32_t soff = int32_t(saved_bytes);
            for (auto it = used_saved_fprs_.rbegin(); it != used_saved_fprs_.rend(); ++it) {
                soff -= 8;
                final_asm.fld(*it, 2, soff);
            }
            for (auto it = used_saved_gprs_.rbegin(); it != used_saved_gprs_.rend(); ++it) {
                soff -= 8;
                final_asm.ld(*it, 2, soff);
            }
            final_asm.addi(2, 2, int32_t(frame_bytes));
        }
        final_asm.ret();

        out.code = std::move(final_asm.buf);
        out.policy.allow_frame = true;
        out.policy.max_frame_bytes = 4096;
        out.cert = verify_rv64_machine_code(out.code, merkle_root(ir_), out.policy);
        if (!out.cert.verified) {
            std::string why = "JOT-RV64-CERT/1 rejected emitted RV64 code:";
            for (const Diagnostic& d : out.cert.diagnostics) why += std::format(" [{} {}: {}]", d.code, d.where, d.message);
            return std::unexpected(why);
        }
        return out;
    }

private:
    struct ValLoc {
        RvValType type = RvValType::U64;
        RvValType elem_type = RvValType::U8;
        uint32_t reg = 0;         // GPR (5..31), FPR (0..31), or VREG (1..28)
        int32_t spill_off = -1;   // >= 0 if spilled in stack scratch
        uint32_t scope_depth = 0; // loop nesting depth where value was defined
        std::string mask_rem_var; // for Mask8/Mask4: name of scalar rem count if from mask.lt_u32(iota, rem)
        bool is_fp_mask = false;  // true if mask produced by vmflt.vv (stored in a vector mask reg)
    };
    struct SpillPatch {
        size_t off = 0;
        int32_t slot_off = 0;
        bool is_store = false;
    };
    struct LoopCtx {
        bool is_if = false;
        std::vector<std::string> targets;  // carried or result SSA names
        std::vector<ValLoc> dst_locs;
        std::vector<size_t> cond_exits;    // wave.while exits
        bool yielded = false;
    };

    const UnitIR& ir_;
    Rv64Asm* a_ = nullptr;
    RvValType ret_type_ = RvValType::Void;
    std::map<std::string, ValLoc, std::less<>> vals_;
    std::map<std::string, uint32_t, std::less<>> use_count_;
    std::vector<uint32_t> used_saved_gprs_;
    std::vector<uint32_t> used_saved_fprs_;
    uint32_t free_vreg_mask_ = 0x05555554u;  // 13 even m2 groups v2..v26 free (v0 = mask, v28/v30 = m2 scratch)
    bool vreg_exhausted_ = false;
    uint32_t spill_bytes_ = 0;
    std::vector<SpillPatch> spill_patches_;
    std::vector<size_t> ret_jumps_;
    uint32_t cur_vl_ = 0;
    bool cur_e64_ = false;
    uint32_t cur_depth_ = 0;
    // Fixed scratch registers (never allocated to SSA values):
    //   GPR scratch: t3(28), t4(29), t5(30), t6(31)
    //   FPR scratch: ft8(28), ft9(29), ft10(30), ft11(31)
    //   VREG scratch: v0(mask), even m2 pairs v28, v30
    static constexpr uint32_t kT0 = 5, kT1 = 6, kT2 = 7, kT3 = 28, kT4 = 29, kT5 = 30, kT6 = 31;
    static constexpr uint32_t kFT8 = 28, kFT9 = 29, kFT10 = 30, kFT11 = 31;
    static constexpr uint32_t kVScr0 = 28, kVScr1 = 30;

    uint32_t alloc_saved_gpr() {
        static constexpr uint32_t kPool[12] = {8, 9, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27};
        if (used_saved_gprs_.size() < 12) {
            const uint32_t r = kPool[used_saved_gprs_.size()];
            used_saved_gprs_.push_back(r);
            return r;
        }
        return 0;  // caller will spill
    }
    uint32_t alloc_saved_fpr() {
        static constexpr uint32_t kPool[12] = {8, 9, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27};
        if (used_saved_fprs_.size() < 12) {
            const uint32_t r = kPool[used_saved_fprs_.size()];
            used_saved_fprs_.push_back(r);
            return r;
        }
        return 0;
    }

    int32_t alloc_spill_slot() {
        const int32_t off = int32_t(spill_bytes_);
        spill_bytes_ += 8;
        return off;
    }

    ValLoc alloc_loc(RvValType ty) {
        ValLoc l;
        l.type = ty;
        l.scope_depth = cur_depth_;
        if (is_vec_type(ty) || is_mask_type(ty)) {
            for (uint32_t v = 2; v <= 26; v += 2) {
                if ((free_vreg_mask_ & (1u << v)) != 0u) {
                    free_vreg_mask_ &= ~(1u << v);
                    l.reg = v;
                    return l;
                }
            }
            vreg_exhausted_ = true;
            l.reg = 26;
            return l;
        }
        if (is_fp_scalar(ty)) {
            const uint32_t r = alloc_saved_fpr();
            if (r != 0) l.reg = r;
            else l.spill_off = alloc_spill_slot();
            return l;
        }
        const uint32_t r = alloc_saved_gpr();
        if (r != 0) l.reg = r;
        else l.spill_off = alloc_spill_slot();
        return l;
    }

    void release_if_dead(const std::string& name) {
        auto uit = use_count_.find(name);
        if (uit == use_count_.end()) return;
        if (uit->second > 0) --uit->second;
        if (uit->second == 0) {
            auto vit = vals_.find(name);
            if (vit != vals_.end() && vit->second.scope_depth == cur_depth_ &&
                (is_vec_type(vit->second.type) || is_mask_type(vit->second.type)) &&
                vit->second.reg >= 2 && vit->second.reg <= 26 && (vit->second.reg & 1u) == 0u) {
                free_vreg_mask_ |= (1u << vit->second.reg);
            }
        }
    }

    void scan_uses(const std::vector<Stmt>& body) {
        for (const Stmt& s : body) {
            const std::string_view h = trim_sv(s.head);
            if (h.starts_with("proof.")) continue;
            size_t start = 0;
            if (const size_t eq = h.find(" = "); eq != std::string_view::npos && !h.starts_with("wave.for ") && !h.starts_with("wave.while ")) {
                start = eq + 3;
            }
            for (size_t i = start; i < h.size(); ++i) {
                if (h[i] == '%') {
                    size_t j = i + 1;
                    while (j < h.size() && ((h[j] >= 'a' && h[j] <= 'z') || (h[j] >= 'A' && h[j] <= 'Z') ||
                                            (h[j] >= '0' && h[j] <= '9') || h[j] == '_')) {
                        ++j;
                    }
                    use_count_[std::string(h.substr(i, j - i))] += 1u;
                    i = j - 1;
                }
            }
            if (s.has_block) scan_uses(s.body);
        }
    }

    void ensure_vconfig(uint32_t vl, bool e64) {
        if (cur_vl_ != vl || cur_e64_ != e64) {
            a_->vsetivli(0, vl, e64);
            cur_vl_ = vl;
            cur_e64_ = e64;
        }
    }

    void emit_load_spill_gpr(uint32_t dst, int32_t slot_off) {
        spill_patches_.push_back({a_->pos(), slot_off, false});
        a_->ld(dst, 2, slot_off);
    }
    void emit_store_spill_gpr(uint32_t src, int32_t slot_off) {
        spill_patches_.push_back({a_->pos(), slot_off, true});
        a_->sd(src, 2, slot_off);
    }
    void emit_load_spill_fpr(uint32_t dst, int32_t slot_off, bool is_f64) {
        spill_patches_.push_back({a_->pos(), slot_off, false});
        if (is_f64) a_->fld(dst, 2, slot_off);
        else a_->flw(dst, 2, slot_off);
    }
    void emit_store_spill_fpr(uint32_t src, int32_t slot_off, bool is_f64) {
        spill_patches_.push_back({a_->pos(), slot_off, true});
        if (is_f64) a_->fsd(src, 2, slot_off);
        else a_->fsw(src, 2, slot_off);
    }

    std::expected<uint32_t, std::string> load_gpr(const std::string& arg, uint32_t scratch) {
        const std::string_view sv = trim_sv(arg);
        if (auto it = vals_.find(sv); it != vals_.end()) {
            if (it->second.spill_off >= 0) {
                emit_load_spill_gpr(scratch, it->second.spill_off);
                return scratch;
            }
            return it->second.reg;
        }
        // Integer literal
        int64_t iv = 0;
        uint64_t uv = 0;
        if (!sv.empty() && sv.front() == '-') {
            auto r = std::from_chars(sv.data(), sv.data() + sv.size(), iv);
            if (r.ec == std::errc() && r.ptr == sv.data() + sv.size()) {
                a_->li64(scratch, uint64_t(iv));
                return scratch;
            }
        } else {
            auto r = std::from_chars(sv.data(), sv.data() + sv.size(), uv);
            if (r.ec == std::errc() && r.ptr == sv.data() + sv.size()) {
                a_->li64(scratch, uv);
                return scratch;
            }
        }
        return std::unexpected(std::format("rv64: unknown GPR operand '{}'", sv));
    }

    std::expected<uint32_t, std::string> load_fpr(const std::string& arg, uint32_t scratch, bool is_f64) {
        const std::string_view sv = trim_sv(arg);
        if (auto it = vals_.find(sv); it != vals_.end()) {
            if (it->second.spill_off >= 0) {
                emit_load_spill_fpr(scratch, it->second.spill_off, is_f64);
                return scratch;
            }
            return it->second.reg;
        }
        return std::unexpected(std::format("rv64: unknown FPR operand '{}'", sv));
    }

    void store_val(const ValLoc& dst, uint32_t src_reg) {
        if (dst.spill_off >= 0) {
            if (is_fp_scalar(dst.type)) emit_store_spill_fpr(src_reg, dst.spill_off, dst.type == RvValType::F64);
            else emit_store_spill_gpr(src_reg, dst.spill_off);
        } else if (is_fp_scalar(dst.type)) {
            if (dst.type == RvValType::F64) a_->fmv_d(dst.reg, src_reg);
            else a_->fmv_s(dst.reg, src_reg);
        } else {
            a_->mv(dst.reg, src_reg);
        }
    }

    std::expected<void, std::string> parse_axiom(const Directive& dax, Rv64CompiledUnit& out) {
        const std::string_view h = trim_sv(dax.header);
        const size_t lp = h.find('('), rp = h.rfind(')');
        const size_t arr = h.find("->", rp == std::string_view::npos ? 0 : rp);
        if (lp == std::string_view::npos || rp == std::string_view::npos || arr == std::string_view::npos) {
            return std::unexpected("rv64: malformed @axiom header");
        }
        const auto rt = parse_rv_type(h.substr(arr + 2));
        if (!rt) return std::unexpected("rv64: unsupported return type");
        out.ret_type = *rt;
        ret_type_ = *rt;

        uint32_t next_gpr = 10, next_fpr = 10;  // a0..a7, fa0..fa7
        for (const std::string& pstr : split_top_args(h.substr(lp + 1, rp - lp - 1))) {
            const size_t col = pstr.find(':');
            if (col == std::string::npos) return std::unexpected("rv64: malformed parameter " + pstr);
            RvParamInfo pi;
            pi.name = std::string(trim_sv(std::string_view(pstr).substr(0, col)));
            const std::string_view ty = trim_sv(std::string_view(pstr).substr(col + 1));
            if (ty.starts_with("region<") || ty.starts_with("region_mut<")) {
                pi.type = ty.starts_with("region_mut<") ? RvValType::RegionMut : RvValType::Region;
                const size_t lt = ty.find('<'), cm = ty.find(',');
                if (lt == std::string_view::npos || cm == std::string_view::npos) return std::unexpected("rv64: bad region type");
                const auto et = parse_rv_type(ty.substr(lt + 1, cm - lt - 1));
                if (!et) return std::unexpected("rv64: bad region element type");
                pi.elem_type = *et;
                if (next_gpr > 17) return std::unexpected("rv64: > 8 GPR parameters unsupported");
                pi.reg_index = next_gpr++;
            } else {
                const auto st = parse_rv_type(ty);
                if (!st) return std::unexpected(std::format("rv64: unsupported param type '{}'", ty));
                pi.type = *st;
                if (is_fp_scalar(*st)) {
                    if (next_fpr > 17) return std::unexpected("rv64: > 8 FPR parameters unsupported");
                    pi.is_fp_reg = true;
                    pi.reg_index = next_fpr++;
                } else {
                    if (next_gpr > 17) return std::unexpected("rv64: > 8 GPR parameters unsupported");
                    pi.reg_index = next_gpr++;
                }
            }
            out.params.push_back(std::move(pi));
        }

        // Parse real-time contracts from @axiom body
        for (const Stmt& s : dax.body) {
            const std::string_view sh = trim_sv(s.head);
            if (sh == "req proof.zero_alloc()") out.policy.rt.zero_alloc = true;
            else if (sh.starts_with("req proof.wcet_cycles(") && sh.ends_with(")")) {
                const auto inner = trim_sv(sh.substr(22, sh.size() - 23));
                uint64_t b = 0;
                auto r = std::from_chars(inner.data(), inner.data() + inner.size(), b);
                if (r.ec == std::errc()) out.policy.rt.wcet_budget = b;
            }
        }
        return {};
    }

    std::expected<void, std::string> emit_stmts(const std::vector<Stmt>& body, LoopCtx* ctx) {
        for (size_t i = 0; i < body.size(); ++i) {
            const Stmt& s = body[i];
            const std::string_view h = trim_sv(s.head);
            if (h.starts_with("proof.") || h == "fence.store()") continue;
            if (h == "wave.return_void") {
                if (i + 1 < body.size()) ret_jumps_.push_back(a_->emit_j_placeholder());
                continue;
            }
            if (h.starts_with("wave.return(")) {
                const auto c = parse_rv_call(h);
                if (!c || c->args.size() != 1) return std::unexpected("rv64: bad wave.return");
                if (is_fp_scalar(ret_type_)) {
                    auto fr = load_fpr(c->args[0], kFT8, ret_type_ == RvValType::F64);
                    if (!fr) return std::unexpected(fr.error());
                    if (ret_type_ == RvValType::F64) a_->fmv_d(10, *fr);
                    else a_->fmv_s(10, *fr);
                } else {
                    auto gr = load_gpr(c->args[0], kT3);
                    if (!gr) return std::unexpected(gr.error());
                    a_->mv(10, *gr);
                }
                if (i + 1 < body.size()) ret_jumps_.push_back(a_->emit_j_placeholder());
                continue;
            }
            if (h.starts_with("wave.for ")) {
                if (auto r = emit_wave_for(s); !r) return r;
                continue;
            }
            if (h.starts_with("wave.while ")) {
                if (auto r = emit_wave_while(s); !r) return r;
                continue;
            }
            if (h.starts_with("wave.if ")) {
                const Stmt* els = (i + 1 < body.size() && trim_sv(body[i + 1].head) == "wave.else") ? &body[i + 1] : nullptr;
                if (auto r = emit_wave_if(s, els); !r) return r;
                if (els) ++i;
                continue;
            }
            if (h.starts_with("wave.cond(")) {
                if (!ctx || ctx->is_if) return std::unexpected("rv64: wave.cond outside wave.while");
                const auto c = parse_rv_call(h);
                if (!c || c->args.size() != 1) return std::unexpected("rv64: bad wave.cond");
                auto cr = load_gpr(c->args[0], kT3);
                if (!cr) return std::unexpected(cr.error());
                ctx->cond_exits.push_back(a_->emit_branch_placeholder(0, *cr, 0));  // beq cr, zero, exit
                continue;
            }
            if (h.starts_with("wave.yield(")) {
                if (!ctx) return std::unexpected("rv64: wave.yield outside block");
                if (auto r = emit_yield(h, *ctx); !r) return r;
                continue;
            }
            if (auto r = emit_simple(h); !r) return r;
        }
        return {};
    }

    std::expected<void, std::string> emit_yield(std::string_view h, LoopCtx& ctx) {
        const auto c = parse_rv_call(h);
        if (!c || c->args.size() != ctx.dst_locs.size()) return std::unexpected("rv64: wave.yield arity mismatch");
        // Evaluate into temporaries first (parallel assignment safety)
        std::vector<uint32_t> tmp_regs(c->args.size(), 0);
        for (size_t k = 0; k < c->args.size(); ++k) {
            const RvValType dt = ctx.dst_locs[k].type;
            if (is_vec_type(dt)) {
                auto it = vals_.find(c->args[k]);
                if (it == vals_.end()) return std::unexpected("rv64: unknown vector in yield: " + c->args[k]);
                tmp_regs[k] = it->second.reg;
            } else if (is_fp_scalar(dt)) {
                auto fr = load_fpr(c->args[k], kFT8 + uint32_t(k % 3), dt == RvValType::F64);
                if (!fr) return std::unexpected(fr.error());
                tmp_regs[k] = *fr;
            } else {
                auto gr = load_gpr(c->args[k], kT3 + uint32_t(k % 3));
                if (!gr) return std::unexpected(gr.error());
                tmp_regs[k] = *gr;
            }
        }
        for (size_t k = 0; k < c->args.size(); ++k) {
            const ValLoc& dl = ctx.dst_locs[k];
            if (is_vec_type(dl.type)) {
                if (dl.reg != tmp_regs[k]) {
                    const bool e64 = (dl.type == RvValType::V4F64 || dl.type == RvValType::V4U64);
                    ensure_vconfig(e64 ? 4u : 8u, e64);
                    a_->opv(0x17u, true, 0, tmp_regs[k], 0u, dl.reg);  // vmv.v.v vd, vs1
                }
            } else {
                store_val(dl, tmp_regs[k]);
            }
            release_if_dead(c->args[k]);
        }
        ctx.yielded = true;
        return {};
    }

    std::expected<void, std::string> parse_iter_clause(std::string_view tail, std::vector<std::string>& iter_names,
                                                       std::vector<std::string>& res_names, std::vector<ValLoc>& locs) {
        tail = trim_sv(tail);
        if (tail.empty()) return {};
        const size_t ip = tail.find("iter(");
        if (ip == std::string_view::npos) return {};
        const size_t cp = tail.find(')', ip);
        const size_t arr = tail.find("->", cp);
        if (cp == std::string_view::npos || arr == std::string_view::npos) return std::unexpected("rv64: bad iter clause");
        for (const std::string& b : split_top_args(tail.substr(ip + 5, cp - ip - 5))) {
            const size_t eq = b.find('=');
            if (eq == std::string::npos) return std::unexpected("rv64: bad iter binding");
            const std::string nm = std::string(trim_sv(std::string_view(b).substr(0, eq)));
            const std::string iv = std::string(trim_sv(std::string_view(b).substr(eq + 1)));
            auto it = vals_.find(iv);
            if (it == vals_.end()) return std::unexpected("rv64: unknown iter init " + iv);
            ValLoc loc = alloc_loc(it->second.type);
            if (is_vec_type(loc.type)) {
                const bool e64 = (loc.type == RvValType::V4F64 || loc.type == RvValType::V4U64);
                ensure_vconfig(e64 ? 4u : 8u, e64);
                a_->opv(0x17u, true, 0, it->second.reg, 0u, loc.reg);  // vmv.v.v
            } else if (is_fp_scalar(loc.type)) {
                auto fr = load_fpr(iv, kFT8, loc.type == RvValType::F64);
                if (!fr) return std::unexpected(fr.error());
                store_val(loc, *fr);
            } else {
                auto gr = load_gpr(iv, kT3);
                if (!gr) return std::unexpected(gr.error());
                store_val(loc, *gr);
            }
            vals_[nm] = loc;
            iter_names.push_back(nm);
            locs.push_back(loc);
        }
        const std::string_view rs = trim_sv(tail.substr(arr + 2));
        if (!rs.starts_with("(") || !rs.ends_with(")")) return std::unexpected("rv64: bad iter results");
        res_names = split_top_args(rs.substr(1, rs.size() - 2));
        if (res_names.size() != iter_names.size()) return std::unexpected("rv64: iter result arity mismatch");
        return {};
    }

    std::expected<void, std::string> emit_wave_for(const Stmt& s) {
        // wave.for %i = LO to HI step S [unroll(K)] [iter(...) -> (...)]
        const std::string_view h = trim_sv(std::string_view(s.head).substr(9));
        const size_t eq = h.find(" = "), to = h.find(" to "), st = h.find(" step ");
        if (eq == std::string_view::npos || to == std::string_view::npos || st == std::string_view::npos) {
            return std::unexpected("rv64: malformed wave.for");
        }
        const std::string iv = std::string(trim_sv(h.substr(0, eq)));
        const std::string lo_s = std::string(trim_sv(h.substr(eq + 3, to - eq - 3)));
        const std::string hi_s = std::string(trim_sv(h.substr(to + 4, st - to - 4)));
        const std::string_view rest = trim_sv(h.substr(st + 6));
        const size_t sp = rest.find(' ');
        const std::string step_s = std::string(sp == std::string_view::npos ? rest : rest.substr(0, sp));
        const std::string_view tail = sp == std::string_view::npos ? std::string_view{} : trim_sv(rest.substr(sp));

        uint64_t step_v = 1;
        auto sr = std::from_chars(step_s.data(), step_s.data() + step_s.size(), step_v);
        if (sr.ec != std::errc() || step_v == 0) return std::unexpected("rv64: wave.for step must be positive integer");

        ValLoc iv_loc = alloc_loc(RvValType::U64);
        ValLoc hi_loc = alloc_loc(RvValType::U64);
        {
            auto lor = load_gpr(lo_s, kT3);
            if (!lor) return std::unexpected(lor.error());
            store_val(iv_loc, *lor);
            auto hir = load_gpr(hi_s, kT4);
            if (!hir) return std::unexpected(hir.error());
            store_val(hi_loc, *hir);
        }
        vals_[iv] = iv_loc;

        LoopCtx lctx;
        std::vector<std::string> iter_names, res_names;
        if (auto r = parse_iter_clause(tail, iter_names, res_names, lctx.dst_locs); !r) return r;

        cur_vl_ = 0;  // force fresh vsetivli at loop header
        const size_t head_pc = a_->pos();
        auto cur_i = load_gpr(iv, kT3);
        if (!cur_i) return std::unexpected(cur_i.error());
        uint32_t hi_r = hi_loc.reg;
        if (hi_loc.spill_off >= 0) { emit_load_spill_gpr(kT4, hi_loc.spill_off); hi_r = kT4; }
        const size_t exit_br = a_->emit_branch_placeholder(7, *cur_i, hi_r);  // bgeu iv, hi, exit

        ++cur_depth_;
        if (auto r = emit_stmts(s.body, &lctx); !r) return r;
        --cur_depth_;

        // iv += step
        cur_i = load_gpr(iv, kT3);
        if (step_v <= 2047) {
            a_->addi(kT3, *cur_i, int32_t(step_v));
        } else {
            a_->li64(kT4, step_v);
            a_->add(kT3, *cur_i, kT4);
        }
        store_val(iv_loc, kT3);
        a_->emit32(Rv64Asm::enc_j(0, int32_t(int64_t(head_pc) - int64_t(a_->pos()))));
        a_->patch_branch(exit_br, a_->pos());
        cur_vl_ = 0;

        for (size_t k = 0; k < res_names.size(); ++k) vals_[res_names[k]] = lctx.dst_locs[k];
        return {};
    }

    std::expected<void, std::string> emit_wave_while(const Stmt& s) {
        const std::string_view tail = trim_sv(std::string_view(s.head).substr(11));
        LoopCtx lctx;
        std::vector<std::string> iter_names, res_names;
        if (auto r = parse_iter_clause(tail, iter_names, res_names, lctx.dst_locs); !r) return r;

        cur_vl_ = 0;
        const size_t head_pc = a_->pos();
        ++cur_depth_;
        if (auto r = emit_stmts(s.body, &lctx); !r) return r;
        --cur_depth_;
        a_->emit32(Rv64Asm::enc_j(0, int32_t(int64_t(head_pc) - int64_t(a_->pos()))));
        const size_t exit_pc = a_->pos();
        for (size_t br : lctx.cond_exits) a_->patch_branch(br, exit_pc);
        cur_vl_ = 0;
        for (size_t k = 0; k < res_names.size(); ++k) vals_[res_names[k]] = lctx.dst_locs[k];
        return {};
    }

    std::expected<void, std::string> emit_wave_if(const Stmt& s, const Stmt* els) {
        const std::string_view h = trim_sv(std::string_view(s.head).substr(8));
        const size_t lp = h.find('('), rp = h.find(')');
        if (lp == std::string_view::npos || rp == std::string_view::npos) return std::unexpected("rv64: bad wave.if");
        const std::string cond = std::string(trim_sv(h.substr(lp + 1, rp - lp - 1)));

        LoopCtx ictx;
        ictx.is_if = true;
        if (const size_t arr = h.find("->", rp); arr != std::string_view::npos) {
            const std::string_view rs = trim_sv(h.substr(arr + 2));
            if (rs.starts_with("(") && rs.ends_with(")")) {
                for (const std::string& rdecl : split_top_args(rs.substr(1, rs.size() - 2))) {
                    const size_t col = rdecl.find(':');
                    if (col == std::string::npos) return std::unexpected("rv64: bad wave.if result decl");
                    const std::string nm = std::string(trim_sv(std::string_view(rdecl).substr(0, col)));
                    const auto ty = parse_rv_type(std::string_view(rdecl).substr(col + 1));
                    if (!ty) return std::unexpected("rv64: bad wave.if result type");
                    ValLoc loc = alloc_loc(*ty);
                    vals_[nm] = loc;
                    ictx.targets.push_back(nm);
                    ictx.dst_locs.push_back(loc);
                }
            }
        }

        auto cr = load_gpr(cond, kT3);
        if (!cr) return std::unexpected(cr.error());
        const size_t else_br = a_->emit_branch_placeholder(0, *cr, 0);  // beq cond, zero, else
        cur_vl_ = 0;
        if (auto r = emit_stmts(s.body, &ictx); !r) return r;
        if (els) {
            const size_t end_j = a_->emit_j_placeholder();
            a_->patch_branch(else_br, a_->pos());
            cur_vl_ = 0;
            if (auto r = emit_stmts(els->body, &ictx); !r) return r;
            a_->patch_j(end_j, a_->pos());
        } else {
            a_->patch_branch(else_br, a_->pos());
        }
        cur_vl_ = 0;
        return {};
    }

    std::expected<uint32_t, std::string> compute_addr(const std::string& reg_name, const std::string& idx_str, uint32_t dst_gpr,
                                                      RvValType& out_elem_type) {
        auto it = vals_.find(reg_name);
        if (it == vals_.end() || (it->second.type != RvValType::Region && it->second.type != RvValType::RegionMut)) {
            return std::unexpected("rv64: unknown region " + reg_name);
        }
        out_elem_type = it->second.elem_type;
        const uint32_t eb = elem_bytes(out_elem_type);
        const uint32_t base_r = it->second.reg;
        auto ir = load_gpr(idx_str, kT5);
        if (!ir) return std::unexpected(ir.error());
        if (eb == 1) {
            a_->add(dst_gpr, base_r, *ir);
        } else {
            const uint32_t sh = eb == 2 ? 1u : eb == 4 ? 2u : 3u;
            a_->slli(kT6, *ir, sh);
            a_->add(dst_gpr, base_r, kT6);
        }
        return dst_gpr;
    }

    std::expected<void, std::string> emit_simple(std::string_view h) {
        const size_t eq = h.find(" = ");
        if (eq == std::string_view::npos) {
            // Effect statement: store.scalar, store.vec<W>, store.vec_nt<W>, store.masked<W>
            const auto c = parse_rv_call(h);
            if (!c) return std::unexpected(std::format("rv64: bad effect stmt '{}'", h));
            if (c->name == "store.scalar" && c->args.size() == 3) {
                RvValType et{};
                auto addr = compute_addr(c->args[0], c->args[1], kT3, et);
                if (!addr) return std::unexpected(addr.error());
                if (et == RvValType::F32) {
                    auto fr = load_fpr(c->args[2], kFT8, false);
                    if (!fr) return std::unexpected(fr.error());
                    a_->fsw(*fr, *addr, 0);
                } else if (et == RvValType::F64) {
                    auto fr = load_fpr(c->args[2], kFT8, true);
                    if (!fr) return std::unexpected(fr.error());
                    a_->fsd(*fr, *addr, 0);
                } else {
                    auto gr = load_gpr(c->args[2], kT4);
                    if (!gr) return std::unexpected(gr.error());
                    const uint32_t eb = elem_bytes(et);
                    if (eb == 1) a_->sb(*gr, *addr, 0);
                    else if (eb == 2) a_->sh(*gr, *addr, 0);
                    else if (eb == 4) a_->sw(*gr, *addr, 0);
                    else a_->sd(*gr, *addr, 0);
                }
                release_if_dead(c->args[1]);
                release_if_dead(c->args[2]);
                return {};
            }
            if ((c->name == "store.vec<8>" || c->name == "store.vec_nt<8>" || c->name == "store.vec<4>" || c->name == "store.vec_nt<4>") &&
                c->args.size() >= 3) {
                RvValType et{};
                auto addr = compute_addr(c->args[0], c->args[1], kT3, et);
                if (!addr) return std::unexpected(addr.error());
                auto vit = vals_.find(c->args[2]);
                if (vit == vals_.end()) return std::unexpected("rv64: unknown vector " + c->args[2]);
                const bool e64 = (c->name.find("<4>") != std::string::npos);
                ensure_vconfig(e64 ? 4u : 8u, e64);
                a_->vse(vit->second.reg, *addr, e64);
                release_if_dead(c->args[1]);
                release_if_dead(c->args[2]);
                return {};
            }
            if ((c->name == "store.masked<8>" || c->name == "store.masked<4>") && c->args.size() == 4) {
                RvValType et{};
                auto addr = compute_addr(c->args[0], c->args[1], kT3, et);
                if (!addr) return std::unexpected(addr.error());
                auto mit = vals_.find(c->args[2]);
                auto vit = vals_.find(c->args[3]);
                if (mit == vals_.end() || vit == vals_.end() || mit->second.mask_rem_var.empty()) {
                    return std::unexpected("rv64: store.masked requires tail mask from mask.lt_u32/u64");
                }
                const bool e64 = (c->name == "store.masked<4>");
                auto rem_r = load_gpr(mit->second.mask_rem_var, kT4);
                if (!rem_r) return std::unexpected(rem_r.error());
                a_->vsetvli(0, *rem_r, e64);
                a_->vse(vit->second.reg, *addr, e64);
                cur_vl_ = 0;  // vl changed dynamically
                release_if_dead(c->args[1]);
                release_if_dead(c->args[3]);
                return {};
            }
            return std::unexpected(std::format("rv64: unsupported effect '{}'", h));
        }

        const std::string_view lhs = trim_sv(h.substr(0, eq));
        const std::string_view rhs = trim_sv(h.substr(eq + 3));
        const size_t col = lhs.find(':');
        if (col == std::string_view::npos) return std::unexpected("rv64: missing type on LHS");
        const std::string name = std::string(trim_sv(lhs.substr(0, col)));
        const auto ty_opt = parse_rv_type(lhs.substr(col + 1));
        if (!ty_opt) return std::unexpected(std::format("rv64: unsupported type '{}'", lhs.substr(col + 1)));
        const RvValType ty = *ty_opt;
        const auto c = parse_rv_call(rhs);
        if (!c) return std::unexpected(std::format("rv64: bad RHS '{}'", rhs));
        const std::string& op = c->name;
        const auto& a = c->args;

        // ---- Constants ----
        if (op == "const.u64" || op == "const.i64" || op == "const.u32" || op == "const.i32" || op == "const.u8" || op == "const.bool") {
            ValLoc dst = alloc_loc(ty);
            auto gr = load_gpr(a[0], kT3);
            if (!gr) return std::unexpected(gr.error());
            store_val(dst, *gr);
            vals_[name] = dst;
            return {};
        }
        if (op == "const.f32" || op == "const.f64") {
            ValLoc dst = alloc_loc(ty);
            if (op == "const.f32") {
                float f = 0.0f;
                auto r = std::from_chars(a[0].data(), a[0].data() + a[0].size(), f);
                if (r.ec != std::errc()) return std::unexpected("rv64: bad f32 literal");
                a_->li32(kT3, int32_t(std::bit_cast<uint32_t>(f)));
                a_->fmv_w_x(kFT8, kT3);
                store_val(dst, kFT8);
            } else {
                double d = 0.0;
                auto r = std::from_chars(a[0].data(), a[0].data() + a[0].size(), d);
                if (r.ec != std::errc()) return std::unexpected("rv64: bad f64 literal");
                a_->li64(kT3, std::bit_cast<uint64_t>(d));
                a_->fmv_d_x(kFT8, kT3);
                store_val(dst, kFT8);
            }
            vals_[name] = dst;
            return {};
        }

        // ---- Index helpers ----
        if (op == "idx.align_down" || op == "idx.rem") {
            uint64_t k = 0;
            auto r = std::from_chars(a[1].data(), a[1].data() + a[1].size(), k);
            if (r.ec != std::errc() || k == 0 || (k & (k - 1)) != 0) return std::unexpected("rv64: bad pow2 in idx.*");
            auto xr = load_gpr(a[0], kT3);
            if (!xr) return std::unexpected(xr.error());
            ValLoc dst = alloc_loc(ty);
            const int32_t mask = op == "idx.rem" ? int32_t(k - 1) : -int32_t(k);
            a_->andi(kT4, *xr, mask);
            store_val(dst, kT4);
            vals_[name] = dst;
            release_if_dead(a[0]);
            return {};
        }

        // ---- RVV Splat / Iota / Mask ----
        if (op.starts_with("splat<")) {
            const bool e64 = (ty == RvValType::V4F64 || ty == RvValType::V4U64);
            ensure_vconfig(e64 ? 4u : 8u, e64);
            ValLoc dst = alloc_loc(ty);
            if (ty == RvValType::V8F32 || ty == RvValType::V4F64) {
                auto fr = load_fpr(a[0], kFT8, e64);
                if (!fr) return std::unexpected(fr.error());
                a_->opv(0x17u, true, 0, *fr, 5u, dst.reg);  // vfmv.v.f vd, fs1
            } else {
                auto gr = load_gpr(a[0], kT3);
                if (!gr) return std::unexpected(gr.error());
                a_->opv(0x17u, true, 0, *gr, 4u, dst.reg);  // vmv.v.x vd, rs1
            }
            vals_[name] = dst;
            release_if_dead(a[0]);
            return {};
        }
        if (op == "iota<8>" || op == "iota<4>") {
            // Logical iota marker; used with mask.lt_u32/u64(%io, %rem)
            ValLoc dst = alloc_loc(ty);
            vals_[name] = dst;
            return {};
        }
        if (op == "mask.lt_u32" || op == "mask.lt_u64") {
            const bool e64 = (op == "mask.lt_u64");
            const uint32_t W = e64 ? 4u : 8u;
            ValLoc dst = alloc_loc(ty);
            dst.mask_rem_var = a[1];
            // Also materialize bitmask in dst.reg so select(%m, a, b) works identically to AVX2!
            // Build {0,1,...,W-1} into kVScr0 via stack scratch or simple scalar loop? Even cleaner:
            // Load 1-by-1? No, we can build v0 directly: vmv.v.i dst, 0; vsetvli x0, rem; vmv.v.i kVScr0, 1; ...
            // Actually even simpler: compare kVScr0 (initialized 0) vs kVScr1 (1) on active lanes, OR:
            // Initialize v_ones = 0 in all W lanes, set vl=rem and write 1s into active lanes, then vmsltu.vi!
            ensure_vconfig(W, e64);
            a_->opv(0x17u, true, 0, 0, 3u, kVScr0);  // vmv.v.i kVScr0, 0 (all W lanes = 0)
            auto rem_r = load_gpr(a[1], kT3);
            if (!rem_r) return std::unexpected(rem_r.error());
            a_->vsetvli(0, *rem_r, e64);
            a_->opv(0x17u, true, 0, 1, 3u, kVScr0);  // vmv.v.i kVScr0, 1 (active lanes 0..rem-1 = 1)
            a_->vsetivli(0, W, e64);
            cur_vl_ = W;
            cur_e64_ = e64;
            a_->opv(0x18u, true, kVScr0, 1, 3u, dst.reg);  // vmseq.vi dst, kVScr0, 1 -> exact bitmask for lane < rem!
            vals_[name] = dst;
            release_if_dead(a[0]);
            return {};
        }
        if (op == "mask.lt_f32" || op == "mask.lt_f64") {
            const bool e64 = (op == "mask.lt_f64");
            ensure_vconfig(e64 ? 4u : 8u, e64);
            auto ia = vals_.find(a[0]), ib = vals_.find(a[1]);
            if (ia == vals_.end() || ib == vals_.end()) return std::unexpected("rv64: unknown mask.lt_f operand");
            ValLoc dst = alloc_loc(ty);
            dst.is_fp_mask = true;
            a_->opv(0x1Bu, true, ia->second.reg, ib->second.reg, 1u, dst.reg);  // vmflt.vv dst, va, vb
            vals_[name] = dst;
            release_if_dead(a[0]);
            release_if_dead(a[1]);
            return {};
        }

        // ---- Loads (scalar / vector / masked) ----
        if (op.starts_with("load.scalar<")) {
            RvValType et{};
            auto addr = compute_addr(a[0], a[1], kT3, et);
            if (!addr) return std::unexpected(addr.error());
            ValLoc dst = alloc_loc(ty);
            if (ty == RvValType::F32) { a_->flw(kFT8, *addr, 0); store_val(dst, kFT8); }
            else if (ty == RvValType::F64) { a_->fld(kFT8, *addr, 0); store_val(dst, kFT8); }
            else {
                if (ty == RvValType::U8) a_->lbu(kT4, *addr, 0);
                else if (ty == RvValType::I8) a_->lb(kT4, *addr, 0);
                else if (ty == RvValType::U16) a_->lhu(kT4, *addr, 0);
                else if (ty == RvValType::I16) a_->lh(kT4, *addr, 0);
                else if (ty == RvValType::U32) a_->lwu(kT4, *addr, 0);
                else if (ty == RvValType::I32) a_->lw(kT4, *addr, 0);
                else a_->ld(kT4, *addr, 0);
                store_val(dst, kT4);
            }
            vals_[name] = dst;
            release_if_dead(a[1]);
            return {};
        }
        if (op == "load.vec<8>" || op == "load.vec<4>") {
            RvValType et{};
            auto addr = compute_addr(a[0], a[1], kT3, et);
            if (!addr) return std::unexpected(addr.error());
            const bool e64 = (op == "load.vec<4>");
            ensure_vconfig(e64 ? 4u : 8u, e64);
            ValLoc dst = alloc_loc(ty);
            a_->vle(dst.reg, *addr, e64);
            vals_[name] = dst;
            release_if_dead(a[1]);
            return {};
        }
        if (op == "load.masked<8>" || op == "load.masked<4>") {
            RvValType et{};
            auto addr = compute_addr(a[0], a[1], kT3, et);
            if (!addr) return std::unexpected(addr.error());
            auto mit = vals_.find(a[2]);
            if (mit == vals_.end() || mit->second.mask_rem_var.empty()) {
                return std::unexpected("rv64: load.masked requires tail mask from mask.lt_u32/u64");
            }
            const bool e64 = (op == "load.masked<4>");
            const uint32_t W = e64 ? 4u : 8u;
            ensure_vconfig(W, e64);
            ValLoc dst = alloc_loc(ty);
            // Zero-fill all lanes first (matching AVX2 masked zero-fill), then RVV strip-mine load exact `rem` elements!
            a_->opv(0x17u, true, 0, 0, 3u, dst.reg);  // vmv.v.i dst, 0
            auto rem_r = load_gpr(mit->second.mask_rem_var, kT4);
            if (!rem_r) return std::unexpected(rem_r.error());
            a_->vsetvli(0, *rem_r, e64);
            a_->vle(dst.reg, *addr, e64);
            a_->vsetivli(0, W, e64);
            cur_vl_ = W;
            cur_e64_ = e64;
            vals_[name] = dst;
            release_if_dead(a[1]);
            return {};
        }

        // ---- Vector arithmetic & reductions ----
        if (is_vec_type(ty)) {
            const bool e64 = (ty == RvValType::V4F64 || ty == RvValType::V4U64);
            ensure_vconfig(e64 ? 4u : 8u, e64);
            if (op == "select") {
                auto im = vals_.find(a[0]), it = vals_.find(a[1]), ie = vals_.find(a[2]);
                if (im == vals_.end() || it == vals_.end() || ie == vals_.end()) return std::unexpected("rv64: bad select");
                const uint32_t rm = im->second.reg, rt = it->second.reg, re = ie->second.reg;
                // Copy mask into v0 (vmv.v.v v0, mask_reg) and immediately reclaim dead mask reg before allocating dst
                a_->opv(0x17u, true, 0, rm, 0u, 0u);  // vmv.v.v v0, im
                release_if_dead(a[0]);
                ValLoc dst = alloc_loc(ty);
                if (vreg_exhausted_) return std::unexpected("rv64: vector register pressure exceeded 13 m2 groups");
                a_->opv(0x17u, false, re, rt, 0u, dst.reg);  // vmerge.vvm dst, else, then, v0
                vals_[name] = dst;
                release_if_dead(a[1]);
                release_if_dead(a[2]);
                return {};
            }
            if (op == "ffma") {
                auto ia = vals_.find(a[0]), ib = vals_.find(a[1]), ic = vals_.find(a[2]);
                if (ia == vals_.end() || ib == vals_.end() || ic == vals_.end()) return std::unexpected("rv64: bad vec ffma");
                const uint32_t ra = ia->second.reg, rb = ib->second.reg, rc = ic->second.reg;
                release_if_dead(a[2]);  // dst may reuse dead accumulator c directly (in-place vfmacc.vv)
                ValLoc dst = alloc_loc(ty);
                if (vreg_exhausted_) return std::unexpected("rv64: vector register pressure exceeded 13 m2 groups");
                if (dst.reg != rc) a_->opv(0x17u, true, 0, rc, 0u, dst.reg);
                a_->opv(0x2Cu, true, rb, ra, 1u, dst.reg);
                vals_[name] = dst;
                release_if_dead(a[0]);
                release_if_dead(a[1]);
                return {};
            }
            if (op == "fsqrt") {
                auto ia = vals_.find(a[0]);
                if (ia == vals_.end()) return std::unexpected("rv64: bad vec fsqrt");
                const uint32_t ra = ia->second.reg;
                release_if_dead(a[0]);
                ValLoc dst = alloc_loc(ty);
                if (vreg_exhausted_) return std::unexpected("rv64: vector register pressure exceeded 13 m2 groups");
                a_->opv(0x13u, true, ra, 0u, 1u, dst.reg);
                vals_[name] = dst;
                return {};
            }
            auto ia = vals_.find(a[0]), ib = vals_.find(a[1]);
            if (ia == vals_.end() || ib == vals_.end()) return std::unexpected("rv64: unknown vec op operand in " + op);
            const uint32_t ra = ia->second.reg, rb = ib->second.reg;
            release_if_dead(a[0]);
            release_if_dead(a[1]);
            ValLoc dst = alloc_loc(ty);
            if (vreg_exhausted_) return std::unexpected("rv64: vector register pressure exceeded 13 m2 groups");
            if (op == "fadd") a_->opv(0x00u, true, ra, rb, 1u, dst.reg);
            else if (op == "fsub") a_->opv(0x02u, true, ra, rb, 1u, dst.reg);
            else if (op == "fmul") a_->opv(0x24u, true, ra, rb, 1u, dst.reg);
            else if (op == "fdiv") a_->opv(0x20u, true, ra, rb, 1u, dst.reg);
            else if (op == "fmin") a_->opv(0x04u, true, ra, rb, 1u, dst.reg);
            else if (op == "fmax") a_->opv(0x06u, true, ra, rb, 1u, dst.reg);
            else if (op == "iadd") a_->opv(0x00u, true, ra, rb, 0u, dst.reg);
            else if (op == "isub") a_->opv(0x02u, true, ra, rb, 0u, dst.reg);
            else if (op == "bit.and") a_->opv(0x09u, true, ra, rb, 0u, dst.reg);
            else if (op == "bit.or") a_->opv(0x0Au, true, ra, rb, 0u, dst.reg);
            else if (op == "bit.xor") a_->opv(0x0Bu, true, ra, rb, 0u, dst.reg);
            else return std::unexpected("rv64: unsupported vec op " + op);
            vals_[name] = dst;
            return {};
        }

        // ---- Horizontal reductions ----
        if (op == "reduce.add" || op == "reduce.max") {
            auto iv = vals_.find(a[0]);
            if (iv == vals_.end()) return std::unexpected("rv64: unknown reduce operand");
            const bool e64 = (ty == RvValType::F64);
            ensure_vconfig(e64 ? 4u : 8u, e64);
            if (op == "reduce.add") {
                a_->opv(0x17u, true, 0, 0, 3u, kVScr0);  // vmv.v.i kVScr0, 0 (+0.0)
                a_->opv(0x03u, true, iv->second.reg, kVScr0, 1u, kVScr1);  // vfredosum.vs
            } else {
                if (e64) { a_->li64(kT3, 0xFFF0000000000000ULL); a_->fmv_d_x(kFT8, kT3); }
                else { a_->li32(kT3, int32_t(0xFF800000u)); a_->fmv_w_x(kFT8, kT3); }
                a_->opv(0x17u, true, 0, kFT8, 5u, kVScr0);
                a_->opv(0x07u, true, iv->second.reg, kVScr0, 1u, kVScr1);  // vfredmax.vs
            }
            ValLoc dst = alloc_loc(ty);
            a_->opv(0x10u, true, kVScr1, 0, 1u, kFT8);  // vfmv.f.s ft8, kVScr1
            store_val(dst, kFT8);
            vals_[name] = dst;
            release_if_dead(a[0]);
            return {};
        }

        // ---- Scalar FP arithmetic ----
        if (is_fp_scalar(ty)) {
            const bool e64 = (ty == RvValType::F64);
            const uint32_t fmt = e64 ? 1u : 0u;
            ValLoc dst = alloc_loc(ty);
            if (op == "select.scalar") {
                auto cr = load_gpr(a[0], kT3);
                auto tr = load_fpr(a[1], kFT8, e64);
                auto er = load_fpr(a[2], kFT9, e64);
                if (!cr || !tr || !er) return std::unexpected("rv64: bad fp select.scalar");
                if (e64) a_->fmv_d(kFT10, *er);
                else a_->fmv_s(kFT10, *er);
                const size_t sk = a_->emit_branch_placeholder(0, *cr, 0);
                if (e64) a_->fmv_d(kFT10, *tr);
                else a_->fmv_s(kFT10, *tr);
                a_->patch_branch(sk, a_->pos());
                store_val(dst, kFT10);
            } else if (op == "ffma") {
                auto fa = load_fpr(a[0], kFT8, e64), fb = load_fpr(a[1], kFT9, e64), fc = load_fpr(a[2], kFT10, e64);
                if (!fa || !fb || !fc) return std::unexpected("rv64: bad scalar ffma");
                a_->fmadd(fmt, kFT11, *fa, *fb, *fc);
                store_val(dst, kFT11);
            } else if (op == "fsqrt" || op == "fneg" || op == "fabs") {
                auto fa = load_fpr(a[0], kFT8, e64);
                if (!fa) return std::unexpected(fa.error());
                if (op == "fsqrt") a_->opfp(0x0Bu, fmt, kFT10, *fa, 0);
                else if (op == "fneg") a_->opfp(0x04u, fmt, kFT10, *fa, *fa, 1u);  // fsgnjn
                else a_->opfp(0x04u, fmt, kFT10, *fa, *fa, 2u);                    // fsgnjx
                store_val(dst, kFT10);
            } else if (op.starts_with("cast.")) {
                if (op == "cast.f32_to_f64") {
                    auto fa = load_fpr(a[0], kFT8, false);
                    if (!fa) return std::unexpected(fa.error());
                    a_->opfp(0x08u, 1, kFT10, *fa, 0);
                } else if (op == "cast.f64_to_f32") {
                    auto fa = load_fpr(a[0], kFT8, true);
                    if (!fa) return std::unexpected(fa.error());
                    a_->opfp(0x08u, 0, kFT10, *fa, 1);
                } else {
                    auto gr = load_gpr(a[0], kT3);
                    if (!gr) return std::unexpected(gr.error());
                    const uint32_t rs2 = (op == "cast.u32_to_f32" || op == "cast.u32_to_f64") ? 1u
                                         : (op == "cast.i32_to_f32" || op == "cast.i32_to_f64") ? 0u
                                         : (op == "cast.i64_to_f32" || op == "cast.i64_to_f64") ? 2u : 3u;
                    a_->opfp(0x1Au, fmt, kFT10, *gr, rs2);
                }
                store_val(dst, kFT10);
            } else {
                auto fa = load_fpr(a[0], kFT8, e64), fb = load_fpr(a[1], kFT9, e64);
                if (!fa || !fb) return std::unexpected("rv64: bad scalar fp op " + op);
                if (op == "fadd") a_->opfp(0x00u, fmt, kFT10, *fa, *fb);
                else if (op == "fsub") a_->opfp(0x01u, fmt, kFT10, *fa, *fb);
                else if (op == "fmul") a_->opfp(0x02u, fmt, kFT10, *fa, *fb);
                else if (op == "fdiv") a_->opfp(0x03u, fmt, kFT10, *fa, *fb);
                else if (op == "fmin") a_->opfp(0x05u, fmt, kFT10, *fa, *fb, 0);
                else if (op == "fmax") a_->opfp(0x05u, fmt, kFT10, *fa, *fb, 1);
                else return std::unexpected("rv64: unsupported scalar fp op " + op);
                store_val(dst, kFT10);
            }
            vals_[name] = dst;
            for (const auto& x : a) release_if_dead(x);
            return {};
        }

        // ---- Scalar Integer / Bool / Cast / Compare / Select ----
        ValLoc dst = alloc_loc(ty);
        if (op == "select.scalar") {
            auto cr = load_gpr(a[0], kT3), tr = load_gpr(a[1], kT4), er = load_gpr(a[2], kT5);
            if (!cr || !tr || !er) return std::unexpected("rv64: bad select.scalar");
            a_->mv(kT6, *er);
            const size_t sk = a_->emit_branch_placeholder(0, *cr, 0);
            a_->mv(kT6, *tr);
            a_->patch_branch(sk, a_->pos());
            store_val(dst, kT6);
        } else if (op.starts_with("cmp.")) {
            const std::string cc = op.substr(4);
            auto it0 = vals_.find(a[0]);
            if (it0 != vals_.end() && is_fp_scalar(it0->second.type)) {
                const bool e64 = (it0->second.type == RvValType::F64);
                const uint32_t fmt = e64 ? 1u : 0u;
                auto fa = load_fpr(a[0], kFT8, e64), fb = load_fpr(a[1], kFT9, e64);
                if (!fa || !fb) return std::unexpected("rv64: bad fp cmp");
                if (cc == "eq") a_->opfp(0x14u, fmt, kT6, *fa, *fb, 2);
                else if (cc == "ne") { a_->opfp(0x14u, fmt, kT6, *fa, *fb, 2); a_->xori(kT6, kT6, 1); }
                else if (cc == "lt") a_->opfp(0x14u, fmt, kT6, *fa, *fb, 1);
                else if (cc == "le") a_->opfp(0x14u, fmt, kT6, *fa, *fb, 0);
                else if (cc == "gt") a_->opfp(0x14u, fmt, kT6, *fb, *fa, 1);
                else if (cc == "ge") a_->opfp(0x14u, fmt, kT6, *fb, *fa, 0);
                else return std::unexpected("rv64: bad cmp " + op);
            } else {
                const bool is_signed = (it0 != vals_.end() && (it0->second.type == RvValType::I64 || it0->second.type == RvValType::I32 ||
                                                               it0->second.type == RvValType::I16 || it0->second.type == RvValType::I8));
                auto xa = load_gpr(a[0], kT3), xb = load_gpr(a[1], kT4);
                if (!xa || !xb) return std::unexpected("rv64: bad int cmp");
                if (cc == "eq") { a_->xor_(kT6, *xa, *xb); a_->sltiu(kT6, kT6, 1); }
                else if (cc == "ne") { a_->xor_(kT6, *xa, *xb); a_->sltu(kT6, 0, kT6); }
                else if (cc == "lt") { if (is_signed) a_->slt(kT6, *xa, *xb); else a_->sltu(kT6, *xa, *xb); }
                else if (cc == "gt") { if (is_signed) a_->slt(kT6, *xb, *xa); else a_->sltu(kT6, *xb, *xa); }
                else if (cc == "le") { if (is_signed) a_->slt(kT6, *xb, *xa); else a_->sltu(kT6, *xb, *xa); a_->xori(kT6, kT6, 1); }
                else if (cc == "ge") { if (is_signed) a_->slt(kT6, *xa, *xb); else a_->sltu(kT6, *xa, *xb); a_->xori(kT6, kT6, 1); }
                else return std::unexpected("rv64: bad cmp " + op);
            }
            store_val(dst, kT6);
        } else if (op.starts_with("cast.")) {
            if (op.starts_with("cast.zext<")) {
                auto xr = load_gpr(a[0], kT3);
                if (!xr) return std::unexpected(xr.error());
                a_->mv(kT6, *xr);
            } else if (op.starts_with("cast.trunc<")) {
                auto xr = load_gpr(a[0], kT3);
                if (!xr) return std::unexpected(xr.error());
                if (ty == RvValType::U8) a_->andi(kT6, *xr, 0xFF);
                else if (ty == RvValType::U32) { a_->slli(kT6, *xr, 32); a_->srli(kT6, kT6, 32); }
                else a_->mv(kT6, *xr);
            } else if (op == "cast.f32_to_u32_trunc" || op == "cast.f32_to_i32_trunc") {
                auto fa = load_fpr(a[0], kFT8, false);
                if (!fa) return std::unexpected(fa.error());
                a_->opfp(0x18u, 0, kT6, *fa, op == "cast.f32_to_u32_trunc" ? 1u : 0u);
            } else {
                auto xr = load_gpr(a[0], kT3);
                if (!xr) return std::unexpected(xr.error());
                a_->mv(kT6, *xr);
            }
            store_val(dst, kT6);
        } else if (op == "udiv.checked" || op == "urem.checked" || op == "sdiv.checked" || op == "srem.checked") {
            auto xa = load_gpr(a[0], kT3), xb = load_gpr(a[1], kT4), fb = load_gpr(a[2], kT5);
            if (!xa || !xb || !fb) return std::unexpected("rv64: bad checked div/rem");
            a_->mv(kT6, *fb);
            const size_t sk = a_->emit_branch_placeholder(0, *xb, 0);
            if (op == "udiv.checked") a_->divu(kT6, *xa, *xb);
            else if (op == "urem.checked") a_->remu(kT6, *xa, *xb);
            else if (op == "sdiv.checked") a_->div_(kT6, *xa, *xb);
            else a_->rem(kT6, *xa, *xb);
            a_->patch_branch(sk, a_->pos());
            store_val(dst, kT6);
        } else {
            auto xa = load_gpr(a[0], kT3), xb = load_gpr(a[1], kT4);
            if (!xa || !xb) return std::unexpected("rv64: bad int op " + op);
            if (op == "iadd") a_->add(kT6, *xa, *xb);
            else if (op == "isub") a_->sub(kT6, *xa, *xb);
            else if (op == "imul") a_->mul(kT6, *xa, *xb);
            else if (op == "bit.and") a_->and_(kT6, *xa, *xb);
            else if (op == "bit.or") a_->or_(kT6, *xa, *xb);
            else if (op == "bit.xor") a_->xor_(kT6, *xa, *xb);
            else if (op == "bit.shl") a_->sll(kT6, *xa, *xb);
            else if (op == "bit.shr") a_->srl(kT6, *xa, *xb);
            else if (op == "bit.sar") a_->sra(kT6, *xa, *xb);
            else return std::unexpected("rv64: unsupported scalar op " + op);
            store_val(dst, kT6);
        }
        vals_[name] = dst;
        for (const auto& x : a) release_if_dead(x);
        return {};
    }
};

}  // namespace detail

inline std::expected<Rv64CompiledUnit, std::string> compile_rv64_unit(const UnitIR& ir) {
    detail::Rv64Compiler c(ir);
    return c.compile();
}

// ============================================================================
// 2. Zero-Linker EM_RISCV (e_machine = 243) ELF64 Emitters (elf-obj / elf-so / elf-exe)
// ============================================================================
namespace elf_detail {

inline constexpr uint16_t EM_RISCV = 243u;
inline constexpr uint32_t EF_RISCV_FLOAT_ABI_DOUBLE = 0x00000004u;

inline void push16(std::vector<uint8_t>& b, uint16_t v) {
    b.push_back(uint8_t(v & 0xFFu));
    b.push_back(uint8_t((v >> 8) & 0xFFu));
}
inline void push32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(uint8_t((v >> (8 * i)) & 0xFFu));
}
inline void push64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(uint8_t((v >> (8 * i)) & 0xFFu));
}
inline void pad_to(std::vector<uint8_t>& b, size_t align) {
    while ((b.size() % align) != 0u) b.push_back(0);
}

inline std::vector<uint8_t> make_cert_note(const Rv64Certificate& cert) {
    // Standard ELF64 PT_NOTE / SHT_NOTE: namesz, descsz, type=1 ("JOT\0" + "JOT-RV64-CERT/1 " + hex(cert_digest))
    const std::string desc = std::format("{} sha256_code={} cert_digest={}\n", cert.schema, to_hex(cert.sha256_code), to_hex(cert.cert_digest));
    std::vector<uint8_t> n;
    push32(n, 4u);
    push32(n, uint32_t(desc.size()));
    push32(n, 1u);
    n.insert(n.end(), {'J', 'O', 'T', '\0'});
    n.insert(n.end(), desc.begin(), desc.end());
    pad_to(n, 4);
    return n;
}

inline void write_elf64_ehdr(std::vector<uint8_t>& b, uint16_t e_type, uint64_t e_entry, uint64_t e_phoff, uint64_t e_shoff,
                             uint16_t e_phnum, uint16_t e_shnum, uint16_t e_shstrndx) {
    b.insert(b.end(), {0x7Fu, 'E', 'L', 'F', 2u, 1u, 1u, 0u, 0, 0, 0, 0, 0, 0, 0, 0});  // ELFCLASS64, ELFDATA2LSB
    push16(b, e_type);
    push16(b, EM_RISCV);
    push32(b, 1u);
    push64(b, e_entry);
    push64(b, e_phoff);
    push64(b, e_shoff);
    push32(b, EF_RISCV_FLOAT_ABI_DOUBLE);
    push16(b, 64u);
    push16(b, e_phnum ? 56u : 0u);
    push16(b, e_phnum);
    push16(b, e_shnum ? 64u : 0u);
    push16(b, e_shnum);
    push16(b, e_shstrndx);
}

inline void write_phdr(std::vector<uint8_t>& b, uint32_t type, uint32_t flags, uint64_t off, uint64_t vaddr, uint64_t filesz,
                       uint64_t memsz, uint64_t align) {
    push32(b, type);
    push32(b, flags);
    push64(b, off);
    push64(b, vaddr);
    push64(b, vaddr);
    push64(b, filesz);
    push64(b, memsz);
    push64(b, align);
}

inline void write_shdr(std::vector<uint8_t>& b, uint32_t name, uint32_t type, uint64_t flags, uint64_t addr, uint64_t off,
                       uint64_t size, uint32_t link, uint32_t info, uint64_t align, uint64_t entsize) {
    push32(b, name);
    push32(b, type);
    push64(b, flags);
    push64(b, addr);
    push64(b, off);
    push64(b, size);
    push32(b, link);
    push32(b, info);
    push64(b, align);
    push64(b, entsize);
}

}  // namespace elf_detail

// Relocatable ELF64 ET_REL (.o) for EM_RISCV
inline std::expected<std::vector<uint8_t>, std::string> emit_rv64_elf_obj(const Rv64CompiledUnit& u) {
    if (!u.cert.verified) return std::unexpected("rv64.elf_obj: refusing unverified RV64 code");
    const std::vector<uint8_t> note = elf_detail::make_cert_note(u.cert);

    std::string shstrtab;
    shstrtab.push_back('\0');
    const uint32_t sh_text = uint32_t(shstrtab.size()); shstrtab += ".text"; shstrtab.push_back('\0');
    const uint32_t sh_note = uint32_t(shstrtab.size()); shstrtab += ".note.jot.cert"; shstrtab.push_back('\0');
    const uint32_t sh_sym = uint32_t(shstrtab.size()); shstrtab += ".symtab"; shstrtab.push_back('\0');
    const uint32_t sh_str = uint32_t(shstrtab.size()); shstrtab += ".strtab"; shstrtab.push_back('\0');
    const uint32_t sh_shstr = uint32_t(shstrtab.size()); shstrtab += ".shstrtab"; shstrtab.push_back('\0');

    std::string strtab;
    strtab.push_back('\0');
    const uint32_t sym_name = uint32_t(strtab.size()); strtab += u.symbol; strtab.push_back('\0');

    std::vector<uint8_t> symtab(24, 0);  // STN_UNDEF
    elf_detail::push32(symtab, sym_name);
    symtab.push_back(uint8_t((1u << 4) | 2u));  // STB_GLOBAL | STT_FUNC
    symtab.push_back(0);
    elf_detail::push16(symtab, 1u);  // .text
    elf_detail::push64(symtab, 0u);
    elf_detail::push64(symtab, u.code.size());

    std::vector<uint8_t> img(64, 0);
    const size_t text_off = img.size(); img.insert(img.end(), u.code.begin(), u.code.end()); elf_detail::pad_to(img, 8);
    const size_t note_off = img.size(); img.insert(img.end(), note.begin(), note.end()); elf_detail::pad_to(img, 8);
    const size_t sym_off = img.size(); img.insert(img.end(), symtab.begin(), symtab.end()); elf_detail::pad_to(img, 8);
    const size_t str_off = img.size(); img.insert(img.end(), strtab.begin(), strtab.end()); elf_detail::pad_to(img, 8);
    const size_t shstr_off = img.size(); img.insert(img.end(), shstrtab.begin(), shstrtab.end()); elf_detail::pad_to(img, 8);

    const size_t shoff = img.size();
    elf_detail::write_shdr(img, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    elf_detail::write_shdr(img, sh_text, 1, 0x6, 0, text_off, u.code.size(), 0, 0, 16, 0);
    elf_detail::write_shdr(img, sh_note, 7, 0x2, 0, note_off, note.size(), 0, 0, 4, 0);
    elf_detail::write_shdr(img, sh_sym, 2, 0, 0, sym_off, symtab.size(), 4, 1, 8, 24);
    elf_detail::write_shdr(img, sh_str, 3, 0, 0, str_off, strtab.size(), 0, 0, 1, 0);
    elf_detail::write_shdr(img, sh_shstr, 3, 0, 0, shstr_off, shstrtab.size(), 0, 0, 1, 0);

    std::vector<uint8_t> hdr;
    elf_detail::write_elf64_ehdr(hdr, 1u /* ET_REL */, 0, 0, shoff, 0, 6, 5);
    std::memcpy(img.data(), hdr.data(), 64);
    return img;
}

// Shared Library ELF64 ET_DYN (.so) for EM_RISCV with W^X PT_LOAD + exported symbol + PT_NOTE
inline std::expected<std::vector<uint8_t>, std::string> emit_rv64_elf_so(const Rv64CompiledUnit& u) {
    if (!u.cert.verified) return std::unexpected("rv64.elf_so: refusing unverified RV64 code");
    constexpr uint64_t kPage = 0x1000u;
    const std::vector<uint8_t> note = elf_detail::make_cert_note(u.cert);

    // Page 0 (PF_R): ELF header + 3 Phdrs + .note.jot.cert + .dynstr + .dynsym + .hash + .dynamic
    // Page 1 (PF_R | PF_X, W^X!): verified RV64 machine code at vaddr 0x1000
    std::string dynstr;
    dynstr.push_back('\0');
    const uint32_t sym_off_str = uint32_t(dynstr.size()); dynstr += u.symbol; dynstr.push_back('\0');

    std::vector<uint8_t> dynsym(24, 0);
    elf_detail::push32(dynsym, sym_off_str);
    dynsym.push_back(uint8_t((1u << 4) | 2u));  // STB_GLOBAL | STT_FUNC
    dynsym.push_back(0);
    elf_detail::push16(dynsym, 1u);
    elf_detail::push64(dynsym, kPage);  // exported at 0x1000
    elf_detail::push64(dynsym, u.code.size());

    std::vector<uint8_t> sysv_hash;
    elf_detail::push32(sysv_hash, 1u);  // nbucket=1
    elf_detail::push32(sysv_hash, 2u);  // nchain=2
    elf_detail::push32(sysv_hash, 1u);  // bucket[0]=1
    elf_detail::push32(sysv_hash, 0u);  // chain[0]=0
    elf_detail::push32(sysv_hash, 0u);  // chain[1]=0

    const size_t note_off = 64 + 3 * 56;
    const size_t hash_off = (note_off + note.size() + 7u) & ~7u;
    const size_t dynsym_off = (hash_off + sysv_hash.size() + 7u) & ~7u;
    const size_t dynstr_off = (dynsym_off + dynsym.size() + 7u) & ~7u;
    const size_t dynamic_off = (dynstr_off + dynstr.size() + 7u) & ~7u;

    std::vector<uint8_t> dyn;
    auto push_dyn = [&](uint64_t tag, uint64_t val) { elf_detail::push64(dyn, tag); elf_detail::push64(dyn, val); };
    push_dyn(4u /* DT_HASH */, hash_off);
    push_dyn(5u /* DT_STRTAB */, dynstr_off);
    push_dyn(6u /* DT_SYMTAB */, dynsym_off);
    push_dyn(10u /* DT_STRSZ */, dynstr.size());
    push_dyn(11u /* DT_SYMENT */, 24u);
    push_dyn(0u /* DT_NULL */, 0u);

    const size_t ro_end = dynamic_off + dyn.size();
    std::vector<uint8_t> img;
    elf_detail::write_elf64_ehdr(img, 3u /* ET_DYN */, 0, 64, 0, 3, 0, 0);
    elf_detail::write_phdr(img, 1u /* PT_LOAD */, 4u /* PF_R */, 0, 0, ro_end, ro_end, kPage);
    elf_detail::write_phdr(img, 1u /* PT_LOAD */, 5u /* PF_R|PF_X */, kPage, kPage, u.code.size(), u.code.size(), kPage);
    elf_detail::write_phdr(img, 2u /* PT_DYNAMIC */, 4u /* PF_R */, dynamic_off, dynamic_off, dyn.size(), dyn.size(), 8u);
    img.resize(note_off, 0); img.insert(img.end(), note.begin(), note.end());
    img.resize(hash_off, 0); img.insert(img.end(), sysv_hash.begin(), sysv_hash.end());
    img.resize(dynsym_off, 0); img.insert(img.end(), dynsym.begin(), dynsym.end());
    img.resize(dynstr_off, 0); img.insert(img.end(), dynstr.begin(), dynstr.end());
    img.resize(dynamic_off, 0); img.insert(img.end(), dyn.begin(), dyn.end());
    img.resize(kPage, 0);
    img.insert(img.end(), u.code.begin(), u.code.end());
    return img;
}

// Standalone Zero-Libc Static PIE ELF64 Executable (EM_RISCV, W^X)
// Sealed _start stub calls verified entry at +16 (with a0..a7 = 0) and invokes Linux RV64 exit_group (a7=94, ecall).
inline std::expected<std::vector<uint8_t>, std::string> emit_rv64_elf_exe(const Rv64CompiledUnit& u) {
    if (!u.cert.verified) return std::unexpected("rv64.elf_exe: refusing unverified RV64 code");
    constexpr uint64_t kPage = 0x1000u;
    const std::vector<uint8_t> note = elf_detail::make_cert_note(u.cert);

    // Sealed 16-byte _start wrapper:
    //   0: addi a0, zero, 0   (0x00000513)
    //   4: jal  ra, +12       (calls verified payload at +16)
    //   8: addi a7, zero, 94  (Linux RISC-V __NR_exit_group = 94)
    //  12: ecall              (0x00000073)
    Rv64Asm stub;
    stub.addi(10, 0, 0);
    stub.emit32(Rv64Asm::enc_j(1, 12));
    stub.addi(17, 0, 94);
    stub.emit32(0x00000073u);

    std::vector<uint8_t> text = stub.buf;
    text.insert(text.end(), u.code.begin(), u.code.end());

    const size_t note_off = 64 + 3 * 56;
    const size_t ro_end = note_off + note.size();
    std::vector<uint8_t> img;
    elf_detail::write_elf64_ehdr(img, 3u /* ET_DYN PIE */, kPage, 64, 0, 3, 0, 0);
    elf_detail::write_phdr(img, 1u /* PT_LOAD */, 4u /* PF_R */, 0, 0, ro_end, ro_end, kPage);
    elf_detail::write_phdr(img, 1u /* PT_LOAD */, 5u /* PF_R|PF_X */, kPage, kPage, text.size(), text.size(), kPage);
    elf_detail::write_phdr(img, 4u /* PT_NOTE */, 4u /* PF_R */, note_off, note_off, note.size(), note.size(), 4u);
    img.resize(note_off, 0);
    img.insert(img.end(), note.begin(), note.end());
    img.resize(kPage, 0);
    img.insert(img.end(), text.begin(), text.end());
    return img;
}

}  // namespace jot::rv64
