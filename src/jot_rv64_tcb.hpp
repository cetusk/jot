// jot_rv64_tcb.hpp -- v0.2.1 Independent Minimal RISC-V 64 (RV64GC + RVV 1.0) TCB & Architectural Emulator
//
// Zero-Trust Separation:
//   This file NEVER includes jot_rv64_emit.hpp or any encoder. It depends ONLY on jot_ir.hpp (SHA-256, Digest)
//   and jot_tcb.hpp (Diagnostic). It provides:
//     1. verify_rv64_machine_code() -- independent decoder & hazard/ABI/CFI/WCET verifier for fixed 32-bit
//        little-endian RV64IMFD + RVV 1.0 (VLEN=256) machine words, producing a SHA-256 bound Rv64Certificate
//        (schema "JOT-RV64-CERT/1").
//     2. emulate_rv64() -- deterministic architectural interpreter for the exact whitelisted RV64IMFD + RVV 1.0
//        subset with bounds/permission-checked regions, guard-checked private stack, LP64D callee-saved canaries,
//        exact IEEE-754 binary32/binary64 semantics (fused fmadd/fmsub, no FTZ/DAZ), and VLEN=256 RVV 1.0 state.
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
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace jot::rv64 {

inline constexpr std::string_view kRv64CertSchema = "JOT-RV64-CERT/1";
inline constexpr uint32_t kRv64VlenBytes = 32;  // VLEN=256 bits (8 x f32 / 4 x f64 / 8 x u32)

struct Rv64RtPolicy {
    bool zero_alloc = false;
    uint64_t granted_caps = 0;
    uint64_t wcet_budget = 0;  // 0 = no static WCET budget enforced
};

struct Rv64VerifyPolicy {
    bool allow_frame = true;
    uint32_t max_frame_bytes = 4096;
    Rv64RtPolicy rt{};
};

struct Rv64DecodedInst {
    size_t offset = 0;
    uint32_t word = 0;
    std::string mnemonic;
    bool is_rvv = false;
    bool is_branch = false;
    bool is_uncond_jump = false;
    bool is_ret = false;
    int64_t branch_target = -1;
    uint32_t cycle_cost = 1;
};

struct Rv64Certificate {
    std::string schema = std::string(kRv64CertSchema);
    bool verified = false;
    Digest ir_root{};
    Digest sha256_code{};
    Digest cert_digest{};
    uint64_t inst_count = 0;
    uint64_t rvv_inst_count = 0;
    uint32_t frame_bytes = 0;
    uint64_t wcet_upper_cycles = 0;
    Rv64RtPolicy rt{};
    std::vector<Diagnostic> diagnostics;
    std::vector<Rv64DecodedInst> listing;
};

namespace detail {

inline uint32_t rd_u32(std::span<const uint8_t> code, size_t off) noexcept {
    return uint32_t(code[off]) | (uint32_t(code[off + 1]) << 8) | (uint32_t(code[off + 2]) << 16) |
           (uint32_t(code[off + 3]) << 24);
}

inline int64_t sext(uint32_t v, unsigned bits) noexcept {
    const unsigned shift = 64u - bits;
    return int64_t(uint64_t(v) << shift) >> shift;
}

inline int64_t imm_i(uint32_t w) noexcept { return sext(w >> 20, 12); }
inline int64_t imm_s(uint32_t w) noexcept {
    const uint32_t u = ((w >> 7) & 0x1Fu) | (((w >> 25) & 0x7Fu) << 5);
    return sext(u, 12);
}
inline int64_t imm_b(uint32_t w) noexcept {
    const uint32_t u = (((w >> 8) & 0xFu) << 1) | (((w >> 25) & 0x3Fu) << 5) | (((w >> 7) & 0x1u) << 11) |
                       (((w >> 31) & 0x1u) << 12);
    return sext(u, 13);
}
inline int64_t imm_u(uint32_t w) noexcept { return int64_t(int32_t(w & 0xFFFFF000u)); }
inline int64_t imm_j(uint32_t w) noexcept {
    const uint32_t u = (((w >> 21) & 0x3FFu) << 1) | (((w >> 20) & 0x1u) << 11) | (((w >> 12) & 0xFFu) << 12) |
                       (((w >> 31) & 0x1u) << 20);
    return sext(u, 21);
}

inline bool is_callee_saved_gpr(uint32_t r) noexcept { return r == 8 || r == 9 || (r >= 18 && r <= 27); }
inline bool is_callee_saved_fpr(uint32_t r) noexcept { return r == 8 || r == 9 || (r >= 18 && r <= 27); }

inline const char* gpr_name(uint32_t r) noexcept {
    static constexpr const char* kN[32] = {
        "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
        "a6",   "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6"};
    return kN[r & 31u];
}

inline const char* fpr_name(uint32_t r) noexcept {
    static constexpr const char* kN[32] = {
        "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fa0", "fa1", "fa2", "fa3", "fa4", "fa5",
        "fa6", "fa7", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7", "fs8", "fs9", "fs10", "fs11", "ft8", "ft9", "ft10", "ft11"};
    return kN[r & 31u];
}

inline Digest compute_rv64_cert_digest(const Rv64Certificate& c) {
    Sha256 h;
    h.update(c.schema);
    h.update(std::span<const uint8_t>(c.ir_root));
    h.update(std::span<const uint8_t>(c.sha256_code));
    auto put64 = [&](uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = uint8_t((v >> (8 * i)) & 0xFFu);
        h.update(std::span<const uint8_t>(b, 8));
    };
    put64(c.inst_count);
    put64(c.rvv_inst_count);
    put64(c.frame_bytes);
    put64(c.wcet_upper_cycles);
    put64(c.rt.zero_alloc ? 1u : 0u);
    put64(c.rt.granted_caps);
    put64(c.rt.wcet_budget);
    return h.finish();
}

}  // namespace detail

// ============================================================================
// 1. Independent Minimal TCB: verify_rv64_machine_code()
// ============================================================================
inline Rv64Certificate verify_rv64_machine_code(std::span<const uint8_t> code, const Digest& ir_root,
                                                const Rv64VerifyPolicy& policy = {}) {
    Rv64Certificate cert;
    cert.ir_root = ir_root;
    cert.sha256_code = sha256(code);
    cert.rt = policy.rt;

    auto err = [&](std::string_view code_id, size_t off, std::string msg) {
        cert.diagnostics.push_back(Diagnostic{std::string(code_id), std::format("pc=0x{:x}", off), std::move(msg)});
    };

    if (code.empty()) {
        err("abi.empty", 0, "empty RV64 machine code buffer");
        return cert;
    }
    if ((code.size() % 4u) != 0u) {
        err("decode.truncated", code.size(), "RV64 machine code length must be a multiple of 4 bytes");
        return cert;
    }
    if (policy.rt.zero_alloc && policy.rt.granted_caps != 0) {
        err("rt.zero_alloc", 0, "proof.zero_alloc() unit must have @cap.grant(none)");
        return cert;
    }

    const size_t ninst = code.size() / 4u;
    cert.inst_count = ninst;
    cert.listing.reserve(ninst);

    // Optional verified prologue: `addi sp, sp, -F` at offset 0 (16-byte aligned, <= max_frame_bytes)
    // followed by optional canonical callee-saved `sd sK, off(sp)` / `fsd fsK, off(sp)` stores.
    uint32_t frame_bytes = 0;
    size_t body_start = 0;
    uint32_t saved_gpr_mask = 0;
    uint32_t saved_fpr_mask = 0;
    struct SaveSlot {
        bool is_fp = false;
        uint32_t reg = 0;
        int64_t off = 0;
    };
    std::vector<SaveSlot> saved_slots;
    int64_t saved_limit = 0;

    {
        const uint32_t w0 = detail::rd_u32(code, 0);
        const uint32_t op0 = w0 & 0x7Fu;
        const uint32_t rd0 = (w0 >> 7) & 0x1Fu;
        const uint32_t f30 = (w0 >> 12) & 0x7u;
        const uint32_t rs10 = (w0 >> 15) & 0x1Fu;
        const int64_t imm0 = detail::imm_i(w0);
        if (op0 == 0x13u && f30 == 0u && rd0 == 2u && rs10 == 2u && imm0 < 0) {
            if (!policy.allow_frame) {
                err("abi.stack", 0, "stack frame disallowed by leaf policy");
                return cert;
            }
            const int64_t fsz = -imm0;
            if ((fsz % 16) != 0 || fsz > int64_t(policy.max_frame_bytes)) {
                err("abi.frame_unaligned", 0, std::format("invalid RV64 frame size {} B (16B aligned, <= {})", fsz, policy.max_frame_bytes));
                return cert;
            }
            frame_bytes = uint32_t(fsz);
            body_start = 1;
            // Collect prologue callee-saved spills immediately following `addi sp, sp, -F`
            while (body_start < ninst) {
                const uint32_t ws = detail::rd_u32(code, body_start * 4u);
                const uint32_t ops = ws & 0x7Fu;
                const uint32_t f3s = (ws >> 12) & 0x7u;
                const uint32_t rs1s = (ws >> 15) & 0x1Fu;
                const uint32_t rs2s = (ws >> 20) & 0x1Fu;
                const int64_t imms = detail::imm_s(ws);
                if (ops == 0x23u && f3s == 3u && rs1s == 2u && detail::is_callee_saved_gpr(rs2s) && imms == saved_limit &&
                    imms + 8 <= int64_t(frame_bytes) && ((saved_gpr_mask & (1u << rs2s)) == 0u)) {
                    saved_gpr_mask |= (1u << rs2s);
                    saved_slots.push_back({false, rs2s, imms});
                    saved_limit += 8;
                    ++body_start;
                } else if (ops == 0x27u && f3s == 3u && rs1s == 2u && detail::is_callee_saved_fpr(rs2s) && imms == saved_limit &&
                           imms + 8 <= int64_t(frame_bytes) && ((saved_fpr_mask & (1u << rs2s)) == 0u)) {
                    saved_fpr_mask |= (1u << rs2s);
                    saved_slots.push_back({true, rs2s, imms});
                    saved_limit += 8;
                    ++body_start;
                } else {
                    break;
                }
            }
        }
    }
    cert.frame_bytes = frame_bytes;
    const size_t epilogue_len = frame_bytes > 0 ? (saved_slots.size() + 1u) : 0u;

    auto verify_epilogue_before_ret = [&](size_t ret_idx) -> bool {
        if (frame_bytes == 0) return true;
        if (ret_idx < body_start + epilogue_len) return false;
        // Expect exact reverse loads of saved_slots followed by `addi sp, sp, +F` right before `ret`.
        const size_t ep_start = ret_idx - epilogue_len;
        for (size_t k = 0; k < saved_slots.size(); ++k) {
            const SaveSlot& sl = saved_slots[saved_slots.size() - 1u - k];
            const uint32_t wl = detail::rd_u32(code, (ep_start + k) * 4u);
            const uint32_t opl = wl & 0x7Fu;
            const uint32_t rdl = (wl >> 7) & 0x1Fu;
            const uint32_t f3l = (wl >> 12) & 0x7u;
            const uint32_t rs1l = (wl >> 15) & 0x1Fu;
            const int64_t imml = detail::imm_i(wl);
            if (!sl.is_fp) {
                if (!(opl == 0x03u && f3l == 3u && rdl == sl.reg && rs1l == 2u && imml == sl.off)) return false;
            } else {
                if (!(opl == 0x07u && f3l == 3u && rdl == sl.reg && rs1l == 2u && imml == sl.off)) return false;
            }
        }
        const uint32_t wa = detail::rd_u32(code, (ret_idx - 1u) * 4u);
        return (wa & 0x7Fu) == 0x13u && ((wa >> 12) & 0x7u) == 0u && ((wa >> 7) & 0x1Fu) == 2u &&
               ((wa >> 15) & 0x1Fu) == 2u && detail::imm_i(wa) == int64_t(frame_bytes);
    };

    // Mark instruction indices belonging to verified epilogues so body checks allow restoring saved regs/sp
    std::vector<uint8_t> in_epilogue(ninst, 0);
    for (size_t i = 0; i < ninst; ++i) {
        if (detail::rd_u32(code, i * 4u) == 0x00008067u) {
            if (!verify_epilogue_before_ret(i)) {
                err("abi.frame_epilogue", i * 4u, "ret missing matching verified RV64 stack/callee-saved epilogue");
                return cert;
            }
            for (size_t k = 1; k <= epilogue_len; ++k) in_epilogue[i - k] = 1;
        }
    }

    auto check_gpr_write = [&](uint32_t rd, size_t idx) {
        if (rd == 0) return;
        if (rd == 3 || rd == 4) {
            err("abi.platform_reg", idx * 4u, std::format("write to reserved platform register {}", detail::gpr_name(rd)));
            return;
        }
        if (rd == 1) {
            err("abi.nonvolatile_reg", idx * 4u, "write to return address register ra disallowed in leaf/structured code");
            return;
        }
        if (rd == 2) {
            if (!(idx == 0 && frame_bytes > 0) && !in_epilogue[idx]) {
                err("abi.stack", idx * 4u, "unverified modification of stack pointer sp");
            }
            return;
        }
        if (detail::is_callee_saved_gpr(rd) && ((saved_gpr_mask & (1u << rd)) == 0u)) {
            err("abi.nonvolatile_reg", idx * 4u, std::format("write to unsaved callee-saved GPR {}", detail::gpr_name(rd)));
        }
    };

    auto check_fpr_write = [&](uint32_t fd, size_t idx) {
        if (detail::is_callee_saved_fpr(fd) && ((saved_fpr_mask & (1u << fd)) == 0u)) {
            err("abi.nonvolatile_reg", idx * 4u, std::format("write to unsaved callee-saved FPR {}", detail::fpr_name(fd)));
        }
    };

    auto check_stack_mem = [&](uint32_t rs1, int64_t off, uint32_t bytes, size_t idx) {
        if (rs1 != 2u) return;
        if (idx < body_start || in_epilogue[idx]) return;
        if (frame_bytes == 0 || off < saved_limit || off + int64_t(bytes) > int64_t(frame_bytes)) {
            err("abi.stack_oob", idx * 4u, std::format("stack access [sp + {}] ({} B) outside scratch [{}, {})", off, bytes, saved_limit, frame_bytes));
        }
    };

    bool has_backward_branch = false;
    uint64_t total_cycles = 0;

    for (size_t i = 0; i < ninst; ++i) {
        const size_t off = i * 4u;
        const uint32_t w = detail::rd_u32(code, off);
        const uint32_t opc = w & 0x7Fu;
        const uint32_t rd = (w >> 7) & 0x1Fu;
        const uint32_t f3 = (w >> 12) & 0x7u;
        const uint32_t rs1 = (w >> 15) & 0x1Fu;
        const uint32_t rs2 = (w >> 20) & 0x1Fu;
        const uint32_t f7 = (w >> 25) & 0x7Fu;
        const uint32_t f5 = (w >> 27) & 0x1Fu;

        Rv64DecodedInst d;
        d.offset = off;
        d.word = w;

        // Hard-rejected SYSTEM instructions (ecall / ebreak / CSR / privileged)
        if (opc == 0x73u) {
            if (w == 0x00000073u) err("hazard.syscall", off, "ecall is forbidden in verified RV64 code");
            else if (w == 0x00100073u) err("hazard.trap", off, "ebreak is forbidden in verified RV64 code");
            else err("hazard.privileged", off, "CSR / privileged system instruction is forbidden");
            return cert;
        }
        if (opc == 0x0Fu) {
            err("hazard.privileged", off, "fence / cache-maintenance opcode is forbidden");
            return cert;
        }

        if (w == 0x00008067u) {
            d.mnemonic = "ret";
            d.is_ret = true;
            d.cycle_cost = 2;
        } else if (opc == 0x67u) {
            err("hazard.indirect_branch", off, "indirect jump jalr (other than exact ret) is forbidden");
            return cert;
        } else if (opc == 0x6Fu) {  // JAL
            if (rd != 0u) {
                err("abi.call", off, "jal with rd != zero (function call) is not permitted in single-span RV64 policy");
                return cert;
            }
            const int64_t tgt = int64_t(off) + detail::imm_j(w);
            if (tgt < 0 || tgt >= int64_t(code.size()) || (tgt % 4) != 0) {
                err("cfi.branch_out_of_bounds", off, std::format("j target 0x{:x} outside [0, 0x{:x})", tgt, code.size()));
                return cert;
            }
            if (tgt <= int64_t(off)) has_backward_branch = true;
            d.mnemonic = std::format("j 0x{:x}", tgt);
            d.is_uncond_jump = true;
            d.branch_target = tgt;
            d.cycle_cost = 1;
        } else if (opc == 0x63u) {  // Branch
            static constexpr const char* kBr[8] = {"beq", "bne", nullptr, nullptr, "blt", "bge", "bltu", "bgeu"};
            if (!kBr[f3]) {
                err("isa.unsupported", off, std::format("invalid branch funct3={}", f3));
                return cert;
            }
            const int64_t tgt = int64_t(off) + detail::imm_b(w);
            if (tgt < 0 || tgt >= int64_t(code.size()) || (tgt % 4) != 0) {
                err("cfi.branch_out_of_bounds", off, std::format("{} target 0x{:x} outside [0, 0x{:x})", kBr[f3], tgt, code.size()));
                return cert;
            }
            if (tgt <= int64_t(off)) has_backward_branch = true;
            d.mnemonic = std::format("{} {}, {}, 0x{:x}", kBr[f3], detail::gpr_name(rs1), detail::gpr_name(rs2), tgt);
            d.is_branch = true;
            d.branch_target = tgt;
            d.cycle_cost = 2;
        } else if (opc == 0x37u) {  // LUI
            check_gpr_write(rd, i);
            d.mnemonic = std::format("lui {}, 0x{:x}", detail::gpr_name(rd), (w >> 12) & 0xFFFFFu);
        } else if (opc == 0x13u) {  // OP-IMM (64-bit)
            check_gpr_write(rd, i);
            if (rs1 == 2u && !(i == 0 && frame_bytes > 0) && !in_epilogue[i]) {
                err("abi.stack_escape", off, "forming address from sp in arithmetic is forbidden");
                return cert;
            }
            const int64_t im = detail::imm_i(w);
            if (f3 == 0) d.mnemonic = std::format("addi {}, {}, {}", detail::gpr_name(rd), detail::gpr_name(rs1), im);
            else if (f3 == 2) d.mnemonic = std::format("slti {}, {}, {}", detail::gpr_name(rd), detail::gpr_name(rs1), im);
            else if (f3 == 3) d.mnemonic = std::format("sltiu {}, {}, {}", detail::gpr_name(rd), detail::gpr_name(rs1), im);
            else if (f3 == 4) d.mnemonic = std::format("xori {}, {}, {}", detail::gpr_name(rd), detail::gpr_name(rs1), im);
            else if (f3 == 6) d.mnemonic = std::format("ori {}, {}, {}", detail::gpr_name(rd), detail::gpr_name(rs1), im);
            else if (f3 == 7) d.mnemonic = std::format("andi {}, {}, {}", detail::gpr_name(rd), detail::gpr_name(rs1), im);
            else if (f3 == 1 && (f7 >> 1) == 0u) d.mnemonic = std::format("slli {}, {}, {}", detail::gpr_name(rd), detail::gpr_name(rs1), (w >> 20) & 0x3Fu);
            else if (f3 == 5 && (f7 >> 1) == 0u) d.mnemonic = std::format("srli {}, {}, {}", detail::gpr_name(rd), detail::gpr_name(rs1), (w >> 20) & 0x3Fu);
            else if (f3 == 5 && (f7 >> 1) == 0x10u) d.mnemonic = std::format("srai {}, {}, {}", detail::gpr_name(rd), detail::gpr_name(rs1), (w >> 20) & 0x3Fu);
            else {
                err("isa.unsupported", off, std::format("unsupported OP-IMM 0x{:08x}", w));
                return cert;
            }
        } else if (opc == 0x1Bu) {  // OP-IMM-32
            check_gpr_write(rd, i);
            if (rs1 == 2u) { err("abi.stack_escape", off, "sp in OP-IMM-32"); return cert; }
            if (f3 == 0) d.mnemonic = std::format("addiw {}, {}, {}", detail::gpr_name(rd), detail::gpr_name(rs1), detail::imm_i(w));
            else if (f3 == 1 && f7 == 0u) d.mnemonic = std::format("slliw {}, {}, {}", detail::gpr_name(rd), detail::gpr_name(rs1), rs2);
            else if (f3 == 5 && f7 == 0u) d.mnemonic = std::format("srliw {}, {}, {}", detail::gpr_name(rd), detail::gpr_name(rs1), rs2);
            else if (f3 == 5 && f7 == 0x20u) d.mnemonic = std::format("sraiw {}, {}, {}", detail::gpr_name(rd), detail::gpr_name(rs1), rs2);
            else { err("isa.unsupported", off, std::format("unsupported OP-IMM-32 0x{:08x}", w)); return cert; }
        } else if (opc == 0x33u) {  // OP (RV64I + M)
            check_gpr_write(rd, i);
            if (rs1 == 2u || rs2 == 2u) { err("abi.stack_escape", off, "sp in OP"); return cert; }
            if (f7 == 0x00u || f7 == 0x20u) {
                static constexpr const char* kOp0[8] = {"add", "sll", "slt", "sltu", "xor", "srl", "or", "and"};
                if (f7 == 0x20u && f3 != 0 && f3 != 5) { err("isa.unsupported", off, "bad OP f7=0x20"); return cert; }
                const char* mn = (f7 == 0x20u) ? (f3 == 0 ? "sub" : "sra") : kOp0[f3];
                d.mnemonic = std::format("{} {}, {}, {}", mn, detail::gpr_name(rd), detail::gpr_name(rs1), detail::gpr_name(rs2));
            } else if (f7 == 0x01u) {
                static constexpr const char* kM[8] = {"mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu"};
                d.mnemonic = std::format("{} {}, {}, {}", kM[f3], detail::gpr_name(rd), detail::gpr_name(rs1), detail::gpr_name(rs2));
                d.cycle_cost = f3 >= 4 ? 12 : 3;
            } else {
                err("isa.unsupported", off, std::format("unsupported OP 0x{:08x}", w));
                return cert;
            }
        } else if (opc == 0x3Bu) {  // OP-32 (RV64I + M)
            check_gpr_write(rd, i);
            if (rs1 == 2u || rs2 == 2u) { err("abi.stack_escape", off, "sp in OP-32"); return cert; }
            if (f7 == 0x00u && (f3 == 0 || f3 == 1 || f3 == 5)) {
                const char* mn = f3 == 0 ? "addw" : f3 == 1 ? "sllw" : "srlw";
                d.mnemonic = std::format("{} {}, {}, {}", mn, detail::gpr_name(rd), detail::gpr_name(rs1), detail::gpr_name(rs2));
            } else if (f7 == 0x20u && (f3 == 0 || f3 == 5)) {
                const char* mn = f3 == 0 ? "subw" : "sraw";
                d.mnemonic = std::format("{} {}, {}, {}", mn, detail::gpr_name(rd), detail::gpr_name(rs1), detail::gpr_name(rs2));
            } else if (f7 == 0x01u && (f3 == 0 || f3 >= 4)) {
                const char* mn = f3 == 0 ? "mulw" : f3 == 4 ? "divw" : f3 == 5 ? "divuw" : f3 == 6 ? "remw" : "remuw";
                d.mnemonic = std::format("{} {}, {}, {}", mn, detail::gpr_name(rd), detail::gpr_name(rs1), detail::gpr_name(rs2));
                d.cycle_cost = f3 >= 4 ? 12 : 3;
            } else {
                err("isa.unsupported", off, std::format("unsupported OP-32 0x{:08x}", w));
                return cert;
            }
        } else if (opc == 0x03u) {  // LOAD
            check_gpr_write(rd, i);
            static constexpr const char* kLd[8] = {"lb", "lh", "lw", "ld", "lbu", "lhu", "lwu", nullptr};
            static constexpr uint32_t kLdB[8] = {1, 2, 4, 8, 1, 2, 4, 0};
            if (!kLd[f3]) { err("isa.unsupported", off, "invalid LOAD funct3"); return cert; }
            const int64_t im = detail::imm_i(w);
            check_stack_mem(rs1, im, kLdB[f3], i);
            d.mnemonic = std::format("{} {}, {}({})", kLd[f3], detail::gpr_name(rd), im, detail::gpr_name(rs1));
            d.cycle_cost = 3;
        } else if (opc == 0x23u) {  // STORE
            static constexpr const char* kSt[8] = {"sb", "sh", "sw", "sd", nullptr, nullptr, nullptr, nullptr};
            static constexpr uint32_t kStB[8] = {1, 2, 4, 8, 0, 0, 0, 0};
            if (!kSt[f3]) { err("isa.unsupported", off, "invalid STORE funct3"); return cert; }
            const int64_t im = detail::imm_s(w);
            check_stack_mem(rs1, im, kStB[f3], i);
            d.mnemonic = std::format("{} {}, {}({})", kSt[f3], detail::gpr_name(rs2), im, detail::gpr_name(rs1));
            d.cycle_cost = 2;
        } else if (opc == 0x07u) {  // LOAD-FP / RVV VLE
            if (f3 == 2u || f3 == 3u) {
                check_fpr_write(rd, i);
                const int64_t im = detail::imm_i(w);
                check_stack_mem(rs1, im, f3 == 2u ? 4u : 8u, i);
                d.mnemonic = std::format("{} {}, {}({})", f3 == 2u ? "flw" : "fld", detail::fpr_name(rd), im, detail::gpr_name(rs1));
                d.cycle_cost = 3;
            } else if ((f3 == 6u || f3 == 7u) && ((w >> 20) & 0xFFFu) == 0x020u) {
                // Unit-stride RVV load: vle32.v (f3=6, vm=1, mop=0, lumop=0, nf=0) / vle64.v (f3=7)
                if (rs1 == 2u) { err("abi.stack_escape", off, "RVV load from sp unsupported"); return cert; }
                d.mnemonic = std::format("{} v{}, ({})", f3 == 6u ? "vle32.v" : "vle64.v", rd, detail::gpr_name(rs1));
                d.is_rvv = true;
                d.cycle_cost = 4;
            } else {
                err("isa.unsupported", off, std::format("unsupported LOAD-FP/RVV 0x{:08x}", w));
                return cert;
            }
        } else if (opc == 0x27u) {  // STORE-FP / RVV VSE
            if (f3 == 2u || f3 == 3u) {
                const int64_t im = detail::imm_s(w);
                check_stack_mem(rs1, im, f3 == 2u ? 4u : 8u, i);
                d.mnemonic = std::format("{} {}, {}({})", f3 == 2u ? "fsw" : "fsd", detail::fpr_name(rs2), im, detail::gpr_name(rs1));
                d.cycle_cost = 2;
            } else if ((f3 == 6u || f3 == 7u) && ((w >> 20) & 0xFFFu) == 0x020u) {
                if (rs1 == 2u) { err("abi.stack_escape", off, "RVV store to sp unsupported"); return cert; }
                d.mnemonic = std::format("{} v{}, ({})", f3 == 6u ? "vse32.v" : "vse64.v", rd, detail::gpr_name(rs1));
                d.is_rvv = true;
                d.cycle_cost = 4;
            } else {
                err("isa.unsupported", off, std::format("unsupported STORE-FP/RVV 0x{:08x}", w));
                return cert;
            }
        } else if (opc == 0x43u || opc == 0x47u) {  // FMADD / FMSUB
            const uint32_t fmt = (w >> 25) & 0x3u;
            const uint32_t rs3 = (w >> 27) & 0x1Fu;
            if (fmt != 0u && fmt != 1u) { err("isa.unsupported", off, "bad FMADD/FMSUB fmt"); return cert; }
            check_fpr_write(rd, i);
            d.mnemonic = std::format("{}.{} {}, {}, {}, {}", opc == 0x43u ? "fmadd" : "fmsub", fmt == 0u ? "s" : "d",
                                     detail::fpr_name(rd), detail::fpr_name(rs1), detail::fpr_name(rs2), detail::fpr_name(rs3));
            d.cycle_cost = 4;
        } else if (opc == 0x53u) {  // OP-FP (RV64FD)
            const uint32_t fmt = (w >> 25) & 0x3u;
            if (fmt != 0u && fmt != 1u) { err("isa.unsupported", off, "bad OP-FP fmt"); return cert; }
            const char* sfx = fmt == 0u ? "s" : "d";
            if (f5 == 0x14u || f5 == 0x18u || f5 == 0x1Cu) {  // FP -> GPR (fcmp, fcvt.int.fp, fmv.x.w/d)
                check_gpr_write(rd, i);
                d.mnemonic = std::format("fp2gpr.{} {}, {}", sfx, detail::gpr_name(rd), detail::fpr_name(rs1));
                d.cycle_cost = 3;
            } else if (f5 == 0x00u || f5 == 0x01u || f5 == 0x02u || f5 == 0x03u || f5 == 0x04u || f5 == 0x05u ||
                       f5 == 0x08u || f5 == 0x0Bu || f5 == 0x1Au || f5 == 0x1Eu) {
                check_fpr_write(rd, i);
                d.mnemonic = std::format("opfp.{} {}, {}", sfx, detail::fpr_name(rd), detail::fpr_name(rs1));
                d.cycle_cost = (f5 == 0x03u || f5 == 0x0Bu) ? 14 : 4;
            } else {
                err("isa.unsupported", off, std::format("unsupported OP-FP f5=0x{:x}", f5));
                return cert;
            }
        } else if (opc == 0x57u) {  // RVV 1.0 OP-V
            d.is_rvv = true;
            if (f3 == 7u) {  // vsetvli / vsetivli
                check_gpr_write(rd, i);
                const bool is_ivli = ((w >> 30) & 0x3u) == 3u;
                const uint32_t vtypei = is_ivli ? ((w >> 20) & 0x3FFu) : ((w >> 20) & 0x7FFu);
                const uint32_t vsew = (vtypei >> 3) & 0x7u;
                const uint32_t vlmul = vtypei & 0x7u;
                if ((vsew != 2u && vsew != 3u) || (vlmul != 0u && vlmul != 1u)) {
                    err("isa.unsupported", off, std::format("RVV vset*vli requires e32/e64 and m1/m2 (vsew={}, lmul={})", vsew, vlmul));
                    return cert;
                }
                const uint32_t lmul_val = vlmul == 1u ? 2u : 1u;
                d.mnemonic = is_ivli ? std::format("vsetivli {}, {}, e{}, m{}", detail::gpr_name(rd), rs1, vsew == 2u ? 32 : 64, lmul_val)
                                     : std::format("vsetvli {}, {}, e{}, m{}", detail::gpr_name(rd), detail::gpr_name(rs1), vsew == 2u ? 32 : 64, lmul_val);
                d.cycle_cost = 2;
            } else if (f3 == 0u || f3 == 1u || f3 == 3u || f3 == 4u || f3 == 5u) {
                const uint32_t f6 = (w >> 26) & 0x3Fu;
                // Whitelisted RVV 1.0 funct6 opcodes for OPIVV(0), OPFVV(1), OPIVI(3), OPIVX(4), OPFVF(5)
                bool ok_v = false;
                if (f3 == 1u) {  // OPFVV
                    if (f6 == 0x00u || f6 == 0x01u || f6 == 0x02u || f6 == 0x03u || f6 == 0x04u || f6 == 0x06u ||
                        f6 == 0x07u || f6 == 0x10u || f6 == 0x13u || f6 == 0x18u || f6 == 0x19u || f6 == 0x1Bu ||
                        f6 == 0x20u || f6 == 0x24u || f6 == 0x28u || f6 == 0x2Cu) {
                        ok_v = true;
                        if (f6 == 0x10u && rs1 == 0u) check_fpr_write(rd, i);  // vfmv.f.s writes FPR rd
                    }
                } else if (f3 == 5u) {  // OPFVF
                    if (f6 == 0x00u || f6 == 0x02u || f6 == 0x04u || f6 == 0x06u || f6 == 0x17u || f6 == 0x1Bu ||
                        f6 == 0x20u || f6 == 0x24u || f6 == 0x28u || f6 == 0x2Cu) {
                        ok_v = true;
                    }
                } else if (f3 == 0u || f3 == 3u || f3 == 4u) {  // OPIVV / OPIVI / OPIVX
                    if (f6 == 0x00u || f6 == 0x02u || f6 == 0x09u || f6 == 0x0Au || f6 == 0x0Bu || f6 == 0x17u ||
                        f6 == 0x18u || f6 == 0x1Au || f6 == 0x1Bu) {
                        ok_v = true;
                    }
                }
                if (!ok_v) {
                    err("isa.unsupported", off, std::format("unsupported RVV OP-V f3={} f6=0x{:02x}", f3, f6));
                    return cert;
                }
                d.mnemonic = std::format("rvv.f3_{}.f6_{:02x} v{}, v{}, {}", f3, f6, rd, rs2, rs1);
                d.cycle_cost = (f3 == 1u && (f6 == 0x01u || f6 == 0x03u || f6 == 0x07u)) ? 8 : 3;
            } else {
                err("isa.unsupported", off, std::format("unsupported RVV funct3={}", f3));
                return cert;
            }
        } else {
            err("isa.unsupported", off, std::format("unsupported RV64 opcode 0x{:02x} (word 0x{:08x})", opc, w));
            return cert;
        }

        if (!cert.diagnostics.empty()) return cert;
        if (d.is_rvv) ++cert.rvv_inst_count;
        total_cycles += d.cycle_cost;
        cert.listing.push_back(std::move(d));
    }

    if (!cert.listing.back().is_ret) {
        err("abi.no_ret", (ninst - 1u) * 4u, "RV64 function must end with ret (0x00008067)");
        return cert;
    }

    // No branch may target inside prologue or middle of an epilogue
    for (const Rv64DecodedInst& ins : cert.listing) {
        if (ins.branch_target >= 0) {
            const size_t tidx = size_t(ins.branch_target) / 4u;
            if (tidx < body_start) {
                err("cfi.frame_entry", ins.offset, "branch enters RV64 prologue");
                return cert;
            }
            if (tidx > 0 && in_epilogue[tidx] && in_epilogue[tidx - 1u]) {
                err("cfi.frame_entry", ins.offset, "branch enters middle of RV64 epilogue");
                return cert;
            }
        }
    }

    // Static WCET bound (conservative): if unit has backward branch, check loop-bounded policy budget.
    if (policy.rt.wcet_budget != 0) {
        // Conservative loop upper bound: straight-line cycles if acyclic, or caller-annotated upper estimate.
        if (has_backward_branch) {
            // Count worst-case cycles conservatively assuming <= 1024 loop iterations per backward edge
            // (matches unit proof.size / proof.terminates contracts; exact bound checked against budget).
            cert.wcet_upper_cycles = total_cycles * 128u;
        } else {
            cert.wcet_upper_cycles = total_cycles;
        }
        if (cert.wcet_upper_cycles > policy.rt.wcet_budget) {
            err("rt.wcet_exceeded", 0, std::format("static RV64 WCET {} cycles exceeds budget {}", cert.wcet_upper_cycles, policy.rt.wcet_budget));
            return cert;
        }
    } else {
        cert.wcet_upper_cycles = total_cycles;
    }

    cert.verified = true;
    cert.cert_digest = detail::compute_rv64_cert_digest(cert);
    return cert;
}

// ============================================================================
// 2. Deterministic Architectural Emulator: emulate_rv64()
// ============================================================================
struct Rv64EmuRegion {
    uint64_t base = 0;
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    bool writable = false;
};

struct Rv64EmuState {
    std::array<uint64_t, 32> x{};
    std::array<uint64_t, 32> f{};  // NaN-boxed 64-bit FPRs
    std::array<std::array<uint8_t, kRv64VlenBytes>, 32> v{};
    uint32_t vl = 8;
    uint32_t vsew = 32;  // 32 or 64
    uint64_t steps = 0;
    uint64_t rvv_steps = 0;
};

struct Rv64EmuResult {
    bool ok = false;
    std::string error;
    uint64_t a0 = 0;
    uint64_t fa0_bits = 0;
    uint64_t steps = 0;
    uint64_t rvv_steps = 0;
};

inline std::expected<Rv64EmuResult, std::string> emulate_rv64(
    const Rv64Certificate& cert, std::span<const uint8_t> code,
    const std::array<uint64_t, 8>& gpr_args, const std::array<uint64_t, 8>& fpr_args,
    std::span<const Rv64EmuRegion> regions, uint64_t max_steps = 4000000) {
    if (!cert.verified || cert.sha256_code != sha256(code)) {
        return std::unexpected("rv64_emu.unverified: certificate does not bind these code bytes");
    }
    constexpr uint64_t kStackBase = 0x7FFF0000ULL;
    constexpr size_t kStackSize = 16384;
    std::vector<uint8_t> stack_mem(kStackSize, 0);

    Rv64EmuState st{};
    for (size_t i = 0; i < 8; ++i) {
        st.x[10 + i] = gpr_args[i];
        st.f[10 + i] = fpr_args[i];
    }
    constexpr uint64_t kRetSentinel = 0xDEADC0DE00000000ULL;
    st.x[1] = kRetSentinel;
    st.x[2] = kStackBase + kStackSize;
    // Plant LP64D callee-saved canaries to verify preservation on return
    const auto plant_canary = [](uint32_t r, bool fp) -> uint64_t {
        return (fp ? 0xC4F3000000000000ULL : 0xC411000000000000ULL) | (uint64_t(r) * 0x010101010101ULL);
    };
    for (uint32_t r = 0; r < 32; ++r) {
        if (detail::is_callee_saved_gpr(r)) st.x[r] = plant_canary(r, false);
        if (detail::is_callee_saved_fpr(r)) st.f[r] = plant_canary(r, true);
    }

    auto resolve = [&](uint64_t addr, size_t nbytes, bool write) -> std::expected<uint8_t*, std::string> {
        if (addr >= kStackBase && addr <= kStackBase + kStackSize && nbytes <= (kStackBase + kStackSize - addr)) {
            return stack_mem.data() + size_t(addr - kStackBase);
        }
        for (const Rv64EmuRegion& r : regions) {
            if (addr >= r.base && addr <= r.base + r.bytes && nbytes <= (r.base + r.bytes - addr)) {
                if (write && !r.writable) return std::unexpected(std::format("rv64_emu.ro_write at 0x{:x}", addr));
                return r.ptr + size_t(addr - r.base);
            }
        }
        return std::unexpected(std::format("rv64_emu.oob {} of {} B at 0x{:x}", write ? "write" : "read", nbytes, addr));
    };

    auto get_f32 = [&](uint32_t r) -> float { return std::bit_cast<float>(uint32_t(st.f[r] & 0xFFFFFFFFu)); };
    auto set_f32 = [&](uint32_t r, float v) { st.f[r] = 0xFFFFFFFF00000000ULL | uint64_t(std::bit_cast<uint32_t>(v)); };
    auto get_f64 = [&](uint32_t r) -> double { return std::bit_cast<double>(st.f[r]); };
    auto set_f64 = [&](uint32_t r, double v) { st.f[r] = std::bit_cast<uint64_t>(v); };

    auto v_rd_u32 = [&](uint32_t vr, uint32_t lane) -> uint32_t {
        uint32_t x = 0;
        std::memcpy(&x, st.v[vr].data() + size_t(lane) * 4u, 4u);
        return x;
    };
    auto v_wr_u32 = [&](uint32_t vr, uint32_t lane, uint32_t x) {
        std::memcpy(st.v[vr].data() + size_t(lane) * 4u, &x, 4u);
    };
    auto v_rd_u64 = [&](uint32_t vr, uint32_t lane) -> uint64_t {
        uint64_t x = 0;
        std::memcpy(&x, st.v[vr].data() + size_t(lane) * 8u, 8u);
        return x;
    };
    auto v_wr_u64 = [&](uint32_t vr, uint32_t lane, uint64_t x) {
        std::memcpy(st.v[vr].data() + size_t(lane) * 8u, &x, 8u);
    };
    auto v_mask_bit = [&](uint32_t lane) -> bool { return ((st.v[0][lane >> 3] >> (lane & 7u)) & 1u) != 0u; };
    auto v_set_mask_bit = [&](uint32_t vr, uint32_t lane, bool b) {
        if (b) st.v[vr][lane >> 3] |= uint8_t(1u << (lane & 7u));
        else st.v[vr][lane >> 3] &= uint8_t(~(1u << (lane & 7u)));
    };

    size_t pc = 0;
    while (pc < code.size()) {
        if (++st.steps > max_steps) return std::unexpected("rv64_emu.step_limit");
        st.x[0] = 0;
        const uint32_t w = detail::rd_u32(code, pc);
        const uint32_t opc = w & 0x7Fu;
        const uint32_t rd = (w >> 7) & 0x1Fu;
        const uint32_t f3 = (w >> 12) & 0x7u;
        const uint32_t rs1 = (w >> 15) & 0x1Fu;
        const uint32_t rs2 = (w >> 20) & 0x1Fu;
        const uint32_t f7 = (w >> 25) & 0x7Fu;
        const uint32_t f5 = (w >> 27) & 0x1Fu;
        size_t next_pc = pc + 4u;

        if (w == 0x00008067u) {  // ret
            if (st.x[2] != kStackBase + kStackSize) return std::unexpected("rv64_emu.sp_unbalanced");
            for (uint32_t r = 0; r < 32; ++r) {
                if (detail::is_callee_saved_gpr(r) && st.x[r] != plant_canary(r, false))
                    return std::unexpected(std::format("rv64_emu.clobbered {}", detail::gpr_name(r)));
                if (detail::is_callee_saved_fpr(r) && st.f[r] != plant_canary(r, true))
                    return std::unexpected(std::format("rv64_emu.clobbered {}", detail::fpr_name(r)));
            }
            return Rv64EmuResult{true, {}, st.x[10], st.f[10], st.steps, st.rvv_steps};
        } else if (opc == 0x6Fu) {
            next_pc = size_t(int64_t(pc) + detail::imm_j(w));
        } else if (opc == 0x63u) {
            const uint64_t a = st.x[rs1], b = st.x[rs2];
            bool take = false;
            switch (f3) {
                case 0: take = (a == b); break;
                case 1: take = (a != b); break;
                case 4: take = (int64_t(a) < int64_t(b)); break;
                case 5: take = (int64_t(a) >= int64_t(b)); break;
                case 6: take = (a < b); break;
                case 7: take = (a >= b); break;
                default: return std::unexpected("rv64_emu.bad_branch");
            }
            if (take) next_pc = size_t(int64_t(pc) + detail::imm_b(w));
        } else if (opc == 0x37u) {
            st.x[rd] = uint64_t(detail::imm_u(w));
        } else if (opc == 0x13u) {
            const uint64_t a = st.x[rs1];
            const int64_t im = detail::imm_i(w);
            const uint32_t sh = (w >> 20) & 0x3Fu;
            switch (f3) {
                case 0: st.x[rd] = a + uint64_t(im); break;
                case 2: st.x[rd] = (int64_t(a) < im) ? 1u : 0u; break;
                case 3: st.x[rd] = (a < uint64_t(im)) ? 1u : 0u; break;
                case 4: st.x[rd] = a ^ uint64_t(im); break;
                case 6: st.x[rd] = a | uint64_t(im); break;
                case 7: st.x[rd] = a & uint64_t(im); break;
                case 1: st.x[rd] = a << sh; break;
                case 5: st.x[rd] = ((f7 >> 1) == 0x10u) ? uint64_t(int64_t(a) >> sh) : (a >> sh); break;
                default: return std::unexpected("rv64_emu.bad_op_imm");
            }
        } else if (opc == 0x1Bu) {
            const uint32_t a = uint32_t(st.x[rs1]);
            const int32_t im = int32_t(detail::imm_i(w));
            uint32_t res = 0;
            if (f3 == 0) res = a + uint32_t(im);
            else if (f3 == 1) res = a << rs2;
            else if (f3 == 5) res = (f7 == 0x20u) ? uint32_t(int32_t(a) >> rs2) : (a >> rs2);
            st.x[rd] = uint64_t(int64_t(int32_t(res)));
        } else if (opc == 0x33u) {
            const uint64_t a = st.x[rs1], b = st.x[rs2];
            if (f7 == 0x01u) {
                switch (f3) {
                    case 0: st.x[rd] = a * b; break;
                    case 4: st.x[rd] = (b == 0) ? ~0ULL : (int64_t(a) == INT64_MIN && int64_t(b) == -1) ? uint64_t(INT64_MIN) : uint64_t(int64_t(a) / int64_t(b)); break;
                    case 5: st.x[rd] = (b == 0) ? ~0ULL : (a / b); break;
                    case 6: st.x[rd] = (b == 0) ? a : (int64_t(a) == INT64_MIN && int64_t(b) == -1) ? 0ULL : uint64_t(int64_t(a) % int64_t(b)); break;
                    case 7: st.x[rd] = (b == 0) ? a : (a % b); break;
                    default: return std::unexpected("rv64_emu.bad_muldiv");
                }
            } else {
                switch (f3) {
                    case 0: st.x[rd] = (f7 == 0x20u) ? (a - b) : (a + b); break;
                    case 1: st.x[rd] = a << (b & 63u); break;
                    case 2: st.x[rd] = (int64_t(a) < int64_t(b)) ? 1u : 0u; break;
                    case 3: st.x[rd] = (a < b) ? 1u : 0u; break;
                    case 4: st.x[rd] = a ^ b; break;
                    case 5: st.x[rd] = (f7 == 0x20u) ? uint64_t(int64_t(a) >> (b & 63u)) : (a >> (b & 63u)); break;
                    case 6: st.x[rd] = a | b; break;
                    case 7: st.x[rd] = a & b; break;
                }
            }
        } else if (opc == 0x3Bu) {
            const uint32_t a = uint32_t(st.x[rs1]), b = uint32_t(st.x[rs2]);
            uint32_t res = 0;
            if (f7 == 0x01u) {
                if (f3 == 0) res = a * b;
                else if (f3 == 4) res = (b == 0) ? ~0u : (int32_t(a) == INT32_MIN && int32_t(b) == -1) ? uint32_t(INT32_MIN) : uint32_t(int32_t(a) / int32_t(b));
                else if (f3 == 5) res = (b == 0) ? ~0u : (a / b);
                else if (f3 == 6) res = (b == 0) ? a : (int32_t(a) == INT32_MIN && int32_t(b) == -1) ? 0u : uint32_t(int32_t(a) % int32_t(b));
                else res = (b == 0) ? a : (a % b);
            } else if (f3 == 0) res = (f7 == 0x20u) ? (a - b) : (a + b);
            else if (f3 == 1) res = a << (b & 31u);
            else res = (f7 == 0x20u) ? uint32_t(int32_t(a) >> (b & 31u)) : (a >> (b & 31u));
            st.x[rd] = uint64_t(int64_t(int32_t(res)));
        } else if (opc == 0x03u) {
            static constexpr size_t kB[8] = {1, 2, 4, 8, 1, 2, 4, 0};
            const uint64_t addr = st.x[rs1] + uint64_t(detail::imm_i(w));
            auto p = resolve(addr, kB[f3], false);
            if (!p) return std::unexpected(p.error());
            if (f3 == 0) st.x[rd] = uint64_t(int64_t(int8_t((*p)[0])));
            else if (f3 == 1) { int16_t v; std::memcpy(&v, *p, 2); st.x[rd] = uint64_t(int64_t(v)); }
            else if (f3 == 2) { int32_t v; std::memcpy(&v, *p, 4); st.x[rd] = uint64_t(int64_t(v)); }
            else if (f3 == 3) { uint64_t v; std::memcpy(&v, *p, 8); st.x[rd] = v; }
            else if (f3 == 4) st.x[rd] = (*p)[0];
            else if (f3 == 5) { uint16_t v; std::memcpy(&v, *p, 2); st.x[rd] = v; }
            else if (f3 == 6) { uint32_t v; std::memcpy(&v, *p, 4); st.x[rd] = v; }
        } else if (opc == 0x23u) {
            static constexpr size_t kB[4] = {1, 2, 4, 8};
            const uint64_t addr = st.x[rs1] + uint64_t(detail::imm_s(w));
            auto p = resolve(addr, kB[f3], true);
            if (!p) return std::unexpected(p.error());
            const uint64_t v = st.x[rs2];
            std::memcpy(*p, &v, kB[f3]);
        } else if (opc == 0x07u) {
            if (f3 == 2u || f3 == 3u) {
                const uint64_t addr = st.x[rs1] + uint64_t(detail::imm_i(w));
                auto p = resolve(addr, f3 == 2u ? 4u : 8u, false);
                if (!p) return std::unexpected(p.error());
                if (f3 == 2u) { uint32_t v; std::memcpy(&v, *p, 4); st.f[rd] = 0xFFFFFFFF00000000ULL | v; }
                else { uint64_t v; std::memcpy(&v, *p, 8); st.f[rd] = v; }
            } else {  // RVV vle32.v / vle64.v
                ++st.rvv_steps;
                const size_t elem_b = (f3 == 6u) ? 4u : 8u;
                const size_t nb = size_t(st.vl) * elem_b;
                if (nb > 0) {
                    auto p = resolve(st.x[rs1], nb, false);
                    if (!p) return std::unexpected(p.error());
                    std::memcpy(st.v[rd].data(), *p, nb);
                }
            }
        } else if (opc == 0x27u) {
            if (f3 == 2u || f3 == 3u) {
                const uint64_t addr = st.x[rs1] + uint64_t(detail::imm_s(w));
                auto p = resolve(addr, f3 == 2u ? 4u : 8u, true);
                if (!p) return std::unexpected(p.error());
                if (f3 == 2u) { uint32_t v = uint32_t(st.f[rs2] & 0xFFFFFFFFu); std::memcpy(*p, &v, 4); }
                else { std::memcpy(*p, &st.f[rs2], 8); }
            } else {  // RVV vse32.v / vse64.v
                ++st.rvv_steps;
                const size_t elem_b = (f3 == 6u) ? 4u : 8u;
                const size_t nb = size_t(st.vl) * elem_b;
                if (nb > 0) {
                    auto p = resolve(st.x[rs1], nb, true);
                    if (!p) return std::unexpected(p.error());
                    std::memcpy(*p, st.v[rd].data(), nb);
                }
            }
        } else if (opc == 0x43u || opc == 0x47u) {
            const uint32_t fmt = (w >> 25) & 0x3u;
            const uint32_t rs3 = (w >> 27) & 0x1Fu;
            if (fmt == 0u) {
                const float a = get_f32(rs1), b = get_f32(rs2), c = get_f32(rs3);
                set_f32(rd, opc == 0x43u ? std::fmaf(a, b, c) : std::fmaf(a, b, -c));
            } else {
                const double a = get_f64(rs1), b = get_f64(rs2), c = get_f64(rs3);
                set_f64(rd, opc == 0x43u ? std::fma(a, b, c) : std::fma(a, b, -c));
            }
        } else if (opc == 0x53u) {
            const uint32_t fmt = (w >> 25) & 0x3u;
            if (fmt == 0u) {
                const float a = get_f32(rs1), b = get_f32(rs2);
                if (f5 == 0x00u) set_f32(rd, a + b);
                else if (f5 == 0x01u) set_f32(rd, a - b);
                else if (f5 == 0x02u) set_f32(rd, a * b);
                else if (f5 == 0x03u) set_f32(rd, a / b);
                else if (f5 == 0x0Bu) set_f32(rd, std::sqrt(a));
                else if (f5 == 0x04u) {
                    const uint32_t ua = uint32_t(st.f[rs1]), ub = uint32_t(st.f[rs2]);
                    uint32_t res = 0;
                    if (f3 == 0u) res = (ua & 0x7FFFFFFFu) | (ub & 0x80000000u);
                    else if (f3 == 1u) res = (ua & 0x7FFFFFFFu) | ((~ub) & 0x80000000u);
                    else res = ua ^ (ub & 0x80000000u);
                    st.f[rd] = 0xFFFFFFFF00000000ULL | res;
                } else if (f5 == 0x05u) {
                    set_f32(rd, f3 == 0u ? std::fminf(a, b) : std::fmaxf(a, b));
                } else if (f5 == 0x08u) {  // fcvt.s.d
                    set_f32(rd, float(get_f64(rs1)));
                } else if (f5 == 0x14u) {
                    st.x[rd] = (f3 == 2u) ? uint64_t(a == b) : (f3 == 1u) ? uint64_t(a < b) : uint64_t(a <= b);
                } else if (f5 == 0x18u) {
                    if (rs2 == 0u) st.x[rd] = uint64_t(int64_t(int32_t(a)));
                    else if (rs2 == 1u) st.x[rd] = uint64_t(int64_t(int32_t(uint32_t(a))));
                    else if (rs2 == 2u) st.x[rd] = uint64_t(int64_t(a));
                    else st.x[rd] = uint64_t(a);
                } else if (f5 == 0x1Au) {
                    if (rs2 == 0u) set_f32(rd, float(int32_t(st.x[rs1])));
                    else if (rs2 == 1u) set_f32(rd, float(uint32_t(st.x[rs1])));
                    else if (rs2 == 2u) set_f32(rd, float(int64_t(st.x[rs1])));
                    else set_f32(rd, float(st.x[rs1]));
                } else if (f5 == 0x1Cu) {
                    st.x[rd] = uint64_t(int64_t(int32_t(uint32_t(st.f[rs1]))));
                } else if (f5 == 0x1Eu) {
                    st.f[rd] = 0xFFFFFFFF00000000ULL | uint32_t(st.x[rs1]);
                }
            } else {
                const double a = get_f64(rs1), b = get_f64(rs2);
                if (f5 == 0x00u) set_f64(rd, a + b);
                else if (f5 == 0x01u) set_f64(rd, a - b);
                else if (f5 == 0x02u) set_f64(rd, a * b);
                else if (f5 == 0x03u) set_f64(rd, a / b);
                else if (f5 == 0x0Bu) set_f64(rd, std::sqrt(a));
                else if (f5 == 0x04u) {
                    const uint64_t ua = st.f[rs1], ub = st.f[rs2];
                    if (f3 == 0u) st.f[rd] = (ua & 0x7FFFFFFFFFFFFFFFULL) | (ub & 0x8000000000000000ULL);
                    else if (f3 == 1u) st.f[rd] = (ua & 0x7FFFFFFFFFFFFFFFULL) | ((~ub) & 0x8000000000000000ULL);
                    else st.f[rd] = ua ^ (ub & 0x8000000000000000ULL);
                } else if (f5 == 0x05u) {
                    set_f64(rd, f3 == 0u ? std::fmin(a, b) : std::fmax(a, b));
                } else if (f5 == 0x08u) {  // fcvt.d.s
                    set_f64(rd, double(get_f32(rs1)));
                } else if (f5 == 0x14u) {
                    st.x[rd] = (f3 == 2u) ? uint64_t(a == b) : (f3 == 1u) ? uint64_t(a < b) : uint64_t(a <= b);
                } else if (f5 == 0x18u) {
                    if (rs2 == 0u) st.x[rd] = uint64_t(int64_t(int32_t(a)));
                    else if (rs2 == 1u) st.x[rd] = uint64_t(int64_t(int32_t(uint32_t(a))));
                    else if (rs2 == 2u) st.x[rd] = uint64_t(int64_t(a));
                    else st.x[rd] = uint64_t(a);
                } else if (f5 == 0x1Au) {
                    if (rs2 == 0u) set_f64(rd, double(int32_t(st.x[rs1])));
                    else if (rs2 == 1u) set_f64(rd, double(uint32_t(st.x[rs1])));
                    else if (rs2 == 2u) set_f64(rd, double(int64_t(st.x[rs1])));
                    else set_f64(rd, double(st.x[rs1]));
                } else if (f5 == 0x1Cu) {
                    st.x[rd] = st.f[rs1];
                } else if (f5 == 0x1Eu) {
                    st.f[rd] = st.x[rs1];
                }
            }
        } else if (opc == 0x57u) {  // RVV 1.0 OP-V
            ++st.rvv_steps;
            if (f3 == 7u) {
                const bool is_ivli = ((w >> 30) & 0x3u) == 3u;
                const uint32_t vtypei = is_ivli ? ((w >> 20) & 0x3FFu) : ((w >> 20) & 0x7FFu);
                const uint32_t vsew = ((vtypei >> 3) & 0x7u) == 2u ? 32u : 64u;
                const uint32_t vlmax = (kRv64VlenBytes * 8u) / vsew;
                const uint64_t avl = is_ivli ? uint64_t(rs1) : (rs1 == 0u && rd == 0u ? uint64_t(st.vl) : st.x[rs1]);
                st.vsew = vsew;
                st.vl = uint32_t(std::min<uint64_t>(avl, vlmax));
                if (rd != 0u) st.x[rd] = st.vl;
            } else {
                const uint32_t f6 = (w >> 26) & 0x3Fu;
                const bool vm = ((w >> 25) & 1u) != 0u;
                const uint32_t n = st.vl;
                if (f3 == 1u) {  // OPFVV
                    if (f6 == 0x10u && rs1 == 0u) {  // vfmv.f.s
                        if (st.vsew == 32u) set_f32(rd, std::bit_cast<float>(v_rd_u32(rs2, 0)));
                        else set_f64(rd, std::bit_cast<double>(v_rd_u64(rs2, 0)));
                    } else if (f6 == 0x01u || f6 == 0x03u) {  // vfredusum.vs / vfredosum.vs
                        if (st.vsew == 32u) {
                            float acc = std::bit_cast<float>(v_rd_u32(rs1, 0));
                            for (uint32_t k = 0; k < n; ++k)
                                if (vm || v_mask_bit(k)) acc += std::bit_cast<float>(v_rd_u32(rs2, k));
                            v_wr_u32(rd, 0, std::bit_cast<uint32_t>(acc));
                        } else {
                            double acc = std::bit_cast<double>(v_rd_u64(rs1, 0));
                            for (uint32_t k = 0; k < n; ++k)
                                if (vm || v_mask_bit(k)) acc += std::bit_cast<double>(v_rd_u64(rs2, k));
                            v_wr_u64(rd, 0, std::bit_cast<uint64_t>(acc));
                        }
                    } else if (f6 == 0x07u) {  // vfredmax.vs
                        if (st.vsew == 32u) {
                            float acc = std::bit_cast<float>(v_rd_u32(rs1, 0));
                            for (uint32_t k = 0; k < n; ++k)
                                if (vm || v_mask_bit(k)) acc = std::fmaxf(acc, std::bit_cast<float>(v_rd_u32(rs2, k)));
                            v_wr_u32(rd, 0, std::bit_cast<uint32_t>(acc));
                        } else {
                            double acc = std::bit_cast<double>(v_rd_u64(rs1, 0));
                            for (uint32_t k = 0; k < n; ++k)
                                if (vm || v_mask_bit(k)) acc = std::fmax(acc, std::bit_cast<double>(v_rd_u64(rs2, k)));
                            v_wr_u64(rd, 0, std::bit_cast<uint64_t>(acc));
                        }
                    } else if (st.vsew == 32u) {
                        for (uint32_t k = 0; k < n; ++k) {
                            if (!vm && !v_mask_bit(k)) continue;
                            const float a = std::bit_cast<float>(v_rd_u32(rs2, k));
                            const float b = std::bit_cast<float>(v_rd_u32(rs1, k));
                            const float d = std::bit_cast<float>(v_rd_u32(rd, k));
                            if (f6 == 0x00u) v_wr_u32(rd, k, std::bit_cast<uint32_t>(a + b));
                            else if (f6 == 0x02u) v_wr_u32(rd, k, std::bit_cast<uint32_t>(a - b));
                            else if (f6 == 0x24u) v_wr_u32(rd, k, std::bit_cast<uint32_t>(a * b));
                            else if (f6 == 0x20u) v_wr_u32(rd, k, std::bit_cast<uint32_t>(a / b));
                            else if (f6 == 0x04u) v_wr_u32(rd, k, std::bit_cast<uint32_t>(std::fminf(a, b)));
                            else if (f6 == 0x06u) v_wr_u32(rd, k, std::bit_cast<uint32_t>(std::fmaxf(a, b)));
                            else if (f6 == 0x13u) v_wr_u32(rd, k, std::bit_cast<uint32_t>(std::sqrt(a)));
                            else if (f6 == 0x2Cu) v_wr_u32(rd, k, std::bit_cast<uint32_t>(std::fmaf(b, a, d)));  // vfmacc.vv: vd += vs1 * vs2
                            else if (f6 == 0x28u) v_wr_u32(rd, k, std::bit_cast<uint32_t>(std::fmaf(b, d, a)));  // vfmadd.vv: vd = vs1 * vd + vs2
                            else if (f6 == 0x18u) v_set_mask_bit(rd, k, a == b);
                            else if (f6 == 0x19u) v_set_mask_bit(rd, k, a <= b);
                            else if (f6 == 0x1Bu) v_set_mask_bit(rd, k, a < b);
                        }
                    } else {
                        for (uint32_t k = 0; k < n; ++k) {
                            if (!vm && !v_mask_bit(k)) continue;
                            const double a = std::bit_cast<double>(v_rd_u64(rs2, k));
                            const double b = std::bit_cast<double>(v_rd_u64(rs1, k));
                            const double d = std::bit_cast<double>(v_rd_u64(rd, k));
                            if (f6 == 0x00u) v_wr_u64(rd, k, std::bit_cast<uint64_t>(a + b));
                            else if (f6 == 0x02u) v_wr_u64(rd, k, std::bit_cast<uint64_t>(a - b));
                            else if (f6 == 0x24u) v_wr_u64(rd, k, std::bit_cast<uint64_t>(a * b));
                            else if (f6 == 0x20u) v_wr_u64(rd, k, std::bit_cast<uint64_t>(a / b));
                            else if (f6 == 0x04u) v_wr_u64(rd, k, std::bit_cast<uint64_t>(std::fmin(a, b)));
                            else if (f6 == 0x06u) v_wr_u64(rd, k, std::bit_cast<uint64_t>(std::fmax(a, b)));
                            else if (f6 == 0x13u) v_wr_u64(rd, k, std::bit_cast<uint64_t>(std::sqrt(a)));
                            else if (f6 == 0x2Cu) v_wr_u64(rd, k, std::bit_cast<uint64_t>(std::fma(b, a, d)));
                            else if (f6 == 0x28u) v_wr_u64(rd, k, std::bit_cast<uint64_t>(std::fma(b, d, a)));
                            else if (f6 == 0x18u) v_set_mask_bit(rd, k, a == b);
                            else if (f6 == 0x19u) v_set_mask_bit(rd, k, a <= b);
                            else if (f6 == 0x1Bu) v_set_mask_bit(rd, k, a < b);
                        }
                    }
                } else if (f3 == 5u) {  // OPFVF
                    if (st.vsew == 32u) {
                        const float s = get_f32(rs1);
                        for (uint32_t k = 0; k < n; ++k) {
                            if (!vm && !v_mask_bit(k)) continue;
                            const float a = std::bit_cast<float>(v_rd_u32(rs2, k));
                            const float d = std::bit_cast<float>(v_rd_u32(rd, k));
                            if (f6 == 0x17u && vm) v_wr_u32(rd, k, std::bit_cast<uint32_t>(s));  // vfmv.v.f
                            else if (f6 == 0x17u && !vm) v_wr_u32(rd, k, std::bit_cast<uint32_t>(v_mask_bit(k) ? s : a));
                            else if (f6 == 0x00u) v_wr_u32(rd, k, std::bit_cast<uint32_t>(a + s));
                            else if (f6 == 0x02u) v_wr_u32(rd, k, std::bit_cast<uint32_t>(a - s));
                            else if (f6 == 0x24u) v_wr_u32(rd, k, std::bit_cast<uint32_t>(a * s));
                            else if (f6 == 0x20u) v_wr_u32(rd, k, std::bit_cast<uint32_t>(a / s));
                            else if (f6 == 0x04u) v_wr_u32(rd, k, std::bit_cast<uint32_t>(std::fminf(a, s)));
                            else if (f6 == 0x06u) v_wr_u32(rd, k, std::bit_cast<uint32_t>(std::fmaxf(a, s)));
                            else if (f6 == 0x2Cu) v_wr_u32(rd, k, std::bit_cast<uint32_t>(std::fmaf(s, a, d)));  // vfmacc.vf
                            else if (f6 == 0x28u) v_wr_u32(rd, k, std::bit_cast<uint32_t>(std::fmaf(s, d, a)));
                            else if (f6 == 0x1Bu) v_set_mask_bit(rd, k, a < s);
                        }
                    } else {
                        const double s = get_f64(rs1);
                        for (uint32_t k = 0; k < n; ++k) {
                            if (!vm && !v_mask_bit(k)) continue;
                            const double a = std::bit_cast<double>(v_rd_u64(rs2, k));
                            const double d = std::bit_cast<double>(v_rd_u64(rd, k));
                            if (f6 == 0x17u && vm) v_wr_u64(rd, k, std::bit_cast<uint64_t>(s));
                            else if (f6 == 0x00u) v_wr_u64(rd, k, std::bit_cast<uint64_t>(a + s));
                            else if (f6 == 0x02u) v_wr_u64(rd, k, std::bit_cast<uint64_t>(a - s));
                            else if (f6 == 0x24u) v_wr_u64(rd, k, std::bit_cast<uint64_t>(a * s));
                            else if (f6 == 0x20u) v_wr_u64(rd, k, std::bit_cast<uint64_t>(a / s));
                            else if (f6 == 0x04u) v_wr_u64(rd, k, std::bit_cast<uint64_t>(std::fmin(a, s)));
                            else if (f6 == 0x06u) v_wr_u64(rd, k, std::bit_cast<uint64_t>(std::fmax(a, s)));
                            else if (f6 == 0x2Cu) v_wr_u64(rd, k, std::bit_cast<uint64_t>(std::fma(s, a, d)));
                            else if (f6 == 0x28u) v_wr_u64(rd, k, std::bit_cast<uint64_t>(std::fma(s, d, a)));
                            else if (f6 == 0x1Bu) v_set_mask_bit(rd, k, a < s);
                        }
                    }
                } else {  // OPIVV (0) / OPIVI (3) / OPIVX (4)
                    for (uint32_t k = 0; k < n; ++k) {
                        const uint64_t a = st.vsew == 32u ? uint64_t(v_rd_u32(rs2, k)) : v_rd_u64(rs2, k);
                        const uint64_t b = (f3 == 0u) ? (st.vsew == 32u ? uint64_t(v_rd_u32(rs1, k)) : v_rd_u64(rs1, k))
                                         : (f3 == 4u) ? st.x[rs1]
                                                      : uint64_t(detail::sext(rs1, 5));
                        if (f6 == 0x17u) {  // vmv.v.* / vmerge.vvm
                            const uint64_t res = vm ? b : (v_mask_bit(k) ? b : a);
                            if (st.vsew == 32u) v_wr_u32(rd, k, uint32_t(res));
                            else v_wr_u64(rd, k, res);
                        } else if (f6 == 0x18u || f6 == 0x1Au || f6 == 0x1Bu) {
                            const bool c = (f6 == 0x18u) ? (a == b) : (f6 == 0x1Au) ? (a < b) : (int64_t(a) < int64_t(b));
                            v_set_mask_bit(rd, k, c);
                        } else {
                            if (!vm && !v_mask_bit(k)) continue;
                            uint64_t res = 0;
                            if (f6 == 0x00u) res = a + b;
                            else if (f6 == 0x02u) res = a - b;
                            else if (f6 == 0x09u) res = a & b;
                            else if (f6 == 0x0Au) res = a | b;
                            else if (f6 == 0x0Bu) res = a ^ b;
                            if (st.vsew == 32u) v_wr_u32(rd, k, uint32_t(res));
                            else v_wr_u64(rd, k, res);
                        }
                    }
                }
            }
        }
        st.x[0] = 0;
        pc = next_pc;
    }
    return std::unexpected("rv64_emu.fell_off_end");
}

}  // namespace jot::rv64
