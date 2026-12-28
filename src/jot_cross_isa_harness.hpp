// jot_cross_isa_harness.hpp -- v0.2.5: Zero-Linker Cross-ISA Live QEMU Harness Emitters (EM_AARCH64 & EM_RISCV)
//
// Builds standalone zero-libc static ELF64 executables (ET_EXEC, W^X, 64 KiB page-safe) that wrap byte-identical
// verified ARM64 NEON (JOT-ARM64-CERT/2) or RISC-V 64 RVV 1.0 (JOT-RV64-CERT/1) machine code, invoke it with exact
// AAPCS64 / LP64D GPR+FPR arguments and 64-byte-aligned buffers, verify a callee-saved register canary, dump the raw
// return registers + post-call buffer memory to stdout via raw Linux syscall write(1, ...), and exit via exit_group.
#pragma once

#include "jot_arm64_tcb.hpp"
#include "jot_rv64_emit.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <expected>
#include <span>
#include <string>
#include <vector>

namespace jot::cross_isa {

struct HarnessBuf {
    int gpr_slot = -1;                 // 0..7: which GPR receives this buffer's virtual address
    std::vector<uint8_t> init_bytes;   // initial contents (empty if zero-filled)
    size_t byte_len = 0;               // byte length provisioned in .data (64B aligned)
};

struct HarnessSpec {
    std::array<uint64_t, 8> gargs{};   // x0..x7 / a0..a7 (pointer slots overwritten with buffer VAs)
    std::array<uint64_t, 8> fargs{};   // d0..d7 / fa0..fa7 (raw IEEE-754 bits; NaN-box f32 for RV64D)
    std::vector<HarnessBuf> bufs;
};

struct HarnessImage {
    std::vector<uint8_t> elf_bytes;
    size_t data_size = 0;              // expected raw stdout byte length
    std::vector<size_t> buf_offsets;   // byte offset of each HarnessBuf inside stdout
};

struct HarnessResult {
    uint64_t out_gpr = 0;
    uint64_t out_fpr = 0;
    std::vector<std::vector<uint8_t>> out_bufs;
};

inline constexpr uint64_t kCanary = 0xCAFEBABE12345678ULL;
inline constexpr uint64_t kTextBase = 0x00400000ULL;
inline constexpr uint64_t kStartOff = 0x0100ULL;
inline constexpr uint64_t kPayloadOff = 0x0400ULL;

namespace detail {

inline size_t align_up(size_t v, size_t a) noexcept { return (v + a - 1u) & ~(a - 1u); }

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

inline void write_ehdr(std::vector<uint8_t>& b, uint16_t e_machine, uint32_t e_flags, uint64_t e_entry) {
    b.insert(b.end(), {0x7Fu, 'E', 'L', 'F', 2u, 1u, 1u, 0u, 0, 0, 0, 0, 0, 0, 0, 0});
    push16(b, 2u /* ET_EXEC */);
    push16(b, e_machine);
    push32(b, 1u);
    push64(b, e_entry);
    push64(b, 64u);   // e_phoff
    push64(b, 0u);    // e_shoff
    push32(b, e_flags);
    push16(b, 64u);
    push16(b, 56u);
    push16(b, 2u);    // 2 PT_LOAD segments (RX, RW)
    push16(b, 0u);
    push16(b, 0u);
    push16(b, 0u);
}

inline void write_phdr(std::vector<uint8_t>& b, uint32_t flags, uint64_t off, uint64_t va, uint64_t sz, uint64_t align) {
    push32(b, 1u /* PT_LOAD */);
    push32(b, flags);
    push64(b, off);
    push64(b, va);
    push64(b, va);
    push64(b, sz);
    push64(b, sz);
    push64(b, align);
}

inline void build_data_block(const HarnessSpec& spec, uint64_t data_va, std::vector<uint8_t>& data,
                             std::vector<size_t>& buf_offsets) {
    data.clear();
    buf_offsets.clear();
    // Header: [0x00]=out_gpr, [0x08]=out_fpr, [0x10..0x4F]=in_gargs[8], [0x50..0x8F]=in_fargs[8], pad to 0xC0
    data.resize(0xC0, 0);
    std::array<uint64_t, 8> gargs = spec.gargs;
    for (const HarnessBuf& hb : spec.bufs) {
        const size_t off = align_up(data.size(), 64);
        data.resize(off, 0);
        buf_offsets.push_back(off);
        if (hb.gpr_slot >= 0 && hb.gpr_slot < 8) {
            gargs[size_t(hb.gpr_slot)] = data_va + off;
        }
        const size_t sz = std::max(hb.byte_len, hb.init_bytes.size());
        data.resize(off + std::max<size_t>(sz, 64), 0);
        if (!hb.init_bytes.empty()) {
            std::memcpy(data.data() + off, hb.init_bytes.data(), hb.init_bytes.size());
        }
    }
    for (size_t i = 0; i < 8; ++i) {
        std::memcpy(data.data() + 0x10 + i * 8, &gargs[i], 8);
        std::memcpy(data.data() + 0x50 + i * 8, &spec.fargs[i], 8);
    }
}

inline void a64_emit32(std::vector<uint8_t>& b, uint32_t insn) { push32(b, insn); }

inline void a64_mov_imm64(std::vector<uint8_t>& b, uint32_t rd, uint64_t imm) {
    a64_emit32(b, 0xD2800000u | (uint32_t(imm & 0xFFFFu) << 5) | rd);           // movz xd, imm[15:0]
    if ((imm >> 16) & 0xFFFFu)
        a64_emit32(b, 0xF2A00000u | (uint32_t((imm >> 16) & 0xFFFFu) << 5) | rd);  // movk xd, imm[31:16], lsl #16
    if ((imm >> 32) & 0xFFFFu)
        a64_emit32(b, 0xF2C00000u | (uint32_t((imm >> 32) & 0xFFFFu) << 5) | rd);  // movk xd, imm[47:32], lsl #32
    if ((imm >> 48) & 0xFFFFu)
        a64_emit32(b, 0xF2E00000u | (uint32_t((imm >> 48) & 0xFFFFu) << 5) | rd);  // movk xd, imm[63:48], lsl #48
}

}  // namespace detail

// Emit zero-linker W^X EM_AARCH64 (183) static ELF64 harness wrapping a verified JOT-ARM64-CERT/2 payload.
inline std::expected<HarnessImage, std::string> emit_arm64_qemu_harness(
    const Arm64Certificate& cert, std::span<const uint8_t> code, const HarnessSpec& spec) {
    if (!cert.verified) return std::unexpected("cross_isa.arm64: refusing unverified ARM64 code");
    if (code.empty() || (code.size() % 4u) != 0u) return std::unexpected("cross_isa.arm64: invalid code size");

    const size_t text_end = size_t(kPayloadOff) + code.size();
    const size_t data_off = detail::align_up(text_end, 0x1000u);
    const uint64_t data_va = 0x00410000ULL + (data_off & 0xFFFFULL) + (data_off & ~0xFFFFULL);

    HarnessImage out;
    std::vector<uint8_t> data;
    detail::build_data_block(spec, data_va, data, out.buf_offsets);
    out.data_size = data.size();

    std::vector<uint8_t> stub;
    // x19 = data_va, x20 = kCanary (callee-saved)
    detail::a64_mov_imm64(stub, 19u, data_va);
    detail::a64_mov_imm64(stub, 20u, kCanary);
    // Load x0..x7 from [x19 + 0x10 + 8*i] and d0..d7 from [x19 + 0x50 + 8*i]
    for (uint32_t i = 0; i < 8; ++i) {
        detail::a64_emit32(stub, 0xF9400000u | (((0x10u + i * 8u) / 8u) << 10) | (19u << 5) | i);
        detail::a64_emit32(stub, 0xFD400000u | (((0x50u + i * 8u) / 8u) << 10) | (19u << 5) | i);
    }
    // bl payload
    const int64_t bl_delta = int64_t(kPayloadOff) - int64_t(kStartOff + stub.size());
    if (bl_delta <= 0 || (bl_delta % 4) != 0) return std::unexpected("cross_isa.arm64: _start stub overflow");
    detail::a64_emit32(stub, 0x94000000u | (uint32_t(bl_delta >> 2) & 0x03FFFFFFu));
    // Store return x0 -> [x19 + 0], d0 -> [x19 + 8]
    detail::a64_emit32(stub, 0xF9000000u | (0u << 10) | (19u << 5) | 0u);
    detail::a64_emit32(stub, 0xFD000000u | (1u << 10) | (19u << 5) | 0u);
    // Verify callee-saved canary x20 == kCanary; if clobbered -> exit_group(77)
    detail::a64_mov_imm64(stub, 21u, kCanary);
    detail::a64_emit32(stub, 0xEB15029Fu);  // cmp x20, x21
    detail::a64_emit32(stub, 0x54000080u);  // b.eq +16 (skip 3 insts)
    detail::a64_emit32(stub, 0xD2800000u | (77u << 5) | 0u);  // movz x0, #77
    detail::a64_emit32(stub, 0xD2800000u | (94u << 5) | 8u);  // movz x8, #94 (__NR_exit_group)
    detail::a64_emit32(stub, 0xD4000001u);                    // svc #0
    // write(1, x19, data.size())
    detail::a64_emit32(stub, 0xD2800000u | (1u << 5) | 0u);   // movz x0, #1
    detail::a64_emit32(stub, 0xAA1303E1u);                    // mov x1, x19
    detail::a64_mov_imm64(stub, 2u, data.size());             // x2 = data.size()
    detail::a64_emit32(stub, 0xD2800000u | (64u << 5) | 8u);  // movz x8, #64 (__NR_write)
    detail::a64_emit32(stub, 0xD4000001u);                    // svc #0
    // exit_group(0)
    detail::a64_emit32(stub, 0xD2800000u | (0u << 5) | 0u);   // movz x0, #0
    detail::a64_emit32(stub, 0xD2800000u | (94u << 5) | 8u);  // movz x8, #94
    detail::a64_emit32(stub, 0xD4000001u);                    // svc #0
    if (kStartOff + stub.size() > kPayloadOff) return std::unexpected("cross_isa.arm64: stub exceeded kPayloadOff");

    std::vector<uint8_t> img;
    detail::write_ehdr(img, 183u /* EM_AARCH64 */, 0u, kTextBase + kStartOff);
    detail::write_phdr(img, 5u /* PF_R|PF_X */, 0u, kTextBase, text_end, 0x10000u);
    detail::write_phdr(img, 6u /* PF_R|PF_W */, data_off, data_va, data.size(), 0x10000u);
    img.resize(size_t(kStartOff), 0);
    img.insert(img.end(), stub.begin(), stub.end());
    img.resize(size_t(kPayloadOff), 0);
    img.insert(img.end(), code.begin(), code.end());
    img.resize(data_off, 0);
    img.insert(img.end(), data.begin(), data.end());
    out.elf_bytes = std::move(img);
    return out;
}

// Emit zero-linker W^X EM_RISCV (243) static ELF64 harness wrapping a verified JOT-RV64-CERT/1 payload.
inline std::expected<HarnessImage, std::string> emit_rv64_qemu_harness(
    const rv64::Rv64Certificate& cert, std::span<const uint8_t> code, const HarnessSpec& spec) {
    if (!cert.verified) return std::unexpected("cross_isa.rv64: refusing unverified RV64 code");
    if (code.empty() || (code.size() % 4u) != 0u) return std::unexpected("cross_isa.rv64: invalid code size");

    const size_t text_end = size_t(kPayloadOff) + code.size();
    const size_t data_off = detail::align_up(text_end, 0x1000u);
    const uint64_t data_va = 0x00410000ULL + (data_off & 0xFFFFULL) + (data_off & ~0xFFFFULL);

    HarnessImage out;
    std::vector<uint8_t> data;
    detail::build_data_block(spec, data_va, data, out.buf_offsets);
    out.data_size = data.size();

    rv64::Rv64Asm a;
    // s0 (x8) = data_va, s1 (x9) = kCanary (callee-saved)
    a.li64(8, data_va);
    a.li64(9, kCanary);
    // Load a0..a7 (x10..x17) and fa0..fa7 (f10..f17)
    for (uint32_t i = 0; i < 8; ++i) {
        a.ld(10u + i, 8u, int32_t(0x10u + i * 8u));
        a.fld(10u + i, 8u, int32_t(0x50u + i * 8u));
    }
    // jal ra, payload
    const int64_t jal_delta = int64_t(kPayloadOff) - int64_t(kStartOff + a.pos());
    if (jal_delta <= 0 || (jal_delta % 4) != 0) return std::unexpected("cross_isa.rv64: _start stub overflow");
    a.emit32(rv64::Rv64Asm::enc_j(1u, int32_t(jal_delta)));
    // Store return a0 -> [s0 + 0], fa0 -> [s0 + 8] (note: sd(rs2=val, rs1=base, off))
    a.sd(10u, 8u, 0);
    a.fsd(10u, 8u, 8);
    // Verify callee-saved canary s1 == kCanary; if clobbered -> exit_group(77)
    a.li64(5u, kCanary);  // t0 = kCanary
    const size_t br_ok = a.emit_branch_placeholder(0u /* beq */, 9u, 5u);
    a.addi(10u, 0u, 77);
    a.addi(17u, 0u, 94);
    a.emit32(0x00000073u);  // ecall
    a.patch_branch(br_ok, a.pos());
    // write(1, s0, data.size())
    a.addi(10u, 0u, 1);
    a.mv(11u, 8u);
    a.li64(12u, data.size());
    a.addi(17u, 0u, 64);    // __NR_write
    a.emit32(0x00000073u);  // ecall
    // exit_group(0)
    a.addi(10u, 0u, 0);
    a.addi(17u, 0u, 94);    // __NR_exit_group
    a.emit32(0x00000073u);  // ecall
    if (kStartOff + a.pos() > kPayloadOff) return std::unexpected("cross_isa.rv64: stub exceeded kPayloadOff");

    std::vector<uint8_t> img;
    detail::write_ehdr(img, 243u /* EM_RISCV */, 0x00000004u /* EF_RISCV_FLOAT_ABI_DOUBLE */, kTextBase + kStartOff);
    detail::write_phdr(img, 5u /* PF_R|PF_X */, 0u, kTextBase, text_end, 0x10000u);
    detail::write_phdr(img, 6u /* PF_R|PF_W */, data_off, data_va, data.size(), 0x10000u);
    img.resize(size_t(kStartOff), 0);
    img.insert(img.end(), a.buf.begin(), a.buf.end());
    img.resize(size_t(kPayloadOff), 0);
    img.insert(img.end(), code.begin(), code.end());
    img.resize(data_off, 0);
    img.insert(img.end(), data.begin(), data.end());
    out.elf_bytes = std::move(img);
    return out;
}

inline std::expected<HarnessResult, std::string> parse_harness_stdout(
    const HarnessImage& img, const HarnessSpec& spec, std::span<const uint8_t> raw) {
    if (raw.size() != img.data_size || raw.size() < 0xC0) {
        return std::unexpected("cross_isa: harness stdout size mismatch (got " + std::to_string(raw.size()) +
                               ", want " + std::to_string(img.data_size) + ")");
    }
    HarnessResult r;
    std::memcpy(&r.out_gpr, raw.data() + 0, 8);
    std::memcpy(&r.out_fpr, raw.data() + 8, 8);
    r.out_bufs.resize(spec.bufs.size());
    for (size_t i = 0; i < spec.bufs.size(); ++i) {
        const size_t len = std::max(spec.bufs[i].byte_len, spec.bufs[i].init_bytes.size());
        r.out_bufs[i].assign(raw.data() + img.buf_offsets[i], raw.data() + img.buf_offsets[i] + len);
    }
    return r;
}

}  // namespace jot::cross_isa
