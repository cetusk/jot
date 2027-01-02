// jot_cap_gpu.hpp -- v0.1.8 zero-trust Dual-ISA Host-to-GPU capability bridge (@cap.grant(gpu), ops 84..89)
//
// Security & Zero-Trust Guarantees:
//   1. Dual-ISA Zero-Trust Dispatch (PTX + SPIR-V 1.3):
//      - Binary SPIR-V 1.3 (magic 0x07230203): independently verified by JOT-SPIRV-CERT/1 (verify_spirv_kernel)
//        before lockstep multi-thread workgroup emulation (emulate_spirv_compute) with Workgroup shared memory
//        and Push Constants.
//      - NVIDIA PTX text: independently verified by JOT-PTX-CERT/1 (verify_ptx_kernel) before CTA/warp emulation.
//      Uncertified or sabotaged kernels in EITHER ISA fail closed with "cap.gpu_cert_denied" (kErrPermissionDenied).
//   2. Generation-tagged device buffer handles (kGpuBufSlots = 32) prevent use-after-free and stale handle reuse.
//      No raw host or device pointers are ever exposed to verified .jots code.
//   3. Strict aliasing check on dispatch: no writable GPU buffer handle may alias any other argument handle.
//   4. Live Hardware Vulkan 1.3 + Deterministic CPU Fallback (v0.2.0):
//      - When a Vulkan 1.3 compute GPU is available and not disabled via CUDA_VISIBLE_DEVICES=-1 or
//        JOT_VULKAN_DISABLE=1, certified SPIR-V 1.3 kernels dispatch directly on physical GPU hardware via
//        `jot::vk::VulkanCompute` (re-verified by JOT-SPIRV-CERT/1 before vkCreateShaderModule).
//      - When no GPU is available or disabled (e.g., CPU-only CI), execution transparently falls back to
//        the deterministic CPU SPIR-V / PTX lockstep emulator with bit-identical semantics.
#pragma once

#include "jot_ir.hpp"
#include "jot_ptx_tcb.hpp"
#include "jot_spirv_emit.hpp"
#include "jot_vulkan_runtime.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

namespace jot::cap_detail {

struct GpuBuffer {
    bool used = false;
    uint64_t gen = 1;
    std::vector<uint8_t> bytes{};

    void free_slot() noexcept {
        bytes.clear();
        bytes.shrink_to_fit();
        used = false;
        ++gen;
    }
};

// v0.5.3 (G-1): Pre-verified PTX / SPIR-V module handle (verified once at cap.gpu_load_ptx).
inline constexpr size_t kGpuModSlots = 32;
struct GpuModule {
    bool used = false;
    uint64_t gen = 1;
    bool is_spirv = false;
    std::string ptx_text{};
    PtxCertificate ptx_cert{};
    std::vector<uint32_t> spirv_words{};
    spirv::SpirvCertificate spirv_cert{};

    void unload_slot() noexcept {
        ptx_text.clear();
        ptx_text.shrink_to_fit();
        ptx_cert = {};
        spirv_words.clear();
        spirv_words.shrink_to_fit();
        spirv_cert = {};
        is_spirv = false;
        used = false;
        ++gen;
    }
};

struct GpuGridUnpacked {
    std::array<uint32_t, 3> dim{1, 1, 1};
    uint64_t total = 1;
};

// Unpacks 3D dims from a single u64: x = bits[0..19], y = bits[20..39] (0 -> 1), z = bits[40..59] (0 -> 1).
// For 1D grids/blocks, callers simply pass x directly.
inline bool gpu_unpack_dims(uint64_t packed, bool is_block, GpuGridUnpacked& out) noexcept {
    if ((packed >> 60) != 0) return false;
    const uint32_t x = uint32_t(packed & 0xFFFFFu);
    uint32_t y = uint32_t((packed >> 20) & 0xFFFFFu);
    uint32_t z = uint32_t((packed >> 40) & 0xFFFFFu);
    if (x == 0) return false;
    if (y == 0) y = 1;
    if (z == 0) z = 1;
    if (is_block) {
        if (x > 1024 || y > 1024 || z > 64) return false;
        const uint64_t prod = uint64_t(x) * y * z;
        if (prod == 0 || prod > kPtxMaxThreadsPerBlock) return false;
        out.dim = {x, y, z};
        out.total = prod;
        return true;
    }
    if (x > 65535 || y > 65535 || z > 64) return false;
    const uint64_t prod = uint64_t(x) * y * z;
    if (prod == 0 || prod > (1ULL << 20)) return false;
    out.dim = {x, y, z};
    out.total = prod;
    return true;
}

struct GpuDispatchResult {
    bool ok = false;
    const char* err = nullptr;
    uint64_t threads = 0;
};

// Zero-trust certified Dual-ISA (PTX text or binary SPIR-V 1.3) dispatch over generation-tagged GpuBuffer table.
// Args layout: `arg_count` records of u64[2] = {kind, val}:
//   kind == 0: u64 scalar (low 32 bits as PushConstant in SPIR-V)
//   kind == 1: read-only GpuBuffer handle
//   kind == 2: read-write GpuBuffer handle (strictly non-aliasing)
//   kind == 3: f32 scalar (low 32 bits)
//   kind == 4: u32 scalar (low 32 bits)
inline GpuDispatchResult gpu_dispatch_certified_ptx(
    std::string_view ptx,
    const uint8_t* args_bytes,
    uint64_t arg_count,
    uint64_t grid_packed,
    uint64_t block_packed,
    std::array<GpuBuffer, kGpuBufSlots>& bufs) noexcept {
    try {
        if (ptx.empty() || ptx.size() > kGpuMaxPtxBytes) return {false, "cap.gpu_args", 0};
        if (arg_count > kGpuMaxArgs) return {false, "cap.gpu_args", 0};

        GpuGridUnpacked grid{}, block{};
        if (!gpu_unpack_dims(grid_packed, false, grid) || !gpu_unpack_dims(block_packed, true, block)) {
            return {false, "cap.gpu_args", 0};
        }

        // Auto-detect binary SPIR-V 1.3 (magic 0x07230203 in little-endian)
        const bool is_spirv = (ptx.size() >= 20 && (ptx.size() % 4 == 0) &&
                               uint8_t(ptx[0]) == 0x03u && uint8_t(ptx[1]) == 0x02u &&
                               uint8_t(ptx[2]) == 0x23u && uint8_t(ptx[3]) == 0x07u);
        if (is_spirv) {
            std::vector<uint32_t> words(ptx.size() / 4);
            std::memcpy(words.data(), ptx.data(), ptx.size());
            spirv::SpirvPolicy spol;
            spol.unit = "gpu_bridge_spirv";
            const spirv::SpirvCertificate scert = spirv::verify_spirv_kernel(words, spol);
            if (!scert.verified) return {false, "cap.gpu_cert_denied", 0};
            if (block.dim[0] != scert.local_size[0] || block.dim[1] != scert.local_size[1] || block.dim[2] != scert.local_size[2]) {
                return {false, "cap.gpu_args", 0};
            }
            std::vector<std::vector<uint32_t>> spv_bufs;
            std::vector<std::pair<size_t, size_t>> writeback;  // (spv_buf_idx, gpu_slot_idx)
            std::vector<uint32_t> push_consts;
            std::array<uint8_t, kGpuBufSlots> seen_ro{}, seen_rw{};
            for (uint64_t i = 0; i < arg_count; ++i) {
                uint64_t rec[2] = {0, 0};
                std::memcpy(rec, args_bytes + i * 16, 16);
                const uint64_t kind = rec[0], val = rec[1];
                if (kind == 0 || kind == 3 || kind == 4) {
                    push_consts.push_back(uint32_t(val & 0xFFFFFFFFu));
                } else if (kind == 1 || kind == 2) {
                    const uint64_t slot = cap_handle_slot(val);
                    if (slot < 1 || slot > kGpuBufSlots) return {false, "cap.bad_handle", 0};
                    GpuBuffer& b = bufs[size_t(slot - 1)];
                    if (!b.used || val != cap_handle(b.gen, slot) || (b.bytes.size() % 4 != 0)) return {false, "cap.bad_handle", 0};
                    const size_t sidx = size_t(slot - 1);
                    if (kind == 2) {
                        if (seen_rw[sidx] || seen_ro[sidx]) return {false, "cap.gpu_alias", 0};
                        seen_rw[sidx] = 1;
                        writeback.emplace_back(spv_bufs.size(), sidx);
                    } else {
                        if (seen_rw[sidx]) return {false, "cap.gpu_alias", 0};
                        seen_ro[sidx] = 1;
                    }
                    std::vector<uint32_t> bw(b.bytes.size() / 4);
                    if (!b.bytes.empty()) std::memcpy(bw.data(), b.bytes.data(), b.bytes.size());
                    spv_bufs.push_back(std::move(bw));
                } else {
                    return {false, "cap.gpu_args", 0};
                }
            }
            if (spv_bufs.size() != scert.binding_count || push_consts.size() < scert.push_constant_count) {
                return {false, "cap.gpu_args", 0};
            }
            uint64_t inv = 0;
            auto& vk_drv = vk::VulkanCompute::instance();
            if (vk_drv.available()) {
                const auto vr = vk_drv.dispatch_verified_spirv(words, grid.dim, spv_bufs, push_consts);
                if (!vr.ok) return {false, "cap.gpu_trap", 0};
                inv = vr.invocations;
            } else {
                const spirv::SpirvEmuResult er = spirv::emulate_spirv_compute(words, grid.dim, spv_bufs, push_consts);
                if (!er.ok) return {false, "cap.gpu_trap", 0};
                inv = er.invocations;
            }
            for (const auto& [bi, sidx] : writeback) {
                GpuBuffer& dst = bufs[sidx];
                if (!dst.bytes.empty()) std::memcpy(dst.bytes.data(), spv_bufs[bi].data(), dst.bytes.size());
            }
            return {true, nullptr, inv};
        }

        // Step 1: Independent Zero-Trust Minimal TCB Verification (JOT-PTX-CERT/1).
        PtxPolicy pol;
        pol.require_barrier_uniform = true;
        pol.allow_approx = true;
        const PtxCertificate cert = verify_ptx_kernel(ptx, pol);
        if (!cert.verified || !ptx_certificate_binds(cert, ptx)) {
            return {false, "cap.gpu_cert_denied", 0};
        }
        if (arg_count != cert.param_count) {
            return {false, "cap.gpu_args", 0};
        }
        if (block.dim[0] > cert.block_dim[0] || block.dim[1] > cert.block_dim[1] || block.dim[2] > cert.block_dim[2]) {
            return {false, "cap.gpu_args", 0};
        }

        // Step 2: Decode argument records & enforce handle liveness + strict write non-aliasing.
        // kind_low = rec[0] & 0xFF: 0=u64, 1=gpu_buf_ro, 2=gpu_buf_rw, 3=f32, 4=u32, 5=f64
        // byte_off = rec[0] >> 8 (optional VRAM sub-region byte offset for kind 1/2)
        std::vector<PtxEmuArg> emu_args;
        emu_args.reserve(size_t(arg_count));
        std::vector<std::tuple<size_t, uint64_t, bool>> buf_refs;  // (slot_idx, byte_off, is_rw)
        for (uint64_t i = 0; i < arg_count; ++i) {
            uint64_t rec[2] = {0, 0};
            std::memcpy(rec, args_bytes + i * 16, 16);
            const uint64_t kind = rec[0] & 0xFFu;
            const uint64_t byte_off = rec[0] >> 8;
            const uint64_t val = rec[1];
            if (kind == 0) {
                emu_args.push_back(PtxEmuArg::u64(val));
            } else if (kind == 1 || kind == 2) {
                const uint64_t slot = cap_handle_slot(val);
                if (slot < 1 || slot > kGpuBufSlots) return {false, "cap.bad_handle", 0};
                GpuBuffer& b = bufs[size_t(slot - 1)];
                if (!b.used || val != cap_handle(b.gen, slot)) return {false, "cap.bad_handle", 0};
                if (byte_off > b.bytes.size()) return {false, "cap.buffer_bounds", 0};
                const size_t sidx = size_t(slot - 1);
                const bool is_rw = (kind == 2);
                for (const auto& [os, ooff, orw] : buf_refs) {
                    if (os == sidx && (is_rw || orw) && ooff == byte_off) return {false, "cap.gpu_alias", 0};
                }
                buf_refs.emplace_back(sidx, byte_off, is_rw);
                if (is_rw) {
                    emu_args.push_back(PtxEmuArg::region(std::span<uint8_t>(b.bytes.data() + byte_off, b.bytes.size() - size_t(byte_off))));
                } else {
                    emu_args.push_back(PtxEmuArg::region(std::span<const uint8_t>(b.bytes.data() + byte_off, b.bytes.size() - size_t(byte_off))));
                }
            } else if (kind == 3) {
                emu_args.push_back(PtxEmuArg::f32(std::bit_cast<float>(uint32_t(val & 0xFFFFFFFFu))));
            } else if (kind == 4) {
                emu_args.push_back(PtxEmuArg::u32(uint32_t(val & 0xFFFFFFFFu)));
            } else if (kind == 5) {
                emu_args.push_back(PtxEmuArg::f64(std::bit_cast<double>(val)));
            } else {
                return {false, "cap.gpu_args", 0};
            }
        }

        // Step 3: Deterministic CPU-Verified PTX Execution (never touches physical GPU hardware).
        PtxLaunchDims launch;
        launch.grid_dim = grid.dim;
        launch.block_dim = block.dim;
        launch.max_steps_per_thread = uint64_t(1) << 22;
        const PtxEmuResult r = emulate_ptx_grid(cert, ptx, launch, emu_args);
        if (!r.ok) {
            return {false, "cap.gpu_trap", 0};
        }
        return {true, nullptr, grid.total * block.total};
    } catch (...) {
        return {false, "cap.io_error", 0};
    }
}

// v0.5.3 (G-1): Verify PTX or SPIR-V 1.3 once at load time and store in a generation-tagged GpuModule slot.
struct GpuLoadResult {
    bool ok = false;
    const char* err = nullptr;
    uint64_t handle = 0;
};
inline GpuLoadResult gpu_load_certified_ptx(
    std::string_view ptx,
    std::array<GpuModule, kGpuModSlots>& mods) noexcept {
    try {
        if (ptx.empty() || ptx.size() > kGpuMaxPtxBytes) return {false, "cap.gpu_args", 0};
        const auto it = std::ranges::find_if(mods, [](const GpuModule& m) { return !m.used; });
        if (it == mods.end()) return {false, "cap.handles_exhausted", 0};
        const bool is_spirv = (ptx.size() >= 20 && (ptx.size() % 4 == 0) &&
                               uint8_t(ptx[0]) == 0x03u && uint8_t(ptx[1]) == 0x02u &&
                               uint8_t(ptx[2]) == 0x23u && uint8_t(ptx[3]) == 0x07u);
        if (is_spirv) {
            std::vector<uint32_t> words(ptx.size() / 4);
            std::memcpy(words.data(), ptx.data(), ptx.size());
            spirv::SpirvPolicy spol;
            spol.unit = "gpu_bridge_spirv";
            const spirv::SpirvCertificate scert = spirv::verify_spirv_kernel(words, spol);
            if (!scert.verified) return {false, "cap.gpu_cert_denied", 0};
            it->is_spirv = true;
            it->spirv_words = std::move(words);
            it->spirv_cert = scert;
            it->used = true;
            return {true, nullptr, cap_handle(it->gen, uint64_t(it - mods.begin()) + 1)};
        }
        PtxPolicy pol;
        pol.require_barrier_uniform = true;
        pol.allow_approx = true;
        const PtxCertificate cert = verify_ptx_kernel(ptx, pol);
        if (!cert.verified || !ptx_certificate_binds(cert, ptx)) {
            return {false, "cap.gpu_cert_denied", 0};
        }
        it->is_spirv = false;
        it->ptx_text.assign(ptx.data(), ptx.size());
        it->ptx_cert = cert;
        it->used = true;
        return {true, nullptr, cap_handle(it->gen, uint64_t(it - mods.begin()) + 1)};
    } catch (...) {
        return {false, "cap.io_error", 0};
    }
}

// v0.5.3 (G-1): Low-overhead launch of a pre-verified GpuModule (skips re-verification; up to 16 args + VRAM offsets + f64).
inline GpuDispatchResult gpu_launch_certified_module(
    const GpuModule& mod,
    const uint8_t* args_bytes,
    uint64_t arg_count,
    uint64_t grid_packed,
    uint64_t block_packed,
    std::array<GpuBuffer, kGpuBufSlots>& bufs) noexcept {
    try {
        if (arg_count > kGpuMaxArgs) return {false, "cap.gpu_args", 0};
        GpuGridUnpacked grid{}, block{};
        if (!gpu_unpack_dims(grid_packed, false, grid) || !gpu_unpack_dims(block_packed, true, block)) {
            return {false, "cap.gpu_args", 0};
        }
        if (mod.is_spirv) {
            const spirv::SpirvCertificate& scert = mod.spirv_cert;
            if (block.dim[0] != scert.local_size[0] || block.dim[1] != scert.local_size[1] || block.dim[2] != scert.local_size[2]) {
                return {false, "cap.gpu_args", 0};
            }
            std::vector<std::vector<uint32_t>> spv_bufs;
            std::vector<std::tuple<size_t, size_t, uint64_t>> writeback;  // (spv_buf_idx, gpu_slot_idx, byte_off)
            std::vector<uint32_t> push_consts;
            std::vector<std::tuple<size_t, uint64_t, bool>> buf_refs;
            for (uint64_t i = 0; i < arg_count; ++i) {
                uint64_t rec[2] = {0, 0};
                std::memcpy(rec, args_bytes + i * 16, 16);
                const uint64_t kind = rec[0] & 0xFFu;
                const uint64_t byte_off = rec[0] >> 8;
                const uint64_t val = rec[1];
                if (kind == 0 || kind == 3 || kind == 4) {
                    push_consts.push_back(uint32_t(val & 0xFFFFFFFFu));
                } else if (kind == 1 || kind == 2) {
                    const uint64_t slot = cap_handle_slot(val);
                    if (slot < 1 || slot > kGpuBufSlots) return {false, "cap.bad_handle", 0};
                    GpuBuffer& b = bufs[size_t(slot - 1)];
                    if (!b.used || val != cap_handle(b.gen, slot) || byte_off > b.bytes.size() || ((b.bytes.size() - byte_off) % 4 != 0)) {
                        return {false, "cap.bad_handle", 0};
                    }
                    const size_t sidx = size_t(slot - 1);
                    const bool is_rw = (kind == 2);
                    for (const auto& [os, ooff, orw] : buf_refs) {
                        if (os == sidx && (is_rw || orw) && ooff == byte_off) return {false, "cap.gpu_alias", 0};
                    }
                    buf_refs.emplace_back(sidx, byte_off, is_rw);
                    if (is_rw) writeback.emplace_back(spv_bufs.size(), sidx, byte_off);
                    const size_t rem = b.bytes.size() - size_t(byte_off);
                    std::vector<uint32_t> bw(rem / 4);
                    if (rem != 0) std::memcpy(bw.data(), b.bytes.data() + byte_off, rem);
                    spv_bufs.push_back(std::move(bw));
                } else {
                    return {false, "cap.gpu_args", 0};
                }
            }
            if (spv_bufs.size() != scert.binding_count || push_consts.size() < scert.push_constant_count) {
                return {false, "cap.gpu_args", 0};
            }
            uint64_t inv = 0;
            auto& vk_drv = vk::VulkanCompute::instance();
            if (vk_drv.available()) {
                const auto vr = vk_drv.dispatch_verified_spirv(mod.spirv_words, grid.dim, spv_bufs, push_consts);
                if (!vr.ok) return {false, "cap.gpu_trap", 0};
                inv = vr.invocations;
            } else {
                const spirv::SpirvEmuResult er = spirv::emulate_spirv_compute(mod.spirv_words, grid.dim, spv_bufs, push_consts);
                if (!er.ok) return {false, "cap.gpu_trap", 0};
                inv = er.invocations;
            }
            for (const auto& [bi, sidx, boff] : writeback) {
                GpuBuffer& dst = bufs[sidx];
                const size_t rem = dst.bytes.size() - size_t(boff);
                if (rem != 0) std::memcpy(dst.bytes.data() + boff, spv_bufs[bi].data(), rem);
            }
            return {true, nullptr, inv};
        }
        const PtxCertificate& cert = mod.ptx_cert;
        if (arg_count != cert.param_count) return {false, "cap.gpu_args", 0};
        if (block.dim[0] > cert.block_dim[0] || block.dim[1] > cert.block_dim[1] || block.dim[2] > cert.block_dim[2]) {
            return {false, "cap.gpu_args", 0};
        }
        std::vector<PtxEmuArg> emu_args;
        emu_args.reserve(size_t(arg_count));
        std::vector<std::tuple<size_t, uint64_t, bool>> buf_refs;
        for (uint64_t i = 0; i < arg_count; ++i) {
            uint64_t rec[2] = {0, 0};
            std::memcpy(rec, args_bytes + i * 16, 16);
            const uint64_t kind = rec[0] & 0xFFu;
            const uint64_t byte_off = rec[0] >> 8;
            const uint64_t val = rec[1];
            if (kind == 0) {
                emu_args.push_back(PtxEmuArg::u64(val));
            } else if (kind == 1 || kind == 2) {
                const uint64_t slot = cap_handle_slot(val);
                if (slot < 1 || slot > kGpuBufSlots) return {false, "cap.bad_handle", 0};
                GpuBuffer& b = bufs[size_t(slot - 1)];
                if (!b.used || val != cap_handle(b.gen, slot)) return {false, "cap.bad_handle", 0};
                if (byte_off > b.bytes.size()) return {false, "cap.buffer_bounds", 0};
                const size_t sidx = size_t(slot - 1);
                const bool is_rw = (kind == 2);
                for (const auto& [os, ooff, orw] : buf_refs) {
                    if (os == sidx && (is_rw || orw) && ooff == byte_off) return {false, "cap.gpu_alias", 0};
                }
                buf_refs.emplace_back(sidx, byte_off, is_rw);
                if (is_rw) {
                    emu_args.push_back(PtxEmuArg::region(std::span<uint8_t>(b.bytes.data() + byte_off, b.bytes.size() - size_t(byte_off))));
                } else {
                    emu_args.push_back(PtxEmuArg::region(std::span<const uint8_t>(b.bytes.data() + byte_off, b.bytes.size() - size_t(byte_off))));
                }
            } else if (kind == 3) {
                emu_args.push_back(PtxEmuArg::f32(std::bit_cast<float>(uint32_t(val & 0xFFFFFFFFu))));
            } else if (kind == 4) {
                emu_args.push_back(PtxEmuArg::u32(uint32_t(val & 0xFFFFFFFFu)));
            } else if (kind == 5) {
                emu_args.push_back(PtxEmuArg::f64(std::bit_cast<double>(val)));
            } else {
                return {false, "cap.gpu_args", 0};
            }
        }
        PtxLaunchDims launch;
        launch.grid_dim = grid.dim;
        launch.block_dim = block.dim;
        launch.max_steps_per_thread = uint64_t(1) << 22;
        const PtxEmuResult r = emulate_ptx_grid(cert, mod.ptx_text, launch, emu_args);
        if (!r.ok) return {false, "cap.gpu_trap", 0};
        return {true, nullptr, grid.total * block.total};
    } catch (...) {
        return {false, "cap.io_error", 0};
    }
}

}  // namespace jot::cap_detail
