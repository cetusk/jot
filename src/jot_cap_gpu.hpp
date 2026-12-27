// jot_cap_gpu.hpp -- v0.1.4 zero-trust Host-to-GPU capability bridge (@cap.grant(gpu), ops 84..89)
//
// Security & Zero-Trust Guarantees:
//   1. Every PTX kernel passed to cap.gpu_dispatch_ptx() is independently verified by JOT-PTX-CERT/1
//      (verify_ptx_kernel) BEFORE a single instruction executes. Uncertified or sabotaged PTX fails closed
//      with "cap.gpu_cert_denied" (kErrPermissionDenied).
//   2. Generation-tagged device buffer handles (kGpuBufSlots = 32) prevent use-after-free and stale handle reuse.
//      No raw host or device pointers are ever exposed to verified .jots code.
//   3. Strict aliasing check on dispatch: no writable GPU buffer handle may alias any other argument handle.
//   4. CPU-Verified Deterministic Execution: executes certified PTX via emulate_ptx_grid(cert, ...) without
//      touching physical CUDA hardware (strictly honors CUDA_VISIBLE_DEVICES=-1 and runs deterministically on
//      any CPU-only CI runner or busy-GPU workstation).
#pragma once

#include "jot_ir.hpp"
#include "jot_ptx_tcb.hpp"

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

// Zero-trust certified PTX dispatch over generation-tagged GpuBuffer table.
// Args layout: `arg_count` records of u64[2] = {kind, val}:
//   kind == 0: u64 scalar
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
        std::vector<PtxEmuArg> emu_args;
        emu_args.reserve(size_t(arg_count));
        std::array<uint8_t, kGpuBufSlots> seen_ro{}, seen_rw{};
        for (uint64_t i = 0; i < arg_count; ++i) {
            uint64_t rec[2] = {0, 0};
            std::memcpy(rec, args_bytes + i * 16, 16);
            const uint64_t kind = rec[0], val = rec[1];
            if (kind == 0) {
                emu_args.push_back(PtxEmuArg::u64(val));
            } else if (kind == 1 || kind == 2) {
                const uint64_t slot = cap_handle_slot(val);
                if (slot < 1 || slot > kGpuBufSlots) return {false, "cap.bad_handle", 0};
                GpuBuffer& b = bufs[size_t(slot - 1)];
                if (!b.used || val != cap_handle(b.gen, slot)) return {false, "cap.bad_handle", 0};
                const size_t sidx = size_t(slot - 1);
                if (kind == 2) {
                    if (seen_rw[sidx] || seen_ro[sidx]) return {false, "cap.gpu_alias", 0};
                    seen_rw[sidx] = 1;
                    emu_args.push_back(PtxEmuArg::region(std::span<uint8_t>(b.bytes)));
                } else {
                    if (seen_rw[sidx]) return {false, "cap.gpu_alias", 0};
                    seen_ro[sidx] = 1;
                    emu_args.push_back(PtxEmuArg::region(std::span<const uint8_t>(b.bytes)));
                }
            } else if (kind == 3) {
                emu_args.push_back(PtxEmuArg::f32(std::bit_cast<float>(uint32_t(val & 0xFFFFFFFFu))));
            } else if (kind == 4) {
                emu_args.push_back(PtxEmuArg::u32(uint32_t(val & 0xFFFFFFFFu)));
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

}  // namespace jot::cap_detail
