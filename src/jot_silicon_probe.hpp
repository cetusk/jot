// jot_silicon_probe.hpp -- Phase 1.2 Slice 1.2B: Live Silicon Physics Auto-Prober (namespace jot)
//
// 100% unprivileged Ring-3, zero external dependencies:
//   * CPUID (<intrin.h>)          vendor / brand, ISA flags, deterministic cache parameters
//                                 (leaf 4 on Intel, leaf 0x8000001D on AMD), XCR0 via _xgetbv(0)
//   * Win32                       GetLogicalProcessorInformationEx(RelationProcessorCore):
//                                 hybrid P-core / E-core / logical CPU counts
//     (Linux)                     /sys/devices/system/cpu/cpu*/topology: physical cores per
//                                 (package, core_id), online logical CPUs, hybrid classes
//   * TCB-verified micro-kernels  probe_add_chain, probe_fma_latency, probe_fma_throughput
//                                 (abi.spill_frame) and probe_load_bw, each emitted by the
//                                 untrusted encoder, certified by verify_machine_code() and mapped
//                                 W^X by ExecutableUnit::load() -- exactly like every other unit.
//
// Everything runs on ONE pinned P-core (PcorePinGuard): on a hybrid Alder Lake host CPUID leaf 4
// reports the cache hierarchy of the core that executes it, so pinning first is what makes us
// read Golden Cove's 48 KiB L1D / 1.25 MiB L2 instead of a Gracemont E-core's 32 KiB / 2 MiB.
//
// Core cycles are never read from a performance counter (Ring 0 only). They are derived from a
// verified 1-cycle dependent add chain (32 adds per iteration => cycles = 32 * iters) timed with
// lfence;rdtscp: core_cycles = tsc_ticks * (core_ghz / tsc_ghz). FMA latency / throughput rounds
// interleave the add-chain reference with the probe, so a clock change between rounds cancels.
#pragma once

#include "jot_runtime_win64.hpp"
#include "jot_x64_encoder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <optional>
#include <format>
#include <string>
#include <vector>

namespace jot {

struct LoadBwPoint {
    uint64_t bytes = 0;          // working-set size swept by probe_load_bw
    double bytes_per_cyc = 0;    // bytes loaded per core cycle
    double gb_per_s = 0;         // bytes loaded per wall-clock nanosecond
};

// One certified micro-probe unit (for telemetry: proves what actually ran).
struct ProbeUnitInfo {
    std::string name;
    uint64_t code_bytes = 0;
    uint64_t inst_count = 0;
    bool spill_frame = false;
    bool verified = false;
    std::string sha256_code;
};

struct SiliconPhysicsProfile {
    // ---- identity & topology -------------------------------------------------------------
    std::string vendor;
    std::string brand;
    int p_cores = 0;
    int e_cores = 0;
    int logical_cpus = 0;
    bool hybrid = false;
    int pinned_cpu = -1;
    int pinned_efficiency_class = 0;

    // ---- deterministic cache parameters (CPUID leaf 4 / 0x8000001D, on the pinned P-core) --
    uint64_t l1d_bytes = 0;
    uint64_t l2_bytes = 0;
    uint64_t l3_bytes = 0;
    uint32_t cache_line_bytes = 0;
    uint32_t l1d_ways = 0, l2_ways = 0, l3_ways = 0;
    std::string cache_leaf;  // "cpuid.4" | "cpuid.0x8000001d" | "fallback"

    // ---- ISA ------------------------------------------------------------------------------
    bool avx2 = false;
    bool fma3 = false;
    bool bmi1 = false;
    bool bmi2 = false;
    bool avx512f_hw = false;
    bool avx512_os_enabled = false;  // (XCR0 & 0xE6) == 0xE6
    bool ymm_os_enabled = false;     // (XCR0 & 0x06) == 0x06
    uint64_t xcr0 = 0;

    // ---- verified micro-probe physics -------------------------------------------------------
    double tsc_ghz = 0;
    double core_ghz = 0;
    double fma_latency_cyc = 0;
    double peak_fma_flop_per_cyc = 0;
    int inferred_fma_ports = 0;
    std::vector<LoadBwPoint> load_bw_sweep;
    double l1d_bw_b_per_cyc = 0;
    double l2_bw_b_per_cyc = 0;
    double l3_bw_b_per_cyc = 0;
    double dram_bw_gb_s = 0;
    bool load_buffer_locked = false;
    std::vector<ProbeUnitInfo> probe_units;

    // ---- derived GEMM blocking (MR x NR = 6 x 16 micro-kernel) ------------------------------
    size_t gemm_mr = 6;
    size_t gemm_nr = 16;
    size_t gemm_kc = 256;
    size_t gemm_mc = 72;
    size_t gemm_nc = 192;
    std::string blocking_rationale;

    double elapsed_ms = 0;
};

namespace probe_detail {

inline std::string cpu_vendor() {
    int r[4]{};
    plat::cpuid(r, 0);
    char v[13]{};
    std::memcpy(v + 0, &r[1], 4);  // ebx
    std::memcpy(v + 4, &r[3], 4);  // edx
    std::memcpy(v + 8, &r[2], 4);  // ecx
    return std::string(v);
}

inline std::string cpu_brand_string() {
    int r[4]{};
    plat::cpuid(r, int(0x80000000u));
    if (static_cast<unsigned>(r[0]) < 0x80000004u) return "unknown";
    char brand[49]{};
    for (int i = 0; i < 3; ++i) {
        plat::cpuid(r, int(0x80000002u + unsigned(i)));
        std::memcpy(brand + 16 * i, r, 16);
    }
    std::string s(brand);
    while (!s.empty() && s.back() == ' ') s.pop_back();
    while (!s.empty() && s.front() == ' ') s.erase(s.begin());
    return s;
}

// Deterministic cache parameters: EAX[4:0] type (1 data, 2 instr, 3 unified, 0 = end),
// EAX[7:5] level; size = ways * partitions * line * sets (EBX / ECX encodings, all +1).
inline bool read_cache_leaf(unsigned leaf, SiliconPhysicsProfile& p) {
    bool any = false;
    for (int sub = 0; sub < 32; ++sub) {
        int r[4]{};
        plat::cpuidex(r, int(leaf), sub);
        const uint32_t eax = uint32_t(r[0]), ebx = uint32_t(r[1]), ecx = uint32_t(r[2]);
        const uint32_t type = eax & 0x1Fu;
        if (type == 0) break;
        const uint32_t level = (eax >> 5) & 0x7u;
        const uint64_t ways = ((ebx >> 22) & 0x3FFu) + 1;
        const uint64_t parts = ((ebx >> 12) & 0x3FFu) + 1;
        const uint64_t line = (ebx & 0xFFFu) + 1;
        const uint64_t sets = uint64_t(ecx) + 1;
        const uint64_t bytes = ways * parts * line * sets;
        if (level == 1 && type == 1) {
            p.l1d_bytes = bytes;
            p.l1d_ways = uint32_t(ways);
            p.cache_line_bytes = uint32_t(line);
            any = true;
        } else if (level == 2 && (type == 3 || type == 1)) {
            p.l2_bytes = bytes;
            p.l2_ways = uint32_t(ways);
            any = true;
        } else if (level == 3 && (type == 3 || type == 1)) {
            p.l3_bytes = bytes;
            p.l3_ways = uint32_t(ways);
            any = true;
        }
    }
    return any && p.l1d_bytes > 0;
}

inline void read_isa(SiliconPhysicsProfile& p) {
    int r[4]{};
    plat::cpuid(r, 0);
    const int max_leaf = r[0];
    plat::cpuid(r, 1);
    const uint32_t ecx1 = uint32_t(r[2]);
    p.fma3 = (ecx1 >> 12) & 1u;
    const bool osxsave = (ecx1 >> 27) & 1u;
    const bool avx = (ecx1 >> 28) & 1u;
    if (max_leaf >= 7) {
        plat::cpuidex(r, 7, 0);
        const uint32_t ebx7 = uint32_t(r[1]);
        p.bmi1 = (ebx7 >> 3) & 1u;
        p.avx2 = (ebx7 >> 5) & 1u;
        p.bmi2 = (ebx7 >> 8) & 1u;
        p.avx512f_hw = (ebx7 >> 16) & 1u;
    }
    if (osxsave) {
        p.xcr0 = plat::xgetbv0();
        p.ymm_os_enabled = avx && (p.xcr0 & 0x6u) == 0x6u;
        p.avx512_os_enabled = p.avx512f_hw && (p.xcr0 & 0xE6u) == 0xE6u;
    }
}

// Topology over ALL processor groups: cores per EfficiencyClass, logical CPU count.
#ifndef _WIN32
inline void read_topology(SiliconPhysicsProfile& p) {
    const std::vector<plat::CpuCore> cores = plat::enumerate_cpu_cores(false);
    if (cores.empty()) return;
    uint8_t max_eff = 0;
    int logical = 0;
    for (const plat::CpuCore& c : cores) {
        max_eff = std::max(max_eff, c.efficiency_class);
        logical += int(c.threads);
    }
    p.hybrid = max_eff > 0;
    p.p_cores = int(std::count_if(cores.begin(), cores.end(), [&](const plat::CpuCore& c) { return c.efficiency_class == max_eff; }));
    p.e_cores = p.hybrid ? int(cores.size()) - p.p_cores : 0;
    p.logical_cpus = logical;
}
#else
inline void read_topology(SiliconPhysicsProfile& p) {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || len == 0) return;
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                                          reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data()), &len)) {
        return;
    }
    std::vector<BYTE> eff;
    int logical = 0;
    for (DWORD off = 0; off < len;) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (info->Size == 0) break;
        off += info->Size;
        if (info->Relationship != RelationProcessorCore) continue;
        const PROCESSOR_RELATIONSHIP& pr = info->Processor;
        for (WORD g = 0; g < pr.GroupCount; ++g) logical += int(__popcnt64(uint64_t(pr.GroupMask[g].Mask)));
        eff.push_back(pr.EfficiencyClass);
    }
    if (eff.empty()) return;
    const BYTE max_eff = *std::max_element(eff.begin(), eff.end());
    p.hybrid = max_eff > 0;
    p.p_cores = int(std::count(eff.begin(), eff.end(), max_eff));
    p.e_cores = p.hybrid ? int(eff.size()) - p.p_cores : 0;
    p.logical_cpus = logical;
}
#endif

inline size_t clamp_mult(double v, size_t mult, size_t lo, size_t hi) {
    size_t x = v <= 0 ? 0 : size_t(std::floor(v));
    x = x / mult * mult;
    return std::clamp(x, lo, hi);
}

using FmaProbeFn = float (JOT_MS_ABI*)(uint64_t);
using LoadBwFn = float (JOT_MS_ABI*)(const float*, uint64_t, uint64_t);

// Emits, certifies (verify_machine_code under the unit's frame policy) and W^X-maps one probe.
inline std::expected<ExecutableUnit, std::string> load_probe(const CompiledKernel& k, bool spill_frame, SiliconPhysicsProfile& p) {
    const VerificationCertificate c = verify_machine_code(k.code, Digest{}, spill_frame);
    ProbeUnitInfo info;
    info.name = k.unit_name;
    info.code_bytes = k.code.size();
    info.inst_count = c.inst_count;
    info.spill_frame = c.uses_spill_frame;
    info.verified = c.verified;
    info.sha256_code = to_hex(c.sha256_code);
    p.probe_units.push_back(info);
    if (!c.verified) {
        std::string why = c.diagnostics.empty() ? std::string("?") : c.diagnostics.front().code + ": " + c.diagnostics.front().message;
        return std::unexpected(std::format("TCB rejected {}: {}", k.unit_name, why));
    }
    auto u = ExecutableUnit::load(k.code, c, k.abi, 32);
    if (!u) return std::unexpected(std::format("load {}: {}", k.unit_name, u.error()));
    return std::move(*u);
}

// Times one call (TSC ticks, overhead-subtracted, migration-checked). Returns < 0 on migration.
template <class F>
double time_once(F&& f, const CycleTimer& t) {
    unsigned a0 = 0, a1 = 0;
    const uint64_t t0 = CycleTimer::begin(a0);
    f();
    const uint64_t t1 = CycleTimer::end(a1);
    if (a0 != a1) return -1.0;
    return std::max(1.0, double(t1 - t0) - t.overhead());
}

inline double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Keeps the 256-bit execution units out of their power-gated state for `us` microseconds.
inline void avx_warmup(FmaProbeFn thr, const CycleTimer& t, double us) {
    const uint64_t ticks = uint64_t(us * 1e3 * t.tsc_ghz());
    unsigned aux = 0;
    const uint64_t w0 = CycleTimer::begin(aux);
    volatile float sink = 0;
    do {
        sink = sink + invoke_unit(thr, uint64_t{1} << 10);
    } while (CycleTimer::end(aux) - w0 < ticks);
}

}  // namespace probe_detail

// Derived (mc, kc, nc) for the 6x16 micro-kernel from the probed cache hierarchy:
//   kc: A (6 x kc) + B (kc x 16) micro-panels = 22 * kc * 4 B use <= 50% of L1D
//       -> floor(0.50 * L1D / 88), rounded down to a multiple of 32 (hence also of 8), in [64, 384]
//       (48 KiB L1D: 279 -> 256; 32 KiB: 186 -> 160; 16 KiB: 93 -> 64). Below 11 KiB L1D the
//       floor of 64 no longer fits and the rationale says so instead of claiming <= 50% L1D.
//   mc: the packed A block (mc x kc) uses <= 45% of L2 -> multiple of 6 in [48, 192]
//   nc: the packed B block (kc x nc) uses <= 25% of L2 -> multiple of 16 in [96, 384]
//       (B micro-panels are streamed from L2 / L3 once per ic block)
inline void derive_gemm_blocking(SiliconPhysicsProfile& p) {
    using probe_detail::clamp_mult;
    const double l1 = double(p.l1d_bytes ? p.l1d_bytes : 32768);
    const double l2 = double(p.l2_bytes ? p.l2_bytes : 262144);
    p.gemm_mr = 6;
    p.gemm_nr = 16;
    p.gemm_kc = clamp_mult(0.50 * l1 / (22.0 * 4.0), 32, 64, 384);
    p.gemm_mc = clamp_mult(0.45 * l2 / (double(p.gemm_kc) * 4.0), 6, 48, 192);
    p.gemm_nc = clamp_mult(0.25 * l2 / (double(p.gemm_kc) * 4.0), 16, 96, 384);
    const size_t panel_bytes = 22 * 4 * p.gemm_kc;
    const bool fits = double(panel_bytes) <= 0.50 * l1;
    p.blocking_rationale = std::format(
        "kc = floor32(0.50*L1D/(22*4)) in [64,384] = {} (A+B micro-panels {} B {} = {} B); "
        "mc = floor6(0.45*L2/(kc*4)) in [48,192] = {} (A block {} KiB); nc = floor16(0.25*L2/(kc*4)) in [96,384] = {} (B block {} KiB)",
        p.gemm_kc, panel_bytes, fits ? "<= 50% L1D" : "exceed (kc at its floor of 64) 50% L1D", size_t(0.50 * l1), p.gemm_mc, p.gemm_mc * p.gemm_kc * 4 / 1024,
        p.gemm_nc, p.gemm_nc * p.gemm_kc * 4 / 1024);
}

struct ProbeOptions {
    const CycleTimer* timer = nullptr;  // reuse a calibrated timer (else one is created: ~120 ms)
    bool load_sweep = true;
};

// Runs the full prober on one pinned P-core. Fails (never guesses) if the host cannot execute the
// verified AVX2/FMA probes or pinning / certification / mapping fails.
inline std::expected<SiliconPhysicsProfile, std::string> probe_silicon(const ProbeOptions& opt = {}) {
    using namespace probe_detail;
    const auto t_start = std::chrono::steady_clock::now();
    SiliconPhysicsProfile p;
    p.vendor = cpu_vendor();
    p.brand = cpu_brand_string();
    read_isa(p);
    read_topology(p);
    if (!p.avx2 || !p.fma3 || !p.ymm_os_enabled) {
        return std::unexpected(std::format("host lacks OS-enabled AVX2 + FMA3 (avx2={} fma3={} xcr0=0x{:x})", p.avx2, p.fma3, p.xcr0));
    }

    // Pin FIRST: CPUID leaf 4 describes the core that executes it.
    auto pin = PcorePinGuard::pin();
    if (!pin) return std::unexpected(std::format("pin: {}", pin.error()));
    p.pinned_cpu = pin->logical_processor();
    p.pinned_efficiency_class = pin->efficiency_class();

    int r[4]{};
    plat::cpuid(r, 0);
    const bool intel_leaf4 = r[0] >= 4 && read_cache_leaf(4, p);
    plat::cpuid(r, int(0x80000000u));
    const bool amd_leaf = !intel_leaf4 && static_cast<unsigned>(r[0]) >= 0x8000001Du && read_cache_leaf(0x8000001Du, p);
    if (intel_leaf4) {
        p.cache_leaf = "cpuid.4";
    } else if (amd_leaf) {
        p.cache_leaf = "cpuid.0x8000001d";
    } else {
        p.cache_leaf = "fallback";
        p.l1d_bytes = 32768;
        p.l2_bytes = 262144;
        p.l3_bytes = 8u << 20;
        p.cache_line_bytes = 64;
    }
    derive_gemm_blocking(p);

    // ---- certify + map every probe unit (untrusted encoder -> Minimal TCB -> W^X) -----------
    auto add_u = load_probe(templates::probe_add_chain(), false, p);
    if (!add_u) return std::unexpected(add_u.error());
    auto lat_u = load_probe(templates::probe_fma_latency(), false, p);
    if (!lat_u) return std::unexpected(lat_u.error());
    auto thr_u = load_probe(templates::probe_fma_throughput(), true, p);
    if (!thr_u) return std::unexpected(thr_u.error());
    auto bw_u = load_probe(templates::probe_load_bw(), false, p);
    if (!bw_u) return std::unexpected(bw_u.error());

    std::optional<CycleTimer> own_timer;
    if (!opt.timer) own_timer.emplace();
    const CycleTimer& T = opt.timer ? *opt.timer : *own_timer;
    p.tsc_ghz = T.tsc_ghz();

    const ProbeFn add_fn = add_u->entry<ProbeFn>();
    const FmaProbeFn lat_fn = lat_u->entry<FmaProbeFn>();
    const FmaProbeFn thr_fn = thr_u->entry<FmaProbeFn>();
    const LoadBwFn bw_fn = bw_u->entry<LoadBwFn>();
    volatile uint64_t sink_u = 0;
    volatile float sink_f = 0;

    // ---- core clock + FMA latency / throughput (interleaved with the add-chain reference) ----
    constexpr uint64_t kAddIters = 1u << 14;   // 32 * 16384 = 524288 core cycles
    constexpr uint64_t kLatIters = 1u << 14;   // 8 * 16384 dependent FMAs (~4 cyc each)
    constexpr uint64_t kThrIters = 1u << 15;   // 10 * 32768 independent FMAs
    avx_warmup(thr_fn, T, 2000.0);
    std::vector<double> ghz, lat, thr;
    for (int round = 0; round < 15; ++round) {
        const double t_add = time_once([&] { sink_u = sink_u + invoke_unit(add_fn, kAddIters, uint64_t{1}); }, T);
        const double t_lat = time_once([&] { sink_f = sink_f + invoke_unit(lat_fn, kLatIters); }, T);
        const double t_thr = time_once([&] { sink_f = sink_f + invoke_unit(thr_fn, kThrIters); }, T);
        if (t_add <= 0 || t_lat <= 0 || t_thr <= 0) continue;
        const double ticks_per_cyc = t_add / double(32 * kAddIters);  // TSC ticks per core cycle
        ghz.push_back(T.tsc_ghz() / ticks_per_cyc);
        lat.push_back((t_lat / ticks_per_cyc) / double(8 * kLatIters));
        thr.push_back(double(160 * kThrIters) / (t_thr / ticks_per_cyc));
    }
    if (ghz.empty()) return std::unexpected(std::string("every probe round migrated between CPUs"));
    p.core_ghz = median(ghz);
    p.fma_latency_cyc = median(lat);
    p.peak_fma_flop_per_cyc = median(thr);
    p.inferred_fma_ports = std::max(1, int(std::round(p.peak_fma_flop_per_cyc / 16.0)));
    const double core_per_tsc = p.core_ghz / T.tsc_ghz();

    // ---- load bandwidth sweep -------------------------------------------------------------
    if (opt.load_sweep) {
        static constexpr uint64_t kSizes[] = {16u << 10, 32u << 10, 64u << 10, 256u << 10, 1u << 20, 2u << 20, 8u << 20, 32u << 20};
        constexpr uint64_t kMax = 32u << 20;
        const float* buf = nullptr;
        std::optional<LockedArena> arena;
        float* heap = nullptr;
        if (auto a = LockedArena::create(kMax + 4096)) {
            arena.emplace(std::move(*a));
            float* f = arena->alloc<float>(kMax / 4, 64);
            if (f) {
                for (uint64_t i = 0; i < kMax / 4; ++i) f[i] = 1.0f;
                buf = f;
                p.load_buffer_locked = arena->locked();
            }
        }
        if (!buf) {
            heap = static_cast<float*>(plat::aligned_malloc(kMax, 64));
            if (!heap) return std::unexpected(std::string("load sweep: buffer allocation failed"));
            for (uint64_t i = 0; i < kMax / 4; ++i) heap[i] = 1.0f;
            buf = heap;
        }
        for (uint64_t bytes : kSizes) {
            const uint64_t reps = std::max<uint64_t>(1, (4u << 20) / bytes);  // >= 4 MiB loaded per sample
            const size_t samples = bytes >= (8u << 20) ? 15 : 41;
            const TimingStats st = T.measure([&] { sink_f = sink_f + invoke_unit(bw_fn, buf, bytes, reps); }, samples, 3);
            LoadBwPoint pt;
            pt.bytes = bytes;
            const double loaded = double(bytes / 128 * 128) * double(reps);
            const double ticks = std::max(st.median, 1.0);
            pt.bytes_per_cyc = loaded / (ticks * core_per_tsc);
            pt.gb_per_s = loaded / (ticks / T.tsc_ghz());
            p.load_bw_sweep.push_back(pt);
        }
        plat::aligned_free(heap);
        // Summary: the largest sweep point that fits comfortably (<= 1/2) in each level.
        auto pick = [&](uint64_t lo_excl, uint64_t hi_incl) -> const LoadBwPoint* {
            const LoadBwPoint* best = nullptr;
            for (const auto& pt : p.load_bw_sweep) {
                if (pt.bytes > lo_excl && pt.bytes <= hi_incl) best = &pt;
            }
            return best;
        };
        if (auto* x = pick(0, std::max<uint64_t>(p.l1d_bytes / 2, 16u << 10))) p.l1d_bw_b_per_cyc = x->bytes_per_cyc;
        if (auto* x = pick(p.l1d_bytes, std::max<uint64_t>(p.l2_bytes / 2, p.l1d_bytes + 1))) p.l2_bw_b_per_cyc = x->bytes_per_cyc;
        if (auto* x = pick(p.l2_bytes, std::max<uint64_t>(p.l3_bytes / 2, p.l2_bytes + 1))) p.l3_bw_b_per_cyc = x->bytes_per_cyc;
        if (!p.load_bw_sweep.empty()) p.dram_bw_gb_s = p.load_bw_sweep.back().gb_per_s;
    }
    p.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    return p;
}

}  // namespace jot
