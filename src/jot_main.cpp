// jot_main.cpp -- Stage 0 CLI for Milestone 0.1
//
//   jot verify <file.jots>   parse -> bijective .jots/.jotb round trip + Merkle hash ->
//                            encode -> Minimal TCB -> certificate + Silicon Provenance Map
//   jot bench [examples-dir] compile + certify both example units, pin to a P-core, lock an
//                            arena, validate, and benchmark against MSVC /O2 /arch:AVX2
//                            (/fp:precise and fast-math pragmas) at L1 / L2 / L3 sizes.
#include "jot_ir.hpp"
#include "jot_runtime_win64.hpp"
#include "jot_tcb.hpp"
#include "jot_x64_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <limits>
#include <print>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// =====================================================================================
// MSVC baselines (same translation unit, /O2 /Oi /arch:AVX2). __declspec(noinline) keeps
// them opaque; __restrict gives the auto-vectorizer every aliasing guarantee jot has.
// =====================================================================================
#pragma float_control(precise, on, push)
__declspec(noinline) static float msvc_dot_precise(uint64_t n, const float* __restrict a, const float* __restrict b) {
    float s = 0.0f;
    for (uint64_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
__declspec(noinline) static uint64_t msvc_filter_precise(uint64_t n, const float* __restrict a, float* __restrict out,
                                                         float thr) {
    uint64_t c = 0;
    for (uint64_t i = 0; i < n; ++i) {
        if (a[i] > thr) out[c++] = a[i];
    }
    return c;
}
__declspec(noinline) static uint64_t msvc_filter_branchless(uint64_t n, const float* __restrict a,
                                                            float* __restrict out, float thr) {
    uint64_t c = 0;
    for (uint64_t i = 0; i < n; ++i) {
        const float v = a[i];
        out[c] = v;
        c += (v > thr) ? 1u : 0u;
    }
    return c;
}
#pragma float_control(pop)

#pragma float_control(precise, off, push)
#pragma fp_contract(on)
__declspec(noinline) static float msvc_dot_fast(uint64_t n, const float* __restrict a, const float* __restrict b) {
    float s = 0.0f;
    for (uint64_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
__declspec(noinline) static uint64_t msvc_filter_fast(uint64_t n, const float* __restrict a, float* __restrict out,
                                                      float thr) {
    uint64_t c = 0;
    for (uint64_t i = 0; i < n; ++i) {
        if (a[i] > thr) out[c++] = a[i];
    }
    return c;
}
#pragma fp_contract(off)
#pragma float_control(pop)

namespace {

using namespace jot;

std::expected<std::string, std::string> read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return std::unexpected(std::format("cannot open '{}'", p.string()));
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string hex_bytes(std::span<const uint8_t> b, size_t max_bytes) {
    std::string s;
    for (size_t i = 0; i < b.size() && i < max_bytes; ++i) s += std::format("{:02x} ", b[i]);
    if (b.size() > max_bytes) s += "..";
    return s;
}

// =====================================================================================
// The full verification pipeline for one .jots unit
// =====================================================================================
struct Pipeline {
    std::string path;
    UnitIR ir;
    std::string canonical;
    bool source_canonical = false;
    std::vector<uint8_t> jotb;
    Digest merkle{};
    IrCheckResult irc;
    CompiledKernel kernel;
    VerificationCertificate cert;
    size_t provenance_matched = 0;
    size_t mnemonic_agree = 0;
    bool provenance_ok = false;
    std::vector<std::string> steps;  // human-readable step log
    bool ok() const { return irc.ok && cert.verified && provenance_ok; }
};

std::expected<Pipeline, std::string> run_pipeline(const std::filesystem::path& path) {
    Pipeline P;
    P.path = path.string();
    if (!sha256_self_test()) return std::unexpected(std::string("SHA-256 known-answer self-test FAILED"));
    P.steps.push_back("[sha256]      FIPS 180-4 known-answer self-test: OK");

    auto src = read_file(path);
    if (!src) return std::unexpected(src.error());
    auto ir = parse_jots(*src);
    if (!ir) return std::unexpected(std::format("parse error: {}", ir.error().str()));
    P.ir = std::move(*ir);
    P.steps.push_back(std::format("[parse]       OK  unit={}  directives={}  statements={}",
                                  P.ir.find("unit") ? P.ir.find("unit")->header : "?", P.ir.directives.size(),
                                  P.ir.statement_count()));

    // ---- bijection .jots <-> UnitIR <-> .jotb ------------------------------------------
    P.canonical = format_jots(P.ir);
    std::string lf = *src;
    std::erase(lf, '\r');
    P.source_canonical = (lf == P.canonical);
    auto reparsed = parse_jots(P.canonical);
    if (!reparsed || *reparsed != P.ir) return std::unexpected(std::string("canonical text does not re-parse to the same IR"));
    P.jotb = serialize_jotb(P.ir);
    auto back = deserialize_jotb(P.jotb);
    if (!back) return std::unexpected(std::format(".jotb decode failed: {}", back.error()));
    if (*back != P.ir) return std::unexpected(std::string(".jotb -> UnitIR is not identical"));
    if (serialize_jotb(*back) != P.jotb) return std::unexpected(std::string(".jotb re-encoding is not stable"));
    if (format_jots(*back) != P.canonical) return std::unexpected(std::string(".jotb -> .jots is not identical"));
    P.merkle = merkle_root(P.ir);
    if (merkle_root(*back) != P.merkle) return std::unexpected(std::string("Merkle root differs after round trip"));
    // Tamper sensitivity: flipping any single payload byte must be rejected or re-hash differently.
    size_t tamper_detected = 0, tamper_trials = 0;
    for (size_t i = 0; i < P.jotb.size(); i += std::max<size_t>(1, P.jotb.size() / 64)) {
        std::vector<uint8_t> t = P.jotb;
        t[i] ^= 0x01;
        ++tamper_trials;
        auto d = deserialize_jotb(t);
        if (!d || merkle_root(*d) != P.merkle) ++tamper_detected;
    }
    if (tamper_detected != tamper_trials) return std::unexpected(std::string("a .jotb bit flip went undetected"));
    P.steps.push_back(std::format("[canonical]   source is byte-canonical .jots: {}", P.source_canonical ? "yes" : "NO (normalized)"));
    P.steps.push_back(std::format(
        "[bijection]   .jots -> UnitIR -> .jotb ({} B) -> UnitIR -> .jots : IDENTICAL (IR ==, .jotb stable, text stable)",
        P.jotb.size()));
    P.steps.push_back(std::format("[merkle]      root = {}  (bit-flip sensitivity {}/{})", to_hex(P.merkle),
                                  tamper_detected, tamper_trials));

    // ---- Minimal TCB: IR obligations ---------------------------------------------------
    P.irc = verify_ir(P.ir);
    const IrContract& c = P.irc.contract;
    if (P.irc.ok) {
        std::string regions;
        for (const auto& r : c.region_params) regions += (regions.empty() ? "" : ",") + r;
        P.steps.push_back(std::format(
            "[tcb.ir]      VERIFIED  cap.grant(none) | disjoint{{{}}} | align>={} | affine_bounds x{} | "
            "terminates x{} | wave.loop x{} | fp.mode={} ftz_daz={}",
            regions, c.min_align, c.affine_bounds, c.terminates, c.wave_loops, c.fp_mode, c.ftz_daz));
    } else {
        P.steps.push_back(std::format("[tcb.ir]      REJECTED ({} diagnostics)", P.irc.diagnostics.size()));
    }

    // ---- untrusted encoder -------------------------------------------------------------
    auto k = compile_unit(P.ir);
    if (!k) return std::unexpected(std::format("encoder: {}", k.error()));
    P.kernel = std::move(*k);
    P.steps.push_back(std::format("[encode]      template={}  code={} B  hot loop @0x{:04x} ({} B, {}B-aligned: {})",
                                  P.kernel.template_name, P.kernel.code.size(), P.kernel.hot_loop_offset,
                                  P.kernel.hot_loop_bytes, 64, P.kernel.hot_loop_offset % 64 == 0 ? "yes" : "no"));

    // ---- Minimal TCB: machine code -------------------------------------------------------
    P.cert = certify_unit(P.ir, P.kernel.code);
    P.steps.push_back(std::format("[tcb.x64]     {}  insts={}  diagnostics={}", P.cert.verified ? "VERIFIED" : "REJECTED",
                                  P.cert.inst_count, P.cert.diagnostics.size()));

    // ---- provenance cross-check: encoder PCs == independently decoded boundaries ----------
    std::set<size_t> tcb_pcs, prov_pcs;
    for (const auto& i : P.cert.listing) tcb_pcs.insert(i.offset);
    for (const auto& e : P.kernel.provenance) prov_pcs.insert(e.pc_offset);
    P.provenance_matched = 0;
    for (size_t pc : prov_pcs) P.provenance_matched += tcb_pcs.count(pc);
    P.mnemonic_agree = 0;
    for (const auto& e : P.kernel.provenance) {
        auto it = std::find_if(P.cert.listing.begin(), P.cert.listing.end(),
                               [&](const DecodedInst& d) { return d.offset == e.pc_offset; });
        if (it == P.cert.listing.end()) continue;
        const std::string first = e.asm_desc.substr(0, e.asm_desc.find(' '));
        if (first == it->mnemonic || (it->mnemonic == "jcc" && first.starts_with("j"))) ++P.mnemonic_agree;
    }
    P.provenance_ok = tcb_pcs == prov_pcs && P.kernel.provenance.size() == P.cert.listing.size() &&
                      P.mnemonic_agree == P.cert.listing.size();
    P.steps.push_back(std::format("[provenance]  {} entries | PC set == TCB instruction boundaries: {} | encoder/TCB mnemonic agreement {}/{}",
                                  P.kernel.provenance.size(), tcb_pcs == prov_pcs ? "yes" : "NO", P.mnemonic_agree,
                                  P.cert.listing.size()));
    return P;
}

void print_diagnostics(const std::vector<Diagnostic>& d) {
    for (const auto& x : d) std::println("    ! {:<26} {:<14} {}", x.code, x.where, x.message);
}

void print_certificate(const Pipeline& P) {
    const auto& c = P.cert;
    std::println("");
    std::println("Verification Certificate");
    std::println("  unit           {}", P.kernel.unit_name);
    std::println("  abi            {}", abi::abi_name(P.kernel.abi));
    std::println("  sha256_code    {}", to_hex(c.sha256_code));
    std::println("  sha256_ir      {}  (IR Merkle root)", to_hex(c.sha256_ir));
    std::println("  code_size      {} bytes", c.code_size);
    std::println("  inst_count     {}", c.inst_count);
    std::println("  cert_digest    {}", to_hex(c.cert_digest));
    std::println("  verdict        {}", P.ok() ? "VERIFIED" : "REJECTED");
    if (!c.diagnostics.empty()) print_diagnostics(c.diagnostics);
}

void print_provenance(const Pipeline& P) {
    std::println("");
    std::println("Silicon Provenance Map  (pc | bytes | TCB decode | encoder asm)   -- L2 wave op  <=  L0 axiom");
    std::string last_ctx;
    const auto& code = P.kernel.code;
    for (const auto& e : P.kernel.provenance) {
        const std::string ctx = e.layer2_op + "\x1f" + e.layer0_axiom;
        if (ctx != last_ctx) {
            std::println("  -- L2: {}", e.layer2_op);
            std::println("     L0: {}", e.layer0_axiom);
            last_ctx = ctx;
        }
        auto it = std::find_if(P.cert.listing.begin(), P.cert.listing.end(),
                               [&](const DecodedInst& d) { return d.offset == e.pc_offset; });
        const size_t len = it != P.cert.listing.end() ? it->length : 1;
        const std::string mn = it != P.cert.listing.end() ? it->mnemonic : "?";
        std::println("  0x{:04x}  {:<30} {:<14} {}", e.pc_offset,
                     hex_bytes(std::span<const uint8_t>(code.data() + e.pc_offset, len), 10), mn, e.asm_desc);
    }
}

int cmd_verify(const std::filesystem::path& path) {
    std::println("jot verify {}", path.string());
    auto P = run_pipeline(path);
    if (!P) {
        std::println("  REJECTED: {}", P.error());
        return 2;
    }
    for (const auto& s : P->steps) std::println("  {}", s);
    if (!P->irc.ok) print_diagnostics(P->irc.diagnostics);
    print_certificate(*P);
    print_provenance(*P);
    std::println("");
    std::println("RESULT: {}  ({})", P->ok() ? "VERIFIED" : "REJECTED", P->kernel.unit_name);
    return P->ok() ? 0 : 2;
}

// =====================================================================================
// bench
// =====================================================================================
uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint64_t splitmix64() {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
float uniform_pm1() { return float(double(splitmix64() >> 40) * 0x1.0p-24 * 2.0 - 1.0); }

constexpr double kU = 0x1.0p-24;  // unit roundoff of binary32
double gamma_k(double k) { return k * kU / (1.0 - k * kU); }

struct Exact {
    double value;
    double abs_sum;
};
// Products of binary32 values are exact in binary64; Neumaier-compensated sum.
Exact exact_dot(uint64_t n, const float* a, const float* b) {
    double s = 0, c = 0, as = 0;
    for (uint64_t i = 0; i < n; ++i) {
        const double p = double(a[i]) * double(b[i]);
        const double t = s + p;
        c += (std::abs(s) >= std::abs(p)) ? (s - t) + p : (p - t) + s;
        s = t;
        as += std::abs(p);
    }
    return {s + c, as};
}

bool within_bound(double got, const Exact& e, double k) {
    const double bound = gamma_k(k) * e.abs_sum + 1e-300;
    return std::abs(got - e.value) <= bound * (1 + 1e-9);
}

uint64_t ref_filter(uint64_t n, const float* a, float* out, float thr) {
    uint64_t c = 0;
    for (uint64_t i = 0; i < n; ++i) {
        if (a[i] > thr) out[c++] = a[i];
    }
    return c;
}

struct Units {
    Pipeline dot, filt;
    ExecutableUnit dot_u, filt_u, probe_u;
};

std::expected<ExecutableUnit, std::string> load_verified(const Pipeline& P) {
    if (!P.ok()) return std::unexpected(std::format("{} is not VERIFIED", P.path));
    return ExecutableUnit::load(P.kernel.code, P.cert, P.kernel.abi, std::max<uint32_t>(32, P.irc.contract.min_align));
}

volatile float g_sink_f = 0;
volatile uint64_t g_sink_u = 0;

struct Row {
    std::string kernel, impl;
    TimingStats st;
    bool ok = true;
    std::string check;
};

int cmd_bench(const std::filesystem::path& examples) {
    std::println("jot bench  (Stage 0 / Milestone 0.1, target x86_64.avx2_golden_cove)");
    Units U;
    {
        auto d = run_pipeline(examples / "dot_f32.jots");
        if (!d) return std::println("  dot_f32.jots: {}", d.error()), 2;
        auto f = run_pipeline(examples / "filter_gt_f32.jots");
        if (!f) return std::println("  filter_gt_f32.jots: {}", f.error()), 2;
        U.dot = std::move(*d);
        U.filt = std::move(*f);
        for (const Pipeline* P : {&U.dot, &U.filt}) {
            std::println("  [certify] {:<14} {}  code={} B insts={} sha256={}..", P->kernel.unit_name,
                         P->ok() ? "VERIFIED" : "REJECTED", P->cert.code_size, P->cert.inst_count,
                         to_hex(P->cert.sha256_code).substr(0, 16));
            if (!P->ok()) return print_diagnostics(P->cert.diagnostics), 2;
        }
        auto du = load_verified(U.dot);
        if (!du) return std::println("  load dot_f32: {}", du.error()), 2;
        auto fu = load_verified(U.filt);
        if (!fu) return std::println("  load filter_gt_f32: {}", fu.error()), 2;
        U.dot_u = std::move(*du);
        U.filt_u = std::move(*fu);
        // Runtime clock probe: also generated by the untrusted encoder, also TCB-certified.
        const CompiledKernel probe = templates::probe_add_chain();
        const VerificationCertificate pc = verify_machine_code(probe.code);
        if (!pc.verified) return std::println("  probe unit rejected by TCB"), print_diagnostics(pc.diagnostics), 2;
        auto pu = ExecutableUnit::load(probe.code, pc, abi::KernelAbi::ProbeAddChain, 32);
        if (!pu) return std::println("  load probe: {}", pu.error()), 2;
        U.probe_u = std::move(*pu);
        std::println("  [load]    W^X mapped (RW -> RX): dot_f32 @{}  filter_gt_f32 @{}  probe @{}", U.dot_u.address(),
                     U.filt_u.address(), U.probe_u.address());
    }

    auto pin = PcorePinGuard::pin();
    if (!pin) return std::println("  pin: {}", pin.error()), 2;
    std::println("  [pin]     thread pinned to logical CPU {} (P-core, EfficiencyClass={}, SMT={}); hybrid={} P-cores={} E-cores={}",
                 pin->logical_processor(), pin->efficiency_class(), pin->smt() ? "yes" : "no",
                 pin->hybrid() ? "yes" : "no", pin->pcore_count(), pin->ecore_count());
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);

    const CycleTimer timer;
    ThermalSelfMonitor thermal(U.probe_u, timer);
    std::println("  [timer]   lfence;rdtscp overhead={:.0f} ticks  TSC={:.4f} GHz (2x60ms QPC calibration drift {:.4f}%)",
                 timer.overhead(), timer.tsc_ghz(), timer.tsc_ghz_drift() * 100);
    std::println("  [thermal] effective P-core clock (verified add-chain probe) = {:.3f} GHz", thermal.baseline_core_ghz());

    constexpr uint64_t kMaxN = 1u << 20;
    constexpr uint64_t kPad = 64;  // canary floats after every output buffer
    const size_t arena_bytes = (2 * kMaxN + 4 * (kMaxN + kPad)) * sizeof(float) + (2u << 20);
    auto arena = LockedArena::create(arena_bytes);
    if (!arena) return std::println("  arena: {}", arena.error()), 2;
    std::println("  [arena]   {:.1f} MiB pre-faulted + VirtualLock'ed (quota {:.0f} MiB = min(50% avail, avail-2GiB); avail {:.0f} MiB)",
                 double(arena->size()) / (1 << 20), double(arena->quota()) / (1 << 20),
                 double(arena->avail_phys()) / (1 << 20));
    // layout.synthesize: skew each stream's 4 KiB page offset so that loads of A/B never
    // 4K-alias with in-flight stores to an output buffer (identical layout for every impl).
    auto alloc_skewed = [&](uint64_t count, uint64_t skew_bytes) -> float* {
        float* p = arena->alloc<float>(count + skew_bytes / 4);
        return p ? p + skew_bytes / 4 : nullptr;
    };
    float* A = alloc_skewed(kMaxN, 0);
    float* B = alloc_skewed(kMaxN, 1024);
    float* O[4];
    for (int i = 0; i < 4; ++i) O[i] = alloc_skewed(kMaxN + kPad, 2048 + 512 * uint64_t(i));
    if (!A || !B || !O[3]) return std::println("  arena exhausted"), 2;

    // ---------------- correctness sweep (all N in 0..320, special values) ----------------
    {
        size_t checks = 0, fails = 0;
        auto expect = [&](bool cond, const std::string& what) {
            ++checks;
            if (!cond) {
                ++fails;
                if (fails <= 10) std::println("    FAIL: {}", what);
            }
        };
        for (uint64_t i = 0; i < 4096; ++i) {
            A[i] = uniform_pm1();
            B[i] = uniform_pm1();
        }
        // dot: every N in 0..320 plus a few large odd sizes
        std::vector<uint64_t> sizes;
        for (uint64_t n = 0; n <= 320; ++n) sizes.push_back(n);
        for (uint64_t n : {1023ull, 1024ull, 1025ull, 4093ull, 4095ull, 4096ull}) sizes.push_back(n);
        for (uint64_t n : sizes) {
            auto r = ffi_call_dot_f32(U.dot_u, n, A, B);
            expect(r.has_value(), std::format("dot gate N={}", n));
            if (!r) continue;
            const Exact e = exact_dot(n, A, B);
            expect(within_bound(*r, e, double((n + 31) / 32 + 8)), std::format("dot bound N={} got={} exact={}", n, *r, e.value));
            if (n == 0) expect(*r == 0.0f && !std::signbit(*r), "dot N=0 must be +0.0f");
        }
        expect(ffi_call_dot_f32(U.dot_u, 0, nullptr, nullptr).value_or(1.0f) == 0.0f, "dot N=0 with NULL pointers");
        expect(!ffi_call_dot_f32(U.dot_u, 8, A + 1, B).has_value(), "gate rejects misaligned A");
        expect(!ffi_call_dot_f32(U.dot_u, 8, nullptr, B).has_value(), "gate rejects NULL A");
        expect(!ffi_call_dot_f32(U.dot_u, 64, A, A + 32).has_value(), "gate rejects overlapping A/B");
        expect(!ffi_call_dot_f32(U.dot_u, UINT64_MAX / 2, A, B).has_value(), "gate rejects N > UINT64_MAX/4");
        expect(!ffi_call_dot_f32(U.filt_u, 8, A, B).has_value(), "gate rejects ABI mismatch (filter unit as dot)");

        // filter: special values and several thresholds, canaries after out[N]
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        const float sub = std::numeric_limits<float>::denorm_min();
        for (uint64_t i = 0; i < 4096; ++i) {
            const uint64_t r = splitmix64() % 16;
            A[i] = r == 0 ? qnan : r == 1 ? inf : r == 2 ? -inf : r == 3 ? -0.0f : r == 4 ? sub : r == 5 ? -sub : uniform_pm1();
        }
        const float thresholds[] = {0.0f, -0.0f, 0.5f, -inf, inf, qnan, -sub};
        constexpr uint32_t kCanary = 0xDEADBEEF;
        for (uint64_t n : sizes) {
            for (float thr : thresholds) {
                for (uint64_t i = 0; i < n + kPad; ++i) std::memcpy(&O[0][i], &kCanary, 4);
                auto r = ffi_call_filter_gt_f32(U.filt_u, n, A, O[0], thr);
                const uint64_t want = ref_filter(n, A, O[1], thr);
                expect(r.has_value() && *r == want, std::format("filter count N={} thr={}", n, thr));
                if (!r || *r != want) continue;
                expect(std::memcmp(O[0], O[1], want * 4) == 0, std::format("filter values N={} thr={}", n, thr));
                bool canary_ok = true;
                for (uint64_t i = n; i < n + kPad; ++i) canary_ok &= std::memcmp(&O[0][i], &kCanary, 4) == 0;
                expect(canary_ok, std::format("filter wrote past out[N-1] N={} thr={}", n, thr));
            }
        }
        expect(ffi_call_filter_gt_f32(U.filt_u, 0, nullptr, nullptr, 0.0f).value_or(1) == 0, "filter N=0 with NULL");
        expect(!ffi_call_filter_gt_f32(U.filt_u, 64, A, A + 8, 0.0f).has_value(), "gate rejects overlapping A/out");
        expect(!ffi_call_filter_gt_f32(U.filt_u, 8, A, O[0] + 1, 0.0f).has_value(), "gate rejects misaligned out");
        std::println("  [check]   correctness sweep: {}/{} passed (N=0..320 + odd sizes; NaN/Inf/-0/subnormal; canaries; gate rejections)",
                     checks - fails, checks);
        if (fails) return 3;
    }

    // ---------------- benchmarks ----------------------------------------------------------
    struct Size {
        const char* level;
        uint64_t n;
        size_t samples, warmup;
    };
    const Size kSizes[] = {{"L1", 2048, 4001, 50}, {"L2", 65536, 801, 10}, {"L3", 1048576, 151, 3}};
    bool all_ok = true;
    for (const Size& sz : kSizes) {
        const uint64_t n = sz.n;
        for (uint64_t i = 0; i < n; ++i) {
            A[i] = uniform_pm1();
            B[i] = uniform_pm1();
        }
        const float thr = 0.0f;  // ~50% selectivity: worst case for branch prediction
        const auto reading = thermal.sample();
        const double core_per_tsc = reading.core_ghz / timer.tsc_ghz();
        std::println("");
        std::println("== {}  N={}  ({} KiB per array)   core {:.3f} GHz (drift {:+.2f}%), TSC/wall dev {:.3f}%{}", sz.level, n,
                     n * 4 / 1024, reading.core_ghz, -reading.drop * 100, reading.tsc_wall_dev * 100,
                     reading.throttling ? "  ** THROTTLING SUSPECTED **" : "");
        std::println("   {:<14} {:<34} {:>11} {:>11} {:>8} {:>10} {:>9}  {}", "kernel", "implementation", "median ns",
                     "core cyc", "GB/s", "work/cyc", "jot gain", "check");

        // ---- dot: validate each implementation, then time all of them interleaved ----
        const Exact ex = exact_dot(n, A, B);
        std::vector<Row> rows;
        std::vector<std::function<void()>> dot_fns;
        auto dot_row = [&](const char* impl, auto fn, double k) {
            Row r{"dot_f32", impl};
            const float v = fn();
            r.ok = within_bound(v, ex, k);
            r.check = std::format("{} |err|/sum|ab|={:.1e}", r.ok ? "ok" : "FAIL",
                                  std::abs(double(v) - ex.value) / std::max(ex.abs_sum, 1e-300));
            rows.push_back(r);
            dot_fns.push_back([fn] { g_sink_f = fn(); });
        };
        dot_row("jot (TCB-verified, FFI-gated)", [&] { return *ffi_call_dot_f32(U.dot_u, n, A, B); }, double((n + 31) / 32 + 8));
        dot_row("msvc /O2 /arch:AVX2 /fp:precise", [&] { return msvc_dot_precise(n, A, B); }, double(n));
        dot_row("msvc /O2 /arch:AVX2 fast-math", [&] { return msvc_dot_fast(n, A, B); }, double(n));
        const auto dot_st = timer.measure_interleaved(dot_fns, sz.samples, sz.warmup);
        for (size_t j = 0; j < dot_st.size(); ++j) rows[j].st = dot_st[j];

        // ---- filter: validate into private buffers; time with one shared output buffer ----
        const uint64_t want = ref_filter(n, A, O[3], thr);
        std::vector<std::function<void()>> filt_fns;
        auto filt_row = [&](const char* impl, auto fn, float* check_out) {
            Row r{"filter_gt_f32", impl};
            const uint64_t c = fn(check_out);
            r.ok = c == want && std::memcmp(check_out, O[3], want * 4) == 0;
            r.check = std::format("{} cnt={} ({:.1f}% sel)", r.ok ? "ok" : "FAIL", c, 100.0 * double(c) / double(n));
            rows.push_back(r);
            filt_fns.push_back([fn, out = O[0]] { g_sink_u = fn(out); });
        };
        filt_row("jot (TCB-verified, FFI-gated)", [&](float* o) { return *ffi_call_filter_gt_f32(U.filt_u, n, A, o, thr); }, O[0]);
        filt_row("msvc /O2 /arch:AVX2 /fp:precise", [&](float* o) { return msvc_filter_precise(n, A, o, thr); }, O[1]);
        filt_row("msvc /O2 /arch:AVX2 fast-math", [&](float* o) { return msvc_filter_fast(n, A, o, thr); }, O[2]);
        filt_row("msvc branchless scalar (precise)", [&](float* o) { return msvc_filter_branchless(n, A, o, thr); }, O[1]);
        const auto filt_st = timer.measure_interleaved(filt_fns, sz.samples, sz.warmup);
        for (size_t j = 0; j < filt_st.size(); ++j) rows[dot_st.size() + j].st = filt_st[j];

        double jot_ticks = 0;
        for (const Row& r : rows) {
            const bool is_jot = r.impl.starts_with("jot");
            if (is_jot) jot_ticks = r.st.median;
            const double ns = r.st.median / timer.tsc_ghz();
            const double core_cyc = r.st.median * core_per_tsc;
            const bool dot = r.kernel == "dot_f32";
            const double bytes = dot ? 8.0 * double(n) : 4.0 * double(n) + 4.0 * double(want);
            const double work = dot ? 2.0 * double(n) : double(n);  // FLOP (dot) or elements (filter)
            std::println("   {:<14} {:<34} {:>11.1f} {:>11.0f} {:>8.1f} {:>6.2f} {:<3} {:>8}  {}{}", is_jot ? r.kernel : "",
                         r.impl, ns, core_cyc, bytes / ns, work / std::max(core_cyc, 1.0), dot ? "FLP" : "elt",
                         is_jot ? "--" : std::format("{:.2f}x", r.st.median / std::max(jot_ticks, 1.0)), r.check,
                         r.st.migrated ? std::format(" [{} migrated samples dropped]", r.st.migrated) : "");
            all_ok &= r.ok;
        }
    }
    const auto end = thermal.sample();
    std::println("");
    std::println("  [thermal] end: core {:.3f} GHz (drift {:+.2f}% vs start), TSC/wall dev {:.3f}% -> {}", end.core_ghz,
                 -end.drop * 100, end.tsc_wall_dev * 100, end.throttling ? "THROTTLING SUSPECTED" : "stable");
    std::println("  notes: 'jot gain' = baseline median / jot median (>1 means jot is faster); candidates are timed block-interleaved (50 rounds).");
    std::println("         core cycles = TSC ticks x (probe core GHz / TSC GHz); timer overhead subtracted; every call goes through its gate/ABI.");
    std::println("         work/cyc = FLOP per core cycle (dot) or elements per core cycle (filter). Correctness: dot vs exact sum with");
    std::println("         gamma_k*sum|a*b| bound (jot k=ceil(N/32)+8, msvc k=N); filter outputs must be bit-identical to the scalar reference.");
    std::println("RESULT: {}", all_ok ? "ALL CHECKS PASSED" : "CHECK FAILURES");
    return all_ok ? 0 : 3;
}

std::filesystem::path find_examples() {
    namespace fs = std::filesystem;
    if (fs::exists("examples/dot_f32.jots")) return "examples";
    wchar_t buf[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        const fs::path p = fs::path(buf).parent_path().parent_path() / "examples";
        if (fs::exists(p / "dot_f32.jots")) return p;
    }
    return "examples";
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> args(argv + 1, argv + argc);
    try {
        if (args.size() == 2 && args[0] == "verify") return cmd_verify(args[1]);
        if (!args.empty() && args[0] == "bench" && args.size() <= 2) {
            return cmd_bench(args.size() == 2 ? std::filesystem::path(args[1]) : find_examples());
        }
    } catch (const std::exception& e) {
        std::println("fatal: {}", e.what());
        return 4;
    }
    std::println("usage: jot verify <file.jots>");
    std::println("       jot bench [examples-dir]");
    return 1;
}
