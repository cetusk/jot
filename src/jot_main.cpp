// jot_main.cpp -- Stage 0 CLI for Milestone 0.1
//
//   jot verify <file.jots> [--json]   parse -> bijective .jots/.jotb round trip + Merkle
//                            hash -> encode -> Minimal TCB -> certificate + Silicon Provenance Map
//   jot bench [examples-dir] [--json]  compile + certify dot_f32 and every filter_gt_f32 lowering
//                            (v0.1 baseline, C1, A1, v0.1.1 AOT default), pin to a P-core, lock
//                            an arena, validate, and benchmark against MSVC /O2 /arch:AVX2
//                            (/fp:precise, fast-math, branchless) at L1 / L2 / L3 sizes and
//                            10% / 50% / 90% selectivity. --json: one JSON document on stdout.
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

// =====================================================================================
// Minimal JSON emitter (strict RFC 8259 output; non-finite numbers become null)
// =====================================================================================
std::string jstr(std::string_view v) {
    std::string s = "\"";
    for (char c : v) {
        switch (c) {
            case '"': s += "\\\""; break;
            case '\\': s += "\\\\"; break;
            case '\n': s += "\\n"; break;
            case '\r': s += "\\r"; break;
            case '\t': s += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) s += std::format("\\u{:04x}", unsigned(static_cast<unsigned char>(c)));
                else s += c;
        }
    }
    return s + "\"";
}
std::string jnum(double v) { return std::isfinite(v) ? std::format("{}", v) : std::string("null"); }
std::string jnum(uint64_t v) { return std::format("{}", v); }
std::string jnum(int v) { return std::format("{}", v); }
std::string jbool(bool v) { return v ? "true" : "false"; }

struct JObj {
    std::string s = "{";
    JObj& add(std::string_view k, const std::string& v) {
        if (s.size() > 1) s += ',';
        s += jstr(k);
        s += ':';
        s += v;
        return *this;
    }
    std::string str() const { return s + "}"; }
};
struct JArr {
    std::string s = "[";
    JArr& add(const std::string& v) {
        if (s.size() > 1) s += ',';
        s += v;
        return *this;
    }
    std::string str() const { return s + "]"; }
};

std::string diagnostics_json(const std::vector<Diagnostic>& d) {
    JArr a;
    for (const auto& x : d) a.add(JObj().add("code", jstr(x.code)).add("where", jstr(x.where)).add("message", jstr(x.message)).str());
    return a.str();
}

std::string loops_json(const CompiledKernel& k) {
    JArr a;
    if (k.loops.empty()) {
        a.add(JObj().add("name", jstr("hot")).add("offset", jnum(uint64_t(k.hot_loop_offset))).add("bytes", jnum(uint64_t(k.hot_loop_bytes))).str());
    }
    for (const auto& l : k.loops) {
        a.add(JObj().add("name", jstr(l.name)).add("offset", jnum(uint64_t(l.offset))).add("bytes", jnum(uint64_t(l.bytes))).str());
    }
    return a.str();
}

std::string pipeline_json(const Pipeline& P) {
    std::vector<Diagnostic> diags = P.irc.diagnostics;
    if (P.irc.ok) diags.insert(diags.end(), P.cert.diagnostics.begin(), P.cert.diagnostics.end());
    JObj o;
    o.add("schema", jstr("jot.verify/1"))
        .add("unit", jstr(P.kernel.unit_name))
        .add("file", jstr(P.path))
        .add("template", jstr(P.kernel.template_name))
        .add("abi", jstr(abi::abi_name(P.kernel.abi)))
        .add("source_canonical", jbool(P.source_canonical))
        .add("bijective_round_trip", jbool(true))  // run_pipeline fails hard otherwise
        .add("jotb_bytes", jnum(uint64_t(P.jotb.size())))
        .add("ir_merkle_root", jstr(to_hex(P.merkle)))
        .add("tcb_ir", jstr(P.irc.ok ? "VERIFIED" : "REJECTED"))
        .add("sha256_code", jstr(to_hex(P.cert.sha256_code)))
        .add("cert_digest", jstr(to_hex(P.cert.cert_digest)))
        .add("code_size", jnum(P.cert.code_size))
        .add("inst_count", jnum(P.cert.inst_count))
        .add("hot_loop_offset", jnum(uint64_t(P.kernel.hot_loop_offset)))
        .add("hot_loop_bytes", jnum(uint64_t(P.kernel.hot_loop_bytes)))
        .add("hot_loop_aligned_64", jbool(P.kernel.hot_loop_offset % 64 == 0))
        .add("loops", loops_json(P.kernel))
        .add("regime_plan", P.kernel.regime_plan.empty() ? std::string("null") : jstr(P.kernel.regime_plan))
        .add("tcb_x64", jstr(P.cert.verified ? "VERIFIED" : "REJECTED"))
        .add("provenance_count", jnum(uint64_t(P.kernel.provenance.size())))
        .add("provenance_matches_tcb", jbool(P.provenance_ok))
        .add("mnemonic_agreement", jnum(uint64_t(P.mnemonic_agree)))
        .add("diagnostics_count", jnum(uint64_t(diags.size())))
        .add("diagnostics", diagnostics_json(diags))
        .add("verdict", jstr(P.ok() ? "VERIFIED" : "REJECTED"));
    return o.str();
}

int cmd_verify(const std::filesystem::path& path, bool json) {
    if (json) {
        auto P = run_pipeline(path);
        if (!P) {
            std::println("{}", JObj()
                                   .add("schema", jstr("jot.verify/1"))
                                   .add("file", jstr(path.string()))
                                   .add("verdict", jstr("REJECTED"))
                                   .add("error", jstr(P.error()))
                                   .str());
            return 2;
        }
        std::println("{}", pipeline_json(*P));
        return P->ok() ? 0 : 2;
    }
    std::println("jot verify {}", path.string());
    auto P = run_pipeline(path);
    if (!P) {
        std::println("  REJECTED: {}", P.error());
        return 2;
    }
    for (const auto& s : P->steps) std::println("  {}", s);
    if (!P->kernel.regime_plan.empty()) std::println("  [regime]      {}", P->kernel.regime_plan);
    for (const auto& l : P->kernel.loops) {
        std::println("  [loop]        {:<22} @0x{:04x} ({} B, 64B-aligned: {})", l.name, l.offset, l.bytes,
                     l.offset % 64 == 0 ? "yes" : "no");
    }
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
// Human-readable progress goes to stdout normally, and to stderr under --json so that
// stdout carries exactly one JSON document.
bool g_json = false;
template <class... Args>
void say(std::format_string<Args...> f, Args&&... args) {
    std::println(g_json ? stderr : stdout, f, std::forward<Args>(args)...);
}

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

std::expected<ExecutableUnit, std::string> load_verified(const Pipeline& P) {
    if (!P.ok()) return std::unexpected(std::format("{} is not VERIFIED", P.path));
    return ExecutableUnit::load(P.kernel.code, P.cert, P.kernel.abi, std::max<uint32_t>(32, P.irc.contract.min_align));
}

volatile float g_sink_f = 0;
volatile uint64_t g_sink_u = 0;

struct Row {
    std::string kernel, impl, key;
    TimingStats st;
    bool ok = true;
    bool is_default = false;
    bool is_jot = false;
    std::string check;
};

// One TCB-certified filter_gt_f32 lowering.
struct FilterVariant {
    const char* file;
    const char* key;    // stable id for JSON / dashboards
    const char* label;  // table label
    Pipeline P;
    ExecutableUnit u;
    bool is_default = false;
};

std::string cpu_brand() {
    int r[4]{};
    __cpuid(r, int(0x80000000));
    if (static_cast<unsigned>(r[0]) < 0x80000004u) return "unknown";
    char brand[49]{};
    for (int i = 0; i < 3; ++i) {
        __cpuid(r, int(0x80000002u + unsigned(i)));
        std::memcpy(brand + 16 * i, r, 16);
    }
    std::string s(brand);
    while (!s.empty() && s.back() == ' ') s.pop_back();
    while (!s.empty() && s.front() == ' ') s.erase(s.begin());
    return s;
}

std::string timing_json(const Row& r, double tsc_ghz, double core_per_tsc, double bytes, double work) {
    const double ns = r.st.median / tsc_ghz;
    const double core_cyc = r.st.median * core_per_tsc;
    return JObj()
        .add("impl", jstr(r.impl))
        .add("key", jstr(r.key))
        .add("jot", jbool(r.is_jot))
        .add("default", jbool(r.is_default))
        .add("median_ns", jnum(ns))
        .add("min_ns", jnum(r.st.min / tsc_ghz))
        .add("p10_ns", jnum(r.st.p10 / tsc_ghz))
        .add("p90_ns", jnum(r.st.p90 / tsc_ghz))
        .add("median_tsc_ticks", jnum(r.st.median))
        .add("core_cycles", jnum(core_cyc))
        .add("gb_per_s", jnum(bytes / std::max(ns, 1e-9)))
        .add("work_per_cycle", jnum(work / std::max(core_cyc, 1.0)))
        .add("samples", jnum(uint64_t(r.st.samples)))
        .add("migrated", jnum(uint64_t(r.st.migrated)))
        .add("ok", jbool(r.ok))
        .add("check", jstr(r.check))
        .str();
}

int cmd_bench(const std::filesystem::path& examples, bool json) {
    g_json = json;
    say("jot bench  (Stage 0 / Milestone 0.1.1, target x86_64.avx2_golden_cove)");
    Pipeline dot;
    ExecutableUnit dot_u, probe_u;
    FilterVariant F[] = {
        {"filter_gt_f32_v01.jots", "v01", "jot v0.1 baseline (1x masked_tail)", {}, {}, false},
        {"filter_gt_f32_c1.jots", "c1", "jot C1 (2x + AOT out-prefetch)", {}, {}, false},
        {"filter_gt_f32_a1.jots", "a1", "jot A1 (L1D suffix staging)", {}, {}, false},
        {"filter_gt_f32.jots", "default", "jot v0.1.1 default (aot_regime)", {}, {}, true},
    };
    const FilterVariant& def = F[3];
    {
        auto d = run_pipeline(examples / "dot_f32.jots");
        if (!d) return say("  dot_f32.jots: {}", d.error()), 2;
        dot = std::move(*d);
        for (auto& v : F) {
            auto f = run_pipeline(examples / v.file);
            if (!f) return say("  {}: {}", v.file, f.error()), 2;
            v.P = std::move(*f);
        }
        std::vector<const Pipeline*> all{&dot};
        for (auto& v : F) all.push_back(&v.P);
        for (const Pipeline* P : all) {
            say("  [certify] {:<18} {}  code={:>4} B insts={:>3} sha256={}..  template={}", P->kernel.unit_name,
                P->ok() ? "VERIFIED" : "REJECTED", P->cert.code_size, P->cert.inst_count,
                to_hex(P->cert.sha256_code).substr(0, 16), P->kernel.template_name);
            if (!P->ok()) {
                for (const auto& x : P->cert.diagnostics) say("    ! {:<26} {:<14} {}", x.code, x.where, x.message);
                return 2;
            }
        }
        say("  [regime]  default {} = {}", def.P.kernel.template_name, def.P.kernel.regime_plan);
        auto du = load_verified(dot);
        if (!du) return say("  load dot_f32: {}", du.error()), 2;
        dot_u = std::move(*du);
        for (auto& v : F) {
            auto fu = load_verified(v.P);
            if (!fu) return say("  load {}: {}", v.file, fu.error()), 2;
            v.u = std::move(*fu);
        }
        // Runtime clock probe: also generated by the untrusted encoder, also TCB-certified.
        const CompiledKernel probe = templates::probe_add_chain();
        const VerificationCertificate pc = verify_machine_code(probe.code);
        if (!pc.verified) return say("  probe unit rejected by TCB"), 2;
        auto pu = ExecutableUnit::load(probe.code, pc, abi::KernelAbi::ProbeAddChain, 32);
        if (!pu) return say("  load probe: {}", pu.error()), 2;
        probe_u = std::move(*pu);
        say("  [load]    W^X mapped (RW -> RX): dot_f32 + {} filter_gt_f32 lowerings + clock probe", std::size(F));
    }

    auto pin = PcorePinGuard::pin();
    if (!pin) return say("  pin: {}", pin.error()), 2;
    say("  [pin]     thread pinned to logical CPU {} (P-core, EfficiencyClass={}, SMT={}); hybrid={} P-cores={} E-cores={}",
        pin->logical_processor(), pin->efficiency_class(), pin->smt() ? "yes" : "no", pin->hybrid() ? "yes" : "no",
        pin->pcore_count(), pin->ecore_count());
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);

    const CycleTimer timer;
    ThermalSelfMonitor thermal(probe_u, timer);
    say("  [timer]   lfence;rdtscp overhead={:.0f} ticks  TSC={:.4f} GHz (2x60ms QPC calibration drift {:.4f}%)",
        timer.overhead(), timer.tsc_ghz(), timer.tsc_ghz_drift() * 100);
    say("  [thermal] effective P-core clock (verified add-chain probe) = {:.3f} GHz", thermal.baseline_core_ghz());

    constexpr uint64_t kMaxN = 1u << 20;
    constexpr uint64_t kPad = 64;  // canary floats after every output buffer
    const size_t arena_bytes = (2 * kMaxN + 4 * (kMaxN + kPad)) * sizeof(float) + (2u << 20);
    auto arena = LockedArena::create(arena_bytes);
    if (!arena) return say("  arena: {}", arena.error()), 2;
    say("  [arena]   {:.1f} MiB pre-faulted + VirtualLock'ed (quota {:.0f} MiB = min(50% avail, avail-2GiB); avail {:.0f} MiB)",
        double(arena->size()) / (1 << 20), double(arena->quota()) / (1 << 20), double(arena->avail_phys()) / (1 << 20));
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
    if (!A || !B || !O[3]) return say("  arena exhausted"), 2;

    // ---------------- correctness sweep ---------------------------------------------------
    size_t checks = 0, fails = 0;
    {
        auto expect = [&](bool cond, const std::string& what) {
            ++checks;
            if (!cond) {
                ++fails;
                if (fails <= 10) say("    FAIL: {}", what);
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
            auto r = ffi_call_dot_f32(dot_u, n, A, B);
            expect(r.has_value(), std::format("dot gate N={}", n));
            if (!r) continue;
            const Exact e = exact_dot(n, A, B);
            expect(within_bound(*r, e, double((n + 31) / 32 + 8)), std::format("dot bound N={} got={} exact={}", n, *r, e.value));
            if (n == 0) expect(*r == 0.0f && !std::signbit(*r), "dot N=0 must be +0.0f");
        }
        expect(ffi_call_dot_f32(dot_u, 0, nullptr, nullptr).value_or(1.0f) == 0.0f, "dot N=0 with NULL pointers");
        expect(!ffi_call_dot_f32(dot_u, 8, A + 1, B).has_value(), "gate rejects misaligned A");
        expect(!ffi_call_dot_f32(dot_u, 8, nullptr, B).has_value(), "gate rejects NULL A");
        expect(!ffi_call_dot_f32(dot_u, 64, A, A + 32).has_value(), "gate rejects overlapping A/B");
        expect(!ffi_call_dot_f32(dot_u, UINT64_MAX / 2, A, B).has_value(), "gate rejects N > UINT64_MAX/4");
        expect(!ffi_call_dot_f32(def.u, 8, A, B).has_value(), "gate rejects ABI mismatch (filter unit as dot)");

        // filter: special values, several thresholds, every AOT regime boundary, canaries after out[N]
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        const float sub = std::numeric_limits<float>::denorm_min();
        constexpr uint64_t kSweepMax = 196609 + 64;
        for (uint64_t i = 0; i < kSweepMax; ++i) {
            const uint64_t r = splitmix64() % 16;
            A[i] = r == 0 ? qnan : r == 1 ? inf : r == 2 ? -inf : r == 3 ? -0.0f : r == 4 ? sub : r == 5 ? -sub : uniform_pm1();
        }
        for (uint64_t n : {2047ull, 2048ull, 2049ull, 3055ull, 3056ull, 3057ull, 4103ull, 7168ull, 7169ull, 8192ull,
                           65536ull + 13, 196608ull, 196609ull}) {
            sizes.push_back(n);
        }
        const float thresholds[] = {0.0f, -0.0f, 0.5f, -inf, inf, qnan, -sub};
        constexpr uint32_t kCanary = 0xDEADBEEF;
        for (auto& v : F) {
            for (uint64_t n : sizes) {
                for (float thr : thresholds) {
                    for (uint64_t i = 0; i < n + kPad; ++i) std::memcpy(&O[0][i], &kCanary, 4);
                    auto r = ffi_call_filter_gt_f32(v.u, n, A, O[0], thr);
                    const uint64_t want = ref_filter(n, A, O[1], thr);
                    expect(r.has_value() && *r == want, std::format("{} filter count N={} thr={}", v.key, n, thr));
                    if (!r || *r != want) continue;
                    expect(std::memcmp(O[0], O[1], want * 4) == 0, std::format("{} filter values N={} thr={}", v.key, n, thr));
                    bool canary_ok = true;
                    for (uint64_t i = n; i < n + kPad; ++i) canary_ok &= std::memcmp(&O[0][i], &kCanary, 4) == 0;
                    expect(canary_ok, std::format("{} filter wrote past out[N-1] N={} thr={}", v.key, n, thr));
                }
            }
            expect(ffi_call_filter_gt_f32(v.u, 0, nullptr, nullptr, 0.0f).value_or(1) == 0, "filter N=0 with NULL");
            expect(!ffi_call_filter_gt_f32(v.u, 64, A, A + 8, 0.0f).has_value(), "gate rejects overlapping A/out");
            expect(!ffi_call_filter_gt_f32(v.u, 8, A, O[0] + 1, 0.0f).has_value(), "gate rejects misaligned out");
        }
        say("  [check]   correctness sweep: {}/{} passed ({} filter lowerings; N=0..320 + regime boundaries up to 196609; "
            "NaN/Inf/-0/subnormal; canaries; gate rejections)",
            checks - fails, checks, std::size(F));
        if (fails) {
            if (json) {
                std::println("{}", JObj()
                                       .add("schema", jstr("jot.bench/1"))
                                       .add("result", jstr("CHECK FAILURES"))
                                       .add("correctness", JObj()
                                                               .add("checks", jnum(uint64_t(checks)))
                                                               .add("failed", jnum(uint64_t(fails)))
                                                               .str())
                                       .str());
            }
            return 3;
        }
    }

    // ---------------- benchmarks ----------------------------------------------------------
    struct Size {
        const char* level;
        uint64_t n;
        size_t samples, warmup;
    };
    const Size kSizes[] = {{"L1", 2048, 4001, 50}, {"L2", 65536, 801, 10}, {"L3", 1048576, 151, 3}};
    struct Sel {
        double target;
        float thr;  // A ~ U[-1, 1): P(A > thr) = (1 - thr) / 2
    };
    const Sel kSels[] = {{0.5, 0.0f}, {0.1, 0.8f}, {0.9, -0.8f}};
    const auto start_reading = thermal.sample();
    bool all_ok = true;
    JArr levels_json;
    struct Summary {
        std::string level;
        double sel;
        std::vector<std::pair<std::string, double>> ns;
    };
    std::vector<Summary> summary;
    for (const Size& sz : kSizes) {
        const uint64_t n = sz.n;
        for (uint64_t i = 0; i < n; ++i) {
            A[i] = uniform_pm1();
            B[i] = uniform_pm1();
        }
        const auto reading = thermal.sample();
        const double core_per_tsc = reading.core_ghz / timer.tsc_ghz();
        say("");
        say("== {}  N={}  ({} KiB per array)   core {:.3f} GHz (drift {:+.2f}%), TSC/wall dev {:.3f}%{}", sz.level, n,
            n * 4 / 1024, reading.core_ghz, -reading.drop * 100, reading.tsc_wall_dev * 100,
            reading.throttling ? "  ** THROTTLING SUSPECTED **" : "");
        say("   {:<14} {:<38} {:>11} {:>11} {:>8} {:>10} {:>9}  {}", "kernel", "implementation", "median ns", "core cyc",
            "GB/s", "work/cyc", "vs dflt", "check");
        auto print_rows = [&](const std::vector<Row>& rows, double bytes, double work) {
            const double ref_ticks = rows.front().st.median;
            for (const Row& r : rows) {
                const double ns = r.st.median / timer.tsc_ghz();
                const double core_cyc = r.st.median * core_per_tsc;
                const bool is_dot = r.kernel == "dot_f32";
                say("   {:<14} {:<38} {:>11.1f} {:>11.0f} {:>8.1f} {:>6.2f} {:<3} {:>8}  {}{}", &r == &rows.front() ? r.kernel : "",
                    r.impl, ns, core_cyc, bytes / ns, work / std::max(core_cyc, 1.0), is_dot ? "FLP" : "elt",
                    &r == &rows.front() ? std::string("--") : std::format("{:.2f}x", r.st.median / std::max(ref_ticks, 1.0)),
                    r.check, r.st.migrated ? std::format(" [{} migrated samples dropped]", r.st.migrated) : "");
            }
        };

        // ---- dot: validate each implementation, then time all of them interleaved ----
        const Exact ex = exact_dot(n, A, B);
        std::vector<Row> drows;
        std::vector<std::function<void()>> dot_fns;
        auto dot_row = [&](const char* impl, const char* key, bool is_jot, auto fn, double k) {
            Row r{"dot_f32", impl, key};
            r.is_jot = is_jot;
            r.is_default = is_jot;
            const float v = fn();
            r.ok = within_bound(v, ex, k);
            r.check = std::format("{} |err|/sum|ab|={:.1e}", r.ok ? "ok" : "FAIL",
                                  std::abs(double(v) - ex.value) / std::max(ex.abs_sum, 1e-300));
            drows.push_back(r);
            dot_fns.push_back([fn] { g_sink_f = fn(); });
        };
        dot_row("jot (TCB-verified, FFI-gated)", "default", true, [&] { return *ffi_call_dot_f32(dot_u, n, A, B); },
                double((n + 31) / 32 + 8));
        dot_row("msvc /O2 /arch:AVX2 /fp:precise", "msvc_precise", false, [&] { return msvc_dot_precise(n, A, B); }, double(n));
        dot_row("msvc /O2 /arch:AVX2 fast-math", "msvc_fast", false, [&] { return msvc_dot_fast(n, A, B); }, double(n));
        const auto dot_st = timer.measure_interleaved(dot_fns, sz.samples, sz.warmup);
        for (size_t j = 0; j < dot_st.size(); ++j) drows[j].st = dot_st[j];
        const double dot_bytes = 8.0 * double(n), dot_work = 2.0 * double(n);
        print_rows(drows, dot_bytes, dot_work);
        JArr dot_json;
        for (const Row& r : drows) {
            all_ok &= r.ok;
            dot_json.add(timing_json(r, timer.tsc_ghz(), core_per_tsc, dot_bytes, dot_work));
        }

        // ---- filter: per selectivity, validate into private buffers; time with one shared output buffer ----
        JArr filt_json;
        for (const Sel& sel : kSels) {
            const float thr = sel.thr;
            const uint64_t want = ref_filter(n, A, O[3], thr);
            std::vector<Row> frows;
            std::vector<std::function<void()>> filt_fns;
            auto filt_row = [&](const char* impl, const char* key, bool is_jot, bool is_default, auto fn, float* check_out) {
                Row r{"filter_gt_f32", impl, key};
                r.is_jot = is_jot;
                r.is_default = is_default;
                const uint64_t c = fn(check_out);
                r.ok = c == want && std::memcmp(check_out, O[3], want * 4) == 0;
                r.check = std::format("{} cnt={} ({:.1f}% sel)", r.ok ? "ok" : "FAIL", c, 100.0 * double(c) / double(n));
                frows.push_back(r);
                filt_fns.push_back([fn, out = O[0]] { g_sink_u = fn(out); });
            };
            // default first (reference row), then the other lowerings, then MSVC.
            filt_row(def.label, def.key, true, true, [&](float* o) { return *ffi_call_filter_gt_f32(def.u, n, A, o, thr); }, O[0]);
            for (auto& v : F) {
                if (&v == &def) continue;
                filt_row(v.label, v.key, true, false,
                         [&, u = &v.u](float* o) { return *ffi_call_filter_gt_f32(*u, n, A, o, thr); }, O[0]);
            }
            filt_row("msvc /O2 /arch:AVX2 /fp:precise", "msvc_precise", false, false,
                     [&](float* o) { return msvc_filter_precise(n, A, o, thr); }, O[1]);
            filt_row("msvc /O2 /arch:AVX2 fast-math", "msvc_fast", false, false,
                     [&](float* o) { return msvc_filter_fast(n, A, o, thr); }, O[2]);
            filt_row("msvc branchless scalar (precise)", "msvc_branchless", false, false,
                     [&](float* o) { return msvc_filter_branchless(n, A, o, thr); }, O[1]);
            const auto filt_st = timer.measure_interleaved(filt_fns, sz.samples, sz.warmup);
            for (size_t j = 0; j < filt_st.size(); ++j) frows[j].st = filt_st[j];
            say("   -- filter_gt_f32 @ {:.0f}% selectivity (thr={})", sel.target * 100, thr);
            const double fbytes = 4.0 * double(n) + 4.0 * double(want), fwork = double(n);
            print_rows(frows, fbytes, fwork);
            JArr rows_json;
            Summary sm{sz.level, sel.target, {}};
            for (const Row& r : frows) {
                all_ok &= r.ok;
                rows_json.add(timing_json(r, timer.tsc_ghz(), core_per_tsc, fbytes, fwork));
                sm.ns.emplace_back(r.key, r.st.median / timer.tsc_ghz());
            }
            summary.push_back(std::move(sm));
            filt_json.add(JObj()
                              .add("selectivity_target", jnum(sel.target))
                              .add("threshold", jnum(double(thr)))
                              .add("count", jnum(want))
                              .add("selectivity", jnum(double(want) / double(n)))
                              .add("rows", rows_json.str())
                              .str());
        }
        levels_json.add(JObj()
                            .add("level", jstr(sz.level))
                            .add("n", jnum(n))
                            .add("kib_per_array", jnum(n * 4 / 1024))
                            .add("samples", jnum(uint64_t(sz.samples)))
                            .add("core_ghz", jnum(reading.core_ghz))
                            .add("core_drift", jnum(-reading.drop))
                            .add("tsc_wall_dev", jnum(reading.tsc_wall_dev))
                            .add("throttling", jbool(reading.throttling))
                            .add("dot_f32", dot_json.str())
                            .add("filter_gt_f32", filt_json.str())
                            .str());
    }
    const auto end = thermal.sample();
    say("");
    say("  [thermal] end: core {:.3f} GHz (drift {:+.2f}% vs start), TSC/wall dev {:.3f}% -> {}", end.core_ghz, -end.drop * 100,
        end.tsc_wall_dev * 100, end.throttling ? "THROTTLING SUSPECTED" : "stable");
    say("");
    say("  filter_gt_f32 bake-off (median ns; lower is better):");
    say("   {:<4} {:>5}  {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}", "lvl", "sel", "v01", "c1", "a1", "default",
        "msvc_prec", "msvc_fast", "msvc_brls");
    for (const Summary& s : summary) {
        auto get = [&](std::string_view k) {
            for (const auto& [key, ns] : s.ns) {
                if (key == k) return ns;
            }
            return 0.0;
        };
        say("   {:<4} {:>4.0f}%  {:>10.1f} {:>10.1f} {:>10.1f} {:>10.1f} {:>10.1f} {:>10.1f} {:>10.1f}", s.level, s.sel * 100,
            get("v01"), get("c1"), get("a1"), get("default"), get("msvc_precise"), get("msvc_fast"), get("msvc_branchless"));
    }
    say("  notes: 'vs dflt' = row median / reference (first) row median (>1 means the reference is faster); candidates are");
    say("         timed block-interleaved (50 rounds). core cycles = TSC ticks x (probe core GHz / TSC GHz); timer overhead");
    say("         subtracted; every call goes through its gate/ABI. work/cyc = FLOP per core cycle (dot) or elements per core");
    say("         cycle (filter). Correctness: dot vs exact sum with gamma_k*sum|a*b| bound (jot k=ceil(N/32)+8, msvc k=N);");
    say("         filter outputs must be bit-identical to the scalar reference.");
    say("RESULT: {}", all_ok ? "ALL CHECKS PASSED" : "CHECK FAILURES");

    if (json) {
        JArr units;
        auto unit_json = [&](const Pipeline& P, std::string_view key, std::string_view role, std::string_view label) {
            return JObj()
                .add("key", jstr(key))
                .add("role", jstr(role))
                .add("label", jstr(label))
                .add("unit", jstr(P.kernel.unit_name))
                .add("file", jstr(P.path))
                .add("template", jstr(P.kernel.template_name))
                .add("verdict", jstr(P.ok() ? "VERIFIED" : "REJECTED"))
                .add("code_size", jnum(P.cert.code_size))
                .add("inst_count", jnum(P.cert.inst_count))
                .add("sha256_code", jstr(to_hex(P.cert.sha256_code)))
                .add("cert_digest", jstr(to_hex(P.cert.cert_digest)))
                .add("ir_merkle_root", jstr(to_hex(P.merkle)))
                .add("hot_loop_offset", jnum(uint64_t(P.kernel.hot_loop_offset)))
                .add("hot_loop_bytes", jnum(uint64_t(P.kernel.hot_loop_bytes)))
                .add("loops", loops_json(P.kernel))
                .add("regime_plan", P.kernel.regime_plan.empty() ? std::string("null") : jstr(P.kernel.regime_plan))
                .str();
        };
        units.add(unit_json(dot, "dot_f32", "default", "jot dot_f32"));
        for (const auto& v : F) {
            const std::string_view role = v.is_default ? "default" : std::string_view(v.key) == "v01" ? "baseline" : "candidate";
            units.add(unit_json(v.P, v.key, role, v.label));
        }
        JObj doc;
        doc.add("schema", jstr("jot.bench/1"))
            .add("tool", jstr("jot bench"))
            .add("milestone", jstr("0.1.1"))
            .add("target", jstr(kHostSiliconTarget))
            .add("host", JObj()
                             .add("cpu_brand", jstr(cpu_brand()))
                             .add("logical_cpu", jnum(pin->logical_processor()))
                             .add("efficiency_class", jnum(pin->efficiency_class()))
                             .add("smt", jbool(pin->smt()))
                             .add("hybrid", jbool(pin->hybrid()))
                             .add("pcores", jnum(pin->pcore_count()))
                             .add("ecores", jnum(pin->ecore_count()))
                             .str())
            .add("timer", JObj()
                              .add("method", jstr("lfence;rdtscp, overhead-subtracted, migration-checked, block-interleaved"))
                              .add("overhead_ticks", jnum(timer.overhead()))
                              .add("tsc_ghz", jnum(timer.tsc_ghz()))
                              .add("tsc_calibration_drift", jnum(timer.tsc_ghz_drift()))
                              .add("interleave_rounds", jnum(50))
                              .str())
            .add("arena", JObj()
                              .add("bytes", jnum(uint64_t(arena->size())))
                              .add("locked", jbool(arena->locked()))
                              .add("quota_bytes", jnum(arena->quota()))
                              .add("avail_phys_bytes", jnum(arena->avail_phys()))
                              .str())
            .add("thermal", JObj()
                                .add("baseline_core_ghz", jnum(thermal.baseline_core_ghz()))
                                .add("start_core_ghz", jnum(start_reading.core_ghz))
                                .add("end_core_ghz", jnum(end.core_ghz))
                                .add("end_drift", jnum(-end.drop))
                                .add("end_tsc_wall_dev", jnum(end.tsc_wall_dev))
                                .add("throttling", jbool(end.throttling))
                                .str())
            .add("correctness", JObj()
                                    .add("checks", jnum(uint64_t(checks)))
                                    .add("passed", jnum(uint64_t(checks - fails)))
                                    .add("failed", jnum(uint64_t(fails)))
                                    .add("filter_lowerings", jnum(uint64_t(std::size(F))))
                                    .str())
            .add("default_filter", JObj()
                                       .add("template", jstr(def.P.kernel.template_name))
                                       .add("regime_plan", jstr(def.P.kernel.regime_plan))
                                       .str())
            .add("units", units.str())
            .add("levels", levels_json.str())
            .add("result", jstr(all_ok ? "ALL CHECKS PASSED" : "CHECK FAILURES"));
        std::println("{}", doc.str());
    }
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
    std::vector<std::string> args(argv + 1, argv + argc);
    const bool json = std::erase(args, std::string("--json")) > 0;
    try {
        if (args.size() == 2 && args[0] == "verify") return cmd_verify(args[1], json);
        if (!args.empty() && args[0] == "bench" && args.size() <= 2) {
            return cmd_bench(args.size() == 2 ? std::filesystem::path(args[1]) : find_examples(), json);
        }
    } catch (const std::exception& e) {
        if (json) std::println("{}", JObj().add("result", jstr("FATAL")).add("error", jstr(e.what())).str());
        else std::println("fatal: {}", e.what());
        return 4;
    }
    std::println("usage: jot verify <file.jots> [--json]");
    std::println("       jot bench [examples-dir] [--json]");
    return 1;
}
