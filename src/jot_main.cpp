// jot_main.cpp -- Stage 0 CLI for Milestone 0.1
//
//   jot verify <file.jots> [--json] [--cache-dir <dir>] [--no-cache]
//                            parse -> bijective .jots/.jotb round trip + Merkle hash -> encode ->
//                            Minimal TCB -> certificate + Silicon Provenance Map -> 3-tier hybrid
//                            verifier (tier1.algebra / tier2.smt / tier3.loop, Phase 1 Slice 1B),
//                            memoised in the size-capped LRU Merkle proof cache (.jot-cache).
//   jot bench [examples-dir] [--json]  compile + certify dot_f32 and every filter_gt_f32 lowering
//                            (v0.1 baseline, C1, A1, v0.1.1 AOT default), pin to a P-core, lock
//                            an arena, validate, and benchmark against MSVC /O2 /arch:AVX2
//                            (/fp:precise, fast-math, branchless) at L1 / L2 / L3 sizes and
//                            10% / 50% / 90% selectivity. --json: one JSON document on stdout.
//                            Phase 1 (Slice 1A): the template-free `uop.lower(wave_ssa)` units
//                            axpy_f32 / clamp_sum_f32 / wave_dot_f32 (dense, L1 / L2 / L3) and
//                            spmv_csr_f32 over SealedCsrMatrix (banded L1 / L2 / L3 + random L2,
//                            16 / 32 / 64 nnz/row, every row checked) -> JSON key "wave".
//                            Phase 1.2 (Slice 1.2B): gemm_micro_6x16_f32 certified + hybrid-verified
//                            (10/10 units), live silicon probe ("silicon_probe"), port-model
//                            superoptimizer with live validation ("superopt"), and gemm_f32 vs three
//                            MSVC baselines over 5 shapes with every element checked ("gemm").
//   jot probe [--json]       Live Silicon Physics Auto-Prober on a pinned P-core: CPUID topology /
//                            caches / ISA, verified FMA latency / throughput / load-bandwidth probes,
//                            derived GEMM blocking (mc, kc, nc).
#include "jot_cache.hpp"
#include "jot_hybrid_verify.hpp"
#include "jot_ir.hpp"
#include "jot_runtime_win64.hpp"
#include "jot_silicon_probe.hpp"
#include "jot_superopt.hpp"
#include "jot_tcb.hpp"
#include "jot_x64_encoder.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <limits>
#include <map>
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
// Phase 1 baselines (same source shape as the @wave SSA they are compared against).
__declspec(noinline) static void msvc_axpy_precise(uint64_t n, const float* __restrict x, float* __restrict y, float a) {
    for (uint64_t i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}
__declspec(noinline) static float msvc_clamp_sum_precise(uint64_t n, const float* __restrict a, float lo, float hi) {
    float s = 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        const float m = lo > a[i] ? lo : a[i];
        s += hi < m ? hi : m;
    }
    return s;
}
__declspec(noinline) static void msvc_spmv_precise(uint64_t nrows, const uint32_t* __restrict rp, const uint32_t* __restrict ci,
                                                   const float* __restrict v, const float* __restrict x, float* __restrict y) {
    for (uint64_t r = 0; r < nrows; ++r) {
        float s = 0.0f;
        for (uint32_t k = rp[r]; k < rp[r + 1]; ++k) s += v[k] * x[ci[k]];
        y[r] = s;
    }
}
// Phase 1.2 baselines: C = alpha * A * B + beta * C, row-major, lda = K, ldb = ldc = N, ikj order
// (the inner j loop is a unit-stride saxpy the auto-vectorizer handles without reassociation).
__declspec(noinline) static void msvc_gemm_precise(size_t M, size_t N, size_t K, float alpha, const float* __restrict A,
                                                   const float* __restrict B, float beta, float* __restrict C) {
    for (size_t i = 0; i < M; ++i) {
        float* __restrict c = C + i * N;
        if (beta == 0.0f) {
            for (size_t j = 0; j < N; ++j) c[j] = 0.0f;
        } else {
            for (size_t j = 0; j < N; ++j) c[j] *= beta;
        }
        for (size_t k = 0; k < K; ++k) {
            const float a = alpha * A[i * K + k];
            const float* __restrict b = B + k * N;
            for (size_t j = 0; j < N; ++j) c[j] += a * b[j];
        }
    }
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
__declspec(noinline) static void msvc_axpy_fast(uint64_t n, const float* __restrict x, float* __restrict y, float a) {
    for (uint64_t i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}
__declspec(noinline) static float msvc_clamp_sum_fast(uint64_t n, const float* __restrict a, float lo, float hi) {
    float s = 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        const float m = lo > a[i] ? lo : a[i];
        s += hi < m ? hi : m;
    }
    return s;
}
__declspec(noinline) static void msvc_spmv_fast(uint64_t nrows, const uint32_t* __restrict rp, const uint32_t* __restrict ci,
                                                const float* __restrict v, const float* __restrict x, float* __restrict y) {
    for (uint64_t r = 0; r < nrows; ++r) {
        float s = 0.0f;
        for (uint32_t k = rp[r]; k < rp[r + 1]; ++k) s += v[k] * x[ci[k]];
        y[r] = s;
    }
}
__declspec(noinline) static void msvc_gemm_fast(size_t M, size_t N, size_t K, float alpha, const float* __restrict A,
                                                const float* __restrict B, float beta, float* __restrict C) {
    for (size_t i = 0; i < M; ++i) {
        float* __restrict c = C + i * N;
        if (beta == 0.0f) {
            for (size_t j = 0; j < N; ++j) c[j] = 0.0f;
        } else {
            for (size_t j = 0; j < N; ++j) c[j] *= beta;
        }
        for (size_t k = 0; k < K; ++k) {
            const float a = alpha * A[i * K + k];
            const float* __restrict b = B + k * N;
            for (size_t j = 0; j < N; ++j) c[j] += a * b[j];
        }
    }
}
// 64 x 64 x 64 cache-blocked ikj (each 64 x 64 B block is reused across 64 rows of A / C). The
// tile is a separate function: MSVC's auto-vectorizer gives up on the full 6-deep nest (C5002,
// reason 1204) but vectorizes this 3-deep ikj tile exactly like msvc_gemm_fast's inner loop.
__declspec(noinline) static void msvc_gemm_tile_fast(size_t ib, size_t kb, size_t jb, float alpha, const float* __restrict A,
                                                     size_t lda, const float* __restrict B, size_t ldb, float* __restrict C,
                                                     size_t ldc) {
    for (size_t i = 0; i < ib; ++i) {
        float* __restrict c = C + i * ldc;
        for (size_t k = 0; k < kb; ++k) {
            const float a = alpha * A[i * lda + k];
            const float* __restrict b = B + k * ldb;
            for (size_t j = 0; j < jb; ++j) c[j] += a * b[j];
        }
    }
}
__declspec(noinline) static void msvc_gemm_blocked_fast(size_t M, size_t N, size_t K, float alpha, const float* __restrict A,
                                                        const float* __restrict B, float beta, float* __restrict C) {
    constexpr size_t kBlk = 64;
    for (size_t i = 0; i < M; ++i) {
        float* __restrict c = C + i * N;
        if (beta == 0.0f) {
            for (size_t j = 0; j < N; ++j) c[j] = 0.0f;
        } else {
            for (size_t j = 0; j < N; ++j) c[j] *= beta;
        }
    }
    for (size_t i0 = 0; i0 < M; i0 += kBlk) {
        const size_t ib = i0 + kBlk < M ? kBlk : M - i0;
        for (size_t k0 = 0; k0 < K; k0 += kBlk) {
            const size_t kb = k0 + kBlk < K ? kBlk : K - k0;
            for (size_t j0 = 0; j0 < N; j0 += kBlk) {
                const size_t jb = j0 + kBlk < N ? kBlk : N - j0;
                msvc_gemm_tile_fast(ib, kb, jb, alpha, A + i0 * K + k0, K, B + k0 * N + j0, N, C + i0 * N + j0, N);
            }
        }
    }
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

std::string tier_json(const TierReport& t) {
    JArr proofs;
    for (const auto& p : t.proofs) proofs.add(jstr(p));
    return JObj()
        .add("name", jstr(t.name))
        .add("verdict", jstr(t.pass ? "VERIFIED" : "REJECTED"))
        .add("elapsed_us", jnum(t.elapsed_us))
        .add("obligations", jnum(t.obligations))
        .add("summary", jstr(t.summary))
        .add("proofs", proofs.str())
        .add("diagnostics", diagnostics_json(t.diagnostics))
        .str();
}

std::string hybrid_json(const HybridVerifyReport& h) {
    return JObj()
        .add("schema", jstr(kHybridVerifierSchema))
        .add("tier1", tier_json(h.tier1))
        .add("tier2", tier_json(h.tier2))
        .add("tier3", tier_json(h.tier3))
        .add("elapsed_us", jnum(h.elapsed_us))
        .add("verdict", jstr(h.verdict()))
        .str();
}

// Result of the hybrid verifier for one unit, possibly served by the proof cache.
struct HybridRun {
    HybridVerifyReport rep;
    bool cache_enabled = false;
    bool hit = false;
    bool stored = false;
    bool corrupt_evicted = false;  // a cached entry failed the zero-trust re-check and was evicted
    uint64_t evictions = 0;
    Digest key{};
    uint64_t entry_bytes = 0;
    uint64_t cache_bytes = 0;
    uint64_t cache_entries = 0;
    std::string cache_dir;
};

struct CacheOptions {
    bool enabled = true;
    std::filesystem::path dir = std::filesystem::path(kProofCacheDefaultDir);
    uint64_t max_bytes = kProofCacheDefaultMaxBytes;
};

HybridRun run_hybrid(const Pipeline& P, const CacheOptions& opt) {
    HybridRun h;
    h.key = ProofCache::cache_key(P.merkle);
    if (!opt.enabled || !P.ok()) {
        h.rep = verify_hybrid(P.ir, P.kernel.code, P.cert);
        return h;
    }
    ProofCache cache(opt.dir, opt.max_bytes);
    h.cache_enabled = true;
    h.cache_dir = cache.dir().string();
    auto e = cache.get(h.key, P.merkle);
    h.corrupt_evicted = cache.stats().corrupt_evictions > 0;
    // Frame-mode binding: the cache re-derives its certificate under the frame policy the blob
    // itself claims. Re-certify the cached bytes against THIS IR (certify_unit: IR contract incl.
    // abi.spill_frame, register / mutability binding) so a spill-frame blob can never stand in for
    // a leaf IR unit (or vice versa), even if every digest inside the blob is self-consistent.
    const bool cert_bound = e && [&] {
        const VerificationCertificate fresh = certify_unit(P.ir, e->code);
        return fresh.verified && fresh.cert_digest == e->cert.cert_digest;
    }();
    if (e && cert_bound && e->code == P.kernel.code && e->cert.cert_digest == P.cert.cert_digest) {
        h.hit = true;
        h.rep = std::move(e->hybrid);
    } else {
        h.rep = verify_hybrid(P.ir, P.kernel.code, P.cert);
        if (h.rep.verified) {
            CacheEntry ce;
            ce.ir_root = P.merkle;
            ce.unit_name = P.kernel.unit_name;
            ce.template_name = P.kernel.template_name;
            ce.abi = uint32_t(P.kernel.abi);
            ce.code = P.kernel.code;
            ce.cert = P.cert;
            ce.hybrid = h.rep;
            for (const auto& pe : P.kernel.provenance) ce.provenance.push_back({pe.pc_offset, pe.layer2_op, pe.layer0_axiom, pe.asm_desc});
            h.stored = cache.put(std::move(ce));
        }
    }
    for (const auto& r : cache.records()) {
        if (r.key == h.key) h.entry_bytes = r.blob_size;
    }
    h.evictions = cache.stats().evictions;
    h.cache_bytes = cache.total_bytes();
    h.cache_entries = cache.size();
    return h;
}

std::string cache_json(const HybridRun& h) {
    return JObj()
        .add("enabled", jbool(h.cache_enabled))
        .add("hit", jbool(h.hit))
        .add("key", jstr(to_hex(h.key)))
        .add("bytes", jnum(h.entry_bytes))
        .add("stored", jbool(h.hit || h.stored))
        .add("corrupt_evicted", jbool(h.corrupt_evicted))
        .add("evictions", jnum(h.evictions))
        .add("dir", h.cache_enabled ? jstr(h.cache_dir) : std::string("null"))
        .add("total_bytes", jnum(h.cache_bytes))
        .add("entries", jnum(h.cache_entries))
        .str();
}

std::string pipeline_json(const Pipeline& P, const HybridRun* H = nullptr) {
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
        .add("diagnostics", diagnostics_json(diags));
    if (H) o.add("hybrid_verify", hybrid_json(H->rep)).add("cache", cache_json(*H));
    o.add("verdict", jstr(P.ok() && (!H || H->rep.verified) ? "VERIFIED" : "REJECTED"));
    return o.str();
}

void print_tier(std::string_view tag, const TierReport& t, bool cached) {
    std::println("  {:<14} {}  {}  ({:.1f} us{})", tag, t.pass ? "VERIFIED" : "REJECTED", t.summary, t.elapsed_us,
                 cached ? ", cached proof" : "");
    for (const auto& p : t.proofs) std::println("      - {}", p);
    if (!t.diagnostics.empty()) print_diagnostics(t.diagnostics);
}

int cmd_verify(const std::filesystem::path& path, bool json, const CacheOptions& copt) {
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
        const HybridRun H = run_hybrid(*P, copt);
        std::println("{}", pipeline_json(*P, &H));
        return P->ok() && H.rep.verified ? 0 : 2;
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
    std::println("Hybrid Verification  ({})", kHybridVerifierSchema);
    const HybridRun H = run_hybrid(*P, copt);
    print_tier("[tier1.algebra]", H.rep.tier1, H.hit);
    print_tier("[tier2.smt]", H.rep.tier2, H.hit);
    print_tier("[tier3.loop]", H.rep.tier3, H.hit);
    std::println("  {:<14} {}  tiers 1/2/3 in {:.1f} us", "[hybrid]", H.rep.verdict(), H.rep.elapsed_us);
    if (!H.cache_enabled) {
        std::println("  {:<14} DISABLED{}", "[cache]", P->ok() ? "  (--no-cache)" : "  (TCB rejected the unit)");
    } else {
        std::println("  {:<14} {}  key={}  entry={} B  {}  ({} entries, {} B in {})", "[cache]", H.hit ? "HIT" : "MISS",
                     to_hex(H.key).substr(0, 16), H.entry_bytes,
                     H.hit ? "zero-trust re-check OK (blob SHA-256, sha256(code), TCB re-run, certify_unit IR re-bind, cert digest)"
                           : std::format("{}{}{}", H.corrupt_evicted ? "corrupt entry evicted, re-verified, " : "",
                                         H.stored ? "stored" : (H.rep.verified ? "not stored (quota)" : "not stored (REJECTED)"),
                                         H.evictions ? std::format(", {} LRU eviction(s)", H.evictions) : ""),
                     H.cache_entries, H.cache_bytes, H.cache_dir);
    }
    const bool ok = P->ok() && H.rep.verified;
    std::println("");
    std::println("RESULT: {}  ({})", ok ? "VERIFIED" : "REJECTED", P->kernel.unit_name);
    return ok ? 0 : 2;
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

// One template-free `uop.lower(wave_ssa)` unit (Phase 1, Slice 1A).
struct WaveUnit {
    const char* file;
    const char* key;
    abi::KernelAbi want;
    Pipeline P;
    ExecutableUnit u;
};

uint32_t fbits(float f) { return std::bit_cast<uint32_t>(f); }

float clamp_ref(float a, float lo, float hi) {  // fmin(hi, fmax(lo, a)) with x86 operand order
    const float m = lo > a ? lo : a;
    return hi < m ? hi : m;
}

Exact exact_clamp_sum(uint64_t n, const float* a, float lo, float hi) {
    double s = 0, c = 0, as = 0;
    for (uint64_t i = 0; i < n; ++i) {
        const double p = clamp_ref(a[i], lo, hi);
        const double t = s + p;
        c += (std::abs(s) >= std::abs(p)) ? (s - t) + p : (p - t) + s;
        s = t;
        as += std::abs(p);
    }
    return {s + c, as};
}

// Host-side CSR source (what a caller hands to SealedCsrMatrix::seal).
struct CsrHost {
    uint64_t nrows = 0, ncols = 0;
    std::vector<uint32_t> rp, ci;
    std::vector<float> v;
};

// Jittered row lengths: avg/2 + U[0, avg] (mean avg), ~1/64 empty rows. banded: contiguous
// columns around the diagonal; otherwise uniformly random (sorted) columns.
CsrHost make_csr(uint64_t nrows, uint64_t ncols, uint32_t avg, bool banded) {
    CsrHost h;
    h.nrows = nrows;
    h.ncols = ncols;
    h.rp.reserve(nrows + 1);
    h.rp.push_back(0);
    std::vector<uint32_t> cols;
    for (uint64_t r = 0; r < nrows; ++r) {
        uint64_t len = avg / 2 + splitmix64() % (uint64_t(avg) + 1);
        if (splitmix64() % 64 == 0) len = 0;
        len = std::min(len, ncols);
        cols.clear();
        if (banded) {
            const uint64_t center = r * ncols / std::max<uint64_t>(nrows, 1);
            const uint64_t lo = center > len / 2 ? center - len / 2 : 0;
            const uint64_t start = std::min(lo, ncols - len);
            for (uint64_t j = 0; j < len; ++j) cols.push_back(uint32_t(start + j));
        } else {
            for (uint64_t j = 0; j < len; ++j) cols.push_back(uint32_t(splitmix64() % ncols));
            std::sort(cols.begin(), cols.end());
        }
        for (uint32_t c : cols) {
            h.ci.push_back(c);
            h.v.push_back(uniform_pm1());
        }
        h.rp.push_back(uint32_t(h.ci.size()));
    }
    return h;
}

Exact exact_row(const SealedCsrMatrix& M, const float* x, uint64_t r) {
    double s = 0, c = 0, as = 0;
    for (uint32_t k = M.row_ptr()[r]; k < M.row_ptr()[r + 1]; ++k) {
        const double p = double(M.val()[k]) * double(x[M.col_idx()[k]]);
        const double t = s + p;
        c += (std::abs(s) >= std::abs(p)) ? (s - t) + p : (p - t) + s;
        s = t;
        as += std::abs(p);
    }
    return {s + c, as};
}

// Every row of y must meet its own condition-scaled bound gamma_k(row) * sum|v*x|.
// jot: k = ceil(len/8) + 8 (8 lane partial sums, masked tail, 3-level tree); msvc: k = len.
struct RowCheck {
    uint64_t rows = 0, failed = 0;
    double worst = 0;  // max |err| / sum|v*x| over rows
};
RowCheck check_spmv_rows(const SealedCsrMatrix& M, const float* x, const float* y, bool jot_bound) {
    RowCheck rc;
    for (uint64_t r = 0; r < M.nrows(); ++r) {
        const uint64_t len = M.row_ptr()[r + 1] - M.row_ptr()[r];
        const Exact e = exact_row(M, x, r);
        const double k = jot_bound ? double((len + 7) / 8 + 8) : double(std::max<uint64_t>(len, 1));
        ++rc.rows;
        if (!within_bound(double(y[r]), e, k)) ++rc.failed;
        if (e.abs_sum > 0) rc.worst = std::max(rc.worst, std::abs(double(y[r]) - e.value) / e.abs_sum);
    }
    return rc;
}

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

std::string hybrid_brief_json(const HybridVerifyReport& h) {
    auto tier = [](const TierReport& t) {
        return JObj()
            .add("verdict", jstr(t.pass ? "VERIFIED" : "REJECTED"))
            .add("elapsed_us", jnum(t.elapsed_us))
            .add("obligations", jnum(t.obligations))
            .add("summary", jstr(t.summary))
            .str();
    };
    return JObj()
        .add("tier1", tier(h.tier1))
        .add("tier2", tier(h.tier2))
        .add("tier3", tier(h.tier3))
        .add("elapsed_us", jnum(h.elapsed_us))
        .add("verdict", jstr(h.verdict()))
        .str();
}

std::string hybrid_summary_json(const std::map<const Pipeline*, HybridVerifyReport>& m) {
    uint64_t verified = 0, ob[3]{};
    double us[3]{}, total = 0;
    for (const auto& [p, h] : m) {
        verified += h.verified ? 1 : 0;
        const TierReport* t[3] = {&h.tier1, &h.tier2, &h.tier3};
        for (int i = 0; i < 3; ++i) {
            us[i] += t[i]->elapsed_us;
            ob[i] += t[i]->obligations;
        }
        total += h.elapsed_us;
    }
    auto tier = [&](int i) { return JObj().add("total_us", jnum(us[i])).add("obligations", jnum(ob[i])).str(); };
    return JObj()
        .add("schema", jstr(kHybridVerifierSchema))
        .add("units", jnum(uint64_t(m.size())))
        .add("verified", jnum(verified))
        .add("tier1", tier(0))
        .add("tier2", tier(1))
        .add("tier3", tier(2))
        .add("total_us", jnum(total))
        .add("verdict", jstr(verified == m.size() ? "VERIFIED" : "REJECTED"))
        .str();
}

// =====================================================================================
// Phase 1.2: silicon probe + superoptimizer telemetry
// =====================================================================================
std::string schedule_json(const abi::GemmSchedule& s) {
    return JObj()
        .add("k_unroll", jnum(int(s.k_unroll)))
        .add("a_bcast_regs", jnum(int(s.a_bcast_regs)))
        .add("issue_order", jnum(int(s.issue_order)))
        .add("hoist_b_loads", jbool(s.hoist_b_loads))
        .add("prefetch_a_bytes", jnum(int(s.prefetch_a_bytes)))
        .add("prefetch_b_bytes", jnum(int(s.prefetch_b_bytes)))
        .add("predicted_cyc_per_k", jnum(s.predicted_cyc_per_k))
        .add("predicted_flop_per_cyc", jnum(s.predicted_flop_per_cyc))
        .str();
}

std::string profile_json(const SiliconPhysicsProfile& p) {
    JArr sweep;
    for (const auto& pt : p.load_bw_sweep) {
        sweep.add(JObj().add("bytes", jnum(pt.bytes)).add("bytes_per_cyc", jnum(pt.bytes_per_cyc)).add("gb_per_s", jnum(pt.gb_per_s)).str());
    }
    JArr probes;
    for (const auto& u : p.probe_units) {
        probes.add(JObj()
                       .add("name", jstr(u.name))
                       .add("code_bytes", jnum(u.code_bytes))
                       .add("inst_count", jnum(u.inst_count))
                       .add("spill_frame", jbool(u.spill_frame))
                       .add("verdict", jstr(u.verified ? "VERIFIED" : "REJECTED"))
                       .add("sha256_code", jstr(u.sha256_code))
                       .str());
    }
    return JObj()
        .add("schema", jstr("jot.silicon_probe/1"))
        .add("vendor", jstr(p.vendor))
        .add("brand", jstr(p.brand))
        .add("p_cores", jnum(p.p_cores))
        .add("e_cores", jnum(p.e_cores))
        .add("logical_cpus", jnum(p.logical_cpus))
        .add("hybrid", jbool(p.hybrid))
        .add("pinned_cpu", jnum(p.pinned_cpu))
        .add("pinned_efficiency_class", jnum(p.pinned_efficiency_class))
        .add("cache_leaf", jstr(p.cache_leaf))
        .add("l1d_bytes", jnum(p.l1d_bytes))
        .add("l2_bytes", jnum(p.l2_bytes))
        .add("l3_bytes", jnum(p.l3_bytes))
        .add("cache_line_bytes", jnum(uint64_t(p.cache_line_bytes)))
        .add("l1d_ways", jnum(uint64_t(p.l1d_ways)))
        .add("l2_ways", jnum(uint64_t(p.l2_ways)))
        .add("l3_ways", jnum(uint64_t(p.l3_ways)))
        .add("isa", JObj()
                        .add("avx2", jbool(p.avx2))
                        .add("fma3", jbool(p.fma3))
                        .add("bmi1", jbool(p.bmi1))
                        .add("bmi2", jbool(p.bmi2))
                        .add("avx512f_hw", jbool(p.avx512f_hw))
                        .add("avx512_os_enabled", jbool(p.avx512_os_enabled))
                        .add("ymm_os_enabled", jbool(p.ymm_os_enabled))
                        .add("xcr0", jnum(p.xcr0))
                        .str())
        .add("tsc_ghz", jnum(p.tsc_ghz))
        .add("core_ghz", jnum(p.core_ghz))
        .add("fma_latency_cyc", jnum(p.fma_latency_cyc))
        .add("peak_fma_flop_per_cyc", jnum(p.peak_fma_flop_per_cyc))
        .add("inferred_fma_ports", jnum(p.inferred_fma_ports))
        .add("load_bw_sweep", sweep.str())
        .add("load_buffer_locked", jbool(p.load_buffer_locked))
        .add("l1d_bw_b_per_cyc", jnum(p.l1d_bw_b_per_cyc))
        .add("l2_bw_b_per_cyc", jnum(p.l2_bw_b_per_cyc))
        .add("l3_bw_b_per_cyc", jnum(p.l3_bw_b_per_cyc))
        .add("dram_bw_gb_s", jnum(p.dram_bw_gb_s))
        .add("probe_units", probes.str())
        .add("gemm_blocking", JObj()
                                  .add("mr", jnum(uint64_t(p.gemm_mr)))
                                  .add("nr", jnum(uint64_t(p.gemm_nr)))
                                  .add("kc", jnum(uint64_t(p.gemm_kc)))
                                  .add("mc", jnum(uint64_t(p.gemm_mc)))
                                  .add("nc", jnum(uint64_t(p.gemm_nc)))
                                  .add("rationale", jstr(p.blocking_rationale))
                                  .str())
        .add("elapsed_ms", jnum(p.elapsed_ms))
        .str();
}

void print_profile(const SiliconPhysicsProfile& p) {
    say("  [probe]   {} | {}  P-cores={} E-cores={} logical={} hybrid={}  pinned cpu {} (EfficiencyClass={})", p.vendor, p.brand,
        p.p_cores, p.e_cores, p.logical_cpus, p.hybrid ? "yes" : "no", p.pinned_cpu, p.pinned_efficiency_class);
    say("  [cache]   ({}) L1D {} KiB ({}-way, {} B lines) | L2 {:.2f} MiB ({}-way) | L3 {:.2f} MiB ({}-way)", p.cache_leaf,
        p.l1d_bytes / 1024, p.l1d_ways, p.cache_line_bytes, double(p.l2_bytes) / (1 << 20), p.l2_ways, double(p.l3_bytes) / (1 << 20),
        p.l3_ways);
    say("  [isa]     avx2={} fma3={} bmi1={} bmi2={} avx512f_hw={} avx512_os_enabled={} (XCR0=0x{:x})", p.avx2, p.fma3, p.bmi1, p.bmi2,
        p.avx512f_hw, p.avx512_os_enabled, p.xcr0);
    for (const auto& u : p.probe_units) {
        say("  [tcb]     {:<22} {}  code={:>4} B insts={:>3} spill_frame={} sha256={}..", u.name, u.verified ? "VERIFIED" : "REJECTED",
            u.code_bytes, u.inst_count, u.spill_frame ? "yes" : "no", u.sha256_code.substr(0, 16));
    }
    say("  [physics] core {:.3f} GHz (TSC {:.4f} GHz) | FMA latency {:.2f} cyc | FMA peak {:.2f} FLOP/cyc -> {} FMA port(s)", p.core_ghz,
        p.tsc_ghz, p.fma_latency_cyc, p.peak_fma_flop_per_cyc, p.inferred_fma_ports);
    for (const auto& pt : p.load_bw_sweep) {
        say("  [load_bw] {:>9} KiB  {:>7.2f} B/cyc  {:>8.1f} GB/s", pt.bytes / 1024, pt.bytes_per_cyc, pt.gb_per_s);
    }
    say("  [load_bw] summary: L1D {:.1f} B/cyc | L2 {:.1f} B/cyc | L3 {:.1f} B/cyc | DRAM {:.1f} GB/s (buffer {})", p.l1d_bw_b_per_cyc,
        p.l2_bw_b_per_cyc, p.l3_bw_b_per_cyc, p.dram_bw_gb_s, p.load_buffer_locked ? "VirtualLock'ed" : "unlocked");
    say("  [blocking] MR={} NR={} kc={} mc={} nc={}  ({})", p.gemm_mr, p.gemm_nr, p.gemm_kc, p.gemm_mc, p.gemm_nc, p.blocking_rationale);
    say("  [probe]   elapsed {:.1f} ms", p.elapsed_ms);
}

int cmd_probe(bool json) {
    g_json = json;
    auto p = probe_silicon();
    if (!p) {
        if (json) {
            std::println("{}", JObj().add("schema", jstr("jot.silicon_probe/1")).add("result", jstr("FAILED")).add("error", jstr(p.error())).str());
        } else {
            std::println("probe failed: {}", p.error());
        }
        return 2;
    }
    if (json) {
        std::println("{}", profile_json(*p));
    } else {
        say("jot probe  (Phase 1.2 Live Silicon Physics Auto-Prober, unprivileged Ring 3)");
        print_profile(*p);
    }
    return 0;
}

std::string superopt_json(const SuperoptReport& r, bool recertified, const HybridVerifyReport* wh) {
    JArr cands;
    for (size_t i = 0; i < r.top_candidates.size(); ++i) {
        const SuperoptCandidate& c = r.top_candidates[i];
        cands.add(JObj()
                      .add("selected_as", jstr(c.selected_as))
                      .add("schedule", schedule_json(c.sched))
                      .add("code_bytes", jnum(c.code_bytes))
                      .add("hot_loop_bytes", jnum(c.hot_loop_bytes))
                      .add("uops_per_iter", jnum(uint64_t(c.uops_per_iter)))
                      .add("lb_cyc_per_k", jnum(c.lb_cyc_per_k))
                      .add("predicted_cyc_per_k", jnum(c.sim_cyc_per_k))
                      .add("predicted_flop_per_cyc", jnum(c.predicted_flop_per_cyc))
                      .add("measured_cyc_per_k", jnum(c.measured_cyc_per_k))
                      .add("measured_flop_per_cyc", jnum(c.measured_flop_per_cyc))
                      .add("max_rel_err", jnum(c.max_rel_err))
                      .add("verified", jbool(c.verified))
                      .add("numerics_ok", jbool(c.numerics_ok))
                      .add("hybrid_checked", jbool(c.hybrid_checked))
                      .add("hybrid_verified", jbool(c.hybrid_verified))
                      .add("winner", jbool(int(i) == r.winner_index))
                      .add("note", jstr(c.note))
                      .str());
    }
    return JObj()
        .add("schema", jstr("jot.superopt/1"))
        .add("model", JObj()
                          .add("fma_ports", jnum(r.model.fma_ports))
                          .add("load_ports", jnum(r.model.load_ports))
                          .add("alu_ports", jnum(r.model.alu_ports))
                          .add("uop_width", jnum(r.model.uop_width))
                          .add("fma_lat", jnum(r.model.fma_lat))
                          .add("load_lat", jnum(r.model.load_lat))
                          .add("window", jnum(r.model.window))
                          .str())
        .add("candidates_total", jnum(r.candidates_total))
        .add("candidates_evaluated", jnum(r.candidates_evaluated))
        .add("candidates_pruned", jnum(r.candidates_pruned))
        .add("prune_factor", jnum(r.prune_factor))
        .add("best_sim_cyc_per_k", jnum(r.best_sim_cyc_per_k))
        .add("kc", jnum(uint64_t(r.kc)))
        .add("live_k", jnum(uint64_t(r.live_k)))
        .add("static_ms", jnum(r.static_ms))
        .add("live_ms", jnum(r.live_ms))
        .add("top_candidates", cands.str())
        .add("winner", JObj()
                           .add("schedule", schedule_json(r.winner))
                           .add("plan", jstr(schedule_str(r.winner)))
                           .add("code_size", jnum(uint64_t(r.winner_kernel.code.size())))
                           .add("sha256_code", jstr(to_hex(r.winner_cert.sha256_code)))
                           .add("cert_digest", jstr(to_hex(r.winner_cert.cert_digest)))
                           .add("measured_flop_per_cyc",
                                jnum(r.winner_index >= 0 ? r.top_candidates[size_t(r.winner_index)].measured_flop_per_cyc : 0.0))
                           .add("recertified", jbool(recertified))
                           .add("hybrid", wh ? hybrid_brief_json(*wh) : std::string("null"))
                           .str())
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
    WaveUnit W[] = {
        {"axpy_f32.jots", "axpy_f32", abi::KernelAbi::AxpyF32, {}, {}},
        {"clamp_sum_f32.jots", "clamp_sum_f32", abi::KernelAbi::ClampSumF32, {}, {}},
        {"wave_dot_f32.jots", "wave_dot_f32", abi::KernelAbi::DotF32, {}, {}},
        {"spmv_csr_f32.jots", "spmv_csr_f32", abi::KernelAbi::SpmvCsrF32, {}, {}},
    };
    WaveUnit& wax = W[0];
    WaveUnit& wcs = W[1];
    WaveUnit& wdot = W[2];
    WaveUnit& wsp = W[3];
    std::map<const Pipeline*, HybridVerifyReport> hybrid;
    Pipeline gemm;  // Phase 1.2: examples/gemm_micro_6x16_f32.jots (abi.spill_frame, shipped default schedule)
    {
        auto d = run_pipeline(examples / "dot_f32.jots");
        if (!d) return say("  dot_f32.jots: {}", d.error()), 2;
        dot = std::move(*d);
        auto g = run_pipeline(examples / "gemm_micro_6x16_f32.jots");
        if (!g) return say("  gemm_micro_6x16_f32.jots: {}", g.error()), 2;
        gemm = std::move(*g);
        if (gemm.kernel.abi != abi::KernelAbi::GemmMicro6x16F32 || !gemm.irc.contract.has_spill_frame) {
            return say("  gemm_micro_6x16_f32.jots: expected a GemmMicro6x16F32 abi.spill_frame unit"), 2;
        }
        for (auto& v : F) {
            auto f = run_pipeline(examples / v.file);
            if (!f) return say("  {}: {}", v.file, f.error()), 2;
            v.P = std::move(*f);
        }
        for (auto& w : W) {
            auto f = run_pipeline(examples / w.file);
            if (!f) return say("  {}: {}", w.file, f.error()), 2;
            w.P = std::move(*f);
            if (w.P.irc.contract.lowering != "wave_ssa" || !w.P.irc.contract.uop_template.empty()) {
                return say("  {}: expected a template-free uop.lower(wave_ssa) unit", w.file), 2;
            }
            if (w.P.kernel.abi != w.want) {
                return say("  {}: compiled ABI '{}' != expected '{}'", w.file, abi::abi_name(w.P.kernel.abi), abi::abi_name(w.want)), 2;
            }
        }
        std::vector<const Pipeline*> all{&dot};
        for (auto& v : F) all.push_back(&v.P);
        for (auto& w : W) all.push_back(&w.P);
        all.push_back(&gemm);
        for (const Pipeline* P : all) {
            say("  [certify] {:<18} {}  code={:>4} B insts={:>3} sha256={}..  template={}", P->kernel.unit_name,
                P->ok() ? "VERIFIED" : "REJECTED", P->cert.code_size, P->cert.inst_count,
                to_hex(P->cert.sha256_code).substr(0, 16), P->kernel.template_name);
            if (!P->ok()) {
                for (const auto& x : P->cert.diagnostics) say("    ! {:<26} {:<14} {}", x.code, x.where, x.message);
                return 2;
            }
        }
        for (const Pipeline* P : all) {
            const HybridVerifyReport h = verify_hybrid(P->ir, P->kernel.code, P->cert);
            say("  [hybrid]  {:<18} {}  tier1 {:>8.1f} us | tier2 {:>8.1f} us | tier3 {:>8.1f} us", P->kernel.unit_name, h.verdict(),
                h.tier1.elapsed_us, h.tier2.elapsed_us, h.tier3.elapsed_us);
            const bool ok = h.verified;
            hybrid[P] = h;
            if (!ok) {
                for (const TierReport* t : {&h.tier1, &h.tier2, &h.tier3}) {
                    for (const auto& x : t->diagnostics) say("    ! {:<26} {:<14} {}", x.code, x.where, x.message);
                }
                return 2;
            }
        }
        say("  [regime]  default {} = {}", def.P.kernel.template_name, def.P.kernel.regime_plan);
        for (const auto& w : W) say("  [wave.ra] {:<18} {}", w.key, w.P.kernel.ra_summary);
        auto du = load_verified(dot);
        if (!du) return say("  load dot_f32: {}", du.error()), 2;
        dot_u = std::move(*du);
        for (auto& v : F) {
            auto fu = load_verified(v.P);
            if (!fu) return say("  load {}: {}", v.file, fu.error()), 2;
            v.u = std::move(*fu);
        }
        for (auto& w : W) {
            auto wu = load_verified(w.P);
            if (!wu) return say("  load {}: {}", w.file, wu.error()), 2;
            w.u = std::move(*wu);
        }
        // Runtime clock probe: also generated by the untrusted encoder, also TCB-certified.
        const CompiledKernel probe = templates::probe_add_chain();
        const VerificationCertificate pc = verify_machine_code(probe.code);
        if (!pc.verified) return say("  probe unit rejected by TCB"), 2;
        auto pu = ExecutableUnit::load(probe.code, pc, abi::KernelAbi::ProbeAddChain, 32);
        if (!pu) return say("  load probe: {}", pu.error()), 2;
        probe_u = std::move(*pu);
        say("  [load]    W^X mapped (RW -> RX): dot_f32 + {} filter_gt_f32 lowerings + {} template-free @wave units + clock probe",
            std::size(F), std::size(W));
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

    // ---------------- Phase 1.2: live silicon probe -> superoptimizer -> verified winner ----------
    ProbeOptions popt;
    popt.timer = &timer;
    auto prof = probe_silicon(popt);
    if (!prof) return say("  probe_silicon: {}", prof.error()), 2;
    print_profile(*prof);
    SuperoptOptions sopt;
    sopt.timer = &timer;
    auto so = superopt_gemm_micro(*prof, gemm.ir, sopt);
    if (!so) return say("  superopt: {}", so.error()), 2;
    say("  [superopt] {} candidates: {} simulated, {} pruned by the lower bound (> {:.2f} x best {:.3f} cyc/k); static {:.1f} ms, live {:.1f} ms",
        so->candidates_total, so->candidates_evaluated, so->candidates_pruned, so->prune_factor, so->best_sim_cyc_per_k, so->static_ms,
        so->live_ms);
    for (size_t i = 0; i < so->top_candidates.size(); ++i) {
        const SuperoptCandidate& c = so->top_candidates[i];
        say("  [superopt] {} {:<20} {:<70} pred {:>5.2f} cyc/k {:>5.1f} FLOP/cyc | measured {:>5.2f} cyc/k {:>5.1f} FLOP/cyc | {} {}{}",
            int(i) == so->winner_index ? "*" : " ", c.selected_as, schedule_str(c.sched), c.sim_cyc_per_k, c.predicted_flop_per_cyc,
            c.measured_cyc_per_k, c.measured_flop_per_cyc,
            !c.verified ? "REJECTED" : c.hybrid_verified ? "VERIFIED+hybrid" : c.hybrid_checked ? "hybrid REJECTED" : "VERIFIED",
            c.numerics_ok ? std::format("err {:.1e}", c.max_rel_err) : std::string("numerics FAIL"), c.note.empty() ? "" : " (" + c.note + ")");
    }
    // Zero trust: the winner's bytes are re-certified from scratch against the IR (full
    // certify_unit + 3-tier hybrid verifier) before they are mapped for the GEMM benchmark.
    const VerificationCertificate winner_cert = certify_unit(gemm.ir, so->winner_kernel.code);
    const bool recertified = winner_cert.verified && winner_cert.cert_digest == so->winner_cert.cert_digest;
    if (!recertified) return say("  superopt winner failed re-certification"), 2;
    const HybridVerifyReport winner_hybrid = verify_hybrid(gemm.ir, so->winner_kernel.code, winner_cert);
    say("  [winner]  {}  code={} B  certify_unit {}  hybrid {}  tier1 {:.1f} us | tier2 {:.1f} us | tier3 {:.1f} us", schedule_str(so->winner),
        so->winner_kernel.code.size(), recertified ? "VERIFIED" : "REJECTED", winner_hybrid.verdict(), winner_hybrid.tier1.elapsed_us,
        winner_hybrid.tier2.elapsed_us, winner_hybrid.tier3.elapsed_us);
    if (!winner_hybrid.verified) return say("  superopt winner failed 3-tier hybrid verification"), 2;
    auto gu = ExecutableUnit::load(so->winner_kernel.code, winner_cert, abi::KernelAbi::GemmMicro6x16F32,
                                   std::max<uint32_t>(32, gemm.irc.contract.min_align));
    if (!gu) return say("  load gemm winner: {}", gu.error()), 2;
    const ExecutableUnit gemm_u = std::move(*gu);

    constexpr uint64_t kMaxN = 1u << 20;
    constexpr uint64_t kPad = 64;  // canary floats after every output buffer
    const size_t arena_bytes = (2 * kMaxN + 5 * (kMaxN + kPad)) * sizeof(float) + (4u << 20);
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
    float* O[5];  // O[4]: Phase 1 axpy initial-Y snapshot
    for (int i = 0; i < 5; ++i) O[i] = alloc_skewed(kMaxN + kPad, 2048 + 512 * uint64_t(i));
    if (!A || !B || !O[4]) return say("  arena exhausted"), 2;

    // ---------------- correctness sweep ---------------------------------------------------
    size_t checks = 0, fails = 0;
    {
        constexpr uint32_t kCanary = 0xDEADBEEF;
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
        // ---------------- Phase 1: template-free @wave units ----------------------------------
        const size_t wave_checks_start = checks;
        {
            std::vector<uint64_t> wsizes;
            for (uint64_t n = 0; n <= 320; ++n) wsizes.push_back(n);
            for (uint64_t n : {1023ull, 1024ull, 1025ull, 4093ull, 4095ull, 4096ull, 65536ull + 13}) wsizes.push_back(n);
            for (uint64_t i = 0; i < 65536 + 64; ++i) {
                A[i] = uniform_pm1();
                B[i] = uniform_pm1();
            }
            // axpy: strict_ieee + ffma == one rounding: bit-identical to std::fma; canaries after Y[N-1]
            float* Y0 = O[1];
            float* Yj = O[0];
            for (float alpha : {0.75f, -1.5f, 0.0f, -0.0f}) {
                for (uint64_t n : wsizes) {
                    for (uint64_t i = 0; i < n; ++i) Y0[i] = uniform_pm1();
                    std::memcpy(Yj, Y0, n * 4);
                    for (uint64_t i = n; i < n + kPad; ++i) std::memcpy(&Yj[i], &kCanary, 4);
                    auto r = ffi_call_axpy_f32(wax.u, n, A, Yj, alpha);
                    expect(r.has_value(), std::format("axpy gate N={}", n));
                    bool exact = true;
                    for (uint64_t i = 0; i < n; ++i) exact &= fbits(Yj[i]) == fbits(std::fma(alpha, A[i], Y0[i]));
                    expect(exact, std::format("axpy bit-exact vs fma N={} alpha={}", n, alpha));
                    bool canary_ok = true;
                    for (uint64_t i = n; i < n + kPad; ++i) canary_ok &= std::memcmp(&Yj[i], &kCanary, 4) == 0;
                    expect(canary_ok, std::format("axpy wrote past Y[N-1] N={}", n));
                }
            }
            expect(ffi_call_axpy_f32(wax.u, 0, nullptr, nullptr, 1.0f).has_value(), "axpy N=0 with NULL");
            expect(!ffi_call_axpy_f32(wax.u, 64, A, A + 32, 1.0f).has_value(), "axpy gate rejects overlapping X/Y");
            expect(!ffi_call_axpy_f32(wax.u, 8, A, O[0] + 1, 1.0f).has_value(), "axpy gate rejects misaligned Y");
            expect(!ffi_call_axpy_f32(wax.u, 8, nullptr, O[0], 1.0f).has_value(), "axpy gate rejects NULL X");
            expect(!ffi_call_axpy_f32(dot_u, 8, A, O[0], 1.0f).has_value(), "axpy gate rejects ABI mismatch (dot unit)");

            // clamp_sum: condition-scaled bound gamma(ceil(N/16)+12) * sum|c(A[i])|; NaN propagates
            const std::pair<float, float> bounds[] = {{-0.5f, 0.25f}, {0.0f, 0.0f}, {-1.0f, 1.0f}, {0.3f, -0.3f}, {-0.0f, 0.75f}};
            for (const auto& [lo, hi] : bounds) {
                for (uint64_t n : wsizes) {
                    auto r = ffi_call_clamp_sum_f32(wcs.u, n, A, lo, hi);
                    expect(r.has_value(), std::format("clamp_sum gate N={}", n));
                    if (!r) continue;
                    const Exact e = exact_clamp_sum(n, A, lo, hi);
                    expect(within_bound(*r, e, double((n + 15) / 16 + 12)),
                           std::format("clamp_sum bound N={} lo={} hi={} got={} exact={}", n, lo, hi, *r, e.value));
                    if (n == 0) expect(fbits(*r) == 0u, "clamp_sum N=0 must be +0.0f");
                }
            }
            {
                const float keep = A[37];
                A[37] = std::numeric_limits<float>::quiet_NaN();
                auto r = ffi_call_clamp_sum_f32(wcs.u, 100, A, -0.5f, 0.5f);
                expect(r.has_value() && std::isnan(*r), "clamp_sum propagates NaN (maxps/minps return the A operand)");
                A[37] = keep;
            }
            expect(!ffi_call_clamp_sum_f32(wcs.u, 8, A + 1, 0.0f, 1.0f).has_value(), "clamp_sum gate rejects misaligned A");
            expect(!ffi_call_clamp_sum_f32(wax.u, 8, A, 0.0f, 1.0f).has_value(), "clamp_sum gate rejects ABI mismatch");

            // wave_dot: same DotF32 ABI/gate as the template unit, bound k = ceil(N/32)+12
            for (uint64_t n : wsizes) {
                auto r = ffi_call_dot_f32(wdot.u, n, A, B);
                expect(r.has_value(), std::format("wave_dot gate N={}", n));
                if (!r) continue;
                const Exact e = exact_dot(n, A, B);
                expect(within_bound(*r, e, double((n + 31) / 32 + 12)), std::format("wave_dot bound N={} got={} exact={}", n, *r, e.value));
                if (n == 0) expect(fbits(*r) == 0u, "wave_dot N=0 must be +0.0f");
            }

            // spmv: SealedCsrMatrix validation + every-row bounds on random jittered matrices
            {
                const uint32_t rp_bad0[] = {1, 2};
                const uint32_t rp_nonmono[] = {0, 3, 2, 4};
                const uint32_t rp_ok[] = {0, 2, 3, 4};
                const uint32_t ci_ok[] = {0, 5, 2, 9};
                const uint32_t ci_oob[] = {0, 5, 10, 9};
                const float vv[] = {1, 2, 3, 4};
                expect(!SealedCsrMatrix::seal(1, 10, rp_bad0, ci_ok, vv).has_value(), "seal rejects row_ptr[0] != 0");
                expect(!SealedCsrMatrix::seal(3, 10, rp_nonmono, ci_ok, vv).has_value(), "seal rejects non-monotone row_ptr");
                expect(!SealedCsrMatrix::seal(3, 10, rp_ok, ci_oob, vv).has_value(), "seal rejects col_idx >= NCols");
                expect(!SealedCsrMatrix::seal(3, 10, rp_ok, nullptr, vv).has_value(), "seal rejects NULL col_idx with NNZ > 0");
                expect(!SealedCsrMatrix::seal(3, 10, rp_ok, ci_ok, nullptr).has_value(), "seal rejects NULL val with NNZ > 0");
                expect(!SealedCsrMatrix::seal(3, 10, nullptr, ci_ok, vv).has_value(), "seal rejects NULL row_ptr");
                expect(!SealedCsrMatrix::seal(3, 0, rp_ok, ci_ok, vv).has_value(), "seal rejects NCols = 0");
                expect(!SealedCsrMatrix::seal(3, 0x80000000ull, rp_ok, ci_ok, vv).has_value(), "seal rejects NCols > INT32_MAX");
                expect(!SealedCsrMatrix::seal(3, 10, rp_ok, ci_ok, reinterpret_cast<const float*>(ci_ok + 1)).has_value(),
                       "seal rejects overlapping col_idx / val");
                auto M = SealedCsrMatrix::seal(3, 10, rp_ok, ci_ok, vv);
                expect(M.has_value(), "seal accepts a valid 3x10 CSR");
                if (M) {
                    MEMORY_BASIC_INFORMATION mbi{};
                    expect(VirtualQuery(M->image(), &mbi, sizeof(mbi)) == sizeof(mbi) && mbi.Protect == PAGE_READONLY,
                           "sealed CSR image is PAGE_READONLY");
                    expect(!ffi_call_spmv_csr_f32(wsp.u, SealedCsrMatrix{}, B, 10, O[2]).has_value(), "spmv gate rejects unsealed matrix");
                    expect(!ffi_call_spmv_csr_f32(wsp.u, *M, B, 11, O[2]).has_value(), "spmv gate rejects len(X) != NCols");
                    expect(!ffi_call_spmv_csr_f32(wsp.u, *M, B + 1, 10, O[2]).has_value(), "spmv gate rejects misaligned X");
                    expect(!ffi_call_spmv_csr_f32(wsp.u, *M, B, 10, B).has_value(), "spmv gate rejects overlapping X/Y");
                    expect(!ffi_call_spmv_csr_f32(wsp.u, *M, B, 10, nullptr).has_value(), "spmv gate rejects NULL Y");
                    expect(!ffi_call_spmv_csr_f32(wsp.u, *M, nullptr, 10, O[2]).has_value(), "spmv gate rejects NULL X");
                    expect(!ffi_call_spmv_csr_f32(wax.u, *M, B, 10, O[2]).has_value(), "spmv gate rejects ABI mismatch");
                }
                static constexpr uint32_t kAvg[] = {1, 3, 7, 8, 9, 16, 33, 64};
                for (int trial = 0; trial < 40; ++trial) {
                    const uint64_t nrows = trial == 0 ? 0 : 1 + splitmix64() % 400;
                    const uint64_t ncols = 1 + splitmix64() % 6000;
                    const CsrHost h = make_csr(nrows, ncols, kAvg[trial % 8], trial % 2 == 0);
                    auto Mt = SealedCsrMatrix::seal(h.nrows, h.ncols, h.rp.data(), h.ci.data(), h.v.data());
                    expect(Mt.has_value(), std::format("seal random CSR trial {}: {}", trial, Mt ? "" : Mt.error()));
                    if (!Mt) continue;
                    for (uint64_t i = 0; i < ncols; ++i) B[i] = uniform_pm1();
                    float* Ys = O[2];
                    for (uint64_t i = 0; i < nrows + kPad; ++i) std::memcpy(&Ys[i], &kCanary, 4);
                    auto r = ffi_call_spmv_csr_f32(wsp.u, *Mt, B, ncols, Ys);
                    expect(r.has_value(), std::format("spmv gate trial {}", trial));
                    if (!r) continue;
                    const RowCheck rc = check_spmv_rows(*Mt, B, Ys, true);
                    expect(rc.failed == 0, std::format("spmv trial {}: {}/{} rows outside gamma(ceil(len/8)+8) bound", trial, rc.failed, rc.rows));
                    bool canary_ok = true;
                    for (uint64_t i = nrows; i < nrows + kPad; ++i) canary_ok &= std::memcmp(&Ys[i], &kCanary, 4) == 0;
                    expect(canary_ok, std::format("spmv wrote past Y[NRows-1] trial {}", trial));
                    expect(Mt->intact(), std::format("sealed CSR digest unchanged after the call (trial {})", trial));
                }
            }
        }
        const size_t wave_checks = checks - wave_checks_start;
        say("  [check]   correctness sweep: {}/{} passed ({} filter lowerings; N=0..320 + regime boundaries up to 196609; "
            "NaN/Inf/-0/subnormal; canaries; gate rejections; {} template-free @wave checks: axpy bit-exact vs fma, "
            "clamp_sum gamma(ceil(N/16)+12) / wave_dot gamma(ceil(N/32)+12) bounds, 40 sealed CSR matrices row-by-row, seal/gate negatives)",
            checks - fails, checks, std::size(F), wave_checks);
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
    JArr wave_dense_json, wave_sparse_json;
    // Generic table printer for the Phase 1 rows (first row = reference).
    auto print_table = [&](const std::vector<Row>& rows, double bytes, double work, const char* unit, double core_per_tsc) {
        const double ref_ticks = rows.front().st.median;
        for (const Row& r : rows) {
            const double ns = r.st.median / timer.tsc_ghz();
            const double core_cyc = r.st.median * core_per_tsc;
            say("   {:<14} {:<38} {:>11.1f} {:>11.0f} {:>8.1f} {:>6.2f} {:<3} {:>8}  {}{}", &r == &rows.front() ? r.kernel : "", r.impl,
                ns, core_cyc, bytes / ns, work / std::max(core_cyc, 1.0), unit,
                &r == &rows.front() ? std::string("--") : std::format("{:.2f}x", r.st.median / std::max(ref_ticks, 1.0)), r.check,
                r.st.migrated ? std::format(" [{} migrated samples dropped]", r.st.migrated) : "");
        }
    };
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
        // ---- Phase 1: template-free @wave units (dense) ----------------------------------------
        JObj wlevel;
        wlevel.add("level", jstr(sz.level)).add("n", jnum(n)).add("kib_per_array", jnum(n * 4 / 1024));
        {
            // axpy: Y = fma(alpha, X, Y) in place. Validate each implementation into a private
            // buffer, then time all of them on ONE shared Y buffer (identical page offsets).
            const float alpha = 0.75f;
            float* Y0 = O[4];
            for (uint64_t i = 0; i < n; ++i) Y0[i] = uniform_pm1();
            std::vector<Row> rows;
            std::vector<std::function<void()>> fns;
            auto axpy_row = [&](const char* impl, const char* key, bool is_jot, auto fn, float* y, bool fused) {
                Row r{"axpy_f32", impl, key};
                r.is_jot = is_jot;
                r.is_default = is_jot;
                std::memcpy(y, Y0, n * 4);
                fn(y);
                uint64_t bad = 0;
                double worst = 0;
                for (uint64_t i = 0; i < n; ++i) {
                    const double ax = double(alpha) * double(A[i]);
                    const double exact = ax + double(Y0[i]);
                    const double err = std::abs(double(y[i]) - exact), mag = std::abs(ax) + std::abs(double(Y0[i]));
                    if (mag > 0) worst = std::max(worst, err / mag);
                    if (fused ? fbits(y[i]) != fbits(std::fma(alpha, A[i], Y0[i])) : err > gamma_k(2) * mag * (1 + 1e-9)) ++bad;
                }
                r.ok = bad == 0;
                r.check = std::format("{} {} max|err|/(|ax|+|y|)={:.1e}", r.ok ? "ok" : "FAIL", fused ? "bit-exact fma" : "gamma2", worst);
                rows.push_back(r);
                fns.push_back([fn, shared = O[0]] { fn(shared); });
            };
            std::memcpy(O[0], Y0, n * 4);
            axpy_row("jot @wave (uop.lower, FFI-gated)", "default", true,
                     [&](float* y) { (void)ffi_call_axpy_f32(wax.u, n, A, y, alpha); }, O[1], true);
            axpy_row("msvc /O2 /arch:AVX2 /fp:precise", "msvc_precise", false, [&](float* y) { msvc_axpy_precise(n, A, y, alpha); },
                     O[2], false);
            axpy_row("msvc /O2 /arch:AVX2 fast-math", "msvc_fast", false, [&](float* y) { msvc_axpy_fast(n, A, y, alpha); }, O[3],
                     false);
            const auto st = timer.measure_interleaved(fns, sz.samples, sz.warmup);
            for (size_t j = 0; j < st.size(); ++j) rows[j].st = st[j];
            say("   -- axpy_f32 (template-free @wave, strict_ieee, unroll 4)");
            const double bytes = 12.0 * double(n), work = 2.0 * double(n);
            print_table(rows, bytes, work, "FLP", core_per_tsc);
            JArr j;
            for (const Row& r : rows) {
                all_ok &= r.ok;
                j.add(timing_json(r, timer.tsc_ghz(), core_per_tsc, bytes, work));
            }
            wlevel.add("axpy_f32", j.str());
        }
        {
            const float lo = -0.5f, hi = 0.25f;
            const Exact e = exact_clamp_sum(n, A, lo, hi);
            std::vector<Row> rows;
            std::vector<std::function<void()>> fns;
            auto cs_row = [&](const char* impl, const char* key, bool is_jot, auto fn, double k) {
                Row r{"clamp_sum_f32", impl, key};
                r.is_jot = is_jot;
                r.is_default = is_jot;
                const float v = fn();
                r.ok = within_bound(v, e, k);
                r.check = std::format("{} |err|/sum|c|={:.1e}", r.ok ? "ok" : "FAIL", std::abs(double(v) - e.value) / std::max(e.abs_sum, 1e-300));
                rows.push_back(r);
                fns.push_back([fn] { g_sink_f = fn(); });
            };
            cs_row("jot @wave (uop.lower, FFI-gated)", "default", true, [&] { return *ffi_call_clamp_sum_f32(wcs.u, n, A, lo, hi); },
                   double((n + 15) / 16 + 12));
            cs_row("msvc /O2 /arch:AVX2 /fp:precise", "msvc_precise", false, [&] { return msvc_clamp_sum_precise(n, A, lo, hi); },
                   double(n));
            cs_row("msvc /O2 /arch:AVX2 fast-math", "msvc_fast", false, [&] { return msvc_clamp_sum_fast(n, A, lo, hi); }, double(n));
            const auto st = timer.measure_interleaved(fns, sz.samples, sz.warmup);
            for (size_t j = 0; j < st.size(); ++j) rows[j].st = st[j];
            say("   -- clamp_sum_f32 (template-free @wave, bounded_reassoc, unroll 2 partial sums, select-masked tail)");
            const double bytes = 4.0 * double(n), work = double(n);
            print_table(rows, bytes, work, "elt", core_per_tsc);
            JArr j;
            for (const Row& r : rows) {
                all_ok &= r.ok;
                j.add(timing_json(r, timer.tsc_ghz(), core_per_tsc, bytes, work));
            }
            wlevel.add("clamp_sum_f32", j.str());
        }
        {
            std::vector<Row> rows;
            std::vector<std::function<void()>> fns;
            auto wd_row = [&](const char* impl, const char* key, bool is_jot, auto fn, double k) {
                Row r{"wave_dot_f32", impl, key};
                r.is_jot = is_jot;
                r.is_default = std::string_view(key) == "default";
                const float v = fn();
                r.ok = within_bound(v, ex, k);
                r.check = std::format("{} |err|/sum|ab|={:.1e}", r.ok ? "ok" : "FAIL", std::abs(double(v) - ex.value) / std::max(ex.abs_sum, 1e-300));
                rows.push_back(r);
                fns.push_back([fn] { g_sink_f = fn(); });
            };
            wd_row("jot @wave (uop.lower, FFI-gated)", "default", true, [&] { return *ffi_call_dot_f32(wdot.u, n, A, B); },
                   double((n + 31) / 32 + 12));
            wd_row("jot v0.1 template dot_f32.fma4x8", "template", true, [&] { return *ffi_call_dot_f32(dot_u, n, A, B); },
                   double((n + 31) / 32 + 8));
            wd_row("msvc /O2 /arch:AVX2 /fp:precise", "msvc_precise", false, [&] { return msvc_dot_precise(n, A, B); }, double(n));
            wd_row("msvc /O2 /arch:AVX2 fast-math", "msvc_fast", false, [&] { return msvc_dot_fast(n, A, B); }, double(n));
            const auto st = timer.measure_interleaved(fns, sz.samples, sz.warmup);
            for (size_t j = 0; j < st.size(); ++j) rows[j].st = st[j];
            say("   -- wave_dot_f32 (template-free @wave vs the hand-written v0.1 template)");
            const double bytes = 8.0 * double(n), work = 2.0 * double(n);
            print_table(rows, bytes, work, "FLP", core_per_tsc);
            JArr j;
            for (const Row& r : rows) {
                all_ok &= r.ok;
                j.add(timing_json(r, timer.tsc_ghz(), core_per_tsc, bytes, work));
            }
            wlevel.add("wave_dot_f32", j.str());
        }
        wave_dense_json.add(wlevel.str());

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
    // ---------------- Phase 1: sealed CSR SpMV (gather) -------------------------------------
    {
        struct SpCfg {
            const char* level;
            const char* pattern;
            uint64_t nnz;      // target non-zeros (val + col_idx = 8 B each)
            uint32_t avg;      // mean non-zeros per row (jittered +-avg/2, ~1/64 empty rows)
            uint64_t ncols;    // 0: square (ncols = max(nrows, 256))
            size_t samples, warmup;
        };
        std::vector<SpCfg> cfgs;
        for (uint32_t avg : {16u, 32u, 64u}) {
            cfgs.push_back({"L1", "banded", 2048, avg, 0, 4001, 50});
            cfgs.push_back({"L2", "banded", 65536, avg, 0, 801, 10});
            cfgs.push_back({"L3", "banded", 1u << 20, avg, 0, 151, 3});
            cfgs.push_back({"L2", "random", 65536, avg, 65536, 801, 10});
        }
        std::stable_sort(cfgs.begin(), cfgs.end(), [](const SpCfg& a, const SpCfg& b) {
            return std::string_view(a.pattern) < std::string_view(b.pattern) ||
                   (std::string_view(a.pattern) == b.pattern && std::string_view(a.level) < b.level);
        });
        for (const SpCfg& cfg : cfgs) {
            const uint64_t nrows = cfg.nnz / cfg.avg;
            const uint64_t ncols = cfg.ncols ? cfg.ncols : std::max<uint64_t>(nrows, 256);
            const CsrHost h = make_csr(nrows, ncols, cfg.avg, std::string_view(cfg.pattern) == "banded");
            auto M = SealedCsrMatrix::seal(h.nrows, h.ncols, h.rp.data(), h.ci.data(), h.v.data());
            if (!M) return say("  {}", M.error()), 3;
            float* X = B;
            for (uint64_t i = 0; i < ncols; ++i) X[i] = uniform_pm1();
            const auto reading = thermal.sample();
            const double core_per_tsc = reading.core_ghz / timer.tsc_ghz();
            say("");
            say("== spmv_csr_f32  {} {}  avg {} nnz/row  NRows={} NCols={} NNZ={} ({} KiB val+col_idx)   core {:.3f} GHz", cfg.level,
                cfg.pattern, cfg.avg, nrows, ncols, M->nnz(), M->nnz() * 8 / 1024, reading.core_ghz);
            std::vector<Row> rows;
            std::vector<std::function<void()>> fns;
            uint64_t rows_checked = 0;
            auto sp_row = [&](const char* impl, const char* key, bool is_jot, auto fn, float* y) {
                Row r{"spmv_csr_f32", impl, key};
                r.is_jot = is_jot;
                r.is_default = is_jot;
                for (uint64_t i = 0; i < nrows; ++i) y[i] = std::numeric_limits<float>::quiet_NaN();
                fn(y);
                const RowCheck rc = check_spmv_rows(*M, X, y, is_jot);
                rows_checked += rc.rows;
                r.ok = rc.failed == 0;
                r.check = std::format("{} {}/{} rows in bound, worst |err|/sum|vx|={:.1e}", r.ok ? "ok" : "FAIL", rc.rows - rc.failed,
                                      rc.rows, rc.worst);
                rows.push_back(r);
                fns.push_back([fn, shared = O[3]] { fn(shared); });
            };
            const SealedCsrMatrix& Mr = *M;
            sp_row("jot @wave (vgatherdps, sealed CSR)", "default", true,
                   [&](float* y) { (void)ffi_call_spmv_csr_f32(wsp.u, Mr, X, ncols, y); }, O[0]);
            sp_row("msvc /O2 /arch:AVX2 /fp:precise", "msvc_precise", false,
                   [&](float* y) { msvc_spmv_precise(nrows, Mr.row_ptr(), Mr.col_idx(), Mr.val(), X, y); }, O[1]);
            sp_row("msvc /O2 /arch:AVX2 fast-math", "msvc_fast", false,
                   [&](float* y) { msvc_spmv_fast(nrows, Mr.row_ptr(), Mr.col_idx(), Mr.val(), X, y); }, O[2]);
            const auto st = timer.measure_interleaved(fns, cfg.samples, cfg.warmup);
            for (size_t j = 0; j < st.size(); ++j) rows[j].st = st[j];
            say("   {:<14} {:<38} {:>11} {:>11} {:>8} {:>10} {:>9}  {}", "kernel", "implementation", "median ns", "core cyc", "GB/s",
                "work/cyc", "vs dflt", "check");
            // bytes: val + col_idx + gathered X (4 B per nnz) + row_ptr + Y
            const double bytes = 12.0 * double(M->nnz()) + 8.0 * double(nrows), work = 2.0 * double(M->nnz());
            print_table(rows, bytes, work, "FLP", core_per_tsc);
            JArr j;
            for (const Row& r : rows) {
                all_ok &= r.ok;
                j.add(timing_json(r, timer.tsc_ghz(), core_per_tsc, bytes, work));
            }
            wave_sparse_json.add(JObj()
                                     .add("level", jstr(cfg.level))
                                     .add("pattern", jstr(cfg.pattern))
                                     .add("avg_nnz_per_row", jnum(uint64_t(cfg.avg)))
                                     .add("nrows", jnum(nrows))
                                     .add("ncols", jnum(ncols))
                                     .add("nnz", jnum(M->nnz()))
                                     .add("matrix_kib", jnum(M->nnz() * 8 / 1024))
                                     .add("sealed_sha256", jstr(to_hex(M->digest())))
                                     .add("rows_checked", jnum(rows_checked))
                                     .add("core_ghz", jnum(reading.core_ghz))
                                     .add("throttling", jbool(reading.throttling))
                                     .add("rows", j.str())
                                     .str());
        }
    }

    // ---------------- Phase 1.2: register-tiled gemm_f32 vs MSVC ---------------------------------
    JArr gemm_shapes_json;
    uint64_t gemm_elems_checked = 0;
    {
        struct GemmShape {
            const char* label;
            size_t M, N, K;
            size_t samples, warmup;
        };
        const GemmShape kShapes[] = {
            {"L1_48", 48, 48, 48, 2001, 20},    {"edge_127", 127, 131, 113, 301, 5}, {"L2_192", 192, 192, 192, 201, 3},
            {"L2_256", 256, 256, 256, 101, 2},  {"L3_512", 512, 512, 512, 51, 1},
        };
        const size_t mc = prof->gemm_mc, kc = prof->gemm_kc, nc = prof->gemm_nc;
        GemmWorkspace ws;
        if (!ws.reserve(mc * kc, nc * kc)) return say("  gemm workspace reservation failed"), 2;
        constexpr size_t kMaxElems = 512 * 512;
        struct AlignedBuf {
            float* p = nullptr;
            explicit AlignedBuf(size_t n) : p(static_cast<float*>(_aligned_malloc(n * sizeof(float), 64))) {
                if (p) std::fill(p, p + n, 0.0f);
            }
            ~AlignedBuf() { _aligned_free(p); }
        };
        AlignedBuf gA(kMaxElems), gB(kMaxElems), gC(kMaxElems), gC0(kMaxElems), gV(kMaxElems);
        if (!gA.p || !gB.p || !gC.p || !gC0.p || !gV.p) return say("  gemm buffers: allocation failed"), 2;
        std::vector<double> ref(kMaxElems), refabs(kMaxElems);
        say("");
        say("== gemm_f32  C = alpha*A*B + beta*C  (jot: superopt winner {} via ffi_call_gemm_f32, mc={} kc={} nc={}, reused GemmWorkspace)",
            schedule_str(so->winner), mc, kc, nc);
        say("   {:<9} {:>13}  {:>11} {:>8} {:>8}  {:>11} {:>8}  {:>11} {:>8}  {:>11} {:>8}  {:>7} {:>7} {:>7}  {}", "shape", "M x N x K",
            "jot ns", "FLOP/cyc", "GFLOP/s", "prec ns", "FLOP/cyc", "fast ns", "FLOP/cyc", "blk ns", "FLOP/cyc", "x prec", "x fast", "x blk",
            "check");
        for (const GemmShape& sh : kShapes) {
            const size_t M = sh.M, N = sh.N, K = sh.K;
            float* Ag = gA.p;
            float* Bg = gB.p;
            float* Cg = gC.p;
            float* C0 = gC0.p;
            float* V = gV.p;
            for (size_t i = 0; i < M * K; ++i) Ag[i] = uniform_pm1();
            for (size_t i = 0; i < K * N; ++i) Bg[i] = uniform_pm1();
            for (size_t i = 0; i < M * N; ++i) C0[i] = uniform_pm1();
            // double reference (products of binary32 are exact in binary64) + sum|a*b| per element
            std::fill(ref.begin(), ref.begin() + std::ptrdiff_t(M * N), 0.0);
            std::fill(refabs.begin(), refabs.begin() + std::ptrdiff_t(M * N), 0.0);
            for (size_t i = 0; i < M; ++i) {
                for (size_t k = 0; k < K; ++k) {
                    const double a = Ag[i * K + k];
                    for (size_t j = 0; j < N; ++j) {
                        const double p = a * double(Bg[k * N + j]);
                        ref[i * N + j] += p;
                        refabs[i * N + j] += std::abs(p);
                    }
                }
            }
            const double g_jot = gamma_k(double(K + 2));       // Higham: one rounding per fma + alpha + beta
            const double g_msvc = gamma_k(double(2 * K + 3));  // unfused mul + add per step (+ alpha, beta)
            double worst_jot = 0;
            bool jot_ok = true, base_ok = true;
            // validate(fn, alpha, beta, bound): C <- NaN (beta == 0) or C0, run, check every element
            auto validate = [&](auto&& fn, float alpha, float beta, double g, double* worst) {
                for (size_t i = 0; i < M * N; ++i) V[i] = beta == 0.0f ? std::numeric_limits<float>::quiet_NaN() : C0[i];
                if (!fn(alpha, beta, V)) return false;
                bool ok = true;
                for (size_t i = 0; i < M * N; ++i) {
                    const double cin = beta == 0.0f ? 0.0 : double(C0[i]);
                    const double want = double(alpha) * ref[i] + double(beta) * cin;
                    const double scale = std::abs(double(alpha)) * refabs[i] + std::abs(double(beta) * cin);
                    const double err = std::abs(double(V[i]) - want);
                    if (!(err <= g * scale * (1 + 1e-9) + 1e-300)) ok = false;  // NaN fails
                    if (worst && scale > 0) *worst = std::max(*worst, err / scale);
                }
                gemm_elems_checked += M * N;
                return ok;
            };
            auto jot_fn = [&](float alpha, float beta, float* C) {
                return ffi_call_gemm_f32(gemm_u, M, N, K, alpha, Ag, K, Bg, N, beta, C, N, mc, kc, nc, &ws).has_value();
            };
            auto prec_fn = [&](float alpha, float beta, float* C) { return msvc_gemm_precise(M, N, K, alpha, Ag, Bg, beta, C), true; };
            auto fast_fn = [&](float alpha, float beta, float* C) { return msvc_gemm_fast(M, N, K, alpha, Ag, Bg, beta, C), true; };
            auto blk_fn = [&](float alpha, float beta, float* C) { return msvc_gemm_blocked_fast(M, N, K, alpha, Ag, Bg, beta, C), true; };
            for (const auto& [alpha, beta] : {std::pair{1.0f, 0.0f}, std::pair{0.75f, 0.5f}}) {
                jot_ok &= validate(jot_fn, alpha, beta, g_jot, &worst_jot);
                base_ok &= validate(prec_fn, alpha, beta, g_msvc, nullptr);
                base_ok &= validate(fast_fn, alpha, beta, g_msvc, nullptr);
                base_ok &= validate(blk_fn, alpha, beta, g_msvc, nullptr);
            }
            // gate negatives on this shape (no execution)
            jot_ok &= !ffi_call_gemm_f32(gemm_u, M, N, K, 1.0f, Ag, K - 1, Bg, N, 0.0f, Cg, N, mc, kc, nc, &ws).has_value();
            jot_ok &= !ffi_call_gemm_f32(gemm_u, M, N, K, 1.0f, Ag, K, Bg, N, 0.0f, Ag, N, mc, kc, nc, &ws).has_value();
            jot_ok &= !ffi_call_gemm_f32(dot_u, M, N, K, 1.0f, Ag, K, Bg, N, 0.0f, Cg, N, mc, kc, nc, &ws).has_value();

            // timing: alpha = 1, beta = 0 (idempotent), one shared C buffer, block-interleaved
            std::vector<std::function<void()>> fns{
                [&] { (void)ffi_call_gemm_f32(gemm_u, M, N, K, 1.0f, Ag, K, Bg, N, 0.0f, Cg, N, mc, kc, nc, &ws); },
                [&] { msvc_gemm_precise(M, N, K, 1.0f, Ag, Bg, 0.0f, Cg); },
                [&] { msvc_gemm_fast(M, N, K, 1.0f, Ag, Bg, 0.0f, Cg); },
                [&] { msvc_gemm_blocked_fast(M, N, K, 1.0f, Ag, Bg, 0.0f, Cg); },
            };
            const auto reading = thermal.sample();
            const double core_per_tsc = reading.core_ghz / timer.tsc_ghz();
            const auto st = timer.measure_interleaved(fns, sh.samples, sh.warmup);
            const double flops = 2.0 * double(M) * double(N) * double(K);
            auto ns = [&](size_t j) { return std::max(st[j].median, 1.0) / timer.tsc_ghz(); };
            auto fpc = [&](size_t j) { return flops / (std::max(st[j].median, 1.0) * core_per_tsc); };
            const bool passed = jot_ok && base_ok;
            all_ok &= passed;
            say("   {:<9} {:>13}  {:>11.0f} {:>8.2f} {:>8.1f}  {:>11.0f} {:>8.2f}  {:>11.0f} {:>8.2f}  {:>11.0f} {:>8.2f}  {:>6.2f}x {:>6.2f}x {:>6.2f}x  {} "
                "max|err|/scale={:.1e} (gamma(K+2)={:.1e})",
                sh.label, std::format("{}x{}x{}", M, N, K), ns(0), fpc(0), flops / ns(0), ns(1), fpc(1), ns(2), fpc(2), ns(3), fpc(3),
                ns(1) / ns(0), ns(2) / ns(0), ns(3) / ns(0), passed ? "ok" : "FAIL", worst_jot, g_jot);
            gemm_shapes_json.add(JObj()
                                     .add("label", jstr(sh.label))
                                     .add("M", jnum(uint64_t(M)))
                                     .add("N", jnum(uint64_t(N)))
                                     .add("K", jnum(uint64_t(K)))
                                     .add("samples", jnum(uint64_t(st[0].samples)))
                                     .add("core_ghz", jnum(reading.core_ghz))
                                     .add("jot_ns", jnum(ns(0)))
                                     .add("jot_flop_per_cyc", jnum(fpc(0)))
                                     .add("jot_gflops", jnum(flops / ns(0)))
                                     .add("prec_ns", jnum(ns(1)))
                                     .add("prec_flop_per_cyc", jnum(fpc(1)))
                                     .add("fast_ns", jnum(ns(2)))
                                     .add("fast_flop_per_cyc", jnum(fpc(2)))
                                     .add("blocked_fast_ns", jnum(ns(3)))
                                     .add("blocked_fast_flop_per_cyc", jnum(fpc(3)))
                                     .add("speedup_prec", jnum(ns(1) / ns(0)))
                                     .add("speedup_fast", jnum(ns(2) / ns(0)))
                                     .add("speedup_blocked_fast", jnum(ns(3) / ns(0)))
                                     .add("max_rel_err", jnum(worst_jot))
                                     .add("higham_bound", jnum(g_jot))
                                     .add("baselines_ok", jbool(base_ok))
                                     .add("passed", jbool(passed))
                                     .str());
        }
        say("   (every output element of every implementation checked vs a binary64 reference for (alpha, beta) = (1, 0) with");
        say("    NaN-poisoned C and (0.75, 0.5): jot within gamma(K+2) * (|alpha| sum|ab| + |beta c|), MSVC within gamma(2K+3); {} elements)",
            gemm_elems_checked);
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
                .add("hybrid_verdict", jstr(hybrid.at(&P).verdict()))
                .add("hybrid", hybrid_brief_json(hybrid.at(&P)))
                .str();
        };
        units.add(unit_json(dot, "dot_f32", "default", "jot dot_f32"));
        JArr wave_units;
        for (const auto& w : W) {
            wave_units.add(JObj()
                               .add("key", jstr(w.key))
                               .add("file", jstr(w.P.path))
                               .add("lowering", jstr(w.P.irc.contract.lowering))
                               .add("abi", jstr(abi::abi_name(w.P.kernel.abi)))
                               .add("verdict", jstr(w.P.ok() ? "VERIFIED" : "REJECTED"))
                               .add("code_size", jnum(w.P.cert.code_size))
                               .add("inst_count", jnum(w.P.cert.inst_count))
                               .add("sha256_code", jstr(to_hex(w.P.cert.sha256_code)))
                               .add("cert_digest", jstr(to_hex(w.P.cert.cert_digest)))
                               .add("ir_merkle_root", jstr(to_hex(w.P.merkle)))
                               .add("provenance_count", jnum(uint64_t(w.P.kernel.provenance.size())))
                               .add("provenance_matches_tcb", jbool(w.P.provenance_ok))
                               .add("register_allocation", jstr(w.P.kernel.ra_summary))
                               .add("loops", loops_json(w.P.kernel))
                               .add("hybrid_verdict", jstr(hybrid.at(&w.P).verdict()))
                               .add("hybrid", hybrid_brief_json(hybrid.at(&w.P)))
                               .str());
        }
        for (const auto& v : F) {
            const std::string_view role = v.is_default ? "default" : std::string_view(v.key) == "v01" ? "baseline" : "candidate";
            units.add(unit_json(v.P, v.key, role, v.label));
        }
        units.add(unit_json(gemm, "gemm_micro_6x16_f32", "gemm", "jot gemm_micro_6x16_f32 (6x16 AVX2/FMA, abi.spill_frame)"));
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
            .add("hybrid_verify", hybrid_summary_json(hybrid))
            .add("levels", levels_json.str())
            .add("wave", JObj()
                             .add("slice", jstr("phase1.1A"))
                             .add("units", wave_units.str())
                             .add("dense", wave_dense_json.str())
                             .add("sparse", wave_sparse_json.str())
                             .str())
            .add("silicon_probe", profile_json(*prof))
            .add("superopt", superopt_json(*so, recertified, &winner_hybrid))
            .add("gemm", JObj()
                             .add("slice", jstr("phase1.2B"))
                             .add("unit", jstr("gemm_micro_6x16_f32"))
                             .add("schedule", schedule_json(so->winner))
                             .add("plan", jstr(schedule_str(so->winner)))
                             .add("sha256_code", jstr(to_hex(winner_cert.sha256_code)))
                             .add("cert_digest", jstr(to_hex(winner_cert.cert_digest)))
                             .add("hybrid_verdict", jstr(winner_hybrid.verdict()))
                             .add("mc", jnum(uint64_t(prof->gemm_mc)))
                             .add("kc", jnum(uint64_t(prof->gemm_kc)))
                             .add("nc", jnum(uint64_t(prof->gemm_nc)))
                             .add("elements_checked", jnum(gemm_elems_checked))
                             .add("baselines", jstr("msvc /O2 /Oi /arch:AVX2: precise = ikj /fp:precise; fast = ikj /fp:fast + fp_contract(on); "
                                                    "blocked_fast = 64x64x64 cache-blocked ikj /fp:fast + fp_contract(on)"))
                             .add("shapes", gemm_shapes_json.str())
                             .str())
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
    CacheOptions copt;
    copt.enabled = std::erase(args, std::string("--no-cache")) == 0;
    bool bad_opt = false;
    for (size_t i = 0; i < args.size();) {
        if (args[i] == "--cache-dir" || args[i] == "--cache-max-bytes") {
            if (i + 1 >= args.size()) {
                bad_opt = true;
                break;
            }
            if (args[i] == "--cache-dir") {
                copt.dir = args[i + 1];
            } else if (auto v = tcb_detail::parse_uint(args[i + 1])) {
                copt.max_bytes = *v;
            } else {
                bad_opt = true;
            }
            args.erase(args.begin() + std::ptrdiff_t(i), args.begin() + std::ptrdiff_t(i + 2));
        } else {
            ++i;
        }
    }
    try {
        if (!bad_opt && args.size() == 2 && args[0] == "verify") return cmd_verify(args[1], json, copt);
        if (args.size() == 1 && args[0] == "probe") return cmd_probe(json);
        if (!args.empty() && args[0] == "bench" && args.size() <= 2) {
            return cmd_bench(args.size() == 2 ? std::filesystem::path(args[1]) : find_examples(), json);
        }
    } catch (const std::exception& e) {
        if (json) std::println("{}", JObj().add("result", jstr("FATAL")).add("error", jstr(e.what())).str());
        else std::println("fatal: {}", e.what());
        return 4;
    }
    std::println("usage: jot verify <file.jots> [--json] [--cache-dir <dir>] [--cache-max-bytes <n>] [--no-cache]");
    std::println("       jot bench [examples-dir] [--json]");
    std::println("       jot probe [--json]");
    return 1;
}
