// jot_compositional.hpp -- v0.1.5 Compositional Merkle Proof Linking & O(delta) Incremental Verification
//                          (JOT-COMP-CERT/1; namespace jot::comp)
//
// Breaks the monolithic verification & 2,048-span single-unit scale ceiling without weakening any Minimal TCB:
//   1. Each .jots unit U is verified independently (in parallel across CPU cores) through verify_ir +
//      JOT-CERT/6 + JOT-HYBRID/8, with HMAC-authenticated ProofCache hits (0 ms SMT re-run for unchanged units).
//   2. Each unit exports a pure, implementation-independent L0 AxiomSummary (`axiom_digest = SHA-256(@axiom + @cap.grant)`).
//      Rewriting L1..L3 optimizations in unit U_k changes only U_k's ir_root/sha256_code while preserving axiom_digest:
//      only U_k is re-verified, while all other N-1 units hit cache and the compositional DAG linker re-checks
//      contract bindings, acyclicity, capability attenuation, zero_alloc, WCET sum, and max stack in microseconds!
//   3. CompositionalRuntime loads a JOT-COMP-CERT/1 certified multi-unit DAG into W^X RX memory only after verifying
//      certificate integrity and SHA-256 code binding for every node.
#pragma once

#include "jot_cache.hpp"
#include "jot_hybrid_verify.hpp"
#include "jot_ir.hpp"
#include "jot_runtime_win64.hpp"
#include "jot_tcb.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace jot::comp {

inline constexpr std::string_view kCompCertSchema = "JOT-COMP-CERT/1";

// Canonical SHA-256 digest of a unit's L0 contract (@axiom + @cap.grant only).
// Strictly invariant under L1 (@topology), L2 (@wave), and L3 (@silicon) re-synthesis!
inline Digest compute_axiom_digest(const UnitIR& ir) {
    Sha256 h;
    h.update("JOT-AXIOM-SUMMARY/1");
    auto feed_stmt = [&](auto&& self, const Stmt& s) -> void {
        h.update_u64(s.head.size());
        h.update(s.head);
        h.update_u8(s.has_block ? 1 : 0);
        h.update_u64(s.body.size());
        for (const Stmt& c : s.body) self(self, c);
    };
    for (const Directive& d : ir.directives) {
        if (d.name != "axiom" && d.name != "cap.grant") continue;
        h.update_u64(d.name.size());
        h.update(d.name);
        h.update_u64(d.header.size());
        h.update(d.header);
        h.update_u64(d.body.size());
        for (const Stmt& s : d.body) feed_stmt(feed_stmt, s);
    }
    return h.finish();
}

struct NodeSpec {
    std::string id;
    std::filesystem::path path;      // optional if `source` is provided directly
    std::string source;              // inline .jots source (takes precedence if non-empty)
};

struct EdgeSpec {
    std::string from;                // caller node id
    std::string to;                  // callee node id
    uint64_t call_bound = 1;         // worst-case calls per invocation of `from`
    std::optional<Digest> expect_axiom{};  // optional pinned L0 @axiom digest of `to`
};

struct GraphBudget {
    uint32_t allowed_caps = kHostedCapsMask;  // transitive capability envelope
    bool require_zero_alloc = false;          // every transitive node must prove proof.zero_alloc()
    uint64_t max_wcet_cycles = 0;             // 0 = unbounded; else sum along DAG <= max_wcet_cycles
    uint64_t max_stack_bytes = 0;             // 0 = unbounded; else max path stack <= max_stack_bytes
};

struct GraphManifest {
    std::string name = "unnamed_graph";
    std::vector<NodeSpec> nodes;
    std::vector<EdgeSpec> edges;
    GraphBudget budget;
};

struct UnitProofBundle {
    std::string id;
    std::string unit_name;
    UnitIR ir;
    Digest ir_root{};
    Digest axiom_digest{};
    IrContract contract;
    std::vector<uint8_t> code;
    VerificationCertificate cert;
    HybridVerifyReport hybrid;
    bool ok = false;
    bool from_cache = false;
    double verify_us = 0.0;
    uint64_t self_wcet_cycles = 0;
    uint64_t self_stack_bytes = 0;
    uint32_t granted_caps = 0;
    uint32_t used_caps = 0;
    bool zero_alloc = false;
    std::string error;
};

struct NodeLinkSummary {
    std::string id;
    std::string unit_name;
    Digest axiom_digest{};
    Digest ir_root{};
    Digest sha256_code{};
    Digest cert_digest{};
    uint64_t self_wcet = 0;
    uint64_t trans_wcet = 0;
    uint64_t self_stack = 0;
    uint64_t trans_stack = 0;
    uint32_t trans_caps = 0;
    bool trans_zero_alloc = false;
    bool from_cache = false;
};

struct CompLinkCertificate {
    std::string schema = std::string(kCompCertSchema);
    std::string graph_name;
    bool verified = false;
    size_t node_count = 0;
    size_t edge_count = 0;
    size_t cached_nodes = 0;
    size_t reverified_nodes = 0;
    size_t total_fn_spans = 0;
    uint32_t aggregate_caps = 0;
    bool aggregate_zero_alloc = false;
    uint64_t aggregate_max_wcet = 0;
    uint64_t aggregate_max_stack = 0;
    std::vector<std::string> topo_order;
    std::vector<NodeLinkSummary> summaries;
    Digest graph_merkle_root{};
    Digest cert_digest{};
    std::vector<Diagnostic> diagnostics;
};

inline Digest compute_comp_cert_digest(const CompLinkCertificate& c) {
    Sha256 h;
    auto str = [&](std::string_view s) {
        h.update_u64(s.size());
        h.update(s);
    };
    str(c.schema);
    str(c.graph_name);
    h.update_u8(c.verified ? 1 : 0);
    h.update_u64(c.node_count);
    h.update_u64(c.edge_count);
    h.update_u64(c.total_fn_spans);
    h.update_u32(c.aggregate_caps);
    h.update_u8(c.aggregate_zero_alloc ? 1 : 0);
    h.update_u64(c.aggregate_max_wcet);
    h.update_u64(c.aggregate_max_stack);
    h.update_u64(c.summaries.size());
    for (const NodeLinkSummary& s : c.summaries) {
        str(s.id);
        str(s.unit_name);
        h.update(std::span<const uint8_t>(s.axiom_digest));
        h.update(std::span<const uint8_t>(s.ir_root));
        h.update(std::span<const uint8_t>(s.sha256_code));
        h.update(std::span<const uint8_t>(s.cert_digest));
        h.update_u64(s.trans_wcet);
        h.update_u64(s.trans_stack);
        h.update_u32(s.trans_caps);
        h.update_u8(s.trans_zero_alloc ? 1 : 0);
    }
    h.update(std::span<const uint8_t>(c.graph_merkle_root));
    h.update_u64(c.diagnostics.size());
    for (const Diagnostic& d : c.diagnostics) {
        str(d.code);
        str(d.where);
        str(d.message);
    }
    return h.finish();
}

inline bool comp_cert_intact(const CompLinkCertificate& c) {
    return c.verified && c.schema == kCompCertSchema && c.diagnostics.empty() && compute_comp_cert_digest(c) == c.cert_digest;
}

// Parse a 64-char hex digest.
inline std::optional<Digest> parse_hex_digest(std::string_view hex) {
    if (hex.size() != 64) return std::nullopt;
    Digest d{};
    auto hv = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        const int hi = hv(hex[2 * i]), lo = hv(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return std::nullopt;
        d[i] = uint8_t((hi << 4) | lo);
    }
    return d;
}

// Parse canonical `.jotg` compositional graph manifest:
//   @graph <name>
//   @node <id> <path.jots>
//   @edge <from> -> <to> calls <k> [expect_axiom <64-hex>]
//   @budget [wcet=<N>] [stack=<S>] [zero_alloc=<0|1>] [allow_caps=<none|c1,c2,...>]
inline std::expected<GraphManifest, std::string> parse_graph_manifest(std::string_view text, const std::filesystem::path& base_dir = {}) {
    GraphManifest M;
    std::istringstream ss{std::string(text)};
    std::string line;
    size_t lineno = 0;
    auto trim = [](std::string_view s) {
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.remove_prefix(1);
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
        return s;
    };
    while (std::getline(ss, line)) {
        ++lineno;
        std::string_view sv = trim(line);
        if (sv.empty() || sv.starts_with("#") || sv.starts_with("//")) continue;
        std::istringstream ls{std::string(sv)};
        std::string kw;
        ls >> kw;
        if (kw == "@graph") {
            if (!(ls >> M.name)) return std::unexpected(std::format("line {}: @graph expects a name", lineno));
        } else if (kw == "@node") {
            NodeSpec n;
            std::string p;
            if (!(ls >> n.id >> p)) return std::unexpected(std::format("line {}: @node expects '<id> <path>'", lineno));
            std::filesystem::path fp(p);
            if (!base_dir.empty() && fp.is_relative()) fp = base_dir / fp;
            n.path = fp;
            M.nodes.push_back(std::move(n));
        } else if (kw == "@edge") {
            EdgeSpec e;
            std::string arrow, calls_kw;
            if (!(ls >> e.from >> arrow >> e.to) || arrow != "->") {
                return std::unexpected(std::format("line {}: @edge expects '<from> -> <to> [calls <k>] [expect_axiom <hex>]'", lineno));
            }
            std::string tok;
            while (ls >> tok) {
                if (tok == "calls") {
                    if (!(ls >> e.call_bound) || e.call_bound == 0) {
                        return std::unexpected(std::format("line {}: invalid calls bound", lineno));
                    }
                } else if (tok == "expect_axiom") {
                    std::string hex;
                    if (!(ls >> hex)) return std::unexpected(std::format("line {}: expect_axiom needs 64-hex digest", lineno));
                    auto dg = parse_hex_digest(hex);
                    if (!dg) return std::unexpected(std::format("line {}: invalid 64-hex expect_axiom digest", lineno));
                    e.expect_axiom = *dg;
                } else {
                    return std::unexpected(std::format("line {}: unknown @edge token '{}'", lineno, tok));
                }
            }
            M.edges.push_back(std::move(e));
        } else if (kw == "@budget") {
            std::string tok;
            while (ls >> tok) {
                const size_t eq = tok.find('=');
                if (eq == std::string::npos) return std::unexpected(std::format("line {}: @budget expects key=value", lineno));
                const std::string_view k(tok.data(), eq), v(tok.data() + eq + 1, tok.size() - eq - 1);
                if (k == "wcet") {
                    auto u = tcb_detail::parse_uint(v);
                    if (!u) return std::unexpected(std::format("line {}: bad wcet value", lineno));
                    M.budget.max_wcet_cycles = *u;
                } else if (k == "stack") {
                    auto u = tcb_detail::parse_uint(v);
                    if (!u) return std::unexpected(std::format("line {}: bad stack value", lineno));
                    M.budget.max_stack_bytes = *u;
                } else if (k == "zero_alloc") {
                    M.budget.require_zero_alloc = (v == "1" || v == "true");
                } else if (k == "allow_caps") {
                    uint32_t mask = 0;
                    if (v != "none") {
                        size_t pos = 0;
                        while (pos <= v.size()) {
                            size_t cm = v.find(',', pos);
                            if (cm == std::string_view::npos) cm = v.size();
                            const std::string_view cap = v.substr(pos, cm - pos);
                            bool found = false;
                            for (size_t bi = 0; bi < kCapAllTokenCount; ++bi) {
                                if (kCapTokens[bi] == cap) {
                                    mask |= (1u << bi);
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) return std::unexpected(std::format("line {}: unknown capability '{}'", lineno, cap));
                            pos = cm + 1;
                        }
                    }
                    M.budget.allowed_caps = mask;
                } else {
                    return std::unexpected(std::format("line {}: unknown @budget key '{}'", lineno, k));
                }
            }
        } else {
            return std::unexpected(std::format("line {}: unknown manifest directive '{}'", lineno, kw));
        }
    }
    return M;
}

// Verify a single unit node through the full zero-trust pipeline (with optional HMAC ProofCache acceleration).
inline UnitProofBundle verify_node_bundle(const NodeSpec& spec, ProofCache* cache, std::mutex* cache_mu) {
    UnitProofBundle B;
    B.id = spec.id;
    const auto t0 = std::chrono::steady_clock::now();

    std::string src = spec.source;
    if (src.empty()) {
        std::ifstream f(spec.path, std::ios::binary);
        if (!f) {
            B.error = std::format("cannot read '{}'", spec.path.string());
            return B;
        }
        std::ostringstream ss;
        ss << f.rdbuf();
        src = ss.str();
    }
    auto parsed = parse_jots(src);
    if (!parsed) {
        B.error = std::format("parse failed: {}", parsed.error().str());
        return B;
    }
    if (!spec.path.empty() && parsed->find("import") != nullptr) {
        auto merged = resolve_imports(std::move(*parsed), spec.path);
        if (!merged) {
            B.error = std::format("import resolution failed: {}", merged.error().message);
            return B;
        }
        B.ir = std::move(*merged);
    } else {
        B.ir = std::move(*parsed);
    }
    if (const Directive* ud = B.ir.find("unit")) B.unit_name = ud->header;
    B.ir_root = merkle_root(B.ir);
    B.axiom_digest = compute_axiom_digest(B.ir);

    const IrCheckResult irc = verify_ir(B.ir);
    if (!irc.ok) {
        B.error = "verify_ir rejected";
        if (!irc.diagnostics.empty()) B.error += ": " + irc.diagnostics[0].code + " (" + irc.diagnostics[0].message + ")";
        return B;
    }
    B.contract = irc.contract;

    // Fast path: HMAC-authenticated ProofCache lookup (still re-verifies Minimal TCB on code bytes!).
    if (cache != nullptr) {
        const Digest key = ProofCache::cache_key(B.ir_root);
        std::optional<CacheEntry> hit;
        if (cache_mu != nullptr) {
            std::lock_guard<std::mutex> lk(*cache_mu);
            hit = cache->get(key, B.ir_root);
        } else {
            hit = cache->get(key, B.ir_root);
        }
        if (hit && hit->cert.verified && hit->hybrid.verified && hit->cert.sha256_ir == B.ir_root) {
            B.code = std::move(hit->code);
            B.cert = std::move(hit->cert);
            B.hybrid = std::move(hit->hybrid);
            B.from_cache = true;
            B.ok = true;
        }
    }

    if (!B.ok) {
        auto comp = compile_unit(B.ir);
        if (!comp) {
            B.error = "compile_unit failed: " + comp.error();
            return B;
        }
        B.code = std::move(comp->code);
        B.cert = certify_unit(B.ir, B.code);
        if (!B.cert.verified) {
            B.error = "JOT-CERT/6 rejected";
            if (!B.cert.diagnostics.empty()) B.error += ": " + B.cert.diagnostics[0].code;
            return B;
        }
        B.hybrid = verify_hybrid(B.ir, B.code, B.cert);
        if (!B.hybrid.verified) {
            B.error = "JOT-HYBRID/8 rejected";
            return B;
        }
        B.from_cache = false;
        B.ok = true;

        if (cache != nullptr) {
            CacheEntry ce;
            ce.key = ProofCache::cache_key(B.ir_root);
            ce.ir_root = B.ir_root;
            ce.unit_name = B.unit_name;
            ce.template_name = comp->template_name;
            ce.abi = uint32_t(abi::KernelAbi::WaveGeneric);
            ce.code = B.code;
            ce.cert = B.cert;
            ce.hybrid = B.hybrid;
            ce.build = std::format("{}|{}", kHybridVerifierSchema, kHostSiliconTarget);
            if (cache_mu != nullptr) {
                std::lock_guard<std::mutex> lk(*cache_mu);
                (void)cache->put(std::move(ce));
            } else {
                (void)cache->put(std::move(ce));
            }
        }
    }

    B.granted_caps = B.cert.granted_caps;
    B.used_caps = B.cert.used_caps;
    B.zero_alloc = B.cert.rt.zero_alloc;
    B.self_wcet_cycles = B.cert.wcet_upper_cycles != 0 ? B.cert.wcet_upper_cycles : uint64_t(B.cert.inst_count);
    B.self_stack_bytes = std::max<uint64_t>(B.cert.call_graph_max_stack, uint64_t(B.cert.frame_bytes) + 64u);
    B.verify_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return B;
}

// Independent Zero-Trust Compositional Graph TCB (JOT-COMP-CERT/1).
// Verifies every node's cryptographic certificate, edge contract digests, DAG acyclicity,
// capability attenuation, zero_alloc propagation, compositional WCET sum, and max stack depth.
inline CompLinkCertificate link_verified_graph(const GraphManifest& manifest, const std::vector<UnitProofBundle>& bundles) {
    CompLinkCertificate C;
    C.graph_name = manifest.name;
    C.node_count = bundles.size();
    C.edge_count = manifest.edges.size();

    auto bad = [&](const char* code, std::string where, std::string msg) {
        C.diagnostics.push_back(Diagnostic{code, std::move(where), std::move(msg)});
    };

    if (bundles.empty()) {
        bad("comp.empty_graph", manifest.name, "compositional graph contains zero units");
        C.cert_digest = compute_comp_cert_digest(C);
        return C;
    }

    std::map<std::string, size_t> id_to_idx;
    for (size_t i = 0; i < bundles.size(); ++i) {
        const UnitProofBundle& b = bundles[i];
        if (b.id.empty() || !id_to_idx.emplace(b.id, i).second) {
            bad("comp.duplicate_node", b.id, "empty or duplicate node id in graph");
            continue;
        }
        if (b.from_cache) ++C.cached_nodes;
        else ++C.reverified_nodes;
        C.total_fn_spans += std::max<size_t>(1, b.cert.fn_spans.size());

        // Zero-trust re-check of every unit's certificate & code binding
        if (!b.ok || !b.cert.verified || !certificate_intact(b.cert)) {
            bad("comp.unverified_node", b.id, b.error.empty() ? "node failed JOT-CERT/6 verification" : b.error);
            continue;
        }
        if (sha256(b.code) != b.cert.sha256_code || b.cert.sha256_ir != b.ir_root) {
            bad("comp.code_binding_mismatch", b.id, "code or IR root does not match JOT-CERT/6 certificate");
            continue;
        }
        if (!b.hybrid.verified || !hybrid_report_intact(b.hybrid) || !hybrid_report_minted(b.hybrid) || b.hybrid.sha256_ir != b.ir_root ||
            b.hybrid.sha256_code != b.cert.sha256_code || b.hybrid.cert_digest != b.cert.cert_digest) {
            bad("comp.hybrid_mismatch", b.id, "JOT-HYBRID/8 report is missing, tampered, or unbound");
            continue;
        }
    }

    // Build adjacency list & validate edge contract bindings
    std::vector<std::vector<std::pair<size_t, uint64_t>>> adj(bundles.size());
    std::vector<size_t> indeg(bundles.size(), 0);
    for (const EdgeSpec& e : manifest.edges) {
        const auto it_from = id_to_idx.find(e.from);
        const auto it_to = id_to_idx.find(e.to);
        if (it_from == id_to_idx.end() || it_to == id_to_idx.end()) {
            bad("comp.missing_node", e.from + "->" + e.to, "edge references an undeclared node");
            continue;
        }
        if (e.call_bound == 0) {
            bad("comp.bad_edge", e.from + "->" + e.to, "edge call_bound must be >= 1");
            continue;
        }
        const UnitProofBundle& callee = bundles[it_to->second];
        if (e.expect_axiom && *e.expect_axiom != callee.axiom_digest) {
            bad("comp.axiom_mismatch", e.from + "->" + e.to,
                std::format("callee '{}' L0 @axiom digest {} != expected {}", e.to, to_hex(callee.axiom_digest).substr(0, 16),
                            to_hex(*e.expect_axiom).substr(0, 16)));
            continue;
        }
        adj[it_from->second].emplace_back(it_to->second, e.call_bound);
        ++indeg[it_to->second];
    }

    // Topological sort (Kahn's algorithm) to prove DAG acyclicity
    std::queue<size_t> q;
    for (size_t i = 0; i < bundles.size(); ++i) {
        if (indeg[i] == 0) q.push(i);
    }
    std::vector<size_t> order;
    order.reserve(bundles.size());
    while (!q.empty()) {
        const size_t u = q.front();
        q.pop();
        order.push_back(u);
        for (const auto& [v, _] : adj[u]) {
            if (--indeg[v] == 0) q.push(v);
        }
    }
    if (order.size() != bundles.size()) {
        bad("comp.cycle_detected", manifest.name, "cyclic dependency detected across compositional units");
        C.cert_digest = compute_comp_cert_digest(C);
        return C;
    }

    // Bottom-up compositional propagation (reverse topo order: callees before callers)
    std::vector<uint64_t> trans_wcet(bundles.size(), 0);
    std::vector<uint64_t> trans_stack(bundles.size(), 0);
    std::vector<uint32_t> trans_caps(bundles.size(), 0);
    std::vector<bool> trans_za(bundles.size(), true);

    for (size_t k = order.size(); k-- > 0;) {
        const size_t u = order[k];
        const UnitProofBundle& b = bundles[u];
        uint64_t wc = b.self_wcet_cycles;
        uint64_t max_child_stack = 0;
        uint32_t caps = b.used_caps | b.granted_caps;
        bool za = b.zero_alloc;
        for (const auto& [v, calls] : adj[u]) {
            caps |= trans_caps[v];
            za = za && trans_za[v];
            max_child_stack = std::max(max_child_stack, trans_stack[v]);
            if (trans_wcet[v] != 0 && calls > (std::numeric_limits<uint64_t>::max() - wc) / trans_wcet[v]) {
                wc = std::numeric_limits<uint64_t>::max();
            } else {
                wc += calls * trans_wcet[v];
            }
        }
        trans_wcet[u] = wc;
        trans_stack[u] = b.self_stack_bytes + max_child_stack;
        trans_caps[u] = caps;
        trans_za[u] = za;

        if ((caps & ~manifest.budget.allowed_caps) != 0) {
            bad("comp.cap_escalation", b.id,
                std::format("transitive capabilities ({}) exceed graph envelope ({})", cap_mask_text(caps),
                            cap_mask_text(manifest.budget.allowed_caps)));
        }
        if (manifest.budget.require_zero_alloc && !za) {
            bad("comp.zero_alloc_violation", b.id, "graph requires proof.zero_alloc() across all transitive callees");
        }
        if (manifest.budget.max_wcet_cycles > 0 && wc > manifest.budget.max_wcet_cycles) {
            bad("comp.wcet_exceeded", b.id,
                std::format("compositional WCET {} exceeds graph budget {}", wc, manifest.budget.max_wcet_cycles));
        }
        if (manifest.budget.max_stack_bytes > 0 && trans_stack[u] > manifest.budget.max_stack_bytes) {
            bad("comp.stack_exceeded", b.id,
                std::format("compositional stack {} B exceeds graph budget {} B", trans_stack[u], manifest.budget.max_stack_bytes));
        }
    }

    // Assemble canonical summaries & graph Merkle root
    C.aggregate_zero_alloc = true;
    for (size_t idx : order) C.topo_order.push_back(bundles[idx].id);
    for (size_t i = 0; i < bundles.size(); ++i) {
        const UnitProofBundle& b = bundles[i];
        C.aggregate_caps |= trans_caps[i];
        C.aggregate_zero_alloc = C.aggregate_zero_alloc && trans_za[i];
        C.aggregate_max_wcet = std::max(C.aggregate_max_wcet, trans_wcet[i]);
        C.aggregate_max_stack = std::max(C.aggregate_max_stack, trans_stack[i]);
        C.summaries.push_back(NodeLinkSummary{
            b.id, b.unit_name, b.axiom_digest, b.ir_root, b.cert.sha256_code, b.cert.cert_digest,
            b.self_wcet_cycles, trans_wcet[i], b.self_stack_bytes, trans_stack[i], trans_caps[i], trans_za[i], b.from_cache
        });
    }
    std::sort(C.summaries.begin(), C.summaries.end(), [](const NodeLinkSummary& a, const NodeLinkSummary& b) { return a.id < b.id; });

    Sha256 mh;
    mh.update(kCompCertSchema);
    mh.update_u64(C.graph_name.size());
    mh.update(C.graph_name);
    mh.update_u64(C.summaries.size());
    for (const NodeLinkSummary& s : C.summaries) {
        mh.update_u64(s.id.size());
        mh.update(s.id);
        mh.update(std::span<const uint8_t>(s.axiom_digest));
        mh.update(std::span<const uint8_t>(s.ir_root));
        mh.update(std::span<const uint8_t>(s.sha256_code));
        mh.update(std::span<const uint8_t>(s.cert_digest));
    }
    mh.update_u64(manifest.edges.size());
    for (const EdgeSpec& e : manifest.edges) {
        mh.update_u64(e.from.size());
        mh.update(e.from);
        mh.update_u64(e.to.size());
        mh.update(e.to);
        mh.update_u64(e.call_bound);
    }
    mh.update_u32(C.aggregate_caps);
    mh.update_u64(C.aggregate_max_wcet);
    mh.update_u64(C.aggregate_max_stack);
    C.graph_merkle_root = mh.finish();

    C.verified = C.diagnostics.empty();
    C.cert_digest = compute_comp_cert_digest(C);
    return C;
}

struct CompBuildResult {
    std::vector<UnitProofBundle> bundles;
    CompLinkCertificate cert;
    double total_ms = 0.0;
};

// Parallel multi-core compositional verification & linking over a GraphManifest.
inline CompBuildResult verify_and_link_graph(const GraphManifest& manifest, ProofCache* cache = nullptr, unsigned max_threads = 0) {
    const auto t0 = std::chrono::steady_clock::now();
    CompBuildResult R;
    R.bundles.resize(manifest.nodes.size());

    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 2;
    unsigned nth = max_threads == 0 ? std::min<unsigned>(hw, 8u) : std::min<unsigned>(max_threads, 16u);
    nth = std::min<unsigned>(nth, unsigned(std::max<size_t>(1, manifest.nodes.size())));

    std::atomic<size_t> next_idx{0};
    std::mutex cache_mu;
    auto worker = [&]() {
        for (;;) {
            const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (i >= manifest.nodes.size()) break;
            R.bundles[i] = verify_node_bundle(manifest.nodes[i], cache, &cache_mu);
        }
    };
    if (nth <= 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nth);
        for (unsigned t = 0; t < nth; ++t) pool.emplace_back(worker);
        for (std::thread& th : pool) th.join();
    }

    R.cert = link_verified_graph(manifest, R.bundles);
    R.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return R;
}

// Zero-Trust Multi-Unit Native Runtime: seals every certified unit in a JOT-COMP-CERT/1 graph into W^X RX memory.
class CompositionalRuntime {
public:
    static std::expected<CompositionalRuntime, std::string> load(const CompBuildResult& built) {
        if (!comp_cert_intact(built.cert)) {
            return std::unexpected("JOT-COMP-CERT/1 certificate is not verified or intact");
        }
        CompositionalRuntime rt;
        for (const UnitProofBundle& b : built.bundles) {
            if (!b.ok || sha256(b.code) != b.cert.sha256_code) {
                return std::unexpected("node '" + b.id + "' failed SHA-256 code binding check");
            }
            auto eu = ExecutableUnit::load(b.code, b.cert, abi::KernelAbi::WaveGeneric, 64);
            if (!eu) return std::unexpected("ExecutableUnit::load failed for '" + b.id + "': " + eu.error());
            rt.units_.emplace(b.id, Entry{std::move(*eu), b.contract});
        }
        rt.graph_root_ = built.cert.graph_merkle_root;
        return rt;
    }

    std::expected<GenericResult, std::string> call_pure(const std::string& node_id, std::span<const GenericArg> args) const {
        auto it = units_.find(node_id);
        if (it == units_.end()) return std::unexpected("unknown compositional node '" + node_id + "'");
        return ffi_call_wave_generic(it->second.unit, it->second.contract, args);
    }

    size_t size() const noexcept { return units_.size(); }
    const Digest& graph_root() const noexcept { return graph_root_; }

private:
    struct Entry {
        ExecutableUnit unit;
        IrContract contract;
    };
    std::map<std::string, Entry> units_;
    Digest graph_root_{};
};

}  // namespace jot::comp
