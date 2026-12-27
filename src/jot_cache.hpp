// jot_cache.hpp -- size-capped LRU Merkle proof cache (Phase 1, Slice 1B)
//
// A verified unit is keyed by
//
//     key = SHA-256( "JOT-CACHE/6" || merkle_root(ir) || kVerifierBuildDigest || kHostSiliconTarget )
//
// so any change to the IR, to the verifier's obligation set (TCB certificate format +
// hybrid-verifier schema) or to the silicon target yields a different key.
//
// On-disk layout (default directory `.jot-cache`):
//
//   index.bin        64-byte header + N x 64-byte records + SHA-256 trailer, rewritten
//                    atomically (temp file + MoveFileExW(REPLACE_EXISTING | WRITE_THROUGH); on Linux
//                    temp file + fsync + rename(2) + fsync of the directory).
//                      header : "JOTCIDX1" | u32 version | u32 record_size | u64 count |
//                               u64 next_seq | 32 B verifier build digest
//                      record : 32 B key | u64 last_access_seq | u32 blob_size | u32 flags | 16 B zero
//   <hex_key>.jcert  one authenticated blob per entry ("JOTCERT1" | u32 blob version | "JOT-CACHE/6" ...
//                    HMAC-SHA256 trailer under the user's cache key): code bytes, VerificationCertificate fields + digest (JOT-CERT/6:
//                    incl. uses_call_graph, fn_count, call_graph_depth, call_graph_max_stack, fn_spans, and the
//                    Phase 2.4 granted_caps, used_caps, uses_cap_gate, cap_gate_offset, cap_slot_offset,
//                    uses_watchdog; Phase 4.3 local.buf bytes and Phase 4.4B parallel worker table when
//                    present), Tier 1/2/3 verdicts / proofs /
//                    timings, the report binding (IR root, code hash, certificate digest, report
//                    digest), the Silicon Provenance Map (interned L2/L0 strings) and build provenance.
//   .jot-*.tmp       in-flight atomic writes of this cache (the only temp files it ever deletes), each under a
//                    random name and created exclusively.
//
// Cache key (Phase 4.6B): 256 bits from the OS CSPRNG in one file per user, `%LOCALAPPDATA%\jot\proof-cache.key`
// (protected ACL: this user only) or `$XDG_STATE_HOME/jot/proof-cache.key` / `~/.local/state/jot/proof-cache.key`
// (0600 in a 0700 directory). It is deliberately NOT inside the cache directory: a `.jot-cache` that arrives with
// a checkout or an archive could bring its own key and authenticate a forged verdict with it. Without a usable key
// file the process falls back to a private random key, so its entries are good for that process only.
//
// Concurrency: every operation that reads-modifies-writes the index runs under a per-directory
// named kernel mutex (no lock file; on Linux flock(2) on the directory itself plus an in-process
// recursive mutex) and first adopts the committed on-disk index, so concurrent writers (threads,
// processes, several ProofCache objects) never lose each other's updates.
//
// Quota: when the cache exceeds max_bytes (default 64 MiB; any value >= 4 KiB, e.g. 8 KiB in
// tests) the least-recently-used entries are evicted down to an 85 % watermark (the entry just
// written is kept unless it alone exceeds max_bytes). The cap is also enforced on open, so a
// cache reopened with a smaller max_bytes is trimmed immediately.
//
// Zero trust: get() never believes a blob. Before anything is decoded, the blob's HMAC must match over the cache
// key, the verifier build digest, the hybrid schema and every payload byte (IR root, code, certificate, all three
// tiers): the tier verdicts cannot be re-derived cheaply, so only this user's own cache writer may vouch for them.
// It then re-checks the key and IR root binding, sha256(code) == cert.sha256_code, re-runs the Minimal TCB
// (reverify_machine_code: the certificate's own frame / call-graph / function-span policy) and requires
// certificate_intact() plus an
// identical certificate digest, and requires the hybrid report to be intact and bound to the
// expected IR root, these code bytes and that certificate. Any failure evicts the entry and
// reports a miss. put() refuses a report that is not bound to the entry it is stored with or
// that this process did not mint (HybridVerifyReport::mint_mac), and both directions refuse an
// ABI tag that is a probe, undefined, or inconsistent with the certificate's frame / store facts.
#pragma once

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// windows.h first
#include <aclapi.h>
#include <sddl.h>
#pragma comment(lib, "advapi32.lib")
#undef small  // <rpcndr.h>: a macro for char
#else
#include <errno.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#endif

#include "jot_crypto.hpp"
#include "jot_hybrid_verify.hpp"
#include "jot_ir.hpp"
#include "jot_tcb.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace jot {

inline constexpr uint64_t kProofCacheDefaultMaxBytes = 64ull << 20;
inline constexpr uint64_t kProofCacheMinBytes = 4096;
inline constexpr uint32_t kProofCacheIndexVersion = 1;
inline constexpr uint32_t kProofCacheRecordSize = 64;
inline constexpr uint32_t kProofCacheBlobVersion = 4;
inline constexpr std::string_view kProofCacheDefaultDir = ".jot-cache";
// Phase 2.4 cache schema. The numeric blob container version stays 4 (the "JOTCERT1" framing is unchanged); the
// schema tag written right after it, the cache key and the verifier build digest all name JOT-CACHE/6 (the
// certificate record gained the JOT-CERT/6 capability fields), so an entry written by an earlier build is never
// looked up (different key) nor decoded (schema mismatch).
inline constexpr std::string_view kProofCacheSchema = "JOT-CACHE/6";

// Digest of everything that defines "what was proven": the TCB certificate format, the
// hybrid verifier's obligation schema and the cache format itself.
inline Digest verifier_build_digest() {
    Sha256 h;
    h.update("JOT-VERIFIER-BUILD/1");
    h.update(kCertSchema);
    h.update(kHybridVerifierSchema);
    h.update(kProofCacheSchema);
    // Phase 4.4.5: the Phase 4.3 / 4.4 obligations (local.buf frames, cap ops 9..38, the cap.parallel_for worker table and
    // its race / WCET-blocking rules) change "what was proven" without a certificate schema bump: entries of earlier
    // builds miss (the record schema JOT-CACHE/6 itself is unchanged).
    h.update("p43_p44 local.buf parallel_for(race_write,model-run) wcet(blocking_cap)");
    // Phase 4.6B: entries carry an HMAC trailer; the wave.while exit condition is assumed only where the budget cannot end the loop.
    h.update("p46b cache(hmac-sha256) while-exit(budget)");
    // Phase 4.7A: capability operations 39..53, the offset-slice kinds r / w and the scaled record lengths of cap_extent().
    h.update("p47a cap-ops(39..53) cap-extent(r,w,shift)");
    // Phase 4.7B: @const table arguments, inferred index bounds, region subtyping, step budgets up to 2^40, O(1) element accesses
    // and cap.parallel_for inside an @fn.
    h.update("p47b const-args guards subtyping steps(2^40) elem(4096) parallel_for(fn)");
    // Phase 4.9B: capability operations 55..63 (the freestanding HAL) and their admission under zero_alloc / wcet_cycles.
    h.update("p49b cap-ops(55..63) wcet(hal=200) zero_alloc(serial,irq,mmio)");
    // Phase 4.10C: capability operations 64..71 (child processes, the sealed loader) and the 128-bit operation sets of Tier 1.
    h.update("p410c cap-ops(64..71) cap-op-set(128) hosted(proc,exec)");
    // v0.1.1: Language Core v2 -- call.table static-allowlist CFI dispatch, region.slice/slice_mut, f16/bf16 IEEE-754 casts.
    h.update("v011 call.table(cfi) region.slice(bounds) cast(f16,bf16)");
    // v0.1.2: native graphics window/audio, sandbox-confined zero-copy read-only mmap & lock-free atomics (ops 72..82).
    h.update("v012 cap-ops(72..82) hosted(win,mmap,atomic)");
    // v0.1.3: bare-metal Ring-3 hardware iretq/syscall/sysret (op 83) + PCIe/VBE HAL port allowlist.
    h.update("v013 hal(ring3_exec=83,pcie=0xcf8..0xcff,vbe=0x1ce..0x1cf)");
    // v0.1.4: zero-trust host-to-GPU capability bridge (ops 84..89), SPIR-V 1.3 compute backend, PTX mma.sync lowering, reverse-mode autodiff.
    h.update("v014 gpu(84..89) spirv13 mma.sync autodiff");
    return h.finish();
}

inline Digest proof_cache_key(const Digest& ir_root) {
    Sha256 h;
    h.update(kProofCacheSchema);
    h.update(ir_root);
    h.update(verifier_build_digest());
    h.update(kHostSiliconTarget);
    return h.finish();
}

struct CachedProvenance {
    uint64_t pc_offset = 0;
    std::string layer2_op, layer0_axiom, asm_desc;
};

struct CacheEntry {
    Digest key{};
    Digest ir_root{};
    std::string unit_name;
    std::string template_name;
    uint32_t abi = 0;
    std::vector<uint8_t> code;
    VerificationCertificate cert;  // on get(): the freshly re-derived TCB certificate (with listing)
    HybridVerifyReport hybrid;
    std::vector<CachedProvenance> provenance;
    std::string build;  // build provenance: verifier schema | silicon target
};

namespace cache_detail {

struct Writer {
    std::vector<uint8_t> b;
    void u8(uint8_t v) { b.push_back(v); }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) b.push_back(uint8_t(v >> (8 * i)));
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) b.push_back(uint8_t(v >> (8 * i)));
    }
    void f64(double v) { u64(std::bit_cast<uint64_t>(v)); }
    void raw(std::span<const uint8_t> s) { b.insert(b.end(), s.begin(), s.end()); }
    void raw(std::string_view s) { b.insert(b.end(), s.begin(), s.end()); }
    void str(std::string_view s) {
        u32(uint32_t(s.size()));
        raw(s);
    }
    void bytes(std::span<const uint8_t> s) {
        u32(uint32_t(s.size()));
        raw(s);
    }
    void digest(const Digest& d) { raw(std::span<const uint8_t>(d)); }
};

struct Reader {
    std::span<const uint8_t> b;
    size_t p = 0;
    bool ok = true;
    bool need(size_t n) {
        if (!ok || b.size() - p < n) ok = false;
        return ok;
    }
    uint8_t u8() { return need(1) ? b[p++] : uint8_t(0); }
    uint32_t u32() {
        if (!need(4)) return 0;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= uint32_t(b[p++]) << (8 * i);
        return v;
    }
    uint64_t u64() {
        if (!need(8)) return 0;
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= uint64_t(b[p++]) << (8 * i);
        return v;
    }
    double f64() { return std::bit_cast<double>(u64()); }
    std::string str() {
        const uint32_t n = u32();
        if (!need(n)) return {};
        std::string s(reinterpret_cast<const char*>(b.data() + p), n);
        p += n;
        return s;
    }
    std::vector<uint8_t> bytes() {
        const uint32_t n = u32();
        if (!need(n)) return {};
        std::vector<uint8_t> v(b.begin() + std::ptrdiff_t(p), b.begin() + std::ptrdiff_t(p + n));
        p += n;
        return v;
    }
    Digest digest() {
        Digest d{};
        if (!need(32)) return d;
        std::memcpy(d.data(), b.data() + p, 32);
        p += 32;
        return d;
    }
    // Bounded element count (each element needs at least `min_bytes`).
    std::optional<uint32_t> count(size_t min_bytes) {
        const uint32_t n = u32();
        if (!ok || uint64_t(n) * min_bytes > b.size() - p) {
            ok = false;
            return std::nullopt;
        }
        return n;
    }
};

inline void put_tier(Writer& w, const TierReport& t) {
    w.str(t.name);
    w.u8(t.pass ? 1 : 0);
    w.f64(t.elapsed_us);
    w.str(t.summary);
    w.u64(t.obligations);
    w.u32(uint32_t(t.proofs.size()));
    for (const auto& p : t.proofs) w.str(p);
    w.u32(uint32_t(t.diagnostics.size()));
    for (const auto& d : t.diagnostics) {
        w.str(d.code);
        w.str(d.where);
        w.str(d.message);
    }
}

inline TierReport get_tier(Reader& r) {
    TierReport t;
    t.name = r.str();
    t.pass = r.u8() != 0;
    t.elapsed_us = r.f64();
    t.summary = r.str();
    t.obligations = r.u64();
    if (auto n = r.count(4)) {
        for (uint32_t i = 0; i < *n && r.ok; ++i) t.proofs.push_back(r.str());
    }
    if (auto n = r.count(12)) {
        for (uint32_t i = 0; i < *n && r.ok; ++i) {
            Diagnostic d;
            d.code = r.str();
            d.where = r.str();
            d.message = r.str();
            t.diagnostics.push_back(std::move(d));
        }
    }
    return t;
}

inline bool has_local(const VerificationCertificate& c) noexcept {
    return c.local_bytes != 0 || std::any_of(c.fn_spans.begin(), c.fn_spans.end(), [](const FunctionSpan& s) { return s.local_bytes != 0; });
}

inline std::vector<uint8_t> encode_blob(const CacheEntry& e) {
    Writer w;
    w.raw(std::string_view("JOTCERT1"));
    w.u32(kProofCacheBlobVersion);
    w.str(kProofCacheSchema);
    w.digest(e.key);
    w.digest(e.ir_root);
    w.str(e.unit_name);
    w.str(e.template_name);
    w.u32(e.abi);
    w.bytes(e.code);
    // VerificationCertificate (all digest-bound fields + the digest)
    const VerificationCertificate& c = e.cert;
    w.digest(c.sha256_code);
    w.digest(c.sha256_ir);
    w.u64(c.code_size);
    w.u64(c.inst_count);
    w.u32(uint32_t(c.used_gprs) | (uint32_t(c.used_vecs) << 16));
    w.u8(c.writes_memory ? 1 : 0);
    w.u8(c.uses_spill_frame ? 1 : 0);
    w.u32(uint32_t(c.saved_gprs) | (uint32_t(c.saved_xmms) << 16));
    w.u32(c.frame_bytes);
    w.u32(c.scratch_bytes);
    w.u8(c.uses_nt_stores ? 1 : 0);
    // JOT-CERT/5: multi-function buffer + static call graph
    w.u8(c.uses_call_graph ? 1 : 0);
    w.u32(c.fn_count);
    w.u32(c.call_graph_depth);
    w.u32(c.call_graph_max_stack);
    w.u32(uint32_t(c.fn_spans.size()));
    for (const FunctionSpan& s : c.fn_spans) {
        w.str(s.name);
        w.u32(s.offset);
        w.u32(s.size);
        w.u8(uint8_t((s.has_spill_frame ? 1u : 0u) | (s.spill_auto ? 2u : 0u)));
        w.u32(s.max_scratch);
        w.u32(uint32_t(s.expected_gprs) | (uint32_t(s.expected_xmms) << 16));
    }
    w.u32(uint32_t(c.fn_stack_bytes.size()));
    for (uint32_t b : c.fn_stack_bytes) w.u32(b);
    // JOT-CERT/6: capability lattice + sealed capability gate
    w.u32(c.granted_caps);
    w.u32(c.used_caps);
    w.u8(uint8_t((c.uses_cap_gate ? 1u : 0u) | (c.uses_watchdog ? 2u : 0u) | (c.rt.any() ? 4u : 0u) | (c.parallel_workers.empty() ? 0u : 8u) | (has_local(c) ? 16u : 0u)));
    w.u32(c.cap_gate_offset);
    w.u32(c.cap_slot_offset);
    if (c.rt.any()) {  // Phase 4.1A: real-time requirements (flag bit 4)
        w.u8(c.rt.zero_alloc ? 1 : 0);
        w.u64(c.rt.wcet_budget);
        w.u8(uint8_t(c.rt.ctx_gpr));
        for (uint64_t v : c.rt.gpr_max) w.u64(v);
        w.u32(uint32_t(c.rt.arg_max.size()));
        for (uint64_t v : c.rt.arg_max) w.u64(v);
        w.u64(c.wcet_upper_cycles);
    }
    if (!c.parallel_workers.empty()) {  // Phase 4.4B: the parallel worker table (flag bit 8)
        w.u32(uint32_t(c.parallel_workers.size()));
        for (const ParallelSlot& p : c.parallel_workers) {
            w.u32(p.span);
            w.u64(p.in_bytes);
            w.u64(p.out_bytes);
        }
    }
    if (has_local(c)) {  // Phase 4.3 local.buf areas (flag bit 16; digest-bound, re-derived by reverify_machine_code)
        w.u32(c.local_bytes);
        for (const FunctionSpan& s : c.fn_spans) w.u32(s.local_bytes);
    }
    w.u8(c.verified ? 1 : 0);
    w.digest(c.cert_digest);
    // Hybrid verifier verdicts
    put_tier(w, e.hybrid.tier1);
    put_tier(w, e.hybrid.tier2);
    put_tier(w, e.hybrid.tier3);
    w.f64(e.hybrid.elapsed_us);
    w.u8(e.hybrid.verified ? 1 : 0);
    // Report binding: what the verdicts above were derived from (+ their digest)
    w.digest(e.hybrid.sha256_ir);
    w.digest(e.hybrid.sha256_code);
    w.digest(e.hybrid.cert_digest);
    w.digest(e.hybrid.report_digest);
    // Silicon Provenance Map (L2 / L0 strings interned: they repeat per instruction) + build provenance
    std::vector<std::string_view> table;
    auto intern = [&](std::string_view v) {
        for (size_t i = 0; i < table.size(); ++i) {
            if (table[i] == v) return uint32_t(i);
        }
        table.push_back(v);
        return uint32_t(table.size() - 1);
    };
    std::vector<std::pair<uint32_t, uint32_t>> refs;
    for (const auto& p : e.provenance) refs.emplace_back(intern(p.layer2_op), intern(p.layer0_axiom));
    w.u32(uint32_t(table.size()));
    for (std::string_view t : table) w.str(t);
    w.u32(uint32_t(e.provenance.size()));
    for (size_t i = 0; i < e.provenance.size(); ++i) {
        w.u32(uint32_t(e.provenance[i].pc_offset));
        w.u32(refs[i].first);
        w.u32(refs[i].second);
        w.str(e.provenance[i].asm_desc);
    }
    w.str(e.build);
    const Digest t = sha256(std::span<const uint8_t>(w.b));
    w.digest(t);
    return std::move(w.b);
}

// Parses the payload of a blob (everything before its 32-byte trailer), which the caller has checked.
inline std::optional<CacheEntry> decode_body(std::span<const uint8_t> body) {
    if (body.size() < 8 + 4) return std::nullopt;
    if (std::memcmp(body.data(), "JOTCERT1", 8) != 0) return std::nullopt;
    Reader r{body, 8};
    if (r.u32() != kProofCacheBlobVersion || r.str() != kProofCacheSchema || !r.ok) return std::nullopt;
    CacheEntry e;
    e.key = r.digest();
    e.ir_root = r.digest();
    e.unit_name = r.str();
    e.template_name = r.str();
    e.abi = r.u32();
    e.code = r.bytes();
    VerificationCertificate& c = e.cert;
    c.sha256_code = r.digest();
    c.sha256_ir = r.digest();
    c.code_size = r.u64();
    c.inst_count = r.u64();
    const uint32_t regs = r.u32();
    c.used_gprs = uint16_t(regs & 0xFFFFu);
    c.used_vecs = uint16_t(regs >> 16);
    c.writes_memory = r.u8() != 0;
    c.uses_spill_frame = r.u8() != 0;
    const uint32_t frame_regs = r.u32();
    c.saved_gprs = uint16_t(frame_regs & 0xFFFFu);
    c.saved_xmms = uint16_t(frame_regs >> 16);
    c.frame_bytes = r.u32();
    c.scratch_bytes = r.u32();
    c.uses_nt_stores = r.u8() != 0;
    c.uses_call_graph = r.u8() != 0;
    c.fn_count = r.u32();
    c.call_graph_depth = r.u32();
    c.call_graph_max_stack = r.u32();
    if (auto n = r.count(4 + 4 + 4 + 1 + 4 + 4)) {
        if (*n > kMaxUnitFunctionSpans + 1) return std::nullopt;  // + 1: the capability gate
        for (uint32_t i = 0; i < *n && r.ok; ++i) {
            FunctionSpan s;
            s.name = r.str();
            s.offset = r.u32();
            s.size = r.u32();
            const uint8_t flags = r.u8();
            if (flags > 3) return std::nullopt;
            s.has_spill_frame = (flags & 1u) != 0;
            s.spill_auto = (flags & 2u) != 0;
            s.max_scratch = r.u32();
            const uint32_t masks = r.u32();
            s.expected_gprs = uint16_t(masks & 0xFFFFu);
            s.expected_xmms = uint16_t(masks >> 16);
            c.fn_spans.push_back(std::move(s));
        }
    }
    if (auto n = r.count(4)) {
        if (*n > kMaxUnitFunctionSpans + 1) return std::nullopt;
        for (uint32_t i = 0; i < *n && r.ok; ++i) c.fn_stack_bytes.push_back(r.u32());
    }
    c.granted_caps = r.u32();
    c.used_caps = r.u32();
    const uint8_t cap_flags = r.u8();
    if (cap_flags > 31) return std::nullopt;
    c.uses_cap_gate = (cap_flags & 1u) != 0;
    c.uses_watchdog = (cap_flags & 2u) != 0;
    c.cap_gate_offset = r.u32();
    c.cap_slot_offset = r.u32();
    if ((cap_flags & 4u) != 0) {
        const uint8_t za = r.u8();
        if (za > 1) return std::nullopt;
        c.rt.zero_alloc = za != 0;
        c.rt.wcet_budget = r.u64();
        const uint8_t ctx = r.u8();
        if (ctx > 15 && ctx != 0xFF) return std::nullopt;
        c.rt.ctx_gpr = int8_t(ctx);
        for (uint64_t& v : c.rt.gpr_max) v = r.u64();
        if (auto n = r.count(8)) {
            for (uint32_t i = 0; i < *n && r.ok; ++i) c.rt.arg_max.push_back(r.u64());
        }
        c.wcet_upper_cycles = r.u64();
        if (!c.rt.any() || c.rt.wcet_budget > kWcetMaxBudget) return std::nullopt;
    }
    if ((cap_flags & 8u) != 0) {  // Phase 4.4B
        if (auto n = r.count(4 + 8 + 8)) {
            if (*n == 0 || *n > kParallelMaxWorkers) return std::nullopt;
            for (uint32_t i = 0; i < *n && r.ok; ++i) {
                ParallelSlot p;
                p.span = r.u32();
                p.in_bytes = r.u64();
                p.out_bytes = r.u64();
                c.parallel_workers.push_back(p);
            }
        }
    }
    if ((cap_flags & 16u) != 0) {  // Phase 4.3 local.buf areas
        c.local_bytes = r.u32();
        for (FunctionSpan& s : c.fn_spans) s.local_bytes = r.u32();
        if (!has_local(c)) return std::nullopt;
    }
    // Structural sanity (the re-derived certificate below is the real check): only known capability bits, used
    // within granted, and a gate exactly when its slot is the last 8 code bytes.
    if ((c.granted_caps & ~kKnownCapsMask) != 0 || (c.used_caps & ~c.granted_caps) != 0 ||
        c.uses_watchdog != ((c.granted_caps & kCapWatchdog) != 0) ||
        (c.uses_cap_gate ? (c.cap_slot_offset != c.cap_gate_offset + kCapGateSlotOffset || uint64_t(c.cap_slot_offset) + 8 != c.code_size)
                         : (c.cap_gate_offset != 0 || c.cap_slot_offset != 0 || c.used_caps != 0))) {
        return std::nullopt;
    }
    c.verified = r.u8() != 0;
    c.cert_digest = r.digest();
    e.hybrid.tier1 = get_tier(r);
    e.hybrid.tier2 = get_tier(r);
    e.hybrid.tier3 = get_tier(r);
    e.hybrid.elapsed_us = r.f64();
    e.hybrid.verified = r.u8() != 0;
    e.hybrid.sha256_ir = r.digest();
    e.hybrid.sha256_code = r.digest();
    e.hybrid.cert_digest = r.digest();
    e.hybrid.report_digest = r.digest();
    std::vector<std::string> table;
    if (auto n = r.count(4)) {
        for (uint32_t i = 0; i < *n && r.ok; ++i) table.push_back(r.str());
    }
    if (auto n = r.count(16)) {
        for (uint32_t i = 0; i < *n && r.ok; ++i) {
            CachedProvenance p;
            p.pc_offset = r.u32();
            const uint32_t l2 = r.u32(), l0 = r.u32();
            if (l2 >= table.size() || l0 >= table.size()) return std::nullopt;
            p.layer2_op = table[l2];
            p.layer0_axiom = table[l0];
            p.asm_desc = r.str();
            e.provenance.push_back(std::move(p));
        }
    }
    e.build = r.str();
    if (!r.ok || r.p != body.size()) return std::nullopt;
    return e;
}

// The envelope encode_blob() writes: payload | SHA-256(payload). Not authenticated, so ProofCache never serves it.
inline std::optional<CacheEntry> decode_blob(std::span<const uint8_t> blob) {
    if (blob.size() < 32) return std::nullopt;
    const auto body = blob.first(blob.size() - 32);
    if (!ct_memeq(sha256(body), blob.last(32))) return std::nullopt;
    return decode_body(body);
}

// Whole contents of a regular file of at most `limit` bytes. One handle answers "what is it", "how large" and "what
// does it contain", so the file cannot be exchanged in between; links are refused, not followed.
#ifndef _WIN32
inline std::optional<std::vector<uint8_t>> read_all(const std::filesystem::path& p, uint64_t limit, bool owner_only = false) {
    const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return std::nullopt;
    std::optional<std::vector<uint8_t>> out;
    struct stat st{};
    if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0 && uint64_t(st.st_size) <= limit &&
        (!owner_only || (st.st_uid == ::geteuid() && (st.st_mode & 077) == 0))) {
        std::vector<uint8_t> b(size_t(st.st_size));
        size_t n = 0;
        while (n < b.size()) {
            const ssize_t got = ::read(fd, b.data() + n, b.size() - n);
            if (got > 0) n += size_t(got);
            else if (got == 0 || errno != EINTR) break;
        }
        if (n == b.size()) out = std::move(b);
    }
    ::close(fd);
    return out;
}
#else
// The whole content of an open file: a regular file on a disk (no reparse point, no directory) of at most `limit` bytes.
inline std::optional<std::vector<uint8_t>> read_open(HANDLE h, uint64_t limit) {
    std::optional<std::vector<uint8_t>> out;
    BY_HANDLE_FILE_INFORMATION info{};
    if (GetFileType(h) == FILE_TYPE_DISK && GetFileInformationByHandle(h, &info) &&
        (info.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)) == 0) {
        const uint64_t size = (uint64_t(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
        if (size <= limit) {
            std::vector<uint8_t> b(static_cast<size_t>(size));
            size_t n = 0;
            while (n < b.size()) {
                DWORD got = 0;
                if (!ReadFile(h, b.data() + n, DWORD(std::min<size_t>(b.size() - n, 1u << 30)), &got, nullptr) || got == 0) break;
                n += got;
            }
            if (n == b.size()) out = std::move(b);
        }
    }
    return out;
}
inline std::optional<std::vector<uint8_t>> read_all(const std::filesystem::path& p, uint64_t limit) {
    const HANDLE h = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                 FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) return std::nullopt;
    auto out = read_open(h, limit);
    CloseHandle(h);
    return out;
}
#endif

// Temp files of this cache are `.jot-<target file name>.<16 random hex digits>.tmp`: orphan recovery deletes
// only names of exactly this shape, never an arbitrary *.tmp that happens to share the directory. The random part
// keeps another user of a shared directory from planting the name first; exclusive creation refuses it if they do.
inline constexpr std::wstring_view kTempPrefix = L".jot-";
inline constexpr std::wstring_view kTempSuffix = L".tmp";

inline std::filesystem::path temp_path_for(const std::filesystem::path& p) {
    std::array<uint8_t, 8> tag{};
    if (!os_random(tag)) return {};
    const std::string hex = to_hex(tag);
    std::wstring name(kTempPrefix);
    name += p.filename().wstring();
    name += L'.';
    name.append(hex.begin(), hex.end());
    name += kTempSuffix;
    return p.parent_path() / name;
}

inline bool is_cache_temp(const std::filesystem::path& p) {
    const std::wstring name = p.filename().wstring();
    return name.size() > kTempPrefix.size() + kTempSuffix.size() && name.starts_with(kTempPrefix) && name.ends_with(kTempSuffix);
}

#ifndef _WIN32
// Writes a file that must not exist yet (no link is followed), and makes it durable. Nothing is left behind on failure.
inline bool write_new(const std::filesystem::path& p, std::span<const uint8_t> data, mode_t mode) {
    const int fd = p.empty() ? -1 : ::open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode);
    if (fd < 0) return false;
    size_t done = 0;
    while (done < data.size()) {
        const ssize_t w = ::write(fd, data.data() + done, data.size() - done);
        if (w > 0) done += size_t(w);
        else if (w == 0 || errno != EINTR) break;
    }
    const bool synced = done == data.size() && ::fsync(fd) == 0;
    if (::close(fd) == 0 && synced) return true;
    ::unlink(p.c_str());
    return false;
}

// Atomic replace (POSIX): write a fresh temp file, fsync it, rename(2) over the target (atomic
// within one file system), then fsync the directory so the rename itself is durable.
inline bool write_atomic(const std::filesystem::path& p, std::span<const uint8_t> data) {
    const std::filesystem::path tmp = temp_path_for(p);
    if (!write_new(tmp, data, 0644)) return false;
    if (::rename(tmp.c_str(), p.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    std::filesystem::path dir = p.parent_path();
    if (dir.empty()) dir = ".";
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        ::fsync(dfd);
        ::close(dfd);
    }
    return true;
}
#else
// Writes a file that must not exist yet (CREATE_NEW, no reparse point is followed), flushed to disk. Nothing is left
// behind on failure.
inline bool write_new(const std::filesystem::path& p, std::span<const uint8_t> data, SECURITY_ATTRIBUTES* sa = nullptr) {
    const HANDLE h = p.empty() ? INVALID_HANDLE_VALUE
                               : CreateFileW(p.c_str(), GENERIC_WRITE, 0, sa, CREATE_NEW, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    size_t done = 0;
    while (done < data.size()) {
        DWORD put = 0;
        if (!WriteFile(h, data.data() + done, DWORD(std::min<size_t>(data.size() - done, 1u << 30)), &put, nullptr) || put == 0) break;
        done += put;
    }
    const bool ok = done == data.size() && FlushFileBuffers(h);  // Phase 4.7.5: durable before it gets its final name
    if (CloseHandle(h) && ok) return true;
    DeleteFileW(p.c_str());
    return false;
}

// Atomic replace: write a fresh temp file, then MoveFileExW(REPLACE_EXISTING | WRITE_THROUGH).
inline bool write_atomic(const std::filesystem::path& p, std::span<const uint8_t> data) {
    const std::filesystem::path tmp = temp_path_for(p);
    if (!write_new(tmp, data)) return false;
    if (MoveFileExW(tmp.c_str(), p.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return true;
    DeleteFileW(tmp.c_str());
    return false;
}
#endif

// The user's cache key file (see the file header). An empty path: this user has no such place.
inline std::filesystem::path cache_key_path() {
#ifdef _WIN32
    std::wstring base(32768, L'\0');
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", base.data(), DWORD(base.size()));
    if (n == 0 || n >= base.size()) return {};
    base.resize(n);
    const std::filesystem::path root(base);
#else
    std::filesystem::path root;
    if (const char* state = std::getenv("XDG_STATE_HOME"); state != nullptr && *state == '/') root = state;
    else if (const char* home = std::getenv("HOME"); home != nullptr && *home == '/') root = std::filesystem::path(home) / ".local" / "state";
#endif
    if (!root.is_absolute()) return {};
    return root / "jot" / "proof-cache.key";
}

#ifdef _WIN32
// This user, as an SDDL SID string.
inline std::wstring current_user_sid() {
    std::wstring out;
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return out;
    alignas(TOKEN_USER) std::array<uint8_t, sizeof(TOKEN_USER) + SECURITY_MAX_SID_SIZE> buf{};
    DWORD len = 0;
    LPWSTR text = nullptr;
    if (GetTokenInformation(token, TokenUser, buf.data(), DWORD(buf.size()), &len) &&
        ConvertSidToStringSidW(reinterpret_cast<const TOKEN_USER*>(buf.data())->User.Sid, &text)) {
        out = text;
        LocalFree(text);
    }
    CloseHandle(token);
    return out;
}
#endif

#ifndef _WIN32
// Phase 4.7.5: the directory of the key file is this user's, a real directory nobody else may write to, so no other user can
// swap the key file or plant a name in it.
inline bool private_dir(const std::filesystem::path& dir) {
    struct stat st{};
    return ::lstat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == ::geteuid() && (st.st_mode & 022) == 0;
}
#endif

// Creates the key file if nobody did yet. The key is complete before it gets its final name (a hard link / a move that
// never replaces), so a concurrent process reads either all of it or no file.
inline bool create_cache_key(const std::filesystem::path& path) {
    std::error_code ec;
    Digest key{};
    if (!os_random(key)) return false;
    bool ok = false;
#ifdef _WIN32
    std::filesystem::create_directories(path.parent_path(), ec);
    const std::wstring sid = current_user_sid();
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (!sid.empty() && ConvertStringSecurityDescriptorToSecurityDescriptorW((L"O:" + sid + L"D:P(A;;FA;;;" + sid + L")").c_str(),
                                                                            SDDL_REVISION_1, &sd, nullptr)) {
        SECURITY_ATTRIBUTES sa{sizeof(sa), sd, FALSE};
        const std::filesystem::path tmp = temp_path_for(path);
        if (write_new(tmp, key, &sa)) {
            ok = MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_WRITE_THROUGH) != FALSE;
            if (!ok) DeleteFileW(tmp.c_str());
        }
        LocalFree(sd);
    }
#else
    std::filesystem::create_directories(path.parent_path().parent_path(), ec);
    ::mkdir(path.parent_path().c_str(), 0700);
    const std::filesystem::path tmp = private_dir(path.parent_path()) ? temp_path_for(path) : std::filesystem::path{};
    if (write_new(tmp, key, 0600)) {
        ok = ::link(tmp.c_str(), path.c_str()) == 0;
        // Phase 4.7.5: a file system without hard links (drvfs, some FUSE mounts): a rename that, checked first, replaces nothing.
        // Losing that narrow race only means a later process reads the other complete key.
        if (!ok && (errno == EPERM || errno == EOPNOTSUPP || errno == ENOSYS || errno == EMLINK)) {
            struct stat st{};
            ok = ::lstat(path.c_str(), &st) != 0 && errno == ENOENT && ::rename(tmp.c_str(), path.c_str()) == 0;
        }
        ::unlink(tmp.c_str());  // (after a rename: no such name any more)
    }
#endif
    secure_zero(key.data(), key.size());
    return ok;
}

// The key is trusted only as this user's private file: owned by the user, no access for others, 32 bytes.
inline std::optional<Digest> load_cache_key(const std::filesystem::path& path) {
#ifdef _WIN32
    // Phase 4.7.5: the ACL is read from the very handle the key is read from (no reparse point is followed), so the file that was
    // judged is the file that is read
    const HANDLE h = CreateFileW(path.c_str(), GENERIC_READ | READ_CONTROL, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                 FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) return std::nullopt;
    PSID owner = nullptr;
    PACL dacl = nullptr;
    PSECURITY_DESCRIPTOR sd = nullptr;
    std::wstring who;
    bool single = false;
    if (GetSecurityInfo(h, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION, &owner, nullptr, &dacl, nullptr, &sd) !=
        ERROR_SUCCESS) {
        CloseHandle(h);
        return std::nullopt;
    }
    LPWSTR text = nullptr;
    if (owner != nullptr && ConvertSidToStringSidW(owner, &text)) {
        who = text;
        LocalFree(text);
    }
    void* ace = nullptr;
    if (dacl != nullptr && dacl->AceCount == 1 && GetAce(dacl, 0, &ace)) {
        const auto* a = static_cast<const ACCESS_ALLOWED_ACE*>(ace);
        single = a->Header.AceType == ACCESS_ALLOWED_ACE_TYPE && EqualSid(const_cast<DWORD*>(&a->SidStart), owner);
    }
    LocalFree(sd);
    std::optional<std::vector<uint8_t>> raw;
    if (single && !who.empty() && who == current_user_sid()) raw = read_open(h, 32);
    CloseHandle(h);
#else
    if (!private_dir(path.parent_path())) return std::nullopt;
    auto raw = read_all(path, 32, true);
#endif
    if (!raw || raw->size() != 32) return std::nullopt;
    Digest key{};
    std::memcpy(key.data(), raw->data(), key.size());
    secure_zero(raw->data(), raw->size());
    return key;
}

// This process's cache key: the user's key file, created on first use; a random one when there is no usable file
// (then nothing on disk authenticates and every entry of another process is a miss).
inline const Digest& cache_mac_key() {
    static const Digest key = [] {
        const std::filesystem::path path = cache_key_path();
        if (!path.empty()) {
            if (const auto k = load_cache_key(path)) return *k;
            create_cache_key(path);  // may lose the race against another process: read whichever file won
            if (const auto k = load_cache_key(path)) return *k;
        }
        return random_key();
    }();
    return key;
}

// HMAC-SHA256 over everything a hit vouches for: the cache schema and verifier build, the hybrid schema, the entry's key
// (so a blob cannot be renamed to another key) and the complete payload.
inline Digest blob_mac(std::span<const uint8_t> body, const Digest& entry_key) {
    return hmac_sha256(cache_mac_key(), [&](Sha256& h) {
        h.update("JOT-CACHE-MAC/1");
        h.update(verifier_build_digest());
        h.update(sha256(kHybridVerifierSchema));
        h.update(entry_key);
        h.update_u64(body.size());
        h.update(body);
    });
}

// Replaces the SHA-256 trailer of an encode_blob() envelope by its HMAC.
inline void seal_blob(std::span<uint8_t> blob, const Digest& entry_key) {
    const Digest mac = blob_mac(blob.first(blob.size() - 32), entry_key);
    std::memcpy(blob.data() + blob.size() - 32, mac.data(), mac.size());
}
inline bool blob_authentic(std::span<const uint8_t> blob, const Digest& entry_key) {
    return blob.size() > 32 && ct_memeq(blob_mac(blob.first(blob.size() - 32), entry_key), blob.last(32));
}

// Cross-process mutual exclusion for one cache directory: a named kernel mutex derived from
// the canonical directory path. No lock file is created, so the directory holds only the
// index and blobs. The mutex is recursive per thread; an abandoned mutex (owner crashed)
// is acquired normally -- every on-disk update is an atomic rename.
#ifndef _WIN32
// Linux: flock(LOCK_EX) on an O_RDONLY descriptor of the canonical directory itself (still no lock
// file), polled up to kTimeoutMs. flock is per open file description, not per thread, so an
// in-process recursive timed mutex per canonical path serializes threads and keeps the lock recursive
// per thread (the flock is taken by the outermost holder only). A crashed owner's flock is released by
// the kernel -- every on-disk update is an atomic rename.
class DirLock {
public:
    static constexpr int kTimeoutMs = 30000;

    explicit DirLock(const std::filesystem::path& dir) {
        std::error_code ec;
        std::filesystem::path abs = std::filesystem::absolute(dir, ec);
        if (ec) abs = dir;
        std::filesystem::path canon = std::filesystem::weakly_canonical(abs, ec);
        if (ec) canon = abs;
        std::string key = canon.string();
        while (key.size() > 1 && key.back() == '/') key.pop_back();
        slot_ = &slot_for(key);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kTimeoutMs);
        if (!slot_->mu.try_lock_until(deadline)) return;
        if (slot_->depth == 0) {
            const int fd = ::open(key.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            bool got = false;
            while (fd >= 0) {
                if (::flock(fd, LOCK_EX | LOCK_NB) == 0) {
                    got = true;
                    break;
                }
                if ((errno != EWOULDBLOCK && errno != EINTR) || std::chrono::steady_clock::now() >= deadline) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (!got) {
                if (fd >= 0) ::close(fd);
                slot_->mu.unlock();
                return;
            }
            slot_->fd = fd;
        }
        ++slot_->depth;
        owned_ = true;
    }
    ~DirLock() {
        if (!owned_) return;
        if (--slot_->depth == 0) {
            ::flock(slot_->fd, LOCK_UN);
            ::close(slot_->fd);
            slot_->fd = -1;
        }
        slot_->mu.unlock();
    }
    DirLock(const DirLock&) = delete;
    DirLock& operator=(const DirLock&) = delete;
    explicit operator bool() const { return owned_; }

private:
    struct Slot {
        std::recursive_timed_mutex mu;
        int depth = 0;  // guarded by mu
        int fd = -1;    // guarded by mu
    };
    static Slot& slot_for(const std::string& key) {
        static std::mutex table_mu;
        static std::map<std::string, std::unique_ptr<Slot>> table;
        const std::lock_guard<std::mutex> g(table_mu);
        auto& s = table[key];
        if (!s) s = std::make_unique<Slot>();
        return *s;
    }
    Slot* slot_ = nullptr;
    bool owned_ = false;
};
#else
class DirLock {
public:
    static constexpr DWORD kTimeoutMs = 30000;

    explicit DirLock(const std::filesystem::path& dir) {
        std::error_code ec;
        std::filesystem::path abs = std::filesystem::absolute(dir, ec);
        if (ec) abs = dir;
        std::filesystem::path canon = std::filesystem::weakly_canonical(abs, ec);
        if (ec) canon = abs;
        std::wstring s = canon.wstring();
        for (wchar_t& ch : s) {
            if (ch >= L'A' && ch <= L'Z') ch = wchar_t(ch - L'A' + L'a');
            if (ch == L'/') ch = L'\\';
        }
        while (s.size() > 3 && s.back() == L'\\') s.pop_back();
        const Digest d = sha256(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(s.data()), s.size() * sizeof(wchar_t)));
        const std::string hex = to_hex(d);
        std::wstring name = L"Local\\jot-proof-cache-";
        name.append(hex.begin(), hex.end());
        h_ = CreateMutexW(nullptr, FALSE, name.c_str());
        if (h_ != nullptr) {
            const DWORD w = WaitForSingleObject(h_, kTimeoutMs);
            owned_ = w == WAIT_OBJECT_0 || w == WAIT_ABANDONED;
        }
    }
    ~DirLock() {
        if (owned_) ReleaseMutex(h_);
        if (h_ != nullptr) CloseHandle(h_);
    }
    DirLock(const DirLock&) = delete;
    DirLock& operator=(const DirLock&) = delete;
    explicit operator bool() const { return owned_; }

private:
    HANDLE h_ = nullptr;
    bool owned_ = false;
};
#endif

}  // namespace cache_detail

class ProofCache {
public:
    struct Record {
        Digest key{};
        uint64_t last_access_seq = 0;
        uint32_t blob_size = 0;
        uint32_t flags = 0;  // bit 0: all tiers VERIFIED
    };
    struct Stats {
        uint64_t hits = 0, misses = 0, puts = 0, evictions = 0, corrupt_evictions = 0;
    };

    explicit ProofCache(std::filesystem::path dir = std::filesystem::path(kProofCacheDefaultDir),
                        uint64_t max_bytes = kProofCacheDefaultMaxBytes)
        : dir_(std::move(dir)), max_bytes_(std::max(max_bytes, kProofCacheMinBytes)) {
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        const cache_detail::DirLock lock(dir_);
        load_index();
        if (!lock) return;  // directory lock unavailable: read-only snapshot, no repair
        purge_orphans();
        // The cap applies to what is already on disk: a cache reopened with a smaller
        // max_bytes is trimmed (LRU) now, not only on the next put().
        if (total_bytes() > max_bytes_) {
            enforce_quota(nullptr);
            write_index();
        }
    }

    static Digest cache_key(const Digest& ir_root) { return proof_cache_key(ir_root); }

    const std::filesystem::path& dir() const { return dir_; }
    uint64_t max_bytes() const { return max_bytes_; }
    uint64_t watermark_bytes() const { return max_bytes_ / 100 * 85 + (max_bytes_ % 100) * 85 / 100; }
    size_t size() const { return recs_.size(); }
    const std::vector<Record>& records() const { return recs_; }
    const Stats& stats() const { return stats_; }
    std::filesystem::path index_path() const { return dir_ / "index.bin"; }
    std::filesystem::path blob_path(const Digest& key) const { return dir_ / (to_hex(key) + ".jcert"); }
    bool contains(const Digest& key) const { return find(key) != nullptr; }

    // Index + blob bytes currently accounted against the quota.
    uint64_t total_bytes() const {
        uint64_t t = index_bytes(recs_.size());
        for (const auto& r : recs_) t += r.blob_size;
        return t;
    }

    // Zero-trust lookup. Returns the entry with a freshly re-derived TCB certificate.
    std::optional<CacheEntry> get(const Digest& key, const Digest& expected_ir_root) {
        const cache_detail::DirLock lock(dir_);
        if (!lock) {
            ++stats_.misses;
            return std::nullopt;
        }
        sync_index();
        Record* rec = find(key);
        if (!rec) {
            ++stats_.misses;
            return std::nullopt;
        }
        auto e = load_and_check(key, expected_ir_root, rec->blob_size);
        if (!e) {
            ++stats_.misses;
            ++stats_.corrupt_evictions;
            evict_locked(key);
            return std::nullopt;
        }
        rec->last_access_seq = next_seq_++;  // recs_ is unchanged since find(): same lock, no eviction
        write_index();
        ++stats_.hits;
        // load_and_check() authenticated the entry under this user's cache key and it passed every zero-trust
        // check: this process vouches for the report, so it can be put() again like a freshly verified one.
        mint_hybrid_report(e->hybrid);
        return e;
    }

    // Stores a VERIFIED entry. Returns true if it is still cached after quota enforcement.
    // The hybrid report must be the intact one verify_hybrid() bound to exactly this IR root,
    // these code bytes and this TCB certificate: a verdict is never transplanted to other IR.
    // The report must also carry this process's mint_mac: a report whose fields were edited and
    // whose report_digest was recomputed (e.g. transplanted to other IR) is refused. The ABI tag
    // must be a cacheable IR-unit ABI consistent with the certificate (see abi_matches_cert).
    bool put(CacheEntry e) {
        if (!e.hybrid.verified || !e.cert.verified || !certificate_intact(e.cert)) return false;
        if (!e.hybrid.tier1.pass || !e.hybrid.tier2.pass || !e.hybrid.tier3.pass) return false;
        if (!abi_matches_cert(e.abi, e.cert)) return false;
        const Digest code_hash = sha256(e.code);
        if (e.cert.sha256_ir != e.ir_root || e.cert.sha256_code != code_hash) return false;
        if (!hybrid_report_intact(e.hybrid) || e.hybrid.sha256_ir != e.ir_root || e.hybrid.sha256_code != code_hash ||
            e.hybrid.cert_digest != e.cert.cert_digest) {
            return false;
        }
        if (!hybrid_report_minted(e.hybrid)) return false;
        e.key = cache_key(e.ir_root);
        if (e.build.empty()) e.build = std::format("{} | {}", kHybridVerifierSchema, kHostSiliconTarget);
        std::vector<uint8_t> blob = cache_detail::encode_blob(e);
        cache_detail::seal_blob(blob, e.key);
        const cache_detail::DirLock lock(dir_);
        if (!lock) return false;
        sync_index();  // adopt other writers' committed updates before changing anything
        if (!cache_detail::write_atomic(blob_path(e.key), blob)) return false;
        Record* rec = find(e.key);
        if (!rec) {
            recs_.push_back(Record{e.key, 0, 0, 0});
            rec = &recs_.back();
        }
        rec->last_access_seq = next_seq_++;
        rec->blob_size = uint32_t(blob.size());
        rec->flags = 1u;
        ++stats_.puts;
        enforce_quota(&e.key);
        write_index();
        return contains(e.key);
    }

    bool evict(const Digest& key) {
        const cache_detail::DirLock lock(dir_);
        if (!lock) return false;
        sync_index();
        return evict_locked(key);
    }

private:
    std::filesystem::path dir_;
    uint64_t max_bytes_;
    uint64_t next_seq_ = 1;
    std::vector<Record> recs_;
    Stats stats_;

    static uint64_t index_bytes(size_t n) { return 64 + uint64_t(n) * kProofCacheRecordSize + 32; }

    // Only IR-lowered units are cached (probes are runtime-only, never IR-bound), and the ABI tag
    // selects the entry convention, so it must agree with the digest-bound frame / store facts:
    // the GEMM micro-kernel is exactly the spill-frame, memory-writing unit; every other cached
    // ABI is a leaf unit without a spill frame. The store facts (writes_memory / uses_nt_stores)
    // must match the ABI's memory effects exactly as the loader requires (abi_store_mismatch).
    static bool abi_matches_cert(uint32_t abi_tag, const VerificationCertificate& c) {
        using K = abi::KernelAbi;
        switch (abi_tag) {
            case uint32_t(K::DotF32):
            case uint32_t(K::FilterGtF32):
            case uint32_t(K::AxpyF32):
            case uint32_t(K::ClampSumF32):
            case uint32_t(K::SpmvCsrF32):
                return !c.uses_spill_frame && !c.uses_call_graph && c.fn_count <= 1 && c.granted_caps == 0 && !c.uses_cap_gate &&
                       abi_store_mismatch(c, K(abi_tag)) == nullptr;
            case uint32_t(K::WaveGeneric):
                // Phase 2.2: spill-frame and multi-function (@module) template-free units, with a self-consistent
                // certificate (entry span frame == certificate frame; spans cover every function). The IR's
                // abi.spill_frame / abi.call_graph are bound per call by ffi_call_wave_generic.
                if (!c.fn_spans.empty() && (c.fn_spans.front().has_spill_frame != c.uses_spill_frame || c.fn_spans.size() != c.fn_count)) {
                    return false;
                }
                if (c.fn_spans.empty() && c.fn_count > 1) return false;
                // Phase 2.4: a capability gate is the certificate's final span.
                if (c.uses_cap_gate && (c.fn_spans.empty() || c.fn_spans.back().name != kCapGateSpanName)) return false;
                return abi_store_mismatch(c, K(abi_tag)) == nullptr;
            case uint32_t(K::GemmMicro6x16F32):
                // Exactly the gemm_micro_6x16_f32 certificate shape (gemm_abi_identity): a generic spill-frame
                // unit that also writes memory is never cached under the GEMM entry convention.
                return gemm_abi_identity(c) && c.granted_caps == 0 && !c.uses_cap_gate && abi_store_mismatch(c, K(abi_tag)) == nullptr;
            default:  // probes (ProbeAddChain / ProbeFma* / ProbeLoadBw) and undefined tags
                return false;
        }
    }

    Record* find(const Digest& key) {
        for (auto& r : recs_) {
            if (r.key == key) return &r;
        }
        return nullptr;
    }
    const Record* find(const Digest& key) const {
        for (const auto& r : recs_) {
            if (r.key == key) return &r;
        }
        return nullptr;
    }

    std::optional<CacheEntry> load_and_check(const Digest& key, const Digest& expected_ir_root, uint32_t blob_size) const {
        auto raw = cache_detail::read_all(blob_path(key), uint64_t(blob_size));
        if (!raw || raw->size() != blob_size) return std::nullopt;
        // The MAC comes first: nothing in an unauthenticated blob is even parsed.
        if (!cache_detail::blob_authentic(*raw, key)) return std::nullopt;
        auto e = cache_detail::decode_body(std::span<const uint8_t>(*raw).first(raw->size() - 32));
        if (!e) return std::nullopt;
        // Key / IR binding.
        if (e->key != key || e->ir_root != expected_ir_root || cache_key(expected_ir_root) != key) return std::nullopt;
        if (!e->hybrid.verified || !e->hybrid.tier1.pass || !e->hybrid.tier2.pass || !e->hybrid.tier3.pass) return std::nullopt;
        if (!abi_matches_cert(e->abi, e->cert)) return std::nullopt;
        // Stored certificate must bind these exact code bytes and this IR.
        const VerificationCertificate& c = e->cert;
        const Digest code_hash = sha256(e->code);
        if (!c.verified || code_hash != c.sha256_code || c.sha256_ir != expected_ir_root) return std::nullopt;
        // The hybrid report must be intact and derived from this IR, these bytes and this certificate.
        const HybridVerifyReport& h = e->hybrid;
        if (!hybrid_report_intact(h) || h.sha256_ir != expected_ir_root || h.sha256_code != code_hash ||
            h.cert_digest != c.cert_digest) {
            return std::nullopt;
        }
        // Re-run the Minimal TCB on the cached bytes. The stored digest (which also binds the TCB
        // listing, not stored in the blob) must equal the digest of the freshly derived certificate,
        // and every stored field must agree with the fresh one: certificate_intact() of the stored
        // certificate is thereby established against the re-derived listing.
        VerificationCertificate fresh = reverify_machine_code(e->code, c);
        if (!fresh.verified || !certificate_intact(fresh) || fresh.cert_digest != c.cert_digest) return std::nullopt;
        if (fresh.sha256_code != c.sha256_code || fresh.sha256_ir != c.sha256_ir || fresh.code_size != c.code_size ||
            fresh.inst_count != c.inst_count || fresh.used_gprs != c.used_gprs || fresh.used_vecs != c.used_vecs ||
            fresh.writes_memory != c.writes_memory || fresh.uses_spill_frame != c.uses_spill_frame ||
            fresh.saved_gprs != c.saved_gprs || fresh.saved_xmms != c.saved_xmms || fresh.frame_bytes != c.frame_bytes ||
            fresh.scratch_bytes != c.scratch_bytes || fresh.fn_stack_bytes != c.fn_stack_bytes ||
            fresh.uses_nt_stores != c.uses_nt_stores || fresh.uses_call_graph != c.uses_call_graph ||
            fresh.fn_count != c.fn_count || fresh.call_graph_depth != c.call_graph_depth ||
            fresh.call_graph_max_stack != c.call_graph_max_stack || fresh.fn_spans != c.fn_spans ||
            fresh.granted_caps != c.granted_caps || fresh.used_caps != c.used_caps || fresh.uses_cap_gate != c.uses_cap_gate ||
            fresh.cap_gate_offset != c.cap_gate_offset || fresh.cap_slot_offset != c.cap_slot_offset ||
            fresh.uses_watchdog != c.uses_watchdog || fresh.rt != c.rt || fresh.wcet_upper_cycles != c.wcet_upper_cycles ||
            fresh.parallel_workers != c.parallel_workers || fresh.local_bytes != c.local_bytes ||
            fresh.code_size != e->code.size()) {
            return std::nullopt;
        }
        e->cert = std::move(fresh);
        return e;
    }

    // Caller holds the directory lock and has synced the index.
    bool evict_locked(const Digest& key) {
        auto it = std::find_if(recs_.begin(), recs_.end(), [&](const Record& r) { return r.key == key; });
        std::error_code ec;
        std::filesystem::remove(blob_path(key), ec);
        if (it == recs_.end()) return false;
        recs_.erase(it);
        ++stats_.evictions;
        write_index();
        return true;
    }

    // Over quota: evict least-recently-used entries down to the 85 % watermark. The entry just
    // written (`keep`, the MRU; nullptr on open) is only evicted if it alone still exceeds the cap.
    void enforce_quota(const Digest* keep) {
        if (total_bytes() <= max_bytes_) return;
        std::sort(recs_.begin(), recs_.end(), [](const Record& a, const Record& b) { return a.last_access_seq < b.last_access_seq; });
        const uint64_t target = watermark_bytes();
        auto drop = [&](size_t i) {
            std::error_code ec;
            std::filesystem::remove(blob_path(recs_[i].key), ec);
            recs_.erase(recs_.begin() + std::ptrdiff_t(i));
            ++stats_.evictions;
        };
        size_t i = 0;
        while (i < recs_.size() && total_bytes() > target) {
            if (keep != nullptr && recs_[i].key == *keep) {
                ++i;
                continue;
            }
            drop(i);
        }
        while (!recs_.empty() && total_bytes() > max_bytes_) drop(0);
    }

    // Parses index.bin. False if it is missing, damaged or written by a different verifier build.
    bool read_index(std::vector<Record>& out, uint64_t& next_seq) const {
        auto raw = cache_detail::read_all(index_path(), 64ull << 20);
        if (!raw || raw->size() < 64 + 32) return false;
        const auto body = std::span<const uint8_t>(*raw).first(raw->size() - 32);
        Digest trailer{};
        std::memcpy(trailer.data(), raw->data() + body.size(), 32);
        if (sha256(body) != trailer || std::memcmp(body.data(), "JOTCIDX1", 8) != 0) return false;
        cache_detail::Reader r{body, 8};
        if (r.u32() != kProofCacheIndexVersion || r.u32() != kProofCacheRecordSize) return false;
        const uint64_t n = r.u64();
        const uint64_t seq = r.u64();
        if (r.digest() != verifier_build_digest()) return false;  // different verifier: start afresh
        if (!r.ok || n > (body.size() - 64) / kProofCacheRecordSize || body.size() != 64 + n * kProofCacheRecordSize) return false;
        std::vector<Record> recs;
        recs.reserve(size_t(n));
        for (uint64_t i = 0; i < n; ++i) {
            Record rec;
            rec.key = r.digest();
            rec.last_access_seq = r.u64();
            rec.blob_size = r.u32();
            rec.flags = r.u32();
            r.p += 16;
            recs.push_back(rec);
        }
        next_seq = seq;
        for (const auto& rec : recs) next_seq = std::max(next_seq, rec.last_access_seq + 1);
        out = std::move(recs);
        return true;
    }

    void load_index() {
        recs_.clear();
        next_seq_ = 1;
        std::vector<Record> recs;
        uint64_t seq = 1;
        if (read_index(recs, seq)) {
            recs_ = std::move(recs);
            next_seq_ = seq;
        }
    }

    // Under the directory lock, before any read-modify-write of the index: adopt the committed
    // on-disk index, which already contains every other writer's puts, accesses and evictions
    // (each of them committed under the same lock). If it is missing or unreadable, keep the
    // records of this object whose blobs still exist with the recorded size.
    void sync_index() {
        std::vector<Record> recs;
        uint64_t seq = 1;
        if (read_index(recs, seq)) {
            recs_ = std::move(recs);
            next_seq_ = std::max(next_seq_, seq);
            return;
        }
        std::erase_if(recs_, [&](const Record& r) {
            std::error_code ec;
            const auto sz = std::filesystem::file_size(blob_path(r.key), ec);
            return ec || sz != r.blob_size;
        });
    }

    void write_index() const {
        cache_detail::Writer w;
        w.raw(std::string_view("JOTCIDX1"));
        w.u32(kProofCacheIndexVersion);
        w.u32(kProofCacheRecordSize);
        w.u64(recs_.size());
        w.u64(next_seq_);
        w.digest(verifier_build_digest());
        for (const auto& rec : recs_) {
            w.digest(rec.key);
            w.u64(rec.last_access_seq);
            w.u32(rec.blob_size);
            w.u32(rec.flags);
            for (int i = 0; i < 16; ++i) w.u8(0);
        }
        const Digest t = sha256(std::span<const uint8_t>(w.b));
        w.digest(t);
        cache_detail::write_atomic(index_path(), w.b);
    }

    // Under the directory lock (so no writer is mid-flight): blobs not in the index, this cache's
    // own stale temp files (.jot-*.tmp) and index records without a blob are dropped. Any other
    // file in the directory -- including unrelated *.tmp files -- is left alone.
    void purge_orphans() {
        std::error_code ec;
        bool dirty = false;
        std::vector<std::wstring> known;
        known.reserve(recs_.size());
        for (const auto& r : recs_) known.push_back(blob_path(r.key).filename().wstring());
        for (auto it = std::filesystem::directory_iterator(dir_, ec); !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
            const auto& p = it->path();
            std::error_code st;
            if (!it->is_regular_file(st) || st) continue;
            if (cache_detail::is_cache_temp(p)) {
                std::error_code rm;
                std::filesystem::remove(p, rm);
            } else if (p.extension() == L".jcert") {
                if (std::find(known.begin(), known.end(), p.filename().wstring()) == known.end()) {
                    std::error_code rm;
                    std::filesystem::remove(p, rm);
                }
            }
        }
        for (size_t i = recs_.size(); i-- > 0;) {
            std::error_code fe;
            const auto sz = std::filesystem::file_size(blob_path(recs_[i].key), fe);
            if (fe || sz != recs_[i].blob_size) {
                std::filesystem::remove(blob_path(recs_[i].key), fe);
                recs_.erase(recs_.begin() + std::ptrdiff_t(i));
                dirty = true;
            }
        }
        if (dirty) write_index();
    }
};

}  // namespace jot
