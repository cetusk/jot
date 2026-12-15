// jot_hybrid_verify.hpp -- Phase 1 / Slice 1B: 3-tier hybrid verification stack (namespace jot)
//
// Runs AFTER the Minimal TCB has certified a unit (it never replaces it) and re-derives
// every obligation from the IR, the code bytes and the TCB's own instruction listing. Zero
// external dependencies: the SAT / bit-vector core is src/jot_sat.hpp.
//
//   Tier 1  verify_tier1_algebra  symbolic algebra over the @wave SSA DAG and @axiom:
//             * strict_ieee      : no reassociation (no unrolled fp accumulator, no tree
//                                  reduction), FMA contraction only where @axiom states fma(),
//                                  stored values tree-isomorphic to the ensures clause, and the
//                                  machine code carries no vfmadd* unless allowed
//             * bounded_reassoc  : Higham rounding depth d(v) over the SSA DAG
//                                  (load/splat 0, fadd/fsub max+1, fmul a+b+1, ffma
//                                  max(a+b, c)+1, fmin/fmax/select max, reduce.add +log2 W),
//                                  loop chains under the partial-sum lowering contract
//                                  (U partial sums, log2 U combine, (T mod U) cleanup), giving
//                                  D_wave(N); gamma_f32(D_axiom(N)) is parsed from ensures and
//                                  D_wave(N) <= D_axiom(N) is proven for ALL N (residues of the
//                                  common period at t = 0..3 + increment comparison)
//             * stream compaction: compact(s0) ++ compact(s1) == compact(s0 ++ s1) over all
//                                  2^16 block-mask pairs, the masked tail, and the vcmpps
//                                  predicate (cmp_gt_oq == imm8 0x1E) bound to the code
//   Tier 2  verify_tier2_smt      bit-precise obligations, each discharged as UNSAT of its
//                                 negation by the built-in AIG + CDCL core:
//             * loop index partition identities (64-bit N / 32-bit CSR row lengths),
//               bound to the shift / mask immediates found in the machine code
//             * every affine_bounds witness in the supported fragment (loop domain + SSA
//               index algebra + req proof.size / sealed CSR assumptions)
//             * vpcmpgtd(broadcast(rem), iota) MSB == (lane < rem) for rem in 0..8, and
//               masked-off lanes exactly 0 (symbolic + exhaustive against the real rodata)
//             * all 256 rodata.compress_lut masks (stable ascending indices, popcnt length),
//               bound to the vpmovzxbd [lut + mask*8 + 0x40] addressing in the code
//             * straight-line congruence closure of every horizontal reduction window
//               (vextractf128 / vaddps / vshufps / vaddss): hash-consed UF terms with fp add
//               commutativity, equal to the specified reduce tree, every lane exactly once
//   Tier 3  verify_tier3_loop     inductive translation validation on the TCB listing CFG:
//             * reducible single-entry natural loops (every retreating edge is a dominator
//               back-edge), no unreachable non-padding code, no dead cycles
//             * ranking counters on every latch (dec;jnz / sub K;jae / add|inc;cmp;jb) matched
//               against proof.terminates; dec;jnz counters proven nonzero on every entry edge
//               (ZF facts + an unsigned interval domain over cmp/jcc refinements)
//             * zero-trip base case: abstract interpretation at N = 0 (no out-of-extent region
//               access, masks provably empty, the @axiom oracle value at every ret)
//             * bounded translation validation: the same interpreter at concrete N (period
//               boundaries + every cmp threshold in the code) with symbolic data -- known-offset
//               accesses in bounds and, for data-independent runs, every element of every region
//               read or written (a skipped block is a coverage counterexample)
//             * ret preceded by vzeroupper on every path when 256-bit state is used
//   uop.template(gemm_micro_6x16_f32.avx2_fma) (Phase 1.2, spill-frame unit) runs dedicated
//   obligations instead (frame == abi.spill_frame, accumulator depth K + 2 vs gamma_f32; ctx /
//   panel / C-row bit-vector bounds; ranking + k partition + a bit-exact emulated fmaf oracle):
//   see the "Phase 1.2" section below.
//   uop.template(axpy_f32.aot_regime_nt) (Phase 2, three AOT cache regimes with vmovntps streaming)
//   runs the generic tiers plus dedicated obligations (IR contract + fma dataflow isomorphism +
//   fenced exit; KernelCtx / cursor / 32B-alignment / regime-partition / prefetch-window bit-vector
//   proofs; a bit-exact emulated fmaf oracle across all three regimes with sfence tracking).
//
//   Phase 2.1 (schema JOT-HYBRID/5) -- the generic tiers over the Phase 2.1 type system:
//     * @type layouts: build_model() runs parse_and_verify_types(); region element sizes, struct field
//       and enum tag / payload byte ranges come from the verified registry (missing / invalid @type ->
//       hybrid.type_layout before any tier runs).
//     * Tier 1: gamma_f64 (u = 2^-53) next to gamma_f32 (tier1.gamma_precision when the budget's unit
//       roundoff does not match the unit's arithmetic); depth rules for f64 / v<4,f64> (reduce.add +2),
//       fsqrt / fdiv / casts / select.scalar, exact integer ops (0 roundings); sqrt_real(sum_real(..))
//       sinks; strict_ieee scalar accumulators under unroll(U) proven ONE serial machine chain; strict
//       fold_seq / struct-field forall contracts proven by canonical term isomorphism (iso::), only in the exact
//       `result == fold_seq(..)` shape; gamma budgets bound to the unit's pipe<W=..>, with k u < 1 (Higham's
//       positive denominator) and no literal zero factor; sum_real contracts restate their summand on the error
//       side and every @wave summand is the contract's P x Q product (summand isomorphism); a machine-code
//       dataflow binding checks FMA multiplicands (P load x Q load), struct field stores (own fields only),
//       setcc predicates, GPR xor / or and vsqrt against the @wave program.
//     * Tier 2: qword tail masks (vpmovsxdq + vpbroadcastq + vpcmpgtq; lane < rem for rem 0..4, operands bound to
//       vpbroadcastq(rem) > a distinct vpmovsxdq(iota) register), v<4,f64>
//       reduction windows ((v0+v2)+(v1+v3)) and vaddpd partial-sum combines, step-1 unroll partitions,
//       composite accesses idx*es + off + w <= len*es without wrap for any element size.
//     * Tier 3: binary64 lane semantics (pd / sd arithmetic, vsqrtsd, vshufpd, FMA pd / sd, vblendvpd,
//       vmaskmovpd qword activity), full-range u64 oracles, padding-aware coverage of composite regions.
//
//   Phase 2.2 (schema JOT-HYBRID/6) -- wave.while / wave.if / wave.switch, checked division, abi.spill_frame(auto, ..)
//   and @module / @fn / call.direct units (see namespace hv::p22 for the full obligation list):
//     * Tier 1: construct well-formedness, overflow-free midpoints, lower-bound search and sum_reassoc contract
//       isomorphisms, switch / div / call dispatch binding, and a differential binding of the whole buffer (every
//       span) on a concrete x86-64 emulator against an independent @wave / @fn interpreter (edge enumeration at N = 1).
//     * Tier 2: Houdini invariants, halving ranking and step-budget sufficiency for wave.while, in-bounds proofs of
//       every access with call.direct bodies inlined, #DE-freedom of every div / idiv guard window, spill-slot
//       confinement / alignment, call-site alignment and exact landing.
//     * Tier 3: per-span reducible CFG, SESE reconvergence of every conditional branch, hardware step-budget counters,
//       static call graph (depth, worst-case stack, per-@fn stack bounds == certificate), mirrored epilogues.
//
//   Phase 2.3 (schema JOT-HYBRID/7) -- ScopedVaArena containers: req arena.reserve_va / proof.borrow / proof.pow2,
//   proof.bounds computed-index witnesses, nested wave.while and the six stdlib/*.jots units (see namespace hv::p23):
//     * Tier 1: preconditions == the Minimal TCB's IrContract, borrow modes == IR effects (helpers followed), arena
//       reservations aligned as declared, bitmask indices exactly x & (P - 1) over a req proof.pow2 extent, a dominating
//       proof.bounds witness per computed index, 24-byte HashSlot `lea` stride binding, an emulator differential over
//       capacity / dimension / UTF-8 classes, and canonical container contracts checked by STL-model oracles.
//     * Tier 2: pow2(P) => (x & (P - 1)) < P (refuted without pow2 and for the masks P / P + 1), every proof.bounds
//       witness and access proven at its program point (vec guard len < Cap, UTF-8 / needle byte offsets, sort gapped
//       indices), arena capacity under req proof.size, exact 64-byte-aligned helper call targets.
//     * Tier 3: concrete zero-trip enumeration (oracle value, regions unchanged, Win64 state restored), bounded
//       translation validation, nested hardware step-budget counters (distinct, re-armed in the outer body).
//
//   Phase 2.4 (schema JOT-HYBRID/8) -- capability-gated I/O and the SupervisoryWatchdog: @cap.grant(...), cap.* operations,
//   the sealed 24-byte __jot_cap_gate final span (its 8-byte zero slot at cap_slot_offset is read-only DATA, never decoded)
//   and cap.watchdog_poll() (see namespace hv::p24 and the deterministic reference host p22::CapHost):
//     * Tier 1: @cap.grant == certificate granted_caps, IR caps <= granted, certificate used_caps == the IR's I/O caps,
//       pure-unit isolation (no grant => no gate, no poll, no KernelCtx access past the Phase 2.1 window), cap-op argument
//       types and region_mut outputs (stdio_read / fs_read / args_copy), every poll reaching its wave.while's wave.cond,
//       machine binding (`mov ecx, <CapOpId>` + cap_args stores + rdx = &KernelCtx per gate call, canonical poll
//       sequences), Phase 2.4 fold contracts (guarded `n != u64_max => result == fold_seq(..)`, le64 reports) and an
//       emulator differential against the reference host (operation trace, stdout bytes, poll count, watchdog trips).
//     * Tier 2: buffer lengths <= region capacities, (required_cap_bit(op) & ~granted_caps) != 0 UNSAT at every gate
//       call, KernelCtx stores confined to cap_args, watchdog_poll reads [ctx + kWatchdogFlagOffset] and never writes it.
//     * Tier 3: canonical gate span / slot / +48 B gate-frame stack accounting, the watchdog early exit reaching a
//       canonical epilogue on the zero-trip paths (host failure and trip outcomes), polls inside ranked loops and a
//       bounded cancellation latency.
//
//   Phase S1 -- standalone entry units: a unit without a u64 parameter is accepted when every region extent is a literal
//   (it has no trip-count dimension), and a Phase 2.3 unit that also performs capability I/O runs its concrete checks on
//   the same reference host (trace, stdout and poll count must agree; the oracle is owed whenever no operation failed).
#pragma once

#include "jot_ir.hpp"
#include "jot_sat.hpp"
#include "jot_tcb.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <deque>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace jot {

// Tier 2 decision procedures, exported for adversarial tests (feed FALSE identities, observe SAT).
using bv::bv_prove_equal;
using sat::sat_solve;

// =====================================================================================
// Report
// =====================================================================================
struct TierReport {
    std::string name;                     // "tier1.algebra" | "tier2.smt" | "tier3.loop"
    bool pass = false;
    double elapsed_us = 0;
    std::string summary;                  // one line
    std::vector<std::string> proofs;      // discharged obligations (human readable)
    std::vector<Diagnostic> diagnostics;  // failures
    uint64_t obligations = 0;             // number of discharged obligations
};

struct HybridVerifyReport {
    TierReport tier1, tier2, tier3;
    double elapsed_us = 0;
    bool verified = false;
    // Binding, set by verify_hybrid(): a verdict is only meaningful for exactly the IR, the
    // code bytes and the Minimal TCB certificate it was derived from. report_digest covers
    // the binding and every verdict / proof / diagnostic (timings excluded): see
    // hybrid_report_intact(). The proof cache refuses to store or serve an unbound report.
    Digest sha256_ir{};
    Digest sha256_code{};
    Digest cert_digest{};
    Digest report_digest{};
    // Process-private authenticator (HMAC-SHA256 under a per-process random key) over the
    // binding, report_digest and verdict, stamped only by verify_hybrid() and by a proof-cache
    // lookup that re-validated the stored entry. Not part of report_digest and never persisted:
    // a report whose fields were edited and rehashed (report_digest recomputed) carries no
    // valid mint_mac, so ProofCache::put() refuses it. See hybrid_report_minted().
    Digest mint_mac{};
    const char* verdict() const { return verified ? "VERIFIED" : "REJECTED"; }
};

// Bumped whenever an obligation is added or changed: part of the proof-cache key.
inline constexpr std::string_view kHybridVerifierSchema =
    "JOT-HYBRID/8 types=layout(struct,enum) tier1=depth+monoid+iso+asym-gamma(f32,f64,pipe-W,ku<1,no-zero-factor)+fold-iso(exact)"
    "+summand-iso+mc-binding(fma,field-store,setcc,xor-or,vsqrt)+serial-chain "
    "tier2=aig-cdcl/2+access(field-bytes)+combine(ps,pd)+mask(d,q,operands)+reduce(ps,pd) "
    "tier3=cfg+rank-zf-itv+zt-ai(f64,q-mask)+bounded-rw-cov/3(padding) "
    "gemm6x16=frame+acc-depth/bv-ctx-panel-crow/rank-partition+emu-oracle "
    "axpy-aot-nt=contract+fma-iso+sfence/bv-ctx-cursor-align-regime-prefetch/emu-oracle-3regime+nt-fence "
    "p22=wf(while,if,switch,checked,call)+midpoint+search-contract+sum-reassoc-iso+dispatch(switch,div,call)+emu-diff(ir-interp,edge-enum)"
    "/houdini-inv+halving-rank+budget+bounds(inlined)+de-guard+spill-slot+call-align-target"
    "/span-cfg+sese+step-budget+call-graph(depth,stack,fn-bound)+frame-mirror "
    "p23=contract-binding(tcb-ir)+borrow-effects+arena-align+pow2-mask-form+bounds-witness(dominating)+stride-lea(struct)"
    "+emu-diff(capacity-classes,utf8)+container-iso(vec,str,hashmap,ringbuf,sort,radix)+oracles(stl)"
    "/pow2-lemma(non-vacuous)+bounds-witness(sat)+access-classes+arena-capacity+call-target(align64)"
    "/zero-trip-enum+bounded-tv+nested-budget(distinct,rearmed) "
    "p24=grant-binding+cap-subset+pure-isolation+cap-args(types,region_mut)+watchdog-exit+mc-binding(mov-ecx,cap_args,rdx-ctx,poll)"
    "+emu-diff(ref-host,trace,stdout,polls,trip)/cap-buffers(sat)+cap-mask(sat)+ctx-store(cap_args,flag-ro)+poll-deref"
    "/gate-span(24B,slot-ro)+gate-stack(+48B)+zt-host(fail,trip)+poll-in-ranked-loop+cancel-latency "
    "opt-c1=byte-mask32(ir-interp,emu-vpcmpeqb-vpmovmskb-tzcnt)/window32(sat)+ctz-exact/witness(+31) "
    "opt-c2=const-mask(form,sat)+radix-iso(alpha)+const-bound-reload+const-for-trips(p23) "
    "s1=const-extent-units(dimensionless-oracle,literal<=64Ki)+p23-ref-host(trace,stdout,polls,success-oracle)+cap-effects+void-units"
    "+const-for-trips(all)+ctx-flow(spill,vec) report=bound(ir,code,cert)";

// Digest of a report's binding and contents (elapsed times are measurements, not proofs).
inline Digest hybrid_report_digest(const HybridVerifyReport& r) {
    Sha256 h;
    auto u64 = [&](uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = uint8_t(v >> (8 * i));
        h.update(std::span<const uint8_t>(b, 8));
    };
    auto str = [&](std::string_view s) {
        u64(s.size());
        h.update(s);
    };
    str("JOT-HYBRID-REPORT/1");
    str(kHybridVerifierSchema);
    h.update(r.sha256_ir);
    h.update(r.sha256_code);
    h.update(r.cert_digest);
    for (const TierReport* t : {&r.tier1, &r.tier2, &r.tier3}) {
        str(t->name);
        u64(t->pass ? 1 : 0);
        str(t->summary);
        u64(t->obligations);
        u64(t->proofs.size());
        for (const auto& p : t->proofs) str(p);
        u64(t->diagnostics.size());
        for (const auto& d : t->diagnostics) {
            str(d.code);
            str(d.where);
            str(d.message);
        }
    }
    u64(r.verified ? 1 : 0);
    return h.finish();
}

// True iff the report is unmodified since verify_hybrid() bound it (digest recomputed).
inline bool hybrid_report_intact(const HybridVerifyReport& r) { return r.report_digest == hybrid_report_digest(r); }

namespace mint_detail {

// 256-bit key drawn once per process: std::random_device (MSVC: rand_s / RtlGenRandom), mixed
// with the TSC, the steady clock and stack / heap / code addresses (ASLR) through SHA-256.
inline const Digest& process_key() {
    static const Digest key = [] {
        Sha256 h;
        h.update("JOT-MINT-KEY/1");
        std::random_device rd;
        for (int i = 0; i < 16; ++i) h.update_u32(rd());
        int stack_probe = 0;
        const auto heap_probe = std::make_unique<int>(0);
        h.update_u64(uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()));
        h.update_u64(uint64_t(std::chrono::system_clock::now().time_since_epoch().count()));
        h.update_u64(uint64_t(reinterpret_cast<uintptr_t>(&stack_probe)));
        h.update_u64(uint64_t(reinterpret_cast<uintptr_t>(heap_probe.get())));
        h.update_u64(uint64_t(reinterpret_cast<uintptr_t>(&process_key)));
        return h.finish();
    }();
    return key;
}

// HMAC-SHA256(process_key, "JOT-MINT/1" || ir || code || cert || report_digest || verified).
inline Digest mint_mac(const Digest& ir, const Digest& code, const Digest& cert, const Digest& report, bool verified) {
    std::array<uint8_t, 64> ipad{}, opad{};
    const Digest& k = process_key();
    for (size_t i = 0; i < 64; ++i) {
        const uint8_t b = i < k.size() ? k[i] : 0;
        ipad[i] = uint8_t(b ^ 0x36);
        opad[i] = uint8_t(b ^ 0x5c);
    }
    Sha256 inner;
    inner.update(ipad);
    inner.update("JOT-MINT/1");
    inner.update(ir);
    inner.update(code);
    inner.update(cert);
    inner.update(report);
    inner.update_u8(verified ? 1 : 0);
    const Digest d = inner.finish();
    Sha256 outer;
    outer.update(opad);
    outer.update(d);
    return outer.finish();
}

}  // namespace mint_detail

// Expected authenticator of a report bound to (ir, code, cert) in this process.
inline Digest hybrid_report_mac(const HybridVerifyReport& r) {
    return mint_detail::mint_mac(r.sha256_ir, r.sha256_code, r.cert_digest, r.report_digest, r.verified);
}
// Stamps a report this process derived (verify_hybrid) or re-validated (proof-cache lookup).
inline void mint_hybrid_report(HybridVerifyReport& r) { r.mint_mac = hybrid_report_mac(r); }
// True iff this process minted the report: intact AND its fields were never edited and rehashed.
inline bool hybrid_report_minted(const HybridVerifyReport& r) {
    if (!hybrid_report_intact(r)) return false;
    const Digest want = hybrid_report_mac(r);
    uint8_t diff = 0;
    for (size_t i = 0; i < want.size(); ++i) diff = uint8_t(diff | (want[i] ^ r.mint_mac[i]));
    return diff == 0;
}

namespace hv {

// =====================================================================================
// Small utilities
// =====================================================================================
using tcb_detail::parse_call;
using tcb_detail::split_args;
using tcb_detail::trim;
using tcb_detail::eval_size_bound;

inline bool is_ident_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '%' ||
           c == '\'';
}

inline bool is_pow2(uint64_t v) { return v != 0 && (v & (v - 1)) == 0; }
inline unsigned log2u(uint64_t v) { return v == 0 ? 0u : unsigned(63 - std::countl_zero(v)); }
inline int64_t ceil_log2(int64_t v) {
    int64_t r = 0;
    while ((int64_t(1) << r) < v) ++r;
    return r;
}

struct Timer {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double us() const { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(); }
};

// Walks a statement tree (pre-order) with the chain of enclosing statements.
inline void walk(const std::vector<Stmt>& body, const std::function<void(const Stmt&, size_t)>& f, size_t depth = 0) {
    for (const Stmt& s : body) {
        f(s, depth);
        walk(s.body, f, depth + 1);
    }
}

// =====================================================================================
// Expression AST (affine witnesses, loop bounds, gamma budgets)
// =====================================================================================
struct Ex {
    enum class K : uint8_t { Num, Sym, Bin, Call, Neg };
    K k = K::Num;
    uint64_t num = 0;
    std::string name;  // symbol / function / operator
    std::vector<Ex> kids;
};

class ExParser {
public:
    explicit ExParser(std::string_view s) : s_(s) {}
    std::optional<Ex> parse() {
        auto e = cmp();
        skip();
        if (!e || p_ != s_.size()) return std::nullopt;
        return e;
    }

private:
    std::string_view s_;
    size_t p_ = 0;

    void skip() {
        while (p_ < s_.size() && s_[p_] == ' ') ++p_;
    }
    bool eat(std::string_view t) {
        skip();
        if (s_.substr(p_, t.size()) == t) {
            p_ += t.size();
            return true;
        }
        return false;
    }
    bool eat_word(std::string_view w) {
        skip();
        if (s_.substr(p_, w.size()) != w) return false;
        const size_t e = p_ + w.size();
        if (e < s_.size() && is_ident_char(s_[e])) return false;
        p_ = e;
        return true;
    }
    static Ex bin(std::string op, Ex a, Ex b) {
        Ex e;
        e.k = Ex::K::Bin;
        e.name = std::move(op);
        e.kids.push_back(std::move(a));
        e.kids.push_back(std::move(b));
        return e;
    }
    std::optional<Ex> cmp() {
        auto a = add();
        if (!a) return a;
        static constexpr std::string_view kOps[] = {"<=", ">=", "==", "<", ">"};
        for (std::string_view op : kOps) {
            if (eat(op)) {
                auto b = add();
                if (!b) return std::nullopt;
                return bin(std::string(op), std::move(*a), std::move(*b));
            }
        }
        return a;
    }
    std::optional<Ex> add() {
        auto a = mul();
        if (!a) return a;
        for (;;) {
            skip();
            if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) {
                const char op = s_[p_++];
                auto b = mul();
                if (!b) return std::nullopt;
                a = bin(std::string(1, op), std::move(*a), std::move(*b));
            } else {
                return a;
            }
        }
    }
    std::optional<Ex> mul() {
        auto a = unary();
        if (!a) return a;
        for (;;) {
            skip();
            if (p_ < s_.size() && (s_[p_] == '*' || s_[p_] == '/')) {
                const char op = s_[p_++];
                auto b = unary();
                if (!b) return std::nullopt;
                a = bin(std::string(1, op), std::move(*a), std::move(*b));
            } else if (eat_word("mod")) {
                auto b = unary();
                if (!b) return std::nullopt;
                a = bin("mod", std::move(*a), std::move(*b));
            } else {
                return a;
            }
        }
    }
    std::optional<Ex> unary() {
        skip();
        if (p_ < s_.size() && s_[p_] == '-') {
            ++p_;
            auto a = unary();
            if (!a) return std::nullopt;
            Ex e;
            e.k = Ex::K::Neg;
            e.kids.push_back(std::move(*a));
            return e;
        }
        return primary();
    }
    std::optional<Ex> primary() {
        skip();
        if (p_ >= s_.size()) return std::nullopt;
        if (s_[p_] == '(') {
            ++p_;
            auto e = cmp();
            if (!e || !eat(")")) return std::nullopt;
            return e;
        }
        if (s_[p_] >= '0' && s_[p_] <= '9') {
            uint64_t v = 0;
            size_t digits = 0;
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') {
                if (++digits > 18) return std::nullopt;
                v = v * 10 + uint64_t(s_[p_++] - '0');
            }
            Ex e;
            e.k = Ex::K::Num;
            e.num = v;
            return e;
        }
        const size_t start = p_;
        while (p_ < s_.size() && is_ident_char(s_[p_])) ++p_;
        if (p_ == start) return std::nullopt;
        Ex e;
        e.name = std::string(s_.substr(start, p_ - start));
        if (p_ < s_.size() && s_[p_] == '(') {
            ++p_;
            e.k = Ex::K::Call;
            skip();
            if (p_ < s_.size() && s_[p_] == ')') {
                ++p_;
                return e;
            }
            for (;;) {
                auto a = cmp();
                if (!a) return std::nullopt;
                e.kids.push_back(std::move(*a));
                if (eat(",")) continue;
                if (eat(")")) break;
                return std::nullopt;
            }
            return e;
        }
        e.k = Ex::K::Sym;
        return e;
    }
};

inline std::optional<Ex> parse_ex(std::string_view s) { return ExParser(s).parse(); }

// Integer evaluation (Tier 1 trip counts and gamma budgets). Every operation is overflow
// checked: an expression whose value leaves int64 is not evaluable (never wraps).
using IntEnv = std::map<std::string, int64_t, std::less<>>;

inline std::optional<int64_t> add_ck(int64_t a, int64_t b) {
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return std::nullopt;
    return a + b;
}
inline std::optional<int64_t> sub_ck(int64_t a, int64_t b) {
    if ((b < 0 && a > INT64_MAX + b) || (b > 0 && a < INT64_MIN + b)) return std::nullopt;
    return a - b;
}
inline std::optional<int64_t> mul_ck(int64_t a, int64_t b) {
    if (a == 0 || b == 0) return int64_t(0);
    if (a > 0 ? (b > 0 ? a > INT64_MAX / b : b < INT64_MIN / a) : (b > 0 ? a < INT64_MIN / b : b < INT64_MAX / a)) {
        return std::nullopt;
    }
    return a * b;
}

inline std::optional<int64_t> eval_int(const Ex& e, const IntEnv& env) {
    switch (e.k) {
        case Ex::K::Num: return int64_t(e.num);
        case Ex::K::Sym: {
            auto it = env.find(e.name);
            if (it == env.end()) return std::nullopt;
            return it->second;
        }
        case Ex::K::Neg: {
            auto a = eval_int(e.kids[0], env);
            if (!a || *a == INT64_MIN) return std::nullopt;
            return -*a;
        }
        case Ex::K::Bin: {
            auto a = eval_int(e.kids[0], env), b = eval_int(e.kids[1], env);
            if (!a || !b) return std::nullopt;
            if (e.name == "+") return add_ck(*a, *b);
            if (e.name == "-") return sub_ck(*a, *b);
            if (e.name == "*") return mul_ck(*a, *b);
            if (e.name == "/" || e.name == "mod") {
                if (*b == 0 || (*a == INT64_MIN && *b == -1)) return std::nullopt;
                return e.name == "/" ? *a / *b : *a % *b;
            }
            if (e.name == "<") return int64_t(*a < *b);
            if (e.name == "<=") return int64_t(*a <= *b);
            if (e.name == ">") return int64_t(*a > *b);
            if (e.name == ">=") return int64_t(*a >= *b);
            if (e.name == "==") return int64_t(*a == *b);
            return std::nullopt;
        }
        case Ex::K::Call: {
            if (e.name == "row_len" || e.name == "len") {
                auto it = env.find("row_len");
                if (it == env.end()) return std::nullopt;
                return it->second;
            }
            std::vector<int64_t> a;
            for (const Ex& k : e.kids) {
                auto v = eval_int(k, env);
                if (!v) return std::nullopt;
                a.push_back(*v);
            }
            if (e.name == "align_down" && a.size() == 2 && a[1] > 0) return a[0] - a[0] % a[1];
            if (e.name == "ceil_div" && a.size() == 2 && a[1] > 0) {
                auto s = add_ck(a[0], a[1] - 1);
                if (!s) return std::nullopt;
                return *s / a[1];
            }
            if (e.name == "max" && a.size() == 2) return std::max(a[0], a[1]);
            if (e.name == "min" && a.size() == 2) return std::min(a[0], a[1]);
            return std::nullopt;
        }
    }
    return std::nullopt;
}

// Collects every divisor appearing in ceil_div / '/' / mod / align_down (period computation).
inline void collect_divisors(const Ex& e, const IntEnv& env, std::vector<int64_t>& out) {
    if (e.k == Ex::K::Bin && (e.name == "/" || e.name == "mod")) {
        if (auto d = eval_int(e.kids[1], env); d && *d > 0) out.push_back(*d);
    }
    if (e.k == Ex::K::Call && (e.name == "ceil_div" || e.name == "align_down") && e.kids.size() == 2) {
        if (auto d = eval_int(e.kids[1], env); d && *d > 0) out.push_back(*d);
    }
    for (const Ex& k : e.kids) collect_divisors(k, env, out);
}

inline std::string ex_str(const Ex& e) {
    switch (e.k) {
        case Ex::K::Num: return std::to_string(e.num);
        case Ex::K::Sym: return e.name;
        case Ex::K::Neg: return "-" + ex_str(e.kids[0]);
        case Ex::K::Bin: return "(" + ex_str(e.kids[0]) + " " + e.name + " " + ex_str(e.kids[1]) + ")";
        case Ex::K::Call: {
            std::string s = e.name + "(";
            for (size_t i = 0; i < e.kids.size(); ++i) s += (i ? ", " : "") + ex_str(e.kids[i]);
            return s + ")";
        }
    }
    return "?";
}

// Quasi-affine fragment of a budget in one variable n: numerals, W, n itself (the trip
// parameter / N / row_len(..)), combined by +, -, unary -, * with an n-free side, and
// '/', mod, ceil_div, align_down by n-free positive divisors. No min / max / comparisons /
// products of n-dependent terms / n-dependent divisors (those saturate or grow sublinearly).
// A quasi-affine f is EXACTLY affine on every residue class n = r + t*q whenever `period`
// divides q (period = lcm over all paths of the product of the nested divisors on the path),
// so f(r + t*q) = f(r) + t*(f(r + q) - f(r)) for all t >= 0.
struct QuasiAffine {
    bool ok = true;
    bool dep = false;    // depends on n
    int64_t period = 1;  // see above
    std::string why;     // first offending sub-term
};

inline QuasiAffine quasi_affine(const Ex& e, const std::vector<std::string>& vars, const IntEnv& consts) {
    QuasiAffine q;
    auto bad = [&](std::string why) {
        q.ok = false;
        if (q.why.empty()) q.why = std::move(why);
        return q;
    };
    auto join = [&](const QuasiAffine& k) {
        if (!k.ok) {
            q.ok = false;
            if (q.why.empty()) q.why = k.why;
        }
        q.dep = q.dep || k.dep;
        if (q.period <= 16384 && k.period <= 16384) q.period = std::lcm(q.period, k.period);
        else q.period = INT64_MAX;
    };
    auto divisor = [&](const Ex& d) -> std::optional<int64_t> {
        const QuasiAffine qd = quasi_affine(d, vars, consts);
        if (!qd.ok || qd.dep) return std::nullopt;
        auto v = eval_int(d, consts);
        if (!v || *v <= 0) return std::nullopt;
        return v;
    };
    switch (e.k) {
        case Ex::K::Num: return q;
        case Ex::K::Sym:
            if (std::find(vars.begin(), vars.end(), e.name) != vars.end()) {
                q.dep = true;
                return q;
            }
            if (consts.contains(e.name)) return q;
            return bad(std::format("unknown symbol '{}'", e.name));
        case Ex::K::Neg: join(quasi_affine(e.kids[0], vars, consts)); return q;
        case Ex::K::Bin: {
            const QuasiAffine a = quasi_affine(e.kids[0], vars, consts), b = quasi_affine(e.kids[1], vars, consts);
            if (e.name == "+" || e.name == "-") {
                join(a);
                join(b);
                return q;
            }
            if (e.name == "*") {
                if (a.dep && b.dep) return bad(std::format("'{}' multiplies two terms that depend on the size", ex_str(e)));
                join(a);
                join(b);
                return q;
            }
            if (e.name == "/" || e.name == "mod") {
                auto d = divisor(e.kids[1]);
                if (!d) return bad(std::format("'{}' divides by a non-constant or non-positive divisor", ex_str(e)));
                join(a);
                if (a.dep) q.period = (q.period > 16384 || *d > 16384) ? INT64_MAX : q.period * *d;
                return q;
            }
            return bad(std::format("'{}' (comparison '{}') is not quasi-affine", ex_str(e), e.name));
        }
        case Ex::K::Call: {
            if (e.name == "row_len" || e.name == "len") {
                q.dep = true;
                return q;
            }
            if ((e.name == "ceil_div" || e.name == "align_down") && e.kids.size() == 2) {
                auto d = divisor(e.kids[1]);
                if (!d) return bad(std::format("'{}' divides by a non-constant or non-positive divisor", ex_str(e)));
                const QuasiAffine a = quasi_affine(e.kids[0], vars, consts);
                join(a);
                if (a.dep) q.period = (q.period > 16384 || *d > 16384) ? INT64_MAX : q.period * *d;
                return q;
            }
            return bad(std::format("'{}' ({}) saturates or is not quasi-affine", ex_str(e), e.name));
        }
    }
    return bad("unknown expression");
}

// =====================================================================================
// Unit model: @axiom signature / fp.mode / ensures, @silicon register graph, @wave body
// =====================================================================================
struct Param {
    std::string name;
    std::string type;
    bool region = false;
    bool mut = false;
    std::string elem;
    std::string size_expr;
    uint32_t elem_bytes = 4;
    bool u64 = false;
    bool f32 = false;
    bool f64 = false;
    bool fp() const { return f32 || f64; }
};

struct XInst;

struct UnitModel {
    std::string unit;
    std::vector<Param> params;
    std::string ret_type;
    std::string fp_mode;  // strict_ieee | bounded_reassoc | ftz_daz
    std::string fp_ftz_daz;  // second fp.mode argument verbatim, e.g. "ftz_daz=off" (empty when absent)
    std::vector<std::string> ensures;
    std::vector<std::string> size_reqs;  // proof.size(...) arguments
    std::vector<std::string> sealed;     // proof.sealed(...) arguments
    std::string oracle;                  // "spec(0,A,B) == +0.0" (from axiom.grounding)
    std::vector<std::pair<std::string, std::string>> grounding;  // every axiom.grounding `key: text` argument (Phase 2.4)
    bool wave_ssa = false;               // uop.lower(wave_ssa) vs uop.template(...)
    bool kernel_ctx = false;             // r9 = &abi::KernelCtx (wave_ssa units and KernelCtx-ABI templates)
    std::string uop_template;
    std::vector<std::pair<std::string, unsigned>> reg_in;  // name => gpr index
    const Directive* wave = nullptr;
    int trip = -1;                       // index of the trip-count parameter (first u64)
    bool spill = false;                  // abi.spill_frame(...) declared (Phase 1.2)
    uint16_t spill_gprs = 0, spill_xmms = 0;
    uint32_t spill_scratch = 0;
    // Phase 2.1: @type struct / enum declarations, layout-verified by parse_and_verify_types().
    TypeRegistry types;
    std::string type_error;  // first layout / element-type diagnostic (hybrid.type_layout)
    bool ok = false;
    std::string error;
    // Region parameter whose element type is the @type struct / enum `R` refers to (nullptr otherwise).
    const StructDecl* struct_of(std::string_view region) const {
        const int pi = param_index(region);
        return pi >= 0 && params[size_t(pi)].region ? types.find_struct(params[size_t(pi)].elem) : nullptr;
    }
    const EnumDecl* enum_of(std::string_view region) const {
        const int pi = param_index(region);
        return pi >= 0 && params[size_t(pi)].region ? types.find_enum(params[size_t(pi)].elem) : nullptr;
    }
    // Does the unit compute in binary64 (f64 parameters / elements / result / SSA values)?
    bool uses_f64 = false, uses_f32 = false;
    // ---- Phase 2.2: abi.spill_frame(auto, ..), abi.call_graph(..), @module / @fn -------------------------
    bool spill_auto = false;          // abi.spill_frame(auto, max_scratch=K): compiler-synthesized frame
    uint32_t spill_max_scratch = 0;   // K
    bool call_graph = false;          // abi.call_graph(max_depth=D, max_stack_bytes=S, acyclic=true)
    uint32_t cg_max_depth = 0, cg_max_stack = 0;
    std::string module;               // @module <name> ("" for a single-@unit file)
    struct Fn {                       // @fn <name>(params) -> RetType { proof.stack_bound(B) ... wave.return(..) }
        std::string name;
        std::vector<Param> params;
        std::string ret_type;
        uint32_t stack_bound = 0;
        bool has_stack_bound = false;
        const Directive* dir = nullptr;
    };
    std::vector<Fn> fns;
    const Fn* find_fn(std::string_view n) const {
        for (const Fn& f : fns) {
            if (f.name == n) return &f;
        }
        return nullptr;
    }
    // Certificate facts, bound by preconditions() (the Minimal TCB's own verified listing / frame / spans).
    std::vector<FunctionSpan> spans;  // empty: single function without abi.call_graph
    bool cert_spill = false;
    uint16_t cert_gprs = 0, cert_xmms = 0;
    uint32_t cert_frame = 0;
    uint32_t cert_cg_depth = 0, cert_cg_stack = 0;
    const std::vector<XInst>* xall = nullptr;  // the whole buffer (every span + gap padding)
    // Phase 2.2 constructs used anywhere in @wave / @fn bodies
    size_t n_while = 0, n_if = 0, n_switch = 0, n_checked = 0, n_call = 0, n_byte = 0;  // n_byte: byte.*_mask32 (Opt-C1)
    bool phase22() const { return n_while || n_if || n_switch || n_checked || n_call || n_byte || spill_auto || call_graph || !fns.empty(); }
    // ---- Phase 2.3: req arena.reserve_va / proof.borrow / proof.pow2 (parsed from the @axiom text, cross-checked
    // against the Minimal TCB's own IrContract by p23::tier1) and proof.bounds witnesses ------------------------------
    struct ArenaDecl {
        std::string region;
        uint64_t max_bytes = 0;
        uint64_t align = 0;
    };
    std::vector<ArenaDecl> arena;
    std::vector<std::pair<std::string, bool>> borrows;  // (region, exclusive)
    std::vector<std::string> pow2;                     // u64 parameters with req proof.pow2
    std::vector<std::string> oracle_zero;              // parameters the zero-trip oracle spec(..) binds to literal 0
    size_t n_bounds = 0;                               // proof.bounds witnesses in @wave / @fn bodies
    bool phase23() const { return !arena.empty() || !borrows.empty() || !pow2.empty(); }
    bool is_pow2_param(std::string_view n) const { return std::ranges::find(pow2, n) != pow2.end(); }
    // The Minimal TCB's own parse of the same preconditions (verify_ir, bound by preconditions() for Phase 2.3 units).
    bool tcb_contract_ok = false;
    IrContract tcb_contract;
    // ---- Phase 2.4 (JOT-HYBRID/8): @cap.grant(...) capabilities, the sealed __jot_cap_gate and cap.watchdog_poll() -------
    // IR side (build_model, re-parsed with the TCB's lattice parser but counted independently):
    bool cap_grant_ok = true;           // @cap.grant(...) present and well-formed (absent: an implicit none)
    std::string cap_grant_error;
    uint32_t ir_caps = 0;               // granted CapBit mask
    uint32_t ir_used_caps = 0;          // capabilities of every cap.<op>(...) of @wave / @fn bodies
    uint32_t ir_io_ops_mask = 0;        // bit k: CapOpId k appears in some body
    size_t n_cap_io = 0, n_polls = 0;   // cap.<io op>(...) / cap.watchdog_poll() statements
    // certificate side (bound by preconditions()): the gate span is split off the listing the generic tiers reason about
    uint32_t cert_granted = 0, cert_used = 0;
    bool cert_watchdog = false;
    bool cap_gate = false;              // the certificate's final span is the 24-byte __jot_cap_gate
    uint32_t cap_gate_off = 0, cap_slot_off = 0;
    uint64_t code_size = 0;
    uint32_t gate_pad_bytes = 0;            // canonical NOP alignment padding in front of the gate (excluded from X)
    std::vector<DecodedInst> gate_listing;  // the TCB's listing entries of the gate (5 instructions + the 8-byte slot)
    std::vector<uint8_t> gate_bytes;        // the 24 gate bytes of the verified buffer
    bool phase24() const { return ir_caps != 0 || n_cap_io != 0 || n_polls != 0 || cap_gate || cert_granted != 0; }

    int param_index(std::string_view n) const {
        for (size_t i = 0; i < params.size(); ++i) {
            if (params[i].name == n) return int(i);
        }
        return -1;
    }
    std::string trip_name() const { return trip >= 0 ? params[size_t(trip)].name : std::string("N"); }
    // Phase S1: a unit without any u64 parameter (a standalone entry over constant-length regions) has no trip-count
    // dimension: every extent is a literal, so the corpora and the abstract runs cover the whole input space shape.
    bool const_extents() const {
        return trip < 0 && std::ranges::all_of(params, [](const Param& p) {
            return !p.region || (!p.size_expr.empty() && std::ranges::all_of(p.size_expr, [](char c) { return c >= '0' && c <= '9'; }));
        });
    }
};

inline uint32_t elem_size(std::string_view t) {
    if (t == "f64" || t == "u64" || t == "i64") return 8;
    if (t == "u8" || t == "i8") return 1;
    if (t == "u16" || t == "i16") return 2;
    return 4;  // f32, u32, i32, csr_ptr<..>, index<..>
}

// Byte size of a region element: built-in scalar, sealed index / CSR pointer (u32) or a declared
// @type struct / enum (nullopt: unknown element type).
inline std::optional<uint32_t> region_elem_bytes(std::string_view t, const TypeRegistry& reg) {
    if (t.starts_with("csr_ptr<") || t.starts_with("index<")) return 4u;
    if (auto s = parse_scalar(t)) return uint32_t(scalar_size(*s));
    if (auto n = reg.sizeof_type(t); n && !parse_vec(t)) return uint32_t(*n);
    return std::nullopt;
}

inline UnitModel build_model(const UnitIR& ir) {
    UnitModel M;
    // @type layouts first: region element sizes of composite types come from the verified registry.
    {
        const TypeCheckResult tc = parse_and_verify_types(ir);
        M.types = tc.registry;
        if (!tc.ok) {
            const TypeDiagnostic& d = tc.diagnostics.front();
            M.type_error = std::format("{} {}: {} ({} @type diagnostic(s))", d.code, d.where, d.message, tc.diagnostics.size());
        }
    }
    if (const Directive* u = ir.find("unit")) M.unit = u->header;
    const Directive* ax = ir.find("axiom");
    const Directive* si = ir.find("silicon");
    M.wave = ir.find("wave");
    if (!ax || !si || !M.wave) {
        M.error = "unit lacks @axiom, @wave or @silicon";
        return M;
    }
    const std::string_view hdr = ax->header;
    const size_t arrow = hdr.rfind(" -> ");
    auto sig = arrow == std::string_view::npos ? std::nullopt : parse_call(hdr.substr(0, arrow), true);
    if (!sig) {
        M.error = "unparsable @axiom signature";
        return M;
    }
    M.ret_type = std::string(trim(hdr.substr(arrow + 4)));
    auto parse_param = [&M](const std::string& p) -> std::optional<Param> {
        const size_t colon = p.find(':');
        if (colon == std::string::npos) return std::nullopt;
        Param P;
        P.name = std::string(trim(std::string_view(p).substr(0, colon)));
        P.type = std::string(trim(std::string_view(p).substr(colon + 1)));
        const bool reg = P.type.starts_with("region<"), regm = P.type.starts_with("region_mut<");
        if ((reg || regm) && P.type.back() == '>') {
            P.region = true;
            P.mut = regm;
            const size_t open = P.type.find('<');
            const auto inner = split_args(std::string_view(P.type).substr(open + 1, P.type.size() - open - 2), true);
            if (inner.size() == 2) {
                P.elem = inner[0];
                P.size_expr = inner[1];
                P.elem_bytes = elem_size(P.elem);
                if (auto eb = region_elem_bytes(P.elem, M.types)) P.elem_bytes = *eb;
            }
        } else {
            P.u64 = P.type == "u64";
            P.f32 = P.type == "f32";
            P.f64 = P.type == "f64";
        }
        return P;
    };
    for (const Directive& d : ir.directives) {
        if (d.name == "module") M.module = d.header;
        if (d.name != "fn") continue;
        UnitModel::Fn F;
        F.dir = &d;
        const size_t fa = d.header.rfind(" -> ");
        auto fsig = fa == std::string::npos ? std::nullopt : parse_call(std::string_view(d.header).substr(0, fa), true);
        if (!fsig) {
            M.error = std::format("unparsable @fn signature '{}'", d.header);
            return M;
        }
        F.name = fsig->name;
        F.ret_type = std::string(trim(std::string_view(d.header).substr(fa + 4)));
        for (const std::string& p : fsig->args) {
            auto P = parse_param(p);
            if (!P) {
                M.error = std::format("@fn {}: unparsable parameter '{}'", F.name, p);
                return M;
            }
            F.params.push_back(std::move(*P));
        }
        for (const Stmt& s : d.body) {
            if (auto c = parse_call(s.head); c && c->name == "proof.stack_bound" && c->args.size() == 1) {
                if (auto b = tcb_detail::parse_uint(c->args[0])) {
                    F.stack_bound = uint32_t(std::min<uint64_t>(*b, UINT32_MAX));
                    F.has_stack_bound = true;
                }
            }
        }
        M.fns.push_back(std::move(F));
    }
    for (const std::string& p : sig->args) {
        const size_t colon = p.find(':');
        if (colon == std::string::npos) continue;
        Param P;
        P.name = std::string(trim(std::string_view(p).substr(0, colon)));
        P.type = std::string(trim(std::string_view(p).substr(colon + 1)));
        const bool reg = P.type.starts_with("region<"), regm = P.type.starts_with("region_mut<");
        if ((reg || regm) && P.type.back() == '>') {
            P.region = true;
            P.mut = regm;
            const size_t open = P.type.find('<');
            const auto inner = split_args(std::string_view(P.type).substr(open + 1, P.type.size() - open - 2), true);
            if (inner.size() == 2) {
                P.elem = inner[0];
                P.size_expr = inner[1];
                P.elem_bytes = elem_size(P.elem);
                if (auto eb = region_elem_bytes(P.elem, M.types)) {
                    P.elem_bytes = *eb;
                } else if (M.type_error.empty()) {
                    M.type_error = std::format("hybrid.type_unknown {}: region element type '{}' is neither a built-in scalar nor a declared "
                                               "@type struct / enum",
                                               P.name, P.elem);
                }
                M.uses_f64 |= P.elem == "f64";
                M.uses_f32 |= P.elem == "f32";
            }
        } else {
            P.u64 = P.type == "u64";
            P.f32 = P.type == "f32";
            P.f64 = P.type == "f64";
            M.uses_f64 |= P.f64;
            M.uses_f32 |= P.f32;
        }
        if (P.u64 && M.trip < 0) M.trip = int(M.params.size());
        M.params.push_back(std::move(P));
    }
    for (const Stmt& s : ax->body) {
        if (auto c = parse_call(s.head); c && c->name == "fp.mode" && !c->args.empty()) {
            M.fp_mode = c->args[0];
            M.fp_ftz_daz = c->args.size() == 2 ? c->args[1] : std::string{};
        }
        if (s.head.starts_with("ensures ")) M.ensures.push_back(s.head.substr(8));
        if (auto c = parse_call(s.head.starts_with("req ") ? std::string_view(s.head).substr(4) : std::string_view{});
            c && c->name == "proof.size" && c->args.size() == 1) {
            M.size_reqs.push_back(c->args[0]);
        }
        if (auto c = parse_call(s.head.starts_with("req ") ? std::string_view(s.head).substr(4) : std::string_view{});
            c && c->name == "proof.sealed" && c->args.size() == 1) {
            M.sealed.push_back(c->args[0]);
        }
        if (auto c = parse_call(s.head); c && c->name == "axiom.grounding") {
            for (const std::string& a : c->args) {
                if (a.starts_with("oracle:")) M.oracle = std::string(trim(std::string_view(a).substr(7)));
                if (const size_t colon = a.find(':'); colon != std::string::npos) {
                    M.grounding.emplace_back(std::string(trim(std::string_view(a).substr(0, colon))), std::string(trim(std::string_view(a).substr(colon + 1))));
                }
            }
        }
        // Phase 2.3 preconditions (the TCB's verify_ir() enforces their well-formedness; p23::tier1 binds both parses)
        if (auto c = parse_call(s.head.starts_with("req ") ? std::string_view(s.head).substr(4) : std::string_view{})) {
            if (c->name == "arena.reserve_va" && c->args.size() == 3) {
                UnitModel::ArenaDecl a;
                a.region = c->args[0];
                for (size_t k = 1; k < 3; ++k) {
                    const size_t eq = c->args[k].find('=');
                    if (eq == std::string::npos) continue;
                    const std::string_view key = trim(std::string_view(c->args[k]).substr(0, eq));
                    const auto v = tcb_detail::parse_uint(trim(std::string_view(c->args[k]).substr(eq + 1)));
                    if (key == "max_bytes" && v) a.max_bytes = *v;
                    if (key == "align" && v) a.align = *v;
                }
                M.arena.push_back(std::move(a));
            } else if (c->name == "proof.borrow" && c->args.size() == 2) {
                M.borrows.emplace_back(c->args[0], c->args[1] == "exclusive");
            } else if (c->name == "proof.pow2" && c->args.size() == 1) {
                M.pow2.push_back(c->args[0]);
            }
        }
    }
    // The zero-trip oracle spec(a0, .., an) == v binds every parameter written as the literal 0.
    if (auto open = M.oracle.find('('), close = M.oracle.find(')'); open != std::string::npos && close != std::string::npos && close > open) {
        const auto args = split_args(std::string_view(M.oracle).substr(open + 1, close - open - 1), false);
        for (size_t k = 0; k < args.size() && k < M.params.size(); ++k) {
            if (trim(args[k]) == "0" && !M.params[k].region) M.oracle_zero.push_back(M.params[k].name);
        }
    }
    // Phase 2.4: @cap.grant(...) (the TCB's own lattice parser; verify_ir already rejected malformed grants) and every
    // cap.<op>(...) of the @wave / @fn bodies, counted here independently of the TCB and the compiler.
    if (const Directive* cg = ir.find("cap.grant")) {
        std::string why;
        const auto m = tcb_detail::parse_cap_grant(cg->header, [&](std::string code, std::string msg) {
            if (why.empty()) why = std::format("{} ({})", msg, code);
        });
        if (!m || cg->has_block || !cg->target.empty()) {
            M.cap_grant_ok = false;
            M.cap_grant_error = why.empty() ? std::string("malformed @cap.grant") : why;
        } else {
            M.ir_caps = *m;
        }
    }
    {
        std::function<void(const std::vector<Stmt>&)> caps = [&](const std::vector<Stmt>& body) {
            for (const Stmt& s : body) {
                for (const tcb_detail::CapOpUse& u : tcb_detail::find_cap_ops(s.head)) {
                    const auto sig = tcb_detail::cap_op_signature(u.name);
                    if (!sig) continue;
                    M.ir_used_caps |= sig->first;
                    if (u.name == "watchdog_poll") {
                        ++M.n_polls;
                        continue;
                    }
                    ++M.n_cap_io;
                    for (uint32_t op = kCapOpMin; op <= kCapOpMax; ++op) {
                        if (u.name == cap_op_name(op)) M.ir_io_ops_mask |= 1u << op;
                    }
                }
                caps(s.body);
            }
        };
        caps(M.wave->body);
        for (const UnitModel::Fn& f : M.fns) caps(f.dir->body);
    }
    // Phase 2.3 container units: the trip-count dimension is the first parameter the zero-trip oracle binds to 0 (the
    // leading u64 of a container signature is usually its capacity, e.g. Cap); every other unit keeps the first u64.
    // Phase 2.4 capability units follow the same rule (cap_fs_checksum: the zero-trip oracle binds Cap, not PathLen).
    if ((M.phase23() || M.ir_caps != 0) && !M.oracle_zero.empty()) {
        const int z = M.param_index(M.oracle_zero.front());
        if (z >= 0 && M.params[size_t(z)].u64) M.trip = z;
    }
    for (const Stmt& s : si->body) {
        if (s.head == "uop.lower(wave_ssa)") M.wave_ssa = true;
        if (auto c = parse_call(s.head); c && c->name == "uop.template" && c->args.size() == 1) M.uop_template = c->args[0];
        if (s.head.starts_with("abi.call_graph")) {
            auto g = tcb_detail::parse_call_graph(s.head);
            if (!g || M.call_graph) {
                M.error = g ? std::string("more than one abi.call_graph") : g.error();
                return M;
            }
            M.call_graph = true;
            M.cg_max_depth = g->first;
            M.cg_max_stack = g->second;
        }
        if (s.head.starts_with("abi.spill_frame") && tcb_detail::is_spill_frame_auto(s.head)) {
            auto k = tcb_detail::parse_spill_frame_auto(s.head);
            if (!k || M.spill) {
                M.error = k ? std::string("more than one abi.spill_frame") : k.error();
                return M;
            }
            M.spill = true;
            M.spill_auto = true;
            M.spill_max_scratch = *k;
            M.spill_gprs = 0;
            M.spill_xmms = 0;
            M.spill_scratch = *k;
        } else if (s.head.starts_with("abi.spill_frame")) {
            auto f = tcb_detail::parse_spill_frame(s.head);
            if (!f || M.spill) {
                M.error = f ? std::string("more than one abi.spill_frame") : f.error();
                return M;
            }
            M.spill = true;
            M.spill_gprs = f->gprs;
            M.spill_xmms = f->xmms;
            M.spill_scratch = f->scratch;
        }
        if (s.head.starts_with("abi.reg_graph ")) {
            const size_t in = s.head.find(" in(");
            if (in != std::string::npos) {
                const size_t close = s.head.find(')', in);
                if (close != std::string::npos) {
                    for (const std::string& b : split_args(std::string_view(s.head).substr(in + 4, close - in - 4), false)) {
                        const size_t arr = b.find("=>");
                        if (arr == std::string::npos) continue;
                        auto r = tcb_detail::parse_gpr_reg(trim(std::string_view(b).substr(arr + 2)));
                        if (r) M.reg_in.emplace_back(std::string(trim(std::string_view(b).substr(0, arr))), *r);
                    }
                }
            }
        }
    }
    // Templates that share the generic KernelCtx ABI (Phase 2: axpy_f32.aot_regime_nt).
    M.kernel_ctx = M.wave_ssa || M.uop_template == "axpy_f32.aot_regime_nt";
    // Precision of the computation: result type, f64 / f32 parameters and elements, typed @wave values.
    M.uses_f64 |= M.ret_type == "f64";
    M.uses_f32 |= M.ret_type == "f32";
    for (const StructDecl& sd : M.types.structs) {
        for (const StructField& f : sd.fields) {
            M.uses_f64 |= f.type_name == "f64";
            M.uses_f32 |= f.type_name == "f32";
        }
    }
    for (const EnumDecl& ed : M.types.enums) {
        for (const EnumVariant& v : ed.variants) {
            for (const EnumVariantField& f : v.fields) {
                M.uses_f64 |= f.type_name == "f64";
                M.uses_f32 |= f.type_name == "f32";
            }
        }
    }
    std::function<void(const std::vector<Stmt>&)> scan = [&](const std::vector<Stmt>& body) {
        for (const Stmt& s : body) {
            M.uses_f64 |= s.head.find(":f64 ") != std::string::npos || s.head.find(",f64>") != std::string::npos;
            M.uses_f32 |= s.head.find(":f32 ") != std::string::npos || s.head.find(",f32>") != std::string::npos;
            scan(s.body);
        }
    };
    scan(M.wave->body);
    std::function<void(const std::vector<Stmt>&)> count22 = [&](const std::vector<Stmt>& body) {
        for (const Stmt& s : body) {
            M.n_while += s.head.starts_with("wave.while ");
            M.n_if += s.head.starts_with("wave.if (");
            M.n_switch += s.head.starts_with("wave.switch (");
            M.n_checked += s.head.find(".checked(") != std::string::npos;
            M.n_call += s.head.find("call.direct(") != std::string::npos;
            M.n_byte += s.head.find("= byte.") != std::string::npos;
            M.n_bounds += s.head.starts_with("proof.bounds(");
            count22(s.body);
        }
    };
    count22(M.wave->body);
    for (const UnitModel::Fn& f : M.fns) count22(f.dir->body);
    M.ok = true;
    return M;
}

// ---- @wave statement shapes ---------------------------------------------------------
struct Def {  // "%x:T = op<...>(args)" or template "%acc[0..3]:T = op(...)" or "%cnt = expr"
    std::string lhs;   // "%x" / "%acc[0..3]" / "%cnt"
    std::string type;  // may be empty
    std::string rhs;   // full right-hand side
    std::string op;    // call name without <...>, or "" when rhs is not a single call
    std::vector<std::string> args;
};

inline std::optional<Def> parse_def(std::string_view head) {
    if (head.empty() || head.front() != '%') return std::nullopt;
    const size_t eq = head.find(" = ");
    if (eq == std::string_view::npos) return std::nullopt;
    Def d;
    std::string_view lhs = head.substr(0, eq);
    const size_t colon = lhs.find(':');
    if (colon != std::string_view::npos) {
        d.type = std::string(lhs.substr(colon + 1));
        lhs = lhs.substr(0, colon);
    }
    d.lhs = std::string(lhs);
    d.rhs = std::string(head.substr(eq + 3));
    const size_t paren = d.rhs.find('(');
    if (paren != std::string::npos && d.rhs.back() == ')') {
        std::string name = d.rhs.substr(0, paren);
        const size_t lt = name.find('<');
        const std::string base = lt == std::string::npos ? name : name.substr(0, lt);
        // A single call iff the matching ')' of the first '(' is the last character.
        int depth = 0;
        size_t close = std::string::npos;
        for (size_t i = paren; i < d.rhs.size(); ++i) {
            if (d.rhs[i] == '(') ++depth;
            if (d.rhs[i] == ')' && --depth == 0) {
                close = i;
                break;
            }
        }
        if (close == d.rhs.size() - 1 && base.find(' ') == std::string::npos) {
            d.op = base;
            d.args = split_args(std::string_view(d.rhs).substr(paren + 1, d.rhs.size() - paren - 2), true);
        }
    }
    return d;
}

struct LoopHdr {
    bool generic = false;  // wave.for (generic) vs wave.loop (template)
    std::string iv, lb, ub, step = "1";
    uint64_t unroll = 1;
    bool while_form = false;  // wave.loop ... (%i = 0 .. while(cond) step S)
    std::string while_cond;
    std::vector<std::pair<std::string, std::string>> iters;  // (%acc, %init)
    std::vector<std::string> results;
};

inline std::optional<LoopHdr> parse_loop(std::string_view h) {
    LoopHdr L;
    auto take_unroll = [&](std::string_view s) {
        const size_t u = s.find(" unroll(");
        if (u != std::string_view::npos) {
            const size_t c = s.find(')', u);
            if (auto v = tcb_detail::parse_uint(s.substr(u + 8, c - u - 8))) L.unroll = *v;
        }
    };
    if (h.starts_with("wave.for ")) {
        L.generic = true;
        std::string_view rest = h.substr(9);
        const size_t itr = rest.find(" iter(");
        std::string_view head = itr == std::string_view::npos ? rest : rest.substr(0, itr);
        take_unroll(head);
        if (itr != std::string_view::npos) {
            const std::string_view tail = rest.substr(itr + 6);
            const size_t close = tail.find(')');
            if (close == std::string_view::npos) return std::nullopt;
            for (const std::string& a : split_args(tail.substr(0, close), false)) {
                const size_t e = a.find(" = ");
                if (e == std::string::npos) return std::nullopt;
                L.iters.emplace_back(a.substr(0, e), a.substr(e + 3));
            }
            const size_t arr = tail.find("-> (", close);
            if (arr != std::string_view::npos) {
                const size_t rc = tail.find(')', arr);
                for (const std::string& a : split_args(tail.substr(arr + 4, rc - arr - 4), false)) L.results.push_back(a);
            }
        }
        // "%i = LB to UB step S [unroll(U)]"
        const size_t eq = head.find(" = "), to = head.find(" to "), st = head.find(" step ");
        if (eq == std::string_view::npos || to == std::string_view::npos || st == std::string_view::npos) return std::nullopt;
        L.iv = std::string(head.substr(0, eq));
        L.lb = std::string(head.substr(eq + 3, to - eq - 3));
        L.ub = std::string(head.substr(to + 4, st - to - 4));
        std::string_view step = head.substr(st + 6);
        const size_t sp = step.find(' ');
        L.step = std::string(sp == std::string_view::npos ? step : step.substr(0, sp));
        return L;
    }
    if (h.starts_with("wave.loop ")) {
        const size_t open = h.find('(');
        if (open == std::string_view::npos) return std::nullopt;
        int depth = 0;
        size_t close = std::string_view::npos;
        for (size_t i = open; i < h.size(); ++i) {
            if (h[i] == '(') ++depth;
            if (h[i] == ')' && --depth == 0) {
                close = i;
                break;
            }
        }
        if (close == std::string_view::npos) return std::nullopt;
        take_unroll(h.substr(close));
        const std::string_view in = h.substr(open + 1, close - open - 1);
        const size_t eq = in.find(" = "), dd = in.find(" .. ");
        if (eq == std::string_view::npos || dd == std::string_view::npos) return std::nullopt;
        L.iv = std::string(in.substr(0, eq));
        L.lb = std::string(in.substr(eq + 3, dd - eq - 3));
        std::string_view rest = in.substr(dd + 4);
        const size_t st = rest.rfind(" step ");
        std::string_view ub = st == std::string_view::npos ? rest : rest.substr(0, st);
        if (st != std::string_view::npos) L.step = std::string(rest.substr(st + 6));
        if (ub.starts_with("while(") && ub.back() == ')') {
            L.while_form = true;
            L.while_cond = std::string(ub.substr(6, ub.size() - 7));
        } else {
            L.ub = std::string(ub);
        }
        return L;
    }
    return std::nullopt;
}

// Phase 2.2: iter(...) / -> (...) lists of wave.for / wave.while / wave.if / wave.switch heads.
struct CfHead {
    std::vector<std::pair<std::string, std::string>> iters;      // (%v, init)
    std::vector<std::pair<std::string, std::string>> results;    // (%r, type or "")
};
inline CfHead parse_cf_head(std::string_view h) {
    CfHead c;
    auto list = [&](size_t open) -> std::vector<std::string> {
        int depth = 0;
        for (size_t k = open; k < h.size(); ++k) {
            if (h[k] == '(') ++depth;
            if (h[k] == ')' && --depth == 0) return split_args(h.substr(open + 1, k - open - 1), false);
        }
        return {};
    };
    if (const size_t it = h.find(" iter("); it != std::string_view::npos) {
        for (const std::string& a : list(it + 5)) {
            const size_t e = a.find(" = ");
            if (e != std::string::npos) c.iters.emplace_back(a.substr(0, e), a.substr(e + 3));
        }
    }
    if (const size_t ar = h.find("-> ("); ar != std::string_view::npos) {
        for (const std::string& a : list(ar + 3)) {
            const size_t colon = a.find(':');
            c.results.emplace_back(colon == std::string::npos ? a : a.substr(0, colon), colon == std::string::npos ? std::string{} : a.substr(colon + 1));
        }
    }
    return c;
}

// Types of every named value of an SSA body: parameters, typed defs, loop-carried iter values (typed by their
// init), loop results (typed by their iter) and typed wave.if / wave.switch results.
inline std::map<std::string, std::string, std::less<>> value_types(const std::vector<Param>& params, const std::vector<Stmt>& body) {
    std::map<std::string, std::string, std::less<>> t;
    for (const Param& p : params) t[p.name] = p.type;
    std::function<void(const std::vector<Stmt>&)> go = [&](const std::vector<Stmt>& b) {
        for (const Stmt& s : b) {
            if (auto d = parse_def(s.head); d && !d->type.empty()) t[d->lhs] = d->type;
            const bool loop = s.head.starts_with("wave.for ") || s.head.starts_with("wave.while ");
            if (loop || s.head.starts_with("wave.if (") || s.head.starts_with("wave.switch (")) {
                const CfHead c = parse_cf_head(s.head);
                for (const auto& [v, init] : c.iters) {
                    if (auto it = t.find(trim(init)); it != t.end()) t[v] = it->second;
                }
                for (size_t k = 0; k < c.results.size(); ++k) {
                    if (!c.results[k].second.empty()) t[c.results[k].first] = c.results[k].second;
                    else if (loop && k < c.iters.size()) {
                        if (auto it = t.find(c.iters[k].first); it != t.end()) t[c.results[k].first] = it->second;
                    }
                }
            }
            if (s.head.starts_with("wave.for ")) {  // the induction variable
                if (auto L = parse_loop(s.head)) t[L->iv] = "u64";
            }
            go(s.body);
        }
    };
    go(body);
    return t;
}

// =====================================================================================
// Operand recovery over the TCB listing (independent of the encoder; lengths cross-checked)
// =====================================================================================
struct MemOperand {
    int base = -1;   // GPR, -1 none, -2 rip
    int index = -1;  // GPR (or vector register when vsib), -1 none
    int scale = 1;
    int64_t disp = 0;
    bool vsib = false;
};

struct XInst {
    size_t offset = 0, length = 0;
    std::string mnemonic;
    Flow flow = Flow::Seq;
    int64_t target = -1;
    bool vex = false;
    uint8_t map = 0, pp = 0, opc = 0;
    bool W = false, L = false;
    // legacy
    uint8_t op = 0, op2 = 0;
    bool two_byte = false, o66 = false, f3 = false;
    int opsize = 32;  // operand size in bits (legacy)
    bool has_modrm = false;
    int reg = -1;    // ModRM.reg (with REX.R / VEX.R)
    int digit = -1;  // ModRM.reg & 7
    bool mem = false;
    int rm = -1;  // register form r/m
    MemOperand m;
    int vvvv = -1;
    bool has_imm = false;
    int64_t imm = 0;
    int is4 = -1;
    int embedded = -1;
    int cc = -1;  // jcc / cmovcc / setcc condition nibble
    bool rex = false;   // a REX prefix is present (8-bit registers 4..7 are spl..dil, not ah..bh)
    bool call = false;  // Phase 2.2: E8 rel32 direct call (target = absolute callee entry)
};

namespace xdec {

struct Cursor {
    std::span<const uint8_t> code;
    size_t p = 0;
    bool ok = true;
    uint8_t u8() {
        if (p >= code.size()) {
            ok = false;
            return 0;
        }
        return code[p++];
    }
    int64_t sdisp(size_t n) {
        if (p + n > code.size()) {
            ok = false;
            return 0;
        }
        uint64_t v = 0;
        for (size_t i = 0; i < n; ++i) v |= uint64_t(code[p + i]) << (8 * i);
        p += n;
        if (n == 1) return int8_t(v);
        if (n == 2) return int16_t(v);
        if (n == 4) return int32_t(uint32_t(v));
        return int64_t(v);
    }
};

inline void modrm(Cursor& c, XInst& x, unsigned R, unsigned X, unsigned B, bool vsib) {
    const uint8_t b = c.u8();
    const unsigned mod = b >> 6;
    x.has_modrm = true;
    x.reg = int(((b >> 3) & 7u) | (R << 3));
    x.digit = int((b >> 3) & 7u);
    const unsigned rm = b & 7u;
    if (mod == 3) {
        x.mem = false;
        x.rm = int(rm | (B << 3));
        return;
    }
    x.mem = true;
    x.m.vsib = vsib;
    size_t disp = mod == 1 ? 1 : mod == 2 ? 4 : 0;
    if (rm == 4) {
        const uint8_t sib = c.u8();
        const unsigned base = sib & 7u, index = ((sib >> 3) & 7u) | (X << 3);
        x.m.scale = 1 << (sib >> 6);
        x.m.index = (!vsib && index == 4) ? -1 : int(index);
        if (base == 5 && mod == 0) {
            x.m.base = -1;
            disp = 4;
        } else {
            x.m.base = int(base | (B << 3));
        }
    } else if (rm == 5 && mod == 0) {
        x.m.base = -2;
        disp = 4;
    } else {
        x.m.base = int(rm | (B << 3));
    }
    x.m.disp = c.sdisp(disp);
}

inline bool decode_vex(Cursor& c, XInst& x) {
    const uint8_t esc = c.u8();
    unsigned R = 0, X = 0, B = 0, W = 0, map = 1, vvvv = 0, L = 0, pp = 0;
    if (esc == 0xC5) {
        const uint8_t v1 = c.u8();
        R = ((v1 >> 7) & 1u) ^ 1u;
        vvvv = (~unsigned(v1) >> 3) & 15u;
        L = (v1 >> 2) & 1u;
        pp = v1 & 3u;
    } else {
        const uint8_t v1 = c.u8(), v2 = c.u8();
        R = ((v1 >> 7) & 1u) ^ 1u;
        X = ((v1 >> 6) & 1u) ^ 1u;
        B = ((v1 >> 5) & 1u) ^ 1u;
        map = v1 & 0x1Fu;
        W = (v2 >> 7) & 1u;
        vvvv = (~unsigned(v2) >> 3) & 15u;
        L = (v2 >> 2) & 1u;
        pp = v2 & 3u;
    }
    x.vex = true;
    x.map = uint8_t(map);
    x.pp = uint8_t(pp);
    x.W = W != 0;
    x.L = L != 0;
    x.vvvv = int(vvvv);
    x.opc = c.u8();
    if (map == 1 && x.opc == 0x77) return c.ok;  // vzeroupper
    if (map == 2 && pp == 1 && x.opc == 0x92) {
        modrm(c, x, R, X, B, true);
        return c.ok;
    }
    const tcb_detail::VexOp* e = tcb_detail::find_vex(uint8_t(map), uint8_t(pp), x.opc);
    if (!e) return false;
    modrm(c, x, R, X, B, false);
    if (e->imm8) {
        x.has_imm = true;
        const uint8_t ib = c.u8();
        x.imm = ib;
        if (e->is4) x.is4 = int(ib >> 4);
    }
    return c.ok;
}

inline bool decode_legacy(Cursor& c, XInst& x, uint8_t rex, bool o66, bool f3) {
    const unsigned W = (rex >> 3) & 1u, R = (rex >> 2) & 1u, X = (rex >> 1) & 1u, B = rex & 1u;
    x.rex = rex != 0;
    x.o66 = o66;
    x.f3 = f3;
    x.W = W != 0;
    x.opsize = W ? 64 : o66 ? 16 : 32;
    const size_t immz = (o66 && !W) ? 2 : 4;
    const uint8_t op = c.u8();
    x.op = op;
    size_t imm = 0;
    bool mrm = false;
    if (op == 0x0F) {
        x.two_byte = true;
        const uint8_t op2 = c.u8();
        x.op2 = op2;
        if (op2 == 0x1F || op2 == 0x18 || op2 == 0xAF || op2 == 0xB6 || op2 == 0xB7 || op2 == 0xBE || op2 == 0xBF || op2 == 0xB8 ||
            op2 == 0xBC || op2 == 0xBD || op2 == 0xAE || (op2 >= 0x40 && op2 <= 0x4F) || (op2 >= 0x90 && op2 <= 0x9F) ||
            op2 == 0x00 || op2 == 0x01) {
            mrm = true;
        }
        if (op2 >= 0x40 && op2 <= 0x4F) x.cc = op2 & 15;
        if (op2 >= 0x90 && op2 <= 0x9F) x.cc = op2 & 15;
        if (op2 >= 0x80 && op2 <= 0x8F) {
            x.cc = op2 & 15;
            const int64_t rel = c.sdisp(4);
            x.target = int64_t(c.p) + rel;
        }
        if (op2 >= 0xC8 && op2 <= 0xCF) x.embedded = int((op2 & 7u) | (B << 3));
        if (mrm) modrm(c, x, R, X, B, false);
        return c.ok;
    }
    if (op < 0x40 && (op & 7u) <= 5u) {
        if ((op & 7u) <= 3u) mrm = true;
        else imm = (op & 7u) == 4u ? 1 : immz;
        if ((op & 1u) == 0 && (op & 7u) != 5u && (op & 7u) != 3u) x.opsize = 8;  // byte forms 0,2,4
    } else {
        switch (op) {
            case 0x63: mrm = true; break;
            case 0x69: mrm = true; imm = immz; break;
            case 0x6B: mrm = true; imm = 1; break;
            case 0x80: mrm = true; imm = 1; x.opsize = 8; break;
            case 0x81: mrm = true; imm = immz; break;
            case 0x83: mrm = true; imm = 1; break;
            case 0x84: case 0x86: case 0x88: case 0x8A: mrm = true; x.opsize = 8; break;
            case 0x85: case 0x87: case 0x89: case 0x8B: case 0x8D: mrm = true; break;
            case 0x90: if (B) x.embedded = 8; break;
            case 0x98: case 0x99: case 0xC3: break;
            case 0xA8: imm = 1; x.opsize = 8; break;
            case 0xA9: imm = immz; break;
            case 0xC0: mrm = true; imm = 1; x.opsize = 8; break;
            case 0xC1: mrm = true; imm = 1; break;
            case 0xD0: case 0xD2: mrm = true; x.opsize = 8; break;
            case 0xD1: case 0xD3: mrm = true; break;
            case 0xC6: mrm = true; imm = 1; x.opsize = 8; break;
            case 0xC7: mrm = true; imm = immz; break;
            case 0xE9: x.target = c.sdisp(4); x.target += int64_t(c.p); break;
            case 0xE8:  // Phase 2.2 call rel32 (abi.call_graph): the TCB admits it only to a helper span entry
                x.target = c.sdisp(4);
                x.target += int64_t(c.p);
                x.call = true;
                break;
            case 0xEB: x.target = c.sdisp(1); x.target += int64_t(c.p); break;
            case 0xF6: case 0xFE: mrm = true; x.opsize = 8; break;
            case 0xF7: case 0xFF: mrm = true; break;
            default:
                if (op >= 0x70 && op <= 0x7F) {
                    x.cc = op & 15;
                    x.target = c.sdisp(1);
                    x.target += int64_t(c.p);
                } else if (op >= 0x91 && op <= 0x97) {
                    x.embedded = int((op & 7u) | (B << 3));
                } else if (op >= 0x50 && op <= 0x5F) {  // push / pop r64 (abi.spill_frame prologue / epilogue only)
                    x.embedded = int((op & 7u) | (B << 3));
                    x.opsize = 64;
                } else if (op >= 0xB0 && op <= 0xB7) {
                    x.embedded = int((op & 7u) | (B << 3));
                    imm = 1;
                    x.opsize = 8;
                } else if (op >= 0xB8 && op <= 0xBF) {
                    x.embedded = int((op & 7u) | (B << 3));
                    imm = W ? 8 : immz;
                } else {
                    return false;
                }
        }
    }
    if (mrm) modrm(c, x, R, X, B, false);
    if ((op == 0xF6 || op == 0xF7) && x.digit == 0) imm = op == 0xF6 ? 1 : immz;
    if (imm) {
        x.has_imm = true;
        x.imm = c.sdisp(imm);
    }
    return c.ok;
}

}  // namespace xdec

inline std::expected<std::vector<XInst>, std::string> recover_operands(std::span<const uint8_t> code,
                                                                       const std::vector<DecodedInst>& listing) {
    std::vector<XInst> out;
    out.reserve(listing.size());
    for (const DecodedInst& d : listing) {
        XInst x;
        x.offset = d.offset;
        x.mnemonic = d.mnemonic;
        x.flow = d.flow;
        xdec::Cursor c{code, d.offset};
        bool o66 = false, f3 = false;
        while (c.p < code.size() && (code[c.p] == 0x66 || code[c.p] == 0xF2 || code[c.p] == 0xF3)) {
            if (code[c.p] == 0x66) o66 = true;
            if (code[c.p] == 0xF3) f3 = true;
            ++c.p;
        }
        uint8_t rex = 0;
        if (c.p < code.size() && (code[c.p] & 0xF0) == 0x40) rex = code[c.p++];
        bool ok = false;
        if (c.p < code.size() && (code[c.p] == 0xC4 || code[c.p] == 0xC5)) ok = xdec::decode_vex(c, x);
        else ok = xdec::decode_legacy(c, x, rex, o66, f3);
        x.length = c.p - d.offset;
        if (!ok || x.length != d.length) {
            return std::unexpected(std::format("operand recovery disagrees with the TCB at pc=0x{:04x} ({}: {} vs {} bytes)", d.offset,
                                               d.mnemonic, x.length, d.length));
        }
        if ((x.flow == Flow::Jcc || x.flow == Flow::Jmp) && x.target != d.target) {
            return std::unexpected(std::format("branch target disagrees with the TCB at pc=0x{:04x}", d.offset));
        }
        if (x.call && d.target >= 0 && x.target != d.target) {
            return std::unexpected(std::format("call target disagrees with the TCB at pc=0x{:04x}", d.offset));
        }
        out.push_back(std::move(x));
    }
    return out;
}

inline const char* kGprNames[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                    "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};

inline std::string reg_name(int r, int bits = 64) {
    if (r < 0 || r > 15) return "?";
    if (bits == 64) return kGprNames[r];
    if (r >= 8) return std::string(kGprNames[r]) + (bits == 32 ? "d" : bits == 16 ? "w" : "b");
    static const char* k32[8] = {"eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"};
    return bits == 32 ? k32[r] : std::string(kGprNames[r]);
}

// GPRs written by an instruction (register-form destinations only; memory destinations excluded).
inline uint16_t gpr_defs(const XInst& x) {
    auto bit = [](int r) { return r >= 0 && r < 16 ? uint16_t(1u << r) : uint16_t(0); };
    // Phase 2.2 direct call: the callee may clobber every Win64 volatile GPR (rax, rcx, rdx, r8..r11)
    if (x.call) return uint16_t(bit(0) | bit(1) | bit(2) | bit(8) | bit(9) | bit(10) | bit(11));
    if (x.vex) {
        const tcb_detail::VexOp* e = tcb_detail::find_vex(x.map, x.pp, x.opc);
        if (e && e->reg == tcb_detail::RK::Gpr) return bit(x.reg);
        if (x.map == 1 && x.pp == 1 && x.opc == 0x7E && !x.mem) return bit(x.rm);
        return 0;
    }
    const uint8_t op = x.op;
    if (x.two_byte) {
        const uint8_t o2 = x.op2;
        if (o2 == 0xAF || o2 == 0xB6 || o2 == 0xB7 || o2 == 0xBE || o2 == 0xBF || o2 == 0xB8 || o2 == 0xBC || o2 == 0xBD ||
            (o2 >= 0x40 && o2 <= 0x4F)) {
            return bit(x.reg);
        }
        if (o2 >= 0x90 && o2 <= 0x9F) return x.mem ? 0 : bit(x.rm);
        if (o2 >= 0xC8 && o2 <= 0xCF) return bit(x.embedded);
        return 0;
    }
    if (op < 0x40 && (op & 7u) <= 5u) {
        if ((op >> 3) == 7) return 0;  // cmp
        switch (op & 7u) {
            case 0: case 1: return x.mem ? 0 : bit(x.rm);
            case 2: case 3: return bit(x.reg);
            default: return bit(0);
        }
    }
    switch (op) {
        case 0x80: case 0x81: case 0x83: return (x.digit == 7 || x.mem) ? 0 : bit(x.rm);
        case 0x86: case 0x87: return uint16_t(bit(x.reg) | (x.mem ? 0 : bit(x.rm)));
        case 0x88: case 0x89: case 0xC6: case 0xC7: return x.mem ? 0 : bit(x.rm);
        case 0x8A: case 0x8B: case 0x8D: case 0x63: case 0x69: case 0x6B: return bit(x.reg);
        case 0x98: return bit(0);
        case 0x99: return bit(2);
        case 0xC0: case 0xC1: case 0xD0: case 0xD1: case 0xD2: case 0xD3: return x.mem ? 0 : bit(x.rm);
        case 0xF6: case 0xF7:
            if (x.digit == 2 || x.digit == 3) return x.mem ? 0 : bit(x.rm);
            if (x.digit >= 4) return uint16_t(bit(0) | bit(2));
            return 0;
        case 0xFE: case 0xFF: return (x.digit <= 1 && !x.mem) ? bit(x.rm) : 0;
        default: break;
    }
    if ((op >= 0x91 && op <= 0x97)) return uint16_t(bit(0) | bit(x.embedded));
    if (op >= 0x58 && op <= 0x5F) return bit(x.embedded);  // pop r64
    if (op >= 0xB0 && op <= 0xBF) return bit(x.embedded);
    return 0;
}

inline bool writes_flags(const XInst& x) {
    if (x.call) return true;  // Phase 2.2: RFLAGS is volatile across a call
    if (x.vex) return (x.map == 1 && x.pp == 0 && (x.opc == 0x2E || x.opc == 0x2F)) || (x.map == 2 && x.pp == 0 && (x.opc == 0xF2 || x.opc == 0xF5));
    const uint8_t op = x.op;
    if (x.two_byte) return x.op2 == 0xAF || x.op2 == 0xB8 || x.op2 == 0xBC || x.op2 == 0xBD;
    if (op < 0x40 && (op & 7u) <= 5u) return true;
    switch (op) {
        case 0x69: case 0x6B: case 0x80: case 0x81: case 0x83: case 0x84: case 0x85: case 0xA8: case 0xA9:
        case 0xC0: case 0xC1: case 0xD0: case 0xD1: case 0xD2: case 0xD3: return true;
        case 0xF6: case 0xF7: return x.digit != 2;
        case 0xFE: case 0xFF: return x.digit <= 1;
        default: return false;
    }
}

// ALU kind of a legacy instruction: 0 add 1 or 2 adc 3 sbb 4 and 5 sub 6 xor 7 cmp, -1 otherwise.
inline int alu_kind(const XInst& x) {
    if (x.vex || x.two_byte) return -1;
    if (x.op < 0x40 && (x.op & 7u) <= 5u) return x.op >> 3;
    if (x.op == 0x80 || x.op == 0x81 || x.op == 0x83) return x.digit;
    return -1;
}
inline bool is_inc(const XInst& x) { return !x.vex && !x.two_byte && (x.op == 0xFE || x.op == 0xFF) && x.digit == 0; }
inline bool is_dec(const XInst& x) { return !x.vex && !x.two_byte && (x.op == 0xFE || x.op == 0xFF) && x.digit == 1; }
inline bool is_shift(const XInst& x) { return !x.vex && !x.two_byte && (x.op == 0xC0 || x.op == 0xC1 || x.op == 0xD0 || x.op == 0xD1 || x.op == 0xD2 || x.op == 0xD3); }
inline bool is_test(const XInst& x) {
    return !x.vex && !x.two_byte && (x.op == 0x84 || x.op == 0x85 || x.op == 0xA8 || x.op == 0xA9 || ((x.op == 0xF6 || x.op == 0xF7) && x.digit == 0));
}
inline bool is_vex_op(const XInst& x, uint8_t map, uint8_t pp, uint8_t opc) { return x.vex && x.map == map && x.pp == pp && x.opc == opc; }

// =====================================================================================
// TIER 1 -- symbolic algebra & Higham rounding-depth calculus
// =====================================================================================
inline void fail(TierReport& R, std::string code, std::string where, std::string msg) {
    R.diagnostics.push_back(Diagnostic{std::move(code), std::move(where), std::move(msg)});
}

// Rounding-depth interpreter over the @wave statements for ONE concrete trip value n.
// Generic (`wave.for`, SSA ops) and template (`wave.loop`, %acc[0..3], fma_tile4) forms.
class DepthInterp {
public:
    DepthInterp(const UnitModel& M, bool row_mode) : M_(M), row_mode_(row_mode) {}

    // Returns D_wave(n): the maximal number of roundings on any path into the result.
    std::optional<int64_t> run(int64_t n) {
        if (def_types_.empty()) {
            walk(M_.wave->body, [&](const Stmt& s, size_t) {
                if (auto d = parse_def(s.head); d && !d->type.empty()) def_types_[d->lhs] = d->type;
            });
        }
        n_ = n;
        result_.reset();
        err_.clear();
        Env env;
        if (!exec(M_.wave->body, env, nullptr)) return std::nullopt;
        if (!result_) {
            err_ = "no wave.return / store.scalar result reached";
            return std::nullopt;
        }
        return result_;
    }
    const std::string& error() const { return err_; }
    std::vector<int64_t> periods;  // loop steps (x unroll) seen while interpreting

private:
    struct DVal {
        bool fp = false;
        int64_t d = 0;
        std::optional<int64_t> i;
    };
    using Env = std::map<std::string, DVal, std::less<>>;
    const UnitModel& M_;
    bool row_mode_;
    int64_t n_ = 0;
    std::optional<int64_t> result_;
    std::string err_;
    std::map<std::string, std::string, std::less<>> def_types_;  // SSA name -> declared type

    bool err(std::string m) {
        if (err_.empty()) err_ = std::move(m);
        return false;
    }

    IntEnv int_env(const Env& env) const {
        IntEnv ie;
        ie["W"] = 8;
        ie[M_.trip_name()] = n_;
        ie["row_len"] = n_;
        for (const auto& [k, v] : env) {
            if (v.i) ie[k] = *v.i;
        }
        return ie;
    }
    std::optional<int64_t> int_of(std::string_view tok, const Env& env) const {
        auto e = parse_ex(tok);
        if (!e) return std::nullopt;
        return eval_int(*e, int_env(env));
    }
    std::optional<DVal> val(std::string_view tok, const Env& env) const {
        tok = trim(tok);
        if (auto it = env.find(tok); it != env.end()) return it->second;
        const int pi = M_.param_index(tok);
        if (pi >= 0) {
            const Param& p = M_.params[size_t(pi)];
            if (p.fp()) return DVal{true, 0, std::nullopt};
            if (pi == M_.trip) return DVal{false, 0, n_};
            return DVal{false, 0, std::nullopt};
        }
        if (auto v = int_of(tok, env)) return DVal{false, 0, v};
        if (tok == "+0.0" || tok == "0.0") return DVal{true, 0, std::nullopt};
        return std::nullopt;
    }
    std::optional<int64_t> dep(std::string_view tok, const Env& env) const {
        auto v = val(tok, env);
        if (!v) return std::nullopt;
        return v->d;
    }
    // "%acc[0..3]" -> {"%acc[0]", ..., "%acc[3]"}; plain names -> {name}
    static std::vector<std::string> expand(std::string_view lhs) {
        const size_t lb = lhs.find('['), dd = lhs.find("..");
        if (lb == std::string_view::npos || dd == std::string_view::npos || lhs.back() != ']') return {std::string(lhs)};
        auto a = tcb_detail::parse_uint(lhs.substr(lb + 1, dd - lb - 1));
        auto b = tcb_detail::parse_uint(lhs.substr(dd + 2, lhs.size() - dd - 3));
        if (!a || !b || *b < *a || *b - *a > 64) return {std::string(lhs)};
        std::vector<std::string> out;
        for (uint64_t k = *a; k <= *b; ++k) out.push_back(std::format("{}[{}]", lhs.substr(0, lb), k));
        return out;
    }

    bool def(const Def& d, Env& env) {
        const auto& a = d.args;
        auto need = [&](size_t k) { return a.size() >= k ? true : err(std::format("'{}': expected {} arguments", d.op, k)); };
        const std::vector<std::string> lhs = expand(d.lhs);
        auto set_all = [&](DVal v) {
            for (const auto& l : lhs) env[l] = v;
            return true;
        };
        if (d.op.empty()) {  // "%cnt = 0", "%cnt = %cnt + popcnt(..)" -> integer bookkeeping only
            if (auto v = int_of(d.rhs, env)) return set_all(DVal{false, 0, v});
            return set_all(DVal{false, 0, std::nullopt});
        }
        const std::string& op = d.op;
        // Phase 2.1: is the defined value binary32 / binary64 (scalar or SIMD)? Integer / bool / mask values carry no
        // rounding depth.
        const bool fp_def = d.type == "f32" || d.type == "f64" || d.type.starts_with("v<8,f32") || d.type.starts_with("v<4,f64");
        if (op == "const.f64" || op == "mask.lt_u64") return set_all(DVal{true, 0, std::nullopt});
        if (op == "struct.load_field" || op == "enum.payload") return set_all(DVal{fp_def, 0, std::nullopt});  // exact loads
        if (op == "enum.tag" || op == "const.bool" || op == "cmp.eq" || op == "cmp.ne" || op == "cmp.lt" || op == "cmp.le" ||
            op == "cmp.gt" || op == "cmp.ge" || op.starts_with("bit.") || op == "ineg" || op == "cast.zext" || op == "cast.sext" ||
            op == "cast.trunc" || op == "cast.f32_to_i32_trunc" || op == "cast.f64_to_i64_trunc" || op == "bitcast.f32_u32" ||
            op == "bitcast.f64_u64" || (op.starts_with("const.") && !fp_def)) {
            std::optional<int64_t> iv;
            if (op.starts_with("const.") && !a.empty()) iv = int_of(a[0], env);
            return set_all(DVal{false, 0, iv});
        }
        if (op == "imul") {  // exact modular integer algebra
            if (!need(2)) return false;
            auto x = int_of(a[0], env), y = int_of(a[1], env);
            std::optional<int64_t> r;
            if (x && y) r = mul_ck(*x, *y);
            return set_all(DVal{false, 0, r});
        }
        if (op == "bitcast.u32_f32" || op == "bitcast.u64_f64" || op == "cast.f32_to_f64" || op == "cast.i32_to_f64") {
            // exact: a reinterpretation, binary32 -> binary64 widening, or a 32-bit integer (fits the 53-bit significand)
            auto x = a.empty() ? std::nullopt : val(a[0], env);
            return set_all(DVal{true, x && x->fp ? x->d : 0, std::nullopt});
        }
        if (op == "cast.f64_to_f32" || op == "cast.i32_to_f32" || op == "cast.i64_to_f64") {  // one rounding to the target format
            auto x = a.empty() ? std::nullopt : val(a[0], env);
            return set_all(DVal{true, (x && x->fp ? x->d : 0) + 1, std::nullopt});
        }
        if (op == "fdiv") {  // a / b: one rounding, errors of both operands propagate (relative)
            if (!need(2)) return false;
            auto x = dep(a[0], env), y = dep(a[1], env);
            if (!x || !y) return err(std::format("'{}': unknown operand", d.rhs));
            return set_all(DVal{true, *x + *y + 1, std::nullopt});
        }
        if (op == "fsqrt") {  // one rounding; sqrt halves the relative error of its operand (charged in full here)
            if (!need(1)) return false;
            auto x = dep(a[0], env);
            if (!x) return err(std::format("'{}': unknown operand", d.rhs));
            return set_all(DVal{true, *x + 1, std::nullopt});
        }
        if (op == "fabs" || op == "fneg") {  // exact sign operations
            if (!need(1)) return false;
            auto x = dep(a[0], env);
            if (!x) return err(std::format("'{}': unknown operand", d.rhs));
            return set_all(DVal{true, *x, std::nullopt});
        }
        if (op == "select.scalar") {  // exact choice between two already-rounded values
            if (!need(3)) return false;
            if (!fp_def) return set_all(DVal{false, 0, std::nullopt});
            auto x = dep(a[1], env), y = dep(a[2], env);
            if (!x || !y) return err(std::format("'{}': unknown operand", d.rhs));
            return set_all(DVal{true, std::max(*x, *y), std::nullopt});
        }
        if (op == "const.f32" || op == "iota" || op == "mask.lt_u32" || op == "mask.all_true" || op == "lane_lt" ||
            op == "load.vec" || op == "load.masked" || op == "gather" || op == "load" || op == "masked_load" ||
            op == "broadcast" || op == "ctrl.select" || op == "and") {
            return set_all(DVal{true, 0, std::nullopt});
        }
        if (op == "splat") {
            if (!a.empty() && (a[0] == "+0.0" || a[0] == "0.0")) return set_all(DVal{true, 0, std::nullopt});
            auto x = a.empty() ? std::nullopt : dep(a[0], env);
            return set_all(DVal{true, x.value_or(0), std::nullopt});
        }
        if (op == "const.u64") {
            return set_all(DVal{false, 0, a.empty() ? std::nullopt : int_of(a[0], env)});
        }
        if (op == "idx.align_down" || op == "idx.rem") {
            if (!need(2)) return false;
            auto x = int_of(a[0], env), k = int_of(a[1], env);
            std::optional<int64_t> r;
            if (x && k && *k > 0) r = op == "idx.rem" ? *x % *k : *x - *x % *k;
            return set_all(DVal{false, 0, r});
        }
        if (op == "iadd" || op == "isub") {
            if (!need(2)) return false;
            auto x = int_of(a[0], env), y = int_of(a[1], env);
            std::optional<int64_t> r;
            if (x && y) r = op == "iadd" ? *x + *y : *x - *y;
            return set_all(DVal{false, 0, r});
        }
        if (op == "load.scalar") {
            // CSR row model (row mode): row_ptr[r] = 0, row_ptr[r+1] = L for the representative row r = 0.
            std::optional<int64_t> r;
            if (row_mode_ && a.size() >= 2) {
                auto idx = int_of(a[1], env);
                if (idx) r = *idx == 0 ? 0 : n_;
            }
            return set_all(DVal{false, 0, r});
        }
        if (op == "fadd" || op == "fsub") {
            if (!need(2)) return false;
            auto x = dep(a[0], env), y = dep(a[1], env);
            if (!x || !y) return err(std::format("'{}': unknown operand", d.rhs));
            return set_all(DVal{true, std::max(*x, *y) + 1, std::nullopt});
        }
        if (op == "fmul") {
            if (!need(2)) return false;
            auto x = dep(a[0], env), y = dep(a[1], env);
            if (!x || !y) return err(std::format("'{}': unknown operand", d.rhs));
            return set_all(DVal{true, *x + *y + 1, std::nullopt});
        }
        if (op == "ffma") {  // ffma(a, b, c) = a*b + c, one rounding
            if (!need(3)) return false;
            auto x = dep(a[0], env), y = dep(a[1], env), z = dep(a[2], env);
            if (!x || !y || !z) return err(std::format("'{}': unknown operand", d.rhs));
            return set_all(DVal{true, std::max(*x + *y, *z) + 1, std::nullopt});
        }
        if (op == "fma") {  // template: fma(acc, x, y) = acc + x*y
            if (!need(3)) return false;
            auto x = dep(a[0], env), y = dep(a[1], env), z = dep(a[2], env);
            return set_all(DVal{true, std::max(x.value_or(0), y.value_or(0) + z.value_or(0)) + 1, std::nullopt});
        }
        if (op == "fma_tile4") {  // elementwise over the expanded lhs
            if (!need(1)) return false;
            const auto src = expand(a[0]);
            if (src.size() != lhs.size()) return err("fma_tile4: accumulator arity mismatch");
            for (size_t k = 0; k < lhs.size(); ++k) {
                auto x = dep(src[k], env);
                if (!x) return err("fma_tile4: unknown accumulator");
                env[lhs[k]] = DVal{true, *x + 1, std::nullopt};
            }
            return true;
        }
        if (op == "fmin" || op == "fmax") {  // exact (no rounding)
            if (!need(2)) return false;
            auto x = dep(a[0], env), y = dep(a[1], env);
            if (!x || !y) return err(std::format("'{}': unknown operand", d.rhs));
            return set_all(DVal{true, std::max(*x, *y), std::nullopt});
        }
        if (op == "select") {
            if (!need(3)) return false;
            auto x = dep(a[1], env), y = dep(a[2], env);
            if (!x || !y) return err(std::format("'{}': unknown operand", d.rhs));
            return set_all(DVal{true, std::max(*x, *y), std::nullopt});
        }
        if (op == "reduce.add") {  // horizontal pairwise tree over W = 8 (f32) / 4 (f64) lanes: log2(W) roundings
            if (!need(1)) return false;
            auto x = dep(a[0], env);
            if (!x) return err("reduce.add: unknown operand");
            bool four = d.type == "f64";
            if (const auto src = def_types_.find(trim(a[0])); src != def_types_.end()) {
                four = src->second.starts_with("v<4,f64");
            }
            return set_all(DVal{true, *x + (four ? 2 : 3), std::nullopt});
        }
        if (op == "tree_reduce") {  // over accumulators and then over W = 8 lanes
            if (!need(1)) return false;
            const auto src = expand(a[0]);
            int64_t m = 0;
            for (const auto& s : src) m = std::max(m, dep(s, env).value_or(0));
            return set_all(DVal{true, m + ceil_log2(int64_t(src.size())) + 3, std::nullopt});
        }
        return err(std::format("Tier 1 has no rounding rule for @wave op '{}'", op));
    }

    bool loop(const Stmt& s, const LoopHdr& L, Env& env) {
        const int64_t step = int_of(L.step, env).value_or(0);
        if (step <= 0) return err(std::format("loop step '{}' is not a positive constant", L.step));
        periods.push_back(step);
        periods.push_back(step * int64_t(L.unroll));
        if (L.while_form) return err("while-form wave.loop has no closed-form trip count for the depth calculus");
        auto lbv = int_of(L.lb, env);
        auto ubv = int_of(L.ub, env);
        if (L.lb == L.iv) lbv = env.count(L.iv) && env[L.iv].i ? env[L.iv].i : lbv;
        // CSR row mode: the outer `wave.for %r = 0 to NRows step 1` is interpreted for one representative row.
        const bool row_loop = row_mode_ && L.generic && trim(L.ub) == M_.trip_name() && step == 1;
        if (row_loop) {
            Env body = env;
            body[L.iv] = DVal{false, 0, int64_t(0)};
            for (const auto& [it, init] : L.iters) {
                auto v = val(init, env);
                if (!v) return err(std::format("iter init '{}' unknown", init));
                body[it] = *v;
            }
            std::vector<DVal> ys;
            if (!exec(s.body, body, &ys)) return false;
            for (size_t k = 0; k < L.results.size() && k < ys.size(); ++k) env[L.results[k]] = ys[k];
            return true;
        }
        if (!lbv || !ubv) return err(std::format("loop bounds '{}' .. '{}' are not computable", L.lb, L.ub));
        const int64_t T = *ubv > *lbv ? (*ubv - *lbv + step - 1) / step : 0;
        const int64_t U = int64_t(L.unroll);
        if (L.generic) {
            // Generic SSA loop: iter chains evaluated at two probe depths -> affine slope.
            auto probe = [&](int64_t x, std::vector<DVal>& ys) {
                Env body = env;
                body[L.iv] = DVal{false, 0, std::nullopt};
                for (const auto& [it, init] : L.iters) {
                    auto v = val(init, env);
                    if (!v) return err(std::format("iter init '{}' unknown", init));
                    body[it] = DVal{v->fp, v->fp ? x : 0, std::nullopt};
                }
                return exec(s.body, body, &ys);
            };
            std::vector<DVal> y0, y1;
            if (!probe(0, y0) || !probe(1000, y1)) return false;
            for (size_t k = 0; k < L.iters.size(); ++k) {
                auto init = val(L.iters[k].second, env);
                if (!init) return err("iter init unknown");
                DVal out = *init;
                if (init->fp) {
                    if (k >= y0.size() || k >= y1.size()) return err("wave.yield arity mismatch");
                    const int64_t delta = y0[k].d;
                    int64_t fin = 0;
                    if (y1[k].d == 1000 + delta) {  // accumulator chain: +delta per trip
                        fin = U > 1 ? init->d + (T / U) * delta + ceil_log2(U) + (T % U) * delta : init->d + T * delta;
                    } else if (y1[k].d == y0[k].d) {  // independent of the carried value
                        fin = std::max(init->d, delta);
                    } else {
                        return err("non-affine accumulator chain");
                    }
                    out.d = fin;
                } else {
                    out.i.reset();
                }
                if (k < L.results.size()) env[L.results[k]] = out;
            }
            if (L.iters.empty()) {  // body evaluated once for completeness (stores have no depth)
                std::vector<DVal> ys;
                Env body = env;
                body[L.iv] = DVal{false, 0, std::nullopt};
                if (!exec(s.body, body, &ys)) return false;
            }
            return true;
        }
        // Template wave.loop: %acc updates are += delta per trip.
        Env before = env;
        Env body = env;
        body[L.iv] = DVal{false, 0, std::nullopt};
        if (!exec(s.body, body, nullptr)) return false;
        for (auto& [k, v] : body) {
            auto it = before.find(k);
            if (it == before.end() || !v.fp) continue;
            const int64_t delta = v.d - it->second.d;
            env[k] = DVal{true, it->second.d + T * delta, std::nullopt};
        }
        return true;
    }

    bool exec(const std::vector<Stmt>& body, Env& env, std::vector<DVal>* yields) {
        for (const Stmt& s : body) {
            const std::string& h = s.head;
            if (h.starts_with("proof.") || h.starts_with("hint.") || h.starts_with("regime") || h.starts_with("flush.") ||
                h.starts_with("carry(") || h.starts_with("drain(")) {
                continue;
            }
            if (auto L = parse_loop(h)) {
                if (!loop(s, *L, env)) return false;
                continue;
            }
            if (h.starts_with("wave.if(")) {
                if (!exec(s.body, env, yields)) return false;
                continue;
            }
            if (h.starts_with("wave.yield(")) {
                if (yields) {
                    auto c = parse_call(h);
                    if (!c) return err("bad wave.yield");
                    for (const auto& a : c->args) {
                        auto v = val(a, env);
                        yields->push_back(v.value_or(DVal{}));
                    }
                }
                continue;
            }
            if (h.starts_with("wave.return(") || h.starts_with("return ")) {
                std::string arg;
                if (h.starts_with("return ")) {
                    arg = h.substr(7);
                } else {
                    auto c = parse_call(h);
                    if (c && c->args.size() == 1) arg = c->args[0];
                }
                if (auto d = parse_def("%__ret = " + arg)) {
                    Env tmp = env;
                    if (!d->op.empty()) {
                        if (!def(*d, tmp)) return false;
                        if (tmp["%__ret"].fp) result_ = std::max(result_.value_or(0), tmp["%__ret"].d);
                        else result_ = std::max(result_.value_or(0), int64_t(0));
                    } else if (auto v = val(arg, env)) {
                        result_ = std::max(result_.value_or(0), v->fp ? v->d : 0);
                    } else {
                        result_ = std::max(result_.value_or(0), int64_t(0));  // integer result (e.g. %cnt + popcnt)
                    }
                }
                continue;
            }
            if (h == "wave.return_void") {
                result_ = std::max(result_.value_or(0), int64_t(0));
                continue;
            }
            if (h.starts_with("store.scalar(")) {
                auto c = parse_call(h, true);
                if (c && c->args.size() == 3) {
                    auto v = dep(c->args[2], env);
                    result_ = std::max(result_.value_or(0), v.value_or(0));
                }
                continue;
            }
            if (h.starts_with("store") || h.starts_with("masked_store(") || h.starts_with("struct.store_field(") ||
                h.starts_with("enum.store(")) {
                continue;
            }
            if (auto d = parse_def(h)) {
                if (!def(*d, env)) return false;
                continue;
            }
            return err(std::format("Tier 1 cannot interpret @wave statement '{}'", h));
        }
        return true;
    }
};

struct GammaBudget {
    std::string fn;   // "gamma_f32" | "gamma_f64"
    std::string arg;  // the depth expression inside the parentheses
};
// First gamma_f32(...) / gamma_f64(...) budget of the ensures clauses (Phase 2.1: binary64 units).
inline std::optional<GammaBudget> find_gamma_any(const std::vector<std::string>& ensures) {
    for (const std::string& e : ensures) {
        const size_t g32 = e.find("gamma_f32("), g64 = e.find("gamma_f64(");
        const size_t g = std::min(g32, g64);
        if (g == std::string::npos) continue;
        int depth = 0;
        for (size_t i = g + 9; i < e.size(); ++i) {
            if (e[i] == '(') ++depth;
            if (e[i] == ')' && --depth == 0) return GammaBudget{e.substr(g, 9), e.substr(g + 10, i - g - 10)};
        }
    }
    return std::nullopt;
}

inline std::optional<std::string> find_gamma(const std::vector<std::string>& ensures) {
    for (const std::string& e : ensures) {
        const size_t g = e.find("gamma_f32(");
        if (g == std::string::npos) continue;
        int depth = 0;
        for (size_t i = g + 9; i < e.size(); ++i) {
            if (e[i] == '(') ++depth;
            if (e[i] == ')' && --depth == 0) return e.substr(g + 10, i - g - 10);
        }
    }
    return std::nullopt;
}

// Renders the expression tree of an SSA value in @axiom vocabulary (strict tree isomorphism).
inline std::string render_value(const std::map<std::string, Def, std::less<>>& defs, const UnitModel& M, std::string_view v,
                                int depth = 0) {
    v = trim(v);
    if (depth > 32) return "?";
    if (M.param_index(v) >= 0) return std::string(v);
    auto it = defs.find(v);
    if (it == defs.end()) return std::string(v);
    const Def& d = it->second;
    if (d.op == "splat" && d.args.size() == 1) return render_value(defs, M, d.args[0], depth + 1);
    if ((d.op == "load.vec" || d.op == "load.masked") && d.args.size() >= 2) return d.args[0] + "[i]";
    if (d.op == "ffma" && d.args.size() == 3) {
        return "fma(" + render_value(defs, M, d.args[0], depth + 1) + ", " + render_value(defs, M, d.args[1], depth + 1) + ", " +
               render_value(defs, M, d.args[2], depth + 1) + ")";
    }
    static const std::map<std::string, std::string, std::less<>> kBin = {
        {"fadd", "+"}, {"fsub", "-"}, {"fmul", "*"}};
    if (auto b = kBin.find(d.op); b != kBin.end() && d.args.size() == 2) {
        return "(" + render_value(defs, M, d.args[0], depth + 1) + " " + b->second + " " + render_value(defs, M, d.args[1], depth + 1) + ")";
    }
    if ((d.op == "fmin" || d.op == "fmax") && d.args.size() == 2) {
        return d.op + "(" + render_value(defs, M, d.args[0], depth + 1) + ", " + render_value(defs, M, d.args[1], depth + 1) + ")";
    }
    return d.op + "(..)";
}

inline void tier1_compaction(TierReport& R) {
    // Machine model of one 8-lane block: out[cnt + k] = s[lut[m][k]] for k < popcnt(m).
    const auto& lut = abi::kRodata.compress_lut;
    auto block = [&](uint32_t m, uint32_t lane_base, std::vector<uint32_t>& out) {
        const int pc = std::popcount(m & 0xFFu);
        for (int k = 0; k < pc; ++k) out.push_back(lane_base + (lut[m & 0xFFu][k] & 7u));
    };
    uint64_t checked = 0, bad = 0;
    std::vector<uint32_t> streamed, whole;
    for (uint32_t m0 = 0; m0 < 256; ++m0) {
        for (uint32_t m1 = 0; m1 < 256; ++m1) {
            streamed.clear();
            whole.clear();
            block(m0, 0, streamed);  // compact(s0) ++ compact(s1)
            block(m1, 8, streamed);
            const uint32_t m = m0 | (m1 << 8);  // compact(s0 ++ s1): ascending set lanes of the 16-lane mask
            for (uint32_t l = 0; l < 16; ++l) {
                if ((m >> l) & 1u) whole.push_back(l);
            }
            ++checked;
            if (streamed != whole) ++bad;
        }
    }
    // masked tail: lanes >= rem are excluded before compaction (m & lane_lt(iota, rem)).
    uint64_t tail_checked = 0, tail_bad = 0;
    for (uint32_t rem = 0; rem < 8; ++rem) {
        for (uint32_t c = 0; c < 256; ++c) {
            const uint32_t r = (1u << rem) - 1u;
            streamed.clear();
            whole.clear();
            block(c & r, 0, streamed);
            for (uint32_t l = 0; l < rem; ++l) {
                if ((c >> l) & 1u) whole.push_back(l);
            }
            ++tail_checked;
            if (streamed != whole) ++tail_bad;
        }
    }
    if (bad || tail_bad) {
        fail(R, "tier1.compaction_monoid", "rodata.compress_lut",
             std::format("{} block pairs / {} tails break compact(s0) ++ compact(s1) == compact(s0 ++ s1)", bad, tail_bad));
        return;
    }
    R.proofs.push_back(std::format("stream compaction is a monoid homomorphism: compact(s0) ++ compact(s1) == compact(s0 ++ s1) for all "
                                   "{} 8+8-lane block-mask pairs (by induction the streamed loop == whole-stream compaction), "
                                   "masked tail exact for {} (rem, mask) pairs",
                                   checked, tail_checked));
    R.obligations += 2;
}

// Largest trip count admitted by the req proof.size(T <= B) / (T < B) preconditions on the trip
// variable T (u64_max / u32_max / numerals, '/' and '-' by numerals); nullopt if a bound on T is
// not of that shape (then no probe beyond the exhaustive range is in contract).
inline std::optional<uint64_t> trip_cap(const UnitModel& M) {
    std::function<std::optional<uint64_t>(const Ex&)> val = [&](const Ex& e) -> std::optional<uint64_t> {
        if (e.k == Ex::K::Num) return uint64_t(e.num);
        if (e.k == Ex::K::Sym && e.name == "u64_max") return ~uint64_t(0);
        if (e.k == Ex::K::Sym && e.name == "u32_max") return uint64_t(0xFFFFFFFFull);
        if (e.k == Ex::K::Bin && e.kids[1].k == Ex::K::Num) {
            auto a = val(e.kids[0]);
            const uint64_t b = uint64_t(e.kids[1].num);
            if (!a) return std::nullopt;
            if (e.name == "/" && b > 0) return *a / b;
            if (e.name == "-") return *a >= b ? *a - b : 0;
        }
        return std::nullopt;
    };
    uint64_t cap = ~uint64_t(0);
    for (const std::string& req : M.size_reqs) {
        auto e = parse_ex(req);
        if (!e || e->k != Ex::K::Bin || e->kids[0].k != Ex::K::Sym || e->kids[0].name != M.trip_name()) continue;
        if (e->name != "<=" && e->name != "<") return std::nullopt;
        auto b = val(e->kids[1]);
        if (!b) return std::nullopt;
        cap = std::min(cap, e->name == "<" ? (*b ? *b - 1 : 0) : *b);
    }
    return cap;
}

// True iff `rhs` mentions the SSA name `v` as a whole token.
inline bool mentions(std::string_view rhs, std::string_view v) {
    for (size_t p = rhs.find(v); p != std::string_view::npos; p = rhs.find(v, p + 1)) {
        const bool lb = p == 0 || !is_ident_char(rhs[p - 1]);
        const bool rb = p + v.size() >= rhs.size() || !is_ident_char(rhs[p + v.size()]);
        if (lb && rb) return true;
    }
    return false;
}

// Under a sum_real(...) contract the returned / stored value must be an accumulation. Every
// use of an accumulated value -- an fp loop-carried iter, a loop result, or anything summed
// from one -- must be an addition with the accumulator as a summand: fadd (either operand),
// ffma (addend only) or reduce.add; and each fp iter must be yielded as itself plus summands.
// fsub / fmul / fmin / select / an ffma factor applied to an accumulator negates, scales or
// replaces the sum. The Higham depth calculus charges fsub exactly like fadd, so the algebraic
// shape is a separate obligation (tier1.sum_accumulator).
inline void tier1_sum_shape(const UnitModel& M, const std::map<std::string, Def, std::less<>>& defs, TierReport& R) {
    std::map<std::string, std::set<std::string>, std::less<>> acc;  // accumulated value -> fp iters it carries
    size_t sum_ops = 0, chains = 0, sinks = 0;
    bool bad = false;
    auto is_fp_init = [&](std::string_view v) {
        v = trim(v);
        if (v == "+0.0" || v == "0.0" || v == "-0.0") return true;
        if (const int pi = M.param_index(v); pi >= 0) return M.params[size_t(pi)].fp();
        auto it = defs.find(v);
        return it != defs.end() && (it->second.type.find("f32") != std::string::npos || it->second.type.find("f64") != std::string::npos);
    };
    // sqrt_real(sum_real(...)) contracts (norm_l2): the result may be fsqrt of the accumulation, exactly once.
    bool sqrt_contract = false;
    for (const auto& e : M.ensures) sqrt_contract |= e.find("sqrt_real(sum_real(") != std::string::npos;
    std::set<std::string> sqrt_of_acc;  // fsqrt(accumulation) values: legal result sinks under sqrt_contract
    size_t sqrt_sinks = 0;
    auto refuse = [&](const std::string& where, std::string msg) {
        bad = true;
        fail(R, "tier1.sum_accumulator", where, std::move(msg));
    };
    auto accumulated = [&](std::string_view a) { return acc.find(trim(a)) != acc.end(); };
    auto any_mention = [&](std::string_view text) -> std::string {
        for (const auto& [v, roots] : acc) {
            (void)roots;
            if (mentions(text, v)) return v;
        }
        return {};
    };
    std::function<void(const std::vector<Stmt>&)> block = [&](const std::vector<Stmt>& body) {
        for (const Stmt& s : body) {
            const std::string& h = s.head;
            if (h.starts_with("proof.") || h.starts_with("hint.")) continue;
            if (auto L = parse_loop(h)) {
                std::vector<char> fp(L->iters.size(), 0);
                for (size_t k = 0; k < L->iters.size(); ++k) {
                    if (!is_fp_init(L->iters[k].second)) continue;
                    fp[k] = 1;
                    acc[L->iters[k].first] = {L->iters[k].first};
                }
                block(s.body);
                const Stmt* y = nullptr;
                for (const Stmt& b : s.body) {
                    if (b.head.starts_with("wave.yield(")) y = &b;
                }
                const auto yc = y ? parse_call(y->head) : std::nullopt;
                for (size_t k = 0; k < L->iters.size(); ++k) {
                    if (!fp[k]) continue;
                    const std::string& it = L->iters[k].first;
                    const std::string got = yc && k < yc->args.size() ? std::string(trim(yc->args[k])) : std::string("?");
                    auto g = acc.find(got);
                    if (g == acc.end() || !g->second.contains(it)) {
                        refuse(h, std::format("fp loop-carried value '{}' is yielded as '{}', not as '{}' plus summands: the loop does not "
                                              "accumulate a sum",
                                              it, got, it));
                    }
                    ++chains;
                    if (k < L->results.size()) acc[L->results[k]] = {};
                }
                continue;
            }
            if (h.starts_with("wave.if(")) {
                block(s.body);
                continue;
            }
            if (h.starts_with("wave.yield(") || h == "wave.return_void") continue;
            if (h.starts_with("wave.return(") || h.starts_with("store.scalar(")) {
                const auto c = parse_call(h, true);
                std::string v;
                if (c && h.starts_with("wave.return(") && c->args.size() == 1) v = c->args[0];
                if (c && h.starts_with("store.scalar(") && c->args.size() == 3) v = c->args[2];
                ++sinks;
                if (sqrt_of_acc.contains(std::string(trim(v)))) {
                    ++sqrt_sinks;
                } else if (!accumulated(v)) {
                    refuse(h, std::format("the result '{}' of a sum_real(...) contract is not an accumulation of the loop's partial sums", v));
                }
                continue;
            }
            const auto d = parse_def(h);
            if (!d || d->op.empty()) {
                if (const std::string v = any_mention(d ? d->rhs : h); !v.empty()) {
                    refuse(h, std::format("accumulated value '{}' is used outside fadd / ffma (addend) / reduce.add", v));
                }
                continue;
            }
            const auto& a = d->args;
            std::set<std::string> roots;
            bool sum = false;
            auto take = [&](size_t i) {
                if (i >= a.size() || !accumulated(a[i])) return;
                sum = true;
                const auto& r = acc.find(trim(a[i]))->second;
                roots.insert(r.begin(), r.end());
            };
            if (d->op == "fadd" && a.size() == 2) {
                take(0);
                take(1);
            } else if (d->op == "ffma" && a.size() == 3) {
                for (size_t i = 0; i < 2; ++i) {
                    if (accumulated(a[i])) {
                        refuse(h, std::format("accumulated value '{}' is an ffma factor (scaled), not its addend", a[i]));
                    }
                }
                take(2);
            } else if (d->op == "reduce.add" && a.size() == 1) {
                take(0);
            } else if (d->op == "fsqrt" && a.size() == 1 && sqrt_contract && accumulated(a[0])) {
                sqrt_of_acc.insert(d->lhs);  // sqrt_real(sum_real(..)): a sink only (never accumulated further)
                continue;
            } else {
                for (const auto& x : a) {
                    if (accumulated(x)) {
                        refuse(h, std::format("'{}' applies {} to the accumulated value '{}': only fadd, ffma (addend) and reduce.add "
                                              "preserve a sum_real(...) accumulation",
                                              d->lhs, d->op, x));
                    }
                }
            }
            if (sum) {
                acc[d->lhs] = std::move(roots);
                ++sum_ops;
            }
        }
    };
    block(M.wave->body);
    // a value derived from fsqrt(accumulation) other than the sink itself would escape the contract shape
    for (const std::string& v : sqrt_of_acc) {
        walk(M.wave->body, [&](const Stmt& s, size_t) {
            if (s.head.starts_with("wave.return(") || s.head.starts_with("store.scalar(")) return;
            if (auto d = parse_def(s.head); d && d->lhs != v && mentions(d->rhs, v)) {
                refuse(s.head, std::format("fsqrt(accumulation) '{}' is used outside the result sink", v));
            }
        });
    }
    if (!bad && sqrt_contract && sqrt_sinks != sinks) {
        refuse("@wave", std::format("sqrt_real(sum_real(..)) contract: {} of {} result sink(s) are fsqrt(accumulation)", sqrt_sinks, sinks));
    }
    if (!bad && chains && sinks) {
        R.proofs.push_back(std::format("sum_real(...) accumulation shape: {} fp loop chain(s) yield themselves plus summands, {} accumulating "
                                       "op(s) are fadd / ffma(addend) / reduce.add, {} result sink(s) are {} (no fsub, "
                                       "scaling or replacement of a partial sum)",
                                       chains, sum_ops, sinks, sqrt_contract ? "fsqrt(accumulation) == sqrt_real(sum_real(..))" : "accumulations"));
        ++R.obligations;
    } else if (!bad) {
        fail(R, "tier1.sum_accumulator", "@wave", "a sum_real(...) contract needs an fp loop accumulation reaching the result");
    }
}

// ---- Phase 2.1: sum_real contract shape + summand isomorphism (dot / norm units) ---------------------------------
// `abs(real(result) - sum_real(i in 0..N: S)) <= gamma(D) * sum_real(i in 0..N: abs(S))` or
// `abs(real(result) - sqrt_real(sum_real(i in 0..N: S))) <= gamma(D) * sqrt_real(sum_real(i in 0..N: S))`:
// the error side must restate the SAME summand S (abs(S) / the same norm), and for a product summand
// S = real(P[i]) * real(Q[i]) every @wave summand (ffma factors on an accumulation, or fadd addends) must be
// exactly a P x Q product of region loads.
inline void tier1_summand_iso(const UnitModel& M, const std::map<std::string, Def, std::less<>>& defs, TierReport& R) {
    auto closing = [](std::string_view e, size_t open) -> size_t {  // index of the ')' matching e[open] == '('
        int depth = 0;
        for (size_t i = open; i < e.size(); ++i) {
            if (e[i] == '(') ++depth;
            if (e[i] == ')' && --depth == 0) return i;
        }
        return std::string_view::npos;
    };
    for (const std::string& e : M.ensures) {
        if (!e.starts_with("abs(real(result) - ") || e.find("gamma_f") == std::string::npos) continue;
        auto bad = [&](std::string msg) { fail(R, "tier1.contract_shape", "@axiom ensures", std::move(msg)); };
        const size_t abs_end = closing(e, 3);
        if (abs_end == std::string::npos || !std::string_view(e).substr(abs_end).starts_with(") <= gamma_f")) {
            bad(std::format("'{}' is not 'abs(real(result) - X) <= gamma_fNN(D) * Y'", e));
            continue;
        }
        const std::string X = e.substr(19, abs_end - 19);
        const size_t gopen = abs_end + 14;  // '(' of gamma_fNN(
        const size_t gend = gopen < e.size() && e[gopen] == '(' ? closing(e, gopen) : std::string::npos;
        if (gend == std::string::npos || !std::string_view(e).substr(gend).starts_with(") * ")) {
            bad(std::format("'{}': the error bound must be gamma_fNN(D) * Y", e));
            continue;
        }
        const std::string Y = e.substr(gend + 4);
        const bool sqrt_form = X.starts_with("sqrt_real(");
        const std::string sum = sqrt_form ? (X.ends_with(")") ? X.substr(10, X.size() - 11) : std::string{}) : X;
        const std::string pre = "sum_real(i in 0.." + M.trip_name() + ": ";
        if (!sum.starts_with(pre) || !sum.ends_with(")") || closing(sum, 8) != sum.size() - 1) {
            bad(std::format("'{}' is not sum_real(i in 0..{}: S)", sum, M.trip_name()));
            continue;
        }
        const std::string S = sum.substr(pre.size(), sum.size() - pre.size() - 1);
        const std::string want_y = sqrt_form ? X : pre + "abs(" + S + "))";
        if (Y != want_y) {
            bad(std::format("error side '{}' does not restate the summand of '{}' (expected '{}')", Y, X, want_y));
            continue;
        }
        // product summand real(P[i]) * real(Q[i])
        const size_t mul = S.find(") * real(");
        if (!S.starts_with("real(") || mul == std::string::npos || !S.ends_with("[i])")) continue;  // other summands: shape only
        const std::string P = S.substr(5, mul + 1 - 5), Q = S.substr(mul + 9, S.size() - mul - 10);
        auto region_of = [](const std::string& t) -> std::string {
            return t.size() > 3 && t.ends_with("[i]") ? t.substr(0, t.size() - 3) : std::string{};
        };
        const std::string rp = region_of(P), rq = region_of(Q);
        if (rp.empty() || rq.empty() || M.param_index(rp) < 0 || M.param_index(rq) < 0) continue;
        if (sqrt_form && rp != rq) {
            bad(std::format("sqrt_real(sum_real(..)) norm contract with a non-square summand '{}'", S));
            continue;
        }
        // accumulation chains: fp loop iters / results and values derived through fadd / ffma(addend) / reduce.add
        std::set<std::string> accd;
        auto load_region = [&](std::string_view v) -> std::string {
            auto it = defs.find(trim(v));
            if (it == defs.end()) return {};
            const Def& d = it->second;
            if ((d.op == "load.vec" || d.op == "load.masked" || d.op == "load.scalar") && !d.args.empty()) return std::string(trim(d.args[0]));
            return {};
        };
        auto product = [&](std::string_view x, std::string_view y) {
            std::string a = load_region(x), b = load_region(y);
            if (a.empty() || b.empty()) return std::string("?");
            if (b < a) std::swap(a, b);
            return a + "*" + b;
        };
        std::string want = rp < rq ? rp + "*" + rq : rq + "*" + rp;
        size_t summands = 0;
        bool ok = true;
        walk(M.wave->body, [&](const Stmt& st, size_t) {
            if (auto L = parse_loop(st.head)) {
                for (const auto& [it, init] : L->iters) {
                    (void)init;
                    accd.insert(it);
                }
                for (const auto& r : L->results) accd.insert(r);
                return;
            }
            const auto d = parse_def(st.head);
            if (!d) return;
            const auto& a = d->args;
            auto is_acc = [&](size_t i) { return i < a.size() && accd.contains(std::string(trim(a[i]))); };
            std::string got;
            if (d->op == "ffma" && a.size() == 3 && is_acc(2)) {
                got = product(a[0], a[1]);
            } else if (d->op == "fadd" && a.size() == 2 && (is_acc(0) || is_acc(1))) {
                if (!(is_acc(0) && is_acc(1))) {
                    const std::string& o = is_acc(0) ? a[1] : a[0];
                    auto od = defs.find(trim(o));
                    got = od != defs.end() && od->second.op == "fmul" && od->second.args.size() == 2
                              ? product(od->second.args[0], od->second.args[1])
                              : std::string("?");
                }
            } else if (d->op == "reduce.add" && a.size() == 1 && is_acc(0)) {
            } else {
                return;
            }
            accd.insert(d->lhs);
            if (got.empty()) return;  // a combine of two partial sums
            ++summands;
            if (got != want) {
                ok = false;
                fail(R, "tier1.strict_tree_mismatch", st.head,
                     std::format("@wave summand {} is not the contract summand {} = real({}[i]) * real({}[i])", got, S, rp, rq));
            }
        });
        if (ok && summands) {
            R.proofs.push_back(std::format("summand isomorphism: all {} @wave accumulation summand(s) are {} x {} region-load products == "
                                           "the contract summand {} (error side restates it{})",
                                           summands, rp, rq, S, sqrt_form ? " as the same norm" : " under abs"));
            ++R.obligations;
        } else if (ok) {
            fail(R, "tier1.strict_tree_mismatch", "@wave", std::format("no @wave accumulation realises the contract summand {}", S));
        }
    }
}

// ---- Phase 2.1: canonical term isomorphism for fold_seq(...) / struct-field forall(...) contracts ----------------
// A small expression parser over the @axiom vocabulary (ternary, and / or, comparisons, + - xor, * / mod, ^, unary
// + / - / not, calls, X[i], X.f, X'). Terms are compared in canonical form: the two operands of a commutative node
// (+ * xor and or == !=, and the two factors of fma) are ordered -- never re-associated, so an IEEE evaluation
// order is matched exactly. Enum variant names compared with tag(..) are replaced by their declared tag values.
namespace iso {

struct Term {
    std::string op;  // leaf: the atom text; node: operator / "call:<name>" / "idx" / "fld" / "?:"
    std::vector<Term> k;
};

inline Term leaf(std::string a) { return Term{std::move(a), {}}; }
inline Term node(std::string op, std::vector<Term> k) { return Term{std::move(op), std::move(k)}; }

class Parser {
public:
    explicit Parser(std::string_view s) : s_(s) { lex(); }
    std::optional<Term> parse() {
        auto t = ternary();
        if (!t || pos_ != toks_.size()) return std::nullopt;
        return t;
    }

private:
    std::string_view s_;
    std::vector<std::string> toks_;
    size_t pos_ = 0;
    bool bad_ = false;

    void lex() {
        size_t i = 0;
        while (i < s_.size()) {
            const char c = s_[i];
            if (c == ' ' || c == '\t') {
                ++i;
                continue;
            }
            if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
                size_t j = i;
                while (j < s_.size() && (std::isalnum(static_cast<unsigned char>(s_[j])) || s_[j] == '_')) ++j;
                if (j < s_.size() && s_[j] == '\'') ++j;
                toks_.emplace_back(s_.substr(i, j - i));
                i = j;
                continue;
            }
            if (std::isdigit(static_cast<unsigned char>(c))) {
                size_t j = i;
                while (j < s_.size() && std::isdigit(static_cast<unsigned char>(s_[j]))) ++j;
                if (j + 1 < s_.size() && s_[j] == '.' && std::isdigit(static_cast<unsigned char>(s_[j + 1]))) {
                    ++j;
                    while (j < s_.size() && std::isdigit(static_cast<unsigned char>(s_[j]))) ++j;
                }
                toks_.emplace_back(s_.substr(i, j - i));
                i = j;
                continue;
            }
            static constexpr std::string_view kTwo[] = {"==", "!=", "<=", ">=", "<<", ">>"};
            bool two = false;
            for (std::string_view t : kTwo) {
                if (s_.substr(i, 2) == t) {
                    toks_.emplace_back(t);
                    i += 2;
                    two = true;
                    break;
                }
            }
            if (two) continue;
            if (std::string_view("+-*/^?:()[],.<>;").find(c) == std::string_view::npos) {
                bad_ = true;
                toks_.emplace_back("\x01");
                ++i;
                continue;
            }
            toks_.emplace_back(1, c);
            ++i;
        }
    }
    const std::string* peek() const { return pos_ < toks_.size() ? &toks_[pos_] : nullptr; }
    bool eat(std::string_view t) {
        if (pos_ < toks_.size() && toks_[pos_] == t) {
            ++pos_;
            return true;
        }
        return false;
    }
    std::optional<Term> ternary() {
        auto c = lor();
        if (!c) return std::nullopt;
        if (!eat("?")) return c;
        auto a = ternary();
        if (!a || !eat(":")) return std::nullopt;
        auto b = ternary();
        if (!b) return std::nullopt;
        return node("?:", {std::move(*c), std::move(*a), std::move(*b)});
    }
    template <class Next>
    std::optional<Term> left(Next next, std::initializer_list<std::string_view> ops) {
        auto l = (this->*next)();
        while (l) {
            const std::string* p = peek();
            if (!p || std::ranges::find(ops, std::string_view(*p)) == ops.end()) break;
            const std::string op = *p;
            ++pos_;
            auto r = (this->*next)();
            if (!r) return std::nullopt;
            l = node(op, {std::move(*l), std::move(*r)});
        }
        return l;
    }
    std::optional<Term> lor() { return left(&Parser::land, {"or"}); }
    std::optional<Term> land() { return left(&Parser::cmp, {"and"}); }
    std::optional<Term> cmp() { return left(&Parser::shift, {"==", "!=", "<", "<=", ">", ">="}); }
    std::optional<Term> shift() { return left(&Parser::add, {"<<", ">>"}); }  // Phase 2.2: u64 shifts
    std::optional<Term> add() { return left(&Parser::mul, {"+", "-", "xor"}); }
    std::optional<Term> mul() { return left(&Parser::pow, {"*", "/", "mod"}); }
    std::optional<Term> pow() {
        auto b = unary();
        if (!b || !eat("^")) return b;
        auto e = pow();
        if (!e) return std::nullopt;
        return node("^", {std::move(*b), std::move(*e)});
    }
    std::optional<Term> unary() {
        if (eat("-")) {
            auto x = unary();
            if (!x) return std::nullopt;
            if (x->k.empty() && !x->op.empty() && std::isdigit(static_cast<unsigned char>(x->op[0]))) return leaf("-" + x->op);
            return node("neg", {std::move(*x)});
        }
        if (eat("+")) {
            auto x = unary();
            if (!x) return std::nullopt;
            if (x->k.empty() && !x->op.empty() && std::isdigit(static_cast<unsigned char>(x->op[0]))) return leaf("+" + x->op);
            return x;
        }
        if (eat("not")) {
            auto x = unary();
            if (!x) return std::nullopt;
            return node("not", {std::move(*x)});
        }
        return postfix();
    }
    std::optional<Term> postfix() {
        auto x = primary();
        while (x) {
            if (eat("[")) {
                auto i = ternary();
                if (!i || !eat("]")) return std::nullopt;
                x = node("idx", {std::move(*x), std::move(*i)});
            } else if (eat(".")) {
                const std::string* f = peek();
                if (!f || f->empty() || !(std::isalpha(static_cast<unsigned char>((*f)[0])) || (*f)[0] == '_')) return std::nullopt;
                x = node("fld", {std::move(*x), leaf(*f)});
                ++pos_;
            } else {
                break;
            }
        }
        return x;
    }
    std::optional<Term> primary() {
        if (bad_) return std::nullopt;
        const std::string* p = peek();
        if (!p) return std::nullopt;
        if (*p == "(") {
            ++pos_;
            auto x = ternary();
            if (!x || !eat(")")) return std::nullopt;
            return x;
        }
        const std::string t = *p;
        if (!(std::isalnum(static_cast<unsigned char>(t[0])) || t[0] == '_')) return std::nullopt;
        ++pos_;
        if (t == "switch" && eat("(")) {  // Phase 2.2: switch(TAG; k0: T0; k1: T1; ...; default: Td)
            auto tag = ternary();
            if (!tag) return std::nullopt;
            std::vector<Term> arms{std::move(*tag)};
            while (eat(";")) {
                const std::string* lab = peek();
                if (!lab) return std::nullopt;
                std::string label = *lab;
                ++pos_;
                if (label == "-") {
                    const std::string* num = peek();
                    if (!num) return std::nullopt;
                    label += *num;
                    ++pos_;
                }
                if (!eat(":")) return std::nullopt;
                auto arm = ternary();
                if (!arm) return std::nullopt;
                if (label == "default") arms.push_back(node("default", {std::move(*arm)}));
                else if (!label.empty() && (std::isdigit(static_cast<unsigned char>(label.back())))) arms.push_back(node("case", {leaf(label), std::move(*arm)}));
                else return std::nullopt;
            }
            if (!eat(")")) return std::nullopt;
            return node("switch", std::move(arms));
        }
        if (std::isalpha(static_cast<unsigned char>(t[0])) && eat("(")) {
            std::vector<Term> args;
            if (!eat(")")) {
                do {
                    auto a = ternary();
                    if (!a) return std::nullopt;
                    args.push_back(std::move(*a));
                } while (eat(","));
                if (!eat(")")) return std::nullopt;
            }
            return node("call:" + t, std::move(args));
        }
        return leaf(t);
    }
};

inline std::optional<Term> parse(std::string_view s) { return Parser(s).parse(); }

// Canonical text: commutative operands ordered, float zero literals normalised (0.0 == +0.0, -0.0 distinct),
// enum variant names replaced by tags (via `variant`), the bound variable renamed to `i`.
inline std::string canon(const Term& t, const std::function<std::optional<std::string>(std::string_view)>& atom) {
    if (t.k.empty()) {
        if (t.op == "0.0") return "+0.0";
        if (auto a = atom(t.op)) return *a;
        return t.op;
    }
    std::vector<std::string> ks;
    for (size_t i = 0; i < t.k.size(); ++i) {
        // the field selector of X.f is a name, never an atom to rewrite (E[i].Ok.val keeps Ok)
        ks.push_back(t.op == "fld" && i == 1 ? t.k[i].op : canon(t.k[i], atom));
    }
    static const std::set<std::string, std::less<>> kComm = {"+", "*", "xor", "and", "or", "==", "!="};
    // Phase 2.2: the @axiom's `and` / `or` on integers is the bitwise operation (identical on bool 0 / 1)
    const std::string op = t.op == "call:bitor" ? std::string("or") : t.op == "call:bitand" ? std::string("and") : t.op;
    if (kComm.contains(op) && ks.size() == 2 && ks[1] < ks[0]) std::swap(ks[0], ks[1]);
    if (op == "call:fma" && ks.size() == 3 && ks[1] < ks[0]) std::swap(ks[0], ks[1]);
    if (op == "switch" && ks.size() > 2) std::sort(ks.begin() + 1, ks.end());  // case arms are unordered (distinct labels)
    std::string out = op + "(";
    for (size_t i = 0; i < ks.size(); ++i) out += (i ? "," : "") + ks[i];
    return out + ")";
}

// Pretty (axiom-style) text of a term for diagnostics.
inline std::string show(const Term& t) {
    if (t.k.empty()) return t.op;
    if (t.op == "idx" && t.k.size() == 2) return show(t.k[0]) + "[" + show(t.k[1]) + "]";
    if (t.op == "fld" && t.k.size() == 2) return show(t.k[0]) + "." + t.k[1].op;
    if (t.op == "?:" && t.k.size() == 3) return "(" + show(t.k[0]) + " ? " + show(t.k[1]) + " : " + show(t.k[2]) + ")";
    if (t.op == "neg" && t.k.size() == 1) return "-" + show(t.k[0]);
    if (t.op == "switch" && !t.k.empty()) {
        std::string out = "switch(" + show(t.k[0]);
        for (size_t i = 1; i < t.k.size(); ++i) {
            const Term& a = t.k[i];
            if (a.op == "case" && a.k.size() == 2) out += "; " + a.k[0].op + ": " + show(a.k[1]);
            else if (a.op == "default" && a.k.size() == 1) out += "; default: " + show(a.k[0]);
        }
        return out + ")";
    }
    if (t.op.starts_with("call:")) {
        std::string out = t.op.substr(5) + "(";
        for (size_t i = 0; i < t.k.size(); ++i) out += (i ? ", " : "") + show(t.k[i]);
        return out + ")";
    }
    if (t.k.size() == 2) return "(" + show(t.k[0]) + " " + t.op + " " + show(t.k[1]) + ")";
    return t.op + "(..)";
}

// Splits "fold_seq(i in 0..N, INIT: BODY)" (the text after "result == ").
struct Fold {
    std::string var, lb, ub, init, body;
};
inline std::optional<Fold> parse_fold(std::string_view e) {
    e = trim(e);
    if (!e.starts_with("fold_seq(") || e.back() != ')') return std::nullopt;
    const std::string_view in = e.substr(9, e.size() - 10);
    int depth = 0;
    size_t comma = std::string_view::npos, colon = std::string_view::npos;
    for (size_t i = 0; i < in.size(); ++i) {
        const char c = in[i];
        if (c == '(' || c == '[') ++depth;
        if (c == ')' || c == ']') --depth;
        if (depth < 0) return std::nullopt;  // fold_seq( closes before the end: trailing text after it
        if (depth == 0 && c == ',' && comma == std::string_view::npos) comma = i;
        if (depth == 0 && c == ':' && comma != std::string_view::npos && colon == std::string_view::npos &&
            i + 1 < in.size() && in[i + 1] == ' ') {
            colon = i;
        }
    }
    if (comma == std::string_view::npos || colon == std::string_view::npos) return std::nullopt;
    const std::string_view rng = trim(in.substr(0, comma));
    const size_t sp = rng.find(" in "), dd = rng.find("..");
    if (sp == std::string_view::npos || dd == std::string_view::npos || dd < sp) return std::nullopt;
    Fold f;
    f.var = std::string(trim(rng.substr(0, sp)));
    f.lb = std::string(trim(rng.substr(sp + 4, dd - sp - 4)));
    f.ub = std::string(trim(rng.substr(dd + 2)));
    f.init = std::string(trim(in.substr(comma + 1, colon - comma - 1)));
    f.body = std::string(trim(in.substr(colon + 1)));
    return f;
}

}  // namespace iso

// Renders an @wave SSA value as an iso::Term in @axiom vocabulary: the loop induction variable as the bound
// variable, the loop-carried value as `acc`, loads as R[i] / R[i].f / E[i].V.f / tag(E[i]), constants as literals.
// With `stored` set, a value written by struct.store_field(R, %iv, f, v) / store.scalar(R, %iv, v) inside the loop
// renders as the post-state R'[i].f / R'[i] (the fold reads the updated element).
// Phase 2.2 structured control flow: SSA results of wave.if / wave.switch (statement, result position, else block).
struct CfDef {
    const Stmt* stmt = nullptr;
    const Stmt* else_blk = nullptr;  // wave.if: the immediately following sibling `wave.else { .. }`
    size_t pos = 0;
};
using CfMap = std::map<std::string, CfDef, std::less<>>;
inline CfMap cf_results(const std::vector<Stmt>& body) {
    CfMap m;
    std::function<void(const std::vector<Stmt>&)> go = [&](const std::vector<Stmt>& b) {
        for (size_t j = 0; j < b.size(); ++j) {
            const Stmt& s = b[j];
            if (s.head.starts_with("wave.if (") || s.head.starts_with("wave.switch (")) {
                const Stmt* els = j + 1 < b.size() && b[j + 1].head == "wave.else" ? &b[j + 1] : nullptr;
                const CfHead h = parse_cf_head(s.head);
                for (size_t k = 0; k < h.results.size(); ++k) m[h.results[k].first] = CfDef{&s, els, k};
            }
            go(s.body);
        }
    };
    go(body);
    return m;
}
// The k-th argument of the block's own (direct child) wave.yield(..), or "" when absent.
inline std::string block_yield(const Stmt& blk, size_t k) {
    for (auto it = blk.body.rbegin(); it != blk.body.rend(); ++it) {
        if (!it->head.starts_with("wave.yield(")) continue;
        auto c = parse_call(it->head);
        return c && k < c->args.size() ? std::string(trim(c->args[k])) : std::string{};
    }
    return {};
}
inline std::string cond_of(std::string_view head) {  // "wave.if (%c) ..." / "wave.switch (%t) ..." -> "%c"
    const size_t o = head.find('('), c = head.find(')');
    return o == std::string_view::npos || c == std::string_view::npos || c < o ? std::string{} : std::string(trim(head.substr(o + 1, c - o - 1)));
}

struct WaveTermCtx {
    const UnitModel& M;
    const std::map<std::string, Def, std::less<>>& defs;
    std::string iv, var = "i", acc_name;
    std::map<std::string, iso::Term, std::less<>> stored;  // SSA value -> post-state term
    // ---- Phase 2.2 ----
    const CfMap* cf = nullptr;                                   // wave.if / wave.switch results
    std::map<std::string, iso::Term, std::less<>> subst{};         // @fn parameter -> caller argument term
    std::set<std::string, std::less<>> opaque{};                   // @fn names the contract keeps as calls
    int inline_depth = 0;
};

inline iso::Term wave_term(const WaveTermCtx& C, std::string_view v, int depth = 0) {
    using iso::leaf;
    using iso::node;
    v = trim(v);
    if (depth > 48) return leaf("?depth");
    if (auto sb = C.subst.find(v); sb != C.subst.end()) return sb->second;
    if (v == C.iv) return leaf(C.var);
    if (!C.acc_name.empty() && v == C.acc_name) return leaf("acc");
    if (auto s = C.stored.find(v); s != C.stored.end()) return s->second;
    if (C.M.param_index(v) >= 0) return leaf(std::string(v));
    if (C.cf) {
        if (auto cfit = C.cf->find(v); cfit != C.cf->end()) {
            const CfDef& cd = cfit->second;
            const iso::Term tag = wave_term(C, cond_of(cd.stmt->head), depth + 1);
            if (cd.stmt->head.starts_with("wave.if (")) {
                if (!cd.else_blk) return leaf("?wave.if-without-else");
                return node("?:", {tag, wave_term(C, block_yield(*cd.stmt, cd.pos), depth + 1),
                                   wave_term(C, block_yield(*cd.else_blk, cd.pos), depth + 1)});
            }
            std::vector<iso::Term> arms{tag};
            for (const Stmt& c : cd.stmt->body) {
                const iso::Term arm = wave_term(C, block_yield(c, cd.pos), depth + 1);
                if (c.head.starts_with("wave.case ")) arms.push_back(node("case", {leaf(std::string(trim(std::string_view(c.head).substr(10)))), arm}));
                else if (c.head == "wave.default") arms.push_back(node("default", {arm}));
            }
            return node("switch", std::move(arms));
        }
    }
    auto it = C.defs.find(v);
    if (it == C.defs.end()) {
        if (!v.empty() && (std::isdigit(static_cast<unsigned char>(v[0])) || v[0] == '+' || v[0] == '-')) return leaf(std::string(v));
        return leaf("?" + std::string(v));
    }
    const Def& d = it->second;
    const auto& a = d.args;
    auto r = [&](size_t i) { return i < a.size() ? wave_term(C, a[i], depth + 1) : leaf("?arg"); };
    auto region = [&](size_t ri) {
        const std::string nm(trim(a[ri]));
        if (auto sb = C.subst.find(nm); sb != C.subst.end()) return sb->second;  // @fn region parameter
        return leaf(nm);
    };
    auto elem = [&](size_t ri, size_t ii) { return node("idx", {region(ri), r(ii)}); };
    const std::string& op = d.op;
    if ((op == "const.f32" || op == "const.f64") && a.size() == 1) {
        const std::string lit(trim(a[0]));
        return leaf(lit == "0.0" || lit == "+0.0" ? std::string("+0.0") : lit);
    }
    if (op.starts_with("const.") && a.size() == 1) return leaf(std::string(trim(a[0])));
    if (op == "struct.load_field" && a.size() == 3) return node("fld", {elem(0, 1), leaf(std::string(trim(a[2])))});
    if (op == "enum.payload" && a.size() == 4) {
        return node("fld", {node("fld", {elem(0, 1), leaf(std::string(trim(a[2])))}), leaf(std::string(trim(a[3])))});
    }
    if (op == "enum.tag" && a.size() == 2) return node("call:tag", {elem(0, 1)});
    if (op == "load.scalar" && a.size() == 2) return elem(0, 1);
    if (op == "cast.zext" && a.size() == 1) return node(d.type == "u64" ? "call:zext64" : "call:zext_" + d.type, {r(0)});
    if (op == "cast.sext" && a.size() == 1) return node(d.type == "i64" ? "call:sext64" : "call:sext_" + d.type, {r(0)});
    static const std::map<std::string, std::string, std::less<>> kBin = {
        {"fadd", "+"}, {"fsub", "-"}, {"fmul", "*"}, {"fdiv", "/"}, {"iadd", "+"}, {"isub", "-"}, {"imul", "*"},
        {"bit.xor", "xor"}, {"bit.and", "call:bitand"}, {"bit.or", "call:bitor"}, {"cmp.eq", "=="}, {"cmp.ne", "!="},
        {"cmp.lt", "<"}, {"cmp.le", "<="}, {"cmp.gt", ">"}, {"cmp.ge", ">="}, {"fmin", "call:fmin"}, {"fmax", "call:fmax"}};
    if (auto b = kBin.find(op); b != kBin.end() && a.size() == 2) return node(b->second, {r(0), r(1)});
    if (op == "ffma" && a.size() == 3) return node("call:fma", {r(0), r(1), r(2)});
    // ---- Phase 2.2 ----
    if (op == "bit.shl" && a.size() == 2) return node("<<", {r(0), r(1)});
    if (op == "bit.shr" && a.size() == 2) return node(">>", {r(0), r(1)});
    if ((op == "udiv.checked" || op == "urem.checked" || op == "sdiv.checked" || op == "srem.checked") && a.size() == 3) {
        const std::string nm = op.substr(1, 3) == "div" ? (op[0] == 'u' ? "udiv_or" : "sdiv_or") : (op[0] == 'u' ? "urem_or" : "srem_or");
        return node("call:" + nm, {r(0), r(1), r(2)});
    }
    if (op == "call.direct" && !a.empty()) {
        const std::string callee(trim(a[0]));
        std::vector<iso::Term> args;
        for (size_t k = 1; k < a.size(); ++k) args.push_back(r(k));
        const UnitModel::Fn* fn = C.M.find_fn(callee);
        if (!fn) return leaf("?call:" + callee);
        if (C.opaque.contains(callee) || C.inline_depth >= 8) return node("call:" + callee, std::move(args));
        if (fn->params.size() != args.size()) return leaf("?arity:" + callee);
        // inline the helper: its wave.return value with every parameter replaced by the caller's argument term
        std::map<std::string, Def, std::less<>> fdefs;
        walk(fn->dir->body, [&](const Stmt& st, size_t) {
            if (auto fd = parse_def(st.head); fd && !fd->op.empty()) fdefs[fd->lhs] = *fd;
        });
        const CfMap fcf = cf_results(fn->dir->body);
        WaveTermCtx F{C.M, fdefs, "", C.var, "", {}, &fcf, {}, C.opaque, C.inline_depth + 1};
        for (size_t k = 0; k < args.size(); ++k) F.subst[fn->params[k].name] = args[k];
        std::string ret;
        for (const Stmt& st : fn->dir->body) {
            if (auto c = parse_call(st.head); c && c->name == "wave.return" && c->args.size() == 1) ret = std::string(trim(c->args[0]));
        }
        if (ret.empty()) return leaf("?noreturn:" + callee);
        return wave_term(F, ret, depth + 1);
    }
    if (op == "select.scalar" && a.size() == 3) return node("?:", {r(0), r(1), r(2)});
    if (op == "fsqrt" && a.size() == 1) return node("call:sqrt", {r(0)});
    if (op == "fabs" && a.size() == 1) return node("call:abs", {r(0)});
    if ((op == "fneg" || op == "ineg") && a.size() == 1) return node("neg", {r(0)});
    return leaf("?" + op);
}

// Atom rewriting shared by both sides: enum variant names (unit-wide) -> their tag numerals, bound variable -> i.
inline std::function<std::optional<std::string>(std::string_view)> iso_atoms(const UnitModel& M, std::string bound) {
    return [&M, bound = std::move(bound)](std::string_view a) -> std::optional<std::string> {
        if (a == bound) return std::string("i");
        if (M.param_index(a) >= 0 || a == "acc") return std::nullopt;
        // Variant names resolve ONLY through the @type enum of a region parameter (E:region<EvalItem,N>):
        // an unrelated declaration (@type enum Other { variant Ok .. }) can never shadow EvalItem::Ok.
        for (const Param& p : M.params) {
            if (!p.region) continue;
            if (const EnumDecl* e = M.types.find_enum(p.elem)) {
                if (const EnumVariant* v = e->find_variant(a)) return std::to_string(v->tag);
            }
        }
        return std::nullopt;
    };
}

// Strict fold / struct-field contracts (Phase 2.1): `result == fold_seq(i in 0..N, INIT: BODY)` is realised by a
// single-accumulator `wave.for %i = 0 to N step 1` whose iter starts at INIT and is yielded as BODY (canonical
// term identity, IEEE order preserved), and `forall(i in 0..N: R'[i].f == E and ...)` by exactly one
// struct.store_field(R, %i, f, v) per conjunct with v == E.
// Phase 2.4 fold contracts. A capability unit's fold_seq postcondition may be (a) guarded by the success of a capability
// read -- `n != u64_max => result == fold_seq(i in 0..min(n, Cap), ..)` with `n == cap.<op>(..)` stated by another ensures
// clause -- or (b) a report written as little-endian bytes -- `Out[a..a+8] == le64(bitcast_u64(fold_seq(..)))`. Both are
// proven by the same tree isomorphism as `result == fold_seq(..)`; in addition the guard / range / byte encoding are bound
// structurally to the @wave SSA. Returns false when the clause is none of these shapes (the caller then rejects it).
inline bool p24_fold_iso(const UnitModel& M, const std::map<std::string, Def, std::less<>>& defs, const CfMap& cfm, const std::string& e,
                         TierReport& R) {
    auto mismatch = [&](std::string where, std::string msg) { fail(R, "tier1.strict_tree_mismatch", std::move(where), std::move(msg)); };
    auto def_of = [&](std::string_view v) -> const Def* {
        auto it = defs.find(trim(v));
        return it == defs.end() ? nullptr : &it->second;
    };
    auto lit = [](std::string_view s) -> std::optional<uint64_t> {  // decimal u64 literal
        s = trim(s);
        if (s.empty() || s.size() > 20) return std::nullopt;
        uint64_t v = 0;
        for (const char c : s) {
            if (c < '0' || c > '9' || v > (UINT64_MAX - uint64_t(c - '0')) / 10) return std::nullopt;
            v = v * 10 + uint64_t(c - '0');
        }
        return v;
    };
    auto is_u64max = [&](std::string_view v) {
        v = trim(v);
        if (auto k = lit(v)) return *k == UINT64_MAX;
        const Def* d = def_of(v);
        if (!d || d->op != "const.u64" || d->args.size() != 1) return false;
        const auto k = lit(trim(d->args[0]));
        return k && *k == UINT64_MAX;
    };
    std::string_view body = e;
    bool guarded = false;
    if (body.starts_with("n != u64_max => ")) {
        guarded = true;
        body.remove_prefix(16);
    }
    bool le64 = false;
    std::string out_region;
    uint64_t out_lo = 0;
    std::string_view fold_txt;
    if (body.starts_with("result == fold_seq(")) {
        fold_txt = body.substr(10);
    } else {
        const size_t lb = body.find('['), dd = body.find(".."), rb = body.find("] == le64(bitcast_u64(");
        if (lb == std::string_view::npos || dd == std::string_view::npos || rb == std::string_view::npos || !(lb < dd && dd < rb) ||
            !body.ends_with("))")) {
            return false;
        }
        const auto lo = lit(trim(body.substr(lb + 1, dd - lb - 1))), hi = lit(trim(body.substr(dd + 2, rb - dd - 2)));
        if (!lo || !hi || *hi < *lo || *hi - *lo != 8) return false;
        le64 = true;
        out_region = std::string(trim(body.substr(0, lb)));
        out_lo = *lo;
        fold_txt = body.substr(rb + 22, body.size() - (rb + 22) - 2);
    }
    if (!fold_txt.starts_with("fold_seq(") || fold_txt.find("fold_seq(", 1) != std::string_view::npos) return false;
    const auto F = iso::parse_fold(fold_txt);
    if (!F) return false;
    if (guarded && le64) return false;
    // ---- the guard: `n` is the result of exactly one capability call stated by `n == cap.<op>(args)` ----
    std::string nval;
    if (guarded) {
        decltype(parse_call(std::string_view{})) want;
        for (const std::string& c : M.ensures) {
            if (!c.starts_with("n == cap.")) continue;
            const size_t close = c.find(')');
            if (close == std::string::npos) continue;
            want = parse_call(std::string_view(c).substr(5, close - 4));
        }
        size_t hits = 0;
        if (want) {
            for (const auto& [v, d] : defs) {
                if (d.op != want->name || d.args.size() != want->args.size()) continue;
                bool same = true;
                for (size_t k = 0; k < d.args.size(); ++k) same = same && trim(d.args[k]) == trim(want->args[k]);
                if (same) {
                    ++hits;
                    nval = v;
                }
            }
        }
        if (hits != 1) {
            mismatch("@axiom ensures", std::format("'{}': no unique @wave capability call binds n (state `n == cap.<op>(..)`)", e));
            return true;
        }
    }
    // the loop range: `0..T` (T the fold's upper bound verbatim) or, under the guard, `0..min(n, X)` lowered as
    // %m = select.scalar(cmp.lt(n, X), n, X)
    auto range_ok = [&](const LoopHdr& L) {
        if (trim(L.lb) != "0" || F->lb != "0" || trim(L.step) != "1") return false;
        if (trim(L.ub) == F->ub) return true;
        if (!guarded || !F->ub.starts_with("min(n, ") || F->ub.back() != ')') return false;
        const std::string X(trim(std::string_view(F->ub).substr(7, F->ub.size() - 8)));
        const Def* m = def_of(L.ub);
        if (!m || m->op != "select.scalar" || m->args.size() != 3 || trim(m->args[1]) != nval || trim(m->args[2]) != X) return false;
        const Def* c = def_of(m->args[0]);
        return c && (c->op == "cmp.lt" || c->op == "cmp.le") && c->args.size() == 2 && trim(c->args[0]) == nval && trim(c->args[1]) == X;
    };
    const auto atoms = iso_atoms(M, F->var);
    auto want_init = iso::parse(F->init);
    auto want_body = iso::parse(F->body);
    if (!want_init || !want_body) {
        mismatch("@axiom ensures", std::format("cannot parse fold_seq INIT '{}' / BODY '{}'", F->init, F->body));
        return true;
    }
    iso::Term wbody = *want_body;
    if (!le64 && (M.ret_type == "u64" || M.ret_type == "i64") && wbody.op == "mod" && wbody.k.size() == 2 && iso::canon(wbody.k[1], atoms) == "^(2,64)") {
        iso::Term inner = wbody.k[0];
        wbody = std::move(inner);
    }
    const std::string wi = iso::canon(*want_init, atoms), wb = iso::canon(wbody, atoms);
    const Stmt* loop = nullptr;
    std::optional<LoopHdr> LH;
    std::string why = "no wave.for with one loop-carried accumulator over the fold range";
    walk(M.wave->body, [&](const Stmt& s, size_t) {
        if (loop) return;
        auto l = parse_loop(s.head);
        if (!l || !l->generic || l->iters.size() != 1 || l->results.size() != 1 || !range_ok(*l)) return;
        const Stmt* y = nullptr;
        for (const Stmt& b : s.body) {
            if (b.head.starts_with("wave.yield(")) y = &b;
        }
        const auto yc = y ? parse_call(y->head) : std::nullopt;
        if (!yc || yc->args.size() != 1) return;
        WaveTermCtx C{M, defs, l->iv, F->var, {}, {}};
        C.cf = &cfm;
        const std::string ci = iso::canon(wave_term(C, l->iters[0].second), atoms);
        C.acc_name = l->iters[0].first;
        const iso::Term gb = wave_term(C, yc->args[0]);
        const std::string cb = iso::canon(gb, atoms);
        if (ci != wi || cb != wb) {
            why = std::format("'{}': init / yielded step {} is not tree-isomorphic to the fold_seq INIT {} / BODY {}", s.head, iso::show(gb),
                              F->init, F->body);
            return;
        }
        loop = &s;
        LH = l;
    });
    if (!loop) {
        mismatch("@wave", std::format("'{}': {}", e, why));
        return true;
    }
    const std::string acc = LH->results[0];
    std::string bind;
    if (le64) {
        // Out[lo + k] = trunc<u8>(bitcast_u64(acc) >> (k << 3)) for k in 0..8 (one wave.for over k, u8 elements)
        const int pi = M.param_index(out_region);
        bool ok = pi >= 0 && M.params[size_t(pi)].region && M.params[size_t(pi)].elem_bytes == 1;
        size_t stores = 0;
        walk(M.wave->body, [&](const Stmt& s, size_t) {
            auto l = parse_loop(s.head);
            if (!l || !l->generic || !l->iters.empty() || trim(l->lb) != "0" || trim(l->ub) != "8" || trim(l->step) != "1") return;
            for (const Stmt& b : s.body) {
                auto c = parse_call(b.head, true);
                if (!c || c->name != "store.scalar" || c->args.size() != 3 || trim(c->args[0]) != out_region) continue;
                const std::string ix(trim(c->args[1]));
                if (ix != (out_lo == 0 ? l->iv : std::format("{} + {}", l->iv, out_lo))) continue;
                const Def* t = def_of(c->args[2]);
                const Def* sh = t && t->op == "cast.trunc" && t->type == "u8" && t->args.size() == 1 ? def_of(t->args[0]) : nullptr;
                const Def* amt = sh && sh->op == "bit.shr" && sh->args.size() == 2 ? def_of(sh->args[1]) : nullptr;
                const Def* bc = sh && sh->op == "bit.shr" && sh->args.size() == 2 ? def_of(sh->args[0]) : nullptr;
                const bool amt_ok = amt && amt->op == "bit.shl" && amt->args.size() == 2 && trim(amt->args[0]) == l->iv && trim(amt->args[1]) == "3";
                const bool bc_ok = bc && bc->op == "bitcast.f64_u64" && bc->args.size() == 1 && trim(bc->args[0]) == acc;
                if (amt_ok && bc_ok) ++stores;
            }
        });
        ok = ok && stores == 1;
        if (!ok) {
            mismatch("@wave", std::format("'{}': no unique wave.for k in 0..8 storing {}[{}k] = trunc<u8>(bitcast_u64({}) >> (k << 3))", e, out_region,
                                          out_lo == 0 ? std::string{} : std::format("{} + ", out_lo), acc));
            return true;
        }
        bind = std::format("{}[{}..{}] = le64(bitcast_u64({})) by one byte-store loop", out_region, out_lo, out_lo + 8, acc);
    } else {
        std::string ret;
        walk(M.wave->body, [&](const Stmt& s, size_t) {
            if (s.head.starts_with("wave.return(")) {
                if (auto c = parse_call(s.head); c && c->args.size() == 1) ret = std::string(trim(c->args[0]));
            }
        });
        bool ok = ret == acc && !guarded;
        if (!ok && guarded) {
            // wave.if (cmp.eq(n, u64_max)) -> (%r) { yield(u64_max) } else { ..fold.. ; yield(acc) }; wave.return(%r)
            auto it = cfm.find(ret);
            if (it != cfm.end() && it->second.stmt && it->second.else_blk && it->second.stmt->head.starts_with("wave.if (")) {
                const Def* c = def_of(cond_of(it->second.stmt->head));
                const bool cond_ok = c && c->op == "cmp.eq" && c->args.size() == 2 &&
                                     ((trim(c->args[0]) == nval && is_u64max(c->args[1])) || (trim(c->args[1]) == nval && is_u64max(c->args[0])));
                auto last_yield = [&](const std::vector<Stmt>& b) -> std::string {
                    if (b.empty() || !b.back().head.starts_with("wave.yield(")) return {};
                    auto y = parse_call(b.back().head);
                    return y && it->second.pos < y->args.size() ? std::string(trim(y->args[it->second.pos])) : std::string{};
                };
                bool inside = false;
                walk(it->second.else_blk->body, [&](const Stmt& s, size_t) { inside = inside || &s == loop; });
                ok = cond_ok && is_u64max(last_yield(it->second.stmt->body)) && last_yield(it->second.else_blk->body) == acc && inside;
            }
        }
        if (!ok) {
            mismatch("wave.return", std::format("'{}': result '{}' is not the fold accumulator '{}'{}", e, ret, acc,
                                                guarded ? " on the n != u64_max arm of wave.if (cmp.eq(n, u64_max))" : ""));
            return true;
        }
        bind = guarded ? std::format("result = {} on the n != u64_max arm (n = {}), u64_max otherwise", acc, nval) : std::format("result = {}", acc);
    }
    const bool fp = M.uses_f32 || M.uses_f64;
    R.proofs.push_back(std::format("Phase 2.4 fold isomorphism: {} -- loop '{}' init and yielded step are tree-isomorphic to fold_seq({} in {}..{}, {}: {}); {}{}",
                                   e, loop->head, F->var, F->lb, F->ub, F->init, F->body, bind,
                                   fp ? "; every IEEE rounding of the @wave step is the contract's own, in its order" : "; exact integer algebra mod 2^64"));
    ++R.obligations;
    return true;
}

inline void tier1_fold_iso(const UnitModel& M, const std::map<std::string, Def, std::less<>>& defs, TierReport& R) {
    const Stmt* loop_stmt = nullptr;
    std::optional<LoopHdr> L;
    size_t loops = 0;
    walk(M.wave->body, [&](const Stmt& s, size_t) {
        if (auto l = parse_loop(s.head)) {
            ++loops;
            loop_stmt = &s;
            L = l;
        }
    });
    auto mismatch = [&](std::string where, std::string msg) { fail(R, "tier1.strict_tree_mismatch", std::move(where), std::move(msg)); };
    // stores inside the loop at the induction variable: post-state terms
    const CfMap cfm = cf_results(M.wave->body);
    WaveTermCtx C{M, defs, L ? L->iv : std::string{}, "i", {}, {}};
    C.cf = &cfm;
    std::vector<std::pair<iso::Term, std::string>> field_stores;  // (R'[i].f, stored SSA value)
    if (loop_stmt) {
        walk(loop_stmt->body, [&](const Stmt& s, size_t) {
            auto c = parse_call(s.head, true);
            if (!c) return;
            if (c->name == "struct.store_field" && c->args.size() == 4 && trim(c->args[1]) == C.iv) {
                iso::Term post = iso::node("fld", {iso::node("idx", {iso::leaf(std::string(trim(c->args[0])) + "'"), iso::leaf("i")}),
                                                   iso::leaf(std::string(trim(c->args[2])))});
                C.stored.emplace(std::string(trim(c->args[3])), post);
                field_stores.emplace_back(post, std::string(trim(c->args[3])));
            }
        });
    }
    for (const std::string& e : M.ensures) {
        // A fold_seq(..) postcondition is proven only in the exact shape `result == fold_seq(..)`: any other
        // clause mentioning fold_seq (a contradictory prefix `result == 0 and result == fold_seq(..)`, a
        // conjunction, a sum of folds, ..) would otherwise silently skip the fold proof.
        if (M.phase24() && e.find("fold_seq(") != std::string::npos && !e.starts_with("result == fold_seq(") && p24_fold_iso(M, defs, cfm, e, R)) continue;
        if (e.find("fold_seq(") != std::string::npos &&
            (!e.starts_with("result == fold_seq(") || e.find("fold_seq(", 19) != std::string::npos)) {
            mismatch("@axiom ensures", std::format("'{}' is not exactly 'result == fold_seq(..)'", e));
            continue;
        }
        // ---- result == fold_seq(..) ----
        if (e.starts_with("result == fold_seq(")) {
            auto F = iso::parse_fold(std::string_view(e).substr(10));
            if (!F) {
                mismatch("@axiom ensures", std::format("unparsable fold_seq contract '{}'", e));
                continue;
            }
            if (loops != 1 || !L || !L->generic || L->iters.size() != 1 || L->results.size() != 1) {
                mismatch("@wave", "a fold_seq contract needs exactly one wave.for with one loop-carried accumulator");
                continue;
            }
            if (trim(L->lb) != F->lb || F->lb != "0" || trim(L->ub) != F->ub || F->ub != M.trip_name() || trim(L->step) != "1") {
                mismatch(loop_stmt->head, std::format("loop range {} to {} step {} != fold_seq range {} in {}..{} (step 1 over the trip count)",
                                                      L->lb, L->ub, L->step, F->var, F->lb, F->ub));
                continue;
            }
            const auto atoms = iso_atoms(M, F->var);
            auto want_init = iso::parse(F->init);
            auto want_body = iso::parse(F->body);
            if (!want_init || !want_body) {
                mismatch("@axiom ensures", std::format("cannot parse fold_seq INIT '{}' / BODY '{}'", F->init, F->body));
                continue;
            }
            iso::Term body = *want_body;
            // Phase 2.2: @fn helpers the contract names as calls stay uninterpreted (their @fn body is their definition);
            // every other call.direct is inlined into the step term.
            std::function<void(const iso::Term&)> named = [&](const iso::Term& t) {
                if (t.op.starts_with("call:") && M.find_fn(std::string_view(t.op).substr(5))) C.opaque.insert(t.op.substr(5));
                for (const iso::Term& k : t.k) named(k);
            };
            named(body);
            // u64 / i64 folds: `X mod 2^64` is the machine's modular (two's complement) arithmetic itself
            if ((M.ret_type == "u64" || M.ret_type == "i64") && body.op == "mod" && body.k.size() == 2 && iso::canon(body.k[1], atoms) == "^(2,64)") {
                iso::Term inner = body.k[0];  // copy first: assigning a subobject to its owner would alias
                body = std::move(inner);
            }
            WaveTermCtx CI = C;
            CI.acc_name.clear();
            const iso::Term got_init = wave_term(CI, L->iters[0].second);
            const Stmt* y = nullptr;
            for (const Stmt& b : loop_stmt->body) {
                if (b.head.starts_with("wave.yield(")) y = &b;
            }
            const auto yc = y ? parse_call(y->head) : std::nullopt;
            if (!yc || yc->args.size() != 1) {
                mismatch(loop_stmt->head, "the fold loop must yield exactly its accumulator");
                continue;
            }
            WaveTermCtx CB = C;
            CB.acc_name = L->iters[0].first;
            const iso::Term got_body = wave_term(CB, yc->args[0]);
            // the result must be the loop's accumulator result
            std::string ret;
            walk(M.wave->body, [&](const Stmt& s, size_t) {
                if (s.head.starts_with("wave.return(")) {
                    if (auto c = parse_call(s.head); c && c->args.size() == 1) ret = std::string(trim(c->args[0]));
                }
            });
            const std::string ci = iso::canon(got_init, atoms), wi = iso::canon(*want_init, atoms);
            const std::string cb = iso::canon(got_body, atoms), wb = iso::canon(body, atoms);
            bool ok = true;
            if (ret != L->results[0]) {
                mismatch("wave.return", std::format("result '{}' is not the fold accumulator '{}'", ret, L->results[0]));
                ok = false;
            }
            if (ci != wi) {
                mismatch(loop_stmt->head, std::format("accumulator init {} is not the fold_seq INIT {}", iso::show(got_init), F->init));
                ok = false;
            }
            if (cb != wb) {
                mismatch(y->head, std::format("yielded step {} is not tree-isomorphic to the fold_seq BODY {}", iso::show(got_body), F->body));
                ok = false;
            }
            if (ok) {
                const bool fp = M.uses_f32 || M.uses_f64;
                R.proofs.push_back(std::format(
                    "fold isomorphism: result == fold_seq({} in 0..{}, {}: {}) -- loop init and yielded step are tree-isomorphic to the "
                    "contract (canonical terms, commutative operands ordered, no reassociation){}",
                    F->var, F->ub, F->init, F->body,
                    fp ? ": every IEEE rounding of the @wave step is the contract's own, in its order"
                       : "; exact integer algebra (u64 xor / zext / imul mod 2^64): 0 roundings"));
                ++R.obligations;
            }
            continue;
        }
        // ---- forall(i in 0..N: R'[i].f == E and ...) over struct fields ----
        if (!e.starts_with("forall(") || e.find("'[") == std::string::npos || e.find("].") == std::string::npos) continue;
        const size_t colon = e.find(": ");
        if (colon == std::string::npos || e.back() != ')') continue;
        const std::string head = e.substr(7, colon - 7);
        const size_t in = head.find(" in ");
        const std::string var = in == std::string::npos ? std::string("i") : std::string(trim(std::string_view(head).substr(0, in)));
        const auto atoms = iso_atoms(M, var);
        auto body = iso::parse(std::string_view(e).substr(colon + 2, e.size() - colon - 3));
        if (!body) {
            mismatch("@axiom ensures", std::format("cannot parse forall body of '{}'", e));
            continue;
        }
        std::vector<const iso::Term*> conj;
        std::function<void(const iso::Term&)> flat = [&](const iso::Term& t) {
            if (t.op == "and" && t.k.size() == 2) {
                flat(t.k[0]);
                flat(t.k[1]);
            } else {
                conj.push_back(&t);
            }
        };
        flat(*body);
        std::vector<char> used(conj.size(), 0);
        size_t iso_ok = 0;
        bool ok = true;
        for (const auto& [post, val] : field_stores) {
            const std::string lhs = iso::canon(post, atoms);
            WaveTermCtx CV = C;
            CV.stored.erase(val);  // the stored value itself is rendered from its definition
            const iso::Term got = wave_term(CV, val);
            const std::string g = iso::canon(got, atoms);
            bool found = false;
            for (size_t k = 0; k < conj.size(); ++k) {
                const iso::Term& c = *conj[k];
                if (c.op != "==" || c.k.size() != 2 || iso::canon(c.k[0], atoms) != lhs) continue;
                found = true;
                used[k] = 1;
                if (iso::canon(c.k[1], atoms) == g) {
                    ++iso_ok;
                } else {
                    ok = false;
                    mismatch("@wave", std::format("stored value {} = {} is not tree-isomorphic to the ensures clause {} == {}", iso::show(post),
                                                  iso::show(got), iso::show(c.k[0]), iso::show(c.k[1])));
                }
            }
            if (!found) {
                ok = false;
                mismatch("@wave", std::format("store to {} has no '{} == ..' conjunct in '{}'", iso::show(post), iso::show(post), e));
            }
        }
        for (size_t k = 0; k < conj.size(); ++k) {
            if (!used[k]) {
                ok = false;
                mismatch("@axiom ensures", std::format("conjunct {} is realised by no struct.store_field in the loop", iso::show(*conj[k])));
            }
        }
        if (ok && iso_ok) {
            R.proofs.push_back(std::format("strict field isomorphism: all {} struct.store_field stores realise exactly their '{}' conjuncts "
                                           "(one IEEE rounding each, canonical terms)",
                                           iso_ok, e.substr(0, colon)));
            ++R.obligations;
        }
    }
}

// Under fp.mode(strict_ieee) an unrolled SCALAR fp accumulator is legal iff the machine code keeps it ONE serial
// chain: every accumulating scalar add (vaddss / vaddsd dst == src) inside a machine loop writes the same register.
// (Split partial sums would need >= 2 accumulator registers.) Returns the register, or a diagnostic.
inline std::expected<int, std::string> scalar_serial_chain(std::span<const XInst> X) {
    std::set<int> dst;
    size_t adds = 0;
    for (const XInst& j : X) {
        if (j.flow != Flow::Jcc || j.target < 0 || size_t(j.target) > j.offset) continue;
        for (const XInst& x : X) {
            if (x.offset < size_t(j.target) || x.offset > j.offset) continue;
            const bool sadd = is_vex_op(x, 1, 2, 0x58) || is_vex_op(x, 1, 3, 0x58);  // vaddss / vaddsd
            if (!sadd || x.mem || x.reg < 0) continue;
            if (x.vvvv != x.reg && x.rm != x.reg) continue;  // not an accumulation into its own source
            dst.insert(x.reg);
            ++adds;
        }
    }
    if (adds == 0) return std::unexpected(std::string("no accumulating vaddss / vaddsd inside a machine loop"));
    if (dst.size() != 1) {
        return std::unexpected(std::format("{} accumulating scalar adds write {} different registers (split partial sums)", adds, dst.size()));
    }
    return *dst.begin();
}

// ---- Phase 2.1: machine-code dataflow binding of the generic @wave units ---------------------------------------
// A linear forward pass over the TCB listing (vector facts reset at every branch target, so only facts established
// inside the current straight-line block are used) binds the machine code to the IR, independently of provenance:
//   * region pointers: abi.reg_graph in(R=>gpr), kept through add / sub imm, mov and lea copies; any other write clears
//   * product summands (sum_real(..: real(P[i]) * real(Q[i]))): every vfmadd231 / vmul multiplies one P load by one
//     Q load (a tail FMA of A x A, or A x 0, is refused)
//   * struct.store_field(R, %i, f, v): the register stored at field offset f carries exactly the loaded fields of
//     R that v's @wave expression tree reads (scaled x stored into y is refused)
//   * the IR's cmp.* predicates (+ setnz of a bool load canonicalization) == setcc conditions + compares fused with
//     their reader: `cmp / test / vucomis ; cmovcc` and, in units with structured control flow, `.. ; jcc` (a branch
//     around the guarded arm tests the inverse condition). Every IR predicate is realised by one of these forms, no
//     setcc and no fused cmovcc realises a foreign one, and no fused jcc uses an ordering the IR never asks for
//   * GPR xor / or present iff the IR has bit.xor / bit.or (and the compiler's own documented uses); a bool bit.xor /
//     bit.or of a unit with structured control flow may be short-circuited into fused compares instead
//   * fsqrt <-> vsqrtsd / vsqrtss; a sqrt_real(..) result reaches xmm0 through a vsqrt (no vaddsd replacement)
// Does this VEX instruction read VEX.vvvv as a register operand? Forms whose vvvv is reserved (encoded 1111b, decoded
// as register 0) must not be counted as a use of xmm0 / ymm0.
inline bool vex_uses_vvvv(const XInst& x) {
    if (!x.vex || x.vvvv < 0) return false;
    if (x.map == 1) {
        switch (x.opc) {
            case 0x10: case 0x11: return !x.mem && (x.pp == 2 || x.pp == 3);  // vmovss / vmovsd: reg-reg merge only
            case 0x12: case 0x16: return true;   // vmovlps / vmovhps loads merge into vvvv
            case 0x13: case 0x17: return false;  // vmovlps / vmovhps stores
            case 0x28: case 0x29: case 0x2B: case 0x2E: case 0x2F: case 0x50: case 0x2C: case 0x2D: case 0x6E: case 0x6F: case 0x7E:
            case 0x7F: case 0xD6: case 0xD7: case 0xE6: case 0xE7: case 0x5B: case 0x77: case 0xC5: return false;
            case 0x51: case 0x52: case 0x53: return x.pp == 2 || x.pp == 3;  // vsqrtss / vsqrtsd merge; packed forms are unary
            case 0x5A: return x.pp == 2 || x.pp == 3;                        // vcvtss2sd / vcvtsd2ss merge
            case 0x2A: return true;                                           // vcvtsi2ss / sd merge
            case 0x70: return false;                                          // vpshufd imm
            default: return true;
        }
    }
    if (x.map == 2) {
        switch (x.opc) {
            case 0x18: case 0x19: case 0x1A: case 0x58: case 0x59: case 0x5A: case 0x78: case 0x79: case 0x17: return false;
            default: return !((x.opc >= 0x20 && x.opc <= 0x25) || (x.opc >= 0x30 && x.opc <= 0x35));  // vpmovsx / vpmovzx
        }
    }
    if (x.map == 3) {
        switch (x.opc) {
            case 0x00: case 0x01: case 0x04: case 0x05: case 0x08: case 0x09: case 0x14: case 0x15: case 0x16: case 0x17: case 0x19:
            case 0x1D: case 0x39: return false;
            default: return true;
        }
    }
    return true;
}

inline int x86_vec_dst(const XInst& x) {
    if (!x.vex) return -1;
    if (x.map == 1) {
        switch (x.opc) {
            case 0x77: case 0x2E: case 0x2F: case 0x50: case 0x2C: case 0x2D: case 0xD7: case 0xC5: return -1;
            case 0x7E: return x.pp == 1 ? -1 : x.reg;  // vmovd / vmovq r/m, xmm (66 0F 7E) writes a GPR / memory
            case 0x11: case 0x29: case 0x2B: case 0x7F: case 0xE7: case 0x13: case 0x17: case 0xD6: return x.mem ? -1 : x.rm;
            default: return x.reg;
        }
    }
    if (x.map == 2 && (x.opc == 0x2E || x.opc == 0x2F || x.opc == 0x8E)) return -1;  // masked stores
    if (x.map == 2 && (x.opc == 0xF2 || x.opc == 0xF5 || x.opc == 0xF7)) return -1;   // andn / bzhi / shlx / sarx / shrx: GPR
    if (x.map == 3 && (x.opc == 0x19 || x.opc == 0x39 || x.opc == 0x14 || x.opc == 0x15 || x.opc == 0x16 || x.opc == 0x17 ||
                       x.opc == 0x1D)) {
        return x.mem || x.opc == 0x14 || x.opc == 0x15 || x.opc == 0x16 || x.opc == 0x17 ? -1 : x.rm;
    }
    return x.reg;
}

// Compares fused with their reader. For every jcc / cmovcc: which compare of the same straight-line run feeds it.
struct FusedCond {
    enum class Src : uint8_t { Cmp, Test, Ucomis };
    size_t at = 0;     // index of the jcc / cmovcc
    size_t flags = 0;  // index of the compare
    Src src = Src::Cmp;
    bool jump = false;
    int cc = 0;
};
inline std::vector<FusedCond> fused_conditions(std::span<const XInst> X, const std::set<int64_t>& targets) {
    std::vector<FusedCond> out;
    std::optional<std::pair<size_t, FusedCond::Src>> last;
    for (size_t i = 0; i < X.size(); ++i) {
        const XInst& x = X[i];
        if (targets.contains(int64_t(x.offset))) last.reset();
        if (x.flow == Flow::Jcc) {
            if (last) out.push_back({i, last->first, last->second, true, int(x.cc) & 15});
            continue;  // a branch reads the flags and leaves them
        }
        if (x.vex) {
            if (x.map == 1 && (x.opc == 0x2E || x.opc == 0x2F)) last = {i, FusedCond::Src::Ucomis};
            else if (x.map == 2 && (x.opc == 0x17 || x.opc == 0x0E || x.opc == 0x0F)) last.reset();  // vptest / vtestp*
            continue;
        }
        if (x.two_byte) {
            const uint8_t op2 = x.op2;
            if (op2 >= 0x40 && op2 <= 0x4F) {
                if (last) out.push_back({i, last->first, last->second, false, op2 & 15});
            } else if ((op2 >= 0x90 && op2 <= 0x9F) || op2 == 0xB6 || op2 == 0xB7 || op2 == 0xBE || op2 == 0xBF ||
                       (op2 >= 0xC8 && op2 <= 0xCF) || op2 == 0x1F || op2 == 0x18) {  // setcc, movzx / movsx, bswap, nop, prefetch
            } else {
                last.reset();
            }
            continue;
        }
        const uint8_t op = x.op;
        if (alu_kind(x) == 7) {
            last = {i, FusedCond::Src::Cmp};
        } else if (is_test(x)) {
            last = {i, FusedCond::Src::Test};
        } else if ((op >= 0x88 && op <= 0x8B) || op == 0x8D || (op >= 0xB0 && op <= 0xBF) || op == 0xC6 || op == 0xC7 || op == 0x63 ||
                   (op >= 0x50 && op <= 0x5F) || op == 0x90) {  // mov, lea, movsxd, push / pop, nop
        } else {
            last.reset();
        }
    }
    return out;
}

inline void tier1_machine_binding(const UnitModel& M, const std::map<std::string, Def, std::less<>>& defs, std::span<const XInst> X,
                                  TierReport& R) {
    if (!M.wave_ssa || !M.wave) return;
    size_t before = R.diagnostics.size();
    auto bad = [&](const XInst& x, std::string code, std::string msg) {
        fail(R, std::move(code), std::format("pc=0x{:04x}", x.offset), std::move(msg));
    };
    // ---- IR facts ----
    std::optional<std::pair<std::string, std::string>> product;  // (P, Q) of a real(P[i]) * real(Q[i]) summand
    for (const std::string& e : M.ensures) {
        if (!e.starts_with("abs(real(result) - ") || e.find("gamma_f") == std::string::npos) continue;
        const std::string pre = "sum_real(i in 0.." + M.trip_name() + ": real(";
        const size_t a = e.find(pre);
        if (a == std::string::npos) continue;
        const size_t p0 = a + pre.size();
        const size_t p1 = e.find("[i]) * real(", p0);
        const size_t q1 = p1 == std::string::npos ? std::string::npos : e.find("[i])", p1 + 12);
        if (p1 == std::string::npos || q1 == std::string::npos) continue;
        const std::string P = e.substr(p0, p1 - p0), Q = e.substr(p1 + 12, q1 - p1 - 12);
        if (M.param_index(P) >= 0 && M.param_index(Q) >= 0) product = std::make_pair(P, Q);
        break;
    }
    std::set<int> want_cc;
    size_t n_xor = 0, n_or = 0, n_bool_xor = 0, n_bool_or = 0, ok_xor = 0, ok_or = 0, n_sqrt = 0;
    bool any_cmp = false;
    const auto vtypes = value_types(M.params, M.wave->body);  // Phase 2.2: iter / loop / if / switch results too
    auto type_of = [&](std::string_view v) -> std::string {
        v = trim(v);
        if (const int pi = M.param_index(v); pi >= 0) return M.params[size_t(pi)].type;
        if (auto it = defs.find(v); it != defs.end()) return it->second.type;
        if (auto it = vtypes.find(v); it != vtypes.end()) return it->second;
        return {};
    };
    std::map<std::pair<std::string, int64_t>, std::set<std::pair<std::string, int64_t>>> want_store;  // (R, off) -> loaded fields
    std::function<void(std::string_view, std::set<std::pair<std::string, int64_t>>&, int)> fields_of =
        [&](std::string_view v, std::set<std::pair<std::string, int64_t>>& out, int depth) {
            auto it = defs.find(trim(v));
            if (it == defs.end() || depth > 48) return;
            const Def& d = it->second;
            if (d.op == "struct.load_field" && d.args.size() == 3) {
                const std::string rg(trim(d.args[0]));
                if (const StructDecl* sd = M.struct_of(rg)) {
                    for (const auto& f : sd->fields) {
                        if (f.name == trim(d.args[2])) out.insert({rg, int64_t(f.offset)});
                    }
                }
                return;
            }
            for (const auto& a : d.args) fields_of(a, out, depth + 1);
        };
    walk(M.wave->body, [&](const Stmt& st, size_t) {
        if (auto c = parse_call(st.head, true); c && c->name == "struct.store_field" && c->args.size() == 4) {
            const std::string rg(trim(c->args[0]));
            if (const StructDecl* sd = M.struct_of(rg)) {
                for (const auto& f : sd->fields) {
                    if (f.name != trim(c->args[2]) || (f.type_name != "f32" && f.type_name != "f64")) continue;
                    std::set<std::pair<std::string, int64_t>> fs;
                    fields_of(c->args[3], fs, 0);
                    want_store[{rg, int64_t(f.offset)}] = fs;
                }
            }
        }
        const auto d = parse_def(st.head);
        if (!d) return;
        const bool vec = d->type.starts_with("v<") || d->type.starts_with("mask<");
        if (d->op.starts_with("cmp.") && d->args.size() == 2) {
            any_cmp = true;
            const std::string k = d->op.substr(4);
            const std::string t = type_of(d->args[0]);
            const bool fp = t == "f32" || t == "f64";
            const bool sg = !t.empty() && t[0] == 'i';
            const bool known = !t.empty();
            if (fp) {
                if (k == "gt" || k == "lt") want_cc.insert(0x7);
                if (k == "ge" || k == "le") want_cc.insert(0x3);
                if (k == "eq") want_cc.insert({0x4, 0xB});
                if (k == "ne") want_cc.insert({0x5, 0xA});
                if (k == "ne") ++ok_or;
            } else {
                static const std::map<std::string, std::pair<int, int>, std::less<>> kCc = {
                    {"eq", {0x4, 0x4}}, {"ne", {0x5, 0x5}}, {"lt", {0x2, 0xC}}, {"le", {0x6, 0xE}}, {"gt", {0x7, 0xF}}, {"ge", {0x3, 0xD}}};
                if (auto it = kCc.find(k); it != kCc.end()) {
                    if (!known || !sg) want_cc.insert(it->second.first);
                    if (!known || sg) want_cc.insert(it->second.second);
                }
            }
        }
        if (d->op == "load.scalar" && d->type == "bool") want_cc.insert(0x5);
        if (d->op == "cap.watchdog_poll") want_cc.insert(0x5);  // Phase 2.4 canonical poll: test r,r; setnz
        if (d->op == "bit.xor" && !vec) ++(d->type == "bool" && M.phase22() ? n_bool_xor : n_xor);
        if (d->op == "bit.or" && !vec) ++(d->type == "bool" && M.phase22() ? n_bool_or : n_or);
        if (d->op == "bit.not" && d->type == "bool") ++ok_xor;
        if ((d->op == "bit.ctz" || d->op == "bit.clz") && !vec) ++ok_or;
        if (d->op == "fsqrt") ++n_sqrt;
    });
    // ---- machine facts ----
    std::array<std::string, 16> gtag{};
    for (const auto& [name, reg] : M.reg_in) {
        if (const int pi = M.param_index(name); pi >= 0 && M.params[size_t(pi)].region && reg < 16) gtag[reg] = name;
    }
    struct VT {
        std::string load;                                 // pure load of this region ("" otherwise)
        std::set<std::pair<std::string, int64_t>> fields;  // (region, field offset) loads feeding the value
    };
    std::array<VT, 16> vt{};
    std::set<int64_t> targets;
    for (const XInst& x : X) {
        if (x.target >= 0) targets.insert(x.target);
    }
    auto es_of = [&](const std::string& rg) -> int64_t {
        const int pi = M.param_index(rg);
        return pi >= 0 ? std::max<int64_t>(1, M.params[size_t(pi)].elem_bytes) : 1;
    };
    auto mem_vt = [&](const XInst& x) {
        VT v;
        if (x.mem && x.m.base >= 0 && x.m.base < 16 && !gtag[size_t(x.m.base)].empty() && !x.m.vsib) {
            const std::string& rg = gtag[size_t(x.m.base)];
            const int64_t es = es_of(rg);
            v.load = rg;
            if (x.m.index < 0) v.fields.insert({rg, ((x.m.disp % es) + es) % es});
        }
        return v;
    };
    size_t code_sqrt = 0, code_xor = 0, code_or = 0, fma_checked = 0, stores_checked = 0;
    std::set<int> code_cc;
    int last_xmm0_writer = -1;  // index into X
    for (size_t i = 0; i < X.size(); ++i) {
        const XInst& x = X[i];
        if (targets.contains(int64_t(x.offset))) vt.fill(VT{});
        if (x.flow == Flow::Ret) {
            if (n_sqrt && M.ret_type.starts_with("f")) {
                const bool sq = last_xmm0_writer >= 0 && X[size_t(last_xmm0_writer)].vex && X[size_t(last_xmm0_writer)].map == 1 &&
                                X[size_t(last_xmm0_writer)].opc == 0x51;
                bool sqrt_ret = false;
                walk(M.wave->body, [&](const Stmt& st, size_t) {
                    if (auto c = parse_call(st.head); c && c->name == "wave.return" && c->args.size() == 1) {
                        auto it = defs.find(trim(c->args[0]));
                        sqrt_ret |= it != defs.end() && it->second.op == "fsqrt";
                    }
                });
                if (sqrt_ret && !sq) bad(x, "tier1.machine_binding", "@wave returns fsqrt(..) but xmm0 is not written by a vsqrt before ret");
            }
            continue;
        }
        if (!x.vex) {
            // ---- legacy: GPR region tags, setcc, xor / or ----
            const bool zero_idiom = !x.mem && x.reg == x.rm;
            if (!x.two_byte) {
                const uint8_t op = x.op;
                const bool alu_rr = op < 0x40 && (op & 7u) <= 3u;
                const bool alu_ia = op < 0x40 && ((op & 7u) == 4u || (op & 7u) == 5u);
                const int alu = alu_rr || alu_ia ? int(op >> 3) : (op == 0x81 || op == 0x83 || op == 0x80) ? x.digit : -1;
                if (alu == 6 && !(alu_rr && zero_idiom)) ++code_xor;
                if (alu == 1) ++code_or;
                if (op == 0x89 && !x.mem && x.rm >= 0 && x.reg >= 0) {
                    gtag[size_t(x.rm)] = gtag[size_t(x.reg)];
                } else if (op == 0x8B && x.reg >= 0) {
                    gtag[size_t(x.reg)] = x.mem ? std::string{} : gtag[size_t(x.rm)];
                } else if (op == 0x8D && x.reg >= 0) {
                    gtag[size_t(x.reg)] = x.m.base >= 0 && x.m.base < 16 ? gtag[size_t(x.m.base)] : std::string{};
                } else if ((op == 0x81 || op == 0x83) && (x.digit == 0 || x.digit == 5 || x.digit == 7) && !x.mem) {
                    // add / sub imm keep a cursor in its region; cmp writes nothing
                } else if (op == 0x85 || op == 0x84 || op == 0x39 || op == 0x3B || op == 0x38 || op == 0x3A || op == 0x3C || op == 0x3D ||
                           op == 0xA8 || op == 0xA9 || op == 0xC3 || op == 0x90 || ((op == 0xF7 || op == 0xF6) && x.digit <= 1) ||
                           ((op == 0x88 || op == 0x89 || op == 0xC6 || op == 0xC7) && x.mem) || (op >= 0x70 && op <= 0x7F) || op == 0xE9 ||
                           op == 0xEB || (alu == 7)) {
                } else {
                    if (x.reg >= 0 && x.reg < 16) gtag[size_t(x.reg)].clear();
                    if (!x.mem && x.rm >= 0 && x.rm < 16) gtag[size_t(x.rm)].clear();
                    if (x.embedded >= 0 && x.embedded < 16) gtag[size_t(x.embedded)].clear();
                    if ((op == 0xF7 || op == 0xF6) && x.digit >= 4) gtag[0].clear(), gtag[2].clear();
                }
            } else {
                const uint8_t op2 = x.op2;
                if (op2 >= 0x90 && op2 <= 0x9F) code_cc.insert(op2 & 15);
                if ((op2 >= 0x80 && op2 <= 0x8F) || op2 == 0x1F || op2 == 0x18) {
                } else {
                    if (x.reg >= 0 && x.reg < 16 && op2 != 0xAE) gtag[size_t(x.reg)].clear();
                    if (!x.mem && x.rm >= 0 && x.rm < 16) gtag[size_t(x.rm)].clear();
                    if (x.embedded >= 0 && x.embedded < 16) gtag[size_t(x.embedded)].clear();
                }
            }
            continue;
        }
        // ---- VEX ----
        if (x.map == 1 && x.pp == 1 && x.opc == 0x7E && !x.mem && x.rm >= 0 && x.rm < 16) gtag[size_t(x.rm)].clear();
        if (x.map == 1 && (x.opc == 0x50 || x.opc == 0x2C || x.opc == 0x2D || x.opc == 0xD7 || x.opc == 0xC5) && x.reg >= 0 && x.reg < 16) {
            gtag[size_t(x.reg)].clear();
        }
        if (x.map == 1 && x.opc == 0x51) ++code_sqrt;
        const VT mv = mem_vt(x);
        auto src_rm = [&]() -> VT { return x.mem ? mv : (x.rm >= 0 && x.rm < 16 ? vt[size_t(x.rm)] : VT{}); };
        // product-summand units: FMA / vmul multiplicands are one P load and one Q load
        const bool fma = x.map == 2 && x.pp == 1 && x.opc >= 0x96 && x.opc <= 0xBF;
        const bool vmul = x.map == 1 && x.opc == 0x59;
        if (product && (fma || vmul)) {
            ++fma_checked;
            const bool f231 = fma && (x.opc == 0xB8 || x.opc == 0xB9);
            std::string a = x.vvvv >= 0 && x.vvvv < 16 ? vt[size_t(x.vvvv)].load : std::string{}, b = src_rm().load;
            if (b < a) std::swap(a, b);
            std::string p = product->first, q = product->second;
            if (q < p) std::swap(p, q);
            if (fma && !f231) {
                bad(x, "tier1.machine_binding", std::format("'{}': only vfmadd231 accumulates a sum_real summand", x.mnemonic));
            } else if (a != p || b != q) {
                bad(x, "tier1.machine_binding",
                    std::format("'{}' multiplies {} x {}, but the contract summand is real({}[i]) * real({}[i])", x.mnemonic,
                                a.empty() ? "(not a region load)" : a, b.empty() ? "(not a region load)" : b, product->first, product->second));
            }
        }
        // struct field stores (vmovss / vmovsd m, xmm)
        if (x.map == 1 && x.opc == 0x11 && x.mem && !mv.load.empty() && !want_store.empty()) {
            const int64_t es = es_of(mv.load);
            const std::pair<std::string, int64_t> key{mv.load, ((x.m.disp % es) + es) % es};
            if (auto it = want_store.find(key); it != want_store.end() && x.m.index < 0) {
                ++stores_checked;
                const auto& got = x.reg >= 0 && x.reg < 16 ? vt[size_t(x.reg)].fields : std::set<std::pair<std::string, int64_t>>{};
                if (got != it->second) {
                    auto show = [](const std::set<std::pair<std::string, int64_t>>& f) {
                        std::string o;
                        for (const auto& [r, off] : f) o += std::format("{}{}@{}", o.empty() ? "" : ", ", r, off);
                        return "{" + o + "}";
                    };
                    bad(x, "tier1.machine_binding",
                        std::format("store to {}@{} holds a value derived from fields {}, but the @wave stores one derived from {}", key.first,
                                    key.second, show(got), show(it->second)));
                }
            }
        }
        const int d = x86_vec_dst(x);
        if (d < 0 || d >= 16) continue;
        if (d == 0) last_xmm0_writer = int(i);
        VT nv;
        const bool pure_load = x.mem && ((x.map == 1 && (x.opc == 0x10 || x.opc == 0x28 || x.opc == 0x6F)) ||
                                         (x.map == 2 && (x.opc == 0x2C || x.opc == 0x2D || x.opc == 0x8C || x.opc == 0x18 ||
                                                         x.opc == 0x19 || x.opc == 0x58 || x.opc == 0x59)));
        const bool zeroing = !x.mem && (x.map == 1 && (x.opc == 0x57 || x.opc == 0xEF)) && x.vvvv == x.rm;
        const bool reg_move = !x.mem && x.map == 1 && (x.opc == 0x28 || x.opc == 0x6F);
        if (pure_load) {
            nv = mv;
        } else if (zeroing) {
        } else if (reg_move) {
            nv = src_rm();
        } else {
            auto add = [&](const VT& v) { nv.fields.insert(v.fields.begin(), v.fields.end()); };
            if (vex_uses_vvvv(x) && x.vvvv < 16) add(vt[size_t(x.vvvv)]);
            add(src_rm());
            if (fma) add(vt[size_t(d)]);
            if (x.map == 3 && x.opc == 0x4B && x.is4 >= 0 && x.is4 < 16) add(vt[size_t(x.is4)]);
        }
        vt[size_t(d)] = std::move(nv);
    }
    // ---- totals ----
    std::set<int> fused_cc;  // predicates realised by a compare fused with its cmovcc / jcc
    size_t n_fused = 0;
    for (const FusedCond& f : fused_conditions(X, targets)) {
        const bool inverse = M.phase22();  // branches around an arm, if-converted selects of the iter value
        const bool known = want_cc.contains(f.cc) || (inverse && want_cc.contains(f.cc ^ 1));
        // loops, guarded divisions and dispatch chains branch on (in)equality and on lt / ge; a bool test on z / nz
        const bool structural = f.src == FusedCond::Src::Test ? (f.cc | 1) == 5
                                : f.jump && f.src == FusedCond::Src::Cmp && ((f.cc | 1) == 5 || (f.cc | 1) == 3 || (f.cc | 1) == 13);
        if (!known && !structural) {
            bad(X[f.at], "tier1.machine_binding",
                std::format("fused {} condition {:x} realises no @wave cmp.* predicate", f.jump ? "jcc" : "cmovcc", f.cc));
        }
        if (f.jump && !inverse) continue;  // a unit without structured control flow has loop branches only
        ++n_fused;
        if (want_cc.contains(f.cc)) fused_cc.insert(f.cc);
        if (inverse && want_cc.contains(f.cc ^ 1)) fused_cc.insert(f.cc ^ 1);
    }
    if (any_cmp || !want_cc.empty() || !code_cc.empty()) {
        const bool foreign = !std::includes(want_cc.begin(), want_cc.end(), code_cc.begin(), code_cc.end());
        std::set<int> got = code_cc;
        got.insert(fused_cc.begin(), fused_cc.end());
        if (foreign || got != want_cc) {
            std::string g, w;
            for (int c : got) g += std::format(" {:x}", c);
            for (int c : want_cc) w += std::format(" {:x}", c);
            fail(R, "tier1.machine_binding", "machine code",
                 std::format("setcc / fused compare conditions {{{} }} differ from the @wave cmp.* / bool predicates {{{} }}", g, w));
        }
    }
    // a short-circuited bool bit.xor / bit.or leaves at least its operand tests behind as fused conditions
    if ((n_bool_xor && !code_xor && !n_fused) || (n_bool_or && !code_or && n_fused < 2)) {
        fail(R, "tier1.machine_binding", "machine code", "a bool bit.xor / bit.or of @wave has neither a GPR operation nor fused compares in the code");
    }
    ok_xor += n_bool_xor;
    ok_or += n_bool_or;
    if (code_xor && !(n_xor || ok_xor)) fail(R, "tier1.machine_binding", "machine code", "GPR xor in the code, but no bit.xor in @wave");
    if (n_xor && !code_xor) fail(R, "tier1.machine_binding", "machine code", "@wave bit.xor has no GPR xor in the code");
    if (code_or && !(n_or || ok_or)) fail(R, "tier1.machine_binding", "machine code", "GPR or in the code, but no bit.or in @wave");
    if (n_or && !code_or) fail(R, "tier1.machine_binding", "machine code", "@wave bit.or has no GPR or in the code");
    if ((n_sqrt != 0) != (code_sqrt != 0)) {
        fail(R, "tier1.machine_binding", "machine code", std::format("{} @wave fsqrt vs {} vsqrt instruction(s)", n_sqrt, code_sqrt));
    }
    if (product && fma_checked == 0) fail(R, "tier1.machine_binding", "machine code", "no FMA / vmul realises the contract summand");
    if (R.diagnostics.size() == before) {
        R.proofs.push_back(std::format("machine binding: {} FMA / vmul multiplicand pair(s) are {}; {} struct field store(s) carry their own "
                                       "fields; setcc / fused cmp+jcc / cmp+cmovcc / xor / or / vsqrt match the @wave predicates and "
                                       "bit ops",
                                       fma_checked, product ? product->first + " x " + product->second + " region loads" : std::string("n/a"),
                                       stores_checked));
        ++R.obligations;
    }
}

inline void verify_tier1(const UnitModel& M, std::span<const XInst> X, TierReport& R) {
    const std::string& mode = M.fp_mode;
    std::map<std::string, Def, std::less<>> defs;
    size_t n_ffma = 0, n_reduce = 0, n_cmp_gt = 0;
    std::vector<std::string> unrolled_fp_acc;      // unrolled loops carrying a SIMD fp accumulator
    std::vector<std::string> unrolled_scalar_acc;  // unrolled loops carrying only scalar f32 / f64 accumulators
    walk(M.wave->body, [&](const Stmt& s, size_t) {
        if (auto d = parse_def(s.head)) {
            if (!d->op.empty()) defs[d->lhs] = *d;
            if (d->op == "ffma" || d->op == "fma" || d->op == "fma_tile4") ++n_ffma;
            if (d->op == "reduce.add" || d->op == "tree_reduce") ++n_reduce;
        }
        if (s.head.find("tree_reduce(") != std::string::npos && s.head.starts_with("return ")) ++n_reduce;
        if (s.head.find("cmp_gt_oq(") != std::string::npos) ++n_cmp_gt;
        if (auto L = parse_loop(s.head); L && L->unroll > 1) {
            bool fp_acc = false, scalar_acc = false;
            for (const auto& [it, init] : L->iters) {
                (void)it;
                auto di = defs.find(init);
                if (di == defs.end()) continue;
                const std::string& t = di->second.type;
                if (t == "f32" || t == "f64") scalar_acc = true;
                else if (t.find("f32") != std::string::npos || t.find("f64") != std::string::npos) fp_acc = true;
            }
            walk(s.body, [&](const Stmt& b, size_t) {
                if (auto d = parse_def(b.head); d && (d->op == "fma" || d->op == "fma_tile4") && d->lhs.starts_with("%acc")) fp_acc = true;
            });
            if (fp_acc) unrolled_fp_acc.push_back(s.head);
            else if (scalar_acc) unrolled_scalar_acc.push_back(s.head);
        }
    });
    bool fma_allowed = mode == "bounded_reassoc";
    for (const auto& e : M.ensures) fma_allowed |= e.find("fma(") != std::string::npos;
    size_t mc_fma = 0;
    for (const XInst& x : X) mc_fma += x.mnemonic.starts_with("vfmadd") || x.mnemonic.starts_with("vfmsub") || x.mnemonic.starts_with("vfnmadd");

    if (mode != "strict_ieee" && mode != "bounded_reassoc") {
        fail(R, "tier1.fp_mode", "@axiom", std::format("fp.mode '{}' is outside the Tier 1 calculus", mode));
        return;
    }
    if (n_ffma && !fma_allowed) {
        fail(R, "tier1.strict_fma_contraction", "@wave", "ffma under fp.mode(strict_ieee) but @axiom's ensures never states fma()");
    }
    if (mc_fma && !fma_allowed) {
        fail(R, "tier1.strict_fma_contraction", "machine code",
             std::format("{} vfmadd* instruction(s) contract a*b+c under strict_ieee without an fma() axiom", mc_fma));
    }
    if (mode == "strict_ieee") {
        if (n_reduce) fail(R, "tier1.strict_reassoc", "@wave", "tree reduction reassociates a sum under fp.mode(strict_ieee)");
        for (const auto& h : unrolled_fp_acc) {
            fail(R, "tier1.strict_unrolled_reduction", "@wave",
                 std::format("unroll > 1 on an fp accumulator splits the chain into reassociated partial sums: '{}'", h));
        }
        // Scalar accumulators: unrolling only replicates the body; legal iff the code keeps ONE serial chain.
        std::string serial;
        if (!unrolled_scalar_acc.empty()) {
            auto chain = scalar_serial_chain(X);
            if (!chain) {
                for (const auto& h : unrolled_scalar_acc) {
                    fail(R, "tier1.strict_unrolled_reduction", "machine code",
                         std::format("unroll > 1 on a scalar fp accumulator ('{}') must stay one serial chain: {}", h, chain.error()));
                }
            } else {
                serial = std::format("; {} unrolled scalar fp accumulator(s) kept as ONE serial chain in xmm{} (every accumulating "
                                     "vaddss / vaddsd in the machine loops writes it: no partial sums)",
                                     unrolled_scalar_acc.size(), *chain);
            }
        }
        if (R.diagnostics.empty()) {
            R.proofs.push_back(std::format("fp.mode(strict_ieee): no reassociation (0 tree reductions, 0 unrolled SIMD fp accumulators{}); "
                                           "FMA contraction {} ({} @wave ffma, {} vfmadd* in code)",
                                           serial, fma_allowed ? "only where @axiom states fma()" : "absent", n_ffma, mc_fma));
            ++R.obligations;
        }
        tier1_fold_iso(M, defs, R);
        // Stored values must be tree-isomorphic to the elementwise ensures clause.
        for (const auto& e : M.ensures) {
            if (!e.starts_with("forall(") || e.find(" == ") == std::string::npos || e.find("gamma_f32") != std::string::npos) continue;
            const size_t colon = e.find(": ");
            if (colon == std::string::npos || e.back() != ')') continue;
            const std::string body = e.substr(colon + 2, e.size() - colon - 3);
            const size_t eq = body.find(" == ");
            const std::string want_lhs = body.substr(0, eq), want_rhs = body.substr(eq + 4);
            size_t stores = 0, iso = 0;
            walk(M.wave->body, [&](const Stmt& s, size_t) {
                auto c = parse_call(s.head, true);
                if (!c) return;
                const std::string base = c->name.substr(0, c->name.find('<'));
                std::string val, region;
                if (base == "store.vec" && c->args.size() >= 3) {
                    region = c->args[0];
                    val = c->args[2];
                } else if (base == "store.masked" && c->args.size() >= 4) {
                    region = c->args[0];
                    val = c->args[3];
                } else {
                    return;
                }
                ++stores;
                if (region + "'[i]" == want_lhs && render_value(defs, M, val) == want_rhs) ++iso;
                else {
                    fail(R, "tier1.strict_tree_mismatch", s.head,
                         std::format("stored value {}'[i] = {} is not tree-isomorphic to the ensures clause {} == {}", region,
                                     render_value(defs, M, val), want_lhs, want_rhs));
                }
            });
            if (stores && iso == stores) {
                R.proofs.push_back(std::format("strict tree isomorphism: all {} stores realise exactly '{} == {}' (one IEEE rounding each)",
                                               stores, want_lhs, want_rhs));
                ++R.obligations;
            }
        }
    }
    // stream compaction units
    bool compaction = false;
    for (const auto& e : M.ensures) compaction |= e.find("stable_compact(") != std::string::npos;
    if (compaction) tier1_compaction(R);
    // predicate binding: cmp_gt_oq == vcmpps imm8 0x1E (GT_OQ: ordered, quiet, NaN -> false)
    size_t vcmp = 0, vcmp_gt = 0;
    for (const XInst& x : X) {
        if (is_vex_op(x, 1, 0, 0xC2)) {
            ++vcmp;
            vcmp_gt += x.has_imm && x.imm == 0x1E;
        }
    }
    if (vcmp && (n_cmp_gt == 0 || vcmp_gt != vcmp)) {
        fail(R, "tier1.predicate_binding", "machine code",
             std::format("{} vcmpps, {} with GT_OQ (0x1E); @wave cmp_gt_oq uses: {}", vcmp, vcmp_gt, n_cmp_gt));
    } else if (vcmp) {
        R.proofs.push_back(std::format("predicate binding: @wave cmp_gt_oq == all {} vcmpps imm8 0x1E (GT_OQ: NaN compares false)", vcmp));
        ++R.obligations;
    }
    // sum_real(...) contracts: the generic SSA must accumulate (fadd / ffma addend / reduce.add only)
    bool sum_contract = false;
    for (const auto& e : M.ensures) sum_contract |= e.find("sum_real(") != std::string::npos;
    if (sum_contract && M.wave_ssa) {
        tier1_sum_shape(M, defs, R);
        tier1_summand_iso(M, defs, R);
    }
    tier1_machine_binding(M, defs, X, R);

    if (mode == "bounded_reassoc") {
        auto gamma = find_gamma_any(M.ensures);
        // Phase 2.2: a sum_reassoc(...) contract states no rounding budget; it licenses exactly the reassociation of
        // the stated summands, which the Phase 2.2 summand / coefficient / reduction isomorphism (p22::tier1) proves
        // term-by-term, and whose concrete evaluation order the differential machine binding fixes bit-exactly.
        if (!gamma && M.phase22() && std::ranges::any_of(M.ensures, [](const std::string& e) { return e.find("sum_reassoc(") != std::string::npos; }) &&
            std::ranges::none_of(M.ensures, [](const std::string& e) { return e.find("sum_real(") != std::string::npos; })) {
            R.proofs.push_back("bounded_reassoc without gamma: every fp ensures is an exact sum_reassoc(...) term contract (checked by the Phase 2.2 summand isomorphism)");
            ++R.obligations;
            return;
        }
        if (!gamma) {
            fail(R, "tier1.gamma_missing", "@axiom",
                 "fp.mode(bounded_reassoc) requires a gamma_f32(...) (u = 2^-24) or gamma_f64(...) (u = 2^-53) error budget in ensures");
            return;
        }
        const std::string gname = gamma->fn + "(" + gamma->arg + ")";
        // The unit roundoff of the budget must be the one of the arithmetic: binary64-only computations carry
        // gamma_f64 (u = 2^-53); any binary32 rounding needs gamma_f32 (u = 2^-24): gamma_f64 would be unsound,
        // and gamma_f32 on a binary64 unit states a precision the code does not have (the contract is mistyped).
        const std::string want = M.uses_f32 ? "gamma_f32" : M.uses_f64 ? "gamma_f64" : gamma->fn;
        if (gamma->fn != want) {
            fail(R, "tier1.gamma_precision", "@axiom ensures",
                 std::format("{} budget on a unit whose fp arithmetic is {}: the error budget must be {}(...) (u = {})", gamma->fn,
                             M.uses_f32 ? "binary32" : "binary64", want, want == "gamma_f64" ? "2^-53" : "2^-24"));
            return;
        }
        const std::string_view uname = gamma->fn == "gamma_f64" ? "u = 2^-53" : "u = 2^-24";
        // The error budget must not be annihilated: no literal zero factor anywhere in a gamma ensures
        // clause (`0 * gamma_f64(..)`, `gamma_f64(..) * 0 * ..`, `* 0.0`).
        for (const std::string& full : M.ensures) {
            if (full.find("gamma_f") == std::string::npos) continue;
            // the depth argument D of gamma_fNN(D) is checked by the depth calculus, not here: blank it out
            std::string e = full;
            for (size_t g = e.find("gamma_f"); g != std::string::npos; g = e.find("gamma_f", g + 1)) {
                const size_t open = e.find('(', g);
                if (open == std::string::npos) break;
                int depth = 0;
                for (size_t k = open; k < e.size(); ++k) {
                    if (e[k] == '(') ++depth;
                    if (e[k] == ')' && --depth == 0) {
                        for (size_t z = open + 1; z < k; ++z) e[z] = 'D';
                        break;
                    }
                }
            }
            for (size_t i = 0; i < e.size(); ++i) {
                if (!std::isdigit(static_cast<unsigned char>(e[i])) || (i > 0 && (std::isalnum(static_cast<unsigned char>(e[i - 1])) ||
                                                                                  e[i - 1] == '_' || e[i - 1] == '.'))) {
                    continue;
                }
                size_t j = i;
                bool zero = true;
                while (j < e.size() && (std::isdigit(static_cast<unsigned char>(e[j])) || e[j] == '.')) {
                    if (e[j] != '0' && e[j] != '.') zero = false;
                    ++j;
                }
                if (j < e.size() && (std::isalpha(static_cast<unsigned char>(e[j])) || e[j] == '_')) zero = false;  // e.g. 0x.., 2^..
                size_t b = i;
                while (b > 0 && e[b - 1] == ' ') --b;
                size_t f = j;
                while (f < e.size() && e[f] == ' ') ++f;
                const bool factor = (b > 0 && e[b - 1] == '*') || (f < e.size() && e[f] == '*');
                if (zero && factor && !(j + 1 < e.size() && e[j] == '.' && e[j + 1] == '.')) {
                    fail(R, "tier1.gamma_zero_factor", "@axiom ensures",
                         std::format("'{}': a literal zero factor annihilates the {} error budget", full, gamma->fn));
                    return;
                }
                i = j;
            }
        }
        // W in the budget is the @wave pipe<W=..> width of THIS unit (v<4,f64>: 4, v<8,f32>: 8).
        int64_t wv = 8;
        if (M.wave) {
            const std::string& hd = M.wave->header;
            if (const size_t wp = hd.find("<W="); wp != std::string::npos) {
                int64_t v = 0;
                size_t k = wp + 3;
                while (k < hd.size() && std::isdigit(static_cast<unsigned char>(hd[k]))) v = v * 10 + (hd[k++] - '0');
                if (v > 0 && v <= 64 && k < hd.size() && (hd[k] == '>' || hd[k] == ',')) wv = v;
            }
        }
        auto gex = parse_ex(gamma->arg);
        if (!gex) {
            fail(R, "tier1.gamma_unparsable", "@axiom", std::format("cannot parse {}", gname));
            return;
        }
        bool row_mode = false;
        for (const auto& e : M.ensures) row_mode |= e.starts_with("forall(") && e.find("row_len(") != std::string::npos;
        DepthInterp DI(M, row_mode);
        const std::string var = row_mode ? "L = row_len(r)" : M.trip_name();
        auto d_ax = [&](int64_t n) {
            IntEnv env{{"W", wv}, {M.trip_name(), n}, {"N", n}, {"row_len", n}};
            return eval_int(*gex, env);
        };
        auto exceeded = [&](int64_t n, int64_t w, int64_t a) {
            fail(R, "tier1.gamma_budget_exceeded", "@axiom ensures",
                 std::format("D_wave({}={}) = {} roundings > D_axiom = {} = {}: @axiom promises an impossibly tight bound", var,
                             n, w, gname, a));
        };
        // The budget must be quasi-affine in the size (no min / max caps, comparisons, size-dependent
        // products or divisors): only then is D_axiom exactly affine on every residue class.
        const QuasiAffine qa = quasi_affine(*gex, {M.trip_name(), "N", "row_len"}, IntEnv{{"W", wv}});
        // common period of every divisor (loop steps x unroll, nested ceil_div / mod / align_down divisors)
        auto first = DI.run(0);
        if (!first) {
            fail(R, "tier1.depth_interp", "@wave", DI.error());
            return;
        }
        std::vector<int64_t> divs = DI.periods;
        divs.push_back(wv);
        collect_divisors(*gex, IntEnv{{"W", wv}}, divs);
        if (qa.ok) divs.push_back(qa.period);
        int64_t q = 1;
        for (int64_t d : divs) {
            if (d <= 0 || d > 16384) {
                q = INT64_MAX;
                break;
            }
            q = std::lcm(q, d);
            if (q > 16384) break;
        }
        if (q > 16384) {
            fail(R, "tier1.period", "@wave", std::format("common period {} exceeds the exhaustive residue bound", q));
            return;
        }
        // (1) the window: every residue r < q at t = 0..3 (catches small-size violations first)
        std::vector<std::array<int64_t, 4>> win_w(static_cast<size_t>(q)), win_a(static_cast<size_t>(q));
        int64_t min_slack = INT64_MAX, dw_inc = 0, da_inc = 0;
        for (int64_t r = 0; r < q; ++r) {
            auto& w = win_w[size_t(r)];
            auto& a = win_a[size_t(r)];
            for (int t = 0; t < 4; ++t) {
                const int64_t n = r + t * q;
                auto dw = DI.run(n);
                auto da = d_ax(n);
                if (!dw || !da) {
                    fail(R, "tier1.depth_interp", "@wave", dw ? std::format("{} not evaluable at {}={}", gname, var, n) : DI.error());
                    return;
                }
                w[size_t(t)] = *dw;
                a[size_t(t)] = *da;
                // Higham's gamma_k = k u / (1 - k u) needs k u < 1 (positive denominator): k < 2^53 (f64) / 2^24 (f32).
                const int64_t kmax = gamma->fn == "gamma_f64" ? (int64_t(1) << 53) : (int64_t(1) << 24);
                if (a[size_t(t)] >= kmax) {
                    fail(R, "tier1.gamma_denominator", "@axiom ensures",
                         std::format("{} at {}={} has depth {} >= {}: k u >= 1, the Higham bound gamma_k = k u / (1 - k u) is undefined",
                                     gname, var, n, a[size_t(t)], kmax));
                    return;
                }
                if (w[size_t(t)] > a[size_t(t)]) {
                    exceeded(n, w[size_t(t)], a[size_t(t)]);
                    return;
                }
                min_slack = std::min(min_slack, a[size_t(t)] - w[size_t(t)]);
            }
        }
        // Largest in-contract size: row_len <= 2^32 - 1 (sealed CSR, u32 row pointers); N as bounded by
        // req proof.size (u64_max / 4 for the dense units), at most 2^62 (int64 depth arithmetic).
        int64_t top = int64_t(1) << 62;
        if (row_mode) top = 0xFFFFFFFFll;
        else if (auto cap = trip_cap(M); cap && *cap < uint64_t(top)) top = int64_t(*cap);
        // (2) far beyond the window: concrete large sizes, each a potential counterexample
        //     (a budget that saturates after a few periods is caught here with a witness).
        static constexpr int64_t kProbe[] = {4096, 65536, 1000000, int64_t(1) << 20, int64_t(1) << 24, int64_t(1) << 32, int64_t(1) << 40};
        for (const int64_t n : kProbe) {
            if (n > top) continue;
            auto dw = DI.run(n);
            auto da = d_ax(n);
            if (!dw) {
                fail(R, "tier1.depth_interp", "@wave", DI.error());
                return;
            }
            if (!da) {
                fail(R, "tier1.gamma_nonaffine", "@axiom ensures", std::format("{} is not evaluable at {}={}", gname, var, n));
                return;
            }
            if (*dw > *da) {
                exceeded(n, *dw, *da);
                return;
            }
        }
        if (!qa.ok) {
            fail(R, "tier1.gamma_nonaffine", "@axiom ensures",
                 std::format("{} is outside the quasi-affine budget fragment ({}): D_wave <= D_axiom cannot be proven for "
                             "all {}",
                             gname, qa.why, var));
            return;
        }
        // (3) per residue class: D_axiom is exactly affine in t (quasi-affine, period | q). D_wave must
        //     be the same affine function of t at t = 0..3, far out (t = 2^10, 2^16, 2^24) and at the
        //     top of the contract range (the last two n <= top of the class), with slope <= D_axiom's.
        //     The depth calculus composes max, + and T*delta with T = max(0, affine(t)) per class, so
        //     D_wave is convex piecewise-linear in t: its slopes never decrease, so slope s on [0, 3]
        //     and slope s again at the top make it affine on the WHOLE in-contract range, and then
        //     D_axiom - D_wave is affine with value >= 0 at t = 0 and slope >= 0.
        for (int64_t r = 0; r < q; ++r) {
            const auto& w = win_w[size_t(r)];
            const auto& a = win_a[size_t(r)];
            const int64_t iw = w[1] - w[0], ia = a[1] - a[0];
            if (w[2] - w[1] != iw || w[3] - w[2] != iw || a[2] - a[1] != ia || a[3] - a[2] != ia) {
                fail(R, "tier1.depth_not_periodic", "@wave", std::format("rounding depth is not affine-periodic with period {} at residue {}", q, r));
                return;
            }
            if (iw > ia) {
                fail(R, "tier1.gamma_slope", "@axiom ensures",
                     std::format("D_wave grows by {} per {} elements but {} only by {}: violated for large {}", iw, q, gname, ia, var));
                return;
            }
            const int64_t t_top = (top - r) / q;
            const int64_t far_t[] = {int64_t(1) << 10, (int64_t(1) << 10) + 1, int64_t(1) << 16, (int64_t(1) << 16) + 1,
                                     int64_t(1) << 24, (int64_t(1) << 24) + 1, t_top - 1, t_top};
            for (const int64_t t : far_t) {
                if (t < 4 || t > t_top) continue;
                const int64_t n = r + t * q;
                auto dw = DI.run(n);
                auto da = d_ax(n);
                if (!dw || !da) {
                    fail(R, "tier1.depth_interp", "@wave",
                         dw ? std::format("{} not evaluable at {}={}", gname, var, n) : DI.error());
                    return;
                }
                if (*dw > *da) {
                    exceeded(n, *dw, *da);
                    return;
                }
                if (*dw != w[0] + t * iw) {
                    fail(R, "tier1.depth_not_periodic", "@wave",
                         std::format("D_wave({}={}) = {} but the affine law of residue {} mod {} predicts {}: the rounding depth grows "
                                     "non-linearly",
                                     var, n, *dw, r, q, w[0] + t * iw));
                    return;
                }
                if (*da != a[0] + t * ia) {
                    fail(R, "tier1.gamma_nonaffine", "@axiom ensures",
                         std::format("{} at {}={} is {} but its affine law predicts {}", gname, var, n, *da, a[0] + t * ia));
                    return;
                }
            }
            dw_inc = iw;
            da_inc = ia;
        }
        auto dw = [&](int64_t n) { return DI.run(n).value_or(-1); };
        R.proofs.push_back(std::format(
            "fp.mode(bounded_reassoc): Higham depth over the SSA DAG, D_wave({0}) <= D_axiom = {1} ({12}) for ALL {0}: gamma budget "
            "quasi-affine (exactly affine per residue class, period {9}); exhaustive over {2} residues x 4 periods + t = 2^10, 2^16, "
            "2^24 (+1) + the top two sizes <= {11} per residue (period {2}), D_wave +{3} vs D_axiom +{4} per period (affine on the "
            "whole contract range by convexity); samples D_wave(0)={5} D_wave(1000)={6} D_wave(4096)={7} D_wave(2^20)={10}, min slack {8}",
            var, gname, q, dw_inc, da_inc, dw(0), dw(1000), dw(4096), min_slack, qa.period, dw(int64_t(1) << 20), top, uname));
        ++R.obligations;
    }
}


// =====================================================================================
// TIER 2 -- bit-precise obligations on the built-in AIG + CDCL core
// =====================================================================================
struct Tier2 {
    const UnitModel& M;
    std::span<const XInst> X;
    TierReport& R;
    uint64_t sat_calls = 0, conflicts = 0, decisions = 0, propagations = 0, structural = 0;
    size_t affine_proven = 0, affine_deferred = 0;
    std::vector<std::string> deferred_notes{};

    void record(const bv::ProofResult& pr, const std::string& what) { record_as(pr, what, "tier2.counterexample"); }

    // Goals already refuted on the prove_affine solver. The AIG is structurally hashed, so the same
    // claim under the same assumptions is the same goal literal (assumptions AND NOT claim) and is
    // not re-solved (e.g. load.vec(col_idx, %k) / load.vec(val, %k) / proof.affine_bounds(%k + 7 < NNZ)).
    std::map<bv::ALit, bool> memo_{};
    bool prove_memo(bv::BvSolver& s, const std::vector<bv::ALit>& assumptions, bv::ALit claim, const std::string& what, const char* code) {
        bv::ALit assumed = bv::kTrue;
        for (bv::ALit a : assumptions) assumed = s.g.and_(assumed, a);
        const bv::ALit goal = s.g.and_(assumed, bv::a_not(claim));
        if (auto it = memo_.find(goal); it != memo_.end() && it->second) {
            R.proofs.push_back(std::format("{}  [UNSAT: identical AIG goal already refuted]", what));
            ++R.obligations;
            return true;
        }
        s.clear_assumptions();
        for (bv::ALit a : assumptions) s.assume(a);
        const bool ok = record_as(s.prove(claim), what, code);
        memo_[goal] = ok;
        return ok;
    }
    bool record_as(const bv::ProofResult& pr, const std::string& what, const char* code) {
        ++sat_calls;
        conflicts += pr.sat.conflicts;
        decisions += pr.sat.decisions;
        propagations += pr.sat.propagations;
        structural += pr.structural ? 1 : 0;
        if (pr.proven) {
            R.proofs.push_back(std::format("{}  [{}; {} CNF vars, {} clauses, {} conflicts, {:.0f} us]", what, pr.structural ? "UNSAT by AIG strash" : "UNSAT",
                                           pr.cnf_vars, pr.cnf_clauses, pr.sat.conflicts, pr.elapsed_us));
            ++R.obligations;
            return true;
        }
        std::string cex;
        for (const auto& [k, v] : pr.counterexample) cex += std::format(" {}={}", k, v);
        fail(R, code, what, std::format("{}:{}", pr.verdict(), cex.empty() ? " (no model)" : cex));
        return false;
    }

    // ---- shift / mask immediates actually present in the code ------------------------
    // Only immediates applied at an operand width that preserves the trip variable bind a
    // partition term: a 32-bit `shr r32, k` of a u64 trip count computes (N mod 2^32) >> k and
    // a 32-bit `and r32, -8` clears the high word (both wrong once N >= 2^32), so for a u64 N
    // shifts must be 64-bit (REX.W = 1) and masks are recorded with their effective 64-bit
    // value (sign-extended at 64 bits, zero-extended at 32 bits; 8/16-bit forms keep the
    // upper bits and mask nothing). 32-bit forms bind only when req proof.size bounds N to u32.
    std::set<int64_t> shr_imms{}, and_imms{}, test_imms{};
    std::vector<std::string> narrow_notes{};
    bool trip_fits_u32() const {
        for (const std::string& req : M.size_reqs) {
            auto e = parse_ex(req);
            if (!e || e->k != Ex::K::Bin || (e->name != "<=" && e->name != "<") || e->kids[0].k != Ex::K::Sym ||
                e->kids[0].name != M.trip_name()) {
                continue;
            }
            const Ex& b = e->kids[1];
            if (b.k == Ex::K::Sym && b.name == "u32_max") return true;
            if (b.k == Ex::K::Num && b.num <= 0xFFFFFFFFull) return true;
        }
        return false;
    }
    void scan_code() {
        const bool n32 = trip_fits_u32();
        for (const XInst& x : X) {
            const bool wide = x.opsize == 64 || (n32 && x.opsize == 32);
            if (is_shift(x) && x.digit == 5 && x.has_imm && !x.mem) {
                if (wide) shr_imms.insert(x.imm & 63);
                else narrow_notes.push_back(std::format("pc=0x{:04x} {}-bit shr by {}", x.offset, x.opsize, x.imm & 31));
            }
            if (alu_kind(x) == 4 && x.has_imm && !x.mem && (x.opsize == 64 || x.opsize == 32)) {
                const uint64_t m = x.opsize == 64 ? uint64_t(x.imm) : uint64_t(x.imm) & 0xFFFFFFFFull;
                and_imms.insert(int64_t(m));
            }
            if (is_test(x) && x.has_imm) test_imms.insert(x.imm);
        }
    }

    // ---- (1) loop index partition identities ----------------------------------------
    std::vector<std::vector<uint64_t>> chains{};  // block sizes, descending powers of two
    void collect_chains() {
        std::map<std::string, Def, std::less<>> defs;
        std::vector<uint64_t> tmpl;
        const std::string N = M.trip_name();
        for (const Stmt& s : M.wave->body) {
            if (auto d = parse_def(s.head); d && !d->op.empty()) defs[d->lhs] = *d;
            auto L = parse_loop(s.head);
            if (L && L->generic) {
                auto ub = defs.find(L->ub);
                auto step = tcb_detail::parse_uint(L->step);
                if (L->lb == "0" && L->ub == N && step && *step == 1 && L->unroll > 1 && is_pow2(L->unroll)) {
                    // Phase 2.1 scalar loops: wave.for %i = 0 to N step 1 unroll(U) -> U-blocks + (N mod U) singles
                    chains.push_back({L->unroll, 1});
                } else if (L->lb == "0" && ub != defs.end() && ub->second.op == "idx.align_down" && ub->second.args.size() == 2 &&
                    ub->second.args[0] == N && step && is_pow2(*step) && tcb_detail::parse_uint(ub->second.args[1]) == step) {
                    std::vector<uint64_t> c;
                    if (L->unroll > 1) c.push_back(*step * L->unroll);
                    c.push_back(*step);
                    chains.push_back(c);
                }
            } else if (L && !L->while_form) {
                IntEnv env{{"W", 8}};
                auto st = parse_ex(L->step);
                auto sv = st ? eval_int(*st, env) : std::nullopt;
                if (sv && is_pow2(uint64_t(*sv)) && L->ub.starts_with("align_down(" + N + ", ")) tmpl.push_back(uint64_t(*sv));
            } else if (s.head.starts_with("wave.if(" + N + " mod (")) {
                // wave.if(N mod (2*W) >= W): one more W block
                const size_t ge = s.head.find(">= ");
                auto e = ge == std::string::npos ? std::nullopt : parse_ex(std::string_view(s.head).substr(ge + 3, s.head.size() - ge - 4));
                auto v = e ? eval_int(*e, IntEnv{{"W", 8}}) : std::nullopt;
                if (v && is_pow2(uint64_t(*v))) tmpl.push_back(uint64_t(*v));
            }
        }
        if (!tmpl.empty()) chains.push_back(tmpl);
    }

    void prove_partition(const std::vector<uint64_t>& c) {
        for (size_t k = 1; k < c.size(); ++k) {
            if (c[k] >= c[k - 1] || c[k - 1] % c[k] != 0) {
                fail(R, "tier2.partition_shape", "@wave", "loop block sizes are not a descending divisor chain");
                return;
            }
        }
        bv::BvSolver s;
        const bv::BV n = s.var(M.trip_name(), 64);
        bv::BV sum = s.mul_const(s.lshr(n, log2u(c[0])), c[0]);
        std::string text = std::format("({} >> {})*{}", M.trip_name(), log2u(c[0]), c[0]);
        bool bound = shr_imms.count(int64_t(log2u(c[0]))) != 0;
        for (size_t k = 1; k < c.size(); ++k) {
            const uint64_t mask = c[k - 1] / c[k] - 1;
            sum = s.add(sum, s.mul_const(s.and_(s.lshr(n, log2u(c[k])), bv::BvSolver::constant(mask, 64)), c[k]));
            text += std::format(" + (({} >> {}) & {})*{}", M.trip_name(), log2u(c[k]), mask, c[k]);
            bound &= and_imms.count(int64_t(mask)) || test_imms.count(int64_t(c[k])) || mask == 0;
        }
        const uint64_t tail = c.back() - 1;
        if (tail != 0) {  // a step-1 chain ends in single elements: no sub-step tail
            sum = s.add(sum, s.and_(n, bv::BvSolver::constant(tail, 64)));
            text += std::format(" + ({} & {})", M.trip_name(), tail);
            bound &= and_imms.count(int64_t(tail)) || and_imms.count(-int64_t(c.back()));
        }
        text += std::format(" == {}", M.trip_name());
        if (!bound) {
            std::string narrow;
            for (const auto& note : narrow_notes) narrow += (narrow.empty() ? "; narrow (non-binding) shifts: " : ", ") + note;
            fail(R, "tier2.partition_unbound", "machine code",
                 std::format("the code lacks the full-width shift/mask immediates of the decomposition {} over u64 {}{}", text,
                             M.trip_name(), narrow));
        }
        record(bv::bv_prove_equal(s, sum, n, text), std::format("partition {} for all 2^64 {} (code-bound: shr/and/test immediates)", text, M.trip_name()));
        if (tail == 0) return;
        // tail remainder is a valid lane count
        bv::BvSolver t;
        const bv::BV n2 = t.var(M.trip_name(), 64);
        record(t.prove(t.ult(t.and_(n2, bv::BvSolver::constant(tail, 64)), bv::BvSolver::constant(c.back(), 64))),
               std::format("tail remainder ({} & {}) < {}", M.trip_name(), tail, c.back()));
    }

    // CSR row decomposition: k_b + align_down(len, 8) + rem(len, 8) == k_e (u32 row pointers, sealed monotone)
    void prove_csr_rows() {
        bool csr = false;
        walk(M.wave->body, [&](const Stmt& st, size_t) {
            if (auto d = parse_def(st.head); d && d->op == "isub") csr = true;
        });
        if (!csr) return;
        bv::BvSolver s;
        const bv::BV kb = s.var("row_ptr[r]", 64), ke = s.var("row_ptr[r+1]", 64);
        const bv::BV u32max = bv::BvSolver::constant(0xFFFFFFFFull, 64);
        s.assume(s.ule(kb, ke));
        s.assume(s.ule(ke, u32max));
        const bv::BV len = s.sub(ke, kb);
        const bv::BV len8 = s.and_(len, bv::BvSolver::constant(~uint64_t(7), 64));
        const bv::BV rem = s.and_(len, bv::BvSolver::constant(7, 64));
        record(s.prove(s.eq(s.add(s.add(kb, len8), rem), ke)),
               "CSR row partition row_ptr[r] + align_down(len, 8) + (len & 7) == row_ptr[r+1] (len = row_ptr[r+1] - row_ptr[r], sealed 0 <= row_ptr[r] <= row_ptr[r+1] < 2^32)");
        record(s.prove(s.ult(rem, bv::BvSolver::constant(8, 64))), "CSR tail k_rem = len & 7 < 8 (one masked vpmaskmovd/vgatherdps block)");
        // the code computes the inner trip count as ((kb + len8) - kb) >> 3 with a jbe guard: equal to len >> 3
        const bv::BV k8 = s.add(kb, len8);
        record(s.prove(s.eq(s.lshr(s.sub(k8, kb), 3), s.lshr(len, 3))),
               "CSR inner trip count ((k_b + len8) - k_b) >> 3 == len >> 3 (no wrap for sealed u32 row pointers)");
    }

    // ---- (2) affine_bounds witnesses ------------------------------------------------
    struct Scope {
        std::map<std::string, bv::BV, std::less<>> env;
        std::vector<bv::ALit> assumptions;
        std::set<std::string, std::less<>> opaque;   // loop-carried template counters without an invariant
        std::set<std::string, std::less<>> defined;  // every SSA name in scope (any type)
    };

    // SSA names (%x) mentioned by a witness / expression text.
    static std::vector<std::string> ssa_refs(std::string_view text) {
        std::vector<std::string> out;
        for (size_t i = 0; i < text.size(); ++i) {
            if (text[i] != '%') continue;
            size_t j = i + 1;
            while (j < text.size() && ((text[j] >= 'a' && text[j] <= 'z') || (text[j] >= 'A' && text[j] <= 'Z') ||
                                       (text[j] >= '0' && text[j] <= '9') || text[j] == '_')) {
                ++j;
            }
            if (j > i + 1) out.emplace_back(text.substr(i, j - i));
            i = j - 1;
        }
        return out;
    }
    // A witness that names an SSA value which is not defined in its scope proves nothing about the
    // code: it is a hard failure (never a deferral to the TCB).
    bool witness_defined(std::string_view text, const std::set<std::string, std::less<>>& defined, const std::string& where,
                         const char* code = "tier2.affine_undefined") {
        for (const std::string& n : ssa_refs(text)) {
            if (!defined.contains(n)) {
                fail(R, code, where,
                     std::format("'{}' names '{}', which is not defined in its scope: an undefined witness cannot be discharged", text, n));
                return false;
            }
        }
        return true;
    }
    // "%acc[0..3]" defines %acc[0..3] and the template family %acc
    static void add_defined(std::set<std::string, std::less<>>& defined, std::string_view lhs) {
        defined.emplace(lhs);
        if (const size_t lb = lhs.find('['); lb != std::string_view::npos) defined.emplace(lhs.substr(0, lb));
    }

    // Exact u64 value of a closed size expression (numerals, u64_max, u32_max, + - * / mod without wrap), or nullopt.
    static std::optional<uint64_t> const_u64(const Ex& e) {
        if (e.k == Ex::K::Num) return uint64_t(e.num);
        if (e.k == Ex::K::Sym) {
            if (e.name == "u64_max") return ~uint64_t(0);
            if (e.name == "u32_max") return uint64_t(0xFFFFFFFFull);
            return std::nullopt;
        }
        if (e.k != Ex::K::Bin) return std::nullopt;
        const auto a = const_u64(e.kids[0]), b = const_u64(e.kids[1]);
        if (!a || !b) return std::nullopt;
        if (e.name == "+" && *a <= ~uint64_t(0) - *b) return *a + *b;
        if (e.name == "-" && *a >= *b) return *a - *b;
        if (e.name == "*" && (*b == 0 || *a <= ~uint64_t(0) / *b)) return *a * *b;
        if (e.name == "/" && *b != 0) return *a / *b;
        if (e.name == "mod" && *b != 0) return *a % *b;
        return std::nullopt;
    }
    std::optional<bv::BV> bv_eval(bv::BvSolver& s, const Ex& e, Scope& sc, std::string& why) {
        auto c64 = [](uint64_t v) { return bv::BvSolver::constant(v, 64); };
        switch (e.k) {
            case Ex::K::Num: return c64(e.num);
            case Ex::K::Sym: {
                if (e.name == "W") return c64(8);
                if (sc.opaque.count(e.name)) {
                    why = std::format("'{}' is a loop-carried counter without an invariant in this scope", e.name);
                    return std::nullopt;
                }
                if (auto it = sc.env.find(e.name); it != sc.env.end()) return it->second;
                if (e.name == "u64_max") return c64(~uint64_t(0));
                if (e.name == "u32_max") return c64(0xFFFFFFFFull);
                if (!e.name.empty() && e.name[0] != '%' && M.param_index(e.name) < 0) {
                    // free size symbol (e.g. NNZ): fresh u32-bounded variable
                    bv::BV v = s.var(e.name, 64);
                    sc.env[e.name] = v;
                    sc.assumptions.push_back(s.ule(v, c64(0xFFFFFFFFull)));
                    return v;
                }
                if (!e.name.empty() && e.name[0] == '%') {
                    nonindex_ = true;  // defined (checked first) but not a u64 index value
                    why = std::format("'{}' is not a u64 index value in this scope", e.name);
                    return std::nullopt;
                }
                why = std::format("unknown symbol '{}'", e.name);
                return std::nullopt;
            }
            case Ex::K::Neg: {
                auto a = bv_eval(s, e.kids[0], sc, why);
                if (!a) return std::nullopt;
                return s.neg(*a);
            }
            case Ex::K::Bin: {
                // closed constants (u64_max / 12, u64_max / 16, ...): folded exactly in u64, any divisor
                if (auto k = const_u64(e)) return c64(*k);
                auto a = bv_eval(s, e.kids[0], sc, why);
                auto b = bv_eval(s, e.kids[1], sc, why);
                if (!a || !b) return std::nullopt;
                if (e.name == "+") return s.add(*a, *b);
                if (e.name == "-") return s.sub(*a, *b);
                if (e.name == "*") return s.mul(*a, *b);
                auto kc = eval_int(e.kids[1], IntEnv{{"W", 8}});
                if ((e.name == "/" || e.name == "mod") && kc && *kc > 0 && is_pow2(uint64_t(*kc))) {
                    return e.name == "/" ? s.lshr(*a, log2u(uint64_t(*kc))) : s.and_(*a, c64(uint64_t(*kc) - 1));
                }
                why = std::format("operator '{}' outside the QF_BV fragment", e.name);
                return std::nullopt;
            }
            case Ex::K::Call: {
                if (e.name == "align_down" && e.kids.size() == 2) {
                    auto a = bv_eval(s, e.kids[0], sc, why);
                    auto kc = eval_int(e.kids[1], IntEnv{{"W", 8}});
                    if (a && kc && *kc > 0 && is_pow2(uint64_t(*kc))) return s.and_(*a, c64(~(uint64_t(*kc) - 1)));
                }
                if (e.name == "row_len" || e.name == "len") {
                    // CSR row length row_ptr[r+1] - row_ptr[r], bound where the row loop computes it
                    if (auto it = sc.env.find("row_len()"); it != sc.env.end()) return it->second;
                }
                why = std::format("call '{}' outside the QF_BV fragment", e.name);
                return std::nullopt;
            }
        }
        return std::nullopt;
    }

    std::optional<bv::ALit> bv_cond(bv::BvSolver& s, const Ex& e, Scope& sc, std::string& why) {
        if (e.k != Ex::K::Bin) {
            why = "not a comparison";
            return std::nullopt;
        }
        auto a = bv_eval(s, e.kids[0], sc, why);
        auto b = bv_eval(s, e.kids[1], sc, why);
        if (!a || !b) return std::nullopt;
        if (e.name == "<") return s.ult(*a, *b);
        if (e.name == "<=") return s.ule(*a, *b);
        if (e.name == ">") return s.ugt(*a, *b);
        if (e.name == ">=") return s.uge(*a, *b);
        if (e.name == "==") return s.eq(*a, *b);
        why = "not a comparison";
        return std::nullopt;
    }

    // lane-mask definitions: %m -> (bound expression text) for mask.lt_u32(%io, %rem) / lane_lt(iota<W>, X) /
    // mask.lt_u64(%io4, %rem) (Phase 2.1: 4 qword lanes), and the lane count of each mask
    std::map<std::string, std::string, std::less<>> lane_masks{};
    std::map<std::string, uint64_t, std::less<>> mask_lanes{};
    uint64_t lanes_of(std::string_view m) const {
        auto it = mask_lanes.find(m);
        return it == mask_lanes.end() ? 8 : it->second;
    }
    bool nonindex_ = false;  // set by bv_eval: a defined SSA value that is not a u64 index

    void prove_witness(bv::BvSolver& s, Scope& sc, const std::string& text, const std::string& where) {
        std::string why;
        if (!witness_defined(text, sc.defined, where)) return;
        auto e = parse_ex(text);
        if (!e) {
            ++affine_deferred;
            deferred_notes.push_back(std::format("{} (unparsable)", text));
            return;
        }
        nonindex_ = false;
        const auto deferred = [&](const std::string& reason) {
            if (nonindex_) {
                fail(R, "tier2.affine_undefined", where, std::format("witness '{}': {}", text, reason));
                return;
            }
            ++affine_deferred;
            deferred_notes.push_back(std::format("{} ({})", text, reason));
        };
        Scope local = sc;
        // masked(%m, E) < B : for every lane l < 8 with l < rem(%m): E[lane := l] < B
        if (e->k == Ex::K::Bin && e->kids[0].k == Ex::K::Call && e->kids[0].name == "masked" && e->kids[0].kids.size() == 2) {
            const Ex& mref = e->kids[0].kids[0];
            auto lm = lane_masks.find(mref.name);
            if (mref.k != Ex::K::Sym || lm == lane_masks.end()) {
                ++affine_deferred;
                deferred_notes.push_back(std::format("{} (mask '{}' is not a lane_lt/mask.lt_u32 tail mask)", text, mref.name));
                return;
            }
            auto remx = parse_ex(lm->second);
            auto rem = remx ? bv_eval(s, *remx, local, why) : std::nullopt;
            if (!rem) {
                deferred(why);
                return;
            }
            const bv::BV lane = lane_var(s);
            local.env["lane"] = lane;
            local.assumptions.push_back(s.ult(lane, bv::BvSolver::constant(lanes_of(mref.name), 64)));
            local.assumptions.push_back(s.ult(lane, *rem));
            Ex cmp = *e;
            cmp.kids[0] = e->kids[0].kids[1];
            auto c = bv_cond(s, cmp, local, why);
            if (!c) {
                deferred(why);
                return;
            }
            ++affine_proven;
            prove_memo(s, local.assumptions, *c, std::format("affine witness {}  @ {}", text, where), "tier2.counterexample");
            return;
        }
        auto c = bv_cond(s, *e, local, why);
        if (!c) {
            deferred(why);
            return;
        }
        ++affine_proven;
        prove_memo(s, local.assumptions, *c, std::format("affine witness {}  @ {}", text, where), "tier2.counterexample");
    }
    // One universally quantified lane variable per solver: masked witnesses and masked accesses
    // over the same mask then build identical goals.
    std::optional<bv::BV> lane_{};
    const bv::BV& lane_var(bv::BvSolver& s) {
        if (!lane_) lane_ = s.var("lane", 64);
        return *lane_;
    }

    std::map<std::string, uint64_t, std::less<>> iv_align{};  // induction variable -> power of two its final value is a multiple of

    static std::set<std::string, std::less<>> reassigned_in(const std::vector<Stmt>& body) {
        std::set<std::string, std::less<>> out;
        walk(body, [&](const Stmt& b, size_t) {
            if (auto d = parse_def(b.head); d && d->type.empty()) out.insert(d->lhs);
        });
        return out;
    }

    // ---- (2b) termination witnesses -------------------------------------------------
    // proof.terminates(steps = E) must bound the loop's actual trip count
    //   T = (lb < ub) ? ceil((ub - lb) / step) : 0
    // for every value of the free variables under the scope's assumptions (QF_BV). A witness
    // that undercounts the loop (e.g. steps = 1 for an N/8-trip loop) is a hard failure.
    size_t terminates_proven = 0, terminates_deferred = 0;
    // A termination witness this tier cannot discharge: its shape and definedness are still checked.
    void terminates_note(const std::string& h, const std::set<std::string, std::less<>>& defined, const std::string& where, std::string_view why) {
        if (h.size() < 18 || h.back() != ')') {
            fail(R, "tier2.terminates_witness", where, std::format("'{}' is not proof.terminates(steps = <bound>)", h));
            return;
        }
        const std::string arg(trim(std::string_view(h).substr(17, h.size() - 18)));
        if (!arg.starts_with("steps = ")) {
            fail(R, "tier2.terminates_witness", where, std::format("'{}' does not state steps = <bound>", h));
            return;
        }
        if (!witness_defined(arg.substr(8), defined, where, "tier2.terminates_witness")) return;
        ++terminates_deferred;
        deferred_notes.push_back(std::format("{} ({})", h, why));
    }
    void terminates_deferral(const Stmt& loop, const std::set<std::string, std::less<>>& defined, const std::string& where, std::string_view why) {
        for (const Stmt& b : loop.body) {
            if (b.head.starts_with("proof.terminates(")) terminates_note(b.head, defined, where, why);
        }
    }
    void check_terminates(bv::BvSolver& s, const Stmt& loop, const LoopHdr& L, const Scope& in, const bv::BV& lb, const bv::BV& ub,
                          uint64_t step, const std::string& where) {
        auto c64 = [](uint64_t v) { return bv::BvSolver::constant(v, 64); };
        for (const Stmt& b : loop.body) {
            const std::string& h = b.head;
            if (!h.starts_with("proof.terminates(")) continue;
            if (h.back() != ')') {
                terminates_note(h, in.defined, where, "");
                continue;
            }
            const std::string arg(trim(std::string_view(h).substr(17, h.size() - 18)));
            if (!arg.starts_with("steps = ")) {
                fail(R, "tier2.terminates_witness", where, std::format("'{}' does not state steps = <bound>", h));
                continue;
            }
            const std::string text = arg.substr(8);
            if (!witness_defined(text, in.defined, where, "tier2.terminates_witness")) continue;
            Scope local = in;
            std::string why;
            nonindex_ = false;
            auto e = parse_ex(text);
            auto bound = e ? bv_eval(s, *e, local, why) : std::nullopt;
            if (!bound) {
                if (nonindex_) {
                    fail(R, "tier2.terminates_witness", where, std::format("proof.terminates(steps = {}): {}", text, why));
                    continue;
                }
                ++terminates_deferred;
                deferred_notes.push_back(std::format("proof.terminates(steps = {}) ({})", text, e ? why : "unparsable"));
                continue;
            }
            const unsigned sh = log2u(step);
            const bv::BV diff = s.sub(ub, lb);
            const bv::BV up = s.ite(s.eq(s.and_(diff, c64(step - 1)), c64(0)), c64(0), c64(1));
            const bv::BV trips = s.ite(s.ult(lb, ub), s.add(s.lshr(diff, sh), up), c64(0));
            s.clear_assumptions();
            for (auto a : local.assumptions) s.assume(a);
            const std::string what = std::format("termination witness steps = {} >= trip count ceil(({} - {}) / {}) for all inputs @ {}", text,
                                                 L.ub, L.generic ? L.lb : (L.lb == L.iv ? L.iv + ".entry" : L.lb), step, where);
            if (record_as(s.prove(s.ule(trips, *bound)), what, "tier2.terminates_witness")) ++terminates_proven;
        }
    }

    // ---- (2c) access obligations derived from the @wave memory operations -----------
    // Every memory operation of a generic (wave_ssa) unit is checked against the extent of
    // its region, independently of the proof.affine_bounds witnesses (which need not describe
    // the access at all):
    //   load/store.scalar(R, I)        I < len(R)
    //   load/store.vec<W>(R, I, ..)    I + W - 1 < len(R), without wrap
    //   load/store.masked<W>(R, I, m)  I + l < len(R) for every active lane l (l < rem for a tail
    //                                  mask, every lane otherwise), without wrap
    // gather<W>(X, idx, m) is bound by the sealed index<X> domain of idx (prove_gathers).
    size_t access_proven = 0, access_deferred = 0;
    std::map<std::string, Def, std::less<>> seen_defs{};  // every @wave definition seen so far
    void access_obligation(bv::BvSolver& s, Scope& sc, const std::string& h, const std::string& where) {
        auto c64 = [](uint64_t v) { return bv::BvSolver::constant(v, 64); };
        std::string call = h;
        if (auto d = parse_def(h)) {
            if (d->op.empty()) return;
            call = d->rhs;
        }
        const auto c = parse_call(call, true);
        if (!c || c->args.size() < 2) return;
        const size_t lt = c->name.find('<');
        const std::string base = c->name.substr(0, lt);
        uint64_t lanes = 1;
        bool masked = false;
        // Phase 2.1 composite accesses: one element of a @type struct / enum region, at a field byte range
        const bool composite = base == "struct.load_field" || base == "struct.store_field" || base == "enum.tag" ||
                               base == "enum.payload" || base == "enum.store";
        if (composite) {
            if (!field_bytes(c->name, c->args, where)) return;
        } else if (base == "load.vec" || base == "store.vec" || base == "load.masked" || base == "store.masked") {
            auto w = lt == std::string::npos ? std::nullopt : tcb_detail::parse_uint(std::string_view(c->name).substr(lt + 1, c->name.size() - lt - 2));
            if (!w || *w == 0 || *w > 64) {
                fail(R, "tier2.access_bounds", where, std::format("'{}': vector width not stated", h));
                return;
            }
            lanes = *w;
            masked = base == "load.masked" || base == "store.masked";
        } else if (base != "load.scalar" && base != "store.scalar") {
            return;
        }
        const std::string& region = c->args[0];
        const int pi = M.param_index(region);
        if (pi < 0 || !M.params[size_t(pi)].region) {
            fail(R, "tier2.access_bounds", where, std::format("'{}' accesses '{}', which is not a region parameter", h, region));
            return;
        }
        const std::string& itext = c->args[1];
        if (!witness_defined(itext, sc.defined, where, "tier2.access_bounds")) return;
        Scope local = sc;
        std::string why;
        nonindex_ = false;
        auto ix = parse_ex(itext);
        auto ex = parse_ex(M.params[size_t(pi)].size_expr);
        auto idx = ix ? bv_eval(s, *ix, local, why) : std::nullopt;
        auto ext = idx && ex ? bv_eval(s, *ex, local, why) : std::nullopt;
        if (!idx || !ext) {
            if (nonindex_) {
                fail(R, "tier2.access_bounds", where, std::format("'{}': {}", h, why));
                return;
            }
            ++access_deferred;
            deferred_notes.push_back(std::format("access {}[{}] ({})", region, itext, why));
            return;
        }
        bv::BV last = s.add(*idx, c64(lanes - 1));
        std::string shape = lanes == 1 ? std::format("{} < len({}) = {}", itext, region, M.params[size_t(pi)].size_expr)
                                       : std::format("{} + {} < len({}) = {}", itext, lanes - 1, region, M.params[size_t(pi)].size_expr);
        if (masked && c->args.size() >= 3) {
            if (auto lm = lane_masks.find(trim(c->args[2])); lm != lane_masks.end()) {
                auto remx = parse_ex(lm->second);
                auto rem = remx ? bv_eval(s, *remx, local, why) : std::nullopt;
                if (rem) {
                    const bv::BV lane = lane_var(s);
                    local.assumptions.push_back(s.ult(lane, c64(lanes)));
                    local.assumptions.push_back(s.ult(lane, *rem));
                    last = s.add(*idx, lane);
                    shape = std::format("{} + lane < len({}) = {} for every lane < {} (mask {})", itext, region,
                                        M.params[size_t(pi)].size_expr, lm->second, c->args[2]);
                }
            }
        }
        // in bounds (last < len) and the lane offsets do not wrap (idx <= last): two goals, the first
        // usually identical to the unit's own affine witness
        bool ok = prove_memo(s, local.assumptions, s.ult(last, *ext), std::format("access {} {}  @ {}", base, shape, where), "tier2.access_bounds");
        if (lanes > 1) {
            ok &= prove_memo(s, local.assumptions, s.ule(*idx, last),
                             std::format("access {} {}[{} ..] lane offsets do not wrap  @ {}", base, region, itext, where), "tier2.access_bounds");
        }
        if (ok && composite) ok &= prove_field_bytes(s, local, *idx, *ext, region, base, where);
        if (ok) ++access_proven;
    }

    // Byte ranges [off, off + w) a composite access touches inside one element (from the verified @type registry).
    std::vector<std::pair<uint64_t, uint64_t>> field_ranges_{};
    bool field_bytes(const std::string& op, const std::vector<std::string>& a, const std::string& where) {
        field_ranges_.clear();
        const std::string& region = a[0];
        const int pi = M.param_index(region);
        const StructDecl* sd = M.struct_of(region);
        const EnumDecl* ed = M.enum_of(region);
        auto bad = [&](std::string msg) {
            fail(R, "tier2.access_bounds", where, std::format("{}: {}", op, msg));
            return false;
        };
        if (pi < 0) return bad(std::format("'{}' is not a region parameter", region));
        if (op.starts_with("struct.")) {
            if (!sd || a.size() < 3) return bad(std::format("'{}' is not a region of a @type struct", region));
            const StructField* f = nullptr;
            for (const StructField& x : sd->fields) {
                if (x.name == trim(a[2])) f = &x;
            }
            if (!f) return bad(std::format("{} has no field '{}'", sd->name, a[2]));
            field_ranges_.emplace_back(f->offset, f->size);
        } else {
            if (!ed) return bad(std::format("'{}' is not a region of a @type enum", region));
            if (op == "enum.tag" || op == "enum.store") field_ranges_.emplace_back(ed->tag_offset, scalar_size(ed->tag_type));
            if (op == "enum.payload" || op == "enum.store") {
                const EnumVariant* v = a.size() >= 3 ? ed->find_variant(trim(a[2])) : nullptr;
                if (!v) return bad(std::format("{} has no variant '{}'", ed->name, a.size() >= 3 ? a[2] : std::string("?")));
                for (const EnumVariantField& f : v->fields) {
                    if (op == "enum.store" || (a.size() >= 4 && f.name == trim(a[3]))) field_ranges_.emplace_back(ed->payload_offset + f.offset, f.size);
                }
                if (op == "enum.payload" && field_ranges_.empty()) return bad(std::format("{}::{} has no field '{}'", ed->name, v->name, a.size() >= 4 ? a[3] : std::string("?")));
            }
        }
        const uint64_t es = M.params[size_t(pi)].elem_bytes;
        for (const auto& [off, w] : field_ranges_) {
            if (w == 0 || off + w > es) return bad(std::format("field bytes [{}, {}) exceed the {}-byte element", off, off + w, es));
        }
        return true;
    }
    // idx * es + off + w <= len * es for every touched field range, without wrap (len * es itself in range).
    bool prove_field_bytes(bv::BvSolver& s, const Scope& local, const bv::BV& idx, const bv::BV& len, const std::string& region,
                           const std::string& op, const std::string& where) {
        auto c64 = [](uint64_t v) { return bv::BvSolver::constant(v, 64); };
        const int pi = M.param_index(region);
        const uint64_t es = M.params[size_t(pi)].elem_bytes;
        bool ok = prove_memo(s, local.assumptions, s.ule(len, c64(~uint64_t(0) / es)),
                             std::format("access {} len({}) * {} fits u64 (req proof.size)  @ {}", op, region, es, where), "tier2.access_bounds");
        // idx < len (proven above as the element obligation) and len * es <= u64_max give idx * es <= (len - 1) * es by
        // monotonicity of multiplication by the constant es over u64 without wrap; the solver then proves the top slot
        // (len - 1) * es + off + w <= len * es (one variable: two-variable product comparisons are needlessly hard for CDCL).
        const bv::BV base = s.mul_const(idx, es);
        std::vector<bv::ALit> top = local.assumptions;
        top.push_back(s.ult(idx, len));
        const bv::BV last_slot = s.mul_const(s.sub(len, c64(1)), es);
        for (const auto& [off, w] : field_ranges_) {
            const bv::BV end = s.add(base, c64(off + w));
            ok &= prove_memo(s, top, s.ule(s.add(last_slot, c64(off + w)), s.mul_const(len, es)),
                             std::format("access {} {}[i] bytes [i*{} + {}, i*{} + {}) within len({}) * {} bytes (top slot (len - 1)*{} + {} <= "
                                         "len*{}, i <= len - 1, x*{} monotone without wrap)  @ {}",
                                         op, region, es, off, es, off + w, region, es, es, off + w, es, es, where),
                             "tier2.access_bounds");
            ok &= prove_memo(s, local.assumptions, s.ule(base, end),
                             std::format("access {} {}[i] byte offset i*{} + {} does not wrap  @ {}", op, region, es, off + w, where),
                             "tier2.access_bounds");
        }
        return ok;
    }

    void affine_block(bv::BvSolver& s, const std::vector<Stmt>& body, Scope& sc, const std::string& where,
                      const std::vector<std::pair<size_t, std::string>>* yield_to_iter) {
        auto c64 = [](uint64_t v) { return bv::BvSolver::constant(v, 64); };
        for (const Stmt& st : body) {
            const std::string& h = st.head;
            if (h.starts_with("proof.affine_bounds(") && h.back() == ')') {
                prove_witness(s, sc, h.substr(20, h.size() - 21), where);
                continue;
            }
            if (h.starts_with("proof.invariant(") && h.back() == ')') {
                // a loop invariant witness constrains the loop-carried counters it names
                std::string why;
                if (auto e = parse_ex(std::string_view(h).substr(16, h.size() - 17))) {
                    Scope probe = sc;
                    for (const auto& name : tcb_detail::ident_tokens(h)) probe.opaque.erase("%" + name);
                    if (auto c = bv_cond(s, *e, probe, why)) {
                        probe.assumptions.push_back(*c);
                        sc = probe;
                    }
                }
                continue;
            }
            if (auto L = parse_loop(h)) {
                const auto carried = reassigned_in(st.body);
                loop_block(s, st, *L, sc, carried, where);
                // results of a loop and every counter it re-assigns are opaque after it; a template
                // induction variable stays visible (wave.loop iv(%i = %i .. ) continues it) but opaque
                for (const auto& r : L->results) {
                    sc.env[r] = s.var(r, 64);
                    sc.defined.insert(r);
                }
                for (const auto& name : carried) {
                    sc.env[name] = s.var(name, 64);
                    sc.opaque.insert(name);
                    sc.defined.insert(name);
                }
                if (!L->generic) {
                    sc.env[L->iv] = s.var(L->iv + ".exit", 64);
                    sc.opaque.insert(L->iv);
                    sc.defined.insert(L->iv);
                }
                continue;
            }
            if (h.starts_with("wave.if(") && h.back() == ')') {
                Scope in = sc;
                std::string why;
                if (auto e = parse_ex(std::string_view(h).substr(8, h.size() - 9))) {
                    if (auto c = bv_cond(s, *e, in, why)) in.assumptions.push_back(*c);
                }
                affine_block(s, st.body, in, where + " / wave.if", nullptr);
                for (const auto& name : reassigned_in(st.body)) {
                    sc.env[name] = s.var(name, 64);
                    sc.opaque.insert(name);
                }
                continue;
            }
            if (h.starts_with("hint.") || h.starts_with("flush.")) {
                // conditional hint / flush blocks: their witnesses mention regime-specific counters
                const std::string inside = std::format("inside {}", h.substr(0, h.find('(')));
                for (const Stmt& b : st.body) {
                    if (b.head.starts_with("proof.affine_bounds(") && b.head.back() == ')') {
                        if (!witness_defined(b.head.substr(20, b.head.size() - 21), sc.defined, where)) continue;
                        ++affine_deferred;
                        deferred_notes.push_back(std::format("{} ({})", b.head, inside));
                    } else if (b.head.starts_with("proof.terminates(")) {
                        terminates_note(b.head, sc.defined, where, inside);
                    }
                }
                continue;
            }
            if (h.starts_with("wave.yield(") && yield_to_iter) {
                continue;
            }
            if (M.wave_ssa) access_obligation(s, sc, h, where);
            auto d = parse_def(h);
            if (!d) continue;
            add_defined(sc.defined, d->lhs);
            seen_defs[d->lhs] = *d;
            const auto& a = d->args;
            std::string why;
            auto arg = [&](size_t i) -> std::optional<bv::BV> {
                if (i >= a.size()) return std::nullopt;
                auto e = parse_ex(a[i]);
                return e ? bv_eval(s, *e, sc, why) : std::nullopt;
            };
            if (d->op == "mask.lt_u32" && a.size() == 2) {
                lane_masks[d->lhs] = a[1];
            } else if (d->op == "mask.lt_u64" && a.size() == 2) {
                // the compiler admits only mask.lt_u64(iota<4>(), rem): 4 qword lanes
                auto io = seen_defs.find(trim(a[0]));
                if (io != seen_defs.end() && io->second.op == "iota" && io->second.rhs.starts_with("iota<4>")) {
                    lane_masks[d->lhs] = a[1];
                    mask_lanes[d->lhs] = 4;
                }
            } else if (d->op == "lane_lt" && a.size() == 2 && a[0].starts_with("iota<")) {
                lane_masks[d->lhs] = a[1];
            }
            if (!d->type.empty() && d->type != "u64") continue;  // vector / fp values carry no index algebra
            std::optional<bv::BV> v;
            if (d->op == "idx.align_down" || d->op == "idx.rem") {
                auto x = arg(0);
                auto kc = a.size() > 1 ? tcb_detail::parse_uint(a[1]) : std::nullopt;
                if (x && kc && is_pow2(*kc)) v = d->op == "idx.rem" ? s.and_(*x, c64(*kc - 1)) : s.and_(*x, c64(~(*kc - 1)));
            } else if (d->op == "iadd" || d->op == "isub") {
                auto x = arg(0), y = arg(1);
                if (x && y) v = d->op == "iadd" ? s.add(*x, *y) : s.sub(*x, *y);
                // CSR row length: isub(row_ptr[r+1], row_ptr[r]) binds row_len(r) for the inner loop's witnesses
                if (v && d->op == "isub" && csr_ptr_load(a[0])) sc.env["row_len()"] = *v;
            } else if (d->op == "load.scalar") {
                // sealed csr_ptr<NNZ>: u32 row pointer, monotone, <= NNZ
                bv::BV r = s.var(d->lhs, 64);
                sc.assumptions.push_back(s.ule(r, c64(0xFFFFFFFFull)));
                if (auto nnz = sc.env.find("NNZ"); nnz != sc.env.end()) sc.assumptions.push_back(s.ule(r, nnz->second));
                else {
                    bv::BV nn = s.var("NNZ", 64);
                    sc.env["NNZ"] = nn;
                    sc.assumptions.push_back(s.ule(nn, c64(0xFFFFFFFFull)));
                    sc.assumptions.push_back(s.ule(r, nn));
                }
                // the loop yields this value as the next iteration's row start: row_ptr[r] <= row_ptr[r+1]
                if (yield_to_iter) {
                    for (const Stmt& st2 : body) {
                        if (!st2.head.starts_with("wave.yield(")) continue;
                        auto yc = parse_call(st2.head);
                        if (!yc) continue;
                        for (size_t q = 0; q < yc->args.size(); ++q) {
                            if (yc->args[q] != d->lhs) continue;
                            for (const auto& [qi, name] : *yield_to_iter) {
                                if (qi != q) continue;
                                const bv::BV prev = sc.env[name];
                                sc.assumptions.push_back(s.ule(prev, r));
                                sc.assumptions.push_back(s.ule(prev, c64(0xFFFFFFFFull)));
                            }
                        }
                    }
                }
                v = r;
            } else if (d->op.empty()) {
                if (sc.opaque.count(d->lhs) == 0) {
                    auto e = parse_ex(d->rhs);
                    if (e) v = bv_eval(s, *e, sc, why);
                }
            } else if (d->op == "const.u64") {
                v = arg(0);
            } else if (M.phase23() && (d->op == "bit.and" || d->op == "bit.or" || d->op == "bit.xor") && a.size() == 2) {
                // Phase 2.3 bitmask-wrapped indices (hash slots, ring positions): %slot = bit.and(%pos, %mask)
                auto x = arg(0), y = arg(1);
                if (x && y) v = d->op == "bit.and" ? s.and_(*x, *y) : d->op == "bit.or" ? s.or_(*x, *y) : s.xor_(*x, *y);
            }
            if (v) sc.env[d->lhs] = *v;
            else sc.env[d->lhs] = s.var(d->lhs, 64);
        }
    }
    // Is %x a scalar load from a sealed csr_ptr<..> region (a CSR row pointer)?
    bool csr_ptr_load(std::string_view name) const {
        auto it = seen_defs.find(name);
        if (it == seen_defs.end() || it->second.op != "load.scalar" || it->second.args.empty()) return false;
        const int pi = M.param_index(it->second.args[0]);
        return pi >= 0 && M.params[size_t(pi)].region && M.params[size_t(pi)].elem.starts_with("csr_ptr<");
    }

    // A loop whose domain is outside the QF_BV fragment: its witnesses are deferred, but every one
    // must still name only values defined at its point (scoped walk, nested loops included).
    void opaque_walk(const std::vector<Stmt>& body, std::set<std::string, std::less<>> defined, const std::string& where, std::string_view why) {
        for (const Stmt& b : body) {
            const std::string& h = b.head;
            if (h.starts_with("proof.affine_bounds(") && h.back() == ')') {
                if (!witness_defined(h.substr(20, h.size() - 21), defined, where)) continue;
                ++affine_deferred;
                deferred_notes.push_back(std::format("{} ({})", h, why));
                continue;
            }
            if (h.starts_with("proof.terminates(")) {
                terminates_note(h, defined, where, why);
                continue;
            }
            if (auto L = parse_loop(h)) {
                auto inner = defined;
                inner.insert(L->iv);
                for (const auto& it : L->iters) inner.insert(it.first);
                for (const auto& name : reassigned_in(b.body)) inner.insert(name);
                opaque_walk(b.body, std::move(inner), where, why);
                for (const auto& r : L->results) defined.insert(r);
                if (!L->generic) defined.insert(L->iv);
                continue;
            }
            if (!b.body.empty()) {  // wave.if / hint / flush / regime blocks
                opaque_walk(b.body, defined, where, why);
                continue;
            }
            if (auto d = parse_def(h)) add_defined(defined, d->lhs);
        }
    }

    // One loop: bind its induction variable over the exact iteration domain, validate its
    // termination witness against the trip count, then descend into the body.
    void loop_block(bv::BvSolver& s, const Stmt& st, const LoopHdr& L, const Scope& sc, const std::set<std::string, std::less<>>& carried,
                    const std::string& where) {
        auto c64 = [](uint64_t v) { return bv::BvSolver::constant(v, 64); };
        Scope in = sc;
        in.defined.insert(L.iv);
        for (const auto& it : L.iters) in.defined.insert(it.first);
        for (const auto& name : carried) in.defined.insert(name);
        std::string why;
        const std::string lw = std::format("{} loop {}", where.empty() ? "@wave" : where, L.iv);
        const auto opaque = [&] { opaque_walk(st.body, in.defined, lw, "loop domain outside the fragment"); };
        const bv::BV k = s.var(L.iv + ".k", 64);
        auto stx = parse_ex(L.step);
        auto stepv = stx ? eval_int(*stx, IntEnv{{"W", 8}}) : std::nullopt;
        if (!stepv || *stepv <= 0) return opaque();
        // loop-carried values: iter names / template counters become fresh symbols
        std::vector<std::pair<size_t, std::string>> y2i;
        for (size_t q = 0; q < L.iters.size(); ++q) {
            in.env[L.iters[q].first] = s.var(L.iters[q].first, 64);
            in.opaque.erase(L.iters[q].first);
            y2i.emplace_back(q, L.iters[q].first);
        }
        for (const auto& name : carried) {
            in.env[name] = s.var(name, 64);
            in.opaque.insert(name);
        }
        if (L.while_form) {
            // wave.loop %i = LB .. while(cond) step S: i = LB + S*k with i <= N maintained by cond >= S
            auto lbx = parse_ex(L.lb == L.iv ? "0" : L.lb);
            auto lb = lbx ? bv_eval(s, *lbx, in, why) : std::nullopt;
            if (!lb) return opaque();
            const bv::BV iv = s.add(*lb, s.mul_const(k, uint64_t(*stepv)));
            in.env[L.iv] = iv;
            in.opaque.erase(L.iv);
            iv_align[L.iv] = uint64_t(*stepv) & (~uint64_t(*stepv) + 1);
            in.assumptions.push_back(s.ult(k, c64(uint64_t(1) << 40)));
            auto cx = parse_ex(L.while_cond);
            auto cond = cx ? bv_cond(s, *cx, in, why) : std::nullopt;
            if (!cond) return opaque();
            const bv::BV n = in.env[M.trip_name()];
            in.assumptions.push_back(s.ule(iv, n));
            in.assumptions.push_back(*cond);
            // inductive obligation: the while condition keeps i <= N for the next tile
            s.clear_assumptions();
            for (auto a : in.assumptions) s.assume(a);
            record(s.prove(s.ule(s.add(iv, c64(uint64_t(*stepv))), n)),
                   std::format("while-loop induction {} <= {} ({} and step {}) @ {}", L.iv, M.trip_name(), L.while_cond, *stepv, lw));
            terminates_deferral(st, in.defined, lw, "while-form trip count, ranked by Tier 3");
        } else {
            auto lbx = parse_ex(L.lb == L.iv ? "0" : L.lb);
            auto ubx = parse_ex(L.ub);
            auto lb = lbx ? bv_eval(s, *lbx, in, why) : std::nullopt;
            auto ub = ubx ? bv_eval(s, *ubx, in, why) : std::nullopt;
            if (!ub || !is_pow2(uint64_t(*stepv))) return opaque();
            if (L.lb == L.iv) {
                // continues a previous loop's induction variable: its exit value is a multiple of that loop's step
                lb = s.var(L.iv + ".entry", 64);
                auto al = iv_align.find(L.iv);
                if (al == iv_align.end() || al->second % uint64_t(*stepv) != 0) return opaque();
                in.assumptions.push_back(s.eq(s.and_(*lb, c64(uint64_t(*stepv) - 1)), c64(0)));
            }
            if (!lb) return opaque();
            if (L.lb == "0") iv_align[L.iv] = uint64_t(*stepv);
            check_terminates(s, st, L, in, *lb, *ub, uint64_t(*stepv), lw);
            // domain: lb <= ub, k < ceil((ub - lb) / step), iv = lb + step*k
            const unsigned sh = log2u(uint64_t(*stepv));
            const bv::BV trips = s.lshr(s.add(s.sub(*ub, *lb), c64(uint64_t(*stepv) - 1)), sh);
            in.assumptions.push_back(s.ule(*lb, *ub));
            in.assumptions.push_back(s.ult(s.sub(*ub, *lb), c64(~uint64_t(0) - uint64_t(*stepv))));
            in.assumptions.push_back(s.ult(k, trips));
            in.env[L.iv] = s.add(*lb, s.shl(k, sh));
            in.opaque.erase(L.iv);
        }
        affine_block(s, st.body, in, lw, &y2i);
    }

    void prove_affine() {
        bv::BvSolver s;
        memo_.clear();  // goal literals and the lane variable belong to this solver's AIG
        lane_.reset();
        Scope sc;
        auto c64 = [](uint64_t v) { return bv::BvSolver::constant(v, 64); };
        for (size_t i = 0; i < M.params.size(); ++i) {
            const Param& p = M.params[i];
            if (p.u64) sc.env[p.name] = s.var(p.name, 64);
        }
        // req proof.size(X <= u64_max / 4) / (X <= u32_max)
        for (const std::string& req : M.size_reqs) {
            std::string why;
            if (auto e = parse_ex(req)) {
                if (auto c = bv_cond(s, *e, sc, why)) sc.assumptions.push_back(*c);
            }
        }
        if (M.trip >= 0 && !sc.env.count(M.trip_name())) sc.env[M.trip_name()] = s.var(M.trip_name(), 64);
        // Phase 2.3: req proof.pow2(P) is enforced at the FFI gate (P > 0 && (P & (P - 1)) == 0)
        for (const std::string& p : M.pow2) {
            auto it = sc.env.find(p);
            if (it == sc.env.end()) continue;
            sc.assumptions.push_back(s.ne(it->second, c64(0)));
            sc.assumptions.push_back(s.eq(s.and_(it->second, s.sub(it->second, c64(1))), c64(0)));
        }
        affine_block(s, M.wave->body, sc, "@wave", nullptr);
    }

    // ---- (3) SIMD tail-mask equivalence --------------------------------------------
    void prove_tail_mask() {
        bool uses = false;
        walk(M.wave->body, [&](const Stmt& st, size_t) {
            uses |= st.head.find("mask.lt_u32(") != std::string::npos || st.head.find("lane_lt(") != std::string::npos;
        });
        if (!uses) return;
        size_t vpcmpgtd = 0;
        for (const XInst& x : X) vpcmpgtd += is_vex_op(x, 1, 1, 0x66);
        if (vpcmpgtd == 0) {
            fail(R, "tier2.tail_mask_unbound", "machine code", "@wave builds a lane mask but the code has no vpcmpgtd");
            return;
        }
        if (!verify_rodata(abi::kRodata)) {
            fail(R, "tier2.rodata", "rodata", "rodata.lane_iota / compress_lut are not canonical");
            return;
        }
        // symbolic: vpcmpgtd(broadcast(rem), iota)[l] = (int32)rem > (int32)l  <=>  l < rem   (rem in 0..8, l in 0..7)
        bv::BvSolver s;
        const bv::BV rem = s.var("rem", 32), lane = s.var("lane", 32);
        s.assume(s.ule(rem, bv::BvSolver::constant(8, 32)));
        s.assume(s.ult(lane, bv::BvSolver::constant(8, 32)));
        const bv::ALit gt = s.slt(lane, rem);
        const bv::BV mask_lane = s.ite(gt, bv::BvSolver::constant(0xFFFFFFFFull, 32), bv::BvSolver::constant(0, 32));
        record(s.prove(s.eq(bv::BV{mask_lane.back()}, bv::BV{s.ult(lane, rem)})),
               "tail mask: MSB(vpcmpgtd(broadcast(rem), iota))[lane] == (lane < rem) for all rem in 0..8, lane in 0..7");
        record(s.prove(s.implies(a_not_(s.ult(lane, rem)), s.eq(mask_lane, bv::BvSolver::constant(0, 32)))),
               "tail mask: masked-off lanes (lane >= rem) are exactly 0x00000000 (vmaskmovps / vpmaskmovd never touch them)");
        // exhaustive against the real rodata.lane_iota
        size_t bad = 0;
        for (int32_t r = 0; r <= 8; ++r) {
            for (int l = 0; l < 8; ++l) {
                const int32_t io = abi::kRodata.lane_iota[l];
                const uint32_t m = r > io ? 0xFFFFFFFFu : 0u;
                if (((m >> 31) != 0) != (l < r) || (l >= r && m != 0)) ++bad;
            }
        }
        if (bad) fail(R, "tier2.tail_mask", "rodata.lane_iota", std::format("{} (rem, lane) pairs disagree", bad));
        else {
            R.proofs.push_back(std::format("tail mask exhaustive: 9 x 8 (rem, lane) pairs against rodata.lane_iota, {} vpcmpgtd in code", vpcmpgtd));
            ++R.obligations;
        }
    }
    static bv::ALit a_not_(bv::ALit a) { return bv::a_not(a); }

    // ---- (3b) Phase 2.1: v<4,f64> qword tail mask ------------------------------------
    // mask.lt_u64(iota<4>(), rem) lowers to vpmovsxdq (rodata.lane_iota[0..3] -> 4 qwords) + vmovq / vpbroadcastq
    // (rem) + vpcmpgtq (broadcast(rem) > iota, signed qwords); vmaskmovpd reads / writes a qword lane iff its MSB.
    void prove_tail_mask_q() {
        bool uses = false;
        walk(M.wave->body, [&](const Stmt& st, size_t) { uses |= st.head.find("mask.lt_u64(") != std::string::npos; });
        if (!uses) return;
        size_t cmpq = 0, sxdq = 0, bcq = 0, maskpd = 0;
        for (const XInst& x : X) {
            cmpq += is_vex_op(x, 2, 1, 0x37);
            sxdq += is_vex_op(x, 2, 1, 0x25);
            bcq += is_vex_op(x, 2, 1, 0x59);
            maskpd += is_vex_op(x, 2, 1, 0x2D) || is_vex_op(x, 2, 1, 0x2F) || (is_vex_op(x, 2, 1, 0x8C) && x.W) || (is_vex_op(x, 2, 1, 0x8E) && x.W);
        }
        if (cmpq == 0 || sxdq == 0 || bcq == 0) {
            fail(R, "tier2.tail_mask_unbound", "machine code",
                 std::format("@wave builds a qword lane mask (mask.lt_u64) but the code lacks vpmovsxdq / vpbroadcastq / vpcmpgtq ({} / {} / {})", sxdq,
                             bcq, cmpq));
            return;
        }
        if (!verify_rodata(abi::kRodata)) {
            fail(R, "tier2.rodata", "rodata", "rodata.lane_iota / compress_lut are not canonical");
            return;
        }
        // Operand binding: the proof below is about vpcmpgtq(broadcast(rem), iota). Every vpcmpgtq must compare the
        // vpbroadcastq register (VEX.vvvv, first source) against a DISTINCT vpmovsxdq(rodata.lane_iota) register (r/m).
        for (size_t k = 0; k < X.size(); ++k) {
            const XInst& x = X[k];
            if (!is_vex_op(x, 2, 1, 0x37)) continue;
            auto writer = [&](int r) -> const XInst* {
                for (size_t j = k; j-- > 0;) {
                    if (x86_vec_dst(X[j]) == r) return &X[j];
                }
                return nullptr;
            };
            const XInst* wa = writer(x.vvvv);
            const XInst* wb = x.mem ? nullptr : writer(x.rm);
            const bool bcast = wa && is_vex_op(*wa, 2, 1, 0x59);
            const bool iota = wb && is_vex_op(*wb, 2, 1, 0x25) && wb->mem;
            if (x.mem || x.vvvv == x.rm || !bcast || !iota) {
                fail(R, "tier2.tail_mask_operands", std::format("pc=0x{:04x}", x.offset),
                     std::format("vpcmpgtq compares {} against {}: expected vpbroadcastq(rem) > vpmovsxdq(rodata.lane_iota) in distinct "
                                 "registers",
                                 bcast ? "vpbroadcastq(rem)" : std::format("ymm{} (not a vpbroadcastq)", x.vvvv),
                                 x.mem ? std::string("memory") : iota && x.vvvv != x.rm ? std::string("vpmovsxdq(iota)")
                                                                                         : std::format("ymm{} (not a distinct vpmovsxdq(iota))", x.rm)));
                return;
            }
        }
        bv::BvSolver s;
        const bv::BV rem = s.var("rem", 64), lane = s.var("lane", 64);
        s.assume(s.ule(rem, bv::BvSolver::constant(4, 64)));
        s.assume(s.ult(lane, bv::BvSolver::constant(4, 64)));
        const bv::ALit gt = s.slt(lane, rem);  // vpcmpgtq: (int64)rem > (int64)sext(iota[lane])
        const bv::BV mask_lane = s.ite(gt, bv::BvSolver::constant(~uint64_t(0), 64), bv::BvSolver::constant(0, 64));
        record(s.prove(s.eq(bv::BV{mask_lane.back()}, bv::BV{s.ult(lane, rem)})),
               "qword tail mask: MSB(vpcmpgtq(vpbroadcastq(rem), vpmovsxdq(iota)))[lane] == (lane < rem) for all rem in 0..4, lane in 0..3");
        record(s.prove(s.implies(a_not_(s.ult(lane, rem)), s.eq(mask_lane, bv::BvSolver::constant(0, 64)))),
               "qword tail mask: masked-off lanes (lane >= rem) are exactly 0 (vmaskmovpd never touches them; loads yield +0.0)");
        size_t bad = 0;
        for (int64_t r = 0; r <= 4; ++r) {
            for (int l = 0; l < 4; ++l) {
                const int64_t io = int64_t(abi::kRodata.lane_iota[l]);  // vpmovsxdq: sign-extended dword
                const uint64_t m = r > io ? ~uint64_t(0) : 0u;
                if (((m >> 63) != 0) != (l < r) || (l >= r && m != 0)) ++bad;
            }
        }
        if (bad) fail(R, "tier2.tail_mask", "rodata.lane_iota", std::format("{} (rem, qword lane) pairs disagree", bad));
        else {
            R.proofs.push_back(std::format("qword tail mask exhaustive: 5 x 4 (rem, lane) pairs against sext(rodata.lane_iota[0..3]); {} vpcmpgtq, "
                                           "{} vpmovsxdq, {} vpbroadcastq, {} vmaskmovpd / vpmaskmovq in code",
                                           cmpq, sxdq, bcq, maskpd));
            ++R.obligations;
        }
    }

    // ---- (4) rodata.compress_lut: all 256 masks ------------------------------------
    void prove_lut() {
        size_t vpermps = 0, vpmovzx = 0, vpmovzx_bound = 0;
        for (const XInst& x : X) {
            vpermps += is_vex_op(x, 2, 1, 0x16);
            if (is_vex_op(x, 2, 1, 0x31)) {
                ++vpmovzx;
                vpmovzx_bound += x.mem && x.m.scale == 8 && x.m.disp == abi::kLutOffset && x.m.index >= 0;
            }
        }
        bool compaction = false;
        for (const auto& e : M.ensures) compaction |= e.find("stable_compact(") != std::string::npos;
        if (!compaction && vpermps == 0) return;
        if (vpmovzx != vpmovzx_bound) {
            fail(R, "tier2.lut_addressing", "machine code",
                 std::format("{} of {} vpmovzxbd do not address rodata.compress_lut as [base + mask*8 + 0x{:x}]", vpmovzx - vpmovzx_bound,
                             vpmovzx, abi::kLutOffset));
        }
        size_t bad = 0;
        for (uint32_t m = 0; m < 256; ++m) {
            const int pc = std::popcount(m);
            std::array<uint32_t, 8> in{}, out{};
            for (uint32_t l = 0; l < 8; ++l) in[l] = 100 + l;  // symbolic lane identities
            for (int k = 0; k < 8; ++k) out[size_t(k)] = in[abi::kRodata.compress_lut[m][k] & 7u];  // vpermps by zero-extended LUT bytes
            int k = 0;
            for (uint32_t l = 0; l < 8; ++l) {
                if ((m >> l) & 1u) {
                    if (out[size_t(k)] != in[l] || abi::kRodata.compress_lut[m][k] != l) ++bad;
                    ++k;
                }
            }
            if (k != pc) ++bad;
            for (; k < 8; ++k) bad += abi::kRodata.compress_lut[m][k] != 0;
        }
        if (bad) {
            fail(R, "tier2.compress_lut", "rodata.compress_lut", std::format("{} lane mismatches over 256 masks", bad));
            return;
        }
        R.proofs.push_back(std::format("rodata.compress_lut exhaustive: all 256 masks give stable ascending lane indices, exact popcnt length, "
                                       "zero fill; {} vpermps, {} vpmovzxbd bound to [lut + mask*8 + 0x{:x}]",
                                       vpermps, vpmovzx, abi::kLutOffset));
        ++R.obligations;
        // symbolic: the output cursor advance (lea out, [out + popcnt*4]) never exceeds one block
        bv::BvSolver s;
        const bv::BV m = s.var("mask", 8);
        record(s.prove(s.ule(s.popcount(m, 8), bv::BvSolver::constant(8, 8))), "popcnt(mask) <= 8: the compaction cursor advances by at most one block");
    }

    // ---- (5) straight-line congruence closure of horizontal reductions -------------
    struct Terms {
        std::map<std::tuple<int, int, int>, int> table;
        std::vector<std::tuple<int, int, int>> nodes;  // (op, a, b): op 0 leaf(a), 1 add, 2 opaque(a)
        int mk(int op, int a, int b) {
            if (op == 1 && a > b) std::swap(a, b);  // fp add is commutative (IEEE 754: a+b == b+a exactly)
            const auto key = std::make_tuple(op, a, b);
            if (auto it = table.find(key); it != table.end()) return it->second;
            nodes.push_back(key);
            const int id = int(nodes.size() - 1);
            table.emplace(key, id);
            return id;
        }
        void leaves(int t, std::array<int, 8>& cnt, int& foreign) const {
            const auto [op, a, b] = nodes[size_t(t)];
            if (op == 0) {
                if (a >= 0 && a < 8) ++cnt[size_t(a)];
                else ++foreign;
            } else if (op == 1) {
                leaves(a, cnt, foreign);
                leaves(b, cnt, foreign);
            } else {
                ++foreign;
            }
        }
    };

    void prove_reductions() {
        size_t reduce_ops = 0;
        walk(M.wave->body, [&](const Stmt& st, size_t) {
            reduce_ops += st.head.find("reduce.add(") != std::string::npos || st.head.find("tree_reduce(") != std::string::npos;
        });
        size_t windows = 0;
        for (size_t i = 0; i < X.size(); ++i) {
            const XInst& x0 = X[i];
            if (!is_vex_op(x0, 3, 1, 0x19) || x0.mem || !x0.has_imm || (x0.imm & 1) != 1) continue;
            Terms T;
            int opaque_id = 1000;
            std::array<std::array<int, 8>, 16> v{};
            for (auto& r : v) {
                for (auto& l : r) l = T.mk(2, opaque_id++, 0);
            }
            const int src = x0.reg;
            // Phase 2.1: a v<4,f64> window (vaddpd / vshufpd / vunpckhpd / vaddsd) reduces 4 qword lanes.
            bool pd = false;
            for (size_t q = i + 1; q < X.size() && X[q].flow == Flow::Seq; ++q) {
                if (is_vex_op(X[q], 3, 1, 0x19)) continue;
                pd = is_vex_op(X[q], 1, 1, 0x58) || is_vex_op(X[q], 1, 3, 0x58);
                break;
            }
            const int nl = pd ? 4 : 8;
            for (int l = 0; l < nl; ++l) v[size_t(src)][size_t(l)] = T.mk(0, l, 0);
            int result_reg = -1;
            bool broken = false;
            size_t j = i;
            for (; j < X.size(); ++j) {
                const XInst& x = X[j];
                if (x.flow != Flow::Seq) break;
                if (pd) {
                    // lanes are qwords: an xmm holds lanes 0..1, a ymm 0..3
                    std::array<int, 8> d{};
                    for (auto& l : d) l = T.mk(2, opaque_id++, 0);
                    if (is_vex_op(x, 3, 1, 0x19) && !x.mem) {  // vextractf128 xmm(rm), ymm(reg), imm
                        const int h = int(x.imm & 1);
                        for (int l = 0; l < 2; ++l) d[size_t(l)] = v[size_t(x.reg)][size_t(2 * h + l)];
                        v[size_t(x.rm)] = d;
                    } else if (is_vex_op(x, 1, 1, 0x58) && !x.mem && !x.L) {  // vaddpd xmm
                        for (int l = 0; l < 2; ++l) d[size_t(l)] = T.mk(1, v[size_t(x.vvvv)][size_t(l)], v[size_t(x.rm)][size_t(l)]);
                        v[size_t(x.reg)] = d;
                    } else if (is_vex_op(x, 1, 1, 0xC6) && !x.mem && !x.L) {  // vshufpd xmm
                        d[0] = v[size_t(x.vvvv)][size_t(x.imm & 1)];
                        d[1] = v[size_t(x.rm)][size_t((x.imm >> 1) & 1)];
                        v[size_t(x.reg)] = d;
                    } else if (is_vex_op(x, 1, 1, 0x15) && !x.mem && !x.L) {  // vunpckhpd xmm
                        d[0] = v[size_t(x.vvvv)][1];
                        d[1] = v[size_t(x.rm)][1];
                        v[size_t(x.reg)] = d;
                    } else if (is_vex_op(x, 1, 3, 0x58) && !x.mem) {  // vaddsd: lane 0 sum, lane 1 from vvvv
                        d[0] = T.mk(1, v[size_t(x.vvvv)][0], v[size_t(x.rm)][0]);
                        d[1] = v[size_t(x.vvvv)][1];
                        v[size_t(x.reg)] = d;
                        result_reg = x.reg;
                        break;
                    } else {
                        broken = true;
                        break;
                    }
                    continue;
                }
                if (is_vex_op(x, 3, 1, 0x19) && !x.mem) {  // vextractf128 xmm(rm), ymm(reg), imm
                    const int h = int(x.imm & 1);
                    std::array<int, 8> d{};
                    for (int l = 0; l < 4; ++l) d[size_t(l)] = v[size_t(x.reg)][size_t(4 * h + l)];
                    for (int l = 4; l < 8; ++l) d[size_t(l)] = T.mk(2, opaque_id++, 0);
                    v[size_t(x.rm)] = d;
                } else if (is_vex_op(x, 1, 0, 0x58) && !x.mem && !x.L) {  // vaddps xmm
                    std::array<int, 8> d{};
                    for (int l = 0; l < 4; ++l) d[size_t(l)] = T.mk(1, v[size_t(x.vvvv)][size_t(l)], v[size_t(x.rm)][size_t(l)]);
                    for (int l = 4; l < 8; ++l) d[size_t(l)] = T.mk(2, opaque_id++, 0);
                    v[size_t(x.reg)] = d;
                } else if (is_vex_op(x, 1, 0, 0xC6) && !x.mem && !x.L) {  // vshufps xmm
                    const int im = int(x.imm);
                    std::array<int, 8> d{};
                    d[0] = v[size_t(x.vvvv)][size_t(im & 3)];
                    d[1] = v[size_t(x.vvvv)][size_t((im >> 2) & 3)];
                    d[2] = v[size_t(x.rm)][size_t((im >> 4) & 3)];
                    d[3] = v[size_t(x.rm)][size_t((im >> 6) & 3)];
                    for (int l = 4; l < 8; ++l) d[size_t(l)] = T.mk(2, opaque_id++, 0);
                    v[size_t(x.reg)] = d;
                } else if (is_vex_op(x, 1, 2, 0x58) && !x.mem) {  // vaddss: lane 0 sum, lanes 1..3 from vvvv
                    std::array<int, 8> d = v[size_t(x.vvvv)];
                    d[0] = T.mk(1, v[size_t(x.vvvv)][0], v[size_t(x.rm)][0]);
                    for (int l = 4; l < 8; ++l) d[size_t(l)] = T.mk(2, opaque_id++, 0);
                    v[size_t(x.reg)] = d;
                    result_reg = x.reg;
                    break;
                } else {
                    broken = true;
                    break;
                }
            }
            ++windows;
            const std::string where = std::format("pc=0x{:04x}..0x{:04x}", x0.offset, j < X.size() ? X[j].offset : x0.offset);
            if (broken || result_reg < 0) {
                fail(R, "tier2.reduction_window", where,
                     pd ? "horizontal v<4,f64> reduction window is not a straight-line vextractf128/vaddpd/vshufpd/vaddsd block"
                        : "horizontal reduction window is not a straight-line vextractf128/vaddps/vshufps/vaddss block");
                continue;
            }
            // the specified reduce tree: ((v0+v4)+(v2+v6)) + ((v1+v5)+(v3+v7)) (f32) / (v0+v2) + (v1+v3) (f64)
            int want = 0;
            if (pd) {
                want = T.mk(1, T.mk(1, T.mk(0, 0, 0), T.mk(0, 2, 0)), T.mk(1, T.mk(0, 1, 0), T.mk(0, 3, 0)));
            } else {
                int h1[4], h2[2];
                for (int l = 0; l < 4; ++l) h1[l] = T.mk(1, T.mk(0, l, 0), T.mk(0, l + 4, 0));
                for (int l = 0; l < 2; ++l) h2[l] = T.mk(1, h1[l], h1[l + 2]);
                want = T.mk(1, h2[0], h2[1]);
            }
            const int got = v[size_t(result_reg)][0];
            std::array<int, 8> cnt{};
            int foreign = 0;
            T.leaves(got, cnt, foreign);
            bool once = foreign == 0;
            for (int l = 0; l < 8; ++l) once &= cnt[size_t(l)] == (l < nl ? 1 : 0);
            if (pd && once && got == want) {
                R.proofs.push_back(std::format("congruence closure {} (QF_UF, fp add commutative): ymm{} qword lanes 0..3 reduce into xmm{}[0] == "
                                               "(v0+v2)+(v1+v3), every lane exactly once ({} hash-consed terms)",
                                               where, src, result_reg, T.nodes.size()));
                ++R.obligations;
                continue;
            }
            if (!once || got != want) {
                fail(R, "tier2.reduction_congruence", where,
                     std::format("xmm{}[0] is not the specified reduce tree (every lane exactly once: {})", result_reg, once ? "yes" : "NO"));
                continue;
            }
            R.proofs.push_back(std::format("congruence closure {} (QF_UF, fp add commutative): ymm{} lanes 0..7 reduce into xmm{}[0] == "
                                           "((v0+v4)+(v2+v6))+((v1+v5)+(v3+v7)), every lane exactly once ({} hash-consed terms)",
                                           where, src, result_reg, T.nodes.size()));
            ++R.obligations;
        }
        if (reduce_ops && windows == 0) {
            fail(R, "tier2.reduction_missing", "machine code", "@wave reduces horizontally but no vextractf128 reduction window was found");
        }
    }

    // All @wave definitions (SSA names are unique in a generic unit), independent of the
    // affine walk (which skips loop bodies whose domain is outside the fragment).
    std::map<std::string, Def, std::less<>> all_defs() const {
        std::map<std::string, Def, std::less<>> defs;
        walk(M.wave->body, [&](const Stmt& st, size_t) {
            if (auto d = parse_def(st.head); d && !d->op.empty()) defs[d->lhs] = *d;
        });
        return defs;
    }

    // ---- (6) gathers: sealed index domain (IR) and VSIB element scale (code) ----------
    // gather<W>(X, %idx, %m) reads X[idx[l]] for active lanes. It is in bounds only because idx
    // is loaded from a sealed index<X> region (every element < len(X), checked when sealed) and
    // because the code scales each dword index by the 4-byte f32 element size of X: a VSIB
    // scale of 8 (or a qword index form) reads X[2*idx[l]], outside the sealed domain.
    void prove_gathers() {
        if (!M.wave_ssa) return;
        const auto defs = all_defs();
        size_t ir_gathers = 0, ir_ok = 0;
        for (const auto& [name, d] : defs) {
            if (d.op != "gather") continue;
            ++ir_gathers;
            const std::string where = std::format("@wave {}", name);
            if (d.args.size() != 3) {
                fail(R, "tier2.gather_domain", where, "gather<W>(X, %idx, %mask) expects three operands");
                continue;
            }
            const int xi = M.param_index(d.args[0]);
            if (xi < 0 || !M.params[size_t(xi)].region || M.params[size_t(xi)].elem_bytes != 4) {
                fail(R, "tier2.gather_domain", where, std::format("gather source '{}' is not a 4-byte element region", d.args[0]));
                continue;
            }
            auto src = defs.find(d.args[1]);
            const bool vec_load = src != defs.end() && (src->second.op == "load.vec" || src->second.op == "load.masked") && !src->second.args.empty();
            const int ri = vec_load ? M.param_index(src->second.args[0]) : -1;
            const std::string want = std::format("index<{}>", d.args[0]);
            if (ri < 0 || !M.params[size_t(ri)].region || M.params[size_t(ri)].elem != want) {
                fail(R, "tier2.gather_domain", where,
                     std::format("gather index '{}' is not loaded from a region<{}, ..>: its lanes are not bound to len({})", d.args[1], want, d.args[0]));
                continue;
            }
            if (std::ranges::find(M.sealed, M.params[size_t(ri)].name) == M.sealed.end()) {
                fail(R, "tier2.gather_domain", where, std::format("index region '{}' is not req proof.sealed", M.params[size_t(ri)].name));
                continue;
            }
            ++ir_ok;
        }
        size_t code_gathers = 0, code_ok = 0;
        for (const XInst& x : X) {
            // VEX.66.0F38 90..93: vpgatherdd/dq, vpgatherqd/qq, vgatherdps/dpd, vgatherqps/qpd
            if (!x.vex || x.map != 2 || x.pp != 1 || x.opc < 0x90 || x.opc > 0x93) continue;
            ++code_gathers;
            const std::string where = std::format("pc=0x{:04x}", x.offset);
            if (x.opc != 0x92 || x.W || !x.mem || !x.m.vsib) {
                fail(R, "tier2.gather_scale", where,
                     std::format("{}: only vgatherdps (dword indices, 4-byte elements) addresses a sealed index<X> f32 region", x.mnemonic));
                continue;
            }
            if (x.m.scale != 4) {
                fail(R, "tier2.gather_scale", where,
                     std::format("vgatherdps with VSIB scale {}: 4-byte f32 elements of a sealed index<X> region need [base + idx*4]", x.m.scale));
                continue;
            }
            ++code_ok;
        }
        if (ir_gathers && !code_gathers) fail(R, "tier2.gather_missing", "machine code", "@wave gathers but the code has no vgatherdps");
        if (code_gathers && !ir_gathers) fail(R, "tier2.gather_unjustified", "machine code", "the code gathers but @wave has no gather");
        if (ir_gathers || code_gathers) {
            R.proofs.push_back(std::format("gathers: {}/{} @wave gathers index a sealed index<X> region of the gathered f32 region; "
                                           "{}/{} vgatherdps use dword VSIB indices with scale 4 (X[idx[l]], idx[l] < len(X) by sealing)",
                                           ir_ok, ir_gathers, code_ok, code_gathers));
            ++R.obligations;
        }
    }

    // ---- (7) partial-sum combine after an unrolled reduction loop ---------------------
    // An unrolled sum loop keeps U independent vector partial sums (registers written only by
    // vfmadd231ps / vaddps r, r, x inside the loop). The straight-line block after the latch must
    // combine them with vaddps alone, and some register must end up holding an add tree over
    // every partial exactly once (QF_UF congruence; fp add commutative, reassociation bounded
    // by Tier 1). Anything else that writes a partial (e.g. vsubps) is rejected.
    // Phase 2.2: the loop that ends at latch `lat` is a wave.for whose loop-carried values are k >= accs independent
    // accumulators (each yielded value is an ffma / fadd whose accumulator operand is its own iter value and whose
    // other operands are loop-invariant or loads): the registers are distinct sums, not partials of one sum.
    bool independent_accumulators(const XInst&, size_t naccs) const {
        size_t best = 0;
        walk(M.wave->body, [&](const Stmt& s, size_t) {
            if (!s.head.starts_with("wave.for ")) return;
            const CfHead ch = parse_cf_head(s.head);
            if (ch.iters.size() < naccs) return;
            std::map<std::string, Def, std::less<>> defs;
            for (const Stmt& b : s.body) {
                if (auto d = parse_def(b.head)) defs[d->lhs] = *d;
            }
            const Stmt* y = s.body.empty() ? nullptr : &s.body.back();
            auto c = y ? parse_call(y->head) : std::nullopt;
            if (!c || c->name != "wave.yield" || c->args.size() != ch.iters.size()) return;
            std::set<std::string> used;
            for (size_t k = 0; k < ch.iters.size(); ++k) {
                auto it = defs.find(trim(c->args[k]));
                if (it == defs.end() || it->second.op != "ffma" || it->second.args.size() != 3) return;
                if (trim(it->second.args[2]) != ch.iters[k].first) return;
                for (size_t a = 0; a < 2; ++a) {
                    const std::string_view v = trim(it->second.args[a]);
                    for (const auto& [iv, init] : ch.iters) {
                        if (v == iv) return;  // an accumulator feeding another accumulator's product
                    }
                }
                if (!used.insert(std::string(trim(c->args[k]))).second) return;
            }
            best = std::max(best, ch.iters.size());
        });
        return best >= naccs;
    }
    void prove_combines() {
        if (!M.wave_ssa) return;
        for (size_t li = 0; li < X.size(); ++li) {
            const XInst& lat = X[li];
            if (lat.flow != Flow::Jcc || lat.target < 0 || size_t(lat.target) > lat.offset) continue;
            size_t head = li;
            while (head > 0 && X[head - 1].offset >= size_t(lat.target)) --head;
            // accumulators: written in the body only by an accumulating vfmadd231ps / vaddps
            std::map<int, int> acc_writes, other_writes;
            size_t pd_writes = 0, ps_writes = 0;
            for (size_t j = head; j < li; ++j) {
                const XInst& x = X[j];
                if (!x.vex || !x.has_modrm || x.reg < 0) continue;
                // vfmadd231ps / vfmadd231pd (W) and vaddps / vaddpd (pp1) accumulating into their own destination
                const bool fma231 = is_vex_op(x, 2, 1, 0xB8);
                const bool addacc = (is_vex_op(x, 1, 0, 0x58) || is_vex_op(x, 1, 1, 0x58)) && x.L && (x.vvvv == x.reg || (!x.mem && x.rm == x.reg));
                if (fma231 || addacc) (fma231 ? x.W : x.pp == 1) ? ++pd_writes : ++ps_writes;
                const bool store_form = x.mem && (x.opc == 0x11 || x.opc == 0x29 || x.opc == 0x7F || x.opc == 0x2B || x.opc == 0xE7 ||
                                                  (x.map == 2 && (x.opc == 0x2E || x.opc == 0x2F || x.opc == 0x8E)));
                if (store_form) continue;
                if (fma231 || addacc) ++acc_writes[x.reg];
                else ++other_writes[x.reg];
            }
            std::vector<int> accs;
            for (const auto& [r, n] : acc_writes) {
                if (!other_writes.count(r)) accs.push_back(r);
            }
            if (accs.size() < 2) continue;
            const bool pd = pd_writes > 0;  // binary64 partial sums: only vaddpd combines them lane-wise
            if (pd && ps_writes > 0) {
                fail(R, "tier2.combine_window", std::format("pc=0x{:04x}", lat.offset), "partial sums are accumulated as both ps and pd lanes");
                continue;
            }
            const std::string where = std::format("pc=0x{:04x} (after the latch at 0x{:04x})", li + 1 < X.size() ? X[li + 1].offset : lat.offset, lat.offset);
            if (accs.size() > 8 && M.phase22() && independent_accumulators(lat, accs.size())) {
                R.proofs.push_back(std::format("{} independent per-moment accumulators at {} (one sum_reassoc term per register, never combined "
                                               "with each other; reductions proven by the Phase 2.2 summand isomorphism and emulation)",
                                               accs.size(), where));
                ++R.obligations;
                continue;
            }
            if (accs.size() > 8) {
                fail(R, "tier2.combine_window", where, std::format("{} partial sums exceed the 8-term combine model", accs.size()));
                continue;
            }
            Terms T;
            int opaque_id = 1000;
            std::array<int, 16> v{};
            for (auto& t : v) t = T.mk(2, opaque_id++, 0);
            for (size_t q = 0; q < accs.size(); ++q) v[size_t(accs[q])] = T.mk(0, int(q), 0);
            std::set<int> holds(accs.begin(), accs.end());  // registers holding a combine term
            bool broken = false;
            size_t j = li + 1;
            for (; j < X.size(); ++j) {
                const XInst& x = X[j];
                if (x.flow != Flow::Seq || !x.vex || !x.has_modrm) break;
                const bool vaddps = is_vex_op(x, 1, pd ? 1 : 0, 0x58);  // vaddpd for binary64 partials
                const bool vaddss = is_vex_op(x, 1, 2, 0x58) || is_vex_op(x, 1, 3, 0x58) || is_vex_op(x, 1, pd ? 0 : 1, 0x58);
                // destination: ModRM.reg, except store/extract forms that write ModRM.rm
                const bool rm_dst = (x.map == 1 && (x.opc == 0x11 || x.opc == 0x29 || x.opc == 0x7F || x.opc == 0xD6)) ||
                                    (x.map == 3 && (x.opc == 0x19 || x.opc == 0x39 || x.opc == 0x17));
                const int dst = rm_dst ? (x.mem ? -1 : x.rm) : x.reg;
                if (vaddps || vaddss) {
                    int t = T.mk(2, opaque_id++, 0);
                    if (vaddps && x.L && !x.mem && x.vvvv >= 0 && x.vvvv < 16 && x.rm >= 0 && x.rm < 16) {
                        t = T.mk(1, v[size_t(x.vvvv)], v[size_t(x.rm)]);
                    }
                    if (dst >= 0 && dst < 16) {
                        v[size_t(dst)] = t;
                        holds.insert(dst);
                    }
                    continue;
                }
                if (dst >= 0 && holds.count(dst)) {
                    fail(R, "tier2.combine_window", std::format("pc=0x{:04x}", x.offset),
                         std::format("{} writes a partial sum in the combine block: only vaddps / vaddss may combine the {} partial sums", x.mnemonic,
                                     accs.size()));
                    broken = true;
                }
                break;
            }
            if (broken) continue;
            int best = -1;
            for (int r : holds) {
                std::array<int, 8> cnt{};
                int foreign = 0;
                T.leaves(v[size_t(r)], cnt, foreign);
                bool once = foreign == 0;
                for (size_t q = 0; q < 8; ++q) once &= cnt[q] == (q < accs.size() ? 1 : 0);
                if (once) {
                    best = r;
                    break;
                }
            }
            if (best < 0) {
                fail(R, "tier2.combine_congruence", where,
                     std::format("no register holds an add tree over all {} partial sums exactly once after the combine block", accs.size()));
                continue;
            }
            std::string regs;
            for (int r : accs) regs += std::format("{}ymm{}", regs.empty() ? "" : ", ", r);
            R.proofs.push_back(std::format("combine {}: partial sums {{{}}} reduce into ymm{} by {} only, every partial exactly once "
                                           "(QF_UF congruence, {} hash-consed terms)",
                                           where, regs, best, pd ? "vaddpd" : "vaddps", T.nodes.size()));
            ++R.obligations;
        }
    }

    // ---- (8) fp operations must be justified by the @wave ops ------------------------
    // The generic lowering maps fadd/ffma/reduce.add to vaddps/vfmadd231ps/vaddss; a
    // subtraction-family instruction (vsub*, vfmsub*, vfnmadd*, vfnmsub*) in the code needs an
    // fsub in @wave.
    void prove_fp_ops() {
        if (!M.wave_ssa) return;
        bool ir_sub = false;
        walk(M.wave->body, [&](const Stmt& st, size_t) {
            if (auto d = parse_def(st.head); d && d->op == "fsub") ir_sub = true;
        });
        size_t subs = 0;
        for (const XInst& x : X) {
            const bool vsub = x.vex && x.map == 1 && x.opc == 0x5C;
            const uint8_t lo = x.opc & 0x0F, hi = x.opc & 0xF0;
            // 0F38 x6/x7 vfmaddsub/vfmsubadd, xA/xB vfmsub, xC/xD vfnmadd, xE/xF vfnmsub (x = 9, A, B)
            const bool fms = x.vex && x.map == 2 && (hi == 0x90 || hi == 0xA0 || hi == 0xB0) && (lo == 0x06 || lo == 0x07 || lo >= 0x0A);
            if (!vsub && !fms) continue;
            ++subs;
            if (!ir_sub) {
                fail(R, "tier2.fp_op_unjustified", std::format("pc=0x{:04x}", x.offset),
                     std::format("{} subtracts, but @wave has no fsub: the code does not implement the @wave sum", x.mnemonic));
            }
        }
        R.proofs.push_back(std::format("fp ops: {} subtraction-family instructions, @wave fsub {}", subs, ir_sub ? "present" : "absent"));
        ++R.obligations;
    }
};

inline void verify_tier2(const UnitModel& M, std::span<const XInst> X, TierReport& R) {
    Tier2 t{M, X, R};
    t.scan_code();
    t.collect_chains();
    for (const auto& c : t.chains) t.prove_partition(c);
    t.prove_csr_rows();
    t.prove_affine();
    t.prove_tail_mask();
    t.prove_tail_mask_q();
    t.prove_lut();
    t.prove_reductions();
    t.prove_gathers();
    t.prove_combines();
    t.prove_fp_ops();
    if (t.affine_proven + t.affine_deferred) {
        R.proofs.push_back(std::format("affine_bounds witnesses: {} proven bit-precisely, {} outside the QF_BV fragment (kept as TCB-checked witnesses)",
                                       t.affine_proven, t.affine_deferred));
    }
    if (t.terminates_proven + t.terminates_deferred) {
        R.proofs.push_back(std::format("proof.terminates witnesses: {} proven >= the exact trip count ceil((ub - lb) / step) for all inputs, {} deferred",
                                       t.terminates_proven, t.terminates_deferred));
    }
    if (t.access_proven + t.access_deferred) {
        R.proofs.push_back(std::format("@wave memory operations: {} proven within their region extents (every active lane, no wrap), {} deferred",
                                       t.access_proven, t.access_deferred));
    }
    for (const auto& d : t.deferred_notes) R.proofs.push_back("  deferred: " + d);
    R.summary = std::format("{} obligations UNSAT ({} SAT calls, {} by AIG strash, {} conflicts, {} decisions, {} propagations)", R.obligations,
                            t.sat_calls, t.structural, t.conflicts, t.decisions, t.propagations);
}


// =====================================================================================
// TIER 3 -- inductive loop translation validation on the TCB listing CFG
// =====================================================================================
struct Cfg {
    struct Block {
        size_t first = 0, last = 0;  // instruction indices (inclusive)
        std::vector<size_t> succ, pred;
        bool reachable = false;
        bool reaches_ret = false;
    };
    std::vector<Block> blocks;
    std::vector<size_t> block_of;  // instruction index -> block
    std::map<size_t, size_t> index_of_pc;
    std::vector<std::vector<bool>> dom;  // dom[b][d]: d dominates b

    bool build(std::span<const XInst> X, std::string& err) {
        for (size_t i = 0; i < X.size(); ++i) index_of_pc[X[i].offset] = i;
        std::set<size_t> leaders{0};
        for (size_t i = 0; i < X.size(); ++i) {
            const XInst& x = X[i];
            if (x.flow == Flow::Jcc || x.flow == Flow::Jmp) {
                auto it = index_of_pc.find(size_t(x.target));
                if (it == index_of_pc.end()) {
                    err = std::format("branch at pc=0x{:04x} targets a non-boundary", x.offset);
                    return false;
                }
                leaders.insert(it->second);
            }
            if (x.flow != Flow::Seq && i + 1 < X.size()) leaders.insert(i + 1);
        }
        block_of.assign(X.size(), 0);
        for (auto it = leaders.begin(); it != leaders.end(); ++it) {
            auto nx = std::next(it);
            Block b;
            b.first = *it;
            b.last = (nx == leaders.end() ? X.size() : *nx) - 1;
            for (size_t i = b.first; i <= b.last; ++i) block_of[i] = blocks.size();
            blocks.push_back(b);
        }
        for (size_t bi = 0; bi < blocks.size(); ++bi) {
            const XInst& x = X[blocks[bi].last];
            auto add = [&](size_t to) {
                blocks[bi].succ.push_back(to);
                blocks[to].pred.push_back(bi);
            };
            if (x.flow == Flow::Jcc || x.flow == Flow::Jmp) add(block_of[index_of_pc[size_t(x.target)]]);
            if ((x.flow == Flow::Jcc || x.flow == Flow::Seq) && blocks[bi].last + 1 < X.size()) add(block_of[blocks[bi].last + 1]);
            if ((x.flow == Flow::Jcc || x.flow == Flow::Seq) && blocks[bi].last + 1 >= X.size()) {
                err = "control falls off the end of the unit";
                return false;
            }
        }
        // reachability
        std::vector<size_t> stack{0};
        blocks[0].reachable = true;
        while (!stack.empty()) {
            const size_t b = stack.back();
            stack.pop_back();
            for (size_t s : blocks[b].succ) {
                if (!blocks[s].reachable) {
                    blocks[s].reachable = true;
                    stack.push_back(s);
                }
            }
        }
        // dominators (iterative data flow)
        const size_t n = blocks.size();
        dom.assign(n, std::vector<bool>(n, true));
        dom[0].assign(n, false);
        dom[0][0] = true;
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t b = 1; b < n; ++b) {
                if (!blocks[b].reachable) continue;
                std::vector<bool> nd(n, true);
                bool any = false;
                for (size_t p : blocks[b].pred) {
                    if (!blocks[p].reachable) continue;
                    any = true;
                    for (size_t k = 0; k < n; ++k) nd[k] = nd[k] && dom[p][k];
                }
                if (!any) nd.assign(n, false);
                nd[b] = true;
                if (nd != dom[b]) {
                    dom[b] = std::move(nd);
                    changed = true;
                }
            }
        }
        return true;
    }
    bool dominates(size_t d, size_t b) const { return dom[b][d]; }
};

struct NaturalLoop {
    size_t header = 0;
    std::vector<size_t> latches;
    std::set<size_t> body;
};

// ---- nonzero-on-entry facts (bit r: GPR r nonzero as 64-bit; bit 16+r: low 32 bits nonzero) ----
inline uint32_t nz_bits(int r, int width) {
    if (r < 0 || r > 15) return 0;
    return width == 32 ? ((1u << r) | (1u << (16 + r))) : (1u << r);
}

// The register whose zero-ness decides ZF for the flag-setting instruction `f`, or -1.
inline std::pair<int, int> zf_register(const XInst& f) {
    const int ak = alu_kind(f);
    if (is_test(f) && !f.mem && (f.op == 0x84 || f.op == 0x85) && f.reg == f.rm) return {f.rm, f.opsize};
    if (ak >= 0 && ak != 2 && ak != 3 && ak != 7) {
        if (f.op < 0x40) {
            const unsigned form = f.op & 7u;
            if ((form == 0 || form == 1) && !f.mem) return {f.rm, f.opsize};
            if (form == 2 || form == 3) return {f.reg, f.opsize};
            if (form == 4 || form == 5) return {0, f.opsize};
            return {-1, 0};
        }
        if (!f.mem) return {f.rm, f.opsize};
        return {-1, 0};
    }
    if (ak == 7 && f.has_imm && f.imm == 0 && !f.mem && f.op != 0x3C && f.op != 0x3D) return {f.rm, f.opsize};
    if (is_shift(f) && !f.mem && (f.op == 0xD0 || f.op == 0xD1 || (f.has_imm && (f.imm & 63) != 0))) return {f.rm, f.opsize};
    if ((is_dec(f) || is_inc(f)) && !f.mem) return {f.rm, f.opsize};
    if (!f.vex && f.two_byte && f.op2 == 0xB8) return {f.reg, f.opsize};  // popcnt: ZF <=> source 0 <=> result 0
    return {-1, 0};
}

inline uint32_t nz_transfer(const XInst& x, uint32_t in) {
    const uint16_t d = gpr_defs(x);
    // mov r64, r64 copies the facts of its source
    if (!x.vex && !x.two_byte && !x.mem && x.opsize == 64 && (x.op == 0x89 || x.op == 0x8B)) {
        const int dst = x.op == 0x89 ? x.rm : x.reg, src = x.op == 0x89 ? x.reg : x.rm;
        const bool n64 = (in >> src) & 1u, n32 = (in >> (16 + src)) & 1u;
        in &= ~((1u << dst) | (1u << (16 + dst)));
        return in | (uint32_t(n64) << dst) | (uint32_t(n32) << (16 + dst));
    }
    for (int r = 0; r < 16; ++r) {
        if ((d >> r) & 1u) in &= ~nz_bits(r, 32);
    }
    // mov r, imm != 0
    if (!x.vex && !x.two_byte && x.op >= 0xB8 && x.op <= 0xBF && x.imm != 0) {
        in |= x.W ? nz_bits(x.embedded, 64) | ((x.imm & 0xFFFFFFFFll) ? nz_bits(x.embedded, 32) : 0u) : nz_bits(x.embedded, 32);
    }
    if (!x.vex && !x.two_byte && x.op == 0xC7 && !x.mem && x.imm != 0) {
        in |= x.W ? nz_bits(x.rm, 64) | ((x.imm & 0xFFFFFFFFll) ? nz_bits(x.rm, 32) : 0u) : nz_bits(x.rm, 32);
    }
    return in;
}

// ---- unsigned interval domain over the 16 GPRs (entry facts for ranking counters) ----
struct Itv {
    uint64_t lo = 0, hi = ~uint64_t(0);
    bool operator==(const Itv&) const = default;
    static Itv k(uint64_t v) { return Itv{v, v}; }
    bool fits32() const { return hi <= 0xFFFFFFFFull; }
};
using IState = std::array<Itv, 16>;

inline Itv itv_hull(const Itv& a, const Itv& b) { return Itv{std::min(a.lo, b.lo), std::max(a.hi, b.hi)}; }
inline Itv itv_w(const Itv& v, int w) {  // the value of a w-bit result, zero-extended
    if (w == 64) return v;
    if (v.fits32()) return v;
    return Itv{0, 0xFFFFFFFFull};
}
inline Itv itv_in(const Itv& v, int w) {  // the w-bit view of a register as an operand
    if (w == 64 || v.fits32()) return v;
    return Itv{0, 0xFFFFFFFFull};
}
inline Itv itv_add(const Itv& a, int64_t d, int w) {
    const uint64_t lim = w == 64 ? ~uint64_t(0) : 0xFFFFFFFFull;
    if (d >= 0) {
        const uint64_t ud = uint64_t(d);
        if (a.hi > lim - ud) return Itv{0, lim};
        return Itv{a.lo + ud, a.hi + ud};
    }
    const uint64_t ud = uint64_t(-(d + 1)) + 1;
    if (a.lo < ud) return Itv{0, lim};
    return Itv{a.lo - ud, a.hi - ud};
}

inline void itv_transfer(const XInst& x, IState& s) {
    const uint16_t defs = gpr_defs(x);
    const int w = x.opsize;
    std::optional<std::pair<int, Itv>> r;
    if (!x.vex && !x.two_byte) {
        const uint8_t op = x.op;
        const int ak = alu_kind(x);
        if (op >= 0xB8 && op <= 0xBF) {
            r = {x.embedded, Itv::k(x.W ? uint64_t(x.imm) : uint64_t(x.imm) & 0xFFFFFFFFull)};
        } else if (op == 0xC7 && !x.mem) {
            r = {x.rm, Itv::k(x.W ? uint64_t(x.imm) : uint64_t(x.imm) & 0xFFFFFFFFull)};
        } else if (op == 0x89 && !x.mem) {
            r = {x.rm, itv_w(itv_in(s[size_t(x.reg)], w), w)};
        } else if (op == 0x8B && !x.mem) {
            r = {x.reg, itv_w(itv_in(s[size_t(x.rm)], w), w)};
        } else if ((op == 0x31 || op == 0x33 || op == 0x29 || op == 0x2B) && !x.mem && x.reg == x.rm) {
            r = {x.rm, Itv::k(0)};
        } else if (op == 0x8D && x.m.base >= 0 && x.m.index < 0) {
            r = {x.reg, itv_w(itv_add(itv_in(s[size_t(x.m.base)], w), x.m.disp, w), w)};
        } else if (is_shift(x) && !x.mem && (x.digit == 5) && (op == 0xC1 || op == 0xD1)) {
            const unsigned k = op == 0xD1 ? 1u : unsigned(x.imm & (w == 64 ? 63 : 31));
            const Itv v = itv_in(s[size_t(x.rm)], w);
            r = {x.rm, Itv{v.lo >> k, v.hi >> k}};
        } else if (ak == 4 && x.has_imm && !x.mem && x.op >= 0x80) {
            const Itv v = itv_in(s[size_t(x.rm)], w);
            const uint64_t m = w == 64 ? uint64_t(x.imm) : uint64_t(x.imm) & 0xFFFFFFFFull;
            if (x.imm >= 0) {
                r = {x.rm, Itv{0, std::min(v.hi, m)}};
            } else if (const uint64_t low = ~m & (w == 64 ? ~uint64_t(0) : 0xFFFFFFFFull); is_pow2(low + 1)) {
                r = {x.rm, Itv{v.lo & m, v.hi & m}};  // clearing low bits is monotone
            }
        } else if ((ak == 0 || ak == 5) && x.has_imm && !x.mem && x.op >= 0x80) {
            r = {x.rm, itv_add(itv_in(s[size_t(x.rm)], w), ak == 0 ? x.imm : -x.imm, w)};
        } else if ((is_inc(x) || is_dec(x)) && !x.mem) {
            r = {x.rm, itv_add(itv_in(s[size_t(x.rm)], w), is_inc(x) ? 1 : -1, w)};
        } else if (x.two_byte == false && (op == 0x25 || op == 0x05 || op == 0x2D) && x.has_imm) {
            const Itv v = itv_in(s[0], w);
            if (op == 0x25 && x.imm >= 0) r = {0, Itv{0, std::min(v.hi, uint64_t(x.imm))}};
            else if (op != 0x25) r = {0, itv_add(v, op == 0x05 ? x.imm : -x.imm, w)};
        }
    } else if (!x.vex && x.two_byte && x.op2 == 0xB8) {
        r = {x.reg, Itv{0, uint64_t(w)}};  // popcnt
    }
    for (int q = 0; q < 16; ++q) {
        if ((defs >> q) & 1u) s[size_t(q)] = Itv{};
    }
    if (r && r->first >= 0 && r->first < 16 && ((defs >> r->first) & 1u)) s[size_t(r->first)] = r->second;
}

// Refines the interval state at the end of block `b` for the edge taken (`taken`) / not taken.
inline void itv_refine(std::span<const XInst> X, size_t first, size_t last, bool taken, IState& s) {
    const XInst& j = X[last];
    if (j.flow != Flow::Jcc) return;
    size_t fi = SIZE_MAX;
    for (size_t k = last; k-- > first;) {
        if (writes_flags(X[k])) {
            fi = k;
            break;
        }
    }
    if (fi == SIZE_MAX) return;
    const XInst& f = X[fi];
    auto clobbered = [&](int r) {
        for (size_t q = fi + 1; q < last; ++q) {
            if ((gpr_defs(X[q]) >> r) & 1u) return true;
        }
        return false;
    };
    const int w = f.opsize;
    // cmp r, imm  (unsigned conditions + equality)
    if (alu_kind(f) == 7 && f.has_imm && !f.mem && f.op >= 0x80 && !clobbered(f.rm)) {
        Itv& v = s[size_t(f.rm)];
        if (w == 32 && !v.fits32()) return;
        const uint64_t c = w == 64 ? uint64_t(f.imm) : uint64_t(f.imm) & 0xFFFFFFFFull;
        // normalise to "r < c" / "r <= c" / "r == c" holding on this edge
        int cc = j.cc;
        bool holds = taken;
        if (cc == 3 || cc == 7 || cc == 5) {
            cc ^= 1;
            holds = !holds;
        }
        if (cc == 2) {  // r < c
            if (holds) v.hi = c == 0 ? 0 : std::min(v.hi, c - 1);
            else v.lo = std::max(v.lo, c);
        } else if (cc == 6) {  // r <= c
            if (holds) v.hi = std::min(v.hi, c);
            else if (c != ~uint64_t(0)) v.lo = std::max(v.lo, c + 1);
        } else if (cc == 4) {  // r == c
            if (holds) v = Itv::k(c);
            else if (v.lo == c && c != ~uint64_t(0)) ++v.lo;
        }
        if (v.lo > v.hi) v = Itv{v.hi, v.hi};  // infeasible edge: keep a sound singleton
        return;
    }
    // ZF of a register-valued result
    if (j.cc == 4 || j.cc == 5) {
        const auto [r, rw] = zf_register(f);
        if (r < 0 || clobbered(r)) return;
        const bool zero = (j.cc == 4) == taken;
        Itv& v = s[size_t(r)];
        const bool exact = rw == 64 || v.fits32() || (writes_flags(f) && ((gpr_defs(f) >> r) & 1u));
        if (!exact) return;
        if (zero) v = Itv::k(0);
        else v.lo = std::max<uint64_t>(v.lo, 1);
    }
}

// CapOpId -> argument kinds: 'R' read buffer, 'W' written buffer, 'u' u64 (pointer arguments are paired with the
// following u64 length / capacity; cap.args_copy(idx, Out, cap) pairs Out with cap).
inline std::string_view cap_op_sig(uint32_t op) {
    switch (op) {
        case kOpStdioWrite: return "Ru";
        case kOpStdioRead: return "Wu";
        case kOpFsRead: return "RuWu";
        case kOpFsWrite: return "RuRu";
        case kOpClockNs: return "";
        case kOpArgsCopy: return "uWu";
        default: return "?";
    }
}
inline uint32_t cap_op_id(std::string_view name) {
    for (uint32_t op = kCapOpMin; op <= kCapOpMax; ++op) {
        if (name == cap_op_name(op)) return op;
    }
    return 0;
}

// ---- zero-trip abstract interpreter -------------------------------------------------
struct GV {
    // Phase 2.2: Stk = pointer into the stack (off relative to the entry rsp, which points at the caller's return
    // address); Ent = the entry value of Win64 non-volatile GPR `c` (callee-saved: must be restored at every ret).
    // Phase 2.4: Wdg = KernelCtx::watchdog_flag (the read-only 8-byte trip word cap.watchdog_poll() loads).
    enum K : uint8_t { Unk, Const, Ptr, Ctx, Rod, Stk, Ent, Wdg };
    K k = Unk;
    uint64_t c = 0;
    int region = -1;
    int64_t off = 0;
    bool unk_off = false;  // pointer into `region` at a data-dependent offset
    int16_t lo8 = -1;      // Phase 2.2: known low byte of an otherwise unknown value (setcc r8), -1 unknown
    bool operator==(const GV&) const = default;
    bool pointer() const { return k == Ptr || k == Ctx || k == Rod || k == Stk || k == Wdg; }
    static GV C(uint64_t v) { return GV{Const, v, -1, 0, false}; }
};
struct VV {
    std::array<int64_t, 8> lane{-1, -1, -1, -1, -1, -1, -1, -1};  // -1 unknown, else the 32-bit lane
    std::optional<GV> gpr;                                         // value moved in by vmovq/vmovd (round trip)
    bool operator==(const VV&) const = default;
};
struct Flags {
    int8_t zf = -1, cf = -1, sf = -1, of = -1;
    bool operator==(const Flags&) const = default;
};
struct AState {
    std::array<GV, 16> g{};
    std::array<VV, 16> v{};
    Flags f;
    // ---- Phase 2.2: stack frames, spill slots and direct calls ----
    struct CallFrame {
        size_t ret = 0;          // listing index to resume at
        int64_t rsp_off = 0;     // rsp (stack offset) right after the return address was pushed
        std::array<GV, 16> nv{};  // caller's non-volatile GPR values at the call (must survive the callee)
        uint16_t xclean = 0;     // caller's clean-xmm mask at the call
        bool operator==(const CallFrame&) const = default;
    };
    // (mutable: a checked stack write in TripRun::access() invalidates every overlapping slot record)
    mutable std::map<int64_t, GV> stk;                       // 8-byte GPR stack slots (offset -> value)
    mutable std::map<int64_t, std::pair<int64_t, VV>> vstk;  // vector stack slots (offset -> (bytes, value))
    mutable std::map<int64_t, int8_t> xtag;                  // 16-byte xmm save slots: offset -> saved xmmK (entry value)
    uint16_t xclean = 0xFFFF;                          // bit K: xmmK[127:0] still holds its entry value
    std::vector<CallFrame> calls;
    // Phase 2.4: the values stored to KernelCtx::cap_args[0..3] since the last `call __jot_cap_gate` (Unk: not stored)
    std::array<GV, 4> cap_args{};
    std::array<bool, 4> cap_set{};
    bool cap_failed = false;  // this path took a failing capability result (u64_max): the zero-trip oracle is the success oracle
    bool tripped = false;     // this path read a tripped cap.watchdog_poll()
    bool operator==(const AState&) const = default;
};

inline uint64_t wmask(int w) { return w >= 64 ? ~uint64_t(0) : ((uint64_t(1) << w) - 1); }
inline int8_t tv_not(int8_t a) { return a < 0 ? int8_t(-1) : int8_t(!a); }
inline int8_t tv_or(int8_t a, int8_t b) { return (a == 1 || b == 1) ? int8_t(1) : (a == 0 && b == 0) ? int8_t(0) : int8_t(-1); }
inline int8_t tv_and(int8_t a, int8_t b) { return (a == 0 || b == 0) ? int8_t(0) : (a == 1 && b == 1) ? int8_t(1) : int8_t(-1); }
inline int8_t tv_ne(int8_t a, int8_t b) { return (a < 0 || b < 0) ? int8_t(-1) : int8_t(a != b); }

inline int8_t eval_cc(int cc, const Flags& f) {
    switch (cc) {
        case 0x0: return f.of;
        case 0x1: return tv_not(f.of);
        case 0x2: return f.cf;
        case 0x3: return tv_not(f.cf);
        case 0x4: return f.zf;
        case 0x5: return tv_not(f.zf);
        case 0x6: return tv_or(f.cf, f.zf);
        case 0x7: return tv_and(tv_not(f.cf), tv_not(f.zf));
        case 0x8: return f.sf;
        case 0x9: return tv_not(f.sf);
        case 0xC: return tv_ne(f.sf, f.of);
        case 0xD: return tv_not(tv_ne(f.sf, f.of));
        case 0xE: return tv_or(f.zf, tv_ne(f.sf, f.of));
        case 0xF: return tv_and(tv_not(f.zf), tv_not(tv_ne(f.sf, f.of)));
        default: return -1;
    }
}

// Sparse byte coverage of one region: disjoint, non-adjacent half-open intervals [lo, hi).
// Sequential accesses merge into one interval, so the set stays tiny even for regions of
// 2^34 bytes (large-N probe runs).
class Cover {
public:
    void add(int64_t lo, int64_t hi) {
        if (lo >= hi) return;
        auto it = m_.upper_bound(lo);
        if (it != m_.begin()) {
            auto p = std::prev(it);
            if (p->second >= lo) {
                lo = p->first;
                hi = std::max(hi, p->second);
                it = m_.erase(p);
            }
        }
        while (it != m_.end() && it->first <= hi) {
            hi = std::max(hi, it->second);
            it = m_.erase(it);
        }
        m_.emplace(lo, hi);
    }
    // (first uncovered byte or -1, number of uncovered bytes) within [0, size)
    std::pair<int64_t, int64_t> gaps(int64_t size) const {
        int64_t first = -1, missing = 0, at = 0;
        for (const auto& [lo, hi] : m_) {
            if (lo >= size) break;
            if (lo > at) {
                if (first < 0) first = at;
                missing += lo - at;
            }
            at = std::max(at, hi);
        }
        if (at < size) {
            if (first < 0) first = at;
            missing += size - at;
        }
        return {first, missing};
    }

    // Phase 2.1 composite elements: only the bytes of declared fields are required (struct padding and enum
    // padding between tag and payload are never read). `req` is a sorted, disjoint list of [lo, hi) byte ranges
    // inside one es-byte element. Returns (first uncovered required byte or -1, number of uncovered required bytes)
    // within [0, size), in O(#intervals) (closed form per gap).
    std::pair<int64_t, int64_t> required_gaps(int64_t size, int64_t es, const std::vector<std::pair<int64_t, int64_t>>& req) const {
        int64_t per = 0;
        for (const auto& [lo, hi] : req) per += hi - lo;
        auto upto = [&](int64_t x) {  // required bytes in [0, x)
            int64_t n = (x / es) * per;
            const int64_t r = x % es;
            for (const auto& [lo, hi] : req) n += std::clamp<int64_t>(r - lo, 0, hi - lo);
            return n;
        };
        auto first_in = [&](int64_t a, int64_t b) -> int64_t {  // first required byte in [a, b), or -1
            const int64_t k = a / es, r = a % es;
            for (const auto& [lo, hi] : req) {
                if (hi > r) {
                    const int64_t at = k * es + std::max(lo, r);
                    return at < b ? at : -1;
                }
            }
            const int64_t at = (k + 1) * es + (req.empty() ? es : req.front().first);
            return at < b ? at : -1;
        };
        int64_t first = -1, missing = 0, at = 0;
        auto gap = [&](int64_t a, int64_t b) {
            if (a >= b) return;
            const int64_t m = upto(b) - upto(a);
            if (m <= 0) return;
            missing += m;
            if (first < 0) first = first_in(a, b);
        };
        for (const auto& [lo, hi] : m_) {
            if (lo >= size) break;
            gap(at, lo);
            at = std::max(at, hi);
        }
        gap(at, size);
        return {first, missing};
    }

private:
    std::map<int64_t, int64_t> m_;
};

// Abstract interpreter of the unit for ONE concrete trip count n with symbolic data.
//   n == 0 : the zero-trip base case. Every access must be provably inside its N = 0 extent
//            (or fully masked off), data-dependent addresses are rejected, the oracle is checked.
//   n  > 0 : bounded translation validation. Accesses at known offsets must be in bounds, and
//            (when control flow is data-independent) every byte of every read-only region must be
//            read and every byte of every region_mut region must be WRITTEN (a load of an output
//            does not discharge its write obligation): a skipped block is a coverage violation.
//            Accesses at data-dependent offsets (compaction cursors, LUT rows) are counted and
//            left to the Tier 2 witnesses / TCB.
//   probe : n far beyond the exhaustive range (e.g. 2^32 + 13) with a small step budget. A run that
//            exceeds the budget is inconclusive (truncated); a run that finishes must still cover
//            every region, so code that truncates the u64 trip count to 32 bits (and therefore
//            finishes almost immediately) is caught.
class TripRun {
public:
    // X is the entry function; a Phase 2.2 @module interprets its direct calls through M.xall (the whole buffer,
    // of which X is the prefix span 0).
    TripRun(const UnitModel& M, std::span<const XInst> X, uint64_t n, uint64_t step_budget = 0)
        : M_(M), X_(M.xall && M.spans.size() > 1 ? std::span<const XInst>(*M.xall) : X), n_(n), concrete_(n > 0),
          probe_(step_budget != 0), budget_(step_budget) {
        for (size_t i = 0; i < X_.size(); ++i) idx_[X_[i].offset] = i;
        ctx_bytes_ = M.kernel_ctx ? int64_t(sizeof(abi::KernelCtx)) : int64_t(sizeof(abi::FilterCtx));
        // Phase 2.4: a u64 parameter used as a region extent besides the trip count (cap_fs_checksum: PathLen) is
        // symbolic at N = 0 (a host buffer length equal to its region's extent parameter is in bounds for EVERY value)
        // and bound to a fixed sample in the concrete runs, so the bounded translation validation covers its region.
        pbind_.assign(M.params.size(), -1);
        if (M.phase24() && concrete_) {
            for (size_t pi = 0; pi < M.params.size(); ++pi) {
                const Param& p = M.params[pi];
                if (p.region || !p.u64 || int(pi) == M.trip) continue;
                for (const Param& q : M.params) {
                    if (q.region && trim(q.size_expr) == p.name) pbind_[pi] = kExtentSample;
                }
            }
        }
        for (const Param& p : M.params) {
            int64_t bytes = 0;
            if (p.region) {
                bytes = -1;
                IntEnv env{{M.trip_name(), int64_t(n)}};
                for (size_t pi = 0; pi < M.params.size(); ++pi) {
                    if (pbind_[pi] >= 0) env[M.params[pi].name] = pbind_[pi];
                }
                if (auto e = parse_ex(p.size_expr)) {
                    if (auto v = eval_int(*e, env); v && *v <= (int64_t(1) << 56) / int64_t(std::max<uint32_t>(p.elem_bytes, 1))) {
                        bytes = std::max<int64_t>(*v, 0) * int64_t(p.elem_bytes);
                    }
                }
                if (bytes < 0 && !concrete_) bytes = 0;  // unknown extent: nothing may be touched at N = 0
                if (bytes < 0) extents_known_ = false;
            }
            region_bytes_.push_back(bytes);
        }
        rcov_.assign(M.params.size(), Cover{});
        wcov_.assign(M.params.size(), Cover{});
        region_stores_.assign(M.params.size(), 0);
        dd_.assign(M.params.size(), false);
    }

    std::vector<std::string> violations;
    uint64_t steps = 0, paths = 0, region_reads = 0, region_writes = 0, ctx_reads = 0, rodata_reads = 0, masked_off = 0, prefetches = 0;
    uint64_t dd_accesses = 0, forks = 0;
    uint64_t stack_accesses = 0, calls_run = 0, frame_rets = 0;  // Phase 2.2
    uint64_t gate_calls = 0, wd_reads = 0, cap_arg_stores = 0, host_failure_paths = 0, tripped_rets = 0;  // Phase 2.4
    bool truncated = false;
    std::string oracle_note;
    bool oracle_checked = false;
    bool extents_known() const { return extents_known_; }

    // Coverage after a completed concrete run: read-only regions must be read in full and
    // region_mut regions written in full (reads and writes are tracked separately).
    std::vector<std::string> coverage_gaps(std::vector<std::string>& covered) const {
        std::vector<std::string> gaps;
        if (!concrete_ || forks != 0 || truncated || !violations.empty()) return gaps;
        for (size_t r = 0; r < M_.params.size(); ++r) {
            const Param& p = M_.params[r];
            if (!p.region || region_bytes_[r] <= 0 || dd_[r]) continue;
            if (const auto st = stated_ranges(p); !st.empty()) {
                // Phase 2.4: a region_mut whose ensures state explicit byte ranges (Out[0..8] == ..) owes exactly those
                const Cover& cv = wcov_[r];
                int64_t first = -1, missing = 0;
                for (const auto& [lo, hi] : st) {
                    for (int64_t b = lo; b < std::min(hi, region_bytes_[r]); ++b) {
                        if (cv.gaps(b + 1).second != cv.gaps(b).second) {
                            ++missing;
                            if (first < 0) first = b;
                        }
                    }
                }
                if (missing == 0) covered.push_back(std::format("{} (written: every byte its ensures state)", p.name));
                else gaps.push_back(std::format("{} stated byte(s) of region_mut {} are never written (first unwritten byte {})", missing, p.name, first));
                continue;
            }
            const auto req = required_ranges(p);
            const Cover& cv = p.mut ? wcov_[r] : rcov_[r];
            const auto [first, missing] = req.empty() ? cv.gaps(region_bytes_[r]) : cv.required_gaps(region_bytes_[r], int64_t(p.elem_bytes), req);
            if (missing == 0 && !req.empty()) {
                covered.push_back(std::format("{}{} (every field byte; padding exempt)", p.name, p.mut ? " (written)" : ""));
                continue;
            }
            if (missing == 0) {
                covered.push_back(p.mut ? p.name + " (written)" : p.name);
                continue;
            }
            const int64_t eb = int64_t(std::max<uint32_t>(p.elem_bytes, 1));
            if (p.mut) {
                gaps.push_back(std::format("{} of {} bytes of region_mut {} are never written (first unwritten byte {}, element {}; "
                                           "{} bytes of it are read, and a load does not discharge the write obligation)",
                                           missing, region_bytes_[r], p.name, first, first / eb,
                                           region_bytes_[r] - rcov_[r].gaps(region_bytes_[r]).second));
            } else {
                gaps.push_back(std::format("{} of {} bytes of {} are never read (first unread byte {}, element {})", missing, region_bytes_[r],
                                           p.name, first, first / eb));
            }
        }
        return gaps;
    }

    // Phase 2.4: absolute byte ranges [a * es, b * es) of a capability unit's region_mut named by its ensures clauses as
    // <name>[a..b] with literal bounds (cap_stdio_clock_report: Out[0..8], Out[8..16]); empty otherwise.
    std::vector<std::pair<int64_t, int64_t>> stated_ranges(const Param& p) const {
        std::vector<std::pair<int64_t, int64_t>> v;
        if (!M_.phase24() || !p.mut) return v;
        const std::string key = p.name + "[";
        for (const std::string& e : M_.ensures) {
            for (size_t at = e.find(key); at != std::string::npos; at = e.find(key, at + 1)) {
                if (at > 0 && is_ident_char(e[at - 1])) continue;
                const size_t close = e.find(']', at);
                const size_t dots = e.find("..", at);
                if (close == std::string::npos || dots == std::string::npos || dots > close) continue;
                const auto lo = tcb_detail::parse_uint(trim(std::string_view(e).substr(at + key.size(), dots - at - key.size())));
                const auto hi = tcb_detail::parse_uint(trim(std::string_view(e).substr(dots + 2, close - dots - 2)));
                if (lo && hi && *lo < *hi && *hi <= (uint64_t(1) << 32)) v.emplace_back(int64_t(*lo) * p.elem_bytes, int64_t(*hi) * p.elem_bytes);
            }
        }
        return v;
    }

    // Field byte ranges of a composite element (sorted, merged); empty for scalar elements. A read-only enum
    // region must have its tag and every variant's payload fields read; a region_mut enum its tag written.
    std::vector<std::pair<int64_t, int64_t>> required_ranges(const Param& p) const {
        std::vector<std::pair<int64_t, int64_t>> v;
        if (const StructDecl* sd = M_.types.find_struct(p.elem)) {
            for (const StructField& f : sd->fields) v.emplace_back(int64_t(f.offset), int64_t(f.offset + f.size));
        } else if (const EnumDecl* ed = M_.types.find_enum(p.elem)) {
            v.emplace_back(int64_t(ed->tag_offset), int64_t(ed->tag_offset + scalar_size(ed->tag_type)));
            if (!p.mut) {
                for (const EnumVariant& var : ed->variants) {
                    for (const EnumVariantField& f : var.fields) {
                        v.emplace_back(int64_t(ed->payload_offset + f.offset), int64_t(ed->payload_offset + f.offset + f.size));
                    }
                }
            }
        } else {
            return v;
        }
        std::ranges::sort(v);
        std::vector<std::pair<int64_t, int64_t>> out;
        for (const auto& r : v) {
            if (!out.empty() && r.first <= out.back().second) out.back().second = std::max(out.back().second, r.second);
            else out.push_back(r);
        }
        return out;
    }

    static constexpr int kNonvolatile[8] = {3, 5, 6, 7, 12, 13, 14, 15};
    static constexpr int64_t kStackWindow = 64 * 1024;  // generous: the TCB bounds frames / call graph to 4 KiB
    // Phase 2.2: at the unit's own ret every Win64 non-volatile GPR holds its entry value, xmm6..xmm15[127:0] hold
    // theirs and rsp is back at the caller's return address (spill-frame / @module units).
    void check_frame(size_t i, const AState& s) {
        if (!M_.cert_spill && M_.spans.empty()) return;
        ++frame_rets;
        if (!(s.g[4].k == GV::Stk && !s.g[4].unk_off && s.g[4].off == 0)) {
            violation(i, std::format("{} ret with rsp at stack offset {} (frame not released)", run_name(), s.g[4].off));
        }
        for (int r : kNonvolatile) {
            if (!(s.g[size_t(r)].k == GV::Ent && s.g[size_t(r)].c == uint64_t(r))) {
                violation(i, std::format("{} ret with non-volatile {} not restored to its entry value", run_name(), reg_name(r)));
            }
        }
        if ((s.xclean & 0xFFC0u) != 0xFFC0u) {
            for (int r = 6; r < 16; ++r) {
                if (!((s.xclean >> r) & 1u)) violation(i, std::format("{} ret with non-volatile xmm{} not restored", run_name(), r));
            }
        }
    }

    void run() {
        AState s0;
        s0.g[4] = GV{GV::Stk, 0, -1, 0, false};
        for (int r : kNonvolatile) s0.g[size_t(r)] = GV{GV::Ent, uint64_t(r), -1, 0, false};
        for (const auto& [name, reg] : M_.reg_in) {
            GV v;
            const int pi = M_.param_index(name);
            if (pi >= 0) {
                const Param& p = M_.params[size_t(pi)];
                if (pi == M_.trip) v = GV::C(n_);
                else if (p.region) v = GV{GV::Ptr, 0, pi, 0, false};
                else v = param_value(size_t(pi));
            } else if (name == "rodata") {
                v = GV{GV::Rod, 0, -1, 0, false};
            } else if (name == "ctx") {
                v = GV{GV::Ctx, 0, -1, 0, false};
            }
            s0.g[reg] = v;
        }
        std::vector<std::pair<size_t, AState>> work{{0, s0}};
        std::map<size_t, std::vector<AState>> seen;
        while (!work.empty()) {
            auto [i, s] = std::move(work.back());
            work.pop_back();
            auto& vs = seen[i];
            if (std::find(vs.begin(), vs.end(), s) != vs.end()) continue;
            if (vs.size() >= (concrete_ ? 4096u : 64u)) {
                if (probe_) {  // a probe only claims anything about runs that finish within its budget
                    truncated = true;
                    return;
                }
                violation(i, std::format("{} state explosion at one pc", run_name()));
                return;
            }
            vs.push_back(s);
            for (;;) {
                if (++steps > (probe_ ? budget_ : concrete_ || M_.const_extents() ? 6'000'000u : 200'000u)) {
                    if (probe_) {
                        truncated = true;
                        return;
                    }
                    violation(i, std::format("{} exploration budget exhausted{}", run_name(), concrete_ || M_.const_extents() ? "" : " (loop entered at N = 0?)"));
                    return;
                }
                const XInst& x = X_[i];
                if (x.flow == Flow::Ret) {
                    if (!s.calls.empty()) {  // Phase 2.2: return from a direct call into the caller
                        const AState::CallFrame cf = s.calls.back();
                        s.calls.pop_back();
                        if (!(s.g[4].k == GV::Stk && !s.g[4].unk_off && s.g[4].off == cf.rsp_off)) {
                            violation(i, std::format("callee ret with rsp at {} != {} (unbalanced callee frame)", s.g[4].off, cf.rsp_off));
                            return;
                        }
                        for (int r : kNonvolatile) {
                            if (!(s.g[size_t(r)] == cf.nv[size_t(r)])) {
                                violation(i, std::format("callee returns with non-volatile {} clobbered", reg_name(r)));
                                return;
                            }
                        }
                        if ((s.xclean & cf.xclean & 0xFFC0u) != (cf.xclean & 0xFFC0u)) {
                            violation(i, "callee returns with a non-volatile xmm6..xmm15 clobbered");
                            return;
                        }
                        s.g[4].off += 8;
                        i = cf.ret;
                        continue;
                    }
                    ++paths;
                    check_frame(i, s);
                    if (!concrete_ && !s.cap_failed) check_oracle(i, s);  // Phase 2.4: the oracle is the success oracle
                    if (s.tripped) ++tripped_rets;
                    break;
                }
                if (x.call && M_.cap_gate && x.target == int64_t(M_.cap_gate_off)) {  // Phase 2.4: the host behind the gate
                    std::vector<AState> outs;
                    if (!gate_call(i, s, outs)) return;
                    for (size_t k = 1; k < outs.size(); ++k) work.emplace_back(i + 1, std::move(outs[k]));
                    s = std::move(outs.front());
                    ++i;
                    continue;
                }
                if (x.call) {  // Phase 2.2 E8 rel32: push the return address, interpret the callee span
                    auto it = idx_.find(size_t(x.target));
                    if (it == idx_.end()) {
                        violation(i, "direct call target is not an instruction of the buffer");
                        return;
                    }
                    if (s.calls.size() >= 32 || !(s.g[4].k == GV::Stk && !s.g[4].unk_off)) {
                        violation(i, "direct call with an untracked stack pointer or nesting deeper than 32");
                        return;
                    }
                    s.g[4].off -= 8;
                    MemOperand ra;
                    ra.base = 4;
                    access(i, s, ra, 8, true);
                    s.calls.push_back(AState::CallFrame{i + 1, s.g[4].off, s.g, s.xclean});
                    ++calls_run;
                    i = it->second;
                    continue;
                }
                if (x.flow == Flow::Jmp) {
                    i = idx_.at(size_t(x.target));
                    continue;
                }
                if (x.flow == Flow::Jcc) {
                    const int8_t c = eval_cc(x.cc, s.f);
                    const size_t t = idx_.at(size_t(x.target));
                    if (c == 1) {
                        i = t;
                        continue;
                    }
                    if (c == 0) {
                        ++i;
                        continue;
                    }
                    ++forks;
                    if (concrete_) {  // data-dependent control flow: the bounded run ends here (no coverage claim)
                        truncated = true;
                        return;
                    }
                    work.emplace_back(t, s);  // zero-trip: explore both successors
                    work.emplace_back(i + 1, s);
                    break;
                }
                if (!x.vex && !x.two_byte && x.op == 0x8B && x.mem && x.opsize == 64 && x.W) {
                    if (auto a = address(s, x.m); a && a->base.k == GV::Wdg) {
                        // Phase 2.4 cap.watchdog_poll(): the trip word. Zero-trip explores both a clear and a tripped
                        // watchdog (every tripped path must still reach a canonical ret); concrete runs read it clear.
                        if (!access(i, s, x.m, 8, false)) return;
                        if (!concrete_) {
                            AState t = s;
                            wr(t, x.reg, GV::C(1), 64);
                            t.tripped = true;
                            work.emplace_back(i + 1, std::move(t));
                        }
                        wr(s, x.reg, GV::C(0), 64);
                        ++i;
                        continue;
                    }
                }
                exec_tracked(i, x, s);
                if (violations.size() >= 8) return;  // the first violations are the diagnostic; stop the run
                ++i;
                if (i >= X_.size()) {
                    violation(i - 1, "falls off the end");
                    return;
                }
            }
        }
    }

private:
    const UnitModel& M_;
    std::span<const XInst> X_;
    uint64_t n_ = 0;
    bool concrete_ = false;
    bool probe_ = false;    // large-N probe: budget overrun = inconclusive, not a violation
    uint64_t budget_ = 0;   // probe step budget
    bool extents_known_ = true;
    static constexpr int64_t kExtentSample = 13;  // Phase 2.4: concrete value of a non-trip extent parameter
    std::vector<int64_t> pbind_;                  // per parameter: bound concrete value (-1: none)
    std::map<size_t, size_t> idx_;
    int64_t ctx_bytes_ = 0;
    std::vector<int64_t> region_bytes_;
    std::vector<uint64_t> region_stores_;
    std::vector<Cover> rcov_, wcov_;  // per region: bytes read / bytes written (concrete runs)
    std::vector<bool> dd_;            // per region: accessed at a data-dependent offset

    std::string run_name() const { return concrete_ ? std::format("{} = {} run:", M_.trip_name(), n_) : std::string("zero-trip"); }

    void violation(size_t i, std::string m) {
        violations.push_back(std::format("pc=0x{:04x}: {}", i < X_.size() ? X_[i].offset : 0, std::move(m)));
    }

    // ---- values ------------------------------------------------------------------
    static GV rd(const AState& s, int r, int w) {
        if (r < 0 || r > 15) return GV{};
        const GV v = s.g[size_t(r)];
        if (w == 64) return v;
        if (v.k == GV::Const) return GV::C(v.c & wmask(w));
        if (w == 8 && v.lo8 >= 0) return GV::C(uint64_t(v.lo8));  // Phase 2.2: setcc r8 -> movzx r, r8
        return GV{};
    }
    static void wr(AState& s, int r, GV v, int w) {
        if (r < 0 || r > 15) return;
        GV& d = s.g[size_t(r)];
        if (w == 64) d = v;
        else if (w == 32) d = v.k == GV::Const ? GV::C(v.c & 0xFFFFFFFFull) : GV{};
        else if (d.k == GV::Const && v.k == GV::Const) d = GV::C((d.c & ~wmask(w)) | (v.c & wmask(w)));
        else if (w == 8 && v.k == GV::Const) {
            d = GV{};
            d.lo8 = int16_t(v.c & 0xFF);
        } else {
            d = GV{};
        }
    }
    static void set_flags_logic(AState& s, GV r, int w) {
        if (r.k == GV::Const) {
            s.f = Flags{int8_t((r.c & wmask(w)) == 0), 0, int8_t((r.c >> (w - 1)) & 1u), 0};
        } else {
            s.f = Flags{-1, 0, -1, 0};
        }
    }
    static GV add_sub(AState& s, GV a, GV b, int w, bool sub, bool flags) {
        GV r;
        if (a.k == GV::Const && b.k == GV::Const) {
            const uint64_t m = wmask(w), x = a.c & m, y = b.c & m;
            const uint64_t res = (sub ? x - y : x + y) & m;
            r = GV::C(res);
            if (flags) {
                const bool sx = (x >> (w - 1)) & 1u, sy = (y >> (w - 1)) & 1u, sr = (res >> (w - 1)) & 1u;
                const bool cf = sub ? (x < y) : (res < x);
                const bool of = sub ? (sx != sy && sr != sx) : (sx == sy && sr != sx);
                s.f = Flags{int8_t(res == 0), int8_t(cf), int8_t(sr), int8_t(of)};
            }
            return r;
        }
        if (flags) s.f = Flags{};
        if (w == 64) {
            if (!sub && a.pointer() && b.k == GV::Const) {
                a.off += int64_t(b.c);
                return a;
            }
            if (!sub && b.pointer() && a.k == GV::Const) {
                b.off += int64_t(a.c);
                return b;
            }
            if (sub && a.pointer() && b.k == GV::Const) {
                a.off -= int64_t(b.c);
                return a;
            }
            if (sub && a.pointer() && b.pointer() && a.k == b.k && a.region == b.region && !a.unk_off && !b.unk_off) {
                return GV::C(uint64_t(a.off - b.off));
            }
            if (a.pointer() && !b.pointer()) {  // pointer +/- data-dependent amount
                a.unk_off = true;
                return a;
            }
            if (!sub && b.pointer() && !a.pointer()) {
                b.unk_off = true;
                return b;
            }
        }
        return GV{};
    }

    struct Addr {
        GV base;
        bool known = true;
        int64_t off = 0;
    };
    static std::optional<Addr> address(const AState& s, const MemOperand& m) {
        if (m.base < 0) return std::nullopt;
        Addr a;
        a.base = s.g[size_t(m.base)];
        if (!a.base.pointer()) return std::nullopt;
        a.off = a.base.off + m.disp;
        if (a.base.unk_off) a.known = false;
        if (m.index >= 0 && !m.vsib) {
            const GV ix = s.g[size_t(m.index)];
            if (ix.k == GV::Const) a.off += int64_t(ix.c) * m.scale;
            else a.known = false;
        }
        return a;
    }
    std::string where_name(const Addr& a) const {
        if (a.base.k == GV::Stk) return "stack";
        if (a.base.k == GV::Ctx) return "ctx";
        if (a.base.k == GV::Rod) return "rodata";
        if (a.base.region >= 0 && size_t(a.base.region) < M_.params.size()) return M_.params[size_t(a.base.region)].name;
        return "?";
    }

    // Checks one memory access. lane_mask: optional per-lane activity (-1 unknown, 0 off, 1 on), 4-byte lanes.
    bool access(size_t i, const AState& s, const MemOperand& m, int64_t width, bool write, const std::array<int8_t, 8>* lane_mask = nullptr) {
        if (lane_mask) {
            bool any = false;
            for (int8_t b : *lane_mask) any |= b != 0;
            if (!any) {
                ++masked_off;
                return true;  // fault-suppressed: no lane touches memory
            }
        }
        auto a = address(s, m);
        if (!a) {
            violation(i, std::format("{} through an address that is not a region/ctx/rodata pointer ({})", write ? "store" : "load", run_name()));
            return false;
        }
        if (!a->known && a->base.k == GV::Stk) {
            violation(i, std::format("{} the stack at a data-dependent offset", write ? "store to" : "load from"));
            return false;
        }
        if (!a->known) {
            if (!concrete_) {
                violation(i, std::format("{} {} at a data-dependent offset on the zero-trip path", write ? "store to" : "load from", where_name(*a)));
                return false;
            }
            if (write && a->base.k != GV::Ptr) {
                violation(i, std::format("store to {} at a data-dependent offset", where_name(*a)));
                return false;
            }
            if (write && !M_.params[size_t(a->base.region)].mut) {
                violation(i, std::format("store to read-only region {}", M_.params[size_t(a->base.region)].name));
                return false;
            }
            if (a->base.k == GV::Ptr) dd_[size_t(a->base.region)] = true;
            ++dd_accesses;
            return true;  // bounds of data-dependent offsets: Tier 2 witnesses + TCB
        }
        auto in_extent = [&](int64_t lo, int64_t w, int64_t limit) { return lo >= 0 && lo + w <= limit; };
        // Lanes whose mask is data-dependent: at N = 0 they must be in bounds like active lanes;
        // in concrete runs they are left to the Tier 2 masked(...) witnesses (counted below).
        bool dd_lanes = false;
        if (lane_mask && concrete_) {
            for (int l = 0; l < 8 && l * 4 < width; ++l) dd_lanes |= (*lane_mask)[size_t(l)] < 0;
        }
        auto check_lanes = [&](int64_t limit) {
            if (!lane_mask) return in_extent(a->off, width, limit);
            for (int l = 0; l < 8 && l * 4 < width; ++l) {
                const int8_t act = (*lane_mask)[size_t(l)];
                if ((act == 1 || (act < 0 && !concrete_)) && !in_extent(a->off + 4 * l, 4, limit)) return false;
            }
            return true;
        };
        if (dd_lanes) {
            ++dd_accesses;
            if (a->base.k == GV::Ptr) dd_[size_t(a->base.region)] = true;
        }
        switch (a->base.k) {
            case GV::Stk: {
                // Phase 2.2 frames: every stack access lies below the caller's return address and within the window.
                if (a->off + width > 0 || a->off < -kStackWindow) {
                    violation(i, std::format("{} stack offset {} ({} B) outside the unit's own frames", write ? "store to" : "load from", a->off, width));
                    return false;
                }
                if (write) {  // invalidate every overlapping slot record
                    auto overlaps = [&](int64_t lo, int64_t n) { return lo < a->off + width && a->off < lo + n; };
                    std::erase_if(s.stk, [&](const auto& e) { return overlaps(e.first, 8); });
                    std::erase_if(s.vstk, [&](const auto& e) { return overlaps(e.first, e.second.first); });
                    std::erase_if(s.xtag, [&](const auto& e) { return overlaps(e.first, 16); });
                }
                ++stack_accesses;
                return true;
            }
            case GV::Ctx:
                if (write && M_.cap_gate && width == 8 && a->off >= abi::kCtxCapArgsOffset && a->off + width <= abi::kCtxCapArgsOffset + 32 &&
                    (a->off - abi::kCtxCapArgsOffset) % 8 == 0) {
                    ++cap_arg_stores;  // Phase 2.4: KernelCtx::cap_args[0..3], the only unit-writable context words
                    return true;
                }
                if (write || !check_lanes(ctx_bytes_)) {
                    violation(i, std::format("{} ctx+{} ({} B) outside the immutable {}-byte context", write ? "store to" : "load from", a->off, width,
                                             ctx_bytes_));
                    return false;
                }
                if (M_.kernel_ctx && a->off + width > int64_t(abi::kKernelCtxLegacyBytes)) {
                    // Phase 2.4 capability block: a pure unit never touches it; a capability unit reads only the watchdog
                    // flag pointer (and only under @cap.grant(.. watchdog ..)).
                    const bool wd = a->off == abi::kCtxWatchdogFlagOffset && width == 8 && (M_.ir_caps & kCapWatchdog) != 0;
                    if (!wd) {
                        violation(i, std::format("load from ctx+{} ({} B): the Phase 2.4 capability block is {} (@cap.grant({}))", a->off, width,
                                                 M_.phase24() ? "not readable by the unit except KernelCtx::watchdog_flag" : "never touched by a pure unit",
                                                 cap_mask_text(M_.ir_caps)));
                        return false;
                    }
                }
                ++ctx_reads;
                return true;
            case GV::Wdg:
                if (write || a->off != 0 || width != 8) {
                    violation(i, std::format("{} the watchdog flag +{} ({} B): cap.watchdog_poll() is exactly one 8-byte read of *watchdog_flag",
                                             write ? "store to" : "load from", a->off, width));
                    return false;
                }
                ++wd_reads;
                return true;
            case GV::Rod:
                if (write || !check_lanes(int64_t(sizeof(abi::JotRodata)))) {
                    violation(i, std::format("{} rodata+{} ({} B) outside the read-only pool", write ? "store to" : "load from", a->off, width));
                    return false;
                }
                ++rodata_reads;
                return true;
            case GV::Ptr: {
                const size_t r = size_t(a->base.region);
                if (write && !M_.params[r].mut) {
                    violation(i, std::format("store to read-only region {}", M_.params[r].name));
                    return false;
                }
                if (!check_lanes(region_bytes_[r])) {
                    violation(i, std::format("{} {}+{} ({} B) but {} has {} bytes at {} = {}", write ? "store to" : "load from", M_.params[r].name,
                                             a->off, width, M_.params[r].name, region_bytes_[r], M_.trip_name(), n_));
                    return false;
                }
                if (concrete_) {
                    // reads and writes are separate obligations: a load of Y never covers a store to Y
                    Cover& c = write ? wcov_[r] : rcov_[r];
                    const int64_t lim = region_bytes_[r];
                    if (!lane_mask) {
                        c.add(std::clamp<int64_t>(a->off, 0, lim), std::clamp<int64_t>(a->off + width, 0, lim));
                    } else {
                        for (int l = 0; l < 8 && l * 4 < width; ++l) {
                            if ((*lane_mask)[size_t(l)] != 1) continue;
                            const int64_t at = a->off + 4 * l;
                            c.add(std::clamp<int64_t>(at, 0, lim), std::clamp<int64_t>(at + std::min<int64_t>(4, width - 4 * l), 0, lim));
                        }
                    }
                }
                if (write) {
                    ++region_writes;
                    ++region_stores_[r];
                } else {
                    ++region_reads;
                }
                return true;
            }
            default: return false;
        }
    }

    // Phase 2.4: a non-trip scalar parameter -- its sample (concrete runs, extent parameters) or, in a capability unit,
    // the symbolic value "parameter pi" (Unk tagged with region = pi: equal to itself under register moves only).
    GV param_value(size_t pi) const {
        if (pi < pbind_.size() && pbind_[pi] >= 0) return GV::C(uint64_t(pbind_[pi]));
        if (M_.phase24() && pi < M_.params.size() && M_.params[pi].u64) return GV{GV::Unk, 0, int(pi), 0, false};
        return GV{};
    }

    // Phase 2.4: `call __jot_cap_gate` against the abstract host. The TCB proved `mov ecx, <CapOpId>` immediately precedes
    // the call and that the op is granted; here: rsp is 16-byte aligned at the call with the gate's 48 B (return address +
    // `sub rsp, 40`) inside the frame window, rdx == &KernelCtx, ecx a known CapOpId, every argument slot of the operation
    // stored since the previous gate call, buffer arguments region pointers (written buffers into a region_mut) whose
    // lengths lie inside the region extent (a known constant, or exactly the region's own extent parameter). Outcomes: the
    // success value (stdio_write / fs_write: the length; stdio_read / fs_read: the capacity in concrete runs, 0 for a
    // known zero capacity, else unknown; clock_ns / args_copy: unknown) and, at N = 0, also the failure sentinel u64_max.
    // Every Win64 volatile register, xmm0..5, the upper ymm lanes and the flags are clobbered; the stack below rsp too.
    bool gate_call(size_t i, AState& s, std::vector<AState>& outs) {
        ++gate_calls;
        const GV sp = s.g[4];
        if (!(sp.k == GV::Stk && !sp.unk_off)) {
            violation(i, "call __jot_cap_gate with an untracked stack pointer");
            return false;
        }
        if ((((sp.off - 8) % 16) + 16) % 16 != 0) {
            violation(i, std::format("call __jot_cap_gate with rsp at entry{:+}: not 16-byte aligned (the gate's `sub rsp, 40` keeps the "
                                     "dispatcher aligned only from an aligned call site)",
                                     sp.off));
            return false;
        }
        MemOperand ra, home;
        ra.base = home.base = 4;
        ra.disp = -8;
        home.disp = -48;
        if (!access(i, s, ra, 8, true) || !access(i, s, home, 40, true)) return false;  // the gate's 48 B stay in the frame window
        if (!(s.g[2].k == GV::Ctx && !s.g[2].unk_off && s.g[2].off == 0)) {
            violation(i, "call __jot_cap_gate without rdx == &KernelCtx");
            return false;
        }
        if (s.g[1].k != GV::Const) {
            violation(i, "call __jot_cap_gate with an unknown ecx (CapOpId)");
            return false;
        }
        const uint32_t op = uint32_t(s.g[1].c);
        const std::string_view sig = cap_op_sig(op);
        if (sig == "?" || (required_cap_bit(op) & M_.ir_caps) == 0) {
            violation(i, std::format("call __jot_cap_gate with ecx = {}: not a CapOpId granted by @cap.grant({})", op, cap_mask_text(M_.ir_caps)));
            return false;
        }
        const std::string name = std::format("cap.{}", cap_op_name(op));
        for (size_t k = 0; k < sig.size(); ++k) {
            if (!s.cap_set[k]) {
                violation(i, std::format("{}: KernelCtx::cap_args[{}] not stored before call __jot_cap_gate", name, k));
                return false;
            }
        }
        std::optional<uint64_t> cap_len;  // known capacity of the written buffer (success value of a read)
        for (size_t k = 0; k < sig.size(); ++k) {
            if (sig[k] == 'u') continue;
            const GV b = s.cap_args[k];
            const GV len = k + 1 < 4 ? s.cap_args[k + 1] : GV{};
            if (b.k != GV::Ptr || b.region < 0 || size_t(b.region) >= M_.params.size()) {
                violation(i, std::format("{}: argument {} is not a region pointer", name, k));
                return false;
            }
            const size_t r = size_t(b.region);
            const Param& P = M_.params[r];
            const bool write = sig[k] == 'W';
            if (write && !P.mut) {
                violation(i, std::format("{}: the host writes argument {} but {} is a read-only region", name, k, P.name));
                return false;
            }
            const int pi = M_.param_index(trim(P.size_expr));
            const bool own_extent = len.k == GV::Unk && pi >= 0 && len.region == pi && P.elem_bytes == 1 && !b.unk_off && b.off == 0;
            if (len.k == GV::Const && !b.unk_off && region_bytes_[r] >= 0) {
                if (b.off < 0 || uint64_t(b.off) + len.c > uint64_t(region_bytes_[r]) || len.c > uint64_t(region_bytes_[r])) {
                    violation(i, std::format("{}: buffer {}+{} of {} B exceeds {} ({} B at {})", name, P.name, b.off, len.c, P.name, region_bytes_[r],
                                             run_name()));
                    return false;
                }
                if (concrete_) {  // the host reads / fills the whole buffer in the modeled success outcome
                    Cover& c = write ? wcov_[r] : rcov_[r];
                    c.add(b.off, b.off + int64_t(len.c));
                }
                if (write) cap_len = len.c;
            } else if (!own_extent) {
                if (!concrete_ || region_bytes_[r] >= 0) {
                    violation(i, std::format("{}: the length of buffer {} is neither a constant inside its extent nor {}'s own extent parameter",
                                             name, P.name, P.name));
                    return false;
                }
                dd_[r] = true;
                ++dd_accesses;
            }
        }
        GV ok;
        switch (op) {
            case kOpStdioWrite: ok = s.cap_args[1]; break;
            case kOpFsWrite: ok = s.cap_args[3]; break;
            case kOpStdioRead:
            case kOpFsRead:
                if (cap_len && (concrete_ || *cap_len == 0)) ok = GV::C(*cap_len);
                break;
            default: break;  // clock_ns, args_copy: unknown
        }
        if (ok.k == GV::Unk) ok = GV{};  // a symbolic parameter value is not the result
        auto clobber = [&](AState& t, GV rax) {
            t.g[0] = rax;
            for (int r : {1, 2, 8, 9, 10, 11}) t.g[size_t(r)] = GV{};
            for (size_t r = 0; r < 16; ++r) {
                for (size_t l = r < 6 ? 0 : 4; l < 8; ++l) t.v[r].lane[l] = -1;
                if (r < 6) t.v[r].gpr.reset();
            }
            t.xclean = uint16_t(t.xclean & 0xFFC0u);
            t.f = Flags{};
            t.cap_set = {};
        };
        AState good = s;
        clobber(good, ok);
        outs.push_back(std::move(good));
        if (!concrete_ && op != kOpClockNs) {  // the failing outcome (permission / quota / bounds / sandbox / io): u64_max
            AState bad = s;
            clobber(bad, GV::C(~uint64_t(0)));
            bad.cap_failed = true;
            ++host_failure_paths;
            outs.push_back(std::move(bad));
        }
        return true;
    }

    GV load_gpr(size_t i, const AState& s, const MemOperand& m, int w) {
        if (!access(i, s, m, w / 8, false)) return GV{};
        auto a = address(s, m);
        if (!a || !a->known) return GV{};
        if (a->base.k == GV::Stk) {
            auto it = s.stk.find(a->off);
            return it != s.stk.end() && w == 64 ? it->second : GV{};
        }
        if (a->base.k == GV::Ctx && w == 64) {
            if (M_.kernel_ctx) {
                if (a->off == 0) return GV{GV::Rod, 0, -1, 0, false};
                if (a->off == abi::kCtxWatchdogFlagOffset && M_.phase24()) return GV{GV::Wdg, 0, -1, 0, false};
                if (a->off >= abi::kCtxArgOffset && (a->off - abi::kCtxArgOffset) % 8 == 0) {
                    const size_t pi = size_t((a->off - abi::kCtxArgOffset) / 8);
                    if (pi < M_.params.size()) {
                        if (int(pi) == M_.trip) return GV::C(n_);
                        if (M_.params[pi].region) return GV{GV::Ptr, 0, int(pi), 0, false};
                        return param_value(pi);
                    }
                }
            } else if (a->off == int64_t(offsetof(abi::FilterCtx, rodata))) {
                return GV{GV::Rod, 0, -1, 0, false};
            }
            return GV{};
        }
        if (a->base.k == GV::Rod) {
            uint64_t v = 0;
            std::memcpy(&v, reinterpret_cast<const uint8_t*>(&abi::kRodata) + a->off, size_t(w / 8));
            return GV::C(v & wmask(w));
        }
        return GV{};
    }
    VV load_vec(size_t i, const AState& s, const MemOperand& m, int64_t width, bool upper_zero) {
        VV out;
        if (upper_zero) {
            for (int l = 4; l < 8; ++l) out.lane[size_t(l)] = 0;
        }
        if (!access(i, s, m, width, false)) return out;
        auto a = address(s, m);
        if (a && a->known && a->base.k == GV::Stk) {  // Phase 2.2 spill slot reload
            if (auto it = s.vstk.find(a->off); it != s.vstk.end() && it->second.first >= width) {
                for (int l = 0; l * 4 < width && l < 8; ++l) out.lane[size_t(l)] = it->second.second.lane[size_t(l)];
            }
            return out;
        }
        if (a && a->known && a->base.k == GV::Rod) {
            for (int l = 0; l * 4 < width && l < 8; ++l) {
                uint32_t v = 0;
                std::memcpy(&v, reinterpret_cast<const uint8_t*>(&abi::kRodata) + a->off + 4 * l, 4);
                out.lane[size_t(l)] = v;
            }
        }
        return out;
    }

    GV operand(size_t i, const AState& s, const XInst& x, bool use_rm, int w) {
        if (use_rm) {
            if (x.mem) return load_gpr(i, s, x.m, w);
            return rd(s, x.rm, w);
        }
        return rd(s, x.reg, w);
    }
    void store_or_write(size_t i, AState& s, const XInst& x, GV v, int w) {
        if (x.mem) {
            if (access(i, s, x.m, w / 8, true) && w == 64) {
                if (auto a = address(s, x.m); a && a->known && a->base.k == GV::Stk) s.stk[a->off] = v;
                if (auto a = address(s, x.m); a && a->known && a->base.k == GV::Ctx && a->off >= abi::kCtxCapArgsOffset) {
                    const size_t k = size_t((a->off - abi::kCtxCapArgsOffset) / 8);
                    if (k < 4) {
                        s.cap_args[k] = v;
                        s.cap_set[k] = true;
                    }
                }
            }
        } else {
            wr(s, x.rm, v, w);
        }
    }

    static VV unknown_vec(bool l256) {
        VV v;
        if (!l256) {
            for (int l = 4; l < 8; ++l) v.lane[size_t(l)] = 0;
        }
        return v;
    }
    static float lf(int64_t v) { return std::bit_cast<float>(uint32_t(v)); }
    static int64_t lb(float f) { return int64_t(std::bit_cast<uint32_t>(f)); }
    // Phase 2.1 binary64 lanes: qword lane q is the dword pair (2q, 2q+1), unknown if either half is.
    static std::optional<double> qd(const VV& v, int q) {
        const int64_t lo = v.lane[size_t(2 * q)], hi = v.lane[size_t(2 * q + 1)];
        if (lo < 0 || hi < 0) return std::nullopt;
        return std::bit_cast<double>(uint64_t(lo) | (uint64_t(hi) << 32));
    }
    static std::optional<uint64_t> qu(const VV& v, int q) {
        const int64_t lo = v.lane[size_t(2 * q)], hi = v.lane[size_t(2 * q + 1)];
        if (lo < 0 || hi < 0) return std::nullopt;
        return uint64_t(lo) | (uint64_t(hi) << 32);
    }
    static void put_q(VV& v, int q, std::optional<uint64_t> bits) {
        v.lane[size_t(2 * q)] = bits ? int64_t(*bits & 0xFFFFFFFFull) : -1;
        v.lane[size_t(2 * q + 1)] = bits ? int64_t(*bits >> 32) : -1;
    }
    static void put_d(VV& v, int q, std::optional<double> d) { put_q(v, q, d ? std::optional<uint64_t>(std::bit_cast<uint64_t>(*d)) : std::nullopt); }
    // qword lane activity (MSB of each qword, i.e. of its high dword) expanded to the 8 dword lanes access() checks
    static std::array<int8_t, 8> qlane_active(const VV& m) {
        std::array<int8_t, 8> a{};
        for (int q = 0; q < 4; ++q) {
            const int64_t hi = m.lane[size_t(2 * q + 1)];
            const int8_t act = hi < 0 ? int8_t(-1) : int8_t((uint64_t(hi) >> 31) & 1u);
            a[size_t(2 * q)] = act;
            a[size_t(2 * q + 1)] = act;
        }
        return a;
    }

    // Phase 2.2: exec + xmm6..xmm15 save / restore tracking. vmovaps [rsp+d], xmmK of a still-clean xmmK tags the
    // slot; vmovaps xmmK, [rsp+d] from a slot tagged K restores K; any other write to a vector register dirties it.
    void exec_tracked(size_t i, const XInst& x, AState& s) {
        const bool xmm_mov = x.vex && x.map == 1 && x.pp == 0 && !x.L && x.mem && x.reg >= 0 && x.reg < 16;
        std::optional<int64_t> slot;
        if (xmm_mov && (x.opc == 0x28 || x.opc == 0x29)) {
            if (auto a = address(s, x.m); a && a->known && a->base.k == GV::Stk) slot = a->off;
        }
        const bool save = slot && x.opc == 0x29 && ((s.xclean >> x.reg) & 1u);
        bool restore = false;
        if (slot && x.opc == 0x28) {
            auto it = s.xtag.find(*slot);
            restore = it != s.xtag.end() && it->second == x.reg;
        }
        exec(i, x, s);
        if (save) s.xtag[*slot] = int8_t(x.reg);
        if (const int d = x86_vec_dst(x); d >= 0 && d < 16) {
            if (restore && d == x.reg) s.xclean = uint16_t(s.xclean | (1u << d));
            else s.xclean = uint16_t(s.xclean & ~(1u << d));
        }
    }

    // ---- one instruction ---------------------------------------------------------
    void exec(size_t i, const XInst& x, AState& s) {
        if (x.vex) {
            exec_vex(i, x, s);
            return;
        }
        const int w = x.opsize;
        if (x.two_byte) {
            const uint8_t o2 = x.op2;
            if (o2 == 0x1F || o2 == 0xAE) return;
            if (o2 == 0x18) {
                ++prefetches;  // non-faulting hint
                return;
            }
            if (o2 == 0xB8) {  // popcnt
                const GV src = operand(i, s, x, true, w);
                if (src.k == GV::Const) {
                    wr(s, x.reg, GV::C(uint64_t(std::popcount(src.c & wmask(w)))), w);
                    s.f = Flags{int8_t((src.c & wmask(w)) == 0), 0, 0, 0};
                } else {
                    wr(s, x.reg, GV{}, w);
                    s.f = Flags{-1, 0, 0, 0};
                }
                return;
            }
            if (o2 == 0xB6 || o2 == 0xB7) {
                const GV src = operand(i, s, x, true, o2 == 0xB6 ? 8 : 16);
                wr(s, x.reg, src, w);
                return;
            }
            if (o2 >= 0x40 && o2 <= 0x4F) {
                const int8_t c = eval_cc(x.cc, s.f);
                const GV src = operand(i, s, x, true, w);
                if (c == 1) wr(s, x.reg, src, w);
                else if (c < 0 && !(src == rd(s, x.reg, w))) wr(s, x.reg, GV{}, w);
                else if (c == 0 && w == 32) wr(s, x.reg, rd(s, x.reg, 32), 32);
                return;
            }
            if (o2 >= 0x90 && o2 <= 0x9F) {
                const int8_t c = eval_cc(x.cc, s.f);
                if (x.mem) access(i, s, x.m, 1, true);
                else wr(s, x.rm, c < 0 ? GV{} : GV::C(uint64_t(c)), 8);
                return;
            }
            // imul / movsx / bsf / bsr / tzcnt / lzcnt / bswap: value unknown
            if (x.mem) access(i, s, x.m, w / 8, false);
            const uint16_t d = gpr_defs(x);
            for (int r = 0; r < 16; ++r) {
                if ((d >> r) & 1u) wr(s, r, GV{}, 64);
            }
            if (writes_flags(x)) s.f = Flags{};
            return;
        }
        const uint8_t op = x.op;
        const int ak = alu_kind(x);
        if (ak >= 0) {
            GV a, b;
            bool dst_rm = true;
            if (op < 0x40) {
                const unsigned form = op & 7u;
                if (form <= 1) {
                    a = operand(i, s, x, true, w);
                    b = rd(s, x.reg, w);
                } else if (form <= 3) {
                    a = rd(s, x.reg, w);
                    b = operand(i, s, x, true, w);
                    dst_rm = false;
                } else {
                    a = rd(s, 0, w);
                    b = GV::C(uint64_t(x.imm));
                }
                if (form >= 4) {
                    dst_rm = false;
                }
            } else {
                a = operand(i, s, x, true, w);
                b = GV::C(uint64_t(x.imm));
            }
            const bool same_reg = !x.mem && x.op < 0x40 && (op & 7u) <= 3u && x.reg == x.rm;
            GV r;
            switch (ak) {
                case 0: r = add_sub(s, a, b, w, false, true); break;
                case 5: case 7:
                    r = same_reg ? GV::C(0) : add_sub(s, a, b, w, true, true);
                    if (same_reg) s.f = Flags{1, 0, 0, 0};
                    break;
                case 4: case 1: case 6:
                    if (ak == 6 && same_reg) r = GV::C(0);
                    else if (a.k == GV::Const && b.k == GV::Const) r = GV::C(ak == 4 ? (a.c & b.c) : ak == 1 ? (a.c | b.c) : (a.c ^ b.c));
                    else if (ak == 4 && b.k == GV::Const && (b.c & wmask(w)) == 0) r = GV::C(0);
                    else if (ak == 4 && w == 64 && a.pointer() && b.k == GV::Const) {
                        r = a;  // aligning a pointer: same region, offset depends on the (unknown) base address
                        r.unk_off = true;
                    }
                    set_flags_logic(s, r, w);
                    break;
                default: s.f = Flags{}; break;  // adc / sbb
            }
            if (ak == 7) return;  // cmp: flags only
            if (op < 0x40 && (op & 7u) >= 4u) {
                wr(s, 0, r, w);
                return;
            }
            if (dst_rm) store_or_write(i, s, x, r, w);
            else wr(s, x.reg, r, w);
            return;
        }
        if (is_test(x)) {
            GV a, b;
            if (op == 0xA8 || op == 0xA9) {
                a = rd(s, 0, w);
                b = GV::C(uint64_t(x.imm));
            } else if (op == 0xF6 || op == 0xF7) {
                a = operand(i, s, x, true, w);
                b = GV::C(uint64_t(x.imm));
            } else {
                a = operand(i, s, x, true, w);
                b = rd(s, x.reg, w);
            }
            GV r;
            if (a.k == GV::Const && b.k == GV::Const) r = GV::C(a.c & b.c);
            set_flags_logic(s, r, w);
            return;
        }
        switch (op) {
            case 0x88: case 0x89: store_or_write(i, s, x, rd(s, x.reg, w), w); return;
            case 0x8A: case 0x8B: wr(s, x.reg, operand(i, s, x, true, w), w); return;
            case 0xC6: case 0xC7: store_or_write(i, s, x, GV::C(uint64_t(x.imm) & wmask(w)), w); return;
            case 0x8D: {  // lea: address arithmetic, no memory access
                GV r;
                if (x.m.base >= 0) {
                    r = s.g[size_t(x.m.base)];
                    if (x.m.index >= 0) {
                        const GV ix = s.g[size_t(x.m.index)];
                        if (ix.k == GV::Const) r = add_sub(s, r, GV::C(ix.c * uint64_t(x.m.scale)), 64, false, false);
                        else r = add_sub(s, r, GV{}, 64, false, false);  // pointer + data-dependent index
                    }
                    r = add_sub(s, r, GV::C(uint64_t(x.m.disp)), 64, false, false);
                }
                wr(s, x.reg, r, w);
                return;
            }
            case 0x63: {
                const GV src = operand(i, s, x, true, 32);
                wr(s, x.reg, src.k == GV::Const ? GV::C(uint64_t(int64_t(int32_t(uint32_t(src.c))))) : GV{}, w);
                return;
            }
            case 0x90: case 0xC3: return;
            case 0x98: {
                const GV a = rd(s, 0, 32);
                wr(s, 0, a.k == GV::Const ? GV::C(uint64_t(int64_t(int32_t(uint32_t(a.c))))) : GV{}, 64);
                return;
            }
            case 0x99: wr(s, 2, GV{}, 64); return;
            case 0xC0: case 0xC1: case 0xD0: case 0xD1: case 0xD2: case 0xD3: {
                const GV a = operand(i, s, x, true, w);
                int64_t cnt = -1;
                if (op == 0xC0 || op == 0xC1) cnt = x.imm & (w == 64 ? 63 : 31);
                else if (op == 0xD0 || op == 0xD1) cnt = 1;
                else if (s.g[1].k == GV::Const) cnt = int64_t(s.g[1].c & (w == 64 ? 63u : 31u));
                GV r;
                if (cnt == 0) return;
                if (a.k == GV::Const && cnt > 0) {
                    const uint64_t v = a.c & wmask(w);
                    uint64_t res = 0;
                    int8_t cf = -1;
                    if (x.digit == 4) {
                        res = (v << cnt) & wmask(w);
                        cf = int8_t((v >> (w - cnt)) & 1u);
                    } else if (x.digit == 5) {
                        res = v >> cnt;
                        cf = int8_t((v >> (cnt - 1)) & 1u);
                    } else if (x.digit == 7) {
                        const int64_t sv = w == 64 ? int64_t(v) : int64_t(int32_t(uint32_t(v)));
                        res = uint64_t(sv >> cnt) & wmask(w);
                        cf = int8_t((v >> (cnt - 1)) & 1u);
                    } else {
                        r = GV{};
                        s.f = Flags{};
                        store_or_write(i, s, x, r, w);
                        return;
                    }
                    r = GV::C(res);
                    s.f = Flags{int8_t(res == 0), cf, int8_t((res >> (w - 1)) & 1u), -1};
                } else {
                    s.f = Flags{};
                }
                store_or_write(i, s, x, r, w);
                return;
            }
            case 0xF6: case 0xF7: {
                if (x.digit == 2 || x.digit == 3) {
                    const GV a = operand(i, s, x, true, w);
                    GV r;
                    if (a.k == GV::Const) r = GV::C(x.digit == 2 ? ~a.c : (~a.c + 1));
                    if (x.digit == 3) s.f = a.k == GV::Const ? Flags{int8_t((r.c & wmask(w)) == 0), int8_t((a.c & wmask(w)) != 0), -1, -1} : Flags{};
                    store_or_write(i, s, x, r, w);
                    return;
                }
                if (x.mem) access(i, s, x.m, w / 8, false);
                wr(s, 0, GV{}, 64);
                wr(s, 2, GV{}, 64);
                s.f = Flags{};
                return;
            }
            case 0xFE: case 0xFF: {
                const GV a = operand(i, s, x, true, w);
                const int8_t cf = s.f.cf;
                GV r = add_sub(s, a, GV::C(1), w, x.digit == 1, true);
                s.f.cf = cf;  // inc / dec preserve CF
                store_or_write(i, s, x, r, w);
                return;
            }
            case 0x69: case 0x6B: {
                const GV a = operand(i, s, x, true, w);
                wr(s, x.reg, a.k == GV::Const ? GV::C((a.c * uint64_t(x.imm)) & wmask(w)) : GV{}, w);
                s.f = Flags{};
                return;
            }
            case 0x86: case 0x87: {
                const GV a = operand(i, s, x, true, w), b = rd(s, x.reg, w);
                store_or_write(i, s, x, b, w);
                wr(s, x.reg, a, w);
                return;
            }
            default: break;
        }
        if (op >= 0x50 && op <= 0x5F) {  // Phase 2.2 push / pop r64 (canonical frame prologue / epilogue)
            if (!(s.g[4].k == GV::Stk && !s.g[4].unk_off)) {
                violation(i, "push / pop with an untracked stack pointer");
                return;
            }
            MemOperand top;
            top.base = 4;
            if (op <= 0x57) {
                const GV v = s.g[size_t(x.embedded)];
                s.g[4].off -= 8;
                if (access(i, s, top, 8, true)) s.stk[s.g[4].off] = v;
            } else {
                GV v;
                if (access(i, s, top, 8, false)) {
                    if (auto it = s.stk.find(s.g[4].off); it != s.stk.end()) v = it->second;
                }
                s.g[4].off += 8;
                s.g[size_t(x.embedded)] = v;
            }
            return;
        }
        if (op >= 0xB0 && op <= 0xBF) {
            wr(s, x.embedded, GV::C(uint64_t(x.imm) & wmask(op >= 0xB8 ? (x.W ? 64 : 32) : 8)), op >= 0xB8 ? (x.W ? 64 : 32) : 8);
            return;
        }
        if (op >= 0x91 && op <= 0x97) {
            std::swap(s.g[0], s.g[size_t(x.embedded)]);
            if (!x.W) {
                wr(s, 0, s.g[0], 32);
                wr(s, x.embedded, s.g[size_t(x.embedded)], 32);
            }
            return;
        }
        violation(i, std::format("zero-trip interpreter has no semantics for '{}'", x.mnemonic));
    }

    std::array<int8_t, 8> lane_active(const VV& m) const {
        std::array<int8_t, 8> a{};
        for (int l = 0; l < 8; ++l) a[size_t(l)] = m.lane[size_t(l)] < 0 ? int8_t(-1) : int8_t((uint64_t(m.lane[size_t(l)]) >> 31) & 1u);
        return a;
    }

    void exec_vex(size_t i, const XInst& x, AState& s) {
        const bool L = x.L;
        auto vreg = [&](int r) -> VV& { return s.v[size_t(r & 15)]; };
        auto src_rm = [&](int64_t width) -> VV {
            if (x.mem) return load_vec(i, s, x.m, width, !L);
            VV v = vreg(x.rm);
            if (!L) {
                for (int l = 4; l < 8; ++l) v.lane[size_t(l)] = v.lane[size_t(l)] < 0 ? -1 : v.lane[size_t(l)];
            }
            return v;
        };
        auto finish = [&](VV v) {
            if (!L) {
                for (int l = 4; l < 8; ++l) v.lane[size_t(l)] = 0;
            }
            v.gpr.reset();
            return v;
        };
        auto lanewise = [&](const VV& a, const VV& b, auto f) {
            VV r;
            for (int l = 0; l < 8; ++l) {
                if (a.lane[size_t(l)] >= 0 && b.lane[size_t(l)] >= 0) r.lane[size_t(l)] = f(a.lane[size_t(l)], b.lane[size_t(l)]);
            }
            return finish(r);
        };
        const int64_t packed = L ? 32 : 16;
        if (x.map == 1) {
            const uint8_t o = x.opc;
            if (o == 0x77) {  // vzeroupper
                for (auto& v : s.v) {
                    for (int l = 4; l < 8; ++l) v.lane[size_t(l)] = 0;
                }
                return;
            }
            const bool int_mov = (o == 0x6F || o == 0x7F) && x.pp >= 1;  // vmovdqa (66) / vmovdqu (F3)
            const bool scalar = x.pp >= 2 && !int_mov;
            const int64_t sw = x.pp == 3 ? 8 : 4;
            if ((o == 0x10 || o == 0x28 || (o == 0x6F && int_mov)) && !scalar) {
                vreg(x.reg) = finish(src_rm(packed));
                return;
            }
            if (o == 0x2B && x.pp == 0 && x.mem) {  // vmovntps m256, ymm (non-temporal store)
                access(i, s, x.m, packed, true);
                return;
            }
            if ((o == 0x11 || o == 0x29 || (o == 0x7F && int_mov)) && !scalar) {
                if (x.mem) {
                    if (access(i, s, x.m, packed, true)) {
                        if (auto a = address(s, x.m); a && a->known && a->base.k == GV::Stk) s.vstk[a->off] = {packed, vreg(x.reg)};
                    }
                } else {
                    vreg(x.rm) = finish(vreg(x.reg));
                }
                return;
            }
            if ((o == 0x10 || o == 0x11) && scalar) {
                if (o == 0x10 && x.mem) {
                    VV v = load_vec(i, s, x.m, sw, true);
                    for (int l = int(sw / 4); l < 8; ++l) v.lane[size_t(l)] = 0;
                    vreg(x.reg) = v;
                } else if (o == 0x11 && x.mem) {
                    access(i, s, x.m, sw, true);
                } else {
                    const int dst = o == 0x10 ? x.reg : x.rm, src = o == 0x10 ? x.rm : x.reg;
                    VV v = vreg(x.vvvv);
                    v.lane[0] = vreg(src).lane[0];
                    if (sw == 8) v.lane[1] = vreg(src).lane[1];
                    vreg(dst) = finish(v);
                }
                return;
            }
            if (o == 0x6E && x.pp == 1) {  // vmovd/q xmm, r/m
                const int w = x.W ? 64 : 32;
                const GV g = x.mem ? load_gpr(i, s, x.m, w) : rd(s, x.rm, w);
                VV v;
                for (auto& l : v.lane) l = 0;
                if (g.k == GV::Const) {
                    v.lane[0] = int64_t(g.c & 0xFFFFFFFFull);
                    if (w == 64) v.lane[1] = int64_t(g.c >> 32);
                } else {
                    v.lane[0] = -1;
                    if (w == 64) v.lane[1] = -1;
                }
                v.gpr = g;
                vreg(x.reg) = v;
                return;
            }
            if (o == 0x7E && x.pp == 1) {  // vmovd/q r/m, xmm
                const int w = x.W ? 64 : 32;
                const VV& v = vreg(x.reg);
                GV g;
                if (v.gpr && w == 64) g = *v.gpr;
                else if (v.lane[0] >= 0 && (w == 32 || v.lane[1] >= 0)) g = GV::C(uint64_t(v.lane[0]) | (w == 64 ? uint64_t(v.lane[1]) << 32 : 0));
                if (x.mem) access(i, s, x.m, w / 8, true);
                else wr(s, x.rm, g, w);
                return;
            }
            if (o == 0x50) {  // vmovmskps
                const VV& v = vreg(x.rm);
                uint64_t m = 0;
                bool known = true;
                for (int l = 0; l < (L ? 8 : 4); ++l) {
                    if (v.lane[size_t(l)] < 0) known = false;
                    else m |= ((uint64_t(v.lane[size_t(l)]) >> 31) & 1u) << l;
                }
                wr(s, x.reg, known ? GV::C(m) : GV{}, 32);
                return;
            }
            if ((o == 0x57 || o == 0xEF) && !x.mem && x.vvvv == x.rm) {  // xor self -> 0
                VV v;
                for (auto& l : v.lane) l = 0;
                vreg(x.reg) = v;
                return;
            }
            if (o == 0x76 && x.pp == 1 && !x.mem && x.vvvv == x.rm) {  // vpcmpeqd self -> all ones
                VV v;
                for (auto& l : v.lane) l = 0xFFFFFFFFll;
                vreg(x.reg) = finish(v);
                return;
            }
            if (x.opc == 0x2E || x.opc == 0x2F) {  // (u)comiss / (u)comisd: flags only
                if (x.mem) access(i, s, x.m, x.pp == 1 ? 8 : 4, false);
                s.f = Flags{};
                return;
            }
            if (o == 0x7E && x.pp == 2) {  // vmovq xmm, xmm/m64 (upper 64 + 128 bits zeroed)
                VV v;
                for (auto& l : v.lane) l = 0;
                const VV src = x.mem ? load_vec(i, s, x.m, 8, true) : vreg(x.rm);
                v.lane[0] = src.lane[0];
                v.lane[1] = src.lane[1];
                vreg(x.reg) = v;
                return;
            }
            const VV a = x.vvvv >= 0 ? vreg(x.vvvv) : VV{};
            // ---- Phase 2.1: binary64 packed (66) / scalar (F2) arithmetic on dword-pair lanes ----
            const bool dbl = (x.pp == 1 || x.pp == 3) && (o == 0x58 || o == 0x59 || o == 0x5C || o == 0x5D || o == 0x5E || o == 0x5F || o == 0x51);
            if (dbl) {
                const bool sd = x.pp == 3;
                const VV b = src_rm(sd ? 8 : packed);
                auto dop = [&](std::optional<double> p, std::optional<double> q) -> std::optional<double> {
                    if (!q || (o != 0x51 && !p)) return std::nullopt;
                    switch (o) {
                        case 0x58: return *p + *q;
                        case 0x59: return *p * *q;
                        case 0x5C: return *p - *q;
                        case 0x5E: return *p / *q;
                        case 0x5D: return *p < *q ? *p : *q;  // vminpd: second operand on equality / NaN
                        case 0x5F: return *p > *q ? *p : *q;
                        case 0x51: return std::sqrt(*q);
                        default: return std::nullopt;
                    }
                };
                VV r;
                if (sd) {  // lane 0 computed, lane 1 from vvvv (vsqrtsd too)
                    r = a;
                    put_d(r, 0, dop(qd(a, 0), qd(b, 0)));
                } else {
                    for (int q = 0; q < (L ? 4 : 2); ++q) put_d(r, q, dop(qd(a, q), qd(b, q)));
                }
                vreg(x.reg) = finish(r);
                return;
            }
            if (o == 0x51 && (x.pp == 0 || x.pp == 2)) {  // vsqrtps / vsqrtss
                const VV b = src_rm(x.pp == 2 ? 4 : packed);
                VV r = x.pp == 2 ? a : VV{};
                for (int l = 0; l < (x.pp == 2 ? 1 : 8); ++l) {
                    r.lane[size_t(l)] = b.lane[size_t(l)] < 0 ? -1 : lb(std::sqrt(lf(b.lane[size_t(l)])));
                }
                vreg(x.reg) = finish(r);
                return;
            }
            if ((o == 0xC6 || o == 0x14 || o == 0x15) && x.pp == 1) {  // vshufpd / vunpcklpd / vunpckhpd (per 128-bit half)
                const VV b = src_rm(packed);
                VV r;
                for (int h = 0; h < (L ? 2 : 1); ++h) {
                    int qa = 0, qb = 0;
                    if (o == 0xC6) {
                        qa = int((x.imm >> (2 * h)) & 1);
                        qb = int((x.imm >> (2 * h + 1)) & 1);
                    } else {
                        qa = qb = o == 0x15 ? 1 : 0;
                    }
                    put_q(r, 2 * h, qu(a, 2 * h + qa));
                    put_q(r, 2 * h + 1, qu(b, 2 * h + qb));
                }
                vreg(x.reg) = finish(r);
                return;
            }
            if (o == 0x58 || o == 0x59 || o == 0x5C || o == 0x5D || o == 0x5E || o == 0x5F || o == 0x54 || o == 0x56 || o == 0x57 || o == 0x66 ||
                o == 0x76 || o == 0xFE || o == 0xFA || o == 0xDB || o == 0xEB || o == 0xEF || o == 0xC6) {
                const VV b = src_rm(scalar ? sw : packed);
                VV r;
                if (o == 0xC6 && x.pp == 0) {
                    const int im = int(x.imm);
                    for (int h = 0; h < (L ? 2 : 1); ++h) {
                        r.lane[size_t(4 * h + 0)] = a.lane[size_t(4 * h + (im & 3))];
                        r.lane[size_t(4 * h + 1)] = a.lane[size_t(4 * h + ((im >> 2) & 3))];
                        r.lane[size_t(4 * h + 2)] = b.lane[size_t(4 * h + ((im >> 4) & 3))];
                        r.lane[size_t(4 * h + 3)] = b.lane[size_t(4 * h + ((im >> 6) & 3))];
                    }
                    vreg(x.reg) = finish(r);
                    return;
                }
                auto fop = [&](int64_t p, int64_t q) -> int64_t {
                    const float fp = lf(p), fq = lf(q);
                    switch (o) {
                        case 0x58: return lb(fp + fq);
                        case 0x59: return lb(fp * fq);
                        case 0x5C: return lb(fp - fq);
                        case 0x5E: return lb(fp / fq);
                        case 0x5D: return lb(fp < fq ? fp : fq);
                        case 0x5F: return lb(fp > fq ? fp : fq);
                        case 0x54: case 0xDB: return p & q;
                        case 0x56: case 0xEB: return p | q;
                        case 0x57: case 0xEF: return p ^ q;
                        case 0x66: return int32_t(uint32_t(p)) > int32_t(uint32_t(q)) ? 0xFFFFFFFFll : 0;
                        case 0x76: return p == q ? 0xFFFFFFFFll : 0;
                        case 0xFE: return int64_t(uint32_t(p + q));
                        case 0xFA: return int64_t(uint32_t(p - q));
                        default: return -1;
                    }
                };
                if (scalar) {
                    r = a;
                    r.lane[0] = (a.lane[0] >= 0 && b.lane[0] >= 0) ? fop(a.lane[0], b.lane[0]) : -1;
                    vreg(x.reg) = finish(r);
                } else {
                    vreg(x.reg) = lanewise(a, b, fop);
                }
                return;
            }
            // other map-1 ops (vcmpps, vsqrt*, conversions, unpck, vpshufd, shifts): unknown result
            if (x.mem) access(i, s, x.m, scalar ? sw : packed, false);
            if (x.reg >= 0 && o != 0x72) vreg(x.reg) = unknown_vec(L);
            else if (o == 0x72 && x.vvvv >= 0) vreg(x.vvvv) = unknown_vec(L);
            return;
        }
        if (x.map == 2) {
            const uint8_t o = x.opc;
            if (o == 0x92) {  // vgatherdps dst(reg), [base + vsib*scale + disp], mask(vvvv)
                const auto act = lane_active(vreg(x.vvvv));
                bool any = false;
                for (int8_t b : act) any |= b != 0;
                if (!any) {
                    ++masked_off;
                } else {
                    violation(i, "vgatherdps with a possibly active mask on the zero-trip path");
                }
                VV z;
                for (auto& l : z.lane) l = 0;
                vreg(x.vvvv) = finish(z);  // the gather clears its mask
                if (any) vreg(x.reg) = unknown_vec(L);
                return;
            }
            // vmaskmovpd (2D / 2F) and vpmaskmovq (8C / 8E, W = 1) gate whole qword lanes on the qword MSB
            const bool qmask = o == 0x2D || o == 0x2F || ((o == 0x8C || o == 0x8E) && x.W);
            if (o == 0x2C || o == 0x2D || o == 0x8C) {  // masked loads
                const auto act = qmask ? qlane_active(vreg(x.vvvv)) : lane_active(vreg(x.vvvv));
                access(i, s, x.m, packed, false, &act);
                VV r;
                for (int l = 0; l < 8; ++l) r.lane[size_t(l)] = act[size_t(l)] == 0 ? 0 : -1;
                vreg(x.reg) = finish(r);
                return;
            }
            if (o == 0x2E || o == 0x2F || o == 0x8E) {  // masked stores
                const auto act = qmask ? qlane_active(vreg(x.vvvv)) : lane_active(vreg(x.vvvv));
                access(i, s, x.m, packed, true, &act);
                return;
            }
            if (o == 0x59 || (o == 0x19 && !x.W)) {  // vpbroadcastq / vbroadcastsd
                std::optional<uint64_t> q;
                if (x.mem) q = qu(load_vec(i, s, x.m, 8, true), 0);
                else q = qu(vreg(x.rm), 0);
                VV r;
                for (int k = 0; k < 4; ++k) put_q(r, k, q);
                vreg(x.reg) = finish(r);
                return;
            }
            if (o == 0x25) {  // vpmovsxdq: 2 / 4 dwords -> sign-extended qwords
                const VV b = x.mem ? load_vec(i, s, x.m, L ? 16 : 8, true) : vreg(x.rm);
                VV r;
                for (int k = 0; k < (L ? 4 : 2); ++k) {
                    const int64_t d = b.lane[size_t(k)];
                    put_q(r, k, d < 0 ? std::nullopt : std::optional<uint64_t>(uint64_t(int64_t(int32_t(uint32_t(d))))));
                }
                vreg(x.reg) = finish(r);
                return;
            }
            if (o == 0x37) {  // vpcmpgtq: signed qword compare
                const VV b = src_rm(packed);
                const VV a = vreg(x.vvvv);
                VV r;
                for (int k = 0; k < (L ? 4 : 2); ++k) {
                    const auto p = qu(a, k), q = qu(b, k);
                    put_q(r, k, p && q ? std::optional<uint64_t>(int64_t(*p) > int64_t(*q) ? ~uint64_t(0) : 0) : std::nullopt);
                }
                vreg(x.reg) = finish(r);
                return;
            }
            if (o == 0x99 || o == 0xA9 || o == 0xB9) {  // scalar FMA ss / sd: lane 0 only, the rest of dst kept
                const bool sd = x.W;
                const VV b = src_rm(sd ? 8 : 4);
                const VV a = vreg(x.vvvv);
                VV r = vreg(x.reg);
                if (sd) {
                    const auto p = qd(a, 0), q = qd(b, 0), c = qd(vreg(x.reg), 0);
                    std::optional<double> v;
                    if (p && q && c) v = o == 0xB9 ? std::fma(*p, *q, *c) : o == 0xA9 ? std::fma(*c, *p, *q) : std::fma(*c, *q, *p);
                    put_d(r, 0, v);
                } else {
                    const int64_t p = a.lane[0], q = b.lane[0], c = r.lane[0];
                    r.lane[0] = (p < 0 || q < 0 || c < 0) ? -1
                                : o == 0xB9               ? lb(std::fma(lf(p), lf(q), lf(c)))
                                : o == 0xA9               ? lb(std::fma(lf(c), lf(p), lf(q)))
                                                          : lb(std::fma(lf(c), lf(q), lf(p)));
                }
                for (int l = 4; l < 8; ++l) r.lane[size_t(l)] = 0;  // VEX.128 scalar op zeroes bits 255:128
                r.gpr.reset();
                vreg(x.reg) = r;
                return;
            }
            if (o == 0x58 || o == 0x18) {  // vpbroadcastd / vbroadcastss
                int64_t v0 = -1;
                if (x.mem) v0 = load_vec(i, s, x.m, 4, true).lane[0];
                else v0 = vreg(x.rm).lane[0];
                VV r;
                for (auto& l : r.lane) l = v0;
                vreg(x.reg) = finish(r);
                return;
            }
            if (o == 0x98 || o == 0xA8 || o == 0xB8) {  // packed FMA: only vfmadd231 dst += a*b is modelled exactly
                const VV b = src_rm(packed);
                const VV a = vreg(x.vvvv);
                VV acc = vreg(x.reg);
                VV r;
                if (x.W) {  // vfmadd*pd: binary64 lanes
                    for (int k = 0; k < (L ? 4 : 2); ++k) {
                        const auto p = qd(a, k), q = qd(b, k), c = qd(acc, k);
                        std::optional<double> v;
                        if (p && q && c) v = o == 0xB8 ? std::fma(*p, *q, *c) : o == 0xA8 ? std::fma(*c, *p, *q) : std::fma(*c, *q, *p);
                        put_d(r, k, v);
                    }
                    vreg(x.reg) = finish(r);
                    return;
                }
                for (int l = 0; l < 8; ++l) {
                    const int64_t p = a.lane[size_t(l)], q = b.lane[size_t(l)], c = acc.lane[size_t(l)];
                    if (p < 0 || q < 0 || c < 0) continue;
                    if (o == 0xB8) r.lane[size_t(l)] = lb(std::fma(lf(p), lf(q), lf(c)));
                    else if (o == 0xA8) r.lane[size_t(l)] = lb(std::fma(lf(c), lf(p), lf(q)));
                    else r.lane[size_t(l)] = lb(std::fma(lf(c), lf(q), lf(p)));
                }
                vreg(x.reg) = finish(r);
                return;
            }
            if (o == 0x16) {  // vpermps
                const VV b = src_rm(packed);
                const VV idx = vreg(x.vvvv);
                VV r;
                for (int l = 0; l < 8; ++l) {
                    if (idx.lane[size_t(l)] >= 0) r.lane[size_t(l)] = b.lane[size_t(idx.lane[size_t(l)] & 7)];
                }
                vreg(x.reg) = finish(r);
                return;
            }
            if (o == 0x31) {  // vpmovzxbd
                if (x.mem) access(i, s, x.m, L ? 8 : 4, false);
                vreg(x.reg) = unknown_vec(L);
                return;
            }
            if (o == 0xF2 || o == 0xF5 || o == 0xF7) {  // BMI GPR ops
                if (x.mem) access(i, s, x.m, x.W ? 8 : 4, false);
                wr(s, x.reg, GV{}, x.W ? 64 : 32);
                if (o != 0xF7) s.f = Flags{};
                return;
            }
            if (x.mem) access(i, s, x.m, packed, false);
            vreg(x.reg) = unknown_vec(L);
            return;
        }
        // map 3
        const uint8_t o = x.opc;
        if (o == 0x19 || o == 0x39) {  // vextractf128 / vextracti128 r/m, ymm, imm
            if (x.mem) {
                access(i, s, x.m, 16, true);
                return;
            }
            const VV src = vreg(x.reg);
            VV r;
            const int h = int(x.imm & 1);
            for (int l = 0; l < 4; ++l) r.lane[size_t(l)] = src.lane[size_t(4 * h + l)];
            for (int l = 4; l < 8; ++l) r.lane[size_t(l)] = 0;
            vreg(x.rm) = r;
            return;
        }
        if (o == 0x4A && x.is4 >= 0) {  // vblendvps dst, a(vvvv), b(rm), mask(is4)
            const VV b = src_rm(packed);
            const VV a = vreg(x.vvvv);
            const auto act = lane_active(vreg(x.is4));
            VV r;
            for (int l = 0; l < 8; ++l) {
                if (act[size_t(l)] == 1) r.lane[size_t(l)] = b.lane[size_t(l)];
                else if (act[size_t(l)] == 0) r.lane[size_t(l)] = a.lane[size_t(l)];
            }
            vreg(x.reg) = finish(r);
            return;
        }
        if (o == 0x4B && x.is4 >= 0) {  // vblendvpd dst, a(vvvv), b(rm), mask(is4): qword MSB selects
            const VV b = src_rm(packed);
            const VV a = vreg(x.vvvv);
            const auto act = qlane_active(vreg(x.is4));
            VV r;
            for (int l = 0; l < 8; ++l) {
                if (act[size_t(l)] == 1) r.lane[size_t(l)] = b.lane[size_t(l)];
                else if (act[size_t(l)] == 0) r.lane[size_t(l)] = a.lane[size_t(l)];
                else if (a.lane[size_t(l)] >= 0 && a.lane[size_t(l)] == b.lane[size_t(l)]) r.lane[size_t(l)] = a.lane[size_t(l)];
            }
            vreg(x.reg) = finish(r);
            return;
        }
        if (o == 0x0C) {  // vblendps imm
            const VV b = src_rm(packed);
            const VV a = vreg(x.vvvv);
            VV r;
            for (int l = 0; l < 8; ++l) r.lane[size_t(l)] = ((x.imm >> l) & 1) ? b.lane[size_t(l)] : a.lane[size_t(l)];
            vreg(x.reg) = finish(r);
            return;
        }
        if (x.mem) access(i, s, x.m, 16, false);
        vreg(x.reg) = unknown_vec(L);
    }

    // Full-range u64 decimal (the TCB's parse_uint stops at 18 digits; FNV offsets need 20).
    static std::optional<uint64_t> parse_u64_dec(std::string_view t) {
        if (t.empty() || t.size() > 20) return std::nullopt;
        uint64_t v = 0;
        for (const char c : t) {
            if (c < '0' || c > '9') return std::nullopt;
            const uint64_t d = uint64_t(c - '0');
            if (v > (~uint64_t(0) - d) / 10) return std::nullopt;
            v = v * 10 + d;
        }
        return v;
    }
    void check_oracle(size_t i, const AState& s) {
        if (M_.oracle.empty()) return;
        const size_t eq = M_.oracle.rfind("== ");
        if (eq == std::string::npos) return;
        const std::string want = M_.oracle.substr(eq + 3);
        oracle_checked = true;
        if ((want == "+0.0" || want == "0.0") && M_.ret_type == "f64") {
            const auto q = qu(s.v[0], 0);  // binary64 result: both dwords of xmm0 lane 0
            if (!q) violation(i, std::format("oracle {}: xmm0[63:0] is not derivable at ret", M_.oracle));
            else if (*q != 0) violation(i, std::format("oracle {}: xmm0[63:0] = 0x{:016x} at ret (not +0.0)", M_.oracle, *q));
            else oracle_note = std::format("oracle {} holds bit-exactly (xmm0[63:0] = 0x0000000000000000 at every ret)", M_.oracle);
        } else if (want == "+0.0" || want == "0.0") {
            const int64_t l0 = s.v[0].lane[0];
            if (l0 < 0) violation(i, std::format("oracle {}: xmm0[0] is not derivable at ret", M_.oracle));
            else if (l0 != 0) violation(i, std::format("oracle {}: xmm0[0] = 0x{:08x} at ret (not +0.0)", M_.oracle, uint32_t(l0)));
            else oracle_note = std::format("oracle {} holds bit-exactly (xmm0[0] = 0x00000000 at every ret)", M_.oracle);
        } else if (auto v = parse_u64_dec(want)) {
            const GV r = s.g[0];
            if (r.k != GV::Const) violation(i, std::format("oracle {}: rax is not derivable at ret", M_.oracle));
            else if (r.c != *v) violation(i, std::format("oracle {}: rax = {} at ret", M_.oracle, r.c));
            else oracle_note = std::format("oracle {} holds (rax = {} at every ret)", M_.oracle, *v);
        } else if (const int pi = M_.param_index(want); pi >= 0 && M_.params[size_t(pi)].region) {
            if (region_stores_[size_t(pi)] != 0) violation(i, std::format("oracle {}: {} stores to {} at N = 0", M_.oracle, region_stores_[size_t(pi)], want));
            else oracle_note = std::format("oracle {} holds (zero stores to {} on every zero-trip path)", M_.oracle, want);
        } else {
            oracle_checked = false;
        }
    }
};

// Phase 2.3: registers that alias the immutable KernelCtx pointer. A spill-frame / @module entry copies r9 (clobbered
// by the call convention of its helpers) into a callee-saved register once, in its straight-line prologue, and reloads
// parameters through that copy: `mov rbx, r9` before any control transfer and before any redefinition of r9, and the
// copy written nowhere else in X (callee-saved, so preserved across every direct call). Returns the GPR bit mask.
inline uint16_t ctx_alias_regs(const UnitModel& M, std::span<const XInst> X) {
    int ctx = -1;
    for (const auto& [name, reg] : M.reg_in) {
        if (name == "ctx") ctx = int(reg);
    }
    if (ctx < 0) return 0;
    constexpr uint16_t kCalleeSaved = uint16_t((1u << 3) | (1u << 5) | (1u << 6) | (1u << 7) | (0xFu << 12));
    uint16_t out = 0;
    for (size_t d = 0; d < X.size(); ++d) {
        const XInst& x = X[d];
        if (x.flow != Flow::Seq || x.call) break;  // the straight-line prologue ends at the first control transfer
        if ((gpr_defs(x) >> ctx) & 1u) break;      // r9 itself redefined: later copies are not the context
        const bool copy = !x.vex && !x.two_byte && !x.mem && x.opsize == 64 && ((x.op == 0x89 && x.reg == ctx) || (x.op == 0x8B && x.rm == ctx));
        if (!copy) continue;
        const int r = x.op == 0x89 ? x.rm : x.reg;
        if (r < 0 || r > 15 || !((kCalleeSaved >> r) & 1u)) continue;
        // every other definition of r must be the epilogue's restoring pop (a run of pops ending in ret)
        size_t defs = 0;
        for (size_t q = 0; q < X.size(); ++q) {
            if (!((gpr_defs(X[q]) >> r) & 1u)) continue;
            const bool pop = !X[q].vex && !X[q].two_byte && X[q].op >= 0x58 && X[q].op <= 0x5F;
            size_t e = q;
            while (pop && e < X.size() && !X[e].vex && !X[e].two_byte && X[e].op >= 0x58 && X[e].op <= 0x5F) ++e;
            if (pop && e < X.size() && X[e].flow == Flow::Ret) continue;
            ++defs;
        }
        if (defs == 1) out = uint16_t(out | (1u << r));
    }
    return out;
}

inline void verify_tier3(const UnitModel& M, std::span<const XInst> X, TierReport& R) {
    Cfg G;
    std::string err;
    if (!G.build(X, err)) {
        fail(R, "tier3.cfg", "listing", err);
        return;
    }
    const size_t nb = G.blocks.size();
    // ---- (1) reducibility & natural loops ------------------------------------------
    std::map<size_t, NaturalLoop> loops;
    size_t edges = 0;
    for (size_t u = 0; u < nb; ++u) {
        if (!G.blocks[u].reachable) continue;
        for (size_t h : G.blocks[u].succ) {
            ++edges;
            const bool retreating = X[G.blocks[h].first].offset <= X[G.blocks[u].last].offset;
            if (!retreating) continue;
            if (!G.dominates(h, u)) {
                fail(R, "tier3.irreducible", std::format("pc=0x{:04x}", X[G.blocks[u].last].offset),
                     std::format("retreating edge to 0x{:04x} whose target does not dominate its source (multi-entry loop)", X[G.blocks[h].first].offset));
                continue;
            }
            NaturalLoop& L = loops[h];
            L.header = h;
            L.latches.push_back(u);
            L.body.insert(h);
            std::vector<size_t> st{u};
            while (!st.empty()) {
                const size_t b = st.back();
                st.pop_back();
                if (!L.body.insert(b).second && b != u) continue;
                if (b == h) continue;
                for (size_t p : G.blocks[b].pred) {
                    if (G.blocks[p].reachable && !L.body.count(p)) st.push_back(p);
                }
            }
        }
    }
    for (const auto& [h, L] : loops) {
        for (size_t b : L.body) {
            if (b == h) continue;
            for (size_t p : G.blocks[b].pred) {
                if (G.blocks[p].reachable && !L.body.count(p)) {
                    fail(R, "tier3.multi_entry_loop", std::format("pc=0x{:04x}", X[G.blocks[b].first].offset),
                         std::format("loop with header 0x{:04x} is entered at a non-header block", X[G.blocks[h].first].offset));
                }
            }
        }
    }
    if (R.diagnostics.empty()) {
        R.proofs.push_back(std::format("CFG: {} basic blocks, {} edges, {} natural loops; every retreating edge is a dominator back-edge "
                                       "(reducible) and every loop is single-entry",
                                       nb, edges, loops.size()));
        ++R.obligations;
    }

    // ---- (3) ranking counters ----------------------------------------------------------
    // nonzero-on-entry facts by forward data flow (meet = intersection)
    std::vector<uint32_t> in(nb, 0xFFFFFFFFu);
    in[0] = 0;
    auto edge_out = [&](size_t b, size_t to) -> uint32_t {
        uint32_t f = in[b];
        for (size_t i = G.blocks[b].first; i <= G.blocks[b].last; ++i) f = nz_transfer(X[i], f);
        const XInst& j = X[G.blocks[b].last];
        // ZF == 0 on the not-taken edge of je / jbe / jle and on the taken edge of jne / ja / jg
        const bool z_taken = j.cc == 4 || j.cc == 6 || j.cc == 0xE, nz_taken = j.cc == 5 || j.cc == 7 || j.cc == 0xF;
        if (j.flow == Flow::Jcc && (z_taken || nz_taken)) {
            const bool taken = G.block_of[G.index_of_pc.at(size_t(j.target))] == to;
            const bool fall = G.blocks[b].last + 1 < X.size() && G.block_of[G.blocks[b].last + 1] == to;
            const bool nz_edge = (z_taken && fall && !taken) || (nz_taken && taken && !fall);
            if (nz_edge) {
                for (size_t k = G.blocks[b].last; k-- > G.blocks[b].first;) {
                    if (!writes_flags(X[k])) continue;
                    const auto [r, w] = zf_register(X[k]);
                    bool clobbered = false;
                    for (size_t q = k + 1; q < G.blocks[b].last; ++q) clobbered |= r >= 0 && ((gpr_defs(X[q]) >> r) & 1u);
                    if (r >= 0 && !clobbered) f |= nz_bits(r, w);
                    break;
                }
            }
        }
        return f;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t b = 1; b < nb; ++b) {
            if (!G.blocks[b].reachable) continue;
            uint32_t m = 0xFFFFFFFFu;
            for (size_t p : G.blocks[b].pred) {
                if (G.blocks[p].reachable) m &= edge_out(p, b);
            }
            if (m != in[b]) {
                in[b] = m;
                changed = true;
            }
        }
    }
    // unsigned intervals by forward data flow (join = hull, widened after 8 visits per block)
    std::vector<std::optional<IState>> iin(nb);
    iin[0] = IState{};
    auto iedge_out = [&](size_t b, size_t to) -> std::optional<IState> {
        if (!iin[b]) return std::nullopt;
        IState s = *iin[b];
        for (size_t i = G.blocks[b].first; i <= G.blocks[b].last; ++i) itv_transfer(X[i], s);
        const XInst& j = X[G.blocks[b].last];
        if (j.flow == Flow::Jcc) {
            const bool taken = G.block_of[G.index_of_pc.at(size_t(j.target))] == to;
            const bool fall = G.blocks[b].last + 1 < X.size() && G.block_of[G.blocks[b].last + 1] == to;
            if (taken != fall) itv_refine(X, G.blocks[b].first, G.blocks[b].last, taken, s);
        }
        return s;
    };
    {
        std::vector<unsigned> visits(nb, 0);
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t b = 1; b < nb; ++b) {
                if (!G.blocks[b].reachable) continue;
                std::optional<IState> m;
                for (size_t p : G.blocks[b].pred) {
                    if (!G.blocks[p].reachable) continue;
                    auto e = iedge_out(p, b);
                    if (!e) continue;
                    if (!m) {
                        m = *e;
                    } else {
                        for (size_t r = 0; r < 16; ++r) (*m)[r] = itv_hull((*m)[r], (*e)[r]);
                    }
                }
                if (!m) continue;
                if (iin[b]) {
                    for (size_t r = 0; r < 16; ++r) (*m)[r] = itv_hull((*m)[r], (*iin[b])[r]);  // ascending chain
                }
                if (m == iin[b]) continue;
                if (iin[b] && ++visits[b] > 8) {
                    for (size_t r = 0; r < 16; ++r) {
                        if ((*m)[r].lo < (*iin[b])[r].lo) (*m)[r].lo = 0;
                        if ((*m)[r].hi > (*iin[b])[r].hi) (*m)[r].hi = ~uint64_t(0);
                    }
                }
                if (m != iin[b]) {
                    iin[b] = m;
                    changed = true;
                }
            }
        }
    }
    auto defs_in_loop = [&](const NaturalLoop& L, int r) {
        std::vector<size_t> out;
        for (size_t b : L.body) {
            for (size_t i = G.blocks[b].first; i <= G.blocks[b].last; ++i) {
                if ((gpr_defs(X[i]) >> r) & 1u) out.push_back(i);
            }
        }
        return out;
    };
    std::string ctx_name;
    int ctx_reg = -1;
    for (const auto& [name, reg] : M.reg_in) {
        if (name == "ctx" || name == "rodata") {
            ctx_name = name;
            ctx_reg = int(reg);
        }
    }
    const uint16_t ctx_alias = ctx_alias_regs(M, X);
    size_t ranked = 0;
    for (const auto& [h, L] : loops) {
        for (size_t u : L.latches) {
            const XInst& j = X[G.blocks[u].last];
            const std::string where = std::format("latch pc=0x{:04x}", j.offset);
            if (j.flow != Flow::Jcc) {
                fail(R, "tier3.latch_unconditional", where, "loop back-edge is not a conditional branch (no exit test on the latch)");
                continue;
            }
            size_t fi = SIZE_MAX;
            for (size_t k = G.blocks[u].last; k-- > G.blocks[u].first;) {
                if (writes_flags(X[k])) {
                    fi = k;
                    break;
                }
            }
            if (fi == SIZE_MAX) {
                fail(R, "tier3.no_ranking", where, "no flag-setting instruction in the latch block");
                continue;
            }
            const XInst& f = X[fi];
            const int ak = alu_kind(f);
            std::string proof;
            // (a) dec r / sub r, K ; jnz / jae / ja / jg / jge
            const bool dec_like = !f.mem && (is_dec(f) || (ak == 5 && f.has_imm && f.imm > 0 && f.op != 0x2C && f.op != 0x2D));
            if (dec_like) {
                const int r = f.rm;
                const int64_t d = is_dec(f) ? 1 : f.imm;
                const auto defs = defs_in_loop(L, r);
                if (defs.size() != 1 || defs[0] != fi) {
                    fail(R, "tier3.counter_redefined", where, std::format("counter {} is written {} times inside the loop", reg_name(r, f.opsize), defs.size()));
                    continue;
                }
                if (j.cc == 5) {
                    if (d != 1) {
                        fail(R, "tier3.no_ranking", where, std::format("sub {}, {} ; jnz needs a divisibility proof", reg_name(r, f.opsize), d));
                        continue;
                    }
                    bool guarded = true;
                    uint64_t min_entry = ~uint64_t(0);
                    for (size_t p : G.blocks[h].pred) {
                        if (!G.blocks[p].reachable || L.body.count(p)) continue;
                        const uint32_t facts = edge_out(p, h);
                        const bool nz = (facts & nz_bits(r, f.opsize) & (f.opsize == 32 ? (1u << (16 + r)) : (1u << r))) != 0;
                        const auto iv = iedge_out(p, h);
                        const bool itv_nz = iv && (*iv)[size_t(r)].lo >= 1 && (f.opsize == 64 || (*iv)[size_t(r)].fits32());
                        if (iv) min_entry = std::min(min_entry, itv_nz ? (*iv)[size_t(r)].lo : (nz ? 1 : 0));
                        if (!nz && !itv_nz) guarded = false;
                    }
                    if (!guarded) {
                        fail(R, "tier3.counter_zero_entry", where,
                             std::format("{} may be 0 on loop entry: dec ; jnz would wrap and run 2^{} times", reg_name(r, f.opsize), f.opsize));
                        continue;
                    }
                    proof = std::format("{}: ranking {} decreases by 1 to 0 (dec ; jnz), {} >= {} on every entry edge", where,
                                        reg_name(r, f.opsize), reg_name(r, f.opsize), std::max<uint64_t>(min_entry, 1));
                } else if (is_dec(f)) {
                    // DEC writes ZF/SF/OF but preserves CF: a carry/borrow exit after dec tests whatever set
                    // CF earlier (e.g. a pointer add), not the counter, so it ranks nothing.
                    fail(R, "tier3.no_ranking", where,
                         std::format("dec {} ; j{} -- dec preserves CF: only dec ; jnz ranks a decrementing counter", reg_name(r, f.opsize),
                                     j.cc == 3 ? "ae" : j.cc == 7 ? "a" : j.cc == 0xD ? "ge" : j.cc == 0xF ? "g" : "cc"));
                    continue;
                } else if (j.cc == 3 || j.cc == 7 || j.cc == 0xD || j.cc == 0xF) {
                    proof = std::format("{}: ranking {} decreases by {} and the loop exits on borrow / sign of the sub (no wrap)", where,
                                        reg_name(r, f.opsize), d);
                } else {
                    fail(R, "tier3.no_ranking", where, "decrementing counter with an unsupported exit condition");
                    continue;
                }
            } else if (ak == 7 && !f.mem) {
                // (b) cmp iv, bound ; jcc with a single monotone update of iv dominating the latch
                const int a = (f.op == 0x3B) ? f.reg : f.rm;
                const int b = (f.op == 0x39) ? f.reg : (f.op == 0x3B ? f.rm : -1);
                const auto defs = defs_in_loop(L, a);
                if (defs.size() != 1) {
                    fail(R, "tier3.no_ranking", where, std::format("induction variable {} has {} updates in the loop", reg_name(a), defs.size()));
                    continue;
                }
                const XInst& upd = X[defs[0]];
                if (!G.dominates(G.block_of[defs[0]], u)) {
                    fail(R, "tier3.no_ranking", where, "the induction update does not execute on every iteration");
                    continue;
                }
                int64_t step = 0;
                if (is_inc(upd)) step = 1;
                else if (is_dec(upd)) step = -1;
                else if (alu_kind(upd) == 0 && upd.has_imm) step = upd.imm;
                else if (alu_kind(upd) == 5 && upd.has_imm) step = -upd.imm;
                if (step == 0 || upd.mem) {
                    fail(R, "tier3.no_ranking", where, std::format("{} is not updated by a constant step", reg_name(a)));
                    continue;
                }
                std::string bound;
                bool invariant = false;
                if (b < 0 && f.has_imm) {
                    invariant = true;
                    bound = std::to_string(f.imm);
                } else if (b >= 0) {
                    // The bound is invariant if it is never written in the loop, or if the definition
                    // reaching the cmp (inside the latch block) is a 64-bit reload of the same slot of
                    // the immutable context (whose base register is itself loop-invariant).
                    size_t reach = SIZE_MAX;
                    for (size_t q = G.blocks[u].first; q < fi; ++q) {
                        if ((gpr_defs(X[q]) >> b) & 1u) reach = q;
                    }
                    if (reach == SIZE_MAX) {
                        invariant = defs_in_loop(L, b).empty();
                        bound = reg_name(b);
                    } else {
                        const XInst& ld = X[reach];
                        const bool via_alias = ld.mem && ld.m.base >= 0 && ((ctx_alias >> ld.m.base) & 1u);
                        // or `mov r, imm`: the same constant on every iteration (a constant wave.for limit whose register the
                        // body reuses; a 32-bit form zero-extends, B8+r and C7 /0 carry the decoded immediate)
                        const bool mov_imm = !ld.vex && !ld.two_byte && !ld.mem && ld.has_imm && ld.opsize >= 32 &&
                                             ((ld.op >= 0xB8 && ld.op <= 0xBF && ld.embedded == b) || (ld.op == 0xC7 && ld.rm == b));
                        if (mov_imm) {
                            invariant = true;
                            bound = std::format("{} (= {}, re-materialized before the compare)", reg_name(b), ld.imm);
                        } else {
                            invariant = ctx_reg >= 0 && !ld.vex && !ld.two_byte && ld.op == 0x8B && ld.W && ld.mem &&
                                        (ld.m.base == ctx_reg || via_alias) && ld.m.index < 0 && ld.reg == b && defs_in_loop(L, ld.m.base).empty();
                            bound = std::format("{} (reloaded from immutable {}+0x{:x}{} before the compare)", reg_name(b), ctx_name, ld.m.disp,
                                                via_alias ? std::format(" through its prologue copy {}", reg_name(ld.m.base)) : std::string{});
                        }
                    }
                }
                if (!invariant) {
                    fail(R, "tier3.no_ranking", where, "loop bound is not invariant");
                    continue;
                }
                const bool up_ok = step > 0 && (j.cc == 2 || j.cc == 6 || j.cc == 0xC || j.cc == 0xE || (j.cc == 5 && step == 1));
                const bool down_ok = step < 0 && (j.cc == 3 || j.cc == 7 || j.cc == 0xD || j.cc == 0xF) && b < 0 && f.imm >= -step;
                if (!up_ok && !down_ok) {
                    fail(R, "tier3.no_ranking", where, "induction direction and exit condition do not form a ranking function");
                    continue;
                }
                proof = up_ok ? std::format("{}: ranking {} - {} decreases by {} per iteration (cmp ; j{} with invariant bound)", where, bound,
                                            reg_name(a), step, j.cc == 2 ? "b" : j.cc == 6 ? "be" : j.cc == 5 ? "ne" : "l")
                              : std::format("{}: ranking {} - {} decreases by {} (bound {} >= step: no wrap)", where, reg_name(a), bound, -step, bound);
            } else {
                fail(R, "tier3.no_ranking", where, std::format("no ranking function recognised for latch '{}'", f.mnemonic));
                continue;
            }
            R.proofs.push_back(proof);
            ++ranked;
            ++R.obligations;
        }
    }
    size_t witnesses = 0;
    walk(M.wave->body, [&](const Stmt& s, size_t) { witnesses += s.head.starts_with("proof.terminates("); });
    if (!loops.empty() && witnesses == 0) {
        fail(R, "tier3.terminates_missing", "@wave", "machine loops exist but @wave carries no proof.terminates witness");
    } else {
        R.proofs.push_back(std::format("termination: {} machine loop latches ranked; {} @wave proof.terminates witnesses (each validated by Tier 2 "
                                       "against the exact trip count of its loop, or deferred there)",
                                       ranked, witnesses));
    }

    // ---- (2) zero-trip base case -----------------------------------------------------
    if (M.phase23()) {
        // Phase 2.3 containers: the zero-trip oracle binds a dimension other than the leading u64 (a capacity), and the
        // capacity / mode / header values are only constrained by req proof.pow2 / proof.size: the base case and the
        // bounded translation validation run as concrete enumerations of those values on the x86-64 emulator (p23).
        R.proofs.push_back(std::format("zero-trip base case {} = 0 and bounded translation validation: Phase 2.3 container unit, discharged by "
                                       "the p23 concrete enumeration over every capacity / mode / header value class (see Phase 2.3 Tier 3)",
                                       M.trip_name()));
    } else if (M.trip < 0 && !M.const_extents()) {
        fail(R, "tier3.zero_trip", "@axiom", "no u64 trip-count parameter");
    } else {
        TripRun zt(M, X, 0);
        zt.run();
        for (const auto& v : zt.violations) fail(R, "tier3.zero_trip", std::format("{} = 0", M.trip_name()), v);
        if (zt.violations.empty()) {
            R.proofs.push_back(std::format("zero-trip base case {} = 0: {} path(s), {} instructions interpreted; {} region access(es) all within the "
                                           "{} = 0 extent, {} region stores, {} ctx / {} rodata reads, {} fully masked-off memory ops{}",
                                           M.trip_name(), zt.paths, zt.steps, zt.region_reads + zt.region_writes, M.trip_name(), zt.region_writes,
                                           zt.ctx_reads, zt.rodata_reads, zt.masked_off, zt.prefetches ? std::format(", {} prefetch hints", zt.prefetches) : ""));
            ++R.obligations;
            if (!zt.oracle_note.empty()) {
                R.proofs.push_back("zero-trip " + zt.oracle_note);
                ++R.obligations;
            }
            if (M.phase24()) {
                // Phase 2.4: the abstract host and both watchdog outcomes on the zero-trip paths
                if (zt.wd_reads && !zt.tripped_rets) {
                    fail(R, "tier3.p24_watchdog_exit", std::format("{} = 0", M.trip_name()), "no tripped cap.watchdog_poll() path reaches a ret");
                } else {
                    R.proofs.push_back(std::format("zero-trip capability paths: {} `call __jot_cap_gate` against the abstract host (rsp 16-byte "
                                                   "aligned, 48 B gate frame in the window, rdx == &KernelCtx, known CapOpId, every cap_args slot "
                                                   "stored, buffer lengths inside their extents) with {} failing-outcome path(s) explored; {} "
                                                   "watchdog flag read(s), both outcomes explored: {} tripped path(s) reach a canonical ret "
                                                   "(frame restored); {} cap_args store(s), no other KernelCtx write",
                                                   zt.gate_calls, zt.host_failure_paths, zt.wd_reads, zt.tripped_rets, zt.cap_arg_stores));
                    ++R.obligations;
                }
            }
        }

        // ---- (2b) bounded translation validation at concrete trip counts --------------------
        // Boundary values of every vector / unroll / tile period plus each `cmp r, imm` threshold
        // in the code (regime boundaries) and its successor.
        std::set<uint64_t> ns{1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 63, 64, 65, 95, 96, 97,
                              127, 128, 129, 255, 256, 257, 1000, 1031, 1032, 1033, 2047, 2048, 2049, 3000};
        for (const XInst& x : X) {
            if (alu_kind(x) == 7 && x.has_imm && x.imm > 0 && x.imm < (int64_t(1) << 20)) {
                ns.insert(uint64_t(x.imm));
                ns.insert(uint64_t(x.imm) + 1);
            }
        }
        bool bounded = true;
        uint64_t runs = 0, total_steps = 0, dd = 0, max_n = 0;
        std::set<std::string> covered_all;
        size_t forked_runs = 0;
        for (uint64_t n : ns) {
            TripRun tr(M, X, n);
            if (!tr.extents_known()) {
                bounded = false;
                break;
            }
            tr.run();
            ++runs;
            total_steps += tr.steps;
            dd += tr.dd_accesses;
            max_n = std::max(max_n, n);
            for (const auto& v : tr.violations) fail(R, "tier3.bounded", std::format("{} = {}", M.trip_name(), n), v);
            std::vector<std::string> covered;
            const auto gaps = tr.coverage_gaps(covered);
            for (const auto& g : gaps) fail(R, "tier3.coverage", std::format("{} = {}", M.trip_name(), n), g);
            if (tr.truncated) ++forked_runs;
            for (auto& c : covered) covered_all.insert(c);
            if (!tr.violations.empty() || !gaps.empty()) break;  // first failing trip count is the counterexample
        }
        // ---- (2c) large-N probes: 2^32 + 13 and 2^33 + 2^31 + 29 (when req proof.size allows) -------
        // A kernel that derives a loop count from the low 32 bits of the u64 trip count finishes
        // such a run almost at once and leaves most of every region untouched; the correct kernel
        // runs past the step budget, which is inconclusive by design (no claim either way).
        size_t probes_run = 0, probes_truncated = 0;
        std::string probe_ns;
        if (bounded && R.diagnostics.empty()) {
            const auto cap = trip_cap(M);
            for (const uint64_t n : {(uint64_t(1) << 32) + 13, (uint64_t(1) << 33) + (uint64_t(1) << 31) + 29}) {
                if (!cap || n > *cap) continue;
                TripRun pr(M, X, n, 20'000);
                if (!pr.extents_known()) continue;
                pr.run();
                ++probes_run;
                probes_truncated += pr.truncated;
                total_steps += pr.steps;
                probe_ns += std::format("{}{}", probe_ns.empty() ? "" : ", ", n);
                for (const auto& v : pr.violations) fail(R, "tier3.bounded", std::format("{} = {} (large-N probe)", M.trip_name(), n), v);
                std::vector<std::string> covered;
                for (const auto& g : pr.coverage_gaps(covered)) {
                    fail(R, "tier3.coverage", std::format("{} = {} (large-N probe)", M.trip_name(), n),
                         g + std::format(" -- the run finished after {} instructions: the u64 trip count is truncated", pr.steps));
                }
            }
        }
        if (!bounded) {
            R.proofs.push_back(std::format("bounded translation validation deferred: region extents of {} are not determined by {} alone "
                                           "(data-dependent sizes are bound by the Tier 2 witnesses and the sealed runtime)",
                                           M.unit, M.trip_name()));
        } else {
            if (probes_run) {
                R.proofs.push_back(std::format("large-N probes {} = {}: {} of {} run(s) exceed the 20000-instruction budget without a violation "
                                               "(inconclusive by design), every finished probe covers all regions",
                                               M.trip_name(), probe_ns, probes_truncated, probes_run));
            }
            std::string cov;
            for (const auto& c : covered_all) cov += (cov.empty() ? "" : ", ") + c;
            R.proofs.push_back(std::format("bounded translation validation: {} concrete trip counts {} in [1, {}] (incl. every cmp threshold), "
                                           "{} instructions interpreted with symbolic data: every known-offset access in bounds; full element "
                                           "coverage (data-independent runs) of {{{}}}{}{}",
                                           runs, M.trip_name(), max_n, total_steps, cov,
                                           dd ? std::format("; {} data-dependent-offset accesses left to Tier 2 / TCB", dd) : "",
                                           forked_runs ? std::format("; {} run(s) stopped at a data-dependent branch (prefix checked, no coverage claim)", forked_runs) : ""));
            ++R.obligations;
        }
    }

    // ---- (4) epilog reachability ---------------------------------------------------------
    bool ymm = false;
    for (const XInst& x : X) ymm |= x.vex && x.L;
    std::vector<size_t> st;
    size_t rets = 0;
    for (size_t b = 0; b < nb; ++b) {
        const XInst& x = X[G.blocks[b].last];
        if (x.flow != Flow::Ret || !G.blocks[b].reachable) continue;
        ++rets;
        G.blocks[b].reaches_ret = true;
        st.push_back(b);
        size_t ri = G.blocks[b].last;
        // Phase 2.2 spill-frame units: vzeroupper precedes the canonical epilogue (vmovaps xmmK, [rsp+16t] restores
        // of the low 128 bits, add rsp, F, pop r64) -- none of which dirties an upper YMM half.
        if (M.cert_spill || !M.spans.empty()) {
            auto epi = [](const XInst& e) {
                const bool pop = !e.vex && !e.two_byte && e.op >= 0x58 && e.op <= 0x5F;
                const bool add_rsp = alu_kind(e) == 0 && !e.mem && e.rm == 4 && e.has_imm;
                const bool restore = e.vex && e.map == 1 && e.pp == 0 && e.opc == 0x28 && !e.L && e.mem && e.m.base == 4 && e.m.index < 0;
                return pop || add_rsp || restore;
            };
            while (ri > G.blocks[b].first && epi(X[ri - 1])) --ri;
        }
        if (ymm && (ri == 0 || X[ri - 1].mnemonic != "vzeroupper" || G.block_of[ri - 1] != b)) {
            fail(R, "tier3.epilog", std::format("pc=0x{:04x}", x.offset), "ret is not preceded by vzeroupper in its own block");
        }
    }
    while (!st.empty()) {
        const size_t b = st.back();
        st.pop_back();
        for (size_t p : G.blocks[b].pred) {
            if (!G.blocks[p].reaches_ret) {
                G.blocks[p].reaches_ret = true;
                st.push_back(p);
            }
        }
    }
    size_t padding = 0;
    for (size_t b = 0; b < nb; ++b) {
        const auto& B = G.blocks[b];
        if (B.reachable && !B.reaches_ret) {
            fail(R, "tier3.dead_cycle", std::format("pc=0x{:04x}", X[B.first].offset), "reachable block cannot reach any ret (infinite cycle)");
        }
        if (!B.reachable) {
            bool nops = true;
            for (size_t i = B.first; i <= B.last; ++i) nops &= X[i].mnemonic == "nop";
            if (!nops) fail(R, "tier3.dead_code", std::format("pc=0x{:04x}", X[B.first].offset), "unreachable non-padding code");
            else ++padding;
        }
    }
    if (rets == 0) fail(R, "tier3.epilog", "unit", "no reachable ret");
    R.proofs.push_back(std::format("epilog: {} reachable ret{}, every reachable block reaches a ret (no dead cycles), {} unreachable nop-padding block(s)",
                                   rets, ymm ? " each immediately preceded by vzeroupper" : "", padding));
    ++R.obligations;
    R.summary = std::format("{} blocks, {} loops ranked, zero-trip + bounded-N coverage + epilog proven", nb, ranked);
}

}  // namespace hv

// =====================================================================================
// Phase 1.2: uop.template(gemm_micro_6x16_f32.avx2_fma) -- dedicated obligations for the 6x16
// register-tiled spill-frame micro-kernel. Independent of the encoder: everything is re-derived
// from the TCB listing (operand recovery) and the IR.
//
//   Tier 1  rounding depth: every accumulator ymm(4+2r+h) is zeroed once, receives exactly one
//           vfmadd231ps per k step (A row r broadcast x B half h, k-ordered), then exactly one
//           vmulps by alpha (straight-line up to the only beta_is_zero branch: never skipped) and,
//           on the beta path, one vfmadd231ps by beta: D(K) = K + 2 per element, proven <= the
//           affine gamma_f32 budget of @axiom for every K, with the budget < 2^24 on the whole
//           req proof.size(K <= K_max) domain (Higham needs d*u < 1); the @axiom postcondition and
//           the @wave dataflow are the template's; the decoded canonical frame (pushes / sub rsp /
//           xmm saves) equals the IR abi.spill_frame.
//   Tier 2  QF_BV (AIG + CDCL): GemmMicroCtx field accesses (offset + width, rcx never written),
//           A_panel / B_panel affine offsets on the unrolled and the cleanup loop for every 64-bit
//           K <= K_max against the IR-declared extents (req proof.size / region<f32, n>), the
//           rdx / r8 cursors bound to [rcx+0] / [rcx+8], vmovaps alignment of every B access, C
//           row pointers recovered from the lea chain and every C access inside the declared
//           C_tile for all ldc >= ldc_min (rows disjoint), each (row, half) stored exactly once
//           per beta path and read (only at those sites) only on the beta != 0 path.
//   Tier 3  ranking: dec rax; jnz latches entered through mov rax, r9; shr|and|test; jz past the
//           loop (rax nonzero on entry, written only by the latch), trip partition
//           U * (K >> s) + (K & (U - 1)) == K for every 64-bit K, bound to the @wave witness
//           proof.terminates(steps = K); concrete translation validation: an independent x86
//           subset emulator runs the exact bytes for
//           K in {0, 1, 2, 3, 4, 5, 7, 8, 16, 33, 64} x {beta_is_zero (NaN C), beta = 0.5} x
//           ldc in {16, 21} and matches a bit-exact fmaf oracle, with zero reads of C when
//           beta_is_zero, every C element written exactly once, padding untouched, nothing
//           outside ctx / panels / C_tile / the frame accessed, callee-saved state restored.
// =====================================================================================
namespace hv {

inline constexpr std::string_view kGemmMicroTemplateName = "gemm_micro_6x16_f32.avx2_fma";

namespace gemm {

enum : int { RAX = 0, RCX = 1, RDX = 2, RBX = 3, RSP = 4, RBP = 5, RSI = 6, RDI = 7, R8 = 8, R9 = 9, R10 = 10, R11 = 11 };
inline constexpr int64_t kCtxA = 0, kCtxB = 8, kCtxC = 16, kCtxK = 24, kCtxLdc = 32, kCtxAlpha = 40, kCtxBeta = 44, kCtxFlags = 48;

inline bool legacy(const XInst& x) { return !x.vex && !x.two_byte; }
inline bool is_push(const XInst& x) { return legacy(x) && x.op >= 0x50 && x.op <= 0x57; }
inline bool is_pop(const XInst& x) { return legacy(x) && x.op >= 0x58 && x.op <= 0x5F; }
inline bool is_fma231ps(const XInst& x) { return is_vex_op(x, 2, 1, 0xB8) && !x.W && x.L; }
inline bool is_bcast_mem(const XInst& x) { return is_vex_op(x, 2, 1, 0x18) && !x.W && x.mem; }
inline bool is_prefetch(const XInst& x) { return !x.vex && x.two_byte && x.op2 == 0x18; }
inline bool is_nop(const XInst& x) { return (!x.vex && x.two_byte && x.op2 == 0x1F) || (legacy(x) && x.op == 0x90 && x.embedded < 0 && !x.f3); }
inline bool is_grp1_imm(const XInst& x, int digit, int reg, bool w) {
    return legacy(x) && (x.op == 0x83 || x.op == 0x81) && x.W == w && x.digit == digit && !x.mem && x.rm == reg && x.has_imm;
}
inline bool plain_mem(const XInst& x, int base) { return x.mem && x.m.base == base && x.m.index < 0 && !x.m.vsib; }
inline bool is_load64(const XInst& x, int base, int64_t disp) { return legacy(x) && x.op == 0x8B && x.W && plain_mem(x, base) && x.m.disp == disp; }
inline std::string at(const XInst& x) { return std::format("pc=0x{:04x}", x.offset); }

// ---- canonical frame, re-derived independently of the TCB's own frame verifier ------------
struct Frame {
    uint16_t gprs = 0, xmms = 0;
    uint32_t bytes = 0;
    size_t prologue_end = 0;
    std::vector<size_t> epilogue_start;  // one per ret
    std::string err;
};

inline Frame decode_frame(std::span<const XInst> X) {
    Frame F;
    size_t i = 0;
    std::vector<int> pushed, saved;
    while (i < X.size() && is_push(X[i])) pushed.push_back(X[i++].embedded);
    if (i < X.size() && is_grp1_imm(X[i], 5, RSP, true)) F.bytes = uint32_t(X[i++].imm);
    while (i < X.size() && is_vex_op(X[i], 1, 0, 0x29) && !X[i].L && plain_mem(X[i], RSP)) {
        if (X[i].m.disp != int64_t(16 * saved.size())) F.err = std::format("{}: xmm save at [rsp+{}] is not slot {}", at(X[i]), X[i].m.disp, saved.size());
        saved.push_back(X[i++].reg);
    }
    F.prologue_end = i;
    for (int r : pushed) F.gprs = uint16_t(F.gprs | (1u << r));
    for (int r : saved) F.xmms = uint16_t(F.xmms | (1u << r));
    for (size_t k = 0; k < X.size(); ++k) {
        if (X[k].flow != Flow::Ret) continue;
        int64_t j = int64_t(k) - 1;
        bool ok = true;
        for (size_t t = 0; t < pushed.size() && ok; ++t, --j) ok = j >= 0 && is_pop(X[size_t(j)]) && X[size_t(j)].embedded == pushed[t];
        if (ok && F.bytes) {
            ok = j >= 0 && is_grp1_imm(X[size_t(j)], 0, RSP, true) && X[size_t(j)].imm == int64_t(F.bytes);
            --j;
        }
        for (size_t t = saved.size(); t-- > 0 && ok; --j) {
            const XInst* y = j >= 0 ? &X[size_t(j)] : nullptr;
            ok = y && is_vex_op(*y, 1, 0, 0x28) && !y->L && plain_mem(*y, RSP) && y->reg == saved[t] && y->m.disp == int64_t(16 * t);
        }
        if (ok && j >= 0 && is_vex_op(X[size_t(j)], 1, 0, 0x77)) --j;  // vzeroupper
        if (!ok) F.err = std::format("{}: ret lacks the canonical epilogue", at(X[k]));
        F.epilogue_start.push_back(size_t(j + 1));
    }
    if (F.epilogue_start.empty()) F.err = "no ret";
    return F;
}

// ---- k loops -------------------------------------------------------------------------------
struct KLoop {
    size_t head = 0, latch = 0;  // first body instruction, the jnz
    unsigned steps = 0;          // k steps per trip (U)
    int64_t a_inc = 0, b_inc = 0;
    int64_t a_max = -1, b_max = -1;  // last byte offset touched per trip (relative to the cursor)
    std::vector<int64_t> b_disps;    // vmovaps B loads (alignment obligations)
    size_t fmas = 0, prefetches = 0;
};

struct Shape {
    Frame frame;
    std::vector<KLoop> loops;
    std::string err;
    size_t store = 0;  // first instruction after the last loop
};

inline bool analyze_loop(std::span<const XInst> X, KLoop& L, std::string& err) {
    struct Val {
        char kind = 0;  // 'A' broadcast of A_panel, 'B' 8-lane half of B_panel
        int64_t disp = 0;
    };
    std::array<Val, 16> v{};
    bool a_bumped = false, b_bumped = false;
    std::set<std::array<int64_t, 3>> seen;  // (step u, row r, half h)
    int64_t max_u = -1;
    for (size_t i = L.head; i < L.latch; ++i) {
        const XInst& x = X[i];
        if (is_nop(x)) continue;
        if (is_prefetch(x)) {  // non-faulting hint, never writes
            ++L.prefetches;
            continue;
        }
        if (is_vex_op(x, 1, 0, 0x28) && x.L && plain_mem(x, R8) && x.reg >= 0 && x.reg < 4) {
            if (b_bumped) return err = at(x) + ": B access after the B cursor increment", false;
            v[size_t(x.reg)] = Val{'B', x.m.disp};
            L.b_disps.push_back(x.m.disp);
            L.b_max = std::max(L.b_max, x.m.disp + 31);
            continue;
        }
        if (is_bcast_mem(x) && x.L && plain_mem(x, RDX) && x.reg >= 0 && x.reg < 4) {
            if (a_bumped) return err = at(x) + ": A access after the A cursor increment", false;
            v[size_t(x.reg)] = Val{'A', x.m.disp};
            L.a_max = std::max(L.a_max, x.m.disp + 3);
            continue;
        }
        if (is_fma231ps(x) && !x.mem && x.vvvv >= 0 && x.vvvv < 4 && x.rm >= 0 && x.rm < 4) {
            const Val p = v[size_t(x.vvvv)], q = v[size_t(x.rm)];
            if (p.kind != 'A' || q.kind != 'B') return err = at(x) + ": vfmadd231ps operands are not (A broadcast, B half)", false;
            if (p.disp < 0 || q.disp < 0 || p.disp % 4 || q.disp % 32) return err = at(x) + ": misaligned panel offset", false;
            const int64_t ua = p.disp / 24, r = (p.disp % 24) / 4, ub = q.disp / 64, h = (q.disp % 64) / 32;
            if (ua != ub) return err = std::format("{}: A step {} paired with B step {}", at(x), ua, ub), false;
            if (x.reg != 4 + 2 * r + h) {
                return err = std::format("{}: accumulator ymm{} != ymm{} for (row {}, half {})", at(x), x.reg, 4 + 2 * r + h, r, h), false;
            }
            if (!seen.insert({ua, r, h}).second) return err = std::format("{}: duplicate fma for (step {}, row {}, half {})", at(x), ua, r, h), false;
            max_u = std::max(max_u, ua);
            ++L.fmas;
            continue;
        }
        if (is_grp1_imm(x, 0, RDX, true) && !a_bumped) {
            a_bumped = true;
            L.a_inc = x.imm;
            continue;
        }
        if (is_grp1_imm(x, 0, R8, true) && !b_bumped) {
            b_bumped = true;
            L.b_inc = x.imm;
            continue;
        }
        if (is_dec(x) && x.W && !x.mem && x.rm == RAX && i + 1 == L.latch) continue;
        return err = std::format("{}: '{}' is outside the k-loop grammar", at(x), x.mnemonic), false;
    }
    if (L.latch == 0 || !(is_dec(X[L.latch - 1]) && X[L.latch - 1].W && X[L.latch - 1].rm == RAX)) return err = "k loop latch is not dec rax; jnz", false;
    L.steps = unsigned(max_u + 1);
    if (L.steps == 0 || L.steps > 64 || seen.size() != size_t(12) * L.steps) {
        return err = std::format("k loop has {} distinct fmas for {} steps (need 12 per step)", seen.size(), L.steps), false;
    }
    if (L.a_inc != int64_t(24) * L.steps || L.b_inc != int64_t(64) * L.steps) {
        return err = std::format("cursor increments ({}, {}) != (24*{}, 64*{})", L.a_inc, L.b_inc, L.steps, L.steps), false;
    }
    return true;
}

inline Shape analyze(std::span<const XInst> X) {
    Shape S;
    S.frame = decode_frame(X);
    if (!S.frame.err.empty()) {
        S.err = S.frame.err;
        return S;
    }
    std::map<int64_t, size_t> idx;
    for (size_t i = 0; i < X.size(); ++i) idx[int64_t(X[i].offset)] = i;
    for (size_t i = 0; i < X.size(); ++i) {
        const XInst& x = X[i];
        if ((x.flow != Flow::Jcc && x.flow != Flow::Jmp) || x.target > int64_t(x.offset)) continue;
        if (x.flow != Flow::Jcc || x.cc != 5 || !idx.count(x.target)) {
            S.err = at(x) + ": backward branch is not a jnz k-loop latch";
            return S;
        }
        KLoop L;
        L.head = idx[x.target];
        L.latch = i;
        if (!S.loops.empty() && L.head <= S.loops.back().latch) {
            S.err = at(x) + ": nested or overlapping k loops";
            return S;
        }
        if (!analyze_loop(X, L, S.err)) return S;
        S.loops.push_back(std::move(L));
    }
    if (S.loops.empty() || S.loops.size() > 2 || (S.loops.size() == 2 && (S.loops[1].steps != 1 || S.loops[0].steps == 1)) ||
        !is_pow2(S.loops.front().steps)) {
        S.err = std::format("expected one power-of-two unrolled k loop (+ one 1x cleanup loop), found {}", S.loops.size());
        return S;
    }
    S.store = S.loops.back().latch + 1;
    return S;
}

// ---- concrete x86 subset emulator (Tier 3 translation validation) --------------------------
class Emu {
public:
    struct Region {
        std::string name;
        uint64_t base = 0;
        std::vector<uint8_t> data;
        bool writable = false;
        uint64_t reads = 0;
        std::vector<uint8_t> wcount;  // per-byte write count
    };
    std::vector<Region> regions;
    uint64_t gpr[16]{};
    uint32_t ymm[16][8]{};
    bool zf = false;
    std::string err;
    uint64_t steps = 0;

    Emu() { regions.reserve(8); }
    size_t add(std::string name, uint64_t base, size_t bytes, bool writable) {
        regions.push_back(Region{std::move(name), base, std::vector<uint8_t>(bytes), writable, 0, std::vector<uint8_t>(bytes)});
        return regions.size() - 1;
    }

    bool run(std::span<const XInst> X, uint64_t ret_sentinel, uint64_t max_steps) {
        std::map<int64_t, size_t> idx;
        for (size_t i = 0; i < X.size(); ++i) idx[int64_t(X[i].offset)] = i;
        size_t pc = 0;
        while (true) {
            if (pc >= X.size()) return fail("fell off the end of the unit");
            if (++steps > max_steps) return fail("step budget exhausted (non-termination?)");
            const XInst& x = X[pc];
            size_t next = pc + 1;
            if (x.flow == Flow::Ret) {
                uint64_t ra = 0;
                if (!load(gpr[RSP], 8, &ra, 8)) return false;
                gpr[RSP] += 8;
                if (ra != ret_sentinel) return fail("ret does not return to the caller's return address");
                return true;
            }
            if (x.flow == Flow::Jcc || x.flow == Flow::Jmp) {
                bool take = x.flow == Flow::Jmp;
                if (x.flow == Flow::Jcc) {
                    if (x.cc == 4) take = zf;
                    else if (x.cc == 5) take = !zf;
                    else return fail(std::format("{}: condition code {} outside the emulated subset", at(x), x.cc));
                }
                if (take) {
                    auto it = idx.find(x.target);
                    if (it == idx.end()) return fail(at(x) + ": branch target is not an instruction");
                    next = it->second;
                }
                pc = next;
                continue;
            }
            if (!exec(x)) return false;
            pc = next;
        }
    }

private:
    bool fail(std::string m) {
        if (err.empty()) err = std::move(m);
        return false;
    }
    Region* find(uint64_t a, size_t n) {
        for (Region& r : regions) {
            if (a >= r.base && a + n >= a && a + n <= r.base + r.data.size()) return &r;
        }
        return nullptr;
    }
    bool load(uint64_t a, size_t n, void* out, size_t align) {
        Region* r = find(a, n);
        if (!r) return fail(std::format("read of {} B at 0x{:x} outside every declared region", n, a));
        if (align > 1 && a % align) return fail(std::format("aligned read at 0x{:x} is not {}-byte aligned (#GP)", a, align));
        std::memcpy(out, r->data.data() + (a - r->base), n);
        ++r->reads;
        return true;
    }
    bool store(uint64_t a, size_t n, const void* in, size_t align) {
        Region* r = find(a, n);
        if (!r || !r->writable) return fail(std::format("write of {} B at 0x{:x} outside every writable region", n, a));
        if (align > 1 && a % align) return fail(std::format("aligned write at 0x{:x} is not {}-byte aligned (#GP)", a, align));
        std::memcpy(r->data.data() + (a - r->base), in, n);
        for (size_t i = 0; i < n; ++i) r->wcount[a - r->base + i] = uint8_t(std::min(255, r->wcount[a - r->base + i] + 1));
        return true;
    }
    std::optional<uint64_t> ea(const XInst& x) const {
        if (!x.mem || x.m.base < 0 || x.m.vsib) return std::nullopt;
        uint64_t a = gpr[x.m.base] + uint64_t(x.m.disp);
        if (x.m.index >= 0) a += gpr[x.m.index] * uint64_t(x.m.scale);
        return a;
    }
    static float f(uint32_t b) { return std::bit_cast<float>(b); }
    static uint32_t u(float v) { return std::bit_cast<uint32_t>(v); }
    bool vsrc(const XInst& x, uint32_t out[8], size_t bytes, size_t align) {
        if (!x.mem) {
            std::memcpy(out, ymm[x.rm], 32);
            return true;
        }
        auto a = ea(x);
        if (!a) return fail(at(x) + ": unsupported memory operand");
        std::memset(out, 0, 32);
        return load(*a, bytes, out, align);
    }

    bool exec(const XInst& x) {
        const std::string where = at(x) + " " + x.mnemonic;
        if (x.vex) {
            const int lanes = x.L ? 8 : 4;
            const size_t vbytes = size_t(4 * lanes);
            uint32_t s[8];
            uint32_t d[8]{};
            if (x.map == 1 && x.opc == 0x77 && !x.L) {  // vzeroupper
                for (auto& r : ymm) std::fill(r + 4, r + 8, 0u);
                return true;
            }
            if (x.map == 1 && x.pp == 0 && (x.opc == 0x28 || x.opc == 0x10)) {  // vmovaps / vmovups load
                if (!vsrc(x, s, vbytes, x.opc == 0x28 ? vbytes : 1)) return false;
                std::copy(s, s + lanes, d);
                std::memcpy(ymm[x.reg], d, 32);
                return true;
            }
            if (x.map == 1 && x.pp == 0 && (x.opc == 0x29 || x.opc == 0x11) && x.mem) {  // vmovaps / vmovups store
                auto a = ea(x);
                if (!a) return fail(where + ": unsupported memory operand");
                return store(*a, vbytes, ymm[x.reg], x.opc == 0x29 ? vbytes : 1);
            }
            if (x.map == 1 && x.pp == 0 && (x.opc == 0x57 || x.opc == 0x59)) {  // vxorps / vmulps
                if (!vsrc(x, s, vbytes, 1)) return false;
                for (int l = 0; l < lanes; ++l) d[l] = x.opc == 0x57 ? (ymm[x.vvvv][l] ^ s[l]) : u(f(ymm[x.vvvv][l]) * f(s[l]));
                std::memcpy(ymm[x.reg], d, 32);
                return true;
            }
            if (x.map == 2 && x.pp == 1 && x.opc == 0x18 && !x.W) {  // vbroadcastss
                if (!vsrc(x, s, 4, 1)) return false;
                std::fill(d, d + lanes, s[0]);
                std::memcpy(ymm[x.reg], d, 32);
                return true;
            }
            if (x.map == 2 && x.pp == 1 && x.opc == 0xB8 && !x.W) {  // vfmadd231ps: reg = vvvv * src + reg (one rounding)
                if (!vsrc(x, s, vbytes, 1)) return false;
                for (int l = 0; l < lanes; ++l) d[l] = u(std::fma(f(ymm[x.vvvv][l]), f(s[l]), f(ymm[x.reg][l])));
                std::memcpy(ymm[x.reg], d, 32);
                return true;
            }
            return fail(where + ": outside the emulated AVX subset");
        }
        if (x.two_byte) {
            if (x.op2 == 0x1F || x.op2 == 0x18) return true;  // nop / prefetch hint
            return fail(where + ": outside the emulated subset");
        }
        const uint64_t wm = x.W ? ~uint64_t(0) : 0xFFFFFFFFull;
        if (x.op >= 0x50 && x.op <= 0x57) {
            gpr[RSP] -= 8;
            return store(gpr[RSP], 8, &gpr[x.embedded], 1);
        }
        if (x.op >= 0x58 && x.op <= 0x5F) {
            uint64_t v = 0;
            if (!load(gpr[RSP], 8, &v, 1)) return false;
            gpr[x.embedded] = v;
            gpr[RSP] += 8;
            return true;
        }
        if (x.op == 0x90) return true;
        if ((x.o66 || x.f3) && x.op != 0x90) return fail(where + ": prefixed legacy op outside the subset");
        switch (x.op) {
            case 0x8B: {
                if (!x.mem) {
                    gpr[x.reg] = gpr[x.rm] & wm;
                    return true;
                }
                auto a = ea(x);
                uint64_t v = 0;
                if (!a) return fail(where + ": unsupported memory operand");
                if (!load(*a, x.W ? 8 : 4, &v, 1)) return false;
                gpr[x.reg] = v;
                return true;
            }
            case 0x89:
                if (x.mem) return fail(where + ": GPR stores are outside the gemm grammar");
                gpr[x.rm] = gpr[x.reg] & wm;
                return true;
            case 0x8D: {
                auto a = ea(x);
                if (!a) return fail(where + ": unsupported lea");
                gpr[x.reg] = *a & wm;
                return true;
            }
            case 0x81:
            case 0x83: {
                if (x.mem) return fail(where + ": memory ALU form");
                uint64_t v = gpr[x.rm];
                const uint64_t imm = uint64_t(x.imm);
                if (x.digit == 0) v += imm;
                else if (x.digit == 5) v -= imm;
                else if (x.digit == 4) v &= imm;
                else return fail(where + ": ALU op outside the subset");
                v &= wm;
                gpr[x.rm] = v;
                zf = v == 0;
                return true;
            }
            case 0xC1: {
                if (x.mem || x.digit != 5 || !x.W) return fail(where + ": shift outside the subset");
                const unsigned c = unsigned(x.imm) & 63u;
                gpr[x.rm] >>= c;
                if (c) zf = gpr[x.rm] == 0;
                return true;
            }
            case 0x85:
                if (x.mem) return fail(where + ": memory test");
                zf = ((gpr[x.rm] & gpr[x.reg]) & wm) == 0;
                return true;
            case 0xF7:
                if (x.mem || x.digit != 0) return fail(where + ": grp3 outside the subset");
                zf = ((gpr[x.rm] & uint64_t(x.imm)) & wm) == 0;
                return true;
            case 0xFF:
                if (x.mem || x.digit > 1) return fail(where + ": grp5 outside the subset");
                gpr[x.rm] = (x.digit == 0 ? gpr[x.rm] + 1 : gpr[x.rm] - 1) & wm;
                zf = gpr[x.rm] == 0;
                return true;
            default: break;
        }
        return fail(where + ": outside the emulated subset");
    }
};

// ---- IR contract of the template (re-derived from the IR, never from the encoder) ----------
// Higham's gamma_f32(d) = d*u / (1 - d*u) (u = 2^-24) is a finite, positive bound only for
// d*u < 1, i.e. d <= 2^24 - 1: every rounding depth the @axiom budget promises over the whole
// declared size domain must stay below this.
inline constexpr int64_t kGammaDepthLimit = (int64_t(1) << 24) - 1;
inline constexpr uint64_t kKMaxLimit = 16777213;  // (K + 2) * 2^-24 < 1 for the code's K + 2 roundings
inline constexpr int64_t kExtentCoefLimit = int64_t(1) << 30;

// elems(v) = c0 + c1 * v of a region extent, proven affine on sample points (incl. 2^20, 2^40).
struct AffineExtent {
    int64_t c0 = 0, c1 = 0;
};

inline std::optional<AffineExtent> affine_extent(std::string_view expr, const std::string& var) {
    const auto e = parse_ex(expr);
    if (!e) return std::nullopt;
    auto at = [&](int64_t v) { return eval_int(*e, IntEnv{{var, v}}); };
    const auto e0 = at(0), e1 = at(1);
    if (!e0 || !e1) return std::nullopt;
    const AffineExtent a{*e0, *e1 - *e0};
    for (int64_t v : {int64_t(2), int64_t(3), int64_t(7), int64_t(64), int64_t(1000), int64_t(1) << 20, int64_t(1) << 40}) {
        const auto ev = at(v);
        const auto want = mul_ck(a.c1, v);
        if (!ev || !want || *ev != a.c0 + *want) return std::nullopt;
    }
    return a;
}

// The size domain and region extents the template's proofs are discharged under.
struct IrContract {
    uint64_t k_max = 0;    // req proof.size(K <= k_max)   (decimal literal)
    uint64_t ldc_min = 0;  // req proof.size(ldc >= ldc_min) (decimal literal)
    AffineExtent a, b, c;  // A_panel(K), B_panel(K), C_tile(ldc) element counts
    std::string err;
};

inline std::optional<uint64_t> decimal(std::string_view s) {
    uint64_t v = 0;
    if (s.empty() || s.size() > 19) return std::nullopt;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return std::nullopt;
        v = v * 10 + uint64_t(ch - '0');
    }
    return v;
}

// Signature (names, order, types / mutability: the GemmMicroCtx field mapping), the two size
// preconditions and the affine region extents. Anything else is outside the template's contract.
inline IrContract ir_contract(const UnitModel& M) {
    IrContract C;
    static constexpr std::array<std::string_view, 7> names = {"K", "A_panel", "B_panel", "C_tile", "ldc", "alpha", "beta"};
    if (M.params.size() != names.size()) {
        C.err = std::format("@axiom signature has {} parameters; GemmMicroCtx binds exactly (K, A_panel, B_panel, C_tile, ldc, alpha, beta)",
                            M.params.size());
        return C;
    }
    for (size_t i = 0; i < names.size(); ++i) {
        const Param& p = M.params[i];
        bool ok = p.name == names[i];
        if (i == 0 || i == 4) ok = ok && p.u64;
        else if (i == 5 || i == 6) ok = ok && p.f32;
        else ok = ok && p.region && p.elem == "f32" && p.mut == (i == 3);
        if (!ok) {
            C.err = std::format("@axiom parameter {} '{}:{}' does not match the GemmMicroCtx field '{}' ({})", i, p.name, p.type, names[i],
                                i == 0 || i == 4 ? "u64" : i >= 5 ? "f32" : i == 3 ? "region_mut<f32, ..>" : "region<f32, ..>");
            return C;
        }
    }
    bool have_k = false, have_ldc = false;
    for (const std::string& r : M.size_reqs) {
        if (r.starts_with("K <= ") && !have_k) {
            const auto v = decimal(std::string_view(r).substr(5));
            if (!v) {
                C.err = std::format("req proof.size({}): the K bound must be a decimal literal", r);
                return C;
            }
            C.k_max = *v;
            have_k = true;
        } else if (r.starts_with("ldc >= ") && !have_ldc) {
            const auto v = decimal(std::string_view(r).substr(7));
            if (!v) {
                C.err = std::format("req proof.size({}): the ldc bound must be a decimal literal", r);
                return C;
            }
            C.ldc_min = *v;
            have_ldc = true;
        } else {
            C.err = std::format("req proof.size({}) is outside the template contract (exactly one K <= n and one ldc >= n)", r);
            return C;
        }
    }
    if (!have_k || !have_ldc) {
        C.err = "the IR must state req proof.size(K <= n) and req proof.size(ldc >= n)";
        return C;
    }
    if (C.k_max > kKMaxLimit || C.k_max > UINT64_MAX / 64) {
        C.err = std::format("req proof.size(K <= {}) admits K with (K + 2) * 2^-24 >= 1: gamma_f32(K + 2) is not a valid bound there "
                            "(need K <= {})", C.k_max, kKMaxLimit);
        return C;
    }
    const struct {
        AffineExtent* out;
        size_t param;
        const char* var;
        int64_t c1_limit;
    } ext[3] = {{&C.a, 1, "K", kExtentCoefLimit}, {&C.b, 2, "K", kExtentCoefLimit}, {&C.c, 3, "ldc", 16}};
    for (const auto& x : ext) {
        const Param& p = M.params[x.param];
        const auto a = affine_extent(p.size_expr, x.var);
        if (!a || a->c0 < 0 || a->c1 < 0 || a->c0 > kExtentCoefLimit || a->c1 > x.c1_limit) {
            C.err = std::format("{} extent '{}' is not a non-negative affine function of {} with bounded coefficients", p.name, p.size_expr, x.var);
            return C;
        }
        *x.out = *a;
    }
    return C;
}

// The @wave program the template implements, rendered one statement per line ("{" / "}" mark
// blocks). `keep` selects the statements a tier binds: Tier 1 the dataflow, Tier 2 / 3 the
// loop witnesses.
inline void render_wave(const std::vector<Stmt>& body, size_t depth, const std::function<bool(const Stmt&)>& keep, std::string& out) {
    for (const Stmt& s : body) {
        if (!keep(s)) continue;
        out.append(depth * 2, ' ');
        out += s.head;
        if (s.has_block) {
            out += " {\n";
            render_wave(s.body, depth + 1, keep, out);
            out.append(depth * 2, ' ');
            out += '}';
        }
        out += '\n';
    }
}

inline bool is_proof_stmt(const Stmt& s) { return s.head.starts_with("proof."); }

inline constexpr std::string_view kWaveHeader = "pipe<W=8>(K, A_panel, B_panel, C_tile, ldc, alpha, beta) verifies_algebraic(spec)";
// Dataflow (proof witnesses stripped): K k-ordered FMAs into 12 zeroed accumulators, ONE alpha
// scale after the loop, then C' = acc (beta_is_zero) or fma(beta, C, acc).
inline constexpr std::string_view kWaveDataflow =
    "%acc[0..11]:v<W,f32> = splat(+0.0)\n"
    "wave.loop iv(%k = 0 .. K step 1) {\n"
    "  %acc[0..11]:v<W,f32> = fma_tile6x16(%acc[0..11], broadcast6(A_panel, 6*%k), load_tile2(B_panel, 16*%k))\n"
    "}\n"
    "%acc[0..11]:v<W,f32> = fmul(%acc[0..11], broadcast(alpha))\n"
    "wave.if(beta_is_zero) {\n"
    "  store_tile6x16(C_tile, ldc, %acc[0..11])\n"
    "}\n"
    "wave.if(not beta_is_zero) {\n"
    "  store_tile6x16(C_tile, ldc, ffma(broadcast(beta), load_tile6x16(C_tile, ldc), %acc[0..11]))\n"
    "}\n"
    "wave.return_void\n";

// Tier 1: @wave dataflow == the template's (alpha scale, beta combine, accumulator chain).
inline std::string check_wave_dataflow(const UnitModel& M) {
    if (!M.wave || M.wave->header != kWaveHeader) return std::format("@wave header must be '{}'", kWaveHeader);
    std::string got;
    render_wave(M.wave->body, 0, [](const Stmt& s) { return !is_proof_stmt(s); }, got);
    if (got != kWaveDataflow) return "@wave dataflow differs from the 6x16 template (acc = sum_k fma(A, B); acc *= alpha; C' = acc | fma(beta, C, acc))";
    return {};
}

// The single wave.loop of the @wave program (nullptr if absent or not unique).
inline const Stmt* wave_loop(const UnitModel& M) {
    if (!M.wave) return nullptr;
    const Stmt* loop = nullptr;
    for (const Stmt& s : M.wave->body) {
        if (!s.head.starts_with("wave.loop")) continue;
        if (loop) return nullptr;
        loop = &s;
    }
    return loop;
}

// The canonical @axiom postcondition of the template, with the gamma_f32 budget as a hole.
inline std::string canonical_postcondition(std::string_view budget) {
    return std::format(
        "forall(r in 0..6, c in 0..16: abs(real(C'[r*ldc+c]) - (real(alpha) * sum_real(k in 0..K: real(A_panel[6*k+r]) * "
        "real(B_panel[16*k+c])) + real(beta) * real(C[r*ldc+c]))) <= gamma_f32({}) * (abs(real(alpha)) * sum_real(k in 0..K: "
        "abs(real(A_panel[6*k+r]) * real(B_panel[16*k+c]))) + abs(real(beta) * real(C[r*ldc+c]))))",
        budget);
}
inline constexpr std::string_view kEnsuresBetaZero = "beta_is_zero => reads(C_tile) == empty";
inline constexpr std::string_view kEnsuresRows = "writes(C_tile) subset_of rows(C_tile, 6, 16, ldc)";

// ---- control flow around the alpha scale -----------------------------------------------------
// After the last k-loop latch the only branch before the C stores is the beta_is_zero test
// (mov r8d, [rcx+48]; test r8d, 1; jnz), and no branch enters the block between the loop exit
// and that test: every path from the loops to C passes every alpha vmulps exactly once.
// Returns the index of the beta branch, or an error.
inline std::expected<size_t, std::string> beta_branch(std::span<const XInst> X, const Shape& S) {
    size_t j = S.store;
    while (j < X.size() && X[j].flow != Flow::Jcc && X[j].flow != Flow::Jmp && X[j].flow != Flow::Ret) ++j;
    if (j >= X.size() || j < S.store + 2) return std::unexpected(std::string("no beta_is_zero branch after the k loops"));
    const XInst &br = X[j], &tst = X[j - 1], &mv = X[j - 2];
    const bool is_test = legacy(tst) && tst.op == 0xF7 && tst.digit == 0 && !tst.mem && !tst.W && tst.rm == R8 && tst.has_imm && tst.imm == 1;
    const bool is_mov = legacy(mv) && mv.op == 0x8B && !mv.W && !mv.o66 && plain_mem(mv, RCX) && mv.m.disp == kCtxFlags && mv.reg == R8;
    if (br.flow != Flow::Jcc || br.cc != 5 || !is_test || !is_mov || br.target <= int64_t(br.offset)) {
        return std::unexpected(std::format("{}: the first branch after the k loops is not 'mov r8d, [rcx+48]; test r8d, 1; jnz' "
                                           "(alpha scaling must not be skippable)", at(br)));
    }
    for (const XInst& x : X) {
        if (x.flow != Flow::Jcc && x.flow != Flow::Jmp) continue;
        if (x.target > int64_t(X[S.store].offset) && x.target <= int64_t(br.offset)) {
            return std::unexpected(std::format("{}: branch into the alpha-scaling block (target 0x{:04x})", at(x), x.target));
        }
    }
    return j;
}

// rdx / r8 are the A / B cursors: each is written before the k loops only by its single
// GemmMicroCtx load (A_panel @0, B_panel @8), and inside the loops only by the cursor add.
inline std::string check_cursors(std::span<const XInst> X, const Shape& S) {
    const size_t first = S.loops.front().head, last = S.loops.back().latch;
    for (const auto& [reg, disp, name] : {std::tuple{int(RDX), kCtxA, "A_panel (rdx)"}, std::tuple{int(R8), kCtxB, "B_panel (r8)"}}) {
        size_t loads = 0;
        for (size_t i = 0; i <= last; ++i) {
            if (!((gpr_defs(X[i]) >> reg) & 1u)) continue;
            const bool in_loop = std::ranges::any_of(S.loops, [&](const KLoop& L) { return i >= L.head && i < L.latch; });
            if (in_loop && is_grp1_imm(X[i], 0, reg, true)) continue;
            if (i < first && is_load64(X[i], RCX, disp) && X[i].reg == reg && loads++ == 0) continue;
            return std::format("{}: the {} cursor must be loaded once from [rcx+{}] and advanced only by the loop add", at(X[i]), name, disp);
        }
        if (loads != 1) return std::format("the {} cursor is not loaded from [rcx+{}]", name, disp);
    }
    return {};
}

}  // namespace gemm

// ---- Tier 1 ------------------------------------------------------------------------------
inline void gemm_tier1(const UnitModel& M, std::span<const XInst> X, TierReport& R) {
    if (M.fp_mode != "bounded_reassoc") {
        fail(R, "tier1.fp_mode", "@axiom", "the 6x16 template contracts a*b+c into FMA and scales by alpha after the sum: fp.mode(bounded_reassoc) required");
        return;
    }
    // (0) the IR states exactly the template's contract: canonical @wave dataflow (one alpha scale
    // after the K-step chain, then the beta combine) and the canonical @axiom postcondition (the
    // gamma_f32 budget is checked in (c)); the size domain is parsed for the Higham domain check.
    if (const std::string why = gemm::check_wave_dataflow(M); !why.empty()) {
        fail(R, "tier1.gemm_wave", "@wave", why);
        return;
    }
    const auto budget = find_gamma(M.ensures);
    const bool ens_ok = budget && M.ensures.size() == 3 && M.ensures[0] == gemm::canonical_postcondition(*budget) &&
                        M.ensures[1] == gemm::kEnsuresBetaZero && M.ensures[2] == gemm::kEnsuresRows;
    if (!ens_ok) {
        fail(R, "tier1.gemm_postcondition", "@axiom ensures",
             "the postcondition must be |C' - (alpha * sum_k A*B + beta * C)| <= gamma_f32(d) * (|alpha| * sum_k |A*B| + |beta * C|), "
             "beta_is_zero => reads(C_tile) == empty, writes(C_tile) subset_of rows(C_tile, 6, 16, ldc)");
        return;
    }
    const gemm::IrContract IC = gemm::ir_contract(M);
    if (!IC.err.empty()) {
        fail(R, "tier1.gemm_contract", "@axiom", IC.err);
        return;
    }
    R.proofs.push_back("@wave dataflow and @axiom postcondition == the 6x16 template contract (alpha scales sum_k A*B once, beta scales C)");
    ++R.obligations;
    const gemm::Shape S = gemm::analyze(X);
    if (!S.err.empty()) {
        fail(R, "tier1.gemm_shape", "machine code", S.err);
        return;
    }
    const auto beta_br = gemm::beta_branch(X, S);
    if (!beta_br) {
        fail(R, "tier1.gemm_control", "machine code", beta_br.error());
        return;
    }
    // (a) decoded frame == IR abi.spill_frame
    const uint32_t want = M.spill ? spill_frame_bytes(M.spill_gprs, M.spill_xmms, M.spill_scratch) : 0;
    if (!M.spill) {
        fail(R, "tier1.spill_frame", "@silicon", "the template uses a callee-saved frame but the IR declares no abi.spill_frame");
    } else if (S.frame.gprs != M.spill_gprs || S.frame.xmms != M.spill_xmms || S.frame.bytes != want) {
        fail(R, "tier1.spill_frame", "@silicon: abi.spill_frame",
             std::format("decoded frame (gprs=0x{:04x} xmms=0x{:04x} {} B) != IR (gprs=0x{:04x} xmms=0x{:04x} {} B)", S.frame.gprs, S.frame.xmms, S.frame.bytes,
                         M.spill_gprs, M.spill_xmms, want));
    } else {
        R.proofs.push_back(std::format("abi.spill_frame: {} pushes + sub rsp, {} + {} xmm saves == IR contract; {} epilogue(s) restore in reverse order",
                                       std::popcount(S.frame.gprs), S.frame.bytes, std::popcount(S.frame.xmms), S.frame.epilogue_start.size()));
        ++R.obligations;
    }
    // (b) accumulator discipline over the whole unit
    std::set<size_t> in_loop;
    for (const auto& L : S.loops) {
        for (size_t i = L.head; i <= L.latch; ++i) in_loop.insert(i);
        R.proofs.push_back(std::format("k loop @0x{:04x}: {} k step(s) / trip; each of the 12 accumulators receives exactly one k-ordered vfmadd231ps per "
                                       "step (A row r broadcast x B half h -> ymm(4+2r+h))",
                                       X[L.head].offset, L.steps));
        ++R.obligations;
    }
    const size_t first_loop = S.loops.front().head, last_latch = S.loops.back().latch;
    const size_t epi = *std::min_element(S.frame.epilogue_start.begin(), S.frame.epilogue_start.end());
    std::array<int, 16> zeroed{}, alpha_mul{}, beta_fma{}, other_def{};
    std::array<size_t, 16> alpha_at{};
    int alpha_reg = -1, beta_reg = -1;
    for (size_t i = S.frame.prologue_end; i < epi; ++i) {
        if (in_loop.count(i)) continue;
        const XInst& x = X[i];
        if (gemm::is_bcast_mem(x) && x.L && gemm::plain_mem(x, gemm::RCX)) {
            if (x.m.disp == gemm::kCtxAlpha && i > last_latch && i < *beta_br) alpha_reg = x.reg;
            if (x.m.disp == gemm::kCtxBeta) beta_reg = x.reg;
        }
        if (!x.vex || x.reg < 4 || x.reg > 15) continue;
        if (is_vex_op(x, 1, 0, 0x11) || is_vex_op(x, 1, 0, 0x29)) continue;  // stores read the accumulator
        const size_t r = size_t(x.reg);
        if (is_vex_op(x, 1, 0, 0x57) && !x.mem && x.vvvv == x.reg && x.rm == x.reg && i < first_loop) {
            ++zeroed[r];
        } else if (is_vex_op(x, 1, 0, 0x59) && x.L && !x.mem && x.vvvv == x.reg && alpha_reg >= 0 && x.rm == alpha_reg && i > last_latch &&
                   i < *beta_br) {
            ++alpha_mul[r];
            alpha_at[r] = i;
        } else if (gemm::is_fma231ps(x) && x.mem && beta_reg >= 0 && x.vvvv == beta_reg && alpha_mul[r] == 1 && i > alpha_at[r]) {
            ++beta_fma[r];
        } else {
            ++other_def[r];
        }
    }
    for (size_t r = 4; r < 16; ++r) {
        if (zeroed[r] != 1 || alpha_mul[r] != 1 || beta_fma[r] != 1 || other_def[r] != 0) {
            fail(R, "tier1.gemm_accumulator", std::format("ymm{}", r),
                 std::format("zeroed {}x, alpha-scaled {}x, beta-combined {}x, other writes {}x (need 1, 1, 1, 0)", zeroed[r], alpha_mul[r], beta_fma[r],
                             other_def[r]));
        }
    }
    if (!R.diagnostics.empty()) return;
    R.proofs.push_back("accumulators ymm4..ymm15: zeroed once, then K k-ordered fmas, alpha-scaled once (vmulps) on the straight-line block "
                       "between the last k-loop exit and the only beta_is_zero branch (no branch skips or enters it), beta-combined once "
                       "(vfmadd231ps [C]) => D_code(K) = K + 2 roundings per element (K + 1 when beta_is_zero)");
    ++R.obligations;
    // (c) D_code(K) = K + 2 <= D_axiom(K) for all K (D_axiom affine: + / * over K and literals)
    const auto gamma = find_gamma(M.ensures);
    const auto gex = gamma ? parse_ex(*gamma) : std::nullopt;
    if (!gex) {
        fail(R, "tier1.gamma_missing", "@axiom", "ensures must state a parsable gamma_f32(...) budget");
        return;
    }
    const std::string Kn = M.trip_name();
    std::function<bool(const Ex&)> polynomial = [&](const Ex& e) {
        if (e.k == Ex::K::Num) return true;
        if (e.k == Ex::K::Sym) return e.name == Kn;
        if (e.k == Ex::K::Bin && (e.name == "+" || e.name == "*") && e.kids.size() == 2) return polynomial(e.kids[0]) && polynomial(e.kids[1]);
        return false;
    };
    if (!polynomial(*gex)) {
        fail(R, "tier1.gamma_nonaffine", "@axiom ensures", std::format("gamma_f32({}) must be built from {}, literals, + and *", *gamma, Kn));
        return;
    }
    auto D = [&](int64_t k) { return eval_int(*gex, IntEnv{{Kn, k}}); };
    const auto d0 = D(0), d1 = D(1);
    if (!d0 || !d1) {
        fail(R, "tier1.gamma_unparsable", "@axiom ensures", std::format("gamma_f32({}) is not evaluable", *gamma));
        return;
    }
    const int64_t c0 = *d0, c1 = *d1 - *d0;
    for (int64_t k : {int64_t(2), int64_t(3), int64_t(7), int64_t(64), int64_t(1000), int64_t(1) << 20, int64_t(1) << 40}) {
        const auto dk = D(k);
        if (!dk || *dk != c0 + c1 * k) {
            fail(R, "tier1.gamma_nonaffine", "@axiom ensures", std::format("gamma_f32({}) is not affine in {}", *gamma, Kn));
            return;
        }
    }
    if (c1 < 1 || c0 < 2) {
        fail(R, "tier1.gamma_budget_exceeded", "@axiom ensures",
             std::format("D_code({0}) = {0} + 2 exceeds D_axiom({0}) = {1} + {2}*{0} for some {0}: @axiom promises an impossibly tight bound", Kn, c0, c1));
        return;
    }
    R.proofs.push_back(std::format("Higham: D_code({0}) = {0} + 2 <= D_axiom({0}) = gamma_f32({1}) = {2} + {3}*{0} for every {0} >= 0", Kn, *gamma, c0, c1));
    ++R.obligations;
    // (d) Higham domain: gamma_f32(d) is a (finite, positive) bound only for d * 2^-24 < 1. The
    // affine budget is largest at K = K_max, so it must stay below 2^24 there (this also gives
    // (K_max + 2) * 2^-24 < 1 for the code's own depth).
    const auto dmax = mul_ck(c1, int64_t(IC.k_max));
    if (!dmax || *dmax > gemm::kGammaDepthLimit - c0 || IC.k_max + 2 > uint64_t(gemm::kGammaDepthLimit)) {
        fail(R, "tier1.gamma_domain", "@axiom req proof.size",
             std::format("D_axiom({0}) at {0} = {1} reaches 2^24: gamma_f32 is not a valid bound on the declared domain", Kn, IC.k_max));
        return;
    }
    R.proofs.push_back(std::format("Higham domain: D_axiom({0}) <= {1} + {2}*{3} = {4} < 2^24 for every {0} <= {3} (req proof.size): gamma_f32 finite and "
                                   "positive on the whole certified domain",
                                   Kn, c0, c1, IC.k_max, c0 + *dmax));
    ++R.obligations;
    R.summary = std::format("{} obligations: frame contract, 12 k-ordered accumulators, gamma_f32({}) budget", R.obligations, *gamma);
}

// ---- Tier 2 ------------------------------------------------------------------------------
inline void gemm_tier2(const UnitModel& M, std::span<const XInst> X, TierReport& R) {
    // The obligations below are discharged against the IR's own size domain and region extents
    // (never against the template's assumptions about them).
    const gemm::IrContract IC = gemm::ir_contract(M);
    if (!IC.err.empty()) {
        fail(R, "tier2.gemm_contract", "@axiom", IC.err);
        return;
    }
    const gemm::Shape S = gemm::analyze(X);
    if (!S.err.empty()) {
        fail(R, "tier2.gemm_shape", "machine code", S.err);
        return;
    }
    {
        const Stmt* loop = gemm::wave_loop(M);
        std::string bounds;
        if (loop) gemm::render_wave(loop->body, 0, [](const Stmt& st) { return st.head.starts_with("proof.affine_bounds("); }, bounds);
        if (bounds != "proof.affine_bounds(6*%k + 5 < 6*K)\nproof.affine_bounds(16*%k + 15 < 16*K)\n") {
            fail(R, "tier2.gemm_contract", "@wave", "the k loop must witness proof.affine_bounds(6*%k + 5 < 6*K) and (16*%k + 15 < 16*K)");
            return;
        }
    }
    if (const std::string why = gemm::check_cursors(X, S); !why.empty()) {
        fail(R, "tier2.gemm_cursor", "machine code", why);
        return;
    }
    const auto beta_br = gemm::beta_branch(X, S);
    if (!beta_br) {
        fail(R, "tier2.gemm_control", "machine code", beta_br.error());
        return;
    }
    uint64_t sat_calls = 0;
    auto record = [&](const bv::ProofResult& pr, const std::string& what) {
        ++sat_calls;
        if (pr.proven) {
            R.proofs.push_back(std::format("{}  [{}; {} CNF vars, {} conflicts, {:.0f} us]", what, pr.structural ? "UNSAT by AIG strash" : "UNSAT", pr.cnf_vars,
                                           pr.sat.conflicts, pr.elapsed_us));
            ++R.obligations;
            return;
        }
        std::string cex;
        for (const auto& [k, v] : pr.counterexample) cex += std::format(" {}={}", k, v);
        fail(R, "tier2.access_bounds", what, std::format("{}:{}", pr.verdict(), cex.empty() ? " (no model)" : cex));
    };
    // (a) GemmMicroCtx: rcx is never written; every [rcx + d] is a field read of the right width.
    size_t ctx_reads = 0;
    for (const XInst& x : X) {
        if (gpr_defs(x) & (1u << gemm::RCX)) fail(R, "tier2.ctx", gemm::at(x), "rcx (&GemmMicroCtx) is overwritten");
        if (!x.mem || x.m.base != gemm::RCX) continue;
        const int64_t d = x.m.disp;
        const bool q64 = gemm::is_load64(x, gemm::RCX, d) && (d == gemm::kCtxA || d == gemm::kCtxB || d == gemm::kCtxC || d == gemm::kCtxK || d == gemm::kCtxLdc);
        const bool d32 = gemm::legacy(x) && x.op == 0x8B && !x.W && !x.o66 && gemm::plain_mem(x, gemm::RCX) && d == gemm::kCtxFlags;
        const bool f32 = gemm::is_bcast_mem(x) && gemm::plain_mem(x, gemm::RCX) && (d == gemm::kCtxAlpha || d == gemm::kCtxBeta);
        if (!(q64 || d32 || f32)) {
            fail(R, "tier2.ctx", gemm::at(x), std::format("[rcx+{}] is not a GemmMicroCtx field read of the right width", d));
        } else {
            ++ctx_reads;
        }
    }
    R.proofs.push_back(std::format("GemmMicroCtx: {} reads, each a field at its exact offset and width; rcx never written; reserved never read", ctx_reads));
    ++R.obligations;
    R.proofs.push_back("cursors: rdx = [rcx+0] (A_panel), r8 = [rcx+8] (B_panel), each loaded once before the k loops and advanced only by its loop add");
    ++R.obligations;
    // (b) panel affine offsets for every k loop, every 64-bit K <= K_max (req proof.size), against
    // the declared extents |A_panel| = 4*(a0 + a1*K), |B_panel| = 4*(b0 + b1*K) bytes. Coefficients
    // <= 2^30 and K <= 2^24 keep every term far below 2^64 (no wrap in the bit-vector model).
    const unsigned U = S.loops.front().steps, sh = unsigned(std::countr_zero(U));
    bv::BvSolver s;
    const bv::BV K = s.var("K", 64), t = s.var("t", 64);
    const bv::ALit k_ok = s.ule(K, bv::BvSolver::constant(IC.k_max, 64));
    const bv::BV main_trips = s.lshr(K, sh);
    for (size_t li = 0; li < S.loops.size(); ++li) {
        const gemm::KLoop& L = S.loops[li];
        const bool cleanup = li == 1;
        const bv::BV trips = cleanup ? s.and_(K, bv::BvSolver::constant(U - 1, 64)) : main_trips;
        for (const auto& [stride, max_off, name, ext] :
             {std::tuple{int64_t(24), L.a_max, "A", IC.a}, std::tuple{int64_t(64), L.b_max, "B", IC.b}}) {
            if (max_off < 0) continue;
            bv::BV base = s.mul_const(t, uint64_t(stride) * L.steps);
            if (cleanup) base = s.add(base, s.mul_const(main_trips, uint64_t(stride) * U));
            const bv::BV last = s.add(base, bv::BvSolver::constant(uint64_t(max_off), 64));
            const bv::BV extent = s.add(bv::BvSolver::constant(4 * uint64_t(ext.c0), 64), s.mul_const(K, 4 * uint64_t(ext.c1)));
            s.clear_assumptions();
            s.assume(k_ok);
            s.assume(s.ult(t, trips));
            record(s.prove(s.ult(last, extent)),
                   std::format("{} loop @0x{:04x}: {}_panel byte offset {}*t{} + {} < 4*({} + {}*K) = |{}_panel| for every trip t, every K <= {}",
                               cleanup ? "cleanup" : "main", X[L.head].offset, name, stride * L.steps,
                               cleanup ? std::format(" + {}*(K >> {})", stride * U, sh) : std::string(), max_off, ext.c0, ext.c1, name,
                               IC.k_max));
        }
        size_t misaligned = 0;
        for (int64_t d : L.b_disps) misaligned += (d % 32) != 0;
        if (misaligned || L.b_inc % 32) {
            fail(R, "tier2.alignment", gemm::at(X[L.head]), "vmovaps B access is not 32-byte aligned relative to B_panel");
        } else {
            R.proofs.push_back(std::format("loop @0x{:04x}: {} vmovaps B loads at 32B multiples, cursor step {}: aligned under req proof.align(B_panel, 32)",
                                           X[L.head].offset, L.b_disps.size(), L.b_inc));
            ++R.obligations;
        }
    }
    // (c) C rows: row pointers recovered from the lea chain (base = [rcx+16], stride = [rcx+32])
    std::array<int, 16> coef;
    coef.fill(-1);
    int ldc_reg = -1;
    std::map<std::pair<int, int64_t>, std::array<int, 2>> stores;  // (row, disp) -> {beta path, beta_zero path}
    std::set<std::pair<int, int64_t>> reads;
    int path = 0;  // 0 before the beta branch, 1 fall-through (beta != 0), 2 after the jmp (beta_is_zero)
    for (size_t i = S.store; i < X.size(); ++i) {
        const XInst& x = X[i];
        if (gemm::is_load64(x, gemm::RCX, gemm::kCtxC)) {
            coef[size_t(x.reg)] = 0;
            if (x.reg == ldc_reg) ldc_reg = -1;
            continue;
        }
        if (gemm::is_load64(x, gemm::RCX, gemm::kCtxLdc)) {
            ldc_reg = x.reg;
            coef[size_t(x.reg)] = -1;
            continue;
        }
        if (gemm::legacy(x) && x.op == 0x8D && x.W && x.mem && x.m.base >= 0 && !x.m.vsib && coef[size_t(x.m.base)] >= 0 && ldc_reg >= 0 &&
            x.m.index == ldc_reg && x.m.disp == 0 && x.reg != ldc_reg) {
            coef[size_t(x.reg)] = coef[size_t(x.m.base)] + x.m.scale;
            continue;
        }
        if (x.flow == Flow::Jcc && path == 0 && i == *beta_br) {
            path = 1;
            continue;
        }
        if (x.flow == Flow::Jmp && path == 1) {
            path = 2;
            continue;
        }
        if (x.mem && x.m.base != gemm::RCX && x.m.base != gemm::RSP) {
            const int c = x.m.base >= 0 ? coef[size_t(x.m.base)] : -1;
            const bool st = is_vex_op(x, 1, 0, 0x11) && x.L;
            const bool rd = gemm::is_fma231ps(x);
            if (c < 0 || x.m.index >= 0 || x.m.vsib || (!st && !rd)) {
                fail(R, "tier2.c_rows", gemm::at(x), "C is accessed only as vmovups / vfmadd231ps ymm through a recovered row pointer");
                continue;
            }
            if (path == 0) fail(R, "tier2.c_rows", gemm::at(x), "C access before the beta_is_zero branch");
            if (st && path >= 1) ++stores[{c, x.m.disp}][size_t(path - 1)];
            if (rd) {
                if (path != 1) fail(R, "tier2.c_rows", gemm::at(x), "C read outside the beta != 0 path");
                reads.insert({c, x.m.disp});
            }
            continue;
        }
        const uint16_t defs = gpr_defs(x);
        for (int r = 0; r < 16; ++r) {
            if ((defs >> r) & 1u) {
                coef[size_t(r)] = -1;
                if (r == ldc_reg) ldc_reg = -1;
            }
        }
    }
    bool rows_ok = stores.size() == 12 && reads.size() == 12;
    for (const auto& [key, cnt] : stores) rows_ok = rows_ok && key.first <= 5 && (key.second == 0 || key.second == 32) && cnt[0] == 1 && cnt[1] == 1;
    // Every beta read is one of the 12 (row, half) sites as well: distinct is not legal.
    for (const auto& key : reads) rows_ok = rows_ok && key.first >= 0 && key.first <= 5 && (key.second == 0 || key.second == 32) && stores.count(key);
    if (!rows_ok) {
        fail(R, "tier2.c_rows", "machine code",
             std::format("each of the 6 rows x 2 halves must be stored exactly once per beta path ({} store sites, {} beta reads)", stores.size(), reads.size()));
    } else {
        R.proofs.push_back("C rows: 12 (row, half) sites C + r*ldc_bytes + 32h, each stored exactly once on the beta != 0 and the beta_is_zero path, "
                           "read only on the beta != 0 path");
        ++R.obligations;
        // Declared |C_tile| = 4*(c0 + c1*ldc) bytes for every ldc_min <= ldc <= 2^56 (c1 <= 16, c0 <= 2^30: no wrap).
        const bv::BV ldc = s.var("ldc", 64);
        s.clear_assumptions();
        s.assume(s.uge(ldc, bv::BvSolver::constant(IC.ldc_min, 64)));
        s.assume(s.ule(ldc, bv::BvSolver::constant(uint64_t(1) << 56, 64)));
        const bv::BV extent = s.shl(s.add(s.mul_const(ldc, uint64_t(IC.c.c1)), bv::BvSolver::constant(uint64_t(IC.c.c0), 64)), 2);
        for (int r = 0; r <= 5; ++r) {
            const bv::BV last = s.add(s.mul_const(s.shl(ldc, 2), uint64_t(r)), bv::BvSolver::constant(32 + 31, 64));
            record(s.prove(s.ult(last, extent)), std::format("C row {}: {}*ldc_bytes + 32 + 31 < 4*({}*ldc + {}) = |C_tile| for every {} <= ldc <= 2^56",
                                                             r, r, IC.c.c1, IC.c.c0, IC.ldc_min));
        }
        // Rows are disjoint (each element is written once, and a beta read sees the caller's C):
        // the 64-byte row window must not reach the next row, 64 <= ldc_bytes = 4*ldc.
        record(s.prove(s.ule(bv::BvSolver::constant(64, 64), s.shl(ldc, 2))),
               std::format("C rows disjoint: 16 floats <= ldc for every {} <= ldc <= 2^56", IC.ldc_min));
    }
    R.summary = std::format("{} obligations ({} SAT calls): ctx fields, panel affine bounds, B alignment, C row extents", R.obligations, sat_calls);
}

// ---- Tier 3 ------------------------------------------------------------------------------
inline void gemm_tier3(const UnitModel& M, std::span<const XInst> X, TierReport& R) {
    // (0) trip witness: the single @wave loop runs %k = 0 .. K step 1 and its termination witness
    // is exactly steps = K (the trip parameter), the count the ranking / partition proofs establish.
    {
        const std::string Kn = M.trip_name();
        const Stmt* loop = gemm::wave_loop(M);
        std::vector<std::string> witness;
        if (loop) {
            for (const Stmt& st : loop->body) {
                if (st.head.starts_with("proof.terminates(")) witness.push_back(st.head);
            }
        }
        const auto steps = witness.size() == 1 && witness[0].starts_with("proof.terminates(steps = ") && witness[0].back() == ')'
                               ? parse_ex(std::string_view(witness[0]).substr(25, witness[0].size() - 26))
                               : std::nullopt;
        if (!loop || loop->head != std::format("wave.loop iv(%k = 0 .. {} step 1)", Kn) || !steps || steps->k != Ex::K::Sym ||
            steps->name != Kn) {
            fail(R, "tier3.trip_witness", "@wave",
                 std::format("the k loop must be 'wave.loop iv(%k = 0 .. {0} step 1)' with exactly proof.terminates(steps = {0})", Kn));
            return;
        }
        R.proofs.push_back(std::format("trip witness: wave.loop %k = 0 .. {0} step 1, proof.terminates(steps = {0})", Kn));
        ++R.obligations;
    }
    const gemm::Shape S = gemm::analyze(X);
    if (!S.err.empty()) {
        fail(R, "tier3.gemm_shape", "machine code", S.err);
        return;
    }
    // Control flow: the only exits of the k loops reach the alpha block, which is straight-line up
    // to the single beta_is_zero branch and is entered by no other branch.
    if (const auto br = gemm::beta_branch(X, S); !br) {
        fail(R, "tier3.cfg", "machine code", br.error());
        return;
    }
    // (a) ranking: rax is the only counter, written only by its guard and its dec; entered nonzero.
    const unsigned U = S.loops.front().steps, sh = unsigned(std::countr_zero(U));
    for (size_t li = 0; li < S.loops.size(); ++li) {
        const gemm::KLoop& L = S.loops[li];
        size_t g = L.head;
        while (g > 0 && gemm::is_nop(X[g - 1])) --g;
        bool ok = g >= 3;
        if (ok) {
            const XInst& jz = X[g - 1];
            const XInst& op = X[g - 2];
            const XInst& mv = X[g - 3];
            const bool mov_k = gemm::legacy(mv) && mv.op == 0x89 && mv.W && !mv.mem && mv.rm == gemm::RAX && mv.reg == gemm::R9;
            bool shape = false;
            if (li == 1) shape = gemm::is_grp1_imm(op, 4, gemm::RAX, false) && op.imm == int64_t(U - 1);
            else if (sh) shape = gemm::legacy(op) && op.op == 0xC1 && op.digit == 5 && op.W && !op.mem && op.rm == gemm::RAX && op.imm == int64_t(sh);
            else shape = gemm::legacy(op) && op.op == 0x85 && op.W && !op.mem && op.rm == gemm::RAX && op.reg == gemm::RAX;
            ok = mov_k && shape && jz.flow == Flow::Jcc && jz.cc == 4 && jz.target > int64_t(X[L.latch].offset);
        }
        for (size_t i = L.head; i < L.latch && ok; ++i) ok = !((gpr_defs(X[i]) >> gemm::RAX) & 1u) || i + 1 == L.latch;
        if (!ok) {
            fail(R, "tier3.ranking", gemm::at(X[L.head]), "k loop is not entered through mov rax, r9; shr|and|test; jz past the loop, or rax is written in the body");
            continue;
        }
        R.proofs.push_back(std::format("loop @0x{:04x}: ranking counter rax = {} is nonzero on entry (ZF guard) and decremented once per trip -> terminates",
                                       X[L.head].offset, li == 1 ? std::format("K & {}", U - 1) : sh ? std::format("K >> {}", sh) : std::string("K")));
        ++R.obligations;
    }
    size_t k_writes = 0, k_loads = 0;
    for (const XInst& x : X) {
        const bool def = (gpr_defs(x) >> gemm::R9) & 1u;
        k_writes += def;
        k_loads += def && gemm::is_load64(x, gemm::RCX, gemm::kCtxK) && x.reg == gemm::R9 && x.offset < X[S.loops.front().head].offset;
    }
    if (k_writes != 1 || k_loads != 1) fail(R, "tier3.ranking", "machine code", "r9 (K) must be written exactly once, from [rcx+24], before the k loops");
    {
        bv::BvSolver s;
        const bv::BV K = s.var("K", 64);
        bv::BV total = s.shl(s.lshr(K, sh), sh);
        if (S.loops.size() == 2) total = s.add(total, s.and_(K, bv::BvSolver::constant(U - 1, 64)));
        const auto pr = s.prove(s.eq(total, K));
        if (pr.proven) {
            R.proofs.push_back(std::format("k partition: {}*(K >> {}){} == K for every 64-bit K  [UNSAT; {} conflicts]", U, sh,
                                           S.loops.size() == 2 ? std::format(" + (K & {})", U - 1) : std::string(), pr.sat.conflicts));
            ++R.obligations;
        } else {
            fail(R, "tier3.partition", "machine code", "the k steps of the main + cleanup loops do not sum to K");
        }
    }
    // (b) concrete translation validation against the bit-exact fmaf oracle
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    auto rnd = [&]() {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return float(int64_t(seed >> 40) - (int64_t(1) << 23)) / float(1 << 23);  // [-1, 1), 24-bit mantissa
    };
    size_t runs = 0;
    uint64_t emu_steps = 0;
    constexpr uint64_t kCtx = 0x100000, kA = 0x200000, kB = 0x300000, kC = 0x400020, kStack = 0x7F0000, kSentinel = 0x5A5A5A5A12345678ull;
    for (uint64_t K : {0ull, 1ull, 2ull, 3ull, 4ull, 5ull, 7ull, 8ull, 16ull, 33ull, 64ull}) {
        for (bool beta_zero : {true, false}) {
            for (uint64_t ldc : {16ull, 21ull}) {
                const std::string what = std::format("K={} ldc={} {}", K, ldc, beta_zero ? "beta_is_zero (NaN C)" : "beta=0.5");
                gemm::Emu e;
                const size_t ictx = e.add("ctx", kCtx, 64, false), iA = e.add("A_panel", kA, size_t(24 * K), false),
                             iB = e.add("B_panel", kB, size_t(64 * K), false), iC = e.add("C_tile", kC, size_t(4 * (5 * ldc + 16)), true),
                             iS = e.add("stack", kStack, 4096, true);
                std::vector<float> a(size_t(6 * K)), b(size_t(16 * K)), c(size_t(5 * ldc + 16));
                for (auto& v : a) v = rnd();
                for (auto& v : b) v = rnd();
                for (auto& v : c) v = beta_zero ? std::numeric_limits<float>::quiet_NaN() : rnd();
                const float alpha = beta_zero ? 1.25f : -0.75f, beta = beta_zero ? 0.0f : 0.5f;
                if (K) {
                    std::memcpy(e.regions[iA].data.data(), a.data(), e.regions[iA].data.size());
                    std::memcpy(e.regions[iB].data.data(), b.data(), e.regions[iB].data.size());
                }
                std::memcpy(e.regions[iC].data.data(), c.data(), e.regions[iC].data.size());
                const uint64_t fields[8] = {kA, kB, kC, K, 4 * ldc,
                                            uint64_t(std::bit_cast<uint32_t>(alpha)) | (uint64_t(std::bit_cast<uint32_t>(beta)) << 32),
                                            beta_zero ? 1ull : 0ull, 0};
                std::memcpy(e.regions[ictx].data.data(), fields, 64);
                const uint64_t rsp0 = kStack + 4096 - 8;  // Win64 entry: rsp = 8 (mod 16), [rsp] = return address
                std::memcpy(e.regions[iS].data.data() + 4096 - 8, &kSentinel, 8);
                for (int r = 0; r < 16; ++r) {
                    e.gpr[r] = 0xC0FFEE0000000000ull + uint64_t(r) * 0x1111;
                    for (int l = 0; l < 8; ++l) e.ymm[r][l] = 0x7FC00000u + uint32_t(r * 8 + l);  // NaN garbage
                }
                e.gpr[gemm::RCX] = kCtx;
                e.gpr[gemm::RSP] = rsp0;
                uint64_t saved_g[16];
                uint32_t saved_x[16][4];
                std::memcpy(saved_g, e.gpr, sizeof(saved_g));
                for (int r = 0; r < 16; ++r) std::memcpy(saved_x[r], e.ymm[r], 16);
                if (!e.run(X, kSentinel, 4'000'000)) {
                    fail(R, "tier3.emulation", what, e.err);
                    continue;
                }
                emu_steps += e.steps;
                ++runs;
                bool abi_ok = e.gpr[gemm::RSP] == rsp0 + 8;
                for (int r : {3, 5, 6, 7, 12, 13, 14, 15}) abi_ok = abi_ok && e.gpr[r] == saved_g[r];
                for (int r = 6; r < 16; ++r) abi_ok = abi_ok && std::memcmp(saved_x[r], e.ymm[r], 16) == 0;
                if (!abi_ok) fail(R, "tier3.abi", what, "rsp, a Win64 callee-saved GPR or xmm6..xmm15 is not restored at ret");
                const gemm::Emu::Region& C = e.regions[iC];
                if (beta_zero && C.reads != 0) fail(R, "tier3.beta_zero_read", what, std::format("{} reads of C_tile although beta_is_zero", C.reads));
                // oracle: k-ordered fmaf chain, * alpha, then fmaf(beta, C, .) unless beta_is_zero
                size_t bad = 0, wbad = 0;
                std::vector<float> out(c.size());
                std::memcpy(out.data(), C.data.data(), C.data.size());
                for (size_t i = 0; i < c.size(); ++i) {
                    const uint64_t row = i / ldc, col = i % ldc;
                    const bool in_tile = row < 6 && col < 16;
                    for (size_t byte = 0; byte < 4; ++byte) wbad += C.wcount[4 * i + byte] != (in_tile ? 1u : 0u);
                    if (!in_tile) {
                        bad += std::bit_cast<uint32_t>(out[i]) != std::bit_cast<uint32_t>(c[i]);
                        continue;
                    }
                    float acc = 0.0f;
                    for (uint64_t k = 0; k < K; ++k) acc = std::fma(a[size_t(6 * k + row)], b[size_t(16 * k + col)], acc);
                    acc = acc * alpha;
                    if (!beta_zero) acc = std::fma(beta, c[i], acc);
                    bad += std::bit_cast<uint32_t>(out[i]) != std::bit_cast<uint32_t>(acc);
                }
                if (bad || wbad) {
                    fail(R, "tier3.oracle", what, std::format("{} C elements differ from the bit-exact fmaf oracle; {} bytes not written exactly once", bad, wbad));
                }
            }
        }
    }
    R.proofs.push_back(std::format("concrete translation validation: {} emulated runs ({} instructions), K in {{0,1,2,3,4,5,7,8,16,33,64}} x "
                                   "{{beta_is_zero (NaN C), beta = 0.5}} x ldc in {{16, 21}}: bit-exact vs the k-ordered fmaf oracle, C never read when "
                                   "beta_is_zero, each tile element written exactly once, padding untouched, no access outside ctx / panels / C_tile / "
                                   "frame, callee-saved GPRs + xmm6..xmm15 restored, rsp balanced",
                                   runs, emu_steps));
    ++R.obligations;
    R.summary = std::format("{} k loop(s) ranked, k partition proven, {} bit-exact emulated oracle runs", S.loops.size(), runs);
}

}  // namespace hv

namespace hv {

// =====================================================================================
// Phase 2: uop.template(axpy_f32.aot_regime_nt) -- three AOT cache regimes + vmovntps streaming
// =====================================================================================
// The generic Tier 1 / 2 / 3 obligations run first (strict_ieee inventory, partition / affine /
// tail-mask proofs, CFG + ranking + zero-trip + bounded translation validation up to 2^20). The
// template-specific obligations below are re-derived from the IR and the TCB listing only:
//   Tier 1  @axiom / @topology / @wave contract (exact signature, fma postcondition, fenced(writes(Y)),
//           nt_bypass residency, canonical three-regime @wave), FP inventory (vfmadd231ps only, its
//           multiplier = the single broadcast of KernelCtx.alpha), per-block dataflow isomorphism
//           store(Y, d) <- fma(alpha, X[d], Y[d]) for every vmovaps / vmovntps / vmaskmovps store,
//           and the fenced exit `sfence; vzeroupper; ret` with no branch past the sfence
//   Tier 2  KernelCtx reads (rodata@0 qword, alpha@8+8*idx(alpha) dword, never written) inside the
//           64-byte context, rodata reads inside lane_iota, lock-step X / Y cursors, and bit-vector
//           proofs: 32B alignment of every vmovaps / vmovntps access, the regime thresholds bound to
//           the @wave regime table, every regime's index partition and block bounds, and the
//           prefetch window (every prefetched line inside X[0..N) / Y[0..N))
//   Tier 3  bit-exact concrete emulation across all three regimes (incl. both thresholds and their
//           successors, 2^21 + 1 .. ) against an fmaf oracle: exact-once writes of Y[0..N), X
//           untouched, #GP alignment, region / guard bounds, prefetch lines, regime path taken,
//           and no non-temporal store pending at ret (sfence executed after the last vmovntps)
inline constexpr std::string_view kAxpyAotTemplateName = "axpy_f32.aot_regime_nt";

namespace axpy_aot {

enum : int { RAX = 0, RCX = 1, RDX = 2, RSP = 4, R8 = 8, R9 = 9, R10 = 10, R11 = 11 };

inline std::string at(const XInst& x) { return std::format("pc=0x{:04x}", x.offset); }
inline bool legacy(const XInst& x) { return !x.vex && !x.two_byte; }
inline bool is_sfence(const XInst& x) { return !x.vex && x.two_byte && x.op2 == 0xAE && !x.mem && x.digit == 7 && x.rm == 0; }
inline bool is_vzeroupper(const XInst& x) { return x.vex && x.map == 1 && x.opc == 0x77 && !x.L; }
inline bool is_prefetch(const XInst& x) { return !x.vex && x.two_byte && x.op2 == 0x18; }
inline bool is_nop(const XInst& x) { return (!x.vex && x.two_byte && x.op2 == 0x1F) || (legacy(x) && x.op == 0x90 && x.embedded < 0 && !x.f3); }
inline bool is_ymm_load(const XInst& x) { return is_vex_op(x, 1, 0, 0x28) && x.L && x.mem; }
inline bool is_ymm_store(const XInst& x) { return is_vex_op(x, 1, 0, 0x29) && x.L && x.mem; }
inline bool is_nt_store(const XInst& x) { return is_vex_op(x, 1, 0, 0x2B) && x.L && x.mem && !x.W; }
inline bool is_fma231(const XInst& x) { return is_vex_op(x, 2, 1, 0xB8) && x.L && !x.W; }
inline bool is_mask_load(const XInst& x) { return is_vex_op(x, 2, 1, 0x2C) && x.L && x.mem && !x.W; }
inline bool is_mask_store(const XInst& x) { return is_vex_op(x, 2, 1, 0x2E) && x.L && x.mem && !x.W; }
inline bool is_bcast_mem(const XInst& x) { return is_vex_op(x, 2, 1, 0x18) && x.L && x.mem && !x.W; }
inline bool plain(const XInst& x, int base) { return x.mem && x.m.base == base && x.m.index < 0 && !x.m.vsib; }

// The @wave program the template implements (independent copy of the encoder's canonical text).
inline constexpr std::string_view kWaveHeader = "pipe<W=8>(N, X, Y, alpha) verifies_algebraic(spec)";
inline constexpr std::string_view kWave =
    "%va:v<8,f32> = splat<8,f32>(alpha)\n"
    "regime.aot(N) {\n"
    "  regime(N <= 4096, l1_direct)\n"
    "  regime(4096 < N <= 2097152, prefetch_t0(X | Y, %i + 128))\n"
    "  regime(2097152 < N, nt_stream(Y))\n"
    "}\n"
    "wave.loop iv(%i = 0 .. align_down(N, 4*W) step 4*W) unroll(4) {\n"
    "  proof.terminates(steps = N / (4*W))\n"
    "  proof.affine_bounds(%i + 4*W - 1 < N)\n"
    "  hint.prefetch_t0(X | Y, %i + 128) when(regime == 1 and %i + 4*W + 144 <= N) {\n"
    "    proof.affine_bounds(%i + 143 < N)\n"
    "  }\n"
    "  store_tile4(Y, %i, ffma(%va, load_tile4(X, %i), load_tile4(Y, %i))) nt_when(regime == 2)\n"
    "}\n"
    "wave.loop iv(%j = align_down(N, 4*W) .. align_down(N, W) step W) {\n"
    "  proof.terminates(steps = (N mod (4*W)) / W)\n"
    "  proof.affine_bounds(%j + W - 1 < N)\n"
    "  store(Y, %j, ffma(%va, load(X, %j), load(Y, %j)))\n"
    "}\n"
    "%m:mask<W> = lane_lt(iota<W>, N mod W)\n"
    "proof.affine_bounds(masked(%m, align_down(N, W) + lane) < N)\n"
    "masked_store(Y, align_down(N, W), %m, ffma(%va, masked_load(X, align_down(N, W), %m), masked_load(Y, align_down(N, W), %m)))\n"
    "fence.store(Y)\n"
    "wave.return_void\n";
inline constexpr std::string_view kEnsuresFma = "forall(i in 0..N: Y'[i] == fma(alpha, X[i], Y[i]))";
inline constexpr std::string_view kEnsuresFenced = "fenced(writes(Y)) before return";
inline constexpr std::string_view kEnsuresWrites = "writes(Y)";

// Regime table parsed from the IR: regime(N <= T1, ..), regime(T1 < N <= T2, ..), regime(T2 < N, nt_stream(Y)).
struct RegimeTable {
    uint64_t t1 = 0, t2 = 0;
    std::string err;
};
inline RegimeTable regime_table(const UnitModel& M) {
    RegimeTable T;
    const Stmt* reg = nullptr;
    for (const Stmt& s : M.wave->body) {
        if (s.head == "regime.aot(N) {" || s.head == "regime.aot(N)") reg = &s;
    }
    if (!reg || reg->body.size() != 3) {
        T.err = "@wave must carry regime.aot(N) with exactly three regimes";
        return T;
    }
    auto num = [](std::string_view s) { return tcb_detail::parse_uint(s); };
    auto c0 = parse_call(reg->body[0].head), c1 = parse_call(reg->body[1].head), c2 = parse_call(reg->body[2].head);
    if (!c0 || !c1 || !c2 || c0->args.size() != 2 || c1->args.size() != 2 || c2->args.size() != 2 || !c0->args[0].starts_with("N <= ") ||
        c2->args[1] != "nt_stream(Y)") {
        T.err = "regime.aot(N) is not (N <= T1, ..), (T1 < N <= T2, ..), (T2 < N, nt_stream(Y))";
        return T;
    }
    const auto t1 = num(std::string_view(c0->args[0]).substr(5));
    const std::string& mid = c1->args[0];
    const size_t a = mid.find(" < N <= ");
    const auto t1b = a == std::string::npos ? std::nullopt : num(std::string_view(mid).substr(0, a));
    const auto t2 = a == std::string::npos ? std::nullopt : num(std::string_view(mid).substr(a + 8));
    const auto t2b = c2->args[0].ends_with(" < N") ? num(std::string_view(c2->args[0]).substr(0, c2->args[0].size() - 4)) : std::nullopt;
    if (!t1 || !t1b || !t2 || !t2b || *t1 != *t1b || *t2 != *t2b || *t1 >= *t2 || *t2 > 0x7FFFFFFFull || *t1 < 256) {
        T.err = "regime thresholds must satisfy 256 <= T1 < T2 <= 2^31 - 1 and agree between neighbouring regimes";
        return T;
    }
    T.t1 = *t1;
    T.t2 = *t2;
    return T;
}

// ---- Tier 1 ----------------------------------------------------------------------------------
inline void tier1(const UnitModel& M, std::span<const XInst> X, TierReport& R) {
    auto bad = [&](std::string code, std::string where, std::string msg) { fail(R, std::move(code), std::move(where), std::move(msg)); };
    // (a) IR contract
    const bool sig = M.params.size() == 4 && M.params[0].name == "N" && M.params[0].u64 && M.params[1].name == "X" && M.params[1].region &&
                     !M.params[1].mut && M.params[1].elem == "f32" && M.params[1].size_expr == "N" && M.params[2].name == "Y" &&
                     M.params[2].region && M.params[2].mut && M.params[2].elem == "f32" && M.params[2].size_expr == "N" &&
                     M.params[3].name == "alpha" && M.params[3].f32 && M.ret_type == "void";
    if (!sig) bad("tier1.aot_contract", "@axiom", "signature must be spec(N:u64, X:region<f32,N>, Y:region_mut<f32,N>, alpha:f32) -> void");
    if (M.fp_mode != "strict_ieee") bad("tier1.aot_contract", "@axiom", "fp.mode must be strict_ieee (one rounding per element)");
    // Subnormal X/Y/alpha are part of the strict_ieee contract: FTZ/DAZ would flush them silently.
    if (M.fp_ftz_daz != "ftz_daz=off") bad("tier1.aot_contract", "@axiom", "fp.mode must declare ftz_daz=off (subnormals are preserved)");
    const bool has_fma = std::find(M.ensures.begin(), M.ensures.end(), kEnsuresFma) != M.ensures.end();
    const bool has_fence = std::find(M.ensures.begin(), M.ensures.end(), kEnsuresFenced) != M.ensures.end();
    if (!has_fma) bad("tier1.aot_contract", "@axiom", std::format("missing postcondition 'ensures {}'", kEnsuresFma));
    if (!has_fence) bad("tier1.aot_contract", "@axiom", std::format("missing postcondition 'ensures {}'", kEnsuresFenced));
    // The postcondition set is exact: an extra clause (e.g. Y'[i] == 0.0) would contradict the fma postcondition
    // and is not discharged by any proof below.
    {
        static constexpr std::string_view kExpected[] = {kEnsuresFma, kEnsuresWrites, kEnsuresFenced};
        const bool exact = M.ensures.size() == std::size(kExpected) &&
                           std::is_permutation(M.ensures.begin(), M.ensures.end(), std::begin(kExpected), std::end(kExpected));
        if (!exact) {
            bad("tier1.aot_contract", "@axiom",
                std::format("postconditions must be exactly {{'{}', '{}', '{}'}} ({} declared)", kEnsuresFma, kEnsuresWrites, kEnsuresFenced,
                            M.ensures.size()));
        }
    }
    if (M.oracle != "spec(0,X,Y,a) == Y") bad("tier1.aot_contract", "@axiom", "oracle must be spec(0,X,Y,a) == Y");
    std::string body;
    gemm::render_wave(M.wave->body, 0, [](const Stmt&) { return true; }, body);
    if (M.wave->header != kWaveHeader || body != kWave) {
        bad("tier1.aot_contract", "@wave", "the @wave program is not the canonical three-regime axpy (l1_direct / prefetch_t0 / nt_stream)");
    }
    if (!R.diagnostics.empty()) return;
    R.proofs.push_back("contract: spec(N:u64, X:region<f32,N>, Y:region_mut<f32,N>, alpha:f32) -> void, strict_ieee, ensures fma per element + "
                       "fenced(writes(Y)) before return, canonical three-regime @wave");
    R.obligations += 2;

    // (b) FP inventory: vfmadd231ps is the only arithmetic; its multiplier is the single alpha broadcast.
    int alpha_reg = -1;
    size_t bcasts = 0, fmas = 0, nts = 0, vstores = 0;
    const int64_t alpha_off = abi::kCtxArgOffset + 8 * 3;
    for (const XInst& x : X) {
        if (!x.vex) continue;
        const bool allowed = is_ymm_load(x) || is_ymm_store(x) || is_nt_store(x) || is_fma231(x) || is_mask_load(x) || is_mask_store(x) ||
                             is_bcast_mem(x) || is_vzeroupper(x) || (is_vex_op(x, 1, 1, 0x6E) && !x.W && !x.L && !x.mem) ||
                             (is_vex_op(x, 2, 1, 0x58) && x.L && !x.mem) || (is_vex_op(x, 1, 1, 0x66) && x.L);
        if (!allowed) bad("tier1.aot_inventory", at(x), std::format("{}: outside the axpy_f32.aot_regime_nt vector inventory", x.mnemonic));
        if (is_bcast_mem(x)) {
            ++bcasts;
            if (!plain(x, R9) || x.m.disp != alpha_off) bad("tier1.aot_alpha", at(x), "vbroadcastss must read KernelCtx.alpha ([r9+32])");
            alpha_reg = x.reg;
        }
        nts += is_nt_store(x);
        vstores += is_ymm_store(x) || is_nt_store(x) || is_mask_store(x);
    }
    if (bcasts != 1 || alpha_reg < 0) bad("tier1.aot_alpha", "machine code", "exactly one vbroadcastss of alpha is required");
    for (const XInst& x : X) {
        if (!x.vex || is_bcast_mem(x)) continue;
        const bool defines = !(is_ymm_store(x) || is_nt_store(x) || is_mask_store(x) || is_vzeroupper(x));
        if (defines && x.reg == alpha_reg) bad("tier1.aot_alpha", at(x), std::format("{} overwrites the alpha register ymm{}", x.mnemonic, alpha_reg));
        if (is_fma231(x)) {
            ++fmas;
            if (x.vvvv != alpha_reg) bad("tier1.aot_fma", at(x), "vfmadd231ps multiplier is not the alpha broadcast");
        }
    }
    if (nts == 0) bad("tier1.aot_nt", "machine code", "nt_stream regime emits no vmovntps (tier.residency(Y, nt_bypass) unrealised)");
    if (!R.diagnostics.empty()) return;
    R.proofs.push_back(std::format("inventory: {} vfmadd231ps (the only FP arithmetic: one rounding each), multiplier = ymm{} = broadcast(KernelCtx.alpha) "
                                   "never redefined; {} vector stores of which {} vmovntps",
                                   fmas, alpha_reg, vstores, nts));
    ++R.obligations;

    // (b') DRAM loop store discipline: the loop that realises nt_when(regime == 2) streams the whole tile with
    // vmovntps. A temporal vmovaps / vmaskmovps store in that loop would pull Y lines back into the cache
    // hierarchy despite tier.residency(Y, nt_bypass), so every vector store in the loop body must be vmovntps
    // (exactly one per tile vector: 4 per iteration).
    {
        size_t nt_loops = 0;
        for (const XInst& j : X) {
            if (j.flow != Flow::Jcc || j.target < 0 || size_t(j.target) > j.offset) continue;  // back-edges only
            size_t loop_nt = 0, temporal = 0;
            for (const XInst& x : X) {
                if (x.offset < size_t(j.target) || x.offset >= j.offset) continue;
                loop_nt += is_nt_store(x);
                temporal += is_ymm_store(x) || is_mask_store(x);
            }
            if (loop_nt == 0) continue;
            ++nt_loops;
            if (temporal != 0 || loop_nt != 4) {
                bad("tier1.aot_nt", at(j),
                    std::format("nt_stream loop [0x{:04x}, 0x{:04x}] has {} vmovntps and {} temporal vector store(s): all 4 tile stores must be "
                                "non-temporal",
                                j.target, j.offset, loop_nt, temporal));
            }
        }
        if (nt_loops != 1) bad("tier1.aot_nt", "machine code", std::format("{} loops contain vmovntps (exactly one nt_stream loop)", nt_loops));
        if (!R.diagnostics.empty()) return;
        R.proofs.push_back("nt_stream: the single DRAM loop stores all 4 tile vectors with vmovntps (no temporal store re-allocates Y lines)");
        ++R.obligations;
    }

    // (c) per-block dataflow isomorphism: every Y store is fma(alpha, X[d], Y[d]) at the same element offset d.
    std::set<int64_t> targets;
    for (const XInst& x : X) {
        if (x.flow == Flow::Jcc || x.flow == Flow::Jmp) targets.insert(x.target);
    }
    struct Tag {
        enum K : uint8_t { None, YLoad, XLoad, Fma } k = None;
        int64_t d = 0;
        int mask = -1;  // masked tail: the mask register of the loads (-1: full vector)
    };
    std::array<Tag, 16> tag{};
    // A (re)definition of vector register r kills r's own tag and every tag whose mask is r.
    auto kill = [&](int r) {
        tag[size_t(r)] = Tag{};
        for (Tag& t : tag) {
            if (t.mask == r) t = Tag{};
        }
    };
    size_t matched = 0;
    for (const XInst& x : X) {
        if (targets.count(int64_t(x.offset))) tag.fill(Tag{});
        if (x.flow != Flow::Seq) {
            tag.fill(Tag{});
            continue;
        }
        if (!x.vex) {
            if (gpr_defs(x) & ((1u << RDX) | (1u << R8))) tag.fill(Tag{});  // a cursor moved: element offsets restart
            continue;
        }
        if (is_ymm_load(x) || is_mask_load(x)) {
            kill(x.reg);
            const int mask = is_mask_load(x) ? x.vvvv : -1;
            if (plain(x, R8)) tag[size_t(x.reg)] = Tag{Tag::YLoad, x.m.disp, mask};
            else if (plain(x, RDX)) tag[size_t(x.reg)] = Tag{Tag::XLoad, x.m.disp, mask};
            else bad("tier1.aot_dataflow", at(x), "vector load is neither [rdx + d] (X) nor [r8 + d] (Y)");
            continue;
        }
        if (is_fma231(x)) {
            const Tag acc = tag[size_t(x.reg)];
            Tag src{};
            if (x.mem && plain(x, RDX)) src = Tag{Tag::XLoad, x.m.disp, -1};
            else if (!x.mem) src = tag[size_t(x.rm)];
            kill(x.reg);
            if (acc.k != Tag::YLoad || src.k != Tag::XLoad || acc.d != src.d || acc.mask != src.mask) {
                bad("tier1.aot_dataflow", at(x), "vfmadd231ps is not fma(alpha, X[d], Y[d]) with X and Y at the same element offset");
                tag[size_t(x.reg)] = Tag{};
            } else {
                tag[size_t(x.reg)] = Tag{Tag::Fma, acc.d, acc.mask};
            }
            continue;
        }
        if (is_ymm_store(x) || is_nt_store(x) || is_mask_store(x)) {
            const Tag v = tag[size_t(x.reg)];
            const int mask = is_mask_store(x) ? x.vvvv : -1;
            if (!plain(x, R8) || v.k != Tag::Fma || v.d != x.m.disp || v.mask != mask) {
                bad("tier1.aot_dataflow", at(x), "vector store is not store(Y, d, fma(alpha, X[d], Y[d])) under the loads' mask");
            } else {
                ++matched;
            }
            continue;
        }
        if (is_vzeroupper(x)) {
            tag.fill(Tag{});
            continue;
        }
        kill(x.reg);
    }
    if (!R.diagnostics.empty()) return;
    R.proofs.push_back(std::format("isomorphism: {} of {} vector stores are store(Y, d, fma(alpha, X[d], Y[d])) with matching element offset "
                                   "and mask (== the ensures clause, one rounding, no reassociation)",
                                   matched, vstores));
    ++R.obligations;

    // (d) fenced exit: every ret is `sfence; vzeroupper; ret`, no branch lands on the vzeroupper or the ret.
    size_t rets = 0;
    for (size_t k = 0; k < X.size(); ++k) {
        if (X[k].flow != Flow::Ret) continue;
        ++rets;
        if (k < 2 || !is_vzeroupper(X[k - 1]) || !is_sfence(X[k - 2])) bad("tier1.aot_fence", at(X[k]), "ret is not preceded by sfence; vzeroupper");
        if (k >= 1 && (targets.count(int64_t(X[k].offset)) || targets.count(int64_t(X[k - 1].offset)))) {
            bad("tier1.aot_fence", at(X[k]), "a branch lands after the sfence (bypassing the store fence)");
        }
    }
    if (rets == 0) bad("tier1.aot_fence", "machine code", "no ret");
    if (!R.diagnostics.empty()) return;
    R.proofs.push_back(std::format("fence: {} ret(s), each the tail of `sfence; vzeroupper; ret`, no branch target past the sfence "
                                   "(vmovntps weak ordering closed before the caller resumes)",
                                   rets));
    ++R.obligations;
}

// ---- Tier 2 ----------------------------------------------------------------------------------
inline void tier2(const UnitModel& M, std::span<const XInst> X, TierReport& R) {
    auto bad = [&](std::string code, std::string where, std::string msg) { fail(R, std::move(code), std::move(where), std::move(msg)); };
    const RegimeTable T = regime_table(M);
    if (!T.err.empty()) {
        bad("tier2.aot_regime", "@wave", T.err);
        return;
    }
    const int alpha_idx = M.param_index("alpha");
    const int64_t alpha_off = abi::kCtxArgOffset + 8 * int64_t(alpha_idx);
    // (a) KernelCtx & rodata reads; r9 / r10 never redefined after their binding.
    size_t ctx_reads = 0, rod_reads = 0;
    bool r10_bound = false;
    for (const XInst& x : X) {
        const uint16_t defs = gpr_defs(x);
        if (defs & (1u << R9)) bad("tier2.aot_ctx", at(x), "r9 (&KernelCtx) is overwritten");
        if (x.mem && x.m.base == R9) {
            const bool rod = legacy(x) && x.op == 0x8B && x.W && plain(x, R9) && x.m.disp == 0;
            const bool alpha = is_bcast_mem(x) && plain(x, R9) && x.m.disp == alpha_off;
            if (!(rod || alpha) || x.m.disp < 0 || x.m.disp + (rod ? 8 : 4) > int64_t(sizeof(abi::KernelCtx))) {
                bad("tier2.aot_ctx", at(x), std::format("[r9+{}] is not a KernelCtx rodata (qword @0) / alpha (dword @{}) read", x.m.disp, alpha_off));
            } else {
                ++ctx_reads;
                if (rod) {
                    if (r10_bound || x.reg != R10) bad("tier2.aot_ctx", at(x), "rodata must be bound exactly once, to r10");
                    r10_bound = true;
                }
            }
            continue;
        }
        if ((defs & (1u << R10)) && !(legacy(x) && x.op == 0x8B && plain(x, R9))) bad("tier2.aot_ctx", at(x), "r10 (rodata) is overwritten");
        if (x.mem && x.m.base == R10) {
            if (!(is_vex_op(x, 1, 1, 0x66) && plain(x, R10) && x.m.disp == abi::kIotaOffset)) {
                bad("tier2.aot_rodata", at(x), "rodata access other than vpcmpgtd [r10 + lane_iota] (32 B)");
            } else {
                ++rod_reads;
            }
        }
    }
    // (b) cursors: rdx (X) and r8 (Y) only move together, by equal multiples of 32 bytes.
    std::set<int64_t> steps, disps;
    for (size_t k = 0; k < X.size(); ++k) {
        const XInst& x = X[k];
        const uint16_t defs = gpr_defs(x);
        if (defs & (1u << RDX)) {
            const bool step = alu_kind(x) >= 0 && (alu_kind(x) == 0 || alu_kind(x) == 5) && x.has_imm && !x.mem && x.rm == RDX && x.W;
            const int64_t delta = step ? (alu_kind(x) == 0 ? x.imm : -x.imm) : 0;
            const bool paired = k + 1 < X.size() && alu_kind(X[k + 1]) == alu_kind(x) && X[k + 1].has_imm && X[k + 1].imm == x.imm &&
                                !X[k + 1].mem && X[k + 1].rm == R8 && X[k + 1].W;
            if (!step || !paired || delta <= 0 || delta % 32 != 0) {
                bad("tier2.aot_cursor", at(x), "X cursor update is not `add/sub rdx, 32k` immediately followed by the same update of r8");
            } else {
                steps.insert(delta);
            }
        }
        if ((defs & (1u << R8)) && !(k > 0 && (gpr_defs(X[k - 1]) & (1u << RDX)))) {
            bad("tier2.aot_cursor", at(x), "Y cursor r8 moves without the X cursor");
        }
        if (is_ymm_load(x) || is_ymm_store(x) || is_nt_store(x)) {
            if (!(plain(x, RDX) || plain(x, R8))) bad("tier2.aot_align", at(x), "aligned access is not [rdx|r8 + disp]");
            else disps.insert(x.m.disp);
        }
    }
    // (b') GPR width: N is a u64, so every legacy GPR operation (the N == 0 gate `test rcx, rcx`, the trip-count copies
    // `mov rax, rcx`, lea / shifts / sub / cmp) must be 64-bit (REX.W). A 32-bit form truncates N (e.g. N = 2^32 would
    // skip all work). The only exceptions are `and r32, imm` with imm >= 0 (the result <= imm, so zero-extension is
    // exact) and a 32-bit inc / dec of a register whose last definition is such an `and`.
    {
        std::array<bool, 16> bounded{};
        for (const XInst& x : X) {
            if (!legacy(x) || x.flow != Flow::Seq || is_nop(x)) continue;
            const uint16_t defs = gpr_defs(x);
            if (!x.W && (x.op == 0x81 || x.op == 0x83) && x.digit == 4 && !x.mem && x.has_imm && x.imm >= 0 && x.rm >= 0) {
                bounded[size_t(x.rm)] = true;
                continue;
            }
            if (!x.W && x.op == 0xFF && !x.mem && x.digit <= 1 && x.rm >= 0 && bounded[size_t(x.rm)]) continue;
            if (!x.W) {
                bad("tier2.aot_width", at(x),
                    std::format("{}: 32-bit GPR operation on the u64 trip-count path (REX.W required; it truncates N >= 2^32)", x.mnemonic));
            }
            for (unsigned r = 0; r < 16; ++r) {
                if ((defs >> r) & 1u) bounded[r] = false;
            }
        }
    }
    if (!R.diagnostics.empty()) return;
    R.proofs.push_back(std::format("KernelCtx: {} read(s) (rodata qword @0 -> r10, alpha dword @{} = arg[{}]) inside the 64-byte immutable context; "
                                   "{} rodata read(s) of lane_iota[0..8); r9 / r10 never redefined",
                                   ctx_reads, alpha_off, alpha_idx, rod_reads));
    R.proofs.push_back(std::format("cursors: rdx / r8 move only in lock-step by {{{}}} bytes", [&] {
                                       std::string s;
                                       for (int64_t v : steps) s += std::format("{}{}", s.empty() ? "" : ", ", v);
                                       return s;
                                   }()));
    R.obligations += 2;

    uint64_t sat_calls = 0;
    auto record = [&](const bv::ProofResult& pr, const std::string& what) {
        ++sat_calls;
        if (pr.proven) {
            R.proofs.push_back(std::format("{}  [{}; {} CNF vars, {} conflicts, {:.0f} us]", what, pr.structural ? "UNSAT by AIG strash" : "UNSAT",
                                           pr.cnf_vars, pr.sat.conflicts, pr.elapsed_us));
            ++R.obligations;
            return;
        }
        std::string cex;
        for (const auto& [k, v] : pr.counterexample) cex += std::format(" {}={}", k, v);
        fail(R, "tier2.aot_bv", what, std::format("{}:{}", pr.verdict(), cex.empty() ? " (no model)" : cex));
    };
    auto c64 = [](uint64_t v) { return bv::BvSolver::constant(v, 64); };

    // (c) 32-byte alignment of every vmovaps / vmovntps: base 32B aligned, any number of cursor steps.
    for (int64_t d : disps) {
        bv::BvSolver s;
        const auto p = s.var("p", 64), a = s.var("k", 64);
        auto e = s.add(p, c64(uint64_t(d)));
        for (int64_t st : steps) e = s.add(e, s.mul_const(a, uint64_t(st)));
        s.assume(s.eq(s.and_(p, c64(31)), c64(0)));
        record(s.prove(s.eq(s.and_(e, c64(31)), c64(0))),
               std::format("align: (p + {} + k*steps) mod 32 == 0 for every 32B-aligned base p and every cursor position k", d));
    }

    // (d) dispatch thresholds bound to the IR regime table: cmp rcx, T1; jbe | cmp rcx, T2; jbe.
    std::vector<uint64_t> cmps;
    for (size_t k = 0; k + 1 < X.size(); ++k) {
        const XInst& x = X[k];
        if (alu_kind(x) == 7 && x.has_imm && !x.mem && x.rm == RCX && x.W && X[k + 1].flow == Flow::Jcc && X[k + 1].cc == 6) cmps.push_back(uint64_t(x.imm));
    }
    if (cmps != std::vector<uint64_t>{T.t1, T.t2}) {
        bad("tier2.aot_regime", "machine code", std::format("dispatch thresholds do not match the @wave regime table ({}, {})", T.t1, T.t2));
        return;
    }
    R.proofs.push_back(std::format("dispatch: cmp rcx, {} ; jbe .l1 | cmp rcx, {} ; jbe .l2 == regime.aot(N) table", T.t1, T.t2));
    ++R.obligations;

    // Prefetch window parameters from the code: lea rax, [rcx - P]; prefetcht0 [rdx|r8 + D].
    int64_t slack = -1, pdisp = -1;
    for (const XInst& x : X) {
        if (legacy(x) && x.op == 0x8D && x.reg == RAX && plain(x, RCX) && x.m.disp < 0) slack = -x.m.disp;
        if (is_prefetch(x)) {
            if (x.digit != 1) {
                bad("tier2.aot_prefetch", at(x),
                    std::format("{}: hint.prefetch_t0 requires prefetcht0 (0F 18 /1), not hint /{}", x.mnemonic, x.digit));
            }
            if (!(plain(x, RDX) || plain(x, R8)) || (pdisp >= 0 && pdisp != x.m.disp)) {
                bad("tier2.aot_prefetch", at(x), "prefetches must all be [rdx|r8 + D] with one D");
            }
            pdisp = x.m.disp;
        }
    }
    if (slack <= 0 || pdisp < 0 || pdisp % 4 != 0) {
        bad("tier2.aot_prefetch", "machine code", "prefetch regime window (lea rax, [rcx - P]) / distance not found");
        return;
    }

    // (e) regime partitions & block bounds (64-bit, all N in the regime, N <= u64_max / 4).
    const uint64_t nmax = ~uint64_t(0) / 4;
    auto part = [&](bv::BvSolver& s, const bv::BV& rem) {  // 32*(rem>>5) + 8*((rem>>3)&3) + (rem&7)
        return s.add(s.add(s.shl(s.lshr(rem, 5), 5), s.shl(s.and_(s.lshr(rem, 3), c64(3)), 3)), s.and_(rem, c64(7)));
    };
    {
        bv::BvSolver s;
        const auto N = s.var("N", 64);
        s.assume(s.ult(c64(0), N));
        s.assume(s.ule(N, c64(T.t1)));
        record(s.prove(s.eq(part(s, N), N)), std::format("l1 regime (0 < N <= {}): 32*(N>>5) + 8*((N>>3)&3) + (N&7) == N", T.t1));
    }
    {
        bv::BvSolver s;
        const auto N = s.var("N", 64);
        s.assume(s.ult(c64(T.t1), N));
        s.assume(s.ule(N, c64(T.t2)));
        const auto Tp = s.lshr(s.sub(N, c64(uint64_t(slack))), 5);
        const auto rem = s.sub(N, s.shl(Tp, 5));
        const int64_t reach = pdisp / 4 + 16;  // floats covered by the prefetched 64 B starting at X + 4i + D
        record(s.prove(s.all({s.ule(c64(1), Tp), s.ule(s.add(s.shl(Tp, 5), c64(uint64_t(reach - 32))), N), s.eq(s.add(s.shl(Tp, 5), part(s, rem)), N)})),
               std::format("l2 regime ({} < N <= {}): Tp = (N - {}) >> 5 >= 1, prefetch reach 32*(Tp-1) + {} <= N (every prefetched 64 B inside "
                           "X/Y[0..N)), 32*Tp + partition(N - 32*Tp) == N",
                           T.t1, T.t2, slack, reach));
    }
    {
        bv::BvSolver s;
        const auto N = s.var("N", 64);
        s.assume(s.ult(c64(T.t2), N));
        s.assume(s.ule(N, c64(nmax)));
        record(s.prove(s.all({s.ule(c64(1), s.lshr(N, 5)), s.eq(part(s, N), N)})),
               std::format("nt regime ({} < N <= u64_max/4): N >> 5 >= 1 (dec;jnz entry) and 32*(N>>5) + 8*((N>>3)&3) + (N&7) == N", T.t2));
    }
    {
        bv::BvSolver s;
        const auto N = s.var("N", 64), t = s.var("t", 64), c = s.var("c", 64);
        s.assume(s.ule(N, c64(nmax)));
        s.assume(s.ult(t, s.lshr(N, 5)));
        s.assume(s.ult(c, s.and_(s.lshr(N, 3), c64(3))));
        const auto blk = s.ule(s.add(s.shl(t, 5), c64(32)), N);
        const auto c8 = s.ule(s.add(s.add(s.shl(s.lshr(N, 5), 5), s.shl(c, 3)), c64(8)), N);
        record(s.prove(s.all({blk, c8})), "block bounds: 32t + 32 <= N for t < N>>5 and 32*(N>>5) + 8c + 8 <= N for c < (N>>3)&3 (no wrap)");
    }
    R.summary += std::format("{}axpy_aot: {} BV proofs", R.summary.empty() ? "" : "; ", sat_calls);
}

// ---- Tier 3: concrete emulation ----------------------------------------------------------------
class Emu {
public:
    struct Region {
        std::string name;
        uint64_t base = 0;
        std::vector<uint8_t> data;
        bool writable = false;
        std::vector<uint8_t> wcount;
    };
    std::vector<Region> regions;
    uint64_t gpr[16]{};
    uint32_t ymm[16][8]{};
    bool zf = false, cf = false;
    std::string err;
    uint64_t steps = 0, nt_stores = 0, prefetches = 0, sfences = 0;
    bool nt_pending = false;

    size_t add(std::string name, uint64_t base, size_t bytes, bool writable) {
        regions.push_back(Region{std::move(name), base, std::vector<uint8_t>(bytes), writable, std::vector<uint8_t>(writable ? bytes : 0)});
        return regions.size() - 1;
    }

    bool run(std::span<const XInst> X, uint64_t ret_sentinel, uint64_t max_steps) {
        std::vector<int32_t> idx(X.empty() ? 0 : X.back().offset + X.back().length + 1, -1);
        for (size_t i = 0; i < X.size(); ++i) idx[X[i].offset] = int32_t(i);
        size_t pc = 0;
        while (true) {
            if (pc >= X.size()) return fail("fell off the end of the unit");
            if (++steps > max_steps) return fail("step budget exhausted (non-termination?)");
            const XInst& x = X[pc];
            size_t next = pc + 1;
            if (x.flow == Flow::Ret) {
                if (nt_pending) return fail(at(x) + ": ret with a non-temporal store not yet fenced by sfence");
                uint64_t ra = 0;
                if (!load(gpr[RSP], 8, &ra, 1)) return false;
                gpr[RSP] += 8;
                if (ra != ret_sentinel) return fail("ret does not return to the caller's return address");
                return true;
            }
            if (x.flow == Flow::Jcc || x.flow == Flow::Jmp) {
                bool take = x.flow == Flow::Jmp;
                if (x.flow == Flow::Jcc) {
                    switch (x.cc) {
                        case 2: take = cf; break;
                        case 3: take = !cf; break;
                        case 4: take = zf; break;
                        case 5: take = !zf; break;
                        case 6: take = cf || zf; break;
                        case 7: take = !cf && !zf; break;
                        default: return fail(std::format("{}: condition code {} outside the emulated subset", at(x), x.cc));
                    }
                }
                if (take) {
                    if (x.target < 0 || size_t(x.target) >= idx.size() || idx[size_t(x.target)] < 0) return fail(at(x) + ": bad branch target");
                    next = size_t(idx[size_t(x.target)]);
                }
                pc = next;
                continue;
            }
            if (!exec(x)) return false;
            pc = next;
        }
    }

private:
    bool fail(std::string m) {
        if (err.empty()) err = std::move(m);
        return false;
    }
    Region* find(uint64_t a, size_t n) {
        for (Region& r : regions) {
            if (a >= r.base && a + n >= a && a + n <= r.base + r.data.size()) return &r;
        }
        return nullptr;
    }
    bool load(uint64_t a, size_t n, void* out, size_t align) {
        Region* r = find(a, n);
        if (!r) return fail(std::format("read of {} B at 0x{:x} outside every declared region", n, a));
        if (align > 1 && a % align) return fail(std::format("aligned read at 0x{:x} is not {}-byte aligned (#GP)", a, align));
        std::memcpy(out, r->data.data() + (a - r->base), n);
        return true;
    }
    bool store(uint64_t a, size_t n, const void* in, size_t align, const uint8_t* byte_mask = nullptr) {
        Region* r = find(a, n);
        if (!r || !r->writable) return fail(std::format("write of {} B at 0x{:x} outside every writable region", n, a));
        if (align > 1 && a % align) return fail(std::format("aligned write at 0x{:x} is not {}-byte aligned (#GP)", a, align));
        for (size_t i = 0; i < n; ++i) {
            if (byte_mask && !byte_mask[i]) continue;
            r->data[a - r->base + i] = static_cast<const uint8_t*>(in)[i];
            r->wcount[a - r->base + i] = uint8_t(std::min(255, r->wcount[a - r->base + i] + 1));
        }
        return true;
    }
    std::optional<uint64_t> ea(const XInst& x) const {
        if (!x.mem || x.m.base < 0 || x.m.vsib) return std::nullopt;
        uint64_t a = gpr[x.m.base] + uint64_t(x.m.disp);
        if (x.m.index >= 0) a += gpr[x.m.index] * uint64_t(x.m.scale);
        return a;
    }
    static float f(uint32_t b) { return std::bit_cast<float>(b); }
    static uint32_t u(float v) { return std::bit_cast<uint32_t>(v); }

    bool exec(const XInst& x) {
        const auto where = [&] { return at(x) + " " + x.mnemonic; };
        if (x.vex) {
            uint32_t s[8]{};
            if (is_vzeroupper(x)) {
                for (auto& r : ymm) std::fill(r + 4, r + 8, 0u);
                return true;
            }
            auto a = ea(x);
            if (x.mem && !a) return fail(where() + ": unsupported memory operand");
            if (is_ymm_load(x)) return load(*a, 32, ymm[x.reg], 32);
            if (is_ymm_store(x)) return store(*a, 32, ymm[x.reg], 32);
            if (is_nt_store(x)) {
                ++nt_stores;
                nt_pending = true;
                return store(*a, 32, ymm[x.reg], 32);
            }
            if (is_bcast_mem(x)) {
                if (!load(*a, 4, s, 1)) return false;
                std::fill(ymm[x.reg], ymm[x.reg] + 8, s[0]);
                return true;
            }
            if (is_fma231(x)) {
                if (x.mem) {
                    if (!load(*a, 32, s, 1)) return false;
                } else {
                    std::memcpy(s, ymm[x.rm], 32);
                }
                for (int l = 0; l < 8; ++l) ymm[x.reg][l] = u(std::fma(f(ymm[x.vvvv][l]), f(s[l]), f(ymm[x.reg][l])));
                return true;
            }
            if (is_vex_op(x, 1, 1, 0x6E) && !x.mem && !x.W) {  // vmovd xmm, r32 (zeroes bits 32..255)
                std::fill(ymm[x.reg], ymm[x.reg] + 8, 0u);
                ymm[x.reg][0] = uint32_t(gpr[x.rm]);
                return true;
            }
            if (is_vex_op(x, 2, 1, 0x58) && !x.mem && x.L) {  // vpbroadcastd ymm, xmm
                const uint32_t v = ymm[x.rm][0];
                std::fill(ymm[x.reg], ymm[x.reg] + 8, v);
                return true;
            }
            if (is_vex_op(x, 1, 1, 0x66) && x.L) {  // vpcmpgtd
                if (x.mem) {
                    if (!load(*a, 32, s, 1)) return false;
                } else {
                    std::memcpy(s, ymm[x.rm], 32);
                }
                for (int l = 0; l < 8; ++l) ymm[x.reg][l] = int32_t(ymm[x.vvvv][l]) > int32_t(s[l]) ? 0xFFFFFFFFu : 0u;
                return true;
            }
            if (is_mask_load(x) || is_mask_store(x)) {  // fault suppression: only active lanes are accessed
                const uint32_t* m = ymm[x.vvvv];
                uint32_t out[8]{};
                for (int l = 0; l < 8; ++l) {
                    if (!(m[l] >> 31)) continue;
                    if (is_mask_load(x)) {
                        if (!load(*a + 4u * unsigned(l), 4, &out[l], 1)) return false;
                    } else if (!store(*a + 4u * unsigned(l), 4, &ymm[x.reg][l], 1)) {
                        return false;
                    }
                }
                if (is_mask_load(x)) std::memcpy(ymm[x.reg], out, 32);
                return true;
            }
            return fail(where() + ": outside the emulated AVX subset");
        }
        if (x.two_byte) {
            if (x.op2 == 0x1F) return true;
            if (is_sfence(x)) {
                ++sfences;
                nt_pending = false;
                return true;
            }
            if (x.op2 == 0x18 && x.mem) {  // prefetch hint: must only name lines that hold region bytes
                ++prefetches;
                auto a = ea(x);
                if (!a) return fail(where() + ": unsupported prefetch operand");
                const uint64_t line = *a & ~uint64_t(63);
                for (const Region& r : regions) {
                    if (!(r.name == "X" || r.name == "Y")) continue;
                    if (*a >= r.base && *a < r.base + r.data.size() + 64) {
                        if (line < (r.base & ~uint64_t(63)) || line + 64 > ((r.base + r.data.size() + 63) & ~uint64_t(63)) ||
                            *a >= r.base + r.data.size()) {
                            return fail(std::format("{}: prefetch of line 0x{:x} outside {}[0..N)", where(), line, r.name));
                        }
                        return true;
                    }
                }
                return fail(std::format("{}: prefetch at 0x{:x} outside X / Y", where(), *a));
            }
            return fail(where() + ": outside the emulated subset");
        }
        const uint64_t wm = x.W ? ~uint64_t(0) : 0xFFFFFFFFull;
        if (x.op == 0x90) return true;
        if ((x.o66 || x.f3) && x.op != 0x90) return fail(where() + ": prefixed legacy op outside the subset");
        switch (x.op) {
            case 0x8B: {
                if (!x.mem) {
                    gpr[x.reg] = gpr[x.rm] & wm;
                    return true;
                }
                auto a = ea(x);
                uint64_t v = 0;
                if (!a) return fail(where() + ": unsupported memory operand");
                if (!load(*a, x.W ? 8 : 4, &v, 1)) return false;
                gpr[x.reg] = v;
                return true;
            }
            case 0x89:
                if (x.mem) return fail(where() + ": GPR stores are outside the axpy grammar");
                gpr[x.rm] = gpr[x.reg] & wm;
                return true;
            case 0x29: {  // sub r/m, r
                if (x.mem) return fail(where() + ": memory ALU form");
                const uint64_t a = gpr[x.rm] & wm, b = gpr[x.reg] & wm;
                cf = a < b;
                gpr[x.rm] = (a - b) & wm;
                zf = gpr[x.rm] == 0;
                return true;
            }
            case 0x85:
                if (x.mem) return fail(where() + ": memory test");
                zf = ((gpr[x.rm] & gpr[x.reg]) & wm) == 0;
                cf = false;
                return true;
            case 0x8D: {
                auto a = ea(x);
                if (!a) return fail(where() + ": unsupported lea");
                gpr[x.reg] = *a & wm;
                return true;
            }
            case 0x81:
            case 0x83: {
                if (x.mem) return fail(where() + ": memory ALU form");
                const uint64_t v = gpr[x.rm] & wm, imm = uint64_t(x.imm) & wm;
                uint64_t r = 0;
                if (x.digit == 0) {
                    r = (v + imm) & wm;
                    cf = r < v;
                } else if (x.digit == 5 || x.digit == 7) {
                    r = (v - imm) & wm;
                    cf = v < imm;
                } else if (x.digit == 4) {
                    r = v & imm;
                    cf = false;
                } else {
                    return fail(where() + ": ALU op outside the subset");
                }
                zf = r == 0;
                if (x.digit != 7) gpr[x.rm] = r;
                return true;
            }
            case 0xC1: {
                if (x.mem || !x.W || (x.digit != 4 && x.digit != 5)) return fail(where() + ": shift outside the subset");
                const unsigned c = unsigned(x.imm) & 63u;
                gpr[x.rm] = x.digit == 5 ? gpr[x.rm] >> c : gpr[x.rm] << c;
                if (c) zf = gpr[x.rm] == 0;
                return true;
            }
            case 0xFF:
                if (x.mem || x.digit > 1) return fail(where() + ": grp5 outside the subset");
                gpr[x.rm] = (x.digit == 0 ? gpr[x.rm] + 1 : gpr[x.rm] - 1) & wm;
                zf = gpr[x.rm] == 0;
                return true;
            default: break;
        }
        return fail(where() + ": outside the emulated subset");
    }
};

inline void tier3(const UnitModel& M, std::span<const XInst> X, TierReport& R) {
    const RegimeTable T = regime_table(M);
    if (!T.err.empty()) {
        fail(R, "tier3.aot_regime", "@wave", T.err);
        return;
    }
    // Structural epilog (independent of Tier 1): sfence -> vzeroupper -> ret on every ret.
    for (size_t k = 0; k < X.size(); ++k) {
        if (X[k].flow == Flow::Ret && (k < 2 || !is_vzeroupper(X[k - 1]) || !is_sfence(X[k - 2]))) {
            fail(R, "tier3.aot_fence", at(X[k]), "ret not preceded by sfence; vzeroupper");
        }
    }
    if (!R.diagnostics.empty()) return;
    const std::vector<uint64_t> ns{0, 1, 7, 8, 9, 31, 32, 33, 39, 40, 63, 64, 65, 100, 1000, T.t1 - 1, T.t1, T.t1 + 1, T.t1 + 39,
                                   T.t1 + 177, 10007, 65536 + 13, T.t2 - 1, T.t2, T.t2 + 1, T.t2 + 32 + 8 + 3};
    const float alphas[] = {1.5f, -0.75f, 0x1p-130f, 3.0e38f, 0.0f, -2.0f};
    std::mt19937 rng(20261213u);
    std::uniform_real_distribution<float> uni(-4.0f, 4.0f);
    const uint32_t specials[] = {0x7FC00000u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x00000001u, 0x007FFFFFu, 0x7F7FFFFFu, 0x00800000u};
    size_t runs = 0, l1 = 0, l2 = 0, nt = 0;
    uint64_t total_steps = 0, total_nt = 0, total_pf = 0;
    for (size_t ri = 0; ri < ns.size(); ++ri) {
        const uint64_t n = ns[ri];
        const float alpha = alphas[ri % std::size(alphas)];
        const bool odd_base = (ri & 1) != 0;  // 32B-aligned but not 64B-aligned bases on odd runs
        constexpr uint64_t kX = 0x100000000ull, kY = 0x300000000ull, kCtx = 0x10000ull, kRod = 0x20000ull, kStack = 0x30000ull;
        const uint64_t xb = kX + (odd_base ? 32 : 0), yb = kY + (odd_base ? 32 : 0);
        Emu e;
        e.regions.reserve(6);
        const size_t rx = e.add("X", xb, size_t(n) * 4, false);
        const size_t ry = e.add("Y", yb, size_t(n) * 4, true);
        const size_t rc = e.add("ctx", kCtx, sizeof(abi::KernelCtx), false);
        const size_t rr = e.add("rodata", kRod, sizeof(abi::JotRodata), false);
        const size_t rs = e.add("stack", kStack, 8, false);
        std::vector<float> xin(static_cast<size_t>(n)), yin(static_cast<size_t>(n));
        for (size_t i = 0; i < size_t(n); ++i) {
            xin[i] = (i % 97 == 13) ? std::bit_cast<float>(specials[(i / 97) % 8]) : uni(rng);
            yin[i] = (i % 89 == 7) ? std::bit_cast<float>(specials[(i / 89 + 3) % 8]) : uni(rng);
        }
        if (n) {
            std::memcpy(e.regions[rx].data.data(), xin.data(), size_t(n) * 4);
            std::memcpy(e.regions[ry].data.data(), yin.data(), size_t(n) * 4);
        }
        abi::KernelCtx ctx{};
        ctx.arg[0] = n;
        ctx.arg[1] = xb;
        ctx.arg[2] = yb;
        ctx.arg[3] = uint64_t(std::bit_cast<uint32_t>(alpha));
        std::memcpy(e.regions[rc].data.data(), &ctx, sizeof(ctx));
        const uint64_t rod_ptr = kRod;
        std::memcpy(e.regions[rc].data.data(), &rod_ptr, 8);
        std::memcpy(e.regions[rr].data.data(), &abi::kRodata, sizeof(abi::JotRodata));
        constexpr uint64_t kSentinel = 0x5EED5EED5EED5EEDull;
        std::memcpy(e.regions[rs].data.data(), &kSentinel, 8);
        e.gpr[RCX] = n;
        e.gpr[RDX] = xb;
        e.gpr[R8] = yb;
        e.gpr[R9] = kCtx;
        e.gpr[RSP] = kStack;
        const std::string where = std::format("N = {}", n);
        if (!e.run(X, kSentinel, 64'000'000)) {
            fail(R, "tier3.aot_emu", where, e.err);
            return;
        }
        ++runs;
        total_steps += e.steps;
        total_nt += e.nt_stores;
        total_pf += e.prefetches;
        // Oracle: Y'[i] == fmaf(alpha, X[i], Y[i]) bit-exactly, each Y element written exactly once, X untouched.
        const auto& Yd = e.regions[ry].data;
        for (size_t i = 0; i < size_t(n); ++i) {
            uint32_t got = 0;
            std::memcpy(&got, Yd.data() + 4 * i, 4);
            const uint32_t want = std::bit_cast<uint32_t>(std::fma(alpha, xin[i], yin[i]));
            if (got != want) {
                fail(R, "tier3.aot_oracle", where, std::format("Y'[{}] = 0x{:08x} != fma(alpha, X, Y) = 0x{:08x}", i, got, want));
                return;
            }
            for (size_t b = 0; b < 4; ++b) {
                if (e.regions[ry].wcount[4 * i + b] != 1) {
                    fail(R, "tier3.aot_coverage", where, std::format("Y[{}] written {} times (must be exactly once)", i, int(e.regions[ry].wcount[4 * i + b])));
                    return;
                }
            }
        }
        if (n && std::memcmp(e.regions[rx].data.data(), xin.data(), size_t(n) * 4) != 0) {
            fail(R, "tier3.aot_readonly", where, "X was modified");
            return;
        }
        // Regime path actually taken.
        const bool want_nt = n > T.t2, want_pf = n > T.t1 && n <= T.t2;
        if ((e.nt_stores > 0) != want_nt || (e.prefetches > 0) != want_pf) {
            fail(R, "tier3.aot_regime", where,
                 std::format("regime path mismatch: {} vmovntps / {} prefetches executed (expected nt={}, prefetch={})", e.nt_stores, e.prefetches,
                             want_nt, want_pf));
            return;
        }
        if (e.sfences != 1) {
            fail(R, "tier3.aot_fence", where, std::format("{} sfence executions on the path (exactly one, at the exit)", e.sfences));
            return;
        }
        l1 += n <= T.t1;
        l2 += want_pf;
        nt += want_nt;
    }
    R.proofs.push_back(std::format("emulated oracle: {} runs N in {{0 .. {}}} ({} l1 / {} l2-prefetch / {} nt-stream, both thresholds +/-1, 32B- and "
                                   "64B-aligned bases), {} instructions: Y'[i] == fmaf(alpha, X[i], Y[i]) bit-exactly incl. NaN/Inf/-0/subnormal, "
                                   "every Y element written exactly once, X untouched, no #GP, every access / prefetched line inside its region",
                                   runs, ns.back(), l1, l2, nt, total_steps));
    R.proofs.push_back(std::format("weak ordering: {} vmovntps executed across the nt runs, every path executes exactly one sfence after its last "
                                   "non-temporal store and before ret; {} bounded prefetch hints", total_nt, total_pf));
    R.obligations += 2;
}

}  // namespace axpy_aot

}  // namespace hv

// =====================================================================================
// Phase 2.2 (schema JOT-HYBRID/6): structured control flow (wave.if / wave.else, wave.switch, wave.while), #DE-free
// checked division, automatic abi.spill_frame(auto, ..) frames and multi-function @module units (@fn + call.direct).
// Dedicated obligations on top of the generic tiers, all re-derived from the IR, the code bytes and the TCB listing:
//   Tier 1  structural well-formedness of every construct (proof.terminates(max_steps) first in each wave.while,
//           wave.cond, yield arity / types, distinct in-range case literals, mandatory wave.default, checked-div
//           operand typing, call.direct arity / types / acyclic IR call graph), overflow-free binary-search midpoints
//           and the lower-bound contract isomorphism, sum_reassoc coefficient / region / store / reduction
//           isomorphism, machine dispatch binding (switch compare chains == case literals, one guarded div / idiv per
//           checked op with quotient vs remainder selection, E8 targets == call.direct callees in order), and a
//           differential machine-code binding: a concrete x86-64 emulator of the TCB listing (every span) against an
//           independent interpreter of the @wave / @fn semantics over a deterministic edge-case corpus (bit-exact
//           results and region_mut bytes, callee-saved GPR / xmm6..15 / rsp restoration, binary-search contract).
//   Tier 2  AIG + CDCL: wave.while invariants (lo <= hi <= N preserved, mid < N, no midpoint wrap, width halving,
//           step budget sufficiency), the machine div / idiv guard reachability (b != 0, !(a == INT_MIN && b == -1),
//           rdx == 0 < b for div), interprocedural @fn field-access bounds from the call-site facts, spill-slot
//           confinement [16X, F) disjoint from the saved-xmm area [0, 16X) and 16-byte alignment of every vmovaps
//           slot and call site, exact E8 landing on the callee span entry.
//   Tier 3  per-span CFG (reducible, every block reaches ret, vzeroupper before the canonical epilogue), structured
//           SESE reconvergence of every non-loop conditional branch (wave.if / wave.switch / guard diamonds), the
//           wave.while hardware step-budget counter (mov r, max_steps in the preheader, dec ; jnz the only update),
//           static call graph from the machine code (acyclic, depth <= max_depth, worst-case stack <= max_stack_bytes
//           <= 4096, per-@fn proof.stack_bound(B), == the certificate), frame restoration on every interpreted ret.
namespace hv {
namespace p22 {

inline std::string at(const XInst& x) { return std::format("pc=0x{:04x}", x.offset); }

inline int int_bits(std::string_view t) {
    if (t == "bool") return 1;
    if (t == "u8" || t == "i8") return 8;
    if (t == "u16" || t == "i16") return 16;
    if (t == "u32" || t == "i32") return 32;
    if (t == "u64" || t == "i64") return 64;
    return 0;
}
inline bool is_signed_t(std::string_view t) { return !t.empty() && t[0] == 'i'; }
inline uint64_t trunc_to(uint64_t v, int bits) { return bits >= 64 ? v : bits <= 0 ? v : (v & ((uint64_t(1) << bits) - 1)); }
inline int64_t sext_from(uint64_t v, int bits) {
    if (bits >= 64 || bits <= 0) return int64_t(v);
    const uint64_t m = uint64_t(1) << (bits - 1);
    v = trunc_to(v, bits);
    return int64_t((v ^ m) - m);
}
inline std::optional<uint64_t> parse_lit(std::string_view s) {
    s = trim(s);
    if (s.empty()) return std::nullopt;
    bool neg = false;
    if (s[0] == '-' || s[0] == '+') {
        neg = s[0] == '-';
        s.remove_prefix(1);
    }
    uint64_t v = 0;
    if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        for (char c : s.substr(2)) {
            const int d = std::isdigit(static_cast<unsigned char>(c)) ? c - '0' : (std::tolower(static_cast<unsigned char>(c)) >= 'a' && std::tolower(static_cast<unsigned char>(c)) <= 'f') ? std::tolower(static_cast<unsigned char>(c)) - 'a' + 10 : -1;
            if (d < 0 || v > (UINT64_MAX >> 4)) return std::nullopt;
            v = v * 16 + uint64_t(d);
        }
    } else {
        for (char c : s) {
            if (!std::isdigit(static_cast<unsigned char>(c))) return std::nullopt;
            const uint64_t d = uint64_t(c - '0');
            if (v > (UINT64_MAX - d) / 10) return std::nullopt;
            v = v * 10 + d;
        }
    }
    return neg ? uint64_t(0) - v : v;
}
inline std::optional<double> parse_f64(std::string_view s) {
    s = trim(s);
    if (s.empty()) return std::nullopt;
    const std::string t(s);
    char* end = nullptr;
    const double d = std::strtod(t.c_str(), &end);
    if (end != t.c_str() + t.size()) return std::nullopt;
    return d;
}
inline uint64_t dbits(double d) { return std::bit_cast<uint64_t>(d); }
inline double bitsd(uint64_t u) { return std::bit_cast<double>(u); }
// binary32 values travel through the reference interpreter as their raw IEEE 754 bit pattern (low 32 bits).
inline uint64_t fbits(float f) { return uint64_t(std::bit_cast<uint32_t>(f)); }
inline float bitsf(uint64_t u) { return std::bit_cast<float>(uint32_t(u)); }

// Phase 2.3: an index / bound expression "t0 op t1 op .. tn" (op in + - *, operands and operators separated by spaces,
// '*' binding tighter than '+' / '-'), as admitted by the compiler for computed indices (`%i + 1`) and proof.bounds
// sides. Evaluated as a sum of signed products over a per-tier operand domain. nullopt: a single token (no operator).
struct ArithExpr {
    std::vector<std::vector<std::string>> terms;  // products
    std::vector<bool> neg;                        // term sign
};
inline std::optional<ArithExpr> arith_expr(std::string_view s) {
    std::vector<std::string> toks;
    for (size_t i = 0; i < s.size();) {
        while (i < s.size() && s[i] == ' ') ++i;
        size_t j = i;
        while (j < s.size() && s[j] != ' ') ++j;
        if (j > i) toks.emplace_back(s.substr(i, j - i));
        i = j;
    }
    if (toks.size() < 3 || toks.size() % 2 == 0) return std::nullopt;
    ArithExpr e;
    e.terms.push_back({toks[0]});
    e.neg.push_back(false);
    for (size_t k = 1; k + 1 < toks.size(); k += 2) {
        const std::string& op = toks[k];
        if (op == "*") {
            e.terms.back().push_back(toks[k + 1]);
        } else if (op == "+" || op == "-") {
            e.terms.push_back({toks[k + 1]});
            e.neg.push_back(op == "-");
        } else {
            return std::nullopt;
        }
    }
    return e;
}

// 128 / 64 unsigned long division (software: never executes a trapping div in the verifier). false: quotient overflow.
inline bool udiv128(uint64_t hi, uint64_t lo, uint64_t d, uint64_t& q, uint64_t& r) {
    if (d == 0 || hi >= d) return false;
    uint64_t rem = hi, quo = 0;
    for (int i = 63; i >= 0; --i) {
        const bool top = (rem >> 63) != 0;
        rem = (rem << 1) | ((lo >> i) & 1u);
        quo <<= 1;
        if (top || rem >= d) {
            rem -= d;
            quo |= 1;
        }
    }
    q = quo;
    r = rem;
    return true;
}

// =====================================================================================
// Phase 2.4 (JOT-HYBRID/8): deterministic reference host behind __jot_cap_gate
// =====================================================================================
// One instance per side of a differential run: the IR interpreter and the emulator each get an identical copy (same
// seed: the same clock, stdin, sandbox files, argv, quotas and watchdog trip point). A machine-code binding error in an
// operation id (`mov ecx, <CapOpId>`), a buffer / length argument, the operation order, the number of
// cap.watchdog_poll() loads or the code that consumes a result therefore shows up as a different operation trace,
// stdout, result or region contents. The checks mirror the host dispatcher (jot_cap_io.hpp, never included here):
// permission (granted mask), ops / bytes quotas, (ptr, len) inside ONE region argument (writable for outputs), the
// textual sandbox path rules (empty / NUL / rooted / ':' / '..' / device names / the root itself).
struct CapBuf {  // a pointer argument resolved to a region argument: byte `off` of region `region` (-1: none)
    int region = -1;
    uint64_t off = 0;
    std::vector<uint8_t>* bytes = nullptr;
    bool writable = false;
};

class CapHost {
public:
    CapHost(uint64_t seed, uint32_t granted) : granted_(granted), s_(seed | 1) {
        clock_ = 1'000'000'000ull + (next() & 0xFFFFFF);
        clock_step_ = 1 + (next() & 0x3FFF);
        file_seed_ = next();
        stdin_.resize(size_t(next() % 48));
        for (char& c : stdin_) c = char(0x20 + next() % 95);
        const size_t na = size_t(next() % 4);
        for (size_t k = 0; k < na; ++k) {
            std::string a(size_t(next() % 20), '\0');
            for (char& c : a) c = char('a' + next() % 26);
            args_.push_back(std::move(a));
        }
    }
    // configuration (set before the run; copied with the host)
    uint64_t trip_after = UINT64_MAX;  // cap.watchdog_poll() reads true from this 0-based poll index on
    uint64_t max_ops = 1024, max_bytes = uint64_t(1) << 20;
    // At least `n` command line arguments, none of them empty: the host on which a unit's success oracle is stated.
    void nonempty_args(size_t n) {
        if (args_.size() < n) args_.resize(n);
        for (std::string& a : args_) {
            if (a.empty()) a = "a";
        }
    }
    // observations
    std::string out;                 // captured stdout
    std::vector<std::string> trace;  // every I/O operation: name(args)=result[:error]
    uint64_t io_ops = 0, io_bytes = 0, polls = 0, fails = 0;
    std::array<uint64_t, 8> ok_by_op{}, fail_by_op{};
    bool tripped() const { return trip_after != UINT64_MAX && polls > trip_after; }

    uint64_t poll() { return polls++ >= trip_after ? 1u : 0u; }

    // One gate call: `w` are the four KernelCtx::cap_args words, `buf(k)` resolves pointer argument k.
    template <class Resolve>
    uint64_t io(uint32_t op, const std::array<uint64_t, 4>& w, Resolve&& buf) {
        const std::string_view sig = cap_op_sig(op);
        std::string args;
        std::array<CapBuf, 4> b{};
        for (size_t k = 0; k < sig.size() && sig != "?"; ++k) {
            if (!args.empty()) args += ',';
            if (sig[k] == 'u') {
                args += std::to_string(w[k]);
                continue;
            }
            b[k] = buf(k);
            args += b[k].region >= 0 ? std::format("R{}+{}", b[k].region, b[k].off) : std::format("?{:x}", w[k]);
        }
        std::string err;
        const uint64_t r = dispatch(op, w, b, err);
        const size_t slot = op < 8 ? size_t(op) : 0;
        if (err.empty()) {
            ++ok_by_op[slot];
        } else {
            ++fails;
            ++fail_by_op[slot];
        }
        trace.push_back(std::format("{}({})={}{}{}", op >= kCapOpMin && op <= kCapOpMax ? cap_op_name(op) : "op?", args, r,
                                    err.empty() ? "" : ":", err));
        return r;
    }

private:
    uint32_t granted_ = 0;
    uint64_t s_ = 1;
    uint64_t clock_ = 0, clock_step_ = 1, file_seed_ = 0;
    std::string stdin_;
    size_t stdin_pos_ = 0;
    std::vector<std::string> args_;
    std::map<std::string, std::vector<uint8_t>> written_;

    uint64_t next() {
        s_ ^= s_ << 13;
        s_ ^= s_ >> 7;
        s_ ^= s_ << 17;
        return s_;
    }
    static bool in_bounds(const CapBuf& b, uint64_t len, bool write) {
        if (len == 0) return true;
        if (b.region < 0 || !b.bytes) return false;
        const uint64_t n = b.bytes->size();
        if (b.off > n || len > n - b.off) return false;
        return !write || b.writable;
    }
    bool bytes_ok(uint64_t len) const { return len <= max_bytes && io_bytes <= max_bytes - len; }
    static bool device_name(std::string_view comp) {
        std::string stem(comp.substr(0, comp.find('.')));
        for (char& ch : stem) {
            if (ch >= 'a' && ch <= 'z') ch = char(ch - 'a' + 'A');
        }
        while (!stem.empty() && stem.back() == ' ') stem.pop_back();
        if (stem == "CON" || stem == "PRN" || stem == "AUX" || stem == "NUL") return true;
        return stem.size() == 4 && (stem.starts_with("COM") || stem.starts_with("LPT")) && stem[3] >= '1' && stem[3] <= '9';
    }
    // The textual part of resolve_sandbox_path (a model sandbox has no symlinks): "" when admitted.
    static std::string path_denied(std::string_view p) {
        if (p.empty()) return "empty path";
        if (p.find('\0') != std::string_view::npos) return "embedded NUL byte";
        if (p.front() == '/' || p.front() == '\\') return "absolute / UNC path";
        if (p.find(':') != std::string_view::npos) return "drive letter or stream separator";
        size_t pos = 0, named = 0;
        while (pos <= p.size()) {
            size_t nx = p.find_first_of("/\\", pos);
            if (nx == std::string_view::npos) nx = p.size();
            const std::string_view comp = p.substr(pos, nx - pos);
            if (comp == "..") return "'..' component";
            if (!comp.empty() && device_name(comp)) return "reserved device name";
            if (!comp.empty() && comp != ".") ++named;
            pos = nx + 1;
        }
        return named == 0 ? "names the sandbox root itself" : "";
    }
    // Deterministic sandbox contents: a path is absent (1 in 4) or holds 0 .. 396 pseudo-random bytes.
    std::optional<std::vector<uint8_t>> file_of(const std::string& path) const {
        if (auto it = written_.find(path); it != written_.end()) return it->second;
        uint64_t h = 14695981039346656037ull ^ file_seed_;
        for (unsigned char c : path) h = (h ^ c) * 1099511628211ull;
        if (h % 4 == 0) return std::nullopt;
        size_t n = size_t((h >> 8) % 97);
        if ((h >> 20) % 3 == 0) n += 300;
        std::vector<uint8_t> v(n);
        uint64_t x = h | 1;
        for (uint8_t& c : v) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            c = uint8_t(x);
        }
        return v;
    }
    uint64_t dispatch(uint32_t op, const std::array<uint64_t, 4>& w, std::array<CapBuf, 4>& b, std::string& err) {
        auto fail = [&](const char* code) {
            err = code;
            return ~uint64_t(0);
        };
        const uint32_t need = required_cap_bit(op);
        if (op < kCapOpMin || op > kCapOpMax || need == kCapNone || (need & granted_) == 0) return fail("cap.permission_denied");
        if (io_ops >= max_ops) return fail("cap.quota_exceeded");
        ++io_ops;
        switch (op) {
            case kOpClockNs:
                clock_ += clock_step_;
                return clock_;
            case kOpStdioWrite: {
                if (!in_bounds(b[0], w[1], false)) return fail("cap.buffer_bounds");
                if (!bytes_ok(w[1])) return fail("cap.quota_exceeded");
                if (w[1]) out.append(reinterpret_cast<const char*>(b[0].bytes->data() + b[0].off), size_t(w[1]));
                io_bytes += w[1];
                return w[1];
            }
            case kOpStdioRead: {
                if (!in_bounds(b[0], w[1], true)) return fail("cap.buffer_bounds");
                if (!bytes_ok(w[1])) return fail("cap.quota_exceeded");
                const size_t n = std::min<size_t>(stdin_.size() - std::min(stdin_pos_, stdin_.size()), size_t(w[1]));
                if (n) std::memcpy(b[0].bytes->data() + b[0].off, stdin_.data() + stdin_pos_, n);
                stdin_pos_ += n;
                io_bytes += n;
                return n;
            }
            case kOpFsRead:
            case kOpFsWrite: {
                const bool rd = op == kOpFsRead;
                if (!in_bounds(b[0], w[1], false) || !in_bounds(b[2], w[3], rd)) return fail("cap.buffer_bounds");
                if (w[1] == 0 || w[1] > 4096) return fail("cap.sandbox_denied");
                if (!bytes_ok(w[3])) return fail("cap.quota_exceeded");
                const std::string path(reinterpret_cast<const char*>(b[0].bytes->data() + b[0].off), size_t(w[1]));
                if (!path_denied(path).empty()) return fail("cap.sandbox_denied");
                if (rd) {
                    const auto f = file_of(path);
                    if (!f) return fail("cap.io_error");
                    const size_t n = std::min<size_t>(f->size(), size_t(w[3]));
                    if (n) std::memcpy(b[2].bytes->data() + b[2].off, f->data(), n);
                    io_bytes += n;
                    return n;
                }
                const uint8_t* d = w[3] ? b[2].bytes->data() + b[2].off : nullptr;
                written_[path] = d ? std::vector<uint8_t>(d, d + w[3]) : std::vector<uint8_t>{};
                io_bytes += w[3];
                return w[3];
            }
            case kOpArgsCopy: {
                if (!in_bounds(b[1], w[2], true)) return fail("cap.buffer_bounds");
                if (w[0] >= args_.size()) return fail("cap.args_index");
                const std::string& s = args_[size_t(w[0])];
                const size_t n = std::min<size_t>(s.size(), size_t(w[2]));
                if (!bytes_ok(n)) return fail("cap.quota_exceeded");
                if (n) std::memcpy(b[1].bytes->data() + b[1].off, s.data(), n);
                io_bytes += n;
                return s.size();
            }
            default: return fail("cap.permission_denied");
        }
    }
};

// =====================================================================================
// Independent interpreter of the @wave / @fn SSA semantics (the reference of the differential binding)
// =====================================================================================
struct IVal {
    enum K : uint8_t { Int, F64, Vec, Region };
    K k = Int;
    uint64_t u = 0;                  // Int / F64 bits
    std::array<uint64_t, 4> v{};     // Vec: 4 x 64-bit lanes (v<4,f64> bits, v<4,u64>, mask<4> all-ones / zero)
    int region = -1;                 // Region: index into the region table
};

struct RegionBuf {
    std::string name;
    std::vector<uint8_t> bytes;
    uint32_t es = 8;
    bool mut = false;
    std::string elem;
};

class IrInterp {
public:
    IrInterp(const UnitModel& M, std::vector<RegionBuf>& regs) : M_(M), regs_(regs) {}
    std::string err;
    uint64_t steps = 0;
    CapHost* host = nullptr;  // Phase 2.4: the reference host of cap.<op>(...) / cap.watchdog_poll()

    // Runs @wave with the unit parameters bound in signature order (regions by index into regs_).
    std::optional<IVal> run_unit(const std::vector<IVal>& args) {
        Frame F;
        F.types = value_types(M_.params, M_.wave->body);
        for (size_t i = 0; i < M_.params.size() && i < args.size(); ++i) F.env[M_.params[i].name] = args[i];
        return run_body(M_.wave->body, F);
    }

private:
    struct Frame {
        std::map<std::string, IVal, std::less<>> env;
        std::map<std::string, std::string, std::less<>> types;
        int depth = 0;
    };
    enum class St { Normal, CondFalse, Returned, Error };
    const UnitModel& M_;
    std::vector<RegionBuf>& regs_;
    std::optional<IVal> ret_;
    std::vector<IVal> yield_;

    bool bad(std::string m) {
        if (err.empty()) err = std::move(m);
        return false;
    }
    std::optional<IVal> run_body(const std::vector<Stmt>& body, Frame& F) {
        ret_.reset();
        const St st = block(body, F);
        if (st == St::Error) return std::nullopt;
        if (!ret_) {
            bad("the body ends without wave.return");
            return std::nullopt;
        }
        return ret_;
    }
    std::string type_of(const Frame& F, std::string_view v) const {
        auto it = F.types.find(trim(v));
        return it == F.types.end() ? std::string{} : it->second;
    }
    std::optional<IVal> val(Frame& F, std::string_view tok) {
        tok = trim(tok);
        if (auto it = F.env.find(tok); it != F.env.end()) return it->second;
        if (auto n = parse_lit(tok)) return IVal{IVal::Int, *n, {}, -1};
        if (tok == "true" || tok == "false") return IVal{IVal::Int, tok == "true" ? 1u : 0u, {}, -1};
        if (auto e = arith_expr(tok)) {  // Phase 2.3 computed index `%i + 1`: exact u64 (mod 2^64) arithmetic
            uint64_t acc = 0;
            for (size_t t = 0; t < e->terms.size(); ++t) {
                uint64_t prod = 1;
                for (const std::string& f : e->terms[t]) {
                    auto v = val(F, f);
                    if (!v || v->k != IVal::Int) return std::nullopt;
                    prod *= v->u;
                }
                acc = e->neg[t] ? acc - prod : acc + prod;
            }
            return IVal{IVal::Int, acc, {}, -1};
        }
        bad(std::format("unbound value '{}'", tok));
        return std::nullopt;
    }
    std::optional<uint64_t> ival(Frame& F, std::string_view tok) {
        auto v = val(F, tok);
        if (!v) return std::nullopt;
        return v->u;
    }
    RegionBuf* region(Frame& F, std::string_view tok) {
        auto v = val(F, tok);
        if (!v || v->k != IVal::Region || v->region < 0 || size_t(v->region) >= regs_.size()) {
            bad(std::format("'{}' is not a region", tok));
            return nullptr;
        }
        return &regs_[size_t(v->region)];
    }
    bool rd_bytes(RegionBuf& r, uint64_t off, size_t n, uint64_t& out) {
        if (off > r.bytes.size() || n > r.bytes.size() - off) return bad(std::format("IR access {}[byte {} .. +{}) outside {} bytes", r.name, off, n, r.bytes.size()));
        out = 0;
        std::memcpy(&out, r.bytes.data() + off, n);
        return true;
    }
    bool wr_bytes(RegionBuf& r, uint64_t off, size_t n, uint64_t v) {
        if (!r.mut) return bad(std::format("IR store to read-only region {}", r.name));
        if (off > r.bytes.size() || n > r.bytes.size() - off) return bad(std::format("IR store {}[byte {} .. +{}) outside {} bytes", r.name, off, n, r.bytes.size()));
        std::memcpy(r.bytes.data() + off, &v, n);
        return true;
    }
    static uint64_t mul_ck(uint64_t a, uint64_t b, bool& ovf) {
        if (a != 0 && b > UINT64_MAX / a) ovf = true;
        return a * b;
    }

    St block(const std::vector<Stmt>& body, Frame& F) {
        for (size_t j = 0; j < body.size(); ++j) {
            if (++steps > 50'000'000) return bad("interpreter step budget exhausted"), St::Error;
            const Stmt& s = body[j];
            const std::string& h = s.head;
            if (h.starts_with("proof.")) continue;
            if (h == "wave.return_void") {  // a void @fn: no value (the caller discards it)
                ret_ = IVal{IVal::Int, 0, {}, -1};
                return St::Returned;
            }
            if (h.starts_with("call.direct(")) {  // a standalone (void) helper call: effects only
                auto c = parse_call(h);
                if (!c || c->args.empty() || !call_fn(c->args, F)) return St::Error;
                continue;
            }
            if (h.starts_with("cap.")) {  // Phase 2.4 statement form: the u64 result is discarded
                auto c = parse_call(h);
                if (!c || !cap_op(F, std::string_view(c->name).substr(4), c->args)) return St::Error;
                continue;
            }
            if (h.starts_with("wave.return(")) {
                auto c = parse_call(h);
                if (!c || c->args.size() != 1) return bad("malformed wave.return"), St::Error;
                auto v = val(F, c->args[0]);
                if (!v) return St::Error;
                ret_ = *v;
                return St::Returned;
            }
            if (h.starts_with("wave.yield(")) {
                auto c = parse_call(h);
                if (!c) return bad("malformed wave.yield"), St::Error;
                yield_.clear();
                for (const auto& a : c->args) {
                    auto v = val(F, a);
                    if (!v) return St::Error;
                    yield_.push_back(*v);
                }
                continue;
            }
            if (h.starts_with("wave.cond(")) {
                auto c = parse_call(h);
                if (!c || c->args.size() != 1) return bad("malformed wave.cond"), St::Error;
                auto v = ival(F, c->args[0]);
                if (!v) return St::Error;
                if (*v == 0) return St::CondFalse;
                continue;
            }
            if (h.starts_with("wave.for ") || h.starts_with("wave.while ")) {
                if (!loop(s, F)) return St::Error;
                continue;
            }
            if (h.starts_with("wave.if (")) {
                const Stmt* els = j + 1 < body.size() && body[j + 1].head == "wave.else" ? &body[j + 1] : nullptr;
                if (els) ++j;
                auto c = ival(F, cond_of(h));
                if (!c) return St::Error;
                const CfHead ch = parse_cf_head(h);
                yield_.clear();
                const Stmt* blk = (*c & 1u) ? &s : els;
                if (blk) {
                    const St st = block(blk->body, F);
                    if (st == St::Error || st == St::Returned) return st;
                    if (st == St::CondFalse) return bad("wave.cond inside wave.if"), St::Error;
                }
                if (!ch.results.empty()) {
                    if (!blk || yield_.size() != ch.results.size()) return bad(std::format("'{}' yields {} values for {} results", h, yield_.size(), ch.results.size())), St::Error;
                    for (size_t k = 0; k < ch.results.size(); ++k) F.env[ch.results[k].first] = yield_[k];
                }
                continue;
            }
            if (h == "wave.else") continue;  // consumed by its wave.if
            if (h.starts_with("wave.switch (")) {
                auto t = ival(F, cond_of(h));
                if (!t) return St::Error;
                const std::string tt = type_of(F, cond_of(h));
                const int bits = int_bits(tt);
                const Stmt* arm = nullptr;
                const Stmt* def = nullptr;
                for (const Stmt& c : s.body) {
                    if (c.head == "wave.default") def = &c;
                    if (!c.head.starts_with("wave.case ")) continue;
                    auto k = parse_lit(std::string_view(c.head).substr(10));
                    if (!k) return bad("bad case literal"), St::Error;
                    if (trunc_to(*k, bits ? bits : 64) == trunc_to(*t, bits ? bits : 64) && !arm) arm = &c;
                }
                if (!arm) arm = def;
                const CfHead ch = parse_cf_head(h);
                yield_.clear();
                if (arm) {
                    const St st = block(arm->body, F);
                    if (st == St::Error || st == St::Returned) return st;
                    if (st == St::CondFalse) return bad("wave.cond inside wave.switch"), St::Error;
                }
                if (!ch.results.empty()) {
                    if (!arm || yield_.size() != ch.results.size()) return bad("wave.switch arm yields the wrong arity (or no arm matched)"), St::Error;
                    for (size_t k = 0; k < ch.results.size(); ++k) F.env[ch.results[k].first] = yield_[k];
                }
                continue;
            }
            if (auto c = parse_call(h, true); c && c->name == "struct.store_field") {  // Phase 2.3 container headers / slots
                if (c->args.size() != 4) return bad("malformed struct.store_field"), St::Error;
                RegionBuf* r = region(F, c->args[0]);
                auto ix = ival(F, c->args[1]);
                auto v = val(F, c->args[3]);
                if (!r || !ix || !v) return St::Error;
                const StructDecl* sd = M_.types.find_struct(r->elem);
                const StructField* fld = nullptr;
                if (sd) {
                    for (const auto& f : sd->fields) {
                        if (f.name == trim(c->args[2])) fld = &f;
                    }
                }
                if (!fld) return bad("struct.store_field of an unknown field"), St::Error;
                bool ovf = false;
                const uint64_t off = mul_ck(*ix, r->es, ovf) + fld->offset;
                if (ovf || !wr_bytes(*r, off, fld->size, v->u)) return bad(err.empty() ? "field store offset overflows" : err), St::Error;
                continue;
            }
            if (auto c = parse_call(h, true); c && (c->name == "store.scalar" || c->name.starts_with("store.scalar<"))) {
                if (c->args.size() != 3) return bad("malformed store.scalar"), St::Error;
                RegionBuf* r = region(F, c->args[0]);
                auto ix = ival(F, c->args[1]);
                auto v = val(F, c->args[2]);
                if (!r || !ix || !v) return St::Error;
                bool ovf = false;
                const uint64_t off = mul_ck(*ix, r->es, ovf);
                if (ovf || !wr_bytes(*r, off, r->es, v->u)) return bad(err.empty() ? "store offset overflows" : err), St::Error;
                continue;
            }
            if (auto d = parse_def(h)) {
                if (!def(*d, F)) return St::Error;
                continue;
            }
            return bad(std::format("statement '{}' is outside the interpreted Phase 2.2 subset", h)), St::Error;
        }
        return St::Normal;
    }

    bool loop(const Stmt& s, Frame& F) {
        const CfHead ch = parse_cf_head(s.head);
        std::vector<IVal> it;
        for (const auto& [v, init] : ch.iters) {
            auto x = val(F, init);
            if (!x) return false;
            it.push_back(*x);
        }
        auto bind = [&]() {
            for (size_t k = 0; k < ch.iters.size(); ++k) F.env[ch.iters[k].first] = it[k];
        };
        auto body_once = [&](bool& stop) -> bool {
            bind();
            yield_.clear();
            const St st = block(s.body, F);
            if (st == St::Error) return false;
            if (st == St::Returned) return bad("wave.return inside a loop");
            if (st == St::CondFalse) {
                stop = true;
                return true;
            }
            if (yield_.size() != it.size()) return bad(std::format("loop yields {} values for {} iter values", yield_.size(), it.size()));
            it = yield_;
            return true;
        };
        if (s.head.starts_with("wave.for ")) {
            auto L = parse_loop(s.head);
            if (!L) return bad("malformed wave.for");
            auto lb = ival(F, L->lb), ub = ival(F, L->ub), st = ival(F, L->step);
            if (!lb || !ub || !st || *st == 0) return bad("wave.for bounds are not evaluable");
            for (uint64_t i = *lb; i < *ub; i += *st) {
                F.env[L->iv] = IVal{IVal::Int, i, {}, -1};
                bool stop = false;
                if (!body_once(stop)) return false;
                if (stop) return bad("wave.cond inside wave.for");
                if (*ub - i < *st) break;  // i + step would wrap past ub
            }
        } else {
            // wave.while: proof.terminates(max_steps = E) budget; header cond; at most E body executions. E is a
            // constant, a u64 parameter, or parameter + / * constant, evaluated exactly in u64 (a budget of 0, e.g.
            // max_steps = N at N = 0, runs no iteration; an overflowing budget saturates like the hardware counter).
            std::optional<uint64_t> budget;
            for (const Stmt& b : s.body) {
                auto c = parse_call(b.head);
                if (!c || c->name != "proof.terminates" || c->args.size() != 1) continue;
                const std::string a(trim(c->args[0]));
                if (!a.starts_with("max_steps = ")) continue;
                const std::string e = a.substr(12);
                budget = step_budget(e, F);
                if (!budget) return bad(std::format("wave.while max_steps '{}' is not an evaluable u64 budget", e));
            }
            if (!budget) return bad("wave.while without proof.terminates(max_steps = ..)");
            for (uint64_t rem = *budget; rem > 0; --rem) {
                bool stop = false;
                if (!body_once(stop)) return false;
                if (stop) break;
            }
        }
        bind();
        if (ch.results.size() != it.size()) return bad("loop result arity != iter arity");
        for (size_t k = 0; k < it.size(); ++k) F.env[ch.results[k].first] = it[k];
        return true;
    }

    // max_steps = K | P | P + K | P * K over the u64 value of parameter P (saturating at 2^64 - 1).
    std::optional<uint64_t> step_budget(std::string_view e, Frame& F) {
        e = trim(e);
        if (auto k = parse_lit(e)) return *k;
        for (const char op : {'+', '*'}) {
            const size_t p = e.find(op);
            if (p == std::string_view::npos) continue;
            auto it = F.env.find(trim(e.substr(0, p)));
            auto k = parse_lit(trim(e.substr(p + 1)));
            if (it == F.env.end() || it->second.k != IVal::Int || !k) return std::nullopt;
            const uint64_t v = it->second.u;
            if (op == '+') return v > UINT64_MAX - *k ? UINT64_MAX : v + *k;
            return *k != 0 && v > UINT64_MAX / *k ? UINT64_MAX : v * *k;
        }
        auto it = F.env.find(e);
        if (it == F.env.end() || it->second.k != IVal::Int) return std::nullopt;
        return it->second.u;
    }

    // Phase 2.4: cap.<op>(args) on the reference host (region arguments by their base, scalars by value).
    std::optional<uint64_t> cap_op(Frame& F, std::string_view name, const std::vector<std::string>& a0) {
        if (!host) {
            bad(std::format("cap.{} without a reference host", name));
            return std::nullopt;
        }
        std::vector<std::string> a;
        for (const std::string& x : a0) {
            if (!trim(x).empty()) a.push_back(x);
        }
        if (name == "watchdog_poll") {
            if (!a.empty()) {
                bad("cap.watchdog_poll() takes no argument");
                return std::nullopt;
            }
            return host->poll();
        }
        const uint32_t op = cap_op_id(name);
        const std::string_view sig = cap_op_sig(op);
        if (op == 0 || sig.size() != a.size()) {
            bad(std::format("cap.{} is not a capability operation of the stated arity", name));
            return std::nullopt;
        }
        std::array<uint64_t, 4> w{};
        std::array<CapBuf, 4> b{};
        for (size_t k = 0; k < sig.size(); ++k) {
            if (sig[k] == 'u') {
                auto v = ival(F, a[k]);
                if (!v) return std::nullopt;
                w[k] = *v;
                continue;
            }
            RegionBuf* r = region(F, a[k]);
            if (!r) return std::nullopt;
            b[k] = CapBuf{int(r - regs_.data()), 0, &r->bytes, r->mut};
        }
        return host->io(op, w, [&](size_t k) { return b[k]; });
    }

    // call.direct(fn, args...): binds the callee parameters and runs its body in a fresh frame.
    std::optional<IVal> call_fn(const std::vector<std::string>& a, Frame& F) {
        const UnitModel::Fn* fn = M_.find_fn(trim(a[0]));
        if (!fn || fn->params.size() + 1 != a.size()) {
            bad(std::format("call.direct to unknown @fn / wrong arity '{}'", a[0]));
            return std::nullopt;
        }
        if (F.depth >= 16) {
            bad("call depth exceeds 16 (recursion?)");
            return std::nullopt;
        }
        Frame G;
        G.depth = F.depth + 1;
        G.types = value_types(fn->params, fn->dir->body);
        for (size_t k = 0; k < fn->params.size(); ++k) {
            auto v = val(F, a[k + 1]);
            if (!v) return std::nullopt;
            G.env[fn->params[k].name] = *v;
        }
        const auto saved_ret = ret_;
        const auto saved_y = yield_;
        auto r = run_body(fn->dir->body, G);
        ret_ = saved_ret;
        yield_ = saved_y;
        return r;
    }

    bool def(const Def& d, Frame& F) {
        const std::string& op = d.op;
        const auto& a = d.args;
        const std::string T = d.type;
        const int bits = int_bits(T);
        IVal out;
        auto I = [&](size_t k) { return k < a.size() ? ival(F, a[k]) : std::optional<uint64_t>{}; };
        auto put = [&](IVal v) {
            F.env[d.lhs] = v;
            return true;
        };
        auto puti = [&](uint64_t v) { return put(IVal{IVal::Int, trunc_to(v, bits ? bits : 64), {}, -1}); };
        const bool vec = T.starts_with("v<") || T.starts_with("mask<");
        if (op.empty()) return bad(std::format("'{}' is not a single operation", d.rhs));
        if (op.starts_with("cap.")) {  // Phase 2.4: u64 result (cap.watchdog_poll(): bool)
            auto r = cap_op(F, std::string_view(op).substr(4), a);
            if (!r) return false;
            return puti(*r);
        }
        if (op.starts_with("const.")) {
            if (a.size() != 1) return bad("malformed const");
            if (op == "const.bool") {
                const std::string b(trim(a[0]));
                if (b != "true" && b != "false") return bad("bad bool literal");
                return puti(b == "true" ? 1 : 0);
            }
            if (T == "f64") {
                auto f = parse_f64(a[0]);
                if (!f) return bad("bad f64 literal");
                return put(IVal{IVal::F64, dbits(*f), {}, -1});
            }
            if (T == "f32") {
                auto f = parse_f64(a[0]);
                if (!f) return bad("bad f32 literal");
                return put(IVal{IVal::Int, fbits(float(*f)), {}, -1});
            }
            auto v = parse_lit(a[0]);
            if (!v) return bad("bad integer literal");
            return puti(*v);
        }
        if ((op == "iadd" || op == "isub" || op == "imul" || op == "bit.xor" || op == "bit.or" || op == "bit.and") && a.size() == 2 && !vec) {
            auto x = I(0), y = I(1);
            if (!x || !y) return false;
            const uint64_t r = op == "iadd" ? *x + *y : op == "isub" ? *x - *y : op == "imul" ? *x * *y : op == "bit.xor" ? (*x ^ *y) : op == "bit.or" ? (*x | *y) : (*x & *y);
            return puti(r);
        }
        if ((op == "bit.shl" || op == "bit.shr") && a.size() == 2) {
            auto x = I(0), y = I(1);
            if (!x || !y) return false;
            const int w = bits ? bits : 64;
            const unsigned sh = unsigned(*y & uint64_t(w - 1));
            if (op == "bit.shl") return puti(*x << sh);
            if (is_signed_t(T)) return puti(uint64_t(sext_from(*x, w) >> sh));
            return puti(trunc_to(*x, w) >> sh);
        }
        if (op.starts_with("cmp.") && a.size() == 2) {
            std::string t = type_of(F, a[0]);
            if (t.empty()) t = type_of(F, a[1]);
            const std::string k = op.substr(4);
            if (t == "f64") {
                auto x = val(F, a[0]), y = val(F, a[1]);
                if (!x || !y) return false;
                const double p = bitsd(x->u), q = bitsd(y->u);
                const bool r = k == "eq" ? p == q : k == "ne" ? p != q : k == "lt" ? p < q : k == "le" ? p <= q : k == "gt" ? p > q : p >= q;
                return puti(r ? 1 : 0);
            }
            if (t == "f32") {
                auto x = val(F, a[0]), y = val(F, a[1]);
                if (!x || !y) return false;
                const float p = bitsf(x->u), q = bitsf(y->u);
                const bool r = k == "eq" ? p == q : k == "ne" ? p != q : k == "lt" ? p < q : k == "le" ? p <= q : k == "gt" ? p > q : p >= q;
                return puti(r ? 1 : 0);
            }
            auto x = I(0), y = I(1);
            if (!x || !y) return false;
            const int w = int_bits(t) ? int_bits(t) : 64;
            bool r = false;
            if (is_signed_t(t)) {
                const int64_t p = sext_from(*x, w), q = sext_from(*y, w);
                r = k == "eq" ? p == q : k == "ne" ? p != q : k == "lt" ? p < q : k == "le" ? p <= q : k == "gt" ? p > q : p >= q;
            } else {
                const uint64_t p = trunc_to(*x, w), q = trunc_to(*y, w);
                r = k == "eq" ? p == q : k == "ne" ? p != q : k == "lt" ? p < q : k == "le" ? p <= q : k == "gt" ? p > q : p >= q;
            }
            return puti(r ? 1 : 0);
        }
        if (op == "select.scalar" && a.size() == 3) {
            auto c = I(0);
            auto x = val(F, a[1]), y = val(F, a[2]);
            if (!c || !x || !y) return false;
            return put((*c & 1u) ? *x : *y);
        }
        if ((op == "cast.zext" || op == "cast.sext") && a.size() == 1) {
            auto x = I(0);
            if (!x) return false;
            const int sw = int_bits(type_of(F, a[0])) ? int_bits(type_of(F, a[0])) : 64;
            return puti(op == "cast.zext" ? trunc_to(*x, sw) : uint64_t(sext_from(*x, sw)));
        }
        if ((op == "udiv.checked" || op == "urem.checked" || op == "sdiv.checked" || op == "srem.checked") && a.size() == 3) {
            auto x = I(0), y = I(1), fb = I(2);
            if (!x || !y || !fb) return false;
            const int w = bits ? bits : 64;
            if (op[0] == 'u') {
                const uint64_t p = trunc_to(*x, w), q = trunc_to(*y, w);
                if (q == 0) return puti(*fb);
                return puti(op == "udiv.checked" ? p / q : p % q);
            }
            const int64_t p = sext_from(*x, w), q = sext_from(*y, w);
            const int64_t mn = w == 64 ? INT64_MIN : -(int64_t(1) << (w - 1));
            if (q == 0 || (p == mn && q == -1)) return puti(*fb);
            return puti(uint64_t(op == "sdiv.checked" ? p / q : p % q));
        }
        if ((op == "bit.ctz" || op == "bit.clz" || op == "bit.popcnt") && a.size() == 1 && !vec) {
            auto x = I(0);
            if (!x) return false;
            const int w = int_bits(type_of(F, a[0])) ? int_bits(type_of(F, a[0])) : bits ? bits : 64;
            const uint64_t u = trunc_to(*x, w);  // ctz(0) == clz(0) == w
            if (op == "bit.popcnt") return puti(uint64_t(std::popcount(u)));
            if (u == 0) return puti(uint64_t(w));
            return puti(op == "bit.ctz" ? uint64_t(std::countr_zero(u)) : uint64_t(std::countl_zero(u) - (64 - w)));
        }
        // Opt-C1: bit k (0..31) of the result describes byte S[i + k]; all 32 bytes must lie inside the region
        if ((op == "byte.ascii_mask32" && a.size() == 2) || (op == "byte.eq_mask32" && a.size() == 3)) {
            RegionBuf* r = region(F, a[0]);
            auto ix = I(1);
            auto b0 = op == "byte.eq_mask32" ? I(2) : std::optional<uint64_t>(0);
            if (!r || !ix || !b0) return false;
            if (r->es != 1) return bad(std::format("{} on a region whose elements are not bytes", op));
            uint64_t m = 0;
            for (uint64_t q = 0; q < 4; ++q) {
                uint64_t v = 0;
                if (*ix > UINT64_MAX - 31 || !rd_bytes(*r, *ix + 8 * q, 8, v)) return bad(err.empty() ? "byte-mask offset overflows" : err);
                for (uint64_t k = 0; k < 8; ++k) {
                    const uint8_t b = uint8_t(v >> (8 * k));
                    if (op == "byte.ascii_mask32" ? b >= 0x80 : b == uint8_t(*b0)) m |= uint64_t(1) << (8 * q + k);
                }
            }
            return puti(m);
        }
        if (op == "load.scalar" && a.size() == 2) {
            RegionBuf* r = region(F, a[0]);
            auto ix = I(1);
            if (!r || !ix) return false;
            bool ovf = false;
            const uint64_t off = mul_ck(*ix, r->es, ovf);
            uint64_t v = 0;
            if (ovf || !rd_bytes(*r, off, r->es, v)) return bad(err.empty() ? "load offset overflows" : err);
            if (T == "f64") return put(IVal{IVal::F64, v, {}, -1});
            return puti(v);
        }
        if (op == "struct.load_field" && a.size() == 3) {
            RegionBuf* r = region(F, a[0]);
            auto ix = I(1);
            if (!r || !ix) return false;
            const StructDecl* sd = M_.types.find_struct(r->elem);
            if (!sd) return bad("struct.load_field on a non-struct region");
            const StructField* fld = nullptr;
            for (const auto& f : sd->fields) {
                if (f.name == trim(a[2])) fld = &f;
            }
            if (!fld) return bad("unknown struct field");
            bool ovf = false;
            const uint64_t off = mul_ck(*ix, r->es, ovf) + fld->offset;
            uint64_t v = 0;
            if (ovf || !rd_bytes(*r, off, fld->size, v)) return bad(err.empty() ? "field offset overflows" : err);
            if (T == "f64") return put(IVal{IVal::F64, v, {}, -1});
            return puti(v);
        }
        if (op == "call.direct" && !a.empty()) {
            auto r = call_fn(a, F);
            if (!r) return false;
            return put(*r);
        }
        // ---- enum.tag(E, i) / enum.payload(E, i, Variant, field): exact loads of the declared @type enum layout ----
        if ((op == "enum.tag" && a.size() == 2) || (op == "enum.payload" && a.size() == 4)) {
            RegionBuf* r = region(F, a[0]);
            auto ix = I(1);
            if (!r || !ix) return false;
            const EnumDecl* ed = M_.types.find_enum(r->elem);
            if (!ed) return bad(std::format("{} on a non-enum region", op));
            size_t at = 0, n = 0;
            if (op == "enum.tag") {
                at = ed->tag_offset;
                n = scalar_size(ed->tag_type);
            } else {
                const EnumVariant* v = ed->find_variant(trim(a[2]));
                const EnumVariantField* fld = nullptr;
                if (v) {
                    for (const auto& f : v->fields) {
                        if (f.name == trim(a[3])) fld = &f;
                    }
                }
                if (!fld) return bad(std::format("enum.payload of an unknown variant field {}::{}", trim(a[2]), trim(a[3])));
                at = ed->payload_offset + fld->offset;
                n = fld->size;
            }
            bool ovf = false;
            const uint64_t base = mul_ck(*ix, r->es, ovf);
            uint64_t v = 0;
            if (ovf || base > UINT64_MAX - at || !rd_bytes(*r, base + at, n, v)) return bad(err.empty() ? "enum offset overflows" : err);
            if (T == "f64") return put(IVal{IVal::F64, v, {}, -1});
            return puti(v);
        }
        // ---- binary32 scalars (raw bit patterns; IEEE 754 single precision, one rounding per operation) ----
        if (T == "f32" && !vec && (op == "fadd" || op == "fsub" || op == "fmul" || op == "fdiv" || op == "fmin" || op == "fmax") &&
            a.size() == 2) {
            auto x = val(F, a[0]), y = val(F, a[1]);
            if (!x || !y) return false;
            const float p = bitsf(x->u), q = bitsf(y->u);
            // vminss / vmaxss semantics (as for binary64): the second operand is returned unless the comparison holds.
            const float r = op == "fadd" ? p + q : op == "fsub" ? p - q : op == "fmul" ? p * q : op == "fdiv" ? p / q
                          : op == "fmin" ? (p < q ? p : q) : (p > q ? p : q);
            return put(IVal{IVal::Int, fbits(r), {}, -1});
        }
        if (T == "f32" && !vec && op == "ffma" && a.size() == 3) {
            auto x = val(F, a[0]), y = val(F, a[1]), z = val(F, a[2]);
            if (!x || !y || !z) return false;
            return put(IVal{IVal::Int, fbits(std::fma(bitsf(x->u), bitsf(y->u), bitsf(z->u))), {}, -1});
        }
        if (T == "f32" && !vec && (op == "fabs" || op == "fneg" || op == "fsqrt") && a.size() == 1) {
            auto x = val(F, a[0]);
            if (!x) return false;
            const uint64_t u = x->u & 0xFFFFFFFFull;
            const uint64_t r = op == "fabs" ? (u & 0x7FFFFFFFull) : op == "fneg" ? (u ^ 0x80000000ull) : fbits(std::sqrt(bitsf(u)));
            return put(IVal{IVal::Int, r, {}, -1});
        }
        // ---- binary64 scalar / v<4,f64> ----
        if ((op == "fadd" || op == "fsub" || op == "fmul") && a.size() == 2) {
            auto x = val(F, a[0]), y = val(F, a[1]);
            if (!x || !y) return false;
            auto f = [&](double p, double q) { return op == "fadd" ? p + q : op == "fsub" ? p - q : p * q; };
            if (!vec) return put(IVal{IVal::F64, dbits(f(bitsd(x->u), bitsd(y->u))), {}, -1});
            IVal r{IVal::Vec, 0, {}, -1};
            for (int l = 0; l < 4; ++l) r.v[size_t(l)] = dbits(f(bitsd(x->v[size_t(l)]), bitsd(y->v[size_t(l)])));
            return put(r);
        }
        // Phase 2.4 scalar binary64 / cast extensions (vsubsd-family / vandpd / bit moves; strict IEEE).
        if ((op == "fdiv" || op == "fmin" || op == "fmax") && a.size() == 2 && !vec) {
            auto x = val(F, a[0]), y = val(F, a[1]);
            if (!x || !y) return false;
            const double p = bitsd(x->u), q = bitsd(y->u);
            // vminsd / vmaxsd semantics: the second operand is returned unless the comparison holds.
            const double r = op == "fdiv" ? p / q : op == "fmin" ? (p < q ? p : q) : (p > q ? p : q);
            return put(IVal{IVal::F64, dbits(r), {}, -1});
        }
        if ((op == "fabs" || op == "fneg" || op == "fsqrt") && a.size() == 1 && !vec) {
            auto x = val(F, a[0]);
            if (!x) return false;
            const uint64_t u = x->u;
            const uint64_t r = op == "fabs" ? (u & ~(uint64_t(1) << 63)) : op == "fneg" ? (u ^ (uint64_t(1) << 63)) : dbits(std::sqrt(bitsd(u)));
            return put(IVal{IVal::F64, r, {}, -1});
        }
        if ((op == "bitcast.f64_u64" || op == "bitcast.u64_f64") && a.size() == 1) {
            auto x = val(F, a[0]);
            if (!x) return false;
            if (op == "bitcast.u64_f64") return put(IVal{IVal::F64, x->u, {}, -1});
            return puti(x->u);
        }
        if (op == "cast.trunc" && a.size() == 1) {
            auto x = I(0);
            if (!x) return false;
            return puti(*x);  // puti truncates to the declared result width
        }
        if (op == "ffma" && a.size() == 3) {
            auto x = val(F, a[0]), y = val(F, a[1]), z = val(F, a[2]);
            if (!x || !y || !z) return false;
            if (!vec) return put(IVal{IVal::F64, dbits(std::fma(bitsd(x->u), bitsd(y->u), bitsd(z->u))), {}, -1});
            IVal r{IVal::Vec, 0, {}, -1};
            for (int l = 0; l < 4; ++l) r.v[size_t(l)] = dbits(std::fma(bitsd(x->v[size_t(l)]), bitsd(y->v[size_t(l)]), bitsd(z->v[size_t(l)])));
            return put(r);
        }
        if (op == "splat" && a.size() == 1) {
            auto x = val(F, a[0]);
            if (!x) return false;
            IVal r{IVal::Vec, 0, {}, -1};
            r.v.fill(x->u);
            return put(r);
        }
        if (op == "reduce.add" && a.size() == 1) {  // v<4,f64>: the Tier 2 reduction window (v0 + v2) + (v1 + v3)
            auto x = val(F, a[0]);
            if (!x || x->k != IVal::Vec) return bad("reduce.add of a non-vector");
            const double r = (bitsd(x->v[0]) + bitsd(x->v[2])) + (bitsd(x->v[1]) + bitsd(x->v[3]));
            return put(IVal{IVal::F64, dbits(r), {}, -1});
        }
        if (op == "iota" && (a.empty() || (a.size() == 1 && trim(a[0]).empty()))) return put(IVal{IVal::Vec, 0, {0, 1, 2, 3}, -1});
        if ((op == "idx.align_down" || op == "idx.rem") && a.size() == 2) {
            auto x = I(0), y = I(1);
            if (!x || !y || *y == 0) return false;
            return puti(op == "idx.rem" ? *x % *y : *x - *x % *y);
        }
        if (op == "mask.lt_u64" && a.size() == 2) {
            auto x = val(F, a[0]);
            auto y = I(1);
            if (!x || !y) return false;
            IVal r{IVal::Vec, 0, {}, -1};
            for (int l = 0; l < 4; ++l) r.v[size_t(l)] = x->v[size_t(l)] < *y ? ~uint64_t(0) : 0;
            return put(r);
        }
        if ((op == "load.vec" || op == "load.masked") && a.size() >= 2) {
            RegionBuf* r = region(F, a[0]);
            auto ix = I(1);
            if (!r || !ix) return false;
            std::optional<IVal> m;
            if (op == "load.masked") {
                if (a.size() < 3) return bad("malformed load.masked");
                m = val(F, a[2]);
                if (!m) return false;
            }
            IVal out2{IVal::Vec, 0, {}, -1};
            for (int l = 0; l < 4; ++l) {
                if (m && (m->v[size_t(l)] >> 63) == 0) continue;
                uint64_t v = 0;
                bool ovf = false;
                const uint64_t off = mul_ck(*ix + uint64_t(l), r->es, ovf);
                if (ovf || !rd_bytes(*r, off, r->es, v)) return bad(err.empty() ? "vector load offset overflows" : err);
                out2.v[size_t(l)] = v;
            }
            return put(out2);
        }
        return bad(std::format("operation '{}' is outside the interpreted Phase 2.2 subset", op));
    }
};

// =====================================================================================
// Concrete x86-64 emulator of the TCB listing (the decoded subset the Phase 2.2 lowering emits)
// =====================================================================================
class Emu {
public:
    struct Seg {
        std::string name;
        uint64_t base = 0;
        std::vector<uint8_t> b;
        bool w = false;
        int region = -1;
    };
    std::vector<Seg> segs;
    std::array<uint64_t, 16> g{};
    std::array<std::array<uint64_t, 4>, 16> y{};
    bool cf = false, zf = false, sf = false, of = false;
    std::string err;
    uint64_t steps = 0;
    uint64_t calls = 0;
    // Phase 2.4: the reference host behind __jot_cap_gate (nullptr: a gate call is an error). A call to `gate` runs
    // atomically on the host: rsp must be 16-byte aligned at the call, the gate's 48 stack bytes (return address +
    // `sub rsp, 40` home space) must lie in the writable stack, rdx must hold &KernelCtx and ecx the CapOpId; the host
    // reads KernelCtx::cap_args, then every Win64 volatile register is clobbered. Every 8-byte load of `wd_addr`
    // (*KernelCtx::watchdog_flag) is one cap.watchdog_poll() of the host.
    CapHost* host = nullptr;
    int64_t gate = -1;
    uint64_t ctx_addr = 0, wd_addr = 0;
    uint64_t gate_calls = 0, trip_step = 0;  // trip_step: emulated steps at the first tripped poll (0: never)

    bool run(std::span<const XInst> X, uint64_t ret_sentinel, uint64_t max_steps) {
        std::map<int64_t, size_t> idx;
        for (size_t i = 0; i < X.size(); ++i) idx[int64_t(X[i].offset)] = i;
        std::vector<uint64_t> stack_of_ret;
        size_t pc = 0;
        while (true) {
            if (pc >= X.size()) return fail("execution fell off the end of the buffer");
            if (++steps > max_steps) return fail("step budget exhausted (non-termination?)");
            const XInst& x = X[pc];
            if (x.flow == Flow::Ret) {
                uint64_t ra = 0;
                if (!ld(g[4], 8, ra)) return false;
                g[4] += 8;
                if (ra == ret_sentinel) return true;
                auto it = idx.find(int64_t(ra));
                if (it == idx.end()) return fail(at(x) + ": ret to a non-instruction address");
                pc = it->second;
                continue;
            }
            if (x.call && host && gate >= 0 && x.target == gate) {
                if (!host_call(x)) return false;
                ++pc;
                continue;
            }
            if (x.call) {
                auto it = idx.find(x.target);
                if (it == idx.end()) return fail(at(x) + ": call target is not an instruction");
                g[4] -= 8;
                if (!st(g[4], 8, uint64_t(x.offset + x.length))) return false;
                ++calls;
                pc = it->second;
                continue;
            }
            if (x.flow == Flow::Jmp || x.flow == Flow::Jcc) {
                const bool take = x.flow == Flow::Jmp || cond(x.cc);
                if (take) {
                    auto it = idx.find(x.target);
                    if (it == idx.end()) return fail(at(x) + ": branch target is not an instruction");
                    pc = it->second;
                } else {
                    ++pc;
                }
                continue;
            }
            if (!exec(x)) return false;
            ++pc;
        }
    }

    Seg* seg_of(uint64_t a, size_t n) {
        for (Seg& s : segs) {
            if (a >= s.base && a - s.base <= s.b.size() && n <= s.b.size() - (a - s.base)) return &s;
        }
        return nullptr;
    }
    bool ld(uint64_t a, size_t n, uint64_t& v) {
        if (host && wd_addr != 0 && a < wd_addr + 8 && wd_addr < a + n) {
            if (a != wd_addr || n != 8) return fail(std::format("{}-byte load at 0x{:x} is not an aligned 8-byte watchdog flag read", n, a));
            v = host->poll();
            if (v && !trip_step) trip_step = steps;  // first tripped poll: the cancellation latency starts
            return true;
        }
        Seg* s = seg_of(a, n);
        if (!s) return fail(std::format("load of {} B at 0x{:x} outside every mapped region / frame", n, a));
        v = 0;
        std::memcpy(&v, s->b.data() + (a - s->base), n);
        return true;
    }
    bool st(uint64_t a, size_t n, uint64_t v) {
        Seg* s = seg_of(a, n);
        if (!s || !s->w) return fail(std::format("store of {} B at 0x{:x} outside every writable region / frame", n, a));
        std::memcpy(s->b.data() + (a - s->base), &v, n);
        return true;
    }

private:
    const XInst* cur_ = nullptr;
    bool fail(std::string m) {
        if (err.empty()) err = (cur_ ? at(*cur_) + ": " : std::string{}) + std::move(m);
        return false;
    }
    bool host_call(const XInst& x) {
        cur_ = &x;
        if (g[4] % 16 != 0) return fail(std::format("call __jot_cap_gate with rsp % 16 == {} (a 16-byte-aligned call site is required)", g[4] % 16));
        Seg* st0 = seg_of(g[4] - 48, 48);
        if (!st0 || !st0->w || st0->region >= 0 || st0->name != "stack") {
            return fail("the gate's 48 stack bytes (return address + 40-byte home space) leave the stack");
        }
        if (g[2] != ctx_addr) return fail(std::format("rdx = 0x{:x} != &KernelCtx at call __jot_cap_gate", g[2]));
        const uint32_t op = uint32_t(g[1]);
        std::array<uint64_t, 4> w{};
        for (size_t k = 0; k < 4; ++k) {
            if (!ld(ctx_addr + uint64_t(abi::kCtxCapArgsOffset) + 8 * k, 8, w[k])) return false;
        }
        // the gate's frame: return address, then the dispatcher's home space (scribbled)
        const uint64_t ra = uint64_t(x.offset + x.length);
        std::memcpy(st0->b.data() + (g[4] - 8 - st0->base), &ra, 8);
        for (uint64_t k = 0; k < 40; ++k) st0->b[size_t(g[4] - 48 - st0->base + k)] = uint8_t(0xA5 ^ k);
        g[0] = host->io(op, w, [&](size_t k) -> CapBuf {
            for (Seg& s : segs) {
                if (s.region >= 0 && w[k] >= s.base && w[k] - s.base <= s.b.size()) return CapBuf{s.region, w[k] - s.base, &s.b, s.w};
            }
            return CapBuf{};
        });
        ++gate_calls;
        // Win64 volatile state after the call: rcx, rdx, r8..r11, xmm0..xmm5, every upper ymm lane and the flags
        uint64_t z = 0x9E3779B97F4A7C15ull ^ (gate_calls * 0xBF58476D1CE4E5B9ull) ^ g[0];
        auto poison = [&] {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            return z;
        };
        for (int r : {1, 2, 8, 9, 10, 11}) g[size_t(r)] = poison();
        for (size_t r = 0; r < 16; ++r) {
            for (size_t l = r < 6 ? 0 : 2; l < 4; ++l) y[r][l] = poison();
        }
        const uint64_t f = poison();
        cf = f & 1;
        zf = (f >> 1) & 1;
        sf = (f >> 2) & 1;
        of = (f >> 3) & 1;
        return true;
    }
    bool cond(int cc) const {
        switch (cc) {
            case 0x0: return of;
            case 0x1: return !of;
            case 0x2: return cf;
            case 0x3: return !cf;
            case 0x4: return zf;
            case 0x5: return !zf;
            case 0x6: return cf || zf;
            case 0x7: return !cf && !zf;
            case 0x8: return sf;
            case 0x9: return !sf;
            case 0xC: return sf != of;
            case 0xD: return sf == of;
            case 0xE: return zf || sf != of;
            case 0xF: return !zf && sf == of;
            default: return false;
        }
    }
    uint64_t addr(const MemOperand& m) const {
        uint64_t a = m.base >= 0 ? g[size_t(m.base)] : 0;
        if (m.index >= 0 && !m.vsib) a += g[size_t(m.index)] * uint64_t(m.scale);
        return a + uint64_t(m.disp);
    }
    uint64_t rr(int r, int w, bool rex) const {
        if (w == 8 && !rex && r >= 4 && r < 8) return (g[size_t(r - 4)] >> 8) & 0xFF;  // ah..bh
        return trunc_to(g[size_t(r)], w);
    }
    void wr(int r, int w, uint64_t v, bool rex) {
        if (w == 64) g[size_t(r)] = v;
        else if (w == 32) g[size_t(r)] = v & 0xFFFFFFFFull;
        else if (w == 16) g[size_t(r)] = (g[size_t(r)] & ~0xFFFFull) | (v & 0xFFFF);
        else if (!rex && r >= 4 && r < 8) g[size_t(r - 4)] = (g[size_t(r - 4)] & ~0xFF00ull) | ((v & 0xFF) << 8);
        else g[size_t(r)] = (g[size_t(r)] & ~0xFFull) | (v & 0xFF);
    }
    bool rm_val(const XInst& x, int w, uint64_t& v) {
        if (x.mem) return ld(addr(x.m), size_t(w / 8), v);
        v = rr(x.rm, w, x.rex);
        return true;
    }
    bool rm_put(const XInst& x, int w, uint64_t v) {
        if (x.mem) return st(addr(x.m), size_t(w / 8), trunc_to(v, w));
        wr(x.rm, w, v, x.rex);
        return true;
    }
    void logic_flags(uint64_t r, int w) {
        r = trunc_to(r, w);
        zf = r == 0;
        sf = (r >> (w - 1)) & 1u;
        cf = of = false;
    }
    uint64_t alu(int k, uint64_t a, uint64_t b, int w) {
        a = trunc_to(a, w);
        b = trunc_to(b, w);
        uint64_t r = 0;
        switch (k) {
            case 0: r = trunc_to(a + b, w); cf = r < a; of = (((a ^ r) & (b ^ r)) >> (w - 1)) & 1u; break;
            case 5: case 7: r = trunc_to(a - b, w); cf = a < b; of = (((a ^ b) & (a ^ r)) >> (w - 1)) & 1u; break;
            case 1: r = a | b; logic_flags(r, w); return r;
            case 4: r = a & b; logic_flags(r, w); return r;
            case 6: r = a ^ b; logic_flags(r, w); return r;
            default: fail("adc / sbb outside the emulated subset"); return 0;
        }
        zf = r == 0;
        sf = (r >> (w - 1)) & 1u;
        return r;
    }

    bool exec(const XInst& x) {
        cur_ = &x;
        if (x.vex) return exec_vex(x);
        const int w = x.opsize;
        if (x.two_byte) {
            const uint8_t o2 = x.op2;
            if (o2 == 0x1F) return true;  // nop
            if (o2 == 0xAF) {  // imul r, r/m
                uint64_t b = 0;
                if (!rm_val(x, w, b)) return false;
                const uint64_t a = rr(x.reg, w, x.rex);
                const uint64_t r = trunc_to(a * b, w);
                wr(x.reg, w, r, x.rex);
                cf = of = false;
                zf = r == 0;
                sf = (r >> (w - 1)) & 1u;
                return true;
            }
            if (o2 == 0xB6 || o2 == 0xB7 || o2 == 0xBE || o2 == 0xBF) {
                const int sw = (o2 & 1u) ? 16 : 8;
                uint64_t v = 0;
                if (x.mem) {
                    if (!ld(addr(x.m), size_t(sw / 8), v)) return false;
                } else {
                    v = rr(x.rm, sw, x.rex);
                }
                const uint64_t r = o2 >= 0xBE ? uint64_t(sext_from(v, sw)) : v;
                wr(x.reg, w, trunc_to(r, w), x.rex);
                return true;
            }
            if (o2 >= 0x40 && o2 <= 0x4F) {  // cmovcc
                uint64_t v = 0;
                if (!rm_val(x, w, v)) return false;
                if (cond(x.cc)) wr(x.reg, w, v, x.rex);
                else if (w == 32) wr(x.reg, 32, rr(x.reg, 32, x.rex), x.rex);
                return true;
            }
            if (o2 >= 0x90 && o2 <= 0x9F) return rm_put(x, 8, cond(x.cc) ? 1 : 0);
            if (x.f3 && (o2 == 0xB8 || o2 == 0xBC || o2 == 0xBD)) {  // popcnt / tzcnt / lzcnt r, r/m (tzcnt, lzcnt of 0 = w)
                uint64_t v = 0;
                if (!rm_val(x, w, v)) return false;
                v = trunc_to(v, w);
                const uint64_t r = o2 == 0xB8 ? uint64_t(std::popcount(v))
                                   : v == 0   ? uint64_t(w)
                                   : o2 == 0xBC ? uint64_t(std::countr_zero(v))
                                                : uint64_t(std::countl_zero(v) - (64 - w));
                wr(x.reg, w, r, x.rex);
                cf = o2 != 0xB8 && v == 0;
                zf = o2 == 0xB8 ? v == 0 : r == 0;
                sf = of = false;
                return true;
            }
            return fail(std::format("'{}' (0F {:02X}) outside the emulated subset", x.mnemonic, o2));
        }
        const uint8_t op = x.op;
        if (const int ak = alu_kind(x); ak >= 0) {
            uint64_t a = 0, b = 0;
            bool dst_rm = true, dst_rax = false;
            if (op < 0x40) {
                const unsigned form = op & 7u;
                if (form <= 1) {
                    if (!rm_val(x, w, a)) return false;
                    b = rr(x.reg, w, x.rex);
                } else if (form <= 3) {
                    a = rr(x.reg, w, x.rex);
                    if (!rm_val(x, w, b)) return false;
                    dst_rm = false;
                } else {
                    a = rr(0, w, x.rex);
                    b = uint64_t(x.imm);
                    dst_rm = false;
                    dst_rax = true;
                }
            } else {
                if (!rm_val(x, w, a)) return false;
                b = uint64_t(x.imm);
            }
            const uint64_t r = alu(ak, a, b, w);
            if (!err.empty()) return false;
            if (ak == 7) return true;
            if (dst_rax) wr(0, w, r, x.rex);
            else if (dst_rm) return rm_put(x, w, r);
            else wr(x.reg, w, r, x.rex);
            return true;
        }
        if (is_test(x)) {
            uint64_t a = 0, b = 0;
            if (op == 0xA8 || op == 0xA9) {
                a = rr(0, w, x.rex);
                b = uint64_t(x.imm);
            } else if (op == 0xF6 || op == 0xF7) {
                if (!rm_val(x, w, a)) return false;
                b = uint64_t(x.imm);
            } else {
                if (!rm_val(x, w, a)) return false;
                b = rr(x.reg, w, x.rex);
            }
            logic_flags(a & b, w);
            return true;
        }
        switch (op) {
            case 0x88: case 0x89: return rm_put(x, w, rr(x.reg, w, x.rex));
            case 0x8A: case 0x8B: {
                uint64_t v = 0;
                if (!rm_val(x, w, v)) return false;
                wr(x.reg, w, v, x.rex);
                return true;
            }
            case 0xC6: case 0xC7: return rm_put(x, w, uint64_t(x.imm));
            case 0x8D: wr(x.reg, w, addr(x.m), x.rex); return true;
            case 0x63: {
                uint64_t v = 0;
                if (!rm_val(x, 32, v)) return false;
                wr(x.reg, w, uint64_t(sext_from(v, 32)), x.rex);
                return true;
            }
            case 0x90: return true;
            case 0x98:
                if (x.W) g[0] = uint64_t(sext_from(g[0], 32));
                else g[0] = uint64_t(uint32_t(int32_t(int16_t(uint16_t(g[0])))));
                return true;
            case 0x99:
                if (x.W) g[2] = (g[0] >> 63) ? ~uint64_t(0) : 0;
                else g[2] = (g[0] & 0x80000000u) ? 0xFFFFFFFFull : 0;
                return true;
            case 0xC0: case 0xC1: case 0xD0: case 0xD1: case 0xD2: case 0xD3: {
                uint64_t a = 0;
                if (!rm_val(x, w, a)) return false;
                unsigned cnt = (op == 0xC0 || op == 0xC1) ? unsigned(x.imm) : (op == 0xD0 || op == 0xD1) ? 1u : unsigned(g[1]);
                cnt &= w == 64 ? 63u : 31u;
                if (cnt == 0) return true;
                uint64_t r = 0;
                if (x.digit == 4) {
                    r = trunc_to(a << cnt, w);
                    cf = (a >> (w - cnt)) & 1u;
                } else if (x.digit == 5) {
                    r = a >> cnt;
                    cf = (a >> (cnt - 1)) & 1u;
                } else if (x.digit == 7) {
                    r = trunc_to(uint64_t(sext_from(a, w) >> cnt), w);
                    cf = (a >> (cnt - 1)) & 1u;
                } else {
                    return fail("rotate outside the emulated subset");
                }
                zf = r == 0;
                sf = (r >> (w - 1)) & 1u;
                of = false;
                return rm_put(x, w, r);
            }
            case 0xF6: case 0xF7: {
                uint64_t a = 0;
                if (!rm_val(x, w, a)) return false;
                if (x.digit == 2) return rm_put(x, w, ~a);
                if (x.digit == 3) {
                    const uint64_t r = trunc_to(uint64_t(0) - a, w);
                    cf = a != 0;
                    zf = r == 0;
                    sf = (r >> (w - 1)) & 1u;
                    return rm_put(x, w, r);
                }
                if (x.digit == 6 || x.digit == 7) {
                    if (w != 64 && w != 32) return fail("8/16-bit div outside the emulated subset");
                    const uint64_t lo = trunc_to(g[0], w), hi = trunc_to(g[2], w), d = trunc_to(a, w);
                    if (d == 0) return fail(std::format("#DE: {} by zero", x.digit == 6 ? "div" : "idiv"));
                    uint64_t q = 0, r = 0;
                    if (x.digit == 6) {
                        if (w == 64) {
                            if (!udiv128(hi, lo, d, q, r)) return fail("#DE: div quotient overflow");
                        } else {
                            const uint64_t n = (hi << 32) | lo;
                            q = n / d;
                            r = n % d;
                            if (q > 0xFFFFFFFFull) return fail("#DE: div quotient overflow");
                        }
                    } else {
                        // signed: |n| / |d| on magnitudes, then signs; overflow iff the quotient leaves [-2^(w-1), 2^(w-1))
                        const bool nn = (hi >> (w - 1)) & 1u, dn = (d >> (w - 1)) & 1u;
                        uint64_t nh = hi, nl = lo;
                        if (w == 32) {
                            nl = (hi << 32) | lo;
                            nh = (hi >> 31) & 1u ? ~uint64_t(0) : 0;
                        }
                        if (nn) {  // negate the 128-bit dividend
                            nl = ~nl + 1;
                            nh = ~nh + (nl == 0 ? 1 : 0);
                        }
                        const uint64_t md = dn ? trunc_to(uint64_t(0) - d, w) : d;
                        uint64_t mq = 0, mr = 0;
                        if (!udiv128(nh, nl, md == 0 ? 1 : md, mq, mr)) return fail("#DE: idiv quotient overflow");
                        const uint64_t lim = uint64_t(1) << (w - 1);
                        const bool qneg = nn != dn;
                        if ((!qneg && mq >= lim) || (qneg && mq > lim)) return fail("#DE: idiv quotient overflow (INT_MIN / -1)");
                        q = qneg ? uint64_t(0) - mq : mq;
                        r = nn ? uint64_t(0) - mr : mr;
                    }
                    wr(0, w, trunc_to(q, w), true);
                    wr(2, w, trunc_to(r, w), true);
                    return true;
                }
                return fail("mul / imul (one operand) outside the emulated subset");
            }
            case 0xFE: case 0xFF: {
                if (x.digit > 1) return fail("indirect call / jmp / push r/m outside the emulated subset");
                uint64_t a = 0;
                if (!rm_val(x, w, a)) return false;
                const bool c = cf;
                const uint64_t r = alu(x.digit == 0 ? 0 : 5, a, 1, w);
                cf = c;
                return rm_put(x, w, r);
            }
            case 0x69: case 0x6B: {
                uint64_t a = 0;
                if (!rm_val(x, w, a)) return false;
                const uint64_t r = trunc_to(a * uint64_t(x.imm), w);
                wr(x.reg, w, r, x.rex);
                cf = of = false;
                zf = r == 0;
                sf = (r >> (w - 1)) & 1u;
                return true;
            }
            case 0x86: case 0x87: {
                uint64_t a = 0;
                if (!rm_val(x, w, a)) return false;
                const uint64_t b = rr(x.reg, w, x.rex);
                if (!rm_put(x, w, b)) return false;
                wr(x.reg, w, a, x.rex);
                return true;
            }
            default: break;
        }
        if (op >= 0x50 && op <= 0x57) {
            g[4] -= 8;
            return st(g[4], 8, g[size_t(x.embedded)]);
        }
        if (op >= 0x58 && op <= 0x5F) {
            uint64_t v = 0;
            if (!ld(g[4], 8, v)) return false;
            g[4] += 8;
            g[size_t(x.embedded)] = v;
            return true;
        }
        if (op >= 0xB0 && op <= 0xB7) {
            wr(x.embedded, 8, uint64_t(x.imm), x.rex);
            return true;
        }
        if (op >= 0xB8 && op <= 0xBF) {
            wr(x.embedded, x.W ? 64 : 32, uint64_t(x.imm), x.rex);
            return true;
        }
        if (op >= 0x91 && op <= 0x97) {
            const uint64_t a = rr(0, w, true), b = rr(x.embedded, w, true);
            wr(0, w, b, true);
            wr(x.embedded, w, a, true);
            return true;
        }
        return fail(std::format("'{}' (opcode {:02X}) outside the emulated subset", x.mnemonic, op));
    }

    // ---- VEX ----
    using Y = std::array<uint64_t, 4>;
    bool vld(const XInst& x, size_t bytes, Y& v) {
        v = Y{};
        if (!x.mem) {
            v = y[size_t(x.rm)];
            for (size_t q = (bytes + 7) / 8; q < 4; ++q) v[q] = 0;  // a 1..7-byte source keeps its whole low qword
            return true;
        }
        const uint64_t a = addr(x.m);
        for (size_t q = 0; q * 8 < bytes; ++q) {
            uint64_t t = 0;
            if (!ld(a + 8 * q, std::min<size_t>(8, bytes - 8 * q), t)) return false;
            v[q] = t;
        }
        return true;
    }
    bool vst(uint64_t a, const Y& v, size_t bytes) {
        for (size_t q = 0; q * 8 < bytes; ++q) {
            if (!st(a + 8 * q, std::min<size_t>(8, bytes - 8 * q), v[q])) return false;
        }
        return true;
    }
    void put(int r, Y v, bool L) {
        if (!L) v[2] = v[3] = 0;
        y[size_t(r)] = v;
    }
    static float f32(uint64_t q, int h) { return std::bit_cast<float>(uint32_t(q >> (32 * h))); }
    static uint64_t set32(uint64_t q, int h, float f) {
        const uint64_t b = std::bit_cast<uint32_t>(f);
        return h ? (q & 0xFFFFFFFFull) | (b << 32) : (q & ~0xFFFFFFFFull) | b;
    }

    bool exec_vex(const XInst& x) {
        const bool L = x.L;
        const size_t P = L ? 32 : 16;
        const int lanes = L ? 4 : 2;
        if (x.map == 1) {
            const uint8_t o = x.opc;
            if (o == 0x77) {
                if (L) return fail("vzeroall outside the emulated subset");
                for (auto& r : y) r[2] = r[3] = 0;
                return true;
            }
            const bool scalar = x.pp >= 2;
            if (o == 0x6F && (x.pp == 1 || x.pp == 2)) {  // vmovdqa / vmovdqu load or reg-reg
                if (x.pp == 1 && x.mem && (addr(x.m) % P) != 0) return fail("#GP: misaligned vmovdqa");
                Y v;
                if (!vld(x, P, v)) return false;
                put(x.reg, v, L);
                return true;
            }
            if (o == 0x74 && x.pp == 1) {  // vpcmpeqb
                Y b;
                if (!vld(x, P, b)) return false;
                const Y& a = y[size_t(x.vvvv)];
                Y r{};
                for (size_t q = 0; q < size_t(lanes); ++q) {
                    for (int k = 0; k < 64; k += 8) {
                        if (((a[q] ^ b[q]) >> k & 0xFF) == 0) r[q] |= uint64_t(0xFF) << k;
                    }
                }
                put(x.reg, r, L);
                return true;
            }
            if (o == 0xD7 && x.pp == 1 && !x.mem) {  // vpmovmskb r32, x/ymm
                const Y& s = y[size_t(x.rm)];
                uint64_t m = 0;
                for (size_t k = 0; k < P; ++k) m |= ((s[k / 8] >> (8 * (k % 8) + 7)) & 1u) << k;
                wr(x.reg, 32, m, true);
                return true;
            }
            if ((o == 0x10 || o == 0x28) && !scalar) {  // vmovups / vmovupd / vmovaps / vmovapd load or reg-reg
                if (o == 0x28 && x.mem && (addr(x.m) % P) != 0) return fail("#GP: misaligned vmovaps / vmovapd");
                Y v;
                if (!vld(x, P, v)) return false;
                put(x.reg, v, L);
                return true;
            }
            if ((o == 0x11 || o == 0x29) && !scalar) {
                if (x.mem) {
                    if (o == 0x29 && (addr(x.m) % P) != 0) return fail("#GP: misaligned vmovaps / vmovapd store");
                    return vst(addr(x.m), y[size_t(x.reg)], P);
                }
                put(x.rm, y[size_t(x.reg)], L);
                return true;
            }
            if ((o == 0x10 || o == 0x11) && scalar) {
                const size_t sw = x.pp == 3 ? 8 : 4;
                if (o == 0x10 && x.mem) {
                    uint64_t t = 0;
                    if (!ld(addr(x.m), sw, t)) return false;
                    put(x.reg, Y{t, 0, 0, 0}, false);
                    return true;
                }
                if (o == 0x11 && x.mem) return st(addr(x.m), sw, trunc_to(y[size_t(x.reg)][0], int(sw * 8)));
                const int dst = o == 0x10 ? x.reg : x.rm, src = o == 0x10 ? x.rm : x.reg;
                Y v = y[size_t(x.vvvv)];
                v[0] = sw == 8 ? y[size_t(src)][0] : (v[0] & ~0xFFFFFFFFull) | (y[size_t(src)][0] & 0xFFFFFFFFull);
                put(dst, v, false);
                return true;
            }
            if (o == 0x6E && x.pp == 1) {  // vmovd / vmovq xmm, r/m
                const int w = x.W ? 64 : 32;
                uint64_t v = 0;
                if (!rm_val(x, w, v)) return false;
                put(x.reg, Y{v, 0, 0, 0}, false);
                return true;
            }
            if (o == 0x7E && x.pp == 1) {  // vmovd / vmovq r/m, xmm
                const int w = x.W ? 64 : 32;
                return rm_put(x, w, trunc_to(y[size_t(x.reg)][0], w));
            }
            if ((o == 0x57 || o == 0xEF || o == 0x54 || o == 0xDB || o == 0x56 || o == 0xEB) && (x.pp <= 1)) {  // xor / and / or
                Y b;
                if (!vld(x, P, b)) return false;
                const Y& a = y[size_t(x.vvvv)];
                Y r{};
                for (int q = 0; q < 4; ++q) r[size_t(q)] = (o == 0x57 || o == 0xEF) ? a[size_t(q)] ^ b[size_t(q)] : (o == 0x54 || o == 0xDB) ? a[size_t(q)] & b[size_t(q)] : a[size_t(q)] | b[size_t(q)];
                put(x.reg, r, L);
                return true;
            }
            if (o == 0x58 || o == 0x59 || o == 0x5C || o == 0x5E) {  // add / mul / sub / div ps pd ss sd
                auto f = [&](double p, double q) { return o == 0x58 ? p + q : o == 0x59 ? p * q : o == 0x5C ? p - q : p / q; };
                auto ff = [&](float p, float q) { return o == 0x58 ? p + q : o == 0x59 ? p * q : o == 0x5C ? p - q : p / q; };
                Y b;
                if (!vld(x, x.pp == 3 ? 8 : x.pp == 2 ? 4 : P, b)) return false;
                Y a = y[size_t(x.vvvv)];
                if (x.pp == 3) {
                    a[0] = dbits(f(bitsd(a[0]), bitsd(b[0])));
                    put(x.reg, a, false);
                } else if (x.pp == 2) {
                    a[0] = set32(a[0], 0, ff(f32(a[0], 0), f32(b[0], 0)));
                    put(x.reg, a, false);
                } else if (x.pp == 1) {
                    Y r{};
                    for (int q = 0; q < lanes; ++q) r[size_t(q)] = dbits(f(bitsd(a[size_t(q)]), bitsd(b[size_t(q)])));
                    put(x.reg, r, L);
                } else {
                    Y r{};
                    for (int q = 0; q < lanes; ++q) {
                        r[size_t(q)] = set32(set32(0, 0, ff(f32(a[size_t(q)], 0), f32(b[size_t(q)], 0))), 1, ff(f32(a[size_t(q)], 1), f32(b[size_t(q)], 1)));
                    }
                    put(x.reg, r, L);
                }
                return true;
            }
            if (o == 0xC6 && x.pp == 1) {  // vshufpd
                Y b;
                if (!vld(x, P, b)) return false;
                const Y& a = y[size_t(x.vvvv)];
                Y r{};
                const int64_t im = x.imm;
                r[0] = a[size_t(im & 1)];
                r[1] = b[size_t((im >> 1) & 1)];
                if (L) {
                    r[2] = a[size_t(2 + ((im >> 2) & 1))];
                    r[3] = b[size_t(2 + ((im >> 3) & 1))];
                }
                put(x.reg, r, L);
                return true;
            }
            // Phase 2.4: vucomisd / vcomisd (flags only; unordered -> ZF = CF = 1), scalar vsqrtsd / vminsd / vmaxsd.
            if ((o == 0x2E || o == 0x2F) && x.pp == 1) {
                Y b;
                if (!vld(x, 8, b)) return false;
                const double p = bitsd(y[size_t(x.reg)][0]), q = bitsd(b[0]);
                const bool un = std::isnan(p) || std::isnan(q);
                zf = un || p == q;
                cf = un || p < q;
                sf = of = false;
                return true;
            }
            if ((o == 0x51 || o == 0x5D || o == 0x5F) && x.pp == 3) {
                Y b;
                if (!vld(x, 8, b)) return false;
                Y a = y[size_t(x.vvvv)];
                const double p = bitsd(a[0]), q = bitsd(b[0]);
                // vminsd / vmaxsd return the second (source) operand unless the strict comparison holds.
                a[0] = o == 0x51 ? dbits(std::sqrt(q)) : o == 0x5D ? (p < q ? a[0] : b[0]) : (p > q ? a[0] : b[0]);
                put(x.reg, a, false);
                return true;
            }
            return fail(std::format("VEX map1 '{}' (opc {:02X} pp {}) outside the emulated subset", x.mnemonic, o, x.pp));
        }
        if (x.map == 2) {
            const uint8_t o = x.opc;
            if ((o == 0x19 || o == 0x59) && x.pp == 1) {  // vbroadcastsd / vpbroadcastq
                Y s;
                if (!vld(x, 8, s)) return false;
                put(x.reg, Y{s[0], s[0], s[0], s[0]}, L);
                return true;
            }
            if ((o == 0x18 || o == 0x58) && x.pp == 1) {  // vbroadcastss / vpbroadcastd
                Y s;
                if (!vld(x, 4, s)) return false;
                const uint64_t d = (s[0] & 0xFFFFFFFFull) | ((s[0] & 0xFFFFFFFFull) << 32);
                put(x.reg, Y{d, d, d, d}, L);
                return true;
            }
            if (o == 0xF7 && x.pp != 0) {  // shlx (66) / sarx (F3) / shrx (F2) r, r/m, r: no flags
                const int w = x.W ? 64 : 32;
                uint64_t a = 0;
                if (!rm_val(x, w, a)) return false;
                const unsigned cnt = unsigned(g[size_t(x.vvvv)]) & unsigned(w - 1);
                wr(x.reg, w, x.pp == 1 ? trunc_to(a << cnt, w) : x.pp == 3 ? trunc_to(a, w) >> cnt : trunc_to(uint64_t(sext_from(a, w) >> cnt), w), true);
                return true;
            }
            if (o == 0x78 && x.pp == 1) {  // vpbroadcastb
                Y s;
                if (!vld(x, 1, s)) return false;
                const uint64_t d = (s[0] & 0xFF) * 0x0101010101010101ull;
                put(x.reg, Y{d, d, d, d}, L);
                return true;
            }
            if (o == 0x25 && x.pp == 1) {  // vpmovsxdq
                Y s;
                if (!vld(x, L ? 16 : 8, s)) return false;
                Y r{};
                for (int q = 0; q < lanes; ++q) r[size_t(q)] = uint64_t(sext_from(s[size_t(q / 2)] >> (32 * (q % 2)), 32));
                put(x.reg, r, L);
                return true;
            }
            if (o == 0x37 && x.pp == 1) {  // vpcmpgtq
                Y b;
                if (!vld(x, P, b)) return false;
                const Y& a = y[size_t(x.vvvv)];
                Y r{};
                for (int q = 0; q < lanes; ++q) r[size_t(q)] = int64_t(a[size_t(q)]) > int64_t(b[size_t(q)]) ? ~uint64_t(0) : 0;
                put(x.reg, r, L);
                return true;
            }
            if ((o == 0x2D || o == 0x2F) && x.pp == 1 && x.mem) {  // vmaskmovpd load / store: only active qword lanes touch memory
                const uint64_t a = addr(x.m);
                const Y m = y[size_t(x.vvvv)];
                if (o == 0x2D) {
                    Y r{};
                    for (int q = 0; q < lanes; ++q) {
                        if (!(m[size_t(q)] >> 63)) continue;
                        if (!ld(a + 8 * uint64_t(q), 8, r[size_t(q)])) return false;
                    }
                    put(x.reg, r, L);
                    return true;
                }
                for (int q = 0; q < lanes; ++q) {
                    if ((m[size_t(q)] >> 63) && !st(a + 8 * uint64_t(q), 8, y[size_t(x.reg)][size_t(q)])) return false;
                }
                return true;
            }
            if ((o == 0xB8 || o == 0xB9) && x.pp == 1) {  // vfmadd231 pd / ps / sd / ss: dst = a * b + dst, one rounding
                const bool sc = o == 0xB9;
                Y b;
                if (!vld(x, sc ? (x.W ? 8 : 4) : P, b)) return false;
                const Y& a = y[size_t(x.vvvv)];
                Y d = y[size_t(x.reg)];
                if (x.W) {
                    for (int q = 0; q < (sc ? 1 : lanes); ++q) d[size_t(q)] = dbits(std::fma(bitsd(a[size_t(q)]), bitsd(b[size_t(q)]), bitsd(d[size_t(q)])));
                } else {
                    for (int q = 0; q < (sc ? 1 : lanes); ++q) {
                        for (int h = 0; h < (sc ? 1 : 2); ++h) d[size_t(q)] = set32(d[size_t(q)], h, std::fma(f32(a[size_t(q)], h), f32(b[size_t(q)], h), f32(d[size_t(q)], h)));
                    }
                }
                put(x.reg, d, sc ? false : L);
                return true;
            }
            return fail(std::format("VEX map2 '{}' (opc {:02X}) outside the emulated subset", x.mnemonic, o));
        }
        if (x.map == 3 && x.opc == 0x19 && x.pp == 1) {  // vextractf128 xmm/m128, ymm, imm8
            const Y& s = y[size_t(x.reg)];
            const size_t hi = size_t(x.imm & 1) * 2;
            const Y r{s[hi], s[hi + 1], 0, 0};
            if (x.mem) return vst(addr(x.m), r, 16);
            put(x.rm, r, false);
            return true;
        }
        if (x.map == 3 && x.opc == 0x18 && x.pp == 1) {  // vinsertf128
            Y s;
            if (!vld(x, 16, s)) return false;
            Y r = y[size_t(x.vvvv)];
            const size_t hi = size_t(x.imm & 1) * 2;
            r[hi] = s[0];
            r[hi + 1] = s[1];
            put(x.reg, r, true);
            return true;
        }
        return fail(std::format("VEX map{} '{}' outside the emulated subset", x.map, x.mnemonic));
    }
};


// =====================================================================================
// Spans, corpus and the differential machine-code binding
// =====================================================================================
struct SpanView {
    std::string name;
    size_t offset = 0, size = 0;
    std::span<const XInst> X;
};
inline std::vector<SpanView> span_views(const UnitModel& M, std::span<const XInst> X0) {
    const std::vector<XInst>* all = M.xall;
    std::span<const XInst> A = all ? std::span<const XInst>(*all) : X0;
    std::vector<SpanView> out;
    if (M.spans.empty()) {
        out.push_back(SpanView{"entry", 0, A.empty() ? 0 : A.back().offset + A.back().length, A});
        return out;
    }
    for (const FunctionSpan& sp : M.spans) {
        size_t b = 0;
        while (b < A.size() && A[b].offset < sp.offset) ++b;
        size_t e = b;
        while (e < A.size() && A[e].offset < uint64_t(sp.offset) + sp.size) ++e;
        out.push_back(SpanView{sp.name, sp.offset, sp.size, A.subspan(b, e - b)});
    }
    return out;
}

struct Rng {
    uint64_t s;
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    uint64_t below(uint64_t n) { return n ? next() % n : 0; }
};

inline uint64_t special_int(Rng& g, int bits, bool sgn) {
    static constexpr uint64_t k64[] = {0, 1, 2, 3, 4, 5, ~uint64_t(0), ~uint64_t(0) - 1, uint64_t(1) << 63, (uint64_t(1) << 63) - 1,
                                       (uint64_t(1) << 63) + 1, 7, 16, 0x100000000ull};
    const uint64_t pick = g.below(std::size(k64) + 3);
    uint64_t v = pick < std::size(k64) ? k64[pick] : g.next();
    if (bits < 64) {
        if (pick == 8) v = uint64_t(1) << (bits - 1);
        if (pick == 9) v = (uint64_t(1) << (bits - 1)) - 1;
        v = trunc_to(v, bits);
    }
    (void)sgn;
    return v;
}
inline uint64_t small_int(Rng& g) { return g.below(8); }
inline double rand_f64(Rng& g) {
    const uint64_t r = g.next();
    switch (r % 8) {
        case 0: return 0.0;
        case 1: return -0.0;
        case 2: return double(int64_t(r >> 40) % 64) * 0.125;
        default: return (double((r >> 11) & ((uint64_t(1) << 40) - 1)) / double(uint64_t(1) << 40) - 0.5) * 16.0;
    }
}

inline std::optional<uint64_t> eval_extent(const UnitModel& M, std::string_view size_expr, uint64_t n) {
    auto ex = parse_ex(size_expr);
    if (!ex) return std::nullopt;
    IntEnv env;
    env[M.trip_name()] = int64_t(n);
    auto v = eval_int(*ex, env);
    if (!v || *v < 0) return std::nullopt;
    return uint64_t(*v);
}

// A literal extent (region_mut<u8, 4097>) does not grow with the corpus dimensions, so it may exceed their allocation
// limit; past kCorpusElems elements it trades corpus repetitions for region size (corpus_reps), keeping the work bounded.
inline constexpr uint64_t kCorpusElems = 4096, kMaxLiteralElems = uint64_t(1) << 16;
inline uint64_t max_corpus_elems(const Param& p) { return parse_lit(p.size_expr) ? kMaxLiteralElems : kCorpusElems; }
inline int corpus_reps(const UnitModel& M, int reps, int floor) {
    uint64_t scale = 1;
    for (const Param& p : M.params) {
        if (const auto k = p.region ? parse_lit(p.size_expr) : std::nullopt) {
            scale = std::max(scale, (std::min(*k, kMaxLiteralElems) + kCorpusElems - 1) / kCorpusElems);
        }
    }
    return std::min(reps, std::max(floor, int(uint64_t(reps) / scale)));
}

// Fills a region's bytes: mode 0 random bits, 1 small values, 2 ascending (with duplicates), 3 specials.
inline void fill_region(const UnitModel& M, RegionBuf& r, uint64_t count, int mode, Rng& g) {
    r.bytes.assign(size_t(count * r.es), 0);
    const StructDecl* sd = M.types.find_struct(r.elem);
    uint64_t asc = g.below(4);
    for (uint64_t i = 0; i < count; ++i) {
        uint8_t* p = r.bytes.data() + i * r.es;
        auto put_field = [&](const std::string& ty, size_t off, size_t sz) {
            uint64_t v = 0;
            if (ty == "f64") {
                v = dbits(rand_f64(g));
            } else if (ty == "f32") {
                v = std::bit_cast<uint32_t>(float(rand_f64(g)));
            } else {
                const int bits = int_bits(ty) ? int_bits(ty) : int(sz * 8);
                switch (mode) {
                    case 0: v = g.next(); break;
                    case 1: v = small_int(g); break;
                    case 2:
                        asc += g.below(3);
                        v = asc;
                        break;
                    default: v = special_int(g, bits, is_signed_t(ty)); break;
                }
                v = trunc_to(v, bits);
            }
            std::memcpy(p + off, &v, std::min<size_t>(sz, 8));
        };
        if (sd) {
            for (const StructField& f : sd->fields) put_field(f.type_name, f.offset, f.size);
        } else {
            put_field(r.elem, 0, r.es);
        }
    }
}

struct DiffStats {
    uint64_t runs = 0, emu_steps = 0, calls = 0, ir_steps = 0, oracle_checks = 0, de_paths = 0, nonzero_regions = 0;
    // Phase 2.4: reference-host runs (gate calls, polls, failing operations, tripped watchdog runs, worst latency)
    uint64_t gate_calls = 0, polls = 0, cap_fails = 0, trips = 0, trip_latency_max = 0, stdout_bytes = 0;
    std::array<uint64_t, 8> ok_by_op{}, fail_by_op{};
};

// Phase 2.4: u64 parameters a capability unit uses as a region extent (cap_fs_checksum: PathLen) or as a wave.while
// step budget (watchdog_converge_f64: max_iter). The differential corpus draws them small (an extent must be allocated,
// a budget must end); every other parameter keeps the Phase 2.2 corpus.
struct CapParamRoles {
    std::vector<bool> extent, budget;
};
inline CapParamRoles cap_param_roles(const UnitModel& M) {
    CapParamRoles r{std::vector<bool>(M.params.size(), false), std::vector<bool>(M.params.size(), false)};
    if (!M.phase24()) return r;
    for (size_t pi = 0; pi < M.params.size(); ++pi) {
        const Param& p = M.params[pi];
        if (p.region || !p.u64 || int(pi) == M.trip) continue;
        for (const Param& q : M.params) r.extent[pi] = r.extent[pi] || (q.region && trim(q.size_expr) == p.name);
        walk(M.wave->body, [&](const Stmt& s, size_t) {
            if (s.head.starts_with("proof.terminates(") && s.head.find("max_steps = " + p.name + ")") != std::string::npos) r.budget[pi] = true;
        });
    }
    return r;
}

// The lower-bound search contract (sorted_ascending(A) implies ...) instantiated with this unit's names.
struct SearchContract {
    int region = -1, key = -1;
    bool present = false;
};
inline std::string norm_ws(std::string_view s) {
    std::string o;
    bool sp = false;
    for (char c : s) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            sp = true;
            continue;
        }
        if (sp && !o.empty()) o.push_back(' ');
        sp = false;
        o.push_back(c);
    }
    return o;
}
inline SearchContract search_contract(const UnitModel& M, TierReport& R) {
    SearchContract C;
    for (const std::string& e : M.ensures) {
        if (e.find("sorted_ascending(") == std::string::npos) continue;
        C.present = true;
        for (size_t ri = 0; ri < M.params.size(); ++ri) {
            const Param& A = M.params[ri];
            if (!A.region || A.elem != "u64" || A.mut) continue;
            for (size_t ki = 0; ki < M.params.size(); ++ki) {
                const Param& K = M.params[ki];
                if (K.region || K.type != "u64" || int(ki) == M.trip) continue;
                const std::string n = A.size_expr, a = A.name, k = K.name;
                const std::string want = std::format(
                    "sorted_ascending({0}) implies ((result < {1} and {0}[result] == {2} and forall(i in 0..result: {0}[i] < {2})) or "
                    "(result == 18446744073709551615 and forall(i in 0..{1}: {0}[i] != {2})))",
                    a, n, k);
                if (norm_ws(e) == norm_ws(want)) {
                    C.region = int(ri);
                    C.key = int(ki);
                }
            }
        }
        if (C.region < 0) {
            fail(R, "tier1.p22_contract", "@axiom ensures",
                 std::format("'{}' is not the lower-bound search contract over a read-only region<u64,N> and a u64 key", e));
        }
    }
    return C;
}

// Differential binding: every run executes the TCB listing on the concrete emulator and the @wave semantics on the
// independent interpreter; results, region_mut bytes and the Win64 non-volatile state must agree bit-exactly.
inline void differential(const UnitModel& M, std::span<const XInst> X0, TierReport& R, DiffStats& S, const SearchContract& SC) {
    const std::vector<XInst>* all = M.xall;
    std::span<const XInst> A = all ? std::span<const XInst>(*all) : X0;
    if (M.params.size() > abi::kKernelCtxMaxArgs) {
        fail(R, "tier1.p22_mc_binding", "@wave", "more parameters than the KernelCtx argument block holds");
        return;
    }
    if (M.trip < 0 && !M.const_extents()) {
        fail(R, "tier1.p22_mc_binding", "@wave", "no u64 trip-count parameter");
        return;
    }
    const bool f64ret = M.ret_type == "f64";
    const int rbits = int_bits(M.ret_type);
    const bool void_ret = M.ret_type == "void";  // no result: rax is unspecified at ret, the effects alone are compared
    if (!f64ret && rbits == 0 && !void_ret) {
        fail(R, "tier1.p22_mc_binding", "@axiom", std::format("result type '{}' outside the differential subset", M.ret_type));
        return;
    }
    static constexpr uint64_t kNs[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 31, 33, 64, 100};
    constexpr uint64_t kSentinel = 0x0000'7FFE'DEAD'0000ull;
    constexpr uint64_t kStackBase = 0x7000'0000ull, kCtxBase = 0x6000'0000ull, kRoBase = 0x5000'0000ull;
    constexpr size_t kStackBytes = 0x4000;
    Rng g{0x9E3779B97F4A7C15ull ^ uint64_t(std::hash<std::string>{}(M.unit))};
    size_t failures = 0;
    // N = 1 edge enumeration: every integer field / element of a one-element region and every integer scalar is a
    // digit over 8 edge values (0, 1, -1 / max, 2, -2, INT_MIN, INT_MAX, ...): all combinations up to 4096.
    struct Slot {
        int pi = -1;
        size_t off = 0, size = 0;
        std::string ty;
    };
    auto edge = [](const std::string& ty, size_t size, uint64_t d) -> uint64_t {
        const int bits = int_bits(ty) ? int_bits(ty) : int(size * 8);
        const uint64_t mn = uint64_t(1) << (bits - 1);
        static constexpr int64_t ks[] = {0, 1, -1, 2, -2, 0, 0, 7};
        uint64_t v = d == 5 ? mn : d == 6 ? mn - 1 : uint64_t(ks[d]);
        if (!is_signed_t(ty) && d == 4) v = 3;
        return trunc_to(v, bits);
    };
    const CapParamRoles roles = cap_param_roles(M);
    const bool p24 = M.phase24();
    std::vector<Slot> slots;
    for (size_t pi = 0; pi < M.params.size(); ++pi) {
        const Param& p = M.params[pi];
        if (!p.region) {
            if (int(pi) != M.trip && !p.fp() && int_bits(p.type) && !roles.extent[pi] && !roles.budget[pi]) slots.push_back(Slot{int(pi), 0, 8, p.type});
            continue;
        }
        auto cnt = eval_extent(M, p.size_expr, 1);
        if (!cnt || *cnt != 1) continue;
        if (const StructDecl* sd = M.types.find_struct(p.elem)) {
            for (const StructField& f : sd->fields) {
                if (int_bits(f.type_name)) slots.push_back(Slot{int(pi), f.offset, f.size, f.type_name});
            }
        } else if (int_bits(p.elem)) {
            slots.push_back(Slot{int(pi), 0, p.elem_bytes, p.elem});
        }
    }
    uint64_t combos = 1;
    for (size_t k = 0; k < slots.size() && combos <= 4096; ++k) combos *= 8;
    const int enum_reps = corpus_reps(M, slots.empty() ? 256 : int(std::clamp<uint64_t>(combos, 64, 4096)), 16);
    const bool exhaustive = combos <= uint64_t(enum_reps);
    uint64_t enum_runs = 0;
    for (uint64_t n : kNs) {
        const int reps = n == 1 ? enum_reps : corpus_reps(M, n <= 9 ? 40 : 16, 4);
        for (int rep = 0; rep < reps && failures < 3; ++rep) {
            const int mode = rep % 4;
            // ---- inputs --------------------------------------------------------------------------------
            std::vector<RegionBuf> regs;
            std::vector<uint64_t> argv(M.params.size(), 0);
            std::vector<int> region_of(M.params.size(), -1);
            bool ok = true;
            for (size_t pi = 0; pi < M.params.size(); ++pi) {  // Phase 2.4: small extent / budget parameters first
                if (roles.extent[pi]) argv[pi] = rep % 7 == 6 ? 0 : g.below(24);
                if (roles.budget[pi]) argv[pi] = rep % 5 == 4 ? special_int(g, 64, false) : g.below(20);
            }
            for (size_t pi = 0; pi < M.params.size() && ok; ++pi) {
                const Param& p = M.params[pi];
                if (!p.region) continue;
                std::optional<uint64_t> cnt = eval_extent(M, p.size_expr, n);
                if (const int xi = M.param_index(trim(p.size_expr)); xi >= 0 && roles.extent[size_t(xi)]) cnt = argv[size_t(xi)];
                if (!cnt) {
                    fail(R, "tier1.p22_mc_binding", p.name, std::format("region extent '{}' is not evaluable at N = {}", p.size_expr, n));
                    return;
                }
                if (*cnt > max_corpus_elems(p)) {
                    fail(R, "tier1.p22_mc_binding", p.name, std::format("region extent '{}' is {} elements at N = {}: the differential corpus covers at most {}",
                                                                        p.size_expr, *cnt, n, max_corpus_elems(p)));
                    return;
                }
                RegionBuf rb;
                rb.name = p.name;
                rb.es = p.elem_bytes;
                rb.mut = p.mut;
                rb.elem = p.elem;
                fill_region(M, rb, *cnt, SC.region == int(pi) ? (rep % 2 ? 2 : mode) : mode, g);
                if (p24 && !p.mut && rb.es == 1 && rep % 2 == 0) {  // Phase 2.4: plausible sandbox paths / text on even runs
                    static constexpr std::string_view kPathChars = "abcdefghijklmnopqrstuvwxyz0123456789_.-/";
                    for (uint8_t& c : rb.bytes) c = uint8_t(kPathChars[size_t(g.below(rep % 4 == 0 ? 36 : kPathChars.size()))]);
                }
                region_of[pi] = int(regs.size());
                regs.push_back(std::move(rb));
            }
            for (size_t pi = 0; pi < M.params.size(); ++pi) {
                const Param& p = M.params[pi];
                if (p.region || roles.extent[pi] || roles.budget[pi]) continue;
                if (int(pi) == M.trip) {
                    argv[pi] = n;
                    continue;
                }
                if (p.f64) {
                    argv[pi] = dbits(rand_f64(g));
                    continue;
                }
                const int bits = int_bits(p.type) ? int_bits(p.type) : 64;
                uint64_t v = special_int(g, bits, is_signed_t(p.type));
                if (rep % 3 == 1) {  // a key drawn from (or next to) the data
                    for (const RegionBuf& rb : regs) {
                        if (rb.bytes.size() >= 8 && rb.es == 8) {
                            uint64_t e = 0;
                            std::memcpy(&e, rb.bytes.data() + 8 * g.below(rb.bytes.size() / 8), 8);
                            v = e + uint64_t(int64_t(g.below(3)) - 1);
                            break;
                        }
                    }
                }
                argv[pi] = trunc_to(v, bits);
            }
            if (n == 1 && !slots.empty()) {
                uint64_t code = exhaustive ? uint64_t(rep) : g.next();
                for (const Slot& sl : slots) {
                    const uint64_t v = edge(sl.ty, sl.size, code % 8);
                    code /= 8;
                    if (region_of[size_t(sl.pi)] >= 0) {
                        RegionBuf& rb = regs[size_t(region_of[size_t(sl.pi)])];
                        if (sl.off + sl.size <= rb.bytes.size()) std::memcpy(rb.bytes.data() + sl.off, &v, sl.size);
                    } else {
                        argv[size_t(sl.pi)] = v;
                    }
                }
                ++enum_runs;
            }
            const bool sorted_run = SC.region >= 0 && region_of[size_t(SC.region)] >= 0 && rep % 2 == 1;
            // ---- Phase 2.4: two identical reference hosts (one per side) --------------------------------
            std::optional<CapHost> host_ir, host_mc;
            if (p24) {
                CapHost h(g.next(), M.ir_caps);
                if (M.n_polls && rep % 3 != 0) h.trip_after = rep % 3 == 1 ? g.below(8) : g.below(512);
                if (M.n_polls && h.trip_after == UINT64_MAX && std::ranges::any_of(roles.budget, [](bool b) { return b; })) {
                    h.trip_after = 1u << 10;  // a huge step budget: the watchdog ends the run (both sides alike)
                }
                if (rep % 9 == 8) h.max_ops = g.below(3);
                if (rep % 11 == 10) h.max_bytes = g.below(24);
                host_ir.emplace(h);
                host_mc.emplace(h);
            }
            // ---- reference: the IR interpreter ---------------------------------------------------------
            std::vector<RegionBuf> iregs = regs;
            IrInterp I(M, iregs);
            if (host_ir) I.host = &*host_ir;
            std::vector<IVal> iargs;
            for (size_t pi = 0; pi < M.params.size(); ++pi) {
                IVal v;
                if (region_of[pi] >= 0) {
                    v.k = IVal::Region;
                    v.region = region_of[pi];
                } else {
                    v.k = M.params[pi].f64 ? IVal::F64 : IVal::Int;
                    v.u = argv[pi];
                }
                iargs.push_back(v);
            }
            auto iret = I.run_unit(iargs);
            S.ir_steps += I.steps;
            if (!iret) {
                fail(R, "tier1.p22_interp", "@wave", std::format("N = {} run {}: {}", n, rep, I.err));
                ++failures;
                continue;
            }
            // ---- the machine code on the emulator -------------------------------------------------------
            Emu E;
            Emu::Seg st{"stack", kStackBase, std::vector<uint8_t>(kStackBytes, 0xCC), true, -1};
            Emu::Seg ctx{"ctx", kCtxBase, std::vector<uint8_t>(sizeof(abi::KernelCtx), 0), false, -1};
            Emu::Seg ro{"rodata", kRoBase, std::vector<uint8_t>(sizeof(abi::kRodata)), false, -1};
            std::memcpy(ro.b.data(), &abi::kRodata, sizeof(abi::kRodata));
            std::vector<uint64_t> base(regs.size(), 0);
            for (size_t k = 0; k < regs.size(); ++k) base[k] = 0x1'0000'0000ull * (k + 1);  // disjoint from stack / ctx / rodata
            const uint64_t robase = kRoBase;
            std::memcpy(ctx.b.data(), &robase, 8);
            for (size_t pi = 0; pi < M.params.size(); ++pi) {
                const uint64_t v = region_of[pi] >= 0 ? base[size_t(region_of[pi])] : argv[pi];
                std::memcpy(ctx.b.data() + abi::kCtxArgOffset + 8 * pi, &v, 8);
            }
            E.segs.push_back(std::move(st));
            E.segs.push_back(std::move(ctx));
            E.segs.push_back(std::move(ro));
            for (size_t k = 0; k < regs.size(); ++k) E.segs.push_back(Emu::Seg{regs[k].name, base[k], regs[k].bytes, regs[k].mut, int(k)});
            if (host_mc) {  // Phase 2.4: the gate runs on the host; KernelCtx::watchdog_flag -> a read-only flag word
                constexpr uint64_t kWdBase = 0x4000'0000ull;
                E.host = &*host_mc;
                E.gate = M.cap_gate ? int64_t(M.cap_gate_off) : -1;
                E.ctx_addr = kCtxBase;
                E.wd_addr = kWdBase;
                E.segs.push_back(Emu::Seg{"watchdog_flag", kWdBase, std::vector<uint8_t>(8, 0), false, -1});
                std::memcpy(E.segs[1].b.data() + abi::kCtxWatchdogFlagOffset, &kWdBase, 8);
                E.segs[1].w = M.cap_gate;  // KernelCtx stays read-only for the unit, except cap_args (checked by Tiers 2 / 3)
            }
            for (int r = 0; r < 16; ++r) E.g[size_t(r)] = 0x5A5A'0000'0000'0000ull ^ (uint64_t(r) * 0x0101'0101'0101ull) ^ g.next();
            for (auto& y : E.y) {
                for (auto& q : y) q = g.next();
            }
            for (const auto& [name, reg] : M.reg_in) {
                const int pi = M.param_index(name);
                if (pi >= 0) E.g[reg] = region_of[size_t(pi)] >= 0 ? base[size_t(region_of[size_t(pi)])] : argv[size_t(pi)];
                else if (name == "ctx") E.g[reg] = kCtxBase;
                else if (name == "rodata") E.g[reg] = kRoBase;
            }
            const uint64_t rsp0 = kStackBase + kStackBytes - 64 - 8;  // == 8 (mod 16): just after a call
            E.g[4] = rsp0;
            std::memcpy(E.segs[0].b.data() + (rsp0 - kStackBase), &kSentinel, 8);
            const auto g0 = E.g;
            const auto y0 = E.y;
            if (!E.run(A, kSentinel, 20'000'000)) {
                fail(R, "tier1.p22_mc_binding", "machine code", std::format("N = {} run {}: {}", n, rep, E.err));
                ++failures;
                continue;
            }
            S.emu_steps += E.steps;
            S.calls += E.calls;
            ++S.runs;
            // ---- agreement ------------------------------------------------------------------------------
            std::string why;
            const uint64_t mret = f64ret ? E.y[0][0] : trunc_to(E.g[0], rbits);
            const uint64_t iref = f64ret ? iret->u : trunc_to(iret->u, rbits);
            if (!void_ret && mret != iref) why = std::format("result 0x{:x} != @wave semantics 0x{:x}", mret, iref);
            for (size_t k = 0; k < regs.size() && why.empty(); ++k) {
                const auto& mb = E.segs[3 + k].b;
                if (mb != iregs[k].bytes) {
                    size_t d = 0;
                    while (d < mb.size() && mb[d] == iregs[k].bytes[d]) ++d;
                    why = std::format("{} differs from the @wave semantics at byte {}", regs[k].name, d);
                }
                if (regs[k].mut && mb != regs[k].bytes) ++S.nonzero_regions;
            }
            if (why.empty() && E.g[4] != rsp0 + 8) why = std::format("rsp after ret is entry{:+}", int64_t(E.g[4] - rsp0));
            if (host_ir && why.empty()) {  // Phase 2.4: the same host interaction on both sides
                const CapHost &hi = *host_ir, &hm = *host_mc;
                if (hi.trace != hm.trace) {
                    size_t d = 0;
                    while (d < hi.trace.size() && d < hm.trace.size() && hi.trace[d] == hm.trace[d]) ++d;
                    why = std::format("capability operation {} differs from the @wave semantics: machine '{}' vs @wave '{}'", d,
                                      d < hm.trace.size() ? hm.trace[d] : std::string("<none>"), d < hi.trace.size() ? hi.trace[d] : std::string("<none>"));
                } else if (hi.out != hm.out) {
                    why = "captured stdout differs from the @wave semantics";
                } else if (hi.polls != hm.polls) {
                    why = std::format("{} cap.watchdog_poll() reads of the machine code != {} @wave polls", hm.polls, hi.polls);
                }
                const auto& ctxb = E.segs[1].b;
                for (size_t k = 0; k < ctxb.size() && why.empty(); ++k) {
                    const bool cap_args = k >= size_t(abi::kCtxCapArgsOffset) && k < size_t(abi::kCtxCapArgsOffset) + 32;
                    uint8_t want = 0;
                    if (k < 8) want = uint8_t(robase >> (8 * k));
                    else if (k >= size_t(abi::kCtxArgOffset) && k < size_t(abi::kCtxArgOffset) + 8 * M.params.size()) {
                        const size_t pi = (k - size_t(abi::kCtxArgOffset)) / 8;
                        const uint64_t v = region_of[pi] >= 0 ? base[size_t(region_of[pi])] : argv[pi];
                        want = uint8_t(v >> (8 * ((k - size_t(abi::kCtxArgOffset)) % 8)));
                    } else if (k >= size_t(abi::kCtxWatchdogFlagOffset) && k < size_t(abi::kCtxWatchdogFlagOffset) + 8) {
                        want = uint8_t(uint64_t(0x4000'0000ull) >> (8 * (k - size_t(abi::kCtxWatchdogFlagOffset))));
                    }
                    if (!cap_args && ctxb[k] != want) why = std::format("KernelCtx byte {} modified (only cap_args[0..3] at +80..+111 is writable)", k);
                }
                if (why.empty()) {
                    S.gate_calls += E.gate_calls;
                    S.polls += hm.polls;
                    S.cap_fails += hm.fails;
                    S.stdout_bytes += hm.out.size();
                    for (size_t k = 0; k < 8; ++k) {
                        S.ok_by_op[k] += hm.ok_by_op[k];
                        S.fail_by_op[k] += hm.fail_by_op[k];
                    }
                    if (E.trip_step) {
                        ++S.trips;
                        S.trip_latency_max = std::max(S.trip_latency_max, E.steps - E.trip_step);
                    }
                }
            }
            for (int r : {3, 5, 6, 7, 12, 13, 14, 15}) {
                if (why.empty() && E.g[size_t(r)] != g0[size_t(r)]) why = std::format("non-volatile {} not restored", reg_name(r));
            }
            for (int r = 6; r < 16 && why.empty(); ++r) {
                if (E.y[size_t(r)][0] != y0[size_t(r)][0] || E.y[size_t(r)][1] != y0[size_t(r)][1]) why = std::format("non-volatile xmm{} not restored", r);
            }
            if (why.empty() && sorted_run) {  // the contract itself, evaluated on sorted inputs
                const RegionBuf& rb = regs[size_t(region_of[size_t(SC.region)])];
                const uint64_t key = argv[size_t(SC.key)];
                const uint64_t cnt = rb.bytes.size() / 8;
                auto at8 = [&](uint64_t i) {
                    uint64_t v = 0;
                    std::memcpy(&v, rb.bytes.data() + 8 * i, 8);
                    return v;
                };
                bool sorted = true;
                for (uint64_t i = 1; i < cnt; ++i) sorted = sorted && at8(i - 1) <= at8(i);
                if (sorted) {
                    const uint64_t res = iret->u;
                    bool holds = false;
                    if (res < cnt && at8(res) == key) {
                        holds = true;
                        for (uint64_t i = 0; i < res; ++i) holds = holds && at8(i) < key;
                    } else if (res == ~uint64_t(0)) {
                        holds = true;
                        for (uint64_t i = 0; i < cnt; ++i) holds = holds && at8(i) != key;
                    }
                    ++S.oracle_checks;
                    if (!holds) why = std::format("@wave result {} violates the search contract (key {}, N = {})", res, key, cnt);
                }
            }
            if (!why.empty()) {
                fail(R, "tier1.p22_mc_binding", "machine code", std::format("N = {} run {}: {}", n, rep, why));
                ++failures;
            }
        }
    }
    if (!failures) {
        R.proofs.push_back(std::format("differential machine binding: {} corpus runs (N in 0..100, special / small / ascending / random data, "
                                       "every span through {} direct calls), {} emulated instructions == @wave semantics bit-exactly "
                                       "({}region_mut bytes, rsp, rbx/rbp/rsi/rdi/r12..r15, xmm6..xmm15); N = 1 edge enumeration: "
                                       "{} runs over {} integer slots{}{}",
                                       S.runs, S.calls, S.emu_steps, void_ret ? "" : "result, ", enum_runs, slots.size(), exhaustive ? " (exhaustive)" : " (sampled)",
                                       S.oracle_checks ? std::format("; search contract evaluated on {} sorted runs", S.oracle_checks) : ""));
        ++R.obligations;
        if (p24) {
            std::string ops;
            for (uint32_t op = kCapOpMin; op <= kCapOpMax; ++op) {
                if (S.ok_by_op[op] + S.fail_by_op[op]) ops += std::format(" {}={}ok/{}fail", cap_op_name(op), S.ok_by_op[op], S.fail_by_op[op]);
            }
            R.proofs.push_back(std::format("Phase 2.4 reference-host binding: {} `call __jot_cap_gate` executed atomically on a deterministic host "
                                           "(rsp 16-byte aligned, 48 B gate frame on the stack, rdx == &KernelCtx, args from cap_args) and "
                                           "{} cap.watchdog_poll() flag loads; operation trace (op id, region+offset, length, result), {} B of "
                                           "captured stdout and the poll count == @wave semantics on every run; KernelCtx untouched outside "
                                           "cap_args;{} ({} failing operations: permission / bounds / quota / sandbox / io); {} watchdog-tripped "
                                           "runs, worst cancellation latency {} instructions after the first tripped poll",
                                           S.gate_calls, S.polls, S.stdout_bytes, ops.empty() ? std::string(" no I/O operation") : ops, S.cap_fails,
                                           S.trips, S.trip_latency_max));
            ++R.obligations;
        }
    }
}

// =====================================================================================
// Tier 1: structural well-formedness of every Phase 2.2 construct
// =====================================================================================
struct WfCounts {
    size_t whiles = 0, ifs = 0, switches = 0, cases = 0, checked = 0, calls = 0;
    std::vector<uint64_t> max_steps;  // per wave.while in traversal order (entry @wave first, then @fn bodies)
    std::set<int64_t> case_lits;
};

inline const Stmt* last_stmt(const std::vector<Stmt>& b) { return b.empty() ? nullptr : &b.back(); }
inline size_t yield_arity(const std::vector<Stmt>& b) {
    const Stmt* l = last_stmt(b);
    if (!l) return SIZE_MAX;
    auto c = parse_call(l->head);
    return c && c->name == "wave.yield" ? c->args.size() : SIZE_MAX;
}

// An SSA definition, or a standalone `call.direct(fn, args...)` statement (a void helper call, typed "void").
inline std::optional<Def> call_or_def(std::string_view head) {
    if (auto d = parse_def(head)) return d;
    if (!trim(head).starts_with("call.direct(")) return std::nullopt;
    auto c = parse_call(head);
    if (!c || c->name != "call.direct") return std::nullopt;
    Def d;
    d.type = "void";
    d.rhs = std::string(trim(head));
    d.op = "call.direct";
    d.args = c->args;
    return d;
}

// Inclusive req proof.size(P <= B) / (P < B) upper bound of an @axiom parameter (nullopt: unbounded).
inline std::optional<uint64_t> size_bound_of(const UnitModel& M, std::string_view p) {
    std::optional<uint64_t> best;
    for (const std::string& q : M.size_reqs) {
        const size_t lt = q.find('<');
        if (lt == std::string::npos || trim(std::string_view(q).substr(0, lt)) != p) continue;
        const bool incl = lt + 1 < q.size() && q[lt + 1] == '=';
        auto b = eval_size_bound(std::string_view(q).substr(lt + (incl ? 2 : 1)));
        if (!b || (!incl && *b == 0)) continue;
        const uint64_t v = incl ? *b : *b - 1;
        best = best ? std::min(*best, v) : v;
    }
    return best;
}

// A legal wave.while step budget (PHASE_2_2_SPEC 2.1): a constant K in [1, 2^24], a u64 parameter of the enclosing
// body, or parameter + K / parameter * K whose req proof.size bound excludes a 64-bit overflow. Returns the
// constant for the constant form (0 for the parameterized forms), nullopt for an illegal budget.
inline std::optional<uint64_t> while_budget(const UnitModel& M, const std::vector<Param>& params, bool entry, std::string_view e) {
    e = trim(e);
    auto konst = [](std::string_view t) -> std::optional<uint64_t> {
        t = trim(t);
        if (t.empty() || (t.size() > 1 && t.front() == '0')) return std::nullopt;
        auto v = parse_lit(t);
        if (!v || *v < 1 || *v > kWhileMaxSteps) return std::nullopt;
        return *v;
    };
    auto u64_param = [&](std::string_view n) {
        n = trim(n);
        return std::ranges::any_of(params, [&](const Param& q) { return !q.region && q.name == n && q.type == "u64"; });
    };
    if (e.find_first_of("+*") == std::string_view::npos) {
        if (auto k = konst(e)) return *k;
        if (u64_param(e)) return uint64_t(0);
        return std::nullopt;
    }
    for (const char op : {'+', '*'}) {
        const size_t p = e.find(op);
        if (p == std::string_view::npos) continue;
        if (e.find_first_of("+*", p + 1) != std::string_view::npos) return std::nullopt;
        const std::string_view lhs = trim(e.substr(0, p));
        const auto k = konst(e.substr(p + 1));
        if (!k || !u64_param(lhs) || !entry) return std::nullopt;
        const auto b = size_bound_of(M, lhs);
        if (!b || (op == '+' ? *b > UINT64_MAX - *k : *b > UINT64_MAX / *k)) return std::nullopt;
        return uint64_t(0);
    }
    return std::nullopt;
}

inline void wf_body(const UnitModel& M, const std::vector<Param>& params, const std::vector<Stmt>& top, const std::string& where,
                    TierReport& R, WfCounts& W) {
    const auto types = value_types(params, top);
    auto ty = [&](std::string_view v) {
        auto it = types.find(trim(v));
        return it == types.end() ? std::string{} : it->second;
    };
    std::function<void(const std::vector<Stmt>&)> go = [&](const std::vector<Stmt>& body) {
        for (size_t j = 0; j < body.size(); ++j) {
            const Stmt& s = body[j];
            const std::string& h = s.head;
            if (h.starts_with("wave.while ")) {
                ++W.whiles;
                const CfHead ch = parse_cf_head(h);
                const Stmt* first = s.body.empty() ? nullptr : &s.body.front();
                auto pt = first ? parse_call(first->head) : std::nullopt;
                std::optional<uint64_t> steps;
                if (pt && pt->name == "proof.terminates" && pt->args.size() == 1 && trim(pt->args[0]).starts_with("max_steps = ")) {
                    steps = while_budget(M, params, where == "@wave", trim(pt->args[0]).substr(12));
                }
                if (!steps) {
                    fail(R, "tier1.p22_while", where,
                         std::format("'{}': the first statement must be proof.terminates(max_steps = E): E a constant in [1, {}], a u64 "
                                     "parameter, or parameter + / * constant without 64-bit overflow under req proof.size",
                                     h, kWhileMaxSteps));
                } else {
                    W.max_steps.push_back(*steps);
                }
                size_t conds = 0;
                for (const Stmt& b : s.body) {
                    if (auto c = parse_call(b.head); c && c->name == "wave.cond") {
                        ++conds;
                        if (c->args.size() != 1 || ty(c->args[0]) != "bool") fail(R, "tier1.p22_while", where, std::format("'{}': wave.cond needs one bool", b.head));
                    }
                }
                if (conds != 1) fail(R, "tier1.p22_while", where, std::format("'{}': exactly one wave.cond per wave.while ({} found)", h, conds));
                if (ch.iters.empty() || yield_arity(s.body) != ch.iters.size() || ch.results.size() != ch.iters.size()) {
                    fail(R, "tier1.p22_while", where, std::format("'{}': iter / yield / result arity disagree", h));
                }
                for (size_t k = 0; k < ch.iters.size(); ++k) {
                    // Phase 2.4: a capability unit may carry binary64 loop state (e.g. a Newton iterate) through a wave.while.
                    const std::string it_ty = ty(ch.iters[k].second);
                    if (!int_bits(it_ty) && !(M.phase24() && it_ty == "f64")) {
                        fail(R, "tier1.p22_while", where, std::format("'{}': iter {} is not an integer value", h, ch.iters[k].first));
                    }
                }
            } else if (h.starts_with("wave.if (")) {
                ++W.ifs;
                const CfHead ch = parse_cf_head(h);
                const Stmt* els = j + 1 < body.size() && body[j + 1].head == "wave.else" ? &body[j + 1] : nullptr;
                if (ty(cond_of(h)) != "bool") fail(R, "tier1.p22_if", where, std::format("'{}': the condition is not bool", h));
                if (!ch.results.empty()) {
                    if (!els) fail(R, "tier1.p22_if", where, std::format("'{}' yields results but has no wave.else", h));
                    if (yield_arity(s.body) != ch.results.size() || (els && yield_arity(els->body) != ch.results.size())) {
                        fail(R, "tier1.p22_if", where, std::format("'{}': both arms must end in wave.yield of {} values", h, ch.results.size()));
                    }
                    for (const auto& [v, t] : ch.results) {
                        if (t.empty()) fail(R, "tier1.p22_if", where, std::format("'{}': result {} is untyped", h, v));
                    }
                }
            } else if (h == "wave.else") {
                if (j == 0 || !body[j - 1].head.starts_with("wave.if (")) fail(R, "tier1.p22_if", where, "wave.else without a preceding wave.if");
            } else if (h.starts_with("wave.switch (")) {
                ++W.switches;
                const CfHead ch = parse_cf_head(h);
                const std::string tt = ty(cond_of(h));
                const int bits = int_bits(tt);
                if (!bits || tt == "bool") fail(R, "tier1.p22_switch", where, std::format("'{}': the tag is not an integer", h));
                std::set<uint64_t> seen;
                size_t defaults = 0;
                for (size_t k = 0; k < s.body.size(); ++k) {
                    const Stmt& c = s.body[k];
                    if (c.head == "wave.default") {
                        ++defaults;
                        if (k + 1 != s.body.size()) fail(R, "tier1.p22_switch", where, "wave.default must be the last arm");
                    } else if (c.head.starts_with("wave.case ")) {
                        ++W.cases;
                        auto lit = parse_lit(std::string_view(c.head).substr(10));
                        if (!lit) {
                            fail(R, "tier1.p22_switch", where, std::format("'{}': bad literal", c.head));
                            continue;
                        }
                        const bool fits = bits >= 64 || bits == 0 || (is_signed_t(tt) ? (sext_from(*lit, bits) == int64_t(*lit)) : (*lit >> bits) == 0);
                        if (!fits) fail(R, "tier1.p22_switch", where, std::format("'{}': literal outside the {} tag range", c.head, tt));
                        if (!seen.insert(trunc_to(*lit, bits ? bits : 64)).second) {
                            fail(R, "tier1.p22_switch", where, std::format("'{}': duplicate case literal", c.head));
                        }
                        W.case_lits.insert(int64_t(*lit));
                    } else {
                        fail(R, "tier1.p22_switch", where, std::format("'{}' inside wave.switch", c.head));
                        continue;
                    }
                    if (!ch.results.empty() && yield_arity(c.body) != ch.results.size()) {
                        fail(R, "tier1.p22_switch", where, std::format("'{}' must end in wave.yield of {} values", c.head, ch.results.size()));
                    }
                }
                // A value-producing switch (-> (...)) must be exhaustive (exactly one wave.default); a switch without
                // results may omit it (an unmatched tag executes no arm).
                if (!ch.results.empty() && defaults != 1) {
                    fail(R, "tier1.p22_switch", where, std::format("'{}': exactly one wave.default required (exhaustiveness)", h));
                } else if (defaults > 1) {
                    fail(R, "tier1.p22_switch", where, std::format("'{}': at most one wave.default", h));
                }
            } else if (auto d = call_or_def(h)) {
                if (d->op.ends_with(".checked")) {
                    ++W.checked;
                    const bool sg = d->op[0] == 's';
                    const bool known = d->op == "udiv.checked" || d->op == "urem.checked" || d->op == "sdiv.checked" || d->op == "srem.checked";
                    bool ok = known && d->args.size() == 3 && int_bits(d->type) && d->type != "bool" && is_signed_t(d->type) == sg;
                    for (size_t k = 0; ok && k < 3; ++k) {
                        const std::string t = ty(d->args[k]);
                        ok = t == d->type || (t.empty() && parse_lit(d->args[k]).has_value());
                    }
                    if (!ok) {
                        fail(R, "tier1.p22_checked_div", where,
                             std::format("'{}': {} needs (a, b, fallback) of one {} integer type", h, d->op, sg ? "signed" : "unsigned"));
                    }
                }
                if (d->op == "call.direct") {
                    ++W.calls;
                    const UnitModel::Fn* fn = d->args.empty() ? nullptr : M.find_fn(trim(d->args[0]));
                    if (!fn) {
                        fail(R, "tier1.p22_call", where, std::format("'{}': unknown @fn", h));
                    } else if (fn->params.size() + 1 != d->args.size()) {
                        fail(R, "tier1.p22_call", where, std::format("'{}': {} arguments for {} parameters", h, d->args.size() - 1, fn->params.size()));
                    } else {
                        if (d->type != fn->ret_type) {
                            fail(R, "tier1.p22_call", where, std::format("'{}': result type {} != {} -> {}", h, d->type, fn->name, fn->ret_type));
                        }
                        for (size_t k = 0; k < fn->params.size(); ++k) {
                            const Param& fp = fn->params[k];
                            const std::string a(trim(d->args[k + 1]));
                            if (fp.region) {
                                const Param* ap = nullptr;
                                for (const Param& q : params) {
                                    if (q.name == a) ap = &q;
                                }
                                if (!ap || !ap->region || ap->elem != fp.elem || (fp.mut && !ap->mut)) {
                                    fail(R, "tier1.p22_call", where, std::format("'{}': argument {} is not a region<{}>", h, a, fp.elem));
                                }
                            } else if (ty(a) != fp.type) {
                                fail(R, "tier1.p22_call", where,
                                     std::format("'{}': argument {} : {} != parameter {} : {}", h, a, ty(a), fp.name, fp.type));
                            }
                        }
                    }
                }
            }
            go(s.body);
        }
    };
    go(top);
}

inline void collect_callees(const std::vector<Stmt>& body, std::vector<std::string>& out) {
    walk(body, [&](const Stmt& s, size_t) {
        if (auto d = call_or_def(s.head); d && d->op == "call.direct" && !d->args.empty()) out.emplace_back(trim(d->args[0]));
    });
}

inline void tier1_structure(const UnitModel& M, TierReport& R, WfCounts& W) {
    const size_t before = R.diagnostics.size();
    wf_body(M, M.params, M.wave->body, "@wave", R, W);
    for (const UnitModel::Fn& f : M.fns) {
        if (!f.has_stack_bound) fail(R, "tier1.p22_call", "@fn " + f.name, "every @fn must state proof.stack_bound(B)");
        const Stmt* l = last_stmt(f.dir->body);
        const bool ends = l && (f.ret_type == "void" ? l->head == "wave.return_void" : l->head.starts_with("wave.return("));
        if (!ends) {
            fail(R, "tier1.p22_call", "@fn " + f.name,
                 f.ret_type == "void" ? "a void @fn body must end in wave.return_void" : "the body must end in wave.return(<value>)");
        }
        wf_body(M, f.params, f.dir->body, "@fn " + f.name, R, W);
    }
    // the IR call graph: acyclic, depth within abi.call_graph(max_depth)
    std::map<std::string, std::vector<std::string>> cg;
    collect_callees(M.wave->body, cg["@wave"]);
    for (const UnitModel::Fn& f : M.fns) collect_callees(f.dir->body, cg[f.name]);
    std::map<std::string, int> color, depth;
    std::string cyc;
    std::function<void(const std::string&)> dfs = [&](const std::string& u) {
        color[u] = 1;
        int d = 0;
        for (const std::string& v : cg[u]) {
            if (color[v] == 1) {
                if (cyc.empty()) cyc = u + " -> " + v;
                continue;
            }
            if (color[v] == 0) dfs(v);
            d = std::max(d, depth[v] + 1);
        }
        depth[u] = d;
        color[u] = 2;
    };
    dfs("@wave");
    for (const UnitModel::Fn& f : M.fns) {
        if (!color[f.name]) dfs(f.name);
    }
    if (!cyc.empty()) fail(R, "tier1.p22_call", "call graph", "the @fn call graph has a cycle through " + cyc);
    if (!M.fns.empty() && (!M.call_graph || depth["@wave"] > int(M.cg_max_depth))) {
        fail(R, "tier1.p22_call", "call graph", std::format("IR call depth {} vs abi.call_graph(max_depth={})", depth["@wave"], M.cg_max_depth));
    }
    if (R.diagnostics.size() == before) {
        R.proofs.push_back(std::format("Phase 2.2 well-formedness: {} wave.while (proof.terminates(max_steps) first, one bool wave.cond, iter / "
                                       "yield / result arity), {} wave.if (bool cond, typed results, both arms yield), {} wave.switch ({} distinct "
                                       "in-range literals, one trailing wave.default), {} checked div / rem (a, b, fallback typed), {} call.direct "
                                       "(arity / types / regions); IR call graph acyclic, depth {}",
                                       W.whiles, W.ifs, W.switches, W.cases, W.checked, W.calls, depth["@wave"]));
        ++R.obligations;
    }
}

// The overflow-free midpoint rule: inside a two-iter wave.while, every loaded midpoint index is lo + ((hi - lo) >> 1);
// (lo + hi) >> 1 (wraps for lo + hi >= 2^64) is rejected anywhere in a wave.while.
inline void tier1_midpoint(const UnitModel& M, TierReport& R) {
    size_t proven = 0;
    walk(M.wave->body, [&](const Stmt& s, size_t) {
        if (!s.head.starts_with("wave.while ")) return;
        const CfHead ch = parse_cf_head(s.head);
        std::map<std::string, Def, std::less<>> defs;
        walk(s.body, [&](const Stmt& b, size_t) {
            if (auto d = parse_def(b.head)) defs[d->lhs] = *d;
        });
        auto def_of = [&](std::string_view v) -> const Def* {
            auto it = defs.find(trim(v));
            return it == defs.end() ? nullptr : &it->second;
        };
        auto is_shr1 = [&](const Def* d) { return d && d->op == "bit.shr" && d->args.size() == 2 && parse_lit(d->args[1]) == uint64_t(1); };
        for (const auto& [name, d] : defs) {
            if (!is_shr1(&d)) continue;
            const Def* in = def_of(d.args[0]);
            if (in && in->op == "iadd") {
                fail(R, "tier1.p22_midpoint", "wave.while", std::format("'{} = bit.shr(iadd(..), 1)': (lo + hi) >> 1 wraps for lo + hi >= 2^64", name));
            }
        }
        if (ch.iters.size() != 2) return;
        const std::string lo = ch.iters[0].first, hi = ch.iters[1].first;
        // Phase 2.3: a computed index named by a proof.bounds(<idx> < <len>) witness of this loop is no search midpoint
        // (hash probe slot, needle offset, gapped sort index); Tier 2 proves the witness and the access bit-precisely.
        std::set<std::string, std::less<>> witnessed;
        if (M.phase23()) {
            walk(s.body, [&](const Stmt& b, size_t) {
                auto c = parse_call(b.head);
                if (!c || c->name != "proof.bounds" || c->args.size() != 1) return;
                const size_t lt = c->args[0].find('<');
                if (lt != std::string::npos) witnessed.insert(std::string(trim(std::string_view(c->args[0]).substr(0, lt))));
            });
        }
        walk(s.body, [&](const Stmt& b, size_t) {
            auto d = parse_def(b.head);
            if (!d || (d->op != "load.scalar" && d->op != "struct.load_field") || d->args.size() < 2) return;
            const Def* mid = def_of(d->args[1]);
            if (!mid) return;  // a loop-carried index (bounded by Tier 2)
            if (witnessed.count(trim(d->args[1]))) return;
            bool ok = false;
            if (mid->op == "iadd" && mid->args.size() == 2) {
                for (size_t k = 0; k < 2 && !ok; ++k) {
                    const Def* h = def_of(mid->args[1 - k]);
                    const Def* sub = is_shr1(h) ? def_of(h->args[0]) : nullptr;
                    ok = trim(mid->args[k]) == lo && sub && sub->op == "isub" && sub->args.size() == 2 && trim(sub->args[0]) == hi &&
                         trim(sub->args[1]) == lo;
                }
            }
            if (!ok) {
                fail(R, "tier1.p22_midpoint", "wave.while",
                     std::format("index {} of '{}' is not the overflow-free midpoint {} + (({} - {}) >> 1)", d->args[1], b.head, lo, hi, lo));
            } else {
                ++proven;
            }
        });
    });
    if (proven) {
        R.proofs.push_back(std::format("overflow-free midpoint: {} wave.while index(es) are lo + ((hi - lo) >> 1) (no (lo + hi) >> 1 form)", proven));
        ++R.obligations;
    }
}

// Constant provenance: every constant a flag-producing comparison of the machine code tests against (cmp r, imm /
// test r, imm / `mov t, imm ; cmp r, t`) must come from the IR -- an integer literal of the @wave / @fn text (case
// literals, step budgets, const.*, compared literals) in any of its 8/16/32/64-bit two's-complement forms -- or be
// one of the compiler's own guard constants (0, 1, -1, INT32_MIN, INT64_MIN). Sampled differential runs cannot hit
// a branch keyed on one foreign 64-bit value (e.g. `cmp rax, 123456789 ; cmove rax, rcx` before ret), so such a
// comparison is rejected structurally, whatever the inputs.
inline void tier1_constants(const UnitModel& M, std::span<const XInst> X0, TierReport& R) {
    std::set<uint64_t> ok;
    auto add = [&](uint64_t v) {
        for (int bits : {8, 16, 32, 64}) {
            const uint64_t t = trunc_to(v, bits);
            ok.insert(t);
            ok.insert(uint64_t(sext_from(t, bits)));
        }
    };
    for (uint64_t v : {uint64_t(0), uint64_t(1), ~uint64_t(0), uint64_t(1) << 31, uint64_t(1) << 63}) add(v);
    auto scan = [&](std::string_view t) {
        for (size_t i = 0; i < t.size(); ++i) {
            if (t[i] < '0' || t[i] > '9') continue;
            const char p = i ? t[i - 1] : ' ';
            size_t j = i;
            while (j < t.size() && ((t[j] >= '0' && t[j] <= '9') || t[j] == 'x' || (t[j] >= 'a' && t[j] <= 'f') || (t[j] >= 'A' && t[j] <= 'F'))) ++j;
            const bool word = (p >= 'a' && p <= 'z') || (p >= 'A' && p <= 'Z') || p == '_' || p == '%' || p == '.' || (p >= '0' && p <= '9');
            if (!word) {
                if (auto v = parse_lit(t.substr(i, j - i))) {
                    add(*v);
                    if (p == '-') add(~*v + 1);
                }
            }
            i = j;
        }
    };
    auto scan_dir = [&](const Directive* d) {
        if (!d) return;
        scan(d->header);
        walk(d->body, [&](const Stmt& st, size_t) { scan(st.head); });
    };
    scan_dir(M.wave);
    for (const UnitModel::Fn& f : M.fns) scan_dir(f.dir);
    std::string foreign;
    size_t checked = 0;
    for (const SpanView& sv : span_views(M, X0)) {
        for (size_t i = 0; i < sv.X.size(); ++i) {
            const XInst& c = sv.X[i];
            std::optional<uint64_t> k;
            if (c.vex || c.two_byte) continue;
            if (alu_kind(c) == 7 && c.has_imm && c.op >= 0x80) {
                k = uint64_t(c.imm);
            } else if (is_test(c) && c.has_imm) {
                k = uint64_t(c.imm);
            } else if (alu_kind(c) == 7 && !c.has_imm && !c.mem && (c.op == 0x39 || c.op == 0x3B) && i > 0) {
                const XInst& mv = sv.X[i - 1];
                if (!mv.vex && !mv.two_byte && mv.op >= 0xB8 && mv.op <= 0xBF && mv.has_imm && (mv.embedded == c.rm || mv.embedded == c.reg)) {
                    k = mv.W ? uint64_t(mv.imm) : uint64_t(uint32_t(mv.imm));
                } else if (!mv.vex && !mv.two_byte && mv.op == 0xC7 && mv.W && !mv.mem && mv.has_imm && (mv.rm == c.rm || mv.rm == c.reg)) {
                    k = uint64_t(mv.imm);  // mov r64, simm32
                }
            }
            if (!k) continue;
            ++checked;
            if (!ok.count(*k) && !ok.count(trunc_to(*k, c.opsize > 0 && c.opsize < 64 ? c.opsize : 64))) {
                if (foreign.size() < 200) foreign += std::format(" {}@0x{:x}", int64_t(*k), c.offset);
            }
        }
    }
    if (!foreign.empty()) {
        fail(R, "tier1.p22_const_binding", "machine code",
             std::format("comparison constant(s){} are neither IR literals nor compiler guard constants: a branch / select keyed on a "
                         "foreign value is not a lowering of the IR", foreign));
    } else if (checked) {
        R.proofs.push_back(std::format("constant provenance: all {} machine comparison constants are IR literals or guard constants (0, 1, -1, "
                                       "INT32_MIN, INT64_MIN)", checked));
        ++R.obligations;
    }
}

// Machine dispatch binding: switch compare chains, guarded div / idiv with quotient / remainder selection, and the
// E8 call sequence of every span against the IR callee sequence of the corresponding body.
inline void tier1_dispatch(const UnitModel& M, std::span<const XInst> X0, TierReport& R, const WfCounts& W) {
    const auto spans = span_views(M, X0);
    if (W.switches) {
        std::set<int64_t> code_lits;
        for (const SpanView& sv : spans) {
            for (size_t i = 0; i + 1 < sv.X.size(); ++i) {
                const XInst& c = sv.X[i];
                const XInst& j = sv.X[i + 1];
                if (j.flow != Flow::Jcc || j.cc != 4) continue;
                if (is_test(c) && !c.has_imm && !c.mem && c.reg == c.rm && c.W) {
                    // `test tag, tag ; je case` is the literal 0 of a dispatch chain: the next or the previous link
                    // compares the same register with a literal
                    auto link = [&](size_t k) {
                        if (k + 1 >= sv.X.size() || sv.X[k + 1].flow != Flow::Jcc || sv.X[k + 1].cc != 4) return false;
                        const XInst& n = sv.X[k];
                        return alu_kind(n) == 7 && !n.mem && n.rm == c.rm && (n.has_imm || n.op == 0x39);
                    };
                    const bool wide = i + 3 < sv.X.size() && !sv.X[i + 2].vex && !sv.X[i + 2].two_byte && sv.X[i + 2].has_imm &&
                                      ((sv.X[i + 2].op >= 0xB8 && sv.X[i + 2].op <= 0xBF) || sv.X[i + 2].op == 0xC7) &&
                                      ((gpr_defs(sv.X[i + 2]) >> c.rm) & 1u) == 0;  // a new value in the register is another tag
                    if (link(i + 2) || (wide && link(i + 3)) || (i >= 2 && link(i - 2))) code_lits.insert(0);
                    continue;
                }
                if (alu_kind(c) != 7 || c.mem) continue;
                if (c.has_imm && c.op >= 0x80) {
                    code_lits.insert(c.imm);
                } else if (!c.has_imm && (c.op == 0x39 || c.op == 0x3B) && i > 0 &&
                           !(i + 2 < sv.X.size() && !sv.X[i + 2].vex && !sv.X[i + 2].two_byte && sv.X[i + 2].op == 0x99)) {
                    // a literal outside the sign-extended imm32 range: `mov t, imm ; cmp tag, t ; je case` (not the
                    // INT_MIN test of a guarded idiv, whose je falls through into cqo / cdq)
                    const XInst& mv = sv.X[i - 1];
                    if (!mv.vex && !mv.two_byte && mv.op == 0xC7 && mv.W && !mv.mem && mv.has_imm && (mv.rm == c.rm || mv.rm == c.reg)) {
                        code_lits.insert(mv.imm);
                    } else if (!mv.vex && !mv.two_byte && mv.op >= 0xB8 && mv.op <= 0xBF && mv.has_imm &&
                               (mv.embedded == c.rm || mv.embedded == c.reg)) {
                        code_lits.insert(int64_t(mv.W ? uint64_t(mv.imm) : uint64_t(uint32_t(mv.imm))));
                    }
                }
            }
        }
        // a fused cmp.ne(x, lit) branches with the same `cmp x, lit ; je`: literals of IR (in)equality tests are no cases
        std::set<int64_t> eq_lits;
        auto scan_eq = [&](const std::vector<Stmt>& b) {
            std::map<std::string, int64_t, std::less<>> consts;  // %c = const.<int>(literal) operands
            auto literal = [&](std::string_view t) -> std::optional<int64_t> {
                t = trim(t);
                if (const auto it = consts.find(t); it != consts.end()) return it->second;
                const bool neg = t.starts_with('-');
                const auto v = parse_lit(neg ? t.substr(1) : t);
                if (!v) return std::nullopt;
                return int64_t(neg ? ~*v + 1 : *v);
            };
            walk(b, [&](const Stmt& st, size_t) {
                const auto d = parse_def(st.head);
                if (!d) return;
                if (d->op.starts_with("const.") && d->args.size() == 1) {
                    if (const auto v = literal(d->args[0])) consts[std::string(trim(d->lhs))] = *v;
                }
                if ((d->op != "cmp.eq" && d->op != "cmp.ne") || d->args.size() != 2) return;
                for (const std::string& a : d->args) {
                    if (const auto v = literal(a)) eq_lits.insert(*v);
                }
            });
        };
        scan_eq(M.wave->body);
        for (const UnitModel::Fn& f : M.fns) scan_eq(f.dir->body);
        std::erase_if(code_lits, [&](int64_t v) { return !W.case_lits.contains(v) && eq_lits.contains(v); });
        if (code_lits != W.case_lits) {
            std::string a, b;
            for (int64_t v : code_lits) a += std::format(" {}", v);
            for (int64_t v : W.case_lits) b += std::format(" {}", v);
            fail(R, "tier1.p22_switch_binding", "machine code", std::format("cmp imm / je dispatch literals {{{} }} != wave.case literals {{{} }}", a, b));
        } else {
            R.proofs.push_back(std::format("switch dispatch binding: the cmp-imm / je chain tests exactly the {} wave.case literals; every other tag "
                                           "falls through to the wave.default arm",
                                           code_lits.size()));
            ++R.obligations;
        }
    }
    // checked division: one guarded div / idiv per checked op, quotient (rax) vs remainder (rdx) as the IR selects
    size_t ir_sdiv = 0, ir_srem = 0, ir_udiv = 0, ir_urem = 0;
    auto count_div = [&](const std::vector<Stmt>& b) {
        walk(b, [&](const Stmt& s, size_t) {
            auto d = parse_def(s.head);
            if (!d) return;
            ir_sdiv += d->op == "sdiv.checked";
            ir_srem += d->op == "srem.checked";
            ir_udiv += d->op == "udiv.checked";
            ir_urem += d->op == "urem.checked";
        });
    };
    count_div(M.wave->body);
    for (const UnitModel::Fn& f : M.fns) count_div(f.dir->body);
    size_t mc_q[2] = {0, 0}, mc_r[2] = {0, 0}, mc_other = 0;
    for (const SpanView& sv : spans) {
        for (size_t i = 0; i < sv.X.size(); ++i) {
            const XInst& x = sv.X[i];
            if (x.vex || x.two_byte || x.op != 0xF7 || (x.digit != 6 && x.digit != 7)) continue;
            const size_t sg = x.digit == 7 ? 1 : 0;
            const XInst* nx = i + 1 < sv.X.size() ? &sv.X[i + 1] : nullptr;
            // the quotient / remainder is copied out at (at least) the division width (a 32-bit result may be moved as 64 bits
            // and then re-extended to its declared type)
            const bool mov_from = nx && !nx->vex && !nx->two_byte && nx->op == 0x89 && !nx->mem && nx->opsize >= x.opsize && nx->opsize >= 32;
            if (mov_from && nx->reg == 0) ++mc_q[sg];
            else if (mov_from && nx->reg == 2) ++mc_r[sg];
            else ++mc_other;
        }
    }
    if (mc_other || mc_q[1] != ir_sdiv || mc_r[1] != ir_srem || mc_q[0] != ir_udiv || mc_r[0] != ir_urem) {
        fail(R, "tier1.p22_div_binding", "machine code",
             std::format("idiv quotient/remainder {}/{} (IR sdiv/srem {}/{}), div {}/{} (IR udiv/urem {}/{}), {} unbound", mc_q[1], mc_r[1], ir_sdiv,
                         ir_srem, mc_q[0], mc_r[0], ir_udiv, ir_urem, mc_other));
    } else if (ir_sdiv + ir_srem + ir_udiv + ir_urem) {
        R.proofs.push_back(std::format("checked division binding: {} idiv (quotient rax: {}, remainder rdx: {}) and {} div == the IR's checked ops",
                                       mc_q[1] + mc_r[1], mc_q[1], mc_r[1], mc_q[0] + mc_r[0]));
        ++R.obligations;
    }
    // calls: per span, the E8 targets in address order == the IR call.direct callees in body order
    if (M.spans.size() > 1 || W.calls) {
        bool ok = spans.size() == M.fns.size() + 1;
        std::string why = ok ? "" : std::format("{} spans for {} @fn + 1 entry", spans.size(), M.fns.size());
        size_t ncalls = 0;
        for (size_t si = 0; ok && si < spans.size(); ++si) {
            std::vector<std::string> ir;
            if (si == 0) {
                collect_callees(M.wave->body, ir);
            } else {
                const UnitModel::Fn* f = M.find_fn(spans[si].name);
                if (!f) {
                    ok = false;
                    why = std::format("span '{}' is not an @fn", spans[si].name);
                    break;
                }
                collect_callees(f->dir->body, ir);
            }
            std::vector<std::string> mc;
            for (const XInst& x : spans[si].X) {
                if (!x.call || (M.cap_gate && x.target == int64_t(M.cap_gate_off))) continue;  // Phase 2.4 gate calls: hv::p24
                std::string tgt = "?";
                for (const SpanView& t : spans) {
                    if (int64_t(t.offset) == x.target) tgt = t.name;
                }
                mc.push_back(tgt);
            }
            if (mc != ir) {
                ok = false;
                std::string a, b;
                for (const auto& v : mc) a += " " + v;
                for (const auto& v : ir) b += " " + v;
                why = std::format("span '{}' calls [{} ] but the IR calls [{} ]", spans[si].name, a, b);
            }
            ncalls += mc.size();
        }
        if (!ok) {
            fail(R, "tier1.p22_call_binding", "machine code", why);
        } else {
            R.proofs.push_back(std::format("call binding: {} E8 calls across {} spans land on the callee spans in exactly the IR call.direct order",
                                           ncalls, spans.size()));
            ++R.obligations;
        }
    }
}

// sum_reassoc contract: forall(k in 0..K: OUT[k] == sum_reassoc(i in 0..N: c[k] * S[k mod Q][i])) with c == [...], S == [...]
// and result == sum_reassoc(k in 0..K: OUT[k]) against the @wave term structure, coefficient by coefficient.
inline void tier1_sum_reassoc(const UnitModel& M, TierReport& R) {
    std::string forall_e, result_e;
    for (const std::string& e : M.ensures) {
        if (e.starts_with("forall(") && e.find("sum_reassoc(") != std::string::npos) forall_e = e;
        else if (e.starts_with("result == sum_reassoc(")) result_e = e;
    }
    if (forall_e.empty()) {
        fail(R, "tier1.p22_sum_reassoc", "@axiom ensures",
             "a sum_reassoc contract needs forall(k in 0..K: OUT[k] == sum_reassoc(...)) with c == [...], S == [...]");
        return;
    }
    auto list_after = [&](std::string_view key) -> std::vector<std::string> {
        const size_t p = forall_e.find(key);
        if (p == std::string::npos) return {};
        const size_t e = forall_e.find(']', p);
        if (e == std::string::npos) return {};
        return split_args(std::string_view(forall_e).substr(p + key.size(), e - p - key.size()), false);
    };
    const auto coef = list_after("c == [");
    const auto srcs = list_after("S == [");
    const size_t ka = forall_e.find("forall(k in 0..");
    const size_t kc = ka == std::string::npos ? std::string::npos : forall_e.find(':', ka);
    auto K = kc == std::string::npos ? std::nullopt : parse_lit(std::string_view(forall_e).substr(ka + 15, kc - ka - 15));
    const size_t ob = forall_e.find("[k] == sum_reassoc(");
    const std::string out = ob == std::string::npos || kc == std::string::npos || ob < kc ? "" : std::string(trim(std::string_view(forall_e).substr(kc + 1, ob - kc - 1)));
    const std::string trip = M.trip_name();
    const std::string want =
        std::format("forall(k in 0..{}: {}[k] == sum_reassoc(i in 0..{}: c[k] * S[k mod {}][i]))", K ? *K : 0, out, trip, srcs.size());
    if (!K || *K == 0 || *K > 64 || coef.size() != *K || srcs.empty() || norm_ws(forall_e.substr(0, forall_e.find(" with "))) != norm_ws(want)) {
        fail(R, "tier1.p22_sum_reassoc", "@axiom ensures", std::format("'{}' is not of the form {} with c == [K values], S == [regions]", forall_e, want));
        return;
    }
    if (result_e.empty() || norm_ws(result_e) != norm_ws(std::format("result == sum_reassoc(k in 0..{}: {}[k])", *K, out))) {
        fail(R, "tier1.p22_sum_reassoc", "@axiom ensures", std::format("missing result == sum_reassoc(k in 0..{}: {}[k])", *K, out));
        return;
    }
    // ---- the @wave terms ----
    std::map<std::string, Def, std::less<>> defs;
    walk(M.wave->body, [&](const Stmt& s, size_t) {
        if (auto d = parse_def(s.head)) defs[d->lhs] = *d;
    });
    auto def_of = [&](std::string_view v) -> const Def* {
        auto it = defs.find(trim(v));
        return it == defs.end() ? nullptr : &it->second;
    };
    auto f64_const = [&](std::string_view v) -> std::optional<double> {
        const Def* d = def_of(v);
        if (!d || d->op != "splat" || d->args.size() != 1) return std::nullopt;
        const Def* c = def_of(d->args[0]);
        if (!c || c->op != "const.f64" || c->args.size() != 1) return std::nullopt;
        return parse_f64(c->args[0]);
    };
    const Stmt* loop = nullptr;
    for (const Stmt& s : M.wave->body) {
        if (s.head.starts_with("wave.for ") && parse_cf_head(s.head).iters.size() == *K) loop = &s;
    }
    auto L = loop ? parse_loop(loop->head) : std::nullopt;
    if (!loop || !L) {
        fail(R, "tier1.p22_sum_reassoc", "@wave", std::format("no wave.for carrying {} accumulators", *K));
        return;
    }
    const CfHead ch = parse_cf_head(loop->head);
    const uint64_t VW = 4;
    std::string why;
    const Def* n4 = def_of(L->ub);
    if (!(trim(L->lb) == "0" && parse_lit(L->step) == VW && n4 && n4->op == "idx.align_down" && n4->args.size() == 2 && trim(n4->args[0]) == trip &&
          parse_lit(n4->args[1]) == VW)) {
        why = std::format("the accumulation loop must be '{} = 0 to idx.align_down({}, {}) step {}'", L->iv, trip, VW, VW);
    }
    std::map<std::string, Def, std::less<>> body_defs;
    std::string yield_line;
    for (const Stmt& b : loop->body) {
        if (auto d = parse_def(b.head)) body_defs[d->lhs] = *d;
        if (b.head.starts_with("wave.yield(")) yield_line = b.head;
    }
    auto ycall = parse_call(yield_line);
    if (why.empty() && (!ycall || ycall->args.size() != *K || ch.results.size() != *K)) why = "the accumulation loop does not yield every accumulator";
    std::map<uint64_t, std::string> stored;  // k -> %s
    walk(M.wave->body, [&](const Stmt& s, size_t) {
        auto c = parse_call(s.head, true);
        if (!c || c->name != "store.scalar" || c->args.size() != 3 || trim(c->args[0]) != out) return;
        const Def* kd = def_of(c->args[1]);
        auto kv = kd && kd->op == "const.u64" && kd->args.size() == 1 ? parse_lit(kd->args[0]) : std::nullopt;
        if (!kv || *kv >= *K || stored.count(*kv)) {
            if (why.empty()) why = std::format("'{}' does not store a distinct constant moment index < {}", s.head, *K);
            return;
        }
        stored[*kv] = std::string(trim(c->args[2]));
    });
    if (why.empty() && stored.size() != *K) why = std::format("{} of {} moments stored", stored.size(), *K);
    std::set<size_t> used_j;
    auto split = [&](const Def* f, std::string& data, double& c) {
        for (size_t a = 0; a < 2; ++a) {
            if (auto v = f64_const(f->args[a])) {
                c = *v;
                data = f->args[1 - a];
                return true;
            }
        }
        return false;
    };
    for (uint64_t k = 0; k < *K && why.empty(); ++k) {
        auto ckv = parse_f64(coef[k]);
        if (!ckv) {
            why = std::format("coefficient '{}' is not a binary64 literal", coef[k]);
            break;
        }
        const uint64_t ck = dbits(*ckv);
        const std::string sk(trim(srcs[k % srcs.size()]));
        const Def* red = def_of(stored[k]);
        const Def* e = red && red->op == "reduce.add" && red->args.size() == 1 ? def_of(red->args[0]) : nullptr;
        if (!e || e->op != "ffma" || e->args.size() != 3) {
            why = std::format("{}[{}] is not reduce.add(ffma(tail, c, acc))", out, k);
            break;
        }
        std::string tdata;
        double tc = 0;
        const Def* tl = split(e, tdata, tc) ? def_of(tdata) : nullptr;
        if (!tl || tl->op != "load.masked" || tl->args.size() != 3 || trim(tl->args[0]) != sk || trim(tl->args[1]) != trim(L->ub) || dbits(tc) != ck) {
            why = std::format("tail of {}[{}] is not ffma(load.masked({}, {}, mask), {}, ..)", out, k, sk, L->ub, coef[k]);
            break;
        }
        const Def* m = def_of(tl->args[2]);
        const Def* rem = m && m->op == "mask.lt_u64" && m->args.size() == 2 ? def_of(m->args[1]) : nullptr;
        const Def* iot = m && m->op == "mask.lt_u64" && m->args.size() == 2 ? def_of(m->args[0]) : nullptr;
        if (!rem || rem->op != "idx.rem" || rem->args.size() != 2 || trim(rem->args[0]) != trip || parse_lit(rem->args[1]) != VW || !iot || iot->op != "iota") {
            why = std::format("tail mask of {}[{}] is not mask.lt_u64(iota, idx.rem({}, {}))", out, k, trip, VW);
            break;
        }
        size_t j = SIZE_MAX;
        for (size_t q = 0; q < ch.results.size(); ++q) {
            if (ch.results[q].first == trim(e->args[2])) j = q;
        }
        if (j == SIZE_MAX || !used_j.insert(j).second) {
            why = std::format("{}[{}] does not own a distinct loop accumulator", out, k);
            break;
        }
        auto z = f64_const(ch.iters[j].second);
        if (!z || dbits(*z) != 0) {
            why = std::format("accumulator {} does not start at +0.0", ch.iters[j].first);
            break;
        }
        auto bi = body_defs.find(trim(ycall->args[j]));
        const Def* b = bi == body_defs.end() ? nullptr : &bi->second;
        std::string vdata;
        double vc = 0;
        const bool okb = b && b->op == "ffma" && b->args.size() == 3 && trim(b->args[2]) == ch.iters[j].first && split(b, vdata, vc);
        auto vi = okb ? body_defs.find(trim(vdata)) : body_defs.end();
        const Def* lv = vi == body_defs.end() ? nullptr : &vi->second;
        if (!okb || !lv || lv->op != "load.vec" || lv->args.size() < 2 || trim(lv->args[0]) != sk || trim(lv->args[1]) != L->iv || dbits(vc) != ck) {
            why = std::format("loop term of {}[{}] is not ffma(load.vec({}, {}), {}, {})", out, k, sk, L->iv, coef[k], ch.iters[j].first);
            break;
        }
    }
    if (why.empty()) {
        const Stmt* ret = last_stmt(M.wave->body);
        auto rc = ret ? parse_call(ret->head) : std::nullopt;
        std::multiset<std::string> leaves;
        std::function<void(std::string_view, int)> tree = [&](std::string_view v, int depth) {
            const Def* d = def_of(v);
            if (depth < 64 && d && d->op == "fadd" && d->args.size() == 2) {
                tree(d->args[0], depth + 1);
                tree(d->args[1], depth + 1);
                return;
            }
            leaves.insert(std::string(trim(v)));
        };
        if (!rc || rc->name != "wave.return" || rc->args.size() != 1) why = "no wave.return";
        else tree(rc->args[0], 0);
        std::multiset<std::string> want_leaves;
        for (const auto& [k, sname] : stored) want_leaves.insert(sname);
        if (why.empty() && leaves != want_leaves) why = std::format("the result is not an fadd tree over the {} stored moments, each exactly once", *K);
    }
    if (!why.empty()) {
        fail(R, "tier1.p22_sum_reassoc", "@wave", why);
        return;
    }
    R.proofs.push_back(std::format("sum_reassoc isomorphism: {} moments {}[k] == reduce.add(ffma(load.vec(S[k mod {}], i), c[k], acc_k from +0.0) "
                                   "+ masked tail ffma) with every coefficient bit-equal to c == [..{} values], distinct accumulators; result == "
                                   "fadd tree over all {} moments exactly once",
                                   *K, out, srcs.size(), coef.size(), *K));
    ++R.obligations;
}

inline void tier1(const UnitModel& M, std::span<const XInst> X0, TierReport& R) {
    WfCounts W;
    tier1_structure(M, R, W);
    tier1_midpoint(M, R);
    // Phase 2.3 container units carry their own contract isomorphisms and a differential binding over every capacity /
    // dimension parameter (p23::tier1); the lower-bound search rules below are specific to Phase 2.2 search units.
    if (M.phase23()) {
        tier1_dispatch(M, X0, R, W);
        tier1_constants(M, X0, R);
        return;
    }
    const SearchContract SC = search_contract(M, R);
    if (SC.region >= 0) {
        R.proofs.push_back("lower-bound search contract isomorphism: ensures == sorted_ascending(A) implies (first index of key, or u64_max when "
                           "absent); evaluated on every sorted corpus run");
        ++R.obligations;
    }
    bool sum_contract = false;
    for (const std::string& e : M.ensures) sum_contract |= e.find("sum_reassoc(") != std::string::npos;
    if (sum_contract) tier1_sum_reassoc(M, R);
    tier1_dispatch(M, X0, R, W);
    tier1_constants(M, X0, R);
    DiffStats S;
    differential(M, X0, R, S, SC);
}

// =====================================================================================
// Tier 2: AIG + CDCL obligations
// =====================================================================================
// Symbolic walk of the @wave (inlining every call.direct): each memory access is proven in bounds under its path
// condition (enclosing wave.for ranges, wave.cond, wave.if / wave.switch arms, size requirements); every wave.while gets
// Houdini-inferred inductive invariants, a halving ranking function and a step-budget sufficiency proof.
class SymWalk {
public:
    SymWalk(const UnitModel& M, TierReport& R) : M_(M), R_(R) {}
    bv::BvSolver S;
    size_t proven = 0, accesses = 0, invariants = 0, ranked = 0, budgets = 0, calls = 0, bounded = 0;
    // Phase 2.3: proof.bounds witnesses proven at their program point, and the per-access results (head, region, proven)
    size_t witnesses = 0, witness_proven = 0;
    struct AccessLog {
        std::string head, region, index;
        bool store = false, proven = false;
    };
    std::vector<AccessLog> log;
    uint64_t sat_calls = 0;
    bool failed = false;
    // Phase 2.4: capability operations walked (buffer / length pairs proven inside their regions) and polls
    size_t cap_ops = 0, cap_buffers = 0, cap_buffers_proven = 0, cap_polls = 0;

    void run() {
        Frame F;
        F.types = value_types(M_.params, M_.wave->body);
        for (const Param& p : M_.params) {
            if (p.region) continue;
            F.env[p.name] = int_bits(p.type) ? bvs(fresh(p.name, p.type)) : SymV{};
        }
        for (const Param& p : M_.params) {
            if (!p.region) continue;
            SymRegion r{p.name, region_size(F, p.size_expr), p.elem_bytes, p.mut, p.elem};
            regs_.push_back(std::move(r));
            SymV v;
            v.k = SymV::Reg;
            v.region = int(regs_.size() - 1);
            F.env[p.name] = v;
        }
        // Phase 2.3: req proof.pow2(P) -- the FFI gate admits only P > 0 && (P & (P - 1)) == 0
        for (const std::string& p : M_.pow2) {
            auto it = F.env.find(p);
            if (it == F.env.end() || it->second.k != SymV::Bv) continue;
            path_.push_back(S.ne(it->second.b, c64(0)));
            path_.push_back(S.eq(S.and_(it->second.b, S.sub(it->second.b, c64(1))), c64(0)));
        }
        // req proof.size(N <= u64_max / k) facts
        for (const std::string& q : M_.size_reqs) {
            const size_t le = q.find("<=");
            if (le == std::string::npos) continue;
            const std::string lhs(trim(std::string_view(q).substr(0, le)));
            auto it = F.env.find(lhs);
            auto B = bound_value(trim(std::string_view(q).substr(le + 2)));
            if (it != F.env.end() && it->second.k == SymV::Bv && B) {
                path_.push_back(S.ule(it->second.b, c64(*B)));
                if (lhs == M_.trip_name()) trip_bound_ = *B;
            }
        }
        block(M_.wave->body, F, true);
    }

private:
    struct SymV {
        enum K : uint8_t { None, Bv, Reg, Vec, Mask } k = None;
        bv::BV b;
        int region = -1;
        std::array<bv::BV, 4> lanes{};
        std::array<bv::ALit, 4> m{};
    };
    struct SymRegion {
        std::string name;
        bv::BV size;
        uint32_t es = 8;
        bool mut = false;
        std::string elem;
    };
    struct Frame {
        std::map<std::string, SymV, std::less<>> env;
        std::map<std::string, std::string, std::less<>> types;
        int depth = 0;
    };
    const UnitModel& M_;
    TierReport& R_;
    std::vector<bv::ALit> path_;
    std::vector<SymRegion> regs_;
    bool emit_ = true;
    std::vector<SymV> yield_;
    std::optional<SymV> ret_;
    std::optional<bv::ALit> last_cond_;
    int fresh_ = 0;
    std::optional<uint64_t> trip_bound_;

    static SymV bvs(bv::BV b) {
        SymV v;
        v.k = SymV::Bv;
        v.b = std::move(b);
        return v;
    }
    bv::BV c64(uint64_t v) { return bv::BvSolver::constant(v, 64); }
    bv::BV fresh(const std::string& name, const std::string& ty) {
        const int bits = ty == "bool" ? 1 : int_bits(ty) ? int_bits(ty) : 64;
        bv::BV x = S.var(std::format("{}#{}", name, fresh_++), size_t(bits));
        return extend(x, is_signed_t(ty));
    }
    bv::BV extend(const bv::BV& x, bool sgn) {
        bv::BV r(64, bv::kFalse);
        for (size_t i = 0; i < 64; ++i) r[i] = i < x.size() ? x[i] : (sgn && !x.empty() ? x.back() : bv::kFalse);
        return r;
    }
    bv::BV canon(const bv::BV& v, const std::string& ty) {
        const int bits = ty == "bool" ? 1 : int_bits(ty);
        if (!bits || bits >= 64) return v;
        return extend(S.extract(v, 0, size_t(bits)), is_signed_t(ty));
    }
    static std::optional<uint64_t> bound_value(std::string_view e) {
        e = trim(e);
        uint64_t base = 0;
        std::string_view rest;
        if (e.starts_with("u64_max")) {
            base = UINT64_MAX;
            rest = trim(e.substr(7));
        } else if (e.starts_with("u32_max")) {
            base = UINT32_MAX;
            rest = trim(e.substr(7));
        } else {
            return parse_lit(e);
        }
        if (rest.empty()) return base;
        if (rest.starts_with("/")) {
            auto d = parse_lit(rest.substr(1));
            if (d && *d) return base / *d;
        }
        return std::nullopt;
    }
    bv::BV region_size(Frame& F, std::string_view e) {
        if (auto n = parse_lit(e)) return c64(*n);
        auto it = F.env.find(trim(e));
        if (it != F.env.end() && it->second.k == SymV::Bv) return it->second.b;
        return S.var(std::format("extent({})#{}", e, fresh_++), 64);
    }
    SymV val(Frame& F, std::string_view tok) {
        tok = trim(tok);
        if (auto it = F.env.find(tok); it != F.env.end()) return it->second;
        if (auto n = parse_lit(tok)) return bvs(c64(*n));
        if (tok == "true" || tok == "false") return bvs(c64(tok == "true" ? 1 : 0));
        if (auto e = arith_expr(tok)) {  // Phase 2.3 computed index / bound: exact u64 (mod 2^64) arithmetic
            bv::BV acc = c64(0);
            for (size_t t = 0; t < e->terms.size(); ++t) {
                std::optional<bv::BV> prod;
                std::optional<uint64_t> k = uint64_t(1);
                for (const std::string& f : e->terms[t]) {
                    if (auto lit = parse_lit(f)) {
                        *k *= *lit;
                        continue;
                    }
                    SymV v = val(F, f);
                    if (v.k != SymV::Bv || prod) return SymV{};  // at most one symbolic factor per product (linear)
                    prod = v.b;
                }
                const bv::BV term = prod ? (*k == 1 ? *prod : S.mul_const(*prod, *k)) : c64(*k);
                acc = e->neg[t] ? S.sub(acc, term) : S.add(acc, term);
            }
            return bvs(acc);
        }
        return SymV{};
    }
    std::string ty(Frame& F, std::string_view v) {
        auto it = F.types.find(trim(v));
        return it == F.types.end() ? std::string{} : it->second;
    }
    SymV typed_fresh(const std::string& name, const std::string& t) { return int_bits(t) ? bvs(fresh(name, t)) : SymV{}; }
    bool holds(bv::ALit claim) {
        S.clear_assumptions();
        for (bv::ALit a : path_) S.assume(a);
        const auto pr = S.prove(claim, "p22", 2'000'000);
        ++sat_calls;
        return pr.proven;
    }
    void oblige(bv::ALit claim, const std::string& what) {
        if (!emit_) return;
        S.clear_assumptions();
        for (bv::ALit a : path_) S.assume(a);
        const auto pr = S.prove(claim, what, 4'000'000);
        ++sat_calls;
        if (pr.proven) {
            ++proven;
            return;
        }
        failed = true;
        std::string cex;
        for (const auto& [n, v] : pr.counterexample) {
            if (cex.size() < 160) cex += std::format(" {}={}", n, v);
        }
        fail(R_, "tier2.p22_bounds", what, pr.refuted ? "counterexample:" + cex : "not proven within the conflict budget");
    }
    SymRegion* region(Frame& F, std::string_view tok) {
        SymV v = val(F, tok);
        return v.k == SymV::Reg && v.region >= 0 ? &regs_[size_t(v.region)] : nullptr;
    }
    std::optional<bv::BV> idx(Frame& F, std::string_view tok) {
        SymV v = val(F, tok);
        if (v.k != SymV::Bv) return std::nullopt;
        return v.b;
    }
    void access(Frame& F, const std::string& head, std::string_view rtok, std::string_view itok, uint64_t lanes, bool store) {
        SymRegion* r = region(F, rtok);
        auto i = idx(F, itok);
        ++accesses;
        if (!r || !i) {
            if (emit_) {
                failed = true;
                fail(R_, "tier2.p22_bounds", head, "region or index is not a tracked integer");
            }
            return;
        }
        if (store && !r->mut && emit_) {
            failed = true;
            fail(R_, "tier2.p22_bounds", head, std::format("store to read-only region {}", r->name));
        }
        bv::ALit c = S.ult(*i, r->size);
        if (lanes > 1) c = S.g.and_(c, S.uge(S.sub(r->size, *i), c64(lanes)));
        const size_t before = proven;
        const bool emitting = emit_;
        oblige(c, std::format("'{}': {} + {} <= |{}|", head, itok, lanes, r->name));
        if (emitting) log.push_back(AccessLog{head, r->name, std::string(trim(itok)), store, proven > before});
    }

    // Returns false when the block ended in wave.return.
    bool block(const std::vector<Stmt>& body, Frame& F, bool restore) {
        const size_t mark = path_.size();
        bool returned = false;
        for (size_t j = 0; j < body.size() && !returned; ++j) {
            const Stmt& s = body[j];
            const std::string& h = s.head;
            if (h.starts_with("proof.bounds(") && emit_) {
                // Phase 2.3: the witness itself, <idx> < <len>, holds bit-precisely at its program point
                auto c = parse_call(h);
                const std::string e = c && c->args.size() == 1 ? std::string(trim(c->args[0])) : std::string{};
                const size_t lt = e.find('<');
                ++witnesses;
                SymV lhs = lt == std::string::npos ? SymV{} : val(F, trim(std::string_view(e).substr(0, lt)));
                SymV rhs = lt == std::string::npos ? SymV{} : val(F, trim(std::string_view(e).substr(lt + 1)));
                if (lhs.k != SymV::Bv || rhs.k != SymV::Bv) {
                    failed = true;
                    fail(R_, "tier2.p23_bounds_witness", h, "the witness sides are not tracked integers");
                } else {
                    const size_t before = proven;
                    oblige(S.ult(lhs.b, rhs.b), std::format("'{}' witness", h));
                    witness_proven += proven > before;
                }
                continue;
            }
            if (h.starts_with("proof.") || h == "wave.else") continue;
            if (h.starts_with("wave.return(")) {
                auto c = parse_call(h);
                ret_ = c && c->args.size() == 1 ? val(F, c->args[0]) : SymV{};
                returned = true;
                continue;
            }
            if (h.starts_with("wave.yield(")) {
                yield_.clear();
                if (auto c = parse_call(h)) {
                    for (const auto& a : c->args) yield_.push_back(val(F, a));
                }
                continue;
            }
            if (h.starts_with("wave.cond(")) {
                auto c = parse_call(h);
                SymV v = c && c->args.size() == 1 ? val(F, c->args[0]) : SymV{};
                if (v.k == SymV::Bv) {
                    last_cond_ = S.ne(v.b, c64(0));
                    path_.push_back(*last_cond_);
                }
                continue;
            }
            if (h.starts_with("wave.for ")) {
                loop_for(s, F);
                continue;
            }
            if (h.starts_with("wave.while ")) {
                loop_while(s, F);
                continue;
            }
            if (h.starts_with("wave.if (")) {
                const Stmt* els = j + 1 < body.size() && body[j + 1].head == "wave.else" ? &body[j + 1] : nullptr;
                const CfHead ch = parse_cf_head(h);
                SymV c = val(F, cond_of(h));
                const bv::ALit lit = c.k == SymV::Bv ? S.ne(c.b, c64(0)) : S.g.input();
                const size_t m2 = path_.size();
                path_.push_back(lit);
                yield_.clear();
                block(s.body, F, true);
                const auto ty_then = yield_;
                path_.resize(m2);
                path_.push_back(bv::a_not(lit));
                yield_.clear();
                if (els) block(els->body, F, true);
                const auto ty_else = yield_;
                path_.resize(m2);
                for (size_t k = 0; k < ch.results.size(); ++k) {
                    const std::string& t = ch.results[k].second;
                    if (k < ty_then.size() && k < ty_else.size() && ty_then[k].k == SymV::Bv && ty_else[k].k == SymV::Bv) {
                        F.env[ch.results[k].first] = bvs(S.ite(lit, ty_then[k].b, ty_else[k].b));
                    } else {
                        F.env[ch.results[k].first] = typed_fresh(ch.results[k].first, t);
                    }
                }
                continue;
            }
            if (h.starts_with("wave.switch (")) {
                const CfHead ch = parse_cf_head(h);
                SymV t = val(F, cond_of(h));
                const size_t m2 = path_.size();
                std::vector<bv::ALit> taken;
                for (const Stmt& arm : s.body) {
                    path_.resize(m2);
                    if (arm.head.starts_with("wave.case ") && t.k == SymV::Bv) {
                        auto lit = parse_lit(std::string_view(arm.head).substr(10));
                        const bv::ALit e = S.eq(t.b, canon(c64(lit.value_or(0)), ty(F, cond_of(h))));
                        taken.push_back(e);
                        path_.push_back(e);
                    } else if (arm.head == "wave.default") {
                        for (bv::ALit e : taken) path_.push_back(bv::a_not(e));
                    }
                    block(arm.body, F, true);
                }
                path_.resize(m2);
                for (const auto& [v, rt] : ch.results) F.env[v] = typed_fresh(v, rt);
                continue;
            }
            if (auto c = parse_call(h, true); c && std::string_view(c->name).substr(0, c->name.find('<')) == "store.scalar" && c->args.size() == 3) {
                access(F, h, c->args[0], c->args[1], 1, true);
                continue;
            }
            if (h.starts_with("cap.")) {  // Phase 2.4 statement form (result discarded)
                if (auto c = parse_call(h)) cap_io(F, h, std::string_view(c->name).substr(4), c->args);
                continue;
            }
            if (auto c = parse_call(h, true); c && c->name == "struct.store_field" && c->args.size() == 4) {
                access(F, h, c->args[0], c->args[1], 1, true);
                field_check(F, h, c->args[0], c->args[2]);
                continue;
            }
            if (auto d = parse_def(h)) {
                def(*d, h, F);
                continue;
            }
        }
        if (restore) path_.resize(mark);
        return !returned;
    }

    void loop_for(const Stmt& s, Frame& F) {
        auto L = parse_loop(s.head);
        const CfHead ch = parse_cf_head(s.head);
        const size_t mark = path_.size();
        if (L) {
            bv::BV iv = S.var(L->iv + std::format("#{}", fresh_++), 64);
            SymV lb = val(F, L->lb), ub = val(F, L->ub);
            if (lb.k == SymV::Bv) path_.push_back(S.uge(iv, lb.b));
            if (ub.k == SymV::Bv) path_.push_back(S.ult(iv, ub.b));
            auto st = parse_lit(L->step);
            if (st && *st > 1 && std::has_single_bit(*st) && parse_lit(L->lb) == uint64_t(0)) {
                path_.push_back(S.eq(S.and_(iv, c64(*st - 1)), c64(0)));
            }
            F.env[L->iv] = bvs(iv);
        }
        for (const auto& [v, init] : ch.iters) F.env[v] = typed_fresh(v, ty(F, init));
        block(s.body, F, true);
        path_.resize(mark);
        for (size_t k = 0; k < ch.results.size(); ++k) {
            const std::string t = k < ch.iters.size() ? ty(F, ch.iters[k].second) : std::string{};
            F.env[ch.results[k].first] = typed_fresh(ch.results[k].first, t);
        }
    }

    void loop_while(const Stmt& s, Frame& F) {
        const CfHead ch = parse_cf_head(s.head);
        const size_t n = ch.iters.size();
        std::vector<bv::BV> init;
        bool all_bv = true;
        for (const auto& [v, i] : ch.iters) {
            SymV x = val(F, i);
            all_bv = all_bv && x.k == SymV::Bv;
            init.push_back(x.k == SymV::Bv ? x.b : c64(0));
        }
        uint64_t max_steps = 0;
        if (!s.body.empty()) {
            if (auto c = parse_call(s.body.front().head); c && c->args.size() == 1 && trim(c->args[0]).starts_with("max_steps = ")) {
                max_steps = parse_lit(trim(c->args[0]).substr(12)).value_or(0);
            }
        }
        // candidate invariants: v_i <= v_j and v_i <= init_j
        struct Cand {
            size_t i, j;
            bool vs_init;
        };
        std::vector<Cand> cands;
        if (all_bv) {
            for (size_t i = 0; i < n; ++i) {
                for (size_t j = 0; j < n; ++j) {
                    if (i != j && holds(S.ule(init[i], init[j]))) cands.push_back({i, j, false});
                    if (holds(S.ule(init[i], init[j]))) cands.push_back({i, j, true});
                }
            }
        }
        auto lit_of = [&](const Cand& c, const std::vector<bv::BV>& v) { return S.ule(v[c.i], c.vs_init ? init[c.j] : v[c.j]); };
        const bool emit_saved = emit_;
        std::vector<bv::BV> v(n);
        auto bind_fresh = [&]() {
            for (size_t k = 0; k < n; ++k) {
                v[k] = fresh(ch.iters[k].first, ty(F, ch.iters[k].second));
                F.env[ch.iters[k].first] = bvs(v[k]);
            }
        };
        // Houdini: drop candidates not preserved by one iteration (under the others + wave.cond)
        for (int round = 0; round < 16; ++round) {
            const size_t mark = path_.size();
            bind_fresh();
            for (const Cand& c : cands) path_.push_back(lit_of(c, v));
            emit_ = false;
            yield_.clear();
            block(s.body, F, false);
            emit_ = emit_saved;
            const auto y = yield_;
            std::vector<Cand> keep;
            bool changed = false;
            for (const Cand& c : cands) {
                std::vector<bv::BV> yv(n);
                bool ok = y.size() == n;
                for (size_t k = 0; ok && k < n; ++k) {
                    ok = y[k].k == SymV::Bv;
                    if (ok) yv[k] = y[k].b;
                }
                if (ok && holds(lit_of(c, yv))) keep.push_back(c);
                else changed = true;
            }
            path_.resize(mark);
            cands = keep;
            if (!changed) break;
        }
        invariants += cands.size();
        // final iteration: obligations, ranking, budget
        const size_t mark = path_.size();
        bind_fresh();
        for (const Cand& c : cands) path_.push_back(lit_of(c, v));
        last_cond_.reset();
        yield_.clear();
        const std::vector<bv::BV> v_entry = v;
        block(s.body, F, false);
        const auto y = yield_;
        // ranking: wave.cond(cmp.lt(a, b)) over two iters, rank b - a strictly decreases and halves
        std::optional<std::pair<size_t, size_t>> ab;
        std::map<std::string, Def, std::less<>> defs;
        for (const Stmt& b : s.body) {
            if (auto d = parse_def(b.head)) defs[d->lhs] = *d;
            if (auto c = parse_call(b.head); c && c->name == "wave.cond" && c->args.size() == 1) {
                auto it = defs.find(trim(c->args[0]));
                if (it != defs.end() && it->second.op == "cmp.lt" && it->second.args.size() == 2) {
                    for (size_t a = 0; a < n; ++a) {
                        for (size_t bb = 0; bb < n; ++bb) {
                            if (trim(it->second.args[0]) == ch.iters[a].first && trim(it->second.args[1]) == ch.iters[bb].first) ab = {a, bb};
                        }
                    }
                }
            }
        }
        const std::string where = std::format("'{}'", s.head);
        bool has_rank = ab && y.size() == n && y[ab->first].k == SymV::Bv && y[ab->second].k == SymV::Bv && all_bv;
        // A halving rank (binary search) is required only where the lower-bound search contract relies on the loop
        // leaving through wave.cond. Any other wave.while terminates by its hardware step budget alone: the counter
        // (max_steps, a constant or u64 parameter) is decremented on every back edge and exits at 0 (the IR semantics
        // include the same budget), so no ranking function is needed.
        bool search = false;
        // Phase 2.3 containers (e.g. the in-place Shell sort, whose contract also states sorted_ascending(..)) are no
        // lower-bound searches: their wave.while loops are bounded by the hardware step budget.
        for (const std::string& e : M_.ensures) search = search || (e.find("sorted_ascending(") != std::string::npos && !M_.phase23());
        if (has_rank && !search) {
            const auto [ia, ib] = *ab;
            const bv::BV rank = S.sub(v_entry[ib], v_entry[ia]);
            const bv::BV next = S.sub(y[ib].b, y[ia].b);
            const bool order = std::ranges::any_of(cands, [&](const Cand& c) { return !c.vs_init && c.i == ia && c.j == ib; });
            has_rank = order && holds(S.ult(next, rank)) && holds(S.ule(next, S.lshr(rank, 1)));
        }
        if (!has_rank && !search) {
            path_.resize(mark);
            ++bounded;
        } else if (!has_rank) {
            if (emit_) {
                failed = true;
                fail(R_, "tier2.p22_while_rank", where, "no ranking function: wave.cond must be cmp.lt(a, b) over two integer iter values");
            }
            path_.resize(mark);
        } else {
            const auto [ia, ib] = *ab;
            const bv::BV rank = S.sub(v_entry[ib], v_entry[ia]);
            const bv::BV next = S.sub(y[ib].b, y[ia].b);
            const bool has_order = std::ranges::any_of(cands, [&](const Cand& c) { return !c.vs_init && c.i == ia && c.j == ib; });
            if (!has_order && emit_) {
                failed = true;
                fail(R_, "tier2.p22_while_rank", where, std::format("{} <= {} is not an inductive invariant", ch.iters[ia].first, ch.iters[ib].first));
            }
            oblige(S.ult(next, rank), where + ": rank (hi - lo) strictly decreases");
            oblige(S.ule(next, S.lshr(rank, 1)), where + ": rank at least halves per iteration");
            path_.resize(mark);
            ++ranked;
            // budget: rank0 >> max_steps == 0 (each iteration halves the rank, so the loop exits through wave.cond)
            const bv::BV rank0 = S.sub(init[ib], init[ia]);
            if (max_steps == 0 && search) {
                if (emit_) {
                    failed = true;
                    fail(R_, "tier2.p22_while_budget", where, "the search loop needs a constant proof.terminates(max_steps = K)");
                }
            } else if (max_steps < 64 && search) {
                oblige(S.eq(S.lshr(rank0, size_t(max_steps)), c64(0)),
                       where + std::format(": step budget sufficiency (initial rank >> {} == 0 under the size requirements)", max_steps));
                ++budgets;
            } else {
                ++budgets;
            }
        }
        // after the loop: the invariants on the results and the exit condition a >= b
        for (size_t k = 0; k < ch.results.size(); ++k) {
            const std::string t = k < n ? ty(F, ch.iters[k].second) : std::string{};
            F.env[ch.results[k].first] = typed_fresh(ch.results[k].first, t);
        }
        if (ch.results.size() == n && all_bv) {
            std::vector<bv::BV> rv(n);
            for (size_t k = 0; k < n; ++k) rv[k] = F.env[ch.results[k].first].b;
            for (const Cand& c : cands) path_.push_back(lit_of(c, rv));
            if (ab) path_.push_back(S.uge(rv[ab->first], rv[ab->second]));
        }
    }

    // Phase 2.4: cap.<op>(...). Every (buffer, length) pair handed to the host lies inside the buffer's region, proven
    // bit-precisely under the path condition (UNSAT of len > |R| * es, with |R| * es not wrapping); a written buffer must
    // be a region_mut. The result is a fresh u64 constrained by the dispatcher contract (stdio_read / fs_read: u64_max or
    // at most the capacity); cap.watchdog_poll() is a fresh bool (any interleaving of the supervisor thread).
    SymV cap_io(Frame& F, const std::string& head, std::string_view name, const std::vector<std::string>& a0) {
        std::vector<std::string> a;
        for (const std::string& x : a0) {
            if (!trim(x).empty()) a.push_back(x);
        }
        if (name == "watchdog_poll") {
            ++cap_polls;
            return bvs(fresh("cap.watchdog_poll", "bool"));
        }
        ++cap_ops;
        const uint32_t op = cap_op_id(name);
        const std::string_view sig = cap_op_sig(op);
        if (op == 0 || sig.size() != a.size()) {
            if (emit_) {
                failed = true;
                fail(R_, "tier2.p24_cap_args", head, std::format("cap.{} is not a capability operation of the stated arity", name));
            }
            return SymV{};
        }
        std::optional<bv::BV> read_cap;
        for (size_t k = 0; k < sig.size(); ++k) {
            if (sig[k] == 'u') continue;
            SymRegion* r = region(F, a[k]);
            SymV len = k + 1 < a.size() ? val(F, a[k + 1]) : SymV{};
            ++cap_buffers;
            if (!r || len.k != SymV::Bv) {
                if (emit_) {
                    failed = true;
                    fail(R_, "tier2.p24_cap_bounds", head, std::format("argument {} is not a region with a tracked u64 length", k));
                }
                continue;
            }
            if (sig[k] == 'W' && !r->mut && emit_) {
                failed = true;
                fail(R_, "tier2.p24_cap_bounds", head, std::format("the host writes {} but it is a read-only region", r->name));
            }
            const uint64_t es = std::max<uint32_t>(r->es, 1);
            const bv::BV bytes = es == 1 ? r->size : S.mul_const(r->size, es);
            bv::ALit c = S.ule(len.b, bytes);
            if (es > 1) c = S.g.and_(c, S.ule(r->size, c64(UINT64_MAX / es)));
            const size_t before = proven;
            const bool emitting = emit_;
            oblige(c, std::format("'{}': length {} <= |{}| bytes", head, trim(a[k + 1]), r->name));
            if (emitting) cap_buffers_proven += proven > before;
            if (sig[k] == 'W') read_cap = len.b;
        }
        bv::BV res = fresh(std::format("cap.{}", name), "u64");
        if ((op == kOpStdioRead || op == kOpFsRead) && read_cap) {
            path_.push_back(S.g.or_(S.eq(res, c64(~uint64_t(0))), S.ule(res, *read_cap)));
        }
        return bvs(res);
    }

    void field_check(Frame& F, const std::string& head, std::string_view rtok, std::string_view field) {
        SymRegion* r = region(F, rtok);
        if (!r) return;
        const StructDecl* sd = M_.types.find_struct(r->elem);
        const StructField* fld = nullptr;
        if (sd) {
            for (const StructField& f : sd->fields) {
                if (f.name == trim(field)) fld = &f;
            }
        }
        if ((!fld || fld->offset + fld->size > r->es) && emit_) {
            failed = true;
            fail(R_, "tier2.p22_bounds", head, "field outside its element");
        }
    }

    void def(const Def& d, const std::string& head, Frame& F) {
        const std::string& op = d.op;
        const auto& a = d.args;
        const std::string T = d.type;
        auto B = [&](size_t k) -> std::optional<bv::BV> {
            if (k >= a.size()) return std::nullopt;
            SymV v = val(F, a[k]);
            if (v.k != SymV::Bv) return std::nullopt;
            return v.b;
        };
        auto put = [&](SymV v) { F.env[d.lhs] = std::move(v); };
        auto putb = [&](const bv::BV& b) { put(bvs(canon(b, T))); };
        if (op == "const.bool" && a.size() == 1 && (trim(a[0]) == "true" || trim(a[0]) == "false")) {
            putb(c64(trim(a[0]) == "true" ? 1 : 0));
            return;
        }
        if (op.starts_with("const.")) {
            auto v = a.size() == 1 ? parse_lit(a[0]) : std::nullopt;
            if (v && int_bits(T)) putb(c64(*v));
            else put(SymV{});
            return;
        }
        if ((op == "iadd" || op == "isub" || op == "bit.xor" || op == "bit.or" || op == "bit.and") && int_bits(T)) {
            auto x = B(0), y = B(1);
            if (!x || !y) return put(typed_fresh(d.lhs, T));
            putb(op == "iadd" ? S.add(*x, *y) : op == "isub" ? S.sub(*x, *y) : op == "bit.xor" ? S.xor_(*x, *y) : op == "bit.or" ? S.or_(*x, *y) : S.and_(*x, *y));
            return;
        }
        if (op == "imul" && a.size() == 2 && int_bits(T)) {  // by a literal: exact (mod 2^64) ; otherwise unconstrained
            const auto k0 = parse_lit(a[0]), k1 = parse_lit(a[1]);
            auto x = k1 ? B(0) : k0 ? B(1) : std::nullopt;
            if (!x) return put(typed_fresh(d.lhs, T));
            putb(S.mul_const(*x, k1 ? *k1 : *k0));
            return;
        }
        if ((op == "bit.shl" || op == "bit.shr") && int_bits(T)) {
            auto x = B(0);
            auto k = a.size() == 2 ? parse_lit(a[1]) : std::nullopt;
            if (!x || !k || *k >= 64) return put(typed_fresh(d.lhs, T));
            if (op == "bit.shl") putb(S.shl(*x, size_t(*k)));
            else putb(is_signed_t(T) ? S.ashr(*x, size_t(*k)) : S.lshr(*x, size_t(*k)));
            return;
        }
        if (op.starts_with("cmp.") && a.size() == 2) {
            auto x = B(0), y = B(1);
            if (!x || !y) return put(typed_fresh(d.lhs, "bool"));
            std::string t = ty(F, a[0]);
            if (t.empty()) t = ty(F, a[1]);
            const bool sg = is_signed_t(t);
            const std::string k = op.substr(4);
            bv::ALit r = k == "eq"   ? S.eq(*x, *y)
                         : k == "ne" ? S.ne(*x, *y)
                         : k == "lt" ? (sg ? S.slt(*x, *y) : S.ult(*x, *y))
                         : k == "le" ? (sg ? S.sle(*x, *y) : S.ule(*x, *y))
                         : k == "gt" ? (sg ? S.slt(*y, *x) : S.ugt(*x, *y))
                                     : (sg ? S.sle(*y, *x) : S.uge(*x, *y));
            put(bvs(S.ite(r, c64(1), c64(0))));
            return;
        }
        if (op == "select.scalar" && a.size() == 3) {
            auto c = B(0), x = B(1), y = B(2);
            if (!c || !x || !y) return put(typed_fresh(d.lhs, T));
            putb(S.ite(S.ne(*c, c64(0)), *x, *y));
            return;
        }
        if ((op == "cast.zext" || op == "cast.sext") && a.size() == 1) {
            auto x = B(0);
            if (!x) return put(typed_fresh(d.lhs, T));
            const std::string st = ty(F, a[0]);
            const int sw = int_bits(st) ? int_bits(st) : 64;
            putb(extend(S.extract(*x, 0, size_t(sw)), op == "cast.sext"));
            return;
        }
        if ((op == "idx.align_down" || op == "idx.rem") && a.size() == 2) {
            auto x = B(0);
            auto k = parse_lit(a[1]);
            if (!x || !k || !std::has_single_bit(*k)) return put(typed_fresh(d.lhs, T));
            putb(op == "idx.rem" ? S.and_(*x, c64(*k - 1)) : S.and_(*x, c64(~(*k - 1))));
            return;
        }
        if (op == "iota") {
            SymV v;
            v.k = SymV::Vec;
            for (size_t l = 0; l < 4; ++l) v.lanes[l] = c64(l);
            put(v);
            return;
        }
        if (op == "mask.lt_u64" && a.size() == 2) {
            SymV io = val(F, a[0]);
            auto r = B(1);
            if (io.k != SymV::Vec || !r) return put(SymV{});
            SymV m;
            m.k = SymV::Mask;
            for (size_t l = 0; l < 4; ++l) m.m[l] = S.ult(io.lanes[l], *r);
            put(m);
            return;
        }
        if (op == "load.scalar" && a.size() == 2) {
            access(F, head, a[0], a[1], 1, false);
            put(typed_fresh(d.lhs, T));
            return;
        }
        if ((op == "bit.ctz" || op == "bit.clz") && a.size() == 1 && int_bits(T)) {  // exact: a priority mux over the bits
            auto x = B(0);
            const int w = int_bits(ty(F, a[0])) ? int_bits(ty(F, a[0])) : int_bits(T);
            if (!x) return put(typed_fresh(d.lhs, T));
            bv::BV r = c64(uint64_t(w));
            for (int k = 0; k < w; ++k) {  // the last matching write wins: lowest set bit for ctz, highest for clz
                const int bit = op == "bit.ctz" ? w - 1 - k : k;
                r = S.ite((*x)[size_t(bit)], c64(uint64_t(op == "bit.ctz" ? bit : w - 1 - bit)), r);
            }
            putb(r);
            return;
        }
        // Opt-C1: the whole 32-byte window [i, i + 32) is proven inside |S| (UNSAT of i + 31 >= |S|, no wrap-around)
        if ((op == "byte.ascii_mask32" && a.size() == 2) || (op == "byte.eq_mask32" && a.size() == 3)) {
            access(F, head, a[0], a[1], 32, false);
            put(typed_fresh(d.lhs, T));
            return;
        }
        if (op == "load.vec" && a.size() >= 2) {
            access(F, head, a[0], a[1], 4, false);
            put(SymV{});
            return;
        }
        if (op == "load.masked" && a.size() == 3) {
            SymRegion* r = region(F, a[0]);
            auto base = B(1);
            SymV m = val(F, a[2]);
            ++accesses;
            if (!r || !base || m.k != SymV::Mask) {
                if (emit_) {
                    failed = true;
                    fail(R_, "tier2.p22_bounds", head, "masked load over an untracked region / base / mask");
                }
            } else {
                for (size_t l = 0; l < 4; ++l) {
                    const bv::BV e = S.add(*base, c64(l));
                    oblige(S.implies(m.m[l], S.g.and_(S.ult(e, r->size), S.uge(e, *base))), std::format("'{}': active lane {} inside |{}|", head, l, r->name));
                }
            }
            put(SymV{});
            return;
        }
        if (op == "struct.load_field" && a.size() == 3) {
            access(F, head, a[0], a[1], 1, false);
            field_check(F, head, a[0], a[2]);
            put(typed_fresh(d.lhs, T));
            return;
        }
        if (op.starts_with("cap.")) {  // Phase 2.4
            SymV r = cap_io(F, head, std::string_view(op).substr(4), a);
            put(r.k == SymV::Bv ? bvs(canon(r.b, T)) : typed_fresh(d.lhs, T));
            return;
        }
        if (op == "call.direct" && !a.empty()) {
            const UnitModel::Fn* fn = M_.find_fn(trim(a[0]));
            if (!fn || fn->params.size() + 1 != a.size() || F.depth >= 16) return put(typed_fresh(d.lhs, T));
            ++calls;
            Frame G;
            G.depth = F.depth + 1;
            G.types = value_types(fn->params, fn->dir->body);
            for (size_t k = 0; k < fn->params.size(); ++k) G.env[fn->params[k].name] = val(F, a[k + 1]);
            const auto saved_ret = ret_;
            const auto saved_y = yield_;
            ret_.reset();
            block(fn->dir->body, G, true);
            SymV r = ret_ ? *ret_ : SymV{};
            ret_ = saved_ret;
            yield_ = saved_y;
            put(r.k == SymV::Bv ? bvs(canon(r.b, T)) : typed_fresh(d.lhs, T));
            return;
        }
        put(typed_fresh(d.lhs, T));  // imul / checked division / fp: an unconstrained value of the right width
    }
};

// ---- machine-code helpers shared by Tier 2 / Tier 3 ----
struct FrameShape {
    uint16_t pushed = 0;        // GPR mask pushed by the prologue
    std::vector<int> push_order;
    uint32_t frame = 0;         // sub rsp, F
    size_t prologue_end = 0;    // first instruction after the prologue (pushes, sub, xmm saves)
    std::map<int, int64_t> xmm_saves;  // xmm r -> rsp displacement
    std::string error;
};
inline bool is_push(const XInst& x) { return !x.vex && !x.two_byte && x.op >= 0x50 && x.op <= 0x57; }
inline bool is_pop(const XInst& x) { return !x.vex && !x.two_byte && x.op >= 0x58 && x.op <= 0x5F; }
inline bool is_rsp_imm(const XInst& x, int digit) {
    return !x.vex && !x.two_byte && (x.op == 0x81 || x.op == 0x83) && x.digit == digit && !x.mem && x.rm == 4 && x.opsize == 64 && x.has_imm;
}
inline bool is_xmm_slot_move(const XInst& x, uint8_t opc) {  // vmovaps [rsp+d], xmm / vmovaps xmm, [rsp+d]
    return is_vex_op(x, 1, 0, opc) && !x.L && x.mem && x.m.base == 4 && x.m.index < 0 && x.reg >= 6 && x.reg <= 15;
}
inline FrameShape frame_shape(std::span<const XInst> X) {
    FrameShape f;
    size_t i = 0;
    while (i < X.size() && is_push(X[i])) {
        f.pushed |= uint16_t(1u << X[i].embedded);
        f.push_order.push_back(X[i].embedded);
        ++i;
    }
    if (i < X.size() && is_rsp_imm(X[i], 5)) {
        f.frame = uint32_t(X[i].imm);
        ++i;
    }
    while (i < X.size() && is_xmm_slot_move(X[i], 0x29)) {
        if (!f.xmm_saves.emplace(X[i].reg, X[i].m.disp).second) f.error = std::format("xmm{} saved twice", X[i].reg);
        ++i;
    }
    f.prologue_end = i;
    return f;
}
inline bool writes_rsp(const XInst& x) {
    if (x.vex) return false;
    if (is_push(x) || is_pop(x)) return true;
    if (x.call || x.flow == Flow::Ret) return false;  // balanced by construction (checked by Tier 3 interpretation)
    return (gpr_defs(x) >> 4) & 1u;
}
inline size_t access_width(const XInst& x) {
    if (x.vex) {
        if (x.map == 1 && (x.opc == 0x10 || x.opc == 0x11) && x.pp >= 2) return x.pp == 3 ? 8 : 4;
        if (x.map == 1 && (x.opc == 0x6E || x.opc == 0x7E)) return x.W ? 8 : 4;
        if (x.map == 2 && (x.opc == 0x19 || x.opc == 0x59)) return 8;
        if (x.map == 2 && (x.opc == 0x18 || x.opc == 0x58)) return 4;
        if (x.map == 2 && x.opc == 0x78) return 1;
        return x.L ? 32 : 16;
    }
    return size_t(std::max(8, x.opsize) / 8);
}

inline void tier2_machine(const UnitModel& M, std::span<const XInst> X0, TierReport& R) {
    const auto spans = span_views(M, X0);
    bv::BvSolver S;
    size_t proven = 0, guards = 0, slots = 0, callsites = 0;
    auto c64 = [](uint64_t v) { return bv::BvSolver::constant(v, 64); };
    auto prove = [&](bv::ALit claim, const std::vector<bv::ALit>& assume, const std::string& code, const std::string& where, const std::string& what) {
        S.clear_assumptions();
        for (bv::ALit a : assume) S.assume(a);
        const auto pr = S.prove(claim, what, 2'000'000);
        if (pr.proven) {
            ++proven;
            return true;
        }
        std::string cex;
        for (const auto& [n, v] : pr.counterexample) {
            if (cex.size() < 160) cex += std::format(" {}=0x{:x}", n, v);
        }
        fail(R, code, where, what + (pr.refuted ? ": counterexample" + cex : ": not proven"));
        return false;
    };
    for (const SpanView& sv : spans) {
        const auto& X = sv.X;
        std::set<int64_t> targets;
        for (const XInst& x : X) {
            if (x.flow == Flow::Jcc || x.flow == Flow::Jmp) targets.insert(x.target);
        }
        // ---- (a) #DE freedom of every div / idiv: path-sensitive guard window, proven by SAT ----
        for (size_t k = 0; k < X.size(); ++k) {
            const XInst& dv = X[k];
            if (dv.vex || dv.two_byte || dv.op != 0xF7 || (dv.digit != 6 && dv.digit != 7)) continue;
            const bool sg = dv.digit == 7;
            const std::string where = at(dv);
            // 64-bit (rdx:rax / r64) and 32-bit (edx:eax / r32, i32 / u32 checked ops) forms share one window model;
            // every flag / register fact of a 32-bit instruction is taken over its low 32 bits.
            const int w = dv.opsize;
            if (dv.mem || (w != 64 && w != 32) || dv.rm == 0 || dv.rm == 2) {
                fail(R, "tier2.p22_div_guard", where, "divisor must be a 64- or 32-bit register other than rax / rdx");
                continue;
            }
            const uint64_t wmask = w == 64 ? ~uint64_t(0) : 0xFFFFFFFFull;
            auto lo = [&](const bv::BV& v) { return w == 64 ? v : S.and_(v, c64(wmask)); };
            size_t st = k;
            while (st > 0 && k - st < 12) {
                --st;
                const XInst& t = X[st];
                if (is_test(t) && !t.mem && (t.op == 0x85) && t.reg == dv.rm && t.rm == dv.rm && t.opsize == w) break;
            }
            const XInst& t0 = X[st];
            if (!(is_test(t0) && !t0.mem && t0.op == 0x85 && t0.reg == dv.rm && t0.rm == dv.rm && t0.opsize == w)) {
                fail(R, "tier2.p22_div_guard", where, "no `test d, d` zero guard dominating the division");
                continue;
            }
            bool single_entry = true;
            for (size_t q = st + 1; q <= k; ++q) {
                if (!targets.count(int64_t(X[q].offset))) continue;
                for (size_t z = 0; z < X.size(); ++z) {
                    if ((X[z].flow == Flow::Jcc || X[z].flow == Flow::Jmp) && X[z].target == int64_t(X[q].offset) && (z < st || z > k)) single_entry = false;
                }
            }
            if (!single_entry) {
                fail(R, "tier2.p22_div_guard", where, "the guard window is entered from outside its zero test");
                continue;
            }
            // forward symbolic execution of the window
            std::array<bv::BV, 16> r0;
            for (int g = 0; g < 16; ++g) r0[size_t(g)] = S.var(std::format("{}@{:x}", reg_name(g), dv.offset), 64);
            struct PathSt {
                size_t i;
                std::array<bv::BV, 16> r;
                bv::ALit zf;
                bv::ALit pc;
            };
            std::vector<PathSt> work{{st, r0, bv::kFalse, bv::kTrue}};
            bv::ALit reach_bad = bv::kFalse;
            bool unsupported = false;
            size_t paths = 0;
            while (!work.empty() && !unsupported) {
                PathSt p = work.back();
                work.pop_back();
                while (p.i < k && !unsupported) {
                    const XInst& x = X[p.i];
                    if (x.flow == Flow::Jcc) {
                        if (x.cc != 4 && x.cc != 5) {
                            unsupported = true;
                            break;
                        }
                        const bv::ALit take = x.cc == 4 ? p.zf : bv::a_not(p.zf);
                        auto it = std::find_if(X.begin(), X.end(), [&](const XInst& y) { return int64_t(y.offset) == x.target; });
                        const size_t ti = size_t(it - X.begin());
                        if (it != X.end() && ti > p.i && ti <= k) {
                            PathSt q = p;
                            q.i = ti;
                            q.pc = S.g.and_(p.pc, take);
                            work.push_back(q);
                        }  // else: the taken edge leaves the window (never reaches the division)
                        p.pc = S.g.and_(p.pc, bv::a_not(take));
                        ++p.i;
                        continue;
                    }
                    if (x.flow != Flow::Seq || x.call) {
                        unsupported = x.flow != Flow::Jmp;
                        if (x.flow == Flow::Jmp) p.pc = bv::kFalse;  // leaves the window
                        break;
                    }
                    // 32-bit operand forms compare / define the low 32 bits (register writes zero-extend).
                    auto lo32 = [&](const bv::BV& v) { return S.and_(v, c64(0xFFFFFFFFull)); };
                    auto part = [&](const XInst& q, const bv::BV& v) { return q.opsize == 32 ? lo32(v) : v; };
                    const bool w_ok = x.opsize == 64 || x.opsize == 32;
                    if (is_test(x) && !x.mem && x.op == 0x85 && w_ok) {
                        p.zf = S.eq(part(x, S.and_(p.r[size_t(x.rm)], p.r[size_t(x.reg)])), c64(0));
                    } else if (alu_kind(x) == 7 && !x.mem && w_ok && x.has_imm && x.op >= 0x80) {
                        p.zf = S.eq(part(x, p.r[size_t(x.rm)]), part(x, c64(uint64_t(x.imm))));
                    } else if (alu_kind(x) == 7 && !x.mem && w_ok && (x.op == 0x39 || x.op == 0x3B)) {
                        p.zf = S.eq(part(x, p.r[size_t(x.rm)]), part(x, p.r[size_t(x.reg)]));
                    } else if (!x.two_byte && x.op >= 0xB8 && x.op <= 0xBF && x.has_imm) {
                        p.r[size_t(x.embedded)] = c64(x.W ? uint64_t(x.imm) : uint64_t(uint32_t(x.imm)));
                    } else if (!x.two_byte && x.op == 0xC7 && !x.mem && x.has_imm) {
                        p.r[size_t(x.rm)] = c64(x.opsize == 64 ? uint64_t(x.imm) : uint64_t(uint32_t(x.imm)));
                    } else if (!x.two_byte && (x.op == 0x89 || x.op == 0x8B) && !x.mem && w_ok) {
                        if (x.op == 0x89) p.r[size_t(x.rm)] = part(x, p.r[size_t(x.reg)]);
                        else p.r[size_t(x.reg)] = part(x, p.r[size_t(x.rm)]);
                    } else if (alu_kind(x) == 6 && !x.mem && x.op == 0x31 && x.reg == x.rm) {
                        p.r[size_t(x.rm)] = c64(0);
                        p.zf = bv::kTrue;
                    } else if (!x.two_byte && x.op == 0x99 && x.W) {
                        p.r[2] = S.ite(p.r[0].back(), c64(~uint64_t(0)), c64(0));
                    } else if (!x.two_byte && x.op == 0x99 && !x.W && !x.o66) {  // cdq: edx = sign of eax (upper half zeroed)
                        p.r[2] = S.ite(S.ne(S.and_(p.r[0], c64(0x80000000ull)), c64(0)), c64(0xFFFFFFFFull), c64(0));
                    } else if (x.mnemonic == "nop" || (x.two_byte && x.op2 == 0x1F)) {
                    } else {
                        unsupported = true;
                        break;
                    }
                    ++p.i;
                }
                if (unsupported || p.i != k) continue;
                ++paths;
                const bv::BV d = lo(p.r[size_t(dv.rm)]);
                const bv::BV a = lo(p.r[0]);
                const uint64_t int_min = w == 64 ? uint64_t(1) << 63 : uint64_t(1) << 31;
                bv::ALit bad = S.eq(d, c64(0));
                if (sg) bad = S.g.or_(bad, S.g.and_(S.eq(a, c64(int_min)), S.eq(d, c64(wmask))));
                else bad = S.g.or_(bad, S.ne(lo(p.r[2]), c64(0)));
                reach_bad = S.g.or_(reach_bad, S.g.and_(p.pc, bad));
            }
            if (unsupported) {
                fail(R, "tier2.p22_div_guard", where, "the guard window contains an instruction outside the guard-idiom model");
                continue;
            }
            if (prove(bv::a_not(reach_bad), {}, "tier2.p22_div_guard", where,
                      std::format("{}: every path reaching it has divisor != 0{} ({} paths)", dv.mnemonic,
                                  sg ? (w == 64 ? " and !(rax == INT64_MIN and divisor == -1)" : " and !(eax == INT32_MIN and divisor == -1)")
                                     : (w == 64 ? " and rdx == 0" : " and edx == 0"),
                                  paths))) {
                ++guards;
            }
        }
        // ---- (b) frame: spill-slot confinement / alignment and call-site alignment ----
        const FrameShape fs = frame_shape(X);
        const bool entry = sv.offset == 0;
        if (!fs.error.empty()) fail(R, "tier2.p22_frame", sv.name, fs.error);
        const uint32_t P = uint32_t(std::popcount(fs.pushed));
        const uint32_t XS = uint32_t(fs.xmm_saves.size());
        if (entry && M.cert_spill && (fs.pushed != M.cert_gprs || fs.frame != M.cert_frame || XS != uint32_t(std::popcount(M.cert_xmms)))) {
            fail(R, "tier2.p22_frame", sv.name,
                 std::format("prologue (gprs 0x{:x}, frame {}, {} xmm) != certificate (gprs 0x{:x}, frame {}, {} xmm)", fs.pushed, fs.frame, XS, M.cert_gprs,
                             M.cert_frame, std::popcount(M.cert_xmms)));
        }
        if ((8 + 8 * P + fs.frame) % 16 != 0 && (fs.frame || std::ranges::any_of(X, [](const XInst& x) { return x.call; }))) {
            fail(R, "tier2.p22_frame", sv.name, std::format("(8 + 8*{} + {}) % 16 != 0", P, fs.frame));
        }
        for (const auto& [r, d] : fs.xmm_saves) {
            if (d < 0 || d % 16 != 0 || d + 16 > int64_t(16 * XS)) fail(R, "tier2.p22_frame", sv.name, std::format("xmm{} saved at [rsp+{}] outside [0, {})", r, d, 16 * XS));
        }
        // rsp is written only by the prologue and the epilogue (pops / add rsp, F immediately before ret)
        for (size_t i = fs.prologue_end; i < X.size(); ++i) {
            if (!writes_rsp(X[i])) continue;
            bool epi = false;
            size_t j = i;
            while (j < X.size() && (is_pop(X[j]) || is_rsp_imm(X[j], 0))) ++j;
            epi = j < X.size() && X[j].flow == Flow::Ret;
            if (!epi) fail(R, "tier2.p22_frame", at(X[i]), "rsp written outside the prologue / epilogue");
        }
        const bv::BV rsp0 = S.var(std::format("rsp0@{}", sv.name), 64);
        const bv::ALit abi_align = S.eq(S.and_(rsp0, c64(15)), c64(8));  // just after a call: rsp == 8 (mod 16)
        const bv::BV fbase = S.sub(rsp0, c64(8ull * P + fs.frame));
        uint64_t scratch_hi = 0;
        for (size_t i = 0; i < X.size(); ++i) {
            const XInst& x = X[i];
            if (x.call) {
                ++callsites;
                prove(S.eq(S.and_(fbase, c64(15)), c64(0)), {abi_align}, "tier2.p22_call_align", at(x), "call site: rsp == 0 (mod 16)");
                bool lands = false;
                for (size_t j = 1; j < spans.size(); ++j) lands = lands || x.target == int64_t(spans[j].offset);
                lands = lands || (M.cap_gate && x.target == int64_t(M.cap_gate_off));  // Phase 2.4: the sealed __jot_cap_gate
                prove(lands ? bv::kTrue : bv::kFalse, {}, "tier2.p22_call_target", at(x), std::format("E8 target 0x{:x} == a helper span entry", x.target));
                continue;
            }
            if (!x.mem || x.m.base != 4 || is_push(x) || is_pop(x)) continue;
            if (x.m.index >= 0) {
                fail(R, "tier2.p22_frame", at(x), "indexed stack access");
                continue;
            }
            const size_t w = access_width(x);
            const bv::BV addr = S.add(fbase, c64(uint64_t(x.m.disp)));
            const bv::BV off = S.sub(addr, fbase);
            const bool xmm_slot = (is_xmm_slot_move(x, 0x29) || is_xmm_slot_move(x, 0x28)) && fs.xmm_saves.count(x.reg) && fs.xmm_saves.at(x.reg) == x.m.disp;
            const bool aligned_op = x.vex && x.map == 1 && (x.opc == 0x28 || x.opc == 0x29);
            bv::ALit claim;
            if (xmm_slot) {
                claim = S.ule(S.add(off, c64(16)), c64(16ull * XS));
            } else {
                claim = S.g.and_(S.uge(off, c64(16ull * XS)), S.ule(S.add(off, c64(w)), c64(fs.frame)));
                scratch_hi = std::max<uint64_t>(scratch_hi, uint64_t(x.m.disp) + w);
            }
            if (aligned_op) claim = S.g.and_(claim, S.eq(S.and_(addr, c64(w - 1)), c64(0)));
            if (prove(claim, {abi_align}, "tier2.p22_spill_slot", at(x),
                      xmm_slot ? std::format("xmm{} save slot [rsp+{}] inside [0, {}) and 16-byte aligned", x.reg, x.m.disp, 16 * XS)
                               : std::format("spill [rsp+{}] ({} B) inside the scratch area [{}, {}){}", x.m.disp, w, 16 * XS, fs.frame,
                                             aligned_op ? ", aligned" : ""))) {
                ++slots;
            }
        }
        if (entry && M.spill_auto && scratch_hi > 16ull * XS && scratch_hi - 16ull * XS > M.spill_max_scratch) {
            fail(R, "tier2.p22_spill_slot", sv.name, std::format("{} scratch bytes exceed abi.spill_frame(auto, max_scratch={})", scratch_hi - 16ull * XS, M.spill_max_scratch));
        }
    }
    R.proofs.push_back(std::format("Phase 2.2 machine SAT: {} div / idiv guard windows #DE-free on every path, {} rsp-relative accesses confined "
                                   "(saved xmm slots in [0, 16X), spills in [16X, frame), aligned forms aligned under rsp0 == 8 mod 16), {} call "
                                   "sites 16-byte aligned and landing on a helper entry ({} UNSAT proofs)",
                                   guards, slots, callsites, proven));
    ++R.obligations;
}

inline void tier2(const UnitModel& M, std::span<const XInst> X0, TierReport& R, std::vector<SymWalk::AccessLog>* log = nullptr,
                  std::pair<size_t, size_t>* witnesses = nullptr) {
    SymWalk W(M, R);
    W.run();
    if (log) *log = W.log;
    if (witnesses) *witnesses = {W.witnesses, W.witness_proven};
    if (!W.failed) {
        R.proofs.push_back(std::format("Phase 2.2 IR bounds: {} region accesses (incl. {} inlined call.direct bodies) proven in bounds under their "
                                       "path conditions; {} wave.while: {} Houdini invariants, halving ranking, {} step-budget sufficiency proofs; "
                                       "{} wave.while bounded by the hardware step budget alone ({} SAT obligations, {} solver calls)",
                                       W.accesses, W.calls, W.ranked, W.invariants, W.budgets, W.bounded, W.proven, W.sat_calls));
        ++R.obligations;
        if (M.phase24()) {
            R.proofs.push_back(std::format("Phase 2.4 capability buffers: {} cap.<io op>(...) walked, {}/{} (buffer, length) pairs proven "
                                           "len <= |region| bytes bit-precisely (UNSAT of the negation under the path condition; written "
                                           "buffers are region_mut); results constrained by the dispatcher contract; {} cap.watchdog_poll() "
                                           "modeled as unconstrained bools",
                                           W.cap_ops, W.cap_buffers_proven, W.cap_buffers, W.cap_polls));
            ++R.obligations;
        }
    }
    tier2_machine(M, X0, R);
}

// =====================================================================================
// Tier 3: per-span CFG, SESE reconvergence, step budget, call graph and frame restoration
// =====================================================================================
// A hardware counted loop `dec r ; jnz header`; `sole`: the counter r is written nowhere else in the loop body. Its
// initial value is a `mov r, imm` constant (`konst`), or traced through register copies to an @axiom parameter
// (`param`: its entry register or its KernelCtx argument slot), or computed (`derived`: e.g. a saturating P + K / P * K).
struct CounterLoop {
    size_t jnz = 0;  // instruction index of the back-edge jnz
    bool sole = false;
    std::optional<uint64_t> konst;
    std::string param;
    bool derived = false;
};
// The only instruction of the span that may write [rsp + disp, rsp + disp + 8), when it is a `mov [rsp + disp], r64` after the
// prologue's last rsp adjustment and before the first branch, call and branch target of the span.
inline std::optional<size_t> entry_slot_store(std::span<const XInst> X, int64_t disp) {
    int64_t first_target = INT64_MAX;
    for (const XInst& x : X) {
        if (x.flow == Flow::Jcc || x.flow == Flow::Jmp) first_target = std::min(first_target, x.target);
    }
    std::optional<size_t> store;
    bool straight = true;  // still inside the entry prefix
    for (size_t q = 0; q < X.size(); ++q) {
        const XInst& x = X[q];
        straight = straight && x.flow == Flow::Seq && !x.call && int64_t(x.offset) < first_target;
        if (store && straight && ((gpr_defs(x) >> 4) & 1u)) return std::nullopt;  // rsp moves after the store
        if (!x.mem || x.m.base != 4) continue;
        const bool reads = !x.two_byte && !x.vex && (x.op == 0x8B || x.op == 0x3B || x.op == 0x85 || x.op == 0x39);
        if (x.m.index < 0 && (x.m.disp + 32 <= disp || x.m.disp >= disp + 8)) continue;  // disjoint from the slot (no access is wider)
        if (reads) continue;
        const bool is_store = !x.two_byte && !x.vex && x.op == 0x89 && x.opsize == 64 && x.m.index < 0 && x.m.disp == disp;
        if (is_store && straight && !store) {
            store = q;
            continue;
        }
        // any other access that may write the slot, or a second store of it
        if (!x.two_byte && !x.vex && x.op == 0x89 && x.opsize == 64 && x.m.index < 0 && x.m.disp + 8 <= disp) continue;
        return std::nullopt;
    }
    return store;
}
inline std::vector<CounterLoop> counter_loops(const UnitModel& M, std::span<const XInst> X, bool entry, const UnitModel::Fn* fn = nullptr) {
    std::vector<CounterLoop> out;
    // Phase 2.3: KernelCtx reloads through the entry's prologue copy of r9 (see ctx_alias_regs)
    const uint16_t alias = entry ? ctx_alias_regs(M, X) : uint16_t(0);
    static constexpr int kFnArgRegs[4] = {1, 2, 8, 9};  // @fn internal convention: rcx, rdx, r8, r9 (positional)
    for (size_t i = 1; i < X.size(); ++i) {
        const XInst& j = X[i];
        if (j.flow != Flow::Jcc || j.cc != 5 || j.target > int64_t(j.offset) || !is_dec(X[i - 1]) || X[i - 1].mem) continue;
        const int r = X[i - 1].rm;
        size_t h = 0;
        while (h < X.size() && int64_t(X[h].offset) != j.target) ++h;
        if (h >= i) continue;
        CounterLoop L;
        L.jnz = i;
        L.sole = true;
        for (size_t q = h; q + 1 < i; ++q) L.sole = L.sole && !((gpr_defs(X[q]) >> r) & 1u);
        int reg = r;
        size_t from = h;
        for (int hop = 0; hop < 8; ++hop) {
            std::optional<size_t> d;
            for (size_t q = from; q-- > 0;) {
                if (X[q].flow == Flow::Jmp && q + 1 < X.size()) {
                    // control never falls through here: the code below is entered by a branch, so the text between
                    // that branch and this jmp (the other arm of a wave.if) defines nothing for it
                    size_t b = q;
                    while (b > 0 && !(X[b - 1].flow == Flow::Jcc && X[b - 1].target == int64_t(X[q + 1].offset))) --b;
                    if (b > 0) {
                        q = b;  // resume at that branch
                        continue;
                    }
                }
                if ((gpr_defs(X[q]) >> reg) & 1u) {
                    d = q;
                    break;
                }
            }
            if (!d) {  // the entry value of reg: a register-passed @axiom parameter
                if (entry) {
                    for (const auto& [name, g] : M.reg_in) {
                        if (int(g) == reg && M.param_index(name) >= 0) L.param = name;
                    }
                } else if (fn) {
                    // Phase 2.3: an @fn helper budget max_steps = P over its own u64 parameter P (positional GPR argument)
                    for (size_t k = 0; k < 4 && k < fn->params.size(); ++k) {
                        const Param& fp = fn->params[k];
                        if (kFnArgRegs[k] == reg && !fp.region && fp.type == "u64") L.param = fn->name + "." + fp.name;
                    }
                }
                break;
            }
            const XInst& x = X[*d];
            if (!x.two_byte && !x.vex && x.op >= 0xB8 && x.op <= 0xBF && x.has_imm) {
                L.konst = x.W ? uint64_t(x.imm) : uint64_t(uint32_t(x.imm));
                break;
            }
            if (!x.two_byte && !x.vex && x.op == 0xC7 && x.W && !x.mem && x.has_imm) {  // mov r64, simm32
                L.konst = uint64_t(x.imm);
                break;
            }
            if (!x.two_byte && !x.vex && (x.op == 0x89 || x.op == 0x8B) && !x.mem && x.opsize == 64) {
                reg = x.op == 0x89 ? x.reg : x.rm;
                from = *d;
                continue;
            }
            if (entry && !x.two_byte && !x.vex && x.op == 0x8B && x.mem && x.opsize == 64 && x.m.index < 0 && x.m.disp >= abi::kCtxArgOffset &&
                (x.m.disp - abi::kCtxArgOffset) % 8 == 0) {
                const size_t pi = size_t((x.m.disp - abi::kCtxArgOffset) / 8);
                bool ctx = x.m.base >= 0 && ((alias >> x.m.base) & 1u);
                for (const auto& [name, g] : M.reg_in) ctx = ctx || (name == "ctx" && int(g) == x.m.base);
                if (ctx && pi < M.params.size()) L.param = M.params[pi].name;
                break;
            }
            // a reload of a spill slot written exactly once, by a 64-bit register store in the straight-line entry prefix
            // (it dominates every later instruction): continue at that store
            if (!x.two_byte && !x.vex && x.op == 0x8B && x.mem && x.opsize == 64 && x.m.base == 4 && x.m.index < 0) {
                if (auto w = entry_slot_store(X, x.m.disp); w && *w < *d) {
                    reg = X[*w].reg;
                    from = *w;
                    continue;
                }
            }
            L.derived = true;
            break;
        }
        if (!L.konst && L.param.empty()) L.derived = true;
        out.push_back(L);
    }
    return out;
}

inline void tier3(const UnitModel& M, std::span<const XInst> X0, TierReport& R) {
    const auto spans = span_views(M, X0);
    size_t diamonds = 0, budget_loops = 0, blocks = 0;
    std::vector<uint64_t> mc_budgets;
    std::map<std::string, size_t> mc_param_budgets;  // register-initialized counters by @axiom parameter
    size_t mc_derived = 0;
    std::vector<FrameShape> shapes;
    std::vector<std::vector<size_t>> callees(spans.size());
    for (size_t si = 0; si < spans.size(); ++si) {
        const SpanView& sv = spans[si];
        const auto& X = sv.X;
        Cfg G;
        std::string err;
        if (X.empty() || !G.build(X, err)) {
            fail(R, "tier3.p22_cfg", sv.name, err.empty() ? "empty span" : err);
            shapes.push_back({});
            continue;
        }
        const size_t nb = G.blocks.size();
        blocks += nb;
        // reaches a ret
        std::vector<bool> rr(nb, false);
        std::vector<size_t> st;
        for (size_t b = 0; b < nb; ++b) {
            if (X[G.blocks[b].last].flow == Flow::Ret) {
                rr[b] = true;
                st.push_back(b);
            }
        }
        while (!st.empty()) {
            const size_t b = st.back();
            st.pop_back();
            for (size_t p : G.blocks[b].pred) {
                if (!rr[p]) {
                    rr[p] = true;
                    st.push_back(p);
                }
            }
        }
        std::vector<std::vector<size_t>> fwd(nb);
        size_t back = 0;
        const std::vector<CounterLoop> counted = counter_loops(M, X, si == 0, si == 0 ? nullptr : M.find_fn(sv.name));
        for (size_t b = 0; b < nb; ++b) {
            if (!G.blocks[b].reachable) continue;
            if (!rr[b]) fail(R, "tier3.p22_cfg", at(X[G.blocks[b].first]), std::format("{}: block cannot reach ret", sv.name));
            for (size_t s : G.blocks[b].succ) {
                if (G.dominates(s, b)) {
                    ++back;
                    // An @fn helper may loop only through a hardware step-budget counter (`dec r ; jnz header`, r written
                    // nowhere else in the loop, initialized from a constant): each helper wave.while is then bounded by
                    // its proof.terminates(max_steps = K), bound to the IR below like every entry budget.
                    const size_t last = G.blocks[b].last;
                    // Phase 2.3: or a counter initialized from one of the helper's own u64 parameters (max_steps = P, bound
                    // to the helper's IR budgets by name below).
                    const bool budgeted = std::ranges::any_of(counted, [&](const CounterLoop& c) {
                        return c.jnz == last && c.sole && (c.konst || (!c.param.empty() && c.param.find('.') != std::string::npos));
                    });
                    if (si > 0 && !budgeted) {
                        fail(R, "tier3.p22_cfg", at(X[last]),
                             std::format("{}: a loop inside an @fn helper must be a hardware step-budget loop (dec r ; jnz with a constant "
                                         "or own-parameter max_steps counter)", sv.name));
                    }
                    continue;
                }
                if (G.blocks[s].first <= G.blocks[b].first) fail(R, "tier3.p22_cfg", at(X[G.blocks[b].last]), std::format("{}: irreducible edge", sv.name));
                fwd[b].push_back(s);
            }
        }
        // postdominators on the forward graph with a virtual exit
        const size_t EXIT = nb;
        std::vector<std::vector<bool>> pdom(nb + 1, std::vector<bool>(nb + 1, true));
        pdom[EXIT].assign(nb + 1, false);
        pdom[EXIT][EXIT] = true;
        for (bool ch = true; ch;) {
            ch = false;
            for (size_t b = nb; b-- > 0;) {
                if (!G.blocks[b].reachable) continue;
                std::vector<bool> nd(nb + 1, true);
                std::vector<size_t> succ = fwd[b];
                if (X[G.blocks[b].last].flow == Flow::Ret) succ.push_back(EXIT);
                if (succ.empty()) nd.assign(nb + 1, false);
                for (size_t s : succ) {
                    for (size_t k = 0; k <= nb; ++k) nd[k] = nd[k] && pdom[s][k];
                }
                nd[b] = true;
                if (nd != pdom[b]) {
                    pdom[b] = std::move(nd);
                    ch = true;
                }
            }
        }
        std::vector<size_t> ipd(nb, SIZE_MAX);
        for (size_t b = 0; b < nb; ++b) {
            if (!G.blocks[b].reachable || X[G.blocks[b].last].flow != Flow::Jcc || fwd[b].size() != 2) continue;
            // immediate postdominator: the strict postdominator postdominated by all others
            size_t ip = SIZE_MAX;
            for (size_t c = 0; c <= nb; ++c) {
                if (c == b || !pdom[b][c]) continue;
                bool imm = true;
                for (size_t o = 0; o <= nb && imm; ++o) {
                    if (o != b && o != c && pdom[b][o] && !pdom[c][o]) imm = false;
                }
                if (imm) ip = c;
            }
            if (ip == SIZE_MAX || ip == EXIT) {
                fail(R, "tier3.p22_sese", at(X[G.blocks[b].last]), std::format("{}: the branch arms do not reconverge before ret", sv.name));
                continue;
            }
            ipd[b] = ip;
        }
        for (size_t b = 0; b < nb; ++b) {
            if (ipd[b] == SIZE_MAX) continue;
            const size_t ip = ipd[b];
            // a short-circuit condition (a && b, a || b: guard chains, compare chains) is one structured region headed by
            // the topmost dominating branch with the same reconvergence point
            size_t head = b;
            for (bool up = true; up;) {
                up = false;
                for (size_t d = 0; d < nb; ++d) {
                    if (d != head && ipd[d] == ip && G.dominates(d, head)) {
                        head = d;
                        up = true;
                    }
                }
            }
            std::vector<bool> in(nb, false);
            std::vector<size_t> wl{b};
            bool sese = true;
            while (!wl.empty()) {
                const size_t u = wl.back();
                wl.pop_back();
                for (size_t s : fwd[u]) {
                    if (s == ip || in[s]) continue;
                    in[s] = true;
                    if (!G.dominates(head, s)) sese = false;
                    wl.push_back(s);
                }
            }
            if (!sese) fail(R, "tier3.p22_sese", at(X[G.blocks[b].last]), std::format("{}: the branch region is entered from outside", sv.name));
            else ++diamonds;
        }
        // epilogue: vzeroupper, then only xmm restores / add rsp / pops before every ret; mirror of the prologue
        const FrameShape fs = frame_shape(X);
        shapes.push_back(fs);
        for (size_t i = 0; i < X.size(); ++i) {
            if (X[i].flow != Flow::Ret) continue;
            size_t j = i;
            std::vector<int> pops;
            while (j > 0 && is_pop(X[j - 1])) pops.insert(pops.begin(), X[--j].embedded);
            bool add_ok = fs.frame == 0;
            if (j > 0 && is_rsp_imm(X[j - 1], 0)) {
                add_ok = uint32_t(X[j - 1].imm) == fs.frame;
                --j;
            }
            std::map<int, int64_t> restores;
            while (j > 0 && is_xmm_slot_move(X[j - 1], 0x28)) {
                restores[X[j - 1].reg] = X[j - 1].m.disp;
                --j;
            }
            std::vector<int> rev(fs.push_order.rbegin(), fs.push_order.rend());
            if (pops != rev || !add_ok || restores != fs.xmm_saves) {
                fail(R, "tier3.p22_frame", at(X[i]), std::format("{}: epilogue does not mirror the prologue (pops / add rsp / xmm restores)", sv.name));
            }
            if (j == 0 || !is_vex_op(X[j - 1], 1, 0, 0x77)) fail(R, "tier3.p22_frame", at(X[i]), std::format("{}: no vzeroupper before the epilogue", sv.name));
        }
        // step-budget counters: mov r, K (or a parameter, possibly through register copies / its KernelCtx slot) in the
        // preheader; dec r ; jnz header the only update in the loop. A register-initialized counter may also be a
        // wave.for trip counter (ranked by the generic Tier 3), so parameter budgets are matched by count below.
        for (const CounterLoop& c : counted) {
            if (!c.sole) {
                // a constant step budget must be the counter's only update; any other rewritten counter is no budget
                if (c.konst) {
                    fail(R, "tier3.p22_budget", at(X[c.jnz]),
                         std::format("{}: step-budget counter {} written inside the loop", sv.name, reg_name(X[c.jnz - 1].rm)));
                }
                continue;
            }
            if (c.konst) {
                mc_budgets.push_back(*c.konst);
                ++budget_loops;
            } else if (!c.param.empty()) {
                ++mc_param_budgets[c.param];
            } else {
                ++mc_derived;
            }
        }
        for (const XInst& x : X) {
            if (!x.call) continue;
            for (size_t k = 0; k < spans.size(); ++k) {
                if (int64_t(spans[k].offset) == x.target) callees[si].push_back(k);
            }
        }
    }
    // the IR step budgets, in any order: constants exactly (multiset), a plain u64 parameter budget P by a counter loop
    // initialized from P, and P + K / P * K by a computed (saturating) counter initialization
    std::vector<uint64_t> ir_budgets;
    std::map<std::string, size_t> ir_param_budgets;
    size_t ir_derived = 0;
    auto collect = [&](const std::vector<Stmt>& b, const std::string& prefix) {
        walk(b, [&](const Stmt& s, size_t) {
            if (!s.head.starts_with("wave.while ") || s.body.empty()) return;
            auto c = parse_call(s.body.front().head);
            if (!c || c->args.size() != 1 || !trim(c->args[0]).starts_with("max_steps = ")) return;
            const std::string_view e = trim(trim(c->args[0]).substr(12));
            if (auto k = parse_lit(e)) ir_budgets.push_back(*k);
            else if (e.find_first_of("+*") == std::string_view::npos) ++ir_param_budgets[prefix + std::string(e)];
            else ++ir_derived;
        });
    };
    collect(M.wave->body, "");
    for (const UnitModel::Fn& f : M.fns) collect(f.dir->body, f.name + ".");
    std::ranges::sort(ir_budgets);
    std::ranges::sort(mc_budgets);
    if (ir_budgets != mc_budgets) {
        // In any unit a constant-trip wave.for (e.g. the le64 byte-store loop `0 to 8 step 1`, the 256-bucket histogram
        // loops of the radix sort) may lower to a countdown `mov r, K; ...; dec r; jnz` counter. Such counters are ranked as wave.for trips by the generic Tier 3; they
        // are matched (as a multiset) against the IR's constant wave.for trip counts and removed before the budget comparison.
        std::vector<uint64_t> for_trips;
        auto fors = [&](const std::vector<Stmt>& b) {
            walk(b, [&](const Stmt& s, size_t) {
                if (!s.head.starts_with("wave.for ")) return;
                const auto L = parse_loop(s.head);
                if (!L) return;
                const auto lo = parse_lit(trim(L->lb)), hi = parse_lit(trim(L->ub)), st = parse_lit(trim(L->step));
                if (lo && hi && st && *st == 1 && *hi > *lo) for_trips.push_back(*hi - *lo);
            });
        };
        fors(M.wave->body);
        for (const UnitModel::Fn& f : M.fns) fors(f.dir->body);
        std::vector<uint64_t> rest;
        std::vector<uint64_t> want = ir_budgets;
        for (const uint64_t k : mc_budgets) {
            if (auto w = std::ranges::find(want, k); w != want.end()) {
                want.erase(w);
                rest.push_back(k);
            } else if (auto t = std::ranges::find(for_trips, k); t != for_trips.end()) {
                for_trips.erase(t);
            } else {
                rest.push_back(k);
            }
        }
        mc_budgets = std::move(rest);
    }
    if (ir_budgets != mc_budgets) {
        fail(R, "tier3.p22_budget", "machine code", std::format("{} constant hardware step-budget loops for {} constant wave.while budgets "
                                                                "(budgets must match proof.terminates(max_steps))",
                                                                mc_budgets.size(), ir_budgets.size()));
    }
    for (const auto& [p, n] : ir_param_budgets) {
        const size_t have = mc_param_budgets.count(p) ? mc_param_budgets.at(p) : 0;
        if (have < n) {
            fail(R, "tier3.p22_budget", "machine code",
                 std::format("{} wave.while budget(s) max_steps = {} but only {} hardware counter loop(s) initialized from {}", n, p, have, p));
        } else {
            budget_loops += n;
        }
    }
    if (mc_derived < ir_derived) {
        fail(R, "tier3.p22_budget", "machine code",
             std::format("{} wave.while budget(s) of the form P + K / P * K but {} computed hardware counter loop(s)", ir_derived, mc_derived));
    } else {
        budget_loops += ir_derived;
    }
    // static call graph from the machine code: acyclic, depth, worst-case stack, per-@fn stack bounds
    const size_t n = spans.size();
    std::vector<int> color(n, 0);
    std::vector<uint64_t> depth(n, 0), stack(n, 0);
    bool cyclic = false;
    std::function<void(size_t)> dfs = [&](size_t i) {
        color[i] = 1;
        uint64_t dm = 0, sm = 0;
        for (size_t j : callees[i]) {
            if (color[j] == 1) {
                cyclic = true;
                continue;
            }
            if (color[j] == 0) dfs(j);
            dm = std::max(dm, depth[j] + 1);
            sm = std::max(sm, 8 + stack[j]);
        }
        depth[i] = dm;
        stack[i] = (i < shapes.size() ? uint64_t(shapes[i].frame) + 8u * uint64_t(std::popcount(shapes[i].pushed)) : 0) + sm;
        color[i] = 2;
    };
    for (size_t i = 0; i < n; ++i) {
        if (!color[i]) dfs(i);
    }
    std::string fn_bounds;
    if (cyclic) fail(R, "tier3.p22_call_graph", "machine code", "the static call graph has a cycle");
    if (n > 1 || !M.fns.empty()) {
        const uint64_t limit = std::min<uint64_t>(M.cg_max_stack ? M.cg_max_stack : 4096, 4096);
        if (!M.call_graph || depth[0] > M.cg_max_depth || stack[0] > limit) {
            fail(R, "tier3.p22_call_graph", "machine code", std::format("depth {} / stack {} B vs abi.call_graph(max_depth={}, max_stack_bytes={})", depth[0], stack[0], M.cg_max_depth, M.cg_max_stack));
        }
        if (depth[0] != M.cert_cg_depth || stack[0] != M.cert_cg_stack) {
            fail(R, "tier3.p22_call_graph", "certificate", std::format("recomputed depth {} / stack {} B != certificate {} / {}", depth[0], stack[0], M.cert_cg_depth, M.cert_cg_stack));
        }
        for (size_t i = 1; i < n; ++i) {
            const UnitModel::Fn* f = M.find_fn(spans[i].name);
            if (!f || !f->has_stack_bound || stack[i] > f->stack_bound) {
                fail(R, "tier3.p22_call_graph", spans[i].name, std::format("worst-case stack {} B exceeds proof.stack_bound({})", stack[i], f ? f->stack_bound : 0));
            } else {
                fn_bounds += std::format(" {}={}<={}", f->name, stack[i], f->stack_bound);
            }
        }
    }
    R.proofs.push_back(std::format("Phase 2.2 CFG: {} spans / {} blocks reducible, every block reaches ret, {} conditional branches reconverge in "
                                   "single-entry regions (wave.if / wave.switch / guard diamonds), epilogues mirror prologues after vzeroupper; "
                                   "{} hardware step-budget loops == proof.terminates(max_steps); call graph acyclic, depth {}, worst-case stack {} B{}",
                                   spans.size(), blocks, diamonds, budget_loops, depth.empty() ? 0 : depth[0], stack.empty() ? 0 : stack[0],
                                   fn_bounds.empty() ? "" : " (" + fn_bounds.substr(1) + ")"));
    ++R.obligations;
}

}  // namespace p22
}  // namespace hv

// =====================================================================================
// Phase 2.3 (schema JOT-HYBRID/7): dynamic-memory containers over ScopedVaArena (req arena.reserve_va / proof.borrow /
// proof.pow2, proof.bounds computed-index witnesses, nested wave.while, the six stdlib/*.jots containers). Dedicated
// obligations on top of the generic and Phase 2.2 tiers, all re-derived from the IR, the code bytes and the TCB listing:
//   Tier 1  contract binding (the @axiom preconditions == the Minimal TCB's own IrContract parse), borrow modes == IR
//           effects (every written region borrowed exclusive, every exclusive borrow written, every region declared),
//           arena reservations on exclusive regions aligned at least as declared, bitmask indices exactly x & (P - 1) over a
//           req proof.pow2(P) extent P (or x & K, K < E, over a literal extent E), a dominating proof.bounds witness for every computed index (offset-dominating
//           `B + k` forms), struct stride binding of every computed-index field access (`lea r, [x + x*(m-1)]` feeding a
//           SIB scale s with m*s == sizeof(T), displacement == field offset), a differential binding of the whole buffer
//           against the @wave / @fn interpreter over every capacity / dimension class (req proof.pow2 capacities, extents,
//           modes, UTF-8 byte classes), and container contract isomorphisms: the ensures clauses must be exactly one of
//           the six canonical container contracts, whose executable oracle (std::vector filter push, strict UTF-8 +
//           std::string_view::find, a std::unordered_map model with table-consistency, a std::deque ring model, a
//           reference Shell sort with shift count, std::sort + the active byte lanes of an LSD radix sort) is evaluated on
//           IR and machine runs over multi-batch scenarios.
//   Tier 2  AIG + CDCL: pow2(P) => (x & (P - 1)) < P for all x (and its non-vacuity: refuted without pow2 and with the
//           mask mutated to P or P + 1), every proof.bounds witness proven at its program point, every access classified
//           (bitmask slot, guarded cursor, byte offset, gapped / difference index, induction) and proven in bounds, the
//           arena capacity len(R) * sizeof(T) <= max_bytes under req proof.size, and exact helper call targets on
//           64-byte-aligned @fn entries.
//   Tier 3  concrete zero-trip enumeration (every oracle-zero dimension = 0 over capacity / mode / header classes: no
//           fault, the oracle value, every region_mut byte unchanged, Win64 state restored), bounded translation
//           validation at small dimensions x capacity classes (machine == IR bit-exactly), and nested hardware step-budget
//           counters (distinct registers, inner budgets re-armed inside the outer loop body, never written by the inner
//           loop), with the Phase 2.2 call graph / SESE facts.
namespace hv {
namespace p23 {

using p22::Emu;
using p22::int_bits;
using p22::IrInterp;
using p22::IVal;
using p22::RegionBuf;
using p22::Rng;
using p22::trunc_to;
using p22::CapHost;

inline std::string at(const XInst& x) { return std::format("pc=0x{:04x}", x.offset); }
inline bool is_lea(const XInst& x) { return !x.vex && !x.two_byte && x.op == 0x8D && x.mem; }

// ---- IR effects -------------------------------------------------------------------------------------------------
inline bool mem_read_op(std::string_view op) {
    return op == "load.scalar" || op == "load.vec" || op == "load.masked" || op == "struct.load_field" || op == "enum.tag" ||
           op == "enum.payload" || op == "gather" || op == "byte.ascii_mask32" || op == "byte.eq_mask32";
}
// Elements read from the index on: 32 for the byte-mask ops, 1 otherwise (a proof.bounds witness covers the last one).
inline int64_t op_span(std::string_view op) { return op == "byte.ascii_mask32" || op == "byte.eq_mask32" ? 32 : 1; }
inline bool mem_write_op(std::string_view op) {
    return op == "store.scalar" || op == "store.vec" || op == "store.masked" || op == "struct.store_field" || op == "enum.store";
}
inline std::string op_base(std::string_view name) { return std::string(name.substr(0, name.find('<'))); }

// Region parameters of a body read / written, following call.direct region arguments into @fn helpers.
struct Effects {
    std::set<std::string, std::less<>> read, written;
};
inline Effects body_effects(const UnitModel& M, const std::vector<Stmt>& body, int depth = 0) {
    Effects E;
    walk(body, [&](const Stmt& s, size_t) {
        std::optional<tcb_detail::Call> c;
        if (auto d = parse_def(s.head)) c = parse_call(d->rhs, true);
        else c = parse_call(s.head, true);
        if (!c || c->args.empty()) return;
        const std::string b = op_base(c->name);
        if (mem_read_op(b)) E.read.insert(std::string(trim(c->args[0])));
        if (mem_write_op(b)) E.written.insert(std::string(trim(c->args[0])));
        if (b.starts_with("cap.")) {  // capability buffers: 'R' read by the host, 'W' written by the host
            const std::string_view sig = cap_op_sig(cap_op_id(std::string_view(b).substr(4)));
            for (size_t k = 0; sig != "?" && k < sig.size() && k < c->args.size(); ++k) {
                if (sig[k] == 'R') E.read.insert(std::string(trim(c->args[k])));
                if (sig[k] == 'W') E.written.insert(std::string(trim(c->args[k])));
            }
        }
        if (b == "call.direct" && depth < 16) {
            const UnitModel::Fn* fn = M.find_fn(trim(c->args[0]));
            if (!fn || fn->params.size() + 1 != c->args.size()) return;
            const Effects inner = body_effects(M, fn->dir->body, depth + 1);
            for (size_t k = 0; k < fn->params.size(); ++k) {
                if (!fn->params[k].region) continue;
                if (inner.read.count(fn->params[k].name)) E.read.insert(std::string(trim(c->args[k + 1])));
                if (inner.written.count(fn->params[k].name)) E.written.insert(std::string(trim(c->args[k + 1])));
            }
        }
    });
    return E;
}

// "B", "B + k", "B - k" (k a literal): the base token and its signed offset.
inline std::pair<std::string, int64_t> base_offset(std::string_view e) {
    e = trim(e);
    if (auto x = p22::arith_expr(e); x && x->terms.size() == 2 && x->terms[0].size() == 1 && x->terms[1].size() == 1) {
        if (auto k = p22::parse_lit(x->terms[1][0]); k && *k < (uint64_t(1) << 32)) {
            return {x->terms[0][0], x->neg[1] ? -int64_t(*k) : int64_t(*k)};
        }
    }
    return {std::string(e), 0};
}

// One memory access of an @wave / @fn body with its region extent, index text and the proof.bounds witnesses in scope.
struct Access {
    std::string head, body, region, index, extent;
    bool write = false, iv = false, literal = false, witnessed = false;
    std::string index_op;     // defining op of the index value ("" for parameters / induction / loop-carried values)
    std::string mask_param;   // bit.and(x, isub(P, 1)) -> P
    bool masked = false;      // defined by bit.and
    std::string mask_other;   // the bit.and operand that is not isub(P, 1) (for diagnostics)
    std::optional<uint64_t> mask_lit;  // bit.and(x, K) with a literal K (and no isub(P, 1) operand)
};
inline void collect_accesses(const std::vector<Param>& params, const std::vector<Stmt>& top, const std::string& where,
                             std::vector<Access>& out) {
    std::map<std::string, Def, std::less<>> defs;
    walk(top, [&](const Stmt& s, size_t) {
        if (auto d = parse_def(s.head)) defs[d->lhs] = *d;
    });
    auto extent_of = [&](std::string_view r) -> std::optional<std::string> {
        for (const Param& p : params) {
            if (p.region && p.name == trim(r)) return p.size_expr;
        }
        return std::nullopt;
    };
    std::set<std::string, std::less<>> ivs;
    std::function<void(const std::vector<Stmt>&, std::vector<std::pair<std::string, std::string>>)> go =
        [&](const std::vector<Stmt>& body, std::vector<std::pair<std::string, std::string>> wit) {
            for (const Stmt& s : body) {
                const std::string& h = s.head;
                if (auto c = parse_call(h); c && c->name == "proof.bounds" && c->args.size() == 1) {
                    const size_t lt = c->args[0].find('<');
                    if (lt != std::string::npos) {
                        wit.emplace_back(std::string(trim(std::string_view(c->args[0]).substr(0, lt))),
                                         std::string(trim(std::string_view(c->args[0]).substr(lt + 1))));
                    }
                    continue;
                }
                if (auto L = parse_loop(h); L && h.starts_with("wave.for ")) ivs.insert(L->iv);
                std::optional<tcb_detail::Call> c;
                if (auto d = parse_def(h)) c = parse_call(d->rhs, true);
                else c = parse_call(h, true);
                if (c && c->args.size() >= 2) {
                    const std::string b = op_base(c->name);
                    if ((mem_read_op(b) || mem_write_op(b)) && b != "gather") {
                        Access A;
                        A.head = h;
                        A.body = where;
                        A.region = std::string(trim(c->args[0]));
                        A.index = std::string(trim(c->args[1]));
                        A.extent = extent_of(A.region).value_or("");
                        A.write = mem_write_op(b);
                        A.literal = p22::parse_lit(A.index).has_value();
                        const auto [ib, ik] = base_offset(A.index);
                        A.iv = ivs.count(A.index) > 0;
                        if (auto it = defs.find(ib); it != defs.end() && ik == 0) {
                            A.index_op = it->second.op;
                            if (it->second.op == "bit.and" && it->second.args.size() == 2) {
                                A.masked = true;
                                for (size_t k = 0; k < 2; ++k) {
                                    auto m = defs.find(trim(it->second.args[k]));
                                    if (m != defs.end() && m->second.op == "isub" && m->second.args.size() == 2 &&
                                        p22::parse_lit(m->second.args[1]) == uint64_t(1)) {
                                        A.mask_param = std::string(trim(m->second.args[0]));
                                    } else {
                                        A.mask_other = std::string(trim(it->second.args[k]));
                                        if (const auto lit = p22::parse_lit(A.mask_other)) A.mask_lit = lit;
                                    }
                                }
                            }
                        }
                        // a dominating witness B + k2 < E covers B + k1 for k1 <= k2 (and the exact text); a byte-mask op
                        // needs its last byte (index + 31) covered
                        const int64_t last = op_span(b) - 1;
                        for (const auto& [lhs, rhs] : wit) {
                            const auto [wb, wk] = base_offset(lhs);
                            if (rhs == A.extent && wb == ib && ik >= 0 && ik + last <= wk) A.witnessed = true;
                        }
                        out.push_back(std::move(A));
                    }
                }
                if (!s.body.empty()) go(s.body, wit);
            }
        };
    go(top, {});
}

// ---- concrete runs: inputs, the IR reference and the machine code on the emulator --------------------------------
struct Inputs {
    std::vector<RegionBuf> regs;
    std::vector<uint64_t> argv;
    std::vector<int> region_of;
};
inline std::optional<uint64_t> extent_value(const UnitModel& M, const Param& p, const std::vector<uint64_t>& argv) {
    auto ex = parse_ex(p.size_expr);
    if (!ex) return std::nullopt;
    IntEnv env;
    for (size_t k = 0; k < M.params.size(); ++k) {
        if (!M.params[k].region && argv[k] < (uint64_t(1) << 40)) env[M.params[k].name] = int64_t(argv[k]);
    }
    auto v = eval_int(*ex, env);
    if (!v || *v < 0) return std::nullopt;
    return uint64_t(*v);
}
// Allocates every region at its extent under argv (contents zero); false if an extent is not evaluable / too large
// (`max_elems` bounds the extents that depend on a parameter; a literal one has its own limit).
inline bool shape_regions(const UnitModel& M, Inputs& in, std::string& why, uint64_t max_elems = 1u << 16) {
    in.regs.clear();
    in.region_of.assign(M.params.size(), -1);
    for (size_t pi = 0; pi < M.params.size(); ++pi) {
        const Param& p = M.params[pi];
        if (!p.region) continue;
        auto cnt = extent_value(M, p, in.argv);
        if (!cnt || *cnt > std::max(max_elems, p22::max_corpus_elems(p))) {
            why = std::format("region extent '{}' of {} is not evaluable", p.size_expr, p.name);
            return false;
        }
        RegionBuf rb;
        rb.name = p.name;
        rb.es = p.elem_bytes;
        rb.mut = p.mut;
        rb.elem = p.elem;
        rb.bytes.assign(size_t(*cnt * p.elem_bytes), 0);
        in.region_of[pi] = int(in.regs.size());
        in.regs.push_back(std::move(rb));
    }
    return true;
}
inline uint64_t rd64(const RegionBuf& r, size_t off, size_t n = 8) {
    uint64_t v = 0;
    if (off + n <= r.bytes.size()) std::memcpy(&v, r.bytes.data() + off, n);
    return v;
}
inline void wr64(RegionBuf& r, size_t off, uint64_t v, size_t n = 8) {
    if (off + n <= r.bytes.size()) std::memcpy(r.bytes.data() + off, &v, n);
}

struct IRun {
    bool ok = false;
    std::string err;
    uint64_t ret = 0, steps = 0;
    std::vector<RegionBuf> regs;
};
inline IRun run_ir(const UnitModel& M, const Inputs& in, CapHost* host = nullptr) {
    IRun out;
    out.regs = in.regs;
    IrInterp I(M, out.regs);
    I.host = host;
    std::vector<IVal> args;
    for (size_t pi = 0; pi < M.params.size(); ++pi) {
        IVal v;
        if (in.region_of[pi] >= 0) {
            v.k = IVal::Region;
            v.region = in.region_of[pi];
        } else {
            v.k = M.params[pi].f64 ? IVal::F64 : IVal::Int;
            v.u = in.argv[pi];
        }
        args.push_back(v);
    }
    auto r = I.run_unit(args);
    out.steps = I.steps;
    if (!r) {
        out.err = I.err;
        return out;
    }
    out.ok = true;
    out.ret = r->u;
    return out;
}

struct MRun {
    bool ok = false;
    std::string err;
    uint64_t ret = 0, steps = 0, calls = 0;
    uint64_t gate_calls = 0, trip_step = 0;  // Phase 2.4 (host runs)
    std::vector<std::vector<uint8_t>> bytes;  // per region, after the run
};
// Executes the whole buffer on the concrete emulator under the generic KernelCtx ABI (abi.reg_graph registers + r9 ctx),
// with randomized volatile / non-volatile state; checks rsp, rbx/rbp/rsi/rdi/r12..r15 and xmm6..xmm15 restoration.
inline MRun run_machine(const UnitModel& M, std::span<const XInst> A, const Inputs& in, Rng& g, uint64_t max_steps = 40'000'000,
                        CapHost* host = nullptr) {
    constexpr uint64_t kSentinel = 0x0000'7FFE'DEAD'0000ull;
    constexpr uint64_t kStackBase = 0x7000'0000ull, kCtxBase = 0x6000'0000ull, kRoBase = 0x5000'0000ull;
    constexpr size_t kStackBytes = 0x4000;
    MRun out;
    Emu E;
    Emu::Seg st{"stack", kStackBase, std::vector<uint8_t>(kStackBytes, 0xCC), true, -1};
    Emu::Seg ctx{"ctx", kCtxBase, std::vector<uint8_t>(sizeof(abi::KernelCtx), 0), false, -1};
    Emu::Seg ro{"rodata", kRoBase, std::vector<uint8_t>(sizeof(abi::kRodata)), false, -1};
    std::memcpy(ro.b.data(), &abi::kRodata, sizeof(abi::kRodata));
    std::vector<uint64_t> base(in.regs.size(), 0);
    for (size_t k = 0; k < in.regs.size(); ++k) base[k] = 0x1'0000'0000ull * (k + 1);
    const uint64_t robase = kRoBase;
    std::memcpy(ctx.b.data(), &robase, 8);
    for (size_t pi = 0; pi < M.params.size() && pi < abi::kKernelCtxMaxArgs; ++pi) {
        const uint64_t v = in.region_of[pi] >= 0 ? base[size_t(in.region_of[pi])] : in.argv[pi];
        std::memcpy(ctx.b.data() + abi::kCtxArgOffset + 8 * pi, &v, 8);
    }
    E.segs.push_back(std::move(st));
    E.segs.push_back(std::move(ctx));
    E.segs.push_back(std::move(ro));
    for (size_t k = 0; k < in.regs.size(); ++k) E.segs.push_back(Emu::Seg{in.regs[k].name, base[k], in.regs[k].bytes, in.regs[k].mut, int(k)});
    if (host) {  // Phase 2.4: the reference host behind the gate and the watchdog flag (as in the p22 differential)
        constexpr uint64_t kWdBase = 0x4000'0000ull;
        E.host = host;
        E.gate = M.cap_gate ? int64_t(M.cap_gate_off) : -1;
        E.ctx_addr = kCtxBase;
        E.wd_addr = kWdBase;
        E.segs.push_back(Emu::Seg{"watchdog_flag", kWdBase, std::vector<uint8_t>(8, 0), false, -1});
        std::memcpy(E.segs[1].b.data() + abi::kCtxWatchdogFlagOffset, &kWdBase, 8);
        E.segs[1].w = M.cap_gate;
    }
    for (int r = 0; r < 16; ++r) E.g[size_t(r)] = 0x5A5A'0000'0000'0000ull ^ (uint64_t(r) * 0x0101'0101'0101ull) ^ g.next();
    for (auto& yv : E.y) {
        for (auto& q : yv) q = g.next();
    }
    for (const auto& [name, reg] : M.reg_in) {
        const int pi = M.param_index(name);
        if (pi >= 0) E.g[reg] = in.region_of[size_t(pi)] >= 0 ? base[size_t(in.region_of[size_t(pi)])] : in.argv[size_t(pi)];
        else if (name == "ctx") E.g[reg] = kCtxBase;
        else if (name == "rodata") E.g[reg] = kRoBase;
    }
    const uint64_t rsp0 = kStackBase + kStackBytes - 64 - 8;  // == 8 (mod 16): just after a call
    E.g[4] = rsp0;
    std::memcpy(E.segs[0].b.data() + (rsp0 - kStackBase), &kSentinel, 8);
    const auto g0 = E.g;
    const auto y0 = E.y;
    const std::vector<uint8_t> ctx0 = E.segs[1].b;
    if (!E.run(A, kSentinel, max_steps)) {
        out.err = E.err;
        return out;
    }
    for (size_t k = 0; host && k < ctx0.size(); ++k) {
        const bool cap_args = k >= size_t(abi::kCtxCapArgsOffset) && k < size_t(abi::kCtxCapArgsOffset) + 32;
        if (!cap_args && E.segs[1].b[k] != ctx0[k]) {
            out.err = std::format("KernelCtx byte {} modified (only cap_args[0..3] at +80..+111 is writable)", k);
            return out;
        }
    }
    out.steps = E.steps;
    out.calls = E.calls;
    out.gate_calls = E.gate_calls;
    out.trip_step = E.trip_step;
    out.ret = E.g[0];
    for (size_t k = 0; k < in.regs.size(); ++k) out.bytes.push_back(E.segs[3 + k].b);
    if (E.g[4] != rsp0 + 8) {
        out.err = std::format("rsp after ret is entry{:+}", int64_t(E.g[4] - rsp0));
        return out;
    }
    for (int r : {3, 5, 6, 7, 12, 13, 14, 15}) {
        if (E.g[size_t(r)] != g0[size_t(r)]) {
            out.err = std::format("non-volatile {} not restored", reg_name(r));
            return out;
        }
    }
    for (int r = 6; r < 16; ++r) {
        if (E.y[size_t(r)][0] != y0[size_t(r)][0] || E.y[size_t(r)][1] != y0[size_t(r)][1]) {
            out.err = std::format("non-volatile xmm{} not restored", r);
            return out;
        }
    }
    out.ok = true;
    return out;
}

// Machine run == IR run bit-exactly (result at the declared width unless void, every region byte); "" when they agree.
inline std::string agree(const UnitModel& M, const IRun& I, const MRun& Mr) {
    const int rb = int_bits(M.ret_type) ? int_bits(M.ret_type) : 64;
    if (M.ret_type != "void" && trunc_to(Mr.ret, rb) != trunc_to(I.ret, rb)) return std::format("result 0x{:x} != @wave semantics 0x{:x}", trunc_to(Mr.ret, rb), trunc_to(I.ret, rb));
    for (size_t k = 0; k < I.regs.size() && k < Mr.bytes.size(); ++k) {
        if (Mr.bytes[k] != I.regs[k].bytes) {
            size_t d = 0;
            while (d < Mr.bytes[k].size() && Mr.bytes[k][d] == I.regs[k].bytes[d]) ++d;
            return std::format("{} differs from the @wave semantics at byte {}", I.regs[k].name, d);
        }
    }
    return {};
}

// One machine run and one IR run of a capability unit, each on its own copy of the same deterministic reference host
// (pure units: no host). Besides result and region bytes, the operation trace (op id, buffers, lengths, results), the
// captured stdout and the poll count must agree.
struct HostedRun {
    IRun I;
    MRun Mr;
    std::optional<CapHost> host;  // the IR side's host after the run
    std::string diff;             // "" when both sides agree
};
inline HostedRun run_both(const UnitModel& M, std::span<const XInst> A, const Inputs& in, Rng& g, std::optional<CapHost> host) {
    HostedRun H;
    std::optional<CapHost> hm = host;
    H.host = std::move(host);
    H.I = run_ir(M, in, H.host ? &*H.host : nullptr);
    if (!H.I.ok) {
        H.diff = "IR: " + H.I.err;
        return H;
    }
    H.Mr = run_machine(M, A, in, g, 40'000'000, hm ? &*hm : nullptr);
    H.diff = H.Mr.ok ? agree(M, H.I, H.Mr) : "machine: " + H.Mr.err;
    if (!H.diff.empty() || !hm) return H;
    if (H.host->trace != hm->trace) H.diff = "the capability operation trace differs from the @wave semantics";
    else if (H.host->out != hm->out) H.diff = "captured stdout differs from the @wave semantics";
    else if (H.host->polls != hm->polls) H.diff = "the watchdog poll count differs from the @wave semantics";
    return H;
}
// The reference host of run `rep` (nullopt for a pure unit): now and then a small operation / byte quota or a watchdog trip.
inline std::optional<CapHost> corpus_host(const UnitModel& M, Rng& g, int rep) {
    if (!M.phase24()) return std::nullopt;
    CapHost h(g.next(), M.ir_caps);
    if (M.n_polls && rep % 3 != 0) h.trip_after = g.below(512);
    if (rep % 9 == 8) h.max_ops = g.below(4);
    if (rep % 11 == 10) h.max_bytes = g.below(24);
    return h;
}

// ---- UTF-8 (Unicode 15, Table 3-7 well-formed byte sequences): the independent reference -------------------------
inline bool utf8_valid(std::span<const uint8_t> s) {
    size_t i = 0;
    while (i < s.size()) {
        const uint8_t b = s[i];
        size_t n = 0;
        uint8_t lo = 0x80, hi = 0xBF;
        if (b < 0x80) {
            ++i;
            continue;
        }
        if (b >= 0xC2 && b <= 0xDF) n = 1;
        else if (b == 0xE0) n = 2, lo = 0xA0;
        else if ((b >= 0xE1 && b <= 0xEC) || b == 0xEE || b == 0xEF) n = 2;
        else if (b == 0xED) n = 2, hi = 0x9F;
        else if (b == 0xF0) n = 3, lo = 0x90;
        else if (b >= 0xF1 && b <= 0xF3) n = 3;
        else if (b == 0xF4) n = 3, hi = 0x8F;
        else return false;
        if (s.size() - i - 1 < n) return false;
        if (s[i + 1] < lo || s[i + 1] > hi) return false;
        for (size_t k = 2; k <= n; ++k) {
            if ((s[i + k] & 0xC0) != 0x80) return false;
        }
        i += n + 1;
    }
    return true;
}
// Appends one code point (1..4 bytes), possibly a deliberately ill-formed one when `bad` (overlong, surrogate, > U+10FFFF,
// truncated, stray continuation).
inline void utf8_put(std::vector<uint8_t>& o, Rng& g, bool bad) {
    if (bad) {
        static constexpr uint8_t kBad[][4] = {{0xC0, 0x80, 0, 0}, {0xC1, 0xBF, 0, 0}, {0xE0, 0x80, 0x80, 0}, {0xED, 0xA0, 0x80, 0},
                                              {0xED, 0xBF, 0xBF, 0}, {0xF4, 0x90, 0x80, 0x80}, {0xF5, 0x80, 0x80, 0x80}, {0x80, 0, 0, 0},
                                              {0xBF, 0, 0, 0}, {0xE2, 0x82, 0, 0}, {0xF0, 0x80, 0x80, 0x80}, {0xFF, 0, 0, 0}};
        const auto& q = kBad[g.below(std::size(kBad))];
        for (uint8_t b : q) {
            if (b) o.push_back(b);
        }
        return;
    }
    uint32_t cp = 0;
    switch (g.below(6)) {
        case 0: case 1: cp = uint32_t(0x61 + g.below(4)); break;  // a..d: frequent needle matches
        case 2: cp = uint32_t(0x80 + g.below(0x780)); break;
        case 3: cp = uint32_t(0x800 + g.below(0xF800)); if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xE000; break;
        case 4: cp = uint32_t(0x10000 + g.below(0x100000)); break;
        default: cp = g.below(2) ? 0x7F : (g.below(2) ? 0xFFFF : 0x10FFFF); break;
    }
    if (cp < 0x80) {
        o.push_back(uint8_t(cp));
    } else if (cp < 0x800) {
        o.push_back(uint8_t(0xC0 | (cp >> 6)));
        o.push_back(uint8_t(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        o.push_back(uint8_t(0xE0 | (cp >> 12)));
        o.push_back(uint8_t(0x80 | ((cp >> 6) & 0x3F)));
        o.push_back(uint8_t(0x80 | (cp & 0x3F)));
    } else {
        o.push_back(uint8_t(0xF0 | (cp >> 18)));
        o.push_back(uint8_t(0x80 | ((cp >> 12) & 0x3F)));
        o.push_back(uint8_t(0x80 | ((cp >> 6) & 0x3F)));
        o.push_back(uint8_t(0x80 | (cp & 0x3F)));
    }
}
inline std::vector<uint8_t> utf8_text(Rng& g, size_t bytes, int mode) {
    std::vector<uint8_t> o;
    while (o.size() < bytes) {
        if (mode == 0) o.push_back(uint8_t(g.next()));
        else if (mode == 1) o.push_back(uint8_t(0x61 + g.below(3)));
        else utf8_put(o, g, mode == 3 && g.below(8) == 0);
    }
    o.resize(bytes);  // a cut multi-byte sequence at the end is itself an ill-formed case
    return o;
}

// `bytes` or a few more bytes of well-formed text with ASCII runs of every density; kind 2 damages one byte, kind 3 cuts
// the last sequence.
inline std::vector<uint8_t> utf8_long_text(Rng& g, size_t bytes, int kind) {
    std::vector<uint8_t> o;
    const uint64_t ascii = g.below(9);
    while (o.size() < bytes) {
        if (g.below(8) < ascii) o.push_back(uint8_t(0x61 + g.below(23)));
        else utf8_put(o, g, false);
    }
    if (kind == 2) {
        static constexpr uint8_t kBytes[] = {0x00, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC1, 0xC2, 0xDF,
                                             0xE0, 0xED, 0xEF, 0xF0, 0xF4, 0xF5, 0xF8, 0xFF};
        o[size_t(g.below(o.size()))] = kBytes[g.below(std::size(kBytes))];
    } else if (kind == 3) {
        utf8_put(o, g, false);
        o.pop_back();
    }
    return o;
}

// ---- the six canonical container contracts ---------------------------------------------------------------------
enum class Kind : uint8_t { None, Vec, Str, HashMap, RingBuf, Sort, RadixSort };
inline const char* kind_name(Kind k) {
    switch (k) {
        case Kind::Vec: return "Vec<u64> filtered push";
        case Kind::Str: return "Str UTF-8 search";
        case Kind::HashMap: return "HashMap<u64,u64> batch";
        case Kind::RingBuf: return "RingBuf<u64> batch";
        case Kind::Sort: return "in-place Shell sort";
        case Kind::RadixSort: return "LSD radix sort";
        default: return "none";
    }
}
struct ContractShape {
    Kind kind;
    std::vector<std::string> types;    // parameter types ($k = parameter k's name, @S = the struct element)
    std::vector<std::string> fields;   // required u64 fields of the struct element (offset order)
    std::vector<std::string> ensures;  // canonical clauses ($k = parameter k)
};
inline const std::vector<ContractShape>& contract_shapes() {
    static const std::vector<ContractShape> k = {
        {Kind::Vec,
         {"u64", "region_mut<@S,1>", "region_mut<u64,$0>", "u64", "region<u64,$3>", "u64"},
         {"len", "cap"},
         {"result == $1'[0].len - $1[0].len and $1'[0].len <= max($1[0].len, min($1[0].cap, $0)) and forall(j in $1[0].len..$1'[0].len: "
          "$2'[j] == filter_seq($4, x >= $5)[j - $1[0].len])",
          "writes($1, $2)"}},
        {Kind::Str,
         {"u64", "region<u8,$0>", "u64", "region<u8,$2>"},
         {},
         {"(not utf8_valid($1) or not utf8_valid($3)) implies result == 18446744073709551614",
          "(utf8_valid($1) and utf8_valid($3) and $2 == 0) implies result == 0",
          "(utf8_valid($1) and utf8_valid($3) and $2 > 0) implies ((result <= $0 - $2 and $1[result..result+$2] == $3 and forall(p in "
          "0..result: $1[p..p+$2] != $3)) or (result == 18446744073709551615 and forall(p in 0..$0-$2+1: $1[p..p+$2] != $3)))"}},
        {Kind::HashMap,
         {"u64", "region_mut<@S,$0>", "u64", "region<u64,$2>", "region_mut<u64,$2>", "u64"},
         {"state", "key", "val"},
         {"$5 == 0 implies (result == count(i in 0..$2: inserted_or_updated($3[i], $4[i])) and forall(i in 0..$2: inserted_or_updated($3[i], "
          "$4[i]) implies lookup($1', $3[i]) == last_write($3[i])))",
          "$5 == 1 implies (result == count(i in 0..$2: lookup($1, $3[i]) != none) and forall(i in 0..$2: $4'[i] == lookup_or($1, $3[i], "
          "18446744073709551615)))",
          "$5 == 2 implies (result == count(i in 0..$2: erased($3[i])) and forall(i in 0..$2: lookup($1', $3[i]) == none))",
          "($5 != 0 and $5 != 1 and $5 != 2) implies result == 0", "writes($1, $4)"}},
        {Kind::RingBuf,
         {"u64", "region_mut<@S,1>", "region_mut<u64,$0>", "u64", "region_mut<u64,$3>", "u64"},
         {"head", "tail"},
         {"$5 == 0 implies (result == min($3, $0 - min($1[0].tail - $1[0].head, $0)) and $1'[0].tail == $1[0].tail + result and forall(i in "
          "0..result: $2'[($1[0].tail + i) & ($0 - 1)] == $4[i]))",
          "$5 == 1 implies (result == min($3, min($1[0].tail - $1[0].head, $0)) and $1'[0].head == $1[0].head + result and forall(i in "
          "0..result: $4'[i] == $2[($1[0].head + i) & ($0 - 1)]))",
          "($5 != 0 and $5 != 1) implies result == 0", "writes($1, $2, $4)"}},
        {Kind::Sort,
         {"u64", "region_mut<u64,$0>"},
         {},
         {"sorted_ascending($1'[0..$0]) and permutation($1'[0..$0], $1[0..$0]) and result == shift_count(shell_sort($1, gaps = $0 >> 1, $0 >> "
          "2, .., 1))",
          "writes($1)"}},
        {Kind::RadixSort,
         {"u64", "region_mut<u64,$0>", "region_mut<u64,$0>", "region_mut<u64,256>"},
         {},
         {"sorted_ascending($1'[0..$0]) and permutation($1'[0..$0], $1[0..$0]) and result == count(p in 0..8: exists(i in 0..$0: "
          "(($1[i] xor $1[0]) >> (8 * p)) & 255 != 0))",
          "writes($1, $2, $3)"}},
    };
    return k;
}
inline std::string subst(std::string_view t, const UnitModel& M, std::string_view sname) {
    std::string o;
    for (size_t i = 0; i < t.size(); ++i) {
        if (t[i] == '$' && i + 1 < t.size() && t[i + 1] >= '0' && t[i + 1] <= '9') {
            const size_t k = size_t(t[i + 1] - '0');
            o += k < M.params.size() ? M.params[k].name : std::string("?");
            ++i;
        } else if (t[i] == '@' && i + 1 < t.size() && t[i + 1] == 'S') {
            o += sname;
            ++i;
        } else {
            o.push_back(t[i]);
        }
    }
    return o;
}
// The container contract this unit states (Kind::None when its ensures clauses are none of the canonical six).
inline Kind recognize(const UnitModel& M, std::string& why) {
    for (const ContractShape& C : contract_shapes()) {
        if (M.params.size() != C.types.size() || M.ensures.size() != C.ensures.size() || M.ret_type != "u64") continue;
        std::string sname;
        for (const Param& p : M.params) {
            if (p.region && M.types.find_struct(p.elem)) sname = p.elem;
        }
        bool ok = true;
        for (size_t k = 0; k < C.types.size() && ok; ++k) ok = p22::norm_ws(M.params[k].type) == p22::norm_ws(subst(C.types[k], M, sname));
        if (!ok) continue;
        if (!C.fields.empty()) {
            const StructDecl* sd = M.types.find_struct(sname);
            ok = sd && sd->fields.size() == C.fields.size();
            for (size_t f = 0; ok && f < C.fields.size(); ++f) {
                ok = sd->fields[f].name == C.fields[f] && sd->fields[f].type_name == "u64" && sd->fields[f].offset == 8 * f;
            }
            if (!ok) {
                why = std::format("the {} element struct {} is not {{{}}} of u64 fields at 8-byte offsets", kind_name(C.kind), sname,
                                  [&] {
                                      std::string s;
                                      for (const auto& f : C.fields) s += (s.empty() ? "" : ", ") + f;
                                      return s;
                                  }());
                return Kind::None;
            }
        }
        for (size_t e = 0; e < C.ensures.size(); ++e) {
            if (p22::norm_ws(M.ensures[e]) != p22::norm_ws(subst(C.ensures[e], M, sname))) {
                why = std::format("ensures clause {} '{}' is not the canonical {} contract '{}'", e + 1, M.ensures[e], kind_name(C.kind),
                                  subst(C.ensures[e], M, sname));
                return Kind::None;
            }
        }
        return C.kind;
    }
    return Kind::None;
}
// Container-specific predicates: a unit that uses them must state one canonical contract exactly.
inline bool container_vocabulary(const UnitModel& M) {
    for (const std::string& e : M.ensures) {
        for (std::string_view w : {"filter_seq(", "utf8_valid(", "inserted_or_updated(", "lookup(", "erased(", "shift_count(", "permutation(",
                                   ".tail", ".head"}) {
            if (e.find(w) != std::string::npos) return true;
        }
    }
    return false;
}

// ---- container oracles: executable reference models evaluated on IR and machine runs ------------------------------
struct OracleStats {
    uint64_t runs = 0, batches = 0, ir_steps = 0, emu_steps = 0, checks = 0;
};
class Oracle {
public:
    Oracle(const UnitModel& M, std::span<const XInst> A, TierReport& R, OracleStats& S) : M_(M), A_(A), R_(R), S_(S) {}
    bool failed = false;

    // Runs one batch on both sides; returns the IR run (the machine must agree bit-exactly and restore the ABI state).
    std::optional<IRun> both(const Inputs& in, Rng& g, const std::string& what) {
        IRun I = run_ir(M_, in);
        S_.ir_steps += I.steps;
        if (!I.ok) {
            bad(what, "IR: " + I.err);
            return std::nullopt;
        }
        MRun Mr = run_machine(M_, A_, in, g);
        S_.emu_steps += Mr.steps;
        if (!Mr.ok) {
            bad(what, "machine: " + Mr.err);
            return std::nullopt;
        }
        if (auto d = agree(M_, I, Mr); !d.empty()) {
            bad(what, d);
            return std::nullopt;
        }
        ++S_.batches;
        return I;
    }
    void bad(const std::string& what, const std::string& msg) {
        if (failed) return;  // the first counterexample is the diagnostic
        failed = true;
        fail(R_, "tier1.p23_oracle", what, msg);
    }
    bool check(bool ok, const std::string& what, const std::string& msg) {
        ++S_.checks;
        if (!ok) bad(what, msg);
        return ok;
    }

    void vec(Rng& g) {
        static constexpr uint64_t kCaps[] = {0, 1, 2, 3, 5, 8, 16, 33, 64};
        for (int run = 0; run < 160 && !failed; ++run) {
            Inputs in;
            in.argv.assign(M_.params.size(), 0);
            const uint64_t cap = kCaps[size_t(run) % std::size(kCaps)];
            const uint64_t n = g.below(41);
            in.argv[0] = cap;
            in.argv[3] = n;
            std::string why;
            if (!shape_regions(M_, in, why)) return bad("Vec", why);
            RegionBuf& hdr = in.regs[size_t(in.region_of[1])];
            RegionBuf& data = in.regs[size_t(in.region_of[2])];
            RegionBuf& inp = in.regs[size_t(in.region_of[4])];
            static constexpr uint64_t kHcap[] = {0, 1, 3, 7, 64, 1000, ~uint64_t(0)};
            const uint64_t hcap = run % 3 == 0 ? cap : kHcap[g.below(std::size(kHcap))];
            const uint64_t ecap = std::min(hcap, cap);
            const uint64_t len0 = run % 5 == 4 ? (g.below(2) ? ecap + g.below(3) : ~uint64_t(0) - g.below(2)) : (ecap ? g.below(ecap + 1) : 0);
            wr64(hdr, 0, len0);
            wr64(hdr, 8, hcap);
            for (size_t k = 0; k < data.bytes.size(); ++k) data.bytes[k] = uint8_t(g.next());
            for (uint64_t i = 0; i < n; ++i) wr64(inp, size_t(8 * i), run % 4 == 0 ? p22::special_int(g, 64, false) : g.below(100));
            const uint64_t minv = run % 7 == 0 ? 0 : run % 7 == 1 ? ~uint64_t(0) : run % 7 == 2 && n ? rd64(inp, size_t(8 * g.below(n))) : g.below(100);
            in.argv[5] = minv;
            const std::string what = std::format("Vec run {} (Cap {}, hdr.len {}, hdr.cap {}, N {}, min_val {})", run, cap, len0, hcap, n, minv);
            auto I = both(in, g, what);
            if (!I) return;
            // reference: std::vector filtered push with capacity saturation at min(hdr.cap, Cap)
            std::vector<uint64_t> ref;
            for (uint64_t i = 0; i < n; ++i) {
                const uint64_t x = rd64(inp, size_t(8 * i));
                if (x >= minv && len0 + ref.size() < ecap && len0 < ecap) ref.push_back(x);
            }
            const RegionBuf& hdr1 = I->regs[size_t(in.region_of[1])];
            const RegionBuf& data1 = I->regs[size_t(in.region_of[2])];
            const uint64_t len1 = rd64(hdr1, 0);
            bool ok = check(len1 == len0 + ref.size() && I->ret == ref.size() && rd64(hdr1, 8) == hcap, what,
                            std::format("Hdr'.len {} / result {} / Hdr'.cap {} != std::vector model (len {} + {} pushed, cap {})", len1, I->ret,
                                        rd64(hdr1, 8), len0, ref.size(), hcap));
            for (size_t j = 0; ok && j < cap; ++j) {
                const uint64_t want = (j >= len0 && j < len0 + ref.size()) ? ref[j - size_t(len0)] : rd64(data, 8 * j);
                ok = check(rd64(data1, 8 * j) == want, what, std::format("Data'[{}] = {} != std::vector model {}", j, rd64(data1, 8 * j), want));
            }
            ++S_.runs;
        }
    }

    void str(Rng& g) {
        // runs 220..299: 96..607-byte haystacks, so that every SIMD block loop and its hand-over to the scalar tail runs
        static constexpr int kShortRuns = 220, kRuns = 300;
        for (int run = 0; run < kRuns && !failed; ++run) {
            const bool wide = run >= kShortRuns;
            const int hmode = run % 4;
            const size_t hl = run % 11 == 0 ? 0 : size_t(g.below(run % 5 == 0 ? 160 : 24));
            std::vector<uint8_t> hay = wide ? utf8_long_text(g, 96 + size_t(g.below(512)), run % 4) : utf8_text(g, hl, hmode);
            std::vector<uint8_t> need;
            const int nm = wide && run % 3 ? 5 : int(g.below(5));
            if (nm == 0 && !hay.empty()) {
                const size_t p = size_t(g.below(hay.size())), l = size_t(1 + g.below(std::min<uint64_t>(6, hay.size() - p)));
                need.assign(hay.begin() + std::ptrdiff_t(p), hay.begin() + std::ptrdiff_t(p + l));
            } else if (nm == 5) {  // a whole-character slice of the haystack, up to 47 bytes
                auto lead = [&](size_t p) {
                    while (p < hay.size() && (hay[p] & 0xC0) == 0x80) ++p;
                    return p;
                };
                const size_t p = lead(size_t(g.below(hay.size()))), e = lead(std::min(hay.size(), p + 1 + size_t(g.below(44))));
                need.assign(hay.begin() + std::ptrdiff_t(p), hay.begin() + std::ptrdiff_t(e));
            } else if (nm == 1) {
                need.clear();
            } else {
                need = utf8_text(g, size_t(1 + g.below(4)), nm == 4 ? 3 : 1 + (nm & 1));
            }
            Inputs in;
            in.argv.assign(M_.params.size(), 0);
            in.argv[0] = hay.size();
            in.argv[2] = need.size();
            std::string why;
            if (!shape_regions(M_, in, why)) return bad("Str", why);
            in.regs[size_t(in.region_of[1])].bytes = hay;
            in.regs[size_t(in.region_of[3])].bytes = need;
            const std::string what = std::format("Str run {} ({} B haystack, {} B needle)", run, hay.size(), need.size());
            auto I = both(in, g, what);
            if (!I) return;
            uint64_t want = 0;
            if (!utf8_valid(hay) || !utf8_valid(need)) {
                want = ~uint64_t(0) - 1;
            } else if (need.empty()) {
                want = 0;
            } else {
                const std::string_view h(reinterpret_cast<const char*>(hay.data()), hay.size());
                const std::string_view n(reinterpret_cast<const char*>(need.data()), need.size());
                const size_t p = h.find(n);
                want = p == std::string_view::npos ? ~uint64_t(0) : uint64_t(p);
            }
            check(I->ret == want, what, std::format("result {} != strict UTF-8 + std::string_view::find model {}", I->ret, want));
            ++S_.runs;
        }
    }

    // Table consistency: exactly the model's keys are Occupied, each once, with the model's value.
    bool table_matches(const RegionBuf& t, uint64_t cap, const std::map<uint64_t, uint64_t>& ref, const std::string& what) {
        std::map<uint64_t, uint64_t> seen;
        for (uint64_t s = 0; s < cap; ++s) {
            const uint64_t st = rd64(t, size_t(24 * s));
            if (!check(st <= 2, what, std::format("Table'[{}].state = {} is not Empty / Occupied / Tombstone", s, st))) return false;
            if (st != 1) continue;
            const uint64_t k = rd64(t, size_t(24 * s + 8)), v = rd64(t, size_t(24 * s + 16));
            if (!check(seen.emplace(k, v).second, what, std::format("key {} is Occupied twice", k))) return false;
        }
        return check(seen == ref, what, std::format("the table holds {} keys, the std::unordered_map model {}", seen.size(), ref.size()));
    }
    void hashmap(Rng& g) {
        static constexpr uint64_t kCaps[] = {1, 2, 4, 8, 16, 64};
        for (uint64_t cap : kCaps) {
            if (auto b = p22::size_bound_of(M_, M_.params[0].name); b && cap > *b) continue;
            Inputs in;
            in.argv.assign(M_.params.size(), 0);
            in.argv[0] = cap;
            std::string why;
            if (!shape_regions(M_, in, why)) return bad("HashMap", why);
            RegionBuf table = in.regs[size_t(in.region_of[1])];  // all Empty
            std::map<uint64_t, uint64_t> ref;
            std::vector<uint64_t> pool{0, 1, ~uint64_t(0), uint64_t(1) << 63};
            while (pool.size() < cap + cap / 2 + 3) pool.push_back(g.next() >> g.below(48));
            static constexpr uint64_t kModes[] = {0, 0, 1, 0, 2, 1, 0, 3, 1, 2, 0, 1, 7, 0, 2, 1, ~uint64_t(0), 0, 1, 2, 0, 1, 0, 1};
            for (size_t b = 0; b < std::size(kModes) && !failed; ++b) {
                const uint64_t mode = kModes[b], n = g.below(2 * cap + 4);
                in.argv[2] = n;
                in.argv[5] = mode;
                if (!shape_regions(M_, in, why)) return bad("HashMap", why);
                in.regs[size_t(in.region_of[1])] = table;
                RegionBuf& keys = in.regs[size_t(in.region_of[3])];
                RegionBuf& vals = in.regs[size_t(in.region_of[4])];
                for (uint64_t i = 0; i < n; ++i) {
                    wr64(keys, size_t(8 * i), pool[size_t(g.below(pool.size()))]);
                    wr64(vals, size_t(8 * i), g.next());
                }
                const RegionBuf vals0 = vals;
                const std::string what = std::format("HashMap Cap {} batch {} (mode {}, N {})", cap, b, mode, n);
                auto I = both(in, g, what);
                if (!I) return;
                const RegionBuf& vals1 = I->regs[size_t(in.region_of[4])];
                uint64_t want = 0;
                bool ok = true;
                for (uint64_t i = 0; i < n && ok; ++i) {
                    const uint64_t k = rd64(keys, size_t(8 * i));
                    if (mode == 0) {
                        if (ref.count(k) || ref.size() < cap) {
                            ref[k] = rd64(vals0, size_t(8 * i));
                            ++want;
                        }
                    } else if (mode == 1) {
                        auto it = ref.find(k);
                        want += it != ref.end();
                        const uint64_t exp = it != ref.end() ? it->second : ~uint64_t(0);
                        ok = check(rd64(vals1, size_t(8 * i)) == exp, what,
                                   std::format("Vals'[{}] = {} != std::unordered_map lookup_or({}) = {}", i, rd64(vals1, size_t(8 * i)), k, exp));
                    } else if (mode == 2) {
                        want += ref.erase(k);
                    }
                }
                if (!ok) return;
                if (mode != 1 && !check(vals1.bytes == vals0.bytes, what, "Vals' changed outside a lookup batch")) return;
                if (!check(I->ret == want, what, std::format("result {} != std::unordered_map model count {}", I->ret, want))) return;
                table = I->regs[size_t(in.region_of[1])];
                if (!table_matches(table, cap, ref, what)) return;
                ++S_.runs;
            }
        }
    }

    void ringbuf(Rng& g) {
        static constexpr uint64_t kCaps[] = {1, 2, 4, 8, 32};
        static constexpr uint64_t kStart[] = {0, ~uint64_t(0) - 2};
        for (uint64_t cap : kCaps) {
            for (uint64_t start : kStart) {
                Inputs in;
                in.argv.assign(M_.params.size(), 0);
                in.argv[0] = cap;
                std::string why;
                if (!shape_regions(M_, in, why)) return bad("RingBuf", why);
                RegionBuf hdr = in.regs[size_t(in.region_of[1])];
                RegionBuf buf = in.regs[size_t(in.region_of[2])];
                wr64(hdr, 0, start);
                wr64(hdr, 8, start);
                std::deque<uint64_t> ref;
                static constexpr uint64_t kModes[] = {0, 1, 0, 0, 1, 2, 0, 1, 1, 0, 7, 0, 1, 0, 1, 1, 0, 0, 0, 1};
                for (size_t b = 0; b < std::size(kModes) && !failed; ++b) {
                    const uint64_t mode = kModes[b], n = g.below(cap + 4);
                    in.argv[3] = n;
                    in.argv[5] = mode;
                    if (!shape_regions(M_, in, why)) return bad("RingBuf", why);
                    in.regs[size_t(in.region_of[1])] = hdr;
                    in.regs[size_t(in.region_of[2])] = buf;
                    RegionBuf& items = in.regs[size_t(in.region_of[4])];
                    for (uint64_t i = 0; i < n; ++i) wr64(items, size_t(8 * i), g.next());
                    const RegionBuf items0 = items;
                    const std::string what = std::format("RingBuf Cap {} head {} batch {} (mode {}, N {})", cap, rd64(hdr, 0), b, mode, n);
                    auto I = both(in, g, what);
                    if (!I) return;
                    const RegionBuf& h1 = I->regs[size_t(in.region_of[1])];
                    const RegionBuf& it1 = I->regs[size_t(in.region_of[4])];
                    uint64_t k = 0;
                    RegionBuf want_items = items0;
                    if (mode == 0) {
                        k = std::min<uint64_t>(n, cap - ref.size());
                        for (uint64_t i = 0; i < k; ++i) ref.push_back(rd64(items0, size_t(8 * i)));
                    } else if (mode == 1) {
                        k = std::min<uint64_t>(n, ref.size());
                        for (uint64_t i = 0; i < k; ++i) {
                            wr64(want_items, size_t(8 * i), ref.front());
                            ref.pop_front();
                        }
                    }
                    const uint64_t head1 = rd64(hdr, 0) + (mode == 1 ? k : 0), tail1 = rd64(hdr, 8) + (mode == 0 ? k : 0);
                    if (!check(I->ret == k && rd64(h1, 0) == head1 && rd64(h1, 8) == tail1, what,
                               std::format("result {} / head' {} / tail' {} != std::deque model {} / {} / {}", I->ret, rd64(h1, 0), rd64(h1, 8), k,
                                           head1, tail1))) {
                        return;
                    }
                    if (!check(it1.bytes == want_items.bytes, what, "Items' != std::deque model (dequeued prefix / untouched tail)")) return;
                    hdr = h1;
                    buf = I->regs[size_t(in.region_of[2])];
                    ++S_.runs;
                }
            }
        }
    }

    void sort(Rng& g) {
        static constexpr uint64_t kNs[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 32, 33, 64, 100, 255, 256, 513, 1024};
        int run = 0;
        for (uint64_t n : kNs) {
            if (auto b = p22::size_bound_of(M_, M_.params[0].name); b && n > *b) continue;
            for (int mode = 0; mode < (n > 300 ? 2 : 6) && !failed; ++mode, ++run) {
                Inputs in;
                in.argv.assign(M_.params.size(), 0);
                in.argv[0] = n;
                std::string why;
                if (!shape_regions(M_, in, why)) return bad("Sort", why);
                RegionBuf& a = in.regs[size_t(in.region_of[1])];
                std::vector<uint64_t> v(n);
                for (uint64_t i = 0; i < n; ++i) {
                    switch (mode) {
                        case 0: v[i] = g.next(); break;
                        case 1: v[i] = g.below(4); break;
                        case 2: v[i] = i; break;
                        case 3: v[i] = n - i; break;
                        case 4: v[i] = 7; break;
                        default: v[i] = p22::special_int(g, 64, false); break;
                    }
                    wr64(a, size_t(8 * i), v[i]);
                }
                const std::string what = std::format("Sort N {} data class {}", n, mode);
                auto I = both(in, g, what);
                if (!I) return;
                // reference: the same gap sequence N >> 1, N >> 2, .., 1 with gapped insertion, counting shifts
                std::vector<uint64_t> w = v;
                uint64_t shifts = 0;
                for (uint64_t gap = n >> 1; gap > 0; gap >>= 1) {
                    for (uint64_t i = gap; i < n; ++i) {
                        const uint64_t t = w[i];
                        uint64_t j = i;
                        while (j >= gap && w[j - gap] > t) {
                            w[j] = w[j - gap];
                            j -= gap;
                            ++shifts;
                        }
                        w[j] = t;
                    }
                }
                std::vector<uint64_t> s = v;
                std::ranges::sort(s);
                const RegionBuf& a1 = I->regs[size_t(in.region_of[1])];
                bool ok = true;
                for (uint64_t i = 0; i < n && ok; ++i) {
                    ok = check(rd64(a1, size_t(8 * i)) == s[i], what, std::format("A'[{}] = {} != std::sort {}", i, rd64(a1, size_t(8 * i)), s[i]));
                }
                if (!ok) return;
                if (!check(I->ret == shifts, what, std::format("result {} != reference shift count {}", I->ret, shifts))) return;
                ++S_.runs;
            }
        }
    }

    void radix_sort(Rng& g) {
        static constexpr uint64_t kNs[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33, 64, 100, 255, 256, 257, 513, 1024};
        for (uint64_t n : kNs) {
            if (auto b = p22::size_bound_of(M_, M_.params[0].name); b && n > *b) continue;
            for (int mode = 0; mode < (n > 300 ? 3 : 18) && !failed; ++mode) {
                Inputs in;
                in.argv.assign(M_.params.size(), 0);
                in.argv[0] = n;
                std::string why;
                if (!shape_regions(M_, in, why)) return bad("RadixSort", why);
                RegionBuf& a = in.regs[size_t(in.region_of[1])];
                // the scratch regions hold garbage on entry: the result may not depend on it
                for (size_t k : {2, 3}) {
                    for (uint8_t& b : in.regs[size_t(in.region_of[k])].bytes) b = uint8_t(g.next());
                }
                std::vector<uint64_t> v(n);
                const uint64_t base = g.next();
                for (uint64_t i = 0; i < n; ++i) {
                    switch (mode) {
                        case 0: v[i] = g.next(); break;
                        case 1: v[i] = g.next() >> 32; break;                     // passes 4..7 skipped
                        case 2: v[i] = g.below(4) << (8 * (n % 8)); break;         // one lane, many duplicates
                        case 3: v[i] = i; break;
                        case 4: v[i] = n - i; break;
                        case 5: v[i] = base; break;                               // every pass skipped
                        case 6: v[i] = g.next() >> 48; break;
                        case 7: v[i] = g.next() & 0xFF00FF0000FF00FFull; break;   // interleaved active / skipped lanes
                        case 8: v[i] = base ^ (g.below(2) << 63); break;
                        case 9: v[i] = p22::special_int(g, 64, false); break;
                        default: v[i] = (base & ~(uint64_t(255) << (8 * (mode - 10)))) | (g.below(256) << (8 * (mode - 10))); break;
                    }
                    wr64(a, size_t(8 * i), v[i]);
                }
                const std::string what = std::format("RadixSort N {} data class {}", n, mode);
                auto I = both(in, g, what);
                if (!I) return;
                uint64_t lanes = 0;  // reference result: the byte lanes in which at least two keys differ
                for (int p = 0; p < 8; ++p) {
                    lanes += std::ranges::any_of(v, [&](uint64_t x) { return uint8_t(x >> (8 * p)) != uint8_t(v[0] >> (8 * p)); });
                }
                std::ranges::sort(v);
                const RegionBuf& a1 = I->regs[size_t(in.region_of[1])];
                for (uint64_t i = 0; i < n; ++i) {
                    if (!check(rd64(a1, size_t(8 * i)) == v[i], what,
                               std::format("A'[{}] = {} != std::sort {}", i, rd64(a1, size_t(8 * i)), v[i]))) {
                        return;
                    }
                }
                if (!check(I->ret == lanes, what, std::format("result {} != {} byte lanes with differing keys", I->ret, lanes))) return;
                ++S_.runs;
            }
        }
    }

private:
    const UnitModel& M_;
    std::span<const XInst> A_;
    TierReport& R_;
    OracleStats& S_;
};

// ---- the differential binding over capacity / dimension classes ------------------------------------------------
// Parameter roles: the trip dimension, req proof.pow2 capacities, other region extents (bounded small), plain scalars.
inline void fill_inputs(const UnitModel& M, Inputs& in, uint64_t n, int rep, Rng& g) {
    std::set<std::string, std::less<>> extents;
    for (const Param& p : M.params) {
        if (!p.region) continue;
        if (auto ex = parse_ex(p.size_expr)) {
            std::function<void(const Ex&)> names = [&](const Ex& e) {
                if (e.k == Ex::K::Sym) extents.insert(e.name);
                for (const Ex& k : e.kids) names(k);
            };
            names(*ex);
        }
    }
    in.argv.assign(M.params.size(), 0);
    for (size_t pi = 0; pi < M.params.size(); ++pi) {
        const Param& p = M.params[pi];
        if (p.region) continue;
        const auto bound = p22::size_bound_of(M, p.name);
        if (int(pi) == M.trip) {
            in.argv[pi] = n;
        } else if (M.is_pow2_param(p.name)) {
            uint64_t v = uint64_t(1) << g.below(7);
            while (bound && v > *bound && v > 1) v >>= 1;
            in.argv[pi] = v;
        } else if (extents.count(p.name)) {
            const uint64_t lim = std::min<uint64_t>(bound.value_or(64), 64);
            in.argv[pi] = rep % 4 == 0 ? std::min<uint64_t>(n, lim) : g.below(lim + 1);
        } else if (p.f64) {
            in.argv[pi] = p22::dbits(p22::rand_f64(g));
        } else {
            const int bits = int_bits(p.type) ? int_bits(p.type) : 64;
            in.argv[pi] = trunc_to(rep % 3 == 0 ? p22::small_int(g) : p22::special_int(g, bits, p22::is_signed_t(p.type)), bits);
        }
    }
    std::string why;
    if (!shape_regions(M, in, why, p22::kCorpusElems)) return;
    size_t u8s = 0;
    for (size_t pi = 0; pi < M.params.size(); ++pi) {
        if (in.region_of[pi] < 0) continue;
        RegionBuf& rb = in.regs[size_t(in.region_of[pi])];
        const size_t cnt = rb.bytes.size() / std::max<size_t>(rb.es, 1);
        if (rb.elem == "u8") {
            // byte strings: random bytes, a small ASCII alphabet, well-formed and corrupted UTF-8; a later byte region
            // sometimes copies a slice of the first (a present needle)
            rb.bytes = utf8_text(g, cnt, (rep + int(u8s)) % 4);
            if (u8s > 0 && rep % 3 == 0) {
                const RegionBuf& first = in.regs[size_t(in.region_of[0] >= 0 ? in.region_of[0] : 0)];
                for (const RegionBuf& o : in.regs) {
                    if (&o == &rb || o.elem != "u8" || o.bytes.size() < cnt) continue;
                    const size_t p = size_t(g.below(o.bytes.size() - cnt + 1));
                    std::copy_n(o.bytes.begin() + std::ptrdiff_t(p), cnt, rb.bytes.begin());
                    break;
                }
                (void)first;
            }
            ++u8s;
        } else {
            p22::fill_region(M, rb, cnt, rep % 4, g);
        }
    }
}

inline void differential(const UnitModel& M, std::span<const XInst> A, TierReport& R, OracleStats& S) {
    static constexpr uint64_t kNs[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 64, 100};
    Rng g{0xA5A5'5A5A'1234'5678ull ^ uint64_t(std::hash<std::string>{}(M.unit))};
    size_t failures = 0, runs = 0;
    uint64_t cap_ops = 0, cap_fails = 0, out_bytes = 0;
    for (uint64_t n : kNs) {
        const int reps = p22::corpus_reps(M, n <= 9 ? 24 : 10, 4);
        for (int rep = 0; rep < reps && failures == 0; ++rep) {
            Inputs in;
            fill_inputs(M, in, n, rep, g);
            if (in.regs.size() != size_t(std::ranges::count_if(M.params, [](const Param& p) { return p.region; }))) {
                fail(R, "tier1.p23_mc_binding", "@axiom", std::format("N = {} run {}: a region extent is not evaluable", n, rep));
                return;
            }
            const HostedRun H = run_both(M, A, in, g, corpus_host(M, g, rep));
            S.ir_steps += H.I.steps;
            if (!H.I.ok) {
                fail(R, "tier1.p23_interp", "@wave", std::format("N = {} run {}: {}", n, rep, H.I.err));
                ++failures;
                continue;
            }
            S.emu_steps += H.Mr.steps;
            const std::string& d = H.diff;
            if (H.host) cap_ops += H.host->io_ops, cap_fails += H.host->fails, out_bytes += H.host->out.size();
            if (!d.empty()) {
                std::string args;
                for (size_t pi = 0; pi < M.params.size(); ++pi) {
                    if (!M.params[pi].region) args += std::format(" {}={}", M.params[pi].name, in.argv[pi]);
                }
                fail(R, "tier1.p23_mc_binding", "machine code", std::format("N = {} run {} ({} ): {}", n, rep, args, d));
                ++failures;
                continue;
            }
            ++runs;
        }
    }
    if (!failures) {
        R.proofs.push_back(std::format("Phase 2.3 differential binding: {} runs over every capacity / dimension class ({} in 0..100, req proof.pow2 "
                                       "capacities 1..64, bounded extents, UTF-8 byte classes, special / small / ascending / random data): "
                                       "machine == @wave / @fn semantics bit-exactly (result, every region byte, rsp, rbx/rbp/rsi/rdi/r12..r15, "
                                       "xmm6..xmm15)",
                                       runs, M.trip_name()));
        ++R.obligations;
        if (M.phase24()) {
            R.proofs.push_back(std::format("Phase 2.4 reference-host binding of a Phase 2.3 unit: {} admitted capability operations ({} failing outcomes), "
                                           "{} B of captured stdout; operation trace, stdout and poll count == @wave semantics on every run; "
                                           "KernelCtx untouched outside cap_args",
                                           cap_ops, cap_fails, out_bytes));
            ++R.obligations;
        }
    }
}

// ---- Shell sort gap schedule: structural binding for EVERY N <= the req proof.size bound ---------------------------
// The finite oracle samples N <= 1024 only; the parts of the canonical Shell sort that decide the result for larger N
// are pinned structurally instead:
//   @wave body      pure prologue `%g0 = bit.shr(N, 1)`, `%z = const.u64(0)`; exactly one top-level gap loop
//                   `wave.while iter(%gap = %g0, %sw = %z) -> (%gapf, %swf)` immediately followed by the final
//                   `wave.return(%swf)` (the shift count is returned unchanged: no N-dependent post-processing)
//   gap loop        proof.terminates(max_steps = K) with a constant K >= bit_width(Nmax >> 1) (the number of non-zero gaps
//                   N >> 1, N >> 2, .., 1 at the size bound Nmax: a smaller budget truncates the schedule before gap 1);
//                   wave.cond(cmp.ne(%gap, 0)) before any memory access or nested loop; one gapped insertion pass
//                   `wave.for %i = %gap to N step 1 iter(%s = %sw) -> (%s1)`; the final `wave.yield(%gap1, %s1)` with
//                   `%gap1 = bit.shr(%gap, 1)` (the exact halving step: shift amount literal 1)
inline void sort_structure(const UnitModel& M, TierReport& R) {
    const size_t before = R.diagnostics.size();
    auto bad = [&](const std::string& where, const std::string& msg) { fail(R, "tier1.p23_sort_schedule", where, msg); };
    if (M.params.empty() || !M.wave) return bad("@wave", "no dimension parameter / @wave body");
    const std::string& N = M.params[0].name;
    const std::vector<Stmt>& body = M.wave->body;
    auto is_lit = [](std::string_view a, uint64_t v) { return p22::parse_lit(a) == v && trim(a) == std::to_string(v); };
    std::map<std::string, Def, std::less<>> top;
    size_t li = body.size();
    for (size_t i = 0; i < body.size(); ++i) {
        const Stmt& st = body[i];
        if (st.head.starts_with("wave.while ")) {
            if (li != body.size()) return bad("@wave", "more than one top-level wave.while: the gap loop must be unique");
            li = i;
            continue;
        }
        if (li != body.size()) continue;
        auto d = parse_def(st.head);
        if (!d || st.has_block || (d->op != "const.u64" && d->op != "bit.shr")) {
            return bad(std::format("'{}'", st.head), "the prologue of the gap loop may only define the initial gap and the zero shift count");
        }
        top[d->lhs] = *d;
    }
    if (li == body.size() || li + 2 != body.size()) {
        return bad("@wave", "the gap loop wave.while must be the last statement before the final wave.return");
    }
    const Stmt& loop = body[li];
    const std::string lw = std::format("'{}'", loop.head);
    const CfHead ch = parse_cf_head(loop.head);
    if (ch.iters.size() != 2 || ch.results.size() != 2) return bad(lw, "the gap loop must carry exactly iter(%gap, %shifts) -> (%gapf, %swf)");
    const std::string& gap = ch.iters[0].first;
    const std::string& sw = ch.iters[1].first;
    {
        auto g0 = top.find(trim(ch.iters[0].second));
        auto z = top.find(trim(ch.iters[1].second));
        if (g0 == top.end() || g0->second.op != "bit.shr" || g0->second.args.size() != 2 || trim(g0->second.args[0]) != N ||
            !is_lit(g0->second.args[1], 1)) {
            return bad(lw, std::format("the initial gap must be bit.shr({}, 1)", N));
        }
        if (z == top.end() || z->second.op != "const.u64" || z->second.args.size() != 1 || !is_lit(z->second.args[0], 0)) {
            return bad(lw, "the initial shift count must be const.u64(0)");
        }
    }
    {
        auto rc = parse_call(body.back().head);
        if (!rc || rc->name != "wave.return" || rc->args.size() != 1 || trim(rc->args[0]) != trim(ch.results[1].first)) {
            return bad(std::format("'{}'", body.back().head),
                       std::format("the unit must return the gap loop's shift count {} unchanged", trim(ch.results[1].first)));
        }
    }
    // step budget: K >= bit_width(Nmax >> 1) halvings, so gap reaches 1 (and then 0) for every N <= Nmax
    const auto nmax = p22::size_bound_of(M, N);
    if (!nmax) return bad("@axiom", std::format("the gap schedule needs a req proof.size({} <= ..) bound", N));
    const uint64_t need = uint64_t(std::bit_width(*nmax >> 1));
    const std::vector<Stmt>& lb = loop.body;
    std::optional<uint64_t> k;
    if (!lb.empty()) {
        if (auto c = parse_call(lb.front().head); c && c->name == "proof.terminates" && c->args.size() == 1 &&
                                                   trim(c->args[0]).starts_with("max_steps = ")) {
            k = p22::parse_lit(trim(c->args[0]).substr(12));
        }
    }
    if (!k) return bad(lw, "the gap loop needs a constant proof.terminates(max_steps = K) first");
    if (*k < need) {
        return bad(lw, std::format("max_steps = {} < bit_width({} >> 1) = {}: the gap schedule {} >> 1, {} >> 2, .., 1 is truncated before gap 1 "
                                   "(e.g. {} = {} needs {} iterations)",
                                   *k, *nmax, need, N, N, N, *nmax, need));
    }
    // wave.cond(cmp.ne(%gap, 0)) before any memory access / nested construct; one insertion pass; exact halving yield
    std::map<std::string, Def, std::less<>> in;
    bool cond = false;
    const Stmt* pass = nullptr;
    size_t passes = 0;
    for (size_t i = 1; i < lb.size(); ++i) {
        const Stmt& st = lb[i];
        if (auto d = parse_def(st.head)) in[d->lhs] = *d;
        if (auto c = parse_call(st.head); c && c->name == "wave.cond") {
            auto d = c->args.size() == 1 ? in.find(trim(c->args[0])) : in.end();
            const bool ne0 = d != in.end() && d->second.op == "cmp.ne" && d->second.args.size() == 2 &&
                             ((trim(d->second.args[0]) == gap && is_lit(d->second.args[1], 0)) ||
                              (trim(d->second.args[1]) == gap && is_lit(d->second.args[0], 0)));
            if (cond || !ne0) return bad(std::format("'{}'", st.head), std::format("the gap loop must continue exactly while cmp.ne({}, 0)", gap));
            cond = true;
            continue;
        }
        if (!cond && (st.has_block || !parse_def(st.head))) {
            return bad(std::format("'{}'", st.head), "the gap loop must test wave.cond before any memory access or nested construct");
        }
        if (st.head.starts_with("wave.for ")) {
            pass = &st;
            ++passes;
        }
        if (auto d = parse_def(st.head); d && (d->lhs == gap || d->lhs == sw)) {
            return bad(std::format("'{}'", st.head), "the gap loop redefines a loop-carried value");
        }
    }
    if (!cond) return bad(lw, std::format("the gap loop needs wave.cond(cmp.ne({}, 0))", gap));
    if (passes != 1 || !pass) return bad(lw, "the gap loop must hold exactly one gapped insertion pass wave.for");
    const auto L = parse_loop(pass->head);
    const CfHead ph = parse_cf_head(pass->head);
    const std::string pw = std::format("'{}'", pass->head);
    if (!L || trim(L->lb) != gap || trim(L->ub) != N || !is_lit(L->step, 1) || ph.iters.size() != 1 || ph.results.size() != 1 ||
        trim(ph.iters[0].second) != sw) {
        return bad(pw, std::format("the insertion pass must be wave.for %i = {} to {} step 1 iter(%s = {}) -> (%s1)", gap, N, sw));
    }
    auto y = parse_call(lb.back().head);
    if (!y || y->name != "wave.yield" || y->args.size() != 2) return bad(lw, "the gap loop must end with wave.yield(%gap1, %s1)");
    auto g1 = in.find(trim(y->args[0]));
    if (g1 == in.end() || g1->second.op != "bit.shr" || g1->second.args.size() != 2 || trim(g1->second.args[0]) != gap ||
        !is_lit(g1->second.args[1], 1)) {
        return bad(std::format("'{}'", lb.back().head), std::format("the next gap must be exactly bit.shr({}, 1)", gap));
    }
    if (trim(y->args[1]) != trim(ph.results[0].first)) {
        return bad(std::format("'{}'", lb.back().head), "the gap loop must carry the insertion pass's shift count unchanged");
    }
    if (R.diagnostics.size() == before) {
        R.proofs.push_back(std::format("Shell sort gap schedule (every {} <= {}): gaps {} >> 1, >> 2, .., 1 by exact bit.shr(.., 1) halving, "
                                       "max_steps = {} >= bit_width({} >> 1) = {} iterations, loop exits only on gap == 0, one gapped "
                                       "insertion pass per gap, shift count returned unchanged",
                                       N, *nmax, N, *k, *nmax, need));
        ++R.obligations;
    }
}

// ---- LSD radix sort: the whole @wave body pinned for EVERY N <= the req proof.size bound ----------------------------
// The finite oracle samples N <= 1024 only. The body must therefore equal the reference program below statement by
// statement, up to a bijective renaming of SSA values and the parameter names ($k = parameter k). proof.* witnesses are
// left out (Tier 2 proves them on the unit itself) and so is the unroll factor (Tier 1 / 3 bind the machine code to the
// @wave semantics). Why the reference program meets its contract for every N:
//   * N <= 1: A is sorted, no lane differs, the result is 0.
//   * %diff = OR over i of (A[i] xor A[0]): byte p of %diff is 0 iff all keys agree in byte p. A pass over such a lane is
//     the identity permutation, so it is skipped, and the count of executed passes is the contract's result.
//   * An executed pass zeroes all 256 counters, counts the N bucket bytes of SRC and replaces the counters by their
//     exclusive prefix sums: the buckets own disjoint ranges that partition [0, N). The scatter takes the keys in order
//     and post-increments the bucket cursor, so %pos runs over [0, N) exactly once (the `%pos < N` guard, which Tier 2
//     needs to bound the store without this counting argument, never skips a key) and the pass is a stable sort by byte p.
//   * %np counts the executed passes, its parity names the buffer that holds the keys (even: A, odd: Tmp); by induction on
//     p the keys are sorted by their low 8 * (p + 1) bits. After p = 7 an odd parity copies Tmp back: A is sorted.
inline constexpr std::string_view kRadixReference[] = {
    "%z:u64 = const.u64(0)", "%many:bool = cmp.gt($0, 1)", "wave.if (%many) -> (%res:u64)", "{",
    "%a0:u64 = load.scalar<u64>($1, %z)",
    "wave.for %d = 0 to $0 step 1 iter(%or0 = %z) -> (%diff)", "{",
    "%dx:u64 = load.scalar<u64>($1, %d)", "%dy:u64 = bit.xor(%dx, %a0)", "%or1:u64 = bit.or(%or0, %dy)", "wave.yield(%or1)", "}",
    "wave.for %p = 0 to 8 step 1 iter(%np = %z) -> (%npf)", "{",
    "%s:u64 = bit.shl(%p, 3)", "%ds:u64 = bit.shr(%diff, %s)", "%dm:u64 = bit.and(%ds, 255)", "%act:bool = cmp.ne(%dm, 0)",
    "wave.if (%act) -> (%np1:u64)", "{",
    "wave.for %e = 0 to 256 step 1", "{", "store.scalar<u64>($3, %e, %z)", "}",
    "%par:u64 = bit.and(%np, 1)", "%intmp:bool = cmp.ne(%par, 0)",
    "wave.if (%intmp)", "{", "@pass($2, $1)", "}", "wave.else", "{", "@pass($1, $2)", "}",
    "%npi:u64 = iadd(%np, 1)", "wave.yield(%npi)", "}", "wave.else", "{", "wave.yield(%np)", "}",
    "wave.yield(%np1)", "}",
    "%fpar:u64 = bit.and(%npf, 1)", "%odd:bool = cmp.ne(%fpar, 0)",
    "wave.if (%odd)", "{", "wave.for %k = 0 to $0 step 1", "{",
    "%kx:u64 = load.scalar<u64>($2, %k)", "store.scalar<u64>($1, %k, %kx)", "}", "}",
    "wave.yield(%npf)", "}", "wave.else", "{", "wave.yield(%z)", "}", "wave.return(%res)"};
// One counting pass, instantiated as @pass(SRC, DST); '#' tags its SSA values with the instance.
inline constexpr std::string_view kRadixPass[] = {
    "wave.for %h# = 0 to $0 step 1", "{",
    "%hx#:u64 = load.scalar<u64>(@SRC, %h#)", "%hs#:u64 = bit.shr(%hx#, %s)", "%hb#:u64 = bit.and(%hs#, 255)",
    "%hc#:u64 = load.scalar<u64>($3, %hb#)", "%hn#:u64 = iadd(%hc#, 1)", "store.scalar<u64>($3, %hb#, %hn#)", "}",
    "wave.for %c# = 0 to 256 step 1 iter(%run# = %z) -> (%tot#)", "{",
    "%cnt#:u64 = load.scalar<u64>($3, %c#)", "store.scalar<u64>($3, %c#, %run#)", "%nx#:u64 = iadd(%run#, %cnt#)", "wave.yield(%nx#)", "}",
    "wave.for %i# = 0 to $0 step 1", "{",
    "%x#:u64 = load.scalar<u64>(@SRC, %i#)", "%xs#:u64 = bit.shr(%x#, %s)", "%b#:u64 = bit.and(%xs#, 255)",
    "%pos#:u64 = load.scalar<u64>($3, %b#)", "%pn#:u64 = iadd(%pos#, 1)", "store.scalar<u64>($3, %b#, %pn#)",
    "%ok#:bool = cmp.lt(%pos#, $0)", "wave.if (%ok#)", "{", "store.scalar<u64>(@DST, %pos#, %x#)", "}", "}"};

inline void radix_structure(const UnitModel& M, TierReport& R) {
    auto bad = [&](const std::string& where, const std::string& msg) { fail(R, "tier1.p23_radix_program", where, msg); };
    const auto nmax = M.params.empty() ? std::nullopt : p22::size_bound_of(M, M.params[0].name);
    if (M.params.size() != 4 || !M.wave) return bad("@wave", "no (N, A, Tmp, Hist) signature / @wave body");
    if (!nmax) return bad("@axiom", std::format("the radix sort needs a req proof.size({} <= ..) bound", M.params[0].name));
    auto replace_all = [](std::string t, std::string_view from, std::string_view to) {
        for (size_t p = t.find(from); p != std::string::npos; p = t.find(from, p + to.size())) t.replace(p, from.size(), to);
        return t;
    };
    std::vector<std::string> ref;
    int pass = 0;
    for (std::string_view l : kRadixReference) {
        if (!l.starts_with("@pass(")) {
            ref.push_back(subst(l, M, ""));
            continue;
        }
        const std::string tag = std::to_string(pass++);
        for (std::string_view q : kRadixPass) {
            std::string t = replace_all(std::string(q), "#", tag);
            t = replace_all(replace_all(std::move(t), "@SRC", l.substr(6, 2)), "@DST", l.substr(10, 2));
            ref.push_back(subst(t, M, ""));
        }
    }
    std::vector<std::string> have;
    std::function<void(const std::vector<Stmt>&)> flat = [&](const std::vector<Stmt>& b) {
        for (const Stmt& s : b) {
            if (s.head.starts_with("proof.")) continue;
            std::string h = p22::norm_ws(s.head);
            if (const size_t u = h.find(" unroll("); h.starts_with("wave.for ") && u != std::string::npos) {
                h.erase(u, h.find(')', u) + 1 - u);
            }
            have.push_back(std::move(h));
            if (s.has_block) {
                have.emplace_back("{");
                flat(s.body);
                have.emplace_back("}");
            }
        }
    };
    flat(M.wave->body);
    // equality up to a bijection of the %names
    std::map<std::string, std::string, std::less<>> fwd, rev;
    auto same = [&](std::string_view a, std::string_view b) {
        auto name = [](std::string_view t, size_t i) {
            size_t e = i + 1;
            while (e < t.size() && (std::isalnum(static_cast<unsigned char>(t[e])) || t[e] == '_')) ++e;
            return t.substr(i, e - i);
        };
        size_t i = 0, j = 0;
        while (i < a.size() && j < b.size()) {
            if (a[i] != b[j]) return false;
            if (a[i] != '%') {
                ++i, ++j;
                continue;
            }
            const std::string_view x = name(a, i), y = name(b, j);
            if (fwd.emplace(x, y).first->second != y || rev.emplace(y, x).first->second != x) return false;
            i += x.size(), j += y.size();
        }
        return i == a.size() && j == b.size();
    };
    for (size_t k = 0; k < std::max(ref.size(), have.size()); ++k) {
        const std::string h = k < have.size() ? have[k] : "end of body", r = k < ref.size() ? p22::norm_ws(ref[k]) : "end of body";
        if (k >= have.size() || k >= ref.size() || !same(h, r)) {
            return bad(std::format("'{}'", h), std::format("the @wave body is not the reference LSD radix sort (expected '{}' up to SSA names)", r));
        }
    }
    R.proofs.push_back(std::format("LSD radix sort program (every {} <= {}): the @wave body is the reference 8-bit LSD radix sort up to SSA names "
                                   "({} statements: key-difference scan, 8 byte lanes with constant-lane skip, zero / count / exclusive prefix sum / "
                                   "stable scatter per active lane, {} <-> {} ping-pong by pass parity, odd-parity copy-back)",
                                   M.params[0].name, *nmax, size_t(std::ranges::count_if(have, [](const std::string& t) { return t != "{" && t != "}"; })),
                                   M.params[1].name, M.params[2].name));
    ++R.obligations;
}

// ---- Tier 1 ------------------------------------------------------------------------------------------------------
inline void tier1_contracts(const UnitModel& M, TierReport& R, const std::vector<Access>& acc) {
    const size_t before = R.diagnostics.size();
    // (a) the hybrid parse of the preconditions == the Minimal TCB's own IrContract (param indices, B, A, modes)
    if (!M.tcb_contract_ok) {
        fail(R, "tier1.p23_contract_binding", "@axiom", "verify_ir rejects the IR: no Phase 2.3 contract is established");
        return;
    }
    const IrContract& C = M.tcb_contract;
    auto pname = [&](size_t i) { return i < M.params.size() ? M.params[i].name : std::string("?"); };
    bool same = C.arena_reqs.size() == M.arena.size() && C.borrow_reqs.size() == M.borrows.size() && C.pow2_params.size() == M.pow2.size();
    for (size_t k = 0; same && k < M.arena.size(); ++k) {
        same = pname(C.arena_reqs[k].param_index) == M.arena[k].region && C.arena_reqs[k].max_bytes == M.arena[k].max_bytes &&
               C.arena_reqs[k].align == M.arena[k].align;
    }
    for (size_t k = 0; same && k < M.borrows.size(); ++k) {
        same = pname(C.borrow_reqs[k].param_index) == M.borrows[k].first && C.borrow_reqs[k].exclusive == M.borrows[k].second;
    }
    for (size_t k = 0; same && k < M.pow2.size(); ++k) same = pname(C.pow2_params[k]) == M.pow2[k];
    if (!same) {
        fail(R, "tier1.p23_contract_binding", "@axiom", "the arena / borrow / pow2 preconditions differ from the Minimal TCB's IrContract");
        return;
    }
    // (b) borrow modes == IR effects
    Effects E = body_effects(M, M.wave->body);
    size_t excl = 0, shared = 0;
    for (const Param& p : M.params) {
        if (!p.region) continue;
        auto it = std::ranges::find_if(M.borrows, [&](const auto& b) { return b.first == p.name; });
        const bool written = E.written.count(p.name) > 0;
        if (it == M.borrows.end()) {
            fail(R, "tier1.p23_borrow", p.name, "every region of a Phase 2.3 unit states req proof.borrow(R, shared|exclusive)");
            continue;
        }
        if (written && !it->second) fail(R, "tier1.p23_borrow", p.name, "the IR writes this region but it is only borrowed shared");
        if (!written && it->second) {
            fail(R, "tier1.p23_borrow", p.name, "exclusive borrow of a region the IR never writes (over-claimed: an aliasing caller is rejected for nothing)");
        }
        (it->second ? excl : shared) += 1;
    }
    // (c) arena reservations: exclusive regions, alignment == req proof.align
    for (const UnitModel::ArenaDecl& a : M.arena) {
        auto b = std::ranges::find_if(M.borrows, [&](const auto& x) { return x.first == a.region; });
        if (b == M.borrows.end() || !b->second) fail(R, "tier1.p23_arena", a.region, "arena.reserve_va names a region without an exclusive borrow");
        std::optional<uint64_t> al;
        for (const IrContract::IrParamSpec& ps : C.params) {
            if (ps.name == a.region && ps.req_align > 1) al = ps.req_align;
        }
        // the gate enforces both (address % A == 0 and % proof.align == 0): the reservation may be aligned more strictly
        // than the accesses need, never less
        if (!al || a.align % *al != 0) {
            fail(R, "tier1.p23_arena", a.region, std::format("arena align = {} but req proof.align({}, {})", a.align, a.region, al ? std::to_string(*al) : "absent"));
        }
    }
    // (d) bitmask indices: exactly bit.and(x, isub(P, 1)) over a pow2 extent P, or bit.and(x, K) with a literal K below the
    // literal extent of the region (x & K <= K < E for every x; Tier 2 proves it bit-precisely)
    size_t masked = 0, const_masked = 0;
    std::set<std::string, std::less<>> used_pow2;
    for (const Access& x : acc) {
        if (!x.masked) continue;
        const auto lit_extent = p22::parse_lit(x.extent);
        if (x.mask_param.empty() && x.mask_lit && lit_extent) {
            if (*x.mask_lit < *lit_extent) {
                ++const_masked;
            } else {
                fail(R, "tier1.p23_mask", x.head, std::format("constant bitmask index {} = x & {} reaches past the {} elements of {}", x.index,
                                                              *x.mask_lit, *lit_extent, x.region));
            }
        } else if (x.mask_param.empty()) {
            fail(R, "tier1.p23_mask", x.head, std::format("bitmask index {} is not x & (P - 1) (mask operand '{}')", x.index, x.mask_other));
        } else if (!M.is_pow2_param(x.mask_param)) {
            fail(R, "tier1.p23_mask", x.head, std::format("bitmask index {} wraps by {} - 1 without req proof.pow2({})", x.index, x.mask_param, x.mask_param));
        } else if (x.extent != x.mask_param) {
            fail(R, "tier1.p23_mask", x.head, std::format("bitmask index {} wraps by {} - 1 but {} has extent {}", x.index, x.mask_param, x.region, x.extent));
        } else {
            ++masked;
            used_pow2.insert(x.mask_param);
        }
    }
    for (const std::string& p : M.pow2) {
        if (!used_pow2.count(p)) fail(R, "tier1.p23_mask", p, std::format("req proof.pow2({}) bounds no bitmask-wrapped index of a region with extent {}", p, p));
    }
    // (e) every computed index carries a dominating proof.bounds witness against its region's extent
    size_t computed = 0, witnessed = 0;
    for (const Access& x : acc) {
        if (x.iv || x.literal) continue;
        ++computed;
        if (x.witnessed) ++witnessed;
        else fail(R, "tier1.p23_bounds", x.head, std::format("computed index {} has no dominating proof.bounds({} < {})", x.index, x.index, x.extent));
    }
    if (R.diagnostics.size() == before) {
        std::string arenas;
        for (const auto& a : M.arena) arenas += std::format("{}{}<= {} B align {}", arenas.empty() ? "" : ", ", a.region, a.max_bytes, a.align);
        R.proofs.push_back(std::format("Phase 2.3 contract binding: arena / borrow / pow2 preconditions == the Minimal TCB's IrContract; borrow modes "
                                       "== IR effects ({} exclusive regions written, {} shared regions only read, helpers followed through "
                                       "call.direct); arena reservations [{}] on exclusive regions aligned at least as req proof.align; {} bitmask "
                                       "index(es) exactly x & (P - 1) over req proof.pow2 extents {{{}}}{}; {} of {} computed indices dominated by "
                                       "a proof.bounds witness against their region extent",
                                       excl, shared, arenas, masked,
                                       [&] {
                                           std::string s;
                                           for (const auto& p : used_pow2) s += (s.empty() ? "" : ", ") + p;
                                           return s;
                                       }(),
                                       const_masked ? std::format(", {} constant bitmask index(es) x & K with K < the literal extent", const_masked) : "",
                                       witnessed, computed));
        ++R.obligations;
    }
}

// Struct stride binding: every computed-index access to a region of a non-power-of-two struct is addressed as
// [base + r*s + off] with r = lea [x + x*(m-1)] (m*s == sizeof(T)) or an imul by sizeof(T) / sizeof(T)/s, off a field offset.
inline void tier1_strides(const UnitModel& M, std::span<const XInst> A, TierReport& R, const std::vector<Access>& acc) {
    std::map<uint64_t, std::pair<size_t, std::set<uint64_t>>> want;  // elem size -> (# IR computed-index accesses, field offsets)
    for (const Access& x : acc) {
        if (x.literal) continue;
        const int pi = M.param_index(x.region);
        if (pi < 0) continue;
        const Param& p = M.params[size_t(pi)];
        const StructDecl* sd = M.types.find_struct(p.elem);
        if (!sd || std::has_single_bit(uint64_t(p.elem_bytes))) continue;
        auto& w = want[p.elem_bytes];
        ++w.first;
        for (const StructField& f : sd->fields) w.second.insert(f.offset);
    }
    if (want.empty()) return;
    std::map<uint64_t, size_t> have;
    std::string bad;
    for (size_t i = 0; i < A.size(); ++i) {
        const XInst& x = A[i];
        if (!x.mem || x.m.index < 0 || x.m.vsib || is_lea(x)) continue;
        // the definition of the index register reaching this access inside its straight-line run
        for (size_t q = i; q-- > 0;) {
            const XInst& d = A[q];
            if (d.flow != Flow::Seq || d.call) break;
            if (!((gpr_defs(d) >> x.m.index) & 1u)) continue;
            uint64_t m = 0;
            if (is_lea(d) && d.mem && d.m.base == d.m.index && d.m.base >= 0 && d.m.disp == 0 && !d.m.vsib && d.reg == x.m.index) {
                m = uint64_t(d.m.scale) + 1;
            }
            if (m == 0) break;
            const uint64_t stride = m * uint64_t(x.m.scale);
            auto it = want.find(stride);
            if (it == want.end()) {
                bad += std::format(" {}: stride {}", at(x), stride);
            } else if (!it->second.second.count(uint64_t(x.m.disp))) {
                bad += std::format(" {}: displacement {} is no field offset of the {}-byte element", at(x), x.m.disp, stride);
            } else {
                ++have[stride];
            }
            break;
        }
    }
    bool ok = bad.empty();
    for (const auto& [es, w] : want) ok = ok && have[es] == w.first;
    if (!ok) {
        std::string counts;
        for (const auto& [es, w] : want) counts += std::format(" {}-byte: {} IR accesses vs {} lea-scaled machine accesses;", es, w.first, have[es]);
        fail(R, "tier1.p23_stride", "machine code", std::format("struct stride binding failed:{}{}", counts, bad));
        return;
    }
    std::string s;
    for (const auto& [es, w] : want) s += std::format("{}{} computed-index accesses of {}-byte elements", s.empty() ? "" : ", ", w.first, es);
    R.proofs.push_back(std::format("Phase 2.3 stride binding: {} each addressed [base + lea(x + x*(m-1))*s + field offset] with m*s == sizeof(T) "
                                   "(no stride or displacement outside the verified @type layout)",
                                   s));
    ++R.obligations;
}

inline void tier1(const UnitModel& M, std::span<const XInst> X0, TierReport& R) {
    const std::vector<XInst>* all = M.xall;
    std::span<const XInst> A = all ? std::span<const XInst>(*all) : X0;
    std::vector<Access> acc;
    collect_accesses(M.params, M.wave->body, "@wave", acc);
    for (const UnitModel::Fn& f : M.fns) collect_accesses(f.params, f.dir->body, "@fn " + f.name, acc);
    tier1_contracts(M, R, acc);
    tier1_strides(M, A, R, acc);
    OracleStats S;
    differential(M, A, R, S);
    std::string why;
    const Kind k = recognize(M, why);
    if (k == Kind::None) {
        if (container_vocabulary(M)) {
            fail(R, "tier1.p23_contract", "@axiom ensures", why.empty() ? "container predicates outside the six canonical container contracts" : why);
        }
        return;
    }
    Oracle O(M, A, R, S);
    Rng g{0x5EED'0000'0000'2303ull ^ uint64_t(std::hash<std::string>{}(M.unit))};
    switch (k) {
        case Kind::Vec: O.vec(g); break;
        case Kind::Str: O.str(g); break;
        case Kind::HashMap: O.hashmap(g); break;
        case Kind::RingBuf: O.ringbuf(g); break;
        case Kind::Sort:
            sort_structure(M, R);
            O.sort(g);
            break;
        case Kind::RadixSort:
            radix_structure(M, R);
            O.radix_sort(g);
            break;
        default: break;
    }
    if (!O.failed) {
        static constexpr const char* kModel[] = {"", "std::vector<u64> filtered push_back with capacity saturation",
                                                 "strict UTF-8 (Unicode Table 3-7) + std::string_view::find",
                                                 "std::unordered_map<u64,u64> with full-table consistency after every batch",
                                                 "std::deque<u64> bounded by Cap (wrapping head / tail)", "std::sort + reference shift count",
                                                 "std::sort + the number of byte lanes in which the keys differ"};
        R.proofs.push_back(std::format("{} contract isomorphism: ensures == the canonical container contract; its executable oracle ({}) holds "
                                       "on {} IR + machine runs ({} batches, {} checks, {} IR steps, {} emulated instructions)",
                                       kind_name(k), kModel[size_t(k)], S.runs, S.batches, S.checks, S.ir_steps, S.emu_steps));
        ++R.obligations;
    }
}

// ---- Tier 2 ------------------------------------------------------------------------------------------------------
inline void tier2(const UnitModel& M, std::span<const XInst> X0, TierReport& R, const std::vector<p22::SymWalk::AccessLog>& log,
                  std::pair<size_t, size_t> witnesses) {
    auto c64 = [](uint64_t v) { return bv::BvSolver::constant(v, 64); };
    size_t unsat = 0;
    // (a) pow2(P) => (x & (P - 1)) < P for all x, P; non-vacuity: refuted without pow2, and for the masks P and P + 1
    for (const std::string& p : M.pow2) {
        bv::BvSolver S;
        const bv::BV x = S.var("x", 64), P = S.var(p, 64);
        const bv::ALit pow2 = S.g.and_(S.ne(P, c64(0)), S.eq(S.and_(P, S.sub(P, c64(1))), c64(0)));
        S.assume(pow2);
        const auto pr = S.prove(S.ult(S.and_(x, S.sub(P, c64(1))), P), "pow2 mask", 2'000'000);
        if (!pr.proven) {
            fail(R, "tier2.p23_pow2", p, "pow2(P) => (x & (P - 1)) < P is not proven");
            continue;
        }
        ++unsat;
        bool sensitive = true;
        for (int mut = 0; mut < 3; ++mut) {
            bv::BvSolver T;
            const bv::BV y = T.var("x", 64), Q = T.var(p, 64);
            if (mut > 0) T.assume(T.g.and_(T.ne(Q, c64(0)), T.eq(T.and_(Q, T.sub(Q, c64(1))), c64(0))));
            const bv::BV mask = mut == 0 ? T.sub(Q, c64(1)) : mut == 1 ? Q : T.add(Q, c64(1));
            const auto q = T.prove(T.ult(T.and_(y, mask), Q), "mutant", 2'000'000);
            sensitive = sensitive && q.refuted;
        }
        if (!sensitive) {
            fail(R, "tier2.p23_pow2", p, "the bitmask lemma is vacuous: a mutated mask / missing pow2 is not refuted");
            continue;
        }
        R.proofs.push_back(std::format("pow2({0}) => (x & ({0} - 1)) < {0} for all 64-bit x, {0}  [UNSAT]; non-vacuous: SAT without req proof.pow2({0}) "
                                       "({0} = 0) and for the mutated masks x & {0}, x & ({0} + 1)",
                                       p));
    }
    // (a') constant bitmask slots: (x & K) < E for all x; non-vacuity: refuted for the masks E and K + E
    std::set<std::pair<uint64_t, uint64_t>> const_masks;
    std::vector<Access> acc;
    collect_accesses(M.params, M.wave->body, "@wave", acc);
    for (const UnitModel::Fn& f : M.fns) collect_accesses(f.params, f.dir->body, "@fn " + f.name, acc);
    for (const Access& x : acc) {
        const auto E = p22::parse_lit(x.extent);
        if (x.masked && x.mask_param.empty() && x.mask_lit && E) const_masks.emplace(*x.mask_lit, *E);
    }
    for (const auto& [K, E] : const_masks) {
        auto below = [&](uint64_t mask) {
            bv::BvSolver S;
            return S.prove(S.ult(S.and_(S.var("x", 64), c64(mask)), c64(E)), "constant mask", 2'000'000);
        };
        if (!below(K).proven) {
            fail(R, "tier2.p23_const_mask", std::format("x & {}", K), std::format("(x & {}) < {} is not proven", K, E));
            continue;
        }
        ++unsat;
        if (!below(E).refuted || !below(K + E).refuted) {
            fail(R, "tier2.p23_const_mask", std::format("x & {}", K), "the constant bitmask lemma is vacuous: a mutated mask is not refuted");
            continue;
        }
        R.proofs.push_back(std::format("(x & {0}) < {1} for all 64-bit x  [UNSAT]; non-vacuous: SAT for the mutated masks x & {1}, x & {2}", K, E, K + E));
    }
    // (b) every access of the symbolic walk, classified
    std::map<std::string, Def, std::less<>> defs;
    auto add_defs = [&](const std::vector<Stmt>& b) {
        walk(b, [&](const Stmt& s, size_t) {
            if (auto d = parse_def(s.head)) defs[d->lhs] = *d;
        });
    };
    add_defs(M.wave->body);
    for (const UnitModel::Fn& f : M.fns) add_defs(f.dir->body);
    std::map<std::string, std::pair<size_t, std::set<std::string>>> cls;
    size_t total = 0, bad = 0;
    for (const auto& a : log) {
        ++total;
        if (!a.proven) {
            ++bad;
            continue;
        }
        std::string c = "induction / loop-carried";
        if (p22::parse_lit(a.index)) c = "constant header";
        else if (p22::arith_expr(a.index)) c = "byte offset (B + k)";
        else if (auto it = defs.find(a.index); it != defs.end()) {
            const std::string& op = it->second.op;
            const bool lit_mask = op == "bit.and" && std::ranges::any_of(it->second.args, [](const std::string& t) { return p22::parse_lit(t).has_value(); });
            c = op == "bit.and" ? (lit_mask ? "constant bitmask slot" : "pow2 bitmask slot") : op == "isub" ? "gapped / difference" : op == "iadd" ? "sum" : op == "select.scalar" ? "selected slot" : op;
        } else if (a.store) {
            c = "guarded cursor / loop-carried";
        }
        auto& e = cls[c];
        ++e.first;
        e.second.insert(a.region);
    }
    if (total == 0) fail(R, "tier2.p23_bounds", "@wave", "the Phase 2.2 symbolic walk recorded no memory access (no bounds evidence)");
    if (bad) fail(R, "tier2.p23_bounds", "@wave", std::format("{} of {} accesses are not proven in bounds", bad, total));
    std::string cs;
    for (const auto& [c, e] : cls) {
        std::string rs;
        for (const auto& r : e.second) rs += (rs.empty() ? "" : "/") + r;
        cs += std::format("{}{} {} ({})", cs.empty() ? "" : ", ", e.first, c, rs);
    }
    if (witnesses.first != witnesses.second) {
        fail(R, "tier2.p23_bounds_witness", "@wave", std::format("{} of {} proof.bounds witnesses proven", witnesses.second, witnesses.first));
    }
    // (c) arena capacity: len(R) * sizeof(T) <= max_bytes under req proof.size (no 64-bit wrap)
    std::string arenas;
    for (const UnitModel::ArenaDecl& a : M.arena) {
        const int pi = M.param_index(a.region);
        if (pi < 0) continue;
        const Param& p = M.params[size_t(pi)];
        bv::BvSolver S;
        bv::BV len;
        std::optional<uint64_t> lim;
        if (auto k = p22::parse_lit(p.size_expr)) {
            len = c64(*k);
            lim = *k;
        } else {
            len = S.var(p.size_expr, 64);
            lim = p22::size_bound_of(M, p.size_expr);
            if (lim) S.assume(S.ule(len, c64(*lim)));
        }
        if (!lim) {
            fail(R, "tier2.p23_arena", a.region, std::format("extent {} of {} is not bounded by req proof.size: arena.reserve_va(max_bytes = {}) is unproven",
                                                             p.size_expr, a.region, a.max_bytes));
            continue;
        }
        const bv::BV bytes = S.mul_const(len, p.elem_bytes);
        const auto pr = S.prove(S.g.and_(S.ule(bytes, c64(a.max_bytes)), S.ule(len, c64(~uint64_t(0) / p.elem_bytes))), "arena", 2'000'000);
        if (!pr.proven) {
            fail(R, "tier2.p23_arena", a.region, std::format("len({}) * {} <= {} fails for {} <= {}", a.region, p.elem_bytes, a.max_bytes, p.size_expr, *lim));
            continue;
        }
        ++unsat;
        arenas += std::format("{}len({}) * {} <= {} (len <= {})", arenas.empty() ? "" : ", ", a.region, p.elem_bytes, a.max_bytes, *lim);
    }
    // (d) helper call targets: every E8 lands exactly on a 64-byte-aligned @fn span entry
    size_t calls = 0;
    const std::vector<XInst>* all = M.xall;
    std::span<const XInst> A = all ? std::span<const XInst>(*all) : X0;
    for (const XInst& x : A) {
        if (!x.call || (M.cap_gate && x.target == int64_t(M.cap_gate_off))) continue;  // Phase 2.4 gate calls: hv::p24
        bool hit = false;
        for (size_t k = 1; k < M.spans.size(); ++k) hit = hit || (int64_t(M.spans[k].offset) == x.target && M.spans[k].offset % 64 == 0);
        bv::BvSolver S;
        const bv::BV t = c64(uint64_t(x.target));
        const auto pr = S.prove(S.eq(S.and_(t, c64(63)), c64(0)), "call target", 1000);
        if (!hit || !pr.proven) fail(R, "tier2.p23_call_target", at(x), "call target is not a 64-byte-aligned @fn entry");
        else ++calls, ++unsat;
    }
    if (R.diagnostics.empty()) {
        R.proofs.push_back(std::format("Phase 2.3 bounds: {} proof.bounds witnesses proven at their program points; {} accesses proven in bounds by "
                                       "class: {}",
                                       witnesses.first, total, cs));
        R.proofs.push_back(std::format("Phase 2.3 arena / call SAT: {}{}{} exact helper call target(s) on 64-byte-aligned @fn entries ({} UNSAT)",
                                       arenas.empty() ? "no arena reservation, " : arenas + "; ", "", calls, unsat));
        R.obligations += 2;
    }
}

// ---- Tier 3 ------------------------------------------------------------------------------------------------------
inline void tier3(const UnitModel& M, std::span<const XInst> X0, TierReport& R) {
    const std::vector<XInst>* all = M.xall;
    std::span<const XInst> A = all ? std::span<const XInst>(*all) : X0;
    // (a) concrete zero-trip enumeration. A unit over literal extents has no dimension that could be 0: its oracle states
    // the result of every run, and its regions are written (their bytes are compared with the IR instead). A void unit has
    // no result: its oracle names a region the base case leaves unchanged, or is omitted when there is no dimension.
    const bool no_dim = M.const_extents(), is_void = M.ret_type == "void";
    std::optional<uint64_t> oracle;
    int kept = -1;
    if (const size_t eq = M.oracle.rfind("=="); eq != std::string::npos) {
        const std::string_view want = trim(std::string_view(M.oracle).substr(eq + 2));
        if (!is_void) oracle = p22::parse_lit(want);
        else if (const int pi = M.param_index(want); pi >= 0 && M.params[size_t(pi)].region) kept = pi;
    }
    const bool stated = is_void ? kept >= 0 || (no_dim && M.oracle.empty()) : oracle.has_value();
    if (!stated || (M.oracle_zero.empty() && !no_dim)) {
        fail(R, "tier3.p23_zero_trip", "@axiom",
             std::format("oracle '{}' does not {}{}", M.oracle, no_dim ? "state " : "bind a dimension to 0 with ",
                         is_void ? "an unchanged region of a void unit" : "an integer value"));
        return;
    }
    const std::string claim = is_void ? (kept >= 0 ? std::format("{} unchanged", M.params[size_t(kept)].name) : std::string("(void: none stated)"))
                                      : std::to_string(*oracle);
    // "" when an IR run that `in` produced (the machine agrees with it) satisfies the oracle
    auto refuted = [&](const Inputs& in, const IRun& I) -> std::string {
        if (kept >= 0) {
            const size_t k = size_t(in.region_of[size_t(kept)]);
            return I.regs[k].bytes == in.regs[k].bytes ? std::string() : std::format("region {} modified", in.regs[k].name);
        }
        const int bits = int_bits(M.ret_type) ? int_bits(M.ret_type) : 64;
        return is_void || trunc_to(I.ret, bits) == trunc_to(*oracle, bits) ? std::string() : std::format("result {}", I.ret);
    };
    Rng g{0x0000'2303'7EB0'7EB0ull ^ uint64_t(std::hash<std::string>{}(M.unit))};
    static constexpr uint64_t kPow2[] = {1, 2, 4, 64, 1024};
    static constexpr uint64_t kExt[] = {0, 1, 5, 64};
    static constexpr uint64_t kScalar[] = {0, 1, 2, 3, 7, uint64_t(1) << 63, ~uint64_t(0)};
    static constexpr uint64_t kField[] = {0, 1, 5, uint64_t(1) << 63, ~uint64_t(0) - 1, ~uint64_t(0)};
    size_t zt_runs = 0, zt_oracle = 0;
    std::string zt_fail;
    const int zt_reps = p22::corpus_reps(M, 256, 16);
    for (int rep = 0; rep < zt_reps && zt_fail.empty(); ++rep) {
        Inputs in;
        in.argv.assign(M.params.size(), 0);
        std::string dims;
        for (size_t pi = 0; pi < M.params.size(); ++pi) {
            const Param& p = M.params[pi];
            if (p.region) continue;
            const auto bound = p22::size_bound_of(M, p.name);
            uint64_t v = 0;
            if (std::ranges::find(M.oracle_zero, p.name) != M.oracle_zero.end()) v = 0;
            else if (M.is_pow2_param(p.name)) v = kPow2[size_t(rep + int(pi)) % std::size(kPow2)];
            else if (bound && *bound <= 65536) v = kExt[size_t(rep / 3 + int(pi)) % std::size(kExt)];
            else v = kScalar[size_t(rep / 2 + int(pi) * 3) % std::size(kScalar)];
            if (bound && v > *bound) v = *bound;
            in.argv[pi] = v;
            dims += std::format(" {}={}", p.name, v);
        }
        std::string why;
        if (!shape_regions(M, in, why)) {
            zt_fail = why;
            break;
        }
        for (size_t pi = 0; pi < M.params.size(); ++pi) {
            if (in.region_of[pi] < 0) continue;
            RegionBuf& rb = in.regs[size_t(in.region_of[pi])];
            if (rb.bytes.size() <= 64 && M.types.find_struct(rb.elem)) {
                for (size_t o = 0; o + 8 <= rb.bytes.size(); o += 8) wr64(rb, o, kField[size_t(g.below(std::size(kField)))]);
            } else {
                for (auto& b : rb.bytes) b = uint8_t(g.next());
            }
        }
        if (M.phase24()) {
            // A capability unit runs against the reference host: both sides agree on every outcome (host operations may
            // write region_mut buffers), and the oracle is the success oracle -- it is owed whenever no operation failed
            // on a host with nonempty arguments.
            std::optional<CapHost> h = corpus_host(M, g, rep % 4 == 3 ? rep : 0);
            if (rep % 4 != 3) h->nonempty_args(4);
            const HostedRun H = run_both(M, A, in, g, std::move(h));
            if (!H.diff.empty()) {
                zt_fail = std::format("({} ): {}", dims, H.diff);
                break;
            }
            ++zt_runs;
            if (rep % 4 == 3 || H.host->fails != 0 || H.host->tripped()) continue;
            if (const std::string d = refuted(in, H.I); !d.empty()) {
                zt_fail = std::format("({} ): {} != success oracle {} although every capability operation succeeded", dims, d, claim);
                break;
            }
            ++zt_oracle;
            continue;
        }
        IRun I = run_ir(M, in);
        MRun Mr = run_machine(M, A, in, g);
        if (!I.ok || !Mr.ok) {
            zt_fail = std::format("({} ): {}", dims, !Mr.ok ? "machine: " + Mr.err : "IR: " + I.err);
            break;
        }
        std::string d = agree(M, I, Mr);
        if (d.empty()) {
            if (d = refuted(in, I); !d.empty()) d += std::format(" != oracle {}", claim);
        }
        if (!d.empty()) {
            zt_fail = std::format("({} ): {}", dims, d);
            break;
        }
        for (size_t k = 0; !no_dim && k < in.regs.size() && zt_fail.empty(); ++k) {
            if (I.regs[k].bytes != in.regs[k].bytes) {
                zt_fail = std::format("({} ): region {} modified at zero trip", dims, in.regs[k].name);
            }
        }
        ++zt_runs;
    }
    if (zt_fail.empty() && M.phase24() && zt_oracle == 0) zt_fail = "no run completed every capability operation: the success oracle is vacuous";
    std::string zs;
    for (const auto& z : M.oracle_zero) zs += (zs.empty() ? "" : ", ") + z + " = 0";
    const std::string base = no_dim ? std::format("constant-extent base case ({}no trip dimension)", zs.empty() ? "" : zs + ", ") : "zero-trip base case " + zs;
    if (!zt_fail.empty()) {
        fail(R, "tier3.p23_zero_trip", zs.empty() ? std::string("@axiom") : zs, zt_fail);
    } else {
        if (M.phase24()) {
            R.proofs.push_back(std::format("Phase 2.3 {} of a capability unit: {} concrete runs on the reference host: no fault, "
                                           "machine == IR (result, region bytes, operation trace, stdout), Win64 state restored; result == success "
                                           "oracle {} on all {} runs in which every operation succeeded",
                                           base, zt_runs, claim, zt_oracle));
        } else {
            R.proofs.push_back(std::format("Phase 2.3 {}: {} concrete runs over every capacity / extent / mode / header class on the "
                                           "emulator and the IR: no fault, result == oracle {}, every region byte {}, Win64 state restored",
                                           base, zt_runs, claim, no_dim ? "== IR" : "unchanged"));
        }
        ++R.obligations;
    }
    // (b) bounded translation validation at small dimensions x capacity classes
    static constexpr uint64_t kNs[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33};
    size_t bt = 0;
    std::string bt_fail;
    for (uint64_t n : kNs) {
        for (int rep = 0; rep < p22::corpus_reps(M, 6, 2) && bt_fail.empty(); ++rep) {
            Inputs in;
            fill_inputs(M, in, n, rep, g);
            const HostedRun H = run_both(M, A, in, g, corpus_host(M, g, rep));
            if (!H.diff.empty()) bt_fail = std::format("{} = {} run {}: {}", M.trip_name(), n, rep, H.diff);
            ++bt;
        }
    }
    if (!bt_fail.empty()) fail(R, "tier3.p23_bounded", "machine code", bt_fail);
    // (c) nested hardware step-budget counters: per span, every pair of nested dec ; jnz loops uses distinct counters, the
    // inner budget is re-armed inside the outer loop body, and the outer counter is never written by the inner loop
    size_t pairs = 0, counters = 0;
    for (const p22::SpanView& sv : p22::span_views(M, X0)) {
        const auto cl = p22::counter_loops(M, sv.X, sv.offset == 0, sv.offset == 0 ? nullptr : M.find_fn(sv.name));
        struct L {
            size_t head, jnz;
            int reg;
        };
        std::vector<L> ls;
        for (const auto& c : cl) {
            if (!c.sole) continue;
            size_t h = 0;
            while (h < sv.X.size() && int64_t(sv.X[h].offset) != sv.X[c.jnz].target) ++h;
            ls.push_back(L{h, c.jnz, sv.X[c.jnz - 1].rm});
        }
        counters += ls.size();
        for (const L& o : ls) {
            for (const L& i : ls) {
                if (&o == &i || !(o.head <= i.head && i.jnz < o.jnz)) continue;
                ++pairs;
                if (i.reg == o.reg) {
                    fail(R, "tier3.p23_budget", at(sv.X[i.jnz]), std::format("{}: nested budget loops share the counter {}", sv.name, reg_name(i.reg)));
                    continue;
                }
                std::optional<size_t> init;
                for (size_t q = i.head; q-- > 0;) {
                    if ((gpr_defs(sv.X[q]) >> i.reg) & 1u) {
                        init = q;
                        break;
                    }
                }
                if (!init || *init < o.head) {
                    fail(R, "tier3.p23_budget", at(sv.X[i.jnz]),
                         std::format("{}: the inner budget {} is not re-armed inside the outer loop body", sv.name, reg_name(i.reg)));
                }
                for (size_t q = i.head; q <= i.jnz; ++q) {
                    if ((gpr_defs(sv.X[q]) >> o.reg) & 1u) {
                        fail(R, "tier3.p23_budget", at(sv.X[q]), std::format("{}: the inner loop writes the outer counter {}", sv.name, reg_name(o.reg)));
                        break;
                    }
                }
            }
        }
    }
    // IR wave.while nesting (depth in wave.while) for the report
    size_t whiles = 0, nested = 0;
    std::function<void(const std::vector<Stmt>&, int)> depth = [&](const std::vector<Stmt>& b, int d) {
        for (const Stmt& s : b) {
            const bool w = s.head.starts_with("wave.while ");
            whiles += w;
            nested += w && d > 0;
            depth(s.body, d + (w ? 1 : 0));
        }
    };
    depth(M.wave->body, 0);
    for (const UnitModel::Fn& f : M.fns) depth(f.dir->body, 0);
    if (R.diagnostics.empty()) {
        std::string fns;
        for (const UnitModel::Fn& f : M.fns) fns += std::format("{}{} (stack_bound {})", fns.empty() ? "" : ", ", f.name, f.stack_bound);
        R.proofs.push_back(std::format("Phase 2.3 bounded translation validation: {} runs at {} in [1, 33] x capacity / extent classes, machine == IR "
                                       "bit-exactly; nested step budgets: {} wave.while ({} nested in a wave.while), {} hardware counter loops, {} nested "
                                       "pairs with distinct counters re-armed inside the outer body and untouched by the inner loop; call graph: {} "
                                       "(certificate depth {}, worst-case stack {} B)",
                                       bt, M.trip_name(), whiles, nested, counters, pairs, fns.empty() ? "no @fn helpers" : "@module helpers " + fns,
                                       M.cert_cg_depth, M.cert_cg_stack));
        ++R.obligations;
    }
}

}  // namespace p23
}  // namespace hv

// =====================================================================================
// Phase 2.4 (schema JOT-HYBRID/8): capability-gated I/O (@cap.grant, the sealed __jot_cap_gate) and cooperative
// watchdog polling (cap.watchdog_poll()). preconditions() splits the gate span (5 instructions + the 8-byte read-only
// pointer slot, never decoded as code) off the listing; the generic tiers reason about the unit's own code, with every
// `call __jot_cap_gate` executed on the reference host (p22 differential, Tier 1) or the abstract host (TripRun,
// Tier 3) and every cap.<op> walked symbolically (SymWalk, Tier 2). Dedicated obligations (namespace hv::p24):
//   * Tier 1: grant binding (IR == certificate), capability subsets (IR used <= granted, machine used == IR used I/O),
//     pure-unit isolation (@cap.grant(none): no gate, no polls, no watchdog, no capability-block access), cap.<op>
//     argument types / region mutability / result types, watchdog exit semantics (every poll flows into the wave.cond
//     of its wave.while), and the machine binding of every gate call site (exactly `mov ecx, <CapOpId>` before the E8,
//     its cap_args stores and rdx = &KernelCtx in the same straight-line block, machine op ids == IR op ids) and of
//     every poll (canonical `mov r, [ctx + 64] ; mov r, [r] ; test r, r ; setnz ; movzx`).
//   * Tier 2: per gate call site, (required_cap_bit(op) & ~granted) != 0 is UNSAT for the symbolic op id bound to the
//     decoded `mov ecx` immediate (with 1 <= op <= 6); every KernelCtx store lies inside cap_args [ctx + 80, ctx + 112)
//     and never overlaps the watchdog flag pointer [ctx + 64, ctx + 72) (UNSAT for a symbolic ctx); no store is based
//     on a register holding the flag pointer (the flag word is only ever read).
//   * Tier 3: the canonical 24-byte gate (the hybrid verifier's own byte copy, 64-byte aligned, ending the buffer, its
//     `call [rip + 6]` landing exactly on the zero slot, the slot outside every decoded instruction), call-graph
//     accounting (+48 B per gate call: return address + 40 B home space == the certificate's depth / worst-case stack),
//     every poll inside a ranked hardware step-budget loop, and a measured cancellation latency: emulator runs with a
//     never-ending workload (u64_max step budgets) and the watchdog tripped at several poll indices must reach the
//     canonical epilogue (rsp and Win64 non-volatiles restored) within kMaxTripLatency instructions.
namespace hv {
namespace p24 {

using p22::CapHost;
using p22::Rng;

inline std::string at(const XInst& x) { return std::format("pc=0x{:04x}", x.offset); }
inline bool legacy(const XInst& x) { return !x.vex && !x.two_byte; }
inline bool is_gate_call(const UnitModel& M, const XInst& x) { return x.call && M.cap_gate && x.target == int64_t(M.cap_gate_off); }
inline std::optional<uint32_t> mov_ecx_imm(const XInst& x) {  // B9 id (no prefix): mov ecx, imm32
    if (legacy(x) && x.op == 0xB9 && !x.rex && x.has_imm && x.length == 5) return uint32_t(x.imm);
    return std::nullopt;
}
inline constexpr uint64_t kMaxTripLatency = 256;  // instructions from the first tripped poll to the unit's ret

// GPRs holding &KernelCtx: the abi.reg_graph ctx register and its callee-saved prologue copies.
inline uint16_t ctx_regs(const UnitModel& M, std::span<const XInst> X) {
    uint16_t m = ctx_alias_regs(M, X);
    for (const auto& [name, reg] : M.reg_in) {
        if (name == "ctx") m = uint16_t(m | (1u << reg));
    }
    return m;
}
inline bool ctx_based(const XInst& x, uint16_t ctx) { return x.mem && x.m.base >= 0 && x.m.index < 0 && !x.m.vsib && ((ctx >> x.m.base) & 1u); }
// Per instruction of one function: which GPRs may hold &KernelCtx there (forward may-analysis over its CFG), given the
// registers that may hold it on entry. A register leaves the set only where an instruction overwrites all of it with a value
// that is not the context: an immediate, a zero idiom, a load, a copy of / an address off a register outside the set, a pop
// (only the canonical epilogue pops: the caller's values). Once the context itself was written to memory or to a vector
// register, a load or a vector move may bring it back and removes nothing. A call, an in-place ALU operation or an
// unrecognised writer never removes a register either. No CFG: every register may hold it everywhere.
inline std::vector<uint16_t> ctx_holders(std::span<const XInst> X, uint16_t entry) {
    std::vector<uint16_t> out(X.size(), uint16_t(0xFFFF));
    Cfg G;
    std::string err;
    if (X.empty() || !G.build(X, err)) return out;
    bool escaped = false;
    auto flow = [&](const XInst& x, uint16_t in) -> uint16_t {
        const uint16_t d = gpr_defs(x);
        if (!d || x.call) return in;
        auto held = [&](int r) { return r >= 0 && r < 16 && ((in >> r) & 1u); };
        if (x.vex) return escaped ? uint16_t(in | d) : in;
        bool fresh = false, load = false;
        // in the group opcodes ModRM.reg selects the operation and names no register
        const bool group = !x.two_byte && ((x.op >= 0x80 && x.op <= 0x83) || (x.op >= 0xC0 && x.op <= 0xC7) || (x.op >= 0xD0 && x.op <= 0xD3) || x.op >= 0xF6);
        bool from = (!group && held(x.reg)) || (!x.mem && held(x.rm));
        if (x.two_byte) {
            fresh = x.op2 == 0xB6 || x.op2 == 0xB7 || x.op2 == 0xBE || x.op2 == 0xBF;  // movzx / movsx
        } else if ((x.op >= 0xB8 && x.op <= 0xBF) || (x.op == 0xC7 && !x.mem) || (x.op >= 0x58 && x.op <= 0x5F) || x.op == 0x63) {
            fresh = x.opsize >= 32;
        } else if (x.op == 0x8B) {
            from = !x.mem && held(x.rm);
            load = x.mem;
            fresh = x.opsize >= 32 && !from;
        } else if (x.op == 0x89 && !x.mem) {
            from = held(x.reg);
            fresh = x.opsize >= 32 && !from;
        } else if (x.op == 0x8D) {
            from = held(x.m.base) || held(x.m.index);
            fresh = x.opsize >= 32 && !from;
        } else if ((x.op == 0x31 || x.op == 0x33) && !x.mem && x.reg == x.rm) {
            fresh = x.opsize >= 32;
        }
        if (load && escaped) return uint16_t(in | d);
        if (fresh) return uint16_t(in & ~d);
        return from ? uint16_t(in | d) : in;
    };
    auto solve = [&] {
        std::vector<uint16_t> bin(G.blocks.size(), 0);
        bin[0] = entry;
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t b = 0; b < G.blocks.size(); ++b) {
                if (!G.blocks[b].reachable) continue;
                uint16_t s = bin[b];
                for (size_t i = G.blocks[b].first; i <= G.blocks[b].last; ++i) {
                    out[i] = s;
                    s = flow(X[i], s);
                }
                for (size_t to : G.blocks[b].succ) {
                    if ((bin[to] | s) != bin[to]) {
                        bin[to] = uint16_t(bin[to] | s);
                        changed = true;
                    }
                }
            }
        }
    };
    solve();
    // the first escape on any path precedes every reload of it, so the escape-free solution finds it
    for (size_t i = 0; i < X.size() && !escaped; ++i) {
        const XInst& x = X[i];
        if (!G.blocks[G.block_of[i]].reachable) continue;
        const int src = !x.vex && !x.two_byte && x.op == 0x89 && x.mem ? x.reg : x.vex && x.map == 1 && x.opc == 0x6E && !x.mem ? x.rm : -1;
        escaped = src >= 0 && src < 16 && ((out[i] >> src) & 1u);
    }
    if (escaped) solve();
    return out;
}
// Per instruction of the whole buffer A: which of ctx_regs() may hold &KernelCtx there. r9 is an ordinary register once the
// entry has copied it or read its arguments (it may then address a region), and the fourth integer argument of a helper.
inline std::vector<uint16_t> ctx_map(const UnitModel& M, std::span<const XInst> X0, std::span<const XInst> A) {
    const uint16_t ctx = M.kernel_ctx ? ctx_regs(M, X0) : uint16_t(0);
    std::vector<uint16_t> out(A.size(), ctx);
    if (!ctx) return out;
    auto trace = [&](size_t first, size_t n, uint16_t entry) {
        const std::vector<uint16_t> h = ctx_holders(A.subspan(first, n), entry);
        for (size_t i = 0; i < n; ++i) out[first + i] = uint16_t(h[i] & ctx);
    };
    const uint16_t alias = ctx_alias_regs(M, X0);
    uint16_t entry = 0;
    for (const auto& [name, reg] : M.reg_in) {
        if (name == "ctx") entry = uint16_t(entry | (1u << reg));
    }
    trace(0, X0.size(), entry);  // X0 is the prefix of A
    for (const FunctionSpan& sp : M.spans) {
        const UnitModel::Fn* f = sp.offset ? M.find_fn(sp.name) : nullptr;
        if (!f) continue;
        const auto lo = std::ranges::find_if(A, [&](const XInst& x) { return x.offset >= sp.offset; });
        const auto hi = std::find_if(lo, A.end(), [&](const XInst& x) { return x.offset >= size_t(sp.offset) + sp.size; });
        const bool r9_arg = std::ranges::count_if(f->params, [](const Param& p) { return p.type != "f32" && p.type != "f64"; }) >= 4;
        if (lo != hi) trace(size_t(lo - A.begin()), size_t(hi - lo), r9_arg ? alias : ctx);  // the entry's callee-saved copies still count
    }
    return out;
}
inline bool is_store(const XInst& x) {
    if (!x.mem) return false;
    if (x.vex) return x.map == 1 && (x.opc == 0x11 || x.opc == 0x29 || x.opc == 0x2B || x.opc == 0x7E || x.opc == 0x7F || x.opc == 0xD6 || x.opc == 0xE7);
    if (x.two_byte) return false;
    return x.op == 0x88 || x.op == 0x89 || x.op == 0xC6 || x.op == 0xC7;
}

struct PollSite {
    size_t load = 0, deref = 0;  // instruction indices: mov p, [ctx + 64] ; mov v, [p]
};
// Canonical polls: mov p, [ctx + 64] ; mov v, [p] ; test v, v ; setnz v8 ; movzx v, v8 (straight line).
// `ctx`: the ctx_map() of X (or of a buffer X is the prefix of).
inline std::vector<PollSite> poll_sites(std::span<const XInst> X, const std::vector<uint16_t>& ctx, std::vector<std::string>& bad) {
    std::vector<PollSite> out;
    for (size_t i = 0; i < X.size(); ++i) {
        const XInst& x = X[i];
        if (!ctx_based(x, ctx[i]) || x.m.disp + int64_t(p22::access_width(x)) <= abi::kCtxWatchdogFlagOffset ||
            x.m.disp >= abi::kCtxWatchdogFlagOffset + 8) {
            continue;
        }
        const bool load = legacy(x) && x.op == 0x8B && x.W && x.m.disp == abi::kCtxWatchdogFlagOffset;
        if (!load) {
            bad.push_back(std::format("{}: access to KernelCtx::watchdog_flag other than an 8-byte `mov r64, [ctx + 64]`", at(x)));
            continue;
        }
        const int p = x.reg;
        const bool ok = i + 4 < X.size() && legacy(X[i + 1]) && X[i + 1].op == 0x8B && X[i + 1].W && X[i + 1].mem && X[i + 1].m.base == p &&
                        X[i + 1].m.index < 0 && X[i + 1].m.disp == 0 && legacy(X[i + 2]) && X[i + 2].op == 0x85 && !X[i + 2].mem &&
                        X[i + 2].reg == X[i + 1].reg && X[i + 2].rm == X[i + 1].reg && !X[i + 3].vex && X[i + 3].two_byte &&
                        X[i + 3].op2 == 0x95 && !X[i + 4].vex && X[i + 4].two_byte && X[i + 4].op2 == 0xB6;
        if (!ok) {
            bad.push_back(std::format("{}: the watchdog flag pointer is not consumed by the canonical poll `mov v, [p] ; test v, v ; setnz ; movzx`",
                                      at(x)));
            continue;
        }
        out.push_back(PollSite{i, i + 1});
    }
    return out;
}

struct GateSite {
    size_t call = 0;
    uint32_t op = 0;
    std::set<int64_t> stores;  // cap_args displacements stored in the call's straight-line block
    bool rdx_ctx = false;
};
inline std::vector<GateSite> gate_sites(const UnitModel& M, std::span<const XInst> X, const std::vector<uint16_t>& ctx,
                                        std::vector<std::string>& bad) {
    std::set<int64_t> targets;
    for (const XInst& x : X) {
        if (x.flow == Flow::Jcc || x.flow == Flow::Jmp) targets.insert(x.target);
    }
    std::vector<GateSite> out;
    for (size_t i = 0; i < X.size(); ++i) {
        if (!is_gate_call(M, X[i])) continue;
        GateSite g;
        g.call = i;
        const auto op = i > 0 ? mov_ecx_imm(X[i - 1]) : std::nullopt;
        if (!op || X[i - 1].offset + X[i - 1].length != X[i].offset || targets.count(int64_t(X[i].offset))) {
            bad.push_back(std::format("{}: call __jot_cap_gate is not immediately preceded by `mov ecx, <CapOpId>` (or a branch lands on the call)",
                                      at(X[i])));
            continue;
        }
        g.op = *op;
        // walk back through the straight-line block: cap_args stores and rdx = &KernelCtx
        for (size_t j = i - 1; j-- > 0;) {
            const XInst& y = X[j];
            if (y.flow != Flow::Seq || y.call || targets.count(int64_t(X[j + 1].offset))) break;
            if (is_store(y) && ctx_based(y, ctx[j]) && legacy(y) && y.op == 0x89 && y.W) g.stores.insert(y.m.disp);
            const bool mov_rdx = legacy(y) && !y.mem && y.W &&
                                 ((y.op == 0x89 && y.rm == 2 && y.reg >= 0 && ((ctx[j] >> y.reg) & 1u)) ||
                                  (y.op == 0x8B && y.reg == 2 && y.rm >= 0 && ((ctx[j] >> y.rm) & 1u)));
            if (mov_rdx && !g.rdx_ctx) g.rdx_ctx = true;
            else if (!g.rdx_ctx && ((gpr_defs(y) >> 2) & 1u)) break;  // rdx redefined after its last ctx copy
        }
        out.push_back(std::move(g));
    }
    return out;
}

// ---- IR-side checks ---------------------------------------------------------------------------------------------
struct IrCapStats {
    size_t io = 0, polls = 0, polls_exit = 0;
};
inline void ir_cap_ops(const std::vector<Param>& params, const std::vector<Stmt>& body, const std::string& where, TierReport& R, IrCapStats& S) {
    const auto types = value_types(params, body);
    auto region_param = [&](std::string_view n) -> const Param* {
        for (const Param& p : params) {
            if (p.region && p.name == trim(n)) return &p;
        }
        return nullptr;
    };
    auto u64_operand = [&](std::string_view n) {
        n = trim(n);
        if (p22::parse_lit(n)) return true;
        if (auto it = types.find(n); it != types.end()) return it->second == "u64";
        for (const Param& p : params) {
            if (p.name == n) return p.u64;
        }
        return p22::arith_expr(n).has_value();
    };
    std::function<void(const std::vector<Stmt>&, const Stmt*)> go = [&](const std::vector<Stmt>& b, const Stmt* loop) {
        for (const Stmt& s : b) {
            const auto uses = tcb_detail::find_cap_ops(s.head);
            for (const tcb_detail::CapOpUse& u : uses) {
                const auto sig = tcb_detail::cap_op_signature(u.name);
                if (!sig) {
                    fail(R, "tier1.p24_cap_args", where, std::format("'{}': unknown capability operation cap.{}", s.head, u.name));
                    continue;
                }
                const auto d = parse_def(s.head);
                const auto c = parse_call(d ? std::string_view(d->rhs) : std::string_view(s.head));
                std::vector<std::string> a;
                if (c) {
                    for (const std::string& x : c->args) {
                        if (!trim(x).empty()) a.push_back(x);
                    }
                }
                if (!c || !std::string_view(c->name).starts_with("cap.") || uses.size() != 1) {
                    fail(R, "tier1.p24_cap_args", where, std::format("'{}': a capability operation must be the whole statement", s.head));
                    continue;
                }
                if (u.name == "watchdog_poll") {
                    ++S.polls;
                    if (!d || d->type != "bool" || !a.empty()) {
                        fail(R, "tier1.p24_watchdog", where, std::format("'{}': cap.watchdog_poll() takes no argument and defines a bool", s.head));
                        continue;
                    }
                    // exit semantics: the poll flows (through bool ops) into the wave.cond of its enclosing wave.while
                    bool exits = false;
                    if (loop) {
                        std::set<std::string, std::less<>> taint{d->lhs};
                        for (const Stmt& t : loop->body) {
                            if (auto e = parse_def(t.head)) {
                                for (const std::string& x : e->args) {
                                    if (taint.count(trim(x))) taint.insert(e->lhs);
                                }
                            }
                            if (auto w = parse_call(t.head); w && w->name == "wave.cond" && w->args.size() == 1 && taint.count(trim(w->args[0]))) {
                                exits = true;
                            }
                        }
                    }
                    if (!exits) {
                        fail(R, "tier1.p24_watchdog", where,
                             std::format("'{}': the poll result never reaches the wave.cond of its enclosing wave.while (a tripped watchdog must "
                                         "exit the loop)",
                                         s.head));
                    } else {
                        ++S.polls_exit;
                    }
                    continue;
                }
                ++S.io;
                const uint32_t op = cap_op_id(u.name);
                const std::string_view k = cap_op_sig(op);
                if (k.size() != a.size()) {
                    fail(R, "tier1.p24_cap_args", where, std::format("'{}': cap.{} takes {} argument(s)", s.head, u.name, k.size()));
                    continue;
                }
                if (d && d->type != "u64") fail(R, "tier1.p24_cap_args", where, std::format("'{}': cap.{} returns u64", s.head, u.name));
                for (size_t q = 0; q < k.size(); ++q) {
                    if (k[q] == 'u') {
                        if (!u64_operand(a[q])) {
                            fail(R, "tier1.p24_cap_args", where, std::format("'{}': argument {} ('{}') is not a u64 operand", s.head, q, trim(a[q])));
                        }
                        continue;
                    }
                    const Param* rp = region_param(a[q]);
                    if (!rp) {
                        fail(R, "tier1.p24_cap_args", where, std::format("'{}': argument {} ('{}') is not a region parameter", s.head, q, trim(a[q])));
                    } else if (k[q] == 'W' && !rp->mut) {
                        fail(R, "tier1.p24_cap_mut", where,
                             std::format("'{}': cap.{} writes argument {} ('{}'), which must be a region_mut", s.head, u.name, q, rp->name));
                    }
                }
            }
            go(s.body, s.head.starts_with("wave.while ") ? &s : loop);
        }
    };
    go(body, nullptr);
}

// ---- Tier 1: contract binding of the capability-specific postconditions --------------------------------------------
// The generic tiers prove the machine code equal to the @wave SSA (differential runs on identical reference hosts),
// so a @wave that is self-consistently WRONG against its @axiom would verify unless the capability clauses are bound
// to the SSA themselves. Every clause shape below is checked structurally / by tree isomorphism (a clause naming one
// of these shapes that the @wave does not realise is a tier1.p24_contract failure):
//   * `with t0 == cap.clock_ns() before .., t1 == cap.clock_ns() after ..`: the k-th named reading is the k-th
//     top-level cap.clock_ns() of @wave ('before' / 'after' its first top-level loop), and no other clock reading exists
//   * `result == EXPR` where EXPR names a cap.<op>(..) call or a `with` reading: wave.return's value is tree-isomorphic
//     to EXPR, each cap.<op>(args) bound to the unique @wave call with exactly those arguments (u64_max == 2^64 - 1)
//   * `stdout == R[a..b]`: every cap.stdio_write(..) of @wave writes exactly R[a..b] (base R, a == 0, length b - a)
//   * `R[a..a+8] == le64(K)` (K a u64 literal): one wave.for k in 0..8 stores R[a + k] = trunc<u8>(K >> (k << 3))
//   * grounding `x(k+1) == STEP with x(0) == INIT`: the unique wave.while nested in a loop carries the iterate from INIT
//     (the enclosing loop's index as i) and yields STEP (x(k) as the carried iterate) plus a counter incremented by
//     exactly 1; `result == sum(k_i ..)` binds that counter to a zero-initialised outer accumulator returned by @wave,
//     and `Out[i] == x_i(k_i)` to a store of the final iterate at the outer index.
inline void contract_bind(const UnitModel& M, TierReport& R) {
    if (!M.wave) return;
    const size_t d0 = R.diagnostics.size();
    size_t bound = 0;
    auto mismatch = [&](std::string where, std::string msg) { fail(R, "tier1.p24_contract", std::move(where), std::move(msg)); };
    std::map<std::string, Def, std::less<>> defs;
    walk(M.wave->body, [&](const Stmt& s, size_t) {
        if (auto d = parse_def(s.head); d && !d->op.empty()) defs[d->lhs] = *d;
    });
    const CfMap cfm = cf_results(M.wave->body);
    auto def_of = [&](std::string_view v) -> const Def* {
        auto it = defs.find(trim(v));
        return it == defs.end() ? nullptr : &it->second;
    };
    auto lit = [](std::string_view s) -> std::optional<uint64_t> {  // decimal u64 literal (all 20 digits)
        s = trim(s);
        if (s.empty() || s.size() > 20) return std::nullopt;
        uint64_t v = 0;
        for (const char c : s) {
            if (c < '0' || c > '9' || v > (UINT64_MAX - uint64_t(c - '0')) / 10) return std::nullopt;
            v = v * 10 + uint64_t(c - '0');
        }
        return v;
    };
    auto value = [&](std::string_view v) -> std::optional<uint64_t> {  // a literal or a const.u64 SSA value
        if (auto k = lit(v)) return k;
        const Def* d = def_of(v);
        if (d && d->op == "const.u64" && d->args.size() == 1) return lit(d->args[0]);
        return std::nullopt;
    };
    // depth-0 split of `text` at `sep` (parentheses / brackets balanced)
    auto split_top = [](std::string_view text, std::string_view sep) {
        std::vector<std::string> out;
        int depth = 0;
        size_t from = 0;
        for (size_t i = 0; i < text.size(); ++i) {
            const char c = text[i];
            if (c == '(' || c == '[') ++depth;
            if (c == ')' || c == ']') --depth;
            if (depth == 0 && text.substr(i, sep.size()) == sep) {
                out.emplace_back(trim(text.substr(from, i - from)));
                from = i + sep.size();
                i = from - 1;
            }
        }
        out.emplace_back(trim(text.substr(from)));
        return out;
    };
    // every capability call of @wave: (SSA result or "" for the statement form, call)
    std::vector<std::pair<std::string, tcb_detail::Call>> calls;
    walk(M.wave->body, [&](const Stmt& s, size_t) {
        if (auto d = parse_def(s.head); d && d->op.starts_with("cap.")) {
            calls.emplace_back(d->lhs, tcb_detail::Call{d->op, d->args});
        } else if (s.head.starts_with("cap.")) {
            if (auto c = parse_call(s.head)) calls.emplace_back(std::string{}, *c);
        }
    });
    std::string ret;
    for (const Stmt& s : M.wave->body) {
        if (auto c = parse_call(s.head); c && c->name == "wave.return" && c->args.size() == 1) ret = std::string(trim(c->args[0]));
    }
    const auto atoms = iso_atoms(M, "i");

    // ---- `with NAME == cap.<op>() before|after ..` readings ----
    std::map<std::string, iso::Term, std::less<>> reading;  // SSA value -> its contract name
    std::set<std::string, std::less<>> reading_names;
    for (const std::string& e : M.ensures) {
        const size_t w = e.find(" with ");
        if (w == std::string::npos) continue;
        struct Item {
            std::string name, op;
            bool before = false;
        };
        std::vector<Item> items;
        for (const std::string& it : split_top(std::string_view(e).substr(w + 6), ", ")) {
            const size_t eq = it.find(" == cap.");
            if (eq == std::string::npos) continue;
            const size_t open = it.find('(', eq), close = it.find(')', eq);
            if (open == std::string::npos || close == std::string::npos || close != open + 1) continue;  // argument-free readings
            const std::string_view tail = trim(std::string_view(it).substr(close + 1));
            if (!tail.starts_with("before") && !tail.starts_with("after")) continue;
            items.push_back({it.substr(0, eq), it.substr(eq + 4, open - eq - 4), tail.starts_with("before")});
        }
        if (items.empty()) continue;
        const auto& body = M.wave->body;
        size_t first_loop = body.size();
        for (size_t j = 0; j < body.size() && first_loop == body.size(); ++j) {
            if (body[j].head.starts_with("wave.for ") || body[j].head.starts_with("wave.while ")) first_loop = j;
        }
        std::map<std::string, size_t, std::less<>> used;  // op -> readings consumed
        for (const Item& item : items) {
            std::vector<std::pair<size_t, std::string>> top;  // (statement index, SSA value) of this op at the top level
            for (size_t j = 0; j < body.size(); ++j) {
                if (auto d = parse_def(body[j].head); d && d->op == item.op) top.emplace_back(j, d->lhs);
            }
            const size_t all = size_t(std::ranges::count_if(calls, [&](const auto& c) { return c.second.name == item.op; }));
            size_t want = 0;
            for (const Item& o : items) want += o.op == item.op;
            const size_t k = used[item.op]++;
            if (top.size() != want || all != want || k >= top.size() ||
                (item.before ? top[k].first >= first_loop : (top[k].first <= first_loop || first_loop == body.size()))) {
                mismatch("@axiom ensures", std::format("'{} == {}() {}': {} top-level / {} total {}() reading(s) in @wave for {} named one(s), or the "
                                                       "reading is not {} the first top-level loop",
                                                       item.name, item.op, item.before ? "before" : "after", top.size(), all, item.op, want,
                                                       item.before ? "before" : "after"));
                continue;
            }
            reading[top[k].second] = iso::leaf(item.name);
            reading_names.insert(item.name);
        }
    }
    if (!reading.empty() && R.diagnostics.size() == d0) ++bound;

    for (const std::string& e : M.ensures) {
        std::string_view clause = e;
        if (const size_t w = clause.find(" with "); w != std::string_view::npos) clause = clause.substr(0, w);
        if (split_top(clause, " => ").size() == 2) clause = clause.substr(clause.find(" => ") + 4);
        for (const std::string& c : split_top(clause, " and ")) {
            // ---- result == EXPR over capability calls / named readings ----
            if (c.starts_with("result == ")) {
                std::string expr = c.substr(10);
                bool names_cap = expr.find("cap.") != std::string::npos;
                for (const std::string& n : reading_names) {
                    for (const std::string& t : tcb_detail::ident_tokens(expr)) names_cap = names_cap || t == n;
                }
                if (!names_cap) continue;
                WaveTermCtx C{M, defs, "", "i", "", {}};
                C.cf = &cfm;
                C.subst = reading;
                bool ok = true;
                for (size_t at = expr.find("cap."); ok && at != std::string::npos; at = expr.find("cap.")) {
                    const size_t open = expr.find('(', at);
                    int depth = 0;
                    size_t close = std::string::npos;
                    for (size_t q = open; open != std::string::npos && q < expr.size(); ++q) {
                        if (expr[q] == '(') ++depth;
                        if (expr[q] == ')' && --depth == 0) {
                            close = q;
                            break;
                        }
                    }
                    const auto want = close == std::string::npos ? std::nullopt : parse_call(std::string_view(expr).substr(at, close + 1 - at));
                    const std::pair<std::string, tcb_detail::Call>* hit = nullptr;
                    size_t hits = 0;
                    for (const auto& cc : calls) {
                        if (!want || cc.first.empty() || cc.second.name != want->name || cc.second.args.size() != want->args.size()) continue;
                        bool same = true;
                        for (size_t q = 0; q < cc.second.args.size(); ++q) same = same && trim(cc.second.args[q]) == trim(want->args[q]);
                        if (same) {
                            ++hits;
                            hit = &cc;
                        }
                    }
                    if (hits != 1) {
                        mismatch("@axiom ensures", std::format("'{}': no unique @wave capability call {}", c,
                                                               close == std::string::npos ? expr.substr(at) : expr.substr(at, close + 1 - at)));
                        ok = false;
                        break;
                    }
                    const std::string token = "capv_" + hit->first.substr(1);
                    C.subst[hit->first] = iso::leaf(token);
                    expr.replace(at, close + 1 - at, token);
                }
                if (!ok) continue;
                for (size_t at = expr.find("u64_max"); at != std::string::npos; at = expr.find("u64_max", at + 1)) {
                    const bool l = at > 0 && is_ident_char(expr[at - 1]), r = at + 7 < expr.size() && is_ident_char(expr[at + 7]);
                    if (!l && !r) expr.replace(at, 7, "18446744073709551615");
                }
                const auto want = iso::parse(expr);
                if (!want || ret.empty()) {
                    mismatch("@axiom ensures", std::format("'{}': unparsable result expression or no wave.return", c));
                    continue;
                }
                const iso::Term got = wave_term(C, ret);
                if (iso::canon(got, atoms) != iso::canon(*want, atoms)) {
                    mismatch("wave.return", std::format("'{}': the returned value {} is not tree-isomorphic to the contract {}", c, iso::show(got),
                                                        iso::show(*want)));
                    continue;
                }
                ++bound;
                continue;
            }
            // ---- stdout == R[a..b] ----
            if (c.starts_with("stdout == ") && c.back() == ']') {
                const std::string_view r = std::string_view(c).substr(10);
                const size_t lb = r.find('['), dd = r.find("..");
                if (lb == std::string_view::npos || dd == std::string_view::npos || dd < lb) continue;
                const std::string region(trim(r.substr(0, lb)));
                const auto lo = lit(r.substr(lb + 1, dd - lb - 1)), hi = lit(r.substr(dd + 2, r.size() - dd - 3));
                size_t writes = 0, exact = 0;
                for (const auto& cc : calls) {
                    if (cc.second.name != "cap.stdio_write") continue;
                    ++writes;
                    const auto len = cc.second.args.size() == 2 ? value(cc.second.args[1]) : std::nullopt;
                    exact += cc.second.args.size() == 2 && trim(cc.second.args[0]) == region && lo && hi && *lo == 0 && *hi > *lo && len &&
                             *len == *hi - *lo;
                }
                if (writes == 0 || exact != writes) {
                    mismatch("@wave", std::format("'{}': {} of {} cap.stdio_write(..) call(s) write exactly {}[0..{}]", c, exact, writes, region,
                                                  hi ? std::to_string(*hi) : std::string("?")));
                    continue;
                }
                ++bound;
                continue;
            }
            // ---- R[a..a+8] == le64(K) ----
            if (const size_t le = c.find("] == le64("); le != std::string::npos && c.back() == ')') {
                const auto K = lit(std::string_view(c).substr(le + 10, c.size() - le - 11));
                const size_t lb = c.find('['), dd = c.find("..");
                if (!K || lb == std::string::npos || dd == std::string::npos || !(lb < dd && dd < le)) continue;
                const std::string region(trim(std::string_view(c).substr(0, lb)));
                const auto lo = lit(std::string_view(c).substr(lb + 1, dd - lb - 1)), hi = lit(std::string_view(c).substr(dd + 2, le - dd - 2));
                const int pi = M.param_index(region);
                size_t stores = 0;
                if (lo && hi && *hi > *lo && *hi - *lo == 8 && pi >= 0 && M.params[size_t(pi)].region && M.params[size_t(pi)].elem_bytes == 1) {
                    walk(M.wave->body, [&](const Stmt& s, size_t) {
                        auto l = parse_loop(s.head);
                        if (!l || !l->generic || !l->iters.empty() || trim(l->lb) != "0" || trim(l->ub) != "8" || trim(l->step) != "1") return;
                        for (const Stmt& b : s.body) {
                            auto st = parse_call(b.head, true);
                            if (!st || st->name != "store.scalar" || st->args.size() != 3 || trim(st->args[0]) != region) continue;
                            if (trim(st->args[1]) != (*lo == 0 ? l->iv : std::format("{} + {}", l->iv, *lo))) continue;
                            const Def* t = def_of(st->args[2]);
                            const Def* sh = t && t->op == "cast.trunc" && t->type == "u8" && t->args.size() == 1 ? def_of(t->args[0]) : nullptr;
                            const bool shr = sh && sh->op == "bit.shr" && sh->args.size() == 2;
                            const Def* amt = shr ? def_of(sh->args[1]) : nullptr;
                            const auto v = shr ? value(sh->args[0]) : std::nullopt;
                            stores += amt && amt->op == "bit.shl" && amt->args.size() == 2 && trim(amt->args[0]) == l->iv && trim(amt->args[1]) == "3" &&
                                      v && *v == *K;
                        }
                    });
                }
                if (stores != 1) {
                    mismatch("@wave", std::format("'{}': no unique wave.for k in 0..8 storing {}[{}k] = trunc<u8>({} >> (k << 3))", c, region,
                                                  lo && *lo ? std::format("{} + ", *lo) : std::string{}, *K));
                    continue;
                }
                ++bound;
            }
        }
    }

    // ---- grounding recurrence `x(k+1) == STEP with x(0) == INIT` ----
    for (const auto& [key, text] : M.grounding) {
        const size_t open = text.find('('), plus = text.find("+1) == "), w = text.find(" with ");
        if (open == std::string::npos || plus == std::string::npos || w == std::string::npos || !(open < plus && plus < w)) continue;
        const std::string x = text.substr(0, open), k = text.substr(open + 1, plus - open - 1);
        const std::string init_head = std::format(" with {}(0) == ", x);
        if (x.empty() || k.empty() || text.compare(w, init_head.size(), init_head) != 0) continue;
        std::string step = text.substr(plus + 7, w - plus - 7);
        const std::string xk = std::format("{}({})", x, k);
        for (size_t at = step.find(xk); at != std::string::npos; at = step.find(xk, at + 3)) step.replace(at, xk.size(), "acc");
        const auto want_step = iso::parse(step), want_init = iso::parse(std::string_view(text).substr(w + init_head.size()));
        const std::string where = std::format("axiom.grounding({}: ..)", key);
        if (!want_step || !want_init) {
            mismatch(where, std::format("unparsable recurrence '{}'", text));
            continue;
        }
        const Stmt* outer = nullptr;
        const Stmt* inner = nullptr;
        size_t nested = 0;
        walk(M.wave->body, [&](const Stmt& s, size_t) {
            if (!s.head.starts_with("wave.while ") && !s.head.starts_with("wave.for ")) return;
            for (const Stmt& b : s.body) {
                if (!b.head.starts_with("wave.while ")) continue;
                ++nested;
                outer = &s;
                inner = &b;
            }
        });
        auto yield_args = [](const Stmt& loop) -> std::vector<std::string> {
            for (auto it = loop.body.rbegin(); it != loop.body.rend(); ++it) {
                if (!it->head.starts_with("wave.yield(")) continue;
                auto y = parse_call(it->head);
                if (!y) return {};
                std::vector<std::string> v;
                for (const std::string& a : y->args) v.emplace_back(trim(a));
                return v;
            }
            return {};
        };
        const CfHead ih = inner ? parse_cf_head(inner->head) : CfHead{};
        const CfHead oh = outer ? parse_cf_head(outer->head) : CfHead{};
        const std::vector<std::string> iy = inner ? yield_args(*inner) : std::vector<std::string>{};
        if (nested != 1 || ih.iters.size() != 2 || ih.results.size() != 2 || iy.size() != 2) {
            mismatch(where, std::format("{} wave.while loop(s) nested in a loop; the recurrence needs exactly one, carrying (iterate, counter)", nested));
            continue;
        }
        std::vector<std::string> ivs;  // candidate outer index values
        if (auto l = parse_loop(outer->head); l && l->generic) ivs.push_back(l->iv);
        for (const auto& [v, init] : oh.iters) ivs.push_back(v);
        std::string iv;
        size_t xi = 2;
        for (const std::string& cand : ivs) {
            for (size_t j = 0; j < 2 && xi == 2; ++j) {
                const WaveTermCtx C{M, defs, cand, "i", "", {}};
                if (iso::canon(wave_term(C, ih.iters[j].second), atoms) == iso::canon(*want_init, atoms)) {
                    xi = j;
                    iv = cand;
                }
            }
            if (xi != 2) break;
        }
        if (xi == 2) {
            mismatch(inner->head, std::format("no carried value starts at {}(0) == {}", x, iso::show(*want_init)));
            continue;
        }
        WaveTermCtx CS{M, defs, iv, "i", ih.iters[xi].first, {}};
        CS.cf = &cfm;
        const iso::Term got_step = wave_term(CS, iy[xi]);
        if (iso::canon(got_step, atoms) != iso::canon(*want_step, atoms)) {
            mismatch(inner->head, std::format("yielded iterate {} is not tree-isomorphic to the recurrence {}({}+1) == {}", iso::show(got_step), x, k,
                                              iso::show(*want_step)));
            continue;
        }
        const size_t ci = 1 - xi;
        const std::string& kv = ih.iters[ci].first;
        const Def* inc = def_of(iy[ci]);
        const bool step1 = inc && inc->op == "iadd" && inc->args.size() == 2 &&
                           ((trim(inc->args[0]) == kv && value(inc->args[1]) == uint64_t(1)) || (trim(inc->args[1]) == kv && value(inc->args[0]) == uint64_t(1)));
        if (!step1) {
            mismatch(inner->head, std::format("the step counter {} is not advanced by exactly iadd({}, 1) per completed step", kv, kv));
            continue;
        }
        std::string extra;
        if (std::ranges::any_of(M.ensures, [&](const std::string& e) { return e.starts_with(std::format("result == sum({}_i", k)); })) {
            // the counter starts at an outer accumulator that starts at 0, is yielded back to it and returned
            const std::vector<std::string> oy = yield_args(*outer);
            size_t p = oh.iters.size();
            for (size_t q = 0; q < oh.iters.size(); ++q) {
                if (oh.iters[q].first == trim(ih.iters[ci].second)) p = q;
            }
            const bool ok = p < oh.iters.size() && p < oh.results.size() && p < oy.size() && value(oh.iters[p].second) == uint64_t(0) &&
                            oy[p] == ih.results[ci].first && ret == oh.results[p].first;
            if (!ok) {
                mismatch(outer->head, std::format("result == sum({}_i ..): the counter {} is not a zero-initialised outer accumulator carried "
                                                  "through every element and returned",
                                                  k, kv));
                continue;
            }
            extra += std::format("; result == sum({}_i) through the outer accumulator {}", k, oh.iters[p].first);
        }
        if (std::ranges::any_of(M.ensures, [&](const std::string& e) { return e.find(std::format("== {}_i({}_i)", x, k)) != std::string::npos; })) {
            size_t stores = 0;
            for (const Stmt& b : outer->body) {
                auto st = parse_call(b.head, true);
                stores += st && st->name == "store.scalar" && st->args.size() == 3 && trim(st->args[1]) == iv && trim(st->args[2]) == ih.results[xi].first;
            }
            if (stores != 1) {
                mismatch(outer->head, std::format("{} store(s) of the final iterate {} at the outer index {} (want exactly 1)", stores,
                                                  ih.results[xi].first, iv));
                continue;
            }
            extra += std::format("; the final iterate {} stored once at index {}", ih.results[xi].first, iv);
        }
        R.proofs.push_back(std::format("Phase 2.4 recurrence binding: {}({}+1) == {} realised by '{}' ({} from {}({}) == {}, counter +1 per step){}", x, k,
                                       iso::show(*want_step), inner->head, ih.iters[xi].first, x, 0, iso::show(*want_init), extra));
        ++R.obligations;
    }
    if (bound && R.diagnostics.size() == d0) {
        R.proofs.push_back(std::format("Phase 2.4 contract binding: {} capability clause(s) (named clock readings, result over cap.<op> calls, "
                                       "stdout extents, le64 literal tags) bound to the @wave SSA",
                                       bound));
        ++R.obligations;
    }
}

inline void tier1(const UnitModel& M, std::span<const XInst> X0, TierReport& R) {
    const std::span<const XInst> A = M.xall ? std::span<const XInst>(*M.xall) : X0;
    const size_t d0 = R.diagnostics.size();
    if (!M.cap_grant_ok) fail(R, "tier1.p24_grant", "@cap.grant", M.cap_grant_error);
    if (M.ir_caps != M.cert_granted) {
        fail(R, "tier1.p24_grant", "certificate",
             std::format("certificate granted_caps @cap.grant({}) != IR @cap.grant({})", cap_mask_text(M.cert_granted), cap_mask_text(M.ir_caps)));
    }
    if ((M.ir_used_caps & ~M.ir_caps) != 0) {
        fail(R, "tier1.p24_subset", "@wave",
             std::format("used capabilities {} exceed @cap.grant({})", cap_mask_text(M.ir_used_caps), cap_mask_text(M.ir_caps)));
    }
    if ((M.cert_used & ~M.cert_granted) != 0 || M.cert_used != (M.ir_used_caps & kIoCapsMask)) {
        fail(R, "tier1.p24_subset", "certificate",
             std::format("machine-code used_caps {} != the I/O capabilities {} of the IR's cap.<op> statements (granted {})", cap_mask_text(M.cert_used),
                         cap_mask_text(M.ir_used_caps & kIoCapsMask), cap_mask_text(M.cert_granted)));
    }
    if (M.cert_watchdog != ((M.ir_caps & kCapWatchdog) != 0)) fail(R, "tier1.p24_grant", "certificate", "uses_watchdog != @cap.grant(.. watchdog ..)");
    const std::vector<uint16_t> ctx = ctx_map(M, X0, A);
    if (M.ir_caps == 0) {
        // pure-unit isolation: no gate, no gate call, no poll, no access to the capability block of KernelCtx
        size_t calls = 0, cap_block = 0;
        for (size_t i = 0; i < A.size(); ++i) {
            const XInst& x = A[i];
            calls += x.call && !std::ranges::any_of(M.spans, [&](const FunctionSpan& s) { return int64_t(s.offset) == x.target; });
            cap_block += ctx_based(x, ctx[i]) && x.m.disp + int64_t(p22::access_width(x)) > int64_t(abi::kKernelCtxLegacyBytes);
        }
        if (M.cap_gate || M.cert_used || M.cert_watchdog || M.n_cap_io || M.n_polls || calls || cap_block) {
            fail(R, "tier1.p24_isolation", "unit",
                 std::format("@cap.grant(none) unit with gate={} used_caps={} watchdog={} cap ops={} polls={} non-helper calls={} "
                             "capability-block accesses={}",
                             M.cap_gate, cap_mask_text(M.cert_used), M.cert_watchdog, M.n_cap_io, M.n_polls, calls, cap_block));
        } else if (R.diagnostics.size() == d0) {
            R.proofs.push_back("Phase 2.4 pure-unit isolation: @cap.grant(none) == certificate (granted 0, used 0, no __jot_cap_gate, no watchdog), "
                               "zero cap.* operations, zero calls outside the verified helper spans, zero KernelCtx accesses beyond its "
                               "64-byte Phase 1..2.3 prefix");
            ++R.obligations;
        }
        return;
    }
    // ---- capability unit ----------------------------------------------------------------------------------------
    if (M.n_cap_io && !M.cap_gate) fail(R, "tier1.p24_gate", "certificate", "capability I/O operations without a __jot_cap_gate");
    if (M.cap_gate && (M.ir_caps & kIoCapsMask) == 0) fail(R, "tier1.p24_gate", "certificate", "a __jot_cap_gate in a unit without an I/O grant");
    IrCapStats S;
    ir_cap_ops(M.params, M.wave->body, "@wave", R, S);
    for (const UnitModel::Fn& f : M.fns) ir_cap_ops(f.params, f.dir->body, "@fn " + f.name, R, S);
    std::vector<std::string> bad;
    const auto sites = gate_sites(M, A, ctx, bad);
    const auto polls = poll_sites(A, ctx, bad);
    for (const auto& b : bad) fail(R, "tier1.p24_mc_binding", "machine code", b);
    uint32_t mc_ops = 0;
    size_t full_sites = 0;
    for (const GateSite& g : sites) {
        mc_ops |= 1u << std::min<uint32_t>(g.op, 31);
        const std::string_view k = cap_op_sig(g.op);
        bool ok = k != "?" && g.rdx_ctx;
        for (size_t q = 0; ok && q < k.size(); ++q) ok = g.stores.count(int64_t(abi::kCtxCapArgsOffset) + 8 * int64_t(q)) != 0;
        if (!ok) {
            fail(R, "tier1.p24_mc_binding", at(A[g.call]),
                 std::format("cap.{} site: {} of its {} cap_args stores, rdx = &KernelCtx {} in the call's straight-line block",
                             k == "?" ? "?" : cap_op_name(g.op), g.stores.size(), k == "?" ? 0 : k.size(), g.rdx_ctx ? "set" : "missing"));
        } else {
            ++full_sites;
        }
    }
    if (mc_ops != M.ir_io_ops_mask) {
        std::string a, b;
        for (uint32_t op = 0; op < 32; ++op) {
            if ((mc_ops >> op) & 1u) a += std::format(" {}", op);
            if ((M.ir_io_ops_mask >> op) & 1u) b += std::format(" {}", op);
        }
        fail(R, "tier1.p24_mc_binding", "machine code", std::format("gate call op ids {{{} }} != the IR's capability operations {{{} }}", a, b));
    }
    if ((S.polls == 0) != polls.empty() || polls.size() < S.polls) {
        fail(R, "tier1.p24_mc_binding", "machine code",
             std::format("{} canonical watchdog poll(s) in the machine code for {} cap.watchdog_poll() statement(s)", polls.size(), S.polls));
    }
    if (R.diagnostics.size() == d0) {
        R.proofs.push_back(std::format("Phase 2.4 capability lattice: @cap.grant({}) == certificate, IR uses {} <= granted, machine used_caps {} == "
                                       "the IR's I/O capabilities; {} cap.<io op> statement(s) well-typed (u64 lengths / indices, region "
                                       "buffers, written buffers region_mut, u64 results); {} cap.watchdog_poll() bool(s), each reaching the "
                                       "wave.cond of its wave.while (exit semantics)",
                                       cap_mask_text(M.ir_caps), cap_mask_text(M.ir_used_caps), cap_mask_text(M.cert_used), S.io, S.polls_exit));
        R.proofs.push_back(std::format("Phase 2.4 machine binding: {} gate call site(s), each `mov ecx, <CapOpId>` + E8 with every cap_args[k] "
                                       "store and rdx = &KernelCtx in its straight-line block, op ids == the IR's; {} canonical poll(s) "
                                       "`mov r, [ctx+64] ; mov r, [r] ; test ; setnz ; movzx` for {} cap.watchdog_poll() statement(s)",
                                       full_sites, polls.size(), S.polls));
        R.obligations += 2;
    }
    contract_bind(M, R);
}

// ---- Tier 2 -------------------------------------------------------------------------------------------------------
inline void tier2(const UnitModel& M, std::span<const XInst> X0, TierReport& R) {
    if (M.ir_caps == 0 || !M.kernel_ctx) return;
    const std::span<const XInst> A = M.xall ? std::span<const XInst>(*M.xall) : X0;
    const size_t d0 = R.diagnostics.size();
    const std::vector<uint16_t> ctx = ctx_map(M, X0, A);
    std::vector<std::string> bad;
    const auto sites = gate_sites(M, A, ctx, bad);
    const auto polls = poll_sites(A, ctx, bad);
    bv::BvSolver S;
    size_t proven = 0;
    auto prove = [&](bv::ALit claim, std::initializer_list<bv::ALit> assume, const char* code, const std::string& where, const std::string& what) {
        S.clear_assumptions();
        for (bv::ALit a : assume) S.assume(a);
        const auto pr = S.prove(claim, what);
        if (pr.proven) {
            ++proven;
            return true;
        }
        fail(R, code, where, what + (pr.refuted ? ": counterexample" : ": not proven"));
        return false;
    };
    auto c64 = [](uint64_t v) { return bv::BvSolver::constant(v, 64); };
    // (a) capability mask: bit(op) = table lookup over 1..6 (0 elsewhere); granted from the certificate (== IR, Tier 1)
    size_t masks = 0;
    for (const GateSite& g : sites) {
        const bv::BV op = S.var(std::format("op@{:x}", A[g.call].offset), 64);
        bv::BV bit = c64(0);
        for (uint32_t k = kCapOpMin; k <= kCapOpMax; ++k) bit = S.ite(S.eq(op, c64(k)), c64(required_cap_bit(k)), bit);
        const bv::ALit in_range = S.g.and_(S.ule(c64(kCapOpMin), op), S.ule(op, c64(kCapOpMax)));
        const bv::ALit granted = S.eq(S.and_(bit, S.not_(c64(M.cert_granted))), c64(0));
        const bv::ALit nonzero = bv::a_not(S.eq(bit, c64(0)));
        masks += prove(S.g.and_(S.g.and_(in_range, granted), nonzero), {S.eq(op, c64(g.op))}, "tier2.p24_cap_mask", at(A[g.call]),
                       std::format("mov ecx, {} ; call __jot_cap_gate: (required_cap_bit(op) & ~granted) != 0 is UNSAT", g.op));
    }
    // (b) KernelCtx stores: inside cap_args, never overlapping the watchdog flag pointer (symbolic ctx, modular arithmetic)
    const bv::BV cbase = S.var("ctx", 64);
    size_t ctx_stores = 0;
    for (size_t i = 0; i < A.size(); ++i) {
        const XInst& x = A[i];
        if (!is_store(x)) continue;
        if (!ctx_based(x, ctx[i])) {
            // a store based on a register whose latest straight-line definition is the watchdog flag pointer load
            if (x.m.base < 0) continue;
            for (size_t j = i; j-- > 0;) {
                const XInst& y = A[j];
                if (y.flow != Flow::Seq || y.call) break;
                if ((gpr_defs(y) >> x.m.base) & 1u) {
                    if (legacy(y) && y.op == 0x8B && ctx_based(y, ctx[j]) && y.m.disp == abi::kCtxWatchdogFlagOffset) {
                        fail(R, "tier2.p24_watchdog_ro", at(x), "store through the watchdog flag pointer (cap.watchdog_poll() only reads it)");
                    }
                    break;
                }
            }
            continue;
        }
        ++ctx_stores;
        const uint64_t w = p22::access_width(x);
        const bv::BV lo = S.add(cbase, c64(uint64_t(x.m.disp)));
        const bv::BV off = S.sub(lo, cbase);
        const bv::ALit inside =
            S.g.and_(S.ule(c64(uint64_t(abi::kCtxCapArgsOffset)), off), S.ule(S.add(off, c64(w)), c64(uint64_t(abi::kCtxCapArgsOffset) + 32)));
        const bv::ALit flag_overlap = S.g.and_(S.ult(off, c64(uint64_t(abi::kCtxWatchdogFlagOffset) + 8)),
                                               S.ult(c64(uint64_t(abi::kCtxWatchdogFlagOffset)), S.add(off, c64(w))));
        prove(S.g.and_(inside, bv::a_not(flag_overlap)), {}, "tier2.p24_ctx_store", at(x),
              std::format("store [ctx{:+}] ({} B) inside cap_args [ctx+80, ctx+112) and disjoint from watchdog_flag [ctx+64, ctx+72)", x.m.disp, w));
    }
    // (c) every poll dereference reads exactly the flag word: [p + 0] with p = [ctx + 64] (no displacement / index)
    size_t derefs = 0;
    for (const PollSite& p : polls) {
        const XInst& d = A[p.deref];
        const bv::BV ptr = S.var(std::format("flagptr@{:x}", d.offset), 64);
        const bv::BV addr = S.add(ptr, c64(uint64_t(d.m.disp)));
        derefs += prove(S.eq(addr, ptr), {}, "tier2.p24_watchdog_ro", at(d), "poll dereference [p + 0] == *watchdog_flag (8 B, read)");
    }
    for (const auto& b : bad) fail(R, "tier2.p24_watchdog_ro", "machine code", b);
    if (R.diagnostics.size() == d0) {
        R.proofs.push_back(std::format("Phase 2.4 bit-precise capability proofs: {} gate call site(s) -- (required_cap_bit(op) & ~granted) != 0 "
                                       "UNSAT for the symbolic op id bound to its `mov ecx` immediate (op in 1..6, bit table over CapOpId); "
                                       "{} KernelCtx store(s) proven inside cap_args [ctx+80, ctx+112) and disjoint from the watchdog flag "
                                       "pointer [ctx+64, ctx+72) for every ctx; {} poll dereference(s) read exactly *watchdog_flag, no store "
                                       "based on the flag pointer ({} SAT obligations)",
                                       masks, ctx_stores, derefs, proven));
        ++R.obligations;
    }
}

// ---- Tier 3 -------------------------------------------------------------------------------------------------------
inline void tier3(const UnitModel& M, std::span<const XInst> X0, TierReport& R) {
    if (M.ir_caps == 0) return;
    const std::span<const XInst> A = M.xall ? std::span<const XInst>(*M.xall) : X0;
    const size_t d0 = R.diagnostics.size();
    // (a) the canonical gate span (the hybrid verifier's own copy of the 24 bytes)
    static constexpr uint8_t kGate[24] = {0x48, 0x83, 0xEC, 0x28, 0xFF, 0x15, 0x06, 0x00, 0x00, 0x00, 0x48, 0x83,
                                          0xC4, 0x28, 0xC3, 0x90, 0,    0,    0,    0,    0,    0,    0,    0};
    if (M.cap_gate) {
        const bool bytes_ok = M.gate_bytes.size() == 24 && std::equal(M.gate_bytes.begin(), M.gate_bytes.end(), kGate);
        const bool place_ok = M.cap_gate_off % 64 == 0 && uint64_t(M.cap_gate_off) + 24 == M.code_size && M.cap_slot_off == M.cap_gate_off + 16 &&
                              uint64_t(M.cap_slot_off) + 8 == M.code_size;
        // `call qword ptr [rip + disp32]` at +4: next rip = gate + 10, + disp == the slot
        int32_t disp = 0;
        if (M.gate_bytes.size() == 24) std::memcpy(&disp, M.gate_bytes.data() + 6, 4);
        const bool lands = int64_t(M.cap_gate_off) + 10 + disp == int64_t(M.cap_slot_off);
        static constexpr uint32_t kOffs[6] = {0, 4, 10, 14, 15, 16}, kLens[6] = {4, 6, 4, 1, 1, 8};
        bool listing_ok = M.gate_listing.size() == 6;
        for (size_t k = 0; listing_ok && k < 6; ++k) {
            listing_ok = M.gate_listing[k].offset == M.cap_gate_off + kOffs[k] && M.gate_listing[k].length == kLens[k];
        }
        listing_ok = listing_ok && M.gate_listing[3].flow == Flow::Ret;
        const bool slot_free = std::ranges::none_of(A, [&](const XInst& x) { return x.offset + x.length > M.cap_gate_off; });
        if (!bytes_ok || !place_ok || !lands || !listing_ok || !slot_free) {
            fail(R, "tier3.p24_gate", std::format("pc=0x{:04x}", M.cap_gate_off),
                 std::format("__jot_cap_gate: canonical bytes {} / placement {} / call [rip+6] -> slot {} / listing {} / slot never decoded {}",
                             bytes_ok, place_ok, lands, listing_ok, slot_free));
        }
    }
    // (b) call-graph accounting of the gate: +48 B (return address + 40 B home space) at depth 1
    const auto fs = p22::frame_shape(X0);
    size_t gate_calls = 0;
    for (const XInst& x : A) gate_calls += is_gate_call(M, x);
    if (M.spans.empty() && M.cap_gate) {
        const uint64_t own = 8u * uint64_t(std::popcount(fs.pushed)) + fs.frame;
        const uint64_t want_stack = own + (gate_calls ? 8u + kCapGateFrameBytes : 0u);
        const uint32_t want_depth = gate_calls ? 1u : 0u;
        if (M.cert_cg_stack != want_stack || M.cert_cg_depth != want_depth) {
            fail(R, "tier3.p24_stack", "certificate",
                 std::format("call graph depth {} / stack {} B != recomputed {} / {} B ({} B own frame + 8 B return address + {} B gate home space)",
                             M.cert_cg_depth, M.cert_cg_stack, want_depth, want_stack, own, kCapGateFrameBytes));
        }
    }
    // (c) every poll inside a ranked hardware step-budget loop (dec r ; jnz header, the counter's sole update)
    const std::vector<uint16_t> ctx = ctx_map(M, X0, A);
    std::vector<std::string> bad;
    const auto polls = poll_sites(X0, ctx, bad);
    const auto loops = p22::counter_loops(M, X0, true);
    size_t ranked = 0;
    for (const PollSite& p : polls) {
        bool in = false;
        for (const p22::CounterLoop& c : loops) {
            const XInst& j = X0[c.jnz];
            in = in || (c.sole && j.target >= 0 && uint64_t(j.target) <= X0[p.load].offset && X0[p.load].offset < j.offset);
        }
        if (!in) fail(R, "tier3.p24_poll_loop", at(X0[p.load]), "cap.watchdog_poll() outside every ranked hardware step-budget loop");
        ranked += in;
    }
    // (d) cancellation latency: never-ending workloads, the watchdog tripped at several poll indices
    uint64_t lat_max = 0, runs = 0;
    if (M.n_polls && R.diagnostics.size() == d0) {
        Rng g{0xC0FFEEull ^ uint64_t(std::hash<std::string>{}(M.unit))};
        const p22::CapParamRoles roles = p22::cap_param_roles(M);
        for (const uint64_t trip : {0ull, 1ull, 2ull, 3ull, 7ull, 50ull, 333ull}) {
            p23::Inputs in;
            in.argv.assign(M.params.size(), 0);
            for (size_t pi = 0; pi < M.params.size(); ++pi) {
                const Param& p = M.params[pi];
                if (p.region) continue;
                if (int(pi) == M.trip) in.argv[pi] = 4096;
                else if (roles.budget[pi]) in.argv[pi] = ~uint64_t(0);  // a budget that never ends the run by itself
                else if (roles.extent[pi]) in.argv[pi] = 8;
                else if (p.f64) in.argv[pi] = p22::dbits(-1.0);  // a tolerance no iteration meets
                else in.argv[pi] = 1;
            }
            std::string why;
            if (!p23::shape_regions(M, in, why)) {
                fail(R, "tier3.p24_latency", "@axiom", why);
                break;
            }
            for (auto& r : in.regs) {
                for (uint8_t& b : r.bytes) b = uint8_t(g.next());
            }
            CapHost h(g.next(), M.ir_caps);
            h.trip_after = trip;
            const p23::MRun mr = p23::run_machine(M, A, in, g, 4'000'000, &h);
            ++runs;
            if (!mr.ok) {
                fail(R, "tier3.p24_latency", std::format("trip at poll {}", trip), mr.err.empty() ? "the run did not complete" : mr.err);
                break;
            }
            if (!mr.trip_step) {
                fail(R, "tier3.p24_latency", std::format("trip at poll {}", trip), "the run returned before reading the tripped watchdog");
                break;
            }
            const uint64_t lat = mr.steps - mr.trip_step;
            lat_max = std::max(lat_max, lat);
            if (lat > kMaxTripLatency) {
                fail(R, "tier3.p24_latency", std::format("trip at poll {}", trip),
                     std::format("{} instructions from the first tripped poll to ret (> {})", lat, kMaxTripLatency));
                break;
            }
        }
    }
    if (R.diagnostics.size() == d0) {
        R.proofs.push_back(std::format(
            "Phase 2.4 gate & frames: {}; {} gate call(s) accounted +48 B (return address + {} B home space){}",
            M.cap_gate ? std::format("canonical 24-byte __jot_cap_gate at 0x{:04x} (64-byte aligned, ending the {}-byte buffer, call [rip+6] -> the "
                                     "zero 8-byte read-only slot at 0x{:04x}, never decoded)",
                                     M.cap_gate_off, M.code_size, M.cap_slot_off)
                       : std::string("no gate (watchdog-only unit: zero calls, zero syscalls)"),
            gate_calls, kCapGateFrameBytes,
            M.spans.empty() ? std::format(": call graph depth {} / worst-case stack {} B == certificate", M.cert_cg_depth, M.cert_cg_stack) : std::string{}));
        ++R.obligations;
        if (M.n_polls) {
            R.proofs.push_back(std::format("Phase 2.4 watchdog early exit: {} poll(s), each inside a ranked hardware step-budget loop; {} never-ending "
                                           "runs (u64_max step budgets) tripped at poll 0..333 reach the canonical epilogue (rsp, Win64 "
                                           "non-volatiles restored) within {} instructions of the first tripped poll (bound {})",
                                           ranked, runs, lat_max, kMaxTripLatency));
            ++R.obligations;
        }
    }
}

}  // namespace p24
}  // namespace hv


// =====================================================================================
// Public entry points
// =====================================================================================
namespace hv {
inline bool is_gemm_micro(const UnitModel& M) { return M.uop_template == kGemmMicroTemplateName; }
inline bool is_axpy_aot(const UnitModel& M) { return M.uop_template == kAxpyAotTemplateName; }
inline bool preconditions(const UnitIR& ir, std::span<const uint8_t> code, const VerificationCertificate& cert, TierReport& R,
                          UnitModel& M, std::vector<XInst>& X) {
    if (!cert.verified || !certificate_intact(cert)) {
        fail(R, "hybrid.tcb_precondition", "certificate", "the Minimal TCB certificate is not VERIFIED / intact");
        return false;
    }
    if (sha256(code) != cert.sha256_code || cert.sha256_ir != merkle_root(ir)) {
        fail(R, "hybrid.binding", "certificate", "certificate does not bind these code bytes and this IR");
        return false;
    }
    M = build_model(ir);
    if (!M.ok) {
        fail(R, "hybrid.model", "IR", M.error);
        return false;
    }
    // Phase 2.2: the verified function layout and frame facts of the certificate (cert_digest-bound).
    M.spans = cert.fn_spans;
    M.cert_spill = cert.uses_spill_frame;
    M.cert_gprs = cert.saved_gprs;
    M.cert_xmms = cert.saved_xmms;
    M.cert_frame = cert.frame_bytes;
    M.cert_cg_depth = cert.call_graph_depth;
    M.cert_cg_stack = cert.call_graph_max_stack;
    if (M.phase23()) {
        const IrCheckResult irc = verify_ir(ir);
        M.tcb_contract_ok = irc.ok;
        M.tcb_contract = irc.contract;
    }
    if (!M.type_error.empty()) {
        // Every region element size, field offset and enum tag the three tiers reason about comes from the
        // layout-verified @type registry: a missing / invalid declaration voids all byte-level obligations.
        fail(R, "hybrid.type_layout", "@type", M.type_error);
        return false;
    }
    // Phase 2.4: the certificate's capability facts (cert_digest-bound). The canonical __jot_cap_gate is the final span;
    // its 8-byte sealed pointer slot is read-only DATA (zero in the verified buffer, loader-filled before RX sealing) and is
    // never decoded as instructions. The generic tiers reason about the unit's own functions; the gate itself, its slot and
    // every `call __jot_cap_gate` are discharged by the Phase 2.4 obligations (namespace hv::p24) and the reference host.
    M.cert_granted = cert.granted_caps;
    M.cert_used = cert.used_caps;
    M.cert_watchdog = cert.uses_watchdog;
    M.code_size = code.size();
    std::vector<DecodedInst> listing = cert.listing;
    if (cert.uses_cap_gate) {
        const bool span_ok = !M.spans.empty() && M.spans.back().name == kCapGateSpanName && M.spans.back().offset == cert.cap_gate_offset &&
                             M.spans.back().size == kCapGateBytes && uint64_t(cert.cap_gate_offset) + kCapGateBytes == code.size() &&
                             cert.cap_slot_offset == cert.cap_gate_offset + kCapGateSlotOffset;
        if (!span_ok) {
            fail(R, "hybrid.cap_gate", "certificate",
                 std::format("uses_cap_gate, but the final span / gate offset 0x{:04x} / slot offset 0x{:04x} is not the canonical 24-byte "
                             "__jot_cap_gate ending the {}-byte buffer",
                             cert.cap_gate_offset, cert.cap_slot_offset, code.size()));
            return false;
        }
        M.cap_gate = true;
        M.cap_gate_off = cert.cap_gate_offset;
        M.cap_slot_off = cert.cap_slot_offset;
        M.gate_bytes.assign(code.begin() + cert.cap_gate_offset, code.end());
        std::vector<DecodedInst> body;
        for (const DecodedInst& d : listing) {
            if (d.offset >= cert.cap_gate_offset) M.gate_listing.push_back(d);
            else body.push_back(d);
        }
        // The 64-byte alignment padding in front of the gate (canonical NOP forms after the unit's final ret / jmp) is
        // unreachable filler: it is checked byte-for-byte here and excluded from the decoded instruction stream.
        auto is_pad = [&](const DecodedInst& d) {
            if (d.flow != Flow::Seq || d.length == 0 || uint64_t(d.offset) + d.length > code.size()) return false;
            const uint8_t* b = code.data() + d.offset;
            size_t k = 0;
            if (b[0] == 0x66 && d.length >= 2) k = 1;
            if (d.length == k + 1) return b[k] == 0x90;
            return d.length >= k + 3 && b[k] == 0x0F && b[k + 1] == 0x1F &&
                   std::all_of(b + k + 3, b + d.length, [](uint8_t v) { return v == 0; });
        };
        while (!body.empty() && is_pad(body.back())) {
            M.gate_pad_bytes += uint32_t(body.back().length);
            body.pop_back();
        }
        if (M.gate_pad_bytes != 0 && (body.empty() || body.back().flow == Flow::Seq || body.back().flow == Flow::Jcc ||
                                      uint64_t(body.back().offset) + body.back().length + M.gate_pad_bytes != cert.cap_gate_offset)) {
            fail(R, "hybrid.cap_gate", "listing", "the padding in front of __jot_cap_gate does not follow a terminating instruction");
            return false;
        }
        listing = std::move(body);
        M.spans.pop_back();
        // a single function + its gate is verified like a single-function unit (its call-graph facts: hv::p24 tier 3)
        if (M.spans.size() == 1 && !M.call_graph && M.fns.empty()) M.spans.clear();
    } else if (std::ranges::any_of(M.spans, [](const FunctionSpan& s) { return s.name == kCapGateSpanName; })) {
        fail(R, "hybrid.cap_gate", "certificate", "a __jot_cap_gate span without uses_cap_gate");
        return false;
    }
    auto xs = recover_operands(code, listing);
    if (!xs) {
        fail(R, "hybrid.operands", "listing", xs.error());
        return false;
    }
    X = std::move(*xs);
    // Non-temporal stores are licensed only by the IR itself (tier.residency(<region_mut>, nt_bypass)). Re-derive the
    // obligation here so a machine-only certificate (verify_machine_code without certify_unit) cannot bypass it.
    const bool nt_code = cert.uses_nt_stores || std::ranges::any_of(X, [](const XInst& x) { return axpy_aot::is_nt_store(x); });
    if (nt_code || is_axpy_aot(M)) {
        const IrCheckResult irc = verify_ir(ir);
        const auto& regions = irc.contract.nt_bypass_regions;
        if (!irc.ok) {
            fail(R, "hybrid.nt_undeclared", "@topology", "verify_ir rejects the IR, so no nt_bypass residency is established");
            return false;
        }
        if (regions.empty()) {
            fail(R, "hybrid.nt_undeclared", "@topology",
                 "machine code / template uses non-temporal stores, but @topology declares no tier.residency(<region_mut>, nt_bypass)");
            return false;
        }
        if (is_axpy_aot(M) && std::ranges::find(regions, std::string("Y")) == regions.end()) {
            fail(R, "hybrid.nt_undeclared", "@topology", "axpy_f32_aot streams Y with vmovntps: tier.residency(Y, nt_bypass) is required");
            return false;
        }
    }
    return true;
}

template <class F>
inline TierReport run_tier(const char* name, const UnitIR& ir, std::span<const uint8_t> code, const VerificationCertificate& cert, F body) {
    TierReport R;
    R.name = name;
    const Timer t;
    UnitModel M;
    std::vector<XInst> X;
    try {
        if (preconditions(ir, code, cert, R, M, X)) {
            // Phase 2.2 @module: the generic tiers reason about the entry function (span 0); helper spans are
            // reached through M.xall (direct calls) and verified by the Phase 2.2 obligations.
            M.xall = &X;
            std::span<const XInst> X0(X);
            if (M.spans.size() > 1) {
                const uint64_t end = uint64_t(M.spans[0].offset) + M.spans[0].size;
                size_t n = 0;
                while (n < X.size() && X[n].offset < end) ++n;
                X0 = X0.first(n);
            }
            body(M, X0, R);
        }
    } catch (const std::exception& e) {
        fail(R, "hybrid.internal", name, e.what());
    }
    R.pass = R.diagnostics.empty();
    R.elapsed_us = t.us();
    if (R.summary.empty()) R.summary = std::format("{} obligations discharged", R.obligations);
    return R;
}
}  // namespace hv

inline TierReport verify_tier1_algebra(const UnitIR& ir, std::span<const uint8_t> code, const VerificationCertificate& cert) {
    return hv::run_tier("tier1.algebra", ir, code, cert, [](const hv::UnitModel& M, std::span<const hv::XInst> X, TierReport& R) {
        if (hv::is_gemm_micro(M)) {
            hv::gemm_tier1(M, X, R);
        } else {
            hv::verify_tier1(M, X, R);
            if (M.phase22()) hv::p22::tier1(M, X, R);
            if (M.phase23()) hv::p23::tier1(M, X, R);
            if (hv::is_axpy_aot(M)) hv::axpy_aot::tier1(M, X, R);
        }
        hv::p24::tier1(M, X, R);  // Phase 2.4: capability lattice / pure-unit isolation (every unit)
    });
}
inline TierReport verify_tier2_smt(const UnitIR& ir, std::span<const uint8_t> code, const VerificationCertificate& cert) {
    return hv::run_tier("tier2.smt", ir, code, cert, [](const hv::UnitModel& M, std::span<const hv::XInst> X, TierReport& R) {
        if (hv::is_gemm_micro(M)) {
            hv::gemm_tier2(M, X, R);
        } else {
            hv::verify_tier2(M, X, R);
            std::vector<hv::p22::SymWalk::AccessLog> log;
            std::pair<size_t, size_t> witnesses{0, 0};
            if (M.phase22()) hv::p22::tier2(M, X, R, &log, &witnesses);
            if (M.phase23()) hv::p23::tier2(M, X, R, log, witnesses);
            if (hv::is_axpy_aot(M)) hv::axpy_aot::tier2(M, X, R);
        }
        if (M.phase24()) hv::p24::tier2(M, X, R);
    });
}
inline TierReport verify_tier3_loop(const UnitIR& ir, std::span<const uint8_t> code, const VerificationCertificate& cert) {
    return hv::run_tier("tier3.loop", ir, code, cert, [](const hv::UnitModel& M, std::span<const hv::XInst> X, TierReport& R) {
        if (hv::is_gemm_micro(M)) {
            hv::gemm_tier3(M, X, R);
        } else {
            hv::verify_tier3(M, X, R);
            if (M.phase22()) hv::p22::tier3(M, X, R);
            if (M.phase23()) hv::p23::tier3(M, X, R);
            if (hv::is_axpy_aot(M)) hv::axpy_aot::tier3(M, X, R);
        }
        if (M.phase24()) hv::p24::tier3(M, X, R);
    });
}

inline HybridVerifyReport verify_hybrid(const UnitIR& ir, std::span<const uint8_t> code, const VerificationCertificate& tcb_cert) {
    const hv::Timer t;
    HybridVerifyReport rep;
    rep.tier1 = verify_tier1_algebra(ir, code, tcb_cert);
    rep.tier2 = verify_tier2_smt(ir, code, tcb_cert);
    rep.tier3 = verify_tier3_loop(ir, code, tcb_cert);
    rep.verified = rep.tier1.pass && rep.tier2.pass && rep.tier3.pass;
    // Bind the verdict to what was actually verified (not to what the certificate claims).
    rep.sha256_ir = merkle_root(ir);
    rep.sha256_code = sha256(code);
    rep.cert_digest = tcb_cert.cert_digest;
    rep.report_digest = hybrid_report_digest(rep);
    mint_hybrid_report(rep);
    rep.elapsed_us = t.us();
    return rep;
}

}  // namespace jot
