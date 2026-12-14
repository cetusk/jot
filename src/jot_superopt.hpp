// jot_superopt.hpp -- Phase 1.2 Slice 1.2B: Port-Scheduled Micro-Kernel Superoptimizer (namespace jot)
//
// Searches the abi::GemmSchedule space of the 6x16 AVX2/FMA micro-kernel:
//   k_unroll {1,2,4} x a_bcast_regs {1,2} x issue_order {0,1,2} x hoist_b_loads {0,1}
//   x prefetch_b_bytes {0,256,512} x prefetch_a_bytes {0,192}
//   minus the degenerate issue_order == 2 && a_bcast_regs == 1 (identical to row-major) = 180.
//
// 1. Static Silicon Physics Evaluator (branch-and-bound)
//    Every candidate's hot loop is rebuilt as a uop stream that mirrors emit_gemm_micro_6x16_f32
//    instruction for instruction (same order, same architectural registers). A cycle-level model
//    of the probed core executes 4 loop iterations: in-order allocation of `uop_width` uops per
//    cycle into a bounded scheduler, register renaming (true dependencies only), oldest-ready-first
//    dispatch onto `fma_ports` FMA pipes (latency round(fma_latency_cyc)), `load_ports` load pipes
//    (load-to-use 5) and integer ALU ports (macro-fused dec/jnz, pointer bumps). The steady state is
//    read over the last 2 iterations: cyc_per_k = (t_iter4 - t_iter2) / (2 * k_unroll).
//    Lower bound (cycles per k step): max(fma / fma_ports, loads / load_ports, uops / uop_width,
//    crit_path / k_unroll). Candidates are visited in lower-bound order and pruned when
//    lb > 1.12 * best simulated cyc_per_k.
// 2. Live Silicon Validation
//    The top-K diverse schedules (best overall, best per issue_order, best per k_unroll, the shipped
//    default, then by rank) are emitted, certified through the Minimal TCB (certify_unit: IR-bound
//    verify_machine_code with allow_spill_frame = true), mapped W^X by ExecutableUnit::load, checked
//    numerically against a double-precision reference within gamma_f32(K + 2) for
//    K in {1, 2, 3, 4, 5, 7, 8, 33, 256, 259} (beta = 0 with NaN-poisoned C, and beta = 0.5), and
//    timed block-interleaved on packed (6 x 256) x (256 x 16) tiles. In measured-rank order the
//    3-tier hybrid verifier then runs until one candidate passes (~0.7 s per gemm unit, so it is not
//    spent on candidates that cannot win): the winner is the fastest MEASURED candidate that is
//    TCB-certified, numerically valid AND hybrid-verified.
#pragma once

#include "jot_hybrid_verify.hpp"
#include "jot_runtime_win64.hpp"
#include "jot_silicon_probe.hpp"
#include "jot_tcb.hpp"
#include "jot_x64_encoder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace jot {

struct PortModel {
    int fma_ports = 2;
    int load_ports = 3;
    int alu_ports = 3;   // integer ports that never host an FMA (p5 / p6 / p10 class)
    int uop_width = 5;
    int fma_lat = 4;
    int load_lat = 5;
    int window = 97;     // scheduler entries
};

struct SuperoptCandidate {
    abi::GemmSchedule sched;
    double lb_cyc_per_k = 0;
    double sim_cyc_per_k = 0;
    double predicted_flop_per_cyc = 0;
    uint32_t uops_per_iter = 0;
    uint64_t code_bytes = 0;
    uint64_t hot_loop_bytes = 0;
    // live validation (only for the top-K)
    bool live = false;
    bool verified = false;          // certify_unit (IR-bound, allow_spill_frame) + ExecutableUnit::load
    bool hybrid_checked = false;    // verify_hybrid run (lazily, in measured-rank order, until one passes)
    bool hybrid_verified = false;
    bool numerics_ok = false;
    double max_rel_err = 0;         // max over checked K of |err| / (|alpha| sum|ab| + |beta c|) / gamma(K+2)
    double measured_cyc_per_k = 0;
    double measured_flop_per_cyc = 0;
    std::string selected_as;        // why it was picked for live validation
    std::string note;               // rejection reason, if any
};

struct SuperoptReport {
    PortModel model;
    uint64_t candidates_total = 0;
    uint64_t candidates_evaluated = 0;
    uint64_t candidates_pruned = 0;
    double best_sim_cyc_per_k = 0;
    double prune_factor = 1.12;
    size_t kc = 256;
    size_t live_k = 6;
    std::vector<SuperoptCandidate> top_candidates;  // the live-validated set
    int winner_index = -1;
    abi::GemmSchedule winner;
    CompiledKernel winner_kernel;
    VerificationCertificate winner_cert;
    double static_ms = 0, live_ms = 0;
};

namespace superopt_detail {

enum class UKind : uint8_t { Load, Fma, Alu };
struct SUop {
    UKind kind;
    int8_t dst;          // architectural register written (-1: none)
    int8_t src[3];       // architectural registers read (-1: none)
    bool is_fma = false;
};
// ymm0..15 = 0..15, rdx = 16 (A cursor), r8 = 17 (B cursor), rax = 18 (trip counter)
constexpr int8_t kRdx = 16, kR8 = 17, kRax = 18;

// Mirror of emit_gemm_micro_6x16_f32's unrolled loop body (one iteration = k_unroll k steps).
inline std::vector<SUop> loop_body(const abi::GemmSchedule& s) {
    std::vector<SUop> v;
    const unsigned U = s.k_unroll;
    auto acc = [](unsigned r, unsigned h) { return int8_t(4 + 2 * r + h); };
    auto breg = [&](unsigned r) { return int8_t(s.a_bcast_regs == 2 ? 2 + (r & 1u) : 2); };
    auto load = [&](int8_t dst, int8_t base) { v.push_back({UKind::Load, dst, {base, -1, -1}, false}); };
    for (unsigned u = 0; u < U; ++u) {
        if (u == 0 && s.prefetch_a_bytes) {
            load(-1, kRdx);
            if (24 * U > 64) load(-1, kRdx);
        }
        if (s.prefetch_b_bytes) load(-1, kR8);
        auto load_b = [&](unsigned h) { load(int8_t(h), kR8); };
        auto bcast = [&](unsigned r) { load(breg(r), kRdx); };
        auto fma = [&](unsigned r, unsigned h) { v.push_back({UKind::Fma, acc(r, h), {acc(r, h), breg(r), int8_t(h)}, true}); };
        if (s.hoist_b_loads) {
            load_b(0);
            load_b(1);
        }
        bool b0 = s.hoist_b_loads, b1 = s.hoist_b_loads;
        auto need = [&](unsigned h) {
            bool& l = h == 0 ? b0 : b1;
            if (!l) load_b(h);
            l = true;
        };
        if (s.issue_order == 1) {
            for (unsigned h = 0; h < 2; ++h) {
                for (unsigned r = 0; r < 6; ++r) {
                    bcast(r);
                    need(h);
                    fma(r, h);
                }
            }
        } else if (s.issue_order == 2 && s.a_bcast_regs == 2) {
            for (unsigned p = 0; p < 3; ++p) {
                bcast(2 * p);
                bcast(2 * p + 1);
                for (unsigned h = 0; h < 2; ++h) {
                    need(h);
                    fma(2 * p, h);
                    fma(2 * p + 1, h);
                }
            }
        } else {
            for (unsigned r = 0; r < 6; ++r) {
                bcast(r);
                for (unsigned h = 0; h < 2; ++h) {
                    need(h);
                    fma(r, h);
                }
            }
        }
    }
    v.push_back({UKind::Alu, kRdx, {kRdx, -1, -1}, false});  // add rdx, 24U
    v.push_back({UKind::Alu, kR8, {kR8, -1, -1}, false});    // add r8, 64U
    v.push_back({UKind::Alu, kRax, {kRax, -1, -1}, false});  // dec rax; jnz (macro-fused)
    return v;
}

struct LowerBound {
    double cyc_per_k = 0;
    uint32_t uops = 0;
};
inline LowerBound lower_bound(const abi::GemmSchedule& s, const PortModel& m) {
    const auto body = loop_body(s);
    double fma = 0, loads = 0;
    for (const auto& u : body) {
        fma += u.kind == UKind::Fma;
        loads += u.kind == UKind::Load;
    }
    const double U = s.k_unroll;
    const double crit = double(m.fma_lat) * U;  // each accumulator: U dependent FMAs per iteration
    LowerBound lb;
    lb.uops = uint32_t(body.size());
    lb.cyc_per_k = std::max({fma / m.fma_ports / U, loads / m.load_ports / U, double(body.size()) / m.uop_width / U, crit / U});
    return lb;
}

// Cycle-level model: returns steady-state cycles per k step over iterations 3..4.
inline double simulate(const abi::GemmSchedule& s, const PortModel& m) {
    const auto body = loop_body(s);
    constexpr int kIters = 4;
    const size_t n = body.size() * kIters;
    std::vector<int64_t> done(n, std::numeric_limits<int64_t>::max());  // cycle the result is ready
    std::vector<int32_t> dep(n * 3, -1);
    std::vector<bool> dispatched(n, false);
    int32_t last_writer[19];
    std::fill(std::begin(last_writer), std::end(last_writer), -1);
    for (size_t i = 0; i < n; ++i) {  // rename: true dependencies only (WAR / WAW are removed)
        const SUop& u = body[i % body.size()];
        for (int j = 0; j < 3; ++j) dep[i * 3 + size_t(j)] = u.src[j] >= 0 ? last_writer[u.src[j]] : -1;
        if (u.dst >= 0) last_writer[u.dst] = int32_t(i);
    }
    size_t alloc = 0;
    std::vector<size_t> window;
    window.reserve(size_t(m.window));
    int64_t cyc = 0;
    while ((alloc < n || !window.empty()) && cyc < 100000) {
        // allocate in program order
        for (int w = 0; w < m.uop_width && alloc < n && int(window.size()) < m.window; ++w) window.push_back(alloc++);
        // dispatch oldest-ready-first
        int fma_free = m.fma_ports, load_free = m.load_ports, alu_free = m.alu_ports;
        for (size_t wi = 0; wi < window.size();) {
            const size_t i = window[wi];
            bool ready = true;
            for (int j = 0; j < 3 && ready; ++j) {
                const int32_t d = dep[i * 3 + size_t(j)];
                ready = d < 0 || (dispatched[size_t(d)] && done[size_t(d)] <= cyc);
            }
            const SUop& u = body[i % body.size()];
            bool go = false;
            int lat = 1;
            if (ready) {
                if (u.kind == UKind::Fma && fma_free > 0) {
                    --fma_free;
                    go = true;
                    lat = m.fma_lat;
                } else if (u.kind == UKind::Load && load_free > 0) {
                    --load_free;
                    go = true;
                    lat = m.load_lat;
                } else if (u.kind == UKind::Alu && (alu_free > 0 || fma_free > 0)) {
                    (alu_free > 0 ? alu_free : fma_free)--;
                    go = true;
                }
            }
            if (go) {
                dispatched[i] = true;
                done[i] = cyc + lat;
                window.erase(window.begin() + std::ptrdiff_t(wi));
            } else {
                ++wi;
            }
        }
        ++cyc;
    }
    // Iteration completion time (in-order retirement: monotone over iterations).
    std::vector<int64_t> iter_end(kIters, 0);
    for (size_t i = 0; i < n; ++i) {
        const size_t it = i / body.size();
        if (dispatched[i]) iter_end[it] = std::max(iter_end[it], done[i]);
    }
    for (int it = 1; it < kIters; ++it) iter_end[size_t(it)] = std::max(iter_end[size_t(it)], iter_end[size_t(it - 1)]);
    return double(iter_end[kIters - 1] - iter_end[1]) / (2.0 * s.k_unroll);
}

inline std::vector<abi::GemmSchedule> enumerate_space() {
    std::vector<abi::GemmSchedule> out;
    for (uint8_t ku : {uint8_t(1), uint8_t(2), uint8_t(4)}) {
        for (uint8_t ab : {uint8_t(1), uint8_t(2)}) {
            for (uint8_t io : {uint8_t(0), uint8_t(1), uint8_t(2)}) {
                if (io == 2 && ab == 1) continue;  // degenerates to row-major
                for (bool hoist : {false, true}) {
                    for (uint16_t pb : {uint16_t(0), uint16_t(256), uint16_t(512)}) {
                        for (uint16_t pa : {uint16_t(0), uint16_t(192)}) {
                            abi::GemmSchedule s;
                            s.k_unroll = ku;
                            s.a_bcast_regs = ab;
                            s.issue_order = io;
                            s.hoist_b_loads = hoist;
                            s.prefetch_b_bytes = pb;
                            s.prefetch_a_bytes = pa;
                            out.push_back(s);
                        }
                    }
                }
            }
        }
    }
    return out;
}

inline bool same_sched(const abi::GemmSchedule& a, const abi::GemmSchedule& b) {
    return a.k_unroll == b.k_unroll && a.a_bcast_regs == b.a_bcast_regs && a.issue_order == b.issue_order &&
           a.hoist_b_loads == b.hoist_b_loads && a.prefetch_a_bytes == b.prefetch_a_bytes && a.prefetch_b_bytes == b.prefetch_b_bytes;
}

// Higham's gamma_k = k*u / (1 - k*u) for binary32 (u = 2^-24). It is a bound only for k*u < 1;
// outside that domain no finite bound exists, so the result is +infinity (never negative).
inline double gamma_f32(double k) {
    constexpr double u = 0x1.0p-24;
    if (!(k * u < 1.0)) return std::numeric_limits<double>::infinity();
    return k * u / (1.0 - k * u);
}

}  // namespace superopt_detail

inline std::string schedule_str(const abi::GemmSchedule& s) {
    return std::format("k_unroll={} a_bcast_regs={} issue_order={} hoist_b={} prefetch_a={} prefetch_b={}", s.k_unroll, s.a_bcast_regs,
                       s.issue_order, s.hoist_b_loads ? 1 : 0, s.prefetch_a_bytes, s.prefetch_b_bytes);
}

struct SuperoptOptions {
    size_t live_k = 6;
    size_t kc = 256;
    size_t samples = 1500;     // timed calls per candidate (block-interleaved, 50 rounds)
    size_t calls_per_sample = 8;
    const CycleTimer* timer = nullptr;
};

// gemm_ir must be the parsed examples/gemm_micro_6x16_f32.jots: every live candidate is bound to it
// (certify_unit) and to its 3-tier hybrid obligations (verify_hybrid) before it may run.
inline std::expected<SuperoptReport, std::string> superopt_gemm_micro(const SiliconPhysicsProfile& prof, const UnitIR& gemm_ir,
                                                                      const SuperoptOptions& opt = {}) {
    using namespace superopt_detail;
    if (opt.kc == 0 || opt.kc > ffi_detail::kGemmMaxK) {
        return std::unexpected(std::format("superopt: kc must be in [1, {}] (got {})", ffi_detail::kGemmMaxK, opt.kc));
    }
    if (opt.calls_per_sample == 0) return std::unexpected(std::string("superopt: calls_per_sample must be > 0"));
    if (opt.samples == 0) return std::unexpected(std::string("superopt: samples must be > 0"));
    SuperoptReport R;
    R.kc = opt.kc;
    R.live_k = opt.live_k;
    R.model.fma_ports = std::max(1, prof.inferred_fma_ports);
    R.model.fma_lat = std::max(1, int(std::lround(prof.fma_latency_cyc > 0 ? prof.fma_latency_cyc : 4.0)));
    const auto t0 = std::chrono::steady_clock::now();

    // ---------------- static branch-and-bound ----------------------------------------------------
    const auto space = enumerate_space();
    R.candidates_total = space.size();
    struct Node {
        abi::GemmSchedule s;
        LowerBound lb;
    };
    std::vector<Node> nodes;
    for (const auto& s : space) nodes.push_back({s, lower_bound(s, R.model)});
    std::stable_sort(nodes.begin(), nodes.end(), [](const Node& a, const Node& b) { return a.lb.cyc_per_k < b.lb.cyc_per_k; });
    std::vector<SuperoptCandidate> evaluated;
    double best = std::numeric_limits<double>::infinity();
    for (const Node& nd : nodes) {
        if (nd.lb.cyc_per_k > best * R.prune_factor) {
            ++R.candidates_pruned;
            continue;
        }
        SuperoptCandidate c;
        c.sched = nd.s;
        c.lb_cyc_per_k = nd.lb.cyc_per_k;
        c.uops_per_iter = nd.lb.uops;
        c.sim_cyc_per_k = std::max(simulate(nd.s, R.model), nd.lb.cyc_per_k);
        c.predicted_flop_per_cyc = 192.0 / c.sim_cyc_per_k;
        c.sched.predicted_cyc_per_k = c.sim_cyc_per_k;
        c.sched.predicted_flop_per_cyc = c.predicted_flop_per_cyc;
        const CompiledKernel k = emit_gemm_micro_6x16_f32(c.sched, 64);
        c.code_bytes = k.code.size();
        c.hot_loop_bytes = k.hot_loop_bytes;
        best = std::min(best, c.sim_cyc_per_k);
        evaluated.push_back(c);
        ++R.candidates_evaluated;
    }
    R.best_sim_cyc_per_k = best;
    // Rank: simulated cycles / k, then fewer uops per k step, then smaller hot loop.
    std::stable_sort(evaluated.begin(), evaluated.end(), [](const SuperoptCandidate& a, const SuperoptCandidate& b) {
        if (a.sim_cyc_per_k != b.sim_cyc_per_k) return a.sim_cyc_per_k < b.sim_cyc_per_k;
        const double ua = double(a.uops_per_iter) / a.sched.k_unroll, ub = double(b.uops_per_iter) / b.sched.k_unroll;
        if (ua != ub) return ua < ub;
        return a.hot_loop_bytes < b.hot_loop_bytes;
    });

    // ---------------- diverse top-K selection --------------------------------------------------
    std::vector<SuperoptCandidate> pick;
    auto add = [&](const SuperoptCandidate* c, std::string why) {
        if (!c || pick.size() >= opt.live_k) return;
        for (auto& p : pick) {
            if (same_sched(p.sched, c->sched)) return;
        }
        SuperoptCandidate x = *c;
        x.selected_as = std::move(why);
        pick.push_back(std::move(x));
    };
    auto best_where = [&](auto pred) -> const SuperoptCandidate* {
        for (const auto& c : evaluated) {
            if (pred(c.sched)) return &c;
        }
        return nullptr;
    };
    if (!evaluated.empty()) add(&evaluated.front(), "top_overall");
    for (uint8_t io = 0; io < 3; ++io) add(best_where([&](const abi::GemmSchedule& s) { return s.issue_order == io; }), std::format("best_issue_order_{}", io));
    for (uint8_t ku : {uint8_t(1), uint8_t(2), uint8_t(4)}) {
        add(best_where([&](const abi::GemmSchedule& s) { return s.k_unroll == ku; }), std::format("best_k_unroll_{}", ku));
    }
    const abi::GemmSchedule dflt{};
    add(best_where([&](const abi::GemmSchedule& s) { return same_sched(s, dflt); }), "shipped_default");
    for (const auto& c : evaluated) add(&c, "rank_fill");
    R.static_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // ---------------- live silicon validation ----------------------------------------------------
    const auto t1 = std::chrono::steady_clock::now();
    std::optional<CycleTimer> own_timer;
    if (!opt.timer) own_timer.emplace();
    const CycleTimer& T = opt.timer ? *opt.timer : *own_timer;
    const double core_per_tsc = (prof.core_ghz > 0 ? prof.core_ghz : T.tsc_ghz()) / T.tsc_ghz();

    constexpr size_t kMaxK = 259;
    const size_t kc = opt.kc;
    const size_t panel_k = std::max(kc, kMaxK);
    struct Buffers {
        float* a = nullptr;
        float* b = nullptr;
        float* c = nullptr;
        float* c0 = nullptr;
        ~Buffers() {
            plat::aligned_free(a);
            plat::aligned_free(b);
            plat::aligned_free(c);
            plat::aligned_free(c0);
        }
    } buf;
    buf.a = static_cast<float*>(plat::aligned_malloc(6 * panel_k * 4, 64));
    buf.b = static_cast<float*>(plat::aligned_malloc(16 * panel_k * 4, 64));
    buf.c = static_cast<float*>(plat::aligned_malloc(6 * 16 * 4, 64));
    buf.c0 = static_cast<float*>(plat::aligned_malloc(6 * 16 * 4, 64));
    if (!buf.a || !buf.b || !buf.c || !buf.c0) return std::unexpected(std::string("superopt: buffer allocation failed"));
    uint64_t rng = 0x243F6A8885A308D3ull;
    auto rnd = [&] {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return float(double(rng >> 40) * 0x1.0p-24 * 2.0 - 1.0);
    };
    for (size_t i = 0; i < 6 * panel_k; ++i) buf.a[i] = rnd();
    for (size_t i = 0; i < 16 * panel_k; ++i) buf.b[i] = rnd();
    for (size_t i = 0; i < 96; ++i) buf.c0[i] = rnd();

    std::vector<ExecutableUnit> units(pick.size());
    std::vector<CompiledKernel> kernels(pick.size());
    std::vector<VerificationCertificate> certs(pick.size());
    for (size_t ci = 0; ci < pick.size(); ++ci) {
        SuperoptCandidate& c = pick[ci];
        c.live = true;
        kernels[ci] = emit_gemm_micro_6x16_f32(c.sched, 64);
        kernels[ci].unit_name = "gemm_micro_6x16_f32";
        kernels[ci].template_name = std::string(templates::kGemmMicroTemplate);
        certs[ci] = certify_unit(gemm_ir, kernels[ci].code);
        if (!certs[ci].verified || !certs[ci].uses_spill_frame) {
            c.note = certs[ci].diagnostics.empty() ? "certify_unit: not a spill-frame unit"
                                                   : "certify_unit: " + certs[ci].diagnostics.front().code;
            continue;
        }
        auto u = ExecutableUnit::load(kernels[ci].code, certs[ci], abi::KernelAbi::GemmMicro6x16F32, 32);
        if (!u) {
            c.note = "load: " + u.error();
            continue;
        }
        units[ci] = std::move(*u);
        c.verified = true;

        // numerics: every K of the set, beta == 0 (NaN-poisoned C) and beta == 0.5
        double worst = 0;
        bool ok = true;
        for (size_t K : {size_t(1), size_t(2), size_t(3), size_t(4), size_t(5), size_t(7), size_t(8), size_t(33), size_t(256), size_t(259)}) {
            for (int pass = 0; pass < 2; ++pass) {
                const float alpha = pass == 0 ? 1.0f : 0.75f;
                const float beta = pass == 0 ? 0.0f : 0.5f;
                for (size_t i = 0; i < 96; ++i) buf.c[i] = pass == 0 ? std::numeric_limits<float>::quiet_NaN() : buf.c0[i];
                alignas(64) abi::GemmMicroCtx ctx{};
                ctx.A_panel = buf.a;
                ctx.B_panel = buf.b;
                ctx.C_tile = buf.c;
                ctx.K = K;
                ctx.ldc_bytes = 64;
                ctx.alpha = alpha;
                ctx.beta = beta;
                ctx.flags = beta == 0.0f ? 1u : 0u;
                if (!ffi_call_gemm_micro_6x16_f32(units[ci], ctx)) {
                    ok = false;
                    break;
                }
                const double g = gamma_f32(double(K + 2));
                for (size_t r = 0; r < 6; ++r) {
                    for (size_t col = 0; col < 16; ++col) {
                        double s = 0, sa = 0;
                        for (size_t k = 0; k < K; ++k) {
                            const double p = double(buf.a[6 * k + r]) * double(buf.b[16 * k + col]);
                            s += p;
                            sa += std::abs(p);
                        }
                        const double cin = pass == 0 ? 0.0 : double(buf.c0[r * 16 + col]);
                        const double ref = double(alpha) * s + double(beta) * cin;
                        const double scale = std::abs(double(alpha)) * sa + std::abs(double(beta) * cin);
                        const double err = std::abs(double(buf.c[r * 16 + col]) - ref);
                        if (!(err <= g * scale * (1 + 1e-9) + 1e-300)) ok = false;  // NaN fails too
                        if (scale > 0) worst = std::max(worst, err / scale);
                    }
                }
            }
        }
        c.numerics_ok = ok;
        c.max_rel_err = worst;
        if (!ok) c.note = "numerics outside gamma_f32(K + 2)";
    }

    // timing: block-interleaved over every verified + numerically valid candidate
    std::vector<size_t> live;
    std::vector<std::function<void()>> fns;
    for (size_t ci = 0; ci < pick.size(); ++ci) {
        if (!pick[ci].verified || !pick[ci].numerics_ok) continue;
        live.push_back(ci);
        const ExecutableUnit* u = &units[ci];
        float* a = buf.a;
        float* bb = buf.b;
        float* cc = buf.c;
        const size_t reps = opt.calls_per_sample;
        fns.push_back([u, a, bb, cc, kc, reps] {
            alignas(64) abi::GemmMicroCtx ctx{};
            ctx.A_panel = a;
            ctx.B_panel = bb;
            ctx.C_tile = cc;
            ctx.K = kc;
            ctx.ldc_bytes = 64;
            ctx.alpha = 1.0f;
            ctx.beta = 0.0f;
            ctx.flags = 1;
            for (size_t r = 0; r < reps; ++r) (void)ffi_call_gemm_micro_6x16_f32(*u, ctx);
        });
    }
    if (live.empty()) return std::unexpected(std::string("superopt: no candidate survived verification + numerics"));
    const auto st = T.measure_interleaved(fns, opt.samples, 20, 100.0);
    if (st.size() != live.size()) return std::unexpected(std::string("superopt: timing returned no statistics"));
    for (size_t j = 0; j < live.size(); ++j) {
        if (st[j].samples == 0) {
            return std::unexpected(std::format("superopt: candidate {} produced no timing samples ({} migrated)", live[j], st[j].migrated));
        }
    }
    for (size_t j = 0; j < live.size(); ++j) {
        SuperoptCandidate& c = pick[live[j]];
        const double core_cyc = std::max(st[j].median, 1.0) * core_per_tsc / double(opt.calls_per_sample);
        c.measured_cyc_per_k = core_cyc / double(kc);
        c.measured_flop_per_cyc = 192.0 * double(kc) / core_cyc;
    }
    // Winner: fastest measured candidate that also passes the 3-tier hybrid verifier.
    std::stable_sort(live.begin(), live.end(),
                     [&](size_t a, size_t b) { return pick[a].measured_flop_per_cyc > pick[b].measured_flop_per_cyc; });
    for (size_t ci : live) {
        SuperoptCandidate& c = pick[ci];
        const HybridVerifyReport h = verify_hybrid(gemm_ir, kernels[ci].code, certs[ci]);
        c.hybrid_checked = true;
        c.hybrid_verified = h.verified;
        if (h.verified) {
            R.winner_index = int(ci);
            break;
        }
        std::string why = "verify_hybrid REJECTED";
        for (const TierReport* t : {&h.tier1, &h.tier2, &h.tier3}) {
            if (!t->diagnostics.empty()) {
                why += ": " + t->diagnostics.front().code;
                break;
            }
        }
        c.note = why;
    }
    if (R.winner_index < 0) return std::unexpected(std::string("superopt: no measured candidate passed the 3-tier hybrid verifier"));
    const size_t w = size_t(R.winner_index);
    R.winner = pick[w].sched;
    R.winner_kernel = std::move(kernels[w]);
    R.winner_cert = certs[w];
    R.top_candidates = std::move(pick);
    R.live_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    return R;
}

}  // namespace jot
