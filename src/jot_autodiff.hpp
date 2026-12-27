// jot_autodiff.hpp -- v0.1.4 Compile-Time Reverse-Mode Automatic Differentiation (@grad -> verified .jots IR)
//
// Zero-Trust Autodiff: the AD synthesizer is UNTRUSTED. It parses a pure elementwise f32 @wave kernel
// `(N:u64, X:region<f32,N>, Y:region_mut<f32,N>)` containing a single `wave.for %i = 0 to N step 1` over straight-line
// differentiable SSA ops (`fadd`, `fsub`, `fmul`, `fdiv`, `fsqrt`, `fneg`, `fmax`, `fmin`, `fexp.fast`, `const.f32`,
// `load.scalar<f32>`, `store.scalar`), and emits a complete standalone reverse-mode adjoint `.jots` unit
// `(N:u64, X:region<f32,N>, dY:region<f32,N>, dX:region_mut<f32,N>) -> u64` that computes analytical dL/dX = dY * dY/dX.
// The synthesized adjoint unit is then independently verified by verify_ir + JOT-CERT/6 + JOT-HYBRID/8!
#pragma once

#include "jot_ir.hpp"

#include <expected>
#include <format>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace jot::autodiff {

struct TapeNode {
    std::string out;
    std::string op;
    std::vector<std::string> args;
};

inline std::string_view trim_sv(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

inline std::expected<std::string, std::string> synthesize_reverse_grad_jots(const UnitIR& fwd) {
    const Directive* ud = fwd.find("unit");
    const Directive* wv = fwd.find("wave");
    if (!ud || !wv) return std::unexpected("autodiff requires @unit and @wave");
    const std::string unit_name = std::string(trim_sv(ud->header)) + "_grad";

    // Locate the primary `wave.for %i = 0 to N step 1` body
    const Stmt* loop = nullptr;
    for (const Stmt& s : wv->body) {
        if (s.head.starts_with("wave.for ") && s.has_block) {
            loop = &s;
            break;
        }
    }
    if (!loop) return std::unexpected("autodiff expects a wave.for loop in @wave");

    std::vector<TapeNode> tape;
    std::string stored_val;
    std::string loaded_val;
    for (const Stmt& st : loop->body) {
        std::string_view h = trim_sv(st.head);
        if (h.starts_with("proof.") || h.empty()) continue;
        if (h.starts_with("store.scalar(")) {
            size_t lp = h.find('('), rp = h.rfind(')');
            if (lp == std::string_view::npos || rp <= lp) return std::unexpected("bad store.scalar");
            std::string_view inner = h.substr(lp + 1, rp - lp - 1);
            size_t c1 = inner.find(','), c2 = inner.rfind(',');
            if (c1 == std::string_view::npos || c2 == c1) return std::unexpected("bad store.scalar args");
            stored_val = std::string(trim_sv(inner.substr(c2 + 1)));
            continue;
        }
        size_t eq = h.find('=');
        if (eq == std::string_view::npos) return std::unexpected("autodiff unsupported stmt: " + std::string(h));
        std::string_view lhs = trim_sv(h.substr(0, eq));
        std::string_view rhs = trim_sv(h.substr(eq + 1));
        size_t col = lhs.find(':');
        if (col == std::string_view::npos) return std::unexpected("autodiff untyped lhs");
        std::string out_name(trim_sv(lhs.substr(0, col)));
        size_t lp = rhs.find('('), rp = rhs.rfind(')');
        if (lp == std::string_view::npos || rp <= lp) return std::unexpected("autodiff bad rhs");
        std::string op(trim_sv(rhs.substr(0, lp)));
        std::string_view a_sv = rhs.substr(lp + 1, rp - lp - 1);
        std::vector<std::string> args;
        size_t pos = 0;
        while (pos <= a_sv.size()) {
            size_t cm = a_sv.find(',', pos);
            if (cm == std::string_view::npos) cm = a_sv.size();
            auto tok = trim_sv(a_sv.substr(pos, cm - pos));
            if (!tok.empty()) args.emplace_back(tok);
            pos = cm + 1;
        }
        if (op == "load.scalar<f32>") loaded_val = out_name;
        tape.push_back({std::move(out_name), std::move(op), std::move(args)});
    }
    if (loaded_val.empty() || stored_val.empty()) return std::unexpected("autodiff requires load.scalar<f32>(X, %i) and store.scalar(Y, %i, %v)");

    // Emit canonical .jots reverse-mode adjoint unit
    std::string out;
    out += std::format("@module {}_mod\n", unit_name);
    out += std::format("@unit {}\n", unit_name);
    out += "@cap.grant(none)\n";
    out += "@axiom spec(N:u64, X:region<f32,N>, dY:region<f32,N>, dX:region_mut<f32,N>) -> u64 {\n";
    out += "  fp.mode(strict_ieee, ftz_daz=off)\n";
    out += "  axiom.grounding(dim: X -> dX, oracle: spec(0,X,dY,dX) == 0)\n";
    out += "  req region.disjoint_all(X, dY, dX)\n";
    out += "  req proof.align(X, 32)\n";
    out += "  req proof.align(dY, 32)\n";
    out += "  req proof.align(dX, 32)\n";
    out += "  req proof.size(N <= 65536)\n";
    out += "  req proof.zero_alloc()\n";
    out += "  ensures writes(dX)\n";
    out += "}\n";
    out += "@topology topo(N, X, dY, dX) {\n";
    out += "  tier.residency(X, l2_stream)\n";
    out += "  tier.residency(dY, l2_stream)\n";
    out += "  tier.residency(dX, l2_stream)\n";
    out += "  layout.synthesize(X, contiguous<align=32>)\n";
    out += "  layout.synthesize(dY, contiguous<align=32>)\n";
    out += "  layout.synthesize(dX, contiguous<align=32>)\n";
    out += "  core.pin(pcore, efficiency_class > 0)\n";
    out += "}\n";
    out += "@wave pipe<W=1>(N, X, dY, dX) verifies_algebraic(spec) {\n";
    out += "  %ad_zero:f32 = const.f32(0.0)\n";
    out += "  %ad_half:f32 = const.f32(0.5)\n";
    out += "  %ad_ret:u64 = const.u64(0)\n";
    out += "  wave.for %i = 0 to N step 1 unroll(1) {\n";
    out += "    proof.terminates(steps = N)\n";
    out += "    proof.affine_bounds(%i < N)\n";
    // Forward replay pass
    for (const TapeNode& n : tape) {
        std::string al;
        for (size_t k = 0; k < n.args.size(); ++k) {
            if (k) al += ", ";
            al += n.args[k];
        }
        out += std::format("    {}:f32 = {}({})\n", n.out, n.op, al);
    }
    // Reverse adjoint pass: map each SSA name to its accumulated adjoint SSA name
    out += "    %ad_dy:f32 = load.scalar<f32>(dY, %i)\n";
    std::map<std::string, std::string> adj;
    adj[stored_val] = "%ad_dy";
    uint32_t tmp_id = 0;
    auto fresh = [&]() { return std::format("%ad_t{}", tmp_id++); };
    auto accum = [&](const std::string& var, const std::string& contrib) {
        if (!adj.contains(var)) {
            adj[var] = contrib;
        } else {
            std::string sum = fresh();
            out += std::format("    {}:f32 = fadd({}, {})\n", sum, adj[var], contrib);
            adj[var] = sum;
        }
    };

    for (size_t idx = tape.size(); idx-- > 0;) {
        const TapeNode& n = tape[idx];
        auto it = adj.find(n.out);
        if (it == adj.end()) continue;
        const std::string g = it->second;
        if (n.op == "const.f32" || n.op == "load.scalar<f32>") {
            continue;
        } else if (n.op == "fadd") {
            accum(n.args[0], g);
            accum(n.args[1], g);
        } else if (n.op == "fsub") {
            accum(n.args[0], g);
            std::string ng = fresh();
            out += std::format("    {}:f32 = fneg({})\n", ng, g);
            accum(n.args[1], ng);
        } else if (n.op == "fneg") {
            std::string ng = fresh();
            out += std::format("    {}:f32 = fneg({})\n", ng, g);
            accum(n.args[0], ng);
        } else if (n.op == "fmul") {
            std::string ga = fresh(), gb = fresh();
            out += std::format("    {}:f32 = fmul({}, {})\n", ga, g, n.args[1]);
            out += std::format("    {}:f32 = fmul({}, {})\n", gb, g, n.args[0]);
            accum(n.args[0], ga);
            accum(n.args[1], gb);
        } else if (n.op == "fdiv") {
            // d(a/b)/da = g / b;  d(a/b)/db = -(g * (a/b)) / b = -(g * out) / b
            std::string ga = fresh(), go = fresh(), ngo = fresh(), gb = fresh();
            out += std::format("    {}:f32 = fdiv({}, {})\n", ga, g, n.args[1]);
            out += std::format("    {}:f32 = fmul({}, {})\n", go, g, n.out);
            out += std::format("    {}:f32 = fneg({})\n", ngo, go);
            out += std::format("    {}:f32 = fdiv({}, {})\n", gb, ngo, n.args[1]);
            accum(n.args[0], ga);
            accum(n.args[1], gb);
        } else if (n.op == "fsqrt") {
            // d(sqrt(a))/da = 0.5 * g / out
            std::string gh = fresh(), ga = fresh();
            out += std::format("    {}:f32 = fmul(%ad_half, {})\n", gh, g);
            out += std::format("    {}:f32 = fdiv({}, {})\n", ga, gh, n.out);
            accum(n.args[0], ga);
        } else if (n.op == "fexp.fast") {
            // d(exp(a))/da = g * exp(a) = g * out
            std::string ga = fresh();
            out += std::format("    {}:f32 = fmul({}, {})\n", ga, g, n.out);
            accum(n.args[0], ga);
        } else if (n.op == "fmax" || n.op == "fmin") {
            std::string cmp = fresh(), ga = fresh(), gb = fresh();
            out += std::format("    {}:bool = {}({}, {})\n", cmp, n.op == "fmax" ? "cmp.gt" : "cmp.lt", n.args[0], n.args[1]);
            out += std::format("    {}:f32 = select.scalar({}, {}, %ad_zero)\n", ga, cmp, g);
            out += std::format("    {}:f32 = select.scalar({}, %ad_zero, {})\n", gb, cmp, g);
            accum(n.args[0], ga);
            accum(n.args[1], gb);
        } else {
            return std::unexpected("autodiff unsupported op: " + n.op);
        }
    }
    const std::string final_dx = adj.contains(loaded_val) ? adj[loaded_val] : "%ad_zero";
    out += std::format("    store.scalar(dX, %i, {})\n", final_dx);
    out += "  }\n";
    out += "  wave.return(%ad_ret)\n";
    out += "}\n";
    out += "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n";
    out += "  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n";
    out += "  abi.spill_frame(auto, max_scratch=512)\n";
    out += "  code.dsb_align(64)\n";
    out += "  uop.lower(wave_ssa)\n";
    out += "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n";
    out += "}\n";
    return out;
}

}  // namespace jot::autodiff
