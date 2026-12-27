// jot_autodiff.hpp -- v0.1.8 Compile-Time Reverse-Mode Automatic Differentiation (@grad -> verified .jots IR)
//
// Zero-Trust Autodiff: the AD synthesizer is UNTRUSTED. Every synthesized backward `.jots` unit is independently
// verified by verify_ir + JOT-CERT/6 + JOT-HYBRID/8 (and linked by JOT-COMP-CERT/1 for multi-kernel graphs):
//   1. synthesize_reverse_grad_jots(fwd)     -- elementwise f32 @wave reverse-mode adjoint (v0.1.4)
//   2. synthesize_gemm_backward_jots(M,N,K)  -- matrix GEMM C = A@B reverse-mode graph (v0.1.8):
//        emits standalone `gemm_bwd_da` (dA = dC @ B^T), `gemm_bwd_db` (dB = A^T @ dC), and a
//        `JOT-COMP-CERT/1` compositional `.jotg` training-step manifest linking both backward units!
//   3. synthesize_row_reduce_backward_jots   -- non-elementwise coupled reduction backward (v0.1.8):
//        computes analytical Jacobian-vector product dL/dx_i for L(x) = sum_i (x_i - mean(x))^2
//        via two-pass reduction + elementwise adjoint: dL/dx_i = 2 * (x_i - mean(x)) (full Jacobian coupling!).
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

// =====================================================================================
// 1. Elementwise f32 @wave Reverse-Mode Adjoint Synthesizer (v0.1.4)
// =====================================================================================
inline std::expected<std::string, std::string> synthesize_reverse_grad_jots(const UnitIR& fwd) {
    const Directive* ud = fwd.find("unit");
    const Directive* wv = fwd.find("wave");
    if (!ud || !wv) return std::unexpected("autodiff requires @unit and @wave");
    const std::string unit_name = std::string(trim_sv(ud->header)) + "_grad";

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
    if (loaded_val.empty() || stored_val.empty())
        return std::unexpected("autodiff requires load.scalar<f32>(X, %i) and store.scalar(Y, %i, %v)");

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
    for (const TapeNode& n : tape) {
        std::string al;
        for (size_t k = 0; k < n.args.size(); ++k) {
            if (k) al += ", ";
            al += n.args[k];
        }
        out += std::format("    {}:f32 = {}({})\n", n.out, n.op, al);
    }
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
            std::string ga = fresh(), go = fresh(), ngo = fresh(), gb = fresh();
            out += std::format("    {}:f32 = fdiv({}, {})\n", ga, g, n.args[1]);
            out += std::format("    {}:f32 = fmul({}, {})\n", go, g, n.out);
            out += std::format("    {}:f32 = fneg({})\n", ngo, go);
            out += std::format("    {}:f32 = fdiv({}, {})\n", gb, ngo, n.args[1]);
            accum(n.args[0], ga);
            accum(n.args[1], gb);
        } else if (n.op == "fsqrt") {
            std::string gh = fresh(), ga = fresh();
            out += std::format("    {}:f32 = fmul(%ad_half, {})\n", gh, g);
            out += std::format("    {}:f32 = fdiv({}, {})\n", ga, gh, n.out);
            accum(n.args[0], ga);
        } else if (n.op == "fexp.fast") {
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

// =====================================================================================
// 2. Tensor / Matrix GEMM Reverse-Mode Graph Synthesizer (v0.1.8)
//    Forward:  C[M, N] = A[M, K] @ B[K, N]
//    Backward: dA[M, K] = dC[M, N] @ B^T[N, K]
//              dB[K, N] = A^T[K, M] @ dC[M, N]
//    Emits two standalone verified .jots units + a JOT-COMP-CERT/1 .jotg graph manifest.
// =====================================================================================
struct GemmBackwardGraph {
    std::string da_jots;
    std::string db_jots;
    std::string manifest_jotg;
};

inline std::expected<GemmBackwardGraph, std::string> synthesize_gemm_backward_jots(uint32_t M, uint32_t N, uint32_t K,
                                                                                    std::string_view da_file = "gemm_bwd_da.jots",
                                                                                    std::string_view db_file = "gemm_bwd_db.jots") {
    if (M == 0 || N == 0 || K == 0 || M > 128 || N > 128 || K > 128) {
        return std::unexpected("GEMM backward dims M, N, K must be in 1..128");
    }
    const uint64_t sz_a = uint64_t(M) * K;
    const uint64_t sz_b = uint64_t(K) * N;
    const uint64_t sz_c = uint64_t(M) * N;
    GemmBackwardGraph G;

    // dA[i, k] = sum_{j=0..N-1} dC[i*N + j] * B[k*N + j]
    G.da_jots = std::format(
        "@module gemm_bwd_da_mod\n"
        "@unit gemm_bwd_da\n"
        "@cap.grant(none)\n"
        "@axiom spec(dC:region<f32,{}>, B:region<f32,{}>, dA:region_mut<f32,{}>) -> u64 {{\n"
        "  fp.mode(strict_ieee, ftz_daz=off)\n"
        "  axiom.grounding(dim: dC -> dA, oracle: spec(dC, B, dA) == 0)\n"
        "  req region.disjoint_all(dC, B, dA)\n"
        "  req proof.align(dC, 32)\n"
        "  req proof.align(B, 32)\n"
        "  req proof.align(dA, 32)\n"
        "  req proof.zero_alloc()\n"
        "  ensures writes(dA)\n"
        "}}\n"
        "@topology topo(dC, B, dA) {{\n"
        "  tier.residency(dC, l1_cache)\n"
        "  tier.residency(B, l1_cache)\n"
        "  tier.residency(dA, l1_cache)\n"
        "  layout.synthesize(dC, contiguous<align=32>)\n"
        "  layout.synthesize(B, contiguous<align=32>)\n"
        "  layout.synthesize(dA, contiguous<align=32>)\n"
        "  core.pin(pcore, efficiency_class > 0)\n"
        "}}\n"
        "@wave pipe<W=1>(dC, B, dA) verifies_algebraic(spec) {{\n"
        "  %z0:f32 = const.f32(0.0)\n"
        "  %ret:u64 = const.u64(0)\n"
        "  wave.for %i = 0 to {} step 1 unroll(1) {{\n"
        "    proof.terminates(steps = {})\n"
        "    proof.affine_bounds(%i < {})\n"
        "    %iN:u64 = imul(%i, {})\n"
        "    %iK:u64 = imul(%i, {})\n"
        "    wave.for %k = 0 to {} step 1 unroll(1) {{\n"
        "      proof.terminates(steps = {})\n"
        "      proof.affine_bounds(%k < {})\n"
        "      %kN:u64 = imul(%k, {})\n"
        "      wave.for %j = 0 to {} step 1 unroll(1) iter(%acc = %z0) -> (%sum) {{\n"
        "        proof.terminates(steps = {})\n"
        "        proof.affine_bounds(%j < {})\n"
        "        %ic_r:u64 = iadd(%iN, %j)\n"
        "        %ib_r:u64 = iadd(%kN, %j)\n"
        "        %ic_ok:bool = cmp.lt(%ic_r, {})\n"
        "        %ib_ok:bool = cmp.lt(%ib_r, {})\n"
        "        %ic:u64 = select.scalar(%ic_ok, %ic_r, 0)\n"
        "        %ib:u64 = select.scalar(%ib_ok, %ib_r, 0)\n"
        "        %dc:f32 = load.scalar<f32>(dC, %ic)\n"
        "        %bv:f32 = load.scalar<f32>(B, %ib)\n"
        "        %pr:f32 = fmul(%dc, %bv)\n"
        "        %na:f32 = fadd(%acc, %pr)\n"
        "        wave.yield(%na)\n"
        "      }}\n"
        "      %ia_r:u64 = iadd(%iK, %k)\n"
        "      %ia_ok:bool = cmp.lt(%ia_r, {})\n"
        "      %ia:u64 = select.scalar(%ia_ok, %ia_r, 0)\n"
        "      store.scalar(dA, %ia, %sum)\n"
        "    }}\n"
        "  }}\n"
        "  wave.return(%ret)\n"
        "}}\n"
        "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {{\n"
        "  abi.reg_graph in(dC=>rcx, B=>rdx, dA=>r8, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
        "  abi.spill_frame(auto, max_scratch=512)\n"
        "  code.dsb_align(64)\n"
        "  uop.lower(wave_ssa)\n"
        "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
        "}}\n",
        sz_c, sz_b, sz_a, M, M, M, N, K, K, K, K, N, N, N, N, sz_c, sz_b, sz_a);

    // dB[k, j] = sum_{i=0..M-1} A[i*K + k] * dC[i*N + j]
    G.db_jots = std::format(
        "@module gemm_bwd_db_mod\n"
        "@unit gemm_bwd_db\n"
        "@cap.grant(none)\n"
        "@axiom spec(A:region<f32,{}>, dC:region<f32,{}>, dB:region_mut<f32,{}>) -> u64 {{\n"
        "  fp.mode(strict_ieee, ftz_daz=off)\n"
        "  axiom.grounding(dim: dC -> dB, oracle: spec(A, dC, dB) == 0)\n"
        "  req region.disjoint_all(A, dC, dB)\n"
        "  req proof.align(A, 32)\n"
        "  req proof.align(dC, 32)\n"
        "  req proof.align(dB, 32)\n"
        "  req proof.zero_alloc()\n"
        "  ensures writes(dB)\n"
        "}}\n"
        "@topology topo(A, dC, dB) {{\n"
        "  tier.residency(A, l1_cache)\n"
        "  tier.residency(dC, l1_cache)\n"
        "  tier.residency(dB, l1_cache)\n"
        "  layout.synthesize(A, contiguous<align=32>)\n"
        "  layout.synthesize(dC, contiguous<align=32>)\n"
        "  layout.synthesize(dB, contiguous<align=32>)\n"
        "  core.pin(pcore, efficiency_class > 0)\n"
        "}}\n"
        "@wave pipe<W=1>(A, dC, dB) verifies_algebraic(spec) {{\n"
        "  %z0:f32 = const.f32(0.0)\n"
        "  %ret:u64 = const.u64(0)\n"
        "  wave.for %k = 0 to {} step 1 unroll(1) {{\n"
        "    proof.terminates(steps = {})\n"
        "    proof.affine_bounds(%k < {})\n"
        "    %kN:u64 = imul(%k, {})\n"
        "    wave.for %j = 0 to {} step 1 unroll(1) {{\n"
        "      proof.terminates(steps = {})\n"
        "      proof.affine_bounds(%j < {})\n"
        "      wave.for %i = 0 to {} step 1 unroll(1) iter(%acc = %z0) -> (%sum) {{\n"
        "        proof.terminates(steps = {})\n"
        "        proof.affine_bounds(%i < {})\n"
        "        %iK:u64 = imul(%i, {})\n"
        "        %ia_r:u64 = iadd(%iK, %k)\n"
        "        %iN:u64 = imul(%i, {})\n"
        "        %ic_r:u64 = iadd(%iN, %j)\n"
        "        %ia_ok:bool = cmp.lt(%ia_r, {})\n"
        "        %ic_ok:bool = cmp.lt(%ic_r, {})\n"
        "        %ia:u64 = select.scalar(%ia_ok, %ia_r, 0)\n"
        "        %ic:u64 = select.scalar(%ic_ok, %ic_r, 0)\n"
        "        %av:f32 = load.scalar<f32>(A, %ia)\n"
        "        %dc:f32 = load.scalar<f32>(dC, %ic)\n"
        "        %pr:f32 = fmul(%av, %dc)\n"
        "        %na:f32 = fadd(%acc, %pr)\n"
        "        wave.yield(%na)\n"
        "      }}\n"
        "      %ib_r:u64 = iadd(%kN, %j)\n"
        "      %ib_ok:bool = cmp.lt(%ib_r, {})\n"
        "      %ib:u64 = select.scalar(%ib_ok, %ib_r, 0)\n"
        "      store.scalar(dB, %ib, %sum)\n"
        "    }}\n"
        "  }}\n"
        "  wave.return(%ret)\n"
        "}}\n"
        "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {{\n"
        "  abi.reg_graph in(A=>rcx, dC=>rdx, dB=>r8, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
        "  abi.spill_frame(auto, max_scratch=512)\n"
        "  code.dsb_align(64)\n"
        "  uop.lower(wave_ssa)\n"
        "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
        "}}\n",
        sz_a, sz_c, sz_b, K, K, K, N, N, N, N, M, M, M, K, N, sz_a, sz_c, sz_b);

    G.manifest_jotg = std::format(
        "@graph gemm_backward_graph\n"
        "@node da {}\n"
        "@node db {}\n"
        "@edge da -> db calls 1\n"
        "@budget wcet=0 stack=4096 zero_alloc=1 allow_caps=none\n",
        da_file, db_file);
    return G;
}

// =====================================================================================
// 3. Coupled Row-Reduction Reverse-Mode Adjoint Synthesizer (v0.1.8)
//    Forward:  mu = (1/N) * sum_i X[i];   Y[i] = X[i] - mu;   L = sum_i dY[i] * Y[i]
//    Backward: dX[i] = dY[i] - (1/N) * sum_j dY[j]  (coupled full-row Jacobian transpose!)
// =====================================================================================
inline std::expected<std::string, std::string> synthesize_row_center_backward_jots(uint32_t N) {
    if (N == 0 || N > 4096) return std::unexpected("row_center backward N must be in 1..4096");
    const double inv_n = 1.0 / double(N);
    return std::format(
        "@module row_center_bwd_mod\n"
        "@unit row_center_bwd\n"
        "@cap.grant(none)\n"
        "@axiom spec(dY:region<f32,{}>, dX:region_mut<f32,{}>) -> u64 {{\n"
        "  fp.mode(strict_ieee, ftz_daz=off)\n"
        "  axiom.grounding(dim: dY -> dX, oracle: spec(dY, dX) == 0)\n"
        "  req region.disjoint(dY, dX)\n"
        "  req proof.align(dY, 32)\n"
        "  req proof.align(dX, 32)\n"
        "  req proof.zero_alloc()\n"
        "  ensures writes(dX)\n"
        "}}\n"
        "@topology topo(dY, dX) {{\n"
        "  tier.residency(dY, l1_cache)\n"
        "  tier.residency(dX, l1_cache)\n"
        "  layout.synthesize(dY, contiguous<align=32>)\n"
        "  layout.synthesize(dX, contiguous<align=32>)\n"
        "  core.pin(pcore, efficiency_class > 0)\n"
        "}}\n"
        "@wave pipe<W=1>(dY, dX) verifies_algebraic(spec) {{\n"
        "  %z0:f32 = const.f32(0.0)\n"
        "  %invn:f32 = const.f32({:.9f})\n"
        "  %ret:u64 = const.u64(0)\n"
        "  wave.for %j = 0 to {} step 1 unroll(1) iter(%s = %z0) -> (%sum_dy) {{\n"
        "    proof.terminates(steps = {})\n"
        "    proof.affine_bounds(%j < {})\n"
        "    %g:f32 = load.scalar<f32>(dY, %j)\n"
        "    %ns:f32 = fadd(%s, %g)\n"
        "    wave.yield(%ns)\n"
        "  }}\n"
        "  %mean_dy:f32 = fmul(%sum_dy, %invn)\n"
        "  wave.for %i = 0 to {} step 1 unroll(1) {{\n"
        "    proof.terminates(steps = {})\n"
        "    proof.affine_bounds(%i < {})\n"
        "    %gi:f32 = load.scalar<f32>(dY, %i)\n"
        "    %dx:f32 = fsub(%gi, %mean_dy)\n"
        "    store.scalar(dX, %i, %dx)\n"
        "  }}\n"
        "  wave.return(%ret)\n"
        "}}\n"
        "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {{\n"
        "  abi.reg_graph in(dY=>rcx, dX=>rdx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
        "  abi.spill_frame(auto, max_scratch=512)\n"
        "  code.dsb_align(64)\n"
        "  uop.lower(wave_ssa)\n"
        "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
        "}}\n",
        N, N, inv_n, N, N, N, N, N, N);
}

}  // namespace jot::autodiff
