// jot_wave_superopt.hpp -- v0.1.7 AI-Driven Proof-Carrying @wave Superoptimizer (namespace jot::waveopt)
//
// Removable Optimization by Construction:
//   The entire e-graph / algebraic / schedule re-synthesizer below is UNTRUSTED. It explores aggressive L1..L3
//   rewrites (constant folding, algebraic identities, power-of-2 strength reductions, local CSE, copy propagation,
//   dead SSA elimination, FMA contraction, loop unrolling, and cache/DSB schedule mutations) while pinning
//   L0 @axiom via `comp::compute_axiom_digest`.
//
//   NO candidate is ever promoted unless it independently passes all four zero-trust gates:
//     1. Exact L0 contract preservation: compute_axiom_digest(cand) == compute_axiom_digest(base)
//     2. Static IR contract & bounds verification: verify_ir(cand)
//     3. Minimal TCB machine-code certification: JOT-CERT/6 (certify_unit)
//     4. 3-tier hybrid machine-code verification: JOT-HYBRID/8 (verify_hybrid)
//   Plus, for pure benchmarkable signatures, live W^X differential equivalence + interleaved host timing.
#pragma once

#include "jot_compositional.hpp"
#include "jot_hybrid_verify.hpp"
#include "jot_ir.hpp"
#include "jot_runtime_win64.hpp"
#include "jot_tcb.hpp"
#include "jot_wave_compiler.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace jot::waveopt {

inline constexpr std::string_view kSuperoptSchema = "JOT-SUPEROPT/1";

enum class SabotageKind : uint8_t {
    None = 0,
    AxiomMutation,
    UnsoundFmaStrictIeee,
    DropBoundsProof,
    WrongAlgebraicRewrite,
};

struct OptConfig {
    uint32_t max_iters = 6;
    uint64_t bench_n = 1024;
    uint32_t bench_rounds = 40;
    bool allow_unroll = true;
    bool allow_fma = true;
    bool run_live_bench = true;
    SabotageKind sabotage = SabotageKind::None;
};

struct OptCandidate {
    std::string name;
    std::string passes;
    UnitIR ir;
    std::string canonical_text;
    Digest axiom_digest{};
    Digest ir_merkle_root{};
    uint32_t wave_stmts = 0;
    uint32_t code_bytes = 0;
    uint32_t inst_count = 0;
    bool axiom_ok = false;
    bool ir_ok = false;
    bool tcb_ok = false;
    bool hybrid_ok = false;
    bool diff_checked = false;
    bool diff_ok = false;
    bool verified = false;
    double max_abs_diff = 0.0;
    double measured_ns = 0.0;
    double verify_ms = 0.0;
    std::string reject_code;
    std::string reject_msg;
    std::vector<uint8_t> code;
    VerificationCertificate cert;
};

struct SuperoptResult {
    std::string schema = std::string(kSuperoptSchema);
    std::string unit;
    Digest base_axiom_digest{};
    bool ok = false;
    int baseline_index = 0;
    int winner_index = 0;
    uint32_t candidates_generated = 0;
    uint32_t candidates_verified = 0;
    uint32_t candidates_rejected = 0;
    double speedup = 1.0;
    double total_ms = 0.0;
    std::vector<OptCandidate> candidates;
    std::string error;
};

namespace detail {

inline std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.remove_suffix(1);
    return s;
}

inline std::vector<std::string> split_args(std::string_view s) {
    std::vector<std::string> out;
    size_t pos = 0;
    int depth = 0;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i < s.size()) {
            const char c = s[i];
            if (c == '(' || c == '<' || c == '[') ++depth;
            else if (c == ')' || c == '>' || c == ']') --depth;
            else if (c == ',' && depth == 0) {
                auto tok = trim(s.substr(pos, i - pos));
                if (!tok.empty()) out.emplace_back(tok);
                pos = i + 1;
            }
        } else {
            auto tok = trim(s.substr(pos, i - pos));
            if (!tok.empty()) out.emplace_back(tok);
        }
    }
    return out;
}

inline std::string join_args(const std::vector<std::string>& args) {
    std::string s;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i) s += ", ";
        s += args[i];
    }
    return s;
}

struct ParsedSsa {
    std::string name;  // "%foo"
    std::string type;  // "u64", "f32", ...
    std::string op;    // "iadd", "fmul", ...
    std::vector<std::string> args;
};

inline std::optional<ParsedSsa> parse_ssa(std::string_view head) {
    head = trim(head);
    if (!head.starts_with('%')) return std::nullopt;
    const size_t eq = head.find('=');
    if (eq == std::string_view::npos) return std::nullopt;
    const std::string_view lhs = trim(head.substr(0, eq));
    const std::string_view rhs = trim(head.substr(eq + 1));
    const size_t col = lhs.find(':');
    if (col == std::string_view::npos) return std::nullopt;
    const size_t lp = rhs.find('(');
    const size_t rp = rhs.rfind(')');
    if (lp == std::string_view::npos || rp == std::string_view::npos || rp <= lp || rp + 1 != rhs.size()) return std::nullopt;
    ParsedSsa p;
    p.name = std::string(trim(lhs.substr(0, col)));
    p.type = std::string(trim(lhs.substr(col + 1)));
    p.op = std::string(trim(rhs.substr(0, lp)));
    p.args = split_args(rhs.substr(lp + 1, rp - lp - 1));
    if (p.name.empty() || p.type.empty() || p.op.empty()) return std::nullopt;
    return p;
}

inline std::string format_ssa(const ParsedSsa& p) {
    return std::format("{}:{} = {}({})", p.name, p.type, p.op, join_args(p.args));
}

inline bool is_pure_op(std::string_view op) {
    if (op.starts_with("const.")) return true;
    if (op.starts_with("cast.")) return true;
    if (op.starts_with("bit.")) return true;
    if (op.starts_with("cmp.")) return true;
    static constexpr std::string_view kPure[] = {
        "iadd", "isub", "imul", "ineg", "imin", "imax", "udiv.checked", "urem.checked", "sdiv.checked", "srem.checked",
        "fadd", "fsub", "fmul", "fdiv", "ffma", "fsqrt", "fneg", "fabs", "fmin", "fmax", "select.scalar",
        "vec.splat", "vec.add", "vec.sub", "vec.mul", "vec.fma", "vec.div", "vec.sqrt", "vec.min", "vec.max",
    };
    for (std::string_view k : kPure) {
        if (op == k) return true;
    }
    return false;
}

inline bool is_commutative_op(std::string_view op) {
    return op == "iadd" || op == "imul" || op == "bit.and" || op == "bit.or" || op == "bit.xor" || op == "fadd" || op == "fmul" ||
           op == "fmin" || op == "fmax" || op == "imin" || op == "imax";
}

inline std::optional<uint64_t> parse_u64_lit(std::string_view s) {
    s = trim(s);
    if (s.empty() || s.front() == '%' || s.front() == '-') return std::nullopt;
    uint64_t v = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || ptr != s.data() + s.size()) return std::nullopt;
    return v;
}

inline std::optional<double> parse_fp_lit(std::string_view s) {
    s = trim(s);
    if (s.empty() || s.front() == '%') return std::nullopt;
    std::string tmp(s);
    char* end = nullptr;
    const double v = std::strtod(tmp.c_str(), &end);
    if (!end || end != tmp.c_str() + tmp.size() || !std::isfinite(v)) return std::nullopt;
    return v;
}

inline bool is_pow2(uint64_t v, unsigned& shift_out) {
    if (v < 2 || (v & (v - 1)) != 0) return false;
    shift_out = static_cast<unsigned>(std::countr_zero(v));
    return shift_out >= 1 && shift_out <= 62;
}

inline std::string fmt_fp(double v) {
    if (v == 0.0) return "0.0";
    std::string s = std::format("{:.8g}", v);
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) s += ".0";
    return s;
}

// Replace exact SSA token occurrences (`%name` not followed by ident char).
inline std::string replace_ssa_token(std::string_view text, std::string_view from, std::string_view to) {
    if (from.empty() || from == to) return std::string(text);
    auto is_id = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    };
    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        const size_t p = text.find(from, i);
        if (p == std::string_view::npos) {
            out.append(text.substr(i));
            break;
        }
        const bool left_ok = (p == 0 || !is_id(text[p - 1]));
        const size_t end = p + from.size();
        const bool right_ok = (end == text.size() || !is_id(text[end]));
        if (left_ok && right_ok) {
            out.append(text.substr(i, p - i));
            out.append(to);
            i = end;
        } else {
            out.append(text.substr(i, p - i + 1));
            i = p + 1;
        }
    }
    return out;
}

inline void substitute_in_stmts(std::vector<Stmt>& stmts, size_t start_idx, std::string_view from, std::string_view to) {
    auto walk = [&](auto&& self, std::vector<Stmt>& list, size_t begin) -> void {
        for (size_t i = begin; i < list.size(); ++i) {
            list[i].head = replace_ssa_token(list[i].head, from, to);
            if (list[i].has_block) self(self, list[i].body, 0);
        }
    };
    walk(walk, stmts, start_idx);
}

inline void count_ssa_uses(const std::vector<Stmt>& stmts, std::unordered_map<std::string, uint32_t>& uses) {
    auto scan_text = [&](std::string_view s) {
        auto is_id = [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        };
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] != '%') continue;
            size_t j = i + 1;
            while (j < s.size() && is_id(s[j])) ++j;
            if (j > i + 1) ++uses[std::string(s.substr(i, j - i))];
            i = j - 1;
        }
    };
    auto walk = [&](auto&& self, const std::vector<Stmt>& list) -> void {
        for (const Stmt& st : list) {
            std::string_view h = trim(st.head);
            if (auto p = parse_ssa(h); p && !st.has_block) {
                const size_t eq = h.find('=');
                scan_text(h.substr(eq + 1));
            } else {
                scan_text(h);
            }
            if (st.has_block) self(self, st.body);
        }
    };
    walk(walk, stmts);
}

inline bool is_bounded_reassoc(const UnitIR& ir) {
    const Directive* ax = ir.find("axiom");
    if (!ax) return false;
    for (const Stmt& s : ax->body) {
        if (s.head.find("fp.mode(") != std::string::npos && s.head.find("bounded_reassoc") != std::string::npos) return true;
    }
    return false;
}

inline uint32_t count_wave_stmts(const UnitIR& ir) {
    uint32_t n = 0;
    auto walk = [&](auto&& self, const std::vector<Stmt>& list) -> void {
        for (const Stmt& s : list) {
            ++n;
            if (s.has_block) self(self, s.body);
        }
    };
    for (const Directive& d : ir.directives) {
        if (d.name == "wave" || d.name == "fn") walk(walk, d.body);
    }
    return n;
}

// Single pass of e-graph algebraic + constant-folding + strength-reduction + local CSE on a statement list.
inline bool optimize_block(std::vector<Stmt>& stmts, bool allow_const_fold, bool allow_alg_ident, bool allow_cse, bool allow_fma,
                           bool fp_reassoc, std::unordered_map<std::string, uint64_t> u64_consts = {},
                           std::unordered_map<std::string, double> fp_consts = {}) {
    bool changed = false;
    std::unordered_map<std::string, std::string> cse_table;
    std::unordered_map<std::string, std::pair<std::string, std::string>> fmul_def;  // %t -> (a, b)

    auto get_u64 = [&](const std::string& arg) -> std::optional<uint64_t> {
        if (auto lit = parse_u64_lit(arg)) return lit;
        if (auto it = u64_consts.find(arg); it != u64_consts.end()) return it->second;
        return std::nullopt;
    };
    auto get_fp = [&](const std::string& arg) -> std::optional<double> {
        if (auto lit = parse_fp_lit(arg)) return lit;
        if (auto it = fp_consts.find(arg); it != fp_consts.end()) return it->second;
        return std::nullopt;
    };

    for (size_t i = 0; i < stmts.size(); ++i) {
        if (stmts[i].has_block) {
            if (optimize_block(stmts[i].body, allow_const_fold, allow_alg_ident, allow_cse, allow_fma, fp_reassoc, u64_consts, fp_consts))
                changed = true;
            continue;
        }
        auto p = parse_ssa(stmts[i].head);
        if (!p) continue;

        // Track constants
        if (p->op == "const.u64" && p->args.size() == 1) {
            if (auto v = parse_u64_lit(p->args[0])) u64_consts[p->name] = *v;
        } else if ((p->op == "const.f32" || p->op == "const.f64") && p->args.size() == 1) {
            if (auto v = parse_fp_lit(p->args[0])) fp_consts[p->name] = *v;
        }

        // 1. Constant folding
        if (allow_const_fold && p->type == "u64" && p->args.size() == 2) {
            const auto a = get_u64(p->args[0]);
            const auto b = get_u64(p->args[1]);
            if (a && b) {
                std::optional<uint64_t> folded;
                if (p->op == "iadd") folded = *a + *b;
                else if (p->op == "isub") folded = *a - *b;
                else if (p->op == "imul") folded = *a * *b;
                else if (p->op == "bit.and") folded = *a & *b;
                else if (p->op == "bit.or") folded = *a | *b;
                else if (p->op == "bit.xor") folded = *a ^ *b;
                else if (p->op == "bit.shl" && *b < 64) folded = *a << *b;
                else if (p->op == "bit.shr" && *b < 64) folded = *a >> *b;
                if (folded) {
                    p->op = "const.u64";
                    p->args = {std::to_string(*folded)};
                    stmts[i].head = format_ssa(*p);
                    u64_consts[p->name] = *folded;
                    changed = true;
                }
            }
        }
        if (allow_const_fold && (p->type == "f32" || p->type == "f64") && p->args.size() == 2) {
            const auto a = get_fp(p->args[0]);
            const auto b = get_fp(p->args[1]);
            if (a && b) {
                std::optional<double> folded;
                if (p->op == "fadd") folded = *a + *b;
                else if (p->op == "fsub") folded = *a - *b;
                else if (p->op == "fmul") folded = *a * *b;
                if (folded && std::isfinite(*folded)) {
                    p->op = (p->type == "f32") ? "const.f32" : "const.f64";
                    p->args = {fmt_fp(*folded)};
                    stmts[i].head = format_ssa(*p);
                    fp_consts[p->name] = *folded;
                    changed = true;
                }
            }
        }

        // 2. Algebraic identities & power-of-2 strength reduction
        std::optional<std::string> copy_of;
        if (allow_alg_ident && p->type == "u64") {
            if (p->op == "iadd" && p->args.size() == 2) {
                const auto a = get_u64(p->args[0]), b = get_u64(p->args[1]);
                if (b && *b == 0) copy_of = p->args[0];
                else if (a && *a == 0) copy_of = p->args[1];
            } else if (p->op == "isub" && p->args.size() == 2) {
                const auto b = get_u64(p->args[1]);
                if (b && *b == 0) copy_of = p->args[0];
                else if (p->args[0] == p->args[1]) {
                    p->op = "const.u64";
                    p->args = {"0"};
                    stmts[i].head = format_ssa(*p);
                    u64_consts[p->name] = 0;
                    changed = true;
                }
            } else if (p->op == "imul" && p->args.size() == 2) {
                const auto a = get_u64(p->args[0]), b = get_u64(p->args[1]);
                unsigned sh = 0;
                if ((a && *a == 0) || (b && *b == 0)) {
                    p->op = "const.u64";
                    p->args = {"0"};
                    stmts[i].head = format_ssa(*p);
                    u64_consts[p->name] = 0;
                    changed = true;
                } else if (b && *b == 1) {
                    copy_of = p->args[0];
                } else if (a && *a == 1) {
                    copy_of = p->args[1];
                } else if (b && is_pow2(*b, sh)) {
                    p->op = "bit.shl";
                    p->args = {p->args[0], std::to_string(sh)};
                    stmts[i].head = format_ssa(*p);
                    changed = true;
                } else if (a && is_pow2(*a, sh)) {
                    p->op = "bit.shl";
                    p->args = {p->args[1], std::to_string(sh)};
                    stmts[i].head = format_ssa(*p);
                    changed = true;
                }
            } else if (p->op == "udiv.checked" && p->args.size() == 3) {
                const auto b = get_u64(p->args[1]);
                unsigned sh = 0;
                if (b && *b == 1) {
                    copy_of = p->args[0];
                } else if (b && is_pow2(*b, sh)) {
                    p->op = "bit.shr";
                    p->args = {p->args[0], std::to_string(sh)};
                    stmts[i].head = format_ssa(*p);
                    changed = true;
                }
            } else if (p->op == "urem.checked" && p->args.size() == 3) {
                const auto b = get_u64(p->args[1]);
                unsigned sh = 0;
                if (b && is_pow2(*b, sh)) {
                    p->op = "bit.and";
                    p->args = {p->args[0], std::to_string((*b) - 1)};
                    stmts[i].head = format_ssa(*p);
                    changed = true;
                }
            } else if ((p->op == "bit.or" || p->op == "bit.xor") && p->args.size() == 2) {
                const auto a = get_u64(p->args[0]), b = get_u64(p->args[1]);
                if (b && *b == 0) copy_of = p->args[0];
                else if (a && *a == 0) copy_of = p->args[1];
                else if (p->args[0] == p->args[1]) {
                    if (p->op == "bit.or") copy_of = p->args[0];
                    else {
                        p->op = "const.u64";
                        p->args = {"0"};
                        stmts[i].head = format_ssa(*p);
                        u64_consts[p->name] = 0;
                        changed = true;
                    }
                }
            } else if (p->op == "bit.and" && p->args.size() == 2 && p->args[0] == p->args[1]) {
                copy_of = p->args[0];
            } else if ((p->op == "bit.shl" || p->op == "bit.shr") && p->args.size() == 2) {
                const auto b = get_u64(p->args[1]);
                if (b && *b == 0) copy_of = p->args[0];
            }
        }
        if (allow_alg_ident && fp_reassoc && (p->type == "f32" || p->type == "f64") && p->args.size() == 2) {
            const auto a = get_fp(p->args[0]), b = get_fp(p->args[1]);
            if (p->op == "fmul") {
                if (b && *b == 1.0) copy_of = p->args[0];
                else if (a && *a == 1.0) copy_of = p->args[1];
            } else if (p->op == "fadd") {
                if (b && *b == 0.0) copy_of = p->args[0];
                else if (a && *a == 0.0) copy_of = p->args[1];
            } else if (p->op == "fsub") {
                if (b && *b == 0.0) copy_of = p->args[0];
            }
        }

        // 3. FMA contraction: fmul(a, b) + fadd(t, c) -> ffma(a, b, c)
        if (allow_fma && (p->type == "f32" || p->type == "f64") && p->args.size() == 2) {
            if (p->op == "fmul") {
                fmul_def[p->name] = {p->args[0], p->args[1]};
            } else if (p->op == "fadd") {
                if (auto it = fmul_def.find(p->args[0]); it != fmul_def.end()) {
                    p->op = "ffma";
                    p->args = {it->second.first, it->second.second, p->args[1]};
                    stmts[i].head = format_ssa(*p);
                    changed = true;
                } else if (auto it2 = fmul_def.find(p->args[1]); it2 != fmul_def.end()) {
                    p->op = "ffma";
                    p->args = {it2->second.first, it2->second.second, p->args[0]};
                    stmts[i].head = format_ssa(*p);
                    changed = true;
                }
            }
        }

        // 4. Local CSE (for pure SSA ops)
        if (!copy_of && allow_cse && is_pure_op(p->op)) {
            std::vector<std::string> key_args = p->args;
            if (is_commutative_op(p->op) && key_args.size() == 2 && key_args[1] < key_args[0]) std::swap(key_args[0], key_args[1]);
            const std::string key = p->type + "|" + p->op + "|" + join_args(key_args);
            if (auto it = cse_table.find(key); it != cse_table.end()) {
                copy_of = it->second;
            } else {
                cse_table[key] = p->name;
            }
        }

        if (copy_of && copy_of->starts_with('%')) {
            substitute_in_stmts(stmts, i + 1, p->name, *copy_of);
            changed = true;
        }
    }
    return changed;
}

inline bool run_dce(std::vector<Stmt>& root_stmts) {
    bool any = false;
    for (;;) {
        std::unordered_map<std::string, uint32_t> uses;
        count_ssa_uses(root_stmts, uses);
        bool removed = false;
        auto sweep = [&](auto&& self, std::vector<Stmt>& list) -> void {
            for (size_t i = 0; i < list.size();) {
                if (list[i].has_block) {
                    self(self, list[i].body);
                    ++i;
                    continue;
                }
                auto p = parse_ssa(list[i].head);
                if (p && is_pure_op(p->op) && uses[p->name] == 0) {
                    list.erase(list.begin() + std::ptrdiff_t(i));
                    removed = true;
                    any = true;
                } else {
                    ++i;
                }
            }
        };
        sweep(sweep, root_stmts);
        if (!removed) break;
    }
    return any;
}

inline UnitIR apply_egraph_passes(const UnitIR& base, uint32_t max_iters, bool const_fold, bool alg_ident, bool cse_dce, bool fma) {
    UnitIR ir = base;
    const bool fp_reassoc = is_bounded_reassoc(ir);
    for (Directive& d : ir.directives) {
        if (d.name != "wave" && d.name != "fn") continue;
        for (uint32_t iter = 0; iter < max_iters; ++iter) {
            bool ch = optimize_block(d.body, const_fold, alg_ident, cse_dce, fma, fp_reassoc);
            if (cse_dce && run_dce(d.body)) ch = true;
            if (!ch) break;
        }
    }
    return ir;
}

inline UnitIR apply_unroll_mutation(const UnitIR& base, uint32_t unroll_factor) {
    UnitIR ir = base;
    auto walk = [&](auto&& self, std::vector<Stmt>& list) -> void {
        for (Stmt& s : list) {
            if (s.has_block) {
                if (s.head.starts_with("wave.for ") && s.head.find("unroll(1)") != std::string::npos &&
                    s.head.find("iter(") == std::string::npos) {
                    const size_t pos = s.head.find("unroll(1)");
                    s.head.replace(pos, 9, std::format("unroll({})", unroll_factor));
                }
                self(self, s.body);
            }
        }
    };
    for (Directive& d : ir.directives) {
        if (d.name == "wave" || d.name == "fn") walk(walk, d.body);
    }
    return ir;
}

inline UnitIR apply_residency_mutation(const UnitIR& base, std::string_view tier) {
    UnitIR ir = base;
    for (Directive& d : ir.directives) {
        if (d.name != "topology") continue;
        for (Stmt& s : d.body) {
            if (s.head.starts_with("tier.residency(")) {
                if (auto p = s.head.find("l2_stream"); p != std::string::npos) s.head.replace(p, 9, tier);
                else if (auto p2 = s.head.find("l1_cache"); p2 != std::string::npos) s.head.replace(p2, 8, tier);
            }
        }
    }
    return ir;
}

inline UnitIR apply_sabotage(const UnitIR& base, SabotageKind kind) {
    UnitIR ir = base;
    if (kind == SabotageKind::AxiomMutation) {
        for (Directive& d : ir.directives) {
            if (d.name == "axiom") {
                d.body.push_back(Stmt{"req proof.size(N <= 999999)", false, {}});
                break;
            }
        }
    } else if (kind == SabotageKind::UnsoundFmaStrictIeee) {
        for (Directive& d : ir.directives) {
            if (d.name != "wave" && d.name != "fn") continue;
            optimize_block(d.body, false, false, false, true, false);
            run_dce(d.body);
        }
    } else if (kind == SabotageKind::DropBoundsProof) {
        auto drop = [&](auto&& self, std::vector<Stmt>& list) -> void {
            for (size_t i = 0; i < list.size();) {
                if (list[i].head.starts_with("proof.affine_bounds(") || list[i].head.starts_with("proof.bounds(")) {
                    list.erase(list.begin() + std::ptrdiff_t(i));
                } else {
                    if (list[i].has_block) self(self, list[i].body);
                    ++i;
                }
            }
        };
        for (Directive& d : ir.directives) {
            if (d.name == "wave" || d.name == "fn") drop(drop, d.body);
        }
    } else if (kind == SabotageKind::WrongAlgebraicRewrite) {
        bool mutated = false;
        auto corrupt = [&](auto&& self, std::vector<Stmt>& list, bool floats_only) -> void {
            for (Stmt& s : list) {
                if (mutated) return;
                if (s.has_block) {
                    self(self, s.body, floats_only);
                    continue;
                }
                if (auto p = parse_ssa(s.head); p && p->args.size() == 1) {
                    if (floats_only && (p->op == "const.f32" || p->op == "const.f64")) {
                        if (auto v = parse_fp_lit(p->args[0]); v && *v != 0.0) {
                            p->args[0] = fmt_fp(*v + 0.5);
                            s.head = format_ssa(*p);
                            mutated = true;
                            return;
                        }
                    } else if (!floats_only && p->op == "const.u64") {
                        if (auto v = parse_u64_lit(p->args[0]); v && *v > 0 && *v < 1000) {
                            p->args[0] = std::to_string(*v + 1);
                            s.head = format_ssa(*p);
                            mutated = true;
                            return;
                        }
                    }
                }
            }
        };
        for (Directive& d : ir.directives) {
            if (d.name == "wave") corrupt(corrupt, d.body, true);
        }
        if (!mutated) {
            for (Directive& d : ir.directives) {
                if (d.name == "wave") corrupt(corrupt, d.body, false);
            }
        }
    }
    return ir;
}

// v0.4.9 (L-3): Proof-carrying Loop-Invariant Code Motion (LICM).
// Hoists pure SSA definitions inside `wave.for` / `wave.while` bodies whose `%var` operands are
// not defined anywhere inside the loop (and not loop iter/index variables) to immediately before the loop.
inline bool is_pure_hoistable_op(std::string_view op) {
    return op == "const.u64" || op == "const.i64" || op == "const.u32" || op == "const.i32" || op == "const.f32" || op == "const.f64" ||
           op == "iadd" || op == "isub" || op == "imul" || op == "bit.and" || op == "bit.or" || op == "bit.xor" || op == "bit.shl" ||
           op == "bit.shr" || op == "fadd" || op == "fsub" || op == "fmul" || op.starts_with("cast.");
}

inline void collect_loop_defs(const Stmt& loop_stmt, std::unordered_set<std::string>& defs) {
    // Extract `%var` tokens from loop header (induction var + iter vars)
    const std::string_view h = loop_stmt.head;
    for (size_t i = 0; i < h.size(); ++i) {
        if (h[i] == '%') {
            size_t j = i + 1;
            while (j < h.size() && (std::isalnum(static_cast<unsigned char>(h[j])) || h[j] == '_')) ++j;
            if (j > i + 1) defs.emplace(h.substr(i, j - i));
            i = j;
        }
    }
    auto walk = [&](auto&& self, const std::vector<Stmt>& body) -> void {
        for (const Stmt& s : body) {
            if (auto p = parse_ssa(s.head)) defs.insert(p->name);
            if (s.has_block) self(self, s.body);
        }
    };
    walk(walk, loop_stmt.body);
}

inline void licm_stmt_list(std::vector<Stmt>& list) {
    for (size_t i = 0; i < list.size(); ++i) {
        if (!list[i].has_block) continue;
        licm_stmt_list(list[i].body);
        const bool is_loop = list[i].head.starts_with("wave.for ") || list[i].head.starts_with("wave.while");
        if (!is_loop) continue;
        std::unordered_set<std::string> loop_defs;
        collect_loop_defs(list[i], loop_defs);
        std::vector<Stmt> hoisted;
        bool progress = true;
        while (progress) {
            progress = false;
            std::vector<Stmt> next_body;
            next_body.reserve(list[i].body.size());
            for (size_t bi = 0; bi < list[i].body.size(); ++bi) {
                const Stmt& bs = list[i].body[bi];
                if (!bs.has_block) {
                    if (auto p = parse_ssa(bs.head); p && is_pure_hoistable_op(p->op)) {
                        bool invariant = true;
                        for (const std::string& a : p->args) {
                            if (a.starts_with('%') && loop_defs.contains(a)) {
                                invariant = false;
                                break;
                            }
                        }
                        if (invariant) {
                            loop_defs.erase(p->name);
                            hoisted.push_back(bs);
                            progress = true;
                            continue;
                        }
                    }
                }
                next_body.push_back(bs);
            }
            list[i].body = std::move(next_body);
        }
        if (!hoisted.empty()) {
            const size_t n = hoisted.size();
            list.insert(list.begin() + std::ptrdiff_t(i), std::make_move_iterator(hoisted.begin()),
                        std::make_move_iterator(hoisted.end()));
            i += n;
        }
    }
}

inline UnitIR apply_licm_pass(const UnitIR& base) {
    UnitIR ir = base;
    for (Directive& d : ir.directives) {
        if (d.name == "wave" || d.name == "fn") licm_stmt_list(d.body);
    }
    return ir;
}

// =====================================================================================
// Zero-Trust 4-Stage Certification Gate
// =====================================================================================
inline void certify_candidate(OptCandidate& c, const Digest& base_axiom_digest) {
    const auto t0 = std::chrono::steady_clock::now();
    c.canonical_text = format_jots(c.ir);
    // Re-parse canonical text so the verifier audits the exact serialized .jots output
    auto reparsed = parse_jots(c.canonical_text);
    if (!reparsed) {
        c.reject_code = "opt.parse_failed";
        c.reject_msg = reparsed.error().message;
        c.verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }
    c.ir = std::move(*reparsed);
    c.wave_stmts = count_wave_stmts(c.ir);
    c.axiom_digest = comp::compute_axiom_digest(c.ir);
    c.ir_merkle_root = merkle_root(c.ir);

    // Gate 1: Cryptographic L0 contract pinning
    if (c.axiom_digest != base_axiom_digest) {
        c.reject_code = "opt.axiom_drift";
        c.reject_msg = "L0 @axiom / @cap.grant digest changed during L1..L3 re-synthesis";
        c.verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }
    c.axiom_ok = true;

    // Gate 2: Static IR contract & bounds verification
    const IrCheckResult irc = verify_ir(c.ir);
    if (!irc.ok) {
        c.reject_code = "opt.ir_rejected";
        c.reject_msg = irc.diagnostics.empty() ? "verify_ir failed" : irc.diagnostics.front().code + ": " + irc.diagnostics.front().message;
        c.verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }
    c.ir_ok = true;

    // Gate 3: Untrusted compilation + independent Minimal TCB (JOT-CERT/6)
    auto cu = compile_wave_unit(c.ir);
    if (!cu) {
        c.reject_code = "opt.compile_failed";
        c.reject_msg = cu.error();
        c.verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }
    c.cert = certify_unit(c.ir, cu->kernel.code, cu->fn_spans);
    if (!c.cert.verified) {
        c.reject_code = "opt.tcb_rejected";
        c.reject_msg =
            c.cert.diagnostics.empty() ? "JOT-CERT/6 failed" : c.cert.diagnostics.front().code + ": " + c.cert.diagnostics.front().message;
        c.verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }
    c.tcb_ok = true;
    c.code = std::move(cu->kernel.code);
    c.code_bytes = uint32_t(c.code.size());
    c.inst_count = uint32_t(c.cert.inst_count);

    // Gate 4: 3-tier Hybrid Machine-Code Verifier (JOT-HYBRID/8)
    const HybridVerifyReport hv = verify_hybrid(c.ir, c.code, c.cert);
    if (!hv.verified) {
        c.reject_code = "opt.hybrid_rejected";
        auto first_diag = [](const TierReport& t) -> std::string {
            return t.diagnostics.empty() ? std::string{} : t.diagnostics.front().code + ": " + t.diagnostics.front().message;
        };
        c.reject_msg = first_diag(hv.tier1);
        if (c.reject_msg.empty()) c.reject_msg = first_diag(hv.tier2);
        if (c.reject_msg.empty()) c.reject_msg = first_diag(hv.tier3);
        if (c.reject_msg.empty()) c.reject_msg = "JOT-HYBRID/8 rejected";
        c.verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }
    c.hybrid_ok = true;
    c.verified = true;
    c.verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// =====================================================================================
// Live Silicon W^X Differential Equivalence & Interleaved Microbenchmark
// =====================================================================================
struct AlignedBuf {
    std::vector<uint8_t> raw;
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    void alloc(size_t n) {
        bytes = n;
        raw.assign(n + 128, 0);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(raw.data());
        const uintptr_t aligned = (addr + 63u) & ~uintptr_t(63u);
        ptr = reinterpret_cast<uint8_t*>(aligned);
    }
};

inline bool elem_byte_size(std::string_view ty, size_t& out) {
    if (ty == "u8" || ty == "i8") { out = 1; return true; }
    if (ty == "u16" || ty == "i16") { out = 2; return true; }
    if (ty == "u32" || ty == "i32" || ty == "f32") { out = 4; return true; }
    if (ty == "u64" || ty == "i64" || ty == "f64") { out = 8; return true; }
    return false;
}

inline void run_live_bench_and_diff(std::vector<OptCandidate>& cands, int base_idx, const OptConfig& cfg) {
    if (base_idx < 0 || size_t(base_idx) >= cands.size() || !cands[size_t(base_idx)].verified) return;
    const OptCandidate& base = cands[size_t(base_idx)];
    const IrCheckResult base_irc = verify_ir(base.ir);
    if (!base_irc.ok) return;
    const IrContract& ct = base_irc.contract;
    // Live bench only for pure (@cap.grant(none)) wave-generic kernels with at least one parameter
    if (base.cert.granted_caps != kCapNone || ct.params.empty() || ct.params.size() > 8) return;

    // Determine effective N (respecting req proof.size(N <= max))
    uint64_t N = cfg.bench_n;
    if (N < 64) N = 64;
    if (N > 4096) N = 4096;
    if (const Directive* ax = base.ir.find("axiom")) {
        for (const Stmt& s : ax->body) {
            if (auto p = s.head.find("proof.size("); p != std::string::npos) {
                if (auto le = s.head.find("<=", p); le != std::string::npos) {
                    auto tail = trim(std::string_view(s.head).substr(le + 2));
                    if (auto rp = tail.find(')'); rp != std::string_view::npos) tail = trim(tail.substr(0, rp));
                    if (auto lim = parse_u64_lit(tail); lim && *lim > 0) N = std::min(N, *lim);
                }
            }
        }
    }
    N = (N / 16) * 16;
    if (N == 0) N = 16;

    // Check whether all parameters are auto-provisionable scalars / 1D regions of size N or literal
    struct ParamPlan {
        bool is_region = false;
        bool is_mut = false;
        std::string elem_ty;
        size_t elem_bytes = 0;
        uint64_t count = 0;
    };
    std::vector<ParamPlan> plans;
    for (const IrContract::IrParamSpec& p : ct.params) {
        ParamPlan pp;
        if (p.is_region) {
            pp.is_region = true;
            pp.is_mut = p.is_mut;
            pp.elem_ty = p.elem_type;
            if (!elem_byte_size(p.elem_type, pp.elem_bytes)) return;
            if (auto lit = parse_u64_lit(p.len_expr)) pp.count = *lit;
            else if (p.len_expr == ct.params[0].name && !ct.params[0].is_region) pp.count = N;
            else return;
        } else {
            pp.is_region = false;
            pp.elem_ty = p.type_text;
            if (p.type_text != "u64" && p.type_text != "i64" && p.type_text != "u32" && p.type_text != "i32" && p.type_text != "f32" &&
                p.type_text != "f64")
                return;
        }
        plans.push_back(std::move(pp));
    }

    auto init_inputs = [&](std::vector<AlignedBuf>& bufs, uint64_t seed) {
        bufs.resize(plans.size());
        uint64_t st = 0x9e3779b97f4a7c15ULL ^ (seed * 0xbf58476d1ce4e5b9ULL);
        auto next_u64 = [&]() {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            return st * 0x2545F4914F6CDD1DULL;
        };
        for (size_t pi = 0; pi < plans.size(); ++pi) {
            if (!plans[pi].is_region) continue;
            bufs[pi].alloc(size_t(plans[pi].count) * plans[pi].elem_bytes);
            if (plans[pi].is_mut) {
                std::memset(bufs[pi].ptr, 0, bufs[pi].bytes);
                continue;
            }
            if (plans[pi].elem_ty == "f32") {
                auto* f = reinterpret_cast<float*>(bufs[pi].ptr);
                for (uint64_t i = 0; i < plans[pi].count; ++i) f[i] = float(int64_t(next_u64() & 1023u) - 512) * 0.015625f;
            } else if (plans[pi].elem_ty == "f64") {
                auto* d = reinterpret_cast<double*>(bufs[pi].ptr);
                for (uint64_t i = 0; i < plans[pi].count; ++i) d[i] = double(int64_t(next_u64() & 1023u) - 512) * 0.015625;
            } else if (plans[pi].elem_ty == "u64" || plans[pi].elem_ty == "i64") {
                auto* u = reinterpret_cast<uint64_t*>(bufs[pi].ptr);
                for (uint64_t i = 0; i < plans[pi].count; ++i) u[i] = (next_u64() & 4095u) + 1u;
            } else if (plans[pi].elem_ty == "u32" || plans[pi].elem_ty == "i32") {
                auto* u = reinterpret_cast<uint32_t*>(bufs[pi].ptr);
                for (uint64_t i = 0; i < plans[pi].count; ++i) u[i] = uint32_t((next_u64() & 4095u) + 1u);
            } else {
                for (size_t i = 0; i < bufs[pi].bytes; ++i) bufs[pi].ptr[i] = uint8_t(next_u64() & 0x7Fu);
            }
        }
    };

    auto build_args = [&](const std::vector<AlignedBuf>& bufs) {
        std::vector<GenericArg> args;
        args.reserve(plans.size());
        for (size_t pi = 0; pi < plans.size(); ++pi) {
            const auto& pp = plans[pi];
            if (pp.is_region) {
                args.push_back(GenericArg::region_bytes(bufs[pi].ptr, pp.elem_bytes, size_t(pp.count), pp.is_mut, 64));
            } else if (pi == 0) {
                args.push_back(GenericArg::u64(N));
            } else if (pp.elem_ty == "f32") {
                args.push_back(GenericArg::f32(1.25f));
            } else if (pp.elem_ty == "f64") {
                args.push_back(GenericArg::f64(1.25));
            } else {
                args.push_back(GenericArg::u64(3));
            }
        }
        return args;
    };

    // Load all verified candidates into W^X RX memory with their authenticated contracts
    std::vector<std::optional<ExecutableUnit>> units(cands.size());
    std::vector<IrContract> contracts(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        if (!cands[i].verified) continue;
        const auto irc = verify_ir(cands[i].ir);
        if (!irc.ok) continue;
        contracts[i] = irc.contract;
        auto ex = ExecutableUnit::load(cands[i].code, cands[i].cert, abi::KernelAbi::WaveGeneric, 64);
        if (ex) units[i].emplace(std::move(*ex));
    }
    if (!units[size_t(base_idx)]) return;

    const bool fp_reassoc = is_bounded_reassoc(base.ir);
    const double tol = fp_reassoc ? 1e-4 : 0.0;

    // Reference execution on baseline
    std::vector<AlignedBuf> ref_bufs;
    init_inputs(ref_bufs, 42);
    const auto ref_args = build_args(ref_bufs);
    const auto ref_res = ffi_call_wave_generic(*units[size_t(base_idx)], contracts[size_t(base_idx)], ref_args);
    if (!ref_res) return;

    cands[size_t(base_idx)].diff_checked = true;
    cands[size_t(base_idx)].diff_ok = true;

    // Differential equivalence check for every candidate against baseline
    for (size_t i = 0; i < cands.size(); ++i) {
        if (int(i) == base_idx || !cands[i].verified || !units[i]) continue;
        std::vector<AlignedBuf> cb;
        init_inputs(cb, 42);
        const auto cargs = build_args(cb);
        const auto cres = ffi_call_wave_generic(*units[i], contracts[i], cargs);
        cands[i].diff_checked = true;
        if (!cres) {
            cands[i].verified = false;
            cands[i].diff_ok = false;
            cands[i].reject_code = "opt.exec_failed";
            cands[i].reject_msg = cres.error();
            continue;
        }
        double max_diff = 0.0;
        bool ok = true;
        if (ct.ret_type == "f32") {
            const float rf = std::bit_cast<float>(uint32_t(ref_res->xmm0_bits));
            const float cf = std::bit_cast<float>(uint32_t(cres->xmm0_bits));
            const double d = std::fabs(double(rf) - double(cf));
            max_diff = std::max(max_diff, d);
            if (!std::isfinite(cf) || d > tol * (1.0 + std::fabs(double(rf)))) ok = false;
        } else if (ct.ret_type == "f64") {
            const double rd = std::bit_cast<double>(ref_res->xmm0_bits);
            const double cd = std::bit_cast<double>(cres->xmm0_bits);
            const double d = std::fabs(rd - cd);
            max_diff = std::max(max_diff, d);
            if (!std::isfinite(cd) || d > tol * (1.0 + std::fabs(rd))) ok = false;
        } else if (cres->gpr_bits != ref_res->gpr_bits) {
            ok = false;
            max_diff = 1.0;
        }
        for (size_t pi = 0; pi < plans.size() && ok; ++pi) {
            if (!plans[pi].is_region || !plans[pi].is_mut) continue;
            if (plans[pi].elem_ty == "f32") {
                const auto* rf = reinterpret_cast<const float*>(ref_bufs[pi].ptr);
                const auto* cf = reinterpret_cast<const float*>(cb[pi].ptr);
                for (uint64_t k = 0; k < plans[pi].count; ++k) {
                    const double d = std::fabs(double(rf[k]) - double(cf[k]));
                    max_diff = std::max(max_diff, d);
                    if (!std::isfinite(cf[k]) || d > tol * (1.0 + std::fabs(double(rf[k])))) {
                        ok = false;
                        break;
                    }
                }
            } else if (plans[pi].elem_ty == "f64") {
                const auto* rd = reinterpret_cast<const double*>(ref_bufs[pi].ptr);
                const auto* cd = reinterpret_cast<const double*>(cb[pi].ptr);
                for (uint64_t k = 0; k < plans[pi].count; ++k) {
                    const double d = std::fabs(rd[k] - cd[k]);
                    max_diff = std::max(max_diff, d);
                    if (!std::isfinite(cd[k]) || d > tol * (1.0 + std::fabs(rd[k]))) {
                        ok = false;
                        break;
                    }
                }
            } else if (std::memcmp(ref_bufs[pi].ptr, cb[pi].ptr, ref_bufs[pi].bytes) != 0) {
                ok = false;
                max_diff = 1.0;
            }
        }
        cands[i].max_abs_diff = max_diff;
        cands[i].diff_ok = ok;
        if (!ok) {
            cands[i].verified = false;
            cands[i].reject_code = "opt.diff_mismatch";
            cands[i].reject_msg = std::format("differential equivalence oracle mismatch (max_abs_diff={:.6g})", max_diff);
        }
    }

    // Interleaved timing across all surviving verified candidates
    std::vector<double> totals_ns(cands.size(), 0.0);
    std::vector<AlignedBuf> bench_bufs;
    init_inputs(bench_bufs, 99);
    const auto bargs = build_args(bench_bufs);
    const uint32_t rounds = std::max<uint32_t>(4u, cfg.bench_rounds);
    constexpr uint32_t kInner = 16;

    // Warmup
    for (size_t i = 0; i < cands.size(); ++i) {
        if (!cands[i].verified || !units[i]) continue;
        for (uint32_t w = 0; w < 4; ++w) (void)ffi_call_wave_generic(*units[i], contracts[i], bargs);
    }
    for (uint32_t r = 0; r < rounds; ++r) {
        for (size_t i = 0; i < cands.size(); ++i) {
            if (!cands[i].verified || !units[i]) continue;
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t k = 0; k < kInner; ++k) (void)ffi_call_wave_generic(*units[i], contracts[i], bargs);
            const auto t1 = std::chrono::steady_clock::now();
            totals_ns[i] += std::chrono::duration<double, std::nano>(t1 - t0).count();
        }
    }
    for (size_t i = 0; i < cands.size(); ++i) {
        if (!cands[i].verified || !units[i]) continue;
        cands[i].measured_ns = totals_ns[i] / double(rounds * kInner);
    }
}

}  // namespace detail

// =====================================================================================
// Public Entry Point: AI-Driven Proof-Carrying @wave Superoptimizer
// =====================================================================================
inline SuperoptResult superoptimize_unit(const UnitIR& base_ir, const OptConfig& cfg = {}) {
    const auto t_start = std::chrono::steady_clock::now();
    SuperoptResult R;
    if (const Directive* ud = base_ir.find("unit")) R.unit = std::string(detail::trim(ud->header));
    R.base_axiom_digest = comp::compute_axiom_digest(base_ir);

    // Candidate 0: baseline (must verify!)
    OptCandidate base;
    base.name = "baseline";
    base.passes = "none";
    base.ir = base_ir;
    detail::certify_candidate(base, R.base_axiom_digest);
    if (!base.verified) {
        R.error = std::format("baseline unit failed certification ({}): {}", base.reject_code, base.reject_msg);
        R.candidates.push_back(std::move(base));
        R.candidates_generated = 1;
        R.candidates_rejected = 1;
        R.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        return R;
    }

    R.candidates.push_back(std::move(base));
    std::unordered_set<std::string> seen_canon;
    seen_canon.insert(R.candidates[0].canonical_text);

    auto add_cand = [&](std::string name, std::string passes, UnitIR ir, bool force_keep = false) {
        OptCandidate c;
        c.name = std::move(name);
        c.passes = std::move(passes);
        c.ir = std::move(ir);
        const std::string text = format_jots(c.ir);
        if (!force_keep && seen_canon.contains(text)) return;
        seen_canon.insert(text);
        detail::certify_candidate(c, R.base_axiom_digest);
        R.candidates.push_back(std::move(c));
    };

    if (cfg.sabotage != SabotageKind::None) {
        add_cand("sabotaged", "sabotage_injection", detail::apply_sabotage(base_ir, cfg.sabotage), true);
    } else {
        const bool fp_reassoc = detail::is_bounded_reassoc(base_ir);
        // 1. Constant folding + algebraic identities + strength reduction
        add_cand("egraph_alg", "const_fold+alg_ident",
                 detail::apply_egraph_passes(base_ir, cfg.max_iters, true, true, false, false));
        // 2. Full e-graph saturation (const_fold + alg_ident + CSE + copy-prop + DCE)
        UnitIR full_alg = detail::apply_egraph_passes(base_ir, cfg.max_iters, true, true, true, false);
        add_cand("egraph_full", "const_fold+alg_ident+cse+dce", full_alg);
        // 2b. v0.4.9 (L-3): Proof-carrying Loop-Invariant Code Motion (LICM) + re-saturation
        UnitIR licm_ir = detail::apply_egraph_passes(detail::apply_licm_pass(full_alg), cfg.max_iters, true, true, true, false);
        add_cand("egraph_licm", "const_fold+alg_ident+cse+dce+licm", licm_ir);
        // 3. FMA contraction (if enabled and permitted by fp.mode)
        UnitIR best_ir_seed = licm_ir;
        if (cfg.allow_fma && fp_reassoc) {
            UnitIR with_fma = detail::apply_egraph_passes(detail::apply_licm_pass(base_ir), cfg.max_iters, true, true, true, true);
            add_cand("egraph_fma", "const_fold+alg_ident+cse+dce+licm+fma", with_fma);
            best_ir_seed = with_fma;
        }
        // 4. Loop unrolling exploration (unroll 2 & 4 on saturated IR)
        if (cfg.allow_unroll) {
            add_cand("egraph_unroll2", "egraph+unroll(2)", detail::apply_unroll_mutation(best_ir_seed, 2));
            add_cand("egraph_unroll4", "egraph+unroll(4)", detail::apply_unroll_mutation(best_ir_seed, 4));
        }
        // 5. Silicon cache residency schedule mutation
        add_cand("egraph_l1hot", "egraph+tier(l1_hot)", detail::apply_residency_mutation(best_ir_seed, "l1_hot"));
    }

    if (cfg.run_live_bench) {
        detail::run_live_bench_and_diff(R.candidates, 0, cfg);
    }

    // Tally and select best verified candidate
    R.candidates_generated = uint32_t(R.candidates.size());
    int best = 0;
    for (size_t i = 0; i < R.candidates.size(); ++i) {
        const auto& c = R.candidates[i];
        if (c.verified) {
            ++R.candidates_verified;
            if (int(i) == 0) continue;
            const auto& b = R.candidates[size_t(best)];
            const bool strictly_fewer_insts = c.inst_count < b.inst_count;
            const bool equal_insts_smaller = (c.inst_count == b.inst_count && c.code_bytes < b.code_bytes);
            if (c.measured_ns > 0.0 && b.measured_ns > 0.0) {
                // Prefer clearly faster measured time (> 3% margin), else fewer verified instructions / smaller code
                if (c.measured_ns < b.measured_ns * 0.97 ||
                    (c.measured_ns <= b.measured_ns * 1.05 && (strictly_fewer_insts || equal_insts_smaller))) {
                    best = int(i);
                }
            } else if (strictly_fewer_insts || equal_insts_smaller) {
                best = int(i);
            }
        } else {
            ++R.candidates_rejected;
        }
    }

    R.baseline_index = 0;
    R.winner_index = best;
    if (R.candidates[0].measured_ns > 0.0 && R.candidates[size_t(best)].measured_ns > 0.0) {
        R.speedup = R.candidates[0].measured_ns / R.candidates[size_t(best)].measured_ns;
    } else if (R.candidates[size_t(best)].inst_count > 0) {
        R.speedup = double(R.candidates[0].inst_count) / double(R.candidates[size_t(best)].inst_count);
    }
    R.ok = true;
    R.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    return R;
}

}  // namespace jot::waveopt
