#pragma once
// =====================================================================================
// jot_specialize.hpp -- v0.5.5 Host Silicon Specialization & Sound AVX-512F Widening
//
// Untrusted source-to-source lowering pass for disposable L2/L3 layers:
//   1. Rewrites disposable @silicon[<old>] -> @silicon[<host_target>] and
//      code.dsb_align(32|64) -> code.dsb_align(auto) on uop.lower(wave_ssa) units.
//   2. On AVX-512F targets (x86_64.avx512_generic | avx512_spr | avx512_zen5),
//      automatically widens eligible 256-bit SIMD wave.for loops to 512-bit ZMM:
//        - v<8,f32> (step 8) -> v<16,f32> (step 16) + 0/1-trip wave.if residual
//        - v<4,f64> (step 4) -> v<8,f64>  (step 8)  + 0/1-trip wave.if residual
//      * Elementwise loops (0 iter vars): sound under BOTH strict_ieee and
//        bounded_reassoc (0-ULP bit-for-bit identical for all N >= 0).
//      * Single-accumulator reduction loops (1 iter var initialized from 0.0
//        feeding fadd/ffma(addend) -> reduce.add): sound ONLY under bounded_reassoc.
//   3. L0 @axiom is NEVER modified (callers re-verify JOT-AXIOM/1 digest equality
//      and run full independent verify_ir + JOT-CERT/6 + JOT-HYBRID/8 verification).
// =====================================================================================

#include "jot_ir.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace jot {

struct SpecializeResult {
    std::string text;
    std::string source_target;
    std::string target;
    int widened_loops = 0;
    bool silicon_rewritten = false;
    bool added_spill_frame = false;
    std::string error;
};

namespace spec_detail {

inline std::string_view trim_sv(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

inline std::string strip_line_comment(std::string_view s) {
    bool in_str = false;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '"' && (i == 0 || s[i - 1] != '\\')) in_str = !in_str;
        if (!in_str && s[i] == '#') return std::string(trim_sv(s.substr(0, i)));
    }
    return std::string(trim_sv(s));
}

inline std::vector<std::string> split_args_top(std::string_view s) {
    std::vector<std::string> out;
    int depth = 0;
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '(' || c == '<' || c == '[') ++depth;
        else if (c == ')' || c == '>' || c == ']') --depth;
        else if (c == ',' && depth == 0) {
            out.emplace_back(trim_sv(s.substr(start, i - start)));
            start = i + 1;
        }
    }
    if (start <= s.size()) {
        const std::string_view tail = trim_sv(s.substr(start));
        if (!tail.empty()) out.emplace_back(tail);
    }
    return out;
}

inline bool is_ident_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '%';
}

inline std::string replace_token_exact(std::string_view s, std::string_view from, std::string_view to) {
    if (from.empty()) return std::string(s);
    std::string out;
    out.reserve(s.size() + 32);
    size_t pos = 0;
    while (pos < s.size()) {
        const size_t hit = s.find(from, pos);
        if (hit == std::string_view::npos) {
            out.append(s.substr(pos));
            break;
        }
        const bool left_ok = (hit == 0) || !is_ident_char(s[hit - 1]);
        const size_t after = hit + from.size();
        const bool right_ok = (after >= s.size()) || !is_ident_char(s[after]);
        if (left_ok && right_ok) {
            out.append(s.substr(pos, hit - pos));
            out.append(to);
            pos = after;
        } else {
            out.append(s.substr(pos, hit - pos + 1));
            pos = hit + 1;
        }
    }
    return out;
}

inline bool mentions_token(std::string_view s, std::string_view tok) {
    if (tok.empty()) return false;
    size_t pos = 0;
    while (pos < s.size()) {
        const size_t hit = s.find(tok, pos);
        if (hit == std::string_view::npos) return false;
        const bool left_ok = (hit == 0) || !is_ident_char(s[hit - 1]);
        const size_t after = hit + tok.size();
        const bool right_ok = (after >= s.size()) || !is_ident_char(s[after]);
        if (left_ok && right_ok) return true;
        pos = hit + 1;
    }
    return false;
}

struct ParsedAssign {
    std::string lhs;   // "%x"
    std::string type;  // "v<8,f32>"
    std::string rhs;   // "load.vec<8>(X, %i, align=32)"
    std::string op;    // "load.vec" (without <...>)
    std::string tparam; // "<8>" or "<8,f32>" (empty if none)
    std::vector<std::string> args;
};

inline std::optional<ParsedAssign> parse_assign_line(std::string_view line) {
    const std::string_view t = trim_sv(line);
    if (t.empty() || t.front() != '%') return std::nullopt;
    const size_t eq = t.find(" = ");
    if (eq == std::string_view::npos) return std::nullopt;
    const std::string_view lhs_part = trim_sv(t.substr(0, eq));
    const size_t colon = lhs_part.find(':');
    if (colon == std::string_view::npos) return std::nullopt;
    ParsedAssign pa;
    pa.lhs = std::string(trim_sv(lhs_part.substr(0, colon)));
    pa.type = std::string(trim_sv(lhs_part.substr(colon + 1)));
    pa.rhs = std::string(trim_sv(t.substr(eq + 3)));
    const size_t lp = pa.rhs.find('(');
    if (lp != std::string::npos && pa.rhs.back() == ')') {
        const std::string_view callee = trim_sv(std::string_view(pa.rhs).substr(0, lp));
        const size_t lt = callee.find('<');
        if (lt != std::string_view::npos && callee.back() == '>') {
            pa.op = std::string(callee.substr(0, lt));
            pa.tparam = std::string(callee.substr(lt));
        } else {
            pa.op = std::string(callee);
        }
        pa.args = split_args_top(std::string_view(pa.rhs).substr(lp + 1, pa.rhs.size() - lp - 2));
    }
    return pa;
}

inline bool is_zero_literal(std::string_view s) {
    const std::string_view t = trim_sv(s);
    return t == "0.0" || t == "+0.0" || t == "0";
}

inline bool is_fp_elem_op(std::string_view op) {
    return op == "fadd" || op == "fsub" || op == "fmul" || op == "fdiv" ||
           op == "fmin" || op == "fmax" || op == "fsqrt" || op == "ffma";
}

struct AlignDownDef {
    std::string base_expr;
    int width = 0;
    size_t line_idx = 0;
};

struct SplatDef {
    std::string elem_ty; // "f32" or "f64"
    int width = 0;       // 8 or 4
    std::string scalar;  // "%z" or "alpha"
    size_t line_idx = 0;
};

struct ForHeader {
    std::string iv;
    std::string lb;
    std::string ub;
    int step = 0;
    bool has_iter = false;
    std::string iter_var;
    std::string iter_init;
    std::string iter_out;
};

inline std::optional<ForHeader> parse_for_header(std::string_view line) {
    std::string_view s = trim_sv(line);
    if (!s.starts_with("wave.for ") || !s.ends_with("{")) return std::nullopt;
    s.remove_prefix(9);
    s.remove_suffix(1);
    s = trim_sv(s);
    const size_t eq = s.find(" = ");
    const size_t to = eq == std::string_view::npos ? std::string_view::npos : s.find(" to ", eq + 3);
    const size_t st = to == std::string_view::npos ? std::string_view::npos : s.find(" step ", to + 4);
    if (st == std::string_view::npos) return std::nullopt;
    ForHeader fh;
    fh.iv = std::string(trim_sv(s.substr(0, eq)));
    fh.lb = std::string(trim_sv(s.substr(eq + 3, to - (eq + 3))));
    fh.ub = std::string(trim_sv(s.substr(to + 4, st - (to + 4))));
    std::string_view rest = trim_sv(s.substr(st + 6));
    size_t sp = 0;
    while (sp < rest.size() && std::isdigit(static_cast<unsigned char>(rest[sp]))) ++sp;
    if (sp == 0) return std::nullopt;
    fh.step = std::stoi(std::string(rest.substr(0, sp)));
    rest = trim_sv(rest.substr(sp));
    if (rest.starts_with("unroll(")) {
        const size_t cp = rest.find(')');
        if (cp == std::string_view::npos) return std::nullopt;
        rest = trim_sv(rest.substr(cp + 1));
    }
    if (rest.empty()) return fh;
    if (!rest.starts_with("iter(")) return std::nullopt;
    const size_t arrow = rest.find("->");
    if (arrow == std::string_view::npos) return std::nullopt;
    const std::string_view ipart = trim_sv(rest.substr(5, arrow - 5));
    const size_t iclose = ipart.rfind(')');
    if (iclose == std::string_view::npos) return std::nullopt;
    const auto iargs = split_args_top(ipart.substr(0, iclose));
    if (iargs.size() != 1) return std::nullopt;
    const size_t ieq = iargs[0].find('=');
    if (ieq == std::string::npos) return std::nullopt;
    fh.has_iter = true;
    fh.iter_var = std::string(trim_sv(std::string_view(iargs[0]).substr(0, ieq)));
    fh.iter_init = std::string(trim_sv(std::string_view(iargs[0]).substr(ieq + 1)));
    std::string_view opart = trim_sv(rest.substr(arrow + 2));
    if (!opart.starts_with("(") || !opart.ends_with(")")) return std::nullopt;
    const auto oargs = split_args_top(opart.substr(1, opart.size() - 2));
    if (oargs.size() != 1) return std::nullopt;
    fh.iter_out = oargs[0];
    return fh;
}

inline int brace_delta(std::string_view line) {
    bool in_str = false;
    int d = 0;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '"' && (i == 0 || line[i - 1] != '\\')) in_str = !in_str;
        if (!in_str) {
            if (c == '#') break;
            if (c == '{') ++d;
            else if (c == '}') --d;
        }
    }
    return d;
}

}  // namespace spec_detail

inline SpecializeResult specialize_source_for_target(std::string_view src_in, std::string_view target, bool allow_widen = true) {
    using namespace spec_detail;
    SpecializeResult R;
    R.target = std::string(target);

    std::string src;
    src.reserve(src_in.size());
    for (char c : src_in) {
        if (c != '\r') src.push_back(c);
    }

    const size_t s_pos = src.find("@silicon[");
    if (s_pos == std::string::npos) {
        R.error = "specialize.no_silicon_block: unit has no @silicon[...] directive";
        return R;
    }
    const size_t s_end = src.find(']', s_pos + 9);
    if (s_end == std::string::npos) {
        R.error = "specialize.malformed_silicon: missing ']' in @silicon[...]";
        return R;
    }
    R.source_target = src.substr(s_pos + 9, s_end - (s_pos + 9));
    const auto* tspec = lookup_silicon_target(target);
    if (!tspec) {
        R.error = std::format("silicon_profile.invalid_target: unsupported target '{}'", target);
        return R;
    }

    const bool has_wave_ssa = src.find("uop.lower(wave_ssa)") != std::string::npos;
    const bool has_template = src.find("uop.template(") != std::string::npos;
    const bool already_512 = src.find("v<16,f32>") != std::string::npos || src.find("v<8,f64>") != std::string::npos;
    const bool is_bounded_reassoc = src.find("fp.mode(bounded_reassoc") != std::string::npos;
    const bool target_is_avx512 = tspec->allow_evex;

    // Split into lines (preserving pure LF).
    std::vector<std::string> lines;
    {
        size_t pos = 0;
        while (pos < src.size()) {
            const size_t nl = src.find('\n', pos);
            if (nl == std::string::npos) {
                lines.push_back(src.substr(pos));
                break;
            }
            lines.push_back(src.substr(pos, nl - pos));
            pos = nl + 1;
        }
    }

    // Locate @wave { ... } range (top-level directive).
    size_t wave_start = lines.size(), wave_end = lines.size();
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string t = strip_line_comment(lines[i]);
        if (t.starts_with("@wave ") && t.ends_with("{")) {
            wave_start = i;
            int depth = 0;
            for (size_t j = i; j < lines.size(); ++j) {
                depth += brace_delta(lines[j]);
                if (depth == 0) {
                    wave_end = j;
                    break;
                }
            }
            break;
        }
    }

    bool any_reduction_widened = false;

    if (allow_widen && target_is_avx512 && has_wave_ssa && !has_template && !already_512 &&
        wave_start < wave_end && wave_end < lines.size()) {
        // Gather top-level defs inside @wave
        std::map<std::string, AlignDownDef> ad_defs;
        std::map<std::string, SplatDef> sp_defs;
        std::set<std::string> zero_consts;
        {
            int depth = 1;
            for (size_t i = wave_start + 1; i < wave_end; ++i) {
                const std::string t = strip_line_comment(lines[i]);
                if (depth == 1) {
                    if (auto pa = parse_assign_line(t)) {
                        if (pa->op == "idx.align_down" && pa->args.size() == 2) {
                            int w = 0;
                            if (pa->args[1] == "8") w = 8;
                            else if (pa->args[1] == "4") w = 4;
                            if (w != 0) ad_defs[pa->lhs] = AlignDownDef{pa->args[0], w, i};
                        } else if (pa->op == "splat" && pa->args.size() == 1) {
                            if (pa->type == "v<8,f32>" && pa->tparam == "<8,f32>") {
                                sp_defs[pa->lhs] = SplatDef{"f32", 8, pa->args[0], i};
                            } else if (pa->type == "v<4,f64>" && pa->tparam == "<4,f64>") {
                                sp_defs[pa->lhs] = SplatDef{"f64", 4, pa->args[0], i};
                            }
                        } else if ((pa->op == "const.f32" || pa->op == "const.f64") && pa->args.size() == 1 && is_zero_literal(pa->args[0])) {
                            zero_consts.insert(pa->lhs);
                        }
                    }
                }
                depth += brace_delta(lines[i]);
            }
        }

        // Plan rewrites keyed by line ranges inside @wave
        struct LoopPatch {
            size_t hdr_line = 0;
            size_t close_line = 0;
            std::vector<std::string> replacement;
            std::optional<size_t> remove_init_line;
            std::optional<size_t> sink_ub_line;
            std::optional<size_t> reduce_line;
            std::vector<std::string> reduce_replacement;
        };
        std::vector<LoopPatch> patches;
        std::set<size_t> claimed_reduce_lines;

        int depth = 1;
        for (size_t i = wave_start + 1; i < wave_end; ++i) {
            const std::string t = strip_line_comment(lines[i]);
            if (depth == 1 && t.starts_with("wave.for ")) {
                // Find matching close brace
                size_t close_i = wave_end;
                int d2 = brace_delta(lines[i]);
                for (size_t j = i + 1; j < wave_end; ++j) {
                    d2 += brace_delta(lines[j]);
                    if (d2 == 0) {
                        close_i = j;
                        break;
                    }
                }
                const auto fh = parse_for_header(t);
                if (fh && close_i < wave_end && fh->lb == "0" && (fh->step == 8 || fh->step == 4)) {
                    const int W = fh->step;
                    const int W2 = W * 2;
                    const std::string elem_ty = (W == 8) ? "f32" : "f64";
                    const std::string vty = std::format("v<{},{}>", W, elem_ty);
                    const std::string vty2 = std::format("v<{},{}>", W2, elem_ty);
                    const auto ad_it = ad_defs.find(fh->ub);
                    const bool is_red = fh->has_iter;
                    bool eligible = (ad_it != ad_defs.end() && ad_it->second.width == W);
                    if (is_red && !is_bounded_reassoc) eligible = false;

                    const SplatDef* init_splat = nullptr;
                    if (eligible && is_red) {
                        const auto sit = sp_defs.find(fh->iter_init);
                        if (sit == sp_defs.end() || sit->second.elem_ty != elem_ty || sit->second.width != W ||
                            (!is_zero_literal(sit->second.scalar) && !zero_consts.contains(sit->second.scalar))) {
                            eligible = false;
                        } else {
                            init_splat = &sit->second;
                        }
                    }

                    // Validate flat body statements
                    std::set<std::string> body_vecs;
                    std::vector<std::string> body_def_order;
                    std::map<std::string, SplatDef> outer_splats;
                    std::set<std::string> acc_derived;
                    if (is_red) acc_derived.insert(fh->iter_var);
                    std::string yield_var;
                    int load_count = 0, store_count = 0;

                    for (size_t j = i + 1; eligible && j < close_i; ++j) {
                        const std::string bt = strip_line_comment(lines[j]);
                        if (bt.empty()) continue;
                        if (brace_delta(lines[j]) != 0) {
                            eligible = false;
                            break;
                        }
                        if (bt.starts_with("proof.terminates(")) {
                            continue;
                        }
                        if (bt.starts_with("proof.affine_bounds(")) {
                            const std::string want_off = std::format("{} + {} <", fh->iv, W - 1);
                            if (bt.find(want_off) == std::string::npos) eligible = false;
                            continue;
                        }
                        if (bt.starts_with("wave.yield(") && bt.ends_with(")")) {
                            if (!is_red) {
                                eligible = false;
                                break;
                            }
                            const auto ya = split_args_top(std::string_view(bt).substr(11, bt.size() - 12));
                            if (ya.size() != 1 || !acc_derived.contains(ya[0])) {
                                eligible = false;
                                break;
                            }
                            yield_var = ya[0];
                            continue;
                        }
                        if (bt.starts_with("store.vec<")) {
                            if (is_red) {
                                eligible = false;
                                break;
                            }
                            const std::string want_prefix = std::format("store.vec<{}>(", W);
                            if (!bt.starts_with(want_prefix) || !bt.ends_with(")")) {
                                eligible = false;
                                break;
                            }
                            const auto sa = split_args_top(std::string_view(bt).substr(want_prefix.size(), bt.size() - want_prefix.size() - 1));
                            if (sa.size() < 3 || sa[1] != fh->iv) {
                                eligible = false;
                                break;
                            }
                            const std::string& val = sa[2];
                            if (!body_vecs.contains(val)) {
                                const auto sit = sp_defs.find(val);
                                if (sit != sp_defs.end() && sit->second.elem_ty == elem_ty && sit->second.width == W) {
                                    outer_splats[val] = sit->second;
                                } else {
                                    eligible = false;
                                    break;
                                }
                            }
                            ++store_count;
                            continue;
                        }
                        const auto pa = parse_assign_line(bt);
                        if (!pa || pa->type != vty) {
                            eligible = false;
                            break;
                        }
                        if (pa->op == "load.vec" && pa->tparam == std::format("<{}>", W) && pa->args.size() >= 2 && pa->args[1] == fh->iv) {
                            ++load_count;
                        } else if (pa->op == "splat" && pa->tparam == std::format("<{},{}>", W, elem_ty) && pa->args.size() == 1) {
                            // fine (scalar invariant)
                        } else if (is_fp_elem_op(pa->op) && !pa->args.empty()) {
                            bool touches_acc = false;
                            for (size_t ai = 0; ai < pa->args.size(); ++ai) {
                                const std::string& a = pa->args[ai];
                                if (is_red && acc_derived.contains(a)) {
                                    touches_acc = true;
                                    if (pa->op == "fadd" && pa->args.size() == 2) {
                                        // ok
                                    } else if (pa->op == "ffma" && pa->args.size() == 3 && ai == 2) {
                                        // ok (addend slot only)
                                    } else {
                                        eligible = false;
                                        break;
                                    }
                                    continue;
                                }
                                if (body_vecs.contains(a)) continue;
                                const auto sit = sp_defs.find(a);
                                if (sit != sp_defs.end() && sit->second.elem_ty == elem_ty && sit->second.width == W) {
                                    outer_splats[a] = sit->second;
                                    continue;
                                }
                                eligible = false;
                                break;
                            }
                            if (eligible && touches_acc) acc_derived.insert(pa->lhs);
                        } else {
                            eligible = false;
                            break;
                        }
                        body_vecs.insert(pa->lhs);
                        body_def_order.push_back(pa->lhs);
                    }

                    if (eligible && load_count == 0) eligible = false;
                    if (eligible && !is_red && store_count == 0) eligible = false;
                    if (eligible && is_red && yield_var.empty()) eligible = false;

                    // For reduction loops, find unique downstream reduce.add(%sink) fed by fh->iter_out.
                    size_t red_line = wave_end;
                    std::string red_lhs, red_sink;
                    if (eligible && is_red) {
                        std::set<std::string> chain{fh->iter_out};
                        int red_hits = 0;
                        int d_post = 1;
                        for (size_t j = close_i + 1; j < wave_end && eligible; ++j) {
                            const std::string pt = strip_line_comment(lines[j]);
                            if (d_post == 1) {
                                bool uses_chain = false;
                                for (const auto& c : chain) {
                                    if (mentions_token(pt, c)) {
                                        uses_chain = true;
                                        break;
                                    }
                                }
                                if (uses_chain) {
                                    const auto pa = parse_assign_line(pt);
                                    if (!pa) {
                                        eligible = false;
                                        break;
                                    }
                                    if (pa->op == "reduce.add" && pa->args.size() == 1 && pa->type == elem_ty &&
                                        chain.contains(pa->args[0]) && !claimed_reduce_lines.contains(j)) {
                                        ++red_hits;
                                        red_line = j;
                                        red_lhs = pa->lhs;
                                        red_sink = pa->args[0];
                                    } else if (pa->op == "fadd" && pa->args.size() == 2 && pa->type == vty) {
                                        chain.insert(pa->lhs);
                                    } else if (pa->op == "ffma" && pa->args.size() == 3 && pa->type == vty &&
                                               chain.contains(pa->args[2]) && !chain.contains(pa->args[0]) && !chain.contains(pa->args[1])) {
                                        chain.insert(pa->lhs);
                                    } else {
                                        eligible = false;
                                        break;
                                    }
                                }
                            } else {
                                for (const auto& c : chain) {
                                    if (mentions_token(pt, c)) {
                                        eligible = false;
                                        break;
                                    }
                                }
                            }
                            d_post += brace_delta(lines[j]);
                        }
                        if (red_hits != 1) eligible = false;
                    }

                    if (eligible) {
                        const int k = R.widened_loops++;
                        const std::string& n_expr = ad_it->second.base_expr;
                        const std::string n_wide = std::format("%__w_n{}", k);
                        const std::string lo_rem = std::format("%__w_lo{}", k);
                        const std::string has_rem = std::format("%__w_has{}", k);

                        LoopPatch patch;
                        patch.hdr_line = i;
                        patch.close_line = close_i;

                        // Check if reduction init splat is unused outside this loop (so we can avoid keeping it live across the 512-bit loop)
                        if (is_red && init_splat) {
                            bool used_elsewhere = false;
                            for (size_t j = wave_start + 1; j < wave_end; ++j) {
                                if (j == init_splat->line_idx || (j >= i && j <= close_i)) continue;
                                if (mentions_token(strip_line_comment(lines[j]), fh->iter_init)) {
                                    used_elsewhere = true;
                                    break;
                                }
                            }
                            if (!used_elsewhere) patch.remove_init_line = init_splat->line_idx;
                        }

                        // Map outer splats to widened clones
                        std::map<std::string, std::string> outer_wide_map;
                        int sp_idx = 0;
                        for (const auto& [name, sd] : outer_splats) {
                            const std::string wn = std::format("%__w_sp{}_{}", k, sp_idx++);
                            outer_wide_map[name] = wn;
                            patch.replacement.push_back(std::format("  {}:{} = splat<{},{}>({})", wn, vty2, W2, elem_ty, sd.scalar));
                        }
                        if (is_red && init_splat) {
                            const std::string zv_w = std::format("%__w_zv{}", k);
                            patch.replacement.push_back(std::format("  {}:{} = splat<{},{}>({})", zv_w, vty2, W2, elem_ty, init_splat->scalar));
                        }
                        patch.replacement.push_back(std::format("  {}:u64 = idx.align_down({}, {})", n_wide, n_expr, W2));

                        // Widened 512-bit main loop header
                        if (is_red) {
                            patch.replacement.push_back(std::format(
                                "  wave.for {} = 0 to {} step {} unroll(auto) iter({} = %__w_zv{}) -> (%__w_acc{}) {{",
                                fh->iv, n_wide, W2, fh->iter_var, k, k));
                        } else {
                            patch.replacement.push_back(std::format(
                                "  wave.for {} = 0 to {} step {} unroll(auto) {{",
                                fh->iv, n_wide, W2));
                        }

                        // Widened 512-bit body
                        for (size_t j = i + 1; j < close_i; ++j) {
                            std::string line = lines[j];
                            const std::string bt = strip_line_comment(line);
                            if (bt.empty()) continue;
                            if (bt.starts_with("proof.terminates(")) {
                                const std::string from_s = std::format("{} / {}", n_expr, W);
                                const std::string to_s = std::format("{} / {}", n_expr, W2);
                                if (const size_t p = line.find(from_s); p != std::string::npos) {
                                    line.replace(p, from_s.size(), to_s);
                                }
                            } else if (bt.starts_with("proof.affine_bounds(")) {
                                const std::string from_b = std::format("{} + {} <", fh->iv, W - 1);
                                const std::string to_b = std::format("{} + {} <", fh->iv, W2 - 1);
                                if (const size_t p = line.find(from_b); p != std::string::npos) {
                                    line.replace(p, from_b.size(), to_b);
                                }
                            } else {
                                // Replace vector type & ops W -> W2
                                for (const auto& [old_sp, new_sp] : outer_wide_map) {
                                    line = replace_token_exact(line, old_sp, new_sp);
                                }
                                if (const size_t p = line.find(vty); p != std::string::npos) {
                                    line.replace(p, vty.size(), vty2);
                                }
                                const std::string lv_from = std::format("load.vec<{}>(", W);
                                const std::string lv_to = std::format("load.vec<{}>(", W2);
                                if (const size_t p = line.find(lv_from); p != std::string::npos) {
                                    line.replace(p, lv_from.size(), lv_to);
                                }
                                const std::string sv_from = std::format("store.vec<{}>(", W);
                                const std::string sv_to = std::format("store.vec<{}>(", W2);
                                if (const size_t p = line.find(sv_from); p != std::string::npos) {
                                    line.replace(p, sv_from.size(), sv_to);
                                }
                                const std::string sp_from = std::format("splat<{},{}>(", W, elem_ty);
                                const std::string sp_to = std::format("splat<{},{}>(", W2, elem_ty);
                                if (const size_t p = line.find(sp_from); p != std::string::npos) {
                                    line.replace(p, sp_from.size(), sp_to);
                                }
                            }
                            patch.replacement.push_back(line);
                        }
                        patch.replacement.push_back("  }");

                        // Reduction partial horizontal sum & fresh residual zero
                        if (is_red) {
                            patch.replacement.push_back(std::format("  %__w_s{}:{} = reduce.add(%__w_acc{})", k, elem_ty, k));
                            patch.replacement.push_back(std::format("  %__w_z{}:{} = const.{}(0.0)", k, elem_ty, elem_ty));
                            patch.replacement.push_back(std::format("  %__w_rzv{}:{} = splat<{},{}>(%__w_z{})", k, vty, W, elem_ty, k));
                        }

                        // Sink %ub = idx.align_down(N, W) past the 512-bit loop if unused before the loop (minimizes live GPR pressure).
                        bool ub_used_before = false;
                        for (size_t j = ad_it->second.line_idx + 1; j < i; ++j) {
                            if (mentions_token(strip_line_comment(lines[j]), fh->ub)) {
                                ub_used_before = true;
                                break;
                            }
                        }
                        if (!ub_used_before) patch.sink_ub_line = ad_it->second.line_idx;

                        // Residual 0/1-trip wave.if
                        patch.replacement.push_back(std::format("  {}:u64 = idx.align_down({}, {})", lo_rem, n_expr, W2));
                        if (patch.sink_ub_line) {
                            patch.replacement.push_back(lines[*patch.sink_ub_line]);
                        }
                        patch.replacement.push_back(std::format("  {}:bool = cmp.lt({}, {})", has_rem, lo_rem, fh->ub));
                        if (is_red) {
                            patch.replacement.push_back(std::format("  wave.if ({}) -> ({}:{}) {{", has_rem, fh->iter_out, vty));
                        } else {
                            patch.replacement.push_back(std::format("  wave.if ({}) {{", has_rem));
                        }

                        // Rename body locals for residual arm (preserves function-wide SSA uniqueness!)
                        std::map<std::string, std::string> res_ren;
                        res_ren[fh->iv] = lo_rem;
                        if (is_red) res_ren[fh->iter_var] = std::format("%__w_rzv{}", k);
                        int r_idx = 0;
                        for (const auto& v : body_def_order) {
                            res_ren[v] = std::format("%__w_r{}_{}", k, r_idx++);
                        }
                        for (size_t j = i + 1; j < close_i; ++j) {
                            std::string line = lines[j];
                            const std::string bt = strip_line_comment(line);
                            if (bt.empty() || bt.starts_with("proof.terminates(")) continue;
                            for (const auto& [old_tok, new_tok] : res_ren) {
                                line = replace_token_exact(line, old_tok, new_tok);
                            }
                            patch.replacement.push_back(line);
                        }
                        patch.replacement.push_back("  }");
                        if (is_red) {
                            patch.replacement.push_back("  wave.else {");
                            patch.replacement.push_back(std::format("    wave.yield(%__w_rzv{})", k));
                            patch.replacement.push_back("  }");
                            patch.reduce_line = red_line;
                            patch.reduce_replacement = {
                                std::format("  %__w_s1_{}:{} = reduce.add({})", k, elem_ty, red_sink),
                                std::format("  {}:{} = fadd(%__w_s{}, %__w_s1_{})", red_lhs, elem_ty, k, k),
                            };
                            claimed_reduce_lines.insert(red_line);
                            any_reduction_widened = true;
                        }

                        patches.push_back(std::move(patch));
                    }
                }
                i = close_i;
                continue;
            }
            depth += brace_delta(lines[i]);
        }

        // Apply patches to `lines`
        if (!patches.empty()) {
            std::set<size_t> drop_lines;
            std::map<size_t, const LoopPatch*> loop_by_start;
            std::map<size_t, const LoopPatch*> red_by_line;
            for (const auto& p : patches) {
                loop_by_start[p.hdr_line] = &p;
                if (p.remove_init_line) drop_lines.insert(*p.remove_init_line);
                if (p.sink_ub_line) drop_lines.insert(*p.sink_ub_line);
                if (p.reduce_line) red_by_line[*p.reduce_line] = &p;
            }
            std::vector<std::string> rebuilt;
            rebuilt.reserve(lines.size() + patches.size() * 16);
            for (size_t i = 0; i < lines.size(); ++i) {
                if (drop_lines.contains(i)) continue;
                if (auto it = loop_by_start.find(i); it != loop_by_start.end()) {
                    for (const auto& rl : it->second->replacement) rebuilt.push_back(rl);
                    i = it->second->close_line;
                    continue;
                }
                if (auto it = red_by_line.find(i); it != red_by_line.end()) {
                    for (const auto& rl : it->second->reduce_replacement) rebuilt.push_back(rl);
                    continue;
                }
                rebuilt.push_back(lines[i]);
            }
            lines = std::move(rebuilt);
        }
    }

    // Reassemble text & rewrite disposable @silicon[...] block
    std::string out;
    out.reserve(src.size() + 512);
    for (size_t i = 0; i < lines.size(); ++i) {
        out += lines[i];
        out.push_back('\n');
    }

    const size_t sp2 = out.find("@silicon[");
    const size_t se2 = sp2 == std::string::npos ? std::string::npos : out.find(']', sp2 + 9);
    if (sp2 != std::string::npos && se2 != std::string::npos) {
        out = out.substr(0, sp2 + 9) + std::string(target) + out.substr(se2);
        R.silicon_rewritten = (R.source_target != target);

        // Inside the @silicon block, apply target-aware lowering updates
        const size_t sil_open = out.find('{', sp2);
        const size_t sil_close = sil_open == std::string::npos ? std::string::npos : out.find('}', sil_open);
        if (sil_open != std::string::npos && sil_close != std::string::npos) {
            std::string sil_body = out.substr(sil_open, sil_close - sil_open + 1);
            if (has_wave_ssa && !has_template) {
                for (const std::string_view old_dsb : {"code.dsb_align(64)", "code.dsb_align(32)"}) {
                    if (const size_t p = sil_body.find(old_dsb); p != std::string::npos) {
                        sil_body.replace(p, old_dsb.size(), "code.dsb_align(auto)");
                    }
                }
            }
            if (R.widened_loops > 0) {
                if (const size_t hf = sil_body.find("proof.hazard_free("); hf != std::string::npos) {
                    const size_t hf_end = sil_body.find(')', hf);
                    if (hf_end != std::string::npos) {
                        const size_t ne = sil_body.find("no_evex", hf);
                        if (ne != std::string::npos && ne < hf_end) {
                            sil_body.replace(ne, 7, "evex_avx512f");
                        }
                    }
                }
                if (any_reduction_widened && sil_body.find("abi.spill_frame(") == std::string::npos) {
                    if (const size_t dp = sil_body.find("code.dsb_align("); dp != std::string::npos) {
                        sil_body.insert(dp, "abi.spill_frame(auto, max_scratch=256)\n  ");
                        R.added_spill_frame = true;
                    }
                }
            }
            out = out.substr(0, sil_open) + sil_body + out.substr(sil_close + 1);
        }
    }

    R.text = std::move(out);
    return R;
}

}  // namespace jot
