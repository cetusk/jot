// jot_tcb.hpp -- Minimal Trusted Computing Base (namespace jot)
//
// Untrusted generator x trusted verifier: nothing in this file includes or calls the
// encoder. It consists of exactly three things:
//
//   1. verify_ir()            -- IR proof-witness checker (Layer 0..3 obligations).
//   2. verify_machine_code()  -- independent x86-64 (+VEX/AVX2/FMA3/BMI) decoder that
//                                walks every byte, rejects anything outside a small
//                                whitelisted subset, and runs the hazard / ABI / CFI filter.
//   3. VerificationCertificate + certificate digest, and the rodata table checker.
//
// Policy enforced on machine code (all hard rejects):
//   * EVEX (0x62)                              -- AVX-512 forbidden on the Golden Cove target
//   * syscall/sysenter/sysret/sysexit, int/int3/into, rdmsr/wrmsr, hlt, cli/sti, in/out,
//     system groups 0F 00 / 0F 01, invd/wbinvd, clts   -- privileged or OS entry
//   * clflush / clflushopt / clwb (0F AE /7, 66 0F AE /6,/7)        -- Rowhammer primitive
//   * indirect call/jmp (FF /2,/3,/4,/5)                             -- Spectre v2 / CFI
//   * any stack instruction (push/pop/call/enter/leave/pushf/popf)   -- zero-spill leaf contract
//   * any reference to a Win64 non-volatile register (rbx, rbp, rsp, rsi, rdi, r12-r15,
//     xmm6-xmm15)                                                     -- volatile-only leaf
//   * RIP-relative operands                                         -- no data inside code
//   * ldmxcsr / stmxcsr (MXCSR control bits are Win64 non-volatile)  -- fp.mode leak to caller
//   * relative branch targets outside [0, size) or not on a decoded instruction start
//   * vgatherdps outside the strict VSIB form (register/no-SIB ModRM, no-base disp32, any two
//     of dst / mask / index equal (#UD), W=1) -- decoded by a dedicated modrm_vsib()
//   * ret reachable with dirty upper-ymm state: if any VEX.L=1 instruction is present,
//     every ret must be immediately preceded by vzeroupper/vzeroall and must not itself
//     be a branch target
//   * empty code, or code whose final instruction is not ret
//   * unknown, malformed, truncated, over-long (>15B) or #UD encodings
#pragma once

#include "jot_ir.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace jot {

struct Diagnostic {
    std::string code;     // e.g. "hazard.syscall", "ir.disjoint_missing"
    std::string where;    // "pc=0x1c" or "@axiom"
    std::string message;
};

// =====================================================================================
// 1. IR proof-witness checker
// =====================================================================================
struct IrContract {
    std::string unit;
    std::vector<std::string> region_params;
    bool has_mut_region = false;     // true iff any parameter is region_mut<...>
    uint32_t min_align = 0;          // minimum proof.align over all region params
    std::string fp_mode;             // strict_ieee | ftz_daz | bounded_reassoc
    std::string ftz_daz;             // on | off
    size_t affine_bounds = 0;        // number of proof.affine_bounds witnesses
    size_t terminates = 0;           // number of proof.terminates witnesses
    size_t wave_loops = 0;
    std::string silicon_target;
    std::string uop_template;        // uop.template(<name>) (hand-written template units), or ""
    std::string lowering;            // uop.lower(wave_ssa) (generic @wave SSA compiler units), or ""
    std::vector<std::string> sealed_regions;  // req proof.sealed(<region>) witnesses
    uint16_t allowed_gprs = 0;       // bitmask of GPRs declared in abi.reg_graph
    uint16_t allowed_vecs = 0;       // bitmask of XMM/YMM regs declared in abi.reg_graph
};

struct IrCheckResult {
    bool ok = false;
    IrContract contract;
    std::vector<Diagnostic> diagnostics;
};

namespace tcb_detail {

inline std::string_view trim(std::string_view s) {
    while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
    while (!s.empty() && s.back() == ' ') s.remove_suffix(1);
    return s;
}

// Splits at top-level commas. Angle brackets count as nesting only when `angles`.
inline std::vector<std::string> split_args(std::string_view s, bool angles) {
    std::vector<std::string> out;
    int depth = 0;
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '(' || c == '[' || (angles && c == '<')) ++depth;
        else if (c == ')' || c == ']' || (angles && c == '>')) --depth;
        else if (c == ',' && depth == 0) {
            out.emplace_back(trim(s.substr(start, i - start)));
            start = i + 1;
        }
    }
    const std::string_view last = trim(s.substr(start));
    if (!last.empty() || !out.empty()) out.emplace_back(last);
    return out;
}

struct Call {
    std::string name;
    std::vector<std::string> args;
};

// "name(a, b, c)" -> Call. The whole text must be exactly one call.
inline std::optional<Call> parse_call(std::string_view s, bool angles = false) {
    s = trim(s);
    const size_t open = s.find('(');
    if (open == std::string_view::npos || s.empty() || s.back() != ')') return std::nullopt;
    Call c;
    c.name = std::string(trim(s.substr(0, open)));
    const std::string_view inner = s.substr(open + 1, s.size() - open - 2);
    int depth = 0;
    for (char ch : inner) {
        if (ch == '(') ++depth;
        if (ch == ')' && --depth < 0) return std::nullopt;
    }
    if (depth != 0) return std::nullopt;
    c.args = split_args(inner, angles);
    return c;
}

inline bool starts_with(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }

inline std::optional<uint64_t> parse_uint(std::string_view s) {
    s = trim(s);
    if (s.empty() || s.size() > 18) return std::nullopt;
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return std::nullopt;
        v = v * 10 + uint64_t(c - '0');
    }
    return v;
}

// Identifier-like tokens of a text ([A-Za-z0-9_]+).
inline std::vector<std::string> ident_tokens(std::string_view s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        const bool id = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        if (id) {
            cur.push_back(c);
        } else if (!cur.empty()) {
            out.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

inline bool is_win64_nonvolatile_name(std::string_view t) {
    static constexpr std::string_view kGpr[] = {"rbx", "rbp", "rsp", "rsi", "rdi", "r12", "r13", "r14", "r15",
                                                "ebx", "ebp", "esp", "esi", "edi"};
    for (auto g : kGpr) {
        if (t == g) return true;
    }
    if ((starts_with(t, "xmm") || starts_with(t, "ymm")) && t.size() > 3) {
        if (auto n = parse_uint(t.substr(3)); n && *n >= 6) return true;
    }
    return false;
}

inline std::optional<unsigned> parse_gpr_reg(std::string_view t) {
    static constexpr std::string_view kGpr64Names[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                                         "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};
    static constexpr std::string_view kGpr32Names[16] = {"eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi",
                                                         "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d"};
    for (unsigned i = 0; i < 16; ++i) {
        if (t == kGpr64Names[i] || t == kGpr32Names[i]) return i;
    }
    return std::nullopt;
}

inline std::optional<unsigned> parse_vec_reg(std::string_view t) {
    if ((starts_with(t, "xmm") || starts_with(t, "ymm")) && t.size() > 3) {
        if (auto n = parse_uint(t.substr(3)); n && *n < 16) return static_cast<unsigned>(*n);
    }
    return std::nullopt;
}

// Parses register tokens including ranges like "ymm0..ymm5" from an abi.reg_graph header.
inline void collect_declared_regs(std::string_view s, uint16_t& gprs, uint16_t& vecs) {
    size_t i = 0;
    while (i < s.size()) {
        const auto is_id = [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        };
        if (!is_id(s[i])) {
            ++i;
            continue;
        }
        const size_t start = i;
        while (i < s.size() && is_id(s[i])) ++i;
        const std::string_view tok = s.substr(start, i - start);
        if (i + 2 < s.size() && s[i] == '.' && s[i + 1] == '.' && is_id(s[i + 2])) {
            const size_t rstart = i + 2;
            size_t rend = rstart;
            while (rend < s.size() && is_id(s[rend])) ++rend;
            const std::string_view tok2 = s.substr(rstart, rend - rstart);
            if (auto v1 = parse_vec_reg(tok), v2 = parse_vec_reg(tok2); v1 && v2 && *v1 <= *v2) {
                for (unsigned r = *v1; r <= *v2; ++r) vecs |= uint16_t(1u << r);
                i = rend;
                continue;
            }
        }
        if (auto g = parse_gpr_reg(tok)) gprs |= uint16_t(1u << *g);
        if (auto v = parse_vec_reg(tok)) vecs |= uint16_t(1u << *v);
    }
}

inline bool valid_affine_bounds_expr(std::string_view expr) {
    expr = trim(expr);
    const size_t lt = expr.find('<');
    if (lt == std::string_view::npos || expr.find('<', lt + 1) != std::string_view::npos) return false;
    const std::string_view lhs = trim(expr.substr(0, lt));
    const std::string_view rhs = trim(expr.substr(lt + 1));
    if (lhs.empty() || rhs.empty()) return false;
    const auto lhs_num = parse_uint(lhs);
    const auto rhs_num = parse_uint(rhs);
    if (lhs_num && rhs_num) return *lhs_num < *rhs_num;
    // Symbolic upper bound (e.g. N) or positive constant, with a non-trivial variable expression on LHS.
    if (rhs_num && *rhs_num == 0) return false;
    if (rhs.front() == '-') return false;
    const bool lhs_has_var = std::any_of(lhs.begin(), lhs.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '%';
    });
    const bool rhs_has_var = std::any_of(rhs.begin(), rhs.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    });
    return lhs_has_var && (rhs_has_var || (rhs_num && *rhs_num > 0));
}

inline bool valid_trip_count_expr(std::string_view expr) {
    expr = trim(expr);
    if (expr.empty() || expr.front() == '-') return false;
    if (auto n = parse_uint(expr); n && *n == 0) return false;
    int depth = 0;
    for (size_t i = 0; i < expr.size(); ++i) {
        const char c = expr[i];
        if (c == '(') ++depth;
        else if (c == ')' && --depth < 0) return false;
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                        c == '%' || c == ' ' || c == '+' || c == '-' || c == '*' || c == '/' || c == '(' || c == ')';
        if (!ok) return false;
        // Reject unary negative literals like "(-1)" or "+ -1"
        if (c == '-' && i + 1 < expr.size() && (expr[i + 1] >= '0' && expr[i + 1] <= '9')) {
            size_t prev = i;
            while (prev > 0 && expr[prev - 1] == ' ') --prev;
            if (prev == 0 || expr[prev - 1] == '(' || expr[prev - 1] == '+' || expr[prev - 1] == '*' ||
                expr[prev - 1] == '/') {
                return false;
            }
        }
    }
    return depth == 0;
}

}  // namespace tcb_detail

inline constexpr std::string_view kHostSiliconTarget = "x86_64.avx2_golden_cove";

inline IrCheckResult verify_ir(const UnitIR& ir) {
    using namespace tcb_detail;
    IrCheckResult res;
    auto& D = res.diagnostics;
    auto add = [&](std::string code, std::string where, std::string msg) {
        D.push_back(Diagnostic{std::move(code), std::move(where), std::move(msg)});
    };

    if (auto canon = validate_canonical(ir); !canon) add("ir.non_canonical", "unit", canon.error());

    // ---- directive inventory -------------------------------------------------------
    static constexpr std::string_view kKnown[] = {"unit", "cap.grant", "axiom", "topology", "wave", "silicon"};
    for (const Directive& d : ir.directives) {
        if (std::find(std::begin(kKnown), std::end(kKnown), d.name) == std::end(kKnown)) {
            add("ir.unknown_directive", "@" + d.name, "directive is not part of the Milestone 0.1 protocol");
        }
    }
    for (auto name : kKnown) {
        const size_t n = ir.count(name);
        if (n == 0) add("ir.missing_directive", std::format("@{}", name), "required directive is missing");
        if (n > 1) add("ir.duplicate_directive", std::format("@{}", name), "directive must appear exactly once");
    }
    if (ir.directives.empty() || ir.directives.front().name != "unit") {
        add("ir.unit_first", "@unit", "@unit must be the first directive");
    }

    // ---- @unit ------------------------------------------------------------------------
    if (const Directive* u = ir.find("unit")) {
        const bool ok_name = !u->header.empty() && std::all_of(u->header.begin(), u->header.end(), [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
        });
        if (!ok_name || u->has_block || !u->target.empty()) add("ir.unit_name", "@unit", "expected '@unit <ident>'");
        res.contract.unit = u->header;
    }

    // ---- @cap.grant(none) -------------------------------------------------------------
    if (const Directive* c = ir.find("cap.grant")) {
        if (c->header != "(none)" || c->has_block || !c->target.empty()) {
            add("ir.cap_grant", "@cap.grant", "Milestone 0.1 units must declare @cap.grant(none) (no I/O, no syscalls)");
        }
    }

    // ---- @axiom -----------------------------------------------------------------------
    if (const Directive* ax = ir.find("axiom")) {
        if (!ax->has_block) add("ir.axiom_block", "@axiom", "@axiom requires a block");
        std::vector<std::pair<std::string, std::string>> region_types;  // (name, full type text)
        std::vector<std::string> needs_seal;
        // signature: spec(N:u64, A:region<f32,N>, ...) -> T
        const std::string_view hdr = ax->header;
        const size_t arrow = hdr.rfind(" -> ");
        auto sig = parse_call(arrow == std::string_view::npos ? hdr : hdr.substr(0, arrow), true);
        if (!sig || arrow == std::string_view::npos) {
            add("ir.axiom_signature", "@axiom", "expected 'name(params) -> type'");
        } else {
            for (const std::string& p : sig->args) {
                const size_t colon = p.find(':');
                if (colon == std::string::npos) {
                    add("ir.axiom_signature", "@axiom", std::format("parameter '{}' lacks a type", p));
                    continue;
                }
                const std::string_view type = trim(std::string_view(p).substr(colon + 1));
                if (starts_with(type, "region<") || starts_with(type, "region_mut<")) {
                    if (starts_with(type, "region_mut<")) res.contract.has_mut_region = true;
                    res.contract.region_params.emplace_back(trim(std::string_view(p).substr(0, colon)));
                    region_types.emplace_back(res.contract.region_params.back(), std::string(type));
                }
            }
        }
        // Sealed domain-proven element types (Phase 1):
        //   region<index<X>, NNZ>        every element is proven < len(X); X must be a region parameter
        //   region<csr_ptr<NNZ>, R+1>    monotone CSR row pointers bounded by NNZ
        // Both are only meaningful when the region is sealed (validated once, then immutable).
        for (const auto& [name, type] : region_types) {
            const size_t open = type.find('<');
            auto targs = split_args(std::string_view(type).substr(open + 1, type.size() - open - 2), true);
            const std::string_view elem = targs.empty() ? std::string_view() : std::string_view(targs[0]);
            if (targs.size() != 2 || elem.empty() || targs[1].empty()) {
                add("ir.region_type", "@axiom", std::format("region '{}' expects region<elem, len>", name));
                continue;
            }
            if (starts_with(elem, "index<") || starts_with(elem, "csr_ptr<")) {
                if (type.starts_with("region_mut<")) {
                    add("ir.sealed_mut", "@axiom", std::format("sealed index region '{}' cannot be region_mut", name));
                }
                needs_seal.push_back(name);
                const size_t o = elem.find('<');
                const std::string_view inner = trim(elem.substr(o + 1, elem.size() - o - 2));
                if (elem.back() != '>' || inner.empty()) {
                    add("ir.region_type", "@axiom", std::format("malformed element type '{}' of '{}'", elem, name));
                } else if (starts_with(elem, "index<")) {
                    const bool is_region = std::any_of(region_types.begin(), region_types.end(),
                                                       [&](const auto& rt) { return rt.first == inner; });
                    if (!is_region || inner == name) {
                        add("ir.index_domain", "@axiom",
                            std::format("index<{}> of '{}' must name another region parameter of this unit", inner, name));
                    }
                } else {
                    // csr_ptr<NNZ>: the row pointers index the unit's NNZ-long arrays, so NNZ must be
                    // the length of every index<...> region and of at least one other region of this
                    // unit. An identifier that sizes nothing (e.g. csr_ptr<Other>) bounds nothing.
                    auto squash = [](std::string_view s) {
                        std::string o;
                        for (char ch : s) {
                            if (ch != ' ') o.push_back(ch);
                        }
                        return o;
                    };
                    const std::string want = squash(inner);
                    bool sizes_region = false, index_ok = true;
                    for (const auto& [other, otype] : region_types) {
                        if (other == name) continue;
                        const size_t oo = otype.find('<');
                        const auto oargs = split_args(std::string_view(otype).substr(oo + 1, otype.size() - oo - 2), true);
                        if (oargs.size() != 2) continue;
                        const bool same = squash(oargs[1]) == want;
                        sizes_region = sizes_region || same;
                        if (starts_with(oargs[0], "index<") && !same) index_ok = false;
                    }
                    if (!sizes_region || !index_ok) {
                        add("ir.csr_domain", "@axiom",
                            std::format("csr_ptr<{}> of '{}' must name the NNZ length of this unit's index<...> / value regions",
                                        inner, name));
                    }
                }
            } else if (elem != "f32" && elem != "u32" && elem != "u64") {
                add("ir.region_type", "@axiom", std::format("unsupported element type '{}' of '{}'", elem, name));
            }
        }
        size_t fp_count = 0, grounding = 0, ensures = 0;
        std::set<std::pair<std::string, std::string>> disjoint;
        std::vector<std::pair<std::string, uint64_t>> aligns;
        for (const Stmt& s : ax->body) {
            // proof.sealed witnesses first: they relax the alignment floor of sealed regions.
            if (!starts_with(s.head, "req proof.sealed(")) continue;
            auto c = parse_call(std::string_view(s.head).substr(4));
            const bool is_region = c && c->args.size() == 1 &&
                                   std::find(res.contract.region_params.begin(), res.contract.region_params.end(),
                                             c->args[0]) != res.contract.region_params.end();
            const bool is_mut = is_region && std::any_of(region_types.begin(), region_types.end(), [&](const auto& rt) {
                                    return rt.first == c->args[0] && rt.second.starts_with("region_mut<");
                                });
            if (!is_region || is_mut) {
                add("ir.sealed", "@axiom: " + s.head.substr(0, 48), "proof.sealed(<read-only region parameter>) expected");
            } else if (std::find(res.contract.sealed_regions.begin(), res.contract.sealed_regions.end(), c->args[0]) ==
                       res.contract.sealed_regions.end()) {
                res.contract.sealed_regions.push_back(c->args[0]);
            }
        }
        auto is_sealed = [&](const std::string& n) {
            return std::find(res.contract.sealed_regions.begin(), res.contract.sealed_regions.end(), n) !=
                   res.contract.sealed_regions.end();
        };
        for (const std::string& n : needs_seal) {
            if (!is_sealed(n)) {
                add("ir.sealed_missing", "@axiom", std::format("missing witness: req proof.sealed({}) (index/csr_ptr region)", n));
            }
        }
        for (const Stmt& s : ax->body) {
            const std::string where = "@axiom: " + s.head.substr(0, 48);
            if (starts_with(s.head, "fp.mode(")) {
                ++fp_count;
                auto c = parse_call(s.head);
                static constexpr std::string_view kModes[] = {"strict_ieee", "ftz_daz", "bounded_reassoc"};
                if (!c || c->args.size() != 2 ||
                    std::find(std::begin(kModes), std::end(kModes), c->args[0]) == std::end(kModes) ||
                    (c->args[1] != "ftz_daz=off" && c->args[1] != "ftz_daz=on")) {
                    add("ir.fp_mode", where, "expected fp.mode(strict_ieee|ftz_daz|bounded_reassoc, ftz_daz=on|off)");
                } else {
                    res.contract.fp_mode = c->args[0];
                    res.contract.ftz_daz = c->args[1].substr(8);
                }
            } else if (starts_with(s.head, "axiom.grounding(")) {
                if (auto c = parse_call(s.head); c && !c->args.empty()) ++grounding;
                else add("ir.grounding", where, "malformed axiom.grounding(...)");
            } else if (starts_with(s.head, "ensures ")) {
                if (trim(std::string_view(s.head).substr(8)).empty()) add("ir.ensures", where, "empty postcondition");
                else ++ensures;
            } else if (starts_with(s.head, "req ")) {
                auto c = parse_call(std::string_view(s.head).substr(4));
                if (!c) {
                    add("ir.req", where, "malformed requirement");
                    continue;
                }
                auto is_region = [&](const std::string& n) {
                    return std::find(res.contract.region_params.begin(), res.contract.region_params.end(), n) !=
                           res.contract.region_params.end();
                };
                if (c->name == "region.disjoint") {
                    if (c->args.size() != 2 || !is_region(c->args[0]) || !is_region(c->args[1]) ||
                        c->args[0] == c->args[1]) {
                        add("ir.disjoint", where, "region.disjoint needs two distinct region parameters");
                    } else {
                        disjoint.insert(std::minmax(c->args[0], c->args[1]));
                    }
                } else if (c->name == "proof.align") {
                    const auto k = c->args.size() == 2 ? parse_uint(c->args[1]) : std::nullopt;
                    if (c->args.size() != 2 || !is_region(c->args[0]) || !k) {
                        add("ir.align", where, "proof.align(<region>, <bytes>) expected");
                    } else if (*k > (1ull << 30) || (*k & (*k - 1)) != 0 || *k < (is_sealed(c->args[0]) ? 4u : 32u)) {
                        // Dense regions keep the ymm contract (>= 32). Sealed CSR regions (row_ptr,
                        // col_idx, per-row val slices) are element-aligned only: their kernels may use
                        // unaligned / masked / gathered accesses exclusively.
                        add("ir.align_insufficient", where,
                            is_sealed(c->args[0])
                                ? std::format("alignment {} of sealed region must be a power of two in [4, 2^30]", *k)
                                : std::format("alignment {} must be a power of two in [32, 2^30] (ymm vmovaps contract)", *k));
                    } else {
                        aligns.emplace_back(c->args[0], *k);
                    }
                }
            }
        }
        if (fp_count != 1) add("ir.fp_mode_missing", "@axiom", "exactly one fp.mode(...) witness is required");
        if (grounding == 0) add("ir.grounding_missing", "@axiom", "axiom.grounding(...) is required");
        if (ensures == 0) add("ir.ensures_missing", "@axiom", "at least one 'ensures' postcondition is required");
        const auto& R = res.contract.region_params;
        if (R.empty()) add("ir.no_regions", "@axiom", "no region parameters declared");
        for (size_t i = 0; i < R.size(); ++i) {
            for (size_t j = i + 1; j < R.size(); ++j) {
                if (!disjoint.count(std::minmax(R[i], R[j]))) {
                    add("ir.disjoint_missing", "@axiom",
                        std::format("missing witness: req region.disjoint({}, {})", R[i], R[j]));
                }
            }
        }
        uint32_t min_align = 0;
        for (const std::string& r : R) {
            uint64_t best = 0;
            for (const auto& [n, k] : aligns) {
                if (n == r) best = std::max(best, k);
            }
            if (best == 0) {
                add("ir.align_missing", "@axiom",
                    std::format("missing witness: req proof.align({}, >={})", r, is_sealed(r) ? 4 : 32));
            } else {
                min_align = (min_align == 0) ? uint32_t(best) : std::min(min_align, uint32_t(best));
            }
        }
        res.contract.min_align = min_align;
    }

    // ---- @topology --------------------------------------------------------------------
    if (const Directive* t = ir.find("topology")) {
        if (!t->has_block || t->body.empty()) add("ir.topology", "@topology", "@topology requires a non-empty block");
    }

    // ---- @wave: every wave.loop carries proof.terminates + proof.affine_bounds --------
    if (const Directive* w = ir.find("wave")) {
        if (!w->has_block) add("ir.wave_block", "@wave", "@wave requires a block");
        auto walk = [&](auto&& self, const std::vector<Stmt>& body) -> void {
            for (const Stmt& s : body) {
                if (starts_with(s.head, "proof.affine_bounds(")) {
                    auto c = parse_call(s.head);
                    if (!c || c->args.size() != 1 || !valid_affine_bounds_expr(c->args[0])) {
                        add("ir.affine_bounds", "@wave: " + s.head, "valid proof.affine_bounds(<expr> < <bound>) expected");
                    } else {
                        ++res.contract.affine_bounds;
                    }
                } else if (starts_with(s.head, "proof.terminates(")) {
                    auto c = parse_call(s.head);
                    if (!c || c->args.size() != 1 || !starts_with(c->args[0], "steps = ") ||
                        !valid_trip_count_expr(std::string_view(c->args[0]).substr(8))) {
                        add("ir.terminates", "@wave: " + s.head, "valid non-negative proof.terminates(steps = <expr>) expected");
                    } else {
                        ++res.contract.terminates;
                    }
                }
                // Counted loops: template units use `wave.loop`, generic @wave SSA units `wave.for`.
                const bool counted = starts_with(s.head, "wave.loop ") || starts_with(s.head, "wave.for ");
                if (counted) {
                    const std::string_view kw = starts_with(s.head, "wave.for ") ? "wave.for" : "wave.loop";
                    ++res.contract.wave_loops;
                    bool term = false, aff = false;
                    for (const Stmt& c : s.body) {
                        term = term || starts_with(c.head, "proof.terminates(");
                        aff = aff || starts_with(c.head, "proof.affine_bounds(");
                    }
                    if (!s.has_block || !term) {
                        add("ir.loop_terminates_missing", "@wave: " + s.head, std::format("{} lacks proof.terminates witness", kw));
                    }
                    if (!s.has_block || !aff) {
                        add("ir.loop_affine_missing", "@wave: " + s.head, std::format("{} lacks proof.affine_bounds witness", kw));
                    }
                }
                self(self, s.body);
            }
        };
        walk(walk, w->body);
        if (res.contract.wave_loops == 0) add("ir.wave_loop_missing", "@wave", "no wave.loop / wave.for found");
        if (res.contract.affine_bounds == 0) add("ir.affine_missing", "@wave", "no proof.affine_bounds witness");
        if (res.contract.terminates == 0) add("ir.terminates_missing", "@wave", "no proof.terminates witness");
    }

    // ---- @silicon[target] ---------------------------------------------------------------
    if (const Directive* si = ir.find("silicon")) {
        res.contract.silicon_target = si->target;
        if (si->target != kHostSiliconTarget) {
            add("ir.silicon_target", "@silicon",
                std::format("target '{}' is not this host ({})", si->target, kHostSiliconTarget));
        }
        if (!si->has_block) add("ir.silicon_block", "@silicon", "@silicon requires a block");
        size_t reg_graph = 0, hazard = 0, tmpl = 0, lower = 0, align = 0;
        for (const Stmt& s : si->body) {
            if (starts_with(s.head, "abi.reg_graph ")) {
                ++reg_graph;
                collect_declared_regs(s.head, res.contract.allowed_gprs, res.contract.allowed_vecs);
                for (const std::string& t : ident_tokens(s.head)) {
                    if (t == "win64_nonvolatile") continue;  // the preserve(...) set name
                    if (is_win64_nonvolatile_name(t)) {
                        add("ir.abi_nonvolatile", "@silicon: abi.reg_graph",
                            std::format("register '{}' is Win64 non-volatile; leaf units may only use volatiles", t));
                    }
                }
                if (s.head.find("preserve(win64_nonvolatile)") == std::string::npos) {
                    add("ir.abi_preserve", "@silicon: abi.reg_graph", "must declare preserve(win64_nonvolatile)");
                }
            } else if (starts_with(s.head, "proof.hazard_free(")) {
                ++hazard;
                auto c = parse_call(s.head);
                static constexpr std::string_view kRequired[] = {"no_syscall",         "no_rowhammer",
                                                                 "no_evex",            "no_indirect_branch",
                                                                 "vzeroupper_before_ret", "wx_cfi"};
                for (auto r : kRequired) {
                    if (!c || std::find(c->args.begin(), c->args.end(), r) == c->args.end()) {
                        add("ir.hazard_free", "@silicon: proof.hazard_free",
                            std::format("missing hazard obligation '{}'", r));
                    }
                }
            } else if (starts_with(s.head, "uop.template(")) {
                ++tmpl;
                if (auto c = parse_call(s.head); c && c->args.size() == 1) res.contract.uop_template = c->args[0];
                else add("ir.uop_template", "@silicon", "uop.template(<name>) expected");
            } else if (starts_with(s.head, "uop.lower(")) {
                ++lower;
                if (auto c = parse_call(s.head); c && c->args.size() == 1 && c->args[0] == "wave_ssa") {
                    res.contract.lowering = c->args[0];
                } else {
                    add("ir.uop_lower", "@silicon", "uop.lower(wave_ssa) expected");
                }
            } else if (starts_with(s.head, "code.dsb_align(")) {
                ++align;
                auto c = parse_call(s.head);
                const auto k = (c && c->args.size() == 1) ? parse_uint(c->args[0]) : std::nullopt;
                if (!k || (*k != 32 && *k != 64)) add("ir.dsb_align", "@silicon", "code.dsb_align(32|64) expected");
            }
        }
        if (reg_graph != 1) add("ir.abi_reg_graph", "@silicon", "exactly one abi.reg_graph is required");
        if (hazard != 1) add("ir.hazard_free_missing", "@silicon", "exactly one proof.hazard_free(...) is required");
        // Exactly one lowering: a hand-written template OR the generic @wave SSA compiler.
        if (tmpl + lower != 1) {
            add("ir.uop_template_missing", "@silicon",
                "exactly one of uop.template(<name>) or uop.lower(wave_ssa) is required");
        }
        if (align != 1) add("ir.dsb_align_missing", "@silicon", "exactly one code.dsb_align(...) is required");
    }

    res.ok = D.empty();
    return res;
}

// =====================================================================================
// 2. Independent x86-64 machine-code decoder & hazard filter
// =====================================================================================
enum class Flow : uint8_t { Seq, Jcc, Jmp, Ret };

struct DecodedInst {
    size_t offset = 0;
    size_t length = 0;
    std::string mnemonic;
    bool vex = false;
    bool vex_l = false;        // 256-bit VEX instruction
    bool clears_upper = false; // vzeroupper / vzeroall
    Flow flow = Flow::Seq;
    int64_t target = -1;       // relative branch target (Jcc/Jmp)
};

struct VerificationCertificate {
    Digest sha256_code{};
    Digest sha256_ir{};
    uint64_t code_size = 0;
    uint64_t inst_count = 0;
    uint16_t used_gprs = 0;
    uint16_t used_vecs = 0;
    bool writes_memory = false;
    bool verified = false;
    std::vector<Diagnostic> diagnostics;
    std::vector<DecodedInst> listing;  // the TCB's own decode (for provenance cross-check)
    Digest cert_digest{};              // SHA-256 binding of all fields above
};

inline Digest compute_cert_digest(const VerificationCertificate& c) {
    Sha256 h;
    h.update("JOT-CERT/2");
    h.update(c.sha256_code);
    h.update(c.sha256_ir);
    h.update_u64(c.code_size);
    h.update_u64(c.inst_count);
    h.update_u32(uint32_t(c.used_gprs) | (uint32_t(c.used_vecs) << 16));
    h.update_u8(c.writes_memory ? 1 : 0);
    h.update_u8(c.verified ? 1 : 0);
    h.update_u32(static_cast<uint32_t>(c.diagnostics.size()));
    for (const Diagnostic& d : c.diagnostics) {
        ir_detail::hash_str(h, d.code);
        ir_detail::hash_str(h, d.where);
        ir_detail::hash_str(h, d.message);
    }
    h.update_u32(static_cast<uint32_t>(c.listing.size()));
    for (const DecodedInst& i : c.listing) {
        h.update_u64(i.offset);
        h.update_u64(i.length);
        ir_detail::hash_str(h, i.mnemonic);
        h.update_u8((i.vex ? 1u : 0u) | (i.vex_l ? 2u : 0u) | (i.clears_upper ? 4u : 0u));
        h.update_u8(static_cast<uint8_t>(i.flow));
        h.update_u64(static_cast<uint64_t>(i.target));
    }
    return h.finish();
}

namespace tcb_detail {

enum class RK : uint8_t { None, Gpr, Vec, Ext };  // Ext: ModRM.reg is an opcode extension
enum class RmReq : uint8_t { Any, RegOnly, MemOnly };
enum class LReq : uint8_t { Any, L0, L1 };
enum class WReq : uint8_t { Any, W0, W1 };

struct VexOp {
    uint8_t map, pp, op;
    LReq l;
    WReq w;
    RK reg, vvvv, rm;
    RmReq rmreq;
    bool imm8;
    bool is4;            // imm8[7:4] names a vector register (vblendv*)
    uint8_t ext_mask;    // allowed /digit set for RK::Ext
    const char* name;
    const char* name_w1; // mnemonic when VEX.W=1 (nullptr: same)
};

using enum RK;
inline constexpr RmReq kAnyRm = RmReq::Any, kRegRm = RmReq::RegOnly, kMemRm = RmReq::MemOnly;
inline constexpr LReq kLany = LReq::Any, kL0 = LReq::L0, kL1 = LReq::L1;
inline constexpr WReq kWany = WReq::Any, kW0 = WReq::W0, kW1 = WReq::W1;

// The complete VEX whitelist (map: 1=0F, 2=0F38, 3=0F3A; pp: 0=none, 1=66, 2=F3, 3=F2).
inline constexpr VexOp kVexOps[] = {
    // ---- map 0F: moves -------------------------------------------------------------
    {1, 0, 0x10, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovups", nullptr},
    {1, 0, 0x11, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovups", nullptr},
    {1, 1, 0x10, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovupd", nullptr},
    {1, 1, 0x11, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovupd", nullptr},
    {1, 0, 0x28, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovaps", nullptr},
    {1, 0, 0x29, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovaps", nullptr},
    {1, 1, 0x28, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovapd", nullptr},
    {1, 1, 0x29, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovapd", nullptr},
    {1, 1, 0x6F, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovdqa", nullptr},
    {1, 1, 0x7F, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovdqa", nullptr},
    {1, 2, 0x6F, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovdqu", nullptr},
    {1, 2, 0x7F, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovdqu", nullptr},
    // vmovss (VEX.LIG.F3.0F.WIG 10/11): register form merges through VEX.vvvv; the memory
    // forms require vvvv=1111b (#UD otherwise) -- enforced in decode_vex().
    {1, 2, 0x10, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmovss", nullptr},
    {1, 2, 0x11, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmovss", nullptr},
    {1, 1, 0x6E, kL0, kWany, Vec, None, Gpr, kAnyRm, false, false, 0, "vmovd", "vmovq"},
    {1, 1, 0x7E, kL0, kWany, Vec, None, Gpr, kAnyRm, false, false, 0, "vmovd", "vmovq"},
    {1, 0, 0x50, kLany, kWany, Gpr, None, Vec, kRegRm, false, false, 0, "vmovmskps", nullptr},
    {1, 1, 0x50, kLany, kWany, Gpr, None, Vec, kRegRm, false, false, 0, "vmovmskpd", nullptr},
    // ---- map 0F: packed / scalar FP arithmetic ---------------------------------------
    {1, 0, 0x51, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vsqrtps", nullptr},
    {1, 1, 0x51, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vsqrtpd", nullptr},
    {1, 2, 0x51, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vsqrtss", nullptr},
    {1, 3, 0x51, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vsqrtsd", nullptr},
    {1, 0, 0x54, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vandps", nullptr},
    {1, 1, 0x54, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vandpd", nullptr},
    {1, 0, 0x55, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vandnps", nullptr},
    {1, 1, 0x55, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vandnpd", nullptr},
    {1, 0, 0x56, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vorps", nullptr},
    {1, 1, 0x56, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vorpd", nullptr},
    {1, 0, 0x57, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vxorps", nullptr},
    {1, 1, 0x57, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vxorpd", nullptr},
    {1, 0, 0x58, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vaddps", nullptr},
    {1, 1, 0x58, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vaddpd", nullptr},
    {1, 2, 0x58, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vaddss", nullptr},
    {1, 3, 0x58, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vaddsd", nullptr},
    {1, 0, 0x59, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmulps", nullptr},
    {1, 1, 0x59, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmulpd", nullptr},
    {1, 2, 0x59, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmulss", nullptr},
    {1, 3, 0x59, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmulsd", nullptr},
    {1, 0, 0x5C, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vsubps", nullptr},
    {1, 1, 0x5C, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vsubpd", nullptr},
    {1, 2, 0x5C, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vsubss", nullptr},
    {1, 3, 0x5C, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vsubsd", nullptr},
    {1, 0, 0x5D, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vminps", nullptr},
    {1, 1, 0x5D, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vminpd", nullptr},
    {1, 2, 0x5D, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vminss", nullptr},
    {1, 3, 0x5D, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vminsd", nullptr},
    {1, 0, 0x5E, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vdivps", nullptr},
    {1, 1, 0x5E, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vdivpd", nullptr},
    {1, 2, 0x5E, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vdivss", nullptr},
    {1, 3, 0x5E, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vdivsd", nullptr},
    {1, 0, 0x5F, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmaxps", nullptr},
    {1, 1, 0x5F, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmaxpd", nullptr},
    {1, 2, 0x5F, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmaxss", nullptr},
    {1, 3, 0x5F, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmaxsd", nullptr},
    {1, 0, 0x5B, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vcvtdq2ps", nullptr},
    {1, 1, 0x5B, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vcvtps2dq", nullptr},
    {1, 2, 0x5B, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vcvttps2dq", nullptr},
    {1, 0, 0x14, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vunpcklps", nullptr},
    {1, 0, 0x15, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vunpckhps", nullptr},
    {1, 0, 0x2E, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vucomiss", nullptr},
    {1, 0, 0x2F, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vcomiss", nullptr},
    {1, 0, 0xC2, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vcmpps", nullptr},
    {1, 1, 0xC2, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vcmppd", nullptr},
    {1, 2, 0xC2, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vcmpss", nullptr},
    {1, 3, 0xC2, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vcmpsd", nullptr},
    {1, 0, 0xC6, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vshufps", nullptr},
    {1, 1, 0xC6, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vshufpd", nullptr},
    // ---- map 0F: packed integer --------------------------------------------------------
    {1, 1, 0x70, kLany, kWany, Vec, None, Vec, kAnyRm, true, false, 0, "vpshufd", nullptr},
    {1, 1, 0x72, kLany, kWany, Ext, Vec, Vec, kRegRm, true, false, (1u << 2) | (1u << 4) | (1u << 6), "vpsrld/vpsrad/vpslld", nullptr},
    {1, 1, 0x66, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpcmpgtd", nullptr},
    {1, 1, 0x76, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpcmpeqd", nullptr},
    {1, 1, 0xFE, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpaddd", nullptr},
    {1, 1, 0xFA, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpsubd", nullptr},
    {1, 1, 0xDB, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpand", nullptr},
    {1, 1, 0xDF, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpandn", nullptr},
    {1, 1, 0xEB, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpor", nullptr},
    {1, 1, 0xEF, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpxor", nullptr},
    // ---- map 0F38 ----------------------------------------------------------------------
    {2, 1, 0x0C, kLany, kW0, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpermilps", nullptr},
    {2, 1, 0x16, kL1, kW0, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpermps", nullptr},
    {2, 1, 0x36, kL1, kW0, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpermd", nullptr},
    {2, 1, 0x18, kLany, kW0, Vec, None, Vec, kAnyRm, false, false, 0, "vbroadcastss", nullptr},
    {2, 1, 0x19, kL1, kW0, Vec, None, Vec, kAnyRm, false, false, 0, "vbroadcastsd", nullptr},
    {2, 1, 0x58, kLany, kW0, Vec, None, Vec, kAnyRm, false, false, 0, "vpbroadcastd", nullptr},
    {2, 1, 0x2C, kLany, kW0, Vec, Vec, Vec, kMemRm, false, false, 0, "vmaskmovps", nullptr},
    {2, 1, 0x2D, kLany, kW0, Vec, Vec, Vec, kMemRm, false, false, 0, "vmaskmovpd", nullptr},
    {2, 1, 0x2E, kLany, kW0, Vec, Vec, Vec, kMemRm, false, false, 0, "vmaskmovps", nullptr},
    {2, 1, 0x2F, kLany, kW0, Vec, Vec, Vec, kMemRm, false, false, 0, "vmaskmovpd", nullptr},
    {2, 1, 0x8C, kLany, kWany, Vec, Vec, Vec, kMemRm, false, false, 0, "vpmaskmovd", "vpmaskmovq"},
    {2, 1, 0x8E, kLany, kWany, Vec, Vec, Vec, kMemRm, false, false, 0, "vpmaskmovd", "vpmaskmovq"},
    {2, 1, 0x31, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vpmovzxbd", nullptr},
    {2, 1, 0x21, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vpmovsxbd", nullptr},
    {2, 1, 0x40, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpmulld", nullptr},
    {2, 1, 0x1E, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vpabsd", nullptr},
    {2, 1, 0x98, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmadd132ps", "vfmadd132pd"},
    {2, 1, 0xA8, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmadd213ps", "vfmadd213pd"},
    {2, 1, 0xB8, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmadd231ps", "vfmadd231pd"},
    {2, 1, 0x99, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmadd132ss", "vfmadd132sd"},
    {2, 1, 0xA9, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmadd213ss", "vfmadd213sd"},
    {2, 1, 0xB9, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmadd231ss", "vfmadd231sd"},
    {2, 1, 0x9A, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmsub132ps", "vfmsub132pd"},
    {2, 1, 0xAA, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmsub213ps", "vfmsub213pd"},
    {2, 1, 0xBA, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmsub231ps", "vfmsub231pd"},
    {2, 1, 0x9C, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfnmadd132ps", "vfnmadd132pd"},
    {2, 1, 0xAC, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfnmadd213ps", "vfnmadd213pd"},
    {2, 1, 0xBC, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfnmadd231ps", "vfnmadd231pd"},
    // ---- map 0F38: BMI1/BMI2 general-purpose ops --------------------------------------
    {2, 0, 0xF2, kL0, kWany, Gpr, Gpr, Gpr, kAnyRm, false, false, 0, "andn", nullptr},
    {2, 0, 0xF5, kL0, kWany, Gpr, Gpr, Gpr, kAnyRm, false, false, 0, "bzhi", nullptr},
    {2, 1, 0xF7, kL0, kWany, Gpr, Gpr, Gpr, kAnyRm, false, false, 0, "shlx", nullptr},
    {2, 2, 0xF7, kL0, kWany, Gpr, Gpr, Gpr, kAnyRm, false, false, 0, "sarx", nullptr},
    {2, 3, 0xF7, kL0, kWany, Gpr, Gpr, Gpr, kAnyRm, false, false, 0, "shrx", nullptr},
    // ---- map 0F3A (all take imm8) -------------------------------------------------------
    {3, 1, 0x04, kLany, kW0, Vec, None, Vec, kAnyRm, true, false, 0, "vpermilps", nullptr},
    {3, 1, 0x06, kL1, kW0, Vec, Vec, Vec, kAnyRm, true, false, 0, "vperm2f128", nullptr},
    {3, 1, 0x0C, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vblendps", nullptr},
    {3, 1, 0x18, kL1, kW0, Vec, Vec, Vec, kAnyRm, true, false, 0, "vinsertf128", nullptr},
    {3, 1, 0x19, kL1, kW0, Vec, None, Vec, kAnyRm, true, false, 0, "vextractf128", nullptr},
    {3, 1, 0x38, kL1, kW0, Vec, Vec, Vec, kAnyRm, true, false, 0, "vinserti128", nullptr},
    {3, 1, 0x39, kL1, kW0, Vec, None, Vec, kAnyRm, true, false, 0, "vextracti128", nullptr},
    {3, 1, 0x46, kL1, kW0, Vec, Vec, Vec, kAnyRm, true, false, 0, "vperm2i128", nullptr},
    {3, 1, 0x00, kL1, kW1, Vec, None, Vec, kAnyRm, true, false, 0, "vpermq", nullptr},
    {3, 1, 0x01, kL1, kW1, Vec, None, Vec, kAnyRm, true, false, 0, "vpermpd", nullptr},
    {3, 1, 0x4A, kLany, kW0, Vec, Vec, Vec, kAnyRm, true, true, 0, "vblendvps", nullptr},
    {3, 1, 0x4B, kLany, kW0, Vec, Vec, Vec, kAnyRm, true, true, 0, "vblendvpd", nullptr},
};

inline const VexOp* find_vex(uint8_t map, uint8_t pp, uint8_t op) {
    for (const VexOp& v : kVexOps) {
        if (v.map == map && v.pp == pp && v.op == op) return &v;
    }
    return nullptr;
}

inline bool gpr_nonvolatile(unsigned r) {
    return r == 3 || r == 4 || r == 5 || r == 6 || r == 7 || r >= 12;
}
inline bool vec_nonvolatile(unsigned r) { return r >= 6; }

inline constexpr const char* kGpr64[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                           "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};

class Decoder {
public:
    explicit Decoder(std::span<const uint8_t> code) : code_(code) {}

    std::vector<DecodedInst> insts;
    std::vector<Diagnostic> diags;
    bool fatal = false;
    bool ymm_used = false;
    bool writes_mem = false;
    uint16_t used_gprs = 0;
    uint16_t used_vecs = 0;

    void run() {
        size_t off = 0;
        while (off < code_.size()) {
            const size_t len = decode_at(off);
            if (len == 0) {
                fatal = true;
                return;
            }
            off += len;
        }
    }

private:
    std::span<const uint8_t> code_;

    // Per-instruction scratch state.
    size_t off_ = 0, p_ = 0;
    DecodedInst cur_;

    void diag(std::string code, std::string msg) {
        diags.push_back(Diagnostic{std::move(code), std::format("pc=0x{:04x}", off_), std::move(msg)});
    }
    size_t reject(std::string code, std::string msg) {
        diag(std::move(code), std::move(msg));
        return 0;
    }
    bool avail(size_t k) const { return p_ + k <= code_.size(); }

    void use_gpr(unsigned r) {
        used_gprs |= uint16_t(1u << (r & 15u));
        if (gpr_nonvolatile(r)) {
            diag("abi.nonvolatile_reg",
                 std::format("{}: references Win64 non-volatile register {}", cur_.mnemonic, kGpr64[r & 15]));
        }
    }
    void use_vec(unsigned r) {
        used_vecs |= uint16_t(1u << (r & 15u));
        if (vec_nonvolatile(r)) {
            diag("abi.nonvolatile_reg",
                 std::format("{}: references Win64 non-volatile register xmm/ymm{}", cur_.mnemonic, r));
        }
    }

    struct ModRM {
        uint8_t mod = 0, reg = 0, rm = 0;
        bool is_mem = false;
    };

    // Decodes ModRM/SIB/displacement. Records base/index (and rm register) usage.
    // Returns false (with a diagnostic) on truncation or forbidden forms.
    bool modrm(ModRM& m, unsigned R, unsigned X, unsigned B, RK rm_kind, RmReq req) {
        if (!avail(1)) return reject_b("decode.truncated", "truncated ModRM");
        const uint8_t b = code_[p_++];
        m.mod = uint8_t(b >> 6);
        m.reg = uint8_t(((b >> 3) & 7) | (R << 3));
        m.rm = uint8_t(b & 7);
        m.is_mem = (m.mod != 3);
        if (!m.is_mem) {
            if (req == RmReq::MemOnly) return reject_b("decode.ud", std::format("{}: register form is #UD", cur_.mnemonic));
            const unsigned r = m.rm | (B << 3);
            if (rm_kind == RK::Vec) use_vec(r);
            else use_gpr(r);
            return true;
        }
        if (req == RmReq::RegOnly) return reject_b("decode.ud", std::format("{}: memory form is #UD", cur_.mnemonic));
        size_t disp = (m.mod == 1) ? 1 : (m.mod == 2) ? 4 : 0;
        if (m.rm == 4) {
            if (!avail(1)) return reject_b("decode.truncated", "truncated SIB");
            const uint8_t sib = code_[p_++];
            const unsigned base = sib & 7u;
            const unsigned index = ((sib >> 3) & 7u) | (X << 3);
            if (index != 4) use_gpr(index);  // index field 100b without REX.X means "no index"
            if (base == 5 && m.mod == 0) disp = 4;  // [index*s + disp32], no base
            else use_gpr(base | (B << 3));
        } else if (m.rm == 5 && m.mod == 0) {
            diag("decode.rip_relative",
                 std::format("{}: RIP-relative operand (data must never live inside a code unit)", cur_.mnemonic));
            disp = 4;
        } else {
            use_gpr(m.rm | (B << 3));
        }
        if (!avail(disp)) return reject_b("decode.truncated", "truncated displacement");
        p_ += disp;
        return true;
    }
    bool reject_b(std::string code, std::string msg) {
        diag(std::move(code), std::move(msg));
        return false;
    }

    // VSIB ModRM/SIB/displacement (vgatherdps). Separate from modrm(): here SIB.index names a
    // VECTOR register (index 100b is xmm4/ymm4, never "no index"), and every form is checked:
    //   * ModRM.mod != 3 and ModRM.rm == 100b (a SIB byte is mandatory)        else #UD
    //   * vsib = SIB.index | VEX.X << 3 is always a vector-register use (>= 6: Win64 non-volatile)
    //   * mod == 0 with SIB.base == 101b (no base, absolute disp32) is rejected: every gather
    //     must be relative to a verified base GPR
    bool modrm_vsib(ModRM& m, unsigned R, unsigned X, unsigned B, unsigned& vsib_idx) {
        if (!avail(1)) return reject_b("decode.truncated", "truncated ModRM");
        const uint8_t b = code_[p_++];
        m.mod = uint8_t(b >> 6);
        m.reg = uint8_t(((b >> 3) & 7) | (R << 3));
        m.rm = uint8_t(b & 7);
        m.is_mem = (m.mod != 3);
        if (m.mod == 3 || m.rm != 4) {
            return reject_b("decode.ud",
                            std::format("#UD: {} requires a VSIB memory operand (ModRM.mod != 11b, ModRM.rm == 100b)", cur_.mnemonic));
        }
        if (!avail(1)) return reject_b("decode.truncated", "truncated VSIB byte");
        const uint8_t sib = code_[p_++];
        vsib_idx = ((sib >> 3) & 7u) | (X << 3);
        use_vec(vsib_idx);
        const unsigned base = sib & 7u;
        if (m.mod == 0 && base == 5) {
            return reject_b("decode.vsib_no_base",
                            std::format("{}: VSIB without a base register (absolute disp32) is outside the verified subset", cur_.mnemonic));
        }
        use_gpr(base | (B << 3));
        const size_t disp = (m.mod == 1) ? 1 : (m.mod == 2) ? 4 : 0;
        if (!avail(disp)) return reject_b("decode.truncated", "truncated displacement");
        p_ += disp;
        return true;
    }

    // vgatherdps (VEX.128/256.66.0F38.W0 92 /r): dst = ModRM.reg, mask = VEX.vvvv, index = VSIB.
    size_t decode_vgatherdps(unsigned R, unsigned X, unsigned B, unsigned W, unsigned vvvv) {
        cur_.mnemonic = "vgatherdps";
        if (W) return reject("decode.vex_unknown", "VEX.W=1 (vgatherdpd) is outside the verified AVX2 subset");
        ModRM m;
        unsigned vsib = 0;
        if (!modrm_vsib(m, R, X, B, vsib)) return 0;
        if (m.reg == vvvv || m.reg == vsib || vvvv == vsib) {
            return reject("decode.ud", "#UD: vgatherdps requires dst != mask != index");
        }
        use_vec(m.reg);
        use_vec(vvvv);
        if (cur_.vex_l) ymm_used = true;
        return finish();
    }

    size_t finish() {
        cur_.length = p_ - off_;
        if (cur_.length > 15) return reject("decode.too_long", "instruction exceeds 15 bytes");
        insts.push_back(cur_);
        return cur_.length;
    }

    bool read_rel(size_t size) {
        if (!avail(size)) return reject_b("decode.truncated", "truncated branch displacement");
        int64_t rel = 0;
        if (size == 1) rel = static_cast<int8_t>(code_[p_]);
        else rel = static_cast<int32_t>(uint32_t(code_[p_]) | (uint32_t(code_[p_ + 1]) << 8) |
                                        (uint32_t(code_[p_ + 2]) << 16) | (uint32_t(code_[p_ + 3]) << 24));
        p_ += size;
        cur_.target = static_cast<int64_t>(p_) + rel;
        return true;
    }

    bool skip_imm(size_t size) {
        if (!avail(size)) return reject_b("decode.truncated", "truncated immediate");
        p_ += size;
        return true;
    }

    size_t decode_at(size_t off) {
        off_ = off;
        p_ = off;
        cur_ = DecodedInst{};
        cur_.offset = off;
        bool o66 = false, f2 = false, f3 = false;
        size_t npfx = 0;
        while (p_ < code_.size()) {
            const uint8_t b = code_[p_];
            if (b == 0x66) {
                if (o66) return reject("decode.prefix", "duplicate 66 prefix");
                o66 = true;
            } else if (b == 0xF2) {
                if (f2) return reject("decode.prefix", "duplicate F2 prefix");
                f2 = true;
            } else if (b == 0xF3) {
                if (f3) return reject("decode.prefix", "duplicate F3 prefix");
                f3 = true;
            } else if (b == 0xF0) {
                return reject("decode.prefix", "LOCK prefix is outside the verified subset");
            } else if (b == 0x26 || b == 0x2E || b == 0x36 || b == 0x3E || b == 0x64 || b == 0x65) {
                return reject("decode.prefix", "segment-override prefix is outside the verified subset");
            } else if (b == 0x67) {
                return reject("decode.prefix", "address-size prefix is outside the verified subset");
            } else {
                break;
            }
            ++p_;
            ++npfx;
        }
        if (f2 && f3) return reject("decode.prefix", "conflicting F2/F3 prefixes");
        if (p_ >= code_.size()) return reject("decode.truncated", "instruction truncated after prefixes");
        uint8_t rex = 0;
        if ((code_[p_] & 0xF0) == 0x40) {
            rex = code_[p_++];
            if (p_ >= code_.size()) return reject("decode.truncated", "instruction truncated after REX");
        }
        const uint8_t op = code_[p_];
        if (op == 0x62) {
            return reject("hazard.evex", "EVEX (0x62) encoding: AVX-512 is forbidden on x86_64.avx2_golden_cove");
        }
        if ((op & 0xF0) == 0x40) return reject("decode.rex", "REX prefix must immediately precede the opcode (double REX)");
        if (rex && (op == 0x66 || op == 0xF2 || op == 0xF3 || op == 0xF0)) {
            return reject("decode.rex", "legacy prefix after REX (REX must immediately precede the opcode)");
        }
        if (op == 0xC4 || op == 0xC5) {
            if (npfx != 0 || rex != 0) return reject("decode.vex", "#UD: legacy or REX prefix before VEX");
            return decode_vex();
        }
        return decode_legacy(rex, o66, f2, f3);
    }

    // ------------------------------------------------------------------------------
    size_t decode_vex() {
        const uint8_t esc = code_[p_];
        unsigned R = 0, X = 0, B = 0, W = 0, map = 1, vvvv = 0, L = 0, pp = 0;
        cur_.vex = true;
        if (esc == 0xC5) {
            if (!avail(3)) return reject("decode.truncated", "truncated VEX2");
            const uint8_t v1 = code_[p_ + 1];
            R = ((v1 >> 7) & 1u) ^ 1u;
            vvvv = (~unsigned(v1) >> 3) & 15u;
            L = (v1 >> 2) & 1u;
            pp = v1 & 3u;
            p_ += 2;
        } else {
            if (!avail(4)) return reject("decode.truncated", "truncated VEX3");
            const uint8_t v1 = code_[p_ + 1];
            const uint8_t v2 = code_[p_ + 2];
            R = ((v1 >> 7) & 1u) ^ 1u;
            X = ((v1 >> 6) & 1u) ^ 1u;
            B = ((v1 >> 5) & 1u) ^ 1u;
            map = v1 & 0x1Fu;
            W = (v2 >> 7) & 1u;
            vvvv = (~unsigned(v2) >> 3) & 15u;
            L = (v2 >> 2) & 1u;
            pp = v2 & 3u;
            p_ += 3;
            if (map < 1 || map > 3) return reject("decode.vex", std::format("VEX map {} is not defined", map));
        }
        const uint8_t opc = code_[p_++];
        cur_.vex_l = (L == 1);
        if (map == 1 && opc == 0x77) {
            if (pp != 0 || vvvv != 0) return reject("decode.ud", "#UD: vzeroupper/vzeroall with pp!=0 or vvvv!=1111b");
            if (L != 0) {
                cur_.mnemonic = "vzeroall";
                return reject("abi.nonvolatile_reg",
                              "vzeroall zeroes Win64 non-volatile xmm6..xmm15; only vzeroupper (VEX.L=0) is allowed");
            }
            cur_.mnemonic = "vzeroupper";
            cur_.clears_upper = true;
            cur_.vex_l = false;  // clears state; never dirties it
            return finish();
        }
        if (map == 2 && pp == 1 && opc == 0x92) return decode_vgatherdps(R, X, B, W, vvvv);
        const VexOp* e = find_vex(uint8_t(map), uint8_t(pp), opc);
        if (!e) {
            return reject("decode.vex_unknown",
                          std::format("VEX map={} pp={} opcode=0x{:02x} is outside the verified AVX2/FMA3 subset", map, pp, opc));
        }
        cur_.mnemonic = (W && e->name_w1) ? e->name_w1 : e->name;
        if ((e->l == LReq::L0 && L) || (e->l == LReq::L1 && !L)) {
            return reject("decode.ud", std::format("#UD: {} with VEX.L={}", cur_.mnemonic, L));
        }
        if ((e->w == WReq::W0 && W) || (e->w == WReq::W1 && !W)) {
            return reject("decode.ud", std::format("#UD: {} with VEX.W={}", cur_.mnemonic, W));
        }
        if (e->vvvv == RK::None && vvvv != 0) {
            return reject("decode.ud", std::format("#UD: {} requires VEX.vvvv=1111b", cur_.mnemonic));
        }
        ModRM m;
        if (!modrm(m, R, X, B, e->rm, e->rmreq)) return 0;
        const bool scalar_move_mem = map == 1 && pp == 2 && (opc == 0x10 || opc == 0x11) && m.is_mem;
        if (scalar_move_mem && vvvv != 0) {
            return reject("decode.ud", std::format("#UD: {} memory form requires VEX.vvvv=1111b", cur_.mnemonic));
        }
        // Track VEX memory stores (vmovups/d 0x11, vmovaps/d 0x29, vmovdqa/u 0x7F, vmovd/q 0x7E, vmaskmov* 0x2E/2F/8E)
        if (m.is_mem && ((map == 1 && (opc == 0x11 || opc == 0x29 || opc == 0x7E || opc == 0x7F)) ||
                         (map == 2 && (opc == 0x2E || opc == 0x2F || opc == 0x8E)))) {
            writes_mem = true;
        }
        if (e->reg == RK::Ext) {
            const unsigned digit = m.reg & 7u;
            if (!((e->ext_mask >> digit) & 1u)) {
                return reject("decode.vex_unknown", std::format("{}: /{} is outside the verified subset", e->name, digit));
            }
            cur_.mnemonic = digit == 2 ? "vpsrld" : digit == 4 ? "vpsrad" : "vpslld";
        } else if (e->reg == RK::Vec) {
            use_vec(m.reg);
        } else {
            use_gpr(m.reg);
        }
        if (e->vvvv == RK::Vec && !scalar_move_mem) use_vec(vvvv);
        if (e->vvvv == RK::Gpr) use_gpr(vvvv);
        if (e->imm8) {
            if (!avail(1)) return reject("decode.truncated", "truncated imm8");
            if (e->is4) use_vec(unsigned(code_[p_]) >> 4);
            ++p_;
        }
        if (cur_.vex_l) ymm_used = true;
        return finish();
    }

    // ------------------------------------------------------------------------------
    size_t decode_legacy(uint8_t rex, bool o66, bool f2, bool f3) {
        const unsigned W = (rex >> 3) & 1u, R = (rex >> 2) & 1u, X = (rex >> 1) & 1u, B = rex & 1u;
        const size_t immz = (o66 && !W) ? 2 : 4;
        uint8_t op = code_[p_++];
        // Description filled per opcode.
        bool has_modrm = false;
        RK reg_kind = RK::None;
        RmReq rmreq = RmReq::Any;
        uint8_t ext_mask = 0;          // for RK::Ext: allowed /digits
        size_t imm = 0;                // immediate bytes (after ModRM)
        size_t imm_if_ext0 = 0;        // F6/F7: immediate only for /0
        size_t rel = 0;                // relative displacement bytes
        bool allow66 = true, allowF3 = false;
        int embedded = -1;             // register encoded in the opcode
        const char* const* ext_names = nullptr;
        std::string hazard_code, hazard_msg;

        static constexpr const char* kAlu[8] = {"add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"};
        static constexpr const char* kShift[8] = {"rol", "ror", "rcl", "rcr", "shl", "shr", "sal?", "sar"};
        static constexpr const char* kGrp3[8] = {"test", "test?", "not", "neg", "mul", "imul", "div", "idiv"};
        static constexpr const char* kGrp5[8] = {"inc", "dec", "call", "callf", "jmp", "jmpf", "push", "?"};
        static constexpr const char* kMovExt[8] = {"mov", "?", "?", "?", "?", "?", "?", "?"};
        static constexpr const char* kNopExt[8] = {"nop", "?", "?", "?", "?", "?", "?", "?"};
        static constexpr const char* kPrefetch[8] = {"prefetchnta", "prefetcht0", "prefetcht1", "prefetcht2",
                                                     "?", "?", "?", "?"};
        static constexpr const char* kSetExt[8] = {"setcc", "?", "?", "?", "?", "?", "?", "?"};

        auto hazard = [&](const char* code, std::string msg) {
            hazard_code = code;
            hazard_msg = std::move(msg);
        };

        if (op == 0x0F) {
            if (!avail(1)) return reject("decode.truncated", "truncated two-byte opcode");
            const uint8_t op2 = code_[p_++];
            switch (op2) {
                case 0x05: cur_.mnemonic = "syscall"; hazard("hazard.syscall", "raw syscall forbidden by @cap.grant(none)"); break;
                case 0x34: cur_.mnemonic = "sysenter"; hazard("hazard.syscall", "raw sysenter forbidden by @cap.grant(none)"); break;
                case 0x07: cur_.mnemonic = "sysret"; hazard("hazard.privileged", "privileged sysret"); break;
                case 0x35: cur_.mnemonic = "sysexit"; hazard("hazard.privileged", "privileged sysexit"); break;
                case 0x30: cur_.mnemonic = "wrmsr"; hazard("hazard.privileged", "MSR write (Ring-0 only, never touched)"); break;
                case 0x32: cur_.mnemonic = "rdmsr"; hazard("hazard.privileged", "MSR read (Ring-0 only, never touched)"); break;
                case 0x06: cur_.mnemonic = "clts"; hazard("hazard.privileged", "privileged clts"); break;
                case 0x08: cur_.mnemonic = "invd"; hazard("hazard.privileged", "privileged cache invalidation"); break;
                case 0x09: cur_.mnemonic = "wbinvd"; hazard("hazard.privileged", "privileged cache write-back"); break;
                case 0x0B: cur_.mnemonic = "ud2"; hazard("hazard.trap", "ud2 trap is not allowed in a verified unit"); break;
                case 0x31: cur_.mnemonic = "rdtsc"; hazard("hazard.timer", "timing primitive not permitted in a cap.grant(none) unit"); break;
                case 0xA2: cur_.mnemonic = "cpuid"; hazard("hazard.serializing", "cpuid not permitted in a compute unit"); break;
                case 0x00:
                case 0x01:
                    cur_.mnemonic = op2 == 0 ? "grp6(system)" : "grp7(system)";
                    has_modrm = true;
                    reg_kind = RK::Ext;
                    ext_mask = 0xFF;
                    hazard("hazard.privileged", "system-descriptor / privileged group instruction");
                    break;
                case 0x1F:
                    cur_.mnemonic = "nop";
                    has_modrm = true;
                    reg_kind = RK::Ext;
                    ext_mask = 1u;
                    ext_names = kNopExt;
                    break;
                case 0x18:
                    cur_.mnemonic = "prefetch";
                    has_modrm = true;
                    reg_kind = RK::Ext;
                    ext_mask = 0x0F;
                    ext_names = kPrefetch;
                    rmreq = RmReq::MemOnly;
                    allow66 = false;
                    break;
                case 0xAF: cur_.mnemonic = "imul"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0xB6: cur_.mnemonic = "movzx"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0xB7: cur_.mnemonic = "movzx"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0xBE: cur_.mnemonic = "movsx"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0xBF: cur_.mnemonic = "movsx"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0xB8:
                    if (!f3) return reject("decode.unknown_opcode", "0F B8 without F3 (jmpe) is outside the subset");
                    cur_.mnemonic = "popcnt"; has_modrm = true; reg_kind = RK::Gpr; allowF3 = true;
                    break;
                case 0xBC: cur_.mnemonic = f3 ? "tzcnt" : "bsf"; has_modrm = true; reg_kind = RK::Gpr; allowF3 = true; break;
                case 0xBD: cur_.mnemonic = f3 ? "lzcnt" : "bsr"; has_modrm = true; reg_kind = RK::Gpr; allowF3 = true; break;
                case 0xAE: {
                    // Group 15: needs ModRM to classify.
                    if (!avail(1)) return reject("decode.truncated", "truncated group-15 ModRM");
                    const uint8_t mb = code_[p_];
                    const unsigned mod = mb >> 6, digit = (mb >> 3) & 7u;
                    has_modrm = true;
                    reg_kind = RK::Ext;
                    ext_mask = 0xFF;
                    if (mod == 3) {
                        if (o66 || f2 || f3) return reject("decode.unknown_opcode", "prefixed 0F AE register form is outside the subset");
                        if (digit == 5) cur_.mnemonic = "lfence";
                        else if (digit == 6) cur_.mnemonic = "mfence";
                        else if (digit == 7) cur_.mnemonic = "sfence";
                        else return reject("decode.unknown_opcode", std::format("0F AE /{} register form is outside the subset", digit));
                    } else if (digit == 7) {
                        cur_.mnemonic = o66 ? "clflushopt" : "clflush";
                        hazard("hazard.rowhammer", "cache-line flush is a Rowhammer primitive and is forbidden");
                    } else if (digit == 6 && o66) {
                        cur_.mnemonic = "clwb";
                        hazard("hazard.rowhammer", "cache-line write-back flush is forbidden");
                    } else if ((digit == 2 || digit == 3) && !o66 && !f2 && !f3) {
                        cur_.mnemonic = digit == 2 ? "ldmxcsr" : "stmxcsr";
                        hazard("abi.mxcsr", "MXCSR control bits are Win64 non-volatile; save/restore is not verifiable in the Milestone 0.1 TCB");
                    } else {
                        return reject("decode.unknown_opcode", std::format("0F AE /{} memory form is outside the subset", digit));
                    }
                    allow66 = true;  // only reachable with 66 for clflushopt/clwb (both hazards)
                    break;
                }
                case 0x38:
                case 0x3A:
                    return reject("decode.unknown_opcode", "legacy-SSE three-byte maps are outside the subset (VEX only)");
                default:
                    if (op2 >= 0x40 && op2 <= 0x4F) {
                        cur_.mnemonic = "cmovcc"; has_modrm = true; reg_kind = RK::Gpr;
                    } else if (op2 >= 0x80 && op2 <= 0x8F) {
                        cur_.mnemonic = "jcc"; rel = 4; cur_.flow = Flow::Jcc; allow66 = false;
                    } else if (op2 >= 0x90 && op2 <= 0x9F) {
                        cur_.mnemonic = "setcc"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 1u; ext_names = kSetExt;
                    } else if (op2 >= 0xC8 && op2 <= 0xCF) {
                        cur_.mnemonic = "bswap"; embedded = (op2 & 7) | int(B << 3); allow66 = false;
                    } else {
                        return reject("decode.unknown_opcode",
                                      std::format("opcode 0F {:02x} is outside the verified subset", op2));
                    }
            }
        } else if (op < 0x40 && (op & 7u) <= 5u) {
            cur_.mnemonic = kAlu[op >> 3];
            switch (op & 7u) {
                case 0: case 1: case 2: case 3: has_modrm = true; reg_kind = RK::Gpr; break;
                case 4: imm = 1; break;
                default: imm = immz; break;
            }
        } else {
            switch (op) {
                case 0x63: cur_.mnemonic = "movsxd"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0x69: cur_.mnemonic = "imul"; has_modrm = true; reg_kind = RK::Gpr; imm = immz; break;
                case 0x6B: cur_.mnemonic = "imul"; has_modrm = true; reg_kind = RK::Gpr; imm = 1; break;
                case 0x80: cur_.mnemonic = "grp1"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0xFF; ext_names = kAlu; imm = 1; break;
                case 0x81: cur_.mnemonic = "grp1"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0xFF; ext_names = kAlu; imm = immz; break;
                case 0x83: cur_.mnemonic = "grp1"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0xFF; ext_names = kAlu; imm = 1; break;
                case 0x84: case 0x85: cur_.mnemonic = "test"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0x86: case 0x87: cur_.mnemonic = "xchg"; has_modrm = true; reg_kind = RK::Gpr; rmreq = RmReq::RegOnly; break;
                case 0x88: case 0x89: case 0x8A: case 0x8B: cur_.mnemonic = "mov"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0x8D: cur_.mnemonic = "lea"; has_modrm = true; reg_kind = RK::Gpr; rmreq = RmReq::MemOnly; break;
                case 0x90:
                    if (f3) { cur_.mnemonic = "pause"; allowF3 = true; }
                    else if (B) { cur_.mnemonic = "xchg"; embedded = 8; }
                    else cur_.mnemonic = "nop";
                    break;
                case 0x98: cur_.mnemonic = W ? "cdqe" : "cwde"; break;
                case 0x99: cur_.mnemonic = W ? "cqo" : "cdq"; break;
                case 0xA8: cur_.mnemonic = "test"; imm = 1; break;
                case 0xA9: cur_.mnemonic = "test"; imm = immz; break;
                case 0xC0: case 0xC1: cur_.mnemonic = "shift"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0xBF; ext_names = kShift; imm = 1; break;
                case 0xD0: case 0xD1: case 0xD2: case 0xD3: cur_.mnemonic = "shift"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0xBF; ext_names = kShift; break;
                case 0xC3: cur_.mnemonic = "ret"; cur_.flow = Flow::Ret; allow66 = false; break;
                case 0xC6: cur_.mnemonic = "mov"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 1u; ext_names = kMovExt; imm = 1; break;
                case 0xC7: cur_.mnemonic = "mov"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 1u; ext_names = kMovExt; imm = immz; break;
                case 0xE9: cur_.mnemonic = "jmp"; rel = 4; cur_.flow = Flow::Jmp; allow66 = false; break;
                case 0xEB: cur_.mnemonic = "jmp"; rel = 1; cur_.flow = Flow::Jmp; allow66 = false; break;
                case 0xE8: cur_.mnemonic = "call"; rel = 4; allow66 = false; hazard("abi.call", "call (stack push) is forbidden in a zero-spill leaf unit"); break;
                case 0xF6: cur_.mnemonic = "grp3"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0x3D; ext_names = kGrp3; imm_if_ext0 = 1; break;
                case 0xF7: cur_.mnemonic = "grp3"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0x3D; ext_names = kGrp3; imm_if_ext0 = immz; break;
                case 0xFE: cur_.mnemonic = "grp4"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0x03; ext_names = kGrp5; break;
                case 0xFF: cur_.mnemonic = "grp5"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0x7F; ext_names = kGrp5; break;
                // ---- hard hazards (length known: keep decoding to report everything) ----
                case 0xCC: cur_.mnemonic = "int3"; hazard("hazard.int", "software interrupt int3"); break;
                case 0xCD: cur_.mnemonic = "int"; imm = 1; hazard("hazard.int", "software interrupt int imm8"); break;
                case 0xCE: cur_.mnemonic = "into"; hazard("hazard.int", "software interrupt into"); break;
                case 0xF4: cur_.mnemonic = "hlt"; hazard("hazard.privileged", "privileged hlt"); break;
                case 0xFA: cur_.mnemonic = "cli"; hazard("hazard.privileged", "interrupt-flag manipulation (cli)"); break;
                case 0xFB: cur_.mnemonic = "sti"; hazard("hazard.privileged", "interrupt-flag manipulation (sti)"); break;
                case 0xE4: case 0xE5: cur_.mnemonic = "in"; imm = 1; hazard("hazard.io", "port I/O forbidden by @cap.grant(none)"); break;
                case 0xE6: case 0xE7: cur_.mnemonic = "out"; imm = 1; hazard("hazard.io", "port I/O forbidden by @cap.grant(none)"); break;
                case 0xEC: case 0xED: cur_.mnemonic = "in"; hazard("hazard.io", "port I/O forbidden by @cap.grant(none)"); break;
                case 0xEE: case 0xEF: cur_.mnemonic = "out"; hazard("hazard.io", "port I/O forbidden by @cap.grant(none)"); break;
                default:
                    if (op >= 0x70 && op <= 0x7F) {
                        cur_.mnemonic = "jcc"; rel = 1; cur_.flow = Flow::Jcc; allow66 = false;
                    } else if (op >= 0x91 && op <= 0x97) {
                        cur_.mnemonic = "xchg"; embedded = (op & 7) | int(B << 3);
                    } else if (op >= 0xB0 && op <= 0xB7) {
                        cur_.mnemonic = "mov"; embedded = (op & 7) | int(B << 3); imm = 1;
                    } else if (op >= 0xB8 && op <= 0xBF) {
                        cur_.mnemonic = "mov"; embedded = (op & 7) | int(B << 3); imm = W ? 8 : immz;
                    } else if ((op >= 0x50 && op <= 0x5F) || op == 0x68 || op == 0x6A || op == 0x9C || op == 0x9D ||
                               op == 0xC8 || op == 0xC9) {
                        return reject("abi.stack", std::format("stack instruction (opcode {:02x}) forbidden in a zero-spill leaf unit", op));
                    } else {
                        return reject("decode.unknown_opcode", std::format("opcode {:02x} is outside the verified subset", op));
                    }
            }
        }

        // Prefix legality (strict: anything not meaningful for the opcode is rejected).
        if (f2) return reject("decode.prefix", std::format("F2 prefix not permitted on {}", cur_.mnemonic));
        if (f3 && !allowF3) return reject("decode.prefix", std::format("F3 prefix not permitted on {}", cur_.mnemonic));
        if (o66 && !allow66) return reject("decode.prefix", std::format("66 prefix not permitted on {}", cur_.mnemonic));

        if (embedded >= 0) use_gpr(unsigned(embedded));
        if (has_modrm) {
            ModRM m;
            if (!modrm(m, R, X, B, RK::Gpr, rmreq)) return 0;
            if (m.is_mem) {
                const bool legacy_store =
                    (op < 0x40 && (op & 7u) <= 1u && (op >> 3) != 7u) ||  // ALU r/m, r (except cmp)
                    op == 0x80 || op == 0x81 || op == 0x83 || op == 0x88 || op == 0x89 || op == 0xC0 || op == 0xC1 ||
                    op == 0xC6 || op == 0xC7 || op == 0xD0 || op == 0xD1 || op == 0xD2 || op == 0xD3 || op == 0xFE ||
                    op == 0xFF || (op == 0xF6 && (m.reg & 7u) >= 2u && (m.reg & 7u) <= 3u) ||
                    (op == 0xF7 && (m.reg & 7u) >= 2u && (m.reg & 7u) <= 3u);
                if (legacy_store && !(op == 0x80 || op == 0x81 || op == 0x83 ? (m.reg & 7u) == 7u : false)) {
                    writes_mem = true;
                }
            }
            if (reg_kind == RK::Gpr) {
                use_gpr(m.reg);
            } else if (reg_kind == RK::Ext) {
                const unsigned digit = m.reg & 7u;
                if (!((ext_mask >> digit) & 1u)) {
                    return reject("decode.unknown_opcode", std::format("{} /{} is outside the verified subset", cur_.mnemonic, digit));
                }
                if (ext_names) cur_.mnemonic = ext_names[digit];
                if (op == 0xFF && (digit == 2 || digit == 3)) {
                    hazard("hazard.indirect_branch", "indirect call (Spectre v2 / CFI): forbidden");
                } else if (op == 0xFF && (digit == 4 || digit == 5)) {
                    hazard("hazard.indirect_branch", "indirect jmp (Spectre v2 / CFI): forbidden");
                } else if (op == 0xFF && digit == 6) {
                    hazard("abi.stack", "push forbidden in a zero-spill leaf unit");
                }
                if (imm_if_ext0 && digit == 0) imm = imm_if_ext0;
            }
        }
        if (rel && !read_rel(rel)) return 0;
        if (imm && !skip_imm(imm)) return 0;
        if (!hazard_code.empty()) diag(hazard_code, std::format("{}: {}", cur_.mnemonic, hazard_msg));
        return finish();
    }
};

}  // namespace tcb_detail

inline VerificationCertificate verify_machine_code(std::span<const uint8_t> code, const Digest& ir_hash = Digest{}) {
    using namespace tcb_detail;
    VerificationCertificate cert;
    cert.sha256_code = sha256(code);
    cert.sha256_ir = ir_hash;
    cert.code_size = code.size();

    Decoder dec(code);
    dec.run();
    cert.diagnostics = std::move(dec.diags);
    cert.listing = std::move(dec.insts);
    cert.inst_count = cert.listing.size();
    cert.used_gprs = dec.used_gprs;
    cert.used_vecs = dec.used_vecs;
    cert.writes_memory = dec.writes_mem;
    auto add = [&](std::string c, std::string where, std::string msg) {
        cert.diagnostics.push_back(Diagnostic{std::move(c), std::move(where), std::move(msg)});
    };

    if (code.empty()) add("abi.empty", "unit", "empty code unit");
    if (!dec.fatal && !code.empty()) {
        std::set<int64_t> starts;
        std::set<int64_t> targets;
        for (const DecodedInst& i : cert.listing) starts.insert(static_cast<int64_t>(i.offset));
        for (const DecodedInst& i : cert.listing) {
            if (i.flow != Flow::Jcc && i.flow != Flow::Jmp) continue;
            const std::string where = std::format("pc=0x{:04x}", i.offset);
            if (i.target < 0 || i.target >= static_cast<int64_t>(code.size())) {
                add("cfi.branch_out_of_bounds", where,
                    std::format("{} target {} lies outside [0, {})", i.mnemonic, i.target, code.size()));
            } else if (!starts.count(i.target)) {
                add("cfi.branch_misaligned", where,
                    std::format("{} target 0x{:04x} is not a decoded instruction boundary", i.mnemonic, i.target));
            } else {
                targets.insert(i.target);
            }
        }
        if (cert.listing.back().flow != Flow::Ret) {
            add("abi.no_ret", std::format("pc=0x{:04x}", cert.listing.back().offset),
                "final instruction must be ret (no fall-through out of the unit)");
        }
        if (dec.ymm_used) {
            for (size_t k = 0; k < cert.listing.size(); ++k) {
                const DecodedInst& i = cert.listing[k];
                if (i.flow != Flow::Ret) continue;
                const std::string where = std::format("pc=0x{:04x}", i.offset);
                if (k == 0 || !cert.listing[k - 1].clears_upper) {
                    add("abi.vzeroupper_missing", where,
                        "256-bit VEX state is live: ret must be immediately preceded by vzeroupper (C5 F8 77)");
                }
                if (targets.count(static_cast<int64_t>(i.offset))) {
                    add("abi.vzeroupper_bypass", where, "a branch targets ret directly, bypassing vzeroupper");
                }
            }
        }
    }
    cert.verified = cert.diagnostics.empty();
    cert.cert_digest = compute_cert_digest(cert);
    return cert;
}

// Combined certificate: IR obligations + machine code + IR/code ABI & mutability binding.
inline VerificationCertificate certify_unit(const UnitIR& ir, std::span<const uint8_t> code) {
    const IrCheckResult irc = verify_ir(ir);
    VerificationCertificate cert = verify_machine_code(code, merkle_root(ir));
    if (!irc.ok) {
        cert.diagnostics.insert(cert.diagnostics.begin(), irc.diagnostics.begin(), irc.diagnostics.end());
    } else {
        // Bind machine code register usage & memory writes to the IR's declared contract.
        const uint16_t extra_gprs = uint16_t(cert.used_gprs & ~irc.contract.allowed_gprs);
        if (extra_gprs != 0) {
            for (unsigned r = 0; r < 16; ++r) {
                if ((extra_gprs >> r) & 1u) {
                    cert.diagnostics.push_back(
                        Diagnostic{"abi.undeclared_reg", "@silicon: abi.reg_graph",
                                   std::format("machine code uses {} which is not declared in abi.reg_graph",
                                               tcb_detail::kGpr64[r])});
                }
            }
        }
        const uint16_t extra_vecs = uint16_t(cert.used_vecs & ~irc.contract.allowed_vecs);
        if (extra_vecs != 0) {
            for (unsigned r = 0; r < 16; ++r) {
                if ((extra_vecs >> r) & 1u) {
                    cert.diagnostics.push_back(
                        Diagnostic{"abi.undeclared_reg", "@silicon: abi.reg_graph",
                                   std::format("machine code uses xmm/ymm{} which is not declared in abi.reg_graph", r)});
                }
            }
        }
        if (cert.writes_memory && !irc.contract.has_mut_region) {
            cert.diagnostics.push_back(
                Diagnostic{"abi.write_to_readonly", "@axiom",
                           "machine code stores to memory, but @axiom declares no region_mut<...> parameter"});
        }
        if (!cert.writes_memory && irc.contract.has_mut_region) {
            cert.diagnostics.push_back(
                Diagnostic{"abi.missing_mut_store", "@axiom",
                           "@axiom declares region_mut<...>, but machine code performs no memory store"});
        }
    }
    cert.verified = cert.diagnostics.empty();
    cert.cert_digest = compute_cert_digest(cert);
    return cert;
}

// Certificate integrity: digest must match the fields it binds.
inline bool certificate_intact(const VerificationCertificate& c) { return compute_cert_digest(c) == c.cert_digest; }

// =====================================================================================
// 3. Rodata checker: the LUT / iota pool handed to kernels must be exactly canonical.
// =====================================================================================
inline bool verify_rodata(const abi::JotRodata& r) {
    for (int i = 0; i < 8; ++i) {
        if (r.lane_iota[i] != i) return false;
    }
    for (uint8_t b : r.reserved) {
        if (b != 0) return false;
    }
    for (int m = 0; m < 256; ++m) {
        int k = 0;
        for (int bit = 0; bit < 8; ++bit) {
            if (m & (1 << bit)) {
                if (r.compress_lut[m][k++] != bit) return false;
            }
        }
        for (; k < 8; ++k) {
            if (r.compress_lut[m][k] != 0) return false;
        }
    }
    return true;
}

}  // namespace jot
