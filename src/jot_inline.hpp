// jot_inline.hpp -- Phase 4.5 §2: deterministic @fn cross-function inlining (an IR -> IR lowering; namespace jot)
//
// A pure, deterministic rewrite of a @module's UnitIR applied before SSA lowering. It replaces a `call.direct(<fn>, ..)`
// statement by the renamed body of a small leaf @fn. The rewrite is a function of the IR alone, so the untrusted wave
// compiler (jot_wave_compiler.hpp) and the hybrid verifier's unit model (jot_hybrid_verify.hpp build_model) lower the same
// certified IR to the same inlined form -- exactly as both already share check_elem_index -- and every machine-code binding
// (call sequence per span, checked divisions, FMA / setcc / xor dataflow, the emulator differential against the IR
// interpreter) is re-proven against it. The certificate still binds the source IR (merkle_root), and every @fn body stays
// in the module, so the FunctionSpan layout (entry + one span per @fn) is unchanged. The Minimal TCBs are not involved.
//
// Eligible callee (docs/PHASE_4_5_SPEC.md §2.2), decided on the SOURCE IR:
//   * leaf: no call.direct in its body
//   * not a cap.parallel_for worker anywhere in the unit (parallel_worker_fns), and not named by the @axiom contract (`f(` in
//     its header or clauses: a fold / forall contract that applies the function is bound to the call itself)
//   * pure computation: no cap.*, local.buf, store.vec_nt, fence.*, wave.while, wave.switch; additionally no const.len, enum /
//     element operation, struct store, gpu.* or arena.*. Phase 4.7B: const.load<T> and struct.load_field are admitted (table
//     names and field paths are no operands: they are copied verbatim)
//   * <= 24 statements (nested blocks included), <= 8 parameters, every parameter a scalar or a region (no vector / mask),
//     scalar or void result
//   * single exit: the last top-level statement is wave.return(%v) / wave.return_void and no other wave.return exists; %v is a
//     value the body defines (not a parameter, not a literal)
//   * no parameter named like a statement keyword (to, step, unroll, iter, steps, max_steps, true, false)
// Call site (in body order, per caller: the @wave body and every @fn body):
//   * every scalar argument is an SSA value (%x) or a parameter name of the caller (no literal); a callee parameter that
//     appears in a proof.* statement or a wave.for header must receive a caller parameter name
//   * a callee containing a wave.for is never inlined inside a caller loop (wave.for / wave.while body)
//   * at most 32 expansions per caller, and the caller stays <= 512 statements after each expansion
// Expansion: the callee's proof.stack_bound and its final wave.return are dropped; parameter names are substituted by the
// call's arguments; every callee SSA value is renamed %<name>_i<k> (k: the k-th expansion of the caller, made unique
// against every name of the caller), except the returned value, which takes the call's result name.
#pragma once

#include "jot_ir.hpp"
#include "jot_tcb.hpp"  // parallel_worker_fns, fn_directive_name

#include <algorithm>
#include <cstddef>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace jot {
namespace inl {

inline constexpr size_t kInlineMaxStmts = 24;         // callee statements (nested blocks included)
inline constexpr size_t kInlineMaxArgs = 8;           // callee parameters
inline constexpr size_t kInlineMaxPerCaller = 32;     // expansions per caller
inline constexpr size_t kInlineMaxCallerStmts = 512;  // caller statements after expansion

inline bool id_char(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; }
inline bool id_start(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
inline std::string_view trim_sv(std::string_view s) {
    while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
    while (!s.empty() && s.back() == ' ') s.remove_suffix(1);
    return s;
}
// top-level comma split (parentheses and angle brackets nest)
inline std::vector<std::string> split_top(std::string_view s) {
    std::vector<std::string> out;
    int depth = 0;
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '(' || c == '<' || c == '[') ++depth;
        else if ((c == ')' || c == '>' || c == ']') && depth > 0) --depth;
        else if (c == ',' && depth == 0) {
            out.emplace_back(trim_sv(s.substr(start, i - start)));
            start = i + 1;
        }
    }
    const std::string_view last = trim_sv(s.substr(start));
    if (!last.empty() || !out.empty()) out.emplace_back(last);
    return out;
}
inline size_t count_stmts(const std::vector<Stmt>& body) {
    size_t n = 0;
    for (const Stmt& s : body) n += 1 + count_stmts(s.body);
    return n;
}

struct Callee {
    std::string name;
    std::vector<std::string> params;      // parameter names
    std::vector<char> region;             // parameter is a region
    std::vector<std::string> types;       // parameter types (scalar names / region<...>)
    std::set<std::string> structural;     // parameters named in a proof.* statement or a wave.for header
    const Directive* dir = nullptr;
    bool eligible = false;
    bool has_loop = false;
    bool void_ret = false;
    std::string ret_val;                  // "%v" returned by the final wave.return
    size_t stmts = 0;                     // statements emitted by one expansion
    std::string why_not;                  // Phase 4.7C: the first eligibility rule it fails ("" when eligible)
};

// Phase 4.7C (PHASE_4_7_SPEC section C5): one call.direct site and what the inliner did with it (jot view --explain). Non-semantic.
struct Decision {
    std::string caller;       // "@wave" or "@fn <name>"
    std::string callee;
    size_t call_line = 0;     // Stmt::line of the call (0: unknown)
    bool inlined = false;
    std::string skip_reason;  // "" when inlined
};

// "%name:Type = op(args)" -> {"%name", "op", "args"}; "op(args)" -> {"", "op", "args"}
struct Head {
    std::string lhs, op, args;
};
inline std::optional<Head> split_head(std::string_view h) {
    Head r;
    if (h.starts_with("%")) {
        const size_t eq = h.find(" = ");
        if (eq == std::string_view::npos) return std::nullopt;
        const std::string_view l = h.substr(0, eq);
        r.lhs = std::string(l.substr(0, l.find(':')));
        h = h.substr(eq + 3);
    }
    const size_t open = h.find('(');
    if (open == std::string_view::npos || h.back() != ')') return std::nullopt;
    r.op = std::string(h.substr(0, open));
    r.args = std::string(h.substr(open + 1, h.size() - open - 2));
    return r;
}

inline bool forbidden_op(std::string_view h) {
    static constexpr std::string_view kBad[] = {"cap.",        "local.",      "store.vec_nt", "fence.",      "wave.while",  "wave.switch",
                                                "wave.case",   "wave.default", "wave.cond",   "const.len",   "load.field",
                                                "store.field", "load.elem",   "store.elem",   "struct.store", "struct.load_elem", "enum.",
                                                "gpu.",        "arena.",      "call.",       "region.slice", "proof.borrow", "abi.",        "wave.break"};
    for (const std::string_view b : kBad) {
        if (h.find(b) != std::string_view::npos) return true;
    }
    return false;
}

inline bool scalar_type(std::string_view t) {
    static constexpr std::string_view kOk[] = {"bool", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "f64"};
    return std::find(std::begin(kOk), std::end(kOk), t) != std::end(kOk);
}

// Identifier tokens that are operands: not an SSA name, not part of an op name / type / annotation.
template <class F>
inline std::string map_tokens(std::string_view h, F&& f) {
    std::string out;
    out.reserve(h.size() + 16);
    for (size_t i = 0; i < h.size();) {
        const char c = h[i];
        if (c == '%' && i + 1 < h.size() && id_char(h[i + 1])) {
            size_t e = i + 1;
            while (e < h.size() && id_char(h[e])) ++e;
            out += f(h.substr(i, e - i), true);
            i = e;
            continue;
        }
        if (id_start(c) && (i == 0 || !(id_char(h[i - 1]) || h[i - 1] == '.' || h[i - 1] == '<' || h[i - 1] == ':' || h[i - 1] == '@'))) {
            size_t e = i;
            while (e < h.size() && id_char(h[e])) ++e;
            const char nx = e < h.size() ? h[e] : '\0';
            const std::string_view tok = h.substr(i, e - i);
            if (nx == '.' || nx == '(' || nx == '<' || nx == '>' || nx == ':' || nx == '=') out += tok;  // align=32: a keyword argument
            else out += f(tok, false);
            i = e;
            continue;
        }
        if (id_char(c)) {  // the rest of an identifier / number that is not an operand token
            size_t e = i;
            while (e < h.size() && id_char(h[e])) ++e;
            out += h.substr(i, e - i);
            i = e;
            continue;
        }
        out.push_back(c);
        ++i;
    }
    return out;
}

// The part of a statement head that holds operands: all of it, but the field path of struct.load_field(R, %i, path) and the
// table of const.load<T>(NAME, %i) are names of their own. Returns [first, last) of the verbatim text.
inline std::pair<size_t, size_t> verbatim_span(std::string_view h) {
    if (const size_t p = h.find(" = const.load<"); p != std::string_view::npos) {
        const size_t open = h.find('(', p);
        const size_t comma = open == std::string_view::npos ? open : h.find(',', open);
        if (comma != std::string_view::npos) return {open + 1, comma};
    }
    if (const size_t p = h.find(" = struct.load_field("); p != std::string_view::npos) {
        const size_t c1 = h.find(',', p);
        const size_t c2 = c1 == std::string_view::npos ? c1 : h.find(',', c1 + 1);
        if (c2 != std::string_view::npos) return {c2 + 1, h.size()};
    }
    return {h.size(), h.size()};
}

inline void collect_names(const std::vector<Stmt>& body, std::set<std::string>& out) {
    for (const Stmt& s : body) {
        map_tokens(s.head, [&](std::string_view t, bool ssa) {
            if (ssa) out.emplace(t);
            return std::string(t);
        });
        collect_names(s.body, out);
    }
}

inline Callee analyze(const Directive& d, const std::set<std::string>& workers) {
    Callee c;
    c.dir = &d;
    c.name = tcb_detail::fn_directive_name(d);
    const size_t arrow = d.header.rfind(" -> ");
    const size_t open = d.header.find('(');
    if (c.name.empty() || arrow == std::string::npos || open == std::string::npos || open > arrow) return c.why_not = "malformed @fn header", c;
    const size_t close = d.header.rfind(')', arrow);
    if (close == std::string::npos || close < open) return c.why_not = "malformed @fn header", c;
    const std::string ret = std::string(trim_sv(std::string_view(d.header).substr(arrow + 4)));
    c.void_ret = ret == "void";
    if (!c.void_ret && !scalar_type(ret)) return c.why_not = "result is not a scalar", c;
    static constexpr std::string_view kKeywords[] = {"to", "step", "unroll", "iter", "steps", "max_steps", "true", "false", "align"};
    for (const std::string& p : split_top(std::string_view(d.header).substr(open + 1, close - open - 1))) {
        const size_t colon = p.find(':');
        if (colon == std::string::npos) return c.why_not = "a parameter without a type", c;
        const std::string name(trim_sv(std::string_view(p).substr(0, colon)));
        const std::string_view ty = trim_sv(std::string_view(p).substr(colon + 1));
        const bool reg = ty.starts_with("region<") || ty.starts_with("region_mut<");
        if (name.empty() || !id_start(name[0]) || (!reg && !scalar_type(ty))) return c.why_not = "a parameter is neither a scalar nor a region", c;
        if (std::find(std::begin(kKeywords), std::end(kKeywords), name) != std::end(kKeywords)) return c.why_not = "a parameter is named like a statement keyword", c;
        c.params.push_back(name);
        c.region.push_back(reg ? 1 : 0);
        c.types.emplace_back(ty);
    }
    if (c.params.size() > kInlineMaxArgs) return c.why_not = "more than 8 parameters", c;
    if (workers.contains(c.name)) return c.why_not = "a cap.parallel_for worker or named by the @axiom contract", c;
    const std::vector<Stmt>& B = d.body;
    if (B.empty() || count_stmts(B) > kInlineMaxStmts) return c.why_not = "more than 24 statements", c;
    // single exit at the end
    const Stmt& last = B.back();
    if (!last.body.empty()) return c.why_not = "no single exit (the last statement has a block)", c;
    if (last.head == "wave.return_void") {
        if (!c.void_ret) return c.why_not = "wave.return_void in a function with a result", c;
    } else {
        const auto h = split_head(last.head);
        if (!h || !h->lhs.empty() || h->op != "wave.return" || c.void_ret) return c.why_not = "no single exit (the last statement is no wave.return)", c;
        const std::string v(trim_sv(h->args));
        if (v.size() < 2 || v[0] != '%' || !std::all_of(v.begin() + 1, v.end(), id_char)) return c.why_not = "the returned value is no SSA name", c;
        c.ret_val = v;
    }
    bool ok = true;
    size_t returns = 0;
    const std::set<std::string> pset(c.params.begin(), c.params.end());
    const auto scan = [&](const auto& self, const std::vector<Stmt>& body) -> void {
        for (const Stmt& s : body) {
            if (s.head.starts_with("wave.return")) ++returns;
            if (forbidden_op(s.head)) ok = false;
            const bool loop = s.head.starts_with("wave.for ");
            c.has_loop = c.has_loop || loop;
            if (loop || s.head.starts_with("proof.")) {
                map_tokens(s.head, [&](std::string_view t, bool ssa) {
                    if (!ssa && pset.contains(std::string(t))) c.structural.emplace(t);
                    return std::string(t);
                });
            }
            self(self, s.body);
        }
    };
    scan(scan, B);
    if (!ok || returns != 1) return c.why_not = "not pure (cap.*, local.buf, wave.while, wave.switch, call.direct, ...) or several wave.return", c;
    // A region index wrapped by bit.and(x, P - 1) is admitted against the callee's own pow2 parameter: once the
    // parameter is substituted by a caller value the Phase 2.3 bitmask rule has no req proof.pow2 to bind it to.
    std::set<std::string> masks;
    const auto masked = [&](const auto& self, const std::vector<Stmt>& body) -> void {
        for (const Stmt& s : body) {
            if (const auto h = split_head(s.head)) {
                if (h->op == "bit.and" && !h->lhs.empty()) masks.insert(h->lhs);
                if (h->op.starts_with("load.") || h->op.starts_with("store.") || h->op == "struct.load_field") {
                    const size_t comma = h->args.find(',');
                    if (comma != std::string::npos) {
                        std::string_view idx = trim_sv(std::string_view(h->args).substr(comma + 1));
                        idx = trim_sv(idx.substr(0, idx.find(',')));
                        if (masks.contains(std::string(idx))) ok = false;
                    }
                }
            }
            self(self, s.body);
        }
    };
    masked(masked, B);
    if (!ok) return c.why_not = "a region index masked against a parameter (bit.and pow2 rule)", c;
    // the returned value must be defined by the body (an SSA name that appears in it besides the return)
    if (!c.ret_val.empty()) {
        std::set<std::string> names;
        collect_names(std::vector<Stmt>(B.begin(), B.end() - 1), names);
        if (!names.contains(c.ret_val)) return c.why_not = "the returned value is not defined by the body", c;
    }
    size_t emitted = 0;
    for (size_t i = 0; i + 1 < B.size(); ++i) {
        if (B[i].head.starts_with("proof.stack_bound(")) continue;
        emitted += 1 + count_stmts(B[i].body);
    }
    c.stmts = emitted;
    c.eligible = true;
    return c;
}

struct Result {
    UnitIR ir;
    size_t sites = 0;  // expanded call.direct statements (whole unit)
    std::vector<Decision> decisions{};  // Phase 4.7C: every call.direct site, in walk order
};

class Inliner {
public:
    explicit Inliner(const UnitIR& ir) : ir_(ir) {
        std::set<std::string> workers;
        std::vector<const Directive*> fns;
        for (const Directive& d : ir.directives) {
            if (d.name == "fn") fns.push_back(&d);
        }
        for (const uint32_t w : tcb_detail::parallel_worker_fns(ir)) {
            if (w >= 1 && w <= fns.size()) workers.insert(tcb_detail::fn_directive_name(*fns[w - 1]));
        }
        // a function the @axiom contract names (`f(` in its header or clauses) is bound by its call, never inlined
        for (const Directive& d : ir.directives) {
            if (d.name != "axiom") continue;
            const auto named = [&](const std::string& text) {
                for (const Directive* f : fns) {
                    const std::string n = tcb_detail::fn_directive_name(*f);
                    for (size_t p = text.find(n + "("); !n.empty() && p != std::string::npos; p = text.find(n + "(", p + 1)) {
                        if (p == 0 || !(id_char(text[p - 1]) || text[p - 1] == '.' || text[p - 1] == '%')) workers.insert(n);
                    }
                }
            };
            named(d.header);
            const auto walk = [&](const auto& self, const std::vector<Stmt>& b) -> void {
                for (const Stmt& s : b) {
                    named(s.head);
                    self(self, s.body);
                }
            };
            walk(walk, d.body);
        }
        for (const Directive* d : fns) {
            Callee c = analyze(*d, workers);
            if (!c.eligible && !c.name.empty() && !c.why_not.empty()) rejected_.emplace(c.name, c.why_not);
            if (c.eligible && !callees_.contains(c.name)) callees_.emplace(c.name, std::move(c));
        }
    }

    std::optional<Result> run() {
        if (callees_.empty()) return std::nullopt;
        Result r = expand_all();
        if (r.sites == 0) return std::nullopt;
        return r;
    }
    // Phase 4.7C: the rewrite with its decision log, also when nothing is inlined (r.sites == 0: r.ir is the input)
    Result expand_all() {
        Result r;
        r.ir = ir_;
        for (Directive& d : r.ir.directives) {
            if (d.name != "wave" && d.name != "fn") continue;
            Caller C;
            C.name = d.name == "wave" ? std::string("@wave") : "@fn " + tcb_detail::fn_directive_name(d);
            C.params = caller_params(d);
            collect_names(d.body, C.names);
            C.stmts = count_stmts(d.body);
            if (!callees_.empty() || !rejected_.empty()) d.body = expand(d.body, C, false);
            r.sites += C.inlined;
        }
        r.decisions = std::move(decisions_);
        return r;
    }

private:
    struct Caller {
        std::string name;
        std::set<std::string> params;
        std::set<std::string> names;
        size_t stmts = 0;
        size_t inlined = 0;
    };

    // the caller's parameter names: an @fn header "name(p:T, ..) -> R", the @wave header "pipe<..>(A, B, ..)"
    static std::set<std::string> caller_params(const Directive& d) {
        std::set<std::string> out;
        const size_t open = d.header.find('(');
        if (open == std::string::npos) return out;
        const size_t close = d.header.find(')', open);
        if (close == std::string::npos) return out;
        for (const std::string& p : split_top(std::string_view(d.header).substr(open + 1, close - open - 1))) {
            std::string n(trim_sv(std::string_view(p).substr(0, p.find(':'))));
            if (!n.empty()) out.insert(std::move(n));
        }
        return out;
    }

    std::vector<Stmt> expand(const std::vector<Stmt>& body, Caller& C, bool in_loop) {
        std::vector<Stmt> out;
        out.reserve(body.size());
        for (const Stmt& s : body) {
            if (s.head.find("call.direct(") != std::string::npos && s.body.empty()) {
                const auto h = split_head(s.head);
                const std::vector<std::string> a = h && h->op == "call.direct" ? split_top(h->args) : std::vector<std::string>{};
                why_ = "";
                auto v = callees_.empty() ? std::nullopt : try_inline(s, C, in_loop);
                if (!a.empty()) {
                    Decision dec{C.name, a[0], s.line, v.has_value(), {}};
                    if (!v) {
                        const auto rj = rejected_.find(a[0]);
                        dec.skip_reason = rj != rejected_.end() ? rj->second : !why_.empty() ? why_ : std::string("not an @fn of the module");
                    }
                    decisions_.push_back(std::move(dec));
                }
                if (v) {
                    for (Stmt& x : *v) out.push_back(std::move(x));
                    continue;
                }
            }
            Stmt c = s;
            if (!s.body.empty()) {
                const bool loop = s.head.starts_with("wave.for ") || s.head.starts_with("wave.while");
                c.body = expand(s.body, C, in_loop || loop);
            }
            out.push_back(std::move(c));
        }
        return out;
    }

    std::optional<std::vector<Stmt>> try_inline(const Stmt& s, Caller& C, bool in_loop) {
        const auto h = split_head(s.head);
        if (!h || h->op != "call.direct") return std::nullopt;
        const std::vector<std::string> a = split_top(h->args);
        if (a.empty()) return std::nullopt;
        const auto it = callees_.find(a[0]);
        if (it == callees_.end()) return std::nullopt;
        const Callee& F = it->second;
        if (a.size() != F.params.size() + 1) return why_ = "argument count differs from the @fn's parameters", std::nullopt;
        if (F.has_loop && in_loop) return why_ = "the callee has a wave.for and the call is inside a loop", std::nullopt;
        if (C.inlined >= kInlineMaxPerCaller || C.stmts - 1 + F.stmts > kInlineMaxCallerStmts) return why_ = "the caller's budget (32 expansions, 512 statements) is spent", std::nullopt;
        if (!h->lhs.empty() && F.void_ret) return why_ = "a void callee's result is used", std::nullopt;
        // sub: parameter -> operand inside operations; ann: parameter -> operand inside proof.* / wave.for headers. An
        // unsigned / signed integer literal argument is materialized once as `%<param>_a<k> = const.<T>(literal)` for the
        // operations and substituted verbatim into the annotations (a literal is a valid bound / trip count there).
        std::map<std::string, std::string, std::less<>> sub, ann;
        std::vector<Stmt> lits;
        std::vector<std::string> lit_names;
        for (size_t i = 0; i < F.params.size(); ++i) {
            const std::string& v = a[i + 1];
            const bool ssa = v.size() >= 2 && v[0] == '%' && std::all_of(v.begin() + 1, v.end(), id_char);
            const bool param = C.params.contains(v);
            const std::string& ty = F.types[i];
            const bool int_ty = !F.region[i] && (ty.starts_with("u") || ty.starts_with("i"));
            const bool lit = int_ty && !v.empty() && v.size() <= 20 && std::all_of(v.begin(), v.end(), [](char ch) { return ch >= '0' && ch <= '9'; });
            if (F.region[i] ? !param : !(ssa || param || lit)) return why_ = "an argument is no SSA value, caller parameter or integer literal (regions: a caller parameter)", std::nullopt;
            if (F.structural.contains(F.params[i]) && !(param || lit)) return why_ = "a parameter bound in a proof.* / wave.for header receives no caller parameter or literal", std::nullopt;
            if (lit) {
                std::string fresh = "%" + F.params[i] + "_a" + std::to_string(C.inlined);
                while (C.names.contains(fresh) || std::ranges::find(lit_names, fresh) != lit_names.end()) fresh += "_";
                lit_names.push_back(fresh);
                Stmt c;
                c.head = std::format("{}:{} = const.{}({})", fresh, ty, ty, v);
                c.line = s.line;
                lits.push_back(std::move(c));
                sub.emplace(F.params[i], fresh);
                ann.emplace(F.params[i], v);
            } else {
                sub.emplace(F.params[i], v);
                ann.emplace(F.params[i], v);
            }
        }
        if (C.stmts - 1 + F.stmts + lits.size() > kInlineMaxCallerStmts) return why_ = "the caller would exceed 512 statements", std::nullopt;
        for (const std::string& n : lit_names) C.names.insert(n);
        // fresh names for the callee's SSA values
        std::set<std::string> callee_names;
        collect_names(F.dir->body, callee_names);
        std::map<std::string, std::string, std::less<>> ren;
        const size_t k = C.inlined;
        for (const std::string& n : callee_names) {
            if (!F.ret_val.empty() && n == F.ret_val && !h->lhs.empty()) {
                ren.emplace(n, h->lhs);
                continue;
            }
            std::string fresh = n + "_i" + std::to_string(k);
            while (C.names.contains(fresh)) fresh += "_";
            C.names.insert(fresh);
            ren.emplace(n, std::move(fresh));
        }
        const auto rewrite = [&](std::string_view head) {
            const bool annotation = head.starts_with("proof.") || head.starts_with("wave.for ");
            const auto& m = annotation ? ann : sub;
            const auto subst = [&](std::string_view text) {
                return map_tokens(text, [&](std::string_view t, bool ssa) -> std::string {
                    if (ssa) {
                        const auto r = ren.find(t);
                        return r != ren.end() ? r->second : std::string(t);
                    }
                    const auto p = m.find(t);
                    return p != m.end() ? p->second : std::string(t);
                });
            };
            const auto [from, to] = verbatim_span(head);
            return subst(head.substr(0, from)) + std::string(head.substr(from, to - from)) + subst(head.substr(to));
        };
        const auto copy = [&](const auto& self, const Stmt& src) -> Stmt {
            Stmt d;
            d.head = rewrite(src.head);
            d.has_block = src.has_block;
            d.line = s.line;
            d.callee_line = src.callee_line != 0 ? src.callee_line : src.line;  // Phase 4.7C: where the copy came from
            d.callee_file = src.callee_line != 0 ? src.callee_file : F.dir->file;
            for (const Stmt& b : src.body) d.body.push_back(self(self, b));
            return d;
        };
        const size_t n_lits = lits.size();
        std::vector<Stmt> out = std::move(lits);
        const std::vector<Stmt>& B = F.dir->body;
        for (size_t i = 0; i + 1 < B.size(); ++i) {
            if (B[i].head.starts_with("proof.stack_bound(")) continue;
            out.push_back(copy(copy, B[i]));
        }
        ++C.inlined;
        C.stmts = C.stmts - 1 + F.stmts + n_lits;
        return out;
    }

    const UnitIR& ir_;
    std::map<std::string, Callee, std::less<>> callees_;
    std::map<std::string, std::string, std::less<>> rejected_;  // Phase 4.7C: an ineligible @fn -> why
    std::vector<Decision> decisions_;
    std::string why_;
};

}  // namespace inl

// The inlined form of `ir` (std::nullopt: no call site qualifies -- the IR is used as it is).
inline std::optional<inl::Result> inline_module_calls(const UnitIR& ir) {
    if (ir.find("fn") == nullptr) return std::nullopt;
    return inl::Inliner(ir).run();
}

// Phase 4.7C: the decision log of inline_module_calls() for every call.direct site (jot view --explain); empty without @fn.
inline std::vector<inl::Decision> inline_decisions(const UnitIR& ir) {
    if (ir.find("fn") == nullptr) return {};
    return inl::Inliner(ir).expand_all().decisions;
}

}  // namespace jot
