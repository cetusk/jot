// jot_wave_compiler.hpp -- generic L2 @wave SSA compiler (UNTRUSTED; namespace jot)
//
// `@silicon { uop.lower(wave_ssa) }` units are compiled from their @wave SSA statements --
// no per-kernel template exists. Change an op (fadd -> fsub), the unroll factor, the operand
// order of fmin/fmax, or write a brand-new kernel, and this compiler lowers exactly that
// graph. Like the template encoder, everything produced here is re-decoded by the Minimal
// TCB: a compiler bug can only cause a rejection, never the execution of unverified bytes.
//
// Pipeline
//   1. parse      @axiom signature (params, region element types, sealed index<X> domains),
//                 abi.reg_graph (in/out/clobber register file), @wave SSA (typed, scoped,
//                 structured wave.for loops with iter/yield, single-assignment names)
//   2. lower      SSA -> MIR over virtual registers (two classes: 64-bit GPR, YMM/XMM):
//                 * innermost wave.for: pointer strength reduction (one cursor per region,
//                   [cursor + disp8] addressing, `dec cnt; jnz` macro-fused latch), U-times
//                   unrolled main loop + 1x cleanup loop; under fp.mode(bounded_reassoc)
//                   accumulator iter values (fadd / ffma chains) are split into U partial
//                   sums and tree-combined; under strict_ieee they stay one serial chain
//                 * outer wave.for: indexed [base + iv*es] addressing, `cmp iv, lim; jb`
//                 * cursor continuation: after a loop whose trip range is provably a multiple
//                   of its step, region[ub + c] is addressed from the final cursor
//                 * single-use load folding into fadd/fsub/fmul/fmin/fmax/ffma/select
//                 * vgatherdps: dst zeroed (inactive lanes = 0.0), mask copied into a fresh
//                   register (the gather clobbers it; all-true masks are re-materialized by
//                   vpcmpeqd before each gather) and the (dst, index, mask) 3-clique
//   3. allocate   liveness over the MIR CFG, exact interference bitsets (uint64_t adj[64]
//                 per register class), copy coalescing (iter / wave.yield / two-address
//                 ties; aggressive, then Briggs-conservative), exact DSATUR coloring with
//                 backtracking over the registers declared in abi.reg_graph (Win64
//                 volatiles only: 7 GPR + 6 YMM). Zero stack spills: when the graph is not
//                 colorable, a rematerializable value (parameter in the immutable
//                 KernelCtx, splat of a parameter, iota from rodata, constant) is split and
//                 re-loaded next to its uses (leaf-loop uses: once in the loop preheader).
//   4. emit       through the shared Asm/CodeBuffer, with a Silicon Provenance Map entry
//                 (exact @wave SSA statement + @axiom obligation) for every instruction.
#pragma once

#include "jot_x64_encoder.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace jot {
namespace wave {

using x64::Cond;

struct CompileError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

[[noreturn]] inline void fail(std::string msg) { throw CompileError(std::move(msg)); }

// =====================================================================================
// small text helpers (the compiler does not depend on the TCB's parser)
// =====================================================================================
inline std::string_view trim(std::string_view s) {
    while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
    while (!s.empty() && s.back() == ' ') s.remove_suffix(1);
    return s;
}

// Top-level comma split; parentheses always nest, angle brackets only when `angles`.
inline std::vector<std::string> split_top(std::string_view s, bool angles) {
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

// "name(args)" -> (name, args). The whole text must be exactly one call.
inline std::optional<std::pair<std::string, std::vector<std::string>>> split_call(std::string_view s, bool angles) {
    s = trim(s);
    size_t open = std::string_view::npos;
    int adepth = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '<') ++adepth;
        if (s[i] == '>') --adepth;
        if (s[i] == '(' && adepth == 0) {
            open = i;
            break;
        }
    }
    if (open == std::string_view::npos || s.back() != ')') return std::nullopt;
    int depth = 0;
    for (size_t i = open; i < s.size(); ++i) {
        if (s[i] == '(') ++depth;
        if (s[i] == ')' && --depth == 0 && i + 1 != s.size()) return std::nullopt;
    }
    if (depth != 0) return std::nullopt;
    return std::pair{std::string(trim(s.substr(0, open))), split_top(s.substr(open + 1, s.size() - open - 2), angles)};
}

inline std::optional<int64_t> parse_int(std::string_view s) {
    s = trim(s);
    if (s.empty()) return std::nullopt;
    int64_t v = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec != std::errc() || r.ptr != s.data() + s.size()) return std::nullopt;
    return v;
}

inline bool is_ident(std::string_view s) {
    if (s.empty() || !((s[0] >= 'a' && s[0] <= 'z') || (s[0] >= 'A' && s[0] <= 'Z') || s[0] == '_')) return false;
    return std::all_of(s.begin(), s.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    });
}

inline std::optional<int> gpr_index(std::string_view t) {
    static constexpr std::string_view k[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                               "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};
    for (int i = 0; i < 16; ++i) {
        if (t == k[i]) return i;
    }
    return std::nullopt;
}

inline std::optional<int> vec_index(std::string_view t) {
    if ((t.starts_with("xmm") || t.starts_with("ymm")) && t.size() > 3) {
        if (auto n = parse_int(t.substr(3)); n && *n >= 0 && *n < 16) return int(*n);
    }
    return std::nullopt;
}

// =====================================================================================
// 1. SSA program
// =====================================================================================
enum class Ty : uint8_t { U64, F32, VF32, VU32, Mask };

inline const char* ty_name(Ty t) {
    switch (t) {
        case Ty::U64: return "u64";
        case Ty::F32: return "f32";
        case Ty::VF32: return "v<8,f32>";
        case Ty::VU32: return "v<8,u32>";
        case Ty::Mask: return "mask<8>";
    }
    return "?";
}

inline std::optional<Ty> parse_ty(std::string_view s) {
    s = trim(s);
    if (s == "u64" || s == "u32") return Ty::U64;  // scalar integers live zero-extended in a 64-bit GPR
    if (s == "f32") return Ty::F32;
    if (s == "v<8,f32>") return Ty::VF32;
    if (s == "v<8,u32>") return Ty::VU32;
    if (s == "mask<8>") return Ty::Mask;
    return std::nullopt;
}

inline bool vec_class(Ty t) { return t != Ty::U64; }

enum class Op : uint8_t {
    ConstF32, ConstU64, Splat, Iota, AlignDown, Rem, IAdd, ISub,
    LoadScalar, StoreScalar, LoadVec, StoreVec, LoadMasked, StoreMasked, Gather,
    FAdd, FSub, FMul, FFma, FMin, FMax, Select, MaskLt, MaskAllTrue, ReduceAdd,
    For, Yield, Return, ReturnVoid,
};

struct Operand {
    enum class K : uint8_t { None, Val, Param, Imm } k = K::None;
    int id = -1;
    int64_t imm = 0;
    bool is_val(int v) const { return k == K::Val && id == v; }
};

struct Index {
    Operand base;
    int64_t add = 0;
};

struct SStmt {
    Op op{};
    int dst = -1;
    std::vector<Operand> args;
    int region = -1;  // param index for memory ops
    Index index;
    uint32_t align = 4;
    Ty scalar_ty = Ty::U64;  // load.scalar / store.scalar element: U64 (u32/u64 by es) or F32
    uint32_t fbits = 0;
    uint64_t uimm = 0;
    // wave.for
    int iv = -1;
    Operand lb, ub;
    uint32_t step = 1, unroll = 1;
    std::vector<int> iters, results;
    std::vector<Operand> inits;
    std::vector<int> body;
    std::string text, obligation;
};

struct WParam {
    std::string name, type_text;
    enum class K : uint8_t { U64, F32, Region } k = K::U64;
    bool mut = false;
    bool elem_f32 = false;   // region element f32 (else integer)
    uint8_t es = 4;          // region element size
    bool is_index = false;   // region<index<X>, ...>
    int index_domain = -1;   // param index of X
    bool aligned32 = false;
    bool sealed = false;
    int slot = 0;            // KernelCtx.arg[slot]
    int in_reg = -1;         // abi.reg_graph in(name=>reg)
    bool used = false;       // referenced by the @wave body
    bool scalar_use = false; // f32 parameter used as a scalar operand
};

struct WValue {
    std::string name;
    Ty ty = Ty::U64;
    int def = -1;      // defining statement (-1: loop iv / iter / result)
    int uses = 0;
    bool zero_const = false;  // const 0.0 / splat of it: re-materialized at every use
    bool ones_const = false;  // mask.all_true: re-materialized at every use
};

struct AbiSpec {
    int ctx_reg = -1, rodata_reg = -1;
    std::vector<std::pair<std::string, int>> in;  // param name -> gpr
    int out_reg = -1;
    bool out_vec = false;
    uint16_t gprs = 0, vecs = 0;  // allocatable (declared & Win64 volatile)
    std::string text;
};

struct Program {
    std::string unit;
    std::vector<WParam> params;
    std::string ret_type;  // "void" | "f32" | "u64"
    std::vector<WValue> values;
    std::vector<SStmt> stmts;
    std::vector<int> top;
    bool reassoc = false;
    std::string fp_text, size_text, writes_text, first_ensures, sig_text;
    AbiSpec abi;
    size_t dsb_align = 64;
    int param_index(std::string_view n) const {
        for (size_t i = 0; i < params.size(); ++i) {
            if (params[i].name == n) return int(i);
        }
        return -1;
    }
};

// =====================================================================================
// 1a. parser
// =====================================================================================
class Parser {
public:
    explicit Parser(Program& p) : P(p) {}

    void parse(const UnitIR& ir) {
        const Directive* u = ir.find("unit");
        const Directive* ax = ir.find("axiom");
        const Directive* w = ir.find("wave");
        const Directive* si = ir.find("silicon");
        if (!u || !ax || !w || !si) fail("unit lacks @unit / @axiom / @wave / @silicon");
        P.unit = u->header;
        parse_axiom(*ax);
        parse_silicon(*si);
        parse_wave_header(w->header);
        scopes_.emplace_back();
        parse_block(w->body, P.top, nullptr);
        if (P.top.empty()) fail("@wave body is empty");
        const SStmt& last = P.stmts[size_t(P.top.back())];
        const bool void_ret = P.ret_type == "void";
        if (void_ret && last.op != Op::ReturnVoid) fail("@wave of a '-> void' unit must end with wave.return_void");
        if (!void_ret && last.op != Op::Return) fail("@wave must end with wave.return(%value)");
        for (size_t i = 0; i + 1 < P.top.size(); ++i) {
            const Op o = P.stmts[size_t(P.top[i])].op;
            if (o == Op::Return || o == Op::ReturnVoid) fail("wave.return must be the last statement");
        }
    }

private:
    Program& P;
    std::map<std::string, int> names_;
    std::vector<std::vector<int>> scopes_;
    std::vector<char> visible_;

    // ---- @axiom ------------------------------------------------------------------------
    void parse_axiom(const Directive& ax) {
        const std::string_view hdr = ax.header;
        const size_t arrow = hdr.rfind(" -> ");
        if (arrow == std::string_view::npos) fail("@axiom signature lacks '-> type'");
        P.ret_type = std::string(trim(hdr.substr(arrow + 4)));
        if (P.ret_type != "void" && P.ret_type != "f32" && P.ret_type != "u64") {
            fail(std::format("unsupported result type '{}' (void | f32 | u64)", P.ret_type));
        }
        P.sig_text = std::string(hdr);
        auto sig = split_call(hdr.substr(0, arrow), true);
        if (!sig) fail("malformed @axiom signature");
        for (const std::string& p : sig->second) {
            const size_t colon = p.find(':');
            if (colon == std::string::npos) fail(std::format("parameter '{}' lacks a type", p));
            WParam wp;
            wp.name = std::string(trim(std::string_view(p).substr(0, colon)));
            wp.type_text = std::string(trim(std::string_view(p).substr(colon + 1)));
            wp.slot = int(P.params.size());
            const std::string_view t = wp.type_text;
            if (t == "u64") {
                wp.k = WParam::K::U64;
            } else if (t == "f32") {
                wp.k = WParam::K::F32;
            } else if (t.starts_with("region<") || t.starts_with("region_mut<")) {
                wp.k = WParam::K::Region;
                wp.mut = t.starts_with("region_mut<");
                const size_t o = t.find('<');
                auto targs = split_top(t.substr(o + 1, t.size() - o - 2), true);
                if (targs.size() != 2) fail(std::format("region '{}' expects region<elem, len>", wp.name));
                const std::string_view e = targs[0];
                if (e == "f32") {
                    wp.elem_f32 = true;
                } else if (e == "u32" || e.starts_with("csr_ptr<")) {
                    wp.elem_f32 = false;
                } else if (e == "u64") {
                    wp.es = 8;
                } else if (e.starts_with("index<") && e.back() == '>') {
                    wp.is_index = true;
                    wp.index_domain = -2;  // resolved below
                } else {
                    fail(std::format("unsupported region element '{}'", e));
                }
            } else {
                fail(std::format("unsupported parameter type '{}'", t));
            }
            if (P.param_index(wp.name) >= 0) fail(std::format("duplicate parameter '{}'", wp.name));
            P.params.push_back(std::move(wp));
        }
        if (P.params.size() > abi::kKernelCtxMaxArgs) fail("more than 7 parameters do not fit the KernelCtx");
        for (WParam& wp : P.params) {
            if (!wp.is_index) continue;
            const std::string_view t = wp.type_text;
            const size_t a = t.find("index<") + 6;
            const size_t b = t.find('>', a);
            wp.index_domain = P.param_index(trim(t.substr(a, b - a)));
            if (wp.index_domain < 0 || P.params[size_t(wp.index_domain)].k != WParam::K::Region ||
                !P.params[size_t(wp.index_domain)].elem_f32) {
                fail(std::format("index<...> of '{}' must name an f32 region parameter", wp.name));
            }
        }
        for (const Stmt& s : ax.body) {
            const std::string_view h = s.head;
            if (h.starts_with("fp.mode(")) {
                P.fp_text = s.head;
                if (h.find("ftz_daz=off") == std::string_view::npos) {
                    fail("generic @wave lowering never touches MXCSR: fp.mode(..., ftz_daz=off) required");
                }
                if (h.starts_with("fp.mode(bounded_reassoc")) P.reassoc = true;
                else if (!h.starts_with("fp.mode(strict_ieee")) fail(std::format("unsupported {}", s.head));
            } else if (h.starts_with("req proof.align(")) {
                auto c = split_call(h.substr(4), false);
                if (c && c->second.size() == 2) {
                    const int pi = P.param_index(c->second[0]);
                    const auto k = parse_int(c->second[1]);
                    if (pi >= 0 && k && *k >= 32) P.params[size_t(pi)].aligned32 = true;
                }
            } else if (h.starts_with("req proof.sealed(")) {
                auto c = split_call(h.substr(4), false);
                if (c && c->second.size() == 1) {
                    if (const int pi = P.param_index(c->second[0]); pi >= 0) P.params[size_t(pi)].sealed = true;
                }
            } else if (h.starts_with("req proof.size(") && P.size_text.empty()) {
                P.size_text = std::string(h.substr(4));
            } else if (h.starts_with("ensures ")) {
                if (P.first_ensures.empty()) P.first_ensures = s.head;
                if (h.find("writes(") != std::string_view::npos) P.writes_text = s.head;
            }
        }
        if (P.fp_text.empty()) fail("@axiom lacks fp.mode(...)");
        for (const WParam& wp : P.params) {
            if (wp.is_index && !wp.sealed) fail(std::format("index region '{}' must be sealed (req proof.sealed)", wp.name));
        }
    }

    // ---- @silicon: abi.reg_graph + code.dsb_align ----------------------------------------
    void parse_silicon(const Directive& si) {
        for (const Stmt& s : si.body) {
            if (s.head.starts_with("code.dsb_align(")) {
                P.dsb_align = s.head == "code.dsb_align(32)" ? 32 : s.head == "code.dsb_align(64)" ? 64 : 0;
                if (P.dsb_align == 0) fail("code.dsb_align(32|64) expected");
            }
            if (!s.head.starts_with("abi.reg_graph ")) continue;
            AbiSpec& A = P.abi;
            A.text = s.head;
            const std::string_view h = s.head;
            auto group = [&](std::string_view key) -> std::optional<std::string_view> {
                const size_t a = h.find(key);
                if (a == std::string_view::npos) return std::nullopt;
                const size_t b = h.find(')', a);
                if (b == std::string_view::npos) return std::nullopt;
                return h.substr(a + key.size(), b - a - key.size());
            };
            uint16_t declared_g = 0, declared_v = 0;
            auto declare = [&](std::string_view reg) {
                if (auto g = gpr_index(reg)) declared_g |= uint16_t(1u << *g);
                if (auto v = vec_index(reg)) declared_v |= uint16_t(1u << *v);
            };
            if (auto in = group(" in(")) {
                for (const std::string& e : split_top(*in, false)) {
                    const size_t arrow = e.find("=>");
                    if (arrow == std::string::npos) fail(std::format("abi.reg_graph in(): '{}' lacks '=>'", e));
                    const std::string name(trim(std::string_view(e).substr(0, arrow)));
                    const std::string reg(trim(std::string_view(e).substr(arrow + 2)));
                    auto g = gpr_index(reg);
                    if (!g) fail(std::format("abi.reg_graph in(): '{}' is not a GPR", reg));
                    declare(reg);
                    if (name == "ctx") A.ctx_reg = *g;
                    else if (name == "rodata") A.rodata_reg = *g;
                    else A.in.emplace_back(name, *g);
                }
            }
            if (auto out = group(" out(")) {
                const std::string_view o = trim(*out);
                if (o != "none") {
                    const size_t arrow = o.find("=>");
                    if (arrow == std::string_view::npos) fail("abi.reg_graph out(name=>reg) expected");
                    const std::string_view reg = trim(o.substr(arrow + 2));
                    if (auto g = gpr_index(reg)) A.out_reg = *g;
                    else if (auto v = vec_index(reg)) {
                        A.out_reg = *v;
                        A.out_vec = true;
                    } else {
                        fail(std::format("abi.reg_graph out(): unknown register '{}'", reg));
                    }
                    declare(reg);
                }
            }
            if (auto cl = group(" clobber(")) {
                for (const std::string& e : split_top(*cl, false)) {
                    const size_t dots = e.find("..");
                    if (dots != std::string::npos) {
                        auto a = vec_index(trim(std::string_view(e).substr(0, dots)));
                        auto b = vec_index(trim(std::string_view(e).substr(dots + 2)));
                        if (!a || !b || *a > *b) fail(std::format("abi.reg_graph clobber(): bad range '{}'", e));
                        for (int r = *a; r <= *b; ++r) declared_v |= uint16_t(1u << r);
                    } else {
                        declare(e);
                    }
                }
            }
            constexpr uint16_t kVolatileGpr = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 8) | (1u << 9) | (1u << 10) | (1u << 11);
            constexpr uint16_t kVolatileVec = 0x003F;
            A.gprs = uint16_t(declared_g & kVolatileGpr);
            A.vecs = uint16_t(declared_v & kVolatileVec);
        }
        if (P.abi.text.empty()) fail("@silicon lacks abi.reg_graph");
        for (const auto& [name, reg] : P.abi.in) {
            const int pi = P.param_index(name);
            if (pi < 0) fail(std::format("abi.reg_graph in(): '{}' is not a parameter", name));
            if (P.params[size_t(pi)].k == WParam::K::F32) fail("f32 parameters travel in the KernelCtx, not in a GPR");
            P.params[size_t(pi)].in_reg = reg;
        }
        const bool void_ret = P.ret_type == "void";
        if (void_ret != (P.abi.out_reg < 0)) fail("abi.reg_graph out(...) does not match the @axiom result type");
        if (!void_ret && (P.ret_type == "f32") != P.abi.out_vec) fail("abi.reg_graph out register class mismatch");
        if (!void_ret && P.abi.out_reg != 0) fail("results are returned in rax / xmm0 (Win64)");
    }

    void parse_wave_header(std::string_view h) {
        // pipe<W=8>(N, A, B) verifies_algebraic(spec)
        const size_t open = h.find('(');
        const size_t close = h.find(')', open);
        if (open == std::string_view::npos || close == std::string_view::npos) fail("malformed @wave header");
        const auto names = split_top(h.substr(open + 1, close - open - 1), false);
        if (names.size() != P.params.size()) fail("@wave parameter list does not match the @axiom signature");
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] != P.params[i].name) fail(std::format("@wave parameter '{}' != @axiom '{}'", names[i], P.params[i].name));
        }
    }

    // ---- values & scopes ---------------------------------------------------------------
    int define(std::string_view name, Ty ty, int def_stmt) {
        if (name.size() < 2 || name[0] != '%' || !is_ident(name.substr(1))) fail(std::format("bad SSA name '{}'", name));
        if (names_.count(std::string(name))) fail(std::format("SSA value '{}' defined twice", name));
        const int id = int(P.values.size());
        P.values.push_back(WValue{std::string(name), ty, def_stmt, 0, false, false});
        names_.emplace(std::string(name), id);
        visible_.push_back(1);
        scopes_.back().push_back(id);
        return id;
    }

    int lookup(std::string_view name) {
        auto it = names_.find(std::string(trim(name)));
        if (it == names_.end() || !visible_[size_t(it->second)]) fail(std::format("unknown or out-of-scope SSA value '{}'", name));
        return it->second;
    }

    Operand operand(std::string_view s) {
        s = trim(s);
        Operand o;
        if (!s.empty() && s[0] == '%') {
            o.k = Operand::K::Val;
            o.id = lookup(s);
            P.values[size_t(o.id)].uses++;
        } else if (auto n = parse_int(s)) {
            o.k = Operand::K::Imm;
            o.imm = *n;
        } else if (const int pi = P.param_index(s); pi >= 0) {
            if (P.params[size_t(pi)].k == WParam::K::Region) fail(std::format("region '{}' used as a value", s));
            o.k = Operand::K::Param;
            o.id = pi;
            P.params[size_t(pi)].used = true;
        } else {
            fail(std::format("unknown operand '{}'", s));
        }
        return o;
    }

    Ty operand_ty(const Operand& o) const {
        if (o.k == Operand::K::Val) return P.values[size_t(o.id)].ty;
        if (o.k == Operand::K::Param) return P.params[size_t(o.id)].k == WParam::K::F32 ? Ty::F32 : Ty::U64;
        return Ty::U64;
    }

    Operand typed(std::string_view s, Ty want, std::string_view ctx) {
        Operand o = operand(s);
        const Ty t = operand_ty(o);
        if (t != want) fail(std::format("{}: operand '{}' is {}, expected {}", ctx, s, ty_name(t), ty_name(want)));
        if (want == Ty::F32 && o.k == Operand::K::Param) P.params[size_t(o.id)].scalar_use = true;
        return o;
    }

    int region(std::string_view s) {
        const int pi = P.param_index(trim(s));
        if (pi < 0 || P.params[size_t(pi)].k != WParam::K::Region) fail(std::format("'{}' is not a region parameter", s));
        P.params[size_t(pi)].used = true;
        return pi;
    }

    Index index(std::string_view s) {
        s = trim(s);
        Index ix;
        const size_t plus = s.find(" + ");
        std::string_view base = s;
        if (plus != std::string_view::npos) {
            auto c = parse_int(s.substr(plus + 3));
            if (!c) fail(std::format("index '{}': only '<value> + <integer>' is supported", s));
            ix.add = *c;
            base = s.substr(0, plus);
        }
        ix.base = operand(base);
        if (operand_ty(ix.base) != Ty::U64) fail(std::format("index '{}' must be u64", s));
        if (ix.base.k == Operand::K::Imm) {
            ix.add += ix.base.imm;
            ix.base = Operand{};
        }
        if (ix.add < 0 || ix.add > (1 << 20)) fail(std::format("index offset of '{}' out of range", s));
        return ix;
    }

    static uint32_t parse_align(std::string_view s) {
        s = trim(s);
        if (s == "align=32") return 32;
        if (s == "align=4") return 4;
        fail(std::format("expected align=32|4, got '{}'", s));
    }

    static void expect_args(const std::vector<std::string>& a, size_t n, std::string_view op) {
        if (a.size() != n) fail(std::format("{} takes {} operands", op, n));
    }

    // ---- statements --------------------------------------------------------------------
    struct LoopCtx {
        int stmt;
        std::string affine, terminates;
        bool yielded = false;
    };

    void parse_block(const std::vector<Stmt>& src, std::vector<int>& out, LoopCtx* loop) {
        std::string last_affine = loop ? loop->affine : std::string();
        for (size_t si = 0; si < src.size(); ++si) {
            const Stmt& s = src[si];
            const std::string_view h = s.head;
            if (h.starts_with("proof.")) {
                if (h.starts_with("proof.affine_bounds(")) last_affine = s.head;
                if (s.has_block) fail("proof statements take no block");
                continue;
            }
            if (loop && loop->yielded) fail("wave.yield must be the last statement of a wave.for body");
            if (h.starts_with("wave.for ")) {
                if (!s.has_block) fail("wave.for requires a block");
                out.push_back(parse_for(s));
                continue;
            }
            if (s.has_block) fail(std::format("unexpected block on '{}'", s.head));
            const int id = int(P.stmts.size());
            P.stmts.emplace_back();
            P.stmts[size_t(id)].text = s.head;
            parse_simple(id, h, loop, last_affine);
            out.push_back(id);
        }
        if (loop && !loop->yielded && !P.stmts[size_t(loop->stmt)].iters.empty()) {
            fail("wave.for with iter(...) must end with wave.yield(...)");
        }
    }

    std::string mem_obligation(int region, const std::string& affine) const {
        const WParam& r = P.params[size_t(region)];
        std::string o = affine.empty() ? std::string("@axiom region bound") : affine;
        o += std::format("; {}:{}", r.name, r.type_text);
        if (r.sealed) o += std::format("; req proof.sealed({})", r.name);
        if (r.mut && !P.writes_text.empty()) o += "; " + P.writes_text;
        return o;
    }

    void parse_simple(int id, std::string_view h, LoopCtx* loop, const std::string& affine) {
        auto st = [&]() -> SStmt& { return P.stmts[size_t(id)]; };
        // ---- non-defining statements --------------------------------------------------
        if (h == "wave.return_void") {
            if (loop) fail("wave.return inside a loop");
            st().op = Op::ReturnVoid;
            st().obligation = P.first_ensures;
            return;
        }
        if (h.starts_with("wave.return(")) {
            if (loop) fail("wave.return inside a loop");
            auto c = split_call(h, false);
            if (!c || c->second.size() != 1) fail("wave.return(%v) expected");
            const Ty want = P.ret_type == "f32" ? Ty::F32 : Ty::U64;
            st().op = Op::Return;
            st().args.push_back(typed(c->second[0], want, "wave.return"));
            st().obligation = P.first_ensures;
            return;
        }
        if (h.starts_with("wave.yield(")) {
            if (!loop) fail("wave.yield outside a wave.for");
            auto c = split_call(h, false);
            SStmt& L = P.stmts[size_t(loop->stmt)];
            if (!c || c->second.size() != L.iters.size()) fail("wave.yield arity does not match iter(...)");
            std::vector<Operand> ys;
            for (size_t i = 0; i < c->second.size(); ++i) {
                ys.push_back(typed(c->second[i], P.values[size_t(L.iters[i])].ty, "wave.yield"));
            }
            st().op = Op::Yield;
            st().args = std::move(ys);
            st().obligation = loop->terminates;
            loop->yielded = true;
            return;
        }
        if (h.starts_with("store.vec<8>(") || h.starts_with("store.masked<8>(") || h.starts_with("store.scalar(")) {
            auto c = split_call(h, false);
            if (!c) fail(std::format("malformed '{}'", h));
            auto& a = c->second;
            SStmt& s = st();
            if (c->first == "store.vec<8>") {
                expect_args(a, 4, c->first);
                s.op = Op::StoreVec;
                s.region = region(a[0]);
                s.index = index(a[1]);
                s.align = parse_align(a[3]);
            } else if (c->first == "store.masked<8>") {
                expect_args(a, 4, c->first);
                s.op = Op::StoreMasked;
                s.region = region(a[0]);
                s.index = index(a[1]);
                s.args.push_back(typed(a[2], Ty::Mask, c->first));
            } else {
                expect_args(a, 3, c->first);
                s.op = Op::StoreScalar;
                s.region = region(a[0]);
                s.index = index(a[1]);
            }
            const WParam& r = P.params[size_t(s.region)];
            if (!r.mut) fail(std::format("{}: region '{}' is not region_mut", c->first, r.name));
            if (s.op == Op::StoreVec) {
                if (!r.elem_f32) fail("store.vec<8> supports f32 regions");
                if (s.align == 32 && !r.aligned32) fail("align=32 store on a region without proof.align(.., 32)");
                s.args.insert(s.args.begin(), typed(a[2], Ty::VF32, c->first));
            } else if (s.op == Op::StoreMasked) {
                if (!r.elem_f32) fail("store.masked<8> supports f32 regions");
                s.args.push_back(typed(a[3], Ty::VF32, c->first));
            } else {
                s.args.push_back(typed(a[2], r.elem_f32 ? Ty::F32 : Ty::U64, c->first));
            }
            s.obligation = mem_obligation(s.region, affine);
            return;
        }
        // ---- definitions: %name:type = op(args) ---------------------------------------
        const size_t eq = h.find(" = ");
        if (h.empty() || h[0] != '%' || eq == std::string_view::npos) fail(std::format("unknown @wave statement '{}'", h));
        const std::string_view lhs = h.substr(0, eq);
        const size_t colon = lhs.find(':');
        if (colon == std::string_view::npos) fail(std::format("'{}': SSA definitions need a type (%name:type)", lhs));
        const auto ty = parse_ty(lhs.substr(colon + 1));
        if (!ty) fail(std::format("unknown type '{}'", lhs.substr(colon + 1)));
        auto c = split_call(h.substr(eq + 3), false);
        if (!c) fail(std::format("malformed operation '{}'", h.substr(eq + 3)));
        const std::string& op = c->first;
        auto& a = c->second;
        SStmt& s = st();
        s.obligation = P.fp_text;
        auto result = [&](Ty want) {
            if (*ty != want) fail(std::format("{} produces {}, declared {}", op, ty_name(want), ty_name(*ty)));
        };
        if (op == "const.f32") {
            expect_args(a, 1, op);
            result(Ty::F32);
            s.op = Op::ConstF32;
            const std::string str(trim(a[0]));
            float f = 0;
            const auto r = std::from_chars(str.data(), str.data() + str.size(), f);
            if (r.ec != std::errc() || r.ptr != str.data() + str.size()) fail(std::format("bad f32 literal '{}'", str));
            s.fbits = std::bit_cast<uint32_t>(f);
        } else if (op == "const.u64") {
            expect_args(a, 1, op);
            result(Ty::U64);
            s.op = Op::ConstU64;
            auto v = parse_int(a[0]);
            if (!v || *v < 0) fail("const.u64 expects a non-negative integer");
            s.uimm = uint64_t(*v);
            s.obligation = P.size_text;
        } else if (op == "splat<8,f32>") {
            expect_args(a, 1, op);
            result(Ty::VF32);
            s.op = Op::Splat;
            Operand o = operand(a[0]);
            if (operand_ty(o) != Ty::F32) fail("splat<8,f32> expects an f32 operand");
            s.args.push_back(o);
        } else if (op == "iota<8>") {
            expect_args(a, 0, op);
            result(Ty::VU32);
            s.op = Op::Iota;
            s.obligation = "rodata.lane_iota == [0..7] (verify_rodata)";
        } else if (op == "idx.align_down" || op == "idx.rem") {
            expect_args(a, 2, op);
            result(Ty::U64);
            s.op = op == "idx.rem" ? Op::Rem : Op::AlignDown;
            s.args.push_back(typed(a[0], Ty::U64, op));
            auto k = parse_int(a[1]);
            if (!k || *k < 1 || *k > (int64_t(1) << 30) || (*k & (*k - 1)) != 0) fail(std::format("{}: K must be a power of two <= 2^30", op));
            s.uimm = uint64_t(*k);
            s.obligation = P.size_text;
        } else if (op == "iadd" || op == "isub") {
            expect_args(a, 2, op);
            result(Ty::U64);
            s.op = op == "iadd" ? Op::IAdd : Op::ISub;
            s.args.push_back(typed(a[0], Ty::U64, op));
            s.args.push_back(typed(a[1], Ty::U64, op));
            s.obligation = P.size_text;
        } else if (op.starts_with("load.scalar<")) {
            expect_args(a, 2, op);
            s.op = Op::LoadScalar;
            s.region = region(a[0]);
            s.index = index(a[1]);
            const WParam& r = P.params[size_t(s.region)];
            const std::string_view et = std::string_view(op).substr(12, op.size() - 13);
            if (et == "f32") {
                if (!r.elem_f32) fail("load.scalar<f32> on a non-f32 region");
                result(Ty::F32);
                s.scalar_ty = Ty::F32;
            } else if ((et == "u32" && !r.elem_f32 && r.es == 4) || (et == "u64" && r.es == 8)) {
                result(Ty::U64);
            } else {
                fail(std::format("{} does not match region '{}' ({})", op, r.name, r.type_text));
            }
            s.obligation = mem_obligation(s.region, affine);
        } else if (op == "load.vec<8>") {
            expect_args(a, 3, op);
            s.op = Op::LoadVec;
            s.region = region(a[0]);
            s.index = index(a[1]);
            s.align = parse_align(a[2]);
            const WParam& r = P.params[size_t(s.region)];
            if (r.es != 4) fail("load.vec<8> needs a 32-bit element region");
            result(r.elem_f32 ? Ty::VF32 : Ty::VU32);
            if (s.align == 32 && !r.aligned32) fail("align=32 load on a region without proof.align(.., 32)");
            s.obligation = mem_obligation(s.region, affine);
        } else if (op == "load.masked<8>") {
            expect_args(a, 3, op);
            s.op = Op::LoadMasked;
            s.region = region(a[0]);
            s.index = index(a[1]);
            s.args.push_back(typed(a[2], Ty::Mask, op));
            const WParam& r = P.params[size_t(s.region)];
            if (r.es != 4) fail("load.masked<8> needs a 32-bit element region");
            result(r.elem_f32 ? Ty::VF32 : Ty::VU32);
            s.obligation = mem_obligation(s.region, affine) + " (fault-suppressed: masked-off lanes never touch memory)";
        } else if (op == "gather<8>") {
            expect_args(a, 3, op);
            result(Ty::VF32);
            s.op = Op::Gather;
            s.region = region(a[0]);
            s.args.push_back(typed(a[1], Ty::VU32, op));
            s.args.push_back(typed(a[2], Ty::Mask, op));
            // Sealed domain proof: the index vector must come from a load of a sealed
            // region<index<R>, ...> whose domain is exactly the gathered region R.
            const WValue& iv = P.values[size_t(s.args[0].id)];
            const SStmt* d = iv.def >= 0 ? &P.stmts[size_t(iv.def)] : nullptr;
            if (!d || (d->op != Op::LoadVec && d->op != Op::LoadMasked) ||
                P.params[size_t(d->region)].index_domain != s.region) {
                fail(std::format("gather<8>({}, {}, ..): the index vector must be loaded from a sealed region<index<{}>, ..>",
                                 a[0], a[1], a[0]));
            }
            if (d->op == Op::LoadMasked && !(d->args[0].k == s.args[1].k && d->args[0].id == s.args[1].id)) {
                fail("gather<8>: an index vector from load.masked must be gathered under the same mask");
            }
            const WParam& ir = P.params[size_t(d->region)];
            s.obligation = std::format("req proof.sealed({}); {}:{} => every lane < len({}) (SealedCsrMatrix)", ir.name, ir.name,
                                       ir.type_text, a[0]);
        } else if (op == "fadd" || op == "fsub" || op == "fmul" || op == "fmin" || op == "fmax") {
            expect_args(a, 2, op);
            if (*ty != Ty::F32 && *ty != Ty::VF32) fail(std::format("{} is f32 / v<8,f32>", op));
            s.op = op == "fadd" ? Op::FAdd : op == "fsub" ? Op::FSub : op == "fmul" ? Op::FMul : op == "fmin" ? Op::FMin : Op::FMax;
            s.args.push_back(typed(a[0], *ty, op));
            s.args.push_back(typed(a[1], *ty, op));
        } else if (op == "ffma") {
            expect_args(a, 3, op);
            if (*ty != Ty::F32 && *ty != Ty::VF32) fail("ffma is f32 / v<8,f32>");
            s.op = Op::FFma;
            for (int i = 0; i < 3; ++i) s.args.push_back(typed(a[size_t(i)], *ty, op));
        } else if (op == "select") {
            expect_args(a, 3, op);
            result(Ty::VF32);
            s.op = Op::Select;
            s.args.push_back(typed(a[0], Ty::Mask, op));
            s.args.push_back(typed(a[1], Ty::VF32, op));
            s.args.push_back(typed(a[2], Ty::VF32, op));
        } else if (op == "mask.lt_u32") {
            expect_args(a, 2, op);
            result(Ty::Mask);
            s.op = Op::MaskLt;
            s.args.push_back(typed(a[0], Ty::VU32, op));
            s.args.push_back(typed(a[1], Ty::U64, op));
            const WValue& v = P.values[size_t(s.args[0].id)];
            if (v.def < 0 || P.stmts[size_t(v.def)].op != Op::Iota) {
                fail("mask.lt_u32: the vector operand must be iota<8>() (lanes compared as signed dwords)");
            }
            s.obligation = affine.empty() ? P.size_text : affine;
        } else if (op == "mask.all_true<8>") {
            expect_args(a, 0, op);
            result(Ty::Mask);
            s.op = Op::MaskAllTrue;
        } else if (op == "reduce.add") {
            expect_args(a, 1, op);
            result(Ty::F32);
            s.op = Op::ReduceAdd;
            s.args.push_back(typed(a[0], Ty::VF32, op));
            s.obligation = P.fp_text + "; reduce.add tree ((v0+v4)+(v2+v6))+((v1+v5)+(v3+v7)); " + P.first_ensures;
        } else {
            fail(std::format("unknown @wave operation '{}'", op));
        }
        s.dst = define(lhs.substr(0, colon), *ty, id);
        WValue& v = P.values[size_t(s.dst)];
        if (s.op == Op::ConstF32 && s.fbits == 0) v.zero_const = true;
        if (s.op == Op::Splat && s.args[0].k == Operand::K::Val && P.values[size_t(s.args[0].id)].zero_const) v.zero_const = true;
        if (s.op == Op::MaskAllTrue) v.ones_const = true;
    }

    // wave.for %iv = LB to UB step S [unroll(U)] [iter(%a = %x, ...) -> (%r, ...)]
    int parse_for(const Stmt& src) {
        const int id = int(P.stmts.size());
        P.stmts.emplace_back();
        P.stmts[size_t(id)].text = src.head;
        P.stmts[size_t(id)].op = Op::For;
        std::string_view h = std::string_view(src.head).substr(9);
        auto take_until = [&](std::string_view sep) {
            const size_t p = h.find(sep);
            if (p == std::string_view::npos) fail(std::format("wave.for: expected '{}' in '{}'", sep, src.head));
            const std::string_view r = h.substr(0, p);
            h = h.substr(p + sep.size());
            return trim(r);
        };
        const std::string_view iv = take_until(" = ");
        const std::string_view lb = take_until(" to ");
        const std::string_view ub = take_until(" step ");
        size_t sp = h.find(' ');
        const std::string_view step = sp == std::string_view::npos ? h : h.substr(0, sp);
        h = sp == std::string_view::npos ? std::string_view() : h.substr(sp + 1);
        auto S = parse_int(step);
        if (!S || *S < 1 || *S > 64 || (*S & (*S - 1)) != 0) fail("wave.for: step must be a power of two in [1, 64]");
        uint32_t U = 1;
        if (h.starts_with("unroll(")) {
            const size_t e = h.find(')');
            auto u = parse_int(h.substr(7, e - 7));
            if (!u || (*u != 1 && *u != 2 && *u != 4 && *u != 8)) fail("wave.for: unroll(1|2|4|8) expected");
            U = uint32_t(*u);
            h = trim(h.substr(e + 1));
        }
        std::vector<std::pair<std::string, std::string>> iters;
        std::vector<std::string> results;
        if (h.starts_with("iter(")) {
            const size_t arrow = h.find(" -> (");
            if (arrow == std::string_view::npos || h.back() != ')') fail("wave.for: iter(...) -> (...) expected");
            const std::string_view it = h.substr(5, arrow - 6);
            for (const std::string& e : split_top(it, false)) {
                const size_t eq = e.find(" = ");
                if (eq == std::string::npos) fail("wave.for: iter(%a = %init) expected");
                iters.emplace_back(e.substr(0, eq), e.substr(eq + 3));
            }
            for (const std::string& r : split_top(h.substr(arrow + 5, h.size() - arrow - 6), false)) results.push_back(r);
            if (results.size() != iters.size()) fail("wave.for: result count != iter count");
            h = {};
        }
        if (!trim(h).empty()) fail(std::format("wave.for: unexpected '{}'", h));

        SStmt tmp;
        tmp.step = uint32_t(*S);
        tmp.unroll = U;
        tmp.lb = operand(lb);
        tmp.ub = operand(ub);
        if (operand_ty(tmp.lb) != Ty::U64 || operand_ty(tmp.ub) != Ty::U64) fail("wave.for bounds must be u64");
        if (tmp.lb.k == Operand::K::Imm && tmp.lb.imm < 0) fail("wave.for: negative lower bound");
        if (tmp.ub.k == Operand::K::Imm && tmp.ub.imm < 0) fail("wave.for: negative upper bound");
        for (const auto& [name, init] : iters) tmp.inits.push_back(operand(init));
        // body scope: iv + iter values
        scopes_.emplace_back();
        tmp.iv = define(iv, Ty::U64, -1);
        for (size_t i = 0; i < iters.size(); ++i) {
            const size_t colon = iters[i].first.find(':');
            Ty t = operand_ty(tmp.inits[i]);
            std::string nm = iters[i].first;
            if (colon != std::string::npos) {
                auto dt = parse_ty(std::string_view(nm).substr(colon + 1));
                if (!dt || *dt != t) fail(std::format("iter '{}' type does not match its init", nm));
                nm = nm.substr(0, colon);
            }
            tmp.iters.push_back(define(nm, t, -1));
        }
        LoopCtx lc{id, {}, {}, false};
        for (const Stmt& b : src.body) {
            if (b.head.starts_with("proof.terminates(") && lc.terminates.empty()) lc.terminates = b.head;
            if (b.head.starts_with("proof.affine_bounds(") && lc.affine.empty()) lc.affine = b.head;
        }
        {
            SStmt& L = P.stmts[size_t(id)];
            L.step = tmp.step;
            L.unroll = tmp.unroll;
            L.lb = tmp.lb;
            L.ub = tmp.ub;
            L.inits = tmp.inits;
            L.iv = tmp.iv;
            L.iters = tmp.iters;
            L.obligation = lc.terminates.empty() ? std::string("proof.terminates") : lc.terminates;
        }
        std::vector<int> body;
        parse_block(src.body, body, &lc);
        P.stmts[size_t(id)].body = std::move(body);
        // close the body scope: only the results stay visible
        for (int v : scopes_.back()) visible_[size_t(v)] = 0;
        scopes_.pop_back();
        for (size_t i = 0; i < results.size(); ++i) {
            const int r = define(results[i], P.values[size_t(tmp.iters[i])].ty, -1);
            P.stmts[size_t(id)].results.push_back(r);
        }
        return id;
    }
};

// =====================================================================================
// 2. MIR (machine IR over virtual registers)
// =====================================================================================
enum class MOp : uint8_t {
    Entry, Label, Jmp, Jcc, Ret, LoopMark,
    Mov, MovImm, LoadQ, LoadD, StoreQ, StoreD, Lea, Alu, AluI, CmpRR, TestRR, Shr, Dec, Inc,
    VCopy, VZero, VOnes, VLoad, VLoadDQ, VStore, VLoadSS, VStoreSS, VBcastMem, VBcastReg, VMovD, VPBcastD,
    VPCmpGtD, VMaskLoad, VPMaskLoad, VMaskStore, VGather, VBin, VBinSS, VFma, VBlend, VExtract, VShuf,
};

enum class Remat : uint8_t { None, CtxQword, CtxF32, CtxBcast, Iota, Imm };

struct VReg {
    bool vec = false;
    int fixed = -1;  // precolored physical register
    Remat remat = Remat::None;
    int32_t off = 0;   // KernelCtx offset (Ctx*) ; Imm: see imm
    int64_t imm = 0;
    int level = 0;     // remat split level already applied
};

struct MMem {
    int base = -1, index = -1;
    uint8_t scale = 1;
    int32_t disp = 0;
};

struct MInst {
    MOp op{};
    int def = -1;
    bool rmw = false;  // def is also read (two-address / merge)
    std::array<int, 3> u{-1, -1, -1};
    int clob = -1;     // additionally overwritten (vgatherdps mask)
    bool has_mem = false;
    MMem m;
    int64_t imm = 0;
    uint8_t sub = 0;   // ALU digit / VEX opcode / condition
    bool l = true;     // VEX.L / 64-bit operand size for GPR ops
    int label = -1;
    int prov = -1;
    int loop = -1;
    bool align = false;
    int tag = -1;      // loop record: Label (start) / back-edge Jcc (end)
    std::vector<int> defs_extra;  // Entry: fixed parameter registers
};

struct MLoop {
    int parent = -1;
    bool leaf = false;
    std::string name;
};

struct Prov {
    std::string l2, l0;
};

// =====================================================================================
// 2a. lowering
// =====================================================================================
class Lowerer {
public:
    explicit Lowerer(const Program& p) : P(p) {}

    std::vector<MInst> code;
    std::vector<VReg> vregs;
    std::vector<MLoop> loops;
    std::vector<Prov> prov;
    std::vector<std::string> loop_names;  // per loop tag
    int n_labels = 0;
    int ctx = -1, rodata = -1;

    void lower() {
        val_vreg_.assign(P.values.size(), -1);
        fold_.assign(P.values.size(), -1);
        param_vreg_.assign(P.params.size(), -1);
        // ---- entry: fixed ABI registers -> virtual registers ------------------------------
        cur_prov_ = add_prov(P.abi.text, "abi.reg_graph: Win64 volatile leaf (zero stack traffic)");
        MInst e;
        e.op = MOp::Entry;
        std::vector<std::pair<int, int>> moves;  // (vreg, fixed)
        auto fixed_gpr = [&](int phys) {
            const int f = new_vreg(false);
            vregs[size_t(f)].fixed = phys;
            e.defs_extra.push_back(f);
            return f;
        };
        int fctx = -1, frod = -1;
        if (P.abi.ctx_reg >= 0) fctx = fixed_gpr(P.abi.ctx_reg);
        if (P.abi.rodata_reg >= 0) frod = fixed_gpr(P.abi.rodata_reg);
        std::vector<int> fparam(P.params.size(), -1);
        for (size_t i = 0; i < P.params.size(); ++i) {
            if (P.params[i].in_reg >= 0) fparam[i] = fixed_gpr(P.params[i].in_reg);
        }
        emit(std::move(e));
        if (fctx >= 0) ctx = mov_from(fctx);
        if (frod >= 0) rodata = mov_from(frod);
        for (size_t i = 0; i < P.params.size(); ++i) {
            const WParam& wp = P.params[i];
            if (!wp.used) continue;
            const int32_t off = abi::kCtxArgOffset + 8 * wp.slot;
            cur_prov_ = add_prov(std::format("param {} : {}", wp.name, wp.type_text),
                                 fparam[i] >= 0 ? P.abi.text : std::format("abi.reg_graph ctx: immutable KernelCtx.arg[{}]", wp.slot));
            if (fparam[i] >= 0) {
                const int v = mov_from(fparam[i]);
                if (ctx >= 0) set_remat(v, Remat::CtxQword, off);
                param_vreg_[i] = v;
            } else if (wp.k == WParam::K::F32) {
                if (!wp.scalar_use) continue;  // splats broadcast straight from the KernelCtx
                if (ctx < 0) fail(std::format("parameter '{}' is neither in a register nor in a KernelCtx", wp.name));
                const int v = new_vreg(true);
                MInst m{.op = MOp::VLoadSS, .def = v};
                m.has_mem = true;
                m.m = MMem{ctx, -1, 1, off};
                emit(std::move(m));
                set_remat(v, Remat::CtxF32, off);
                param_vreg_[i] = v;
            } else {
                if (ctx < 0) fail(std::format("parameter '{}' is neither in a register nor in a KernelCtx", wp.name));
                const int v = new_vreg(false);
                MInst m{.op = MOp::LoadQ, .def = v};
                m.has_mem = true;
                m.m = MMem{ctx, -1, 1, off};
                emit(std::move(m));
                set_remat(v, Remat::CtxQword, off);
                param_vreg_[i] = v;
            }
        }
        lower_block(P.top, nullptr);
        // ---- epilogue -----------------------------------------------------------------
        cur_prov_ = add_prov("wave.return", "proof.hazard_free(vzeroupper_before_ret): no AVX-SSE transition for the caller");
        MInst r{.op = MOp::Ret};
        r.u[0] = ret_vreg_;
        emit(std::move(r));
    }

    int add_prov(std::string l2, std::string l0) {
        prov.push_back(Prov{std::move(l2), std::move(l0)});
        return int(prov.size() - 1);
    }

private:
    const Program& P;
    std::vector<int> val_vreg_;
    std::vector<int> fold_;  // value -> load statement folded into its single user
    std::vector<int> param_vreg_;
    std::map<std::pair<int, int>, int> cont_;  // (region, ub value) -> final cursor
    int cur_prov_ = -1;
    int cur_loop_ = -1;
    int ret_vreg_ = -1;

    struct Copy {
        int iv_val = -1;
        std::map<int, int> cursor;  // region -> cursor vreg
        int64_t elem_off = 0;
        int iv_vreg = -1;
        std::vector<int> yields;
        bool leaf = false;
    };

    int new_vreg(bool vec) {
        vregs.push_back(VReg{vec});
        return int(vregs.size() - 1);
    }
    int new_label() { return n_labels++; }

    void set_remat(int v, Remat k, int32_t off, int64_t imm = 0) {
        vregs[size_t(v)].remat = k;
        vregs[size_t(v)].off = off;
        vregs[size_t(v)].imm = imm;
    }

    void emit(MInst m) {
        if (m.prov < 0) m.prov = cur_prov_;
        m.loop = cur_loop_;
        code.push_back(std::move(m));
    }

    int mov_from(int src) {
        const bool vec = vregs[size_t(src)].vec;
        const int d = new_vreg(vec);
        MInst m{.op = vec ? MOp::VCopy : MOp::Mov, .def = d};
        m.u[0] = src;
        emit(std::move(m));
        return d;
    }
    void copy_into(int dst, int src) {
        MInst m{.op = vregs[size_t(dst)].vec ? MOp::VCopy : MOp::Mov, .def = dst};
        m.u[0] = src;
        emit(std::move(m));
    }
    int mov_imm(int64_t v) {
        const int d = new_vreg(false);
        MInst m{.op = MOp::MovImm, .def = d, .imm = v};
        emit(std::move(m));
        set_remat(d, Remat::Imm, 0, v);
        return d;
    }
    void label(int l, bool align = false, int tag = -1) {
        MInst m{.op = MOp::Label};
        m.label = l;
        m.align = align;
        m.tag = tag;
        emit(std::move(m));
    }
    void jcc(Cond c, int l, int tag = -1) {
        MInst m{.op = MOp::Jcc};
        m.sub = uint8_t(c);
        m.label = l;
        m.tag = tag;
        emit(std::move(m));
    }
    void alu_i(uint8_t digit, int d, int64_t imm, bool w64 = true) {
        MInst m{.op = MOp::AluI, .def = d, .rmw = true, .imm = imm, .sub = digit, .l = w64};
        emit(std::move(m));
    }
    void alu_r(uint8_t digit, int d, int s) {
        MInst m{.op = MOp::Alu, .def = d, .rmw = true, .sub = digit};
        m.u[0] = s;
        emit(std::move(m));
    }
    void shr(int d, int64_t k) {
        MInst m{.op = MOp::Shr, .def = d, .rmw = true, .imm = k};
        emit(std::move(m));
    }
    void test(int a) {
        MInst m{.op = MOp::TestRR};
        m.u[0] = a;
        emit(std::move(m));
    }
    void cmp(int a, int b) {
        MInst m{.op = MOp::CmpRR};
        m.u[0] = a;
        m.u[1] = b;
        emit(std::move(m));
    }
    int vzero() {
        const int d = new_vreg(true);
        emit(MInst{.op = MOp::VZero, .def = d});
        return d;
    }
    int vones() {
        const int d = new_vreg(true);
        emit(MInst{.op = MOp::VOnes, .def = d});
        return d;
    }

    // ---- operand access -------------------------------------------------------------------
    int gpr_of(const Operand& o) {
        switch (o.k) {
            case Operand::K::Imm: return mov_imm(o.imm);
            case Operand::K::Param: return param_vreg_[size_t(o.id)];
            case Operand::K::Val: return value(o.id);
            default: fail("missing operand");
        }
    }

    int value(int v) {
        const WValue& w = P.values[size_t(v)];
        if (w.zero_const) return vzero();
        if (w.ones_const) return vones();
        if (fold_[size_t(v)] >= 0) fail(std::format("internal: folded load {} used as a register", w.name));
        const int r = val_vreg_[size_t(v)];
        if (r < 0) fail(std::format("internal: value {} has no register", w.name));
        return r;
    }

    int vec_of(const Operand& o) {
        if (o.k == Operand::K::Param) {
            const int r = param_vreg_[size_t(o.id)];
            if (r < 0) fail("internal: f32 parameter not materialized");
            return r;
        }
        return value(o.id);
    }

    int region_base(int region) {
        const int r = param_vreg_[size_t(region)];
        if (r < 0) fail(std::format("internal: region {} has no base register", P.params[size_t(region)].name));
        return r;
    }

    MMem mem(int region, const Index& ix, const Copy* c) {
        const WParam& rp = P.params[size_t(region)];
        const int64_t es = rp.es;
        auto disp = [&](int64_t elems) {
            const int64_t d = elems * es;
            if (d < INT32_MIN || d > INT32_MAX) fail("address displacement exceeds disp32");
            return int32_t(d);
        };
        if (ix.base.k == Operand::K::None) return MMem{region_base(region), -1, 1, disp(ix.add)};
        if (ix.base.k == Operand::K::Val) {
            const int v = ix.base.id;
            if (c && c->leaf && v == c->iv_val) {
                if (auto it = c->cursor.find(region); it != c->cursor.end()) {
                    return MMem{it->second, -1, 1, disp(ix.add + c->elem_off)};
                }
                if (c->iv_vreg < 0) fail("internal: leaf iv not materialized");
                return MMem{region_base(region), c->iv_vreg, uint8_t(es), disp(ix.add)};
            }
            if (auto it = cont_.find({region, v}); it != cont_.end()) return MMem{it->second, -1, 1, disp(ix.add)};
            return MMem{region_base(region), value(v), uint8_t(es), disp(ix.add)};
        }
        return MMem{region_base(region), param_vreg_[size_t(ix.base.id)], uint8_t(es), disp(ix.add)};
    }

    // ---- folding ------------------------------------------------------------------------
    // A single-use v<8,f32> load folds into its user's memory operand when the user is a
    // later statement of the same block and no store to the same region lies in between.
    void plan_folds(const std::vector<int>& block) {
        for (size_t i = 0; i < block.size(); ++i) {
            const SStmt& ld = P.stmts[size_t(block[i])];
            if (ld.op != Op::LoadVec || P.values[size_t(ld.dst)].ty != Ty::VF32 || P.values[size_t(ld.dst)].uses != 1) continue;
            for (size_t j = i + 1; j < block.size(); ++j) {
                const SStmt& us = P.stmts[size_t(block[j])];
                if ((us.op == Op::StoreVec || us.op == Op::StoreMasked || us.op == Op::StoreScalar) && us.region == ld.region) {
                    bool uses_here = false;
                    for (const Operand& o : us.args) uses_here |= o.is_val(ld.dst);
                    if (!uses_here) break;
                }
                bool found = false;
                for (size_t k = 0; k < us.args.size(); ++k) found |= us.args[k].is_val(ld.dst);
                if (!found) {
                    if (us.op == Op::For) break;
                    continue;
                }
                bool other_folded = false;
                for (const Operand& o : us.args) other_folded |= o.k == Operand::K::Val && o.id != ld.dst && fold_[size_t(o.id)] >= 0;
                if (other_folded) break;  // one memory operand per instruction
                const bool commutative2 = us.op == Op::FAdd || us.op == Op::FMul;
                const bool src2_only = us.op == Op::FSub || us.op == Op::FMin || us.op == Op::FMax;
                bool ok = false;
                if (us.op == Op::FFma) ok = (us.args[0].is_val(ld.dst) || us.args[1].is_val(ld.dst)) && !us.args[2].is_val(ld.dst);
                else if (commutative2) ok = !(us.args[0].is_val(ld.dst) && us.args[1].is_val(ld.dst));
                else if (src2_only) ok = us.args[1].is_val(ld.dst) && !us.args[0].is_val(ld.dst);
                else if (us.op == Op::Select) ok = us.args[1].is_val(ld.dst) && !us.args[2].is_val(ld.dst);
                if (ok && P.values[size_t(us.dst)].ty == Ty::VF32) fold_[size_t(ld.dst)] = block[i];
                break;
            }
        }
    }

    bool folded(const Operand& o) const { return o.k == Operand::K::Val && fold_[size_t(o.id)] >= 0; }

    MMem folded_mem(const Operand& o, const Copy* c) {
        const SStmt& ld = P.stmts[size_t(fold_[size_t(o.id)])];
        return mem(ld.region, ld.index, c);
    }

    // ---- statements -------------------------------------------------------------------------
    void lower_block(const std::vector<int>& block, Copy* c) {
        plan_folds(block);
        for (int id : block) lower_stmt(id, c);
    }

    void lower_stmt(int id, Copy* c) {
        const SStmt& s = P.stmts[size_t(id)];
        if (s.op == Op::For) {
            lower_for(id, c);
            return;
        }
        std::string l2 = s.text;
        if (c && c->leaf && c->elem_off != 0) l2 += std::format("   [unrolled copy +{}]", c->elem_off);
        cur_prov_ = add_prov(std::move(l2), s.obligation);
        auto def_g = [&](int r) { val_vreg_[size_t(s.dst)] = r; };
        switch (s.op) {
            case Op::ConstF32: {
                if (s.fbits == 0) return;  // zero_const: re-materialized at every use
                const int t = mov_imm(int64_t(s.fbits));
                const int x = new_vreg(true);
                MInst m{.op = MOp::VMovD, .def = x};
                m.u[0] = t;
                emit(std::move(m));
                def_g(x);
                return;
            }
            case Op::ConstU64: def_g(mov_imm(int64_t(s.uimm))); return;
            case Op::Splat: {
                const WValue& dv = P.values[size_t(s.dst)];
                if (dv.zero_const) return;
                const int y = new_vreg(true);
                if (s.args[0].k == Operand::K::Param) {
                    const int32_t off = abi::kCtxArgOffset + 8 * P.params[size_t(s.args[0].id)].slot;
                    if (ctx < 0) fail("splat of a parameter needs a KernelCtx");
                    MInst m{.op = MOp::VBcastMem, .def = y};
                    m.has_mem = true;
                    m.m = MMem{ctx, -1, 1, off};
                    emit(std::move(m));
                    set_remat(y, Remat::CtxBcast, off);
                } else {
                    MInst m{.op = MOp::VBcastReg, .def = y};
                    m.u[0] = vec_of(s.args[0]);
                    emit(std::move(m));
                }
                def_g(y);
                return;
            }
            case Op::Iota: def_g(load_iota()); return;
            case Op::AlignDown:
            case Op::Rem: {
                const int t = new_vreg(false);
                if (s.args[0].k == Operand::K::Imm) {
                    MInst m{.op = MOp::MovImm, .def = t, .imm = s.args[0].imm};
                    emit(std::move(m));
                } else {
                    copy_into(t, gpr_of(s.args[0]));
                }
                if (s.op == Op::AlignDown) alu_i(4, t, -int64_t(s.uimm));
                else alu_i(4, t, int64_t(s.uimm - 1));
                def_g(t);
                return;
            }
            case Op::IAdd:
            case Op::ISub: {
                const int t = new_vreg(false);
                copy_into(t, gpr_of(s.args[0]));
                const uint8_t digit = s.op == Op::IAdd ? 0 : 5;
                if (s.args[1].k == Operand::K::Imm) alu_i(digit, t, s.args[1].imm);
                else alu_r(digit, t, gpr_of(s.args[1]));
                def_g(t);
                return;
            }
            case Op::LoadScalar: {
                const bool f = s.scalar_ty == Ty::F32;
                const int t = new_vreg(f);
                MInst m{.op = f ? MOp::VLoadSS : (P.params[size_t(s.region)].es == 8 ? MOp::LoadQ : MOp::LoadD), .def = t};
                m.has_mem = true;
                m.m = mem(s.region, s.index, c);
                emit(std::move(m));
                def_g(t);
                return;
            }
            case Op::StoreScalar: {
                const WParam& r = P.params[size_t(s.region)];
                MInst m{.op = r.elem_f32 ? MOp::VStoreSS : (r.es == 8 ? MOp::StoreQ : MOp::StoreD)};
                m.u[0] = r.elem_f32 ? vec_of(s.args[0]) : gpr_of(s.args[0]);
                m.has_mem = true;
                m.m = mem(s.region, s.index, c);
                emit(std::move(m));
                return;
            }
            case Op::LoadVec: {
                if (fold_[size_t(s.dst)] >= 0) return;  // emitted as the user's memory operand
                const int t = new_vreg(true);
                MInst m{.op = P.params[size_t(s.region)].elem_f32 ? MOp::VLoad : MOp::VLoadDQ, .def = t};
                m.has_mem = true;
                m.m = mem(s.region, s.index, c);
                emit(std::move(m));
                def_g(t);
                return;
            }
            case Op::StoreVec: {
                MInst m{.op = MOp::VStore};
                m.u[0] = vec_of(s.args[0]);
                m.has_mem = true;
                m.m = mem(s.region, s.index, c);
                emit(std::move(m));
                return;
            }
            case Op::LoadMasked: {
                const int t = new_vreg(true);
                MInst m{.op = P.params[size_t(s.region)].elem_f32 ? MOp::VMaskLoad : MOp::VPMaskLoad, .def = t};
                m.u[0] = vec_of(s.args[0]);
                m.has_mem = true;
                m.m = mem(s.region, s.index, c);
                emit(std::move(m));
                def_g(t);
                return;
            }
            case Op::StoreMasked: {
                MInst m{.op = MOp::VMaskStore};
                m.u[0] = vec_of(s.args[0]);
                m.u[1] = vec_of(s.args[1]);
                m.has_mem = true;
                m.m = mem(s.region, s.index, c);
                emit(std::move(m));
                return;
            }
            case Op::Gather: {
                // mask: re-materialized all-ones, or a private copy (vgatherdps zeroes it)
                const WValue& mv = P.values[size_t(s.args[1].id)];
                int mk = -1;
                if (mv.ones_const) {
                    mk = vones();
                } else {
                    mk = new_vreg(true);
                    copy_into(mk, vec_of(s.args[1]));
                }
                const int idx = vec_of(s.args[0]);
                const int g = vzero();  // inactive lanes are 0.0 (and no false dependency)
                MInst m{.op = MOp::VGather, .def = g, .rmw = true};
                m.u[0] = idx;
                m.clob = mk;
                m.has_mem = true;
                m.m = MMem{region_base(s.region), -1, 4, 0};
                emit(std::move(m));
                def_g(g);
                return;
            }
            case Op::FAdd:
            case Op::FSub:
            case Op::FMul:
            case Op::FMin:
            case Op::FMax: {
                const bool packed = P.values[size_t(s.dst)].ty == Ty::VF32;
                static constexpr uint8_t kOpc[] = {0x58, 0x5C, 0x59, 0x5D, 0x5F};
                const uint8_t opc = kOpc[s.op == Op::FAdd ? 0 : s.op == Op::FSub ? 1 : s.op == Op::FMul ? 2 : s.op == Op::FMin ? 3 : 4];
                Operand a = s.args[0], b = s.args[1];
                if (folded(a) && !folded(b) && (s.op == Op::FAdd || s.op == Op::FMul)) std::swap(a, b);
                const int d = new_vreg(true);
                MInst m{.op = packed ? MOp::VBin : MOp::VBinSS, .def = d, .sub = opc, .l = packed};
                m.u[0] = vec_of(a);
                if (folded(b)) {
                    m.has_mem = true;
                    m.m = folded_mem(b, c);
                } else {
                    m.u[1] = vec_of(b);
                }
                emit(std::move(m));
                def_g(d);
                return;
            }
            case Op::FFma: {
                const bool packed = P.values[size_t(s.dst)].ty == Ty::VF32;
                Operand a = s.args[0], b = s.args[1];
                if (folded(a) && !folded(b)) std::swap(a, b);
                const int t = new_vreg(true);
                const bool zero_addend = s.args[2].k == Operand::K::Val && P.values[size_t(s.args[2].id)].zero_const;
                if (zero_addend) emit(MInst{.op = MOp::VZero, .def = t});
                else copy_into(t, vec_of(s.args[2]));
                MInst m{.op = MOp::VFma, .def = t, .rmw = true, .l = packed};
                m.sub = packed ? 1 : 0;
                m.u[0] = vec_of(a);
                if (folded(b)) {
                    m.has_mem = true;
                    m.m = folded_mem(b, c);
                } else {
                    m.u[1] = vec_of(b);
                }
                emit(std::move(m));
                def_g(t);
                return;
            }
            case Op::Select: {  // m ? x : y  ==  vblendvps d, y, x, m
                const int d = new_vreg(true);
                MInst m{.op = MOp::VBlend, .def = d};
                m.u[0] = vec_of(s.args[2]);
                m.u[2] = vec_of(s.args[0]);
                if (folded(s.args[1])) {
                    m.has_mem = true;
                    m.m = folded_mem(s.args[1], c);
                } else {
                    m.u[1] = vec_of(s.args[1]);
                }
                emit(std::move(m));
                def_g(d);
                return;
            }
            case Op::MaskLt: {
                // lanes (iota: 0..7, signed dwords) < s  ==  vpcmpgtd(broadcast(s), iota).
                // s must fit a positive dword: idx.rem / small constants do by construction,
                // anything else is clamped to 0x7fffffff first (same mask for lanes 0..7).
                const Operand& so = s.args[1];
                int sr = gpr_of(so);
                bool small = so.k == Operand::K::Imm && so.imm >= 0 && so.imm <= 0x7fffffff;
                if (so.k == Operand::K::Val) {
                    const WValue& sv = P.values[size_t(so.id)];
                    const SStmt* d = sv.def >= 0 ? &P.stmts[size_t(sv.def)] : nullptr;
                    small = d && ((d->op == Op::Rem && d->uimm <= 0x80000000ull) || (d->op == Op::ConstU64 && d->uimm <= 0x7fffffffull));
                }
                if (!small) {
                    const int t = new_vreg(false);
                    copy_into(t, sr);
                    MInst cm{.op = MOp::AluI, .imm = 0x7fffffff, .sub = 7};
                    cm.u[0] = t;
                    emit(std::move(cm));
                    const int ok = new_label();
                    jcc(Cond::BE, ok);
                    emit(MInst{.op = MOp::MovImm, .def = t, .imm = 0x7fffffff});
                    label(ok);
                    sr = t;
                }
                const int x = new_vreg(true);
                MInst mv{.op = MOp::VMovD, .def = x};
                mv.u[0] = sr;
                emit(std::move(mv));
                const int y = new_vreg(true);
                MInst bc{.op = MOp::VPBcastD, .def = y};
                bc.u[0] = x;
                emit(std::move(bc));
                const int mk = new_vreg(true);
                MInst cmpm{.op = MOp::VPCmpGtD, .def = mk};
                cmpm.u[0] = y;
                cmpm.u[1] = vec_of(s.args[0]);
                emit(std::move(cmpm));
                def_g(mk);
                return;
            }
            case Op::MaskAllTrue: return;  // re-materialized at every use
            case Op::ReduceAdd: {
                const int src = vec_of(s.args[0]);
                const int t1 = new_vreg(true);
                MInst ex{.op = MOp::VExtract, .def = t1};
                ex.u[0] = src;
                emit(std::move(ex));
                const int d1 = new_vreg(true);
                MInst a1{.op = MOp::VBin, .def = d1, .sub = 0x58, .l = false};
                a1.u[0] = src;
                a1.u[1] = t1;
                emit(std::move(a1));
                const int t2 = new_vreg(true);
                MInst s1{.op = MOp::VShuf, .def = t2, .imm = 0x0E};
                s1.u[0] = d1;
                emit(std::move(s1));
                const int d2 = new_vreg(true);
                MInst a2{.op = MOp::VBin, .def = d2, .sub = 0x58, .l = false};
                a2.u[0] = d1;
                a2.u[1] = t2;
                emit(std::move(a2));
                const int t3 = new_vreg(true);
                MInst s2{.op = MOp::VShuf, .def = t3, .imm = 0x01};
                s2.u[0] = d2;
                emit(std::move(s2));
                const int d3 = new_vreg(true);
                MInst a3{.op = MOp::VBinSS, .def = d3, .sub = 0x58, .l = false};
                a3.u[0] = d2;
                a3.u[1] = t3;
                emit(std::move(a3));
                def_g(d3);
                return;
            }
            case Op::Yield: {
                if (!c) fail("internal: yield outside a loop");
                c->yields.clear();
                for (const Operand& o : s.args) {
                    const bool vec = (o.k == Operand::K::Val && P.values[size_t(o.id)].ty != Ty::U64) ||
                                     (o.k == Operand::K::Param && P.params[size_t(o.id)].k == WParam::K::F32);
                    c->yields.push_back(vec ? vec_of(o) : gpr_of(o));
                }
                return;
            }
            case Op::Return: {
                const bool f = P.ret_type == "f32";
                ret_vreg_ = new_vreg(f);
                vregs[size_t(ret_vreg_)].fixed = P.abi.out_reg;
                copy_into(ret_vreg_, f ? vec_of(s.args[0]) : gpr_of(s.args[0]));
                return;
            }
            case Op::ReturnVoid: return;
            case Op::For: return;
        }
    }

    int load_iota() {
        const int y = new_vreg(true);
        int base = rodata;
        if (base < 0) {
            if (ctx < 0) fail("iota<8>() needs rodata=>reg or a KernelCtx");
            base = new_vreg(false);
            MInst lq{.op = MOp::LoadQ, .def = base};
            lq.has_mem = true;
            lq.m = MMem{ctx, -1, 1, 0};
            emit(std::move(lq));
            set_remat(base, Remat::CtxQword, 0);
        }
        MInst m{.op = MOp::VLoadDQ, .def = y};
        m.has_mem = true;
        m.m = MMem{base, -1, 1, abi::kIotaOffset};
        emit(std::move(m));
        set_remat(y, Remat::Iota, 0);
        return y;
    }

    // ---- loops ----------------------------------------------------------------------------
    bool contains_for(const std::vector<int>& body) const {
        for (int id : body) {
            if (P.stmts[size_t(id)].op == Op::For) return true;
        }
        return false;
    }

    // (ub - lb) is a multiple of step: ub = align_down(_, K) with lb == 0 (mod step), or
    // ub = iadd(lb, align_down(_, K)), with step | K.
    bool divisible(const SStmt& L) const {
        if (L.step == 1) return true;
        auto align_k = [&](const Operand& o) -> uint64_t {
            if (o.k != Operand::K::Val) return 0;
            const WValue& v = P.values[size_t(o.id)];
            if (v.def < 0) return 0;
            const SStmt& d = P.stmts[size_t(v.def)];
            return d.op == Op::AlignDown ? d.uimm : 0;
        };
        auto same = [](const Operand& a, const Operand& b) {
            return a.k == b.k && (a.k == Operand::K::Imm ? a.imm == b.imm : a.id == b.id);
        };
        if (const uint64_t k = align_k(L.ub); k && k % L.step == 0 && L.lb.k == Operand::K::Imm && L.lb.imm % L.step == 0) return true;
        if (L.ub.k == Operand::K::Val && P.values[size_t(L.ub.id)].def >= 0) {
            const SStmt& d = P.stmts[size_t(P.values[size_t(L.ub.id)].def)];
            if (d.op == Op::IAdd) {
                for (int i = 0; i < 2; ++i) {
                    const uint64_t k = align_k(d.args[size_t(1 - i)]);
                    if (same(d.args[size_t(i)], L.lb) && k && k % L.step == 0) return true;
                }
            }
        }
        return false;
    }

    // iter value j is an accumulator: yield = fadd(acc, t) | fadd(t, acc) | ffma(a, b, acc),
    // acc used exactly once (by that statement).
    bool splittable(const SStmt& L, size_t j) const {
        if (!P.reassoc || L.unroll == 1) return false;
        const int acc = L.iters[j];
        const Ty t = P.values[size_t(acc)].ty;
        if (t != Ty::F32 && t != Ty::VF32) return false;
        if (P.values[size_t(acc)].uses != 1) return false;
        const SStmt& y = P.stmts[size_t(L.body.back())];
        if (y.op != Op::Yield || y.args[j].k != Operand::K::Val) return false;
        const WValue& yv = P.values[size_t(y.args[j].id)];
        if (yv.def < 0) return false;
        const SStmt& d = P.stmts[size_t(yv.def)];
        if (d.op == Op::FAdd) return d.args[0].is_val(acc) || d.args[1].is_val(acc);
        if (d.op == Op::FFma) return d.args[2].is_val(acc) && !d.args[0].is_val(acc) && !d.args[1].is_val(acc);
        return false;
    }

    void iv_uses(const SStmt& L, std::set<int>& regions, int& value_uses) const {
        int addr = 0;
        for (int id : L.body) {
            const SStmt& s = P.stmts[size_t(id)];
            const bool memop = s.op == Op::LoadScalar || s.op == Op::StoreScalar || s.op == Op::LoadVec ||
                               s.op == Op::StoreVec || s.op == Op::LoadMasked || s.op == Op::StoreMasked;
            if (memop && s.index.base.is_val(L.iv)) {
                regions.insert(s.region);
                ++addr;
            }
        }
        value_uses = P.values[size_t(L.iv)].uses - addr;
    }

    int new_loop(bool leaf, std::string name) {
        loops.push_back(MLoop{cur_loop_, leaf, std::move(name)});
        return int(loops.size() - 1);
    }

    void lower_for(int id, Copy* outer) {
        const SStmt& L = P.stmts[size_t(id)];
        const bool leaf = !contains_for(L.body);
        if (!leaf && L.unroll != 1) fail("unroll(U > 1) is only supported on innermost wave.for loops");
        if (leaf) lower_leaf(id, outer);
        else lower_outer(id, outer);
    }

    void yield_parallel_copy(const std::vector<int>& dst, const std::vector<int>& src) {
        if (dst.size() == 1) {
            copy_into(dst[0], src[0]);
            return;
        }
        std::vector<int> tmp;
        for (int s : src) tmp.push_back(mov_from(s));
        for (size_t i = 0; i < dst.size(); ++i) copy_into(dst[i], tmp[i]);
    }

    int init_value(const Operand& o, Ty t) {
        if (t == Ty::U64) {
            const int d = new_vreg(false);
            if (o.k == Operand::K::Imm) emit(MInst{.op = MOp::MovImm, .def = d, .imm = o.imm});
            else copy_into(d, gpr_of(o));
            return d;
        }
        const int d = new_vreg(true);
        if (o.k == Operand::K::Val && P.values[size_t(o.id)].zero_const) emit(MInst{.op = MOp::VZero, .def = d});
        else copy_into(d, vec_of(o));
        return d;
    }

    void lower_leaf(int id, Copy* outer) {
        const SStmt& L = P.stmts[size_t(id)];
        const uint32_t S = L.step, U = L.unroll;
        cur_prov_ = add_prov(L.text + "   [preheader: cursors, trip count]", L.obligation);
        std::set<int> regions;
        int value_uses = 0;
        iv_uses(L, regions, value_uses);
        // ---- cursors: one strength-reduced pointer per region indexed by the iv ------------
        Copy c;
        c.leaf = true;
        c.iv_val = L.iv;
        for (int r : regions) {
            const int64_t es = P.params[size_t(r)].es;
            const int p = new_vreg(false);
            if (L.lb.k == Operand::K::Imm && L.lb.imm == 0) {
                copy_into(p, region_base(r));
            } else if (L.lb.k == Operand::K::Imm) {
                MInst m{.op = MOp::Lea, .def = p};
                m.has_mem = true;
                m.m = MMem{region_base(r), -1, 1, int32_t(L.lb.imm * es)};
                emit(std::move(m));
            } else {
                MInst m{.op = MOp::Lea, .def = p};
                m.has_mem = true;
                m.m = MMem{region_base(r), gpr_of(L.lb), uint8_t(es), 0};
                emit(std::move(m));
            }
            c.cursor[r] = p;
        }
        int ivr = -1;
        if (value_uses > 0) ivr = init_value(L.lb, Ty::U64);
        // ---- iter values (split accumulators: U partial sums, copies 1.. start at +0.0) ----
        const size_t nit = L.iters.size();
        std::vector<std::vector<int>> acc(nit);
        std::vector<char> split(nit, 0);
        for (size_t j = 0; j < nit; ++j) {
            split[j] = splittable(L, j);
            const Ty t = P.values[size_t(L.iters[j])].ty;
            acc[j].push_back(init_value(L.inits[j], t));
            if (split[j]) {
                for (uint32_t u = 1; u < U; ++u) acc[j].push_back(vzero());
            }
        }
        // ---- trip counts: d = ub - lb (unsigned; ub <= lb runs zero trips) -----------------
        const int lexit = new_label(), lmain = new_label(), lmid = new_label(), lclean = new_label();
        const int d = new_vreg(false);
        if (L.ub.k == Operand::K::Imm) emit(MInst{.op = MOp::MovImm, .def = d, .imm = L.ub.imm});
        else copy_into(d, gpr_of(L.ub));
        if (L.lb.k == Operand::K::Imm && L.lb.imm == 0) {
            test(d);
            jcc(Cond::Z, lexit);
        } else {
            if (L.lb.k == Operand::K::Imm) alu_i(5, d, L.lb.imm);
            else alu_r(5, d, gpr_of(L.lb));
            jcc(Cond::BE, lexit);
        }
        const int loop = new_loop(true, L.text);
        const int saved_loop = cur_loop_;
        cur_loop_ = loop;
        emit(MInst{.op = MOp::LoopMark, .imm = loop});
        int c2 = -1;
        if (U > 1) {
            c2 = mov_from(d);
            if (S > 1) shr(c2, std::countr_zero(S));
            alu_i(4, c2, int64_t(U - 1), false);
        }
        const int cnt = mov_from(d);
        const int sh = std::countr_zero(S * U);
        if (sh > 0) shr(cnt, sh);
        else test(cnt);
        jcc(Cond::Z, U > 1 ? lmid : lexit);
        // ---- main loop ------------------------------------------------------------------
        const int tag = int(loop_names.size());
        loop_names.push_back(std::format("{} [main x{}]", L.text.substr(0, L.text.find(" step ")), U));
        label(lmain, true, tag);
        std::vector<int> cur(nit);
        for (size_t j = 0; j < nit; ++j) cur[j] = acc[j][0];
        for (uint32_t u = 0; u < U; ++u) {
            c.elem_off = int64_t(u) * S;
            if (ivr >= 0) {
                if (u == 0) {
                    c.iv_vreg = ivr;
                } else {
                    c.iv_vreg = new_vreg(false);
                    MInst m{.op = MOp::Lea, .def = c.iv_vreg};
                    m.has_mem = true;
                    m.m = MMem{ivr, -1, 1, int32_t(u * S)};
                    emit(std::move(m));
                }
                // direct SSA uses of the leaf iv (e.g. iadd(%i, k)) read this copy's register
                val_vreg_[size_t(L.iv)] = c.iv_vreg;
            }
            for (size_t j = 0; j < nit; ++j) val_vreg_[size_t(L.iters[j])] = split[j] ? acc[j][u] : cur[j];
            lower_block(L.body, &c);
            cur_prov_ = add_prov(L.text + "   [wave.yield]", L.obligation);
            for (size_t j = 0; j < nit; ++j) {
                if (split[j]) copy_into(acc[j][u], c.yields[j]);
                else cur[j] = c.yields[j];
            }
        }
        cur_prov_ = add_prov(L.text + "   [latch: cursors += step*unroll, dec; jnz]", L.obligation);
        for (size_t j = 0; j < nit; ++j) {
            if (!split[j]) copy_into(acc[j][0], cur[j]);
        }
        for (const auto& [r, p] : c.cursor) alu_i(0, p, int64_t(S) * U * P.params[size_t(r)].es);
        if (ivr >= 0) alu_i(0, ivr, int64_t(S) * U);
        emit(MInst{.op = MOp::Dec, .def = cnt, .rmw = true});
        jcc(Cond::NZ, lmain, tag);
        // ---- combine partial sums + 1x cleanup loop ------------------------------------
        if (U > 1) {
            label(lmid);
            for (size_t j = 0; j < nit; ++j) {
                if (!split[j]) continue;
                cur_prov_ = add_prov(L.text + "   [combine partial sums: pairwise fadd tree]", P.fp_text);
                const bool packed = P.values[size_t(L.iters[j])].ty == Ty::VF32;
                for (uint32_t w = 1; w < U; w *= 2) {
                    for (uint32_t u = 0; u + w < U; u += 2 * w) {
                        MInst m{.op = packed ? MOp::VBin : MOp::VBinSS, .def = acc[j][u], .sub = 0x58, .l = packed};
                        m.u[0] = acc[j][u];
                        m.u[1] = acc[j][u + w];
                        emit(std::move(m));
                    }
                }
            }
            cur_prov_ = add_prov(L.text + "   [cleanup: (trips mod unroll) x 1]", L.obligation);
            test(c2);
            jcc(Cond::Z, lexit);
            label(lclean);
            c.elem_off = 0;
            c.iv_vreg = ivr;
            if (ivr >= 0) val_vreg_[size_t(L.iv)] = ivr;
            for (size_t j = 0; j < nit; ++j) val_vreg_[size_t(L.iters[j])] = acc[j][0];
            lower_block(L.body, &c);
            cur_prov_ = add_prov(L.text + "   [cleanup latch]", L.obligation);
            for (size_t j = 0; j < nit; ++j) copy_into(acc[j][0], c.yields[j]);
            for (const auto& [r, p] : c.cursor) alu_i(0, p, int64_t(S) * P.params[size_t(r)].es);
            if (ivr >= 0) alu_i(0, ivr, int64_t(S));
            emit(MInst{.op = MOp::Dec, .def = c2, .rmw = true});
            jcc(Cond::NZ, lclean);
        }
        cur_loop_ = saved_loop;
        label(lexit);
        val_vreg_[size_t(L.iv)] = -1;  // the iv is not in scope after its loop
        for (size_t j = 0; j < nit; ++j) val_vreg_[size_t(L.results[j])] = acc[j][0];
        // cursor continuation: final cursor == region + es * ub when (ub - lb) % step == 0
        if (divisible(L) && L.ub.k == Operand::K::Val) {
            for (const auto& [r, p] : c.cursor) cont_[{r, L.ub.id}] = p;
        }
        (void)outer;
    }

    void lower_outer(int id, Copy* outer) {
        const SStmt& L = P.stmts[size_t(id)];
        const uint32_t S = L.step;
        cur_prov_ = add_prov(L.text + "   [preheader]", L.obligation);
        const int ivr = init_value(L.lb, Ty::U64);
        const size_t nit = L.iters.size();
        std::vector<int> it(nit);
        for (size_t j = 0; j < nit; ++j) it[j] = init_value(L.inits[j], P.values[size_t(L.iters[j])].ty);
        const bool div = divisible(L);
        int lim = -1;
        if (L.ub.k == Operand::K::Imm) {
            lim = mov_imm(div ? L.ub.imm : L.ub.imm - int64_t(S - 1));
        } else if (div) {
            lim = gpr_of(L.ub);
        } else {
            lim = new_vreg(false);
            MInst m{.op = MOp::Lea, .def = lim};
            m.has_mem = true;
            m.m = MMem{gpr_of(L.ub), -1, 1, -int32_t(S - 1)};
            emit(std::move(m));
        }
        const int lexit = new_label(), lhead = new_label();
        cmp(ivr, div ? lim : lim);
        jcc(div ? Cond::AE : Cond::GE, lexit);
        const int loop = new_loop(false, L.text);
        const int saved = cur_loop_;
        cur_loop_ = loop;
        emit(MInst{.op = MOp::LoopMark, .imm = loop});
        label(lhead);
        Copy c;
        c.leaf = false;
        c.iv_val = L.iv;
        val_vreg_[size_t(L.iv)] = ivr;
        for (size_t j = 0; j < nit; ++j) val_vreg_[size_t(L.iters[j])] = it[j];
        lower_block(L.body, &c);
        cur_prov_ = add_prov(L.text + "   [wave.yield + latch: iv += step; cmp iv, lim; jb]", L.obligation);
        if (nit) yield_parallel_copy(it, c.yields);
        if (S == 1) emit(MInst{.op = MOp::Inc, .def = ivr, .rmw = true});
        else alu_i(0, ivr, int64_t(S));
        // the limit may have been re-materialized: re-read it through gpr_of only when it is a value
        cmp(ivr, lim);
        jcc(div ? Cond::B : Cond::L, lhead);
        cur_loop_ = saved;
        label(lexit);
        for (size_t j = 0; j < nit; ++j) val_vreg_[size_t(L.results[j])] = it[j];
        (void)outer;
    }
};

// =====================================================================================
// 3. register allocation: liveness, interference bitsets, coalescing, exact coloring,
//    rematerialization splitting (zero stack spills)
// =====================================================================================
class Allocator {
public:
    Allocator(Lowerer& lw, const AbiSpec& abi) : L(lw), A(abi) {}

    std::vector<int> phys;  // vreg -> physical register
    int remat_splits = 0;
    std::string ra_summary;

    void run() {
        for (int round = 0; round < 96; ++round) {
            dce();
            build();
            if (color_all(false) || color_all(true)) {
                ra_summary = std::format("{} GPR + {} YMM vregs, {} copies coalesced, {} remat splits, 0 stack spills",
                                         nv_[0], nv_[1], coalesced_, remat_splits);
                return;
            }
            if (!split_one()) {
                fail(std::format("wave.ra: register pressure exceeds the declared Win64 volatile file ({} GPR + {} YMM) "
                                 "with zero spills and no rematerializable value left",
                                 std::popcount(A.gprs), std::popcount(A.vecs)));
            }
        }
        fail("wave.ra: allocation did not converge");
    }

private:
    Lowerer& L;
    const AbiSpec& A;
    // per class (0 = GPR, 1 = VEC)
    std::array<int, 2> nv_{};
    std::vector<int> local_;                 // vreg -> class-local index (-1 if unused)
    std::array<std::vector<int>, 2> global_; // class-local -> vreg
    std::array<std::array<uint64_t, 64>, 2> adj_{};
    std::vector<int> range_len_;
    std::vector<std::pair<int, int>> copies_[2];
    int coalesced_ = 0;

    int cls(int v) const { return L.vregs[size_t(v)].vec ? 1 : 0; }

    template <class F>
    void for_uses(const MInst& m, F&& f) const {
        if (m.rmw && m.def >= 0) f(m.def);
        for (int x : m.u) {
            if (x >= 0) f(x);
        }
        if (m.has_mem) {
            if (m.m.base >= 0) f(m.m.base);
            if (m.m.index >= 0) f(m.m.index);
        }
        if (m.clob >= 0) f(m.clob);
    }
    template <class F>
    void for_defs(const MInst& m, F&& f) const {
        if (m.def >= 0) f(m.def);
        if (m.clob >= 0) f(m.clob);
        for (int x : m.defs_extra) f(x);
    }

    static bool pure(const MInst& m) {
        switch (m.op) {
            case MOp::Mov: case MOp::MovImm: case MOp::LoadQ: case MOp::LoadD: case MOp::Lea: case MOp::Shr:
            case MOp::VCopy: case MOp::VZero: case MOp::VOnes: case MOp::VLoad: case MOp::VLoadDQ: case MOp::VLoadSS:
            case MOp::VBcastMem: case MOp::VBcastReg: case MOp::VMovD: case MOp::VPBcastD: case MOp::VPCmpGtD:
            case MOp::VMaskLoad: case MOp::VPMaskLoad: case MOp::VBin: case MOp::VBinSS: case MOp::VFma: case MOp::VBlend:
            case MOp::VExtract: case MOp::VShuf: case MOp::Alu: case MOp::AluI:
                return m.def >= 0;
            default: return false;
        }
    }

    void dce() {
        for (;;) {
            std::vector<int> uses(L.vregs.size(), 0);
            for (const MInst& m : L.code) for_uses(m, [&](int v) { ++uses[size_t(v)]; });
            bool changed = false;
            std::vector<MInst> out;
            out.reserve(L.code.size());
            for (size_t i = 0; i < L.code.size(); ++i) {
                const MInst& m = L.code[i];
                const bool flags_feed = i + 1 < L.code.size() && L.code[i + 1].op == MOp::Jcc;
                // rmw defs read themselves: dead iff no OTHER instruction reads the register
                const int self = (m.rmw && m.def >= 0) ? 1 : 0;
                if (pure(m) && !flags_feed && uses[size_t(m.def)] - self == 0) {
                    changed = true;
                    continue;
                }
                out.push_back(m);
            }
            L.code = std::move(out);
            if (!changed) return;
        }
    }

    // ---- liveness + interference --------------------------------------------------------
    void build() {
        local_.assign(L.vregs.size(), -1);
        nv_ = {0, 0};
        global_[0].clear();
        global_[1].clear();
        auto touch = [&](int v) {
            if (local_[size_t(v)] >= 0) return;
            const int c = cls(v);
            if (nv_[size_t(c)] >= 64) fail(std::format("wave.ra: more than 64 virtual {} registers (exact uint64_t[64] interference "
                                                          "bitsets); lower the unroll factor", c ? "vector" : "general-purpose"));
            local_[size_t(v)] = nv_[size_t(c)]++;
            global_[size_t(c)].push_back(v);
        };
        for (const MInst& m : L.code) {
            for_uses(m, touch);
            for_defs(m, touch);
        }
        // basic blocks
        const size_t n = L.code.size();
        std::vector<size_t> starts;
        std::vector<int> block_of(n, -1);
        std::map<int, int> label_block;
        for (size_t i = 0; i < n; ++i) {
            const MInst& m = L.code[i];
            const bool start = i == 0 || m.op == MOp::Label ||
                               (i > 0 && (L.code[i - 1].op == MOp::Jcc || L.code[i - 1].op == MOp::Jmp || L.code[i - 1].op == MOp::Ret));
            if (start) starts.push_back(i);
            block_of[i] = int(starts.size() - 1);
            if (m.op == MOp::Label) label_block[m.label] = block_of[i];
        }
        const size_t nb = starts.size();
        std::vector<std::vector<int>> succ(nb);
        for (size_t b = 0; b < nb; ++b) {
            const size_t end = b + 1 < nb ? starts[b + 1] : n;
            const MInst& last = L.code[end - 1];
            if (last.op == MOp::Jcc || last.op == MOp::Jmp) succ[b].push_back(label_block.at(last.label));
            if (last.op != MOp::Jmp && last.op != MOp::Ret && b + 1 < nb) succ[b].push_back(int(b + 1));
        }
        using Bits = std::array<uint64_t, 2>;
        auto bit = [&](int v) { return uint64_t(1) << local_[size_t(v)]; };
        std::vector<Bits> gen(nb, Bits{}), kill(nb, Bits{}), in(nb, Bits{}), out(nb, Bits{});
        for (size_t b = 0; b < nb; ++b) {
            const size_t end = b + 1 < nb ? starts[b + 1] : n;
            for (size_t i = starts[b]; i < end; ++i) {
                const MInst& m = L.code[i];
                for_uses(m, [&](int v) {
                    if (!(kill[b][size_t(cls(v))] & bit(v))) gen[b][size_t(cls(v))] |= bit(v);
                });
                for_defs(m, [&](int v) { kill[b][size_t(cls(v))] |= bit(v); });
            }
        }
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t bi = nb; bi-- > 0;) {
                Bits o{};
                for (int s : succ[bi]) {
                    o[0] |= in[size_t(s)][0];
                    o[1] |= in[size_t(s)][1];
                }
                Bits ni{(o[0] & ~kill[bi][0]) | gen[bi][0], (o[1] & ~kill[bi][1]) | gen[bi][1]};
                if (ni != in[bi] || o != out[bi]) {
                    in[bi] = ni;
                    out[bi] = o;
                    changed = true;
                }
            }
        }
        for (auto& a : adj_) a.fill(0);
        range_len_.assign(L.vregs.size(), 0);
        copies_[0].clear();
        copies_[1].clear();
        auto edge = [&](int a, int b) {
            if (a == b || cls(a) != cls(b)) return;
            const int c = cls(a);
            adj_[size_t(c)][size_t(local_[size_t(a)])] |= bit(b);
            adj_[size_t(c)][size_t(local_[size_t(b)])] |= bit(a);
        };
        for (size_t b = 0; b < nb; ++b) {
            const size_t end = b + 1 < nb ? starts[b + 1] : n;
            Bits live = out[b];
            for (size_t i = end; i-- > starts[b];) {
                const MInst& m = L.code[i];
                const bool is_copy = m.op == MOp::Mov || m.op == MOp::VCopy;
                for_defs(m, [&](int d) {
                    const int c = cls(d);
                    uint64_t lv = live[size_t(c)];
                    if (is_copy && m.u[0] >= 0) lv &= ~bit(m.u[0]);
                    while (lv) {
                        const int k = std::countr_zero(lv);
                        lv &= lv - 1;
                        edge(d, global_[size_t(c)][size_t(k)]);
                    }
                });
                // all defs of one instruction are written together
                std::vector<int> ds;
                for_defs(m, [&](int d) { ds.push_back(d); });
                for (size_t x = 0; x < ds.size(); ++x) {
                    for (size_t y = x + 1; y < ds.size(); ++y) edge(ds[x], ds[y]);
                }
                if (m.op == MOp::VGather) {  // hardware #UD unless dst, index, mask pairwise differ
                    edge(m.def, m.u[0]);
                    edge(m.def, m.clob);
                    edge(m.u[0], m.clob);
                }
                if (is_copy && m.u[0] >= 0 && cls(m.def) == cls(m.u[0])) copies_[size_t(cls(m.def))].emplace_back(m.def, m.u[0]);
                for_defs(m, [&](int d) { live[size_t(cls(d))] &= ~bit(d); });
                for_uses(m, [&](int v) { live[size_t(cls(v))] |= bit(v); });
                for (int c = 0; c < 2; ++c) {
                    uint64_t lv = live[size_t(c)];
                    while (lv) {
                        const int k = std::countr_zero(lv);
                        lv &= lv - 1;
                        ++range_len_[size_t(global_[size_t(c)][size_t(k)])];
                    }
                }
            }
        }
    }

    // ---- coalescing + exact coloring ----------------------------------------------------
    int failed_class_ = -1;

    bool color_all(bool conservative) {
        phys.assign(L.vregs.size(), -1);
        coalesced_ = 0;
        for (int c = 0; c < 2; ++c) {
            if (!color_class(c, conservative)) {
                failed_class_ = c;
                return false;
            }
        }
        return true;
    }

    bool color_class(int c, bool conservative) {
        const int nv = nv_[size_t(c)];
        if (nv == 0) return true;
        std::vector<int> regs;
        const uint16_t avail = c ? A.vecs : A.gprs;
        // prefer registers that need no REX prefix
        static constexpr int kOrderG[] = {0, 1, 2, 8, 9, 10, 11};
        static constexpr int kOrderV[] = {0, 1, 2, 3, 4, 5};
        if (c == 0) {
            for (int r : kOrderG) {
                if (avail & (1u << r)) regs.push_back(r);
            }
        } else {
            for (int r : kOrderV) {
                if (avail & (1u << r)) regs.push_back(r);
            }
        }
        const int K = int(regs.size());
        std::vector<int> parent(static_cast<size_t>(nv));
        for (int i = 0; i < nv; ++i) parent[size_t(i)] = i;
        auto find = [&](int x) {
            while (parent[size_t(x)] != x) x = parent[size_t(x)];
            return x;
        };
        std::array<uint64_t, 64> g = adj_[size_t(c)];
        std::vector<int> fixed(size_t(nv), -1);
        for (int i = 0; i < nv; ++i) {
            const int f = L.vregs[size_t(global_[size_t(c)][size_t(i)])].fixed;
            if (f >= 0) {
                if (!(avail & (1u << f))) fail(std::format("wave.ra: ABI register {} is not declared in abi.reg_graph", f));
                fixed[size_t(i)] = f;
            }
        }
        // copies inside loops first (deeper loops weigh more)
        auto& cps = copies_[size_t(c)];
        std::vector<std::pair<int, int>> order;
        for (const auto& [d, s] : cps) order.emplace_back(local_[size_t(d)], local_[size_t(s)]);
        uint64_t alive = (nv == 64) ? ~uint64_t(0) : ((uint64_t(1) << nv) - 1);
        for (const auto& [a0, b0] : order) {
            const int a = find(a0), b = find(b0);
            if (a == b) continue;
            if (g[size_t(a)] & (uint64_t(1) << b)) continue;
            const int fa = fixed[size_t(a)], fb = fixed[size_t(b)];
            if (fa >= 0 && fb >= 0 && fa != fb) continue;
            const int fc = fa >= 0 ? fa : fb;
            if (fc >= 0) {
                bool clash = false;
                uint64_t nb = g[size_t(a)] | g[size_t(b)];
                while (nb) {
                    const int k = std::countr_zero(nb);
                    nb &= nb - 1;
                    clash |= fixed[size_t(k)] == fc;
                }
                if (clash) continue;
            }
            if (conservative) {  // Briggs: fewer than K significant-degree neighbours
                uint64_t nb = g[size_t(a)] | g[size_t(b)];
                int sig = 0;
                while (nb) {
                    const int k = std::countr_zero(nb);
                    nb &= nb - 1;
                    sig += std::popcount(g[size_t(k)] & alive) >= K;
                }
                if (sig >= K) continue;
            }
            // merge b into a
            parent[size_t(b)] = a;
            g[size_t(a)] |= g[size_t(b)];
            uint64_t nb = g[size_t(b)];
            while (nb) {
                const int k = std::countr_zero(nb);
                nb &= nb - 1;
                g[size_t(k)] = (g[size_t(k)] & ~(uint64_t(1) << b)) | (uint64_t(1) << a);
            }
            g[size_t(b)] = 0;
            alive &= ~(uint64_t(1) << b);
            fixed[size_t(a)] = fc;
            ++coalesced_;
        }
        // exact DSATUR with backtracking over the representatives
        std::vector<int> nodes;
        for (int i = 0; i < nv; ++i) {
            if (find(i) == i) nodes.push_back(i);
        }
        std::vector<int> col(size_t(nv), -1);
        for (int i : nodes) col[size_t(i)] = fixed[size_t(i)];
        for (int i : nodes) {
            if (col[size_t(i)] < 0) continue;
            uint64_t nb = g[size_t(i)];
            while (nb) {
                const int k = std::countr_zero(nb);
                nb &= nb - 1;
                if (col[size_t(k)] == col[size_t(i)]) return false;
            }
        }
        long steps = 0;
        std::function<bool()> solve = [&]() -> bool {
            if (++steps > 200000) return false;
            int best = -1, best_sat = -1, best_deg = -1;
            for (int i : nodes) {
                if (col[size_t(i)] >= 0) continue;
                uint32_t used = 0;
                uint64_t nb = g[size_t(i)];
                while (nb) {
                    const int k = std::countr_zero(nb);
                    nb &= nb - 1;
                    if (col[size_t(k)] >= 0) used |= 1u << col[size_t(k)];
                }
                const int sat = std::popcount(used), deg = std::popcount(g[size_t(i)]);
                if (sat > best_sat || (sat == best_sat && deg > best_deg)) {
                    best = i;
                    best_sat = sat;
                    best_deg = deg;
                }
            }
            if (best < 0) return true;
            uint32_t used = 0;
            uint64_t nb = g[size_t(best)];
            while (nb) {
                const int k = std::countr_zero(nb);
                nb &= nb - 1;
                if (col[size_t(k)] >= 0) used |= 1u << col[size_t(k)];
            }
            for (int r : regs) {
                if (used & (1u << r)) continue;
                col[size_t(best)] = r;
                if (solve()) return true;
                col[size_t(best)] = -1;
            }
            return false;
        };
        if (!solve()) return false;
        for (int i = 0; i < nv; ++i) phys[size_t(global_[size_t(c)][size_t(i)])] = col[size_t(find(i))];
        return true;
    }

    // ---- rematerialization splitting ------------------------------------------------------
    int leaf_of(int loop) const {
        return (loop >= 0 && L.loops[size_t(loop)].leaf) ? loop : -1;
    }

    // Emits the remat definition of `kind` into a fresh vreg (inserted at `pos`).
    // `o` is a copy: every vr() below grows L.vregs, which would invalidate a
    // reference into the old allocation (read again for provenance after it).
    int remat_at(std::vector<MInst>& code, size_t pos, int src, int loop, int prov) {
        const VReg o = L.vregs[size_t(src)];
        std::vector<MInst> seq;
        auto vr = [&](bool vec) {
            L.vregs.push_back(VReg{vec});
            L.vregs.back().remat = o.remat;
            L.vregs.back().off = o.off;
            L.vregs.back().imm = o.imm;
            return int(L.vregs.size() - 1);
        };
        int nv = -1;
        switch (o.remat) {
            case Remat::CtxQword: {
                nv = vr(false);
                MInst m{.op = MOp::LoadQ, .def = nv};
                m.has_mem = true;
                m.m = MMem{L.ctx, -1, 1, o.off};
                seq.push_back(m);
                break;
            }
            case Remat::CtxF32: {
                nv = vr(true);
                MInst m{.op = MOp::VLoadSS, .def = nv};
                m.has_mem = true;
                m.m = MMem{L.ctx, -1, 1, o.off};
                seq.push_back(m);
                break;
            }
            case Remat::CtxBcast: {
                nv = vr(true);
                MInst m{.op = MOp::VBcastMem, .def = nv};
                m.has_mem = true;
                m.m = MMem{L.ctx, -1, 1, o.off};
                seq.push_back(m);
                break;
            }
            case Remat::Imm: {
                nv = vr(false);
                seq.push_back(MInst{.op = MOp::MovImm, .def = nv, .imm = o.imm});
                break;
            }
            case Remat::Iota: {
                int base = L.rodata;
                if (base < 0) {
                    L.vregs.push_back(VReg{false});
                    L.vregs.back().remat = Remat::CtxQword;
                    base = int(L.vregs.size() - 1);
                    MInst lq{.op = MOp::LoadQ, .def = base};
                    lq.has_mem = true;
                    lq.m = MMem{L.ctx, -1, 1, 0};
                    seq.push_back(lq);
                }
                nv = vr(true);
                MInst m{.op = MOp::VLoadDQ, .def = nv};
                m.has_mem = true;
                m.m = MMem{base, -1, 1, abi::kIotaOffset};
                seq.push_back(m);
                break;
            }
            case Remat::None: fail("internal: remat of a non-rematerializable value");
        }
        const int p = L.add_prov(std::format("remat: {} (re-derived from immutable {}; zero stack spills)",
                                             L.prov[size_t(prov)].l2.substr(0, 60),
                                             o.remat == Remat::Imm ? "immediate" : o.remat == Remat::Iota ? "rodata.lane_iota" : "KernelCtx"),
                                 L.prov[size_t(prov)].l0);
        for (MInst& m : seq) {
            m.prov = p;
            m.loop = loop;
        }
        code.insert(code.begin() + std::ptrdiff_t(pos), seq.begin(), seq.end());
        return nv;
    }

    bool split_one() {
        // candidates: rematerializable, used, longest live range first
        std::vector<int> cand;
        for (size_t v = 0; v < L.vregs.size(); ++v) {
            const VReg& r = L.vregs[v];
            if (r.remat == Remat::None || r.fixed >= 0 || r.level >= 2 || local_.size() <= v || local_[v] < 0) continue;
            if (failed_class_ >= 0 && cls(int(v)) != failed_class_) continue;
            if (r.remat == Remat::CtxQword || r.remat == Remat::CtxF32 || r.remat == Remat::CtxBcast) {
                if (L.ctx < 0) continue;
            }
            cand.push_back(int(v));
        }
        std::sort(cand.begin(), cand.end(), [&](int a, int b) {
            if (L.vregs[size_t(a)].level != L.vregs[size_t(b)].level) return L.vregs[size_t(a)].level < L.vregs[size_t(b)].level;
            return range_len_[size_t(a)] > range_len_[size_t(b)];
        });
        // Speculative pass: keep the first single split that makes the graph colorable (the
        // cheapest fix: e.g. re-broadcasting %vlo next to vmaxps frees a register, re-broadcasting
        // %vhi does not because the vmaxps result is still live at that point).
        const std::vector<MInst> code0 = L.code;
        const std::vector<VReg> vregs0 = L.vregs;
        const size_t prov0 = L.prov.size();
        const int splits0 = remat_splits;
        auto restore = [&] {
            L.code = code0;
            L.vregs = vregs0;
            L.prov.resize(prov0);
            remat_splits = splits0;
        };
        for (int v : cand) {
            if (split(v, vregs0[size_t(v)].level + 1)) {
                dce();
                build();
                if (color_all(false) || color_all(true)) return true;
            }
            restore();
        }
        // No single split suffices: apply the heuristic choice (longest live range) and iterate.
        for (int v : cand) {
            if (split(v, L.vregs[size_t(v)].level + 1)) return true;
            L.vregs[size_t(v)].level = 2;
        }
        return false;
    }

    // level 1: uses inside a leaf loop share one remat in that loop's preheader; other uses
    //          get a remat right before them.  level 2: every use gets its own remat.
    bool split(int v, int level) {
        std::vector<MInst>& code = L.code;
        // locate the (single) definition and the uses
        std::vector<size_t> uses;
        size_t def_pos = SIZE_MAX;
        for (size_t i = 0; i < code.size(); ++i) {
            bool u = false;
            for_uses(code[i], [&](int x) { u |= x == v; });
            if (u) uses.push_back(i);
            if (code[i].def == v && !code[i].rmw) def_pos = i;
        }
        if (uses.empty() || def_pos == SIZE_MAX) return false;
        for (size_t i = 0; i < code.size(); ++i) {
            if (code[i].def == v && code[i].rmw) return false;  // redefined (not a pure value)
        }
        // plan insertion points (positions refer to the current vector, processed descending)
        struct Plan {
            size_t pos;
            std::vector<size_t> users;
            int loop;
        };
        std::vector<Plan> plans;
        std::map<int, size_t> leaf_plan;
        for (size_t ui : uses) {
            const int lf = level == 1 ? leaf_of(code[ui].loop) : -1;
            const int def_leaf = leaf_of(code[def_pos].loop);
            if (lf >= 0 && lf != def_leaf) {
                auto it = leaf_plan.find(lf);
                if (it == leaf_plan.end()) {
                    size_t mark = SIZE_MAX;
                    for (size_t i = 0; i < code.size(); ++i) {
                        if (code[i].op == MOp::LoopMark && code[i].imm == lf) mark = i;
                    }
                    if (mark == SIZE_MAX) fail("internal: loop mark missing");
                    leaf_plan[lf] = plans.size();
                    plans.push_back(Plan{mark + 1, {ui}, lf});
                } else {
                    plans[it->second].users.push_back(ui);
                }
            } else {
                plans.push_back(Plan{ui, {ui}, code[ui].loop});
            }
        }
        // a split that only recreates the same live range buys nothing
        if (plans.size() == 1 && plans[0].pos == def_pos + 1) {
            L.vregs[size_t(v)].level = level;
            return false;
        }
        const int prov = code[def_pos].prov;
        std::sort(plans.begin(), plans.end(), [](const Plan& a, const Plan& b) { return a.pos > b.pos; });
        for (const Plan& p : plans) {
            // rename first (indices at/after p.pos shift once the remat is inserted)
            const int nv = remat_at(code, p.pos, v, p.loop, prov);
            const size_t shift = (L.vregs[size_t(v)].remat == Remat::Iota && L.rodata < 0) ? 2 : 1;
            for (size_t ui : p.users) {
                MInst& m = code[ui >= p.pos ? ui + shift : ui];
                for (int& x : m.u) {
                    if (x == v) x = nv;
                }
                if (m.has_mem) {
                    if (m.m.base == v) m.m.base = nv;
                    if (m.m.index == v) m.m.index = nv;
                }
                if (m.clob == v) m.clob = nv;
            }
            L.vregs[size_t(nv)].level = level;
        }
        L.vregs[size_t(v)].level = level;
        ++remat_splits;
        return true;
    }
};

// =====================================================================================
// 4. emission
// =====================================================================================
struct AbiShape {
    abi::KernelAbi tag;
    std::string_view sig;   // parameter kinds -> result
    std::string_view regs;  // positional register binding
};

// Gated FFI shapes (src/jot_runtime_win64.hpp). A unit matching none of them still compiles
// and certifies (KernelAbi::WaveGeneric) but has no FFI ingress gate.
inline constexpr AbiShape kShapes[] = {
    {abi::KernelAbi::DotF32, "u64,f32*,f32*->f32", "p0=1,p1=2,p2=8,rodata=9"},
    {abi::KernelAbi::AxpyF32, "u64,f32*,f32*mut,f32->void", "p0=1,p1=2,p2=8,ctx=9"},
    {abi::KernelAbi::ClampSumF32, "u64,f32*,f32,f32->f32", "p0=1,p1=2,ctx=9"},
    {abi::KernelAbi::SpmvCsrF32, "u64,csr_ptr*,index<p4>*,f32*,f32*,f32*mut->void", "p0=1,p1=2,p2=8,ctx=9"},
};

inline abi::KernelAbi resolve_abi(const Program& P) {
    std::string sig, regs;
    for (size_t i = 0; i < P.params.size(); ++i) {
        const WParam& w = P.params[i];
        if (i) sig += ',';
        if (w.k == WParam::K::U64) sig += "u64";
        else if (w.k == WParam::K::F32) sig += "f32";
        else if (w.is_index) sig += std::format("index<p{}>*", w.index_domain);
        else if (w.type_text.find("csr_ptr<") != std::string::npos) sig += "csr_ptr*";
        else sig += std::string(w.elem_f32 ? "f32*" : w.es == 8 ? "u64*" : "u32*") + (w.mut ? "mut" : "");
    }
    sig += "->" + P.ret_type;
    for (size_t i = 0; i < P.params.size(); ++i) {
        if (P.params[i].in_reg >= 0) regs += std::format("{}p{}={}", regs.empty() ? "" : ",", i, P.params[i].in_reg);
    }
    if (P.abi.rodata_reg >= 0) regs += std::format("{}rodata={}", regs.empty() ? "" : ",", P.abi.rodata_reg);
    if (P.abi.ctx_reg >= 0) regs += std::format("{}ctx={}", regs.empty() ? "" : ",", P.abi.ctx_reg);
    for (const AbiShape& s : kShapes) {
        if (s.sig == sig && s.regs == regs) return s.tag;
    }
    return abi::KernelAbi::WaveGeneric;
}

inline const char* op_name(uint8_t opc, bool packed) {
    switch (opc) {
        case 0x58: return packed ? "vaddps" : "vaddss";
        case 0x59: return packed ? "vmulps" : "vmulss";
        case 0x5C: return packed ? "vsubps" : "vsubss";
        case 0x5D: return packed ? "vminps" : "vminss";
        case 0x5F: return packed ? "vmaxps" : "vmaxss";
        default: fail("internal: unknown FP opcode");
    }
}

inline CompiledKernel emit_kernel(const Program& P, Lowerer& L, const Allocator& RA) {
    using namespace x64;
    CodeBuffer b;
    Asm a(b);
    std::vector<CodeBuffer::Label> labels;
    for (int i = 0; i < L.n_labels; ++i) labels.push_back(b.new_label());
    auto R = [&](int v) {
        const int p = RA.phys[size_t(v)];
        if (p < 0) fail("internal: unallocated virtual register");
        return uint8_t(p);
    };
    auto M = [&](const MMem& m) {
        Mem x{R(m.base)};
        if (m.index >= 0) {
            x.index = int8_t(R(m.index));
            x.scale = m.scale;
        }
        x.disp = m.disp;
        return x;
    };
    auto rm = [&](const MInst& m, int ui) { return m.has_mem ? RM::m(M(m.m)) : RM::r(R(m.u[size_t(ui)])); };
    std::vector<RegimeLoop> loops;
    std::map<int, size_t> loop_start;
    for (const MInst& m : L.code) {
        const Prov& pv = L.prov[size_t(m.prov)];
        b.context(pv.l2, pv.l0);
        switch (m.op) {
            case MOp::Entry:
            case MOp::LoopMark: break;
            case MOp::Label:
                if (m.align) b.align(P.dsb_align, "code.dsb_align: wave.for main loop entry");
                b.bind(labels[size_t(m.label)]);
                if (m.tag >= 0) loop_start[m.tag] = b.bytes.size();
                break;
            case MOp::Jmp: b.jmp_auto(labels[size_t(m.label)], "jmp"); break;
            case MOp::Jcc: {
                const Cond c = Cond(m.sub);
                b.jcc_auto(c, labels[size_t(m.label)], std::format("j{}", cond_name(c)));
                if (m.tag >= 0) {
                    const size_t s = loop_start.at(m.tag);
                    loops.push_back(RegimeLoop{L.loop_names[size_t(m.tag)], s, b.bytes.size() - s});
                }
                break;
            }
            case MOp::Ret:
                a.vzeroupper();
                a.ret();
                break;
            case MOp::Mov:
                if (R(m.def) != R(m.u[0])) a.mov_rr64(R(m.def), R(m.u[0]));
                break;
            case MOp::MovImm:
                if (m.imm >= 0 && m.imm <= 0xFFFFFFFFll) a.mov_r32_imm32(R(m.def), uint32_t(m.imm));
                else a.mov_r64_imm64(R(m.def), uint64_t(m.imm));
                break;
            case MOp::LoadQ: a.mov_r64_mem(R(m.def), M(m.m)); break;
            case MOp::LoadD: a.mov_r32_mem(R(m.def), M(m.m)); break;
            case MOp::StoreQ: a.mov_mem_r(M(m.m), R(m.u[0]), true); break;
            case MOp::StoreD: a.mov_mem_r(M(m.m), R(m.u[0]), false); break;
            case MOp::Lea: a.lea_r64(R(m.def), M(m.m)); break;
            case MOp::Alu: {
                static constexpr uint8_t kOpc[8] = {0x01, 0x09, 0x11, 0x19, 0x21, 0x29, 0x31, 0x39};
                static constexpr const char* kName[8] = {"add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"};
                a.alu_rr(kOpc[m.sub & 7], kName[m.sub & 7], R(m.def), R(m.u[0]), m.l);
                break;
            }
            case MOp::AluI: a.grp1_imm(m.sub, m.def >= 0 ? R(m.def) : R(m.u[0]), m.imm, m.l); break;
            case MOp::CmpRR: a.cmp_rr64(R(m.u[0]), R(m.u[1])); break;
            case MOp::TestRR: a.test_rr64(R(m.u[0]), R(m.u[0])); break;
            case MOp::Shr: a.shr_ri64(R(m.def), uint8_t(m.imm)); break;
            case MOp::Dec: a.dec_r(R(m.def), true); break;
            case MOp::Inc: a.inc_r(R(m.def), true); break;
            case MOp::VCopy:
                if (R(m.def) != R(m.u[0])) a.vmovaps_rr(R(m.def), R(m.u[0]), true);
                break;
            case MOp::VZero: a.vxorps(R(m.def), R(m.def), R(m.def), false); break;
            case MOp::VOnes: a.vpcmpeqd_allones(R(m.def)); break;
            case MOp::VLoad: a.vmovups_load(R(m.def), M(m.m)); break;
            case MOp::VLoadDQ: a.vmovdqu_load(R(m.def), M(m.m)); break;
            case MOp::VStore: a.vmovups_store(M(m.m), R(m.u[0])); break;
            case MOp::VLoadSS: a.vmovss_load(R(m.def), M(m.m)); break;
            case MOp::VStoreSS: a.vmovss_store(M(m.m), R(m.u[0])); break;
            case MOp::VBcastMem: a.vbroadcastss(R(m.def), M(m.m)); break;
            case MOp::VBcastReg: a.vbroadcastss_rr(R(m.def), R(m.u[0])); break;
            case MOp::VMovD: a.vmovd_from_gp32(R(m.def), R(m.u[0])); break;
            case MOp::VPBcastD: a.vpbroadcastd(R(m.def), R(m.u[0])); break;
            case MOp::VPCmpGtD: a.vpcmpgtd(R(m.def), R(m.u[0]), rm(m, 1)); break;
            case MOp::VMaskLoad: a.vmaskmovps_load(R(m.def), R(m.u[0]), M(m.m)); break;
            case MOp::VPMaskLoad: a.vpmaskmovd_load(R(m.def), R(m.u[0]), M(m.m)); break;
            case MOp::VMaskStore: a.vmaskmovps_store(M(m.m), R(m.u[0]), R(m.u[1])); break;
            case MOp::VGather: a.vgatherdps(R(m.def), R(m.m.base), R(m.u[0]), 4, m.m.disp, R(m.clob), true); break;
            case MOp::VBin: {
                const char* nm = op_name(m.sub, true);
                a.vps_op(nm, m.sub, R(m.def), R(m.u[0]), rm(m, 1), m.l);
                break;
            }
            case MOp::VBinSS: {
                const char* nm = op_name(m.sub, false);
                a.vss_op(nm, m.sub, R(m.def), R(m.u[0]), rm(m, 1));
                break;
            }
            case MOp::VFma: a.vfmadd231(R(m.def), R(m.u[0]), rm(m, 1), m.sub == 1, m.l); break;
            case MOp::VBlend: a.vblendvps(R(m.def), R(m.u[0]), rm(m, 1), R(m.u[2])); break;
            case MOp::VExtract: a.vextractf128(R(m.def), R(m.u[0]), 1); break;
            case MOp::VShuf: a.vshufps(R(m.def), R(m.u[0]), R(m.u[0]), uint8_t(m.imm), false); break;
        }
    }
    b.finalize();
    CompiledKernel k;
    k.code = std::move(b.bytes);
    k.provenance = std::move(b.provenance);
    if (!loops.empty()) {
        k.hot_loop_offset = loops.front().offset;
        k.hot_loop_bytes = loops.front().bytes;
    }
    k.loops = std::move(loops);
    return k;
}

}  // namespace wave

inline std::expected<CompiledKernel, std::string> compile_wave(const UnitIR& ir) {
    try {
        wave::Program P;
        wave::Parser(P).parse(ir);
        wave::Lowerer L(P);
        L.lower();
        wave::Allocator RA(L, P.abi);
        RA.run();
        CompiledKernel k = wave::emit_kernel(P, L, RA);
        k.unit_name = P.unit;
        k.template_name = "uop.lower(wave_ssa)";
        k.abi = wave::resolve_abi(P);
        k.regime_plan.clear();
        k.ra_summary = RA.ra_summary;
        return k;
    } catch (const std::exception& e) {
        return std::unexpected(std::format("wave compiler: {}", e.what()));
    }
}

}  // namespace jot
