// jot_arm64_wave_compiler.hpp -- generic L2 @wave SSA -> AArch64 NEON compiler (UNTRUSTED; namespace jot)
//
// Phase 2.5 Slice B. Any pure (capability-free) @wave unit or @module compiles to AArch64 from its typed SSA:
// no per-kernel template. The ISA-independent front end (wave::Parser -> wave::Program) is shared with the
// x86-64 compiler; this file is a second, independent back end. Everything it produces is re-decoded by the
// independent ARM64 Minimal TCB (jot_arm64_tcb.hpp) under an Arm64VerifyPolicy and executed only on its
// certified architectural emulator: a compiler bug can only cause a rejection or a parity failure, never the
// execution of unverified bytes.
//
//   ABI (AAPCS64, no KernelCtx): the k-th integer / bool / region-pointer parameter arrives in x<k> (k < 8), the
//   k-th f32 / f64 parameter in s<k> / d<k>; the result leaves in x0 / s0 / d0 (or void). @fn helpers of a
//   @module use the same convention; call.direct is `bl rel26` to the helper's 16-byte aligned span.
//
//   values      integers / bool: one 64-bit GPR, NORMALIZED to their width exactly like the x86-64 back end
//               (unsigned / bool zero-extended, signed sign-extended); f32 / f64: the low lane of a V register;
//               v<8,f32> / v<8,i32|u32> / mask<8> (2 x 4s) and v<4,f64> / v<4,i64|u64> / mask<4> (2 x 2d): two q
//               registers (lo = lanes 0..3 / 0..1, hi = lanes 4..7 / 2..3).
//   allocation  structured positions (one walk in emission order; loop bodies are numbered once and every
//               unrolled copy shares its homes), live intervals extended over every enclosing loop a value is
//               live into, union of iter / result alias groups, linear scan with strict expiry (a result never
//               shares a register with an operand of its own statement). Pools: volatile x0..x13, v0..v7,
//               v16..v27; callee-saved x19..x28, v8..v15 (scalar f32 / f64 across calls: AAPCS64 preserves the
//               low 64 bits only; 128-bit values that live across a call always spill). Scratch: x14..x17,
//               v28..v31 (statement-local). Spills: [sp, #off] 8-byte (GPR, f32 / f64) or 16-byte (q) slots in a
//               verified structured spill frame (sub sp; ascending stp of the saved registers; reverse epilogue).
//   semantics   bit-exact with the x86-64 back end: checked division (fallback on a zero divisor and INT_MIN / -1),
//               truncating f -> i casts return the x86 integer indefinite value (INT_MIN) on NaN / overflow,
//               fmin / fmax = (a < b) ? a : b / (a > b) ? a : b (fcmp + fcsel, fcmgt + bsl), ordered float
//               compares, the same wave.for trip counts (leaf: floor((ub - lb) / S) with unroll + split
//               accumulators + pairwise combine tree + 1x cleanup; outer: the cmp / jb latch), the same
//               reduce.add trees, the wave.while hardware step budget (saturating param + c / param * c).
#pragma once

#include "jot_arm64_encoder.hpp"
#include "jot_arm64_tcb.hpp"
#include "jot_wave_compiler.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace jot {

// One parameter of a compiled ARM64 unit (AAPCS64 argument register assignment).
struct Arm64ParamAbi {
    enum class K : uint8_t { Gpr, Fp, Region };
    std::string name;
    K k = K::Gpr;
    wave::Ty ty = wave::Ty::U64;  // scalar type (Gpr / Fp)
    unsigned reg = 0;             // x<reg> (Gpr / Region) or s<reg> / d<reg> (Fp)
    bool mut = false;             // region_mut
    uint32_t es = 0;              // region element size
};

struct Arm64CompiledUnit {
    std::string unit_name;
    std::string target = std::string(kArm64Target);
    std::string lowering;                 // "template:<kernel lowering>" or "wave_ssa.generic"
    bool generic = false;
    std::vector<uint8_t> code;
    std::vector<ProvenanceEntry> provenance;
    std::vector<Arm64FunctionSpan> spans;  // generic units: one span per function (entry first)
    Arm64VerifyPolicy policy;              // default (zero-stack leaf) or frame / call-graph policy
    std::vector<Arm64ParamAbi> params;
    std::string ret_type = "void";
    wave::Ty ret_ty = wave::Ty::U64;
    bool void_ret = true;
    uint32_t fn_count = 1;
    uint32_t call_depth = 0;
    uint32_t call_stack_bytes = 0;
    uint32_t frame_bytes = 0;              // entry function frame F (0: zero-stack leaf)
    uint32_t saved_gprs = 0, saved_vecs = 0;
    uint32_t spills = 0;                   // spilled live intervals (all functions)
    std::optional<Arm64CompiledKernel> kernel;  // template path
    std::string summary;
};

namespace arm64_wave {

using wave::fail;
using wave::Op;
using wave::Operand;
using wave::Ty;
using M = Arm64GenAsm::M;
using Label = Arm64CodeBuffer::Label;

inline constexpr unsigned kScrG0 = 14, kScrGN = 4;  // x14..x17
inline constexpr unsigned kScrV0 = 28, kScrVN = 4;  // v28..v31

enum class Cls : uint8_t { G, F, Q };

inline Cls cls_of(Ty t) {
    if (wave::is_gpr_ty(t)) return Cls::G;
    if (wave::is_fscalar(t)) return Cls::F;
    return Cls::Q;
}

// home of one part of a value: a register or a frame slot (offset relative to the slot area)
struct Loc {
    bool reg = false;
    bool vec = false;
    unsigned r = 0;
    uint32_t slot = 0;
};

struct FnResult {
    std::string name;
    uint32_t offset = 0, size = 0;
    bool has_frame = false;
    uint32_t frame_bytes = 0, saved_end = 0;
    uint32_t saved_gprs = 0, saved_vecs = 0;
    uint32_t spills = 0;
    std::vector<int> callees;
};

class FnCodegen {
public:
    FnCodegen(const wave::Program& p, Arm64GenAsm& a, const std::vector<Label>& fn_labels, Label pool) : P(p), A(a), fn_labels_(fn_labels), pool_(pool) {}

    FnResult run() {
        nv_ = int(P.values.size());
        np_ = int(P.params.size());
        vinfo_.resize(size_t(nv_ + np_));
        for (int v = 0; v < nv_; ++v) vinfo_[size_t(v)].cls = cls_of(P.values[size_t(v)].ty);
        for (int i = 0; i < np_; ++i) {
            const wave::WParam& w = P.params[size_t(i)];
            vinfo_[size_t(nv_ + i)].cls = w.k == wave::WParam::K::Fp ? Cls::F : Cls::G;
        }
        assign_param_regs();
        number_block(P.top);
        finish_intervals();
        allocate();
        emit_function();
        return res_;
    }

private:
    const wave::Program& P;
    Arm64GenAsm& A;
    const std::vector<Label>& fn_labels_;
    Label pool_;  // the @const tables behind the code
    FnResult res_;
    int nv_ = 0, np_ = 0;

    struct VInfo {
        Cls cls = Cls::G;
        int start = INT_MAX, end = -1;
        int parent = -1;  // union-find
        int pref = -1;    // preferred register (parameter arrival)
    };
    std::vector<VInfo> vinfo_;
    std::vector<unsigned> param_reg_;  // arrival register per parameter (x<k> / v<k>)

    // ---- positions ------------------------------------------------------------------------------
    struct LoopRec {
        int start = 0, end = 0;
    };
    struct UseRec {
        int v = 0, pos = 0;
        std::vector<int> loops;
    };
    int pos_ = 0;
    std::vector<LoopRec> loops_;
    std::vector<int> loop_stack_;
    std::vector<UseRec> uses_;
    std::vector<int> call_pos_;
    bool has_calls_ = false;
    // per-statement auxiliary pseudo values
    std::map<int, int> iv_pseudo_cnt_, iv_pseudo_c2_, lim_pseudo_, rem_pseudo_;
    std::map<std::pair<int, int>, int> acc_pseudo_;  // (for stmt, iter j * 16 + u) -> pseudo value

    int new_pseudo(Cls c) {
        VInfo vi;
        vi.cls = c;
        vinfo_.push_back(vi);
        return int(vinfo_.size() - 1);
    }
    int vid(const Operand& o) const {
        if (o.k == Operand::K::Val) return o.id;
        if (o.k == Operand::K::Param) return nv_ + o.id;
        return -1;
    }
    void def(int v, int p) {
        if (v < 0) return;
        VInfo& i = vinfo_[size_t(v)];
        i.start = std::min(i.start, p);
        i.end = std::max(i.end, p);
    }
    void use(int v, int p) {
        if (v < 0) return;
        uses_.push_back(UseRec{v, p, loop_stack_});
    }
    void use_op(const Operand& o, int p) { use(vid(o), p); }

    int find(int v) {
        while (vinfo_[size_t(v)].parent >= 0) v = vinfo_[size_t(v)].parent;
        return v;
    }
    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a != b) vinfo_[size_t(b)].parent = a;
    }

    void assign_param_regs() {
        unsigned ng = 0, nf = 0;
        param_reg_.assign(size_t(np_), 0);
        for (int i = 0; i < np_; ++i) {
            const wave::WParam& w = P.params[size_t(i)];
            if (w.k == wave::WParam::K::Fp) {
                if (nf >= 8) fail(std::format("arm64: '{}' has more than 8 f32 / f64 parameters (s0..s7 / d0..d7)", P.unit));
                param_reg_[size_t(i)] = nf++;
            } else {
                if (ng >= 8) fail(std::format("arm64: '{}' has more than 8 integer / region parameters (x0..x7)", P.unit));
                param_reg_[size_t(i)] = ng++;
            }
            vinfo_[size_t(nv_ + i)].pref = int(param_reg_[size_t(i)]);
            def(nv_ + i, 0);
        }
    }

    bool contains_loop(const std::vector<int>& body) const {
        for (int id : body) {
            const wave::SStmt& s = P.stmts[size_t(id)];
            if (s.op == Op::For || s.op == Op::While) return true;
            if (s.op == Op::If || s.op == Op::Switch) {
                if (contains_loop(s.body) || contains_loop(s.body2)) return true;
                for (const auto& cs : s.cases) {
                    if (contains_loop(cs.second)) return true;
                }
            }
        }
        return false;
    }

    // iter value j is an accumulator: yield = fadd(acc, t) | fadd(t, acc) | ffma(a, b, acc), acc used once
    // (the partial sums of all floating-point iter values together: at most 12, as in the x86-64 back end's `split_fits`)
    bool splittable(const wave::SStmt& L, size_t j) const {
        if (!P.reassoc || L.unroll == 1) return false;
        size_t floats = 0;
        for (const int v : L.iters) floats += wave::is_float(P.values[size_t(v)].ty) ? 1u : 0u;
        if (floats * L.unroll > 12) return false;
        const int acc = L.iters[j];
        const Ty t = P.values[size_t(acc)].ty;
        if (!wave::is_float(t)) return false;
        if (P.values[size_t(acc)].uses != 1) return false;
        if (L.body.empty()) return false;
        const wave::SStmt& y = P.stmts[size_t(L.body.back())];
        if (y.op != Op::Yield || y.args[j].k != Operand::K::Val) return false;
        const wave::WValue& yv = P.values[size_t(y.args[j].id)];
        if (yv.def < 0) return false;
        const wave::SStmt& d = P.stmts[size_t(yv.def)];
        if (d.op == Op::FAdd) return d.args[0].is_val(acc) || d.args[1].is_val(acc);
        if (d.op == Op::FFma) return d.args[2].is_val(acc) && !d.args[0].is_val(acc) && !d.args[1].is_val(acc);
        return false;
    }

    // (ub - lb) is a multiple of the step (identical to the x86-64 back end's `divisible`)
    bool divisible(const wave::SStmt& L) const {
        if (L.step == 1) return true;
        auto align_k = [&](const Operand& o) -> uint64_t {
            if (o.k != Operand::K::Val) return 0;
            const wave::WValue& v = P.values[size_t(o.id)];
            if (v.def < 0) return 0;
            const wave::SStmt& d = P.stmts[size_t(v.def)];
            return d.op == Op::AlignDown ? d.uimm : 0;
        };
        auto same = [](const Operand& a, const Operand& b) { return a.k == b.k && (a.k == Operand::K::Imm ? a.imm == b.imm : a.id == b.id); };
        if (const uint64_t k = align_k(L.ub); k && k % L.step == 0 && L.lb.k == Operand::K::Imm && L.lb.imm % L.step == 0) return true;
        if (L.ub.k == Operand::K::Val && P.values[size_t(L.ub.id)].def >= 0) {
            const wave::SStmt& d = P.stmts[size_t(P.values[size_t(L.ub.id)].def)];
            if (d.op == Op::IAdd) {
                for (int i = 0; i < 2; ++i) {
                    const uint64_t k = align_k(d.args[size_t(1 - i)]);
                    if (same(d.args[size_t(i)], L.lb) && k && k % L.step == 0) return true;
                }
            }
        }
        return false;
    }

    void number_block(const std::vector<int>& body) {
        for (int id : body) number_stmt(id);
    }

    void number_stmt(int id) {
        const wave::SStmt& s = P.stmts[size_t(id)];
        switch (s.op) {
            case Op::For: {
                const bool leaf = !contains_loop(s.body);
                if (!leaf && s.unroll != 1) fail("unroll(U > 1) is only supported on innermost wave.for loops");
                const int ls = ++pos_;
                use_op(s.lb, ls);
                use_op(s.ub, ls);
                for (const Operand& o : s.inits) use_op(o, ls);
                def(s.iv, ls);
                for (int it : s.iters) def(it, ls);
                std::vector<int> pseudos;
                if (leaf) {
                    const int cnt = new_pseudo(Cls::G);
                    iv_pseudo_cnt_[id] = cnt;
                    pseudos.push_back(cnt);
                    if (s.unroll > 1) {
                        const int c2 = new_pseudo(Cls::G);
                        iv_pseudo_c2_[id] = c2;
                        pseudos.push_back(c2);
                        for (size_t j = 0; j < s.iters.size(); ++j) {
                            if (!splittable(s, j)) continue;
                            for (uint32_t u = 1; u < s.unroll; ++u) {
                                const int a = new_pseudo(cls_of(P.values[size_t(s.iters[j])].ty));
                                acc_pseudo_[{id, int(j) * 16 + int(u)}] = a;
                                pseudos.push_back(a);
                            }
                        }
                    }
                } else if (!divisible(s) && s.ub.k != Operand::K::Imm) {
                    const int lim = new_pseudo(Cls::G);
                    lim_pseudo_[id] = lim;
                    pseudos.push_back(lim);
                }
                for (int q : pseudos) def(q, ls);
                const int li = int(loops_.size());
                loops_.push_back(LoopRec{ls, 0});
                loop_stack_.push_back(li);
                number_block(s.body);
                const int latch = ++pos_;
                use(s.iv, latch);
                if (!leaf && divisible(s)) use_op(s.ub, latch);
                loop_stack_.pop_back();
                const int le = ++pos_;
                loops_[size_t(li)].end = le;
                def(s.iv, le);
                for (int it : s.iters) def(it, le);
                for (int q : pseudos) def(q, le);
                for (size_t j = 0; j < s.results.size(); ++j) {
                    def(s.results[j], le);
                    unite(s.iters[j], s.results[j]);
                }
                return;
            }
            case Op::While: {
                const int ws = ++pos_;
                for (const Operand& o : s.inits) use_op(o, ws);
                if (s.steps_kind != 0) use(nv_ + s.steps_param, ws);
                for (int it : s.iters) def(it, ws);
                const int rem = new_pseudo(Cls::G);
                rem_pseudo_[id] = rem;
                def(rem, ws);
                const int li = int(loops_.size());
                loops_.push_back(LoopRec{ws, 0});
                loop_stack_.push_back(li);
                number_block(s.body);
                use_op(s.cond, ++pos_);
                number_block(s.body2);
                ++pos_;  // latch
                loop_stack_.pop_back();
                const int we = ++pos_;
                loops_[size_t(li)].end = we;
                for (int it : s.iters) def(it, we);
                def(rem, we);
                for (size_t j = 0; j < s.results.size(); ++j) {
                    def(s.results[j], we);
                    unite(s.iters[j], s.results[j]);
                }
                return;
            }
            case Op::If:
            case Op::Switch: {
                const int is = ++pos_;
                use_op(s.args[0], is);
                for (int r : s.results) def(r, is);
                if (s.op == Op::If) {
                    number_block(s.body);
                    ++pos_;
                    if (s.has_else) {
                        number_block(s.body2);
                        ++pos_;
                    }
                } else {
                    if (s.has_else) {
                        number_block(s.body2);
                        ++pos_;
                    }
                    for (const auto& cs : s.cases) {
                        number_block(cs.second);
                        ++pos_;
                    }
                }
                const int ie = ++pos_;
                for (int r : s.results) def(r, ie);
                return;
            }
            default: break;
        }
        const int p = ++pos_;
        for (const Operand& o : s.args) use_op(o, p);
        if (s.index.base.k != Operand::K::None) use_op(s.index.base, p);
        if (s.region >= 0) use(nv_ + s.region, p);
        if (s.index2.base.k != Operand::K::None) use_op(s.index2.base, p);
        if (s.region2 >= 0) use(nv_ + s.region2, p);
        if (s.op == Op::Call) {
            call_pos_.push_back(p);
            has_calls_ = true;
        }
        if (s.dst >= 0) def(s.dst, p);
    }

    void finish_intervals() {
        for (const UseRec& u : uses_) {
            VInfo& vi = vinfo_[size_t(u.v)];
            int e = u.pos;
            for (int li : u.loops) {
                if (vi.start < loops_[size_t(li)].start) e = std::max(e, loops_[size_t(li)].end);
            }
            vi.end = std::max(vi.end, e);
            vi.start = std::min(vi.start, u.pos);
        }
        // groups: the union of their members' intervals
        for (size_t v = 0; v < vinfo_.size(); ++v) {
            const int r = find(int(v));
            if (r == int(v)) continue;
            VInfo& root = vinfo_[size_t(r)];
            root.start = std::min(root.start, vinfo_[v].start);
            root.end = std::max(root.end, vinfo_[v].end);
        }
    }

    // ---- linear-scan allocation ------------------------------------------------------------------
    std::vector<std::array<Loc, 2>> home_;  // per value root
    uint32_t slot_bytes_ = 0;
    uint32_t used_cs_gprs_ = 0, used_cs_vecs_ = 0;
    uint32_t spills_ = 0;

    bool crosses_call(int s, int e) const {
        for (int c : call_pos_) {
            if (s < c && c < e) return true;
        }
        return false;
    }

    void allocate() {
        home_.assign(vinfo_.size(), {});
        struct Ent {
            int v, part, start, end;
            bool vec, q, xcall;
        };
        std::vector<Ent> ents;
        for (size_t v = 0; v < vinfo_.size(); ++v) {
            if (find(int(v)) != int(v)) continue;
            const VInfo& vi = vinfo_[v];
            if (vi.end < 0 || vi.start == INT_MAX) continue;
            const int nparts = vi.cls == Cls::Q ? 2 : 1;
            for (int p = 0; p < nparts; ++p) {
                ents.push_back(Ent{int(v), p, vi.start, vi.end, vi.cls != Cls::G, vi.cls == Cls::Q, crosses_call(vi.start, vi.end)});
            }
        }
        std::stable_sort(ents.begin(), ents.end(), [](const Ent& a, const Ent& b) { return a.start < b.start; });
        std::vector<int> owner_g(32, -1), owner_v(32, -1);  // reg -> entity index
        std::vector<char> spilled(ents.size(), 0);
        auto allowed = [&](const Ent& e, unsigned r) -> bool {
            if (!e.vec) {
                const bool vol = r <= 13;
                const bool cs = r >= 19 && r <= 28;
                return e.xcall ? cs : (vol || cs);
            }
            const bool vol = r <= 7 || (r >= 16 && r <= 27);
            const bool cs = r >= 8 && r <= 15;
            if (e.xcall) return !e.q && cs;
            return vol || cs;
        };
        auto order = [&](const Ent& e) {
            std::vector<unsigned> o;
            if (!e.vec) {
                if (!e.xcall) {
                    for (unsigned r = 0; r <= 13; ++r) o.push_back(r);
                }
                for (unsigned r = 19; r <= 28; ++r) o.push_back(r);
            } else {
                if (!e.xcall) {
                    for (unsigned r = 0; r <= 7; ++r) o.push_back(r);
                    for (unsigned r = 16; r <= 27; ++r) o.push_back(r);
                }
                if (!(e.xcall && e.q)) {
                    for (unsigned r = 8; r <= 15; ++r) o.push_back(r);
                }
            }
            return o;
        };
        auto take_slot = [&](const Ent& e) {
            Loc l;
            l.reg = false;
            l.vec = e.vec;
            const uint32_t sz = e.q ? 16u : 8u;
            slot_bytes_ = (slot_bytes_ + sz - 1) / sz * sz;
            l.slot = slot_bytes_;
            slot_bytes_ += sz;
            home_[size_t(e.v)][size_t(e.part)] = l;
            ++spills_;
        };
        for (size_t i = 0; i < ents.size(); ++i) {
            const Ent& e = ents[i];
            auto& owner = e.vec ? owner_v : owner_g;
            for (unsigned r = 0; r < 32; ++r) {  // strict expiry: end < start
                const int o = owner[r];
                if (o >= 0 && ents[size_t(o)].end < e.start) owner[r] = -1;
            }
            int pick = -1;
            const int pref = e.part == 0 ? vinfo_[size_t(e.v)].pref : -1;
            if (pref >= 0 && owner[size_t(pref)] < 0 && allowed(e, unsigned(pref))) pick = pref;
            if (pick < 0) {
                for (unsigned r : order(e)) {
                    if (owner[r] < 0) {
                        pick = int(r);
                        break;
                    }
                }
            }
            if (pick < 0) {
                // steal from the active interval with the furthest end (when it outlives this one)
                int victim_r = -1;
                for (unsigned r : order(e)) {
                    const int o = owner[r];
                    if (o < 0) continue;
                    if (victim_r < 0 || ents[size_t(o)].end > ents[size_t(owner[size_t(victim_r)])].end) victim_r = int(r);
                }
                if (victim_r >= 0 && ents[size_t(owner[size_t(victim_r)])].end > e.end) {
                    const int o = owner[size_t(victim_r)];
                    spilled[size_t(o)] = 1;
                    take_slot(ents[size_t(o)]);
                    pick = victim_r;
                }
            }
            if (pick < 0) {
                spilled[i] = 1;
                take_slot(e);
                continue;
            }
            owner[size_t(pick)] = int(i);
            Loc l;
            l.reg = true;
            l.vec = e.vec;
            l.r = unsigned(pick);
            home_[size_t(e.v)][size_t(e.part)] = l;
        }
        for (size_t i = 0; i < ents.size(); ++i) {
            if (spilled[i]) continue;
            const Loc& l = home_[size_t(ents[i].v)][size_t(ents[i].part)];
            if (!l.vec && l.r >= 19 && l.r <= 28) used_cs_gprs_ |= 1u << l.r;
            if (l.vec && l.r >= 8 && l.r <= 15) used_cs_vecs_ |= 1u << l.r;
        }
    }

    // ---- frame ------------------------------------------------------------------------------------
    struct Save {
        bool vec;
        unsigned r1, r2;
        bool pair;
        uint32_t off;
    };
    std::vector<Save> saves_;
    uint32_t frame_ = 0, saved_end_ = 0;

    void plan_frame() {
        std::vector<unsigned> g, v;
        for (unsigned r = 19; r <= 28; ++r) {
            if (used_cs_gprs_ & (1u << r)) g.push_back(r);
        }
        if (has_calls_) g.push_back(30);
        for (unsigned r = 8; r <= 15; ++r) {
            if (used_cs_vecs_ & (1u << r)) v.push_back(r);
        }
        uint32_t off = 0;
        for (int pass = 0; pass < 2; ++pass) {
            const std::vector<unsigned>& rs = pass == 0 ? g : v;
            for (size_t i = 0; i < rs.size(); i += 2) {
                const bool pair = i + 1 < rs.size();
                saves_.push_back(Save{pass == 1, rs[i], pair ? rs[i + 1] : 0u, pair, off});
                off += pair ? 16 : 8;
            }
        }
        saved_end_ = (off + 15u) & ~15u;
        const uint32_t total = saved_end_ + slot_bytes_;
        frame_ = (saves_.empty() && slot_bytes_ == 0) ? 0u : ((total + 15u) & ~15u);
        if (frame_ > kArm64MaxFrameBytes) fail(std::format("arm64: '{}' needs a {}-byte spill frame (> {} B)", P.unit, frame_, kArm64MaxFrameBytes));
        res_.has_frame = frame_ != 0;
        res_.frame_bytes = frame_;
        res_.saved_end = saved_end_;
        for (unsigned r : g) res_.saved_gprs |= 1u << r;
        for (unsigned r : v) res_.saved_vecs |= 1u << r;
        res_.spills = spills_;
    }

    void prologue() {
        if (!frame_) return;
        A.buf().context(std::format("@{} {} [prologue]", P.is_fn ? "fn" : "unit", P.unit), "AAPCS64 verified structured spill frame");
        A.sub_sp(frame_);
        for (const Save& s : saves_) {
            if (s.pair) A.stp_sp(s.vec, s.r1, s.r2, s.off);
            else A.str(s.vec ? M::D : M::X, s.r1, 31, s.off);
        }
    }
    void epilogue_ret() {
        A.buf().context(std::format("@{} {} [epilogue]", P.is_fn ? "fn" : "unit", P.unit), "AAPCS64 callee-saved restore (exact reverse)");
        if (frame_) {
            for (size_t i = saves_.size(); i-- > 0;) {
                const Save& s = saves_[i];
                if (s.pair) A.ldp_sp(s.vec, s.r1, s.r2, s.off);
                else A.ldr(s.vec ? M::D : M::X, s.r1, 31, s.off);
            }
            A.add_sp(frame_);
        }
        A.ret();
    }

    // ---- value access -------------------------------------------------------------------------------
    std::map<int, int> bind_;  // value -> overriding value (split partial accumulators)
    unsigned gnext_ = 0, vnext_ = 0;

    void reset_scratch() { gnext_ = vnext_ = 0; }
    unsigned tg() {
        if (gnext_ >= kScrGN) fail("internal: arm64 GPR scratch exhausted");
        return kScrG0 + gnext_++;
    }
    unsigned tv() {
        if (vnext_ >= kScrVN) fail("internal: arm64 vector scratch exhausted");
        return kScrV0 + vnext_++;
    }
    static bool scr_g(unsigned r) { return r >= kScrG0 && r < kScrG0 + kScrGN; }

    int resolve(int v) const {
        auto it = bind_.find(v);
        return it == bind_.end() ? v : it->second;
    }
    const Loc& loc(int v, int part = 0) {
        const int r = find(resolve(v));
        return home_[size_t(r)][size_t(part)];
    }
    uint32_t soff(const Loc& l) const { return saved_end_ + l.slot; }

    // GPR source register (immediates are materialized into a scratch register)
    unsigned gs(const Operand& o) {
        if (o.k == Operand::K::Imm) {
            const unsigned t = tg();
            A.mov_imm(t, uint64_t(o.imm));
            return t;
        }
        return gsv(vid(o));
    }
    unsigned gsv(int v) {
        const Loc& l = loc(v);
        if (l.reg) return l.r;
        const unsigned t = tg();
        A.ldr(M::X, t, 31, soff(l));
        return t;
    }
    unsigned gd(int v) {
        const Loc& l = loc(v);
        return l.reg ? l.r : tg();
    }
    void gput(int v, unsigned r) {
        const Loc& l = loc(v);
        if (l.reg) {
            if (l.r != r) A.mov(l.r, r);
        } else {
            A.str(M::X, r, 31, soff(l));
        }
    }
    unsigned fs(const Operand& o) { return fsv(vid(o)); }
    unsigned fsv(int v) {
        const Loc& l = loc(v);
        if (l.reg) return l.r;
        const unsigned t = tv();
        A.ldr(M::D, t, 31, soff(l));
        return t;
    }
    unsigned fd(int v) {
        const Loc& l = loc(v);
        return l.reg ? l.r : tv();
    }
    void fput(int v, unsigned r) {
        const Loc& l = loc(v);
        if (l.reg) {
            if (l.r != r) A.mov_16b(l.r, r);
        } else {
            A.str(M::D, r, 31, soff(l));
        }
    }
    unsigned qs(const Operand& o, int part) { return qsv(vid(o), part); }
    unsigned qsv(int v, int part) {
        const Loc& l = loc(v, part);
        if (l.reg) return l.r;
        const unsigned t = tv();
        A.ldr(M::Q, t, 31, soff(l));
        return t;
    }
    unsigned qd(int v, int part) {
        const Loc& l = loc(v, part);
        return l.reg ? l.r : tv();
    }
    void qput(int v, int part, unsigned r) {
        const Loc& l = loc(v, part);
        if (l.reg) {
            if (l.r != r) A.mov_16b(l.r, r);
        } else {
            A.str(M::Q, r, 31, soff(l));
        }
    }

    Ty ty_of_op(const Operand& o) const {
        if (o.k == Operand::K::Val) return P.values[size_t(o.id)].ty;
        if (o.k == Operand::K::Param) return P.params[size_t(o.id)].ty;
        return Ty::U64;
    }

    // ---- moves ---------------------------------------------------------------------------------------
    struct Mv {
        Loc dst, src;
        bool q = false;  // 128-bit vector part (else 64-bit)
    };
    static bool same_loc(const Loc& a, const Loc& b) {
        if (a.reg != b.reg) return false;
        if (a.reg) return a.vec == b.vec && a.r == b.r;
        return a.slot == b.slot;
    }
    void copy_loc(const Loc& d, const Loc& s, bool q) {
        if (same_loc(d, s)) return;
        if (!d.vec) {
            if (d.reg && s.reg) A.mov(d.r, s.r);
            else if (d.reg) A.ldr(M::X, d.r, 31, soff(s));
            else if (s.reg) A.str(M::X, s.r, 31, soff(d));
            else {
                A.ldr(M::X, 17, 31, soff(s));
                A.str(M::X, 17, 31, soff(d));
            }
            return;
        }
        const M m = q ? M::Q : M::D;
        if (d.reg && s.reg) A.mov_16b(d.r, s.r);
        else if (d.reg) A.ldr(m, d.r, 31, soff(s));
        else if (s.reg) A.str(m, s.r, 31, soff(d));
        else {
            A.ldr(m, 30, 31, soff(s));
            A.str(m, 30, 31, soff(d));
        }
    }
    // simultaneous dst[i] := src[i]; cycles are broken through x16 / v31
    void par_move(std::vector<Mv> mv) {
        std::erase_if(mv, [](const Mv& m) { return same_loc(m.dst, m.src); });
        while (!mv.empty()) {
            bool progressed = false;
            for (size_t i = 0; i < mv.size(); ++i) {
                const Loc d = mv[i].dst;
                const bool read = std::any_of(mv.begin(), mv.end(), [&](const Mv& m) { return same_loc(m.src, d); });
                if (read) continue;
                copy_loc(d, mv[i].src, mv[i].q);
                mv.erase(mv.begin() + std::ptrdiff_t(i));
                progressed = true;
                break;
            }
            if (progressed) continue;
            const Loc d = mv.front().dst;
            Loc t;
            t.reg = true;
            t.vec = d.vec;
            t.r = d.vec ? 31u : 16u;
            copy_loc(t, d, mv.front().q);
            for (Mv& m : mv) {
                if (same_loc(m.src, d)) m.src = t;
            }
        }
    }
    // value-to-value copy (all parts)
    void copy_value(int dst, const Operand& src) {
        const Cls c = vinfo_[size_t(find(resolve(dst)))].cls;
        if (src.k == Operand::K::Imm) {
            const Loc& l = loc(dst);
            if (l.reg) {
                A.mov_imm(l.r, uint64_t(src.imm));
            } else {
                A.mov_imm(16, uint64_t(src.imm));
                A.str(M::X, 16, 31, soff(l));
            }
            return;
        }
        const int sv = vid(src);
        const int parts = c == Cls::Q ? 2 : 1;
        for (int p = 0; p < parts; ++p) copy_loc(loc(dst, p), loc(sv, p), c == Cls::Q);
    }

    // ---- integer helpers -------------------------------------------------------------------------------
    void norm(unsigned r, Ty t) {
        switch (t) {
            case Ty::U8: A.uxtb(r, r); break;
            case Ty::U16: A.uxth(r, r); break;
            case Ty::U32: A.mov_w(r, r); break;
            case Ty::I8: A.sxtb(r, r); break;
            case Ty::I16: A.sxth(r, r); break;
            case Ty::I32: A.sxtw(r, r); break;
            default: break;
        }
    }
    void zext_w(unsigned d, unsigned s, unsigned w) {
        if (w == 8) A.uxtb(d, s);
        else if (w == 16) A.uxth(d, s);
        else if (w == 32) A.mov_w(d, s);
        else if (d != s) A.mov(d, s);
    }
    void sext_w(unsigned d, unsigned s, unsigned w) {
        if (w == 8) A.sxtb(d, s);
        else if (w == 16) A.sxth(d, s);
        else if (w == 32) A.sxtw(d, s);
        else if (d != s) A.mov(d, s);
    }
    void add_k(unsigned d, unsigned s, int64_t k) {
        if (k >= 0 && k < 4096) A.add_imm(d, s, uint32_t(k));
        else if (k < 0 && k > -4096) A.sub_imm(d, s, uint32_t(-k));
        else {
            const unsigned t = tg();
            A.mov_imm(t, uint64_t(k));
            A.add(d, s, t);
        }
    }
    void cmp_k(unsigned r, int64_t k) {
        if (k >= 0 && k < 4096) A.cmp_imm(r, uint32_t(k));
        else if (k < 0 && k > -4096) A.cmn_imm(r, uint32_t(-k));
        else {
            const unsigned t = tg();
            A.mov_imm(t, uint64_t(k));
            A.cmp(r, t);
        }
    }
    void logic_imm(int kind, unsigned d, unsigned s, uint64_t k) {  // 0 and, 1 orr, 2 eor
        const bool ok = kind == 0 ? A.and_imm(d, s, k) : kind == 1 ? A.orr_imm(d, s, k) : A.eor_imm(d, s, k);
        if (ok) return;
        if (kind == 0 && k == 0) {
            A.movz(d, 0, 0);
            return;
        }
        if (kind != 0 && k == 0) {
            if (d != s) A.mov(d, s);
            return;
        }
        if (kind == 0 && k == ~uint64_t(0)) {
            if (d != s) A.mov(d, s);
            return;
        }
        const unsigned t = tg();
        A.mov_imm(t, k);
        if (kind == 0) A.and_(d, s, t);
        else if (kind == 1) A.orr(d, s, t);
        else A.eor(d, s, t);
    }

    // ---- addressing --------------------------------------------------------------------------------------
    struct Addr {
        unsigned base;
        uint32_t off;
    };
    // [region + (index + add) * es + field_off], encodable for type m over `span` extra bytes
    Addr addr(int region, const wave::Index& ix, int64_t field_off, M m, int64_t span = 0) {
        const unsigned rb = gsv(nv_ + region);
        const int64_t es = int64_t(P.params[size_t(region)].es);
        const int64_t disp = ix.add * es + field_off;
        unsigned base = rb;
        if (ix.base.k != Operand::K::None) {
            const unsigned idx = gs(ix.base);
            const unsigned t = scr_g(rb) ? rb : scr_g(idx) ? idx : tg();
            if (es == 1) {
                A.add(t, rb, idx);
            } else if (std::has_single_bit(uint64_t(es))) {
                A.add(t, rb, idx, 0, unsigned(std::countr_zero(uint64_t(es))));
            } else {
                const unsigned k = tg();
                A.mov_imm(k, uint64_t(es));
                A.madd(t, idx, k, rb);
            }
            base = t;
        }
        if (Arm64GenAsm::uimm_ok(m, disp) && Arm64GenAsm::uimm_ok(m, disp + span)) return Addr{base, uint32_t(disp)};
        const unsigned t = scr_g(base) ? base : tg();
        add_k(t, base, disp);
        return Addr{t, 0};
    }
    // the address of a scalar access, SSA element index included (Phase 4.7B): base + k * sizeof(Elem)
    Addr access(const wave::SStmt& s, M m) {
        const Addr ad = addr(s.region, s.index, s.field_off, m);
        if (s.elem_es == 0) return ad;
        gnext_ = scr_g(ad.base) ? ad.base - kScrG0 + 1 : 0;  // only the address is live
        const unsigned k = gs(s.args.back());
        const unsigned t = scr_g(ad.base) ? ad.base : scr_g(k) ? k : tg();
        A.add(t, ad.base, k, 0, unsigned(std::countr_zero(unsigned(s.elem_es))));
        return Addr{t, ad.off};
    }
    static M mem_of(Ty t) {
        switch (t) {
            case Ty::Bool: case Ty::I8: case Ty::U8: return M::B;
            case Ty::I16: case Ty::U16: return M::H;
            case Ty::I32: case Ty::U32: return M::W;
            case Ty::F32: return M::S;
            case Ty::F64: return M::D;
            default: return M::X;
        }
    }
    void store_scalar(Ty t, const Operand& v, const Addr& a) {
        if (wave::is_fscalar(t)) {
            A.str(t == Ty::F64 ? M::D : M::S, fs(v), a.base, a.off);
        } else {
            A.str(mem_of(t), gs(v), a.base, a.off);
        }
    }

    // ---- emission ----------------------------------------------------------------------------------------
    void ctx(const wave::SStmt& s, std::string_view suffix = {}) {
        A.buf().context(suffix.empty() ? s.text : std::format("{}   {}", s.text, suffix), s.obligation);
    }

    void emit_function() {
        plan_frame();
        res_.name = P.unit;
        prologue();
        // parameters: arrival registers -> homes (parallel move); narrow integers re-normalized
        A.buf().context(std::format("@{} {} [parameters: AAPCS64 x0..x7 / v0..v7 -> homes]", P.is_fn ? "fn" : "unit", P.unit), P.sig_text);
        std::vector<Mv> gm, vm;
        for (int i = 0; i < np_; ++i) {
            const VInfo& vi = vinfo_[size_t(nv_ + i)];
            if (find(nv_ + i) != nv_ + i || vi.end <= 0) continue;
            Loc s;
            s.reg = true;
            s.vec = vi.cls == Cls::F;
            s.r = param_reg_[size_t(i)];
            (s.vec ? vm : gm).push_back(Mv{loc(nv_ + i), s, false});
        }
        par_move(gm);
        par_move(vm);
        for (int i = 0; i < np_; ++i) {
            const wave::WParam& w = P.params[size_t(i)];
            const VInfo& vi = vinfo_[size_t(nv_ + i)];
            if (w.k != wave::WParam::K::Gpr || vi.end <= 0) continue;
            if (w.ty == Ty::U64 || w.ty == Ty::I64) continue;
            reset_scratch();
            const unsigned r = gsv(nv_ + i);
            const unsigned d = gd(nv_ + i);
            if (w.ty == Ty::Bool) {
                A.uxtb(d, r);
                A.cmp_imm(d, 0);
                A.cset(d, a64::NE);
            } else {
                if (d != r) A.mov(d, r);
                norm(d, w.ty);
            }
            gput(nv_ + i, d);
        }
        emit_block(P.top);
    }

    void emit_block(const std::vector<int>& body) {
        for (int id : body) emit_stmt(id);
    }

    void emit_stmt(int id) {
        const wave::SStmt& s = P.stmts[size_t(id)];
        reset_scratch();
        switch (s.op) {
            case Op::For: emit_for(id); return;
            case Op::While: emit_while(id); return;
            case Op::If:
            case Op::Switch: emit_branch(id); return;
            case Op::Yield: return;  // consumed by the enclosing construct
            default: break;
        }
        ctx(s);
        emit_simple(s);
    }

    std::vector<Operand> yields_of(const std::vector<int>& body) const {
        if (body.empty()) return {};
        const wave::SStmt& y = P.stmts[size_t(body.back())];
        return y.op == Op::Yield ? y.args : std::vector<Operand>{};
    }

    // dst[j] := yields[j] simultaneously (Imm yields last)
    void yield_copy(const std::vector<int>& dst, const std::vector<Operand>& ys) {
        if (dst.size() != ys.size()) fail("internal: arm64 yield arity");
        std::vector<Mv> gm, vm;
        for (size_t j = 0; j < dst.size(); ++j) {
            if (ys[j].k == Operand::K::Imm) continue;
            const Cls c = vinfo_[size_t(find(resolve(dst[j])))].cls;
            const int sv = vid(ys[j]);
            const int parts = c == Cls::Q ? 2 : 1;
            for (int p = 0; p < parts; ++p) (c == Cls::G ? gm : vm).push_back(Mv{loc(dst[j], p), loc(sv, p), c == Cls::Q});
        }
        par_move(gm);
        par_move(vm);
        for (size_t j = 0; j < dst.size(); ++j) {
            if (ys[j].k == Operand::K::Imm) copy_value(dst[j], ys[j]);
        }
    }

    void emit_branch(int id) {
        const wave::SStmt& s = P.stmts[size_t(id)];
        ctx(s);
        const Label join = A.buf().new_label();
        auto arm = [&](const std::vector<int>& body) {
            emit_block(body);
            reset_scratch();
            if (!s.results.empty()) yield_copy(s.results, yields_of(body));
        };
        if (s.op == Op::If) {
            const Label lelse = s.has_else ? A.buf().new_label() : join;
            A.cbz(gs(s.args[0]), lelse);
            arm(s.body);
            if (s.has_else) {
                ctx(s, "[wave.else]");
                A.b(join);
                A.buf().bind(lelse);
                arm(s.body2);
            }
        } else {
            const unsigned t = gs(s.args[0]);
            const unsigned scratch_mark = gnext_;  // the scrutinee stays live; each literal's scratch is dead after its b.eq
            std::vector<Label> lc;
            for (const auto& cs : s.cases) {
                lc.push_back(A.buf().new_label());
                gnext_ = scratch_mark;
                cmp_k(t, cs.first);
                A.b_cond(a64::EQ, lc.back());
            }
            if (s.has_else) {
                ctx(s, "[wave.default]");
                arm(s.body2);
            }
            for (size_t k = 0; k < s.cases.size(); ++k) {
                A.b(join);
                ctx(s, std::format("[wave.case {}]", s.cases[k].first));
                A.buf().bind(lc[k]);
                arm(s.cases[k].second);
            }
        }
        A.buf().bind(join);
    }

    //   rem = max_steps ; [cbz rem, exit] ; head: <header> ; cbz b, exit ; <body> ; iters := yields ;
    //   subs rem, rem, #1 ; b.ne head ; exit:
    void emit_while(int id) {
        const wave::SStmt& W = P.stmts[size_t(id)];
        ctx(W, "[preheader: iter values, step budget]");
        for (size_t j = 0; j < W.iters.size(); ++j) {
            reset_scratch();
            copy_value(W.iters[j], W.inits[j]);
        }
        reset_scratch();
        const int remv = rem_pseudo_.at(id);
        const unsigned rem = gd(remv);
        const Label lexit = A.buf().new_label(), lhead = A.buf().new_label();
        if (W.steps_kind == 0) {
            A.mov_imm(rem, W.steps_const);
        } else {
            const unsigned p = gsv(nv_ + W.steps_param);
            if (W.steps_kind == 1) {
                if (rem != p) A.mov(rem, p);
            } else {
                const unsigned sat = tg();
                A.movn(sat, 0, 0);  // 2^64 - 1
                const unsigned c = tg();
                A.mov_imm(c, W.steps_const);
                if (W.steps_kind == 2) {  // saturating add: carry -> 2^64 - 1
                    A.adds(rem, p, c);
                    A.csel(rem, sat, rem, a64::HS);
                } else {  // saturating multiply: signed overflow (x86 imul OF) -> 2^64 - 1
                    const unsigned hi = tg();
                    A.smulh(hi, p, c);
                    A.mul(rem, p, c);
                    A.cmp(hi, rem, 2, 63);
                    A.csel(rem, sat, rem, a64::NE);
                }
            }
        }
        gput(remv, rem);
        if (W.steps_kind != 0) {
            reset_scratch();
            A.cbz(gsv(remv), lexit);
        }
        A.buf().bind(lhead);
        emit_block(W.body);
        reset_scratch();
        ctx(W, "[wave.cond: exit when false]");
        A.cbz(gs(W.cond), lexit);
        emit_block(W.body2);
        reset_scratch();
        ctx(W, "[latch: parallel copy of wave.yield, subs budget; b.ne]");
        if (!W.iters.empty()) yield_copy(W.iters, yields_of(W.body2));
        reset_scratch();
        const unsigned r2 = gsv(remv);
        A.subs_imm(r2, r2, 1);
        gput(remv, r2);
        A.b_cond(a64::NE, lhead);
        A.buf().bind(lexit);
    }

    void emit_for(int id) {
        const wave::SStmt& L = P.stmts[size_t(id)];
        if (contains_loop(L.body)) emit_outer(id);
        else emit_leaf(id);
    }

    void emit_outer(int id) {
        const wave::SStmt& L = P.stmts[size_t(id)];
        const uint32_t S = L.step;
        ctx(L, "[preheader]");
        copy_value(L.iv, L.lb);
        for (size_t j = 0; j < L.iters.size(); ++j) {
            reset_scratch();
            copy_value(L.iters[j], L.inits[j]);
        }
        reset_scratch();
        const bool div = divisible(L);
        const Label lexit = A.buf().new_label(), lhead = A.buf().new_label();
        auto limit_cmp = [&]() {
            const unsigned iv = gsv(L.iv);
            if (L.ub.k == Operand::K::Imm) {
                cmp_k(iv, div ? L.ub.imm : L.ub.imm - int64_t(S - 1));
            } else if (div) {
                A.cmp(iv, gs(L.ub));
            } else {
                A.cmp(iv, gsv(lim_pseudo_.at(id)));
            }
        };
        if (!div && L.ub.k != Operand::K::Imm) {
            const int lv = lim_pseudo_.at(id);
            const unsigned l = gd(lv);
            add_k(l, gs(L.ub), -int64_t(S - 1));
            gput(lv, l);
            reset_scratch();
        }
        limit_cmp();
        A.b_cond(div ? a64::HS : a64::GE, lexit);
        A.buf().bind(lhead);
        emit_block(L.body);
        reset_scratch();
        ctx(L, "[wave.yield + latch: iv += step; cmp iv, lim; b.lo]");
        if (!L.iters.empty()) yield_copy(L.iters, yields_of(L.body));
        reset_scratch();
        {
            const unsigned iv = gsv(L.iv);
            A.add_imm(iv, iv, S);
            gput(L.iv, iv);
        }
        reset_scratch();
        limit_cmp();
        A.b_cond(div ? a64::LO : a64::LT, lhead);
        A.buf().bind(lexit);
    }

    void emit_leaf(int id) {
        const wave::SStmt& L = P.stmts[size_t(id)];
        const uint32_t S = L.step, U = L.unroll;
        const size_t nit = L.iters.size();
        ctx(L, "[preheader: iv, iter values, trip count]");
        copy_value(L.iv, L.lb);
        std::vector<char> split(nit, 0);
        for (size_t j = 0; j < nit; ++j) {
            reset_scratch();
            split[j] = splittable(L, j) ? 1 : 0;
            copy_value(L.iters[j], L.inits[j]);
            if (split[j]) {
                for (uint32_t u = 1; u < U; ++u) zero_value(acc_pseudo_.at({id, int(j) * 16 + int(u)}));
            }
        }
        reset_scratch();
        const Label lexit = A.buf().new_label(), lmain = A.buf().new_label(), lmid = A.buf().new_label(), lclean = A.buf().new_label();
        // d = ub - lb (unsigned; ub <= lb runs zero trips)
        const unsigned d = tg();  // x14 for the whole preheader
        if (L.ub.k == Operand::K::Imm) A.mov_imm(d, uint64_t(L.ub.imm));
        else A.mov(d, gs(L.ub));
        if (L.lb.k == Operand::K::Imm && L.lb.imm == 0) {
            A.cbz(d, lexit);
        } else {
            if (L.lb.k == Operand::K::Imm && L.lb.imm < 4096) {
                A.subs_imm(d, d, uint32_t(L.lb.imm));
            } else {
                A.subs(d, d, gs(L.lb));
            }
            A.b_cond(a64::LS, lexit);
        }
        gnext_ = 1;
        if (U > 1) {
            const int c2v = iv_pseudo_c2_.at(id);
            const unsigned c2 = gd(c2v);
            if (S > 1) A.lsr_imm(c2, d, unsigned(std::countr_zero(S)));
            else A.mov(c2, d);
            logic_imm(0, c2, c2, uint64_t(U - 1));
            gput(c2v, c2);
            gnext_ = 1;
        }
        const int cntv = iv_pseudo_cnt_.at(id);
        const unsigned cnt = gd(cntv);
        const unsigned sh = unsigned(std::countr_zero(S * U));
        if (sh > 0) A.lsr_imm(cnt, d, sh);
        else A.mov(cnt, d);
        gput(cntv, cnt);
        A.cbz(cnt, U > 1 ? lmid : lexit);
        // ---- main loop: U body copies ----
        A.buf().bind(lmain);
        for (uint32_t u = 0; u < U; ++u) {
            for (size_t j = 0; j < nit; ++j) {
                if (split[j] && u > 0) bind_[L.iters[j]] = acc_pseudo_.at({id, int(j) * 16 + int(u)});
            }
            emit_block(L.body);
            reset_scratch();
            ctx(L, std::format("[wave.yield copy {}; iv += {}]", u, S));
            if (nit) yield_copy(L.iters, yields_of(L.body));
            for (size_t j = 0; j < nit; ++j) bind_.erase(L.iters[j]);
            reset_scratch();
            const unsigned iv = gsv(L.iv);
            A.add_imm(iv, iv, S);
            gput(L.iv, iv);
        }
        reset_scratch();
        ctx(L, "[latch: subs cnt; b.ne]");
        {
            const unsigned c = gsv(cntv);
            A.subs_imm(c, c, 1);
            gput(cntv, c);
            A.b_cond(a64::NE, lmain);
        }
        if (U > 1) {
            A.buf().bind(lmid);
            for (size_t j = 0; j < nit; ++j) {
                if (!split[j]) continue;
                ctx(L, "[combine partial sums: pairwise fadd tree]");
                const Ty at = P.values[size_t(L.iters[j])].ty;
                auto accv = [&](uint32_t u) { return u == 0 ? L.iters[j] : acc_pseudo_.at({id, int(j) * 16 + int(u)}); };
                for (uint32_t w = 1; w < U; w *= 2) {
                    for (uint32_t u = 0; u + w < U; u += 2 * w) {
                        reset_scratch();
                        fadd_values(accv(u), accv(u), accv(u + w), at);
                    }
                }
            }
            reset_scratch();
            ctx(L, "[cleanup: (trips mod unroll) x 1]");
            A.cbz(gsv(iv_pseudo_c2_.at(id)), lexit);
            A.buf().bind(lclean);
            emit_block(L.body);
            reset_scratch();
            ctx(L, "[cleanup latch]");
            if (nit) yield_copy(L.iters, yields_of(L.body));
            reset_scratch();
            const unsigned iv = gsv(L.iv);
            A.add_imm(iv, iv, S);
            gput(L.iv, iv);
            reset_scratch();
            const unsigned c2 = gsv(iv_pseudo_c2_.at(id));
            A.subs_imm(c2, c2, 1);
            gput(iv_pseudo_c2_.at(id), c2);
            A.b_cond(a64::NE, lclean);
        }
        A.buf().bind(lexit);
    }

    void zero_value(int v) {
        const Cls c = vinfo_[size_t(find(v))].cls;
        if (c == Cls::G) {
            const unsigned d = gd(v);
            A.movz(d, 0, 0);
            gput(v, d);
        } else if (c == Cls::F) {
            const unsigned d = fd(v);
            A.fmov_d_x(d, a64::ZR);
            fput(v, d);
        } else {
            for (int p = 0; p < 2; ++p) {
                const unsigned d = qd(v, p);
                A.zero_q(d);
                qput(v, p, d);
            }
        }
    }
    // d := a + b (f32 / f64 scalar or packed), d may equal a
    void fadd_values(int d, int a, int b, Ty t) {
        const bool dbl = wave::is_dbl(t);
        if (wave::is_fscalar(t)) {
            const unsigned ra = fsv(a), rb = fsv(b);
            const unsigned rd = fd(d);
            A.fadd_s(rd, ra, rb, dbl);
            fput(d, rd);
            return;
        }
        for (int p = 0; p < 2; ++p) {
            reset_scratch();
            const unsigned ra = qsv(a, p), rb = qsv(b, p);
            const unsigned rd = qd(d, p);
            A.fadd_v(rd, ra, rb, dbl);
            qput(d, p, rd);
        }
    }

    // ---- simple statements ----------------------------------------------------------------------------
    void vconst(unsigned v, uint32_t bits) {  // v<v>.4s = bits
        gnext_ = 0;
        const unsigned t = tg();
        A.mov_imm(t, bits);
        A.dup_gen(v, t, false);
    }
    // fexp.fast of the four lanes of v<a>, in the scratch registers v28..v31 (a may be v28): the result is v31 * v29. The steps
    // are those of the x86-64 lowering, so the lanes agree bit for bit.
    void exp_lanes(unsigned a) {
        using E = wave::ExpFast;
        constexpr unsigned t0 = kScrV0, t1 = kScrV0 + 1, x = kScrV0 + 2, c = kScrV0 + 3;
        vconst(c, E::lo);
        A.fcmgt_v(t1, c, a, false);
        A.bsl_16b(t1, c, a);  // lo > a ? lo : a
        vconst(c, E::hi);
        A.fcmgt_v(x, t1, c, false);
        A.bsl_16b(x, c, t1);  // hi < t1 ? hi : t1
        vconst(t0, E::magic);
        vconst(c, E::log2e);
        A.fmla_v(t0, x, c, false);
        vconst(c, E::magic);
        A.fsub_v(t0, t0, c, false);
        vconst(c, E::k_max);
        A.fcmgt_v(t1, t0, c, false);
        A.bsl_16b(t1, c, t0);  // k = 127 < t0 ? 127 : t0
        vconst(c, E::neg_ln2_hi);
        A.fmla_v(x, t1, c, false);
        vconst(c, E::neg_ln2_lo);
        A.fmla_v(x, t1, c, false);  // r
        A.fcvtzs_4s(t1, t1);
        A.shl_4s(t1, t1, 23);
        vconst(c, E::one);
        A.add_v(t1, t1, c, false);  // the bits of 2^k
        unsigned p = t0, q = c;
        vconst(p, E::c5);
        for (const uint32_t k : {E::c4, E::c3, E::c2, E::one, E::one}) {
            vconst(q, k);
            A.fmla_v(q, p, x, false);
            std::swap(p, q);
        }
        if (p != c) fail("internal: fexp.fast leaves its polynomial in the wrong register");
    }

    void emit_simple(const wave::SStmt& s) {
        const Ty dty = s.dst >= 0 ? P.values[size_t(s.dst)].ty : Ty::U64;
        switch (s.op) {
            case Op::ConstF32: {
                const unsigned d = fd(s.dst);
                if (s.fbits == 0) {
                    A.fmov_s_w(d, a64::ZR);
                } else {
                    const unsigned t = tg();
                    A.mov_imm(t, s.fbits);
                    A.fmov_s_w(d, t);
                }
                fput(s.dst, d);
                return;
            }
            case Op::ConstF64: {
                const unsigned d = fd(s.dst);
                if (s.uimm == 0) {
                    A.fmov_d_x(d, a64::ZR);
                } else {
                    const unsigned t = tg();
                    A.mov_imm(t, s.uimm);
                    A.fmov_d_x(d, t);
                }
                fput(s.dst, d);
                return;
            }
            case Op::ConstU64:
            case Op::ConstInt: {
                const unsigned d = gd(s.dst);
                A.mov_imm(d, s.uimm);
                gput(s.dst, d);
                return;
            }
            case Op::Splat: {
                const bool dbl = dty == Ty::V4F64;
                for (int p = 0; p < 2; ++p) {
                    const unsigned d = qd(s.dst, p);
                    if (wave::is_fvec(dty)) {
                        A.dup_elem(d, fs(s.args[0]), 0, dbl);
                    } else {
                        A.dup_gen(d, gs(s.args[0]), false);
                    }
                    qput(s.dst, p, d);
                    reset_scratch();
                }
                return;
            }
            case Op::Iota:
            case Op::Iota4: {
                const bool q4 = s.op == Op::Iota4;
                for (int p = 0; p < 2; ++p) {
                    reset_scratch();
                    const unsigned d = qd(s.dst, p);
                    const unsigned t = tg();
                    const unsigned lanes = q4 ? 2u : 4u;
                    for (unsigned l = 0; l < lanes; ++l) {
                        A.movz(t, uint32_t(p) * lanes + l, 0);
                        A.ins_gen(d, l, t, q4);
                    }
                    qput(s.dst, p, d);
                }
                return;
            }
            case Op::AlignDown:
            case Op::Rem: {
                const unsigned d = gd(s.dst);
                const unsigned a = gs(s.args[0]);
                logic_imm(0, d, a, s.op == Op::AlignDown ? ~(s.uimm - 1) : (s.uimm - 1));
                gput(s.dst, d);
                return;
            }
            case Op::IAdd:
            case Op::ISub:
            case Op::IMul: {
                if (wave::vec_class(dty)) {
                    for (int p = 0; p < 2; ++p) {
                        reset_scratch();
                        const unsigned a = qs(s.args[0], p), b = qs(s.args[1], p);
                        const unsigned d = qd(s.dst, p);
                        if (s.op == Op::IAdd) A.add_v(d, a, b, false);
                        else if (s.op == Op::ISub) A.sub_v(d, a, b, false);
                        else A.mul_4s(d, a, b);
                        qput(s.dst, p, d);
                    }
                    return;
                }
                const unsigned a = gs(s.args[0]);
                const unsigned d = gd(s.dst);
                if (s.op != Op::IMul && s.args[1].k == Operand::K::Imm) {
                    add_k(d, a, s.op == Op::IAdd ? s.args[1].imm : -s.args[1].imm);
                } else {
                    const unsigned b = gs(s.args[1]);
                    if (s.op == Op::IAdd) A.add(d, a, b);
                    else if (s.op == Op::ISub) A.sub(d, a, b);
                    else A.mul(d, a, b);
                }
                norm(d, dty);
                gput(s.dst, d);
                return;
            }
            case Op::INeg: {
                const unsigned a = gs(s.args[0]);
                const unsigned d = gd(s.dst);
                A.neg(d, a);
                norm(d, dty);
                gput(s.dst, d);
                return;
            }
            case Op::BitAnd:
            case Op::BitOr:
            case Op::BitXor: {
                const int kind = s.op == Op::BitAnd ? 0 : s.op == Op::BitOr ? 1 : 2;
                if (wave::vec_class(dty)) {
                    for (int p = 0; p < 2; ++p) {
                        reset_scratch();
                        const unsigned a = qs(s.args[0], p), b = qs(s.args[1], p);
                        const unsigned d = qd(s.dst, p);
                        if (kind == 0) A.and_16b(d, a, b);
                        else if (kind == 1) A.orr_16b(d, a, b);
                        else A.eor_16b(d, a, b);
                        qput(s.dst, p, d);
                    }
                    return;
                }
                const unsigned a = gs(s.args[0]);
                const unsigned d = gd(s.dst);
                if (s.args[1].k == Operand::K::Imm) {
                    logic_imm(kind, d, a, uint64_t(s.args[1].imm));
                } else {
                    const unsigned b = gs(s.args[1]);
                    if (kind == 0) A.and_(d, a, b);
                    else if (kind == 1) A.orr(d, a, b);
                    else A.eor(d, a, b);
                }
                gput(s.dst, d);
                return;
            }
            case Op::BitNot: {
                const unsigned a = gs(s.args[0]);
                const unsigned d = gd(s.dst);
                if (dty == Ty::Bool) {
                    logic_imm(2, d, a, 1);
                } else {
                    A.mvn(d, a);
                    if (wave::is_unsigned(dty)) norm(d, dty);
                }
                gput(s.dst, d);
                return;
            }
            case Op::Shl:
            case Op::Shr:
            case Op::Sar: {
                const unsigned w = wave::int_bits(dty);
                const unsigned a = gs(s.args[0]);
                const unsigned d = gd(s.dst);
                const bool fix_shr = s.op == Op::Shr && wave::is_signed(dty) && w < 64;
                const bool fix_sar = s.op == Op::Sar && wave::is_unsigned(dty) && w < 64;
                unsigned src = a;
                if (fix_shr) {
                    zext_w(d, a, w);
                    src = d;
                } else if (fix_sar) {
                    sext_w(d, a, w);
                    src = d;
                }
                if (s.args[1].k == Operand::K::Imm) {
                    const unsigned k = unsigned(s.args[1].imm);
                    if (k == 0) {
                        if (d != src) A.mov(d, src);
                    } else if (s.op == Op::Shl) {
                        A.lsl_imm(d, src, k);
                    } else if (s.op == Op::Shr) {
                        A.lsr_imm(d, src, k);
                    } else {
                        A.asr_imm(d, src, k);
                    }
                } else {
                    unsigned c = gs(s.args[1]);
                    if (w < 64) {
                        const unsigned t = tg();
                        logic_imm(0, t, c, uint64_t(w - 1));
                        c = t;
                    }
                    if (s.op == Op::Shl) A.lslv(d, src, c);
                    else if (s.op == Op::Shr) A.lsrv(d, src, c);
                    else A.asrv(d, src, c);
                }
                if (s.op == Op::Shl || fix_shr || fix_sar) norm(d, dty);
                gput(s.dst, d);
                return;
            }
            case Op::Popcnt:
            case Op::Clz: {
                const unsigned w = wave::int_bits(dty);
                unsigned x = gs(s.args[0]);
                if (wave::is_signed(dty) && w < 64) {
                    const unsigned z = tg();
                    zext_w(z, x, w);
                    x = z;
                }
                const unsigned d = gd(s.dst);
                if (s.op == Op::Popcnt) {
                    const unsigned v = tv();
                    A.fmov_d_x(v, x);
                    A.cnt_8b(v, v);
                    A.addv_8b(v, v);
                    A.fmov_w_s(d, v);
                } else {
                    A.clz(d, x);
                    if (w < 64) A.sub_imm(d, d, 64 - w);
                }
                gput(s.dst, d);
                return;
            }
            case Op::Ctz: {
                const unsigned w = wave::int_bits(dty);
                unsigned x = gs(s.args[0]);
                if (w < 64) {  // ctz(x | 1 << w): a zero input counts exactly w
                    const unsigned t = tg();
                    logic_imm(1, t, x, uint64_t(1) << w);
                    x = t;
                }
                const unsigned d = gd(s.dst);
                const unsigned t2 = scr_g(x) ? x : tg();
                A.rbit(t2, x);
                A.clz(d, t2);
                gput(s.dst, d);
                return;
            }
            case Op::Bswap: {
                const unsigned w = wave::int_bits(dty);
                const unsigned a = gs(s.args[0]);
                const unsigned d = gd(s.dst);
                if (w == 8) {
                    if (d != a) A.mov(d, a);
                } else {
                    A.rev(d, a);
                    if (w < 64) A.lsr_imm(d, d, 64 - w);
                    if (wave::is_signed(dty)) norm(d, dty);
                }
                gput(s.dst, d);
                return;
            }
            case Op::Cmp: {
                const Ty t = s.from_ty;
                const wave::CmpK k = wave::CmpK(s.kind);
                const unsigned d = gd(s.dst);
                a64::Cond c = a64::EQ;
                if (wave::is_fscalar(t)) {
                    const unsigned a = fs(s.args[0]), b = fs(s.args[1]);
                    A.fcmp(a, b, t == Ty::F64);
                    static constexpr a64::Cond kF[] = {a64::EQ, a64::NE, a64::MI, a64::LS, a64::GT, a64::GE};
                    c = kF[s.kind];
                } else {
                    const unsigned a = gs(s.args[0]);
                    if (s.args[1].k == Operand::K::Imm) cmp_k(a, s.args[1].imm);
                    else A.cmp(a, gs(s.args[1]));
                    static constexpr a64::Cond kU[] = {a64::EQ, a64::NE, a64::LO, a64::LS, a64::HI, a64::HS};
                    static constexpr a64::Cond kS[] = {a64::EQ, a64::NE, a64::LT, a64::LE, a64::GT, a64::GE};
                    c = wave::is_signed(t) ? kS[s.kind] : kU[s.kind];
                }
                (void)k;
                A.cset(d, c);
                gput(s.dst, d);
                return;
            }
            case Op::SelectScalar: {
                const unsigned c = gs(s.args[0]);
                A.cmp_imm(c, 0);
                if (wave::is_gpr_ty(dty)) {
                    const unsigned a = gs(s.args[1]), b = gs(s.args[2]);
                    const unsigned d = gd(s.dst);
                    A.csel(d, a, b, a64::NE);
                    gput(s.dst, d);
                } else {
                    const unsigned a = fs(s.args[1]), b = fs(s.args[2]);
                    const unsigned d = fd(s.dst);
                    A.fcsel(d, a, b, a64::NE, true);
                    fput(s.dst, d);
                }
                return;
            }
            case Op::LoadScalar: {
                const Ty t = s.scalar_ty;
                const M m = mem_of(t);
                const Addr ad = access(s, m);
                if (wave::is_fscalar(t)) {
                    const unsigned d = fd(s.dst);
                    A.ldr(m, d, ad.base, ad.off);
                    fput(s.dst, d);
                    return;
                }
                const unsigned d = gd(s.dst);
                A.ldr(m, d, ad.base, ad.off);
                if (t == Ty::Bool) {  // canonicalize an untrusted bool byte to 0 / 1
                    A.cmp_imm(d, 0);
                    A.cset(d, a64::NE);
                } else if (wave::is_signed(t)) {
                    norm(d, t);
                }
                gput(s.dst, d);
                return;
            }
            case Op::ByteAsciiMask32:
            case Op::ByteEqMask32: {
                // 0xFF / 0x00 per byte lane (cmlt #0 | cmeq needle) & the lane weight 1 << (lane % 8), then three pairwise
                // byte additions fold the 32 lanes into 4 mask bytes: bit k of w <=> lane k.
                const Addr ad = addr(s.region, s.index, 0, M::Q, 16);
                const unsigned lo = tv(), hi = tv(), k = tv();
                A.ldr(M::Q, lo, ad.base, ad.off);
                A.ldr(M::Q, hi, ad.base, ad.off + 16u);
                if (s.op == Op::ByteAsciiMask32) {
                    A.cmlt0_16b(lo, lo);
                    A.cmlt0_16b(hi, hi);
                } else {
                    gnext_ = 0;  // the address is no longer needed
                    A.dup_gen_16b(k, gs(s.args[0]));
                    A.cmeq_16b(lo, lo, k);
                    A.cmeq_16b(hi, hi, k);
                }
                gnext_ = 0;
                const unsigned g = tg();
                A.mov_imm(g, 0x8040201008040201ull);
                A.dup_gen(k, g, true);
                A.and_16b(lo, lo, k);
                A.and_16b(hi, hi, k);
                A.addp_16b(lo, lo, hi);
                A.addp_16b(lo, lo, lo);
                A.addp_16b(lo, lo, lo);
                const unsigned d = gd(s.dst);
                A.fmov_w_s(d, lo);  // zero-extends: the u32 mask is normalized
                gput(s.dst, d);
                return;
            }
            case Op::StoreScalar: {
                const Addr ad = access(s, mem_of(s.scalar_ty));
                store_scalar(s.scalar_ty, s.args[0], ad);
                return;
            }
            case Op::EnumStore: {
                {
                    const Addr ad = addr(s.region, s.index, s.field_off, mem_of(s.scalar_ty));
                    const unsigned t = tg();
                    A.mov_imm(t, s.uimm);
                    A.str(mem_of(s.scalar_ty), t, ad.base, ad.off);
                }
                for (size_t i = 0; i < s.fields.size(); ++i) {
                    reset_scratch();
                    const Addr ad = addr(s.region, s.index, s.fields[i].first, mem_of(s.fields[i].second));
                    store_scalar(s.fields[i].second, s.args[i], ad);
                }
                return;
            }
            case Op::LoadVec:
            case Op::StoreVec: {
                const bool load = s.op == Op::LoadVec;
                const Addr ad = addr(s.region, s.index, 0, M::Q, 16);
                for (int p = 0; p < 2; ++p) {
                    if (load) {
                        const unsigned d = qd(s.dst, p);
                        A.ldr(M::Q, d, ad.base, ad.off + 16u * uint32_t(p));
                        qput(s.dst, p, d);
                    } else {
                        A.str(M::Q, qs(s.args[0], p), ad.base, ad.off + 16u * uint32_t(p));
                    }
                }
                return;
            }
            case Op::FenceStore:  // store.vec_nt<8> is the StoreVec above: two q-register stores
                A.dmb_ishst();
                return;
            case Op::Prefetch: {  // hint.prefetch_t0: prfm pldl1keep, whose offsets are multiples of 8 as those of an x register
                const Addr ad = addr(s.region, s.index, 0, M::X);
                A.prfm(ad.base, ad.off);
                return;
            }
            case Op::LoadMasked:
            case Op::StoreMasked: {
                const bool load = s.op == Op::LoadMasked;
                const bool dbl = s.scalar_ty == Ty::F64 || s.scalar_ty == Ty::U64 || s.scalar_ty == Ty::I64;
                const unsigned es = dbl ? 8u : 4u, lanes = dbl ? 2u : 4u;
                const M m = dbl ? M::D : M::S;
                const Addr ad = addr(s.region, s.index, 0, m, int64_t(es) * (2 * lanes - 1));
                const Operand& mk = s.args[0];
                for (int p = 0; p < 2; ++p) {
                    vnext_ = 0;
                    unsigned d = 0;
                    if (load) {
                        d = qd(s.dst, p);
                        A.zero_q(d);
                    }
                    const unsigned mr = qs(mk, p);
                    const unsigned vt = load ? tv() : 0u;
                    const unsigned val = load ? 0u : qs(s.args[1], p);
                    const unsigned g = tg();
                    for (unsigned l = 0; l < lanes; ++l) {
                        const Label skip = A.buf().new_label();
                        A.umov(g, mr, l, dbl);
                        A.cbz(g, skip);
                        const uint32_t off = ad.off + es * (uint32_t(p) * lanes + l);
                        if (load) {
                            A.ldr(m, vt, ad.base, off);
                            A.ins_elem(d, l, vt, 0, dbl);
                        } else {
                            A.umov(g, val, l, dbl);
                            A.str(dbl ? M::X : M::W, g, ad.base, off);
                        }
                        A.buf().bind(skip);
                    }
                    gnext_--;
                    if (load) qput(s.dst, p, d);
                }
                return;
            }
            case Op::Gather: {
                const unsigned rb = gsv(nv_ + s.region);
                for (int p = 0; p < 2; ++p) {
                    vnext_ = 0;
                    const unsigned d = qd(s.dst, p);
                    A.zero_q(d);
                    const unsigned ix = qs(s.args[0], p), mr = qs(s.args[1], p);
                    const unsigned vt = tv();
                    const unsigned g = tg();
                    for (unsigned l = 0; l < 4; ++l) {
                        const Label skip = A.buf().new_label();
                        A.umov(g, mr, l, false);
                        A.cbz(g, skip);
                        A.umov(g, ix, l, false);
                        A.ldr_s_uxtw2(vt, rb, g);
                        A.ins_elem(d, l, vt, 0, false);
                        A.buf().bind(skip);
                    }
                    gnext_--;
                    qput(s.dst, p, d);
                }
                return;
            }
            case Op::FAdd:
            case Op::FSub:
            case Op::FMul:
            case Op::FDiv:
            case Op::FMin:
            case Op::FMax: {
                const bool dbl = wave::is_dbl(dty);
                if (wave::is_fscalar(dty)) {
                    const unsigned a = fs(s.args[0]), b = fs(s.args[1]);
                    const unsigned d = fd(s.dst);
                    switch (s.op) {
                        case Op::FAdd: A.fadd_s(d, a, b, dbl); break;
                        case Op::FSub: A.fsub_s(d, a, b, dbl); break;
                        case Op::FMul: A.fmul_s(d, a, b, dbl); break;
                        case Op::FDiv: A.fdiv_s(d, a, b, dbl); break;
                        default:
                            A.fcmp(a, b, dbl);
                            A.fcsel(d, a, b, s.op == Op::FMin ? a64::MI : a64::GT, dbl);
                            break;
                    }
                    fput(s.dst, d);
                    return;
                }
                for (int p = 0; p < 2; ++p) {
                    reset_scratch();
                    const unsigned a = qs(s.args[0], p), b = qs(s.args[1], p);
                    const unsigned d = qd(s.dst, p);
                    switch (s.op) {
                        case Op::FAdd: A.fadd_v(d, a, b, dbl); break;
                        case Op::FSub: A.fsub_v(d, a, b, dbl); break;
                        case Op::FMul: A.fmul_v(d, a, b, dbl); break;
                        case Op::FDiv: A.fdiv_v(d, a, b, dbl); break;
                        default:  // (a < b) ? a : b  /  (a > b) ? a : b
                            if (s.op == Op::FMin) A.fcmgt_v(d, b, a, dbl);
                            else A.fcmgt_v(d, a, b, dbl);
                            A.bsl_16b(d, a, b);
                            break;
                    }
                    qput(s.dst, p, d);
                }
                return;
            }
            case Op::FFma: {
                const bool dbl = wave::is_dbl(dty);
                if (wave::is_fscalar(dty)) {
                    const unsigned a = fs(s.args[0]), b = fs(s.args[1]), c = fs(s.args[2]);
                    const unsigned d = fd(s.dst);
                    A.fmadd_s(d, a, b, c, dbl);
                    fput(s.dst, d);
                    return;
                }
                for (int p = 0; p < 2; ++p) {
                    reset_scratch();
                    const unsigned a = qs(s.args[0], p), b = qs(s.args[1], p), c = qs(s.args[2], p);
                    const unsigned d = qd(s.dst, p);
                    A.mov_16b(d, c);
                    A.fmla_v(d, a, b, dbl);
                    qput(s.dst, p, d);
                }
                return;
            }
            case Op::FSqrt:
            case Op::FAbs:
            case Op::FNeg: {
                const bool dbl = wave::is_dbl(dty);
                if (wave::is_fscalar(dty)) {
                    const unsigned a = fs(s.args[0]);
                    const unsigned d = fd(s.dst);
                    if (s.op == Op::FSqrt) A.fsqrt_s(d, a, dbl);
                    else if (s.op == Op::FAbs) A.fabs_s(d, a, dbl);
                    else A.fneg_s(d, a, dbl);
                    fput(s.dst, d);
                    return;
                }
                for (int p = 0; p < 2; ++p) {
                    reset_scratch();
                    const unsigned a = qs(s.args[0], p);
                    const unsigned d = qd(s.dst, p);
                    if (s.op == Op::FSqrt) A.fsqrt_v(d, a, dbl);
                    else if (s.op == Op::FAbs) A.fabs_v(d, a, dbl);
                    else A.fneg_v(d, a, dbl);
                    qput(s.dst, p, d);
                }
                return;
            }
            case Op::Select: {  // m ? x : y  (bitwise; masks are all-ones / zero lanes)
                for (int p = 0; p < 2; ++p) {
                    reset_scratch();
                    const unsigned mr = qs(s.args[0], p), x = qs(s.args[1], p), y = qs(s.args[2], p);
                    const unsigned d = qd(s.dst, p);
                    A.mov_16b(d, mr);
                    A.bsl_16b(d, x, y);
                    qput(s.dst, p, d);
                }
                return;
            }
            case Op::MaskLtF: {  // x < y  ==  fcmgt(y, x), lane-wise all ones / zero
                for (int p = 0; p < 2; ++p) {
                    reset_scratch();
                    const unsigned x = qs(s.args[0], p), y = qs(s.args[1], p);
                    const unsigned d = qd(s.dst, p);
                    A.fcmgt_v(d, y, x, false);
                    qput(s.dst, p, d);
                }
                return;
            }
            case Op::MaskLt:
            case Op::MaskLt64: {
                const bool q4 = s.op == Op::MaskLt64;
                const Operand& so = s.args[1];
                unsigned sr = gs(so);
                bool small = so.k == Operand::K::Imm && so.imm >= 0 && so.imm <= 0x7fffffff;
                if (so.k == Operand::K::Val) {
                    const wave::WValue& sv = P.values[size_t(so.id)];
                    const wave::SStmt* d = sv.def >= 0 ? &P.stmts[size_t(sv.def)] : nullptr;
                    small = d && ((d->op == Op::Rem && d->uimm <= 0x80000000ull) || (d->op == Op::ConstU64 && d->uimm <= 0x7fffffffull));
                }
                if (!small) {  // clamp to 0x7fffffff (same mask for lanes 0..7)
                    const unsigned k = tg();
                    A.mov_imm(k, 0x7fffffffull);
                    const unsigned t = scr_g(sr) ? sr : tg();
                    A.cmp(sr, k);
                    A.csel(t, sr, k, a64::LS);
                    sr = t;
                }
                for (int p = 0; p < 2; ++p) {
                    vnext_ = 0;
                    const unsigned b = tv();
                    A.dup_gen(b, sr, q4);
                    const unsigned io = qs(s.args[0], p);
                    const unsigned d = qd(s.dst, p);
                    A.cmgt_v(d, b, io, q4);
                    qput(s.dst, p, d);
                }
                return;
            }
            case Op::ConstLoad: {  // index < elements ? pool[table + index * width] : 0 (no read)
                const unsigned w = unsigned(wave::int_bits(s.scalar_ty)) / 8;
                const M m = w == 1 ? M::B : w == 2 ? M::H : w == 4 ? M::W : M::X;
                const uint64_t count = s.uimm;
                const bool fixed = s.args[0].k == Operand::K::Imm;
                const uint64_t at = fixed ? uint64_t(s.args[0].imm) : 0;
                const unsigned a = fixed ? 0 : gs(s.args[0]);
                const unsigned d = gd(s.dst);
                if (fixed && at >= count) {
                    A.mov_imm(d, 0);
                    gput(s.dst, d);
                    return;
                }
                const unsigned t = tg();
                uint64_t off = uint64_t(s.field_off) + at * w;
                A.adr(t, pool_);
                if (off / w >= 4096) {
                    const unsigned o = tg();
                    A.mov_imm(o, off);
                    A.add(t, t, o);
                    off = 0;
                    --gnext_;
                }
                if (fixed) {
                    A.ldr(m, d, t, uint32_t(off));
                } else {
                    const Label skip = A.buf().new_label();
                    A.add(t, t, a, 0, unsigned(std::countr_zero(w)));  // d may be the register of the index: address and flags first
                    if (count < 4096) {
                        A.cmp_imm(a, uint32_t(count));
                    } else {
                        const unsigned c = tg();
                        A.mov_imm(c, count);
                        A.cmp(a, c);
                        --gnext_;
                    }
                    A.mov_imm(d, 0);
                    A.b_cond(a64::HS, skip);
                    A.ldr(m, d, t, uint32_t(off));
                    A.buf().bind(skip);
                }
                gput(s.dst, d);
                return;
            }
            case Op::MaskAllTrue: {
                for (int p = 0; p < 2; ++p) {
                    const unsigned d = qd(s.dst, p);
                    A.movi_ones(d);
                    qput(s.dst, p, d);
                }
                return;
            }
            case Op::IDot: {  // lane l: A[2l] * B[2l] + A[2l + 1] * B[2l + 1] over sign-extended bytes, exact
                const unsigned a = kScrV0, b = kScrV0 + 1;
                const Addr pa = addr(s.region, s.index, 0, M::Q);
                A.ldr(M::Q, a, pa.base, pa.off);
                gnext_ = 0;
                const Addr pb = addr(s.region2, s.index2, 0, M::Q);
                A.ldr(M::Q, b, pb.base, pb.off);
                for (int p = 0; p < 2; ++p) {
                    vnext_ = 2;
                    const unsigned d = qd(s.dst, p);
                    A.smull_8h(d, a, b, p == 1);
                    A.saddlp_4s(d, d);
                    qput(s.dst, p, d);
                }
                return;
            }
            case Op::FExp: {
                if (wave::is_fscalar(dty)) {
                    exp_lanes(fs(s.args[0]));
                    vnext_ = 0;
                    const unsigned d = fd(s.dst);
                    A.fmul_s(d, kScrV0 + 3, kScrV0 + 1, false);
                    fput(s.dst, d);
                    return;
                }
                for (int p = 0; p < 2; ++p) {
                    reset_scratch();
                    exp_lanes(qs(s.args[0], p));
                    vnext_ = 0;
                    const unsigned d = qd(s.dst, p);
                    A.fmul_v(d, kScrV0 + 3, kScrV0 + 1, false);
                    qput(s.dst, p, d);
                }
                return;
            }
            case Op::ReduceMax: {  // the tree of reduce.add, with (a > b) ? a : b
                const unsigned lo = qs(s.args[0], 0), hi = qs(s.args[0], 1);
                const unsigned a = kScrV0 + 3, b = kScrV0 + 2, c = kScrV0 + 1;
                A.fcmgt_v(a, lo, hi, false);
                A.bsl_16b(a, lo, hi);
                A.dup_elem(b, a, 1, true);
                A.fcmgt_v(c, a, b, false);
                A.bsl_16b(c, a, b);
                A.dup_elem(b, c, 1, false);
                vnext_ = 0;
                const unsigned d = fd(s.dst);
                A.fcmp(c, b, false);
                A.fcsel(d, c, b, a64::GT, false);
                fput(s.dst, d);
                return;
            }
            case Op::ReduceAdd: {
                if (dty == Ty::I32) {  // v<8,i32>: exact modulo 2^32
                    const unsigned t = kScrV0 + 3;
                    A.add_v(t, qs(s.args[0], 0), qs(s.args[0], 1), false);
                    A.addv_4s(t, t);
                    const unsigned d = gd(s.dst);
                    A.fmov_w_s(d, t);
                    norm(d, dty);
                    gput(s.dst, d);
                    return;
                }
                const bool dbl = dty == Ty::F64;
                const unsigned lo = qs(s.args[0], 0), hi = qs(s.args[0], 1);
                const unsigned a = kScrV0 + 3;  // v31 (lo / hi use at most v28, v29)
                A.fadd_v(a, lo, hi, dbl);
                vnext_ = 0;
                const unsigned d = fd(s.dst);
                if (dbl) {
                    A.faddp_pair(d, a, true);  // (v0 + v2) + (v1 + v3)
                } else {
                    const unsigned b = kScrV0 + 2;  // v30
                    A.dup_elem(b, a, 1, true);
                    A.fadd_v(b, a, b, false);  // ((v0+v4)+(v2+v6)), ((v1+v5)+(v3+v7))
                    A.faddp_pair(d, b, false);
                }
                fput(s.dst, d);
                return;
            }
            case Op::Cast: emit_cast(s, dty); return;
            case Op::DivChk: emit_div(s, dty); return;
            case Op::Return: {
                const Ty t = P.ret_ty;
                if (wave::is_fscalar(t)) {
                    const unsigned r = fs(s.args[0]);
                    if (r != 0) A.mov_16b(0, r);
                } else {
                    const unsigned r = gs(s.args[0]);
                    if (r != 0) A.mov(0, r);
                }
                epilogue_ret();
                return;
            }
            case Op::ReturnVoid: epilogue_ret(); return;
            case Op::Call: emit_call(s); return;
            case Op::CapCall:
            case Op::WatchdogPoll: fail("arm64: capability-gated/watchdog units are x86-64 only");
            default: fail(std::format("arm64: unsupported @wave operation in '{}'", s.text));
        }
    }

    void emit_cast(const wave::SStmt& s, Ty dty) {
        using wave::CastK;
        const CastK k = CastK(s.kind);
        switch (k) {
            case CastK::Zext:
            case CastK::Sext:
            case CastK::Trunc: {
                const unsigned ws = wave::int_bits(s.from_ty), wt = wave::int_bits(dty);
                const unsigned a = gs(s.args[0]);
                const unsigned d = gd(s.dst);
                if (d != a) A.mov(d, a);
                if (k == CastK::Zext) {
                    if (wave::is_signed(s.from_ty) && ws < 64) zext_w(d, d, ws);
                    if (wt == ws && wave::is_signed(dty)) norm(d, dty);
                } else if (k == CastK::Sext) {
                    if (wave::is_unsigned(s.from_ty) && ws < 64) sext_w(d, d, ws);
                    if (wave::is_unsigned(dty)) norm(d, dty);
                } else if (dty != s.from_ty) {
                    norm(d, dty);
                }
                gput(s.dst, d);
                return;
            }
            case CastK::I32F32:
            case CastK::I64F64:
            case CastK::I64F32:
            case CastK::I32F64: {
                const unsigned a = gs(s.args[0]);
                const unsigned d = fd(s.dst);
                A.scvtf(d, a, k != CastK::I32F32 && k != CastK::I64F32);
                fput(s.dst, d);
                return;
            }
            case CastK::F32F64:
            case CastK::F64F32: {
                const unsigned a = fs(s.args[0]);
                const unsigned d = fd(s.dst);
                if (k == CastK::F32F64) A.fcvt_d_s(d, a);
                else A.fcvt_s_d(d, a);
                fput(s.dst, d);
                return;
            }
            case CastK::F32I32:
            case CastK::F64I64: {
                // truncation toward zero; NaN / out of range give the x86 integer indefinite value
                // (INT32_MIN / INT64_MIN): fcvtzs saturates, so both cases are re-mapped explicitly
                const bool dbl = k == CastK::F64I64;
                const unsigned a = fs(s.args[0]);
                const unsigned d = gd(s.dst);
                const unsigned t = tg(), mn = tg();
                A.fcvtzs(t, a, dbl);
                if (!dbl) {
                    A.mov_imm(mn, 0xFFFFFFFF80000000ull);  // INT32_MIN (sign-extended)
                    const unsigned x = tg();
                    A.sxtw(x, t);
                    A.cmp(t, x);
                    A.csel(d, t, mn, a64::EQ);
                } else {
                    A.mov_imm(mn, 0x8000000000000000ull);  // INT64_MIN
                    const unsigned x = tg();
                    A.sub_imm(x, mn, 1);  // INT64_MAX: fcvtzs saturation of +2^63 and above
                    A.cmp(t, x);
                    A.csel(d, mn, t, a64::EQ);
                }
                A.fcmp(a, a, dbl);
                A.csel(d, d, mn, a64::VC);  // unordered (NaN) -> INT_MIN
                gput(s.dst, d);
                return;
            }
            case CastK::BitF32U32:
            case CastK::BitF64U64: {
                const unsigned a = fs(s.args[0]);
                const unsigned d = gd(s.dst);
                if (k == CastK::BitF32U32) A.fmov_w_s(d, a);
                else A.fmov_x_d(d, a);
                gput(s.dst, d);
                return;
            }
            case CastK::BitU32F32:
            case CastK::BitU64F64: {
                const unsigned a = gs(s.args[0]);
                const unsigned d = fd(s.dst);
                if (k == CastK::BitU32F32) A.fmov_s_w(d, a);
                else A.fmov_d_x(d, a);
                fput(s.dst, d);
                return;
            }
            case CastK::U64F64:
            case CastK::U32F32:
            case CastK::U64F32:
            case CastK::U32F64:
            case CastK::F64U64:
            case CastK::F32U64:
            case CastK::F32U32:
            case CastK::V8I32F32:
            case CastK::V8F32I32:
            case CastK::F32BF16:
            case CastK::BF16F32:
            case CastK::F32F16:
            case CastK::F16F32:
            case CastK::V8F32LoV4F64:
            case CastK::V8F32HiV4F64:
            case CastK::V4F64V8F32:
                // Phase 4.3 / v0.1.1 / v0.5.0 unsigned / saturating, v<8> and f16/bf16/v8<->v4 conversions are x86-64 only for now
                fail(std::format("arm64: cast '{}' is x86-64 only", s.text));
                return;
        }
    }

    // r = fallback ; cbz b, skip ; [signed: b == -1 && a == INT_MIN -> skip] ; q = a / b ; [r = a - q*b] ; skip:
    void emit_div(const wave::SStmt& s, Ty dty) {
        const wave::DivK k = wave::DivK(s.kind);
        const bool sg = k == wave::DivK::SDiv || k == wave::DivK::SRem;
        const bool rem = k == wave::DivK::URem || k == wave::DivK::SRem;
        const unsigned a = gs(s.args[0]);
        const unsigned b = gs(s.args[1]);
        const unsigned d = gd(s.dst);
        {
            const unsigned f = gs(s.args[2]);
            if (d != f) A.mov(d, f);
            if (scr_g(f) && f != d) --gnext_;
        }
        const Label skip = A.buf().new_label();
        A.cbz(b, skip);
        if (sg) {
            const Label go = A.buf().new_label();
            A.cmn_imm(b, 1);
            A.b_cond(a64::NE, go);
            const unsigned t = tg();
            A.mov_imm(t, wave::int_bits(dty) == 64 ? 0x8000000000000000ull : 0xFFFFFFFF80000000ull);
            A.cmp(a, t);
            A.b_cond(a64::EQ, skip);
            A.buf().bind(go);
            --gnext_;
        }
        const unsigned q = tg();
        if (sg) A.sdiv(q, a, b);
        else A.udiv(q, a, b);
        if (rem) A.msub(d, q, b, a);
        else A.mov(d, q);
        A.buf().bind(skip);
        gput(s.dst, d);
    }

    void emit_call(const wave::SStmt& s) {
        const int callee = s.callee;
        const wave::FnSig& f = P.fns[size_t(callee - 1)];
        std::vector<Mv> gm, vm;
        std::vector<std::pair<unsigned, int64_t>> imms;
        unsigned ng = 0, nf = 0;
        for (size_t i = 0; i < s.args.size(); ++i) {
            const Operand& o = s.args[i];
            const bool fp = !s.arg_region[i] && wave::is_fscalar(f.params[i].ty);
            Loc dst;
            dst.reg = true;
            dst.vec = fp;
            dst.r = fp ? nf++ : ng++;
            if (dst.r >= 8) fail("arm64: call.direct with more than 8 integer / f32 / f64 arguments");
            if (o.k == Operand::K::Imm) {
                imms.emplace_back(dst.r, o.imm);
                continue;
            }
            (fp ? vm : gm).push_back(Mv{dst, loc(vid(o)), false});
        }
        par_move(gm);
        par_move(vm);
        for (const auto& [r, v] : imms) A.mov_imm(r, uint64_t(v));
        A.bl(fn_labels_[size_t(callee)]);
        if (std::find(res_.callees.begin(), res_.callees.end(), callee) == res_.callees.end()) res_.callees.push_back(callee);
        if (s.dst >= 0) {
            if (wave::is_fscalar(f.ret_ty)) fput(s.dst, 0);
            else gput(s.dst, 0);
        }
    }
};

inline std::vector<Arm64ParamAbi> params_of(const wave::Program& P) {
    std::vector<Arm64ParamAbi> out;
    unsigned ng = 0, nf = 0;
    for (const wave::WParam& w : P.params) {
        Arm64ParamAbi a;
        a.name = w.name;
        a.ty = w.ty;
        a.mut = w.mut;
        a.es = w.es;
        a.k = w.k == wave::WParam::K::Region ? Arm64ParamAbi::K::Region : w.k == wave::WParam::K::Fp ? Arm64ParamAbi::K::Fp : Arm64ParamAbi::K::Gpr;
        a.reg = a.k == Arm64ParamAbi::K::Fp ? nf++ : ng++;
        out.push_back(std::move(a));
    }
    return out;
}

}  // namespace arm64_wave

// Generic @wave SSA -> AArch64 NEON compilation of a pure (capability-free) @unit / @module.
inline std::expected<Arm64CompiledUnit, std::string> compile_arm64_wave(const UnitIR& ir) {
    try {
        // Phase 4.3: an SSA element index of struct.load_elem / store_elem needs its witness (check_elem_index)
        {
            const TypeCheckResult tc = parse_and_verify_types(ir);
            (void)check_elem_index(ir, tc.registry, [](const std::string& where, const std::string& m) { wave::fail(std::format("{}: {}", where, m)); });
        }
        std::vector<std::unique_ptr<wave::Program>> progs;
        progs.push_back(std::make_unique<wave::Program>());
        wave::Parser(*progs.front()).parse(ir);
        const wave::Program& E = *progs.front();
        for (size_t i = 1; i <= E.fns.size(); ++i) {
            progs.push_back(std::make_unique<wave::Program>());
            wave::Parser(*progs.back()).parse_fn(ir, E, int(i));
        }
        for (const auto& p : progs) {
            for (const wave::SStmt& s : p->stmts) {
                if (std::ranges::any_of(s.args, [](const wave::Operand& o) { return o.k == wave::Operand::K::Table; })) {
                    wave::fail(std::format("arm64: '{}': an @const table as a region argument is x86-64 only (use const.load)", s.text));
                }
            }
        }
        bool caps = E.granted_caps != 0;
        bool any_call = false;
        for (const auto& p : progs) {
            caps = caps || p->cap_io_ops > 0 || p->cap_polls > 0 || p->used_caps != 0;
            any_call = any_call || p->has_calls;
        }
        if (caps) return std::unexpected(std::string("arm64: capability-gated/watchdog units are x86-64 only"));
        if (any_call && !E.abi.call_graph) wave::fail("call.direct requires abi.call_graph(max_depth = D, max_stack_bytes = S, acyclic = true)");

        Arm64CodeBuffer B;
        Arm64GenAsm A(B);
        std::vector<Arm64CodeBuffer::Label> labels;
        for (size_t i = 0; i < progs.size(); ++i) labels.push_back(B.new_label());
        const Arm64CodeBuffer::Label pool_label = B.new_label();
        std::vector<arm64_wave::FnResult> fr;
        for (size_t i = 0; i < progs.size(); ++i) {
            if (i > 0) {
                B.context("@module [alignment padding]", "helper spans are 16-byte aligned; gap words are nop");
                while (B.pc() % 16 != 0) A.nop();
            }
            B.bind(labels[i]);
            const uint32_t start = uint32_t(B.pc());
            arm64_wave::FnCodegen cg(*progs[i], A, labels, pool_label);
            arm64_wave::FnResult r;
            try {
                r = cg.run();
            } catch (const wave::CompileError& e) {
                if (i == 0) throw;
                wave::fail(std::format("@fn {}: {}", progs[i]->unit, e.what()));
            }
            r.offset = start;
            r.size = uint32_t(B.pc()) - start;
            fr.push_back(std::move(r));
        }
        const size_t pool_at = B.pc();
        B.bind(pool_label);
        if (std::ranges::any_of(progs, [](const auto& p) { return p->const_loads > 0; })) {
            const auto pool = build_const_pool(ir);
            if (!pool || !*pool) wave::fail("const.load without a valid @const table");
            const auto& bytes = (*pool)->bytes;  // a multiple of 8 bytes
            for (size_t i = 0; i + 4 <= bytes.size(); i += 4) {
                const uint32_t w = uint32_t(bytes[i]) | uint32_t(bytes[i + 1]) << 8 | uint32_t(bytes[i + 2]) << 16 | uint32_t(bytes[i + 3]) << 24;
                B.emit(w, arm64_pool_word(w));
            }
        }
        B.finalize();

        Arm64CompiledUnit u;
        u.unit_name = E.unit;
        u.generic = true;
        u.lowering = "wave_ssa.generic";
        u.code = B.bytes;
        if (B.bytes.size() > pool_at) {
            u.policy.pool_offset = uint32_t(pool_at);
            u.policy.pool_size = uint32_t(B.bytes.size() - pool_at);
        }
        u.provenance = B.provenance;
        u.params = arm64_wave::params_of(E);
        u.ret_type = E.ret_type;
        u.ret_ty = E.ret_ty;
        u.void_ret = E.ret_type == "void";
        u.fn_count = uint32_t(progs.size());
        for (const auto& r : fr) {
            u.spans.push_back(Arm64FunctionSpan{r.name, r.offset, r.size, r.has_frame, r.has_frame ? r.frame_bytes - r.saved_end : 0u});
            u.spills += r.spills;
        }
        u.frame_bytes = fr.front().frame_bytes;
        u.saved_gprs = fr.front().saved_gprs;
        u.saved_vecs = fr.front().saved_vecs;
        // static call graph (the TCB re-derives it from the bytes): acyclic, depth, worst-case stack
        std::vector<uint8_t> color(fr.size(), 0);
        std::vector<uint32_t> depth(fr.size(), 0), stack(fr.size(), 0);
        auto dfs = [&](auto&& self, size_t i) -> void {
            color[i] = 1;
            uint32_t smax = 0, dmax = 0;
            for (int j : fr[i].callees) {
                if (color[size_t(j)] == 1) wave::fail(std::format("call graph cycle: '{}' -> '{}' (recursion is never verified)", fr[i].name, fr[size_t(j)].name));
                if (color[size_t(j)] == 0) self(self, size_t(j));
                smax = std::max(smax, stack[size_t(j)]);
                dmax = std::max(dmax, 1u + depth[size_t(j)]);
            }
            stack[i] = fr[i].frame_bytes + smax;
            depth[i] = dmax;
            color[i] = 2;
        };
        for (size_t i = 0; i < fr.size(); ++i) {
            if (color[i] == 0) dfs(dfs, i);
        }
        // Every @fn helper's proof.stack_bound(B) is binding on ARM64 too: its own frame (saved x29/x30 + callee-saved
        // registers + spill slots) plus its deepest callee chain must fit in B bytes.
        for (size_t i = 1; i < fr.size(); ++i) {
            if (stack[i] > progs[i]->stack_bound) {
                wave::fail(std::format("@fn {}: needs {} B of AArch64 stack (frame {} B + deepest callee chain), above its proof.stack_bound({})",
                                       fr[i].name, stack[i], fr[i].frame_bytes, progs[i]->stack_bound));
            }
        }
        u.call_depth = depth[0];
        u.call_stack_bytes = stack[0];
        if (u.call_stack_bytes > kArm64MaxStackBytes) {
            wave::fail(std::format("arm64: worst-case call-graph stack {} B exceeds {} B", u.call_stack_bytes, kArm64MaxStackBytes));
        }
        const bool leaf = fr.size() == 1 && !fr.front().has_frame;
        if (!leaf) {
            u.policy.allow_frame = true;
            u.policy.call_graph = fr.size() > 1;
            // The unit's declared abi.call_graph budgets are binding: never widened to fit the generated graph.
            if (E.abi.call_graph) {
                if (u.call_depth > E.abi.call_max_depth) {
                    wave::fail(std::format("arm64: call depth {} exceeds the declared abi.call_graph(max_depth = {})", u.call_depth,
                                           E.abi.call_max_depth));
                }
                if (u.call_stack_bytes > E.abi.call_max_stack) {
                    wave::fail(std::format("arm64: worst-case call-graph stack {} B exceeds the declared abi.call_graph(max_stack_bytes = {})",
                                           u.call_stack_bytes, E.abi.call_max_stack));
                }
                u.policy.max_depth = E.abi.call_max_depth;
                u.policy.max_stack_bytes = std::min(E.abi.call_max_stack, kArm64MaxStackBytes);  // the x86-64 cap (16384)
            } else {
                u.policy.max_depth = u.call_depth;
                u.policy.max_stack_bytes = fr.size() > 1 ? kArm64MaxStackBytes : kArm64MaxFrameBytes;
            }
            u.policy.spans = u.spans;
        }
        u.summary = std::format("{}: generic @wave SSA -> AArch64 NEON, {} function(s), {} B, entry frame {} B, spills {}, call depth {}, stack {} B",
                                u.unit_name, u.fn_count, u.code.size(), u.frame_bytes, u.spills, u.call_depth, u.call_stack_bytes);
        return u;
    } catch (const wave::CompileError& e) {
        const std::string m = e.what();
        return std::unexpected(m.starts_with("arm64: ") ? m : "arm64: " + m);
    } catch (const std::logic_error& e) {
        return std::unexpected(std::format("arm64: internal encoder error: {}", e.what()));
    }
}

// Unified ARM64 dispatcher: the six Phase 2.0 template kernels keep their hand-derived lowering (byte-identical);
// every other pure @wave unit / @module compiles through the generic SSA compiler.
// Real-time contract of an ARM64 unit (JOT-ARM64-CERT/2): @rt.zero_alloc / req proof.wcet_cycles(N) of the IR contract,
// and the entry facts of the WCET analysis: an integer AAPCS64 argument x<r> of @axiom type u64 is bounded by its
// req proof.size(<name> <= C); every other register is unknown. Nothing the generator computed is trusted.
inline Arm64RtPolicy arm64_rt_policy(const UnitIR& ir, const std::vector<Arm64ParamAbi>& params) {
    Arm64RtPolicy rt;
    const IrCheckResult r = verify_ir(ir);
    rt.zero_alloc = r.contract.zero_alloc;
    rt.wcet_budget = r.contract.wcet_budget;
    rt.granted_caps = r.contract.granted_caps;
    if (rt.wcet_budget != 0) {
        for (const Arm64ParamAbi& p : params) {
            if (p.k != Arm64ParamAbi::K::Gpr || p.reg >= 8) continue;
            const IrContract::IrParamSpec* q = nullptr;
            for (const auto& c : r.contract.params) {
                if (c.name == p.name) q = &c;
            }
            if (!q || q->is_region || q->scalar != ScalarTy::U64 || q->type_text != "u64") continue;
            rt.gpr_max[p.reg] = tcb_detail::axiom_size_bound(ir, p.name).value_or(UINT64_MAX);
        }
    }
    return rt;
}

inline std::expected<Arm64CompiledUnit, std::string> compile_arm64_unit(const UnitIR& ir) {
    // Capability grants are checked before ANY lowering is chosen: a template kernel whose IR matches but which carries
    // @cap.grant(...) (or a malformed grant) is refused exactly like a generic unit (ARM64 units are pure).
    if (const Directive* c = ir.find("cap.grant")) {
        const auto m = tcb_detail::parse_cap_grant(c->header, [](std::string, std::string) {});
        if (!m || c->has_block || !c->target.empty()) return std::unexpected(std::format("arm64: malformed @cap.grant{}", c->header));
        if (*m != 0) return std::unexpected(std::string("arm64: capability-gated/watchdog units are x86-64 only"));
    }
    if (auto k = compile_unit_arm64(ir)) {
        Arm64CompiledUnit u;
        u.unit_name = k->unit_name;
        u.lowering = "template:" + k->lowering;
        u.code = k->code;
        u.provenance = k->provenance;
        u.spans.push_back(Arm64FunctionSpan{k->unit_name, 0, uint32_t(k->code.size()), false, 0});
        if (const Directive* ax = ir.find("axiom")) {
            if (auto sig = arm64_compile::parse_signature(*ax)) {
                unsigned ng = 0, nf = 0;
                for (const auto& p : sig->params) {
                    Arm64ParamAbi a;
                    a.name = p.name;
                    if (p.type.starts_with("region")) {
                        a.k = Arm64ParamAbi::K::Region;
                        a.mut = p.type.starts_with("region_mut");
                        a.es = 4;
                    } else if (p.type == "f32" || p.type == "f64") {
                        a.k = Arm64ParamAbi::K::Fp;
                        a.ty = p.type == "f32" ? wave::Ty::F32 : wave::Ty::F64;
                    } else {
                        a.k = Arm64ParamAbi::K::Gpr;
                        a.ty = wave::parse_ty(p.type).value_or(wave::Ty::U64);
                    }
                    a.reg = a.k == Arm64ParamAbi::K::Fp ? nf++ : ng++;
                    u.params.push_back(std::move(a));
                }
                u.ret_type = sig->ret;
                u.void_ret = sig->ret == "void";
                if (!u.void_ret) u.ret_ty = wave::parse_ty(sig->ret).value_or(wave::Ty::F32);
            }
        }
        u.summary = k->summary;
        u.kernel = std::move(*k);
        u.policy.rt = arm64_rt_policy(ir, u.params);
        return u;
    }
    auto g = compile_arm64_wave(ir);
    if (g) g->policy.rt = arm64_rt_policy(ir, g->params);
    return g;
}

inline Arm64Certificate verify_arm64_unit(const Arm64CompiledUnit& u, const Digest& ir_hash) {
    return verify_arm64_machine_code(u.code, ir_hash, u.policy);
}

// ---- emulator harness: AAPCS64 argument marshalling for a compiled unit ---------------------------------------
struct Arm64Arg {
    enum class K : uint8_t { Bits, Region };
    K k = K::Bits;
    uint64_t bits = 0;              // integer (normalized) / f32 / f64 bit pattern
    std::vector<uint8_t> bytes;     // region contents
    bool writable = false;
    static Arm64Arg u64(uint64_t v) { return Arm64Arg{K::Bits, v, {}, false}; }
    static Arm64Arg i64(int64_t v) { return Arm64Arg{K::Bits, uint64_t(v), {}, false}; }
    static Arm64Arg f32(float v) { return Arm64Arg{K::Bits, std::bit_cast<uint32_t>(v), {}, false}; }
    static Arm64Arg f64(double v) { return Arm64Arg{K::Bits, std::bit_cast<uint64_t>(v), {}, false}; }
    static Arm64Arg region(std::vector<uint8_t> b, bool w = false) { return Arm64Arg{K::Region, 0, std::move(b), w}; }
};

struct Arm64RunResult {
    uint64_t x0 = 0;        // integer result (normalized)
    uint64_t v0_lo = 0;     // low 64 bits of v0 (f32 in the low 32 bits)
    uint64_t steps = 0;
    uint32_t max_call_depth = 0;
    uint64_t stack_high_water = 0;
    std::vector<std::vector<uint8_t>> regions;  // final contents, in parameter order (empty for scalars)
};

inline uint64_t arm64_region_base(size_t i) { return 0x100000000000ull + uint64_t(i) * 0x100000000ull; }

inline std::expected<Arm64RunResult, Diagnostic> run_arm64_unit(const Arm64CompiledUnit& u, const Arm64Certificate& cert,
                                                               const std::vector<Arm64Arg>& args, uint64_t max_steps = 50'000'000) {
    if (args.size() != u.params.size()) return std::unexpected(Diagnostic{"emu.args", "harness", "argument count does not match the unit"});
    Arm64EmuState st;
    std::vector<Arm64MemRegion> mem;
    std::vector<int> region_of(args.size(), -1);
    for (size_t i = 0; i < args.size(); ++i) {
        const Arm64ParamAbi& p = u.params[i];
        if (p.k == Arm64ParamAbi::K::Region) {
            if (args[i].k != Arm64Arg::K::Region) return std::unexpected(Diagnostic{"emu.args", p.name, "region parameter needs a region argument"});
            region_of[i] = int(mem.size());
            mem.push_back(Arm64MemRegion{p.name, arm64_region_base(i), args[i].bytes, args[i].writable || p.mut});
            st.x[p.reg] = arm64_region_base(i);
        } else if (args[i].k != Arm64Arg::K::Bits) {
            return std::unexpected(Diagnostic{"emu.args", p.name, "scalar parameter needs a scalar argument (a region was passed)"});
        } else if (p.k == Arm64ParamAbi::K::Gpr) {
            st.x[p.reg] = args[i].bits;
        } else {
            st.v[p.reg] = {uint32_t(args[i].bits), uint32_t(args[i].bits >> 32), 0u, 0u};
        }
    }
    auto r = emulate_arm64(u.code, cert, st, mem, max_steps);
    if (!r) return std::unexpected(r.error());
    Arm64RunResult out;
    out.x0 = st.x[0];
    out.v0_lo = uint64_t(st.v[0][0]) | (uint64_t(st.v[0][1]) << 32);
    out.steps = *r;
    out.max_call_depth = st.max_call_depth;
    out.stack_high_water = kArm64SpCanary - st.min_sp;
    out.regions.resize(args.size());
    for (size_t i = 0; i < args.size(); ++i) {
        if (region_of[i] >= 0) out.regions[i] = mem[size_t(region_of[i])].data;
    }
    return out;
}

}  // namespace jot
