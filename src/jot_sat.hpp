// jot_sat.hpp -- zero-dependency bit-precise decision procedure (namespace jot::sat, jot::bv)
//
//   jot::sat::Solver   1-UIP conflict-driven clause learning SAT solver: two-watched-literal
//                      unit propagation, first-UIP conflict analysis with learnt-clause
//                      self-subsumption minimization, VSIDS (binary-heap ordered activity with
//                      exponential decay), phase saving, Luby restarts and a conflict budget.
//   jot::bv::Aig       structurally hashed And-Inverter Graph with constant folding and the
//                      trivial AND rewrites (x&x, x&~x, x&0, x&1), so syntactically equal
//                      sub-circuits are shared and constant-only cones vanish before SAT.
//   jot::bv::BvSolver  bit-vector front end (QF_BV): add / sub / neg / and / or / xor / not /
//                      shifts by constants / multiply (shift-add) / popcount / zext / extract /
//                      ite / eq / ult / ule / slt / sle, plus assumptions. prove(p) Tseitin-
//                      encodes only the cone of influence of (assumptions AND NOT p) and asks
//                      the CDCL core: UNSAT = p holds for EVERY bit pattern of every variable;
//                      SAT = a concrete counterexample assignment is returned.
//
// Used by Tier 2 of the hybrid verifier (src/jot_hybrid_verify.hpp). Exposed on purpose so
// adversarial tests can feed intentionally FALSE identities and observe a counterexample.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace jot {
namespace sat {

// Literal encoding: 2*var + sign (sign 1 = negated). Variables are 0-based.
using Lit = int32_t;
inline constexpr Lit mk_lit(int32_t v, bool negated = false) { return 2 * v + (negated ? 1 : 0); }
inline constexpr Lit lit_neg(Lit l) { return l ^ 1; }
inline constexpr int32_t lit_var(Lit l) { return l >> 1; }
inline constexpr bool lit_sign(Lit l) { return (l & 1) != 0; }

enum class Result : uint8_t { Sat, Unsat, Unknown };

inline const char* result_name(Result r) {
    switch (r) {
        case Result::Sat: return "SAT";
        case Result::Unsat: return "UNSAT";
        case Result::Unknown: return "UNKNOWN";
    }
    return "?";
}

struct Stats {
    uint64_t conflicts = 0;
    uint64_t decisions = 0;
    uint64_t propagations = 0;
    uint64_t learnt_clauses = 0;
    uint64_t learnt_literals = 0;
    uint64_t restarts = 0;
};

class Solver {
public:
    int32_t new_var() {
        const int32_t v = static_cast<int32_t>(assign_.size());
        assign_.push_back(-1);
        level_.push_back(0);
        reason_.push_back(-1);
        activity_.push_back(0.0);
        polarity_.push_back(1);  // first decision: false
        seen_.push_back(0);
        heap_pos_.push_back(-1);
        watches_.emplace_back();
        watches_.emplace_back();
        heap_insert(v);
        return v;
    }
    int32_t num_vars() const { return static_cast<int32_t>(assign_.size()); }
    size_t num_clauses() const { return clauses_.size(); }

    // Adds a clause at decision level 0. Returns false once the formula is trivially UNSAT.
    bool add_clause(std::vector<Lit> c) {
        if (!ok_) return false;
        backtrack(0);
        std::sort(c.begin(), c.end());
        std::vector<Lit> out;
        out.reserve(c.size());
        for (size_t i = 0; i < c.size(); ++i) {
            const Lit l = c[i];
            if (lit_var(l) < 0 || lit_var(l) >= num_vars()) {
                ok_ = false;  // malformed input is treated as an unusable formula
                return false;
            }
            if (i + 1 < c.size() && c[i + 1] == lit_neg(l)) return true;  // tautology
            if (!out.empty() && out.back() == l) continue;                // duplicate
            const int8_t v = value(l);
            if (v == 1) return true;  // satisfied at level 0
            if (v == 0) continue;     // false at level 0
            out.push_back(l);
        }
        if (out.empty()) {
            ok_ = false;
            return false;
        }
        if (out.size() == 1) {
            enqueue(out[0], -1);
            if (propagate() >= 0) ok_ = false;
            return ok_;
        }
        attach(std::move(out));
        return true;
    }

    Result solve(uint64_t conflict_budget = 4'000'000) {
        if (!ok_) return Result::Unsat;
        backtrack(0);
        if (propagate() >= 0) {
            ok_ = false;
            return Result::Unsat;
        }
        uint64_t restart_idx = 0;
        uint64_t budget_left = conflict_budget;
        for (;;) {
            const uint64_t limit = 64 * luby(restart_idx++);
            const Result r = search(limit, budget_left);
            if (r != Result::Unknown) return r;
            if (budget_left == 0) return Result::Unknown;
            ++stats_.restarts;
            backtrack(0);
        }
    }

    // Model access after Result::Sat.
    bool model_value(int32_t v) const { return v >= 0 && v < num_vars() && assign_[size_t(v)] == 1; }
    const Stats& stats() const { return stats_; }

private:
    std::vector<int8_t> assign_;   // -1 unassigned, 0 false, 1 true
    std::vector<int32_t> level_;
    std::vector<int32_t> reason_;  // clause index or -1
    std::vector<double> activity_;
    std::vector<int8_t> polarity_;
    std::vector<int8_t> seen_;
    std::vector<int32_t> heap_;
    std::vector<int32_t> heap_pos_;
    std::vector<std::vector<Lit>> clauses_;
    std::vector<std::vector<int32_t>> watches_;  // per literal: clauses watching it
    std::vector<Lit> trail_;
    std::vector<size_t> trail_lim_;
    size_t qhead_ = 0;
    double var_inc_ = 1.0;
    bool ok_ = true;
    Stats stats_;

    int8_t value(Lit l) const {
        const int8_t a = assign_[size_t(lit_var(l))];
        return a < 0 ? int8_t(-1) : int8_t(a ^ int8_t(l & 1));
    }
    int32_t decision_level() const { return static_cast<int32_t>(trail_lim_.size()); }

    static uint64_t luby(uint64_t x) {
        // Luby sequence 1,1,2,1,1,2,4,1,1,2,... (MiniSat formulation, 0-based x)
        uint64_t size = 1, seq = 0;
        while (size < x + 1) {
            ++seq;
            size = 2 * size + 1;
        }
        while (size - 1 != x) {
            size = (size - 1) >> 1;
            --seq;
            x = x % size;
        }
        return uint64_t(1) << seq;
    }

    void attach(std::vector<Lit> c) {
        const int32_t ci = static_cast<int32_t>(clauses_.size());
        watches_[size_t(c[0])].push_back(ci);
        watches_[size_t(c[1])].push_back(ci);
        clauses_.push_back(std::move(c));
    }

    void enqueue(Lit l, int32_t reason) {
        const size_t v = size_t(lit_var(l));
        assign_[v] = lit_sign(l) ? 0 : 1;
        level_[v] = decision_level();
        reason_[v] = reason;
        trail_.push_back(l);
    }

    // Returns the index of a conflicting clause, or -1.
    int32_t propagate() {
        while (qhead_ < trail_.size()) {
            const Lit p = trail_[qhead_++];
            const Lit fl = lit_neg(p);
            std::vector<int32_t>& ws = watches_[size_t(fl)];
            size_t i = 0, j = 0;
            ++stats_.propagations;
            while (i < ws.size()) {
                const int32_t ci = ws[i++];
                std::vector<Lit>& c = clauses_[size_t(ci)];
                if (c[0] == fl) std::swap(c[0], c[1]);
                if (value(c[0]) == 1) {
                    ws[j++] = ci;
                    continue;
                }
                bool moved = false;
                for (size_t k = 2; k < c.size(); ++k) {
                    if (value(c[k]) != 0) {
                        std::swap(c[1], c[k]);
                        watches_[size_t(c[1])].push_back(ci);
                        moved = true;
                        break;
                    }
                }
                if (moved) continue;
                ws[j++] = ci;
                if (value(c[0]) == 0) {
                    while (i < ws.size()) ws[j++] = ws[i++];
                    ws.resize(j);
                    qhead_ = trail_.size();
                    return ci;
                }
                enqueue(c[0], ci);
            }
            ws.resize(j);
        }
        return -1;
    }

    void backtrack(int32_t lvl) {
        if (decision_level() <= lvl) return;
        const size_t stop = trail_lim_[size_t(lvl)];
        for (size_t i = trail_.size(); i > stop; --i) {
            const Lit l = trail_[i - 1];
            const int32_t v = lit_var(l);
            polarity_[size_t(v)] = lit_sign(l) ? 1 : 0;
            assign_[size_t(v)] = -1;
            reason_[size_t(v)] = -1;
            if (heap_pos_[size_t(v)] < 0) heap_insert(v);
        }
        trail_.resize(stop);
        trail_lim_.resize(size_t(lvl));
        qhead_ = trail_.size();
    }

    // ---- VSIDS heap (max-heap on activity) -------------------------------------------
    bool heap_less(int32_t a, int32_t b) const { return activity_[size_t(a)] > activity_[size_t(b)]; }
    void heap_up(size_t i) {
        const int32_t v = heap_[i];
        while (i > 0) {
            const size_t parent = (i - 1) / 2;
            if (!heap_less(v, heap_[parent])) break;
            heap_[i] = heap_[parent];
            heap_pos_[size_t(heap_[i])] = static_cast<int32_t>(i);
            i = parent;
        }
        heap_[i] = v;
        heap_pos_[size_t(v)] = static_cast<int32_t>(i);
    }
    void heap_down(size_t i) {
        const int32_t v = heap_[i];
        for (;;) {
            const size_t l = 2 * i + 1;
            if (l >= heap_.size()) break;
            const size_t r = l + 1;
            const size_t c = (r < heap_.size() && heap_less(heap_[r], heap_[l])) ? r : l;
            if (!heap_less(heap_[c], v)) break;
            heap_[i] = heap_[c];
            heap_pos_[size_t(heap_[i])] = static_cast<int32_t>(i);
            i = c;
        }
        heap_[i] = v;
        heap_pos_[size_t(v)] = static_cast<int32_t>(i);
    }
    void heap_insert(int32_t v) {
        heap_.push_back(v);
        heap_up(heap_.size() - 1);
    }
    int32_t heap_pop() {
        const int32_t top = heap_.front();
        heap_pos_[size_t(top)] = -1;
        const int32_t last = heap_.back();
        heap_.pop_back();
        if (!heap_.empty()) {
            heap_[0] = last;
            heap_pos_[size_t(last)] = 0;
            heap_down(0);
        }
        return top;
    }
    void bump(int32_t v) {
        double& a = activity_[size_t(v)];
        a += var_inc_;
        if (a > 1e100) {
            for (double& x : activity_) x *= 1e-100;
            var_inc_ *= 1e-100;
        }
        if (heap_pos_[size_t(v)] >= 0) heap_up(size_t(heap_pos_[size_t(v)]));
    }

    // Is literal `l` (in a learnt clause) implied by the other literals? (local minimization)
    bool redundant(Lit l) const {
        const int32_t r = reason_[size_t(lit_var(l))];
        if (r < 0) return false;
        const std::vector<Lit>& c = clauses_[size_t(r)];
        for (size_t k = 1; k < c.size(); ++k) {
            const int32_t v = lit_var(c[k]);
            if (!seen_[size_t(v)] && level_[size_t(v)] > 0) return false;
        }
        return true;
    }

    void analyze(int32_t confl, std::vector<Lit>& learnt, int32_t& bt_level) {
        learnt.assign(1, 0);
        int32_t path = 0;
        Lit p = -1;
        size_t idx = trail_.size();
        do {
            const std::vector<Lit>& c = clauses_[size_t(confl)];
            for (size_t k = (p == -1 ? 0 : 1); k < c.size(); ++k) {
                const Lit q = c[k];
                const int32_t v = lit_var(q);
                if (seen_[size_t(v)] || level_[size_t(v)] == 0) continue;
                bump(v);
                seen_[size_t(v)] = 1;
                if (level_[size_t(v)] >= decision_level()) ++path;
                else learnt.push_back(q);
            }
            do {
                --idx;
            } while (!seen_[size_t(lit_var(trail_[idx]))]);
            p = trail_[idx];
            confl = reason_[size_t(lit_var(p))];
            seen_[size_t(lit_var(p))] = 0;
            --path;
        } while (path > 0);
        learnt[0] = lit_neg(p);
        // minimization: drop literals whose reason is subsumed by the clause
        std::vector<Lit> keep{learnt[0]};
        for (size_t k = 1; k < learnt.size(); ++k) {
            if (!redundant(learnt[k])) keep.push_back(learnt[k]);
        }
        for (size_t k = 1; k < learnt.size(); ++k) seen_[size_t(lit_var(learnt[k]))] = 0;
        learnt = std::move(keep);
        bt_level = 0;
        if (learnt.size() > 1) {
            size_t max_i = 1;
            for (size_t k = 2; k < learnt.size(); ++k) {
                if (level_[size_t(lit_var(learnt[k]))] > level_[size_t(lit_var(learnt[max_i]))]) max_i = k;
            }
            std::swap(learnt[1], learnt[max_i]);
            bt_level = level_[size_t(lit_var(learnt[1]))];
        }
    }

    Result search(uint64_t restart_limit, uint64_t& budget_left) {
        uint64_t local_conflicts = 0;
        std::vector<Lit> learnt;
        for (;;) {
            const int32_t confl = propagate();
            if (confl >= 0) {
                ++stats_.conflicts;
                ++local_conflicts;
                if (budget_left > 0) --budget_left;
                if (decision_level() == 0) {
                    ok_ = false;
                    return Result::Unsat;
                }
                int32_t bt = 0;
                analyze(confl, learnt, bt);
                backtrack(bt);
                ++stats_.learnt_clauses;
                stats_.learnt_literals += learnt.size();
                if (learnt.size() == 1) {
                    enqueue(learnt[0], -1);
                } else {
                    const Lit first = learnt[0];
                    attach(learnt);
                    enqueue(first, static_cast<int32_t>(clauses_.size() - 1));
                }
                var_inc_ *= 1.0 / 0.95;
                if (budget_left == 0) return Result::Unknown;
                continue;
            }
            if (local_conflicts >= restart_limit) return Result::Unknown;
            // decide
            int32_t next = -1;
            while (!heap_.empty()) {
                const int32_t v = heap_pop();
                if (assign_[size_t(v)] < 0) {
                    next = v;
                    break;
                }
            }
            if (next < 0) return Result::Sat;  // every variable assigned, no conflict
            ++stats_.decisions;
            trail_lim_.push_back(trail_.size());
            enqueue(mk_lit(next, polarity_[size_t(next)] != 0), -1);
        }
    }
};

// Convenience entry point: DIMACS-style clauses (1-based signed integers, as in the CNF
// file format) over `nvars` variables. Returns the result and, when SAT, the model.
struct DimacsResult {
    Result result = Result::Unknown;
    std::vector<bool> model;  // model[v-1] for variable v
    Stats stats;
};

inline DimacsResult sat_solve(int32_t nvars, std::span<const std::vector<int32_t>> clauses, uint64_t budget = 4'000'000) {
    Solver s;
    for (int32_t i = 0; i < nvars; ++i) s.new_var();
    DimacsResult out;
    bool ok = true;
    for (const auto& c : clauses) {
        std::vector<Lit> lits;
        for (int32_t x : c) {
            if (x == 0 || x > nvars || x < -nvars) {
                out.result = Result::Unknown;
                return out;
            }
            lits.push_back(mk_lit((x > 0 ? x : -x) - 1, x < 0));
        }
        if (!s.add_clause(std::move(lits))) {
            ok = false;
            break;
        }
    }
    out.result = ok ? s.solve(budget) : Result::Unsat;
    out.stats = s.stats();
    if (out.result == Result::Sat) {
        out.model.resize(size_t(nvars));
        for (int32_t v = 0; v < nvars; ++v) out.model[size_t(v)] = s.model_value(v);
    }
    return out;
}

}  // namespace sat

namespace bv {

// =====================================================================================
// And-Inverter Graph with structural hashing
// =====================================================================================
using ALit = uint32_t;  // 2*node + complement; node 0 is constant FALSE
inline constexpr ALit kFalse = 0;
inline constexpr ALit kTrue = 1;
inline constexpr ALit a_not(ALit a) { return a ^ 1u; }
inline constexpr uint32_t a_node(ALit a) { return a >> 1; }
inline constexpr bool a_compl(ALit a) { return (a & 1u) != 0; }

class Aig {
public:
    Aig() { nodes_.push_back(Node{0, 0, false}); }

    ALit input() {
        nodes_.push_back(Node{0, 0, true});
        return ALit(nodes_.size() - 1) * 2u;
    }
    ALit and_(ALit a, ALit b) {
        if (a == kFalse || b == kFalse) return kFalse;
        if (a == kTrue) return b;
        if (b == kTrue) return a;
        if (a == b) return a;
        if (a == a_not(b)) return kFalse;
        if (a > b) std::swap(a, b);
        const uint64_t key = (uint64_t(a) << 32) | b;
        if (auto it = strash_.find(key); it != strash_.end()) {
            ++strash_hits_;
            return it->second;
        }
        nodes_.push_back(Node{a, b, false});
        const ALit out = ALit(nodes_.size() - 1) * 2u;
        strash_.emplace(key, out);
        return out;
    }
    ALit or_(ALit a, ALit b) { return a_not(and_(a_not(a), a_not(b))); }
    ALit xor_(ALit a, ALit b) {
        if (a == kFalse) return b;
        if (b == kFalse) return a;
        if (a == kTrue) return a_not(b);
        if (b == kTrue) return a_not(a);
        if (a == b) return kFalse;
        if (a == a_not(b)) return kTrue;
        return or_(and_(a, a_not(b)), and_(a_not(a), b));
    }
    ALit xnor_(ALit a, ALit b) { return a_not(xor_(a, b)); }
    ALit mux(ALit s, ALit t, ALit e) {
        if (s == kTrue) return t;
        if (s == kFalse) return e;
        if (t == e) return t;
        return or_(and_(s, t), and_(a_not(s), e));
    }
    ALit maj(ALit a, ALit b, ALit c) { return or_(and_(a, b), and_(c, or_(a, b))); }

    size_t size() const { return nodes_.size(); }
    uint64_t strash_hits() const { return strash_hits_; }
    bool is_input(uint32_t n) const { return nodes_[n].input; }
    ALit fanin0(uint32_t n) const { return nodes_[n].a; }
    ALit fanin1(uint32_t n) const { return nodes_[n].b; }

private:
    struct Node {
        ALit a, b;
        bool input;
    };
    std::vector<Node> nodes_;
    std::unordered_map<uint64_t, ALit> strash_;
    uint64_t strash_hits_ = 0;
};

using BV = std::vector<ALit>;  // LSB first

struct ProofResult {
    std::string name;
    bool proven = false;      // UNSAT of (assumptions AND NOT property)
    bool refuted = false;     // SAT: counterexample found
    bool structural = false;  // the property folded to TRUE inside the AIG (no search needed)
    std::vector<std::pair<std::string, uint64_t>> counterexample;
    std::vector<std::pair<std::string, uint64_t>> property_counterexample;  // variables in the failed property's COI
    size_t aig_nodes = 0;
    size_t cnf_vars = 0;
    size_t cnf_clauses = 0;
    sat::Stats sat;
    double elapsed_us = 0;
    const char* verdict() const { return proven ? "UNSAT (proven)" : refuted ? "SAT (counterexample)" : "UNKNOWN"; }
};

// Phase 4.7C: the one rendering of a counterexample (every assignment, never truncated): " name=value" per cone-of-influence
// variable, decimal below 2^16 and hexadecimal above.
inline std::string format_counterexample(const ProofResult& pr) {
    const auto& ce = pr.property_counterexample.empty() ? pr.counterexample : pr.property_counterexample;
    std::string out;
    for (const auto& [n, v] : ce) {
        out += ' ';
        out += n;
        out += '=';
        if (v < 65536) {
            out += std::to_string(v);
        } else {
            static constexpr char kHex[] = "0123456789abcdef";
            std::string h;
            for (uint64_t x = v; x != 0; x >>= 4) h.insert(h.begin(), kHex[x & 15]);
            out += "0x" + h;
        }
    }
    return out;
}

// QF_BV front end over the AIG. Widths are explicit; every op requires equal widths.
class BvSolver {
public:
    Aig g;

    BV var(std::string name, size_t width) {
        BV b(width);
        for (auto& x : b) x = g.input();
        vars_.push_back(Var{std::move(name), b});
        return b;
    }
    static BV constant(uint64_t v, size_t width) {
        BV b(width);
        for (size_t i = 0; i < width; ++i) b[i] = (i < 64 && ((v >> i) & 1u)) ? kTrue : kFalse;
        return b;
    }
    BV not_(const BV& a) {
        BV r(a.size());
        for (size_t i = 0; i < a.size(); ++i) r[i] = a_not(a[i]);
        return r;
    }
    BV and_(const BV& a, const BV& b) { return zip(a, b, [&](ALit x, ALit y) { return g.and_(x, y); }); }
    BV or_(const BV& a, const BV& b) { return zip(a, b, [&](ALit x, ALit y) { return g.or_(x, y); }); }
    BV xor_(const BV& a, const BV& b) { return zip(a, b, [&](ALit x, ALit y) { return g.xor_(x, y); }); }
    BV add(const BV& a, const BV& b, ALit carry_in = kFalse) {
        check_same(a, b);
        BV r(a.size());
        ALit c = carry_in;
        for (size_t i = 0; i < a.size(); ++i) {
            const ALit t = g.xor_(a[i], b[i]);
            r[i] = g.xor_(t, c);
            c = g.or_(g.and_(a[i], b[i]), g.and_(c, t));
        }
        return r;
    }
    BV sub(const BV& a, const BV& b) { return add(a, not_(b), kTrue); }
    BV neg(const BV& a) { return sub(constant(0, a.size()), a); }
    BV shl(const BV& a, size_t k) {
        BV r(a.size(), kFalse);
        for (size_t i = k; i < a.size(); ++i) r[i] = a[i - k];
        return r;
    }
    BV lshr(const BV& a, size_t k) {
        BV r(a.size(), kFalse);
        for (size_t i = 0; i + k < a.size(); ++i) r[i] = a[i + k];
        return r;
    }
    BV ashr(const BV& a, size_t k) {
        BV r(a.size(), a.empty() ? kFalse : a.back());
        for (size_t i = 0; i + k < a.size(); ++i) r[i] = a[i + k];
        return r;
    }
    BV mul(const BV& a, const BV& b) {  // shift-add multiplier, result truncated to width
        check_same(a, b);
        BV acc = constant(0, a.size());
        for (size_t i = 0; i < b.size(); ++i) {
            if (b[i] == kFalse) continue;
            BV part(a.size(), kFalse);
            for (size_t j = i; j < a.size(); ++j) part[j] = g.and_(a[j - i], b[i]);
            acc = add(acc, part);
        }
        return acc;
    }
    BV mul_const(const BV& a, uint64_t c) { return mul(a, constant(c, a.size())); }
    BV zext(const BV& a, size_t width) {
        BV r(width, kFalse);
        for (size_t i = 0; i < std::min(width, a.size()); ++i) r[i] = a[i];
        return r;
    }
    BV extract(const BV& a, size_t lo, size_t width) {
        BV r(width, kFalse);
        for (size_t i = 0; i < width && lo + i < a.size(); ++i) r[i] = a[lo + i];
        return r;
    }
    BV ite(ALit c, const BV& t, const BV& e) { return zip(t, e, [&](ALit x, ALit y) { return g.mux(c, x, y); }); }
    BV popcount(const BV& a, size_t out_width) {
        BV acc = constant(0, out_width);
        for (ALit bit : a) {
            BV one(out_width, kFalse);
            one[0] = bit;
            acc = add(acc, one);
        }
        return acc;
    }

    ALit eq(const BV& a, const BV& b) {
        check_same(a, b);
        ALit r = kTrue;
        for (size_t i = 0; i < a.size(); ++i) r = g.and_(r, g.xnor_(a[i], b[i]));
        return r;
    }
    ALit ne(const BV& a, const BV& b) { return a_not(eq(a, b)); }
    ALit ult(const BV& a, const BV& b) {  // borrow out of a - b
        check_same(a, b);
        ALit lt = kFalse;  // a[0..i) < b[0..i)
        for (size_t i = 0; i < a.size(); ++i) {
            // at bit i (more significant): a<b if (~a_i & b_i) or (a_i == b_i and lower lt)
            lt = g.or_(g.and_(a_not(a[i]), b[i]), g.and_(g.xnor_(a[i], b[i]), lt));
        }
        return lt;
    }
    ALit ule(const BV& a, const BV& b) { return a_not(ult(b, a)); }
    ALit ugt(const BV& a, const BV& b) { return ult(b, a); }
    ALit uge(const BV& a, const BV& b) { return a_not(ult(a, b)); }
    ALit slt(const BV& a, const BV& b) {
        check_same(a, b);
        if (a.empty()) return kFalse;
        BV fa = a, fb = b;  // flip sign bits: signed order == unsigned order of the flipped values
        fa.back() = a_not(fa.back());
        fb.back() = a_not(fb.back());
        return ult(fa, fb);
    }
    ALit sle(const BV& a, const BV& b) { return a_not(slt(b, a)); }
    ALit implies(ALit a, ALit b) { return g.or_(a_not(a), b); }
    ALit all(std::initializer_list<ALit> xs) {
        ALit r = kTrue;
        for (ALit x : xs) r = g.and_(r, x);
        return r;
    }

    void assume(ALit c) { assumptions_.push_back(c); }
    void clear_assumptions() { assumptions_.clear(); }

    // The input nodes `a` depends on; transitive: with those connected to them through the assumptions.
    std::unordered_set<uint32_t> cone(ALit a, bool transitive) {
        std::unordered_set<uint32_t> reach;
        if (transitive) {
            relevant(a, assumptions_, &reach);
        } else {
            for (const uint32_t n : inputs_of(a)) reach.insert(n);
        }
        return reach;
    }

    // Proves `property` under the current assumptions: UNSAT(assumptions AND NOT property).
    //
    // Cone-of-influence slicing (Phase 4.6): the assumptions split into those whose inputs lie in the connected component
    // of the property's inputs (two inputs are connected when one assumption reads both) and the rest. The first query uses
    // the component alone. UNSAT there is UNSAT under every superset of assumptions, so it is a proof. Any other answer
    // (SAT may only mean that the dropped assumptions contradict each other: a dead path) is discarded and the query is
    // repeated under the full assumption set, which alone may refute the property or give up on it. `quick` leaves out the
    // second query: for heuristic claims (invariant candidates), where "not proven" costs precision only.
    ProofResult prove(ALit property, std::string name = {}, uint64_t conflict_budget = 4'000'000, bool quick = false) {
        const auto t0 = std::chrono::steady_clock::now();
        ProofResult pr;
        pr.name = std::move(name);
        pr.aig_nodes = g.size();
        const auto finish = [&] {
            pr.elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            return std::move(pr);
        };
        // structural verdicts: nothing to encode, no solver and no node map is touched
        if (property == kTrue || entailed(property)) {
            pr.proven = pr.structural = true;
            return finish();
        }
        std::vector<ALit> all;
        all.reserve(assumptions_.size());
        for (const ALit a : assumptions_) {
            if (a == kTrue) continue;
            if (a == kFalse || a == a_not(property) || std::ranges::find(all, a_not(a)) != all.end()) {
                if (a == a_not(property)) continue;  // the negated goal itself
                pr.proven = pr.structural = true;    // contradictory assumptions
                return finish();
            }
            if (std::ranges::find(all, a) == all.end()) all.push_back(a);
        }
        std::unordered_set<uint32_t> cone;
        const std::vector<ALit> slice = relevant(property, all, &cone);
        if (slice.size() < all.size()) {
            query(slice, property, conflict_budget, pr);
            if (!pr.proven) {
                pr.refuted = false;
                pr.counterexample.clear();
                pr.property_counterexample.clear();
            }
            if (pr.proven || quick) return finish();
        }
        query(all, property, conflict_budget, pr, &cone);
        return finish();
    }

private:
    struct Var {
        std::string name;
        BV bits;
    };
    std::vector<Var> vars_;
    std::vector<ALit> assumptions_;
    // Per-query scratch state, kept between queries so that a query costs O(|cone of influence|) and not O(|AIG|).
    std::vector<int32_t> node_var_;   // AIG node -> SAT variable of the running query, -1 elsewhere
    std::vector<uint32_t> touched_;   // the nodes with node_var_ >= 0
    std::vector<uint32_t> mark_;      // support(): stamp of the last visit of a node
    uint32_t stamp_ = 0;
    std::unordered_map<uint32_t, std::vector<uint32_t>> support_;  // AIG node -> its input nodes, ascending (assumptions)

    // `property` is a conjunction whose every conjunct is one of the assumptions.
    bool entailed(ALit property) const {
        std::vector<ALit> todo{property};
        for (size_t n = 0; !todo.empty(); ++n) {
            const ALit p = todo.back();
            todo.pop_back();
            if (p == kTrue || std::ranges::find(assumptions_, p) != assumptions_.end()) continue;
            if (n >= 64 || a_node(p) == 0 || a_compl(p) || g.is_input(a_node(p))) return false;
            todo.push_back(g.fanin0(a_node(p)));
            todo.push_back(g.fanin1(a_node(p)));
        }
        return true;
    }
    // The input nodes `a` depends on, ascending.
    std::vector<uint32_t> inputs_of(ALit a) {
        std::vector<uint32_t> in;
        if (mark_.size() < g.size()) mark_.resize(g.size() + g.size() / 2, 0);
        if (++stamp_ == 0) {
            std::ranges::fill(mark_, 0u);
            stamp_ = 1;
        }
        std::vector<uint32_t> stack{a_node(a)};
        while (!stack.empty()) {
            const uint32_t n = stack.back();
            stack.pop_back();
            if (n == 0 || mark_[n] == stamp_) continue;
            mark_[n] = stamp_;
            if (g.is_input(n)) {
                in.push_back(n);
            } else {
                stack.push_back(a_node(g.fanin0(n)));
                stack.push_back(a_node(g.fanin1(n)));
            }
        }
        std::ranges::sort(in);
        return in;
    }
    const std::vector<uint32_t>& support(ALit a) {
        const uint32_t n = a_node(a);
        if (const auto it = support_.find(n); it != support_.end()) return it->second;
        return support_.emplace(n, inputs_of(a)).first->second;
    }
    // The assumptions connected to the property through shared inputs (transitively), in their original order.
    std::vector<ALit> relevant(ALit property, const std::vector<ALit>& all, std::unordered_set<uint32_t>* cone = nullptr) {
        std::unordered_set<uint32_t> reach;
        for (const uint32_t n : inputs_of(property)) reach.insert(n);
        std::vector<char> in(all.size(), 0);
        for (bool grown = true; grown;) {
            grown = false;
            for (size_t k = 0; k < all.size(); ++k) {
                if (in[k]) continue;
                const std::vector<uint32_t>& s = support(all[k]);
                if (std::ranges::none_of(s, [&](uint32_t n) { return reach.contains(n); })) continue;
                in[k] = 1;
                grown = true;
                reach.insert(s.begin(), s.end());
            }
        }
        std::vector<ALit> out;
        for (size_t k = 0; k < all.size(); ++k) {
            if (in[k]) out.push_back(all[k]);
        }
        if (cone) *cone = std::move(reach);
        return out;
    }
    // One SAT query: every assumption and the negated property as unit clauses over their joint cone of influence.
    void query(const std::vector<ALit>& assume, ALit property, uint64_t conflict_budget, ProofResult& pr,
               const std::unordered_set<uint32_t>* prop_cone = nullptr) {
        sat::Solver s;
        node_var_.resize(g.size(), -1);
        for (const uint32_t n : touched_) node_var_[n] = -1;  // the previous query's nodes
        touched_.clear();
        bool open = true;
        for (size_t k = 0; open && k <= assume.size(); ++k) {
            const sat::Lit l = encode(s, k < assume.size() ? assume[k] : a_not(property));
            open = s.add_clause({l});
        }
        const sat::Result r = open ? s.solve(conflict_budget) : sat::Result::Unsat;
        pr.cnf_vars = size_t(s.num_vars());
        pr.cnf_clauses = s.num_clauses();
        pr.sat = s.stats();
        pr.proven = r == sat::Result::Unsat;
        pr.refuted = r == sat::Result::Sat;
        if (!pr.refuted) return;
        // Phase 4.7C / 4.7.5: keep the full query-cone model in `counterexample`, and record the property-COI subset in
        // `property_counterexample` so fallback diagnostics omit assignments unrelated to the failed property.
        for (const Var& v : vars_) {
            uint64_t val = 0;
            bool in_cone = false, in_prop = false;
            for (size_t i = 0; i < v.bits.size() && i < 64; ++i) {
                const ALit b = v.bits[i];
                bool bit = false;
                const int32_t sv = a_node(b) < node_var_.size() ? node_var_[a_node(b)] : -1;
                if (a_node(b) == 0) bit = false;
                else if (sv >= 0) bit = s.model_value(sv), in_cone = true;
                if (prop_cone && prop_cone->contains(a_node(b))) in_prop = true;
                if (a_compl(b)) bit = !bit;
                if (bit) val |= uint64_t(1) << i;
            }
            if (in_cone) {
                pr.counterexample.emplace_back(v.name, val);
                if (in_prop) pr.property_counterexample.emplace_back(v.name, val);
            }
        }
    }

    static void check_same(const BV& a, const BV& b) {
        if (a.size() != b.size()) throw std::invalid_argument("bv: width mismatch");
    }
    template <class F>
    BV zip(const BV& a, const BV& b, F f) {
        check_same(a, b);
        BV r(a.size());
        for (size_t i = 0; i < a.size(); ++i) r[i] = f(a[i], b[i]);
        return r;
    }

    // Tseitin encoding of the cone of influence of `root` (iterative post-order DFS).
    // Nodes already encoded by the running query are shared.
    sat::Lit encode(sat::Solver& s, ALit root) {
        std::vector<int32_t>& node_var = node_var_;
        auto lit_of = [&](ALit a) {
            const int32_t v = node_var[a_node(a)];
            return sat::mk_lit(v, a_compl(a));
        };
        auto define = [&](uint32_t n) {
            touched_.push_back(n);
            return node_var[n] = s.new_var();
        };
        // constant node 0 -> a variable forced false
        if (node_var[0] < 0) s.add_clause({sat::mk_lit(define(0), true)});
        std::vector<std::pair<uint32_t, bool>> stack{{a_node(root), false}};
        while (!stack.empty()) {
            auto [n, expanded] = stack.back();
            stack.pop_back();
            if (node_var[n] >= 0) continue;
            if (g.is_input(n)) {
                define(n);
                continue;
            }
            const uint32_t n0 = a_node(g.fanin0(n)), n1 = a_node(g.fanin1(n));
            if (!expanded) {
                stack.push_back({n, true});
                if (node_var[n0] < 0) stack.push_back({n0, false});
                if (node_var[n1] < 0) stack.push_back({n1, false});
                continue;
            }
            const int32_t v = define(n);
            const sat::Lit o = sat::mk_lit(v), x = lit_of(g.fanin0(n)), y = lit_of(g.fanin1(n));
            s.add_clause({sat::lit_neg(o), x});
            s.add_clause({sat::lit_neg(o), y});
            s.add_clause({o, sat::lit_neg(x), sat::lit_neg(y)});
        }
        return lit_of(root);
    }
};

// Convenience: prove a == b for every assignment of the solver's variables.
inline ProofResult bv_prove_equal(BvSolver& s, const BV& a, const BV& b, std::string name = {}) {
    return s.prove(s.eq(a, b), std::move(name));
}

}  // namespace bv
}  // namespace jot
