// jot_cli.hpp -- what the two translation units of the Stage 0 CLI share (Phase 4.7.5B split of jot_main.cpp):
// the system / standard headers, jot_io printing, the verification pipeline (run_pipeline / finish_pipeline and its
// developer diagnostics), the JSON writers, the hybrid-verifier run with its proof cache, the AOT EmitInput builders,
// the all-or-nothing artifact writer and the silicon-probe / superoptimizer telemetry. Everything here is `inline` in
// namespace jot_cli, so each translation unit may use any subset of it without unused-function warnings.
//
//   src/jot_main.cpp    jot verify / fmt / view / build / run / probe / morph and main()
//   src/jot_bench.cpp   jot bench [--gpu] with its C++ baselines and reference models
#pragma once

#include "jot_aot_emit.hpp"
#include "jot_arm64_encoder.hpp"
#include "jot_arm64_wave_compiler.hpp"
#include "jot_cache.hpp"
#include "jot_compositional.hpp"
#include "jot_cuda_runtime.hpp"
#include "jot_hybrid_verify.hpp"
#include "jot_ir.hpp"
#include "jot_multicore.hpp"
#include "jot_projector.hpp"
#include "jot_runtime_win64.hpp"
#include "jot_silicon_probe.hpp"
#include "jot_stdlib.hpp"
#include "jot_superopt.hpp"
#include "jot_wave_superopt.hpp"
#include "jot_tcb.hpp"
#include "jot_x64_encoder.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <deque>
#include <filesystem>
#include <functional>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <cerrno>
#include <csignal>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>
#endif

// std::print / std::println where the standard library ships <print> (MSVC, libstdc++ >= 14); otherwise
// (libstdc++ 13, e.g. Ubuntu 24.04 g++ 13.3) the same compile-time-checked std::format_string calls
// written with one fwrite per call.
#if __has_include(<print>)
#include <print>
namespace jot_io {
using std::print;
using std::println;
}  // namespace jot_io
#else
namespace jot_io {
template <class... Args>
void print(std::FILE* f, std::format_string<Args...> fmt, Args&&... args) {
    const std::string s = std::format(fmt, std::forward<Args>(args)...);
    std::fwrite(s.data(), 1, s.size(), f);
}
template <class... Args>
void println(std::FILE* f, std::format_string<Args...> fmt, Args&&... args) {
    std::string s = std::format(fmt, std::forward<Args>(args)...);
    s += '\n';
    std::fwrite(s.data(), 1, s.size(), f);
}
template <class... Args>
void print(std::format_string<Args...> fmt, Args&&... args) {
    print(stdout, fmt, std::forward<Args>(args)...);
}
template <class... Args>
void println(std::format_string<Args...> fmt, Args&&... args) {
    println(stdout, fmt, std::forward<Args>(args)...);
}
}  // namespace jot_io
#endif


namespace jot_cli {

using namespace jot;

#ifdef _WIN32
inline constexpr const char* kMemLockName = "VirtualLock'ed";
#else
inline constexpr const char* kMemLockName = "mlock'ed";
#endif

inline std::expected<std::string, std::string> read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return std::unexpected(std::format("cannot open '{}'", p.string()));
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

inline std::string hex_bytes(std::span<const uint8_t> b, size_t max_bytes) {
    std::string s;
    for (size_t i = 0; i < b.size() && i < max_bytes; ++i) s += std::format("{:02x} ", b[i]);
    if (b.size() > max_bytes) s += "..";
    return s;
}

// =====================================================================================
// The full verification pipeline for one .jots unit
// =====================================================================================
struct Pipeline {
    std::string path;
    UnitIR ir;
    std::string canonical;
    bool source_canonical = false;
    std::vector<uint8_t> jotb;
    Digest merkle{};
    IrCheckResult irc;
    CompiledKernel kernel;
    // Phase 2.2: the verified function layout of an @module (entry + @fn spans) and per-function frame / stack
    // statistics, as emitted by the untrusted wave compiler. certify_unit re-verifies every span; an empty list
    // is a single-function unit.
    std::vector<FunctionSpan> fn_spans;
    std::vector<wave::FnStats> fns;
    uint32_t call_depth = 0, call_stack_bytes = 0;
    size_t skipped_fns = 0;  // --only: @fn bodies out of reach, checked by verify_ir alone
    bool focused = false;    // --only <@fn>: `ir` is the target and its callees behind a stub entry
    VerificationCertificate cert;
    size_t provenance_matched = 0;
    size_t mnemonic_agree = 0;
    bool provenance_ok = false;
    std::vector<std::string> steps;  // human-readable step log
    bool ok() const { return irc.ok && cert.verified && provenance_ok; }
};

// ---- Phase 4.3 §2.6: developer diagnostics ------------------------------------------------------------------------------
// "file:line:col: error: ..." + source excerpt + caret for parse / import errors, and the source line of each verify_ir
// finding. Printed to stderr after the command's own output and never with --json (whose fields are unchanged).
inline std::string g_source_diag;
inline void note_parse_error(const ParseError& e, const std::filesystem::path& entry) {
    if (g_source_diag.empty()) g_source_diag = render_parse_error(e, entry);
}
// Phase 4.6: the directive a finding names ("@fn <name>", "function / worker '<name>'", else a `where` of "@wave", "@axiom", ..), or nullptr.
inline const Directive* diagnostic_scope(const UnitIR& ir, const std::string& where, const std::string& message) {
    const std::string text = where + " " + message;
    const auto word = [&](size_t at) {
        size_t e = at;
        while (e < text.size() && (std::isalnum(static_cast<unsigned char>(text[e])) || text[e] == '_')) ++e;
        return text.substr(at, e - at);
    };
    const auto fn = [&](const std::string& name) -> const Directive* {
        if (name.empty()) return nullptr;
        for (const Directive& D : ir.directives) {
            if (D.name == "fn" && tcb_detail::fn_directive_name(D) == name) return &D;
        }
        return nullptr;
    };
    for (const std::string_view tag : {"@fn ", "function '", "worker '"}) {
        for (size_t at = text.find(tag); at != std::string::npos; at = text.find(tag, at + 1)) {
            if (const Directive* D = fn(word(at + tag.size()))) return D;
        }
    }
    if (text.starts_with("@")) {
        const std::string name = word(1);
        if (name == "wave" || name == "axiom" || name == "topology" || name == "silicon") return ir.find(name);
    }
    return nullptr;
}
// Where to look for the text a finding quotes: in its own directive, else the entry's directives (a finding in an @fn names it),
// the helpers of the entry file and the libraries it imports.
inline std::vector<const Directive*> search_order(const UnitIR& ir, const Directive* scope) {
    if (scope != nullptr) return {scope};
    std::vector<const Directive*> v;
    for (const Directive& D : ir.directives) v.push_back(&D);
    std::ranges::stable_sort(v, {}, [](const Directive* D) { return !D->file.empty() ? 2 : D->name == "fn" ? 1 : 0; });
    return v;
}
inline std::filesystem::path source_of(const Directive& D, const std::filesystem::path& entry) {
    return D.file.empty() ? entry : std::filesystem::path(D.file);
}
struct SourceLine {
    const Directive* in = nullptr;
    size_t line = 0;
};
// The longest statement `text` quotes.
inline SourceLine quoted_statement(const std::vector<const Directive*>& where, const std::string& text) {
    SourceLine r;
    size_t best = 0;
    for (const Directive* D : where) {
        const auto walk = [&](const auto& self, const std::vector<Stmt>& body) -> void {
            for (const Stmt& st : body) {
                if (st.line != 0 && st.head.size() >= 6 && st.head.size() > best && text.find(st.head) != std::string::npos) {
                    best = st.head.size();
                    r = {D, st.line};
                }
                self(self, st.body);
            }
        };
        walk(walk, D->body);
    }
    return r;
}
// Phase 4.7C: "access <op> <index> < len(<Region>) ..." (Tier 2 affine bounds): the statement `<op>...(<Region>, <index>...`.
inline SourceLine access_statement(const std::vector<const Directive*>& where, const std::string& text) {
    SourceLine r;
    const size_t at = text.find("access ");
    const size_t len = text.find("len(", at == std::string::npos ? 0 : at);
    if (at == std::string::npos || len == std::string::npos) return r;
    const size_t op_end = text.find(' ', at + 7);
    const size_t idx_end = op_end == std::string::npos ? op_end : text.find(' ', op_end + 1);
    const size_t reg_end = text.find(')', len + 4);
    if (idx_end == std::string::npos || reg_end == std::string::npos) return r;
    const std::string op = text.substr(at + 7, op_end - at - 7);
    const std::string arg = "(" + text.substr(len + 4, reg_end - len - 4) + ", " + text.substr(op_end + 1, idx_end - op_end - 1);
    for (const Directive* D : where) {
        const auto walk = [&](const auto& self, const std::vector<Stmt>& body) -> void {
            for (const Stmt& st : body) {
                if (r.line != 0) return;
                const size_t a = st.head.find(arg);
                const char next = a == std::string::npos || a + arg.size() >= st.head.size() ? ')' : st.head[a + arg.size()];
                if (st.line != 0 && st.head.find(op) != std::string::npos && a != std::string::npos && (next == ')' || next == ',')) {
                    r = {D, st.line};
                    return;
                }
                self(self, st.body);
            }
        };
        walk(walk, D->body);
        if (r.line != 0) break;
    }
    return r;
}

// Phase 4.7 review: a finding about a declared budget names no statement of the body (`where` is "entry" or the clause), so it
// takes the line that declares the budget: proof.wcet_cycles(N) for a WCET bound that the machine code exceeds (x86-64, AArch64,
// PTX), gpu.max_regs(R) for PTX that declares more registers.
inline SourceLine contract_statement(const UnitIR& ir, const Diagnostic& d) {
    SourceLine r;
    std::string_view head;
    if (d.code == "wcet.budget_exceeded") head = "req proof.wcet_cycles(";
    else if (d.code == "gpu.hazard_reg_limit") head = "gpu.max_regs(";
    if (head.empty()) return r;
    for (const Directive& D : ir.directives) {
        const auto walk = [&](const auto& self, const std::vector<Stmt>& body) -> void {
            for (const Stmt& st : body) {
                if (r.line != 0) return;
                if (st.line != 0 && (st.head.starts_with(head) || st.head.starts_with(head.substr(head.find(' ') + 1)))) {
                    r = {&D, st.line};
                    return;
                }
                self(self, st.body);
            }
        };
        walk(walk, D.body);
        if (r.line != 0) break;
    }
    return r;
}

// The source location of a finding: the statement its text quotes, else its directive. file "" is the entry.
struct DiagLocation {
    std::string file;
    size_t line = 0;
    std::string fn;  // the @fn the finding is in ("" for the @wave / a directive-level finding)
};
inline DiagLocation locate_diagnostic(const UnitIR& ir, const Diagnostic& d) {
    DiagLocation r;
    const std::string hay = d.where + " " + d.message;
    const Directive* scope = diagnostic_scope(ir, d.where, d.message);
    SourceLine st = quoted_statement(search_order(ir, scope), hay);
    if (st.line == 0) st = access_statement(search_order(ir, scope), hay);
    if (st.line == 0) st = contract_statement(ir, d);
    r.line = st.line;
    r.file = st.in != nullptr ? st.in->file : std::string{};
    const Directive* in = st.in != nullptr ? st.in : scope;
    if (r.line == 0 && scope != nullptr) {
        r.line = scope->line;
        r.file = scope->file;
    }
    if (r.line == 0) {  // a directive-level finding: "@fn name", "@wave", "@axiom", ...
        for (const Directive& D : ir.directives) {
            if (D.line == 0) continue;
            const std::string word = D.header.substr(0, D.header.find_first_of(" (<"));
            const std::string tag = "@" + D.name;
            const bool named = !word.empty() && (d.where == tag + " " + word || d.where.starts_with(tag + " " + word + " ") ||
                                                 d.where.starts_with(tag + " " + word + ":"));
            if (named || (r.line == 0 && d.where == tag)) {
                r.line = D.line;
                r.file = D.file;
                in = &D;
                if (named) break;
            }
        }
    }
    if (in != nullptr && in->name == "fn") r.fn = tcb_detail::fn_directive_name(*in);
    return r;
}

inline void note_ir_diagnostics(const UnitIR& ir, const std::vector<Diagnostic>& diags, const std::filesystem::path& entry) {
    // Phase 4.7C: every finding is attributed (no 8-diagnostic cap)
    for (const Diagnostic& d : diags) {
        const DiagLocation at = locate_diagnostic(ir, d);
        if (at.line == 0) continue;
        g_source_diag += render_source_excerpt(at.file.empty() ? entry : std::filesystem::path(at.file), at.line, 0, d.code + ": " + d.message);
    }
}

// Phase 4.7C (PHASE_4_7_SPEC section C3): structured {file, line, fn, pc} on every printed / --json diagnostic of verify_ir,
// JOT-CERT/6, JOT-ARM64-CERT/2, JOT-PTX-CERT/1 and JOT-HYBRID/8. Rendering only: the findings, verdicts and digests are
// those of the verifiers. While a DiagAttribution is alive, the unit it names supplies the source lines.
struct DiagAttrCtx {
    const UnitIR* ir = nullptr;
    std::filesystem::path entry;
    const CompiledKernel* kernel = nullptr;  // x86-64: a finding at a pc takes the source line of the provenance entry there
    const std::vector<FunctionSpan>* spans = nullptr;  //   and the @fn whose span holds it
    const aot::JotMap* map = nullptr;                  // v0.4.8 (T-1): optional external JOT-MAP/1 PC attribution table
};
inline DiagAttrCtx g_diag_ctx;
struct DiagAttribution {
    DiagAttrCtx prev;
    DiagAttribution(const UnitIR& ir, const std::filesystem::path& entry, const CompiledKernel* kernel = nullptr,
                    const std::vector<FunctionSpan>* spans = nullptr, const aot::JotMap* map = nullptr)
        : prev(g_diag_ctx) {
        g_diag_ctx = DiagAttrCtx{&ir, entry, kernel, spans, map};
    }
    ~DiagAttribution() { g_diag_ctx = prev; }
    DiagAttribution(const DiagAttribution&) = delete;
    DiagAttribution& operator=(const DiagAttribution&) = delete;
};
// "pc=0x01a4" (or "@0x01a4" / "offset 0x01a4") in a where / message text
inline int64_t diag_pc_of(std::string_view t) {
    for (std::string_view key : {std::string_view("pc=0x"), std::string_view("pc 0x"), std::string_view("@0x")}) {
        const size_t q = t.find(key);
        if (q == std::string_view::npos) continue;
        size_t e = q + key.size();
        int64_t v = 0;
        size_t digits = 0;
        for (; e < t.size() && digits < 12 && std::isxdigit(static_cast<unsigned char>(t[e])); ++e, ++digits) {
            const char c = char(std::tolower(static_cast<unsigned char>(t[e])));
            v = v * 16 + (c <= '9' ? c - '0' : c - 'a' + 10);
        }
        if (digits != 0) return v;
    }
    return -1;
}
inline Diagnostic attributed(const Diagnostic& d) {
    Diagnostic x = d;
    if (x.pc < 0) x.pc = diag_pc_of(x.where);
    if (x.pc < 0) x.pc = diag_pc_of(x.message);
    if (x.fn.empty() && x.where.starts_with("@fn ")) {
        const std::string_view w = std::string_view(x.where).substr(4);
        x.fn = std::string(w.substr(0, w.find_first_of(" :(")));
    }
    if (const auto* sp = g_diag_ctx.spans; sp != nullptr && x.fn.empty() && x.pc >= 0) {
        for (size_t i = 1; i < sp->size(); ++i) {  // span 0 is the entry
            const FunctionSpan& f = (*sp)[i];
            if (uint64_t(x.pc) >= f.offset && uint64_t(x.pc) - f.offset < f.size && f.name != kCapGateSpanName) x.fn = f.name;
        }
    }
    if (const CompiledKernel* k = g_diag_ctx.kernel; k != nullptr && x.line == 0 && x.pc >= 0) {
        // the instruction at (or the last one before) the pc; glue without a statement of its own (frame, epilogue, branch
        // targets) takes the last source line stamped before it
        const ProvenanceEntry* best = nullptr;
        for (const ProvenanceEntry& e : k->provenance) {
            if (e.pc_offset > size_t(x.pc)) break;
            if (e.src_line != 0 || best == nullptr || best->src_line == 0) best = &e;
        }
        if (best != nullptr && best->src_line != 0) {
            x.line = best->src_line;
            x.file = best->src_file_id < k->src_files.size() ? k->src_files[best->src_file_id] : std::string();
        }
    }
    if (const aot::JotMap* mp = g_diag_ctx.map; mp != nullptr && x.pc >= 0 && (x.line == 0 || x.fn.empty())) {
        if (x.fn.empty()) {
            for (const aot::JotMapFn& f : mp->fns) {
                if (uint64_t(x.pc) >= f.offset && uint64_t(x.pc) - f.offset < f.size && f.name != kCapGateSpanName) {
                    x.fn = f.name;
                    break;
                }
            }
        }
        if (x.line == 0) {
            const aot::JotMapRow* best = nullptr;
            for (const aot::JotMapRow& r : mp->rows) {
                if (r.pc > uint64_t(x.pc)) break;
                if (r.line != 0 || best == nullptr || best->line == 0) best = &r;
            }
            if (best != nullptr && best->line != 0) {
                x.line = best->line;
                x.file = best->file_id < mp->files.size() ? mp->files[best->file_id] : std::string();
            }
        }
    }
    if (g_diag_ctx.ir != nullptr && x.line == 0) {
        const DiagLocation at = locate_diagnostic(*g_diag_ctx.ir, d);
        if (at.line != 0) {
            x.line = uint32_t(at.line);
            x.file = at.file;
            if (x.fn.empty()) x.fn = at.fn;
        }
    }
    if (x.line != 0 && x.file.empty()) x.file = g_diag_ctx.entry.empty() ? std::string("<unit>") : g_diag_ctx.entry.string();
    return x;
}
inline std::string diag_location_text(const Diagnostic& x) {
    std::string s;
    if (x.line != 0) s += std::format("{}:{}", x.file, x.line);
    if (!x.fn.empty()) s += std::format("{}@fn {}", s.empty() ? "" : " in ", x.fn);
    if (x.pc >= 0) s += std::format("{}pc=0x{:04x}", s.empty() ? "" : " ", x.pc);
    return s;
}

// A compiler error: the statement its text quotes ('operand', 'callee', ...), with the caret under that token.
inline void note_compile_error(const UnitIR& ir, const std::string& msg, const std::filesystem::path& entry) {
    const Directive* scope = diagnostic_scope(ir, "", msg);
    const std::vector<const Directive*> where = search_order(ir, scope);
    if (const SourceLine st = quoted_statement(where, msg); st.line != 0) {
        g_source_diag += render_source_excerpt(source_of(*st.in, entry), st.line, 0, "compile: " + msg);
        return;
    }
    // Phase 4.5B: an SSA name clash ("SSA value '%x' defined twice") is in the one directive that defines %x twice, at its
    // second definition -- not in the first directive that mentions %x (an imported library comes first in the merged IR
    // and may define a %x of its own).
    if (const size_t q = msg.find("SSA value '"); q != std::string::npos && msg.find("' defined twice", q) != std::string::npos) {
        const size_t b = q + 11, e = msg.find('\'', b);
        const std::string tok = msg.substr(b, e - b);
        for (const Directive* D : where) {
            size_t defs = 0, line = 0;
            auto walk = [&](auto&& self, const std::vector<Stmt>& body) -> void {
                for (const Stmt& st : body) {
                    if (st.line != 0 && st.head.starts_with(tok) && st.head.size() > tok.size() &&
                        (st.head[tok.size()] == ':' || st.head[tok.size()] == ' ') && ++defs == 2)
                        line = st.line;
                    self(self, st.body);
                }
            };
            walk(walk, D->body);
            if (line != 0) {
                g_source_diag += render_source_excerpt(source_of(*D, entry), line, 0, msg, tok);
                return;
            }
        }
    }
    for (size_t q = msg.find('\''); q != std::string::npos; q = msg.find('\'', q + 1)) {
        const size_t e = msg.find('\'', q + 1);
        if (e == std::string::npos) break;
        const std::string tok = msg.substr(q + 1, e - q - 1);
        q = e;
        if (tok.empty() || tok.size() > 80) continue;
        for (const Directive* D : where) {
            size_t line = 0;
            auto walk = [&](auto&& self, const std::vector<Stmt>& body) -> void {
                for (const Stmt& st : body) {
                    if (line == 0 && st.line != 0 && st.head.find(tok) != std::string::npos) line = st.line;
                    self(self, st.body);
                }
            };
            walk(walk, D->body);
            if (line != 0) {
                g_source_diag += render_source_excerpt(source_of(*D, entry), line, 0, msg, tok);
                return;
            }
        }
    }
    if (scope != nullptr && scope->line != 0 && g_source_diag.empty()) {
        g_source_diag += render_source_excerpt(source_of(*scope, entry), scope->line, 0, "compile: " + msg);
    }
}

// The instruction the TCB decoded at `pc`, or nullptr (the listing is in ascending pc order).
inline const DecodedInst* listing_at(const std::vector<DecodedInst>& listing, size_t pc) {
    const auto it = std::ranges::lower_bound(listing, pc, {}, &DecodedInst::offset);
    return it != listing.end() && it->offset == pc ? &*it : nullptr;
}

// Phase 4.6: the functions of a module that some of its bodies need (any mention of a function name counts as a use).
class ModuleScope {
public:
    explicit ModuleScope(const UnitIR& ir) : ir_(ir) {
        for (size_t i = 0; i < ir.directives.size(); ++i) {
            if (ir.directives[i].name == "fn") fns_.emplace(tcb_detail::fn_directive_name(ir.directives[i]), i);
        }
    }
    // `name` (when it is an @fn) and everything it reaches
    void reach(const std::string& name) {
        const auto it = fns_.find(name);
        if (it == fns_.end() || !keep_.insert(it->second).second) return;
        walk(ir_.directives[it->second].body, [&](const std::string& h) { scan(h); });
    }
    // everything the entry reaches
    void reach_entry() {
        for (const Directive& D : ir_.directives) {
            if (D.name == "fn") continue;
            scan(D.header);
            walk(D.body, [&](const std::string& h) { scan(h); });
        }
    }
    bool is_fn(const std::string& name) const { return fns_.contains(name); }
    size_t skipped() const { return fns_.size() - keep_.size(); }
    // The hidden KernelCtx argument of the helpers (a capability call or a const.load in any of them) is needed only by a
    // function that is left out: a module without it would compile the others differently.
    bool drops_ctx() const {
        bool kept = false, dropped = false;
        for (const auto& [name, i] : fns_) {
            walk(ir_.directives[i].body, [&](const std::string& h) {
                if (h.find("cap.") != std::string::npos || h.find("const.load") != std::string::npos) (keep_.contains(i) ? kept : dropped) = true;
            });
        }
        return dropped && !kept;
    }
    UnitIR module() const {
        UnitIR out;
        for (size_t i = 0; i < ir_.directives.size(); ++i) {
            if (ir_.directives[i].name != "fn" || keep_.contains(i)) out.directives.push_back(ir_.directives[i]);
        }
        return out;
    }

private:
    template <class F>
    static void walk(const std::vector<Stmt>& body, const F& f) {
        for (const Stmt& s : body) {
            f(s.head);
            walk(s.body, f);
        }
    }
    void scan(const std::string& text) {
        for (size_t i = 0; i < text.size();) {
            size_t e = i;
            while (e < text.size() && (std::isalnum(static_cast<unsigned char>(text[e])) || text[e] == '_')) ++e;
            // %name, .name and @name are an SSA value, an operation or field and a directive, never a function
            if (e > i && (i == 0 || (text[i - 1] != '%' && text[i - 1] != '.' && text[i - 1] != '@'))) reach(text.substr(i, e - i));
            i = std::max(e, i + 1);
        }
    }

    const UnitIR& ir_;
    std::map<std::string, size_t> fns_;
    std::set<size_t> keep_;
};

// Phase 4.6R: an entry body that calls nothing, under the unit's own @axiom, @topology and @silicon: one loop, one store when
// the unit has a region_mut (the TCB wants to see it written) and a constant result. std::nullopt: no region_mut element it can
// store to.
inline std::optional<std::vector<Stmt>> stub_entry(const IrContract& c) {
    const auto zero = [](ScalarTy t) -> std::string {
        return std::format("const.{}({})", scalar_name(t), t == ScalarTy::Bool ? "false" : scalar_is_float(t) ? "0.0" : "0");
    };
    std::vector<Stmt> body;
    Stmt loop{"wave.for %jot_i = 0 to 1 step 1 unroll(1)", true, {}, 0};
    loop.body.push_back(Stmt{"proof.terminates(steps = 1)", false, {}, 0});
    loop.body.push_back(Stmt{"proof.affine_bounds(%jot_i < 1)", false, {}, 0});
    if (c.has_mut_region) {
        std::string store;
        const auto with = [&](ScalarTy t, std::string text) {
            body.push_back(Stmt{std::format("%jot_v:{} = {}", scalar_name(t), zero(t)), false, {}, 0});
            store = std::move(text);
        };
        for (const auto& p : c.params) {
            if (!store.empty()) break;
            if (!p.is_mut || p.is_index) continue;
            if (const auto t = parse_scalar(p.elem_type)) {
                with(*t, std::format("store.scalar({}, %jot_i, %jot_v)", p.name));
            } else if (const StructDecl* d = c.types.find_struct(p.elem_type)) {
                for (const StructField& f : d->fields) {
                    if (const auto ft = parse_scalar(f.type_name)) {
                        with(*ft, std::format("struct.store_field({}, %jot_i, {}, %jot_v)", p.name, f.name));
                        break;
                    }
                }
            }
        }
        if (store.empty()) return std::nullopt;
        loop.body.push_back(Stmt{std::move(store), false, {}, 0});
    }
    body.push_back(std::move(loop));
    if (c.ret_type != "void") {
        const auto t = parse_scalar(c.ret_type);
        if (!t) return std::nullopt;
        body.push_back(Stmt{std::format("%jot_r:{} = {}", c.ret_type, zero(*t)), false, {}, 0});
        body.push_back(Stmt{"wave.return(%jot_r)", false, {}, 0});
    }
    return body;
}

inline std::expected<Pipeline, std::string> finish_pipeline(Pipeline P, const std::filesystem::path& path, bool pass_ctx);
std::optional<Pipeline> focused_pipeline(const Pipeline& whole, const std::filesystem::path& path, const std::string& target);

// `only` (jot verify --only): the function under test. The .jotb tamper trials are skipped and, once the whole IR passed
// verify_ir, only the functions it needs are compiled and certified: an @fn and its callees (focused_pipeline), the entry and
// everything it reaches.
inline std::expected<Pipeline, std::string> run_pipeline(const std::filesystem::path& path, const std::string* only = nullptr) {
    Pipeline P;
    P.path = path.string();
    if (!sha256_self_test()) return std::unexpected(std::string("SHA-256 known-answer self-test FAILED"));
    P.steps.push_back("[sha256]      FIPS 180-4 known-answer self-test: OK");

    auto src = read_file(path);
    if (!src) return std::unexpected(src.error());
    auto ir = parse_jots(*src);
    if (!ir) {
        note_parse_error(ir.error(), path);
        return std::unexpected(std::format("parse error: {}", ir.error().str()));
    }
    std::string lf = *src;
    std::erase(lf, '\r');
    P.source_canonical = (lf == format_jots(*ir));
    // Phase S2: from here on the unit is self-contained -- every digest, certificate and cache key covers its imports.
    const size_t imports = ir->count("import"), own = ir->directives.size() - imports;
    auto merged = resolve_imports(std::move(*ir), path);
    if (!merged) {
        note_parse_error(merged.error(), path);
        return std::unexpected(std::format("import error: {}", merged.error().str()));
    }
    P.ir = std::move(*merged);
    if (imports != 0) {
        P.steps.push_back(std::format("[import]      OK  {} @import directive(s) resolved, {} imported directive(s) spliced", imports,
                                      P.ir.directives.size() - own));
    }
    P.steps.push_back(std::format("[parse]       OK  unit={}  directives={}  statements={}",
                                  P.ir.find("unit") ? P.ir.find("unit")->header : "?", P.ir.directives.size(),
                                  P.ir.statement_count()));

    // ---- bijection .jots <-> UnitIR <-> .jotb ------------------------------------------
    P.canonical = format_jots(P.ir);
    auto reparsed = parse_jots(P.canonical);
    if (!reparsed || *reparsed != P.ir) return std::unexpected(std::string("canonical text does not re-parse to the same IR"));
    P.jotb = serialize_jotb(P.ir);
    auto back = deserialize_jotb(P.jotb);
    if (!back) return std::unexpected(std::format(".jotb decode failed: {}", back.error()));
    if (*back != P.ir) return std::unexpected(std::string(".jotb -> UnitIR is not identical"));
    if (serialize_jotb(*back) != P.jotb) return std::unexpected(std::string(".jotb re-encoding is not stable"));
    if (format_jots(*back) != P.canonical) return std::unexpected(std::string(".jotb -> .jots is not identical"));
    P.merkle = merkle_root(P.ir);
    if (merkle_root(*back) != P.merkle) return std::unexpected(std::string("Merkle root differs after round trip"));
    // Tamper sensitivity: flipping any single payload byte must be rejected or re-hash differently.
    size_t tamper_detected = 0, tamper_trials = 0;
    for (size_t i = 0; only == nullptr && i < P.jotb.size(); i += std::max<size_t>(1, P.jotb.size() / 64)) {
        std::vector<uint8_t> t = P.jotb;
        t[i] ^= 0x01;
        ++tamper_trials;
        auto d = deserialize_jotb(t);
        if (!d || merkle_root(*d) != P.merkle) ++tamper_detected;
    }
    if (tamper_detected != tamper_trials) return std::unexpected(std::string("a .jotb bit flip went undetected"));
    P.steps.push_back(std::format("[canonical]   source is byte-canonical .jots: {}", P.source_canonical ? "yes" : "NO (normalized)"));
    P.steps.push_back(std::format(
        "[bijection]   .jots -> UnitIR -> .jotb ({} B) -> UnitIR -> .jots : IDENTICAL (IR ==, .jotb stable, text stable)",
        P.jotb.size()));
    P.steps.push_back(std::format("[merkle]      root = {}  (bit-flip sensitivity {}/{})", to_hex(P.merkle),
                                  tamper_detected, tamper_trials));

    // ---- Minimal TCB: IR obligations ---------------------------------------------------
    P.irc = verify_ir(P.ir);
    bool pass_ctx = false;
    if (P.irc.ok && only != nullptr) {
        if (auto focused = focused_pipeline(P, path, *only)) return std::move(*focused);
        ModuleScope scope(P.ir);
        scope.reach(*only);
        scope.reach_entry();
        if (scope.skipped() != 0) {
            pass_ctx = scope.drops_ctx();
            P.skipped_fns = scope.skipped();
            P.ir = scope.module();
            P.irc = verify_ir(P.ir);
        }
    }
    return finish_pipeline(std::move(P), path, pass_ctx);
}

// The steps from a checked IR to its certificate: compile, certify, compare the provenance.
inline std::expected<Pipeline, std::string> finish_pipeline(Pipeline P, const std::filesystem::path& path, bool pass_ctx) {
    if (!P.irc.ok) note_ir_diagnostics(P.ir, P.irc.diagnostics, path);
    const IrContract& c = P.irc.contract;
    if (P.irc.ok) {
        std::string regions;
        for (const auto& r : c.region_params) regions += (regions.empty() ? "" : ",") + r;
        P.steps.push_back(std::format(
            "[tcb.ir]      VERIFIED  cap.grant({}) | disjoint{{{}}} | align>={} | affine_bounds x{} | "
            "terminates x{} | wave.loop x{} | fp.mode={} ftz_daz={}",
            cap_mask_text(c.granted_caps), regions, c.min_align, c.affine_bounds, c.terminates, c.wave_loops, c.fp_mode, c.ftz_daz));
    } else {
        P.steps.push_back(std::format("[tcb.ir]      REJECTED ({} diagnostics)", P.irc.diagnostics.size()));
    }

    // ---- untrusted encoder -------------------------------------------------------------
    // uop.lower(wave_ssa) units go straight to the wave compiler, which also reports the function spans of an
    // @module (passed to certify_unit, the hybrid verifier and the proof cache); everything else (templates,
    // malformed @silicon) goes through compile_unit.
    size_t n_lower = 0, n_tmpl = 0;
    if (const Directive* si = P.ir.find("silicon")) {
        for (const Stmt& s : si->body) {
            n_lower += s.head.starts_with("uop.lower(");
            n_tmpl += s.head.starts_with("uop.template(");
        }
    }
    if (n_lower == 1 && n_tmpl == 0 && P.ir.find("unit")) {
        auto cu = compile_wave_unit(P.ir, pass_ctx);
        if (!cu) {
            note_compile_error(P.ir, cu.error(), path);
            return std::unexpected(std::format("encoder: wave compiler: {}", cu.error()));
        }
        P.kernel = std::move(cu->kernel);
        P.fn_spans = std::move(cu->fn_spans);
        P.fns = std::move(cu->fns);
        P.call_depth = cu->call_depth;
        P.call_stack_bytes = cu->call_stack_bytes;
    } else {
        auto k = compile_unit(P.ir);
        if (!k) {
            note_compile_error(P.ir, k.error(), path);
            return std::unexpected(std::format("encoder: {}", k.error()));
        }
        P.kernel = std::move(*k);
    }
    P.steps.push_back(std::format("[encode]      template={}  code={} B  hot loop @0x{:04x} ({} B, {}B-aligned: {})",
                                  P.kernel.template_name, P.kernel.code.size(), P.kernel.hot_loop_offset,
                                  P.kernel.hot_loop_bytes, 64, P.kernel.hot_loop_offset % 64 == 0 ? "yes" : "no"));

    // ---- Minimal TCB: machine code -------------------------------------------------------
    P.cert = certify_unit(P.ir, P.kernel.code, P.fn_spans);
    if (!P.cert.verified) {  // Phase 4.3 §2.6: a machine-code finding names the wave op (provenance) of its pc, hence its line
        std::vector<Diagnostic> linked;
        for (const Diagnostic& d : P.cert.diagnostics) {
            Diagnostic l = d;
            if (d.where.starts_with("pc=0x")) {
                uint64_t pc = 0;
                const std::string_view hx = std::string_view(d.where).substr(5);
                if (const auto r = std::from_chars(hx.data(), hx.data() + hx.size(), pc, 16); r.ec == std::errc{} && r.ptr != hx.data()) {
                    const ProvenanceEntry* best = nullptr;
                    for (const auto& e : P.kernel.provenance) {
                        if (e.pc_offset <= pc && (!best || e.pc_offset >= best->pc_offset)) best = &e;
                    }
                    if (best) l.where = d.where + " " + best->layer2_op;
                    for (size_t i = 0; i < P.cert.fn_spans.size(); ++i) {
                        const FunctionSpan& sp = P.cert.fn_spans[i];
                        if (pc >= sp.offset && pc < uint64_t(sp.offset) + sp.size) l.where = (i == 0 ? "@wave " : "@fn " + sp.name + " ") + l.where;
                    }
                }
            }
            linked.push_back(std::move(l));
        }
        note_ir_diagnostics(P.ir, linked, path);
    }
    P.steps.push_back(std::format("[tcb.x64]     {}  insts={}  diagnostics={}", P.cert.verified ? "VERIFIED" : "REJECTED",
                                  P.cert.inst_count, P.cert.diagnostics.size()));
    if (P.fn_spans.size() > 1 || P.cert.uses_spill_frame) {
        std::string spans;
        for (const FunctionSpan& sp : P.cert.fn_spans) spans += std::format(" {}@0x{:04x}+{}", sp.name, sp.offset, sp.size);
        P.steps.push_back(std::format("[tcb.frame]   spill_frame={} saved_gprs=0x{:04x} saved_xmms=0x{:04x} frame={} B | call_graph depth={} max_stack={} B |"
                                      " spans:{}",
                                      P.cert.uses_spill_frame ? "yes" : "no", P.cert.saved_gprs, P.cert.saved_xmms, P.cert.frame_bytes,
                                      P.cert.call_graph_depth, P.cert.call_graph_max_stack, spans.empty() ? " (entry only)" : spans));
    }

    if (c.wcet_budget != 0) {  // Phase 4.1A
        const uint64_t w = P.cert.wcet_upper_cycles;
        P.steps.push_back(w == 0 ? std::format("[tcb.wcet]    wcet_upper=? / {} cycles (FAIL)", c.wcet_budget)
                                 : std::format("[tcb.wcet]    wcet_upper={} / {} cycles ({})", w, c.wcet_budget, w <= c.wcet_budget ? "PASS" : "FAIL"));
    }
    if (c.zero_alloc) P.steps.push_back(std::format("[tcb.rt]      zero_alloc={}", (c.granted_caps & ~kRtAllowedCaps) == 0 ? "PASS" : "FAIL"));

    // ---- provenance cross-check: encoder PCs == independently decoded boundaries ----------
    std::set<size_t> tcb_pcs, prov_pcs;
    for (const auto& i : P.cert.listing) tcb_pcs.insert(i.offset);
    for (const auto& e : P.kernel.provenance) prov_pcs.insert(e.pc_offset);
    P.provenance_matched = 0;
    for (size_t pc : prov_pcs) P.provenance_matched += tcb_pcs.count(pc);
    P.mnemonic_agree = 0;
    for (const auto& e : P.kernel.provenance) {
        const DecodedInst* it = listing_at(P.cert.listing, e.pc_offset);
        if (it == nullptr) continue;
        const std::string first = e.asm_desc.substr(0, e.asm_desc.find(' '));
        // the TCB names the sealed __jot_cap_gate entries with full operand text ("sub rsp, 40", ".quad cap_dispatch ..."):
        // their first word is the mnemonic
        const std::string tcb_first = it->mnemonic.substr(0, it->mnemonic.find(' '));
        if (first == tcb_first || (it->mnemonic == "jcc" && first.starts_with("j"))) ++P.mnemonic_agree;
    }
    P.provenance_ok = tcb_pcs == prov_pcs && P.kernel.provenance.size() == P.cert.listing.size() &&
                      P.mnemonic_agree == P.cert.listing.size();
    P.steps.push_back(std::format("[provenance]  {} entries | PC set == TCB instruction boundaries: {} | encoder/TCB mnemonic agreement {}/{}",
                                  P.kernel.provenance.size(), tcb_pcs == prov_pcs ? "yes" : "NO", P.mnemonic_agree,
                                  P.cert.listing.size()));
    return P;
}

inline void print_diagnostics(const std::vector<Diagnostic>& d) {
    for (const auto& x0 : d) {
        const Diagnostic x = attributed(x0);
        jot_io::println("    ! {:<26} {:<14} {}", x.code, x.where, x.message);
        if (const std::string at = diag_location_text(x); !at.empty()) jot_io::println("      at {}", at);  // Phase 4.7C
    }
}

inline void print_certificate(const Pipeline& P) {
    const auto& c = P.cert;
    jot_io::println("");
    jot_io::println("Verification Certificate");
    jot_io::println("  unit           {}", P.kernel.unit_name);
    jot_io::println("  abi            {}", abi::abi_name(P.kernel.abi));
    jot_io::println("  sha256_code    {}", to_hex(c.sha256_code));
    jot_io::println("  sha256_ir      {}  (IR Merkle root)", to_hex(c.sha256_ir));
    jot_io::println("  code_size      {} bytes", c.code_size);
    jot_io::println("  inst_count     {}", c.inst_count);
    jot_io::println("  cert_digest    {}", to_hex(c.cert_digest));
    if (c.rt.wcet_budget != 0 && c.wcet_upper_cycles != 0) {
        jot_io::println("  wcet_upper     {} of {} cycles declared", c.wcet_upper_cycles, c.rt.wcet_budget);
    }
    jot_io::println("  verdict        {}", P.ok() ? "VERIFIED" : "REJECTED");
    if (!c.diagnostics.empty()) print_diagnostics(c.diagnostics);
}

inline void print_provenance(const Pipeline& P) {
    jot_io::println("");
    jot_io::println("Silicon Provenance Map  (pc | bytes | TCB decode | encoder asm)   -- L2 wave op  <=  L0 axiom");
    std::string last_ctx;
    const auto& code = P.kernel.code;
    for (const auto& e : P.kernel.provenance) {
        const std::string ctx = e.layer2_op + "\x1f" + e.layer0_axiom;
        if (ctx != last_ctx) {
            jot_io::println("  -- L2: {}", e.layer2_op);
            jot_io::println("     L0: {}", e.layer0_axiom);
            last_ctx = ctx;
        }
        const DecodedInst* it = listing_at(P.cert.listing, e.pc_offset);
        const size_t len = it != nullptr ? it->length : 1;
        const std::string mn = it != nullptr ? it->mnemonic : "?";
        jot_io::println("  0x{:04x}  {:<30} {:<14} {}", e.pc_offset,
                     hex_bytes(std::span<const uint8_t>(code.data() + e.pc_offset, len), 10), mn, e.asm_desc);
    }
}

// =====================================================================================
// Minimal JSON emitter (strict RFC 8259 output; non-finite numbers become null)
// =====================================================================================
inline std::string jstr(std::string_view v) {
    std::string s = "\"";
    for (char c : v) {
        switch (c) {
            case '"': s += "\\\""; break;
            case '\\': s += "\\\\"; break;
            case '\n': s += "\\n"; break;
            case '\r': s += "\\r"; break;
            case '\t': s += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) s += std::format("\\u{:04x}", unsigned(static_cast<unsigned char>(c)));
                else s += c;
        }
    }
    return s + "\"";
}
inline std::string jnum(double v) { return std::isfinite(v) ? std::format("{}", v) : std::string("null"); }
inline std::string jnum(uint64_t v) { return std::format("{}", v); }
inline std::string jnum(int v) { return std::format("{}", v); }
inline std::string jbool(bool v) { return v ? "true" : "false"; }

struct JObj {
    std::string s = "{";
    JObj& add(std::string_view k, const std::string& v) {
        if (s.size() > 1) s += ',';
        s += jstr(k);
        s += ':';
        s += v;
        return *this;
    }
    std::string str() const { return s + "}"; }
};
struct JArr {
    std::string s = "[";
    JArr& add(const std::string& v) {
        if (s.size() > 1) s += ',';
        s += v;
        return *this;
    }
    std::string str() const { return s + "]"; }
};

inline std::string diagnostics_json(const std::vector<Diagnostic>& d) {
    JArr a;
    for (const auto& x0 : d) {
        const Diagnostic x = attributed(x0);  // Phase 4.7C: structured {file, line, fn, pc} (null when unknown)
        a.add(JObj()
                  .add("code", jstr(x.code))
                  .add("where", jstr(x.where))
                  .add("message", jstr(x.message))
                  .add("file", x.line != 0 ? jstr(x.file) : std::string("null"))
                  .add("line", x.line != 0 ? jnum(uint64_t(x.line)) : std::string("null"))
                  .add("fn", x.fn.empty() ? std::string("null") : jstr(x.fn))
                  .add("pc", x.pc >= 0 ? jnum(uint64_t(x.pc)) : std::string("null"))
                  .str());
    }
    return a.str();
}

inline std::string loops_json(const CompiledKernel& k) {
    JArr a;
    if (k.loops.empty()) {
        a.add(JObj().add("name", jstr("hot")).add("offset", jnum(uint64_t(k.hot_loop_offset))).add("bytes", jnum(uint64_t(k.hot_loop_bytes))).str());
    }
    for (const auto& l : k.loops) {
        a.add(JObj().add("name", jstr(l.name)).add("offset", jnum(uint64_t(l.offset))).add("bytes", jnum(uint64_t(l.bytes))).str());
    }
    return a.str();
}

inline std::string tier_json(const TierReport& t) {
    JArr proofs;
    for (const auto& p : t.proofs) proofs.add(jstr(p));
    return JObj()
        .add("name", jstr(t.name))
        .add("verdict", jstr(t.pass ? "VERIFIED" : "REJECTED"))
        .add("elapsed_us", jnum(t.elapsed_us))
        .add("obligations", jnum(t.obligations))
        .add("summary", jstr(t.summary))
        .add("proofs", proofs.str())
        .add("diagnostics", diagnostics_json(t.diagnostics))
        .str();
}

inline std::string hybrid_json(const HybridVerifyReport& h) {
    return JObj()
        .add("schema", jstr(kHybridVerifierSchema))
        .add("tier1", tier_json(h.tier1))
        .add("tier2", tier_json(h.tier2))
        .add("tier3", tier_json(h.tier3))
        .add("elapsed_us", jnum(h.elapsed_us))
        .add("verdict", jstr(h.verdict()))
        .str();
}

// Result of the hybrid verifier for one unit, possibly served by the proof cache.
struct HybridRun {
    HybridVerifyReport rep;
    bool cache_enabled = false;
    bool hit = false;
    bool stored = false;
    bool corrupt_evicted = false;  // a cached entry failed the zero-trust re-check and was evicted
    uint64_t evictions = 0;
    Digest key{};
    uint64_t entry_bytes = 0;
    uint64_t cache_bytes = 0;
    uint64_t cache_entries = 0;
    std::string cache_dir;
};

struct CacheOptions {
    bool enabled = true;
    std::filesystem::path dir = std::filesystem::path(kProofCacheDefaultDir);
    uint64_t max_bytes = kProofCacheDefaultMaxBytes;
};

inline HybridRun run_hybrid(const Pipeline& P, const CacheOptions& opt) {
    HybridRun h;
    h.key = ProofCache::cache_key(P.merkle);
    if (!opt.enabled || !P.ok()) {
        h.rep = verify_hybrid(P.ir, P.kernel.code, P.cert);
        return h;
    }
    ProofCache cache(opt.dir, opt.max_bytes);
    h.cache_enabled = true;
    h.cache_dir = cache.dir().string();
    auto e = cache.get(h.key, P.merkle);
    h.corrupt_evicted = cache.stats().corrupt_evictions > 0;
    // Frame-mode binding: the cache re-derives its certificate under the frame policy the blob
    // itself claims. Re-certify the cached bytes against THIS IR (certify_unit: IR contract incl.
    // abi.spill_frame, register / mutability binding) so a spill-frame blob can never stand in for
    // a leaf IR unit (or vice versa), even if every digest inside the blob is self-consistent.
    const bool cert_bound = e && [&] {
        const VerificationCertificate fresh = certify_unit(P.ir, e->code, P.fn_spans);
        return fresh.verified && fresh.cert_digest == e->cert.cert_digest;
    }();
    if (e && cert_bound && e->code == P.kernel.code && e->cert.cert_digest == P.cert.cert_digest) {
        h.hit = true;
        h.rep = std::move(e->hybrid);
    } else {
        h.rep = verify_hybrid(P.ir, P.kernel.code, P.cert);
        if (h.rep.verified) {
            CacheEntry ce;
            ce.ir_root = P.merkle;
            ce.unit_name = P.kernel.unit_name;
            ce.template_name = P.kernel.template_name;
            ce.abi = uint32_t(P.kernel.abi);
            ce.code = P.kernel.code;
            ce.cert = P.cert;
            ce.hybrid = h.rep;
            for (const auto& pe : P.kernel.provenance) ce.provenance.push_back({pe.pc_offset, pe.layer2_op, pe.layer0_axiom, pe.asm_desc});
            h.stored = cache.put(std::move(ce));
        }
    }
    for (const auto& r : cache.records()) {
        if (r.key == h.key) h.entry_bytes = r.blob_size;
    }
    h.evictions = cache.stats().evictions;
    h.cache_bytes = cache.total_bytes();
    h.cache_entries = cache.size();
    return h;
}

inline std::string cache_json(const HybridRun& h) {
    return JObj()
        .add("enabled", jbool(h.cache_enabled))
        .add("hit", jbool(h.hit))
        .add("key", jstr(to_hex(h.key)))
        .add("bytes", jnum(h.entry_bytes))
        .add("stored", jbool(h.hit || h.stored))
        .add("corrupt_evicted", jbool(h.corrupt_evicted))
        .add("evictions", jnum(h.evictions))
        .add("dir", h.cache_enabled ? jstr(h.cache_dir) : std::string("null"))
        .add("total_bytes", jnum(h.cache_bytes))
        .add("entries", jnum(h.cache_entries))
        .str();
}

inline std::string pipeline_json(const Pipeline& P, const HybridRun* H = nullptr) {
    std::vector<Diagnostic> diags = P.irc.diagnostics;
    if (P.irc.ok) diags.insert(diags.end(), P.cert.diagnostics.begin(), P.cert.diagnostics.end());
    JObj o;
    o.add("schema", jstr("jot.verify/1"))
        .add("unit", jstr(P.kernel.unit_name))
        .add("file", jstr(P.path))
        .add("template", jstr(P.kernel.template_name))
        .add("abi", jstr(abi::abi_name(P.kernel.abi)))
        .add("source_canonical", jbool(P.source_canonical))
        .add("bijective_round_trip", jbool(true))  // run_pipeline fails hard otherwise
        .add("jotb_bytes", jnum(uint64_t(P.jotb.size())))
        .add("ir_merkle_root", jstr(to_hex(P.merkle)))
        .add("tcb_ir", jstr(P.irc.ok ? "VERIFIED" : "REJECTED"))
        .add("sha256_code", jstr(to_hex(P.cert.sha256_code)))
        .add("cert_digest", jstr(to_hex(P.cert.cert_digest)))
        .add("code_size", jnum(P.cert.code_size))
        .add("inst_count", jnum(P.cert.inst_count))
        .add("hot_loop_offset", jnum(uint64_t(P.kernel.hot_loop_offset)))
        .add("hot_loop_bytes", jnum(uint64_t(P.kernel.hot_loop_bytes)))
        .add("hot_loop_aligned_64", jbool(P.kernel.hot_loop_offset % 64 == 0))
        .add("loops", loops_json(P.kernel))
        .add("regime_plan", P.kernel.regime_plan.empty() ? std::string("null") : jstr(P.kernel.regime_plan))
        .add("tcb_x64", jstr(P.cert.verified ? "VERIFIED" : "REJECTED"))
        .add("provenance_count", jnum(uint64_t(P.kernel.provenance.size())))
        .add("provenance_matches_tcb", jbool(P.provenance_ok))
        .add("mnemonic_agreement", jnum(uint64_t(P.mnemonic_agree)))
        .add("trust_boundary", jstr((P.irc.contract.granted_caps & kCapFfi) != 0 ? "untrusted_ffi" : "certified"))
        .add("diagnostics_count", jnum(uint64_t(diags.size())))
        .add("diagnostics", diagnostics_json(diags));
    if (P.cert.rt.any()) {  // Phase 4.1A (absent for every other unit)
        o.add("realtime", JObj()
                              .add("zero_alloc", jbool(P.cert.rt.zero_alloc))
                              .add("wcet_budget_cycles", P.cert.rt.wcet_budget ? jnum(P.cert.rt.wcet_budget) : std::string("null"))
                              .add("wcet_upper_cycles", P.cert.wcet_upper_cycles ? jnum(P.cert.wcet_upper_cycles) : std::string("null"))
                              .str());
    }
    if (H) o.add("hybrid_verify", hybrid_json(H->rep)).add("cache", cache_json(*H));
    o.add("verdict", jstr(P.ok() && (!H || H->rep.verified) ? "VERIFIED" : "REJECTED"));
    return o.str();
}

inline void print_tier(std::string_view tag, const TierReport& t, bool cached) {
    jot_io::println("  {:<14} {}  {}  ({:.1f} us{})", tag, t.pass ? "VERIFIED" : "REJECTED", t.summary, t.elapsed_us,
                 cached ? ", cached proof" : "");
    for (const auto& p : t.proofs) jot_io::println("      - {}", p);
    if (!t.diagnostics.empty()) print_diagnostics(t.diagnostics);
}

inline std::string arm64_cert_schema(const Arm64Certificate& c) { return c.extended ? "JOT-ARM64-CERT/2" : "JOT-ARM64-CERT/1"; }
// =====================================================================================
// bench
// =====================================================================================
// Human-readable progress goes to stdout normally, and to stderr under --json so that
// stdout carries exactly one JSON document.
inline bool g_json = false;
template <class... Args>
inline void say(std::format_string<Args...> f, Args&&... args) {
    jot_io::println(g_json ? stderr : stdout, f, std::forward<Args>(args)...);
}

inline std::expected<ExecutableUnit, std::string> load_verified(const Pipeline& P) {
    if (!P.ok()) return std::unexpected(std::format("{} is not VERIFIED", P.path));
    return ExecutableUnit::load(P.kernel.code, P.cert, P.kernel.abi, std::max<uint32_t>(32, P.irc.contract.min_align));
}

// ---- Phase 2.4 shared helpers (jot run / jot bench) -------------------------------------------------------------------
// "--allow stdio,fs_read" -> CapBit mask. "" (no --allow) and the lone token "none" -> 0. Every other list is a
// comma-separated set of distinct, non-empty capability tokens: an unknown, empty or repeated token, or "none" next
// to a capability, is a usage error (never silently skipped or merged).
inline std::expected<uint32_t, std::string> parse_allow_csv(std::string_view csv) {
    if (csv.empty() || tcb_detail::trim(csv) == "none") return 0u;
    uint32_t m = 0;
    size_t p = 0;
    while (p <= csv.size()) {
        const size_t e = std::min(csv.find(',', p), csv.size());
        const std::string_view t = tcb_detail::trim(csv.substr(p, e - p));
        if (t.empty()) return std::unexpected(std::string("empty capability token"));
        if (t == "none") return std::unexpected(std::string("'none' cannot be combined with a capability"));
        const auto it = std::find(std::begin(kCapTokens), std::end(kCapTokens), t);
        if (it == std::end(kCapTokens)) return std::unexpected(std::format("unknown capability '{}'", t));
        const uint32_t bit = 1u << uint32_t(it - std::begin(kCapTokens));
        if ((bit & kHostedCapsMask) == 0) {
            return std::unexpected(std::format("capability '{}' is freestanding: only jot build --format elf-kernel provides it", t));
        }
        if (m & bit) return std::unexpected(std::format("duplicate capability '{}'", t));
        m |= bit;
        p = e + 1;
    }
    return m;
}

// Printable view of captured bytes: hex (first 64 bytes) + escaped text.
inline std::string bytes_hex(std::string_view s, size_t max = 64) {
    std::string o;
    for (size_t i = 0; i < s.size() && i < max; ++i) o += std::format("{}{:02x}", i ? " " : "", uint8_t(s[i]));
    if (s.size() > max) o += std::format(" .. (+{} B)", s.size() - max);
    return o;
}
inline std::string bytes_text(std::string_view s, size_t max = 120) {
    std::string o;
    for (size_t i = 0; i < s.size() && i < max; ++i) {
        const auto ch = uint8_t(s[i]);
        if (ch == '\n') o += "\\n";
        else if (ch >= 0x20 && ch < 0x7F && ch != '\\') o += char(ch);
        else o += std::format("\\x{:02x}", ch);
    }
    if (s.size() > max) o += "..";
    return o;
}
inline uint64_t fnv1a64(std::span<const uint8_t> b) {
    uint64_t h = 14695981039346656037ull;
    for (uint8_t x : b) h = (h ^ x) * 1099511628211ull;
    return h;
}
inline std::string hybrid_brief_json(const HybridVerifyReport& h) {
    auto tier = [](const TierReport& t) {
        return JObj()
            .add("verdict", jstr(t.pass ? "VERIFIED" : "REJECTED"))
            .add("elapsed_us", jnum(t.elapsed_us))
            .add("obligations", jnum(t.obligations))
            .add("summary", jstr(t.summary))
            .str();
    };
    return JObj()
        .add("tier1", tier(h.tier1))
        .add("tier2", tier(h.tier2))
        .add("tier3", tier(h.tier3))
        .add("elapsed_us", jnum(h.elapsed_us))
        .add("verdict", jstr(h.verdict()))
        .str();
}

// =====================================================================================
// Phase 1.2: silicon probe + superoptimizer telemetry
// =====================================================================================
inline std::string schedule_json(const abi::GemmSchedule& s) {
    return JObj()
        .add("k_unroll", jnum(int(s.k_unroll)))
        .add("a_bcast_regs", jnum(int(s.a_bcast_regs)))
        .add("issue_order", jnum(int(s.issue_order)))
        .add("hoist_b_loads", jbool(s.hoist_b_loads))
        .add("prefetch_a_bytes", jnum(int(s.prefetch_a_bytes)))
        .add("prefetch_b_bytes", jnum(int(s.prefetch_b_bytes)))
        .add("predicted_cyc_per_k", jnum(s.predicted_cyc_per_k))
        .add("predicted_flop_per_cyc", jnum(s.predicted_flop_per_cyc))
        .str();
}

inline std::string profile_json(const SiliconPhysicsProfile& p) {
    JArr sweep;
    for (const auto& pt : p.load_bw_sweep) {
        sweep.add(JObj().add("bytes", jnum(pt.bytes)).add("bytes_per_cyc", jnum(pt.bytes_per_cyc)).add("gb_per_s", jnum(pt.gb_per_s)).str());
    }
    JArr probes;
    for (const auto& u : p.probe_units) {
        probes.add(JObj()
                       .add("name", jstr(u.name))
                       .add("code_bytes", jnum(u.code_bytes))
                       .add("inst_count", jnum(u.inst_count))
                       .add("spill_frame", jbool(u.spill_frame))
                       .add("verdict", jstr(u.verified ? "VERIFIED" : "REJECTED"))
                       .add("sha256_code", jstr(u.sha256_code))
                       .str());
    }
    return JObj()
        .add("schema", jstr("jot.silicon_probe/1"))
        .add("vendor", jstr(p.vendor))
        .add("brand", jstr(p.brand))
        .add("p_cores", jnum(p.p_cores))
        .add("e_cores", jnum(p.e_cores))
        .add("logical_cpus", jnum(p.logical_cpus))
        .add("hybrid", jbool(p.hybrid))
        .add("pinned_cpu", jnum(p.pinned_cpu))
        .add("pinned_efficiency_class", jnum(p.pinned_efficiency_class))
        .add("cache_leaf", jstr(p.cache_leaf))
        .add("l1d_bytes", jnum(p.l1d_bytes))
        .add("l2_bytes", jnum(p.l2_bytes))
        .add("l3_bytes", jnum(p.l3_bytes))
        .add("cache_line_bytes", jnum(uint64_t(p.cache_line_bytes)))
        .add("l1d_ways", jnum(uint64_t(p.l1d_ways)))
        .add("l2_ways", jnum(uint64_t(p.l2_ways)))
        .add("l3_ways", jnum(uint64_t(p.l3_ways)))
        .add("isa", JObj()
                        .add("avx2", jbool(p.avx2))
                        .add("fma3", jbool(p.fma3))
                        .add("bmi1", jbool(p.bmi1))
                        .add("bmi2", jbool(p.bmi2))
                        .add("avx512f_hw", jbool(p.avx512f_hw))
                        .add("avx512_os_enabled", jbool(p.avx512_os_enabled))
                        .add("ymm_os_enabled", jbool(p.ymm_os_enabled))
                        .add("xcr0", jnum(p.xcr0))
                        .str())
        .add("tsc_ghz", jnum(p.tsc_ghz))
        .add("core_ghz", jnum(p.core_ghz))
        .add("fma_latency_cyc", jnum(p.fma_latency_cyc))
        .add("peak_fma_flop_per_cyc", jnum(p.peak_fma_flop_per_cyc))
        .add("inferred_fma_ports", jnum(p.inferred_fma_ports))
        .add("load_bw_sweep", sweep.str())
        .add("load_buffer_locked", jbool(p.load_buffer_locked))
        .add("l1d_bw_b_per_cyc", jnum(p.l1d_bw_b_per_cyc))
        .add("l2_bw_b_per_cyc", jnum(p.l2_bw_b_per_cyc))
        .add("l3_bw_b_per_cyc", jnum(p.l3_bw_b_per_cyc))
        .add("dram_bw_gb_s", jnum(p.dram_bw_gb_s))
        .add("probe_units", probes.str())
        .add("recommended_silicon", jstr(recommend_silicon_target(p.vendor, p.l1d_bytes, p.avx512_os_enabled)))
        .add("gemm_blocking", JObj()
                                  .add("mr", jnum(uint64_t(p.gemm_mr)))
                                  .add("nr", jnum(uint64_t(p.gemm_nr)))
                                  .add("kc", jnum(uint64_t(p.gemm_kc)))
                                  .add("mc", jnum(uint64_t(p.gemm_mc)))
                                  .add("nc", jnum(uint64_t(p.gemm_nc)))
                                  .add("rationale", jstr(p.blocking_rationale))
                                  .str())
        .add("elapsed_ms", jnum(p.elapsed_ms))
        .str();
}

inline void print_profile(const SiliconPhysicsProfile& p) {
    say("  [probe]   {} | {}  P-cores={} E-cores={} logical={} hybrid={}  pinned cpu {} (EfficiencyClass={})", p.vendor, p.brand,
        p.p_cores, p.e_cores, p.logical_cpus, p.hybrid ? "yes" : "no", p.pinned_cpu, p.pinned_efficiency_class);
    say("  [cache]   ({}) L1D {} KiB ({}-way, {} B lines) | L2 {:.2f} MiB ({}-way) | L3 {:.2f} MiB ({}-way)", p.cache_leaf,
        p.l1d_bytes / 1024, p.l1d_ways, p.cache_line_bytes, double(p.l2_bytes) / (1 << 20), p.l2_ways, double(p.l3_bytes) / (1 << 20),
        p.l3_ways);
    say("  [isa]     avx2={} fma3={} bmi1={} bmi2={} avx512f_hw={} avx512_os_enabled={} (XCR0=0x{:x})", p.avx2, p.fma3, p.bmi1, p.bmi2,
        p.avx512f_hw, p.avx512_os_enabled, p.xcr0);
    for (const auto& u : p.probe_units) {
        say("  [tcb]     {:<22} {}  code={:>4} B insts={:>3} spill_frame={} sha256={}..", u.name, u.verified ? "VERIFIED" : "REJECTED",
            u.code_bytes, u.inst_count, u.spill_frame ? "yes" : "no", u.sha256_code.substr(0, 16));
    }
    say("  [physics] core {:.3f} GHz (TSC {:.4f} GHz) | FMA latency {:.2f} cyc | FMA peak {:.2f} FLOP/cyc -> {} FMA port(s)", p.core_ghz,
        p.tsc_ghz, p.fma_latency_cyc, p.peak_fma_flop_per_cyc, p.inferred_fma_ports);
    for (const auto& pt : p.load_bw_sweep) {
        say("  [load_bw] {:>9} KiB  {:>7.2f} B/cyc  {:>8.1f} GB/s", pt.bytes / 1024, pt.bytes_per_cyc, pt.gb_per_s);
    }
    say("  [load_bw] summary: L1D {:.1f} B/cyc | L2 {:.1f} B/cyc | L3 {:.1f} B/cyc | DRAM {:.1f} GB/s (buffer {})", p.l1d_bw_b_per_cyc,
        p.l2_bw_b_per_cyc, p.l3_bw_b_per_cyc, p.dram_bw_gb_s, p.load_buffer_locked ? kMemLockName : "unlocked");
    say("  [blocking] MR={} NR={} kc={} mc={} nc={}  ({})", p.gemm_mr, p.gemm_nr, p.gemm_kc, p.gemm_mc, p.gemm_nc, p.blocking_rationale);
    say("  [probe]   elapsed {:.1f} ms", p.elapsed_ms);
}

// =====================================================================================
// build (Phase 2.5 Slice 2.5C: standalone AOT native artifacts, zero external assembler / linker)
// =====================================================================================
inline std::string hybrid_schema_tag() { return std::string(kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' '))); }
static_assert(kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' ')) == aot::detail::kExeHybridSchema,
              "the executable emitter must require the provenance of this build's hybrid verifier");

// EmitInput of a TCB-certified (JOT-CERT/6) x86-64 pipeline; `hybrid_verified` is the JOT-HYBRID/8 verdict on the same bytes.
inline aot::EmitInput aot_input_x86(const Pipeline& P, bool hybrid_verified) {
    aot::EmitInput in;
    in.arch = aot::Arch::X86_64;
    in.unit_name = P.irc.contract.unit.empty() ? P.kernel.unit_name : P.irc.contract.unit;
    in.ir = &P.ir;
    in.contract = P.irc.contract;
    in.code = P.kernel.code;
    in.ir_root = P.merkle;
    in.sha256_code = P.cert.sha256_code;
    in.cert_digest = P.cert.cert_digest;
    in.cert_schema = std::string(kCertSchema);
    in.hybrid_schema = hybrid_schema_tag();
    in.verified = P.ok() && hybrid_verified;
    in.uses_cap_gate = P.cert.uses_cap_gate;
    in.cap_slot_offset = P.cert.uses_cap_gate ? size_t(P.cert.cap_slot_offset) : 0;
    in.max_stack_bytes = P.cert.call_graph_max_stack;
    for (const ParallelSlot& w : P.cert.parallel_workers) {  // Phase 4.4B: kParallelTable (0 offset: rejected by the emitter)
        const uint64_t off = w.span < P.cert.fn_spans.size() ? P.cert.fn_spans[w.span].offset : 0;
        in.parallel.push_back(aot::exe::ParallelRow{off, w.in_bytes, w.out_bytes});
    }
    for (uint32_t sp : P.irc.contract.ffi_cb_spans) {  // v0.5.0 (P-3): user @fn offsets for cap.ffi_callback_addr
        const uint32_t off = sp < P.cert.fn_spans.size() ? P.cert.fn_spans[sp].offset : 0u;
        in.ffi_cb_offsets.push_back(off);
    }
    return in;
}

// EmitInput of an ARM64 unit certified by the ARM64 Minimal TCB (JOT-ARM64-CERT/1 leaf or /2 frame / call-graph policy).
inline aot::EmitInput aot_input_arm64(const UnitIR& ir, const IrCheckResult& irc, const Arm64CompiledUnit& u, const Arm64Certificate& c) {
    aot::EmitInput in;
    in.arch = aot::Arch::Arm64;
    in.unit_name = irc.contract.unit.empty() ? u.unit_name : irc.contract.unit;
    in.ir = &ir;
    in.contract = irc.contract;
    in.code = u.code;
    in.ir_root = c.sha256_ir;
    in.sha256_code = c.sha256_code;
    in.cert_digest = c.cert_digest;
    in.cert_schema = arm64_cert_schema(c);
    in.verified = irc.ok && c.verified && c.diagnostics.empty() && c.sha256_ir == merkle_root(ir);
    return in;
}

// Writes every file or none. Targets are validated first (an existing target must be a regular file, its directory must
// exist); every file is then staged to a sibling temporary and checked; only when all of them are complete are they
// committed. A commit moves each existing target aside to a sibling backup before renaming its temporary over it, so a
// failure at ANY rename rolls back every earlier one: newly installed outputs are removed, replaced ones restored from
// their backups. No temporary or backup survives either outcome. `executable`: files[0] is a program (mode 0755 on POSIX).
inline std::expected<void, std::string> write_files_atomically(const std::vector<std::pair<std::filesystem::path, std::string>>& files, bool executable = false) {
    namespace fs = std::filesystem;
    for (const auto& file : files) {
        const fs::path& path = file.first;
        std::error_code ec;
        const fs::file_status st = fs::symlink_status(path, ec);
        if (fs::exists(st) && !fs::is_regular_file(st)) {
            return std::unexpected(std::format("output '{}' exists and is not a regular file", path.string()));
        }
        const fs::path dir = fs::absolute(path, ec).parent_path();
        if (ec || !fs::is_directory(dir, ec)) return std::unexpected(std::format("output directory of '{}' does not exist", path.string()));
    }
#ifdef _WIN32
    static_cast<void>(executable);
#endif
    // Phase 4.7.5B: the names of the temporaries and backups carry 64 bits of the toolchain's CSPRNG (never a predictable
    // generator), and every temporary is created exclusively (CREATE_NEW / O_CREAT | O_EXCL | O_NOFOLLOW): a file or a
    // symbolic link planted at that name makes the build fail instead of being written through
    uint64_t tag = 0;
    {
        std::array<uint8_t, 8> r{};
        if (!os_random(r)) return std::unexpected(std::string("no random numbers for the temporary file names"));
        std::memcpy(&tag, r.data(), 8);
    }
    auto create_new = [](const fs::path& p, const std::string& bytes) -> bool {
#ifdef _WIN32
        const HANDLE h = CreateFileW(p.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        size_t done = 0;
        while (done < bytes.size()) {
            DWORD put = 0;
            const DWORD n = DWORD(std::min<size_t>(bytes.size() - done, size_t(1) << 30));
            if (!WriteFile(h, bytes.data() + done, n, &put, nullptr) || put == 0) break;
            done += put;
        }
        if (CloseHandle(h) != 0 && done == bytes.size()) return true;
        DeleteFileW(p.c_str());  // created here, so ours to remove
        return false;
#else
        const int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0666);
        if (fd < 0) return false;
        size_t done = 0;
        while (done < bytes.size()) {
            const ssize_t put = ::write(fd, bytes.data() + done, bytes.size() - done);
            if (put < 0 && errno == EINTR) continue;
            if (put <= 0) break;
            done += size_t(put);
        }
        if (::close(fd) == 0 && done == bytes.size()) return true;
        ::unlink(p.c_str());  // created here, so ours to remove
        return false;
#endif
    };
    std::vector<fs::path> tmps, baks;
    auto remove_all = [](const std::vector<fs::path>& ps) {
        std::error_code ec;
        for (const fs::path& t : ps) {
            if (!t.empty()) fs::remove(t, ec);
        }
    };
    for (size_t i = 0; i < files.size(); ++i) {
        const auto& [path, bytes] = files[i];
        fs::path tmp = path;
        tmp += std::format(".jot-tmp-{:016x}-{}", tag, i);
        if (!create_new(tmp, bytes)) {  // a name that already existed is not ours to remove
            remove_all(tmps);
            return std::unexpected(std::format("cannot write '{}'", path.string()));
        }
        tmps.push_back(tmp);
        std::error_code ec;
        if (fs::file_size(tmp, ec) != bytes.size() || ec) {
            remove_all(tmps);
            return std::unexpected(std::format("short write to '{}'", path.string()));
        }
#ifndef _WIN32
        if (executable && i == 0) {
            fs::permissions(tmp, fs::perms(0755), ec);
            if (ec) {
                remove_all(tmps);
                return std::unexpected(std::format("cannot make '{}' executable: {}", path.string(), ec.message()));
            }
        }
#endif
    }
    // commit: [backup existing target] -> rename temporary over it; any failure undoes steps 0..i-1 in reverse
    baks.assign(files.size(), fs::path());
    std::vector<char> installed(files.size(), 0);
    auto rollback = [&](size_t upto) {
        std::error_code ec;
        for (size_t j = upto; j-- > 0;) {
            if (installed[j]) fs::remove(files[j].first, ec);
            if (!baks[j].empty()) fs::rename(baks[j], files[j].first, ec);
        }
        remove_all(tmps);
        remove_all(baks);
    };
    for (size_t i = 0; i < files.size(); ++i) {
        const fs::path& target = files[i].first;
        std::error_code ec;
        if (fs::exists(fs::symlink_status(target, ec))) {
            fs::path bak = target;
            bak += std::format(".jot-bak-{:016x}-{}", tag, i);
            fs::rename(target, bak, ec);
            if (ec) {
                rollback(i);
                return std::unexpected(std::format("cannot move the existing '{}' aside: {}", target.string(), ec.message()));
            }
            baks[i] = bak;
        }
        fs::rename(tmps[i], target, ec);
        if (ec) {
            rollback(i + 1);
            return std::unexpected(std::format("cannot move the artifact into place at '{}': {}", target.string(), ec.message()));
        }
        installed[i] = 1;
    }
    remove_all(baks);
    return {};
}

inline std::string superopt_json(const SuperoptReport& r, bool recertified, const HybridVerifyReport* wh) {
    JArr cands;
    for (size_t i = 0; i < r.top_candidates.size(); ++i) {
        const SuperoptCandidate& c = r.top_candidates[i];
        cands.add(JObj()
                      .add("selected_as", jstr(c.selected_as))
                      .add("schedule", schedule_json(c.sched))
                      .add("code_bytes", jnum(c.code_bytes))
                      .add("hot_loop_bytes", jnum(c.hot_loop_bytes))
                      .add("uops_per_iter", jnum(uint64_t(c.uops_per_iter)))
                      .add("lb_cyc_per_k", jnum(c.lb_cyc_per_k))
                      .add("predicted_cyc_per_k", jnum(c.sim_cyc_per_k))
                      .add("predicted_flop_per_cyc", jnum(c.predicted_flop_per_cyc))
                      .add("measured_cyc_per_k", jnum(c.measured_cyc_per_k))
                      .add("measured_flop_per_cyc", jnum(c.measured_flop_per_cyc))
                      .add("max_rel_err", jnum(c.max_rel_err))
                      .add("verified", jbool(c.verified))
                      .add("numerics_ok", jbool(c.numerics_ok))
                      .add("hybrid_checked", jbool(c.hybrid_checked))
                      .add("hybrid_verified", jbool(c.hybrid_verified))
                      .add("winner", jbool(int(i) == r.winner_index))
                      .add("note", jstr(c.note))
                      .str());
    }
    return JObj()
        .add("schema", jstr("jot.superopt/1"))
        .add("model", JObj()
                          .add("fma_ports", jnum(r.model.fma_ports))
                          .add("load_ports", jnum(r.model.load_ports))
                          .add("alu_ports", jnum(r.model.alu_ports))
                          .add("uop_width", jnum(r.model.uop_width))
                          .add("fma_lat", jnum(r.model.fma_lat))
                          .add("load_lat", jnum(r.model.load_lat))
                          .add("window", jnum(r.model.window))
                          .str())
        .add("candidates_total", jnum(r.candidates_total))
        .add("candidates_evaluated", jnum(r.candidates_evaluated))
        .add("candidates_pruned", jnum(r.candidates_pruned))
        .add("prune_factor", jnum(r.prune_factor))
        .add("best_sim_cyc_per_k", jnum(r.best_sim_cyc_per_k))
        .add("kc", jnum(uint64_t(r.kc)))
        .add("live_k", jnum(uint64_t(r.live_k)))
        .add("static_ms", jnum(r.static_ms))
        .add("live_ms", jnum(r.live_ms))
        .add("top_candidates", cands.str())
        .add("winner", JObj()
                           .add("schedule", schedule_json(r.winner))
                           .add("plan", jstr(schedule_str(r.winner)))
                           .add("code_size", jnum(uint64_t(r.winner_kernel.code.size())))
                           .add("sha256_code", jstr(to_hex(r.winner_cert.sha256_code)))
                           .add("cert_digest", jstr(to_hex(r.winner_cert.cert_digest)))
                           .add("measured_flop_per_cyc",
                                jnum(r.winner_index >= 0 ? r.top_candidates[size_t(r.winner_index)].measured_flop_per_cyc : 0.0))
                           .add("recertified", jbool(recertified))
                           .add("hybrid", wh ? hybrid_brief_json(*wh) : std::string("null"))
                           .str())
        .str();
}

// ---- implemented in jot_bench.cpp ----------------------------------------------------------------------------------------
// jot bench [examples-dir] [--json]: every CPU section (Phase 0 .. S3); exit 0 all checks passed, 3 a check failed
int cmd_bench(const std::filesystem::path& examples, bool json);
// jot bench --gpu [examples-dir] [--json]: PTX certification, emulator / CPU / live CUDA parity and timings
int cmd_bench_gpu(const std::filesystem::path& examples, bool json);
// jot bench --io-ring [--json]: sync vs async ring vs fixed-buffer zero-copy async ring (1T & 4T)
int cmd_bench_io_ring(bool json);

}  // namespace jot_cli
