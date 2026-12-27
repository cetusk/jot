// jot_projector.hpp -- Human-View Projector (namespace jot)
//
// ONE-WAY audit compiler: UnitIR + the compiled x86-64 / ARM64 kernels + their Minimal TCB
// certificates  ->  a human-readable inspection report (Text, Markdown or strict JSON).
// Nothing produced here is ever parsed back or fed into compilation: canonical `.jots` stays
// the single source of truth (comment-free), and this view is derived, deterministic output.
//
// Report sections
//   1. Audit header & verification badges: unit, IR Merkle root, cap.grant, fp.mode, frame
//      mode, TCB verdict (+ 3-Tier Hybrid verdict for x86-64), code size, instruction count.
//   2. Decompiled C++23 / mathematical pseudocode reconstructed from @axiom (signature,
//      __restrict / alignment / sealed preconditions, Higham postconditions), @topology and
//      the @wave SSA statements and loops.
//   3. Register live-range timeline computed from the TCB's OWN decode (x86-64: TCB listing +
//      hv::recover_operands; ARM64: Arm64DecodedInst register masks): first_pc, last_pc, uses,
//      ASCII live bar, peak simultaneous live GPR / SIMD registers, spills.
//   4. Execution-port utilisation & roofline of the hot loop: Golden Cove ports (P0/P1 FMA/Vec,
//      P2/P3/P10 Load, P4/P7/P8/P9 Store, P0156 ALU/Branch) or Neoverse V2 pipes (V0/V1 ASIMD,
//      L0/L1 Load, S0/S1 Store, I0..I3 Int), bottleneck, theoretical II, DSB / MOP-cache fit.
//      (A throughput-bound static model at the spec's port-group abstraction: not a cycle simulator.)
//   5. Bidirectional Silicon Provenance Map: PC | Bytes | TCB Disasm | L2 @wave | L0 @axiom.
//   6. Cross-ISA comparison (ProjectArch::Both): x86_64.avx2_golden_cove vs
//      arm64.neon_neoverse_v2, both synthesised from the identical L0/L1/L2 IR.
//
// Phase 2.2 (docs/PHASE_2_2_SPEC.md): wave.if / wave.else -> if / else, wave.switch -> switch / case / break /
// default, wave.while -> `for (uint64_t _step = 0; _step < max_steps; ++_step) { if (!(cond)) break; ... }`,
// udiv / urem / sdiv / srem.checked -> explicit zero (and INT_MIN / -1) fallback expressions, @module @fn helpers
// as C++23 functions before the entry, an abi.spill_frame header badge (saved GPRs / XMMs, frame, scratch,
// spills) and a "Static Call Graph & Stack Bound" table (text / Markdown / JSON). uop.lower(wave_ssa) units are
// compiled with compile_wave_unit() so the TCB certifies the @module FunctionSpans.
//
// Phase 2.4 (docs/PHASE_2_4_SPEC.md): @cap.grant(...) and the cap.* operations are projected into C++23 audit code (a
// `namespace cap` surface of the used operations, each call annotated with its CapOpId / required capability and the
// __jot_cap_gate path; cap.watchdog_poll() as the plain load of *ctx->watchdog_flag), and a "Capability & Watchdog Audit
// Table" (text / Markdown / JSON "phase2_4") lists granted vs statically used capabilities, unused grants, the gate offset
// and its read-only dispatch slot, gate call sites (+48 B each), IR / machine poll counts and the sandbox policy the host
// must supply. ARM64 reports Phase 2.4 capability units as unavailable (x86-64 Win64 gate / KernelCtx only).
//
// Phase 2.5 (docs/PHASE_2_5_SPEC.md): the ARM64 view goes through the unified dispatcher compile_arm64_unit(): the six
// Phase 2.0 template kernels keep their hand-derived lowering, every other pure @wave unit / @module (Phase 2.1 / 2.2 /
// 2.3 stdlib: 14 units) compiles through the generic @wave SSA -> AArch64 NEON compiler and is certified by the ARM64
// Minimal TCB under its Arm64VerifyPolicy (JOT-ARM64-CERT/2: AAPCS64 structured spill frame, bl call graph, depth and
// stack bound). The view projects the TCB listing (live ranges, Neoverse V2 port model of the innermost hot loop,
// provenance), the AAPCS64 frame / call-graph table and an emulator run on the certified AArch64 emulator over the
// hybrid verifier's input classes, compared with the @wave reference interpreter where it covers the unit. Only
// x86-64-only units stay "unavailable": the filter_gt_f32* / gemm_micro_6x16_f32 templates and the Phase 2.4
// capability / watchdog units.
//
// Phase 4.2 (docs/PHASE_4_2_SPEC.md): project_ptx_unit() is the `--arch ptx` view (and the default view of GPU-native
// units): JOT-PTX-CERT/1 badges, kernel parameters, the CTA shared-memory layout, the hazard / proof table (barrier
// uniformity, 32-bank conflict way, register / shared budgets, GPU WCET), deterministic emulator smoke runs, the certified
// PTX listing and its provenance (PTX line -> @wave statement). Text, Markdown or strict JSON.
#pragma once

#include "jot_arm64_encoder.hpp"
#include "jot_arm64_tcb.hpp"
#include "jot_arm64_wave_compiler.hpp"
#include "jot_hybrid_verify.hpp"
#include "jot_ir.hpp"
#include "jot_ptx_compiler.hpp"
#include "jot_tcb.hpp"
#include "jot_x64_encoder.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace jot {

enum class ProjectArch { X86_64, Arm64, Both };
enum class ProjectFormat { Text, Markdown, Json };

struct ProjectOptions {
    ProjectArch arch = ProjectArch::X86_64;
    bool run_hybrid = true;         // x86-64: run the 3-Tier Hybrid verifier for the badge
    bool run_emulator = true;       // ARM64: emulator parity (templates: validate_arm64_unit; generic: @wave reference)
    size_t max_provenance_rows = 0; // 0 = every instruction
};

struct LiveRange {
    std::string reg;
    bool simd = false;
    size_t first_pc = 0, last_pc = 0;
    size_t uses = 0;
    std::string bar;
};

struct PortRow {
    std::string group;   // "P0/P1"
    std::string cls;     // "FMA/Vec"
    uint32_t ports = 1;  // parallel ports in the group
    uint32_t uops = 0;
    double cycles = 0;   // uops / ports
};

struct ProjectorPortModel {
    std::string machine;
    size_t loop_offset = 0, loop_bytes = 0, loop_insts = 0;
    uint32_t fused_uops = 0;
    uint32_t frontend_width = 0;
    std::vector<PortRow> rows;
    std::string bottleneck;
    double ii_cycles = 0;
    double flops_per_iter = 0, bytes_per_iter = 0;
    double flops_per_cycle = 0, bytes_per_cycle = 0, intensity = 0;
    bool frontend_fit = true;
    std::string frontend_note;
};

struct ProvRow {
    size_t pc = 0;
    std::string bytes;
    std::string disasm;
    std::string l2;
    std::string l0;
};

struct CallGraphRow {
    std::string name;
    bool entry = false;
    uint32_t offset = 0, size = 0;
    uint32_t frame_bytes = 0, scratch_bytes = 0;
    uint32_t saved_gprs = 0, saved_xmms = 0;  // x86-64: Win64 GPR / XMM bits; arm64: x<r> / d<r> bits
    int spills = 0;            // -1: not attributed per function (ARM64 @module: the unit total is in ArchView::spill_count)
    uint32_t stack_bytes = 0;  // transitive worst case below the return address
    std::string stack_bound;   // proof.stack_bound(B) ("-" for the entry)
    uint32_t depth = 0;
    std::vector<std::string> callees;
};

struct ArchView {
    std::string arch;    // "x86_64" | "arm64"
    std::string target;  // "x86_64.avx2_golden_cove" | "arm64.neon_neoverse_v2"
    bool available = false;
    std::string unavailable_reason;
    std::string lowering;
    std::string abi;
    std::string frame_mode;
    size_t code_bytes = 0, inst_count = 0;
    uint32_t vector_width_f32 = 0;
    bool tcb_verified = false;
    std::vector<Diagnostic> tcb_diagnostics;
    std::string cert_digest;
    std::string hybrid_verdict;  // x86-64 only
    std::vector<std::string> hybrid_tiers;
    // Phase 4.7C (jot view --explain): every discharged obligation of each tier, the Tier 2 access witnesses and the
    // certificate's WCET breakdown (explanation side tables; never verdict inputs)
    std::vector<std::pair<std::string, std::vector<std::string>>> hybrid_proofs;  // (tier name, proofs)
    std::vector<ExplainWitness> witnesses;
    std::vector<VerificationCertificate::WcetBreakdown> wcet_breakdown;
    std::vector<LiveRange> live;
    size_t gprs_used = 0, simd_used = 0, peak_gpr = 0, peak_simd = 0, spills = 0;
    ProjectorPortModel ports;
    std::vector<ProvRow> provenance;
    std::string emulator;  // parity status
    // Phase 2.2 (x86-64 uop.lower(wave_ssa) units): abi.spill_frame summary (TCB certificate) and the
    // static call graph (compiler per-function frames; depth / max stack re-derived by the TCB).
    std::string spill_decl;  // abi.spill_frame(..) as declared, "" if none
    bool spill_frame = false;
    uint32_t saved_gprs = 0, saved_xmms = 0;  // x86-64: Win64 GPR / XMM bits; arm64: x<r> / d<r> bits (JOT-ARM64-CERT/2)
    uint32_t frame_bytes = 0, scratch_bytes = 0;
    int spill_count = 0;
    bool call_graph = false;  // Static Call Graph & Stack Bound section present
    std::string call_graph_decl;  // abi.call_graph(..) as declared, "" if none
    uint32_t cg_depth = 0, cg_max_stack = 0;            // TCB-certified (cert.call_graph_*)
    uint32_t cg_entry_depth = 0, cg_entry_stack = 0;    // compiler's static bound for the entry
    std::vector<CallGraphRow> cg_rows;
};

struct CrossIsaRow {
    std::string metric, x86, arm;
};

// Phase 2.3: the ScopedVaArena contract of a container unit, as parsed by the Minimal TCB (verify_ir's IrContract).
struct Phase23Meta {
    bool present = false;  // any req arena.reserve_va / proof.borrow / proof.pow2 / proof.bounds
    struct Arena {
        std::string region, elem;
        uint64_t max_bytes = 0;
        uint32_t align = 0;
    };
    std::vector<Arena> arena;
    std::vector<std::pair<std::string, bool>> borrows;  // (region, exclusive)
    std::vector<std::string> pow2;
    size_t bounds = 0;  // proof.bounds witnesses (@wave + @fn bodies)
};

// Phase 2.4: the capability / watchdog facts of a unit (IR: @cap.grant + cap.* ops; x86-64: TCB certificate + machine code).
struct Phase24Meta {
    bool present = false;   // a non-empty @cap.grant, any cap.* operation, or a __jot_cap_gate in the code
    uint32_t granted = 0;   // @cap.grant mask (TCB parse_cap_grant)
    uint32_t used = 0;      // statically used capabilities (cap.* operations incl. cap.watchdog_poll)
    struct Op {
        std::string name;    // "fs_read"
        uint32_t op_id = 0;  // CapOpId (0: cap.watchdog_poll, no gate)
        uint32_t cap = 0;    // required capability bit
        size_t sites = 0;    // IR occurrences
    };
    std::vector<Op> ops;
    size_t io_sites = 0, polls_ir = 0;
    // x86-64 (TCB certificate + decoded machine code); mc == false when the x86-64 view is unavailable
    bool mc = false;
    uint32_t cert_granted = 0, cert_used = 0;
    bool cert_watchdog = false, gate = false;
    uint32_t gate_offset = 0, slot_offset = 0;
    size_t code_bytes = 0, gate_calls = 0, polls_mc = 0;
    std::vector<uint32_t> gate_ops;  // `mov ecx, <CapOpId>` of each gate call, in code order
    std::string unused_note;
    std::vector<std::string> sandbox;  // host sandbox policy requirements
};

// Phase 4.1A: req proof.zero_alloc() / req proof.wcet_cycles(N) and the Minimal TCB's machine-code bound.
struct RealTimeMeta {
    bool zero_alloc = false;
    uint64_t budget = 0;      // declared cycles (0: no proof.wcet_cycles)
    uint32_t granted = 0;     // @cap.grant mask
    bool analysed = false;    // the x86-64 code was certified (view available)
    uint64_t upper = 0;       // proven worst-case cycles (0: none derivable)
    bool arm64_analysed = false;  // Phase 4.2.5: the ARM64 code was certified under JOT-ARM64-CERT/2 (view available)
    uint64_t arm64_upper = 0;     // its proven worst-case cycles (0: none derivable)
    std::vector<std::pair<std::string, std::string>> bounds;  // u64 parameter -> largest value the proof assumes
    bool present() const { return zero_alloc || budget != 0; }
    bool caps_ok() const { return (granted & ~kRtAllowedCaps) == 0; }
    double headroom() const { return budget == 0 ? 0.0 : 100.0 * (double(budget) - double(upper)) / double(budget); }
};

struct ProjectionReport {
    std::string unit;
    std::string merkle_root;
    std::string cap_grant;
    std::string fp_mode;
    std::string ir_verdict;
    std::vector<Diagnostic> ir_diagnostics;
    std::string pseudocode;
    // Phase 2.1: @type struct / enum layouts (parse_and_verify_types) -- byte-exact, shared by every arch
    bool types_ok = true;
    TypeRegistry types;
    std::vector<TypeDiagnostic> type_diagnostics;
    Phase23Meta p23;
    Phase24Meta p24;
    RealTimeMeta rt;
    std::vector<ArchView> arches;
    std::vector<CrossIsaRow> cross;
};

namespace proj_detail {

inline std::string_view trim(std::string_view s) {
    while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
    while (!s.empty() && s.back() == ' ') s.remove_suffix(1);
    return s;
}

inline std::string replace_all(std::string s, std::string_view from, std::string_view to) {
    size_t p = 0;
    while ((p = s.find(from, p)) != std::string::npos) {
        s.replace(p, from.size(), to);
        p += to.size();
    }
    return s;
}

inline bool is_alpha(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }

// Drops SSA sigils and turns dotted op names (load.vec, idx.align_down) into C++ identifiers.
inline bool cpp_keyword(std::string_view w) {
    static constexpr std::string_view kKw[] = {
        "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break", "case", "catch", "char", "char8_t",
        "char16_t", "char32_t", "class", "compl", "concept", "const", "consteval", "constexpr", "constinit", "const_cast", "continue",
        "co_await", "co_return", "co_yield", "decltype", "default", "delete", "do", "double", "dynamic_cast", "else", "enum", "explicit",
        "export", "extern", "false", "float", "for", "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace", "new",
        "noexcept", "not", "not_eq", "nullptr", "operator", "or", "or_eq", "private", "protected", "public", "register",
        "reinterpret_cast", "requires", "return", "short", "signed", "sizeof", "static", "static_assert", "static_cast", "struct",
        "switch", "template", "this", "thread_local", "throw", "true", "try", "typedef", "typeid", "typename", "union", "unsigned",
        "using", "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq"};
    return std::ranges::find(kKw, w) != std::end(kKw);
}

inline std::string cppize(std::string s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '%') {
            // an SSA name that spells a C++ keyword (%short, %default, ..) becomes `short_`, `default_`, ..
            size_t e = i + 1;
            while (e < s.size() && (is_alpha(s[e]) || (s[e] >= '0' && s[e] <= '9'))) ++e;
            const std::string_view w(s.data() + i + 1, e - i - 1);
            if (cpp_keyword(w)) {
                out += w;
                out += '_';
                i = e - 1;
            }
            continue;
        }
        if (c == '.' && i > 0 && i + 1 < s.size() && is_alpha(s[i - 1]) && is_alpha(s[i + 1])) {
            out.push_back('_');
            continue;
        }
        out.push_back(c);
    }
    return out;
}

inline std::string cpp_type(std::string_view t) {
    t = trim(t);
    // Phase 2.1 scalar set (jot_types.hpp): bool, i8..i64, u8..u64, f32, f64
    static constexpr std::pair<std::string_view, std::string_view> kScalars[] = {
        {"bool", "bool"},     {"i8", "int8_t"},     {"i16", "int16_t"},   {"i32", "int32_t"}, {"i64", "int64_t"}, {"u8", "uint8_t"},
        {"u16", "uint16_t"}, {"u32", "uint32_t"}, {"u64", "uint64_t"}, {"f32", "float"},   {"f64", "double"}};
    for (const auto& [j, c] : kScalars) {
        if (t == j) return std::string(c);
    }
    if (t.starts_with("mask<") && t.ends_with(">")) return std::format("mask<{}>", trim(t.substr(5, t.size() - 6)));  // lane mask (MSB per lane)
    if (t.starts_with("v<") && t.ends_with(">")) {
        const std::string_view in = t.substr(2, t.size() - 3);
        const size_t comma = in.find(',');
        if (comma != std::string_view::npos) {
            return std::format("vec<{}, {}>", cpp_type(in.substr(comma + 1)), trim(in.substr(0, comma)));
        }
    }
    return std::string(t);
}

struct ParamInfo {
    std::string name, type, cpp, note;
};

inline std::string region_cpp(const std::string& type, bool restrict_ptr, std::string& note) {
    const bool mut = type.starts_with("region_mut<");
    const size_t open = type.find('<');
    std::string inner = type.substr(open + 1, type.size() - open - 2);
    auto parts = arm64_compile::split_top(inner);
    std::string elem = parts.empty() ? "?" : parts[0];
    const std::string extent = parts.size() > 1 ? parts[1] : "?";
    std::string ctype = "float";
    if (elem.starts_with("csr_ptr<")) {
        ctype = "uint32_t";
        note = std::format("[{}] CSR row pointers into {}", extent, elem.substr(8, elem.size() - 9));
    } else if (elem.starts_with("index<")) {
        ctype = "uint32_t";
        note = std::format("[{}] indices into {}", extent, elem.substr(6, elem.size() - 7));
    } else {
        ctype = cpp_type(elem);
        note = std::format("[{}]", extent);
    }
    return std::format("{}{}*{}", mut ? "" : "const ", ctype, restrict_ptr ? " __restrict" : "");
}

// ---- Phase 2.1: @type struct / enum projected as C++23 aggregates with layout static_asserts ----------
inline std::string project_types(const TypeRegistry& reg) {
    std::string o;
    auto pad = [&](size_t& cur, size_t to, size_t& n, size_t depth) {
        if (to > cur) {
            o += std::string(depth * 4, ' ') + std::format("std::byte _pad{}[{}];\n", n++, to - cur);
            cur = to;
        }
    };
    auto emit_struct = [&](const StructDecl& sd) {
        o += std::format("struct alignas({}) {} {{\n", sd.align, sd.name);
        std::vector<const StructField*> fs;
        for (const StructField& f : sd.fields) fs.push_back(&f);
        std::ranges::sort(fs, {}, [](const StructField* f) { return f->offset; });
        size_t cur = 0, np = 0;
        for (const StructField* f : fs) {
            pad(cur, f->offset, np, 1);
            o += std::format("    {} {};  // @offset({}), {} B\n", cpp_type(f->type_name), f->name, f->offset, f->size);
            cur = f->offset + f->size;
        }
        if ((cur + sd.align - 1) / sd.align * sd.align != sd.size) pad(cur, sd.size, np, 1);
        o += "};\n";
        std::string offs;
        for (const StructField& f : sd.fields) offs += std::format("{}offsetof({}, {}) == {}", offs.empty() ? "" : " && ", sd.name, f.name, f.offset);
        o += std::format("static_assert(sizeof({0}) == {1} && alignof({0}) == {2});  // layout size={1} align={2}\n", sd.name, sd.size, sd.align);
        if (!offs.empty()) o += std::format("static_assert({});\n", offs);
    };
    auto emit_enum = [&](const EnumDecl& ed) {
        const std::string tag_t = cpp_type(scalar_name(ed.tag_type));
        bool payload = false;
        for (const EnumVariant& v : ed.variants) payload |= !v.fields.empty();
        o += std::format("struct alignas({}) {} {{  // tagged union (@type enum)\n", ed.align, ed.name);
        std::string tags;
        for (const EnumVariant& v : ed.variants) tags += std::format("{}{} = {}", tags.empty() ? "" : ", ", v.name, v.tag);
        o += std::format("    enum class Tag : {} {{ {} }};\n", tag_t, tags);
        // members in offset order: tag at tag_offset, payload union at payload_offset
        struct Mem {
            size_t off, size;
            std::string text;
        };
        std::vector<Mem> mem{{ed.tag_offset, scalar_size(ed.tag_type), std::format("    Tag tag;  // @tag_offset({}), {} B\n", ed.tag_offset, scalar_size(ed.tag_type))}};
        if (payload) {
            size_t psize = 0, palign = 1;
            std::string u = "    union Payload {\n";
            for (const EnumVariant& v : ed.variants) {
                if (v.fields.empty()) {
                    u += std::format("        // {} @tag({}): no payload\n", v.name, v.tag);
                    continue;
                }
                u += std::format("        struct {{  // {} @tag({})\n", v.name, v.tag);
                std::vector<const EnumVariantField*> fs;
                for (const EnumVariantField& f : v.fields) fs.push_back(&f);
                std::ranges::sort(fs, {}, [](const EnumVariantField* f) { return f->offset; });
                size_t cur = 0, np = 0;
                for (const EnumVariantField* f : fs) {
                    if (f->offset > cur) u += std::format("            std::byte _pad{}[{}];\n", np++, f->offset - cur);
                    u += std::format("            {} {};  // payload+{}, {} B\n", cpp_type(f->type_name), f->name, f->offset, f->size);
                    cur = f->offset + f->size;
                }
                // a C++ struct is padded to its alignment: the union member occupies align_up(size, align) bytes
                const size_t va = std::max<size_t>(1, v.payload_align);
                u += std::format("        }} {};\n", v.name);
                psize = std::max(psize, (v.payload_size + va - 1) / va * va);
                palign = std::max(palign, va);
            }
            u += std::format("    }} payload;  // @payload_offset({})\n", ed.payload_offset);
            mem.push_back({ed.payload_offset, (psize + palign - 1) / palign * palign, u});
        }
        std::ranges::sort(mem, {}, &Mem::off);
        size_t cur = 0, np = 0;
        for (const Mem& m : mem) {
            pad(cur, m.off, np, 1);
            o += m.text;
            cur = m.off + m.size;
        }
        if ((cur + ed.align - 1) / ed.align * ed.align != ed.size) pad(cur, ed.size, np, 1);
        o += "};\n";
        o += std::format("static_assert(sizeof({0}) == {1} && alignof({0}) == {2});  // layout size={1} align={2}\n", ed.name, ed.size, ed.align);
        o += std::format("static_assert(offsetof({0}, tag) == {1}{2});  // tag_offset={1}{3}\n", ed.name, ed.tag_offset,
                         payload ? std::format(" && offsetof({}, payload) == {}", ed.name, ed.payload_offset) : std::string(),
                         std::format(" payload_offset={}", ed.payload_offset));
    };
    // Topological order: a by-value member type is complete (emitted) before every type that contains it.
    std::set<std::string> done, active;
    std::function<void(const std::string&)> visit = [&](const std::string& name) {
        if (done.contains(name) || active.contains(name)) return;  // cycles were rejected by the type verifier
        active.insert(name);
        if (const StructDecl* sd = reg.find_struct(name)) {
            for (const StructField& f : sd->fields) visit(f.type_name);
            emit_struct(*sd);
        } else if (const EnumDecl* ed = reg.find_enum(name)) {
            for (const EnumVariant& v : ed->variants) {
                for (const EnumVariantField& f : v.fields) visit(f.type_name);
            }
            emit_enum(*ed);
        }
        active.erase(name);
        if (reg.is_composite(name)) done.insert(name);
    };
    for (const StructDecl& sd : reg.structs) visit(sd.name);
    for (const EnumDecl& ed : reg.enums) visit(ed.name);
    return o;
}

// Readable C++ for the Phase 2.1 @wave ops (struct / enum field access, integer / bitwise / compare / select /
// cast ops). `regions` maps region parameter -> element type; nullopt: keep the generic op-call rendering.
inline std::optional<std::string> render_wave_op(std::string_view rhs, std::string_view def_type, const std::map<std::string, std::string>& regions) {
    rhs = trim(rhs);
    const size_t open = rhs.find('(');
    if (open == std::string_view::npos || rhs.back() != ')') return std::nullopt;
    const std::string name(rhs.substr(0, open));
    const std::string base = name.substr(0, name.find('<'));
    std::vector<std::string> a;
    for (const std::string& x : arm64_compile::split_top(rhs.substr(open + 1, rhs.size() - open - 2))) a.push_back(cppize(std::string(trim(x))));
    auto n = [&](size_t k) { return a.size() == k; };
    const std::string t = cpp_type(def_type);
    const bool scalar_def = !def_type.starts_with("v<") && !def_type.starts_with("mask<");
    // bit.shr is a LOGICAL shift and bit.sar an ARITHMETIC one, whatever the signedness of the type.
    if ((base == "bit.shr" || base == "bit.sar") && n(2) && scalar_def) {
        const bool sgn = !def_type.empty() && def_type.front() == 'i';
        if ((base == "bit.sar") == sgn) return std::format("{} >> {}", a[0], a[1]);
        return std::format("{}(static_cast<std::make_{}_t<{}>>({}) >> {})", t, base == "bit.sar" ? "signed" : "unsigned", t, a[0], a[1]);
    }
    static const std::map<std::string, std::string, std::less<>> kBin = {
        {"iadd", "+"},   {"isub", "-"},   {"imul", "*"},   {"bit.and", "&"}, {"bit.or", "|"},  {"bit.xor", "^"}, {"bit.shl", "<<"},
        {"cmp.eq", "=="}, {"cmp.ne", "!="}, {"cmp.lt", "<"},  {"cmp.le", "<="}, {"cmp.gt", ">"},
        {"cmp.ge", ">="}, {"fdiv", "/"}};
    if (auto b = kBin.find(base); b != kBin.end() && n(2) && !def_type.starts_with("v<") && !def_type.starts_with("mask<")) {
        // Bytecode iadd / isub / imul wrap modulo 2^N. Signed C++ overflow is UB and narrow unsigned operands promote
        // to int, so every integer type except u32 / u64 computes in uint64_t and converts back (modular since C++20).
        const bool wrap_int = (base == "iadd" || base == "isub" || base == "imul") &&
                              (def_type == "i8" || def_type == "i16" || def_type == "i32" || def_type == "i64" || def_type == "u8" ||
                               def_type == "u16");
        if (wrap_int) return std::format("{}(static_cast<uint64_t>({}) {} static_cast<uint64_t>({}))", t, a[0], b->second, a[1]);
        return std::format("{} {} {}", a[0], b->second, a[1]);
    }
    if (base == "const.f64" && n(1)) return a[0];
    if (base == "const.f32" && n(1)) return a[0] + (a[0].find('.') != std::string::npos ? "f" : ".0f");
    if (base == "const.u64" && n(1)) return std::format("UINT64_C({})", a[0]);
    if (base == "const.bool" && n(1)) return a[0];
    if (base == "const.len" && n(1)) return std::format("uint64_t{{sizeof({})}}", a[0]);
    if (base == "const.load" && n(2)) return std::format("jot::const_load<{}>({}, {})", t, a[0], a[1]);
    if (base.starts_with("const.") && n(1)) return std::format("{}({})", t, a[0]);
    if (base == "struct.load_field" && n(3)) return std::format("{}[{}].{}", a[0], a[1], a[2]);
    if (base == "enum.tag" && n(2)) return std::format("std::to_underlying({}[{}].tag)", a[0], a[1]);
    if (base == "enum.payload" && n(4)) return std::format("{}[{}].payload.{}.{}", a[0], a[1], a[2], a[3]);
    if (base == "select.scalar" && n(3)) return std::format("{} ? {} : {}", a[0], a[1], a[2]);
    if (base == "bit.not" && n(1)) return (def_type == "bool" ? "!" : "~") + a[0];
    if (base == "ineg" && n(1)) return "-" + a[0];
    if (base == "fneg" && n(1)) return "-" + a[0];
    if (base == "fsqrt" && n(1)) return std::format("std::sqrt({})", a[0]);
    if (base == "fabs" && n(1)) return std::format("std::fabs({})", a[0]);
    if ((base == "bit.popcnt" || base == "bit.ctz" || base == "bit.clz") && n(1)) {
        return std::format("{}({})", base == "bit.popcnt" ? "std::popcount" : base == "bit.ctz" ? "std::countr_zero" : "std::countl_zero", a[0]);
    }
    if (base == "bit.bswap" && n(1)) return std::format("std::byteswap({})", a[0]);
    // Opt-C1 32-byte SIMD byte-slice masks: bit k (0..31) of the result describes byte S[i + k]
    if ((base == "byte.ascii_mask32" && n(2)) || (base == "byte.eq_mask32" && n(3))) {
        const std::string pred = base == "byte.ascii_mask32" ? std::string("b >= 0x80") : std::format("b == {}", a[2]);
        return std::format("std::ranges::fold_right({}.subspan({}, 32), 0u, [&](uint8_t b, uint32_t m) {{ return (m << 1) | uint32_t({}); }})",
                           a[0], a[1], pred);
    }
    // zext reinterprets the narrow source as unsigned first, sext as signed: they differ on negative narrow values.
    if (base == "cast.zext" && n(1)) return std::format("{}(static_cast<std::make_unsigned_t<decltype({})>>({}))", t, a[0], a[0]);
    if (base == "cast.sext" && n(1)) return std::format("{}(static_cast<std::make_signed_t<decltype({})>>({}))", t, a[0], a[0]);
    if (base == "cast.trunc" && n(1)) return std::format("{}({})", t, a[0]);
    if (base.starts_with("cast.") && n(1)) return std::format("static_cast<{}>({})", t, a[0]);
    if (base.starts_with("bitcast.") && n(1)) return std::format("std::bit_cast<{}>({})", t, a[0]);
    if (base == "load.scalar" && n(2)) return std::format("{}[{}]", a[0], a[1]);
    // Phase 2.2 #DE-free division: the fallback operand on a zero divisor (and on INT_MIN / -1 for the signed ops)
    if ((base == "udiv.checked" || base == "urem.checked") && n(3)) {
        return std::format("({1} != 0) ? {0} {3} {1} : {2}", a[0], a[1], a[2], base == "udiv.checked" ? "/" : "%");
    }
    if ((base == "sdiv.checked" || base == "srem.checked") && n(3)) {
        return std::format("({1} == 0 || ({0} == std::numeric_limits<{4}>::min() && {1} == -1)) ? {2} : {0} {3} {1}", a[0], a[1], a[2],
                           base == "sdiv.checked" ? "/" : "%", t);
    }
    if (base == "call.direct" && !a.empty()) {
        std::string args;
        for (size_t k = 1; k < a.size(); ++k) args += (k > 1 ? ", " : "") + a[k];
        return std::format("{}({})", a[0], args);
    }
    if (base.starts_with("cap.")) {  // Phase 2.4: the capability surface declared in `namespace cap` above the entry
        std::string args;
        for (size_t k = 0; k < a.size(); ++k) args += (k ? ", " : "") + a[k];
        return std::format("cap::{}({})", base.substr(4), args);
    }
    (void)regions;
    return std::nullopt;
}

// struct.store_field(V, %i, f, %v) / enum.store(E, %i, Variant[, %v...]) as C++ statements.
inline std::optional<std::string> render_wave_store(std::string_view h, const std::map<std::string, std::string>& regions) {
    h = trim(h);
    const size_t open = h.find('(');
    if (open == std::string_view::npos || h.back() != ')') return std::nullopt;
    const std::string_view name = h.substr(0, open);
    std::vector<std::string> a;
    for (const std::string& x : arm64_compile::split_top(h.substr(open + 1, h.size() - open - 2))) a.push_back(cppize(std::string(trim(x))));
    if (name == "struct.store_field" && a.size() == 4) return std::format("{}[{}].{} = {};", a[0], a[1], a[2], a[3]);
    if (name == "enum.store" && a.size() >= 3) {
        auto it = regions.find(a[0]);
        const std::string en = it == regions.end() ? std::string("?") : it->second;
        std::string vals;
        for (size_t k = 3; k < a.size(); ++k) vals += (k > 3 ? ", " : "") + a[k];
        std::string out = std::format("{}[{}].tag = {}::Tag::{};", a[0], a[1], en, a[2]);
        if (a.size() > 3) out += std::format(" {}[{}].payload.{} = {{{}}};", a[0], a[1], a[2], vals);
        return out;
    }
    return std::nullopt;
}

// Phase 2.4: cap.<name> -> CapOpId (0 for cap.watchdog_poll: a plain load, no gate call; UINT32_MAX if unknown)
inline uint32_t cap_op_id_of(std::string_view name) {
    if (const CapOpInfo* o = cap_op_info(name)) return o->id;  // Phase 4.4: ids 1..37
    return name == "watchdog_poll" ? 0u : UINT32_MAX;
}
// The audit note of one cap.<name>(..) call.
inline std::string cap_call_note(std::string_view name, uint32_t granted) {
    const uint32_t id = cap_op_id_of(name);
    if (id == 0) {
        return std::format("cap.watchdog_poll: mov r, [ctx+{}] ; mov r, [r] ; test ; setnz -- reads the SupervisoryWatchdog flag, never writes it{}",
                           abi::kCtxWatchdogFlagOffset, (granted & kCapWatchdog) ? "" : " (NOT GRANTED)");
    }
    if (id == UINT32_MAX) return std::format("cap.{}: unknown capability operation", name);
    const uint32_t bit = required_cap_bit(id);
    return std::format("cap.{}: mov ecx, {} ; call __jot_cap_gate (args in KernelCtx cap_args, rdx = &KernelCtx); requires {}{}; UINT64_MAX on failure",
                       name, id, cap_mask_text(bit), (granted & bit) ? "" : " (NOT GRANTED)");
}
// The C++23 declaration of one capability operation (`namespace cap` audit surface).
inline std::string cap_decl(std::string_view name) {
    if (name == "stdio_write") return "uint64_t stdio_write(const uint8_t* buf, uint64_t len);           // -> len written to stdout";
    if (name == "stdio_read") return "uint64_t stdio_read(uint8_t* buf, uint64_t cap);                   // <- bytes read from stdin (<= cap)";
    if (name == "fs_read") return "uint64_t fs_read(const uint8_t* path, uint64_t path_len, uint8_t* out, uint64_t out_cap);  // file bytes (<= out_cap)";
    if (name == "fs_write") return "uint64_t fs_write(const uint8_t* path, uint64_t path_len, const uint8_t* data, uint64_t len);  // bytes written";
    if (name == "clock_ns") return "uint64_t clock_ns();                                                 // monotonic nanoseconds";
    if (name == "fs_write_exec") return "uint64_t fs_write_exec(const uint8_t* path, uint64_t path_len, const uint8_t* data, uint64_t len);  // fs_write + mode 0755 (POSIX)";
    if (name == "args_count") return "uint64_t args_count();                                               // number of user arguments";
    if (name == "args_copy") return "uint64_t args_copy(uint64_t idx, uint8_t* out, uint64_t out_cap);   // full length of argument idx";
    if (name == "watchdog_poll") return "bool watchdog_poll();                                            // *ctx->watchdog_flag != 0 (plain load)";
    if (const CapOpInfo* o = cap_op_info(name)) {  // Phase 4.4: generated from the kCapOps argument kinds
        std::string ps;
        for (size_t k = 0; k < o->sig.size(); ++k) {
            const char c = o->sig[k];
            ps += k ? ", " : "";
            ps += c == 'u' ? std::format("uint64_t a{}", k) : c == 'R' || c == 'r' ? std::format("const uint8_t* buf{}", k)
                : c == 'X' ? std::format("uint64_t /* or region */ a{}", k) : c == 'F' ? std::format("uint64_t worker_id{}", k)
                : c == 'I' ? std::format("const uint8_t* shared_in{}", k) : std::format("uint8_t* out{}", k);
        }
        return std::format("uint64_t {}({});  // UINT64_MAX on failure", o->name, ps);
    }
    return std::format("/* unknown cap.{} */", name);
}

inline std::string decompile(const UnitIR& ir) {
    const Directive* unit = ir.find("unit");
    const Directive* ax = ir.find("axiom");
    const Directive* topo = ir.find("topology");
    const Directive* wave = ir.find("wave");
    const Directive* cap = ir.find("cap.grant");
    std::string o;
    auto line = [&](size_t depth, std::string_view s) {
        o.append(depth * 4, ' ');
        o += s;
        o += '\n';
    };
    line(0, "// jot Human-View Projector: decompiled audit view (one-way; NEVER fed back into compilation)");
    line(0, std::format("// unit {}   IR Merkle root {}", unit ? unit->header : "?", to_hex(merkle_root(ir))));
    uint32_t granted = 0;
    if (cap) granted = tcb_detail::parse_cap_grant(cap->header, [](auto&&...) {}).value_or(0u);
    // Phase 2.4: the cap.* operations used anywhere in @wave / @fn bodies (first-use order)
    std::vector<std::string> cap_used;
    {
        std::function<void(const std::vector<Stmt>&)> scan = [&](const std::vector<Stmt>& body) {
            for (const Stmt& st : body) {
                for (const tcb_detail::CapOpUse& u : tcb_detail::find_cap_ops(st.head)) {
                    if (std::ranges::find(cap_used, u.name) == cap_used.end()) cap_used.push_back(u.name);
                }
                scan(st.body);
            }
        };
        for (const Directive& d : ir.directives) {
            if (d.name == "wave" || d.name == "fn") scan(d.body);
        }
    }
    if (cap && (granted & kKnownCapsMask) == 0 && cap_used.empty()) {
        line(0, std::format("// @cap.grant{}: no syscalls, no heap, no I/O, no indirect control flow", cap->header));
    } else if (cap || !cap_used.empty()) {
        const uint32_t io = granted & kIoCapsMask;
        line(0, std::format("// @cap.grant{}: no syscalls, no heap, no indirect control flow; {}{}", cap ? cap->header : std::string("(?)"),
                            io ? std::format("host I/O ({}) only through `call __jot_cap_gate` (24-byte sealed final span: sub rsp, 40 ; "
                                             "call [rip+6] -> read-only dispatch slot ; add rsp, 40 ; ret), CapOpId in ecx, &KernelCtx in rdx, "
                                             "re-checked by jot_cap_dispatch (grant & --allow, bounds, quota, sandbox)",
                                             cap_mask_text(io))
                               : std::string("no host I/O"),
                            (granted & kCapWatchdog) ? std::format("; cap.watchdog_poll() reads the SupervisoryWatchdog flag at [ctx+{}] (never written)",
                                                                   abi::kCtxWatchdogFlagOffset)
                                                     : std::string()));
        if (!cap_used.empty()) {
            line(0, "namespace cap {  // Phase 2.4 capability surface used by this unit (audit declarations; KernelCtx implicit)");
            for (const std::string& n : cap_used) {
                const uint32_t id = cap_op_id_of(n);
                const uint32_t bit = id == 0 ? uint32_t(kCapWatchdog) : id == UINT32_MAX ? 0u : required_cap_bit(id);
                line(1, std::format("[[nodiscard]] {}  // {}, requires {}{}", cap_decl(n), id == 0 ? std::string("no gate") : std::format("CapOpId {}", id),
                                    cap_mask_text(bit), (granted & bit) ? "" : " (NOT GRANTED)"));
            }
            line(0, "}  // namespace cap");
        }
    }
    // Phase S2 @const tables: one read-only pool behind KernelCtx::const_pool
    if (const auto pool = build_const_pool(ir); pool && *pool) {
        line(0, std::format("// ---- Phase S2: {} @const table(s), {} B read-only const_pool at [ctx+{}] (covered by the IR Merkle root) ----", (*pool)->tables.size(),
                            (*pool)->bytes.size(), abi::kCtxConstPoolOffset));
        line(0, "// jot::const_load<T>(Table, i): i < sizeof(Table) / sizeof(T) ? little-endian element i : 0 (no read out of range)");
        for (const ConstTable& c : (*pool)->tables) {
            constexpr uint32_t kShown = 16;
            std::string bytes, text;
            for (uint32_t i = 0; i < c.size && i < kShown; ++i) {
                const uint8_t b = (*pool)->bytes[c.offset + i];
                bytes += std::format("{}0x{:02x}", i ? ", " : "", b);
                text += b >= 0x20 && b < 0x7F ? char(b) : '.';
            }
            line(0, std::format("alignas(8) static constexpr uint8_t {}[{}] = {{{}{}}};  // const_pool+{}  |{}{}|", c.name, c.size, bytes,
                                c.size > kShown ? ", /* ... */" : "", c.offset, text, c.size > kShown ? "..." : ""));
        }
    }
    if (!ax) {
        line(0, "// (no @axiom: nothing to decompile)");
        return o;
    }
    std::string fp_mode;
    std::vector<std::string> reqs, ensures, grounding;
    for (const Stmt& s : ax->body) {
        if (s.head.starts_with("fp.mode(")) fp_mode = s.head;
        else if (s.head.starts_with("req ")) reqs.push_back(s.head.substr(4));
        else if (s.head.starts_with("ensures ")) ensures.push_back(s.head.substr(8));
        else grounding.push_back(s.head);
    }
    if (!fp_mode.empty()) line(0, "// " + fp_mode + (fp_mode.find("bounded_reassoc") != std::string::npos
                                                       ? "  (reassociation allowed within the Higham bound below)"
                                                       : "  (IEEE-754 exact: no reassociation, no contraction beyond the IR)"));
    for (const std::string& g : grounding) line(0, "// " + g);
    // Signature.
    auto sig = arm64_compile::parse_signature(*ax);
    std::set<std::string> restrict_set, sealed;
    std::map<std::string, std::string> align;
    std::map<std::string, std::pair<std::string, std::string>> arena_va;  // region -> (max_bytes, align)
    std::map<std::string, std::string> borrow;                            // region -> shared | exclusive
    std::vector<std::string> pow2;
    for (const std::string& r : reqs) {
        auto args_of = [&](std::string_view pre) -> std::vector<std::string> {
            if (!r.starts_with(pre) || r.back() != ')') return {};
            return arm64_compile::split_top(std::string_view(r).substr(pre.size(), r.size() - pre.size() - 1));
        };
        for (const std::string& a : args_of("region.disjoint(")) restrict_set.insert(a);
        for (const std::string& a : args_of("region.disjoint_all(")) restrict_set.insert(a);
        if (auto a = args_of("proof.align("); a.size() == 2) align[a[0]] = a[1];
        if (auto a = args_of("proof.sealed("); a.size() == 1) sealed.insert(a[0]);
        if (auto a = args_of("arena.reserve_va("); a.size() == 3) {
            arena_va[a[0]] = {std::string(trim(std::string_view(a[1]).substr(a[1].find('=') + 1))),
                              std::string(trim(std::string_view(a[2]).substr(a[2].find('=') + 1)))};
        }
        if (auto a = args_of("proof.borrow("); a.size() == 2) borrow[a[0]] = a[1];
        if (auto a = args_of("proof.pow2("); a.size() == 1) pow2.push_back(a[0]);
    }
    // Phase 2.3: proof.bounds witnesses anywhere in @wave / @fn bodies
    size_t n_bounds = 0;
    {
        std::function<void(const std::vector<Stmt>&)> count = [&](const std::vector<Stmt>& body) {
            for (const Stmt& s : body) {
                n_bounds += s.head.starts_with("proof.bounds(");
                count(s.body);
            }
        };
        for (const Directive& d : ir.directives) count(d.body);
    }
    if (!arena_va.empty() || !borrow.empty() || !pow2.empty() || n_bounds) {
        // A capability unit (any @cap.grant bit, watchdog-only included) is refused by ffi_call_wave_generic: its region
        // contract is enforced by the supervised ingress. The proofs are those of the current hybrid verifier schema.
        line(0, std::format("// ---- Phase 2.3 ScopedVaArena contract (enforced per call by {}; proven by {}) ----",
                            (granted & kKnownCapsMask) != 0 || !cap_used.empty() ? "ffi_call_wave_supervised" : "ffi_call_wave_generic",
                            kHybridVerifierSchema.substr(0, kHybridVerifierSchema.find(' '))));
        for (const auto& [r, ba] : arena_va) {
            line(0, std::format("//   arena.reserve_va  {}: mutable, base aligned to {} when non-NULL, spans <= {} B; plain aligned memory is accepted, "
                                "an arena-backed slice must also lie in a live allocation of its ArenaScope generation reserving >= {} B of VA",
                                r, ba.second, ba.first, ba.first));
        }
        for (const auto& [r, m] : borrow) {
            line(0, std::format("//   proof.borrow      {}: {}", r, m == "exclusive" ? "exclusive (RegionMut, byte-disjoint from every other region argument)"
                                                                       : "shared (read-only for the duration of the call)"));
        }
        for (const std::string& p : pow2) line(0, std::format("//   proof.pow2        {0}: has_single_bit({0}), so (x & ({0} - 1)) < {0} for every x", p));
        if (n_bounds) line(0, std::format("//   proof.bounds      {} computed-index witness(es), asserted at their program points", n_bounds));
    }
    // Phase 2.1: @type declarations (layout-verified by parse_and_verify_types) as C++23 aggregates.
    const TypeCheckResult types = parse_and_verify_types(ir);
    if (!types.registry.structs.empty() || !types.registry.enums.empty()) {
        line(0, std::format("// ---- @type layouts ({}; projected with static_asserts on size / align / offsets) ----",
                            types.ok ? "verified by parse_and_verify_types" : "REJECTED by parse_and_verify_types"));
        o += project_types(types.registry);
        for (const TypeDiagnostic& d : types.diagnostics) line(0, std::format("// ! {} {}: {}", d.code, d.where, d.message));
    }
    std::map<std::string, std::string> region_elem;  // region parameter -> element type
    std::vector<ParamInfo> ps;
    std::string ret = "void";
    if (sig) {
        ret = sig->ret == "void" ? "void" : cpp_type(sig->ret);
        for (const auto& p : sig->params) {
            ParamInfo pi{p.name, p.type, "", ""};
            if (p.type.starts_with("region")) {
                if (const size_t lt = p.type.find('<'); lt != std::string::npos) {
                    const auto parts = arm64_compile::split_top(std::string_view(p.type).substr(lt + 1, p.type.size() - lt - 2));
                    if (!parts.empty()) region_elem[p.name] = parts[0];
                }
                const bool restrict_ptr = restrict_set.count(p.name) != 0 || p.type.starts_with("region_mut<");
                pi.cpp = region_cpp(p.type, restrict_ptr, pi.note);
                if (align.count(p.name)) pi.note += std::format(", alignas({})", align[p.name]);
                if (sealed.count(p.name)) pi.note += ", sealed read-only image";
                if (borrow.count(p.name)) pi.note += ", borrow " + borrow[p.name];
                if (arena_va.count(p.name)) pi.note += std::format(", arena VA >= {} B", arena_va[p.name].first);
                if (p.type.starts_with("region_mut<")) pi.note += ", written";
            } else {
                pi.cpp = cpp_type(p.type);
            }
            ps.push_back(std::move(pi));
        }
    }
    // ---- L2 statement emitter, shared by the entry @wave and every @module @fn ----
    // Phase 2.2: wave.while -> a step-budget for loop (the hardware counter of proof.terminates(max_steps = K)),
    // wave.cond -> `if (!(c)) break;`, wave.if / wave.else and wave.switch / wave.case / wave.default with typed
    // structured results, multi-value wave.yield (parallel copy), call.direct, #DE-free checked division.
    auto paren_arg = [](const std::string& h, size_t open) -> std::string {
        int d = 0;
        for (size_t i = open; i < h.size(); ++i) {
            if (h[i] == '(') ++d;
            else if (h[i] == ')' && --d == 0) return h.substr(open + 1, i - open - 1);
        }
        return open + 1 <= h.size() ? h.substr(open + 1) : std::string();
    };
    struct IterSpec {
        std::vector<std::pair<std::string, std::string>> carried;  // name, init
        std::vector<std::string> outs;
    };
    auto parse_iter = [&](const std::string& h) {
        IterSpec r;
        const size_t it = h.find("iter(");
        if (it == std::string::npos) return r;
        const std::string inner = paren_arg(h, it + 4);
        for (const std::string& d : arm64_compile::split_top(inner)) {
            const size_t eq = d.find(" = ");
            if (eq == std::string::npos) continue;
            r.carried.emplace_back(cppize(std::string(trim(std::string_view(d).substr(0, eq)))), cppize(std::string(trim(std::string_view(d).substr(eq + 3)))));
        }
        const size_t arrow = h.find("-> (", it + 5 + inner.size());
        if (arrow != std::string::npos) {
            for (const std::string& x : arm64_compile::split_top(paren_arg(h, arrow + 3))) r.outs.push_back(cppize(std::string(trim(x))));
        }
        return r;
    };
    std::vector<std::vector<std::string>> yield_targets;  // innermost loop-carried values / structured results
    auto yield_to = [&](size_t depth, const std::string& args) {
        std::vector<std::string> vals;
        for (const std::string& x : arm64_compile::split_top(args)) vals.push_back(cppize(std::string(trim(x))));
        if (yield_targets.empty() || yield_targets.back().empty() || yield_targets.back().size() != vals.size()) {
            line(depth, std::format("yield({});", cppize(args)));
            return;
        }
        const std::vector<std::string>& tg = yield_targets.back();
        if (tg.size() == 1) {
            line(depth, std::format("{} = {};  // yield", tg[0], vals[0]));
            return;
        }
        bool overlap = false;  // a value read after its target was already assigned: needs a parallel copy
        for (size_t i = 0; i < vals.size(); ++i) {
            for (size_t j = 0; j < i; ++j) overlap |= vals[i] == tg[j];
        }
        std::string lhs, rhs, seq;
        for (size_t i = 0; i < tg.size(); ++i) {
            lhs += (i ? ", " : "") + tg[i];
            rhs += (i ? ", " : "") + vals[i];
            seq += std::format("{}{} = {};", i ? " " : "", tg[i], vals[i]);
        }
        line(depth, overlap ? std::format("std::tie({}) = std::tuple{{{}}};  // yield (parallel copy)", lhs, rhs) : seq + "  // yield");
    };
    // "-> (%r:T, %s:U)" of a wave.if / wave.switch: declared before the construct, assigned by every arm's wave.yield
    auto declare_results = [&](size_t depth, const std::string& h) {
        std::vector<std::string> names;
        const size_t arrow = h.rfind("-> (");
        if (arrow == std::string::npos) return names;
        for (const std::string& rr : arm64_compile::split_top(paren_arg(h, arrow + 3))) {
            const std::string r(trim(rr));
            const size_t c = r.find(':');
            names.push_back(cppize(r.substr(0, c)));
            line(depth, std::format("{} {};  // structured result", c == std::string::npos ? std::string("uint64_t") : cpp_type(r.substr(c + 1)), names.back()));
        }
        return names;
    };
    std::function<void(const std::vector<Stmt>&, size_t, const std::map<std::string, std::string>&)> emit_body;
    emit_body = [&](const std::vector<Stmt>& body, size_t depth, const std::map<std::string, std::string>& regions) {
        for (size_t si = 0; si < body.size(); ++si) {
            const Stmt& s = body[si];
            const std::string& h = s.head;
            if (h.starts_with("proof.bounds(") && h.back() == ')') {
                // Phase 2.3: a computed-index witness <idx> < <len>, proven bit-precisely by the hybrid verifier's Tier 2
                line(depth, std::format("assert({});  // {}", cppize(h.substr(13, h.size() - 14)), h));
            } else if (h.starts_with("proof.")) {
                line(depth, "// proof: " + h.substr(6));
            } else if (h.starts_with("wave.for ")) {
                // wave.for %i = a to b step s [unroll(u)] [iter(%acc = %init, ...) -> (%out, ...)]
                const std::string rest = cppize(h.substr(9));
                std::string var, lo, hi, step = "1", extra;
                const size_t eq = rest.find(" = "), to = rest.find(" to "), st = rest.find(" step ");
                if (eq != std::string::npos && to != std::string::npos) {
                    var = rest.substr(0, eq);
                    lo = rest.substr(eq + 3, to - eq - 3);
                    const size_t hi_end = st != std::string::npos ? st : rest.find(' ', to + 4);
                    hi = rest.substr(to + 4, hi_end == std::string::npos ? std::string::npos : hi_end - to - 4);
                    if (st != std::string::npos) {
                        const size_t se = rest.find(' ', st + 6);
                        step = rest.substr(st + 6, se == std::string::npos ? std::string::npos : se - st - 6);
                        if (se != std::string::npos) extra = rest.substr(se + 1);
                    }
                }
                const IterSpec is = parse_iter(h);
                std::vector<std::string> carried;
                for (const auto& [cv, init] : is.carried) {
                    line(depth, std::format("auto {} = {};  // loop-carried (iter)", cv, init));
                    carried.push_back(cv);
                }
                const size_t un = extra.find("unroll(");
                const std::string note = un != std::string::npos ? std::format("  // {}", extra.substr(un, extra.find(')', un) - un + 1)) : "";
                line(depth, std::format("for (uint64_t {0} = {1}; {0} < {2}; {0} += {3}) {{{4}", var, lo, hi, step, note));
                yield_targets.push_back(carried);
                emit_body(s.body, depth + 1, regions);
                yield_targets.pop_back();
                line(depth, "}");
                for (size_t i = 0; i < is.outs.size() && i < carried.size(); ++i) line(depth, std::format("const auto {} = {};  // loop result", is.outs[i], carried[i]));
            } else if (h.starts_with("wave.loop iv(")) {
                const std::string inner = cppize(h.substr(13, h.rfind(')') - 13));
                const size_t eq = inner.find(" = "), dots = inner.find(" .. "), st = inner.find(" step ");
                if (eq != std::string::npos && dots != std::string::npos && st != std::string::npos) {
                    const std::string var = inner.substr(0, eq);
                    line(depth, std::format("for (uint64_t {0} = {1}; {0} < {2}; {0} += {3}) {{", var, inner.substr(eq + 3, dots - eq - 3),
                                            inner.substr(dots + 4, st - dots - 4), inner.substr(st + 6)));
                } else {
                    line(depth, std::format("for ({}) {{", inner));
                }
                yield_targets.emplace_back();
                emit_body(s.body, depth + 1, regions);
                yield_targets.pop_back();
                line(depth, "}");
            } else if (h == "wave.while" || h.starts_with("wave.while ")) {
                // wave.while iter(%x = %init, ...) -> (%out, ...) { proof.terminates(max_steps = K) ... wave.cond(%c) ... wave.yield(...) }
                const IterSpec is = parse_iter(h);
                std::vector<std::string> carried;
                for (const auto& [cv, init] : is.carried) {
                    line(depth, std::format("auto {} = {};  // loop-carried (iter)", cv, init));
                    carried.push_back(cv);
                }
                std::string max_steps = "0 /* no proof.terminates(max_steps = ..) */";
                for (const Stmt& b : s.body) {
                    const size_t p = b.head.find("max_steps = ");
                    if (b.head.starts_with("proof.terminates(") && p != std::string::npos) {
                        const size_t e = b.head.find_first_of(",)", p);
                        max_steps = b.head.substr(p + 12, e == std::string::npos ? std::string::npos : e - p - 12);
                    }
                }
                line(depth, std::format("for (uint64_t _step = 0; _step < {}; ++_step) {{  // wave.while: hardware step budget "
                                        "(exits when the budget is exhausted or wave.cond is false)",
                                        max_steps));
                yield_targets.push_back(carried);
                emit_body(s.body, depth + 1, regions);
                yield_targets.pop_back();
                line(depth, "}");
                for (size_t i = 0; i < is.outs.size() && i < carried.size(); ++i) line(depth, std::format("const auto {} = {};  // loop result", is.outs[i], carried[i]));
            } else if (h.starts_with("wave.cond(")) {
                line(depth, std::format("if (!({})) break;  // wave.cond", cppize(paren_arg(h, 9))));
            } else if (h.starts_with("wave.if(") || h.starts_with("wave.if ")) {
                const std::vector<std::string> res = declare_results(depth, h);
                line(depth, std::format("if ({}) {{", cppize(paren_arg(h, h.find('(')))));
                if (!res.empty()) yield_targets.push_back(res);
                emit_body(s.body, depth + 1, regions);
                if (si + 1 < body.size() && body[si + 1].head == "wave.else") {
                    line(depth, "} else {");
                    emit_body(body[si + 1].body, depth + 1, regions);
                    ++si;
                }
                if (!res.empty()) yield_targets.pop_back();
                line(depth, "}");
            } else if (h.starts_with("wave.switch")) {
                // wave.switch (%x) -> (%r:T) { wave.case K { .. } ... wave.default { .. } }: cmp / je chain, no jump table
                const std::vector<std::string> res = declare_results(depth, h);
                line(depth, std::format("switch ({}) {{", cppize(paren_arg(h, h.find('(')))));
                if (!res.empty()) yield_targets.push_back(res);
                for (const Stmt& c : s.body) {
                    if (c.head.starts_with("wave.case ")) line(depth + 1, std::format("case {}: {{", c.head.substr(10)));
                    else if (c.head == "wave.default") line(depth + 1, "default: {");
                    else {
                        line(depth + 1, "// " + c.head);
                        continue;
                    }
                    emit_body(c.body, depth + 2, regions);
                    line(depth + 2, "break;");
                    line(depth + 1, "}");
                }
                if (!res.empty()) yield_targets.pop_back();
                line(depth, "}");
            } else if (h.starts_with("wave.yield(")) {
                yield_to(depth, h.substr(11, h.size() - 12));
            } else if (h.starts_with("wave.return(")) {
                line(depth, std::format("return {};", cppize(h.substr(12, h.size() - 13))));
            } else if (h == "wave.return_void") {
                line(depth, "return;");
            } else if (h.starts_with("return ")) {
                line(depth, cppize(h) + ";");
            } else if (auto stv = render_wave_store(h, regions)) {
                line(depth, *stv + "  // " + h.substr(0, h.find('(')));
            } else {
                const size_t colon = h.find(':'), eq = h.find(" = ");
                if (h.starts_with("%") && colon != std::string::npos && eq != std::string::npos && colon < eq) {
                    const std::string ty = h.substr(colon + 1, eq - colon - 1);
                    const std::string rhs = h.substr(eq + 3);
                    if (auto r = render_wave_op(rhs, ty, regions)) {
                        const std::string opn = rhs.substr(0, rhs.find('('));
                        line(depth, std::format("{} {} = {};  // {}", cpp_type(ty), cppize(h.substr(0, colon)), *r,
                                                opn.starts_with("cap.") ? cap_call_note(std::string_view(opn).substr(4), granted) : opn));
                    } else {
                        line(depth, std::format("{} {} = {};", cpp_type(ty), cppize(h.substr(0, colon)), cppize(rhs)));
                    }
                } else if (h.starts_with("cap.") && h.find('(') != std::string::npos) {
                    // Phase 2.4 statement form `cap.stdio_write(Out, 8)`: the result (length or UINT64_MAX) is discarded
                    const auto r = render_wave_op(h, "u64", regions);
                    const std::string opn = h.substr(4, h.find('(') - 4);
                    line(depth, std::format("(void){};  // {} (result discarded)", r ? *r : cppize(h), cap_call_note(opn, granted)));
                } else if (h.starts_with("call.direct(")) {
                    // standalone (void) helper call: `fn(args);`
                    const auto r = render_wave_op(h, "void", regions);
                    line(depth, (r ? *r : cppize(h)) + ";  // call.direct");
                } else {
                    line(depth, cppize(h) + ";");
                }
                if (s.has_block) {
                    line(depth, "{");
                    emit_body(s.body, depth + 1, regions);
                    line(depth, "}");
                }
            }
        }
    };
    // Phase 2.2 @module: every @fn helper as a C++23 function before the entry (internal direct-call convention).
    {
        const Directive* mod = ir.find("module");
        std::vector<const Directive*> decl;
        for (const Directive& d : ir.directives) {
            if (d.name == "fn") decl.push_back(&d);
        }
        // Topological order (callee before caller) so no helper calls a function declared after it; the verified
        // call graph is acyclic, a cycle (rejected upstream) falls back to declaration order.
        auto fn_name = [](const Directive* d) {
            const size_t open = d->header.find('(');
            return std::string(trim(std::string_view(d->header).substr(0, open)));
        };
        std::vector<const Directive*> fns;
        std::set<const Directive*> placed, active;
        std::function<void(const Directive*)> place = [&](const Directive* d) {
            if (placed.contains(d) || active.contains(d)) return;
            active.insert(d);
            std::function<void(const std::vector<Stmt>&)> scan = [&](const std::vector<Stmt>& body) {
                for (const Stmt& st : body) {
                    for (size_t at = st.head.find("call.direct("); at != std::string::npos; at = st.head.find("call.direct(", at + 1)) {
                        const size_t b = at + 12, e = st.head.find_first_of(",)", b);
                        const std::string callee(trim(std::string_view(st.head).substr(b, e == std::string::npos ? std::string::npos : e - b)));
                        for (const Directive* c : decl) {
                            if (c != d && fn_name(c) == callee) place(c);
                        }
                    }
                    scan(st.body);
                }
            };
            scan(d->body);
            active.erase(d);
            placed.insert(d);
            fns.push_back(d);
        };
        for (const Directive* d : decl) place(d);
        if (mod || !fns.empty()) {
            line(0, std::format("// ---- @module {}: {} @fn helper(s); call.direct = `call rel32`, k-th integer / pointer argument in "
                                "rcx, rdx, r8, r9, k-th f32 / f64 in xmm0..xmm3, result in rax / xmm0 ----",
                                mod ? mod->header : std::string("?"), fns.size()));
        }
        for (const Directive* f : fns) {
            const std::string& fh = f->header;
            const size_t open = fh.find('(');
            if (open == std::string::npos) {
                line(0, "// @fn " + fh);
                continue;
            }
            const std::string name = std::string(trim(std::string_view(fh).substr(0, open)));
            const std::string params = paren_arg(fh, open);
            const size_t arrow = fh.find("->", open + params.size());
            const std::string fret = arrow == std::string::npos ? std::string("void") : std::string(trim(std::string_view(fh).substr(arrow + 2)));
            std::map<std::string, std::string> fregions;
            std::string fsig;
            for (const std::string& pp : arm64_compile::split_top(params)) {
                const std::string p(trim(pp));
                const size_t c = p.find(':');
                const std::string pn = p.substr(0, c), pt = c == std::string::npos ? std::string("u64") : std::string(trim(std::string_view(p).substr(c + 1)));
                std::string cpp;
                if (pt.starts_with("region")) {
                    if (const size_t lt = pt.find('<'); lt != std::string::npos) {
                        const auto parts = arm64_compile::split_top(std::string_view(pt).substr(lt + 1, pt.size() - lt - 2));
                        if (!parts.empty()) fregions[pn] = parts[0];
                    }
                    std::string note;
                    cpp = region_cpp(pt, false, note) + " " + pn + " /* " + note + " */";
                } else {
                    cpp = cpp_type(pt) + " " + pn;
                }
                fsig += (fsig.empty() ? "" : ", ") + cpp;
            }
            std::string bound;
            for (const Stmt& s : f->body) {
                if (s.head.starts_with("proof.stack_bound(")) bound = s.head;
            }
            line(0, std::format("{}static {} {}({}) {{{}", fret == "void" ? "" : "[[nodiscard]] ", fret == "void" ? std::string("void") : cpp_type(fret), name, fsig,
                                bound.empty() ? std::string() : "  // " + bound + " B below the return address"));
            emit_body(f->body, 1, fregions);
            line(0, "}");
        }
    }
    const std::string fname = unit ? unit->header : "unit";
    o += std::format("[[nodiscard]] {} {}(", ret, fname);
    if (ps.empty()) o += ")\n";
    for (size_t i = 0; i < ps.size(); ++i) {
        std::string arg = std::format("{} {}{}", ps[i].cpp, ps[i].name, i + 1 < ps.size() ? "," : ")");
        if (!ps[i].note.empty()) arg += std::string(arg.size() < 44 ? 44 - arg.size() : 1, ' ') + "// " + ps[i].note;
        if (i == 0) o += arg + "\n";
        else line(1, arg);
    }
    o += "{\n";
    line(1, "// ---- L0 preconditions (@axiom req) ----");
    for (const std::string& r : reqs) {
        if (r.starts_with("region.disjoint_all(")) {
            const auto a = arm64_compile::split_top(std::string_view(r).substr(20, r.size() - 21));
            for (size_t i = 0; i < a.size(); ++i) {
                for (size_t j = i + 1; j < a.size(); ++j) line(1, std::format("[[assume(disjoint({}, {}))]];  // req {}", trim(a[i]), trim(a[j]), r));
            }
        } else if (r.starts_with("region.disjoint(")) line(1, std::format("[[assume({})]];  // req {}", cppize(replace_all(r, "region.disjoint", "disjoint")), r));
        else if (r.starts_with("proof.align(")) {
            auto a = arm64_compile::split_top(std::string_view(r).substr(12, r.size() - 13));
            // C++23 spelling (std::is_sufficiently_aligned is C++26)
            if (a.size() == 2) line(1, std::format("assert(reinterpret_cast<std::uintptr_t>({}) % {} == 0);  // req {}", a[0], a[1], r));
        } else if (r.starts_with("proof.size(")) {
            line(1, std::format("assert({});  // req {}", r.substr(11, r.size() - 12), r));
        } else if (r.starts_with("arena.reserve_va(")) {
            auto a = arm64_compile::split_top(std::string_view(r).substr(17, r.size() - 18));
            std::string len = "?", elem = "?";
            for (size_t k = 0; sig && k < sig->params.size(); ++k) {
                const auto& p = sig->params[k];
                if (a.empty() || p.name != a[0] || !p.type.starts_with("region")) continue;
                if (const size_t lt = p.type.find('<'); lt != std::string::npos) {
                    const auto parts = arm64_compile::split_top(std::string_view(p.type).substr(lt + 1, p.type.size() - lt - 2));
                    if (parts.size() == 2) elem = cpp_type(parts[0]), len = std::string(trim(parts[1]));
                }
            }
            if (a.size() == 3 && arena_va.count(a[0])) {
                line(1, std::format("assert(({0} == nullptr || reinterpret_cast<std::uintptr_t>({0}) % {1} == 0) && {2} * sizeof({3}) <= {4});  "
                                    "// req {5}: plain aligned memory or a live ScopedVaArena allocation reserving >= max_bytes of VA",
                                    a[0], arena_va[a[0]].second, len, elem, arena_va[a[0]].first, r));
            } else {
                line(1, std::format("// req {}", r));
            }
        } else if (r.starts_with("proof.borrow(")) {
            auto a = arm64_compile::split_top(std::string_view(r).substr(13, r.size() - 14));
            if (a.size() == 2) {
                line(1, std::format("[[assume({}_borrow({}))]];  // req {}{}", a[1], a[0], r,
                                    a[1] == "exclusive" ? ": no other region argument overlaps these bytes" : ": not written by the unit"));
            } else {
                line(1, std::format("// req {}", r));
            }
        } else if (r.starts_with("proof.pow2(")) {
            line(1, std::format("assert(std::has_single_bit({}));  // req {}: bitmask wrap x & ({} - 1) stays in bounds", r.substr(11, r.size() - 12), r,
                                r.substr(11, r.size() - 12)));
        } else {
            line(1, std::format("// req {}", r));
        }
    }
    {
        bool g32 = false, g64 = false;
        for (const std::string& e : ensures) {
            g32 |= e.find("gamma_f32(") != std::string::npos;
            g64 |= e.find("gamma_f64(") != std::string::npos;
        }
        std::string higham = "exact: no rounding budget";
        if (g32 && g64) higham = "Higham: gamma_f32(k) = k*u / (1 - k*u), u = 2^-24; gamma_f64(k) with u = 2^-53";
        else if (g64) higham = "Higham: gamma_f64(k) = k*u / (1 - k*u), u = 2^-53";
        else if (g32) higham = "Higham: gamma_f32(k) = k*u / (1 - k*u), u = 2^-24";
        line(1, std::format("// ---- L0 postconditions (@axiom ensures; {}) ----", higham));
    }
    for (const std::string& e : ensures) line(1, "// post: " + e);
    if (topo) {
        line(1, std::format("// ---- L1 placement (@topology {}) ----", topo->header));
        for (const Stmt& s : topo->body) line(1, "// " + s.head);
    }
    if (wave) {
        line(1, std::format("// ---- L2 dataflow (@wave {}) ----", wave->header));
        emit_body(wave->body, 1, region_elem);
    }
    o += "}\n";
    return o;
}

inline std::string hex_bytes(std::span<const uint8_t> code, size_t off, size_t len) {
    std::string s;
    for (size_t i = 0; i < len && off + i < code.size(); ++i) {
        if (i) s += ' ';
        s += std::format("{:02x}", code[off + i]);
    }
    return s;
}

// ASCII live bar over [0, code_size): '=' live interval, '*' reference points.
inline std::string live_bar(size_t first, size_t last, const std::vector<size_t>& uses, size_t code_size, size_t width = 40) {
    std::string bar(width, '.');
    if (code_size == 0) return bar;
    auto col = [&](size_t pc) { return std::min(width - 1, pc * width / code_size); };
    for (size_t c = col(first); c <= col(last); ++c) bar[c] = '=';
    for (size_t pc : uses) bar[col(pc)] = '*';
    return bar;
}

struct RegUse {
    std::string name;
    bool simd = false;
    std::vector<size_t> pcs;
};

inline void finish_live(ArchView& v, std::map<std::string, RegUse>& regs, const std::vector<size_t>& inst_pcs, size_t code_size,
                        const std::vector<std::string>& order) {
    for (const std::string& key : order) {
        auto it = regs.find(key);
        if (it == regs.end() || it->second.pcs.empty()) continue;
        const RegUse& r = it->second;
        LiveRange lr;
        lr.reg = r.name;
        lr.simd = r.simd;
        lr.first_pc = *std::min_element(r.pcs.begin(), r.pcs.end());
        lr.last_pc = *std::max_element(r.pcs.begin(), r.pcs.end());
        lr.uses = r.pcs.size();
        lr.bar = live_bar(lr.first_pc, lr.last_pc, r.pcs, code_size);
        (r.simd ? v.simd_used : v.gprs_used)++;
        v.live.push_back(std::move(lr));
    }
    for (size_t pc : inst_pcs) {
        size_t g = 0, s = 0;
        for (const LiveRange& lr : v.live) {
            if (lr.first_pc <= pc && pc <= lr.last_pc) (lr.simd ? s : g)++;
        }
        v.peak_gpr = std::max(v.peak_gpr, g);
        v.peak_simd = std::max(v.peak_simd, s);
    }
}

inline void finish_ports(ProjectorPortModel& pm) {
    double best = 0;
    for (PortRow& r : pm.rows) {
        r.cycles = r.ports ? double(r.uops) / double(r.ports) : 0.0;
        if (r.cycles > best) {
            best = r.cycles;
            pm.bottleneck = std::format("{} ({})", r.group, r.cls);
        }
    }
    const double fe = pm.frontend_width ? double(pm.fused_uops) / double(pm.frontend_width) : 0.0;
    if (fe > best) {
        best = fe;
        pm.bottleneck = std::format("front-end ({}-wide rename/dispatch)", pm.frontend_width);
    }
    pm.ii_cycles = best;
    if (best > 0) {
        pm.flops_per_cycle = pm.flops_per_iter / best;
        pm.bytes_per_cycle = pm.bytes_per_iter / best;
    }
    pm.intensity = pm.bytes_per_iter > 0 ? pm.flops_per_iter / pm.bytes_per_iter : 0.0;
}

// ------------------------------------------------------------------------------ x86-64 view
inline constexpr const char* kVecName = "ymm";

inline bool x86_is_store(const hv::XInst& x) {
    if (!x.mem) return false;
    if (x.vex) {
        if (x.map == 1 && (x.opc == 0x11 || x.opc == 0x29 || x.opc == 0x2B || x.opc == 0x7F || x.opc == 0xE7 || x.opc == 0x13 || x.opc == 0x17)) return true;
        if (x.map == 1 && x.pp == 1 && (x.opc == 0x7E || x.opc == 0xD6)) return true;  // vmovd/vmovq m, xmm
        if (x.map == 2 && (x.opc == 0x2E || x.opc == 0x2F || x.opc == 0x8E)) return true;
        if (x.map == 3 && (x.opc == 0x19 || x.opc == 0x39 || x.opc == 0x17)) return true;
        return false;
    }
    if (x.two_byte) return x.op2 == 0x11 || x.op2 == 0x29 || x.op2 == 0x2B;
    return x.op == 0x88 || x.op == 0x89 || x.op == 0xC6 || x.op == 0xC7;
}

inline uint32_t x86_mem_width(const hv::XInst& x) {
    const std::string& m = x.mnemonic;
    if (x.vex && x.map == 2 && x.pp == 1) {  // broadcast / widening loads read less than the destination width
        switch (x.opc) {
            case 0x78: return 1;                          // vpbroadcastb m8
            case 0x79: return 2;                          // vpbroadcastw m16
            case 0x18: case 0x58: return 4;               // vbroadcastss / vpbroadcastd m32
            case 0x19: case 0x59: return 8;               // vbroadcastsd / vpbroadcastq m64
            case 0x1A: case 0x5A: return 16;              // vbroadcastf128 / vbroadcasti128 m128
            case 0x20: case 0x23: case 0x25: case 0x30: case 0x33: case 0x35: return x.L ? 16 : 8;  // vpmovsx/zx bw, wd, dq
            case 0x21: case 0x24: case 0x31: case 0x34: return x.L ? 8 : 4;                         // bd, wq
            case 0x22: case 0x32: return x.L ? 4 : 2;                                               // bq
            default: break;
        }
    }
    if (!x.vex && x.two_byte && (x.op2 == 0xB6 || x.op2 == 0xBE)) return 1;  // movzx / movsx r, m8
    if (!x.vex && x.two_byte && (x.op2 == 0xB7 || x.op2 == 0xBF)) return 2;  // movzx / movsx r, m16
    if (!x.vex && x.two_byte && x.op2 >= 0x90 && x.op2 <= 0x9F) return 1;   // setcc m8
    if (m == "vbroadcastss" || m == "vpbroadcastd" || m == "vmovd" || m.ends_with("ss")) return 4;
    if (m == "vmovq" || m == "vbroadcastsd" || m.ends_with("sd")) return 8;
    if (m == "vgatherdps") return 32;
    if (m.starts_with("prefetch")) return 0;
    if (x.vex) return (x.L && m != "vextractf128" && m != "vextracti128") ? 32 : 16;
    return uint32_t(std::max(1, x.opsize / 8));
}

inline double x86_flops(const hv::XInst& x) {
    const std::string& m = x.mnemonic;
    const double lanes = m.ends_with("ss") ? 1.0 : m.ends_with("sd") ? 1.0 : m.ends_with("pd") ? (x.L ? 4.0 : 2.0) : (x.L ? 8.0 : 4.0);
    if (m.starts_with("vfmadd") || m.starts_with("vfmsub") || m.starts_with("vfnmadd")) return 2.0 * lanes;
    for (const char* p : {"vaddp", "vsubp", "vmulp", "vmaxp", "vminp", "vaddss", "vsubss", "vmulss", "vmaxss", "vminss", "vdivp", "vdivss",
                          "vaddsd", "vsubsd", "vmulsd", "vmaxsd", "vminsd", "vdivsd", "vsqrt"}) {
        if (m.starts_with(p)) return lanes;
    }
    return 0.0;
}

// Phase 2.2 constructs used by a unit ("" if none): wave.while / wave.if results / wave.switch / checked division /
// call.direct / @module @fn / abi.spill_frame(auto, ..) / abi.call_graph(..).
inline std::string phase22_constructs(const UnitIR& ir) {
    std::set<std::string> used;
    std::function<void(const std::vector<Stmt>&)> walk = [&](const std::vector<Stmt>& body) {
        for (const Stmt& s : body) {
            const std::string& h = s.head;
            if (h == "wave.while" || h.starts_with("wave.while ")) used.insert("wave.while");
            if (h.starts_with("wave.if ")) used.insert("wave.if");
            if (h.starts_with("wave.switch")) used.insert("wave.switch");
            if (h.find(".checked(") != std::string::npos) used.insert("checked division");
            if (h.find("call.direct(") != std::string::npos) used.insert("call.direct");
            if (h.starts_with("abi.spill_frame(auto")) used.insert("abi.spill_frame(auto)");
            if (h.starts_with("abi.call_graph(")) used.insert("abi.call_graph");
            walk(s.body);
        }
    };
    for (const Directive& d : ir.directives) {
        if (d.name == "module") used.insert("@module");
        if (d.name == "fn") used.insert("@fn");
        walk(d.body);
    }
    std::string s;
    for (const std::string& u : used) s += (s.empty() ? "" : ", ") + u;
    return s;
}

inline void build_x86(const UnitIR& ir, const ProjectOptions& opt, ArchView& v, Phase24Meta* p24 = nullptr, RealTimeMeta* rt = nullptr) {
    v.arch = "x86_64";
    v.target = "x86_64.avx2_golden_cove";
    v.vector_width_f32 = 8;
    // uop.lower(wave_ssa) units go through compile_wave_unit(): it also returns the @module FunctionSpans the TCB
    // must certify, and the per-function frames for the static call-graph table (Phase 2.2).
    const Directive* si = ir.find("silicon");
    size_t n_tmpl = 0, n_lower = 0;
    if (si) {
        for (const Stmt& s : si->body) {
            n_tmpl += s.head.starts_with("uop.template(");
            n_lower += s.head.starts_with("uop.lower(");
            if (s.head.starts_with("abi.spill_frame(")) v.spill_decl = s.head;
            if (s.head.starts_with("abi.call_graph(")) v.call_graph_decl = s.head;
        }
    }
    std::vector<FunctionSpan> spans;
    std::vector<wave::FnStats> fns;
    uint32_t entry_depth = 0, entry_stack = 0;
    std::expected<CompiledKernel, std::string> k = std::unexpected(std::string("not compiled"));
    if (si && ir.find("unit") && n_lower == 1 && n_tmpl == 0) {
        auto u = compile_wave_unit(ir);
        if (!u) {
            v.unavailable_reason = u.error();
            return;
        }
        k = std::move(u->kernel);
        spans = std::move(u->fn_spans);
        fns = std::move(u->fns);
        entry_depth = u->call_depth;
        entry_stack = u->call_stack_bytes;
    } else {
        k = compile_unit(ir);
    }
    if (!k) {
        v.unavailable_reason = k.error();
        return;
    }
    v.available = true;
    v.lowering = k->template_name.empty() ? std::string("uop.lower(wave_ssa)") : k->template_name;
    v.abi = abi::abi_name(k->abi);
    v.code_bytes = k->code.size();
    const VerificationCertificate cert = certify_unit(ir, k->code, spans);
    v.spill_frame = cert.uses_spill_frame;
    v.saved_gprs = cert.saved_gprs;
    v.saved_xmms = cert.saved_xmms;
    v.frame_bytes = cert.frame_bytes;
    if (!fns.empty()) {
        v.scratch_bytes = fns.front().slot_bytes;
        for (const wave::FnStats& f : fns) v.spill_count += f.spills;
    }
    v.cg_depth = cert.call_graph_depth;
    v.cg_max_stack = cert.call_graph_max_stack;
    v.cg_entry_depth = entry_depth;
    v.cg_entry_stack = entry_stack;
    v.call_graph = fns.size() > 1 || !spans.empty() || !v.call_graph_decl.empty() || (!fns.empty() && cert.uses_spill_frame);
    if (v.call_graph) {
        for (size_t i = 0; i < fns.size(); ++i) {
            const wave::FnStats& f = fns[i];
            CallGraphRow row;
            row.name = f.name;
            row.entry = i == 0;
            row.offset = f.offset;
            row.size = f.size;
            row.frame_bytes = f.frame_bytes;
            row.scratch_bytes = f.slot_bytes;
            row.saved_gprs = f.save_gprs;
            row.saved_xmms = f.save_xmms;
            row.spills = f.spills;
            row.stack_bytes = f.stack_bytes;
            row.stack_bound = f.stack_bound == UINT32_MAX ? std::string("-") : std::to_string(f.stack_bound);
            row.depth = f.depth;
            for (int c : f.callees) row.callees.push_back(c >= 0 && size_t(c) < fns.size() ? fns[size_t(c)].name : std::format("#{}", c));
            v.cg_rows.push_back(std::move(row));
        }
    }
    v.inst_count = cert.inst_count;
    v.tcb_verified = cert.verified;
    v.tcb_diagnostics = cert.diagnostics;
    v.cert_digest = to_hex(cert.cert_digest);
    v.wcet_breakdown = cert.wcet_breakdown;  // Phase 4.7C (not part of cert_digest)
    if (rt) {
        rt->analysed = true;
        rt->upper = cert.wcet_upper_cycles;
    }
    v.frame_mode = cert.uses_spill_frame
                       ? std::format("abi.spill_frame (saved gprs=0x{:04x}, xmms=0x{:04x}, frame={} B)", cert.saved_gprs, cert.saved_xmms, cert.frame_bytes)
                       : std::string("leaf (zero-stack, Win64 volatile-only)");
    if (cert.uses_spill_frame && !fns.empty()) {
        v.frame_mode += std::format(", scratch={} B, {} spill(s)", v.scratch_bytes, v.spill_count);
    }
    if (opt.run_hybrid && cert.verified) {
        const HybridVerifyReport h = verify_hybrid(ir, k->code, cert);
        v.hybrid_verdict = h.verdict();
        for (const TierReport* t : {&h.tier1, &h.tier2, &h.tier3}) {
            v.hybrid_tiers.push_back(std::format("{}: {} ({} obligations) {}", t->name, t->pass ? "PASS" : "FAIL", t->obligations, t->summary));
            v.hybrid_proofs.emplace_back(t->name, t->proofs);  // Phase 4.7C
            v.witnesses.insert(v.witnesses.end(), t->witnesses.begin(), t->witnesses.end());
        }
    } else {
        v.hybrid_verdict = cert.verified ? "not run" : "skipped (TCB rejected)";
    }
    v.emulator = cert.granted_caps != 0 ? std::string("native host x86-64 (ffi_call_wave_supervised: capability sandbox + SupervisoryWatchdog; see `jot run` / `jot bench`)")
                                        : std::string("native host x86-64 (FFI-gated execution; see `jot verify` / `jot bench`)");
    // Phase 2.4: the sealed __jot_cap_gate final span is verified byte-for-byte by the TCB; its 8-byte read-only dispatch slot
    // is DATA, so operand recovery (live ranges, ports) covers the unit's own instructions only.
    std::vector<DecodedInst> code_listing;
    for (const DecodedInst& d : cert.listing) {
        if (!cert.uses_cap_gate || d.offset < cert.cap_gate_offset) code_listing.push_back(d);
    }
    auto ops = hv::recover_operands(k->code, code_listing);
    if (p24) {
        p24->mc = true;
        p24->cert_granted = cert.granted_caps;
        p24->cert_used = cert.used_caps;
        p24->cert_watchdog = cert.uses_watchdog;
        p24->gate = cert.uses_cap_gate;
        p24->gate_offset = cert.cap_gate_offset;
        p24->slot_offset = cert.cap_slot_offset;
        p24->code_bytes = k->code.size();
        if (ops) {
            const std::vector<hv::XInst>& X = *ops;
            for (size_t i = 0; i < X.size(); ++i) {
                const hv::XInst& x = X[i];
                if (cert.uses_cap_gate && x.call && x.target == int64_t(cert.cap_gate_offset)) {
                    ++p24->gate_calls;
                    // the `mov ecx, imm32` (B9 id) immediately before the call names the CapOpId
                    const bool mov_ecx = i > 0 && !X[i - 1].vex && !X[i - 1].two_byte && X[i - 1].op == 0xB9;
                    p24->gate_ops.push_back(mov_ecx ? uint32_t(X[i - 1].imm) : 0u);
                }
                // canonical poll: mov r, [base + abi::kCtxWatchdogFlagOffset] ; mov r, [r]
                if (i + 1 < X.size() && !x.vex && !x.two_byte && x.op == 0x8B && x.mem && x.m.index < 0 && x.m.disp == abi::kCtxWatchdogFlagOffset &&
                    !X[i + 1].vex && !X[i + 1].two_byte && X[i + 1].op == 0x8B && X[i + 1].mem && X[i + 1].m.base == x.reg && X[i + 1].m.index < 0 &&
                    X[i + 1].m.disp == 0) {
                    ++p24->polls_mc;
                }
            }
        }
    }
    // Provenance rows: TCB listing joined with the encoder's map (encoder text only if the TCB agrees).
    std::map<size_t, const ProvenanceEntry*> prov;
    for (const ProvenanceEntry& p : k->provenance) prov[p.pc_offset] = &p;
    for (const DecodedInst& d : cert.listing) {
        ProvRow r;
        r.pc = d.offset;
        r.bytes = hex_bytes(k->code, d.offset, d.length);
        auto it = prov.find(d.offset);
        if (it != prov.end()) {
            const std::string& desc = it->second->asm_desc;
            r.disasm = desc.starts_with(d.mnemonic) ? desc : std::format("{}  [encoder said: {}]", d.mnemonic, desc);
            r.l2 = it->second->layer2_op;
            r.l0 = it->second->layer0_axiom;
        } else {
            r.disasm = d.mnemonic;
        }
        v.provenance.push_back(std::move(r));
    }
    if (!ops) {
        v.unavailable_reason = "operand recovery: " + ops.error();
        return;
    }
    // Live ranges.
    std::map<std::string, RegUse> regs;
    std::vector<std::string> order;
    for (int r = 0; r < 16; ++r) order.push_back(std::format("g{:02}", r));
    for (int r = 0; r < 16; ++r) order.push_back(std::format("v{:02}", r));
    auto use_g = [&](int r, size_t pc) {
        if (r < 0 || r > 15) return;
        RegUse& u = regs[std::format("g{:02}", r)];
        u.name = hv::kGprNames[r];
        if (u.pcs.empty() || u.pcs.back() != pc) u.pcs.push_back(pc);
    };
    auto use_v = [&](int r, size_t pc) {
        if (r < 0 || r > 15) return;
        RegUse& u = regs[std::format("v{:02}", r)];
        u.name = std::format("{}{}", kVecName, r);
        u.simd = true;
        if (u.pcs.empty() || u.pcs.back() != pc) u.pcs.push_back(pc);
    };
    std::vector<size_t> pcs;
    size_t rsp_stores = 0;
    for (const hv::XInst& x : *ops) {
        pcs.push_back(x.offset);
        // Operand-free instructions: their ModRM / opcode fields name no register. lfence / mfence / sfence
        // (0F AE E8 / F0 / F8) encode the fence kind in ModRM (rm = 0 is not rax), the multi-byte nop's
        // memory operand (0F 1F /0) is never dereferenced, and vzeroupper / ret / nop take no operands.
        const bool fence = !x.vex && x.two_byte && x.op2 == 0xAE && !x.mem && x.digit >= 5;
        const bool nop = !x.vex && ((x.two_byte && x.op2 == 0x1F) || (!x.two_byte && x.op == 0x90 && !x.f3));
        const bool vzu = x.vex && x.map == 1 && x.opc == 0x77;
        if (fence || nop || vzu || x.flow == Flow::Ret) continue;
        if (x.mem) {
            use_g(x.m.base, x.offset);
            if (x.m.vsib) use_v(x.m.index, x.offset);
            else use_g(x.m.index, x.offset);
            if (x.m.base == 4 && x86_is_store(x)) ++rsp_stores;
        }
        if (x.vex) {
            const tcb_detail::VexOp* e = tcb_detail::find_vex(x.map, x.pp, x.opc);
            auto by_kind = [&](tcb_detail::RK kind, int r) {
                if (kind == tcb_detail::RK::Gpr) use_g(r, x.offset);
                else if (kind == tcb_detail::RK::Vec) use_v(r, x.offset);
            };
            if (e) {
                by_kind(e->reg, x.reg);
                if (hv::vex_uses_vvvv(x)) by_kind(e->vvvv, x.vvvv);  // reserved vvvv (1111b) names no register
                if (!x.mem) by_kind(e->rm, x.rm);
                if (e->is4) use_v(x.is4, x.offset);
            } else if (x.mnemonic == "vgatherdps") {
                use_v(x.reg, x.offset);
                use_v(x.vvvv, x.offset);
            }
        } else {
            const uint8_t op = x.op;
            // opcode-extension forms name no register in ModRM.reg (setcc 0F 90..9F: reg is ignored)
            const bool ext = x.two_byte ? (x.op2 == 0x18 || x.op2 == 0xAE || x.op2 == 0x1F || (x.op2 >= 0x90 && x.op2 <= 0x9F))
                                        : ((op >= 0x80 && op <= 0x83) || op == 0xC0 || op == 0xC1 || (op >= 0xD0 && op <= 0xD3) || op == 0xF6 ||
                                           op == 0xF7 || op == 0xFE || op == 0xFF || op == 0xC6 || op == 0xC7);
            if (x.has_modrm && !ext) use_g(x.reg, x.offset);
            if (x.has_modrm && !x.mem) use_g(x.rm, x.offset);
            use_g(x.embedded, x.offset);
        }
    }
    finish_live(v, regs, pcs, k->code.size(), order);
    v.spills = rsp_stores > size_t(std::popcount(cert.saved_xmms)) ? rsp_stores - size_t(std::popcount(cert.saved_xmms)) : 0;
    // Hot loop.
    ProjectorPortModel& pm = v.ports;
    pm.machine = "Golden Cove (P0/P1 FMA/Vec, P2/P3/P10 Load, P4/P7/P8/P9 Store, P0156 ALU/Branch; 6-wide rename)";
    pm.frontend_width = 6;
    size_t lo = k->hot_loop_offset, len = k->hot_loop_bytes;
    if (len == 0) {
        for (const hv::XInst& x : *ops) {
            if (x.flow == Flow::Jcc && x.target >= 0 && size_t(x.target) <= x.offset) {
                lo = size_t(x.target);
                len = x.offset + x.length - lo;
                break;
            }
        }
    }
    pm.loop_offset = lo;
    pm.loop_bytes = len;
    PortRow vec{"P0/P1", "FMA/Vec", 2, 0, 0}, ld{"P2/P3/P10", "Load", 3, 0, 0}, st{"P4/P7/P8/P9", "Store (2/cycle)", 2, 0, 0},
        alu{"P0156", "ALU/Branch", 4, 0, 0};
    std::map<size_t, uint32_t> window;
    const hv::XInst* prev = nullptr;
    for (const hv::XInst& x : *ops) {
        if (x.offset < lo || x.offset >= lo + len) continue;
        ++pm.loop_insts;
        const std::string& m = x.mnemonic;
        const bool store = x86_is_store(x);
        uint32_t fused = 1;
        if (m.starts_with("nop")) {
            ++window[x.offset / 64];
            ++pm.fused_uops;
            prev = &x;
            continue;
        }
        if (x.flow == Flow::Jcc || x.flow == Flow::Jmp) {
            const bool fusible = prev && !prev->vex && (hv::alu_kind(*prev) >= 0 || hv::is_dec(*prev) || hv::is_inc(*prev) || hv::is_test(*prev));
            if (fusible) fused = 0;  // macro-fused with the preceding cmp/test/dec/add
            else ++alu.uops;
        } else if (m.starts_with("prefetch")) {
            ++ld.uops;
        } else if (m == "vgatherdps") {
            ld.uops += 8;
            vec.uops += 4;
            pm.bytes_per_iter += 32;
        } else if (store) {
            if (m.starts_with("vmaskmov") || m.starts_with("vpmaskmov")) {
                st.uops += 8;
                vec.uops += 2;
            } else {
                ++st.uops;
            }
            pm.bytes_per_iter += x86_mem_width(x);
        } else {
            if (x.mem) {
                ++ld.uops;
                pm.bytes_per_iter += x86_mem_width(x);
            }
            // pure loads (no P0/P1 / ALU uop): vector moves + broadcasts of f32 / f64 / integers, GPR mov / movzx / movsx
            const bool pure_move = (m == "vmovaps" || m == "vmovups" || m == "vmovss" || m == "vbroadcastss" || m == "vmovdqa" ||
                                    m == "vmovdqu" || m == "vpbroadcastd" || m == "vmovapd" || m == "vmovupd" || m == "vmovsd" ||
                                    m == "vmovq" || m == "vbroadcastsd" || m == "vpbroadcastq") && x.mem;
            const bool gpr_load = !x.vex && x.mem && (x.op == 0x8B || x.op == 0x8A || (x.two_byte && (x.op2 == 0xB6 || x.op2 == 0xB7 || x.op2 == 0xBE || x.op2 == 0xBF)));
            if (x.vex && !pure_move) ++vec.uops;
            else if (!x.vex && !gpr_load) ++alu.uops;
        }
        pm.flops_per_iter += x86_flops(x);
        pm.fused_uops += fused;
        window[x.offset / 64] += fused;
        prev = &x;
    }
    pm.rows = {vec, ld, st, alu};
    uint32_t worst = 0;
    for (const auto& [w, n] : window) worst = std::max(worst, n);
    pm.frontend_fit = worst <= 18 && pm.fused_uops <= 4096;
    pm.frontend_note = std::format("DSB: {} fused uops over {} x 64B window(s), max {} per window (limit 18 = 3 ways x 6) -> {}", pm.fused_uops,
                                   window.size(), worst, pm.frontend_fit ? "fits (LSD/DSB-resident)" : "MITE fallback likely");
    finish_ports(pm);
}

// ------------------------------------------------------------------------------ ARM64 view
// AAPCS64 names of a saved-register bitmask (bit r = x<r> / d<r>).
inline std::string arm64_mask_names(uint32_t m, char cls) {
    std::string s;
    for (unsigned r = 0; r < 32; ++r) {
        if ((m >> r) & 1u) s += std::format("{}{}{}", s.empty() ? "" : ", ", cls, r);
    }
    return s.empty() ? std::string("none") : s;
}

// Neoverse V2 port model of the instructions in [pm.loop_offset, pm.loop_offset + pm.loop_bytes) of a TCB listing.
inline void arm64_port_model(ProjectorPortModel& pm, const std::vector<Arm64DecodedInst>& listing) {
    pm.machine = "Neoverse V2 (V0/V1 ASIMD, L0/L1 Load, S0/S1 Store, I0..I3 Int/Branch; 8-wide dispatch)";
    pm.frontend_width = 8;
    PortRow vp{"V0/V1", "ASIMD/FP", 2, 0, 0}, lp{"L0/L1", "Load", 2, 0, 0}, sp{"S0/S1", "Store", 2, 0, 0}, ip{"I0..I3", "Int/Branch", 4, 0, 0};
    bool prev_flags = false;
    for (const Arm64DecodedInst& d : listing) {
        if (d.offset < pm.loop_offset || d.offset >= pm.loop_offset + pm.loop_bytes) continue;
        ++pm.loop_insts;
        const std::string& m = d.mnemonic;
        const std::string op = m.substr(0, m.find(' '));
        uint32_t fused = 1;
        const double lanes = m.find(".4s") != std::string::npos ? 4.0 : m.find(".2d") != std::string::npos ? 2.0 : 1.0;
        const bool load = op.starts_with("ldr") || op == "ldp" || op.starts_with("ldur");
        const bool store = op.starts_with("str") || op == "stp" || op.starts_with("stur");
        if (load || store) {
            // access width from the mnemonic suffix (ldrb / ldrh / ldrsw ...) or the first register's class (q / x / d / w / s / h / b)
            const char rc = m.size() > op.size() + 1 ? m[op.size() + 1] : '?';
            uint32_t width = rc == 'q' ? 16 : (rc == 'x' || rc == 'd') ? 8 : rc == 'h' ? 2 : rc == 'b' ? 1 : 4;
            if (op == "ldrb" || op == "strb" || op == "ldrsb") width = 1;
            else if (op == "ldrh" || op == "strh" || op == "ldrsh") width = 2;
            else if (op == "ldrsw") width = 4;
            if (op == "ldp" || op == "stp") width *= 2;
            (load ? lp : sp).uops++;
            if (m.find("], #") != std::string::npos || m.find("]!") != std::string::npos) ++ip.uops;  // pre / post-index writeback
            pm.bytes_per_iter += width;
        } else if (op == "prfm") {
            ++lp.uops;
        } else if (op.starts_with("b.") || op == "b" || op == "cbz" || op == "cbnz" || op == "tbz" || op == "tbnz" || op == "bl") {
            if (prev_flags && op.starts_with("b.")) fused = 0;  // subs/cmp + b.cc fusion
            else ++ip.uops;
        } else if (op.starts_with("f") || op == "dup" || op == "scvtf" || op == "ucvtf" || op == "ins" || op == "umov" || op == "bsl" ||
                   op == "cmhi" || op == "cmeq" || op == "cmgt" || m.find(".16b") != std::string::npos || m.find(".s[") != std::string::npos ||
                   m.find(".d[") != std::string::npos || (lanes > 1.0)) {
            ++vp.uops;  // ASIMD / FP pipe (incl. dup, ins/umov lane moves, eor/orr .16b, conversions)
            if (op == "fmla") pm.flops_per_iter += 2.0 * lanes;
            else if (op == "fmadd" || op == "fmsub") pm.flops_per_iter += 2;
            else if (op == "fadd" || op == "fsub" || op == "fmul" || op == "fdiv" || op == "fsqrt" || op == "fminnm" || op == "fmaxnm" || op == "fmin" ||
                     op == "fmax" || op == "faddp")
                pm.flops_per_iter += lanes;
        } else {
            ++ip.uops;
        }
        prev_flags = (op == "subs" || op == "cmp" || op == "adds" || op == "cmn" || op == "tst" || op == "ands");
        pm.fused_uops += fused;
    }
    pm.rows = {vp, lp, sp, ip};
    pm.frontend_fit = pm.fused_uops <= 1536;
    pm.frontend_note = std::format("MOP cache: {} macro-ops in the loop body (capacity 1536) -> {}", pm.fused_uops, pm.frontend_fit ? "fits" : "does not fit");
    finish_ports(pm);
}

// The hot loop of a generic unit: the innermost backward branch (no other backward branch inside its range) of the entry span
// with the most instructions; the whole entry span when the unit is straight-line.
inline void arm64_hot_loop(ProjectorPortModel& pm, const std::vector<Arm64DecodedInst>& listing, size_t entry_end) {
    struct Loop {
        size_t lo, hi;
    };
    std::vector<Loop> loops;
    for (const Arm64DecodedInst& d : listing) {
        if (d.offset >= entry_end) break;
        if ((d.flow == Arm64Flow::Branch || d.flow == Arm64Flow::CondBranch) && d.target >= 0 && size_t(d.target) <= d.offset) {
            loops.push_back({size_t(d.target), d.offset + 4});
        }
    }
    size_t best_lo = 0, best_hi = entry_end, best_n = 0;
    bool found = false;
    for (const Loop& l : loops) {
        const bool inner = std::ranges::none_of(loops, [&](const Loop& o) { return &o != &l && o.lo >= l.lo && o.hi <= l.hi && (o.hi - o.lo) < (l.hi - l.lo); });
        if (!inner) continue;
        const size_t n = (l.hi - l.lo) / 4;
        if (!found || n > best_n) {
            best_lo = l.lo;
            best_hi = l.hi;
            best_n = n;
            found = true;
        }
    }
    pm.loop_offset = best_lo;
    pm.loop_bytes = best_hi - best_lo;
}

// Platform-stable 64-bit FNV-1a of a unit name (std::hash is implementation-defined: MSVC and libstdc++ would otherwise draw
// different input sequences for the same unit, so a cross-ISA run could not be reproduced on the other toolchain).
inline uint64_t stable_name_hash(std::string_view s) noexcept {
    uint64_t h = 0xCBF2'9CE4'8422'2325ull;
    for (unsigned char c : s) h = (h ^ c) * 0x0000'0100'0000'01B3ull;
    return h;
}

// IEEE 754-2019 §6.2.3 leaves the payload of a NaN result implementation-defined when operands are NaN, and x86-64
// (mulss / vfmadd*: first-source priority) and AArch64 (fmul / fmadd: Rn / Ra priority, FPCR.DN = 0) pick different operands,
// so two conforming lowerings may return differently-payloaded NaNs for the same NaN input. Cross-ISA parity therefore accepts
// "both NaN" in an f32 / f64 slot (reported separately); every other bit, including every non-NaN float, must match exactly.
inline bool both_nan(uint64_t a, uint64_t b, unsigned width) noexcept {
    if (width == 4) return std::isnan(std::bit_cast<float>(uint32_t(a))) && std::isnan(std::bit_cast<float>(uint32_t(b)));
    return std::isnan(std::bit_cast<double>(a)) && std::isnan(std::bit_cast<double>(b));
}

// (offset, width) of every f32 / f64 slot inside one element of type `t`: scalars, SIMD lanes and nested @type struct fields.
// Enum payloads are left out on purpose (their bytes are only meaningful under the tag), so they stay bit-exact.
inline void float_slots(const TypeRegistry& types, std::string_view t, size_t base, std::vector<std::pair<size_t, unsigned>>& out,
                        unsigned depth = 0) {
    if (depth > 64) return;
    if (auto sc = parse_scalar(t)) {
        if (scalar_is_float(*sc)) out.emplace_back(base, unsigned(scalar_size(*sc)));
        return;
    }
    if (auto v = parse_vec(t)) {
        const ScalarTy e = vec_elem(*v);
        if (!scalar_is_float(e)) return;
        for (size_t l = 0; l < vec_lanes(*v); ++l) out.emplace_back(base + l * scalar_size(e), unsigned(scalar_size(e)));
        return;
    }
    if (const StructDecl* sd = types.find_struct(t)) {
        for (const StructField& f : sd->fields) float_slots(types, f.type_name, base + f.offset, out, depth + 1);
    }
}

// 0: bit-identical, 1: identical except NaN payloads in float slots, 2: differs.
inline int region_cmp_nan(const uint8_t* x, const uint8_t* a, size_t n, size_t es, const std::vector<std::pair<size_t, unsigned>>& slots) {
    if (n == 0 || std::memcmp(x, a, n) == 0) return 0;
    if (slots.empty() || es == 0 || n % es != 0) return 2;
    std::vector<uint8_t> in_slot(es, 0);
    for (const auto& [off, w] : slots) {
        if (off + w > es) return 2;
        std::fill_n(in_slot.begin() + ptrdiff_t(off), w, uint8_t(1));
    }
    for (size_t e = 0; e < n; e += es) {
        for (size_t b = 0; b < es; ++b) {
            if (!in_slot[b] && x[e + b] != a[e + b]) return 2;
        }
        for (const auto& [off, w] : slots) {
            uint64_t xv = 0, av = 0;
            std::memcpy(&xv, x + e + off, w);
            std::memcpy(&av, a + e + off, w);
            if (xv != av && !both_nan(xv, av, w)) return 2;
        }
    }
    return 1;
}

// Emulator run of a generic unit over the hybrid verifier's input classes (hv::p23::fill_inputs: trip dimension, pow2 capacities,
// bounded extents, UTF-8 byte classes, special / small / ascending data), on the certified AArch64 emulator (AAPCS64 callee-saved
// canaries checked at every return), compared with the @wave reference interpreter (hv::p23::run_ir) where it covers the unit:
// integers / regions bit-exact, f32 / f64 results bit-exact or, under fp.mode(bounded_reassoc), within (N + 2) * 4 ulp; a NaN in
// an f32 / f64 result or region slot may differ only in its payload (both_nan, reported separately).
inline std::string arm64_generic_parity(const UnitIR& ir, const Arm64CompiledUnit& u, const Arm64Certificate& cert) {
    namespace p23 = hv::p23;
    namespace p22 = hv::p22;
    const hv::UnitModel M = hv::build_model(ir);
    if (M.params.size() != u.params.size()) return "FAIL: the reference model and the AAPCS64 signature disagree on the parameter count";
    const bool reassoc = M.fp_mode.find("bounded_reassoc") != std::string::npos;
    const size_t n_regions = size_t(std::ranges::count_if(M.params, [](const hv::Param& p) { return p.region; }));
    static constexpr uint64_t kAnyNs[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 64};
    // req proof.pow2 on the trip dimension: any other size is outside the contract (the FFI gate refuses it)
    static constexpr uint64_t kPow2Ns[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};
    const bool pow2_trip = M.trip >= 0 && M.is_pow2_param(M.params[size_t(M.trip)].name);
    const std::span<const uint64_t> kNs = pow2_trip ? std::span<const uint64_t>(kPow2Ns) : std::span<const uint64_t>(kAnyNs);
    std::vector<std::vector<std::pair<size_t, unsigned>>> slots(M.params.size());
    for (size_t pi = 0; pi < M.params.size(); ++pi) {
        if (M.params[pi].region) float_slots(M.types, M.params[pi].elem, 0, slots[pi]);
    }
    p22::Rng g{0x5EED'A64A'2025'0C0Dull ^ stable_name_hash(u.unit_name)};
    size_t runs = 0, ref_runs = 0, exact = 0, bounded = 0, nan_payload = 0;
    uint64_t max_hw = 0, steps = 0;
    uint32_t max_depth = 0;
    std::string ref_gap;
    for (uint64_t n : kNs) {
        for (int rep = 0; rep < 4; ++rep) {
            p23::Inputs in;
            p23::fill_inputs(M, in, n, rep, g);
            if (in.regs.size() != n_regions) return std::format("FAIL: N = {} run {}: a region extent is not evaluable", n, rep);
            std::vector<Arm64Arg> args;
            for (size_t pi = 0; pi < M.params.size(); ++pi) {
                if (in.region_of[pi] >= 0) args.push_back(Arm64Arg::region(in.regs[size_t(in.region_of[pi])].bytes, M.params[pi].mut));
                else args.push_back(Arm64Arg::u64(in.argv[pi]));
            }
            auto r = run_arm64_unit(u, cert, args);
            if (!r) return std::format("FAIL: N = {} run {}: {} ({})", n, rep, r.error().code, r.error().message);
            ++runs;
            steps += r->steps;
            max_hw = std::max(max_hw, r->stack_high_water);
            max_depth = std::max(max_depth, r->max_call_depth);
            const p23::IRun I = p23::run_ir(M, in);
            if (!I.ok) {
                if (ref_gap.empty()) ref_gap = I.err;
                continue;
            }
            ++ref_runs;
            bool nan_only = false;
            for (size_t pi = 0; pi < M.params.size(); ++pi) {
                if (in.region_of[pi] < 0) continue;
                const std::vector<uint8_t>& ref = I.regs[size_t(in.region_of[pi])].bytes;
                const int cmp = r->regions[pi].size() != ref.size()
                                    ? 2
                                    : region_cmp_nan(ref.data(), r->regions[pi].data(), ref.size(),
                                                     std::max<size_t>(M.params[pi].elem_bytes, 1), slots[pi]);
                if (cmp == 2) return std::format("FAIL: N = {} run {}: region {} differs from the @wave reference semantics", n, rep, M.params[pi].name);
                nan_only |= cmp == 1;
            }
            bool same = true, within = false;
            if (!u.void_ret) {
                if (u.ret_ty == wave::Ty::F64) {
                    const uint64_t a = r->v0_lo, b = I.ret;
                    same = a == b;
                    if (!same && both_nan(a, b, 8)) same = nan_only = true;
                    if (!same && reassoc) {
                        const auto key = [](uint64_t x) { return (x >> 63) ? ~x : x | (uint64_t(1) << 63); };  // monotone order of IEEE bits
                        const uint64_t ka = key(a), kb = key(b);
                        within = (ka > kb ? ka - kb : kb - ka) <= (n + 2) * 4;
                    }
                } else if (u.ret_ty == wave::Ty::F32) {
                    const uint32_t a = uint32_t(r->v0_lo);
                    same = a == uint32_t(I.ret) || std::bit_cast<uint32_t>(float(std::bit_cast<double>(I.ret))) == a;
                    if (!same && (both_nan(a, I.ret, 4) || both_nan(a, std::bit_cast<uint32_t>(float(std::bit_cast<double>(I.ret))), 4)))
                        same = nan_only = true;
                } else {
                    const int bits = p22::int_bits(M.ret_type) ? p22::int_bits(M.ret_type) : 64;
                    same = p22::trunc_to(r->x0, bits) == p22::trunc_to(I.ret, bits);
                }
            }
            if (same && nan_only) ++nan_payload;
            else if (same) ++exact;
            else if (within) ++bounded;
            else return std::format("FAIL: N = {} run {}: result differs from the @wave reference semantics", n, rep);
        }
    }
    std::string s = std::format("PASS {} emulator runs (N in {}, {} steps): AAPCS64 callee-saved x19..x29 / d8..d15 / sp intact at every ret, "
                                "stack high-water {} B <= certified {} B, max bl depth {}",
                                runs, pow2_trip ? "1..1024, powers of two" : "0..64", steps, max_hw, cert.call_graph_max_stack ? cert.call_graph_max_stack : cert.frame_bytes, max_depth);
    if (ref_runs) {
        s += std::format("; {}/{} == @wave reference semantics ({} bit-exact{}{})", exact + bounded + nan_payload, ref_runs, exact,
                         bounded ? std::format(", {} within the bounded_reassoc ulp bound", bounded) : std::string(),
                         nan_payload ? std::format(", {} equal up to IEEE 754 NaN payload", nan_payload) : std::string());
    }
    if (ref_runs < runs) {
        // Never let a run the reference interpreter could not evaluate count as value parity: the ABI / safety part above
        // passed for every run, but value parity against the @wave semantics is only PARTIAL (some runs) or SKIPPED (none).
        s += ref_runs == 0
                 ? std::format("; @wave reference parity SKIPPED (0/{} runs evaluable)", runs)
                 : std::format("; @wave reference parity PARTIAL ({}/{} runs evaluable)", ref_runs, runs);
        s += std::format("; value parity vs native x86-64 is checked by `jot bench` (phase2_5){}",
                         ref_gap.empty() ? std::string() : " (reference interpreter: " + ref_gap + ")");
    }
    return s;
}

inline void build_arm64(const UnitIR& ir, const ProjectOptions& opt, ArchView& v, RealTimeMeta* rt = nullptr) {
    v.arch = "arm64";
    v.target = std::string(kArm64Target);
    v.vector_width_f32 = 4;
    const std::string unit_name = ir.find("unit") ? ir.find("unit")->header : std::string("?");
    {
        // Phase 2.4 capability units are x86-64 only (docs/PHASE_2_4_SPEC.md): the sealed __jot_cap_gate, the Win64 host
        // dispatcher and the KernelCtx watchdog flag have no AAPCS64 lowering.
        uint32_t caps = 0;
        if (const Directive* cg = ir.find("cap.grant")) caps = tcb_detail::parse_cap_grant(cg->header, [](auto&&...) {}).value_or(0u);
        std::string first_op;
        std::function<void(const std::vector<Stmt>&)> scan = [&](const std::vector<Stmt>& body) {
            for (const Stmt& st : body) {
                if (first_op.empty()) {
                    if (const auto u = tcb_detail::find_cap_ops(st.head); !u.empty()) first_op = "cap." + u.front().name;
                }
                scan(st.body);
            }
        };
        for (const Directive& d : ir.directives) {
            if (d.name == "wave" || d.name == "fn") scan(d.body);
        }
        if ((caps & kKnownCapsMask) != 0 || !first_op.empty()) {
            v.unavailable_reason = std::format(
                "arm64: no {} lowering for Phase 2.4 capability unit '{}' (@cap.grant({}){}; __jot_cap_gate, jot_cap_dispatch and the "
                "KernelCtx watchdog flag are x86-64 Win64 only; Phase 2.4 targets x86_64.avx2_golden_cove only)",
                kArm64Target, unit_name, cap_mask_text(caps), first_op.empty() ? std::string() : ", uses " + first_op);
            return;
        }
    }
    // Template units (uop.template(...)) have a hand-derived ARM64 lowering or none at all (filter_gt_f32* / gemm_micro_6x16_f32:
    // x86-64-only templates); uop.lower(wave_ssa) units go through the unified dispatcher (generic @wave SSA compiler).
    size_t n_tmpl = 0, n_lower = 0;
    if (const Directive* si = ir.find("silicon")) {
        for (const Stmt& s : si->body) {
            n_tmpl += s.head.starts_with("uop.template(");
            n_lower += s.head.starts_with("uop.lower(");
            if (s.head.starts_with("abi.spill_frame(")) v.spill_decl = s.head;
            if (s.head.starts_with("abi.call_graph(")) v.call_graph_decl = s.head;
        }
    }
    std::expected<Arm64CompiledUnit, std::string> cu = std::unexpected(std::string("not compiled"));
    if (n_tmpl > 0 || n_lower != 1) {
        auto k = compile_unit_arm64(ir);
        if (!k) {
            v.unavailable_reason = k.error() + " (x86-64-only uop.template unit)";
            return;
        }
        cu = compile_arm64_unit(ir);
    } else {
        cu = compile_arm64_unit(ir);
    }
    if (!cu) {
        v.unavailable_reason = cu.error();
        return;
    }
    const Arm64CompiledUnit& u = *cu;
    const Arm64Certificate cert = verify_arm64_unit(u, merkle_root(ir));
    if (rt && cert.rt.wcet_budget != 0) {
        rt->arm64_analysed = true;
        rt->arm64_upper = cert.wcet_upper_cycles;
    }
    v.available = true;
    v.code_bytes = u.code.size();
    v.inst_count = cert.inst_count;
    v.tcb_verified = cert.verified;
    v.tcb_diagnostics = cert.diagnostics;
    v.cert_digest = to_hex(cert.cert_digest);
    v.hybrid_verdict = std::format("n/a (ARM64: {} TCB + architectural emulator)", cert.extended ? "JOT-ARM64-CERT/2" : "JOT-ARM64-CERT/1");
    if (u.kernel) {
        v.lowering = u.lowering;
        v.abi = arm64_abi_name(u.kernel->abi);
    } else {
        v.lowering = "uop.lower(wave_ssa) -> " + u.lowering;
        std::string sig;
        for (const Arm64ParamAbi& p : u.params) {
            const std::string reg = p.k == Arm64ParamAbi::K::Fp ? std::format("{}{}", p.ty == wave::Ty::F64 ? 'd' : 's', p.reg) : std::format("x{}", p.reg);
            sig += std::format("{}{}={}", sig.empty() ? "" : ", ", reg, p.name);
        }
        const std::string ret = u.void_ret ? std::string("void") : u.ret_ty == wave::Ty::F64 ? std::string("d0") : u.ret_ty == wave::Ty::F32 ? std::string("s0") : std::string("x0");
        v.abi = std::format("AAPCS64 {}({}) -> {}", u.unit_name, sig, ret);
    }
    // AAPCS64 structured spill frame + bl call graph (JOT-ARM64-CERT/2 facts, re-derived from the bytes by the TCB)
    v.spill_frame = cert.has_frame;
    v.saved_gprs = cert.saved_gprs;
    v.saved_xmms = cert.saved_vecs;
    v.frame_bytes = cert.frame_bytes;
    v.spill_count = int(u.spills);
    v.spills = u.spills;
    if (!cert.spans.empty() && cert.spans.front().has_frame) v.scratch_bytes = cert.spans.front().frame_bytes - cert.spans.front().saved_end;
    v.cg_depth = cert.call_graph_depth;
    v.cg_max_stack = cert.call_graph_max_stack;
    v.cg_entry_depth = u.call_depth;
    v.cg_entry_stack = u.call_stack_bytes;
    v.call_graph = u.generic && (u.fn_count > 1 || cert.has_frame || !v.call_graph_decl.empty());
    if (v.call_graph) {
        for (size_t i = 0; i < cert.spans.size(); ++i) {
            const Arm64SpanCert& sc = cert.spans[i];
            CallGraphRow row;
            row.name = sc.name;
            row.entry = i == 0;
            row.offset = sc.offset;
            row.size = sc.size;
            row.frame_bytes = sc.frame_bytes;
            row.scratch_bytes = sc.has_frame ? sc.frame_bytes - sc.saved_end : 0;
            row.saved_gprs = sc.saved_gprs;
            row.saved_xmms = sc.saved_vecs;
            row.spills = cert.spans.size() == 1 ? int(u.spills) : -1;
            row.stack_bytes = sc.stack_bytes;
            row.depth = sc.depth;
            row.stack_bound = "-";
            if (i > 0) {
                for (const Directive& d : ir.directives) {
                    if (d.name != "fn" || d.header.substr(0, d.header.find('(')) != sc.name) continue;
                    for (const Stmt& st : d.body) {
                        if (st.head.starts_with("proof.stack_bound(") && st.head.ends_with(")")) row.stack_bound = st.head.substr(18, st.head.size() - 19);
                    }
                }
            }
            for (uint32_t c : sc.callees) row.callees.push_back(c < cert.spans.size() ? cert.spans[c].name : std::format("#{}", c));
            v.cg_rows.push_back(std::move(row));
        }
    }
    if (!cert.has_frame) {
        v.frame_mode = "leaf (zero-stack, AAPCS64 volatile-only: x0..x17, v0..v7, v16..v31)";
    } else {
        v.frame_mode = std::format("AAPCS64 structured spill frame (F={} B: saved [{}] [{}], scratch={} B, {} spill(s))", cert.frame_bytes,
                                   arm64_mask_names(cert.saved_gprs, 'x'), arm64_mask_names(cert.saved_vecs, 'd'), v.scratch_bytes, u.spills);
    }
    if (u.fn_count > 1) v.frame_mode += std::format("; @module: {} functions, bl call depth {}, worst-case stack {} B", u.fn_count, cert.call_graph_depth,
                                                    cert.call_graph_max_stack);
    if (!opt.run_emulator) {
        v.emulator = "not run";
    } else if (!cert.verified) {
        v.emulator = "not run (ARM64 TCB rejected the unit)";
    } else if (u.kernel) {
        auto val = validate_arm64_unit(ir);
        if (!val) {
            v.emulator = "FAILED: " + val.error();
        } else {
            double worst = 0;
            for (const Arm64ValidationCase& c : val->cases) worst = std::max(worst, c.max_ratio);
            v.emulator = std::format("{} {}/{} sizes (IEEE-exact or Higham-bounded, max |err|/bound = {:.3f}), AAPCS64 callee-saved {}",
                                     val->all_ok ? "PASS" : "FAIL", val->passed(), val->cases.size(), worst,
                                     val->callee_saved_ok ? "intact" : "CLOBBERED");
        }
    } else {
        v.emulator = arm64_generic_parity(ir, u, cert);
    }
    std::map<size_t, const ProvenanceEntry*> prov;
    for (const ProvenanceEntry& p : u.provenance) prov[p.pc_offset] = &p;
    std::map<std::string, RegUse> regs;
    std::vector<std::string> order;
    for (int r = 0; r < 31; ++r) order.push_back(std::format("g{:02}", r));
    for (int r = 0; r < 32; ++r) order.push_back(std::format("v{:02}", r));
    std::vector<size_t> pcs;
    for (const Arm64DecodedInst& d : cert.listing) {
        pcs.push_back(d.offset);
        for (unsigned r = 0; r < 31; ++r) {
            if ((d.used_gprs >> r) & 1u) {
                RegUse& ru = regs[std::format("g{:02}", r)];
                ru.name = std::format("x{}", r);
                ru.pcs.push_back(d.offset);
            }
        }
        for (unsigned r = 0; r < 32; ++r) {
            if ((d.used_vecs >> r) & 1u) {
                RegUse& ru = regs[std::format("v{:02}", r)];
                ru.name = std::format("v{}", r);
                ru.simd = true;
                ru.pcs.push_back(d.offset);
            }
        }
        ProvRow row;
        row.pc = d.offset;
        row.bytes = hex_bytes(u.code, d.offset, 4);
        row.disasm = d.mnemonic;
        if (auto it = prov.find(d.offset); it != prov.end()) {
            row.l2 = it->second->layer2_op;
            row.l0 = it->second->layer0_axiom;
        }
        v.provenance.push_back(std::move(row));
    }
    finish_live(v, regs, pcs, u.code.size(), order);
    ProjectorPortModel& pm = v.ports;
    if (u.kernel) {
        pm.loop_offset = u.kernel->hot_loop_offset;
        pm.loop_bytes = u.kernel->hot_loop_bytes;
    } else {
        arm64_hot_loop(pm, cert.listing, u.spans.empty() ? u.code.size() : size_t(u.spans.front().offset) + u.spans.front().size);
    }
    arm64_port_model(pm, cert.listing);
}

inline std::string fmt_double(double d) { return std::format("{:.2f}", d); }

}  // namespace proj_detail

// =====================================================================================
// project_unit
// =====================================================================================
inline std::expected<ProjectionReport, std::string> project_unit(const UnitIR& ir, const ProjectOptions& opt = {}) {
    using namespace proj_detail;
    const Directive* unit = ir.find("unit");
    if (!unit) return std::unexpected(std::string("view: IR lacks @unit"));
    if (auto c = validate_canonical(ir); !c) return std::unexpected("view: non-canonical IR: " + c.error());
    ProjectionReport rep;
    rep.unit = unit->header;
    rep.merkle_root = to_hex(merkle_root(ir));
    if (const Directive* cap = ir.find("cap.grant")) rep.cap_grant = cap->header;
    if (const Directive* ax = ir.find("axiom")) {
        for (const Stmt& s : ax->body) {
            if (s.head.starts_with("fp.mode(")) rep.fp_mode = s.head;
        }
    }
    const IrCheckResult irc = verify_ir(ir);
    rep.ir_verdict = irc.ok ? "VERIFIED" : "REJECTED";
    rep.ir_diagnostics = irc.diagnostics;
    {
        const IrContract& c = irc.contract;
        auto pname = [&](size_t i) { return i < c.params.size() ? c.params[i].name : std::string("?"); };
        for (const auto& a : c.arena_reqs) {
            rep.p23.arena.push_back({pname(a.param_index), a.param_index < c.params.size() ? c.params[a.param_index].elem_type : std::string("?"),
                                     a.max_bytes, a.align});
        }
        for (const auto& b : c.borrow_reqs) rep.p23.borrows.emplace_back(pname(b.param_index), b.exclusive);
        for (uint8_t pi : c.pow2_params) rep.p23.pow2.push_back(pname(pi));
        std::function<void(const std::vector<Stmt>&)> count = [&](const std::vector<Stmt>& body) {
            for (const Stmt& s : body) {
                rep.p23.bounds += s.head.starts_with("proof.bounds(");
                count(s.body);
            }
        };
        for (const Directive& d : ir.directives) count(d.body);
        rep.rt.zero_alloc = c.zero_alloc;
        rep.rt.budget = c.wcet_budget;
        rep.rt.granted = c.granted_caps;
        for (const auto& p : c.params) {
            if (c.wcet_budget == 0 || p.is_region || p.type_text != "u64") continue;
            const auto b = tcb_detail::axiom_size_bound(ir, p.name);
            rep.rt.bounds.emplace_back(p.name, b ? std::to_string(*b) : std::string("unbounded"));
        }
        rep.p23.present = !rep.p23.arena.empty() || !rep.p23.borrows.empty() || !rep.p23.pow2.empty() || rep.p23.bounds > 0;
    }
    {
        // Phase 2.4: capability lattice of the IR (TCB parse of @cap.grant, every cap.* operation of @wave / @fn bodies)
        Phase24Meta& m = rep.p24;
        if (!rep.cap_grant.empty()) m.granted = tcb_detail::parse_cap_grant(rep.cap_grant, [](auto&&...) {}).value_or(0u);
        std::function<void(const std::vector<Stmt>&)> scan = [&](const std::vector<Stmt>& body) {
            for (const Stmt& st : body) {
                for (const tcb_detail::CapOpUse& u : tcb_detail::find_cap_ops(st.head)) {
                    const uint32_t id = cap_op_id_of(u.name);
                    const uint32_t bit = id == 0 ? uint32_t(kCapWatchdog) : id == UINT32_MAX ? 0u : required_cap_bit(id);
                    m.used |= cap_used_bits(bit, m.granted);
                    if (id == 0) ++m.polls_ir;
                    else ++m.io_sites;
                    auto it = std::ranges::find_if(m.ops, [&](const Phase24Meta::Op& o) { return o.name == u.name; });
                    if (it == m.ops.end()) m.ops.push_back(Phase24Meta::Op{u.name, id, bit, 1});
                    else ++it->sites;
                }
                scan(st.body);
            }
        };
        for (const Directive& d : ir.directives) {
            if (d.name == "wave" || d.name == "fn") scan(d.body);
        }
        m.present = (m.granted & kKnownCapsMask) != 0 || !m.ops.empty();
        const uint32_t unused = m.granted & ~m.used & kKnownCapsMask, ungranted = m.used & ~m.granted & kKnownCapsMask;
        if (ungranted) m.unused_note = std::format("USED BUT NOT GRANTED: {} (the Minimal TCB rejects the unit)", cap_mask_text(ungranted));
        else if (unused) m.unused_note = std::format("granted but statically unused: {} (least privilege: drop it from @cap.grant)", cap_mask_text(unused));
        else m.unused_note = m.present ? "none: every granted capability is statically used" : "none (pure unit: @cap.grant(none))";
        auto req = [&](uint32_t bit, std::string text) {
            if (m.granted & bit) m.sandbox.push_back(std::move(text));
        };
        if (m.granted & kIoCapsMask & kHostedCapsMask) {
            m.sandbox.push_back(std::format("host grant: jot run --allow {} (effective caps = granted & allowed; ffi_call_wave_supervised refuses "
                                            "a unit needing a capability the host did not allow)",
                                            replace_all(cap_mask_text(m.granted), ", ", ",")));
        }
        req(kCapStdio, "stdio: stdout captured into CapTelemetry::stdout_captured (CapPolicy.capture_stdio), stdin from CapPolicy.stdin_data");
        req(kCapFsRead, "fs_read: CapPolicy.fs_sandbox_root required (jot run --sandbox <dir>); relative paths only: no absolute / drive / UNC / "
                        "'..' / NUL / device names, canonical target strictly inside the root (symlinks resolved), path <= 4096 B");
        req(kCapFsWrite, "fs_write: CapPolicy.fs_sandbox_root required (jot run --sandbox <dir>); same path rules as fs_read, writes stay "
                         "inside the root; cap.fs_write_exec also sets mode 0755 on POSIX");
        req(kCapClock, "clock: monotonic nanoseconds (steady clock); cap.clock_wall_ns reads the Unix epoch time; no timezone access, no clock is set");
        req(kCapArgs, "args: CapPolicy.cli_args (jot run --arg <val> ...); cap.args_copy copies at most out_cap bytes");
        req(kCapRandom, "random: cap.random_bytes fills a buffer from the operating system's CSPRNG (charged to max_io_bytes); no seed is exposed");
        req(kCapTty, "tty: cap.tty_mode / tty_read_key / tty_size on the console of the process; under CapPolicy.capture_stdio a no-op mode, keys "
                     "from CapPolicy.stdin_data and 80 x 24; the saved console mode is restored when the call ends");
        req(kCapProc, "proc: child processes started directly (no shell, no .bat / .cmd), at most 16, stdin / stdout / stderr through pipes; a child "
                      "alive at cap.proc_close or at the end of the call is killed and reaped; NOT confined by --sandbox, refused with an ExePolicy");
        req(kCapExec, "exec: cap.exec_load maps a complete .dll / .so of a pure unit read+execute (never writable) only after sha256(code) == "
                      "the JOT-AOT/1 record == the caller's 64 expected bytes; cap.exec_call checks the bounds, writability and disjointness of "
                      "every slice; no address reaches the unit; refused with an ExePolicy");
        req(kCapWin, "win: native OS framebuffer window (Win32 GDI / Linux X11 / headless offscreen), input event queue, and PCM audio output; "
                     "dimensions bounded <= 4096x4096 (<= 16M pixels), generation-tagged handles, buffer bounds re-checked on every call");
        req(kCapMmap, "mmap: zero-copy read-only OS file mapping (CreateFileMapping/MapViewOfFile or mmap PROT_READ) for multi-GB models/assets; "
                      "strictly sandbox-confined via SandboxFs (no '..', symlinks, or device names), read-only, bounds-checked slices");
        req(kCapGpu, "gpu: zero-trust host-to-GPU capability bridge (cap.gpu_info/alloc/upload/download/free/dispatch_ptx); every dispatched PTX "
                     "kernel is independently certified by JOT-PTX-CERT/1 before execution, handles are generation-tagged, writable buffers are "
                     "strictly non-aliasing; refused with an ExePolicy");
        if (m.granted & kFreestandingCapsMask) {  // Phase 4.9B
            m.sandbox.push_back("freestanding: jot build --format elf-kernel only; __jot_cap_gate reaches the image's own Ring-0 __jot_hal_dispatch "
                                "(grant bit, buffer bounds, port / MMIO allowlist re-checked on every call); pe-exe, elf-exe and jot run refuse the unit");
        }
        req(kCapSerial, "serial: cap.hal_serial_write sends at most 4096 bytes of one region to COM1 (0x3F8)");
        req(kCapIrq, "irq: PIT ticks (100 Hz), sti ; hlt ; cli idle wait inside the HAL, 8 telemetry words, shutdown (cap.hal_halt)");
        req(kCapMmio, "mmio: ports 0x3F8..0x3FF, 0x40..0x43, 0x20..0x21, 0xA0..0xA1, 0x70..0x71 and aligned dwords of 0xB8000..0xB8FFF, "
                      "0xFEC00000..0xFEC00FFF, 0xFEE00000..0xFEE00FFF; everything else is denied and counted");
        if (m.granted & kIoCapsMask & kHostedCapsMask) {
            m.sandbox.push_back("quota: CapPolicy.max_io_ops (default 1024) / max_io_bytes (default 1 MiB) per supervised call -> cap.quota_exceeded "
                                "(and QuotaExceeded on the watchdog, if any); every buffer inside one live region argument -> cap.buffer_bounds");
        }
        req(kCapWatchdog, std::format("watchdog: SupervisoryWatchdog (jot run --timeout-ms <N>): DeadlineExceeded / ManualCancel / QuotaExceeded set "
                                      "*ctx->watchdog_flag (KernelCtx +{}); the unit only reads it and exits through its canonical epilogue",
                                      abi::kCtxWatchdogFlagOffset));
    }
    rep.pseudocode = decompile(ir);
    {
        TypeCheckResult tc = parse_and_verify_types(ir);
        rep.types_ok = tc.ok;
        rep.types = std::move(tc.registry);
        rep.type_diagnostics = std::move(tc.diagnostics);
    }
    if (opt.arch == ProjectArch::X86_64 || opt.arch == ProjectArch::Both) {
        ArchView v;
        build_x86(ir, opt, v, &rep.p24, &rep.rt);
        rep.arches.push_back(std::move(v));
    }
    if (opt.arch == ProjectArch::Arm64 || opt.arch == ProjectArch::Both) {
        ArchView v;
        build_arm64(ir, opt, v, &rep.rt);
        rep.arches.push_back(std::move(v));
    }
    for (ArchView& v : rep.arches) {
        if (opt.max_provenance_rows && v.provenance.size() > opt.max_provenance_rows) v.provenance.resize(opt.max_provenance_rows);
    }
    if (opt.arch == ProjectArch::Both && rep.arches.size() == 2) {
        const ArchView& x = rep.arches[0];
        const ArchView& a = rep.arches[1];
        auto val = [](const ArchView& v, auto f) -> std::string { return v.available ? f(v) : std::string("n/a"); };
        auto row = [&](std::string metric, auto f) { rep.cross.push_back(CrossIsaRow{std::move(metric), val(x, f), val(a, f)}); };
        rep.cross.push_back(CrossIsaRow{"target", x.target, a.target});
        rep.cross.push_back(CrossIsaRow{"available", x.available ? "yes" : "no: " + x.unavailable_reason, a.available ? "yes" : "no: " + a.unavailable_reason});
        row("lowering", [](const ArchView& v) { return v.lowering; });
        row("abi", [](const ArchView& v) { return v.abi; });
        row("code bytes", [](const ArchView& v) { return std::to_string(v.code_bytes); });
        row("instructions", [](const ArchView& v) { return std::to_string(v.inst_count); });
        row("vector width (f32 lanes)", [](const ArchView& v) { return std::to_string(v.vector_width_f32); });
        row("GPRs / SIMD regs used", [](const ArchView& v) { return std::format("{} / {}", v.gprs_used, v.simd_used); });
        row("peak live GPR / SIMD", [](const ArchView& v) { return std::format("{} / {}", v.peak_gpr, v.peak_simd); });
        row("spills", [](const ArchView& v) { return std::to_string(v.spills); });
        row("hot loop bytes / insts", [](const ArchView& v) { return std::format("{} / {}", v.ports.loop_bytes, v.ports.loop_insts); });
        row("flops / iter", [](const ArchView& v) { return fmt_double(v.ports.flops_per_iter); });
        row("theoretical II (cycles)", [](const ArchView& v) { return fmt_double(v.ports.ii_cycles); });
        row("bottleneck", [](const ArchView& v) { return v.ports.bottleneck; });
        row("frame", [](const ArchView& v) { return v.frame_mode; });
        row("TCB verdict", [](const ArchView& v) { return std::string(v.tcb_verified ? "VERIFIED" : "REJECTED"); });
        row("execution parity", [](const ArchView& v) { return v.emulator; });
    }
    return rep;
}

// =====================================================================================
// render_projection
// =====================================================================================
namespace proj_detail {

inline std::string json_str(std::string_view s) {
    std::string o = "\"";
    for (char c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (u < 0x20) o += std::format("\\u{:04x}", unsigned(u));
                else o.push_back(c);
        }
    }
    return o + "\"";
}

inline std::string md_cell(std::string s) {
    s = replace_all(std::move(s), "|", "\\|");
    return replace_all(std::move(s), "\n", " ");
}

// Plain-text / Markdown table.
inline std::string table(const std::vector<std::string>& head, const std::vector<std::vector<std::string>>& rows, bool md) {
    std::string o;
    if (md) {
        o += "|";
        for (const std::string& h : head) o += " " + md_cell(h) + " |";
        o += "\n|";
        for (size_t i = 0; i < head.size(); ++i) o += " --- |";
        o += "\n";
        for (const auto& r : rows) {
            o += "|";
            for (const std::string& c : r) o += " " + md_cell(c) + " |";
            o += "\n";
        }
        return o;
    }
    std::vector<size_t> w(head.size(), 0);
    for (size_t i = 0; i < head.size(); ++i) w[i] = head[i].size();
    for (const auto& r : rows) {
        for (size_t i = 0; i < r.size() && i < w.size(); ++i) w[i] = std::max(w[i], r[i].size());
    }
    auto emit_row = [&](const std::vector<std::string>& r) {
        std::string line;
        for (size_t i = 0; i < w.size(); ++i) {
            const std::string c = i < r.size() ? r[i] : "";
            line += c;
            if (i + 1 < w.size()) line += std::string(w[i] - c.size(), ' ') + " | ";
        }
        while (!line.empty() && line.back() == ' ') line.pop_back();
        o += "  " + line + "\n";
    };
    emit_row(head);
    std::string sep;
    for (size_t i = 0; i < w.size(); ++i) sep += std::string(w[i], '-') + (i + 1 < w.size() ? "-+-" : "");
    o += "  " + sep + "\n";
    for (const auto& r : rows) emit_row(r);
    return o;
}

// Win64 register names of a saved-GPR / saved-XMM bitmask (bit i = register i).
inline std::string gpr_mask_names(uint16_t m) {
    static constexpr std::string_view kG[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                                "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};
    std::string s;
    for (int i = 0; i < 16; ++i) {
        if (m >> i & 1) s += std::format("{}{}", s.empty() ? "" : ", ", kG[i]);
    }
    return s.empty() ? std::string("none") : s;
}
inline std::string xmm_mask_names(uint16_t m) {
    std::string s;
    for (int i = 0; i < 16; ++i) {
        if (m >> i & 1) s += std::format("{}xmm{}", s.empty() ? "" : ", ", i);
    }
    return s.empty() ? std::string("none") : s;
}

// Saved-register names of an ArchView frame (x86-64: Win64 GPR / XMM; arm64: AAPCS64 x<r> / d<r>).
inline std::string saved_gpr_names(const ArchView& v, uint32_t m) { return v.arch == "arm64" ? arm64_mask_names(m, 'x') : gpr_mask_names(uint16_t(m)); }
inline std::string saved_simd_names(const ArchView& v, uint32_t m) { return v.arch == "arm64" ? arm64_mask_names(m, 'd') : xmm_mask_names(uint16_t(m)); }
inline const char* simd_label(const ArchView& v) { return v.arch == "arm64" ? "FP/SIMD" : "XMMs"; }
inline std::string spills_text(int n) { return n < 0 ? std::string("-") : std::to_string(n); }

// Phase 2.4: the Capability & Watchdog Audit Table rows (shared by text / Markdown; JSON carries the same facts).
inline std::vector<std::vector<std::string>> p24_rows(const Phase24Meta& m) {
    std::vector<std::vector<std::string>> rows;
    const std::string na = "n/a (x86-64 view unavailable)";
    rows.push_back({"granted (@cap.grant)", cap_mask_text(m.granted) +
                                                (m.mc ? std::format("; certificate granted_caps = {}{}", cap_mask_text(m.cert_granted),
                                                                    m.cert_granted == m.granted ? " (==)" : " (MISMATCH)")
                                                      : std::string())});
    rows.push_back({"statically used", std::format("{} (IR cap.* operations){}", cap_mask_text(m.used),
                                                   m.mc ? std::format("; certificate used_caps = {} (I/O at gate sites), uses_watchdog = {}",
                                                                      cap_mask_text(m.cert_used), m.cert_watchdog ? "yes" : "no")
                                                        : std::string())});
    rows.push_back({"unused grants", m.unused_note});
    if (!m.mc) {
        rows.push_back({"__jot_cap_gate", na});
    } else if (m.gate) {
        rows.push_back({"__jot_cap_gate", std::format("0x{:04x}: 24 B sealed final span (64-byte aligned, ends the {}-byte buffer): sub rsp, 40 ; "
                                                      "call [rip+6] ; add rsp, 40 ; ret ; nop",
                                                      m.gate_offset, m.code_bytes)});
        rows.push_back({"read-only dispatch slot", std::format("0x{:04x}: 8 B, zero in the verified image, never decoded as code; the loader writes "
                                                               "cap_dispatch_entry_addr() into the RW staging copy, then seals the page RX (W^X)",
                                                               m.slot_offset)});
    } else {
        rows.push_back({"__jot_cap_gate", "none (no host I/O operation: no gate span, no dispatch slot)"});
    }
    std::string ops;
    for (const uint32_t id : m.gate_ops) ops += (ops.empty() ? "" : ", ") + std::string(cap_op_name(id));
    rows.push_back({"gate call sites", std::format("IR {} cap I/O operation(s); machine {}{}", m.io_sites,
                                                   m.mc ? std::format("{} `mov ecx, <CapOpId> ; call __jot_cap_gate`{}", m.gate_calls,
                                                                      ops.empty() ? std::string() : " [" + ops + "]")
                                                        : na,
                                                   m.gate_calls ? std::format("; +{} B stack per call (8 B return address + {} B home space / alignment)",
                                                                              8 + kCapGateFrameBytes, kCapGateFrameBytes)
                                                                : std::string())});
    rows.push_back({"watchdog polls", std::format("IR {} cap.watchdog_poll(); machine {}", m.polls_ir,
                                                  m.mc ? std::format("{} canonical `mov r, [ctx+{}] ; mov r, [r] ; test ; setnz` load(s) (read-only, no gate)",
                                                                     m.polls_mc, abi::kCtxWatchdogFlagOffset)
                                                       : na)});
    return rows;
}

inline std::string render_json(const ProjectionReport& r) {
    std::string o = "{\n";
    auto kv = [&](std::string_view k, const std::string& v, bool comma = true) { o += std::format("  {}: {}{}\n", json_str(k), v, comma ? "," : ""); };
    auto diags = [](const std::vector<Diagnostic>& ds) {
        std::string s = "[";
        for (size_t i = 0; i < ds.size(); ++i) {
            s += std::format("{}{{\"code\": {}, \"where\": {}, \"message\": {}}}", i ? ", " : "", json_str(ds[i].code), json_str(ds[i].where),
                             json_str(ds[i].message));
        }
        return s + "]";
    };
    auto num = [](double d) { return std::format("{:.4f}", d); };
    kv("schema", json_str("jot.projection/1"));
    kv("unit", json_str(r.unit));
    kv("merkle_root", json_str(r.merkle_root));
    kv("cap_grant", json_str(r.cap_grant));
    kv("fp_mode", json_str(r.fp_mode));
    kv("ir_verdict", json_str(r.ir_verdict));
    kv("ir_diagnostics", diags(r.ir_diagnostics));
    kv("pseudocode", json_str(r.pseudocode));
    {
        // Phase 2.3: ScopedVaArena contract metadata (Minimal TCB IrContract)
        std::string a, b, p;
        for (const auto& x : r.p23.arena) {
            a += std::format("{}{{\"region\": {}, \"elem\": {}, \"max_bytes\": {}, \"align\": {}}}", a.empty() ? "" : ", ", json_str(x.region),
                             json_str(x.elem), x.max_bytes, x.align);
        }
        for (const auto& [reg, ex] : r.p23.borrows) {
            b += std::format("{}{{\"region\": {}, \"mode\": {}}}", b.empty() ? "" : ", ", json_str(reg), json_str(ex ? "exclusive" : "shared"));
        }
        for (const auto& x : r.p23.pow2) p += (p.empty() ? "" : ", ") + json_str(x);
        kv("phase2_3", std::format("{{\"present\": {}, \"arena\": [{}], \"borrow\": [{}], \"pow2\": [{}], \"bounds_witnesses\": {}}}",
                                   r.p23.present ? "true" : "false", a, b, p, r.p23.bounds));
    }
    {
        // Phase 2.4: Capability & Watchdog Audit Table
        const Phase24Meta& m = r.p24;
        auto caps = [](uint32_t mask) {
            std::string s;
            for (size_t i = 0; i < kCapAllTokenCount; ++i) {
                if ((mask >> i) & 1u) s += (s.empty() ? "" : ", ") + json_str(kCapTokens[i]);
            }
            return "[" + s + "]";
        };
        std::string ops, gate_ops, sb;
        for (const Phase24Meta::Op& op : m.ops) {
            size_t mc_calls = 0;
            for (const uint32_t id : m.gate_ops) mc_calls += id == op.op_id ? 1 : 0;
            ops += std::format("{}{{\"op\": {}, \"op_id\": {}, \"requires\": {}, \"granted\": {}, \"ir_sites\": {}, \"gate_calls\": {}}}",
                               ops.empty() ? "" : ", ", json_str("cap." + op.name), op.op_id == UINT32_MAX ? std::string("null") : std::to_string(op.op_id),
                               json_str(cap_mask_text(op.cap)), (m.granted & op.cap) ? "true" : "false", op.sites,
                               op.op_id == 0 ? std::string("null") : std::to_string(mc_calls));
        }
        for (const uint32_t id : m.gate_ops) gate_ops += (gate_ops.empty() ? "" : ", ") + std::to_string(id);
        for (const std::string& x : m.sandbox) sb += (sb.empty() ? "" : ", ") + json_str(x);
        const std::string mc =
            m.mc ? std::format("{{\"cert_granted\": {}, \"cert_used\": {}, \"uses_watchdog\": {}, \"uses_cap_gate\": {}, \"gate_offset\": {}, "
                               "\"gate_bytes\": {}, \"slot_offset\": {}, \"slot_bytes\": {}, \"code_bytes\": {}, \"gate_calls\": {}, \"gate_op_ids\": [{}], "
                               "\"stack_per_gate_call\": {}, \"polls\": {}}}",
                               caps(m.cert_granted), caps(m.cert_used), m.cert_watchdog ? "true" : "false", m.gate ? "true" : "false",
                               m.gate ? std::to_string(m.gate_offset) : std::string("null"), m.gate ? kCapGateBytes : 0u,
                               m.gate ? std::to_string(m.slot_offset) : std::string("null"), m.gate ? 8u : 0u, m.code_bytes, m.gate_calls,
                               gate_ops, m.gate ? 8 + kCapGateFrameBytes : 0u, m.polls_mc)
                 : std::string("null");
        kv("phase2_4", std::format("{{\"present\": {}, \"granted\": {}, \"used\": {}, \"unused_grants\": {}, \"unused_note\": {}, "
                                   "\"ops\": [{}], \"ir_io_sites\": {}, \"ir_polls\": {}, \"x86_64\": {}, \"sandbox_policy\": [{}]}}",
                                   m.present ? "true" : "false", caps(m.granted), caps(m.used), caps(m.granted & ~m.used & kKnownCapsMask),
                                   json_str(m.unused_note), ops, m.io_sites, m.polls_ir, mc, sb));
    }
    if (r.rt.present()) {  // Phase 4.1A (key absent for every other unit)
        std::string b;
        for (const auto& [n, v] : r.rt.bounds) b += std::format("{}{{\"param\": {}, \"max\": {}}}", b.empty() ? "" : ", ", json_str(n), json_str(v));
        kv("realtime", std::format("{{\"zero_alloc\": {}, \"zero_alloc_pass\": {}, \"wcet_budget_cycles\": {}, \"wcet_upper_cycles\": {}, "
                                   "\"wcet_pass\": {}, \"headroom_percent\": {}, \"arm64_wcet_upper_cycles\": {}, \"arm64_wcet_pass\": {}, "
                                   "\"assumed_bounds\": [{}]}}",
                                   r.rt.zero_alloc ? "true" : "false", r.rt.zero_alloc && r.rt.caps_ok() ? "true" : "false",
                                   r.rt.budget ? std::to_string(r.rt.budget) : std::string("null"), r.rt.upper ? std::to_string(r.rt.upper) : std::string("null"),
                                   r.rt.budget && r.rt.upper && r.rt.upper <= r.rt.budget ? "true" : "false",
                                   r.rt.budget && r.rt.upper ? num(r.rt.headroom()) : std::string("null"),
                                   r.rt.arm64_upper ? std::to_string(r.rt.arm64_upper) : std::string("null"),
                                   r.rt.budget && r.rt.arm64_upper && r.rt.arm64_upper <= r.rt.budget ? "true" : "false", b));
    }
    {
        // Phase 2.1 @type layouts: every field's byte offset / size, enum tag + payload placement
        std::string t = "[";
        size_t n = 0;
        auto field = [](const std::string& name, const std::string& type, size_t off, size_t size) {
            return std::format("{{\"name\": {}, \"type\": {}, \"offset\": {}, \"size\": {}}}", json_str(name), json_str(type), off, size);
        };
        for (const StructDecl& sd : r.types.structs) {
            std::string fs;
            for (const StructField& f : sd.fields) fs += (fs.empty() ? "" : ", ") + field(f.name, f.type_name, f.offset, f.size);
            t += std::format("{}\n    {{\"kind\": \"struct\", \"name\": {}, \"size\": {}, \"align\": {}, \"fields\": [{}]}}", n++ ? "," : "",
                             json_str(sd.name), sd.size, sd.align, fs);
        }
        for (const EnumDecl& ed : r.types.enums) {
            std::string vs;
            for (const EnumVariant& v : ed.variants) {
                std::string fs;
                for (const EnumVariantField& f : v.fields) fs += (fs.empty() ? "" : ", ") + field(f.name, f.type_name, ed.payload_offset + f.offset, f.size);
                vs += std::format("{}{{\"name\": {}, \"tag\": {}, \"payload_size\": {}, \"fields\": [{}]}}", vs.empty() ? "" : ", ", json_str(v.name),
                                  v.tag, v.payload_size, fs);
            }
            t += std::format("{}\n    {{\"kind\": \"enum\", \"name\": {}, \"size\": {}, \"align\": {}, \"tag_type\": {}, \"tag_offset\": {}, "
                             "\"payload_offset\": {}, \"variants\": [{}]}}",
                             n++ ? "," : "", json_str(ed.name), ed.size, ed.align, json_str(scalar_name(ed.tag_type)), ed.tag_offset, ed.payload_offset, vs);
        }
        kv("types", t + (n ? "\n  ]" : "]"));
        std::string td = "[";
        for (size_t i = 0; i < r.type_diagnostics.size(); ++i) {
            const TypeDiagnostic& d = r.type_diagnostics[i];
            td += std::format("{}{{\"code\": {}, \"where\": {}, \"message\": {}}}", i ? ", " : "", json_str(d.code), json_str(d.where), json_str(d.message));
        }
        kv("types_verified", r.types_ok ? "true" : "false");
        kv("type_diagnostics", td + "]");
    }
    o += "  \"arches\": [\n";
    for (size_t ai = 0; ai < r.arches.size(); ++ai) {
        const ArchView& v = r.arches[ai];
        std::string a = "    {\n";
        auto f = [&](std::string_view k, const std::string& val, bool comma = true) {
            a += std::format("      {}: {}{}\n", json_str(k), val, comma ? "," : "");
        };
        f("arch", json_str(v.arch));
        f("target", json_str(v.target));
        f("available", v.available ? "true" : "false");
        f("unavailable_reason", json_str(v.unavailable_reason));
        f("lowering", json_str(v.lowering));
        f("abi", json_str(v.abi));
        f("frame_mode", json_str(v.frame_mode));
        f("code_bytes", std::to_string(v.code_bytes));
        f("inst_count", std::to_string(v.inst_count));
        f("vector_width_f32", std::to_string(v.vector_width_f32));
        f("tcb_verified", v.tcb_verified ? "true" : "false");
        f("tcb_diagnostics", diags(v.tcb_diagnostics));
        f("cert_digest", json_str(v.cert_digest));
        f("hybrid_verdict", json_str(v.hybrid_verdict));
        std::string tiers = "[";
        for (size_t i = 0; i < v.hybrid_tiers.size(); ++i) tiers += (i ? ", " : "") + json_str(v.hybrid_tiers[i]);
        f("hybrid_tiers", tiers + "]");
        f("emulator", json_str(v.emulator));
        // Phase 2.2: abi.spill_frame summary + Static Call Graph & Stack Bound
        f("spill_frame", std::format("{{\"declared\": {}, \"uses_spill_frame\": {}, \"saved_gprs\": {}, \"saved_gpr_mask\": {}, "
                                     "\"saved_xmms\": {}, \"saved_xmm_mask\": {}, \"frame_bytes\": {}, \"scratch_bytes\": {}, \"spill_count\": {}}}",
                                     json_str(v.spill_decl), v.spill_frame ? "true" : "false", json_str(saved_gpr_names(v, v.saved_gprs)),
                                     json_str(std::format("0x{:04x}", v.saved_gprs)), json_str(saved_simd_names(v, v.saved_xmms)),
                                     json_str(std::format("0x{:04x}", v.saved_xmms)), v.frame_bytes, v.scratch_bytes, v.spill_count));
        {
            std::string fs = "[";
            for (size_t i = 0; i < v.cg_rows.size(); ++i) {
                const CallGraphRow& c = v.cg_rows[i];
                std::string callees = "[";
                for (size_t j = 0; j < c.callees.size(); ++j) callees += (j ? ", " : "") + json_str(c.callees[j]);
                fs += std::format("{}\n          {{\"name\": {}, \"entry\": {}, \"offset\": {}, \"size\": {}, \"frame_bytes\": {}, \"scratch_bytes\": {}, "
                                  "\"saved_gprs\": {}, \"saved_xmms\": {}, \"spills\": {}, \"stack_bytes\": {}, \"stack_bound\": {}, \"depth\": {}, "
                                  "\"callees\": {}]}}",
                                  i ? "," : "", json_str(c.name), c.entry ? "true" : "false", c.offset, c.size, c.frame_bytes, c.scratch_bytes,
                                  json_str(saved_gpr_names(v, c.saved_gprs)), json_str(saved_simd_names(v, c.saved_xmms)), c.spills < 0 ? std::string("null") : std::to_string(c.spills), c.stack_bytes,
                                  c.stack_bound == "-" ? std::string("null") : c.stack_bound, c.depth, callees);
            }
            fs += v.cg_rows.empty() ? "]" : "\n        ]";
            f("call_graph", std::format("{{\"present\": {}, \"declared\": {}, \"tcb_depth\": {}, \"tcb_max_stack_bytes\": {}, "
                                        "\"static_depth\": {}, \"static_max_stack_bytes\": {}, \"functions\": {}}}",
                                        v.call_graph ? "true" : "false", json_str(v.call_graph_decl), v.cg_depth, v.cg_max_stack, v.cg_entry_depth,
                                        v.cg_entry_stack, fs));
        }
        std::string live = "[";
        for (size_t i = 0; i < v.live.size(); ++i) {
            const LiveRange& l = v.live[i];
            live += std::format("{}\n        {{\"reg\": {}, \"simd\": {}, \"first_pc\": {}, \"last_pc\": {}, \"uses\": {}, \"bar\": {}}}", i ? "," : "",
                                json_str(l.reg), l.simd ? "true" : "false", l.first_pc, l.last_pc, l.uses, json_str(l.bar));
        }
        f("live_ranges", live + (v.live.empty() ? "]" : "\n      ]"));
        f("registers", std::format("{{\"gprs_used\": {}, \"simd_used\": {}, \"peak_gpr\": {}, \"peak_simd\": {}, \"spills\": {}}}", v.gprs_used,
                                   v.simd_used, v.peak_gpr, v.peak_simd, v.spills));
        std::string rows = "[";
        for (size_t i = 0; i < v.ports.rows.size(); ++i) {
            const PortRow& p = v.ports.rows[i];
            rows += std::format("{}{{\"group\": {}, \"class\": {}, \"ports\": {}, \"uops\": {}, \"cycles\": {}}}", i ? ", " : "", json_str(p.group),
                                json_str(p.cls), p.ports, p.uops, num(p.cycles));
        }
        rows += "]";
        f("ports", std::format("{{\"machine\": {}, \"loop_offset\": {}, \"loop_bytes\": {}, \"loop_insts\": {}, \"fused_uops\": {}, "
                               "\"frontend_width\": {}, \"rows\": {}, \"bottleneck\": {}, \"ii_cycles\": {}, \"flops_per_iter\": {}, "
                               "\"bytes_per_iter\": {}, \"flops_per_cycle\": {}, \"bytes_per_cycle\": {}, \"arith_intensity\": {}, "
                               "\"frontend_fit\": {}, \"frontend_note\": {}}}",
                               json_str(v.ports.machine), v.ports.loop_offset, v.ports.loop_bytes, v.ports.loop_insts, v.ports.fused_uops,
                               v.ports.frontend_width, rows, json_str(v.ports.bottleneck), num(v.ports.ii_cycles), num(v.ports.flops_per_iter),
                               num(v.ports.bytes_per_iter), num(v.ports.flops_per_cycle), num(v.ports.bytes_per_cycle), num(v.ports.intensity),
                               v.ports.frontend_fit ? "true" : "false", json_str(v.ports.frontend_note)));
        std::string prov = "[";
        for (size_t i = 0; i < v.provenance.size(); ++i) {
            const ProvRow& p = v.provenance[i];
            prov += std::format("{}\n        {{\"pc\": {}, \"bytes\": {}, \"disasm\": {}, \"l2\": {}, \"l0\": {}}}", i ? "," : "", p.pc, json_str(p.bytes),
                                json_str(p.disasm), json_str(p.l2), json_str(p.l0));
        }
        f("provenance", prov + (v.provenance.empty() ? "]" : "\n      ]"), false);
        a += std::format("    }}{}\n", ai + 1 < r.arches.size() ? "," : "");
        o += a;
    }
    o += "  ],\n";
    std::string cross = "[";
    for (size_t i = 0; i < r.cross.size(); ++i) {
        cross += std::format("{}\n    {{\"metric\": {}, \"x86_64\": {}, \"arm64\": {}}}", i ? "," : "", json_str(r.cross[i].metric), json_str(r.cross[i].x86),
                             json_str(r.cross[i].arm));
    }
    kv("cross_isa", cross + (r.cross.empty() ? "]" : "\n  ]"), false);
    o += "}\n";
    return o;
}

inline std::string render_doc(const ProjectionReport& r, bool md) {
    std::string o;
    auto h1 = [&](const std::string& s) { o += md ? "# " + s + "\n\n" : s + "\n" + std::string(s.size(), '=') + "\n\n"; };
    auto h2 = [&](const std::string& s) { o += md ? "\n## " + s + "\n\n" : "\n" + s + "\n" + std::string(s.size(), '-') + "\n"; };
    auto code = [&](const std::string& s, std::string_view lang) {
        if (md) o += std::format("```{}\n{}```\n", lang, s);
        else {
            size_t p = 0;
            while (p < s.size()) {
                const size_t nl = s.find('\n', p);
                o += "    " + s.substr(p, nl == std::string::npos ? std::string::npos : nl - p) + "\n";
                if (nl == std::string::npos) break;
                p = nl + 1;
            }
        }
    };
    h1(std::format("jot Human-View Projector: {}", r.unit));
    o += md ? "> One-way audit view derived from the canonical `.jots` IR and the TCB certificates. Never compiled.\n"
            : "One-way audit view derived from the canonical .jots IR and the TCB certificates. Never compiled.\n";
    h2("1. Audit header & verification badges");
    std::vector<std::vector<std::string>> badges = {{"unit", r.unit},
                                                    {"IR Merkle root", r.merkle_root},
                                                    {"cap.grant", r.cap_grant},
                                                    {"fp.mode", r.fp_mode},
                                                    {"IR proof-witness check (verify_ir)", r.ir_verdict}};
    if (r.p23.present) {
        // Phase 2.3 header metadata: the TCB-parsed ScopedVaArena contract of a container unit
        std::string a, b, p;
        for (const auto& x : r.p23.arena) a += std::format("{}{}: {} B VA, align {} ({})", a.empty() ? "" : "; ", x.region, x.max_bytes, x.align, x.elem);
        for (const auto& [reg, ex] : r.p23.borrows) b += std::format("{}{} {}", b.empty() ? "" : ", ", reg, ex ? "exclusive" : "shared");
        for (const auto& x : r.p23.pow2) p += (p.empty() ? "" : ", ") + x;
        badges.push_back({"Phase 2.3 arena.reserve_va", a.empty() ? std::string("(none)") : a});
        badges.push_back({"Phase 2.3 proof.borrow", b.empty() ? std::string("(none)") : b});
        badges.push_back({"Phase 2.3 proof.pow2", p.empty() ? std::string("(none)") : p});
        badges.push_back({"Phase 2.3 proof.bounds", std::format("{} computed-index witness(es)", r.p23.bounds)});
    }
    if (r.p24.present) {
        badges.push_back({"Phase 2.4 capabilities",
                          std::format("granted {} / used {}; {} gate call(s), {} watchdog poll(s) (see the Capability & Watchdog Audit Table)",
                                      cap_mask_text(r.p24.granted), cap_mask_text(r.p24.used), r.p24.mc ? std::to_string(r.p24.gate_calls) : std::string("?"),
                                      r.p24.polls_ir)});
    }
    for (const ArchView& v : r.arches) {
        const std::string p = v.target + ": ";
        if (!v.available) {
            badges.push_back({p + "status", "UNAVAILABLE: " + v.unavailable_reason});
            continue;
        }
        badges.push_back({p + "lowering", v.lowering});
        badges.push_back({p + "abi", v.abi});
        badges.push_back({p + "frame mode", v.frame_mode});
        if (v.call_graph && (v.spill_frame || !v.spill_decl.empty())) {
            // Phase 2.2 abi.spill_frame summary (TCB certificate values; scratch / spills from the allocator)
            badges.push_back({p + "abi.spill_frame",
                              std::format("{}: saved GPRs [{}], saved {} [{}], frame {} B, scratch {} B, {} spill(s)",
                                          v.spill_decl.empty() ? std::string("explicit") : v.spill_decl, saved_gpr_names(v, v.saved_gprs),
                                          simd_label(v), saved_simd_names(v, v.saved_xmms), v.frame_bytes, v.scratch_bytes, v.spill_count)});
        }
        if (v.call_graph && (!v.call_graph_decl.empty() || v.cg_rows.size() > 1)) {
            badges.push_back({p + "call graph", std::format("depth {}, max stack {} B below the {} (TCB-certified){}", v.cg_depth, v.cg_max_stack,
                                                            v.arch == "arm64" ? "caller's sp" : "entry return address",
                                                            v.call_graph_decl.empty() ? std::string() : "; declared " + v.call_graph_decl)});
        } else if (v.call_graph && v.arch == "arm64") {
            badges.push_back({p + "call graph", std::format("leaf (no bl): stack {} B below the caller's sp = AAPCS64 frame F (stp-saved registers "
                                                            "inside F; TCB-certified)",
                                                            v.frame_bytes)});
        } else if (v.call_graph) {
            badges.push_back({p + "call graph", std::format("leaf (no call.direct): stack {} B below the return address = frame {} B + {} pushed GPR(s) "
                                                            "(TCB-certified frame)",
                                                            v.frame_bytes + 8u * uint32_t(std::popcount(v.saved_gprs)), v.frame_bytes,
                                                            std::popcount(v.saved_gprs))});
        }
        badges.push_back({p + "Minimal TCB", std::format("{} (cert {}...)", v.tcb_verified ? "VERIFIED" : "REJECTED", v.cert_digest.substr(0, 16))});
        badges.push_back({p + "3-Tier Hybrid", v.hybrid_verdict});
        badges.push_back({p + "code", std::format("{} bytes, {} instructions", v.code_bytes, v.inst_count)});
        badges.push_back({p + "execution parity", v.emulator});
    }
    o += table({"badge", "value"}, badges, md);
    for (const Diagnostic& d : r.ir_diagnostics) o += std::format("  ! {} {}: {}\n", d.code, d.where, d.message);
    for (const ArchView& v : r.arches) {
        for (const Diagnostic& d : v.tcb_diagnostics) o += std::format("  ! [{}] {} {}: {}\n", v.arch, d.code, d.where, d.message);
        for (const std::string& t : v.hybrid_tiers) o += std::format("  - [{}] {}\n", v.arch, t);
    }
    h2("2. Decompiled C++23 / mathematical audit view");
    if (!r.types.structs.empty() || !r.types.enums.empty()) {
        // Phase 2.1: byte-exact @type layouts (the C++ projection below static_asserts the same numbers)
        std::vector<std::vector<std::string>> rows;
        for (const StructDecl& sd : r.types.structs) {
            for (const StructField& f : sd.fields) {
                rows.push_back({sd.name, "struct", f.name, f.type_name, std::to_string(f.offset), std::to_string(f.size),
                                std::format("size={} align={}", sd.size, sd.align)});
            }
        }
        for (const EnumDecl& ed : r.types.enums) {
            rows.push_back({ed.name, "enum tag", "tag", scalar_name(ed.tag_type), std::to_string(ed.tag_offset), std::to_string(scalar_size(ed.tag_type)),
                            std::format("size={} align={} payload_offset={}", ed.size, ed.align, ed.payload_offset)});
            for (const EnumVariant& v : ed.variants) {
                if (v.fields.empty()) rows.push_back({ed.name, std::format("{} @tag({})", v.name, v.tag), "-", "-", "-", "0", "unit variant"});
                for (const EnumVariantField& f : v.fields) {
                    rows.push_back({ed.name, std::format("{} @tag({})", v.name, v.tag), f.name, f.type_name, std::to_string(ed.payload_offset + f.offset),
                                    std::to_string(f.size), std::format("payload+{}", f.offset)});
                }
            }
        }
        o += std::format("  @type layouts: {}\n\n", r.types_ok ? "VERIFIED (parse_and_verify_types)" : "REJECTED");
        o += table({"type", "kind / variant", "field", "type", "offset", "size", "layout"}, rows, md);
        for (const TypeDiagnostic& d : r.type_diagnostics) o += std::format("  ! {} {}: {}\n", d.code, d.where, d.message);
        o += "\n";
    }
    code(r.pseudocode, "cpp");
    for (const ArchView& v : r.arches) {
        if (!v.available || !v.call_graph) continue;
        // Phase 2.2: per-function frames from the allocator; depth / max stack re-derived from the bytes by the TCB
        h2(std::format("Static Call Graph & Stack Bound ({})", v.target));
        if (!v.call_graph_decl.empty() || v.cg_rows.size() > 1) {
            o += std::format("  call depth: {} (TCB) / {} (static); max stack below the {}: {} B (TCB) / {} B (static){}\n\n", v.cg_depth,
                             v.cg_entry_depth, v.arch == "arm64" ? "caller's sp" : "entry return address", v.cg_max_stack, v.cg_entry_stack,
                             v.call_graph_decl.empty() ? std::string() : "; declared " + v.call_graph_decl);
        } else if (v.arch == "arm64") {
            o += std::format("  leaf unit (no bl, no abi.call_graph): call depth 0; max stack below the caller's sp: {} B (static) = TCB-certified "
                             "AAPCS64 frame F {} B (stp-saved registers inside F)\n\n",
                             v.cg_entry_stack, v.frame_bytes);
        } else {
            o += std::format("  leaf unit (no call.direct, no abi.call_graph): call depth 0; max stack below the return address: {} B (static) = "
                             "TCB-certified frame {} B + {} pushed GPR(s)\n\n",
                             v.cg_entry_stack, v.frame_bytes, std::popcount(v.saved_gprs));
        }
        std::vector<std::vector<std::string>> rows;
        for (const CallGraphRow& c : v.cg_rows) {
            std::string callees;
            for (const std::string& x : c.callees) callees += (callees.empty() ? "" : ", ") + x;
            rows.push_back({c.entry ? c.name + " (entry)" : "@fn " + c.name, std::format("0x{:04x}", c.offset), std::to_string(c.size),
                            std::to_string(c.frame_bytes), std::to_string(c.scratch_bytes), saved_gpr_names(v, c.saved_gprs),
                            saved_simd_names(v, c.saved_xmms), spills_text(c.spills), std::to_string(c.depth), std::to_string(c.stack_bytes), c.stack_bound,
                            callees.empty() ? std::string("-") : callees});
        }
        o += table({"function", "offset", "size", "frame B", "scratch B", "saved GPRs", std::string("saved ") + simd_label(v), "spills", "depth", "stack B",
                    "stack_bound", "calls"},
                   rows, md);
        o += v.arch == "arm64"
                 ? "\n  stack B = AAPCS64 frame F (stp-saved x19..x30 / d8..d15 inside F) + max over bl callees (return address in x30, no push); every "
                   "@fn within its proof.stack_bound.\n"
                 : "\n  stack B = frame + 8 x pushed GPRs + max over callees (8 B return address + callee stack B); every @fn within its proof.stack_bound.\n";
    }
    if (r.p24.present) {
        h2("Capability & Watchdog Audit Table (Phase 2.4)");
        o += table({"item", "value"}, p24_rows(r.p24), md);
        std::vector<std::vector<std::string>> rows;
        for (const Phase24Meta::Op& op : r.p24.ops) {
            size_t mc_calls = 0;
            for (const uint32_t id : r.p24.gate_ops) mc_calls += id == op.op_id ? 1 : 0;
            rows.push_back({"cap." + op.name, op.op_id == 0 ? std::string("- (plain load)") : op.op_id == UINT32_MAX ? std::string("?") : std::to_string(op.op_id),
                            cap_mask_text(op.cap), (r.p24.granted & op.cap) ? "yes" : "NO", std::to_string(op.sites),
                            op.op_id == 0 ? std::string("-") : r.p24.mc ? std::to_string(mc_calls) : std::string("?")});
        }
        if (!rows.empty()) {
            o += "\n";
            o += table({"operation", "CapOpId", "requires", "granted", "IR sites", "gate calls"}, rows, md);
        }
        o += md ? "\n**Sandbox policy requirements** (host side, enforced by jot_cap_dispatch / ffi_call_wave_supervised):\n\n"
                : "\n  sandbox policy requirements (host side, enforced by jot_cap_dispatch / ffi_call_wave_supervised):\n";
        if (r.p24.sandbox.empty()) o += md ? "- none (no host capability granted)\n" : "    - none (no host capability granted)\n";
        for (const std::string& x : r.p24.sandbox) o += (md ? "- " : "    - ") + x + "\n";
    }
    if (r.rt.present()) {
        h2("Real-Time WCET Analysis (Phase 4.1)");
        std::vector<std::vector<std::string>> rows;
        if (r.rt.budget != 0) {
            const bool pass = r.rt.upper != 0 && r.rt.upper <= r.rt.budget;
            rows.push_back({"declared budget", std::format("{} cycles (req proof.wcet_cycles)", r.rt.budget)});
            rows.push_back({"proven worst case", !r.rt.analysed     ? std::string("not analysed (x86-64 view unavailable)")
                                                 : r.rt.upper == 0 ? std::string("NONE: no finite bound is derivable from the machine code")
                                                                   : std::format("{} cycles per invocation (Minimal TCB, x86-64 machine code)", r.rt.upper)});
            rows.push_back({"headroom", r.rt.upper == 0 ? std::string("-") : std::format("{:.2f}%", r.rt.headroom())});
            rows.push_back({"wcet verdict", !r.rt.analysed ? std::string("-") : pass ? std::string("PASS") : std::string("FAIL")});
            if (r.rt.arm64_analysed) {
                const bool apass = r.rt.arm64_upper != 0 && r.rt.arm64_upper <= r.rt.budget;
                rows.push_back({"proven worst case (arm64)", r.rt.arm64_upper == 0
                                                                 ? std::string("NONE: no finite bound is derivable from the machine code")
                                                                 : std::format("{} cycles per invocation (ARM64 Minimal TCB, JOT-ARM64-CERT/2)", r.rt.arm64_upper)});
                rows.push_back({"wcet verdict (arm64)", apass ? std::string("PASS") : std::string("FAIL")});
            }
            for (const auto& [n, v] : r.rt.bounds) rows.push_back({"assumed " + n, v == "unbounded" ? v : "<= " + v});
        }
        rows.push_back({"zero_alloc", !r.rt.zero_alloc    ? std::string("not declared")
                                      : r.rt.caps_ok() ? std::format("PASS (0 B heap; capabilities: {})", cap_mask_text(r.rt.granted))
                                                       : std::format("FAIL (forbidden capabilities: {})", cap_mask_text(r.rt.granted & ~kRtAllowedCaps))});
        o += table({"item", "value"}, rows, md);
    }
    for (const ArchView& v : r.arches) {
        if (!v.available) continue;
        h2(std::format("3. Register live-range timeline ({})", v.target));
        std::vector<std::vector<std::string>> rows;
        for (const LiveRange& l : v.live) {
            rows.push_back({l.reg, l.simd ? "simd" : "gpr", std::format("0x{:04x}", l.first_pc), std::format("0x{:04x}", l.last_pc), std::to_string(l.uses),
                            md ? "`" + l.bar + "`" : l.bar});
        }
        o += table({"reg", "class", "first_pc", "last_pc", "uses", std::format("live (0x0000 .. 0x{:04x})", v.code_bytes)}, rows, md);
        o += std::format("\n  registers used: {} GPR + {} SIMD; peak simultaneously live: {} GPR / {} SIMD; spills = {}\n", v.gprs_used, v.simd_used,
                         v.peak_gpr, v.peak_simd, v.spills);
        h2(std::format("4. Execution-port utilisation & roofline ({})", v.target));
        const ProjectorPortModel& pm = v.ports;
        o += std::format("  machine: {}\n  hot loop: [0x{:04x}, 0x{:04x}) = {} bytes, {} instructions, {} fused uops/iter\n\n", pm.machine, pm.loop_offset,
                         pm.loop_offset + pm.loop_bytes, pm.loop_bytes, pm.loop_insts, pm.fused_uops);
        std::vector<std::vector<std::string>> prow;
        for (const PortRow& p : pm.rows) {
            const double util = pm.ii_cycles > 0 ? 100.0 * p.cycles / pm.ii_cycles : 0.0;
            prow.push_back({p.group, p.cls, std::to_string(p.ports), std::to_string(p.uops), fmt_double(p.cycles), std::format("{:.0f}%", util)});
        }
        o += table({"ports", "class", "width", "uops/iter", "cycles/iter", "util @ II"}, prow, md);
        o += std::format("\n  bottleneck: {}\n  theoretical II: {} cycles/iter\n  roofline: {} flops/iter, {} bytes/iter (L1 demand), "
                         "intensity {:.3f} flop/B -> {} flop/cycle, {} B/cycle\n  {}\n",
                         pm.bottleneck, fmt_double(pm.ii_cycles), fmt_double(pm.flops_per_iter), fmt_double(pm.bytes_per_iter), pm.intensity,
                         fmt_double(pm.flops_per_cycle), fmt_double(pm.bytes_per_cycle), pm.frontend_note);
        h2(std::format("5. Bidirectional Silicon Provenance Map ({})", v.target));
        std::vector<std::vector<std::string>> rows5;
        for (const ProvRow& p : v.provenance) {
            rows5.push_back({std::format("0x{:04x}", p.pc), md ? "`" + p.bytes + "`" : p.bytes, md ? "`" + p.disasm + "`" : p.disasm, p.l2, p.l0});
        }
        o += table({"PC", "Bytes", "TCB Disasm", "L2 @wave", "L0 @axiom"}, rows5, md);
    }
    for (const ArchView& v : r.arches) {
        if (!v.available) {
            h2(std::format("{} unavailable", v.target));
            o += "  " + v.unavailable_reason + "\n";
        }
    }
    if (!r.cross.empty()) {
        h2("6. Cross-ISA comparison (identical L0/L1/L2 IR)");
        std::vector<std::vector<std::string>> rows;
        for (const CrossIsaRow& c : r.cross) rows.push_back({c.metric, c.x86, c.arm});
        o += table({"metric", "x86_64.avx2_golden_cove", "arm64.neon_neoverse_v2"}, rows, md);
    }
    return o;
}

}  // namespace proj_detail

inline std::string render_projection(const ProjectionReport& r, ProjectFormat f) {
    switch (f) {
        case ProjectFormat::Json: return proj_detail::render_json(r);
        case ProjectFormat::Markdown: return proj_detail::render_doc(r, true);
        case ProjectFormat::Text: return proj_detail::render_doc(r, false);
    }
    return {};
}

// =====================================================================================
// Phase 4.2: the PTX view (`jot view <unit> --arch ptx`)
// =====================================================================================
struct PtxProjectOptions {
    PtxBuildOptions build;
    bool run_emulator = true;
};

// Renders the audit view of the certified PTX of `ir`. An error is a compile failure or a JOT-PTX-CERT/1 rejection.
inline std::expected<std::string, std::string> project_ptx_unit(const UnitIR& ir, ProjectFormat fmt, const PtxProjectOptions& opt = {}) {
    using namespace proj_detail;
    auto built = compile_ptx_unit(ir, opt.build);
    if (!built) return std::unexpected(built.error());
    const PtxBuildResult& b = *built;
    const PtxCertificate& c = b.cert;
    std::vector<PtxSmokeRun> smoke;
    if (opt.run_emulator) {
        for (uint64_t v : {uint64_t(0), uint64_t(1), uint64_t(37)}) smoke.push_back(ptx_emulator_smoke(b, ir, v));
    }
    auto grid_text = [&] { return std::format("({}, {}, {})", b.grid[0].text.empty() ? "1" : b.grid[0].text, b.grid[1].text.empty() ? "1" : b.grid[1].text,
                                              b.grid[2].text.empty() ? "1" : b.grid[2].text); };
    const std::string wcet = c.wcet_bounded ? std::format("{} cycles/thread", c.wcet_upper_cycles) : std::string("unbounded (data-dependent loop trip count)");
    const std::string regs = std::format("{} (pred {}, b32 {}, b64 {}, f32 {}, f64 {}); budget {}", c.reg_count, b.regs_by_class[0], b.regs_by_class[1],
                                         b.regs_by_class[2], b.regs_by_class[3], b.regs_by_class[4], b.policy.max_regs);
    const std::string bank = c.worst_bank_conflict_way == 0 ? std::string("n/a (no shared access)") : std::format("{}-way", c.worst_bank_conflict_way);
    // hazard table: class | requirement | result
    std::vector<std::vector<std::string>> hz = {
        {"gpu.hazard_trap", "no trap / brkpt / exit", "PASS"},
        {"gpu.hazard_syscall", "no call / vprintf / malloc / free", "PASS"},
        {"gpu.hazard_indirect_branch", "no brx.idx, every label defined", "PASS"},
        {"gpu.hazard_shared_limit", std::format("shared <= {} B", b.policy.max_shared_bytes), std::format("PASS ({} B)", c.shared_bytes)},
        {"gpu.hazard_reg_limit", std::format("registers <= {}", b.policy.max_regs), std::format("PASS ({})", c.reg_count)},
        {"gpu.hazard_barrier_divergence", std::format("{} bar.sync under uniform control{}", c.barrier_count, b.policy.require_barrier_uniform ? " (required)" : ""),
         std::format("{} ({} branches, {} thread-varying)", c.barrier_uniform ? "PASS" : "FAIL", c.branch_count, c.varying_branch_count)},
        {"gpu.hazard_bank_conflict", std::format("{} shared accesses{}", c.shared_access_count, c.require_bank_conflict_free ? ", 1-way required" : ""),
         std::format("{} (worst {})", c.bank_conflict_free || c.worst_bank_conflict_way == 0 ? "PASS" : "INFO", bank)},
        {"gpu.hazard_wcet_exceeded", c.wcet_budget_cycles ? std::format("proof.wcet_cycles({})", c.wcet_budget_cycles) : std::string("(no budget)"),
         c.wcet_budget_cycles ? std::format("PASS ({})", wcet) : wcet},
    };
    if (fmt == ProjectFormat::Json) {
        std::string o = "{";
        auto kv = [&](std::string_view k, const std::string& v) { o += (o.size() > 1 ? "," : "") + json_str(k) + ":" + v; };
        auto num = [](uint64_t v) { return std::to_string(v); };
        kv("schema", json_str("jot.view.ptx/1"));
        kv("unit", json_str(b.unit));
        kv("entry", json_str(b.entry));
        kv("ir_root", json_str(to_hex(b.ir_root)));
        kv("lowering", json_str(b.lowering));
        kv("gpu_native", b.gpu_native ? "true" : "false");
        kv("target", json_str(c.target_sm));
        kv("ptx_version", json_str(c.ptx_version));
        kv("block", std::format("[{},{},{}]", c.block_dim[0], c.block_dim[1], c.block_dim[2]));
        kv("grid", json_str(grid_text()));
        std::string cert = "{";
        auto ck = [&](std::string_view k, const std::string& v) { cert += (cert.size() > 1 ? "," : "") + json_str(k) + ":" + v; };
        ck("schema", json_str(c.schema));
        ck("verified", c.verified ? "true" : "false");
        ck("insts", num(c.inst_count));
        ck("regs", num(c.reg_count));
        ck("shared_B", num(c.shared_bytes));
        ck("bank_way", num(c.worst_bank_conflict_way));
        ck("barrier_uniform", json_str(c.barrier_uniform ? "PASS" : "FAIL"));
        ck("barriers", num(c.barrier_count));
        ck("shfl", num(c.shfl_count));
        ck("branches", num(c.branch_count));
        ck("varying_branches", num(c.varying_branch_count));
        ck("wcet_bounded", c.wcet_bounded ? "true" : "false");
        ck("wcet_upper_cycles", c.wcet_bounded ? num(c.wcet_upper_cycles) : std::string("null"));
        ck("wcet_budget_cycles", num(c.wcet_budget_cycles));
        ck("sha256_ptx", json_str(to_hex(c.sha256_ptx)));
        ck("cert_digest", json_str(to_hex(c.cert_digest)));
        cert += "}";
        kv("certificate", cert);
        std::string params = "[";
        for (const PtxParamInfo& p : b.params) {
            params += std::format("{}{{\"name\":{},\"ptx_type\":{},\"elem\":{},\"count\":{}}}", params.size() > 1 ? "," : "", json_str(p.name), json_str(p.ptx_type),
                                  json_str(p.elem), json_str(p.count));
        }
        kv("params", params + "]");
        std::string sh = "[";
        for (const PtxSharedInfo& x : c.shared) {
            sh += std::format("{}{{\"name\":{},\"type\":{},\"count\":{},\"offset\":{},\"bytes\":{}}}", sh.size() > 1 ? "," : "", json_str(x.name), json_str(x.type), x.count,
                              x.offset, x.bytes);
        }
        kv("shared", sh + "]");
        std::string hzj = "[";
        for (const auto& r : hz) hzj += std::format("{}{{\"class\":{},\"requirement\":{},\"result\":{}}}", hzj.size() > 1 ? "," : "", json_str(r[0]), json_str(r[1]), json_str(r[2]));
        kv("hazards", hzj + "]");
        std::string em = "[";
        for (const PtxSmokeRun& r : smoke) {
            em += std::format("{}{{\"scalar\":{},\"grid\":[{},{},{}],\"code\":{},\"steps\":{},\"barriers\":{},\"shuffles\":{},\"checksum\":{},\"error\":{}}}",
                              em.size() > 1 ? "," : "", r.scalar, r.launch.grid_dim[0], r.launch.grid_dim[1], r.launch.grid_dim[2], json_str(r.error.empty() ? r.emu.code : "error"),
                              r.emu.steps, r.emu.barriers, r.emu.shuffles, json_str(std::format("{:016x}", r.checksum)), r.error.empty() ? std::string("null") : json_str(r.error));
        }
        kv("emulator", em + "]");
        std::string pv = "[";
        for (const PtxProvenance& x : b.provenance) pv += std::format("{}{{\"line\":{},\"ptx\":{},\"wave\":{}}}", pv.size() > 1 ? "," : "", x.line, json_str(x.ptx), json_str(x.wave));
        kv("provenance", pv + "]");
        kv("ptx", json_str(b.ptx));
        return o + "}\n";
    }
    const bool md = fmt == ProjectFormat::Markdown;
    std::string o;
    auto h1 = [&](const std::string& t) { o += md ? "# " + t + "\n\n" : t + "\n" + std::string(t.size(), '=') + "\n\n"; };
    auto h2 = [&](const std::string& t) { o += md ? "\n## " + t + "\n\n" : "\n" + t + "\n" + std::string(t.size(), '-') + "\n"; };
    h1(std::format("jot Human-View Projector (PTX): {}", b.unit));
    o += md ? "> One-way audit view of the JOT-PTX-CERT/1-certified PTX. Never compiled.\n" : "One-way audit view of the JOT-PTX-CERT/1-certified PTX. Never compiled.\n";
    h2("1. Audit header & JOT-PTX-CERT/1 badges");
    o += table({"badge", "value"},
               {{"unit / entry", std::format("{} / {}", b.unit, b.entry)},
                {"IR Merkle root", to_hex(b.ir_root)},
                {"lowering", b.lowering},
                {"target", std::format("{} (PTX {})", c.target_sm, c.ptx_version)},
                {"CTA block", std::format("{} x {} x {} ({} threads, {} warps)", c.block_dim[0], c.block_dim[1], c.block_dim[2],
                                          uint64_t(c.block_dim[0]) * c.block_dim[1] * c.block_dim[2],
                                          (uint64_t(c.block_dim[0]) * c.block_dim[1] * c.block_dim[2] + 31) / 32)},
                {"grid", grid_text()},
                {"JOT-PTX-CERT/1", c.verified ? "VERIFIED" : "REJECTED"},
                {"instructions", std::to_string(c.inst_count)},
                {"registers", regs},
                {"shared memory", std::format("{} B in {} tile(s)", c.shared_bytes, c.shared.size())},
                {"bar.sync / shfl.sync", std::format("{} / {}", c.barrier_count, c.shfl_count)},
                {"barrier uniformity", c.barrier_uniform ? "PASS" : "FAIL"},
                {"worst bank conflict", bank},
                {"GPU WCET", wcet},
                {"sha256_ptx", to_hex(c.sha256_ptx)},
                {"cert_digest", to_hex(c.cert_digest)}},
               md);
    h2("2. Kernel parameters (.param)");
    {
        std::vector<std::vector<std::string>> rows;
        for (const PtxParamInfo& p : b.params) {
            rows.push_back({p.name, p.ptx_type, p.is_region() ? std::format("{}<{}> global pointer", p.kind == PtxParamInfo::Kind::RegionMut ? "region_mut" : "region", p.elem) : "scalar",
                            p.count.empty() ? "-" : p.count});
        }
        o += table({"name", ".param", "kind", "elements"}, rows, md);
    }
    h2("3. CTA shared-memory layout");
    if (c.shared.empty()) {
        o += md ? "_No `.shared` arrays._\n" : "  (no .shared arrays)\n";
    } else {
        std::vector<std::vector<std::string>> rows;
        for (const PtxSharedInfo& x : c.shared) {
            rows.push_back({x.name, x.type, std::to_string(x.count), std::format("[{}, {})", x.offset, x.offset + x.bytes), std::to_string(x.bytes),
                            std::format("{}..{}", (x.offset / 4) % 32, ((x.offset + x.bytes - 1) / 4) % 32)});
        }
        o += table({"tile", "type", "count", "byte range", "bytes", "first..last bank"}, rows, md);
    }
    h2("4. Hazard & proof analysis (independent TCB)");
    o += table({"class", "requirement", "result"}, hz, md);
    h2("5. Deterministic CTA/warp emulator smoke runs");
    if (smoke.empty()) {
        o += md ? "_Skipped (--no-emu)._\n" : "  (skipped: --no-emu)\n";
    } else {
        std::vector<std::vector<std::string>> rows;
        for (const PtxSmokeRun& r : smoke) {
            rows.push_back({std::to_string(r.scalar), std::format("{}x{}x{}", r.launch.grid_dim[0], r.launch.grid_dim[1], r.launch.grid_dim[2]),
                            r.error.empty() ? r.emu.code : "error: " + r.error, std::to_string(r.emu.steps), std::to_string(r.emu.barriers), std::to_string(r.emu.shuffles),
                            std::format("{:016x}", r.checksum)});
        }
        o += table({"u64 params", "grid", "result", "steps", "barriers", "shuffles", "checksum(out)"}, rows, md);
    }
    h2("6. Certified PTX");
    if (md) {
        o += "```ptx\n" + b.ptx + "```\n";
    } else {
        size_t p = 0, n = 1;
        while (p < b.ptx.size()) {
            const size_t nl = b.ptx.find('\n', p);
            o += std::format("  {:4} | {}\n", n++, b.ptx.substr(p, nl == std::string::npos ? std::string::npos : nl - p));
            if (nl == std::string::npos) break;
            p = nl + 1;
        }
    }
    h2("7. Provenance (PTX line -> @wave statement)");
    {
        std::vector<std::vector<std::string>> rows;
        for (const PtxProvenance& x : b.provenance) rows.push_back({std::to_string(x.line), x.ptx, x.wave});
        o += table({"line", "PTX", "L2 @wave"}, rows, md);
    }
    return o;
}

}  // namespace jot
