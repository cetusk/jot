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
#pragma once

#include "jot_arm64_encoder.hpp"
#include "jot_arm64_tcb.hpp"
#include "jot_hybrid_verify.hpp"
#include "jot_ir.hpp"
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
    bool run_emulator = true;       // ARM64: run validate_arm64_unit (TCB + emulator parity)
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
    std::vector<LiveRange> live;
    size_t gprs_used = 0, simd_used = 0, peak_gpr = 0, peak_simd = 0, spills = 0;
    ProjectorPortModel ports;
    std::vector<ProvRow> provenance;
    std::string emulator;  // parity status
};

struct CrossIsaRow {
    std::string metric, x86, arm;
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
inline std::string cppize(std::string s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '%') continue;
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
        return std::format("{} {} {}", a[0], b->second, a[1]);
    }
    if (base == "const.f64" && n(1)) return a[0];
    if (base == "const.f32" && n(1)) return a[0] + (a[0].find('.') != std::string::npos ? "f" : ".0f");
    if (base == "const.u64" && n(1)) return std::format("UINT64_C({})", a[0]);
    if (base == "const.bool" && n(1)) return a[0];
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
    // zext reinterprets the narrow source as unsigned first, sext as signed: they differ on negative narrow values.
    if (base == "cast.zext" && n(1)) return std::format("{}(static_cast<std::make_unsigned_t<decltype({})>>({}))", t, a[0], a[0]);
    if (base == "cast.sext" && n(1)) return std::format("{}(static_cast<std::make_signed_t<decltype({})>>({}))", t, a[0], a[0]);
    if (base == "cast.trunc" && n(1)) return std::format("{}({})", t, a[0]);
    if (base.starts_with("cast.") && n(1)) return std::format("static_cast<{}>({})", t, a[0]);
    if (base.starts_with("bitcast.") && n(1)) return std::format("std::bit_cast<{}>({})", t, a[0]);
    if (base == "load.scalar" && n(2)) return std::format("{}[{}]", a[0], a[1]);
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
    if (cap) line(0, std::format("// @cap.grant{}: no syscalls, no heap, no I/O, no indirect control flow", cap->header));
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
    for (const std::string& r : reqs) {
        auto args_of = [&](std::string_view pre) -> std::vector<std::string> {
            if (!r.starts_with(pre) || r.back() != ')') return {};
            return arm64_compile::split_top(std::string_view(r).substr(pre.size(), r.size() - pre.size() - 1));
        };
        for (const std::string& a : args_of("region.disjoint(")) restrict_set.insert(a);
        if (auto a = args_of("proof.align("); a.size() == 2) align[a[0]] = a[1];
        if (auto a = args_of("proof.sealed("); a.size() == 1) sealed.insert(a[0]);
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
                if (p.type.starts_with("region_mut<")) pi.note += ", written";
            } else {
                pi.cpp = cpp_type(p.type);
            }
            ps.push_back(std::move(pi));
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
        if (r.starts_with("region.disjoint(")) line(1, std::format("[[assume({})]];  // req {}", cppize(replace_all(r, "region.disjoint", "disjoint")), r));
        else if (r.starts_with("proof.align(")) {
            auto a = arm64_compile::split_top(std::string_view(r).substr(12, r.size() - 13));
            if (a.size() == 2) line(1, std::format("assert(std::is_sufficiently_aligned<{}>({}));  // req {}", a[1], a[0], r));
        } else if (r.starts_with("proof.size(")) {
            line(1, std::format("assert({});  // req {}", r.substr(11, r.size() - 12), r));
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
        std::vector<std::string> iter_stack;
        auto emit = [&](auto&& self, const std::vector<Stmt>& body, size_t depth) -> void {
            for (const Stmt& s : body) {
                const std::string& h = s.head;
                std::string after;
                if (h.starts_with("proof.")) {
                    line(depth, "// proof: " + h.substr(6));
                } else if (h.starts_with("wave.for ")) {
                    // wave.for %i = a to b step s [unroll(u)] [iter(%acc = %init) -> (%out)]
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
                    std::string carried;
                    const size_t it = extra.find("iter(");
                    if (it != std::string::npos) {
                        const size_t close = extra.find(')', it);
                        const std::string decl = extra.substr(it + 5, close - it - 5);  // acc = init
                        const size_t e2 = decl.find(" = ");
                        carried = decl.substr(0, e2);
                        line(depth, std::format("auto {};  // loop-carried (iter)", decl));
                        const size_t arrow = extra.find("-> (", close);
                        if (arrow != std::string::npos) {
                            const std::string outv = extra.substr(arrow + 4, extra.find(')', arrow) - arrow - 4);
                            after = std::format("const auto {} = {};  // loop result", outv, carried);
                        }
                    }
                    iter_stack.push_back(carried);
                    const size_t un = extra.find("unroll(");
                    const std::string note = un != std::string::npos ? std::format("  // {}", extra.substr(un, extra.find(')', un) - un + 1)) : "";
                    line(depth, std::format("for (uint64_t {0} = {1}; {0} < {2}; {0} += {3}) {{{4}", var, lo, hi, step, note));
                    self(self, s.body, depth + 1);
                    iter_stack.pop_back();
                    line(depth, "}");
                    if (!after.empty()) line(depth, after);
                    continue;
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
                    iter_stack.push_back("");
                    self(self, s.body, depth + 1);
                    iter_stack.pop_back();
                    line(depth, "}");
                    continue;
                } else if (h.starts_with("wave.if(")) {
                    line(depth, std::format("if ({}) {{", cppize(h.substr(8, h.rfind(')') - 8))));
                    self(self, s.body, depth + 1);
                    line(depth, "}");
                    continue;
                } else if (h.starts_with("wave.yield(")) {
                    const std::string v = cppize(h.substr(11, h.size() - 12));
                    const std::string tgt = iter_stack.empty() ? "" : iter_stack.back();
                    line(depth, tgt.empty() ? std::format("yield({});", v) : std::format("{} = {};  // yield", tgt, v));
                } else if (h.starts_with("wave.return(")) {
                    line(depth, std::format("return {};", cppize(h.substr(12, h.size() - 13))));
                } else if (h == "wave.return_void") {
                    line(depth, "return;");
                } else if (h.starts_with("return ")) {
                    line(depth, cppize(h) + ";");
                } else if (auto st = render_wave_store(h, region_elem)) {
                    line(depth, *st + "  // " + h.substr(0, h.find('(')));
                } else {
                    const size_t colon = h.find(':'), eq = h.find(" = ");
                    if (h.starts_with("%") && colon != std::string::npos && eq != std::string::npos && colon < eq) {
                        const std::string ty = h.substr(colon + 1, eq - colon - 1);
                        const std::string rhs = h.substr(eq + 3);
                        if (auto r = render_wave_op(rhs, ty, region_elem)) {
                            line(depth, std::format("{} {} = {};  // {}", cpp_type(ty), cppize(h.substr(0, colon)), *r, rhs.substr(0, rhs.find('('))));
                        } else {
                            line(depth, std::format("{} {} = {};", cpp_type(ty), cppize(h.substr(0, colon)), cppize(rhs)));
                        }
                    } else {
                        line(depth, cppize(h) + ";");
                    }
                }
                if (s.has_block) {
                    line(depth, "{");
                    self(self, s.body, depth + 1);
                    line(depth, "}");
                }
            }
        };
        emit(emit, wave->body, 1);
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

inline void build_x86(const UnitIR& ir, const ProjectOptions& opt, ArchView& v) {
    v.arch = "x86_64";
    v.target = "x86_64.avx2_golden_cove";
    v.vector_width_f32 = 8;
    auto k = compile_unit(ir);
    if (!k) {
        v.unavailable_reason = k.error();
        return;
    }
    v.available = true;
    v.lowering = k->template_name.empty() ? std::string("uop.lower(wave_ssa)") : k->template_name;
    v.abi = abi::abi_name(k->abi);
    v.code_bytes = k->code.size();
    const VerificationCertificate cert = certify_unit(ir, k->code);
    v.inst_count = cert.inst_count;
    v.tcb_verified = cert.verified;
    v.tcb_diagnostics = cert.diagnostics;
    v.cert_digest = to_hex(cert.cert_digest);
    v.frame_mode = cert.uses_spill_frame
                       ? std::format("abi.spill_frame (saved gprs=0x{:04x}, xmms=0x{:04x}, frame={} B)", cert.saved_gprs, cert.saved_xmms, cert.frame_bytes)
                       : std::string("leaf (zero-stack, Win64 volatile-only)");
    if (opt.run_hybrid && cert.verified) {
        const HybridVerifyReport h = verify_hybrid(ir, k->code, cert);
        v.hybrid_verdict = h.verdict();
        for (const TierReport* t : {&h.tier1, &h.tier2, &h.tier3}) {
            v.hybrid_tiers.push_back(std::format("{}: {} ({} obligations) {}", t->name, t->pass ? "PASS" : "FAIL", t->obligations, t->summary));
        }
    } else {
        v.hybrid_verdict = cert.verified ? "not run" : "skipped (TCB rejected)";
    }
    v.emulator = "native host x86-64 (FFI-gated execution; see `jot verify` / `jot bench`)";
    auto ops = hv::recover_operands(k->code, cert.listing);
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
inline void build_arm64(const UnitIR& ir, const ProjectOptions& opt, ArchView& v) {
    v.arch = "arm64";
    v.target = std::string(kArm64Target);
    v.vector_width_f32 = 4;
    auto k = compile_unit_arm64(ir);
    if (!k) {
        v.unavailable_reason = k.error();
        return;
    }
    v.available = true;
    v.lowering = k->lowering;
    v.abi = arm64_abi_name(k->abi);
    v.frame_mode = "leaf (zero-stack, AAPCS64 volatile-only: x0..x17, v0..v7, v16..v31)";
    v.code_bytes = k->code.size();
    const Arm64Certificate cert = verify_arm64_machine_code(k->code, merkle_root(ir));
    v.inst_count = cert.inst_count;
    v.tcb_verified = cert.verified;
    v.tcb_diagnostics = cert.diagnostics;
    v.cert_digest = to_hex(cert.cert_digest);
    v.hybrid_verdict = "n/a (ARM64: TCB + architectural emulator)";
    if (opt.run_emulator) {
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
        v.emulator = "not run";
    }
    std::map<size_t, const ProvenanceEntry*> prov;
    for (const ProvenanceEntry& p : k->provenance) prov[p.pc_offset] = &p;
    std::map<std::string, RegUse> regs;
    std::vector<std::string> order;
    for (int r = 0; r < 31; ++r) order.push_back(std::format("g{:02}", r));
    for (int r = 0; r < 32; ++r) order.push_back(std::format("v{:02}", r));
    std::vector<size_t> pcs;
    for (const Arm64DecodedInst& d : cert.listing) {
        pcs.push_back(d.offset);
        for (unsigned r = 0; r < 31; ++r) {
            if ((d.used_gprs >> r) & 1u) {
                RegUse& u = regs[std::format("g{:02}", r)];
                u.name = std::format("x{}", r);
                u.pcs.push_back(d.offset);
            }
        }
        for (unsigned r = 0; r < 32; ++r) {
            if ((d.used_vecs >> r) & 1u) {
                RegUse& u = regs[std::format("v{:02}", r)];
                u.name = std::format("v{}", r);
                u.simd = true;
                u.pcs.push_back(d.offset);
            }
        }
        ProvRow row;
        row.pc = d.offset;
        row.bytes = hex_bytes(k->code, d.offset, 4);
        row.disasm = d.mnemonic;
        if (auto it = prov.find(d.offset); it != prov.end()) {
            row.l2 = it->second->layer2_op;
            row.l0 = it->second->layer0_axiom;
        }
        v.provenance.push_back(std::move(row));
    }
    finish_live(v, regs, pcs, k->code.size(), order);
    v.spills = 0;  // the TCB rejects every sp-based access: spills are impossible by construction
    ProjectorPortModel& pm = v.ports;
    pm.machine = "Neoverse V2 (V0/V1 ASIMD, L0/L1 Load, S0/S1 Store, I0..I3 Int/Branch; 8-wide dispatch)";
    pm.frontend_width = 8;
    pm.loop_offset = k->hot_loop_offset;
    pm.loop_bytes = k->hot_loop_bytes;
    PortRow vp{"V0/V1", "ASIMD/FP", 2, 0, 0}, lp{"L0/L1", "Load", 2, 0, 0}, sp{"S0/S1", "Store", 2, 0, 0}, ip{"I0..I3", "Int/Branch", 4, 0, 0};
    bool prev_flags = false;
    for (const Arm64DecodedInst& d : cert.listing) {
        if (d.offset < pm.loop_offset || d.offset >= pm.loop_offset + pm.loop_bytes) continue;
        ++pm.loop_insts;
        const std::string& m = d.mnemonic;
        const std::string op = m.substr(0, m.find(' '));
        uint32_t fused = 1;
        const bool vec = m.find(".4s") != std::string::npos;
        if (op == "ldr" || op == "str") {
            const char rc = m.size() > 4 ? m[4] : '?';
            const uint32_t width = rc == 'q' ? 16 : rc == 'x' ? 8 : 4;
            (op == "ldr" ? lp : sp).uops++;
            if (m.find("], #") != std::string::npos) ++ip.uops;  // post-index writeback
            pm.bytes_per_iter += width;
        } else if (op == "prfm") {
            ++lp.uops;
        } else if (op.starts_with("b.") || op == "b" || op == "cbz" || op == "cbnz") {
            if (prev_flags && op.starts_with("b.")) fused = 0;  // subs/cmp + b.cc fusion
            else ++ip.uops;
        } else if (op.starts_with("f") || op == "dup" || m.find(".16b") != std::string::npos || m.find(".s[") != std::string::npos) {
            ++vp.uops;  // ASIMD / FP pipe (incl. dup, ins/umov lane moves, eor/orr .16b)
            if (op == "fmla") pm.flops_per_iter += 8;
            else if (op == "fmadd") pm.flops_per_iter += 2;
            else if ((op == "fadd" || op == "fsub" || op == "fmul" || op == "fminnm" || op == "fmaxnm" || op == "fmin" || op == "fmax" || op == "faddp")) pm.flops_per_iter += vec ? 4 : 1;
        } else {
            ++ip.uops;
        }
        prev_flags = (op == "subs" || op == "cmp" || op == "adds");
        pm.fused_uops += fused;
    }
    pm.rows = {vp, lp, sp, ip};
    pm.frontend_fit = pm.fused_uops <= 1536;
    pm.frontend_note = std::format("MOP cache: {} macro-ops in the loop body (capacity 1536) -> {}", pm.fused_uops, pm.frontend_fit ? "fits" : "does not fit");
    finish_ports(pm);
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
    rep.pseudocode = decompile(ir);
    {
        TypeCheckResult tc = parse_and_verify_types(ir);
        rep.types_ok = tc.ok;
        rep.types = std::move(tc.registry);
        rep.type_diagnostics = std::move(tc.diagnostics);
    }
    if (opt.arch == ProjectArch::X86_64 || opt.arch == ProjectArch::Both) {
        ArchView v;
        build_x86(ir, opt, v);
        rep.arches.push_back(std::move(v));
    }
    if (opt.arch == ProjectArch::Arm64 || opt.arch == ProjectArch::Both) {
        ArchView v;
        build_arm64(ir, opt, v);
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
    auto h3 = [&](const std::string& s) { o += md ? "\n### " + s + "\n\n" : "\n  [" + s + "]\n"; };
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
    for (const ArchView& v : r.arches) {
        const std::string p = v.target + ": ";
        if (!v.available) {
            badges.push_back({p + "status", "UNAVAILABLE: " + v.unavailable_reason});
            continue;
        }
        badges.push_back({p + "lowering", v.lowering});
        badges.push_back({p + "abi", v.abi});
        badges.push_back({p + "frame mode", v.frame_mode});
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

}  // namespace jot
