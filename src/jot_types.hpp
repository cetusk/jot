// jot_types.hpp -- Phase 2.1 shared type system & layout verifier (namespace jot)
//
// Part of the Minimal TCB: depends only on jot_ir.hpp and the C++ standard library.
//
//   * Built-in scalar types   bool, i8..i64, u8..u64, f32, f64   (exact size / align / class)
//   * Built-in SIMD types     v<8,f32>, v<4,f64>, v<8,i32>, v<8,u32>, v<4,i64>, v<4,u64>, mask<8>, mask<4>
//   * Composite value types   `@type struct <Name> { ... }` / `@type enum <Name> { ... }` directives of a
//                             canonical .jots unit, parsed and layout-verified by parse_and_verify_types():
//
//     @type struct Vec3 {                         @type enum EvalItem {
//       field x:f32 @offset(0)                      tag_type u8
//       field y:f32 @offset(4)                      variant Ok(val:f64) @tag(0)
//       field z:f32 @offset(8)                      variant Skip @tag(1)
//       layout size=12 align=4                      layout tag_offset=0 payload_offset=8 size=16 align=8
//     }                                           }
//
// Every layout is explicit (zero hidden padding ambiguity) and checked against PHASE_2_1_SPEC.md 1.2:
//   struct : CamelCase unique name (no built-in collision), >= 1 unique field, align a power of two in
//            [1, 64] with align >= max field align, size > 0 and size % align == 0, every field naturally
//            aligned, inside [0, size) and non-overlapping.
//   enum   : tag_type in {u8, u16, u32}, >= 1 variant with unique names and unique tags that fit the tag
//            type; payload fields laid out sequentially from payload_offset with natural alignment
//            (offsets recorded relative to payload_offset); tag_offset aligned and tag_offset +
//            sizeof(tag) <= payload_offset; align a power of two in [1, 64] >= max(tag, variant) align;
//            payload_offset % max_variant_align == 0; size > 0, size % align == 0; payloads inside size.
//   both   : nested @type references must resolve and be acyclic (ir.type_cycle).
#pragma once

#include "jot_ir.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace jot {

// =====================================================================================
// Built-in scalar types
// =====================================================================================
enum class ScalarTy : uint8_t { Bool, I8, I16, I32, I64, U8, U16, U32, U64, F32, F64 };

inline constexpr ScalarTy kAllScalars[] = {ScalarTy::Bool, ScalarTy::I8,  ScalarTy::I16, ScalarTy::I32,
                                           ScalarTy::I64,  ScalarTy::U8,  ScalarTy::U16, ScalarTy::U32,
                                           ScalarTy::U64,  ScalarTy::F32, ScalarTy::F64};

inline constexpr size_t scalar_size(ScalarTy t) noexcept {
    switch (t) {
        case ScalarTy::Bool: case ScalarTy::I8: case ScalarTy::U8: return 1;
        case ScalarTy::I16: case ScalarTy::U16: return 2;
        case ScalarTy::I32: case ScalarTy::U32: case ScalarTy::F32: return 4;
        case ScalarTy::I64: case ScalarTy::U64: case ScalarTy::F64: return 8;
    }
    return 0;
}
inline constexpr size_t scalar_align(ScalarTy t) noexcept { return scalar_size(t); }
inline constexpr bool scalar_signed(ScalarTy t) noexcept {
    return t == ScalarTy::I8 || t == ScalarTy::I16 || t == ScalarTy::I32 || t == ScalarTy::I64;
}
inline constexpr bool scalar_is_float(ScalarTy t) noexcept { return t == ScalarTy::F32 || t == ScalarTy::F64; }
inline constexpr bool scalar_is_int(ScalarTy t) noexcept { return !scalar_is_float(t) && t != ScalarTy::Bool; }

inline constexpr const char* scalar_name(ScalarTy t) noexcept {
    switch (t) {
        case ScalarTy::Bool: return "bool";
        case ScalarTy::I8: return "i8";
        case ScalarTy::I16: return "i16";
        case ScalarTy::I32: return "i32";
        case ScalarTy::I64: return "i64";
        case ScalarTy::U8: return "u8";
        case ScalarTy::U16: return "u16";
        case ScalarTy::U32: return "u32";
        case ScalarTy::U64: return "u64";
        case ScalarTy::F32: return "f32";
        case ScalarTy::F64: return "f64";
    }
    return "?";
}

inline constexpr std::optional<ScalarTy> parse_scalar(std::string_view s) noexcept {
    for (ScalarTy t : kAllScalars) {
        if (s == scalar_name(t)) return t;
    }
    return std::nullopt;
}

// =====================================================================================
// Built-in SIMD / mask types (one 256-bit YMM register each)
// =====================================================================================
enum class VecTy : uint8_t { V8F32, V4F64, V8I32, V8U32, V4I64, V4U64, Mask8, Mask4 };

inline constexpr VecTy kAllVecs[] = {VecTy::V8F32, VecTy::V4F64, VecTy::V8I32, VecTy::V8U32,
                                     VecTy::V4I64, VecTy::V4U64, VecTy::Mask8, VecTy::Mask4};

inline constexpr size_t vec_lanes(VecTy t) noexcept {
    switch (t) {
        case VecTy::V8F32: case VecTy::V8I32: case VecTy::V8U32: case VecTy::Mask8: return 8;
        case VecTy::V4F64: case VecTy::V4I64: case VecTy::V4U64: case VecTy::Mask4: return 4;
    }
    return 0;
}
// Lane element type. A mask lane is all-ones / all-zeros of the lane width (MSB = predicate).
inline constexpr ScalarTy vec_elem(VecTy t) noexcept {
    switch (t) {
        case VecTy::V8F32: return ScalarTy::F32;
        case VecTy::V4F64: return ScalarTy::F64;
        case VecTy::V8I32: return ScalarTy::I32;
        case VecTy::V8U32: case VecTy::Mask8: return ScalarTy::U32;
        case VecTy::V4I64: return ScalarTy::I64;
        case VecTy::V4U64: case VecTy::Mask4: return ScalarTy::U64;
    }
    return ScalarTy::U64;
}
inline constexpr size_t vec_size(VecTy) noexcept { return 32; }
inline constexpr size_t vec_align(VecTy) noexcept { return 32; }
inline constexpr bool vec_is_mask(VecTy t) noexcept { return t == VecTy::Mask8 || t == VecTy::Mask4; }

inline constexpr const char* vec_name(VecTy t) noexcept {
    switch (t) {
        case VecTy::V8F32: return "v<8,f32>";
        case VecTy::V4F64: return "v<4,f64>";
        case VecTy::V8I32: return "v<8,i32>";
        case VecTy::V8U32: return "v<8,u32>";
        case VecTy::V4I64: return "v<4,i64>";
        case VecTy::V4U64: return "v<4,u64>";
        case VecTy::Mask8: return "mask<8>";
        case VecTy::Mask4: return "mask<4>";
    }
    return "?";
}

inline constexpr std::optional<VecTy> parse_vec(std::string_view s) noexcept {
    for (VecTy t : kAllVecs) {
        if (s == vec_name(t)) return t;
    }
    return std::nullopt;
}

static_assert(vec_lanes(VecTy::V4F64) * scalar_size(vec_elem(VecTy::V4F64)) == 32);
static_assert(vec_lanes(VecTy::Mask8) * scalar_size(vec_elem(VecTy::Mask8)) == 32);

// =====================================================================================
// Phase 4.3: fixed-length array field types  array<Elem,K>  (no spaces, 1 <= K <= 4096; Elem a scalar or a
// declared @type -- never another array)
// =====================================================================================
inline constexpr size_t kArrayFieldMaxLen = 4096;
inline constexpr size_t kFieldPathMaxDepth = 8;

struct ArrayType {
    std::string elem;
    size_t len = 0;
};

inline std::optional<ArrayType> parse_array_type(std::string_view t) {
    if (!t.starts_with("array<") || !t.ends_with(">")) return std::nullopt;
    const std::string_view in = t.substr(6, t.size() - 7);
    const size_t comma = in.rfind(',');
    if (comma == std::string_view::npos || comma == 0) return std::nullopt;
    const std::string_view e = in.substr(0, comma), k = in.substr(comma + 1);
    if (k.empty() || k.size() > 4 || (k.size() > 1 && k.front() == '0')) return std::nullopt;
    size_t n = 0;
    for (char c : k) {
        if (c < '0' || c > '9') return std::nullopt;
        n = n * 10 + size_t(c - '0');
    }
    if (n < 1 || n > kArrayFieldMaxLen) return std::nullopt;
    for (char c : e) {
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')) return std::nullopt;
    }
    return ArrayType{std::string(e), n};
}

// =====================================================================================
// Composite type descriptors
// =====================================================================================
struct StructField {
    std::string name;
    std::string type_name;  // scalar name or a declared @type name
    size_t offset = 0;      // from the start of the struct
    size_t size = 0;
    size_t align = 1;
};

struct StructDecl {
    std::string name;
    std::vector<StructField> fields;  // declaration order
    size_t size = 0;
    size_t align = 1;
};

struct EnumVariantField {
    std::string name;
    std::string type_name;
    size_t offset = 0;  // RELATIVE to EnumDecl::payload_offset (natural alignment inside the variant)
    size_t size = 0;
    size_t align = 1;
};

struct EnumVariant {
    std::string name;
    uint64_t tag = 0;
    std::vector<EnumVariantField> fields;  // empty: unit variant
    size_t payload_size = 0;               // end of the last field (relative to payload_offset)
    size_t payload_align = 1;              // max field align (1 for a unit variant)
};

struct EnumDecl {
    std::string name;
    ScalarTy tag_type = ScalarTy::U8;
    std::vector<EnumVariant> variants;
    size_t tag_offset = 0;
    size_t payload_offset = 0;
    size_t size = 0;
    size_t align = 1;

    const EnumVariant* find_variant(std::string_view v) const {
        for (const EnumVariant& x : variants) {
            if (x.name == v) return &x;
        }
        return nullptr;
    }
};

struct TypeRegistry {
    std::vector<StructDecl> structs;
    std::vector<EnumDecl> enums;

    const StructDecl* find_struct(std::string_view n) const {
        for (const StructDecl& s : structs) {
            if (s.name == n) return &s;
        }
        return nullptr;
    }
    const EnumDecl* find_enum(std::string_view n) const {
        for (const EnumDecl& e : enums) {
            if (e.name == n) return &e;
        }
        return nullptr;
    }
    bool is_composite(std::string_view n) const { return find_struct(n) != nullptr || find_enum(n) != nullptr; }

    // True iff a value of type n contains an f32 / f64 (scalar, SIMD lane or nested @type field).
    bool has_float(std::string_view n, unsigned depth = 0) const {
        if (depth > 64) return false;  // cyclic declarations are rejected separately
        if (auto s = parse_scalar(n)) return scalar_is_float(*s);
        if (auto v = parse_vec(n)) return scalar_is_float(vec_elem(*v));
        if (auto a = parse_array_type(n)) return has_float(a->elem, depth + 1);
        if (const StructDecl* s = find_struct(n)) {
            for (const auto& f : s->fields) {
                if (has_float(f.type_name, depth + 1)) return true;
            }
        }
        if (const EnumDecl* e = find_enum(n)) {
            for (const auto& v : e->variants) {
                for (const auto& f : v.fields) {
                    if (has_float(f.type_name, depth + 1)) return true;
                }
            }
        }
        return false;
    }

    // Byte size of any value type: scalar, SIMD / mask, or declared struct / enum.
    std::optional<size_t> sizeof_type(std::string_view n) const {
        if (auto s = parse_scalar(n)) return scalar_size(*s);
        if (auto v = parse_vec(n)) return vec_size(*v);
        if (const StructDecl* s = find_struct(n)) return s->size;
        if (const EnumDecl* e = find_enum(n)) return e->size;
        if (auto a = parse_array_type(n); a && !parse_array_type(a->elem)) {
            if (auto es = sizeof_type(a->elem)) return *es * a->len;
        }
        return std::nullopt;
    }
    std::optional<size_t> alignof_type(std::string_view n) const {
        if (auto s = parse_scalar(n)) return scalar_align(*s);
        if (auto v = parse_vec(n)) return vec_align(*v);
        if (const StructDecl* s = find_struct(n)) return s->align;
        if (const EnumDecl* e = find_enum(n)) return e->align;
        if (auto a = parse_array_type(n); a && !parse_array_type(a->elem)) return alignof_type(a->elem);
        return std::nullopt;
    }

    // Phase 4.3: a field path inside one element of a struct region:  seg ( '.' seg )*  with  seg = field ( '[' k ']' )?
    // (at most kFieldPathMaxDepth segments). Every segment but the last names a struct-typed field (or an array of
    // structs indexed by a literal k); `[k]` requires an array<Elem,K> field with k < K. Returns the byte offset of
    // the addressed value from the start of the element and its type name (scalar, @type or array<..>).
    struct FieldRef {
        size_t offset = 0;
        std::string type_name;
    };
    std::optional<FieldRef> resolve_field_path(const StructDecl& root, std::string_view path, std::string* why = nullptr) const {
        auto err = [&](std::string m) -> std::optional<FieldRef> {
            if (why) *why = std::move(m);
            return std::nullopt;
        };
        FieldRef r;
        const StructDecl* cur = &root;
        size_t depth = 0, pos = 0;
        while (true) {
            if (++depth > kFieldPathMaxDepth) return err(std::format("field path '{}' is deeper than {}", path, kFieldPathMaxDepth));
            if (!cur) return err(std::format("'{}': '{}' is not a struct", path, r.type_name));
            size_t end = pos;
            while (end < path.size() && path[end] != '.' && path[end] != '[') ++end;
            const std::string_view name = path.substr(pos, end - pos);
            const StructField* f = nullptr;
            for (const StructField& x : cur->fields) {
                if (x.name == name) f = &x;
            }
            if (!f) return err(std::format("struct {} has no field '{}'", cur->name, name));
            r.offset += f->offset;
            r.type_name = f->type_name;
            if (end < path.size() && path[end] == '[') {
                const size_t close = path.find(']', end);
                const auto at = parse_array_type(r.type_name);
                if (!at) return err(std::format("'{}': field '{}' ({}) is not an array", path, name, r.type_name));
                if (close == std::string_view::npos || close == end + 1 || close - end - 1 > 4) return err(std::format("'{}': malformed element index", path));
                size_t k = 0;
                for (size_t i = end + 1; i < close; ++i) {
                    if (path[i] < '0' || path[i] > '9') return err(std::format("'{}': the element index must be a literal", path));
                    k = k * 10 + size_t(path[i] - '0');
                }
                if (k >= at->len) return err(std::format("'{}': element {} is outside {} (statically out of bounds)", path, k, r.type_name));
                const auto es = sizeof_type(at->elem);
                if (!es) return err(std::format("'{}': unknown element type {}", path, at->elem));
                r.offset += k * *es;
                r.type_name = at->elem;
                end = close + 1;
            }
            if (end == path.size()) return r;
            if (path[end] != '.') return err(std::format("'{}': expected '.' after '{}'", path, name));
            pos = end + 1;
            cur = find_struct(r.type_name);
        }
    }
};

struct TypeDiagnostic {
    std::string code;   // "ir.type_*"
    std::string where;  // "@type <Name>"
    std::string message;
};

struct TypeCheckResult {
    bool ok = false;
    TypeRegistry registry;
    std::vector<TypeDiagnostic> diagnostics;
};

namespace types_detail {

inline constexpr size_t kMaxTypeBytes = size_t(1) << 30;  // same ceiling as proof.align / region extents

inline bool is_upper(char c) { return c >= 'A' && c <= 'Z'; }
inline bool is_ident_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}
// [A-Z][A-Za-z0-9_]*
inline bool is_camel_name(std::string_view s) {
    return !s.empty() && is_upper(s.front()) && std::all_of(s.begin(), s.end(), is_ident_char);
}
// [A-Za-z_][A-Za-z0-9_]*
inline bool is_field_name(std::string_view s) {
    return !s.empty() && !(s.front() >= '0' && s.front() <= '9') && std::all_of(s.begin(), s.end(), is_ident_char);
}
inline bool is_pow2(uint64_t v) { return v != 0 && (v & (v - 1)) == 0; }
inline size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

// Canonical unsigned decimal: digits only, no leading zeros (except "0"), <= 18 digits.
inline std::optional<uint64_t> parse_canon_uint(std::string_view s) {
    if (s.empty() || s.size() > 18) return std::nullopt;
    if (s.size() > 1 && s.front() == '0') return std::nullopt;
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return std::nullopt;
        v = v * 10 + uint64_t(c - '0');
    }
    return v;
}

inline std::string lower(std::string_view s) {
    std::string o(s);
    for (char& c : o) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return o;
}

// Case-insensitive collision with a built-in type or type constructor keyword.
inline bool collides_with_builtin(std::string_view name) {
    static constexpr std::string_view kBuiltins[] = {"bool", "i8",  "i16",   "i32",        "i64",   "u8",
                                                     "u16",  "u32", "u64",   "f32",        "f64",   "void",
                                                     "v",    "mask", "region", "region_mut", "index", "csr_ptr"};
    const std::string l = lower(name);
    return std::find(std::begin(kBuiltins), std::end(kBuiltins), l) != std::end(kBuiltins);
}

// "k1=v1 k2=v2 ..." with exactly the keys `keys` in that canonical order.
inline std::optional<std::vector<uint64_t>> parse_layout(std::string_view rest, std::initializer_list<std::string_view> keys) {
    std::vector<uint64_t> out;
    size_t pos = 0;
    for (std::string_view k : keys) {
        if (pos > rest.size()) return std::nullopt;
        size_t end = rest.find(' ', pos);
        if (end == std::string_view::npos) end = rest.size();
        const std::string_view tok = rest.substr(pos, end - pos);
        const size_t eq = tok.find('=');
        if (eq == std::string_view::npos || tok.substr(0, eq) != k) return std::nullopt;
        auto v = parse_canon_uint(tok.substr(eq + 1));
        if (!v) return std::nullopt;
        out.push_back(*v);
        pos = end + 1;
    }
    if (pos != rest.size() + 1) return std::nullopt;  // trailing tokens
    return out;
}

// "<name>:<type>" with no spaces.
inline bool split_field(std::string_view s, std::string& name, std::string& type) {
    const size_t colon = s.find(':');
    if (colon == std::string_view::npos || s.find(':', colon + 1) != std::string_view::npos) return false;
    name = std::string(s.substr(0, colon));
    type = std::string(s.substr(colon + 1));
    return is_field_name(name) && !type.empty() && type.find(' ') == std::string::npos;
}

// Size / align of a field type known at parse time (scalars) or later (composites: declared layout).
struct FieldTypeInfo {
    bool known = false;
    bool composite = false;
    size_t size = 0, align = 1;
    std::string elem;  // Phase 4.3: the @type element of an array<Elem,K> field (cycle edges)
};

}  // namespace types_detail

// =====================================================================================
// parse_and_verify_types: every @type directive of the unit
// =====================================================================================
inline TypeCheckResult parse_and_verify_types(const UnitIR& ir) {
    using namespace types_detail;
    TypeCheckResult res;
    auto& D = res.diagnostics;
    auto add = [&](std::string code, std::string_view name, std::string msg) {
        D.push_back(TypeDiagnostic{std::move(code), std::format("@type {}", name), std::move(msg)});
    };

    // ---- pass 1: syntax, names, duplicates -------------------------------------------------
    struct Pending {
        bool is_struct = true;
        size_t index = 0;  // into registry.structs / registry.enums
    };
    std::map<std::string, Pending> declared;
    for (const Directive& d : ir.directives) {
        if (d.name != "type") continue;
        const std::string_view h = d.header;
        const bool is_struct = h.starts_with("struct ");
        const bool is_enum = h.starts_with("enum ");
        const std::string_view name = is_struct ? h.substr(7) : is_enum ? h.substr(5) : h;
        if (!d.target.empty() || !d.has_block || (!is_struct && !is_enum)) {
            add("ir.type_syntax", name, "expected '@type struct <Name> {' or '@type enum <Name> {'");
            continue;
        }
        if (!is_camel_name(name)) {
            add("ir.type_name", name, "type name must match [A-Z][A-Za-z0-9_]*");
            continue;
        }
        if (collides_with_builtin(name)) {
            add("ir.type_builtin", name, "type name collides with a built-in type");
            continue;
        }
        if (declared.count(std::string(name))) {
            add("ir.type_duplicate", name, "type is declared more than once in this unit");
            continue;
        }
        for (const Stmt& s : d.body) {
            if (s.has_block) add("ir.type_syntax", name, std::format("'{}': nested blocks are not allowed", s.head));
        }
        if (is_struct) {
            StructDecl sd;
            sd.name = std::string(name);
            bool layout_seen = false, ok = true;
            for (size_t i = 0; i < d.body.size(); ++i) {
                const std::string_view head = d.body[i].head;
                if (head.starts_with("field ")) {
                    if (layout_seen) {
                        add("ir.type_syntax", name, "field after layout");
                        ok = false;
                    }
                    const std::string_view rest = head.substr(6);
                    const size_t at = rest.find(" @offset(");
                    StructField f;
                    std::optional<uint64_t> off;
                    if (at != std::string_view::npos && rest.back() == ')') {
                        off = parse_canon_uint(rest.substr(at + 9, rest.size() - at - 10));
                    }
                    if (at == std::string_view::npos || !off || !split_field(rest.substr(0, at), f.name, f.type_name)) {
                        add("ir.type_syntax", name, std::format("'{}': expected 'field <name>:<type> @offset(<bytes>)'", head));
                        ok = false;
                        continue;
                    }
                    f.offset = size_t(std::min<uint64_t>(*off, kMaxTypeBytes + 1));
                    if (std::any_of(sd.fields.begin(), sd.fields.end(), [&](const StructField& g) { return g.name == f.name; })) {
                        add("ir.type_field_duplicate", name, std::format("field '{}' is declared twice", f.name));
                        ok = false;
                    }
                    sd.fields.push_back(std::move(f));
                } else if (head.starts_with("layout ")) {
                    auto v = parse_layout(head.substr(7), {"size", "align"});
                    if (layout_seen || i + 1 != d.body.size() || !v) {
                        add("ir.type_layout", name, "expected exactly one final 'layout size=<S> align=<A>'");
                        ok = false;
                        continue;
                    }
                    layout_seen = true;
                    sd.size = size_t(std::min<uint64_t>((*v)[0], kMaxTypeBytes + 1));
                    sd.align = size_t(std::min<uint64_t>((*v)[1], kMaxTypeBytes + 1));
                } else {
                    add("ir.type_syntax", name, std::format("'{}': expected 'field ...' or 'layout ...'", head));
                    ok = false;
                }
            }
            if (!layout_seen && ok) add("ir.type_layout", name, "missing 'layout size=<S> align=<A>'");
            if (sd.fields.empty()) add("ir.type_empty", name, "a struct needs at least one field");
            declared.emplace(sd.name, Pending{true, res.registry.structs.size()});
            res.registry.structs.push_back(std::move(sd));
        } else {
            EnumDecl ed;
            ed.name = std::string(name);
            bool tag_seen = false, layout_seen = false;
            for (size_t i = 0; i < d.body.size(); ++i) {
                const std::string_view head = d.body[i].head;
                if (head.starts_with("tag_type ")) {
                    const auto t = parse_scalar(head.substr(9));
                    if (tag_seen || !t || (*t != ScalarTy::U8 && *t != ScalarTy::U16 && *t != ScalarTy::U32)) {
                        add("ir.type_enum_tag", name, "expected exactly one 'tag_type u8|u16|u32'");
                        continue;
                    }
                    tag_seen = true;
                    ed.tag_type = *t;
                } else if (head.starts_with("variant ")) {
                    const std::string_view rest = head.substr(8);
                    const size_t at = rest.rfind(" @tag(");
                    std::optional<uint64_t> tag;
                    if (at != std::string_view::npos && rest.back() == ')') {
                        tag = parse_canon_uint(rest.substr(at + 6, rest.size() - at - 7));
                    }
                    if (at == std::string_view::npos || !tag) {
                        add("ir.type_syntax", name, std::format("'{}': expected 'variant <Name>[(f:T, ...)] @tag(<k>)'", head));
                        continue;
                    }
                    const std::string_view sig = rest.substr(0, at);
                    EnumVariant v;
                    v.tag = *tag;
                    const size_t open = sig.find('(');
                    bool ok = true;
                    if (open == std::string_view::npos) {
                        v.name = std::string(sig);
                    } else {
                        v.name = std::string(sig.substr(0, open));
                        if (sig.back() != ')' || open + 2 > sig.size()) {
                            ok = false;
                        } else {
                            std::string_view list = sig.substr(open + 1, sig.size() - open - 2);
                            if (list.empty()) ok = false;
                            while (ok && !list.empty()) {
                                const size_t comma = list.find(", ");
                                const std::string_view item = list.substr(0, comma);
                                EnumVariantField f;
                                if (!split_field(item, f.name, f.type_name)) {
                                    ok = false;
                                    break;
                                }
                                if (std::any_of(v.fields.begin(), v.fields.end(),
                                                [&](const EnumVariantField& g) { return g.name == f.name; })) {
                                    add("ir.type_field_duplicate", name,
                                        std::format("variant {}: field '{}' is declared twice", v.name, f.name));
                                }
                                v.fields.push_back(std::move(f));
                                list = comma == std::string_view::npos ? std::string_view() : list.substr(comma + 2);
                                if (comma != std::string_view::npos && list.empty()) ok = false;
                            }
                        }
                    }
                    if (!ok || !is_camel_name(v.name)) {
                        add("ir.type_syntax", name, std::format("'{}': malformed variant (CamelCase name, '(f0:T0, f1:T1)' payload)", head));
                        continue;
                    }
                    if (ed.find_variant(v.name)) {
                        add("ir.type_variant_duplicate", name, std::format("variant '{}' is declared twice", v.name));
                        continue;
                    }
                    ed.variants.push_back(std::move(v));
                } else if (head.starts_with("layout ")) {
                    auto v = parse_layout(head.substr(7), {"tag_offset", "payload_offset", "size", "align"});
                    if (layout_seen || i + 1 != d.body.size() || !v) {
                        add("ir.type_layout", name,
                            "expected exactly one final 'layout tag_offset=<to> payload_offset=<po> size=<S> align=<A>'");
                        continue;
                    }
                    layout_seen = true;
                    ed.tag_offset = size_t(std::min<uint64_t>((*v)[0], kMaxTypeBytes + 1));
                    ed.payload_offset = size_t(std::min<uint64_t>((*v)[1], kMaxTypeBytes + 1));
                    ed.size = size_t(std::min<uint64_t>((*v)[2], kMaxTypeBytes + 1));
                    ed.align = size_t(std::min<uint64_t>((*v)[3], kMaxTypeBytes + 1));
                } else {
                    add("ir.type_syntax", name, std::format("'{}': expected 'tag_type', 'variant' or 'layout'", head));
                }
            }
            if (!tag_seen) add("ir.type_enum_tag", name, "missing 'tag_type u8|u16|u32'");
            if (!layout_seen) add("ir.type_layout", name, "missing 'layout tag_offset=.. payload_offset=.. size=.. align=..'");
            if (ed.variants.empty()) add("ir.type_empty", name, "an enum needs at least one variant");
            declared.emplace(ed.name, Pending{false, res.registry.enums.size()});
            res.registry.enums.push_back(std::move(ed));
        }
    }

    // ---- pass 2: resolve field types (declared composite layouts; nested layouts are explicit) ----
    auto field_info = [&](std::string_view t) {
        FieldTypeInfo fi;
        if (auto s = parse_scalar(t)) {
            fi.known = true;
            fi.size = scalar_size(*s);
            fi.align = scalar_align(*s);
        } else if (const StructDecl* sd = res.registry.find_struct(t)) {
            fi.known = fi.composite = true;
            fi.size = sd->size;
            fi.align = sd->align;
        } else if (const EnumDecl* e = res.registry.find_enum(t)) {
            fi.known = fi.composite = true;
            fi.size = e->size;
            fi.align = e->align;
        } else if (const auto at = parse_array_type(t); at && !parse_array_type(at->elem)) {  // Phase 4.3: array<Elem,K>
            if (auto es = parse_scalar(at->elem)) {
                fi.known = true;
                fi.size = scalar_size(*es) * at->len;
                fi.align = scalar_align(*es);
            } else if (const StructDecl* es_d = res.registry.find_struct(at->elem)) {
                fi.known = fi.composite = true;
                fi.size = es_d->size * at->len;
                fi.align = es_d->align;
                fi.elem = at->elem;
            } else if (const EnumDecl* ee_d = res.registry.find_enum(at->elem)) {
                fi.known = fi.composite = true;
                fi.size = ee_d->size * at->len;
                fi.align = ee_d->align;
                fi.elem = at->elem;
            }
        }
        return fi;
    };
    std::map<std::string, std::vector<std::string>> edges;  // composite -> composite field types

    for (StructDecl& sd : res.registry.structs) {
        const std::string_view name = sd.name;
        size_t max_align = 1;
        bool fields_ok = true;
        for (StructField& f : sd.fields) {
            const FieldTypeInfo fi = field_info(f.type_name);
            if (!fi.known) {
                add("ir.type_unknown", name, std::format("field '{}': unknown type '{}' (scalar or declared @type expected)", f.name, f.type_name));
                fields_ok = false;
                continue;
            }
            if (fi.composite) edges[sd.name].push_back(fi.elem.empty() ? f.type_name : fi.elem);
            if (!is_pow2(fi.align) || fi.align > 64) {
                // The nested declaration failed its own layout check (align=0 or not a power
                // of two). Never divide by, or align to, its alignment.
                add("ir.type_align", name, std::format("field '{}': nested type '{}' has invalid align={}", f.name, f.type_name, fi.align));
                fields_ok = false;
                continue;
            }
            f.size = fi.size;
            f.align = fi.align;
            max_align = std::max(max_align, f.align);
        }
        if (!is_pow2(sd.align) || sd.align > 64) {
            add("ir.type_align", name, std::format("align={} must be a power of two in [1, 64]", sd.align));
        } else if (fields_ok && sd.align < max_align) {
            add("ir.type_align", name, std::format("align={} is below the largest field alignment {}", sd.align, max_align));
        }
        if (sd.size == 0 || sd.size > kMaxTypeBytes || (is_pow2(sd.align) && sd.size % sd.align != 0)) {
            add("ir.type_size", name, std::format("size={} must be > 0, <= 2^30 and a multiple of align={}", sd.size, sd.align));
        }
        if (!fields_ok) continue;
        for (const StructField& f : sd.fields) {
            if (f.offset % f.align != 0) {
                add("ir.type_field_misaligned", name,
                    std::format("field '{}' at offset {} is not aligned to {} ({})", f.name, f.offset, f.align, f.type_name));
            }
            if (f.offset > kMaxTypeBytes || f.offset + f.size > sd.size) {
                add("ir.type_field_bounds", name,
                    std::format("field '{}' [{}, {}) exceeds the struct size {}", f.name, f.offset, f.offset + f.size, sd.size));
            }
        }
        std::vector<const StructField*> order;
        for (const StructField& f : sd.fields) order.push_back(&f);
        std::sort(order.begin(), order.end(), [](const StructField* a, const StructField* b) { return a->offset < b->offset; });
        for (size_t i = 1; i < order.size(); ++i) {
            if (order[i - 1]->offset + order[i - 1]->size > order[i]->offset) {
                add("ir.type_field_overlap", name,
                    std::format("fields '{}' [{}, {}) and '{}' [{}, {}) overlap", order[i - 1]->name, order[i - 1]->offset,
                                order[i - 1]->offset + order[i - 1]->size, order[i]->name, order[i]->offset,
                                order[i]->offset + order[i]->size));
            }
        }
    }

    for (EnumDecl& ed : res.registry.enums) {
        const std::string_view name = ed.name;
        const size_t tag_size = scalar_size(ed.tag_type), tag_align = scalar_align(ed.tag_type);
        size_t max_variant_align = 1;
        bool fields_ok = true;
        std::map<uint64_t, std::string> tags;
        const uint64_t tag_max = ed.tag_type == ScalarTy::U8 ? 0xFFull : ed.tag_type == ScalarTy::U16 ? 0xFFFFull : 0xFFFFFFFFull;
        for (EnumVariant& v : ed.variants) {
            if (v.tag > tag_max) {
                add("ir.type_tag_range", name, std::format("variant {}: @tag({}) does not fit {}", v.name, v.tag, scalar_name(ed.tag_type)));
            }
            if (auto [it, fresh] = tags.emplace(v.tag, v.name); !fresh) {
                add("ir.type_tag_duplicate", name, std::format("variants {} and {} share @tag({})", it->second, v.name, v.tag));
            }
            size_t cur = 0;
            v.payload_align = 1;
            for (EnumVariantField& f : v.fields) {
                const FieldTypeInfo fi = field_info(f.type_name);
                if (!fi.known) {
                    add("ir.type_unknown", name,
                        std::format("variant {}: field '{}' has unknown type '{}'", v.name, f.name, f.type_name));
                    fields_ok = false;
                    continue;
                }
                if (fi.composite) edges[ed.name].push_back(fi.elem.empty() ? f.type_name : fi.elem);
                if (!is_pow2(fi.align) || fi.align > 64) {
                    add("ir.type_align", name,
                        std::format("variant {}: field '{}' nested type '{}' has invalid align={}", v.name, f.name, f.type_name, fi.align));
                    fields_ok = false;
                    continue;
                }
                f.size = fi.size;
                f.align = fi.align;
                f.offset = align_up(cur, f.align);
                cur = f.offset + f.size;
                v.payload_align = std::max(v.payload_align, f.align);
            }
            v.payload_size = cur;
            max_variant_align = std::max(max_variant_align, v.payload_align);
        }
        const bool align_ok = is_pow2(ed.align) && ed.align <= 64;
        if (!align_ok) {
            add("ir.type_align", name, std::format("align={} must be a power of two in [1, 64]", ed.align));
        } else if (ed.align < std::max(tag_align, max_variant_align) && fields_ok) {
            add("ir.type_align", name,
                std::format("align={} is below max(alignof(tag)={}, max variant align={})", ed.align, tag_align, max_variant_align));
        }
        if (ed.size == 0 || ed.size > kMaxTypeBytes || (align_ok && ed.size % ed.align != 0)) {
            add("ir.type_size", name, std::format("size={} must be > 0, <= 2^30 and a multiple of align={}", ed.size, ed.align));
        }
        if (ed.tag_offset % tag_align != 0) {
            add("ir.type_tag_misaligned", name, std::format("tag_offset={} is not aligned to {}", ed.tag_offset, tag_align));
        }
        if (ed.tag_offset + tag_size > ed.payload_offset) {
            add("ir.type_tag_overlap", name,
                std::format("tag [{}, {}) overlaps the payload starting at payload_offset={}", ed.tag_offset, ed.tag_offset + tag_size,
                            ed.payload_offset));
        }
        if (ed.tag_offset + tag_size > ed.size) {
            add("ir.type_field_bounds", name, std::format("tag [{}, {}) exceeds the enum size {}", ed.tag_offset, ed.tag_offset + tag_size, ed.size));
        }
        if (!fields_ok) continue;
        if (ed.payload_offset % max_variant_align != 0) {
            add("ir.type_payload_align", name,
                std::format("payload_offset={} is not aligned to the max variant alignment {}", ed.payload_offset, max_variant_align));
        }
        for (const EnumVariant& v : ed.variants) {
            if (ed.payload_offset > kMaxTypeBytes || ed.payload_offset + v.payload_size > ed.size) {
                add("ir.type_payload_bounds", name,
                    std::format("variant {}: payload [{}, {}) exceeds the enum size {}", v.name, ed.payload_offset,
                                ed.payload_offset + v.payload_size, ed.size));
            }
        }
    }

    // ---- pass 3: nested composite definitions must be acyclic ------------------------------
    std::map<std::string, int> color;  // 0 white, 1 grey (on stack), 2 black
    std::vector<std::string> stack;
    auto dfs = [&](auto&& self, const std::string& n) -> void {
        color[n] = 1;
        stack.push_back(n);
        for (const std::string& m : edges[n]) {
            if (color[m] == 1) {
                std::string cyc;
                for (auto it = std::find(stack.begin(), stack.end(), m); it != stack.end(); ++it) cyc += *it + " -> ";
                add("ir.type_cycle", m, std::format("cyclic type definition: {}{}", cyc, m));
            } else if (color[m] == 0) {
                self(self, m);
            }
        }
        stack.pop_back();
        color[n] = 2;
    };
    for (const auto& [n, p] : declared) {
        if (color[n] == 0) dfs(dfs, n);
    }

    res.ok = D.empty();
    return res;
}

}  // namespace jot
