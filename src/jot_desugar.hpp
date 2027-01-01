// jot_desugar.hpp -- v0.4.9 Stage C (L-1 / L-2) Deterministic Surface-to-Canonical Desugaring Pre-Pass
//
// Zero-trust invariant:
//   This pass is strictly an UNTRUSTED surface-syntax normalizer. It runs BEFORE `parse_jots` ONLY when
//   surface sugar tokens are present (existing canonical `.jots` files take a fast-path zero-copy bypass).
//   Every output of `desugar_jots` is 100% canonical L0..L3 `.jots` that must still pass `parse_jots`,
//   `verify_ir`, `JOT-CERT/6`, and `JOT-HYBRID/8` without relaxing a single check.
#pragma once

#include <algorithm>
#include <bit>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace jot::desugar {

namespace detail {

inline bool is_ident_start(char c) {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') || u == '_';
}

inline bool is_ident_char(char c) {
    const unsigned char u = static_cast<unsigned char>(c);
    return is_ident_start(c) || (u >= '0' && u <= '9');
}

inline std::string_view trim_sv(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

inline std::vector<std::string> split_lines_keep(std::string_view src) {
    if (src.size() >= 3 && static_cast<unsigned char>(src[0]) == 0xEFu &&
        static_cast<unsigned char>(src[1]) == 0xBBu && static_cast<unsigned char>(src[2]) == 0xBFu) {
        src.remove_prefix(3);
    }
    std::vector<std::string> out;
    size_t i = 0;
    while (i < src.size()) {
        size_t j = src.find('\n', i);
        if (j == std::string_view::npos) j = src.size();
        size_t end = j;
        if (end > i && src[end - 1] == '\r') --end;
        out.emplace_back(src.substr(i, end - i));
        i = (j < src.size()) ? (j + 1) : j;
    }
    return out;
}

inline int paren_delta_line(std::string_view s) {
    bool in_str = false, esc = false;
    int delta = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') break;
        if (c == '(') ++delta;
        else if (c == ')') --delta;
    }
    return delta;
}

inline bool has_multiline_sig(std::string_view src) {
    size_t i = 0;
    while (i < src.size()) {
        size_t j = src.find('\n', i);
        if (j == std::string_view::npos) j = src.size();
        const std::string_view tr = trim_sv(src.substr(i, j - i));
        if ((tr.starts_with("@axiom ") || tr.starts_with("@fn ")) && paren_delta_line(tr) > 0) {
            return true;
        }
        i = (j < src.size()) ? (j + 1) : j;
    }
    return false;
}

inline std::string strip_line_comment(std::string_view line);

inline void join_multiline_sigs(std::vector<std::string>& lines) {
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string_view tr = trim_sv(lines[i]);
        if (!tr.starts_with("@axiom ") && !tr.starts_with("@fn ")) continue;
        int pd = paren_delta_line(tr);
        if (pd <= 0) continue;
        std::string joined(tr);
        size_t j = i + 1;
        while (j < lines.size() && pd > 0) {
            const std::string clean = strip_line_comment(lines[j]);
            const std::string_view ct = trim_sv(clean);
            if (!ct.empty()) {
                const bool no_sp_before = (!joined.empty() && joined.back() == '(') ||
                                          ct.front() == ')' || ct.front() == ',';
                if (!no_sp_before && !joined.empty()) joined.push_back(' ');
                joined.append(ct);
                pd += paren_delta_line(ct);
            }
            lines[j].clear();
            ++j;
        }
        // If return type / opening brace spilled onto the immediately following line, join it too.
        if (pd == 0 && joined.find('{') == std::string::npos && j < lines.size()) {
            const std::string clean = strip_line_comment(lines[j]);
            const std::string_view ct = trim_sv(clean);
            if (ct.starts_with("->") || ct == "{") {
                joined.push_back(' ');
                joined.append(ct);
                lines[j].clear();
                ++j;
            }
        }
        lines[i] = std::move(joined);
        i = j - 1;
    }
}

inline std::string join_lines(const std::vector<std::string>& lines) {
    std::string out;
    size_t total = 0;
    for (const auto& l : lines) total += l.size() + 1;
    out.reserve(total);
    for (size_t i = 0; i < lines.size(); ++i) {
        out += lines[i];
        out.push_back('\n');
    }
    return out;
}

inline size_t valid_utf8_seq_len(std::string_view s, size_t i) noexcept {
    if (i >= s.size()) return 0;
    const unsigned char b0 = static_cast<unsigned char>(s[i]);
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (i + 1 < s.size()) {
            const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            if ((b1 & 0xC0u) == 0x80u) return 2;
        }
        return 0;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (i + 2 < s.size()) {
            const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return 0;
            if (b0 == 0xE0u && b1 < 0xA0u) return 0;  // overlong
            if (b0 == 0xEDu && b1 >= 0xA0u) return 0; // UTF-16 surrogate
            return 3;
        }
        return 0;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (i + 3 < s.size()) {
            const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            const unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
            if (b0 == 0xF0u && b1 < 0x90u) return 0;  // overlong
            if (b0 == 0xF4u && b1 >= 0x90u) return 0; // > U+10FFFF
            return 4;
        }
        return 0;
    }
    return 0;
}

inline std::string escape_utf8_in_strings(std::string_view line) {
    bool has_hi = false;
    for (size_t i = 0; i < line.size(); ++i) {
        if (valid_utf8_seq_len(line, i) >= 2) { has_hi = true; break; }
    }
    if (!has_hi) return std::string(line);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(line.size() + 16);
    bool in_str = false;
    bool esc = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        const unsigned char u = static_cast<unsigned char>(c);
        if (in_str) {
            if (esc) {
                out.push_back(c);
                esc = false;
            } else if (c == '\\') {
                out.push_back(c);
                esc = true;
            } else if (c == '"') {
                out.push_back(c);
                in_str = false;
            } else if (u >= 0x80u) {
                const size_t n = valid_utf8_seq_len(line, i);
                if (n >= 2) {
                    for (size_t k = 0; k < n; ++k) {
                        const unsigned char bk = static_cast<unsigned char>(line[i + k]);
                        out.push_back('\\');
                        out.push_back('x');
                        out.push_back(kHex[(bk >> 4) & 0xFu]);
                        out.push_back(kHex[bk & 0xFu]);
                    }
                    i += n - 1;
                } else {
                    out.push_back(c);
                }
            } else {
                out.push_back(c);
            }
        } else {
            if (c == '"') in_str = true;
            out.push_back(c);
        }
    }
    return out;
}

inline std::string strip_line_comment(std::string_view line) {
    bool in_str = false;
    bool esc = false;
    for (size_t i = 0; i + 1 < line.size(); ++i) {
        const char c = line[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else {
            if (c == '"') in_str = true;
            else if (c == '/' && line[i + 1] == '/') {
                size_t end = i;
                while (end > 0 && (line[end - 1] == ' ' || line[end - 1] == '\t')) --end;
                return std::string(line.substr(0, end));
            }
        }
    }
    return std::string(line);
}

inline std::string bytes_to_hex(const uint8_t* p, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        out.push_back(kHex[(p[i] >> 4) & 0xFu]);
        out.push_back(kHex[p[i] & 0xFu]);
    }
    return out;
}

inline bool parse_u64_token(std::string_view sv, uint64_t& out) {
    sv = trim_sv(sv);
    if (sv.empty() || sv.front() == '-') return false;
    std::string tmp(sv);
    char* endp = nullptr;
    if (tmp.size() > 2 && tmp[0] == '0' && (tmp[1] == 'x' || tmp[1] == 'X')) {
        unsigned long long v = std::strtoull(tmp.c_str(), &endp, 16);
        if (endp == nullptr || *endp != '\0') return false;
        out = static_cast<uint64_t>(v);
        return true;
    }
    unsigned long long v = std::strtoull(tmp.c_str(), &endp, 10);
    if (endp == nullptr || *endp != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline bool parse_i64_token(std::string_view sv, int64_t& out) {
    sv = trim_sv(sv);
    if (sv.empty()) return false;
    std::string tmp(sv);
    char* endp = nullptr;
    if (tmp.size() > 2 && tmp[0] == '0' && (tmp[1] == 'x' || tmp[1] == 'X')) {
        unsigned long long v = std::strtoull(tmp.c_str(), &endp, 16);
        if (endp == nullptr || *endp != '\0') return false;
        out = static_cast<int64_t>(v);
        return true;
    }
    long long v = std::strtoll(tmp.c_str(), &endp, 10);
    if (endp == nullptr || *endp != '\0') return false;
    out = static_cast<int64_t>(v);
    return true;
}

inline std::string substitute_idents(std::string_view line,
                                     const std::unordered_map<std::string, std::string>& scalars,
                                     const std::unordered_map<std::string, std::string>& dotted) {
    if (scalars.empty() && dotted.empty()) return std::string(line);
    std::string out;
    out.reserve(line.size() + 16);
    bool in_str = false;
    bool esc = false;
    size_t i = 0;
    while (i < line.size()) {
        const char c = line[i];
        if (in_str) {
            out.push_back(c);
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            ++i;
            continue;
        }
        if (c == '"') {
            in_str = true;
            out.push_back(c);
            ++i;
            continue;
        }
        if (is_ident_start(c)) {
            const char prev = (i > 0) ? line[i - 1] : '\0';
            size_t j = i + 1;
            while (j < line.size() && is_ident_char(line[j])) ++j;
            const std::string_view id1 = line.substr(i, j - i);
            if (prev != '@' && prev != '%' && prev != '.' && j < line.size() && line[j] == '.' && j + 1 < line.size() &&
                is_ident_start(line[j + 1])) {
                size_t k = j + 2;
                while (k < line.size() && is_ident_char(line[k])) ++k;
                const std::string key(line.substr(i, k - i));
                if (auto it = dotted.find(key); it != dotted.end()) {
                    out += it->second;
                    i = k;
                    continue;
                }
            }
            if (prev != '@' && prev != '%' && prev != '.') {
                const std::string key(id1);
                if (auto it = scalars.find(key); it != scalars.end()) {
                    out += it->second;
                    i = j;
                    continue;
                }
            }
            out.append(id1);
            i = j;
            continue;
        }
        out.push_back(c);
        ++i;
    }
    return out;
}

// Recursive-descent infix expression parser for `%res:T = eval(<expr>)`
struct EvalParser {
    std::string_view s;
    size_t pos = 0;
    std::string ty;
    bool is_fp = false;
    std::string indent;
    uint32_t& tmp_id;
    std::vector<std::string>& emitted;
    bool ok = true;

    void skip_ws() {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) ++pos;
    }

    bool consume(std::string_view tok) {
        skip_ws();
        if (s.substr(pos).starts_with(tok)) {
            pos += tok.size();
            return true;
        }
        return false;
    }

    std::string next_tmp() {
        return std::format("%__ev{}", tmp_id++);
    }

    bool is_num_lit(std::string_view a) const {
        if (a.empty()) return false;
        size_t i = 0;
        if (a[0] == '-' && a.size() > 1) i = 1;
        return std::isdigit(static_cast<unsigned char>(a[i])) != 0;
    }

    std::string ensure_fp_atom(const std::string& a) {
        if (!is_fp || !is_num_lit(a)) return a;
        std::string lit = a;
        const size_t epos = lit.find_first_of("eE");
        if (lit.find('.') == std::string::npos) {
            if (epos != std::string::npos) lit.insert(epos, ".0");
            else lit += ".0";
        }
        const std::string t = next_tmp();
        emitted.push_back(std::format("{}{}:{} = const.{}({})", indent, t, ty, ty, lit));
        return t;
    }

    std::string emit_bin(std::string_view op, const std::string& lhs, const std::string& rhs) {
        const std::string t = next_tmp();
        if (is_fp) {
            const std::string a = ensure_fp_atom(lhs);
            const std::string b = ensure_fp_atom(rhs);
            const char* jop = (op == "+") ? "fadd" : (op == "-") ? "fsub" : (op == "*") ? "fmul" : "fdiv";
            emitted.push_back(std::format("{}{}:{} = {}({}, {})", indent, t, ty, jop, a, b));
            return t;
        }
        const bool is_signed = (ty == "i64" || ty == "i32" || ty == "i16" || ty == "i8");
        if (op == "/") {
            emitted.push_back(std::format("{}{}:{} = {}({}, {}, 0)", indent, t, ty, is_signed ? "sdiv.checked" : "udiv.checked", lhs, rhs));
            return t;
        }
        if (op == "%") {
            emitted.push_back(std::format("{}{}:{} = {}({}, {}, 0)", indent, t, ty, is_signed ? "srem.checked" : "urem.checked", lhs, rhs));
            return t;
        }
        const char* jop = "iadd";
        if (op == "+") jop = "iadd";
        else if (op == "-") jop = "isub";
        else if (op == "*") jop = "imul";
        else if (op == "&") jop = "bit.and";
        else if (op == "|") jop = "bit.or";
        else if (op == "^") jop = "bit.xor";
        else if (op == "<<") jop = "bit.shl";
        else if (op == ">>") jop = "bit.shr";
        else { ok = false; return {}; }
        emitted.push_back(std::format("{}{}:{} = {}({}, {})", indent, t, ty, jop, lhs, rhs));
        return t;
    }

    std::string parse_expr() { return parse_bitor(); }

    std::string parse_bitor() {
        std::string v = parse_bitxor();
        while (ok) {
            skip_ws();
            if (pos < s.size() && s[pos] == '|' && (pos + 1 >= s.size() || s[pos + 1] != '|')) {
                ++pos;
                v = emit_bin("|", v, parse_bitxor());
            } else break;
        }
        return v;
    }

    std::string parse_bitxor() {
        std::string v = parse_bitand();
        while (ok && consume("^")) v = emit_bin("^", v, parse_bitand());
        return v;
    }

    std::string parse_bitand() {
        std::string v = parse_shift();
        while (ok) {
            skip_ws();
            if (pos < s.size() && s[pos] == '&' && (pos + 1 >= s.size() || s[pos + 1] != '&')) {
                ++pos;
                v = emit_bin("&", v, parse_shift());
            } else break;
        }
        return v;
    }

    std::string parse_shift() {
        std::string v = parse_add();
        while (ok) {
            if (consume("<<")) v = emit_bin("<<", v, parse_add());
            else if (consume(">>")) v = emit_bin(">>", v, parse_add());
            else break;
        }
        return v;
    }

    std::string parse_add() {
        std::string v = parse_mul();
        while (ok) {
            if (consume("+")) v = emit_bin("+", v, parse_mul());
            else if (consume("-")) v = emit_bin("-", v, parse_mul());
            else break;
        }
        return v;
    }

    std::string parse_mul() {
        std::string v = parse_unary();
        while (ok) {
            if (consume("*")) v = emit_bin("*", v, parse_unary());
            else if (consume("/")) v = emit_bin("/", v, parse_unary());
            else if (consume("%")) {
                if (is_fp) { ok = false; break; }
                v = emit_bin("%", v, parse_unary());
            } else break;
        }
        return v;
    }

    std::string parse_unary() {
        skip_ws();
        if (consume("-")) {
            const std::string sub = parse_unary();
            if (!ok) return {};
            if (is_num_lit(sub) && !sub.starts_with('-')) return "-" + sub;
            return emit_bin("-", is_fp ? "0.0" : "0", sub);
        }
        return parse_primary();
    }

    std::string parse_primary() {
        skip_ws();
        if (pos >= s.size()) {
            ok = false;
            return {};
        }
        if (consume("(")) {
            std::string inner = parse_expr();
            if (!consume(")")) ok = false;
            return inner;
        }
        const size_t start = pos;
        if (s[pos] == '%') {
            ++pos;
            while (pos < s.size() && is_ident_char(s[pos])) ++pos;
            if (pos == start + 1) { ok = false; return {}; }
            return std::string(s.substr(start, pos - start));
        }
        if (is_ident_start(s[pos])) {
            ++pos;
            while (pos < s.size() && is_ident_char(s[pos])) ++pos;
            return std::string(s.substr(start, pos - start));
        }
        if (std::isdigit(static_cast<unsigned char>(s[pos]))) {
            ++pos;
            while (pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[pos])) || s[pos] == '.' || s[pos] == 'x' ||
                                      s[pos] == 'X' || (s[pos] >= 'a' && s[pos] <= 'f') || (s[pos] >= 'A' && s[pos] <= 'F'))) {
                if ((s[pos] == 'e' || s[pos] == 'E') && pos + 1 < s.size() && (s[pos + 1] == '+' || s[pos + 1] == '-')) {
                    pos += 2;
                    continue;
                }
                ++pos;
            }
            return std::string(s.substr(start, pos - start));
        }
        ok = false;
        return {};
    }
};

// Rename ALL locally defined `%ssa` names in duplicated multi-value wave.case arms (arm index > 0):
// covers `%x:T = ...`, `wave.for %iv = ...`, `iter(%a = ..., %b = ...)`, and `-> (%r0, %r1:T, ...)`
inline std::vector<std::string> rename_case_arm_ssa(const std::vector<std::string>& body, uint32_t arm_idx) {
    if (arm_idx == 0) return body;
    std::unordered_set<std::string> defs;
    for (const auto& line : body) {
        bool in_str = false, esc = false;
        const size_t arrow = line.find("->");
        size_t arrow_lp = std::string::npos, arrow_rp = std::string::npos;
        if (arrow != std::string::npos) {
            arrow_lp = line.find('(', arrow + 2);
            if (arrow_lp != std::string::npos) arrow_rp = line.find(')', arrow_lp + 1);
        }
        for (size_t i = 0; i < line.size(); ) {
            const char c = line[i];
            if (in_str) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_str = false;
                ++i;
                continue;
            }
            if (c == '"') { in_str = true; ++i; continue; }
            if (c == '%') {
                size_t j = i + 1;
                while (j < line.size() && is_ident_char(line[j])) ++j;
                if (j > i + 1) {
                    const std::string tok = line.substr(i, j - i);
                    bool is_def = (j < line.size() && line[j] == ':');
                    if (!is_def) {
                        size_t k = j;
                        while (k < line.size() && (line[k] == ' ' || line[k] == '\t')) ++k;
                        if (k < line.size() && line[k] == '=') is_def = true;
                    }
                    if (!is_def && arrow_lp != std::string::npos && arrow_rp != std::string::npos &&
                        i > arrow_lp && j <= arrow_rp) {
                        is_def = true;
                    }
                    if (is_def) defs.emplace(tok);
                }
                i = j;
                continue;
            }
            ++i;
        }
    }
    if (defs.empty()) return body;
    const std::string suffix = std::format("__c{}", arm_idx);
    std::vector<std::string> out;
    out.reserve(body.size());
    for (const auto& line : body) {
        std::string nl;
        nl.reserve(line.size() + 16);
        bool in_str = false, esc = false;
        size_t i = 0;
        while (i < line.size()) {
            const char c = line[i];
            if (in_str) {
                nl.push_back(c);
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_str = false;
                ++i;
                continue;
            }
            if (c == '"') {
                in_str = true;
                nl.push_back(c);
                ++i;
                continue;
            }
            if (c == '%') {
                size_t j = i + 1;
                while (j < line.size() && is_ident_char(line[j])) ++j;
                const std::string tok = line.substr(i, j - i);
                if (defs.contains(tok)) nl += tok + suffix;
                else nl += tok;
                i = j;
                continue;
            }
            nl.push_back(c);
            ++i;
        }
        out.push_back(std::move(nl));
    }
    return out;
}

inline uint64_t type_elem_bytes(std::string_view ty) {
    if (ty == "u8" || ty == "i8" || ty == "bool") return 1;
    if (ty == "u16" || ty == "i16") return 2;
    if (ty == "u32" || ty == "i32" || ty == "f32") return 4;
    if (ty == "u64" || ty == "i64" || ty == "f64") return 8;
    return 8;
}

inline void resolve_auto_stack_bounds(std::vector<std::string>& lines,
                                      const std::unordered_map<std::string, uint64_t>* ext_bounds = nullptr) {
    struct FnInfo {
        std::string name;
        size_t start_line = 0;
        size_t end_line = 0;
        uint64_t local_bytes = 0;
        uint64_t explicit_bound = 0;
        uint64_t stmt_count = 0;
        std::vector<std::string> callees;
    };
    std::vector<FnInfo> fns;
    std::unordered_map<std::string, size_t> fn_idx;

    for (size_t i = 0; i < lines.size(); ++i) {
        const auto tr = trim_sv(lines[i]);
        if (!tr.starts_with("@fn ")) continue;
        size_t p = 4;
        while (p < tr.size() && (tr[p] == ' ' || tr[p] == '\t')) ++p;
        const size_t ns = p;
        while (p < tr.size() && is_ident_char(tr[p])) ++p;
        if (p == ns) continue;
        FnInfo fi;
        fi.name = std::string(tr.substr(ns, p - ns));
        fi.start_line = i;
        int depth = 0;
        size_t j = i;
        for (; j < lines.size(); ++j) {
            const auto& l = lines[j];
            bool in_str = false, esc = false;
            for (char c : l) {
                if (in_str) {
                    if (esc) esc = false;
                    else if (c == '\\') esc = true;
                    else if (c == '"') in_str = false;
                } else {
                    if (c == '"') in_str = true;
                    else if (c == '{') ++depth;
                    else if (c == '}') --depth;
                }
            }
            if (j > i) {
                const auto lt = trim_sv(l);
                if (!lt.empty() && lt != "}") ++fi.stmt_count;
                if (auto lb = lt.find("local.buf<"); lb != std::string_view::npos) {
                    const size_t gt = lt.find('>', lb + 10);
                    const size_t cm = lt.find(',', lb + 10);
                    if (gt != std::string_view::npos && cm != std::string_view::npos && cm < gt) {
                        const auto ety = trim_sv(lt.substr(lb + 10, cm - (lb + 10)));
                        const auto cnt_sv = trim_sv(lt.substr(cm + 1, gt - (cm + 1)));
                        int64_t cnt = 0;
                        if (parse_i64_token(cnt_sv, cnt) && cnt > 0) {
                            const uint64_t raw = static_cast<uint64_t>(cnt) * type_elem_bytes(ety);
                            fi.local_bytes += (raw + 15u) & ~uint64_t(15u);
                        }
                    }
                }
                if (auto sb = lt.find("proof.stack_bound("); sb != std::string_view::npos) {
                    const size_t rp = lt.find(')', sb + 18);
                    if (rp != std::string_view::npos) {
                        uint64_t eb = 0;
                        if (parse_u64_token(lt.substr(sb + 18, rp - (sb + 18)), eb) && eb > 0) {
                            fi.explicit_bound = std::max(fi.explicit_bound, eb);
                        }
                    }
                }
                if (auto cd = lt.find("call.direct("); cd != std::string_view::npos) {
                    size_t cs = cd + 12;
                    while (cs < lt.size() && (lt[cs] == ' ' || lt[cs] == '\t')) ++cs;
                    size_t ce = cs;
                    while (ce < lt.size() && is_ident_char(lt[ce])) ++ce;
                    if (ce > cs) fi.callees.emplace_back(lt.substr(cs, ce - cs));
                }
            }
            if (depth <= 0 && j >= i && l.find('}') != std::string::npos) {
                fi.end_line = j;
                break;
            }
        }
        fn_idx[fi.name] = fns.size();
        fns.push_back(std::move(fi));
        i = fns.back().end_line;
    }

    std::vector<uint64_t> total(fns.size(), 256);
    for (size_t i = 0; i < fns.size(); ++i) {
        const uint64_t spill = std::min<uint64_t>(4096, 256 + fns[i].stmt_count * 16);
        const uint64_t base = fns[i].local_bytes + spill;
        total[i] = std::max(fns[i].explicit_bound, std::clamp<uint64_t>((base + 63u) & ~uint64_t(63u), 256, 65536));
    }
    for (size_t iter = 0; iter < fns.size() + 1; ++iter) {
        bool changed = false;
        for (size_t i = 0; i < fns.size(); ++i) {
            uint64_t max_cal = 0;
            for (const auto& cal : fns[i].callees) {
                if (auto it = fn_idx.find(cal); it != fn_idx.end()) {
                    max_cal = std::max(max_cal, total[it->second]);
                } else if (ext_bounds) {
                    if (auto eit = ext_bounds->find(cal); eit != ext_bounds->end()) {
                        max_cal = std::max(max_cal, eit->second);
                    } else {
                        max_cal = std::max<uint64_t>(max_cal, 1024);
                    }
                } else {
                    max_cal = std::max<uint64_t>(max_cal, 1024);
                }
            }
            const uint64_t spill = std::min<uint64_t>(4096, 256 + fns[i].stmt_count * 16);
            const uint64_t need = std::clamp<uint64_t>(((fns[i].local_bytes + spill + max_cal) + 63u) & ~uint64_t(63u), 256, 65536);
            if (need > total[i]) {
                total[i] = need;
                changed = true;
            }
        }
        if (!changed) break;
    }

    for (size_t i = 0; i < fns.size(); ++i) {
        for (size_t ln = fns[i].start_line; ln <= fns[i].end_line && ln < lines.size(); ++ln) {
            const size_t pos = lines[ln].find("proof.stack_bound(auto)");
            if (pos != std::string::npos) {
                lines[ln].replace(pos, 23, std::format("proof.stack_bound({})", total[i]));
            }
        }
    }
}

}  // namespace detail

inline bool needs_desugar(std::string_view src) {
    if (src.size() >= 3 && static_cast<unsigned char>(src[0]) == 0xEFu &&
        static_cast<unsigned char>(src[1]) == 0xBBu && static_cast<unsigned char>(src[2]) == 0xBFu) return true;
    if (src.find("//") != std::string_view::npos) return true;
    if (src.find("@const u") != std::string_view::npos) return true;
    if (src.find("@const i") != std::string_view::npos) return true;
    if (src.find("@const f") != std::string_view::npos) return true;
    if (src.find("@layout ") != std::string_view::npos) return true;
    if (src.find("@enum ") != std::string_view::npos) return true;
    if (src.find("@slice ") != std::string_view::npos) return true;
    if (src.find("eval(") != std::string_view::npos) return true;
    if (src.find("proof.stack_bound(auto)") != std::string_view::npos) return true;
    if (src.find("cast.f64_to_u32_trunc(") != std::string_view::npos) return true;
    if (src.find("const.load<f32>(") != std::string_view::npos) return true;
    if (src.find("const.load<f64>(") != std::string_view::npos) return true;
    if (src.find("wave.drop(") != std::string_view::npos) return true;
    if (src.find("_:") != std::string_view::npos) return true;
    if (detail::has_multiline_sig(src)) return true;
    // Check for multi-value wave.case (comma or '|' before '{') or direct-param wave.switch (non-% inside parens)
    size_t p = 0;
    while ((p = src.find("wave.case ", p)) != std::string_view::npos) {
        const size_t nl = src.find('\n', p);
        const size_t br = src.find('{', p);
        const size_t cm = src.find(',', p);
        const size_t pp = src.find('|', p);
        const size_t sep = std::min(cm, pp);
        if (sep != std::string_view::npos && sep < br && (nl == std::string_view::npos || sep < nl)) return true;
        p += 10;
    }
    p = 0;
    while ((p = src.find("wave.switch (", p)) != std::string_view::npos) {
        size_t q = p + 13;
        while (q < src.size() && (src[q] == ' ' || src[q] == '\t')) ++q;
        if (q < src.size() && src[q] != '%') return true;
        p += 13;
    }
    if (src.find("utf8(\"") != std::string_view::npos) {
        for (size_t i = 0; i < src.size(); ++i) {
            if (detail::valid_utf8_seq_len(src, i) >= 2) return true;
        }
    }
    return false;
}

struct SugarDecls {
    std::unordered_map<std::string, std::string> scalars;
    std::unordered_map<std::string, std::string> dotted;
    std::unordered_map<std::string, uint64_t> fn_stack_bounds;
    bool empty() const { return scalars.empty() && dotted.empty() && fn_stack_bounds.empty(); }
};

inline void collect_sugar_decls(std::string_view src, SugarDecls& out) {
    using namespace detail;
    std::vector<std::string> lines = split_lines_keep(src);
    join_multiline_sigs(lines);
    {
        // Always collect imported @fn proof.stack_bound(N) for transitive proof.stack_bound(auto) resolution.
        std::string cur_fn;
        for (const std::string& raw_line : lines) {
            const std::string_view tr = trim_sv(raw_line);
            if (tr.starts_with("@fn ")) {
                const size_t lp = tr.find('(', 4);
                cur_fn = (lp != std::string_view::npos) ? std::string(trim_sv(tr.substr(4, lp - 4))) : std::string();
            } else if (!cur_fn.empty() && tr.starts_with("proof.stack_bound(")) {
                const size_t rp = tr.find(')', 18);
                uint64_t sb = 0;
                if (rp != std::string_view::npos && parse_u64_token(tr.substr(18, rp - 18), sb) && sb > 0) {
                    out.fn_stack_bounds[cur_fn] = std::max(out.fn_stack_bounds[cur_fn], sb);
                }
                cur_fn.clear();
            }
        }
    }
    if (!needs_desugar(src)) return;
    for (std::string& line : lines) {
        line = strip_line_comment(line);
        const std::string_view tr = trim_sv(line);
        if (tr.starts_with("@const u64 ") || tr.starts_with("@const u32 ")) {
            const size_t eq = tr.find('=');
            if (eq != std::string_view::npos) {
                const auto name = trim_sv(tr.substr(11, eq - 11));
                const auto rhs = substitute_idents(trim_sv(tr.substr(eq + 1)), out.scalars, out.dotted);
                uint64_t uval = 0;
                if (!name.empty() && parse_u64_token(rhs, uval)) {
                    out.scalars[std::string(name)] = std::to_string(uval);
                }
            }
        } else if (tr.starts_with("@const i64 ") || tr.starts_with("@const i32 ")) {
            const size_t eq = tr.find('=');
            if (eq != std::string_view::npos) {
                const auto name = trim_sv(tr.substr(11, eq - 11));
                const auto rhs = substitute_idents(trim_sv(tr.substr(eq + 1)), out.scalars, out.dotted);
                int64_t val = 0;
                if (!name.empty() && parse_i64_token(rhs, val)) {
                    out.scalars[std::string(name)] = std::to_string(val);
                }
            }
        } else if (tr.starts_with("@layout ")) {
            const size_t lb = tr.find('{'), rb = tr.rfind('}');
            if (lb != std::string_view::npos && rb != std::string_view::npos && rb > lb) {
                const auto lname = trim_sv(tr.substr(8, lb - 8));
                const auto body = tr.substr(lb + 1, rb - lb - 1);
                int64_t max_off = -1;
                bool has_size = false;
                size_t cur = 0;
                while (cur <= body.size()) {
                    size_t cm = body.find(',', cur);
                    if (cm == std::string_view::npos) cm = body.size();
                    const auto item = trim_sv(body.substr(cur, cm - cur));
                    if (!item.empty()) {
                        const size_t col = item.find(':');
                        if (col != std::string_view::npos) {
                            const auto fname = trim_sv(item.substr(0, col));
                            const auto oval = substitute_idents(trim_sv(item.substr(col + 1)), out.scalars, out.dotted);
                            int64_t off = 0;
                            if (!fname.empty() && parse_i64_token(oval, off)) {
                                out.dotted[std::string(lname) + "." + std::string(fname)] = std::to_string(off);
                                if (fname == "SIZE") has_size = true;
                                if (off > max_off) max_off = off;
                            }
                        }
                    }
                    cur = cm + 1;
                }
                if (!has_size && max_off >= 0) out.dotted[std::string(lname) + ".SIZE"] = std::to_string(max_off + 8);
            }
        } else if (tr.starts_with("@enum ")) {
            const size_t lb = tr.find('{'), rb = tr.rfind('}');
            if (lb != std::string_view::npos && rb != std::string_view::npos && rb > lb) {
                const auto ename = trim_sv(tr.substr(6, lb - 6));
                const auto body = tr.substr(lb + 1, rb - lb - 1);
                int64_t next_v = 0;
                size_t cur = 0;
                while (cur <= body.size()) {
                    size_t cm = body.find(',', cur);
                    if (cm == std::string_view::npos) cm = body.size();
                    const auto item = trim_sv(body.substr(cur, cm - cur));
                    if (!item.empty()) {
                        const size_t eq = item.find('=');
                        std::string_view vname = item;
                        if (eq != std::string_view::npos) {
                            vname = trim_sv(item.substr(0, eq));
                            int64_t explicit_v = 0;
                            if (parse_i64_token(item.substr(eq + 1), explicit_v)) next_v = explicit_v;
                        }
                        if (!vname.empty()) {
                            out.dotted[std::string(ename) + "." + std::string(vname)] = std::to_string(next_v);
                            ++next_v;
                        }
                    }
                    cur = cm + 1;
                }
            }
        } else if (tr.starts_with("@slice ")) {
            const size_t eq = tr.find('='), lb = tr.find('['), rb = tr.rfind(']');
            if (eq != std::string_view::npos && lb != std::string_view::npos && rb != std::string_view::npos && eq < lb && lb < rb) {
                const auto sname = trim_sv(tr.substr(7, eq - 7));
                const auto inner = tr.substr(lb + 1, rb - lb - 1);
                const size_t cm = inner.find(',');
                if (cm != std::string_view::npos) {
                    int64_t base_v = 0, len_v = 0;
                    const std::string b_sub = substitute_idents(trim_sv(inner.substr(0, cm)), out.scalars, out.dotted);
                    const std::string l_sub = substitute_idents(trim_sv(inner.substr(cm + 1)), out.scalars, out.dotted);
                    if (parse_i64_token(b_sub, base_v) && parse_i64_token(l_sub, len_v) && base_v >= 0 && len_v >= 0) {
                        out.dotted[std::string(sname) + ".BASE"] = std::to_string(base_v);
                        out.dotted[std::string(sname) + ".LEN"] = std::to_string(len_v);
                        out.dotted[std::string(sname) + ".END"] = std::to_string(base_v + len_v);
                    }
                }
            }
        }
    }
}

inline std::string desugar_jots_with_decls(std::string_view src, const SugarDecls& inherited) {
    using namespace detail;
    if (!needs_desugar(src) && inherited.empty()) return std::string(src);

    std::vector<std::string> lines = split_lines_keep(src);
    join_multiline_sigs(lines);
    std::unordered_map<std::string, std::string> scalars = inherited.scalars;
    std::unordered_map<std::string, std::string> dotted = inherited.dotted;

    // Pass 1 & 2: strip // comments, escape raw non-ASCII UTF-8 inside "...", collect @const/@layout/@enum/@slice
    for (std::string& line : lines) {
        line = escape_utf8_in_strings(strip_line_comment(line));
        const std::string_view tr = trim_sv(line);
        if (tr.starts_with("@const u64 ") || tr.starts_with("@const u32 ")) {
            const size_t eq = tr.find('=');
            if (eq != std::string_view::npos) {
                const auto name = trim_sv(tr.substr(11, eq - 11));
                const auto rhs = substitute_idents(trim_sv(tr.substr(eq + 1)), scalars, dotted);
                uint64_t uval = 0;
                if (!name.empty() && parse_u64_token(rhs, uval)) {
                    scalars[std::string(name)] = std::to_string(uval);
                    line.clear();
                    continue;
                }
            }
        }
        if (tr.starts_with("@const i64 ") || tr.starts_with("@const i32 ")) {
            const size_t eq = tr.find('=');
            if (eq != std::string_view::npos) {
                const auto name = trim_sv(tr.substr(11, eq - 11));
                const auto rhs = substitute_idents(trim_sv(tr.substr(eq + 1)), scalars, dotted);
                int64_t val = 0;
                if (!name.empty() && parse_i64_token(rhs, val)) {
                    scalars[std::string(name)] = std::to_string(val);
                    line.clear();
                    continue;
                }
            }
        }
        if (tr.starts_with("@layout ")) {
            const size_t lb = tr.find('{');
            const size_t rb = tr.rfind('}');
            if (lb != std::string_view::npos && rb != std::string_view::npos && rb > lb) {
                const auto lname = trim_sv(tr.substr(8, lb - 8));
                const auto body = tr.substr(lb + 1, rb - lb - 1);
                int64_t max_off = -1;
                bool has_size = false;
                size_t cur = 0;
                while (cur <= body.size()) {
                    size_t cm = body.find(',', cur);
                    if (cm == std::string_view::npos) cm = body.size();
                    const auto item = trim_sv(body.substr(cur, cm - cur));
                    if (!item.empty()) {
                        const size_t col = item.find(':');
                        if (col != std::string_view::npos) {
                            const auto fname = trim_sv(item.substr(0, col));
                            const auto oval = trim_sv(item.substr(col + 1));
                            int64_t off = 0;
                            if (!fname.empty() && parse_i64_token(oval, off)) {
                                dotted[std::string(lname) + "." + std::string(fname)] = std::to_string(off);
                                if (fname == "SIZE") has_size = true;
                                if (off > max_off) max_off = off;
                            }
                        }
                    }
                    if (cm == body.size()) break;
                    cur = cm + 1;
                }
                if (!has_size && max_off >= 0) {
                    dotted[std::string(lname) + ".SIZE"] = std::to_string(max_off + 8);
                }
                line.clear();
                continue;
            }
        }
        if (tr.starts_with("@enum ")) {
            const size_t lb = tr.find('{');
            const size_t rb = tr.rfind('}');
            if (lb != std::string_view::npos && rb != std::string_view::npos && rb > lb) {
                const auto ename = trim_sv(tr.substr(6, lb - 6));
                const auto body = tr.substr(lb + 1, rb - lb - 1);
                int64_t next_v = 0;
                size_t cur = 0;
                while (cur <= body.size()) {
                    size_t cm = body.find(',', cur);
                    if (cm == std::string_view::npos) cm = body.size();
                    const auto item = trim_sv(body.substr(cur, cm - cur));
                    if (!item.empty()) {
                        const size_t eq = item.find('=');
                        std::string_view vname = item;
                        if (eq != std::string_view::npos) {
                            vname = trim_sv(item.substr(0, eq));
                            int64_t explicit_v = 0;
                            if (parse_i64_token(item.substr(eq + 1), explicit_v)) next_v = explicit_v;
                        }
                        if (!vname.empty()) {
                            dotted[std::string(ename) + "." + std::string(vname)] = std::to_string(next_v);
                            ++next_v;
                        }
                    }
                    if (cm == body.size()) break;
                    cur = cm + 1;
                }
                line.clear();
                continue;
            }
        }
        if (tr.starts_with("@slice ")) {
            // @slice Name = Region[base, len]
            const size_t eq = tr.find('=');
            const size_t lb = tr.find('[');
            const size_t rb = tr.rfind(']');
            if (eq != std::string_view::npos && lb != std::string_view::npos && rb != std::string_view::npos && eq < lb && lb < rb) {
                const auto sname = trim_sv(tr.substr(7, eq - 7));
                const auto inner = tr.substr(lb + 1, rb - lb - 1);
                const size_t cm = inner.find(',');
                if (cm != std::string_view::npos) {
                    int64_t base_v = 0, len_v = 0;
                    const std::string b_sub = substitute_idents(trim_sv(inner.substr(0, cm)), scalars, dotted);
                    const std::string l_sub = substitute_idents(trim_sv(inner.substr(cm + 1)), scalars, dotted);
                    if (parse_i64_token(b_sub, base_v) && parse_i64_token(l_sub, len_v) && base_v >= 0 && len_v >= 0) {
                        dotted[std::string(sname) + ".BASE"] = std::to_string(base_v);
                        dotted[std::string(sname) + ".LEN"] = std::to_string(len_v);
                        dotted[std::string(sname) + ".END"] = std::to_string(base_v + len_v);
                        line.clear();
                        continue;
                    }
                }
            }
        }
        if (tr.starts_with("@const f32 ") || tr.starts_with("@const f64 ")) {
            const bool is_f64 = tr.starts_with("@const f64 ");
            const size_t eq = tr.find('=');
            const size_t lb = tr.find('[');
            const size_t rb = tr.rfind(']');
            if (eq != std::string_view::npos && lb != std::string_view::npos && rb != std::string_view::npos && eq < lb && lb < rb) {
                const auto tname = trim_sv(tr.substr(11, eq - 11));
                const auto items = tr.substr(lb + 1, rb - lb - 1);
                std::vector<uint8_t> raw;
                size_t cur = 0;
                bool ok_all = true;
                while (cur <= items.size()) {
                    size_t cm = items.find(',', cur);
                    if (cm == std::string_view::npos) cm = items.size();
                    const auto tok = trim_sv(items.substr(cur, cm - cur));
                    if (!tok.empty()) {
                        std::string ts(tok);
                        char* ep = nullptr;
                        if (is_f64) {
                            const double dv = std::strtod(ts.c_str(), &ep);
                            if (ep == nullptr || *ep != '\0') { ok_all = false; break; }
                            const uint64_t bits = std::bit_cast<uint64_t>(dv);
                            for (int b = 0; b < 8; ++b) raw.push_back(static_cast<uint8_t>((bits >> (b * 8)) & 0xFFu));
                        } else {
                            const float fv = std::strtof(ts.c_str(), &ep);
                            if (ep == nullptr || *ep != '\0') { ok_all = false; break; }
                            const uint32_t bits = std::bit_cast<uint32_t>(fv);
                            for (int b = 0; b < 4; ++b) raw.push_back(static_cast<uint8_t>((bits >> (b * 8)) & 0xFFu));
                        }
                    }
                    if (cm == items.size()) break;
                    cur = cm + 1;
                }
                if (ok_all && !raw.empty()) {
                    line = std::format("@const bytes {} = hex({})", tname, bytes_to_hex(raw.data(), raw.size()));
                    continue;
                }
            } else if (eq != std::string_view::npos && lb == std::string_view::npos && rb == std::string_view::npos) {
                const auto cname = trim_sv(tr.substr(11, eq - 11));
                const auto cval = trim_sv(tr.substr(eq + 1));
                if (!cname.empty() && !cval.empty()) {
                    scalars[std::string(cname)] = std::string(cval);
                    line.clear();
                    continue;
                }
            }
        }
    }

    // Pass 3: substitute named scalar constants & dotted layout/enum/slice constants
    for (std::string& line : lines) {
        if (!line.empty()) line = substitute_idents(line, scalars, dotted);
    }

    // Pass 4a: expand multi-value `wave.case v1, v2, ... { ... }` and `wave.case v1 | v2 | ... { ... }`
    {
        std::vector<std::string> expanded;
        expanded.reserve(lines.size());
        for (size_t i = 0; i < lines.size(); ++i) {
            const std::string_view tr = trim_sv(lines[i]);
            if (tr.starts_with("wave.case ")) {
                const size_t br = tr.find('{');
                const size_t cm = tr.find(',');
                const size_t pp = tr.find('|');
                const size_t sep = std::min(cm, pp);
                if (br != std::string_view::npos && sep != std::string_view::npos && sep < br) {
                    const size_t ind_len = lines[i].find_first_not_of(" \t");
                    const std::string ind = (ind_len == std::string::npos) ? std::string() : lines[i].substr(0, ind_len);
                    const auto vals_sv = trim_sv(tr.substr(10, br - 10));
                    std::vector<std::string> vals;
                    size_t c = 0;
                    while (c <= vals_sv.size()) {
                        size_t nc = vals_sv.find_first_of(",|", c);
                        if (nc == std::string_view::npos) nc = vals_sv.size();
                        const auto vt = trim_sv(vals_sv.substr(c, nc - c));
                        if (!vt.empty()) vals.emplace_back(vt);
                        if (nc == vals_sv.size()) break;
                        c = nc + 1;
                    }
                    // Capture body lines until matching '}'
                    std::vector<std::string> body;
                    int depth = 1;
                    size_t j = i + 1;
                    for (; j < lines.size() && depth > 0; ++j) {
                        for (char ch : lines[j]) {
                            if (ch == '{') ++depth;
                            else if (ch == '}') --depth;
                        }
                        if (depth > 0) body.push_back(lines[j]);
                    }
                    if (!vals.empty() && depth == 0) {
                        const std::string close_line = lines[j - 1];
                        for (uint32_t vi = 0; vi < vals.size(); ++vi) {
                            expanded.push_back(std::format("{}wave.case {} {{", ind, vals[vi]));
                            auto arm_body = rename_case_arm_ssa(body, vi);
                            for (auto& bl : arm_body) expanded.push_back(std::move(bl));
                            expanded.push_back(close_line);
                        }
                        i = j - 1;
                        continue;
                    }
                }
            }
            expanded.push_back(lines[i]);
        }
        lines = std::move(expanded);
    }

    // Pass 4b: expand `wave.switch (param)`, `cast.f64_to_u32_trunc(...)`, and `%r:T = eval(...)`
    uint32_t tmp_id = 0;
    {
        std::vector<std::string> out;
        out.reserve(lines.size() + 16);
        for (const std::string& raw_line : lines) {
            const size_t ind_len = raw_line.find_first_not_of(" \t");
            const std::string ind = (ind_len == std::string::npos) ? std::string() : raw_line.substr(0, ind_len);
            std::string line = raw_line;
            std::string_view tr = trim_sv(line);

            // v0.5.2 (D-3): explicit side-effect discard `_:T = <rhs>` -> `%__dropN:T = <rhs>`
            if (tr.starts_with("_:") && tr.find('=') != std::string_view::npos) {
                line = std::format("{}%__drop{}{}", ind, tmp_id++, tr.substr(1));
                tr = trim_sv(line);
            }

            // v0.5.2 (D-3): `wave.drop(cap.*(...))` -> `%__dropN:u64 = cap.*(...)`; `wave.drop(%x)` -> blank line
            if (tr.starts_with("wave.drop(") && tr.ends_with(')')) {
                const auto inner = trim_sv(tr.substr(10, tr.size() - 11));
                if (inner.starts_with("cap.")) {
                    out.push_back(std::format("{}%__drop{}:u64 = {}", ind, tmp_id++, inner));
                } else {
                    out.emplace_back();
                }
                continue;
            }

            // Direct parameter in `wave.switch (p)` (without `%`)
            if (tr.starts_with("wave.switch (")) {
                const size_t rp = tr.find(')', 13);
                if (rp != std::string_view::npos) {
                    const auto arg = trim_sv(tr.substr(13, rp - 13));
                    if (!arg.empty() && arg.front() != '%') {
                        const std::string swt = std::format("%__sw{}", tmp_id++);
                        out.push_back(std::format("{}{}:u64 = iadd({}, 0)", ind, swt, arg));
                        out.push_back(std::format("{}wave.switch ({}{}", ind, swt, tr.substr(rp)));
                        continue;
                    }
                }
            }

            // `%res:f64 = const.load<f64>(TBL, idx)` / `%res:f32 = const.load<f32>(TBL, idx)`
            if (tr.starts_with('%') && (tr.find("= const.load<f64>(") != std::string_view::npos ||
                                        tr.find("= const.load<f32>(") != std::string_view::npos)) {
                const bool is64 = tr.find("= const.load<f64>(") != std::string_view::npos;
                const size_t eq = tr.find('=');
                const size_t col = tr.find(':');
                const size_t lp = tr.find('(', eq);
                const size_t rp = tr.rfind(')');
                if (col != std::string_view::npos && col < eq && lp != std::string_view::npos && rp != std::string_view::npos && rp > lp) {
                    const auto res_name = trim_sv(tr.substr(0, col));
                    const auto args = trim_sv(tr.substr(lp + 1, rp - lp - 1));
                    const uint32_t id = tmp_id++;
                    if (is64) {
                        out.push_back(std::format("{}%__cl{}:u64 = const.load<u64>({})", ind, id, args));
                        out.push_back(std::format("{}{}:f64 = cast.bitcast_u64_to_f64(%__cl{})", ind, res_name, id));
                    } else {
                        out.push_back(std::format("{}%__cl{}:u32 = const.load<u32>({})", ind, id, args));
                        out.push_back(std::format("{}{}:f32 = cast.bitcast_u32_to_f32(%__cl{})", ind, res_name, id));
                    }
                    continue;
                }
            }

            // `%res:u32 = cast.f64_to_u32_trunc(<arg>)`
            if (tr.starts_with('%') && tr.find("= cast.f64_to_u32_trunc(") != std::string_view::npos) {
                const size_t eq = tr.find('=');
                const size_t col = tr.find(':');
                const size_t lp = tr.find('(', eq);
                const size_t rp = tr.rfind(')');
                if (col != std::string_view::npos && col < eq && lp != std::string_view::npos && rp != std::string_view::npos && rp > lp) {
                    const auto res_name = trim_sv(tr.substr(0, col));
                    const auto arg = trim_sv(tr.substr(lp + 1, rp - lp - 1));
                    const uint32_t id = tmp_id++;
                    out.push_back(std::format("{}%__ftu{}_a:u64 = cast.f64_to_u64_trunc({})", ind, id, arg));
                    out.push_back(std::format("{}%__ftu{}_m:u64 = const.u64(4294967295)", ind, id));
                    out.push_back(std::format("{}%__ftu{}_c:bool = cmp.gt(%__ftu{}_a, %__ftu{}_m)", ind, id, id, id));
                    out.push_back(std::format("{}%__ftu{}_s:u64 = select.scalar(%__ftu{}_c, %__ftu{}_m, %__ftu{}_a)", ind, id, id, id, id));
                    out.push_back(std::format("{}{}:u32 = cast.trunc<u32>(%__ftu{}_s)", ind, res_name, id));
                    continue;
                }
            }

            // `%res:<T> = eval(<infix expr>)`
            if (tr.starts_with('%') && tr.find("= eval(") != std::string_view::npos && tr.ends_with(')')) {
                const size_t eq = tr.find('=');
                const size_t col = tr.find(':');
                const size_t evp = tr.find("eval(", eq);
                if (col != std::string_view::npos && col < eq && evp != std::string_view::npos) {
                    const auto res_name = trim_sv(tr.substr(0, col));
                    const auto ty_sv = trim_sv(tr.substr(col + 1, eq - col - 1));
                    const auto expr_sv = trim_sv(tr.substr(evp + 5, tr.size() - (evp + 5) - 1));
                    const bool is_fp = (ty_sv == "f32" || ty_sv == "f64");
                    std::vector<std::string> emitted;
                    EvalParser ep{expr_sv, 0, std::string(ty_sv), is_fp, ind, tmp_id, emitted, true};
                    const std::string final_val = ep.parse_expr();
                    ep.skip_ws();
                    if (ep.ok && ep.pos == expr_sv.size()) {
                        if (!emitted.empty() && emitted.back().find(std::format("{}{}:{} = ", ind, final_val, ty_sv)) == 0) {
                            const size_t rhs_pos = emitted.back().find(" = ");
                            emitted.back() = std::format("{}{}:{} = {}", ind, res_name, ty_sv, emitted.back().substr(rhs_pos + 3));
                            for (auto& el : emitted) out.push_back(std::move(el));
                        } else {
                            for (auto& el : emitted) out.push_back(std::move(el));
                            if (ep.is_num_lit(final_val)) {
                                std::string lit = final_val;
                                if (is_fp && lit.find('.') == std::string::npos && lit.find('e') == std::string::npos &&
                                    lit.find('E') == std::string::npos) {
                                    lit += ".0";
                                }
                                out.push_back(std::format("{}{}:{} = const.{}({})", ind, res_name, ty_sv, ty_sv, lit));
                            } else if (is_fp) {
                                const std::string zt = std::format("%__ev{}", tmp_id++);
                                out.push_back(std::format("{}{}:{} = const.{}(1.0)", ind, zt, ty_sv, ty_sv));
                                out.push_back(std::format("{}{}:{} = fmul({}, {})", ind, res_name, ty_sv, final_val, zt));
                            } else {
                                out.push_back(std::format("{}{}:{} = iadd({}, 0)", ind, res_name, ty_sv, final_val));
                            }
                        }
                        continue;
                    }
                }
            }

            out.push_back(line);
        }
        lines = std::move(out);
    }

    // Pass 5: resolve `proof.stack_bound(auto)`
    resolve_auto_stack_bounds(lines, &inherited.fn_stack_bounds);

    return join_lines(lines);
}

inline std::string desugar_jots(std::string_view src) {
    return desugar_jots_with_decls(src, SugarDecls{});
}

}  // namespace jot::desugar
