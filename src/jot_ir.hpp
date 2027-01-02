// jot_ir.hpp -- Milestone 0.1 canonical protocol layer (namespace jot)
//
//   * Standalone SHA-256 (FIPS 180-4), zero external dependencies.
//   * Canonical `.jots` parser  ->  structured UnitIR (directive / statement tree).
//   * Canonical formatter       UnitIR -> `.jots`.
//   * Bijective binary graph IR UnitIR <-> `.jotb` (std::vector<uint8_t>), strict decoder.
//   * Deterministic Merkle hash over the IR graph (key for proof cache / certificates).
//   * Shared kernel ABI vocabulary (read-only rodata layout, filter context) used by
//     the encoder, the runtime and the TCB rodata checker.
//
// Canonical `.jots` grammar (line oriented, printable ASCII only, LF line endings):
//
//   unit       := directive+
//   directive  := '@' NAME ( '[' TARGET ']' )? header? ( ' {' NL stmt* '}' )? NL
//   stmt       := INDENT HEAD ( ' {' NL stmt* INDENT '}' )? NL
//   NAME       := [a-z][a-z0-9_.]*         TARGET := [a-z0-9_.]+
//   header     := ( '(' ... ) | ( ' ' TEXT )   -- no space only when it starts with '('
//   HEAD/TEXT  := single-spaced printable ASCII without '{', '}' or "//"
//   INDENT     := two spaces per nesting level
//
// The canonical form has no comments and no blank lines: the protocol is the source of
// truth for AI agents; humans read it through the one-way Human-View Projector.
#pragma once

#ifndef JOT_GENESIS_ONLY
#include "jot_desugar.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <ios>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace jot {

// =====================================================================================
// SHA-256 (FIPS 180-4)
// =====================================================================================
using Digest = std::array<uint8_t, 32>;

// Overwrites memory that held key material or a keyed state. The volatile stores survive dead-store elimination.
inline void secure_zero(void* p, size_t n) noexcept {
    volatile uint8_t* b = static_cast<volatile uint8_t*>(p);
    for (; n >= 8 && (reinterpret_cast<uintptr_t>(b) & 7) == 0; b += 8, n -= 8) *reinterpret_cast<volatile uint64_t*>(b) = 0;
    for (; n != 0; ++b, --n) *b = 0;
}

// FIPS 180-4: the initial hash value and the round constants (also emitted into the standalone runtime, Phase 4.10C)
inline constexpr uint32_t kSha256Iv[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
inline constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        std::memcpy(h_, kSha256Iv, sizeof(h_));
        buf_len_ = 0;
        total_ = 0;
    }

    void update(std::span<const uint8_t> data) noexcept {
        const uint8_t* p = data.data();
        size_t n = data.size();
        total_ += n;
        if (buf_len_ != 0) {
            const size_t take = std::min(n, size_t{64} - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            n -= take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (n >= 64) {
            compress(p);
            p += 64;
            n -= 64;
        }
        if (n != 0) {
            std::memcpy(buf_, p, n);
            buf_len_ = n;
        }
    }

    void update(std::string_view s) noexcept {
        update(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(s.data()), s.size()));
    }

    void update_u8(uint8_t v) noexcept { update(std::span<const uint8_t>(&v, 1)); }

    void update_u32(uint32_t v) noexcept {
        const uint8_t b[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
        update(std::span<const uint8_t>(b, 4));
    }

    void update_u64(uint64_t v) noexcept {
        update_u32(uint32_t(v));
        update_u32(uint32_t(v >> 32));
    }

    Digest finish() noexcept {
        const uint64_t bits = total_ * 8u;
        uint8_t pad[72] = {0x80};
        const size_t pad_len = (buf_len_ < 56) ? (56 - buf_len_) : (120 - buf_len_);
        for (int i = 0; i < 8; ++i) pad[pad_len + size_t(i)] = uint8_t(bits >> (56 - 8 * i));
        update(std::span<const uint8_t>(pad, pad_len + 8));
        Digest out{};
        for (int i = 0; i < 8; ++i) {
            out[size_t(4 * i + 0)] = uint8_t(h_[i] >> 24);
            out[size_t(4 * i + 1)] = uint8_t(h_[i] >> 16);
            out[size_t(4 * i + 2)] = uint8_t(h_[i] >> 8);
            out[size_t(4 * i + 3)] = uint8_t(h_[i]);
        }
        // The last block and its message schedule may hold key bytes (HMAC): neither outlives the hash.
        secure_zero(buf_, sizeof(buf_));
        secure_zero(w_, sizeof(w_));
        reset();
        return out;
    }

private:
    void compress(const uint8_t* p) noexcept {
        uint32_t* const w = w_;
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) | (uint32_t(p[4 * i + 2]) << 8) |
                   uint32_t(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    uint32_t h_[8];
    uint32_t w_[64]{};  // message schedule: a member, so finish() can wipe it
    uint8_t buf_[64]{};
    size_t buf_len_;
    uint64_t total_;
};

inline Digest sha256(std::span<const uint8_t> data) noexcept {
    Sha256 s;
    s.update(data);
    return s.finish();
}

inline Digest sha256(std::string_view data) noexcept {
    Sha256 s;
    s.update(data);
    return s.finish();
}

inline std::string to_hex(std::span<const uint8_t> bytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (uint8_t b : bytes) {
        out.push_back(kHex[b >> 4]);
        out.push_back(kHex[b & 15]);
    }
    return out;
}

// FIPS 180-4 / NIST CAVS known-answer self test (run before any hash is trusted).
inline bool sha256_self_test() {
    struct Kat {
        std::string_view msg;
        std::string_view hex;
    };
    static constexpr Kat kKats[] = {
        {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
    };
    for (const Kat& k : kKats) {
        if (to_hex(sha256(k.msg)) != k.hex) return false;
    }
    // One million 'a' fed in uneven chunks (exercises buffering paths).
    Sha256 s;
    const std::string chunk(997, 'a');
    size_t left = 1'000'000;
    while (left != 0) {
        const size_t take = std::min(left, chunk.size());
        s.update(std::string_view(chunk.data(), take));
        left -= take;
    }
    return to_hex(s.finish()) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0";
}

// =====================================================================================
// UnitIR -- structured directive / statement graph
// =====================================================================================
struct Stmt {
    std::string head;  // canonical single-spaced text of the statement line
    bool has_block = false;
    std::vector<Stmt> body;
    size_t line = 0;   // Phase 4.3: 1-based source line (0: not from a parsed .jots); never part of IR identity
    // Phase 4.7C: a statement inline_module_calls() copied out of a @fn body keeps `line` = the call site and records here
    // where it came from (0 / "": not inlined; the file is "" for the entry file). Never part of IR identity either.
    size_t callee_line = 0;
    std::string callee_file{};
    bool operator==(const Stmt& o) const { return head == o.head && has_block == o.has_block && body == o.body; }
};

struct Directive {
    std::string name;    // "unit", "cap.grant", "axiom", "topology", "wave", "silicon"
    std::string target;  // "@silicon[<target>]" -> e.g. "x86_64.avx2_golden_cove", "x86_64.avx512_zen5", otherwise ""
    std::string header;  // remainder of the directive line (without the trailing " {")
    bool has_block = false;
    std::vector<Stmt> body;
    size_t line = 0;     // Phase 4.3: 1-based source line of the directive (diagnostics only, not IR identity)
    std::string file{};  // Phase 4.3: the imported file it was spliced from ("": the entry file)
    bool operator==(const Directive& o) const {
        return name == o.name && target == o.target && header == o.header && has_block == o.has_block && body == o.body;
    }
};

// v0.5.4 (M-3): Real microarchitectural @silicon[...] parameterization.
// Each target describes disposable L3 lowering parameters (DSB alignment, default unroll factor, EVEX/512b support)
// while keeping L0 @axiom pure and hardware-agnostic.
struct SiliconSpec {
    std::string_view target;
    bool allow_evex = false;           // true only for x86_64.avx512_* targets (still requires proof.hazard_free(evex_avx512f))
    uint32_t default_dsb_align = 64;   // code.dsb_align(auto) resolution: 32 (generic) | 64 (Golden Cove / Zen4 / SPR / Zen5)
    uint32_t default_fma_unroll = 4;   // wave.for ... unroll(auto) resolution: 2 (generic) | 4 (wide out-of-order)
    uint32_t vec_f32_lanes = 8;        // 8 (AVX2) | 16 (AVX-512F)
    uint32_t vec_f64_lanes = 4;        // 4 (AVX2) | 8 (AVX-512F)
};

inline constexpr SiliconSpec kSiliconSpecs[] = {
    {"x86_64.avx2_generic",     false, 32, 2,  8, 4},
    {"x86_64.avx2_golden_cove", false, 64, 4,  8, 4},
    {"x86_64.avx2_zen4",        false, 64, 4,  8, 4},
    {"x86_64.avx512_generic",   true,  64, 2, 16, 8},
    {"x86_64.avx512_spr",       true,  64, 4, 16, 8},
    {"x86_64.avx512_zen5",      true,  64, 4, 16, 8},
};

inline const SiliconSpec* lookup_silicon_target(std::string_view target) noexcept {
    for (const SiliconSpec& s : kSiliconSpecs) {
        if (s.target == target) return &s;
    }
    return nullptr;
}

inline std::string_view recommend_silicon_target(std::string_view vendor, uint64_t l1d_bytes, bool avx512_os_enabled) noexcept {
    if (avx512_os_enabled) {
        if (vendor == "AuthenticAMD") return "x86_64.avx512_zen5";
        if (vendor == "GenuineIntel") return "x86_64.avx512_spr";
        return "x86_64.avx512_generic";
    }
    if (vendor == "AuthenticAMD") return "x86_64.avx2_zen4";
    if (l1d_bytes >= 49152) return "x86_64.avx2_golden_cove";
    return "x86_64.avx2_generic";
}

struct UnitIR {
    std::vector<Directive> directives;
    bool operator==(const UnitIR&) const = default;

    const Directive* find(std::string_view name) const {
        for (const Directive& d : directives) {
            if (d.name == name) return &d;
        }
        return nullptr;
    }

    size_t count(std::string_view name) const {
        return size_t(std::count_if(directives.begin(), directives.end(),
                                    [&](const Directive& d) { return d.name == name; }));
    }

    size_t statement_count() const {
        size_t n = 0;
        auto rec = [&](auto&& self, const std::vector<Stmt>& v) -> void {
            for (const Stmt& s : v) {
                ++n;
                self(self, s.body);
            }
        };
        for (const Directive& d : directives) rec(rec, d.body);
        return n;
    }
};

// Phase 4.7C: the source files of a unit, for non-semantic provenance (ProvenanceEntry::src_file_id, .jotmap): id 0 is the entry
// file, then every other Directive::file in first-appearance order. A pure function of the IR, so every consumer agrees.
inline std::vector<std::string> source_file_table(const UnitIR& ir) {
    std::vector<std::string> t{std::string()};
    for (const Directive& d : ir.directives) {
        if (!d.file.empty() && std::find(t.begin(), t.end(), d.file) == t.end()) t.push_back(d.file);
    }
    return t;
}
inline uint16_t source_file_id(const std::vector<std::string>& table, std::string_view file) {
    for (size_t i = 0; i < table.size() && i < 65535; ++i) {
        if (table[i] == file) return uint16_t(i);
    }
    return 0;
}

inline constexpr size_t kMaxNesting = 16;

struct ParseError {
    size_t line = 0;
    std::string message;
    size_t column = 0;  // Phase 4.3: 1-based column (0: derived from the line when rendered)
    std::string file{};  // Phase 4.3: the file `line` belongs to ("": the entry file)
    std::string str() const { return std::format("line {}: {}", line, message); }
};

namespace ir_detail {

inline bool is_name_start(char c) { return c >= 'a' && c <= 'z'; }
inline bool is_name_char(char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '.'; }

// Collapse whitespace runs to one space and trim. Returns false on a non printable byte.
inline bool normalize_line(std::string_view raw, std::string& out) {
    out.clear();
    bool pending_space = false;
    for (char c : raw) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (c == ' ' || c == '\t') {
            pending_space = !out.empty();
            continue;
        }
        if (u < 0x20 || u > 0x7E) return false;
        if (pending_space) out.push_back(' ');
        pending_space = false;
        out.push_back(c);
    }
    return true;
}

// A canonical text fragment: printable ASCII, single-spaced, trimmed, no braces, no "//".
inline bool is_canonical_text(std::string_view s, bool allow_empty) {
    if (s.empty()) return allow_empty;
    if (s.front() == ' ' || s.back() == ' ') return false;
    char prev = 0;
    for (char c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (u < 0x20 || u > 0x7E) return false;
        if (c == '{' || c == '}') return false;
        if (c == ' ' && prev == ' ') return false;
        if (c == '/' && prev == '/') return false;
        prev = c;
    }
    return true;
}

inline bool is_canonical_name(std::string_view s) {
    if (s.empty() || !is_name_start(s.front()) || s.back() == '.') return false;
    return std::all_of(s.begin(), s.end(), is_name_char);
}

inline bool is_canonical_target(std::string_view s) {
    if (s.empty()) return true;
    return std::all_of(s.begin(), s.end(), is_name_char);
}

// ---- Phase 4.3: `@const bytes NAME = utf8("...")` string literals ------------------------------------------------------
// The literal is printable ASCII between double quotes; escapes \n \r \t \\ \" \0 \xHH name every other byte (raw control
// bytes, DEL and non-ASCII bytes are refused: canonical .jots stays printable ASCII). The canonical spelling, which the
// parser writes back into the header (as it collapses whitespace), is: a printable byte other than '"' / '\' as itself, the
// six short escapes where they apply, and \xhh (lowercase) for every other byte. Inside the quotes spaces, braces and "//"
// are bytes of the literal, not syntax.
inline std::expected<std::string, std::string> utf8_literal_decode(std::string_view lit) {
    std::string out;
    auto hexv = [](char c) -> int {
        return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
    };
    for (size_t i = 0; i < lit.size(); ++i) {
        const unsigned char u = static_cast<unsigned char>(lit[i]);
        if (u < 0x20 || u > 0x7E) return std::unexpected(std::format("raw byte 0x{:02x} in a utf8(...) literal (write an escape)", unsigned(u)));
        if (lit[i] == '"') return std::unexpected(std::string("unescaped '\"' inside a utf8(...) literal"));
        if (lit[i] != '\\') {
            out.push_back(lit[i]);
            continue;
        }
        if (++i >= lit.size()) return std::unexpected(std::string("a utf8(...) literal ends in a lone '\\'"));
        switch (lit[i]) {
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case '\\': out.push_back('\\'); break;
            case '"': out.push_back('"'); break;
            case '0': out.push_back('\0'); break;
            case 'x': {
                const int h = i + 1 < lit.size() ? hexv(lit[i + 1]) : -1, l = i + 2 < lit.size() ? hexv(lit[i + 2]) : -1;
                if (h < 0 || l < 0) return std::unexpected(std::string("\\x needs two hex digits in a utf8(...) literal"));
                out.push_back(char((h << 4) | l));
                i += 2;
                break;
            }
            default: return std::unexpected(std::format("unknown escape '\\{}' in a utf8(...) literal", lit[i]));
        }
    }
    return out;
}
inline std::string utf8_literal_encode(std::string_view bytes) {
    std::string out;
    for (const char c : bytes) {
        const unsigned char u = static_cast<unsigned char>(c);
        switch (c) {
            case '\n': out += "\\n"; continue;
            case '\r': out += "\\r"; continue;
            case '\t': out += "\\t"; continue;
            case '\\': out += "\\\\"; continue;
            case '"': out += "\\\""; continue;
            case '\0': out += "\\0"; continue;
            default: break;
        }
        if (u >= 0x20 && u <= 0x7E) out.push_back(c);
        else out += std::format("\\x{:02x}", unsigned(u));
    }
    return out;
}
// The span [open, close) of the literal text of a `bytes NAME = utf8("...")` header (between the quotes), if it has one.
inline std::optional<std::pair<size_t, size_t>> utf8_literal_span(std::string_view h) {
    if (!h.starts_with("bytes ")) return std::nullopt;
    const size_t at = h.find(" = utf8(\"");
    if (at == std::string_view::npos) return std::nullopt;
    const size_t open = at + 9;
    if (h.size() < open + 2 || !h.ends_with("\")")) return std::nullopt;
    return std::pair<size_t, size_t>{open, h.size() - 2};
}
// Whitespace normalization of a source line that may hold one double-quoted literal: outside the quotes as normalize_line,
// inside them every byte is kept (a backslash keeps the byte behind it). Returns false on a non-printable byte outside.
inline bool normalize_line_literal(std::string_view raw, std::string& out) {
    out.clear();
    bool pending_space = false, in = false;
    for (size_t i = 0; i < raw.size(); ++i) {
        const char c = raw[i];
        const unsigned char u = static_cast<unsigned char>(c);
        if (in) {
            out.push_back(c);  // validated by utf8_literal_decode
            if (c == '\\' && i + 1 < raw.size()) out.push_back(raw[++i]);
            else if (c == '"') in = false;
            continue;
        }
        if (c == ' ' || c == '\t') {
            pending_space = !out.empty();
            continue;
        }
        if (u < 0x20 || u > 0x7E) return false;
        if (pending_space) out.push_back(' ');
        pending_space = false;
        out.push_back(c);
        if (c == '"') in = true;
    }
    return true;
}
// A header with a utf8(...) literal is canonical iff the text around the literal is canonical and the literal is spelled
// canonically.
inline bool is_canonical_literal_header(std::string_view h) {
    const auto sp = utf8_literal_span(h);
    if (!sp) return false;
    const auto dec = utf8_literal_decode(h.substr(sp->first, sp->second - sp->first));
    return dec && !dec->empty() && utf8_literal_encode(*dec) == h.substr(sp->first, sp->second - sp->first);
}

struct Lines {
    std::vector<std::string_view> v;
    explicit Lines(std::string_view src) {
        size_t start = 0;
        while (start <= src.size()) {
            size_t nl = src.find('\n', start);
            if (nl == std::string_view::npos) nl = src.size();
            std::string_view line = src.substr(start, nl - start);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            v.push_back(line);
            if (nl == src.size()) break;
            start = nl + 1;
        }
    }
};

// Splits "text {" into ("text", true). Rejects stray braces anywhere else.
inline std::expected<std::pair<std::string, bool>, std::string> split_block_opener(std::string line) {
    bool block = false;
    if (!line.empty() && line.back() == '{') {
        block = true;
        line.pop_back();
        while (!line.empty() && line.back() == ' ') line.pop_back();
    }
    if (line.find('{') != std::string::npos || line.find('}') != std::string::npos) {
        return std::unexpected(std::string("brace characters are only allowed as a trailing ' {' or a lone '}'"));
    }
    if (line.find("//") != std::string::npos) {
        return std::unexpected(
            std::string("comments are not part of canonical .jots (use the one-way Human-View Projector)"));
    }
    return std::pair<std::string, bool>{std::move(line), block};
}

// Parses statements until the matching '}' (returns true) or EOF (returns false).
inline std::expected<bool, ParseError> parse_block(const Lines& lines, size_t& idx, size_t depth,
                                                   std::vector<Stmt>& out) {
    if (depth > kMaxNesting) return std::unexpected(ParseError{idx, "nesting depth exceeds limit"});
    std::string norm;
    while (idx < lines.v.size()) {
        const size_t lineno = idx + 1;
        if (!normalize_line(lines.v[idx++], norm)) {
            return std::unexpected(ParseError{lineno, "non-printable or non-ASCII byte"});
        }
        if (norm.empty()) continue;
        if (norm == "}") return true;
        if (norm.front() == '@') return std::unexpected(ParseError{lineno, "directive inside a block"});
        auto split = split_block_opener(norm);
        if (!split) return std::unexpected(ParseError{lineno, split.error()});
        Stmt s;
        s.head = std::move(split->first);
        s.has_block = split->second;
        s.line = lineno;
        if (s.head.empty()) return std::unexpected(ParseError{lineno, "empty statement head"});
        if (s.has_block) {
            auto closed = parse_block(lines, idx, depth + 1, s.body);
            if (!closed) return std::unexpected(closed.error());
            if (!*closed) return std::unexpected(ParseError{lineno, "unterminated block"});
        }
        out.push_back(std::move(s));
    }
    return false;
}

// Phase S2: a source line of the form `@import ...` (before whitespace normalization).
inline bool is_import_line(std::string_view raw) {
    static constexpr std::string_view kWord = "@import";
    raw.remove_prefix(std::min(raw.find_first_not_of(" \t"), raw.size()));
    return raw.starts_with(kWord) && (raw.size() == kWord.size() || !is_name_char(raw[kWord.size()]));
}

}  // namespace ir_detail

inline std::expected<std::string, std::string> parse_import_path(std::string_view header);  // Phase S2, below

// -------------------------------------------------------------------------------------
// .jots -> UnitIR
//
// Text that is not canonical on an @import directive is reported as ir.import_bad_path: such a byte (or "//", or a brace)
// can only belong to a malformed path or header, so it must not surface as a generic comment / byte diagnostic.
// -------------------------------------------------------------------------------------
inline std::expected<UnitIR, ParseError> parse_jots(std::string_view src) {
    using namespace ir_detail;
    if (src.size() >= 3 && static_cast<unsigned char>(src[0]) == 0xEFu &&
        static_cast<unsigned char>(src[1]) == 0xBBu && static_cast<unsigned char>(src[2]) == 0xBFu) {
        src.remove_prefix(3);
    }
#ifndef JOT_GENESIS_ONLY
    std::string desugared_buf;
    if (desugar::needs_desugar(src)) {
        desugared_buf = desugar::desugar_jots(src);
        src = desugared_buf;
    }
#endif
    const Lines lines(src);
    UnitIR ir;
    size_t idx = 0;
    std::string norm;
    while (idx < lines.v.size()) {
        const size_t lineno = idx + 1;
        const std::string_view raw = lines.v[idx++];
        Directive d;
        d.line = lineno;
        auto bad = [&](std::string why, size_t line) {
            if (d.name == "import") why = "ir.import_bad_path: " + why;
            return std::unexpected(ParseError{line, std::move(why)});
        };
        const bool const_line = [&] {
            std::string_view r = raw;
            r.remove_prefix(std::min(r.find_first_not_of(" \t"), r.size()));
            return r.starts_with("@const") && r.find("utf8(\"") != std::string_view::npos;
        }();
        if (!(const_line ? normalize_line_literal(raw, norm) : normalize_line(raw, norm))) {
            if (is_import_line(raw)) d.name = "import";
            return bad("non-printable or non-ASCII byte", lineno);
        }
        if (norm.empty()) continue;
        if (norm.front() != '@') {
            return std::unexpected(ParseError{lineno, "expected a directive ('@name') at top level"});
        }
        size_t p = 1;
        while (p < norm.size() && is_name_char(norm[p])) ++p;
        d.name = norm.substr(1, p - 1);
        if (!is_canonical_name(d.name)) {
            return std::unexpected(ParseError{lineno, std::format("invalid directive name '{}'", d.name)});
        }
        if (p < norm.size() && norm[p] == '[') {
            const size_t close = norm.find(']', p);
            if (close == std::string::npos) return bad("unterminated '[' target", lineno);
            d.target = norm.substr(p + 1, close - p - 1);
            if (d.target.empty() || !is_canonical_target(d.target)) {
                return bad(std::format("invalid target '{}'", d.target), lineno);
            }
            p = close + 1;
        }
        std::string rest = norm.substr(p);
        while (!rest.empty() && rest.front() == ' ') rest.erase(rest.begin());
        if (d.name == "const" && const_line) {  // Phase 4.3: the literal is data; the header gets its canonical spelling
            const auto sp = utf8_literal_span(rest);
            if (!sp) return bad("ir.const_invalid: expected '@const bytes <Name> = utf8(\"<text>\")' with nothing behind the literal", lineno);
            const auto dec = utf8_literal_decode(std::string_view(rest).substr(sp->first, sp->second - sp->first));
            if (!dec) return bad("ir.const_invalid: " + dec.error(), lineno);
            const std::string pre = rest.substr(0, sp->first);
            if (pre.find('{') != std::string::npos || pre.find('}') != std::string::npos || pre.find("//") != std::string::npos) {
                return bad("brace characters are only allowed as a trailing ' {' or a lone '}'", lineno);
            }
            d.header = pre + utf8_literal_encode(*dec) + "\")";
            ir.directives.push_back(std::move(d));
            continue;
        }
        auto split = split_block_opener(rest);
        if (!split) {
            if (d.name == "import") {  // name the defect of the path itself ("//server/x.jots" is absolute, not a comment)
                if (const auto rel = parse_import_path(rest); !rel) return std::unexpected(ParseError{lineno, rel.error()});
            }
            return bad(split.error(), lineno);
        }
        d.header = std::move(split->first);
        d.has_block = split->second;
        if (d.has_block) {
            auto closed = parse_block(lines, idx, 1, d.body);
            if (!closed) return bad(closed.error().message, closed.error().line);
            if (!*closed) return bad("unterminated directive block", lineno);
        }
        ir.directives.push_back(std::move(d));
    }
    if (ir.directives.empty()) return std::unexpected(ParseError{0, "empty unit"});
    return ir;
}

// -------------------------------------------------------------------------------------
// UnitIR -> canonical .jots
// -------------------------------------------------------------------------------------
inline std::string format_jots(const UnitIR& ir) {
    std::string out;
    auto emit_body = [&](auto&& self, const std::vector<Stmt>& body, size_t depth) -> void {
        for (const Stmt& s : body) {
            out.append(depth * 2, ' ');
            out += s.head;
            if (s.has_block) {
                out += " {\n";
                self(self, s.body, depth + 1);
                out.append(depth * 2, ' ');
                out += "}";
            }
            out += '\n';
        }
    };
    for (const Directive& d : ir.directives) {
        out += '@';
        out += d.name;
        if (!d.target.empty()) {
            out += '[';
            out += d.target;
            out += ']';
        }
        if (!d.header.empty()) {
            if (d.header.front() != '(') out += ' ';
            out += d.header;
        }
        if (d.has_block) {
            out += " {\n";
            emit_body(emit_body, d.body, 1);
            out += '}';
        }
        out += '\n';
    }
    return out;
}

// Every IR accepted here formats to text that parses back to exactly the same IR.
inline std::expected<void, std::string> validate_canonical(const UnitIR& ir) {
    using namespace ir_detail;
    if (ir.directives.empty()) return std::unexpected(std::string("empty unit"));
    auto check_body = [&](auto&& self, const std::vector<Stmt>& body, size_t depth) -> std::expected<void, std::string> {
        if (!body.empty() && depth > kMaxNesting) return std::unexpected(std::string("nesting depth exceeds limit"));
        for (const Stmt& s : body) {
            if (!is_canonical_text(s.head, false) || s.head.front() == '@') {
                return std::unexpected(std::format("non-canonical statement head '{}'", s.head));
            }
            if (!s.has_block && !s.body.empty()) return std::unexpected(std::string("block body without block flag"));
            if (auto r = self(self, s.body, depth + 1); !r) return r;
        }
        return {};
    };
    for (const Directive& d : ir.directives) {
        if (!is_canonical_name(d.name)) return std::unexpected(std::format("non-canonical directive name '{}'", d.name));
        if (!is_canonical_target(d.target)) return std::unexpected(std::format("non-canonical target '{}'", d.target));
        // Phase 4.4.5: a `@const bytes NAME = utf8("...")` header is canonical only with the canonical spelling of its literal,
        // even when the text happens to be printable ASCII (utf8("\x41") and utf8("A") are one constant: one .jotb, one root)
        const bool literal = d.name == "const" && !d.has_block && utf8_literal_span(d.header).has_value();
        if (literal ? !(is_canonical_literal_header(d.header) &&
                        is_canonical_text(std::string_view(d.header).substr(0, utf8_literal_span(d.header)->first), false))
                    : !is_canonical_text(d.header, true)) {
            return std::unexpected(std::format("non-canonical header '{}'", d.header));
        }
        if (!d.has_block && !d.body.empty()) return std::unexpected(std::string("block body without block flag"));
        if (auto r = check_body(check_body, d.body, 1); !r) return r;
    }
    return {};
}

// -------------------------------------------------------------------------------------
// Phase S2: @import "rel/path.jots" (PHASE_S2_SPEC section 1)
// -------------------------------------------------------------------------------------
inline constexpr size_t kImportMaxDepth = 32;  // nested @import levels below the entry file
inline constexpr size_t kImportMaxFiles = 256;     // distinct imported files of one unit (Phase 4.3: 64 -> 256)
inline constexpr size_t kImportMaxLocalFiles = 256; // of them, files imported by a path that does not start with "lib/" (v0.5.0 P-1: 64 -> 256)
inline constexpr size_t kImportLibAncestors = 4;   // "lib/..." fallback: the entry file's directory and 4 ancestors

// v0.4.7 (P-3): process-wide -I <dir> search paths and executable directory (used for bundled lib/ & std/... imports).
inline std::vector<std::filesystem::path>& import_search_dirs() {
    static std::vector<std::filesystem::path> dirs;
    return dirs;
}
inline std::filesystem::path& jot_exe_dir_storage() {
    static std::filesystem::path dir;
    return dir;
}
inline void set_jot_exe_dir(std::string_view argv0) {
    if (argv0.empty()) return;
    std::error_code ec;
    const auto p = std::filesystem::weakly_canonical(std::filesystem::path(argv0), ec);
    if (!ec && p.has_parent_path()) jot_exe_dir_storage() = p.parent_path();
}

// The path of a canonical @import header ("rel/path.jots" or "std/<mod>", with its quotes), or why it is refused.
// v0.4.7 (P-3): "@import \"std/<name>\"" and "@import \"std/<name>.jots\"" normalize to "lib/<name>.jots".
inline std::expected<std::string, std::string> parse_import_path(std::string_view header) {
    auto bad = [](std::string_view why) { return std::unexpected(std::format("ir.import_bad_path: {}", why)); };
    if (header.size() < 2 || header.front() != '"' || header.back() != '"') return bad("expected @import \"<rel/path.jots>\"");
    const std::string_view p = header.substr(1, header.size() - 2);
    if (p.empty()) return bad("empty path");
    for (const char c : p) {
        if (c <= ' ' || c > '~') return bad("whitespace, control or non-ASCII byte in the path");
        if (c == '\\' || c == ':' || c == '"' || c == '{' || c == '}') return bad(std::format("character '{}' in the path", c));
    }
    if (p.front() == '/') return bad("absolute path");
    for (size_t at = 0; at <= p.size();) {
        const size_t next = std::min(p.find('/', at), p.size());
        const std::string_view comp = p.substr(at, next - at);
        if (comp.empty()) return bad("empty path component");
        if (comp == "..") return bad("'..' path component");
        at = next + 1;
    }
    if (p.starts_with("std/")) {
        const std::string_view rest = p.substr(4);
        if (rest.empty()) return bad("the path must name a .jots file");
        if (rest.ends_with(".jots")) {
            if (rest.size() == 5 || rest[rest.size() - 6] == '/') return bad("the path must name a .jots file");
            return std::string("lib/") + std::string(rest);
        }
        return std::string("lib/") + std::string(rest) + ".jots";
    }
    if (!p.ends_with(".jots") || p.size() == 5 || p[p.size() - 6] == '/') return bad("the path must name a .jots file");
    return std::string(p);
}

namespace ir_detail {

inline std::expected<std::string, std::string> read_source(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) return std::unexpected(std::string("not a readable file"));
    std::ifstream f(path, std::ios::binary);
    if (!f) return std::unexpected(std::string("cannot open file"));
    std::string text{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    if (f.bad()) return std::unexpected(std::string("read error"));
    return text;
}

struct ImportLoader {
    std::vector<std::filesystem::path> active;  // canonical files on the DFS path (the entry file first)
    std::vector<std::filesystem::path> seen;    // canonical imported files (each spliced at most once)
    std::vector<Directive> spliced;             // their directives, DFS post-order
    size_t local_files = 0;                     // distinct files imported by a path outside "lib/"
    // Phase 4.9B: the entry unit holds a freestanding capability (it can only become an elf-kernel image). Such a unit may
    // @import "kernels/<file>.jots": the path resolves like "lib/", and a standalone kernel unit found there contributes its
    // @import / @const / @type / @fn directives only -- its own entry (@module .. @silicon) stays behind, and every spliced
    // directive is verified again as part of the importing unit. Every other unit keeps the Phase S2 rules unchanged.
    bool freestanding = false;

    static bool grants_freestanding(const UnitIR& ir) {
        for (const Directive& d : ir.directives) {
            if (d.name != "cap.grant") continue;
            for (const std::string_view t : {"serial", "irq", "mmio"}) {
                for (size_t at = d.header.find(t); at != std::string::npos; at = d.header.find(t, at + 1)) {
                    const auto word = [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'; };
                    if ((at == 0 || !word(d.header[at - 1])) && (at + t.size() == d.header.size() || !word(d.header[at + t.size()]))) return true;
                }
            }
        }
        return false;
    }

    static std::string show(const std::filesystem::path& p) {
        const std::u8string u = p.filename().generic_u8string();
        return std::string(u.begin(), u.end());
    }
    static std::unexpected<ParseError> fail(std::string message) { return std::unexpected(ParseError{0, std::move(message)}); }
    static std::unexpected<ParseError> fail_child(const Directive& c, std::string message) {
        return std::unexpected(ParseError{c.line, std::move(message), 0, c.file});
    }
    // Phase 4.3: an error of one @import directive, located at its line in the importing file
    std::unexpected<ParseError> fail_at(const Directive& d, std::string message) const {
        const std::u8string u = active.back().generic_u8string();
        return std::unexpected(ParseError{d.line, std::move(message), 0, active.size() > 1 ? std::string(u.begin(), u.end()) : std::string()});
    }

    // v0.4.13 (D-2): collect @const/@enum/@layout/@slice across @import boundaries before desugaring
    static std::optional<std::filesystem::path> resolve_import_path_only(std::string_view header,
                                                                         const std::filesystem::path& cur_file) {
        namespace fs = std::filesystem;
        const auto rel = parse_import_path(header);
        if (!rel) return std::nullopt;
        std::error_code ec;
        fs::path file = fs::canonical(cur_file.parent_path() / fs::path(*rel), ec);
        if (ec && (rel->starts_with("lib/") || rel->starts_with("kernels/"))) {
            fs::path anc = cur_file.parent_path();
            for (int depth = 0; depth < 8; ++depth) {
                std::error_code e2;
                const fs::path cand = anc / fs::path(*rel);
                if (fs::is_regular_file(cand, e2) && !e2) {
                    file = fs::canonical(cand, e2);
                    if (!e2) { ec.clear(); break; }
                }
                if (!anc.has_parent_path() || anc.parent_path() == anc) break;
                anc = anc.parent_path();
            }
        }
        if (ec) {
            auto try_root = [&](const fs::path& base) -> bool {
                if (base.empty()) return false;
                std::error_code e2;
                auto try_cand = [&](const fs::path& cand) -> bool {
                    if (fs::is_regular_file(cand, e2) && !e2) {
                        file = fs::canonical(cand, e2);
                        if (!e2) { ec.clear(); return true; }
                    }
                    return false;
                };
                if (try_cand(base / fs::path(*rel))) return true;
                if (rel->starts_with("lib/") && try_cand(base / fs::path(rel->substr(4)))) return true;
                return false;
            };
            bool hit = false;
            for (const fs::path& d_inc : import_search_dirs()) {
                if (try_root(d_inc)) { hit = true; break; }
            }
            if (!hit && rel->starts_with("lib/")) {
                const fs::path& ed = jot_exe_dir_storage();
                if (!ed.empty()) {
                    if (!try_root(ed) && ed.has_parent_path()) try_root(ed.parent_path());
                }
            }
        }
        if (ec) return std::nullopt;
        return file;
    }

#ifndef JOT_GENESIS_ONLY
    static void collect_imported_sugar(const std::filesystem::path& cur_file, std::string_view src,
                                       desugar::SugarDecls& out, std::vector<std::filesystem::path>& visited,
                                       int depth = 0) {
        if (depth > int(kImportMaxDepth)) return;
        size_t pos = 0;
        while (pos < src.size()) {
            size_t nl = src.find('\n', pos);
            if (nl == std::string_view::npos) nl = src.size();
            std::string_view line = src.substr(pos, nl - pos);
            while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) line.remove_prefix(1);
            if (line.starts_with("@import ")) {
                std::string_view hdr = line.substr(8);
                if (const size_t sl = hdr.find("//"); sl != std::string_view::npos) hdr = hdr.substr(0, sl);
                if (auto target = resolve_import_path_only(hdr, cur_file)) {
                    if (std::find(visited.begin(), visited.end(), *target) == visited.end()) {
                        visited.push_back(*target);
                        if (auto child_txt = read_source(*target)) {
                            collect_imported_sugar(*target, *child_txt, out, visited, depth + 1);
                            desugar::collect_sugar_decls(*child_txt, out);
                        }
                    }
                }
            }
            pos = (nl < src.size()) ? nl + 1 : nl;
        }
    }
    desugar::SugarDecls shared_sugar;
#endif

    // Splices every @import of `ir` (read from active.back()) and returns the remaining directives.
    std::expected<std::vector<Directive>, ParseError> resolve(UnitIR ir) {
        namespace fs = std::filesystem;
        const fs::path dir = active.back().parent_path();
        const std::string from = show(active.back());
        std::vector<Directive> own;
        for (Directive& d : ir.directives) {
            if (d.name != "import") {
                own.push_back(std::move(d));
                continue;
            }
            if (d.has_block || !d.target.empty()) return fail_at(d, std::format("ir.import_bad_path: {}: @import takes no target and no block", from));
            const auto rel = parse_import_path(d.header);
            if (!rel) return fail_at(d, std::format("{} ({}: @import {})", rel.error(), from, d.header));
            std::error_code ec;
            fs::path file = fs::canonical(dir / fs::path(*rel), ec);
            const bool kernel_import = freestanding && rel->starts_with("kernels/");
            if (ec && (rel->starts_with("lib/") || kernel_import)) {
                // Phase 4.3 §3.1: "lib/..." falls back to the entry file's directory and up to kImportLibAncestors
                // ancestors of it (the path itself never contains '..': parse_import_path refuses it).
                fs::path anc = active.front().parent_path();
                for (size_t up = 0; up <= kImportLibAncestors; ++up) {
                    std::error_code e2;
                    const fs::path cand = anc / fs::path(*rel);
                    if (fs::is_regular_file(cand, e2) && !e2) {
                        file = fs::canonical(cand, e2);
                        if (!e2) {
                            ec.clear();
                            break;
                        }
                    }
                    if (!anc.has_parent_path() || anc.parent_path() == anc) break;
                    anc = anc.parent_path();
                }
            }
            if (ec) {
                // v0.4.7 (P-3): search -I <dir>, JOT_LIB_PATH env var, and bundled <exe_dir>{,/..}
                auto try_root = [&](const fs::path& base) -> bool {
                    if (base.empty()) return false;
                    std::error_code e2;
                    auto try_cand = [&](const fs::path& cand) -> bool {
                        if (fs::is_regular_file(cand, e2) && !e2) {
                            file = fs::canonical(cand, e2);
                            if (!e2) {
                                ec.clear();
                                return true;
                            }
                        }
                        return false;
                    };
                    if (try_cand(base / fs::path(*rel))) return true;
                    if (rel->starts_with("lib/") && try_cand(base / fs::path(rel->substr(4)))) return true;
                    return false;
                };
                bool hit = false;
                for (const fs::path& d_inc : import_search_dirs()) {
                    if (try_root(d_inc)) {
                        hit = true;
                        break;
                    }
                }
                if (!hit) {
                    std::string env_str;
#ifdef _WIN32
                    char* env_buf = nullptr;
                    size_t env_sz = 0;
                    if (_dupenv_s(&env_buf, &env_sz, "JOT_LIB_PATH") == 0 && env_buf) {
                        env_str.assign(env_buf);
                        std::free(env_buf);
                    }
                    constexpr char kSep = ';';
#else
                    if (const char* env_lp = std::getenv("JOT_LIB_PATH"); env_lp && *env_lp) env_str.assign(env_lp);
                    constexpr char kSep = ':';
#endif
                    if (!env_str.empty()) {
                        const std::string_view sv(env_str);
                        for (size_t pos = 0; pos <= sv.size();) {
                            const size_t nxt = std::min(sv.find(kSep, pos), sv.size());
                            const std::string_view part = sv.substr(pos, nxt - pos);
                            if (!part.empty() && try_root(fs::path(part))) {
                                hit = true;
                                break;
                            }
                            if (nxt == sv.size()) break;
                            pos = nxt + 1;
                        }
                    }
                }
                if (!hit && rel->starts_with("lib/")) {
                    const fs::path& ed = jot_exe_dir_storage();
                    if (!ed.empty()) {
                        if (!try_root(ed) && ed.has_parent_path()) try_root(ed.parent_path());
                    }
                }
            }
            if (ec) return fail_at(d, std::format("ir.import_not_found: {}: cannot resolve @import {}", from, d.header));
            if (std::find(active.begin(), active.end(), file) != active.end()) {
                return fail_at(d, std::format("ir.import_cycle: {}: @import {} closes an import cycle", from, d.header));
            }
            if (active.size() > kImportMaxDepth) {
                return fail_at(d, std::format("ir.import_depth: {}: @import {} is nested deeper than {} levels", from, d.header, kImportMaxDepth));
            }
            if (std::find(seen.begin(), seen.end(), file) != seen.end()) continue;  // diamond: already spliced
            const bool lib_import = rel->starts_with("lib/");
            if (seen.size() == kImportMaxFiles || (!lib_import && local_files == kImportMaxLocalFiles)) {
                return fail_at(d, std::format("ir.import_limit: {}: @import {} exceeds {} imported files", from, d.header,
                                              lib_import ? kImportMaxFiles : kImportMaxLocalFiles));
            }
            if (!lib_import) ++local_files;
            seen.push_back(file);
            const auto text = read_source(file);
            if (!text) return fail_at(d, std::format("ir.import_not_found: {}: @import {}: {}", from, d.header, text.error()));
#ifndef JOT_GENESIS_ONLY
            const bool do_child_ds = !shared_sugar.empty() || desugar::needs_desugar(*text);
            const std::string child_ds = do_child_ds ? desugar::desugar_jots_with_decls(*text, shared_sugar) : std::string();
            const std::string_view child_sv = do_child_ds ? std::string_view(child_ds) : std::string_view(*text);
            if (child_sv.find_first_not_of(" \t\r\n") == std::string_view::npos) continue;  // const/enum/layout/slice-only imported file
            auto child = parse_jots(child_sv);
#else
            auto child = parse_jots(*text);
#endif
            const std::u8string fu = file.generic_u8string();
            if (!child) {
                return std::unexpected(ParseError{child.error().line, std::format("{}: {}", show(file), child.error().message), child.error().column,
                                                  std::string(fu.begin(), fu.end())});
            }
            for (Directive& c : child->directives) c.file = std::string(fu.begin(), fu.end());
            if (kernel_import) {
                std::erase_if(child->directives, [](const Directive& c) {
                    return c.name == "module" || c.name == "unit" || c.name == "cap.grant" || c.name == "axiom" || c.name == "topology" ||
                           c.name == "wave" || c.name == "silicon";
                });
            }
            for (const Directive& c : child->directives) {
                if (c.name != "import" && c.name != "const" && c.name != "type" && c.name != "fn") {
                    return fail_child(c, std::format("ir.import_bad_directive: {}: @{} is not allowed in an imported file (only @import, @const, "
                                            "@type and @fn)", show(file), c.name));
                }
            }
            active.push_back(file);
            auto rest = resolve(std::move(*child));
            active.pop_back();
            if (!rest) return std::unexpected(std::move(rest.error()));
            spliced.insert(spliced.end(), std::make_move_iterator(rest->begin()), std::make_move_iterator(rest->end()));
        }
        return own;
    }
};

}  // namespace ir_detail

// Splices the @import tree of a unit parsed from `path` (DFS post-order: dependencies before dependents, every canonical
// file once). The imported directives follow the leading @module / @cap.grant of the entry file (a file without @module
// starts with them), the entry's own directives keep their order, and no @import is left. `files` (optional) is replaced by
// the canonical paths of the imported files (empty without imports and on failure).
inline std::expected<UnitIR, ParseError> resolve_imports(UnitIR entry, const std::filesystem::path& path,
                                                         std::vector<std::filesystem::path>* files = nullptr) {
    const std::filesystem::path root = path;  // a copy: `path` may name an element of *files
    if (files) files->clear();
    if (entry.count("import") == 0) return entry;
    std::error_code ec;
    ir_detail::ImportLoader L;
    L.active.push_back(std::filesystem::canonical(root, ec));
    if (ec) return ir_detail::ImportLoader::fail("ir.import_not_found: cannot resolve the entry file's path");
    L.freestanding = ir_detail::ImportLoader::grants_freestanding(entry);
    auto own = L.resolve(std::move(entry));
    if (!own) return std::unexpected(std::move(own.error()));
    if (files) *files = std::move(L.seen);
    size_t at = 0;
    while (at < own->size() && ((*own)[at].name == "module" || (at != 0 && (*own)[at].name == "cap.grant"))) ++at;
    UnitIR out;
    out.directives = std::move(*own);
    out.directives.insert(out.directives.begin() + ptrdiff_t(at), std::make_move_iterator(L.spliced.begin()), std::make_move_iterator(L.spliced.end()));
    if (out.directives.empty()) return ir_detail::ImportLoader::fail("empty unit");
    return out;
}

// Reads, parses and fully resolves a .jots file: the result is self-contained (no @import), so .jotb, merkle_root,
// certificates and caches cover every imported file.
inline std::expected<UnitIR, ParseError> load_jots_with_imports(const std::filesystem::path& path,
                                                                std::vector<std::filesystem::path>* files = nullptr) {
    const std::filesystem::path root = path;  // a copy: `path` may name an element of *files
    if (files) files->clear();
    const auto text = ir_detail::read_source(root);
    if (!text) return std::unexpected(ParseError{0, text.error()});
#ifndef JOT_GENESIS_ONLY
    desugar::SugarDecls imported_sugar;
    if (text->find("@import") != std::string::npos) {
        std::error_code ec;
        const std::filesystem::path canon_root = std::filesystem::canonical(root, ec);
        std::vector<std::filesystem::path> visited;
        if (!ec) {
            visited.push_back(canon_root);
            ir_detail::ImportLoader::collect_imported_sugar(canon_root, *text, imported_sugar, visited);
        }
    }
    const bool do_root_ds = !imported_sugar.empty() || desugar::needs_desugar(*text);
    const std::string ds_root = do_root_ds ? desugar::desugar_jots_with_decls(*text, imported_sugar) : std::string();
    auto ir = parse_jots(do_root_ds ? std::string_view(ds_root) : std::string_view(*text));
#else
    auto ir = parse_jots(*text);
#endif
    if (!ir) return ir;
    if (ir->count("import") == 0) return ir;
#ifndef JOT_GENESIS_ONLY
    if (!imported_sugar.empty()) {
        std::error_code ec;
        ir_detail::ImportLoader L;
        L.shared_sugar = std::move(imported_sugar);
        L.active.push_back(std::filesystem::canonical(root, ec));
        if (ec) return ir_detail::ImportLoader::fail("ir.import_not_found: cannot resolve the entry file's path");
        L.freestanding = ir_detail::ImportLoader::grants_freestanding(*ir);
        auto own = L.resolve(std::move(*ir));
        if (!own) return std::unexpected(std::move(own.error()));
        if (files) *files = std::move(L.seen);
        size_t at = 0;
        while (at < own->size() && ((*own)[at].name == "module" || (at != 0 && (*own)[at].name == "cap.grant"))) ++at;
        UnitIR out;
        out.directives = std::move(*own);
        out.directives.insert(out.directives.begin() + ptrdiff_t(at), std::make_move_iterator(L.spliced.begin()), std::make_move_iterator(L.spliced.end()));
        if (out.directives.empty()) return ir_detail::ImportLoader::fail("empty unit");
        return out;
    }
#endif
    return resolve_imports(std::move(*ir), root, files);
}

// -------------------------------------------------------------------------------------
// Phase 4.3 §2.6: developer diagnostics -- "file:line:col: error: message", the source line and a caret. The one-line
// error texts (ParseError::str(), --json "error") are unchanged; this rendering is printed in addition (stderr).
// -------------------------------------------------------------------------------------
namespace ir_detail {
inline size_t diag_column(std::string_view text, std::string_view msg) {
    auto at = [](size_t p) { return p == std::string_view::npos ? size_t(0) : p + 1; };
    if (msg.find("non-printable") != std::string_view::npos) {
        for (size_t i = 0; i < text.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            if ((c < 0x20 && c != '\t') || c >= 0x7f) return i + 1;
        }
    }
    if (msg.find("brace characters") != std::string_view::npos) {
        const size_t b = text.find_first_of("{}");
        // a trailing " {" is legal: point at the first brace that is not the block opener
        if (b != std::string_view::npos && !(text[b] == '{' && b + 1 == text.find_last_not_of(" \t") + 1)) return b + 1;
    }
    if (msg.find("comments are not") != std::string_view::npos) return at(text.find("//"));
    return at(text.find_first_not_of(" \t"));
}
inline std::string path_text(const std::filesystem::path& p) {
    const std::u8string u = p.generic_u8string();
    return std::string(u.begin(), u.end());
}
}  // namespace ir_detail

inline std::string render_source_excerpt(const std::filesystem::path& file, size_t line, size_t column, std::string_view message,
                                         std::string_view token = {}) {
    std::string src_line;
    bool have = false;
    if (line != 0) {
        if (const auto text = ir_detail::read_source(file)) {
            size_t n = 1, start = 0;
            const std::string_view t = *text;
            while (n < line && start <= t.size()) {
                const size_t nl = t.find('\n', start);
                if (nl == std::string_view::npos) {
                    start = t.size() + 1;
                    break;
                }
                start = nl + 1;
                ++n;
            }
            if (n == line && start <= t.size()) {
                const size_t nl = t.find('\n', start);
                src_line = std::string(t.substr(start, nl == std::string_view::npos ? std::string_view::npos : nl - start));
                if (!src_line.empty() && src_line.back() == '\r') src_line.pop_back();
                have = true;
            }
        }
    }
    if (column == 0 && !token.empty()) {  // the caret under the named token (an operand, a type, a callee, ...)
        if (const size_t at = src_line.find(token); at != std::string::npos) column = at + 1;
    }
    if (column == 0) column = std::max<size_t>(1, ir_detail::diag_column(src_line, message));
    std::string out = line != 0 ? std::format("{}:{}:{}: error: {}\n", ir_detail::path_text(file), line, column, message)
                                : std::format("{}: error: {}\n", ir_detail::path_text(file), message);
    if (have) {
        std::string clean;
        for (char c : src_line) {
            const unsigned char u = static_cast<unsigned char>(c);
            clean.push_back(c == '\t' ? ' ' : (u < 0x20 || u >= 0x7f) ? '?' : c);
        }
        if (clean.size() > 160) clean = clean.substr(0, 160) + " ...";
        const std::string num = std::to_string(line);
        out += std::format(" {} | {}\n", num, clean);
        out += std::format(" {} | {}^\n", std::string(num.size(), ' '), std::string(std::min<size_t>(column - 1, 160), ' '));
    }
    return out;
}
// The rendering of a ParseError of a unit read from `entry` (an imported file's error names that file).
inline std::string render_parse_error(const ParseError& e, const std::filesystem::path& entry) {
    return render_source_excerpt(e.file.empty() ? entry : std::filesystem::path(e.file), e.line, e.column, e.message);
}

// -------------------------------------------------------------------------------------
// Phase S2: @const bytes <Name> = hex(<even lowercase hex>) (PHASE_S2_SPEC section 2)
// -------------------------------------------------------------------------------------
inline constexpr size_t kConstTableMaxBytes = 65536;
inline constexpr size_t kConstPoolMaxBytes = 1048576;  // laid-out tables of one unit (without the sentinel)
inline constexpr size_t kConstPoolSentinel = 8;        // zero bytes after the last table

struct ConstTable {
    std::string name;
    uint32_t offset = 0;  // in ConstPool::bytes, a multiple of 8
    uint32_t size = 0;    // declared byte length
    // Elements of `width` bytes, 0 if const.load<width> is not defined on this table.
    uint32_t elems(uint32_t width) const noexcept { return width != 0 && size >= width && size % width == 0 ? size / width : 0; }
    friend bool operator==(const ConstTable&, const ConstTable&) = default;
};

// The read-only table pool KernelCtx::const_pool names: a pure function of the IR (tables in declaration order, each
// 8-byte aligned and zero-padded, then one zero qword).
struct ConstPool {
    std::vector<ConstTable> tables;
    std::vector<uint8_t> bytes;
    const ConstTable* find(std::string_view name) const {
        for (const ConstTable& t : tables) {
            if (t.name == name) return &t;
        }
        return nullptr;
    }
    friend bool operator==(const ConstPool&, const ConstPool&) = default;
};

struct ConstError {
    std::string code;   // ir.const_invalid | ir.const_duplicate
    std::string where;
    std::string message;
};

inline bool is_const_name(std::string_view s) {
    auto alpha = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; };
    return !s.empty() && alpha(s.front()) && std::all_of(s.begin(), s.end(), [&](char c) { return alpha(c) || (c >= '0' && c <= '9'); });
}

// Parses every @const of `ir`. A pool is returned only if all declarations are valid (nullptr: no @const).
inline std::expected<std::shared_ptr<const ConstPool>, ConstError> build_const_pool(const UnitIR& ir) {
    auto pool = std::make_shared<ConstPool>();
    for (const Directive& d : ir.directives) {
        if (d.name != "const") continue;
        const std::string where = "@const " + d.header.substr(0, 48);
        auto bad = [&](std::string code, std::string msg) { return std::unexpected(ConstError{std::move(code), where, std::move(msg)}); };
        std::string_view h = d.header;
        const size_t eq = h.find(" = ");
        if (d.has_block || !d.target.empty() || !h.starts_with("bytes ") || eq == std::string_view::npos || eq < 6) {
            return bad("ir.const_invalid", "expected '@const bytes <Name> = hex(<lowercase hex>)'");
        }
        const std::string_view name = h.substr(6, eq - 6);
        if (!is_const_name(name)) return bad("ir.const_invalid", "the table name must match [A-Za-z_][A-Za-z0-9_]*");
        std::string_view hex = h.substr(eq + 3);
        if (const auto sp = ir_detail::utf8_literal_span(h); sp && eq + 3 == sp->first - 6) {  // Phase 4.3: utf8("...")
            const auto dec = ir_detail::utf8_literal_decode(h.substr(sp->first, sp->second - sp->first));
            if (!dec) return bad("ir.const_invalid", dec.error());
            if (dec->empty() || dec->size() > kConstTableMaxBytes) {
                return bad("ir.const_invalid", std::format("{} bytes: a table holds 1..{} bytes", dec->size(), kConstTableMaxBytes));
            }
            if (pool->find(name) != nullptr) return bad("ir.const_duplicate", std::format("table '{}' is declared twice", name));
            if (pool->bytes.size() + dec->size() > kConstPoolMaxBytes) {
                return bad("ir.const_invalid", std::format("the tables of this unit exceed {} bytes", kConstPoolMaxBytes));
            }
            pool->tables.push_back(ConstTable{std::string(name), uint32_t(pool->bytes.size()), uint32_t(dec->size())});
            for (const char c : *dec) pool->bytes.push_back(uint8_t(c));
            pool->bytes.resize((pool->bytes.size() + 7) & ~size_t(7), uint8_t(0));
            continue;
        }
        if (!hex.starts_with("hex(") || !hex.ends_with(")")) return bad("ir.const_invalid", "the value must be hex(<lowercase hex>) or utf8(\"<text>\")");
        hex = hex.substr(4, hex.size() - 5);
        if (hex.empty() || hex.size() % 2 != 0 || hex.size() / 2 > kConstTableMaxBytes) {
            return bad("ir.const_invalid", std::format("{} hex digits: a table holds 1..{} bytes (two digits each)", hex.size(), kConstTableMaxBytes));
        }
        auto nibble = [](char c) -> int { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; };
        if (!std::all_of(hex.begin(), hex.end(), [&](char c) { return nibble(c) >= 0; })) {
            return bad("ir.const_invalid", "only the digits [0-9a-f] are canonical");
        }
        if (pool->find(name) != nullptr) return bad("ir.const_duplicate", std::format("table '{}' is declared twice", name));
        const size_t n = hex.size() / 2;
        if (pool->bytes.size() + n > kConstPoolMaxBytes) {
            return bad("ir.const_invalid", std::format("the tables of this unit exceed {} bytes", kConstPoolMaxBytes));
        }
        pool->tables.push_back(ConstTable{std::string(name), uint32_t(pool->bytes.size()), uint32_t(n)});
        for (size_t i = 0; i < n; ++i) pool->bytes.push_back(uint8_t((nibble(hex[2 * i]) << 4) | nibble(hex[2 * i + 1])));
        pool->bytes.resize((pool->bytes.size() + 7) & ~size_t(7), uint8_t(0));
    }
    if (pool->tables.empty()) return std::shared_ptr<const ConstPool>{};
    pool->bytes.resize(pool->bytes.size() + kConstPoolSentinel, uint8_t(0));
    return std::shared_ptr<const ConstPool>(std::move(pool));
}

// -------------------------------------------------------------------------------------
// UnitIR <-> .jotb  (little endian; strict, canonical, bijective)
//
//   file  := "JOTB" u16 version(=1) u16 reserved(=0) u32 ndir dir*
//   dir   := str name  str target  str header  u8 has_block  u32 n  stmt*n
//   stmt  := str head  u8 has_block  u32 n  stmt*n
//   str   := u32 len  byte*len
// -------------------------------------------------------------------------------------
inline constexpr uint16_t kJotbVersion = 1;

namespace ir_detail {

struct Writer {
    std::vector<uint8_t>& out;
    void u8(uint8_t v) { out.push_back(v); }
    void u16(uint16_t v) {
        u8(uint8_t(v));
        u8(uint8_t(v >> 8));
    }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) u8(uint8_t(v >> (8 * i)));
    }
    void str(std::string_view s) {
        u32(static_cast<uint32_t>(s.size()));
        out.insert(out.end(), s.begin(), s.end());
    }
    void body(const std::vector<Stmt>& v) {
        u32(static_cast<uint32_t>(v.size()));
        for (const Stmt& s : v) {
            str(s.head);
            u8(s.has_block ? 1 : 0);
            body(s.body);
        }
    }
};

struct Reader {
    std::span<const uint8_t> in;
    size_t pos = 0;
    std::string err{};

    bool fail(std::string m) {
        if (err.empty()) err = std::format("offset {}: {}", pos, m);
        return false;
    }
    bool u8(uint8_t& v) {
        if (pos + 1 > in.size()) return fail("truncated");
        v = in[pos++];
        return true;
    }
    bool u16(uint16_t& v) {
        if (pos + 2 > in.size()) return fail("truncated");
        v = uint16_t(in[pos] | (in[pos + 1] << 8));
        pos += 2;
        return true;
    }
    bool u32(uint32_t& v) {
        if (pos + 4 > in.size()) return fail("truncated");
        v = uint32_t(in[pos]) | (uint32_t(in[pos + 1]) << 8) | (uint32_t(in[pos + 2]) << 16) |
            (uint32_t(in[pos + 3]) << 24);
        pos += 4;
        return true;
    }
    bool str(std::string& s) {
        uint32_t n = 0;
        if (!u32(n)) return false;
        if (n > in.size() - pos) return fail("string length exceeds input");
        s.assign(reinterpret_cast<const char*>(in.data() + pos), n);
        pos += n;
        return true;
    }
    bool flag(bool& b) {
        uint8_t v = 0;
        if (!u8(v)) return false;
        if (v > 1) return fail("block flag must be 0 or 1");
        b = (v == 1);
        return true;
    }
    bool body(std::vector<Stmt>& v, size_t depth) {
        uint32_t n = 0;
        if (!u32(n)) return false;
        if (n > 0 && depth > kMaxNesting) return fail("nesting depth exceeds limit");
        // Each statement needs at least 9 bytes: bounds the allocation by the input size.
        if (n > (in.size() - pos) / 9) return fail("statement count exceeds input");
        v.resize(n);
        for (Stmt& s : v) {
            if (!str(s.head) || !flag(s.has_block) || !body(s.body, depth + 1)) return false;
        }
        return true;
    }
};

}  // namespace ir_detail

inline std::vector<uint8_t> serialize_jotb(const UnitIR& ir) {
    std::vector<uint8_t> out;
    ir_detail::Writer w{out};
    w.u8('J');
    w.u8('O');
    w.u8('T');
    w.u8('B');
    w.u16(kJotbVersion);
    w.u16(0);
    w.u32(static_cast<uint32_t>(ir.directives.size()));
    for (const Directive& d : ir.directives) {
        w.str(d.name);
        w.str(d.target);
        w.str(d.header);
        w.u8(d.has_block ? 1 : 0);
        w.body(d.body);
    }
    return out;
}

inline std::expected<UnitIR, std::string> deserialize_jotb(std::span<const uint8_t> bytes) {
    ir_detail::Reader r{bytes};
    uint8_t m[4] = {};
    for (uint8_t& c : m) {
        if (!r.u8(c)) return std::unexpected(r.err);
    }
    if (m[0] != 'J' || m[1] != 'O' || m[2] != 'T' || m[3] != 'B') return std::unexpected(std::string("bad magic"));
    uint16_t version = 0, reserved = 0;
    if (!r.u16(version) || !r.u16(reserved)) return std::unexpected(r.err);
    if (version != kJotbVersion) return std::unexpected(std::format("unsupported .jotb version {}", version));
    if (reserved != 0) return std::unexpected(std::string("reserved field must be zero"));
    uint32_t ndir = 0;
    if (!r.u32(ndir)) return std::unexpected(r.err);
    if (ndir > (bytes.size() - r.pos) / 17) return std::unexpected(std::string("directive count exceeds input"));
    UnitIR ir;
    ir.directives.resize(ndir);
    for (Directive& d : ir.directives) {
        if (!r.str(d.name) || !r.str(d.target) || !r.str(d.header) || !r.flag(d.has_block) || !r.body(d.body, 1)) {
            return std::unexpected(r.err);
        }
    }
    if (r.pos != bytes.size()) return std::unexpected(std::format("{} trailing bytes", bytes.size() - r.pos));
    if (auto v = validate_canonical(ir); !v) return std::unexpected(v.error());
    return ir;
}

// -------------------------------------------------------------------------------------
// Merkle hash of the IR graph: H(stmt) = SHA256(0x01 | head | block | n | H(child)...)
// -------------------------------------------------------------------------------------
namespace ir_detail {
inline void hash_str(Sha256& h, std::string_view s) {
    h.update_u32(static_cast<uint32_t>(s.size()));
    h.update(s);
}
inline Digest merkle_stmt(const Stmt& s) {
    std::vector<Digest> kids;
    kids.reserve(s.body.size());
    for (const Stmt& c : s.body) kids.push_back(merkle_stmt(c));
    Sha256 h;
    h.update_u8(0x01);
    hash_str(h, s.head);
    h.update_u8(s.has_block ? 1 : 0);
    h.update_u32(static_cast<uint32_t>(kids.size()));
    for (const Digest& k : kids) h.update(k);
    return h.finish();
}
}  // namespace ir_detail

inline Digest merkle_directive(const Directive& d) {
    std::vector<Digest> kids;
    kids.reserve(d.body.size());
    for (const Stmt& c : d.body) kids.push_back(ir_detail::merkle_stmt(c));
    Sha256 h;
    h.update_u8(0x02);
    ir_detail::hash_str(h, d.name);
    ir_detail::hash_str(h, d.target);
    ir_detail::hash_str(h, d.header);
    h.update_u8(d.has_block ? 1 : 0);
    h.update_u32(static_cast<uint32_t>(kids.size()));
    for (const Digest& k : kids) h.update(k);
    return h.finish();
}

inline Digest merkle_root(const UnitIR& ir) {
    Sha256 h;
    h.update_u8(0x03);
    h.update("JOTB/1");
    h.update_u32(static_cast<uint32_t>(ir.directives.size()));
    for (const Directive& d : ir.directives) h.update(merkle_directive(d));
    return h.finish();
}

// =====================================================================================
// Shared kernel ABI vocabulary (pure data layout; no code paths)
// =====================================================================================
namespace abi {

// Read-only data pool handed to kernels in a register (never embedded in the
// instruction stream, so 100% of a code unit is decodable instructions).
struct alignas(64) JotRodata {
    int32_t lane_iota[8];           // [0,1,...,7]   -> lane masks via vpcmpgtd
    uint8_t reserved[32];           // zero
    uint8_t compress_lut[256][8];   // mask m -> ascending indices of set bits, zero filled
};
static_assert(sizeof(JotRodata) == 2112);
static_assert(offsetof(JotRodata, compress_lut) == 64);

inline constexpr int32_t kIotaOffset = 0;
inline constexpr int32_t kLutOffset = 64;

inline constexpr JotRodata build_rodata() {
    JotRodata r{};
    for (int i = 0; i < 8; ++i) r.lane_iota[i] = i;
    for (int m = 0; m < 256; ++m) {
        int k = 0;
        for (int b = 0; b < 8; ++b) {
            if (m & (1 << b)) r.compress_lut[m][k++] = static_cast<uint8_t>(b);
        }
    }
    return r;
}

inline constexpr JotRodata kRodata = build_rodata();

// Argument block for filter_gt_f32_raw: keeps all four Win64 argument slots in GPRs
// (rcx=N, rdx=A, r8=out, r9=&ctx) -- no stack argument reads, no float in slot 3.
struct FilterCtx {
    float thr;
    uint32_t reserved;
    const JotRodata* rodata;
};
static_assert(sizeof(FilterCtx) == 16);
static_assert(offsetof(FilterCtx, thr) == 0);
static_assert(offsetof(FilterCtx, rodata) == 8);

// Generic argument block for template-free `uop.lower(wave_ssa)` units (Phase 1). The
// four Win64 argument slots stay in volatile GPRs (rcx, rdx, r8, r9 = &ctx); EVERY @wave
// parameter is additionally mirrored here in @axiom signature order, so the generic
// compiler can rematerialize any parameter from immutable caller memory instead of
// spilling (a pure unit never stores to the context: it is not a region_mut).
//   offset 0          rodata (lane_iota / compress_lut pool)
//   offset 8 + 8*i    parameter i (u64 value, pointer, or f32 bit pattern in the low dword)
// Phase 2.4 (PHASE_2_4_SPEC sections 2-3) appends the capability / watchdog block AFTER the
// first cache line, so every Phase 1 .. 2.3 offset (rodata @0, arg[0..6] @8..56) is unchanged:
//   offset 64         watchdog_flag   (always a readable u64: a static zero or SupervisoryWatchdog::flag)
//   offset 72         cap_ctx         (host CapContext of ffi_call_wave_supervised, nullptr otherwise)
//   offset 80 + 8*i   cap_args[0..3]  (the only slots a capability unit stores before `call __jot_cap_gate`)
//   offset 112 + 24*i region_bounds[0..7] (live region arguments: base, bytes, writable)
//   offset 304        region_count
//   offset 312        const_pool      (Phase S2: the unit's @const tables, nullptr without any; read only by const.load)
struct alignas(64) KernelCtx {
    struct RegionBound {
        uintptr_t base = 0;
        size_t bytes = 0;
        bool writable = false;
    };
    const JotRodata* rodata;
    uint64_t arg[7];
    // ---- Phase 2.4: capability-gated I/O + supervisory watchdog (offset >= 64) ----------
    const uint64_t* watchdog_flag = nullptr;
    void* cap_ctx = nullptr;
    uint64_t cap_args[4] = {};
    RegionBound region_bounds[8] = {};
    uint32_t region_count = 0;
    uint32_t reserved0 = 0;
    // ---- Phase S2: read-only @const table pool (fills the last 8 bytes: sizeof stays 320) ----
    const uint8_t* const_pool = nullptr;
};
static_assert(sizeof(KernelCtx::RegionBound) == 24);
static_assert(offsetof(KernelCtx, rodata) == 0);
static_assert(offsetof(KernelCtx, arg) == 8);
inline constexpr size_t kKernelCtxMaxArgs = 12;     // Phase 4.3: 7 -> 12 (arg[7..11] in the KernelCtxExt tail)
inline constexpr size_t kKernelCtxCoreArgs = 7;     // arg[0..6] inside the 320-byte KernelCtx
inline constexpr int32_t kCtxArgOffset = 8;
inline constexpr int32_t kCtxArgExtOffset = 320;    // Phase 4.3: arg[7 + k] at ctx + 320 + 8k (KernelCtxExt only)
inline constexpr size_t kKernelCtxExtBytes = 384;   // KernelCtx + arg_ext[5] + 24 reserved bytes (64-byte multiple)
// Byte offset of KernelCtx argument i (i < kKernelCtxMaxArgs).
constexpr int32_t ctx_arg_offset(size_t i) noexcept {
    return i < kKernelCtxCoreArgs ? kCtxArgOffset + int32_t(8 * i) : kCtxArgExtOffset + int32_t(8 * (i - kKernelCtxCoreArgs));
}
// The argument index a ctx displacement names (-1: none of the first n arguments).
constexpr int ctx_arg_index(int64_t disp, size_t n) noexcept {
    for (size_t i = 0; i < n && i < kKernelCtxMaxArgs; ++i) {
        if (disp == ctx_arg_offset(i)) return int(i);
    }
    return -1;
}
// The bytes of context a unit with n parameters may read: the KernelCtx, plus the extension tail beyond 7 arguments.
constexpr size_t kernel_ctx_bytes(size_t n) noexcept { return n > kKernelCtxCoreArgs ? kKernelCtxExtBytes : 320; }
// Phase 2.4 fixed offsets (documented ABI; the capability gate and cap.watchdog_poll() lowering use them).
inline constexpr int32_t kCtxWatchdogFlagOffset = 64;
inline constexpr int32_t kCtxCapCtxOffset = 72;
inline constexpr int32_t kCtxCapArgsOffset = 80;
inline constexpr int32_t kCtxRegionBoundsOffset = 112;
inline constexpr int32_t kCtxRegionCountOffset = 304;
inline constexpr int32_t kCtxConstPoolOffset = 312;
inline constexpr size_t kKernelCtxMaxRegions = 8;
inline constexpr size_t kKernelCtxLegacyBytes = 64;  // the Phase 1 .. 2.3 prefix (rodata + arg[7])
static_assert(offsetof(KernelCtx, watchdog_flag) == size_t(kCtxWatchdogFlagOffset));
static_assert(offsetof(KernelCtx, cap_ctx) == size_t(kCtxCapCtxOffset));
static_assert(offsetof(KernelCtx, cap_args) == size_t(kCtxCapArgsOffset));
static_assert(offsetof(KernelCtx, region_bounds) == size_t(kCtxRegionBoundsOffset));
static_assert(offsetof(KernelCtx, region_count) == size_t(kCtxRegionCountOffset));
static_assert(sizeof(KernelCtx) == 320 && alignof(KernelCtx) == 64 && offsetof(KernelCtx, const_pool) == 312 &&
              kCtxConstPoolOffset == 312);
// Phase 4.3: the context of a unit with 8..12 parameters (arg[7..11] follow the unchanged 320-byte KernelCtx).
// Phase 4.4: cap_args[4..5] of the 5- and 6-argument capability operations (cap.net_udp_send_to, cap.net_udp_recv_from,
// cap.ffi_call) live in the first two reserved words of the tail (ctx + 360, ctx + 368): every Phase 2.4 .. 4.3 offset,
// including cap_args[0..3] at ctx + 80, is unchanged, and a unit that uses such an operation gets the 384-byte context.
struct alignas(64) KernelCtxExt {
    KernelCtx base;
    uint64_t arg_ext[kKernelCtxMaxArgs - kKernelCtxCoreArgs] = {};
    uint64_t cap_args_ext[2] = {};  // Phase 4.4 (was reserved_ext[0..1])
    uint64_t reserved_ext[1] = {};
};
inline constexpr size_t kCapArgsMax = 6;
inline constexpr size_t kCapArgsCore = 4;            // cap_args[0..3] inside the 320-byte KernelCtx
inline constexpr int32_t kCtxCapArgsExtOffset = 360; // cap_args[4..5] in the KernelCtxExt tail
// Byte offset of cap_args[k] (k < kCapArgsMax).
constexpr int32_t cap_arg_offset(size_t k) noexcept {
    return k < kCapArgsCore ? 80 + int32_t(8 * k) : kCtxCapArgsExtOffset + int32_t(8 * (k - kCapArgsCore));
}
// The cap_args index an aligned 8-byte ctx displacement names (-1: none). `wide`: the unit has the 384-byte context.
constexpr int cap_arg_index(int64_t disp, bool wide) noexcept {
    for (size_t k = 0; k < (wide ? kCapArgsMax : kCapArgsCore); ++k) {
        if (disp == cap_arg_offset(k)) return int(k);
    }
    return -1;
}
// The bytes of context a unit with n parameters may read; `wide_caps`: it calls a capability operation with more than four
// arguments (cap_args[4..5] in the tail).
constexpr size_t kernel_ctx_bytes(size_t n, bool wide_caps) noexcept { return wide_caps ? kKernelCtxExtBytes : kernel_ctx_bytes(n); }
static_assert(sizeof(KernelCtxExt) == kKernelCtxExtBytes && offsetof(KernelCtxExt, arg_ext) == size_t(kCtxArgExtOffset) &&
              ctx_arg_offset(6) == 56 && ctx_arg_offset(7) == 320 && ctx_arg_offset(11) == 352 &&
              offsetof(KernelCtxExt, cap_args_ext) == size_t(kCtxCapArgsExtOffset) && cap_arg_offset(3) == 104 && cap_arg_offset(5) == 368);

// Argument block for gemm_micro_6x16_f32_raw(rcx = &GemmMicroCtx) -> void (Phase 1.2).
struct alignas(64) GemmMicroCtx {
    const float* A_panel;   // offset 0:  packed MR=6 x K (stride 6 floats / k, 32B-aligned)
    const float* B_panel;   // offset 8:  packed K x NR=16 (stride 16 floats / k, 32B-aligned)
    float* C_tile;          // offset 16: C output tile (row-major, ldc_bytes row stride)
    uint64_t K;             // offset 24: inner dimension (>= 1)
    uint64_t ldc_bytes;     // offset 32: row stride of C in bytes (= ldc * 4)
    float alpha;            // offset 40: scalar multiplier
    float beta;             // offset 44: C accumulation weight
    uint64_t flags;         // offset 48: bit 0 = beta_is_zero (do not read C_tile)
    uint64_t reserved;      // offset 56: must be 0
};
static_assert(sizeof(GemmMicroCtx) == 64);
static_assert(offsetof(GemmMicroCtx, A_panel) == 0);
static_assert(offsetof(GemmMicroCtx, B_panel) == 8);
static_assert(offsetof(GemmMicroCtx, C_tile) == 16);
static_assert(offsetof(GemmMicroCtx, K) == 24);
static_assert(offsetof(GemmMicroCtx, ldc_bytes) == 32);
static_assert(offsetof(GemmMicroCtx, alpha) == 40);
static_assert(offsetof(GemmMicroCtx, beta) == 44);
static_assert(offsetof(GemmMicroCtx, flags) == 48);

// Port-scheduled micro-kernel configuration emitted by jot_superopt.hpp and consumed by
// emit_gemm_micro_6x16_f32().
struct GemmSchedule {
    uint8_t k_unroll = 4;             // 1, 2, or 4
    uint8_t a_bcast_regs = 2;         // 1 (ymm2) or 2 (ping-pong ymm2/ymm3)
    uint8_t issue_order = 0;          // 0 = row-major, 1 = col-split, 2 = paired-2row
    uint16_t prefetch_a_bytes = 0;    // 0, 192, or 384 (prefetcht0 on A_panel)
    uint16_t prefetch_b_bytes = 256;  // 0, 256, or 512 (prefetcht0 on B_panel)
    bool hoist_b_loads = true;        // load B0/B1 before first A broadcast
    double predicted_cyc_per_k = 0.0;
    double predicted_flop_per_cyc = 0.0;
};

enum class KernelAbi : uint8_t {
    DotF32 = 1,
    FilterGtF32 = 2,
    ProbeAddChain = 3,
    AxpyF32 = 4,
    ClampSumF32 = 5,
    SpmvCsrF32 = 6,
    WaveGeneric = 7,  // template-free unit called through the generic gate ffi_call_wave_generic
    GemmMicro6x16F32 = 8,
    ProbeFmaLatency = 9,
    ProbeFmaThroughput = 10,
    ProbeLoadBw = 11,
};

inline const char* abi_name(KernelAbi a) {
    switch (a) {
        case KernelAbi::DotF32: return "dot_f32_raw(rcx=N, rdx=A, r8=B, r9=rodata) -> xmm0";
        case KernelAbi::FilterGtF32: return "filter_gt_f32_raw(rcx=N, rdx=A, r8=out, r9=ctx) -> rax";
        case KernelAbi::ProbeAddChain: return "probe_add_chain(rcx=iters, rdx=addend) -> rax";
        case KernelAbi::AxpyF32: return "axpy_f32_raw(rcx=N, rdx=X, r8=Y, r9=&KernelCtx{alpha}) -> void";
        case KernelAbi::ClampSumF32: return "clamp_sum_f32_raw(rcx=N, rdx=A, r9=&KernelCtx{lo, hi}) -> xmm0";
        case KernelAbi::SpmvCsrF32:
            return "spmv_csr_f32_raw(rcx=NRows, rdx=row_ptr, r8=col_idx, r9=&KernelCtx{val, X, Y}) -> void";
        case KernelAbi::WaveGeneric: return "wave_generic_raw(abi.reg_graph, r9=&KernelCtx) (ffi_call_wave_generic)";
        case KernelAbi::GemmMicro6x16F32: return "gemm_micro_6x16_f32_raw(rcx=&GemmMicroCtx) -> void";
        case KernelAbi::ProbeFmaLatency: return "probe_fma_latency(rcx=iters) -> xmm0";
        case KernelAbi::ProbeFmaThroughput: return "probe_fma_throughput(rcx=iters) -> xmm0";
        case KernelAbi::ProbeLoadBw: return "probe_load_bw(rcx=buf, rdx=bytes, r8=reps) -> xmm0";
    }
    return "?";
}

}  // namespace abi

// =====================================================================================
// Phase 2.4 capability vocabulary (PHASE_2_4_SPEC section 1; pure data, no code paths)
// =====================================================================================
// Shared by the Minimal TCB (verify_ir / verify_x64: @cap.grant lattice, `mov ecx, <op>; call
// __jot_cap_gate` sites) and the host runtime (jot_cap_io.hpp: jot_cap_dispatch). It lives here,
// next to the KernelCtx layout, so the TCB never includes the I/O runtime it constrains.
enum CapBit : uint32_t {
    kCapNone = 0,
    kCapStdio = 1u << 0,    // cap.stdio_write(Buf, %len), cap.stdio_read(Buf, %cap)
    kCapFsRead = 1u << 1,   // cap.fs_read(PathBuf, %path_len, OutBuf, %out_cap)
    kCapFsWrite = 1u << 2,  // cap.fs_write / cap.fs_write_exec(PathBuf, %path_len, DataBuf, %data_len)
    kCapClock = 1u << 3,    // cap.clock_ns()
    kCapArgs = 1u << 4,     // cap.args_copy(%idx, OutBuf, %out_cap), cap.args_count()
    kCapWatchdog = 1u << 5, // cap.watchdog_poll() (a pure load of KernelCtx::watchdog_flag: no gate call)
    // ---- Phase 4.4 (PHASE_4_4_SPEC section 1) ----
    kCapEnv = 1u << 6,      // cap.env_get(Name, %name_len, Out, %out_cap)
    kCapAlloc = 1u << 7,    // cap.arena_*: handle-based verified dynamic arenas
    kCapNet = 1u << 8,      // cap.net_*: TCP / UDP sockets (loopback-only under jot run by default)
    kCapParallel = 1u << 9, // cap.parallel_for (Phase 4.4B; the bit and its token are reserved here)
    kCapFfi = 1u << 10,     // cap.ffi_call(slot, a0, a1, a2, a3): the allowlisted sealed outbound C-FFI gate
    // ---- Phase 4.7A (PHASE_4_7_SPEC section A1); neither is admitted under proof.zero_alloc() or proof.wcet_cycles() ----
    kCapRandom = 1u << 11,  // cap.random_bytes(Out, %len): the operating system's CSPRNG
    kCapTty = 1u << 12,     // cap.tty_mode / tty_read_key / tty_size: the interactive terminal
    // ---- Phase 4.9B (PHASE_4_9B_SPEC section 2.1): freestanding Ring-0 capabilities, admitted only by --format elf-kernel ----
    kCapSerial = 1u << 13,  // cap.hal_serial_write: COM1 (16550 UART)
    kCapIrq = 1u << 14,     // cap.hal_ticks / hal_wait_irq / hal_irq_stats / hal_halt: PIT interrupt, idle wait, telemetry, shutdown
    kCapMmio = 1u << 15,    // cap.hal_port_in / hal_port_out / hal_mmio_read32 / hal_mmio_write32: allowlisted ports and MMIO
    // ---- Phase 4.10C (PHASE_4_10C_SPEC section 2.1); neither is admitted under proof.zero_alloc(), proof.wcet_cycles() or an ExePolicy ----
    kCapProc = 1u << 16,    // cap.proc_*: child processes started directly (never through a shell)
    kCapExec = 1u << 17,    // cap.exec_*: the sealed W^X loader of certified pure-unit libraries
    // ---- v0.1.2: native graphics/audio window & zero-copy read-only mmap ----
    kCapWin = 1u << 18,     // cap.win_*: native Win32/X11/headless framebuffer window, input events, PCM audio
    kCapMmap = 1u << 19,    // cap.mmap_*: sandbox-confined zero-copy read-only file mappings (> 4 GiB)
    // ---- v0.1.4: zero-trust host-to-GPU capability bridge (JOT-PTX-CERT/1 gated) ----
    kCapGpu = 1u << 20,     // cap.gpu_*: device buffer allocation, transfers, certified PTX dispatch
};
// The Phase 2.4 .. 4.3 grant lattice (six tokens); kKnownCapsMask adds the Phase 4.4 and 4.7 capabilities.
inline constexpr uint32_t kAllCapsMask = kCapStdio | kCapFsRead | kCapFsWrite | kCapClock | kCapArgs | kCapWatchdog;
// Phase 4.9B: the hosted capabilities (an operating system behind the gate: pe-exe, elf-exe, jot run, Stage 1) and the
// freestanding ones (the sealed Ring-0 HAL of --format elf-kernel) are disjoint; no output format admits both kinds.
inline constexpr uint32_t kHostedCapsMask = kAllCapsMask | kCapEnv | kCapAlloc | kCapNet | kCapParallel | kCapFfi |
                                            kCapRandom | kCapTty | kCapProc | kCapExec | kCapWin | kCapMmap | kCapGpu;
inline constexpr uint32_t kFreestandingCapsMask = kCapSerial | kCapIrq | kCapMmio;
inline constexpr uint32_t kKnownCapsMask = kHostedCapsMask | kFreestandingCapsMask;
// Capabilities that perform I/O through __jot_cap_gate (and therefore need abi.spill_frame).
inline constexpr uint32_t kIoCapsMask = kKnownCapsMask & ~uint32_t(kCapWatchdog);
inline constexpr size_t kCapTokenCount = 13;     // the hosted tokens of bits 0..12 (the Stage 1 token table)
inline constexpr size_t kCapAllTokenCount = 21;  // ... freestanding (13..15), proc/exec (16..17), win/mmap (18..19), gpu (20)
static_assert(kHostedCapsMask == 0x1F1FFFu && kKnownCapsMask == 0x1FFFFFu && (kHostedCapsMask & kFreestandingCapsMask) == 0 &&
              (kHostedCapsMask & ~uint32_t(kCapProc | kCapExec | kCapWin | kCapMmap | kCapGpu)) == (1u << kCapTokenCount) - 1 &&
              kKnownCapsMask == (1u << kCapAllTokenCount) - 1);
// Phase 4.10C + v0.1.2 + v0.1.4: capabilities an embedded ExePolicy cannot confine (mmap IS confined by SandboxFs).
inline constexpr uint32_t kUnconfinableCapsMask = kCapProc | kCapExec | kCapWin | kCapGpu;

// `mov ecx, <CapOpId>` immediately before every `call __jot_cap_gate`.
enum CapOpId : uint32_t {
    kOpStdioWrite = 1,
    kOpStdioRead = 2,
    kOpFsRead = 3,
    kOpFsWrite = 4,
    kOpClockNs = 5,
    kOpArgsCopy = 6,
    kOpArgsCount = 7,    // Phase S2: cap.args_count()
    kOpFsWriteExec = 8,  // Phase S2: cap.fs_write_exec(..): cap.fs_write + POSIX mode 0755
    // ---- Phase 4.4A (PHASE_4_4_SPEC sections 2-5); ids 1..8 keep their Phase 2.4 / S2 meaning ----
    kOpStderrWrite = 9,
    kOpEnvGet = 10,
    kOpSleepNs = 11,
    kOpFsOpen = 12,
    kOpFsFdRead = 13,
    kOpFsFdWrite = 14,
    kOpFsSeek = 15,
    kOpFsClose = 16,
    kOpFsStat = 17,
    kOpFsMkdir = 18,
    kOpFsRemove = 19,
    kOpFsReaddir = 20,
    kOpArenaCreate = 21,
    kOpArenaGrow = 22,
    kOpArenaLen = 23,
    kOpArenaRead = 24,
    kOpArenaWrite = 25,
    kOpArenaFree = 26,
    kOpNetTcpListen = 27,
    kOpNetLocalPort = 28,
    kOpNetTcpAccept = 29,
    kOpNetTcpConnect = 30,
    kOpNetSend = 31,
    kOpNetRecv = 32,
    kOpNetClose = 33,
    kOpNetUdpBind = 34,
    kOpNetUdpSendTo = 35,
    kOpNetUdpRecvFrom = 36,
    kOpFfiCall = 37,
    // ---- Phase 4.4B (PHASE_4_4_SPEC section 6) ----
    kOpParallelFor = 38,
    // ---- Phase 4.7A (PHASE_4_7_SPEC section A3) ----
    kOpRandomBytes = 39,
    kOpClockWallNs = 40,
    kOpFsSync = 41,
    kOpFsRename = 42,
    kOpFsTruncate = 43,
    kOpStdioWriteAt = 44,
    kOpFsFdReadAt = 45,
    kOpFsFdWriteAt = 46,
    kOpNetSendAt = 47,
    kOpNetRecvAt = 48,
    kOpNetPoll = 49,
    kOpNetResolve = 50,
    kOpTtyMode = 51,
    kOpTtyReadKey = 52,
    kOpTtySize = 53,
    // ---- Phase 4.7C (PHASE_4_7_SPEC section C1) ----
    kOpLastError = 54,
    // ---- Phase 4.9B (PHASE_4_9B_SPEC section 2.2): the Ring-0 HAL of --format elf-kernel ----
    kOpHalSerialWrite = 55,
    kOpHalTicks = 56,
    kOpHalWaitIrq = 57,
    kOpHalIrqStats = 58,
    kOpHalPortIn = 59,
    kOpHalPortOut = 60,
    kOpHalMmioRead32 = 61,
    kOpHalMmioWrite32 = 62,
    kOpHalHalt = 63,
    // ---- Phase 4.10C (PHASE_4_10C_SPEC sections 2.2 and 2.3) ----
    kOpProcSpawn = 64,
    kOpProcIo = 65,
    kOpProcWait = 66,
    kOpProcKill = 67,
    kOpProcClose = 68,
    kOpExecLoad = 69,
    kOpExecCall = 70,
    kOpExecFree = 71,
    // ---- v0.1.2: native window/audio, zero-copy read-only mmap & lock-free atomics ----
    kOpWinOpen = 72,
    kOpWinPresent = 73,
    kOpWinPollEvent = 74,
    kOpWinClose = 75,
    kOpWinAudioWrite = 76,
    kOpMmapOpenRo = 77,
    kOpMmapSize = 78,
    kOpMmapRead = 79,
    kOpMmapClose = 80,
    kOpAtomicAdd = 81,
    kOpAtomicCas = 82,
    // ---- v0.1.3: bare-metal Ring-3 hardware iretq + syscall/sysret capability gate ----
    kOpHalRing3Exec = 83,
    // ---- v0.1.4: zero-trust host-to-GPU capability bridge (JOT-PTX-CERT/1 gated) ----
    kOpGpuInfo = 84,
    kOpGpuAlloc = 85,
    kOpGpuUpload = 86,
    kOpGpuDownload = 87,
    kOpGpuFree = 88,
    kOpGpuDispatchPtx = 89,
    // ---- v0.2.4: bare-metal VirtIO-blk legacy PCI split-virtqueue DMA & Bochs VBE linear framebuffer ----
    kOpHalBlkRw = 90,
    kOpHalFbBlit = 91,
    // ---- v0.2.6: bare-metal VirtIO-net legacy PCI split-virtqueue RX/TX DMA ----
    kOpHalNetTx = 92,
    kOpHalNetRx = 93,
    // ---- v0.2.8: zero-libc kernel async I/O ring (Linux io_uring / Windows IOCP) ----
    kOpIoRingOpen = 94,
    kOpIoRingSubmitRead = 95,
    kOpIoRingSubmitWrite = 96,
    kOpIoRingWait = 97,
    kOpIoRingClose = 98,
    // ---- v0.3.1: fixed-buffer zero-copy registration (Linux IORING_REGISTER_BUFFERS / Windows IOCP pre-pinned) ----
    kOpIoRingRegisterBuf = 99,
    kOpIoRingSubmitFixedRead = 100,
    kOpIoRingSubmitFixedWrite = 101,
    // ---- v0.3.9: bare-metal PS/2 i8042 + COM1 non-blocking hardware input polling ----
    kOpHalInputPoll = 102,
    // ---- v0.4.8: dynamic native library FFI (@cap.grant(ffi), explicit untrusted boundary) ----
    kOpFfiOpen = 103,
    kOpFfiSym = 104,
    kOpFfiCallU64 = 105,
    kOpFfiClose = 106,
    // ---- v0.4.12: practical external FFI (up to 12 mixed int/f64/ptr args, checked region ptr, C ABI callbacks & fn ptr call) ----
    kOpFfiCallEx = 107,
    kOpFfiRegionPtr = 108,
    kOpFfiCallbackAddr = 109,
    kOpFfiCallPtr = 110,
    // v0.5.0 (P-2): executable's own absolute UTF-8 path
    kOpSelfExePath = 111,
    // v0.5.1 (M-2): unprivileged Ring-3 CPUID / XCR0 / cache-hierarchy probe (128-byte record)
    kOpCpuProbe = 112,
    // v0.5.3 (G-1): zero-trust pre-loaded PTX module, low-overhead launch (up to 16 args + VRAM offset), sync, memset32, unload
    kOpGpuLoadPtx = 113,
    kOpGpuLaunch = 114,
    kOpGpuSync = 115,
    kOpGpuMemset32 = 116,
    kOpGpuUnload = 117,
};
// The Phase 2.4 / S2 range (the standalone S1 permission mask and the Stage 1 runtime are defined over it) ...
inline constexpr uint32_t kCapOpMin = kOpStdioWrite;
inline constexpr uint32_t kCapOpMax = kOpFsWriteExec;
// ... the last CapOpId of the contiguous hosted range (the base standalone dispatchers, Stage 1) ...
inline constexpr uint32_t kCapOpExtMin = kOpStderrWrite;
inline constexpr uint32_t kCapOpHostedLast = kOpLastError;
// ... the Ring-0 HAL range, the Phase 4.10C / v0.1.2 / v0.1.4 hosted range and the last CapOpId this compiler, TCB and verifier knows. A set of
// ids needs 128 bits (CapOpSet below): `1 << id` of a uint64_t is undefined from 64 on.
inline constexpr uint32_t kCapOpHalMin = kOpHalSerialWrite;
inline constexpr uint32_t kCapOpHalLast = kOpHalHalt;
inline constexpr uint32_t kCapOpHiMin = kOpProcSpawn;
inline constexpr uint32_t kCapOpAotHiLast = kOpExecFree;  // last hi op supported by standalone zero-linker pe-exe/elf-exe
inline constexpr uint32_t kCapOpLast = kOpGpuUnload;
static_assert(kCapOpHostedLast == 54 && kCapOpHalMin == kCapOpHostedLast + 1 && kCapOpHalLast == 63 && kCapOpHiMin == 64 &&
              kCapOpAotHiLast == 71 && kCapOpLast == 117);
inline constexpr bool cap_op_is_hal(uint32_t op) noexcept {
    return (op >= kCapOpHalMin && op <= kCapOpHalLast) || op == kOpHalRing3Exec ||
           op == kOpHalBlkRw || op == kOpHalFbBlit || op == kOpHalNetTx || op == kOpHalNetRx ||
           op == kOpHalInputPoll;
}
inline constexpr bool cap_op_is_hosted(uint32_t op) noexcept {
    return (op >= kCapOpMin && op <= kCapOpHostedLast) || (op >= kCapOpHiMin && op <= kCapOpLast && !cap_op_is_hal(op));
}
// The operations a standalone executable serves from its extended state (every hosted id past the Phase 2.4 / S2 range).
inline constexpr bool cap_op_needs_ext_ctx(uint32_t op) noexcept { return op >= kCapOpExtMin && cap_op_is_hosted(op); }
static_assert([] {
    for (uint32_t op = 0; op <= kCapOpLast + 1; ++op) {
        if ((cap_op_is_hosted(op) || cap_op_is_hal(op)) != (op >= kCapOpMin && op <= kCapOpLast) || (cap_op_is_hosted(op) && cap_op_is_hal(op))) return false;
    }
    return cap_op_needs_ext_ctx(kOpProcSpawn) && !cap_op_needs_ext_ctx(kOpFsWriteExec) && !cap_op_needs_ext_ctx(kOpHalHalt);
}());
// A set of CapOpIds: bit id % 64 of word id / 64. An id outside 1..kCapOpLast is never a member and cannot be added.
struct CapOpSet {
    uint64_t w[2] = {0, 0};
    constexpr void add(uint32_t op) noexcept {
        if (op <= kCapOpLast) w[op >> 6] |= uint64_t(1) << (op & 63);
    }
    constexpr bool has(uint32_t op) const noexcept { return op <= kCapOpLast && ((w[op >> 6] >> (op & 63)) & 1) != 0; }
    constexpr bool empty() const noexcept { return (w[0] | w[1]) == 0; }
    constexpr bool operator==(const CapOpSet&) const noexcept = default;
};
static_assert(kCapOpLast < 128);

// One capability operation: its id, `cap.<name>`, the capability bits that admit it (several bits: any ONE of them,
// e.g. cap.fs_open under fs_read or fs_write) and its argument kinds:
//   'u' a u64 operand            'R' a region the host reads   'W' a region_mut the host writes (both paired with the
//   'Q' a region_mut of >= 32 B the host fills (u64[4])            following u64 length / capacity)
//   'P' a region_mut of >= 16 B the host fills (u64[2])            'X' a u64 operand or any region (cap.ffi_call: the
//                                                                       host checks it against the slot's argument policy)
// Phase 4.7A offset slices: 'r' a region the host reads / 'w' a region_mut the host writes, paired with the next TWO u64
//   arguments (offset, length): the bytes [offset, offset + length) of the region. cap_extent() below is the one definition of
//   which arguments bound a buffer and in which unit (cap.net_poll / net_resolve count records, not bytes).
// Phase 4.4B cap.parallel_for(worker_fn, count, threads, SharedIn, MutOut, extra):
//   'F' the name of a pure @fn of the unit: the code stores its worker id (a u64 constant, the index of the @fn in the
//       unit's read-only parallel worker table kParallelTable) -- never an address
//   'I' a whole region (offset 0) the workers read      'O' a whole region_mut (offset 0) the workers write
//       (no length argument: the worker's own region<T, N> / region_mut<T, N> declares the bytes it may touch)
struct CapOpInfo {
    uint32_t id;
    std::string_view name;
    uint32_t bits;
    std::string_view sig;
};
inline constexpr CapOpInfo kCapOps[] = {
    {kOpStdioWrite, "stdio_write", kCapStdio, "Ru"},
    {kOpStdioRead, "stdio_read", kCapStdio, "Wu"},
    {kOpFsRead, "fs_read", kCapFsRead, "RuWu"},
    {kOpFsWrite, "fs_write", kCapFsWrite, "RuRu"},
    {kOpClockNs, "clock_ns", kCapClock, ""},
    {kOpArgsCopy, "args_copy", kCapArgs, "uWu"},
    {kOpArgsCount, "args_count", kCapArgs, ""},
    {kOpFsWriteExec, "fs_write_exec", kCapFsWrite, "RuRu"},
    {kOpStderrWrite, "stderr_write", kCapStdio, "Ru"},
    {kOpEnvGet, "env_get", kCapEnv, "RuWu"},
    {kOpSleepNs, "sleep_ns", kCapClock, "u"},
    {kOpFsOpen, "fs_open", kCapFsRead | kCapFsWrite, "Ruu"},
    {kOpFsFdRead, "fs_fd_read", kCapFsRead, "uWu"},
    {kOpFsFdWrite, "fs_fd_write", kCapFsWrite, "uRu"},
    {kOpFsSeek, "fs_seek", kCapFsRead | kCapFsWrite, "uuu"},
    {kOpFsClose, "fs_close", kCapFsRead | kCapFsWrite, "u"},
    {kOpFsStat, "fs_stat", kCapFsRead, "RuQ"},
    {kOpFsMkdir, "fs_mkdir", kCapFsWrite, "Ru"},
    {kOpFsRemove, "fs_remove", kCapFsWrite, "Ru"},
    {kOpFsReaddir, "fs_readdir", kCapFsRead, "RuWu"},
    {kOpArenaCreate, "arena_create", kCapAlloc, "uu"},
    {kOpArenaGrow, "arena_grow", kCapAlloc, "uu"},
    {kOpArenaLen, "arena_len", kCapAlloc, "u"},
    {kOpArenaRead, "arena_read", kCapAlloc, "uuWu"},
    {kOpArenaWrite, "arena_write", kCapAlloc, "uuRu"},
    {kOpArenaFree, "arena_free", kCapAlloc, "u"},
    {kOpNetTcpListen, "net_tcp_listen", kCapNet, "uu"},
    {kOpNetLocalPort, "net_local_port", kCapNet, "u"},
    {kOpNetTcpAccept, "net_tcp_accept", kCapNet, "uu"},
    {kOpNetTcpConnect, "net_tcp_connect", kCapNet, "uuu"},
    {kOpNetSend, "net_send", kCapNet, "uRu"},
    {kOpNetRecv, "net_recv", kCapNet, "uWuu"},
    {kOpNetClose, "net_close", kCapNet, "u"},
    {kOpNetUdpBind, "net_udp_bind", kCapNet, "uu"},
    {kOpNetUdpSendTo, "net_udp_send_to", kCapNet, "uuuRu"},
    {kOpNetUdpRecvFrom, "net_udp_recv_from", kCapNet, "uWuPu"},
    {kOpFfiCall, "ffi_call", kCapFfi, "uXXXX"},
    {kOpParallelFor, "parallel_for", kCapParallel, "FuuIOu"},
    {kOpRandomBytes, "random_bytes", kCapRandom, "Wu"},
    {kOpClockWallNs, "clock_wall_ns", kCapClock, ""},
    {kOpFsSync, "fs_sync", kCapFsWrite, "u"},
    {kOpFsRename, "fs_rename", kCapFsWrite, "RuRu"},
    {kOpFsTruncate, "fs_truncate", kCapFsWrite, "uu"},
    {kOpStdioWriteAt, "stdio_write_at", kCapStdio, "ruu"},
    {kOpFsFdReadAt, "fs_fd_read_at", kCapFsRead, "uwuu"},
    {kOpFsFdWriteAt, "fs_fd_write_at", kCapFsWrite, "uruu"},
    {kOpNetSendAt, "net_send_at", kCapNet, "uruu"},
    {kOpNetRecvAt, "net_recv_at", kCapNet, "uwuuu"},
    {kOpNetPoll, "net_poll", kCapNet, "RuWu"},
    {kOpNetResolve, "net_resolve", kCapNet, "RuWu"},
    {kOpTtyMode, "tty_mode", kCapTty, "u"},
    {kOpTtyReadKey, "tty_read_key", kCapTty, "u"},
    {kOpTtySize, "tty_size", kCapTty, "P"},
    // Phase 4.7C: any I/O capability admits it (the any-of rule), so no unit needs a grant of its own for it
    {kOpLastError, "last_error", kIoCapsMask, ""},
    // Phase 4.9B: the freestanding HAL
    {kOpHalSerialWrite, "hal_serial_write", kCapSerial, "Ru"},
    {kOpHalTicks, "hal_ticks", kCapIrq, ""},
    {kOpHalWaitIrq, "hal_wait_irq", kCapIrq, ""},
    {kOpHalIrqStats, "hal_irq_stats", kCapIrq, "Wu"},
    {kOpHalPortIn, "hal_port_in", kCapMmio, "uu"},
    {kOpHalPortOut, "hal_port_out", kCapMmio, "uuu"},
    {kOpHalMmioRead32, "hal_mmio_read32", kCapMmio, "u"},
    {kOpHalMmioWrite32, "hal_mmio_write32", kCapMmio, "uu"},
    {kOpHalHalt, "hal_halt", kCapIrq, "u"},
    // Phase 4.10C: child processes and the sealed loader
    {kOpProcSpawn, "proc_spawn", kCapProc, "RuRuRu"},
    {kOpProcIo, "proc_io", kCapProc, "uuWuu"},
    {kOpProcWait, "proc_wait", kCapProc, "uuP"},
    {kOpProcKill, "proc_kill", kCapProc, "u"},
    {kOpProcClose, "proc_close", kCapProc, "u"},
    {kOpExecLoad, "exec_load", kCapExec, "RuRu"},
    {kOpExecCall, "exec_call", kCapExec, "uWu"},
    {kOpExecFree, "exec_free", kCapExec, "u"},
    // v0.1.2: native graphics/audio, zero-copy read-only mmap, lock-free atomics
    {kOpWinOpen, "win_open", kCapWin, "Ruuuu"},
    {kOpWinPresent, "win_present", kCapWin, "uRu"},
    {kOpWinPollEvent, "win_poll_event", kCapWin, "uQ"},
    {kOpWinClose, "win_close", kCapWin, "u"},
    {kOpWinAudioWrite, "win_audio_write", kCapWin, "uRu"},
    {kOpMmapOpenRo, "mmap_open_ro", kCapMmap, "Ru"},
    {kOpMmapSize, "mmap_size", kCapMmap, "u"},
    {kOpMmapRead, "mmap_read", kCapMmap, "uuWu"},
    {kOpMmapClose, "mmap_close", kCapMmap, "u"},
    {kOpAtomicAdd, "atomic_add", kCapParallel, "Wuu"},
    {kOpAtomicCas, "atomic_cas", kCapParallel, "Wuuu"},
    // v0.1.3: bare-metal Ring-3 hardware iretq + syscall/sysret execution
    {kOpHalRing3Exec, "hal_ring3_exec", kCapIrq, "u"},
    // v0.1.4: zero-trust host-to-GPU capability bridge
    {kOpGpuInfo, "gpu_info", kCapGpu, "Q"},
    {kOpGpuAlloc, "gpu_alloc", kCapGpu, "u"},
    {kOpGpuUpload, "gpu_upload", kCapGpu, "uuRu"},
    {kOpGpuDownload, "gpu_download", kCapGpu, "uuWu"},
    {kOpGpuFree, "gpu_free", kCapGpu, "u"},
    {kOpGpuDispatchPtx, "gpu_dispatch_ptx", kCapGpu, "RuRuuu"},
    // v0.2.4: bare-metal VirtIO-blk legacy PCI split-virtqueue DMA & Bochs VBE linear framebuffer
    {kOpHalBlkRw, "hal_blk_rw", kCapMmio, "Wuuu"},
    {kOpHalFbBlit, "hal_fb_blit", kCapMmio, "Ruuu"},
    // v0.2.6: bare-metal VirtIO-net legacy PCI split-virtqueue RX/TX DMA
    {kOpHalNetTx, "hal_net_tx", kCapMmio, "Ru"},
    {kOpHalNetRx, "hal_net_rx", kCapMmio, "Wuu"},
    // v0.2.8: zero-libc kernel async I/O ring (Linux io_uring / Windows IOCP)
    {kOpIoRingOpen, "io_ring_open", kCapFsRead | kCapFsWrite, "u"},
    {kOpIoRingSubmitRead, "io_ring_submit_read", kCapFsRead, "uuWuuu"},
    {kOpIoRingSubmitWrite, "io_ring_submit_write", kCapFsWrite, "uuRuuu"},
    {kOpIoRingWait, "io_ring_wait", kCapFsRead | kCapFsWrite, "uWuuu"},
    {kOpIoRingClose, "io_ring_close", kCapFsRead | kCapFsWrite, "u"},
    // v0.3.1: fixed-buffer zero-copy registration (IORING_REGISTER_BUFFERS + IORING_OP_READ_FIXED/WRITE_FIXED)
    {kOpIoRingRegisterBuf, "io_ring_register_buf", kCapFsRead | kCapFsWrite, "uWu"},
    {kOpIoRingSubmitFixedRead, "io_ring_submit_fixed_read", kCapFsRead, "uuuuuu"},
    {kOpIoRingSubmitFixedWrite, "io_ring_submit_fixed_write", kCapFsWrite, "uuuuuu"},
    // v0.3.9: bare-metal PS/2 i8042 + COM1 non-blocking hardware input poll
    {kOpHalInputPoll, "hal_input_poll", kCapIrq, ""},
    // v0.4.8: dynamic native library FFI (@cap.grant(ffi), explicit untrusted boundary)
    {kOpFfiOpen, "ffi_open", kCapFfi, "Ru"},
    {kOpFfiSym, "ffi_sym", kCapFfi, "uRu"},
    {kOpFfiCallU64, "ffi_call_u64", kCapFfi, "uuuuu"},
    {kOpFfiClose, "ffi_close", kCapFfi, "u"},
    // v0.4.12: practical external FFI (1..12 mixed int/f64/ptr args, checked region ptr, C ABI callbacks, fn ptr call)
    {kOpFfiCallEx, "ffi_call_ex", kCapFfi, "uRuu"},
    {kOpFfiRegionPtr, "ffi_region_ptr", kCapFfi, "Wuu"},
    {kOpFfiCallbackAddr, "ffi_callback_addr", kCapFfi, "u"},
    {kOpFfiCallPtr, "ffi_call_ptr", kCapFfi, "uRuu"},
    // v0.5.0 (P-2): self executable UTF-8 path
    {kOpSelfExePath, "self_exe_path", kCapFsRead, "Wu"},
    // v0.5.1 (M-2): unprivileged Ring-3 CPUID / XCR0 / cache-hierarchy probe
    {kOpCpuProbe, "cpu_probe", kCapClock, "Wu"},
    // v0.5.3 (G-1): zero-trust pre-loaded PTX module, launch, sync, memset32, unload
    {kOpGpuLoadPtx, "gpu_load_ptx", kCapGpu, "Ru"},
    {kOpGpuLaunch, "gpu_launch", kCapGpu, "uRuuu"},
    {kOpGpuSync, "gpu_sync", kCapGpu, ""},
    {kOpGpuMemset32, "gpu_memset32", kCapGpu, "uuuu"},
    {kOpGpuUnload, "gpu_unload", kCapGpu, "u"},
};
static_assert([] {
    uint32_t id = kCapOpMin;
    for (const CapOpInfo& o : kCapOps) {
        if (o.id != id++ || o.sig.size() > abi::kCapArgsMax) return false;
    }
    return id == kCapOpLast + 1;
}());
inline constexpr const CapOpInfo* cap_op_info(uint32_t op_id) noexcept {
    return op_id >= kCapOpMin && op_id <= kCapOpLast ? &kCapOps[op_id - kCapOpMin] : nullptr;
}
inline constexpr const CapOpInfo* cap_op_info(std::string_view name) noexcept {
    for (const CapOpInfo& o : kCapOps) {
        if (o.name == name) return &o;
    }
    return nullptr;
}
// Byte length of a fixed-size written buffer kind ('Q' u64[4], 'P' u64[2]); 0 for the other kinds.
inline constexpr uint64_t cap_fixed_bytes(char kind) noexcept { return kind == 'Q' ? 32 : kind == 'P' ? 16 : 0; }

// Phase 4.7A: the bytes of buffer argument k the host may touch, [off, off + (len << shift)) of its region: `off` / `len` are
// argument indices (off < 0: the offset is 0; len < 0: the `fixed` bytes of 'Q' / 'P'). The verifier's bounds obligations, both
// dispatchers and Stage 1 use these rules, so a proof and the run-time check agree to the byte:
//   cap.net_poll(Socks, count, EventsOut, timeout): Socks = count * 16 bytes, EventsOut = count * 8 bytes
//   cap.net_resolve(Host, host_len, OutIps, max_ips): OutIps = max_ips * 8 bytes
//   cap.hal_irq_stats(Out, len): Out = len * 8 bytes (Phase 4.9B: len counts u64 slots)
//   Phase 4.10C: every length is the u64 right after its buffer and counts bytes: cap.proc_spawn(Exe, n, Argv, n, Env, n),
//   cap.proc_io(h, stream, Buf, len, timeout_ms) (the timeout bounds nothing), cap.exec_load(Image, n, Expect, n) and
//   cap.exec_call(h, CallFrame, frame_bytes); cap.proc_wait's OutStatus is a fixed u64[2]
struct CapExtent {
    int off = -1;
    int len = -1;
    unsigned shift = 0;
    uint64_t fixed = 0;
};
inline constexpr CapExtent cap_extent(uint32_t op_id, std::string_view sig, size_t k) noexcept {
    const char c = k < sig.size() ? sig[k] : '?';
    if (const uint64_t n = cap_fixed_bytes(c)) return {.fixed = n};
    if (op_id == kOpNetPoll) return {.len = 1, .shift = k == 0 ? 4u : 3u};
    if (op_id == kOpWinPresent && k == 1) return {.len = 2, .shift = 2u};       // u32 pixels (4 B each)
    if (op_id == kOpWinAudioWrite && k == 1) return {.len = 2, .shift = 1u};    // i16 PCM samples (2 B each)
    if (op_id == kOpGpuDispatchPtx && k == 2) return {.len = 3, .shift = 4u};   // u64[2] (kind, val) arg records (16 B each)
    if (op_id == kOpGpuLaunch && k == 1) return {.len = 2, .shift = 4u};       // u64[2] (kind|off<<8, val) arg records (16 B each)
    if (op_id == kOpIoRingWait && k == 1) return {.len = 2, .shift = 4u};       // u64[2] (tag, bytes_or_err) completion events (16 B each)
    if ((op_id == kOpAtomicAdd || op_id == kOpAtomicCas) && k == 0) return {.off = 1, .fixed = 8};  // aligned u64 at byte off
    if ((op_id == kOpFfiCallEx || op_id == kOpFfiCallPtr) && k == 1) return {.len = 2, .shift = 3u};  // u64[argc] args (8 B each)
    if (op_id == kOpFfiRegionPtr && k == 0) return {.off = 1, .len = 2};  // checked slice [byte_off, byte_off + byte_len)
    if (c == 'r' || c == 'w') return {.off = int(k) + 1, .len = int(k) + 2};
    return {.len = int(k) + 1, .shift = (op_id == kOpNetResolve && k == 2) || op_id == kOpHalIrqStats ? 3u : 0u};
}
static_assert([] {  // the Phase 4.10C extents, spelled out
    const auto is = [](uint32_t op, size_t k, int len, uint64_t fixed) {
        const CapExtent e = cap_extent(op, cap_op_info(op)->sig, k);
        return e.off == -1 && e.len == len && e.shift == 0 && e.fixed == fixed;
    };
    return is(kOpProcSpawn, 0, 1, 0) && is(kOpProcSpawn, 2, 3, 0) && is(kOpProcSpawn, 4, 5, 0) && is(kOpProcIo, 2, 3, 0) &&
           is(kOpProcWait, 2, -1, 16) && is(kOpExecLoad, 0, 1, 0) && is(kOpExecLoad, 2, 3, 0) && is(kOpExecCall, 1, 2, 0);
}());
// {a *_at operation, the operation on a whole buffer that it applies to the slice}; slice_base_op: 0 for every other operation
inline constexpr std::array<std::pair<uint32_t, uint32_t>, 5> kSliceOps = {{{kOpStdioWriteAt, kOpStdioWrite}, {kOpFsFdReadAt, kOpFsFdRead},
                                                                            {kOpFsFdWriteAt, kOpFsFdWrite}, {kOpNetSendAt, kOpNetSend},
                                                                            {kOpNetRecvAt, kOpNetRecv}}};
inline constexpr uint32_t slice_base_op(uint32_t op_id) noexcept {
    for (const auto& [at, base] : kSliceOps) {
        if (at == op_id) return base;
    }
    return 0;
}
static_assert([] {  // exactly the operations with an 'r' / 'w' argument, whose signatures are their base operation's plus the offset
    for (const CapOpInfo& o : kCapOps) {
        const size_t k = o.sig.find_first_of("rw");
        const CapOpInfo* b = cap_op_info(slice_base_op(o.id));
        if ((k != std::string_view::npos) != (b != nullptr)) return false;
        if (b == nullptr) continue;
        if (b->sig.size() + 1 != o.sig.size() || b->sig[k] != (o.sig[k] == 'r' ? 'R' : 'W') || b->sig.substr(0, k) != o.sig.substr(0, k) ||
            b->sig.substr(k + 1) != o.sig.substr(k + 2) || b->bits != o.bits) {
            return false;
        }
    }
    return true;
}());
inline constexpr uint64_t kNetPollMax = 64;         // cap.net_poll: sockets of one call
inline constexpr uint64_t kNetPollRead = 1, kNetPollWrite = 2, kNetPollErr = 4, kNetPollHup = 8;
inline constexpr uint64_t kNetResolveHostMax = 255;  // cap.net_resolve: bytes of a host name

// ---- Phase 4.9B (PHASE_4_9B_SPEC section 2.2): the HAL policy -----------------------------------------------------------
// One definition for the emitted Ring-0 dispatcher (jot_kernel_emit.hpp) and the verifier's reference host (jot_hybrid_verify.hpp).
inline constexpr uint64_t kHalSerialMax = 4096;   // cap.hal_serial_write: bytes of one call
inline constexpr uint64_t kHalStatsSlots = 8;     // cap.hal_irq_stats: u64 slots
inline constexpr uint64_t kHalDenied = ~uint64_t(0);
inline constexpr uint64_t kHalBootMagic = 0x4A4F544F53343942ull;  // "JOTOS49B", stats slot 7
struct HalRange {
    uint64_t first, last;  // inclusive
};
inline constexpr HalRange kHalPorts[] = {
    {0x3F8, 0x3FF}, {0x40, 0x43}, {0x20, 0x21}, {0xA0, 0xA1}, {0x70, 0x71},  // COM1 PIT PIC PIC CMOS
    {0xCF8, 0xCFF}, {0x1CE, 0x1CF},                                           // v0.1.3: PCIe config space + QEMU/Bochs VBE
};
inline constexpr HalRange kHalMmio[] = {{0xB8000, 0xB8FFF}, {0xFEE00000, 0xFEE00FFF}, {0xFEC00000, 0xFEC00FFF}};   // VGA text, LAPIC, IOAPIC
// width in {1, 2, 4} and [port, port + width) inside ONE allowed range
inline constexpr bool hal_port_allowed(uint64_t port, uint64_t width) noexcept {
    if (width != 1 && width != 2 && width != 4) return false;
    for (const HalRange& r : kHalPorts) {
        if (port >= r.first && port <= r.last && r.last - port >= width - 1) return true;
    }
    return false;
}
// a 4-byte-aligned dword inside one allowed window
inline constexpr bool hal_mmio_allowed(uint64_t phys) noexcept {
    if (phys % 4 != 0) return false;
    for (const HalRange& r : kHalMmio) {
        if (phys >= r.first && phys <= r.last) return true;
    }
    return false;
}
static_assert(hal_port_allowed(0x3F8, 1) && hal_port_allowed(0x3FC, 4) && !hal_port_allowed(0x3FD, 4) && !hal_port_allowed(0x80, 1) &&
              !hal_port_allowed(0x21, 2) && !hal_port_allowed(0x40, 3) && !hal_port_allowed(~uint64_t(0), 1) &&
              hal_mmio_allowed(0xB8FFC) && !hal_mmio_allowed(0xB9000) && !hal_mmio_allowed(0xB8001) && !hal_mmio_allowed(0x1000) &&
              hal_mmio_allowed(0xFEE00FFC) && hal_mmio_allowed(0xFEC00000) && !hal_mmio_allowed(0x1000B8000ull));
// The bounded, non-blocking HAL operations: the only gate operations besides cap.clock_ns that req proof.wcet_cycles(N) admits.
inline constexpr bool hal_op_bounded(uint32_t op_id) noexcept {
    return op_id == kOpHalTicks || op_id == kOpHalIrqStats || op_id == kOpHalPortIn || op_id == kOpHalPortOut ||
           op_id == kOpHalMmioRead32 || op_id == kOpHalMmioWrite32;
}

// The capabilities a use of an operation with `bits` under `granted` marks as used: the granted subset of an any-of set, or
// (nothing granted) the whole set, which then exceeds the grant and is reported.
inline constexpr uint32_t cap_used_bits(uint32_t bits, uint32_t granted) noexcept { return (bits & granted) != 0 ? (bits & granted) : bits; }
// An operation with more than four arguments: cap_args[4..5] in the KernelCtxExt tail.
inline constexpr bool cap_op_wide(uint32_t op_id) noexcept {
    const CapOpInfo* o = cap_op_info(op_id);
    return o != nullptr && o->sig.size() > abi::kCapArgsCore;
}

// A region argument kind ('R' 'W' 'Q' 'P' 'I' 'O' 'r' 'w'; 'X' only when it names a region) and whether the host writes it.
inline constexpr bool cap_kind_region(char kind) noexcept {
    return kind == 'R' || kind == 'W' || kind == 'Q' || kind == 'P' || kind == 'I' || kind == 'O' || kind == 'r' || kind == 'w';
}
inline constexpr bool cap_kind_read(char kind) noexcept { return kind == 'R' || kind == 'I' || kind == 'r'; }
inline constexpr bool cap_kind_written(char kind) noexcept { return kind == 'W' || kind == 'Q' || kind == 'P' || kind == 'O' || kind == 'w'; }
static_assert([] {  // every length / offset argument cap_extent() names is a u64 operand
    for (const CapOpInfo& o : kCapOps) {
        for (size_t k = 0; k < o.sig.size(); ++k) {
            if (!cap_kind_region(o.sig[k]) || o.sig[k] == 'I' || o.sig[k] == 'O') continue;
            const CapExtent e = cap_extent(o.id, o.sig, k);
            if (e.fixed == 0 && (e.len < 0 || size_t(e.len) >= o.sig.size() || o.sig[size_t(e.len)] != 'u')) return false;
            if (e.off >= 0 && (size_t(e.off) >= o.sig.size() || o.sig[size_t(e.off)] != 'u')) return false;
        }
    }
    return true;
}());

// ---- Phase 4.4B: deterministic multi-core parallel dispatch (PHASE_4_4_SPEC section 6) ----------------------------------
// cap.parallel_for(worker, count, threads, In, Out, extra) runs `worker(b_k, e_k, In, Out, extra)` on T threads and returns
// the wrapping u64 sum of the T results. The partition depends on count and T only:
//   T   = count == 0 ? 0 : min(threads == 0 ? min(hw_threads, 32) : min(threads, 32), count)
//   b_k = floor(count * k / T), e_k = floor(count * (k + 1) / T)   (exact: q*k + floor(r*k / T) with count = q*T + r)
inline constexpr uint64_t kParallelMaxThreads = 32;
inline constexpr uint64_t kParallelMaxWorkers = 64;  // distinct worker functions of one unit (kParallelTable rows)
constexpr uint64_t parallel_threads(uint64_t count, uint64_t threads, uint64_t hw_threads) noexcept {
    if (count == 0) return 0;
    uint64_t t = threads == 0 ? (hw_threads == 0 ? 1 : hw_threads) : threads;
    t = t < kParallelMaxThreads ? t : kParallelMaxThreads;
    return t < count ? t : count;
}
constexpr uint64_t parallel_bound(uint64_t count, uint64_t k, uint64_t t) noexcept {
    if (t == 0) return 0;
    const uint64_t q = count / t, r = count % t;
    return q * k + (r * k) / t;  // r, k < t <= 32: no overflow; q * k <= count
}
static_assert(parallel_bound(10, 0, 3) == 0 && parallel_bound(10, 1, 3) == 3 && parallel_bound(10, 2, 3) == 6 &&
              parallel_bound(10, 3, 3) == 10 && parallel_bound(~uint64_t(0), 31, 32) == (~uint64_t(0) / 32) * 31 + (31 * 31) / 32 &&
              parallel_threads(0, 8, 16) == 0 && parallel_threads(5, 8, 16) == 5 && parallel_threads(100, 0, 64) == 32 &&
              parallel_threads(100, 99, 4) == 32 && parallel_threads(100, 3, 4) == 3);

// ---- Phase 4.10C (PHASE_4_10C_SPEC sections 2.2 and 2.3): rules shared by the host dispatcher and the standalone runtimes ----
// Handles are cap_handle(generation, slot), slot 1..kProcSlots / 1..kExecSlots.
inline constexpr uint64_t kProcSlots = 64;
inline constexpr uint64_t kExecSlots = 32;
inline constexpr uint64_t kWinSlots = 8;
inline constexpr uint64_t kWinMaxDim = 4096;
inline constexpr uint64_t kWinMaxPixels = 16'777'216;
inline constexpr uint64_t kWinTitleMax = 256;
inline constexpr uint64_t kMmapSlots = 32;
inline constexpr uint64_t kGpuBufSlots = 32;
inline constexpr uint64_t kGpuMaxBufBytes = 64ULL << 20;
inline constexpr uint64_t kGpuMaxTotalBytes = 256ULL << 20;
inline constexpr uint64_t kGpuMaxPtxBytes = 1ULL << 20;
inline constexpr uint64_t kGpuMaxArgs = 16;
inline constexpr uint64_t kFfiLibSlots = 64;
inline constexpr uint64_t kFfiSymSlots = 512;
inline constexpr uint64_t kFfiSymNameMax = 256;
inline constexpr uint64_t kFfiMaxArgs = 12;
inline constexpr uint64_t kFfiUserCbMax = 64;
inline constexpr uint64_t kFfiCallbackModes = 4;
inline constexpr uint64_t kProcPathMax = 4095;       // cap.proc_spawn: bytes of Exe
inline constexpr uint64_t kProcPackMax = 28672;      // ... of ArgvPack and of EnvPack
inline constexpr uint64_t kProcArgsMax = 255;        // ... argv[1..] / environment entries
inline constexpr uint64_t kProcCmdMax = 32767;       // ... the quoted Windows command line with its NUL
inline constexpr uint64_t kProcTimeoutMaxMs = 86400000;  // a longer timeout_ms is clamped
inline constexpr uint32_t kProcKillCode = 137;       // the exit code of a killed child (128 + SIGKILL)
inline constexpr uint64_t kProcIoWrite = 0, kProcIoRead = 1, kProcIoReadErr = 2, kProcIoCloseStdin = 3, kProcIoPoll = 4;
inline constexpr uint64_t kProcReadyOut = 1, kProcReadyErr = 2, kProcExited = 4;
inline constexpr uint64_t kExecImageMax = 4194304;   // cap.exec_load: bytes of the whole image
inline constexpr uint64_t kExecTextMax = 524288;     // ... of its certified code
inline constexpr uint64_t kExecRodataMax = 1048576;  // ... of its read-only data
inline constexpr uint64_t kExecExpectBytes = 64;     // sha256_code || cert_digest
inline constexpr uint64_t kExecFrameBytes = 512;     // cap.exec_call: the least CallFrame
inline constexpr uint64_t kExecArgsMax = 12;
// The kind of CallFrame argument i, u64[4 + 4 * i .. + 3] = (kind, val, off_bytes, len_bytes).
//   kExecArgScalarFp: a scalar like kind 0 whose bits are an f32 / f64 (low lane). Only a System V library (jotbuild's elf-so)
//   needs the distinction: that ABI numbers integer and floating-point registers separately.
inline constexpr uint64_t kExecArgScalar = 0, kExecArgRegion = 1, kExecArgRegionMut = 2, kExecArgArena = 3, kExecArgArenaMut = 4, kExecArgScalarFp = 5;

// ---- Phase 4.6B: rules shared by the host dispatcher, the standalone runtime's emitter and the verifier's reference host ---
// A file or arena handle is (generation << 16) | slot, slot 1..64. A slot's generation starts at 1 and is incremented when the
// slot is freed, so a handle kept after its close never names the next owner of the slot.
inline constexpr unsigned kCapHandleGenShift = 16;
constexpr uint64_t cap_handle(uint64_t gen, uint64_t slot) noexcept { return (gen << kCapHandleGenShift) | slot; }
constexpr uint64_t cap_handle_slot(uint64_t handle) noexcept { return handle & 0xFFFF; }

// A path component Windows resolves to a device whatever its directory: CON, PRN, AUX, NUL, CONIN$, CONOUT$, CLOCK$, COM0..9,
// LPT0..9 (also with a superscript 1, 2 or 3), in any case, with any extension, trailing dots or spaces.
constexpr bool reserved_device_name(std::string_view comp) noexcept {
    comp = comp.substr(0, comp.find('.'));
    while (!comp.empty() && comp.back() == ' ') comp.remove_suffix(1);
    const auto is = [&](std::string_view name) {
        if (comp.size() != name.size()) return false;
        for (size_t i = 0; i < name.size(); ++i) {
            if ((comp[i] >= 'a' && comp[i] <= 'z' ? char(comp[i] - 32) : comp[i]) != name[i]) return false;
        }
        return true;
    };
    for (const std::string_view n : {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$"}) {
        if (is(n)) return true;
    }
    if (comp.size() < 4) return false;
    const std::string_view port = comp.substr(3);
    const bool digit = (port.size() == 1 && port[0] >= '0' && port[0] <= '9') || port == "\xC2\xB9" || port == "\xC2\xB2" || port == "\xC2\xB3";
    comp = comp.substr(0, 3);
    return digit && (is("COM") || is("LPT"));
}
static_assert(reserved_device_name("nul") && reserved_device_name("Com0.txt") && reserved_device_name("CONIN$ .") && reserved_device_name("lpt9 ") &&
              reserved_device_name("aux.") && !reserved_device_name("COM") && !reserved_device_name("COM10") && !reserved_device_name("console") &&
              !reserved_device_name("") && !reserved_device_name("a.nul"));

// ---- Phase 4.7C (PHASE_4_7_SPEC section C1): structured run-time error codes -------------------------------------------
// cap.last_error() -> (kind << 32) | (os_errno & 0xFFFFFFFF): the failure of the last capability operation of the calling
// unit, 0 when it succeeded. Every operation but cap.last_error() itself sets it (a success to 0); a failing cap.last_error()
// (refused permission, exhausted quota) records its own failure. The low half keeps the raw errno / GetLastError() /
// WSAGetLastError() of a failure the operating system reported, 0 for one the runtime decided itself. The host dispatcher,
// the standalone Stage 0 / Stage 1 runtimes and the verifier's model host use the same kinds.
enum CapErrKind : uint32_t {
    kErrOk = 0,
    kErrPermissionDenied = 1,  // ungranted capability, policy refusal
    kErrBadContext = 2,        // not the live KernelCtx, modified region bounds
    kErrQuotaExceeded = 3,     // max_io_ops, max_io_bytes, max_alloc_bytes, handle tables
    kErrBufferBounds = 4,      // a buffer outside every region argument (or not writable)
    kErrSandboxDenied = 5,     // path escape, symbolic link, device name, wildcard, non-loopback address
    kErrBadHandle = 6,         // invalid, closed or stale-generation handle
    kErrNotFound = 7,          // ENOENT / ERROR_FILE_NOT_FOUND / ERROR_PATH_NOT_FOUND
    kErrAccessDenied = 8,      // EACCES / EPERM / ERROR_ACCESS_DENIED
    kErrAlreadyExists = 9,     // EEXIST / ERROR_ALREADY_EXISTS / ERROR_FILE_EXISTS
    kErrTimeout = 10,          // ETIMEDOUT / EAGAIN / WSAEWOULDBLOCK / WSAETIMEDOUT, a receive that timed out
    kErrIoError = 11,          // any other operating system I/O or socket error
    kErrWatchdogTripped = 12,
    kErrFfiDenied = 13,        // unlisted slot, aliasing, alignment, re-entry
    kErrInvalidArg = 14,       // bad path length, NUL byte, bad flags / whence / count / index
};
inline constexpr uint32_t kCapErrKindCount = 15;
inline constexpr std::string_view kCapErrKindNames[kCapErrKindCount] = {
    "Ok",       "PermissionDenied", "BadContext", "QuotaExceeded", "BufferBounds",    "SandboxDenied", "BadHandle", "NotFound",
    "AccessDenied", "AlreadyExists", "Timeout",   "IoError",       "WatchdogTripped", "FfiDenied",     "InvalidArg"};
inline constexpr std::string_view cap_err_kind_name(uint32_t kind) noexcept { return kind < kCapErrKindCount ? kCapErrKindNames[kind] : "?"; }
inline constexpr uint64_t cap_err_pack(uint32_t kind, uint32_t os_errno) noexcept { return (uint64_t(kind) << 32) | os_errno; }
// The kind of an operating system error number: `win` selects the Windows / Winsock numbering, else Linux errno.
inline constexpr uint32_t cap_err_kind_of_os(uint32_t e, bool win) noexcept {
    if (win) {
        if (e == 2 || e == 3) return kErrNotFound;              // ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND
        if (e == 5) return kErrAccessDenied;                    // ERROR_ACCESS_DENIED
        if (e == 80 || e == 183) return kErrAlreadyExists;      // ERROR_FILE_EXISTS, ERROR_ALREADY_EXISTS
        if (e == 10035 || e == 10060 || e == 258) return kErrTimeout;  // WSAEWOULDBLOCK, WSAETIMEDOUT, WAIT_TIMEOUT
        return kErrIoError;
    }
    if (e == 2) return kErrNotFound;                            // ENOENT
    if (e == 1 || e == 13) return kErrAccessDenied;             // EPERM, EACCES
    if (e == 17) return kErrAlreadyExists;                      // EEXIST
    if (e == 11 || e == 110) return kErrTimeout;                // EAGAIN, ETIMEDOUT
    if (e == 40) return kErrSandboxDenied;                      // ELOOP: a symbolic link met with O_NOFOLLOW
    return kErrIoError;
}
// Every number cap_err_kind_of_os() gives a kind of its own on either system (the standalone dispatcher compares exactly these).
inline constexpr uint32_t kCapErrOsNumbers[] = {1, 2, 3, 5, 11, 13, 17, 40, 80, 110, 183, 258, 10035, 10060};
// The kind of a failure code of the host dispatcher ("cap.sandbox_denied: why" counts as "cap.sandbox_denied"). A code the OS
// caused ("cap.io_error") takes the kind of `os_errno` when there is one.
inline constexpr uint32_t cap_err_kind_of(std::string_view code, uint32_t os_errno, bool win) noexcept {
    if (const size_t colon = code.find(':'); colon != std::string_view::npos) code = code.substr(0, colon);
    if (code.starts_with("cap.")) code.remove_prefix(4);
    if (code == "permission_denied" || code == "ungranted_op" || code == "policy_denied" || code == "parallel_denied" ||
        code == "parallel_ungranted" || code == "grant") {
        return kErrPermissionDenied;
    }
    if (code == "bad_context" || code == "parallel_table") return kErrBadContext;
    if (code == "quota_exceeded" || code == "out_of_memory" || code == "handles_exhausted") return kErrQuotaExceeded;
    if (code == "buffer_bounds" || code == "arena_bounds") return kErrBufferBounds;
    if (code == "sandbox_denied" || code == "net_unreachable") return kErrSandboxDenied;
    if (code == "bad_handle") return kErrBadHandle;
    if (code == "env_missing") return kErrNotFound;
    if (code == "watchdog_tripped") return kErrWatchdogTripped;
    if (code == "ffi_denied" || code == "ffi_alias" || code == "ffi_align" || code == "reentrant") return kErrFfiDenied;
    if (code == "bad_flags" || code == "bad_seek" || code == "bad_whence" || code == "args_index" || code == "alloc_args" ||
        code == "poll_count" || code == "bad_host" || code == "bad_path") {
        return kErrInvalidArg;
    }
    if (code == "timeout") return kErrTimeout;
    if (code == "exec_digest" || code == "gpu_cert_denied") return kErrPermissionDenied;  // Phase 4.10C / v0.1.4: uncertified code denied
    if (code == "exec_alias" || code == "gpu_alias") return kErrFfiDenied;
    if (code == "proc_args" || code == "proc_stream" || code == "exec_expect" || code == "exec_image" || code == "exec_cert" ||
        code == "exec_frame" || code == "win_args" || code == "atomic_align" || code == "gpu_args") {
        return kErrInvalidArg;
    }
    return os_errno != 0 ? cap_err_kind_of_os(os_errno, win) : kErrIoError;
}
static_assert(cap_err_kind_of("cap.sandbox_denied: '..' component", 0, false) == kErrSandboxDenied &&
              cap_err_kind_of("cap.io_error", 2, false) == kErrNotFound && cap_err_kind_of("cap.io_error", 183, true) == kErrAlreadyExists &&
              cap_err_kind_of("cap.io_error", 0, true) == kErrIoError && cap_err_kind_of("cap.reentrant", 0, true) == kErrFfiDenied);

// The capability bits an operation requires (any one of them; kCapNone for an id outside 1..kCapOpLast: never granted).
inline constexpr uint32_t required_cap_bit(uint32_t op_id) noexcept {
    const CapOpInfo* o = cap_op_info(op_id);
    return o ? o->bits : uint32_t(kCapNone);
}

inline constexpr const char* cap_op_name(uint32_t op_id) noexcept {
    const CapOpInfo* o = cap_op_info(op_id);
    return o ? o->name.data() : "?";
}

// @cap.grant(...) tokens, in bit order.
inline constexpr std::string_view kCapTokens[kCapAllTokenCount] = {"stdio", "fs_read", "fs_write", "clock",    "args", "watchdog",
                                                                   "env",   "alloc",   "net",      "parallel", "ffi",  "random",
                                                                   "tty",   "serial",  "irq",      "mmio",     "proc", "exec",
                                                                   "win",   "mmap",    "gpu"};

// "none" or the granted tokens joined by ", " (bit order).
inline std::string cap_mask_text(uint32_t caps) {
    if ((caps & kKnownCapsMask) == 0) return "none";
    std::string out;
    for (size_t i = 0; i < kCapAllTokenCount; ++i) {
        if ((caps >> i) & 1u) {
            if (!out.empty()) out += ", ";
            out += kCapTokens[i];
        }
    }
    return out;
}

// Name of the canonical capability gate span (the final FunctionSpan of a capability unit's buffer).
inline constexpr std::string_view kCapGateSpanName = "__jot_cap_gate";
inline constexpr uint32_t kCapGateBytes = 24;      // 16-byte stub + 8-byte sealed pointer slot
inline constexpr uint32_t kCapGateSlotOffset = 16; // slot offset inside the gate
inline constexpr uint32_t kCapGateFrameBytes = 40; // sub rsp, 40: 32 B Win64 home space + 8 B alignment

}  // namespace jot
