// Milestone 0.1, Win64 / AVX2. Only the two unmodified example kernels are run.
#include "jot_runtime_win64.hpp"
#include "jot_x64_encoder.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <random>
#include <source_location>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace jot;
using Bytes = std::vector<uint8_t>;
using View = std::span<const uint8_t>;
using abi::KernelAbi;

void check(bool ok, std::string_view what, std::source_location site = std::source_location::current()) {
    if (!ok) throw std::runtime_error(std::format("line {}: {}", site.line(), what));
}

template <typename T>
T require(std::expected<T, std::string> result) {
    if (!result) throw std::runtime_error(result.error());
    return std::move(*result);
}

UnitIR parse(std::string_view source) {
    auto ir = parse_jots(source);
    if (!ir) throw std::runtime_error(ir.error().str());
    return std::move(*ir);
}

struct Example {
    std::string source;
    UnitIR ir;
    KernelAbi kind;
    std::string_view root;
};

Example example(const char* name, KernelAbi kind, std::string_view root) {
    auto path = std::filesystem::path(__FILE__).parent_path().parent_path() / "examples" / name;
    std::ifstream file(path, std::ios::binary);
    check(file.is_open(), std::format("cannot open {}", path.string()));
    std::string source(std::istreambuf_iterator<char>{file}, {});
    auto ir = parse(source);
    return {std::move(source), std::move(ir), kind, root};
}

// Inaccessible pages on both sides, so the same decoder input can be
// replayed against either boundary, including zero-length spans.
class Guarded {
public:
    explicit Guarded(size_t bytes) {
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        const size_t page = info.dwPageSize;
        capacity_ = ((bytes + page - 1) / page) * page;
        region_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, capacity_ + 2 * page,
                                                     MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        if (!region_) throw std::runtime_error(win32_error("VirtualAlloc"));
        base_ = region_ + page;
        DWORD old = 0;
        if (!VirtualProtect(region_, page, PAGE_NOACCESS, &old) ||
            !VirtualProtect(base_ + capacity_, page, PAGE_NOACCESS, &old)) {
            const auto error = win32_error("VirtualProtect");
            VirtualFree(region_, 0, MEM_RELEASE);
            throw std::runtime_error(error);
        }
    }
    Guarded(const Guarded&) = delete;
    Guarded& operator=(const Guarded&) = delete;
    ~Guarded() { VirtualFree(region_, 0, MEM_RELEASE); }

    View copy(View src, bool at_start = false) {
        auto* dst = last(src.size());
        if (at_start) dst = base_;
        if (!src.empty()) std::memcpy(dst, src.data(), src.size());
        return {dst, src.size()};
    }
    float* floats(size_t n) { return reinterpret_cast<float*>(last(n * sizeof(float))); }

private:
    uint8_t* last(size_t bytes) {
        check(bytes <= capacity_, "test buffer too small");
        return base_ + (capacity_ - bytes);
    }
    uint8_t* region_;
    uint8_t* base_;
    size_t capacity_;
};

// 1. Protocol, known-answer hashes and strict binary decoding.
void test_codec(const Example& e) {
    auto bytes = serialize_jotb(e.ir);
    const auto decoded = require(deserialize_jotb(bytes));
    const auto text = format_jots(decoded);
    check(text == e.source && decoded == e.ir && parse(text) == e.ir, "byte-exact .jots round trip");
    check(serialize_jotb(decoded) == bytes, "byte-exact .jotb round trip");
    const auto root = merkle_root(e.ir);
    check(to_hex(root) == e.root && merkle_root(decoded) == root && merkle_root(parse(text)) == root,
          "example Merkle root");

    Guarded buf(bytes.size());
    for (size_t n = 0; n < bytes.size(); ++n) {
        check(!deserialize_jotb(buf.copy(View(bytes).first(n))), std::format("accepted truncated .jotb at {}", n));
    }
    bytes.push_back(0);
    check(!deserialize_jotb(bytes), "accepted trailing byte");
}

void test_bad_binary() {
    // A minimal independent wire fixture. Offsets refer to the JOTB/1 layout.
    const Bytes valid{
        'J', 'O', 'T', 'B', 1, 0, 0, 0, 1, 0, 0, 0,    // header
        1, 0, 0, 0, 'd', 0, 0, 0, 0, 1, 0, 0, 0, 'h',  // name, target, header
        1, 1, 0, 0, 0,                                  // block, one statement
        1, 0, 0, 0, 's', 0, 0, 0, 0, 0                 // statement, no children
    };
    check(format_jots(require(deserialize_jotb(valid))) == "@d h {\n  s\n}\n", "wire fixture");
    struct Mutation { size_t offset; uint8_t value; };
    for (auto [offset, value] : std::initializer_list<Mutation>{
             {0, 0}, {4, 2}, {6, 1}, {7, 1}, {16, 'D'}, {25, ' '}, {26, 2}, {26, 0},
             {35, '@'}, {35, '{'}, {35, '\t'}, {35, 0xff}, {36, 2}}) {
        auto bad = valid;
        bad.at(offset) = value;
        check(!deserialize_jotb(bad), std::format("accepted invalid .jotb field at {}", offset));
    }
    for (size_t offset : {8, 12, 17, 21, 27, 31, 37}) {
        auto bad = valid;
        std::memset(bad.data() + offset, 0xff, 4);
        check(!deserialize_jotb(bad), std::format("accepted oversized length/count at {}", offset));
    }
    for (auto head : {"", "two  spaces", "a//b", "trailing "}) {
        auto ir = parse("@d {\n  s\n}\n");
        ir.directives.front().body.front().head = head;
        check(!deserialize_jotb(serialize_jotb(ir)), "accepted non-canonical statement");
    }

    std::mt19937 rng(0x4a4f5442);
    Guarded buf(256);
    for (size_t i = 0; i < 4096; ++i) {
        // Mix arbitrary bytes with valid headers and mutations deeper in the tree.
        Bytes input(rng() % 257);
        for (auto& b : input) b = static_cast<uint8_t>(rng());
        if (i % 3 == 1 && input.size() >= 12) std::copy_n(valid.begin(), 12, input.begin());
        if (i % 3 == 2) {
            input = valid;
            input[rng() % input.size()] ^= static_cast<uint8_t>(1u << (rng() % 8));
        }
        auto ir = deserialize_jotb(buf.copy(input));
        check(ir == deserialize_jotb(buf.copy(input, true)), "position-dependent .jotb decode");
        if (ir) {
            check(serialize_jotb(*ir) == input && parse(format_jots(*ir)) == *ir, "unstable accepted .jotb");
        } else {
            check(!ir.error().empty(), "missing .jotb diagnostic");
        }
    }
}

// 2. Check the specific rejection reason, so a malformed fixture or missing
// epilogue cannot accidentally satisfy an unrelated negative test.
bool reports(const VerificationCertificate& cert, std::string_view code) {
    return !cert.verified && std::ranges::any_of(cert.diagnostics, [&](const auto& d) { return d.code == code; });
}

void test_bad_ir(const Example& e, View code) {
    auto reject = [&](std::string_view needle, std::string_view replacement, std::string_view diagnostic) {
        auto text = e.source;
        if (replacement.empty()) {
            // Remove complete lines, including both bounds in the filter loop.
            std::istringstream input(e.source);
            text.clear();
            for (std::string line; std::getline(input, line);) {
                if (!line.contains(needle)) text += line + '\n';
            }
        } else {
            const auto pos = text.find(needle);
            check(pos != std::string::npos, needle);
            text.replace(pos, needle.size(), replacement);
        }
        check(text != e.source, needle);
        const auto bad = parse(text);
        const auto cert = certify_unit(bad, code);
        check(!verify_ir(bad).ok && reports(cert, diagnostic) && certificate_intact(cert), diagnostic);
    };
    reject("@cap.grant(none)", "", "ir.missing_directive");
    reject("@cap.grant(none)", "@cap.grant(io)", "ir.cap_grant");
    reject("req region.disjoint", "", "ir.disjoint_missing");
    reject("proof.align(A, 32)", "proof.align(A, 16)", "ir.align_insufficient");
    reject("proof.terminates", "", "ir.loop_terminates_missing");
    reject("proof.affine_bounds", "", "ir.loop_affine_missing");
    reject(kHostSiliconTarget, "x86_64.other", "ir.silicon_target");
    reject("clobber(rax", "clobber(rbx", "ir.abi_nonvolatile");
    reject("ymm0..ymm5", "ymm0..ymm6", "ir.abi_nonvolatile");
}

ExecutableUnit test_unit(const Example& e) {
    auto k = require(compile_unit(e.ir));
    const auto irc = verify_ir(e.ir);
    check(irc.ok && irc.contract.min_align == 32 && k.abi == e.kind, "IR contract");
    const auto cert = certify_unit(e.ir, k.code);
    check(cert.verified && certificate_intact(cert) && cert.diagnostics.empty(), "positive certification");
    check(cert.sha256_code == sha256(k.code) && cert.sha256_ir == merkle_root(e.ir), "certificate hashes");
    check(k.hot_loop_offset % 64 == 0 && cert.listing.size() == k.provenance.size(), "kernel layout");
    for (size_t i = 0; i < cert.listing.size(); ++i) {
        check(cert.listing[i].offset == k.provenance[i].pc_offset, "provenance PC");
    }
    test_bad_ir(e, k.code);
    auto unit = require(ExecutableUnit::load(k.code, cert, k.abi, irc.contract.min_align));
    MEMORY_BASIC_INFORMATION info{};
    check(unit.loaded() && VirtualQuery(unit.address(), &info, sizeof(info)) == sizeof(info) &&
              info.Protect == PAGE_EXECUTE_READ && unit.code_hash() == cert.sha256_code,
          "verified RX mapping");
    auto tampered = cert;
    tampered.sha256_code[0] ^= 1;
    check(!certificate_intact(tampered) && !ExecutableUnit::load(k.code, tampered, k.abi, 32), "changed certificate");
    k.code.front() ^= 1;
    check(!ExecutableUnit::load(k.code, cert, k.abi, 32), "changed code");
    return unit;
}

void test_bad_code() {
    // Verification only. No synthetic, truncated or fuzzed instruction stream
    // is ever used as a function pointer or submitted to the loader.
    auto reject = [](const Bytes& bytes, std::string_view diagnostic) {
        const auto cert = verify_machine_code(bytes);
        if (!reports(cert, diagnostic)) {
            throw std::runtime_error(std::format("expected {} for [{}]", diagnostic, to_hex(bytes)));
        }
    };
    auto instruction = [&](Bytes bytes, std::string_view diagnostic) {
        bytes.push_back(0xc3);
        reject(bytes, diagnostic);
    };
    instruction({0x62, 0xf1, 0x7c, 0x48, 0x58, 0xc0}, "hazard.evex");
    for (auto op : {0x05, 0x34}) instruction({0x0f, uint8_t(op)}, "hazard.syscall");
    for (auto op : {0x06, 0x07, 0x08, 0x09, 0x30, 0x32, 0x35}) {
        instruction({0x0f, uint8_t(op)}, "hazard.privileged");
    }
    for (auto op : {0x00, 0x01}) instruction({0x0f, uint8_t(op), 0x00}, "hazard.privileged");
    for (auto op : {0xf4, 0xfa, 0xfb}) instruction({uint8_t(op)}, "hazard.privileged");
    for (auto op : {0xec, 0xed, 0xee, 0xef}) instruction({uint8_t(op)}, "hazard.io");
    instruction({0x0f, 0x0b}, "hazard.trap");
    instruction({0x0f, 0x31}, "hazard.timer");
    instruction({0x0f, 0xa2}, "hazard.serializing");
    instruction({0xcc}, "hazard.int");
    instruction({0xcd, 0x03}, "hazard.int");
    instruction({0xce}, "hazard.int");
    instruction({0x0f, 0xae, 0x38}, "hazard.rowhammer");
    instruction({0x66, 0x0f, 0xae, 0x38}, "hazard.rowhammer");
    instruction({0x66, 0x0f, 0xae, 0x30}, "hazard.rowhammer");
    for (auto modrm : {0xd0, 0xe0, 0x10, 0x18, 0x20, 0x28}) {
        instruction({0xff, uint8_t(modrm)}, "hazard.indirect_branch");
    }
    for (auto op : {0x50, 0x58, 0x9c, 0x9d, 0xc9}) instruction({uint8_t(op)}, "abi.stack");
    instruction({0xff, 0x30}, "abi.stack");
    instruction({0xe8, 0, 0, 0, 0}, "abi.call");
    instruction({0x48, 0x8b, 0x05, 0, 0, 0, 0}, "decode.rip_relative");
    for (auto modrm : {0x10, 0x18}) instruction({0x0f, 0xae, uint8_t(modrm)}, "abi.mxcsr");
    for (auto reg : {3, 4, 5, 6, 7, 12, 13, 14, 15}) {
        // mov r64, rax (ModRM.rm + REX.B)
        instruction({uint8_t(0x48 | (reg >> 3)), 0x89, uint8_t(0xc0 | (reg & 7))}, "abi.nonvolatile_reg");
    }
    for (int reg = 6; reg <= 15; ++reg) {
        // vxorps xmmN, xmm0, xmm0 (ModRM.reg + inverted VEX.R)
        instruction({0xc5, uint8_t(reg < 8 ? 0xf8 : 0x78), 0x57, uint8_t(0xc0 | ((reg & 7) << 3))},
                    "abi.nonvolatile_reg");
    }
    instruction({0xc5, 0xc8, 0x57, 0xc0}, "abi.nonvolatile_reg");        // xmm6 in VEX.vvvv
    instruction({0xc4, 0xc1, 0x78, 0x57, 0xc7}, "abi.nonvolatile_reg");  // xmm15 in ModRM.rm
    instruction({0x4a, 0x8b, 0x04, 0x20}, "abi.nonvolatile_reg");        // r12 as SIB index
    for (auto p : {0x66, 0xf2, 0xf3}) instruction({uint8_t(p), uint8_t(p), 0x90}, "decode.prefix");
    for (auto p : {0xf0, 0x26, 0x2e, 0x36, 0x3e, 0x64, 0x65, 0x67}) {
        instruction({uint8_t(p), 0x90}, "decode.prefix");
    }
    for (auto p : {0x66, 0xf2, 0xf3, 0x48}) instruction({uint8_t(p), 0xc5, 0xf8, 0x77}, "decode.vex");
    instruction({0x48, 0x48, 0x90}, "decode.rex");
    instruction({0xf2, 0xf3, 0x90}, "decode.prefix");
    instruction({0xc5, 0xf0, 0x77}, "decode.ud");       // reserved vvvv
    instruction({0xc4, 0xe2, 0x79, 0x16, 0xc0}, "decode.ud");  // vpermps needs L=1
    instruction({0xeb, 0x01}, "cfi.branch_out_of_bounds");  // one past ret
    instruction({0x75, 0xfd}, "cfi.branch_out_of_bounds");  // before entry
    instruction({0xe9, 0xff, 0xff, 0xff, 0x7f}, "cfi.branch_out_of_bounds");
    instruction({0x0f, 0x84, 0, 0, 0, 0x80}, "cfi.branch_out_of_bounds");
    instruction({0xeb, 0x01, 0x48, 0x89, 0xc0}, "cfi.branch_misaligned");
    instruction({0xc5, 0xfc, 0x57, 0xc0}, "abi.vzeroupper_missing");
    instruction({0xc5, 0xfc, 0x57, 0xc0, 0x74, 3, 0xc5, 0xf8, 0x77}, "abi.vzeroupper_bypass");
    reject({0x90}, "abi.no_ret");
    reject({}, "abi.empty");
}

void test_decoder_buffers() {
    Guarded buf(512);
    for (const auto& kernel : {templates::dot_f32(64), templates::filter_gt_f32(64)}) {
        for (size_t n = 0; n < kernel.code.size(); ++n) {
            const auto bytes = buf.copy(View(kernel.code).first(n));
            check(!verify_machine_code(bytes).verified, "accepted truncated kernel");
        }
    }
    std::mt19937 rng(0x58413634);
    for (size_t i = 0; i < 8192; ++i) {
        Bytes bytes(i % 257);
        for (auto& b : bytes) b = static_cast<uint8_t>(rng());
        if (!bytes.empty() && i % 2 == 0) bytes.back() = 0xc3;
        const auto cert = verify_machine_code(buf.copy(bytes));
        check(cert.cert_digest == verify_machine_code(buf.copy(bytes, true)).cert_digest,
              "position-dependent machine decode");
        check(cert.verified == cert.diagnostics.empty() && certificate_intact(cert), "decoder verdict");
        size_t pc = 0;
        for (const auto& inst : cert.listing) {
            check(inst.offset == pc && inst.length > 0 && inst.length <= 15 && inst.length <= bytes.size() - pc,
                  "invalid decoded span");
            pc += inst.length;
        }
        if (cert.verified) {
            check(pc == bytes.size() && pc != 0 && cert.listing.back().flow == Flow::Ret, "incomplete decode");
        }
    }
}

struct Kernels {
    ExecutableUnit dot, filter;
};

// 3. Boundary tests. Verify the matching prefix bit for bit, including signed
// zeros. Whole-vector stores may modify unused elements up to N; the masked
// tail alone may only store its matching lanes.
constexpr uint32_t kCanary = 0xdeadbeef;
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr size_t kMaxN = 1025;

void fill_canary(float* out, size_t size) {
    std::fill_n(out, size, std::bit_cast<float>(kCanary));
}

void check_filter(const float* a, size_t n, float thr, const float* out, size_t count, size_t capacity) {
    size_t want = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] > thr) {
            if (want >= count || std::bit_cast<uint32_t>(out[want]) != std::bit_cast<uint32_t>(a[i])) {
                throw std::runtime_error(std::format("filter N={} thr={} mismatch at output {}", n, thr, want));
            }
            ++want;
        }
    }
    check(count == want, std::format("filter N={} thr={} got {}, expected {}", n, thr, count, want));
    for (size_t i = n < 8 ? want : n; i < capacity; ++i) {
        if (std::bit_cast<uint32_t>(out[i]) != kCanary) {
            throw std::runtime_error(std::format("filter N={} count={} overwrote canary {}", n, count, i));
        }
    }
}

void test_ffi(const Kernels& k) {
    alignas(64) float a[64]{}, b[64]{};
    auto reject = [&](uint64_t n, float* x, float* y, std::string_view reason) {
        const auto dot = ffi_call_dot_f32(k.dot, n, x, y);
        const auto filter = ffi_call_filter_gt_f32(k.filter, n, x, y, 0.0f);
        check(!dot && dot.error().contains(reason), std::format("dot gate N={} expected {}", n, reason));
        check(!filter && filter.error().contains(reason), std::format("filter gate N={} expected {}", n, reason));
    };
    reject(1, nullptr, b, "NULL");
    reject(1, a, nullptr, "NULL");
    for (auto offset : {1, 4}) {
        reject(8, a + offset, b, "proof.align");
        reject(8, a, b + offset, "proof.align");
    }
    reject(8, a, a, "region.disjoint");
    reject(9, a, a + 8, "region.disjoint");
    reject(9, a + 8, a, "region.disjoint");
    check(ffi_call_dot_f32(k.dot, 8, a, a + 8).has_value() &&
              ffi_call_filter_gt_f32(k.filter, 8, a + 8, a, 0.0f).has_value(), "adjacent regions");
    reject(UINT64_MAX, a, b, "N >");
    reject(UINT64_MAX / 4 + 1, a, b, "N >");
    reject(UINT64_MAX / 4, a, b, "wraps");
    auto* high = reinterpret_cast<float*>(UINTPTR_MAX - 31);
    reject(8, high, b, "wraps");
    reject(8, a, high, "wraps");
    check(!ffi_call_dot_f32(k.filter, 0, nullptr, nullptr) &&
              !ffi_call_filter_gt_f32(k.dot, 0, nullptr, nullptr, 0.0f), "ABI mismatch");
    check(!ffi_call_dot_f32({}, 0, nullptr, nullptr) &&
              !ffi_call_filter_gt_f32({}, 0, nullptr, nullptr, 0.0f), "unloaded unit");
}

// Exercise each possible mask, including all 1..7-lane tails flush with a
// guard. For n < 8 only, the verified raw kernels skip all aligned loads and
// use vmaskmovps. Calling that path directly lets us place the guard exactly
// at n, which cannot be done with the FFI's 32-byte start alignment.
void test_exact_tails(const Kernels& k) {
    Guarded ga(32), gb(32), go(32);
    const abi::FilterCtx ctx{-0.5f, 0, &abi::kRodata};
    for (size_t n = 1; n <= 8; ++n) {
        auto* a = ga.floats(n);
        auto* b = gb.floats(n);
        auto* out = go.floats(n);
        for (unsigned mask = 0; mask < (1u << n); ++mask) {
            float expected = 0;
            for (size_t i = 0; i < n; ++i) {
                a[i] = (mask & (1u << i) ? 1.0f : -1.0f) * float(i + 1);
                b[i] = float(i + 2);
                expected += a[i] * b[i];
            }
            fill_canary(out, n);
            const float got = k.dot.entry<DotRawFn>()(n, a, b, &abi::kRodata);
            check(got == expected, std::format("dot guard N={} mask={}", n, mask));
            const auto count = k.filter.entry<FilterRawFn>()(n, a, out, &ctx);
            check_filter(a, n, ctx.thr, out, count, n);
        }
    }
}

void test_guard_pages(const Kernels& k) {
    constexpr size_t pad = 16;
    constexpr size_t bytes = (kMaxN + 7 + pad) * sizeof(float);
    Guarded ga(bytes), gb(bytes), go(bytes);
    std::mt19937 rng(0x4a4f54);
    auto run = [&](size_t n) {
        const size_t rounded = (n + 7) & ~size_t{7};
        auto* a = ga.floats(rounded);
        auto* b = gb.floats(rounded);
        // For every multiple of 8 there is no slack, including n=0 where
        // even the first byte is inaccessible. Poison any partial vector.
        check(reinterpret_cast<uintptr_t>(a) % 32 == 0 && reinterpret_cast<uintptr_t>(b) % 32 == 0,
              "guarded input alignment");
        std::fill_n(a + n, rounded - n, kNaN);
        std::fill_n(b + n, rounded - n, kNaN);
        for (int pattern = 0; pattern < 4; ++pattern) {
            float expected = 0;
            for (size_t i = 0; i < n; ++i) {
                const bool pass = pattern == 0 || (pattern == 2 && i % 2 == 0) || (pattern == 3 && (rng() & 1));
                a[i] = (pass ? 1.0f : -1.0f) * float(i % 113 + 1);
                b[i] = float(i % 13 + 1);
                expected += a[i] * b[i];  // all partial sums are exact small integers
            }
            const float got = require(ffi_call_dot_f32(k.dot, n, a, b));
            check(got == expected, std::format("guarded dot N={} pattern={}", n, pattern));
            // Exercise both a hard stop and independently observable canary bytes.
            for (size_t capacity : {rounded, rounded + pad}) {
                auto* out = go.floats(capacity);
                check(reinterpret_cast<uintptr_t>(out) % 32 == 0, "guarded output alignment");
                fill_canary(out, capacity);
                const auto count = require(ffi_call_filter_gt_f32(k.filter, n, a, out, -0.5f));
                check_filter(a, n, -0.5f, out, count, capacity);
            }
        }
    };
    for (size_t n = 0; n <= 70; ++n) run(n);
    for (size_t n = 1023; n <= kMaxN; ++n) run(n);
    test_exact_tails(k);
    test_ffi(k);
}

// 4. Independent numerical oracles. Products of two binary32 values are
// exact in binary64. Use the sum of magnitudes, even when the sum is zero.
void check_bound(const Kernels& k, const float* a, const float* b, size_t n, bool cancellation) {
    double sum = 0, correction = 0, magnitude = 0;
    for (size_t i = 0; i < n; ++i) {
        const double product = double(a[i]) * double(b[i]);
        const double y = product - correction;
        const double t = sum + y;
        correction = (t - sum) - y;
        sum = t;
        magnitude += std::abs(product);
    }
    if (cancellation) check(sum == 0 && magnitude > 1e35, "cancellation fixture");
    const double ku = double((n + 31) / 32 + 8) * 0x1p-24;
    const double bound = ku / (1.0 - ku) * magnitude;
    const double got = require(ffi_call_dot_f32(k.dot, n, a, b));
    check(std::abs(got - sum) <= bound, std::format("dot N={} got {} expected {} +/- {}", n, got, sum, bound));
}

void test_ieee(const Kernels& k) {
    const unsigned controls = _mm_getcsr() & ~0x3fu;
    const float zero = require(ffi_call_dot_f32(k.dot, 0, nullptr, nullptr));
    check(std::bit_cast<uint32_t>(zero) == 0, "dot N=0 must be positive zero");
    check(require(ffi_call_filter_gt_f32(k.filter, 0, nullptr, nullptr, kNaN)) == 0, "empty filter");
    constexpr float sub = 1e-40f;
    constexpr float tiny = std::numeric_limits<float>::denorm_min();
    alignas(64) float a[128]{}, b[128]{}, out[128]{};
    for (size_t n : {1, 7, 8, 31, 32, 33, 64, 65}) {
        std::fill_n(a, n, 0.0f);
        std::fill_n(b, n, 1.0f);
        auto dot = [&](float x) {
            a[n - 1] = x;
            return require(ffi_call_dot_f32(k.dot, n, a, b));
        };
        check(std::isnan(dot(kNaN)), "NaN propagation");
        check(dot(kInf) == kInf && dot(-kInf) == -kInf, "infinity signs");
        check(std::bit_cast<uint32_t>(dot(-0.0f)) == 0, "negative zero added to positive zero");
        for (float x : {sub, -sub, tiny, -tiny}) {
            check(std::bit_cast<uint32_t>(dot(x)) == std::bit_cast<uint32_t>(x), "gradual underflow");
        }
        std::fill_n(a, n, 1e18f);
        std::fill_n(b, n, 1e18f);
        check_bound(k, a, b, n, false);
    }
    // Opposite exact products in the same FMA chain, one already rounded.
    std::fill_n(a, 128, 0.0f);
    std::fill_n(b, 128, 1e18f);
    a[0] = 1e18f;
    a[32] = -1e18f;
    for (size_t n : {33, 56, 63, 64, 65}) check_bound(k, a, b, n, true);
    a[0] = kInf;
    a[32] = -kInf;
    check(std::isnan(require(ffi_call_dot_f32(k.dot, 33, a, b))), "opposite infinities");
    b[0] = 0.0f;
    check(std::isnan(require(ffi_call_dot_f32(k.dot, 1, a, b))), "infinity times zero");

    constexpr float special[] = {kNaN, -0.0f, 0.0f, kInf, -kInf, -sub, sub, tiny, -tiny, 1.0f, -1.0f};
    for (size_t i = 0; i < 128; ++i) a[i] = special[i % std::size(special)];
    for (size_t n = 0; n <= 70; ++n) {
        for (float thr : {0.0f, -0.0f, kNaN, kInf, -kInf, -1.0f, -sub, sub, -tiny}) {
            fill_canary(out, 128);
            const auto count = require(ffi_call_filter_gt_f32(k.filter, n, a, out, thr));
            if (std::isnan(thr)) check(count == 0, "NaN threshold");
            check_filter(a, n, thr, out, count, 128);
        }
    }
    check((_mm_getcsr() & ~0x3fu) == controls, "IEEE edge cases changed MXCSR control bits");
}

// 5. Capture machine state around the actual raw call. The volatile spill
// prevents MSVC from saving the result in xmm6/rbx before the second snapshot.
template <class Fn, class P, class C>
__declspec(noinline) auto snapshot_call(CONTEXT& before, CONTEXT& after, Fn fn, uint64_t n,
                                        const float* a, P second, const C* context) {
    RtlCaptureContext(&before);
    volatile auto result = fn(n, a, second, context);
    RtlCaptureContext(&after);
    return result;
}

void check_preserved(const CONTEXT& x, const CONTEXT& y) {
    constexpr DWORD required = CONTEXT_INTEGER | CONTEXT_FLOATING_POINT | CONTEXT_CONTROL;
    check((x.ContextFlags & required) == required && (y.ContextFlags & required) == required,
          "incomplete register snapshot");
    check(x.Rbx == y.Rbx && x.Rbp == y.Rbp && x.Rsp == y.Rsp && x.Rsi == y.Rsi && x.Rdi == y.Rdi &&
              x.R12 == y.R12 && x.R13 == y.R13 && x.R14 == y.R14 && x.R15 == y.R15, "Win64 nonvolatile GPRs");
    for (size_t i = 6; i < 16; ++i) {
        check(std::memcmp(&x.FltSave.XmmRegisters[i], &y.FltSave.XmmRegisters[i], sizeof(M128A)) == 0,
              std::format("Win64 xmm{} changed", i));
    }
    check(x.MxCsr == y.MxCsr, "raw kernel changed MXCSR");
}

struct MxcsrGuard {
    const unsigned saved = _mm_getcsr();
    ~MxcsrGuard() { _mm_setcsr(saved); }
};

void test_abi(const Kernels& k) {
    alignas(64) float a[128]{}, b[128]{}, out[128]{};
    std::fill_n(a, 128, 3.0f);
    std::fill_n(b, 128, 4.0f);
    const abi::FilterCtx ctx{2.0f, 0, &abi::kRodata};
    CONTEXT before{}, after{};
    // Exact operands avoid raising any new (volatile) sticky status flags.
    // Include a pre-set status bit to detect unconditional resets to default.
    for (unsigned mxcsr : {0x1f80u, 0x1fa0u}) {
        for (size_t n : {0, 1, 8, 32, 63, 97}) {
            _mm_setcsr(mxcsr);
            const auto dot = snapshot_call(before, after, k.dot.entry<DotRawFn>(), n, a, b, &abi::kRodata);
            check_preserved(before, after);
            check(before.MxCsr == mxcsr && dot == 12.0f * float(n), "dot ABI return or MXCSR setup");
            const auto count = snapshot_call(before, after, k.filter.entry<FilterRawFn>(), n, a, out, &ctx);
            check_preserved(before, after);
            check(before.MxCsr == mxcsr && count == n, "filter ABI return or MXCSR setup");
            const auto gated_dot = ffi_call_dot_f32(k.dot, n, a, b);
            check(_mm_getcsr() == mxcsr && gated_dot && *gated_dot == dot, "dot FFI ABI");
            const auto gated_filter = ffi_call_filter_gt_f32(k.filter, n, a, out, ctx.thr);
            check(_mm_getcsr() == mxcsr && gated_filter && *gated_filter == count, "filter FFI ABI");
        }
    }
}

// Additional findings from the independent source review. Run with --review
// to check them in one pass, without executing any candidate bytes.
bool review_checks(const Example& dot, const Example& filter) {
    unsigned failures = 0;
    auto expect = [&](bool ok, const char* what) {
        if (!ok) {
            ++failures;
            std::printf("[review] FAIL  %s\n", what);
        }
    };
    expect(!verify_machine_code(Bytes{0xc5, 0xfc, 0x77, 0xc3}).verified, "vzeroall clobbers xmm6..15");
    expect(!verify_machine_code(Bytes{0xff, 0xf8, 0xc3}).verified, "reserved group 5 extension FF /7");
    expect(!verify_machine_code(Bytes{0x66, 0x0f, 0xc8, 0xc3}).verified, "undefined 16-bit bswap");
    expect(!verify_machine_code(Bytes{0x87, 0x02, 0xc3}).verified, "xchg memory form carries implicit hardware LOCK");
    expect(!verify_machine_code(Bytes{0xf7, 0xf1, 0xc3}).verified, "div/idiv can raise #DE trap without non-zero proof");

    const auto d = require(compile_unit(dot.ir));
    const auto f = require(compile_unit(filter.ir));
    expect(!certify_unit(dot.ir, f.code).verified, "dot IR paired with filter machine code");
    expect(!certify_unit(filter.ir, d.code).verified, "filter IR paired with dot machine code");
    auto cert = certify_unit(dot.ir, d.code);
    cert.listing.front().mnemonic = "changed";
    expect(!certificate_intact(cert), "certificate listing mnemonic changed without invalidating digest");

    auto change = [&](std::string_view from, std::string_view to) {
        auto text = dot.source;
        text.replace(text.find(from), from.size(), to);
        return parse(text);
    };
    expect(!verify_ir(change("proof.affine_bounds(%i + 4*W - 1 < N)", "proof.affine_bounds(1 < 0)")).ok,
           "false affine witness");
    expect(!verify_ir(change("proof.terminates(steps = N / (4*W))", "proof.terminates(steps = -1)")).ok,
           "negative loop trip count");
    expect(!verify_ir(change("proof.align(B, 32)", "proof.align(B, 4294967296)")).ok,
           "alignment cannot be represented by IrContract::min_align");

    std::string nested = "@d {\n";
    for (size_t i = 1; i < kMaxNesting; ++i) nested += std::string(2 * i, ' ') + "s {\n";
    nested += std::string(2 * kMaxNesting, ' ') + "leaf\n";
    for (size_t i = kMaxNesting; i > 0; --i) nested += std::string(2 * (i - 1), ' ') + "}\n";
    if (const auto ir = parse_jots(nested)) {
        auto back = deserialize_jotb(serialize_jotb(*ir));
        expect(back && *back == *ir, "text/binary nesting limits disagree at the deepest leaf");
    }
    auto arena = require(LockedArena::create(4096));
    expect(arena.alloc<float>(SIZE_MAX / sizeof(float) + 1) == nullptr, "arena allocation size wraps to zero");
    std::printf("[review] %u failures\n", failures);
    return failures == 0;
}
}  // namespace

int main(int argc, char** argv) {
    const bool review = argc == 2 && std::string_view(argv[1]) == "--review";
    if (argc != 1 && !review) {
        std::fputs("usage: jot_tests [--review]\n", stderr);
        return 2;
    }
    const MxcsrGuard restore;
    _mm_setcsr(0x1f80);  // round-to-nearest, masked exceptions, FTZ and DAZ off
    try {
        check(sha256_self_test(), "SHA-256 known answers");
        const auto dot = example("dot_f32.jots", KernelAbi::DotF32,
                                 "e6ced66548499d619a1719895a153ae4c11a9cad61d7bc50202e10db057eec63");
        const auto filter = example("filter_gt_f32.jots", KernelAbi::FilterGtF32,
                                    "1f14454a98dc78610f2c7f998bb3d16df243cbe63b151f6434aa641804ae10f4");
        test_codec(dot);
        test_codec(filter);
        test_bad_binary();
        std::puts("[1/5] PASS  IR codec, Merkle roots, SHA-256 and 4096 guarded decoder inputs");
        test_bad_code();
        test_decoder_buffers();
        const Kernels k{test_unit(dot), test_unit(filter)};
        std::puts("[2/5] PASS  validators, certificates, RX mappings and 8192 guarded decoder inputs");
        test_guard_pages(k);
        std::puts("[3/5] PASS  PAGE_NOACCESS, canaries, 510 vector and tail masks, FFI gates");
        test_ieee(k);
        std::puts("[4/5] PASS  IEEE-754, condition-scaled dot bounds and bit-exact stable filtering");
        test_abi(k);
        std::puts("[5/5] PASS  Win64 nonvolatile registers and MXCSR");
        if (review && !review_checks(dot, filter)) return 1;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL  %s\n", e.what());
        return 1;
    }
}
