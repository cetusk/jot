// Milestone 0.1.1, Win64 / AVX2. Only the unmodified example kernels are run: dot_f32 and every
// filter_gt_f32 lowering (v0.1 baseline, C1, A1 and the AOT-regime default).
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
#include <memory>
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
    for (const auto& kernel : {templates::dot_f32(64), templates::filter_gt_f32(64), templates::filter_gt_f32_c1(64),
                               templates::filter_gt_f32_a1(64), templates::filter_gt_f32_aot(64)}) {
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
    const ExecutableUnit& dot;
    const ExecutableUnit& filter;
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

// 6. AOT regime boundaries of the optimized lowerings. Every N that crosses a regime
// threshold (2048 staging entry, 3056 = 2048 + 1008 second staging tile, 4096/7168
// prefetch entry, 196608 prefetch -> large-N regime), with the output start at both
// 64-byte phases (out % 64 == 0 and == 32), and with the output buffer ending exactly at
// a PAGE_NOACCESS guard whenever the phase allows it (otherwise 8 canary floats sit in
// between). Inputs also end at a guard page. Selectivity patterns 0/10/50/90/100%, plus
// all-pass after three rejects: consecutive all-pass staging tiles then carry 5 floats.
struct Pattern {
    const char* name;
    int percent;          // pass probability in percent
    size_t leading_fail;  // the first elements are rejects
};
constexpr Pattern kPatterns[] = {{"0%", 0, 0},   {"10%", 10, 0},  {"50%", 50, 0},
                                 {"90%", 90, 0}, {"100%", 100, 0}, {"100%+carry", 100, 3}};

uint32_t mix32(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return uint32_t(x ^ (x >> 33));
}

void test_regime_boundaries(const ExecutableUnit& filter, std::string_view name) {
    static constexpr size_t kSizes[] = {2047, 2048, 2049, 3055, 3056, 3057, 4096, 4097, 4103,
                                        7168, 7169, 8192, 196608, 196609, 200007};
    constexpr size_t kMax = 200008;  // rounded maximum N
    Guarded ga(kMax * sizeof(float)), go((kMax + 8) * sizeof(float));
    const float thr = 0.0f;
    for (size_t n : kSizes) {
        const size_t rounded = (n + 7) & ~size_t{7};
        float* a = ga.floats(rounded);
        check(reinterpret_cast<uintptr_t>(a) % 32 == 0, "regime input alignment");
        std::fill_n(a + n, rounded - n, kNaN);  // poison: any read of it would also be a bug
        for (size_t phase : {0, 32}) {
            // out + capacity ends at the guard page, so out % 64 == (-4 * capacity) % 64.
            size_t capacity = rounded;
            if ((64 - (4 * capacity) % 64) % 64 != phase) capacity += 8;
            float* out = go.floats(capacity);
            check(reinterpret_cast<uintptr_t>(out) % 64 == phase, "regime output phase");
            for (const Pattern& p : kPatterns) {
                for (size_t i = 0; i < n; ++i) {
                    const bool pass = i >= p.leading_fail && int(mix32(i * 0x9e37 + n) % 100) < p.percent;
                    const float mag = float(i % 1000 + 1);
                    a[i] = pass ? mag : (i % 7 == 0 ? kNaN : -mag);
                }
                fill_canary(out, capacity);
                const auto got = ffi_call_filter_gt_f32(filter, n, a, out, thr);
                check(got.has_value(), std::format("{} gate N={}", name, n));
                try {
                    check_filter(a, n, thr, out, *got, capacity);
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::format("{} N={} out%64={} pattern={}: {}", name, n, phase, p.name, e.what()));
                }
            }
        }
    }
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
    struct alignas(64) Buffers {
        float a[8192], b[8192], out[8192];
    };
    const auto buf = std::make_unique<Buffers>();
    float* a = buf->a;
    float* b = buf->b;
    float* out = buf->out;
    std::fill_n(a, 8192, 3.0f);
    std::fill_n(b, 8192, 4.0f);
    const abi::FilterCtx ctx{2.0f, 0, &abi::kRodata};
    CONTEXT before{}, after{};
    // Exact operands avoid raising any new (volatile) sticky status flags.
    // Include a pre-set status bit to detect unconditional resets to default.
    for (unsigned mxcsr : {0x1f80u, 0x1fa0u}) {
        // Includes every AOT regime entry of the filter lowerings (direct, prefetch, staging
        // with one and two tiles). All partial dot sums are exact integers below 2^24.
        for (size_t n : {0, 1, 8, 32, 63, 97, 2047, 2048, 3057, 4097, 7169, 8192}) {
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

// Pinned IR Merkle roots of the template-free Phase 1 examples.
constexpr std::string_view kAxpyRoot = "4d322b3386eab02b329d027c746842a5c3699c15c83dbf4031f39b01a948146f";
constexpr std::string_view kClampSumRoot = "a288fbf16dae4ee7fb15e74a350a3e86033372de4a20b06602d14c6f3efd3a97";
constexpr std::string_view kWaveDotRoot = "b98e60b9f329ab8fd99bf9a5780d43583b7358404c3038bf351139c15c7492dd";
constexpr std::string_view kSpmvRoot = "81bd5913404aad9d96fd0f64932b4ab48db93c1a53bc2098847ef75d49299907";

// Phase 1 / Slice 1A: VSIB decoding, template-free @wave units, sealed CSR. Returns the
// number of failed expectations.
unsigned phase1_review_checks() {
    unsigned failures = 0;
    auto expect = [&](bool ok, const std::string& what) {
        if (!ok) {
            ++failures;
            std::printf("[review] FAIL  %s\n", what.c_str());
        }
    };
    auto rejects_with = [](Bytes b, std::string_view code) {
        for (int x : {0xc5, 0xf8, 0x77, 0xc3}) b.push_back(static_cast<uint8_t>(x));
        return reports(verify_machine_code(b), code);
    };
    // ---- VSIB: vgatherdps (VEX.256.66.0F38.W0 92 /r) ------------------------------------
    {
        CodeBuffer b;
        Asm a(b);
        a.vgatherdps(5, x64::RCX, 3, 4, 0, 4, true);
        expect(b.bytes == Bytes{0xc4, 0xe2, 0x5d, 0x92, 0x2c, 0x99}, "vgatherdps ymm5, [rcx+ymm3*4], ymm4 bytes");
        CodeBuffer b2;
        Asm a2(b2);
        a2.vgatherdps(3, x64::RCX, 4, 4, 0, 5, true);  // VSIB index 100b is ymm4 (not "no index")
        expect(b2.bytes == Bytes{0xc4, 0xe2, 0x55, 0x92, 0x1c, 0xa1}, "vgatherdps with ymm4 as VSIB index bytes");
        for (const Bytes* g : {&b.bytes, &b2.bytes}) {
            Bytes unit = *g;
            for (int x : {0xc5, 0xf8, 0x77, 0xc3}) unit.push_back(static_cast<uint8_t>(x));
            const auto c = verify_machine_code(unit);
            expect(c.verified && c.listing.front().mnemonic == "vgatherdps" && !c.writes_memory, "TCB decodes vgatherdps (read-only)");
        }
        bool threw = false;
        try {
            CodeBuffer bx;
            Asm ax(bx);
            ax.vgatherdps(4, x64::RCX, 3, 4, 0, 4, true);
        } catch (const std::logic_error&) {
            threw = true;
        }
        expect(threw, "encoder refuses vgatherdps with dst == mask");
    }
    expect(rejects_with({0xc4, 0xe2, 0x65, 0x92, 0x1c, 0x99}, "decode.ud"), "vgatherdps dst == mask is #UD");
    expect(rejects_with({0xc4, 0xe2, 0x5d, 0x92, 0x1c, 0x99}, "decode.ud"), "vgatherdps dst == index is #UD");
    expect(rejects_with({0xc4, 0xe2, 0x5d, 0x92, 0x2c, 0xa1}, "decode.ud"), "vgatherdps mask == index is #UD");
    expect(rejects_with({0xc4, 0xe2, 0x5d, 0x92, 0xeb}, "decode.ud"), "vgatherdps register form (mod == 3) is #UD");
    expect(rejects_with({0xc4, 0xe2, 0x5d, 0x92, 0x2a}, "decode.ud"), "vgatherdps without SIB (rm != 100b) is #UD");
    expect(!verify_machine_code(Bytes{0xc4, 0xe2, 0x5d, 0x92, 0x2c, 0x9d, 0, 0, 0, 0, 0xc5, 0xf8, 0x77, 0xc3}).verified,
           "vgatherdps [disp32 + ymm*4] (no base) is rejected");
    expect(!verify_machine_code(Bytes{0xc4, 0xe2, 0xdd, 0x92, 0x2c, 0x99, 0xc5, 0xf8, 0x77, 0xc3}).verified,
           "vgatherdpd (W1) is outside the verified subset");
    expect(!verify_machine_code(Bytes{0xc4, 0xa2, 0x5d, 0x92, 0x2c, 0x99, 0xc5, 0xf8, 0x77, 0xc3}).verified,
           "vgatherdps with VSIB index ymm11 (Win64 non-volatile) is rejected");
    expect(rejects_with({0xc5, 0xf2, 0x10, 0x00}, "decode.ud"), "vmovss xmm, [mem] with vvvv != 1111b is #UD");
    expect(verify_machine_code(Bytes{0xc5, 0xfa, 0x10, 0x00, 0xc5, 0xf8, 0x77, 0xc3}).verified, "vmovss xmm0, [rax] decodes");

    // ---- template-free units: certify, provenance, register contract, pinned IR roots ----
    struct WaveExample {
        const char* file;
        KernelAbi kind;
        std::string_view root;
    };
    const WaveExample wave_examples[] = {
        {"axpy_f32.jots", KernelAbi::AxpyF32, kAxpyRoot},
        {"clamp_sum_f32.jots", KernelAbi::ClampSumF32, kClampSumRoot},
        {"wave_dot_f32.jots", KernelAbi::DotF32, kWaveDotRoot},
        {"spmv_csr_f32.jots", KernelAbi::SpmvCsrF32, kSpmvRoot},
    };
    std::vector<Example> wx;
    for (const WaveExample& w : wave_examples) {
        Example e = example(w.file, w.kind, w.root);
        expect(to_hex(merkle_root(e.ir)) == w.root, std::format("{}: IR Merkle root {}", w.file, to_hex(merkle_root(e.ir))));
        expect(e.source.find("uop.template") == std::string::npos, std::format("{} contains no uop.template", w.file));
        const auto irc = verify_ir(e.ir);
        expect(irc.ok && irc.contract.lowering == "wave_ssa", std::format("{}: verify_ir accepts uop.lower(wave_ssa)", w.file));
        auto k = compile_unit(e.ir);
        expect(k.has_value(), std::format("{} compiles: {}", w.file, k ? "" : k.error()));
        if (!k) continue;
        expect(k->abi == w.kind, std::format("{}: ABI tag", w.file));
        const auto c = certify_unit(e.ir, k->code);
        expect(c.verified, std::format("{} certifies", w.file));
        expect((c.used_gprs & ~0x0f07u) == 0 && (c.used_vecs & ~0x003fu) == 0, std::format("{}: volatile registers only", w.file));
        std::vector<size_t> pcs, tcb;
        for (const auto& p : k->provenance) pcs.push_back(p.pc_offset);
        for (const auto& i : c.listing) tcb.push_back(i.offset);
        expect(pcs == tcb, std::format("{}: provenance PCs == TCB instruction boundaries", w.file));
        expect(std::all_of(k->provenance.begin(), k->provenance.end(),
                           [](const ProvenanceEntry& p) { return !p.layer2_op.empty() && !p.layer0_axiom.empty(); }),
               std::format("{}: every instruction has an SSA statement and an obligation", w.file));
        wx.push_back(std::move(e));
    }
    if (wx.size() != std::size(wave_examples)) return failures + 1;

    // ---- genuineness: the compiler lowers whatever SSA it is given ---------------------------
    auto mutate = [](const Example& e, std::string_view from, std::string_view to) {
        std::string t = e.source;
        const size_t p = t.find(from);
        if (p == std::string::npos) throw std::runtime_error(std::format("mutation anchor '{}' missing", from));
        t.replace(p, from.size(), to);
        return parse(t);
    };
    auto compile_certify = [&](const UnitIR& ir, const char* what) -> std::optional<CompiledKernel> {
        auto k = compile_unit(ir);
        expect(k.has_value(), std::format("{}: compiles ({})", what, k ? "" : k.error()));
        if (!k) return std::nullopt;
        expect(certify_unit(ir, k->code).verified, std::format("{}: certifies", what));
        return std::move(*k);
    };
    auto has_mnemonic = [](const CompiledKernel& k, std::string_view m) {
        return std::any_of(k.provenance.begin(), k.provenance.end(), [&](const ProvenanceEntry& p) { return p.asm_desc.starts_with(m); });
    };
    const Example& clamp = wx[1];
    const auto clamp_base = require(compile_unit(clamp.ir));
    {
        // fadd -> fsub in the accumulator: executed, must give -(sum of clamped values)
        const UnitIR ir = mutate(clamp, "%acc2:v<8,f32> = fadd(%acc, %c1)", "%acc2:v<8,f32> = fsub(%acc, %c1)");
        if (auto k = compile_certify(ir, "clamp_sum fadd->fsub")) {
            expect(k->code != clamp_base.code && has_mnemonic(*k, "vsubps"), "clamp_sum fadd->fsub changes the machine code");
            const auto cert = certify_unit(ir, k->code);
            auto u = require(ExecutableUnit::load(k->code, cert, k->abi, 32));
            Guarded g(4096 * sizeof(float));
            float* a = g.floats(1000);
            double want = 0;
            for (int i = 0; i < 1000; ++i) {
                a[i] = float((i * 37) % 41 - 20) / 16.0f;  // exact sums in binary32
                want -= std::min(0.75, std::max(-0.5, double(a[i])));
            }
            const auto got = ffi_call_clamp_sum_f32(u, 1000, a, -0.5f, 0.75f);
            expect(got && double(*got) == want, "executed fsub variant returns -(sum of clamped values)");
        }
    }
    {
        const UnitIR ir = mutate(clamp, "unroll(2)", "unroll(4)");
        if (auto k = compile_certify(ir, "clamp_sum unroll(4) (6 YMM -> remat of one splat)")) {
            expect(k->code != clamp_base.code && k->ra_summary.find("0 stack spills") != std::string::npos,
                   "unroll(4) changes the machine code, still zero spills");
        }
        // 8 split accumulators cannot share 6 YMM without a stack spill: refused, never spilled.
        const auto k8 = compile_unit(mutate(clamp, "unroll(2)", "unroll(8)"));
        expect(!k8.has_value() && k8.error().find("wave.ra") != std::string::npos,
               "clamp_sum unroll(8) is refused by the zero-spill allocator with a wave.ra diagnostic");
    }
    {
        UnitIR ir = mutate(clamp, "%c0:v<8,f32> = fmax(%vlo, %a)", "%c0:v<8,f32> = fmin(%vhi, %a)");
        std::string t = format_jots(ir);
        t.replace(t.find("%c1:v<8,f32> = fmin(%vhi, %c0)"), 30, "%c1:v<8,f32> = fmax(%vlo, %c0)");
        if (auto k = compile_certify(parse(t), "clamp_sum fmin/fmax order swapped")) {
            expect(k->code != clamp_base.code, "swapping fmin/fmax order changes the machine code");
        }
    }
    {
        // a brand-new kernel no template has ever seen: Y = (X - c) * s, strict, unroll 2
        const std::string scale =
            "@unit scale_shift_f32\n@cap.grant(none)\n@axiom spec(N:u64, X:region<f32,N>, Y:region_mut<f32,N>, c:f32, s:f32) -> void {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: X -> Y, oracle: spec(0,X,Y,c,s) == Y)\n"
            "  req region.disjoint(X, Y)\n  req proof.align(X, 32)\n  req proof.align(Y, 32)\n  req proof.size(N <= u64_max / 4)\n"
            "  ensures forall(i in 0..N: Y'[i] == (X[i] - c) * s)\n}\n@topology topo(N, X, Y, c, s) {\n  core.pin(pcore, efficiency_class > 0)\n}\n"
            "@wave pipe<W=8>(N, X, Y, c, s) verifies_algebraic(spec) {\n  %vc:v<8,f32> = splat<8,f32>(c)\n  %vs:v<8,f32> = splat<8,f32>(s)\n"
            "  %n8:u64 = idx.align_down(N, 8)\n  wave.for %i = 0 to %n8 step 8 unroll(2) {\n    proof.terminates(steps = N / 8)\n"
            "    proof.affine_bounds(%i + 7 < N)\n    %x:v<8,f32> = load.vec<8>(X, %i, align=32)\n    %d:v<8,f32> = fsub(%x, %vc)\n"
            "    %y:v<8,f32> = fmul(%d, %vs)\n    store.vec<8>(Y, %i, %y, align=32)\n  }\n  %io:v<8,u32> = iota<8>()\n"
            "  %rem:u64 = idx.rem(N, 8)\n  %m:mask<8> = mask.lt_u32(%io, %rem)\n  proof.affine_bounds(masked(%m, %n8 + lane) < N)\n"
            "  %xt:v<8,f32> = load.masked<8>(X, %n8, %m)\n  %dt:v<8,f32> = fsub(%xt, %vc)\n  %yt:v<8,f32> = fmul(%dt, %vs)\n"
            "  store.masked<8>(Y, %n8, %m, %yt)\n  wave.return_void\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=8>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(N=>rcx, X=>rdx, Y=>r8, ctx=>r9) out(none) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) preserve(win64_nonvolatile)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const UnitIR ir = parse(scale);
        expect(verify_ir(ir).ok, "brand-new scale_shift_f32 passes verify_ir");
        if (auto k = compile_certify(ir, "brand-new scale_shift_f32")) {
            expect(k->abi == KernelAbi::WaveGeneric && has_mnemonic(*k, "vsubps") && has_mnemonic(*k, "vmulps"),
                   "brand-new kernel: generic ABI, vsubps + vmulps emitted");
        }
    }
    // ---- compiler-side rejections ------------------------------------------------------------
    const Example& spmv = wx[3];
    expect(!compile_unit(mutate(spmv, "gather<8>(X, %ci, %all)", "gather<8>(val, %ci, %all)")).has_value(),
           "gather from a region that is not the sealed index domain is refused");
    expect(!compile_unit(mutate(spmv, "step 1 iter(%kb = %k0)", "step 1 unroll(2) iter(%kb = %k0)")).has_value(),
           "unroll on a non-innermost wave.for is refused");
    expect(!compile_unit(mutate(clamp, "%acc2:v<8,f32> = fadd(%acc, %c1)", "%acc2:v<8,f32> = fadd(%acc, %nope)")).has_value(),
           "undefined SSA value is refused");
    expect(!compile_unit(mutate(clamp, "%c1:v<8,f32> = fmin(%vhi, %c0)", "%c1:f32 = fmin(%vhi, %c0)")).has_value(),
           "SSA type mismatch is refused");
    // ---- TCB IR obligations for sealed CSR --------------------------------------------------
    auto ir_reports = [](const UnitIR& ir, std::string_view code) {
        const auto r = verify_ir(ir);
        return std::any_of(r.diagnostics.begin(), r.diagnostics.end(), [&](const Diagnostic& d) { return d.code == code; });
    };
    expect(ir_reports(mutate(spmv, "  req proof.sealed(col_idx)\n", ""), "ir.sealed_missing"), "index<X> region without proof.sealed");
    expect(ir_reports(mutate(spmv, "req proof.align(X, 32)", "req proof.align(X, 4)"), "ir.align_insufficient"),
           "dense region keeps the >= 32 alignment floor");
    expect(ir_reports(mutate(spmv, "col_idx:region<index<X>, NNZ>", "col_idx:region<index<Q>, NNZ>"), "ir.index_domain"),
           "index<Q> must name a region parameter");
    expect(ir_reports(mutate(spmv, "col_idx:region<index<X>, NNZ>", "col_idx:region_mut<index<X>, NNZ>"), "ir.sealed_mut"),
           "sealed index region cannot be region_mut");
    expect(ir_reports(mutate(spmv, "  uop.lower(wave_ssa)\n", "  uop.lower(wave_ssa)\n  uop.template(dot_f32.fma4x8.masked_tail)\n"),
                      "ir.uop_template_missing"),
           "uop.template and uop.lower together");
    expect(ir_reports(mutate(spmv, "uop.lower(wave_ssa)", "uop.lower(magic)"), "ir.uop_lower"), "unknown lowering");
    expect(ir_reports(mutate(spmv, "    proof.terminates(steps = row_len(r) / 8)\n", ""), "ir.loop_terminates_missing"),
           "wave.for without proof.terminates");
    // ---- SealedCsrMatrix + gate, exact small case ---------------------------------------------
    {
        const uint32_t rp[] = {0, 0, 3, 12};  // empty row, 3-element row, 9-element row (8-wide body + tail)
        const uint32_t ci[] = {1, 4, 2, 0, 1, 2, 3, 4, 5, 6, 7, 8};
        const float v[] = {1, 2, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2};
        auto M = SealedCsrMatrix::seal(3, 9, rp, ci, v);
        expect(M.has_value(), "seal small CSR");
        const Example& sp = wx[3];
        const auto k = require(compile_unit(sp.ir));
        const auto cert = certify_unit(sp.ir, k.code);
        auto u = require(ExecutableUnit::load(k.code, cert, k.abi, 32));
        Guarded gx(4096), gy(4096);
        float* x = gx.floats(16);  // ends at a PAGE_NOACCESS boundary (x[9..15] unused)
        for (int i = 0; i < 9; ++i) x[i] = float(i + 1);
        float* y = gy.floats(8);
        if (M) {
            const bool aligned = reinterpret_cast<uintptr_t>(x) % 32 == 0 && reinterpret_cast<uintptr_t>(y) % 32 == 0;
            expect(aligned, "guarded buffers are 32B aligned");
            auto r = ffi_call_spmv_csr_f32(u, *M, x, 9, y);
            expect(r.has_value() && y[0] == 0.0f && y[1] == 2 + 10 + 3 * 3 && y[2] == 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 2 * 9,
                   "spmv exact small case (empty row, tail-only row, body + tail row)");
            expect(!ffi_call_spmv_csr_f32(u, *M, x, 8, y).has_value(), "spmv gate: len(X) != NCols");
            expect(M->intact(), "sealed digest stable");
        }
    }
    return failures;
}

// Additional findings from the independent source review. Run with --review
// to check them in one pass, without executing any candidate bytes.
bool review_checks(const Example& dot, const Example& filter, std::span<const Example> lowerings) {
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
    // v0.1.1 encoder primitives: exact bytes, and the TCB's independent decode agrees.
    struct Known {
        void (*emit)(Asm&, CodeBuffer&);
        Bytes bytes;
        const char* mnemonic;
    };
    const Known known[] = {
        {[](Asm& a, CodeBuffer&) { a.vmovaps_store(x64::Mem{x64::R8, -1, 1, 32}, 1); }, {0xc4, 0xc1, 0x7c, 0x29, 0x48, 0x20}, "vmovaps"},
        {[](Asm& a, CodeBuffer&) { a.vmovq_from_gp64(4, x64::R8); }, {0xc4, 0xc1, 0xf9, 0x6e, 0xe0}, "vmovq"},
        {[](Asm& a, CodeBuffer&) { a.vmovq_to_gp64(x64::RAX, 4); }, {0xc4, 0xe1, 0xf9, 0x7e, 0xe0}, "vmovq"},
        {[](Asm& a, CodeBuffer&) { a.prefetcht0(x64::Mem{x64::R8, -1, 1, 256}); }, {0x41, 0x0f, 0x18, 0x88, 0x00, 0x01, 0x00, 0x00}, "prefetcht0"},
        {[](Asm& a, CodeBuffer&) { a.grp1_imm32(7, x64::RCX, 196608, true); }, {0x48, 0x81, 0xf9, 0x00, 0x00, 0x03, 0x00}, "cmp"},
        {[](Asm& a, CodeBuffer&) { a.grp1_imm32(5, x64::RCX, 1008, true); }, {0x48, 0x81, 0xe9, 0xf0, 0x03, 0x00, 0x00}, "sub"},
        {[](Asm& a, CodeBuffer&) { a.mov_r32_imm32(x64::R11, 8); }, {0x41, 0xbb, 0x08, 0x00, 0x00, 0x00}, "mov"},
        {[](Asm& a, CodeBuffer&) { a.mov_r32_imm32(x64::R9, 63); }, {0x41, 0xb9, 0x3f, 0x00, 0x00, 0x00}, "mov"},
        {[](Asm& a, CodeBuffer&) { a.test_ri32(x64::RCX, 8); }, {0xf7, 0xc1, 0x08, 0x00, 0x00, 0x00}, "test"},
        {[](Asm&, CodeBuffer& b) { auto l = b.new_label(); b.jmp(l, true, "jmp"); b.bind(l); b.finalize(); }, {0xeb, 0x00}, "jmp"},
        {[](Asm&, CodeBuffer& b) { auto l = b.new_label(); b.jmp(l, false, "jmp"); b.bind(l); b.finalize(); }, {0xe9, 0, 0, 0, 0}, "jmp"},
        {[](Asm&, CodeBuffer& b) { auto l = b.new_label(); b.jcc(x64::Cond::BE, l, true, "jbe"); b.bind(l); b.finalize(); }, {0x76, 0x00}, "jcc"},
        {[](Asm&, CodeBuffer& b) { auto l = b.new_label(); b.jcc(x64::Cond::AE, l, false, "jae"); b.bind(l); b.finalize(); }, {0x0f, 0x83, 0, 0, 0, 0}, "jcc"},
    };
    for (const Known& k : known) {
        CodeBuffer b;
        Asm a(b);
        k.emit(a, b);
        expect(b.bytes == k.bytes, "v0.1.1 encoder primitive bytes");
        Bytes unit = b.bytes;
        for (int x : {0xc5, 0xf8, 0x77, 0xc3}) unit.push_back(static_cast<uint8_t>(x));
        const auto unit_cert = verify_machine_code(unit);
        expect(unit_cert.verified && !unit_cert.listing.empty() && unit_cert.listing.front().mnemonic == k.mnemonic,
               "TCB decode of v0.1.1 encoder primitive");
    }
    // Every optimized lowering stays inside the declared volatile register contract and is
    // rejected once r11 is removed from abi.reg_graph (the regime loops all count in r11).
    for (const Example& e : lowerings) {
        const auto k = require(compile_unit(e.ir));
        const auto lcert = certify_unit(e.ir, k.code);
        expect(lcert.verified && (lcert.used_gprs & ~0x0f07u) == 0 && (lcert.used_vecs & ~0x003fu) == 0,
               "optimized lowering uses only rax, rcx, rdx, r8..r11, ymm0..ymm5");
        auto text = e.source;
        const auto pos = text.find("r10, r11, ");
        if (pos == std::string::npos) {
            expect(false, "lowering IR lacks the canonical clobber list");
            continue;
        }
        text.replace(pos, 10, "r10, ");
        expect(reports(certify_unit(parse(text), k.code), "abi.undeclared_reg"), "lowering certified without r11 declared");
        expect(!certify_unit(e.ir, d.code).verified, "filter lowering IR paired with dot machine code");
        expect(!certify_unit(dot.ir, k.code).verified, "dot IR paired with filter lowering machine code");
    }
    // The AOT default must be the regime plan the bake-off selected, and differ from v0.1.
    const auto aot = templates::filter_gt_f32_aot(64);
    expect(aot.regime_plan == "N=0..4096: direct_2x; N=4097..196608: direct_2x+prefetcht0[out+256]; N>=196609: direct_2x",
           "AOT default regime plan");
    expect(f.template_name == templates::kFilterAot, "examples/filter_gt_f32.jots selects the AOT default");

    auto arena = require(LockedArena::create(4096));
    expect(arena.alloc<float>(SIZE_MAX / sizeof(float) + 1) == nullptr, "arena allocation size wraps to zero");
    failures += phase1_review_checks();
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
        // filters[0] is the AOT default (examples/filter_gt_f32.jots); the rest are the
        // v0.1 baseline and the two v0.1.1 candidates kept for A/B comparison.
        const Example filters[] = {
            example("filter_gt_f32.jots", KernelAbi::FilterGtF32,
                    "7b7ec4dfe8abd4b475cc05e194eb2f4e088234143665f4cca2579018177b91be"),
            example("filter_gt_f32_v01.jots", KernelAbi::FilterGtF32,
                    "3fa1f46f801b96ca89d493dcc3489ceb34123f9f47580e4490ba17f981eba584"),
            example("filter_gt_f32_c1.jots", KernelAbi::FilterGtF32,
                    "4923c493e5dc32e9ff6c4418cff9122263b6f084c06e97c92ca02cb413f17737"),
            example("filter_gt_f32_a1.jots", KernelAbi::FilterGtF32,
                    "333fed91d1c0c2cd8da56d7946dd7dd3bb8aa0409fdf005fee2a3cfe95237b61"),
        };
        const Example& filter = filters[0];
        test_codec(dot);
        for (const Example& f : filters) test_codec(f);
        test_bad_binary();
        std::puts("[1/6] PASS  IR codec, Merkle roots, SHA-256 and 4096 guarded decoder inputs");
        test_bad_code();
        test_decoder_buffers();
        const ExecutableUnit dot_unit = test_unit(dot);
        std::vector<ExecutableUnit> filter_units;
        for (const Example& f : filters) filter_units.push_back(test_unit(f));
        std::puts("[2/6] PASS  validators, certificates, RX mappings and 8192 guarded decoder inputs (4 filter lowerings)");
        for (const auto& u : filter_units) test_guard_pages(Kernels{dot_unit, u});
        std::puts("[3/6] PASS  PAGE_NOACCESS, canaries, 510 vector and tail masks, FFI gates");
        for (const auto& u : filter_units) test_ieee(Kernels{dot_unit, u});
        std::puts("[4/6] PASS  IEEE-754, condition-scaled dot bounds and bit-exact stable filtering");
        for (const auto& u : filter_units) test_abi(Kernels{dot_unit, u});
        std::puts("[5/6] PASS  Win64 nonvolatile registers and MXCSR (every AOT regime entry)");
        static constexpr const char* kNames[] = {"aot_default", "v01", "c1", "a1"};
        for (size_t i = 0; i < filter_units.size(); ++i) test_regime_boundaries(filter_units[i], kNames[i]);
        std::puts("[6/6] PASS  AOT regime boundaries: 15 N x out%64 in {0,32} x 6 selectivity patterns, PAGE_NOACCESS");
        if (review && !review_checks(dot, filter, std::span<const Example>(filters))) return 1;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL  %s\n", e.what());
        return 1;
    }
}
