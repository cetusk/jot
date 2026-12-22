// Milestone 0.1.1 through Phase 4.5, Win64 and SysV / AVX2. Mutated machine code is for static checks only.
#include "jot_realtime.hpp"
#include "jot_cuda_runtime.hpp"
#include "jot_aot_emit.hpp"
#include "jot_cache.hpp"
#include "jot_runtime_win64.hpp"
#include "jot_superopt.hpp"
#include "jot_x64_encoder.hpp"
#include "jot_multicore.hpp"
#include "jot_projector.hpp"
#include "jot_stdlib.hpp"
#include <ranges>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <future>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <source_location>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <tlhelp32.h>
#else
#include <dlfcn.h>
#include <csetjmp>
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <sys/resource.h>
#include <unistd.h>

#include <map>
#include <set>
#endif

namespace {
using namespace jot;
using Bytes = std::vector<uint8_t>;
using View = std::span<const uint8_t>;
using abi::KernelAbi;

#ifndef _WIN32
// =====================================================================================
// POSIX stand-ins for the few Win32 names the assertions below are written against, each backed by
// the equivalent Linux primitive, so every check reads (and is counted) identically on both hosts.
// =====================================================================================
using DWORD = uint32_t;

DWORD GetCurrentProcessId() { return DWORD(getpid()); }
// Milliseconds of a monotonic clock (CLOCK_MONOTONIC).
uint64_t GetTickCount64() {
    return uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

// VirtualQuery: the protection of the mapping containing p (/proc/self/maps) as a PAGE_* constant.
constexpr DWORD PAGE_NOACCESS = 0x01, PAGE_READONLY = 0x02, PAGE_READWRITE = 0x04, PAGE_EXECUTE_READ = 0x20,
                PAGE_EXECUTE_READWRITE = 0x40;
struct MEMORY_BASIC_INFORMATION {
    DWORD Protect = 0;
};
size_t VirtualQuery(const void* p, MEMORY_BASIC_INFORMATION* info, size_t bytes) {
    const auto prot = plat::query_protection(p);
    if (!prot || bytes < sizeof(*info)) return 0;
    const std::string& m = *prot;
    info->Protect = m == "r-x" ? PAGE_EXECUTE_READ : m == "r--" ? PAGE_READONLY : m == "rw-" ? PAGE_READWRITE
                  : m == "rwx" ? PAGE_EXECUTE_READWRITE : m == "---" ? PAGE_NOACCESS : 0;
    return sizeof(*info);
}

// Win64 register snapshot (the CONTEXT subset check_preserved reads).
struct M128A {
    uint64_t Low;
    int64_t High;
};
struct XMM_SAVE_AREA32 {
    M128A XmmRegisters[16];
};
constexpr DWORD CONTEXT_CONTROL = 0x1, CONTEXT_INTEGER = 0x2, CONTEXT_FLOATING_POINT = 0x8;
struct CONTEXT {
    DWORD ContextFlags = 0;
    DWORD MxCsr = 0;
    uint64_t Rsp = 0, Rbx = 0, Rbp = 0, Rsi = 0, Rdi = 0, R12 = 0, R13 = 0, R14 = 0, R15 = 0;
    XMM_SAVE_AREA32 FltSave{};
};

// The Win64 probe trampoline (jot_qa_win64_probe_call, below) seeds every Win64 non-volatile register
// (rbx rbp rsi rdi r12..r15, xmm6..15) with a distinct sentinel, records it with rsp and MXCSR, enters
// the unit with the Win64 convention (rcx rdx r8 r9 + xmm0..3 from the same four argument slots, a
// 16-byte-aligned rsp and 32 bytes of shadow space), and records the same registers right after the
// call returns -- the RtlCaptureContext pair the Windows build takes around the call.
struct Win64RegState {
    uint64_t rbx, rbp, rsi, rdi, r12, r13, r14, r15, rsp;  // +0 .. +64
    uint32_t mxcsr, pad0;                                  // +72
    uint8_t xmm[10][16];                                   // +80: xmm6 .. xmm15
};
struct Win64ProbeFrame {
    uint64_t fn;           // +0
    uint64_t args[4];      // +8: rcx / xmm0, rdx / xmm1, r8 / xmm2, r9 / xmm3
    uint64_t rax;          // +40
    uint64_t xmm0[2];      // +48
    Win64RegState before;  // +64
    Win64RegState after;   // +304
};
static_assert(sizeof(Win64RegState) == 240 && offsetof(Win64RegState, mxcsr) == 72 && offsetof(Win64RegState, xmm) == 80);
static_assert(offsetof(Win64ProbeFrame, before) == 64 && offsetof(Win64ProbeFrame, after) == 304);
}  // namespace

extern "C" void jot_qa_win64_probe_call(void* frame);  // Win64ProbeFrame*
asm(R"(
    .text
    .p2align 4
    .globl jot_qa_win64_probe_call
    .type jot_qa_win64_probe_call, @function
jot_qa_win64_probe_call:
    endbr64
    push %rbp
    push %rbx
    push %r12
    push %r13
    push %r14
    push %r15
    sub $56, %rsp                 # rsp % 16 == 0 at the call; [rsp, rsp+32) = Win64 shadow space
    mov %rdi, 32(%rsp)            # frame pointer, outside the shadow space
    mov %rdi, %rax
    mov 64+0(%rax), %rbx
    mov 64+8(%rax), %rbp
    mov 64+16(%rax), %rsi
    mov 64+24(%rax), %rdi
    mov 64+32(%rax), %r12
    mov 64+40(%rax), %r13
    mov 64+48(%rax), %r14
    mov 64+56(%rax), %r15
    movdqu 64+80(%rax), %xmm6
    movdqu 64+96(%rax), %xmm7
    movdqu 64+112(%rax), %xmm8
    movdqu 64+128(%rax), %xmm9
    movdqu 64+144(%rax), %xmm10
    movdqu 64+160(%rax), %xmm11
    movdqu 64+176(%rax), %xmm12
    movdqu 64+192(%rax), %xmm13
    movdqu 64+208(%rax), %xmm14
    movdqu 64+224(%rax), %xmm15
    stmxcsr 64+72(%rax)
    mov %rsp, 64+64(%rax)
    mov 8(%rax), %rcx
    mov 16(%rax), %rdx
    mov 24(%rax), %r8
    mov 32(%rax), %r9
    movq %rcx, %xmm0
    movq %rdx, %xmm1
    movq %r8, %xmm2
    movq %r9, %xmm3
    call *(%rax)
    mov 32(%rsp), %r11            # r11 is volatile in both ABIs
    mov %rax, 40(%r11)
    movdqu %xmm0, 48(%r11)
    mov %rbx, 304+0(%r11)
    mov %rbp, 304+8(%r11)
    mov %rsi, 304+16(%r11)
    mov %rdi, 304+24(%r11)
    mov %r12, 304+32(%r11)
    mov %r13, 304+40(%r11)
    mov %r14, 304+48(%r11)
    mov %r15, 304+56(%r11)
    mov %rsp, 304+64(%r11)
    stmxcsr 304+72(%r11)
    movdqu %xmm6, 304+80(%r11)
    movdqu %xmm7, 304+96(%r11)
    movdqu %xmm8, 304+112(%r11)
    movdqu %xmm9, 304+128(%r11)
    movdqu %xmm10, 304+144(%r11)
    movdqu %xmm11, 304+160(%r11)
    movdqu %xmm12, 304+176(%r11)
    movdqu %xmm13, 304+192(%r11)
    movdqu %xmm14, 304+208(%r11)
    movdqu %xmm15, 304+224(%r11)
    add $56, %rsp
    pop %r15
    pop %r14
    pop %r13
    pop %r12
    pop %rbx
    pop %rbp
    ret
    .size jot_qa_win64_probe_call, .-jot_qa_win64_probe_call
)");

namespace {

template <class T>
uint64_t win64_arg_bits(T v) {
    if constexpr (std::is_same_v<T, std::nullptr_t>) return 0;
    else if constexpr (std::is_pointer_v<T>) return uint64_t(reinterpret_cast<uintptr_t>(v));
    else if constexpr (std::is_same_v<T, float>) return std::bit_cast<uint32_t>(v);
    else if constexpr (std::is_same_v<T, double>) return std::bit_cast<uint64_t>(v);
    else {
        static_assert(std::is_integral_v<T>, "Win64 probe arguments are pointers, integers, float or double");
        return uint64_t(v);
    }
}

void to_context(const Win64RegState& r, CONTEXT& c) {
    c = CONTEXT{};
    c.ContextFlags = CONTEXT_INTEGER | CONTEXT_FLOATING_POINT | CONTEXT_CONTROL;
    c.MxCsr = r.mxcsr;
    c.Rsp = r.rsp;
    c.Rbx = r.rbx;
    c.Rbp = r.rbp;
    c.Rsi = r.rsi;
    c.Rdi = r.rdi;
    c.R12 = r.r12;
    c.R13 = r.r13;
    c.R14 = r.r14;
    c.R15 = r.r15;
    for (size_t i = 0; i < 10; ++i) std::memcpy(&c.FltSave.XmmRegisters[6 + i], r.xmm[i], 16);
}

// Calls a JOT_MS_ABI function pointer (a verified unit, or a Win64 bridge) through the probe trampoline.
template <class Fn, class... Args>
auto win64_snapshot(CONTEXT& before, CONTEXT& after, Fn fn, Args... args) {
    static_assert(sizeof...(Args) <= 4, "register arguments only");
    using R = std::invoke_result_t<Fn, Args...>;
    Win64ProbeFrame f{};
    f.fn = uint64_t(reinterpret_cast<uintptr_t>(fn));
    size_t i = 0;
    ((f.args[i++] = win64_arg_bits(args)), ...);
    const uint64_t gpr[8] = {0xB0B1B2B3B4B5B6B7ull, 0x8BADF00D8BADF00Dull, 0x5151515151515151ull, 0xD1D1D1D1D1D1D1D1ull,
                             0x1212121212121212ull, 0x1313131313131313ull, 0x1414141414141414ull, 0x1515151515151515ull};
    std::memcpy(&f.before, gpr, sizeof(gpr));
    for (size_t r = 0; r < 10; ++r) {
        for (size_t b = 0; b < 16; ++b) f.before.xmm[r][b] = uint8_t(0x60 + 16 * r + b);
    }
    jot_qa_win64_probe_call(&f);
    to_context(f.before, before);
    to_context(f.after, after);
    if constexpr (std::is_void_v<R>) return;
    else if constexpr (std::is_same_v<R, float>) return std::bit_cast<float>(uint32_t(f.xmm0[0]));
    else if constexpr (std::is_same_v<R, double>) return std::bit_cast<double>(f.xmm0[0]);
    else if constexpr (std::is_same_v<R, bool>) return (f.rax & 0xFF) != 0;  // Win64: al only
    else return static_cast<R>(f.rax);
}
#endif

void check(bool ok, std::string_view what, std::source_location site = std::source_location::current()) {
    if (!ok) throw std::runtime_error(std::format("line {}: {}", site.line(), what));
}

template <typename T>
T require(std::expected<T, std::string> result) {
    if (!result) throw std::runtime_error(result.error());
    return std::move(*result);
}

void require(std::expected<void, std::string> result) {
    if (!result) throw std::runtime_error(result.error());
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
#ifndef _WIN32
    explicit Guarded(size_t bytes) {
        const size_t page = plat::page_size();
        capacity_ = ((bytes + page - 1) / page) * page;
        void* region = mmap(nullptr, capacity_ + 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (region == MAP_FAILED) throw std::runtime_error(sys_error("mmap"));
        region_ = static_cast<uint8_t*>(region);
        base_ = region_ + page;
        if (mprotect(region_, page, PROT_NONE) != 0 || mprotect(base_ + capacity_, page, PROT_NONE) != 0) {
            const auto error = sys_error("mprotect(PROT_NONE)");
            munmap(region_, capacity_ + 2 * page);
            throw std::runtime_error(error);
        }
    }
    Guarded(const Guarded&) = delete;
    Guarded& operator=(const Guarded&) = delete;
    ~Guarded() { munmap(region_, capacity_ + 2 * plat::page_size()); }
#else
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
#endif

    View copy(View src, bool at_start = false) {
        auto* dst = last(src.size());
        if (at_start) dst = base_;
        if (!src.empty()) std::memcpy(dst, src.data(), src.size());
        return {dst, src.size()};
    }
    float* floats(size_t n) { return reinterpret_cast<float*>(last(n * sizeof(float))); }
    template<class T> T* tail(size_t n) { return reinterpret_cast<T*>(last(n * sizeof(T))); }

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
            const float got = invoke_unit(k.dot.entry<DotRawFn>(), n, a, b, &abi::kRodata);
            check(got == expected, std::format("dot guard N={} mask={}", n, mask));
            const auto count = invoke_unit(k.filter.entry<FilterRawFn>(), n, a, out, &ctx);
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
#ifndef _WIN32
template <class Fn, class A, class P, class C>
JOT_NOINLINE auto snapshot_call(CONTEXT& before, CONTEXT& after, Fn fn, uint64_t n, A a, P second, const C* context) {
    return win64_snapshot(before, after, fn, n, a, second, context);
}
#else
template <class Fn, class A, class P, class C>
__declspec(noinline) auto snapshot_call(CONTEXT& before, CONTEXT& after, Fn fn, uint64_t n,
                                        A a, P second, const C* context) {
    RtlCaptureContext(&before);
    if constexpr (std::is_void_v<decltype(fn(n, a, second, context))>) {
        fn(n, a, second, context);
        RtlCaptureContext(&after);
        // Block MSVC's tail call to RtlCaptureContext, which would restore the
        // wrapper's own saved registers and RSP before the second snapshot.
        volatile DWORD flags = after.ContextFlags;
        (void)flags;
    } else {
        volatile auto result = fn(n, a, second, context);
        RtlCaptureContext(&after);
        return result;
    }
}
#endif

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

// 7. Pure decoder checks. Even a complete, well-formed epilogue must not hide a bad VSIB.
void test_vsib() {
    auto rejects_with = [](Bytes b, std::string_view code) {
        for (int x : {0xc5, 0xf8, 0x77, 0xc3}) b.push_back(static_cast<uint8_t>(x));
        return reports(verify_machine_code(b), code);
    };
    // ---- VSIB: vgatherdps (VEX.256.66.0F38.W0 92 /r) ------------------------------------
    {
        CodeBuffer b;
        Asm a(b);
        a.vgatherdps(5, x64::RCX, 3, 4, 0, 4, true);
        check(b.bytes == Bytes{0xc4, 0xe2, 0x5d, 0x92, 0x2c, 0x99}, "vgatherdps ymm5, [rcx+ymm3*4], ymm4 bytes");
        CodeBuffer b2;
        Asm a2(b2);
        a2.vgatherdps(3, x64::RCX, 4, 4, 0, 5, true);  // VSIB index 100b is ymm4 (not "no index")
        check(b2.bytes == Bytes{0xc4, 0xe2, 0x55, 0x92, 0x1c, 0xa1}, "vgatherdps with ymm4 as VSIB index bytes");
        for (const Bytes* g : {&b.bytes, &b2.bytes}) {
            Bytes unit = *g;
            for (int x : {0xc5, 0xf8, 0x77, 0xc3}) unit.push_back(static_cast<uint8_t>(x));
            const auto c = verify_machine_code(unit);
            check(c.verified && c.listing.front().mnemonic == "vgatherdps" && !c.writes_memory, "TCB decodes vgatherdps (read-only)");
        }
        bool threw = false;
        try {
            CodeBuffer bx;
            Asm ax(bx);
            ax.vgatherdps(4, x64::RCX, 3, 4, 0, 4, true);
        } catch (const std::logic_error&) {
            threw = true;
        }
        check(threw, "encoder refuses vgatherdps with dst == mask");
    }
    check(rejects_with({0xc4, 0xe2, 0x65, 0x92, 0x1c, 0x99}, "decode.ud"), "vgatherdps dst == mask is #UD");
    check(rejects_with({0xc4, 0xe2, 0x5d, 0x92, 0x1c, 0x99}, "decode.ud"), "vgatherdps dst == index is #UD");
    check(rejects_with({0xc4, 0xe2, 0x5d, 0x92, 0x2c, 0xa1}, "decode.ud"), "vgatherdps mask == index is #UD");
    check(rejects_with({0xc4, 0xe2, 0x5d, 0x92, 0xec}, "decode.ud"), "vgatherdps register form (mod == 3) is #UD");
    check(rejects_with({0xc4, 0xe2, 0x5d, 0x92, 0x2a}, "decode.ud"), "vgatherdps without SIB (rm != 100b) is #UD");
    check(rejects_with({0xc4, 0xe2, 0x5d, 0x92, 0x2c, 0x9d, 0, 0, 0, 0}, "decode.vsib_no_base"),
           "vgatherdps [disp32 + ymm*4] (no base) is rejected");
    check(!verify_machine_code(Bytes{0xc4, 0xe2, 0xdd, 0x92, 0x2c, 0x99, 0xc5, 0xf8, 0x77, 0xc3}).verified,
           "vgatherdpd (W1) is outside the verified subset");
    check(!verify_machine_code(Bytes{0xc4, 0xa2, 0x5d, 0x92, 0x2c, 0x99, 0xc5, 0xf8, 0x77, 0xc3}).verified,
           "vgatherdps with VSIB index ymm11 (Win64 non-volatile) is rejected");
    check(rejects_with({0xc5, 0xf2, 0x10, 0x00}, "decode.ud"), "vmovss xmm, [mem] with vvvv != 1111b is #UD");
    check(verify_machine_code(Bytes{0xc5, 0xfa, 0x10, 0x00, 0xc5, 0xf8, 0x77, 0xc3}).verified, "vmovss xmm0, [rax] decodes");
    check(rejects_with({0xc4, 0xe2, 0x5d, 0x92, 0x2c, 0xb1}, "abi.nonvolatile_reg"), "VSIB index ymm6");
    check(rejects_with({0xc4, 0xe2, 0x5d, 0x92, 0x2c, 0x9b}, "abi.nonvolatile_reg"), "VSIB base rbx");
    check(rejects_with({0xc4, 0xc2, 0x5d, 0x92, 0x2c, 0x9c}, "abi.nonvolatile_reg"), "VSIB base r12");
    const auto xmm = verify_machine_code(Bytes{0xc4, 0xe2, 0x51, 0x92, 0x1c, 0xa1, 0xc3});
    check(xmm.verified && xmm.used_vecs == 0x38 && xmm.used_gprs == 2, "128-bit VSIB uses xmm3, xmm4, xmm5 and rcx");
    check(rejects_with({0xc5, 0xf2, 0x11, 0x00}, "decode.ud"), "vmovss store with reserved vvvv");
    const auto store = verify_machine_code(Bytes{0xc5, 0xfa, 0x11, 0x08, 0xc3});
    check(store.verified && store.writes_memory && store.used_vecs == 2, "vmovss store classification");
}

UnitIR mutate(const Example& e, std::string_view from, std::string_view to) {
    std::string t = e.source;
    const size_t p = t.find(from);
    check(p != std::string::npos, std::format("mutation anchor '{}' missing", from));
    t.replace(p, from.size(), to);
    return parse(t);
}

struct WaveUnit {
    Example input;
    CacheEntry entry;
    ExecutableUnit unit;

    WaveUnit(const char* file, KernelAbi kind, std::string_view root) : input(example(file, kind, root)) {
        const auto& ir = input.ir;
        const auto irc = verify_ir(ir);
        check(irc.ok && irc.contract.lowering == "wave_ssa" && !input.source.contains("uop.template"), file);
        auto k = require(compile_unit(ir));
        check(k.abi == kind, std::format("{} ABI tag", file));
        entry.unit_name = k.unit_name;
        entry.template_name = k.template_name;
        entry.abi = uint32_t(k.abi);
        entry.code = std::move(k.code);
        entry.ir_root = merkle_root(ir);
        entry.key = ProofCache::cache_key(entry.ir_root);
        check(to_hex(entry.ir_root) == root, std::format("{} Merkle root", file));
        entry.cert = certify_unit(ir, entry.code);
        const auto& c = entry.cert;
        check(c.verified && certificate_intact(c) && c.sha256_ir == entry.ir_root, std::format("{} certificate", file));
        if (!irc.contract.has_spill_frame)
            check((c.used_gprs & ~0x0f07u) == 0 && (c.used_vecs & ~0x003fu) == 0, "volatile registers only");
        else
            check(c.uses_spill_frame && c.fn_spans == require(compile_wave_unit(ir)).fn_spans, "verified compiler spans");
        check(c.listing.size() == k.provenance.size(), "one provenance entry per instruction");
        for (size_t i = 0; i < c.listing.size(); ++i) {
            const auto& p = k.provenance[i];
            check(p.pc_offset == c.listing[i].offset && !p.layer2_op.empty() && !p.layer0_axiom.empty(),
                  "instruction boundary, SSA statement and obligation");
            entry.provenance.push_back({p.pc_offset, p.layer2_op, p.layer0_axiom, p.asm_desc});
        }
        entry.hybrid = verify_hybrid(ir, entry.code, c);
        const auto& h = entry.hybrid;
        for (const auto* t : {&h.tier1, &h.tier2, &h.tier3}) {
            check(t->pass && t->obligations && t->diagnostics.empty(),
                  std::format("{} {}: {}", file, t->name, t->diagnostics.empty() ? t->summary : t->diagnostics[0].message));
        }
        check(h.verified, std::format("{} hybrid verdict", file));
        // The CSR contract also includes 4-byte sealed inputs. X and Y require 32.
        const auto alignment = kind == KernelAbi::WaveGeneric ? irc.contract.min_align : std::max(32u, irc.contract.min_align);
        unit = require(ExecutableUnit::load(entry.code, c, k.abi, alignment));
        check(unit.loaded() && unit.code_hash() == c.sha256_code, file);
    }
};

struct WaveSuite {
    WaveUnit axpy{"axpy_f32.jots", KernelAbi::AxpyF32, kAxpyRoot};
    WaveUnit clamp{"clamp_sum_f32.jots", KernelAbi::ClampSumF32, kClampSumRoot};
    WaveUnit dot{"wave_dot_f32.jots", KernelAbi::DotF32, kWaveDotRoot};
    WaveUnit spmv{"spmv_csr_f32.jots", KernelAbi::SpmvCsrF32, kSpmvRoot};
};

// 8. The FFI requires aligned starts. For a partial vector, also call the verified
// vmovups/masked kernels directly with no padding between element N and PAGE_NOACCESS.
bool same_f32(float a, float b) {
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b) || (std::isnan(a) && std::isnan(b));
}

void test_wave_dense(const WaveSuite& w) {
    const MxcsrGuard restore;
    constexpr size_t bytes = (kMaxN + 7) * sizeof(float);
    Guarded gx(bytes), gy(bytes);
    CONTEXT before{}, after{};
    auto run = [&](size_t n) {
        auto* x = gx.floats(n);
        auto* y = gy.floats(n);
        float dot = 0, clamp = 0;
        constexpr float lo = 2, hi = 7, alpha = -3;
        for (size_t i = 0; i < n; ++i) {
            x[i] = float(int(i % 23) - 10);
            y[i] = float(i % 13 + 1);
            dot += x[i] * y[i];
            clamp += std::clamp(x[i], lo, hi);  // clamp(0) != 0 exposes an unmasked tail
        }
        using ffi_detail::f32_bits;
        using ffi_detail::ptr_bits;
        const abi::KernelCtx cs{&abi::kRodata, {n, ptr_bits(x), f32_bits(lo), f32_bits(hi)}};
        const abi::KernelCtx ax{&abi::kRodata, {n, ptr_bits(x), ptr_bits(y), f32_bits(alpha)}};
        const unsigned mxcsr = (n & 1) ? 0x1fa0u : 0x1f80u;
        _mm_setcsr(mxcsr);  // exact integer arithmetic, including all partial sums
        const float d = snapshot_call(before, after, w.dot.unit.entry<DotRawFn>(), n, x, y, &abi::kRodata);
        check_preserved(before, after);
        check(before.MxCsr == mxcsr && same_f32(d, dot), std::format("raw wave_dot N={}", n));
        const float c = snapshot_call(before, after, w.clamp.unit.entry<ClampSumRawFn>(), n, x, nullptr, &cs);
        check_preserved(before, after);
        check(before.MxCsr == mxcsr && same_f32(c, clamp), std::format("raw clamp_sum N={}", n));
        snapshot_call(before, after, w.axpy.unit.entry<AxpyRawFn>(), n, x, y, &ax);
        check_preserved(before, after);
        check(before.MxCsr == mxcsr, "raw axpy MXCSR setup");
        for (size_t i = 0; i < n; ++i) {
            check(y[i] == alpha * x[i] + float(i % 13 + 1), std::format("raw axpy N={} i={}", n, i));
        }

        const size_t rounded = (n + 7) & ~size_t{7};
        x = gx.floats(rounded);
        y = gy.floats(rounded);
        std::fill_n(x + n, rounded - n, kNaN);
        fill_canary(y + n, rounded - n);
        for (size_t i = 0; i < n; ++i) {
            x[i] = float(int(i % 23) - 10);
            y[i] = float(i % 13 + 1);
        }
        check(same_f32(require(ffi_call_dot_f32(w.dot.unit, n, x, y)), dot), "wave_dot FFI");
        check(same_f32(require(ffi_call_clamp_sum_f32(w.clamp.unit, n, x, lo, hi)), clamp), "clamp_sum FFI");
        check(ffi_call_axpy_f32(w.axpy.unit, n, x, y, alpha).has_value(), "axpy FFI");
        check(_mm_getcsr() == mxcsr, "dense gates changed MXCSR");
        for (size_t i = 0; i < n; ++i) check(y[i] == alpha * x[i] + float(i % 13 + 1), "axpy FFI result");

        // Isolate each special value in the last active lane. Never let an earlier
        // NaN hide a dropped subnormal, a wrong infinity sign or a missing FMA.
        constexpr float tiny = std::numeric_limits<float>::denorm_min();
        constexpr float a = 0x1.000002p0f;
        std::fill_n(x, n, 0.0f);
        for (float v : {kNaN, kInf, -kInf, -0.0f, tiny, -tiny, 0x1.fffffcp-1f}) {
            if (n == 0) break;
            x[n - 1] = v;
            std::fill_n(y, n, 1.0f);
            const float s = require(ffi_call_dot_f32(w.dot.unit, n, x, y));
            const float t = require(ffi_call_clamp_sum_f32(w.clamp.unit, n, x, -1, 1));
            check(same_f32(s, v + 0.0f), std::format("wave_dot IEEE N={} x={}", n, v));
            check(same_f32(t, std::clamp(v, -1.0f, 1.0f) + 0.0f), std::format("clamp_sum IEEE N={} x={}", n, v));
            y[n - 1] = v > 0.5f ? -1.0f : -0.0f;
            const float want = std::fma(a, v, y[n - 1]);
            check(ffi_call_axpy_f32(w.axpy.unit, n, x, y, a) && same_f32(y[n - 1], want),
                  std::format("axpy IEEE N={} x={}", n, v));
            check((_mm_getcsr() & ~0x3fu) == 0x1f80u, "dense IEEE changed MXCSR controls");
        }
        for (size_t i = n; i < rounded; ++i) check(std::bit_cast<uint32_t>(y[i]) == kCanary, "axpy tail store");
    };
    for (size_t n = 0; n <= 70; ++n) run(n);
    for (size_t n = 1023; n <= kMaxN; ++n) run(n);
    auto* a = gx.floats(32);
    check(!ffi_call_axpy_f32(w.axpy.unit, 9, a, a + 8, 1), "axpy partial overlap");
    check(!ffi_call_axpy_f32(w.axpy.unit, 8, nullptr, a, 1), "axpy NULL");
    check(!ffi_call_clamp_sum_f32(w.clamp.unit, 8, a + 1, 0, 1), "clamp_sum misalignment");
    check(!ffi_call_clamp_sum_f32(w.clamp.unit, UINT64_MAX, a, 0, 1), "clamp_sum overflow");
}

// 9. Sealing must validate the shape and the signed gather domain before publishing a handle.
void test_csr_rejections() {
    const uint32_t rp[]{0, 1, 2}, first[]{1, 1, 2}, decreasing[]{0, 2, 1};
    const uint32_t ci[]{0, 1}, bad_ci[]{0, 2};
    const float val[]{1, 2};
    auto reject = [](uint64_t cols, const uint32_t* rows, const uint32_t* indices, const float* v, std::string_view why) {
        auto result = SealedCsrMatrix::seal(2, cols, rows, indices, v);
        check(!result && result.error().contains(why), std::format("expected CSR rejection: {}", why));
    };
    reject(2, nullptr, ci, val, "row_ptr is NULL");
    reject(2, rp, nullptr, val, "col_idx is NULL");
    reject(2, rp, ci, nullptr, "val is NULL");
    reject(2, first, ci, val, "row_ptr[0]");
    reject(2, decreasing, ci, val, "not monotone");
    reject(2, rp, bad_ci, val, "index<X>");
    reject(uint64_t(INT32_MAX) + 1, rp, ci, val, "NCols");
    reject(2, rp, rp + 1, val, "overlap");
    reject(2, rp, ci, reinterpret_cast<const float*>(rp), "overlap");
    reject(2, rp, ci, reinterpret_cast<const float*>(ci), "overlap");
    check(SealedCsrMatrix::seal(2, INT32_MAX, rp, ci, val).has_value(), "largest legal gather domain");
}

void test_spmv(const ExecutableUnit& u) {
    test_csr_rejections();
    const MxcsrGuard restore;
    constexpr uint32_t rows = 40, cols = 64;
    Guarded gx(cols * sizeof(float)), gy(rows * sizeof(float));
    float* x = gx.floats(cols);
    float* y = gy.floats(rows);
    const uint32_t zero[rows + 1]{};
    auto empty = require(SealedCsrMatrix::seal(0, cols, zero, nullptr, nullptr));
    check(ffi_call_spmv_csr_f32(u, empty, x, cols, gy.floats(0)).has_value(), "SpMV zero rows");
    auto all_empty = require(SealedCsrMatrix::seal(rows, cols, zero, nullptr, nullptr));
    fill_canary(y, rows);
    check(ffi_call_spmv_csr_f32(u, all_empty, x, cols, y).has_value(), "SpMV NNZ=0");
    for (size_t r = 0; r < rows; ++r) check(same_f32(y[r], 0.0f), "empty row must produce +0");

    std::vector<uint32_t> rp{0}, ci;
    std::vector<float> val;
    uint32_t len = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        if (r != 0 && r != 8 && r != 17 && r != 18 && r != rows - 1) {
            ++len;
            for (uint32_t k = 0; k < len; ++k) {
                ci.push_back(k == len - 1 ? cols - 1 : mix32(r * 41 + k) % cols);
                val.push_back(float(int(mix32(r * 71 + k) % 103) - 51) / 13.0f);
            }
        }
        rp.push_back(uint32_t(ci.size()));
    }
    auto m = require(SealedCsrMatrix::seal(rows, cols, rp.data(), ci.data(), val.data()));
    check(len == 35 && m.nnz() == 630 && m.nrows() == rows && m.ncols() == cols && m.intact(), "CSR dimensions");
    MEMORY_BASIC_INFORMATION info{};
    check(VirtualQuery(m.image(), &info, sizeof(info)) == sizeof(info) && info.Protect == PAGE_READONLY, "CSR protection");
    for (uint32_t i = 0; i < cols; ++i) x[i] = float(int(mix32(i + 17) % 127) - 63) / 11.0f;
    check(!ffi_call_spmv_csr_f32(u, m, x, cols - 1, y), "SpMV NCols mismatch");
    check(!ffi_call_spmv_csr_f32(u, m, x, cols, x + 8), "SpMV X/Y overlap");
    check(!ffi_call_spmv_csr_f32(u, m, x, cols, const_cast<float*>(m.val())), "SpMV Y overlaps sealed values");
    check(!ffi_call_spmv_csr_f32(u, m, m.val(), cols, y), "SpMV X overlaps sealed values");
    check(!ffi_call_spmv_csr_f32(u, m, x, cols, nullptr), "SpMV NULL Y");
    check(!ffi_call_spmv_csr_f32(u, m, nullptr, cols, y), "SpMV NULL X");
    check(!ffi_call_spmv_csr_f32(u, {}, x, cols, y), "SpMV unsealed handle");

    fill_canary(y, rows);
    check(ffi_call_spmv_csr_f32(u, m, x, cols, y).has_value(), "SpMV guarded FFI");
    std::array<float, rows> original{};
    for (size_t r = 0; r < rows; ++r) {
        double sum = 0, mag = 0;
        for (size_t k = rp[r]; k < rp[r + 1]; ++k) {
            const double term = double(val[k]) * double(x[ci[k]]);
            sum += term;
            mag += std::abs(term);
        }
        const auto nnz = rp[r + 1] - rp[r];
        const double ku = double((nnz + 7) / 8 + 8) * 0x1p-24;
        const double bound = ku / (1.0 - ku) * mag;
        check(std::abs(double(y[r]) - sum) <= bound && (nnz || same_f32(y[r], 0.0f)),
              std::format("SpMV row {} len={} got {} expected {} +/- {}", r, nnz, y[r], sum, bound));
        original[r] = y[r];
    }
    const auto digest = m.digest();
    std::fill(rp.begin(), rp.end(), 0);
    std::fill(ci.begin(), ci.end(), 0);
    std::fill(val.begin(), val.end(), 0.0f);
    check(m.intact() && m.digest() == digest && m.row_ptr()[rows] == 630 && m.col_idx()[0] == cols - 1,
          "caller mutation changed the sealed image");
    fill_canary(y, rows);
    _mm_setcsr(0x1fbf);  // inexact operands: pre-set all volatile sticky flags
    check(ffi_call_spmv_csr_f32(u, m, x, cols, y) && _mm_getcsr() == 0x1fbf, "SpMV FFI MXCSR");
    check(std::ranges::equal(original, std::span(y, rows), same_f32), "SpMV changed after caller mutation");

    using ffi_detail::ptr_bits;
    const abi::KernelCtx ctx{&abi::kRodata, {rows, ptr_bits(m.row_ptr()), ptr_bits(m.col_idx()), ptr_bits(m.val()),
                                             ptr_bits(x), ptr_bits(y)}};
    fill_canary(y, rows);
    CONTEXT before{}, after{};
    snapshot_call(before, after, u.entry<SpmvRawFn>(), rows, m.row_ptr(), m.col_idx(), &ctx);
    check_preserved(before, after);
    check(before.MxCsr == 0x1fbf && std::ranges::equal(original, std::span(y, rows), same_f32), "SpMV raw ABI");
}

// 10. Validate returned assignments against the original clauses, independently
// of the solver's literal encoding, watched lists and learned clauses.
using Cnf = std::vector<std::vector<int32_t>>;

Cnf pigeonhole(int pigeons, int holes) {
    auto var = [holes](int p, int h) { return 1 + p * holes + h; };
    Cnf clauses;
    for (int p = 0; p < pigeons; ++p) {
        std::vector<int32_t> row;
        for (int h = 0; h < holes; ++h) {
            row.push_back(var(p, h));
            for (int q = 0; q < p; ++q) clauses.push_back({-var(p, h), -var(q, h)});
        }
        clauses.push_back(std::move(row));
    }
    return clauses;
}

void test_sat_bv() {
    using sat::Result;
    const auto square = pigeonhole(3, 3);
    const auto sat = sat_solve(9, square);
    check(sat.result == Result::Sat && sat.model.size() == 9, "PHP(3,3) SAT model");
    for (const auto& clause : square) {
        check(std::ranges::any_of(clause, [&](int x) { return sat.model[size_t(std::abs(x) - 1)] == (x > 0); }),
              "SAT model falsifies a clause");
    }
    for (int h : {2, 3}) {
        const auto php = pigeonhole(h + 1, h);
        const auto unsat = sat_solve(h * (h + 1), php);
        check(unsat.result == Result::Unsat && unsat.model.empty(), std::format("PHP({},{}) UNSAT", h + 1, h));
    }
    check(sat_solve(12, pigeonhole(4, 3), 1).result == Result::Unknown, "conflict budget must fail closed");
    check(sat_solve(2, Cnf{{1, 3}}).result == Result::Unknown, "out-of-range DIMACS variable");
    check(sat_solve(2, Cnf{{}}).result == Result::Unsat, "empty clause");
    check(sat_solve(2, Cnf{{1, 1}, {-1, 2}, {-2, 2}}).result == Result::Sat, "duplicates and tautology");

    bv::BvSolver s;
    const auto n = s.var("N", 64);
    auto c = [](uint64_t value) { return bv::BvSolver::constant(value, 64); };
    auto partition = [&](uint64_t mask) {
        const auto main = s.mul_const(s.lshr(n, 5), 32);
        const auto cleanup = s.mul_const(s.and_(s.lshr(n, 3), c(mask)), 8);
        return s.add(s.add(main, cleanup), s.and_(n, c(7)));
    };
    const auto good = bv_prove_equal(s, partition(3), n);
    check(good.proven && !good.refuted && good.counterexample.empty(), "64-bit partition identity");
    const auto carry = bv_prove_equal(s, s.sub(s.add(n, c(1)), c(1)), n);
    check(carry.proven && !carry.refuted, "64-bit modular carry and borrow");
    const auto bad = bv_prove_equal(s, partition(1), n);
    check(!bad.proven && bad.refuted && bad.counterexample.size() == 1 && bad.counterexample[0].first == "N",
          "missing SAT counterexample for wrong cleanup mask");
    const uint64_t v = bad.counterexample[0].second;
    check((v >> 5) * 32 + ((v >> 3) & 1) * 8 + (v & 7) != v, "counterexample does not replay");
    s.assume(s.ult(n, c(16)));
    check(bv_prove_equal(s, partition(1), n).proven, "wrong mask agrees below 16");
    s.clear_assumptions();
    s.assume(s.eq(n, c(16)));
    const auto first = bv_prove_equal(s, partition(1), n);
    check(first.refuted && first.counterexample.at(0).second == 16, "first invalid cleanup at N=16");
}

bool reports(const TierReport& t, std::string_view diagnostic) {
    return !t.pass && std::ranges::any_of(t.diagnostics, [&](const Diagnostic& d) { return d.code == diagnostic; });
}

// Re-certify each negative fixture so a stale code/IR hash cannot satisfy a tier test.
VerificationCertificate recertify(const UnitIR& ir, View code) {
    auto c = certify_unit(ir, code);
    check(c.verified && certificate_intact(c), "negative fixture did not reach hybrid verification");
    return c;
}

void test_hybrid_rejections(const WaveSuite& w) {
    auto algebra = [](const WaveUnit& u, std::string_view from, std::string_view to, std::string_view diag) {
        const auto ir = mutate(u.input, from, to);
        const auto& code = u.entry.code;
        const auto r = verify_tier1_algebra(ir, code, recertify(ir, code));
        check(reports(r, diag), std::format("{} must report {}", u.entry.unit_name, diag));
    };
    algebra(w.dot, "ceil_div(N, 32) + 12", "1", "tier1.gamma_budget_exceeded");
    // Literal 1 removes the only row_len reference, so the verifier may lose
    // its row model. Keep a second, equivalent bound to exercise the budget itself.
    const auto tight = mutate(w.spmv.input, "ceil_div(row_len(r), 8) + 8", "1");
    const auto& sp = w.spmv.entry.code;
    const auto row = verify_tier1_algebra(tight, sp, recertify(tight, sp));
    check(reports(row, "tier1.gamma_budget_exceeded") || reports(row, "tier1.depth_interp"), "SpMV gamma_f32(1)");
    algebra(w.spmv, "ceil_div(row_len(r), 8) + 8", "1 + 0 * row_len(r)", "tier1.gamma_budget_exceeded");
    algebra(w.clamp, "bounded_reassoc", "strict_ieee", "tier1.strict_unrolled_reduction");
    algebra(w.axpy, "fma(alpha, X[i], Y[i])", "fma(alpha, Y[i], X[i])", "tier1.strict_tree_mismatch");

    const auto& ir = w.dot.input.ir;
    const auto& e = w.dot.entry;
    const auto& inst = e.cert.listing;
    auto mask = std::ranges::find_if(inst, [&](const DecodedInst& i) {
        return i.mnemonic == "and" && i.length == 3 && e.code[i.offset] == 0x83 &&
               e.code[i.offset + 1] == 0xe0 && e.code[i.offset + 2] == 3;
    });
    check(mask != inst.end(), "missing and eax, 3");
    auto code = e.code;
    code[mask->offset + 2] = 1;
    const auto c = recertify(ir, code);
    check(reports(verify_tier2_smt(ir, code, c), "tier2.partition_unbound"), "Tier 2 cleanup mask");
    check(reports(verify_tier3_loop(ir, code, c), "tier3.coverage"), "Tier 3 missing cleanup elements");

    const auto guard = std::ranges::find_if(inst, [](const auto& i) { return i.flow == Flow::Jcc; });
    check(guard != inst.end() && guard->length == 6 && e.code[guard->offset] == 0x0f &&
          e.code[guard->offset + 1] == 0x84, "missing jz guard before main loop");
    code = e.code;
    code[guard->offset + 1] ^= 1;  // jz -> jnz: skips both loops whenever N >= 8
    const auto loop = verify_tier3_loop(ir, code, recertify(ir, code));
    check(reports(loop, "tier3.coverage"), "Tier 3 inverted loop guard");

    auto reject = [](const HybridVerifyReport& h, std::string_view why) {
        check(!h.verified && reports(h.tier1, why) && reports(h.tier2, why) && reports(h.tier3, why), why);
    };
    auto unverified = e.cert;
    unverified.verified = false;
    unverified.cert_digest = compute_cert_digest(unverified);
    reject(verify_hybrid(ir, e.code, unverified), "hybrid.tcb_precondition");
    auto changed = e.cert;
    changed.listing.front().mnemonic = "changed";
    reject(verify_hybrid(ir, e.code, changed), "hybrid.tcb_precondition");
    reject(verify_hybrid(ir, code, e.cert), "hybrid.binding");
    reject(verify_hybrid(w.clamp.input.ir, e.code, e.cert), "hybrid.binding");
}

// 11. Each test process owns a fresh directory. Leave the user's cache untouched.
namespace fs = std::filesystem;
struct TempCache {
    // A filtered suite may need a second directory in the same clock tick.
    inline static std::atomic<unsigned> next{0};
    const fs::path path = fs::temp_directory_path() / std::format("jot_qa_{}_{}_{}", GetCurrentProcessId(), GetTickCount64(), next++);
    TempCache() { check(fs::create_directory(path), "could not create private cache directory"); }
    TempCache(const TempCache&) = delete;
    TempCache& operator=(const TempCache&) = delete;
    ~TempCache() {
        std::error_code ec;
        fs::remove_all(path, ec);
        if (ec) std::fprintf(stderr, "failed to remove test cache (error %d)\n", ec.value());
    }
};

void flip_file_byte(const fs::path& path) {
    const auto offset = std::streamoff(fs::file_size(path) / 2);
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    char value = 0;
    check(bool(file.seekg(offset).get(value)), "read cache byte");
    file.seekp(offset).put(char(value ^ 1));
    file.close();
    check(bool(file), "write cache byte");
}

void test_cache(const WaveSuite& w) {
    const TempCache temp;
    const auto& a = w.axpy.entry;
    const auto& b = w.clamp.entry;
    const auto& c = w.dot.entry;
    uint64_t quota = 0;
    {
        ProofCache cache(temp.path / "roundtrip");
        for (const auto* e : {&a, &b, &c, &w.spmv.entry}) {
            check(!cache.get(e->key, e->ir_root), "new key must miss");
            check(cache.put(*e), "verified entry must fit");
            // Derive a small cap from real serialized sizes (including variable-length timings).
            if (e == &c) quota = cache.total_bytes() - 1;
        }
        check(cache.stats().misses == 4 && cache.stats().puts == 4, "cache cold counts");
    }
    {
        ProofCache cache(temp.path / "roundtrip");
        for (const auto* e : {&a, &b, &c, &w.spmv.entry}) {
            const auto hit = cache.get(e->key, e->ir_root);
            check(hit && hit->code == e->code && hit->abi == e->abi && hit->cert.cert_digest == e->cert.cert_digest &&
                  certificate_intact(hit->cert) && hit->hybrid.verified && hit->provenance.size() == e->provenance.size() &&
                  hit->hybrid.tier2.proofs == e->hybrid.tier2.proofs, "cache round-trip contents");
            auto rx = require(ExecutableUnit::load(hit->code, hit->cert, KernelAbi(hit->abi), 32));
            check(rx.loaded() && rx.code_hash() == sha256(e->code), "cache hit RX recheck");
        }
        check(cache.stats().hits == 4, "reopened cache hit count");
        const auto blob = cache.blob_path(a.key);
        flip_file_byte(blob);
        check(!cache.get(a.key, a.ir_root) && !cache.contains(a.key) && !fs::exists(blob) &&
              cache.stats().corrupt_evictions == 1 && cache.stats().misses == 1, "damaged blob must miss and be evicted");
        check(cache.get(b.key, b.ir_root).has_value(), "damage must be isolated");
        flip_file_byte(cache.index_path());
    }
    {
        ProofCache cache(temp.path / "roundtrip");
        check(!cache.size() && !cache.get(b.key, b.ir_root) && !fs::exists(cache.blob_path(b.key)), "corrupt index recovery");
        check(cache.put(b) && cache.get(b.key, b.ir_root), "recovered cache accepts new entries");
    }
    const auto path = temp.path / "lru";
    {
        ProofCache cache(path, quota);
        check(cache.put(a) && cache.put(b) && cache.size() == 2, "two units fit before eviction");
        check(cache.get(a.key, a.ir_root).has_value(), "refresh oldest unit");
    }
    ProofCache cache(path, quota);
    check(cache.put(c) && cache.stats().evictions == 1, "third unit crosses quota");
    check(cache.contains(a.key) && cache.contains(c.key) && !cache.contains(b.key) && !fs::exists(cache.blob_path(b.key)),
          "persisted access order must retain the refreshed unit");
    uint64_t bytes = 0;
    for (const auto& file : fs::directory_iterator(path)) bytes += file.file_size();
    check(bytes == cache.total_bytes() && bytes <= quota * 85 / 100, "LRU 85% watermark including index and files");
}

// Independent Phase 1 findings. An upstream rejection at any layer closes a
// negative case. Do not load or run any of the altered machine-code fixtures.
bool hybrid_accepts(const UnitIR& ir, View code) {
    const auto cert = certify_unit(ir, code);
    return cert.verified && verify_hybrid(ir, code, cert).verified;
}

bool hybrid_accepts(const UnitIR& ir) {
    const auto k = compile_unit(ir);
    return k && hybrid_accepts(ir, k->code);
}

Bytes replace_instruction(const CacheEntry& e, const Bytes& from, size_t byte, uint8_t value) {
    const auto& listing = e.cert.listing;
    const auto it = std::ranges::find_if(listing, [&](const DecodedInst& i) {
        return std::ranges::equal(View(e.code).subspan(i.offset, i.length), from);
    });
    check(it != listing.end() && from.at(byte) != value, std::format("missing mutation target {}", to_hex(from)));
    auto code = e.code;
    code[it->offset + byte] = value;
    return code;
}

template <class Expect>
void review_translation(const WaveSuite& w, Expect expect) {
    const auto& dot = w.dot.input;
    const auto& csr = w.spmv.input;
    // Tier 1 samples only N=0..127 for this loop. At N=4096 the original
    // kernel has depth 134, but this budget saturates at just 16.
    expect(!hybrid_accepts(mutate(dot, "ceil_div(N, 32) + 12", "min(ceil_div(N, 32) + 12, 16)")),
           "Tier 1 accepts a gamma budget that stops growing after four periods");
    expect(!hybrid_accepts(mutate(w.clamp.input, "fadd(%acc, %c1)", "fsub(%acc, %c1)")),
           "Tier 1 accepts subtraction as a sum under bounded_reassoc");
    expect(!hybrid_accepts(mutate(dot, "proof.affine_bounds(%i + 7 < N)", "proof.affine_bounds(%missing < N)")),
           "Tier 2 defers an undefined affine witness and reports VERIFIED");
    expect(!hybrid_accepts(mutate(dot, "steps = N / 8", "steps = 1")),
           "Tier 3 counts a false trip-count witness as a termination proof");

    // The immediate is still 5 but the 32-bit quotient drops the high word of N.
    // At N=2^32 there are no cleanup or tail elements and no main iterations.
    const auto narrow = replace_instruction(w.dot.entry, {0x49, 0xc1, 0xea, 5}, 0, 0x41);
    expect(!hybrid_accepts(dot.ir, narrow), "Tier 2/3 accept shr r10d, 5 instead of the 64-bit loop count");
    // A read of Y cannot discharge an obligation to update Y.
    const auto no_store = replace_instruction(w.axpy.entry, {0xc4, 0xc1, 0x7c, 0x11, 0x08}, 3, 0x10);
    expect(!hybrid_accepts(w.axpy.input.ir, no_store), "Tier 3 treats an AXPY load as coverage of a missing store");
    // The horizontal tree is unchanged, but the first pair of partials is subtracted.
    const auto sub = replace_instruction(w.dot.entry, {0xc5, 0xfc, 0x58, 0xc1}, 2, 0x5c);
    expect(!hybrid_accepts(dot.ir, sub), "Tier 2 accepts vsubps in the dot partial-sum combine");

    // All three use the original, true affine witnesses. They do not describe the new addresses.
    expect(!hybrid_accepts(mutate(csr, "load.scalar<u32>(row_ptr, %r + 1)", "load.scalar<u32>(row_ptr, %r + 2)")),
           "CSR translation accepts row_ptr[r+2] beyond the final row");
    expect(!hybrid_accepts(mutate(csr, "store.scalar(Y, %r, %s)", "store.scalar(Y, %r + 1, %s)")),
           "CSR translation accepts a shifted output store past Y[NRows-1]");
    const auto scale = replace_instruction(w.spmv.entry, {0xc4, 0xe2, 0x5d, 0x92, 0x2c, 0x99}, 5, 0xd9);
    expect(!hybrid_accepts(csr.ir, scale), "CSR translation accepts a gather scale of 8 for sealed f32 indices");
    // DEC updates ZF but preserves CF. JAE therefore tests the preceding pointer
    // addition, not the counter, and need not terminate when the counter reaches 0.
    const auto carry = replace_instruction(w.spmv.entry, {0x75, 0xdb}, 0, 0x73);
    expect(!hybrid_accepts(csr.ir, carry), "Tier 3 ranks dec; jae despite DEC preserving carry");

    const auto mismatch = mutate(csr, "csr_ptr<NNZ>", "csr_ptr<Other>");
    expect(!verify_ir(mismatch).ok, "TCB accepts csr_ptr<Other> unrelated to the NNZ domain");
    const uint32_t rp[]{0, 1}, ci[]{0};
    alignas(4) const uint8_t bytes[5]{};
    expect(!SealedCsrMatrix::seal(1, 1, rp, ci, reinterpret_cast<const float*>(bytes + 1)),
           "CSR seal accepts an unaligned input value buffer");

    // Direct uses of a leaf induction variable must work as well as address uses.
    const auto iv = mutate(dot, "    %a:v<8,f32>", "    %j:u64 = iadd(%i, 0)\n    %a:v<8,f32>");
    const auto k = compile_unit(iv);
    expect(k.has_value(), std::format("leaf iv as an SSA operand: {}", k ? "" : k.error()));

    // Force the first rematerialization to grow vregs. With /fsanitize=address
    // this also detects a reference into the old allocation surviving push_back.
    const auto unrolled = mutate(w.clamp.input, "unroll(2)", "unroll(4)");
    wave::Program program;
    wave::Parser(program).parse(unrolled);
    wave::Lowerer lower(program);
    lower.lower();
    lower.vregs.shrink_to_fit();
    wave::Allocator allocator(lower, program.abi);
    allocator.run();
    const auto forced = wave::emit_kernel(program, lower, allocator);
    expect(forced.code == require(compile_unit(unrolled)).code, "register allocation depends on vregs capacity");
}

template <class Expect>
void review_cache(const WaveSuite& w, Expect expect) {
    const TempCache temp;
    const auto& a = w.axpy.entry;
    const auto& b = w.dot.entry;
    {
        // Reuse a real report for a different IR with identical code and a
        // valid TCB certificate but a known, independently rejected gamma bound.
        const auto tight = mutate(w.dot.input, "ceil_div(N, 32) + 12", "1");
        auto other = b;
        other.ir_root = merkle_root(tight);
        other.key = ProofCache::cache_key(other.ir_root);
        const auto cert = certify_unit(tight, other.code);
        if (cert.verified) {
            other.cert = cert;
            check(!verify_hybrid(tight, other.code, cert).verified, "cache review needs a rejected proof");
            ProofCache cache(temp.path / "binding");
            expect(!cache.put(other) || !cache.get(other.key, other.ir_root),
                   "cache returns a VERIFIED hybrid report belonging to another IR");
        }
    }
    {
        const auto path = temp.path / "writers";
        ProofCache first(path), second(path);
        check(first.put(a) && second.put(b), "two cache writers");
        ProofCache reopened(path);
        expect(reopened.contains(a.key) && reopened.contains(b.key), "second cache writer loses the first writer's index update");
    }
    {
        const auto path = temp.path / "quota";
        ProofCache large(path);
        check(large.put(a) && large.put(b), "seed quota review");
        ProofCache small(path, kProofCacheMinBytes);
        expect(small.total_bytes() <= small.max_bytes(), "reopening with a reduced quota leaves cache over cap");
    }
    {
        const auto path = temp.path / "other-files";
        check(fs::create_directory(path), "seed cache directory");
        const auto unrelated = path / "unrelated.tmp";
        std::ofstream(unrelated) << "not a cache write";
        check(fs::exists(unrelated), "seed unrelated temporary file");
        ProofCache cache(path);
        expect(fs::exists(unrelated), "cache orphan recovery deletes unrelated .tmp files");
    }
}

unsigned phase1_review_checks(const WaveSuite& w, unsigned& checks) {
    unsigned failures = 0;
    auto expect = [&](bool ok, const std::string& what) {
        ++checks;
        if (!ok) {
            ++failures;
            std::printf("[review] FAIL  %s\n", what.c_str());
        }
    };
    // ---- genuineness: the compiler lowers whatever SSA it is given ---------------------------
    review_translation(w, expect);
    review_cache(w, expect);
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
    const Example& clamp = w.clamp.input;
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
    const Example& spmv = w.spmv.input;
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
        const auto& u = w.spmv.unit;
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

// 12. Use a small independent frame so every negative case has a known-good
// control. P=3, X=2, scratch=16. None of these bytes are mapped for execution.
Bytes test_frame(const Bytes& body, uint32_t frame = 48, bool append_xor = true) {
    CodeBuffer b;
    Asm a(b);
    for (uint8_t r : {x64::RBX, x64::RSI, x64::RDI}) a.push_r64(r);
    a.sub_rsp_imm(frame);
    a.vmovaps_store_xmm128({x64::RSP, -1, 1, 0}, 6);
    a.vmovaps_store_xmm128({x64::RSP, -1, 1, 16}, 7);
    b.bytes.insert(b.bytes.end(), body.begin(), body.end());
    if (append_xor) a.vxorps(0, 0, 0, true);
    a.vzeroupper();
    a.vmovaps_load_xmm128(6, {x64::RSP, -1, 1, 0});
    a.vmovaps_load_xmm128(7, {x64::RSP, -1, 1, 16});
    a.add_rsp_imm(frame);
    for (uint8_t r : {x64::RDI, x64::RSI, x64::RBX}) a.pop_r64(r);
    a.ret();
    b.finalize();
    return b.bytes;
}

void test_frame_grammar() {
    auto verify = [](const Bytes& b) { return verify_machine_code(b, {}, true); };
    auto reject = [&](const Bytes& b, std::string_view diag) {
        const auto c = verify(b);
        check(!c.verified && std::ranges::any_of(c.diagnostics, [&](const auto& d) { return d.code == diag; }), diag);
    };
    const Bytes base = test_frame({0x75, 0});  // jnz to the following instruction
    const auto c = verify(base);
    check(c.verified && !c.writes_memory && c.frame_bytes == 48 && c.saved_gprs == 0xc8 && c.saved_xmms == 0xc0,
          "canonical scratch frame");
    const auto& ins = c.listing;
    check(ins.size() == 16 && ins[6].flow == Flow::Jcc && ins[8].clears_upper, "frame fixture layout");
    auto change = [&](size_t offset, uint8_t value, std::string_view diag) {
        Bytes b = base;
        b.at(offset) = value;
        reject(b, diag);
    };
    Bytes unsorted = base;
    std::swap(unsorted[0], unsorted[1]);
    std::swap(unsorted[ins[13].offset], unsorted[ins[14].offset]);
    reject(unsorted, "abi.spill_prologue");
    for (uint8_t push : {uint8_t(0x56), uint8_t(0x50)}) {
        Bytes b = base;
        b.front() = push;  // duplicate or volatile
        b[b.size() - 2] = uint8_t(push + 8);
        reject(b, "abi.spill_prologue");
    }
    reject(test_frame({}, 40), "abi.spill_prologue");
    reject(test_frame({}, 4112), "abi.spill_prologue");
    change(ins[6].offset - 1, 32, "abi.spill_prologue");  // second save in scratch
    Bytes reversed = base;
    reversed[ins[5].offset - 2] = 0x3c;
    reversed[ins[6].offset - 3] = 0x74;  // xmm7 then xmm6
    reject(reversed, "abi.spill_prologue");
    Bytes wide = base;
    wide[ins[4].offset + ins[4].length - 4] |= 4;  // VEX.L
    reject(wide, "abi.nonvolatile_reg");
    const Bytes load{0x48, 0x8b, 0x44, 0x24, 40};
    check(verify(test_frame(load)).verified, "last 8 bytes of scratch");
    check(verify(test_frame({0x48, 0x89, 0x44, 0x24, 32})).writes_memory, "body store classification");
    for (const uint8_t disp : {uint8_t(31), uint8_t(41), uint8_t(0xf8)}) {
        Bytes bad = load;
        bad.back() = disp;
        reject(test_frame(bad), "abi.spill_scratch");
    }
    reject(test_frame({0x48, 0x8b, 0x44, 0x0c, 32}), "abi.spill_scratch");  // indexed
    reject(test_frame({0x48, 0x83, 0xc4, 16}), "abi.spill_rsp");
    reject(test_frame({0x48, 0x8d, 0x44, 0x24, 32}), "abi.spill_rsp");
    reject(test_frame({0x48, 0x89, 0xe0}), "abi.spill_rsp");
    reject(test_frame({0x53, 0x5b}), "abi.stack");
    reject(test_frame({0x4c, 0x89, 0xe0}), "abi.nonvolatile_reg");  // r12
    reject(test_frame({0xc4, 0x41, 0x38, 0x57, 0xc0}), "abi.nonvolatile_reg");  // xmm8
    reject(test_frame({0xc4, 0x41, 0x04, 0x57, 0xff}), "abi.nonvolatile_reg");  // ymm15
    for (size_t i = 0; i < ins.size(); ++i) {
        Bytes branch = base;
        branch[ins[6].offset + 1] = uint8_t(ins[i].offset - ins[7].offset);
        if (i < 6) reject(branch, "cfi.spill_prologue_target");
        else if (i > 8) reject(branch, "cfi.spill_epilogue_target");
        else if (i == 8) check(verify(branch).verified, "branch to epilogue head");
    }
    change(ins[11].offset - 1, 32, "abi.spill_epilogue");  // wrong restore slot
    change(ins[12].offset - 1, 32, "abi.spill_epilogue");  // add != sub
    Bytes pops = base;
    std::swap(pops[ins[12].offset], pops[ins[13].offset]);
    reject(pops, "abi.spill_epilogue");
    Bytes no_clear = base;
    std::fill_n(no_clear.data() + ins[8].offset, ins[8].length, uint8_t(0x90));
    reject(no_clear, "abi.spill_epilogue");
    reject(test_frame({0xc3}), "abi.spill_epilogue");  // earlier ret, final one is valid
}

struct GemmFixture {
    Example input = example("gemm_micro_6x16_f32.jots", KernelAbi::GemmMicro6x16F32, {});
    CacheEntry entry;
    ExecutableUnit unit;

    GemmFixture() {
        const auto& ir = input.ir;
        check(format_jots(ir) == input.source && require(deserialize_jotb(serialize_jotb(ir))) == ir, "GEMM canonical IR");
        const auto irc = verify_ir(ir);
        check(irc.ok && irc.contract.has_spill_frame && irc.contract.spill_save_gprs == 0xc8 &&
              irc.contract.spill_save_xmms == 0xffc0 && irc.contract.spill_scratch_bytes == 0, "GEMM IR frame");
        auto k = require(compile_unit(ir));
        check(k.abi == input.kind && k.code == emit_gemm_micro_6x16_f32().code, "default GEMM lowering");
        entry.code = std::move(k.code);
        entry.abi = uint32_t(k.abi);
        entry.unit_name = k.unit_name;
        entry.template_name = k.template_name;
        entry.ir_root = merkle_root(ir);
        entry.key = ProofCache::cache_key(entry.ir_root);
        entry.cert = certify_unit(ir, entry.code);
        const auto& c = entry.cert;
        check(c.verified && certificate_intact(c) && c.writes_memory && c.uses_spill_frame &&
              c.saved_gprs == 0xc8 && c.saved_xmms == 0xffc0 && c.frame_bytes == 160, "GEMM frame certificate");
        check(!verify_machine_code(entry.code, entry.ir_root, false).verified, "leaf policy accepted GEMM");
        entry.hybrid = verify_hybrid(ir, entry.code, c);
        check(entry.hybrid.verified && hybrid_report_intact(entry.hybrid), "GEMM hybrid verification");
        unit = require(ExecutableUnit::load(entry.code, c, k.abi, irc.contract.min_align));
    }
};

void test_frame_binding(const GemmFixture& g) {
    const auto& e = g.entry;
    for (const char* regs : {"rsi, rbx, rdi", "rbx, rbx, rsi, rdi", "rax, rbx, rsi, rdi", "rbx, rsp, rsi, rdi", "rbx, rsi"})
        check(!verify_ir(mutate(g.input, "save_gpr=[rbx, rsi, rdi]", std::format("save_gpr=[{}]", regs))).ok, regs);
    for (const char* regs : {"xmm5..xmm15", "xmm15..xmm6", "xmm6..xmm8, xmm8..xmm15", "xmm6..xmm14", "xmm6..xmm16"})
        check(!verify_ir(mutate(g.input, "[xmm6..xmm15]", std::format("[{}]", regs))).ok, regs);
    for (const char* n : {"-16", "8", "1040"})
        check(!verify_ir(mutate(g.input, "scratch=0", std::format("scratch={}", n))).ok, n);
    check(!verify_ir(mutate(g.input, "clobber(rax", "clobber(rsp, rax")).ok, "rsp in reg_graph");
    const auto extra = mutate(g.input, "scratch=0", "scratch=1024");
    check(verify_ir(extra).ok && !certify_unit(extra, e.code).verified, "IR frame size mismatch");
    const TempCache dir;
    check(ProofCache(dir.path).put(e), "store v3 GEMM proof");
    ProofCache cache(dir.path);
    const auto hit = cache.get(e.key, e.ir_root);
    check(hit && hit->code == e.code && hit->cert.cert_digest == e.cert.cert_digest && certificate_intact(hit->cert) &&
          hit->hybrid.report_digest == e.hybrid.report_digest && certify_unit(g.input.ir, hit->code).verified, "reload GEMM proof");
    for (int field = 0; field < 4; ++field) {
        auto bad = *hit;
        auto& c = bad.cert;
        if (field == 0) c.uses_spill_frame = false;
        if (field == 1) c.saved_gprs ^= 8;
        if (field == 2) c.saved_xmms ^= 64;
        if (field == 3) c.frame_bytes += 16;
        auto loads = [&] { return ExecutableUnit::load(bad.code, c, g.input.kind, 32).has_value(); };
        check(!certificate_intact(c) && !loads(), "frame field omitted from digest");
        // Re-serialize with a valid blob checksum to exercise the independent decoder.
        check(cache.put(*hit) && cache_detail::write_atomic(cache.blob_path(e.key), cache_detail::encode_blob(bad)),
              "write altered frame metadata to private cache");
        check(!cache.get(e.key, e.ir_root), "cache accepted altered frame metadata");
        c.cert_digest = compute_cert_digest(c);
        check(!loads(), "loader accepted rehashed frame metadata");
    }
}

// Keep all argument preparation outside the snapshot. The GEMM bridge returns
// a scalar so construction/destruction of std::expected is inside the call.
#ifndef _WIN32
template<class Fn, class... Args>
JOT_NOINLINE auto capture_scalar(CONTEXT& before, CONTEXT& after, Fn fn, Args... args) {
    return win64_snapshot(before, after, fn, args...);
}
#else
template<class Fn, class... Args>
__declspec(noinline) auto capture_scalar(CONTEXT& before, CONTEXT& after, Fn fn, Args... args) {
    RtlCaptureContext(&before);
    volatile auto result = fn(args...);
    RtlCaptureContext(&after);
    return result;
}
#endif

template<class Fn, class... Args>
auto check_call(Fn fn, Args... args) {
    CONTEXT before{}, after{};
    const auto mxcsr = _mm_getcsr();
    const auto result = capture_scalar(before, after, fn, args...);
    check_preserved(before, after);
    check(before.MxCsr == mxcsr, "MXCSR setup");
    return result;
}

void test_probe_abi() {
    const MxcsrGuard restore;
    Guarded guard(256);
    float* data = guard.floats(64);
    for (size_t i = 0; i < 64; ++i) data[i] = float(i);
    for (const auto& k : {templates::probe_fma_latency(), templates::probe_fma_throughput(), templates::probe_load_bw()}) {
        const bool spill = k.abi == KernelAbi::ProbeFmaThroughput;
        const auto c = verify_machine_code(k.code, {}, spill);
        check(c.verified && certificate_intact(c) && !c.writes_memory && c.saved_gprs == 0 &&
              c.saved_xmms == (spill ? 0x7c0 : 0) && c.frame_bytes == (spill ? 88u : 0u), k.unit_name);
        if (spill) check(!verify_machine_code(k.code).verified, "throughput probe in leaf mode");
        auto u = require(ExecutableUnit::load(k.code, c, k.abi, 32));
        for (unsigned mode : {0x1f80u, 0x1fa0u}) {
            _mm_setcsr(mode);
            if (k.abi == KernelAbi::ProbeLoadBw) {
                const auto fn = u.entry<probe_detail::LoadBwFn>();
                for (uint64_t n : {0, 127, 128, 255, 256}) {
                    for (uint64_t reps : {0, 1, 5}) {
                        const float want = !reps || n < 128 ? 0.f : n < 256 ? 48.f : 176.f;
                        check(check_call(fn, data, n, reps) == want, "load probe last block");
                    }
                }
            } else {
                for (uint64_t n : {0, 1, 257})
                    check(check_call(u.entry<probe_detail::FmaProbeFn>(), n) == 1.f, k.unit_name);
            }
        }
    }
}

// 13. Use small, exactly representable dyadic operands for the full Cartesian
// product. Even with multiple K blocks all these results must be exact.
void check_gemm_grid(const ExecutableUnit& unit) {
    constexpr size_t dims[] = {0, 1, 5, 6, 7, 15, 16, 17, 19, 33, 73};
    constexpr size_t bytes = 73 * 73 * sizeof(float);
    Guarded ga(bytes), gb(bytes), gc(bytes);
    GemmWorkspace ws;
    auto run = [&](size_t m, size_t n, size_t k, bool square) {
        float* a = ga.floats(m * k);
        float* b = square ? a : gb.floats(k * n);
        float* c = gc.floats(m * n);
        for (size_t i = 0; i < m * k; ++i) a[i] = float(int((i * 13 + i / 7) % 23) - 11) / 8;
        if (!square) {
            for (size_t i = 0; i < k * n; ++i) b[i] = float(int((i * 17 + i / 3) % 31) - 15) / 16;
        }
        const std::vector<float> a0(a, a + m * k), b0(b, b + k * n);
        std::vector<double> ref(m * n);
        for (size_t i = 0; i < m; ++i)
            for (size_t l = 0; l < k; ++l)
                for (size_t j = 0; j < n; ++j) ref[i * n + j] += double(a0[i * k + l]) * b0[l * n + j];
        const auto initial = [](size_t i) { return float(int(i % 19) - 9) / 4; };
        for (const auto& [alpha, beta] : {std::pair{1.25f, 0.f}, std::pair{-0.75f, 0.5f}, std::pair{0.f, 0.5f}}) {
            for (size_t i = 0; i < m * n; ++i) c[i] = beta ? initial(i) : std::numeric_limits<float>::quiet_NaN();
            const auto ok = ffi_call_gemm_f32(unit, m, n, k, alpha, a, k, b, n, beta, c, n, 12, 8, 32, &ws);
            if (!ok) throw std::runtime_error(ok.error());
            for (size_t i = 0; i < ref.size(); ++i) {
                const double want = alpha * ref[i] + beta * initial(i);
                if (c[i] != want) {
                    throw std::runtime_error(std::format("GEMM {}x{}x{} alpha={} beta={} C[{}]={}, expected {}",
                                                         m, n, k, alpha, beta, i, c[i], want));
                }
            }
            check(std::equal(a0.begin(), a0.end(), a) && std::equal(b0.begin(), b0.end(), b), "GEMM modified an input");
        }
    };
    for (size_t m : dims)
        for (size_t n : dims)
            for (size_t k : dims) run(m, n, k, false);
    for (size_t n : dims) run(n, n, n, true);
    check(ws.a_capacity() >= 12 * 8 && ws.b_capacity() >= 32 * 8 && !ws.reserve(SIZE_MAX, 1), "GEMM workspace growth");
}

struct alignas(64) GemmBuffers {
    alignas(64) float a[256], b[256], c[256];
    GemmBuffers() {
        std::fill_n(a, 256, 2.f);
        std::fill_n(b, 256, 3.f);
        std::fill_n(c, 256, 4.f);
    }
};

JOT_NOINLINE JOT_MS_ABI bool gemm_bridge(const ExecutableUnit* u, GemmBuffers* v) {
    return ffi_call_gemm_f32(*u, 7, 17, 9, -0.5f, v->a, 11, v->b, 20, 0.5f, v->c, 19).has_value();
}

void test_gemm_gates(const ExecutableUnit& u) {
    const MxcsrGuard restore;
    for (unsigned mode : {0x1f80u, 0x1fa0u}) {
        GemmBuffers v;
        _mm_setcsr(mode);
        check(check_call(gemm_bridge, &u, &v), "GEMM ABI");
        for (size_t i = 0; i < 256; ++i)
            check(v.c[i] == (i / 19 < 7 && i % 19 < 17 ? -25.f : 4.f), "GEMM padded stride or canary");
    }
    GemmBuffers v;
    auto call = [&](float* out, size_t lda, size_t ldb, size_t ldc) {
        return ffi_call_gemm_f32(u, 6, 16, 8, 1, v.a, lda, v.b, ldb, 0, out, ldc).has_value();
    };
    for (float* p : {v.a, v.a + 47, v.b, v.b + 127}) check(!call(p, 8, 16, 16), "GEMM overlap");
    check(!call(nullptr, 8, 16, 16) && !call(v.c, 7, 16, 16) && !call(v.c, 8, 15, 16) &&
          !call(v.c, 8, 16, 15) && !call(v.c, SIZE_MAX, 16, 16) && !call(v.c, 8, SIZE_MAX, 16) &&
          !call(v.c, 8, 16, SIZE_MAX), "GEMM null, short or overflowing stride");
    check(ffi_call_gemm_f32(u, 0, 17, 5, 1, nullptr, 0, nullptr, 0, 1, nullptr, 0).has_value(), "empty GEMM");
    check(ffi_call_gemm_f32(u, 2, 3, 0, 1, nullptr, 0, nullptr, 0, 0.5f, v.c, 3) && v.c[5] == 2, "K=0 null panels");
    const abi::GemmMicroCtx ctx{v.a, v.b, v.c, 8, 64, 1, 0, 1, 0};
    check(ffi_call_gemm_micro_6x16_f32(u, ctx) && v.c[0] == 48 && v.c[95] == 48, "gated micro-tile");
    auto bad = [&](auto member, auto value) {
        auto x = ctx;
        x.*member = value;
        check(!ffi_call_gemm_micro_6x16_f32(u, x), "invalid GemmMicroCtx");
    };
    using Ctx = abi::GemmMicroCtx;
    bad(&Ctx::A_panel, v.a + 1);
    bad(&Ctx::B_panel, v.b + 1);
    bad(&Ctx::C_tile, v.c + 1);
    bad(&Ctx::C_tile, v.a);
    bad(&Ctx::C_tile, v.b);
    bad(&Ctx::K, UINT64_MAX);
    bad(&Ctx::ldc_bytes, 60u);
    bad(&Ctx::ldc_bytes, 65u);
    bad(&Ctx::ldc_bytes, UINT64_MAX - 3);
    bad(&Ctx::flags, 2u);
    bad(&Ctx::reserved, 1u);
}

template<class Predicate>
Bytes change_gemm_disp(const CacheEntry& e, Predicate match, uint8_t from, uint8_t to) {
    const auto ops = require(hv::recover_operands(e.code, e.cert.listing));
    const auto it = std::ranges::find_if(ops, match);
    check(it != ops.end() && e.code[it->offset + it->length - 1] == from, "GEMM mutation anchor");
    Bytes changed = e.code;
    changed[it->offset + it->length - 1] = to;
    return changed;
}

void test_gemm_hybrid(const GemmFixture& g) {
    const auto& e = g.entry;
    const auto& ir = g.input.ir;
    auto test = [](const UnitIR& model, const Bytes& code) {
        auto h = verify_hybrid(model, code, recertify(model, code));
        check(!h.verified, "hybrid accepted invalid GEMM");
        return h;
    };
    const auto tight = mutate(g.input, "gamma_f32(K + 2)", "gamma_f32(K + 1)");
    check(reports(test(tight, e.code).tier1, "tier1.gamma_budget_exceeded"), "GEMM K+1 budget");
    const auto strict = mutate(g.input, "bounded_reassoc", "strict_ieee");
    check(!compile_unit(strict) && reports(test(strict, e.code).tier1, "tier1.fp_mode"), "strict GEMM reassociation");
    auto code = replace_instruction(e, {0x48, 0x83, 0xc2, 24}, 3, 20);
    check(reports(test(ir, code).tier2, "tier2.gemm_shape"), "wrong A panel step");
    code = change_gemm_disp(e, [](const auto& x) { return x.vex && x.opc == 0x11 && x.m.disp == 32; }, 32, 64);
    check(reports(test(ir, code).tier2, "tier2.c_rows"), "C row store past end");
    code = replace_instruction(e, {0x83, 0xe0, 3}, 2, 1);
    check(reports(test(ir, code).tier3, "tier3.ranking"), "wrong K cleanup mask");
    for (uint8_t offset : {uint8_t(40), uint8_t(44)}) {
        code = change_gemm_disp(e, [&](const auto& x) {
            return hv::gemm::is_bcast_mem(x) && x.m.base == x64::RCX && x.m.disp == offset;
        }, offset, uint8_t(offset ^ 4));
        const auto h = test(ir, code);
        check(reports(h.tier1, "tier1.gemm_accumulator") && reports(h.tier3, "tier3.oracle"), "missing alpha or beta");
    }
}

void test_winner(const ExecutableUnit& u) {
    constexpr size_t k = 259;
    alignas(64) float a[6 * k], b[16 * k], c[96];
    std::mt19937 rng(0x12616);
    const auto random = [&] { return float(int(rng() % 20001) - 10000) / 10001.f; };
    std::generate_n(a, 6 * k, random);
    std::generate_n(b, 16 * k, random);
    for (float beta : {0.f, 0.5f}) {
        const float alpha = -0.875f;
        std::fill_n(c, 96, beta ? 0.125f : std::numeric_limits<float>::quiet_NaN());
        const abi::GemmMicroCtx ctx{a, b, c, k, 64, alpha, beta, beta ? 0ull : 1ull, 0};
        check(ffi_call_gemm_micro_6x16_f32(u, ctx).has_value(), "winner micro-kernel call");
        for (size_t i = 0; i < 96; ++i) {
            double sum = 0, mag = 0;
            float chain = 0;
            for (size_t l = 0; l < k; ++l) {
                const float x = a[l * 6 + i / 16], y = b[l * 16 + i % 16];
                chain = std::fma(x, y, chain);
                sum += double(x) * y;
                mag += std::abs(double(x) * y);
            }
            chain *= alpha;
            if (beta) chain = std::fma(beta, 0.125f, chain);
            constexpr double ku = (k + 2) * 0x1p-24;
            const double bound = ku / (1 - ku) * (std::abs(alpha) * mag + beta * 0.125);
            check(same_f32(c[i], chain) && std::abs(c[i] - (alpha * sum + beta * 0.125)) <= bound, "winner FMA oracle and Higham bound");
        }
    }
}

SiliconPhysicsProfile test_silicon(const GemmFixture& g) {
    auto p = require(probe_silicon());
    check(p.l1d_bytes > 0 && p.l1d_bytes < p.l2_bytes && p.l2_bytes < p.l3_bytes &&
          std::has_single_bit(p.cache_line_bytes), "cache topology");
    check(p.p_cores > 0 && p.logical_cpus >= p.p_cores + p.e_cores && p.pinned_cpu >= 0, "core topology");
    int cpu[4]{};
    plat::cpuidex(cpu, 7, 0);
    check(p.avx2 && p.fma3 && p.ymm_os_enabled && (p.xcr0 & 6) == 6 &&
          p.bmi1 == bool(cpu[1] & 8) && p.bmi2 == bool(cpu[1] & 256) &&
          p.avx512f_hw == bool(cpu[1] & 65536) && p.avx512_os_enabled == (p.avx512f_hw && (p.xcr0 & 0xe6) == 0xe6),
          "CPUID and OS vector state");
    check(p.fma_latency_cyc >= 2 && p.fma_latency_cyc <= 8 && p.peak_fma_flop_per_cyc > 8 &&
          std::isfinite(p.peak_fma_flop_per_cyc), std::format("FMA latency {} peak {}", p.fma_latency_cyc, p.peak_fma_flop_per_cyc));
    check(p.probe_units.size() == 4 && std::ranges::all_of(p.probe_units, [](const auto& q) {
        return q.verified && q.inst_count && q.code_bytes && q.sha256_code.size() == 64;
    }), "probe certificates");
    check(p.load_bw_sweep.size() == 8 && std::ranges::all_of(p.load_bw_sweep, [](const auto& q) {
        return q.bytes_per_cyc > 0 && q.gb_per_s > 0;
    }), "bandwidth sweep");
    check(p.gemm_mr == 6 && p.gemm_nr == 16 && p.gemm_mc && p.gemm_kc && p.gemm_nc &&
          p.gemm_mc % 6 == 0 && p.gemm_nc % 16 == 0 && p.gemm_kc % 8 == 0, "GEMM blocking");
    const auto pin = require(PcorePinGuard::pin());
    const auto r = require(superopt_gemm_micro(p, g.input.ir));
    check(r.candidates_total == 180 && r.candidates_evaluated + r.candidates_pruned == r.candidates_total &&
          r.top_candidates.size() == r.live_k && size_t(r.winner_index) < r.top_candidates.size(), "superopt search coverage");
    for (const auto& c : r.top_candidates)
        check(c.live && c.verified && c.numerics_ok && c.sim_cyc_per_k >= c.lb_cyc_per_k &&
              c.measured_flop_per_cyc > 0 && std::isfinite(c.measured_flop_per_cyc), "superopt validation");
    const auto& w = r.top_candidates[size_t(r.winner_index)];
    const auto& code = r.winner_kernel.code;
    const auto cert = certify_unit(g.input.ir, code);
    check(w.hybrid_checked && w.hybrid_verified && code == emit_gemm_micro_6x16_f32(r.winner).code &&
          cert.verified && cert.cert_digest == r.winner_cert.cert_digest && verify_hybrid(g.input.ir, code, cert).verified,
          "superopt winner binding");
    test_winner(require(ExecutableUnit::load(code, cert, g.input.kind, 32)));
    return p;
}

// Phase 1.2 review. Only the shipped kernel and the optimizer's normal
// candidates run natively. All altered instruction streams stay in the verifiers.
template<class Expect>
void review_gemm_verification(const GemmFixture& g, Expect expect) {
    const auto& e = g.entry;
    const auto& ir = g.input.ir;
    auto changed_ir = [&](std::string_view from, std::string_view to, const char* why) {
        expect(!hybrid_accepts(mutate(g.input, from, to)), why);
    };
    changed_ir("real(alpha) * sum_real", "real(beta) * sum_real",
               "jot_hybrid_verify.hpp:5690  Tier 1 accepts beta replacing alpha in the postcondition");
    changed_ir("gamma_f32(K + 2) *", "gamma_f32(K + 2) * 0 *",
               "jot_hybrid_verify.hpp:5690  Tier 1 accepts a zero error bound with a valid gamma factor");
    changed_ir("fmul(%acc[0..11], broadcast(alpha))", "fmul(%acc[0..11], broadcast(beta))",
               "jot_x64_encoder.hpp:1694  template and hybrid accept @wave scaling by beta instead of alpha");
    changed_ir("A_panel:region<f32,6*K>", "A_panel:region<f32,5*K>",
               "jot_hybrid_verify.hpp:5778  Tier 2 assumes 6*K A elements for a declared 5*K panel");
    changed_ir("B_panel:region<f32,16*K>", "B_panel:region<f32,8*K>",
               "jot_hybrid_verify.hpp:5778  Tier 2 assumes 16*K B elements for a declared 8*K panel");
    changed_ir("C_tile:region_mut<f32,5*ldc+16>", "C_tile:region_mut<f32,4*ldc+16>",
               "jot_hybrid_verify.hpp:5870  Tier 2 assumes a sixth C row absent from the declared region");
    changed_ir("proof.size(ldc >= 16)", "proof.size(ldc >= 8)",
               "jot_hybrid_verify.hpp:5868  Tier 2 assumes ldc >= 16 even when the IR allows overlapping rows");
    changed_ir("proof.size(K <= 8388608)", "proof.size(K <= 16777216)",
               "jot_hybrid_verify.hpp:5772  Tier 2 assumes the stronger K bound without an IR witness");
    changed_ir("proof.terminates(steps = K)", "proof.terminates(steps = 1)",
               "jot_hybrid_verify.hpp:5919  loop partition ignores a contradictory trip witness");

    // Twelve distinct offsets alone do not imply twelve legal offsets.
    const auto read = change_gemm_disp(e, [](const auto& x) {
        return hv::gemm::is_fma231ps(x) && x.mem && x.reg == 15 && x.m.disp == 32;
    }, 32, 64);
    const auto panel = change_gemm_disp(e, [](const auto& x) {
        return hv::gemm::is_load64(x, x64::RCX, 8) && x.reg == x64::R8;
    }, 8, 0);
    auto tier2 = [&](const Bytes& code, const char* why) {
        const auto cert = certify_unit(ir, code);
        if (!cert.verified) return expect(true, why);
        const auto h = verify_hybrid(ir, code, cert);
        check(!h.verified, "Tier 3 must also reject the invalid memory fixture");
        expect(!h.tier2.pass, why);
    };
    tier2(read, "jot_hybrid_verify.hpp:5857  Tier 2 accepts a beta read past C row 5 (caught by Tier 3)");
    tier2(panel, "jot_hybrid_verify.hpp:5757  Tier 2 accepts A as the B cursor (caught by Tier 3)");

    // No oracle case exercises bit 6 of K. For K=64, all-ones panels,
    // alpha=2, beta=0, the first half row would contain 64 instead of 128.
    // The insertion is after the loop join and before either beta branch.
    const auto& listing = e.cert.listing;
    const auto mul = std::ranges::find_if(listing, [](const auto& i) { return i.mnemonic == "vmulps"; });
    check(mul != listing.end() && mul->length < 128, "GEMM first alpha multiply");
    CodeBuffer prefix;
    Asm a(prefix);
    a.test_ri32(x64::R9, 64);
    prefix.bytes.insert(prefix.bytes.end(), {0x75, uint8_t(mul->length)});
    auto conditional = e.code;
    conditional.insert(conditional.begin() + std::ptrdiff_t(mul->offset), prefix.bytes.begin(), prefix.bytes.end());
    expect(!hybrid_accepts(ir, conditional),
           "jot_hybrid_verify.hpp:5657,5939  all tiers accept conditional omission of alpha at K=64");

    // The Higham formula needs d*u < 1. The certified size domain must exclude K=2^24,
    // and gamma(K+2) must be a finite, positive bound at its largest K.
    constexpr uint64_t k = 1ull << 23;
    const double gamma = superopt_detail::gamma_f32(double(k + 2));
    expect(!hybrid_accepts(mutate(g.input, "proof.size(K <= 8388608)", "proof.size(K <= u64_max / 64)")) &&
               (!e.hybrid.verified || (gamma > 0 && std::isfinite(gamma))),
           "jot_hybrid_verify.hpp:5726  universal Higham claim includes K=2^24 with negative gamma(K+2)");
}

template<class Expect>
void review_gemm_ffi(const GemmFixture& g, Expect expect) {
    const MxcsrGuard guard;
    _mm_setcsr(0x1f80);
    const auto& u = g.unit;
    GemmBuffers v;
    abi::GemmMicroCtx ctx{v.a, v.b, v.c, 1, 64, 1, 0.5f, 1, 0};
    auto micro = [&] { return ffi_call_gemm_micro_6x16_f32(u, ctx).has_value(); };
    expect(!micro() || v.c[0] == 8.f,
           "jot_runtime_win64.hpp:751  flags=1 silently drops beta=0.5 (6 instead of 8)");
    ctx.flags = 0;
    ctx.beta = 0;
    v.c[0] = std::numeric_limits<float>::quiet_NaN();
    expect(!micro() || v.c[0] == 6.f,
           "jot_runtime_win64.hpp:751  flags=0 with beta=0 consumes NaN C");
    ctx.flags = 1;
    ctx.B_panel = ctx.A_panel;
    expect(!micro(), "jot_runtime_win64.hpp:775  micro gate ignores the packed A/B disjointness requirement");
    ctx.B_panel = v.b;
    GemmWorkspace ws;
    check(ws.reserve(96, 128), "workspace review allocation");
    std::fill_n(ws.b(), 6, 2.f);
    const auto alias = ffi_call_gemm_f32(u, 6, 16, 1, 1, ws.b(), 1, v.b, 16, 0, v.c, 16, 6, 1, 16, &ws);
    expect(!alias || v.c[0] == 6.f,
           "jot_runtime_win64.hpp:876,889  workspace B packing overwrites input A before use (9 instead of 6)");

    // Verify the packed layout with a distinguishable second micro-panel.
    // K=1 gives a six-float stride unless the packer inserts alignment padding.
    std::fill_n(v.a + 6, 6, 7.f);
    std::fill_n(ws.a(), 96, 0.f);
    const auto packed = ffi_call_gemm_f32(u, 12, 16, 1, 1, v.a, 1, v.b, 16, 0, v.c, 16, 12, 8, 16, &ws);
    check(packed && v.c[96] == 21.f, "second packed tile output");
    const auto second = std::find(ws.a(), ws.a() + ws.a_capacity(), 7.f);
    expect(second == ws.a() + ws.a_capacity() || uintptr_t(second) % 32 == 0,
           "jot_runtime_win64.hpp:790,900  second K=1 A micro-panel starts at +24 despite proof.align(A_panel,32)");

    // All operands are finite, and the exact, scaled answer is normal.
    // Only the intermediate product is outside the binary32 normal range.
    auto scaled = [&](float x, float alpha) {
        v.a[0] = v.b[0] = x;
        ctx.alpha = alpha;
        const double ref = double(x) * x * alpha;
        return !micro() || std::abs(double(v.c[0]) - ref) <= superopt_detail::gamma_f32(3) * ref;
    };
    expect(scaled(0x1p-80f, 0x1p80f),
           "jot_hybrid_verify.hpp:5686  intermediate underflow violates gamma(3) for a normal 2^-80 result");
    expect(scaled(0x1p80f, 0x1p-80f),
           "jot_hybrid_verify.hpp:5686  intermediate overflow violates gamma(3) for a normal 2^80 result");

    ctx.alpha = 1;
    v.a[0] = std::numeric_limits<float>::denorm_min();
    v.b[0] = 1;
    _mm_setcsr(0x9fc0);
    const bool ran = micro();
    _mm_setcsr(0x1f80);
    expect(!ran || std::bit_cast<uint32_t>(v.c[0]) == 1,
           "jot_runtime_win64.hpp:746  micro gate accepts FTZ/DAZ despite ftz_daz=off, loses a subnormal");
}

template<class Expect>
void review_frame_cache(const GemmFixture& g, Expect expect) {
    // A 4-byte load at [44,48) is entirely within the 16-byte scratch area.
    expect(verify_machine_code(test_frame({0x8b, 0x44, 0x24, 44}), {}, true).verified,
           "jot_tcb.hpp:1254  a valid final dword in scratch is counted as an 8-byte access");
    const auto& e = g.entry;
    expect(!ExecutableUnit::load(e.code, e.cert, KernelAbi::ProbeFmaThroughput, 32),
           "jot_runtime_win64.hpp:74  loader accepts the GEMM certificate under a probe ABI tag");
    const TempCache temp;
    ProofCache cache(temp.path);
    auto wrong = e;
    wrong.abi = uint32_t(KernelAbi::ProbeFmaThroughput);
    const auto hit = cache.put(wrong) ? cache.get(wrong.key, wrong.ir_root) : std::nullopt;
    expect(!hit || hit->abi == e.abi, "jot_cache.hpp:584  v3 cache returns GEMM code tagged as a probe");

    // A freshly computed binding digest authenticates no proof. Keep the code
    // identical and change only the IR to a budget independently rejected above.
    const auto tight = mutate(g.input, "gamma_f32(K + 2)", "gamma_f32(K + 1)");
    auto other = e;
    other.ir_root = merkle_root(tight);
    other.key = ProofCache::cache_key(other.ir_root);
    other.cert = certify_unit(tight, e.code);
    other.hybrid.sha256_ir = other.ir_root;
    other.hybrid.cert_digest = other.cert.cert_digest;
    other.hybrid.report_digest = hybrid_report_digest(other.hybrid);
    const auto reused = cache.put(other) ? cache.get(other.key, other.ir_root) : std::nullopt;
    expect(!reused || !reused->hybrid.verified || reused->cert.cert_digest != other.cert.cert_digest || reused->code != e.code,
           "jot_cache.hpp:594 / jot_main.cpp:510  rehashed stale proof of K+1 survives cache and fresh TCB binding");
}

template<class Expect>
void review_physics(const GemmFixture& g, const SiliconPhysicsProfile& profile, Expect expect) {
    SiliconPhysicsProfile small;
    small.l1d_bytes = 16 * 1024;
    small.l2_bytes = 128 * 1024;
    derive_gemm_blocking(small);
    expect(small.gemm_kc * 88 <= small.l1d_bytes / 2 || !small.blocking_rationale.contains("<= 50% L1D"),
           "jot_silicon_probe.hpp:295  16 KiB L1D yields 11264 bytes claimed to fit in 8192");
    const CycleTimer timer;
    SuperoptOptions opt;
    opt.live_k = 1;
    opt.timer = &timer;
    opt.samples = 1;
    opt.kc = 0;
    expect(!superopt_gemm_micro(profile, g.input.ir, opt), "jot_superopt.hpp:524  kc=0 yields a winner with no K work");
    opt.kc = 256;
    opt.calls_per_sample = 0;
    expect(!superopt_gemm_micro(profile, g.input.ir, opt), "jot_superopt.hpp:523  zero calls per sample yields a winner");
    opt.calls_per_sample = 1;
    opt.samples = 0;
    expect(!superopt_gemm_micro(profile, g.input.ir, opt), "jot_superopt.hpp:520  zero timing samples yields a winner");
}

// 14. Leaf and framed NT exits. These synthetic streams are verifier inputs only.
void test_nt_exits() {
    const Bytes nt{0xc4, 0xe1, 0x7c, 0x2b, 0x02};  // vmovntps [rdx], ymm0
    for (bool frame : {false, true}) {
        auto verify = [&](Bytes body, bool fence, int jump = -1) {
            if (jump >= 0) body.insert(body.end(), {0xeb, uint8_t(jump)});
            if (fence) body.insert(body.end(), {0x0f, 0xae, 0xf8});
            if (frame) return verify_machine_code(test_frame(body, 48, false), {}, true);
            body.insert(body.end(), {0xc5, 0xf8, 0x77, 0xc3});
            return verify_machine_code(body);
        };
        auto c = verify(nt, true, 0);
        check(c.verified && c.uses_nt_stores && c.writes_memory && certificate_intact(c), "branch to sfence");
        c.uses_nt_stores = false;
        check(!certificate_intact(c), "JOT-CERT/4 must bind uses_nt_stores");
        check(reports(verify(nt, false), "abi.sfence_missing"), "unfenced NT exit");
        for (int delta : {3, 6})
            check(reports(verify(nt, true, delta), "abi.sfence_bypass"), "jump into fenced epilogue");
        for (const auto& [index, value] : {std::pair{2, 0x78}, {2, 0xfc}, {4, 0xc0}}) {
            auto bad = nt;
            bad[index] = uint8_t(value);
            check(!verify(bad, true).verified, "vmovntps requires L=1 W=0 and memory destination");
        }
    }
}

struct AotFixture {
    Example input = example("axpy_f32_aot.jots", KernelAbi::AxpyF32, "460df2edcedb9f4794d23a061095d24fd7ab76847bfafad0f5d081a4cec3fd5f");
    CacheEntry entry;
    ExecutableUnit unit;

    AotFixture() {
        test_codec(input);
        const auto& ir = input.ir;
        auto k = require(compile_unit(ir));
        check(k.abi == input.kind && k.template_name == templates::kAxpyAotTemplate, "AXPY AOT lowering");
        entry.unit_name = k.unit_name;
        entry.template_name = k.template_name;
        entry.abi = uint32_t(k.abi);
        entry.ir_root = merkle_root(ir);
        entry.key = ProofCache::cache_key(entry.ir_root);
        entry.code = std::move(k.code);
        for (const auto& p : k.provenance)
            entry.provenance.push_back({p.pc_offset, p.layer2_op, p.layer0_axiom, p.asm_desc});
        entry.cert = certify_unit(ir, entry.code);
        const auto& c = entry.cert;
        check(c.verified && certificate_intact(c) && c.uses_nt_stores && c.writes_memory && !c.uses_spill_frame &&
              std::ranges::count(c.listing, "vmovntps", &DecodedInst::mnemonic) == 4, "AOT NT certificate");
        const auto undeclared = mutate(input, "  tier.residency(Y, nt_bypass)\n", "");
        check(reports(certify_unit(undeclared, entry.code), "abi.nt_undeclared"), "NT residency is mandatory");
        check(!verify_ir(mutate(input, "Y, nt_bypass", "X, nt_bypass")).ok, "NT residency on read-only input");
        entry.hybrid = verify_hybrid(ir, entry.code, c);
        const auto& h = entry.hybrid;
        check(h.verified && hybrid_report_intact(h), "AOT hybrid report");
        for (const auto* t : {&h.tier1, &h.tier2, &h.tier3})
            check(t->pass && t->obligations && t->diagnostics.empty(), t->name);
        const TempCache temp;
        check(kProofCacheBlobVersion == 4 && ProofCache(temp.path).put(entry), "put NT cache v4");
        ProofCache cache(temp.path);
        const auto hit = cache.get(entry.key, entry.ir_root);
        check(hit && hit->code == entry.code && hit->cert.uses_nt_stores && hit->cert.cert_digest == c.cert_digest &&
              certificate_intact(hit->cert) && hit->hybrid.report_digest == h.report_digest && hybrid_report_intact(hit->hybrid),
              "v4 NT certificate and three tiers survive reopen");
        auto stale = *hit;
        stale.cert.uses_nt_stores = false;
        const auto blob = cache_detail::encode_blob(stale);
        check(blob.size() == fs::file_size(cache.blob_path(entry.key)) &&
              cache_detail::write_atomic(cache.blob_path(entry.key), blob) &&
              !cache.get(entry.key, entry.ir_root), "rehashing blob must not hide stale NT flag");
        unit = require(ExecutableUnit::load(entry.code, c, k.abi, 32));
    }
};

void test_nt_axpy(const ExecutableUnit& u) {
    constexpr size_t max_n = 2097200;
    Guarded gx(max_n * 4), gy(max_n * 4);
    constexpr float alpha = -0.7314f;
    for (size_t n : {0, 1, 7, 31, 32, 33, 1000, 4096, 4097, 5000, 2097152, 2097153, 2097200}) {
        const size_t padded = (n + 7) & ~size_t(7);
        float* x = gx.floats(padded);
        float* y = gy.floats(padded);
        auto input = [](size_t i) { return float(int(mix32(uint32_t(i)) % 1031) - 515) / 113.f; };
        for (size_t i = 0; i < padded; ++i) {
            x[i] = input(i);
            y[i] = input(i + max_n);
        }
        require(ffi_call_axpy_f32(u, n, x, y, alpha));
        for (size_t i = 0; i < padded; ++i) {
            const float before = input(i + max_n);
            const float want = i < n ? std::fma(alpha, input(i), before) : before;
            if (!same_f32(x[i], input(i)) || !same_f32(y[i], want))
                throw std::runtime_error(std::format("AXPY AOT N={} element {}", n, i));
        }
    }
}

void test_channel_partition() {
    CacheLineChannel<uint64_t, 64> q;
    uint64_t x = 0;
    check(!q.try_pop(x) && q.capacity() == 64 && alignof(decltype(q)) >= 64, "empty SPSC channel");
    for (uint64_t i = 0; i < q.capacity(); ++i) check(q.try_push(i), "fill SPSC");
    check(!q.try_push(64) && q.size_approx() == 64, "full SPSC must reject push");
    constexpr uint64_t count = 250003;
    const auto deadline = GetTickCount64() + 15000;
    std::jthread producer([&](std::stop_token stop) {
        for (uint64_t i = q.capacity(); i < count; ++i)
            while (!q.try_push(i)) {
                if (stop.stop_requested()) return;
                _mm_pause();
            }
    });
    for (uint64_t i = 0; i < count; ++i) {
        while (!q.try_pop(x)) {
            check(GetTickCount64() < deadline, "SPSC stalled");
            _mm_pause();
        }
        check(x == i, "SPSC reorder, duplicate or lost value at wraparound");
    }
    producer.join();
    check(!q.try_pop(x) && q.size_approx() == 0, "drained SPSC");
    auto proof = [](OwnershipSpan b) {
        const OwnershipSpan s[] = {{0, 0, 8, 64, 96}, b};
        return verify_no_race_partition(s);
    };
    const auto ok = proof({1, 8, 16, 128, 160});
    check(ok.disjoint_bytes && ok.cache_line_clean && ok.active_workers == 2 && ok.why.empty(), "separate lines");
    const auto shared = proof({1, 8, 16, 96, 128});
    check(shared.disjoint_bytes && !shared.cache_line_clean && !shared.why.empty(), "false sharing");
    for (const auto& bad : {OwnershipSpan{1, 8, 16, 92, 128}, {1, 8, 16, 0, 32}, {0, 8, 16, 128, 160},
                            {1, 8, 8, 128, 160}, {1, 8, 16, 128, 128}, {1, 7, 16, 128, 160}}) {
        const auto p = proof(bad);
        check(!p.disjoint_bytes && !p.cache_line_clean && !p.why.empty(), "invalid partition");
    }
}

void test_topology(PcoreTopologyPool& pool) {
#ifndef _WIN32
    // Independent of plat::enumerate_cpu_cores: physical cores are the SMT sibling sets of
    // thread_siblings_list (not (package, core_id)); classes are the distinct performance keys
    // (cpu_capacity, else Intel hybrid cpu_core / cpu_atom membership), ranked from 0.
    const auto read_list = [](const std::string& path) {
        std::ifstream f(path);
        std::string line;
        std::getline(f, line);
        return plat::parse_cpu_list(line);
    };
    const auto big = read_list("/sys/devices/cpu_core/cpus"), atom = read_list("/sys/devices/cpu_atom/cpus");
    const auto online = read_list("/sys/devices/system/cpu/online");
    check(!online.empty(), "physical topology");
    std::map<std::vector<int>, long long> core_perf;  // sibling set -> performance key
    for (int cpu : online) {
        const std::string base = std::format("/sys/devices/system/cpu/cpu{}/", cpu);
        auto siblings = read_list(base + "topology/thread_siblings_list");
        if (siblings.empty()) siblings = {cpu};
        long long perf = 0;
        if (std::ifstream f(base + "cpu_capacity"); !(f >> perf)) perf = 0;
        if (perf == 0 && !big.empty() && !atom.empty()) perf = std::ranges::find(big, cpu) != big.end() ? 2 : 1;
        auto& slot = core_perf[siblings];
        slot = std::max(slot, perf);
    }
    std::set<long long> keys;
    for (const auto& [siblings, perf] : core_perf) keys.insert(perf);
    unsigned highest = 0;
    std::set<int> expected;
    for (const auto& [siblings, perf] : core_perf) {
        std::vector<int> allowed;
        for (int c : siblings) {
            if (CPU_ISSET(c, &plat::kStartupAffinity)) allowed.push_back(c);
        }
        if (allowed.empty()) continue;
        const auto cls = unsigned(std::distance(keys.begin(), keys.find(perf)));
        if (cls < highest) continue;
        if (cls > highest) {
            expected.clear();
            highest = cls;
        }
        expected.insert(*std::ranges::min_element(allowed));
    }
    check(!expected.empty() && pool.size() == expected.size(), "one worker per physical P-core");
    for (const auto& c : pool.cores()) {
        check(c.logical_cpu >= 0 && c.logical_cpu < CPU_SETSIZE && c.efficiency_class == highest, "P-core class");
        check(expected.erase(c.logical_cpu) == 1, "duplicate or SMT sibling selected");
    }
    check(expected.empty(), "missing physical core");
#else
    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
    Bytes buf(length);
    DWORD_PTR allowed = 0, system = 0;
    check(length && GetLogicalProcessorInformationEx(RelationProcessorCore,
          reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data()), &length) &&
          GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system), "physical topology");
    unsigned highest = 0;
    DWORD_PTR expected = 0;
    for (size_t off = 0; off < length;) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        check(info->Size && info->Size <= length - off, "processor record length");
        off += info->Size;
        const auto& p = info->Processor;
        if (!p.GroupCount || p.GroupMask[0].Group != 0) continue;
        const auto mask = allowed & p.GroupMask[0].Mask;
        if (!mask || p.EfficiencyClass < highest) continue;
        if (p.EfficiencyClass > highest) {
            expected = 0;
            highest = p.EfficiencyClass;
        }
        expected |= DWORD_PTR(1) << std::countr_zero(mask);
    }
    check(expected && pool.size() == size_t(std::popcount(expected)), "one worker per physical P-core");
    for (const auto& c : pool.cores()) {
        check(c.logical_cpu >= 0 && c.logical_cpu < 64 && c.efficiency_class == highest, "P-core class");
        const auto bit = DWORD_PTR(1) << c.logical_cpu;
        check((expected & bit) != 0, "duplicate or SMT sibling selected");
        expected &= ~bit;
    }
    check(!expected, "missing physical core");
#endif
    const auto noop = [](size_t) {};
    check(!pool.dispatch_wave(0, {}, noop) && !pool.dispatch_wave(pool.size() + 1, {}, noop), "worker bounds");
    for (const auto& bad : {SoftRampConfig{true, -1, 1}, {true, 1, 0}, {true, kNaN, 1}, {true, 10001, 1}})
        check(!pool.dispatch_wave(1, bad, noop), "invalid soft ramp");
    check(!pool.dispatch_wave(pool.size(), {}, [](size_t) { throw std::runtime_error("worker"); }), "lost worker error");
    MultiCoreTelemetry tel;
    require(pool.dispatch_wave(pool.size(), {}, noop, &tel));
    check(tel.workers.size() == pool.size() && !tel.migrated_count, "pinned workers after exception");
    for (size_t i = 0; i < pool.size(); ++i)
        check(tel.workers[i].logical_cpu == pool.cores()[i].logical_cpu, "actual worker CPU");
}

void check_dispatch(const PcoreTopologyPool& pool, const MultiCoreTelemetry& t, size_t threads, bool ramp, size_t active) {
    check(t.no_race_verified && t.cache_line_disjoint && t.requested_cores == threads && t.active_cores == active &&
          t.workers.size() == active && !t.migrated_count, "partition telemetry");
    if (!active) return;
    check(t.ramp_enabled == ramp && t.wall_us >= t.ramp_span_us &&
          (ramp && active > 1 ? t.ramp_span_us > 0 : t.ramp_span_us == 0), "wave timing");
    for (size_t i = 0; i < active; ++i) {
        const auto& w = t.workers[i];
        check(w.worker_id == i && w.logical_cpu == pool.cores()[i].logical_cpu && !w.migrated &&
              w.start_offset_us >= 0 && w.exec_us >= 0, "worker telemetry");
    }
}

void test_mt_gemm(PcoreTopologyPool& pool, const ExecutableUnit& u) {
    struct Shape { size_t m, n, k, ldc; };
    const Shape shapes[] = {{0, 3, 7, 3}, {5, 0, 7, 1}, {19, 17, 0, 32}, {1, 1, 1, 1}, {5, 15, 1, 15},
                            {6, 16, 8, 16}, {7, 17, 9, 32}, {73, 19, 23, 19}, {97, 33, 17, 48}};
    alignas(64) float a[97 * 23], b[23 * 33], ref[97 * 48 + 16], out[97 * 48 + 16];
    uint32_t seed = 42;
    auto next = [&] { return float(int(mix32(++seed) % 127) - 63) / 17.f; };
    std::ranges::generate(a, next);
    std::ranges::generate(b, next);
    for (const auto& [m, n, k, ldc] : shapes) {
        for (float beta : {0.f, 0.5f}) {
            std::ranges::fill(ref, -123.f);
            for (size_t i = 0; i < m; ++i)
                for (size_t j = 0; j < n; ++j) ref[i * ldc + j] = beta ? next() : kNaN;
            const std::vector<float> initial(std::begin(ref), std::end(ref));
            require(ffi_call_gemm_f32(u, m, n, k, -1.25f, a, k, b, n, beta, ref, ldc, 12, 8, 32));
            for (size_t i = 0; i < m; ++i)
                for (size_t j = 0; j < n; ++j) check(std::isfinite(ref[i * ldc + j]), "GEMM NaN poison");
            for (size_t threads : {size_t(1), size_t(2), size_t(4), pool.size()}) {
                const auto spans = plan_gemm_partition(m, n, out, ldc, std::min(threads, pool.size()));
                for (bool ramp : {true, false}) {
                    std::ranges::copy(initial, out);
                    MultiCoreTelemetry t;
                    require(ffi_call_gemm_f32_mt(pool, u, m, n, k, -1.25f, a, k, b, n, beta, out, ldc, 12, 8, 32,
                                                 threads, {ramp}, &t));
                    check_dispatch(pool, t, threads, ramp, m && n ? spans.size() : 0);
                    check(!std::memcmp(ref, out, sizeof(ref)), std::format("MT GEMM {}x{}x{} beta={} threads={}", m, n, k, beta, threads));
                }
            }
        }
    }
    check(!ffi_call_gemm_f32_mt(pool, u, 1, 1, 1, 1, a, 1, b, 1, 0, a, 1, 6, 8, 16, 2), "MT GEMM C/A overlap");
    check(!ffi_call_gemm_f32_mt(pool, u, 1, 1, 1, 1, a, 1, b, 1, 0, out, 1, 6, 8, 16, 0), "MT GEMM zero threads");
}

struct CsrInput {
    float x[64]{};
    std::vector<uint32_t> rp{0}, ci;
    std::vector<float> val;

    explicit CsrInput(size_t rows) {
        for (size_t i = 0; i < 64; ++i) x[i] = float(int(mix32(i) % 83) - 41) / 7.f;
        for (size_t r = 0; r < rows; ++r) {
            for (size_t i = 0; i < (r * 13 + 9) % 37; ++i) {
                ci.push_back(mix32(i + r * 37) % 64);
                val.push_back(float(int(mix32(i + 11 * r) % 97) - 48) / 13.f);
            }
            rp.push_back(uint32_t(ci.size()));
        }
    }
    SealedCsrMatrix seal() const {
        return require(SealedCsrMatrix::seal(uint32_t(rp.size() - 1), 64, rp.data(), ci.data(), val.data()));
    }
};

void test_mt_spmv(PcoreTopologyPool& pool, const ExecutableUnit& u) {
    alignas(64) float ref[288], out[288];
    for (size_t rows : {0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 65, 257}) {
        alignas(64) const CsrInput data(rows);
        const auto csr = data.seal();
        for (size_t shift : {0, 8}) {
            std::ranges::fill(ref, -123.f);
            require(ffi_call_spmv_csr_f32(u, csr, data.x, 64, ref + shift));
            for (size_t threads : {size_t(1), size_t(2), size_t(4), pool.size()}) {
                const auto spans = plan_spmv_partition(rows, out + shift, 32, std::min(threads, pool.size()));
                for (bool audit : {true, false}) {
                    MultiCoreTelemetry t;
                    std::ranges::fill(out, -123.f);
                    std::fill_n(out + shift, rows, kNaN);
                    require(ffi_call_spmv_csr_f32_mt(pool, u, csr, data.x, 64, out + shift, threads, {audit}, &t, audit));
                    check_dispatch(pool, t, threads, audit, spans.size());
                    check(!std::memcmp(ref, out, sizeof(ref)), "MT SpMV absolute CSR offsets, padding and row bits");
                }
            }
        }
        check(csr.intact() && !ffi_call_spmv_csr_f32_mt(pool, u, csr, data.x, 63, out, 1), "MT SpMV sealed ingress");
    }
}

// 15. Only compiler output from the unmodified examples reaches the emulator.
void test_arm_rejections() {
    constexpr uint32_t ret = 0xd65f03c0u;
    auto reject = [](View code, std::string_view reason) {
        const auto c = verify_arm64_machine_code(code);
        check(!c.verified && std::ranges::any_of(c.diagnostics, [&](const auto& d) { return d.code == reason; }),
              std::format("ARM64 {} expected for {}", reason, to_hex(code)));
    };
    reject({}, "abi.empty");
    reject(Bytes{0xc0, 3, 0x5f}, "decode.truncated");
    reject(Bytes{0x1f, 0x20, 3, 0xd5}, "abi.no_ret");
    auto word = [&](uint32_t op, std::string_view reason) {
        const uint32_t pair[] = {op, ret};
        reject({reinterpret_cast<const uint8_t*>(pair), sizeof(pair)}, reason);
    };
    for (auto op : {0xd4000001u, 0xd4000002u, 0xd4000003u}) word(op, "hazard.syscall");
    for (auto op : {0u, 0xd4200000u, 0xd4400000u}) word(op, "hazard.trap");
    for (auto op : {0xd53b4200u, 0xd51b4200u, 0xd508871fu, 0xd50b7520u}) word(op, "hazard.privileged");
    for (auto op : {0xd50b7e20u, 0xd50b7420u}) word(op, "hazard.rowhammer");
    for (auto op : {0xd61f0000u, 0xd65f0000u, 0xd65f0bffu, 0xd65f0fffu}) word(op, "hazard.indirect_branch");
    for (auto op : {0x94000001u, 0xd63f0000u}) word(op, "abi.call");
    for (auto op : {0x10000000u, 0x90000000u, 0x58000000u, 0x9c000000u}) word(op, "abi.pc_relative");
    for (auto op : {0x14000002u, 0x17ffffffu, 0x54000040u, 0xb4ffffe0u}) word(op, "cfi.branch_out_of_bounds");
    for (auto op : {0x910003e0u, 0x9100001fu, 0xf94003e0u, 0x3d8003e0u, 0xa9bf7bfdu}) word(op, "abi.stack");
    word(0xf8408400u, "decode.unpredictable");
    for (unsigned r = 18; r <= 30; ++r) {
        const auto reason = r == 18 ? "abi.platform_reg" : "abi.nonvolatile_reg";
        word(0xd2800000u | r, reason);         // movz destination
        word(0xf9400000u | (r << 5), reason);  // ldr base
    }
    for (unsigned r = 8; r <= 15; ++r) {
        word(0x4e20cc00u | r, "abi.nonvolatile_reg");          // FMLA destination
        word(0x1f000000u | (r << 10), "abi.nonvolatile_reg");  // FMADD addend
    }
}

template<class T>
Bytes arm_bytes(const T* src, size_t count) {
    Bytes b(count * sizeof(T));
    if (!b.empty()) std::memcpy(b.data(), src, b.size());
    return b;
}

void test_arm_guards(const Arm64CompiledKernel& k, const Arm64Certificate& c, const UnitIR& other) {
    auto reject = [&](const Arm64Certificate& cert, size_t nx, size_t ny, bool writable, uint64_t limit, std::string_view reason) {
        Arm64EmuState s;
        s.x[0] = 1;
        s.x[1] = 0x1000;
        s.x[2] = 0x2000;
        std::vector<Arm64MemRegion> mem{{"X", s.x[1], Bytes(nx), false}, {"Y", s.x[2], Bytes(ny), writable}};
        const auto result = emulate_arm64(k.code, cert, s, mem, limit);
        check(!result && result.error().code == reason, reason);
    };
    auto bad = c;
    bad.verified = false;
    bad.cert_digest = compute_arm64_cert_digest(bad);
    reject(bad, 4, 4, true, 100, "emu.unverified");
    bad = c;
    bad.listing.front().word ^= 1;
    check(!arm64_certificate_intact(bad), "ARM64 listing bound to digest");
    reject(bad, 4, 4, true, 100, "emu.cert_tampered");
    bad = c;
    bad.cert_digest[0] ^= 1;
    reject(bad, 4, 4, true, 100, "emu.cert_tampered");
    const auto different = require(compile_unit_arm64(other));
    reject(verify_arm64_machine_code(different.code, merkle_root(other)), 4, 4, true, 100, "emu.code_mismatch");
    reject(c, 3, 4, true, 100, "emu.oob_read");
    reject(c, 4, 4, false, 100, "emu.readonly_write");
    reject(c, 4, 4, true, 1, "emu.step_limit");
}

void check_higham(float native, float arm, double sum, double mag, size_t terms, size_t lanes, size_t extra) {
    const double ku = double((terms + lanes - 1) / lanes + extra) * 0x1p-24;
    const double bound = ku / (1.0 - ku) * mag;
    check(std::abs(double(native) - sum) <= bound && std::abs(double(arm) - sum) <= bound &&
          std::abs(double(native) - arm) <= 2 * bound, "native and NEON results outside Higham envelope");
}

void preserved25(const Arm64EmuState& s);

void arm_parity(const Arm64CompiledKernel& k, const Arm64Certificate& c, const ExecutableUnit& u, size_t n) {
    Arm64EmuState s;
    s.x[0] = n;
    std::vector<Arm64MemRegion> mem;
    auto map = [&](const char* name, Bytes bytes, bool writable = false) {
        const uint64_t base = (mem.size() + 1) * 0x10000;
        s.x[mem.size() + 1] = base;
        mem.push_back({name, base, std::move(bytes), writable});
    };
    auto run = [&] {
        const auto r = emulate_arm64(k.code, c, s, mem);
        if (!r) throw std::runtime_error(r.error().message);
        preserved25(s);
        check(*r && s.sp == kArm64SpCanary && s.x[30] == kArm64LrCanary, "AAPCS64 SP and LR");
    };
    auto output = [&](size_t i) {
        float result;
        const auto& bytes = mem.back().data;
        check((i + 1) * 4 <= bytes.size(), "NEON output index");
        std::memcpy(&result, bytes.data() + 4 * i, 4);
        return result;
    };
    if (u.abi() == KernelAbi::SpmvCsrF32) {
        alignas(64) const CsrInput data(n);
        const auto csr = data.seal();
        alignas(64) float y[65]{};
        check(n <= std::size(y), "CSR edge capacity");
        map("row_ptr", arm_bytes(data.rp.data(), n + 1));
        map("col_idx", arm_bytes(data.ci.data(), data.ci.size()));
        map("val", arm_bytes(data.val.data(), data.val.size()));
        map("X", arm_bytes(data.x, 64));
        map("Y", Bytes(n * 4, 0xff), true);
        require(ffi_call_spmv_csr_f32(u, csr, data.x, 64, y));
        if (n == 1) {
            mem.back().data.pop_back();
            const auto r = emulate_arm64(k.code, c, s, mem);
            check(!r && r.error().code == "emu.oob_write", "one-byte short SpMV output");
            mem.back().data.push_back(0xff);
            s = {};
            s.x[0] = n;
            for (size_t i = 0; i < mem.size(); ++i) s.x[i + 1] = mem[i].base;
        }
        run();
        for (size_t i = 0; i < n; ++i) {
            double sum = 0, mag = 0;
            for (size_t j = data.rp[i]; j < data.rp[i + 1]; ++j) {
                const double term = double(data.val[j]) * data.x[data.ci[j]];
                sum += term;
                mag += std::abs(term);
            }
            check_higham(y[i], output(i), sum, mag, data.rp[i + 1] - data.rp[i], 8, 8);
        }
        return;
    }
    alignas(64) float a[4100], b[4100];
    check(n <= std::size(a), "dense edge capacity");
    for (size_t i = 0; i < n; ++i) {
        a[i] = float(int(mix32(i + 23) % 101) - 50) / 17.f;
        b[i] = float(int(mix32(i + 71) % 103) - 51) / 11.f;
    }
    map("A", arm_bytes(a, n));
    if (u.abi() == KernelAbi::AxpyF32) {
        constexpr float alpha = 0.3123f;
        map("Y", arm_bytes(b, n), true);
        s.v[0][0] = std::bit_cast<uint32_t>(alpha);
        run();
        require(ffi_call_axpy_f32(u, n, a, b, alpha));
        for (size_t i = 0; i < n; ++i) check(same_f32(output(i), b[i]), "NEON vs native strict AXPY");
        return;
    }
    const bool clamp = u.abi() == KernelAbi::ClampSumF32;
    constexpr float lo = -0.625f, hi = 0.9375f;
    if (clamp) {
        s.v[0][0] = std::bit_cast<uint32_t>(lo);
        s.v[1][0] = std::bit_cast<uint32_t>(hi);
    } else {
        map("B", arm_bytes(b, n));
    }
    run();
    const float native = clamp ? require(ffi_call_clamp_sum_f32(u, n, a, lo, hi)) : require(ffi_call_dot_f32(u, n, a, b));
    double sum = 0, mag = 0;
    for (size_t i = 0; i < n; ++i) {
        const double term = clamp ? double(std::clamp(a[i], lo, hi)) : double(a[i]) * b[i];
        sum += term;
        mag += std::abs(term);
    }
    check_higham(native, std::bit_cast<float>(s.v[0][0]), sum, mag, n, clamp ? 16 : 32, k.unit_name == "dot_f32" ? 8 : 12);
}

void test_arm_unit(const Example& input, const ExecutableUnit& u, const UnitIR& dot) {
    const auto& ir = input.ir;
    const auto k = require(compile_unit_arm64(ir));
    const auto c = verify_arm64_machine_code(k.code, merkle_root(ir));
    check(c.verified && arm64_certificate_intact(c) && c.sha256_ir == merkle_root(ir) && c.sha256_code == sha256(k.code) &&
          c.listing.size() == k.provenance.size() && 4 * c.listing.size() == k.code.size() &&
          !(c.used_gprs & ~0x3ffffu) && !(c.used_vecs & 0xff00u), "NEON volatile-only certificate");
    for (size_t i = 0; i < c.listing.size(); ++i) {
        const auto& d = c.listing[i];
        const auto& p = k.provenance[i];
        check(d.offset == 4 * i && d.offset == p.pc_offset && d.mnemonic == p.asm_desc &&
              !p.layer0_axiom.empty() && !p.layer2_op.empty() && !(d.used_gprs & ~0x3ffffu) && !(d.used_vecs & 0xff00u),
              std::format("{} pc {}: {} vs {}", k.unit_name, d.offset, d.mnemonic, p.asm_desc));
    }
    const auto report = require(validate_arm64_unit(ir));
    check(report.all_ok && report.tcb_verified && report.callee_saved_ok && report.cert_digest_hex == to_hex(c.cert_digest) &&
          report.passed() == report.cases.size(), "NEON validation");
    for (size_t n : {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 33, 65}) {
        const auto it = std::ranges::find(report.cases, n, &Arm64ValidationCase::n);
        check(it != report.cases.end() && it->ok && it->steps && it->max_ratio <= 1, "NEON edge coverage");
        arm_parity(k, c, u, n);
    }
    if (k.unit_name == "axpy_f32") test_arm_guards(k, c, dot);
    if (k.unit_name == "axpy_f32_aot")
        for (size_t n : {4096, 4097, 4100}) arm_parity(k, c, u, n);
}

// 16. Parse the whole document, including nested objects, escapes and numbers.
// Delimiter counting alone misses trailing commas, unescaped controls and NaN.
struct ProjectionJson {
    std::string_view s;
    void space() { s.remove_prefix(std::min(s.size(), s.find_first_not_of(" \t\n\r"))); }
    bool take(char ch) {
        if (s.empty() || s.front() != ch) return false;
        s.remove_prefix(1);
        return true;
    }
    bool string() {
        if (!take('"')) return false;
        while (!s.empty()) {
            if (take('"')) return true;
            if (take('\\')) {
                if (take('u')) {
                    if (s.size() < 4 || s.substr(0, 4).find_first_not_of("0123456789abcdefABCDEF") != s.npos) return false;
                    s.remove_prefix(4);
                    continue;
                }
                if (s.empty() || !std::string_view("\"\\/bfnrt").contains(s.front())) return false;
            } else if (uint8_t(s.front()) < 32) return false;
            s.remove_prefix(1);
        }
        return false;
    }
    bool digits() {
        const size_t n = std::min(s.size(), s.find_first_not_of("0123456789"));
        s.remove_prefix(n);
        return n > 0;
    }
    bool value(unsigned depth) {
        space();
        if (s.empty() || depth > 32) return false;
        if (s.front() == '"') return string();
        const bool obj = take('{');
        if (obj || take('[')) {
            const char end = obj ? '}' : ']';
            space();
            if (take(end)) return true;
            do {
                space();
                if (obj) {
                    if (!string()) return false;
                    space();
                    if (!take(':')) return false;
                }
                if (!value(depth + 1)) return false;
                space();
            } while (take(','));
            return take(end);
        }
        for (std::string_view literal : {"true", "false", "null"}) {
            if (s.starts_with(literal)) {
                s.remove_prefix(literal.size());
                return true;
            }
        }
        take('-');
        if (!take('0') && !digits()) return false;
        if (take('.') && !digits()) return false;
        if (take('e') || take('E')) {
            if (!take('+')) take('-');
            return digits();
        }
        return true;
    }
    bool valid() {
        space();
        if (!s.starts_with('{') || !value(0)) return false;
        space();
        return s.empty();
    }
};

void test_projection(const Example& e) {
    for (auto arch : {ProjectArch::X86_64, ProjectArch::Arm64, ProjectArch::Both}) {
        const auto r = require(project_unit(e.ir, {arch}));
        const bool both = arch == ProjectArch::Both;
        check(r.ir_verdict == "VERIFIED" && r.merkle_root == to_hex(merkle_root(e.ir)) && r.unit == e.ir.find("unit")->header &&
              r.pseudocode.contains(r.unit) && r.pseudocode.contains("__restrict") && !r.fp_mode.empty() &&
              r.arches.size() == (both ? 2u : 1u) && !r.cross.empty() == both, "projector badges and pseudocode");
        for (size_t i = 0; i < r.arches.size(); ++i) {
            const auto& v = r.arches[i];
            const bool arm = arch == ProjectArch::Arm64 || i == 1;
            check(v.arch == (arm ? "arm64" : "x86_64"), "architecture selection");
            if (arm && e.kind == KernelAbi::GemmMicro6x16F32) {
                check(!v.available && !v.tcb_verified && v.unavailable_reason.contains("zero-spill") &&
                      v.live.empty() && v.provenance.empty() && v.ports.rows.empty(), "unavailable ARM64 GEMM");
                continue;
            }
            check(v.available && v.unavailable_reason.empty() && v.tcb_verified && v.cert_digest.size() == 64 &&
                  (arm ? v.emulator.starts_with("PASS") : v.hybrid_verdict == "VERIFIED" && v.hybrid_tiers.size() == 3),
                  std::format("{} {} verification badges", r.unit, v.arch));
            check(!v.live.empty() && v.peak_gpr && v.peak_simd && !v.ports.rows.empty() && v.ports.loop_insts &&
                  v.ports.ii_cycles > 0 && !v.ports.bottleneck.empty(), "live registers and port model");
            for (const auto& l : v.live)
                check(l.uses && l.first_pc <= l.last_pc && l.last_pc < v.code_bytes && !l.bar.empty(), "live interval");
            check(v.inst_count && v.provenance.size() == v.inst_count, "complete provenance");
            for (const auto& p : v.provenance)
                check(p.pc < v.code_bytes && !p.bytes.empty() && !p.disasm.empty() && !p.l2.empty() && !p.l0.empty(),
                      std::format("{} {} provenance at {}", r.unit, v.arch, p.pc));
        }
        for (auto fmt : {ProjectFormat::Text, ProjectFormat::Markdown, ProjectFormat::Json}) {
            const auto text = render_projection(r, fmt);
            check(text == render_projection(r, fmt) && text.contains(r.unit) && text.contains(r.merkle_root), "stable projection");
            for (const auto& v : r.arches)
                check(text.contains(v.target) && (v.available || text.contains("zero-spill")), "render target and refusal");
            if (fmt == ProjectFormat::Json) {
                check(ProjectionJson{text}.valid() && text.contains("\"schema\": \"jot.projection/1\"") &&
                      text.contains("\"arches\": [") && text.contains("\"live_ranges\": [") && text.contains("\"ports\": {") &&
                      text.contains("\"provenance\": [") && text.contains("\"cross_isa\": ["), "projection JSON syntax and schema");
            } else {
                check(text.contains("```cpp") == (fmt == ProjectFormat::Markdown), "Markdown code fence");
            }
        }
    }
}

// Additional findings from the independent source review. Every expectation
// describes the desired behavior. A failing check is a reproducible open issue.
template<class Expect>
void review_nt(const AotFixture& a, Expect expect) {
    const auto& e = a.entry;
    // These retain all instruction boundaries. No altered stream is ever loaded.
    auto rejects = [&](const Bytes& from, size_t byte, uint8_t replacement) {
        return !hybrid_accepts(a.input.ir, replace_instruction(e, from, byte, replacement));
    };
    expect(rejects({0x48, 0x85, 0xc9}, 0, 0x40),
           "src/jot_hybrid_verify.hpp:6845  test ecx,ecx skips all work at N=2^32");
    expect(rejects({0x48, 0x89, 0xc8}, 0, 0x40),
           "src/jot_hybrid_verify.hpp:6876  mov eax,ecx truncates the DRAM trip count before shr rax,5");
    expect(rejects({0xc4, 0xc1, 0x7c, 0x2b, 0}, 3, 0x29),
           "src/jot_hybrid_verify.hpp:7255  one of four DRAM stores can be temporal despite nt_when");
    expect(rejects({0x0f, 0x18, 0x8a, 0, 2, 0, 0}, 2, 0x82),
           "src/jot_hybrid_verify.hpp:6833  prefetchnta passes as the requested prefetcht0");
    const auto ftz = mutate(a.input, "ftz_daz=off", "ftz_daz=on");
    expect(!hybrid_accepts(ftz, e.code), "src/jot_hybrid_verify.hpp:6574  AOT proof accepts ftz_daz=on");
    const auto undeclared = mutate(a.input, "  tier.residency(Y, nt_bypass)\n", "");
    const auto machine_only = verify_machine_code(e.code, merkle_root(undeclared));
    check(machine_only.verified && !certify_unit(undeclared, e.code).verified, "distinct machine and IR checks");
    expect(!verify_hybrid(undeclared, e.code, machine_only).verified,
           "src/jot_hybrid_verify.hpp:7290  machine-only certificate bypasses the IR nt_bypass obligation");
    const auto extra = mutate(a.input, "ensures writes(Y)", "ensures writes(Y)\n  ensures forall(i in 0..N: Y'[i] == 0.0)");
    expect(!hybrid_accepts(extra, e.code), "src/jot_hybrid_verify.hpp:6575  contradictory AOT postcondition ignored");

    // RSP after the prologue is 16-byte aligned. [rsp+36] cannot be 32-byte
    // aligned on ANY call, yet the entire 32-byte operand is within scratch.
    const auto scratch = test_frame({0xc4, 0xe1, 0x7c, 0x2b, 0x44, 0x24, 36, 0x0f, 0xae, 0xf8}, 80, false);
    expect(!verify_machine_code(scratch, {}, true).verified,
           "src/jot_tcb.hpp:1982  frame verifier accepts necessarily misaligned vmovntps [rsp+36]");
    const TempCache temp;
    ProofCache cache(temp.path);
    auto wrong = e;
    wrong.abi = uint32_t(KernelAbi::DotF32);
    const auto hit = cache.put(wrong) ? cache.get(e.key, e.ir_root) : std::nullopt;
    expect(!hit || hit->abi == e.abi, "src/jot_cache.hpp:586  NT-writing AXPY cached as read-only dot");
    expect(ExecutableUnit::abi_cert_mismatch(e.cert, KernelAbi::DotF32) != nullptr,
           "src/jot_runtime_win64.hpp:94  leaf ABI check allows NT-writing AXPY under the dot calling convention");

    const auto r = require(project_unit(a.input.ir, {ProjectArch::X86_64, false}));
    const auto& v = r.arches.front();
    const auto ra = std::ranges::find(v.live, "rax", &LiveRange::reg);
    const auto fence = std::ranges::find(e.cert.listing, "sfence", &DecodedInst::mnemonic);
    check(ra != v.live.end() && fence != e.cert.listing.end(), "AOT live range fixture");
    expect(ra->last_pc < fence->offset, "src/jot_projector.hpp:610  sfence ModRM extends the rax live range");
}

template<class Expect>
void review_arm(const WaveSuite& w, const AotFixture& a, Expect expect) {
    expect(kArm64CalleeSavedGprs == 0x3ff80000u, "src/jot_arm64_tcb.hpp:133  callee-saved GPR mask omits x29");
    // Check dataflow recognition without emulating any edited program.
    auto changed = [](const Example& input, std::string_view from, std::string_view to) {
        const auto altered = compile_unit_arm64(mutate(input, from, to));
        return !altered || altered->code != require(compile_unit_arm64(input.ir)).code;
    };
    expect(changed(w.axpy.input, "ffma(%va, %x, %y)", "ffma(%va, %y, %x)"),
           "src/jot_arm64_encoder.hpp:922  AXPY ignores swapped X/Y in the main FMA");
    expect(changed(a.input, "load_tile4(X, %i)", "load_tile4(Y, %i)"),
           "src/jot_arm64_encoder.hpp:922  AOT ignores a changed tile source");
    expect(changed(w.clamp.input, "fmin(%vhi, %c0)", "fmin(%vhi, %a)"),
           "src/jot_arm64_encoder.hpp:944  clamp accepts a disconnected lower bound");
    expect(changed(w.dot.input, "ffma(%a, %b, %acc)", "ffma(%a, %a, %acc)"),
           "src/jot_arm64_encoder.hpp:956  dot silently substitutes A*B for A*A");
    expect(changed(w.spmv.input, "store.scalar(Y, %r, %s)", "store.scalar(Y, %r, %z)"),
           "src/jot_arm64_encoder.hpp:971  CSR ignores the stored SSA value");
    expect(!compile_unit_arm64(mutate(w.spmv.input, "  req proof.sealed(col_idx)\n", "")),
           "src/jot_arm64_encoder.hpp:793  CSR claims a missing sealed-index witness");
    expect(!compile_unit_arm64(mutate(w.dot.input, "ceil_div(N, 32)", "ceil_div(N, 4294967328)")),
           "src/jot_arm64_encoder.hpp:468  oversized Higham divisor wraps to 32");
    expect(!compile_unit_arm64(mutate(w.axpy.input, "Y'[i] == fma", "Y'[i] != fma")),
           "src/jot_arm64_encoder.hpp:925  inverted AXPY postcondition matches by substring");
    const auto unrolled = compile_unit_arm64(mutate(w.axpy.input, "unroll(4)", "unroll(8)"));
    expect(!unrolled || !std::ranges::any_of(unrolled->provenance, [](const auto& p) {
        return p.layer0_axiom.contains("%i + 15 < N") || p.layer0_axiom.contains("cursor += 64 B");
    }), "src/jot_arm64_encoder.hpp:535  unroll(8) still claims 16 floats and a 64-byte cursor step");

    Arm64CodeBuffer cb;
    Arm64Asm assembler(cb);
    assembler.movz(0, 1, 1);
    assembler.ret();
    cb.finalize();
    const auto cert = verify_arm64_machine_code(cb.bytes);
    check(cert.verified, "shifted MOVZ control");
    expect(cb.provenance.front().asm_desc == cert.listing.front().mnemonic,
           "src/jot_arm64_encoder.hpp:159  shifted movz loses its shift in provenance");

    const auto k = require(compile_unit_arm64(w.clamp.input.ir));
    const auto c = verify_arm64_machine_code(k.code, merkle_root(w.clamp.input.ir));
    for (size_t n : {1, 16}) {
        alignas(64) float input[16]{};
        input[0] = kNaN;
        const float native = require(ffi_call_clamp_sum_f32(w.clamp.unit, n, input, -1, 1));
        Arm64EmuState s;
        s.x[0] = n;
        s.x[1] = 0x1000;
        s.v[0][0] = std::bit_cast<uint32_t>(-1.f);
        s.v[1][0] = std::bit_cast<uint32_t>(1.f);
        std::vector<Arm64MemRegion> mem{{"A", s.x[1], arm_bytes(input, n), false}};
        check(emulate_arm64(k.code, c, s, mem).has_value(), "NEON clamp NaN control");
        expect(same_f32(native, std::bit_cast<float>(s.v[0][0])),
               n == 1 ? "src/jot_arm64_encoder.hpp:737  scalar clamp drops a quiet NaN propagated by x86"
                      : "src/jot_arm64_encoder.hpp:654  NEON clamp drops a quiet NaN propagated by x86");
    }
}

template<class Expect>
void review_fp_dispatch(const WaveSuite& w, const AotFixture& a, const GemmFixture& g, Expect expect) {
    const MxcsrGuard restore;
    alignas(64) float x[16]{std::numeric_limits<float>::denorm_min()}, y[32]{};
    const auto k = require(compile_unit_arm64(a.input.ir));
    const auto c = verify_arm64_machine_code(k.code, merkle_root(a.input.ir));
    Arm64EmuState s;
    s.x[0] = 1;
    s.x[1] = 0x1000;
    s.x[2] = 0x2000;
    s.v[0][0] = std::bit_cast<uint32_t>(1.f);
    std::vector<Arm64MemRegion> mem{{"X", s.x[1], arm_bytes(x, 1), false}, {"Y", s.x[2], Bytes(4), true}};
    auto pool = require(PcoreTopologyPool::create(2));
    uint32_t rp[33]{}, ci[32]{};
    float val[32]{};
    for (uint32_t i = 0; i < 32; ++i) {
        rp[i + 1] = i + 1;
        val[i] = 1;
    }
    const auto csr = require(SealedCsrMatrix::seal(32, 16, rp, ci, val));
    auto correct = [&] { return std::ranges::all_of(y, [](float v) { return std::bit_cast<uint32_t>(v) == 1; }); };
    auto spmv = [&] { return ffi_call_spmv_csr_f32_mt(*pool, w.spmv.unit, csr, x, 16, y, pool->size()); };
    check(spmv() && correct(), "subnormal SpMV control");
    std::ranges::fill(y, 0.f);
    _mm_setcsr(0x9fc0);
    const bool ran = ffi_call_axpy_f32(a.unit, 1, x, y, 1.f).has_value();
    const bool emulated = emulate_arm64(k.code, c, s, mem).has_value();
    expect(!ran || std::bit_cast<uint32_t>(y[0]) == 1,
           "src/jot_runtime_win64.hpp:503  AOT ingress silently loses subnormals under FTZ/DAZ");
    expect(!emulated || mem[1].data == arm_bytes(x, 1),
           "src/jot_arm64_tcb.hpp:868  emulator FMA inherits host FTZ/DAZ despite FPCR.FZ=0");
    expect(!spmv() || correct(), "src/jot_multicore.hpp:652  SpMV accepts caller FTZ/DAZ and corrupts subnormal rows");
    _mm_setcsr(0x1f80);
    if (pool->size() == 2) {
        MultiCoreTelemetry raw;
        require(pool->dispatch_wave(2, {}, [](size_t) {}, &raw));
        expect(raw.requested_cores == 2, "src/jot_multicore.hpp:477  direct dispatch omits requested_cores");
        require(pool->dispatch_wave(2, {}, [](size_t slot) { if (slot) _mm_setcsr(0x9fc0); }));
        std::ranges::fill(y, 0.f);
        const bool ok = !spmv() || correct();
        alignas(64) float out[12 * 16]{};
        std::ranges::fill(out, -1.f);
        const auto gemm = ffi_call_gemm_f32_mt(*pool, g.unit, 12, 16, 0, 1, nullptr, 0, nullptr, 0, 0,
                                              out, 16, 6, 8, 16, 2);
        require(pool->dispatch_wave(2, {}, [](size_t) { _mm_setcsr(0x1f80); }));
        expect(ok, "src/jot_multicore.hpp:688  persistent worker FTZ/DAZ leaks into the next SpMV dispatch");
        expect(std::ranges::all_of(out, [&](float v) { return v == (gemm ? 0.f : -1.f); }),
               "src/jot_multicore.hpp:612  worker FTZ/DAZ causes GEMM to fail after partially writing C");
    }
}

template<class Expect>
void review_workspace_gate(const GemmFixture& g, Expect expect) {
    auto pool = require(PcoreTopologyPool::create(1));
    check(pool->workspace(0).reserve(64, 64), "reserve ingress fixture");
    const float* panel = pool->workspace(0).a();
    float b = 1, out = 0;
    // Hold the dispatch lock while a second caller attempts ingress. An alias
    // diagnostic before release proves the second caller read the pool's private
    // workspace while its owner could be growing it. Keep the allocation stable
    // throughout this test so the test itself never races a read against reserve.
    std::future<std::expected<void, std::string>> pending;
    bool early = false;
    require(pool->dispatch_wave(1, {}, [&](size_t) {
        pending = std::async(std::launch::async, [&] {
            return ffi_call_gemm_f32_mt(*pool, g.unit, 1, 1, 1, 1, panel, 1, &b, 1, 0, &out, 1, 6, 8, 16, 1);
        });
        early = pending.wait_for(std::chrono::milliseconds(500)) == std::future_status::ready;
    }));
    const auto result = pending.get();
    expect(!result && !(early && result.error().contains("overlaps a worker GemmWorkspace")),
           "src/jot_multicore.hpp:586  GEMM reads mutable workspace metadata outside the pool dispatch lock");
}

// Invoke the sibling binary without a shell. Keep CLI inputs, JSON and any
// benchmark artifacts under the same private temporary directory as cache QA.
#ifndef _WIN32
// Linux: fork + execv of bin/jot (no shell). `command` keeps the Windows spelling ("jot.exe view ...");
// its first word names the program and the rest are space-separated arguments (no quoting is used).
std::pair<DWORD, std::string> review_cli_json(const fs::path& dir, std::wstring command,
        const fs::path& exe = fs::absolute(fs::path(__FILE__).parent_path().parent_path() / "bin" / "jot"), bool capture_error = false) {
    const auto path = dir / "result.json";
    std::vector<std::string> args{exe.string()};
    std::string word;
    bool program = true;
    for (const wchar_t ch : command + L' ') {
        if (ch != L' ') {
            word += char(ch);
        } else if (!word.empty()) {
            if (!program) args.push_back(word);
            program = false;
            word.clear();
        }
    }
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    const std::string out = path.string(), cwd = dir.string();
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {  // child: async-signal-safe calls only
        const int o = open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        const int sink = open("/dev/null", O_RDWR);
        if (o < 0 || sink < 0 || chdir(cwd.c_str()) != 0 || dup2(sink, 0) < 0 ||
            dup2(capture_error ? sink : o, 1) < 0 || dup2(capture_error ? o : sink, 2) < 0) _exit(127);
        execv(argv[0], argv.data());
        _exit(127);
    }
    check(pid > 0, "start jot.exe");
    int status = 0;
    pid_t waited = 0;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);
    check(waited == pid && WIFEXITED(status) && WEXITSTATUS(status) != 127, "read jot.exe exit status");
    std::ifstream in(path, std::ios::binary);
    return {DWORD(WEXITSTATUS(status)), std::string(std::istreambuf_iterator<char>{in}, {})};
}
#else
std::pair<DWORD, std::string> review_cli_json(const fs::path& dir, std::wstring command,
        const fs::path& exe = fs::path(__FILE__).parent_path().parent_path() / "bin" / "jot.exe", bool capture_error = false) {
    const auto path = dir / "result.json";
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE output = CreateFileW(path.c_str(), GENERIC_WRITE, 0, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    check(output != INVALID_HANDLE_VALUE, "open CLI output");
    HANDLE sink = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = sink;
    si.hStdError = capture_error ? output : sink;
    si.hStdOutput = capture_error ? sink : output;
    PROCESS_INFORMATION pi{};
    const BOOL started = sink != INVALID_HANDLE_VALUE &&
        CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, dir.c_str(), &si, &pi);
    CloseHandle(output);
    if (sink != INVALID_HANDLE_VALUE) CloseHandle(sink);
    check(started != FALSE, "start jot.exe");
    CloseHandle(pi.hThread);
    DWORD status = 0;
    const bool done = WaitForSingleObject(pi.hProcess, INFINITE) == WAIT_OBJECT_0 && GetExitCodeProcess(pi.hProcess, &status);
    CloseHandle(pi.hProcess);
    check(done, "read jot.exe exit status");
    std::ifstream in(path, std::ios::binary);
    return {status, std::string(std::istreambuf_iterator<char>{in}, {})};
}
#endif

// 17. Phase 2.1 layouts, instruction metadata and generic gate.
using GA = GenericArg;
constexpr auto generic_abi = KernelAbi::WaveGeneric;
constexpr std::string_view nested_types = R"(@type struct Packet {
  field item:Choice @offset(8)
  field serial:u32 @offset(0)
  layout size=32 align=8
}
@type enum Choice {
  tag_type u16
  variant Some(flag:u8, data:Pair) @tag(65535)
  variant Empty @tag(0)
  layout tag_offset=2 payload_offset=8 size=24 align=8
}
@type struct Pair {
  field x:i32 @offset(0)
  field y:u32 @offset(4)
  layout size=8 align=4
}
)";

UnitIR with_types(const Example& e, std::string_view types) { return mutate(e, "@axiom", std::string(types) + "@axiom"); }

void test_types21(const Example& bytes, const Example& dot) {
    const auto ir = with_types(bytes, nested_types);
    const auto tc = parse_and_verify_types(ir);
    const auto& r = tc.registry;
    check(tc.ok && verify_ir(ir).ok && r.sizeof_type("Packet") == 32 && r.alignof_type("Packet") == 8 &&
              r.find_struct("Packet")->fields.at(0).size == 24 && r.find_enum("Choice") &&
              r.find_enum("Choice")->variants.at(0).fields.at(1).offset == 4 &&
              r.find_enum("Choice")->variants.at(0).payload_size == 12,
          "forward references and padded enum fields");
    for (auto t : kAllScalars)
        check(parse_scalar(scalar_name(t)) == t && r.sizeof_type(scalar_name(t)) == scalar_size(t) &&
                  r.alignof_type(scalar_name(t)) == scalar_size(t),
              "scalar layout");
    for (auto t : kAllVecs)
        check(parse_vec(vec_name(t)) == t && r.sizeof_type(vec_name(t)) == 32 && r.alignof_type(vec_name(t)) == 32 &&
                  vec_lanes(t) * scalar_size(vec_elem(t)) == 32,
              "SIMD layout");

    auto bad = [&](std::string_view from, std::string_view to, std::string_view code) {
        std::string src(nested_types);
        src.replace(src.find(from), from.size(), to);
        const auto input = with_types(bytes, src);
        const auto types = parse_and_verify_types(input);
        const auto result = verify_ir(input);
        auto match = [&](const auto& d) { return d.code == code; };
        check(!types.ok && !result.ok && std::ranges::any_of(types.diagnostics, match) &&
                  std::ranges::any_of(result.diagnostics, match),
              std::format("{} for {}", code, to));
    };
    bad("serial:u32 @offset(0)", "serial:u32 @offset(2)", "ir.type_field_misaligned");
    bad("serial:u32 @offset(0)", "serial:u32 @offset(8)", "ir.type_field_overlap");
    bad("serial:u32 @offset(0)", "serial:u32 @offset(32)", "ir.type_field_bounds");
    bad("serial:", "item:", "ir.type_field_duplicate");
    bad("size=32", "size=31", "ir.type_size");
    bad("size=32", "size=0", "ir.type_size");
    for (auto a : {3, 4, 128}) bad("align=8", std::format("align={}", a), "ir.type_align");
    bad("tag_type u16", "tag_type i16", "ir.type_enum_tag");
    bad("@tag(65535)", "@tag(0)", "ir.type_tag_duplicate");
    bad("@tag(65535)", "@tag(65536)", "ir.type_tag_range");
    bad("tag_offset=2", "tag_offset=1", "ir.type_tag_misaligned");
    bad("payload_offset=8", "payload_offset=0", "ir.type_tag_overlap");
    bad("payload_offset=8", "payload_offset=6", "ir.type_payload_align");
    bad("payload_offset=8", "payload_offset=16", "ir.type_payload_bounds");
    bad("variant Empty", "variant Some", "ir.type_variant_duplicate");
    bad("data:Pair", "data:Unknown", "ir.type_unknown");
    bad("x:i32", "x:Pair", "ir.type_cycle");
    bad("x:i32", "x:Packet", "ir.type_cycle");
    bad("data:Pair", "data:Packet", "ir.type_cycle");
    bad("field x:i32", "field x:Other @offset(0)\n  layout size=8 align=4\n}\n@type struct Other {\n  field x:Pair", "ir.type_cycle");
    bad("struct Packet", "struct Pair", "ir.type_duplicate");
    bad("struct Packet", "struct F64", "ir.type_builtin");
    for (auto a : {4, 12, 8, 32, 1 << 30, (1 << 30) + 1}) {
        const auto v = verify_ir(mutate(dot, "align(A, 32)", std::format("align(A, {})", a)));
        if (a == 8 || a == 32 || a == (1 << 30))
            check(v.ok && v.contract.params.at(1).req_align == unsigned(a), "natural / stronger f64 proof.align");
        else
            check(!v.ok && std::ranges::any_of(v.diagnostics, [](const auto& d) { return d.code == "ir.align_insufficient"; }),
                  "weak, non-power-of-two or excessive alignment");
    }
    check(!compile_unit(mutate(dot, "align(A, 32)", "align(A, 8)")), "aligned load requires proof.align(A, 32)");
}

void test_decoder21() {
    static_assert(sizeof(abi::JotRodata) == 2112);
    // Independent encodings, all memory operands [rdx]. Never map these bytes.
    auto decode = [](Bytes b, std::string_view name, unsigned width, bool store = false) {
        tcb_detail::Decoder d(b);
        d.run();
        check(d.diags.empty() && d.info.size() == 1 && d.insts[0].mnemonic == name && d.insts[0].length == b.size() &&
                  d.info[0].has_mem == (width != 0) && d.info[0].access_bytes == width && d.info[0].writes_mem == store &&
                  d.writes_mem == store,
              std::format("decode {} {}", name, to_hex(b)));
    };
    auto vex = [&](uint8_t prefix, uint8_t op, const char* name, unsigned width, bool store = false) {
        decode({0xc5, prefix, op, 0x02}, name, width, store);
    };
    struct Form {
        uint8_t prefix;
        const char* suffix;
        unsigned width;
    };
    for (const auto& [p, suffix, width] :
         std::initializer_list<Form>{{0xfc, "ps", 32}, {0xfd, "pd", 32}, {0xfa, "ss", 4}, {0xfb, "sd", 8}}) {
        uint8_t op = 0x58;
        for (auto stem : {"add", "mul", "", "", "sub", "min", "div", "max"}) {
            if (*stem) decode({0xc5, p, op, 0x02}, "v" + std::string(stem) + suffix, width);
            ++op;
        }
        decode({0xc5, p, 0x51, 0x02}, std::string("vsqrt") + suffix, width);
    }
    vex(0xfb, 0x10, "vmovsd", 8);
    vex(0xfb, 0x11, "vmovsd", 8, true);
    decode({0xc5, 0xf3, 0x10, 0xc2}, "vmovsd", 0);
    vex(0xfd, 0x28, "vmovapd", 32);
    vex(0xfd, 0x29, "vmovapd", 32, true);
    vex(0xfd, 0x10, "vmovupd", 32);
    vex(0xfd, 0x11, "vmovupd", 32, true);
    vex(0xfd, 0x57, "vxorpd", 32);
    vex(0xfd, 0x54, "vandpd", 32);
    vex(0xfd, 0x7c, "vhaddpd", 32);
    vex(0xf8, 0x2e, "vucomiss", 4);
    vex(0xf9, 0x2e, "vucomisd", 8);
    decode({0xc5, 0xfd, 0xc2, 0x02, 0x01}, "vcmppd", 32);
    decode({0xc5, 0xfd, 0xc6, 0x02, 0x05}, "vshufpd", 32);
    decode({0xc4, 0xe3, 0x7d, 0x4b, 0x02, 0x10}, "vblendvpd", 32);
    decode({0xc4, 0xe2, 0xfd, 0xb8, 0x02}, "vfmadd231pd", 32);
    decode({0xc4, 0xe2, 0xf9, 0xb9, 0x02}, "vfmadd231sd", 8);
    decode({0xc4, 0xe2, 0x79, 0xb9, 0x02}, "vfmadd231ss", 4);
    decode({0xc4, 0xe2, 0x7d, 0x19, 0x02}, "vbroadcastsd", 8);
    decode({0xc4, 0xe2, 0x7d, 0x2d, 0x02}, "vmaskmovpd", 32);
    decode({0xc4, 0xe2, 0x7d, 0x2f, 0x02}, "vmaskmovpd", 32, true);
    vex(0xfa, 0x2a, "vcvtsi2ss", 4);
    vex(0xfb, 0x2a, "vcvtsi2sd", 4);
    decode({0xc4, 0xe1, 0xfb, 0x2a, 0x02}, "vcvtsi2sd", 8);
    vex(0xfa, 0x5a, "vcvtss2sd", 4);
    vex(0xfb, 0x5a, "vcvtsd2ss", 8);
    vex(0xfa, 0x2c, "vcvttss2si", 4);
    vex(0xfb, 0x2c, "vcvttsd2si", 8);
    vex(0xfd, 0xfe, "vpaddd", 32);
    vex(0xfd, 0xfa, "vpsubd", 32);
    vex(0xfd, 0xdb, "vpand", 32);
    vex(0xfd, 0xeb, "vpor", 32);
    vex(0xfd, 0xef, "vpxor", 32);
    decode({0xc4, 0xe2, 0x7d, 0x40, 0x02}, "vpmulld", 32);
    decode({0xc4, 0xe2, 0x7d, 0x21, 0x02}, "vpmovsxbd", 8);
    decode({0xc4, 0xe2, 0x7d, 0x25, 0x02}, "vpmovsxdq", 16);
    decode({0xc4, 0xe2, 0x79, 0x25, 0x02}, "vpmovsxdq", 8);
    decode({0xc4, 0xe2, 0x7d, 0x37, 0x02}, "vpcmpgtq", 32);
    decode({0xc4, 0xe2, 0x7d, 0x59, 0x02}, "vpbroadcastq", 8);
    decode({0x88, 0x02}, "mov", 1, true);
    decode({0x66, 0x89, 0x02}, "mov", 2, true);
    decode({0x48, 0x0f, 0xbe, 0x02}, "movsx", 1);
    decode({0x0f, 0xb7, 0x02}, "movzx", 2);
    decode({0x48, 0x63, 0x02}, "movsxd", 4);
    decode({0x0f, 0x94, 0x02}, "setcc", 1, true);
    decode({0x48, 0xf7, 0x12}, "not", 8, true);
    decode({0xf6, 0x1a}, "neg", 1, true);
    for (uint8_t op : Bytes{0xf6, 0xf7})
        for (uint8_t modrm : Bytes{0xf1, 0xf9, 0x32, 0x3a}) {
            const auto c = verify_machine_code(Bytes{op, modrm, 0xc3});
            check(!c.verified && reports(c, "hazard.div_trap"), "div/idiv register and memory operands");
        }
    for (uint8_t op : Bytes{0x10, 0x11, 0x2c})
        check(reports(verify_machine_code(Bytes{0xc5, 0xf3, op, 0x02, 0xc3}), "decode.ud"), "reserved VEX.vvvv");
}

struct Phase21 {
    WaveUnit dot{"dot_f64.jots", generic_abi, "2856242e3f7368d31d7cc6d22f26144711803def07ae47529557368b490d8e12"};
    WaveUnit norm{"norm_l2_f64.jots", generic_abi, "ab22bd2a5cadcbe279b6127f828ab749a51e069bd8261b9351403adffe80e687"};
    WaveUnit vec{"vec3_scale_aos.jots", generic_abi, "e5d51126f4f28947e9acba26d959736be75489ff9a8a364f356f04f09e33ef54"};
    WaveUnit hash{"fnv1a_hash_u8.jots", generic_abi, "7bd9a9b2b44cfbd5da1d360420e7d385b757dfb9361951fc1d324b5f1b2b048a"};
    WaveUnit sum{"result_sum_enum.jots", generic_abi, "553baf4fa1b371a50eaef4692ebef87ef24f5ba7d9f8beab1c0fcf691bd04fc2"};
    auto all() const { return std::array{&dot, &norm, &vec, &hash, &sum}; }
};

// Small independent compiler probes. TCB certification checks the ABI and instruction
// stream. Their value oracle is the host test below, independent of the hybrid calculus.
struct OpUnit {
    IrContract contract;
    ExecutableUnit unit;

    explicit OpUnit(const UnitIR& ir) {
        const auto v = verify_ir(ir);
        if (!v.ok) throw std::runtime_error(v.diagnostics.front().message);
        contract = v.contract;
        const auto k = require(compile_unit(ir));
        const auto cert = certify_unit(ir, k.code);
        if (!cert.verified) throw std::runtime_error(cert.diagnostics.front().message);
        check(k.abi == generic_abi && k.ra_summary.contains("0 stack spills"), "generic operation allocation");
        unit = require(ExecutableUnit::load(k.code, cert, k.abi, contract.min_align));
    }

    GenericResult call(std::initializer_list<GA> args) const { return require(ffi_call_wave_generic(unit, contract, args)); }
};

UnitIR op_ir(std::string_view params, std::string_view names, std::string_view ret, std::string_view body,
             std::string_view region = "region<u8,N>", unsigned align = 1, std::string_view types = "") {
    const bool mut = ret == "void";
    const auto out = mut ? "none" : ret == "f64" || ret == "f32" ? "result=>xmm0" : "result=>rax";
    return parse(std::format(R"(@unit qa_ops
@cap.grant(none)
{}@axiom spec(N:u64, B:{}{}) -> {} {{
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: B -> scalar)
  req proof.align(B, {})
  req proof.size(N <= u64_max / 32)
  ensures {}
}}
@topology topo(N, B{}) {{
  tier.residency(B, l1_stream)
}}
@wave pipe<W=1>(N, B{}) verifies_algebraic(spec) {{
{}
}}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {{
  abi.reg_graph in(N=>rcx, B=>rdx, ctx=>r9) out({}) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) preserve(win64_nonvolatile)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}}
)",
                             types, region, params, ret, align, mut ? "writes(B)" : "result == oracle(N,B)", names, names, body, out));
}

UnitIR scalar_ir(std::string_view x, std::string_view y, std::string_view ret, std::string_view ops) {
    return op_ir(std::format(", x:{}, y:{}", x, y), ", x, y", ret,
                 std::format(R"(  wave.for %i = 0 to N step 1 {{
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    %byte:u8 = load.scalar<u8>(B, %i)
  }}
  {}
  wave.return(%r))",
                             ops));
}

void test_gate21(const Phase21& p) {
    const auto& unit = p.dot.unit;
    const auto c = verify_ir(p.dot.input.ir).contract;
    alignas(64) double a[16]{}, b[16]{};
    const auto n = GA::u64(8), x = GA::region(a, 8, 32), y = GA::region(b, 8, 32);
    auto reject = [&](std::initializer_list<GA> args, std::string_view why) {
        const auto r = ffi_call_wave_generic(unit, c, args);
        check(!r && r.error().contains(why), std::format("generic gate should reject {}", why));
    };
    const GA args[]{n, x, y};
    check(ffi_call_wave_generic(unit, c, args).has_value(), "dot ingress control");
    check(!ffi_call_wave_generic(ExecutableUnit{}, c, args), "unloaded");
    auto other = c;
    other.ir_hash = p.norm.entry.ir_root;
    check(!ffi_call_wave_generic(unit, other, args), "same signature metadata, foreign IR digest");
    reject({n, x}, "arguments");
    reject({GA::i64(8), x, y}, "scalar u64");
    reject({n, GA::region_mut(a, 8), y}, "read-only");
    reject({n, GA::region_bytes(a, 4, 8, false), y}, "element size");
    reject({n, GA::region(a + 1, 8), y}, "proof.align");
    reject({n, GA::region(a + 4, 8, 64), y}, "caller-claimed");
    reject({n, GA::region(a, 8, 3), y}, "power of two");
    reject({n, x, GA::region(a + 4, 8)}, "region.disjoint");
    reject({n, GA::region(a, 7), y}, "elements, but");
    reject({n, GA::region<double>(nullptr, 8), y}, "NULL");
    reject({n, GA::region(a, SIZE_MAX), y}, "overflows");
    auto wrap = x;
    wrap.raw = UINT64_MAX - 31;
    reject({n, wrap, y}, "wraps");
    const auto& entry = p.hash.entry;
    check(p.hash.unit.required_align() == 1 && p.vec.unit.required_align() == 4 && p.sum.unit.required_align() == 8 &&
              !ExecutableUnit::load(entry.code, entry.cert, generic_abi, 0) &&
              !ExecutableUnit::load(entry.code, entry.cert, generic_abi, 3),
          "generic loader alignment contract");
    float xyz[3]{};
    const GA ro[]{GA::u64(1), GA::region_bytes(xyz, 12, 1, false), GA::f32(1), GA::f32(1), GA::f32(1), GA::f32(1)};
    const auto readonly = ffi_call_wave_generic(p.vec.unit, verify_ir(p.vec.input.ir).contract, ro);
    check(!readonly && readonly.error().contains("mutable region"), "read-only storage for region_mut<Vec3,N>");

    const OpUnit narrow(scalar_ir("i8", "u16", "i8", "%r:i8 = ineg(x)"));
    const GA valid[]{GA::u64(0), GA::region<uint8_t>(nullptr, 0), GA::i64(-128), GA::u64(65535)};
    check(ffi_call_wave_generic(narrow.unit, narrow.contract, valid).has_value(), "narrow boundary values");
    for (auto arg : {GA::i64(-129), GA::i64(128), GA::u64(65536)}) {
        auto bad = std::to_array(valid);
        bad[arg.kind == GA::Kind::ScalarI64 ? 2 : 3] = arg;
        const auto r = ffi_call_wave_generic(narrow.unit, narrow.contract, bad);
        check(!r && r.error().contains("does not fit"), "narrow argument range");
    }
    MxcsrGuard restore;
    for (unsigned bit : {0x40u, 0x8000u, 0x8040u}) {
        _mm_setcsr(restore.saved | bit);
        reject({n, x, y}, "FTZ/DAZ");
    }
}

// 18. The generic gate and the raw entry must agree. Snapshot the raw entry separately
// so the C++ gate cannot mask a callee-save violation by restoring its own registers.
GenericResult checked_call(const WaveUnit& w, std::initializer_list<GA> args, void* raw_output = nullptr) {
    const auto c = verify_ir(w.input.ir).contract;
    MxcsrGuard restore;
    _mm_setcsr(0x1fbf); // All sticky status flags set, exception masks on, round-to-nearest.
    const auto result = require(ffi_call_wave_generic(w.unit, c, args));
    check(_mm_getcsr() == 0x1fbf, "generic gate changed MXCSR");
    alignas(64) abi::KernelCtx ctx{};
    ctx.rodata = &abi::kRodata;
    size_t i = 0;
    for (auto a : args) ctx.arg[i++] = a.raw;
    const void* r9 = c.rodata_gpr == 9 ? static_cast<const void*>(ctx.rodata) : &ctx;
    const auto r8 = c.params.size() > 2 && c.params[2].in_gpr == 8 ? ctx.arg[2] : 0;
    CONTEXT before{}, after{};
    auto invoke = [&](auto fn) { return snapshot_call(before, after, fn, ctx.arg[0], ctx.arg[1], r8, r9); };
    if (c.ret_type == "f32") {
        // Raw and gated Vec3 calls receive separate copies of the same input.
        check(raw_output != nullptr, "missing Vec3 raw input");
        ctx.arg[1] = reinterpret_cast<uintptr_t>(raw_output);
        const auto v = invoke(w.unit.entry<ffi_detail::GenericF32Fn>());
        check(std::bit_cast<uint32_t>(v) == result.xmm0_bits, "Vec3 raw/gate parity");
    } else if (c.ret_type == "f64") {
        check(std::bit_cast<uint64_t>(invoke(w.unit.entry<ffi_detail::GenericF64Fn>())) == result.xmm0_bits, "f64 raw/gate parity");
    } else {
        check(invoke(w.unit.entry<ffi_detail::GenericGprFn>()) == result.gpr_bits, "u64 raw/gate parity");
    }
    check_preserved(before, after);
    return result;
}

struct Vec3QA {
    float x, y, z;
};
struct EvalQA {
    uint8_t tag, pad[7];
    double val;
};
static_assert(sizeof(Vec3QA) == 12 && offsetof(Vec3QA, z) == 8 && sizeof(EvalQA) == 16 && offsetof(EvalQA, val) == 8);

// Recover the residuals of rounded products and accumulate them along with
// Neumaier's correction for addition. MSVC long double has only 53 bits.
struct Sum21 {
    double hi = 0, lo = 0;
    void product(double x, double y) {
        const double term = x * y;
        const double s = hi + term;
        lo += std::fma(x, y, -term);
        lo += std::abs(hi) >= std::abs(term) ? (hi - s) + term : (term - s) + hi;
        hi = s;
    }
};

void test_examples21(const Phase21& p) {
    const TempCache dir;
    check(kHybridVerifierSchema.starts_with("JOT-HYBRID/8 "), "hybrid verifier schema");
    {
        ProofCache cache(dir.path);
        for (auto w : p.all()) {
            test_codec(w->input);
            const auto k = require(compile_unit(w->input.ir));
            const auto& e = w->entry;
            check(k.ra_summary.contains("0 stack spills") && !e.cert.uses_spill_frame && k.code == e.code &&
                      !cache.get(e.key, e.ir_root) && cache.put(e),
                  "deterministic spill-free code and cold cache");
        }
    }
    ProofCache cache(dir.path);
    for (auto w : p.all()) {
        const auto& e = w->entry;
        const auto hit = cache.get(e.key, e.ir_root);
        MEMORY_BASIC_INFORMATION mapping{};
        check(VirtualQuery(w->unit.address(), &mapping, sizeof(mapping)) && mapping.Protect == PAGE_EXECUTE_READ,
              "generic code pages must be RX");
        check(hit && hit->code == e.code && hit->cert.cert_digest == e.cert.cert_digest && hit->hybrid.verified &&
                  hit->hybrid.report_digest == e.hybrid.report_digest && w->unit.ir_hash() == e.ir_root,
              "reloaded hybrid proof and RX binding");
    }
    Guarded ga(1024), gb(1024), gv(1200), raw(1200), ge(1600), gu(100);
    for (size_t n : {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 33, 100}) {
        const auto count = GA::u64(n);
        // The pointer must be 32-byte aligned. Poison inaccessible logical lanes
        // within the last vector, then place PAGE_NOACCESS immediately after it.
        const size_t padded = (n + 3) & ~size_t(3);
        auto a = ga.tail<double>(padded), b = gb.tail<double>(padded);
        auto v = gv.tail<Vec3QA>(n);
        auto e = ge.tail<EvalQA>(n);
        auto u = gu.tail<uint8_t>(n);
        const double poison = std::bit_cast<double>(UINT64_C(0x7ff800000000dead));
        std::fill(a + n, a + padded, poison);
        std::fill(b + n, b + padded, poison);
        uint64_t hash = 14695981039346656037ull;
        Sum21 dot, sq;
        double mag = 0, sum = 0;
        float vec = 0;
        auto raw_v = raw.tail<Vec3QA>(n);
        for (size_t i = 0; i < n; ++i) {
            a[i] = std::ldexp(double(int(i * 71 % 113) - 58) / 7, int(i % 7) - 4);
            b[i] = std::ldexp(double(int(i * 23 % 61) - 28) / 11, int(i % 5) - 3);
            dot.product(a[i], b[i]);
            mag += std::abs(a[i] * b[i]);
            sq.product(a[i], a[i]);
            u[i] = uint8_t((i * 173 + 211) & 255);
            hash = (hash ^ u[i]) * 1099511628211ull;
            e[i] = {uint8_t(i % 3 == 1), {}, i % 3 == 1 ? poison : a[i]};
            if (!e[i].tag) sum += e[i].val;
            v[i] = {float(a[i]), float(b[i]), float(i) - 12.5f};
            raw_v[i] = v[i];
            vec += std::fma(-v[i].z, 0.75f, std::fma(-v[i].y, -2.0f, -v[i].x * 0.5f));
        }
        const auto x = GA::region(a, n, 32), y = GA::region(b, n, 32);
        const auto d = checked_call(p.dot, {count, x, y});
        const auto l = checked_call(p.norm, {count, x});
        auto gamma = [n](size_t extra) {
            const double ku = double((n + 15) / 16 + extra) * 0x1p-53;
            return ku / (1 - ku);
        };
        const double root = std::sqrt(sq.hi);
        const double low = root ? (std::fma(-root, root, sq.hi) + sq.lo) / (2 * root) : 0;
        check(std::abs((std::bit_cast<double>(d.xmm0_bits) - dot.hi) - dot.lo) <= gamma(8) * mag &&
                  std::abs((std::bit_cast<double>(l.xmm0_bits) - root) - low) <= gamma(9) * root &&
                  (n || (!d.xmm0_bits && !l.xmm0_bits)),
              std::format("gamma_f64 at N={}", n));
        const auto s = checked_call(p.sum, {count, GA::region(e, n)});
        check(s.xmm0_bits == std::bit_cast<uint64_t>(sum), "Skip NaN must not contaminate sum");
        check(checked_call(p.hash, {count, GA::region(u, n)}).gpr_bits == hash, "FNV-1a modulo 2^64");
        const auto scale =
            checked_call(p.vec, {count, GA::region_mut(v, n), GA::f32(-1), GA::f32(0.5f), GA::f32(-2), GA::f32(0.75f)}, raw_v);
        check(scale.xmm0_bits == std::bit_cast<uint32_t>(vec), "strict Vec3 FMA chain");
        for (size_t i = 0; i < n; ++i) {
            const Vec3QA expected{-float(a[i]), -float(b[i]), -(float(i) - 12.5f)};
            check(!std::memcmp(v + i, &expected, sizeof(expected)) && !std::memcmp(raw_v + i, &expected, sizeof(expected)),
                  "all three Vec3 fields updated exactly");
        }
    }
}

void test_ops21() {
    const uint8_t byte = 42;
    const auto n = GA::u64(1), b = GA::region(&byte, 1);
    auto probe = [&](const char* tx, GA x, const char* ty, GA y, const char* ret, const char* body, uint64_t want) {
        const OpUnit op(scalar_ir(tx, ty, ret, body));
        const auto r = op.call({n, b, x, y});
        const auto got = *ret == 'f' ? r.xmm0_bits : r.gpr_bits;
        check(got == want, std::format("{}: got {:#x}, expected {:#x}", body, got, want));
    };
    probe("f64", GA::f64(-21), "f64", GA::f64(4), "f64", "%q:f64 = fdiv(x, y)\n  %a:f64 = fabs(%q)\n  %r:f64 = fneg(%a)",
          GA::f64(-5.25).raw);
    probe("f32", GA::f32(36), "f32", GA::f32(4), "f32", "%q:f32 = fdiv(x, y)\n  %r:f32 = fsqrt(%q)", GA::f32(3).raw);
    probe("i8", GA::i64(-128), "i8", GA::i64(127), "i8", "%c:bool = cmp.lt(x, y)\n  %r:i8 = select.scalar(%c, x, y)", uint64_t(-128));
    probe("u64", GA::u64(UINT64_MAX), "u64", GA::u64(1), "bool", "%r:bool = cmp.gt(x, y)", 1);
    probe("bool", GA::boolean(false), "f32", GA::f32(9), "f32", "%z:f32 = const.f32(-1.5)\n  %r:f32 = select.scalar(x, y, %z)",
          GA::f32(-1.5f).raw);
    const auto nan = GA::f64(std::numeric_limits<double>::quiet_NaN());
    for (auto op : {"eq", "ne", "lt", "le", "gt", "ge"}) {
        const OpUnit cmp(scalar_ir("f64", "f64", "bool", std::format("%r:bool = cmp.{}(x, y)", op)));
        const std::string_view pred(op);
        check(cmp.call({n, b, nan, GA::f64(0)}).gpr_bits == uint64_t(pred == "ne") &&
                  cmp.call({n, b, GA::f64(-0.), GA::f64(0)}).gpr_bits == uint64_t(pred == "eq" || pred == "le" || pred == "ge"),
              std::format("ordered/unordered cmp.{}", op));
    }
    probe("u8", GA::u64(0x87), "u8", GA::u64(10), "u8", "%r:u8 = bit.shl(x, y)", 0x1c);
    probe("i16", GA::i64(-256), "u8", GA::u64(20), "i16", "%r:i16 = bit.shr(x, y)", 0xff0);
    probe("u16", GA::u64(0x8001), "u8", GA::u64(1), "u16", "%r:u16 = bit.sar(x, 4)", 0xf800);
    probe("u16", GA::u64(0x1234), "u16", GA::u64(255), "u16",
          "%a:u16 = bit.bswap(x)\n  %c:u16 = bit.and(%a, y)\n  %d:u16 = bit.or(%c, 256)\n"
          "  %e:u16 = bit.xor(%d, 2)\n  %r:u16 = bit.not(%e)",
          0xfeef);
    probe("i8", GA::i64(-2), "i8", GA::i64(0), "i8",
          "%a:i8 = bit.popcnt(x)\n  %c:i8 = bit.clz(y)\n  %d:i8 = bit.ctz(y)\n"
          "  %s:i8 = iadd(%a, %c)\n  %r:i8 = iadd(%s, %d)",
          23);
    probe("i8", GA::i64(-2), "u64", GA::u64(1), "u64",
          "%a:i32 = cast.sext<i32>(x)\n  %c:u16 = cast.trunc<u16>(%a)\n  %r:u64 = cast.zext<u64>(%c)", 65534);
    probe("i32", GA::i64(-123), "f64", GA::f64(2), "i64",
          "%a:f64 = cast.i32_to_f64(x)\n  %d:f64 = fdiv(%a, y)\n  %r:i64 = cast.f64_to_i64_trunc(%d)", uint64_t(-61));
    probe("i32", GA::i64(-987), "f32", GA::f32(0), "i32",
          "%a:f32 = cast.i32_to_f32(x)\n  %c:f64 = cast.f32_to_f64(%a)\n"
          "  %d:f32 = cast.f64_to_f32(%c)\n  %r:i32 = cast.f32_to_i32_trunc(%d)",
          uint64_t(-987));
    probe("i64", GA::i64(-1234567890123), "u8", GA::u64(0), "f64", "%r:f64 = cast.i64_to_f64(x)", GA::f64(-1234567890123.).raw);
    probe("u64", GA::u64(0x7ff8000000004321ull), "u64", GA::u64(0), "u64",
          "%a:f64 = bitcast.u64_f64(x)\n  %r:u64 = bitcast.f64_u64(%a)", 0x7ff8000000004321ull);
    probe("u32", GA::u64(0x80000000), "u32", GA::u64(0), "u32", "%a:f32 = bitcast.u32_f32(x)\n  %r:u32 = bitcast.f32_u32(%a)",
          0x80000000);

    const OpUnit simd(op_ir(", x:i32", ", x", "void", R"(  %v:v<8,i32> = splat<8,i32>(x)
  %end:u64 = idx.align_down(N, 8)
  wave.for %i = 0 to %end step 8 {
    proof.terminates(steps = N / 8)
    proof.affine_bounds(%i + 7 < N)
    %a:v<8,i32> = load.vec<8>(B, %i, align=32)
    %m:v<8,i32> = imul(%a, %v)
    %r:v<8,i32> = iadd(%m, %v)
    store.vec<8>(B, %i, %r, align=32)
  }
  wave.return_void)",
                            "region_mut<i32,N>", 32));
    alignas(32) int32_t lanes[]{1, -1, 0, INT32_MIN, INT32_MAX, 23, -300, 99};
    const auto input = std::to_array(lanes);
    simd.call({GA::u64(8), GA::region_mut(lanes, 8, 32), GA::i64(3)});
    for (size_t i = 0; i < input.size(); ++i)
        check(uint32_t(lanes[i]) == uint32_t(input[i]) * 3u + 3u, "i32 vector arithmetic modulo 2^32");

    // Natural f64 alignment lets every inactive lane cross PAGE_NOACCESS.
    const OpUnit masked(op_ir("", "", "void", R"(  %end:u64 = idx.align_down(N, 4)
  wave.for %i = 0 to %end step 4 {
    proof.terminates(steps = N / 4)
    proof.affine_bounds(%i + 3 < N)
    %x:v<4,f64> = load.vec<4>(B, %i, align=8)
    %v:v<4,f64> = fneg(%x)
    store.vec<4>(B, %i, %v, align=8)
  }
  %io:v<4,u64> = iota<4>()
  %rem:u64 = idx.rem(N, 4)
  %mask:mask<4> = mask.lt_u64(%io, %rem)
  proof.affine_bounds(masked(%mask, %end + lane) < N)
  %tail:v<4,f64> = load.masked<4>(B, %end, %mask)
  %neg:v<4,f64> = fneg(%tail)
  store.masked<4>(B, %end, %mask, %neg)
  wave.return_void)",
                              "region_mut<f64,N>", 8));
    Guarded doubles(128);
    for (size_t len = 0; len < 16; ++len) {
        auto values = doubles.tail<double>(len);
        for (size_t i = 0; i < len; ++i) values[i] = double(i);
        masked.call({GA::u64(len), GA::region_mut(values, len, 8)});
        for (size_t i = 0; i < len; ++i)
            check(std::bit_cast<uint64_t>(values[i]) == GA::f64(-double(i)).raw, "masked qword load/store, including -0");
    }

    const OpUnit store(op_ir(", x:f64", ", x", "void", R"(  wave.for %i = 0 to N step 1 {
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    enum.store(B, %i, Value, x)
  }
  wave.return_void)",
                             "region_mut<Entry,N>", 8, R"(@type enum Entry {
  tag_type u8
  variant Value(v:f64) @tag(37)
  variant Empty @tag(0)
  layout tag_offset=0 payload_offset=8 size=16 align=8
}
)"));
    Guarded page(48);
    auto out = page.tail<EvalQA>(3);
    std::memset(out, 0xcc, 48);
    store.call({GA::u64(3), GA::region_mut(out, 3), GA::f64(2.25)});
    for (int i = 0; i < 3; ++i)
        check(out[i].tag == 37 && out[i].val == 2.25 && std::ranges::all_of(out[i].pad, [](auto v) { return v == 0xcc; }),
              "enum.store tag, padding and payload");
}

// 19. Compare independent projections and exercise the actual CLI in a private directory.
void test_projection21(const Phase21& p) {
    const TempCache dir;
    for (auto w : p.all()) {
        const auto& ir = w->input.ir;
        std::ofstream(dir.path / "unit.jots", std::ios::binary) << w->input.source;
        for (auto arch : {ProjectArch::X86_64, ProjectArch::Both}) {
            const bool both = arch == ProjectArch::Both;
            const auto r = require(project_unit(ir, {arch}));
            const auto repeat = require(project_unit(ir, {arch}));
            check(r.types_ok && r.ir_verdict == "VERIFIED" && r.merkle_root == w->input.root && r.arches.size() == (both ? 2u : 1u) &&
                      !r.cross.empty() == both,
                  "typed projection metadata");
            const auto& v = r.arches.front();
            check(v.arch == "x86_64" && v.available && v.tcb_verified && v.hybrid_verdict == "VERIFIED" &&
                      v.hybrid_tiers.size() == 3 && !v.spills && v.provenance.size() == w->entry.cert.listing.size() && v.peak_gpr &&
                      !v.live.empty() && v.ports.ii_cycles > 0 && !v.ports.rows.empty(),
                  r.unit);
            for (const auto& l : v.live)
                check(l.uses && l.first_pc <= l.last_pc && l.last_pc < v.code_bytes && !l.bar.empty(), "typed live range");
            if (both) {
                const auto& arm = r.arches.back();
                check(arm.arch == "arm64" && arm.available && arm.tcb_verified && arm.tcb_diagnostics.empty() && arm.unavailable_reason.empty() &&
                          arm.lowering.contains("wave_ssa.generic") && arm.provenance.size() == arm.inst_count && !arm.live.empty() &&
                          !arm.ports.rows.empty() && arm.emulator.starts_with("PASS"),
                      "Phase 2.5 live ARM64 evidence");
            }
            for (auto fmt : {ProjectFormat::Text, ProjectFormat::Markdown, ProjectFormat::Json}) {
                const auto s = render_projection(r, fmt);
                check(s == render_projection(repeat, fmt) && s.contains(r.unit) && s.contains(r.merkle_root) &&
                          (!both || s.contains(r.arches.back().cert_digest.substr(0, 16))),
                      "deterministic typed projection");
                if (w == &p.vec)
                    check(s.contains("struct alignas(4) Vec3") && s.contains("static_assert(offsetof(Vec3, x) == 0") &&
                              s.contains("offsetof(Vec3, y) == 4") && s.contains("offsetof(Vec3, z) == 8"),
                          "Vec3 C++ layout");
                if (w == &p.sum)
                    check(s.contains("struct alignas(8) EvalItem") && s.contains("enum class Tag :") &&
                              s.contains("Ok = 0, Skip = 1") && s.contains("static_assert(offsetof(EvalItem, tag) == 0") &&
                              s.contains("offsetof(EvalItem, payload) == 8"),
                          "EvalItem C++ layout");
                if (fmt == ProjectFormat::Json) {
                    check(ProjectionJson{s}.valid() && s.contains("\"live_ranges\"") && s.contains("\"ports\""), "Phase 2.1 JSON");
                    const auto [rc, json] = review_cli_json(dir.path, both ? L"jot.exe view unit.jots --arch both --format json"
                                                                           : L"jot.exe view unit.jots --arch x86_64 --format json");
                    check(!rc && ProjectionJson{json}.valid() && json.contains(r.merkle_root) && !json.contains("no arm64.") &&
                              (!both || json.contains(r.arches.back().cert_digest)),
                          "jot view JSON CLI");
                } else
                    check(s.contains("```cpp") == (fmt == ProjectFormat::Markdown), "Markdown code fence");
            }
        }
    }
}

// A malformed referenced type must produce a diagnostic, even when its parent
// consults the layout before the referenced declaration has been checked.
JOT_NOINLINE bool rejects_zero_alignment(const UnitIR& ir) {
    const auto result = parse_and_verify_types(ir);
    return !result.ok && std::ranges::any_of(result.diagnostics, [](const auto& d) { return d.code == "ir.type_align"; });
}

#ifndef _WIN32
// Linux: an integer divide by zero raises SIGFPE; the handler unwinds to the sigsetjmp point (the
// interrupted frames' destructors are skipped -- only reachable while the reproduced bug is present).
sigjmp_buf g_fpe_jump;
void on_sigfpe(int) { siglongjmp(g_fpe_jump, 1); }
JOT_NOINLINE bool rejects_zero_alignment_trapped(const UnitIR& ir) {
    if (sigsetjmp(g_fpe_jump, 1) != 0) return false;
    return rejects_zero_alignment(ir);
}
bool safe_layout_rejection(const UnitIR& ir) {
    struct sigaction sa{}, old{};
    sa.sa_handler = on_sigfpe;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGFPE, &sa, &old) != 0) return false;
    const bool ok = rejects_zero_alignment_trapped(ir);
    sigaction(SIGFPE, &old, nullptr);
    return ok;
}
#else
bool safe_layout_rejection(const UnitIR& ir) {
    __try {
        return rejects_zero_alignment(ir);
    } __except (GetExceptionCode() == EXCEPTION_INT_DIVIDE_BY_ZERO ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
}
#endif

template <class Expect>
void review_phase21(const Phase21& p, std::string_view bench, Expect expect) {
    const auto& dot = p.dot.input;
    const auto& norm = p.norm.input;
    const auto& sum = p.sum.input;
    const auto& hash = p.hash.input;
    const auto& vec = p.vec.input;
    const std::string bad_type = "@type struct Bad {\n  field x:u8 @offset(0)\n  layout size=1 align=0\n}\n";
    expect(safe_layout_rejection(
               with_types(hash, bad_type + "@type struct Outer {\n  field b:Bad @offset(0)\n  layout size=1 align=1\n}\n")),
           "src/jot_types.hpp:559  nested align=0 causes integer divide by zero in struct field verification");
    expect(safe_layout_rejection(with_types(hash, bad_type + "@type enum Outer {\n  tag_type u8\n  variant A(b:Bad) @tag(0)\n  layout "
                                                             "tag_offset=0 payload_offset=1 size=2 align=1\n}\n")),
           "src/jot_types.hpp:608  enum payload align_up divides by zero on an invalid nested layout");

    const auto scalar = op_ir("", "", "f32", R"(  %z:f32 = const.f32(0.0)
  wave.for %i = 0 to N step 1 iter(%a = %z) -> (%s) {
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    %x:f32 = load.scalar<f32>(B, %i)
    %r:f32 = fadd(%a, %x)
    wave.yield(%r)
  }
  wave.return(%s))",
                              "region<f32,N>", 4);
    expect(verify_ir(scalar).ok && compile_unit(scalar).has_value(),
           "src/jot_tcb.hpp:641  scalar-only f32 reads are rejected at natural alignment 4");

    // Only canonical, unmodified examples enter RX. Use safe backing arrays even
    // when deliberately understating their lengths or changing the contract.
    const auto c = verify_ir(dot.ir).contract;
    alignas(32) double a[8]{1}, b[8]{2};
    const GA args[]{GA::u64(1), GA::region(a, 1), GA::region(b, 1)};
    auto forged = c;
    forged.params[1].len_expr = "0";
    auto short_args = std::to_array(args);
    short_args[1].count = 0;
    expect(!ffi_call_wave_generic(p.dot.unit, forged, short_args),
           "src/jot_runtime_win64.hpp:1338  copied IR hash authenticates a modified length expression, bypassing count checks");
    forged = c;
    forged.disjoint_pairs.clear();
    const GA alias[]{args[0], args[1], args[1]};
    expect(!ffi_call_wave_generic(p.dot.unit, forged, alias),
           "src/jot_runtime_win64.hpp:1416  disjoint_pairs can be erased without invalidating the gate binding");
    {
        MxcsrGuard restore;
        _mm_setcsr(0x3f80); // round toward -infinity, all exceptions masked
        const auto rounded = ffi_call_wave_generic(p.dot.unit, c, args);
        expect(!rounded, "src/jot_runtime_win64.hpp:1429  gamma_f64 uses nearest rounding but the gate accepts directed rounding");
        _mm_setcsr(0x1f00); // unmask invalid operation, exact finite inputs only
        const auto traps = ffi_call_wave_generic(p.dot.unit, c, args);
        expect(!traps, "src/jot_runtime_win64.hpp:1429  generic FP entry accepts unmasked SIMD exceptions");
    }
    // Finite powers of two. The exact norm is representable even when the
    // intermediate square is not. No tolerance calculation can itself overflow.
    const auto cn = verify_ir(norm.ir).contract;
    for (double value : {0x1p-600, 0x1p600}) {
        a[0] = value;
        const auto r = ffi_call_wave_generic(p.norm.unit, cn, std::span(args).first(2));
        expect(!r || std::abs(std::bit_cast<double>(r->xmm0_bits) / value - 1) <= 10 * 0x1p-53 / (1 - 10 * 0x1p-53),
               value < 1 ? "examples/norm_l2_f64.jots:8  input 2^-600 squares to zero despite the verified relative bound"
                         : "examples/norm_l2_f64.jots:8  input 2^600 produces infinity for a finite representable norm");
    }
    a[0] = 0x1p-537;
    b[0] = 0x1.8p-537; // exact product 1.5 * DBL_TRUE_MIN, nearest representable product is 2 * DBL_TRUE_MIN
    const auto tiny = ffi_call_wave_generic(p.dot.unit, c, args);
    expect(!tiny || std::abs(std::ldexp(std::bit_cast<double>(tiny->xmm0_bits), 1074) - 1.5) <= 1.5 * 9 * 0x1p-53 / (1 - 9 * 0x1p-53),
           "examples/dot_f64.jots:10  subnormal product has 1/3 relative error with FTZ/DAZ off");
    a[0] = a[1] = 0x1p600;
    b[0] = 0x1p600;
    b[1] = -b[0];
    const GA cancel[]{GA::u64(2), GA::region(a, 2), GA::region(b, 2)};
    const auto large = ffi_call_wave_generic(p.dot.unit, c, cancel);
    expect(!large || std::isfinite(std::bit_cast<double>(large->xmm0_bits)),
           "examples/dot_f64.jots:10  finite cancelling products overflow before reduction and return NaN");

    // Original, type-correct SSA programs, with no instruction-stream edits.
    // Both cursor candidates below point into the same live two-element array.
    const OpUnit cursor(op_ir("", "", "u32", R"(  %end:u64 = idx.rem(N, 1)
  wave.for %i = 1 to %end step 1 {
    proof.terminates(steps = %end)
    proof.affine_bounds(%i < N)
    %unused:u32 = struct.load_field(B, %i, y)
  }
  proof.affine_bounds(%end < N + 1)
  %r:u32 = struct.load_field(B, %end, y)
  wave.return(%r))",
                              "region<Pair,N+1>", 4, nested_types));
    const std::array<int32_t, 2> pairs[]{{1, 2}, {3, 4}};
    expect(cursor.call({GA::u64(1), GA::region(pairs, 2)}).gpr_bits == 2,
           "src/jot_wave_compiler.hpp:2841  zero-trip loop reuses its lower-bound cursor for a smaller upper-bound index");
    const OpUnit swap(op_ir("", "", "i16", R"(  %x:i16 = const.i16(-7)
  %y:i16 = const.i16(11)
  wave.for %i = 0 to N step 1 iter(%a = %x, %b = %y) -> (%ra, %rb) {
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    wave.yield(%b, %a)
  }
  wave.return(%rb))"));
    const uint8_t bytes[]{0, 1};
    expect(swap.call({GA::u64(1), GA::region(bytes, 1)}).gpr_bits == uint64_t(-7) &&
               swap.call({GA::u64(2), GA::region(bytes, 2)}).gpr_bits == 11,
           "src/jot_wave_compiler.hpp:2796  sequential latch copies corrupt a simultaneous swap of two i16 accumulators");
    const OpUnit boolean(op_ir("", "", "bool", R"(  %z:bool = const.bool(false)
  wave.for %i = 0 to N step 1 iter(%a = %z) -> (%r) {
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    %b:bool = load.scalar<bool>(B, %i)
    wave.yield(%b)
  }
  wave.return(%r))",
                               "region<bool,N>"));
    const uint8_t invalid_bool = 2;
    const GA bool_args[]{GA::u64(1), GA::region(&invalid_bool, 1)};
    const auto boolean_result = ffi_call_wave_generic(boolean.unit, boolean.contract, bool_args);
    expect(!boolean_result || boolean_result->gpr_bits <= 1,
           "src/jot_wave_compiler.hpp:2203  a byte other than 0/1 in a bool region escapes as a noncanonical bool result");

    // Freshly bind every IR and instruction mutation to its own certificate.
    // These streams are consumed only by static verifiers, never by the loader.
    auto ir_rejected = [](const Example& e, std::string_view from, std::string_view to) {
        const auto ir = mutate(e, from, to);
        const auto k = compile_unit(ir);
        if (!k) return true;
        return !verify_hybrid(ir, k->code, recertify(ir, k->code)).verified;
    };
    expect(ir_rejected(dot, "gamma_f64", "gamma_f32"), "src/jot_hybrid_verify.hpp:2757  wrong gamma precision");
    expect(ir_rejected(dot, "ceil_div(N, 16) + 8", "1"), "src/jot_hybrid_verify.hpp:2780  impossibly tight f64 depth");
    expect(ir_rejected(dot, "ceil_div(N, 16) + 8", "ceil_div(N, 16) + 9007199254740992"),
           "src/jot_hybrid_verify.hpp:2918  gamma_f64 depth >= 2^53 violates the positive-denominator requirement even at N=0");
    expect(ir_rejected(dot, "ceil_div(N, 16) + 8", "ceil_div(N, 16) + W"),
           "src/jot_hybrid_verify.hpp:2775  gamma treats W=4 as 8 and accepts an insufficient depth budget");
    expect(ir_rejected(dot, "real(A[i]) * real(B[i])", "real(A[i]) * real(A[i])"),
           "src/jot_hybrid_verify.hpp:2744  verified dot code against a sum-of-squares postcondition");
    expect(ir_rejected(norm, "ffma(%a, %a, %acc)", "ffma(%a, %zv, %acc)"),
           "src/jot_hybrid_verify.hpp:2036  norm still verifies when its main-loop summands are all zero");
    expect(ir_rejected(norm, "wave.return(%r)", "wave.return(%s)"), "src/jot_hybrid_verify.hpp:2064  norm missing sqrt");
    expect(ir_rejected(dot, "idx.rem(N, 4)", "idx.rem(N, 8)"), "src/jot_hybrid_verify.hpp:3483  oversized qword tail");
    expect(ir_rejected(vec, "struct.load_field(V, %i, x)", "struct.load_field(V, %i + 1, x)"),
           "src/jot_hybrid_verify.hpp:3509  struct index past end");
    expect(ir_rejected(sum, "enum.payload(E, %i, Ok, val)", "enum.payload(E, %i + 1, Ok, val)"),
           "src/jot_hybrid_verify.hpp:3509  enum payload past end");
    expect(ir_rejected(hash, "bit.xor(%h, %bz)", "bit.or(%h, %bz)"), "src/jot_hybrid_verify.hpp:2503  FNV xor replaced by or");
    expect(ir_rejected(sum, "cmp.eq(%t, 0)", "cmp.eq(%t, 1)"), "src/jot_hybrid_verify.hpp:2503  inverted tag predicate");
    const auto shadow = with_types(sum, "@type enum Other {\n  tag_type u8\n  variant Ok @tag(0)\n"
                                        "  layout tag_offset=0 payload_offset=1 size=1 align=1\n}\n");
    const Example shadowed{format_jots(shadow), shadow, generic_abi, {}};
    expect(ir_rejected(shadowed, "Ok(val:f64) @tag(0)", "Ok(val:f64) @tag(2)"),
           "src/jot_hybrid_verify.hpp:2402  unrelated enum shadows EvalItem::Ok and verifies a stale tag comparison");
    expect(ir_rejected(hash, "result == fold_seq", "result == 0 and result == fold_seq"),
           "src/jot_hybrid_verify.hpp:2442  a contradictory ensures prefix silently disables the fold proof");
    expect(ir_rejected(dot, "gamma_f64(", "0 * gamma_f64("),
           "src/jot_hybrid_verify.hpp:1783  gamma token search accepts an error budget multiplied by zero");

    auto rejected = [](const WaveUnit& w, Bytes from, size_t at, uint8_t to) {
        const auto code = replace_instruction(w.entry, from, at, to);
        return !verify_hybrid(w.input.ir, code, recertify(w.input.ir, code)).verified;
    };
    expect(rejected(p.norm, {0xc5, 0xfb, 0x51, 0xc0}, 2, 0x58),
           "src/jot_hybrid_verify.hpp:2064  replacing vsqrtsd with vaddsd still verifies the norm");
    expect(rejected(p.dot, {0xc4, 0xe2, 0xf5, 0xb8, 0xc2}, 4, 0xc1),
           "src/jot_hybrid_verify.hpp:2744  tail FMA uses A twice while the IR specifies A*B");
    const auto cmp_self = replace_instruction(p.dot.entry, {0xc4, 0xe2, 0x6d, 0x37, 0xd1}, 4, 0xd2);
    expect(
        !verify_tier2_smt(dot.ir, cmp_self, recertify(dot.ir, cmp_self)).pass,
        "src/jot_hybrid_verify.hpp:3925  Tier 2 proves an ideal mask without checking actual compare operands (Tier 3 catches this)");

    expect(rejected(p.dot, {0xc4, 0xe2, 0x6d, 0x37, 0xd1}, 4, 0xd2),
           "src/jot_hybrid_verify.hpp:3925  qword mask compares remainder to itself");
    expect(rejected(p.dot, {0xc5, 0xf9, 0xc6, 0xc8, 0x01}, 4, 0),
           "src/jot_hybrid_verify.hpp:4053  duplicated low lane in horizontal f64 reduction");
    expect(rejected(p.sum, {0x41, 0x0f, 0x94, 0xc0}, 2, 0x95),
           "src/jot_hybrid_verify.hpp:2503  inverted machine tag test includes Skip payloads");
    expect(rejected(p.hash, {0x4c, 0x31, 0xd0}, 1, 0x09),
           "src/jot_hybrid_verify.hpp:2503  FNV machine xor replaced by or without invalidating the fold proof");
    expect(rejected(p.vec, {0xc5, 0xfa, 0x11, 0x5a, 0x04}, 3, 0x52),
           "src/jot_hybrid_verify.hpp:2557  Vec3 store writes scaled x into y despite full byte coverage");
    expect(rejected(p.sum, {0xc5, 0xfb, 0x10, 0x4a, 0x08}, 4, 0x09),
           "src/jot_hybrid_verify.hpp:3544  shifted payload load crosses the element boundary");

    const auto typed = parse_and_verify_types(with_types(hash, nested_types));
    const auto cpp = proj_detail::project_types(typed.registry);
    expect(cpp.find("struct alignas(4) Pair") < cpp.find("struct alignas(8) Choice") &&
               cpp.find("struct alignas(8) Choice") < cpp.find("struct alignas(8) Packet"),
           "src/jot_projector.hpp:226  nested by-value members appear before their definitions");
    const auto padded =
        parse_and_verify_types(with_types(hash, "@type enum Padded {\n  tag_type u8\n  variant A(x:u32, y:u8) @tag(0)\n"
                                                "  layout tag_offset=0 payload_offset=4 size=16 align=4\n}\n"));
    check(padded.ok, "padded enum fixture");
    const auto padded_cpp = proj_detail::project_types(padded.registry);
    expect(
        !padded_cpp.contains("_pad1[7]"),
        "src/jot_projector.hpp:277  5-byte payload occupies 8 bytes as C++, trailing padding makes sizeof(Padded) 20 instead of 16");
    expect(proj_detail::render_wave_op("bit.not(x)", "bool", {}) != "~x",
           "src/jot_projector.hpp:327  bit.not(bool) renders as integer complement, true for both inputs");
    expect(proj_detail::render_wave_op("bit.shr(x, 1)", "i8", {}) != proj_detail::render_wave_op("bit.sar(x, 1)", "i8", {}),
           "src/jot_projector.hpp:313  logical and arithmetic right shifts project identically on negative integers");
    const auto projection = require(project_unit(sum.ir, {ProjectArch::X86_64}));
    const auto& arch = projection.arches.front();
    const auto u0 = std::ranges::find(arch.live, "ymm0", &LiveRange::reg);
    const auto instructions = std::ranges::count_if(
        arch.provenance, [](const auto& row) { return row.disasm.contains("xmm0") || row.disasm.contains("ymm0"); });
    expect(u0 != arch.live.end() && u0->uses == size_t(instructions),
           "src/jot_projector.hpp:796  reserved vmovsd memory vvvv counted as three phantom ymm0 uses in result_sum_enum");
    expect(proj_detail::render_wave_op("cast.zext<u64>(x)", "u64", {}) != proj_detail::render_wave_op("cast.sext<u64>(x)", "u64", {}),
           "src/jot_projector.hpp:336  signed and zero extension render identically for negative narrow integers");

    const Bytes bc{0xc4, 0xe2, 0x7d, 0x59, 0x02, 0xc5, 0xf8, 0x77, 0xc3};
    const auto cert = verify_machine_code(bc);
    const auto ops = hv::recover_operands(bc, cert.listing);
    check(cert.verified && ops && !ops->empty(), "broadcast operand recovery");
    expect(proj_detail::x86_mem_width(ops->front()) == 8,
           "src/jot_projector.hpp:684  vpbroadcastq m64 is counted as 32 bytes in the port model");

    const auto begin = bench.find("\"phase2_1\":{");
    const auto end = bench.find("\"multicore\":", begin);
    const auto phase = begin < end ? bench.substr(begin, end - begin) : std::string_view{};
    expect(phase.contains("\"hybrid_schema\":\"JOT-HYBRID/8 ") && phase.contains("\"benchmarks\":[") &&
               phase.contains("\"gate_n0_ns\":") && phase.contains("\"passed\":true") && !phase.contains("\"passed\":false") &&
               phase.contains("\"failed\":0,\"baselines\""),
           "src/jot_main.cpp:3324  missing or unsuccessful Phase 2.1 benchmark section");
    for (auto w : p.all()) {
        const auto& name = w->entry.unit_name;
        expect(phase.contains(std::format("\"key\":\"{}\"", name)) && phase.contains(to_hex(w->entry.ir_root)) &&
                   phase.contains(std::format("\"unit\":\"{}\"", name)),
               "src/jot_main.cpp:2597  missing typed unit or benchmark row");
    }
}

template<class Expect>
void review_cli(const AotFixture& a, std::string_view bench, Expect expect) {
    const TempCache temp;
    // Same AOT bytes, but the fenced-return postcondition is absent.
    const auto weak = mutate(a.input, "  ensures fenced(writes(Y)) before return\n", "");
    std::ofstream(temp.path / "weak.jots", std::ios::binary) << format_jots(weak);
    const auto [status, view] = review_cli_json(temp.path, L"jot.exe view weak.jots --arch x86_64 --format json");
    check(ProjectionJson{view}.valid(), "CLI review JSON");
    expect(status != 0 && view.contains("REJECTED"), "src/jot_main.cpp:727  view exits successfully with a rejected hybrid proof");

    expect(ProjectionJson{bench}.valid() && bench.contains("\"aot_nt\":{") && bench.contains("\"uses_nt_stores\":true") &&
           bench.contains("\"arm64_cross_isa\":{") && bench.contains("\"units\":6,\"verified\":6") &&
           bench.contains("\"multicore\":{") && bench.contains("\"spmv_mt\":{") && bench.contains("\"gemm_mt\":["),
           "src/jot_main.cpp:2708  bench JSON must contain all Phase 2 sections and six validated NEON units");
    const auto begin = bench.find("\"gemm_mt\":[");
    const auto end = bench.find("\"spmv_mt\":", begin);
    const auto rows = begin < end ? std::string_view(bench).substr(begin, end - begin) : std::string_view{};
    expect(rows.contains("efficiency"), "src/jot_main.cpp:2418  gemm_mt reports speedup but omits scaling efficiency");
}

// Phase 2.2. Keep malformed instruction streams on the verifier side of the RX gate.
struct Phase22 {
    WaveUnit search{"binary_search_u64.jots", generic_abi, "64dec7b7f141aed27100cc3487a200609643e704a47cd527805065028a347458"};
    WaveUnit eval{"eval_bytecode_switch.jots", generic_abi, "4cdd69c3ccc851a527324fd960b1441116d4700e8233b2fc06da6180a13faffc"};
    WaveUnit spill{"multi_acc_spill_f64.jots", generic_abi, "b4998fbd189aedda86c28af4f6c74cdc180d436bffa287f6de731dc6991d9dbc"};
    WaveUnit module{"modular_hash_pipeline.jots", generic_abi, "c684f8da1dd42714709cec210b4334bd5fbe3c578c8a95c625dfc2c2702b72eb"};
    auto all() const { return std::array{&search, &eval, &spill, &module}; }
};

Bytes guard22(bool sign, bool wide) {
    CodeBuffer b;
    Asm a(b);
    const auto skip = b.new_label();
    if (sign) a.idiv_guarded(x64::R10, x64::R11, wide, skip);
    else a.div_guarded(x64::R10, wide, skip);
    b.bind(skip);
    a.ret();
    b.finalize();
    return b.bytes;
}

void test_guards22() {
    for (bool sign : {false, true}) for (bool wide : {false, true}) {
        const auto code = guard22(sign, wide);
        const auto c = verify_machine_code(code);
        check(c.verified && c.listing.size() == (sign ? 10u : 5u), "guarded division decode");
        const auto& div = c.listing[c.listing.size() - 2];
        check(div.mnemonic == (sign ? "idiv" : "div") && code[div.offset] == (wide ? 0x49 : 0x41) &&
                  code[div.offset + 1] == 0xf7 && code[div.offset + 2] == (sign ? 0xfa : 0xf2), "F7 /6 or /7 width");
        auto reject = [](const Bytes& b) {
            const auto v = verify_machine_code(b);
            check(!v.verified && reports(v, "hazard.div_trap"), "malformed division guard");
        };
        for (size_t i = 1; i + 1 < c.listing.size(); ++i) {
            Bytes b{0xeb, uint8_t(c.listing[i].offset)};
            b.insert(b.end(), code.begin(), code.end());
            reject(b);
        }
        for (size_t pos : {size_t(0), size_t(c.listing[1].offset + 1), size_t(div.offset)}) {
            auto b = code;
            b[pos] ^= pos == 0 || pos == div.offset ? 8 : 1;
            reject(b);
        }
        auto b = code;
        if (sign) b[c.listing[5].offset - 1] ^= 1; // wrong INT_MIN
        else b[div.offset - 1] ^= 1;              // xor edx, ecx
        reject(b);
    }
}

// Two pushes in distinct callers and two return addresses. No compiler metadata
// participates in the oracle for the exact transitive bound of 32 bytes.
struct Graph22 {
    Bytes code{0x53, 0xe8, 58, 0, 0, 0, 0x5b, 0xc3};
    std::vector<FunctionSpan> spans{{"entry", 0, 8, true, true}, {"outer", 64, 8, true, true}, {"inner", 128, 2, true, true}};
    X64Policy policy;
    Graph22() {
        code.resize(64, 0x90);
        code.insert(code.end(), {0x53, 0xe8, 58, 0, 0, 0, 0x5b, 0xc3});
        code.resize(128, 0x90);
        code.insert(code.end(), {0x90, 0xc3});
        policy.call_graph = true;
        policy.max_depth = 2;
        policy.max_stack_bytes = 32;
        policy.fn_stack_bounds = {UINT32_MAX, 16, 0};
    }
    VerificationCertificate cert() const { return verify_x64(code, {}, policy, spans); }
};

void test_graph22() {
    const Graph22 good;
    const auto c = good.cert();
    check(c.verified && c.call_graph_depth == 2 && c.call_graph_max_stack == 32, "exact call graph");
    auto reject = [&](auto edit, const char* why) {
        auto g = good;
        edit(g);
        const auto v = g.cert();
        check(!v.verified && reports(v, why), why);
    };
    reject([](Graph22& g) { g.policy.max_depth--; }, "abi.call_depth_exceeded");
    reject([](Graph22& g) { g.policy.max_stack_bytes--; }, "abi.stack_bound_exceeded");
    reject([](Graph22& g) { g.policy.fn_stack_bounds[1]--; }, "abi.fn_stack_bound_exceeded");
    reject([](Graph22& g) { g.code[1] = 0xe9; }, "cfi.branch_out_of_bounds");
    reject([](Graph22& g) { ++g.code[2]; }, "cfi.call_target");
    reject([](Graph22& g) { g.code[8] = 0xcc; }, "cfi.gap_bytes");
    reject([](Graph22& g) { g.code[0] = g.code[6] = 0x90; }, "abi.call_misaligned");
    reject([](Graph22& g) { g.spans[0].size = 65; }, "cfi.span_layout");
    reject([](Graph22& g) {
        g.code.resize(128);
        g.code.insert(g.code.end(), {0x53, 0xe8, 0xba, 0xff, 0xff, 0xff, 0x5b, 0xc3});
        g.spans[2].size = 8;
    }, "cfi.call_cycle");
    check(reports(verify_machine_code(Bytes{0xe8, 0, 0, 0, 0, 0xc3}), "abi.call"), "undeclared direct call");
}

void test_contracts22(const Phase22& p) {
    test_guards22();
    test_graph22();
    const auto& m = p.module.input;
    const auto ct = verify_ir(m.ir).contract;
    check(ct.module_name == "modular_hash" && ct.fns.size() == 2 && ct.fns[0].name == "mix_u64" &&
              ct.fns[0].stack_bound == 64 && ct.fns[1].stack_bound == 128 && ct.fns[1].params.front().is_region &&
              ct.has_spill_frame && ct.spill_auto && ct.spill_max_scratch == 256 && ct.has_call_graph &&
              ct.call_max_depth == 2 && ct.call_max_stack_bytes == 512, "module contract");
    for (const auto& [from, to] : std::initializer_list<std::pair<const char*, const char*>>{
             {"@module modular_hash\n", ""}, {"@fn mix_u64", "@fn Mix"}, {"@fn mix_u64", "@fn score_packet"},
             {"x:u64, k:u64", "x:u64, x:u64"}, {"x:u64, k:u64", "x:u64, k:u64, a:u64, b:u64, c:u64"},
             {"  proof.stack_bound(64)\n", ""}, {"stack_bound(64)", "stack_bound(16385)"},
             {"max_depth=2", "max_depth=0"}, {"max_stack_bytes=512", "max_stack_bytes=16385"},
             {"acyclic=true", "acyclic=false"}, {"max_scratch=256", "max_scratch=7"}, {"max_scratch=256", "max_scratch=4104"}})
        check(!verify_ir(mutate(m, from, to)).ok, to);
    for (int k : {0, 8, 4096})
        check(verify_ir(mutate(m, "max_scratch=256", std::format("max_scratch={}", k))).ok, "legal scratch size");
    const auto& e = p.module.entry;
    check(reports(certify_unit(mutate(m, "stack_bound(128)", "stack_bound(0)"), e.code), "abi.fn_stack_bound_exceeded"),
          "helper transitive bound");
    check(reports(certify_unit(mutate(p.spill.input, "max_scratch=256", "max_scratch=0"), p.spill.entry.code),
                  "abi.spill_scratch_exceeded"), "auto scratch exhaustion");
    check(kCertSchema == "JOT-CERT/6" && kProofCacheSchema == "JOT-CACHE/6" && e.cert.fn_count == 3 &&
              e.cert.fn_spans.size() == 3 && e.cert.call_graph_depth == 2, "Phase 2.2 schemas");
    auto tamper = [&](auto change) {
        auto bad = e;
        change(bad.cert);
        check(!certificate_intact(bad.cert) && !ExecutableUnit::load(bad.code, bad.cert, generic_abi, 8), "digest-bound loader");
        const TempCache tmp;
        ProofCache cache(tmp.path);
        check(!cache.put(bad), "cache rejects altered certificate");
    };
    tamper([](auto& c) { c.uses_call_graph = false; });
    tamper([](auto& c) { ++c.fn_count; });
    tamper([](auto& c) { ++c.call_graph_depth; });
    tamper([](auto& c) { ++c.call_graph_max_stack; });
    tamper([](auto& c) { ++c.fn_spans.back().offset; });
    tamper([](auto& c) { c.fn_spans[1].name += "x"; });
    tamper([](auto& c) { c.fn_spans[1].max_scratch += 8; });
    tamper([](auto& c) { c.fn_spans[1].spill_auto = false; });
    const TempCache tmp;
    {
        ProofCache cache(tmp.path);
        for (auto w : p.all()) {
            test_codec(w->input);
            check(bool(cache.put(w->entry)), "cache insert");
        }
    }
    ProofCache cache(tmp.path);
    for (auto w : p.all()) {
        const auto& original = w->entry;
        const auto hit = cache.get(original.key, original.ir_root);
        check(hit && hit->code == original.code && hit->cert.fn_spans == original.cert.fn_spans &&
                  hit->cert.cert_digest == original.cert.cert_digest && certificate_intact(hit->cert) && hit->hybrid.verified,
              "persistent /5 cache re-verification");
    }
    auto stale = cache.get(e.key, e.ir_root).value();
    stale.cert.call_graph_max_stack++;
    check(cache_detail::write_atomic(cache.blob_path(e.key), cache_detail::encode_blob(stale)) &&
              !cache.get(e.key, e.ir_root) && cache.put(e), "stale stack value with a valid blob checksum");
    check(!cache.get(e.key, p.spill.entry.ir_root), "module key with spill IR");
}

struct ByteOp22 { uint32_t op, pad; int64_t arg; };
struct Packet22 { uint32_t id, len; uint64_t payload; };
static_assert(sizeof(ByteOp22) == 16 && sizeof(Packet22) == 16);

uint64_t eval22(uint64_t acc, ByteOp22 op) {
    const auto x = std::bit_cast<int64_t>(acc);
    const auto y = op.arg;
    const bool trap = !y || (x == INT64_MIN && y == -1);
    switch (op.op) {
        case 0: return acc + uint64_t(y);
        case 1: return acc - uint64_t(y);
        case 2: return acc * uint64_t(y);
        case 3: return trap ? acc : uint64_t(x / y);
        case 4: return trap ? 0 : uint64_t(x % y);
        default: return acc ^ uint64_t(y);
    }
}

void test_native22(const Phase22& p) {
    Guarded keys(4096), ops(4096), packets(4096), gx(4096), gy(4096), gz(4096), gw(4096), out(4096);
    for (auto w : p.all()) {
        MEMORY_BASIC_INFORMATION info{};
        check(VirtualQuery(w->unit.address(), &info, sizeof(info)) == sizeof(info) && info.Protect == PAGE_EXECUTE_READ &&
                  w->unit.uses_spill_frame() == w->entry.cert.uses_spill_frame && w->unit.fn_count() == w->entry.cert.fn_count,
              "RX mapping and frame facts");
    }
    const uint64_t seed = 0xfedcba9876543210ull;
    auto mix = [](uint64_t x, uint64_t k) {
        const auto product = (x ^ k) * 11400714819323198485ull;
        return product ^ (product >> 29);
    };
    for (size_t n : {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 63, 64, 65, 255}) {
        auto a = keys.tail<uint64_t>(n);
        auto b = ops.tail<ByteOp22>(n);
        auto pk = packets.tail<Packet22>(n);
        uint64_t hash = 0, acc = seed;
        for (size_t i = 0; i < n; ++i) {
            a[i] = i + 1 == n ? UINT64_MAX : 2 * (i / 3);
            b[i] = {uint32_t(i % 6), 0xdeadbeef, int64_t(i % 13) - 6};
            acc = eval22(acc, b[i]);
            pk[i] = {uint32_t(seed + i), uint32_t(0x80000000u + i * 3), seed * (i + 17)};
            hash ^= mix(mix(pk[i].payload, seed), pk[i].id | (uint64_t(pk[i].len) << 32));
        }
        const auto count = GA::u64(n);
        for (uint64_t key : std::initializer_list<uint64_t>{0ull, 1ull, 2ull, uint64_t(n / 3), 1ull << 63, UINT64_MAX - 1, UINT64_MAX}) {
            const auto it = std::lower_bound(a, a + n, key);
            const auto want = it != a + n && *it == key ? uint64_t(it - a) : UINT64_MAX;
            check(checked_call(p.search, {count, GA::region(a, n, 8), GA::u64(key)}).gpr_bits == want, "lower bound / first duplicate");
        }
        check(checked_call(p.eval, {count, GA::region(b, n, 8), GA::i64(std::bit_cast<int64_t>(seed))}).gpr_bits == acc,
              "bytecode switch wraparound");
        check(checked_call(p.module, {count, GA::region(pk, n, 8), GA::u64(seed)}).gpr_bits == hash, "nested helper calls");

        const size_t len = (n + 3) & ~size_t(3);
        double* src[]{gx.tail<double>(len), gy.tail<double>(len), gz.tail<double>(len), gw.tail<double>(len)};
        double sums[4]{};
        for (size_t j = 0; j < 4; ++j) {
            for (size_t i = 0; i < n; ++i) sums[j] += (src[j][i] = double((i * 7 + j) % 23) - 3.5 * double(j));
            std::fill(src[j] + n, src[j] + len, std::numeric_limits<double>::quiet_NaN());
        }
        // Dyadic operands keep the reference exact under any reassociation.
        constexpr double coeff[]{1, .5, .25, 2, -1, .75, 1.5, -.5, 3, .125};
        auto dst = out.tail<double>(10);
        std::fill_n(dst, 10, std::numeric_limits<double>::quiet_NaN());
        auto arg = [&](size_t j) { return GA::region(src[j], n, 32); };
        const auto result = checked_call(p.spill, {count, arg(0), arg(1), arg(2), arg(3), GA::region_mut(dst, 10, 8)});
        double total = 0;
        for (size_t k = 0; k < 10; ++k) {
            const double want = coeff[k] * sums[k % 4];
            check(dst[k] == want, "all ten spilled moments");
            total += want;
        }
        check(std::bit_cast<double>(result.xmm0_bits) == total, "spill reduction");
    }
    for (uint32_t op : {3u, 4u}) for (int64_t y : {-1, 0, 3}) {
        auto b = ops.tail<ByteOp22>(1);
        *b = {op, 0, y};
        check(checked_call(p.eval, {GA::u64(1), GA::region(b, 1, 8), GA::i64(INT64_MIN)}).gpr_bits == eval22(1ull << 63, *b),
              "signed division and remainder fallback");
    }
}

UnitIR swap22(std::string_view budget) {
    return scalar_ir("u64", "u64", "u64", std::format(R"(%c:bool = cmp.lt(x, y)
  wave.while iter(%a = x, %b = y) -> (%r, %s) {{
    proof.terminates(max_steps = {})
    wave.cond(%c)
    wave.yield(%b, %a)
  }})", budget));
}

void test_ops22() {
    uint8_t data[8]{};
    const auto n = GA::u64(1), b = GA::region(data, 1);
    const OpUnit swap(swap22("N"));
    for (size_t steps = 0; steps <= 8; ++steps) {
        const auto result = swap.call({GA::u64(steps), GA::region(data, steps), GA::u64(7), GA::u64(19)});
        check(result.gpr_bits == (steps % 2 ? 19u : 7u), "budget and simultaneous latch swap");
    }
    check(swap.call({n, b, GA::u64(20), GA::u64(5)}).gpr_bits == 20, "false initial condition");
    for (auto budget : {"0", "1099511627777", "B"}) check(!verify_ir(swap22(budget)).ok, "illegal budget");
    const OpUnit nested(scalar_ir("u64", "u64", "u64", R"(%tag:u64 = iadd(x, 0)
  wave.switch (%tag) -> (%r:u64) {
    wave.case 7 {
      %c:bool = cmp.lt(x, y)
      wave.if (%c) -> (%v:u64) {
        wave.yield(y)
      }
      wave.else {
        wave.yield(x)
      }
      wave.yield(%v)
    }
    wave.default {
      wave.yield(x)
    }
  })"));
    for (uint64_t x : {6, 7}) for (uint64_t y : {4, 9})
        check(nested.call({n, b, GA::u64(x), GA::u64(y)}).gpr_bits == (x == 7 ? std::max(x, y) : x), "nested if in switch");
    for (bool sign : {false, true}) for (bool wide : {false, true}) for (bool rem : {false, true}) {
        const auto ty = std::format("{}{}", sign ? "i" : "u", wide ? 64 : 32);
        const auto body = std::format("%fb:{0} = const.{0}(37)\n  %r:{0} = {1}{2}.checked(x, y, %fb)",
                                      ty, sign ? "s" : "u", rem ? "rem" : "div");
        const OpUnit op(scalar_ir(ty, ty, ty, body));
        auto probe = [&](GA x, GA y, uint64_t want) { check(op.call({n, b, x, y}).gpr_bits == want, body); };
        if (sign) {
            const int64_t low = wide ? INT64_MIN : INT32_MIN;
            probe(GA::i64(low), GA::i64(-1), 37);
            probe(GA::i64(-31), GA::i64(0), 37);
            probe(GA::i64(-31), GA::i64(7), uint64_t(rem ? -3 : -4));
        } else {
            const uint64_t high = wide ? UINT64_MAX : UINT32_MAX;
            probe(GA::u64(high), GA::u64(0), 37);
            probe(GA::u64(high), GA::u64(7), rem ? high % 7 : high / 7);
        }
    }
}

void test_hybrid22(const Phase22& p) {
    check(kHybridVerifierSchema.starts_with("JOT-HYBRID/8 "), "Phase 2.2 hybrid schema");
    // Re-certify each pairing, so rejection cannot be explained by a stale root or digest.
    auto mismatch = [](const WaveUnit& w, std::string_view from, std::string_view to) {
        const auto ir = mutate(w.input, from, to);
        const auto c = certify_unit(ir, w.entry.code);
        check(c.verified && !verify_hybrid(ir, w.entry.code, c).verified, from);
    };
    mismatch(p.search, "max_steps = 64", "max_steps = 63");
    mismatch(p.eval, "wave.case 3", "wave.case 6");
    mismatch(p.spill, "const.f64(0.125)", "const.f64(0.25)");
    mismatch(p.module, "bit.shr(%b, 29)", "bit.shr(%b, 28)");
    const auto& e = p.module.entry;
    auto code = e.code;
    const auto call = std::ranges::find(e.cert.listing, "call", &DecodedInst::mnemonic);
    check(call != e.cert.listing.end() && call->offset < e.cert.fn_spans[0].size, "entry call");
    const int32_t disp = int32_t(e.cert.fn_spans[1].offset) - int32_t(call->offset + 5);
    std::memcpy(code.data() + call->offset + 1, &disp, sizeof(disp));
    const auto cert = certify_unit(p.module.input.ir, code);
    check(cert.verified && !verify_hybrid(p.module.input.ir, code, cert).verified, "wrong but aligned helper");
}

void test_projection22(const Phase22& p) {
    const TempCache dir;
    for (auto w : p.all()) {
        const auto r = require(project_unit(w->input.ir, {ProjectArch::Both}));
        const auto& c = w->entry.cert;
        check(r.arches.size() == 2 && r.arches.back().available && r.arches.back().tcb_verified && r.arches.back().tcb_diagnostics.empty() &&
                  r.arches.back().emulator.starts_with("PASS"),
              "Phase 2.5 live ARM64");
        const auto& v = r.arches.front();
        check(v.tcb_verified && v.hybrid_verdict == "VERIFIED" && v.frame_bytes == c.frame_bytes &&
                  v.saved_gprs == c.saved_gprs && v.saved_xmms == c.saved_xmms, "projected frame facts");
        if (w == &p.module)
            check(v.cg_rows.size() == 3 && v.cg_rows[1].name == "mix_u64" && v.cg_rows[2].name == "score_packet" &&
                      v.cg_rows[2].stack_bound == "128" && v.cg_entry_depth == c.call_graph_depth &&
                      v.cg_entry_stack == c.call_graph_max_stack, "projected call graph");
        if (w == &p.spill)
            check(v.spill_count && v.scratch_bytes && v.scratch_bytes <= 256 && v.saved_xmms, "actual stack spills");
        std::ofstream(dir.path / "unit.jots", std::ios::binary) << w->input.source;
        for (auto fmt : {ProjectFormat::Text, ProjectFormat::Markdown, ProjectFormat::Json}) {
            const bool json = fmt == ProjectFormat::Json, md = fmt == ProjectFormat::Markdown;
            const auto [rc, s] = review_cli_json(dir.path, std::wstring(L"jot.exe view unit.jots --arch both") +
                                                         (json ? L" --json" : md ? L" --markdown" : L""));
            check(!rc && s.contains(r.merkle_root) && s.contains(r.arches.back().cert_digest.substr(0, 16)) &&
                      (json ? ProjectionJson{s}.valid() : s.contains("```cpp") == md), r.unit);
            if (w == &p.search) check(s.contains("_step < 64") && s.contains("if (lt)") && s.contains("else"), "while and if");
            if (w == &p.eval) check(s.contains("switch (op)") && s.contains("case 4:") && s.contains("acc % arg"), "checked switch");
            if (c.uses_spill_frame)
                check(s.contains("abi.spill_frame(auto, max_scratch=256)") &&
                          s.contains(json ? "\"scratch_bytes\"" : "Static Call Graph & Stack Bound"), "frame report");
            if (w == &p.module)
                check(s.contains("static uint64_t mix_u64(") && s.contains("static uint64_t score_packet(") &&
                          s.contains(json ? "\"tcb_max_stack_bytes\"" : "@fn score_packet"), "module audit");
        }
    }
}

std::string test_bench22(const Phase22& p) {
    const TempCache dir;
    auto [rc, bench] = review_cli_json(dir.path, L"jot.exe bench --json");
    check(!rc && ProjectionJson{bench}.valid(), "bench JSON");
    const auto start = bench.find("\"phase2_2\":{");
    const auto end = bench.find("\"multicore\":", start);
    check(start < end && end != std::string::npos, "Phase 2.2 benchmark section");
    const auto s = std::string_view(bench).substr(start, end - start);
    check(s.contains("\"cert_schema\":\"JOT-CERT/6\"") && s.contains("\"hybrid_schema\":\"JOT-HYBRID/8 ") &&
              s.contains("\"failed\":0,\"baselines\"") && s.contains("\"benchmarks\":[") && s.contains("\"gate_n0_ns\":") &&
              s.contains("\"msvc_ns\":") && s.contains("\"jot_ns\":") && s.contains("\"passed\":true") && !s.contains("\"passed\":false"),
          "Phase 2.2 benchmark schema and correctness");
    for (auto w : p.all()) {
        const auto& name = w->entry.unit_name;
        check(s.contains(std::format("\"key\":\"{}\"", name)) && s.contains(w->input.root) &&
                  s.contains(std::format("\"unit\":\"{}\"", name)) && s.contains(to_hex(w->entry.cert.cert_digest)), name);
    }
    return bench;
}

// Review checks exercise the production boundary that should enforce each
// property. In particular, a fresh digest alone is not proof of IR equivalence.
template<class Expect>
void review_phase22(const Phase22& p, Expect expect) {
    const auto& m = p.module.input;
    const auto& e = p.module.entry;
    const auto& search = p.search.input;
    const auto& eval = p.eval.input;
    auto g = Graph22{};
    ++g.spans[2].offset;
    ++g.code[66];
    g.code.insert(g.code.begin() + 128, 0x90);
    expect(!g.cert().verified, "src/jot_tcb.hpp:3202  explicit spans permit a helper at offset 129");
    g = Graph22{};
    g.policy.fn_stack_bounds = {UINT32_MAX, 0};
    expect(!g.cert().verified, "src/jot_tcb.hpp:3371  truncated bounds vector disables every helper stack check");
    const auto cwd = verify_machine_code(Bytes{0x66, 0x99, 0xc3});
    expect(!cwd.verified || cwd.listing.front().mnemonic == "cwd",
           "src/jot_tcb.hpp:2582  66 99 sign-extends AX into DX but the listing claims CDQ");
    const auto f = Asm::frame_bytes(0, 0, 8);
    expect(f >= 8 && (f + 8) % 16 == 0, "src/jot_x64_encoder.hpp:1101  frame_bytes misaligns an eight-byte spill");
    CodeBuffer buf;
    Asm a(buf);
    a.spill_prologue(0, 0, 8);
    a.mov_store_rsp_r64(0, x64::RAX);
    a.spill_epilogue(0, 0, 8, false);
    buf.finalize();
    X64Policy auto_frame;
    auto_frame.spill_auto = auto_frame.spill_frame = true;
    expect(!verify_x64(buf.bytes, {}, auto_frame).verified,
           "src/jot_tcb.hpp:2892  alignment padding doubles as scratch even with max_scratch=0");
    auto_frame.max_scratch = 8;
    const auto slot = verify_x64(buf.bytes, {}, auto_frame);
    expect(slot.verified && !slot.writes_memory,
           "src/jot_tcb.hpp:2884  private stack stores count as writes to caller regions");

    const auto twice = mutate(search, "wave.cond(%c)", "wave.cond(%c)\n    wave.cond(%c)");
    expect(!verify_ir(twice).ok, "src/jot_tcb.hpp:1290  while validation accepts multiple condition splits");
    expect(!compile_unit(twice), "src/jot_wave_compiler.hpp:1063  repeated wave.cond must not lower");
    expect(!compile_unit(mutate(eval, "wave.case 4", "wave.case 4294967296")),
           "src/jot_wave_compiler.hpp:1178  switch literal outside u32 range");
    expect(!compile_unit(mutate(search, "wave.yield(%m1, %hi)", "wave.yield(%lt, %hi)")),
           "src/jot_wave_compiler.hpp:1383  branch result type mismatch");
    expect(!compile_unit(mutate(m, "score_packet, P, N, %i", "score_packet, P, %i, N")),
           "src/jot_wave_compiler.hpp:1911  helper region length must follow actual arguments");
    const auto overflow = swap22("N * 33");  // proof.size only bounds N by UINT64_MAX / 32.
    expect(!verify_ir(overflow).ok || !compile_unit(overflow),
           "src/jot_wave_compiler.hpp:1219  accepts overflowing step products without a proof.size bound");
    const auto unbounded = swap22("x + 1");
    expect(!verify_ir(unbounded).ok || !compile_unit(unbounded),
           "src/jot_wave_compiler.hpp:3394  unbounded step addition silently saturates");

    // Same live vector set, same reduction, no externally visible stores.
    std::istringstream input(p.spill.input.source);
    std::string read_only, line;
    while (std::getline(input, line)) {
        if (line.starts_with("@axiom ") || line.starts_with("@topology ") || line.starts_with("@wave ")) {
            if (auto pos = line.find(", Out"); pos != std::string::npos) line.erase(pos, line.find(')', pos) - pos);
        } else if (line.contains("Out") || line.starts_with("  %k") || line.starts_with("  proof.affine_bounds(%k")) {
            if (line.contains("axiom.grounding")) line = "  axiom.grounding(dim: X*Y*Z*W -> scalar)";
            else if (line.contains("ensures result")) line = "  ensures result == oracle(N,X,Y,Z,W)";
            else continue;
        }
        read_only += line + "\n";
    }
    const auto ro = parse(read_only);
    const auto ro_code = compile_unit(ro);
    check(verify_ir(ro).ok && (ro_code || ro_code.error().contains("stack spill")), "read-only pressure fixture");
    expect(verify_ir(ro).ok && ro_code && certify_unit(ro, ro_code->code).verified,
           "src/jot_wave_compiler.hpp:5147  read-only reductions cannot spill without a dummy region_mut");

    // Isolate allocation from the separate read-only store policy. With
    // three saved GPRs the entry needs one 8-byte slot across call.direct.
    const auto pressure = mutate(m, "rbx, rsi, rdi, r12, r13, r14, r15", "rbx, rsi, rdi");
    auto allocate = [&](uint32_t limit) -> std::optional<uint32_t> {
        wave::Program program;
        wave::Parser(program).parse(pressure);
        program.abi.max_scratch = limit;
        wave::Lowerer lower(program);
        lower.lower();
        wave::Allocator alloc(lower, program.abi);
        try {
            alloc.run();
        } catch (const std::exception&) {
            return std::nullopt;
        }
        return alloc.slot_bytes;
    };
    const auto needed = allocate(256);
    expect(needed && *needed <= 8 && allocate(8) == needed,
           "src/jot_wave_compiler.hpp:4338  allocator rounds an eight-byte scratch allowance down to zero");

    const auto ct = verify_ir(m.ir).contract;
    Packet22 packets[2]{{1, 2, 3}, {4, 5, 6}};
    const GA args[]{GA::u64(1), GA::region(packets, 1, 8), GA::u64(7)};
    auto edited = ct;
    ++edited.fns[0].stack_bound;
    expect(!ffi_call_wave_generic(p.module.unit, edited, args),
           "src/jot_runtime_win64.hpp:1350  mutated helper bound must fail authentication");
    // The canonical code is safe to run. Bind it via the lower-level verifier
    // to stricter IR that certify_unit itself rejects, without touching bytes.
    auto gate_rejects = [&](const UnitIR& ir) {
        const auto strict = verify_ir(ir);
        check(strict.ok && !certify_unit(ir, e.code).verified, "stricter IR fixture");
        const auto cert = verify_x64(e.code, merkle_root(ir), x64_policy(ct), e.cert.fn_spans);
        auto rx = ExecutableUnit::load(e.code, cert, generic_abi, 8);
        return !rx || !ffi_call_wave_generic(*rx, strict.contract, args);
    };
    expect(gate_rejects(mutate(m, "max_depth=2", "max_depth=1")),
           "src/jot_runtime_win64.hpp:1360  generic gate ignores certified depth above contract max_depth");
    expect(gate_rejects(mutate(m, "max_stack_bytes=512", "max_stack_bytes=16")),
           "src/jot_runtime_win64.hpp:1360  generic gate ignores certified stack above contract max_stack_bytes");
    expect(gate_rejects(mutate(m, "stack_bound(128)", "stack_bound(0)")),
           "src/jot_runtime_win64.hpp:1360  generic gate checks helper count but not helper bounds");
    const auto tight = verify_ir(mutate(p.spill.input, "max_scratch=256", "max_scratch=0"));
    const auto& sp = p.spill.entry;
    const auto loose = verify_machine_code(sp.code, tight.contract.ir_hash, true);
    auto rx = ExecutableUnit::load(sp.code, loose, generic_abi, 32);
    alignas(32) double src[4][4]{}, dst[10]{};
    const GA values[]{GA::u64(0), GA::region(src[0], 0, 32), GA::region(src[1], 0, 32), GA::region(src[2], 0, 32),
                      GA::region(src[3], 0, 32), GA::region_mut(dst, 10, 8)};
    expect(!rx || !ffi_call_wave_generic(*rx, tight.contract, values),
           "src/jot_runtime_win64.hpp:1356  generic gate ignores actual scratch above max_scratch");
    const auto fp = mutate(m, "%a:u64 = bit.xor(x, k)", R"(%fx:f64 = bitcast.u64_f64(x)
  %fy:f64 = fadd(%fx, %fx)
  %bits:u64 = bitcast.f64_u64(%fy)
  %a:u64 = bit.xor(%bits, k))");
    const auto fp_ir = verify_ir(fp);
    expect(!fp_ir.ok || !compile_unit(fp) || fp_ir.contract.fp_unit,
           "src/jot_tcb.hpp:1632  FP arithmetic in an integer helper bypasses MXCSR gate classification");

    const TempCache dir;
    ProofCache cache(dir.path);
    check(cache.put(e), "cache module");
    auto bad = cache.get(e.key, e.ir_root).value();
    bad.cert.fn_spans[1].size++;
    check(cache_detail::write_atomic(cache.blob_path(e.key), cache_detail::encode_blob(bad)), "write /5 review fixture");
    expect(!cache.get(e.key, e.ir_root), "src/jot_cache.hpp:688  recomputed blob checksum cannot hide a changed span");
    auto wrong_abi = p.spill.entry;
    wrong_abi.abi = uint32_t(KernelAbi::GemmMicro6x16F32);
    expect(!cache.put(wrong_abi), "src/jot_cache.hpp:646  generic mutable spill unit can be cached as GEMM");
    expect(!ExecutableUnit::load(wrong_abi.code, wrong_abi.cert, KernelAbi::GemmMicro6x16F32, 32),
           "src/jot_runtime_win64.hpp:123  GEMM loader accepts unrelated generic spill code");

    // Recompile the changed body as well as testing it against the original
    // bytes. The first question is whether the postcondition still holds.
    expect(!hybrid_accepts(mutate(eval, "0: acc + Ops[i].arg", "0: acc - Ops[i].arg"), p.eval.entry.code),
           "src/jot_hybrid_verify.hpp:11965  switch fold accepts a contradictory addition postcondition");
    expect(!hybrid_accepts(mutate(m, "0: acc xor", "0: acc or"), e.code),
           "src/jot_hybrid_verify.hpp:11965  module fold accepts OR instead of XOR in ensures");
    expect(!hybrid_accepts(mutate(eval, "srem.checked(%acc, %arg, %zero)", "srem.checked(%acc, %arg, %acc)")),
           "src/jot_hybrid_verify.hpp:11716  matching code and IR can violate the specified remainder fallback");
    // The interpreter returns seed at N=0. Select zero instead for just one
    // seed, keeping the decoded CFG, loop, register set and stores unchanged.
    auto rare = p.eval.entry.code;
    check(rare.size() > 4 && rare[rare.size() - 4] == 0xc5, "vzeroupper before ret");
    rare.insert(rare.end() - 4, {0x48, 0x81, 0xf8, 0x15, 0xcd, 0x5b, 0x07,  // cmp rax, 123456789
                                  0x48, 0x0f, 0x44, 0xc1});                 // cmove rax, rcx
    expect(!hybrid_accepts(eval.ir, rare),
           "src/jot_hybrid_verify.hpp:11162  sampled comparison misses a conditional change to one return value");
    expect(!hybrid_accepts(mutate(search, "max_steps = 64", "max_steps = 1")),
           "src/jot_hybrid_verify.hpp:12404  insufficient binary-search budget");
    expect(hybrid_accepts(mutate(search, "max_steps = 64", "max_steps = 4097")),
           "src/jot_hybrid_verify.hpp:11434  Tier 1 caps legal while budgets at 4096");
    auto inspect = [&](const UnitIR& ir, auto probe) {
        const auto k = compile_unit(ir);
        if (!k) throw std::runtime_error(k.error());
        const auto cert = certify_unit(ir, k->code);
        if (!cert.verified) throw std::runtime_error(cert.diagnostics.front().message);
        probe(verify_hybrid(ir, k->code, cert));
    };
    inspect(mutate(eval, "wave.case 4", "wave.case 4294967295"), [&](const auto& h) {
        expect(!reports(h.tier1, "tier1.p22_switch_binding"),
               "src/jot_hybrid_verify.hpp:11674  switch binding ignores register compares for large u32 literals");
    });
    const auto no_result = mutate(eval, "    wave.switch (%op)", R"(    wave.switch (%op) {
      wave.case 1 {
        %unused:u32 = iadd(%op, 1)
      }
    }
    wave.switch (%op))");
    inspect(no_result, [&](const auto& h) {
        expect(!reports(h.tier1, "tier1.p22_switch"),
               "src/jot_hybrid_verify.hpp:11506  Tier 1 insists on a default for a switch without results");
    });
    inspect(swap22("N"), [&](const auto& h) {
        expect(!reports(h.tier1, "tier1.p22_while"),
               "src/jot_hybrid_verify.hpp:11432  Tier 1 treats a u64 parameter budget as a missing constant");
        expect(!reports(h.tier3, "tier3.p22_budget"),
               "src/jot_hybrid_verify.hpp:13032  Tier 3 ignores register-initialized step counters");
    });
    inspect(swap22("7"), [&](const auto& h) {
        expect(!reports(h.tier2, "tier2.p22_while_rank"),
               "src/jot_hybrid_verify.hpp:12380  Tier 2 requires a halving binary search even for bounded swaps");
    });
    inspect(scalar_ir("i32", "i32", "i32", "%r:i32 = sdiv.checked(x, y, x)"), [&](const auto& h) {
        expect(!reports(h.tier2, "tier2.p22_div_guard"),
               "src/jot_hybrid_verify.hpp:12664  SAT guard verifier excludes canonical 32-bit IDIV");
    });
    const auto helper_loop = mutate(m, "  wave.return(%d)", R"(  wave.while iter(%v = %d) -> (%res) {
    proof.terminates(max_steps = 2)
    %again:bool = cmp.eq(%v, %d)
    wave.cond(%again)
    wave.yield(%v)
  }
  wave.return(%res))");
    inspect(helper_loop, [&](const auto& h) {
        expect(!reports(h.tier3, "tier3.p22_cfg"),
               "src/jot_hybrid_verify.hpp:12918  Tier 3 categorically rejects bounded helper loops");
    });
    const auto void_fn = mutate(m, "@fn mix_u64", R"(@fn visit(x:u64) -> void {
  proof.stack_bound(64)
  wave.return_void
}
@fn mix_u64)");
    auto void_call = void_fn;
    for (auto& d : void_call.directives)
        if (d.name == "fn" && d.header.starts_with("mix_u64")) {
            auto stmt = d.body.front();
            stmt.head = "call.direct(visit, x)";
            d.body.insert(d.body.begin() + 1, stmt);
        }
    for (auto& d : void_call.directives)
        for (auto& s : d.body)
            if (s.head.starts_with("abi.call_graph")) s.head = "abi.call_graph(max_depth=3, max_stack_bytes=512, acyclic=true)";
    inspect(void_call, [&](const auto& h) {
        expect(!reports(h.tier1, "tier1.p22_call"),
               "src/jot_hybrid_verify.hpp:11570  void helpers must be allowed to end in wave.return_void");
        expect(!reports(h.tier1, "tier1.p22_call_binding"),
               "src/jot_hybrid_verify.hpp:11560  call graph collector skips standalone void calls");
    });
    const auto audit = proj_detail::decompile(void_call);
    expect(audit.contains("visit(x);") && !audit.contains("call.direct(visit, x)"),
           "src/jot_projector.hpp:716  standalone helper call printed as raw IR");
    const auto swapped = proj_detail::decompile(swap22("N"));
    expect(swapped.contains("std::tie(a, b) = std::tuple{b, a}"), "src/jot_projector.hpp:574  latch must remain simultaneous");
    auto reversed = m.ir;
    auto first = std::ranges::find(reversed.directives, "fn", &Directive::name);
    std::iter_swap(first, first + 1);
    const auto cpp = proj_detail::decompile(reversed);
    expect(cpp.find("uint64_t mix_u64(") < cpp.find("mix_u64(pl, seed)"),
           "src/jot_projector.hpp:739  forward helper call precedes any declaration of its callee");
    const auto eval_cpp = proj_detail::decompile(eval.ir);
    expect(!eval_cpp.contains("int64_t a0 = acc + arg;") && !eval_cpp.contains("int64_t a2 = acc * arg;"),
           "src/jot_projector.hpp:379  signed C++ overflow does not model modulo 2^64 bytecode arithmetic");
}

// Phase 2.3. A fault must be observed on the address itself, including on POSIX
// where the permission query is only a /proc snapshot.
bool read_fault23(const volatile std::byte* p) {
#ifdef _WIN32
    __try {
        const auto value = *p;
        (void)value;
        return false;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return true;
    }
#else
    const auto pid = fork();
    if (pid == 0) {
        const rlimit limit{0, 0};
        if (setrlimit(RLIMIT_CORE, &limit) != 0) _exit(2);
        const auto value = *p;
        (void)value;
        _exit(0);
    }
    int status = 0;
    return pid > 0 && waitpid(pid, &status, 0) == pid && WIFSIGNALED(status) && WTERMSIG(status) == SIGSEGV;
#endif
}

UnitIR edit23(const StdlibUnit& u, std::string_view from, std::string_view to) {
    return mutate({format_jots(u.ir), u.ir, generic_abi, {}}, from, to);
}

void test_arena23(const StdlibKernels& k) {
    auto a = require(ScopedVaArena::reserve(4 << 20));
    const size_t page = a.page_size();
    check(!a.committed_bytes() && read_fault23(a.base()), "initially inaccessible reservation");
    ArenaSlice<uint64_t> escaped;
    {
        auto scope = a.enter_scope();
        escaped = require(a.alloc<uint64_t>(1, 64, kVecMaxCap));
        auto* const start = escaped.ptr;
        escaped[0] = 71;
        check(a.committed_bytes() == page && read_fault23(a.base() + page), "demand commitment");
        require(a.grow_slice(escaped, page / 8 + 1));
        check(escaped.ptr == start && escaped[0] == 71 && escaped[page / 8] == 0 && a.committed_bytes() == page * 2,
              "in-place growth across page");
        check(!a.grow_slice(escaped, 1) && !a.grow_slice(escaped, SIZE_MAX), "growth bounds");
        require(a.grow_slice(escaped, escaped.capacity));
        escaped[escaped.count - 1] = 91;
        check(scope.active() && ScopedVaArena::verify_live(a.id(), escaped.scope_gen), "live scope");
        const GA ro = escaped.as_shared_arg(), rw = escaped.as_exclusive_arg();
        check(ro.kind == GA::Kind::RegionRO && rw.kind == GA::Kind::RegionMut && ro.raw == rw.raw &&
                  ro.scope_gen == scope.generation() && rw.arena_id == a.id() && rw.va_max_bytes == 262144, "slice metadata");
    }
    check(!a.used_bytes() && !a.scope_depth() && !ScopedVaArena::verify_live(a.id(), escaped.scope_gen) &&
              std::ranges::all_of(escaped.span(), [](auto x) { return x == 0; }), "scope rewind and scrub before reuse");
    auto full = require(a.alloc<std::byte>(a.reserved_bytes()));
    check(read_fault23(a.guard_lo() + page - 1) && read_fault23(a.guard_hi()) && full.end() == a.guard_hi() &&
              !a.alloc<uint8_t>(1), "both guards after full commit");

    const auto& ring = k.unit(StdlibId::RingBuf);
    const auto& vec = k.unit(StdlibId::Vec);
    auto ir_reports = [](const UnitIR& ir, std::string_view code) {
        const auto r = verify_ir(ir);
        return !r.ok && std::ranges::any_of(r.diagnostics, [&](const Diagnostic& d) { return d.code == code; });
    };
    for (auto b : {"63", "65", "1073741832"})
        check(ir_reports(edit23(vec, "262144", b), "ir.arena_invalid"), "arena byte limit");
    for (auto align : {"4", "24", "8192"})
        check(ir_reports(edit23(vec, "align = 64", std::string("align = ") + align), "ir.arena_invalid"), "arena alignment");
    check(ir_reports(edit23(vec, "reserve_va(Data", "reserve_va(In"), "ir.arena_invalid") &&
              ir_reports(edit23(vec, "In, shared", "In, exclusive"), "ir.borrow_invalid") &&
              ir_reports(edit23(vec, "In, shared", "Data, shared"), "ir.borrow_conflict") &&
              ir_reports(edit23(ring, "pow2(Cap)", "pow2(Buf)"), "ir.pow2_invalid") &&
              ir_reports(edit23(vec, "%len < Cap", "%len < 0"), "ir.bounds") &&
              !compile_unit(edit23(vec, "%len < Cap", "%missing < Cap")), "contract grammar and SSA scope");

    auto pool = require(ScopedVaArena::reserve(4 << 20));
    auto v = require(JotVecU64::create(pool, k, 4));
    auto rejected = [](const auto& r, std::string_view why) { check(!r && r.error().contains(why), why); };
    rejected(v.push_filter(v.data_slice().span().subspan(1), 0), "borrow.alias_conflict");
    auto bad = require(JotRingBufU64::create(pool, k, 3));
    rejected(bad.enqueue_batch({}), "proof.pow2_violation");
    rejected(JotSortU64::sort_in_place(k, require(pool.alloc<uint64_t>(2, 64))), "arena.contract_violation");
    rejected(k.unit(StdlibId::Sort).call(std::array<GA, 2>{GA::u64(0), escaped.as_exclusive_arg()}), "borrow.expired_scope");

    auto hdr = require(pool.alloc<RingHdrU64>(1));
    auto buf = require(pool.alloc<uint64_t>(4, 64, kRingMaxCap));
    std::array<GA, 6> args{GA::u64(4), hdr.as_exclusive_arg(), buf.as_exclusive_arg(), GA::u64(0),
                           GA::region_mut<uint64_t>(nullptr, 0, 8), GA::u64(0)};
    check(require(ring.call(args)) == 0, "prime authenticated plan");
    for (int i = 0; i < 4; ++i) {
        auto c = ring.contract;
        if (i == 0) c.arena_reqs.front().align = 8;
        if (i == 1) c.arena_reqs.front().max_bytes /= 2;
        if (i == 2) c.borrow_reqs.front().exclusive = false;
        if (i == 3) c.pow2_params.clear();
        check(!same_contract(c, ring.contract) && compute_contract_mac(c) != ring.contract.contract_mac &&
                  !ffi_call_wave_generic(ring.exe, c, args), "authenticated Phase 2.3 contract plan");
    }
    args[0] = GA::u64(0);
    rejected(ring.call(args), "proof.pow2_violation");
}

// Call the actual RX entry under the register probe, independently of the C++
// handle. Use idempotent operations so the second call sees equivalent input.
void abi23(const StdlibUnit& u, std::initializer_list<GA> args) {
    MxcsrGuard restore;
    _mm_setcsr(0x1fbf);
    const auto result = require(u.call(args));
    check(_mm_getcsr() == 0x1fbf, "stdlib gate MXCSR");
    alignas(64) abi::KernelCtx ctx{};
    ctx.rodata = &abi::kRodata;
    size_t i = 0;
    for (const auto& arg : args) ctx.arg[i++] = arg.raw;
    const void* r9 = u.contract.rodata_gpr == 9 ? static_cast<const void*>(ctx.rodata) : &ctx;
    const auto r8 = u.contract.params.size() > 2 && u.contract.params[2].in_gpr == 8 ? ctx.arg[2] : 0;
    CONTEXT before{}, after{};
    const auto raw = snapshot_call(before, after, u.exe.entry<ffi_detail::GenericGprFn>(), ctx.arg[0], ctx.arg[1], r8, r9);
    check_preserved(before, after);
    check(raw == result && _mm_getcsr() == 0x1fbf, u.spec.file);
}

void test_native23(const StdlibKernels& k) {
    for (const auto& u : k.units) {
        MEMORY_BASIC_INFORMATION info{};
        check(kCertSchema == "JOT-CERT/6" && certificate_intact(u.cert) && u.cert.verified && u.hybrid.verified &&
                  u.exe.code_hash() == sha256(u.kernel.code) && u.cert.sha256_ir == merkle_root(u.ir) &&
                  VirtualQuery(u.exe.address(), &info, sizeof(info)) == sizeof(info) && info.Protect == PAGE_EXECUTE_READ,
              u.spec.file);
    }
    auto a = require(ScopedVaArena::reserve(8 << 20));
    auto scope = a.enter_scope();
    const uint64_t input[]{1, 4, 3, UINT64_MAX, 5};
    auto v = require(JotVecU64::create(a, k, 3));
    check(require(v.push_filter({}, 0)) == 0 && require(v.push_filter(input, 3)) == 3 &&
              require(v.push_filter(input, 0)) == 0 && std::ranges::equal(v.data(), std::span(input).subspan(1, 3)), "saturated Vec");
    abi23(k.unit(StdlibId::Vec), {GA::u64(3), v.header_slice().as_exclusive_arg(), v.data_slice().as_exclusive_arg(),
                                   GA::u64(5), GA::region(input, 5, 8), GA::u64(3)});

    auto find = [&](std::string_view h, std::string_view n) { return JotStr::find_utf8(k, h, n); };
    const std::string hay = "a\xc2\x80\xe0\xa0\x80\xf4\x8f\xbf\xbf";
    check(require(find({}, {})) == 0 && require(find(hay, std::string_view(hay).substr(6))) == 6 &&
              !require(find("xy", "xyz")) && require(find("aaaab", "aaab")) == 1, "UTF-8 byte offsets and overlapping prefixes");
    for (auto s : {"\x80", "\xc0\x80", "\xc1\xbf", "\xe0\x9f\xbf", "\xed\xa0\x80", "\xf0\x8f\xbf\xbf",
                   "\xf4\x90\x80\x80", "\xf5\x80\x80\x80", "\xe2\x82", "\xf0\x90\x80", "\xc2!"}) {
        const auto h = find(s, ""), n = find("abc", s);
        check(!h && !n && h.error().contains("utf8.invalid") && n.error().contains("utf8.invalid"), "invalid UTF-8");
    }
    auto text = require(a.alloc<uint8_t>(hay.size()));
    std::memcpy(text.ptr, hay.data(), hay.size());
    abi23(k.unit(StdlibId::Str), {GA::u64(text.size()), text.as_shared_arg(), GA::u64(1), GA::region("a", 1)});

    auto m = require(JotHashMapU64::create(a, k, 4));
    // SplitMix64 finalizer, independently select keys that all start at slot 3.
    std::array<uint64_t, 5> keys{}, out{};
    for (uint64_t x = 0, i = 0; i < keys.size(); ++x) {
        auto z = x + 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        if (((z ^ (z >> 31)) & 3) == 3) keys[i++] = x;
    }
    check(require(m.insert_batch({}, {})) == 0 && require(m.insert_batch(keys, input)) == 4 &&
              m.slots()[3].key == keys[0] && m.slots()[0].key == keys[1] &&
              require(m.erase_batch(std::span(keys).first(1))) == 1 && m.slots()[3].state == 2, "full collision chain and tombstone");
    const uint64_t update[]{keys[2], keys[2], keys[4]}, values[]{6, 7, 8};
    check(require(m.insert_batch(update, values)) == 3 && require(m.lookup_batch(keys, out)) == 4 &&
              out == std::array<uint64_t, 5>{kHashMiss, 4, 7, UINT64_MAX, 8}, "duplicate behind tombstone and reuse");
    abi23(k.unit(StdlibId::HashMap), {GA::u64(4), m.table_slice().as_exclusive_arg(), GA::u64(5),
                                       GA::region(keys.data(), 5, 8), GA::region_mut(out.data(), 5, 8), GA::u64(1)});

    auto q = require(JotRingBufU64::create(a, k, 4));
    check(!require(q.dequeue_batch(out)) && require(q.enqueue_batch(input)) == 4 && !require(q.enqueue_batch(input)) &&
              require(q.dequeue_batch(std::span(out).first(3))) == 3 && require(q.enqueue_batch(input)) == 3 &&
              require(q.dequeue_batch(out)) == 4 && !q.len() &&
              std::ranges::equal(std::span(out).first(4), std::array<uint64_t, 4>{UINT64_MAX, 1, 4, 3}), "ring wrap FIFO");
    auto hdr = require(a.alloc<RingHdrU64>(1));
    auto buf = require(a.alloc<uint64_t>(4, 64, kRingMaxCap));
    hdr[0] = {UINT64_MAX - 1, UINT64_MAX - 1};
    abi23(k.unit(StdlibId::RingBuf), {GA::u64(4), hdr.as_exclusive_arg(), buf.as_exclusive_arg(), GA::u64(2),
                                       GA::region_mut(out.data(), 2, 8), GA::u64(0)});
    check(hdr[0].tail == 2 && buf[2] == out[0] && buf[0] == out[0], "ring counter rollover");

    auto s = require(a.alloc<uint64_t>(0, 64, kVecMaxCap));
    std::mt19937_64 rng(23);
    for (size_t n = 0; n <= 2048; ++n) {
        require(a.grow_slice(s, n));
        for (auto& x : s) x = n % 2 ? rng() : rng() % 13;
        std::vector<uint64_t> want(s.begin(), s.end());
        std::ranges::sort(want);
        require(JotSortU64::sort_in_place(k, s));
        check(std::ranges::equal(s.span(), want), "Shell sort order and multiplicity");
    }
    abi23(k.unit(StdlibId::Sort), {GA::u64(s.count), s.as_exclusive_arg()});
}

void test_audit23(const StdlibKernels& k, std::string_view bench) {
    const auto& ring = k.unit(StdlibId::RingBuf);
    const auto& vec = k.unit(StdlibId::Vec);
    auto reject = [](const StdlibUnit& u, std::string_view from, std::string_view to) {
        const auto ir = edit23(u, from, to);
        const auto kernel = require(compile_unit(ir));
        const auto cert = certify_unit(ir, kernel.code);
        check(cert.verified && !verify_hybrid(ir, kernel.code, cert).verified, from);
    };
    reject(ring, "req proof.pow2(Cap)", "");
    reject(ring, "isub(Cap, 1)", "iadd(Cap, 0)");
    reject(ring, "isub(Cap, 1)", "iadd(Cap, 1)");
    reject(ring, "proof.bounds(%slot < Cap)", "");
    reject(vec, "Data, exclusive", "Data, shared");
    reject(vec, "cmp.ge(%x, min_val)", "cmp.gt(%x, min_val)");

    const auto start = bench.find("\"phase2_3\":{");
    check(start != bench.npos, "Phase 2.3 benchmark object");
    const auto b = bench.substr(start);
    check(b.contains("\"cert_schema\":\"JOT-CERT/6\"") && b.contains("\"hybrid_schema\":\"JOT-HYBRID/8 ") &&
              b.contains("\"certified\":{\"units\":25,\"verified\":25") && b.contains("\"failed\":0,") &&
              b.contains("\"safety_checks\":") && !b.contains("\"safety_checks\":0,") && b.contains("\"passed\":true") &&
              !b.contains("\"passed\":false") && !b.contains("\"rx_loaded\":false"), "Phase 2.3 benchmark verdicts");
    const auto rows = b.substr(b.find("\"benchmarks\":["));
    for (auto field : {"\"jot_ns\":", "\"gate_n0_ns\":", "\"stl_ns\":", "\"speedup_vs_stl\":", "\"jot_ok\":true", "\"stl_ok\":true"})
        check(std::ranges::distance(rows | std::views::split(std::string_view(field))) >= 6, field);

    const TempCache dir;
    for (const auto& u : k.units) {
        check(b.contains(to_hex(u.cert.cert_digest)) && b.contains(to_hex(u.merkle)) &&
                  b.contains(std::format("\"key\":\"{}\"", u.kernel.unit_name)), u.spec.file);
        const auto r = require(project_unit(u.ir, {ProjectArch::Both}));
        check(r.arches.size() == 2 && r.arches.front().tcb_verified && r.arches.front().hybrid_verdict == "VERIFIED" &&
                  r.arches.back().available && r.arches.back().tcb_verified && r.arches.back().tcb_diagnostics.empty() &&
                  r.arches.back().emulator.starts_with("PASS") &&
                  r.p23.present && r.p23.arena.size() == u.contract.arena_reqs.size() &&
                  r.p23.borrows.size() == u.contract.borrow_reqs.size() && r.p23.pow2.size() == u.contract.pow2_params.size() &&
                  r.p23.bounds > 0, u.spec.file);
        std::ofstream(dir.path / "unit.jots", std::ios::binary) << format_jots(u.ir);
        for (auto fmt : {ProjectFormat::Text, ProjectFormat::Markdown, ProjectFormat::Json}) {
            const bool json = fmt == ProjectFormat::Json, md = fmt == ProjectFormat::Markdown;
            const auto [rc, s] = review_cli_json(dir.path, std::wstring(L"jot.exe view unit.jots --arch both") +
                                                         (json ? L" --json" : md ? L" --markdown" : L""));
            check(!rc && s.contains(r.merkle_root) && s.contains(r.arches.back().cert_digest.substr(0, 16)) &&
                      (json ? ProjectionJson{s}.valid() && s.contains("\"bounds_witnesses\"") && s.contains("\"phase2_3\"")
                            : s.contains("```cpp") == md) &&
                      s.contains("proof.bounds") && s.contains("proof.borrow") &&
                      (r.p23.arena.empty() || s.contains("arena.reserve_va")) &&
                      (r.p23.pow2.empty() || s.contains("std::has_single_bit(Cap)")), u.spec.file);
        }
    }
}


template<class Expect>
void review_phase23(const StdlibKernels& k, Expect expect) {
    auto a = require(ScopedVaArena::reserve(8 << 20));
    expect(!ScopedVaArena::reserve(SIZE_MAX) && !a.alloc<uint64_t>(SIZE_MAX / 8 + 1) &&
               !a.alloc<uint64_t>(1, 4) && !a.alloc<uint64_t>(1, 8192) && !a.alloc<uint64_t>(2, 8, 1) && !a.used_bytes(),
           "src/jot_arena.hpp:409  invalid allocation changes the watermark");
    auto outer = a.enter_scope();
    const auto id = a.id(), gen = outer.generation();
    auto inner = a.enter_scope();
    auto nested = require(a.alloc<uint64_t>(4));
    auto pool = std::move(a);
    ArenaScope owner = std::move(outer);
    expect(!a.valid() && !outer.active() && owner.active() && pool.scope_depth() == 2 &&
               std::async(std::launch::async, [=] { return ScopedVaArena::verify_live(id, gen); }).get(),
           "src/jot_arena.hpp:319  moving the owner loses live generations");
    owner.exit();
    expect(!inner.active() && !pool.used_bytes() && !pool.grow_slice(nested, 4) &&
               !ScopedVaArena::verify_live(id, gen) && !ScopedVaArena::verify_live(id, nested.scope_gen),
           "src/jot_arena.hpp:298  enclosing exit leaves a nested generation live");

    auto first = require(pool.alloc<uint64_t>(1, 64, 4));
    auto copy = first;
    require(pool.grow_slice(first, 4));
    first[2] = 73;
    const auto grew = pool.grow_slice(copy, 3);
    expect(!grew || first[2] == 73, "src/jot_arena.hpp:457  growing a stale slice copy zeroes already-live elements");
    auto second = require(pool.alloc<uint64_t>(4));
    second[0] = 42;
    auto wider = first;
    wider.capacity = 8;
    wider.va_max_bytes = 64;
    expect(!pool.grow_slice(wider, 8) && second[0] == 42,
           "src/jot_arena.hpp:447  growth checks the arena cursor but accepts capacity spanning a neighboring allocation");

    const auto& sort = k.unit(StdlibId::Sort);
    const auto& vec = k.unit(StdlibId::Vec);
    auto good = require(pool.alloc<uint64_t>(3, 64, kVecMaxCap));
    auto call = [&](GA arg, uint64_t n) { return sort.call(std::array{GA::u64(n), arg}); };
    alignas(64) uint64_t plain[8]{2, 1};
    expect(call(GA::region_mut(plain, 2, 64), 2).has_value() && plain[0] == 1 &&
               !call(good.as_shared_arg(), 3), "src/jot_runtime_win64.hpp:1996  plain mutable or read-only argument classified incorrectly");
    expect(!call(GA::region_mut(plain + 1, 0, 8), 0),
           "src/jot_runtime_win64.hpp:2094  non-null empty region bypasses arena alignment");
    GA foreign = good.as_exclusive_arg();
    foreign.raw = reinterpret_cast<uintptr_t>(plain);
    expect(!call(foreign, 2),
           "src/jot_runtime_win64.hpp:1981  live generation authenticates an unrelated address outside the arena");
    GA inflated = first.as_exclusive_arg();
    inflated.va_max_bytes = good.va_max_bytes;
    expect(!call(inflated, 1),
           "src/jot_runtime_win64.hpp:2101  caller-provided VA byte count can overstate the actual reservation");
    GA over = good.as_exclusive_arg();
    over.count = SIZE_MAX;
    expect(!call(over, 1), "src/jot_runtime_win64.hpp:2046  region byte multiplication wraps");
    auto v = require(JotVecU64::create(pool, k, 2));
    v.header_slice()[0].len = 3;
    const uint64_t items[]{1, 2, 3};
    expect(require(v.push_filter(items, 0)) == 0 && v.len() == 3 && v.data_slice()[0] == 0,
           "stdlib/vec_push_filter_u64.jots:41  push writes past a saturated header");
    expect(v.data().size() <= v.cap(), "src/jot_stdlib.hpp:295  data exposes elements beyond capacity for len > Cap");
    auto h = require(JotHashMapU64::create(pool, k, 2));
    std::array<uint64_t, 3> vals{4, 5, 6};
    expect(require(h.insert_batch(items, vals)) == 2 && require(h.erase_batch(items)) == 2 &&
               require(h.insert_batch(items, vals)) == 2 && require(h.lookup_batch(items, vals)) == 2 &&
               vals == std::array<uint64_t, 3>{4, 5, kHashMiss}, "stdlib/hashmap_u64.jots:102  all-tombstone probe loses inserts");
    auto q = require(JotRingBufU64::create(pool, k, 2));
    auto& header = const_cast<RingHdrU64&>(q.header());
    header = {7, 4};
    expect(q.len() == 2 && !require(q.enqueue_batch(items)) && require(q.dequeue_batch(vals)) == 2,
           "stdlib/ringbuf_u64.jots:39  modular occupancy above capacity is not clamped");
    auto large = require(pool.alloc<uint64_t>(4096, 64, kVecMaxCap));
    for (size_t i = 0; i < large.size(); ++i) large[i] = large.size() - i;
    require(JotSortU64::sort_in_place(k, large));
    expect(std::ranges::equal(large.span(), std::views::iota(uint64_t(1), uint64_t(4097))),
           "stdlib/sort_shell_u64.jots:22  nested budgets truncate a maximum-size reverse sort");
    const std::string_view boundary = "\xdf\xbf\xed\x9f\xbf\xee\x80\x80\xf0\x90\x80\x80";
    expect(require(JotStr::find_utf8(k, boundary, boundary.substr(8))) == 8 &&
               require(JotStr::find_utf8(k, std::string_view("a\0b", 3), std::string_view("\0b", 2))) == 1,
           "stdlib/str_utf8_search.jots:150  valid scalar boundaries or embedded NUL break byte search");

    expect(!verify_ir(edit23(vec, "%len < Cap", "%len <= Cap")).ok,
           "src/jot_tcb.hpp:915  bounds grammar accepts a non-strict <= witness");
    expect(!compile_unit(edit23(vec, "%len < Cap", "%len() < Cap")),
           "src/jot_wave_compiler.hpp:1110  bounds parser silently skips an empty parenthesized operand");
    expect(!verify_ir(edit23(vec, "%len < Cap", "1 < 2")).ok,
           "src/jot_tcb.hpp:920  a constant tautology counts as an SSA index witness");
    expect(!hybrid_accepts(edit23(vec, "%len < Cap", "%len < N")),
           "src/jot_hybrid_verify.hpp:14795  wrong extent discharges the vector store obligation");
    expect(!hybrid_accepts(edit23(sort, "max_steps = 16", "max_steps = 10")),
           "src/jot_hybrid_verify.hpp:15140  ten gap iterations verify although N=2048 requires eleven");
    // The changed sort returns zero shifts only at N=2048. Reverse order at that
    // length requires shifts. Test both a matched IR/code pair and code alone.
    const auto altered = edit23(sort, "wave.return(%swf)",
        "%special:bool = cmp.eq(N, 2048)\n  %answer:u64 = select.scalar(%special, %z, %swf)\n  wave.return(%answer)");
    const auto code = require(compile_unit(altered)).code;
    check(code != sort.kernel.code && certify_unit(sort.ir, code).verified, "fresh machine-only mutation certificate");
    expect(!hybrid_accepts(altered, code),
           "src/jot_hybrid_verify.hpp:14548  finite sort oracle misses an incorrect shift count at N=2048");
    expect(!hybrid_accepts(sort.ir, code),
           "src/jot_hybrid_verify.hpp:14674  differential samples accept machine code disagreeing with canonical IR at N=2048");

    const auto view = require(project_unit(sort.ir, {ProjectArch::Both}));
    expect(view.pseudocode.contains("assert(jg < N)") && view.pseudocode.contains("exclusive_borrow(A)") &&
               view.pseudocode.contains("N * sizeof(uint64_t) <= 262144"), "src/jot_projector.hpp:900  sort projection drops a contract");
    expect(!view.pseudocode.contains("ArenaSlice from a live ArenaScope"),
           "src/jot_projector.hpp:532  projection requires an arena even though aligned plain memory is accepted");
    expect(!view.pseudocode.contains("std::is_sufficiently_aligned"),
           "src/jot_projector.hpp:900  C++23 audit emits the C++26 alignment predicate");
    StdlibUnit adopted;
    adopted.spec = sort.spec;
    adopted.ir = sort.ir;
    adopted.merkle = sort.merkle;
    adopted.contract = sort.contract;
    adopted.kernel = sort.kernel;
    adopted.cert = sort.cert;
    adopted.hybrid = sort.hybrid;
    adopted.contract.borrow_reqs.clear();
    expect(!stdlib_detail::finish_unit(adopted).empty(),
           "src/jot_stdlib.hpp:135  adoption checks ir_hash but accepts a contract with stripped borrows");
}

// 26. Phase 2.4. WaveUnit independently checks the IR root, compilation,
// certification, all three hybrid tiers, and RX loading for each fixture.
struct Phase24 {
    // The review checks the report format against section 4. Allow its IR
    // to change when that discrepancy is fixed, keeping CLI/cache parity.
    const std::string report_root = to_hex(merkle_root(example("cap_stdio_clock_report.jots", generic_abi, {}).ir));
    WaveUnit report{"cap_stdio_clock_report.jots", generic_abi, report_root};
    WaveUnit file{"cap_fs_checksum.jots", generic_abi, "4738146fe7ca3244df9cf9d38c88997cf94ff56cb03911d0d696560208472f41"};
    WaveUnit solver{"watchdog_converge_f64.jots", generic_abi, "6e93555e1c91d0547ca697897fa816ec724a24c58e168f2fec5a6175c6ef1b99"};
    auto all() const { return std::array{&report, &file, &solver}; }
};

void test_contract24(const Phase24& p) {
    const auto& ex = p.report.input;
    auto ir_reports = [](const UnitIR& ir, std::string_view code) {
        return std::ranges::any_of(verify_ir(ir).diagnostics, [&](const Diagnostic& d) { return d.code == code; });
    };
    auto grant = [&](std::string_view list) { return mutate(ex, "stdio, clock", list); };
    check(ir_reports(grant("none, clock"), "ir.cap_conflict") &&
              ir_reports(grant("stdio, clock, stdio"), "ir.cap_duplicate") &&
              ir_reports(grant("stdio, timer"), "ir.cap_unknown") &&
              ir_reports(grant("clock"), "ir.cap_ungranted") && !compile_unit(grant("none")) &&
              ir_reports(mutate(ex, "abi.spill_frame(auto, max_scratch=64)", ""), "ir.cap_spill_frame"), "capability lattice");
    const auto all = verify_ir(grant("stdio, fs_read, fs_write, clock, args, watchdog"));
    check(all.ok && all.contract.granted_caps == kAllCapsMask, "all six capability bits");
    check(kCertSchema == "JOT-CERT/6" && kProofCacheSchema == "JOT-CACHE/6", "capability schemas");
    const TempCache dir;
    const Bytes gate{0x48, 0x83, 0xec, 40, 0xff, 0x15, 6, 0, 0, 0, 0x48, 0x83, 0xc4, 40, 0xc3, 0x90, 0, 0, 0, 0, 0, 0, 0, 0};
    for (auto w : p.all()) {
        const auto& e = w->entry;
        const auto& c = e.cert;
        const uint32_t mask = w == &p.solver ? uint32_t(kCapWatchdog) : kCapStdio | (w == &p.report ? kCapClock : kCapFsRead);
        check(c.granted_caps == mask && c.used_caps == (mask & kIoCapsMask) && c.uses_watchdog == (w == &p.solver) &&
                  c.uses_cap_gate == (w != &p.solver) && w->unit.granted_caps() == mask, "certificate grant and usage");
        if (c.uses_cap_gate) {
            check(c.fn_spans.size() == 2 && c.fn_spans.back().name == "__jot_cap_gate" && c.cap_gate_offset % 64 == 0 &&
                      c.cap_slot_offset == c.cap_gate_offset + 16 && c.cap_slot_offset + 8 == e.code.size() &&
                      std::ranges::equal(View(e.code).last(24), gate) && c.call_graph_depth == 1 &&
                      c.call_graph_max_stack == c.frame_bytes + 8u * std::popcount(c.saved_gprs) + 48, "canonical gate and stack");
            uint64_t slot = 0;
            const auto rx = static_cast<const uint8_t*>(w->unit.address());
            std::memcpy(&slot, rx + c.cap_slot_offset, 8);
            MEMORY_BASIC_INFORMATION info{};
            check(slot == cap_dispatch_entry_addr() && std::equal(e.code.begin(), e.code.end() - 8, rx) &&
                      VirtualQuery(rx, &info, sizeof(info)) && info.Protect == PAGE_EXECUTE_READ, "only RX slot patched");
            for (size_t i = 0; i < gate.size(); ++i) {
                auto b = e.code;
                b[c.cap_gate_offset + i] ^= 1;
                check(reports(reverify_machine_code(b, c), "cap.gate_malformed"), "gate template byte");
            }
            std::vector<uint32_t> ids;
            for (const auto& ins : c.listing) {
                const size_t pc = size_t(ins.offset);
                if (pc >= c.cap_gate_offset || e.code[pc] != 0xe8) continue;
                check(pc >= 5 && e.code[pc - 5] == 0xb9, "mov ecx, imm32 before gate");
                uint32_t id = 0;
                std::memcpy(&id, &e.code[pc - 4], 4);
                ids.push_back(id);
                auto b = e.code;
                b[pc - 4] = kOpArgsCopy;
                check(reports(reverify_machine_code(b, c), "cap.ungranted_op"), "ungranted operation id");
                b = e.code;
                b[pc - 5] = 0xb8;
                check(reports(reverify_machine_code(b, c), "cap.missing_op_id"), "wrong immediate destination");
            }
            check(ids == (w == &p.report ? std::vector<uint32_t>{5, 5, 1} : std::vector<uint32_t>{3, 1}), "gate call sequence");
        } else {
            check(!c.uses_spill_frame && !c.cap_slot_offset && !c.cap_gate_offset, "poll-only leaf");
        }
        check(bool(ProofCache(dir.path).put(e)), "cache/6 insert");
        ProofCache cache(dir.path);
        const auto hit = cache.get(e.key, e.ir_root);
        check(hit && hit->code == e.code && hit->cert.cert_digest == c.cert_digest && certificate_intact(hit->cert) &&
                  hit->hybrid.verified && !cache.get(e.key, Digest{}), "cache/6 cold reload and IR mismatch");
        auto mismatch = [&](auto change) {
            auto bad = e;
            change(bad.cert);
            check(!certificate_intact(bad.cert) && !load_verified_unit(e.code, bad.cert, generic_abi, 8) && !cache.put(bad),
                  "capability digest binding");
            check(cache_detail::write_atomic(cache.blob_path(e.key), cache_detail::encode_blob(bad)) &&
                      !cache.get(e.key, e.ir_root), "stale capability field with valid blob checksum");
        };
        mismatch([](auto& x) { x.granted_caps ^= kCapArgs; });
        mismatch([](auto& x) { x.used_caps ^= kCapStdio; });
        mismatch([](auto& x) { x.uses_cap_gate = !x.uses_cap_gate; });
        mismatch([](auto& x) { x.cap_gate_offset += 64; });
        mismatch([](auto& x) { x.cap_slot_offset += 8; });
        mismatch([](auto& x) { x.uses_watchdog = !x.uses_watchdog; });
    }
    const auto root = fs::canonical(dir.path);
    fs::create_directory(root / "child");
    check(require(resolve_sandbox_path(root, "child/./a..b")) == root / "child" / "a..b" &&
              !resolve_sandbox_path({}, "file") && !resolve_sandbox_path(root, std::string_view("a\0b", 3)), "sandbox normalization");
    for (auto path : {"", ".", "..", "child/../file", "child\\..\\file", "/abs", "\\abs", "C:a", "\\\\server\\share",
                      "\\\\?\\C:\\a", "file:stream", "aux.txt", "child/Lpt9.bin"})
        check(!resolve_sandbox_path(root, path), "invalid relative path");

    SupervisoryWatchdog passive;
    check(!passive.supervised() && !passive.tripped() && passive.cancel() && !passive.trip_quota() &&
              passive.finish().reason == WatchdogReason::ManualCancel, "zero deadline and first trip wins");
    SupervisoryWatchdog timed({2, 0});
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!timed.tripped() && std::chrono::steady_clock::now() < limit) std::this_thread::yield();
    const auto r = timed.finish();
    check(timed.supervised() && r.reason == WatchdogReason::DeadlineExceeded && r.elapsed_us >= 2000 &&
              !timed.cancel() && timed.finish().elapsed_us == r.elapsed_us, "deadline and repeat finish");
    SupervisoryWatchdog disarm({60000, 1000000});
    check(!disarm.finish().tripped, "disarm sleeping supervisor");

    const auto contract = verify_ir(ex.ir).contract;
    alignas(8) std::array<uint8_t, 32> out{};
    double x = 1;
    const std::array args{GA::u64(1), GA::region(&x, 1, 8), GA::region_mut(out.data(), 32, 8)};
    CapPolicy policy;
    policy.capture_stdio = true;
    auto run = [&] { return ffi_call_wave_supervised(p.report.unit, contract, args, policy); };
    policy.allowed_caps = kCapStdio;
    const auto denied = run();
    check(!denied && denied.error().contains("cap.policy_denied") && !ffi_call_wave_generic(p.report.unit, contract, args),
          "host permission and supervised-only entry");
    policy.allowed_caps = contract.granted_caps;
    for (bool ops : {false, true}) {
        policy.max_io_ops = ops ? 2 : 3;
        policy.max_io_bytes = ops ? 16 : 15;
        const auto q = require(run());
        check(q.io.last_error == "cap.quota_exceeded" && q.io.io_ops == policy.max_io_ops && !q.io.io_bytes &&
                  q.io.stdout_captured.empty() && q.value.gpr_bits == kCapFailure &&
                  q.watchdog.reason == WatchdogReason::QuotaExceeded, "operation and byte quotas");
    }
}

// 27. Probe the same entry with live host state so the register snapshot
// covers the dispatcher (including the Win64-to-SysV thunk on Linux).
void probe24(const ExecutableUnit& unit, const IrContract& c, std::span<const GA> args, const CapPolicy& policy) {
    MxcsrGuard restore;
    _mm_setcsr(0x1fbf);
    alignas(64) abi::KernelCtx ctx{};
    ctx.rodata = &abi::kRodata;
    ctx.watchdog_flag = &kWatchdogZeroFlag;
    CapContext cap;
    cap.policy = &policy;
    cap.effective_caps = c.granted_caps & policy.allowed_caps;
    cap.ctx = &ctx;
    ctx.cap_ctx = &cap;
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& a = args[i];
        ctx.arg[i] = a.raw;
        if (!c.params[i].is_region) continue;
        const auto j = ctx.region_count++;
        cap.regions[j] = ctx.region_bounds[j] = {uintptr_t(a.raw), a.count * a.elem_size, c.params[i].is_mut};
    }
    cap.region_count = ctx.region_count;
    cap_detail::ActiveScope active(&ctx, &cap);
    CONTEXT before{}, after{};
    const auto raw = snapshot_call(before, after, unit.entry<ffi_detail::GenericGprFn>(), ctx.arg[0], ctx.arg[1], ctx.arg[2], &ctx);
    check_preserved(before, after);
    check(raw != kCapFailure && cap.telemetry.last_error.empty() && cap.telemetry.io_ops == (unit.uses_cap_gate() ? 3u : 0u) &&
              _mm_getcsr() == 0x1fbf, "native capability ABI");
}

bool ascii_tag24(std::string_view s) {
    return s.size() == 16 && std::ranges::all_of(s.substr(8), [](char ch) { return ch >= ' ' && ch <= '~'; });
}

void test_native24(const Phase24& p) {
    const TempCache dir;
    CapPolicy policy;
    policy.capture_stdio = true;
    policy.fs_sandbox_root = dir.path;
    alignas(8) std::array<uint8_t, 32> out{};
    const std::array data{2.0, 4.0, 9.0, 0.25};
    const std::array args{GA::u64(data.size()), GA::region(data.data(), data.size(), 8), GA::region_mut(out.data(), 32, 8)};
    const auto report = verify_ir(p.report.input.ir).contract;
    policy.allowed_caps = report.granted_caps;
    policy.max_io_ops = 3;
    policy.max_io_bytes = 16;
    const auto r = require(ffi_call_wave_supervised(p.report.unit, report, args, policy));
    const uint64_t sum = std::bit_cast<uint64_t>(15.25);
    check(r.io.last_error.empty() && !r.watchdog.tripped && r.io.io_ops == 3 && r.io.io_bytes == 16 &&
              r.io.stdout_captured == std::string_view(reinterpret_cast<const char*>(out.data()), 16) &&
              !std::memcmp(out.data(), &sum, 8) && r.value.gpr_bits != kCapFailure &&
              (ascii_tag24(r.io.stdout_captured) || !std::memcmp(out.data() + 8, &r.value.gpr_bits, 8)), "sum and clock report");
    probe24(p.report.unit, report, args, policy);

    const std::string path = "data.bin";
    std::array<uint8_t, 64> buf{};
    const std::array files{GA::u64(path.size()), GA::region(path.data(), path.size()), GA::u64(buf.size()),
                           GA::region_mut(buf.data(), buf.size()), GA::region_mut(out.data(), 16, 8)};
    policy.max_io_bytes = 1024;
    const auto file = verify_ir(p.file.input.ir).contract;
    policy.allowed_caps = file.granted_caps;
    for (size_t n : {0, 1, 3, 4, 5, 63, 64, 65}) {
        std::string payload(n, '\0');
        uint64_t hash = 14695981039346656037ULL;
        for (size_t i = 0; i < n; ++i) {
            payload[i] = char(i * 197);
            if (i < buf.size()) hash = (hash ^ uint8_t(payload[i])) * 1099511628211ULL;
        }
        std::ofstream(dir.path / path, std::ios::binary) << payload;
        const auto f = require(ffi_call_wave_supervised(p.file.unit, file, files, policy));
        const size_t read = std::min(n, buf.size());
        check(f.value.gpr_bits == hash && f.io.last_error.empty() && f.io.io_ops == 2 && f.io.io_bytes == read + 8 &&
                  !std::memcmp(buf.data(), payload.data(), read) && !std::memcmp(out.data(), &hash, 8) &&
                  f.io.stdout_captured == std::string_view(reinterpret_cast<const char*>(&hash), 8), "sandbox FNV-1a parity");
    }
    // Reuse the file fixture's parameter layout for the other three I/O operations.
    auto source = p.file.input.source;
    source.replace(source.find("fs_read, stdio"), std::strlen("fs_read, stdio"), "args, stdio, fs_write");
    const auto start = source.find("  %nread:u64");
    source.replace(start, source.find("\n}", start) - start, R"(  %pad:u8 = const.u8(204)
  wave.for %i = 0 to 16 step 1 unroll(1) {
    proof.terminates(steps = 16)
    proof.affine_bounds(%i < 16)
    store.scalar(Out, %i, %pad)
  }
  %n:u64 = cap.stdio_read(Buf, Cap)
  %len:u64 = cap.args_copy(0, Out, 3)
  %written:u64 = cap.fs_write(Path, PathLen, Buf, %n)
  %total:u64 = iadd(%len, %written)
  wave.return(%total))");
    const auto ir = parse(source);
    const auto c = verify_ir(ir).contract;
    const auto k = require(compile_unit(ir));
    const auto cert = certify_unit(ir, k.code);
    check(cert.verified && cert.used_caps == (kCapArgs | kCapStdio | kCapFsWrite),
          cert.diagnostics.empty() ? "additional gate operations" : cert.diagnostics.front().message);
    const auto unit = require(load_verified_unit(k.code, cert, generic_abi, c.min_align));
    policy.allowed_caps = c.granted_caps;
    policy.stdin_data = std::string("A\0B\n", 4);
    policy.cli_args = {"abcdef"};
    out.fill(0xcc);
    const auto copy = require(ffi_call_wave_supervised(unit, c, files, policy));
    std::ifstream written(dir.path / path, std::ios::binary);
    check(copy.io.last_error.empty() && copy.io.io_ops == 3 && copy.io.io_bytes == 11 && copy.value.gpr_bits == 10 &&
              !std::memcmp(out.data(), "abc", 3) && out[3] == 0xcc &&
              std::string(std::istreambuf_iterator<char>(written), {}) == policy.stdin_data, "short stdin, args truncation and fs_write");

    const auto solver = verify_ir(p.solver.input.ir).contract;
    policy.allowed_caps = kCapWatchdog;
    std::array<double, 4> roots{};
    std::array solve{args[0], args[1], GA::region_mut(roots.data(), roots.size(), 8), GA::u64(64), GA::f64(1e-12)};
    auto run = [&](SupervisoryWatchdog& wd) { return require(ffi_call_wave_supervised(p.solver.unit, solver, solve, policy, wd)); };
    SupervisoryWatchdog normal;
    const auto done = run(normal);
    check(!done.watchdog.tripped && !done.io.io_ops && done.value.gpr_bits > 0, "Newton completion");
    for (size_t i = 0; i < data.size(); ++i) check(std::abs(roots[i] * roots[i] - data[i]) < 1e-9, "Newton root");
    probe24(p.solver.unit, solver, solve, policy);
    solve[3] = GA::u64(100000000);
    solve[4] = GA::f64(-1);
    for (bool manual : {false, true}) {
        roots.fill(-1);
        SupervisoryWatchdog wd({manual ? 0u : 5u, 200});
        std::jthread worker;
        if (manual) worker = std::jthread([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            wd.cancel();
        });
        const auto stopped = run(wd);
        check(stopped.watchdog.reason == (manual ? WatchdogReason::ManualCancel : WatchdogReason::DeadlineExceeded) &&
                  stopped.value.gpr_bits < solve[3].raw && roots.back() == -1, "cooperative early return");
    }
}

// 28. A parse error or stale digest cannot count as a hybrid rejection.
void test_audit24(const Phase24& p, std::string_view bench) {
    check(kHybridVerifierSchema.starts_with("JOT-HYBRID/8 "), "hybrid/8 schema");
    auto reject = [](const WaveUnit& w, std::string_view from, std::string_view to) {
        const auto ir = mutate(w.input, from, to);
        const auto k = require(compile_unit(ir));
        const auto c = certify_unit(ir, k.code);
        check(c.verified && !verify_hybrid(ir, k.code, c).verified, from);
        // Also compare the original SSA with this different lowering, with
        // a fresh certificate so the comparison reaches the hybrid tiers.
        const auto paired = certify_unit(w.input.ir, k.code);
        check(paired.verified && !verify_hybrid(w.input.ir, k.code, paired).verified, to);
    };
    reject(p.report, "fadd(%s, %x)", "fsub(%s, %x)");
    reject(p.file, "bit.xor(%h, %bz)", "bit.or(%h, %bz)");
    reject(p.solver, "wave.cond(%go)", "wave.cond(%more)");

    const auto start = bench.find("\"phase2_4\":{");
    check(start != bench.npos, "Phase 2.4 benchmark section");
    const auto b = bench.substr(start);
    for (auto field : {"\"cert_schema\":\"JOT-CERT/6\"", "\"cache_schema\":\"JOT-CACHE/6\"", "\"hybrid_schema\":\"JOT-HYBRID/8 ",
                       "\"units_passed\":3,", "\"certified\":{\"units\":28,\"verified\":28,\"verdict\":\"VERIFIED\"}",
                       "\"checks_total\":", "\"failed\":0,", "\"watchdog_poll_overhead\":{", "\"polls_per_call\":65601,",
                       "\"overhead_ns_per_poll\":", "\"overhead_cycles_per_poll\":", "DeadlineExceeded", "ManualCancel",
                       "byte quota rejected", "missing policy cap rejected", "traversal rejected", "\"passed\":true"})
        check(b.contains(field), field);
    check(!b.contains("\"passed\":false") && !b.contains("\"checks_total\":0,") && !b.contains("\"rx_loaded\":false"), "benchmark results");
    const auto rows = b.substr(b.find("\"benchmarks\":["));
    const TempCache dir;
    std::ofstream(dir.path / "sample.bin", std::ios::binary) << "abc";
    for (auto w : p.all()) {
        const auto& e = w->entry;
        const auto& c = e.cert;
        check(b.contains(w->input.root) && b.contains(to_hex(c.cert_digest)) &&
                  rows.contains(std::format("\"unit\":\"{}\"", e.unit_name)) && rows.contains("\"ns_per_call\":"), e.unit_name);
        const auto r = require(project_unit(w->input.ir, {ProjectArch::Both}));
        const auto& m = r.p24;
        const size_t sites = w == &p.report ? 3 : w == &p.file ? 2 : 0;
        check(r.arches.size() == 2 && r.arches.front().tcb_verified && r.arches.front().hybrid_verdict == "VERIFIED" &&
                  !r.arches.back().available && r.arches.back().unavailable_reason.contains("Phase 2.4") &&
                  m.present && m.mc && m.granted == c.granted_caps && m.used == m.granted && m.cert_used == c.used_caps &&
                  m.gate == c.uses_cap_gate && m.slot_offset == c.cap_slot_offset && m.gate_offset == c.cap_gate_offset &&
                  m.io_sites == sites && m.gate_calls == sites && m.polls_ir == (c.uses_watchdog ? 2u : 0u) &&
                  m.polls_mc == m.polls_ir && m.cert_watchdog == c.uses_watchdog, "projector versus certificate");
        std::ofstream(dir.path / "unit.jots", std::ios::binary) << w->input.source;
        for (auto fmt : {ProjectFormat::Text, ProjectFormat::Markdown, ProjectFormat::Json}) {
            const bool json = fmt == ProjectFormat::Json, md = fmt == ProjectFormat::Markdown;
            const auto [rc, s] = review_cli_json(dir.path, std::wstring(L"jot.exe view unit.jots --arch both") +
                                                           (json ? L" --json" : md ? L" --markdown" : L""));
            check(!rc && s.contains(w->input.root) && s.contains(r.arches.back().unavailable_reason) &&
                      s.contains(w == &p.report ? "cap::clock_ns(" : w == &p.file ? "cap::fs_read(" : "cap::watchdog_poll(") &&
                      (json ? ProjectionJson{s}.valid() && s.contains("\"phase2_4\"") && s.contains("\"gate_op_ids\"") &&
                                  s.contains("\"sandbox_policy\"")
                            : s.contains("Capability & Watchdog Audit Table") && s.contains("```cpp") == md), "capability audit CLI");
        }
        auto run = [&](const wchar_t* flags, DWORD code, std::string_view token) {
            const auto [rc, s] = review_cli_json(dir.path, std::wstring(L"jot.exe run unit.jots --json ") + flags);
            check(rc == code && ProjectionJson{s}.valid() && s.contains("\"schema\":\"jot.run/1\"") &&
                      s.contains(std::format("\"exit_code\":{}", code)) && s.contains(token), token);
        };
        run(L"", 5, "cap.policy_denied");
        if (w == &p.report) {
            run(L"--allow stdio,clock --set N=3 --arg test", 0, "\"stdout_bytes\":16");
            for (auto flag : {L"--timeout-ms -1", L"--allow unknown", L"--set broken", L"--sandbox", L"--unknown"})
                check(review_cli_json(dir.path, std::wstring(L"jot.exe run unit.jots ") + flag).first == 1, "run usage error");
            check(review_cli_json(dir.path, L"jot.exe run missing.jots --json").first == 2, "run pipeline failure");
        } else if (w == &p.file) {
            run(L"--allow stdio,fs_read --file sample.bin --sandbox .", 0, "\"result\":\"16654208175385433931\"");
            run(L"--allow stdio,fs_read --file sample.bin", 6, "cap.sandbox_denied");
        } else {
            run(L"--allow watchdog --timeout-ms 0 --set N=3", 0, "\"tripped\":false");
            run(L"--allow watchdog --timeout-ms 5 --set N=8 --set eps=-1 --set max_iter=100000000", 7, "deadline_exceeded");
        }
    }
}

template<class T>
constexpr bool has_frequency_limit24 = requires(T cfg) { cfg.max_freq_drop_pct = 1.0; };

template<class Expect>
void review_phase24(const Phase24& p, const Phase22& prev, Expect expect) {
    expect(has_frequency_limit24<WatchdogConfig>,
           "src/jot_watchdog.hpp:42  WatchdogConfig omits the specified max_freq_drop_pct setting");
    SupervisoryWatchdog wd({60000, 200});
    const bool cancelled = std::async(std::launch::async, [&] { return wd.cancel(); }).get();
    const auto first = wd.finish();
    expect(cancelled && first.reason == WatchdogReason::ManualCancel && !wd.trip_thermal() &&
               wd.finish().elapsed_us == first.elapsed_us && wd.flag_ptr()->load() == 2,
           "src/jot_watchdog.hpp:92  cross-thread cancel or repeated finish loses the first trip");
    SupervisoryWatchdog thermal;
    expect(thermal.trip_thermal() && !thermal.cancel() && thermal.finish().reason == WatchdogReason::ThermalTrip,
           "src/jot_watchdog.hpp:79  manual cancellation replaces an earlier thermal trip");

    const TempCache dir;
    CapPolicy policy;
    policy.capture_stdio = true;
    policy.stdin_data = "abc";
    policy.cli_args = {"", "12345"};
    policy.allowed_caps = kCapArgs | kCapStdio;
    alignas(64) abi::KernelCtx ctx{};
    CapContext cap;
    cap.policy = &policy;
    cap.effective_caps = policy.allowed_caps;
    cap.ctx = &ctx;
    ctx.cap_ctx = &cap;
    std::array<char, 16> data{};
    const auto base = uint64_t(reinterpret_cast<uintptr_t>(data.data()));
    cap.region_count = ctx.region_count = 1;
    cap.regions[0] = ctx.region_bounds[0] = {uintptr_t(base), 8, true};
    expect(cap_detail::in_bounds(cap, base + 7, 1, true) && !cap_detail::in_bounds(cap, base + 7, 2, false) &&
               !cap_detail::in_bounds(cap, base, UINT64_MAX, false), "src/jot_cap_io.hpp:216  range arithmetic at the region boundary");
    {
        cap_detail::ActiveScope scope(&ctx, &cap);
        auto call = [&](uint32_t op, uint64_t a, uint64_t b, uint64_t c = 0) {
            ctx.cap_args[0] = a;
            ctx.cap_args[1] = b;
            ctx.cap_args[2] = c;
            return cap_detail::dispatch(op, &ctx);
        };
        expect(call(kOpStdioRead, base, 0) == 0 && call(kOpStdioRead, base, 2) == 2 && call(kOpStdioRead, base + 2, 4) == 1 &&
                   call(kOpStdioRead, base, 1) == 0 && std::string_view(data.data(), 3) == "abc" &&
                   cap.telemetry.io_ops == 4 && cap.telemetry.io_bytes == 3,
               "src/jot_cap_io.hpp:289  captured stdin EOF or partial-read accounting");
        expect(call(kOpArgsCopy, 0, base, 1) == 0 && call(kOpArgsCopy, 1, base, 2) == 5 &&
                   std::string_view(data.data(), 3) == "12c" && cap.telemetry.io_bytes == 5 &&
                   call(kOpArgsCopy, 2, base, 1) == kCapFailure && cap.telemetry.last_error == "cap.args_index",
               "src/jot_cap_io.hpp:334  empty, truncated or missing argument accounting");
        expect(call(kOpClockNs, 0, 0) == kCapFailure && cap.telemetry.last_error == "cap.permission_denied" &&
                   cap.telemetry.io_ops == 7, "src/jot_cap_io.hpp:253  denied operation consumes quota");
        cap.regions[0].writable = ctx.region_bounds[0].writable = false;
        expect(call(kOpStdioRead, base, 1) == kCapFailure && cap.telemetry.last_error == "cap.buffer_bounds",
               "src/jot_cap_io.hpp:289  stdin destination must be mutable");
        expect(call(kOpStdioWrite, base, 3) == 3 && cap.telemetry.stdout_captured == "12c",
               "src/jot_cap_io.hpp:271  read-only stdout source rejected");
    }
    expect(cap_detail::active().ctx == nullptr, "src/jot_cap_io.hpp:197  dispatch scope leaves stale thread state");

    const auto& report = p.report.input;
    const auto& file = p.file.input;
    const auto& solver = p.solver.input;
    auto c = verify_ir(report.ir).contract;
    policy.allowed_caps = kAllCapsMask;
    alignas(8) std::array<uint8_t, 32> out{};
    const double x = 1;
    std::array args{GA::u64(1), GA::region(&x, 1, 8), GA::region_mut(out.data(), 32, 8)};
    auto invoke = [&] { return ffi_call_wave_supervised(p.report.unit, c, args, policy); };
    const auto captured = invoke();
    expect(captured && ascii_tag24(captured->io.stdout_captured),
           "examples/cap_stdio_clock_report.jots:43  report emits binary elapsed nanoseconds instead of the section 4 ASCII tag");
    c.granted_caps ^= kCapArgs;
    expect(!invoke(), "src/jot_runtime_win64.hpp:1996  altered grant accepted by supervised ingress");
    c = verify_ir(report.ir).contract;
    args[2].count = 31;
    expect(!invoke(), "src/jot_runtime_win64.hpp:2254  short output accepted by supervised ingress");
    args[2].count = 32;
    policy.allowed_caps |= 0x80000000u;
    expect(!invoke(), "src/jot_runtime_win64.hpp:2343  unknown policy bit accepted");
    expect(!compile_unit(mutate(file, "%nread:u64 = cap.fs_read(Path, PathLen, Buf, Cap)",
                                      "%nread:u64 = cap.fs_read(Path, PathLen, Path, Cap)")),
           "src/jot_wave_compiler.hpp:2031  fs_read accepts an immutable destination");
    expect(!hybrid_accepts(mutate(report, "%n:u64 = cap.stdio_write(Out, 16)", "%n:u64 = cap.stdio_write(Out, 33)")),
           "src/jot_hybrid_verify.hpp:14024  Tier 2 accepts a length exceeding the declared report region");
    expect(!hybrid_accepts(mutate(report, "isub(%t1, %t0)", "isub(%t0, %t1)")),
           "src/jot_hybrid_verify.hpp:3281  reversed elapsed-time subtraction still verifies against t1 - t0");
    expect(!hybrid_accepts(mutate(file, "    cap.stdio_write(Out, 8)", "    cap.stdio_write(Out, 7)")),
           "src/jot_hybrid_verify.hpp:3281  seven checksum bytes verify against an eight-byte stdout contract");
    expect(!hybrid_accepts(mutate(solver, "iadd(%k, 1)", "iadd(%k, 2)")),
           "src/jot_hybrid_verify.hpp:3281  doubled Newton iteration count verifies against the sum of completed steps");
    expect(!hybrid_accepts(mutate(solver, "const.f64(0.5)", "const.f64(0.25)")),
           "src/jot_hybrid_verify.hpp:3281  quarter-scaled update verifies against the Newton recurrence");
    expect(!hybrid_accepts(mutate(solver, "bit.or(%conv, %wd)", "bit.and(%conv, %wd)")),
           "src/jot_hybrid_verify.hpp:17018  supervisor trip fails to end a nonconverging Newton loop");

    // Preserve the loop, switch and helper computations. Clock calls have
    // observable telemetry even when their return value is discarded.
    auto clock_variant = [&](const Example& original, std::string_view anchor, std::span<const GA> inputs,
                             uint64_t value, uint64_t calls) {
        auto src = original.source;
        src.replace(src.find("@cap.grant(none)"), std::strlen("@cap.grant(none)"), "@cap.grant(clock)");
        src.insert(src.find(anchor), "cap.clock_ns()\n      ");
        if (&original == &prev.module.input) {
            src.replace(src.find("max_depth=2"), 11, "max_depth=3");
            src.replace(src.find("stack_bound(64)"), 15, "stack_bound(128)");
            src.replace(src.find("stack_bound(128)", src.find("@fn score_packet")), 16, "stack_bound(256)");
        } else {
            src.insert(src.find("preserve(win64"), "save(rbx, rsi, rdi, r12, r13, r14, r15) ");
            src.insert(src.find("code.dsb_align"), "abi.spill_frame(auto, max_scratch=256)\n  ");
        }
        const auto ir = parse(src);
        const auto k = compile_unit(ir);
        if (!k) return false;
        const auto cert = certify_unit(ir, k->code);
        const auto contract = verify_ir(ir).contract;
        if (!cert.verified || !cert.uses_cap_gate) return false;
        const auto unit = load_verified_unit(k->code, cert, generic_abi, contract.min_align);
        if (!unit) return false;
        CapPolicy clock_policy;
        clock_policy.allowed_caps = kCapClock;
        const auto res = ffi_call_wave_supervised(*unit, contract, inputs, clock_policy);
        return res && res->io.last_error.empty() && res->io.io_ops == calls && res->value.gpr_bits == value;
    };
    const std::array<ByteOp22, 3> ops{{{0, 0, 4}, {1, 0, 5}, {0, 0, 9}}};
    const std::array eval_args{GA::u64(ops.size()), GA::region(ops.data(), ops.size(), 8), GA::i64(1)};
    expect(clock_variant(prev.eval.input, "%a0:", eval_args, 9, 2),
           "src/jot_wave_compiler.hpp:3503  gate in a loop switch arm loses values or executes on the wrong arm");
    const std::array<Packet22, 2> packets{{{1, 2, 3}, {4, 5, 6}}};
    const std::array mod_args{GA::u64(2), GA::region(packets.data(), 2, 8), GA::u64(7)};
    const auto reference = require(ffi_call_wave_generic(prev.module.unit, verify_ir(prev.module.input.ir).contract, mod_args));
    expect(clock_variant(prev.module.input, "%a:u64 =", mod_args, reference.gpr_bits, 4),
           "src/jot_wave_compiler.hpp:3476  nested @fn clock calls lose the hidden context or live arguments");

    const auto view = require(project_unit(solver.ir, {ProjectArch::Both}));
    const auto json = render_projection(view, ProjectFormat::Json);
    expect(!json.contains("\"slot_bytes\": 8"),
           "src/jot_projector.hpp:2012  watchdog-only JSON reports an eight-byte dispatch slot without a gate");
    expect(!view.pseudocode.contains("JOT-HYBRID/7"),
           "src/jot_projector.hpp:662  watchdog pseudocode attributes bounds proofs to obsolete JOT-HYBRID/7");
    expect(!view.pseudocode.contains("enforced per call by ffi_call_wave_generic"),
           "src/jot_projector.hpp:662  watchdog audit names generic ingress although it refuses capability units");

    std::ofstream(dir.path / "solver.jots", std::ios::binary) << solver.source;
    auto usage = [&](const wchar_t* flag) {
        return review_cli_json(dir.path, std::wstring(L"jot.exe run solver.jots --set N=1 ") + flag).first == 1;
    };
    expect(usage(L"--allow watchdog --set eps="),
           "src/jot_main.cpp:1915  empty floating-point override silently becomes zero");
    expect(usage(L"--allow watchdog --set max_iter=-1"),
           "src/jot_main.cpp:1919  negative unsigned iteration limit silently becomes UINT64_MAX");
    expect(usage(L"--allow none,watchdog"),
           "src/jot_main.cpp:1416  --allow accepts none combined with a capability");
    expect(usage(L"--allow watchdog,watchdog"),
           "src/jot_main.cpp:1419  --allow accepts duplicate capability tokens");
    expect(usage(L"--allow watchdog,,"),
           "src/jot_main.cpp:1416  --allow silently skips empty capability tokens");
    expect(usage(L"--allow watchdog --set max_iter=not_a_number"),
           "src/jot_main.cpp:1925  nonnumeric iteration limit accepted");
}

// 29. Decode the public file formats independently of the emitter's layout helpers.
using Format25 = aot::Format;
aot::EmitInput input25(const WaveUnit& w) {
    const auto& e = w.entry;
    return {aot::Arch::X86_64, e.unit_name, &w.input.ir, verify_ir(w.input.ir).contract, e.code,
            e.ir_root, e.cert.sha256_code, e.cert.cert_digest, std::string(kCertSchema), "JOT-HYBRID/8",
            e.cert.verified && e.hybrid.verified};
}

struct Image25 {
    std::string_view bytes;
    explicit Image25(View v) : bytes(reinterpret_cast<const char*>(v.data()), v.size()) {}
    template<class T> T get(size_t off) const {
        check(off <= bytes.size() && sizeof(T) <= bytes.size() - off, "artifact field bounds");
        T v;
        std::memcpy(&v, bytes.data() + off, sizeof(v));
        return v;
    }
    uint16_t u16(size_t off) const { return get<uint16_t>(off); }
    uint32_t u32(size_t off) const { return get<uint32_t>(off); }
    uint64_t u64(size_t off) const { return get<uint64_t>(off); }
    std::string_view name(size_t off) const {
        const auto end = bytes.find('\0', off);
        check(end != bytes.npos, "terminated artifact name");
        return bytes.substr(off, end - off);
    }
    std::string_view coff(bool dll, const std::vector<std::string>& exports) const {
        const size_t h = dll ? u32(60) + 4u : 0;
        if (dll) check(u16(0) == 0x5a4d && u32(h - 4) == 0x4550 && u16(h + 20) == 0x20b &&
                       (u16(h + 90) & 0x160) == 0x160, "PE32+ ASLR, high entropy and NX");
        check(u16(h) == 0x8664 && u16(h + 2) >= 3, "COFF AMD64");
        const size_t text = h + 20 + u16(h + 16), ro = text + 40, cert = ro + 40;
        check(name(text) == ".text" && name(ro) == ".rdata" && bytes.substr(cert, 8) == ".jotcert" &&
              (u32(cert + 36) & 0xe0000000u) == 0x40000000, "COFF sections and read-only provenance");
        if (dll) {
            auto file = [&](size_t p) { return size_t(u32(p)) - u32(ro + 12) + u32(ro + 20); };
            const auto dir = file(h + 132);
            check(u32(dir + 20) == 3 && u32(dir + 24) == 3, "PE export count");
            for (size_t i = 0; i < 3; ++i)
                check(name(file(file(dir + 32) + i * 4)) == exports[i] && u16(file(dir + 36) + i * 2) == i,
                      "sorted PE names and ordinals");
        } else {
            const size_t count = u16(text + 32);
            check(count == 2 || count == 3, "COFF RIP fixups");
            for (size_t r = u32(text + 24); r < u32(text + 24) + count * 10; r += 10)
                check(u16(r + 8) == 4 && u32(r + 4) < u32(12) && u32(r) + 4 <= u32(text + 16) &&
                      u16(u32(8) + 18 * u32(r + 4) + 12) == 2, "COFF REL32 into .rdata");
        }
        return bytes.substr(u32(cert + 20), u32(cert + 16));
    }
    std::string_view elf(bool so, bool arm, const std::vector<std::string>& exports) const {
        check(u32(0) == 0x464c457f && u16(4) == 0x102 && u16(16) == (so ? 3 : 1) &&
              u16(18) == (arm ? 183 : 62) && u16(58) == 64, "little-endian ELF64 machine and type");
        auto sh = [&](size_t i) { check(i < u16(60), "section index"); return u64(40) + i * 64; };
        auto data = [&](size_t s) { return u64(s + 24); };
        auto section = [&](std::string_view n) -> size_t {
            for (size_t i = 1; i < u16(60); ++i)
                if (name(data(sh(u16(62))) + u32(sh(i))) == n) return sh(i);
            throw std::runtime_error(std::string(n));
        };
        const auto note = section(".note.jot.cert"), sym = section(so ? ".dynsym" : ".symtab");
        check(u32(note + 4) == 7 && u64(note + 8) == 2 && name(data(note) + 12) == "JOT" &&
              u64(section(".text") + 8) == 6 && u64(sym + 56) == 24, "ELF note, RX text and symbols");
        const auto strings = data(sh(u32(sym + 40)));
        for (const auto& e : exports) {
            bool found = false;
            for (size_t i = u32(sym + 44); i < u64(sym + 32) / 24; ++i) {
                const auto p = data(sym) + 24 * i;
                if (name(strings + u32(p)) == e && (get<uint8_t>(p + 4) >> 4) == 1 && u16(p + 6)) found = true;
            }
            check(found, e);
        }
        if (so) {
            const auto hash = section(".hash");
            check(u32(hash + 4) == 5 && sh(u32(hash + 40)) == sym && u32(data(hash)) &&
                  u32(data(hash) + 4) == u64(sym + 32) / 24, "ELF SYSV hash");
            bool stack = false, dyn = false, rx = false, ro = false;
            for (size_t i = 0; i < u16(56); ++i) {
                const auto p = u64(32) + i * u16(54);
                stack |= u32(p) == 0x6474e551 && u32(p + 4) == 6;
                dyn |= u32(p) == 2 && u64(p + 8) == data(section(".dynamic"));
                rx |= u32(p) == 1 && u32(p + 4) == 5;
                ro |= u32(p) == 1 && u32(p + 4) == 4;
            }
            check(stack && dyn && rx && ro, "ELF load map and non-executable stack");
        } else {
            check(!u64(section(".note.GNU-stack") + 8), "non-executable object stack");
            if (!arm) {
                const auto rel = section(".rela.text");
                check((u64(rel + 32) == 48 || u64(rel + 32) == 72) && sh(u32(rel + 40)) == sym && sh(u32(rel + 44)) == section(".text"),
                      "ELF text relocation table");
                for (auto p = data(rel); p < data(rel) + u64(rel + 32); p += 24)
                    check(u32(p + 8) == 2 && u64(p + 16) == uint64_t(-4) &&
                          sh(u16(data(sym) + u32(p + 12) * 24 + 6)) == section(".rodata"), "PC32 S-4-P");
            }
        }
        return bytes.substr(data(note), u64(note + 32));
    }
};

struct Library25 {
#ifdef _WIN32
    static constexpr auto format = Format25::PeDll;
    HMODULE handle;
    explicit Library25(const fs::path& path) : handle(LoadLibraryW(path.c_str())) {}
    ~Library25() { if (handle) FreeLibrary(handle); }
#else
    static constexpr auto format = Format25::ElfSo;
    void* handle;
    explicit Library25(const fs::path& path) : handle(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {}
    ~Library25() { if (handle) dlclose(handle); }
#endif
    Library25(const Library25&) = delete;
    Library25& operator=(const Library25&) = delete;
    template<class T> T symbol(const std::string& n) const {
        check(handle != nullptr, "load standalone native library");
#ifdef _WIN32
        const auto p = GetProcAddress(handle, n.c_str());
#else
        const auto p = dlsym(handle, n.c_str());
#endif
        check(p != nullptr, n);
        return std::bit_cast<T>(p);
    }
};

void live25(const aot::EmitInput& in, const ExecutableUnit& exe, View bytes) {
    const TempCache dir;
    const auto path = dir.path / (Library25::format == Format25::PeDll ? "qa.dll" : "qa.so");
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    const Library25 lib(path);
    const auto sym = "jot_" + in.unit_name;
    check(!std::memcmp(lib.symbol<const void*>(sym + "_cert_digest"), in.cert_digest.data(), 32) &&
          !std::memcmp(lib.symbol<const void*>(sym + "_ir_root"), in.ir_root.data(), 32), "live provenance");
    auto native = [&](std::initializer_list<GA> args) { return require(ffi_call_wave_generic(exe, in.contract, args)); };
    for (size_t n : {0, 1, 7, 17}) {
        const auto count = GA::u64(n);
        if (in.unit_name == "dot_f64") {
            alignas(64) double a[20]{}, b[20]{};
            for (size_t i = 0; i < n; ++i) a[i] = double(i) - 3.25, b[i] = 1.0 / double(i + 1);
            const auto fn = lib.symbol<double (*)(uint64_t, const double*, const double*)>(sym);
            check(std::bit_cast<uint64_t>(fn(n, a, b)) == native({count, GA::region(a, n, 64), GA::region(b, n, 64)}).xmm0_bits, sym);
        } else if (in.unit_name == "vec3_scale_aos") {
            alignas(64) Vec3QA a[17]{}, b[17]{};
            for (size_t i = 0; i < n; ++i) a[i] = b[i] = {float(i), -2, 3.5f};
            const auto fn = lib.symbol<float (*)(uint64_t, Vec3QA*, float, float, float, float)>(sym);
            const auto ref = native({count, GA::region_mut(b, n), GA::f32(-2), GA::f32(3), GA::f32(.25f), GA::f32(-1)});
            check(std::bit_cast<uint32_t>(fn(n, a, -2, 3, .25f, -1)) == ref.xmm0_bits && !std::memcmp(a, b, sizeof(a)), sym);
        } else if (in.unit_name == "eval_bytecode_switch") {
            ByteOp22 ops[17]{};
            for (size_t i = 0; i < n; ++i) ops[i] = {uint32_t(i % 6), 0, int64_t(i) - 4};
            const auto fn = lib.symbol<int64_t (*)(uint64_t, const ByteOp22*, int64_t)>(sym);
            check(uint64_t(fn(n, ops, -13)) == native({count, GA::region(ops, n, 8), GA::i64(-13)}).gpr_bits, sym);
        } else if (in.unit_name == "modular_hash_pipeline") {
            Packet22 pk[17]{};
            for (size_t i = 0; i < n; ++i) pk[i] = {uint32_t(i), 23, ~i};
            const auto fn = lib.symbol<uint64_t (*)(uint64_t, const Packet22*, uint64_t)>(sym);
            check(fn(n, pk, 37) == native({count, GA::region(pk, n, 8), GA::u64(37)}).gpr_bits, sym);
        } else {
            alignas(64) uint64_t a[17]{}, b[17]{};
            for (size_t i = 0; i < n; ++i) a[i] = b[i] = (19 - i) % 7;
            const auto fn = lib.symbol<uint64_t (*)(uint64_t, uint64_t*)>(sym);
            check(fn(n, a) == native({count, GA::region_mut(b, n, 64)}).gpr_bits && !std::memcmp(a, b, sizeof(a)), sym);
        }
    }
}

void test_aot25(const Phase21& p, const Phase22& q, const StdlibKernels& k, const Phase24& caps) {
    auto exercise = [](aot::EmitInput in, const ExecutableUnit& exe) {
        const auto sym = "jot_" + in.unit_name;
        const std::vector<std::string> names{sym, sym + "_cert_digest", sym + "_ir_root"};
        const auto c = require(aot::emit_c_header(in)), rs = require(aot::emit_rust_ffi(in));
        check(c == require(aot::emit_c_header(in)) && rs == require(aot::emit_rust_ffi(in)) &&
              c.contains("extern \"C\"") && rs.contains("unsafe extern \"C\"") && c.contains(sym + "(") &&
              rs.contains("pub fn " + sym + "(") && c.contains(to_hex(in.cert_digest)) && rs.contains(to_hex(in.ir_root)), sym);
        auto emit = [&](Format25 fmt) {
            const auto out = require(aot::emit_binary(in, fmt));
            check(out.exports == names && out.bytes == require(aot::emit_binary(in, fmt)).bytes, "deterministic native artifact");
            const Image25 img(out.bytes);
            const auto rec = fmt == Format25::PeDll || fmt == Format25::CoffObj
                ? img.coff(fmt == Format25::PeDll, names) : img.elf(fmt == Format25::ElfSo, in.arch == aot::Arch::Arm64, names);
            check(rec.contains("JOT-AOT/1") && rec.contains(in.cert_schema) && rec.contains(to_hex(in.cert_digest)) &&
                  rec.contains(to_hex(in.ir_root)) && rec.contains(to_hex(in.sha256_code)), "section-local provenance");
            if (fmt == Library25::format) live25(in, exe, out.bytes);
        };
        for (auto fmt : {Format25::CoffObj, Format25::PeDll, Format25::ElfObj, Format25::ElfSo}) emit(fmt);
        const auto arm = require(compile_arm64_unit(*in.ir));
        const auto cert = verify_arm64_unit(arm, in.ir_root);
        in.arch = aot::Arch::Arm64;
        in.code = arm.code;
        in.cert_schema = cert.extended ? "JOT-ARM64-CERT/2" : "JOT-ARM64-CERT/1";
        in.hybrid_schema.clear();
        in.sha256_code = cert.sha256_code;
        in.cert_digest = cert.cert_digest;
        in.verified = cert.verified && cert.diagnostics.empty();
        emit(Format25::ElfObj);
    };
    for (auto w : {&p.dot, &p.vec, &q.eval, &q.module}) exercise(input25(*w), w->unit);
    const auto& s = k.unit(StdlibId::Sort);
    exercise({aot::Arch::X86_64, s.contract.unit, &s.ir, s.contract, s.kernel.code, s.merkle, s.cert.sha256_code,
              s.cert.cert_digest, std::string(kCertSchema), "JOT-HYBRID/8", s.cert.verified && s.hybrid.verified}, s.exe);
    auto reject = [](const aot::EmitInput& in, std::string_view reason) {
        const auto r = aot::emit_binary(in, Format25::PeDll);
        check(!r && r.error().contains(reason), reason);
    };
    const auto good = input25(p.dot);
    auto bad = good;
    bad.verified = false;
    reject(bad, "aot.unverified_unit");
    reject(input25(caps.report), "aot.requires_pure_unit");
    bad = good;
    bad.sha256_code[0] ^= 1;
    reject(bad, "aot.code_digest_mismatch");
    bad = good;
    bad.ir_root[0] ^= 1;
    reject(bad, "aot.ir_root_mismatch");
    bad = good;
    bad.arch = aot::Arch::Arm64;
    reject(bad, "aot.unsupported_format");
}

// 30. Marshal the C arguments independently, keeping an observable emulator state.
void preserved25(const Arm64EmuState& s) {
    check(s.sp == kArm64SpCanary && s.x[30] == kArm64LrCanary, "AAPCS64 sp and lr");
    for (unsigned i = 19; i <= 29; ++i) check(s.x[i] == arm64_gpr_canary(i), "AAPCS64 x19..29");
    for (unsigned i = 8; i <= 15; ++i)
        for (unsigned j = 0; j < 2; ++j) check(s.v[i][j] == arm64_vec_canary(i, j), "AAPCS64 d8..15");
}

Arm64Certificate certified25(const Arm64CompiledUnit& u, const UnitIR& ir) {
    const auto c = verify_arm64_unit(u, merkle_root(ir));
    check(c.verified && c.diagnostics.empty() && arm64_certificate_intact(c) && c.sha256_code == sha256(u.code) &&
          c.listing.size() == u.provenance.size() && 4 * c.listing.size() == u.code.size(), u.unit_name);
    for (size_t i = 0; i < c.listing.size(); ++i)
        check(c.listing[i].offset == 4 * i && u.provenance[i].pc_offset == 4 * i &&
              c.listing[i].mnemonic == u.provenance[i].asm_desc, u.unit_name + " disassembly");
    return c;
}

void generic25(const UnitIR& ir, const ExecutableUnit& exe, std::initializer_list<GA> args) {
    const auto u = require(compile_arm64_unit(ir));
    const auto cert = certified25(u, ir);
    const auto contract = verify_ir(ir).contract;
    check(u.generic && args.size() == u.params.size(), u.unit_name);
    Arm64EmuState state;
    std::vector<Arm64MemRegion> mem;
    size_t g = 0, f = 0;
    for (const auto& a : args) {
        if (a.elem_size) {
            const auto base = arm64_region_base(mem.size());
            state.x[g++] = base;
            mem.push_back({"arg", base, arm_bytes(reinterpret_cast<const uint8_t*>(a.raw), a.elem_size * a.count),
                           a.kind == GA::Kind::RegionMut});
        } else if (a.kind == GA::Kind::ScalarF32 || a.kind == GA::Kind::ScalarF64) {
            state.v[f++] = {uint32_t(a.raw), uint32_t(a.raw >> 32), 0, 0};
        } else state.x[g++] = a.raw;
    }
    const auto steps = emulate_arm64(u.code, cert, state, mem);
    if (!steps) throw std::runtime_error(u.unit_name + ": " + steps.error().message);
    preserved25(state);
    const auto ref = require(ffi_call_wave_generic(exe, contract, args));
    const uint64_t fp = state.v[0][0] | (uint64_t(state.v[0][1]) << 32);
    check(contract.ret_type == "void" || (contract.ret_type == "f32" ? uint32_t(ref.xmm0_bits) == uint32_t(fp) :
          contract.ret_type == "f64" ? ref.xmm0_bits == fp : ref.gpr_bits == state.x[0]), u.unit_name + " result");
    size_t i = 0;
    for (const auto& a : args) if (a.elem_size) {
        const auto& data = mem.at(i++).data;
        check(data.empty() || !std::memcmp(data.data(), reinterpret_cast<const void*>(a.raw), data.size()), u.unit_name + " region");
    }
}

void negative25(const Phase22& q, const Phase24& caps) {
    const auto& ir = q.module.input.ir;
    const auto u = require(compile_arm64_unit(ir));
    const auto c = certified25(u, ir);
    auto reject = [&](size_t off, uint32_t word, std::string_view code) {
        auto bad = u;
        check(off + 4 <= bad.code.size(), "instruction boundary");
        std::memcpy(bad.code.data() + off, &word, 4);
        const auto r = verify_arm64_unit(bad, merkle_root(ir));
        check(!r.verified && std::ranges::any_of(r.diagnostics, [&](const auto& d) { return d.code == code; }), code);
    };
    reject(0, 0xd10023ff, "abi.frame_unaligned"); // sub sp,sp,#8
    const auto call = std::ranges::find_if(c.listing, [&](const auto& d) {
        return d.flow == Arm64Flow::Call && d.offset >= u.spans.at(1).offset;
    });
    check(call != c.listing.end(), "nested module call");
    reject(call->offset, 0xf97fffe0, "abi.stack_oob"); // ldr x0,[sp,#32760]
    reject(call->offset, call->word + 1, "cfi.arm64_call_target");
    const auto span = std::ranges::find_if(u.spans, [&](const auto& s) {
        return s.offset <= call->offset && call->offset < s.offset + s.size;
    });
    check(span != u.spans.end(), "caller span");
    reject(call->offset, 0x94000000u | (((span->offset - call->offset) >> 2) & 0x03ffffffu), "cfi.arm64_call_cycle");
    for (auto w : caps.all()) check(!compile_arm64_unit(w->input.ir), "no ARM64 capability lowering");
}

void test_arm25(const Example& dot, const ExecutableUnit& dot_unit, const WaveSuite& wave, const AotFixture& nt,
                const Phase21& p, const Phase22& q, const StdlibKernels& k, const Phase24& caps) {
    auto leaf = [](const Example& e, const ExecutableUnit& exe) {
        const auto u = require(compile_arm64_unit(e.ir));
        const auto c = certified25(u, e.ir);
        const auto kernel = require(compile_unit_arm64(e.ir));
        check(!u.generic && u.code == kernel.code, u.unit_name);
        for (size_t n : {0, 7, 33}) arm_parity(kernel, c, exe, n);
    };
    leaf(dot, dot_unit);
    leaf(nt.input, nt.unit);
    for (auto w : {&wave.axpy, &wave.clamp, &wave.dot, &wave.spmv}) leaf(w->input, w->unit);
    auto run = [](const WaveUnit& w, std::initializer_list<GA> args) { generic25(w.input.ir, w.unit, args); };
    for (size_t n : {0, 1, 7, 17}) {
        alignas(64) double a[4][24]{}, out[10]{};
        Vec3QA v[17]{};
        EvalQA e[17]{};
        ByteOp22 ops[17]{};
        Packet22 pk[17]{};
        uint8_t bytes[17]{};
        alignas(64) uint64_t keys[17]{};
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < 4; ++j) a[j][i] = double(i + 3 * j) / 7 - 1;
            v[i] = {float(i), 3, -2};
            e[i] = {uint8_t(i % 2), {}, a[0][i]};
            ops[i] = {uint32_t(i % 7), 0, int64_t(i) - 3};
            pk[i] = {uint32_t(i), 42, ~i};
            keys[i] = i / 2;
            bytes[i] = uint8_t(i * 79);
        }
        const auto count = GA::u64(n);
        auto x = [&](size_t i) { return GA::region(a[i], n, 64); };
        run(p.dot, {count, x(0), x(1)});
        run(p.norm, {count, x(0)});
        run(p.vec, {count, GA::region_mut(v, n), GA::f32(-2), GA::f32(.5f), GA::f32(-3), GA::f32(1)});
        run(p.sum, {count, GA::region(e, n)});
        run(p.hash, {count, GA::region(bytes, n)});
        run(q.search, {count, GA::region(keys, n, 8), GA::u64(3)});
        run(q.eval, {count, GA::region(ops, n, 8), GA::i64(INT64_MIN)});
        run(q.module, {count, GA::region(pk, n, 8), GA::u64(17)});
        run(q.spill, {count, x(0), x(1), x(2), x(3), GA::region_mut(out, 10, 8)});
    }
    auto lib = [&](StdlibId id, std::initializer_list<GA> args) {
        const auto& u = k.unit(id);
        generic25(u.ir, u.exe, args);
    };
    auto arena = require(ScopedVaArena::reserve(8 << 20));
    auto scope = arena.enter_scope();
    auto vec = require(JotVecU64::create(arena, k, 4));
    auto map = require(JotHashMapU64::create(arena, k, 4));
    auto hdr = require(arena.alloc<RingHdrU64>(1));
    auto buf = require(arena.alloc<uint64_t>(4, 64, kRingMaxCap));
    hdr[0] = {3, 3};
    alignas(64) uint64_t keys[]{9, 1, UINT64_MAX, 1, 7}, values[]{2, 4, 6, 8, 10};
    const auto cap = GA::u64(4), n = GA::u64(5), in = GA::region(keys, 5, 64), out = GA::region_mut(values, 5, 64);
    lib(StdlibId::Vec, {cap, vec.header_slice().as_exclusive_arg(), vec.data_slice().as_exclusive_arg(), n, in, GA::u64(2)});
    lib(StdlibId::Str, {n, GA::region("abcab", 5), GA::u64(2), GA::region("ca", 2)});
    lib(StdlibId::HashMap, {cap, map.table_slice().as_exclusive_arg(), n, in, out, GA::u64(0)});
    lib(StdlibId::RingBuf, {cap, hdr.as_exclusive_arg(), buf.as_exclusive_arg(), n, out, GA::u64(0)});
    lib(StdlibId::Sort, {n, GA::region_mut(keys, 5, 64)});
    negative25(q, caps);
}

// 31. Use the same bench run as suites 22, 25 and 28.
std::string file25(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>{f}, {});
}

void test_cli25(const Phase21& p, const Phase22& q, const StdlibKernels& k, const Phase24& caps,
                const GemmFixture& gemm, std::string_view bench) {
    const TempCache dir;
    const auto source = dir.path / "unit.jots";
    std::ofstream(source, std::ios::binary) << p.vec.input.source;
    const auto in = input25(p.vec);
    for (auto fmt : {Format25::CoffObj, Format25::PeDll, Format25::ElfObj, Format25::ElfSo}) {
        const std::string name = aot::format_name(fmt);
        const auto [rc, json] = review_cli_json(dir.path, L"jot.exe build unit.jots --json --format " +
            std::wstring(name.begin(), name.end()) + L" -o artifact --emit-c-header api.h --emit-rs api.rs");
        const auto bin = require(aot::emit_binary(in, fmt));
        check(!rc && ProjectionJson{json}.valid() && json.contains("jot.build/1") && json.contains("BUILT") &&
              json.contains(to_hex(in.cert_digest)) && json.contains(to_hex(in.ir_root)) &&
              file25(dir.path / "artifact") == Image25(bin.bytes).bytes && file25(dir.path / "api.h") == require(aot::emit_c_header(in)) &&
              file25(dir.path / "api.rs") == require(aot::emit_rust_ffi(in)), "jot build CLI / API agreement");
    }
    const auto [status, built] = review_cli_json(dir.path, L"jot.exe build unit.jots --format elf-obj --arch arm64 -o arm.o --json");
    const auto arm = require(compile_arm64_unit(p.vec.input.ir));
    check(!status && ProjectionJson{built}.valid() && built.contains(to_hex(certified25(arm, p.vec.input.ir).cert_digest)) &&
          uint8_t(file25(dir.path / "arm.o").at(18)) == 183, "AArch64 CLI object");
    const auto start = bench.find("\"phase2_5\":{");
    check(start != bench.npos, "phase2_5 benchmark");
    const auto s = bench.substr(start);
    for (auto field : {"\"live_units\":5,\"live_passed\":5", "\"artifacts_total\":35,\"artifacts_passed\":35",
                       "\"temp_dir_removed\":true", "\"pure_units\":20,\"generic_units\":14,\"template_units\":6",
                       "\"tcb_verified\":20,\"parity_passed\":20", "\"passed\":true"})
        check(s.contains(field), field);
    auto count = [&](std::string_view token) {
        size_t n = 0;
        for (size_t i = s.find(token); i != s.npos; i = s.find(token, i + token.size())) ++n;
        return n;
    };
    check(!s.contains("\"passed\":false") && count("\"loaded\":true") == 5 && count("\"cert_digest_export_ok\":true") == 5 &&
          count("\"ir_root_export_ok\":true") == 5 && count("\"tcb_diagnostics\":0") == 20 && count("\"mismatches\":0") == 20 &&
          count("\"callee_saved_intact\":true") == 20 && !s.contains("\"compared\":0,"), "bench execution evidence");
    auto view = [&](const UnitIR& ir, bool available) {
        std::ofstream(source, std::ios::binary) << format_jots(ir);
        const auto [rc, json] = review_cli_json(dir.path, L"jot.exe view unit.jots --arch both --json");
        check(!rc && ProjectionJson{json}.valid() && json.contains("x86_64") && json.contains("arm64"), "both architectures");
        if (available) {
            const auto u = require(compile_arm64_unit(ir));
            const auto digest = to_hex(certified25(u, ir).cert_digest);
            check(json.contains(digest) && json.contains("wave_ssa.generic") && json.contains("\"emulator\": \"PASS") &&
                  s.contains(digest), u.unit_name + " live ARM64 evidence");
        } else {
            const auto r = require(project_unit(ir, {ProjectArch::Both}));
            check(!r.arches.back().available && !r.arches.back().unavailable_reason.empty() &&
                  json.contains(r.arches.back().unavailable_reason), "CLI ARM64 unavailability");
        }
    };
    for (auto w : p.all()) view(w->input.ir, true);
    for (auto w : q.all()) view(w->input.ir, true);
    for (const auto& u : k.units) view(u.ir, true);
    view(gemm.input.ir, false);
    for (auto w : caps.all()) view(w->input.ir, false);
}


// Deliberately inconsistent emitter inputs are never loaded. Instruction probes run
// only in the architectural emulator, after independent TCB verification.
template<class Expect>
void review_phase25(const Example& dot, const Phase21& p, const Phase22& q, const Phase24& caps,
                    std::string_view bench, Expect expect) {
    const auto good = input25(p.dot);
    auto rejected = [](const aot::EmitInput& in) {
        return !aot::emit_binary(in, Format25::ElfObj) && !aot::emit_c_header(in) && !aot::emit_rust_ffi(in);
    };
    auto in = good;
    in.cert_digest = {};
    expect(rejected(in), "src/jot_aot_emit.hpp:243  missing certificate digest accepted");
    in = good;
    in.ir = &p.norm.input.ir;
    expect(rejected(in), "src/jot_aot_emit.hpp:247  IR substitution accepted");
    in = good;
    in.hybrid_schema.clear();
    expect(rejected(in), "src/jot_aot_emit.hpp:251  x86 emission permits missing hybrid provenance");
    in = good;
    in.cert_schema = "JOT-ARM64-CERT/2";
    expect(rejected(in), "src/jot_aot_emit.hpp:250  x86 artifacts accept an ARM64 certificate schema");
    in = good;
    in.cert_schema += " */ broken /*";
    const auto unsafe_header = aot::emit_c_header(in);
    expect(!unsafe_header || !unsafe_header->contains("*/ broken /*"),
           "src/jot_aot_emit.hpp:1517  schema text can terminate the generated C provenance comment");
    in = good;
    in.contract.ret_type = "u64";
    expect(rejected(in), "src/jot_aot_emit.hpp:265  changed return ABI accepted with unchanged IR and certificate");
    in = input25(caps.report);
    in.contract.granted_caps = 0;
    expect(rejected(in), "src/jot_aot_emit.hpp:227  clearing the contract mask bypasses the pure-unit check despite attached capability IR");
    // Use an actual word-aligned AArch64 body so code-size validation cannot mask an invalid target.
    const auto d = require(compile_arm64_unit(p.dot.input.ir));
    const auto c = certified25(d, p.dot.input.ir);
    in = {static_cast<aot::Arch>(99), good.unit_name, good.ir, good.contract, d.code, good.ir_root,
          c.sha256_code, c.cert_digest, c.extended ? "JOT-ARM64-CERT/2" : "JOT-ARM64-CERT/1", "", c.verified};
    expect(!aot::emit_binary(in, Format25::ElfObj), "src/jot_aot_emit.hpp:1495  invalid architecture silently selects AArch64");
    // Isolate marshaling from input validation. Inspect the thunks without executing synthetic signatures.
    {
        using namespace aot::detail;
        Plan plan;
        plan.params.resize(7);
        auto thunk = [&](bool sysv) { return build_text_x64(plan, good.code, sysv, false).bytes; };
        const auto ints = thunk(true);
        expect(Image25(ints).bytes.contains("\x48\x8b\x45\x10"),
               "src/jot_aot_emit.hpp:487  seventh SysV integer missing from rbp+16");
        plan.params[1].cls = PClass::F64;
        plan.params[1].norm = ScalarTy::F64;
        plan.params[3].cls = PClass::F32;
        plan.params[3].norm = ScalarTy::F32;
        const auto win = thunk(false), sys = thunk(true);
        const auto x = Image25(win).bytes, y = Image25(sys).bytes;
        expect(x.contains("\xc4\xe1\xf9\x7e\xc8") && x.contains("\xc5\xf9\x7e\xd8") &&
               x.contains("\x48\x8b\x45\x30") && x.contains("\x48\x8b\x45\x38") && x.contains("\x48\x8b\x45\x40"),
               "src/jot_aot_emit.hpp:479  Win64 mixed FP positions or stack slots 5 through 7 differ");
        expect(y.contains("\xc4\xe1\xf9\x7e\xc0") && y.contains("\xc5\xf9\x7e\xc8") && !y.contains("\x48\x8b\x45\x10"),
               "src/jot_aot_emit.hpp:491  SysV mixed arguments do not use independent integer and FP sequences");
    }
    const auto enum_in = input25(p.sum);
    const auto h = aot::emit_c_header(enum_in), rs = aot::emit_rust_ffi(enum_in);
    expect(h && rs && h->contains("offsetof(EvalItem, payload) == 8") && rs->contains("pub union EvalItem_Payload") &&
           rs->contains("offset_of!(EvalItem, payload) == 8"), "src/jot_aot_emit.hpp:1588  tagged payload layout differs between C and Rust");

    const TempCache dir;
    const auto source = dir.path / "unit.jots";
    auto build = [&](const std::wstring& flags) {
        return review_cli_json(dir.path, L"jot.exe build unit.jots --no-cache --json " + flags);
    };
    auto layout = [&](std::string_view fields, std::string_view c_dup, std::string_view rs_dup) {
        auto ir = mutate(p.dot.input, "@cap.grant(none)", std::format(
            "@cap.grant(none)\n@type struct Record {{\n{}\n  layout size=8 align=8\n}}", fields));
        std::ofstream(source, std::ios::binary) << format_jots(ir);
        const auto [rc, doc] = build(L"--format coff -o records.obj --emit-c-header records.h --emit-rs records.rs");
        if (rc) return rc == 2 && doc.contains("REJECTED");
        const auto header = file25(dir.path / "records.h"), rust = file25(dir.path / "records.rs");
        return !header.empty() && !rust.empty() && (c_dup.empty() || !header.contains(c_dup)) && (rs_dup.empty() || !rust.contains(rs_dup));
    };
    expect(layout("  field class:u32 @offset(0)\n  field class_:u32 @offset(4)", "class_;\n    uint32_t class_;",
                  "class_: u32,\n    pub class_: u32,"),
           "src/jot_aot_emit.hpp:1414  escaping class collides with class_ in C and Rust structs");
    expect(layout("  field _jot_pad0:u32 @offset(4)", "_jot_pad0[4];\n    uint32_t _jot_pad0;", "_jot_pad0: [u8; 4],\n    pub _jot_pad0:"),
           "src/jot_aot_emit.hpp:1413  synthesized padding collides with a declared _jot_pad0 field");
    expect(layout("  field co_await:u64 @offset(0)", "uint64_t co_await;", ""),
           "src/jot_aot_emit.hpp:1293  unescaped co_await field makes the C++23 header ill-formed");
    expect(layout("  field _:u64 @offset(0)", "", "pub _: u64"),
           "src/jot_aot_emit.hpp:1310  Rust struct field emitted as the reserved underscore identifier");

    const auto& module = q.module.input;
    auto accepts = [](const UnitIR& ir) {
        const auto u = compile_arm64_unit(ir);
        return u && verify_arm64_unit(*u, merkle_root(ir)).verified;
    };
    expect(!accepts(mutate(dot, "@cap.grant(none)", "@cap.grant(stdio)")),
           "src/jot_arm64_wave_compiler.hpp:2149  template dispatch skips the capability grant check");
    expect(!accepts(mutate(module, "max_depth=2", "max_depth=1")),
           "src/jot_arm64_wave_compiler.hpp:2131  compiler raises the declared call depth to fit a deeper graph");
    expect(!accepts(mutate(module, "max_stack_bytes=512", "max_stack_bytes=64")),
           "src/jot_arm64_wave_compiler.hpp:2132  4096-byte policy replaces a tighter module stack budget");
    expect(!accepts(mutate(module, "proof.stack_bound(128)", "proof.stack_bound(8)")),
           "src/jot_arm64_wave_compiler.hpp:2115  helper frame exceeds its proof.stack_bound without rejection");
    auto wide = q.eval.input;
    for (int i = 0; i < 5; ++i) {
        const auto key = std::format("wave.case {}", i);
        wide.source.replace(wide.source.find(key), key.size(), std::format("wave.case {}", 5000 + i));
    }
    const auto sw = parse(wide.source);
    expect(verify_ir(sw).ok && accepts(sw),
           "src/jot_arm64_wave_compiler.hpp:1018  five large switch literals exhaust scratch registers across comparisons");
    const auto u = require(compile_arm64_unit(module.ir));
    const auto root = merkle_root(module.ir);
    auto policy = u.policy;
    policy.max_depth = 1;
    expect(!verify_arm64_machine_code(u.code, root, policy).verified,
           "src/jot_arm64_tcb.hpp:1500  explicit TCB depth limit ignored");
    policy = u.policy;
    policy.max_stack_bytes = u.call_stack_bytes - 1;
    expect(!verify_arm64_machine_code(u.code, root, policy).verified,
           "src/jot_arm64_tcb.hpp:1504  transitive stack budget one byte below actual accepted");
    policy = u.policy;
    policy.spans.at(1).offset += 4;
    expect(!verify_arm64_machine_code(u.code, root, policy).verified,
           "src/jot_arm64_tcb.hpp:1218  unaligned helper entry accepted");
    const auto report = require(project_unit(module.ir, {ProjectArch::Both}));
    const auto& arm = report.arches.back();
    expect(arm.cg_entry_depth == u.call_depth && arm.cg_entry_stack == u.call_stack_bytes && arm.cg_rows.size() == 3 &&
           arm.cg_rows[2].stack_bound == "128", "src/jot_projector.hpp:1909  ARM64 module helper stack proof missing from projection");

    constexpr uint32_t ret = 0xd65f03c0;
    auto leaf = [&](uint32_t op, Arm64EmuState& st) {
        const uint32_t words[]{op, ret};
        const auto code = arm_bytes(words, 2);
        const auto cert = verify_arm64_machine_code(code);
        std::vector<Arm64MemRegion> mem;
        return cert.verified && emulate_arm64(code, cert, st, mem).has_value();
    };
    Arm64EmuState st;
    st.x[1] = uint64_t(INT64_MIN);
    st.x[2] = UINT64_MAX;
    expect(leaf(0x9ac20c20, st) && st.x[0] == uint64_t(INT64_MIN),
           "src/jot_arm64_tcb.hpp:1969  SDIV INT64_MIN/-1 must wrap");
    st.x[2] = 127;
    expect(leaf(0x9ac22820, st) && st.x[0] == UINT64_MAX,
           "src/jot_arm64_tcb.hpp:1979  ASRV must mask the variable shift count");
    st.x[1] = 0x180;
    expect(leaf(0x93401c20, st) && st.x[0] == uint64_t(-128),
           "src/jot_arm64_tcb.hpp:1955  SXTB must sign-extend bit seven");
    st.x[2] = 0x80;
    expect(leaf(0xea02003f, st) && st.N == false && !st.Z && !st.C && !st.V,
           "src/jot_arm64_tcb.hpp:739  required register TST alias of ANDS is rejected");
    expect(leaf(0xf2401c3f, st) && !st.Z, "src/jot_arm64_tcb.hpp:676  required immediate TST alias is rejected");
    const uint32_t frame[]{0xa9bf7bfd, 0xa8c17bfd, ret};
    const Arm64VerifyPolicy framed{true, false, 0, 4096, {{"entry", 0, 12, true, 0}}};
    expect(verify_arm64_machine_code(arm_bytes(frame, 3), {}, framed).verified,
           "src/jot_arm64_tcb.hpp:1255  canonical pre-index STP x29,x30 and post-index LDP frame is unsupported");
    {
        const MxcsrGuard restore;
        _mm_setcsr(0x5f80); // round upward on host, halfway addition must round to even under FPCR=0
        st.v[1][0] = 0x3f800000;
        st.v[2][0] = 0x33800000;
        expect(leaf(0x1e222820, st) && st.v[0][0] == 0x3f800000 && _mm_getcsr() == 0x5f80,
               "src/jot_arm64_tcb.hpp:1689  FPCR=0 emulation inherits the host rounding mode");
    }
    st.v[1] = {0, 0x7ff80000, 0, 0};
    expect(leaf(0x9e780020, st) && !st.x[0], "src/jot_arm64_tcb.hpp:2338  FCVTZS must convert a quiet NaN to zero");
    auto always = [] {
        try {
            Arm64CodeBuffer buf;
            Arm64GenAsm a(buf);
            a.cset(0, a64::AL);
            a.ret();
            buf.finalize();
            Arm64EmuState state;
            std::vector<Arm64MemRegion> mem;
            const auto cert = verify_arm64_machine_code(buf.bytes);
            return cert.verified && emulate_arm64(buf.bytes, cert, state, mem) && state.x[0] == 1;
        } catch (const std::logic_error&) {
            return true; // rejecting a condition with no CSET alias is also correct
        }
    };
    expect(always(), "src/jot_arm64_encoder.hpp:1623  CSET AL encodes CSINC NV and produces zero instead of one");
    const auto empty = Arm64Arg::region({});
    expect(!run_arm64_unit(d, c, {empty, empty, empty}),
           "src/jot_arm64_wave_compiler.hpp:2231  region passed for scalar N is silently treated as zero");
    expect(!run_arm64_unit(d, c, {Arm64Arg::u64(1), empty, empty}),
           "src/jot_arm64_tcb.hpp:1782  empty region permits nonempty dot product");
    const auto narrow = scalar_ir("i16", "u8", "i16", "%r:i16 = bit.shr(x, y)");
    const auto nu = compile_arm64_unit(narrow);
    auto shift = [&] {
        if (!nu) return false;
        const auto nc = verify_arm64_unit(*nu, merkle_root(narrow));
        const auto r = run_arm64_unit(*nu, nc, {Arm64Arg::u64(1), Arm64Arg::region({42}), Arm64Arg::i64(-256), Arm64Arg::u64(20)});
        return r && r->x0 == 0xff0;
    };
    expect(shift(), "src/jot_arm64_wave_compiler.hpp:1473  narrow logical shift uses the wrong lane width");

    for (auto w : {&p.vec, &p.sum}) {
        const auto view = require(project_unit(w->input.ir, {ProjectArch::Both}));
        const auto& parity = view.arches.back().emulator;
        expect(!parity.contains("reference interpreter:") || parity.contains("SKIPPED") || parity.contains("PARTIAL"),
               w == &p.vec ? "src/jot_projector.hpp:1783  Vec3 parity says PASS despite zero successful reference runs"
                           : "src/jot_projector.hpp:1783  enum parity says PASS although only empty inputs have reference results");
    }
    const auto pos = bench.find("\"unit\":\"spmv_csr_f32\"", bench.find("\"arm64_generic\":"));
    const auto row = pos == bench.npos ? std::string_view{} : bench.substr(pos, bench.find('}', pos) - pos);
    expect(!row.empty() && !(row.contains("\"compared\":7,") && row.contains("\"bit_exact\":7,") &&
                             !row.contains("\"max_err_over_bound\":0,")),
           "src/jot_main.cpp:2908  clipping exact SpMV rows to run count reports all seven runs exact despite nonzero error");
    std::ofstream(source, std::ios::binary) << p.dot.input.source;
    for (auto flags : {L"--format coff --format dll -o bad", L"--format dll --arch arm64 -o bad",
                       L"--format coff -o bad --emit-rs ./bad", L"--format coff -o ./unit.jots"}) {
        const auto [rc, doc] = build(flags);
        expect(rc == 1 && doc.contains("USAGE") && !fs::exists(dir.path / "bad") && file25(source) == p.dot.input.source,
               "src/jot_main.cpp:1916  invalid or conflicting build options write an artifact");
    }
    const auto original = dir.path / "original";
    std::ofstream(original) << "original";
    expect(build(L"--format coff -o original --emit-rs missing/api.rs").first != 0 && file25(original) == "original",
           "src/jot_main.cpp:1864  staging failure changes existing output");
    fs::create_directory(dir.path / "occupied");
    const auto failed = build(L"--format coff -o original --emit-c-header extra.h --emit-rs occupied");
    expect(failed.first != 0 && file25(original) == "original" && !fs::exists(dir.path / "extra.h"),
           "src/jot_main.cpp:1877  later rename failure leaves earlier outputs replaced or newly installed");
    expect(std::ranges::none_of(fs::directory_iterator(dir.path), [](const auto& e) {
        return e.path().filename().string().contains(".jot-tmp-");
    }), "src/jot_main.cpp:1852  failed build leaks sibling temporary files");
#ifdef _WIN32
    expect(build(L"--format coff -o UNIT.JOTS").first != 0 && file25(source) == p.dot.input.source,
           "src/jot_main.cpp:1929  case-insensitive output alias overwrites the input on Windows");
#endif
}


// 32. Decode both executable formats on either host. Only freshly verified native
// artifacts go to the child runner. Negative emitter inputs stay in memory.
namespace s1 {
using F = aot::Format;
namespace rt = aot::exe;
constexpr F formats[]{F::PeExe, F::ElfExe};
#ifdef _WIN32
constexpr F native = F::PeExe;
#else
constexpr F native = F::ElfExe;
#endif

struct Entry {
    UnitIR ir;
    Bytes code;
    VerificationCertificate cert;
    HybridVerifyReport report;

    explicit Entry(UnitIR source) : ir(std::move(source)), code(require(compile_unit(ir)).code),
        cert(certify_unit(ir, code)), report(verify_hybrid(ir, code, cert)) {
        check(verify_ir(ir).ok && cert.verified && certificate_intact(cert) && cert.sha256_ir == merkle_root(ir) &&
              cert.sha256_code == sha256(code), "standalone certificate binding");
        for (const auto* t : {&report.tier1, &report.tier2, &report.tier3})
            check(t->pass && t->obligations && t->diagnostics.empty(),
                  t->diagnostics.empty() ? t->summary : t->diagnostics.front().message);
        check(report.verified, "standalone hybrid verdict");
    }
    aot::EmitInput input() const {
        const auto c = verify_ir(ir).contract;
        return {aot::Arch::X86_64, c.unit, &ir, c, code, cert.sha256_ir, cert.sha256_code, cert.cert_digest,
                "JOT-CERT/6", "JOT-HYBRID/8", cert.verified && report.verified, cert.uses_cap_gate,
                cert.uses_cap_gate ? size_t(cert.cap_slot_offset) : 0};
    }
};

struct Examples {
    Example hello = example("cli_hello_jot.jots", generic_abi, {});
    Example hash = example("cli_file_hash.jots", generic_abi, {});
    Example copy = example("cli_copy_upper.jots", generic_abi, {});
    Entry greeting{hello.ir}, digest{hash.ir}, upper{copy.ir};
};

// Give the verifier a real counted loop and cover the whole output even on short reads.
std::string program(std::string_view grants, std::string_view body, std::string_view result = "u64",
                    unsigned extent = 32, bool spill = false) {
    const bool frame = spill || grants != "none";
    return std::format(R"(@unit qa_s1
@cap.grant({0})
@axiom spec(Out:region_mut<u8,{1}>) -> {2} {{
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Out -> result)
  req proof.align(Out, 8)
  ensures writes(Out)
}}
@topology topo(Out) {{
  tier.residency(Out, l1_hot)
  layout.synthesize(Out, contiguous<align=8>)
  core.pin(pcore, efficiency_class > 0)
}}
@wave pipe<W=1>(Out) verifies_algebraic(spec) {{
  %z:u64 = const.u64(0)
  wave.for %k = 0 to {1} step 1 unroll(1) {{
    proof.terminates(steps = {1})
    proof.affine_bounds(%k < {1})
    %b0:u8 = cast.trunc<u8>(%z)
    store.scalar(Out, %k, %b0)
  }}
  {3}
}}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {{
  abi.reg_graph in(Out=>rcx, ctx=>r9) out({4}) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) {5}preserve(win64_nonvolatile)
  {6}code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}}
)", grants, extent, result, body, result == "void" ? "none" : "result=>rax",
        frame ? "save(rbx, rsi, rdi, r12, r13, r14, r15) " : "", frame ? "abi.spill_frame(auto, max_scratch=64)\n  " : "");
}

struct Layout {
    size_t text, ro, note, state, iat;
    uint64_t text_va, ro_va, image_base;
};

Layout pe(const Image25& b, const aot::EmitResult& out, bool gated, size_t gate_slot = 0) {
    const size_t p = b.u32(60), opt = p + 24, dirs = opt + 112, t = opt + 240, r = t + 40, d = r + 40, c = d + 40;
    check(b.u16(0) == 0x5a4d && b.u32(p) == 0x4550 && b.u16(p + 4) == 0x8664 && b.u16(p + 6) == 4 &&
          !b.u32(p + 8) && b.u16(p + 20) == 240 && b.u16(p + 22) == 0x22 && b.u16(opt) == 0x20b &&
          b.u16(opt + 68) == 3 && b.u16(opt + 70) == 0x560 && b.u32(opt + 108) == 16, "AMD64 console PE32+ flags");
    uint64_t sum = 0;
    for (size_t i = 0; i < b.bytes.size(); i += 2)
        if (i != opt + 64 && i != opt + 66) sum += b.u16(i);
    while (sum >> 16) sum = (sum & 65535) + (sum >> 16);
    check(sum + b.bytes.size() == b.u32(opt + 64), "PE one's complement checksum excluding CheckSum");
    check(b.name(t) == ".text" && b.name(r) == ".rdata" && b.name(d) == ".data" && b.bytes.substr(c, 8) == ".jotcert" &&
          b.u32(t + 36) == 0x60000020 && b.u32(r + 36) == 0x40000040 && b.u32(d + 36) == 0xc0000040 &&
          b.u32(c + 36) == 0x40000040 && b.u32(t + 8) == out.text_bytes && b.u32(r + 8) == out.rodata_bytes &&
          b.u32(c + 8) == out.cert_bytes && b.u32(opt + 16) == b.u32(t + 12), "PE sections, entry and permissions");
    size_t end = b.u32(opt + 60);
    for (size_t s : {t, r, d, c}) {
        const size_t va = b.u32(s + 12), raw = b.u32(s + 20);
        check(va >= end && va % 4096 == 0 && raw % 512 == 0 && raw + b.u32(s + 16) <= b.bytes.size(), "PE mapped extents");
        end = va + b.u32(s + 8);
    }
    check((end + 4095) / 4096 * 4096 == b.u32(opt + 56), "PE image size");
    auto ro = [&](uint64_t va) {
        check(va >= b.u32(r + 12) && va - b.u32(r + 12) < out.rodata_bytes, "PE directory RVA in .rdata");
        return va - b.u32(r + 12) + b.u32(r + 20);
    };
    for (size_t j = 0; j < 16; ++j)
        if (j != 1 && j != 5 && j != 12) check(!b.u64(dirs + j * 8), "no additional PE directories");
    const auto imp = ro(b.u32(dirs + 8)), ilt = ro(b.u32(imp));
    const size_t iat_va = b.u32(dirs + 96), iat = ro(iat_va);
    check(b.name(ro(b.u32(imp + 12))) == "kernel32.dll" && b.u32(imp + 16) == iat_va &&
          ro(iat_va + 95) == iat + 95 && b.u32(dirs + 100) == 96 && b.u32(dirs + 12) >= 40 &&
          b.bytes.substr(imp + 20, 20) == std::string(20, '\0'), "single terminated kernel32 import descriptor");
    std::set<std::string_view> imports{"ExitProcess", "VirtualAlloc", "GetStdHandle", "WriteFile", "ReadFile",
        "CreateFileA", "CloseHandle", "GetCommandLineA", "QueryPerformanceCounter", "QueryPerformanceFrequency", "GetFileType"};
    for (size_t j = 0; j < 88; j += 8) {
        const auto thunk = b.u64(ilt + j);
        check(b.u64(iat + j) == thunk && imports.erase(b.name(ro(thunk) + 2)) == 1, "matching PE ILT and IAT by name");
    }
    check(imports.empty() && !b.u64(ilt + 88) && !b.u64(iat + 88) && b.u32(d + 8) == rt::data_bytes(rt::Os::Windows) &&
          !b.u32(d + 16), "zero-filled PE state");
    const auto rel = ro(b.u32(dirs + 40));
    // Stage 0 appends the gate. Stage 1 places it between the dispatcher and user functions.
    const uint64_t slot = b.u32(t + 12) + (gate_slot ? gate_slot : out.text_bytes - 8);
    check(b.u32(dirs + 44) == 12 && b.u32(rel + 4) == 12 && !b.u16(rel + 10) &&
          (gated ? b.u32(rel) == (slot & ~uint64_t(4095)) && b.u16(rel + 8) == (0xa000 | (slot & 4095)) &&
                   slot % 4096 <= 4088 : !b.u16(rel + 8)), "single DIR64 relocation at sealed gate, padding only for pure entry");
    return {b.u32(t + 20), b.u32(r + 20), b.u32(c + 20), b.u32(d + 12), iat_va, b.u32(t + 12), b.u32(r + 12), b.u64(opt + 24)};
}

// The only dynamic entries of a program are flags for tools: no DT_NEEDED, symbol, string or relocation table.
void pie_dynamic(const Image25& b, size_t phdr, uint64_t ro_end) {
    const auto at = b.u64(phdr + 8);
    check(b.u32(phdr) == 2 && b.u32(phdr + 4) == 4 && b.u64(phdr + 32) == 48 && at + 48 <= ro_end && b.u64(at) == 30 && b.u64(at + 8) == 8 &&
          b.u64(at + 16) == 0x6ffffffb && b.u64(at + 24) == 0x08000001 && !b.u64(at + 32) && !b.u64(at + 40), "PIE flags, no relocations");
}

Layout elf(const Image25& b, const aot::EmitResult& out) {
    check(b.u32(0) == 0x464c457f && b.u16(4) == 0x102 && b.u16(16) == 3 && b.u16(18) == 62 && b.u32(20) == 1 &&
          b.u16(52) == 64 && b.u16(54) == 56 && b.u16(56) == 6 && b.u16(58) == 64, "little-endian static-PIE ELF64 ET_DYN");
    const auto r = b.u64(32), x = r + 56, w = x + 56, n = w + 56, stack = n + 56, dyn = stack + 56;
    uint64_t end = 0;
    for (auto h : {r, x, w}) {
        const auto va = b.u64(h + 16), off = b.u64(h + 8), len = b.u64(h + 32);
        check(b.u32(h) == 1 && b.u32(h + 4) == (h == r ? 4u : h == x ? 5u : 6u) && va >= end &&
              va % 4096 == 0 && off % 4096 == 0 && b.u64(h + 48) == 4096 && off + len <= b.bytes.size() &&
              (h == w ? len == 0 : len == b.u64(h + 40)), "disjoint page-aligned R/RX/RW PT_LOAD segments");
        end = va + b.u64(h + 40);
    }
    const auto note = b.u64(n + 8), data = b.u64(w + 16);
    check(!b.u64(r + 8) && b.u64(r + 16) == 0 && b.u64(24) == b.u64(x + 16) && b.u64(x + 32) == out.text_bytes &&
          b.u64(w + 40) == rt::data_bytes(rt::Os::Linux) && b.u32(n) == 4 && b.u32(n + 4) == 4 &&
          b.u64(n + 16) == note && b.u64(n + 32) == out.cert_bytes && note + out.cert_bytes <= b.u64(r + 32) &&
          b.u32(stack) == 0x6474e551 && b.u32(stack + 4) == 6, "ELF base, entry, BSS, PT_NOTE and RW GNU_STACK, no interpreter");
    pie_dynamic(b, dyn, b.u64(r + 32));
    auto sh = [&](size_t i) { check(i < b.u16(60), "ELF section index"); return b.u64(40) + i * 64; };
    const auto names = b.u64(sh(b.u16(62)) + 24);
    std::map<std::string_view, size_t> sections;
    for (size_t i = 1; i < b.u16(60); ++i) {
        const auto s = sh(i);
        check(b.u32(s + 4) != 6 && b.u32(s + 4) != 11, "static ELF without SHT_DYNAMIC or SHT_DYNSYM");
        sections.emplace(b.name(names + b.u32(s)), s);
    }
    const auto cert = sections.at(".note.jot.cert"), text = sections.at(".text"), bss = sections.at(".bss"), ro = sections.at(".rodata");
    check(b.u32(cert + 4) == 7 && b.u64(cert + 8) == 2 && b.u64(cert + 24) == note && b.u64(cert + 32) == out.cert_bytes &&
          b.u32(note) == 4 && b.name(note + 12) == "JOT" && b.u32(note + 8) == 0x4a4f5401 &&
          (size_t(b.u32(note + 4)) + 19) / 4 * 4 == out.cert_bytes, "JOT SHT_NOTE owner, type and descriptor");
    check(b.u64(text + 8) == 6 && b.u64(text + 16) == b.u64(24) && b.u64(text + 24) == b.u64(x + 8) &&
          b.u64(text + 32) == out.text_bytes && b.u32(bss + 4) == 8 && b.u64(bss + 8) == 3 &&
          b.u64(bss + 16) == data && b.u64(bss + 32) == b.u64(w + 40) && b.u64(ro + 8) == 2 &&
          b.u64(ro + 32) == out.rodata_bytes && b.u64(ro + 16) == b.u64(ro + 24) &&
          b.u64(ro + 24) + out.rodata_bytes <= note, "ELF allocated sections agree with program headers");
    return {b.u64(x + 8), b.u64(ro + 24), note, data, 0, b.u64(24), b.u64(ro + 16), 0};
}

aot::EmitResult image(const Entry& e, F fmt) {
    const auto in = e.input();
    const bool win = fmt == F::PeExe;
    const std::string name = win ? "pe-exe" : "elf-exe";
    check(aot::parse_format(name) == fmt && aot::format_name(fmt) == name && aot::is_exe(fmt), "executable formats");
    const auto out = require(aot::emit_binary(in, fmt));
    check(out.bytes == require(aot::emit_binary(in, fmt)).bytes && out.exports.empty(), "deterministic standalone image");
    const Image25 b(out.bytes);
    const Layout l = win ? pe(b, out, in.uses_cap_gate) : elf(b, out);
    const auto rec = win ? b.bytes.substr(l.note, out.cert_bytes) : b.bytes.substr(l.note + 16, b.u32(l.note + 4));
    const auto hash = rec.find("record_sha256=");
    check(hash != rec.npos && rec.starts_with("JOT-AOT/1\nunit=" + in.unit_name + "\n") &&
          rec.contains("format=" + name + "\n") && rec.contains("cert_schema=JOT-CERT/6\nhybrid_schema=JOT-HYBRID/8\n") &&
          rec.contains("ir_root=" + to_hex(in.ir_root) + "\n") && rec.contains("sha256_code=" + to_hex(in.sha256_code) + "\n") &&
          rec.contains("cert_digest=" + to_hex(in.cert_digest) + "\n") && rec.contains("granted_caps=" + cap_mask_text(e.cert.granted_caps) + "\n") &&
          rec.substr(hash) == "record_sha256=" + to_hex(sha256(rec.substr(0, hash))) + "\n", "JOT-AOT/1 provenance and self-hash");
    const size_t z = l.ro + sizeof(abi::kRodata), k = z + 72;
    check(b.bytes.substr(l.ro, sizeof(abi::kRodata)) == std::string_view(reinterpret_cast<const char*>(&abi::kRodata), sizeof(abi::kRodata)) &&
          !b.u64(z) && b.get<Digest>(z + 8) == in.cert_digest && b.get<Digest>(z + 40) == in.ir_root, "immutable rodata and digests");
    const auto grants = e.cert.granted_caps;
    const uint64_t ops = ((grants & kCapStdio) ? 6 : 0) | ((grants & kCapFsRead) ? 8 : 0) |
                         ((grants & kCapFsWrite) ? 16 : 0) | ((grants & kCapClock) ? 32 : 0) | ((grants & kCapArgs) ? 64 : 0);
    check(b.u64(k) == ops && b.u64(k + 8) == grants && b.u64(k + 16) == 16777216 && b.u64(k + 24) == 268435456,
          "read-only operation mask and exact standalone quotas");
    check(out.text_bytes >= e.code.size(), "body fits text");
    const size_t body = out.text_bytes - e.code.size(), same = e.code.size() - (in.uses_cap_gate ? 8 : 0);
    check(body && (l.text_va + body) % 64 == 0 && b.bytes.substr(l.text + body, same) == Image25(e.code).bytes.substr(0, same),
          "aligned verified body unchanged through last non-slot byte");
    // Cross-check encoder fixup metadata against the actual loader addresses decoded above.
    auto plan = require(aot::detail::make_exe_plan(in));
    plan.cfg.ro_zero = uint32_t(z - l.ro);
    plan.cfg.ro_const = uint32_t(k - l.ro);
    const auto os = win ? rt::Os::Windows : rt::Os::Linux;
    const auto t = rt::build_text(os, plan.cfg, e.code, in.cap_slot_offset);
    check(t.ok && !t.start_off && t.start_size && t.body_off == body && bool(t.dispatch_size) == in.uses_cap_gate, "text boundaries");
    const auto start = View(out.bytes).subspan(l.text, t.start_size);
    const auto dispatch = View(out.bytes).subspan(l.text + t.dispatch_off, t.dispatch_size);
    // Pin the two frame layouts independently of Asm. Entry rounds down to 64
    // and reserves 64. At dispatch entry rsp%16 == 8, eight saves and 72 bytes
    // leave rsp aligned with room for Win64 home slots, args 5..7 and two locals.
    const Bytes frame{0x48,0x81,0xe4,0xc0,0xff,0xff,0xff, 0x48,0x81,0xec,64,0,0,0};
    check(!std::ranges::search(start.first(std::min<size_t>(24, start.size())), frame).empty(), "_start aligned call frame");
    if (in.uses_cap_gate) {
        const Bytes save{0x53,0x55,0x56,0x57,0x41,0x54,0x41,0x55,0x41,0x56,0x41,0x57, 0x48,0x81,0xec,72,0,0,0};
        const Bytes restore{0x48,0x81,0xc4,72,0,0,0, 0x41,0x5f,0x41,0x5e,0x41,0x5d,0x41,0x5c,0x5f,0x5e,0x5d,0x5b,0xc3};
        check(dispatch.size() >= save.size() && std::ranges::equal(dispatch.first(save.size()), save) &&
              !std::ranges::search(dispatch, restore).empty(), "Win64 nonvolatile saves and balanced dispatch frame");
    }
    if (win && (grants & kCapClock)) {
        // mul rcx; mov rcx,[rsp+64]; cmp rdx,rcx; jae failure; div rcx
        // Comparing the high half also rejects a zero frequency before DIV.
        const Bytes guard{0x48,0xf7,0xe1, 0x48,0x8b,0x4c,0x24,64, 0x48,0x3b,0xd1, 0x0f,0x83};
        const auto found = std::ranges::search(dispatch, guard);
        check(!found.empty(), "QPC 128-bit scaling and unsigned overflow guard");
        const size_t div = size_t(found.end() - dispatch.begin()) + 4;
        const Image25 clock(dispatch);
        const auto failure = int64_t(div) + clock.get<int32_t>(div - 4);
        check(failure > int64_t(div) && clock.bytes.substr(div, 3) == "\x48\xf7\xf1" &&
              clock.bytes.substr(size_t(failure), 7) == "\x48\xc7\xc0\xff\xff\xff\xff", "QPC division failure target");
    }
    for (const auto& f : t.fixes) {
        const auto base = f.sym == rt::Sym::Ro ? l.ro_va : f.sym == rt::Sym::Data ? l.state : l.iat;
        const auto limit = f.sym == rt::Sym::Ro ? out.rodata_bytes : f.sym == rt::Sym::Data ? rt::data_bytes(os) : win ? 88u : 0u;
        check(f.at + 4 <= body && f.off < limit && int64_t(l.text_va + f.at + 4) + b.get<int32_t>(l.text + f.at) == int64_t(base + f.off),
              "signed RIP displacement to mapped target");
        if (f.sym == rt::Sym::Iat) check(!(f.off % 8) && b.u16(l.text + f.at - 2) == 0x15ff, "RIP-relative IAT call");
    }
    if (in.uses_cap_gate) {
        check(e.code.size() >= 24 && in.cap_slot_offset == same && Image25(e.code).u64(same) == 0 &&
              to_hex(View(e.code).subspan(same - 16, 16)) == "4883ec28ff15060000004883c428c390" &&
              t.dispatch_off >= t.start_size && t.dispatch_off + t.dispatch_size <= body &&
              b.u64(l.text + body + same) == l.image_base + l.text_va + t.dispatch_off, "canonical stub and sealed dispatch target");
    }
    return out;
}

void put(const fs::path& path, std::string_view bytes) {
    std::ofstream f(path, std::ios::binary);
    f.write(bytes.data(), std::streamsize(bytes.size()));
    f.close();
    check(bool(f), "write standalone fixture");
}

// Regular files preserve embedded zeroes, short reads and EOF without pipe backpressure.
// The timeout bounds regressions in an emitted loop. Only the Windows parser sees raw quotes.
enum class ChildMode { Normal, UnclosedQuote, ReadOnlyStdout };
std::pair<DWORD, std::string> child(const fs::path& exe, std::vector<std::string> args,
                                   std::string_view input = {}, ChildMode mode = ChildMode::Normal,
                                   unsigned timeout_seconds = 15, bool live_output = false) {
    const auto dir = exe.parent_path(), in = dir / "stdin.bin", out = dir / "stdout.bin";
    put(in, input);
    DWORD status = 0;
#ifdef _WIN32
    std::wstring command = L"\"" + exe.wstring() + L"\"";
    for (const auto& a : args) command += L"  \t \"" + std::wstring(a.begin(), a.end()) + L"\"";
    if (mode == ChildMode::UnclosedQuote) command.pop_back();
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE rd = CreateFileW(in.c_str(), GENERIC_READ, 0, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE wr = CreateFileW(out.c_str(), GENERIC_WRITE, live_output ? FILE_SHARE_READ : 0, &sa,
                            CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = rd;
    si.hStdOutput = mode == ChildMode::ReadOnlyStdout ? rd : wr;
    si.hStdError = wr;
    PROCESS_INFORMATION pi{};
    const bool ok = rd != INVALID_HANDLE_VALUE && wr != INVALID_HANDLE_VALUE &&
        CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, dir.c_str(), &si, &pi);
    if (rd != INVALID_HANDLE_VALUE) CloseHandle(rd);
    if (wr != INVALID_HANDLE_VALUE) CloseHandle(wr);
    check(ok, "launch standalone PE");
    CloseHandle(pi.hThread);
    const bool done = WaitForSingleObject(pi.hProcess, timeout_seconds * 1000) == WAIT_OBJECT_0;
    if (!done) {
        TerminateProcess(pi.hProcess, 127);
        WaitForSingleObject(pi.hProcess, 5000);
    }
    const bool got = GetExitCodeProcess(pi.hProcess, &status) != FALSE;
    CloseHandle(pi.hProcess);
    check(done && got, "PE child timeout or unavailable exit status");
#else
    std::vector<char*> argv;
    (void)live_output;
    auto path = exe.string();
    argv.push_back(path.data());
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    const pid_t pid = fork();
    if (!pid) {
        const int rd = open(in.c_str(), O_RDONLY), wr = open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        const int output_fd = mode == ChildMode::ReadOnlyStdout ? rd : wr;
        if (rd < 0 || wr < 0 || dup2(rd, 0) < 0 || dup2(output_fd, 1) < 0 || dup2(wr, 2) < 0 || chdir(dir.c_str())) _exit(127);
        alarm(timeout_seconds);
        execv(path.c_str(), argv.data());
        _exit(127);
    }
    check(pid > 0, "launch standalone ELF");
    int result = 0;
    pid_t waited;
    do { waited = waitpid(pid, &result, 0); } while (waited < 0 && errno == EINTR);
    check(waited == pid && WIFEXITED(result), "ELF child timed out or terminated by signal");
    status = DWORD(WEXITSTATUS(result));
#endif
    check(fs::exists(out), "child stdout file");
    return {status, file25(out)};
}

void run(const fs::path& exe, std::vector<std::string> args, DWORD expected, std::string_view output = {},
         std::string_view input = {}, ChildMode mode = ChildMode::Normal) {
    const auto [status, actual] = child(exe, args, input, mode);
#ifndef _WIN32
    expected &= 255;
#endif
    check(status == expected && actual == output,
          std::format("{} with {} args: exit {} (expected {}), stdout {} B (expected {} B)",
                      exe.filename().string(), args.size(), status, expected, actual.size(), output.size()));
}

void install(const fs::path& exe, const Entry& e) {
    for (auto fmt : formats) {
        const auto out = image(e, fmt);
        if (fmt == native) put(exe, Image25(out.bytes).bytes);
    }
#ifndef _WIN32
    fs::permissions(exe, fs::perms(0755));
#endif
}

void cli(const fs::path& dir, const Example& source, const Entry& e) {
    put(dir / "input.jots", source.source);
    for (auto fmt : formats) {
        const std::string name = aot::format_name(fmt);
        const auto out = image(e, fmt);
        const auto [rc, json] = review_cli_json(dir, L"jot.exe build input.jots --no-cache --json --format " +
            std::wstring(name.begin(), name.end()) + L" -o built.exe");
        check(rc == 0 && ProjectionJson{json}.valid() && json.contains("\"result\":\"BUILT\"") &&
              json.contains("\"format\":\"" + name + "\"") && json.contains("\"granted_caps\":\"" + cap_mask_text(e.cert.granted_caps) + "\"") &&
              json.contains(to_hex(e.cert.cert_digest)) && json.contains(to_hex(e.cert.sha256_ir)) &&
              json.contains(std::format("\"bytes\":{},\"text_bytes\":{},\"rodata_bytes\":{},\"cert_bytes\":{}",
                            out.bytes.size(), out.text_bytes, out.rodata_bytes, out.cert_bytes)) &&
              file25(dir / "built.exe") == Image25(out.bytes).bytes, "standalone CLI metadata, bytes and API parity");
#ifndef _WIN32
        if (fmt == F::ElfExe) check((fs::status(dir / "built.exe").permissions() & fs::perms::mask) == fs::perms(0755), "ELF mode 0755");
#endif
        if (fmt == native) fs::rename(dir / "built.exe", dir / (e.input().unit_name + " test.exe"));
    }
}

void live(const Examples& x, const fs::path& dir) {
    cli(dir, x.hello, x.greeting);
    cli(dir, x.hash, x.digest);
    cli(dir, x.copy, x.upper);
    const auto hello = dir / "cli_hello_jot test.exe", hash = dir / "cli_file_hash test.exe", copy = dir / "cli_copy_upper test.exe";
    run(hello, {}, 0, "hello from standalone jot\n");
    put(dir / "a b", "hello");
    put(dir / "empty", "");
    run(hash, {"a b"}, 0, "a430d84680aabd0b\n");
    run(hash, {"empty"}, 0, "cbf29ce484222325\n");
    run(hash, {}, 1);
    run(hash, {""}, 1);
    run(hash, {"absent"}, 2);
    run(hash, {std::string(30000, 'z')}, 1);
#ifdef _WIN32
    run(hash, {"a b"}, 0, "a430d84680aabd0b\n", {}, ChildMode::UnclosedQuote);
#endif
    run(hello, {}, 1, {}, {}, ChildMode::ReadOnlyStdout);
    run(hash, {"a b"}, 3, {}, {}, ChildMode::ReadOnlyStdout);
    run(copy, {"a b", "c d"}, 5, {}, {}, ChildMode::ReadOnlyStdout);
    check(file25(dir / "c d") == "HELLO", "copy succeeds before reporting stdout failure");
    const auto dest = dir / "c d";
    std::string text, upper;
    for (unsigned i = 0; i < 256; ++i) {
        text += char(i);
        upper += char(i >= 97 && i <= 122 ? i - 32 : i);
    }
    put(dir / "a b", text);
    run(copy, {"a b", "c d"}, 0, "OK\n");
    check(file25(dest) == upper, "all 256 byte values, ASCII uppercasing only");
    run(copy, {"empty", "c d"}, 0, "OK\n");
    check(fs::is_regular_file(dest) && fs::file_size(dest) == 0, "copy truncates existing file on empty input");
    put(dest, "unchanged");
    run(copy, {"a b"}, 1);
    run(copy, {"", "c d"}, 1);
    run(copy, {"a b", ""}, 1);
    run(copy, {"absent", "c d"}, 2);
    run(copy, {"a b", "absent/file"}, 4);
    put(dir / "full", std::string(1 << 20, 't'));
    run(copy, {"full", "c d"}, 3);
    check(file25(dest) == "unchanged", "no partial destination on copy error");

    const auto exe = dir / "custom entry.exe";
    const Entry stream(parse(program("stdio, clock", R"(%a:u64 = cap.clock_ns()
  %n:u64 = cap.stdio_read(Out, 32)
  %b:u64 = cap.clock_ns()
  %w:u64 = cap.stdio_write(Out, 32)
  %back:bool = cmp.lt(%b, %a)
  %fail:u64 = const.u64(18446744073709551615)
  %bad:bool = cmp.eq(%b, %fail)
  %err:bool = bit.or(%back, %bad)
  %r:u64 = select.scalar(%err, %fail, %n)
  wave.return(%r))")));
    install(exe, stream);
    for (size_t n : {0u, 5u, 32u, 33u}) {
        auto bytes = text.substr(0, n);
        auto want = bytes;
        want.resize(32);
        run(exe, {}, DWORD(std::min(n, size_t(32))), want, bytes);
    }
    const Entry args(parse(program("stdio, args", R"(%arg:u64 = cap.args_copy(63, Out, 4)
  %arg2:u64 = cap.args_copy(64, Out, 4)
  %w:u64 = cap.stdio_write(Out, 4)
  %fail:u64 = const.u64(18446744073709551615)
  %ok:bool = cmp.eq(%arg2, %fail)
  %exit:u64 = select.scalar(%ok, %arg, %fail)
  wave.return(%exit))")));
    install(exe, args);
    std::vector<std::string> words(65, "unused");
    words[0] = "";
    words[63] = "ab cd ef";
    run(exe, words, 8, "ab c");
    words.resize(63);
    run(exe, words, UINT32_MAX, std::string(4, '\0'));
    for (unsigned len : {0u, 1u}) {
        const Entry path(parse(program("fs_read", std::format("%n:u64 = cap.fs_read(Out, {}, Out, 32)\n  wave.return(%n)", len))));
        install(exe, path);
        run(exe, {}, UINT32_MAX);
    }
    for (std::string_view ty : {"void", "bool", "u8", "i8", "u16", "i16", "u32", "i32", "u64", "i64"}) {
        std::string body = "%exit:u64 = const.u64(263)\n  ";
        if (ty == "void") body = "wave.return_void";
        else if (ty == "u64") body += "wave.return(%exit)";
        else {
            const auto op = ty == "bool" ? "cmp.lt(%z, %exit)" : ty == "i64" ? "const.i64(263)" : std::format("cast.trunc<{}>(%exit)", ty);
            body += std::format("%x:{} = {}\n  wave.return(%x)", ty, op);
        }
        const Entry pure(parse(program("none", body, ty)));
        install(exe, pure);
        run(exe, {}, ty == "void" ? 0u : ty == "bool" ? 1u : ty.ends_with("8") ? 7u : 263u);
    }
}

template<class T>
bool refused(const std::expected<T, std::string>& result, std::string_view reason) {
    return !result && result.error().starts_with(reason);
}

void refusals(const Examples& x, const Phase21& p, const WaveSuite& w, const fs::path& dir) {
    const auto good = x.greeting.input();
    for (const Entry* e : {&x.greeting, &x.digest, &x.upper}) {
        const auto in = e->input();
        for (auto f : {F::CoffObj, F::PeDll, F::ElfObj, F::ElfSo})
            check(refused(aot::emit_binary(in, f), "aot.requires_pure_unit"), "capability program in library format");
        check(refused(aot::emit_c_header(in), "aot.requires_pure_unit") && refused(aot::emit_rust_ffi(in), "aot.requires_pure_unit"),
              "capability program in C or Rust header");
    }
    const Entry unknown(mutate(x.hello, "req proof.align(Out, 8)", "req proof.align(Out, 8)\n  req proof.unknown(Out)"));
    auto source = program("none", "wave.return(%z)");
    source.insert(source.find("spec(") + 5, "X:u64, ");
    source.insert(source.find("topo(") + 5, "X, ");
    source.insert(source.find("pipe<W=1>(") + 10, "X, ");
    source.insert(source.find("in(Out=>"), "X=>rdx, ");
    const Entry unbound(parse(source));
    put(dir / "input.jots", x.hello.source);
    put(dir / "old", "keep");
    for (auto f : formats) {
        auto reject = [&](const aot::EmitInput& in, std::string_view reason) {
            check(refused(aot::emit_binary(in, f), reason), reason);
        };
        for (const auto* unit : {&p.dot, &w.dot}) reject(input25(*unit), "aot.exe_bad_return_type");
        for (const auto* unit : {&p.hash, &w.spmv}) reject(input25(*unit), "aot.exe_requires_self_provisioned_params");
        reject(unbound.input(), "aot.exe_requires_self_provisioned_params");
        reject(unknown.input(), "aot.exe_requires_self_provisioned_params");
        auto bad = good;
        bad.arch = aot::Arch::Arm64;
        reject(bad, "aot.unsupported_format");
        bad = good;
        bad.verified = false;
        reject(bad, "aot.unverified_unit");
        bad = good;
        bad.sha256_code[0] ^= 1;
        reject(bad, "aot.code_digest_mismatch");
        bad = good;
        bad.ir_root[0] ^= 1;
        reject(bad, "aot.ir_root_mismatch");
        bad = good;
        bad.contract.granted_caps = 0;
        reject(bad, "aot.contract_mismatch");
        bad = good;
        bad.uses_cap_gate = false;
        reject(bad, "aot.cap_gate_mismatch");
        bad = good;
        --bad.cap_slot_offset;
        reject(bad, "aot.cap_gate_mismatch");
        for (size_t i = good.code.size() - 24; i < good.code.size(); ++i) {
            auto code = x.greeting.code;
            code[i] ^= 1;
            bad = good;
            bad.code = code;
            bad.sha256_code = sha256(code); // exercise the independent gate check
            reject(bad, "aot.cap_gate_mismatch");
        }
        const std::wstring fmt = f == F::PeExe ? L"pe-exe" : L"elf-exe";
        for (auto option : {L"--emit-c-header api.h", L"--emit-rs api.rs", L"--arch arm64"}) {
            const auto [rc, json] = review_cli_json(dir, L"jot.exe build input.jots --no-cache --json -o old --format " + fmt + L" " + option);
            check(rc == 2 && ProjectionJson{json}.valid() && json.contains(std::wstring_view(option).starts_with(L"--arch") ?
                  "aot.unsupported_format" : "aot.exe_no_ffi_headers") && file25(dir / "old") == "keep" &&
                  !fs::exists(dir / "api.h") && !fs::exists(dir / "api.rs"), "CLI rejects incompatible options before writing");
        }
    }
}
} // namespace s1

void suite_phase_s1_standalone_executables(const s1::Examples& x, const Phase21& p, const WaveSuite& w, std::string_view bench) {
    const auto start = bench.find("\"phase_s1\":{");
    check(start != bench.npos, "standalone benchmark JSON");
    const auto section = bench.substr(start);
    check(section.contains("\"units_total\":3,\"units_passed\":3") && section.contains("\"runs_total\":12,\"runs_passed\":12") &&
          section.contains("\"temp_dir_removed\":true,\"passed\":true") && !section.contains("\"passed\":false"), "S1 benchmark execution");
    check(x.greeting.cert.granted_caps == kCapStdio && x.digest.cert.granted_caps == (kCapArgs | kCapFsRead | kCapStdio) &&
          x.upper.cert.granted_caps == (kCapArgs | kCapFsRead | kCapFsWrite | kCapStdio), "example grants");
    const TempCache dir;
    s1::refusals(x, p, w, dir.path);
    s1::live(x, dir.path);
}

template<class Expect>
void review_phase_s1(const s1::Examples& x, Expect expect) {
    using namespace s1;
    for (const auto* entry : {&x.digest, &x.upper}) {
        const auto& h = entry->report;
        const auto proof = [](const TierReport& tier, std::string_view text) {
            return std::ranges::any_of(tier.proofs, [&](const auto& p) { return p.contains(text); });
        };
        expect(proof(h.tier1, "reference-host binding of a Phase 2.3 unit") && proof(h.tier1, "operation trace, stdout and poll count"),
               "S1 arena + capabilities lost differential host comparison");
        expect(proof(h.tier3, "result == success oracle"), "S1 arena + capabilities lost success oracle");
        const auto plan = require(aot::detail::make_exe_plan(entry->input()));
        const auto& cfg = plan.cfg;
        const uint64_t cap = entry == &x.digest ? 65536 : 1048576;
        expect(cfg.scalars.size() == 1 && !cfg.scalars[0].arg && cfg.scalars[0].value == cap &&
               cfg.regions.size() == (entry == &x.digest ? 3u : 4u) && cfg.regions[0].arg == 1 &&
               cfg.regions[0].bytes == cap && cfg.regions[1].bytes == 4096 && cfg.regions.back().alloc() == 4096 &&
               !cfg.r9_rodata && cfg.rcx_arg == 0 && cfg.rdx_arg == 1 && cfg.r8_arg == 2, "S1 arena, capacity and argument order");
    }
    expect(!hybrid_accepts(mutate(x.hello, "oracle: spec(Out) == 0", "oracle: spec(Out) == 1")),
           "S1 wrong constant-extent success oracle accepted");
    expect(!hybrid_accepts(mutate(x.hash, "spec(0,Buf,Path,Out) == 0", "spec(0,Buf,Path,Out) == 1")),
           "S1 wrong arena + fs_read success oracle accepted");
    expect(!hybrid_accepts(mutate(x.copy, "spec(0,Buf,Src,Dst,Msg) == 3", "spec(0,Buf,Src,Dst,Msg) == 0")),
           "S1 wrong arena + fs_write success oracle accepted");
    expect(!hybrid_accepts(mutate(x.hello, "cap.stdio_write(Out, 26)\n  %ok", "cap.stdio_write(Out, 33)\n  %ok")),
           "S1 constant output extent exceeded");
    expect(!hybrid_accepts(mutate(x.hash, "cap.args_copy(0, Path, 4096)\n  %pm1", "cap.args_copy(0, Path, 4097)\n  %pm1")),
           "S1 arena unit exceeds fixed path extent");
    expect(!hybrid_accepts(mutate(x.copy, "proof.borrow(Dst, exclusive)", "proof.borrow(Dst, shared)")),
           "S1 args_copy output omitted from borrow effects");
    expect(!hybrid_accepts(mutate(x.hash, "proof.borrow(Buf, exclusive)", "proof.borrow(Buf, shared)")),
           "S1 fs_read output omitted from borrow effects");

    // Check the deterministic reference host used by both sides of the new differential runs.
    using hv::p22::CapBuf;
    hv::p22::CapHost host(17, kCapStdio | kCapArgs | kCapFsRead);
    host.nonempty_args(4);
    Bytes buf(4097, 'a');
    CapBuf region{0, 0, &buf, true};
    auto call = [&](uint32_t op, uint64_t n) {
        return host.io(op, {0, n, 0, 1}, [&](size_t) { return region; });
    };
    expect(call(0, 1) == kCapFailure && call(7, 1) == kCapFailure && call(kOpClockNs, 0) == kCapFailure && !host.io_ops,
           "S1 reference host op range and grants");
    region.writable = false;
    expect(call(kOpStdioRead, 1) == kCapFailure && call(kOpFsRead, 1) == kCapFailure, "S1 reference host read-only destinations");
    region.writable = true;
    region.off = 1;
    expect(call(kOpStdioWrite, UINT64_MAX) == kCapFailure && call(kOpStdioWrite, 4097) == kCapFailure && host.out.empty(),
           "S1 reference host wrapping and one-byte-over buffers");
    region.off = 0;
    buf[1] = 0;
    expect(call(kOpFsRead, 0) == kCapFailure && call(kOpFsRead, 3) == kCapFailure && call(kOpFsRead, 4097) == kCapFailure &&
           host.io_bytes == 0, "S1 reference host path validation");
    host.max_bytes = 1;
    expect(call(kOpStdioWrite, 1) == 1 && call(kOpStdioWrite, 1) == kCapFailure && host.out == "a", "S1 byte quota boundary");
    host.io_bytes = UINT64_MAX;
    expect(call(kOpStdioWrite, 1) == kCapFailure && host.out == "a", "S1 byte accounting must not wrap");
    host.io_bytes = 0;
    host.max_ops = host.io_ops;
    expect(call(kOpStdioWrite, 1) == kCapFailure && host.io_ops == host.max_ops, "S1 exhausted operation quota");

    auto stale = x.greeting.input();
    stale.hybrid_schema = "JOT-HYBRID/7";
    expect(!aot::emit_binary(stale, F::PeExe) && !aot::emit_binary(stale, F::ElfExe),
           "src/jot_aot_emit.hpp:255  S1 requires JOT-HYBRID/8 but accepts obsolete /7 provenance");
    // Positive eligibility probes. Keep these out of Suite 32 until all supported
    // entries can progress through verify_ir, the TCB and the three hybrid tiers.
    const auto empty = parse(R"(@unit qa_empty
@cap.grant(none)
@axiom spec() -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: scalar, oracle: spec() == 7)
  ensures result == 7
}
@topology topo() {
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>() verifies_algebraic(spec) {
  %z:u64 = const.u64(0)
  wave.for %i = 0 to 7 step 1 unroll(1) iter(%s = %z) -> (%r) {
    proof.terminates(steps = 7)
    proof.affine_bounds(%i < 7)
    %next:u64 = iadd(%s, 1)
    wave.yield(%next)
  }
  wave.return(%r)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) preserve(win64_nonvolatile)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)");
    expect(verify_ir(empty).ok && hybrid_accepts(empty), "src/jot_tcb.hpp:1634  spec() -> u64 rejected by ir.no_regions (S1 section 2)");
    expect(hybrid_accepts(parse(program("none", "%exit:u64 = const.u64(263)\n  wave.return(%exit)", "u64", 32, true))),
           "src/jot_hybrid_verify.hpp:15207  pure constant wave.for with a spill frame counted as a wave.while budget");
    expect(hybrid_accepts(parse(program("stdio", "%w:u64 = cap.stdio_write(Out, 32)\n  wave.return_void", "void"))),
           "src/jot_hybrid_verify.hpp:12627  capability entry returning void rejected by differential binding");
    expect(hybrid_accepts(parse(program("stdio", "%n:u64 = cap.stdio_write(Out, 26)\n  wave.return(%n)", "u64", 4097))),
           "src/jot_hybrid_verify.hpp:12694  fully written 4097-byte literal region rejected as unevaluable");
    auto borrowed = program("stdio", "%n:u64 = cap.stdio_write(Out, 32)\n  wave.return(%z)");
    borrowed.insert(borrowed.find("result)") + 6, ", oracle: spec(Out) == 0");
    borrowed.insert(borrowed.find("  req proof.align"), "  req proof.borrow(Out, exclusive)\n");
    expect(hybrid_accepts(parse(borrowed)), "src/jot_hybrid_verify.hpp:17086  constant borrowed output requires a nonexistent zero dimension");
    // Keep the four-word greeting loop and change only the postcondition and final I/O.
    auto words = x.hello.source;
    words.replace(words.find("axiom.grounding"), words.find("  req proof.align") - words.find("axiom.grounding"),
                  "axiom.grounding(dim: Out -> result)\n");
    words.erase(words.find("  ensures Out"), words.find("  ensures writes") - words.find("  ensures Out"));
    words.replace(words.find("grant(stdio)"), 12, "grant(stdio, args)");
    words.replace(words.find("  %n:u64"), words.find("}\n@silicon") - words.find("  %n:u64"),
                  "  %arg:u64 = cap.args_copy(0, Out, 4)\n  %w:u64 = cap.stdio_write(Out, 4)\n  wave.return(%arg)\n");
    expect(hybrid_accepts(parse(words)),
           "src/jot_hybrid_verify.hpp:18121  after saving ctx to rsi and reusing r9 for Out, byte stores to Out are reported as ctx stores");
}

// 33. Phase S2: imports, byte tables, CLI operations and function span limits.
namespace s2 {
using s1::put;
using F = aot::Format;
using K = abi::KernelCtx;
static_assert(sizeof(K) == 320 && alignof(K) == 64 && offsetof(K, rodata) == 0 && offsetof(K, arg) == 8 &&
              offsetof(K, watchdog_flag) == 64 && offsetof(K, cap_ctx) == 72 && offsetof(K, cap_args) == 80 &&
              offsetof(K, region_bounds) == 112 && offsetof(K, region_count) == 304 && offsetof(K, reserved0) == 308 &&
              offsetof(K, const_pool) == 312 && abi::kCtxConstPoolOffset == 312);

bool diagnostic(const UnitIR& ir, std::string_view code) {
    const auto v = verify_ir(ir);
    return !v.ok && std::ranges::any_of(v.diagnostics, [&](const auto& d) { return d.code == code; });
}

UnitIR load(const fs::path& file, std::vector<fs::path>* files = nullptr) {
    auto ir = load_jots_with_imports(file, files);
    if (!ir) throw std::runtime_error(ir.error().str());
    return std::move(*ir);
}

bool import_error(const fs::path& file, std::string_view code) {
    const auto ir = load_jots_with_imports(file);
    return !ir && ir.error().message.contains(code);
}

void imports(const fs::path& dir) {
    const auto root = dir / "root.jots", sub = dir / "sub";
    fs::create_directory(sub);
    for (const auto* path : {"", " ", "a b.jots", "a\tb.jots", "a\\b.jots", "d:x.jots", "/a.jots", "../b.jots",
                             "a/../b.jots", "a.jots/", "a.jots.bak", "a.JOTS", "x.jotb", "x\"y.jots"}) {
        put(root, std::format("@import \"{}\"\n", path));
        check(import_error(root, "ir.import_bad_path"), std::format("bad import path '{}'", path));
    }
    for (const auto* bad : {"@import lib.jots", "@import[x] \"lib.jots\"", "@import \"lib.jots\" {\n}"}) {
        put(root, bad);
        check(import_error(root, "ir.import_bad_path"), bad);
    }
    put(root, "@import \"./root.jots\"\n");
    check(import_error(root, "ir.import_cycle"), "canonical self import");
    put(root, "@import \"lib.jots\"\n");
    const auto lib = dir / "lib.jots";
    check(import_error(root, "ir.import_not_found"), "missing library");
    put(lib, "@import \"root.jots\"\n");
    check(import_error(root, "ir.import_cycle"), "two-file cycle");
    for (const auto* bad : {"unit x", "module m", "cap.grant(none)", "axiom spec", "topology t", "wave pipe", "silicon[x86]", "unknown"}) {
        put(lib, std::format("@{}\n", bad));
        check(import_error(root, "ir.import_bad_directive"), bad);
    }

    const std::string leaf = "@const bytes _a1 = hex(01)\n", left = "@const bytes L = hex(0203)\n",
                      right = "@const bytes R = hex(04)\n", entry = s1::program("none", "wave.return(%z)");
    put(sub / "a..b.jots", leaf);
    put(sub / "l.jots", "@import \"a..b.jots\"\n" + left + std::string(nested_types));
    put(sub / "r.jots", "@import \"./a..b.jots\"\n" + right);
    put(root, "@import \"sub/l.jots\"\n@import \"sub/r.jots\"\n@import \"./sub/l.jots\"\n" + entry);
    std::vector<fs::path> files;
    const auto ir = load(root, &files);
    check(files.size() == 3 && ir == parse(leaf + left + std::string(nested_types) + right + entry) && verify_ir(ir).ok && load(root) == ir,
          "relative DFS post-order, canonical diamond and direct duplicate");
    const auto bytes = serialize_jotb(ir);
    const auto back = require(deserialize_jotb(bytes));
    const auto hash = merkle_root(ir);
    check(back == ir && serialize_jotb(back) == bytes && merkle_root(back) == hash && !back.count("import"), "merged IR bijection");
    put(sub / "a..b.jots", "@const bytes _a1 = hex(ff)\n");
    const auto changed = merkle_root(load(root));
    check(changed != hash && ProofCache::cache_key(changed) != ProofCache::cache_key(hash), "transitive table changes proof identity");

    auto edge = [](int i) { return std::format("@import \"f{}.jots\"\n", i); };
    auto file = [&](int i) { return dir / std::format("f{}.jots", i); };
    put(root, edge(1));
    for (int i = 1; i < 32; ++i) put(file(i), edge(i + 1));
    put(file(32), leaf);
    check(load(root) == parse(leaf), "32 nested imports");
    put(file(32), edge(33));
    put(file(33), leaf);
    check(import_error(root, "ir.import_depth"), "33 nested imports");
    std::string fan;
    for (int i = 1; i <= 65; ++i) {
        put(file(i), std::format("@const bytes t{} = hex(00)\n", i));
        if (i <= 64) fan += edge(i);
    }
    put(root, fan + edge(1));
    check(load(root).count("const") == 64, "64 distinct files plus duplicate");
    put(root, fan + edge(65));
    check(import_error(root, "ir.import_limit"), "65 distinct files");
}

constexpr std::string_view tables = "@const bytes Pad = hex(ab)\n@const bytes T = hex(0182038405860788f9fafbfcfdfeff80)\n";
UnitIR indexed(unsigned width) {
    const auto ty = std::format("u{}", width * 8);
    const auto ops = std::format("%v:{} = const.load<{}>(T, x)\n  %r:u64 = {}", ty, ty,
                                 width == 8 ? "iadd(%v, 0)" : "cast.zext<u64>(%v)");
    return parse(std::string(tables) + format_jots(scalar_ir("u64", "u64", "u64", ops)));
}

void tables_and_jit() {
    const Bytes expected{0xab,0,0,0,0,0,0,0, 1,0x82,3,0x84,5,0x86,7,0x88, 0xf9,0xfa,0xfb,0xfc,0xfd,0xfe,0xff,0x80, 0,0,0,0,0,0,0,0};
    const auto pool = build_const_pool(parse(tables)).value();
    check(pool && pool->bytes == expected && pool->tables == std::vector<ConstTable>{{"Pad",0,1},{"T",8,16}}, "pool layout and sentinel");
    uint8_t byte = 0;
    for (unsigned width : {1u, 2u, 4u, 8u}) {
        const OpUnit op(indexed(width));
        const uint64_t n = 16 / width;
        auto test = [&](uint64_t index) {
            uint64_t want = 0;
            if (index < n) std::memcpy(&want, expected.data() + 8 + index * width, width);
            const auto r = op.call({GA::u64(1), GA::region(&byte, 1), GA::u64(index), GA::u64(0)});
            check(r.gpr_bits == want, std::format("const.load<u{}> index {}", width * 8, index));
        };
        for (uint64_t i = 0; i <= n + 1; ++i) test(i);
        test(UINT64_MAX);
    }
}

void scale() {
    check(kMaxFunctionSpans == 1024 && kSpillMaxFrame == 4096 && kCallGraphMaxStack == 16384 && kCallGraphMaxDepth == 16 &&
          kWhileMaxSteps == 1099511627776 && kCertSchema == "JOT-CERT/6" && kProofCacheSchema == "JOT-CACHE/6" &&
          kHybridVerifierSchema.starts_with("JOT-HYBRID/8 "), "S2 budgets and schema compatibility");
    Bytes code;
    std::vector<FunctionSpan> spans;
    X64Policy policy;
    policy.call_graph = true;
    for (uint32_t i = 0; i < 1025; ++i) {
        code.resize(i * 64, 0x90);
        code.push_back(0xc3);
        spans.push_back({std::format("f{}", i), i * 64, 1});
        if (i == 1023) {
            const auto c = verify_x64(code, {}, policy, spans);
            check(c.verified && c.fn_count == 1024 && c.fn_spans == spans && certificate_intact(c), "1024 aligned function spans");
        }
    }
    const auto c = verify_x64(code, {}, policy, spans);
    check(!c.verified && reports(c, "cfi.span_layout") && c.diagnostics.front().message.contains("1024"), "1025th function refused");
}

UnitIR table_program() {
    auto text = s1::program("none", "%n:u64 = const.len(T)\n  %last:u64 = isub(%n, 1)\n"
                                  "  %v:u8 = const.load<u8>(T, %last)\n  %r:u64 = cast.zext<u64>(%v)\n  wave.return(%r)");
    const std::string zero = "cast.trunc<u8>(%z)";
    text.replace(text.find(zero), zero.size(), "const.load<u8>(T, %k)");
    return parse(std::string(tables) + text);
}

void aot_tables(const fs::path& dir, const s1::Entry& e) {
    const auto in = e.input();
    const auto& bytes = in.contract.const_pool->bytes;
    const auto exe = dir / "table.exe";
    for (const auto fmt : {F::CoffObj, F::PeDll, F::ElfObj, F::ElfSo, F::PeExe, F::ElfExe}) {
        const auto out = require(aot::emit_binary(in, fmt));
        const Image25 img(out.bytes);
        const auto at = img.bytes.find(Image25(bytes).bytes);
        check(at != img.bytes.npos && at % 8 == 0 && out.bytes == require(aot::emit_binary(in, fmt)).bytes,
              "deterministic aligned AOT table bytes");
        if (aot::is_exe(fmt)) {
            const auto layout = fmt == F::PeExe ? s1::pe(img, out, false) : s1::elf(img, out);
            check(at >= layout.ro && at + bytes.size() <= layout.ro + out.rodata_bytes && (at - layout.ro) % 64 == 0,
                  "standalone read-only pool");
            if (fmt != s1::native) continue;
            put(exe, img.bytes);
#ifndef _WIN32
            fs::permissions(exe, fs::perms(0755));
#endif
            s1::run(exe, {}, 0x80);
            continue;
        }
        const auto record = fmt == F::CoffObj || fmt == F::PeDll ? img.coff(fmt == F::PeDll, out.exports)
                                                                : img.elf(fmt == F::ElfSo, false, out.exports);
        check(record.contains(to_hex(in.ir_root)) && record.contains(to_hex(in.cert_digest)), "AOT merged provenance");
        if (fmt == F::CoffObj || fmt == F::ElfObj)
            check(img.bytes.contains("__jot_const_pool_" + in.unit_name), "relocatable pool symbol");
        if (fmt == Library25::format) {
            const auto path = dir / (fmt == F::PeDll ? "table.dll" : "table.so");
            put(path, img.bytes);
            const Library25 lib(path);
            alignas(64) std::array<uint8_t, 32> data;
            data.fill(0xcc);
            const auto fn = lib.symbol<uint64_t (*)(uint8_t*)>("jot_" + in.unit_name);
            check(fn(data.data()) == 0x80 && std::equal(bytes.begin() + 8, bytes.begin() + 24, data.begin()) &&
                  std::all_of(data.begin() + 16, data.end(), [](auto b) { return b == 0; }), "live C ABI table lookup and zero tail");
        }
    }
}

constexpr std::string_view script = "#!/bin/sh\necho 'This script was written and made executable by jot.'\n";
void old_file(const fs::path& path) {
    put(path, std::string(512, 'x'));
#ifndef _WIN32
    fs::permissions(path, fs::perms(0644));
#endif
}
void payload(const fs::path& path) {
    check(file25(path) == script, "complete script, no old file tail");
#ifndef _WIN32
    check((fs::status(path).permissions() & fs::perms::mask) == fs::perms(0755), "fs_write_exec sets 0755");
    s1::run(path, {}, 0, "This script was written and made executable by jot.\n");
#endif
}

void greeting(const fs::path& dir) {
    const auto src = fs::path(__FILE__).parent_path().parent_path() / "examples";
    const auto main = dir / "cli_multi_greet.jots", lib = dir / "cli_multi_lib.jots";
    fs::copy_file(src / main.filename(), main);
    fs::copy_file(src / lib.filename(), lib);
    const auto raw = file25(lib);
    check(diagnostic(parse(file25(main)), "ir.unresolved_import"), "unresolved entry");
    const s1::Entry e(load(main));
    const auto in = e.input();
    check(e.ir.directives[0].name == "module" && e.ir.directives[1].name == "cap.grant" && e.ir.directives[2].name == "const" &&
          e.ir.count("const") == 4 && e.ir.count("fn") == 4 && !e.ir.count("import") && e.cert.fn_count == 6 &&
          e.cert.used_caps == (kCapArgs | kCapFsWrite | kCapStdio), "merged entry, helpers and gate");
    auto exe = dir / "greet.exe";
    const auto [rc, meta] = review_cli_json(dir, s1::native == F::PeExe
        ? L"jot.exe build cli_multi_greet.jots --format pe-exe -o greet.exe --no-cache --json"
        : L"jot.exe build cli_multi_greet.jots --format elf-exe -o greet.exe --no-cache --json");
    const auto image = require(aot::emit_binary(in, s1::native));
    check(!rc && meta.contains(to_hex(in.ir_root)) && file25(exe) == Image25(image.bytes).bytes, "build merged CLI");
    const auto [bad, why] = review_cli_json(dir, L"jot.exe build cli_multi_greet.jots --format elf-exe -o ./cli_multi_lib.jots --no-cache --json");
    check(bad && why.contains("overwrite an imported file") && file25(lib) == raw, "build preserves imported inputs");
    s1::run(exe, {}, 0, "Hello, world!\n");
    s1::run(exe, {"Grace Hopper"}, 0, "Hello, Grace Hopper!\n");
    s1::run(exe, {"Ada", "new.sh"}, 0, "Hello, Ada!\n");
    payload(dir / "new.sh");
    old_file(dir / "old.sh");
    s1::run(exe, {"Ada", "old.sh"}, 0, "Hello, Ada!\n");
    payload(dir / "old.sh");
    s1::run(exe, {"", "unused.sh"}, 1);
    s1::run(exe, {"Ada", ""}, 3, "Hello, Ada!\n");
    check(!fs::exists(dir / "unused.sh"), "invalid name has no output");

    const auto u = require(ExecutableUnit::load(e.code, e.cert, generic_abi, in.contract.min_align));
    alignas(64) uint8_t arg[64]{}, path[4096]{}, out[128]{};
    const std::array args{GA::region_mut(arg, 64), GA::region_mut(path, 4096), GA::region_mut(out, 128)};
    CapPolicy policy;
    policy.capture_stdio = true;
    policy.fs_sandbox_root = dir;
    policy.allowed_caps = in.contract.granted_caps;
    const auto invoke = [&] { return require(ffi_call_wave_supervised(u, in.contract, args, policy)); };
    const auto anon = invoke();
    check(!anon.value.gpr_bits && anon.io.stdout_captured == "Hello, world!\n" && anon.io.io_ops == 2 && anon.io.io_bytes == 14,
          "supervised helper reads WORLD through r10");
    old_file(dir / "jit.sh");
    policy.cli_args = {"Ada", "jit.sh"};
    const auto named = invoke();
    check(!named.value.gpr_bits && named.io.stdout_captured == "Hello, Ada!\n" && named.io.io_ops == 5 &&
          named.io.io_bytes == 3 + 6 + 12 + script.size() && named.io.last_error.empty(), "supervised CLI accounting");
    payload(dir / "jit.sh");
    for (const auto missing : {kCapArgs, kCapFsWrite}) {
        policy.allowed_caps = in.contract.granted_caps & ~uint32_t(missing);
        check(!ffi_call_wave_supervised(u, in.contract, args, policy), "supervised missing grant");
    }
}
}  // namespace s2

void suite_phase_s2_self_hosting_extensions(const s1::Entry& table, std::string_view bench) {
    const auto start = bench.find("\"phase_s2\":{");
    check(start != bench.npos, "S2 benchmark section");
    const auto section = bench.substr(start);
    check(section.contains("\"unit\":\"cli_multi_greet\"") && section.contains("\"runs_total\":9,\"runs_passed\":9") &&
          section.contains("\"self_contained_ir\":true") && section.contains("\"temp_dir_removed\":true,\"passed\":true"),
          "S2 merged benchmark and native runs");
    const TempCache dir;
    s2::imports(dir.path);
    s2::tables_and_jit();
    s2::scale();
    s2::aot_tables(dir.path, table);
    s2::greeting(dir.path);
}

namespace s2 {
template<class Expect>
void review_imports(const fs::path& dir, Expect expect) {
    const auto path = dir / "entry.jots";
    for (char byte : {'\0', '\x1f', '\x7f', '\x80'}) {
        const std::string header = std::string("\"x") + byte + ".jots\"";
        put(path, "@import " + header + "\n");
        const auto result = parse_import_path(header);
        expect(!result && result.error().starts_with("ir.import_bad_path") && import_error(path, "ir.import_bad_path"),
               std::format("S2 load_jots_with_imports: byte 0x{:02x} needs ir.import_bad_path", uint8_t(byte)).c_str());
    }
    put(path, "@import \"//server/lib.jots\"\n");
    expect(import_error(path, "ir.import_bad_path"), "S2 absolute // path is reported as a comment instead of ir.import_bad_path");
    put(path, "@import   \"missing.jots\"  \n");
    auto [rc, out] = review_cli_json(dir, L"jot.exe fmt entry.jots");
    std::erase(out, '\r');
    const auto formatted = "@import \"missing.jots\"\n";
    expect(!rc && (out == formatted || file25(path) == formatted), "S2 jot fmt must canonicalize without opening the imported file");

    const auto examples = fs::path(__FILE__).parent_path().parent_path() / "examples";
    const auto lib = dir / "cli_multi_lib.jots";
    fs::copy_file(examples / lib.filename(), lib);
    put(path, file25(examples / "cli_multi_greet.jots"));
    std::vector<fs::path> dependencies;
    const auto merged = load(path, &dependencies);
    check(dependencies.size() == 1 && fs::equivalent(dependencies.front(), lib), "S2 canonical library dependency");
    load(lib, &dependencies);
    expect(dependencies.empty(), "S2 loading a file without imports leaves stale dependencies in the output vector");
    const auto hash = to_hex(merkle_root(merged));
    const auto [verified, meta] = review_cli_json(dir, L"jot.exe verify entry.jots --json --cache-dir cache");
    expect(!verified && meta.contains(hash) && meta.contains("\"stored\":true"), "S2 jot verify must cache the merged unit");
    const auto [viewed, view] = review_cli_json(dir, L"jot.exe view entry.jots --json --no-hybrid --no-emu");
    expect(!viewed && view.contains("const_pool") && view.contains("const_load") && view.contains("args_count") &&
           view.contains("fs_write_exec") && view.contains("greet_byte"), "S2 jot view must project the imported declarations and operations");
    const auto [ran, run] = review_cli_json(dir, L"jot.exe run entry.jots --allow stdio,args,fs_write --sandbox . --arg Ada --json --cache-dir cache");
    expect(!ran && run.contains("Hello, Ada!") && run.contains("\"io_ops\":3,\"io_bytes\":15"), "S2 jot run --arg on merged CLI");
    const auto source = file25(lib);
    auto changed = source;
    changed.replace(changed.find("48656c6c6f"), 2, "68");
    put(lib, changed);
    const auto [reran, rerun] = review_cli_json(dir, L"jot.exe run entry.jots --allow stdio,args,fs_write --sandbox . --arg Ada --json --cache-dir cache");
    expect(!reran && rerun.contains("hello, Ada!") && !rerun.contains("Hello, Ada!"), "S2 cached run must see a changed imported byte");
    const Example demo{format_jots(merged), merged, generic_abi, {}};
    for (auto name : {"HELLO", "Arg", "greet_len"}) {
        const auto bad = mutate(demo, "@unit", std::format("@const bytes {} = hex(00)\n@unit", name));
        expect(diagnostic(bad, "ir.const_duplicate"), std::format("S2 duplicate @const name {}", name).c_str());
    }
    expect(diagnostic(mutate(demo, "@unit", std::string(nested_types) + "@const bytes Packet = hex(01)\n@unit"), "ir.const_duplicate"),
           "S2 @type and @const name collision");
    expect(diagnostic(mutate(demo, "const.load<u8>(WORLD, j)", "const.load<u8>(Absent, j)"), "ir.const_op"),
           "S2 missing table in helper");
    expect(!compile_unit(mutate(demo, "r9, r10, r11", "r9, r11")), "S2 helper const.load without hidden context register");
    for (auto grants : {"args, stdio", "fs_write, stdio"}) {
        const auto denied = mutate(demo, "args, fs_write, stdio", grants);
        expect(diagnostic(denied, "ir.cap_ungranted") && !compile_unit(denied), "S2 required capability missing");
    }
    expect(diagnostic(mutate(demo, " = cap.args_count()", " = cap.args_count(0)"), "ir.cap_op") &&
           diagnostic(mutate(demo, "Path, %plen, Out, %slen", "Path, %plen, Out"), "ir.cap_op"), "S2 capability arity");
    const auto module = [&](std::string_view from, std::string_view to) { return verify_ir(mutate(demo, from, to)).ok; };
    expect(module("max_depth=1", "max_depth=16") && !module("max_depth=1", "max_depth=17"), "S2 depth limit");
    expect(module("max_stack_bytes=512", "max_stack_bytes=16384") && !module("max_stack_bytes=512", "max_stack_bytes=16385"), "S2 stack limit");
    expect(module("max_scratch=256", "max_scratch=4096") && !module("max_scratch=256", "max_scratch=4104"), "S2 scratch limit");
    expect(verify_ir(swap22("1099511627776")).ok && !verify_ir(swap22("1099511627777")).ok, "S2 while budget limit");
}

template<class Expect>
void review_tables(const s1::Entry& table, Expect expect) {
    const auto body = s1::program("none", "wave.return(%z)");
    for (auto bad : {"bytes T = hex(0A)", "bytes T = hex(012)", "bytes T = hex()", "bytes T = hex(gg)", "bytes T = hex(0x00)",
                     "bytes 9x = hex(00)", "bytes a-b = hex(00)", "u8 T = hex(00)", "bytes T = hex(00) {\n}"}) {
        expect(diagnostic(parse(std::format("@const {}\n{}", bad, body)), "ir.const_invalid"), bad);
    }
    const std::string full(2 * 65536, 'a');
    expect(diagnostic(parse("@const bytes T = hex(" + full + "00)\n" + body), "ir.const_invalid"), "S2 table over 65536 bytes");
    std::string text;
    for (int i = 0; i < 16; ++i) text += std::format("@const bytes t{} = hex({})\n", i, full);
    const auto exact = verify_ir(parse(text + body));
    expect(exact.ok && exact.contract.const_pool && exact.contract.const_pool->bytes.size() == 1048576 + 8, "S2 1 MiB plus sentinel");
    expect(diagnostic(parse(text + "@const bytes extra = hex(00)\n" + body), "ir.const_invalid"), "S2 pool over 1 MiB");

    const auto source = [&](std::string_view line) {
        return parse("@const bytes T = hex(010203)\n" + s1::program("none", std::string(line) + "\n  wave.return(%z)"));
    };
    for (auto bad : {"%x:u32 = const.load<u32>(T, 0)", "%x:u16 = const.load<u16>(T, 0)", "%x:i8 = const.load<i8>(T, 0)",
                     "%x:u16 = const.load<u8>(T, 0)", "%x:u8 = const.load<u8>(Q, 0)", "%x:u8 = const.load<u8>(T)",
                     "%x:u32 = const.len(T)", "%x:u64 = const.len(Q)", "%x:u64 = const.len(T, 0)"}) {
        const auto ir = source(bad);
        expect(diagnostic(ir, "ir.const_op") && !compile_unit(ir), bad);
    }
    const auto narrow = source("%i:u8 = const.u8(1)\n  %x:u8 = const.load<u8>(T, %i)");
    expect(diagnostic(narrow, "ir.const_op") && !compile_unit(narrow), "S2 verify_ir accepts u8 SSA index for const.load");
    const auto missing = source("%x:u8 = const.load<u8>(T, %missing)");
    expect(diagnostic(missing, "ir.const_op") && !compile_unit(missing), "S2 verify_ir accepts an undefined const.load index");
    const auto hi = source("%x:u8 = const.load<u8>(T, 18446744073709551615)");
    expect(verify_ir(hi).ok && compile_unit(hi), "S2 UINT64_MAX literal index must be a valid out-of-range u64");
    const auto in = table.input();
    auto other = in;
    auto altered = std::make_shared<ConstPool>(*in.contract.const_pool);
    altered->bytes[8] ^= 1;
    other.contract.const_pool = altered;
    expect(!aot::emit_binary(other, F::ElfObj) && !aot::emit_binary(other, F::PeExe), "S2 AOT accepts a substituted pool");
    const auto u = require(ExecutableUnit::load(table.code, table.cert, generic_abi, in.contract.min_align));
    alignas(64) uint8_t bytes[32]{};
    const std::array args{GA::region_mut(bytes, 32, 8)};
    expect(!ffi_call_wave_generic(u, other.contract, args), "S2 JIT accepts a substituted pool");
    hv::UnitModel model;
    std::vector<hv::XInst> listing;
    TierReport tier;
    check(hv::preconditions(table.ir, table.code, table.cert, tier, model, listing) && !model.const_sites.empty(), "S2 bound sites");
    const auto& site = model.const_sites.front();
    expect(site.op.width == 1 && site.op.count == 16 && site.op.offset == 8 &&
           std::ranges::any_of(table.report.tier2.proofs, [](const auto& p) { return p.contains("const bounds"); }),
           "S2 table guard proof missing");
    // Static verifier checks only. Re-certify each changed listing so stale hashes cannot explain rejection.
    auto rejects = [&](size_t pc, uint8_t mask) {
        auto code = table.code;
        code.at(pc) ^= mask;
        return !hybrid_accepts(table.ir, code);
    };
    expect(rejects(site.jae - 1, 1), "S2 wrong element count accepted");
    expect(rejects(site.jae + (table.code.at(site.jae) == 0x0f ? 1 : 0), 1), "S2 wrong unsigned bound accepted");
    expect(rejects(site.load - 4, 8), "S2 wrong context slot accepted");
    expect(rejects(site.skip - 1, 8), "S2 wrong table offset accepted");
}

template<class Expect>
void review_caps(const fs::path& dir, Expect expect) {
    expect(kOpArgsCount == 7 && kOpFsWriteExec == 8 && kCapOpMax == 8 && required_cap_bit(7) == kCapArgs &&
           required_cap_bit(8) == kCapFsWrite && std::string_view(cap_op_name(7)) == "args_count" &&
           std::string_view(cap_op_name(8)) == "fs_write_exec", "S2 operation names, ids and permissions");
    // Check the S1-compatible mask by the permissions it grants, including both single-grant cases.
    bool masks_ok = true;
    for (uint32_t mask = 0; mask <= kAllCapsMask; ++mask) {
        const auto ops = s1::rt::allowed_ops(mask);
        const auto allows = [&](uint32_t id) { return (ops & (uint64_t(1) << s1::rt::permission_op(id))) != 0; };
        masks_ok &= allows(7) == bool(mask & kCapArgs) && allows(8) == bool(mask & kCapFsWrite) && !allows(0) && !allows(9);
    }
    expect(masks_ok, "S2 standalone operation permissions across all grant masks");
    Bytes path{'a','.','s','h'}, data{'x',0,'y'};
    hv::p22::CapHost host(17, kCapArgs | kCapFsWrite | kCapFsRead, kCapOpMax);
    host.nonempty_args(5);
    auto model = [&](uint32_t op) {
        return host.io(op, {0, path.size(), 0, data.size()}, [&](size_t i) {
            return i == 0 ? hv::p22::CapBuf{0, 0, &path, false} : hv::p22::CapBuf{1, 0, &data, true};
        });
    };
    expect(model(0) == kCapFailure && model(9) == kCapFailure && model(UINT32_MAX) == kCapFailure && !host.io_ops,
           "S2 out-of-range model op ids");
    expect(model(7) == 5 && host.io_ops == 1 && !host.io_bytes && host.ok_by_op[7] == 1, "S2 reference args_count");
    expect(model(8) == 3 && host.io_ops == 2 && host.io_bytes == 3 && host.ok_by_op[8] == 1, "S2 reference fs_write_exec");
    data.assign(3, 0);
    expect(model(kOpFsRead) == 3 && data == Bytes{'x',0,'y'}, "S2 model file readback");
    host.max_ops = host.io_ops;
    expect(model(7) == kCapFailure && model(8) == kCapFailure && host.fail_by_op[7] == 1 && host.fail_by_op[8] == 1,
           "S2 per-op failure counts");

    CapPolicy policy;
    policy.fs_sandbox_root = dir;
    policy.cli_args = {"", "a", "b c"};
    policy.max_io_ops = 1;
    policy.max_io_bytes = 0;
    K ctx{};
    CapContext cap;
    cap.ctx = &ctx;
    cap.policy = &policy;
    ctx.cap_ctx = &cap;
    cap.region_count = ctx.region_count = 2;
    cap.regions[0] = ctx.region_bounds[0] = {uintptr_t(path.data()), path.size(), false};
    cap.regions[1] = ctx.region_bounds[1] = {uintptr_t(data.data()), data.size(), false};
    cap_detail::ActiveScope active(&ctx, &cap);
    auto call = [&](uint32_t op, uint64_t n = 4, uint64_t len = 3) {
        ctx.cap_args[0] = uintptr_t(path.data());
        ctx.cap_args[1] = n;
        ctx.cap_args[2] = uintptr_t(data.data());
        ctx.cap_args[3] = len;
        return cap_detail::dispatch(op, &ctx);
    };
    auto& io = cap.telemetry;
    cap.effective_caps = kCapArgs;
    expect(call(8) == kCapFailure && io.last_error == "cap.permission_denied" && !io.io_ops, "S2 write needs fs_write");
    expect(call(7) == 3 && io.io_ops == 1 && !io.io_bytes && call(7) == kCapFailure && io.last_error == "cap.quota_exceeded",
           "S2 args_count includes empty arguments, charges one operation and zero bytes");
    cap.effective_caps = kCapFsWrite;
    expect(call(7) == kCapFailure && io.last_error == "cap.permission_denied" && io.io_ops == 1, "S2 count needs args");
    expect(call(8) == kCapFailure && io.last_error == "cap.quota_exceeded" && io.io_ops == 1, "S2 executable write operation quota");
    policy.max_io_ops = 16;
    expect(call(8, 5) == kCapFailure && io.last_error == "cap.buffer_bounds" && call(8, 4, UINT64_MAX) == kCapFailure &&
           io.last_error == "cap.buffer_bounds", "S2 path and payload extents");
    policy.max_io_bytes = 2;
    expect(call(8) == kCapFailure && io.last_error == "cap.quota_exceeded" && !fs::exists(dir / "a.sh"), "S2 executable write byte quota");
    policy.max_io_bytes = 3;
    path[0] = 0;
    expect(call(8) == kCapFailure && io.last_error == "cap.sandbox_denied", "S2 embedded NUL in output path");
    path[0] = 'a';
    expect(call(8, 0) == kCapFailure && io.last_error == "cap.sandbox_denied", "S2 empty output path");
    expect(call(8) == 3 && io.io_bytes == 3 && file25(dir / "a.sh") == std::string("x\0y", 3), "S2 exact quota, binary payload");
#ifndef _WIN32
    expect((fs::status(dir / "a.sh").permissions() & fs::perms::mask) == fs::perms(0755), "S2 new supervised file mode");
#endif
}

}  // namespace s2

template<class Expect>
void review_phase_s2(const s1::Entry& table, const Phase21& p, const AotFixture& nt, Expect expect) {
    const TempCache dir;
    s2::review_imports(dir.path, expect);
    s2::review_tables(table, expect);
    s2::review_caps(dir.path, expect);

    // The byte forms ignore REX.W. Exercise both the generic and AOT verification paths.
    const auto& hash = p.hash;
    const auto& e = hash.entry;
    expect(!hybrid_accepts(hash.input.ir, replace_instruction(e, {0x48, 0x85, 0xc9}, 1, 0x84)),
           "S2 hybrid accepts test cl,cl in place of the 64-bit loop entry guard");
    expect(!hybrid_accepts(hash.input.ir, replace_instruction(e, {0x48, 0xff, 0xc9}, 1, 0xfe)),
           "S2 hybrid accepts dec cl in place of the 64-bit loop decrement");
    const auto guard = replace_instruction(nt.entry, {0x48, 0x85, 0xc9}, 1, 0x84);
    const auto latch = replace_instruction(nt.entry, {0x48, 0xff, 0xc8}, 1, 0xfe);
    // Tier 2 specifically promises a u64 width proof. A later emulator rejection of an
    // unsupported opcode must not hide a successful width proof on a byte instruction.
    const auto width = [&](const Bytes& code, const char* what) {
        const auto cert = certify_unit(nt.input.ir, code);
        const auto h = verify_hybrid(nt.input.ir, code, cert);
        expect(!h.verified, what);
        expect(!cert.verified || !h.tier2.pass, std::format("S2 AOT Tier 2 width proof accepted {}", what).c_str());
    };
    width(guard, "test cl,cl instead of test rcx,rcx");
    width(latch, "dec al instead of dec rax");
}

// 34. Rebuild from a private copy. Compare complete images, then check the
// loader's view and recompute the provenance from the original input bytes.
namespace s3 {
using s1::put;
constexpr bool windows = s1::native == s1::F::PeExe;
constexpr auto native = windows ? "pe-exe" : "elf-exe";
constexpr auto cross = windows ? "elf-exe" : "pe-exe";
constexpr auto compiler = windows ? "jotc2.exe" : "jotc2";
constexpr auto source = "stage1/jotc.jots";

std::string digest(std::string_view bytes) { return to_hex(sha256(bytes)); }

std::string build(const fs::path& dir, std::string input, std::string output, std::string format = native,
                  std::string driver = compiler) {
    std::vector<std::string> args{input, output};
    if (!format.empty()) args.push_back(format);
    const auto path = dir / output;
    fs::remove(path);
    const auto [rc, line] = s1::child(dir / driver, args);
    const auto bytes = file25(path);
    check(!rc && !bytes.empty() && line == std::format("BUILT {} ({} B)\n", output, bytes.size()),
          std::format("{} {} -> {}: exit {}, {}", driver, input, output, rc, line));
#ifndef _WIN32
    check((fs::status(path).permissions() & fs::perms::mask) == fs::perms(0755), "jotc mode 0755");
#endif
    return bytes;
}

// Stage 1 maps .text first, then a separate read-only segment containing
// .rodata and the note. No loader or dynamic linker may be required.
s1::Layout elf(const Image25& b, aot::EmitResult& sizes) {
    check(b.u32(0) == 0x464c457f && b.u16(4) == 0x102 && b.u16(16) == 3 && b.u16(18) == 62 &&
          b.u32(20) == 1 && b.u16(52) == 64 && b.u16(54) == 56 && b.u16(56) == 6 && b.u16(58) == 64,
          "S3 static-PIE x86-64 ELF64 ET_DYN");
    const auto x = b.u64(32), r = x + 56, w = r + 56, n = w + 56, stack = n + 56;
    s1::pie_dynamic(b, stack + 56, b.u64(r + 8) + b.u64(r + 32));
    uint64_t end = 0;
    for (auto h : {x, r, w}) {
        const auto va = b.u64(h + 16), off = b.u64(h + 8), len = b.u64(h + 32);
        check(b.u32(h) == 1 && b.u32(h + 4) == (h == x ? 5u : h == r ? 4u : 6u) &&
              va >= end && va % 4096 == 0 && off % 4096 == 0 && b.u64(h + 48) == 4096 &&
              off <= b.bytes.size() && len <= b.bytes.size() - off &&
              (h == w ? !len && b.u64(h + 40) == s1::rt::data_bytes(s1::rt::Os::Linux) : len && len == b.u64(h + 40)),
              "S3 disjoint RX/R/RW PT_LOAD ranges");
        end = va + b.u64(h + 40);
    }
    const auto note = b.u64(n + 8), ro = b.u64(r + 8);
    sizes.text_bytes = b.u64(x + 32);
    sizes.rodata_bytes = note - ro;
    sizes.cert_bytes = b.u64(n + 32);
    check(b.u64(24) == b.u64(x + 16) && b.u32(n) == 4 && b.u32(n + 4) == 4 && note >= ro &&
          b.u64(n + 16) == b.u64(r + 16) + note - ro && sizes.rodata_bytes + sizes.cert_bytes == b.u64(r + 32) &&
          b.u32(stack) == 0x6474e551 && b.u32(stack + 4) == 6, "S3 entry, PT_NOTE and non-executable GNU_STACK");
    const auto sh = [&](size_t i) { check(i < b.u16(60), "ELF section index"); return b.u64(40) + 64 * i; };
    const auto names = b.u64(sh(b.u16(62)) + 24);
    std::map<std::string_view, size_t> sections;
    for (size_t i = 1; i < b.u16(60); ++i) {
        const auto h = sh(i);
        check(b.u32(h + 4) != 6 && b.u32(h + 4) != 11, "S3 no dynamic sections");
        sections.emplace(b.name(names + b.u32(h)), h);
    }
    for (const auto& [name, h] : std::map<std::string_view, size_t>{{".text", x}, {".rodata", r}, {".note.jot.cert", n}, {".bss", w}}) {
        const auto s = sections.at(name);
        check(b.u32(s + 4) == (h == n ? 7u : h == w ? 8u : 1u) && b.u64(s + 8) == (h == x ? 6u : h == w ? 3u : 2u) &&
              b.u64(s + 16) == b.u64(h + 16) && b.u64(s + 24) == b.u64(h + 8) &&
              b.u64(s + 32) == (h == r ? sizes.rodata_bytes : b.u64(h + 40)), "S3 ELF sections agree with segments");
    }
    check(b.u32(note) == 4 && b.name(note + 12) == "JOT" && b.u32(note + 8) != 0 &&
          (size_t(b.u32(note + 4)) + 19) / 4 * 4 == sizes.cert_bytes, "S3 JOT note descriptor");
    return {b.u64(x + 8), ro, note, b.u64(w + 16), 0, b.u64(24), b.u64(r + 16), 0};
}

// Walk actual instructions, so an immediate that happens to contain 0f 05
// is data. Check both the branch targets and the hidden ctx convention.
void user_code(std::string_view text, size_t gate) {
    const View code(reinterpret_cast<const uint8_t*>(text.data()), text.size());
    const auto body = (gate + 24 + 63) / 64 * 64;
    hv::xdec::Cursor c{code, body};
    std::set<size_t> boundaries, targets;
    size_t frames = 0, returns = 0, calls = 0, gates = 0;
    while (c.p < code.size()) {
        const size_t pc = c.p;
        boundaries.insert(pc);
        const bool word = code[c.p] == 0x66, rep = code[c.p] == 0xf3;
        if (word || rep) ++c.p;
        const uint8_t rex = c.p < code.size() && (code[c.p] & 0xf0) == 0x40 ? c.u8() : uint8_t(0);
        hv::XInst x;
        check(hv::xdec::decode_legacy(c, x, rex, word, rep) &&
              !(x.two_byte && (x.op2 == 5 || x.op2 == 0x34)) && !(x.op == 0xff && x.digit >= 2),
              std::format("S3 invalid user instruction at {:#x}", pc));
        if (x.op == 0x55 && x.embedded == 5) {  // push rbp, not 41 55 (push r13)
            ++frames;
            check(text.substr(pc, 11) == "\x55\x48\x89\xe5\x41\x54\x41\x55\x48\x81\xec" &&
                  !(Image25(code).u32(pc + 11) % 16), "S3 aligned frame with preserved rbp/r12/r13");
        }
        if (x.op == 0xc3) ++returns;
        if (x.call && x.target == int64_t(gate)) {
            ++gates;
        } else if (x.target != -1) {
            targets.insert(size_t(x.target));
            if (x.call) {
                ++calls;
                check(pc >= 3 && text.substr(pc - 3, 3) == "\x4d\x89\xe2" &&
                      text.substr(size_t(x.target), 1) == "\x55", "S3 call.direct passes KernelCtx in r10");
            }
        }
    }
    check(c.p == code.size() && frames && frames == returns && calls && gates &&
          std::ranges::includes(boundaries, targets), "S3 user code frames, calls and branch boundaries");
}

void image(const fs::path& dir, const ConstPool& pool, std::string_view bytes, bool win) {
    const Image25 b(View(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()));
    const auto table = [&](const std::string& name) {
        const auto* t = pool.find(name);
        check(t != nullptr, name);
        return View(pool.bytes).subspan(t->offset, t->size);
    };
    const std::string os = win ? "WIN" : "LINUX";
    const auto start = table("START_" + os), dispatch = table("DISPATCH_" + os);
    const auto gate = (start.size() + dispatch.size() + 15) / 16 * 16;
    aot::EmitResult sizes;
    s1::Layout l{};
    if (win) {
        const size_t t = size_t(b.u32(60)) + 24 + 240;
        sizes.text_bytes = b.u32(t + 8);
        sizes.rodata_bytes = b.u32(t + 48);
        sizes.cert_bytes = b.u32(t + 128);
        l = s1::pe(b, sizes, true, gate + 16);
    } else {
        l = elf(b, sizes);
    }
    const auto text = bytes.substr(l.text, sizes.text_bytes);
    check(text.size() == sizes.text_bytes && gate + 24 < text.size() &&
          !std::memcmp(text.data() + gate, tcb_detail::kCapGateStub, 16) &&
          b.u64(l.text + gate + 16) == l.image_base + l.text_va + start.size(), "S3 sealed 24-byte gate routes to dispatcher");
    user_code(text, gate);
    check(b.u64(l.ro) == 94 && b.u64(l.ro + 8) == 23 && b.u64(l.ro + 16) == 16777216 &&
          b.u64(l.ro + 24) == 268435456 && b.u64(l.ro + 32) == 4 && !b.u64(l.ro + 40), "S3 caps, quotas and regions");
    for (size_t i = 0; i < 4; ++i)
        check(b.u64(l.ro + 48 + 16*i) == 8 + 8*i && b.u64(l.ro + 56 + 16*i) == (i ? 4194304u : 4096u),
              "S3 KernelCtx parameter offsets and provisioned lengths");
    check(bytes.substr(l.ro + 320, pool.bytes.size()) == Image25(pool.bytes).bytes, "S3 aligned constant pool matches Stage 0");

    // Verify all bytes of both linked blobs. Resolve fixups using the decoded
    // virtual addresses, including the relative call into the entry function.
    for (const auto& name : {"START_" + os, "DISPATCH_" + os}) {
        const auto raw = table(name), fixes = table(name + "_FIX");
        const size_t at = name.starts_with("START") ? 0 : start.size();
        std::string linked(Image25(raw).bytes);
        const Image25 rows(fixes);
        for (size_t i = 0; i < fixes.size(); i += 8) {
            const auto pos = rows.u16(i), sym = rows.u16(i + 2);
            const auto off = rows.u32(i + 4);
            check(size_t(pos) + 4 <= raw.size() && sym <= 3, "S3 runtime fixup range");
            const auto base = sym == 0 ? l.ro_va : sym == 1 ? l.state : l.iat;
            const auto next = l.text_va + at + pos + 4;
            const auto target = uint64_t(int64_t(next) + b.get<int32_t>(l.text + at + pos));
            if (sym == 3) {
                check(target >= l.text_va + gate + 24 && target < l.text_va + text.size() &&
                      b.get<uint8_t>(l.text + target - l.text_va) == 0x55, "S3 _start calls user entry");
            } else {
                check(target == base + off && (sym != 2 || (win && off < 88)), "S3 RIP-relative runtime target");
            }
            linked.replace(pos, 4, text.substr(at + pos, 4));
        }
        check(text.substr(at, raw.size()) == linked, "S3 linked " + name);
    }
    std::string record = std::format("JOT-AOT/1\nproducer=jotc-stage1/1\nformat={}\nunit=jotc\n", win ? "pe-exe" : "elf-exe");
    for (auto name : {"layout", "lexer", "imports", "parser", "codegen_x64", "sha256", "runtime_x64", "emit_exe", "jotc"}) {
        const auto file = std::string(name) + ".jots";
        record += "source=" + file + "\nsha256=" + digest(file25(dir / "stage1" / file)) + "\n";
    }
    record += "sha256_text=" + digest(text) + "\ngranted_caps=23\ncore_check=pass\n";
    check(record == (win ? bytes.substr(l.note, sizes.cert_bytes) : bytes.substr(l.note + 16, b.u32(l.note + 4))),
          "S3 provenance binds format, unit, all source hashes in DFS order, linked text and capabilities");
}

void bootstrap(const fs::path& dir, std::string_view bench) {
    const auto root = fs::path(__FILE__).parent_path().parent_path();
    fs::create_directory(dir / "stage1");
    for (const auto& f : fs::directory_iterator(root / "stage1"))
        if (f.path().extension() == ".jots") fs::copy_file(f.path(), dir / "stage1" / f.path().filename());
    const auto ir = s2::load(dir / source);
    const auto pool = build_const_pool(ir);
    check(pool && *pool && ir.count("fn") + 2 <= kMaxFunctionSpans && verify_ir(ir).ok, "S3 compiler IR and function limit");
    const auto [rc, report] = review_cli_json(dir, L"jot.exe verify --no-cache stage1/jotc.jots");
    check(!rc && report.contains("[tcb.ir]") && report.contains("RESULT: VERIFIED") &&
          report.contains(to_hex(merkle_root(ir))), "S3 uncached Stage 0 verification");
    const auto [status, log] = review_cli_json(dir, windows ?
        L"jot.exe build stage1/jotc.jots --no-cache --format pe-exe -o jotc1.exe" :
        L"jot.exe build stage1/jotc.jots --no-cache --format elf-exe -o jotc1");
    check(!status && log.contains("verify_ir VERIFIED") && log.contains("JOT-CERT/6 VERIFIED") &&
          log.contains("JOT-HYBRID/8 VERIFIED"), "S3 certified Stage 0 build");
    const std::string first = windows ? "jotc1.exe" : "jotc1", third = windows ? "jotc3.exe" : "jotc3";
    const auto one = file25(dir / first);
    const auto two = build(dir, source, compiler, native, first);
    const auto three = build(dir, source, third);
    check(two == three && digest(two) == digest(three), "S3 SHA-256(jotc2) == SHA-256(jotc3)");
    const auto other = build(dir, source, "other", cross);
    check(other == build(dir, source, "repeat", cross, third), "S3 cross-target fixed point");
    const auto& pe = windows ? two : other;
    const auto& linux_image = windows ? other : two;
    image(dir, **pool, pe, true);
    image(dir, **pool, linux_image, false);
    check(pe == build(dir, source, "mixed case.ExE", "") && linux_image == build(dir, source, "no suffix", "") &&
          pe == build(dir, source, "forced", "pe-exe") && linux_image == build(dir, source, "forced.exe", "elf-exe"),
          "S3 default extensions, explicit overrides and reproducible bytes");

    constexpr std::string_view key = "\"phase_s3\":";
    const auto pos = bench.find(key);
    check(pos != bench.npos, "S3 benchmark object");
    auto json = bench.substr(pos + key.size());
    ProjectionJson reader{json};
    check(reader.value(0), "S3 benchmark JSON");
    json = json.substr(0, json.size() - reader.s.size());
    check(json.contains(std::format(R"("format":"{}","functions":{},"const_pool_bytes":{},"stages":[)", native,
                                    ir.count("fn"), (*pool)->bytes.size())) &&
          json.contains(std::format(R"("fixed_point":true,"cross_format":"{}","cross_sha256":"{}","cross_deterministic":true,)", cross, digest(other))) &&
          json.contains(R"("runtime_tables_match_stage0":true,"units":[)") &&
          json.ends_with(R"("units_total":4,"units_passed":4,"runs_total":16,"runs_passed":16,"error":null,"temp_dir_removed":true,"passed":true})"),
          "S3 benchmark metadata, runtime parity, totals and cleanup");
    const auto stage = [&](const std::string& name, const std::string& bytes) {
        check(json.contains(std::format(R"("name":"{}","bytes":{},"sha256":"{}","ms":)", name, bytes.size(), digest(bytes))),
              "S3 benchmark stage matches independent bootstrap: " + name);
    };
    stage(first, one);
    stage(compiler, two);
    stage(third, three);
    fs::copy_file(root / "examples" / "cli_multi_lib.jots", dir / "cli_multi_lib.jots");
    for (const auto& [unit, runs] : std::map<std::string, int>{{"cli_hello_jot", 2}, {"cli_file_hash", 5},
                                                              {"cli_copy_upper", 4}, {"cli_multi_greet", 5}}) {
        const auto input = unit + ".jots";
        fs::copy_file(root / "examples" / input, dir / input);
        const auto exe = unit + ".exe";
        const auto artifact = build(dir, input, exe);
        check(json.contains(std::format(R"("unit":"{}","bytes":{},"runs_total":{},"runs_passed":{},"error":null,"passed":true)",
                                        unit, artifact.size(), runs, runs)), "S3 benchmark Stage 0 parity: " + unit);
    }
    put(dir / "a b", "hello");
    s1::run(dir / "cli_hello_jot.exe", {}, 0, "hello from standalone jot\n");
    s1::run(dir / "cli_file_hash.exe", {"a b"}, 0, "a430d84680aabd0b\n");
    s1::run(dir / "cli_file_hash.exe", {"missing"}, 2);
    s1::run(dir / "cli_copy_upper.exe", {"a b", "copied"}, 0, "OK\n");
    check(file25(dir / "copied") == "HELLO", "S3 ASCII uppercase");
    s1::run(dir / "cli_multi_greet.exe", {}, 0, "Hello, world!\n");
    s2::old_file(dir / "script.sh");
    s1::run(dir / "cli_multi_greet.exe", {"Grace Hopper", "script.sh"}, 0, "Hello, Grace Hopper!\n");
    s2::payload(dir / "script.sh");
}

void live(const fs::path& dir, std::string_view program, DWORD result, std::string_view out = {}, std::string_view in = {}) {
    put(dir / "probe.jots", program);
    build(dir, "probe.jots", "probe.exe");
    s1::run(dir / "probe.exe", {}, result, out, in);
}

// Compare at the declared width inside the program, before the OS truncates
// the exit status. Return the last failed assertion's ordinal.
struct Probe {
    std::string body = "%ok0:u64 = const.u64(0)\n";
    unsigned count = 0;
    void test(std::string_view expr, std::string_view ty, std::string_view expected) {
        ++count;
        body += std::format("  %v{0}:{1} = {2}\n  %eq{0}:bool = cmp.eq(%v{0}, {3})\n"
                            "  %ok{0}:u64 = select.scalar(%eq{0}, %ok{4}, {0})\n", count, ty, expr, expected, count - 1);
    }
    std::string program() const {
        return s1::program("none", body + std::format("  wave.return(%ok{})", count));
    }
};

void scalars(const fs::path& dir) {
    Probe p;
    p.body += R"(  %a:i8 = const.i8(-128)
  %b:i16 = const.i16(-256)
  %c:u8 = const.u8(20)
  %d:u16 = const.u16(32769)
  %e:i32 = const.i32(-2147483648)
  %f:i64 = const.i64(-1)
  %g:u32 = const.u32(4294967295)
  %h:u64 = const.u64(18446744073709551615)
  %t:bool = const.bool(true)
)";
    p.test("bit.shr(%a, 1)", "i8", "64");
    p.test("bit.shr(%b, %c)", "i16", "4080");
    p.test("bit.sar(%d, 4)", "u16", "63488");
    p.test("bit.shl(%c, 4)", "u8", "64");
    p.test("bit.shr(%f, 63)", "i64", "1");
    p.test("cast.sext<i64>(%e)", "i64", "-2147483648");
    p.test("cast.zext<u32>(%a)", "u32", "128");
    p.test("cast.trunc<i8>(%h)", "i8", "-1");
    p.test("cast.zext<u64>(%t)", "u64", "1");
    p.test("bit.ctz(%e)", "i32", "31");
    p.test("bit.clz(%c)", "u8", "3");
    p.test("bit.clz(0)", "u16", "16");
    p.test("bit.ctz(0)", "u64", "64");
    p.test("bit.not(%g)", "u32", "0");
    p.test("iadd(%g, 1)", "u32", "0");
    p.test("isub(%a, 1)", "i8", "127");
    p.test("imul(%b, 3)", "i16", "-768");
    p.test("cmp.lt(%a, 0)", "bool", "true");
    p.test("cmp.gt(%h, 0)", "bool", "true");
    p.test("cmp.le(%e, -2147483648)", "bool", "true");
    p.test("cmp.ge(%g, 4294967295)", "bool", "true");
    p.test("cmp.ne(%t, false)", "bool", "true");
    p.test("udiv.checked(%h, 3, 19)", "u64", "6148914691236517205");
    p.test("urem.checked(%g, 7, 19)", "u32", "3");
    p.test("udiv.checked(%g, 0, 31)", "u32", "31");
    p.test("urem.checked(%h, 0, 47)", "u64", "47");
    live(dir, p.program(), 0);

    Probe tables;
    tables.test("const.len(T)", "u64", "8");
    for (unsigned width : {8u, 16u, 32u, 64u}) {
        const auto ty = std::format("u{}", width);
        const auto load = "const.load<" + ty + ">(T, ";
        tables.test(load + "0)", ty, std::to_string(0x0807060504030201ull & (UINT64_MAX >> (64 - width))));
        tables.test(load + std::to_string(64 / width) + ")", ty, "0");
        tables.test(load + "18446744073709551615)", ty, "0");
    }
    live(dir, "@const bytes Pad = hex(ff)\n@const bytes T = hex(0102030405060708)\n" + tables.program(), 0);
}

void control(const fs::path& dir) {
    live(dir, s1::program("none", R"(%ub:u64 = const.u64(10)
  wave.for %i = 1 to %ub step 4 unroll(1) iter(%a = %z) -> (%sum) {
    proof.terminates(steps = 3)
    proof.affine_bounds(%i < 10)
    %next:u64 = iadd(%a, %i)
    wave.yield(%next)
  }
  wave.for %j = %ub to 5 step 2 unroll(1) iter(%b = %sum) -> (%same) {
    proof.terminates(steps = 0)
    proof.affine_bounds(%j < 5)
    wave.yield(%z)
  }
  wave.while iter(%v = %same) -> (%limited) {
    proof.terminates(max_steps = 3)
    %more:bool = cmp.lt(%v, 100)
    wave.cond(%more)
    %inc:u64 = iadd(%v, 1)
    wave.yield(%inc)
  }
  wave.return(%limited))"), 18);
    const auto branch = s1::program("args", R"(%n:u64 = cap.args_count()
  wave.switch (%n) -> (%r:u64) {
    wave.case 0 {
      wave.yield(11)
    }
    wave.case 1 {
      wave.yield(22)
    }
    wave.default {
      %two:bool = cmp.eq(%n, 2)
      wave.if (%two) -> (%x:u64) {
        %yes:bool = cmp.gt(%n, 1)
        wave.if (%yes) -> (%y:u64) {
          wave.yield(33)
        }
        wave.else {
          wave.yield(55)
        }
        wave.yield(%y)
      }
      wave.else {
        wave.yield(44)
      }
      wave.yield(%x)
    }
  }
  wave.return(%r))");
    live(dir, branch, 11);
    s1::run(dir / "probe.exe", {"x"}, 22);
    s1::run(dir / "probe.exe", {"x", "y"}, 33);
    s1::run(dir / "probe.exe", {"x", "y", "z"}, 44);
    live(dir, s1::program("none", "wave.return_void", "void"), 0);
    live(dir, s1::program("clock, stdio", R"(%tick:u64 = cap.clock_ns()
  %got:u64 = cap.stdio_read(Out, 32)
  %wrote:u64 = cap.stdio_write(Out, %got)
  %bad:bool = cmp.eq(%tick, 18446744073709551615)
  %status:u64 = select.scalar(%bad, 99, %wrote)
  wave.return(%status))"), 3, std::string_view("a\0b", 3), std::string_view("a\0b", 3));
    live(dir, R"(@unit scalar
@cap.grant(none)
@axiom spec() -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: scalar, oracle: spec() == 42)
  ensures result == 42
}
@topology topo() {
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>() verifies_algebraic(spec) {
  %answer:u64 = const.u64(42)
  wave.return(%answer)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) preserve(win64_nonvolatile)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)", 42);
}

void imports(const fs::path& dir) {
    const auto exe = dir / compiler;
    const auto base = s1::program("none", "wave.return(%z)");
    fs::create_directory(dir / "sub");
    put(dir / "sub/base.jots", "@const bytes Answer = hex(2a)\n");
    put(dir / "sub/left.jots", "@import \"base.jots\"\n@const bytes Left = hex(01)\n");
    put(dir / "sub/right.jots", "@import \"./base.jots\"\n@const bytes Right = hex(02)\n");
    live(dir, "@import \"sub/left.jots\"\n@import \"sub/right.jots\"\n" +
         s1::program("none", "%byte:u8 = const.load<u8>(Answer, 0)\n  %v:u64 = cast.zext<u64>(%byte)\n  wave.return(%v)"), 42);
    const auto artifact = file25(dir / "probe.exe");
    size_t pos = 0;
    for (auto file : {"sub/base.jots", "sub/left.jots", "sub/right.jots", "probe.jots"}) {
        const auto row = std::format("source={}\nsha256={}\n", file, digest(file25(dir / file)));
        const auto at = artifact.find(row);
        check(at != artifact.npos && at >= pos && artifact.rfind(row) == at, "S3 diamond postorder and path normalization");
        pos = at + row.size();
    }
    const auto reject = [&](std::string_view program, DWORD code) {
        put(dir / "bad.jots", program);
        s1::run(exe, {"bad.jots", "result"}, code, std::format("ERROR {}\n", code));
        check(!fs::exists(dir / "result"), "failed S3 compilation left an image");
    };
    put(dir / "lib.jots", "@import \"bad.jots\"\n");
    reject("@import \"lib.jots\"\n" + base, 3);
    put(dir / "lib.jots", "@cap.grant(stdio)\n");
    reject("@import \"lib.jots\"\n" + base, 3);
    reject("@import \"absent.jots\"\n" + base, 2);
    for (auto path : {"../x.jots", "/absolute.jots", "a//b.jots", "x.txt", ".jots", "a\\b.jots"})
        reject(std::format("@import \"{}\"\n", path) + base, 3);

    const auto directive = [](int i) { return std::format("@import \"lib{}.jots\"\n", i); };
    std::string all;
    for (int i = 1; i <= 257; ++i) {
        put(dir / std::format("lib{}.jots", i), i < 32 ? directive(i + 1) : "\n");
        if (i <= 256) all += directive(i);
    }
    live(dir, all + base, 0);
    reject(all + directive(257) + base, 3);
    put(dir / "lib32.jots", directive(33));
    reject(directive(1) + base, 3);
    reject("@const bytes X = hex(zz)\n" + base, 4);
    reject(s1::program("none", "%x:u64 = cap.args_count()\n  wave.return(%x)"), 5);
    reject(s1::program("none", "%x:u64 = unsupported(%z)\n  wave.return(%x)"), 6);
    reject(std::string(4194304, ' '), 7);
    for (size_t n : {0u, 1u, 4u})
        s1::run(exe, std::vector<std::string>(n, "x"), 1, "usage: jotc <input.jots> <output_exe> [pe-exe|elf-exe]\n");
    s1::run(exe, {source, "result", "coff"}, 1, "ERROR 1\n");
    s1::run(exe, {"missing.jots", "result"}, 2, "ERROR 2\n");
    s1::run(exe, {"cli_hello_jot.jots", "missing/out"}, 9, "ERROR 9\n");
    check(!fs::exists(dir / "result"), "CLI error left an image");
}
}  // namespace s3

void suite_phase_s3_self_hosted_bootstrap(const fs::path& dir, std::string_view bench) {
    s3::bootstrap(dir, bench);
    s3::scalars(dir);
    s3::control(dir);
    s3::imports(dir);
}

namespace s3 {
template<class Expect>
void verifier(Expect expect) {
    // ModRM.reg is an opcode extension. Only r/m (and implicit operands)
    // participate in the operation. Also exercise the reserved 82 alias,
    // which has no GPR definition in this decoder.
    for (int op : {0x80, 0x81, 0x82, 0x83, 0xc0, 0xc1, 0xd0, 0xd1, 0xd2, 0xd3, 0xf6, 0xf7, 0xfe, 0xff}) {
        hv::XInst x;
        x.op = uint8_t(op);
        x.reg = x.digit = op >= 0xfe ? 1 : op >= 0xf6 ? 3 : 5;
        x.has_modrm = true;
        x.rm = 0;
        hv::s2::CtxState s;
        s.must = s.may = uint16_t(1u << x.reg);
        hv::s2::ctx_step(x, s);
        expect(!(s.may & 1), std::format("S3 group {:02x}: digit spuriously taints r/m", op).c_str());
        s.must = s.may = 1;
        hv::s2::ctx_step(x, s);
        expect((s.may & 1) && (op == 0x82 || !(s.must & 1)),
               std::format("S3 group {:02x}: lost actual operand or retained definite pointer", op).c_str());
    }
    // Two calls to the same helper. RBX carries ctx only at the first call.
    // The helper copies RBX to volatile RAX, so RAX must remain a possible
    // pointer after either call even when the caller has cleared RBX.
    const Bytes code{0x4c,0x89,0xcb, 0xe8,8,0,0,0, 0x31,0xdb, 0xe8,1,0,0,0, 0xc3, 0x48,0x89,0xd8, 0xc3};
    tcb_detail::Decoder decoder(code, true, 0, true);
    decoder.run();
    const auto x = require(hv::recover_operands(code, decoder.insts));
    hv::UnitModel m;
    m.reg_in.emplace_back("ctx", 9);
    m.spans = {FunctionSpan{"caller", 0, 16}, FunctionSpan{"callee", 16, 4}};
    const auto states = hv::s2::ctx_flow(m, x);
    expect(states && states->size() == 7 && ((*states)[2].may & 9) == 9 && ((*states)[2].must & 8) &&
           !((*states)[2].must & 0x0f07), "S3 caller retains its own RBX and receives volatile RAX taint");
    expect(states && states->size() == 7 && ((*states)[4].may & 9) == 1 && !((*states)[4].must & 9) &&
           ((*states)[5].may & 8) && !((*states)[5].must & 8), "S3 merged helper entry leaks another caller's RBX");

    // Logical right shift of the i8 bit pattern 0x80 produces 8. Arithmetic
    // right shift would produce 0xf8, losing the proof that the index fits.
    const auto ir = parse(s1::program("none", R"(%a:i8 = const.i8(-128)
  %s:i8 = bit.shr(%a, 4)
  %i:u64 = cast.zext<u64>(%s)
  %v:u8 = load.scalar<u8>(Out, %i)
  %ret:u64 = cast.zext<u64>(%v)
  wave.return(%ret))"));
    const auto model = hv::build_model(ir);
    TierReport report;
    hv::p22::SymWalk walk(model, report);
    check(model.ok && model.wave, "S3 shift proof model");
    walk.run();
    expect(!walk.failed && std::ranges::any_of(walk.log, [](const auto& row) { return !row.store && row.proven; }),
           "S3 Stage 0 SymWalk: bit.shr(i8(-128), 4) is logical, index 8 fits Out[32]");
}
}  // namespace s3

template<class Expect>
void review_phase_s3(const fs::path& dir, Expect expect) {
    using s1::put;
    using s1::program;
    s3::verifier(expect);
    const auto exe = dir / s3::compiler;
    const auto ok = program("none", "wave.return(%z)");
    const auto path = dir / "review.jots";
    const auto output = dir / "review.exe";
    // Never execute a negative fixture. A diagnostic must agree with the
    // process status and the compiler must leave an existing file intact.
    const auto reject = [&](std::string_view text, const char* reason, DWORD code = 0) {
        put(path, text);
        put(output, "untouched");
        const auto [rc, line] = s1::child(exe, {"review.jots", "review.exe", s3::native});
        expect(rc >= 1 && rc <= 9 && (!code || rc == code) && line == std::format("ERROR {}\n", rc) &&
               file25(output) == "untouched", reason);
    };
    const auto bad = [&](std::string_view body, const char* reason) {
        reject(program("none", std::string(body) + "\n  wave.return(%z)"), reason);
    };
    const auto changed = [&](std::string_view before, std::string_view after) {
        auto text = ok;
        text.replace(text.find(before), before.size(), after);
        return text;
    };
    const auto runs = [&](std::string_view text, DWORD result, const char* reason) {
        put(path, text);
        fs::remove(output);
        const auto [rc, line] = s1::child(exe, {"review.jots", "review.exe", s3::native});
        expect(!rc && fs::is_regular_file(output) && line == std::format("BUILT review.exe ({} B)\n", fs::file_size(output)) &&
               s1::child(output, {}) == std::pair<DWORD, std::string>{result, ""}, reason);
    };

    put(path, ok);
    const auto dot = s3::build(dir, "review.jots", ".exe", "");
    expect(dot == s3::build(dir, "review.jots", "explicit", "pe-exe"),
           "S3 imports.format_by_name: the four-character name .exe selects ELF");
    const auto [rc, line] = s1::child(exe, {"review.jots", "review.jots", s3::native});
    expect(rc && rc <= 9 && line == std::format("ERROR {}\n", rc) && file25(path) == ok,
           "S3 jotc overwrites its own input source when used as the output path");
    const std::string lib = "@const bytes Data = hex(01)\n";
    put(dir / "shared.jots", lib);
    put(path, "@import \"shared.jots\"\n" + ok);
    const auto [status, message] = s1::child(exe, {"review.jots", "./shared.jots", s3::native});
    expect(status && status <= 9 && message == std::format("ERROR {}\n", status) && file25(dir / "shared.jots") == lib,
           "S3 jotc overwrites an imported source through a ./ alias");

    auto overflow = changed("u8,32", "u64,2305843009213693953");
    overflow.replace(overflow.find("store.scalar(Out, %k, %b0)"), std::string_view("store.scalar(Out, %k, %b0)").size(),
                     "store.scalar(Out, %k, %z)");
    reject(overflow, "S3 plan_param wraps (2^61 + 1) * 8 to eight bytes");
    reject(changed("u8,32", "u8,18446744073709551617"), "S3 region extent overflow is used as a length of one");
    auto missing = changed("u8,32", "u8,Missing");
    missing.insert(missing.find("  ensures"), "  req arena.reserve_va(Out, max_bytes = 32, align = 8)\n");
    reject(missing, "S3 reserve_va accepts an undeclared capacity parameter");
    reject("@fn use(A:region<u8,64>) -> u64 {\n  proof.stack_bound(64)\n  wave.return(1)\n}\n" +
           program("none", "%v:u64 = call.direct(use, Out)\n  wave.return(%v)"),
           "S3 call.direct accepts a 32-element region for a 64-element parameter");
    reject("@fn f() -> u64 {\n  proof.stack_bound(64)\n  wave.return(1)\n}\n" +
           program("none", "%v:u64 = call.direct(4294967297)\n  wave.return(%v)"),
           "S3 call.direct accepts an integer in place of a declared function name");
    reject(lib + program("none", "%v:u64 = const.len(8589934592)\n  wave.return(%v)"),
           "S3 const.len accepts an integer in place of a constant table name");
    reject("@fn f() -> u64 {\n  proof.stack_bound(64)\n  %v:u64 = call.direct(f)\n  wave.return(%v)\n}\n" + ok,
           "S3 recursion diagnostic", 5);
    reject("@fn f(x:u64) -> u64 {\n  proof.stack_bound(64)\n  wave.return(x)\n}\n" +
           program("none", "%v:u64 = call.direct(f)\n  wave.return(%v)"), "S3 missing call argument", 5);
    reject("@const bytes T = hex(01)\n" + program("none", "%x:u64 = const.load<u64>(T, %z)\n  wave.return(%x)"),
           "S3 incomplete table element", 5);
    reject(lib + lib + ok, "S3 duplicate constant name", 5);
    std::string chain;
    for (int i = 0; i <= 16; ++i) {
        chain += std::format("@fn f{}() -> u64 {{\n  proof.stack_bound(64)\n  %v:u64 = {}\n  wave.return(%v)\n}}\n",
                             i, i ? std::format("call.direct(f{})", i - 1) : "const.u64(1)");
    }
    reject(chain + program("none", "%r:u64 = call.direct(f16)\n  wave.return(%r)"), "S3 call depth over 16", 5);
    std::string slots;
    for (int i = 0; i < 481; ++i) slots += std::format("%v{}:u64 = const.u64(1)\n  ", i);
    reject(program("none", slots + "wave.return(%z)"), "S3 spill slot capacity", 7);
    // Stay below both the source limit and the per-function slot limit.
    // Each checked division expands into 39 bytes of code.
    std::string body, large;
    for (int i = 0; i < 450; ++i) body += std::format("%v{}:u64=udiv.checked(1,2,3)\n", i);
    for (int i = 0; i < 32; ++i)
        large += std::format("@fn large{}() -> u64 {{\n{}wave.return(1)\n}}\n", i, body);
    reject(large + ok, "S3 image overflow must report capacity and preserve the destination", 7);
    reject("@const bytes 123 = hex(01)\n" + ok, "S3 const_line accepts a numeric table name");
    reject("@const bytes T = hex(01) junk\n" + ok, "S3 const_line ignores trailing tokens");
    reject(changed("@unit qa_s1\n", ""), "S3 missing @unit accepted");
    reject("@unit duplicate\n" + ok, "S3 duplicate @unit accepted");
    reject("@axiom spec() -> u64 {\n}\n" + ok, "S3 zero-param @axiom does not count against duplicate detection");
    reject("@cap.grant(args)\n" + ok, "S3 duplicate @cap.grant silently replaces the previous mask");
    reject(program("none, stdio", "wave.return(%z)"), "S3 none combined with a real grant");
    reject(program("args args", "wave.return(%z)"), "S3 grant list missing comma");
    reject(program("args, args", "wave.return(%z)"), "S3 duplicate capability in grant list");
    reject(program("args", "%argc:u64 = cap.args_count(1)\n  wave.return(%argc)"), "S3 cap.args_count ignores extra argument");
    reject(program("clock", "%ns:u64 = cap.clock_ns\n  wave.return(%ns)"), "S3 cap.clock_ns accepts missing parentheses");
    bad("%x:u64 = const.u64(1) junk", "S3 statement ignores trailing tokens");
    bad("%x:u64 = const.u64(-1)", "S3 unsigned literal accepts a minus sign");
    bad("%x:i8 = const.i8(18446744073709551615)", "S3 oversized positive signed literal wraps to -1");
    bad("%x:u8 = const.u8(01)", "S3 noncanonical leading zero in decimal literal");
    bad("%x:bool = const.bool(1)", "S3 const.bool accepts numeric literal instead of true or false");
    bad("%x:u64 = const.u64(%z)", "S3 const.u64 accepts nonliteral operand");
    bad("%x:u8 = cast.zext<u8>(%z)", "S3 cast.zext narrows a u64");
    bad("%a:u8 = const.u8(1)\n  %x:u64 = cast.trunc<u64>(%a)", "S3 cast.trunc widens a u8");
    bad("%a:bool = const.bool(true)\n  %x:i64 = cast.sext<i64>(%a)", "S3 cast.sext accepts bool");
    bad("%x:bool = iadd(true, true)", "S3 integer arithmetic accepts bool");
    bad("%x:i32 = udiv.checked(8, 2, 0)", "S3 unsigned checked division accepts signed type");
    bad("%x:u8 = urem.checked(8, 3, 0)", "S3 checked remainder accepts unsupported width");
    bad("%x:u8 = bit.shl(1, 8)", "S3 literal shift count equal to width is silently masked");
    bad("%x:u64 = bit.shr(1, -1)", "S3 negative literal shift count is silently masked");
    bad("wave.yield()", "S3 wave.yield outside a structured block");
    bad("wave.return(%z)", "S3 duplicate wave.return accepted");
    bad("wave.if (false) {\n    %local:u64 = const.u64(7)\n  }\n  %x:u64 = iadd(%local, 1)",
        "S3 branch-local SSA value escapes its scope");
    bad("wave.if (true) -> (%r:u64) {\n    wave.yield(%r)\n  }\n  wave.else {\n    wave.yield(%z)\n  }",
        "S3 branch can read its own uninitialized result");
    bad("wave.if (true) -> (%r:u64) {\n    wave.yield(%z)\n    wave.yield(%z)\n  }\n  wave.else {\n    wave.yield(%z)\n  }",
        "S3 multiple yields in a single arm");
    bad("wave.switch (%z) {\n    wave.case 0 {\n    }\n    wave.case 0 {\n    }\n    wave.default {\n    }\n  }",
        "S3 duplicate switch case");
    bad("%x:u8 = const.u8(1)\n  wave.switch (%x) {\n    wave.case 256 {\n    }\n    wave.default {\n    }\n  }",
        "S3 switch case outside selector width");
    bad("wave.for %j = 0 to 1 step 1 iter(%i:u8 = 300) -> (%r) {\n    wave.yield(%i)\n  }",
        "S3 typed loop initializer out of range");
    bad("%x:u8 = const.u8(1)\n  wave.for %j = 0 to %x step 1 {\n  }", "S3 wave.for accepts non-u64 bound");
    bad("wave.while iter(%i = %z) -> (%r) {\n    proof.terminates(max_steps = 2)\n    wave.yield(%i)\n  }",
        "S3 wave.while with no wave.cond");
    for (uint64_t limit : {0ull, 1099511627777ull})
        bad(std::format("wave.while iter(%i = %z) -> (%r) {{\n    proof.terminates(max_steps = {})\n"
                        "    %go:bool = cmp.eq(%i, 0)\n    wave.cond(%go)\n    wave.yield(%i)\n  }}", limit),
            limit ? "S3 max_steps exceeds 2^40" : "S3 zero max_steps accepted");
    runs(program("none", R"(%x:i8 = const.i8(-1)
  wave.switch (%x) -> (%r:u64) {
    wave.case -1 {
      wave.yield(17)
    }
    wave.default {
      wave.yield(42)
    }
  }
  wave.return(%r))"), 17, "S3 signed switch rejects a negative case");
    runs(program("none", R"(wave.switch (%z) {
    wave.case 0 {
      store.scalar(Out, 0, 7)
    }
  }
  %x:u8 = load.scalar<u8>(Out, 0)
  %r:u64 = cast.zext<u64>(%x)
  wave.return(%r))"), 7, "S3 no-result switch wrongly requires a default");
    // Stage 0's scalar index grammar allows u8..u64. Test its proof and
    // the self-hosted compiler separately so neither masks the other.
    const auto narrow = program("none", "%i:u8 = const.u8(1)\n  store.scalar(Out, %i, 7)\n  %v:u8 = load.scalar<u8>(Out, %i)\n"
                                        "  %r:u64 = cast.zext<u64>(%v)\n  wave.return(%r)");
    const auto ir = parse(narrow);
    const auto code = require(compile_unit(ir)).code;
    const auto cert = certify_unit(ir, code);
    expect(cert.verified && verify_tier2_smt(ir, code, cert).pass,
           "S3 Stage 0 Tier 2 rejects u8 index 1 in Out[32] accepted by its scalar index grammar");
    runs(narrow, 7, "S3 load/store.scalar reject a valid unsigned narrow index");
}

// 35. Reuse the certified three-stage bootstrap and the Stage 0 RX entries from
// the previous suites. Both formats are decoded on both hosts.
namespace s4 {
using U = uint64_t;
using ffi_detail::ptr_bits;
constexpr auto format = s3::windows ? "dll" : "elf-so";
constexpr auto suffix = s3::windows ? ".dll" : ".so";
constexpr auto third = s3::windows ? "jotc3.exe" : "jotc3";
constexpr size_t sizes[] = {0, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 65, 257, 4096};

struct Layout {
    std::string_view text, record;
    size_t ro, entry, text_va, ro_va;
};

Layout layout(const Image25& b, std::string sym, bool win) {
    const std::vector<std::string> names{sym, sym + "_cert_digest", sym + "_ir_root"};
    if (win) {
        const auto cert = b.coff(true, names);
        const size_t p = b.u32(60), opt = p + 24, t = opt + 240, r = t + 40;
        const size_t ro = b.u32(r + 20), va = b.u32(r + 12);
        auto file = [&](size_t pos) { return ro + b.u32(pos) - va; };
        const auto exp = file(opt + 112), eat = file(exp + 28);
        check(!b.u32(p + 8) && !b.u32(exp + 4) && (b.u16(p + 22) & 0x2002) == 0x2002 &&
              b.u16(p + 6) == 3 && b.u16(p + 20) == 240 && !b.u64(opt + 120) &&
              b.u32(t + 36) == 0x60000020 && b.u32(r + 36) == 0x40000040 &&
              b.u32(opt + 16) == b.u32(t + 12) && file(eat + 4) == ro && file(eat + 8) == ro + 32,
              "S4 DLL flags, zero timestamps, no imports and export addresses");
        U sum = 0;
        for (size_t i = 0; i < b.bytes.size(); i += 2)
            if (i != opt + 64 && i != opt + 66) sum += b.u16(i);
        while (sum >> 16) sum = (sum & 65535) + (sum >> 16);
        check(sum + b.bytes.size() == b.u32(opt + 64), "S4 PE checksum");
        return {b.bytes.substr(b.u32(t + 20), b.u32(t + 8)), cert.substr(0, b.u32(r + 48)), ro,
                size_t(b.u32(eat)) - b.u32(t + 12), b.u32(t + 12), va};
    }

    const auto note = b.elf(true, false, names);
    const auto section = [&](std::string_view name) {
        const auto sh = b.u64(40), strings = b.u64(sh + 64 * b.u16(62) + 24);
        for (size_t i = 1; i < b.u16(60); ++i)
            if (b.name(strings + b.u32(sh + 64*i)) == name) return sh + 64*i;
        throw std::runtime_error(std::string(name));
    };
    const auto t = section(".text"), r = section(".rodata"), d = section(".dynamic"), s = section(".dynsym");
    const auto x = b.u64(t + 24), ro = b.u64(r + 24), dyn = b.u64(d + 24);
    bool noted = false, soname = false;
    size_t end = 0;
    for (size_t i = 0; i < b.u16(56); ++i) {
        const auto h = b.u64(32) + i * b.u16(54), off = b.u64(h + 8), len = b.u64(h + 32);
        if (b.u32(h) == 1) {
            check((b.u32(h + 4) & 3) != 3 && off == b.u64(h + 16) && !(off % 4096) &&
                  off >= end && len <= b.u64(h + 40) && off <= b.bytes.size() && len <= b.bytes.size() - off,
                  "S4 disjoint W^X load segments");
            end = off + b.u64(h + 40);
        }
        if (b.u32(h) == 4) noted = b.bytes.substr(off, len) == note && b.u32(h + 4) == 4;
    }
    const auto strings = b.u64(section(".dynstr") + 24);
    for (auto i = dyn; i < dyn + b.u64(d + 32); i += 16) {
        const auto tag = b.u64(i);
        check(tag != 1 && tag != 7 && tag != 17 && tag != 23, "S4 no dependencies or dynamic relocations");
        if (tag == 14) soname = b.name(strings + b.u64(i + 8)) == "lib" + sym.substr(4) + ".so";
    }
    std::map<std::string_view, U> symbols;
    for (size_t i = 1; i < b.u64(s + 32) / 24; ++i) {
        const auto pos = b.u64(s + 24) + 24*i;
        const auto name = b.name(strings + b.u32(pos));
        check(name == sym ? b.get<uint8_t>(pos + 4) == 18 :
              b.get<uint8_t>(pos + 4) == 17 && b.u64(pos + 16) == 32, "S4 ELF FUNC/OBJECT");
        symbols.emplace(name, b.u64(pos + 8));
    }
    const Image25 n(View(reinterpret_cast<const uint8_t*>(note.data()), note.size()));
    check(noted && soname && n.u32(0) == 4 && n.u32(4) <= note.size() - 16 && symbols.size() == 3 &&
          symbols.at(names[1]) == ro && symbols.at(names[2]) == ro + 32, "S4 JOT note and exported objects");
    return {b.bytes.substr(x, b.u64(t + 32)), note.substr(16, n.u32(4)), ro, symbols.at(sym) - x, x, ro};
}

// Decode only instructions, never immediates or data. Skip DllMain and the
// linker-owned pool thunk. Branch destinations must be instruction starts.
std::vector<hv::XInst> decode(const Layout& l, bool win, bool gate_at_zero = false) {
    const View bytes(reinterpret_cast<const uint8_t*>(l.text.data()), l.text.size());
    const Image25 b(bytes);
    const size_t start = win ? 16 : 0;
    size_t entry = l.entry, body = start;
    check(entry < bytes.size(), "S4 entry in .text");
    if (l.text.substr(start, 3) == "\x4c\x8d\x15") {
        check(entry == start && b.get<uint8_t>(start + 7) == 0xe9 &&
              l.text_va + start + 7 + b.get<int32_t>(start + 3) == l.ro_va + 64, "S4 RIP-relative pool thunk");
        entry = start + 12 + b.get<int32_t>(start + 8);
        body += 16;
    }
    hv::xdec::Cursor c{bytes, (body + 63) & ~size_t(63)};
    std::vector<hv::XInst> ins;
    std::set<size_t> starts, targets{entry};
    if (gate_at_zero) starts.insert(0);
    bool wide = false;
    while (c.p < bytes.size()) {
        hv::XInst x;
        x.offset = c.p;
        starts.insert(c.p);
        bool ok;
        if (bytes[c.p] == 0xc4 || bytes[c.p] == 0xc5) {
            ok = hv::xdec::decode_vex(c, x);
            // BMI2 variable shifts have a single ModRM and no immediate.
            if (!ok && c.ok && x.map == 2 && x.opc == 0xf7 && x.pp && !x.L) {
                const auto v = bytes[x.offset + 1];
                hv::xdec::modrm(c, x, (~v >> 7) & 1, (~v >> 6) & 1, (~v >> 5) & 1, false);
                ok = c.ok;
            }
            if (x.map == 1 && x.opc == 0x77) {
                check(!x.L, "S4 vzeroupper");
                wide = false;
            } else if (x.L) wide = true;
        } else {
            const bool word = bytes[c.p] == 0x66, rep = bytes[c.p] == 0xf3;
            if (word || rep) ++c.p;
            const auto rex = c.p < bytes.size() && (bytes[c.p] & 0xf0) == 0x40 ? c.u8() : uint8_t(0);
            ok = hv::xdec::decode_legacy(c, x, rex, word, rep) &&
                 !(x.two_byte && (x.op2 == 5 || x.op2 == 0x34)) && !(x.op == 0xff && x.digit >= 2);
        }
        check(ok && c.ok && !(x.mem && x.m.base == -2),
              std::format("S4 invalid instruction {:#x} at {:#x} (VEX {}/{:x})", bytes[x.offset], x.offset, x.map, x.opc));
        if (x.target != -1) targets.insert(size_t(x.target));
        if (x.op == 0xc3) check(!wide, "S4 YMM path returns without vzeroupper");
        ins.push_back(x);
    }
    check(!ins.empty() && ins.back().op == 0xc3 && std::ranges::includes(starts, targets),
          "S4 return and direct branch boundaries");
    return ins;
}

// Call through the native C type on both platforms. Keep the result in
// memory across the second snapshot. Set all sticky flags first so even
// inexact arithmetic must leave the entire MXCSR word unchanged.
#ifndef _WIN32
struct SysVState { U r[7]; };
__attribute__((always_inline)) inline void capture(SysVState& s) {
    asm volatile("mov %%rbx, 0(%0)\n\tmov %%rbp, 8(%0)\n\tmov %%r12, 16(%0)\n\t"
                 "mov %%r13, 24(%0)\n\tmov %%r14, 32(%0)\n\tmov %%r15, 40(%0)\n\tmov %%rsp, 48(%0)"
                 : : "a"(&s) : "memory");
}
#endif

template<class R, class... Args>
#ifdef _WIN32
__declspec(noinline)
#elif defined(__clang__)
__attribute__((noinline,optnone))
#else
__attribute__((noinline,optimize("O0")))
#endif
R invoke(R (*fn)(Args...), Args... args) {
    MxcsrGuard restore;
    _mm_setcsr(0x1fbf);
    volatile std::conditional_t<std::is_void_v<R>, int, R> result{};
#ifdef _WIN32
    CONTEXT before{}, after{};
    RtlCaptureContext(&before);
#else
    // Avoid allocating a new value to a saved register between snapshots.
    SysVState before{}, after{};
    capture(before);
#endif
    if constexpr (std::is_void_v<R>) fn(args...);
    else result = fn(args...);
#ifdef _WIN32
    RtlCaptureContext(&after);
    check_preserved(before, after);
#else
    capture(after);
    check(!std::memcmp(&before, &after, sizeof(before)), "S4 SysV nonvolatile GPRs and RSP");
#endif
    check(_mm_getcsr() == 0x1fbf, "S4 MXCSR");
    if constexpr (!std::is_void_v<R>) return result;
}

struct Kernel {
    const Library25& lib;
    std::string symbol;
    const ExecutableUnit& stage0;

    template<class R, class... A> R call(A... args) const {
        return invoke(lib.symbol<R (*)(A...)>(symbol), args...);
    }
    // The Stage 0 generic kernels here all take their first three integer
    // or region arguments in rcx/rdx/r8, with the full list in KernelCtx.
    U reference(std::initializer_list<U> args) const {
        abi::KernelCtx ctx{&abi::kRodata, {}};
        std::copy(args.begin(), args.end(), std::begin(ctx.arg));
        return invoke_unit(stage0.entry<ffi_detail::GenericGprFn>(), ctx.arg[0], ctx.arg[1], ctx.arg[2], &ctx);
    }
};

void integers(const Kernel& k, std::string_view name) {
    std::mt19937_64 rng(0x5431);
    constexpr U cap = 32;
    struct alignas(64) Storage {
        alignas(64) U data[kRadixMaxN], tmp[kRadixMaxN], hist[256];
        alignas(64) HashSlotU64 table[cap];
        VecHdrU64 vec;
        RingHdrU64 ring;
    };
    auto a = std::make_unique<Storage>(), b = std::make_unique<Storage>();
    for (size_t n : sizes) {
        if (name == "sort_radix_u64" && n == 4096) {
            // Exercise the upper contract endpoint in addition to the common grid below.
            for (auto& v : a->data) v = rng();
            *b = *a;
            const auto got = k.call<U>(U(kRadixMaxN), a->data, a->tmp, a->hist);
            check(got == k.reference({kRadixMaxN, ptr_bits(b->data), ptr_bits(b->tmp), ptr_bits(b->hist)}) &&
                  std::ranges::equal(a->data, b->data) && std::ranges::is_sorted(a->data), "S4 radix 65536");
        }
        for (size_t i = 0; i < n; ++i) {
            a->data[i] = rng();
            a->tmp[i] = i < cap ? i : rng();
        }
        a->vec = {3, cap};
        a->ring = {29, 29};
        std::ranges::fill(a->table, HashSlotU64{});
        *b = *a;
        const auto why = std::format("S4 {} N={}", name, n);
        if (name == "binary_search_u64") {
            std::sort(a->data, a->data + n);
            for (U key : {U(0), U(-1), U(rng()), n ? a->data[n/2] : U(7)})
                check(k.call<U>(n, a->data, key) == k.reference({n, ptr_bits(a->data), key}), why);
        } else if (name == "fnv1a_hash_u8") {
            auto* bytes = reinterpret_cast<const uint8_t*>(a->data);
            check(k.call<U>(n, bytes) == k.reference({n, ptr_bits(bytes)}), why);
        } else if (name == "vec_push_filter_u64") {
            const U min = U(1) << 63;
            check(k.call<U>(cap, &a->vec, a->tmp, n, a->data, min) ==
                  k.reference({cap, ptr_bits(&b->vec), ptr_bits(b->tmp), n, ptr_bits(b->data), min}) &&
                  !std::memcmp(&a->vec, &b->vec, sizeof(a->vec)) && std::ranges::equal(a->tmp, b->tmp), why);
        } else if (name == "ringbuf_u64") {
            for (U mode : {0, 1})
                check(k.call<U>(cap, &a->ring, a->tmp, n, a->data, mode) ==
                      k.reference({cap, ptr_bits(&b->ring), ptr_bits(b->tmp), n, ptr_bits(b->data), mode}) &&
                      !std::memcmp(&a->ring, &b->ring, sizeof(a->ring)) && std::ranges::equal(a->tmp, b->tmp) &&
                      std::ranges::equal(a->data, b->data), why);
        } else if (name == "hashmap_u64") {
            for (U mode : {0, 1, 2, 1})
                check(k.call<U>(cap, a->table, n, a->tmp, a->data, mode) ==
                      k.reference({cap, ptr_bits(b->table), n, ptr_bits(b->tmp), ptr_bits(b->data), mode}) &&
                      !std::memcmp(a->table, b->table, sizeof(a->table)) && std::ranges::equal(a->data, b->data), why);
        } else {
            const bool radix = name == "sort_radix_u64";
            const U got = radix ? k.call<U>(n, a->data, a->tmp, a->hist) : k.call<U>(n, a->data);
            const U ref = radix ? k.reference({n, ptr_bits(b->data), ptr_bits(b->tmp), ptr_bits(b->hist)}) :
                                  k.reference({n, ptr_bits(b->data)});
            check(got == ref && std::is_sorted(a->data, a->data + n) && std::ranges::equal(a->data, b->data) &&
                  std::ranges::equal(a->tmp, b->tmp) && std::ranges::equal(a->hist, b->hist), why);
        }
    }
}

void strings(const Kernel& k) {
    Guarded a(8192), b(128);
    for (const auto n : sizes) {
        for (std::string_view needle : {"", "a", "abc", "\xc3\xa9", "\xe6\x97\xa5", "\xf0\x9f\x98\x80", "\xc0\xaf"}) {
            auto* hay = a.tail<uint8_t>(n);
            auto* pat = b.tail<uint8_t>(needle.size());
            if (n) std::memset(hay, 'x', n);
            if (!needle.empty()) std::memcpy(pat, needle.data(), needle.size());
            if (!needle.empty() && n >= needle.size()) std::memcpy(hay + n - needle.size(), pat, needle.size());
            check(k.call<U>(n, hay, needle.size(), pat) == k.reference({n, ptr_bits(hay), needle.size(), ptr_bits(pat)}),
                  std::format("S4 UTF-8 N={} M={}", n, needle.size()));
        }
    }
}

template<class T> bool identical(T x, T y) {
    return !std::memcmp(&x, &y, sizeof(x)) || (std::isnan(x) && std::isnan(y));
}

template<class T>
void floating(const Kernel& k, std::string_view name) {
    // Exact dyadics make even different legal reduction orders comparable.
    // Leave sentinel lanes after N to detect full-width tail stores.
    alignas(64) T a[4104], b[4104], ref[4104];
    for (size_t n : sizes) {
        for (T tail : {T(1), T(-0.0), std::numeric_limits<T>::denorm_min(), std::numeric_limits<T>::quiet_NaN()}) {
            for (size_t i = 0; i < std::size(a); ++i) {
                a[i] = T(int(i % 23) - 11) / 8;
                b[i] = ref[i] = T(int(i % 13) - 6) / 4;
            }
            if (n) a[n - 1] = tail;
            const auto why = std::format("S4 {} N={}", name, n);
            if constexpr (std::is_same_v<T, double>) {
                const bool dot = name == "dot_f64";
                const auto want = invoke_unit(k.stage0.entry<ffi_detail::GenericF64Fn>(), n, ptr_bits(a),
                                              dot ? ptr_bits(b) : 0, &abi::kRodata);
                check(identical(dot ? k.call<T>(n, a, b) : k.call<T>(n, a), want), why);
            } else if (name == "axpy_f32") {
                k.call<void>(n, a, b, -1.25f);
                require(ffi_call_axpy_f32(k.stage0, n, a, ref, -1.25f));
                check(std::ranges::equal(b, ref, identical<float>), why);
            } else if (name == "dot_f32") {
                check(identical(k.call<T>(n, a, b), require(ffi_call_dot_f32(k.stage0, n, a, b))), why);
            } else {
                check(identical(k.call<T>(n, a, -.75f, .5f), require(ffi_call_clamp_sum_f32(k.stage0, n, a, -.75f, .5f))), why);
            }
        }
    }
}

void codegen(const std::vector<hv::XInst>& ins, std::string_view unit) {
    std::set<int> accum;
    int cmov = 0, mul = 0, masks = 0;
    bool sib = false, broadcast = false, equal = false, fused = false;
    for (size_t i = 0; i < ins.size(); ++i) {
        const auto& x = ins[i];
        if (x.two_byte && x.op2 >= 0x40 && x.op2 <= 0x4f) ++cmov;
        if (x.op2 == 0xaf) ++mul;
        if (x.op == 0x8b && x.mem && x.m.index >= 0 && x.m.scale == 8) sib = true;
        if (i && x.target >= 0 && x.cc >= 0 && (ins[i-1].op == 0x3b || ins[i-1].op == 0x39)) fused = true;
        if (!x.L || !x.vex) continue;
        if (x.map == 2 && x.opc == 0xb8 && x.W == unit.ends_with("f64")) accum.insert(x.reg);
        if (x.map == 1 && x.opc == 0xd7) ++masks;
        broadcast |= x.map == 2 && x.opc == 0x78;
        equal |= x.map == 1 && x.opc == 0x74;
    }
    if (unit == "binary_search_u64") check(sib && fused && cmov >= 2, "S4 SIB, fused cmp/jcc and cmov");
    if (unit == "fnv1a_hash_u8") check(mul >= 4, "S4 unrolled FNV");
    if (unit == "str_utf8_search") check(masks >= 3 && broadcast && equal, "S4 byte SIMD");
    if (unit.starts_with("dot_") || unit == "norm_l2_f64") check(accum.size() >= 4, "S4 four independent FMA destinations");
    if (unit == "axpy_f32") check(!accum.empty(), "S4 packed FMA");
}

void target(const fs::path& dir, std::string file, const ExecutableUnit& exe) {
    const auto root = fs::path(__FILE__).parent_path().parent_path();
    const auto input = fs::path(file).filename().string();
    const auto source = file25(root / file);
    s1::put(dir / input, source);
    const auto ir = merkle_root(parse(source));
    const auto start = source.find("@unit ") + 6;
    const auto unit = source.substr(start, source.find('\n', start) - start);
    const auto sym = "jot_" + unit;
    for (bool win : {true, false}) {
        const auto fmt = win ? "dll" : "elf-so";
        const auto output = unit + (win ? ".dll" : ".so");
        const auto bytes = s3::build(dir, input, output, fmt);
        check(bytes == s3::build(dir, input, win ? "cross.so" : "cross.dll", fmt, third) &&
              bytes == s3::build(dir, input, win ? "auto.DlL" : "auto.sO", ""), "S4 reproducible libraries " + unit);
        const Image25 b(View(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()));
        const auto l = layout(b, sym, win);
        const auto record = std::format("JOT-AOT/1\nproducer=jotc-stage1/2\nformat={}\nunit={}\nsource={}\nsha256={}\n"
                                        "ir_root={}\nsha256_text={}\ngranted_caps=0\ncore_check=pass\n",
                                        fmt, unit, input, s3::digest(source), to_hex(ir), s3::digest(l.text));
        const auto hash = sha256(record);
        check(record == l.record && b.bytes.size() >= l.ro + 64 && !std::memcmp(bytes.data() + l.ro, hash.data(), 32) &&
              !std::memcmp(bytes.data() + l.ro + 32, ir.data(), 32), "S4 provenance " + unit);
        codegen(decode(l, win), unit);
        if (win != s3::windows) continue;
        const Library25 lib(dir / output);
        check(!std::memcmp(lib.symbol<const void*>(sym + "_cert_digest"), hash.data(), 32) &&
              !std::memcmp(lib.symbol<const void*>(sym + "_ir_root"), ir.data(), 32), "S4 loaded digests " + unit);
        const Kernel k{lib, sym, exe};
        if (unit.ends_with("f64")) floating<double>(k, unit);
        else if (unit.ends_with("f32")) floating<float>(k, unit);
        else if (unit == "str_utf8_search") strings(k);
        else integers(k, fs::path(input).stem().string());
    }
}
}  // namespace s4

void suite_phase_s4a_optimizing_stage1(const fs::path& dir, const ExecutableUnit& dot, const WaveSuite& w,
                                      const Phase21& p, const Phase22& q, const StdlibKernels& lib) {
    for (const auto* u : {&q.search, &p.hash, &p.dot, &p.norm, &w.axpy, &w.clamp})
        s4::target(dir, "examples/" + u->entry.unit_name + ".jots", u->unit);
    s4::target(dir, "examples/dot_f32.jots", dot);
    for (const auto& u : lib.units) s4::target(dir, "stdlib/" + std::string(u.spec.file), u.exe);
    s4::target(dir, "stdlib/sort_radix_u64.jots", lib.radix_sort.exe);
    for (auto fmt : {"dll", "elf-so"}) {
        s1::put(dir / "never", "unchanged");
        s1::run(dir / s3::compiler, {"cli_hello_jot.jots", "never", fmt}, 5, "ERROR 5\n");
        check(file25(dir / "never") == "unchanged", "S4 capability refusal preserves output");
    }
}

namespace s4 {
// Minimal Stage 1 front-end fixtures. Keep all negative inputs out of the
// loader. Positive ones use the same native ABI probe as the target units.
std::string program(std::string_view params, std::string_view ret, std::string_view body,
                    std::string_view mode = "strict_ieee", std::string_view declarations = {}) {
    return std::format(R"(@unit probe
@cap.grant(none)
{}@axiom spec({}) -> {} {{
  fp.mode({}, ftz_daz=off)
}}
@topology topo() {{
}}
@wave pipe<W=1>() verifies_algebraic(spec) {{
  {}
}}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {{
  uop.lower(wave_ssa)
}}
)", declarations, params, ret, mode, body);
}

std::string change(std::string s, std::string_view before, std::string_view after) {
    s.replace(s.find(before), before.size(), after);
    return s;
}

struct Probes {
    fs::path dir;
    std::string output = std::string("s4check") + suffix;

    bool reject(std::string_view source, DWORD code, std::string fmt = format) const {
        s1::put(dir / "s4check.jots", source);
        s1::put(dir / output, "retain");
        const auto [status, msg] = s1::child(dir / s3::compiler, {"s4check.jots", output, fmt});
        return status >= 1 && status <= 9 && (!code || status == code) &&
               msg == std::format("ERROR {}\n", status) && file25(dir / output) == "retain";
    }

    template<class Fn>
    bool live(std::string_view source, auto test, std::string sym = "jot_probe") const {
        s1::put(dir / "s4check.jots", source);
        fs::remove(dir / output);
        const auto [rc, line] = s1::child(dir / s3::compiler, {"s4check.jots", output});
        if (rc || !fs::is_regular_file(dir / output) ||
            line != std::format("BUILT {} ({} B)\n", output, fs::file_size(dir / output))) return false;
        const auto bytes = file25(dir / output);
        const Image25 b(View(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()));
        const auto ins = decode(layout(b, sym, s3::windows), s3::windows);
        const Library25 lib(dir / output);
        return test(lib.symbol<Fn>(sym), ins);
    }
};

template<class T, class Expect>
void fp_probes(const Probes& p, Expect expect) {
    const std::string t = sizeof(T) == 4 ? "f32" : "f64";
    const auto params = "x:" + t + ", y:" + t;
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const T values[] = {nan, T(-0.), T(0), T(-3.5), T(2.25), std::numeric_limits<T>::denorm_min()};
    for (std::string op : {"eq", "ne", "lt", "le", "gt", "ge", "fmin", "fmax"}) {
        const auto expr = op.starts_with("f") ? "%r:" + t + " = " + op + "(x, y)" :
                          "%c:bool = cmp." + op + "(x, y)\n  %r:" + t + " = select.scalar(%c, x, y)";
        expect(p.live<T (*)(T, T)>(program(params, t, expr + "\n  wave.return(%r)"), [&](auto fn, const auto&) {
            for (T x : values) for (T y : values) {
                const bool take = op == "eq" ? x == y : op == "ne" ? x != y : op == "le" ? x <= y : op == "ge" ? x >= y :
                                  op == "lt" || op == "fmin" ? x < y : x > y;
                if (!identical(invoke(fn, x, y), take ? x : y)) return false;
            }
            return true;
        }), ("S4 " + t + " " + op + " with NaN, signed zero, subnormal and ordered inputs").c_str());
    }
    const auto calc = std::format("%q:{0} = fdiv(x, y)\n  %a:{0} = fabs(%q)\n  %b:{0} = fsqrt(%a)\n"
                                  "  %c:{0} = fneg(%b)\n  %d:{0} = fsub(%c, x)\n  %e:{0} = fmul(%d, y)\n"
                                  "  %f:{0} = ffma(%e, y, x)\n  wave.return(%f)", t);
    expect(p.live<T (*)(T, T)>(program(params, t, calc), [](auto fn, const auto&) {
        return invoke(fn, T(-36), T(4)) == T(492);
    }), ("S4 " + t + " scalar FP pipeline").c_str());
    const auto literal = [&](std::string_view digits) {
        return program("", t, std::format("%v:{0} = const.{0}({1})\n  wave.return(%v)", t, digits));
    };
    const auto exact = [&](std::string_view digits, T want) {
        return p.live<T (*)()>(literal(digits), [&](auto fn, const auto&) { return identical(invoke(fn), want); });
    };
    expect(exact(sizeof(T) == 4 ? "1.40129846e-45" : "4.9406564584124654e-324", std::numeric_limits<T>::denorm_min()),
           ("S4 " + t + " smallest subnormal").c_str());
    expect(exact(sizeof(T) == 4 ? "1.000000059604644775390625" : "1.00000000000000011102230246251565404236316680908203125", T(1)),
           ("S4 " + t + " halfway rounds to even").c_str());
    expect(exact("-0.0e-999", T(-0.)), ("S4 op_literal rejects exact " + t + " negative zero with a large exponent").c_str());
    expect(p.reject(literal("1e-999"), 5) && p.reject(literal("1e999"), 5), ("S4 " + t + " range diagnostics").c_str());
    using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, U>;
    const std::string u = sizeof(T) == 4 ? "u32" : "u64";
    const auto cast = program("x:" + u, u, std::format("%v:{0} = bitcast.{1}_{0}(x)\n"
                              "  %r:{1} = bitcast.{0}_{1}(%v)\n  wave.return(%r)", t, u));
    expect(p.live<Bits (*)(Bits)>(cast, [&](auto fn, const auto&) {
        for (T x : values) {
            const auto bits = std::bit_cast<Bits>(x);
            if (invoke(fn, bits) != bits) return false;
        }
        return true;
    }), ("S4 " + t + " bitcast round trip").c_str());
    constexpr size_t lanes = 32 / sizeof(T);
    const auto masked = program("N:u64, A:region<" + t + ",N>, B:region_mut<" + t + ",N>", "void",
        std::format(R"(%io:v<{0},{1}> = iota<{0}>()
  %m:mask<{0}> = mask.lt_{1}(%io, N)
  %x:v<{0},{2}> = load.masked<{0}>(A, 0, %m)
  %sq:v<{0},{2}> = fmul(%x, %x)
  %y:v<{0},{2}> = fsub(%sq, %x)
  store.masked<{0}>(B, 0, %m, %y)
  wave.return_void)", lanes, u, t));
    expect(p.live<void (*)(U,T*,T*)>(masked, [](auto fn, const auto&) {
        Guarded x(64), y(64);
        for (size_t n = 0; n <= lanes; ++n) {
            auto* a = x.tail<T>(n);
            auto* b = y.tail<T>(n);
            for (size_t i = 0; i < n; ++i) a[i] = T(i + 2);
            invoke(fn, n, a, b);
            for (size_t i = 0; i < n; ++i) if (b[i] != T((i+2)*(i+1))) return false;
        }
        return true;
    }), ("S4 " + t + " masked vector loads and stores against a guard page").c_str());

    const auto sum = std::format(R"(%z:{0} = const.{0}(-0.0)
  wave.for %i = 0 to N step 1 unroll(4) iter(%a = %z) -> (%s) {{
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    %v:{0} = load.scalar<{0}>(A, %i)
    %b:{0} = fadd(%a, %v)
    wave.yield(%b)
  }}
  wave.return(%s))", t);
    for (std::string mode : {"strict_ieee", "bounded_reassoc"}) {
        const auto src = program("N:u64, A:region<" + t + ",N>", t, sum, mode);
        expect(p.live<T (*)(U, T*)>(src, [&](auto fn, const auto&) {
            T a[17];
            std::ranges::fill(a, T(-0.));
            for (U n = 0; n <= 17; ++n) if (!identical(invoke(fn, n, a), T(-0.))) return false;
            if (mode == "strict_ieee") {
                a[0] = std::ldexp(T(1), 60);
                a[1] = 1;
                a[2] = -a[0];
                a[3] = 1;
                if (invoke(fn, U(4), a) != 1) return false;
            }
            return true;
        }), ("S4 " + t + " " + mode + " reduction order and sign of zero").c_str());
    }
}

std::string pressure(bool vec) {
    std::string body;
    for (int i = 0; i < 20; ++i)
        body += vec ? std::format("%v{}:v<4,f64> = load.vec<4>(A, {}, align=4)\n  ", i, 4*i) :
                      std::format("%v{}:u64 = load.scalar<u64>(A, {})\n  ", i, i);
    for (int i = 0; i < 20; ++i)
        body += vec ? std::format("store.vec<4>(A, {}, %v{}, align=4)\n  ", 4*i, (i+1)%20) :
                      std::format("store.scalar(A, {}, %v{})\n  ", i, (i+1)%20);
    return program(vec ? "A:region_mut<f64,80>" : "A:region_mut<u64,20>", "void", body + "wave.return_void");
}

template<class T> bool spills(const Probes& p) {
    constexpr bool vec = std::is_same_v<T, double>;
    constexpr size_t width = vec ? 4 : 1;
    return p.live<void (*)(T*)>(pressure(vec), [](auto fn, const auto& ins) {
        alignas(64) T a[20 * width];
        for (size_t i = 0; i < std::size(a); ++i) a[i] = T(i);
        invoke(fn, a);
        for (size_t i = 0; i < std::size(a); ++i) if (a[i] != T((i + width) % std::size(a))) return false;
        return std::ranges::any_of(ins, [](const auto& x) { return x.mem && x.m.base == 4 && x.vex == vec; });
    });
}

template<class Expect>
void imports(const Probes& p, Expect expect) {
    using s1::put;
    const auto& dir = p.dir;
    const auto src = file25(dir / "fnv1a_hash_u8.jots");
    const auto body = change(src, "@cap.grant(none)\n", "");
    const std::string module = "@module qa\n", grant = "@cap.grant(none)\n";
    const std::string edges = "@import \"west.jots\"\n@import \"east.jots\"\n";
    put(dir / "leaf.jots", "@const bytes Shared = hex(41)\n");
    put(dir / "extra.jots", "@const bytes More = hex(42)\n");
    put(dir / "west.jots", "@import \"leaf.jots\"\n@import \"extra.jots\"\n@const bytes West = hex(43)\n");
    put(dir / "east.jots", "@import \"./leaf.jots\"\n@const bytes East = hex(44)\n");
    const auto matches = [&](const std::string& source, bool diamond) {
        put(dir / "entry.jots", source);
        const auto ir = s2::load(dir / "entry.jots");
        check(verify_ir(ir).ok, "S4 valid import fixture");
        const auto root = merkle_root(ir);
        const auto [rc, line] = s1::child(dir / s3::compiler, {"entry.jots", p.output, format});
        if (rc || !line.starts_with("BUILT ")) return false;
        const Library25 lib(dir / p.output);
        const auto bytes = file25(dir / p.output);
        if (diamond) {
            size_t pos = 0;
            for (auto f : {"leaf.jots", "extra.jots", "west.jots", "east.jots", "entry.jots"}) {
                const auto row = std::format("source={}\nsha256={}\n", f, s3::digest(file25(dir / f)));
                const auto at = bytes.find(row, pos);
                if (at == bytes.npos || bytes.find(row) != at || bytes.rfind(row) != at) return false;
                pos = at + row.size();
            }
        }
        return bytes.contains("ir_root=" + to_hex(root) + "\n") &&
               !std::memcmp(lib.symbol<const void*>("jot_fnv1a_hash_u8_ir_root"), root.data(), 32);
    };
    expect(matches(module + grant + edges + body, true), "S4 multi-segment diamond, DFS order and reloaded source digests");
    expect(matches(edges + module + grant + body, true), "S4 root_step hashes imports before a leading @module");
    expect(matches(module + edges + grant + body, true), "S4 root_step hashes imports before the module's @cap.grant");
    put(dir / "leaf.jots", "@const bytes Shared = hex(45)\n");
    expect(matches(edges + src, true), "S4 diamond without a module after a same-length leaf edit");
    // A 32 KiB table is legal (Stage 0 permits 64 KiB). Its hex source
    // alone fills the 64 KiB scratch area used by root_step.
    put(dir / "large.jots", "@const bytes Large = hex(" + std::string(65536, 'a') + ")\n");
    expect(matches("@import \"large.jots\"\n" + src, false),
           "S4 root_line runs out of scratch for a single valid 32768-byte table");
}
}  // namespace s4

template<class Expect>
void review_phase_s4(const fs::path& dir, Expect expect) {
    using namespace s4;
    const Probes p{dir};
    const auto dot = file25(dir / "dot_f64.jots"), templ = file25(dir / "dot_f32.jots");
    for (auto fmt : {"dll", "elf-so"}) {
        for (auto file : {"cli_hello_jot.jots", "cli_file_hash.jots", "cli_copy_upper.jots"}) {
            expect(p.reject(file25(dir / file), 5, fmt), std::format("S4 {} accepts capabilities in {}", fmt, file).c_str());
        }
        const auto params = [](int n) {
            std::string s;
            for (int i = 0; i < n; ++i) s += std::format("{}a{}:u64", i ? ", " : "", i);
            return s;
        };
        s1::put(dir / "s4check.jots", program(params(12), "u64", "wave.return(a11)"));
        fs::remove(dir / p.output);
        const auto [rc, line] = s1::child(dir / s3::compiler, {"s4check.jots", p.output, fmt});
        expect(!rc && fs::is_regular_file(dir / p.output) &&
               line == std::format("BUILT {} ({} B)\n", p.output, fs::file_size(dir / p.output)),
               std::format("S4 {} twelfth argument accepted", fmt).c_str());
        expect(p.reject(program(params(13), "u64", "wave.return(a12)"), 5, fmt),
               std::format("S4 {} thirteenth argument", fmt).c_str());
    }
    expect(p.live<U (*)(U,U,U,U,U,U,U,U,U,U,U,U)>(program(
        "a:u64, b:u64, c:u64, d:u64, e:u64, f:u64, g:u64, h:u64, i:u64, j:u64, k:u64, l:u64", "u64",
        "%x:u64 = isub(h, i)\n  %y:u64 = imul(%x, j)\n  %z:u64 = isub(k, l)\n  %w:u64 = iadd(%y, %z)\n"
        "  %v:u64 = iadd(%w, a)\n  wave.return(%v)"), [](auto fn, const auto&) {
        return invoke(fn, U(1), U(0), U(0), U(0), U(0), U(0), U(0), U(20), U(3), U(5), U(100), U(7)) == 179;
    }), "S4 eighth through twelfth integer arguments from the native stack");
    expect(s3::build(dir, "dot_f64.jots", ".dLl", "") == file25(dir / "dot_f64.dll") &&
           s3::build(dir, "dot_f64.jots", ".So", "") == file25(dir / "dot_f64.so"), "S4 bare mixed-case extensions");
    expect(p.reject(change(dot, "proof.align(A, 32)", "proof.align(A, 8)"), 5), "S4 aligned load without sufficient proof");
    expect(p.reject(change(dot, "proof.align(A, 32)", "proof.align(A + 32)"), 0),
           "S4 align_line treats proof.align(A + 32) as proof.align(A, 32)");
    expect(p.reject(change(dot, "proof.align(A, 32)", "proof.align(A, 32"), 0),
           "S4 align_line accepts unterminated proof.align");
    expect(p.reject(change(dot, "align=32)", "align=24)"), 5), "S4 invalid vector alignment");
    expect(p.reject(change(dot, "mask.lt_u64", "mask.lt_u32"), 5), "S4 mask lane type mismatch");
    expect(p.reject(change(dot, "iota<4>", "iota<8>"), 5), "S4 iota width mismatch");
    expect(p.reject(change(dot, "unroll(4)", "unroll(3)"), 4), "S4 unsupported unroll factor");
    expect(p.reject(change(templ, "load_tile4(A", "load_tile4(B"), 6), "S4 template ignores modified @wave");
    expect(p.reject(change(templ, "splat(+0.0)", "splat(+1.0)"), 6), "S4 template ignores modified initial value");
    expect(p.reject(change(templ, "masked_tail)", "masked_tail, junk)"), 0),
           "S4 template_line accepts a second operand on the dot_f32 template");
    expect(p.reject(program("A:region<f64,1>, x:f64", "void", "store.scalar(A, 0, x)\n  wave.return_void"), 5),
           "S4 scalar FP store to read-only region");
    expect(p.reject(program("A:region<f32,8>", "void", "%v:v<8,f32> = load.vec<8>(A, 0, align=4)\n"
                            "  store.vec<8>(A, 0, %v, align=4)\n  wave.return_void"), 5),
           "S4 vector store to read-only region");
    expect(p.reject(program("x:f64", "f64", "wave.return(x)"), 5, s3::native), "S4 FP result in standalone executable");
    expect(p.reject(program("A:region<f64,4>", "f64", "%r:f64 = call.direct(load, A)\n  wave.return(%r)", "strict_ieee",
                            "@fn load(X:region<f64,4>) -> f64 {\n  proof.stack_bound(64)\n"
                            "  %v:v<4,f64> = load.vec<4>(X, 0, align=32)\n  %s:f64 = reduce.add(%v)\n  wave.return(%s)\n}\n"), 5),
           "S4 aligned access in helper without proof");

    fp_probes<float>(p, expect);
    fp_probes<double>(p, expect);
    expect(spills<U>(p), "S4 GPR pressure, spill reloads and memory epochs");
    expect(spills<double>(p), "S4 YMM pressure, spill reloads, high VEX registers and Win64 xmm6..15");
    // Forty dependent operations still fit easily in the IR after four
    // copies. The same computation with unroll(1) provides a control.
    std::string loop = "wave.for %i = 0 to N step 1 unroll(4) iter(%s = initial) -> (%r) {\n"
                       "    proof.terminates(steps = N)\n    proof.affine_bounds(%i < N)\n"
                       "    %a0:u64 = iadd(%s, %i)\n";
    for (int i = 0; i < 20; ++i)
        loop += std::format("    %v{0}:u64 = imul(%a{0}, 7)\n    %a{1}:u64 = bit.xor(%v{0}, %i)\n", i, i+1);
    loop += "    wave.yield(%a20)\n  }\n  wave.return(%r)";
    const auto long_loop = program("N:u64, initial:u64", "u64", loop);
    const auto one = change(long_loop, "unroll(4)", "unroll(1)");
    auto body_size = [&](const auto& src) {
        size_t count = 0;
        const bool ok = p.live<U (*)(U,U)>(src, [&](auto fn, const auto& ins) {
            U r = 42;
            for (U i = 0; i < 9; ++i) {
                r += i;
                for (int j = 0; j < 20; ++j) r = (r * 7) ^ i;
            }
            count = ins.size();
            return invoke(fn, U(9), U(42)) == r;
        });
        return ok ? count : size_t(0);
    };
    const auto baseline = body_size(one);
    expect(baseline && body_size(long_loop) >= 3 * baseline, "S4 for_close silently ignores unroll(4) at 40 operations");
    const auto leaf = program("x:u64", "u64", "%v:u64 = call.direct(inc, x)\n  wave.return(%v)", "strict_ieee",
                              "@fn inc(a:u64) -> u64 {\n  proof.stack_bound(64)\n  %b:u64 = iadd(a, 7)\n  wave.return(%b)\n}\n");
    expect(p.live<U (*)(U)>(leaf, [](auto fn, const auto& ins) {
        return invoke(fn, U(-3)) == 4 && std::ranges::none_of(ins, [](const auto& x) {
            return x.call || (x.op >= 0x50 && x.op <= 0x5f) || (x.rm == 4 && (x.op == 0x81 || x.op == 0x83));
        }) && std::ranges::any_of(ins, [](const auto& x) { return x.op == 0x8d; });
    }), "S4 inlined small @fn, immediate LEA and frameless return");
    const auto cycle = program("n:u64, a:u64, b:u64, c:u64", "u64", R"(wave.for %i = 1 to n step 2 unroll(4) iter(%x = a, %y = b, %z = c) -> (%r, %s, %t) {
    %w:u64 = iadd(%x, %i)
    wave.yield(%y, %z, %w)
  }
  %p:u64 = imul(%r, 17)
  %q:u64 = imul(%s, 31)
  %v:u64 = iadd(%p, %q)
  %out:u64 = iadd(%v, %t)
  wave.return(%out))");
    expect(p.live<U (*)(U,U,U,U)>(cycle, [](auto fn, const auto&) {
        for (U n = 0; n < 80; ++n) {
            U x = 5, y = 7, z = 9;
            for (U i = 1; i < n; i += 2) {
                const auto w = x + i;
                x = y; y = z; z = w;
            }
            if (invoke(fn, n, U(5), U(7), U(9)) != 17*x + 31*y + z) return false;
        }
        return true;
    }), "S4 parallel three-cycle and unrolled nonzero start/step/remainder");
    const auto seven = program("a:u64, b:u64, c:u64, d:u64, e:u64, f:u64, g:u64", "u64",
        "%x:u64 = isub(a, b)\n  %y:u64 = isub(c, d)\n  %z:u64 = isub(e, f)\n  %w:u64 = imul(%x, %y)\n"
        "  %v:u64 = imul(%w, %z)\n  %u:u64 = iadd(%v, g)\n  wave.return(%u)");
    expect(p.live<U (*)(U,U,U,U,U,U,U)>(seven, [](auto fn, const auto&) {
        return invoke(fn, U(9), U(2), U(8), U(3), U(7), U(4), U(11)) == 116;
    }), "S4 seventh integer argument from the native stack");
    const auto mixed = program("a:i32, b:f64, c:f32, d:i64, e:f32, f:f64, g:f64", "f64", R"(%x:f64 = cast.i32_to_f64(a)
  %y:f64 = cast.i64_to_f64(d)
  %z:f64 = cast.f32_to_f64(c)
  %w:f64 = cast.f32_to_f64(e)
  %v:f64 = ffma(%x, b, %z)
  %u:f64 = ffma(%y, %w, %v)
  %r:f64 = ffma(f, g, %u)
  wave.return(%r))");
    expect(p.live<double (*)(int32_t,double,float,int64_t,float,double,double)>(mixed, [](auto fn, const auto&) {
        return invoke(fn, int32_t(-3), 2.5, .25f, int64_t(11), -1.5f, 4., 8.) == 8.25;
    }), "S4 mixed seven-slot Win64/System V scalar ABI and conversions");

    const auto path = fs::path(__FILE__).parent_path().parent_path() / "examples/vec3_scale_aos.jots";
    expect(p.live<float (*)(U,Vec3QA*,float,float,float,float)>(file25(path), [](auto fn, const auto&) {
        Vec3QA a[] = {{1,2,3}, {4,5,6}, {7,8,9}};
        const Vec3QA want[] = {{-2,-4,-6}, {-8,-10,-12}, {-14,-16,-18}};
        return invoke(fn, U(3), a, -2.f, 3.f, .25f, -1.f) == -43.5f && !std::memcmp(a, want, sizeof(a));
    }, "jot_vec3_scale_aos"), "S4 f32 struct fields, stride 12 and mixed stack arguments");

    const auto fields = program("A:region_mut<Pair,2>", "f64",
        "%x:f64 = struct.load_field(A, 1, y)\n  %s:f32 = struct.load_field(A, 0, x)\n  %v:f64 = cast.f32_to_f64(%s)\n"
        "  %r:f64 = fadd(%x, %v)\n  struct.store_field(A, 0, y, %r)\n  wave.return(%r)", "strict_ieee",
        "@type struct Pair {\n  field x:f32 @offset(0)\n  field y:f64 @offset(8)\n  layout size=16 align=8\n}\n");
    struct Pair { float x; double y; };
    expect(p.live<double (*)(Pair*)>(fields, [](auto fn, const auto&) {
        Pair a[] = {{2.25f, 0.}, {1.f, 9.}};
        return invoke(fn, a) == 11.25 && a[0].y == 11.25 && a[1].y == 9.;
    }), "S4 mixed f32/f64 struct load and store");
    std::string arms = "wave.switch (x) -> (%r:u64) {\n";
    for (int i = 0; i < 300; ++i)
        arms += std::format("    wave.case {} {{\n      wave.yield({})\n    }}\n", i, 300-i);
    arms += "    wave.default {\n      wave.yield(0)\n    }\n  }\n  wave.return(%r)";
    expect(p.live<U (*)(U)>(program("x:u64", "u64", arms), [](auto fn, const auto&) {
        for (U i = 0; i <= 300; ++i) if (invoke(fn, i) != 300-i) return false;
        return true;
    }), "S4 switch beyond 256 cases, near/far jumps and default");
    imports(p, expect);
}

// 36. Use the images produced by Suite 35 for pure units. For capability
// units recover the pre-sealing bytes from a PE, on either host.
namespace s5 {
using s4::U;
using s4::ptr_bits;
using Ins = std::vector<hv::XInst>;

std::string_view pe_text(const std::string& image) {
    const Image25 b(View(reinterpret_cast<const uint8_t*>(image.data()), image.size()));
    const size_t section = b.u32(60) + 24 + 240;
    return b.bytes.substr(b.u32(section + 20), b.u32(section + 8));
}

size_t gate_offset(std::string_view text) {
    const auto gate = text.find(reinterpret_cast<const char*>(tcb_detail::kCapGateStub), 0, 16);
    check(gate != text.npos && !(gate % 64) && gate + 24 <= text.size(), "S5 aligned 24-byte gate");
    return gate;
}

struct Frame {
    size_t bytes = 0, depth = 0, stack = 0;
    std::set<size_t> calls;
    bool open = false, done = false;
};

// All fixtures declare their @wave last. Recover the frame sizes and
// edges independently of both compilers' IR-level call graphs.
struct Metrics { size_t functions, depth, stack; };
std::string verdict(const fs::path& dir, const std::string& input, Metrics* metrics = nullptr, U cycles = 0) {
    const auto ir = s2::load(dir / input);
    const auto root = merkle_root(ir);
    const auto contract = verify_ir(ir).contract;
    const auto& unit = contract.unit;
    const auto caps = contract.granted_caps;
    const bool gated = (caps & kIoCapsMask) != 0;
    const auto image = gated ? s3::build(dir, input, "s5.exe", "pe-exe") : file25(dir / (unit + ".dll"));
    const auto text = pe_text(image);
    std::string code(text.substr(gated ? gate_offset(text) : 64));
    Ins ins;
    if (gated) {
        code.replace(16, 8, 8, '\0');
        ins = s4::decode({code, {}, 0, 64, 0, 0}, true, true);
    } else {
        const Image25 b(View(reinterpret_cast<const uint8_t*>(image.data()), image.size()));
        ins = s4::decode(s4::layout(b, "jot_" + unit, true), true);
    }
    std::map<size_t, Frame> graph;
    size_t start = 64;
    uint32_t used = 0;
    bool wide = false;
    for (size_t i = 0; i < ins.size(); ++i) {
        const auto& x = ins[i];
        if (x.offset < start) continue;  // inter-function alignment NOPs still count
        auto& f = graph[start];
        if (x.op >= 0x50 && x.op <= 0x57) f.bytes += 8;
        if ((x.op == 0x81 || x.op == 0x83) && x.rm == 4 && x.digit == 5) f.bytes += size_t(x.imm);
        wide |= x.vex && x.L;
        if (x.op == 0xc3) {
            check(!wide || (i && ins[i-1].vex && ins[i-1].map == 1 && ins[i-1].opc == 0x77),
                  "S5 vzeroupper immediately before wide return");
            wide = false;
            start = (x.offset + 64) & ~size_t(63);
        }
        if (!x.call) continue;
        check(f.bytes % 16 == 8 && x.target >= 0 && !(x.target % 64), "S5 aligned call and target");
        if (gated && !x.target) {
            check(i && ins[i-1].op == 0xb9 && ins[i-1].offset + 5 == x.offset &&
                  ins[i-1].imm >= 1 && ins[i-1].imm <= 8, "S5 canonical gate op");
            used |= required_cap_bit(uint32_t(ins[i-1].imm));
            f.depth = 1;
            f.stack = 48;
        } else f.calls.insert(size_t(x.target));
    }
    const auto visit = [&](auto&& self, Frame& f) -> void {
        if (f.done) return;
        check(!f.open, "S5 acyclic direct calls");
        f.open = true;
        for (auto at : f.calls) {
            auto& child = graph.at(at);
            self(self, child);
            f.depth = std::max(f.depth, child.depth + 1);
            f.stack = std::max(f.stack, child.stack + 8);
        }
        f.stack += f.bytes;
        f.done = true;
    };
    for (auto& item : graph) visit(visit, item.second);
    const auto& entry = graph.rbegin()->second;
    const size_t insts = ins.size() + (gated ? 5 : 0), fns = graph.size() + gated;
    if (metrics) *metrics = {fns, entry.depth, entry.stack};
    check(!(used & ~caps) && entry.depth <= 16 && entry.stack <= 4096 && fns == ir.count("fn") + 1 + gated,
          "S5 code metrics " + unit);
    std::string message = "JOT-S1-CERT/1\n";
    for (const auto& hash : {root, sha256(code)})
        message.append(reinterpret_cast<const char*>(hash.data()), hash.size());
    for (size_t n : {size_t(caps), size_t(used), entry.depth, entry.stack, insts, fns})
        for (unsigned shift = 0; shift < 32; shift += 8) message.push_back(char((n >> shift) & 255));
    std::string suffix;
    if (contract.wcet_budget || contract.zero_alloc) {
        for (U n : {contract.wcet_budget,cycles,U(contract.zero_alloc)})
            for (unsigned shift = 0; shift < 64; shift += 8) message.push_back(char((n >> shift) & 255));
        if (contract.wcet_budget) suffix = std::format(" wcet={}/{}",cycles,contract.wcet_budget);
        if (contract.zero_alloc) suffix += " zero_alloc";
    }
    return std::format("VERIFIED {} ({} insts, {} fns, depth {}, stack {} B) cert={} ir_root={}{}\n",
                       unit, insts, fns, entry.depth, entry.stack, s3::digest(message), to_hex(root), suffix);
}

void certificates(const fs::path& dir) {
    for (const std::string input : {s3::source, "binary_search_u64.jots", "fnv1a_hash_u8.jots", "vec_push_filter_u64.jots",
            "ringbuf_u64.jots", "hashmap_u64.jots", "sort_radix_u64.jots", "sort_shell_u64.jots", "dot_f64.jots",
            "norm_l2_f64.jots", "axpy_f32.jots", "dot_f32.jots", "clamp_sum_f32.jots", "str_utf8_search.jots",
            "cli_hello_jot.jots", "cli_file_hash.jots", "cli_copy_upper.jots", "cli_multi_greet.jots"}) {
        const auto want = verdict(dir, input);
        for (auto compiler : {s3::compiler, s4::third}) {
            const auto [rc, out] = s1::child(dir / compiler, {input, "--verify"});
            check(!rc && out == want && !fs::exists(dir / "--verify"),
                  std::format("S5 {} {} --verify: got {}expected {}", compiler, input, out, want));
        }
    }
    const auto exe = dir / s3::compiler;
    s1::put(dir / "--verify", "retain");
    s1::run(exe, {"absent.jots", "--verify"}, 2, "ERROR 2\n");
    s1::run(exe, {"cli_hello_jot.jots", "--verify", "bad"}, 1, "ERROR 1\n");
    const auto bad = [&](const std::string& src, DWORD rc) {
        s1::put(dir / "s5 bad.jots", src);
        s1::run(exe, {"s5 bad.jots", "--verify"}, rc, std::format("ERROR {}\n", rc));
    };
    const auto valid = s1::program("none", "wave.return(%z)");
    bad("@import \"../outside.jots\"\n" + valid, 3);
    bad("@const bytes Broken = hex(zz)\n" + valid, 4);
    bad(s1::program("none", "%v:u64 = cap.args_count()\n  wave.return(%v)"), 5);
    bad(s1::program("none", "%v:u64 = unknown(%z)\n  wave.return(%v)"), 6);
    bad(std::string(4194304, ' '), 7);
    s1::run(exe, {"cli_hello_jot.jots", "--verify"}, 0, verdict(dir, "cli_hello_jot.jots"));
    check(file25(dir / "--verify") == "retain", "S5 success and errors leave existing output untouched");
    // A third argument explicitly selects image mode, per stage1/README.
    check(s3::build(dir, "cli_hello_jot.jots", "--verify", "pe-exe") == file25(dir / "s5.exe"),
          "S5 --verify as an explicit output name");
    fs::remove(dir / "--verify");
}

Ins instructions(const fs::path& dir, std::string unit, bool win) {
    const auto image = file25(dir / (unit + (win ? ".dll" : ".so")));
    const Image25 b(View(reinterpret_cast<const uint8_t*>(image.data()), image.size()));
    return s4::decode(s4::layout(b, "jot_" + unit, win), win);
}

bool branchless(const Ins& ins) {
    for (size_t i = 0; i < ins.size(); ++i) {
        const auto& store = ins[i];
        if (store.op != 0x89 || !store.mem || store.m.scale != 8 || store.m.index < 0) continue;
        for (size_t j = i+1; j < ins.size() && j <= i+5 && ins[j].target == -1; ++j) {
            const auto& x = ins[j];
            if (x.two_byte && x.op2 >= 0x40 && x.op2 <= 0x4f && x.reg == store.m.index) return true;
            if (x.op == 0x83 && x.rm == store.m.index &&
                ((x.digit == 3 && x.imm == -1) || (x.digit == 2 && !x.imm))) return true;
        }
    }
    return false;
}

bool unrolled(const Ins& ins) {
    for (const auto& back : ins) {
        if (back.cc != 5 || back.target < 0 || size_t(back.target) >= back.offset) continue;
        std::set<int64_t> loads, stores, fmas;
        std::set<int> bases, steps;
        bool count = false;
        for (const auto& x : ins) {
            if (x.offset < size_t(back.target) || x.offset >= back.offset) continue;
            if (x.vex && x.L && x.mem && x.m.index < 0) {
                bases.insert(x.m.base);
                if (x.map == 1 && x.opc == 0x28) loads.insert(x.m.disp);
                if (x.map == 1 && x.opc == 0x29) stores.insert(x.m.disp);
                if (x.map == 2 && x.opc == 0xb8 && !x.W) fmas.insert(x.m.disp);
            }
            if (x.op == 0x81 || x.op == 0x83) {
                if ((x.digit == 5 && x.imm == -128) || (x.digit == 0 && x.imm == 128)) steps.insert(x.rm);
                count |= x.digit == 5 && x.imm == 1;
            }
            count |= x.op == 0xff && x.digit == 1;
        }
        if (count && bases.size() == 2 && steps == bases && loads == std::set<int64_t>{0,32,64,96} &&
            stores == loads && fmas == loads) return true;
    }
    return false;
}

bool reduced(const Ins& ins, int stride) {
    bool scaled = false;
    for (size_t i = 0; i < ins.size(); ++i) {
        const auto& x = ins[i];
        if ((x.op == 0x69 || x.op == 0x6b) && x.imm == stride) return false;
        if (x.op != 0x8d || x.m.scale != 2 || x.m.index != x.m.base || x.m.base < 0) continue;
        for (size_t j = i+1; j < ins.size() && j <= i+4; ++j) {
            const auto& y = ins[j];
            scaled |= (y.mem && y.m.index == x.reg && y.m.scale * 3 == stride) ||
                      (y.op == 0xc1 && y.digit == 4 && y.rm == x.reg && y.imm >= 0 && y.imm < 6 &&
                       (3 << y.imm) == stride);
        }
    }
    return scaled;
}

void append(const s4::Kernel& k) {
    Guarded data(128), input(256);
    for (U cap : {0, 8, 16}) for (U limit : {U(0), cap/2, cap, cap+1})
        for (U len : {U(0), cap-1, cap, cap+1}) for (U n : {0,1,2,31}) for (int pattern = 0; pattern < 4; ++pattern) {
            auto* out = data.tail<U>(cap);
            auto* in = input.tail<U>(n);
            alignas(64) std::array<U,16> ref{};
            for (U i = 0; i < cap; ++i) ref[i] = out[i] = ~i;
            for (U i = 0; i < n; ++i)
                in[i] = pattern == 0 || (pattern == 2 && !(i % 2)) || (pattern == 3 && i == 0) ? 100+i : i;
            VecHdrU64 a{len, limit}, b = a;
            const auto got = k.call<U>(cap, &a, out, n, in, U(100));
            const auto want = k.reference({cap, ptr_bits(&b), ptr_bits(ref.data()), n, ptr_bits(in), 100});
            check(got == want && a.len == b.len && a.cap == limit && a.len == len + got &&
                  (!cap || !std::memcmp(out, ref.data(), cap * sizeof(U))),
                  std::format("S5 append Cap={} Hdr=({}, {}) N={} pattern={}", cap, len, limit, n, pattern));
        }
}

void axpy(const s4::Kernel& k) {
    alignas(64) float x[8200], y[8200], ref[8200];
    for (size_t t = 0; t <= 36; ++t) {
        const size_t n = t == 36 ? 8192 : t;
        for (size_t i = 0; i < std::size(x); ++i) {
            x[i] = i % 7 == 0 ? std::bit_cast<float>(0x7fc04242u) :
                   i % 7 == 1 ? std::numeric_limits<float>::denorm_min() : float(int(i%59)-29) / 17.f;
            y[i] = ref[i] = i % 7 == 1 ? -0.f : float(int(i%31)-15) / 13.f;
        }
        constexpr float alpha = -1.00000011920928955078125f;
        k.call<void>(n, x, y, alpha);
        require(ffi_call_axpy_f32(k.stage0, n, x, ref, alpha));
        check(!std::memcmp(y, ref, sizeof(y)), std::format("S5 bitwise AXPY including slack N={}", n));
    }
}

void hashmap(const s4::Kernel& k) {
    alignas(64) HashSlotU64 table[8]{}, ref[8]{};
    const auto batch = [&](U mode, std::initializer_list<U> keys, U expected) {
        alignas(64) U a[10]{}, b[10]{};
        for (size_t i = 0; i < keys.size(); ++i) a[i] = b[i] = 101+i;
        const auto got = k.call<U>(U(8), table, keys.size(), keys.begin(), a, mode);
        const auto want = k.reference({8, ptr_bits(ref), keys.size(), ptr_bits(keys.begin()), ptr_bits(b), mode});
        check(got == want && want == expected && !std::memcmp(a,b,sizeof(a)) && !std::memcmp(table,ref,sizeof(ref)),
              std::format("S5 hashmap mode={} expected={} got={}", mode, expected, got));
    };
    batch(0, {0,1,2,3,4,5,6,7,8}, 8);
    batch(0, {8,9}, 0);
    batch(1, {0,7,8,9}, 2);
    batch(2, {1,1,4,9}, 2);
    batch(0, {7,6,8,9}, 4);
    batch(1, {0,1,2,3,4,5,6,7,8,9}, 8);
    batch(2, {0,2,3,5,6,7,8,9}, 8);
    batch(1, {2,7}, 0);
    batch(0, {UINT64_MAX,0,UINT64_MAX}, 3);
    batch(1, {0,UINT64_MAX}, 2);
    batch(3, {0}, 0);
}

void utf8(const s4::Kernel& k) {
    Guarded text(512), pattern(32);
    const auto run = [&](const std::string& hay, const std::string& needle, U expected) {
        auto* h = text.tail<uint8_t>(hay.size());
        auto* p = pattern.tail<uint8_t>(needle.size());
        std::memcpy(h, hay.data(), hay.size());
        std::memcpy(p, needle.data(), needle.size());
        const auto got = k.call<U>(hay.size(), h, needle.size(), p);
        check(got == expected && got == k.reference({hay.size(), ptr_bits(h), needle.size(), ptr_bits(p)}),
              std::format("S5 UTF-8 hay={} needle={} expected={} got={}", hay.size(), needle.size(), expected, got));
    };
    for (size_t n : {0,31,32,63,64,127,128,131,132,255}) {
        const std::string prefix(n, 'x'), mixed = "\xc2\x80\xe6\x97\xa5\xf4\x8f\xbf\xbf";
        run(prefix + mixed, mixed, n);
        run(prefix + mixed, mixed.substr(5), n+5);
        run(prefix + mixed, "\xc2\x81", kStrNotFound);
        for (const std::string bad : {"\x80","\xc0\xaf","\xe0\x9f\xbf","\xed\xa0\x80","\xf0\x80\x80\x80",
                                      "\xf4\x90\x80\x80","\xf5\x80\x80\x80","\xc2","\xe6\x97","\xf0\x9f\x98"}) {
            run(prefix + mixed + bad, mixed, kStrInvalid);
            run(prefix + mixed, bad, kStrInvalid);
        }
    }
}

template<class T>
void scalar_fp(const s4::Probes& p) {
    const std::string ty = sizeof(T) == 4 ? "f32" : "f64";
    const auto sel = s4::program("c:u64, A:region<" + ty + ",1>, B:region<" + ty + ",1>", ty,
        std::format(R"(%yes:bool = cmp.ne(c, 0)
  %x:{0} = load.scalar<{0}>(A, 0)
  %y:{0} = load.scalar<{0}>(B, 0)
  %r:{0} = select.scalar(%yes, %x, %y)
  wave.return(%r))", ty));
    check(p.live<T (*)(U,T*,T*)>(sel, [](auto fn, const Ins&) {
        Guarded a(16), b(16);
        T* x = a.tail<T>(1);
        T* y = b.tail<T>(1);
        *x = T(-0.);
        *y = T(3.25);
        return s4::identical(s4::invoke(fn, U(1), x, y), *x) && s4::invoke(fn, U(0), x, y) == *y;
    }), "S5 select.scalar at guard page " + ty);

    // The fourth FP argument is dead in leaf. The argument move itself
    // still destroys xmm3, which the outer caller might otherwise keep live.
    const auto nested = s4::program(std::format("a:{0}, b:{0}, c:{0}, d:{0}", ty), ty,
        std::format(R"(%v:{0} = call.direct(middle, a, b)
  %r:{0} = fadd(%v, d)
  wave.return(%r))", ty), "strict_ieee",
        std::format(R"(@fn leaf(a:{0}, b:{0}, c:{0}, d:{0}) -> {0} {{
  proof.stack_bound(256)
  wave.for %i = 0 to 3 step 1 unroll(1) iter(%s = a) -> (%v) {{
    proof.terminates(steps = 3)
    proof.affine_bounds(%i < 3)
    %next:{0} = fadd(%s, b)
    wave.yield(%next)
  }}
  wave.return(%v)
}}
@fn middle(x:{0}, y:{0}) -> {0} {{
  proof.stack_bound(256)
  %v:{0} = call.direct(leaf, x, y, x, y)
  wave.return(%v)
}}
)", ty));
    check(p.live<T (*)(T,T,T,T)>(nested, [](auto fn, const Ins& ins) {
        return std::ranges::count_if(ins, [](const auto& x) { return x.call; }) >= 2 &&
               s4::invoke(fn, T(3), T(7), T(11), T(19)) == T(43);
    }), "S5 nested XMM argument clobber " + ty);
}

void regressions(const fs::path& dir) {
    const s4::Probes p{dir};
    scalar_fp<float>(p);
    scalar_fp<double>(p);
    for (const std::string op : {"udiv", "urem"}) {
        const auto src = s4::program("x:u64, y:u64, fallback:u64", "u64",
            "%zero:u64 = isub(y, y)\n  %r:u64 = " + op + ".checked(x, %zero, fallback)\n  wave.return(%r)");
        check(p.live<U (*)(U,U,U)>(src, [](auto fn, const Ins&) {
            return s4::invoke(fn, U(29), U(7), ~U(1)) == ~U(1);
        }), "S5 folded zero divisor " + op);
    }
}

}  // namespace s5

void suite_phase_s5_self_cert_and_codegen(const fs::path& dir, const WaveSuite& w, const StdlibKernels& lib) {
    s5::certificates(dir);
    for (bool win : {true, false}) {
        check(s5::branchless(s5::instructions(dir, "vec_push_filter_u64", win)), "S5 branchless append update");
        check(s5::unrolled(s5::instructions(dir, "axpy_f32", win)), "S5 4x FMA pointer cursors");
        check(s5::reduced(s5::instructions(dir, "hashmap_u64_batch", win), 24), "S5 scaled hash slot addressing");
    }
    const auto run = [&](std::string unit, const ExecutableUnit& ref, auto test) {
        const Library25 image(dir / (unit + s4::suffix));
        test(s4::Kernel{image, "jot_" + unit, ref});
    };
    run("vec_push_filter_u64", lib.unit(StdlibId::Vec).exe, s5::append);
    run("axpy_f32", w.axpy.unit, s5::axpy);
    run("hashmap_u64_batch", lib.unit(StdlibId::HashMap).exe, s5::hashmap);
    run("str_utf8_search", lib.unit(StdlibId::Str).exe, s5::utf8);
    s5::regressions(dir);
}

namespace s5 {
// Import the real certifier with a test-only entry. The instruction fixtures
// are data in Out, never loaded as executable code. Work offsets follow the
// layout in stage1/README.md (format 2 selects the Win64 register contract).
template<class Test>
void with_certifier(const fs::path& dir, Test test) {
    const auto src = file25(dir / s3::source);
    s1::put(dir / "stage1/check.jots", src.substr(0, src.find("@module")) +
        s4::program("Work:region_mut<u64, 524288>, Out:region_mut<u64, 524288>", "u64",
                    "call.direct(tcb_certify, Work, Out)\n  %err:u64 = load.scalar<u64>(Work, 0)\n  wave.return(%err)"));
    const auto name = std::string("certifier") + s4::suffix;
    s3::build(dir, "stage1/check.jots", name, s4::format);
    const Library25 lib(dir / name);
    const auto certify = lib.symbol<U (*)(U*,U*)>("jot_probe");
    std::vector<U> work(524288), out(524288);
    const auto run = [&](const std::vector<Bytes>& functions, bool gate = false, bool sealed = false,
                         U stack_limit = 0, U ext_ops = 0) {
        std::ranges::fill(work, 0);
        std::ranges::fill(out, 0);
        auto* bytes = reinterpret_cast<uint8_t*>(out.data());
        work[33] = gate ? 0 : 2;
        if (stack_limit) work[65536+4] = (stack_limit+1) << 48;  // entry call_graph max_stack_bytes + 1
        if (gate) {
            work[32] = kCapStdio;
            work[120799] = ext_ops;  // allowed extended gate selectors
            work[51] = 64;
            std::memcpy(bytes + 64, tcb_detail::kCapGateStub, 16);
            bytes[80] = uint8_t(sealed);
            std::memset(bytes + 88, 0xcc, 40);
        }
        size_t pos = work[52] = gate ? 128 : 64;
        size_t i = 0;
        for (const auto& fn : functions) {
            while (pos % 64) bytes[pos++] = 0x90;
            work[4096 + 8*i++] = pos;
            std::memcpy(bytes + pos, fn.data(), fn.size());
            pos += fn.size();
        }
        work[53] = pos;
        return certify(work.data(), out.data());
    };
    test(run, work);
}

template<class Expect>
void certifier(const auto& run, const auto& work, Expect expect) {
    expect(run({{0x53,0x31,0xdb,0x5b,0xc3}}) == 0 && work[45056] == 8, "S5 saved RBX, balanced push/pop");
    expect(run({{0x53,0x5d,0xc3}}) == 8, "S5 mismatched epilogue");
    expect(run({{0x53,0xeb,1,0x5b,0xc3}}) == 8, "S5 branch skips pop");
    expect(run({{0x31,0xdb,0xc3}}) == 8, "S5 unsaved RBX");
    expect(run({{0x31,0xf6,0xc3}}) == 8, "S5 unsaved Win64 RSI");
    expect(run({{0xc5,0xf8,0x28,0xf0,0xc3}}) == 8, "S5 unsaved Win64 XMM6");
    expect(run({{0xc5,0xfc,0x28,0xc1,0xc5,0xf8,0x77,0xc3}}) == 0, "S5 wide instruction with vzeroupper");
    expect(run({{0xc5,0xfc,0x28,0xc1,0xc3}}) == 8, "S5 wide instruction without vzeroupper");
    expect(run({{0xc5,0xfc,0x28,0xc1,0xeb,3,0xc5,0xf8,0x77,0xc3}}) == 8, "S5 branch bypasses vzeroupper");
    expect(run({{0xeb,1,0x31,0xc0,0xc3}}) == 8, "S5 jump into instruction");
    expect(run({{0xeb,62,0xc3},{0xc3}}) == 8, "S5 jump to adjacent function");
    expect(run({{0xb8,0,0}}) == 8, "S5 truncated immediate");
    for (auto bad : std::vector<Bytes>{{0x0f,5},{0x0f,0x34},{0xcd,0x80},{0xcc},{0xec},{0xee},{0x0f,0x31},
            {0x0f,1,0xf9},{0xc5,0xfc,0x77},{0x62,0xf1,0x7c,0x48,0x58,0xc0},{0x8f,0xe9,0x78,0x90,0xc0},
            {0xff,0xd0},{0xff,0xe0},{0xf7,0xf1},{0xf7,0xf9},{0x66,0x66,0x90}}) {
        const auto why = std::format("S5 forbidden encoding {:02x} {:02x}", bad.front(), bad.back());
        bad.push_back(0xc3);
        expect(run({bad}) == 8, why.c_str());
    }
    Bytes division{0x85,0xc9,0x74,4,0x31,0xd2,0xf7,0xf1,0xc3};
    expect(run({division}) == 0, "S5 guarded div ecx");
    division[1] = 0xc0;
    expect(run({division}) == 8, "S5 guard tests wrong divisor");
    division[1] = 0xc9;
    division[3] = 2;
    expect(run({division}) == 8, "S5 guard jumps directly to division");

    // One 8-byte push plus return address per edge.
    const Bytes call{0x53,0xe8,58,0,0,0,0x5b,0xc3};
    std::vector<Bytes> chain(16, call);
    chain.push_back({0xc3});
    expect(run(chain) == 0 && work[45059] == 16 && work[45057] + work[45056] == 256, "S5 depth 16");
    chain.insert(chain.begin(), call);
    expect(run(chain) == 8, "S5 depth 17");
    chain.insert(chain.begin(), Bytes{0xc3});
    expect(run(chain) == 8, "S5 depth limit also applies to a disconnected helper chain");
    expect(run({{0xc3},{0x53,0xe8,0xfa,0xff,0xff,0xff,0x5b,0xc3}}) == 8, "S5 disconnected self-cycle");
    expect(run({{0xe8,59,0,0,0,0xc3},{0xc3}}) == 8, "S5 call without stack alignment");
    expect(run({{0x53,0xe8,59,0,0,0,0x5b,0xc3},{0x90,0xc3}}) == 8, "S5 call into helper body");
    Bytes frame{0x48,0x81,0xec,0xf0,0x0f,0,0,0x48,0x81,0xc4,0xf0,0x0f,0,0,0xc3};
    expect(run({call,frame}) == 0 && work[45056]+work[45057] == 4096, "S5 exactly 4 KiB cumulative stack");
    frame[3] = frame[10] = 0xf8;
    expect(run({call,frame}) == 8, "S5 cumulative stack exceeds 4 KiB");
    expect(run({{0xc3},call,frame}) == 8, "S5 cumulative stack limit also applies to disconnected helpers");
    frame[4] = frame[11] = 0x10;
    expect(run({frame}) == 8, "S5 oversized individual frame");

    Bytes gate{0x53,0xb9,1,0,0,0,0xe8,0xb5,0xff,0xff,0xff,0x5b,0xc3};
    expect(run({gate}, true) == 0 && work[61459] == kCapStdio && work[45057] == 48 &&
           work[45059] == 1, "S5 gate used bit, depth and stack cost");
    expect(run({gate}, true, true) == 8, "S5 pre-sealed gate slot");
    expect(run({gate}) == 8, "S5 gate call in pure unit");
    for (uint8_t op : std::array<uint8_t,3>{0,3,9}) {
        gate[2] = op;
        expect(run({gate}, true) == 8, std::format("S5 invalid or ungranted op {}", op).c_str());
    }
    gate[2] = 1;
    gate[7] -= 2;
    gate.insert(gate.begin()+1, {0xeb,5});
    expect(run({gate}, true) == 8, "S5 jump bypasses gate selector");
}

std::string stack_chain(bool reachable) {
    std::string helpers;
    for (unsigned i = 0; i < 6; ++i) {
        helpers += std::format("@fn f{}(A:region_mut<u64,96>) -> u64 {{\n  proof.stack_bound(1024)\n", i);
        for (unsigned j = 0; j < 96; ++j)
            helpers += std::format("  %x{0}:u64 = load.scalar<u64>(A, {0})\n", j);
        helpers += i ? std::format("  %s0:u64 = call.direct(f{}, A)\n", i-1) : "  %s0:u64 = const.u64(0)\n";
        for (unsigned j = 0; j < 96; ++j)
            helpers += std::format("  %s{1}:u64 = iadd(%s{0}, %x{0})\n", j, j+1);
        helpers += "  wave.return(%s96)\n}\n";
    }
    return s4::program("A:region_mut<u64,96>", "u64", reachable ? "%v:u64 = call.direct(f5, A)\n  wave.return(%v)" :
                       "%v:u64 = const.u64(0)\n  wave.return(%v)", "strict_ieee", helpers);
}

bool hoisted(const Ins& ins) {
    for (const auto& x : ins) {
        if (x.op < 0xb8 || x.op > 0xbf || !x.W) continue;
        const auto imm = U(x.imm);
        if (imm != 11400714819323198485ull && imm != 13787848793156543929ull && imm != 10723151780598845931ull) continue;
        for (const auto& edge : ins)
            if (!edge.call && edge.target >= 0 && size_t(edge.target) <= x.offset && x.offset < edge.offset) return false;
    }
    return true;
}

template<class Expect>
void append_variants(const fs::path& dir, Expect expect) {
    const auto source = file25(dir / "vec_push_filter_u64.jots");
    const auto nested = s4::change(s4::change(source,
        "    %push:bool = bit.and(%keep, %room)\n    wave.if (%push) -> (%len2:u64) {",
        "    wave.if (%room) -> (%len2:u64) {\n      wave.if (%keep) -> (%inner:u64) {"),
        "    wave.yield(%len2)", "      wave.yield(%inner)\n    }\n    wave.else {\n      wave.yield(%len)\n    }\n    wave.yield(%len2)");
    const auto swapped = s4::change(s4::change(source, "bit.and(%keep, %room)", "bit.and(%room, %keep)"),
                                     "cmp.ge(%x, min_val)", "cmp.lt(min_val, %x)");
    for (bool split : {false, true}) {
        bool shape = false;
        const bool ok = s4::Probes{dir}.live<U (*)(U,VecHdrU64*,U*,U,U*,U)>(split ? nested : swapped,
            [&](auto fn, const Ins& ins) {
                shape = branchless(ins);
                Guarded data(64);
                U in[]{5,6,3,7,2,1};
                for (U cap : {0,8}) for (U len : {0,6,7,8,9}) for (U n = 0; n <= std::size(in); ++n) {
                    auto* out = data.tail<U>(cap);
                    std::fill_n(out, cap, ~U(0));
                    U expected[8];
                    std::ranges::fill(expected, ~U(0));
                    auto pos = len;
                    for (U i = 0; i < n; ++i)
                        if (pos < cap && (split ? in[i] >= 5 : in[i] > 5)) expected[pos++] = in[i];
                    VecHdrU64 h{len, cap};
                    if (s4::invoke(fn, cap, &h, out, n, in, U(5)) != pos-len || h.len != pos || h.cap != cap ||
                        (cap && std::memcmp(out, expected, sizeof(expected)))) return false;
                }
                return true;
            }, "jot_vec_push_filter_u64");
        expect(ok, split ? "S5 nested guards preserve slack" : "S5 swapped comparisons preserve slack");
        expect(shape, split ? "S5 nested capacity guard still branches on keep" : "S5 swapped append uses branchless update");
    }
}

// Execute the platform script on a private tree. A developer's warm cache
// must neither hide newly created entries nor be deleted by this test.
template<class Expect>
void bootstrap(Expect expect) {
    const TempCache tmp;
    const auto root = fs::path(__FILE__).parent_path().parent_path();
    for (auto sub : {"stage1", "examples", "stdlib", "kernels"}) {
        fs::create_directory(tmp.path / sub);
        for (const auto& file : fs::directory_iterator(root / sub))
            if (file.path().extension() == ".jots") fs::copy_file(file, tmp.path / sub / file.path().filename());
    }
    fs::create_directory(tmp.path / "bin");
    fs::create_directory(tmp.path / "scripts");
    const fs::path binary = s3::windows ? "bin/jot.exe" : "bin/jot";
    const fs::path script = s3::windows ? "scripts/bootstrap_stage1.ps1" : "scripts/bootstrap_stage1.sh";
    for (const auto& f : {binary, script}) fs::copy_file(root / f, tmp.path / f);
#ifdef _WIN32
    wchar_t system[MAX_PATH]{};
    const auto length = GetSystemDirectoryW(system, MAX_PATH);
    check(length && length < MAX_PATH, "S5 PowerShell directory");
    const auto [rc, log] = review_cli_json(tmp.path, L"powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\\bootstrap_stage1.ps1",
                                           fs::path(system) / "WindowsPowerShell/v1.0/powershell.exe");
#else
    const auto [rc, log] = review_cli_json(tmp.path, L"bash scripts/bootstrap_stage1.sh", "/bin/bash");
#endif
    expect(!rc && log.contains("[stage1] OK:") && log.contains("18 sources certified") &&
           log.contains("3 kernels as .dll and .so, certified"),
           "S5 bootstrap fixed point, cross-format libraries, CLI and certificates");
    expect(!fs::exists(tmp.path / ".jot-cache"), "S5 bootstrap leaves .jot-cache in source tree");
    expect(!fs::exists(tmp.path / "--verify"), "S5 bootstrap leaves stray --verify file");
}
}  // namespace s5

template<class Expect>
void review_phase_s5(const fs::path& dir, Expect expect) {
    using namespace s5;
    with_certifier(dir, [&](const auto& run, const auto& work) { certifier(run, work, expect); });
    const auto image = s3::build(dir, "cli_hello_jot.jots", "gate.exe", "pe-exe");
    const auto text = pe_text(image);
    expect(gate_offset(text) > 0 && gate_offset(text) % 16 == 0 && gate_offset(text) + 24 < text.size(),
           "S5 section 1.1 canonical runtime-prefix aligned __jot_cap_gate span");
    const auto large = stack_chain(true);
    s1::put(dir / "stack.jots", large);
    s1::put(dir / "--verify", "keep");
    const auto rejected = [&] {
        const auto [rc, msg] = s1::child(dir / s3::compiler, {"stack.jots", "--verify"});
        return rc == 8 && msg == "ERROR 8\n" && file25(dir / "--verify") == "keep";
    };
    expect(rejected(), "S5 --verify ERROR 8 for >4096 B cumulative stack, no output");
    for (auto fmt : {"pe-exe","elf-exe","dll","elf-so"})
        expect(s4::Probes{dir}.reject(large, 8, fmt), std::format("S5 {} TCB failure preserves output", fmt).c_str());
    s1::put(dir / "stack.jots", stack_chain(false));
    expect(rejected(), "S5 --verify accepts a disconnected >4096 B call chain");
    fs::remove(dir / "--verify");
    append_variants(dir, expect);
    for (bool win : {true, false})
        expect(hoisted(instructions(dir, "hashmap_u64_batch", win)),
               win ? "S5 DLL hash multipliers reloaded inside batch loop" : "S5 ELF hash multipliers reloaded inside batch loop");
    bootstrap(expect);
}

// 37. Dense products and non-temporal streaming. Use independent, differently
// poisoned output buffers so stale C, Y or Pack contents cannot mask an error.
namespace dense {
using s4::U;
using s5::Ins;
struct Buffer {
    static constexpr float guard = -0x1.23456p+80f;
    std::vector<float> storage;
    size_t n;
    float* p;
    explicit Buffer(size_t count, bool aligned = false) : storage(count + 32, guard), n(count) {
        p = storage.data() + 8;
        while (uintptr_t(p) % 32) ++p;
        if (!aligned) ++p;  // exactly 4 mod 32, even for an empty region
    }
    void fill(float v) { std::fill_n(p, n, v); }
    void random(std::mt19937& g, bool integers = false) {
        for (size_t i = 0; i < n; ++i)
            p[i] = integers ? float(int(g() % 15) - 7) : float(1 + g() % 10000) / 10001.0f;
    }
    bool intact() const {
        return std::all_of(p - 8, p, [](float f) { return f == guard; }) &&
               std::all_of(p + n, p + n + 8, [](float f) { return f == guard; });
    }
    GA read() const { return GA::region(p, n, uintptr_t(p) % 32 ? 4 : 32); }
    GA write() const { return GA::region_mut(p, n, uintptr_t(p) % 32 ? 4 : 32); }
};

void product(const s4::Kernel& kernel, const UnitIR& ir, bool matrix, U m, U n, U k, bool arm) {
    const auto where = std::format("{} M={} N={} K={}", kernel.symbol, m, n, k);
    std::mt19937 g(314159);
    Buffer a(m*k), b(k*n), c(m*n), out(m*n), pack(matrix ? 83968 : 0, true), scratch(pack.n, true);
    const bool exact = k == 257;
    a.random(g, exact);
    b.random(g, exact);
    c.fill(-7);
    out.fill(-13);
    pack.fill(-23);
    scratch.fill(-29);
    const auto run = [&](std::initializer_list<GA> args) {
        if (arm) generic25(ir, kernel.stage0, args);
        else require(ffi_call_wave_generic(kernel.stage0, verify_ir(ir).contract, args));
    };
    if (matrix) {
        run({GA::u64(m), GA::u64(n), GA::u64(k), a.read(), b.read(), c.write(), pack.write()});
        kernel.call<void>(m, n, k, a.p, b.p, out.p, scratch.p);
    } else {
        run({GA::u64(m), GA::u64(k), a.read(), b.read(), c.write()});
        kernel.call<void>(m, k, a.p, b.p, out.p);
    }
    check(a.intact() && b.intact() && c.intact() && out.intact() && pack.intact() && scratch.intact(), where + " guard");
    // Positive inputs keep the relative-error oracle well conditioned.
    // Signed small integers exercise cancellation without any rounding.
    const double nu = double(matrix ? k : (k+7)/8 + 8) * 0x1p-24;
    const double bound = exact ? 0 : std::min(1e-5, nu / (1 - nu));
    for (U i = 0; i < m; ++i) for (U j = 0; j < n; ++j) {
        double sum = 0;
        for (U t = 0; t < k; ++t) sum += double(a.p[i*k+t]) * b.p[t*n+j];
        const float x = c.p[i*n+j], y = out.p[i*n+j];
        if (!(std::abs(x-sum) <= bound*std::abs(sum) && s4::identical(x, y)))
            throw std::runtime_error(std::format("{} [{},{}] Stage 0 {}, Stage 1 {}, reference {}, bound {}",
                                                where, i, j, x, y, sum, bound*std::abs(sum)));
    }
    // Inspect the last packed block including the padded lanes, independently
    // of the store masks that hide those lanes in the final matrix.
    if (!matrix || !m || !n || !k) return;
    const U row = (m-1)/72*72, col = (n-1)/256*256, inner = (k-1)/256*256;
    for (U t = 0; t < k-inner; ++t) {
        for (U r = 0; r < (m-row+5)/6*6; ++r) {
            const U at = (r/6)*1536 + t*6 + r%6;
            const float want = row+r < m ? a.p[(row+r)*k+inner+t] : 0;
            check(pack.p[at] == want && scratch.p[at] == want, "packed A panel and zero padding");
        }
        for (U j = 0; j < (n-col+15)/16*16; ++j) {
            const U at = 18432 + (j/16)*4096 + t*16 + j%16;
            const float want = col+j < n ? b.p[(inner+t)*n+col+j] : 0;
            check(pack.p[at] == want && scratch.p[at] == want, "packed B panel and zero padding");
        }
    }
}

void triad(const s4::Kernel& kernel, const UnitIR& ir) {
    std::mt19937 g(271828);
    for (U n : {0,1,7,8,31,32,33,4099}) {
        Buffer a(n,true), out(n,true), b(n,true), c(n,true);
        a.fill(-7);
        out.fill(-13);
        b.random(g);
        c.random(g);
        constexpr float s = -0x1.000002p0f;
        if (n) { b.p[0] = 1; c.p[0] = 0x1.fffffcp-1f; } // only fused arithmetic retains the residual
        const std::initializer_list<GA> args{GA::u64(n), a.write(), b.read(), c.read(), GA::f32(s)};
        if (n == 33) generic25(ir, kernel.stage0, args);
        else require(ffi_call_wave_generic(kernel.stage0, verify_ir(ir).contract, args));
        kernel.call<void>(n, out.p, b.p, c.p, s);
        check(a.intact() && out.intact() && b.intact() && c.intact(), std::format("triad guard N={}", n));
        for (U i = 0; i < n; ++i) {
            const float ref = std::fma(s, c.p[i], b.p[i]);
            if (!s4::identical(a.p[i], ref) || !s4::identical(out.p[i], ref))
                throw std::runtime_error(std::format("triad N={} lane {} Stage 0 {} Stage 1 {} fma {}", n, i, a.p[i], out.p[i], ref));
        }
    }
}

bool broadcast(const hv::XInst& x, bool fp64 = false) {
    return x.vex && x.map == 2 && x.pp == 1 && x.L && !x.W && x.mem && x.opc == (fp64 ? 0x19 : 0x18);
}

// Locate the innermost back edge by its work, independently of code offsets.
// GEMV splits into 8 sums. The 12 accumulators of GEMM must not split into 24.
bool inner(const Ins& ins, bool matrix, bool stage1, int unroll = 2, int rows = 4) {
    for (const auto& back : ins) {
        if (back.target < 0 || size_t(back.target) >= back.offset) continue;
        std::set<int> registers, accum;
        std::map<int, int64_t> steps;
        std::set<int64_t> a, b;
        int fmas = 0, ar = -1, br = -1;
        bool bad = false;
        for (const auto& x : ins) {
            if (x.offset < size_t(back.target) || x.offset >= back.offset) continue;
            if (x.target >= 0 || x.op == 0x69 || x.op == 0x6b || (x.two_byte && x.op2 == 0xaf)) bad = true;
            if ((x.op == 0x81 || x.op == 0x83) && (x.digit == 0 || x.digit == 5))
                steps[x.rm] = x.digit == 0 ? x.imm : -x.imm;
            if (!x.vex || !x.L) continue;
            if (x.mem && x.m.base == 4) bad = true;
            registers.insert(x.reg);
            if (x.map == 2 && x.opc == 0xb8 && !x.W) {
                ++fmas;
                accum.insert(x.reg);
                if (matrix && x.mem) bad = true;
            } else if (broadcast(x)) {
                bad |= (ar >= 0 && ar != x.m.base) || x.m.index >= 0;
                ar = x.m.base;
                a.insert(x.m.disp);
            } else if (x.map == 1 && x.mem && (x.opc == 0x10 || x.opc == 0x28)) {
                bad |= (br >= 0 && br != x.m.base) || x.m.index >= 0;
                br = x.m.base;
                b.insert(x.m.disp);
            }
        }
        if (bad || fmas != (matrix ? 12 : rows)*unroll) continue;
        if (!matrix) return accum.size() == size_t(fmas <= 12 ? fmas : rows) && b.size() == size_t(unroll);
        if (stage1 && (!registers.contains(5) || registers.contains(4))) return false;
        return accum.size() == 12 && registers.size() == 15 && steps[ar] == 48 && steps[br] == 128 &&
               a == std::set<int64_t>{0,4,8,12,16,20,24,28,32,36,40,44} && b == std::set<int64_t>{0,32,64,96};
    }
    return false;
}

bool fenced(const Ins& ins) {
    if (std::ranges::count_if(ins, hv::axpy_aot::is_nt_store) < 5 || ins.back().op != 0xc3) return false;
    size_t i = ins.size()-1;
    if (!i || !hv::axpy_aot::is_vzeroupper(ins[--i])) return false;
    while (i && ins[i-1].op >= 0x58 && ins[i-1].op <= 0x5f) --i;
    if (i && (ins[i-1].op == 0x83 || ins[i-1].op == 0x81) && ins[i-1].digit == 0 && ins[i-1].rm == 4) --i;
    while (i && ins[i-1].vex && !ins[i-1].L && ins[i-1].opc == 0x10 && ins[i-1].m.base == 4) --i;
    return i && hv::axpy_aot::is_sfence(ins[i-1]) && ins[i].offset == ins[i-1].offset + 3 &&
           std::ranges::none_of(ins, [&](const auto& x) { return x.target > int64_t(ins[i-1].offset); });
}

void target(const fs::path& dir, const std::string& unit) {
    const auto input = unit + ".jots";
    const auto source = file25(fs::path(__FILE__).parent_path().parent_path() / "kernels" / input);
    s1::put(dir / input, source);
    const auto ir = parse(source);
    const auto ic = verify_ir(ir);
    check(ic.ok && !ic.contract.granted_caps && ic.contract.lowering == "wave_ssa" && format_jots(ir) == source,
          unit + " canonical pure wave");
    const auto compiled = require(compile_unit(ir));
    const auto cert = certify_unit(ir, compiled.code);
    check(cert.verified && certificate_intact(cert) && cert.sha256_ir == merkle_root(ir) && compiled.abi == generic_abi,
          unit + " JOT-CERT/6");
    const auto [rc, report] = review_cli_json(dir, L"jot.exe verify --no-cache " + fs::path(input).wstring());
    check(!rc && report.contains("RESULT: VERIFIED") && report.contains("JOT-HYBRID/8 ") &&
          report.contains(to_hex(cert.sha256_ir)) && report.contains(to_hex(cert.cert_digest)) && report.contains("(--no-cache)"),
          unit + " Stage 0 uncached certificate and hybrid verification");
    const bool gemm = unit == "gemm_f32", nt = unit == "triad_nt_f32";
    const auto inspect = [&](const Ins& ins, bool stage1, std::string_view fmt) {
        check(nt ? fenced(ins) : inner(ins, gemm, stage1), std::format("{} {} inner loop or fence", unit, fmt));
    };
    check(cert.uses_nt_stores == nt, unit + " NT flag");
    inspect(require(hv::recover_operands(compiled.code, cert.listing)), false, "Stage 0");
    for (bool win : {true,false}) {
        const auto fmt = win ? "dll" : "elf-so";
        const auto name = unit + (win ? ".dll" : ".so");
        const auto bytes = s3::build(dir, input, name, fmt);
        check(bytes == s3::build(dir, input, "third_" + name, fmt, s4::third), name + " jotc2 == jotc3");
        const auto ins = s5::instructions(dir, unit, win);
        inspect(ins, true, fmt);
        if (gemm && win) {
            // Check the DLL on either host, in addition to the live Win64
            // snapshots taken by s4::invoke around every native call.
            std::map<int,int64_t> saves, restores;
            for (const auto& x : ins) {
                if (!x.vex || x.L || x.map != 1 || x.pp || !x.mem || x.m.base != 4 || x.reg < 6) continue;
                if (x.opc == 0x11) saves[x.reg] = x.m.disp;
                if (x.opc == 0x10) restores[x.reg] = x.m.disp;
            }
            check(saves.size() == 10 && saves == restores, "GEMM DLL saves and restores xmm6..15");
        }
    }
    // Reconstruct the signed message from decoded instructions, frames,
    // capabilities and the Stage 0 IR root. S3 and S5 do this for jotc itself.
    const auto verdict = s5::verdict(dir, input);
    for (auto driver : {s3::compiler, s4::third})
        s1::run(dir / driver, {input, "--verify"}, 0, verdict);
    check(!fs::exists(dir / "--verify"), unit + " --verify wrote an output");
    const auto exe = require(ExecutableUnit::load(compiled.code, cert, compiled.abi, ic.contract.min_align));
    const Library25 lib(dir / (unit + s4::suffix));
    const s4::Kernel kernel{lib, "jot_" + unit, exe};
    check(!std::memcmp(lib.symbol<const void*>(kernel.symbol + "_ir_root"), cert.sha256_ir.data(), 32), unit + " loaded IR root");
    if (gemm) {
        constexpr U sizes[][3]{{0,17,9},{6,0,11},{7,19,0},{1,1,1},{5,13,7},{6,16,32},{7,17,3},
                               {13,29,257},{72,256,256},{73,257,259},{78,272,260},{256,256,256},{512,512,512}};
        for (auto& [m,n,k] : sizes) product(kernel, ir, true, m, n, k, m == 7 && k == 3);
    } else if (!nt) {
        constexpr U sizes[][2]{{0,9},{5,0},{1,1},{3,7},{4,8},{5,17},{13,257},{77,259}};
        for (auto& [m,n] : sizes) product(kernel, ir, false, m, 1, n, n == 17);
    } else {
        const auto arm = require(compile_arm64_unit(ir));
        const auto ac = certified25(arm, ir);
        check(std::ranges::count_if(ac.listing, [](const auto& x) { return x.mnemonic == "dmb ishst"; }) == 1,
              "triad ARM64 dmb ishst");
        triad(kernel, ir);
    }
}
}  // namespace dense

void test_phase_3_1_dense_linalg_streaming(const fs::path& dir) {
    // Reuse the S3 bootstrap and S5 independent verification of the compiler.
    check(file25(dir / s3::compiler) == file25(dir / s4::third) && s2::load(dir / s3::source).count("fn") + 2 <= 2047,
          "3.1 compiler fixed point and function budget");
    for (auto unit : {"triad_nt_f32", "gemv_f32", "gemm_f32"}) dense::target(dir, unit);
}

namespace dense {
// Feed the same bytes to both independent decoders. Include positive controls
// for each encoding and for jumps to (as opposed to past) the fence.
template<class Expect>
void raw(const fs::path& dir, Expect expect) {
    s5::with_certifier(dir, [&](const auto& run, const auto&) {
        const auto both = [&](Bytes code, bool valid, const char* what) {
            code.insert(code.end(), {0xc5,0xf8,0x77,0xc3});
            const auto c = verify_machine_code(code);
            expect(c.verified == valid, (std::string("3.1 Stage 0 ") + what).c_str());
            expect(run({code}) == (valid ? 0u : 8u), (std::string("3.1 Stage 1 ") + what).c_str());
        };
        const Bytes nt{0xc5,0xfc,0x2b,0x01};
        const auto end = [&](Bytes tail, bool ok, const char* what) {
            tail.insert(tail.begin(), nt.begin(), nt.end());
            both(tail, ok, what);
        };
        end({0x0f,0xae,0xf8}, true, "NT store and sfence");
        end({}, false, "missing sfence");
        end({0x0f,0xae,0xf9}, false, "noncanonical sfence");
        end({0x0f,0xae,0xf8,0x90}, false, "NOP after sfence");
        end({0x74,0,0x0f,0xae,0xf8}, true, "branch to sfence");
        end({0x74,3,0x0f,0xae,0xf8}, false, "branch bypasses sfence");
        both({0xc5,0xfc,0x2b,0xc1,0x0f,0xae,0xf8}, false, "NT register operand");
        both({0xc5,0xf8,0x2b,1,0x0f,0xae,0xf8}, false, "NT L=0");
        both({0xc4,0xe1,0xfc,0x2b,1,0x0f,0xae,0xf8}, false, "NT W=1");
        const Bytes good{0xc5,0xfc,0x2b,1,0x0f,0xae,0xf8,0xc5,0xf8,0x77,0xc3};
        expect(run({good,{0xc3}}) == 0, "3.1 NT flag resets for each function");
        expect(run({good,{0xc5,0xfc,0x2b,1,0xc5,0xf8,0x77,0xc3}}) == 8, "3.1 prior helper fence cannot cover another function");
        for (uint8_t op : std::array<uint8_t,2>{0x18,0x19}) {
            both({0xc4,0xe2,0x7d,op,1}, true, op == 0x18 ? "vbroadcastss m32" : "vbroadcastsd m64");
            both({0xc4,0xe2,0xfd,op,1}, false, op == 0x18 ? "vbroadcastss W=1" : "vbroadcastsd W=1");
            expect(run({{0xc4,0xe2,0x79,op,1,0xc5,0xf8,0x77,0xc3}}) == 8,
                   op == 0x18 ? "3.1 Stage 1 vbroadcastss L=0" : "3.1 Stage 1 vbroadcastsd L=0");
        }
    });
}

// Rotate entire vectors at the loop back edge. A simultaneous permutation
// needs a cycle breaker even though no arithmetic instruction needs scratch.
bool rotate(const s4::Probes& p, int count) {
    std::string body, init, result, yield, stores;
    for (int i = 0; i < count; ++i) {
        body += std::format("%v{}:v<8,f32> = load.vec<8>(A, {}, align=4)\n  ", i, i*8);
        if (i) { init += ", "; result += ", "; yield += ", "; }
        init += std::format("%x{} = %v{}", i, i);
        result += std::format("%r{}", i);
        yield += std::format("%x{}", (i+1)%count);
        stores += std::format("store.vec<8>(A, {}, %r{}, align=4)\n  ", i*8, i);
    }
    body += std::format("wave.for %i = 0 to N step 1 iter({}) -> ({}) {{\n    proof.terminates(steps = N)\n"
                        "    wave.yield({})\n  }}\n  {}wave.return_void", init, result, yield, stores);
    return p.live<void (*)(U,float*)>(s4::program("N:u64, A:region_mut<f32, 160>", "void", body),
        [&](auto fn, const Ins& ins) {
            bool ymm5 = false, spill = false;
            for (const auto& x : ins) if (x.vex && x.L) {
                ymm5 |= x.reg == 5;
                spill |= x.mem && x.m.base == 4;
            }
            if (!ymm5 || spill != (count > 15)) return false;
            alignas(32) float a[160];
            for (U n : {0,1,2,17}) {
                for (U i = 0; i < 160; ++i) a[i] = float(i);
                s4::invoke(fn, n, a);
                const U len = U(count)*8;
                for (U i = 0; i < 160; ++i)
                    if (a[i] != float(i < len ? (i+n*8)%len : i)) return false;
            }
            return true;
        });
}

template<class Expect>
void frontends(const fs::path& dir, Expect expect) {
    using s4::change;
    const s4::Probes probe{dir};
    const auto nt = file25(dir / "triad_nt_f32.jots");
    const auto mv = file25(dir / "gemv_f32.jots");
    const auto mm = file25(dir / "gemm_f32.jots");
    const auto reject = [&](const std::string& src, DWORD error, const char* label) {
        const auto ir = parse(src);
        if (error == 5) {
            expect(!verify_ir(ir).ok && !compile_wave_unit(ir), (std::string("3.1 Stage 0 ") + label).c_str());
        } else {
            const auto k = require(compile_unit(ir));
            const auto c = certify_unit(ir, k.code);
            expect(!c.verified && (reports(c, "abi.sfence_missing") || reports(c, "abi.sfence_bypass")),
                   (std::string("3.1 Stage 0 ") + label).c_str());
        }
        expect(probe.reject(src, error), (std::string("3.1 Stage 1 preserves output: ") + label).c_str());
        const auto [rc, msg] = s1::child(dir / s3::compiler, {"s4check.jots","--verify"});
        expect(rc == error && msg == std::format("ERROR {}\n", error) && !fs::exists(dir / "--verify"),
               (std::string("3.1 Stage 1 --verify: ") + label).c_str());
    };
    reject(change(nt, "  req proof.align(A, 32)\n", ""), 5, "missing NT destination proof");
    reject(change(nt, "proof.align(A, 32)", "proof.align(A, 16)"), 5, "weak NT destination proof");
    reject(change(nt, "  fence.store()\n", ""), 8, "missing fence");
    reject(change(nt, "store.masked<8>(A, %n8, %m, %rt)\n  fence.store()",
                      "fence.store()\n  store.masked<8>(A, %n8, %m, %rt)"), 8, "masked store after fence");
    reject(change(nt, "  fence.store()", "  %some:bool = cmp.ne(N, 0)\n  wave.if (%some) {\n    fence.store()\n  }"),
           8, "branch around fence");
    reject(change(mv, "load.vec<8>(A, %i0, align=4)", "load.vec<8>(A, %i0, align=32)"), 5, "mixed aligned and natural loads");
    reject(change(mm, "store.vec<8>(C, %w0, %t00, align=4)", "store.vec<8>(C, %w0, %t00, align=32)"), 5, "overclaimed C alignment");
    expect(s2::diagnostic(parse(change(mv, "proof.align(A, 4)", "proof.align(A, 2)")), "ir.align_insufficient"),
           "3.1 natural f32 accesses still need at least 4 bytes");
    expect(!hybrid_accepts(parse(change(nt, "store.vec_nt<8>(A, %i,", "store.vec_nt<8>(A, %i + 1,"))),
           "3.1 hybrid rejects displaced NT store");
    expect(!hybrid_accepts(parse(change(mv, "gamma_f32(ceil_div(N, 8) + 8)", "gamma_f32(ceil_div(N, 8) + 0)"))),
           "3.1 GEMV reduction exceeds claimed rounding depth");
    expect(!hybrid_accepts(parse(change(mv, "ffma(%v2, %x, %s2)", "ffma(%v1, %x, %s2)"))),
           "3.1 GEMV row substitution");
    expect(!hybrid_accepts(parse(change(mm, "ffma(%a5, %b1, %c51)", "ffma(%a4, %b1, %c51)"))),
           "3.1 GEMM row substitution");
    expect(probe.reject(s4::program("A:region_mut<f32, 8>", "void", "call.direct(stream, A)\n  wave.return_void",
        "strict_ieee", "@fn stream(R:region_mut<f32, 8>) -> void {\n  proof.stack_bound(64)\n"
        "  %x:v<8,f32> = load.vec<8>(R, 0, align=4)\n  store.vec_nt<8>(R, 0, %x)\n  fence.store()\n  wave.return_void\n}\n"), 5),
        "3.1 NT inside helper without parameter proof");
    const auto strong = change(nt, "proof.align(A, 32)", "proof.align(A, 64)");
    s1::put(dir / "strong.jots", strong);
    expect(hybrid_accepts(parse(strong)) && !s1::child(dir / s3::compiler, {"strong.jots","--verify"}).first,
           "3.1 both compilers accept stronger NT alignment");

    // A vmovaps substituted for the shared X load faults at X == 4 mod 32.
    // The IR still declares align=4. Never execute the mutated stream.
    const auto original = parse(mv);
    auto altered = require(compile_unit(original)).code;
    const auto listing = certify_unit(original, altered);
    const auto decoded = require(hv::recover_operands(altered, listing.listing));
    const auto xload = std::ranges::find_if(decoded, [](const auto& x) {
        return x.vex && x.L && x.map == 1 && x.pp == 0 && x.opc == 0x10 && x.mem && x.m.base != 4;
    });
    check(xload != decoded.end(), "GEMV shared X load");
    altered.at(xload->offset + (altered[xload->offset] == 0xc5 ? 2 : 3)) = 0x28;
    expect(!hybrid_accepts(original, altered), "3.1 GEMV align=4 X cannot license vmovaps ymm, [X]");

    // Four accumulators times four unrolled copies exceed the split budget.
    const auto sixteen = change(mv, "unroll(2)", "unroll(4)");
    const auto four = parse(sixteen);
    const auto obj = require(compile_unit(four));
    const auto cert = certify_unit(four, obj.code);
    expect(cert.verified && inner(require(hv::recover_operands(obj.code, cert.listing)), false, false, 4),
           "3.1 Stage 0 retains four sums above the split cap");
    expect(verify_hybrid(four, obj.code, cert).verified,
           "3.1 GEMV unroll(4): unsplit inner loop must consume its four yields before returning to the outer loop");
    expect(probe.live<void (*)(U,U,float*,float*,float*)>(sixteen,
           [](auto, const Ins& ins) { return inner(ins, false, true, 4); }, "jot_gemv_f32"),
           "3.1 Stage 1 retains four sums above the split cap");
    // Exactly twelve sums: one three-row group, then the original cleanup.
    auto twelve = sixteen;
    const auto replace_block = [&](std::string_view first, std::string_view next, std::string_view body) {
        const auto at = twelve.find(first), end = twelve.find(next, at);
        check(at != twelve.npos && end != twelve.npos, "GEMV three-row fixture");
        twelve.replace(at, end-at, body);
    };
    replace_block("  %m4:u64", "    %a0:u64",
        "  %full:bool = cmp.ge(M, 3)\n  %m4:u64 = select.scalar(%full, 3, 0)\n  wave.if (%full) {\n"
        "    %r:u64 = const.u64(0)\n    proof.affine_bounds(%r + 2 < M)\n");
    replace_block("    %a3:u64", "    wave.for %k", "");
    replace_block("      %i3:u64", "      wave.yield", "");
    replace_block("    %j3:u64", "  }\n  wave.for %g", "");
    for (auto part : {", %s3 = %zv", ", %t3", ", %u3"}) twelve = change(twelve, part, "");
    const auto three = parse(twelve);
    const auto tile = require(compile_unit(three));
    const auto tc = certify_unit(three, tile.code);
    expect(tc.verified && inner(require(hv::recover_operands(tile.code, tc.listing)), false, false, 4, 3) &&
           verify_hybrid(three, tile.code, tc).verified, "3.1 Stage 0 and hybrid split at exactly twelve sums");
    expect(probe.live<void (*)(U,U,float*,float*,float*)>(twelve,
           [](auto, const Ins& ins) { return inner(ins, false, true, 4, 3); }, "jot_gemv_f32"),
           "3.1 Stage 1 splits at exactly twelve sums");
    expect(rotate(probe, 15), "3.1 fifteen live YMMs, parallel cycle through ymm4, no spills");
    expect(rotate(probe, 16), "3.1 parallel cycle with register and frame operands");

    // A folded scalar load must not be delayed past an aliasing write.
    const auto splat = [](std::string_view between) {
        return s4::program("A:region_mut<f64, 4>, x:f64", "void",
            std::string("%v:f64 = load.scalar<f64>(A, 0)\n  ") + std::string(between) +
            "%all:v<4,f64> = splat<4,f64>(%v)\n  store.vec<4>(A, 0, %all, align=4)\n  wave.return_void");
    };
    for (bool write : {false,true}) {
        expect(probe.live<void (*)(double*,double)>(splat(write ? "store.scalar(A, 0, x)\n  " : ""),
            [&](auto fn, const Ins& ins) {
                double a[]{1.25,2,3,4};
                s4::invoke(fn, a, -7.0);
                return std::ranges::all_of(a, [](double x) { return x == 1.25; }) &&
                       (write || std::ranges::any_of(ins, [](const auto& x) { return broadcast(x, true); }));
            }), write ? "3.1 broadcast observes pre-store value" : "3.1 vbroadcastsd memory fusion");
    }
}
}  // namespace dense

template<class Expect>
void review_phase_3_1(const fs::path& dir, Expect expect) {
    dense::raw(dir, expect);
    dense::frontends(dir, expect);
}

// 38. Both CSR sources export the same symbol. Run them in turn, unloading
// the first library before replacing it, and keep the kernel for review.
namespace phase32 {
using dense::Buffer;
using s4::U;
using s5::Ins;

void spmv(const s4::Kernel& k, const UnitIR& ir, const std::vector<uint32_t>& lengths) {
    constexpr U cols = 257;
    const U rows = lengths.size();
    Buffer x(cols, true), y(rows, true), out(rows, true);
    std::mt19937 rng(1234);
    x.random(rng);
    const auto original = x.storage;
    y.fill(-11);
    out.fill(-23);
    std::vector<uint32_t> rp{0}, ci;
    std::vector<float> val;
    for (uint32_t len : lengths) {
        for (uint32_t j = 0; j < len; ++j) {
            ci.push_back(j + 1 == len ? uint32_t(cols - 1) : uint32_t(rng() % cols));
            val.push_back(float(int(rng() % 997) - 498) / 127.0f);
        }
        rp.push_back(uint32_t(ci.size()));
    }
    const auto a = require(SealedCsrMatrix::seal(rows, cols, rp.data(), ci.data(), val.data()));
    if (k.stage0.abi() == KernelAbi::SpmvCsrF32) {
        require(ffi_call_spmv_csr_f32(k.stage0, a, x.p, cols, y.p));
    } else {
        // A spill frame selects WaveGeneric. NNZ and NCols are sealed
        // extents, so marshal the same KernelCtx as the leaf CSR gate.
        using s4::ptr_bits;
        check(k.stage0.abi() == generic_abi && a.intact(), "framed CSR ABI and sealed data");
        k.reference({rows, ptr_bits(a.row_ptr()), ptr_bits(a.col_idx()), ptr_bits(a.val()), ptr_bits(x.p), ptr_bits(y.p)});
    }
    k.call<void>(rows, a.row_ptr(), a.col_idx(), a.val(), x.p, out.p);
    check(a.intact() && x.storage == original && y.intact() && out.intact(), "CSR inputs and Y guards");

    const auto arm = require(compile_arm64_unit(ir));
    const auto cert = certified25(arm, ir);
    using A = Arm64Arg;
    const auto result = run_arm64_unit(arm, cert, {A::u64(rows), A::region(arm_bytes(rp.data(), rp.size())),
        A::region(arm_bytes(ci.data(), ci.size())), A::region(arm_bytes(val.data(), val.size())),
        A::region(arm_bytes(x.p, cols)), A::region(Bytes(rows * 4, 0xff), true)});
    if (!result) throw std::runtime_error("ARM64 CSR: " + result.error().message);
    for (U r = 0; r < rows; ++r) {
        double sum = 0, mag = 0;
        for (U j = rp[r]; j < rp[r+1]; ++j) {
            const double term = double(val[j]) * x.p[ci[j]];
            sum += term;
            mag += std::abs(term);
        }
        float neon;
        std::memcpy(&neon, result->regions.at(5).data() + 4*r, 4);
        const double nu = double((lengths[r]+7)/8 + 8) * 0x1p-24;
        const double bound = mag * nu / (1 - nu);
        check(same_f32(y.p[r], out.p[r]) && std::abs(sum - y.p[r]) <= bound && std::abs(sum - neon) <= bound &&
              (lengths[r] || (same_f32(y.p[r], 0) && same_f32(neon, 0))),
              std::format("CSR row {} length {}: Stage 0 {}, Stage 1 {}, ARM64 {}, reference {}", r, lengths[r],
                          y.p[r], out.p[r], neon, sum));
    }
}

enum class Signal { Complex, Impulse, Tone };

void fft(const s4::Kernel& k, const UnitIR& ir, U n, Signal signal, bool absolute = false) {
    const auto where = std::format("FFT N={} signal={}", n, int(signal));
    Buffer re(n,true), im(n,true), tr(n,true), ti(n,true), a(n,true), b(n,true);
    std::vector<double> xr(n), xi(n), cosines(n), sines(n);
    const U tone = n/2 + (n > 2);
    const double amplitude = 1 / std::sqrt(double(n));  // unit energy, like the impulse
    std::mt19937 rng(31415);
    const auto sample = [&] { return float(int(rng()%65537) - 32768) / 32768.0f; };
    double energy = 0;
    for (U j = 0; j < n; ++j) {
        const double phase = -2 * std::numbers::pi * double(j) / double(n);
        cosines[j] = std::cos(phase);
        sines[j] = std::sin(phase);
        float x = sample(), y = sample();
        if (signal == Signal::Impulse) {
            x = j == n-1 ? 1.0f : 0.0f;
            y = 0;
        } else if (signal == Signal::Tone) {
            x = float(amplitude * std::cos(-phase * double(tone)));
            y = float(amplitude * std::sin(-phase * double(tone)));
        }
        xr[j] = re.p[j] = a.p[j] = x;
        xi[j] = im.p[j] = b.p[j] = y;
        energy += double(x)*x + double(y)*y;
    }
    tr.p[0] = 1;
    ti.p[0] = 0;
    for (U h = 1; h < n; h *= 2) for (U j = 0; j < h; ++j) {
        const double t = -std::numbers::pi * double(j) / double(h);
        tr.p[h+j] = float(std::cos(t));
        ti.p[h+j] = float(std::sin(t));
    }
    const auto real_table = tr.storage, imag_table = ti.storage;
    const std::initializer_list<GA> args{GA::u64(n), re.write(), im.write(), tr.read(), ti.read()};
    if (signal == Signal::Complex && (n <= 256 || (absolute && n == 1024))) generic25(ir, k.stage0, args);
    else require(ffi_call_wave_generic(k.stage0, verify_ir(ir).contract, args));
    check(tr.storage == real_table && ti.storage == imag_table, where + " Stage 0 twiddles");
    k.call<void>(n, a.p, b.p, tr.p, ti.p);
    check(re.intact() && im.intact() && a.intact() && b.intact() && tr.storage == real_table &&
          ti.storage == imag_table, where + " guards and read-only tables");
    double total = 0;
    for (U bin = 0; bin < n; ++bin) {
        if (absolute && n > 4096) {
            check(same_f32(re.p[bin], a.p[bin]) && same_f32(im.p[bin], b.p[bin]), where + " bin parity");
            total += double(a.p[bin])*a.p[bin] + double(b.p[bin])*b.p[bin];
            continue;
        }
        double r = 0, i = 0;
        for (U j = 0; j < n; ++j) {
            const U t = (bin*j) % n;
            r += xr[j]*cosines[t] - xi[j]*sines[t];
            i += xr[j]*sines[t] + xi[j]*cosines[t];
        }
        const double err = std::hypot(a.p[bin]-r, b.p[bin]-i);
        // The ideal off-tone bins vanish. Use absolute error there.
        const bool null_bin = signal == Signal::Tone && bin != tone;
        const double limit = 1e-4 * (absolute || null_bin ? 1.0 : std::hypot(r,i));
        if (!(err <= limit && same_f32(re.p[bin], a.p[bin]) && same_f32(im.p[bin], b.p[bin])))
            throw std::runtime_error(std::format("{} bin {}: Stage 0 ({},{}), Stage 1 ({},{}), DFT ({},{})",
                where, bin, re.p[bin], im.p[bin], a.p[bin], b.p[bin], r, i));
        total += double(a.p[bin])*a.p[bin] + double(b.p[bin])*b.p[bin];
    }
    check(std::abs(total - double(n)*energy) <= 1e-5*double(n)*energy, where + " Parseval");
}

void stencil(const s4::Kernel& k, const UnitIR& ir, U h, U w) {
    const auto where = std::format("stencil {}x{}", h, w);
    Buffer in(h*w), ref(h*w), out(h*w);  // all exactly 4 mod 32
    std::mt19937 rng(2026);
    in.random(rng, true);
    if (h*w != 0) in.p[0] = -0.0f;
    // For 3x21 the input ends exactly at a no-access page. The last
    // interior row prefetches the next row beyond the bottom edge.
    Guarded guard(63 * sizeof(float));
    if (h == 3 && w == 21) {
        float* const end = guard.floats(63);
        std::copy_n(in.p, 63, end);
        in.p = end;
    }
    const auto original = arm_bytes(in.p, in.n);
    ref.fill(-111);
    out.fill(-222);
    // Dyadic weights on small integers make every operation exact.
    constexpr float cc = -0.75f, co = 0.125f;
    const std::initializer_list<GA> args{GA::u64(h), GA::u64(w), in.read(), ref.write(), GA::f32(cc), GA::f32(co)};
    if (h <= 19) generic25(ir, k.stage0, args);
    else require(ffi_call_wave_generic(k.stage0, verify_ir(ir).contract, args));
    check(arm_bytes(in.p, in.n) == original, where + " Stage 0 input");
    k.call<void>(h, w, in.p, out.p, cc, co);
    check(arm_bytes(in.p, in.n) == original && ref.intact() && out.intact(), where + " guards and input");
    for (U r = 0; r < h; ++r) for (U c = 0; c < w; ++c) {
        const U i = r*w+c;
        const bool edge = !r || !c || r+1 == h || c+1 == w;
        const float want = edge ? in.p[i] : cc*in.p[i] + co*(in.p[i-w]+in.p[i+w]+in.p[i-1]+in.p[i+1]);
        if (!same_f32(ref.p[i], want) || !same_f32(out.p[i], want))
            throw std::runtime_error(std::format("{} ({},{}): Stage 0 {}, Stage 1 {}, expected {}",
                                                 where, r, c, ref.p[i], out.p[i], want));
    }
}

void inspect(const Ins& ins, const std::string& where, bool stage1, bool csr, bool example, bool transform) {
    unsigned gathers = 0, masks = 0, hints = 0, fmas = 0;
    for (size_t i = 0; i < ins.size(); ++i) {
        const auto& x = ins[i];
        if (x.two_byte && x.op2 == 0x18) {
            check(x.mem && x.digit == 1 && x.m.base >= 0, where + " prefetcht0 memory operand");
            ++hints;
        }
        if (!x.vex || !x.L) continue;
        if (stage1 && transform) check(!x.mem || x.m.base != 4, where + " YMM spill");
        if (x.map != 2) continue;
        if (x.opc == 0xb8 && x.pp == 1 && !x.W) ++fmas;
        if (x.opc != 0x92) continue;
        check(x.pp == 1 && !x.W && x.mem && x.m.vsib && x.m.base >= 0 && x.m.index >= 0 && x.m.scale == 4 &&
              x.reg != x.vvvv && x.reg != x.m.index && x.m.index != x.vvvv, where + " vgatherdps encoding");
        ++gathers;
        if (!stage1) continue;
        check(i >= 2, where + " gather setup");
        const auto& zero = ins[i-1];
        const auto& mask = ins[i-2];
        // VEX.128 vxorps also clears the high half. The copy, in
        // contrast, needs L=1 or the last four tail lanes disappear.
        check(zero.vex && zero.map == 1 && !zero.pp && zero.opc == 0x57 && zero.reg == x.reg &&
              zero.rm == x.reg && zero.vvvv == x.reg, where + " zero gather destination");
        check(mask.vex && mask.map == 1 && mask.L && !mask.mem && mask.reg == x.vvvv, where + " private YMM mask");
        if (mask.opc == 0x76) {
            check(mask.pp == 1 && mask.vvvv == mask.rm, where + " vpcmpeqd all lanes");
        } else {
            check(!mask.pp && mask.opc == 0x28 && mask.rm != mask.reg && i >= 3 &&
                  ins[i-3].vvvv == mask.rm && ins[i-3].reg == x.m.index, where + " 256-bit copy of index load mask");
            ++masks;
        }
    }
    if (csr) {
        check(gathers >= (example ? 2u : 3u) && (!stage1 || masks == 1), where + " full and tail gathers");
        if (!example) check(hints >= 4, where + " unrolled column and value prefetches");
    } else if (transform) {
        check(fmas >= 10, where + " vector radix-4 and radix-2 butterflies");
    } else {
        check(hints >= 2 && fmas >= 2, where + " unrolled stencil prefetch and FMA");
    }
}

void target(const fs::path& dir, const std::string& unit, bool example = false) {
    const auto input = unit + ".jots";
    const auto root = fs::path(__FILE__).parent_path().parent_path();
    const auto src = file25(root / (example ? "examples" : "kernels") / input);
    const auto label = (example ? "examples/" : "kernels/") + input;
    const auto ir = parse(src);
    const auto ic = verify_ir(ir);
    const auto obj = require(compile_unit(ir));
    const auto cert = certify_unit(ir, obj.code);
    check(ic.ok && !ic.contract.granted_caps && ic.contract.lowering == "wave_ssa" && format_jots(ir) == src &&
          cert.verified && certificate_intact(cert) && cert.sha256_ir == merkle_root(ir), label + " pure wave and JOT-CERT/6");
    s1::put(dir / input, src);
    const auto [rc, report] = review_cli_json(dir, L"jot.exe verify --no-cache " + fs::path(input).wstring());
    check(!rc && report.contains("RESULT: VERIFIED") && report.contains("JOT-HYBRID/8 ") && report.contains("(--no-cache)") &&
          report.contains(to_hex(cert.sha256_ir)) && report.contains(to_hex(cert.cert_digest)), label + " uncached Stage 0");
    const bool csr = unit == "spmv_csr_f32", transform = unit == "fft_radix4_f32";
    inspect(require(hv::recover_operands(obj.code, cert.listing)), label + " Stage 0", false, csr, example, transform);
    for (bool win : {true,false}) {
        const auto fmt = win ? "dll" : "elf-so";
        const auto name = unit + (win ? ".dll" : ".so");
        const auto image = s3::build(dir, input, name, fmt);
        check(image == s3::build(dir, input, "third_" + name, fmt, s4::third), label + " " + fmt + " fixed point");
        inspect(s5::instructions(dir, unit, win), label + " " + fmt, true, csr, example, transform);
    }
    const auto verdict = s5::verdict(dir, input);
    for (auto driver : {s3::compiler, s4::third}) s1::run(dir / driver, {input, "--verify"}, 0, verdict);
    check(!fs::exists(dir / "--verify") && verdict.contains("ir_root=" + to_hex(cert.sha256_ir)), label + " JOT-S1-CERT/1");
    const auto exe = require(ExecutableUnit::load(obj.code, cert, obj.abi, ic.contract.min_align));
    const Library25 lib(dir / (unit + s4::suffix));
    const s4::Kernel kernel{lib, "jot_" + unit, exe};
    check(!std::memcmp(lib.symbol<const void*>(kernel.symbol + "_ir_root"), cert.sha256_ir.data(), 32), label + " exported root");
    if (csr) {
        spmv(kernel, ir, {});
        spmv(kernel, ir, {0,0,0});
        spmv(kernel, ir, {0,1,2,3,4,5,6,7,8,16,0,17,65,131,1027,0});
    } else if (transform) {
        for (U n = 1; n <= 4096; n *= 2)
            for (Signal s : {Signal::Complex, Signal::Impulse, Signal::Tone}) fft(kernel, ir, n, s);
    } else {
        constexpr U shapes[][2]{{0,0},{0,17},{17,0},{1,1},{1,17},{17,1},{2,2},{2,9},{3,3},{3,17},{3,21},
                                {19,37},{4,257},{4,258},{4,259},{65,260},{256,256},{512,512}};
        for (const auto& [h,w] : shapes) stencil(kernel, ir, h, w);
    }
}
}  // namespace phase32

void test_phase_3_2_sparse_fft_stencil(const fs::path& dir) {
    // S3 checks both compiler images, S5 reconstructs jotc's self-certificate,
    // and Suite 37 checks the other three kernel DLL/SO pairs in this directory.
    phase32::target(dir, "spmv_csr_f32", true);
    for (auto unit : {"spmv_csr_f32", "fft_radix4_f32", "stencil_heat2d_f32"}) phase32::target(dir, unit);
}

template<class Expect>
void review_phase_3_2(const fs::path& dir, Expect expect) {
    s5::with_certifier(dir, [&](const auto& run, const auto&) {
        // Feed complete instructions to the real tcb_certify, never to the CPU.
        // The suffix satisfies the wide-return rule even for negative cases.
        const auto trial = [&](Bytes body, bool valid, const char* what) {
            body.insert(body.end(), {0xc5,0xf8,0x77,0xc3});
            expect(run({body}) == (valid ? 0u : 8u), what);
        };
        // vgatherdps ymm0, [rcx + ymm2*4], ymm1
        trial({0xc4,0xe2,0x75,0x92,0x04,0x91}, true, "3.2 VSIB control");
        trial({0xc4,0xe2,0x75,0x92,0x04,0xa1}, true, "3.2 VSIB index 4 is ymm4");
        trial({0xc4,0xa2,0x75,0x92,0x04,0x81}, true, "3.2 VEX.X distinguishes ymm8 from ymm0");
        trial({0xc4,0xc2,0x75,0x92,0x44,0x95,0}, true, "3.2 r13 with disp8 zero");
        trial({0xc4,0xe2,0x75,0x92,0x44,0x95,0}, true, "3.2 rbp with disp8 zero");
        trial({0xc4,0xe2,0x7d,0x92,0x04,0x91}, false, "3.2 VSIB dst == mask");
        trial({0xc4,0xe2,0x75,0x92,0x04,0x81}, false, "3.2 VSIB dst == index");
        trial({0xc4,0xe2,0x75,0x92,0x04,0x89}, false, "3.2 VSIB mask == index");
        trial({0xc4,0xe2,0xf5,0x92,0x04,0x91}, false, "3.2 VSIB W=1");
        trial({0xc4,0xe2,0x71,0x92,0x04,0x91}, false, "3.2 VSIB L=0");
        trial({0xc4,0xe2,0x74,0x92,0x04,0x91}, false, "3.2 VSIB pp=0");
        trial({0xc4,0xe2,0x75,0x92,0xc4}, false, "3.2 VSIB mod=3");
        trial({0xc4,0xe2,0x75,0x92,0x01}, false, "3.2 VSIB missing SIB");
        trial({0xc4,0xe2,0x75,0x92,0x04,0x95,0x90,0x90,0x90,0x90}, false, "3.2 VSIB baseless disp32");
        for (unsigned r = 6; r <= 15; ++r) {
            const auto reg = uint8_t((r & 7) << 3);
            const auto prefix = uint8_t(r < 8 ? 0xe2 : 0x62);
            trial({0xc4,prefix,0x75,0x92,uint8_t(reg|4),0x91}, false, std::format("3.2 unsaved gather dst xmm{}", r).c_str());
            trial({0xc4,0xe2,uint8_t(0x7d ^ (r<<3)),0x92,0x04,0x91}, false, std::format("3.2 unsaved gather mask xmm{}", r).c_str());
            trial({0xc4,uint8_t(r < 8 ? 0xe2 : 0xa2),0x75,0x92,0x04,uint8_t(reg|0x81)}, true,
                  std::format("3.2 read-only gather index xmm{}", r).c_str());
        }
        trial({0x0f,0x18,0x09}, true, "3.2 prefetcht0 [rcx]");
        trial({0x0f,0x18,0xc9}, false, "3.2 prefetcht0 register");
        trial({0x0f,0x18,0x0d,0x90,0x90,0x90,0x90}, false, "3.2 RIP-relative prefetcht0");
        for (uint8_t digit : std::array<uint8_t,7>{0,2,3,4,5,6,7})
            trial({0x0f,0x18,uint8_t(1 | (digit<<3))}, false, std::format("3.2 unsupported prefetch /{}", digit).c_str());
    });

    using s4::change;
    const s4::Probes p{dir};
    const auto csr = file25(dir / "spmv_csr_f32.jots");
    const auto fft = file25(dir / "fft_radix4_f32.jots");
    const auto grid = file25(dir / "stencil_heat2d_f32.jots");
    for (auto bad : {"hint.prefetch_t0(NRows, %k + 32)", "hint.prefetch_t0(val)", "hint.prefetch_t0(val, %k, %k)"}) {
        const auto src = change(csr, "hint.prefetch_t0(val, %k + 32)", bad);
        expect(!compile_unit(parse(src)), std::format("3.2 Stage 0 rejects {}", bad).c_str());
        expect(p.reject(src, 5), std::format("3.2 Stage 1 rejects {}", bad).c_str());
    }
    expect(p.reject(change(csr, "  req proof.sealed(col_idx)\n", ""), 5), "3.2 unsealed indices");
    expect(p.reject(change(csr, "region<index<X>", "region_mut<index<X>"), 5), "3.2 writable indices");
    expect(p.reject(change(csr, "gather<8>(X, %ci, %all)", "gather<8>(val, %ci, %all)"), 5), "3.2 wrong gather domain");
    expect(p.reject(change(csr, "gather<8>(X, %ci, %all)", "gather<8>(X, %io, %all)"), 5), "3.2 unsealed iota index");
    expect(p.reject(change(csr, "gather<8>(X, %ct, %m)", "gather<8>(X, %ct, %all)"), 5), "3.2 gather widens index mask");
    s1::put(dir / "mutable_x.jots", change(csr, "X:region<f32", "X:region_mut<f32"));
    expect(!s1::child(dir / s3::compiler, {"mutable_x.jots", "--verify"}).first, "3.2 mutable f32 gather source");
    expect(p.live<void (*)(uint64_t,float*)>(s4::program("N:u64, A:region_mut<f32, 8>", "void",
        "hint.prefetch_t0(A, N)\n  wave.return_void"), [](auto fn, const auto& ins) {
            Guarded g(32);
            float* const a = g.floats(8);
            std::iota(a, a+8, 1.0f);
            for (uint64_t i : {0,7,8,32,511}) s4::invoke(fn, i, a);
            for (int i = 0; i < 8; ++i) if (a[i] != float(i+1)) return false;
            return std::ranges::any_of(ins, [](const auto& x) {
                return x.two_byte && x.op2 == 0x18 && x.digit == 1 && x.mem && x.m.scale == 4 && x.m.index >= 0;
            });
        }), "3.2 prefetcht0 at, before and beyond the guard page boundary");

    // Require a hybrid diagnostic on the newly compiled mutant. A stale
    // machine-code hash or a front-end parse error cannot satisfy this test.
    const auto rejects = [&](const std::string& src, std::string_view reason) {
        const auto ir = parse(src);
        const auto obj = require(compile_unit(ir));
        const auto cert = certify_unit(ir, obj.code);
        check(cert.verified, "3.2 mutant must reach hybrid verification");
        const auto report = verify_tier1_algebra(ir, obj.code, cert);
        return !report.pass && std::ranges::any_of(report.diagnostics,
            [&](const auto& d) { return d.code == reason; });
    };
    constexpr auto oracle = "tier1.p32_contract_oracle";
    expect(rejects(change(fft, "fsub(%b1i, %sr)", "fadd(%b1i, %sr)"), oracle), "3.2 radix-4 butterfly sign");
    expect(rejects(change(fft, "fsub(%e0r, %rr)", "fadd(%e0r, %rr)"), oracle), "3.2 trailing radix-2 sign");
    expect(rejects(change(fft, "  req proof.size(N <= 1048576)\n", ""), "tier1.p32_contract"), "3.2 FFT missing size bound");
    expect(rejects(change(fft, "N <= 1048576", "N <= 4194304"), "tier1.p32_budget"), "3.2 FFT size exceeds inner loop budget");
    expect(rejects(change(fft, "max_steps = 65536", "max_steps = 32767"), "tier1.p32_budget"), "3.2 FFT one step short at cap");
    expect(rejects(change(grid, "%p1 + 2, align=4", "%p1 + 1, align=4"), oracle), "3.2 east neighbor replaced by center");
    expect(rejects(change(grid, "%q2 + 1, %m", "%n2 + 1, %m"), oracle), "3.2 masked south replaced by north");
    expect(rejects(change(grid, "      store.scalar(U_out, %s1, %sl)\n", ""), oracle), "3.2 missing left boundary");
    expect(rejects(change(grid, "bit.shl(%b, 8)", "bit.shl(%b, 7)"), oracle), "3.2 overlapping horizontal strips");
}

// 39. AI inference. Compare the two native ABIs bit for bit. On representative
// shapes generic25 also certifies and emulates the NEON code, checking every
// region and the AAPCS64 nonvolatile registers against the Stage 0 call.
namespace phase33 {
using dense::Buffer;
using s4::U;
using s5::Ins;

struct Case {
    const s4::Kernel& k;
    const UnitIR& ir;
    std::string where;
    Buffer ref, out;

    Case(const s4::Kernel& kernel, const UnitIR& unit, std::string dims, U size)
        : k(kernel), ir(unit), where(kernel.symbol + " " + dims), ref(size), out(size) {
        ref.fill(-111);
        out.fill(-222);
    }
    void run(std::initializer_list<GA> args, bool arm) const {
        if (arm) generic25(ir, k.stage0, args);
        else require(ffi_call_wave_generic(k.stage0, verify_ir(ir).contract, args));
    }
    void parity() const {
        check(ref.intact() && out.intact(), where + " output red zones");
        for (U i = 0; i < ref.n; ++i)
            if (!same_f32(ref.p[i], out.p[i]))
                throw std::runtime_error(std::format("{} [{}] Stage 0 {} Stage 1 {}", where, i, ref.p[i], out.p[i]));
    }
    void compare(U i, double want, double tolerance) const {
        if (!(std::abs(ref.p[i] - want) <= tolerance))
            throw std::runtime_error(std::format("{} [{}] got {}, expected {} within {}", where, i, ref.p[i], want, tolerance));
    }
};

void quantized(const s4::Kernel& k, const UnitIR& ir, bool matrix, U m, U n, U nb, int extreme = 0) {
    Case c(k, ir, std::format("{}x{} NB={} extreme={}", m, n, nb, extreme), m*n);
    const U width = nb * 32;
    // Offset the two signed-byte inputs independently. Keep non-null pointers
    // even for zero extents and make any use of padding visible in the result.
    std::vector<int8_t> a(m*width + 17, 43), b(n*width + 19, 71);
    int8_t* const x = a.data() + 1;
    int8_t* const y = b.data() + 3;
    Buffer s(matrix ? m+n : m*nb), t(matrix ? 0 : nb);
    std::mt19937 g(3301);
    for (U i = 0; i < m*width; ++i) x[i] = int8_t(extreme ? -128 : int(g()%256)-128);
    for (U i = 0; i < n*width; ++i) y[i] = int8_t(extreme ? extreme : int(g()%256)-128);
    for (auto* z : {&s, &t})
        for (U i = 0; i < z->n; ++i) z->p[i] = extreme ? 1.0f : float(1 + g()%997) / 65521.0f;
    const auto orig_a = a, orig_b = b;
    const auto scales = s.storage, blocks = t.storage;
    const auto ra = GA::region(x, m*width), rb = GA::region(y, n*width);
    if (matrix) {
        c.run({GA::u64(m), GA::u64(n), GA::u64(nb), ra, rb, s.read(), c.ref.write()}, m <= 7 && nb <= 17);
        k.call<void>(m, n, nb, x, y, s.p, c.out.p);
    } else {
        c.run({GA::u64(m), GA::u64(nb), ra, s.read(), rb, t.read(), c.ref.write()}, m <= 5);
        k.call<void>(m, nb, x, s.p, y, t.p, c.out.p);
    }
    c.parity();
    check(a == orig_a && b == orig_b && scales == s.storage && blocks == t.storage, c.where + " read-only inputs");
    for (U r = 0; r < m; ++r) for (U j = 0; j < n; ++j) {
        int64_t total = 0;
        double sum = 0;
        for (U h = 0; h < nb; ++h) {
            int dot = 0;
            for (U i = 32*h; i < 32*(h+1); ++i) dot += int(x[r*width+i]) * int(y[j*width+i]);
            total += dot;
            if (!matrix) sum += double(s.p[r*nb+h]) * t.p[h] * dot;
        }
        if (matrix) {
            // The GEMM contract rounds the scale product and the integer
            // conversion separately before the final f32 multiplication.
            const float scale = float(double(s.p[r]) * s.p[m+j]);
            c.compare(r*n+j, float(double(scale) * float(total)), 0);
        } else c.compare(r, sum, extreme ? 0 : 1e-5);
    }
}

void rms(const s4::Kernel& k, const UnitIR& ir, U rows, U d, float eps) {
    Case c(k, ir, std::format("{}x{} eps={}", rows, d, eps), rows*d);
    Buffer x(rows*d), w(d);  // X, W and both outputs are 4 mod 32
    std::mt19937 g(3302);
    w.random(g);
    for (U i = 0; i < x.n; ++i)
        x.p[i] = i < d ? 0.f : float(int(g()%2049)-1024) * (i < 2*d ? 0x1p-19f : 0x1p-10f);
    const auto input = x.storage, weights = w.storage;
    c.run({GA::u64(rows), GA::u64(d), x.read(), w.read(), c.ref.write(), GA::f32(eps)}, d <= 128);
    k.call<void>(rows, d, x.p, w.p, c.out.p, eps);
    c.parity();
    check(input == x.storage && weights == w.storage, c.where + " read-only inputs");
    for (U r = 0; d && r < rows; ++r) {
        const auto p = x.p + r*d;
        const double squares = std::inner_product(p, p+d, p, 0., std::plus<>(), std::multiplies<double>());
        const double inv = 1 / std::sqrt(squares / double(d) + eps);
        for (U i = 0; i < d; ++i) {
            const double want = p[i] * inv * w.p[i];
            c.compare(r*d+i, want, 1e-5 * std::abs(want));
        }
    }
}

// Two-pass binary64 reference, independent of the online attention recurrence.
void probabilities(std::vector<double>& row) {
    if (row.empty()) return;
    const double hi = *std::ranges::max_element(row);
    double sum = 0;
    for (double& v : row) sum += (v = std::exp(v-hi));
    for (double& v : row) v /= sum;
}

void softmax(const s4::Kernel& k, const UnitIR& ir, U rows, U d) {
    Buffer x(rows*d);
    std::vector<float> baseline(x.n);
    for (int shift : {0, 1000, -1000}) {
        Case c(k, ir, std::format("{}x{} shift={}", rows, d, shift), x.n);
        // A constant row and an exactly shift-invariant dyadic grid.
        std::mt19937 g(3303);
        for (U i = 0; i < x.n; ++i) x.p[i] = float(shift) + (i < d ? 1.f : float(int(g()%513)-256)/32);
        const auto input = x.storage;
        c.run({GA::u64(rows), GA::u64(d), x.read(), c.ref.write()}, d <= 257);
        k.call<void>(rows, d, x.p, c.out.p);
        c.parity();
        check(input == x.storage, c.where + " read-only logits");
        for (U r = 0; d && r < rows; ++r) {
            std::vector<double> row(x.p+r*d, x.p+(r+1)*d);
            probabilities(row);
            double mass = 0;
            for (U j = 0; j < d; ++j) {
                const U i = r*d+j;
                const float p = c.ref.p[i];
                c.compare(i, r ? row[j] : 1.0/double(d), 1e-5);
                if (!shift) baseline[i] = p;
                if (p < 0 || p > 1 || !same_f32(p, baseline[i]))
                    throw std::runtime_error(std::format("{} [{}] probability {} vs unshifted {}", c.where, i, p, baseline[i]));
                mass += p;
            }
            check(std::abs(mass-1) <= 1e-5, std::format("{} row {} sum {}", c.where, r, mass));
        }
    }
}

void attention(const s4::Kernel& k, const UnitIR& ir, U nq, U nk, U d, bool large = false, bool emulate = true) {
    Case c(k, ir, std::format("{}x{}x{} large={}", nq, nk, d, large), nq*d);
    Buffer q(nq*d), keys(nk*d), v(nk*d);
    std::mt19937 g(3304);
    for (auto* x : {&q, &keys, &v})
        for (U i = 0; i < x->n; ++i) x->p[i] = float(int(g()%2049)-1024)/1024;
    if (large) {
        // Successively higher block maxima, then a new maximum in the tail.
        // The second query reverses the order, retaining the first block.
        for (U i = 0; i < nq; ++i) std::fill_n(q.p+i*d, d, i%2 ? -16.f : 16.f);
        for (U j = 0; j < nk; ++j) std::fill_n(keys.p+j*d, d, 16.f + float(j)/64);
    }
    const auto queries = q.storage, saved = keys.storage, values = v.storage;
    c.run({GA::u64(nq), GA::u64(nk), GA::u64(d), q.read(), keys.read(), v.read(), c.ref.write()}, emulate && nk <= 17);
    k.call<void>(nq, nk, d, q.p, keys.p, v.p, c.out.p);
    c.parity();
    check(queries == q.storage && saved == keys.storage && values == v.storage, c.where + " read-only Q/K/V");
    for (U i = 0; d && i < nq; ++i) {
        std::vector<double> scores(nk);
        for (U j = 0; j < nk; ++j) {
            double dot = 0;
            for (U h = 0; h < d; ++h) dot += double(q.p[i*d+h]) * keys.p[j*d+h];
            scores[j] = dot / std::sqrt(double(d));
        }
        probabilities(scores);
        for (U h = 0; h < d; ++h) {
            double want = 0;
            for (U j = 0; j < nk; ++j) want += scores[j] * v.p[j*d+h];
            c.compare(i*d+h, want, nk ? 1e-4 : 0);
        }
    }
}

bool opcode(const hv::XInst& x, int map, int pp, int op, bool wide = true) {
    return x.vex && x.map == map && x.pp == pp && x.opc == op && x.L == wide;
}

void integer_loops(const Ins& ins, const std::string& where) {
    // Find every innermost back edge carrying a dot product, including
    // both remainders. Count all static dots so a skipped loop cannot pass.
    size_t covered = 0, total = 0, tile = 0;
    for (const auto& back : ins) {
        if (opcode(back, 1, 1, 0xf5)) ++total;
        if (back.target < 0 || size_t(back.target) >= back.offset) continue;
        const auto inside = [&](const auto& x) { return x.offset >= size_t(back.target) && x.offset < back.offset; };
        if (std::ranges::any_of(ins, [&](const auto& x) {
                return inside(x) && x.target >= back.target && size_t(x.target) < x.offset;
            })) continue;
        size_t dots = 0, adds = 0;
        std::string unexpected;
        for (const auto& x : ins) {
            if (!inside(x) || !x.vex) continue;
            if (opcode(x, 1, 1, 0xf5)) ++dots;
            else if (opcode(x, 1, 1, 0xfe)) ++adds;
            else if (!opcode(x, 2, 1, 0x20) && !opcode(x, 1, 0, 0x28) && !opcode(x, 1, 1, 0x6f))
                unexpected = std::format("{} at {:#x}", x.mnemonic, x.offset);
        }
        if (!dots) continue;
        check(unexpected.empty() && adds >= dots, where + " integer-only K loop " + unexpected);
        tile = std::max(tile, dots);
        covered += dots;
    }
    check(tile >= 8 && covered == total, where + " 4x2 tile and every dot in a checked K loop");
}

void inspect(const Ins& ins, const std::string& unit, const std::string& format) {
    const auto where = unit + " " + format;
    const auto has = [&](int map, int pp, int op, bool wide = true) {
        return std::ranges::any_of(ins, [&](const auto& x) { return opcode(x, map, pp, op, wide); });
    };
    if (unit.starts_with("q8_")) {
        check(std::ranges::count_if(ins, [](const auto& x) { return opcode(x, 2, 1, 0x20) && x.mem; }) >= 2 &&
              has(1,1,0xf5) && has(1,1,0xfe) && !has(2,1,0x04), where + " exact signed byte products and vpaddd");
        check((has(3,1,0x39) || has(3,1,0x19)) && has(1,1,0x70,false) && has(1,1,0xfe,false) &&
              has(1,1,0x7e,false), where + " integer horizontal sum");
        if (unit == "q8_gemm_f32") integer_loops(ins, where);
        else check(std::ranges::any_of(ins, [](const auto& x) {
            return x.two_byte && x.op2 == 0x18 && x.digit == 1 && x.mem;
        }), where + " block prefetch");
    } else if (unit == "rmsnorm_f32") {
        check(has(2,1,0xb8) && has(1,0,0x59) && has(2,1,0x2c) && has(2,1,0x2e), where + " FMA and masked tails");
    } else {
        check(has(1,2,0x5b) && has(1,1,0xfe) && has(1,0,0x59) &&
              std::ranges::any_of(ins, [](const auto& x) {
                  return opcode(x, 1, 1, 0x72) && x.digit == 6 && !x.mem && x.imm == 23;
              }), where + " fexp.fast conversion, shift by 23, bias and scaling");
        if (unit == "softmax_f32")
            check(has(3,1,0x19) && has(1,0,0x5f) && has(1,0,0x5f,false) && has(1,0,0xc6,false) && has(1,2,0x5f,false),
                  where + " vector and horizontal maxima");
        else check(has(1,2,0x5f,false) && has(2,1,0xb8), where + " online scalar maximum and vector FMA");
    }
}

void target(const fs::path& dir, const std::string& unit) {
    const auto input = unit + ".jots";
    const auto src = file25(fs::path(__FILE__).parent_path().parent_path() / "kernels" / input);
    const auto ir = parse(src);
    const auto ic = verify_ir(ir);
    const auto obj = require(compile_unit(ir));
    const auto cert = certify_unit(ir, obj.code);
    check(ic.ok && !ic.contract.granted_caps && ic.contract.lowering == "wave_ssa" && format_jots(ir) == src &&
          obj.abi == generic_abi && cert.verified && certificate_intact(cert) && cert.sha256_ir == merkle_root(ir),
          unit + " pure canonical wave and JOT-CERT/6");
    s1::put(dir / input, src);
    const auto [rc, report] = review_cli_json(dir, L"jot.exe verify --no-cache " + fs::path(input).wstring());
    check(!rc && report.contains("RESULT: VERIFIED") && report.contains("JOT-HYBRID/8 ") && report.contains("(--no-cache)") &&
          report.contains(to_hex(cert.sha256_ir)) && report.contains(to_hex(cert.cert_digest)), unit + " uncached Stage 0");
    inspect(require(hv::recover_operands(obj.code, cert.listing)), unit, "Stage 0");
    for (bool win : {true,false}) {
        const auto fmt = win ? "dll" : "elf-so";
        const auto name = unit + (win ? ".dll" : ".so");
        const auto image = s3::build(dir, input, name, fmt);
        check(image == s3::build(dir, input, "third_" + name, fmt, s4::third), name + " fixed point");
        inspect(s5::instructions(dir, unit, win), unit, fmt);
    }
    const auto verdict = s5::verdict(dir, input);
    for (auto driver : {s3::compiler, s4::third}) s1::run(dir / driver, {input, "--verify"}, 0, verdict);
    check(!fs::exists(dir / "--verify") && verdict.contains("ir_root=" + to_hex(cert.sha256_ir)), unit + " JOT-S1-CERT/1");
    const auto exe = require(ExecutableUnit::load(obj.code, cert, obj.abi, ic.contract.min_align));
    const Library25 lib(dir / (unit + s4::suffix));
    const s4::Kernel k{lib, "jot_" + unit, exe};
    check(!std::memcmp(lib.symbol<const void*>(k.symbol + "_ir_root"), cert.sha256_ir.data(), 32), unit + " exported root");
    if (unit == "q8_gemv_f32") {
        constexpr U shapes[][2]{{0,3},{5,0},{1,1},{3,5},{4,2},{5,7},{17,17}};
        for (const auto& [m,nb] : shapes) quantized(k, ir, false, m, 1, nb);
        for (int e : {-128,127}) quantized(k, ir, false, 5, 1, 3, e);
    } else if (unit == "q8_gemm_f32") {
        constexpr U shapes[][3]{{0,5,2},{7,0,3},{5,3,0},{1,1,1},{3,5,2},{4,2,4},{7,9,17},{32,32,32}};
        for (const auto& [m,n,nb] : shapes) quantized(k, ir, true, m, n, nb);
        for (int e : {-128,127}) quantized(k, ir, true, 5, 3, 2, e);
        quantized(k, ir, true, 1, 1, 4095, -128);
    } else if (unit == "rmsnorm_f32") {
        rms(k, ir, 0, 9, 1e-5f);
        for (U d : {0,1,7,8,9,33,128,1025,4096})
            for (float eps : {1e-5f,1e-6f}) rms(k, ir, 3, d, eps);
    } else if (unit == "softmax_f32") {
        softmax(k, ir, 0, 9);
        for (U d : {0,1,7,8,9,33,257,1024,4096,32000}) softmax(k, ir, 3, d);
    } else {
        constexpr U shapes[][3]{{0,3,7},{3,0,9},{3,5,0},{1,1,1},{2,5,7},{2,7,9},{3,8,16},{5,17,33},
                                {16,65,64},{8,33,128},{2,129,64},{1,256,16},{1,512,7}};
        for (const auto& [q,n,d] : shapes) attention(k, ir, q, n, d);
        attention(k, ir, 2, 17, 64, true);
    }
}

// Exercise the primitive outside softmax. Its positive half and clamp
// endpoints are otherwise invisible after subtracting the row maximum.
void exponential(const fs::path& dir) {
    const auto src = R"(@unit exp_probe
@cap.grant(none)
@axiom spec(N:u64, X:region<f32, N>, Y:region_mut<f32, N>) -> void {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: X -> Y, oracle: spec(0,X,Y) == Y)
  req region.disjoint(X, Y)
  req proof.align(X, 4)
  req proof.align(Y, 4)
  ensures writes(Y)
}
@topology topo(N, X, Y) {
  tier.residency(X, l1_stream)
  tier.residency(Y, l1_stream)
}
@wave pipe<W=8>(N, X, Y) verifies_algebraic(spec) {
  %end:u64 = idx.align_down(N, 8)
  wave.for %i = 0 to %end step 8 {
    proof.terminates(steps = N / 8)
    proof.affine_bounds(%i + 7 < N)
    %x:v<8,f32> = load.vec<8>(X, %i, align=4)
    %e:v<8,f32> = fexp.fast(%x)
    store.vec<8>(Y, %i, %e, align=4)
  }
  wave.return_void
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=8>) verifies_hybrid(spec) {
  abi.reg_graph in(N=>rcx, X=>rdx, Y=>r8, ctx=>r9) out(none) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rbp, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)";
    const auto ir = parse(src);
    const auto obj = require(compile_unit(ir));
    const auto cert = certify_unit(ir, obj.code);
    check(cert.verified && obj.abi == generic_abi, "fexp.fast probe certificate");
    const auto exe = require(ExecutableUnit::load(obj.code, cert, obj.abi, verify_ir(ir).contract.min_align));
    s1::put(dir / "exp_probe.jots", src);
    const auto name = std::string("exp_probe") + s4::suffix;
    s3::build(dir, "exp_probe.jots", name, s4::format);
    const Library25 lib(dir / name);
    const s4::Kernel k{lib, "jot_exp_probe", exe};
    // Chunk the full grid so every ARM64 invocation stays below the step budget.
    constexpr U n = 8192;
    Buffer x(n);
    Case c(k, ir, "1/1024 grid", n);
    const auto run = [&] {
        c.run({GA::u64(n), x.read(), c.ref.write()}, true);
        k.call<void>(n, x.p, c.out.p);
        c.parity();
    };
    for (int base = -80; base < 80; base += 8) {
        for (U i = 0; i < n; ++i) x.p[i] = float(base) + float(i)/1024;
        run();
        for (U i = 0; i < n; ++i) {
            const double e = std::exp(double(x.p[i]));
            c.compare(i, e, 2e-6 * e);
        }
    }
    const float limits[]{-1000, -87.33654f, -80, 0, 1, 80, 88.72284f, 1000};
    std::ranges::copy(limits, x.p);
    run();
    const auto p = c.ref.p;
    check(p[0] >= 0 && p[0] <= 1.2e-38f && same_f32(p[0], p[1]) && p[3] == 1.f &&
          p[7] > p[5] && std::isfinite(p[7]) && same_f32(p[6], p[7]), "fexp.fast finite endpoint clamps");
    const double hi = std::exp(80.);
    c.compare(5, hi, 2e-6 * hi);
}
}  // namespace phase33

void test_phase_3_3_ai_inference_kernels(const fs::path& dir) {
    // S3 and S5 verify jotc itself and reconstruct its certificate, including
    // depth and stack. Suites 37 and 38 build the other six DLL and SO pairs.
    for (auto unit : {"q8_gemv_f32", "q8_gemm_f32", "rmsnorm_f32", "softmax_f32", "flash_attn_tile_f32"})
        phase33::target(dir, unit);
    phase33::exponential(dir);
}

template<class Expect>
void review_phase_3_3(const fs::path& dir, Expect expect) {
    s5::with_certifier(dir, [&](const auto& run, const auto&) {
        // These byte strings are only decoded. Pair each malformed encoding
        // with a live control and check both independent instruction tables.
        const auto trial = [&](Bytes body, bool valid, const char* what) {
            body.insert(body.end(), {0xc5,0xf8,0x77,0xc3});
            expect(verify_machine_code(body).verified == valid, std::format("3.3 Stage 0 {}", what).c_str());
            expect(run({body}) == (valid ? 0u : 8u), std::format("3.3 Stage 1 {}", what).c_str());
        };
        trial({0xc4,0xe2,0x7d,0x20,0x01}, true, "vpmovsxbw ymm0,[rcx]");
        trial({0xc4,0xe2,0x79,0x20,0x01}, false, "vpmovsxbw L=0");
        trial({0xc4,0xe2,0x7c,0x20,0x01}, false, "vpmovsxbw pp=0");
        trial({0xc4,0xe2,0x75,0x20,0x01}, false, "vpmovsxbw reserved vvvv");
        trial({0xc5,0xf5,0xf5,0xc2}, true, "vpmaddwd ymm0,ymm1,ymm2");
        trial({0xc5,0xf1,0xf5,0xc2}, false, "vpmaddwd L=0");
        trial({0xc5,0xf4,0xf5,0xc2}, false, "vpmaddwd pp=0");
        trial({0xc5,0xf5,0xfe,0xc2}, true, "vpaddd ymm0,ymm1,ymm2");
        trial({0xc5,0xf4,0xfe,0xc2}, false, "vpaddd pp=0");
        trial({0xc5,0xfe,0x5b,0xc1}, true, "vcvttps2dq F3");
        trial({0xc5,0xff,0x5b,0xc1}, false, "vcvttps2dq invalid F2");
        trial({0xc5,0xf6,0x5b,0xc1}, false, "vcvttps2dq reserved vvvv");
        trial({0xc5,0xfd,0x72,0xf1,23}, true, "vpslld /6");
        trial({0xc5,0xfd,0x72,0xc1,23}, false, "vpslld reserved /0");
        trial({0xc5,0xfd,0x72,0x31,23}, false, "vpslld memory operand");
        // vvvv names the destination of the immediate shift, unlike the
        // other four. Unsaved Win64 destinations must fail self-certification.
        expect(run({{0xc5,0xcd,0x72,0xf1,23,0xc5,0xf8,0x77,0xc3}}) == 8, "3.3 vpslld unsaved ymm6");
        expect(run({{0xc5,0xfa,0x5b,0xc1,0xc3}}) == 8, "3.3 S1 vcvttps2dq L=0 outside vocabulary");
        expect(run({{0xc5,0xfd,0x72,0xd1,23,0xc5,0xf8,0x77,0xc3}}) == 8, "3.3 S1 vpsrld /2 outside vocabulary");
    });

    using s4::change;
    const s4::Probes probes{dir};
    const auto mv = file25(dir / "q8_gemv_f32.jots"), mm = file25(dir / "q8_gemm_f32.jots");
    const auto rms = file25(dir / "rmsnorm_f32.jots"), soft = file25(dir / "softmax_f32.jots");
    const auto flash = file25(dir / "flash_attn_tile_f32.jots");
    const auto invalid = [&](const std::string& src, const char* before, const char* after) {
        const auto changed = change(src, before, after);
        expect(!compile_unit(parse(changed)), std::format("3.3 Stage 0 rejects {}", after).c_str());
        expect(probes.reject(changed, 5), std::format("3.3 Stage 1 rejects {}", after).c_str());
    };
    constexpr auto dot = "idot.i8x16(W_q, %w0, X_q, %x)";
    for (auto bad : {"idot.i8x16(W_s, %w0, X_q, %x)", "idot.i8x16(W_q, %w0, X_s, %x)",
                     "idot.i8x16(W_q, %xs, X_q, %x)", "idot.i8x16(W_q, %w0, X_q, %xs)"})
        invalid(mv, dot, bad);
    invalid(mv, "%l0:v<8,i32> = idot", "%l0:v<8,f32> = idot");
    invalid(soft, "reduce.max(%c4)", "reduce.max(%io)");
    invalid(soft, "reduce.max(%c4)", "reduce.max(%z)");
    invalid(soft, "fexp.fast(%dh)", "fexp.fast(%io)");
    invalid(soft, "fexp.fast(%dh)", "fexp.fast(%m)");
    invalid(flash, "fexp.fast(%gb)", "fexp.fast(%di)");
    invalid(mm, "reduce.add(%rm00)", "reduce.max(%rm00)");

    // Both 16-byte windows end exactly at no-access pages. Cover all 65536
    // signed byte pairs, a mutable source, unequal indices and a nonzero splat.
    expect(probes.live<void (*)(int8_t*,int8_t*,int32_t*)>(s4::program(
        "A:region_mut<i8, 17>, B:region<i8, 19>, Y:region_mut<i32, 8>", "void",
        R"(%d:v<8,i32> = idot.i8x16(A, 1, B, 3)
  %v:v<8,i32> = splat<8,i32>(7)
  %p:v<8,i32> = iadd(%v, %d)
  %s:i32 = reduce.add(%p)
  store.scalar(Y, 0, %s)
  wave.return_void)"), [](auto fn, const auto&) {
            Guarded ga(17), gb(19);
            auto* a = ga.tail<int8_t>(17);
            auto* b = gb.tail<int8_t>(19);
            std::fill_n(a, 17, int8_t(41));
            std::fill_n(b, 19, int8_t(73));
            for (int x = -128; x < 128; ++x) for (int y = -128; y < 128; y += 16) {
                std::fill_n(a+1, 16, int8_t(x));
                int32_t result[8]{};
                int want = 8*7;
                for (int i = 0; i < 16; ++i) {
                    b[3+i] = int8_t(y+i);
                    want += x*(y+i);
                }
                s4::invoke(fn, a, b, result);
                if (result[0] != want) return false;
            }
            return true;
        }), "3.3 signed byte domain, guarded loads and nonzero i32 splat");

    // Each mutant must compile and get a fresh machine certificate. Only
    // rejection by the corresponding hybrid tier counts as a success.
    const auto rejects = [](const std::string& src, std::string_view reason = "tier1.p33_contract_oracle") {
        const auto ir = parse(src);
        const auto obj = require(compile_unit(ir));
        const auto cert = certify_unit(ir, obj.code);
        check(cert.verified, "3.3 mutant must reach hybrid verification");
        const auto report = verify_tier1_algebra(ir, obj.code, cert);
        return !report.pass && std::ranges::any_of(report.diagnostics, [&](const auto& d) { return d.code == reason; });
    };
    expect(rejects(change(mv, "ffma(%c0, %f0, %s0)", "ffma(%v0, %f0, %s0)")), "3.3 GEMV omitted activation scale");
    expect(rejects(change(mv, "iadd(%le, %he)", "iadd(%le, %le)")), "3.3 GEMV repeated low half in tail");
    expect(rejects(change(mm, "fmul(%em00, %fm00)", "fmul(%um0, %fm00)")), "3.3 GEMM omitted weight scale");
    expect(rejects(change(mm, "NB <= 4095", "NB <= 4096"), "tier1.p33_contract"), "3.3 GEMM possible i32 overflow");
    expect(rejects(change(mm, "  req proof.size(NB <= 4095)\n", ""), "tier1.p33_contract"), "3.3 GEMM unbounded K");
    expect(rejects(change(rms, "fadd(%ms, eps)", "fadd(%ms, %z)")), "3.3 RMSNorm omitted epsilon");
    expect(rejects(change(rms, "reduce.add(%s2)", "reduce.max(%s2)")), "3.3 RMSNorm wrong reduction");
    expect(rejects(change(soft, "fsub(%xh, %mv)", "fsub(%mv, %xh)")), "3.3 softmax reversed exponent");
    expect(rejects(change(soft, "fsub(%xt, %mv)", "fsub(%xt, %zv)")), "3.3 softmax unshifted tail");
    expect(rejects(change(flash, "fdiv(%one, %dr)", "fdiv(%one, %df)")), "3.3 attention divided by D");
    expect(rejects(change(flash, "fsub(%mb, %nb3)", "fsub(%nb3, %mb)")), "3.3 attention reversed block rescaling");
    expect(rejects(change(flash, "fmul(%es, %fs)", "fmul(%es, %one)")), "3.3 attention stale tail denominator");

    for (const auto& src : {&mv, &mm, &rms, &soft, &flash}) {
        const auto ir = parse(*src);
        const auto unit = verify_ir(ir).contract.unit;
        const auto obj = require(compile_unit(ir));
        const auto cert = certify_unit(ir, obj.code);
        const auto spills = [&](const s5::Ins& ins, const char* stage) {
            const auto count = std::ranges::count_if(ins, [](const auto& x) {
                return x.vex && x.L && x.mem && x.m.base == 4;
            });
            expect(count == 0, std::format("3.3 {} {} expected zero YMM stack accesses, found {}", unit, stage, count).c_str());
        };
        spills(require(hv::recover_operands(obj.code, cert.listing)), "Stage 0");
        for (bool win : {true,false}) spills(s5::instructions(dir, unit, win), win ? "DLL" : "SO");
    }
}

// 40. Reuse the verified images from S3-S5 and Suites 37-39. Those suites
// compare both library formats from jotc2 and jotc3 on each host. The WSL
// bootstrap additionally compares these files with the Windows producer.
namespace phase35 {
using s4::U;
constexpr const char* kernels[] = {
    "gemm_f32", "gemv_f32", "triad_nt_f32", "spmv_csr_f32", "fft_radix4_f32", "stencil_heat2d_f32",
    "q8_gemv_f32", "q8_gemm_f32", "rmsnorm_f32", "softmax_f32", "flash_attn_tile_f32"
};

#ifndef _WIN32
// GNU time collects wait4 for one child. Running it in a fresh process
// avoids inheriting jot_tests' pre-exec RSS in the measured high-water mark.
long resident(const fs::path& dir, const std::string& input, const std::string& verdict, const char* output = "--verify") {
    const auto log = dir / "rss.txt", out = dir / "rss-verdict.txt";
    const pid_t pid = fork();
    if (!pid) {
        const int fd = open(out.c_str(), O_WRONLY|O_CREAT|O_TRUNC, 0600);
        if (fd < 0 || dup2(fd, STDOUT_FILENO) < 0 || chdir(dir.c_str())) _exit(127);
        alarm(15);
        execl("/usr/bin/time", "time", "-f", "%M", "-o", log.c_str(), "./jotc2", input.c_str(), output, nullptr);
        _exit(127);
    }
    check(pid > 0, "RSS launch GNU time");
    int rc = 0;
    pid_t done;
    do { done = waitpid(pid, &rc, 0); } while (done < 0 && errno == EINTR);
    check(done == pid && WIFEXITED(rc) && !WEXITSTATUS(rc) && file25(out) == verdict,
          input + " RSS verification via /usr/bin/time");
    return std::stol(file25(log));  // KiB on Linux
}
#endif

// Decode scalar values directly. No byte-class table or block boundaries.
bool valid(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        const uint8_t first = uint8_t(s[i++]);
        if (first < 128) continue;
        if (first < 0xc2 || first > 0xf4) return false;
        const unsigned extra = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
        uint32_t cp = first & (0x3fu >> extra);
        for (unsigned j = 0; j < extra; ++j) {
            if (i == s.size()) return false;
            const uint8_t next = uint8_t(s[i++]);
            if ((next & 0xc0) != 0x80) return false;
            cp = (cp << 6) | (next & 63);
        }
        if ((extra == 2 && cp < 0x800) || (extra == 3 && cp < 0x10000) ||
            (cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff) return false;
    }
    return true;
}

void strings(const fs::path& dir, const StdlibKernels& lib) {
    const auto& str = lib.unit(StdlibId::Str);
    const Library25 dll(dir / ("str_utf8_search" + std::string(s4::suffix)));
    const s4::Kernel k{dll, "jot_str_utf8_search", str.exe};
    const auto arm = require(compile_arm64_unit(str.ir));
    const auto cert = certified25(arm, str.ir);
    const auto& pool = str.contract.const_pool;
    check(pool && cert.pool_size == pool->bytes.size() && cert.pool_offset == 4*cert.inst_count &&
          cert.pool_offset + cert.pool_size == arm.code.size() &&
          std::ranges::equal(pool->bytes, View(arm.code).subspan(cert.pool_offset)), "ARM64 UTF-8 table bytes and extent");
    const auto run = [&](const std::string& hay, const std::string& needle, bool neon = false) {
        const U want = valid(hay) && valid(needle) ? hay.find(needle) : kStrInvalid;
        const auto found = JotStr::find_utf8(lib, hay, needle);
        if (!found) check(found.error().starts_with("utf8.invalid"), found.error());
        const U zero = found ? found->value_or(kStrNotFound) : kStrInvalid;
        const U one = k.call<U>(hay.size(), hay.data(), needle.size(), needle.data());
        if (zero != want || one != want)
            throw std::runtime_error(std::format("UTF-8 lengths {}/{} Stage 0 {} Stage 1 {} reference {} tail {}",
                hay.size(), needle.size(), zero, one, want, to_hex(View(reinterpret_cast<const uint8_t*>(hay.data()), hay.size()).last(8))));
        if (neon) {
            using A = Arm64Arg;
            const auto result = run_arm64_unit(arm, cert, {A::u64(hay.size()), A::region(arm_bytes(hay.data(), hay.size())),
                A::u64(needle.size()), A::region(arm_bytes(needle.data(), needle.size()))}, 20'000'000);
            if (!result) throw std::runtime_error("ARM64 UTF-8 " + result.error().message);
            check(result->x0 == want, "ARM64 UTF-8 classification and first offset");
        }
    };
    const std::string mixed = "\xc2\x80\xdf\xbf\xe0\xa0\x80\xe6\x97\xa5\xed\x9f\xbf\xee\x80\x80"
                              "\xef\xbf\xbf\xf0\x90\x80\x80\xf0\x9f\x98\x80\xf4\x8f\xbf\xbf";
    std::string text(4097, 'a');
    while (text.size() + mixed.size() <= 65530) text += mixed;
    text.resize(65530, 'b');
    text += std::string("\0Z\xf0\x9f\x98\x80", 6);
    run(text, text.substr(65530), true);
    run(text, "\xe6\x97\xa5", true);
    run(text, "\xf0\x9f\x98\x81");
    run(text, text.substr(60000 - (60000-4097)%mixed.size()), true);
    run(text, "");
    for (size_t n : {4095,4096,4097,8192,65536}) {
        run(std::string(n-mixed.size(), 'a') + mixed, mixed);
        run(std::string(n-1, 'a') + "\xc2", "");
    }
    for (const std::string bad : {"\x80","\xc0\x80","\xc1\xbf","\xe0\x80\xaf","\xed\xa0\x80","\xed\xbf\xbf",
                                  "\xf0\x80\x80\xaf","\xf4\x90\x80\x80","\xf5\x80\x80\x80","\xff",
                                  "\xc2","\xe6","\xe6\x97","\xf0","\xf0\x9f","\xf0\x9f\x98"}) {
        const std::string cut = std::string(8192-bad.size(), 'x') + bad;
        run(cut, "x", true);
        run(text, cut, true);
        for (size_t at : {4127,4159,4221,4222,4223,4224,8191})
            run(std::string(at,'a') + bad + std::string(160,'b'), "a");
    }
    // A continuation after a whole ASCII block must not repair a cut.
    for (size_t gap : {32,128}) run(std::string(4222,'x') + "\xf0\x90" + std::string(gap,'a') + "\x80\x80", "x", true);
    // Every possible second byte for the restricted lead classes, at a
    // 128-byte split. Include ordinary 2/3/4-byte classes as controls.
    for (int lead : {0xc2,0xdf,0xe0,0xe1,0xed,0xf0,0xf1,0xf4}) for (int next = 0; next < 256; ++next) {
        std::string sample(4223,'x');
        sample += char(lead);
        sample += char(next);
        sample.append(lead < 0xe0 ? 0 : lead < 0xf0 ? 1 : 2, '\x80');
        sample.resize(8192, 'a');
        run(sample, "a");
    }
}

void numeric(const std::string& unit, const s4::Kernel& k, const UnitIR& ir) {
    if (unit == "gemm_f32") {
        for (U inner : {0,1,2,3,4,5,7,8,15,255,256,257,260})
            dense::product(k, ir, true, 13, 35, inner, inner == 7 || inner == 8);
        dense::product(k, ir, true, 73, 259, 257, false);
    } else if (unit == "q8_gemv_f32") {
        for (U m : {0,1,3,4,5,17}) for (U nb : {0,1,2,3,4,5,17,65})
            for (int extreme : {0,-128,127}) phase33::quantized(k, ir, false, m, 1, nb, extreme);
    } else if (unit == "stencil_heat2d_f32") {
        constexpr U grids[][2]{{3,3},{19,37},{64,512},{32,1024},{16,1025},{12,1033},{8,2050},{9,2051}};
        for (auto& [h,w] : grids) phase32::stencil(k, ir, h, w);
    } else if (unit == "fft_radix4_f32") {
        for (U n = 1; n <= 16384; n *= 2) phase32::fft(k, ir, n, phase32::Signal::Complex, true);
    } else if (unit == "flash_attn_tile_f32") {
        for (U q : {0,1,2,3,4,5,7,8,9,17,64}) for (U n : {0,1,3,4,5,7,8,9,17,65,129})
            for (U d : {1,7,8,16,33,64,128})
                phase33::attention(k, ir, q, n, d, false, (q == 4 || q == 7) && (n == 8 || n == 9));
        for (U i = 1; i <= 131; ++i) phase33::attention(k, ir, i%68, i, 1+i%128, false, false);
        for (U d : {1,16,64}) phase33::attention(k, ir, 9, 17, d, true);
        phase33::attention(k, ir, 67, 131, 128);
    }
}

template<class Expect>
void inspect(const s5::Ins& ins, const std::string& unit, const std::string& stage, Expect expect) {
    const auto where = "3.5 " + unit + " " + stage + " ";
    const auto test = [&](bool ok, const std::string& what) { expect(ok, (where + what).c_str()); };
    const auto hint = [](const auto& x) { return x.two_byte && x.op2 == 0x18 && x.digit == 1 && x.mem; };
    const bool gemm = unit == "gemm_f32", quant = unit == "q8_gemm_f32", flash = unit == "flash_attn_tile_f32";
    // GEMM keeps an iota vector for tail masks outside its K loop. Check
    // every stack operand inside that loop below, including vector loads.
    if (flash || quant)
        test(std::ranges::none_of(ins, [](const auto& x) { return x.vex && x.L && x.mem && x.m.base == 4; }),
             "zero YMM stack operands");
    int rounds = 0, covered = 0, stack = 0, score = 0, value = 0, max_dots = 0;
    using phase33::opcode;
    for (const auto& back : ins) {
        if (back.target < 0 || size_t(back.target) >= back.offset) continue;
        const auto inside = [&](const auto& x) { return x.offset >= size_t(back.target) && x.offset < back.offset; };
        if (std::ranges::any_of(ins, [&](const auto& x) { return inside(x) && x.target >= 0; })) continue;
        int dots = 0, fmas = 0, stores = 0, broadcasts = 0, hints = 0, mul = 0, frame = 0;
        std::map<int,int64_t> steps;
        std::set<int> accum;
        std::set<int64_t> a, b;
        int ar = -1, br = -1;
        // Track each loaded vector separately across register reuse. A
        // 4-query score/update loop consumes each K/V load in four FMAs.
        std::map<int,size_t> live;
        std::vector<int> uses;
        for (const auto& x : ins) if (inside(x)) {
            frame += x.mem && x.m.base == 4 && x.op != 0x8d;
            mul += x.op == 0x69 || x.op == 0x6b || (x.two_byte && x.op2 == 0xaf) || (x.op == 0xf7 && x.digit == 5);
            hints += hint(x);
            if ((x.op == 0x81 || x.op == 0x83) && x.digit == 0) steps[x.rm] = x.imm;
            if (opcode(x,1,1,0xf5)) ++dots;
            if (dense::broadcast(x)) {
                ++broadcasts;
                ar = x.m.base;
                a.insert(x.m.disp);
            }
            if (!x.vex || !x.L) continue;
            if (x.mem && (opcode(x,1,0,0x11) || opcode(x,1,0,0x29))) { ++stores; continue; }
            if (!x.W && (opcode(x,2,1,0xb8) || opcode(x,2,1,0xa8) || opcode(x,2,1,0x98))) {
                ++fmas;
                accum.insert(x.reg);
                // The addend of 231, 213 and 132 is respectively the
                // destination, r/m and vvvv. Count the other two operands.
                const int lhs = x.opc == 0xb8 ? x.vvvv : x.reg;
                const int rhs = x.opc == 0xa8 ? x.vvvv : x.rm;
                for (int r : {lhs,rhs}) if (live.contains(r)) ++uses[live.at(r)];
            }
            live.erase(x.reg);
            if (x.mem && (opcode(x,1,0,0x10) || opcode(x,1,0,0x28))) {
                br = x.m.base;
                b.insert(x.m.disp);
                live[x.reg] = uses.size();
                uses.push_back(0);
            }
        }
        max_dots = std::max(max_dots, dots);
        if (quant && dots) {
            covered += dots;
            stack += frame;
        }
        if (gemm && fmas == 48) {
            ++rounds;
            test(accum.size() == 12 && broadcasts == 24 && a.size() == 24 && b.size() == 8 &&
                 steps[ar] == 96 && steps[br] == 256, "48 FMAs, 24 memory broadcasts and 96/256 B cursor advances");
            test(hints >= 2, "A and B prefetcht0 in K loop");
            test(!mul && !frame, std::format("K loop imul={} GPR/vector stack accesses={}", mul, frame));
        }
        if (flash && fmas >= 8) {
            // Ignore loads of O (the initial addend, never a multiplier).
            int reuse = 0;
            for (int count : uses) if (count) reuse = reuse ? std::min(reuse,count) : count;
            auto& best = stores ? value : score;
            best = std::max(best,reuse);
        }
    }
    if (gemm) {
        test(rounds == 1, "one straight-line unroll(4) K loop");
        test(std::ranges::count_if(ins, hint) >= 8, "panel and six output row prefetches");
    }
    if (quant) {
        test(max_dots >= 8 && covered == std::ranges::count_if(ins, [](const auto& x) { return opcode(x,1,1,0xf5); }),
             "all dot products in inspected K loops, including 4x2");
        test(!stack, std::format("zero K-loop stack accesses, found {}", stack));
    }
    if (unit == "q8_gemv_f32") test(max_dots >= 16, "two blocks of four rows with two signed half-block dots each");
    if (flash) {
        test(score >= 2 && value >= 2, "tiled score and update loops");
        test(score >= 4 && value >= 4, std::format("four-query K/V reuse required, observed {}/{} FMAs per load", score, value));
    }
}

template<class Expect>
void literals(Expect expect) {
    // Exercise fixed-width dynamic indices on both sides of each bound,
    // with a nonzero table offset and a wrapping address if unchecked.
    uint8_t byte = 0;
    for (unsigned w : {1u,2u,4u,8u}) {
        const auto ir = s2::indexed(w);
        const OpUnit op(ir);
        const U count = 16/w;
        for (U i : {U(0),count-1,count,count+1,UINT64_MAX})
            generic25(ir, op.unit, {GA::u64(1),GA::region(&byte,1),GA::u64(i),GA::u64(0)});
    }
    // Force both non-immediate address formation and a non-immediate
    // length comparison. The bytes past T are from a different table.
    const std::string tables = "@const bytes Pad = hex(" + std::string(8192,'0') +
        ")\n@const bytes T = hex(" + std::string(8192,'a') + "7f)\n@const bytes End = hex(ff)\n";
    for (const std::string index : {"x","4096","4097"}) {
        const auto ir = parse(tables + format_jots(scalar_ir("u64","u64","u64",
            "%v:u8 = const.load<u8>(T, " + index + ")\n  %r:u64 = cast.zext<u64>(%v)")));
        const auto arm = require(compile_arm64_unit(ir));
        const auto cert = certified25(arm, ir);
        using A = Arm64Arg;
        for (U i : {4095,4096,4097,4104}) {
            const auto run = run_arm64_unit(arm, cert, {A::u64(1),A::region({0}),A::u64(i),A::u64(0)});
            const U at = index == "x" ? i : std::stoull(index);
            expect(run && run->x0 == (at < 4096 ? 0xaa : at == 4096 ? 0x7f : 0),
                   std::format("3.5 ARM64 large table index {} x={}", index, i).c_str());
        }
    }
    constexpr uint32_t ret = 0xd65f03c0u, adr = 0x10000061u, load = 0xb9400020u;
    Arm64VerifyPolicy policy;
    policy.pool_offset = 12;
    policy.pool_size = 4;
    // adr x1,+12 ; ldr w0,[x1] ; ret ; .word <not an instruction>
    const auto verify = [&](uint32_t addr, uint32_t op, uint32_t last = 0xd65f03c0u) {
        const uint32_t words[]{addr,op,last,0xd4000001u};
        return verify_arm64_machine_code(arm_bytes(words,4), {}, policy);
    };
    const auto rejected = [](const auto& c, std::string_view reason) {
        return !c.verified && std::ranges::any_of(c.diagnostics, [&](const auto& d) { return d.code == reason; });
    };
    auto good = verify(adr,load);
    expect(good.verified && good.inst_count == 3 && good.listing.size() == 4 && good.listing.back().mnemonic.starts_with(".word") &&
           arm64_certificate_intact(good), "3.5 ARM64 pool data excluded from instruction stream");
    good.pool_offset -= 4;
    expect(!arm64_certificate_intact(good), "3.5 ARM64 pool start bound by digest");
    good = verify(adr,load);
    ++good.pool_size;
    expect(!arm64_certificate_intact(good), "3.5 ARM64 pool length bound by digest");
    auto legacy = verify_arm64_machine_code(arm_bytes(&ret,1));
    expect(legacy.verified && !legacy.extended && arm64_certificate_intact(legacy), "3.5 ARM64 leaf control");
    legacy.pool_size = 4;
    expect(!arm64_certificate_intact(legacy), "3.5 ARM64 legacy certificate must reject injected pool metadata");
    for (uint32_t bad : {0x10000041u,0x10000081u,0x90000061u,0x58000061u,0x1000007fu})
        expect(rejected(verify(bad,load),"abi.pc_relative"), std::format("3.5 ARM64 rejects PC-relative word {:#x}", bad).c_str());
    expect(rejected(verify(adr+17,load),"abi.platform_reg"), "3.5 ARM64 no ADR into x18");
    expect(rejected(verify(adr,0x14000002u),"cfi.branch_out_of_bounds"), "3.5 ARM64 no branch to pool");
    expect(rejected(verify(adr,load,0xd503201fu),"abi.no_ret"), "3.5 ARM64 no fallthrough to pool");
    policy.pool_size = 8;
    expect(rejected(verify(adr,load),"abi.pool"), "3.5 ARM64 pool extends beyond image");
    policy.pool_offset = 11;
    policy.pool_size = 5;
    expect(rejected(verify(adr,load),"abi.pool"), "3.5 ARM64 misaligned pool");
    policy.pool_offset = 12;
    // Supply storage for the final word, but expose only its first three
    // bytes. A rejected image must never list a word beyond the input.
    policy.pool_size = 3;
    const uint32_t words[]{adr,load,ret,0x76543210u};
    const auto storage = arm_bytes(words,4);
    const auto short_code = View(storage).first(15);
    const auto truncated = verify_arm64_machine_code(short_code, {}, policy);
    expect(!truncated.verified && std::ranges::all_of(truncated.listing, [&](const auto& d) {
        return d.offset + 4 <= short_code.size();
    }), "3.5 ARM64 truncated pool must not read or list a partial word");
    policy.pool_size = 4;
    policy.spans.push_back({"entry",0,16,false,0});
    expect(rejected(verify(adr,load),"abi.span"), "3.5 ARM64 span includes pool data");
}
}  // namespace phase35

void test_phase_3_5_perf_and_low_memory(const fs::path& dir, const StdlibKernels& lib) {
    // S3 verifies the compiler uncached, S5 checks its two self-verdicts.
    s5::Metrics self{};
    const auto compiler = s5::verdict(dir, s3::source, &self);
    s1::run(dir / s3::compiler, {s3::source,"--verify"}, 0, compiler);
    check(self.functions <= 2047 && self.depth <= 16 && self.stack <= 4096, compiler);
    size_t stack = 0;
    uintmax_t dll = 0, so = 0;
#ifndef _WIN32
    const long self_rss = phase35::resident(dir, s3::source, compiler);
    long peak = 0;
    check(self_rss > 0 && self_rss < 6144, std::format("jotc self-verify peak RSS {} KiB", self_rss));
#endif
    for (const std::string unit : phase35::kernels) {
        const auto input = unit + ".jots";
        const auto ir = parse(file25(dir / input));
        const auto ic = verify_ir(ir);
        const auto obj = require(compile_unit(ir));
        const auto cert = certify_unit(ir, obj.code);
        check(ic.ok && !ic.contract.granted_caps && cert.verified && certificate_intact(cert) &&
              cert.frame_bytes <= 640, unit + " pure certified Stage 0 frame");
        s5::Metrics m{};
        const auto verdict = s5::verdict(dir, input, &m);
        s1::run(dir / s3::compiler, {input,"--verify"}, 0, verdict);
        check(m.stack <= 640 && verdict.contains("ir_root=" + to_hex(cert.sha256_ir)), verdict);
        stack = std::max(stack,m.stack);
        dll = std::max(dll,fs::file_size(dir / (unit+".dll")));
        so = std::max(so,fs::file_size(dir / (unit+".so")));
        check(dll <= 8192 && so <= 16384, unit + " library size budget");
#ifndef _WIN32
        const long rss = phase35::resident(dir, input, verdict);
        check(rss > 0 && rss < 4096, std::format("{} peak RSS {} KiB", unit, rss));
        peak = std::max(peak,rss);
#endif
        // All eleven have emulator parity cases in 37-39. Re-certify the
        // current kernel (the example and kernel CSR share a basename).
        certified25(require(compile_arm64_unit(ir)), ir);
        const auto exe = require(ExecutableUnit::load(obj.code, cert, obj.abi, ic.contract.min_align));
        const Library25 native(dir / (unit + s4::suffix));
        phase35::numeric(unit, {native,"jot_"+unit,exe}, ir);
    }
    const auto [rc, report] = review_cli_json(dir, L"jot.exe verify --no-cache str_utf8_search.jots");
    check(!rc && report.contains("RESULT: VERIFIED") && report.contains("JOT-HYBRID/8 ") &&
          report.contains(to_hex(lib.unit(StdlibId::Str).merkle)), "uncached UTF-8 certificate and IR root");
    phase35::strings(dir, lib);
    std::printf("[3.5] jotc %zu functions, depth %zu, stack %zu B. Kernel maxima: stack %zu B, DLL %ju B, SO %ju B\n",
                self.functions,self.depth,self.stack,stack,dll,so);
#ifndef _WIN32
    std::printf("[3.5] jotc2 --verify peak RSS: kernels %ld KiB, self %ld KiB\n", peak, self_rss);
#endif
}

template<class Expect>
void review_phase_3_5(const fs::path& dir, Expect expect) {
    phase35::literals(expect);
    for (const std::string unit : {"gemm_f32","q8_gemm_f32","q8_gemv_f32","flash_attn_tile_f32"}) {
        const auto ir = parse(file25(dir / (unit+".jots")));
        const auto obj = require(compile_unit(ir));
        const auto cert = certify_unit(ir, obj.code);
        phase35::inspect(require(hv::recover_operands(obj.code,cert.listing)),unit,"Stage 0",expect);
        for (bool win : {true,false}) phase35::inspect(s5::instructions(dir,unit,win),unit,win ? "DLL" : "SO",expect);
    }
    const auto pool = build_const_pool(parse(file25(dir / "str_utf8_search.jots"))).value();
    expect(pool && pool->tables.size() == 2 && pool->tables[0].size == 256 && pool->tables[1].size <= 108,
           "3.5 compact UTF-8 byte classes and transitions within 364 bytes");
}

// Phase 4.0 / 4.1. Use the compiler built by S3. Only execute accepted, unmodified code.
namespace phase41 {
using s4::U;
using s4::ptr_bits;

std::string module(size_t count) {
    std::string src = "@module scale\n@cap.grant(none)\n";
    for (size_t i = 1; i <= count; ++i)
        src += std::format("@fn leaf_{}() -> u64 {{\n  proof.stack_bound(64)\n  %v:u64 = const.u64({})\n  wave.return(%v)\n}}\n", i, i);
    const auto entry = s1::program("none", std::format("%v:u64 = call.direct(leaf_{})\n  wave.return(%v)", count), "u64", 32, true);
    return src + s4::change(s4::change(entry, "@cap.grant(none)\n", ""), "  code.dsb_align",
        "  abi.call_graph(max_depth=1, max_stack_bytes=512, acyclic=true)\n  code.dsb_align");
}

#ifndef _WIN32
// Measure the actual image-writing command, including the linker and output pages.
void rss(const fs::path& dir, const std::string& input, const std::string& output, long limit) {
    const auto image = s3::build(dir,input,output,output.ends_with(".so") ? "elf-so" : "elf-exe");
    const auto want = std::format("BUILT {} ({} B)\n", output, image.size());
    const long kb = phase35::resident(dir,input,want,output.c_str());
    check(file25(dir / output) == image, "reproducible measured image");
    std::printf("[4.1] %s peak RSS %ld KiB\n", input.c_str(), kb);
    check(kb > 0 && kb < limit, input + " peak RSS budget");
}
#endif

void scale(const fs::path& dir) {
    for (size_t count : {600,2047,2048}) {
        const auto src = module(count);
        const auto ir = parse(src);
        const auto obj = require(compile_unit(ir));
        const auto cert = certify_unit(ir, obj.code);
        const auto input = std::format("scale{}.jots", count);
        s1::put(dir / input, src);
        if (count == 2048) {
            check(!cert.verified && reports(cert,"cfi.span_layout"), "Stage 0 refuses 2048 helpers plus entry");
            s1::run(dir / s3::compiler, {input,"--verify"}, 7, "ERROR 7\n");
            check(s4::Probes{dir}.reject(src,7), "Stage 1 capacity refusal preserves output");
            continue;
        }
        check(cert.verified && cert.fn_count == count + 1 && certificate_intact(cert), input + " Stage 0 spans");
        const auto exe = require(ExecutableUnit::load(obj.code, cert, obj.abi, 8));
        alignas(8) uint8_t out[32]{};
        const auto name = "scale" + std::string(s4::suffix);
        s3::build(dir, input, name, s4::format);
        const auto [rc,line] = s1::child(dir / s3::compiler, {input,"--verify"});
        check(!rc && line.contains(std::format(", {} fns, depth ", count+1)) &&
              line.contains(to_hex(merkle_root(ir))), input + " Stage 1 " + line);
        const Library25 lib(dir / name);
        const s4::Kernel kernel{lib,"jot_qa_s1",exe};
        check(kernel.reference({ptr_bits(out)}) == count && kernel.call<U>(out) == count, input + " call last helper");
#ifndef _WIN32
        rss(dir,input,"measure.so",count == 600 ? 2560 : 3072);
        check(file25(dir / name) == file25(dir / "measure.so"), "measured module image");
#endif
    }
#ifndef _WIN32
    rss(dir,s3::source,"measured-jotc",3072);
    check(file25(dir / "measured-jotc") == file25(dir / s3::compiler), "measured fixed point");
#endif
}

void runtime() {
    using Frame = std::array<U,64>;
    RtTripleBuffer<Frame> queue;
    check(!queue.acquire_latest() && queue.is_always_lock_free, "initial clean triple buffer");
    for (U i = 1; i <= 10000; ++i) {
        queue.write_slot().fill(i);
        queue.publish();
    }
    check(queue.acquire_latest() && queue.read_slot().front() == 10000 && !queue.acquire_latest(), "coalesced latest publication");
    // Let the producer lap the reader. Limit the lead occasionally so the
    // test exercises at least 10,000 exchanges even on a single CPU.
    std::atomic<U> seen{0};
    constexpr U last = 160000;
    std::thread writer([&] {
        for (U i = 1; i <= last; ++i) {
            if (i % 16 == 1) while (seen.load() < i-1) std::this_thread::yield();
            queue.write_slot().fill(i);
            queue.publish();
        }
    });
    bool intact = true;
    U prev = 0, acquired = 0;
    while (prev < last) {
        if (!queue.acquire_latest()) { std::this_thread::yield(); continue; }
        const auto& f = queue.read_slot();
        const U id = f.front();
        intact &= id > prev && std::ranges::all_of(f, [id](U x) { return x == id; });
        prev = id;
        ++acquired;
        seen.store(id);
    }
    writer.join();
    check(intact && acquired >= 10000 && !queue.acquire_latest(), "SPSC ownership, monotonic frames and no tears");

    RtFixedStep step(100000);
    U elapsed = 0;
    for (U i = 0; i < 1000000; ++i) {
        const U dt = i * 7919 % 300001;
        elapsed += dt;
        const auto r = step.advance(dt);
        check(!r.clamped && r.alpha_f32 >= 0 && r.alpha_f32 < 1 &&
              step.ticks()*step.step_ns() + step.remainder_ns() == elapsed, "fixed step drift");
    }
    step.reset();
    check(!step.advance(0).substeps_to_run && !step.advance(400000).clamped && step.ticks() == 4, "zero and exact clamp");
    const auto over = step.advance(650000);
    check(over.clamped && over.substeps_to_run == 4 && over.alpha_f32 == .5f && step.dropped_steps() == 2, "drop whole steps");
    RtFixedStep huge(UINT64_MAX);
    check(huge.advance(UINT64_MAX-1).alpha_f32 < 1 && huge.advance(UINT64_MAX).substeps_to_run == 1 &&
          huge.remainder_ns() == UINT64_MAX-1, "carry without nanosecond overflow");
    RtFixedStep tiny(0,0);
    check(tiny.advance(UINT64_MAX).clamped && tiny.dropped_steps() == UINT64_MAX-1, "zero configuration and maximum dt");
    RtFixedStep full(1,1);
    for (U i = 1; i <= 3; ++i) {
        const auto r = full.advance(UINT64_MAX);
        check(r.clamped && r.substeps_to_run == 1 && full.ticks() == i && !full.remainder_ns() &&
              full.dropped_steps() == (i == 1 ? UINT64_MAX-1 : UINT64_MAX), "dropped steps saturate");
    }
    full.reset();
    check(!full.dropped_steps() && !full.advance(1).clamped && full.ticks() == 1, "reset after saturation");
    const U t = RtClock::now_ns(), cycles = RtClock::rdtscp();
    check(RtClock::calibrate_tsc_hz() && RtClock::rdtscp() > cycles && RtClock::wait_until_ns(t) >= t, "monotonic clocks");
    const U target = RtClock::now_ns() + 2500000;
    check(RtClock::wait_until_ns(target) >= target, "pacer never early");
    RtFramePacer p(0,0);
    check(!p.run(0,[]{}).total_frames && !p.capacity(), "empty run");
    const auto late = p.run(3,[] { RtClock::wait_until_ns(RtClock::now_ns()+5000); });
    check(p.capacity() >= 3 && late.deadline_misses == 3 && late.period_ns == 1 && !late.schedule_overflow, "deliberate misses");
    // A schedule whose deadlines do not fit into 64 bits must neither wrap into the past nor start.
    for (const auto& [period,frames] : std::initializer_list<std::pair<U,size_t>>{
            {UINT64_MAX,1},{UINT64_MAX,3},{UINT64_MAX/2,2},{UINT64_MAX/4+1,4},{UINT64_MAX-RtClock::now_ns(),1}}) {
        RtFramePacer endless(period,0);
        size_t calls = 0;
        const auto s = endless.run(frames,[&] { ++calls; });
        check(s.schedule_overflow && !calls && !s.total_frames && !s.deadline_misses && !s.work_ns.max && s.period_ns == period &&
              !endless.capacity(), std::format("unrepresentable schedule {} ns x {}",period,frames));
        check(!endless.run(0,[&] { ++calls; }).schedule_overflow && !calls, "no frames, no schedule");
    }
    for (U n : {0,1,2,99,100,101,999,1000,1001}) {
        std::vector<U> v(n);
        std::iota(v.rbegin(),v.rend(),U(1));
        const auto q = RtFramePacer::percentiles(v.data(),n);
        check(q.min == U(n != 0) && q.p50 == (n+1)/2 && q.p99 == n-n/100 && q.p99_9 == n-n/1000 && q.max == n,
              "nearest rank percentiles");
    }
}

enum class Kind { Pid, Rigid, Audio };
using Data = std::array<std::vector<float>,5>;
using Motion = void (*)(U,float*,float*,float*,float*,float*);
using Audio = void (*)(U,float*,float*,float*,float*);

Data initial(Kind kind, size_t n) {
    Data d;
    std::mt19937 rng(413);
    for (auto& a : d) {
        a.resize(n);
        for (float& x : a) x = float(int(rng()%1025)-512)/128.f;
    }
    if (kind == Kind::Pid) {
        d[2] = {.6f,.025f,1.25f,-.75f,.875f,-2.f,2.f,.375f};
        d[3].resize(2*n,.5f);
    } else if (kind == Kind::Rigid) {
        d[4] = {.015625f,.7f,-9.8f,.98f,-2.f,2.f,-3.f,3.f};
        if (n) { d[0][0] = 2.f; d[2][0] = -.7f*d[4][0]; }
    } else {
        d[2] = {.5f,.3f,.2f,-.25f,.05f,.75f,-.1f,.05f,.2f,-.15f,.8f,1.125f};
        d[3] = {.1f,-.2f,.25f,-.3f,17,18,19,20};
        d[4].clear();
    }
    // Keep even an empty region addressable. Check the red zones, inputs
    // and reserved biquad state words after every invocation.
    for (auto& a : d) a.insert(a.end(),8,12345.f);
    return d;
}

// Round non-fused products independently even with -mfma and contraction enabled.
float product(float x, float y) { volatile float r = x*y; return r; }

void oracle(Kind kind, size_t n, Data& data) {
    auto& [a,b,c,d,e] = data;
    for (size_t i = 0; i < n; ++i) {
        if (kind == Kind::Pid) {
            const float err = a[i]-b[i], deriv = (err-d[n+i])*c[2];
            d[i] = std::clamp(std::fma(c[1],err,d[i]),c[3],c[4]);
            d[n+i] = err;
            e[i] = std::clamp(std::fma(c[7],deriv,std::fma(c[0],err,d[i])),c[5],c[6]);
        } else if (kind == Kind::Rigid) {
            for (size_t axis : {0,1}) {
                auto& pos = data[axis][i];
                auto& v = data[2+axis][i];
                const float lo = e[4+2*axis], hi = e[5+2*axis];
                v = (v + product(e[axis+1],e[0]))*e[3];
                pos = std::fma(v,e[0],pos);
                if (pos < lo || pos > hi) v *= -.8f;
                pos = std::clamp(pos,lo,hi);
            }
        } else {
            float x = a[i];
            for (size_t stage : {0,1}) {
                const float* k = c.data()+5*stage;
                float* z = d.data()+2*stage;
                const float y = std::fma(k[0],x,z[0]);
                z[0] = std::fma(k[1],x,z[1])-product(k[3],y);
                z[1] = product(k[2],x)-product(k[4],y);
                x = y;
            }
            b[i] = std::clamp(x*c[11],-c[10],c[10]);
        }
    }
}

void parity(const s4::Kernel& kernel, const UnitIR& ir, Kind kind, const VerificationCertificate& cert) {
    const auto arm = require(compile_arm64_unit(ir));
    const auto ac = certified25(arm,ir);
    const bool audio = kind == Kind::Audio;
    const auto motion = audio ? nullptr : kernel.lib.symbol<Motion>(kernel.symbol);
    const auto filter = audio ? kernel.lib.symbol<Audio>(kernel.symbol) : nullptr;
    for (U n : {0,1,7,8,9,15,16,33,257,4096}) {
        auto ref = initial(kind,n), s0 = ref, s1 = ref, replay = ref;
        std::vector<Arm64Arg> args{Arm64Arg::u64(n)};
        for (size_t j = 0; j < (audio ? 4u : 5u); ++j)
            args.push_back(Arm64Arg::region(arm_bytes(ref[j].data(),ref[j].size()-8)));
        const auto native = [&](Data& v) {
            if (audio) filter(n,v[0].data(),v[1].data(),v[2].data(),v[3].data());
            else motion(n,v[0].data(),v[1].data(),v[2].data(),v[3].data(),v[4].data());
        };
        for (int frame = 0; frame < 100; ++frame) {
            oracle(kind,n,ref);
            kernel.reference({n,ptr_bits(s0[0].data()),ptr_bits(s0[1].data()),ptr_bits(s0[2].data()),
                              ptr_bits(s0[3].data()),ptr_bits(s0[4].data())});
            native(s1);
            native(replay);
            const auto neon = run_arm64_unit(arm,ac,args);
            if (!neon) throw std::runtime_error(kernel.symbol + " ARM64 " + neon.error().message);
            for (size_t j = 0; j+1 < args.size(); ++j) {
                const size_t bytes = ref[j].size()*sizeof(float);
                const auto where = std::format("{} N={} frame={} region={}",kernel.symbol,n,frame,j);
                check(!std::memcmp(s1[j].data(),replay[j].data(),bytes) &&
                      !std::memcmp(s0[j].data(),s1[j].data(),bytes), where + " native bit replay");
                auto& state = args[j+1].bytes;
                state = neon->regions[j+1];
                check(state.empty() || !std::memcmp(state.data(),s1[j].data(),state.size()), where + " NEON bit parity");
                check(!std::memcmp(ref[j].data(),s1[j].data(),bytes),where + " scalar oracle");
            }
        }
        if (!audio && n == 257) {
            const RtPacerConfig cfg{4000000,500000,cert.rt.wcet_budget,cert.wcet_upper_cycles};
            RtFramePacer pacer(cfg,500);
            const auto ordered = [](const RtPercentiles& p) {
                return p.min <= p.p50 && p.p50 <= p.p99 && p.p99 <= p.p99_9 && p.p99_9 <= p.max;
            };
            // A preempted host can miss a deadline even for an empty tick.
            // Require a full clean run, allowing a second scheduling window.
            RtFrameStats stats;
            for (int attempt = 0; attempt < 2; ++attempt) {
                stats = pacer.run(500,[&] { native(s1); });
                if (!stats.deadline_misses) break;
            }
            check(stats.total_frames == 500 && !stats.deadline_misses && ordered(stats.work_ns) &&
                  ordered(stats.period_jitter_ns) && stats.period_ns == cfg.period_ns &&
                  stats.proven_wcet_cycles == cfg.proven_wcet_cycles && stats.wcet_budget_cycles == cfg.wcet_budget_cycles,
                  kernel.symbol + " 500 paced frames");
        }
    }
}

U verified(const fs::path& dir, const std::string& input, U budget) {
    const auto [rc,line] = s1::child(dir / s3::compiler,{input,"--verify"});
    const auto at = line.find(" wcet=");
    check(!rc && at != line.npos, input + " " + line);
    const U cost = std::stoull(line.substr(at+6));
    check(cost && cost <= budget && line.contains(std::format(" wcet={}/{}",cost,budget)), line);
    return cost;
}

void contracts(const fs::path& dir) {
    for (const std::string cap : {"none","clock","watchdog","stdio","fs_read","fs_write","args"}) {
        const auto src = s4::change(s1::program(cap,"wave.return(%z)"),"  ensures","  req proof.zero_alloc()\n  ensures");
        const auto ir = parse(src);
        const auto v = verify_ir(ir);
        s1::put(dir / "cap41.jots",src);
        if (cap == "none" || cap == "clock" || cap == "watchdog") {
            const auto cert = certify_unit(ir,require(compile_unit(ir)).code);
            const auto [rc,line] = s1::child(dir / s3::compiler,{"cap41.jots","--verify"});
            check(v.ok && cert.verified && cert.rt.zero_alloc && !rc && line.ends_with(" zero_alloc\n"), cap + " " + line);
        } else {
            check(!v.ok && std::ranges::any_of(v.diagnostics,[](const auto& d){ return d.code == "rt.forbidden_cap"; }),
                  "zero allocation forbids " + cap);
            s1::run(dir / s3::compiler,{"cap41.jots","--verify"},8,"ERROR 8\n");
        }
    }
    const auto loop = format_jots(op_ir("","","u64",R"(  %z:u64 = const.u64(0)
  wave.while iter(%i = %z) -> (%s) {
    proof.terminates(max_steps = N)
    %c:bool = cmp.lt(%i, N)
    wave.cond(%c)
    %next:u64 = iadd(%i, 1)
    wave.yield(%next)
  }
  wave.return(%s))","region<u8,1>"));
    const auto bounded = s4::change(loop,"req proof.size(N <= u64_max / 32)","req proof.wcet_cycles(10000)\n  req proof.size(N <= 32)");
    for (bool finite : {true,false}) {
        const auto src = finite ? bounded : s4::change(bounded,"  req proof.size(N <= 32)\n","");
        const auto ir = parse(src);
        const auto cert = certify_unit(ir,require(compile_unit(ir)).code);
        check(verify_ir(ir).ok && (finite ? cert.verified : !cert.verified && reports(cert,"wcet.unbounded_loop")), "while bound");
        s1::put(dir / "while41.jots",src);
        if (finite) verified(dir,"while41.jots",10000);
        else s1::run(dir / s3::compiler,{"while41.jots","--verify"},8,"ERROR 8\n");
    }
}

// sum(i in 0..E) for a bound E computed from N; the sum starts at a loaded byte, so nothing of it can be folded.
std::string summed(std::string_view bound, U budget) {
    const auto src = format_jots(op_ir("","","u64",std::format(R"({}
  %b:u8 = load.scalar<u8>(B, 0)
  %z:u64 = cast.zext<u64>(%b)
  wave.for %i = 0 to %e step 1 iter(%a = %z) -> (%s) {{
    proof.terminates(steps = %e)
    proof.affine_bounds(%i < %e)
    %n:u64 = iadd(%a, %i)
    wave.yield(%n)
  }}
  wave.return(%s))",bound),"region<u8,1>"));
    return s4::change(src,"req proof.size(N <= u64_max / 32)",std::format("req proof.wcet_cycles({})",budget));
}

// A value without an upper bound stays one: no constant may come out of the mark that stands for it.
void unknown_bounds(const fs::path& dir) {
    struct Row { const char* bound; U most; bool bounded; };  // most: iterations at the worst N
    const Row rows[] = {
        {"  %e:u64 = bit.shr(N, 62)",3,true},
        {"  %e:u64 = bit.shr(N, 60)",15,true},
        {"  %e:u64 = bit.shr(N, 30)",(U(1) << 34)-1,true},
        {"  %e:u64 = bit.shr(N, 1)",UINT64_MAX/2,false},
        {"  %h:u64 = bit.shr(N, 1)\n  %e:u64 = bit.shr(%h, 61)",3,true},
        {"  %e:u64 = udiv.checked(N, 2305843009213693953, 0)",7,false},
        {"  %e:u64 = bit.and(N, 7)",7,true},
        {"  %e:u64 = urem.checked(N, 7, 0)",6,true},
        {"  %e:u64 = bit.or(N, 1)",UINT64_MAX,false},
        {"  %c:bool = cmp.lt(N, 9)\n  %e:u64 = select.scalar(%c, N, 9)",9,true},
        // a constant at or above the mark is not above every N
        {"  %k:u64 = const.u64(4611686018427387904)\n  %c:bool = cmp.lt(%k, N)\n  %e:u64 = select.scalar(%c, 1000, 2)",1000,true},
        {"  %k:u64 = const.u64(9223372036854775808)\n  %c:bool = cmp.gt(N, %k)\n  %e:u64 = select.scalar(%c, 1000, 2)",1000,true},
        // the sign of an i8 fills the upper bits
        {"  %t:i8 = cast.trunc<i8>(N)\n  %w:i32 = cast.sext<i32>(%t)\n  %e:u64 = cast.zext<u64>(%w)",UINT32_MAX,true},
        {"  %t:u8 = cast.trunc<u8>(N)\n  %e:u64 = cast.zext<u64>(%t)",255,true},
    };
    const auto stage0 = [](const std::string& src) {
        const auto ir = parse(src);
        check(verify_ir(ir).ok,"loop bound IR");
        return certify_unit(ir,require(compile_unit(ir)).code);
    };
    for (const auto& [bound,most,bounded] : rows) {
        const auto src = summed(bound,kWcetMaxBudget);
        s1::put(dir / "bound41.jots",src);
        if (!bounded) {
            s1::run(dir / s3::compiler,{"bound41.jots","--verify"},8,"ERROR 8\n");
            check(s4::Probes{dir}.reject(src,8),"Stage 1 writes no image for an unbounded loop");
        } else {
            // 4 cycles per iteration: iadd, inc / add, cmp, jcc or iadd, add, dec, jnz
            const U cost = verified(dir,"bound41.jots",kWcetMaxBudget);
            check(cost >= 4*most+10,std::format("Stage 1 wcet {} for {} iterations of {}",cost,most,bound));
            s1::put(dir / "bound41.jots",summed(bound,cost-1));
            s1::run(dir / s3::compiler,{"bound41.jots","--verify"},8,"ERROR 8\n");
        }
        const auto c = stage0(src);
        check(c.verified ? c.wcet_upper_cycles >= 3*most : reports(c,"wcet.unbounded_loop") || reports(c,"wcet.budget_exceeded"),
              std::format("Stage 0 wcet {} for {}",c.wcet_upper_cycles,bound));
    }
    // The unit of the QA report: 25 cycles at N = UINT64_MAX, once accepted with 17.
    for (U budget : {17,24,25}) {
        const auto src = summed(rows[0].bound,budget);
        s1::put(dir / "shr62.jots",src);
        if (budget == 25) check(verified(dir,"shr62.jots",25) == 25,"exact Stage 1 bound of N >> 62");
        else s1::run(dir / s3::compiler,{"shr62.jots","--verify"},8,"ERROR 8\n");
        check(budget == 25 || !stage0(src).verified,"Stage 0 refuses fewer cycles than N >> 62 needs");
    }
}

// Loops whose header is the first instruction: the call enters them, and no edge of the code shows it.
void entry_loops() {
    const auto raw = [](const Bytes& code, U rcx, U budget) {
        X64Policy pol;
        pol.rt.wcet_budget = budget;
        pol.rt.gpr_max[1] = rcx;
        return verify_x64(code,{},pol);
    };
    const Bytes count{0x48,0xff,0xc9, 0x75,0xfb, 0xc3};  // dec rcx ; jnz 0 ; ret
    for (U most : {U(UINT64_MAX),U(5)}) for (U budget : {U(3),U(kWcetMaxBudget)}) {
        const auto c = raw(count,most,budget);  // rcx = 0 counts through all of 2^64
        check(!c.verified && reports(c,"wcet.unbounded_loop"),"countdown at offset 0 from an unrestricted rcx");
    }
    // add rcx,1 ; cmp rcx,10 ; jb 0 ; ret
    const Bytes up{0x48,0x83,0xc1,1, 0x48,0x83,0xf9,10, 0x72,0xf6, 0xc3};
    check(reports(raw(up,UINT64_MAX,kWcetMaxBudget),"wcet.unbounded_loop"),"rcx may wrap");
    const auto c = raw(up,5,31);
    check(c.verified && c.wcet_upper_cycles == 31 && reports(raw(up,5,30),"wcet.budget_exceeded"),"ten iterations from rcx = 0");
    // mov ecx,3 in front makes the same countdown finite
    Bytes set{0xb9,3,0,0,0};
    set.insert(set.end(),count.begin(),count.end());
    check(raw(set,UINT64_MAX,8).verified && raw(set,UINT64_MAX,8).wcet_upper_cycles == 8,"constant countdown");
}

// The capability gate is no function: 2,047 helpers, the entry and the gate are 2,049 spans.
void gated_scale(const fs::path& dir) {
    for (size_t count : {2047,2048}) {
        auto src = s4::change(module(count),"@cap.grant(none)","@cap.grant(clock)");
        src = s4::change(src,"  wave.return(%v)\n}\n@silicon",std::format(R"(  %t:u64 = cap.clock_ns()
  %late:bool = cmp.ne(%t, 0)
  %last:bool = cmp.eq(%v, {})
  %good:bool = bit.and(%late, %last)
  %rc:u64 = select.scalar(%good, 41, 1)
  wave.return(%rc)
}}
@silicon)",count));
        const auto ir = parse(src);
        check(verify_ir(ir).ok,"gated module IR");
        const auto obj = require(compile_unit(ir));
        const auto cert = certify_unit(ir,obj.code);
        s1::put(dir / "gated41.jots",src);
        if (count == 2048) {
            check(!cert.verified && reports(cert,"cfi.span_layout") && cert.fn_spans.size() == count+2,"2048 helpers and the gate");
            s1::run(dir / s3::compiler,{"gated41.jots","--verify"},7,"ERROR 7\n");
            continue;
        }
        check(cert.verified && certificate_intact(cert) && cert.uses_cap_gate && cert.fn_spans.size() == count+2 &&
              reverify_machine_code(obj.code,cert).cert_digest == cert.cert_digest,"Stage 0 accepts 2047 helpers and the gate");
        // a plain function in the place of the gate is the 2,049th one
        auto spans = cert.fn_spans;
        spans.back().name = "leaf_2048";
        X64Policy pol;
        pol.call_graph = true;
        pol.max_functions = kMaxUnitFunctionSpans;
        check(reports(verify_x64(obj.code,{},pol,spans),"cfi.span_layout"),"only the gate is free");
        const auto [rc,line] = s1::child(dir / s3::compiler,{"gated41.jots","--verify"});
        check(!rc && line.contains(std::format(", {} fns, ",count+2)) && line.contains(to_hex(merkle_root(ir))),line);
        s3::build(dir,"gated41.jots",s3::windows ? "gated41.exe" : "gated41",s3::windows ? "pe-exe" : "elf-exe");
        s1::run(dir / (s3::windows ? "gated41.exe" : "gated41"),{},41);
        // the second run takes the certificate with its 2,049 spans from the proof cache
        for (bool hit : {false,true}) {
            const auto [status,report] = review_cli_json(dir,L"jot.exe verify gated41.jots");
            check(!status && report.contains("RESULT: VERIFIED") && report.contains("[cache]        HIT") == hit,"gated module in the proof cache");
        }
    }
}

// No tier binds the recurrence of the biquad contract: every spelling of it must be disclosed, right or wrong.
void disclosure(const std::string& name) {
    const auto src = file25(fs::path(__FILE__).parent_path().parent_path() / "kernels" / (name+".jots"));
    const auto notes = [](const UnitIR& ir) {
        const auto code = require(compile_unit(ir)).code;
        const auto cert = certify_unit(ir,code);
        const auto h = verify_hybrid(ir,code,cert);
        check(cert.verified && h.verified,"biquad variant");
        return std::ranges::count_if(h.tier1.proofs,[](const auto& p) { return p.starts_with("NOT PROVEN: 4 ensures"); });
    };
    const auto respell = [&](std::string_view index) {
        auto s = src;
        for (size_t at; (at = s.find("(n+1)")) != s.npos;) s.replace(at,5,index);
        return s;
    };
    for (std::string_view index : {"(n+1)","(n + 1)","( n+1 )","(n +1)","(1+n)","(1 + n)"}) {
        const auto s = index == "(n+1)" ? src : respell(index);
        check(notes(parse(s)) == 1,std::format("recurrence over {}",index));
        check(notes(parse(s4::change(s,"Coeff[3] * y1(n)","Coeff[4] * y1(n)"))) == 1,std::format("wrong recurrence over {}",index));
    }
    check(notes(parse(s4::change(respell("(n + 1)"),"z1(n + 1) == fma(Coeff[1], In[n], z2(n)) - Coeff[3] * y1(n)",
                                 "fma(Coeff[1], In[n], z2( n )) - Coeff[3] * y1( n ) == ( z1( n + 1 ) )"))) == 1,"recurrence with its sides exchanged");
    check(parse(respell("(n + 1)")) != parse(src),"the spelling is part of the unit");
}

void target(const fs::path& dir, const std::string& name, Kind kind) {
    const auto input = name + ".jots";
    const auto src = file25(fs::path(__FILE__).parent_path().parent_path() / "kernels" / input);
    s1::put(dir / input,src);
    const auto ir = parse(src);
    const auto bytes = serialize_jotb(ir);
    const auto back = require(deserialize_jotb(bytes));
    check(back == ir && format_jots(back) == src && serialize_jotb(back) == bytes, name + " byte round trip");
    const auto ic = verify_ir(ir);
    const auto obj = require(compile_unit(ir));
    const auto cert = certify_unit(ir,obj.code);
    const U cost = cert.wcet_upper_cycles, budget = cert.rt.wcet_budget;
    check(ic.ok && !ic.contract.granted_caps && cert.verified && certificate_intact(cert) && cert.rt.zero_alloc &&
          cost > 10 && cost <= budget && cert.frame_bytes <= 512, name + " Stage 0 real time");
    const auto [rc,report] = review_cli_json(dir,L"jot.exe verify --no-cache "+fs::path(input).wstring());
    check(!rc && report.contains("RESULT: VERIFIED") && report.contains("JOT-HYBRID/8 ") && report.contains("zero_alloc=PASS") &&
          report.contains(std::format("wcet_upper={} / {} cycles (PASS)",cost,budget)) &&
          (kind != Kind::Audio || report.contains("NOT PROVEN: 4 ensures")), name + " CLI proof and limitations");
    const auto [status,view] = review_cli_json(dir,L"jot.exe view "+fs::path(input).wstring());
    check(!status && view.contains("Real-Time WCET Analysis") && view.contains("headroom"), name + " view");
    for (bool win : {true,false}) {
        const auto file = name + (win ? ".dll" : ".so");
        const auto fmt = win ? "dll" : "elf-so";
        const auto image = s3::build(dir,input,file,fmt);
        check(image == s3::build(dir,input,"third_"+file,fmt,s4::third), file + " fixed point");
        std::printf("[4.1] %s %s\n",file.c_str(),s3::digest(image).c_str());
    }
    const U s1cost = verified(dir,input,budget);
    s5::Metrics metrics{};
    const auto line = s5::verdict(dir,input,&metrics,s1cost);
    check(metrics.stack <= 512 && s1cost > 10, name + " Stage 1 stack and cost");
    for (auto driver : {s3::compiler,s4::third}) s1::run(dir / driver,{input,"--verify"},0,line);
#ifndef _WIN32
    rss(dir,input,"measure.so",1536);
#endif
    const auto change = [&](U n) {
        return s4::change(src,std::format("wcet_cycles({})",budget),std::format("wcet_cycles({})",n));
    };
    for (U n : {U(10),cost-1,cost}) {
        const auto c = certify_unit(parse(change(n)),obj.code);
        check(c.wcet_upper_cycles == cost && (n == cost ? c.verified : !c.verified && reports(c,"wcet.budget_exceeded")),
              name + " Stage 0 exact budget boundary");
    }
    for (U n : {U(10),s1cost-1,s1cost}) {
        s1::put(dir / "tight.jots",change(n));
        if (n == s1cost) check(verified(dir,"tight.jots",n) == n, "Stage 1 exact budget");
        else s1::run(dir / s3::compiler,{"tight.jots","--verify"},8,"ERROR 8\n");
    }
    const auto unbounded = s4::change(src,kind == Kind::Rigid ? "  req proof.size(N <= 65536)\n" : "  req proof.size(N <= 4096)\n","");
    const auto bad = certify_unit(parse(unbounded),obj.code);
    check(!bad.verified && reports(bad,"wcet.unbounded_loop"),name + " unbounded wave.for");
    s1::put(dir / "unbounded.jots",unbounded);
    s1::run(dir / s3::compiler,{"unbounded.jots","--verify"},8,"ERROR 8\n");
    const auto exe = require(ExecutableUnit::load(obj.code,cert,obj.abi,ic.contract.min_align));
    const Library25 lib(dir / (name+s4::suffix));
    parity({lib,"jot_"+name,exe},ir,kind,cert);
}
}  // namespace phase41

void test_phase_4_1_realtime(const fs::path& dir) {
    phase41::scale(dir);
    phase41::gated_scale(dir);
    phase41::runtime();
    phase41::contracts(dir);
    phase41::unknown_bounds(dir);
    phase41::entry_loops();
    phase41::disclosure("rt_audio_biquad_f32");
    phase41::target(dir,"rt_pid_control_f32",phase41::Kind::Pid);
    phase41::target(dir,"rt_rigid_step_f32",phase41::Kind::Rigid);
    phase41::target(dir,"rt_audio_biquad_f32",phase41::Kind::Audio);
}

template<class Expect>
void review_phase_4_1(const fs::path& dir, Expect expect) {
    using s4::U;
    X64Policy pol;
    pol.rt.wcet_budget = kWcetMaxBudget;
    const auto raw = [&](Bytes code, U cycles, const char* what) {
        const auto c = verify_x64(code,{},pol);
        expect(c.wcet_upper_cycles == cycles && (cycles <= kWcetMaxBudget ? c.verified :
               !c.verified && reports(c,"wcet.budget_exceeded")),what);
    };
    // test rcx,rcx ; jz multiply ; nop ; jmp done ; imul rax,rcx ; ret
    raw({0x48,0x85,0xc9,0x74,3,0x90,0xeb,4,0x48,0x0f,0xaf,0xc1,0xc3},7,"4.1 diamond 2 + max(2,4) + 1");
    raw({0x48,0x8b,0x01,0xc3},6,"4.1 scalar memory cost");
    raw({0xc5,0xfc,0x51,0x01,0xc5,0xf8,0x77,0xc3},25,"4.1 vsqrtps memory, vzeroupper and ret");
    // mov ecx,outer ; mov edx,inner ; dec rdx ; jnz ; dec rcx ; jnz ; ret
    Bytes loops{0xb9,3,0,0,0,0xba,2,0,0,0,0x48,0xff,0xca,0x75,0xfb,0x48,0xff,0xc9,0x75,0xf1,0xc3};
    raw(loops,23,"4.1 nested countdown 1 + 3*(1+2*2+2) + 1");
    for (size_t i : {1,6}) std::fill_n(loops.begin()+i,4,uint8_t(255));
    raw(loops,UINT64_MAX,"4.1 nested multiplication saturates");
    // Both loop bounds fit separately. Their product times the body cost does not.
    const auto nested = s4::change(format_jots(op_ir("","","u64",R"(  %z:u64 = const.u64(0)
  %b:u64 = const.u64(4294967295)
  wave.for %i = 0 to %b step 1 iter(%a = %z) -> (%s) {
    proof.terminates(steps = 4294967295)
    proof.affine_bounds(%i < %b)
    wave.for %j = 0 to %b step 1 iter(%k = %a) -> (%q) {
      proof.terminates(steps = 4294967295)
      proof.affine_bounds(%j < %b)
      %next:u64 = iadd(%k, %j)
      wave.yield(%next)
    }
    wave.yield(%q)
  }
  wave.return(%s))","region<u8,1>")),"req proof.size(N <= u64_max / 32)","req proof.wcet_cycles(1000000000000)");
    const auto large = parse(nested);
    const auto overflow = certify_unit(large,require(compile_unit(large)).code);
    expect(!overflow.verified && reports(overflow,"wcet.budget_exceeded") && overflow.wcet_upper_cycles == UINT64_MAX,
           "4.1 nested source saturates in Stage 0");
    expect(s4::Probes{dir}.reject(nested,8),"4.1 nested source saturates in Stage 1");

    // A leaf above the inlining threshold is called twice. Changing
    // one xor to mul costs 3 per call.
    auto dag = s4::change(phase41::module(2),"  ensures","  req proof.wcet_cycles(10000)\n  ensures");
    dag = s4::change(dag,"leaf_1()","leaf_1(x:u64, y:u64)");
    std::string chain = "  %r0:u64 = bit.xor(x, y)\n";
    for (int i = 1; i <= 22; ++i)
        chain += std::format("  %r{}:u64 = {}(%r{}, y)\n",i,i%2 ? "iadd" : "bit.xor",i-1);
    dag = s4::change(dag,"  %v:u64 = const.u64(1)\n  wave.return(%v)",chain+"  wave.return(%r22)");
    dag = s4::change(dag,"  %v:u64 = const.u64(2)",R"(  %x:u64 = const.u64(3)
  %y:u64 = const.u64(7)
  %a:u64 = call.direct(leaf_1, %x, %y)
  %v:u64 = call.direct(leaf_1, %a, %x))");
    dag = s4::change(dag,"max_depth=1","max_depth=2");
    dag = s4::change(dag,"@fn leaf_2() -> u64 {\n  proof.stack_bound(64)","@fn leaf_2() -> u64 {\n  proof.stack_bound(256)");
    const auto costs = [&](const std::string& src) {
        const auto ir = parse(src);
        const auto cert = certify_unit(ir,require(compile_unit(ir)).code);
        check(cert.verified && cert.call_graph_depth == 2,"4.1 call DAG certificate");
        s1::put(dir / "dag41.jots",src);
        return std::pair{cert.wcet_upper_cycles,phase41::verified(dir,"dag41.jots",10000)};
    };
    const auto add = costs(dag), mul = costs(s4::change(dag,"bit.xor(x, y)","imul(x, y)"));
    expect(mul.first == add.first+6,"4.1 Stage 0 charges the leaf at both call sites");
    expect(mul.second == add.second+6,"4.1 Stage 1 charges the leaf at both call sites");

    for (const std::string name : {"rt_pid_control_f32","rt_rigid_step_f32","rt_audio_biquad_f32"}) {
        const auto src = file25(dir / (name+".jots"));
        const auto ir = parse(src);
        const auto obj = require(compile_unit(ir));
        const auto cert = certify_unit(ir,obj.code);
        for (int field : {0,1,2,3}) {
            auto c = cert;
            if (!field) ++c.wcet_upper_cycles;
            if (field == 1) ++c.rt.wcet_budget;
            if (field == 2) c.rt.zero_alloc = false;
            if (field == 3) ++c.rt.arg_max.at(0);
            expect(!certificate_intact(c),"4.1 digest binds cost, budget, zero_alloc and argument bounds");
        }
        const auto inspect = [&](const s5::Ins& ins, const std::string& fmt) {
            const auto what = "4.1 " + name + " " + fmt;
            expect(std::ranges::none_of(ins,[](const auto& x){return x.vex && x.L && x.mem && x.m.base == 4;}),
                   (what+" zero YMM spills").c_str());
            size_t loops_seen = 0;
            bool straight = true;
            for (const auto& back : ins) {
                if (back.target < 0 || size_t(back.target) >= back.offset) continue;
                ++loops_seen;
                bool arithmetic = false;
                for (const auto& x : ins) if (x.offset >= size_t(back.target) && x.offset < back.offset) {
                    straight &= x.target < 0;
                    arithmetic |= x.vex && (x.L || name == "rt_audio_biquad_f32");
                }
                straight &= arithmetic;
            }
            expect(loops_seen && straight,(what+" branchless arithmetic to latch").c_str());
            if (name == "rt_rigid_step_f32")
                expect(std::ranges::count_if(ins,[](const auto& x){return x.vex && x.L && x.opc == 0xc2 && x.imm == 0x11;}) >= 4,
                       (what+" ordered quiet float comparisons").c_str());
        };
        inspect(require(hv::recover_operands(obj.code,cert.listing)),"Stage 0");
        for (bool win : {true,false}) inspect(s5::instructions(dir,name,win),win ? "DLL" : "SO");
    }
}

// 42. The verifier tests below use hand-written PTX, independent of the emitter.
namespace phase42 {
using Arg = PtxEmuArg;
using Floats = std::vector<float>;
using Dims = std::array<uint32_t,3>;
const fs::path root = fs::path(__FILE__).parent_path().parent_path();

std::string module(std::string_view body, std::string_view block = "32,1,1", std::string_view params = "") {
    return std::format(".version 7.0\n.target sm_75\n.address_size 64\n.visible .entry jot_qa({})\n.maxntid {}\n{{\n{}\n}}\n",
                       params,block,body);
}

bool rejected(const PtxCertificate& c, std::string_view code) {
    return !c.verified && std::ranges::any_of(c.diagnostics,[&](const auto& d){ return d.code == code; });
}

constexpr std::string_view regs = ".reg .pred %p; .reg .u32 %r<4>; .reg .u64 %d<2>; ";
constexpr std::string_view tid = "mov.u32 %r0,%tid.x; setp.eq.u32 %p,%r0,0; ";
constexpr std::string_view ptr = ".param .u64 addr";
constexpr PtxLaunchDims warp{{1,1,1},{32,1,1},1024};

void verifier() {
    const auto tcb = file25(root / "src/jot_ptx_tcb.hpp");
    check(tcb.contains("#include \"jot_ir.hpp\"") && tcb.contains("#include \"jot_tcb.hpp\"") &&
          !tcb.contains("#include \"jot_ptx_compiler.hpp\"") && !tcb.contains("compile_ptx_unit("), "PTX verifier isolation");
    const auto bad = [](std::string_view body, std::string_view code) {
        const auto c = verify_ptx_kernel(module(std::string(regs) + std::string(body) + " ret;"));
        check(rejected(c,code),std::format("expected {} for {}",code,body));
    };
    for (auto op : {"trap;", "brkpt;", "exit;", "mov.u32 %r0,1; /* ret; */ trap;"}) bad(op,"gpu.hazard_trap");
    for (auto op : {"vprintf;", "malloc;", "free;", "call f;", "call.uni ( %r0 ), vprintf, ( %d0 );"})
        bad(op,"gpu.hazard_syscall");
    for (auto op : {"brx.idx %r0, table;", "bra %r0;", "bra missing;"}) bad(op,"gpu.hazard_indirect_branch");
    bad(".local .u32 scratch[4];","gpu.hazard_local_memory");
    bad("mov.u32 %r4,1;","gpu.undeclared_register");
    for (auto op : {"add.u32 %r0,1;", "add.f17 %r0,1,2;", "ld.global.u32 %r0,%d0;", "bar.sync 1;"})
        bad(op,"gpu.illegal_instruction");
    bad("/* unterminated","gpu.malformed");
    check(rejected(verify_ptx_kernel(module("membar.cta;")),"gpu.malformed"),"missing ret");
    const auto valid = module("// trap; exit;\n/* brkpt; */ membar.cta; bar.sync 0; ret;");
    const auto c = verify_ptx_kernel(valid);
    check(c.verified && c.inst_count == 3 && c.barrier_count == 1 && c.barrier_uniform && c.wcet_bounded &&
          c.wcet_upper_cycles > 1, "comments, multiple instructions and uniform barrier");
    PtxPolicy policy;
    policy.max_wcet_cycles = c.wcet_upper_cycles;
    check(verify_ptx_kernel(valid,policy).verified,"inclusive WCET budget");
    --policy.max_wcet_cycles;
    check(rejected(verify_ptx_kernel(valid,policy),"gpu.hazard_wcet_exceeded"),"one cycle over budget");
    policy.max_wcet_cycles = 100000;
    const auto spin = module(std::string(regs) + std::string(tid) + "L: @%p bra L; ret;");
    const auto unbounded = verify_ptx_kernel(spin,policy);
    check(rejected(unbounded,"gpu.hazard_unbounded_loop") && rejected(unbounded,"gpu.hazard_wcet_exceeded") &&
          emulate_ptx_grid(spin,warp,{}).code == "emu.watchdog","unbounded loop and dynamic step limit");
    for (auto dims : {"0,1,1", "1025,1,1", "32,33,1", "1,32,33"})
        check(rejected(verify_ptx_kernel(module("ret;",dims)),"gpu.bad_maxntid"),dims);
    check(verify_ptx_kernel(module(".reg .b32 %r<128>; .shared .u32 S[12288]; ret;","32,32,1")).verified,
          "exact register, shared and block limits");
    check(rejected(verify_ptx_kernel(module(".reg .b32 %r<129>; ret;")),"gpu.hazard_reg_limit"),"129 registers");
    bad(".shared .u32 S[12289];","gpu.hazard_shared_limit");
    bad(".shared .align 3 .u32 S[2];","gpu.hazard_shared_limit");
}

void divergence() {
    const auto divergent = [](std::string body, uint32_t by = 1) {
        const auto src = module(std::string(regs) + body,std::format("32,{},1",by));
        const auto c = verify_ptx_kernel(src);
        auto dims = warp;
        dims.block_dim[1] = by;
        check(rejected(c,"gpu.hazard_barrier_divergence") && !c.barrier_uniform &&
              emulate_ptx_grid(src,dims,{}).code == "emu.barrier_divergence",body);
    };
    for (auto tail : {"@%p bra End; bar.sync 0; End: ret;", "@%p bar.sync 0; ret;", "@%p ret; bar.sync 0; ret;",
                      "@!%p bra Join; ret; Join: bar.sync 0; ret;",
                      "@%p bra B; bar.sync 0; ret; B: bar.sync 0; ret;"})
        divergent(std::string(tid) + tail);
    divergent("mov.u32 %r0,%tid.y; setp.eq.u32 %p,%r0,0; @%p bra End; bar.sync 0; End: ret;",2);
    divergent("mov.u32 %r0,%tid.x; mov.u32 %r1,0; L: bar.sync 0; add.u32 %r1,%r1,1; "
              "setp.lt.u32 %p,%r1,%r0; @%p bra L; ret;");
    const auto data = module(std::string(regs) + "ld.param.u64 %d0,[addr]; mov.u32 %r0,%tid.x; "
        "mad.wide.u32 %d1,%r0,4,%d0; ld.global.u32 %r1,[%d1]; setp.eq.u32 %p,%r1,0; @%p bra End; bar.sync 0; End: ret;",
        "32,1,1",ptr);
    std::vector<uint32_t> values(32);
    values.front() = 1;
    check(rejected(verify_ptx_kernel(data),"gpu.hazard_barrier_divergence") &&
          emulate_ptx_grid(data,warp,{Arg::region(values)}).code == "emu.barrier_divergence","varying global data");
    const auto join = module(std::string(regs) + std::string(tid) + "@%p bra L; mov.u32 %r1,1; L: bar.sync 0; ret;");
    check(verify_ptx_kernel(join).verified && emulate_ptx_grid(join,warp,{}).barriers == 1,"reconverged barrier");
}

void memory() {
    const std::vector<uint32_t> ro{7};
    for (auto [op,code] : {std::pair{"ld.global.u32 %r0,[%d0+4];","emu.global_oob"},
                           {"st.global.u32 [%d0+4],0;","emu.global_oob"}, {"st.global.u32 [%d0],0;","emu.readonly_write"},
                           {"ld.global.u32 %r0,[%d0+1];","emu.misaligned"}}) {
        const auto src = module(std::string(regs) + "ld.param.u64 %d0,[addr]; " + op + " ret;","32,1,1",ptr);
        check(emulate_ptx_grid(src,warp,{Arg::region(ro)}).code == code,op);
    }
    for (auto op : {"ld.shared.u32 %r0,[%r1];","st.shared.u32 [%r1],0;"}) {
        const auto src = module(std::string(regs) + ".shared .u32 S[32]; mov.u32 %r1,S; add.u32 %r1,%r1,128; " + op + " ret;");
        check(emulate_ptx_grid(src,warp,{}).code == "emu.shared_oob",op);
    }
}

void bank_patterns(const std::function<void(bool,const char*)>& expect) {
    PtxPolicy strict;
    strict.require_bank_conflict_free = true;
    for (unsigned stride : {0u,1u,2u,4u,17u,32u}) {
        const auto way = stride ? std::gcd(stride,32u) : 1u;
        std::vector<std::string> offsets{
            std::format("mul.lo.u32 %r2,%r0,{}; add.u32 %r2,%r1,%r2;",4*stride),
            std::format("mad.lo.u32 %r2,%r0,{},%r1;",4*stride),
            std::format("mul.lo.u32 %r2,%r0,{}; shl.b32 %r2,%r2,2; add.u32 %r2,%r1,%r2;",stride)};
        if (std::has_single_bit(stride))
            offsets.push_back(std::format("shl.b32 %r2,%r0,{}; add.u32 %r2,%r1,%r2;",2+std::countr_zero(stride)));
        for (const auto& offset : offsets) for (auto op : {"ld.shared.u32 %r3,[%r2];","st.shared.u32 [%r2],%r0;"}) {
            const auto src = module(std::string(regs) + ".shared .u32 S[1024]; mov.u32 %r0,%tid.x; mov.u32 %r1,S; " +
                                    offset + " " + op + " ret;");
            const auto advisory = verify_ptx_kernel(src), enforced = verify_ptx_kernel(src,strict);
            expect(advisory.verified && advisory.worst_bank_conflict_way == way && advisory.bank_conflict_free == (way == 1) &&
                   enforced.worst_bank_conflict_way == way && (way == 1 ? enforced.verified : rejected(enforced,"gpu.hazard_bank_conflict")),
                   std::format("4.2 {}-way {} {}",way,offset,op).c_str());
        }
    }
}

void cli(const fs::path& dir, const UnitIR& ir, const PtxBuildResult& b) {
    const auto canonical = format_jots(ir);
    const auto bytes = serialize_jotb(ir);
    const auto decoded = require(deserialize_jotb(bytes));
    check(format_jots(decoded) == canonical && serialize_jotb(decoded) == bytes && merkle_root(decoded) == b.ir_root,
          b.unit + " .jots/.jotb bijection");
    s1::put(dir/"qa42.jots","\n" + canonical);
    for (int i = 0; i < 2; ++i) {
        const auto [rc,out] = review_cli_json(dir,L"jot.exe fmt qa42.jots");
        check(!rc && out == canonical,b.unit + " fmt idempotency");
        s1::put(dir/"qa42.jots",out);
    }
    const auto [rc,view] = review_cli_json(dir,L"jot.exe view qa42.jots --arch ptx --format json");
    check(!rc && view.contains("jot.view.ptx/1") && view.contains(to_hex(b.cert.cert_digest)) &&
          view.contains("\"barrier_uniform\":\"PASS\"") && view.contains("\"provenance\":[{") &&
          view.contains(std::format("\"bank_way\":{}",b.cert.worst_bank_conflict_way)) && view.contains(b.entry),
          b.unit + " PTX view");
    for (const auto& tile : b.cert.shared) check(view.contains("\"name\":\""+tile.name+"\""),"projected shared tile");
    const auto [status,verification] = review_cli_json(dir,b.gpu_native ? L"jot.exe verify qa42.jots" : L"jot.exe verify qa42.jots --arch ptx");
    check(!status && verification.contains("JOT-PTX-CERT/1 VERIFIED") && verification.contains(to_hex(b.cert.cert_digest)),
          b.unit + " CLI verification");
    for (const std::string sm : {"sm_75","sm_86"}) {
        const auto art = require(aot::emit_ptx(ir,PtxBuildOptions{sm}));
        const auto body = ptx_artifact_body(art.text);
        check(art.text.starts_with("// JOT-PTX-CERT/1 VERIFIED") && art.text.contains("target="+sm) &&
              art.text.contains(to_hex(art.build.cert.cert_digest)) && body && body->contains(".target "+sm) &&
              ptx_certificate_binds(art.build.cert,*body) && verify_ptx_kernel(ir,*body).cert_digest == art.build.cert.cert_digest,
              b.unit + " certified artifact " + sm);
        for (auto output : {L"qa42a.ptx",L"qa42b.ptx"}) {
            const auto command = L"jot.exe build qa42.jots --format ptx --sm " + std::wstring(sm.begin(),sm.end()) + L" -o " + output;
            s1::put(dir/output,"stale");
            check(!review_cli_json(dir,command).first && file25(dir/output) == art.text,b.unit + " build bytes " + sm);
        }
    }
}

Floats samples(size_t n, unsigned seed) {
    std::mt19937 gen(seed);
    Floats v(n);
    for (auto& x : v) x = float(int(gen()%2001)-1000)/997.f;
    return v;
}

bool same(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size_bytes()));
}

// Snapshot all inputs on the device before running the emulator. Compare every byte,
// including read-only inputs and the unused tail of BlockOut, after the live launch.
struct Runner {
    const PtxBuildResult& build;
    const CudaKernel* kernel;

    void run(std::initializer_list<Arg> args, Dims grid) const {
        const auto dims = require(ptx_launch_dims(build,args));
        check(dims.grid_dim == grid && dims.block_dim == build.cert.block_dim,build.unit + " grid and block");
        std::vector<CudaBuffer<float>> buffers;
        std::vector<CudaArg> gpu;
        if (kernel) for (const auto& a : args) {
            if (a.kind == Arg::Kind::Region) {
                buffers.push_back(require(CudaBuffer<float>::from({static_cast<const float*>(a.data),a.bytes/sizeof(float)})));
                gpu.push_back(CudaArg::buffer(buffers.back()));
            } else if (a.kind == Arg::Kind::F32) gpu.push_back(CudaArg::f32(std::bit_cast<float>(uint32_t(a.bits))));
            else gpu.push_back(CudaArg::u64(a.bits));
        }
        const auto r = emulate_ptx_grid(build.cert,build.ptx,dims,std::span(args.begin(),args.size()));
        check(r.ok && r.ctas == uint64_t(grid[0])*grid[1]*grid[2] && (r.steps == 0) == (r.ctas == 0),
              build.unit + " " + r.code + " " + r.message);
        if (!kernel) return;
        const auto live = require(ptx_launch_dims(build,std::span<const CudaArg>(gpu)));
        check(live.grid_dim == grid && live.block_dim == dims.block_dim,"CUDA launch geometry");
        require(kernel->launch(live,gpu));
        size_t index = 0;
        for (const auto& a : args) if (a.kind == Arg::Kind::Region) {
            Floats device(a.bytes/sizeof(float));
            require(buffers[index++].download(device));
            // ex2.approx (fp.mode(bounded_reassoc) fexp.fast) is within 2 ulp of the emulator's model, not bit-identical
            const std::span<const float> emu{static_cast<const float*>(a.data),device.size()};
            bool close = true;
            for (size_t i = 0; i < device.size(); ++i) close &= std::abs(double(device[i])-double(emu[i])) <= 1e-5;
            check(build.ptx.contains("ex2.approx") ? close : same(device,emu),
                  std::format("{} live vs emulator, region {}",build.unit,index));
        }
    }
};

void gemm(const Runner& run) {
    for (auto [m,n,k] : {Dims{0,0,0}, {0,19,23}, {17,0,23}, {3,5,0}, {1,1,1}, {17,19,23}, {32,32,32}}) {
        const auto a = samples(m*k,7), b = samples(k*n,12);
        Floats c(m*n,-999.f), ref(m*n);
        for (size_t i = 0; i < m; ++i) for (size_t j = 0; j < n; ++j)
            for (size_t l = 0; l < k; ++l) ref[i*n+j] = std::fma(a[i*k+l],b[l*n+j],ref[i*n+j]);
        run.run({Arg::u64(m),Arg::u64(n),Arg::u64(k),Arg::region(a),Arg::region(b),Arg::region(c)},
                {(n+63)/64,(m+63)/64,1});
        check(same(c,ref),std::format("GEMM {}x{}x{}",m,n,k));
    }
}

void attention(const Runner& run) {
    for (auto [rows,keys,d] : {Dims{0,0,0}, {0,1,32}, {1,0,32}, {1,1,32}, {4,37,32}, {5,33,47}, {8,64,64}}) {
        const auto q = samples(rows*d,1), k = samples(keys*d,2), v = samples(keys*d,3);
        Floats o(rows*d,-999.f);
        run.run({Arg::u64(rows),Arg::u64(keys),Arg::u64(d),Arg::region(q),Arg::region(k),Arg::region(v),Arg::region(o)},
                {(rows+3)/4,1,1});
        // Independent dense, double precision softmax, without the online recurrence.
        for (size_t i = 0; i < rows; ++i) {
            std::vector<double> score(keys);
            for (size_t j = 0; j < keys; ++j) {
                for (size_t x = 0; x < d; ++x) score[j] += double(q[i*d+x])*k[j*d+x];
                score[j] /= std::sqrt(double(d));
            }
            const double peak = keys ? std::ranges::max(score) : 0.;
            double sum = 0.;
            for (auto& x : score) { x = std::exp(x-peak); sum += x; }
            for (size_t x = 0; x < d; ++x) {
                double ref = 0.;
                for (size_t j = 0; j < keys; ++j) ref += score[j]*v[j*d+x];
                if (keys) ref /= sum;
                check(std::abs(o[i*d+x]-ref) <= 2.e-6,std::format("attention {}x{}x{} [{},{}]",rows,keys,d,i,x));
            }
        }
    }
}

float tree(std::array<float,32> lanes) {
    for (size_t step = 16; step; step /= 2)
        for (size_t i = 0; i < step; ++i) lanes[i] += lanes[i+step];
    return lanes[0];
}

void reduction(const Runner& run) {
    for (uint32_t n : {0,1,31,32,33,255,256,257,513,1024}) {
        const auto x = samples(n,41);
        Floats y(n,-999.f), ref = y;
        const auto at = [&](size_t i) { return i < n ? x[i] : 0.f; };
        for (size_t base = 0; base < n; base += 1024) {
            std::array<float,32> partial{};
            for (size_t w = 0; w < 8; ++w) {
                std::array<float,32> lanes{};
                const size_t start = base+32*w;
                for (size_t l = 0; l < 32; ++l) lanes[l] = ((at(start+l)+at(start+l+256))+at(start+l+512))+at(start+l+768);
                partial[w] = tree(lanes);
            }
            ref[base/1024] = tree(partial);
        }
        run.run({Arg::u64(n),Arg::region(x),Arg::region(y)},{(n+1023)/1024,1,1});
        check(same(y,ref),std::format("block reduction and untouched tail N={}",n));
    }
}

void linear(const Runner& run) {
    const auto& unit = run.build.unit;
    for (uint32_t n : {0,1,7,8,31,255,256,257,513,1024}) {
        const Dims grid{(n+255)/256,1,1};
        if (unit == "axpy_f32" || unit == "triad_nt_f32") {
            const auto x = samples(n,5), y = samples(n,6);
            const float scale = -.732f;
            Floats ref(n), result = y;
            for (size_t i = 0; i < n; ++i) ref[i] = std::fma(scale,x[i],y[i]);
            if (unit == "axpy_f32")
                run.run({Arg::u64(n),Arg::region(x),Arg::region(result),Arg::f32(scale)},grid);
            else
                run.run({Arg::u64(n),Arg::region(result),Arg::region(y),Arg::region(x),Arg::f32(scale)},grid);
            check(same(result,ref),std::format("{} N={}",unit,n));
        } else {
            const bool pid = unit == "rt_pid_control_f32";
            const auto kind = pid ? phase41::Kind::Pid : phase41::Kind::Rigid;
            auto data = phase41::initial(kind,n), ref = data;
            auto region = [&](size_t j) {
                auto s = std::span<float>(data[j]).first(data[j].size()-8);
                return (pid ? j < 3 : j == 4) ? Arg::region(std::span<const float>(s)) : Arg::region(s);
            };
            for (int frame = 0; frame < 3; ++frame) {
                phase41::oracle(kind,n,ref);
                run.run({Arg::u64(n),region(0),region(1),region(2),region(3),region(4)},grid);
                for (size_t j = 0; j < data.size(); ++j)
                    check(same(data[j],ref[j]),std::format("{} N={} frame {} region {}",unit,n,frame,j));
            }
        }
    }
}

void refused(const PtxBuildResult& b) {
    const auto reject = [&](const PtxCertificate& c, const std::string& text, std::string_view code) {
        const auto k = CudaKernel::load_verified_ptx(c,text,b.policy);
        check(!k && k.error().starts_with(code) && emulate_ptx_grid(c,text,warp,{}).code == "emu.unverified",code);
    };
    auto c = b.cert;
    c.verified = false;
    reject(c,b.ptx,"cuda.refused_unverified");
    reject(b.cert,b.ptx + "\n","cuda.refused_digest_mismatch");
    c = b.cert;
    c.cert_digest[0] ^= 1;
    reject(c,b.ptx,"cuda.refused_tampered");
    c = b.cert;
    ++c.reg_count;
    c.cert_digest = compute_ptx_cert_digest(c);
    const auto fresh = CudaKernel::load_verified_ptx(c,b.ptx,b.policy);
    check(!fresh && fresh.error().starts_with("cuda.refused_digest_mismatch"),"CUDA checks fresh TCB result");
}

void launch_contract(const CudaKernel& k, Dims block) {
    auto buf = require(CudaBuffer<float>::create(8));
    const auto p = CudaArg::buffer(buf);
    // Argument validation must precede even the empty-grid fast path. No invalid work reaches hardware.
    PtxLaunchDims dims{{0,1,1},block};
    std::array args{CudaArg::u64(8),p,p,p,p,p};
    const auto reject = [&](std::string_view code) {
        const auto r = k.launch(dims,args);
        check(!r && r.error().starts_with(code),code);
    };
    require(k.launch(dims,args));
    args[0] = CudaArg::u64(16777217);
    reject("cuda.contract_violation");
    args[0] = CudaArg::u32(8);
    reject("cuda.bad_args");
    args[0] = CudaArg::u64(8);
    for (size_t i = 1; i < args.size(); ++i) {
        args[i] = CudaArg::buffer(buf,1);
        reject("cuda.region_too_small");
        args[i] = p;
    }
    check(!k.launch(dims,std::span(args).first(5)),"wrong argument count");
    dims.block_dim = {128,2,1};
    reject("cuda.bad_launch");
}

void bridge(const CudaKernel& k, Dims block) {
    using Frame = std::array<float,33>;
    const auto x = samples(33,57);
    for (unsigned pass = 0; pass < 3; ++pass) {
        Frame ref{};
        ref.fill(float(pass)+.25f);
        auto b = require(GpuRtBridge<Frame>::create(ref));
        auto src = require(CudaBuffer<float>::from(x));
        auto dev = std::move(src);
        check(!src.ptr() && !src.size() && dev.ptr() && b.stream() && b.frame_ptr() &&
              !b.acquire_latest() && b.read_slot() == ref,"bridge initial state and buffer ownership");
        for (unsigned frame = 1; frame <= 12; ++frame) {
            const float scale = float(frame)/13.f;
            const auto ms = require(b.step([&](cu::CUstream stream, cu::CUdeviceptr out) {
                return k.launch({{1,1,1},block},{CudaArg::u64(x.size()),CudaArg::buffer(dev),
                                 CudaArg::ptr(out,sizeof(Frame)),CudaArg::f32(scale)},stream);
            }));
            for (size_t i = 0; i < x.size(); ++i) ref[i] = std::fma(scale,x[i],ref[i]);
            check(std::isfinite(ms) && ms >= 0 && b.published() == frame,"event timing and publication count");
            if (frame%3 != 1) check(b.acquire_latest() && same(b.read_slot(),ref) && !b.acquire_latest(),"latest complete frame");
        }
        const auto failed = b.step([](cu::CUstream,cu::CUdeviceptr) -> std::expected<void,std::string> {
            return std::unexpected("enqueue failed");
        });
        check(!failed && failed.error() == "enqueue failed" && b.published() == 12 && !b.acquire_latest(),"failed frame not published");
    } // Destroy and reacquire the stream, events, pinned and device buffers on each pass.
}

UnitIR unit_ir(const std::string& name) {
    return parse(file25(root/(name == "axpy_f32" ? "examples" : "kernels")/(name+".jots")));
}

void exercise(const fs::path& dir, const std::string& name) {
    const auto ir = unit_ir(name);
    const auto b = require(compile_ptx_unit(ir));
    const auto cert = verify_ptx_kernel(ir,b.ptx);
    const bool native = name.starts_with("gpu_");
    check(b.gpu_native == native && cert.verified && cert.schema == "JOT-PTX-CERT/1" && cert.unit == name &&
          cert.cert_digest == b.cert.cert_digest && cert.ir_root == merkle_root(ir) && cert.target_sm == "sm_75" &&
          ptx_certificate_binds(cert,b.ptx) && cert.reg_count && cert.inst_count && cert.barrier_uniform &&
          cert.reg_count <= b.policy.max_regs && cert.param_count == b.params.size() && !b.provenance.empty(),name+" PTX certificate");
    const bool gem = name == "gpu_gemm_f32", flash = name == "gpu_flash_attn_f32", reduce = name == "gpu_reduce_sum_f32";
    const Dims block = gem ? Dims{16,16,1} : flash ? Dims{32,4,1} : Dims{256,1,1};
    const unsigned bytes = gem ? 8512 : flash ? 16384 : reduce ? 128 : 0;
    check(cert.block_dim == block && cert.shared_bytes == bytes && cert.barrier_count == (reduce ? 1u : bytes ? 2u : 0u) &&
          cert.shfl_count == (flash ? 5u : reduce ? 10u : 0u) && cert.worst_bank_conflict_way == unsigned(bytes != 0) &&
          cert.require_bank_conflict_free == (bytes != 0),name+" CTA resources and collectives");
    if (name == "gpu_rigid_step_f32")
        check(cert.wcet_bounded && cert.wcet_budget_cycles == 16000 && cert.wcet_upper_cycles <= 16000,"GPU rigid WCET");
    cli(dir,ir,b);
    refused(b);
    auto k = CudaKernel::load_verified_ptx(b);
    if (CudaDriver::instance().available()) {
        if (!k) throw std::runtime_error(name+" "+k.error());
        if (name == "gpu_rigid_step_f32") launch_contract(*k,block);
        if (name == "axpy_f32") bridge(*k,block);
    } else {
        check(!k && k.error().starts_with("cuda.unavailable"),"CPU fallback after certificate checks");
    }
    const Runner runner{b,k ? &*k : nullptr};
    if (gem) gemm(runner);
    else if (flash) attention(runner);
    else if (reduce) reduction(runner);
    else linear(runner);
}
}  // namespace phase42

void test_phase_4_2_gpu_ptx(const fs::path& dir) {
    phase42::verifier();
    phase42::divergence();
    phase42::memory();
    const auto& driver = CudaDriver::instance();
    std::printf("[4.2] CUDA: %s\n",driver.available() ? driver.device().name.c_str() : driver.status().c_str());
    if (driver.available()) {
        const auto& info = driver.device();
        check(!info.name.empty() && info.sm_count > 0 && info.warp_size == 32 && info.total_mem &&
              info.max_threads_per_block >= 256 && info.max_shared_per_block >= 16384,"CUDA device metadata");
    } else {
        check(!driver.status().empty() && !CudaBuffer<float>::create(1) && !CudaPinned<float>::create(1) &&
              !CudaStream::create() && !CudaEvent::create() && !GpuRtBridge<float>::create(),"unavailable CUDA resources");
    }
    for (auto name : {"gpu_gemm_f32","gpu_flash_attn_f32","gpu_rigid_step_f32","gpu_reduce_sum_f32",
                      "axpy_f32","rt_pid_control_f32","rt_rigid_step_f32","triad_nt_f32"})
        phase42::exercise(dir,name);
}

template<class Expect>
void review_phase_4_2(Expect expect) {
    using namespace phase42;
    bank_patterns(expect);
    const auto plain = module("ret;");
    for (auto [from,to] : {std::pair{"7.0","6.0"},{"sm_75","sm_50"},{"64","32"}})
        expect(rejected(verify_ptx_kernel(s4::change(plain,from,to)),"gpu.bad_header"),"4.2 bad PTX header");
    expect(!verify_ptx_kernel(s4::change(plain,".maxntid 32,1,1","")).verified,"4.2 missing block");
    expect(!verify_ptx_kernel(plain+".visible .entry jot_other() .maxntid 1,1,1 { ret; }").verified,"4.2 multiple entries");
    PtxPolicy policy;
    policy.param_types = {".f32"};
    expect(rejected(verify_ptx_kernel(module("ret;","32,1,1",ptr),policy),"gpu.bad_entry"),"4.2 wrong signature");
    policy.param_types.clear();
    policy.max_shared_bytes = 15;
    policy.max_regs = 2;
    expect(rejected(verify_ptx_kernel(module(".shared .u32 S[4]; ret;"),policy),"gpu.hazard_shared_limit"),"4.2 custom shared budget");
    expect(rejected(verify_ptx_kernel(module(".reg .u32 %r<3>; ret;"),policy),"gpu.hazard_reg_limit"),"4.2 custom register budget");
    for (auto bad : {"mov.u64 %r1,1;", "add.u64 %p,%r0,1;", "ld.shared.u32 %r1,[S+256];", "st.shared.u32 [S-4],0;"}) {
        const auto text = module(std::string(regs)+".shared .u32 S[64]; mov.u32 %r0,%tid.x; "+bad+" ret;");
        expect(!verify_ptx_kernel(text).verified,std::format("4.2 reject {}",bad).c_str());
    }

    // Each side is a broadcast on its own. After the merge, words 0 and 32 alias bank 0.
    PtxPolicy strict;
    strict.require_bank_conflict_free = true;
    for (auto branch : {"@%p add.u32 %r1,%r1,128;", "@%p bra L; add.u32 %r1,%r1,128; L:"}) {
        const auto text = module(std::string(regs)+".shared .u32 S[64]; mov.u32 %r0,%tid.x; mov.u32 %r1,S; "
                                 "setp.lt.u32 %p,%r0,16; "+branch+" ld.shared.u32 %r2,[%r1]; ret;");
        expect(rejected(verify_ptx_kernel(text,strict),"gpu.hazard_bank_conflict"),branch);
    }

    // Each diamond turns the last guard into an implicit input of the next guard.
    std::string deep = std::string(regs)+std::string(tid);
    for (unsigned i = 0; i < 65; ++i)
        deep += std::format("mov.u32 %r1,0; @!%p bra L{}; mov.u32 %r1,1; L{}: setp.eq.u32 %p,%r1,1;\n",i,i);
    const auto divergent = module(deep+"@%p bra Done; bar.sync 0; Done: ret;");
    expect(emulate_ptx_grid(divergent,warp,{}).code == "emu.barrier_divergence" &&
           rejected(verify_ptx_kernel(divergent),"gpu.hazard_barrier_divergence"),"4.2 barrier taint past 64 joins");

    PtxPolicy budget;
    budget.max_wcet_cycles = 100000;
    // Two entries into a cycle. Separately, a post-increment loop first hits zero on wraparound.
    for (auto loop : {"@%p bra B; A: bra B; B: @%p bra A;",
                      "mov.u32 %r1,0; L: add.u32 %r1,%r1,1; setp.ne.u32 %p,%r1,0; @%p bra L;"}) {
        const auto text = module(std::string(regs)+std::string(tid)+loop+" ret;");
        const auto cert = verify_ptx_kernel(text,budget);
        expect(emulate_ptx_grid(text,warp,{}).code == "emu.watchdog" && !cert.verified &&
               (rejected(cert,"gpu.hazard_wcet_exceeded") || rejected(cert,"gpu.hazard_unbounded_loop")),loop);
    }

    // Full member mask, two 16-lane segments. Lane 16 must read 17, not itself.
    const auto down = module(std::string(regs)+"mov.u32 %r0,%tid.x; shfl.sync.down.b32 %r1,%r0,1,0x100f,0xffffffff; "
                             "ld.param.u64 %d0,[addr]; mad.wide.u32 %d1,%r0,4,%d0; st.global.u32 [%d1],%r1; ret;","32,1,1",ptr);
    std::vector<uint32_t> out(32);
    const auto emu = emulate_ptx_grid(down,warp,{Arg::region(out)});
    bool correct = verify_ptx_kernel(down).verified && emu.ok && emu.shuffles == 1;
    for (uint32_t i = 0; i < 32; ++i) correct &= out[i] == (i%16 == 15 ? i : i+1);
    expect(correct,"4.2 segmented shfl.sync.down");

    const auto reduce = format_jots(unit_ir("gpu_reduce_sum_f32"));
    const auto small = compile_ptx_unit(parse(s4::change(reduce,"WarpSums, f32, 32","WarpSums, f32, 31")));
    expect(!small && small.error().contains("gpu.shared_bounds"),"4.2 static shared index proof");
    const auto rigid = require(compile_ptx_unit(unit_ir("gpu_rigid_step_f32")));
    auto limit = rigid.policy;
    limit.max_wcet_cycles = rigid.cert.wcet_upper_cycles-1;
    expect(rejected(verify_ptx_kernel(rigid.ptx,limit),"gpu.hazard_wcet_exceeded"),"4.2 rigid one cycle over budget");
    if (CudaDriver::instance().available()) {
        // No launch work: test whether changing metadata can silently relax proof.size.
        for (bool clear : {false,true}) {
            auto modified = rigid;
            if (clear) modified.params.clear();
            else modified.params[0].max_value = UINT64_MAX;
            const auto k = CudaKernel::load_verified_ptx(modified);
            const auto p = CudaArg::ptr(0);
            expect(!k || !k->launch({{0,1,1},rigid.block},{CudaArg::u64(16777217),p,p,p,p,p}),
                   clear ? "4.2 dropped CUDA contract" : "4.2 altered CUDA scalar bound");
        }
    }
}

// 43. Phase 4.2.5. Decode independently, and keep adversarial machine words out of native execution.
namespace phase425 {
using phase42::Arg;
using phase42::Dims;
using phase42::Floats;

bool rejected(const Arm64Certificate& c, std::string_view code) {
    return !c.verified && std::ranges::any_of(c.diagnostics,[&](const auto& d){ return d.code == code; });
}

Arm64Certificate words(std::initializer_list<uint32_t> code, const Arm64VerifyPolicy& policy) {
    return verify_arm64_machine_code(arm_bytes(code.begin(),code.size()),{},policy);
}

void realtime(const fs::path& dir) {
    for (const std::string name : {"rt_pid_control_f32","rt_rigid_step_f32","rt_audio_biquad_f32"}) {
        const auto src = file25(dir/(name+".jots"));
        const auto ir = parse(src);
        const auto u = require(compile_arm64_unit(ir));
        const auto c = certified25(u,ir);
        const auto cost = c.wcet_upper_cycles, budget = c.rt.wcet_budget;
        const uint64_t limit = name == "rt_rigid_step_f32" ? 65536 : 4096;
        check(c.extended && c.rt.zero_alloc && !c.rt.granted_caps && c.rt.gpr_max[0] == limit &&
              cost > 1000 && cost <= budget && budget == verify_ir(ir).contract.wcet_budget,name+" ARM64 proof");
        s1::put(dir/"rt43.jots",src);
        const auto [rc,out] = review_cli_json(dir,L"jot.exe verify rt43.jots --arch arm64");
        check(!rc && out.contains("JOT-ARM64-CERT/2 VERIFIED") && out.contains(to_hex(c.cert_digest)) &&
              out.contains(std::format("wcet_upper={} / {} cycles (PASS)",cost,budget)),name+" ARM64 verify");
        const auto [status,view] = review_cli_json(dir,L"jot.exe view rt43.jots --arch arm64 --format json");
        check(!status && ProjectionJson{view}.valid() && view.contains("\"arm64_wcet_pass\": true") &&
              view.contains(std::format("\"arm64_wcet_upper_cycles\": {}",cost)) &&
              view.contains(std::format("\"wcet_budget_cycles\": {}",budget)),name+" ARM64 view");
        const auto prove = [](const std::string& source) {
            const auto changed = parse(source);
            return verify_arm64_unit(require(compile_arm64_unit(changed)),merkle_root(changed));
        };
        for (uint64_t n : {cost,cost-1,uint64_t(1000)}) {
            const auto t = prove(s4::change(src,std::format("wcet_cycles({})",budget),std::format("wcet_cycles({})",n)));
            check(t.rt.wcet_budget == n && t.wcet_upper_cycles == cost &&
                  (n == cost ? t.verified : rejected(t,"wcet.budget_exceeded")),name+" ARM64 inclusive WCET");
        }
        check(rejected(prove(s4::change(src,std::format("  req proof.size(N <= {})\n",limit),"")),"wcet.unbounded_loop"),
              name+" ARM64 missing proof.size");
    }

    // save/restore LR in a 16-byte frame, call the same nop/ret leaf twice. Padding is unreachable.
    // sub + str + 2*(bl + nop + ret) + ldr + add + ret = 1 + 2 + 2*4 + 2 + 1 + 1.
    Arm64VerifyPolicy p{true,true,1,16,{{"entry",0,28,true,0},{"leaf",32,8,false,0}}};
    const auto dag = [&](uint64_t budget) {
        p.rt.wcet_budget = budget;
        return words({0xd10043ff,0xf90003fe,0x94000006,0x94000005,0xf94003fe,0x910043ff,0xd65f03c0,
                      0xd503201f,0xd503201f,0xd65f03c0},p);
    };
    const auto c = dag(15);
    check(c.verified && c.call_graph && c.fn_count == 2 && c.wcet_upper_cycles == 15 &&
          rejected(dag(14),"wcet.budget_exceeded"),"ARM64 charges each BL and callee invocation");
}

void stage1(const fs::path& dir) {
    const auto src = file25(dir/s3::source);
    for (auto arena : {"Src","Work","Out"})
        check(src.contains(std::format("{}:region_mut<u64, 524288>",arena)) &&
              src.contains(std::format("arena.reserve_va({}, max_bytes = 4194304, align = 64)",arena)),"4 MiB arena");
    const auto two = file25(dir/s3::compiler), three = file25(dir/s4::third);
    check(!two.empty() && two == three && s3::digest(two) == s3::digest(three),"4.2.5 Stage 1 fixed point");

    // Place the entry and final helpers after the old limit so a truncated read cannot pass.
    auto padded = phase41::module(2047);
    check(padded.size() < 600*1024 && kMaxUnitFunctionSpans >= 2048,"Stage 1 helper capacity");
    padded.insert(0,600*1024-padded.size(),' ');
    s1::put(dir/"large43.jots",padded);
    const auto [rc,line] = s1::child(dir/s3::compiler,{"large43.jots","--verify"});
    check(!rc && line.contains(", 2048 fns, depth ") && line.contains(to_hex(merkle_root(parse(padded)))),
          "600 KiB source, 2047 helpers and entry: "+line);
    const auto image = s3::build(dir,"large43.jots","large43.so","elf-so");
    check(image == s3::build(dir,"large43.jots","third43.so","elf-so",s4::third),"large module fixed point");
#ifndef _WIN32
    const auto measure = [&](const std::string& input, const char* file, const std::string& bytes, long limit) {
        const auto kb = phase35::resident(dir,input,std::format("BUILT {} ({} B)\n",file,bytes.size()),file);
        std::printf("[4.2.5] %s peak RSS %ld KiB\n",input.c_str(),kb);
        check(kb > 0 && kb <= limit && file25(dir/file) == bytes,input+" compile RSS and image");
    };
    measure("rt_pid_control_f32.jots","kernel43.so",file25(dir/"rt_pid_control_f32.so"),768);
    measure(s3::source,"self43",two,1800);
#endif
}


void elf(const Image25& b, std::string_view fmt, const Arm64CompiledUnit& u, const Arm64Certificate& c) {
    const bool exe = fmt == "elf-exe", so = fmt == "elf-so";
    check(b.u32(0) == 0x464c457f && b.u16(4) == 0x102 && b.u16(18) == 183 && b.u32(20) == 1 &&
          b.u16(16) == (exe || so ? 3 : 1) && b.u16(52) == 64 && b.u16(58) == 64,"ELF64 AArch64");
    if (!exe) b.elf(so,true,{"jot_qa_s1","jot_qa_s1_cert_digest","jot_qa_s1_ir_root"});
    const auto sh = [&](size_t i) {
        check(i < b.u16(60),"ARM section index");
        return b.u64(40)+64*i;
    };
    std::map<std::string_view,size_t> sections;
    const auto names = b.u64(sh(b.u16(62))+24);
    for (size_t i = 1; i < b.u16(60); ++i) {
        const auto h = sh(i), type = size_t(b.u32(h+4));
        check(type != 4 && type != 9 && type != 19,"no RELA, REL or RELR relocations");
        sections.emplace(b.name(names+b.u32(h)),h);
    }
    const auto text = sections.at(".text"), note = sections.at(".note.jot.cert"), ro = sections.at(".rodata");
    const auto off = b.u64(text+24), va = b.u64(text+16), len = b.u64(text+32), n = b.u64(note+24);
    check(b.u64(text+8) == 6 && len%4 == 0 && b.u64(ro+8) == 2 && b.u32(note+4) == 7 && b.u64(note+8) == 2 &&
          b.u32(n) == 4 && b.u32(n+8) == 0x4a4f5401 && b.name(n+12) == "JOT" &&
          (b.u32(n+4)+19u)/4*4 == b.u64(note+32),"ARM64 sections and JOT note");
    const auto record = b.bytes.substr(n+16,b.u32(n+4));
    const auto hash = record.find("record_sha256=");
    check(record.starts_with("JOT-AOT/1\nunit=qa_s1\nsymbol=jot_qa_s1\narch=arm64\n") &&
          record.contains(std::format("format={}\nc_abi=aapcs64\ncert_schema=JOT-ARM64-CERT/2\n",fmt)) &&
          record.contains("ir_root="+to_hex(c.sha256_ir)) && record.contains("cert_digest="+to_hex(c.cert_digest)) &&
          record.contains("sha256_code="+to_hex(c.sha256_code)) && hash != record.npos &&
          record.substr(hash) == "record_sha256="+s3::digest(record.substr(0,hash))+"\n","ARM64 provenance and record hash");

    const auto sym = sections.at(so ? ".dynsym" : ".symtab"), str = b.u64(sh(b.u32(sym+40))+24);
    check(b.u64(sym+56) == 24 && (!so || b.u64(sym+32) == 4*24),"ARM64 symbol count and size");
    std::map<std::string_view,size_t> symbols;
    for (size_t i = 1; i < b.u64(sym+32)/24; ++i) {
        const auto p = b.u64(sym+24)+24*i;
        check(b.u16(p+6) != 0,"no undefined symbols");
        symbols.emplace(b.name(str+b.u32(p)),p);
    }
    const auto address = [&](const char* name, size_t section, uint8_t type) {
        const auto p = symbols.at(name), value = b.u64(p+8), size = b.u64(p+16);
        check(sh(b.u16(p+6)) == section && b.get<uint8_t>(p+4) == type && size && value >= b.u64(section+16) &&
              value-b.u64(section+16)+size <= b.u64(section+32),name);
        return value;
    };
    const auto data = [&](const char* name, const Digest& expected) {
        const auto a = address(name,ro,exe ? 1 : 17);
        check(b.u64(symbols.at(name)+16) == 32 && b.get<Digest>(b.u64(ro+24)+a-b.u64(ro+16)) == expected,name);
    };
    data("jot_qa_s1_cert_digest",c.cert_digest);
    data("jot_qa_s1_ir_root",c.sha256_ir);
    const auto entry = exe ? "__jot_body_qa_s1" : "jot_qa_s1";
    const auto body = address(entry,text,exe ? 2 : 18);
    check(body%64 == 0 && (exe || body == va) && b.u64(symbols.at(entry)+16) == u.code.size() &&
          b.bytes.substr(off+body-va,u.code.size()) == Image25(u.code).bytes,"AAPCS64 direct verified body");
    if (!exe && !so) {
        check(!b.u16(56) && !b.u64(24),"ET_REL has no entry or segments");
        return;
    }

    check(b.u16(54) == 56 && b.u16(56) == (exe ? 5 : 7),"ELF program header geometry");
    std::map<uint32_t,size_t> loads;
    bool stack = false, provenance = false, dynamic = false, relro = false;
    uint64_t end = 0;
    for (size_t i = 0; i < b.u16(56); ++i) {
        const auto p = b.u64(32)+56*i;
        const auto type = b.u32(p), flags = b.u32(p+4);
        const auto file = b.u64(p+8), addr = b.u64(p+16), bytes = b.u64(p+32);
        check(type != 3 && (flags&3) != 3,"no interpreter or W+X segment");
        if (type == 1) {
            check(loads.emplace(flags,p).second && b.u64(p+48) == 65536 && file%4096 == 0 &&
                  addr%65536 == file%65536 && addr >= end && bytes == b.u64(p+40) && file+bytes <= b.bytes.size(),
                  "disjoint PT_LOAD pages with 64 KiB congruence");
            end = (addr+bytes+65535)&~uint64_t(65535);
        }
        stack |= type == 0x6474e551 && flags == 6;
        provenance |= type == 4 && flags == 4 && file == n && bytes == b.u64(note+32);
        dynamic |= type == 2;
        if (exe && type == 2) s1::pie_dynamic(b,p,b.u64(b.u64(32)+32));
        relro |= type == 0x6474e552 && flags == 4 && so && file == b.u64(sections.at(".dynamic")+24) && b.u64(p+40) == 4096;
    }
    const auto rx = loads.at(5), r = loads.at(4);
    check(stack && provenance && dynamic && relro == so && loads.size() == (so ? 3u : 2u) && !b.u64(r+8) &&
          n+b.u64(note+32) <= b.u64(r+32) && b.u64(rx+8) == off && b.u64(rx+16) == va && b.u64(rx+32) == len,
          "R note, RX text, NX stack and dynamic policy");
    if (so) {
        const auto d = sections.at(".dynamic");
        check(!b.u64(24) && b.u64(loads.at(6)+8) == b.u64(d+24) && b.u64(loads.at(6)+32) == b.u64(d+32),
              "isolated writable .dynamic");
        const std::set<uint64_t> allowed{0,4,5,6,10,11,14,30,0x6ffffffb};
        for (size_t i = 0; i < b.u64(d+32); i += 16)
            check(allowed.contains(b.u64(b.u64(d+24)+i)),"no relocation or DT_NEEDED tags");
        return;
    }
    const auto start = address("_start",text,18), dispatch = address("__jot_cap_dispatch",text,2);
    const auto gate_end = dispatch+b.u64(symbols.at("__jot_cap_dispatch")+16);
    check(start == b.u64(24) && start == va && start+b.u64(symbols.at("_start")+16) <= dispatch &&
          gate_end <= body && !sections.contains(".dynamic"),"static ARM64 _start and dispatcher bounds");
    unsigned svc = 0, calls = 0;
    for (size_t i = 0; i < len; i += 4) {
        const auto w = b.u32(off+i);
        if ((w&0xffe0001cu) == 0xd4000000u) {
            check(w == 0xd4000001 && va+i >= dispatch && va+i < gate_end,"only svc #0 inside __jot_cap_dispatch");
            ++svc;
        }
        if (va+i < dispatch && (w>>26) == 0x25 && va+i+4*(w&0x3ffffffu) == body) ++calls;
    }
    check(svc == 1 && calls == 1,"single syscall site and direct _start BL to verified entry");
}

void artifacts(const fs::path& dir) {
    const auto src = phase41::module(1);
    const auto ir = parse(src);
    const auto u = require(compile_arm64_unit(ir));
    const auto c = certified25(u,ir);
    s1::put(dir/"arm43.jots",src);
    // The very same complete-file SHA-256 vectors are checked on both hosts.
    for (auto [fmt,digest] : {
            std::pair{"elf-obj","2a46f5d9478ca289f860aebf7419b364dff54845467a210c7d5fb2bb522b3dc0"},
                     {"elf-so","9b2cf8ff349073551cf758e07f73f0b0e554b4a76bc0e7f576241d5d5b6f4925"},
                     {"elf-exe","9a4e337b6e184bb9dccc2ac1b6e0440461821443bc7d2cb68d482fc254b542fc"}}) {
        const std::string format(fmt);
        const auto cmd = L"jot.exe build arm43.jots --arch arm64 --format "+std::wstring(format.begin(),format.end())+L" -o arm43.bin";
        const auto [rc,out] = review_cli_json(dir,cmd);
        check(!rc && out.contains(to_hex(c.cert_digest)),format+" ARM64 build "+out);
        const auto bytes = file25(dir/"arm43.bin");
        elf(Image25(View{reinterpret_cast<const uint8_t*>(bytes.data()),bytes.size()}),fmt,u,c);
        check(s3::digest(bytes) == digest,format+" cross-host SHA-256 "+s3::digest(bytes));
    }
}


size_t occurrences(std::string_view text, std::string_view op) {
    size_t count = 0;
    for (auto i = text.find(op); i != text.npos; i = text.find(op,i+op.size())) ++count;
    return count;
}

void gemm_tiles(const phase42::Runner& runner) {
    for (auto [m,n,k] : {Dims{0,0,0},{1,1,1},{17,19,23},{64,64,32},{65,67,33},{129,63,33},{65,67,0}}) {
        const auto a = phase42::samples(m*k,43), b = phase42::samples(k*n,97);
        Floats out(m*n,-999.f), ref(m*n);
        for (size_t i = 0; i < m; ++i) for (size_t l = 0; l < k; ++l)
            for (size_t j = 0; j < n; ++j) ref[i*n+j] = std::fma(a[i*k+l],b[l*n+j],ref[i*n+j]);
        runner.run({Arg::u64(m),Arg::u64(n),Arg::u64(k),Arg::region(a),Arg::region(b),Arg::region(out)},
                   {(n+63)/64,(m+63)/64,1});
        check(phase42::same(out,ref),std::format("4x4 FMA tiles {}x{}x{}",m,n,k));
    }
}

void reduce_blocks(const phase42::Runner& runner) {
    for (uint32_t n : {0,1,255,1023,1024,1025,4099}) {
        // Dyadic inputs keep every intermediate exact. A sequential sum is an independent oracle.
        Floats x(n), y(n,-999.f), ref = y;
        for (size_t i = 0; i < n; ++i) x[i] = float(int((i*31+i/256)%251)-113)/32.f;
        for (size_t i = 0; i < n; i += 1024)
            ref[i/1024] = std::accumulate(x.begin()+i,x.begin()+std::min(i+1024,x.size()),0.f);
        runner.run({Arg::u64(n),Arg::region(std::as_const(x)),Arg::region(y)},{(n+1023)/1024,1,1});
        check(phase42::same(y,ref),std::format("four loads per lane, untouched output tail N={}",n));
    }
}

// Check both outputs directly against the oracle. NaN inputs and large finite results
// need different comparisons from the absolute live-vs-emulator tolerance in Suite 42.
template<class Oracle>
void outputs(const PtxBuildResult& b, std::initializer_list<Arg> args, Floats& out, Oracle oracle) {
    const auto dims = require(ptx_launch_dims(b,args));
    const auto emu = emulate_ptx_grid(b.cert,b.ptx,dims,std::span(args.begin(),args.size()));
    check(emu.ok && emu.ctas > 0,b.unit+" "+emu.code+" "+emu.message);
    oracle(out,"emulator");
    if (!CudaDriver::instance().available()) return;
    const auto kernel = require(CudaKernel::load_verified_ptx(b));
    std::vector<CudaBuffer<float>> buffers;
    std::vector<CudaArg> gpu;
    Floats device(out.size(),-999.f);
    for (const auto& a : args) {
        if (a.kind == Arg::Kind::U64) gpu.push_back(CudaArg::u64(a.bits));
        else {
            check(a.kind == Arg::Kind::Region && (a.writable == (a.data == out.data())),"one output region");
            const auto data = a.writable ? device.data() : static_cast<const float*>(a.data);
            buffers.push_back(require(CudaBuffer<float>::from({data,a.bytes/sizeof(float)})));
            gpu.push_back(CudaArg::buffer(buffers.back()));
        }
    }
    check(args.end()[-1].data == out.data(),"output is last");
    require(kernel.launch(dims,gpu));
    require(buffers.back().download(device));
    oracle(device,"CUDA");
    if (!b.policy.allow_approx) check(phase42::same(device,out),"strict polynomial parity");
}

void attention(const PtxBuildResult& b) {
    // D=1 makes each logit explicit. The last three keys cross a 32-key boundary.
    const Floats q{-1000,1000,0,-.375f,1.25f}, k = phase42::samples(35,931), v = phase42::samples(35,932);
    Floats out(q.size(),-999.f);
    outputs(b,{Arg::u64(q.size()),Arg::u64(k.size()),Arg::u64(1),Arg::region(q),Arg::region(k),Arg::region(v),Arg::region(out)},
            out,[&](const Floats& values, const char* backend) {
        for (size_t i = 0; i < q.size(); ++i) {
            double peak = -std::numeric_limits<double>::infinity(), sum = 0, value = 0;
            for (float x : k) peak = std::max(peak,double(q[i])*x);
            for (size_t j = 0; j < k.size(); ++j) {
                const double w = std::exp(double(q[i])*k[j]-peak);
                value += w*v[j];
                sum += w;
            }
            check(std::abs(values[i]-value/sum) <= 1e-5,std::format("{} fp64 attention row {}",backend,i));
        }
    });
}

void optimized() {
    for (const std::string name : {"gpu_gemm_f32","gpu_reduce_sum_f32","gpu_flash_attn_f32"}) {
        const auto ir = phase42::unit_ir(name);
        const auto b = require(compile_ptx_unit(ir));
        const auto c = verify_ptx_kernel(ir,b.ptx);
        check(c.schema == "JOT-PTX-CERT/1" && c.cert_digest == b.cert.cert_digest && ptx_certificate_binds(c,b.ptx) &&
              c.ir_root == merkle_root(ir) && c.barrier_uniform && c.bank_conflict_free && c.worst_bank_conflict_way == 1 &&
              c.require_bank_conflict_free && format_jots(ir).contains("req proof.zero_alloc()") &&
              !b.ptx.contains(".local") && !b.ptx.contains("malloc") && !b.ptx.contains("call ") &&
              (!c.wcet_budget_cycles || (c.wcet_bounded && c.wcet_upper_cycles <= c.wcet_budget_cycles)),name+" PTX proof");
        if (name == "gpu_flash_attn_f32") {
            check(c.shared_bytes == 16384 && b.policy.allow_approx && occurrences(b.ptx,"ex2.approx.f32") == 2,
                  "online attention uses both SFU exponentials");
            attention(b);
            continue;
        }
        auto kernel = CudaKernel::load_verified_ptx(b);
        if (CudaDriver::instance().available() && !kernel) throw std::runtime_error(kernel.error());
        const phase42::Runner runner{b,kernel ? &*kernel : nullptr};
        if (name == "gpu_gemm_f32") {
            check(c.reg_count <= 96 && c.shared_bytes == 8512 && occurrences(b.ptx,"ld.shared") == 8 &&
                  occurrences(b.ptx,"fma.rn.f32") == 16,"GEMM register tile");
            gemm_tiles(runner);
        } else {
            check(c.wcet_bounded && c.wcet_upper_cycles > 1 && occurrences(b.ptx,"ld.global") == 4,
                  "bounded four-way reduction");
            auto policy = b.policy;
            policy.max_wcet_cycles = c.wcet_upper_cycles-1;
            check(phase42::rejected(verify_ptx_kernel(b.ptx,policy),"gpu.hazard_wcet_exceeded"),"reduction WCET gate");
            reduce_blocks(runner);
        }
    }
}

// Online softmax subtracts a maximum, so exercise the positive clamp separately.
constexpr std::string_view exp_source = R"(@unit gpu_exp43
@cap.grant(none)
@axiom spec(X:region<f32, 32>, Y:region_mut<f32, 32>) -> void {
  fp.mode(bounded_reassoc, ftz_daz=off)
  req region.disjoint(X, Y)
  req proof.align(X, 4)
  req proof.align(Y, 4)
  req proof.zero_alloc()
  ensures writes(Y)
}
@topology topo(X, Y) {
  gpu.block(32, 1, 1)
  gpu.grid(1, 1, 1)
  tier.residency(X, gpu_global)
  tier.residency(Y, gpu_global)
}
@wave pipe<W=32>(X, Y) verifies_algebraic(spec) {
  %i:u64 = gpu.tid_x()
  %x:f32 = load.scalar<f32>(X, %i)
  %y:f32 = fexp.fast(%x)
  store.scalar(Y, %i, %y)
  wave.return_void
}
@silicon[nvidia.ptx_sm75] lowers(pipe<W=32>) verifies_hybrid(spec) {
  gpu.max_regs(64)
  proof.hazard_free(no_trap, no_syscall, no_indirect_branch, barrier_uniform, shared_bounds)
}
)";

template<class Expect>
void exponentials(Expect expect) {
    const auto strict = parse(s4::change(std::string(exp_source),"bounded_reassoc","strict_ieee"));
    const auto poly = require(compile_ptx_unit(strict)), fast = require(compile_ptx_unit(parse(exp_source)));
    expect(!poly.policy.allow_approx && !poly.ptx.contains("ex2.approx") && occurrences(poly.ptx,"fma.rn.f32") == 8 &&
           poly.ptx.contains("0fBF317200") && poly.ptx.contains("0fB5BFBE8E") && poly.ptx.contains("shl.b32"),
           "strict_ieee Cody-Waite and degree-five polynomial");
    expect(fast.policy.allow_approx && fast.ptx.contains("ex2.approx.f32") && fast.ptx.contains("max.f32") &&
           fast.ptx.contains("min.f32") && fast.ptx.contains("0f3FB8AA3B"),"bounded_reassoc clamped SFU");
    expect(phase42::rejected(verify_ptx_kernel(strict,fast.ptx),"gpu.approx_requires_bounded_reassoc"),
           "strict_ieee verifier refuses approximate PTX");
    const float inf = std::numeric_limits<float>::infinity();
    Floats x{-1000,-87.33654f,-inf,std::numeric_limits<float>::quiet_NaN(),1000,88.72284f,inf,0,-80,80};
    while (x.size() < 32) x.push_back((float(x.size())-21.f)/3.f);
    for (const auto* b : {&poly,&fast}) {
        Floats y(32,-999.f);
        outputs(*b,{Arg::region(std::as_const(x)),Arg::region(y)},y,[&](const Floats& v, const char* backend) {
            const auto id = std::format("{} {}",backend,b == &fast ? "ex2.approx" : "strict_ieee");
            expect(v[0] > 0 && v[0] <= 1.2e-38f && v[0] == v[1] && v[0] == v[2] && v[0] == v[3],
                   (id+" clamps -1000, -Inf and NaN").c_str());
            expect(std::isfinite(v[4]) && v[4] > 3.4e38f && v[4] == v[5] && v[4] == v[6],
                   (id+" finite upper clamp at +1000, 88.72284 and +Inf").c_str());
            bool close = v[7] == 1;
            for (size_t i = 8; i < x.size(); ++i) close &= std::abs(v[i]/std::exp(double(x[i]))-1) <= 1e-5;
            expect(close,(id+" relative error vs fp64").c_str());
        });
    }
}
} // namespace phase425


void test_phase_4_2_5_consolidation(const fs::path& dir) {
    phase425::stage1(dir);
    phase425::realtime(dir);
    phase425::artifacts(dir);
    phase425::optimized();
}

template<class Expect>
void review_phase_4_2_5(Expect expect) {
    using phase425::words;
    using phase425::rejected;
    constexpr uint32_t ret = 0xd65f03c0;
    Arm64VerifyPolicy p;
    p.rt.wcet_budget = 20;
    p.rt.gpr_max[0] = 100;
    // cbz x0, exit / sub x0,x0,#1 / cbnz x0,loop / ret. The guard excludes zero.
    auto guarded = [&] { return words({0xb4000060,0xd1000400,0xb5ffffe0,ret},p); };
    expect(rejected(guarded(),"wcet.budget_exceeded"),"4.2.5 guarded decrement exceeds 20 cycles");
    p.rt.wcet_budget = 202;
    const auto valid = guarded();
    expect(valid.verified && valid.wcet_upper_cycles == 202,"4.2.5 guarded decrement charges all 100 trips");
    for (int field : {0,1,2,3,4}) {
        auto changed = valid;
        if (!field) ++changed.wcet_upper_cycles;
        if (field == 1) ++changed.rt.wcet_budget;
        if (field == 2) ++changed.rt.gpr_max[0];
        if (field == 3) changed.rt.zero_alloc = true;
        if (field == 4) changed.rt.granted_caps = kCapStdio;
        expect(!arm64_certificate_intact(changed),"4.2.5 ARM64 proof fields bound to digest");
    }
    p.rt.wcet_budget = 20;
    // Without the guard, zero wraps and even x0=100 needs 201 instructions.
    expect(rejected(words({0xd1000400,0xb5ffffe0,ret},p),"wcet.unbounded_loop"),
           "ARM64 WCET ignores function entry into offset-zero loop");
    const auto cycle = words({0xb4000041,0xd503201f,0xb5ffffe0,ret},p);
    expect(rejected(cycle,"wcet.unbounded_loop") && rejected(cycle,"wcet.irreducible"),"ARM64 two-entry cycle");
    expect(rejected(words({0xd2800000,0x91000400,0xb5ffffe0,ret},p),"wcet.unbounded_loop"),
           "ARM64 post-increment from zero wraps after 2^64 trips");
    // mov x0,#2 / cbz x1,latch / sub[s] x0,x0,#1 / latch: cbnz x0,head [or b.ne] / ret.
    // On x1=0 the counter never changes. A lexical predecessor need not dominate the latch.
    expect(rejected(words({0xd2800040,0xb4000041,0xd1000400,0xb5ffffc0,ret},p),"wcet.unbounded_loop"),
           "ARM64 cbnz can bypass decrement");
    expect(rejected(words({0xd2800040,0xb4000041,0xf1000400,0x54ffffc1,ret},p),"wcet.unbounded_loop"),
           "ARM64 b.ne can bypass subs and reuse stale flags");
    // cmp x0,#1 with x0=0 sets LO. Neither add nor cbz changes NZCV.
    expect(rejected(words({0xd2800000,0xf100041f,0x91000400,0xb4000041,0xf100081f,0x54ffffa3,ret},p),"wcet.unbounded_loop"),
           "ARM64 b.lo can bypass cmp and reuse stale flags");
    for (uint32_t op : {0xd4000001u,0xd4000021u,0xd4000002u,0xd4000003u})
        expect(rejected(words({op,ret},p),"hazard.syscall"),"ARM64 body rejects svc/hvc/smc");
    p = {};
    p.rt.zero_alloc = true;
    expect(words({ret},p).verified,"ARM64 zero_alloc without WCET budget");
    for (auto cap : {kCapStdio,kCapFsRead,kCapFsWrite,kCapArgs}) {
        p.rt.granted_caps = cap;
        expect(rejected(words({ret},p),"rt.forbidden_cap"),"ARM64 zero_alloc rejects I/O grant");
    }
    auto legacy = words({ret},{});
    legacy.rt.zero_alloc = true;
    legacy.rt.wcet_budget = legacy.wcet_upper_cycles = 1;
    expect(!arm64_certificate_intact(legacy),"ARM64 legacy certificate accepts injected RT proof");
    Arm64VerifyPolicy framed;
    framed.spans.push_back({"entry",0,4,false,0});
    auto plain = words({ret},framed);
    plain.wcet_upper_cycles = 1;
    expect(!arm64_certificate_intact(plain),"ARM64 non-RT CERT/2 accepts injected WCET");
    phase425::exponentials(expect);
}

// 44. Compile the same source twice. Load only successful, certified native builds.
// All fixtures live in the private bootstrap tree (including the import hierarchy).
namespace phase43 {
using s4::U;
using s4::change;
using s1::put;
using Status = std::pair<DWORD, std::string>;

Status cli(const fs::path& dir, const std::string& args) {
    return review_cli_json(dir, L"jot.exe " + std::wstring(args.begin(), args.end()));
}

std::string program(std::string params, std::string names, std::string regs, std::string body,
                    std::string req, std::string decl = {}, std::string ret = "u64", int width = 1) {
    return std::format(R"(@module test43
@unit qa43
@cap.grant(none)
{}@axiom spec({}) -> {} {{
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: V -> scalar)
  {}
}}
@topology topo({}) {{
  core.pin(pcore, efficiency_class > 0)
}}
@wave pipe<W={}>({}) verifies_algebraic(spec) {{
  {}
}}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W={}>) verifies_hybrid(spec) {{
  abi.reg_graph in({}, ctx=>r9) out(result=>{}) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  abi.call_graph(max_depth=8, max_stack_bytes=4096, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}}
)",decl,params,ret,req,names,width,names,body,width,regs,ret.starts_with("f") ? "xmm0" : "rax");
}

const std::string scalar_req = "req proof.align(V, 1)\n  req proof.size(N <= u64_max / 32)\n  ensures writes(V)";
const std::string touch = R"(wave.for %i = 0 to N step 1 {
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    %byte:u8 = load.scalar<u8>(V, %i)
    %flip:u8 = bit.xor(%byte, 1)
    store.scalar(V, %i, %flip)
  }
  )";

std::string scalar(std::string t, std::string r, std::string expr, std::string decl = {}) {
    return program("N:u64, V:region_mut<u8,N>, x:"+t+", y:"+t, "N, V, x, y", "N=>rcx, V=>rdx",
                   touch+"%r:"+r+" = "+expr+"\n  wave.return(%r)",scalar_req,decl,r);
}

void native(const fs::path& dir, std::string input, std::string unit,
            const std::function<void(const Library25&,const Library25&,const std::string&)>& test) {
    const std::string zero = std::string("zero43")+s4::suffix, one = std::string("one43")+s4::suffix;
    fs::remove(dir/zero);
    const auto [rc,log] = cli(dir,"build --no-cache "+input+" --format "+s4::format+" -o "+zero);
    check(!rc && log.contains("JOT-CERT/6 VERIFIED") && log.contains("JOT-HYBRID/8 VERIFIED"),unit+" "+log);
    s3::build(dir,input,one,s4::format);
    const Library25 a(dir/zero), b(dir/one);
    const std::string sym = "jot_"+unit;
    check(!std::memcmp(a.symbol<const void*>(sym+"_ir_root"),b.symbol<const void*>(sym+"_ir_root"),32),
          "4.3 different IR roots for "+unit);
    test(a,b,sym);
}

template<class F>
void both(const fs::path& dir, const std::string& source, auto test) {
    put(dir/"qa43.jots",source);
    native(dir,"qa43.jots","qa43",[&](const Library25& a, const Library25& b, const auto& sym) {
        test(a.symbol<F>(sym),b.symbol<F>(sym));
    });
}

template<class T> std::string type() {
    return std::string(std::is_floating_point_v<T> ? "f" : std::is_signed_v<T> ? "i" : "u")+std::to_string(sizeof(T)*8);
}

template<class T, class R = T>
void operation(const fs::path& dir, std::string expr, std::vector<T> xs, std::vector<T> ys, auto oracle) {
    using Out = std::conditional_t<std::is_same_v<R,float>,uint32_t,R>;
    using F = Out (*)(U,uint8_t*,T,T);
    auto src = scalar(type<T>(),type<R>(),expr);
    if constexpr (std::is_same_v<R,float>) {
        src = change(change(src," -> f32 {"," -> u32 {"),"result=>xmm0","result=>rax");
        src = change(src,"wave.return(%r)","%bits:u32 = cast.bitcast_f32_to_u32(%r)\n  wave.return(%bits)");
    }
    both<F>(dir,src,[&](F a,F b) {
        uint8_t v = 42;
        for (T x : xs) for (T y : ys) {
            const R want = oracle(x,y), l = std::bit_cast<R>(a(1,&v,x,y)), r = std::bit_cast<R>(b(1,&v,x,y));
            check(!std::memcmp(&l,&r,sizeof(R)) && !std::memcmp(&l,&want,sizeof(R)),
                  std::format("{} {} x={} y={} expected {}, got {} / {}",type<T>(),expr,x,y,want,l,r));
        }
    });
}

template<class T> T rounded(int op, T x) {
    if (std::isnan(x)) {
        using B = std::conditional_t<sizeof(T)==4,uint32_t,U>;
        return std::bit_cast<T>(std::bit_cast<B>(x) | (B(1) << (std::numeric_limits<T>::digits-2)));
    }
    return op==0 ? std::floor(x) : op==1 ? std::ceil(x) : op==2 ? std::trunc(x) : std::nearbyint(x);
}

template<class T> std::vector<T> edges() {
    const T inf = std::numeric_limits<T>::infinity();
    return {T(-0.),T(0.),T(-.3),T(.3),T(-.5),T(.5),T(1.5),T(2.5),T(-1.5),T(-2.5),T(0x1p52),T(-0x1p52),
            inf,-inf,std::numeric_limits<T>::signaling_NaN(),std::numeric_limits<T>::quiet_NaN()};
}

template<class T> void rounding(const fs::path& dir) {
    int op = 0;
    for (std::string name : {"ffloor","fceil","ftrunc","fround"}) {
        operation<T>(dir,name+"(x)",edges<T>(),{0},[&](T x,T) { return rounded(op,x); });
        ++op;
    }
}

template<class T> void swap_bytes(const fs::path& dir) {
    operation<T>(dir,"bit.bswap(x)",{T(0),T(-1),T(0xf1debc9785642301ULL & U(std::numeric_limits<std::make_unsigned_t<T>>::max())),T(0x0180)},{0},[](T x,T) { return std::byteswap(x); });
}

template<class T> void rotate(const fs::path& dir) {
    const T w = sizeof(T)*8;
    for (bool left : {true,false})
        operation<T>(dir,left ? "bit.rol(x, y)" : "bit.ror(x, y)",{T(0x87654321fedcba09ULL & U(std::numeric_limits<std::make_unsigned_t<T>>::max())),1,T(-1)},
                     {0,1,T(w-1),w,T(w+5)},[&](T x,T y) { return left ? std::rotl(x,int(y)) : std::rotr(x,int(y)); });
}

template<class T> void division(const fs::path& dir) {
    constexpr T low = std::numeric_limits<T>::min();
    for (bool rem : {false,true})
        operation<T>(dir,rem ? "srem.checked(x, y, 37)" : "sdiv.checked(x, y, 37)",{low,-19,0,21},{0,-1,3,-4},
            [&](T x,T y) { return !y || (x==low && y==-1) ? T(37) : rem ? x%y : x/y; });
}

template<class T,class R> void conversions(const fs::path& dir) {
    const std::vector<T> xs{0,1,T(-1),T(-2),T(1)<<(sizeof(T)*8-1),T(0x8000008000000001ULL & U(std::numeric_limits<std::make_unsigned_t<T>>::max())),T(0x8000000000000401ULL & U(std::numeric_limits<std::make_unsigned_t<T>>::max()))};
    operation<T,R>(dir,"cast."+type<T>()+"_to_"+type<R>()+"(x)",xs,{0},[](T x,T) { return R(x); });
    if constexpr (sizeof(T)==sizeof(R)) {
        auto values = edges<R>();
        const R hi = std::ldexp(R(1),sizeof(T)*8);
        for (R v : {hi/2,std::nextafter(hi,R(0)),hi,hi*2,R(42.875)}) values.push_back(v);
        operation<R,T>(dir,"cast."+type<R>()+"_to_"+type<T>()+"_trunc(x)",values,{0},[&](R x,R) {
            return !(x>0) ? T(0) : x>=hi ? T(-1) : T(x);
        });
        operation<R,T>(dir,"cast.bitcast_"+type<R>()+"_to_"+type<T>()+"(x)",values,{0},[](R x,R) { return std::bit_cast<T>(x); });
        operation<T,R>(dir,"cast.bitcast_"+type<T>()+"_to_"+type<R>()+"(x)",xs,{0},[](T x,T) { return std::bit_cast<R>(x); });
    }
}

// Schoolbook 32-bit limbs, including the carry out of the two cross products.
U high(U x,U y) {
    const U a = x>>32, b = uint32_t(x), c = y>>32, d = uint32_t(y);
    const U mid = a*d+((b*d)>>32);
    return a*c+(mid>>32)+((b*c+uint32_t(mid))>>32);
}

void numbers(const fs::path& dir) {
    rounding<float>(dir);
    rounding<double>(dir);
    const std::vector<U> v{0,1,2,U(-1),U(-7),U(1)<<63,0xdeadbeefcafe1234ULL};
    operation<U>(dir,"imul.hi_u64(x, y)",v,v,high);
    const std::vector<int64_t> sv(v.begin(),v.end());
    operation<int64_t>(dir,"imul.hi_i64(x, y)",sv,sv,[](int64_t x,int64_t y) {
        return int64_t(high(U(x),U(y))-(x<0 ? U(y) : 0)-(y<0 ? U(x) : 0));
    });
    rotate<uint32_t>(dir);
    rotate<U>(dir);
    swap_bytes<uint16_t>(dir);
    swap_bytes<uint32_t>(dir);
    swap_bytes<U>(dir);
    swap_bytes<int16_t>(dir);
    swap_bytes<int32_t>(dir);
    swap_bytes<int64_t>(dir);
    conversions<U,double>(dir);
    conversions<U,float>(dir);
    conversions<uint32_t,float>(dir);
    conversions<uint32_t,double>(dir);
    division<int32_t>(dir);
    division<int64_t>(dir);
}


template<class T,class R=T>
std::string vector_source(std::string code) {
    constexpr int w = 32/sizeof(T);
    std::string fallback = "%z:"+type<R>()+" = ";
    if constexpr (std::is_same_v<T,R>) fallback += (std::is_floating_point_v<T> ? "fneg(%v)" : "iadd(%v, %v)");
    else fallback += std::is_same_v<T,float> ? "cast.f32_to_i32_trunc(%v)" : "cast.i32_to_f32(%v)";
    return program("N:u64, V:region<"+type<T>()+",N>, B:region_mut<"+type<R>()+",N>",
        "N, V, B","N=>rcx, V=>rdx, B=>r8",std::format(R"(wave.for %j = 0 to N step 1 {{
    proof.terminates(steps = N)
    proof.affine_bounds(%j < N)
    %v:{2} = load.scalar<{2}>(V, %j)
    {3}
    store.scalar(B, %j, %z)
  }}
  %end:u64 = idx.align_down(N, {0})
  wave.for %i = 0 to %end step {0} {{
    proof.terminates(steps = N / {0})
    proof.affine_bounds(%i + {1} < N)
    %a:v<{0},{2}> = load.vec<{0}>(V, %i, align=32)
    {4}
    store.vec<{0}>(B, %i, %b, align=32)
  }}
  wave.return(N))",w,w-1,type<T>(),fallback,code),
        "req proof.align(V, 32)\n  req proof.align(B, 32)\n  req region.disjoint(V, B)\n  req proof.size(N <= u64_max / 32)\n  ensures writes(B)",{},"u64",w);
}

template<class T,class R=T>
bool lanes(const fs::path& dir, std::string code, const std::vector<T>& xs, auto oracle, bool stage1) {
    using F = U (*)(U,const T*,R*);
    put(dir/"qa43.jots",vector_source<T,R>(code));
    const auto output = std::string("vec43")+s4::suffix;
    fs::remove(dir/output);
    const auto [rc,line] = stage1 ? s1::child(dir/s3::compiler,{"qa43.jots",output,s4::format}) :
        cli(dir,"build qa43.jots --no-cache --format "+std::string(s4::format)+" -o "+output);
    if (rc) return false;
    const Library25 lib(dir/output);
    alignas(32) T in[32]{};
    alignas(32) R x[32]{};
    std::ranges::copy(xs,in);
    if (lib.symbol<F>("jot_qa43")(xs.size(),in,x)!=xs.size()) return false;
    for (size_t i=0;i<xs.size();++i) {
        const R want = oracle(in[i],i);
        if (std::memcmp(&want,x+i,sizeof(R))) return false;
    }
    return true;
}

template<class T> void vector_round(const fs::path& dir, bool stage1, auto expect) {
    int op = 0;
    for (std::string name : {"ffloor","fceil","ftrunc","fround"}) {
        const auto code = std::format("%b:v<{},{}> = {}(%a)",32/sizeof(T),type<T>(),name);
        expect(lanes<T>(dir,code,edges<T>(),[&](T x,size_t) { return rounded(op,x); },stage1),
               ("4.3 SIMD "+type<T>()+" "+name).c_str());
        ++op;
    }
}

template<class T> void qwords(const fs::path& dir,bool stage1,auto expect) {
    const std::vector<T> xs{T(1),T(-1),T(0),T(INT64_MIN),T(INT64_MAX),T(3),T(-3),T(9)};
    for (std::string op : {"iadd","isub"}) {
        const auto code = std::format("%two:v<4,{0}> = iadd(%a, %a)\n    %b:v<4,{0}> = {1}(%two, %a)",type<T>(),op);
        expect(lanes<T>(dir,code,xs,[&](T x,size_t) { return T(U(x)*(op=="iadd" ? 3 : 1)); },stage1),
               ("4.3 SIMD "+type<T>()+" "+op).c_str());
    }
}

void vectors(const fs::path& dir,bool stage1,auto expect) {

    qwords<U>(dir,stage1,expect);
    qwords<int64_t>(dir,stage1,expect);
    expect(lanes<int32_t,float>(dir,"%b:v<8,f32> = cast.v8i32_to_v8f32(%a)",{INT32_MIN,INT32_MAX,16777217,-7,0,42,123,-99},
                         [](int32_t x,size_t) { return float(x); },stage1),"4.3 SIMD i32 to f32");
    expect(lanes<float,int32_t>(dir,"%b:v<8,i32> = cast.v8f32_to_v8i32_trunc(%a)",edges<float>(),[](float x,size_t) {
        return x>=-0x1p31f && x<0x1p31f ? int32_t(x) : INT32_MIN;
    },stage1),"4.3 SIMD f32 to i32");
    const auto code = R"(%c:f64 = const.f64(1.0)
    %neg:v<4,f64> = splat<4,f64>(%c)
    %m:mask<4> = mask.lt_f64(%a, %neg)
    %b:v<4,f64> = select.vec(%m, %neg, %a))";
    expect(lanes<double>(dir,code,edges<double>(),[](double x,size_t) { return x < 1 ? 1. : x; },stage1),"4.3 SIMD f64 mask and select");
    expect(lanes<double>(dir,"%max:f64 = reduce.max(%a)\n    %b:v<4,f64> = splat<4,f64>(%max)",
        {-12,-9,-1,-3,7,2,5,6},[](double,size_t i) { return i<4 ? -1. : 7.; },stage1),"4.3 SIMD f64 reduce.max");
}


const std::string layout43 = R"(@type struct Inner {
  field pos:array<f64,3> @offset(0)
  layout size=24 align=8
}
@type struct Row {
  field dst:f64 @offset(8)
  field data:Inner @offset(24)
  layout size=64 align=8
}
)";

std::string rows(std::string body, std::string decl = layout43) {
    return program("N:u64, V:region_mut<Row,N>","N, V","N=>rcx, V=>rdx",
        R"(wave.for %i = 0 to N step 1 {
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    )"+body+R"(
  }
  wave.return(N))","req proof.align(V, 8)\n  req proof.size(N <= u64_max / 1024)\n  ensures writes(V)",decl);
}

const std::string copy_fields = R"(%x:f64 = struct.load_elem(V, %i, data.pos, 2)
    struct.store_field(V, %i, dst, %x)
    struct.store_elem(V, %i, data.pos, 0, %x)
    struct.store_elem(V, %i, data.pos, 1, %x)
    struct.store_elem(V, %i, data.pos, 2, %x))";

const std::string indexed = R"(wave.for %k = 0 to 3 step 1 {
      proof.terminates(steps = 3)
      proof.affine_bounds(%k < 3)
      %x:f64 = struct.load_elem(V, %i, data.pos, %k)
      %y:f64 = struct.load_field(V, %i, dst)
      struct.store_field(V, %i, dst, %x)
      struct.store_elem(V, %i, data.pos, %k, %y)
    })";

void fields(const fs::path& dir,std::string body,bool dynamic) {
    using F = U (*)(U,double*);
    both<F>(dir,rows(body),[&](F a,F b) {
        std::array<double,32> orig{};
        std::iota(orig.begin(),orig.end(),1.);
        auto x = orig, y = orig, want = orig;
        for (size_t i=0;i<4;++i) {
            auto p = want.data()+8*i;
            if (dynamic) {
                for (int j=3;j<=5;++j) std::swap(p[1],p[j]);
            }
            else p[1] = p[3] = p[4] = p[5];
        }
        check(a(4,x.data())==4 && b(4,y.data())==4 && x==want && y==want,"4.3 nested fields and padding");
    });
}

std::string local(int n,std::string body,std::string decl = {}) {
    return program("N:u64, V:region_mut<u8,N>","N, V","N=>rcx, V=>rdx",touch+
        std::format("%s:local_mut<u64, {0}> = local.buf<u64, {0}>()\n  ",n)+body,scalar_req,decl);
}

const std::string bump = R"(@fn bump(S:region_mut<u64, 256>) -> u64 {
  proof.stack_bound(256)
  %a:u64 = load.scalar<u64>(S, 255)
  %b:u64 = iadd(%a, 17)
  store.scalar(S, 255, %b)
  wave.return(%a)
}
)";
const std::string local_body = R"(%a:u64 = call.direct(bump, %s)
  %b:u64 = load.scalar<u64>(%s, 255)
  %c:u64 = iadd(%a, %b)
  wave.return(%c))";

void run_local(const fs::path& dir) {
    using F = U (*)(U,uint8_t*);
    both<F>(dir,local(256,local_body,bump),[](F a,F b) {
        uint8_t v = 0;
        for (int i=0;i<5;++i) check(a(1,&v)==17 && b(1,&v)==17 && !v,"4.3 local zero-init and @fn writes");
    });
}

std::string enum_unit() {
    return program("N:u64, V:region_mut<Item,N>, x:u64","N, V, x","N=>rcx, V=>rdx, x=>r8",
        R"(%z:u64 = const.u64(0)
  wave.for %i = 0 to N step 1 iter(%s = %z) -> (%out) {
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    enum.store(V, %i, Some, x)
    %t:u8 = enum.tag(V, %i)
    %p:u64 = enum.payload(V, %i, Some, val)
    %u:u64 = cast.zext<u64>(%t)
    %v:u64 = iadd(%p, %u)
    %sum:u64 = iadd(%s, %v)
    wave.yield(%sum)
  }
  wave.return(%out))","req proof.align(V, 8)\n  req proof.size(N <= u64_max / 16)\n  ensures writes(V)",
        R"(@type enum Item {
  tag_type u8
  variant Some(val:u64) @tag(37)
  variant Empty @tag(0)
  layout tag_offset=0 payload_offset=8 size=16 align=8
}
)");
}

void enums(const fs::path& dir) {
    // Exercise the Stage 0 machine certificate independently of the hybrid
    // interpreter (its enum coverage is checked separately in review mode).
    const auto ir = parse(enum_unit());
    const auto v = verify_ir(ir);
    check(v.ok,"4.3 enum IR");
    const auto obj = require(compile_unit(ir));
    const auto cert = certify_unit(ir,obj.code);
    check(cert.verified && certificate_intact(cert),"4.3 enum certificate");
    const auto exe = require(ExecutableUnit::load(obj.code,cert,obj.abi,v.contract.min_align));
    put(dir/"enum43.jots",enum_unit());
    const std::string lib = std::string("enum43")+s4::suffix;
    s3::build(dir,"enum43.jots",lib,s4::format);
    const Library25 dll(dir/lib);
    const s4::Kernel k{dll,"jot_qa43",exe};
    U x[4]{~U(0),0,~U(0),0},y[4]{~U(0),0,~U(0),0};
    check(k.reference({2,s4::ptr_bits(x),123})==320 && k.call<U>(U(2),y,U(123))==320 &&
          !std::memcmp(x,y,sizeof(x)) && x[0]==~U(218) && x[1]==123 && x[2]==x[0] && x[3]==123,
          "4.3 enum round trip preserves padding");
}

std::string many(int count,int arity) {
    std::string params = "N:u64, V:region_mut<u8,N>", names = "N, V", formal, actual, sum;
    for (int i=2;i<count;++i) {
        names += std::format(", p{}",i);
        params += std::format(", p{}:u64",i);
    }
    for (int i=0;i<arity;++i) {
        formal += std::format("{}a{}:u64",i ? ", " : "",i);
        actual += i<2 || i>=count ? std::format(", {}",i+1) : std::format(", p{}",i);
        if (i) sum += std::format("  %m{}:u64 = imul({}, 17)\n  %s{}:u64 = iadd(%m{}, a{})\n",i,
                                  i==1 ? "a0" : "%s"+std::to_string(i-1),i,i,i);
    }
    const std::string decl = "@fn all("+formal+") -> u64 {\n  proof.stack_bound(512)\n"+sum+
                             std::format("  wave.return(%s{})\n}}\n",arity-1);
    return program(params,names,"N=>rcx, V=>rdx, p2=>r8",touch+"%r:u64 = call.direct(all"+actual+")\n  wave.return(%r)",scalar_req,decl);
}

void arguments(const fs::path& dir) {
    using F = U (*)(U,uint8_t*,U,U,U,U,U,U,U,U,U,U);
    both<F>(dir,many(12,12),[](F a,F b) {
        uint8_t v = 0;
        U want = 0;
        for (U i=1;i<=12;++i) want = want*17+i;
        for (auto f : {a,b}) check(f(1,&v,3,4,5,6,7,8,9,10,11,12)==want,"4.3 twelve arguments preserve order");
    });
}


template<class T>
void math_grid(const fs::path& dir,auto expect) {
    const std::string t = type<T>();
    const std::array<std::string,10> names{"sin","cos","tan","atan","atan2","exp","log","log2","pow","tanh"};
    std::string code = touch;
    for (size_t i=0;i<names.size();++i)
        code += std::format("%r{0}:{1} = call.direct(math_{2}_{1}, x{3})\n  store.scalar(B, {0}, %r{0})\n  ",
                            i,t,names[i],i==4 || i==8 ? ", y" : "");
    const auto src = "@import \"lib/math.jots\"\n"+program(
        "N:u64, V:region_mut<u8,N>, B:region_mut<"+t+",10>, x:"+t+", y:"+t,
        "N, V, B, x, y","N=>rcx, V=>rdx, B=>r8",code+"wave.return(N)",
        scalar_req+"\n  req proof.align(B, "+std::to_string(sizeof(T))+")\n  req region.disjoint(V, B)\n  ensures writes(B)");
    using F = U (*)(U,uint8_t*,T*,T,T);
    both<F>(dir,src,[&](F a,F b) {
        std::array<double,10> worst{};
        const auto run = [&](T x,T y,bool normal) {
            T l[10]{}, r[10]{};
            uint8_t v = 0;
            check(a(1,&v,l,x,y)==1 && b(1,&v,r,x,y)==1 && !std::memcmp(l,r,sizeof(l)),"4.3 math stage parity "+t);
            if (!normal) return;
            const double d = double(x), e = double(y);
            const double ref[]{std::sin(d),std::cos(d),std::tan(d),std::atan(d),std::atan2(d,e),std::exp(d),
                               std::log(d),std::log2(d),std::pow(d,e),std::tanh(d)};
            for (size_t i=0;i<10;++i) {
                if ((i<=2 && std::abs(d)>1e6) || (i==5 && std::abs(d)>700) || (i==8 && d<=0) ||
                    !std::isnormal(T(ref[i])) || !std::isfinite(ref[i])) continue;
                const double err = std::abs((double(l[i])-ref[i])/ref[i]);
                if (!std::isfinite(err) || err>worst[i]) worst[i] = std::isfinite(err) ? err : 1.;
            }
        };
        for (int i=-128;i<=128;++i) {
            const T x = T(i)/T(16);
            for (T y : {T(-3),T(2)}) run(x,y,true);
        }
        for (double d : {-1e6,-700.,-45.,.01,45.,700.,1e6,1e-300,1e300}) if (std::isnormal(T(d))) run(T(d),T(1),true);
        for (T x : edges<T>()) run(x,T(-1),false);
        for (T x : {std::numeric_limits<T>::max(),-std::numeric_limits<T>::max(),std::numeric_limits<T>::denorm_min()})
            run(x,T(2),false);
        for (size_t i=0;i<10;++i)
            expect(worst[i]<=(sizeof(T)==4 ? 1e-6 : 1e-12),std::format("4.3 math_{}_{} relative error {:.4g}",names[i],t,worst[i]).c_str());
    });
}


void randoms(const fs::path& dir) {
    auto src = "@import \"lib/prng.jots\"\n"+program("N:u64, V:region_mut<u8,N>, B:region_mut<u64,4>, seed:u64",
        "N, V, B, seed","N=>rcx, V=>rdx, B=>r8",touch+R"(%s:local_mut<u64, 4> = local.buf<u64, 4>()
  %r:u64 = call.direct(xoshiro256ss_seed, %s, seed)
  %a:u64 = call.direct(xoshiro256ss_next_u64, %s)
  %b:f64 = call.direct(xoshiro256ss_uniform_f64, %s)
  %c:f32 = call.direct(xoshiro256ss_uniform_f32, %s)
  %d:f64 = call.direct(xoshiro256ss_normal_f64, %s)
  %bb:u64 = cast.bitcast_f64_to_u64(%b)
  %cc:u32 = cast.bitcast_f32_to_u32(%c)
  %ccc:u64 = cast.zext<u64>(%cc)
  %dd:u64 = cast.bitcast_f64_to_u64(%d)
  store.scalar(B, 0, %a)
  store.scalar(B, 1, %bb)
  store.scalar(B, 2, %ccc)
  store.scalar(B, 3, %dd)
  %q:local_mut<u64, 1> = local.buf<u64, 1>()
  store.scalar(%q, 0, seed)
  %m:u64 = call.direct(splitmix64_next, %q)
  wave.return(%m))",scalar_req+"\n  req proof.align(B, 8)\n  req region.disjoint(V, B)\n  ensures writes(B)");
    using F = U (*)(U,uint8_t*,U*,U);
    both<F>(dir,src,[](F a,F b) {
        for (U seed : {U(0),U(17),U(-1),U(1)<<63}) {
            U s[4],l[4]{},r[4]{}, state = seed;
            for (U& q : s) {
                U z = (state += 0x9e3779b97f4a7c15ULL);
                z = (z^(z>>30))*0xbf58476d1ce4e5b9ULL;
                z = (z^(z>>27))*0x94d049bb133111ebULL;
                q = z^(z>>31);
            }
            auto next = [&] {
                const U out = std::rotl(s[1]*5,7)*9, t = s[1]<<17;
                s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
                s[2] ^= t; s[3] = std::rotl(s[3],45);
                return out;
            };
            uint8_t v = 0;
            check(a(1,&v,l,seed)==s[0] && b(1,&v,r,seed)==s[0] && !std::memcmp(l,r,sizeof(l)),"4.3 splitmix and PRNG parity");
            check(l[0]==next() && std::bit_cast<double>(l[1])==double(next()>>11)*0x1p-53 &&
                  std::bit_cast<float>(uint32_t(l[2]))==float(next()>>40)*0x1p-24f,"4.3 xoshiro256** and uniforms");
            const double radius = std::sqrt(-2*std::log(1-double(next()>>11)*0x1p-53));
            const double normal = radius*std::cos(2*std::numbers::pi*double(next()>>11)*0x1p-53);
            check(std::abs(std::bit_cast<double>(l[3])-normal)<1e-12,"4.3 Box-Muller");
        }
    });
}


void strings(const fs::path& dir) {
    using Parse = U (*)(U,const char*,U*);
    const std::string req = "req proof.align(V, 1)\n  req proof.align(B, 8)\n  req region.disjoint(V, B)\n"
                            "  req proof.size(N <= 4096)\n  ensures writes(B)";
    const std::string loop = R"(wave.for %i = 0 to N step 1 {
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    %v:u8 = load.scalar<u8>(V, %i)
  }
  )";
    const std::string imp = "@import \"lib/strconv.jots\"\n";
    for (std::string t : {"u64","i64","f64"}) {
        auto src = imp+program("N:u64, V:region<u8,N>, B:region_mut<u64,2>","N, V, B","N=>rcx, V=>rdx, B=>r8",
            loop+"%r:u64 = call.direct(strconv_parse_"+t+", V, N, 0, B)\n  wave.return(%r)",req);
        both<Parse>(dir,src,[&](Parse a,Parse b) {
            auto parse_one = [&](std::string s,U used,U val,U status) {
                U x[2]{},y[2]{};
                const U n = a(s.size(),s.data(),x), m = b(s.size(),s.data(),y);
                check(n==used && m==n && x[1]==status && (!status || !used) && (status || x[0]==val) &&
                      !std::memcmp(x,y,sizeof(x)),std::format("4.3 parse {} '{}' got {} {} {}",t,s,n,x[0],x[1]));
            };
            parse_one("+",0,0,1);
            parse_one("xyz",0,0,1);
            if (t=="u64") {
                parse_one("+18446744073709551615!",21,U(-1),0);
                parse_one("18446744073709551616",0,0,2);
                parse_one("-1",0,0,1);
            } else if (t=="i64") {
                parse_one("-9223372036854775808",20,U(1)<<63,0);
                parse_one("9223372036854775808",0,0,2);
                parse_one("-9223372036854775809",0,0,2);
            } else {
                parse_one("-1.25E+2,",8,std::bit_cast<U>(-125.),0);
                parse_one(".5e-1",5,std::bit_cast<U>(.05),0);
                parse_one("-0",2,U(1)<<63,0);
                parse_one("1e+",1,std::bit_cast<U>(1.),0);
                parse_one("1e400",0,0,2);
                parse_one("-Inf",4,0xfff0000000000000ULL,0);
                parse_one("NaN",3,0x7ff8000000000000ULL,0);
                parse_one(".",0,0,1);
            }
        });
    }
    using Format = U (*)(U,char*,U,U);
    for (std::string name : {"u64","i64","hex_u64","f64_fixed"}) {
        const std::string arg = name=="i64" ? "%val:i64 = cast.trunc<i64>(x)\n  " :
                                name=="f64_fixed" ? "%val:f64 = cast.bitcast_u64_to_f64(x)\n  " : "";
        const auto src = imp+program("N:u64, V:region_mut<u8,N>, x:u64, d:u64","N, V, x, d","N=>rcx, V=>rdx, x=>r8",
            loop+arg+"%r:u64 = call.direct(strconv_fmt_"+name+", V, N, 0, "+(arg.empty() ? "x" : "%val")+
            (name=="f64_fixed" ? ", d" : "")+")\n  wave.return(%r)",scalar_req);
        both<Format>(dir,src,[&](Format a,Format b) {
            auto fmt = [&](U value,U digits,std::string want) {
                for (auto f : {a,b}) {
                    std::array<char,64> buf{};
                    const U n = f(buf.size(),buf.data(),value,digits);
                    check(n==want.size() && std::string_view(buf.data(),want.size())==want && !buf[want.size()],
                          "4.3 fmt "+name+" "+want);
                    buf.fill('!');
                    check(!f(want.size()-1,buf.data(),value,digits) && std::ranges::all_of(buf,[](char c){return c=='!';}),
                          "4.3 short buffer "+name);
                }
            };
            if (name=="u64") fmt(U(-1),0,"18446744073709551615");
            else if (name=="hex_u64") fmt(0xabcdef1234567890ULL,0,"abcdef1234567890");
            else if (name=="i64") fmt(U(1)<<63,0,"-9223372036854775808");
            else {
                for (int d=0;d<=9;++d) fmt(std::bit_cast<U>(-12.75),U(d),d==1 ? "-12.8" : std::format("{:.{}f}",-12.75,d));
                fmt(std::bit_cast<U>(9.999),2,"10.00");
                fmt(U(1)<<63,2,"-0.00");
                fmt(0xfff0000000000000ULL,6,"-inf");
                fmt(0x7ff8000000000000ULL,6,"nan");
            }
        });
    }
    using BytesFn = U (*)(U,const char*,U*,char*,const char*);
    const auto src = "@import \"lib/bytes.jots\"\n"+program(
        "N:u64, V:region<u8,N>, B:region_mut<u64,6>, D:region_mut<u8,N>, P:region<u8,2>",
        "N, V, B, D, P","N=>rcx, V=>rdx, B=>r8",loop+R"(%t:local_mut<u64, 2> = local.buf<u64, 2>()
  %n:u64 = call.direct(bytes_trim_ascii_ws, V, N, %t)
  %i0:u64 = load.scalar<u64>(%t, 0)
  %i1:u64 = load.scalar<u64>(%t, 1)
  %eq:u64 = call.direct(bytes_eq, V, P, N, 2)
  %fb:u64 = call.direct(bytes_find_byte, V, N, 98, 0)
  %fs:u64 = call.direct(bytes_find_sub, V, N, P, 2)
  %ok:u64 = call.direct(bytes_utf8_valid, V, N)
  %nc:u64 = call.direct(bytes_copy, D, V, N, N)
  store.scalar(B, 0, %i0)
  store.scalar(B, 1, %i1)
  store.scalar(B, 2, %eq)
  store.scalar(B, 3, %fb)
  store.scalar(B, 4, %fs)
  store.scalar(B, 5, %ok)
  %sum:u64 = iadd(%n, %nc)
  wave.return(%sum))",req+R"(
  req proof.align(P, 1)
  req proof.align(D, 1)
  req region.disjoint(V, P)
  req region.disjoint(V, D)
  req region.disjoint(D, B)
  req region.disjoint(D, P)
  req region.disjoint(B, P)
  ensures writes(D))");
    both<BytesFn>(dir,src,[](BytesFn a,BytesFn b) {
        const std::string needle = "ab";
        for (std::string s : {"ab","  aab\t\r\n","  ","\xf0\x9f\x8c\x8d","\xc0\x80","\xed\xa0\x80","\xf4\x90\x80\x80","\xe2\x82"}) {
            const auto lo = s.find_first_not_of(" \r\t\n"), hi = s.find_last_not_of(" \r\t\n");
            const U l = lo==s.npos ? s.size() : lo, r = hi==s.npos ? l : hi+1;
            for (auto f : {a,b}) {
                std::string copy(s.size(),'!');
                std::array<U,6> out{},want{l,r,U(s==needle),s.find('b'),s.find(needle),U(phase35::valid(s))};
                check(f(s.size(),s.data(),out.data(),copy.data(),needle.data())==r-l+s.size() &&
                      out==want && copy==s,"4.3 bytes");
            }
        }
    });
}

void sorts(const fs::path& dir) {
    using F = U (*)(U,U*,double*,U);
    const auto src = "@import \"lib/sort.jots\"\n"+program("N:u64, V:region_mut<u64,N>, B:region_mut<f64,N>, k:u64",
        "N, V, B, k","N=>rcx, V=>rdx, B=>r8",R"(wave.for %i = 0 to N step 1 {
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    %v:u64 = load.scalar<u64>(V, %i)
  }
  %a:u64 = call.direct(sort_u64_asc, V, N)
  %b:u64 = call.direct(sort_f64_asc, B, N)
  %r:u64 = call.direct(bsearch_u64, V, N, k)
  wave.return(%r))",R"(req proof.align(V, 8)
  req proof.align(B, 8)
  req region.disjoint(V, B)
  req proof.size(N <= 4096)
  ensures writes(V, B))");
    both<F>(dir,src,[](F a,F b) {
        for (auto f : {a,b}) for (U k : {U(2),U(9)}) {
            std::array<U,9> v{U(-1),5,2,7,1,U(1)<<63,2,2,0};
            std::array<double,9> d{0.,std::bit_cast<double>(0x7ff8000000000002ULL),-0.,-1.,3.,
                std::bit_cast<double>(0xfff8000000000001ULL),-INFINITY,INFINITY,std::bit_cast<double>(0x7ff8000000000001ULL)};
            auto sorted = d;
            std::ranges::sort(sorted,{},[](double x) { const U bits = std::bit_cast<U>(x); return bits>>63 ? ~bits : bits^(U(1)<<63); });
            auto u = v;
            std::ranges::sort(u);
            check(f(v.size(),v.data(),d.data(),k)==(k==2 ? 2 : U(-1)) && v==u && !std::memcmp(d.data(),sorted.data(),sizeof(d)),
                  "4.3 total order, NaN payloads and lower bound");
        }
    });
}


void fft(const fs::path& dir) {
    const std::string name = "fft_self_contained_f32";
    native(dir,"kernels/"+name+".jots",name,[](const Library25& a,const Library25& b,const auto& sym) {
        using F = U (*)(U,float*,float*);
        for (size_t n=16;n<=4096;n*=2) {
            std::vector<float> re(n),im(n);
            std::vector<double> c(n),s(n);
            for (size_t i=0;i<n;++i) {
                re[i] = float(int((i*109+5)%251)-125)/128;
                im[i] = float(int((i*23+3)%173)-86)/128;
                const double phase = -2*std::numbers::pi*double(i)/double(n);
                c[i] = std::cos(phase);
                s[i] = std::sin(phase);
            }
            auto x = re, y = im, u = re, v = im;
            check(!a.symbol<F>(sym)(n,x.data(),y.data()) && !b.symbol<F>(sym)(n,u.data(),v.data()) &&
                  !std::memcmp(x.data(),u.data(),4*n) && !std::memcmp(y.data(),v.data(),4*n),"4.3 FFT stage parity");
            double error = 0, power = 0;
            for (size_t k=0;k<n;++k) {
                double r = 0, t = 0;
                for (size_t j=0;j<n;++j) {
                    const size_t h = (j*k)%n;
                    r += re[j]*c[h]-im[j]*s[h];
                    t += re[j]*s[h]+im[j]*c[h];
                }
                error += (x[k]-r)*(x[k]-r)+(y[k]-t)*(y[k]-t);
                power += r*r+t*t;
            }
            check(std::sqrt(error/power)<=1e-5,std::format("4.3 DFT relative L2 N={}",n));
        }
    });
}

using State = std::array<std::array<double,7>,3>;
constexpr double dt = .001, eps2 = .0001;
double distance2(const State& y,size_t i,size_t j) {
    double r = eps2;
    for (int d=0;d<3;++d) {
        const double q = y[i][d]-y[j][d];
        r += q*q;
    }
    return r;
}

double energy(const State& y) {
    double e = 0;
    for (size_t i=0;i<y.size();++i) {
        for (int d=3;d<6;++d) e += .5*y[i][6]*y[i][d]*y[i][d];
        for (size_t j=0;j<i;++j) e -= y[i][6]*y[j][6]/std::sqrt(distance2(y,i,j));
    }
    return e;
}

State derivative(const State& y) {
    State out{};
    for (size_t i=0;i<y.size();++i) {
        for (int d=0;d<3;++d) out[i][d] = y[i][d+3];
        for (size_t j=0;j<y.size();++j) if (i!=j) {
            const double scale = y[j][6]/std::pow(distance2(y,i,j),1.5);
            for (int d=0;d<3;++d) out[i][d+3] += scale*(y[j][d]-y[i][d]);
        }
    }
    return out;
}

void rk4(State& y) {
    const auto stage = [&](const State& k,double h) {
        State z = y;
        for (size_t i=0;i<z.size();++i) for (int j=0;j<6;++j) z[i][j] += h*k[i][j];
        return derivative(z);
    };
    const auto a = derivative(y), b = stage(a,dt/2), c = stage(b,dt/2), d = stage(c,dt);
    for (size_t i=0;i<y.size();++i) for (int j=0;j<6;++j)
        y[i][j] += dt/6*(a[i][j]+2*(b[i][j]+c[i][j])+d[i][j]);
}

void ode(const fs::path& dir) {
    const std::string name = "ode_rk4_nbody_f64";
    native(dir,"kernels/"+name+".jots",name,[](const Library25& a,const Library25& b,const auto& sym) {
        using F = U (*)(U,State*,double*,U,double,double);
        State y{{{-.6,.2,.1,.2,-.7,.1,1.},{.7,-.1,.2,-.3,.6,-.1,.8},{.3,1.4,-.5,-.1,.1,.3,.25}}};
        State x = y, z = y;
        const double initial = energy(y);
        for (int block=0;block<10;++block) {
            double l[3]{},r[3]{};
            check(!a.symbol<F>(sym)(3,&x,l,10,dt,eps2) && !b.symbol<F>(sym)(3,&z,r,10,dt,eps2) &&
                  !std::memcmp(&x,&z,sizeof(x)) && !std::memcmp(l,r,sizeof(l)),"4.3 RK4 stage parity");
            check(std::abs(l[0]-energy(y))<1e-12,"4.3 RK4 initial energy");
            for (int i=0;i<10;++i) rk4(y);
            double phase = 0;
            for (size_t i=0;i<y.size();++i) {
                phase += std::atan2(y[i][1],y[i][0]);
                for (int j=0;j<7;++j) check(std::abs(x[i][j]-y[i][j])<1e-12,"4.3 RK4 state");
            }
            check(std::abs(l[2]-phase)<1e-12 && std::abs(l[1]-energy(y))<1e-12 &&
                  std::abs(energy(x)-initial)<1e-9,"4.3 RK4 phase and energy conservation");
        }
    });
}

void csv(const fs::path& dir) {
    const std::string input = "examples/cli_csv_stats.jots";
    const std::string zero = s3::windows ? "csv0.exe" : "csv0", one = s3::windows ? "csv1.exe" : "csv1";
    const auto [rc,log] = cli(dir,"build --no-cache "+input+" --format "+s3::native+" -o "+zero);
    check(!rc && log.contains("JOT-HYBRID/8 VERIFIED"),log);
    s3::build(dir,input,one);
    put(dir/"data.csv","id,x\r\na,1\r\n\r\nb,4\r\n");
    put(dir/"signed.csv","-1\n\n1");
    put(dir/"none.csv","x,y\n\n");
    for (auto exe : {dir/zero,dir/one}) {
        s1::run(exe,{"data.csv","1"},0,"count=2\nmean=2.500000\nstddev=2.121320\nmedian=2.500000\ngeomean=2.000000\n");
        s1::run(exe,{"signed.csv"},0,"count=2\nmean=0.000000\nstddev=1.414214\nmedian=0.000000\ngeomean=nan\n");
        s1::run(exe,{},1,"usage: cli_csv_stats <file.csv> [column]\n");
        s1::run(exe,{"absent43.csv"},2,"error: cannot read the file\n");
        s1::run(exe,{"data.csv","bad"},3,"error: no numeric values in the column\n");
        s1::run(exe,{"none.csv"},3,"error: no numeric values in the column\n");
    }
}


bool accepted(const fs::path& dir,const std::string& src,bool stage1,const std::string& file="qa43.jots") {
    put(dir/file,src);
    if (stage1) {
        const auto [rc,line] = s1::child(dir/s3::compiler,{file,"--verify"});
        check(rc ? rc<=9 && line==std::format("ERROR {}\n",rc) : line.starts_with("VERIFIED qa43 ("),file+" "+line);
        return !rc;
    }
    const auto [rc,line] = cli(dir,"verify --no-cache "+file);
    check(rc ? line.contains("REJECTED") : line.contains("RESULT: VERIFIED"),file+" "+line);
    return !rc;
}

std::string simple() {
    return local(2,"%a:u64 = load.scalar<u64>(%s, 1)\n  wave.return(%a)");
}

std::string chain(int count) {
    std::string helpers;
    for (int i=0;i<count;++i)
        helpers += std::format("@fn f{}() -> u64 {{\n  proof.stack_bound(1024)\n"
            "  %b:local_mut<u64, 256> = local.buf<u64, 256>()\n  %x:u64 = {}\n  wave.return(%x)\n}}\n",
            i,i ? std::format("call.direct(f{})",i-1) : "load.scalar<u64>(%b, 0)");
    return local(2,std::format("%a:u64 = call.direct(f{})\n  wave.return(%a)",count-1),helpers);
}

std::string declarations(int n) {
    std::string s;
    for (int i=0;i<n;++i)
        s += std::format("@type struct T{} {{\n  field x:u64 @offset(0)\n  layout size=8 align=8\n}}\n",i);
    return change(simple(),"@axiom",s+"@axiom");
}

const std::string raw_index = R"(%k:u64 = iadd(%i, 0)
    proof.bounds(%k < 3)
    %x:f64 = struct.load_elem(V, %i, data.pos, %k)
    struct.store_elem(V, %i, data.pos, %k, %x))";

auto bad_indices() {
    const auto s = rows(raw_index);
    const auto large = change(change(change(s,"f64,3","f64,4097"),"size=24","size=32776"),"size=64","size=32800");
    return std::array<std::pair<std::string,std::string>,4>{{
        {"missing witness",change(s,"    proof.bounds(%k < 3)\n","")},
        {"L greater than K",change(s,"%k < 3","%k < 4")},
        {"closed sibling witness",change(s,"proof.bounds(%k < 3)",
             "%c:bool = cmp.lt(%k, 3)\n    wave.if (%c) {\n      proof.bounds(%k < 3)\n    }")},
        {"dynamic K=4097",large}
    }};
}

void negative(const fs::path& dir) {
    const auto e = enum_unit();
    for (bool stage1 : {false,true}) {
        auto reject = [&](const std::string& src,std::string what) {
            check(!accepted(dir,src,stage1),std::format("4.3 Stage {} accepts {}",int(stage1),what));
        };
        reject(change(e,"@tag(0)","@tag(37)"),"duplicate enum tag");
        reject(change(e,"@tag(37)","@tag(256)"),"oversize enum tag");
        reject(change(e,"payload_offset=8","payload_offset=0"),"overlapping enum");
        reject(change(e,"Some, val","Empty, val"),"missing variant payload");
        reject(change(e,"Some, val","Some, bad"),"unknown payload");
        reject(change(rows(copy_fields),"data.pos, 2)","data.pos, 3)"),"literal overrun");
        reject(change(rows(copy_fields),"data.pos, 2)","data.bad, 2)"),"unknown path");
        reject(local(0,"wave.return(N)"),"zero local");
        reject(local(257,"wave.return(N)"),"2056 byte local");
        reject(local(256,"%t:local_mut<u64, 256> = local.buf<u64, 256>()\n"
                    "  %u:local_mut<u64, 8> = local.buf<u64, 8>()\n  wave.return(N)"),"oversized frame");
        reject(local(2,"wave.return(%s)"),"return local");
        reject(program("N:u64, V:region_mut<u64,N>","N, V","N=>rcx, V=>rdx",R"(%s:local_mut<u64, 2> = local.buf<u64, 2>()
  wave.for %i = 0 to N step 1 {
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    store.scalar(V, %i, %s)
  }
  wave.return(N))",change(scalar_req,"V, 1","V, 8")),"local address in external region");
        check(accepted(dir,chain(7),stage1),"4.3 seven-frame chain");
        reject(chain(8),"over 16384 byte chain");
        reject(many(13,12),"13 entry arguments");
        reject(many(12,13),"13 helper arguments");
        check(accepted(dir,declarations(40),stage1),"4.3 forty type declarations");
        check(accepted(dir,many(8,8),stage1),"4.3 eight arguments in library mode");
        for (std::string fmt : {"pe-exe","elf-exe"}) {
            const auto [rc,line] = stage1 ? s1::child(dir/s3::compiler,{"qa43.jots","eight43",fmt}) :
                cli(dir,"build --no-cache qa43.jots --format "+fmt+" -o eight43");
            check(rc && (stage1 ? line=="ERROR 5\n" : line.contains("aot.exe_requires_self_provisioned_params")),"4.3 "+fmt+" eight args "+line);
        }
    }
    for (const auto& [what,src] : bad_indices())
        check(s2::diagnostic(parse(src),"ir.elem_bounds") && !compile_unit(parse(src)),what);
    check(accepted(dir,declarations(64),false),"4.3 Stage 0 64 types");
    check(!accepted(dir,local(2,"%x:u64 = load.scalar<u64>(%s, 2)\n  wave.return(%x)"),false),"4.3 local OOB");
    check(!accepted(dir,change(rows(copy_fields),"array<f64,3>","array<f64, 3>"),false),"4.3 whitespace inside array");
    put(dir/"stack43.jots",chain(8));
    s1::run(dir/s3::compiler,{"stack43.jots","--verify"},8,"ERROR 8\n");
}

void imports(const fs::path& dir) {
    fs::create_directories(dir/"a43/b/c/d/e");
    const std::string edge = "@import \"lib/z43_0.jots\"\n";
    std::string fan;
    for (int i=0;i<257;++i) {
        const auto path = std::format("lib/z43_{}.jots",i);
        put(dir/path,std::format("@fn help{}() -> u64 {{\n  proof.stack_bound(64)\n  %x:u64 = const.u64({})\n  wave.return(%x)\n}}\n",i,i));
        if (i<256) fan += "@import \""+path+"\"\n";
    }
    for (bool stage1 : {false,true}) {
        check(accepted(dir,edge+edge+simple(),stage1,"a43/b/c/d/f.jots"),"4.3 ancestor four and duplicate");
        check(!accepted(dir,edge+simple(),stage1,"a43/b/c/d/e/f.jots"),"4.3 ancestor five");
        check(!accepted(dir,"@import \"../lib/z43_0.jots\"\n"+simple(),stage1,"a43/f.jots"),"4.3 traversal");
        check(accepted(dir,fan+simple(),stage1),"4.3 256 imports");
        check(!accepted(dir,fan+"@import \"lib/z43_256.jots\"\n"+simple(),stage1),"4.3 257 imports");
    }
}

void literals(const fs::path& dir) {
    const auto src = local(2,R"(%b:u8 = const.load<u8>(MSG, N)
  %t:u64 = cast.zext<u64>(%b)
  %n:u64 = const.len(MSG)
  %a:u64 = iadd(%t, %n)
  wave.return(%a))",R"j(@const bytes MSG = utf8("a\n\r\t\\\"\0\xFf")
)j");
    const auto ir = parse(src);
    const auto bytes = serialize_jotb(ir);
    check(serialize_jotb(require(deserialize_jotb(bytes)))==bytes && parse(format_jots(ir))==ir,"4.3 utf8 bijection");
    put(dir/"lit43.jots",src);
    const auto [rc,fmt] = cli(dir,"fmt lit43.jots");
    check(!rc && fmt==format_jots(ir) && parse(fmt)==ir,"4.3 fmt preserves escaped bytes");
    using F = U (*)(U,uint8_t*);
    both<F>(dir,fmt,[](F a,F b) {
        const uint8_t want[]{'a',10,13,9,92,34,0,255,0};
        uint8_t v[9]{};
        for (U i=0;i<9;++i) check(a(i,v)==8u+want[i] && b(i,v)==8u+want[i],"4.3 const.len and const.load");
    });
    for (int c : {1,9,31,127,128,255}) for (bool stage1 : {false,true})
        check(!accepted(dir,change(src,"\"a","\""+std::string(1,char(c))),stage1),"4.3 raw control / non-ASCII");
}

void diagnostics(const fs::path& dir) {
    put(dir/"diag43.jots","@unit qa43\nbroken\n");
    s1::run(dir/s3::compiler,{"diag43.jots","--verify"},4,"ERROR 4\n");
    s1::run(dir/s3::compiler,{"diag43.jots","--verify","--diag"},4,"ERROR 4 (parse) diag43.jots:2\n");
    const auto [rc,json] = cli(dir,"verify --no-cache diag43.jots --json");
    check(rc && json.contains("\"schema\":\"jot.verify/1\"") && json.contains("\"verdict\":\"REJECTED\"") &&
          !json.contains('^') && !json.contains(" | "),json);
    const auto exe = fs::path(__FILE__).parent_path().parent_path()/"bin"/(s3::windows ? "jot.exe" : "jot");
    for (auto verb : {L"verify",L"fmt",L"build --format dll -o diag43.dll",L"run"}) {
        const auto [status,err] = review_cli_json(dir,std::wstring(L"jot.exe ")+verb+L" diag43.jots",exe,true);
        check(status && err.contains("diag43.jots:2:1:") && err.contains("2 | broken") && err.contains("| ^"),"4.3 diagnostic "+err);
    }
}


std::string provenance() {
    return rows(R"(%k:u64 = bit.and(%i, 1)
    proof.bounds(%k < 2)
    %x:f64 = struct.load_elem(V, %i, pos, 2)
    %y:f64 = struct.load_field(V, %i, dst)
    struct.store_elem(V, %i, pos, 0, %y)
    struct.store_elem(V, %i, pos, 1, %y)
    struct.store_elem(V, %i, pos, 2, %y)
    struct.store_elem(V, %i, pos, %k, %y)
    struct.store_field(V, %i, dst, %x))",R"(@type struct Row {
  field dst:f64 @offset(8)
  field pos:array<f64,3> @offset(24)
  layout size=64 align=8
}
)");
}

void decoder(const fs::path& dir,auto expect) {
    s5::with_certifier(dir,[&](const auto& run,const auto&) {
        const auto test = [&](Bytes code,bool valid,const char* name) {
            code.insert(code.end(),{0xc5,0xf8,0x77,0xc3});
            expect(verify_machine_code(code).verified==valid,std::format("4.3 Stage 0 {}",name).c_str());
            expect(run({code})==(valid ? 0u : 8u),std::format("4.3 Stage 1 {}",name).c_str());
        };
        // Invalid streams are supplied only to the two decoders.
        for (uint8_t op=8;op<=11;++op) {
            const uint8_t prefix = op<10 ? 0x7d : 0x79;
            for (uint8_t mode=8;mode<=11;++mode)
                test({0xc4,0xe3,prefix,op,0xc1,mode},true,std::format("vround opcode {} mode {}",op,mode).c_str());
            test({0xc4,0xe3,prefix,op,0xc1,4},false,"vround MXCSR mode");
            test({0xc4,0xe3,prefix,op,0xc1,12},false,"vround reserved mode");
            test({0xc4,0xe3,uint8_t(prefix-1),op,0xc1,8},false,"vround bad pp");
            if (op<10) test({0xc4,0xe3,0x75,op,0xc1,8},false,"packed vround reserved vvvv");
            else test({0xc4,0xe3,0x7d,op,0xc1,8},false,"scalar vround L=1");
        }
        test({0xc5,0xf5,0xd4,0xc2},true,"vpaddq");
        test({0xc5,0xf5,0xfb,0xc2},true,"vpsubq");
        test({0xc5,0xf4,0xd4,0xc2},false,"vpaddq invalid pp");
        test({0xc5,0xfc,0x5b,0xc1},true,"vcvtdq2ps");
        test({0xc5,0xf4,0x5b,0xc1},false,"vcvtdq2ps reserved vvvv");
        test({0xc5,0xf5,0xc2,0xc2,1},true,"vcmppd");
        test({0xc4,0xe3,0x75,0x4b,0xc2,0x30},true,"vblendvpd");
        test({0xc4,0xe3,0x74,0x4b,0xc2,0x30},false,"vblendvpd invalid pp");
        test({0xc4,0xe3,0x7d,0xff,0xc1,8},false,"unverified opcode");
    });
}

void gate(const UnitIR& ir,std::initializer_list<GA> args,U want,const char* label,auto expect) {
    const auto obj = require(compile_unit(ir));
    const auto cert = certify_unit(ir,obj.code);
    const auto v = verify_ir(ir);
    check(cert.verified && v.ok,"4.3 certified gate fixture");
    const auto exe = require(ExecutableUnit::load(obj.code,cert,obj.abi,v.contract.min_align));
    const auto result = ffi_call_wave_generic(exe,v.contract,args);
    expect(result && result->gpr_bits==want,label);
}
} // namespace phase43

void test_phase_4_3(const fs::path& dir) {
    using namespace phase43;
    const auto root = fs::path(__FILE__).parent_path().parent_path();
    fs::create_directories(dir/"lib");
    fs::create_directories(dir/"kernels");
    fs::create_directories(dir/"examples");
    for (const auto& e : fs::directory_iterator(root/"lib"))
        if (e.path().extension()==".jots") fs::copy_file(e.path(),dir/"lib"/e.path().filename(),fs::copy_options::overwrite_existing);
    for (const auto* f : {"kernels/fft_self_contained_f32.jots","kernels/ode_rk4_nbody_f64.jots","examples/cli_csv_stats.jots"})
        fs::copy_file(root/f,dir/f,fs::copy_options::overwrite_existing);
    const auto must = [](bool ok,const char* name) { check(ok,name); };
    numbers(dir);
    vector_round<float>(dir,false,must);
    vector_round<double>(dir,false,must);
    vectors(dir,false,must);
    vectors(dir,true,must);
    fields(dir,copy_fields,false);
    fields(dir,indexed,true);
    fields(dir,change(indexed,"proof.affine_bounds(%k < 3)","proof.affine_bounds(%k + 0 < 3)\n      proof.bounds(%k < 3)"),true);
    run_local(dir);
    arguments(dir);
    enums(dir);
    negative(dir);
    literals(dir);
    imports(dir);
    diagnostics(dir);
    math_grid<double>(dir,must);
    math_grid<float>(dir,must);
    randoms(dir);
    strings(dir);
    sorts(dir);
    fft(dir);
    ode(dir);
    csv(dir);
}

template<class Expect>
void review_phase_4_3(const fs::path& dir,Expect expect) {
    using namespace phase43;
    for (const auto& [name,src] : bad_indices())
        expect(!accepted(dir,src,true),("4.3 Stage 1 element index "+name).c_str());
    for (std::string op : {"%v:u64 = load.scalar<u64>(%s, 2)","store.scalar(%s, 2, N)"}) {
        const bool load = op.starts_with("%");
        const auto src = local(2,op+(load ? "\n  wave.return(%v)" : "\n  wave.return(N)"));
        expect(!accepted(dir,src,true),load ? "4.3 Stage 1 local load at N" : "4.3 Stage 1 local store at N");
    }
    expect(!accepted(dir,change(rows(copy_fields),"array<f64,3>","array<f64, 3>"),true),"4.3 Stage 1 whitespace in array");
    const bool forty_one = accepted(dir,declarations(41),true);
    if (!forty_one) s1::run(dir/s3::compiler,{"qa43.jots","--verify"},7,"ERROR 7\n");
    expect(forty_one,"4.3 Stage 1 type declaration 41");
    expect(accepted(dir,declarations(64),true),"4.3 Stage 1 type declaration 64");
    const auto lit = file25(dir/"lit43.jots");
    const auto [rc,line] = s1::child(dir/s3::compiler,{"lit43.jots","--verify"});
    expect(!rc && line.contains("ir_root="+to_hex(merkle_root(parse(lit)))),"4.3 Stage 1 mixed-case hex escape IR root");
    expect(accepted(dir,provenance(),false),"4.3 Stage 0 pos[2] to V@8 across dynamic store");
    expect(accepted(dir,enum_unit(),false),"4.3 Stage 0 hybrid enum.store");
    expect(accepted(dir,scalar("f32","f32","fceil(x)"),false),"4.3 Stage 0 hybrid f32 result");
    expect(accepted(dir,vector_source<double>("%b:v<4,f64> = fneg(%a)"),false),"4.3 Stage 0 hybrid vector fneg");
    vector_round<float>(dir,true,expect);
    vector_round<double>(dir,true,expect);
    uint8_t v = 0;
    const auto args = GA::region_mut(&v,1);
    gate(parse(local(256,local_body,bump)),{GA::u64(1),args},17,"4.3 FFI entry local area",expect);
    gate(parse(chain(7)),{GA::u64(1),args},0,"4.3 FFI local call graph",expect);
    static_assert(offsetof(abi::KernelCtxExt,arg_ext)==320 && sizeof(abi::KernelCtxExt)==384);
    U want = 0;
    for (U i=1;i<=12;++i) want = want*17+i;
    gate(parse(many(12,12)),{GA::u64(1),args,GA::u64(3),GA::u64(4),GA::u64(5),GA::u64(6),GA::u64(7),
         GA::u64(8),GA::u64(9),GA::u64(10),GA::u64(11),GA::u64(12)},want,"4.3 FFI KernelCtxExt slots",expect);
    decoder(dir,expect);
}


// 45. Phase 4.4. Run the same source under the supervisor and both native
// emitters. All files, including the server's output, live in the bootstrap dir.
namespace phase44 {
using s4::U;
using s4::change;
using s1::put;
using phase43::cli;
using Images = std::array<fs::path,2>;

Images images(const fs::path& dir, std::string input, std::string name, std::string flags = {}) {
    const auto zero = name+"0.exe", one = name+"1.exe";
    const auto [rc,log] = cli(dir,"build --no-cache "+input+" --format "+s3::native+" -o "+zero+" "+flags);
    check(!rc && log.contains("JOT-HYBRID/8 VERIFIED"),input+" "+log);
    const auto [status,verdict] = s1::child(dir/s3::compiler,{input,"--verify"});
    check(!status && verdict.contains(" cert=") &&
          verdict.contains(" ir_root="+to_hex(merkle_root(s2::load(dir/input)))),input+" "+verdict);
    s3::build(dir,input,one);
    return {dir/zero,dir/one};
}

std::string unit(std::string grants, std::string body, std::string decl = {}, int words = 4) {
    std::string init;
    for (int i=0; i<words; ++i) init += std::format("store.scalar(M, {}, %z)\n  ",i);
    auto src = phase43::program("V:region_mut<u8,64>, B:region_mut<u8,64>, M:region_mut<u64,"+std::to_string(words)+">",
        "V, B, M","V=>rcx, B=>rdx, M=>r8", R"(%none:u64 = const.u64(18446744073709551615)
  %z:u64 = const.u64(0)
  wave.for %i = 0 to 64 step 1 unroll(1) {
    proof.terminates(steps = 64)
    proof.affine_bounds(%i < 64)
    %ch:u8 = const.u8(65)
    store.scalar(V, %i, %ch)
    %zero:u8 = const.u8(0)
    store.scalar(B, %i, %zero)
  }
  )"+init+body,R"(req proof.align(V, 8)
  req proof.align(B, 8)
  req proof.align(M, 8)
  req region.disjoint(V, B)
  req region.disjoint(V, M)
  req region.disjoint(B, M)
  ensures writes(V, B, M))");
    return change(src,"@unit qa43\n@cap.grant(none)","@cap.grant("+grants+")\n"+decl+"@unit qa43");
}

// Keep the index of a bad result in the exit status (also visible in jot run).
struct Probe {
    std::string code, result = "%z";
    int index = 0;
    void add(std::string line) { code += line+"\n  "; }
    void eq(std::string expr, std::string want) {
        const auto n = std::to_string(++index);
        add("%v"+n+":u64 = "+expr);
        add("%ok"+n+":bool = cmp.eq(%v"+n+", "+want+")");
        add("%rc"+n+":u64 = select.scalar(%ok"+n+", "+result+", "+n+")");
        result = "%rc"+n;
    }
    std::string body() const { return code+"wave.return("+result+")"; }
};

std::string supervised(const fs::path& dir, std::string grants, std::string flags, DWORD rc = 0) {
    const auto [status,log] = cli(dir,"run probe44.jots --json --no-cache --sandbox . --allow "+grants+" "+flags);
    check(status==rc && log.contains(R"("result":"0")"),"4.4 supervised "+grants+" "+log);
    return log;
}

void exercise(const fs::path& dir, std::string grants, const Probe& p, std::string decl = {},
              std::string imp = {}, DWORD rc = 0, std::string flags = {}) {
    put(dir/"probe44.jots",imp+unit(grants,p.body(),decl));
    supervised(dir,grants,flags,rc);
    for (auto& exe : images(dir,"probe44.jots","probe44",flags)) s1::run(exe,{},0);
}

struct Environment {
    std::string name, old;
    bool present = false;
    static void set(const char* key, const char* value) {
#ifdef _WIN32
        check(!_putenv_s(key,value ? value : ""),"4.4 set environment");
#else
        check(!(value ? setenv(key,value,1) : unsetenv(key)),"4.4 set environment");
#endif
    }
    Environment(std::string key,const char* value) : name(std::move(key)) {
#ifdef _WIN32
        char* p = nullptr;
        size_t n = 0;
        check(!_dupenv_s(&p,&n,name.c_str()),"4.4 save environment");
        if (p) { old = p; present = true; std::free(p); }
#else
        if (const char* p = std::getenv(name.c_str())) { old = p; present = true; }
#endif
        set(name.c_str(),value);
    }
    ~Environment() {
#ifdef _WIN32
        _putenv_s(name.c_str(),old.c_str());
#else
        if (present) setenv(name.c_str(),old.c_str(),1);
        else unsetenv(name.c_str());
#endif
    }
};

void streaming(const fs::path& dir) {
    const Environment env("JOT_QA44","yes");
    const Environment absent("JOT_NO_44",nullptr);
    const std::string grants = "stdio,args,env,clock,fs_read,fs_write";
    Probe p;
    p.eq("cap.stdio_read(B, 64)","3");
    p.eq("cap.stderr_write(B, 3)","3");
    p.eq("cap.args_count()","4");
    p.eq("cap.args_copy(0, V, 64)","8");
    p.eq("cap.env_get(V, 8, B, 3)","3");
    p.eq("cap.stdio_write(B, 3)","3");
    p.eq("cap.sleep_ns(1000000)","0");
    p.eq("cap.args_copy(1, V, 64)","3");
    p.eq("cap.fs_mkdir(V, 3)","0");
    p.eq("cap.fs_stat(V, 3, M)","0");
    p.eq("load.scalar<u64>(M, 1)","1");
    p.eq("cap.args_copy(2, V, 64)","5");
    p.add("%w:u64 = cap.fs_open(V, 5, 14)");
    p.eq("cap.fs_fd_write(%w, B, 3)","3");
    p.eq("cap.fs_close(%w)","0");
    p.add("%a:u64 = cap.fs_open(V, 5, 18)");
    p.eq("cap.fs_seek(%a, 0, 0)","0");
    p.eq("cap.fs_fd_write(%a, B, 3)","3");
    p.eq("cap.fs_close(%a)","0");
    p.eq("cap.fs_stat(V, 5, M)","0");
    p.eq("load.scalar<u64>(M, 0)","6");
    p.eq("load.scalar<u64>(M, 1)","0");
    p.add("%r:u64 = cap.fs_open(V, 5, 1)");
    p.eq("cap.fs_seek(%r, 1, 0)","1");
    p.eq("cap.fs_seek(%r, 2, 1)","3");
    p.eq("cap.fs_seek(%r, %none, 2)","5");
    p.eq("cap.fs_fd_read(%r, B, 64)","1");
    p.eq("cap.fs_fd_read(%r, B, 64)","0");
    p.eq("cap.fs_close(%r)","0");
    p.eq("cap.args_copy(3, V, 64)","5");
    p.add("%second:u64 = cap.fs_open(V, 5, 6)");
    p.eq("cap.fs_close(%second)","0");
    p.eq("cap.fs_readdir(V, 3, B, 4)","4");
    p.eq("cap.stdio_write(B, 4)","4");
    p.eq("cap.fs_remove(V, 5)","0");
    p.eq("cap.args_copy(2, V, 64)","5");
    p.eq("cap.fs_remove(V, 5)","0");
    p.eq("cap.fs_remove(V, 3)","0");
    put(dir/"probe44.jots",unit(grants,p.body()));
    put(dir/"input44","err");
    const std::string opts = "--max-io-mb 0 --max-io-ops 0";
    const auto log = supervised(dir,grants,opts+" --stdin-file input44 --arg JOT_QA44 --arg d44 --arg d44/x --arg d44/a --env JOT_QA44=abc");
    check(log.contains(R"("stderr_text":"err")") && log.contains(R"("stdout_hex":"61 62 63 61 0a 78 0a")"),log);
    for (const auto& exe : images(dir,"probe44.jots","stream44",opts))
        s1::run(exe,{"JOT_QA44","d44","d44/x","d44/a"},0,"erryesa\nx\n","err");

    Probe bad;
    bad.eq("cap.args_copy(0, V, 64)","8");
    bad.eq("cap.env_get(V, 8, B, 2)","%none");
    bad.add("%nul:u8 = const.u8(0)");
    bad.add("store.scalar(V, 2, %nul)");
    bad.eq("cap.env_get(V, 8, B, 64)","%none");
    bad.eq("cap.args_copy(1, V, 64)","9");
    bad.eq("cap.env_get(V, 9, B, 64)","%none");
    bad.eq("cap.args_copy(2, V, 64)","7");
    bad.eq("cap.fs_open(V, 7, 33)","%none");
    bad.eq("cap.fs_open(V, 7, 0)","%none");
    bad.eq("cap.fs_open(V, 7, 9)","%none");
    bad.add("%fd:u64 = cap.fs_open(V, 7, 1)");
    bad.eq("cap.fs_fd_write(%fd, B, 1)","%none");
    bad.eq("cap.fs_seek(%fd, %none, 0)","%none");
    bad.eq("cap.fs_seek(%fd, 0, 3)","%none");
    bad.eq("cap.fs_close(%fd)","0");
    bad.eq("cap.fs_close(%fd)","%none");
    bad.eq("cap.fs_close(65)","%none");
    bad.add("%wo:u64 = cap.fs_open(V, 7, 2)");
    bad.eq("cap.fs_fd_read(%wo, B, 1)","%none");
    bad.eq("cap.fs_close(%wo)","0");
    // A single free slot would let the last open succeed.
    for (int i=0; i<64; ++i) bad.add(std::format("%fd{}:u64 = cap.fs_open(V, 7, 1)",i));
    bad.eq("cap.fs_open(V, 7, 1)","%none");
    bad.eq("iadd(%fd63, 0)","65600");  // slot 64, first generation
    bad.eq("cap.fs_close(%fd63)","0");
    put(dir/"probe44.jots",unit(grants,bad.body()));
    supervised(dir,grants,"--env-pass JOT_QA44 --arg JOT_QA44 --arg JOT_NO_44 --arg input44",6);
    for (const auto& exe : images(dir,"probe44.jots","bad44"))
        s1::run(exe,{"JOT_QA44","JOT_NO_44","input44"},0);
    put(dir/"probe44.jots",unit("clock","%s:u64 = cap.sleep_ns(3000000000)\n  wave.return(%s)"));
    const auto start = GetTickCount64();
    const auto [rc,timeout] = cli(dir,"run probe44.jots --no-cache --json --allow clock --timeout-ms 25");
    check(rc && timeout.contains(R"("tripped":true)") && timeout.contains(R"("result_is_u64_max":true)") &&
          GetTickCount64()-start < 2500,"sleep deadline "+timeout);
}

void arenas(const fs::path& dir) {
    Probe p;
    p.eq("cap.arena_create(0, 8)","%none");
    p.eq("cap.arena_create(9, 8)","%none");
    p.add("%big:u64 = const.u64(4294967297)");
    p.eq("cap.arena_create(1, %big)","%none");
    p.add("%h:u64 = cap.arena_create(8, 128)");
    p.eq("cap.arena_len(%h)","8");
    p.eq("cap.arena_write(%h, 1, V, 8)","%none");
    p.eq("cap.arena_read(%h, %none, B, 2)","%none");
    p.eq("cap.arena_write(%h, %none, V, 2)","%none");
    p.eq("cap.arena_grow(%h, 129)","%none");
    p.eq("cap.arena_grow(%h, 128)","128");
    p.eq("cap.arena_grow(%h, 4)","128");
    p.eq("cap.arena_read(%h, 120, M, 8)","8");
    p.eq("load.scalar<u64>(M, 0)","0");
    p.eq("cap.arena_write(%h, 120, V, 8)","8");
    p.eq("cap.arena_read(%h, 120, M, 8)","8");
    p.add("%packed:u64 = const.u64(4702111234474983745)");
    p.eq("load.scalar<u64>(M, 0)","%packed");
    p.eq("cap.arena_free(%h)","0");
    for (auto op : {"len(%h)","read(%h, 0, B, 1)","write(%h, 0, V, 1)","grow(%h, 9)","free(%h)"})
        p.eq(std::string("cap.arena_")+op,"%none");
    p.eq("cap.ffi_call(63, V, 8, B, 8)","%none");
    p.eq("cap.ffi_call(64, 1, 2, 3, 4)","%none");
    exercise(dir,"alloc,ffi",p,{},{},6);

    Probe quota;
    quota.add("%a:u64 = cap.arena_create(524288, 1048576)");
    quota.add("%b:u64 = cap.arena_create(524288, 524288)");
    quota.eq("cap.arena_grow(%a, 524289)","%none");
    quota.eq("cap.arena_len(%a)","524288");
    quota.eq("cap.arena_create(1, 1)","%none");
    quota.eq("cap.arena_free(%b)","0");
    quota.eq("cap.arena_grow(%a, 1048576)","1048576");
    quota.eq("cap.arena_free(%a)","0");
    put(dir/"probe44.jots",unit("alloc",quota.body()));
    check(supervised(dir,"alloc","--max-alloc-mb 1",6).contains("cap.quota_exceeded"),"arena quota");
    const auto [status,log] = cli(dir,"build --no-cache probe44.jots --format "+std::string(s3::native)+
                                     " -o quota44.exe --max-alloc-mb 1");
    check(!status,log);
    s1::run(dir/"quota44.exe",{},0);

    Probe d;
    d.add("%h:u64 = cap.arena_create(1, 64)");
    d.eq("call.direct(dyn_push_u64, %h, 0, 123, M)","8");
    d.add("%x:f64 = const.f64(-2.5)");
    d.eq("call.direct(dyn_push_f64, %h, 8, %x, M)","16");
    d.eq("call.direct(dyn_push_bytes, %h, 16, V, 64, 8)","24");
    d.eq("call.direct(dyn_get_u64, %h, 0, M)","123");
    d.add("%y:f64 = call.direct(dyn_get_f64, %h, 1, M)");
    d.add("%bits:u64 = cast.bitcast_f64_to_u64(%x)");
    d.eq("cast.bitcast_f64_to_u64(%y)","%bits");
    d.eq("call.direct(dyn_push_u64, %h, %none, 9, M)","%none");
    d.eq("call.direct(dyn_get_u64, %h, %none, M)","%none");
    d.eq("cap.arena_free(%h)","0");
    auto src = change(unit("alloc",d.body(),{},1),"dim: V -> scalar","dim: V -> scalar, oracle: spec(V,B,M) == 0");
    src = change(src,"ensures writes",R"(req proof.borrow(V, exclusive)
  req proof.borrow(B, exclusive)
  req proof.borrow(M, exclusive)
  ensures writes)");
    put(dir/"probe44.jots","@import \"lib/dynvec.jots\"\n"+src);
    supervised(dir,"alloc","");
    for (auto& exe : images(dir,"probe44.jots","dyn44")) s1::run(exe,{},0);
}

void network(const fs::path& dir) {
    Probe denied;
    denied.eq("cap.net_tcp_listen(0, 0)","%none");
    denied.eq("cap.net_udp_bind(0, 0)","%none");
    denied.eq("cap.net_tcp_connect(2130706434, 1, 1)","%none");
    put(dir/"probe44.jots",unit("net",denied.body()));
    check(supervised(dir,"net","",6).contains("cap.sandbox_denied"),"4.4 loopback policy");

    Probe p;
    p.add("%ip:u64 = const.u64(2130706433)");
    p.add("%timeout:u64 = isub(%none, 1)");
    p.add("%l:u64 = cap.net_tcp_listen(%ip, 0)");
    p.add("%port:u64 = cap.net_local_port(%l)");
    p.eq("cap.net_tcp_accept(%l, 0)","0");
    p.add("%c:u64 = cap.net_tcp_connect(%ip, %port, 2000)");
    p.add("%s:u64 = cap.net_tcp_accept(%l, 2000)");
    p.eq("cap.net_recv(%s, B, 1, 1)","%timeout");
    p.eq("cap.net_send(%c, V, 1)","1");
    p.eq("cap.net_recv(%s, B, 1, 2000)","1");
    p.add("%tcp:u8 = load.scalar<u8>(B, 0)");
    p.eq("cast.zext<u64>(%tcp)","65");
    p.eq("cap.net_close(%c)","0");
    p.eq("cap.net_recv(%s, B, 1, 2000)","0");
    p.eq("cap.net_close(%s)","0");
    p.eq("cap.net_close(%l)","0");
    exercise(dir,"net",p);
    p = Probe{};
    p.add("%ip:u64 = const.u64(2130706433)");
    p.add("%a:u64 = cap.net_udp_bind(%ip, 0)");
    p.add("%b:u64 = cap.net_udp_bind(%ip, 0)");
    p.add("%pa:u64 = cap.net_local_port(%a)");
    p.add("%pb:u64 = cap.net_local_port(%b)");
    p.eq("cap.net_udp_send_to(%a, %ip, %pb, V, 5)","5");
    p.eq("cap.net_udp_recv_from(%b, B, 64, M, 2000)","5");
    p.eq("load.scalar<u64>(M, 0)","%ip");
    p.eq("load.scalar<u64>(M, 1)","%pa");
    p.add("%udp:u8 = load.scalar<u8>(B, 4)");
    p.eq("cast.zext<u64>(%udp)","65");
    p.eq("cap.net_close(%a)","0");
    p.eq("cap.net_close(%b)","0");
    put(dir/"probe44.jots",unit("net",p.body(),{},2));
    supervised(dir,"net","");
    for (const auto& exe : images(dir,"probe44.jots","net44")) s1::run(exe,{},0);
}

extern "C" U scalar44(U a,U b,U c,U d) { return 1000*a + 100*b + 10*c + d; }
int copies44 = 0;
extern "C" U copy44(U src,U n,U dst,U size) {
    ++copies44;
    if (n != size || n > 64) return 0;
    std::memcpy(reinterpret_cast<void*>(dst),reinterpret_cast<const void*>(src),size_t(n));
    return n;
}

void ffi() {
    Probe p;
    p.eq("cap.ffi_call(0, 1, 2, 3, 4)","1234");
    p.eq("cap.ffi_call(63, B, 64, V, 64)","64");
    p.eq("cap.ffi_call(1, 1, 2, 3, 4)","%none");
    p.eq("cap.ffi_call(63, B, 65, V, 64)","%none");
    p.eq("cap.ffi_call(63, B, 64, V, 65)","%none");
    p.eq("cap.ffi_call(63, V, 1, B, 1)","%none");
    auto src = change(unit("ffi",p.body()),"B:region_mut","B:region");
    src = change(src,"%zero:u8 = const.u8(0)\n    store.scalar(B, %i, %zero)",
                 "%from:u8 = load.scalar<u8>(B, %i)\n    %inv:u8 = bit.xor(%from, 255)\n    store.scalar(V, %i, %inv)");
    src = change(src,"writes(V, B, M)","writes(V, M)");
    const s1::Entry entry(parse(src));
    const auto contract = verify_ir(entry.ir).contract;
    const auto loaded = require(ExecutableUnit::load(entry.code,entry.cert,generic_abi,contract.min_align));
    alignas(64) uint8_t src_bytes[64]{}, dst[64]{};
    alignas(64) U meta[4]{};
    std::iota(std::begin(src_bytes),std::end(src_bytes),uint8_t(1));
    const std::array args{GA::region_mut(dst,64,64),GA::region(src_bytes,64,64),GA::region_mut(meta,4,64)};
    CapPolicy policy;
    policy.allowed_caps = kCapFfi;
    policy.ffi_table[0].fn = scalar44;
    auto& slot = policy.ffi_table[63];
    slot.fn = copy44;
    slot.args[0] = {FfiArgKind::ReadBuf,1};
    slot.args[2] = {FfiArgKind::WriteBuf,3};
    copies44 = 0;
    const auto r = require(ffi_call_wave_supervised(loaded,contract,args,policy));
    check(!r.value.gpr_bits && copies44 == 1 && std::ranges::equal(dst,src_bytes) &&
          r.io.last_error == "cap.buffer_bounds","4.4 FFI policy, scalar ABI, copy and rejected calls");
}

const std::string worker = R"(@fn part(begin:u64, end:u64, In:region<u8,64>, Out:region_mut<u8,64>, extra:u64) -> u64 {
  proof.stack_bound(256)
  %size:u64 = isub(end, begin)
  %ret:u64 = iadd(%size, extra)
  wave.return(%ret)
}
)";

void parallel(const fs::path& dir) {
    Probe p;
    // Each invocation adds extra once, making the number of partitions observable.
    p.eq("cap.parallel_for(part, 0, 2, V, B, 1)","0");
    p.eq("cap.parallel_for(part, 3, 8, V, B, 2)","9");
    p.eq("cap.parallel_for(part, 77, 99, V, B, 2)","141");
    for (int t : {0,1,2,4,8})
        p.eq(std::format("cap.parallel_for(part, 101, {}, V, B, 0)",t),"101");
    exercise(dir,"parallel",p,worker);
}

void invalid_workers(const fs::path& dir,auto expect) {
    const auto src = unit("parallel,clock","%x:u64 = cap.parallel_for(part, 5, 2, V, B, 0)\n  wave.return(%x)",worker);
    for (bool one : {false,true}) {
        const std::string prefix = one ? "4.4 Stage 1 " : "4.4 Stage 0 ";
        const auto accepted = [&](const std::string& code) {
            return phase43::accepted(dir,code,one,"worker44.jots");
        };
        check(accepted(src),prefix+"valid parallel worker");
        const auto reject = [&](std::string name,std::string before,std::string after) {
            expect(!accepted(change(src,before,after)),(prefix+name).c_str());
        };
        reject("impure worker","isub(end, begin)","cap.clock_ns()");
        reject("worker arity",", extra:u64)",", extra:u64, unused:u64)");
        reject("worker scalar type","extra:u64","extra:f64");
        reject("mutable In","In:region<","In:region_mut<");
        reject("read-only Out","Out:region_mut<","Out:region<");
        reject("aliased regions","2, V, B, 0","2, V, V, 0");
        reject("missing disjoint","req region.disjoint(V, B)","");
        reject("worker extent","In:region<u8,64>","In:region<u8,65>");
        reject("worker element type","In:region<u8,64>","In:region<u64,8>");
        reject("missing parallel grant","parallel,clock","clock");
        reject("unknown worker","parallel_for(part,","parallel_for(absent,");
        reject("parallel_for in helper","@unit qa43",R"(@fn nested(A:region<u8,64>, C:region_mut<u8,64>) -> u64 {
  proof.stack_bound(256)
  %y:u64 = cap.parallel_for(part, 1, 1, A, C, 0)
  wave.return(%y)
}
@unit qa43)");
    }
}

// Write the validator verdict, array count, two f64 bit patterns and extracted
// string as a fixed-size record. 0xff denotes a missing key or a failed parse.
void json(const fs::path& dir) {
    auto src = unit("stdio",R"(%n:u64 = cap.stdio_read(B, 64)
  %err:u64 = call.direct(json_validate, B, 64, 0, %n)
  %ok:bool = cmp.eq(%err, 0)
  %valid:u64 = select.scalar(%ok, 1, 0)
  %a:local_mut<f64, 4> = local.buf<f64, 4>()
  %zeroF:f64 = const.f64(0.0)
  store.scalar(%a, 0, %zeroF)
  store.scalar(%a, 1, %zeroF)
  %cnt:u64 = call.direct(json_parse_f64_array, B, 64, 0, %n, %a, 4, M)
  %x:f64 = load.scalar<f64>(%a, 0)
  %y:f64 = load.scalar<f64>(%a, 1)
  %xb:u64 = cast.bitcast_f64_to_u64(%x)
  %yb:u64 = cast.bitcast_f64_to_u64(%y)
  store.scalar(M, 0, %xb)
  store.scalar(M, 1, %yb)
  %where:u64 = call.direct(json_find_key, B, 64, 0, %n, V, 64, 1)
  %len:u64 = call.direct(json_extract_string, B, 64, %where, %n, V, 64)
  %v:u8 = cast.trunc<u8>(%valid)
  %c:u8 = cast.trunc<u8>(%cnt)
  %l:u8 = cast.trunc<u8>(%len)
  store.scalar(B, 0, %v)
  store.scalar(B, 1, %c)
  store.scalar(B, 2, %l)
  %w:u64 = cap.stdio_write(B, 3)
  %w2:u64 = cap.stdio_write(M, 16)
  %w3:u64 = cap.stdio_write(V, 64)
  wave.return(%z))",{},2);
    src = change(src,"dim: V -> scalar","dim: V -> scalar, oracle: spec(V,B,M) == 0");
    src = change(src,"ensures writes",R"(req proof.borrow(V, exclusive)
  req proof.borrow(B, exclusive)
  req proof.borrow(M, exclusive)
  ensures writes)");
    put(dir/"json44.jots","@import \"lib/json.jots\"\n"+src);
    for (const auto& exe : images(dir,"json44.jots","json44")) {
        const auto run = [&](std::string input,bool valid) {
            const auto [rc,out] = s1::child(exe,{},input);
            check(!rc && out.size()==83 && out[0]==int(valid),exe.filename().string()+" json_validate "+input);
            return out;
        };
        for (auto text : {"null"," true ","-2.5e+4",R"([false,null,{"x":[1,"[]"]}])",R"("\b\f\r\t\/\\\"")"})
            run(text,true);
        for (auto text : {"","[1,]","01","1e","true false","[}","{\"a\":}","\"a\nb\"",R"("\q")",R"("\u01xz")"})
            run(text,false);
        const auto str = run(R"({"nested":{"A":1},"A":"x\n\u0042\"\\\u20ac"})",true);
        check(uint8_t(str[2])==8 && str.substr(19,8)=="x\nB\"\\\xe2\x82\xac","json_find_key / json_extract_string");
        const auto nums = run("[ -2.5, 3e1, 0 ]",true);
        const double expected[]{-2.5,30.0};
        check(nums[1]==3 && uint8_t(nums[2])==255 && !std::memcmp(nums.data()+3,expected,sizeof(expected)),
              "json_parse_f64_array numbers and missing key");
        for (auto text : {"[1,false]","[1,2,3,4,5]"})
            check(uint8_t(run(text,true)[1])==255,"json_parse_f64_array rejects non-number or excess elements");
    }
}

void analyzer(const fs::path& dir) {
    std::string lines;
    for (int i=0;i<3000;++i) lines += "{\"latency_ms\":10}\r\n{\"latency_ms\":30}\n";
    lines += "broken\r\n{}\n"+std::string(8200,'x')+"\n";
    check(lines.size()>100*1024,"NDJSON crosses 100 KiB");
    put(dir/"log44",lines);
    const Environment threshold("JOT_SLOW_MS","30");
    const auto report = std::format("file_bytes={}\n",lines.size())+
        "lines=6003\nrecords=6001\ninvalid=1\ntoo_long=1\nlatency_count=6000\nlatency_sum_ms=120000.000\n"
        "latency_mean_ms=20.000\nlatency_stddev_ms=10.000\nlatency_min_ms=10.000\nlatency_max_ms=30.000\n"
        "slow_threshold_ms=30\nslow_count=3000\narena_bytes=48000\n";
    for (const auto& exe : images(dir,"examples/cli_stream_log_analyzer.jots","log44")) {
        put(dir/"summary44",std::string(1024,'?'));
        const auto [rc,out] = s1::child(exe,{"log44","summary44"});
        check(!rc && out==report+"analyzed lines: 6003\nwarning: invalid JSON lines skipped: 1\n" &&
              file25(dir/"summary44")==report,exe.filename().string()+" NDJSON "+out);
    }
}

void monte_carlo(const fs::path& dir) {
    for (const auto& exe : images(dir,"examples/cli_parallel_mc.jots","mc44")) {
        for (const auto t : {"1","2","4","8","0"}) {
            const auto [rc,out] = s1::child(exe,{"20000000",t},{},s1::ChildMode::Normal,120);
            check(!rc && out.starts_with("pi_estimate=3.141818800 hits=15709094\n"
                "mandelbrot_area=1.521851309 inside=16340754 grid=8192\ngauss_integral=0.882081391\n"
                "digest=0x6f1b19bb1798071a\nsamples=20000000\nthreads="+std::string(t)+"\nelapsed_ms="),
                exe.filename().string()+" T="+t+" "+out);
        }
    }
}

std::string request(uint16_t port,std::string route,std::string body) {
#ifdef _WIN32
    check(cap_detail::wsa_ready(),"Winsock startup");
    const DWORD timeout = 3000;
    constexpr int flags = 0;
#else
    const timeval timeout{3,0};
    constexpr int flags = MSG_NOSIGNAL;
#endif
    struct Client {
        CapResources::OsSock fd = ::socket(AF_INET,SOCK_STREAM,IPPROTO_TCP);
        ~Client() { if (fd!=CapResources::kNoSock) CapResources::close_sock(fd); }
    } client;
    const auto fd = client.fd;
    check(fd!=CapResources::kNoSock,"HTTP client socket");
    for (auto opt : {SO_RCVTIMEO,SO_SNDTIMEO})
        check(!setsockopt(fd,SOL_SOCKET,opt,reinterpret_cast<const char*>(&timeout),sizeof(timeout)),"HTTP timeout");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    check(!::connect(fd,reinterpret_cast<const sockaddr*>(&addr),sizeof(addr)),"connect "+route);
    const auto text = std::format("{} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{}",route,body.size(),body);
    for (size_t n=0; n<text.size();) {
        const auto sent = ::send(fd,text.data()+n,int(text.size()-n),flags);
        check(sent>0,"send "+route);
        n += size_t(sent);
    }
    std::string out;
    char buf[1024];
    for (;;) {
        const auto n = ::recv(fd,buf,sizeof(buf),0);
        check(n>=0 && out.size()<8192,"receive "+route);
        if (!n) break;
        out.append(buf,size_t(n));
    }
    const auto header = out.find("\r\n\r\n");
    check(header!=out.npos && out.contains("Content-Type: application/json\r\n") &&
          out.contains(std::format("Content-Length: {}\r\n",out.size()-header-4)),route+" headers "+out);
    return out;
}

void server(const fs::path& exe,auto tests) {
    const auto output = exe.parent_path()/"stdout.bin";
    fs::remove(output);
    auto process = std::async(std::launch::async,[&] {
        return s1::child(exe,{"0","5"},{},s1::ChildMode::Normal,20,true);
    });
    const std::string prefix = "listening on http://127.0.0.1:";
    std::string banner;
    const auto start = GetTickCount64();
    while (GetTickCount64()-start<4000) {
        banner = file25(output);
        if (banner.contains('\n') || process.wait_for(std::chrono::milliseconds(10))==std::future_status::ready) break;
    }
    check(banner.starts_with(prefix) && banner.contains('\n'),"HTTP startup "+banner);
    const auto port = std::stoul(banner.substr(prefix.size()));
    check(port && port<=65535,"HTTP ephemeral port");
    tests(uint16_t(port));
    const auto bye = request(uint16_t(port),"POST /shutdown","");
    check(bye.starts_with("HTTP/1.1 200 OK\r\n") && bye.ends_with(R"({"status":"bye"})"),bye);
    const auto [rc,log] = process.get();
    check(!rc && log.contains("served requests: "),"HTTP shutdown "+log);
}

void http(const fs::path& dir) {
    for (const auto& exe : images(dir,"examples/cli_http_json_server.jots","http44")) {
        server(exe,[](uint16_t port) {
            const auto test = [&](std::string route,std::string body,int status,std::string want) {
                const auto out = request(port,route,body);
                check(out.starts_with(std::format("HTTP/1.1 {} ",status)) && out.ends_with("\r\n\r\n"+want),route+" "+out);
            };
            test("GET /health","",200,R"({"status":"ok"})");
            test("POST /stats","[10,2,1,3]",200,R"({"count":4,"mean":4.000000,"median":2.500000})");
            test("POST /stats","[-3,1,5]",200,R"({"count":3,"mean":1.000000,"median":1.000000})");
            for (const auto bad : {"[]","[1,]","[false]"})
                test("POST /stats",bad,400,R"({"error":"expected a non-empty JSON array of numbers"})");
            test("GET /missing","",404,R"({"error":"not found"})");
            test("GET /stats","",405,R"({"error":"method not allowed"})");
            test("POST /stats",std::string(17000,' '),413,R"({"error":"request too large"})");
        });
    }
}

void quotas(const fs::path& dir) {
    Probe p;
    p.eq("cap.stdio_write(V, 1)","1");
    p.eq("cap.stderr_write(V, 1)","%none");
    put(dir/"probe44.jots",unit("stdio",p.body()));
    const std::string opts = "--max-io-ops 1 --max-io-mb 1";
    check(supervised(dir,"stdio",opts,6).contains("cap.quota_exceeded"),"4.4 operation quota");
    const auto [rc,out] = cli(dir,"build --no-cache probe44.jots --format "+std::string(s3::native)+" -o limit44.exe "+opts);
    check(!rc,out);
    s1::run(dir/"limit44.exe",{},0,"A");
}
} // namespace phase44

void test_phase_4_4(const fs::path& dir) {
    using namespace phase44;
    const auto root = fs::path(__FILE__).parent_path().parent_path();
    for (const auto file : {"cli_stream_log_analyzer.jots","cli_http_json_server.jots","cli_parallel_mc.jots"})
        fs::copy_file(root/"examples"/file,dir/"examples"/file,fs::copy_options::overwrite_existing);
    // S3 already checked both fixed points byte for byte. Print both target
    // hashes for comparison across hosts. Suite 43 measures the compile RSS.
    const auto native = file25(dir/s3::compiler), cross = file25(dir/"other");
    check(!native.empty() && !cross.empty() && native==file25(dir/s4::third) && cross==file25(dir/"repeat"),
          "4.4 native and cross-target compiler fixed points");
    std::printf("[4.4] PE %s ELF %s\n",s3::digest(s3::windows ? native : cross).c_str(),
                                      s3::digest(s3::windows ? cross : native).c_str());
    streaming(dir);
    quotas(dir);
    arenas(dir);
    network(dir);
    ffi();
    parallel(dir);
    invalid_workers(dir,[](bool ok,const char* s){ check(ok,s); });
    json(dir);
    analyzer(dir);
    http(dir);
    monte_carlo(dir);
}

template<class Expect>
void review_phase_4_4(const fs::path& dir,Expect expect) {
    using namespace phase44;
    const Environment threshold("JOT_SLOW_MS",nullptr);
    put(dir/"large44","{\"latency_ms\":123456789012345678901234567890}\n");
    for (std::string stage : {"0","1"}) {
        const auto review = [&](bool ok,std::string name) {
            expect(ok,("4.4 Stage "+stage+" "+name).c_str());
        };
        const auto inspect = [&](std::string input) {
            auto [rc,out] = s1::child(dir/("json44"+stage+".exe"),{},input);
            check(!rc && out.size()==83,"4.4 review JSON record");
            return out;
        };
        const auto key = inspect(R"({"\u0041":"B"})");
        review(key[2]==1 && key[19]=='B',"json_find_key escaped member name");
        const auto pair = inspect(R"({"A":"\uD834\uDD1E"})");
        review(pair[2]==4 && pair.substr(19,4)=="\xf0\x9d\x84\x9e","json_extract_string surrogate pair");
        review(inspect("\"\xc0\xaf\"")[0]==0,"json_validate malformed UTF-8");
        review(uint8_t(inspect("[1]junk")[1])==255,"json_parse_f64_array trailing data");
        fs::remove(dir/"summary44");
        const auto [rc,log] = s1::child(dir/("log44"+stage+".exe"),{"large44","summary44"});
        const auto report = file25(dir/"summary44");
        check(!rc && log.starts_with(report) && report.contains("latency_count=1\n") &&
              report.contains("slow_threshold_ms=500\n"),"4.4 large record classification");
        review(!report.contains("=\n"),"analyzer 30-digit latency fields");
        server(dir/("http44"+stage+".exe"),[&](uint16_t port) {
            review(request(port,"POST /stats","[1]junk").starts_with("HTTP/1.1 400 "),"HTTP stats trailing data");
            const auto stats = request(port,"POST /stats","[123456789012345678901234567890]");
            review(stats.starts_with("HTTP/1.1 400 ") || (stats.starts_with("HTTP/1.1 200 ") &&
                   !stats.contains("\":,") && !stats.contains("\":}")),"HTTP stats large numeric fields");
        });
    }
}

// 46. Phase 4.4.5. The normal suite exercises the hardened compiler and runtime.
// Review mode also checks the public interfaces against independent oracles.
namespace phase445 {
using phase44::Probe;
using phase44::unit;
using phase43::program;
using phase43::cli;
using s4::U;
using s4::change;
using s1::put;
using Review = std::function<void(bool,const char*)>;

bool diagnostic(const UnitIR& ir,std::string_view code) {
    const auto v = verify_ir(ir);
    return !v.ok && std::ranges::any_of(v.diagnostics,[&](const auto& d){ return d.code==code; });
}

const std::string partition = R"(wave.while iter(%c = begin) -> (%done) {
    proof.terminates(max_steps = end)
    %go:bool = cmp.lt(%c, end)
    wave.cond(%go)
    proof.bounds(%c < 64)
    %x:u8 = load.scalar<u8>(In, %c)
    %next:u64 = iadd(%c, 1)
    store.scalar(Out, %c, %x)
    wave.yield(%next)
  }
  )";

std::string parallel(std::string body = partition,std::string helper = {}) {
    const auto worker = change(phase44::worker,"%size:u64",body+"%size:u64");
    return unit("parallel","%r:u64 = cap.parallel_for(part, 11, 3, V, B, 5)\n  wave.return(%r)",helper+worker);
}

void workers(const Review& expect) {
    const auto src = parallel();
    expect(verify_ir(parse(src)).ok,"partitioned while worker");
    const auto bad = [&](const std::string& code,const char* name) {
        expect(diagnostic(parse(code),"parallel.race_write"),name);
    };
    for (auto idx : {"0","%next","end","%prev"}) {
        auto code = change(src,"store.scalar(Out, %c,",std::string("store.scalar(Out, ")+idx+",");
        if (std::string_view(idx)=="%prev") code = change(code,"wave.while","%prev:u64 = isub(begin, 1)\n  wave.while");
        bad(code,("parallel.race_write Out["+std::string(idx)+"]").c_str());
    }
    bad(change(src,"cmp.lt(%c, end)","cmp.lt(%c, 64)"),"parallel.race_write unguarded while");
    bad(parallel("%v:v<8,i32> = splat<8,i32>(1)\n  store.vec<8>(Out, 0, %v, align=32)\n  "),
        "parallel.race_write vector store");
    bad(parallel("%w:u64 = call.direct(forward, Out)\n  ",R"(@fn write_byte(A:region_mut<u8,64>) -> u64 {
  proof.stack_bound(64)
  %x:u8 = const.u8(1)
  store.scalar(A, 0, %x)
  %z:u64 = const.u64(0)
  wave.return(%z)
}
@fn forward(A:region_mut<u8,64>) -> u64 {
  proof.stack_bound(128)
  %r:u64 = call.direct(write_byte, A)
  wave.return(%r)
}
)"),"parallel.race_write transitive helper");
    const std::string big = R"(@type struct Big {
  field a:array<u64,32> @offset(0)
  layout size=256 align=8
}
)";
    // 256 * (2^56 + 1) would wrap to a single element.
    auto large = change(parallel(""),"@fn part",big+"@fn part");
    large = change(large,"In:region<u8,64>","In:region<Big,72057594037927937>");
    expect(diagnostic(parse(large),"ir.parallel_worker"),"parallel_for Big region byte overflow");

    // Feed the worker IR directly to the reference host. Never execute rejected machine code.
    for (bool invalid : {false,true}) {
        const auto ir = parse(invalid ? change(src,"Out, %c, %x","Out, end, %x") : src);
        const auto model = hv::build_model(ir);
        hv::p22::CapHost host(1,kCapParallel,kCapOpLast);
        hv::p22::attach_parallel_model(host,model);
        std::vector<uint8_t> in(64), out(64);
        std::iota(in.begin(),in.end(),uint8_t(1));
        std::array<hv::p22::CapBuf,abi::kCapArgsMax> buf{};
        buf[3] = {0,0,&in,false};
        buf[4] = {1,0,&out,true};
        check(bool(host.parallel_model),"parallel worker model installed");
        const auto run = host.parallel_model({0,11,3,0,0,5},buf);
        if (invalid) expect(run && run->fault.contains("parallel.race_write"),"hybrid detects out-of-partition write");
        else {
            std::fill(in.begin()+11,in.end(),uint8_t(0));
            expect(run && !run->err && run->value==26 && out==in,"hybrid partition writes and summed return");
        }
    }
}

std::string local_frame(int n,const std::string& body) {
    return change(phase43::local(n,body),"  abi.call_graph(max_depth=8, max_stack_bytes=4096, acyclic=true)\n","");
}

void cache(const Review& expect) {
    const TempCache dir;
    for (const auto& src : {local_frame(8,"store.scalar(%s, 0, N)\n  %n:u64 = load.scalar<u64>(%s, 0)\n  wave.return(%n)"),
                            phase43::local(256,phase43::local_body,phase43::bump),
                            parallel(),unit("alloc,env","%h:u64 = cap.arena_create(8, 8)\n  %x:u64 = cap.env_get(V, 2, B, 64)\n  wave.return(%x)")}) {
        const s1::Entry e(parse(src));
        CacheEntry row;
        row.ir_root = e.cert.sha256_ir;
        row.key = ProofCache::cache_key(row.ir_root);
        row.unit_name = "qa43";
        row.abi = uint32_t(generic_abi);
        row.code = e.code;
        row.cert = e.cert;
        row.hybrid = e.report;
        const auto path = dir.path/"cache445";
        {
            ProofCache cold(path);
            check(!cold.get(row.key,row.ir_root) && cold.put(row),"4.4.5 proof cache insert");
        }
        ProofCache warm(path);
        const auto hit = warm.get(row.key,row.ir_root);
        if (row.cert.local_bytes) {
            expect(bool(hit),"ProofCache local.buf without call graph");
            if (!hit) continue;
        }
        check(hit && warm.stats().hits==1 && !hit->cert.listing.empty() && certificate_intact(hit->cert) &&
              hit->cert.local_bytes==row.cert.local_bytes && hit->cert.parallel_workers==row.cert.parallel_workers &&
              hit->cert.used_caps==row.cert.used_caps && hit->hybrid.verified,"4.4.5 reverified cache hit");
        row.build = hit->build;
        if (src.contains("local.buf")) {
            check(row.cert.local_bytes || row.cert.fn_spans.front().local_bytes,"entry has local storage");
            row.cert.local_bytes += 32;
        } else if (src.contains("parallel_for")) {
            check(!row.cert.parallel_workers.empty(),"entry has parallel metadata");
            ++row.cert.parallel_workers.front().out_bytes;
        } else continue;
        const auto blob = warm.blob_path(row.key);
        const auto bytes = cache_detail::encode_blob(row);
        check(bytes.size()==fs::file_size(blob) && cache_detail::decode_blob(bytes).has_value(),"valid cache envelope");
        put(blob,Image25(bytes).bytes);
        check(!warm.get(row.key,row.ir_root) && warm.stats().corrupt_evictions==1 && !fs::exists(blob),
              "4.4.5 evict stale local_bytes or parallel worker metadata");
    }
}

void contracts(const fs::path& dir,const Review& expect) {
    const auto verify = [&](const std::string& src) {
        put(dir/"contract445.jots",src);
        return s1::child(dir/s3::compiler,{"contract445.jots","--verify"});
    };
    for (const std::string cap : {"env","alloc","net","parallel","ffi"}) {
        const auto src = change(s1::program(cap,"wave.return(%z)"),"  ensures","  req proof.zero_alloc()\n  ensures");
        const auto [rc,out] = verify(src);
        expect(rc==8 && out=="ERROR 8\n",("Stage 1 zero_alloc "+cap).c_str());
    }
    for (bool zero : {false,true}) {
        for (const std::string op : {"clock_ns()","sleep_ns(1)","stdio_write(V, 1)","parallel_for(part, 2, 2, V, B, 0)"}) {
            const bool safe = op.starts_with("clock");
            const bool par = op.starts_with("parallel");
            auto src = unit(par ? "parallel" : op.starts_with("stdio") ? "stdio" : "clock",
                            "%r:u64 = cap."+op+"\n  wave.return(%r)",par ? phase44::worker : "");
            src = change(src,"ensures writes",std::string(zero ? "req proof.zero_alloc()\n  " : "")+
                         "req proof.wcet_cycles(1000000)\n  ensures writes");
            const auto ir = parse(src);
            const auto name = " WCET "+op+(zero ? " + zero_alloc" : "");
            expect(safe ? verify_ir(ir).ok && certify_unit(ir,require(compile_unit(ir)).code).verified :
                          diagnostic(ir,"wcet.blocking_cap"),("Stage 0"+name).c_str());
            const auto [rc,out] = verify(src);
            expect(safe ? !rc && out.contains(" wcet=") : rc==8 && out=="ERROR 8\n",("Stage 1"+name).c_str());
        }
    }
    for (auto [a,b] : {std::pair{128,128},{256,248},{256,256}}) {
        const auto src = local_frame(a,std::format(R"(%t:local_mut<u64, {0}> = local.buf<u64, {0}>()
  store.scalar(%s, 0, N)
  %x:u64 = load.scalar<u64>(%s, 0)
  store.scalar(%t, 0, %x)
  %y:u64 = load.scalar<u64>(%t, 0)
  wave.return(%y))",b));
        const bool fits = a+b<512;
        const auto [rc,out] = verify(src);
        const auto compiled = compile_unit(parse(src));
        const auto name = std::format(" local.buf {}+{}",8*a,8*b);
        expect((compiled && certify_unit(parse(src),compiled->code).verified)==fits,("Stage 0"+name).c_str());
        expect(fits ? !rc && out.contains(" cert=") : rc && out.starts_with("ERROR "),("Stage 1"+name).c_str());
    }

    // The worker requires 4096 doubles. Use the arena's actual symbolic capacity.
    for (int n : {4095,4096}) {
        const auto worker = change(phase44::worker,"Out:region_mut<u8,64>","Out:region_mut<f64,4096>");
        auto src = program("V:region_mut<u8,64>, B:region_mut<f64,N>, N:u64","V, B, N","V=>rcx, B=>rdx, N=>r8",
            "%r:u64 = cap.parallel_for(part, 8, 2, V, B, 0)\n  wave.return(%r)",
            std::format("req proof.align(V, 8)\n  req proof.align(B, 64)\n  req region.disjoint(V, B)\n  "
                        "req proof.size(N <= {})\n  req arena.reserve_va(B, max_bytes = {}, align = 64)\n  ensures writes(V, B)",n,8*n));
        src = change(src,"@unit qa43\n@cap.grant(none)","@cap.grant(parallel)\n"+worker+"@unit qa43");
        const auto [rc,out] = verify(src);
        expect(n==4096 ? !rc && out.contains(" cert=") : rc && out.starts_with("ERROR "),
               n==4096 ? "Stage 1 par_site 32768" : "Stage 1 par_site 32760");
    }
    auto wide = phase43::many(12,12);
    wide = change(wide,"req proof.size(N <= u64_max / 32)","req proof.size(N <= 8)\n  req proof.size(p11 <= 16)\n  req proof.wcet_cycles(100000)");
    wide = change(wide,"wave.return(%r)",R"(wave.for %j = 0 to p11 step 1 iter(%acc = %r) -> (%sum) {
    proof.terminates(steps = p11)
    proof.affine_bounds(%j < p11)
    %inc:u64 = iadd(%acc, %j)
    wave.yield(%inc)
  }
  wave.return(%sum))");
    const auto [rc,out] = verify(wide);
    expect(!rc && out.contains(" wcet="),"Stage 1 proof.size on parameter 11 bounds WCET");
    expect(verify(change(wide,"req proof.size(p11 <= 16)\n  ","")).first==8,"Stage 1 missing parameter 11 bound");
}

void imports(const fs::path& dir,const Review& expect) {
    std::string fan;
    for (int i=1;i<=258;++i) {
        const auto path = std::format("lib/import445_{}.jots",i);
        const auto fn = std::format("@fn imported{}() -> u64 {{\n  proof.stack_bound(64)\n  %v:u64 = const.u64({})\n  wave.return(%v)\n}}\n",i,i);
        put(dir/path,fn);
        fan += "@import \""+path+"\"\n";
        if (i!=128 && i!=256 && i!=258) continue;
        const std::string main = "examples/import445.jots";
        put(dir/main,fan+phase43::local(1,std::format("%r:u64 = call.direct(imported{})\n  wave.return(%r)",i)));
        const auto run = [&]{ return s1::child(dir/s3::compiler,{main,"--verify","--diag"}); };
        const auto [rc,out] = run();
        if (i==258) {
            expect(rc && out.starts_with("ERROR "),"Stage 1 258 imports refused");
            continue;
        }
        expect(!rc && out.contains(" cert="),("Stage 1 resolve "+path).c_str());
        put(dir/path,"@fn bad() -> u64 {\n  }\n}\n");
        const auto [err,diag] = run();
        expect(err && diag.contains(path+":"),("Stage 1 --diag "+path).c_str());
        put(dir/path,fn);
    }
    put(dir/"in445.jots",phase43::simple());
    const auto [rc,out] = s1::child(dir/s3::compiler,{"in445.jots","--diag"});
    expect(rc==1 && out.starts_with("usage: jotc ") && !fs::exists(dir/"--diag"),"Stage 1 --diag is not an output path");
}

void rss(const fs::path& dir) {
#ifndef _WIN32
    const auto measure = [&](const std::string& input,const char* output,const std::string& reference,long limit) {
        const auto kb = phase35::resident(dir,input,std::format("BUILT {} ({} B)\n",output,reference.size()),output);
        std::printf("[4.4.5] %s peak RSS %ld KiB (limit %ld KiB)\n",input.c_str(),kb,limit);
        check(kb>0 && kb<=limit && file25(dir/output)==reference,input+" peak RSS and fixed point");
    };
    measure("fft_radix4_f32.jots","fft445.so",file25(dir/"fft_radix4_f32.so"),768);
    measure(s3::source,"self445",file25(dir/s3::compiler),1800);
#else
    (void)dir;
#endif
}

// Rotate each vector/mask pair so every register and stack position sees both classes.
// Each mask selects a distinct subset of lanes. Weight the values by their position.
void vector_args(const fs::path& dir,bool reverse,const Review& expect) {
    std::string formals,actuals,body,helper;
    for (int i=0;i<6;++i) {
        const auto v = "v"+std::to_string(i), m = "m"+std::to_string(i);
        if (i) formals += ", ";
        formals += reverse ? m+":mask<8>, "+v+":v<8,f32>" : v+":v<8,f32>, "+m+":mask<8>";
        actuals += reverse ? ", %"+m+", %"+v : ", %"+v+", %"+m;
        body += std::format(R"(%k{0}:f32 = const.f32({1}.0)
  %b{0}:v<8,f32> = splat<8,f32>(%k{0})
  %v{0}:v<8,f32> = fmul(%a, %b{0})
  %m{0}:mask<8> = mask.lt_f32(%a, %b{0})
  )",i,i+2);
        helper += std::format("  %x{0}:v<8,f32> = select.vec(m{0}, v{0}, %zero)\n"
                              "  %s{0}:v<8,f32> = fadd({1}, %x{0})\n",i,i ? "%s"+std::to_string(i-1) : "%zero");
    }
    const auto decl = "@fn sum("+formals+") -> f32 {\n  proof.stack_bound(1024)\n  %z:f32 = const.f32(0.0)\n"
        "  %zero:v<8,f32> = splat<8,f32>(%z)\n"+helper+"  %r:f32 = reduce.add(%s5)\n  wave.return(%r)\n}\n";
    auto src = program("V:region<f32,8>","V","V=>rcx",
        "%a:v<8,f32> = load.vec<8>(V, 0, align=32)\n  "+body+"%s:f32 = call.direct(sum"+actuals+
        ")\n  %bits:u32 = cast.bitcast_f32_to_u32(%s)\n  %r:u64 = cast.zext<u64>(%bits)\n  wave.return(%r)",
        "req proof.align(V, 32)\n  ensures abs(error) <= gamma_f32(16)",decl,"u64",8);
    src = change(src,"max_scratch=512","max_scratch=1024");
    src = change(src,"strict_ieee","bounded_reassoc");
    src = change(src,"%a:v<8,f32> = load.vec",R"(wave.for %i = 0 to 8 step 1 {
    proof.terminates(steps = 8)
    proof.affine_bounds(%i < 8)
    %t:f32 = load.scalar<f32>(V, %i)
  }
  %a:v<8,f32> = load.vec)");
    put(dir/"vector445.jots",src);
    const auto one = std::string("arg445")+s4::suffix;
    const auto zero = std::string("inline445")+s4::suffix;
    s3::build(dir,"vector445.jots",one,s4::format);
    const auto build = [&](const std::string& text) {
        put(dir/"inline445.jots",text);
        return cli(dir,"build inline445.jots --no-cache --format "+std::string(s4::format)+" -o "+zero);
    };
    {
        // Stage 0 supports SIMD expressions but not SIMD @fn parameters (stage1/README.md).
        // Inline just the call for the reference DLL / shared object.
        for (int i=0;i<6;++i)
            helper = change(helper,std::format("(m{0}, v{0},",i),std::format("(%m{0}, %v{0},",i));
        auto flat = change(src,decl,"");
        flat = change(flat,"%s:f32 = call.direct(sum"+actuals+")","%z:f32 = const.f32(0.0)\n  "
                      "%zero:v<8,f32> = splat<8,f32>(%z)\n"+helper+"  %s:f32 = reduce.add(%s5)");
        const auto [status,out] = build(flat);
        check(!status,out);
    }
    using Fn = U (*)(const float*);
    const Library25 l(dir/zero),r(dir/one);
    const auto a = l.symbol<Fn>("jot_qa43"), b = r.symbol<Fn>("jot_qa43");
    {
        alignas(32) const float x[]{1,2,3,4,5,6,7,8};
        float ref = 0;
        for (int i=2;i<=7;++i) for (auto v : x) if (v<float(i)) ref += v*float(i);
        const auto bits = std::bit_cast<uint32_t>(ref);
        expect(a(x)==bits && b(x)==bits,reverse ? "Stage 1 mask-first results" : "Stage 1 vector-first results");
    }
}


void wide_context(const fs::path& dir,const Review& expect) {
    namespace rt = aot::exe;
    bool pe = true, elf = true;
    for (int n=8;n<=12;++n) for (bool ext : {false,true}) {
        // Distinct arena capacities in the last argument slots.
        const int regions = (n+1)/2;
        std::string params,names,req,body;
        aot::detail::ExePlan plan;
        auto& cfg = plan.cfg;
        for (int i=0;i<regions;++i) {
            const auto r = i ? "B"+std::to_string(i) : "V";
            const auto len = i<n-regions ? "N"+std::to_string(i) : "64";
            if (i) { names += ", "; params += ", "; }
            names += r;
            params += r+":region_mut<u8,"+len+">";
            req += "req proof.align("+r+", 64)\n  req proof.borrow("+r+", exclusive)\n  ";
            if (len!="64") req += std::format("req proof.size({0} <= {1})\n  req arena.reserve_va({2}, max_bytes = {1}, align = 64)\n  ",
                                              len,(i+1)*64,r);
            for (int j=0;j<i;++j) req += "req region.disjoint("+(j ? "B"+std::to_string(j) : "V")+", "+r+")\n  ";
            body += std::format(R"(wave.for %j{0} = 0 to {1} step 1 {{
    proof.terminates(steps = {1})
    proof.affine_bounds(%j{0} < {1})
    %byte{0}:u8 = const.u8(1)
    store.scalar({2}, %j{0}, %byte{0})
  }}
  )",i,len,r);
            cfg.regions.push_back({uint8_t(i),len=="64" ? 64 : U(i+1)*64});
        }
        req += "ensures writes("+names+")";
        Probe p;
        p.add("%z:u64 = const.u64(0)");
        for (int i=0;i<n-regions;++i) {
            const auto len = "N"+std::to_string(i);
            names += ", "+len;
            params += ", "+len+":u64";
            p.eq("iadd("+len+", 0)",std::to_string((i+1)*64));
            cfg.scalars.push_back({uint8_t(regions+i),U(i+1)*64});
        }
        p.add(R"(wave.while iter(%i = %z) -> (%steps) {
    proof.terminates(max_steps = 512)
    %wd:bool = cap.watchdog_poll()
    %go:bool = bit.xor(%wd, 1)
    wave.cond(%go)
    %next:u64 = iadd(%i, 1)
    wave.yield(%next)
  })");
        p.eq("iadd(%steps, 0)","512");
        p.eq("cap.args_count()","2");
        if (ext) p.eq("cap.sleep_ns(1)","0");
        p.add("%empty:bool = cmp.eq(N0, 0)");
        p.add("%exit:u64 = select.scalar(%empty, 1, "+p.result+")");
        auto src = program(params,names,"V=>rcx, B1=>rdx, B2=>r8",body+p.code+"wave.return(%exit)",req);
        src = change(src,"dim: V -> scalar","dim: V -> scalar, oracle: spec("+change(names,"N0","0")+") == 1");
        src = change(src,"@cap.grant(none)",ext ? "@cap.grant(watchdog,args,clock)" : "@cap.grant(watchdog,args)");
        const s1::Entry e(parse(src));
        const auto in = e.input();
        cfg.rcx_arg = 0;
        cfg.rdx_arg = 1;
        cfg.r8_arg = 2;
        cfg.ret_void = false;
        cfg.granted_caps = in.contract.granted_caps;
        cfg.uses_cap_gate = true;
        cfg.ext_ops = ext ? U(1)<<kOpSleepNs : 0;
        for (auto f : s1::formats) {
            const auto os = f==s1::F::PeExe ? rt::Os::Windows : rt::Os::Linux;
            check(rt::exe_layout(os,plan.cfg).state_at==sizeof(abi::KernelCtxExt),"wide state placement");
            auto emitted = aot::emit_binary(in,f);
            (f==s1::F::PeExe ? pe : elf) &= bool(emitted);
            // Exercise the actual _start and dispatcher even if the public planner
            // still enforces the old seven-parameter ceiling.
            if (!emitted) {
                check(emitted.error().starts_with("aot.too_many_params"),emitted.error());
                emitted = f==s1::F::PeExe ? aot::detail::write_pe_exe(in,plan) : aot::detail::write_elf_exe(in,plan);
            }
            const auto image = require(std::move(emitted));
            if (f!=s1::native) continue;
            const auto path = dir/"wide445.exe";
            put(path,Image25(image.bytes).bytes);
#ifndef _WIN32
            fs::permissions(path,fs::perms(0755));
#endif
            s1::run(path,{"a","b"},0);
        }
    }
    expect(pe,"Stage 0 pe-exe 8..12 arguments");
    expect(elf,"Stage 0 elf-exe 8..12 arguments");
}

UnitIR register_unit(bool reduction) {
    const auto worker = R"(@fn calc(begin:u64, end:u64, In:region<f64,4>, Out:region_mut<f64,4>, extra:u64) -> u64 {
  proof.stack_bound(512)
  %v:v<4,f64> = load.vec<4>(In, 0, align=8)
  %sq:v<4,f64> = fmul(%v, %v)
  %sum:f64 = reduce.max(%sq)
  %i:u64 = iadd(begin, 0)
  %lo:bool = cmp.ge(%i, begin)
  %hi:bool = cmp.lt(%i, end)
  %ok:bool = bit.and(%lo, %hi)
  wave.if (%ok) {
    proof.bounds(%i < 4)
    store.scalar(Out, %i, %sum)
  }
  wave.return(extra)
}
)";
    auto src = program("V:region<f64,4>, B:region_mut<f64,4>, C:region_mut<f64,4>","V, B, C","V=>rcx, B=>rdx, C=>r8",R"(wave.for %j = 0 to 4 step 1 {
    proof.terminates(steps = 4)
    proof.affine_bounds(%j < 4)
    %zero:f64 = const.f64(0.0)
    store.scalar(B, %j, %zero)
  }
  %x:v<4,f64> = load.vec<4>(V, 0, align=32)
  %live:v<4,f64> = fadd(%x, %x)
  %fp:f64 = load.scalar<f64>(V, 1)
  %r:u64 = cap.parallel_for(calc, 4, 2, V, B, 7)
  store.vec<4>(C, 0, %live, align=32)
  %s:f64 = load.scalar<f64>(C, 3)
  %total:f64 = fadd(%s, %fp)
  %bits:u64 = cast.bitcast_f64_to_u64(%total)
  %ret:u64 = iadd(%bits, %r)
  wave.return(%ret))",R"(req proof.align(V, 32)
  req proof.align(B, 32)
  req region.disjoint(V, B)
  req proof.align(C, 32)
  req region.disjoint(V, C)
  req region.disjoint(B, C)
  ensures writes(B, C))",{},"u64",4);
    src = change(src,"@unit qa43\n@cap.grant(none)",std::string("@cap.grant(parallel)\n")+worker+"@unit qa43");
    if (reduction) {
        src = change(src,"load.scalar<f64>(V, 1)","reduce.max(%x)");
        src = change(src,"load.scalar<f64>(C, 3)","reduce.max(%live)");
    }
    return parse(src);
}

void registers() {
    const s1::Entry e(register_unit(false));
    const auto loaded = require(ExecutableUnit::load(e.code,e.cert,generic_abi,32));
    alignas(64) double in[]{1,2,3,4};
    alignas(64) double out[4]{};
    alignas(64) double live[4]{};
    abi::KernelCtxExt storage{};
    auto& ctx = storage.base;
    ctx.rodata = &abi::kRodata;
    ctx.watchdog_flag = &kWatchdogZeroFlag;
    CapPolicy policy;
    CapContext cap;
    cap.policy = &policy;
    cap.effective_caps = policy.allowed_caps = kCapParallel;
    cap.ctx = &ctx;
    ctx.cap_ctx = &cap;
    cap.region_count = ctx.region_count = 3;
    for (int i=0;i<3;++i) {
        ctx.arg[i] = uintptr_t(i==0 ? in : i==1 ? out : live);
        cap.regions[i] = ctx.region_bounds[i] = {uintptr_t(ctx.arg[i]),32,i!=0};
    }
    for (const auto& w : loaded.parallel_workers())
        cap.parallel.push_back({uintptr_t(loaded.address())+loaded.fn_spans().at(w.span).offset,w.in_bytes,w.out_bytes});
    cap_detail::ActiveScope active(&ctx,&cap);
    CONTEXT before{},after{};
    const auto ret = snapshot_call(before,after,loaded.entry<ffi_detail::GenericGprFn>(),ctx.arg[0],ctx.arg[1],ctx.arg[2],&ctx);
    check_preserved(before,after);
    check(ret==std::bit_cast<U>(10.)+14 && out[0]==16 && out[2]==16 && !out[1] && !out[3] &&
          std::ranges::equal(live,std::array{2.,4.,6.,8.}) &&
          cap.telemetry.last_error.empty(),"parallel_for live FP/SIMD and worker results");
}

void hybrid() {
    using namespace hv::p22;
    for (unsigned w : {8u,4u}) {
        const std::string t = w==8 ? "f32" : "f64";
        const auto ir = parse(program("V:region_mut<"+t+","+std::to_string(w)+">","V","V=>rcx",
            std::format("%a:{1} = const.{1}(1.5)\n  %b:v<{0},{1}> = splat<{0},{1}>(%a)\n  "
                        "store.vec<{0}>(V, 0, %b)\n  %r:u64 = const.u64(1)\n  wave.return(%r)",w,t),
            "req proof.align(V, 32)\n  ensures writes(V)",{},"u64",int(w)));
        const auto model = hv::build_model(ir);
        std::vector<RegionBuf> regs{{"V",Bytes(32),32/w,true,t}};
        IrInterp interp(model,regs);
        const auto result = interp.run_unit({{IVal::Region,0,{},0}});
        check(result && result->u==1,"store.vec "+interp.err);
        for (unsigned i=0;i<w;++i) {
            const Image25 bytes(regs[0].bytes);
            check(w==8 ? bytes.u32(i*4)==std::bit_cast<uint32_t>(1.5f) : bytes.u64(i*8)==std::bit_cast<U>(1.5),
                  "hybrid three-argument store.vec lanes");
        }
    }
    (void)s1::Entry(parse(phase43::scalar("u64","u64","bit.sar(x, 3)")));
    const double a = std::bit_cast<double>(0x7ff8000000000011ULL), b = std::bit_cast<double>(0xfff8000000000022ULL);
    const float x = std::bit_cast<float>(0x7fc00011u), y = std::bit_cast<float>(0xffc00022u);
    check(std::bit_cast<U>(hv::ffma_d(a,a,b))==std::bit_cast<U>(b) && std::bit_cast<U>(hv::ffma_d(a,b,1))==std::bit_cast<U>(a) &&
          std::bit_cast<uint32_t>(hv::ffma_f(x,x,y))==std::bit_cast<uint32_t>(y) &&
          std::bit_cast<uint32_t>(hv::ffma_f(x,y,1))==std::bit_cast<uint32_t>(x),"ffma dst/vvvv/rm NaN payloads");
    auto literal = parse("@const bytes A = utf8(\"A\")\n");
    check(deserialize_jotb(serialize_jotb(literal)).has_value(),"canonical literal");
    literal.directives.front().header = R"j(bytes A = utf8("\x41"))j";
    check(!deserialize_jotb(serialize_jotb(literal)),"noncanonical .jotb literal escape");
}

void host(const fs::path& dir,const Review& expect) {
    CapPolicy policy;
    auto& slot = policy.ffi_table[1];
    slot.fn = phase44::scalar44;
    slot.args[0] = {FfiArgKind::ReadBuf,1};
    slot.args[2] = {FfiArgKind::WriteBuf,3};
    CapContext c;
    c.policy = &policy;
    check(cap_detail::dispatch44(c,kOpFfiCall,{1,17,0,23,0})==0,"zero-length FFI pointers normalized");
    std::array<uint8_t,4097> name{};
    name.fill('A');
    c.region_count = 1;
    c.regions[0] = {uintptr_t(name.data()),name.size(),true};
    policy.env_overrides[std::string(4097,'A')] = "bad";
    check(cap_detail::dispatch44(c,kOpEnvGet,{uintptr_t(name.data()),4097,uintptr_t(name.data()),3})==kCapFailure &&
          c.telemetry.last_error=="cap.env_missing","env_get rejects 4097 bytes");
    // A synthetic extent above string::max_size distinguishes the pre-check
    // from constructing a string first (length_error becomes cap.io_error).
    const auto huge = std::string{}.max_size()+1;
    c.regions[0].bytes = huge;
    check(cap_detail::dispatch44(c,kOpEnvGet,{uintptr_t(name.data()),huge,0,0})==kCapFailure &&
          c.telemetry.last_error=="cap.env_missing","env_get checks length before allocation");
    Probe p;
    p.eq("cap.ffi_call(3, 11, 17, 0, 0)","28");
    p.eq("cap.ffi_call(7, B, 4, 65, 0)","4");
    p.eq("cap.stdio_write(B, 4)","4");
    p.add("%hash:u64 = cap.ffi_call(11, B, 1, 0, 0)");
    p.add("store.scalar(M, 0, %hash)");
    p.eq("cap.stdio_write(M, 8)","8");
    put(dir/"probe44.jots",unit("ffi,stdio",p.body()));
    const auto [status,result] = cli(dir,"run probe44.jots --json --no-cache --allow ffi,stdio --ffi 3=add_u64 --ffi 7=fill_u8 --ffi 11=fnv1a64");
    check(!status && result.contains("\"stdout_hex\":\"41 41 41 41 ") && result.contains("\"last_error\":\"\""),"CLI FFI fill");
    expect(result.contains("\"result\":\"0\""),"CLI --ffi add_u64 and fill_u8");
    // FNV-1a("A") = 0xaf63fc4c860222ec, emitted in native little-endian order.
    expect(result.contains("ec 22 02 86 4c fc 63 af"),"CLI --ffi fnv1a64 standard offset basis");
    fs::create_directories(dir/"root445");
    put(dir/"root445/file","x");
    put(dir/"root445/probe44.jots",unit("fs_read,stdio",R"(%dot:u8 = const.u8(46)
  store.scalar(V, 0, %dot)
  %n:u64 = cap.fs_readdir(V, 1, B, 64)
  %r:u64 = cap.stdio_write(B, 5)
  wave.return(%z))"));
    check(phase44::supervised(dir/"root445","fs_read,stdio","").contains("66 69 6c 65 0a"),"fs_readdir sandbox root");
    auto scalar = phase43::scalar("u8","u8","iadd(x, 1)");
    scalar = change(scalar,"y:u8","y:i8");
    put(dir/"args445.jots",scalar);
    const std::string cmd = "run args445.jots --json --no-cache ";
    for (const std::string opt : {"--set x=256","--set y=-129","--stdin-file ."}) {
        const auto [rc,log] = cli(dir,cmd+opt);
        check(rc==1 && log.contains(opt.starts_with("--set") ? "out of range" : "not a regular file"),opt+" "+log);
    }
}


void limits(const fs::path& dir) {
    for (bool net : {false,true}) {
        Probe p;
        const std::string create = net ? "cap.net_udp_bind(%ip, 0)" : "cap.arena_create(1, 1)";
        const std::string close = net ? "cap.net_close" : "cap.arena_free";
        if (net) p.add("%ip:u64 = const.u64(2130706433)");
        p.add("wave.for %j = 0 to 64 step 1 unroll(1) {");
        p.add("  proof.terminates(steps = 64)");
        p.add("  proof.affine_bounds(%j < 64)");
        p.add("  %h:u64 = "+create);
        p.add("}");
        p.eq(create,"%none");
        p.eq(close+"(65600)","0");  // arena and (Phase 4.7.5) socket handles: generation << 16 | slot
        p.eq(create,"131136");
        if (net) {
            p.add("%timeout:u64 = isub(%none, 1)");
            p.eq("cap.net_udp_recv_from(131136, B, 64, M, 1)","%timeout");
            p.eq("cap.net_send(131136, V, 1)","%none");
            p.eq("cap.net_close(131136)","0");
            p.eq("cap.net_tcp_listen(%ip, 0)","196672");
            p.eq("cap.net_send(196672, V, 1)","%none");
        }
        const std::string grant = net ? "net" : "alloc";
        put(dir/"probe44.jots",unit(grant,p.body(),{},2));
        phase44::supervised(dir,grant,"",6);
        for (const auto& exe : phase44::images(dir,"probe44.jots","handles445")) s1::run(exe,{},0);
    }
    Probe p;
    for (int i=0;i<16;++i) p.eq("cap.stdio_read(V, 65536)","65536");
    p.eq("cap.stdio_write(V, 1)","%none");
    put(dir/"probe44.jots",change(unit("stdio",p.body()),"V:region_mut<u8,64>","V:region_mut<u8,65536>"));
    const std::string data(1<<20,'q');
    put(dir/"meg445",data);
    const std::string flags = "--max-io-mb 1 --max-io-ops 64";
    const auto log = phase44::supervised(dir,"stdio",flags+" --stdin-file meg445",6);
    check(log.contains("cap.quota_exceeded") && log.contains("\"io_bytes\":1048576"),"1 MiB byte quota "+log);
    const auto [rc,out] = cli(dir,"build --no-cache probe44.jots --format "+std::string(s3::native)+" -o mb445.exe "+flags);
    check(!rc,out);
    s1::run(dir/"mb445.exe",{},0,"",data);
}

void dispatcher(const fs::path& dir) {
    namespace rt = aot::exe;
    // Change only ExeConstExt data in a private copy, keeping the emitted instructions intact.
    // The same create must fail with either its op bit cleared or a 7-byte ceiling.
    put(dir/"policy445.jots",unit("alloc","%h:u64 = cap.arena_create(8, 16)\n  %bad:bool = cmp.eq(%h, %none)\n  "
        "%r:u64 = select.scalar(%bad, 1, 0)\n  wave.return(%r)"));
    const rt::ExeConstExt original{{rt::allowed_ops(kCapAlloc)|rt::allowed_ext_ops(kCapAlloc),kCapAlloc,rt::kMaxIoOps,rt::kMaxIoBytes},
                                  rt::kMaxAllocBytes};
    for (const auto& exe : phase44::images(dir,"policy445.jots","policy445")) {
        s1::run(exe,{},0);
        auto image = file25(exe);
        const auto at = image.find(reinterpret_cast<const char*>(&original),0,sizeof(original.base));
        check(at!=image.npos,"extended runtime constants "+exe.filename().string());
        const auto budget = at+(exe.filename()=="policy4451.exe" ? rt::kStage1AllocRo : offsetof(rt::ExeConstExt,max_alloc_bytes));
        check(budget+8<=image.size() && Image25(View(reinterpret_cast<const uint8_t*>(image.data()),image.size())).u64(budget)==rt::kMaxAllocBytes,
              "extended allocation ceiling");
        for (bool allowed : {false,true}) {
            const U mask = allowed ? rt::allowed_ext_ops(kCapAlloc) : 0;
            const U quota = allowed ? 7 : rt::kMaxAllocBytes;
            std::memcpy(image.data()+at,&mask,sizeof(mask));
            std::memcpy(image.data()+budget,&quota,sizeof(quota));
            put(exe,image);
            s1::run(exe,{},1);
        }
    }
}

// Observe the child while it is still alive. A free logical handle alone would
// not detect a leaked OS descriptor on the connect failure path.
void descriptor_count(const fs::path& exe,bool pool=false) {
    const auto log = exe.parent_path()/"markers445";
    fs::remove(log);
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
    HANDLE fd = CreateFileW(log.c_str(),GENERIC_WRITE,FILE_SHARE_READ,&sa,CREATE_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = si.hStdError = fd;
    PROCESS_INFORMATION pi{};
    const bool launched = fd!=INVALID_HANDLE_VALUE && CreateProcessW(exe.c_str(),nullptr,nullptr,nullptr,TRUE,CREATE_NO_WINDOW,
                                                                    nullptr,exe.parent_path().c_str(),&si,&pi);
    if (fd!=INVALID_HANDLE_VALUE) CloseHandle(fd);
    check(launched,"launch handle probe");
    CloseHandle(pi.hThread);
    const auto threads = [&] {
        std::set<DWORD> ids;
        HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD,0);
        if (snapshot!=INVALID_HANDLE_VALUE) {
            THREADENTRY32 row{};
            row.dwSize = sizeof(row);
            if (Thread32First(snapshot,&row)) do {
                if (row.th32OwnerProcessID==pi.dwProcessId) ids.insert(row.th32ThreadID);
            } while (Thread32Next(snapshot,&row));
            CloseHandle(snapshot);
        }
        return ids;
    };
    const auto count = [&] {
        DWORD n = 0;
        return GetProcessHandleCount(pi.hProcess,&n) ? size_t(n) : 0;
    };
#else
    const auto pid = fork();
    if (!pid) {
        const int fd = open(log.c_str(),O_WRONLY|O_CREAT|O_TRUNC,0600);
        if (fd<0 || dup2(fd,1)<0) _exit(127);
        close(fd);
        alarm(12);
        execl(exe.c_str(),exe.c_str(),nullptr);
        _exit(127);
    }
    check(pid>0,"launch descriptor probe");
    const auto threads = [&] {
        std::set<DWORD> ids;
        std::error_code ec;
        const auto path = fs::path("/proc")/std::to_string(pid)/"task";
        for (fs::directory_iterator it(path,ec); !ec && it!=fs::directory_iterator(); it.increment(ec))
            ids.insert(DWORD(std::stoul(it->path().filename().string())));
        return ids;
    };
    const auto count = [&] {
        std::error_code ec;
        const auto path = fs::path("/proc")/std::to_string(pid)/"fd";
        size_t n = 0;
        for (fs::directory_iterator it(path,ec); !ec && it!=fs::directory_iterator(); it.increment(ec)) ++n;
        return n;
    };
#endif
    std::array<size_t,2> observed{};
    std::array<std::set<DWORD>,2> workers;
    const auto start = GetTickCount64();
    for (size_t i=0;i<2;++i) {
        std::error_code ec;
        while (GetTickCount64()-start<8000) {
            if (fs::file_size(log,ec)==i+1 && !ec) {
                observed[i] = count();
                if (pool) workers[i] = threads();
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
#ifdef _WIN32
    if (WaitForSingleObject(pi.hProcess,4000)!=WAIT_OBJECT_0) {
        TerminateProcess(pi.hProcess,127);
        WaitForSingleObject(pi.hProcess,5000);
    }
    DWORD status = 127;
    GetExitCodeProcess(pi.hProcess,&status);
    CloseHandle(pi.hProcess);
#else
    int status = 0;
    pid_t done;
    do { done = waitpid(pid,&status,0); } while (done<0 && errno==EINTR);
    check(done==pid,"wait for descriptor probe");
#endif
    check(!status && observed[0] && observed[0]==observed[1] && file25(log)=="AA" &&
          (!pool || (workers[0].size()>=8 && workers[0]==workers[1])),
          std::format("{}: handles {} -> {}, threads {} -> {}, status {}",pool ? "persistent pool" : "72 refused TCP connects",
                      observed[0],observed[1],workers[0].size(),workers[1].size(),status));
}

void refusals(const fs::path& dir) {
    // Select an ephemeral loopback port and close it. Warm up Winsock before sampling.
    Probe p;
    p.add("%ip:u64 = const.u64(2130706433)");
    p.add("%l:u64 = cap.net_tcp_listen(%ip, 0)");
    p.add("%port:u64 = cap.net_local_port(%l)");
    p.eq("cap.net_close(%l)","0");
    p.eq("cap.net_tcp_connect(%ip, %port, 10)","%none");
    p.eq("cap.stdio_write(V, 1)","1");
    p.eq("cap.sleep_ns(500000000)","0");
    for (int i=0;i<72;++i) p.eq("cap.net_tcp_connect(%ip, %port, 10)","%none");
    p.eq("cap.stdio_write(V, 1)","1");
    p.eq("cap.sleep_ns(500000000)","0");
    p.add("%after:u64 = cap.net_udp_bind(%ip, 0)");
    p.eq("cap.net_close(%after)","0");
    put(dir/"connect445.jots",unit("net,stdio,clock",p.body()));
    for (const auto& exe : phase44::images(dir,"connect445.jots","connect445")) descriptor_count(exe);
}


// Explicit instantiation checks the member type without exposing it or changing the bridge.
using Bridge = GpuRtBridge<U>;
template<std::atomic<U> Bridge::*> struct AtomicPublication {};
template struct AtomicPublication<&Bridge::published_>;

void cuda() {
    check(ptx_elem_bytes("u8")==1 && ptx_elem_bytes("i16")==2 && ptx_elem_bytes("f16")==2 &&
          ptx_elem_bytes("f32")==4 && ptx_elem_bytes("i64")==8 && !ptx_elem_bytes("Record"),"PTX element widths");
    auto build = require(compile_ptx_unit(phase42::unit_ir("axpy_f32")));
    const auto raw = CudaKernel::load_verified_ptx(build.cert,build.ptx,build.policy);
    if (!CudaDriver::instance().available()) {
        check(!raw && raw.error().starts_with("cuda.unavailable"),"verified PTX without CUDA");
        return;
    }
    check(bool(raw),"three-argument PTX load");
    // No work can reach the GPU. Exercise only launch validation, including synthetic
    // region contracts re-certified under their own policy for each element width.
    const PtxLaunchDims dims{{0,1,1},build.cert.block_dim};
    std::array args{CudaArg::u64(8),CudaArg::ptr(0,32),CudaArg::ptr(0,32),CudaArg::f32(1)};
    const auto unbound = raw->launch(dims,args);
    check(!unbound && unbound.error().starts_with("cuda.refused_contract"),"unbound PTX launch refused");
    for (const std::string type : {"u8","u16","Record"}) {
        build.params[1].elem = type;
        build.policy.params_digest = ptx_params_digest(build.params);
        build.cert = verify_ptx_kernel(build.ptx,build.policy);
        const auto kernel = require(CudaKernel::load_verified_ptx(build));
        args[1].bytes = type=="u8" ? 8 : type=="u16" ? 16 : 1024;
        const auto result = kernel.launch(dims,args);
        if (type=="Record") check(!result && result.error().starts_with("cuda.bad_args"),"unknown struct width");
        else {
            check(bool(result),"exact-size CUDA "+type);
            --args[1].bytes;
            const auto short_arg = kernel.launch(dims,args);
            check(!short_arg && short_arg.error().starts_with("cuda.region_too_small"),"short CUDA "+type);
        }
    }
    auto bridge = require(Bridge::create());
    std::atomic<bool> done{false};
    auto reader = std::async(std::launch::async,[&] {
        U last = 0;
        while (!done.load()) {
            const auto n = bridge.published();
            if (n<last || n>32) return false;
            last = n;
            std::this_thread::yield();
        }
        return bridge.published()==32;
    });
    bool ok = true;
    for (int i=0;i<32;++i)
        ok &= bool(bridge.step([](cu::CUstream,cu::CUdeviceptr) -> std::expected<void,std::string> { return {}; }));
    done = true;
    check(ok && reader.get() && Bridge(std::move(bridge)).published()==32,"concurrent bridge publication");
}

template<class T>
void atan2(const fs::path& dir) {
    const auto t = phase43::type<T>();
    auto src = phase43::scalar(t,t,"call.direct(math_atan2_"+t+", x, y)");
    using F = T (*)(U,uint8_t*,T,T);
    phase43::both<F>(dir,"@import \"lib/math.jots\"\n"+src,[](F a,F b) {
        uint8_t v = 0;
        for (auto f : {a,b})
            check(std::isnan(f(1,&v,T(0),std::numeric_limits<T>::quiet_NaN())),"atan2(0,NaN)");
    });
}

void libraries(const fs::path& dir) {
    atan2<float>(dir);
    atan2<double>(dir);
    const auto sort = program("N:u64, V:region_mut<u64,N>, B:region_mut<f64,N>, count:u64",
        "N, V, B, count","N=>rcx, V=>rdx, B=>r8",R"(wave.for %i = 0 to N step 1 {
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    %v:u64 = load.scalar<u64>(V, %i)
  }
  %a:u64 = call.direct(sort_u64_asc_n, V, N, count)
  %b:u64 = call.direct(sort_f64_asc_n, B, N, count)
  wave.return(count))",R"(req proof.align(V, 8)
  req proof.align(B, 8)
  req region.disjoint(V, B)
  req proof.size(N <= 4096)
  ensures writes(V, B))");
    using F = U (*)(U,U*,double*,U);
    phase43::both<F>(dir,"@import \"lib/sort.jots\"\n"+sort,[](F a,F b) {
        for (auto f : {a,b}) for (U count : {0,1,4,6}) {
            std::array<U,6> u{9,U(-1),5,4,1,0};
            std::array<double,6> d{4,-2,5,1,-7,-9};
            const auto x = count==6 ? std::array<U,6>{0,1,4,5,9,U(-1)} :
                           count==4 ? std::array<U,6>{4,5,9,U(-1),1,0} : u;
            const auto y = count==6 ? std::array<double,6>{-9,-7,-2,1,4,5} :
                           count==4 ? std::array<double,6>{-2,1,4,5,-7,-9} : d;
            check(f(6,u.data(),d.data(),count)==count && u==x && d==y,"u64 and f64 prefix sort including untouched tail");
        }
    });

    auto src = unit("stdio",R"(%n:u64 = cap.stdio_read(B, 64)
  %values:local_mut<f64, 4> = local.buf<f64, 4>()
  %cnt:u64 = call.direct(json_parse_f64_array_value, B, 64, 10, %n, %values, 4, M)
  %x:f64 = load.scalar<f64>(%values, 0)
  %y:f64 = load.scalar<f64>(%values, 1)
  %xb:u64 = cast.bitcast_f64_to_u64(%x)
  %yb:u64 = cast.bitcast_f64_to_u64(%y)
  %w1:u64 = cap.stdio_write(M, 16)
  store.scalar(M, 0, %xb)
  store.scalar(M, 1, %yb)
  %w2:u64 = cap.stdio_write(M, 16)
  %tiny:f64 = const.f64(0.000015)
  %small:f64 = const.f64(0.0000000001)
  %len:u64 = call.direct(strconv_fmt_f64_general, V, 64, 0, %tiny, 6)
  %w3:u64 = cap.stdio_write(V, %len)
  %len2:u64 = call.direct(strconv_fmt_f64_general, V, 64, 0, %small, 6)
  %w4:u64 = cap.stdio_write(V, %len2)
  store.scalar(M, 0, %cnt)
  %w5:u64 = cap.stdio_write(M, 8)
  wave.return(%z))",{},2);
    src = change(src,"dim: V -> scalar","dim: V -> scalar, oracle: spec(V,B,M) == 0");
    src = change(src,"ensures writes",R"(req proof.borrow(V, exclusive)
  req proof.borrow(B, exclusive)
  req proof.borrow(M, exclusive)
  ensures writes)");
    put(dir/"json445.jots","@import \"lib/json.jots\"\n"+src);
    const U record[]{19,0,std::bit_cast<U>(1.5),std::bit_cast<U>(2.5)};
    const std::string want(reinterpret_cast<const char*>(record),sizeof(record));
    const U count = 2;
    for (const auto& exe : phase44::images(dir,"json445.jots","json445"))
        s1::run(exe,{},0,want+"1.500000e-051.000000e-10"+std::string(reinterpret_cast<const char*>(&count),8),
                R"({"values":[1.5,2.5]})");
}

void apps(const fs::path& dir,const std::string& stage,const Review& expect) {
    const auto csv = dir/("csv"+stage+(s3::windows ? ".exe" : ""));
    for (const auto& [input,value] : {std::pair{"1.5e-5","1.500000e-05"},{"1e-10","1.000000e-10"},{"nan\ninf\n2","2.000000"}}) {
        put(dir/"row445.csv",std::string(input)+"\n");
        const auto [rc,out] = s1::child(csv,{"row445.csv"});
        expect(!rc && out==std::format("count=1\nmean={0}\nstddev=0.000000\nmedian={0}\ngeomean={0}\n",value),
               ("Stage "+stage+" CSV "+value).c_str());
    }
    for (const std::string arg : {"--help","abc","-5"}) for (const std::string app : {"mc44","log44"}) {
        const auto exe = dir/(app+stage+".exe");
        const auto [rc,out] = s1::child(exe,{arg},{},s1::ChildMode::ReadOnlyStdout);
        expect(rc==1 && out.starts_with(app=="mc44" ? "usage: cli_parallel_mc " : "usage: cli_stream_log_analyzer "),
               ("Stage "+stage+" "+app+" stderr usage "+arg).c_str());
    }
    phase44::server(dir/("http44"+stage+".exe"),[&](uint16_t port) {
        const auto test = [&](std::string header,int status) {
            // Terminate the request here, so the helper's default header falls entirely in the body.
            const auto out = phase44::request(port,"POST /stats HTTP/1.1\r\nHost: localhost\r\n"+header+"\r\n\r\n","");
            expect(out.starts_with(std::format("HTTP/1.1 {} ",status)),("Stage "+stage+" HTTP "+header).c_str());
        };
        test("Content-Length: 18446744073709551615",413);
        test("Content-Length: 70000",413);
        test("Content-Length: 1\r\nContent-Length: 1",400);
        for (const std::string val : {"+1","-1","1x",""}) test("Content-Length: "+val,400);
        test("Transfer-Encoding: chunked",400);
    });
}

} // namespace phase445

void test_phase_4_4_5(const fs::path& dir) {
    using namespace phase445;
    const Review assert_ok = [](bool ok,const char* what){ check(ok,what); };
    rss(dir);
    workers(assert_ok);
    contracts(dir,assert_ok);
    hybrid();
    vector_args(dir,false,assert_ok);
    vector_args(dir,true,assert_ok);
    registers();
    limits(dir);
    dispatcher(dir);
    refusals(dir);
    cuda();
    libraries(dir);
}

void review_phase_4_4_5(const fs::path& dir,const phase445::Review& expect) {
    using namespace phase445;
    cache(expect);
    // With a call graph but no helpers the two-argument certifier synthesizes
    // the entry span itself. It must bind the same local area as the encoder.
    const auto local = parse(phase43::simple());
    const auto wave = require(compile_wave_unit(local));
    const auto cert = certify_unit(local,wave.kernel.code);
    expect(cert.verified && cert.fn_spans==wave.fn_spans,"certify_unit synthesized local.buf entry span");
    // The allocator reloads the live YMM value between vextractf128 and vmaxpd.
    const auto ir = register_unit(true);
    const auto code = require(compile_unit(ir)).code;
    const auto machine = certify_unit(ir,code);
    check(machine.verified,"parallel_for reduction machine certificate");
    expect(verify_hybrid(ir,code,machine).verified,"hybrid reduce.max after parallel_for spill reload");
    imports(dir,expect);
    wide_context(dir,expect);
    host(dir,expect);
    for (const std::string stage : {"0","1"}) apps(dir,stage,expect);
}

// 47. Keep the source, IR, decoded calls, and observable behavior separate.
// The optimizer and the hybrid model share the same IR rewrite.
namespace phase45 {
using s4::U;
using s4::change;
using s1::put;
using phase43::cli;
using phase43::program;
using phase445::Review;
constexpr auto cpu_file = "kernels/ecs_physics_step_f32.jots";

void focus(const fs::path& dir) {
    const std::string unit = "ecs_physics_step_f32";
    const auto ir = s2::load(dir/cpu_file);
    const auto cert = certify_unit(ir,require(compile_unit(ir)).code);
    check(cert.verified && cert.fn_spans.size()==4,"4.5 focus reference spans");
    for (const std::string target : {"entry","ecs_physics_step_f32","ecs_phys","spatial_clamp_coord","spatial_cl",
                                     "absent","spatial_"}) {
        const bool bad = target=="absent" || target=="spatial_";
        const bool helper = target.starts_with("spatial_cl");
        const std::string name = helper ? "spatial_clamp_coord" : unit;
        const auto [rc,json] = cli(dir,std::format("verify {} --only {} --json --no-cache",cpu_file,target));
        check(rc==(bad ? 2u : 0u) && ProjectionJson{json}.valid() &&
              json.contains(R"("schema":"jot.verify.only/1")") && json.contains(std::format(R"("file":"{}")",cpu_file)) &&
              json.contains(std::format(R"("target":"{}")",target)),target+" "+json);
        if (bad) {
            check(json.contains(R"("verdict":"REJECTED")") && json.contains(target=="absent" ? "no function" : "ambiguous"),json);
        } else {
            const auto& span = cert.fn_spans[helper ? 1 : 0];
            const auto count = std::ranges::count_if(cert.listing,[&](const auto& i) {
                return i.offset>=span.offset && i.offset<span.offset+span.size;
            });
            check(json.contains(std::format(R"("unit":"{}")",unit)) && json.contains(std::format(R"("matched_span":"{}")",name)) &&
                  json.contains(std::format(R"("match":"{}")",target==name || target=="entry" ? "exact" : "prefix")) &&
                  json.contains(std::format("\"inst_count\":{},",count)) && json.contains(R"("verdict":"VERIFIED")") &&
                  json.contains("\"frame_bytes\":") && json.contains("\"local_bytes\":0,") &&
                  json.contains(helper ? "\"stack_bound\":64," : "\"stack_bound\":") &&
                  json.contains("\"worst_stack_bytes\":") && json.contains("\"wcet_cycles\":") &&
                  json.contains("\"proof_zero_alloc\":true") && json.contains("\"proof_wcet_cycles\":1600000000") &&
                  json.contains(R"("hybrid":"SKIPPED")") && json.contains("\"diagnostics\":[]"),json);
        }
        std::vector<std::string> args{cpu_file,"--verify","--only",target};
        if (target=="spatial_cl" || target=="absent") args.push_back("--diag");
        const auto [status,line] = s1::child(dir/s3::compiler,args);
        if (bad) check(status==2 && line.starts_with("REJECTED "+unit+"::"+target+": ") &&
                       line.contains(target=="absent" ? "no such function" : "ambiguous"),line);
        else check(!status && line.starts_with("VERIFIED "+unit+"::"+name+" (") &&
                   line.contains(" insts, stack ") && line.ends_with(" B)\n"),line);
    }
    const auto [rc,out] = cli(dir,"verify "+std::string(cpu_file)+" --only spatial_cell_id");
    check(!rc && out.contains("spatial_cell_id") && out.contains("VERIFIED"),out);
    const std::string decl = "@fn broken(x:u64) -> u64 {\n  proof.stack_bound(64)\n  %t:u64 = unknown(x)\n  wave.return(%t)\n}\n";
    put(dir/"bad45.jots",phase43::scalar("u64","u64","call.direct(broken, x)",decl));
    const auto [error,json] = cli(dir,"verify bad45.jots --only broken --json");
    check(error==2 && ProjectionJson{json}.valid() && json.contains("broken") && json.contains("REJECTED"),json);
    const auto [status,line] = s1::child(dir/s3::compiler,{"bad45.jots","--verify","--only","broken","--diag"});
    check(status==6 && line.contains("ERROR 6"),line);
}

// Count only decoded direct calls in the entry, never an E8 in a displacement.
// For an executable the gate is a separate span and its calls are not helper calls.
void calls(const fs::path& dir,const std::string& source,size_t expected,bool gated=false,const Review* review=nullptr,const char* why="") {
    put(dir/"calls45.jots",source);
    const auto ir = s2::load(dir/"calls45.jots");
    const s1::Entry e(ir);
    const auto spans = 1+verify_ir(ir).contract.fns.size();
    check(e.cert.fn_spans.size()==spans+size_t(gated),"4.5 Stage 0 retained spans");
    size_t n = 0;
    for (const auto& x : e.cert.listing) {
        if (x.offset>=e.cert.fn_spans.front().size) break;
        if (x.mnemonic=="call" && (!gated || size_t(x.target)!=e.cert.cap_gate_offset)) {
            check(e.code[x.offset]==0xe8,"4.5 rel32 encoding");
            ++n;
        }
    }
    check(n==expected,std::format("Stage 0 {} calls, expected {}: {}",n,expected,source));
    const auto image = s3::build(dir,"calls45.jots","calls45.bin",gated ? "pe-exe" : "dll");
    const auto ins = [&] {
        if (!gated) return s4::decode(s4::layout(Image25(View(reinterpret_cast<const uint8_t*>(image.data()),image.size())),
                                                "jot_qa43",true),true);
        const auto text = s5::pe_text(image);
        return s4::decode({text.substr(s5::gate_offset(text)),{},0,64,0,0},true,true);
    }();
    // In these Stage 1 fixtures @wave is emitted last.
    n = 0;
    size_t returns = 0;
    for (const auto& x : ins) {
        if (returns+1==spans && x.call && (!gated || x.target)) ++n;
        if (x.op==0xc3) ++returns;
    }
    if (review) { (*review)(returns==spans && n==expected,why); return; }
    check(returns==spans && n==expected,std::format("Stage 1 {} spans, {} calls, expected {}, {}: {}",returns,n,spans,expected,source));
}

const std::string leaf = R"(@fn choose(y:u64, x:u64) -> u64 {
  proof.stack_bound(256)
  %t:u64 = iadd(y, x)
  %lt:bool = cmp.lt(y, x)
  wave.if (%lt) -> (%r:u64) {
    %a:u64 = bit.xor(%t, 17)
    wave.yield(%a)
  }
  wave.else {
    %b:u64 = isub(%t, 3)
    wave.yield(%b)
  }
  wave.return(%r)
}
)";

std::string repeated(const std::string& decl) {
    return program("N:u64, V:region_mut<u8,N>, x:u64, y:u64","N, V, x, y","N=>rcx, V=>rdx",
        phase43::touch+R"(%t_i0:u64 = iadd(x, 7)
  %x_a1:u64 = isub(y, 9)
  %a:u64 = call.direct(choose, x, y)
  %b:u64 = call.direct(choose, %a, 13)
  %c:u64 = call.direct(choose, y, %b)
  %d:u64 = iadd(%t_i0, %x_a1)
  %r:u64 = bit.xor(%d, %c)
  wave.return(%r))",phase43::scalar_req,decl);
}

void inlining(const fs::path& dir,const Review* review=nullptr) {
    using Fn = U (*)(U,uint8_t*,U,U);
    std::vector<U> reference;
    for (bool expand : {false,true}) {
        // A local buffer keeps the otherwise identical helper out of both inliners.
        const auto src = repeated(expand ? leaf : change(leaf,"  %t:u64","  %buf:local_mut<u64, 2> = local.buf<u64, 2>()\n  %t:u64"));
        calls(dir,src,expand ? 0 : 3);
        const auto lowered = inline_module_calls(parse(src));
        check(expand ? lowered && lowered->sites==3 : !lowered,"4.5 SSA expansion count");
        phase43::both<Fn>(dir,src,[&](Fn a,Fn b) {
            const auto choose = [](U x,U y) { return x<y ? (x+y)^17 : x+y-3; };
            size_t i = 0;
            for (U x : std::array<U,5>{0,1,13,232,UINT64_MAX}) for (U y : {0,4,17,232}) {
                const U want = ((x+7)+(y-9)) ^ choose(y,choose(choose(x,y),13));
                uint8_t byte = 0;
                const U value = a(1,&byte,x,y);
                check(value==want && byte==1 && b(1,&byte,x,y)==value && byte==0,"4.5 shadowing, literal and yield");
                if (!expand) reference.push_back(value);
                else check(reference.at(i++)==value,"4.5 retained call vs inline");
            }
        });
    }
    calls(dir,phase43::many(8,8),0);
    calls(dir,phase43::many(9,9),1);
    const auto scalar = [](const std::string& helper) { return phase43::scalar("u64","u64","call.direct(outer, x)",helper); };
    const std::string outer = R"(@fn outer(x:u64) -> u64 {
  proof.stack_bound(256)
  %a:u64 = call.direct(choose, x, 7)
  wave.return(%a)
}
)";
    calls(dir,scalar(change(leaf,"  %t:u64","  %buf:local_mut<u64, 2> = local.buf<u64, 2>()\n  %t:u64")+outer),1);
    if (review) calls(dir,scalar(leaf+outer),1,false,review,"Stage 1 retained call to non-leaf outer");
    for (int count : {24,25}) {
        std::string fn = "@fn outer(x:u64) -> u64 {\n  proof.stack_bound(256)\n";
        for (int i=0;i<count-2;++i)
            fn += std::format("  %a{}:u64 = bit.xor({}, {})\n",i,i ? "%a"+std::to_string(i-1) : "x",i+1);
        fn += std::format("  wave.return(%a{})\n}}\n",count-3);
        // Use five arguments to exercise the source inliner independently
        // of the older four-argument IR fast path.
        const auto wide = change(fn,"outer(x:u64)","outer(x:u64, b:u64, c:u64, d:u64, e:u64)");
        calls(dir,change(scalar(wide),"outer, x","outer, x, y, x, y, x"),size_t(count>24));
        if (review && count==25) calls(dir,scalar(fn),1,false,review,"Stage 1 retained call to 25-statement helper");
    }
    calls(dir,"@import \"lib/ecs.jots\"\n"+phase43::scalar("u64","u64","call.direct(ecs_make_handle, x, y)"),0);
    const std::string loop = R"(@fn outer(x:u64) -> u64 {
  proof.stack_bound(256)
  wave.for %i = 0 to 3 step 1 iter(%a = x) -> (%r) {
    proof.terminates(steps = 3)
    proof.affine_bounds(%i < 3)
    %b:u64 = iadd(%a, %i)
    wave.yield(%b)
  }
  wave.return(%r)
}
)";
    calls(dir,scalar(loop),0);
    calls(dir,change(change(change(scalar(loop),"%r:u64 = call.direct(outer, x)","%r:u64 = iadd(x, y)"),
                     "    %byte:u8","    %q:u64 = call.direct(outer, x)\n    %byte:u8"),"%flip:u8 = bit.xor(%byte, 1)","%lo:u8 = cast.trunc<u8>(%q)\n    %flip:u8 = bit.xor(%byte, %lo)"),1);
    calls(dir,phase44::unit("clock", "%v:u64 = call.direct(now)\n  wave.return(%v)",R"(@fn now() -> u64 {
  proof.stack_bound(256)
  %v:u64 = cap.clock_ns()
  wave.return(%v)
}
)"),1,true);
    calls(dir,phase44::unit("parallel",R"(%w:u64 = cap.parallel_for(part, 3, 2, V, B, 7)
  %v:u64 = call.direct(part, 0, 3, V, B, %w)
  wave.return(%v))",phase44::worker),1,true);
}

// Stage 0 has no native SIMD @fn ABI. Test its IR eligibility, then
// inspect the actual Stage 1 entry for the supported vector/mask ABI.
void vector_args(const fs::path& dir,const Review* review=nullptr) {
    auto src = program("V:region<f32,8>","V","V=>rcx",R"(wave.for %i = 0 to 8 step 1 {
    proof.terminates(steps = 8)
    proof.affine_bounds(%i < 8)
    %q:f32 = load.scalar<f32>(V, %i)
  }
  %a:v<8,f32> = load.vec<8>(V, 0, align=32)
  %x:f32 = const.f32(4.0)
  %b:v<8,f32> = splat<8,f32>(%x)
  %m:mask<8> = mask.lt_f32(%a, %b)
  %s:f32 = call.direct(sum, %a, %m)
  %bits:u32 = cast.bitcast_f32_to_u32(%s)
  %r:u64 = cast.zext<u64>(%bits)
  wave.return(%r))","req proof.align(V, 32)\n  ensures abs(error) <= gamma_f32(16)",R"(@fn sum(v:v<8,f32>, m:mask<8>) -> f32 {
  proof.stack_bound(256)
  %z:f32 = const.f32(0.0)
  %zero:v<8,f32> = splat<8,f32>(%z)
  %x:v<8,f32> = select.vec(m, v, %zero)
  %r:f32 = reduce.add(%x)
  wave.return(%r)
}
)","u64",8);
    src = change(src,"strict_ieee","bounded_reassoc");
    if (!review) {
        src = change(src,"m:mask<8>)","m:mask<8>, a:u64, b:u64, c:u64)");
        src = change(src,"sum, %a, %m)","sum, %a, %m, 1, 2, 3)");
    }
    check(!inline_module_calls(parse(src)),"4.5 SIMD parameters excluded from Stage 0 inlining");
    put(dir/"vec45.jots",src);
    const auto image = s3::build(dir,"vec45.jots","vec45.dll","dll");
    const Image25 view(View(reinterpret_cast<const uint8_t*>(image.data()),image.size()));
    const auto ins = s4::decode(s4::layout(view,"jot_qa43",true),true);
    const bool retained = std::ranges::count_if(ins,[](const auto& x){return x.call;})==1;
    if (review) (*review)(retained,"Stage 1 retained two-argument vector/mask call");
    else check(retained,"4.5 Stage 1 vector/mask call retained");
}

void ecs(const fs::path& dir) {
    phase44::Probe p;
    p.add(R"(%go:bool = cmp.ne(N, 0)
  wave.if (%go) -> (%result:u64) {
  wave.for %i = 0 to 4 step 1 {
    proof.terminates(steps = 4)
    proof.affine_bounds(%i < 4)
    %q:u64 = const.u64(7)
    store.scalar(V, %i, %q)
  })");
    p.add("%z:u64 = const.u64(0)");
    p.add("%none:u64 = const.u64(18446744073709551615)");
    p.eq("call.direct(ecs_init, V, S, D, G, F, 5)","5");
    p.eq("call.direct(ecs_count, V)","0");
    for (int i=0;i<5;++i) {
        p.add(std::format("%h{}:u64 = call.direct(ecs_spawn, V, S, D, G, F, 5)",i));
        p.eq(std::format("call.direct(ecs_handle_id, %h{})",i),std::to_string(i));
        p.eq(std::format("call.direct(ecs_handle_gen, %h{})",i),"1");
    }
    p.eq("call.direct(ecs_spawn, V, S, D, G, F, 5)","0");
    p.eq("call.direct(ecs_alive, V, S, G, %h0, 5)","1");
    p.eq("call.direct(ecs_despawn, V, S, D, G, F, 5, %h0)","4");
    p.eq("call.direct(ecs_dense_slot, V, S, G, %h4, 5)","0");
    p.eq("call.direct(ecs_despawn, V, S, D, G, F, 5, %h1)","3");
    p.eq("call.direct(ecs_dense_slot, V, S, G, %h3, 5)","1");
    p.eq("call.direct(ecs_despawn, V, S, D, G, F, 5, %h2)","2");
    p.eq("call.direct(ecs_despawn, V, S, D, G, F, 5, %h2)","%none");
    p.eq("call.direct(ecs_count, V)","2");
    p.add("%new:u64 = call.direct(ecs_spawn, V, S, D, G, F, 5)");
    p.eq("call.direct(ecs_handle_id, %new)","2");
    p.eq("call.direct(ecs_handle_gen, %new)","2");
    p.eq("call.direct(ecs_alive, V, S, G, %h2, 5)","0");
    p.eq("call.direct(ecs_dense_slot, V, S, G, %h2, 5)","%none");
    p.eq("call.direct(ecs_despawn, V, S, D, G, F, 5, %h2)","%none");
    p.eq("call.direct(ecs_alive, V, S, G, %new, 5)","1");
    p.eq("call.direct(ecs_dense_slot, V, S, G, %new, 5)","2");
    std::string req;
    constexpr std::string_view names = "VSDGF";
    for (size_t i=0;i<names.size();++i) {
        req += std::format("req proof.align({}, 8)\n  ",names[i]);
        for (char j : names.substr(i+1)) req += std::format("req region.disjoint({}, {})\n  ",names[i],j);
    }
    const auto src = "@import \"lib/ecs.jots\"\n"+program(
        "N:u64, V:region_mut<u64,4>, S:region_mut<u64,5>, D:region_mut<u64,5>, G:region_mut<u64,5>, F:region_mut<u64,5>",
        "N, V, S, D, G, F","N=>rcx, V=>rdx, S=>r8",
        p.code+"wave.yield("+p.result+")\n  }\n  wave.else {\n    wave.yield(N)\n  }\n  wave.return(%result)",
        req+"req proof.size(N <= 1)\n  ensures writes(V, S, D, G, F)");
    using Fn = U (*)(U,U*,U*,U*,U*,U*);
    phase43::both<Fn>(dir,src,[](Fn a,Fn b) {
        for (auto fn : {a,b}) {
            std::array<U,4> m{};
            std::array<U,5> s{},d{},g{},f{};
            const U result = fn(1,m.data(),s.data(),d.data(),g.data(),f.data());
            check(!result && m==std::array<U,4>{3,2,5,5} && g==std::array<U,5>{2,2,2,1,1} &&
                  s==std::array<U,5>{UINT64_MAX,UINT64_MAX,2,1,0} && d==std::array<U,5>{4,3,2,UINT64_MAX,UINT64_MAX} &&
                  !f[0] && f[1]==1,std::format("4.5 ECS probe {}",result));
        }
    });
}

void spatial(const fs::path& dir,const Review* review=nullptr) {
    const auto src = "@import \"lib/spatial.jots\"\n"+program(
        "N:u64, V:region<f32,24>, G:region_mut<u64,17>, B:region_mut<u64,16>","N, V, G, B","N=>rcx, V=>rdx, G=>r8",
        R"(%go:bool = cmp.ne(N, 0)
  wave.if (%go) -> (%result:u64) {
  wave.for %i = 0 to 16 step 1 {
    proof.terminates(steps = 16)
    proof.affine_bounds(%i < 16)
    %q:u64 = const.u64(7)
    store.scalar(B, %i, %q)
  }
  %inv:f32 = const.f32(0.5)
  %a:f32 = load.scalar<f32>(V, 0)
  %b:f32 = load.scalar<f32>(V, 1)
  %c:f32 = load.scalar<f32>(V, 2)
  %d:f32 = load.scalar<f32>(V, 3)
  %x:u64 = call.direct(spatial_clamp_coord, %a, %inv, 2)
  %y:u64 = call.direct(spatial_clamp_coord, %b, %inv, 2)
  %z:u64 = call.direct(spatial_clamp_coord, %c, %inv, 2)
  %w:u64 = call.direct(spatial_clamp_coord, %d, %inv, 2)
  %cell:u64 = call.direct(spatial_cell_id, %a, %c, %b, %inv, 2)
  %n:u64 = call.direct(spatial_build_grid, 8, V, G, B, %inv, 2, 24, 17, 16)
  %xy:u64 = iadd(%x, %y)
  %zw:u64 = iadd(%z, %w)
  %s:u64 = imul(%xy, 100)
  %t:u64 = imul(%zw, 10)
  %u:u64 = iadd(%s, %t)
  %v:u64 = iadd(%u, %cell)
  %r:u64 = iadd(%v, %n)
  wave.yield(%r)
  }
  wave.else {
    wave.yield(N)
  }
  wave.return(%result))",R"(req proof.size(N <= 1)
  req proof.align(V, 32)
  req proof.align(G, 8)
  req proof.align(B, 8)
  req region.disjoint(V, G)
  req region.disjoint(V, B)
  req region.disjoint(G, B)
  ensures writes(G, B))");
    using Fn = U (*)(U,const float*,U*,U*);
    phase43::both<Fn>(dir,src,[&](Fn a,Fn b) {
        alignas(32) const float pos[]{-4,1.999f,2,99,0,2,3,0, 0,2,0,2,2,0,0,0, 0,2,0,2,2,0,2,0};
        // Cells 0,6,1,7,6,1,5,0. Poison all output words on each replay.
        for (auto fn : {a,b}) for (U poison : {37,91}) {
            std::array<U,18> g;
            std::array<U,17> ids;
            g.fill(poison);
            ids.fill(poison);
            const U placed = fn(1,pos,g.data(),ids.data());
            check(placed==30 && g[17]==poison && ids[16]==poison &&
                  std::ranges::equal(std::span(g).first(16),std::array<U,16>{2,2,0,0,0,1,2,1,0,2,4,4,4,4,5,7}) &&
                  std::ranges::equal(std::span(ids).first(16),std::array<U,16>{0,6,1,7,6,1,5,0,0,7,2,5,6,1,4,3}),
                  std::format("4.5 clamp, cell ID, stable counting sort and guards ({})",placed));
            if (review && poison==37) (*review)(g[16]==8,fn==a ? "Stage 0 CSR terminal offset == N" : "Stage 1 CSR terminal offset == N");
        }
    });
}

struct World {
    std::vector<float> p,v;
    explicit World(size_t n) : p(3*n),v(3*n) {
        for (size_t i=0;i<n;++i) {
            p[i] = 2.5f+float(i%11);
            p[n+i] = 2.5f+float((i/11)%11);
            p[2*n+i] = 6.5f+float(i/121);
            v[i] = float(int(i%9)-4)*.125f;
            v[n+i] = .25f;
            v[2*n+i] = -.75f;
        }
        if (!n) return;
        p[0] = .26f;
        v[0] = -3;
        if (n<7) return;
        // Two approaching pairs, one within a cell, one across all three axes.
        for (size_t axis=0;axis<3;++axis) {
            const size_t j = axis*n;
            p[j+1] = 3.25f;
            p[j+2] = 3.375f;
            p[j+3] = 4.9375f;
            p[j+4] = 5.0625f;
            v[j+1] = v[j+3] = 1;
            v[j+2] = v[j+4] = -1;
        }
        p[n+5] = 15.74f;
        v[n+5] = 4;
        p[2*n+6] = .25f;
        if (n>128) p[128] = p[127]+.25f; // interaction across CTA tiles
    }
};

// Keep the strict-IEEE rounding points even under GCC -mfma.
float mul(float a,float b) { volatile float product = a*b; return product; }
const std::array<float,16> params{.03125f,-9.8f,.997f,16,1,.25f,80,-.8f};

U step(World& w) {
    const auto initial = w.p;
    const size_t n = initial.size()/3;
    const float dt = params[0], lo = params[5], hi = params[3]-lo;
    U contacts = 0;
    // All pairs, independent of the grid. The fixtures stay below the 16-body cap
    // and have at most one contact per body, so accumulation order is immaterial.
    for (size_t i=0;i<n;++i) {
        std::array<float,3> delta{};
        for (size_t j=0;j<n;++j) {
            if (i==j) continue;
            float d2 = 0;
            std::array<float,3> d{};
            for (size_t k=0;k<3;++k) {
                d[k] = initial[k*n+i]-initial[k*n+j];
                d2 += mul(d[k],d[k]);
            }
            if (d2<=1e-9f || d2>=4*lo*lo) continue;
            ++contacts;
            const float distance = std::sqrt(d2);
            const float scale = mul(params[6]*dt,2*lo-distance)/distance;
            for (size_t k=0;k<3;++k) delta[k] += mul(d[k],scale);
        }
        for (size_t k=0;k<3;++k) {
            const size_t j = k*n+i;
            float speed = w.v[j]+delta[k];
            if (k==1) speed += mul(params[1],dt);
            speed *= params[2];
            const float q = initial[j]+mul(speed,dt);
            w.p[j] = std::clamp(q,lo,hi);
            w.v[j] = q<lo || q>hi ? speed*params[7] : speed;
        }
    }
    return contacts;
}

void cpu(const fs::path& dir) {
    const auto ir = s2::load(dir/cpu_file);
    const s1::Entry e(ir);
    constexpr U budget = 1600000000;
    check(e.cert.rt.zero_alloc && e.cert.rt.wcet_budget==budget && e.cert.wcet_upper_cycles &&
          e.cert.wcet_upper_cycles<=budget,"4.5 Stage 0 RT");
    tcb_detail::Decoder dec(View(e.code).first(e.cert.fn_spans.front().size),true,0,true);
    dec.run();
    check(!dec.fatal && dec.ymm_used && std::ranges::none_of(dec.info,[](const auto& x) {
        return x.mem_rsp && x.vex && x.L;
    }),"4.5 AVX2 integration without YMM spills");
    const auto arm = require(compile_arm64_unit(ir));
    const auto ac = certified25(arm,ir);
    check(ac.extended && ac.rt.zero_alloc && ac.rt.wcet_budget==budget &&
          ac.wcet_upper_cycles && ac.wcet_upper_cycles<=budget,"4.5 ARM64 RT");
    const std::string name = "ecs_physics_step_f32";
    s3::build(dir,cpu_file,name+".dll","dll");
    const auto cost = phase41::verified(dir,cpu_file,budget);
    const auto line = s5::verdict(dir,cpu_file,nullptr,cost);
    check(line.ends_with(" zero_alloc\n"),line);
    s1::run(dir/s3::compiler,{cpu_file,"--verify"},0,line);
    using Fn = U (*)(U,float*,float*,U*,U*,const float*);
    phase43::native(dir,cpu_file,name,[&](const Library25& a,const Library25& b,const std::string& sym) {
        for (U n : {0,1,7,8,15,32,64,256}) {
            const World initial(n);
            World ref = initial;
            const U hits = step(ref);
            check(n<7 || hits>=4,"4.5 contact fixture");
            std::vector<U> grid(8194,UINT64_MAX), ids(2*n+1,UINT64_MAX);
            const auto where = std::format("4.5 physics N={}",n);
            using A = Arm64Arg;
            const auto neon = run_arm64_unit(arm,ac,{A::u64(n),A::region(arm_bytes(initial.p.data(),3*n),true),
                A::region(arm_bytes(initial.v.data(),3*n),true),A::region(arm_bytes(grid.data(),8193),true),
                A::region(arm_bytes(ids.data(),2*n),true),A::region(arm_bytes(params.data(),16))});
            if (!neon) throw std::runtime_error(where+" "+neon.error().message);
            check(neon->x0==hits && neon->regions[1]==arm_bytes(ref.p.data(),3*n) &&
                  neon->regions[2]==arm_bytes(ref.v.data(),3*n),where+" NEON vs all pairs");
            for (auto fn : {a.symbol<Fn>(sym),b.symbol<Fn>(sym)}) {
                alignas(32) std::array<float,3*256+8> p{},v{};
                std::ranges::copy(initial.p,p.begin());
                std::ranges::copy(initial.v,v.begin());
                std::ranges::fill(grid,UINT64_MAX);
                std::ranges::fill(ids,UINT64_MAX);
                check(fn(n,p.data(),v.data(),grid.data(),ids.data(),params.data())==hits &&
                      phase42::same(std::span(p).first(3*n),ref.p) && phase42::same(std::span(v).first(3*n),ref.v) &&
                      p[3*n]==0 && v[3*n]==0 && grid.back()==UINT64_MAX && ids.back()==UINT64_MAX &&
                      neon->regions[3]==arm_bytes(grid.data(),8193) && neon->regions[4]==arm_bytes(ids.data(),2*n) &&
                      (!n || grid[8192]==n),where+" native vs all pairs and NEON CSR");
            }
        }
    });
}

void gpu() {
    using namespace phase42;
    const auto ir = unit_ir("gpu_physics_broadphase_f32");
    const auto art = require(aot::emit_ptx(ir,PtxBuildOptions{"sm_75"}));
    const auto& b = art.build;
    const auto c = verify_ptx_kernel(ir,b.ptx);
    check(c.verified && c.schema=="JOT-PTX-CERT/1" && c.cert_digest==b.cert.cert_digest &&
          ptx_certificate_binds(c,b.ptx) && c.block_dim==Dims{128,1,1} && c.barrier_count==2 &&
          c.barrier_uniform && c.bank_conflict_free && c.worst_bank_conflict_way==1 && c.shared_bytes==1536 &&
          c.wcet_bounded && c.wcet_budget_cycles==32000000 && c.wcet_upper_cycles && c.wcet_upper_cycles<=32000000 &&
          format_jots(ir).contains("req proof.zero_alloc()") && !b.ptx.contains(".local") && !b.ptx.contains("call "),
          "4.5 certified tiled physics");
    check(s3::digest(art.text)=="3a635e0703b24506c8ce0f35245dc5652285bc14e40335073b2a43b1b8c340eb",
          "4.5 cross-OS PTX artifact");
    auto kernel = CudaKernel::load_verified_ptx(b);
    if (CudaDriver::instance().available() && !kernel) throw std::runtime_error(kernel.error());
    const Runner run{b,kernel ? &*kernel : nullptr};
    Floats cfg(params.begin(),params.end());
    std::copy(params.begin()+5,params.begin()+8,cfg.begin()+4);
    for (uint32_t n : {0,1,7,128,129}) {
        const World initial(n);
        World ref = initial;
        step(ref);
        Floats p(3*n,-99),v(3*n,-99);
        run.run({Arg::u64(n),Arg::region(initial.p),Arg::region(initial.v),Arg::region(p),Arg::region(v),Arg::region(cfg)},
                {(n+127)/128,1,1});
        check(same(ref.p,p) && same(ref.v,v),std::format("4.5 PTX vs all pairs N={}",n));
    }
    std::printf("[4.5] PTX oracle, CUDA %s\n",kernel ? "live" : "unavailable");
    if (!kernel) return;
    constexpr size_t n = 17;
    struct Frame { std::array<float,3*n> p,v; };
    auto bridge = require(GpuRtBridge<Frame>::create(Frame{}));
    auto device = require(CudaBuffer<float>::from(cfg));
    World world(n);
    for (U frame=1;frame<=6;++frame) {
        auto p = require(CudaBuffer<float>::from(world.p));
        auto v = require(CudaBuffer<float>::from(world.v));
        require(bridge.step([&](cu::CUstream stream,cu::CUdeviceptr out) {
            return kernel->launch({{1,1,1},c.block_dim},{CudaArg::u64(n),CudaArg::buffer(p),CudaArg::buffer(v),
                CudaArg::ptr(out,sizeof(Frame::p)),CudaArg::ptr(out+offsetof(Frame,v),sizeof(Frame::v)),CudaArg::buffer(device)},stream);
        }));
        step(world);
        check(bridge.published()==frame && bridge.acquire_latest() && same(bridge.read_slot().p,world.p) &&
              same(bridge.read_slot().v,world.v) && !bridge.acquire_latest(),"4.5 GPU triple-buffer frame");
    }
}

void pool(const fs::path& dir) {
    // For T = min(threads,count), sum over [begin,end) of end-begin+extra
    // is count+T*extra modulo 2^64. V and B are never indexed by this worker.
    constexpr U widths[]{1,2,4,8,2,1}, counts[]{0,1,3,7,64,1000};
    const auto src = phase44::unit("parallel",R"(%s:u64 = cap.parallel_for(part, 1000, 8, V, B, 17)
  wave.return(%s))",phase44::worker);
    const s1::Entry e(parse(src));
    const auto loaded = require(ExecutableUnit::load(e.code,e.cert,generic_abi,32));
    {
        abi::KernelCtxExt storage{};
        auto& ctx = storage.base;
        ctx.rodata = &abi::kRodata;
        ctx.watchdog_flag = &kWatchdogZeroFlag;
        CapPolicy policy;
        CapContext cap;
        cap.policy = &policy;
        cap.effective_caps = policy.allowed_caps = kCapParallel;
        cap.ctx = &ctx;
        ctx.cap_ctx = &cap;
        alignas(64) uint8_t in[64]{},out[64]{};
        cap.region_count = ctx.region_count = 2;
        cap.regions[0] = ctx.region_bounds[0] = {uintptr_t(in),64,false};
        cap.regions[1] = ctx.region_bounds[1] = {uintptr_t(out),64,true};
        for (const auto& w : loaded.parallel_workers())
            cap.parallel.push_back({uintptr_t(loaded.address())+loaded.fn_spans().at(w.span).offset,w.in_bytes,w.out_bytes});
        cap_detail::ActiveScope active(&ctx,&cap);
        const auto dispatch = [&](U n,U t,U extra) {
            ctx.cap_args[0] = 0;
            ctx.cap_args[1] = n;
            ctx.cap_args[2] = t;
            ctx.cap_args[3] = uintptr_t(in);
            storage.cap_args_ext[0] = uintptr_t(out);
            storage.cap_args_ext[1] = extra;
            return cap_detail::dispatch(kOpParallelFor,&ctx);
        };
        U peak = 0, jobs = 0;
        for (U i=0;i<252;++i) {
            const U t = widths[i%6], n = counts[(i+i/6)%6], extra = UINT64_MAX-17-i;
            check(dispatch(n,t,extra)==n+std::min(n,t)*extra && cap.telemetry.last_error.empty(),
                  std::format("4.5 pool dispatch {} N={} T={}",i,n,t));
            if (n) {
                ++jobs;
                peak = std::max(peak,std::min(n,t)-1);
            }
            check(!jobs ? !cap.parallel_pool : cap.parallel_pool && cap.parallel_pool->spawned()==peak &&
                  cap.parallel_pool->threads()==peak && cap.parallel_pool->dispatches()==jobs,"4.5 persistent worker reuse");
        }
        const auto begin = std::chrono::steady_clock::now();
        for (int i=0;i<200;++i) check(dispatch(4096,4,1)==4100,"4.5 warm pool");
        const auto elapsed = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin);
        std::printf("[4.5] 200 warm parallel dispatches %.2f us/call\n",elapsed.count()/200);
        policy.max_io_ops = cap.telemetry.io_ops;
        check(dispatch(8,8,1)==kCapFailure && cap.telemetry.last_error=="cap.quota_exceeded" &&
              cap.parallel_pool->spawned()==7 && cap.parallel_pool->dispatches()==jobs+200,"4.5 quota before pool teardown");
    }
    phase44::Probe p;
    p.eq("cap.parallel_for(part, 1000, 8, V, B, 17)","1136");
    p.eq("cap.stdio_write(V, 1)","1");
    p.eq("cap.sleep_ns(350000000)","0");
    p.add("wave.for %frame = 0 to 10 step 1 iter(%fail = "+p.result+") -> (%done) {");
    p.add("  proof.terminates(steps = 10)");
    p.add("  proof.affine_bounds(%frame < 10)");
    p.result = "%fail";
    for (size_t i=0;i<24;++i) {
        // Rotate by two so the eight-worker slot has enough work.
        const U n = counts[(i+2)%6], t = widths[i%6];
        p.add(std::format("  %w{}:u64 = cap.parallel_for(part, {}, {}, V, B, %none)",i,n,t));
        p.add(std::format("  %d{0}:u64 = bit.xor(%w{0}, {1})",i,n-std::min(n,t)));
        p.add(std::format("  %bad{0}:u64 = bit.or({1}, %d{0})",i,p.result));
        p.result = "%bad"+std::to_string(i);
    }
    p.add("  wave.yield("+p.result+")\n  }");
    p.add("%correct:bool = cmp.eq(%done, 0)");
    p.add("%err:u64 = select.scalar(%correct, 0, 6)");
    p.result = "%err";
    p.eq("cap.stdio_write(V, 1)","1");
    p.eq("cap.sleep_ns(350000000)","0");
    put(dir/"pool45.jots",phase44::unit("parallel,stdio,clock",p.body(),phase44::worker));
    for (const auto& exe : phase44::images(dir,"pool45.jots","pool45")) {
        phase445::descriptor_count(exe,true);
        // Limit only the read-only policy data. Exhaust it with the workers
        // alive, including the final two marker calls, and require clean exit.
        namespace rt = aot::exe;
        auto bytes = file25(exe);
        const uint32_t caps = kCapParallel|kCapClock|kCapStdio;
        const rt::ExeConst cfg{rt::allowed_ops(caps)|rt::allowed_ext_ops(caps),caps,rt::kMaxIoOps,rt::kMaxIoBytes};
        const auto offset = bytes.find(reinterpret_cast<const char*>(&cfg),0,sizeof(cfg));
        check(offset!=bytes.npos,"4.5 pool quota record");
        const U quota = 10;
        std::memcpy(bytes.data()+offset+offsetof(rt::ExeConst,max_io_ops),&quota,sizeof(quota));
        put(exe,bytes);
        s1::run(exe,{},DWORD(p.index),"A");
    }
}

void app(const fs::path& dir) {
    std::string digest;
    for (const auto& exe : phase44::images(dir,"examples/app_realtime_physics_sim.jots","sim45")) {
        for (const std::string t : {"1","2","4","8"}) {
            const auto [rc,out] = s1::child(exe,{"257","12",t});
            const auto at = out.find("digest=0x");
            check(!rc && out.starts_with("frames=12\nbodies=257\nactive=257\nthreads="+t+
                  "\nspawned=32\ndespawned=32\necs=ok\ncontacts=") && out.contains("\nus/frame=") && at!=out.npos,out);
            const auto value = out.substr(at+9);
            check(value.size()>1 && value.size()<=17 && value.back()=='\n' &&
                  value.find_first_not_of("0123456789abcdef")==value.size()-1,out);
            if (digest.empty()) digest = value;
            check(value==digest,"4.5 thread-independent simulation "+out);
        }
        for (const std::string arg : {"--help","abc","-1","0"}) {
            const std::wstring cmd = L"sim45 "+std::wstring(arg.begin(),arg.end());
            const auto [rc,out] = review_cli_json(dir,cmd,exe);
            const auto [status,err] = review_cli_json(dir,cmd,exe,true);
            check(rc==1 && status==1 && out.empty() && err.starts_with("usage: app_realtime_physics_sim "),
                  exe.filename().string()+" usage "+arg+" "+out+err);
        }
    }
    std::printf("[4.5] simulation digest=0x%s",digest.c_str());
}

void expansion_limit(const Review& expect) {
    auto src = phase43::scalar("u64","u64","call.direct(inc, x, 1)",R"(@fn inc(x:u64, k:u64) -> u64 {
  proof.stack_bound(64)
  %v:u64 = iadd(x, k)
  wave.return(%v)
}
)");
    // One operation replaces the call, but the literal also needs a const.
    auto ir = parse(src);
    const auto* wave = ir.find("wave");
    const auto before = inl::count_stmts(wave->body);
    std::string padding;
    for (size_t i=before;i<512;++i) padding += std::format("%pad{}:u64 = iadd(x, {})\n  ",i,i);
    ir = parse(change(src,"%r:u64 =",padding+"%r:u64 ="));
    check(inl::count_stmts(ir.find("wave")->body)==512 && verify_ir(ir).ok,"4.5 512 statement caller");
    const auto result = inline_module_calls(ir);
    expect(!result || inl::count_stmts(result->ir.find("wave")->body)<=512,
           "Stage 0 inline expansion must include materialized literals in the 512 statement limit");
}

} // namespace phase45

void test_phase_4_5(const fs::path& dir) {
    using namespace phase45;
    for (const auto* path : {cpu_file,"examples/app_realtime_physics_sim.jots"})
        fs::copy_file(phase42::root/path,dir/path,fs::copy_options::overwrite_existing);
    // S3 builds both formats with jotc2 and jotc3. Suite 46 measures the
    // FFT and compiler peak RSS against the same 768/1800 KiB budgets.
    const auto native = file25(dir/s3::compiler), cross = file25(dir/"other");
    check(native==file25(dir/s4::third) && cross==file25(dir/"repeat"),"4.5 dual-target fixed point");
    std::printf("[4.5] PE %s ELF %s\n",s3::digest(s3::windows ? native : cross).c_str(),
                s3::digest(s3::windows ? cross : native).c_str());
    focus(dir);
    inlining(dir);
    vector_args(dir);
    ecs(dir);
    spatial(dir);
    pool(dir);
    cpu(dir);
    gpu();
    app(dir);
}

void review_phase_4_5(const fs::path& dir,const phase445::Review& expect) {
    phase45::expansion_limit(expect);
    phase45::inlining(dir,&expect);
    phase45::vector_args(dir,&expect);
    phase45::spatial(dir,&expect);
}

// 48. Phase 4.6. Keep deterministic compiler/runtime checks in the suite and
// measure the end-to-end CLI budgets separately under --review.
namespace phase46 {
using phase43::cli;
using phase445::Review;
using s1::put;
using s4::change;
using s4::U;

void solver(const Review& expect) {
    bv::BvSolver s;
    const auto a = s.var("a",8), b = s.var("b",8), c = s.var("c",8), d = s.var("d",8);
    const auto one = s.constant(1,8), two = s.constant(2,8);
    // A transitive dependency in reverse order plus an independent component.
    s.assume(s.eq(d,one));
    s.assume(s.eq(c,two));
    s.assume(s.eq(b,c));
    s.assume(s.eq(a,b));
    expect(s.prove(s.eq(a,two)).proven,"4.6 COI transitive equality");
    const auto no = s.prove(s.eq(a,one));
    expect(no.refuted && !no.proven && std::ranges::find(no.counterexample,std::pair{std::string("d"),U(1)})!=no.counterexample.end(),
           "4.6 full model satisfies the independent component");
    s.assume(s.eq(d,two));
    expect(s.prove(s.eq(a,one)).proven,"4.6 inconsistent independent component needs full assumptions");
    s.clear_assumptions();
    expect(s.prove(s.eq(a,two)).refuted,"4.6 assumptions cleared on a reused solver");
}

void context(const Review& expect) {
    for (int op : {0x69,0x6b,0x63}) {
        hv::XInst x;
        x.op = uint8_t(op);
        x.opsize = 64;
        x.has_modrm = true;
        x.reg = 9;
        x.rm = 1;
        hv::s2::CtxState state;
        state.must = state.may = 1u<<9;
        hv::s2::ctx_step(x,state);
        expect(!state.must && !state.may,std::format("4.6 {:02x} replaces old destination",op).c_str());
        state.must = state.may = 2;
        hv::s2::ctx_step(x,state);
        expect(state.must==2 && state.may==(op==0x63 ? 2 : 514),
               std::format("4.6 {:02x} source tracking",op).c_str());
    }
}

// Distinct callees make interchanging the default and case observable. Both
// are retained because they use capabilities. The counted loop in unit()
// precedes these calls and the entry has an active local buffer.
const std::string helpers = R"(@fn argc46(x:u64) -> u64 {
  proof.stack_bound(512)
  %n:u64 = cap.args_count()
  %r:u64 = iadd(%n, x)
  wave.return(%r)
}
@fn twice46(x:u64) -> u64 {
  proof.stack_bound(512)
  %n:u64 = cap.args_count()
  %r:u64 = iadd(%n, %n)
  wave.return(%r)
}
)";

std::string dispatch() {
    return phase44::unit("args,stdio",R"(%buf:local_mut<u8, 8> = local.buf<u8, 8>()
  %n:u64 = cap.args_count()
  %empty:bool = cmp.eq(%n, 0)
  wave.if (%empty) {
    %x:u64 = call.direct(argc46, %z)
    %a:u8 = const.u8(65)
    store.scalar(%buf, 0, %a)
    %w:u64 = cap.stdio_write(%buf, 1)
  }
  wave.switch (%n) -> (%result:u64) {
    wave.case 1 {
      %a1:u64 = call.direct(argc46, 6)
      wave.yield(%a1)
    }
    wave.default {
      %a2:u64 = call.direct(twice46, %z)
      wave.yield(%a2)
    }
  }
  wave.return(%result))",helpers);
}

void patterns(const fs::path& dir) {
    put(dir/"dispatch46.jots",change(dispatch(),"cap.stdio_write(%buf, 1)","cap.stdio_write(V, 1)"));
    for (const auto& exe : phase44::images(dir,"dispatch46.jots","dispatch46")) {
        s1::run(exe,{},0,"A");
        s1::run(exe,{"one"},7);
        s1::run(exe,{"one","two"},4);
    }
    // No iter variables. The first loop exits on the initial test, the
    // second changes its condition through memory and runs exactly once.
    const auto loops = phase44::unit("none",R"(wave.while {
    proof.terminates(max_steps = 7)
    %stop:bool = cmp.ne(%z, 0)
    wave.cond(%stop)
    store.scalar(M, 0, %none)
  }
  wave.while {
    proof.terminates(max_steps = 3)
    %prior:u64 = load.scalar<u64>(M, 0)
    %go:bool = cmp.eq(%prior, 0)
    wave.cond(%go)
    %one:u64 = const.u64(1)
    store.scalar(M, 0, %one)
  }
  %value:u64 = load.scalar<u64>(M, 0)
  wave.return(%value))");
    const s1::Entry entry(parse(loops));
    check(hv::build_model(entry.ir).n_while==2 && std::ranges::any_of(entry.report.tier3.proofs,[](const auto& proof) {
        return proof.contains("hardware step-budget loops == proof.terminates(max_steps)");
    }),"4.6 zero-carried while step budgets");
    put(dir/"loops46.jots",loops);
    for (const auto& exe : phase44::images(dir,"loops46.jots","loops46")) s1::run(exe,{},1);

    const auto rows = phase43::rows(phase43::copy_fields,change(phase43::layout43,"size=64","size=48"));
    const s1::Entry nested(parse(rows));
    hv::UnitModel model;
    std::vector<hv::XInst> listing;
    TierReport tier;
    check(hv::preconditions(nested.ir,nested.code,nested.cert,tier,model,listing),"4.6 nested row model");
    hv::p22::RegionBuf r;
    r.elem = "Row";
    r.es = 48;
    hv::p22::Rng rng{12345};
    hv::p22::fill_region(model,r,16,0,rng);
    const Image25 values(r.bytes);
    // The differential corpus includes signed zero, so check coverage over
    // all rows instead of requiring every generated value to be nonzero.
    std::array<bool,6> seen{};
    for (size_t i=0;i<16;++i) for (size_t k=0;k<6;++k)
        seen[k] |= values.u64(i*48+k*8)!=0;
    check(seen==std::array{false,true,false,true,true,true},"4.6 nested leaves and padding");
    phase43::both<U (*)(U,double*)>(dir,rows,[](auto a,auto b) {
        for (auto f : {a,b}) {
            std::array<double,12> v{1,2,3,4,5,6,7,8,9,10,11,12};
            check(f(2,v.data())==2 && v==std::array<double,12>{1,6,3,6,6,6,7,12,9,12,12,12},
                  "4.6 48-byte nested struct stride");
        }
    });
    const auto pixels = phase43::program("V:region_mut<u8,196608>","V","V=>rcx",R"(%v:u8 = const.u8(37)
  wave.for %i = 0 to 196608 step 1 {
    proof.terminates(steps = 196608)
    proof.affine_bounds(%i < 196608)
    store.scalar(V, %i, %v)
  }
  %last:u8 = load.scalar<u8>(V, 196607)
  %n:u64 = cast.zext<u64>(%last)
  wave.return(%n))","req proof.align(V, 1)\n  ensures writes(V)");
    const s1::Entry framebuffer(parse(pixels));
    check(framebuffer.report.tier1.pass,"4.6 literal 512 x 384 framebuffer");
}

void stack(const fs::path& dir,const Review& expect) {
    const auto src = change(change(dispatch(),"max_stack_bytes=4096","max_stack_bytes=16384"),
                            "proof.stack_bound(512)","proof.stack_bound(16384)");
    for (bool stage1 : {false,true}) {
        const auto test = [&](const std::string& source,bool ok,const char* why) {
            expect(phase43::accepted(dir,source,stage1,"stack46.jots")==ok,
                   std::format("4.6 Stage {} {}",int(stage1),why).c_str());
        };
        test(src,true,"16 KiB bounds");
        test(change(src,"stack_bound(16384)","stack_bound(16385)"),false,"helper over 16 KiB");
        test(change(src,"stack_bound(16384)","stack_bound(1)"),false,"undersized non-leaf helper");
        test(change(src,"max_stack_bytes=16384","max_stack_bytes=16385"),false,"graph over 16 KiB");
        test(change(src,"max_stack_bytes=16384","max_stack_bytes=1"),false,"undersized call graph");
    }
}

void diagnostics(const fs::path& dir,const Review& expect) {
    const auto src = "@import \"lib/strconv.jots\"\n"+change(dispatch(),"proof.stack_bound(512)","proof.stack_bound(16385)");
    put(dir/"scope46.jots",src);
    const auto exe = phase42::root/"bin"/(s3::windows ? "jot.exe" : "jot");
    const auto [rc,err] = review_cli_json(dir,L"jot.exe verify scope46.jots --no-cache",exe,true);
    expect(rc && (err.contains("scope46.jots:4:") || err.contains("scope46.jots:5:")) &&
           err.contains("stack_bound") && !err.contains("strconv.jots:2:"),("4.6 helper diagnostic "+err).c_str());

    // A2: the entry calls score_packet, which calls mix_u64. Only the
    // latter is in the transitive closure of a request for the leaf.
    const auto file = "examples/modular_hash_pipeline.jots";
    fs::copy_file(phase42::root/file,dir/file,fs::copy_options::overwrite_existing);
    const auto [status,json] = cli(dir,"verify "+std::string(file)+" --only mix_u64 --no-cache --json");
    expect(!status && json.contains(R"("matched_span":"mix_u64")") && json.contains(R"("verdict":"VERIFIED")") &&
           json.contains(R"("skipped_fns":1,)"),"4.6 --only mix_u64 should skip its caller score_packet");
}

// Each child starts with an empty process-local key cache. Give it a private
// state directory so no test reads or changes the user's cache key.
void cache(const fs::path& dir) {
    const auto path = dir/"cache46";
    put(dir/"cache46.jots",s1::program("stdio","%n:u64 = cap.stdio_write(Out, 1)\n  wave.return(%n)"));
    const auto verify = [&](const char* state,bool hit,bool damaged) {
        fs::create_directories(dir/state);
        const phase44::Environment home(s3::windows ? "LOCALAPPDATA" : "XDG_STATE_HOME",(dir/state).string().c_str());
        const auto [rc,json] = cli(dir,"verify cache46.jots --cache-dir cache46 --json");
        check(!rc && ProjectionJson{json}.valid() && json.contains(R"("hybrid_verify":{"schema":"JOT-HYBRID/8 )") &&
              json.contains(R"("verdict":"VERIFIED"},"cache":{"enabled":true,)") &&
              json.contains(hit ? R"("hit":true)" : R"("hit":false,"key":)") &&
              (hit || json.contains(R"("stored":true)")) &&
              json.contains(damaged ? R"("corrupt_evicted":true)" : R"("corrupt_evicted":false)"),
              "4.6 cache "+std::string(state)+" "+json.substr(json.size()>450 ? json.size()-450 : 0));
    };
    verify("user46a",false,false);
    verify("user46a",true,false);
    fs::path blob;
    for (const auto& f : fs::directory_iterator(path)) if (f.path().extension()==".jcert") {
        check(blob.empty(),"4.6 one cached unit");
        blob = f.path();
    }
    check(!blob.empty() && fs::file_size(blob)>32,"4.6 cache entry");
    flip_file_byte(blob);
    verify("user46a",false,true);
    verify("user46a",true,false);
    fs::resize_file(blob,fs::file_size(blob)-32);
    // Size mismatches are pruned on index load, before get() counts evictions.
    verify("user46a",false,false);
    verify("user46a",true,false);
    verify("user46b",false,true);
    verify("user46b",true,false);
}

// Verify the loader-visible program headers. A section name alone does not
// establish that .dynamic is covered by PT_GNU_RELRO.
void elf(const Image25& b,bool exe,bool arm) {
    check(b.u32(0)==0x464c457f && b.u16(16)==3 && b.u16(18)==(arm ? 183 : 62) &&
          b.u16(54)==56,"4.6 ELF64 ET_DYN and ISA");
    U dyn = 0, relro = 0, base = UINT64_MAX;
    for (size_t i=0;i<b.u16(56);++i) {
        const auto h = b.u64(32)+56*i;
        const auto type = b.u32(h);
        check(type!=3,"4.6 ELF without interpreter");
        if (type==1) base = std::min(base,b.u64(h+16)-b.u64(h+8));
        if (type==2) { check(!dyn,"4.6 unique PT_DYNAMIC"); dyn = h; }
        if (type==0x6474e552) relro = h;
    }
    check(base==0 && dyn && b.u64(dyn+32)%16==0,std::format("4.6 load bias {} dynamic {} exe {} ARM {}",base,dyn,exe,arm));
    if (exe) {
        s1::pie_dynamic(b,dyn,b.bytes.size());
        for (size_t i=0;i<b.u16(60);++i) {
            const auto type = b.u32(b.u64(40)+i*b.u16(58)+4);
            check(type!=4 && type!=9 && type!=19,"4.6 no RELA, REL or RELR sections");
        }
        return;
    }
    check(relro && b.u32(relro+4)==4 && b.u64(relro+16)<=b.u64(dyn+16) &&
          b.u64(relro+16)+b.u64(relro+40)>=b.u64(dyn+16)+b.u64(dyn+40),"4.6 RELRO covers dynamic table");
    bool now = false, now1 = false, end = false;
    for (U i=0;i<b.u64(dyn+32);i+=16) {
        const auto off = b.u64(dyn+8)+i, tag = b.u64(off), val = b.u64(off+8);
        if (!tag) { end = true; break; }
        if (tag==30) now = (val&8)!=0;
        if (tag==0x6ffffffb) now1 = (val&1)!=0;
    }
    check(now && now1 && end,"4.6 DF_BIND_NOW, DF_1_NOW and DT_NULL");
}

void pe(const Image25& b,bool exe) {
    const size_t h = b.u32(60), opt = h+24;
    check(b.u32(h)==0x4550 && b.u16(opt)==0x20b && b.u16(opt+70)==0x560,"4.6 PE32+ DLL characteristics");
    if (!exe) {
        check(b.u64(opt+80)>=0x10000,"4.6 DLL stack commit");
        return;
    }
    const size_t iat = b.u32(opt+112+12*8), bytes = b.u32(opt+116+12*8);
    bool ro = false, data = false;
    for (size_t i=0;i<b.u16(h+6);++i) {
        const auto section = opt+b.u16(h+20)+40*i;
        if (b.name(section)==".data") data = b.u32(section+8)>0 && !b.u32(section+16);
        if (b.name(section)==".rdata") {
            const size_t va = b.u32(section+12);
            ro = (b.u32(section+36)&0xe0000000u)==0x40000000 && bytes>=16 && iat>=va &&
                 iat+bytes<=va+b.u32(section+8) && iat+bytes<=va+b.u32(section+16);
        }
    }
    check(ro && data,"4.6 IAT in read-only .rdata and zero raw bytes in .data");
}

void formats(const fs::path& dir) {
    put(dir/"formats46.jots",phase41::module(1));
    for (const std::string fmt : {"elf-exe","elf-so","pe-exe","dll"}) {
        for (int stage : {0,1,2}) {
            const bool arm = stage==2;
            if (arm && !fmt.starts_with("elf")) continue;
            std::string bytes;
            if (stage==1) bytes = s3::build(dir,"formats46.jots","formats46.bin",fmt);
            else {
                const auto [rc,out] = cli(dir,"build formats46.jots --no-cache --format "+fmt+
                                          (arm ? " --arch arm64" : "")+" -o formats46.bin");
                check(!rc && out.contains("VERIFIED"),"4.6 "+fmt+" "+out);
                bytes = file25(dir/"formats46.bin");
            }
            const Image25 image(View{reinterpret_cast<const uint8_t*>(bytes.data()),bytes.size()});
            if (fmt.starts_with("elf")) elf(image,fmt=="elf-exe",arm);
            else pe(image,fmt=="pe-exe");
        }
    }
}

void policy(const fs::path& dir) {
    const phase44::Environment listed("JOT_QA46","yes"), other("JOT_NO46","hidden");
    const auto root = dir/"root46";
    fs::create_directory(root);
    phase44::Probe p;
    p.eq("cap.args_copy(0, V, 64)","8");
    p.eq("cap.env_get(V, 8, B, 64)","3");
    p.eq("cap.args_copy(1, V, 64)","6");
    p.eq("cap.fs_write_exec(V, 6, B, 3)","3");
    p.eq("cap.fs_read(V, 6, B, 64)","3");
    p.add("%ip:u64 = const.u64(2130706433)");
    p.add("%s:u64 = cap.net_udp_bind(%ip, 0)");
    p.eq("cap.net_close(%s)","0");
    p.eq("cap.parallel_for(part, 8, 4, V, B, 1)","10");
    const std::string grants = "args,env,fs_write,fs_read,parallel,net";
    const auto source = [&](const phase44::Probe& probe) {
        put(dir/"policy46.jots",phase44::unit(grants,probe.body(),phase44::worker));
    };
    source(p);
    const auto [rc,out] = cli(dir,"run policy46.jots --no-cache --json --sandbox root46 --allow "+grants+
                              " --arg JOT_QA46 --arg out46x --env-pass JOT_QA46 --max-parallel-threads 2");
    const auto written = [&] {
        const auto file = root/"out46x";
        check(file25(file)=="yes" && !fs::exists(dir/"out46x"),"4.6 sandboxed executable write");
#ifndef _WIN32
        check((fs::status(file).permissions()&fs::perms::all)==fs::perms(0755),"4.6 fs_write_exec 0755");
#endif
        fs::remove(file);
    };
    check(!rc && out.contains(R"("result":"0")"),"4.6 supervised policy "+out);
    written();
    p.eq("cap.args_copy(2, V, 64)","8");
    p.eq("cap.env_get(V, 8, B, 64)","%none");
    source(p);
    for (const auto* fmt : {s3::native,s3::cross}) {
        const auto [status,log] = cli(dir,"build policy46.jots --no-cache --format "+std::string(fmt)+
            " -o policy46.exe --sandbox root46 --net-loopback-only --env-allow JOT_OTHER,JOT_QA46 --max-parallel-threads 2");
        check(!status && log.contains("JOT-HYBRID/8 VERIFIED"),"4.6 embedded policy "+log);
        if (std::string_view(fmt)==s3::native) {
            s1::run(dir/"policy46.exe",{"JOT_QA46","out46x","JOT_NO46"},0);
            written();
        }
    }
}

void handles(const fs::path& dir) {
    phase44::Probe p;
    p.eq("cap.args_copy(0, V, 64)","7");
    for (const std::string create : {"cap.fs_open(V, 7, 1)","cap.arena_create(1, 64)"}) {
        const std::string close = create.contains("fs_open") ? "cap.fs_close" : "cap.arena_free";
        p.eq(create,"65537");
        p.eq(close+"(65537)","0");
        p.eq(create,"131073");
        p.eq(close+"(65537)","%none");
        p.eq(close+"(131073)","0");
    }
    put(dir/"input46","test");
    const std::string grants = "fs_read,args,alloc";
    put(dir/"probe44.jots",phase44::unit(grants,p.body()));
    phase44::supervised(dir,grants,"--arg input46",6);
    for (const auto& exe : phase44::images(dir,"probe44.jots","handles46")) s1::run(exe,{"input46"},0);
    const auto page = CapResources::page_bytes();
    check(cap_detail::kArenaMaxBytes==U(1)<<32 && CapResources::round_to_pages(1)==page &&
          CapResources::round_to_pages(page)==page && CapResources::round_to_pages(page+1)==2*page,
          "4.6 arena reservation limit and committed page boundaries");
}

void accounting(const Review& expect) {
    CapPolicy policy;
    CapContext c;
    c.policy = &policy;
    const U page = CapResources::page_bytes();
    policy.max_alloc_bytes = page;
    const auto arena = cap_detail::dispatch44(c,kOpArenaCreate,{1,page+1});
    expect(arena!=kCapFailure && c.res && c.res->alloc_bytes==page &&
           c.res->arenas[0].reserved==4*page,"4.6 one committed page and two arena guards");
    expect(cap_detail::dispatch44(c,kOpArenaCreate,{1,1})==kCapFailure && c.telemetry.last_error=="cap.quota_exceeded",
           "4.6 allocation quota uses whole pages");
    expect(cap_detail::dispatch44(c,kOpArenaFree,{arena})==0 && c.res && !c.res->alloc_bytes,
           "4.6 free returns the page charge");
    expect(cap_detail::dispatch44(c,kOpArenaCreate,{1,(U(1)<<32)+1})==kCapFailure && c.telemetry.last_error=="cap.alloc_args",
           "4.6 arena reservation over 4 GiB");

    alignas(64) std::array<uint8_t,64> data{};
    const U base = uintptr_t(data.data());
    c.region_count = 1;
    c.regions[0] = {base,data.size(),true};
    policy.max_io_bytes = 32;
    auto& f = policy.ffi_table[1];
    f.fn = [](U,U n,U,U m) -> U { return n+m; };
    f.args[0] = {FfiArgKind::ReadBuf,1,8};
    f.args[2] = {FfiArgKind::WriteBuf,3,8};
    const auto call = [&](U off) { return cap_detail::dispatch44(c,kOpFfiCall,{1,base,16,base+off,16}); };
    expect(call(8)==kCapFailure && c.telemetry.last_error=="cap.ffi_alias","4.6 overlapping FFI buffers");
    expect(call(17)==kCapFailure && c.telemetry.last_error=="cap.ffi_align","4.6 FFI element alignment");
    expect(!c.telemetry.io_bytes && call(16)==32 && c.telemetry.io_bytes==32,"4.6 adjacent FFI buffers at exact quota");
    expect(call(16)==kCapFailure && c.telemetry.last_error=="cap.quota_exceeded" && c.telemetry.io_bytes==32,
           "4.6 FFI quota exhausted");
    abi::KernelCtx ctx{};
    ctx.cap_ctx = &c;
    c.ctx = &ctx;
    ctx.region_count = c.region_count;
    ctx.region_bounds[0] = c.regions[0];
    c.effective_caps = kCapArgs;
    const cap_detail::ActiveScope active(&ctx,&c);
    {
        const cap_detail::FfiScope callback;
        const cap_detail::ActiveScope nested(&ctx,&c);
        expect(cap_detail::dispatch(kOpArgsCount,&ctx)==kCapFailure && c.telemetry.last_error=="cap.reentrant",
               "4.6 nested scope during FFI");
    }
    expect(cap_detail::dispatch(kOpArgsCount,&ctx)==0,"4.6 gate restored after FFI");
}

void timing(const fs::path& dir,const Review& expect) {
    using Clock = std::chrono::steady_clock;
    for (const auto& [name,limit] : {std::pair{"app_tetris",15.0},{"app_3d_viewer",8.0},
                                    {"app_sci_navier_stokes_2d",5.0},{"app_sci_navier_stokes_2d --only ns_step",1.0}}) {
        const std::string label(name);
        const bool focus = label.contains(" --only");
        const auto file = "examples/"+label.substr(0,label.find(' '))+".jots";
        fs::copy_file(phase42::root/file,dir/file,fs::copy_options::overwrite_existing);
        const auto cmd = "verify "+file+" --no-cache --json"+(focus ? " --only ns_step" : "");
        const auto start = Clock::now();
        const auto [rc,out] = cli(dir,cmd);
        const double seconds = std::chrono::duration<double>(Clock::now()-start).count();
        std::printf("[4.6] %s %.3f s (limit %.1f s)\n",name,seconds,limit);
        const bool verified = !rc && ProjectionJson{out}.valid() && out.contains(R"("verdict":"VERIFIED")") &&
            out.contains(R"("tcb_x64":"VERIFIED")") && (focus ?
                out.contains(R"("matched_span":"ns_step_worker")") && out.contains(R"("hybrid":"SKIPPED")") :
                out.contains(R"("hybrid_verify":{"schema":"JOT-HYBRID/8 )") && out.contains(R"("cache":{"enabled":false)"));
        expect(verified,("4.6 verified "+label).c_str());
        expect(verified && seconds<=limit,("4.6 wall time "+label).c_str());
    }
}

void sockets(const fs::path& dir,const Review& expect) {
    phase44::Probe p;
    p.add("%ip:u64 = const.u64(2130706433)");
    p.add("%timeout:u64 = isub(%none, 1)");
    p.add("%listener:u64 = cap.net_tcp_listen(%ip, 0)");
    p.add("%port:u64 = cap.net_local_port(%listener)");
    p.add("%client:u64 = cap.net_tcp_connect(%ip, %port, 2000)");
    p.add("%peer:u64 = cap.net_tcp_accept(%listener, 2000)");
    p.eq("cap.net_recv(%peer, B, 64, 40)","%timeout");
    p.eq("cap.net_send(%client, V, 1)","1");
    p.eq("cap.net_recv(%peer, B, 64, 2000)","1");
    for (const std::string h : {"%client","%peer","%listener"}) p.eq("cap.net_close("+h+")","0");
    put(dir/"probe44.jots",phase44::unit("net",p.body()));
    const auto log = phase44::supervised(dir,"net","");
    expect(log.contains(R"("io_bytes":2,)"),"4.6 timeout and short receive charge only transferred bytes");
    for (const auto& exe : phase44::images(dir,"probe44.jots","tcp46","--net-loopback-only")) {
        const auto start = std::chrono::steady_clock::now();
        const auto [rc,out] = s1::child(exe,{});
        const auto ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        expect(!rc && out.empty() && ms>=30 && ms<3000,
               std::format("4.6 {} idle receive followed by short read ({:.1f} ms)",exe.filename().string(),ms).c_str());
    }
}

void cancellation(const Review& expect) {
    const s1::Entry e(parse(phase445::parallel("")));
    const auto loaded = require(ExecutableUnit::load(e.code,e.cert,generic_abi,32));
    CapPolicy policy;
    alignas(64) uint8_t in[64]{}, out[64]{};
    for (bool timed : {false,true}) {
        SupervisoryWatchdog wd({timed ? 2u : 0u,0});
        CapContext c;
        c.policy = &policy;
        c.watchdog = &wd;
        c.region_count = 2;
        c.regions[0] = {uintptr_t(in),64,false};
        c.regions[1] = {uintptr_t(out),64,true};
        for (const auto& w : loaded.parallel_workers())
            c.parallel.push_back({uintptr_t(loaded.address())+loaded.fn_spans().at(w.span).offset,w.in_bytes,w.out_bytes});
        if (!timed) wd.cancel();
        const auto limit = std::chrono::steady_clock::now()+std::chrono::seconds(3);
        while (!wd.tripped() && std::chrono::steady_clock::now()<limit) std::this_thread::yield();
        expect(wd.reason()==(timed ? WatchdogReason::DeadlineExceeded : WatchdogReason::ManualCancel) &&
               cap_detail::parallel_for(c,{0,8,4,uintptr_t(in),uintptr_t(out),1})==kCapFailure &&
               c.telemetry.last_error=="cap.watchdog_tripped" && !c.parallel_pool,
               timed ? "4.6 expired parallel deadline" : "4.6 cancelled parallel dispatch");
    }
}

void local_output(const fs::path& dir,const Review& expect) {
    const auto source = phase44::unit("stdio",R"(%buf:local_mut<u8, 8> = local.buf<u8, 8>()
  %a:u8 = const.u8(65)
  store.scalar(%buf, 0, %a)
  %w:u64 = cap.stdio_write(%buf, 1)
  wave.return(%w))");
    put(dir/"local46.jots",source);
    const auto [rc,out] = cli(dir,"run local46.jots --json --no-cache --allow stdio");
    expect(!rc && out.contains(R"("result":"1")") && out.contains(R"("stdout_text":"A")"),
           std::format("4.6 host cap.stdio_write(local.buf, 1) should print A (exit {}, buffer_bounds={})",
                       rc,out.contains("cap.buffer_bounds")).c_str());
    for (const auto& exe : phase44::images(dir,"local46.jots","local46")) {
        const auto [status,bytes] = s1::child(exe,{});
        expect(status==1 && bytes=="A",std::format("4.6 {} cap.stdio_write(local.buf, 1) returned {}, output {} B",
               exe.filename().string(),status,bytes.size()).c_str());
    }
}

void frames(const Review& expect) {
    // Use the encoder's normal prologue and an aligned direct call. Only the
    // per-frame bound (including the next return address) is tight here.
    const auto certify = [](uint32_t frame) {
        Graph22 graph;
        CodeBuffer b;
        Asm a(b);
        const auto callee = b.new_label();
        a.push_r64(x64::RBX);
        a.sub_rsp_imm(frame);
        a.call_rel32(callee);
        a.add_rsp_imm(frame);
        a.pop_r64(x64::RBX);
        a.ret();
        graph.spans.front().size = uint32_t(b.bytes.size());
        graph.spans.front().max_scratch = 4096;
        b.bytes.resize(64,0x90);
        b.bind(callee);
        b.finalize();
        std::copy(b.bytes.begin(),b.bytes.end(),graph.code.begin());
        graph.policy.max_stack_bytes = 16384;
        return graph.cert();
    };
    expect(certify(4080).verified,"4.6 calling frame 4080 B with stack headroom");
    const auto full = certify(4096);
    expect(!full.verified && reports(full,"abi.stack_bound_exceeded"),"4.6 calling frame 4096 B plus return address");
}

void budgets(const Review& expect) {
    // At the budget exit the result is 1. The source condition would still
    // hold, so its negation cannot justify a proof that 3 < result.
    const auto src = phase44::unit("none",R"(wave.while iter(%idx = %z) -> (%r) {
    proof.terminates(max_steps = 1)
    %go:bool = cmp.lt(%idx, 4)
    wave.cond(%go)
    %next:u64 = iadd(%idx, 1)
    wave.yield(%next)
  }
  %three:u64 = const.u64(3)
  proof.bounds(%three < %r)
  wave.return(%r))");
    const auto ir = parse(src);
    const auto code = require(compile_unit(ir)).code;
    const auto report = verify_hybrid(ir,code,recertify(ir,code));
    expect(!report.verified && reports(report.tier2,"tier2.p22_bounds"),"4.6 max_steps exit does not imply !cond");
    // A bounded increment can establish the lower bound of the partition.
    // An unrelated condition on the loop cannot supply that fact.
    const auto body = change(phase445::partition,"wave.cond(%go)","%work:bool = cmp.lt(begin, end)\n    wave.cond(%work)");
    const auto guarded = change(body,"store.scalar(Out, %c, %x)","wave.if (%go) {\n      store.scalar(Out, %c, %x)\n    }");
    expect(phase445::diagnostic(parse(phase445::parallel(guarded)),"parallel.race_write"),
           "4.6 worker increment needs a non-wrapping induction bound");
}
} // namespace phase46

void test_phase_4_6(const fs::path& dir) {
    phase46::patterns(dir);
    phase46::cache(dir);
    phase46::formats(dir);
    phase46::policy(dir);
    phase46::handles(dir);
}

void review_phase_4_6(const fs::path& dir,const phase445::Review& expect) {
    phase46::context(expect);
    phase46::solver(expect);
    phase46::stack(dir,expect);
    phase46::diagnostics(dir,expect);
    phase46::accounting(expect);
    phase46::frames(expect);
    phase46::budgets(expect);
    phase46::sockets(dir,expect);
    phase46::cancellation(expect);
    phase46::local_output(dir,expect);
    phase46::timing(dir,expect);
}

namespace phase47 {
using phase44::Probe;
using phase44::unit;
using phase43::cli;
using phase445::Review;
using s1::put;
using s4::change;
using s4::U;

const std::string tables = R"(@const bytes OLD = utf8("old47")
@const bytes NEW = utf8("new47")
@const bytes MSG = utf8("01234567")
@const bytes HOST = utf8("localhost")
@const bytes IP = utf8("127.0.0.1")
)";

std::string host(const fs::path& dir,const std::string& grants,const std::string& flags = {}) {
    const auto [rc,out] = cli(dir,"run qa47.jots --no-cache --json --sandbox . --allow "+grants+" "+flags);
    check((rc==0 || rc==6) && out.contains(R"("result":"0")"),"4.7 host "+out);
    return out;
}

void run(const fs::path& dir,const std::string& grants,const Probe& p,const std::string& decl = {},
         const std::string& output = {},const std::string& input = {}) {
    put(dir/"qa47.jots",unit(grants,p.body(),decl));
    put(dir/"key47",input);
    const auto log = host(dir,grants,"--stdin-file key47");
    check(log.contains("\"stdout_text\":\""+output+"\""),log);
    for (const auto& path : phase44::images(dir,"qa47.jots","qa47")) s1::run(path,{},0,output,input);
}

void kind(Probe& p,int k) {
    const auto word = "%err"+std::to_string(p.index);
    p.add(word+":u64 = cap.last_error()");
    p.eq("cap.last_error()",word);
    p.eq("bit.shr("+word+", 32)",std::to_string(k));
}

void runtime(const fs::path& dir) {
    static_assert(kCapTokenCount==13 && kCapRandom==2048 && kCapTty==4096 && kOpLastError==54);
    static_assert((kIoCapsMask & (kCapRandom|kCapTty))==(kCapRandom|kCapTty));
    constexpr CapOpInfo ops[] = {
        {39,"random_bytes",kCapRandom,"Wu"}, {40,"clock_wall_ns",kCapClock,""},
        {41,"fs_sync",kCapFsWrite,"u"}, {42,"fs_rename",kCapFsWrite,"RuRu"}, {43,"fs_truncate",kCapFsWrite,"uu"},
        {44,"stdio_write_at",kCapStdio,"ruu"}, {45,"fs_fd_read_at",kCapFsRead,"uwuu"},
        {46,"fs_fd_write_at",kCapFsWrite,"uruu"}, {47,"net_send_at",kCapNet,"uruu"},
        {48,"net_recv_at",kCapNet,"uwuuu"}, {49,"net_poll",kCapNet,"RuWu"}, {50,"net_resolve",kCapNet,"RuWu"},
        {51,"tty_mode",kCapTty,"u"}, {52,"tty_read_key",kCapTty,"u"}, {53,"tty_size",kCapTty,"P"},
        {54,"last_error",kIoCapsMask,""}
    };
    for (const auto& op : ops) {
        const auto* info = cap_op_info(op.id);
        check(info && info->name==op.name && info->bits==op.bits && info->sig==op.sig,
              std::format("4.7 operation {} ({})",op.id,op.name));
    }
    Probe p;
    p.eq("cap.random_bytes(B, 64)","64");
    p.add("%time:u64 = cap.clock_wall_ns()");
    p.add("%epoch:bool = cmp.gt(%time, 1000000000000000000)");
    p.eq("select.scalar(%epoch, 1, 0)","1");
    p.eq("cap.tty_mode(1)","0");
    p.eq("cap.tty_size(M)","0");
    p.eq("load.scalar<u64>(M, 0)","80");
    p.eq("load.scalar<u64>(M, 1)","24");
    p.eq("cap.tty_read_key(100)","90");
    p.eq("cap.tty_mode(0)","0");
    p.eq("cap.tty_read_key(100)","%none");
    run(dir,"random,clock,tty",p,{},{},"Z");

    p = {};
    p.add("%fd:u64 = cap.fs_open(OLD, 5, 14)");
    p.eq("cap.fs_fd_write_at(%fd, MSG, 4, 4)","4");
    p.eq("cap.fs_truncate(%fd, 2)","0");
    p.eq("cap.fs_seek(%fd, 0, 1)","2");
    p.eq("cap.fs_truncate(%fd, 4)","0");
    p.eq("cap.fs_sync(%fd)","0");
    p.eq("cap.fs_close(%fd)","0");
    p.eq("cap.fs_rename(OLD, 5, NEW, 5)","0");
    p.add("%rd:u64 = cap.fs_open(NEW, 5, 1)");
    p.eq("cap.fs_fd_read_at(%rd, B, 60, 4)","4");
    p.eq("cap.fs_close(%rd)","0");
    p.eq("cap.stdio_write_at(B, 60, 2)","2");
    p.eq("cap.stdio_write_at(MSG, 6, 2)","2");
    put(dir/"new47","replaced");
    run(dir,"stdio,fs_read,fs_write",p,tables,"4567");
    check(!fs::exists(dir/"old47") && file25(dir/"new47")==std::string("45\0\0",4),"4.7 atomic replacement and growth");

    p = {};
    p.eq("cap.net_resolve(HOST, 9, M, 4)","1");
    p.eq("load.scalar<u64>(M, 0)","2130706433");
    p.eq("cap.net_resolve(IP, 9, M, 1)","1");
    p.add("%ip:u64 = load.scalar<u64>(M, 0)");
    p.add("%l:u64 = cap.net_tcp_listen(%ip, 0)");
    p.add("%port:u64 = cap.net_local_port(%l)");
    p.add("%c:u64 = cap.net_tcp_connect(%ip, %port, 2000)");
    p.add("%s:u64 = cap.net_tcp_accept(%l, 2000)");
    p.eq("cap.net_send_at(%c, MSG, 6, 2)","2");
    p.add("%read:u64 = const.u64(1)");
    p.add("%write:u64 = const.u64(2)");
    p.add("store.scalar(M, 0, %s)");
    p.add("store.scalar(M, 1, %read)");
    p.add("store.scalar(M, 2, %c)");
    p.add("store.scalar(M, 3, %write)");
    // Wait for the payload before requesting both readiness bits.
    p.eq("cap.net_poll(M, 1, M, 2000)","1");
    p.add("store.scalar(M, 0, %s)");
    p.eq("cap.net_poll(M, 2, M, 2000)","2");
    p.eq("load.scalar<u64>(M, 0)","1");
    p.eq("load.scalar<u64>(M, 1)","2");
    p.eq("cap.net_recv_at(%s, B, 62, 2, 2000)","2");
    p.eq("cap.stdio_write_at(B, 62, 2)","2");
    p.eq("cap.net_close(%s)","0");
    p.eq("cap.net_close(%c)","0");
    p.eq("cap.net_close(%l)","0");
    p.add("store.scalar(M, 0, %s)");
    p.eq("cap.net_poll(M, 1, B, 0)","%none");
    run(dir,"net,stdio",p,tables,"67");
}

void gate(const fs::path& dir,const Review& expect) {
    CapPolicy policy;
    policy.allowed_caps = kKnownCapsMask;
    policy.fs_sandbox_root = dir;
    policy.capture_stdio = true;
    abi::KernelCtxExt ext{};
    auto& ctx = ext.base;
    CapContext cap;
    cap.policy = &policy;
    cap.effective_caps = policy.allowed_caps;
    cap.ctx = &ctx;
    ctx.cap_ctx = &cap;
    std::array<U,130> list{};
    std::array<U,65> events{};
    char data[64] = "old47";
    const U b = uintptr_t(data), l = uintptr_t(list.data()), e = uintptr_t(events.data());
    cap.region_count = ctx.region_count = 3;
    cap.regions[0] = ctx.region_bounds[0] = {b,sizeof(data),true};
    cap.regions[1] = ctx.region_bounds[1] = {l,sizeof(list),true};
    cap.regions[2] = ctx.region_bounds[2] = {e,sizeof(events),true};
    cap_detail::ActiveScope scope(&ctx,&cap);
    const auto call = [&](uint32_t op,U a=0,U x=0,U y=0,U z=0) {
        ctx.cap_args[0]=a; ctx.cap_args[1]=x; ctx.cap_args[2]=y; ctx.cap_args[3]=z;
        return cap_detail::dispatch(op,&ctx);
    };
    const auto error = [&](U ret,U k) {
        return ret==kCapFailure && (call(kOpLastError)>>32)==k;
    };
    for (uint32_t op=44;op<=48;++op) {
        const auto slice = [&](U off,U n) { return op==44 ? call(op,b,off,n) : call(op,0,b,off,n); };
        expect(op==44 ? slice(62,2)==2 : error(slice(62,2),6),"4.7 host exact slice reaches operation");
        expect(error(slice(63,2),4) && error(slice(UINT64_MAX,2),4) && error(slice(1,UINT64_MAX),4),
               std::format("4.7 host {} rejects +1 and wrap before handle lookup",cap_op_info(op)->name).c_str());
    }
    const auto fd = call(kOpFsOpen,b,5,14);
    policy.max_io_bytes = cap.telemetry.io_bytes+7;
    expect(fd!=kCapFailure && !call(kOpFsTruncate,fd,5) && !call(kOpFsTruncate,fd,2) && !call(kOpFsTruncate,fd,4)
        && cap.telemetry.io_bytes==policy.max_io_bytes && error(call(kOpFsTruncate,fd,5),3)
        && !call(kOpFsClose,fd) && fs::file_size(dir/"old47")==4,"4.7 truncate growth quota and atomic refusal");
    policy.max_io_bytes = UINT64_MAX;
    const auto resolve = [&](std::string_view name,U n) {
        std::memcpy(data,name.data(),name.size());
        return call(kOpNetResolve,b,name.size(),e,n);
    };
    expect(error(resolve("example.invalid",1),5) && error(resolve("192.0.2.1",1),5),"4.7 loopback-only resolver");
    policy.net_loopback_only = false;
    expect(resolve("192.0.2.1",65)==1 && events[0]==0xc0000201 && error(resolve("localhost",66),4)
        && error(resolve("localhost",U(1)<<61),4),"4.7 resolver host byte order and scaled OutIps bounds");
    const auto sock = call(kOpNetUdpBind,2130706433,0);
    for (size_t i=0;i<65;++i) { list[2*i]=sock; list[2*i+1]=1; }
    expect(sock!=kCapFailure && call(kOpNetPoll,l,64,e,0)==0 && error(call(kOpNetPoll,l,65,e,0),14)
        && error(call(kOpNetPoll,l,UINT64_MAX,e,0),4) && !call(kOpNetClose,sock),"4.7 poll 64/65 and scaled overflow");
    expect(error(call(kOpNetPoll,l,1,e,0),6),"4.7 closed socket in host net_poll must be BadHandle");
    cap.effective_caps = kCapClock;
    expect(error(call(kOpRandomBytes,b,1),1) && error(call(kOpTtyMode,0),1),"4.7 ungranted random and tty");
    cap.effective_caps = policy.allowed_caps;
    policy.max_io_ops = cap.telemetry.io_ops;
    expect(error(call(kOpRandomBytes,b,1),3),"4.7 cap.last_error can read QuotaExceeded after max_io_ops");
}

void quotas(const fs::path& dir) {
    namespace rt = aot::exe;
    static_assert(rt::kMaxIoOps==16777216);
    put(dir/"quota47.jots",unit("alloc","%h:u64 = cap.arena_create(1, 64)\n  wave.return(%z)"));
    for (const U ops : {U(0),U(17)}) {
        const auto n = std::to_string(ops);
        const auto flags = " --max-io-ops "+n+" --max-io-mb 2 --max-alloc-mb 3";
        const auto [rc,log] = cli(dir,"build quota47.jots --no-cache --format "+std::string(s3::native)+" -o q470.exe"+flags);
        check(!rc,log);
        const auto [code,out] = s1::child(dir/s3::compiler,{"quota47.jots","q471.exe",s3::native,"--max-io-ops",n,
                                                       "--max-io-mb","2","--max-alloc-mb","3"});
        check(!code,out);
        for (bool one : {false,true}) {
            const auto img = file25(dir/(one ? "q471.exe" : "q470.exe"));
            const rt::ExeConst cfg{rt::allowed_ops(kCapAlloc)|rt::allowed_ext_ops(kCapAlloc),kCapAlloc,ops ? ops : UINT64_MAX,2<<20};
            const auto pos = img.find(reinterpret_cast<const char*>(&cfg),0,sizeof(cfg));
            check(pos!=img.npos && Image25(View(reinterpret_cast<const uint8_t*>(img.data()),img.size())).u64(
                pos+(one ? rt::kStage1AllocRo : offsetof(rt::ExeConstExt,max_alloc_bytes)))==(3<<20),"4.7 standalone quota flags");
        }
    }
}


// Examine the actual hybrid verdict when a wrong program reaches lowering.
// Do not count a failed parse, or a mismatched certificate for unrelated bytes.
bool rejected(const std::string& src) {
    const auto ir = parse(src);
    if (!verify_ir(ir).ok) return true;
    const auto k = compile_unit(ir);
    if (!k) return true;
    const auto c = certify_unit(ir,k->code);
    return !c.verified || !verify_hybrid(ir,k->code,c).verified;
}

void refusals(const fs::path& dir,const Review& expect) {
    const auto deny = [&](const std::string& src,const std::string& why,bool ir=true) {
        if (ir) expect(!verify_ir(parse(src)).ok,("4.7 verify_ir "+why).c_str());
        expect(rejected(src),("4.7 Stage 0 "+why).c_str());
        expect(!phase43::accepted(dir,src,true,"reject47.jots"),("4.7 Stage 1 "+why).c_str());
    };
    for (const auto& [cap,expr] : std::array<std::pair<std::string,std::string>,4>{{
        {"random","random_bytes(B, 8)"},{"tty","tty_mode(0)"},{"clock","last_error()"},{"clock","clock_wall_ns()"}}}) {
        const auto src = unit(cap,"%a:u64 = cap."+expr+"\n  wave.return(%a)");
        for (const std::string proof : {"zero_alloc()","wcet_cycles(1000000)"}) {
            if (expr=="clock_wall_ns()" && proof=="zero_alloc()") continue;
            deny(change(src,"ensures writes","req proof."+proof+"\n  ensures writes"),expr+" under "+proof,false);
        }
    }
    const std::string buf = "@const bytes BUF = utf8(\"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\")\n";
    for (const auto& [grant,expr] : std::array<std::pair<std::string,std::string>,5>{{
        {"random","random_bytes(BUF, 1)"},{"fs_read","fs_fd_read_at(0, BUF, 1, 1)"},{"fs_read","fs_stat(BUF, 1, BUF)"},
        {"tty","tty_size(BUF)"},{"parallel","parallel_for(part, 1, 1, V, BUF, 1)"}}}) {
        const auto src = unit(grant,"%v:u64 = cap."+expr+"\n  wave.return(%v)",buf+(grant=="parallel" ? phase44::worker : ""));
        expect(phase445::diagnostic(parse(src),"ir.const_mutable"),("4.7 ir.const_mutable "+expr).c_str());
        deny(src,"immutable "+expr,false);
    }
    const auto helper = [](std::string type,std::string arg) {
        return unit("none","%x:u64 = call.direct(size, "+arg+")\n  wave.return(%x)",tables+
            "@fn size(A:"+type+") -> u64 {\n  proof.stack_bound(128)\n  %r:u64 = const.u64(3)\n  wave.return(%r)\n}\n");
    };
    deny(helper("region_mut<u8,8>","MSG"),"constant to mutable parameter");
    deny(helper("region<u8,9>","MSG"),"8-byte constant to 9-byte parameter");
    deny(helper("region<u8,65>","V"),"64-byte region to 65-byte parameter");
    deny(helper("region<u64,1>","V"),"region element type mismatch");
    const auto ro = helper("region_mut<u8,4>","V");
    deny(change(change(change(ro,"V:region_mut","V:region"),"store.scalar(V, %i, %ch)","%ro:u8 = load.scalar<u8>(V, %i)"),
                "writes(V, B, M)","writes(B, M)"),"read-only to mutable parameter");

    for (const std::string op : {"stdio_write_at","fs_fd_read_at","fs_fd_write_at","net_send_at","net_recv_at"}) {
        for (const std::string off : {"63","18446744073709551615"}) {
            const auto expr = "cap."+op+"("+(op.starts_with("stdio") ? "" : "0, ")+"B, "+off+", 2"+(op=="net_recv_at" ? ", 0)" : ")");
            const auto src = unit("stdio,fs_read,fs_write,net","%x:u64 = "+expr+"\n  wave.return(%x)");
            expect(rejected(src),("4.7 hybrid "+expr).c_str());
        }
    }
    for (const std::string expr : {"net_resolve(HOST, 9, M, 5)","net_poll(M, 3, B, 0)","net_poll(B, 4, M, 0)"}) {
        auto src = unit("net","%x:u64 = cap."+expr+"\n  wave.return(%x)",tables,expr.starts_with("net_poll(B") ? 3 : 4);
        expect(rejected(src),("4.7 scaled byte bounds "+expr).c_str());
    }
}

std::string guarded(const std::string& body,std::string type="u64") {
    return phase43::program("x:"+type+", V:region_mut<Row,1>","x, V","x=>rcx, V=>rdx",
        "%k:"+type+" = iadd(x, 0)\n  %v:u64 = const.u64(71)\n  "+R"(wave.for %init = 0 to 8 step 1 {
    proof.terminates(steps = 8)
    proof.affine_bounds(%init < 8)
    struct.store_elem(V, 0, data, %init, %v)
  }
  )"+body+"\n  wave.return(%v)",
        "req proof.align(V, 8)\n  ensures writes(V)",R"(@type struct Row {
  field data:array<u64,8> @offset(0)
  layout size=64 align=8
}
)");
}
const std::string store47 = "struct.store_elem(V, 0, data, %k, %v)";
const std::string branch = "%c:bool = cmp.lt(%k, 8)\n  wave.if (%c) {\n    "+store47+"\n  }";

void guards(const fs::path& dir,const Review& expect) {
    const auto scalar_form = [](const std::string& src) {
        auto scalar = change(src,"Row,1","u64,8");
        for (int i=0;i<2;++i) scalar = change(scalar,"struct.store_elem(V, 0, data, ","store.scalar(V, ");
        return scalar;
    };
    const auto good = [&](const std::string& body) {
        const auto src = guarded(body);
        expect(verify_ir(parse(src)).ok && !rejected(src),("4.7 inferred guard "+body).c_str());
        expect(phase43::accepted(dir,src,true),("4.7 Stage 1 guard "+body).c_str());
        const auto scalar = scalar_form(src);
        expect(!rejected(scalar),("4.7 Stage 0 inferred scalar guard "+body).c_str());
        expect(phase43::accepted(dir,scalar,true),("4.7 Stage 1 inferred scalar guard "+body).c_str());
    };
    good(branch);
    good("%c:bool = cmp.lt(%k, 8)\n  %j:u64 = select.scalar(%c, %k, 7)\n  "+change(store47,"%k","%j"));
    good("%j:u64 = bit.and(%k, 7)\n  "+change(store47,"%k","%j"));
    good(R"(wave.while iter(%j = %k) -> (%r) {
    proof.terminates(max_steps = 8)
    %go:bool = cmp.lt(%j, 8)
    wave.cond(%go)
    struct.store_elem(V, 0, data, %j, %v)
    %next:u64 = iadd(%j, 1)
    wave.yield(%next)
  })");
    const auto bad = [&](const std::string& body,std::string type="u64") {
        const auto src = guarded(body,type);
        expect(phase445::diagnostic(parse(src),"ir.elem_bounds"),("4.7 verify_ir guard "+body).c_str());
        expect(!phase43::accepted(dir,src,true),("4.7 Stage 1 unsafe guard "+body).c_str());
        // Test ordinary scalar accesses independently of the struct-specific IR pass.
        const auto scalar = scalar_form(src);
        const auto why = type+" "+body.substr(0,body.find('\n'))+
            (body.contains("iadd(%k, 1)") ? " index+1" : body.contains("wave.else") ? " else" :
             body.contains("%a:") ? " after branch" : "");
        expect(!verify_ir(parse(scalar)).ok,("4.7 verify_ir accepted unsafe scalar "+why).c_str());
        expect(rejected(scalar),("4.7 hybrid accepted unsafe scalar "+why).c_str());
        expect(!phase43::accepted(dir,scalar,true),("4.7 Stage 1 accepted unsafe scalar "+why).c_str());
    };
    bad(branch,"i64");
    for (const std::string cmp : {"ge","gt","le","ne"}) bad(change(branch,"cmp.lt","cmp."+cmp));
    bad(change(branch,"%k, 8","8, %k"));
    bad(change(branch,store47,"%j:u64 = iadd(%k, 1)\n    "+change(store47,"%k","%j")));
    bad(change(branch,store47,"%a:u64 = iadd(%k, 0)")+"\n  "+store47);
    bad(change(branch,store47,"%a:u64 = iadd(%k, 0)")+"\n  wave.else {\n    "+store47+"\n  }");
}

const std::string read_fn = R"(@fn first(A:region<u8,4>) -> u64 {
  proof.stack_bound(128)
  %b:u8 = load.scalar<u8>(A, 0)
  %v:u64 = cast.zext<u64>(%b)
  wave.return(%v)
}
)";
void regions(const fs::path& dir) {
    Probe p;
    p.eq("call.direct(first, MSG)","48");
    p.eq("call.direct(first, V)","65");
    p.eq("cap.stdio_write(MSG, 8)","8");
    const auto src = change(unit("stdio",p.body(),tables+read_fn),
        "req region.disjoint(V, B)\n  req region.disjoint(V, M)\n  req region.disjoint(B, M)","req region.disjoint_all(V, B, M)");
    const auto ir = parse(src);
    const auto back = require(deserialize_jotb(serialize_jotb(ir)));
    const auto pairs = verify_ir(back).contract.disjoint_pairs;
    check(back==ir && pairs.size()==3 && pairs.contains({"B","M"}) && pairs.contains({"B","V"}) && pairs.contains({"M","V"}),
          "4.7 disjoint_all round trip");
    put(dir/"qa47.jots",src);
    check(host(dir,"stdio").contains(R"("stdout_text":"01234567")"),"4.7 host constant region");
    for (const auto& exe : phase44::images(dir,"qa47.jots","qa47")) s1::run(exe,{},0,"01234567");
    const auto dup = change(src,"disjoint_all(V, B, M)","disjoint_all(V, B, V)");
    check(!verify_ir(parse(dup)).ok && !phase43::accepted(dir,dup,true),"4.7 duplicate disjoint_all");
}

void scale(const fs::path& dir) {
    const auto src = unit("none",R"(wave.while iter(%t = %z) -> (%r) {
    proof.terminates(max_steps = 1099511627776)
    %c:bool = cmp.lt(%t, 2)
    wave.cond(%c)
    %j:u64 = iadd(%t, 1)
    wave.yield(%j)
  }
  wave.return(%r))");
    put(dir/"wide47.jots",src);
    for (const auto& exe : phase44::images(dir,"wide47.jots","wide47")) {
        // The low 32 bits of 2^40 are zero. A truncated budget would exit before the first iteration.
        s1::run(exe,{},2);
        check(file25(exe).contains(std::string("\0\0\0\0\0\1\0\0",8)),"4.7 64-bit step budget");
    }
    const auto bad = change(src,"1099511627776","1099511627777");
    check(!verify_ir(parse(bad)).ok && !phase43::accepted(dir,bad,true),"4.7 max steps +1");
    for (const size_t stride : {4096u,4097u}) {
        auto array = guarded(R"(%nz:bool = cmp.gt(%k, 0)
  wave.if (%nz) {
    %seed:u64 = struct.load_elem(V, 1, data, 0)
    %sum:u64 = iadd(%k, %seed)
    %idx:u64 = bit.and(%sum, 4095)
    struct.store_elem(V, 1, data, %idx, %v)
    %x:u64 = struct.load_elem(V, 1, data, %idx)
    struct.store_elem(V, 0, data, 0, %x)
  })");
        array = change(change(change(array,"array<u64,8>","array<u64,4096>"),"size=64","size="+std::to_string(8*stride)),
            "Row,1","Row,2");
        check(require(compile_unit(parse(array))).code.size()<1024,"4.7 constant-size struct indexing");
        phase43::both<U (*)(U,U*)>(dir,array,[&](auto a,auto b) {
            for (auto f : {a,b}) {
                std::vector<U> mem(2*stride+1,13);
                check(f(8178,mem.data())==71 && mem[stride+4095]==71 && size_t(std::ranges::count(mem,U(13)))==2*stride-8,
                      "4.7 dynamic final element and row stride");
            }
        });
    }
}

void workers(const fs::path& dir,const Review& expect) {
    const auto src = change(change(phase445::parallel(),"@unit qa43",R"(@fn launch(A:region<u8,64>, D:region_mut<u8,64>) -> u64 {
  proof.stack_bound(512)
  %v:u64 = cap.parallel_for(part, 11, 3, A, D, 5)
  wave.return(%v)
}
@unit qa43)"),"cap.parallel_for(part, 11, 3, V, B, 5)","call.direct(launch, V, B)");
    put(dir/"qa47.jots",src);
    const auto [rc,out] = cli(dir,"run qa47.jots --no-cache --allow parallel --json");
    expect(!rc && out.contains(R"("result":"26")"),("4.7 @fn parallel "+out).c_str());
    for (const auto& exe : phase44::images(dir,"qa47.jots","par47")) s1::run(exe,{},26);
    for (const std::string op : {"cap.last_error()","call.direct(part, begin, end, In, Out, extra)"}) {
        const auto bad = change(src,"%size:u64","%impure:u64 = "+op+"\n  %size:u64");
        expect(rejected(bad) && !phase43::accepted(dir,bad,true),("4.7 worker "+op).c_str());
    }
    const auto alias = change(src,"launch, V, B","launch, B, B");
    expect(rejected(alias) && !phase43::accepted(dir,alias,true),"4.7 helper must not forward overlapping regions");
}

// Return the actual kind in the process status. Reserve 99 for a wrong
// sentinel, destructive read, or missing reset, separately from kinds 0..14.
void errors(const fs::path& dir,const Review& expect) {
    const auto test = [&](std::string grants,std::string expr,int want,std::string pre={},std::string extra={}) {
        const auto src = unit(grants+",clock",pre+"%bad:u64 = cap."+expr+R"(
  %a:u64 = cap.last_error()
  %b:u64 = cap.last_error()
  %t:u64 = cap.clock_ns()
  %after:u64 = cap.last_error()
  %failed:bool = cmp.eq(%bad, %none)
  %same:bool = cmp.eq(%a, %b)
  %clear:bool = cmp.eq(%after, 0)
  %ok:bool = bit.and(%same, %clear)
  %all:bool = bit.and(%ok, %failed)
  %k:u64 = bit.shr(%a, 32)
  %r:u64 = select.scalar(%all, %k, 99)
  wave.return(%r))",tables+extra);
        put(dir/"qa47.jots",src);
        // Each dispatcher must see an existing source, even if the previous
        // one unexpectedly performed the rename.
        const bool rename = expr.starts_with("fs_rename");
        if (rename) put(dir/"old47","input");
        const auto [rc,out] = cli(dir,"run qa47.jots --allow "+grants+",clock --sandbox . --no-cache --json");
        const auto at = out.find("\"result\"");
        expect(rc==6 && out.contains(std::format("\"result\":\"{}\"",want)),
               std::format("4.7 host {} expected {} {}",expr,want,at==out.npos ? out : out.substr(at,22)).c_str());
        for (const auto& path : phase44::images(dir,"qa47.jots","err47")) {
            if (rename) put(dir/"old47","input");
            const auto got = s1::child(path,{}).first;
            if (rename) expect(fs::exists(dir/"old47"),std::format("4.7 {} renamed a file to reserved NUL",path.filename().string()).c_str());
            expect(got==DWORD(want),std::format("4.7 {} {} kind {} expected {} (99 = sentinel/read/reset mismatch)",
                   path.filename().string(),expr,got,want).c_str());
        }
    };
    test("fs_read","fs_open(MISS, 9, 1)",7,{},"@const bytes MISS = utf8(\"missing47\")\n");
    test("fs_write","fs_rename(OLD, 5, DEV, 3)",5,{},"@const bytes DEV = utf8(\"NUL\")\n");
    test("fs_read","fs_open(MSG, 0, 1)",14);
    test("fs_write","fs_sync(0)",6);
    test("tty","tty_mode(2)",14);
    test("net","net_poll(M, 1, B, 0)",6,R"(%h:u64 = cap.net_udp_bind(2130706433, 0)
  %closed:u64 = cap.net_close(%h)
  %read:u64 = const.u64(1)
  store.scalar(M, 0, %h)
  store.scalar(M, 1, %read)
  )");
    test("alloc","arena_create(1073741824, 1073741824)",3);

    // The first call consumes the quota. The second fails, and the third
    // should still be able to read the reason.
    put(dir/"limit47.jots",unit("clock",R"(%first:u64 = cap.clock_ns()
  %second:u64 = cap.clock_ns()
  %word:u64 = cap.last_error()
  %k:u64 = bit.shr(%word, 32)
  %ok:bool = cmp.eq(%second, %none)
  %result:u64 = select.scalar(%ok, %k, 99)
  wave.return(%result))"));
    const auto [rc,log] = cli(dir,"run limit47.jots --allow clock --max-io-ops 1 --record limit47.jotlog --no-cache --json");
    const auto recorded = require(cap_trace_parse(file25(dir/"limit47.jotlog")));
    const auto [again,replayed] = cli(dir,"run --replay limit47.jotlog --json --no-cache");
    expect(rc==6 && again==rc && recorded.watchdog_tripped && recorded.watchdog_seq==2 &&
           recorded.watchdog_reason==uint8_t(WatchdogReason::QuotaExceeded) && replayed.contains("BIT-IDENTICAL"),
           "4.7 quota watchdog trips at call two and replays at the same call");
    expect(log.contains(R"("result":"3")"),"4.7 supervised last_error after max_io_ops must return QuotaExceeded");
    const auto [code,build] = cli(dir,"build limit47.jots --no-cache --format "+std::string(s3::native)+
                                  " -o limit470.exe --max-io-ops 1");
    check(!code,build);
    const auto [status,out] = s1::child(dir/s3::compiler,{"limit47.jots","limit471.exe",s3::native,"--max-io-ops","1"});
    check(!status && out.starts_with("BUILT limit471.exe"),out);
    for (const std::string exe : {"limit470.exe","limit471.exe"}) {
        const auto got = s1::child(dir/exe,{}).first;
        expect(got==3,std::format("4.7 {} last_error after max_io_ops returned {} instead of 3",exe,got).c_str());
    }
}

void slices(const fs::path& dir,const Review& expect) {
    // Dynamic capacity forces the slice through the runtime check. Use
    // user argument count to select 63 or UINT64_MAX without pointer tricks.
    Probe p;
    p.add("%n:u64 = cap.args_count()");
    p.add("%c:bool = cmp.eq(%n, 0)");
    p.add("%off:u64 = select.scalar(%c, 63, %none)");
    for (const std::string expr : {"stdio_write_at(V, %off, 2)","fs_fd_read_at(0, V, %off, 2)","fs_fd_write_at(0, V, %off, 2)",
                                   "net_send_at(0, V, %off, 2)","net_recv_at(0, V, %off, 2, 0)"}) {
        p.eq("cap."+expr,"%none");
        kind(p,4);
    }
    const std::string grants = "args,stdio,fs_read,fs_write,net";
    const auto src = change(phase43::program("Cap:u64, V:region_mut<u8,Cap>","Cap, V","Cap=>rcx, V=>rdx",
        "%none:u64 = const.u64(18446744073709551615)\n  %z:u64 = const.u64(0)\n  "+
        change(phase43::touch,"to N","to Cap")+p.body(),
        "req proof.align(V, 64)\n  req proof.size(Cap <= 64)\n  req arena.reserve_va(V, max_bytes = 64, align = 64)\n  ensures writes(V)"),
        "@cap.grant(none)","@cap.grant("+grants+")");
    put(dir/"slice47.jots",change(change(src,"steps = N","steps = Cap"),"%i < N","%i < Cap"));
    const auto [rc,log] = cli(dir,"verify slice47.jots --no-cache --json");
    expect(rc && log.contains("tier2.p22_bounds") && log.contains("cap.args_count#"),"4.7 dynamic slice counterexample");
    s3::build(dir,"slice47.jots","slice471.exe");
    const auto path = dir/"slice471.exe";
    for (bool wrap : {false,true}) {
        const auto [code,out] = s1::child(path,wrap ? std::vector<std::string>{"wrap"} : std::vector<std::string>{});
        expect(!code && out.empty(),std::format("4.7 {} slice {} check {}",path.filename().string(),wrap ? "wrap" : "+1",code).c_str());
    }
}

size_t line_of(std::string_view src,std::string_view token) {
    const auto at = src.find(token);
    check(at!=src.npos,"4.7 source marker");
    return 1+size_t(std::ranges::count(src.substr(0,at),'\n'));
}

void replay(const fs::path& dir) {
    const auto src = unit("random,clock,fs_read,fs_write,stdio",R"(%a:u64 = cap.random_bytes(B, 16)
  %b:u64 = cap.clock_ns()
  %c:u64 = cap.clock_wall_ns()
  %d:u64 = cap.fs_read(NEW, 5, V, 64)
  %e:u64 = cap.fs_open(MISS, 9, 1)
  %err:u64 = cap.last_error()
  store.scalar(M, 0, %b)
  store.scalar(M, 1, %c)
  store.scalar(M, 2, %err)
  %w:u64 = cap.stdio_write(B, 16)
  %x:u64 = cap.stdio_write(M, 24)
  %y:u64 = cap.stdio_write(V, 5)
  %file:u64 = cap.fs_write(OLD, 5, B, 16)
  wave.return(%err))",tables+"@const bytes MISS = utf8(\"missing47\")\n");
    put(dir/"trace47.jots",src);
    put(dir/"new47",std::string("ab\0cd",5));
    const auto [rc,log] = cli(dir,"run trace47.jots --json --no-cache --sandbox . --allow random,clock,fs_read,fs_write,stdio --record test47.jotlog");
    check(rc==6 && log.contains(R"("stdout_bytes":45)"),"4.7 record "+log);
    auto bytes = file25(dir/"test47.jotlog");
    const auto trace = require(cap_trace_parse(bytes));
    const auto& e = trace.entries;
    check(trace.merkle_root==merkle_root(parse(src)) && e.size()==10 && e[0].op==39 && e[0].ret==16 && e[1].op==5 &&
          e[2].op==40 && e[3].op==3 && e[3].ret==5 && e[4].ret==UINT64_MAX && e[5].op==54 &&
          e[4].last_error_code==e[5].ret && e[5].ret==((U(7)<<32)|2) && trace.result_gpr==e[5].ret &&
          trace.exit_code==rc,"4.7 trace entries and packed NotFound error");
    check(e.back().op==kOpFsWrite && e.back().ret==16 && e[0].writes.size()==1 &&
          file25(dir/"old47")==e[0].writes.front().second,"4.7 live write contains the recorded random bytes");
    check(fs::remove(dir/"new47") && fs::remove(dir/"old47"),"4.7 delete input and output before replay");
    const auto [status,again] = cli(dir,"run --replay test47.jotlog --json --no-cache");
    const auto payload = [](const std::string& s) {
        const auto a = s.find("\"result\":"), b = s.find("\"trace\":");
        check(a<b && b!=s.npos,"4.7 replay output fields");
        return s.substr(a,b-a);
    };
    check(status==rc && again.contains("\"verdict\":\"BIT-IDENTICAL\"") && payload(log)==payload(again) &&
          !fs::exists(dir/"new47") && !fs::exists(dir/"old47"),"4.7 replay without host writes "+again);
    check(bytes.starts_with("JOT-TRACE/1") && !trace.cli_args.empty() && trace.cli_args.front()=="trace47.jots" &&
          e[0].args[0]==0 && e[0].args[1]==16 && e[0].writes.size()==1 && e[0].writes[0].first==0 &&
          e[0].writes[0].second.size()==16 && e[3].writes.size()==1 && e[3].writes[0].first==2 &&
          e[3].writes[0].second.starts_with(std::string("ab\0cd",5)),"4.7 trace records payloads and omits addresses");
    for (size_t i=0;i<e.size();++i) check(e[i].seq==i,"4.7 trace sequence");
    auto changed = trace;
    changed.entries[0].args[1] = 15;
    put(dir/"changed47.jotlog",cap_trace_serialize(changed));
    const auto [diverged,reason] = cli(dir,"run --replay changed47.jotlog --json --no-cache");
    check(diverged==8 && reason.contains("DIVERGED"),"4.7 valid checksum but mismatched scalar argument");
    bytes.back() ^= 1;
    put(dir/"wrong47.jotlog",bytes);
    check(!cap_trace_parse(bytes) && cli(dir,"run --replay wrong47.jotlog").first==1,"4.7 corrupt trace checksum");
    put(dir/"other47.jots",change(src,"B, 16","B, 15"));
    const auto [bad,why] = cli(dir,"run --replay test47.jotlog other47.jots --json --no-cache");
    check(bad==2 && why.contains("merkle root"),"4.7 trace bound to IR");

    const auto build = "build trace47.jots --no-cache --format "+std::string(s3::native);
    check(!cli(dir,build+" -o map47.exe --emit-map").first && !cli(dir,build+" -o plain47.exe").first &&
          file25(dir/"map47.exe")==file25(dir/"plain47.exe"),"4.7 non-semantic sidecar");
    auto map = file25(dir/"map47.exe.jotmap");
    auto decode = [&] { return aot::decode_jotmap(View(reinterpret_cast<const uint8_t*>(map.data()),map.size())); };
    const auto m = require(decode());
    const auto kernel = require(compile_unit(parse(src)));
    const auto line = line_of(src,"cap.clock_wall_ns");
    const auto it = std::ranges::find(kernel.provenance,line,&ProvenanceEntry::src_line);
    check(map.starts_with("JOT-MAP/1") && m.unit=="qa43" && !m.fns.empty() && !m.rows.empty() &&
          m.sha256_code==sha256(kernel.code) && it!=kernel.provenance.end() &&
          m.describe(uint32_t(it->pc_offset)).contains(std::format(":{})",line)) &&
          std::ranges::is_sorted(m.rows,{},&aot::JotMapRow::pc),"4.7 fault PC resolves to wall clock statement");
    map.back() ^= 1;
    check(!decode(),"4.7 map checksum");
}

void diagnostics(const fs::path& dir,const Review& expect) {
    const auto bytes = file25(dir/"map47.exe.jotmap");
    const auto map = require(aot::decode_jotmap(View(reinterpret_cast<const uint8_t*>(bytes.data()),bytes.size())));
    expect(!map.files.empty() && map.files[0].ends_with("trace47.jots"),"4.7 entry file must resolve in fault map");
    expect(map.describe(UINT32_MAX).empty(),"4.7 map must not attribute a PC outside every span");
    bv::BvSolver s;
    const auto dead = s.var("unrelated",8);
    check(s.prove(s.eq(dead,s.constant(1,8))).refuted,"4.7 solver first query");
    const auto name = "relevant_"+std::string(180,'x');
    const auto x = s.var(name,8);
    s.assume(s.eq(x,s.constant(9,8)));
    const auto pr = s.prove(s.eq(x,s.constant(8,8)));
    expect(pr.refuted && pr.counterexample.size()==1 && bv::format_counterexample(pr)==" "+name+"=9",
           "4.7 COI excludes previous queries and keeps >160 characters");
    const auto diag = [&](const std::string& src,std::string arch,std::string code,std::string token) {
        put(dir/"diag47.jots",src);
        const auto cmd = "verify diag47.jots --no-cache "+arch;
        const auto [rc,json] = cli(dir,cmd+" --json");
        auto [status,msg] = cli(dir,cmd);
        const auto exe = phase42::root/"bin"/(s3::windows ? "jot.exe" : "jot");
        msg += review_cli_json(dir,L"jot.exe "+std::wstring(cmd.begin(),cmd.end()),exe,true).second;
        const auto line = line_of(src,token);
        expect(rc && status && msg.contains(code),("4.7 exercise "+arch+" "+code).c_str());
        expect(ProjectionJson{json}.valid() && json.contains("\"code\":\""+code+"\"") &&
               json.contains(std::format("\"file\":\"diag47.jots\",\"line\":{},\"fn\":",line)) && json.contains("\"pc\":"),
               ("4.7 JSON attribution "+arch+" "+code+" "+token).c_str());
        expect(msg.contains("diag47.jots:"+std::to_string(line)),("4.7 text attribution "+arch+" "+code+" "+token).c_str());
        return json;
    };
    const auto counter = guarded(change(branch,store47,"proof.bounds(%k < 7)\n    "+store47));
    const auto json = diag(counter,"","tier2.p22_bounds","proof.bounds");
    expect(json.contains("counterexample: x#0=7") && json.contains("path=[wave.if %c=true]"),"4.7 exact branch counterexample");
    diag(guarded(change(branch,"cmp.lt","cmp.ge")),"","ir.elem_bounds",store47);
    const auto rt = change(guarded(branch),"ensures writes","req proof.wcet_cycles(1)\n  ensures writes");
    for (const std::string arch : {"","--arch arm64"}) diag(rt,arch,"wcet.budget_exceeded","req proof.wcet_cycles");
    const auto gpu = change(file25(phase42::root/"kernels/gpu_reduce_sum_f32.jots"),"gpu.max_regs(32)","gpu.max_regs(1)");
    diag(gpu,"--arch ptx","gpu.hazard_reg_limit","gpu.max_regs");
    put(dir/"rt47.jots",rt);
    s1::run(dir/s3::compiler,{"rt47.jots","--verify"},8,"ERROR 8\n");
    s1::run(dir/s3::compiler,{"rt47.jots","--verify","--diag"},8,"ERROR 8 (certifier:wcet_budget pc=0x0000 fn=0) rt47.jots:0\n");
    // Exercise the allocator's actual scratch-register guard with r10 already
    // live. The ordinary allocator keeps it free, so inject the state as data.
    const auto compiler = file25(dir/s3::source);
    put(dir/"stage1/hand47.jots",compiler.substr(0,compiler.find("@module"))+
        s4::program("Work:region_mut<u64, 524288>, reg:u64","u64",
        "call.direct(hand, Work, reg)\n  %err:u64 = load.scalar<u64>(Work, 0)\n  wave.return(%err)"));
    const auto libname = std::string("hand47")+s4::suffix;
    s3::build(dir,"stage1/hand47.jots",libname,s4::format);
    const Library25 lib(dir/libname);
    const auto hand = lib.symbol<U (*)(U*,U)>("jot_probe");
    std::vector<U> work(524288);
    work[158] = 1<<10;
    expect(hand(work.data(),9)==0 && hand(work.data(),10)==7,"4.7 allocator scratch exhaustion is ERROR 7");
}

void explain(const fs::path& dir,const Review& expect) {
    put(dir/"rt47.jots",file25(phase42::root/"kernels/rt_rigid_step_f32.jots"));
    const auto view = [&](bool json) {
        const auto [rc,out] = cli(dir,std::string("view rt47.jots --explain")+(json ? " --json" : ""));
        check(!rc && (!json || ProjectionJson{out}.valid()),"4.7 view --explain");
        return out;
    };
    const auto rt = view(true);
    expect(rt.contains("jot.explain/1") && rt.contains("\"trip_bound\":4096") && rt.contains("\"loop_pc\":") &&
           rt.contains("\"body_cycles\":") && rt.contains("\"total_cycles\":") && rt.contains("\"proofs\":[\"") &&
           view(false).contains("trip_bound 4096"),"4.7 RT critical path");
    const auto functions = R"(@fn lookup(A:region<Row,1>) -> u64 {
  proof.stack_bound(128)
  %c:u8 = const.load<u8>(MSG, 0)
  %n:u64 = cast.zext<u64>(%c)
  %a:u64 = struct.load_field(A, 0, tag)
  %r:u64 = iadd(%a, %n)
  wave.return(%r)
}
@fn keep(x:u64) -> u64 {
  proof.stack_bound(256)
  %b:local_mut<u64,2> = local.buf<u64,2>()
  store.scalar(%b, 0, x)
  %r:u64 = load.scalar<u64>(%b, 0)
  wave.return(%r)
}
)";
    auto src = guarded("struct.store_field(V, 0, tag, %v)\n  %a:u64 = call.direct(lookup, V)\n  %b:u64 = call.direct(keep, %a)");
    src = change(change(change(src,"layout size=64","field tag:u64 @offset(64)\n  layout size=72"),"@axiom",tables+functions+"@axiom"),
                 "wave.return(%v)","wave.return(%b)");
    src = change(src,"ensures writes","req proof.wcet_cycles(1000000)\n  ensures writes");
    put(dir/"rt47.jots",src);
    const auto j = view(true), t = view(false);
    expect(j.contains(std::format(R"("callee":"lookup","call_line":{},"inlined":true)",line_of(src,"call.direct(lookup"))) &&
           j.contains(std::format(R"("callee":"keep","call_line":{},"inlined":false,"skip_reason":"not pure)",line_of(src,"call.direct(keep"))) &&
           t.contains("INLINED") && t.contains("SKIPPED"),"4.7 inliner decision log");
    expect(j.contains("\"callee_breakdown\":[{\"pc\":") && j.contains("\"callee\":\"keep\",\"cycles\":") &&
           t.contains("call @pc="),"4.7 WCET callee costs");
    for (const std::string tier : {"tier1.algebra","tier2.smt","tier3.loop"})
        expect(j.contains("\"name\":\""+tier+"\",\"proofs\":[\"") && t.contains(tier),("4.7 proof log "+tier).c_str());
    expect(j.contains(std::format(R"qa("line":{},"access":"store.scalar(%b, 0, x)")qa",line_of(src,"store.scalar(%b"))) &&
           j.contains(R"("proven":true,"witness":"literal_extent")") && t.contains("tier2 access witnesses"),
           "4.7 per-access lines and witnesses");
    const auto k = require(compile_unit(parse(src)));
    expect(std::ranges::any_of(k.provenance,[&](const auto& p) {
        return p.src_line==line_of(src,"call.direct(lookup") && p.inl_line==line_of(src,"const.load");
    }),"4.7 retain caller and inlined callee lines");
    phase45::calls(dir,src,1);
}

void sandbox(const fs::path& dir,const Review& expect) {
    const auto root = dir/"root47";
    fs::create_directories(root);
    put(root/"old47","input");
    put(dir/"outside47","unchanged");
    std::error_code ec;
    fs::create_symlink(dir/"outside47",root/"link47",ec);
    std::vector<std::string> names{"../outside47"};
    if (!ec) names.emplace_back("link47");
    else {
#ifdef _WIN32
        check(ec.value()==ERROR_PRIVILEGE_NOT_HELD,"4.7 symlink fixture "+ec.message());
        std::puts("[4.7] symlink creation requires Windows privilege, exercised on Linux");
#else
        check(false,"4.7 symlink fixture "+ec.message());
#endif
    }
    Probe p;
    std::string decl = tables;
    for (const auto& name : names) {
        const auto id = "P"+std::to_string(p.index);
        decl += "@const bytes "+id+" = utf8(\""+name+"\")\n";
        const auto arg = id+", "+std::to_string(name.size());
        p.eq("cap.fs_rename(OLD, 5, "+arg+")","%none");
        p.eq("cap.fs_rename("+arg+", NEW, 5)","%none");
    }
    p.eq("cap.net_resolve(EXT, 15, M, 1)","%none");
    p.eq("cap.net_resolve(HOST, 9, M, 1)","1");
    p.eq("cap.net_resolve(IP, 9, M, 1)","1");
    p.eq("cap.fs_rename(OLD, 5, NEW, 5)","0");
    // Try the device name last so an unexpected success cannot invalidate
    // the source of any other probe.
    decl += "@const bytes DEV = utf8(\"NUL\")\n";
    p.eq("cap.fs_rename(NEW, 5, DEV, 3)","%none");
    put(dir/"policy47.jots",unit("fs_write,net",p.body(),decl+"@const bytes EXT = utf8(\"example.invalid\")\n"));
    const auto [status,out] = cli(dir,"run policy47.jots --no-cache --allow fs_write,net --sandbox root47 --json");
    const auto ok = [&] { return fs::exists(root/"new47") && file25(root/"new47")=="input" &&
        fs::exists(dir/"outside47") && file25(dir/"outside47")=="unchanged" && (ec || fs::is_symlink(root/"link47")); };
    expect(status==6 && out.contains(R"("result":"0")") && ok(),"4.7 host both rename paths confined and external name denied");
    put(root/"old47","input");
    const auto [rc,log] = cli(dir,"build policy47.jots --no-cache --format "+std::string(s3::native)+
        " -o policy47.exe --sandbox root47 --net-loopback-only");
    check(!rc,log);
    const auto got = s1::child(dir/"policy47.exe",{}).first;
    expect(!got && ok(),std::format("4.7 standalone confined rename and loopback resolve check {} ({} = reserved NUL)",
                                    got,p.index).c_str());
    p = {};
    p.eq("cap.net_resolve(ADDR, 9, M, 1)","1");
    p.eq("load.scalar<u64>(M, 0)","3221225985");
    put(dir/"ip47.jots",unit("net",p.body(),"@const bytes ADDR = utf8(\"192.0.2.1\")\n"));
    for (const auto& path : phase44::images(dir,"ip47.jots","ip47")) s1::run(path,{},0);
}

void pcs(const AotFixture& nt,const Example& dot,const Review& expect) {
    const auto has = [&](const UnitIR& ir,const Bytes& bytes,std::string name,size_t pc) {
        const auto cert = certify_unit(ir,bytes);
        const auto it = std::ranges::find(cert.diagnostics,name,&Diagnostic::code);
        expect(!cert.verified && it!=cert.diagnostics.end() && it->pc==int64_t(pc),("4.7 first PC "+name).c_str());
    };
    const auto& list = nt.entry.cert.listing;
    const auto first = std::ranges::find(list,"vmovntps",&DecodedInst::mnemonic);
    check(first!=list.end(),"4.7 NT fixture");
    has(mutate(nt.input,"  tier.residency(Y, nt_bypass)\n",""),nt.entry.code,"abi.nt_undeclared",first->offset);
    // One register definition and one store in separate leaf fixtures.
    has(dot.ir,Bytes{0x90,0x41,0xbb,1,0,0,0,0xc5,0xf8,0x77,0xc3},"abi.undeclared_reg",1);
    has(dot.ir,Bytes{0x90,0x48,0x89,0x02,0xc5,0xf8,0x77,0xc3},"abi.write_to_readonly",1);
}
} // namespace phase47

void test_phase_4_7(const fs::path& dir) {
    phase47::runtime(dir);
    phase47::quotas(dir);
    phase47::regions(dir);
    phase47::scale(dir);
    phase47::replay(dir);
}

void review_phase_4_7(const fs::path& dir,const AotFixture& nt,const Example& dot,const phase445::Review& expect) {
    phase47::gate(dir,expect);
    phase47::sandbox(dir,expect);
    phase47::slices(dir,expect);
    phase47::errors(dir,expect);
    phase47::refusals(dir,expect);
    phase47::guards(dir,expect);
    phase47::workers(dir,expect);
    phase47::diagnostics(dir,expect);
    phase47::pcs(nt,dot,expect);
    phase47::explain(dir,expect);
}

namespace phase475 {
using phase445::Review;
using phase445::diagnostic;
using phase43::cli;
using phase43::program;
using phase44::unit;
using phase44::Probe;
using phase47::kind;
using s1::put;
using s4::change;
using s4::U;

const std::string init = R"(wave.for %init = 0 to 8 step 1 {
    proof.terminates(steps = 8)
    proof.affine_bounds(%init < 8)
    store.scalar(V, %init, %init)
  }
  )";

// Exercise Tier 2 itself. An IR, codegen or differential rejection is not evidence
// that the SAT walker visited this instruction. Never load the negative units.
void bounds() {
    const auto prove = [](const std::string& src,const std::string& op,bool good) {
        const auto ir = parse(src);
        check(verify_ir(ir).ok,"4.7.5 IR control "+op);
        const auto model = hv::build_model(ir);
        check(model.ok && model.wave,"4.7.5 symbolic model "+op);
        TierReport report;
        hv::p22::SymWalk walk(model,report);
        walk.run();
        if (good) {
            check(!walk.failed && std::ranges::any_of(walk.log,[&](const auto& a) {
                return a.proven && a.head.contains(op);
            }),"4.7.5 missing access proof "+op);
        } else {
            check(walk.failed && std::ranges::any_of(report.diagnostics,[&](const Diagnostic& d) {
                return d.code=="tier2.p22_bounds" && d.where.contains(op) && d.message.contains("counterexample:");
            }),"4.7.5 missing SAT counterexample "+op);
        }
    };
    const auto src = phase43::enum_unit();
    for (const std::string op : {"enum.store","enum.tag","enum.payload"}) {
        prove(src,op,true);
        prove(change(src,op+"(V, %i",op+"(V, N"),op,false);
    }
    const auto guarded = parse(change(src,"enum.store(V, %i, Some, x)",R"(%cond:bool = cmp.ne(x, 0)
    wave.if (%cond) {
      enum.store(V, %i, Some, x)
    })"));
    const auto model = hv::build_model(guarded);
    TierReport report;
    hv::p22::SymWalk walk(model,report);
    walk.run();
    check(!walk.failed && std::ranges::any_of(walk.log,[](const auto& a) {
        return a.store && a.proven && a.witness==hv::p22::SymWalk::WitnessKind::AffineBound;
    }),"4.7.5 loop IV witness takes precedence over unrelated guard");

    const auto helper = program("V:region_mut<u64,8>","V","V=>rcx",
        init+"call.direct(write_one, V, 7)\n  %r:u64 = const.u64(0)\n  wave.return(%r)",
        "req proof.align(V, 8)\n  ensures writes(V)",R"(@fn write_one(A:region_mut<u64,8>, i:u64) -> void {
  proof.stack_bound(256)
  %buf:local_mut<u64,1> = local.buf<u64,1>()
  store.scalar(A, i, i)
  wave.return_void
}
)");
    check(!inline_module_calls(parse(helper)),"4.7.5 standalone void call must remain out of line");
    prove(helper,"store.scalar(A",true);
    prove(change(helper,"V, 7)","V, 8)"),"store.scalar(A",false);

    const auto symbolic = program("N:u64, V:region<u8,N>, B:region_mut<u8,64>","N, V, B","N=>rcx, V=>rdx, B=>r8",
        "%r:u64 = cap.parallel_for(part, 1, 1, V, B, 0)\n  wave.return(%r)",
        "req proof.size(N <= 64)\n  req proof.align(V, 1)\n  req proof.align(B, 1)\n  req region.disjoint(V, B)\n  ensures writes(B)",
        phase44::worker);
    const auto par = change(symbolic,"grant(none)","grant(parallel)");
    check(diagnostic(parse(par),"ir.parallel_region"),"4.7.5 symbolic worker input has no lower bound");

    const auto leaf = program("V:region<f32,8>","V","V=>rcx",
        "%r:u64 = call.direct(read_one, V, 0)\n  wave.return(%r)",
        "req proof.align(V, 32)\n  ensures abs(error) <= gamma_f32(8)",R"(@fn read_one(A:region<f32,8>, align:u64) -> u64 {
  proof.stack_bound(128)
  %x:v<8,f32> = load.vec<8>(A, align, align=32)
  %ret:u64 = iadd(align, 0)
  wave.return(%ret)
}
)","u64",8);
    // Reserved formal names may conservatively suppress inlining.
    const auto ir = parse(leaf);
    const auto decisions = inline_decisions(ir);
    check(decisions.size()==1 && !decisions.front().inlined && decisions.front().skip_reason.contains("keyword"),
          "4.7.5 align parameter must not rewrite attributes");
    const auto renamed = change(change(change(leaf,"align:u64","idx:u64"),"A, align,","A, idx,"),"iadd(align,","iadd(idx,");
    const auto inl = inline_module_calls(parse(renamed));
    check(inl && format_jots(inl->ir).contains("load.vec<8>(V, %") && format_jots(inl->ir).contains(", align=32)"),
          "4.7.5 inlined align=32 control");
}

void guards(const fs::path& dir) {
    const auto vector = [](const std::string& op,const std::string& cmp) {
        return program("x:u64, V:region_mut<f32,8>","x, V","x=>rcx, V=>rdx",
            "%i:u64 = iadd(x, 0)\n  %v:v<8,f32> = load.vec<8>(V, 0, align=4)\n  "
            "%c:bool = "+cmp+"\n  wave.if (%c) {\n    "+op+"\n  }\n  wave.return(%i)",
            "req proof.align(V, 32)\n  ensures writes(V)",{},"u64",8);
    };
    for (const std::string op : {"store.vec<8>(V, %i, %v, align=4)","%a:v<8,f32> = load.vec<8>(V, %i, align=4)"}) {
        const auto bad = vector(op,"cmp.lt(%i, 8)");
        check(diagnostic(parse(bad),"ir.elem_bounds"),"4.7.5 first lane only "+op);
        check(phase43::accepted(dir,change(bad,"V, %i,","V, 0,"),true) && !phase43::accepted(dir,bad,true),
              "4.7.5 Stage 1 lane bound "+op);
    }
    check(diagnostic(parse(vector("store.vec_nt<8>(V, %i, %v, align=32)","cmp.lt(%i, 8)")),"ir.elem_bounds"),
          "4.7.5 NT lane bound");
    check(diagnostic(parse(vector("%io:v<8,u32> = iota<8>()\n    %m:mask<8> = mask.lt_u32(%io, 1)\n    "
                                  "store.masked<8>(V, %i, %m, %v)","cmp.ge(%i, 8)")),"ir.elem_bounds"),
          "4.7.5 masked store base");
    const auto scalar = [](std::string body) {
        return program("x:u64, V:region_mut<u64,8>","x, V","x=>rcx, V=>rdx",
            init+"%i:u64 = iadd(x, 0)\n  "+body+"\n  wave.return(%i)","req proof.align(V, 8)\n  ensures writes(V)");
    };
    const auto swapped = scalar("%c:bool = cmp.gt(8, %i)\n  wave.if (%c) {\n    store.scalar(V, %i, %i)\n  }");
    check(diagnostic(parse(change(swapped,"store.scalar(V, %i,","store.scalar<u64>(V, %i,")),"ir.elem_bounds"),
          "4.7.5 typed scalar guard");
    check(phase43::accepted(dir,change(swapped,"gt(8, %i)","lt(%i, 8)"),true) && !phase43::accepted(dir,swapped,true),
          "4.7.5 Stage 1 swapped guard");
    // This pass flags an attempted but unsound guard. An unrelated comparison in
    // the sibling must not trigger it. Tier 2 separately proves general indices.
    for (const std::string decl : {"%test:bool = cmp.lt(%i, 8)","%limit:u64 = const.u64(8)"}) {
        const auto other = decl.starts_with("%limit") ? "%limit:u64 = iadd(x, 1)\n    %test:bool = cmp.lt(%i, %limit)\n    " : "";
        const auto sibling = scalar("%c:bool = cmp.eq(x, 0)\n  wave.if (%c) {\n    "+decl+
            "\n  }\n  wave.else {\n    "+other+"store.scalar(V, %i, %i)\n  }");
        check(verify_ir(parse(sibling)).ok,"4.7.5 sibling scope leaked "+decl);
    }
}

void certifier(const fs::path& dir) {
    s5::with_certifier(dir,[](const auto& run,const auto& work) {
        const Bytes gate{0x53,0xb9,kOpLastError,0,0,0,0xe8,0xb5,0xff,0xff,0xff,0x5b,0xc3};
        check(run({gate},true,false,0,U(1)<<kOpLastError)==0 && work[61459]==kCapStdio,
              "4.7.5 last_error records only granted stdio");
        // Use a larger cumulative budget so the old 4096-byte chain limit cannot
        // mask the per-frame failure. Include the saved RBX in the frame.
        Bytes caller{0x53,0x48,0x81,0xec,0xf0,0x0f,0,0,0xe8,51,0,0,0,0x48,0x81,0xc4,0xf0,0x0f,0,0,0x5b,0xc3};
        check(run({caller,{0xc3}},false,false,16384)==0 && work[45056]==4088,"4.7.5 4088 B calling frame");
        caller[4] = caller[16] = 0xf8;
        check(run({caller,{0xc3}},false,false,16384)==8,"4.7.5 4096 B calling frame");
    });
    const auto worker = change(phase445::parallel(),"isub(end, begin)","cap.last_error()");
    put(dir/"diag475.jots",worker);
    const auto [rc,out] = s1::child(dir/s3::compiler,{"diag475.jots","--verify","--diag"});
    check(rc==8 && out.contains("certifier:parallel_worker") && out.contains(" fn=1)"),"4.7.5 worker index "+out);
}
void replay(const fs::path& dir) {
    const auto src = change(phase445::parallel(),"%r:u64 = cap.parallel_for(part, 11, 3, V, B, 5)",R"(%buf:local_mut<u8,64> = local.buf<u8,64>()
  %sum:u64 = cap.parallel_for(part, 11, 0, V, B, 5)
  %b:u8 = load.scalar<u8>(B, 10)
  store.scalar(%buf, 0, %b)
  %v:u8 = load.scalar<u8>(%buf, 0)
  %x:u64 = cast.zext<u64>(%v)
  %r:u64 = iadd(%sum, %x))");
    put(dir/"local475.jots",src);
    const auto [rc,log] = cli(dir,"run local475.jots --allow parallel --no-cache --record local475.log --json");
    check(!rc,"4.7.5 parallel record "+log);
    auto t = require(cap_trace_parse(file25(dir/"local475.log")));
    check(t.entries.size()==1 && t.entries[0].op==kOpParallelFor && t.hw_threads>0 &&
          t.result_gpr==t.entries[0].ret+65,"4.7.5 partition count and local output");
    const auto again = [&] { return cli(dir,"run --replay local475.log --no-cache --json"); };
    const auto [status,out] = again();
    check(!status && out.contains("BIT-IDENTICAL"),"4.7.5 local.buf replay "+out);
    t.hw_threads = 1;
    t.entries[0].ret = 16;
    t.result_gpr = 81;
    put(dir/"local475.log",cap_trace_serialize(t));
    const auto [one,single] = again();
    check(!one && single.contains("BIT-IDENTICAL"),"4.7.5 replay recorded single CPU "+single);
    ++t.entries[0].ret;
    put(dir/"local475.log",cap_trace_serialize(t));
    const auto [bad,why] = again();
    check(bad==8 && why.contains("cap.parallel_for returned") && why.contains("cap.replay_divergence"),
          "4.7.5 replay must fail at the divergent call "+why);

    CapTrace trace;
    CapPolicy policy;
    policy.trace = &trace;
    policy.allowed_caps = kCapArgs|kCapNet|kCapFfi|kCapParallel;
    policy.cli_args = {"abc"};
    policy.ffi_table[0].fn = phase44::scalar44;
    abi::KernelCtxExt ext{};
    auto& ctx = ext.base;
    CapContext cap;
    cap.ctx = &ctx;
    ctx.cap_ctx = &cap;
    cap.policy = &policy;
    cap.effective_caps = policy.allowed_caps;
    std::array<char,64> bytes{};
    std::array<U,2> peer{};
    const U b = uintptr_t(bytes.data()), m = uintptr_t(peer.data());
    cap.region_count = ctx.region_count = 2;
    cap.regions[0] = ctx.region_bounds[0] = {b,bytes.size(),true};
    cap.regions[1] = ctx.region_bounds[1] = {m,sizeof(peer),true};
    cap_detail::ActiveScope scope(&ctx,&cap);
    const auto call = [&](uint32_t op,U a,U x=0,U y=0,U z=0,U w=0) {
        ctx.cap_args[0]=a; ctx.cap_args[1]=x; ctx.cap_args[2]=y; ctx.cap_args[3]=z;
        ext.cap_args_ext[0]=w;
        return cap_detail::dispatch(op,&ctx);
    };
    const auto reads = [&] {
        check(call(kOpArgsCopy,0,b,64)==3 && call(kOpArgsCopy,1,b,64)==kCapFailure,"4.7.5 counted and failed read");
        const auto sock = call(kOpNetUdpBind,2130706433,0);
        check(sock!=kCapFailure && call(kOpNetUdpRecvFrom,sock,b,64,m,1)==UINT64_MAX-1 &&
              !call(kOpNetClose,sock),"4.7.5 timed out receive");
    };
    reads();
    check(call(kOpFfiCall,0,1,2,3,4)==1234 && trace.entries.size()==6,"4.7.5 FFI trace");
    const auto& e = trace.entries;
    check(e[0].writes.size()==1 && e[0].writes[0].second=="abc" && e[1].writes.empty() &&
          e[3].writes.empty() && e[5].args[4]==4,"4.7.5 compact snapshots and scalar FFI arguments");
    trace.replay = true;
    bytes.fill('!');
    peer.fill(42);
    reads();
    check(std::string_view(bytes.data(),3)=="abc" && std::ranges::all_of(bytes.begin()+3,bytes.end(),[](char c){ return c=='!'; }) &&
          peer==std::array<U,2>{42,42},"4.7.5 replay preserves unwritten bytes");
    check(call(kOpFfiCall,0,1,2,3,5)==kCapFailure && cap.telemetry.last_error=="cap.replay_divergence" &&
          !trace.divergence.empty(),"4.7.5 FFI scalar divergence");

    // The IR requires disjoint entry regions at the parallel call. Exercise
    // the dispatcher's caller_rsp contract separately with a stack-only Out.
    const s1::Entry entry(parse(src));
    const auto loaded = require(ExecutableUnit::load(entry.code,entry.cert,generic_abi,32));
    for (const auto& worker : loaded.parallel_workers())
        cap.parallel.push_back({uintptr_t(loaded.address())+loaded.fn_spans().at(worker.span).offset,
                                worker.in_bytes,worker.out_bytes});
    ctx.rodata = &abi::kRodata;
    ctx.watchdog_flag = &kWatchdogZeroFlag;
    alignas(64) std::array<char,64> local{};
    cap.stack_bytes = 64;
    cap.stack_hi = uintptr_t(local.data()+local.size());
    ctx.cap_args[0]=0; ctx.cap_args[1]=11; ctx.cap_args[2]=1; ctx.cap_args[3]=b;
    ext.cap_args_ext[0]=uintptr_t(local.data());
    ext.cap_args_ext[1]=5;
    trace = {};
    const auto parallel = [&] { return cap_detail::dispatch(kOpParallelFor,&ctx,uintptr_t(local.data())); };
    check(parallel()==16 && local[10]=='!',"4.7.5 stack window record");
    local.fill(0);
    trace.replay = true;
    check(parallel()==16 && local[10]=='!' && local[11]==0 && trace.divergence.empty(),"4.7.5 stack window replay");
    trace.pos = 0;
    ++trace.entries.front().ret;
    check(parallel()==kCapFailure && cap.telemetry.last_error=="cap.replay_divergence","4.7.5 immediate sum divergence");
}

void runtime(const fs::path& dir) {
    Probe p;
    p.eq("cap.net_udp_bind(2130706433, 0)","65537");
    p.eq("cap.net_close(65537)","0");
    p.eq("cap.net_udp_bind(2130706433, 0)","131073");
    p.eq("cap.net_close(65537)","%none");
    kind(p,kErrBadHandle);
    p.eq("cap.net_local_port(65537)","%none");
    kind(p,kErrBadHandle);
    p.eq("cap.net_close(131073)","0");
    p.eq("cap.net_resolve(UP, 9, M, 1)","1");
    p.eq("load.scalar<u64>(M, 0)","2130706433");
    p.eq("cap.net_resolve(DOT, 10, M, 1)","1");
    p.eq("load.scalar<u64>(M, 0)","2130706433");
    p.add("%extra:u64 = isub(%none, 2)");
    p.add("%want:u64 = isub(%none, 1)");
    p.eq("cap.parallel_for(part, 1, 1, V, B, %extra)","%want");
    p.eq("cap.last_error()","0");
    phase47::run(dir,"net,parallel",p,phase44::worker+R"(@const bytes UP = utf8("LOCALHOST")
@const bytes DOT = utf8("localhost.")
)");

    p = {};
    const auto fail = [&](const std::string& op,int k) {
        p.eq("cap."+op,"%none");
        kind(p,k);
    };
    fail("net_resolve(V, 0, M, 1)",kErrInvalidArg);
    fail("args_copy(99, B, 64)",kErrInvalidArg);
    fail("env_get(V, 0, B, 64)",kErrNotFound);
    fail("ffi_call(63, 1, 2, 3, 4)",kErrFfiDenied);
    p.add("%h:u64 = cap.arena_create(4, 16)");
    fail("arena_read(%h, 4, B, 1)",kErrBufferBounds);
    fail("arena_write(%h, 4, V, 1)",kErrBufferBounds);
    p.eq("cap.arena_free(%h)","0");
    p.add("%fd:u64 = cap.fs_open(NEW, 5, 14)");
    fail("fs_truncate(%fd, %none)",kErrInvalidArg);
    p.eq("cap.fs_close(%fd)","0");
    phase47::run(dir,"net,args,env,ffi,alloc,fs_write",p,phase47::tables);

    p = {};
    fail("fs_open(MISSING, 10, 1)",kErrNotFound);
    fail("fs_open(ESCAPE, 7, 1)",kErrSandboxDenied);
    fail("fs_rename(MISSING, 10, NEW, 5)",kErrNotFound);
#ifndef _WIN32
    p.eq("cap.last_error()",std::to_string(cap_err_pack(kErrNotFound,ENOENT)));
    fail("fs_open(PARENT, 16, 1)",kErrNotFound);
    p.eq("cap.last_error()",std::to_string(cap_err_pack(kErrNotFound,ENOENT)));
    // Reserve an ephemeral port, then close the listener before the connection.
    p.add("%s:u64 = cap.net_tcp_listen(2130706433, 0)");
    p.add("%port:u64 = cap.net_local_port(%s)");
    p.eq("cap.net_close(%s)","0");
    fail("net_tcp_connect(2130706433, %port, 1000)",kErrIoError);
    p.eq("cap.last_error()",std::to_string(cap_err_pack(kErrIoError,ECONNREFUSED)));
#endif
    put(dir/"sandbox475.jots",unit("net,fs_read,fs_write",p.body(),phase47::tables+R"(@const bytes MISSING = utf8("missing475")
@const bytes ESCAPE = utf8("../file")
@const bytes PARENT = utf8("dir/missing/file")
)"));
    fs::create_directories(dir/"root475/dir");
    const auto [rc,log] = cli(dir,"build sandbox475.jots --no-cache --sandbox root475 --format "+
                             std::string(s3::native)+" -o sandbox475.exe");
    check(!rc,log);
    s1::run(dir/"sandbox475.exe",{},0);
}

void libraries(const fs::path& dir) {
    Probe p;
    p.eq("call.direct(bytes_find_sub, V, 0, B, 0)","0");
    p.eq("call.direct(bytes_find_sub, V, 1, B, 1)","%none");
    p.add("%one:f32 = const.f32(1.0)");
    p.add("%bits:u32 = const.u32(2143289344)");
    p.add("%nan:f32 = cast.bitcast_u32_to_f32(%bits)");
    p.eq("call.direct(spatial_clamp_coord, %one, %one, 0)","0");
    p.eq("call.direct(spatial_clamp_coord, %nan, %one, 4)","0");
    p.eq("call.direct(spatial_cell_id, %nan, %nan, %nan, %one, 4)","0");
    p.eq("call.direct(spatial_cell_id, %one, %one, %one, %one, 0)","0");
    p.eq("call.direct(spatial_cell_id, %one, %one, %one, %one, 4)","21");
    put(dir/"lib475.jots","@import \"lib/bytes.jots\"\n@import \"lib/spatial.jots\"\n"+unit("none",p.body()));
    for (const auto& exe : phase44::images(dir,"lib475.jots","lib475")) s1::run(exe,{},0);

    const auto src = unit("stdio",R"(%n:u64 = cap.stdio_read(B, 64)
  %key:u64 = call.direct(json_find_key, B, 64, 0, %n, V, 64, 1)
  %a:local_mut<f64, 2> = local.buf<f64, 2>()
  %cnt:u64 = call.direct(json_parse_f64_array, B, 64, 0, %n, %a, 2, M)
  %val:u64 = call.direct(json_parse_f64_array_value, B, 64, 0, %n, %a, 2, M)
  store.scalar(M, 0, %cnt)
  store.scalar(M, 1, %val)
  %w:u64 = cap.stdio_write(M, 16)
  %k:u64 = iadd(%key, 1)
  wave.return(%k))",{},2);
    const auto json_unit = change(change(src,"dim: V -> scalar","dim: V -> scalar, oracle: spec(V,B,M) == 0"),
        "ensures writes","req proof.borrow(V, exclusive)\n  req proof.borrow(B, exclusive)\n  req proof.borrow(M, exclusive)\n  ensures writes");
    put(dir/"json475.jots","@import \"lib/json.jots\"\n"+json_unit);
    for (const auto& exe : phase44::images(dir,"json475.jots","json475")) {
        const auto test = [&](const std::string& input,DWORD key,U count) {
            const std::array<U,2> counts{count,count};
            s1::run(exe,{},key,std::string(reinterpret_cast<const char*>(counts.data()),sizeof(counts)),input);
        };
        test(R"({"A":0})",6,UINT64_MAX);
        test(R"(}{{"A":0}})",0,UINT64_MAX);
        test(R"(][{"A":0}])",0,UINT64_MAX);
        test("[1]",0,1);
        test("[1e400]",0,UINT64_MAX);
    }
    // Overflow also reports a short parse. Pin both status predicates independently.
    const auto json = file25(dir/"lib/json.jots");
    for (const auto* name : {"json_parse_f64_array","json_parse_f64_array_value"}) {
        const auto at = json.find(std::string("@fn ")+name+"(");
        const auto body = json.substr(at,json.find("\n}",at)-at);
        check(body.contains("cmp.ne(%st, 0)") && body.contains("json_number_end, S, N, %pos, %tc)"),name);
    }
    const auto fmt = program("N:u64, V:region_mut<u8,N>, x:u64, d:u64","N, V, x, d","N=>rcx, V=>rdx, x=>r8",
        R"(wave.for %i = 0 to N step 1 {
    proof.terminates(steps = N)
    proof.affine_bounds(%i < N)
    %b:u8 = load.scalar<u8>(V, %i)
  }
  )"+std::string("%val:f64 = cast.bitcast_u64_to_f64(x)\n  %r:u64 = call.direct(strconv_fmt_f64_fixed, V, N, 0, %val, d)\n  wave.return(%r)"),
        phase43::scalar_req);
    phase43::both<U (*)(U,char*,U,U)>(dir,"@import \"lib/strconv.jots\"\n"+fmt,[](auto a,auto b) {
        for (auto fn : {a,b}) {
            for (const auto& [bits,want] : {std::pair{0x7ff8000000000000ULL,"nan"},
                                            {0x7ff0000000000000ULL,"inf"},{0xfff0000000000000ULL,"-inf"}}) {
                char buf[16]{};
                check(fn(sizeof(buf),buf,U(bits),10)==std::strlen(want) && std::string_view(buf)==want,
                      "4.7.5 nonfinite fixed format");
            }
        }
    });
}

void maps() {
    const std::array spans{FunctionSpan{"entry",0,32},FunctionSpan{"helper",64,32}};
    std::array<ProvenanceEntry,2> prov{};
    prov[0].src_line = prov[1].src_line = 17;
    prov[1].pc_offset = 68;
    auto map = aot::jotmap_from("unit",{},prov,{},spans,"same.jots");
    check(map.rows.size()==2 && map.rows[1].pc==64 && map.describe(64).contains("same.jots:17"),
          "4.7.5 repeated line at function start");
    map.rows = {{UINT32_MAX,0,UINT32_MAX}};
    const auto high = require(aot::decode_jotmap(aot::encode_jotmap(map)));
    check(high.rows[0].pc==UINT32_MAX && high.rows[0].line==UINT32_MAX,"4.7.5 maximum map PC and line");
    map.rows.push_back({0,0,0});
    check(!aot::decode_jotmap(aot::encode_jotmap(map)),"4.7.5 cumulative PC overflow");
    map.rows = {{0,0,UINT32_MAX},{1,0,0}};
    auto encoded = aot::encode_jotmap(map);
    check(require(aot::decode_jotmap(encoded)).rows[1].line==0,"4.7.5 negative line delta");
    // Replace only the final SLEB and recompute the checksum so rejection
    // necessarily reaches the decoder. -UINT32_MAX occupied five bytes.
    encoded.resize(encoded.size()-32-5);
    for (const Bytes& delta : {Bytes{1},Bytes{0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,2}}) {
        auto bad = encoded;
        bad.insert(bad.end(),delta.begin(),delta.end());
        const auto hash = sha256(View(bad));
        bad.insert(bad.end(),hash.begin(),hash.end());
        check(!aot::decode_jotmap(bad),"4.7.5 line overflow or malformed 64-bit SLEB");
    }
    map.rows.clear();
    map.files.resize(65536);
    check(!aot::decode_jotmap(aot::encode_jotmap(map)),"4.7.5 file count 65536");
    map.files.resize(1);
    map.fns.resize(65536);
    check(!aot::decode_jotmap(aot::encode_jotmap(map)),"4.7.5 function count 65536");
}

void backends() {
    const auto ir = parse(phase41::module(1));
    auto arm = require(compile_arm64_unit(ir));
    arm.policy.max_stack_bytes = 16384;
    check(verify_arm64_machine_code(arm.code,merkle_root(ir),arm.policy).verified,"4.7.5 ARM64 cumulative limit");
    ++arm.policy.max_stack_bytes;
    check(phase425::rejected(verify_arm64_machine_code(arm.code,merkle_root(ir),arm.policy),"abi.arm64_stack_bound"),
          "4.7.5 ARM64 cumulative limit + 1");
    // sub/add sp, sp, #2, lsl #12 (8192 B) and ret
    const uint32_t frame[]{0xd1400bff,0x91400bff,0xd65f03c0};
    const Arm64VerifyPolicy policy{true,true,1,16384,{{"entry",0,12,true,8192}}};
    check(phase425::rejected(verify_arm64_machine_code(arm_bytes(frame,3),{},policy),"abi.frame_too_large"),
          "4.7.5 ARM64 individual frame cap");
    const auto src = change(file25(phase42::root/"kernels/gpu_gemm_f32.jots"),
        "req region.disjoint(A, B)\n  req region.disjoint(A, C)\n  req region.disjoint(B, C)","req region.disjoint_all(A, B, C)");
    const auto gpu = require(compile_ptx_unit(parse(src)));
    check(gpu.cert.verified && gpu.policy.disjoint==decltype(gpu.policy.disjoint){{"A","B"},{"A","C"},{"B","C"}},
          "4.7.5 PTX disjoint_all pair expansion");
    check(!ptx_policy_for_unit(parse(change(src,"disjoint_all(A, B, C)","disjoint_all(A, B, A)"))),
          "4.7.5 PTX duplicate region");
    if (CudaDriver::instance().available()) {
        auto k = require(CudaKernel::load_verified_ptx(gpu));
        auto buf = require(CudaBuffer<float>::create(256));
        const auto p = CudaArg::buffer(buf), n = CudaArg::u64(16);
        const std::array args{n,n,n,p,p,p};
        require(k.launch({{0,1,1},{16,16,1}},args));
        const auto r = k.launch({{1,1,1},{16,16,1}},args);
        check(!r && r.error().contains("overlap"),"4.7.5 PTX non-empty launch rejects alias");
    } else std::puts("[4.7.5] CUDA unavailable, device launch check skipped");
}

void options(const fs::path& dir) {
    put(dir/"arg475.jots",unit("args,stdio",R"(%n:u64 = cap.args_copy(0, V, 64)
  %a:u64 = cap.stdio_write(V, 6)
  %m:u64 = cap.args_copy(1, V, 64)
  %b:u64 = cap.stdio_write(V, 10)
  wave.return(%z))"));
    const auto [rc,log] = cli(dir,"run arg475.jots --allow args,stdio --arg --json --arg --no-cache --json --no-cache");
    check(!rc && log.contains(R"("stdout_text":"--json--no-cache")"),"4.7.5 option-like arguments "+log);
    const auto now = cap_detail::wall_ns();
    check(now && *now>1000000000000000000ULL,"4.7.5 wall time since Unix epoch");
#ifdef _WIN32
    check(cap_detail::filetime_to_unix_ns(FILETIME{})==0,"4.7.5 pre-epoch FILETIME");
#endif
    cap_detail::TtyState tty;
    const int raw = tty.raw();
    const int restored = tty.restore();
    check(raw>=0 && restored==raw && !tty.restore(),"4.7.5 tty restoration is idempotent");
}
} // namespace phase475

void test_phase_4_7_5(const fs::path& dir) {
    phase475::bounds();
    phase475::guards(dir);
    phase475::certifier(dir);
    phase475::replay(dir);
    phase475::runtime(dir);
    phase475::libraries(dir);
    phase475::maps();
    phase475::backends();
    phase475::options(dir);
}

void review_phase_4_7_5(const fs::path& dir,std::string_view bench,const phase445::Review& expect) {
    expect(bench.contains(R"("runtime_tables_match_stage0":true)"),"4.7.5 LZ77-decoded Stage 1 dispatchers match Stage 0");

    // The same launch contract must survive the handoff from compilation
    // to the loader. No kernel is launched with incomplete metadata.
    auto gpu = require(compile_ptx_unit(phase42::unit_ir("gpu_gemm_f32")));
    check(gpu.policy.disjoint.size()==3,"4.7.5 GEMM region pairs");
    gpu.policy.disjoint.clear();
    const auto missing = CudaKernel::load_verified_ptx(gpu);
    expect(!missing && missing.error().starts_with("cuda.refused_"),
           "4.7.5 src/jot_cuda_runtime.hpp:612 missing disjoint contract must be refused before driver access");

    // The full model is needed for sound fallback (see phase46::solver).
    // Only the *diagnostic* should omit assignments unrelated to the property.
    bv::BvSolver solver;
    const auto x = solver.var("index",8), y = solver.var("unrelated",8);
    solver.assume(solver.eq(y,solver.constant(3,8)));
    const auto proof = solver.prove(solver.eq(x,solver.constant(0,8)));
    const auto printed = bv::format_counterexample(proof);
    expect(proof.refuted && printed.contains("index=") && !printed.contains("unrelated="),
           "4.7.5 src/jot_sat.hpp:727 fallback counterexample prints unrelated inputs");

    // Three 32 KiB regions scale the constant-extent differential corpus
    // from 24 repetitions to 8. Check the host classes actually selected.
    auto source = phase43::program("V:region_mut<u64,4096>, B:region<u64,4096>, M:region<u64,4096>",
        "V, B, M","V=>rcx, B=>rdx, M=>r8",phase475::init+"%r:u64 = cap.stdio_write(V, 64)\n  wave.return(%r)",
        "req proof.align(V, 8)\n  req proof.align(B, 8)\n  req proof.align(M, 8)\n  req region.disjoint_all(V, B, M)\n  "
        "req proof.borrow(V, exclusive)\n  req proof.borrow(B, shared)\n  req proof.borrow(M, shared)\n  ensures writes(V)");
    source = s4::change(source,"grant(none)","grant(stdio)");
    source = s4::change(source,"dim: V -> scalar","dim: V -> scalar, oracle: spec(V,B,M) == 64");
    const auto ir = parse(source);
    const auto model = hv::build_model(ir);
    check(verify_ir(ir).ok && model.ok && model.phase23() && model.phase24() && model.const_extents(),"4.7.5 quota fixture");
    hv::p22::Rng rng{475};
    bool ops = false, bytes = false;
    for (int i=0;i<hv::p22::corpus_reps(model,24,4);++i) {
        const auto host = hv::p23::corpus_host(model,rng,i);
        ops |= host->max_ops<4;
        bytes |= host->max_bytes<24;
    }
    expect(ops && bytes,"4.7.5 src/jot_hybrid_verify.hpp:20246 scaled differential corpus skips both host quota classes");
    const auto start = std::chrono::steady_clock::now();
    const auto [rc,log] = phase43::cli(dir,"verify examples/app_realtime_physics_sim.jots --no-cache");
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::printf("[4.7.5] uncached physics verification %.3f s\n",seconds);
    expect(!rc && log.contains("RESULT: VERIFIED") && log.contains("(--no-cache)") && seconds<=10.0,
           "4.7.5 physics verification in 10 s");
#ifndef _WIN32
    const auto measure = [&](const std::string& input,const char* output,const char* reference,long limit) {
        const auto bytes = file25(dir/reference);
        const auto rss = phase35::resident(dir,input,std::format("BUILT {} ({} B)\n",output,bytes.size()),output);
        std::printf("[4.7.5] %s peak RSS %ld KiB (limit %ld KiB)\n",input.c_str(),rss,limit);
        expect(rss>0 && rss<=limit && file25(dir/output)==bytes,("4.7.5 compile RSS and bytes "+input).c_str());
    };
    measure("fft_radix4_f32.jots","fft475.so","fft_radix4_f32.so",620);
    measure(s3::source,"self475",s3::compiler,1620);
#endif
}

bool review_checks(const Example& dot, const Example& filter, std::span<const Example> lowerings, const WaveSuite& w,
                   const GemmFixture& gemm, const SiliconPhysicsProfile& profile, const AotFixture& nt, const Phase21& phase21,
                   const Phase22& phase22, const StdlibKernels& phase23, const Phase24& phase24, const s1::Examples& standalone,
                   const s1::Entry& table, std::string_view bench, const fs::path& bootstrap_dir) {
    unsigned failures = 0, checks = 0;
    auto expect = [&](bool ok, const char* what) {
        ++checks;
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
    failures += phase1_review_checks(w, checks);
    std::printf("[review] prior checks: %u passed, %u failed\n", checks - failures, failures);
    const unsigned prior = checks, old_failures = failures;
    review_frame_cache(gemm, expect);
    review_gemm_verification(gemm, expect);
    review_gemm_ffi(gemm, expect);
    review_physics(gemm, profile, expect);
    const auto failed = failures - old_failures;
    std::printf("[review] Phase 1.2: %u passed, %u failed\n", checks - prior - failed, failed);
    const unsigned previous = checks, previous_failures = failures;
    review_nt(nt, expect);
    review_arm(w, nt, expect);
    review_fp_dispatch(w, nt, gemm, expect);
    review_workspace_gate(gemm, expect);
    review_cli(nt, bench, expect);
    const unsigned phase2_failures = failures - previous_failures;
    std::printf("[review] Phase 2: %u passed, %u failed\n", checks - previous - phase2_failures, phase2_failures);
    const unsigned before21 = checks, failed_before21 = failures;
    review_phase21(phase21, bench, expect);
    const unsigned failed21 = failures - failed_before21;
    std::printf("[review] Phase 2.1: %u passed, %u failed\n", checks - before21 - failed21, failed21);
    const unsigned before22 = checks, failed_before22 = failures;
    review_phase22(phase22, expect);
    const unsigned failed22 = failures - failed_before22;
    std::printf("[review] Phase 2.2: %u passed, %u failed\n", checks - before22 - failed22, failed22);
    const unsigned before23 = checks, failed_before23 = failures;
    review_phase23(phase23, expect);
    const unsigned failed23 = failures - failed_before23;
    std::printf("[review] Phase 2.3: %u passed, %u failed\n", checks - before23 - failed23, failed23);
    const unsigned before24 = checks, failed_before24 = failures;
    review_phase24(phase24, phase22, expect);
    const unsigned failed24 = failures - failed_before24;
    std::printf("[review] Phase 2.4: %u passed, %u failed\n", checks - before24 - failed24, failed24);
    const unsigned before25 = checks, failed_before25 = failures;
    review_phase25(dot, phase21, phase22, phase24, bench, expect);
    const unsigned failed25 = failures - failed_before25;
    std::printf("[review] Phase 2.5: %u passed, %u failed\n", checks - before25 - failed25, failed25);
    const unsigned before_s1 = checks, failed_before_s1 = failures;
    review_phase_s1(standalone, expect);
    const unsigned failed_s1 = failures - failed_before_s1;
    std::printf("[review] Phase S1: %u passed, %u failed\n", checks - before_s1 - failed_s1, failed_s1);
    const unsigned before_s2 = checks, failed_before_s2 = failures;
    review_phase_s2(table, phase21, nt, expect);
    const unsigned failed_s2 = failures - failed_before_s2;
    std::printf("[review] Phase S2: %u passed, %u failed\n", checks - before_s2 - failed_s2, failed_s2);
    const unsigned before_s3 = checks, failed_before_s3 = failures;
    review_phase_s3(bootstrap_dir, expect);
    const unsigned failed_s3 = failures - failed_before_s3;
    std::printf("[review] Phase S3: %u passed, %u failed\n", checks - before_s3 - failed_s3, failed_s3);
    const unsigned before_s4 = checks, failed_before_s4 = failures;
    review_phase_s4(bootstrap_dir, expect);
    const unsigned failed_s4 = failures - failed_before_s4;
    std::printf("[review] Phase S4: %u passed, %u failed\n", checks - before_s4 - failed_s4, failed_s4);
    const unsigned before_s5 = checks, failed_before_s5 = failures;
    review_phase_s5(bootstrap_dir, expect);
    const unsigned failed_s5 = failures - failed_before_s5;
    std::printf("[review] Phase S5: %u passed, %u failed\n", checks - before_s5 - failed_s5, failed_s5);
    const unsigned before_31 = checks, failed_before_31 = failures;
    review_phase_3_1(bootstrap_dir, expect);
    const unsigned failed_31 = failures - failed_before_31;
    std::printf("[review] Phase 3.1: %u passed, %u failed\n", checks - before_31 - failed_31, failed_31);
    const unsigned before_32 = checks, failed_before_32 = failures;
    review_phase_3_2(bootstrap_dir, expect);
    const unsigned failed_32 = failures - failed_before_32;
    std::printf("[review] Phase 3.2: %u passed, %u failed\n", checks - before_32 - failed_32, failed_32);
    const unsigned before_33 = checks, failed_before_33 = failures;
    review_phase_3_3(bootstrap_dir, expect);
    const unsigned failed_33 = failures - failed_before_33;
    std::printf("[review] Phase 3.3: %u passed, %u failed\n", checks - before_33 - failed_33, failed_33);
    const unsigned before_35 = checks, failed_before_35 = failures;
    review_phase_3_5(bootstrap_dir, expect);
    const unsigned failed_35 = failures - failed_before_35;
    std::printf("[review] Phase 3.5: %u passed, %u failed\n", checks - before_35 - failed_35, failed_35);
    const unsigned before_41 = checks, failed_before_41 = failures;
    review_phase_4_1(bootstrap_dir, expect);
    const unsigned failed_41 = failures - failed_before_41;
    std::printf("[review] Phase 4.1: %u passed, %u failed\n", checks - before_41 - failed_41, failed_41);
    const unsigned before_42 = checks, failed_before_42 = failures;
    review_phase_4_2(expect);
    const unsigned failed_42 = failures - failed_before_42;
    std::printf("[review] Phase 4.2: %u passed, %u failed\n", checks - before_42 - failed_42, failed_42);
    const unsigned before_425 = checks, failed_before_425 = failures;
    review_phase_4_2_5(expect);
    const unsigned failed_425 = failures - failed_before_425;
    std::printf("[review] Phase 4.2.5: %u passed, %u failed\n", checks - before_425 - failed_425, failed_425);
    const unsigned before_43 = checks, failed_before_43 = failures;
    review_phase_4_3(bootstrap_dir,expect);
    const unsigned failed_43 = failures - failed_before_43;
    std::printf("[review] Phase 4.3: %u passed, %u failed\n", checks - before_43 - failed_43, failed_43);
    const unsigned before_44 = checks, failed_before_44 = failures;
    review_phase_4_4(bootstrap_dir,expect);
    const unsigned failed_44 = failures - failed_before_44;
    std::printf("[review] Phase 4.4: %u passed, %u failed\n", checks - before_44 - failed_44, failed_44);
    const unsigned before_445 = checks, failed_before_445 = failures;
    review_phase_4_4_5(bootstrap_dir,expect);
    const unsigned failed_445 = failures - failed_before_445;
    std::printf("[review] Phase 4.4.5: %u passed, %u failed\n", checks - before_445 - failed_445, failed_445);
    const unsigned before_45 = checks, failed_before_45 = failures;
    review_phase_4_5(bootstrap_dir,expect);
    const unsigned failed_45 = failures - failed_before_45;
    std::printf("[review] Phase 4.5: %u passed, %u failed\n", checks - before_45 - failed_45, failed_45);
    const unsigned before_46 = checks, failed_before_46 = failures;
    review_phase_4_6(bootstrap_dir,expect);
    const unsigned failed_46 = failures - failed_before_46;
    std::printf("[review] Phase 4.6: %u passed, %u failed\n", checks - before_46 - failed_46, failed_46);
    const unsigned before_47 = checks, failed_before_47 = failures;
    review_phase_4_7(bootstrap_dir,nt,dot,expect);
    const unsigned failed_47 = failures - failed_before_47;
    std::printf("[review] Phase 4.7: %u passed, %u failed\n", checks - before_47 - failed_47, failed_47);
    const unsigned before_475 = checks, failed_before_475 = failures;
    review_phase_4_7_5(bootstrap_dir,bench,expect);
    const unsigned failed_475 = failures - failed_before_475;
    std::printf("[review] Phase 4.7.5: %u passed, %u failed\n", checks - before_475 - failed_475, failed_475);
    std::printf("[review] total: %u passed, %u failed\n", checks - failures, failures);
    return failures == 0;
}
// A filtered run needs the same inputs as a full run, without executing earlier suites.
template<class F>
auto fixture(F make) {
    return [make]() -> const auto& {
        static const auto value = make();
        return value;
    };
}

void prepare_selected(const fs::path& dir, unsigned suite) {
    const auto& root = phase42::root;
    fs::copy(root/"stage1",dir/"stage1",fs::copy_options::recursive);
    const std::string first = s3::windows ? "jotc1.exe" : "jotc1";
    const auto [rc,log] = phase43::cli(dir,"build stage1/jotc.jots --format "+std::string(s3::native)+" -o "+first);
    check(!rc,log);
    s3::build(dir,s3::source,s3::compiler,s3::native,first);
    if (suite<=43 || suite==45 || suite==47) s3::build(dir,s3::source,s4::third);
    if (suite==45 || suite==47) {
        s3::build(dir,s3::source,"other",s3::cross);
        s3::build(dir,s3::source,"repeat",s3::cross,s4::third);
    }
    if (suite>=44) {
        for (const auto* sub : {"lib","examples","kernels"})
            fs::copy(root/sub,dir/sub,fs::copy_options::recursive);
    }
    const auto library = [&](const fs::path& path) {
        const auto input = path.filename().string();
        fs::copy_file(path,dir/input);
        const auto name = verify_ir(s2::load(dir/input)).contract.unit;
        s3::build(dir,input,name+".dll","dll");
        s3::build(dir,input,name+".so","elf-so");
    };
    if (suite==35 || suite==36) {
        for (const auto* name : {"cli_hello_jot","cli_multi_lib","cli_multi_greet","cli_copy_upper","cli_file_hash"}) {
            const auto file = std::string(name)+".jots";
            fs::copy_file(root/"examples"/file,dir/file);
        }
    }
    if (suite==36) {
        for (const auto* name : {"binary_search_u64","fnv1a_hash_u8","dot_f64","norm_l2_f64","axpy_f32","dot_f32","clamp_sum_f32"})
            library(root/"examples"/(std::string(name)+".jots"));
        for (const auto& file : fs::directory_iterator(root/"stdlib"))
            if (file.path().extension()==".jots") library(file.path());
    }
    if (suite==40) {
        for (const auto* name : phase35::kernels) library(root/"kernels"/(std::string(name)+".jots"));
        library(root/"stdlib/str_utf8_search.jots");
    }
    if (suite==43)
        for (const auto* name : {"rt_pid_control_f32","rt_rigid_step_f32","rt_audio_biquad_f32"})
            library(root/"kernels"/(std::string(name)+".jots"));
    if (suite==46) library(root/"kernels/fft_radix4_f32.jots");
}
}  // namespace

int main(int argc, char** argv) {
    const bool review = argc == 2 && std::string_view(argv[1]) == "--review";
    unsigned selected = 0;
    if (argc == 3 && std::string_view(argv[1]) == "--suite") {
        const std::string_view n(argv[2]);
        const auto [end, ec] = std::from_chars(n.data(), n.data() + n.size(), selected);
        if (ec != std::errc{} || end != n.data() + n.size() || selected > 50) selected = 0;
    }
    if (argc != 1 && !review && !selected) {
        std::fputs("usage: jot_tests [--review | --suite N (1..50)]\n", stderr);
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
        const TempCache bootstrap;
        if (selected >= 35 && selected != 42) prepare_selected(bootstrap.path, selected);
        const auto dot_unit = fixture([&] { return test_unit(dot); });
        const auto filter_units = fixture([&] {
            std::vector<ExecutableUnit> units;
            for (const Example& f : filters) units.push_back(test_unit(f));
            return units;
        });
        const auto wave = fixture([] { return WaveSuite{}; });
        const auto gemm = fixture([] { return GemmFixture{}; });
        const auto profile = fixture([&] { return test_silicon(gemm()); });
        const auto nt = fixture([] { return AotFixture{}; });
        const auto p = fixture([] { return Phase21{}; });
        const auto q = fixture([] { return Phase22{}; });
        const auto lib = fixture([] { return require(StdlibKernels::build(phase42::root / "stdlib")); });
        const auto bench = fixture([&] { return test_bench22(q()); });
        const auto caps = fixture([] { return Phase24{}; });
        const auto standalone = fixture([] { return s1::Examples{}; });
        const auto table = fixture([] { return s1::Entry(s2::table_program()); });
        const auto suite = [&](unsigned n, const char* name, auto test) {
            if (selected && selected != n) return;
            test();
            std::printf("[%u/50] PASS  %s\n", n, name);
        };
        suite(1, "IR codec, Merkle roots, SHA-256 and 4096 guarded decoder inputs", [&] {
            test_codec(dot);
            for (const Example& f : filters) test_codec(f);
            test_bad_binary();
        });
        suite(2, "validators, certificates, RX mappings and 8192 guarded decoder inputs (4 filter lowerings)", [&] {
            test_bad_code();
            test_decoder_buffers();
            (void)dot_unit();
            (void)filter_units();
        });
        suite(3, "PAGE_NOACCESS, canaries, 510 vector and tail masks, FFI gates", [&] {
            for (const auto& u : filter_units()) test_guard_pages(Kernels{dot_unit(), u});
        });
        suite(4, "IEEE-754, condition-scaled dot bounds and bit-exact stable filtering", [&] {
            for (const auto& u : filter_units()) test_ieee(Kernels{dot_unit(), u});
        });
        suite(5, "Win64 nonvolatile registers and MXCSR (every AOT regime entry)", [&] {
            for (const auto& u : filter_units()) test_abi(Kernels{dot_unit(), u});
        });
        suite(6, "AOT regime boundaries: 15 N x out%64 in {0,32} x 6 selectivity patterns, PAGE_NOACCESS", [&] {
            static constexpr const char* kNames[] = {"aot_default", "v01", "c1", "a1"};
            for (size_t i = 0; i < filter_units().size(); ++i) test_regime_boundaries(filter_units()[i], kNames[i]);
        });
        suite(7, "VSIB, four @wave examples, TCB, hybrid verification and RX loading", [&] {
            test_vsib();
            (void)wave();
        });
        suite(8, "dense @wave kernels, guard pages, IEEE-754, FFI, Win64 registers and MXCSR", [&] {
            test_wave_dense(wave());
        });
        suite(9, "sealed CSR, guarded SpMV rows 0..35, accuracy, immutability and ABI", [&] {
            test_spmv(wave().spmv.unit);
        });
        suite(10, "SAT models, pigeonholes, BV proofs and counterexamples, Tier 1/2/3 rejections", [&] {
            test_sat_bv();
            test_hybrid_rejections(wave());
        });
        suite(11, "proof cache reload, corruption recovery and LRU quota", [&] {
            test_cache(wave());
        });
        suite(12, "abi.spill_frame, certificate and cache binding, three Win64 probe ABIs", [&] {
            test_frame_grammar();
            test_frame_binding(gemm());
            test_probe_abi();
        });
        suite(13, "guarded GEMM, hybrid mutations, silicon probes and superopt winner", [&] {
            check_gemm_grid(gemm().unit);
            test_gemm_gates(gemm().unit);
            test_gemm_hybrid(gemm());
            (void)profile();
        });
        suite(14, "AOT NT exits, cache v4, guarded AXPY, SPSC, P-cores, GEMM and CSR partitions", [&] {
            test_nt_exits();
            test_nt_axpy(nt().unit);
            test_channel_partition();
            {
                auto pool = require(PcoreTopologyPool::create());
                test_topology(*pool);
                test_mt_gemm(*pool, gemm().unit);
                test_mt_spmv(*pool, wave().spmv.unit);
            }
        });
        suite(15, "ARM64 TCB, AAPCS64, emulator guards and six native cross-ISA comparisons", [&] {
            test_arm_rejections();
            for (const auto* w : {&wave().axpy, &wave().clamp, &wave().dot, &wave().spmv})
                test_arm_unit(w->input, w->unit, dot.ir);
            test_arm_unit(dot, dot_unit(), dot.ir);
            test_arm_unit(nt().input, nt().unit, dot.ir);
        });
        suite(16, "projector, three architectures, text, Markdown, JSON and unavailable GEMM", [&] {
            for (const auto* e : {&dot, &wave().dot.input, &wave().spmv.input, &nt().input, &gemm().input}) test_projection(*e);
        });
        suite(17, "Phase 2.1 type layouts, decoder widths, division hazards and generic FFI ingress", [&] {
            test_types21(p().hash.input, p().dot.input);
            test_decoder21();
            test_gate21(p());
        });
        suite(18, "Phase 2.1 generic examples, cache, guard pages, numerical bounds and ABI", [&] {
            test_examples21(p());
            test_ops21();
        });
        suite(19, "Phase 2.1 typed projections, JSON CLI and ARM64 unavailable reporting", [&] {
            test_projection21(p());
        });
        suite(20, "Phase 2.2 IR, guarded division, call graphs, JOT-CERT/5 and JOT-CACHE/5", [&] {
            test_contracts22(q());
        });
        suite(21, "Phase 2.2 native control flow, checked arithmetic, spills, helpers and Win64 ABI", [&] {
            test_native22(q());
            test_ops22();
        });
        suite(22, "JOT-HYBRID/7 mutations, Phase 2.2 projections and benchmark JSON", [&] {
            test_hybrid22(q());
            test_projection22(q());
            (void)bench();
        });
        suite(23, "VA guards, growth, scope reclamation, contract authentication and FFI gates", [&] {
            test_arena23(lib());
        });
        suite(24, "five certified RX stdlib containers, native edge cases and Win64 ABI", [&] {
            test_native23(lib());
        });
        suite(25, "JOT-HYBRID/7 container mutations, audit projections and benchmark JSON", [&] {
            test_audit23(lib(), bench());
        });
        suite(26, "capability grants, sealed gates, JOT-CERT/6, JOT-CACHE/6, quotas and watchdog", [&] {
            test_contract24(caps());
        });
        suite(27, "supervised WaveGeneric I/O, Newton cancellation and Win64 ABI", [&] {
            test_native24(caps());
        });
        suite(28, "JOT-HYBRID/8 mutations, capability audit, jot run and benchmark JSON", [&] {
            test_audit24(caps(), bench());
        });
        suite(29, "deterministic COFF/PE, ELF64, C/Rust bindings and five live native libraries", [&] {
            test_aot25(p(), q(), lib(), caps());
        });
        suite(30, "20 ARM64 certificates, AAPCS64, emulator parity, frame and call rejections", [&] {
            test_arm25(dot, dot_unit(), wave(), nt(), p(), q(), lib(), caps());
        });
        suite(31, "jot build, live ARM64 views and Phase 2.5 benchmark JSON", [&] {
            test_cli25(p(), q(), lib(), caps(), gemm(), bench());
        });
        suite(32, "standalone PE32+ and ELF64, gate sealing, CLI contracts and native child processes", [&] {
            suite_phase_s1_standalone_executables(standalone(), p(), wave(), bench());
        });
        suite(33, "imports, constant tables, six AOT formats, supervised and standalone CLI, 1024 spans", [&] {
            suite_phase_s2_self_hosting_extensions(table(), bench());
        });
        suite(34, "self-hosted compiler, three-stage bootstrap, PE/ELF provenance and CLI parity", [&] {
            suite_phase_s3_self_hosted_bootstrap(bootstrap.path, bench());
        });
        suite(35, "optimizing stage1, 13 PE/ELF library pairs, native ABI and Stage 0 parity", [&] {
            suite_phase_s4a_optimizing_stage1(bootstrap.path, dot_unit(), wave(), p(), q(), lib());
        });
        suite(36, "JOT-S1-CERT/1, self-verification, guarded append, FMA cursors, hash map and UTF-8", [&] {
            suite_phase_s5_self_cert_and_codegen(bootstrap.path, wave(), lib());
        });
        suite(37, "certified GEMM, GEMV and non-temporal triad, native and ARM64 parity", [&] {
            test_phase_3_1_dense_linalg_streaming(bootstrap.path);
        });
        suite(38, "sealed SpMV, radix-4 FFT and heat stencil, Stage 0, Stage 1 and ARM64 parity", [&] {
            test_phase_3_2_sparse_fft_stencil(bootstrap.path);
        });
        suite(39, "Q8 GEMV/GEMM, RMSNorm, softmax, online attention and fexp.fast on both stages and ARM64", [&] {
            test_phase_3_3_ai_inference_kernels(bootstrap.path);
        });
        suite(40, "Phase 3.5 numerical grids, long UTF-8, ARM64 parity and memory budgets", [&] {
            test_phase_3_5_perf_and_low_memory(bootstrap.path, lib());
        });
        suite(41, "2047 helpers with and without a gate, sound loop bounds, real-time proofs, SPSC, fixed steps, pacing and three cross-ISA replays", [&] {
            test_phase_4_1_realtime(bootstrap.path);
        });
        suite(42, "PTX certificates, CTA/warp emulation, eight numerical oracles, AOT, projector and CUDA runtime", [&] {
            test_phase_4_2_gpu_ptx(bootstrap.path);
        });
        suite(43, "Stage 1 arenas, ARM64 WCET and ELF, optimized GPU tiles, reductions and attention", [&] {
            test_phase_4_2_5_consolidation(bootstrap.path);
        });
        suite(44, "Phase 4.3 numerics, structures, local buffers, ABI, diagnostics, libraries, FFT, RK4 and CSV", [&] {
            test_phase_4_3(bootstrap.path);
        });
        suite(45, "Phase 4.4 streaming I/O, arenas, sockets, FFI, parallel workers, JSON, analyzer, HTTP and Monte Carlo", [&] {
            test_phase_4_4(bootstrap.path);
        });
        suite(46, "Phase 4.4.5 compiler, worker safety, ABI, resource limits, runtime, CUDA and libraries", [&] {
            test_phase_4_4_5(bootstrap.path);
        });
        suite(47, "Phase 4.5 focused verification, inlining, persistent workers, ECS, spatial grid and CPU/GPU physics", [&] {
            test_phase_4_5(bootstrap.path);
        });
        suite(48, "Phase 4.6 application patterns, cache recovery, image headers, policy and handle generations", [&] {
            test_phase_4_6(bootstrap.path);
        });
        suite(49, "Phase 4.7 OS capabilities, quotas, constant regions, wide loops, struct arrays, replay and PC maps", [&] {
            test_phase_4_7(bootstrap.path);
        });
        suite(50, "Phase 4.7.5 verifier, replay, runtime, Stage 1, libraries and backend contracts", [&] {
            test_phase_4_7_5(bootstrap.path);
        });
        if (review && !review_checks(dot, filter, filters, wave(), gemm(), profile(), nt(), p(), q(), lib(), caps(), standalone(), table(), bench(), bootstrap.path)) return 1;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL  %s\n", e.what());
        return 1;
    }
}
