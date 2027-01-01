// jot_cap_proc.hpp -- the host side of the Phase 4.10C capabilities proc and exec (PHASE_4_10C_SPEC sections 2.2 and 2.3)
//
//   proc   child processes started directly (CreateProcessA / fork + execve, never a shell, never a .bat / .cmd file) with three
//          anonymous pipes; the parent's ends are not inheritable. ChildProc kills and reaps a child that is still alive.
//   exec   the sealed loader. A complete PE32+ .dll or ELF64 .so of a pure unit is parsed with every offset checked, its
//          JOT-AOT/1 record is bound to the bytes and to the 64 bytes the caller expects (sha256_code || cert_digest, compared in
//          constant time), and only then do the certified code bytes become executable:
//            [guard] [code, RW -> RX, the rest of the last page int3] [guard] [.rodata, RW -> RO] [guard]
//          Nothing else of the image is ever mapped executable, no page is ever writable and executable, and no address leaves
//          the runtime.
//
// The two record forms of a jot library:
//   Stage 0 (jot build)       sha256_code covers the certified body, the last code_bytes of .text (the exported C ABI wrapper in
//                             front of it is outside the certificate, so it is not mapped). The body is entered with the @wave
//                             calling convention rcx, rdx, r8 = arg[0..2], r9 = &KernelCtxExt; cert_digest is a line of the record.
//   Stage 1 (jotbuild, jotc)  sha256_text covers the whole .text, whose code follows the C ABI of the container (.dll Win64, .so
//                             System V); cert_digest is the SHA-256 of the record. The entry comes from the hashed bytes: the
//                             optional `lea r10, [rip + pool]; jmp body` thunk, else the first code byte -- never from the
//                             export table, which no digest covers.
#pragma once

#include "jot_ir.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifndef _WIN32
extern "C" char** environ;
#endif

namespace jot::cap_detail {

// =====================================================================================
// exec: image and record
// =====================================================================================
struct ExecImage {
    size_t code_off = 0, code_len = 0;  // the hashed code inside the image
    size_t ro_off = 0, ro_len = 0;      // .rdata / .rodata
    size_t entry = 0;                   // offset of the entry inside the code
    size_t pool = 0;                    // offset of the @const pool inside the read-only data (Stage 1: r10)
    bool stage1 = false;                // the C ABI form (else the @wave context form)
    bool sysv = false;                  // Stage 1: System V (else Win64)
    Digest code_sha{}, cert_digest{};
};

inline constexpr size_t kExecWrapperPool = 2240;  // Stage 0 .rodata: JotRodata, the zero word, both digests, align 64, the pool

class ImageView {
public:
    explicit ImageView(std::span<const uint8_t> b) : b_(b) {}
    bool has(uint64_t off, uint64_t n) const noexcept { return off <= b_.size() && n <= b_.size() - off; }
    // little-endian; an access outside the image marks it bad and reads 0
    uint64_t u(uint64_t off, unsigned n) noexcept {
        if (!has(off, n)) {
            bad = true;
            return 0;
        }
        uint64_t v = 0;
        for (unsigned i = 0; i < n; ++i) v |= uint64_t(b_[size_t(off) + i]) << (8 * i);
        return v;
    }
    bool text(uint64_t off, std::string_view s) const noexcept {
        return has(off, s.size()) && std::memcmp(b_.data() + off, s.data(), s.size()) == 0;
    }
    bool bad = false;

private:
    std::span<const uint8_t> b_;
};

struct ExecSection {
    uint64_t va = 0, off = 0, len = 0;
    unsigned count = 0;
};

// The value of the only line "<key>=<value>" of the record (nullopt: absent or repeated).
inline std::optional<std::string_view> record_value(std::string_view rec, std::string_view key) noexcept {
    std::optional<std::string_view> v;
    for (size_t at = 0; at < rec.size();) {
        const size_t e = std::min(rec.find('\n', at), rec.size());
        const std::string_view line = rec.substr(at, e - at);
        if (line.size() > key.size() && line[key.size()] == '=' && line.starts_with(key)) {
            if (v) return std::nullopt;
            v = line.substr(key.size() + 1);
        }
        at = e + 1;
    }
    return v;
}
inline bool hex_digest(std::optional<std::string_view> s, Digest& d) noexcept {
    if (!s || s->size() != 64) return false;
    for (size_t i = 0; i < 64; ++i) {
        const char c = (*s)[i];
        const int v = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        if (v < 0) return false;
        d[i / 2] = uint8_t(i % 2 == 0 ? v << 4 : d[i / 2] | v);
    }
    return true;
}
// Every byte is read whatever the first ones are.
inline bool digest_equal(const uint8_t* a, const uint8_t* b) noexcept {
    volatile uint8_t acc = 0;
    for (size_t i = 0; i < 32; ++i) acc = uint8_t(acc | (a[i] ^ b[i]));
    return acc == 0;
}

// Everything cap.exec_load decides before a page is mapped. The error is a cap.* code: exec_image (not a well-formed library),
// exec_cert (no JOT-AOT/1 record of a pure unit), exec_digest (the bytes, the record and `expect` do not agree).
inline std::expected<ExecImage, const char*> check_exec_image(std::span<const uint8_t> img, const uint8_t* expect) {
    constexpr const char* kImage = "cap.exec_image";
    constexpr const char* kCert = "cap.exec_cert";
    if (img.size() < 512 || img.size() > kExecImageMax) return std::unexpected(kImage);
    ImageView v(img);
    ExecSection text, ro, cert;
    const auto take = [&](ExecSection& s, uint64_t va, uint64_t off, uint64_t len) {
        ++s.count;
        s.va = va;
        s.off = off;
        s.len = len;
        if (!v.has(off, len)) v.bad = true;
    };
    const bool pe = v.text(0, "MZ");
    if (pe) {
        const uint64_t h = v.u(60, 4);
        if (!v.text(h, std::string_view("PE\0\0", 4)) || v.u(h + 4, 2) != 0x8664 || v.u(h + 24, 2) != 0x20B) return std::unexpected(kImage);
        if ((v.u(h + 22, 2) & 0x2000) == 0) return std::unexpected(kImage);            // IMAGE_FILE_DLL
        if (v.u(h + 24 + 120, 8) != 0) return std::unexpected(kImage);                 // a pure unit imports nothing
        const uint64_t n = v.u(h + 6, 2), first = h + 24 + v.u(h + 20, 2);
        if (n == 0 || n > 16) return std::unexpected(kImage);
        for (uint64_t k = 0; k < n; ++k) {
            const uint64_t s = first + 40 * k;
            const uint64_t len = std::min(v.u(s + 8, 4), v.u(s + 16, 4)), va = v.u(s + 12, 4), off = v.u(s + 20, 4);
            if (v.text(s, std::string_view(".text\0\0\0", 8))) take(text, va, off, len);
            else if (v.text(s, std::string_view(".rdata\0\0", 8))) take(ro, va, off, len);
            else if (v.text(s, ".jotcert")) take(cert, va, off, len);
        }
    } else {
        // ELF64, little-endian, version 1; ET_DYN; x86-64; 64-byte section headers
        if (!v.text(0, "\x7F" "ELF\x02\x01\x01") || v.u(16, 2) != 3 || v.u(18, 2) != 62 || v.u(58, 2) != 64) return std::unexpected(kImage);
        const uint64_t first = v.u(40, 8), n = v.u(60, 2), names = v.u(62, 2);
        if (n == 0 || n > 32 || names >= n || !v.has(first, 64 * n)) return std::unexpected(kImage);
        const uint64_t str = v.u(first + 64 * names + 24, 8);
        if (str > img.size()) return std::unexpected(kImage);
        for (uint64_t k = 0; k < n; ++k) {
            const uint64_t s = first + 64 * k, name = str + v.u(s, 4);
            const uint64_t va = v.u(s + 16, 8), off = v.u(s + 24, 8), len = v.u(s + 32, 8);
            if (v.text(name, std::string_view(".text\0", 6))) take(text, va, off, len);
            else if (v.text(name, std::string_view(".rodata\0", 8))) take(ro, va, off, len);
            else if (v.text(name, std::string_view(".note.jot.cert\0", 15))) take(cert, va, off, len);
        }
    }
    if (v.bad || text.count != 1 || ro.count != 1 || text.len == 0 || ro.len > kExecRodataMax || ro.len < 64 || ro.va % 64 != 0) {
        return std::unexpected(kImage);
    }
    if (cert.count != 1) return std::unexpected(kCert);

    // ---- the record: from its magic (behind at most a note header) to the first NUL or the end of the section
    const std::string_view cs(reinterpret_cast<const char*>(img.data()) + cert.off, size_t(cert.len));
    const size_t at = cs.substr(0, 74).find("JOT-AOT/1\n");
    if (at == std::string_view::npos) return std::unexpected(kCert);
    std::string_view rec = cs.substr(at);
    rec = rec.substr(0, std::min(rec.find('\0'), rec.size()));
    if (record_value(rec, "format") != std::string_view(pe ? "dll" : "elf-so")) return std::unexpected(kCert);

    ExecImage x;
    x.ro_off = size_t(ro.off);
    x.ro_len = size_t(ro.len);
    Digest claimed{};
    if (hex_digest(record_value(rec, "sha256_code"), claimed)) {
        // uses_cap_gate == 0: a library record has a granted_caps line only when something is granted
        const auto grants = record_value(rec, "granted_caps");
        if (rec.find("\ngranted_caps=") != std::string_view::npos && grants != std::string_view("none")) return std::unexpected(kCert);
        if (record_value(rec, "arch") != std::string_view("x86_64")) return std::unexpected(kCert);
        const auto cb = record_value(rec, "code_bytes");
        if (!cb || cb->empty() || cb->size() > 7) return std::unexpected(kCert);
        uint64_t n = 0;
        for (const char c : *cb) {
            if (c < '0' || c > '9') return std::unexpected(kCert);
            n = 10 * n + uint64_t(c - '0');
        }
        if (n == 0 || n > text.len || ro.len < 2184) return std::unexpected(kImage);
        x.code_off = size_t(text.off + text.len - n);
        x.code_len = size_t(n);
        x.pool = ro.len > kExecWrapperPool ? kExecWrapperPool : 0;
        // the record's own digest covers every line before it
        Digest whole{};
        const size_t own = rec.find("\nrecord_sha256=");
        if (!hex_digest(record_value(rec, "cert_digest"), x.cert_digest) || !hex_digest(record_value(rec, "record_sha256"), whole) ||
            own == std::string_view::npos || !digest_equal(whole.data(), sha256(rec.substr(0, own + 1)).data())) {
            return std::unexpected(kCert);
        }
    } else if (hex_digest(record_value(rec, "sha256_text"), claimed)) {
        if (record_value(rec, "granted_caps") != std::string_view("0") || record_value(rec, "core_check") != std::string_view("pass")) {
            return std::unexpected(kCert);
        }
        x.stage1 = true;
        x.sysv = !pe;
        x.code_off = size_t(text.off);
        x.code_len = size_t(text.len);
        const uint8_t* t = img.data() + text.off;
        const size_t stub = pe ? 16 : 0;  // DllMain: mov eax, 1; ret; int3 padding
        if (text.len < 64 || (pe && (v.u(text.off, 4) != 0x000001B8 || v.u(text.off + 4, 2) != 0xC300))) return std::unexpected(kImage);
        x.entry = pe ? 64 : 0;
        if (t[stub] == 0x4C && t[stub + 1] == 0x8D && t[stub + 2] == 0x15) {
            const auto disp = [&](size_t o, unsigned n) { return n == 1 ? int64_t(int8_t(t[o])) : int64_t(int32_t(uint32_t(v.u(text.off + o, 4)))); };
            const int64_t pool = int64_t(text.va) + int64_t(stub) + 7 + disp(stub + 3, 4) - int64_t(ro.va);
            const bool short_jmp = t[stub + 7] == 0xEB;
            if (!short_jmp && t[stub + 7] != 0xE9) return std::unexpected(kImage);
            const int64_t entry = int64_t(stub) + (short_jmp ? 9 + disp(stub + 8, 1) : 12 + disp(stub + 8, 4));
            if (pool < 0 || uint64_t(pool) >= ro.len || entry < int64_t(stub) + 9 || uint64_t(entry) >= text.len || entry % 64 != 0) {
                return std::unexpected(kImage);
            }
            x.pool = size_t(pool);
            x.entry = size_t(entry);
        }
        x.cert_digest = sha256(rec);
    } else {
        return std::unexpected(kCert);
    }
    if (x.code_len > kExecTextMax || x.entry >= x.code_len) return std::unexpected(kImage);
    // The canonical capability gate opens every unit that reaches the host: whatever the record says, such code is no pure unit.
    static constexpr uint8_t kGate[16] = {0x48, 0x83, 0xEC, 0x28, 0xFF, 0x15, 0x06, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3, 0x90};
    const uint8_t* code = img.data() + x.code_off;
    for (size_t o = 0; o + kCapGateBytes <= x.code_len; o += 8) {
        if (std::memcmp(code + o, kGate, sizeof(kGate)) == 0) return std::unexpected(kCert);
    }
    x.code_sha = sha256(std::span<const uint8_t>(code, x.code_len));
    const bool a = digest_equal(x.code_sha.data(), claimed.data()), b = digest_equal(x.code_sha.data(), expect),
               c = digest_equal(x.cert_digest.data(), expect + 32);
    if (!(int(a) & int(b) & int(c))) return std::unexpected("cap.exec_digest");
    return x;
}

// =====================================================================================
// exec: the sealed mapping and the call
// =====================================================================================
// What the entry stub loads and stores. The stack words are copied to [rsp, rsp + 128): a Win64 callee finds its home space in
// words 0..3 and arguments 4..11 behind it, a System V callee its first memory argument in word 0.
struct ExecCall {
    uint64_t entry = 0, r10 = 0;
    uint64_t gpr[6] = {};  // rdi, rsi, rdx, rcx, r8, r9
    uint64_t xmm[8] = {};  // the low lanes of xmm0..7 (Windows: xmm0..3, the others belong to the caller)
    uint64_t stack[16] = {};
    uint64_t rax = 0, xmm0 = 0;
};
static_assert(sizeof(ExecCall) == 272 && offsetof(ExecCall, gpr) == 16 && offsetof(ExecCall, xmm) == 64 && offsetof(ExecCall, stack) == 128 &&
              offsetof(ExecCall, rax) == 256 && offsetof(ExecCall, xmm0) == 264);

}  // namespace jot::cap_detail

#ifndef _WIN32
extern "C" void jot_exec_enter(jot::cap_detail::ExecCall* call);
asm(R"(
    .pushsection .text.jot_exec_enter,"axG",@progbits,jot_exec_enter,comdat
    .weak jot_exec_enter
    .type jot_exec_enter, @function
    .p2align 4
jot_exec_enter:
    endbr64
    push %rbp
    mov %rsp, %rbp
    push %rbx
    push %rsi
    push %rdi
    push %r12
    sub $128, %rsp
    mov %rdi, %rbx
    lea 128(%rbx), %rsi
    mov %rsp, %rdi
    mov $16, %ecx
    cld
    rep movsq
    movq 64(%rbx), %xmm0
    movq 72(%rbx), %xmm1
    movq 80(%rbx), %xmm2
    movq 88(%rbx), %xmm3
    movq 96(%rbx), %xmm4
    movq 104(%rbx), %xmm5
    movq 112(%rbx), %xmm6
    movq 120(%rbx), %xmm7
    mov 16(%rbx), %rdi
    mov 24(%rbx), %rsi
    mov 32(%rbx), %rdx
    mov 40(%rbx), %rcx
    mov 48(%rbx), %r8
    mov 56(%rbx), %r9
    mov 8(%rbx), %r10
    lfence
    call *(%rbx)
    mov %rax, 256(%rbx)
    movq %xmm0, 264(%rbx)
    vzeroupper
    add $128, %rsp
    pop %r12
    pop %rdi
    pop %rsi
    pop %rbx
    pop %rbp
    ret
    .size jot_exec_enter, .-jot_exec_enter
    .popsection
)");
#endif

namespace jot::cap_detail {

#ifdef _WIN32
// The Windows form of the stub above (the argument in rcx, no xmm4..7), in a private page sealed read+execute once.
inline void (*exec_stub())(ExecCall*) {
    static void (*const fn)(ExecCall*) = []() -> void (*)(ExecCall*) {
        static constexpr uint8_t kCode[] = {
            0x55, 0x48, 0x89, 0xE5, 0x53, 0x56, 0x57, 0x41, 0x54, 0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00, 0x48, 0x89, 0xCB, 0x48, 0x8D,
            0xB3, 0x80, 0x00, 0x00, 0x00, 0x48, 0x89, 0xE7, 0xB9, 0x10, 0x00, 0x00, 0x00, 0xFC, 0xF3, 0x48, 0xA5, 0xF3, 0x0F, 0x7E, 0x43,
            0x40, 0xF3, 0x0F, 0x7E, 0x4B, 0x48, 0xF3, 0x0F, 0x7E, 0x53, 0x50, 0xF3, 0x0F, 0x7E, 0x5B, 0x58, 0x48, 0x8B, 0x7B, 0x10, 0x48,
            0x8B, 0x73, 0x18, 0x48, 0x8B, 0x53, 0x20, 0x48, 0x8B, 0x4B, 0x28, 0x4C, 0x8B, 0x43, 0x30, 0x4C, 0x8B, 0x4B, 0x38, 0x4C, 0x8B,
            0x53, 0x08, 0x0F, 0xAE, 0xE8, 0xFF, 0x13, 0x48, 0x89, 0x83, 0x00, 0x01, 0x00, 0x00, 0x66, 0x0F, 0xD6, 0x83, 0x08, 0x01, 0x00,
            0x00, 0xC5, 0xF8, 0x77, 0x48, 0x81, 0xC4, 0x80, 0x00, 0x00, 0x00, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0x5D, 0xC3};
        void* mem = VirtualAlloc(nullptr, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (mem == nullptr) return nullptr;
        std::memset(mem, 0xCC, 4096);
        std::memcpy(mem, kCode, sizeof(kCode));
        DWORD old = 0;
        if (!VirtualProtect(mem, 4096, PAGE_EXECUTE_READ, &old) || !FlushInstructionCache(GetCurrentProcess(), mem, sizeof(kCode))) {
            VirtualFree(mem, 0, MEM_RELEASE);
            return nullptr;
        }
        return reinterpret_cast<void (*)(ExecCall*)>(mem);
    }();
    return fn;
}
inline bool exec_enter(ExecCall& c) {
    if (exec_stub() == nullptr) return false;
    exec_stub()(&c);
    return true;
}
#else
inline bool exec_enter(ExecCall& c) {
    jot_exec_enter(&c);
    return true;
}
#endif

// One loaded library: [guard][code][guard][rodata][guard] in one reservation.
struct ExecModule {
    uint8_t* base = nullptr;  // the reservation, nullptr: free
    size_t reserved = 0;
    uint64_t entry = 0, ro = 0, pool = 0;
    bool stage1 = false, sysv = false;
    uint64_t gen = 1;

    void unload() noexcept {
        if (base == nullptr) return;
#ifdef _WIN32
        VirtualFree(base, 0, MEM_RELEASE);
#else
        ::munmap(base, reserved);
#endif
        *this = ExecModule{.gen = gen + 1};
    }
    bool holds(uint64_t a) const noexcept { return a >= uint64_t(uintptr_t(base)) && a - uint64_t(uintptr_t(base)) < reserved; }
};

// Maps a checked image into the free slot `m` (its generation is kept). The digest is computed again over the private copy, so
// the bytes that become executable are the bytes that were compared.
inline const char* map_exec_image(std::span<const uint8_t> img, const ExecImage& x, ExecModule& m) noexcept {
#ifdef _WIN32
    if (x.sysv) return "cap.exec_image";  // System V code does not touch the stack page by page nor keep rsi, rdi, xmm6..15
#endif
    constexpr size_t page = 4096;
    const size_t code = (x.code_len + page - 1) & ~(page - 1), ro = (x.ro_len + page - 1) & ~(page - 1), total = code + ro + 3 * page;
#ifdef _WIN32
    auto* base = static_cast<uint8_t*>(VirtualAlloc(nullptr, total, MEM_RESERVE, PAGE_NOACCESS));
    if (base == nullptr) return "cap.out_of_memory";
    uint8_t *cp = base + page, *rp = cp + code + page;
    const auto drop = [&](const char* why) {
        VirtualFree(base, 0, MEM_RELEASE);
        return why;
    };
    if (!VirtualAlloc(cp, code, MEM_COMMIT, PAGE_READWRITE) || !VirtualAlloc(rp, ro, MEM_COMMIT, PAGE_READWRITE)) return drop("cap.out_of_memory");
#else
    void* r = ::mmap(nullptr, total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (r == MAP_FAILED) return "cap.out_of_memory";
    auto* base = static_cast<uint8_t*>(r);
    uint8_t *cp = base + page, *rp = cp + code + page;
    const auto drop = [&](const char* why) {
        ::munmap(base, total);
        return why;
    };
    if (::mprotect(cp, code, PROT_READ | PROT_WRITE) != 0 || ::mprotect(rp, ro, PROT_READ | PROT_WRITE) != 0) return drop("cap.out_of_memory");
#endif
    std::memset(cp + x.code_len, 0xCC, code - x.code_len);
    std::memcpy(cp, img.data() + x.code_off, x.code_len);
    std::memcpy(rp, img.data() + x.ro_off, x.ro_len);
    if (!digest_equal(sha256(std::span<const uint8_t>(cp, x.code_len)).data(), x.code_sha.data())) return drop("cap.exec_digest");
#ifdef _WIN32
    DWORD old = 0;
    if (!VirtualProtect(cp, code, PAGE_EXECUTE_READ, &old) || !VirtualProtect(rp, ro, PAGE_READONLY, &old) ||
        !FlushInstructionCache(GetCurrentProcess(), cp, code)) {
        return drop("cap.io_error");
    }
    MEMORY_BASIC_INFORMATION mi{};
    if (VirtualQuery(cp, &mi, sizeof(mi)) != sizeof(mi) || mi.State != MEM_COMMIT || mi.Protect != PAGE_EXECUTE_READ || mi.RegionSize < code) {
        return drop("cap.io_error");
    }
#else
    if (::mprotect(cp, code, PROT_READ | PROT_EXEC) != 0 || ::mprotect(rp, ro, PROT_READ) != 0) return drop("cap.io_error");
#endif
    m = ExecModule{base, total, uint64_t(uintptr_t(cp)) + x.entry, uint64_t(uintptr_t(rp)), uint64_t(uintptr_t(rp)) + x.pool, x.stage1, x.sysv, m.gen};
    return nullptr;
}

// =====================================================================================
// proc
// =====================================================================================
// "a\0b\0" or "a\0b" -> {"a", "b"}; "" -> {}; "\0" -> {""}
inline std::vector<std::string> split_pack(std::string_view p) {
    std::vector<std::string> out;
    for (size_t at = 0; at < p.size();) {
        const size_t e = std::min(p.find('\0', at), p.size());
        out.emplace_back(p.substr(at, e - at));
        at = e + 1;
    }
    return out;
}
// One argument the way the C runtime of the child splits its command line again: always quoted, a run of backslashes doubled
// exactly when a quote follows it. No command interpreter ever sees the line.
inline void quote_arg(std::string& line, std::string_view a) {
    line += '"';
    size_t slashes = 0;
    for (const char c : a) {
        if (c == '"') line.append(slashes + 1, '\\');
        slashes = c == '\\' ? slashes + 1 : 0;
        line += c;
    }
    line.append(slashes, '\\');
    line += '"';
}
// CreateProcess hands a .bat / .cmd file to cmd.exe: such a program would be a shell.
inline bool is_batch_name(std::string_view exe) noexcept {
    while (!exe.empty() && (exe.back() == ' ' || exe.back() == '.')) exe.remove_suffix(1);
    if (exe.size() < 4 || exe[exe.size() - 4] != '.') return false;
    char e[3];
    for (size_t i = 0; i < 3; ++i) e[i] = char(exe[exe.size() - 3 + i] | 0x20);
    return std::string_view(e, 3) == "bat" || std::string_view(e, 3) == "cmd";
}

class ChildProc {
public:
#ifdef _WIN32
    using Pipe = HANDLE;
    static inline const Pipe kNoPipe = nullptr;
#else
    using Pipe = int;
    static constexpr Pipe kNoPipe = -1;
#endif
    bool used = false;
    uint64_t gen = 1;

    ChildProc() = default;
    ChildProc(const ChildProc&) = delete;
    ChildProc& operator=(const ChildProc&) = delete;
    ~ChildProc() { close(); }

    // nullptr: started. `env`: nullopt inherits the parent's environment.
    const char* spawn(const std::string& exe, const std::vector<std::string>& args, const std::optional<std::vector<std::string>>& env);
    // cap.proc_wait's non-blocking half: has the child ended (and been reaped)?
    bool ended() noexcept;
    uint32_t exit_code() const noexcept { return code_; }
    void kill() noexcept;
    void close() noexcept;
    void close_stdin() noexcept { drop(in_); }
    bool stdin_open() const noexcept { return in_ != kNoPipe; }
    // The caller has read the end of the stream: cap.proc_io's poll no longer reports it as ready, a read is the end again.
    void end_stream(int s) noexcept { drop(stream(s)); }
    bool stream_open(int s) const noexcept { return (s == 1 ? out_ : err_) != kNoPipe; }

    // stream 1 stdout, 2 stderr. Data to read (> 0), end of stream (kEof), nothing yet (0)
    static constexpr int64_t kEof = -1, kError = -2;
    int64_t readable(int stream, int wait_ms) noexcept;
    int64_t read(int stream, uint8_t* to, uint64_t len) noexcept;  // after readable() > 0
    // bytes accepted without waiting (0: the pipe is full), kError: the child no longer reads
    int64_t write(const uint8_t* from, uint64_t len) noexcept;

private:
    static void drop(Pipe& p) noexcept {
        if (p == kNoPipe) return;
#ifdef _WIN32
        CloseHandle(p);
#else
        ::close(p);
#endif
        p = kNoPipe;
    }
    Pipe& stream(int s) noexcept { return s == 1 ? out_ : err_; }
    Pipe in_ = kNoPipe, out_ = kNoPipe, err_ = kNoPipe;
    bool ended_ = false;
    uint32_t code_ = 0;
#ifdef _WIN32
    HANDLE proc_ = nullptr;
#else
    pid_t pid_ = -1;
#endif
};

inline void ChildProc::close() noexcept {
    if (!used) return;
    drop(in_);
    kill();
    drop(out_);
    drop(err_);
#ifdef _WIN32
    if (proc_ != nullptr) CloseHandle(proc_);
    proc_ = nullptr;
#endif
    used = false;
    ended_ = false;
    code_ = 0;
    ++gen;
}

#ifdef _WIN32
inline const char* ChildProc::spawn(const std::string& exe, const std::vector<std::string>& args, const std::optional<std::vector<std::string>>& env) {
    if (exe.empty() || exe.find('"') != std::string::npos) return "cap.proc_args";
    auto to_wide = [](std::string_view s) -> std::optional<std::wstring> {
        if (s.empty()) return std::wstring{};
        const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
        if (n <= 0) return std::nullopt;
        std::wstring out(size_t(n), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), out.data(), n);
        return out;
    };
    // v0.5.0 (P-2) + v0.5.1 (F-1): support .cmd/.bat launch via COMSPEC / cmd.exe /c with CreateProcessW (UTF-8 -> UTF-16)
    // Reject cmd.exe shell metacharacters (& | < > ^ % ! " ( ) \r \n) to prevent command injection and env expansion.
    auto has_cmd_meta = [](std::string_view s, bool allow_parens) noexcept -> bool {
        for (char ch : s) {
            if (ch == '&' || ch == '|' || ch == '<' || ch == '>' || ch == '^' ||
                ch == '%' || ch == '!' || ch == '"' || ch == '\r' || ch == '\n' || ch == '\0') return true;
            if (!allow_parens && (ch == '(' || ch == ')')) return true;
        }
        return false;
    };
    std::string launch_exe = exe;
    std::string line;
    if (is_batch_name(exe)) {
        if (has_cmd_meta(exe, true)) return "cap.proc_args";
        for (const std::string& a : args) {
            if (has_cmd_meta(a, false)) return "cap.proc_args";
        }
        wchar_t wcomspec[512]{};
        const DWORD cn = GetEnvironmentVariableW(L"COMSPEC", wcomspec, DWORD(std::size(wcomspec)));
        if (cn > 0 && cn < std::size(wcomspec)) {
            const int u8n = WideCharToMultiByte(CP_UTF8, 0, wcomspec, int(cn), nullptr, 0, nullptr, nullptr);
            if (u8n > 0) {
                launch_exe.resize(size_t(u8n));
                WideCharToMultiByte(CP_UTF8, 0, wcomspec, int(cn), launch_exe.data(), u8n, nullptr, nullptr);
            } else {
                launch_exe = "C:\\Windows\\System32\\cmd.exe";
            }
        } else {
            launch_exe = "C:\\Windows\\System32\\cmd.exe";
        }
        line = "cmd.exe /c \"";
        quote_arg(line, exe);
        for (const std::string& a : args) {
            line += ' ';
            quote_arg(line, a);
        }
        line += '"';
    } else {
        quote_arg(line, exe);
        for (const std::string& a : args) {
            line += ' ';
            quote_arg(line, a);
        }
    }
    if (line.size() >= kProcCmdMax) return "cap.proc_args";
    const auto wexe = to_wide(launch_exe);
    auto wline = to_wide(line);
    if (!wexe || !wline) return "cap.proc_args";
    std::wstring wblock;
    if (env) {
        for (const std::string& e : *env) {
            auto we = to_wide(e);
            if (!we) return "cap.proc_args";
            wblock.append(*we);
            wblock.push_back(L'\0');
        }
        if (wblock.empty()) wblock.push_back(L'\0');
        wblock.push_back(L'\0');
    }
    Pipe theirs[3] = {}, ours[3] = {};
    const auto undo = [&](const char* why) {
        const DWORD e = GetLastError();
        for (int i = 0; i < 3; ++i) {
            drop(theirs[i]);
            drop(ours[i]);
        }
        SetLastError(e);
        return why;
    };
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    for (int i = 0; i < 3; ++i) {
        HANDLE r = nullptr, w = nullptr;
        if (!CreatePipe(&r, &w, &sa, 65536)) return undo("cap.io_error");
        theirs[i] = i == 0 ? r : w;
        ours[i] = i == 0 ? w : r;
        if (!SetHandleInformation(ours[i], HANDLE_FLAG_INHERIT, 0)) return undo("cap.io_error");
    }
    DWORD mode = PIPE_READMODE_BYTE | PIPE_NOWAIT;  // cap.proc_io's timeout also bounds a write to a child that does not read
    if (!SetNamedPipeHandleState(ours[0], &mode, nullptr, nullptr)) return undo("cap.io_error");
    // only the three standard handles are inherited, whatever else this process holds
    SIZE_T n = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &n);
    std::vector<uint8_t> store(n);
    auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(store.data());
    if (!InitializeProcThreadAttributeList(list, 1, 0, &n)) return undo("cap.io_error");
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = theirs[0];
    si.StartupInfo.hStdOutput = theirs[1];
    si.StartupInfo.hStdError = theirs[2];
    si.lpAttributeList = list;
    PROCESS_INFORMATION pi{};
    const DWORD cflags = EXTENDED_STARTUPINFO_PRESENT | (env ? CREATE_UNICODE_ENVIRONMENT : 0u);
    const BOOL ok = UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, theirs, sizeof(theirs), nullptr, nullptr) &&
                    CreateProcessW(wexe->c_str(), wline->data(), nullptr, nullptr, TRUE, cflags,
                                   env ? static_cast<LPVOID>(wblock.data()) : nullptr, nullptr, &si.StartupInfo, &pi);
    const DWORD e = GetLastError();
    DeleteProcThreadAttributeList(list);
    SetLastError(e);
    if (!ok) return undo("cap.io_error");
    CloseHandle(pi.hThread);
    for (Pipe& p : theirs) drop(p);
    in_ = ours[0];
    out_ = ours[1];
    err_ = ours[2];
    proc_ = pi.hProcess;
    ended_ = false;
    code_ = 0;
    used = true;
    return nullptr;
}
inline bool ChildProc::ended() noexcept {
    if (ended_) return true;
    if (WaitForSingleObject(proc_, 0) != WAIT_OBJECT_0) return false;
    DWORD c = 0;
    GetExitCodeProcess(proc_, &c);
    code_ = c;
    return ended_ = true;
}
inline void ChildProc::kill() noexcept {
    if (ended()) return;
    TerminateProcess(proc_, kProcKillCode);
    WaitForSingleObject(proc_, INFINITE);
    (void)ended();
}
inline int64_t ChildProc::readable(int s, int wait_ms) noexcept {
    Pipe& p = stream(s);
    if (p == kNoPipe) return kEof;
    DWORD n = 0;
    if (!PeekNamedPipe(p, nullptr, 0, nullptr, &n, nullptr)) {
        if (GetLastError() != ERROR_BROKEN_PIPE) return kError;
        SetLastError(0);
        return kEof;
    }
    if (n == 0 && wait_ms > 0) {
        for (int spin = 0; spin < 64 && n == 0; ++spin) {
            SwitchToThread();
            if (!PeekNamedPipe(p, nullptr, 0, nullptr, &n, nullptr)) {
                if (GetLastError() != ERROR_BROKEN_PIPE) return kError;
                SetLastError(0);
                return kEof;
            }
        }
        if (n == 0) Sleep(1);
    }
    return int64_t(n);
}
inline int64_t ChildProc::read(int s, uint8_t* to, uint64_t len) noexcept {
    DWORD n = 0;
    return ReadFile(stream(s), to, DWORD(std::min<uint64_t>(len, 1u << 20)), &n, nullptr) ? int64_t(n) : kError;
}
inline int64_t ChildProc::write(const uint8_t* from, uint64_t len) noexcept {
    // a pipe in PIPE_NOWAIT mode takes a write whole or not at all: smaller pieces fill what is left of its buffer
    for (uint64_t part = std::min<uint64_t>(len, 65536); part != 0; part /= 2) {
        DWORD n = 0;
        if (!WriteFile(in_, from, DWORD(part), &n, nullptr)) return kError;
        if (n != 0) return int64_t(n);
    }
    return 0;
}
#else
inline const char* ChildProc::spawn(const std::string& exe, const std::vector<std::string>& args, const std::optional<std::vector<std::string>>& env) {
    // everything that allocates happens before fork()
    std::vector<char*> argv{const_cast<char*>(exe.c_str())}, envv;
    for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    if (env) {
        for (const std::string& e : *env) envv.push_back(const_cast<char*>(e.c_str()));
        envv.push_back(nullptr);
    }
    int p[4][2] = {{-1, -1}, {-1, -1}, {-1, -1}, {-1, -1}};  // stdin, stdout, stderr, the errno of a failed execve
    const auto undo = [&](int e) {
        for (auto& q : p) {
            for (int& f : q) drop(f);
        }
        errno = e;
        return "cap.io_error";
    };
    for (auto& q : p) {
        if (::pipe2(q, O_CLOEXEC) != 0) return undo(errno);
    }
    if (::fcntl(p[0][1], F_SETFL, O_NONBLOCK) != 0) return undo(errno);
    const pid_t pid = ::fork();
    if (pid < 0) return undo(errno);
    if (pid == 0) {
        // the three ends first move above 2 (the parent may run without standard streams), then onto 0, 1, 2
        int fd[3] = {p[0][0], p[1][1], p[2][1]};
        const int report = ::fcntl(p[3][1], F_DUPFD_CLOEXEC, 3);
        for (int& f : fd) f = ::fcntl(f, F_DUPFD_CLOEXEC, 3);
        bool ok = true;
        for (int i = 0; i < 3; ++i) ok = ok && ::dup2(fd[i], i) == i;
        if (ok) {
            struct sigaction sa;
            std::memset(&sa, 0, sizeof(sa));
            sa.sa_handler = SIG_DFL;
            ::sigaction(SIGPIPE, &sa, nullptr);
            sigset_t none;
            sigemptyset(&none);
            ::sigprocmask(SIG_SETMASK, &none, nullptr);
            ::execve(exe.c_str(), argv.data(), env ? envv.data() : environ);
        }
        const int e = errno;
        [[maybe_unused]] const ssize_t w = ::write(report, &e, sizeof(e));
        ::_exit(127);
    }
    for (int f : {0, 1, 2, 3}) drop(p[f][f == 0 ? 0 : 1]);
    int e = 0;
    ssize_t got = 0;
    do got = ::read(p[3][0], &e, sizeof(e));
    while (got < 0 && errno == EINTR);
    if (got > 0) {
        while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
        }
        return undo(e);
    }
    drop(p[3][0]);
    in_ = p[0][1];
    out_ = p[1][0];
    err_ = p[2][0];
    pid_ = pid;
    ended_ = false;
    code_ = 0;
    used = true;
    return nullptr;
}
inline bool ChildProc::ended() noexcept {
    if (ended_) return true;
    int st = 0;
    const pid_t r = ::waitpid(pid_, &st, WNOHANG);
    if (r == 0 || (r < 0 && errno == EINTR)) return false;
    code_ = r < 0 ? 0u : WIFSIGNALED(st) ? 128u + uint32_t(WTERMSIG(st)) : uint32_t(WEXITSTATUS(st));
    return ended_ = true;
}
inline void ChildProc::kill() noexcept {
    if (ended()) return;
    ::kill(pid_, SIGKILL);
    int st = 0;
    pid_t r = 0;
    do r = ::waitpid(pid_, &st, 0);
    while (r < 0 && errno == EINTR);
    code_ = r > 0 && WIFEXITED(st) ? uint32_t(WEXITSTATUS(st)) : kProcKillCode;
    ended_ = true;
}
inline int64_t ChildProc::readable(int s, int wait_ms) noexcept {
    Pipe& p = stream(s);
    if (p == kNoPipe) return kEof;
    pollfd q{p, POLLIN, 0};
    const int r = ::poll(&q, 1, wait_ms);
    if (r < 0) return errno == EINTR ? 0 : kError;
    if (r == 0) return 0;
    return (q.revents & POLLIN) != 0 ? 1 : kEof;
}
inline int64_t ChildProc::read(int s, uint8_t* to, uint64_t len) noexcept {
    ssize_t r = 0;
    do r = ::read(stream(s), to, size_t(std::min<uint64_t>(len, 1u << 20)));
    while (r < 0 && errno == EINTR);
    return r < 0 ? kError : int64_t(r);
}
inline int64_t ChildProc::write(const uint8_t* from, uint64_t len) noexcept {
    // a write to a pipe nobody reads raises SIGPIPE: it is kept from this thread and taken back when this write caused it
    sigset_t pipe, old, pending;
    sigemptyset(&pipe);
    sigaddset(&pipe, SIGPIPE);
    ::sigpending(&pending);
    const bool had = sigismember(&pending, SIGPIPE) == 1;
    ::pthread_sigmask(SIG_BLOCK, &pipe, &old);
    ssize_t r = 0;
    do r = ::write(in_, from, size_t(std::min<uint64_t>(len, 1u << 20)));
    while (r < 0 && errno == EINTR);
    const int e = errno;
    if (r < 0 && e == EPIPE && !had) {
        const timespec none{};
        while (::sigtimedwait(&pipe, nullptr, &none) < 0 && errno == EINTR) {
        }
    }
    ::pthread_sigmask(SIG_SETMASK, &old, nullptr);
    errno = e;
    return r >= 0 ? int64_t(r) : e == EAGAIN ? 0 : kError;
}
#endif

}  // namespace jot::cap_detail
