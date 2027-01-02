// jot_aot_emit.hpp -- Phase 2.5 Slice 2.5A: standalone zero-dependency AOT native emitter (namespace jot::aot)
//
// Turns ONE verified pure unit (its verified machine code + certificate digests) into a native artifact that plain
// C / C++ / Rust code loads or links with zero jot runtime, zero LLVM and zero external assembler / linker:
//
//   Format::CoffObj  Windows x86-64 relocatable COFF .obj   (IMAGE_FILE_MACHINE_AMD64)      -> link.exe / cl.exe / lld-link
//   Format::PeDll    Windows x86-64 PE32+ .dll              (LoadLibraryW + GetProcAddress)   -> no linker at all
//   Format::ElfObj   Linux ELF64 ET_REL .o                  (EM_X86_64 or EM_AARCH64)         -> gcc / clang / ld
//   Format::ElfSo    Linux ELF64 ET_DYN .so                 (EM_X86_64, dlopen + dlsym)       -> no linker at all
//
// and, Phase S1, one verified x86-64 unit (pure or @cap.grant(...)) into a complete program:
//
//   Format::PeExe    Windows x86-64 PE32+ console .exe      (kernel32.dll imports only)       -> run it
//   Format::ElfExe   Linux static-PIE ELF64 ET_DYN          (raw syscalls, no PT_INTERP)      -> run it
//
// and, Phase 4.9B, one verified freestanding unit (@cap.grant out of serial / irq / mmio, or none) into a bootable image:
//
//   Format::ElfKernel  bare-metal x86-64 ELF64 ET_EXEC      (PVH + Multiboot2, jot_kernel_emit.hpp) -> qemu -kernel
//
// plus emit_c_header() (C23 / C++23) and emit_rust_ffi() (Rust 2024 `unsafe extern "C"`) bindings whose @type layouts
// are re-derived from parse_and_verify_types() and pinned with static assertions on size, alignment and every offset.
//
// ---- the AOT C-ABI wrapper thunk (x86-64) ----------------------------------------------------------------------------
// A verified pure unit is entered exactly like ffi_call_wave_generic enters it: the @axiom parameters bound by
// abi.reg_graph in(<p>=>rcx|rdx|r8) in those registers (raw 64-bit argument bits: zero-extended unsigned / bool,
// sign-extended signed, f32 bits in the low dword, f64 bits), every parameter mirrored in KernelCtx::arg[i],
// r9 = &KernelCtx (or &kRodata for `rodata=>r9`), KernelCtx::rodata = &kRodata, KernelCtx::watchdog_flag = a read-only
// zero qword, rsp 16-byte aligned with 32 bytes of Win64 shadow space. The public symbol jot_<unit> is a tiny
// deterministic thunk at .text offset 0 (offset 16 in a .dll, after DllMain) that builds exactly that state from the
// platform C ABI and calls the byte-identical verified body __jot_body_<unit> (64-byte aligned right after it):
//
//     push rbp ; mov rbp, rsp ; sub rsp, 384 ; and rsp, -64       64-byte aligned frame: [rsp+0,32) shadow space,
//                                                                 [rsp+64,384) alignas(64) KernelCtx (320 B)
//     vxorps xmmZ ; 10 x vmovaps [rsp+64+32k], ymmZ               KernelCtx{} (Z = 4 on Win64, 8 on SysV: never an
//                                                                 argument register, never a Win64 non-volatile)
//     lea rax, [rip+kRodata]   ; mov [rsp+64], rax                ctx.rodata         (RIP-relative: PIC, no fixups)
//     lea rax, [rip+zero_qword]; mov [rsp+128], rax               ctx.watchdog_flag
//     lea rax, [rip+const_pool]; mov [rsp+376], rax               ctx.const_pool     (only units with @const tables: the
//                                                                                     pool is 64-byte aligned .rodata)
//     per parameter i: rax <- C-ABI location, normalized to the  ctx.arg[i]         (movzx / movsx / movsxd / mov r32,
//       declared width ; mov [rsp+72+8i], rax                                         vmovd / vmovq for f32 / f64)
//     mov rcx|rdx|r8, [rsp+72+8i] (bound) / xor (unbound)         abi.reg_graph registers
//     lea r9, [rsp+64]  |  lea r9, [rip+kRodata]                  ctx=>r9 | rodata=>r9
//     call __jot_body_<unit> ; <normalize rax to the result width> ; vzeroupper ; mov rsp, rbp ; pop rbp ; ret
//
//   Win64 (CoffObj, PeDll): positional slots: p0..p3 in rcx/rdx/r8/r9 or xmm0..xmm3, p4..p6 at [entry rsp+40+8(k-4)].
//   SysV  (ElfObj, ElfSo):  integer / pointer class in rdi rsi rdx rcx r8 r9 then the stack, f32 / f64 class in
//                           xmm0..xmm7 (independent counters). The verified body preserves every Win64 non-volatile,
//                           a superset of the SysV callee-saved set (rbx rbp r12..r15); the thunk itself touches only
//                           SysV-volatile registers plus rbp (pushed), so plain Linux C calls jot_<unit> with no ms_abi.
// The thunk never writes outside its own frame; the KernelCtx it hands the unit is fresh for every call (reentrant,
// thread-safe). The caller owns the IR preconditions the generic gate checks at run time (region lengths / alignment /
// disjointness, fp.mode MXCSR state): emit_c_header() / emit_rust_ffi() list them next to the prototype.
//
// ---- ARM64 (ElfObj only) -----------------------------------------------------------------------------------------
// Verified ARM64 units are AAPCS64 leaves (x0..x7 integer / pointer, s0..s7 / d0..d7 floating point, in @axiom order with
// independent counters), so jot_<unit> IS the 64-byte aligned verified code: no thunk, no relocation.
//
// ---- standalone executables (PeExe, ElfExe; docs/PHASE_S1_SPEC.md) -------------------------------------------------
// .text = _start + [__jot_cap_dispatch] + the byte-identical verified body; jot_aot_exe_runtime.hpp assembles the first two.
// No caller supplies arguments, so make_exe_plan() accepts only units whose every @axiom parameter _start can provide:
// region_mut<T, K> of constant length, and region_mut<T, Cap> + Cap:u64 under req arena.reserve_va(R, max_bytes = B, ..)
// (Cap = B / sizeof(T)). Each `req` of the @axiom must hold for those values; an unknown one is refused. The only bytes
// of the verified code that differ in the image are the 8-byte __jot_cap_gate slot: the address of __jot_cap_dispatch
// (PeExe: one IMAGE_REL_BASED_DIR64 relocation; ElfExe: _start completes it, the file holds the address for load base 0).
// Library formats and FFI headers stay pure-unit only.
//
// Phase 4.6B hardening: ElfExe is a static PIE without relocations, so the kernel loads it at a random address; ElfSo carries
// PT_GNU_RELRO over .dynamic and DF_BIND_NOW; the PeExe IAT lies in read-only .rdata, and PeExe / PeDll set NO_SEH.
//
// ---- provenance ----------------------------------------------------------------------------------------------------
// Every artifact embeds a deterministic ASCII record (".jotcert" on PE / COFF, SHT_NOTE ".note.jot.cert" owner "JOT"
// on ELF) carrying the schemas, unit, symbol, arch, format, ir_root, sha256_code, cert_digest, code size and the record's
// own SHA-256, and exports the 32-byte digests as jot_<unit>_cert_digest / jot_<unit>_ir_root. The emitter refuses an
// unverified unit (aot.unverified_unit), any @cap.grant capability in a library format (aot.requires_pure_unit) and code
// whose SHA-256 is not the certified sha256_code (aot.code_digest_mismatch). Output is a pure function of the input (zero
// timestamps). The record of an executable also names its granted_caps.
//
// ---- Phase 4.2: --format ptx ------------------------------------------------------------------------------------------
// emit_ptx() compiles a GPU-native @wave unit (gpu.block in @topology) or a 1D-parallel pure CPU unit (cross-ISA lowering)
// with compile_ptx_unit(), which certifies the PTX with the independent JOT-PTX-CERT/1 TCB, and returns the artifact text:
// six `// JOT-PTX-CERT/1 ...` provenance lines (unit, target, block, insts / regs / shared_B / bank_way / barrier
// uniformity / WCET, sha256_ptx, cert_digest, ir_root) followed by exactly the certified PTX bytes, re-checked against
// sha256_ptx before return (aot.ptx_digest_mismatch). Deterministic: a pure function of the IR and the target.
#pragma once

#include "jot_aot_exe_runtime.hpp"
#ifndef JOT_GENESIS_ONLY
#include "jot_ptx_compiler.hpp"
#endif
#include "jot_tcb.hpp"
#include "jot_x64_encoder.hpp"  // Phase 4.7C: ProvenanceEntry (.jotmap)

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace jot::aot {

enum class Format : uint8_t { CoffObj, PeDll, ElfObj, ElfSo, PeExe, ElfExe, ElfKernel };
enum class Arch : uint8_t { X86_64, Arm64 };

inline constexpr const char* format_name(Format f) noexcept {
    switch (f) {
        case Format::CoffObj: return "coff";
        case Format::PeDll: return "dll";
        case Format::ElfObj: return "elf-obj";
        case Format::ElfSo: return "elf-so";
        case Format::PeExe: return "pe-exe";
        case Format::ElfExe: return "elf-exe";
        case Format::ElfKernel: return "elf-kernel";
    }
    return "?";
}
// A standalone program (Phase S1), not a library artifact.
inline constexpr bool is_exe(Format f) noexcept { return f == Format::PeExe || f == Format::ElfExe; }
// A bootable freestanding image (Phase 4.9B).
inline constexpr bool is_kernel(Format f) noexcept { return f == Format::ElfKernel; }
inline constexpr const char* arch_name(Arch a) noexcept { return a == Arch::Arm64 ? "arm64" : "x86_64"; }

inline std::optional<Format> parse_format(std::string_view s) noexcept {
    for (Format f : {Format::CoffObj, Format::PeDll, Format::ElfObj, Format::ElfSo, Format::PeExe, Format::ElfExe, Format::ElfKernel}) {
        if (s == format_name(f)) return f;
    }
    return std::nullopt;
}
inline std::optional<Arch> parse_arch(std::string_view s) noexcept {
    if (s == "x86_64" || s == "x64" || s == "amd64") return Arch::X86_64;
    if (s == "arm64" || s == "aarch64") return Arch::Arm64;
    return std::nullopt;
}

inline constexpr std::string_view kAotRecordSchema = "JOT-AOT/1";

struct EmitInput {
    Arch arch = Arch::X86_64;
    std::string unit_name;             // public C symbol: "jot_" + unit_name
    const UnitIR* ir = nullptr;        // the verified IR (required by the headers; Merkle-checked when present)
    IrContract contract;               // verify_ir(*ir).contract
    std::span<const uint8_t> code;     // the verified machine code (x86-64 Win64-ABI unit or AAPCS64 ARM64 unit)
    Digest ir_root{};                  // merkle_root(*ir) == certificate sha256_ir
    Digest sha256_code{};              // certificate sha256_code (re-checked against `code`)
    Digest cert_digest{};              // certificate cert_digest
    std::string cert_schema;           // e.g. "JOT-CERT/6" or "JOT-ARM64-TCB/1"
    std::string hybrid_schema;         // optional, e.g. "JOT-HYBRID/8"
    bool verified = false;             // the caller's verdict: every required verifier passed for exactly these bytes
    // Phase S1 (executables only): the certificate's __jot_cap_gate facts, re-checked against `code`
    bool uses_cap_gate = false;        // `code` ends with the canonical 24-byte gate
    size_t cap_slot_offset = 0;        // offset of its 8-byte (zero) slot: code.size() - 8
    // Phase 4.4 (executables only): runtime quotas (jot build --max-io-ops / --max-io-mb / --max-alloc-mb; UINT64_MAX: none)
    uint64_t exe_max_io_ops = exe::kMaxIoOps;
    uint64_t exe_max_io_bytes = exe::kMaxIoBytes;
    uint64_t exe_max_alloc_bytes = exe::kMaxAllocBytes;
    // Phase 4.4B (executables only): the certificate's cap.parallel_for worker table (worker id order), each row's span
    // offset taken from the certificate's fn_spans; becomes kParallelTable in .rodata
    std::vector<exe::ParallelRow> parallel{};
    // v0.5.0 (P-3, executables only): user @fn offsets (relative to verified body start) for cap.ffi_callback_addr(user_fn)
    std::vector<uint32_t> ffi_cb_offsets{};
    // Phase 4.6R (executables only): the certificate's worst-case stack bytes below the unit's return address
    // (call_graph_max_stack); the stack window of cap.* buffers in a unit that uses local.buf
    uint32_t max_stack_bytes = 0;
    // Phase 4.6B (executables only): the restrictions the program enforces on itself (jot build --sandbox / ...)
    exe::ExePolicy exe_policy{};
    // v0.5.1 (M-2): optional profile-driven silicon provenance (--cpu native / --silicon-profile <host.json>; empty = portable default)
    std::string silicon_profile{};
};

struct EmitResult {
    std::vector<uint8_t> bytes;
    std::string symbol_name;           // "jot_<unit>"
    std::vector<std::string> exports;  // jot_<unit>, jot_<unit>_cert_digest, jot_<unit>_ir_root
    size_t text_bytes = 0;             // .text (thunk + body [+ DllMain])
    size_t rodata_bytes = 0;           // .rdata / .rodata (kRodata, zero qword, digests [, export directory])
    size_t cert_bytes = 0;             // .jotcert / .note.jot.cert section bytes
};

namespace detail {

inline constexpr size_t align_up(size_t v, size_t a) noexcept { return (v + a - 1) / a * a; }

// Little-endian byte builder.
struct Bytes {
    std::vector<uint8_t> v;
    size_t size() const noexcept { return v.size(); }
    void u8(uint64_t x) { v.push_back(uint8_t(x & 0xFFu)); }
    void u16(uint64_t x) {
        u8(x);
        u8(x >> 8);
    }
    void u32(uint64_t x) {
        for (unsigned i = 0; i < 4; ++i) u8(x >> (8 * i));
    }
    void u64(uint64_t x) {
        for (unsigned i = 0; i < 8; ++i) u8(x >> (8 * i));
    }
    void raw(std::span<const uint8_t> s) { v.insert(v.end(), s.begin(), s.end()); }
    void raw(std::initializer_list<uint8_t> s) { v.insert(v.end(), s.begin(), s.end()); }
    void str(std::string_view s) {
        for (char c : s) v.push_back(uint8_t(c));
    }
    void zeros(size_t n) { v.insert(v.end(), n, uint8_t(0)); }
    void pad_to(size_t off, uint8_t fill = 0) {
        if (v.size() < off) v.insert(v.end(), off - v.size(), fill);
    }
    void align(size_t a, uint8_t fill = 0) { pad_to(align_up(v.size(), a), fill); }
    void put16(size_t at, uint64_t x) {
        for (unsigned i = 0; i < 2; ++i) v[at + i] = uint8_t((x >> (8 * i)) & 0xFFu);
    }
    void put32(size_t at, uint64_t x) {
        for (unsigned i = 0; i < 4; ++i) v[at + i] = uint8_t((x >> (8 * i)) & 0xFFu);
    }
    void put64(size_t at, uint64_t x) {
        for (unsigned i = 0; i < 8; ++i) v[at + i] = uint8_t((x >> (8 * i)) & 0xFFu);
    }
};

// String table with deduplication (ELF .strtab / .dynstr / .shstrtab: leading NUL; COFF: 4-byte size prefix).
struct StrTab {
    std::string data;
    std::map<std::string, uint32_t, std::less<>> index;
    explicit StrTab(size_t prefix) : data(prefix, '\0') {}
    uint32_t add(std::string_view s) {
        if (auto it = index.find(s); it != index.end()) return it->second;
        const uint32_t off = uint32_t(data.size());
        data.append(s);
        data.push_back('\0');
        index.emplace(std::string(s), off);
        return off;
    }
};

inline bool is_c_ident(std::string_view s) noexcept {
    if (s.empty() || s.size() > 200) return false;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        const bool alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
        if (!alpha && !(i > 0 && c >= '0' && c <= '9')) return false;
    }
    return true;
}

// ---- the validated calling plan ---------------------------------------------------------------------------------------
enum class PClass : uint8_t { Int, F32, F64 };

struct ParamPlan {
    std::string name;
    std::string type_text;
    PClass cls = PClass::Int;
    ScalarTy norm = ScalarTy::U64;  // width / signedness of the raw argument bits (regions: 64-bit pointer)
    bool is_region = false;
    bool is_mut = false;
    std::string elem_type;          // region element type text
    int8_t in_gpr = -1;             // Win64 entry register (1 rcx, 2 rdx, 8 r8) or -1 (KernelCtx only)
};

struct Plan {
    IrContract contract;            // verify_ir(*in.ir).contract (re-derived; never the caller's copy)
    std::string sym, body_sym, cert_sym, root_sym, rodata_sym, zero_sym, pool_sym;
    std::vector<ParamPlan> params;
    bool ret_void = true;
    ScalarTy ret = ScalarTy::U64;
    bool r9_rodata = false;         // abi.reg_graph in(rodata=>r9): r9 = &kRodata instead of &KernelCtx
};

template <class... A>
inline std::unexpected<std::string> err(std::string_view code, std::format_string<A...> f, A&&... a) {
    return std::unexpected(std::format("{}: {}", code, std::format(f, std::forward<A>(a)...)));
}

// Templates whose abi.reg_graph is the generic KernelCtx entry (rcx / rdx / r8 + ctx|rodata => r9): the thunk enters
// them exactly like a uop.lower(wave_ssa) unit. Every other template (FilterCtx, GemmMicroCtx, probes) is refused.
inline bool kernel_ctx_template(std::string_view t) noexcept {
    return t == "dot_f32.fma4x8.masked_tail" || t == "axpy_f32.aot_regime_nt";
}

// "<prefix><decimal>" with a non-empty decimal suffix and nothing else (no spaces, no comment delimiters).
inline bool is_versioned_schema(std::string_view s, std::string_view prefix) noexcept {
    if (!s.starts_with(prefix) || s.size() == prefix.size() || s.size() > prefix.size() + 6) return false;
    for (char ch : s.substr(prefix.size())) {
        if (ch < '0' || ch > '9') return false;
    }
    return true;
}

// The hybrid schema a standalone executable requires (PHASE_S1_SPEC section 2.1): older verifiers did not check the
// capability gate it seals.
inline constexpr std::string_view kExeHybridSchema = "JOT-HYBRID/8";
#ifdef JOT_GENESIS_ONLY
// Phase 4.10D: the bootstrap seed contains no hybrid verifier, and every record it writes says so. It emits nothing else.
inline constexpr std::string_view kGenesisSchema = "JOT-GENESIS/0";
#endif

// The certificate schema must be the one the target architecture's TCB mints, and x86-64 artifacts additionally carry
// the JOT-HYBRID/<n> provenance of the 3-tier hybrid verifier (ARM64 artifacts carry none or a well-formed one).
inline std::expected<void, std::string> check_schemas(const EmitInput& in, bool exe) {
    if (in.cert_schema.empty()) return err("aot.missing_cert_schema", "cert_schema is empty");
    if (in.arch == Arch::X86_64) {
        if (in.cert_schema != kCertSchema) {
            return err("aot.cert_schema_mismatch", "x86-64 artifacts carry {} certificates (got a different certificate schema)", kCertSchema);
        }
        if (in.hybrid_schema.empty()) {
            return err("aot.missing_hybrid_schema", "x86-64 artifacts require the JOT-HYBRID/<n> provenance of the hybrid verifier");
        }
    } else {
        if (in.cert_schema != "JOT-ARM64-CERT/1" && in.cert_schema != "JOT-ARM64-CERT/2") {
            return err("aot.cert_schema_mismatch", "ARM64 artifacts carry JOT-ARM64-CERT/1 or /2 certificates (got a different schema)");
        }
    }
#ifdef JOT_GENESIS_ONLY
    if (exe && in.arch == Arch::X86_64 && in.hybrid_schema == "JOT-GENESIS/0") return {};
    return err("aot.hybrid_schema_mismatch", "jot_genesis records {} and nothing else (got {})", kGenesisSchema, in.hybrid_schema);
#else
    if (!in.hybrid_schema.empty() && !is_versioned_schema(in.hybrid_schema, "JOT-HYBRID/")) {
        return err("aot.bad_schema", "hybrid_schema is not of the form JOT-HYBRID/<n>");
    }
    if (exe && in.arch == Arch::X86_64 && in.hybrid_schema != kExeHybridSchema) {
        return err("aot.hybrid_schema_mismatch", "standalone executables require the current {} provenance (got {})", kExeHybridSchema, in.hybrid_schema);
    }
    return {};
#endif
}

// `exe`: the checks make_exe_plan() shares; it allows capabilities and names its own ABI refusals.
inline std::expected<Plan, std::string> make_plan(const EmitInput& in, bool exe = false) {
    if (in.arch != Arch::X86_64 && in.arch != Arch::Arm64) {
        return err("aot.bad_arch", "architecture value {} is neither x86_64 nor arm64", unsigned(in.arch));
    }
    if (!in.verified) return err("aot.unverified_unit", "'{}' is not a verified unit: refusing to emit an artifact", in.unit_name);
    // The contract is never trusted as given: it is re-derived from the IR it claims to describe, and every field the
    // emitter consumes (signature, return ABI, capability mask, register bindings, preconditions) comes from that
    // re-derivation. A caller-edited contract (return type, cleared granted_caps, ...) is refused.
    if (in.ir == nullptr) return err("aot.missing_ir", "the emitter re-derives the unit's contract from its IR: IR is required");
    IrCheckResult fresh = verify_ir(*in.ir);
    if (!fresh.ok) {
        const std::string first = fresh.diagnostics.empty() ? std::string("?") : fresh.diagnostics.front().code;
        return err("aot.unverified_ir", "'{}': verify_ir rejects the attached IR ({})", in.unit_name, first);
    }
    if (!same_contract(fresh.contract, in.contract) || fresh.contract.unit != in.contract.unit) {
        return err("aot.contract_mismatch", "'{}': the supplied IrContract differs from verify_ir(ir).contract", in.unit_name);
    }
    Plan P;
    P.contract = std::move(fresh.contract);
    const IrContract& c = P.contract;
    if (!exe && c.granted_caps != 0) {
        return err("aot.requires_pure_unit", "'{}' is @cap.grant({}): standalone AOT artifacts carry pure @cap.grant(none) units only",
                   in.unit_name, cap_mask_text(c.granted_caps));
    }
    if (!is_c_ident(in.unit_name)) return err("aot.bad_unit_name", "'{}' is not a C identifier", in.unit_name);
    if (!c.unit.empty() && c.unit != in.unit_name) {
        return err("aot.unit_mismatch", "unit_name '{}' != verified @unit '{}'", in.unit_name, c.unit);
    }
    if (in.code.empty()) return err("aot.empty_code", "'{}' has no machine code", in.unit_name);
    if (in.code.size() > (size_t(1) << 26)) return err("aot.code_too_large", "{} B of code", in.code.size());
    if (sha256(in.code) != in.sha256_code) {
        return err("aot.code_digest_mismatch", "SHA-256 of the {} code bytes {} != certified sha256_code {}", in.code.size(),
                   to_hex(sha256(in.code)), to_hex(in.sha256_code));
    }
    if (in.ir_root == Digest{}) return err("aot.missing_ir_root", "ir_root is all-zero");
    if (in.cert_digest == Digest{}) return err("aot.missing_cert_digest", "cert_digest is all-zero");
    if (c.ir_hash != Digest{} && c.ir_hash != in.ir_root) {
        return err("aot.ir_root_mismatch", "IrContract was derived from IR {} != ir_root {}", to_hex(c.ir_hash), to_hex(in.ir_root));
    }
    if (in.ir != nullptr && merkle_root(*in.ir) != in.ir_root) {
        return err("aot.ir_root_mismatch", "merkle_root(ir) {} != ir_root {}", to_hex(merkle_root(*in.ir)), to_hex(in.ir_root));
    }
    for (char ch : in.cert_schema + in.hybrid_schema) {
        if (ch < 0x20 || ch > 0x7e) return err("aot.bad_schema", "schema strings are single-line printable ASCII");
    }
    if (auto s = check_schemas(in, exe); !s) return std::unexpected(s.error());
    if (c.params.size() > abi::kKernelCtxMaxArgs) {
        return err("aot.too_many_params", "{} parameters (KernelCtx carries at most {})", c.params.size(), abi::kKernelCtxMaxArgs);
    }

    P.sym = "jot_" + in.unit_name;
    P.body_sym = "__jot_body_" + in.unit_name;
    P.cert_sym = P.sym + "_cert_digest";
    P.root_sym = P.sym + "_ir_root";
    P.rodata_sym = "__jot_rodata_" + in.unit_name;
    P.zero_sym = "__jot_zero_qword_" + in.unit_name;
    P.pool_sym = "__jot_const_pool_" + in.unit_name;
    if (c.ret_type == "void") {
        P.ret_void = true;
    } else if (auto r = parse_scalar(c.ret_type)) {
        P.ret_void = false;
        P.ret = *r;
    } else {
        return err(exe ? "aot.exe_bad_return_type" : "aot.unsupported_abi", "result type '{}' is neither void nor a scalar", c.ret_type);
    }
    std::set<std::string> names;
    for (const auto& p : c.params) {
        if (!is_c_ident(p.name) || !names.insert(p.name).second) return err("aot.bad_param", "parameter '{}' is not a unique C identifier", p.name);
        ParamPlan q;
        q.name = p.name;
        q.type_text = p.type_text;
        q.in_gpr = p.in_gpr;
        if (p.is_region) {
            if (p.is_sealed || p.is_index) {
                return err(exe ? "aot.exe_requires_self_provisioned_params" : "aot.unsupported_abi",
                           "'{}' is a sealed index region: it is only entered through the host's sealed-matrix gate", p.name);
            }
            q.is_region = true;
            q.is_mut = p.is_mut;
            q.elem_type = p.elem_type;
            q.cls = PClass::Int;
            q.norm = ScalarTy::U64;
        } else {
            q.norm = p.scalar;
            q.cls = p.scalar == ScalarTy::F32 ? PClass::F32 : p.scalar == ScalarTy::F64 ? PClass::F64 : PClass::Int;
        }
        P.params.push_back(std::move(q));
    }

    if (in.arch == Arch::X86_64) {
        if (!c.uop_template.empty()) {
            if (!kernel_ctx_template(c.uop_template)) {
                return err("aot.unsupported_abi", "uop.template({}) has no generic KernelCtx entry (only uop.lower(wave_ssa) units and the "
                           "KernelCtx-ABI templates dot_f32.fma4x8.masked_tail / axpy_f32.aot_regime_nt are emitted)", c.uop_template);
            }
        } else if (c.lowering != "wave_ssa") {
            return err("aot.unsupported_abi", "'{}' is neither uop.lower(wave_ssa) nor a KernelCtx-ABI template", in.unit_name);
        }
        if (c.ctx_gpr >= 0 && c.ctx_gpr != 9) return err("aot.unsupported_abi", "abi.reg_graph binds ctx to a register other than r9");
        if (c.rodata_gpr >= 0 && c.rodata_gpr != 9) return err("aot.unsupported_abi", "abi.reg_graph binds rodata to a register other than r9");
        if (c.ctx_gpr == 9 && c.rodata_gpr == 9) return err("aot.unsupported_abi", "abi.reg_graph binds both ctx and rodata to r9");
        P.r9_rodata = c.rodata_gpr == 9;
        bool used[16] = {};
        for (const auto& q : P.params) {
            if (q.in_gpr < 0) continue;
            if ((q.in_gpr != 1 && q.in_gpr != 2 && q.in_gpr != 8) || used[size_t(q.in_gpr)]) {
                return err("aot.unsupported_abi", "abi.reg_graph in({}=>..) is not one distinct Win64 argument register rcx / rdx / r8", q.name);
            }
            used[size_t(q.in_gpr)] = true;
        }
    } else {
        if (in.code.size() % 4 != 0) return err("aot.bad_code", "ARM64 code size {} is not a multiple of 4", in.code.size());
        size_t ni = 0, nf = 0;
        for (const auto& q : P.params) (q.cls == PClass::Int ? ni : nf) += 1;
        if (ni > 8 || nf > 8) return err("aot.unsupported_abi", "AAPCS64 register arguments exhausted ({} integer, {} FP)", ni, nf);
    }
    return P;
}

// ---- Phase S1: the standalone entry contract (PHASE_S1_SPEC section 2) ------------------------------------------------
inline constexpr uint64_t kMaxRegionBytes = uint64_t(1) << 30;
inline constexpr std::string_view kSelfProvisioned = "aot.exe_requires_self_provisioned_params";
using Capacities = std::map<std::string, uint64_t, std::less<>>;  // capacity parameter -> the value _start gives it

struct ExePlan {
    Plan plan;
    exe::ExeConfig cfg;
};

// Every `req` of the @axiom must hold for what _start provides: page-aligned, zeroed, pairwise disjoint and exclusively
// owned regions, and the scalar values in `caps`. verify_ir() lets an unknown requirement through, the plan does not.
// proof.zero_alloc and proof.wcet_cycles are properties of the code the TCB certified; only a kernel image takes such a unit.
inline std::expected<void, std::string> check_exe_reqs(const UnitIR& ir, const Capacities& caps, bool kernel) {
    const Directive* ax = ir.find("axiom");
    if (ax == nullptr) return err("aot.unverified_ir", "no @axiom");
    const auto value = [&](std::string_view e) -> std::optional<uint64_t> {
        e = tcb_detail::trim(e);
        if (const auto it = caps.find(e); it != caps.end()) return it->second;
        return tcb_detail::eval_size_bound(e);
    };
    for (const Stmt& s : ax->body) {
        std::string_view h = tcb_detail::trim(s.head);
        if (!h.starts_with("req ")) continue;
        h = tcb_detail::trim(h.substr(4));
        const size_t open = h.find('(');
        const std::string_view name = h.substr(0, open);
        // make_exe_plan() checks alignment, reservation and pow2 from the contract; disjointness and borrows hold for
        // separate fresh mappings
        if (name == "proof.align" || name == "arena.reserve_va" || name == "proof.pow2" || name == "region.disjoint" || name == "region.disjoint_all" ||
            name == "proof.borrow" || (kernel && (name == "proof.zero_alloc" || name == "proof.wcet_cycles"))) {
            continue;
        }
        const std::string_view a = name == "proof.size" && h.back() == ')' ? h.substr(open + 1, h.size() - open - 2) : std::string_view{};
        const size_t op = a.find_first_of("<>");
        if (op == std::string_view::npos) return err(kSelfProvisioned, "_start cannot establish 'req {}'", h);
        const bool eq = op + 1 < a.size() && a[op + 1] == '=';
        const auto l = value(a.substr(0, op)), r = value(a.substr(op + (eq ? 2 : 1)));
        if (!l || !r || !(a[op] == '<' ? (eq ? *l <= *r : *l < *r) : (eq ? *l >= *r : *l > *r))) {
            return err(kSelfProvisioned, "'req {}' does not hold for the values _start provides", h);
        }
    }
    return {};
}

// `kernel` (Phase 4.9B): the image provides the same entry state and Ring-0 HAL instead of an operating system.
inline std::expected<ExePlan, std::string> make_exe_plan(const EmitInput& in, bool kernel = false) {
    const uint32_t freestanding = in.contract.granted_caps & kFreestandingCapsMask;
    if (!kernel && freestanding != 0) {
        return err("aot.freestanding_caps", "'{}' is @cap.grant({}): {} exist(s) in a bare-metal image only (--format elf-kernel)", in.unit_name,
                   cap_mask_text(in.contract.granted_caps), cap_mask_text(freestanding));
    }
    if (in.arch == Arch::Arm64) {
        // Phase 4.2.5: an ARM64 executable carries a pure unit; its only runtime services are _start's own mmap /
        // mprotect / exit_group through __jot_cap_dispatch (no capability gate, no KernelCtx)
        if (in.uses_cap_gate || in.cap_slot_offset != 0 || in.contract.granted_caps != 0) {
            return err("aot.unsupported_format", "--arch arm64 executables carry pure @cap.grant(none) units only (capability programs are x86-64 only)");
        }
    } else if (in.arch != Arch::X86_64) {
        return err("aot.unsupported_format", "standalone executables are x86-64 or arm64");
    }
    auto base = make_plan(in, /*exe=*/true);
    if (!base) return std::unexpected(base.error());
    ExePlan X;
    X.plan = std::move(*base);
    const IrContract& c = X.plan.contract;
    exe::ExeConfig& cfg = X.cfg;

    if (!X.plan.ret_void && scalar_is_float(X.plan.ret)) {
        return err("aot.exe_bad_return_type", "'{}' returns {}: a process exit status needs void, bool or an integer", in.unit_name, c.ret_type);
    }
    // __jot_cap_gate: present exactly when an I/O capability is granted, canonical, last, with an unfilled slot
    const bool needs_gate = (c.granted_caps & kIoCapsMask) != 0;
    if (needs_gate != in.uses_cap_gate) {
        return err("aot.cap_gate_mismatch", "'{}' is @cap.grant({}) but uses_cap_gate is {}", in.unit_name, cap_mask_text(c.granted_caps),
                   in.uses_cap_gate);
    }
    if (needs_gate) {
        if (in.code.size() < kCapGateBytes || in.cap_slot_offset != in.code.size() - 8 ||
            !tcb_detail::cap_gate_bytes_ok(in.code.last(kCapGateBytes))) {
            return err("aot.cap_gate_mismatch", "the {} B of code do not end with the canonical __jot_cap_gate (slot at {})", in.code.size(),
                       in.cap_slot_offset);
        }
        if (X.plan.r9_rodata) return err("aot.unsupported_abi", "a capability unit needs r9 = &KernelCtx");
    } else if (in.cap_slot_offset != 0) {
        return err("aot.cap_gate_mismatch", "cap_slot_offset {} without a __jot_cap_gate", in.cap_slot_offset);
    }

    Capacities caps;
    for (size_t i = 0; i < c.params.size(); ++i) {
        const auto& p = c.params[i];
        if (!p.is_region) continue;
        if (!p.is_mut) return err(kSelfProvisioned, "'{}: {}' is read-only: _start has no contents for it", p.name, p.type_text);
        if (p.elem_size == 0) return err(kSelfProvisioned, "'{}: {}' has no element size", p.name, p.type_text);
        const auto ar = std::find_if(c.arena_reqs.begin(), c.arena_reqs.end(), [&](const auto& r) { return r.param_index == i; });
        const bool arena = ar != c.arena_reqs.end();
        const std::string_view len = tcb_detail::trim(p.len_expr);
        uint64_t bytes = 0;
        if (const auto k = tcb_detail::parse_uint(len)) {
            if (*k == 0 || *k > kMaxRegionBytes / p.elem_size) {
                return err(kSelfProvisioned, "'{}: {}' is not between 1 B and 1 GiB", p.name, p.type_text);
            }
            bytes = *k * p.elem_size;
            if (arena && bytes > ar->max_bytes) {
                return err(kSelfProvisioned, "'{}: {}' exceeds its arena.reserve_va max_bytes = {}", p.name, p.type_text, ar->max_bytes);
            }
        } else {
            const auto cap = std::find_if(c.params.begin(), c.params.end(), [&](const auto& q) { return !q.is_region && q.name == len; });
            if (cap == c.params.end() || cap->type_text != "u64" || !arena) {
                return err(kSelfProvisioned, "'{0}: {1}' needs a constant length, or a u64 capacity parameter and req arena.reserve_va({0}, ..)",
                           p.name, p.type_text);
            }
            bytes = ar->max_bytes;
            const uint64_t n = bytes / p.elem_size;
            if (n == 0 || bytes > kMaxRegionBytes || bytes % p.elem_size != 0) {
                return err(kSelfProvisioned, "'{}: {}': max_bytes = {} is no whole number of elements up to 1 GiB", p.name, p.type_text, bytes);
            }
            const auto [it, fresh] = caps.emplace(cap->name, n);
            if (!fresh && it->second != n) return err(kSelfProvisioned, "capacity '{}' would be both {} and {}", cap->name, it->second, n);
        }
        if (p.req_align > 4096 || (arena && ar->align > 4096)) {
            return err(kSelfProvisioned, "'{}' requires more than page alignment", p.name);
        }
        cfg.regions.push_back({uint8_t(i), bytes});
    }
    if (cfg.regions.size() > abi::kKernelCtxMaxRegions) return err(kSelfProvisioned, "more than {} regions", abi::kKernelCtxMaxRegions);
    for (size_t i = 0; i < c.params.size(); ++i) {
        const auto& p = c.params[i];
        if (p.is_region) continue;
        const auto it = caps.find(p.name);
        if (it == caps.end()) {
            return err(kSelfProvisioned, "scalar '{}: {}' is not the capacity of an arena.reserve_va region", p.name, p.type_text);
        }
        cfg.scalars.push_back({uint8_t(i), it->second});
    }
    for (uint8_t pi : c.pow2_params) {
        const auto it = pi < c.params.size() ? caps.find(c.params[pi].name) : caps.end();
        if (it == caps.end() || !std::has_single_bit(it->second)) {
            return err(kSelfProvisioned, "req proof.pow2 does not hold for the capacity _start provides");
        }
    }
    if (auto r = check_exe_reqs(*in.ir, caps, kernel); !r) return std::unexpected(r.error());

    for (size_t i = 0; i < X.plan.params.size() && in.arch == Arch::X86_64; ++i) {  // make_plan: distinct registers out of rcx / rdx / r8
        switch (X.plan.params[i].in_gpr) {
            case 1: cfg.rcx_arg = int8_t(i); break;
            case 2: cfg.rdx_arg = int8_t(i); break;
            case 8: cfg.r8_arg = int8_t(i); break;
            default: break;
        }
    }
    cfg.granted_caps = c.granted_caps;
    cfg.uses_cap_gate = needs_gate;
    if (needs_gate && (c.local_bytes != 0 || std::any_of(c.fns.begin(), c.fns.end(), [](const auto& f) { return f.local_bytes != 0; }))) {
        if (in.max_stack_bytes == 0 || in.max_stack_bytes > kCallGraphMaxStackLocal) {
            return err("aot.stack_bound", "'{}' uses local.buf but its certificate bounds the stack by {} B", in.unit_name, in.max_stack_bytes);
        }
        cfg.local_stack_bytes = in.max_stack_bytes;
    }
    // Phase 4.4A: the operations 9..54 and (Phase 4.10C) 64..71 the unit uses (each one's capability is granted: verify_ir / the
    // TCB checked it)
    if (needs_gate && in.ir != nullptr) {
        std::string host_only_op;
        const auto walk = [&](auto&& self, const std::vector<Stmt>& body) -> void {
            for (const Stmt& stmt : body) {
                for (const tcb_detail::CapOpUse& u : tcb_detail::find_cap_ops(stmt.head)) {
                    const CapOpInfo* o = cap_op_info(u.name);
                    if (o == nullptr || (o->bits & c.granted_caps) == 0) continue;
                    if (o->id == kOpHalBlkRw) {
                        cfg.hal_ops_v024 |= 1u;
                        continue;
                    }
                    if (o->id == kOpHalFbBlit) {
                        cfg.hal_ops_v024 |= 2u;
                        continue;
                    }
                    if (o->id == kOpHalNetTx || o->id == kOpHalNetRx) {
                        cfg.hal_ops_v024 |= 4u;
                        continue;
                    }
                    if (o->id == kOpHalInputPoll) {
                        cfg.hal_ops_v024 |= 8u;
                        continue;
                    }
                    if (!cap_op_needs_ext_ctx(o->id)) continue;
                    if (o->id >= kOpWinOpen && o->id <= kOpWinAudioWrite) {
                        cfg.ext_ops_v038 |= uint64_t(1) << (o->id - kOpWinOpen);
                        continue;
                    }
                    if (o->id >= kOpMmapOpenRo && o->id <= kOpAtomicCas) {
                        cfg.ext_ops_v016 |= uint64_t(1) << (o->id - kOpMmapOpenRo);
                        continue;
                    }
                    if (o->id >= kOpIoRingOpen && o->id <= kOpIoRingSubmitFixedWrite) {
                        cfg.ext_ops_v033 |= uint64_t(1) << (o->id - kOpIoRingOpen);
                        continue;
                    }
                    if (o->id >= kOpFfiOpen && o->id <= kOpGpuUnload) {
                        cfg.ext_ops_v048 |= uint64_t(1) << (o->id - kOpFfiOpen);
                        continue;
                    }
                    if (o->id >= kOpGpuInfo && o->id <= kOpGpuDispatchPtx) {
                        cfg.ext_ops_v048 |= uint64_t(1) << (16u + (o->id - kOpGpuInfo));
                        continue;
                    }
                    if (o->id > kCapOpAotHiLast) {
                        if (host_only_op.empty()) host_only_op = std::string(o->name);
                        continue;
                    }
                    (o->id < kCapOpHiMin ? cfg.ext_ops : cfg.ext_ops_hi) |= uint64_t(1) << (o->id & 63);
                }
                self(self, stmt.body);
            }
        };
        for (const Directive& d : in.ir->directives) walk(walk, d.body);
        if (!host_only_op.empty()) {
            return err("aot.host_only_cap", "'{}' uses cap.{} (hosted-only capability; run via 'jot run')", in.unit_name, host_only_op);
        }
        // the dispatchers of 64..71 and 77..82 work on the state of an extended image and record failures for cap.last_error
        if (cfg.ext_ops_hi != 0 || cfg.ext_ops_v016 != 0 || cfg.ext_ops_v033 != 0 || cfg.ext_ops_v038 != 0 || cfg.ext_ops_v048 != 0)
            cfg.ext_ops |= uint64_t(1) << kOpLastError;
    }
    // Phase 4.4B: kParallelTable rows must name verified helper spans inside the body
    if (in.parallel.size() > kParallelMaxWorkers) return err("aot.parallel_table", "{} cap.parallel_for workers (max {})", in.parallel.size(), kParallelMaxWorkers);
    for (const exe::ParallelRow& r : in.parallel) {
        if (r.offset == 0 || r.offset >= in.code.size() || r.in_bytes == 0 || r.out_bytes == 0) {
            return err("aot.parallel_table", "a cap.parallel_for worker row (offset {}, {} B in, {} B out) is not a verified helper span",
                       r.offset, r.in_bytes, r.out_bytes);
        }
    }
    if (((cfg.ext_ops >> kOpParallelFor) & 1u) != 0 && in.parallel.empty()) {
        return err("aot.parallel_table", "'{}' uses cap.parallel_for but the certificate has no worker table", in.unit_name);
    }
    cfg.parallel = in.parallel;
    if (in.ffi_cb_offsets.size() > kFfiUserCbMax) {
        return err("aot.ffi_callbacks", "{} user FFI callbacks (max {})", in.ffi_cb_offsets.size(), kFfiUserCbMax);
    }
    for (uint32_t off : in.ffi_cb_offsets) {
        if (off == 0 || off >= in.code.size()) {
            return err("aot.ffi_callbacks", "user FFI callback offset {} is not a verified helper span", off);
        }
    }
    cfg.ffi_cb_offsets = in.ffi_cb_offsets;
    cfg.max_io_ops = in.exe_max_io_ops;
    cfg.max_io_bytes = in.exe_max_io_bytes;
    cfg.max_alloc_bytes = in.exe_max_alloc_bytes;
    cfg.policy = in.exe_policy;
    const auto text = [](std::string_view s) { return !s.empty() && s.size() < exe::kMaxPathBytes && s.find('\0') == s.npos; };
    if (!cfg.policy.sandbox_root.empty() && !text(cfg.policy.sandbox_root)) return err("aot.exe_policy", "the sandbox root is not a path of at most 4095 bytes");
    if (cfg.policy.env_allow) {
        for (const std::string& name : *cfg.policy.env_allow) {
            if (!text(name) || name.find('=') != name.npos) return err("aot.exe_policy", "'{}' is not an environment variable name", name);
        }
    }
    if (cfg.policy.max_parallel_threads > kParallelMaxThreads) {
        return err("aot.exe_policy", "at most {} parallel threads ({} requested)", kParallelMaxThreads, cfg.policy.max_parallel_threads);
    }
    // Phase 4.10C: neither a child process nor loaded native code is confined by the paths, sockets and quotas of an ExePolicy
    if (cfg.policy.any() && (c.granted_caps & kUnconfinableCapsMask) != 0) {
        return err("aot.exe_policy", "'{}' is @cap.grant({}): {} cannot be confined by --sandbox or another executable policy", in.unit_name,
                   cap_mask_text(c.granted_caps), cap_mask_text(c.granted_caps & kUnconfinableCapsMask));
    }
    if (cfg.policy.any() && !needs_gate) return err("aot.exe_policy", "'{}' uses no capability a policy could restrict", in.unit_name);
    cfg.r9_rodata = X.plan.r9_rodata;
    cfg.ret_void = X.plan.ret_void;
    cfg.ret = X.plan.ret;
    return X;
}

#ifndef JOT_GENESIS_ONLY
// ---- x86-64 thunk encoder ---------------------------------------------------------------------------------------------
enum Gpr : int { RAX = 0, RCX = 1, RDX = 2, RBX = 3, RSP = 4, RBP = 5, RSI = 6, RDI = 7, R8 = 8, R9 = 9 };
enum class RoTarget : uint8_t { Rodata, Zero, ConstPool };

struct RipFixup {
    size_t at = 0;  // offset of the disp32 field inside .text (the next instruction starts at at + 4)
    RoTarget target = RoTarget::Rodata;
};

struct TextImage {
    std::vector<uint8_t> bytes;
    size_t thunk_off = 0, thunk_size = 0, body_off = 0;
    std::vector<RipFixup> fixups;
};

inline constexpr int32_t kCtxOff = 64;            // KernelCtx at [rsp + 64] (rsp 64-byte aligned)
inline constexpr uint32_t kThunkFrame = 384;      // sub rsp, 384 ; and rsp, -64  =>  ctx end <= rbp
inline constexpr uint32_t kThunkFrameExt = 448;   // Phase 4.3: 8..12 parameters -- the 384-byte KernelCtxExt
static_assert(kCtxOff + sizeof(abi::KernelCtx) <= kThunkFrame);
static_assert(kCtxOff + sizeof(abi::KernelCtxExt) <= kThunkFrameExt);
static_assert(sizeof(abi::KernelCtx) % 32 == 0 && sizeof(abi::KernelCtxExt) % 32 == 0);

struct X64 {
    Bytes& b;
    void rex(bool w, int reg, int rm, bool force) {
        const uint8_t r = uint8_t(0x40u | (w ? 8u : 0u) | ((reg & 8) ? 4u : 0u) | ((rm & 8) ? 1u : 0u));
        if (r != 0x40u || force) b.u8(r);
    }
    void modrm_rr(int reg, int rm) { b.u8(0xC0u | (unsigned(reg & 7) << 3) | unsigned(rm & 7)); }
    // rax <- src register, normalized to the raw argument / result bits of `t`.
    void rax_from(ScalarTy t, int src) {
        switch (t) {
            case ScalarTy::Bool:
            case ScalarTy::U8:  // movzx eax, src8 (REX for spl..dil)
                rex(false, RAX, src, src >= 4);
                b.raw({0x0F, 0xB6});
                modrm_rr(RAX, src);
                break;
            case ScalarTy::U16:  // movzx eax, src16
                rex(false, RAX, src, false);
                b.raw({0x0F, 0xB7});
                modrm_rr(RAX, src);
                break;
            case ScalarTy::U32:
            case ScalarTy::F32:  // mov eax, src32 (zero-extends)
                rex(false, RAX, src, false);
                b.u8(0x8B);
                modrm_rr(RAX, src);
                break;
            case ScalarTy::I8:  // movsx rax, src8
                rex(true, RAX, src, false);
                b.raw({0x0F, 0xBE});
                modrm_rr(RAX, src);
                break;
            case ScalarTy::I16:  // movsx rax, src16
                rex(true, RAX, src, false);
                b.raw({0x0F, 0xBF});
                modrm_rr(RAX, src);
                break;
            case ScalarTy::I32:  // movsxd rax, src32
                rex(true, RAX, src, false);
                b.u8(0x63);
                modrm_rr(RAX, src);
                break;
            case ScalarTy::I64:
            case ScalarTy::U64:
            case ScalarTy::F64:  // mov rax, src
                if (src != RAX) {
                    rex(true, RAX, src, false);
                    b.u8(0x8B);
                    modrm_rr(RAX, src);
                }
                break;
        }
    }
    void store_rsp_rax(int32_t d) {  // mov [rsp + d32], rax
        b.raw({0x48, 0x89, 0x84, 0x24});
        b.u32(uint32_t(d));
    }
    void load_reg_rsp(int r, int32_t d) {  // mov r64, [rsp + d32]
        rex(true, r, RSP, false);
        b.u8(0x8B);
        b.u8(0x84u | (unsigned(r & 7) << 3));
        b.u8(0x24);
        b.u32(uint32_t(d));
    }
    void load_rax_rbp(int32_t d8) {  // mov rax, [rbp + d8]
        b.raw({0x48, 0x8B, 0x45});
        b.u8(uint64_t(uint32_t(d8)));
    }
    void xor_r32(int r) {  // xor r32, r32 (zero-extends)
        rex(false, r, r, false);
        b.u8(0x31);
        modrm_rr(r, r);
    }
    void vmovd_eax_xmm(int x) { b.raw({0xC5, 0xF9, 0x7E, uint8_t(0xC0u | (unsigned(x & 7) << 3))}); }        // vmovd eax, xmmX
    void vmovq_rax_xmm(int x) { b.raw({0xC4, 0xE1, 0xF9, 0x7E, uint8_t(0xC0u | (unsigned(x & 7) << 3))}); }  // vmovq rax, xmmX
    size_t lea_rip(int r) {  // lea r64, [rip + disp32]; returns the disp32 offset
        rex(true, r, 0, false);
        b.u8(0x8D);
        b.u8(0x05u | (unsigned(r & 7) << 3));
        const size_t at = b.size();
        b.u32(0);
        return at;
    }
};

// Builds the whole x86-64 .text: [DllMain] + jot_<unit> thunk + int3 padding + 64B-aligned verified body.
inline TextImage build_text_x64(const Plan& P, std::span<const uint8_t> code, bool sysv, bool with_dllmain) {
    TextImage T;
    Bytes b;
    X64 x{b};
    if (with_dllmain) {
        b.raw({0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3});  // DllMain: mov eax, 1 ; ret  (TRUE for every reason)
        b.align(16, 0xCC);
    }
    T.thunk_off = b.size();
    auto fix = [&](size_t at, RoTarget t) { T.fixups.push_back(RipFixup{at, t}); };

    // prologue: 64-byte aligned frame
    b.raw({0x55});                                    // push rbp
    b.raw({0x48, 0x89, 0xE5});                        // mov rbp, rsp
    const size_t ctx_bytes = abi::kernel_ctx_bytes(P.params.size());
    b.raw({0x48, 0x81, 0xEC});                        // sub rsp, imm32
    b.u32(ctx_bytes > sizeof(abi::KernelCtx) ? kThunkFrameExt : kThunkFrame);
    b.raw({0x48, 0x83, 0xE4, 0xC0});                  // and rsp, -64
    // KernelCtx{} : 10 x 32-byte stores of a zero ymm that is neither an argument register nor a Win64 non-volatile
    if (sysv) {
        b.raw({0xC4, 0x41, 0x38, 0x57, 0xC0});        // vxorps xmm8, xmm8, xmm8
    } else {
        b.raw({0xC5, 0xD8, 0x57, 0xE4});              // vxorps xmm4, xmm4, xmm4
    }
    for (int32_t k = 0; k < int32_t(ctx_bytes / 32); ++k) {
        b.raw({0xC5, uint8_t(sysv ? 0x7C : 0xFC), 0x29, uint8_t(sysv ? 0x84 : 0xA4), 0x24});  // vmovaps [rsp + d32], ymm8 | ymm4
        b.u32(uint32_t(kCtxOff + 32 * k));
    }
    fix(x.lea_rip(RAX), RoTarget::Rodata);           // ctx.rodata = &kRodata
    x.store_rsp_rax(kCtxOff + int32_t(offsetof(abi::KernelCtx, rodata)));
    fix(x.lea_rip(RAX), RoTarget::Zero);             // ctx.watchdog_flag = &zero_qword
    x.store_rsp_rax(kCtxOff + abi::kCtxWatchdogFlagOffset);
    if (P.contract.const_pool) {
        fix(x.lea_rip(RAX), RoTarget::ConstPool);    // ctx.const_pool = the unit's read-only @const tables
        x.store_rsp_rax(kCtxOff + abi::kCtxConstPoolOffset);
    }

    // ctx.arg[i] <- C ABI argument i, normalized
    static constexpr int kWinGpr[4] = {RCX, RDX, R8, R9};
    static constexpr int kSysvGpr[6] = {RDI, RSI, RDX, RCX, R8, R9};
    size_t ni = 0, nf = 0, nstack = 0;
    for (size_t i = 0; i < P.params.size(); ++i) {
        const ParamPlan& q = P.params[i];
        enum { InGpr, InXmm, InStack } where = InGpr;
        int reg = 0;
        int32_t sdisp = 0;
        if (!sysv) {
            if (i < 4) {
                where = q.cls == PClass::Int ? InGpr : InXmm;
                reg = q.cls == PClass::Int ? kWinGpr[i] : int(i);
            } else {
                where = InStack;
                sdisp = int32_t(16 + 32 + 8 * (i - 4));  // [entry rsp + 40 + 8(k-4)] == [rbp + 48 + 8(k-4)]
            }
        } else if (q.cls == PClass::Int) {
            if (ni < 6) {
                where = InGpr;
                reg = kSysvGpr[ni];
            } else {
                where = InStack;
                sdisp = int32_t(16 + 8 * nstack++);    // [entry rsp + 8 + 8j] == [rbp + 16 + 8j]
            }
            ++ni;
        } else {
            if (nf < 8) {
                where = InXmm;
                reg = int(nf);
            } else {
                where = InStack;
                sdisp = int32_t(16 + 8 * nstack++);
            }
            ++nf;
        }
        if (where == InGpr) {
            x.rax_from(q.norm, reg);
        } else if (where == InXmm) {
            if (q.cls == PClass::F32) x.vmovd_eax_xmm(reg);
            else x.vmovq_rax_xmm(reg);
        } else {
            x.load_rax_rbp(sdisp);
            x.rax_from(q.norm, RAX);
        }
        x.store_rsp_rax(kCtxOff + abi::ctx_arg_offset(i));
    }
    // abi.reg_graph registers (unbound slots are zero, exactly like ffi_call_wave_generic)
    for (int r : {RCX, RDX, R8}) {
        int bound = -1;
        for (size_t i = 0; i < P.params.size(); ++i) {
            if (P.params[i].in_gpr == r) bound = int(i);
        }
        if (bound >= 0) x.load_reg_rsp(r, kCtxOff + abi::ctx_arg_offset(size_t(bound)));
        else x.xor_r32(r);
    }
    if (P.r9_rodata) {
        fix(x.lea_rip(R9), RoTarget::Rodata);       // lea r9, [rip + kRodata]
    } else {
        b.raw({0x4C, 0x8D, 0x4C, 0x24, uint8_t(kCtxOff)});  // lea r9, [rsp + 64]
    }
    b.u8(0xE8);                                       // call __jot_body_<unit>
    const size_t call_at = b.size();
    b.u32(0);
    if (!P.ret_void && !scalar_is_float(P.ret)) x.rax_from(P.ret, RAX);  // result bits normalized to the declared width
    b.raw({0xC5, 0xF8, 0x77});                        // vzeroupper
    b.raw({0x48, 0x89, 0xEC});                        // mov rsp, rbp
    b.raw({0x5D, 0xC3});                              // pop rbp ; ret
    T.thunk_size = b.size() - T.thunk_off;
    b.align(64, 0xCC);
    T.body_off = b.size();
    b.put32(call_at, uint32_t(int64_t(T.body_off) - int64_t(call_at + 4)));
    b.raw(code);
    T.bytes = std::move(b.v);
    return T;
}
#endif  // JOT_GENESIS_ONLY: the C-ABI wrapper thunk

// ---- .rodata layout (x86-64) ----------------------------------------------------------------------------------------
struct RoLayout {
    size_t rodata = 0, zero = 0, cert = 0, root = 0, end = 0;
    size_t pool = 0, pool_size = 0;  // Phase S2 const pool with its sentinel (pool_size 0: the unit has no @const table)
};
// make_plan() has checked that in.contract (const_pool included) is the contract verify_ir() derives from *in.ir.
inline RoLayout ro_layout(const EmitInput& in) {
    RoLayout L;
    if (in.arch == Arch::X86_64) {
        L.rodata = 0;
        L.zero = sizeof(abi::JotRodata);  // 2112 (64-byte multiple)
        L.cert = L.zero + 8;
        L.root = L.cert + 32;
        L.end = L.root + 32;
        if (in.contract.const_pool) {
            L.pool = align_up(L.end, 64);
            L.pool_size = in.contract.const_pool->bytes.size();
            L.end = L.pool + L.pool_size;
        }
    } else {
        L.cert = 0;
        L.root = 32;
        L.end = 64;
    }
    return L;
}
inline std::vector<uint8_t> ro_bytes(const EmitInput& in, const RoLayout& L) {
    std::vector<uint8_t> r(L.end, 0);
    if (in.arch == Arch::X86_64) std::memcpy(r.data() + L.rodata, &abi::kRodata, sizeof(abi::JotRodata));
    std::memcpy(r.data() + L.cert, in.cert_digest.data(), 32);
    std::memcpy(r.data() + L.root, in.ir_root.data(), 32);
    if (L.pool_size != 0) std::memcpy(r.data() + L.pool, in.contract.const_pool->bytes.data(), L.pool_size);
    return r;
}
#ifndef JOT_GENESIS_ONLY
inline size_t ro_offset(const RoLayout& L, RoTarget t) { return t == RoTarget::Rodata ? L.rodata : t == RoTarget::Zero ? L.zero : L.pool; }
#endif

// ---- provenance record ----------------------------------------------------------------------------------------------
inline const char* abi_tag(Arch a, Format f) {
    if (a == Arch::Arm64) return "aapcs64";
    if (is_kernel(f)) return "freestanding";
    return (f == Format::CoffObj || f == Format::PeDll || f == Format::PeExe) ? "win64" : "sysv-amd64";
}

inline std::string cert_record(const EmitInput& in, Format f) {
    std::string s;
    s += std::format("{}\n", kAotRecordSchema);
    s += std::format("unit={}\n", in.unit_name);
    s += std::format("symbol=jot_{}\n", in.unit_name);
    s += std::format("arch={}\n", arch_name(in.arch));
    s += std::format("format={}\n", format_name(f));
    s += std::format("c_abi={}\n", abi_tag(in.arch, f));
    s += std::format("cert_schema={}\n", in.cert_schema);
    s += std::format("hybrid_schema={}\n", in.hybrid_schema.empty() ? "none" : in.hybrid_schema);
    s += std::format("ir_root={}\n", to_hex(in.ir_root));
    s += std::format("sha256_code={}\n", to_hex(in.sha256_code));
    s += std::format("cert_digest={}\n", to_hex(in.cert_digest));
    s += std::format("code_bytes={}\n", in.code.size());
    if (is_exe(f) || is_kernel(f)) s += std::format("granted_caps={}\n", cap_mask_text(in.contract.granted_caps));
    if (!in.silicon_profile.empty()) s += std::format("silicon_profile={}\n", in.silicon_profile);
    s += std::format("record_sha256={}\n", to_hex(sha256(std::string_view(s))));
    return s;
}

// =====================================================================================================================
// COFF (.obj)
// =====================================================================================================================
inline constexpr uint16_t kMachineAmd64 = 0x8664;
inline constexpr uint32_t kScnCode = 0x00000020, kScnData = 0x00000040, kScnAlign8 = 0x00400000, kScnAlign64 = 0x00700000,
                          kScnExec = 0x20000000, kScnRead = 0x40000000;
inline constexpr uint16_t kRelAmd64Rel32 = 0x0004;

#ifndef JOT_GENESIS_ONLY
struct CoffSym {
    std::string name;
    uint32_t value = 0;
    int16_t section = 0;
    uint16_t type = 0;
    uint8_t sclass = 0;
    bool section_aux = false;  // + one IMAGE_AUX_SYMBOL (section definition)
    uint32_t aux_len = 0;
    uint16_t aux_nreloc = 0;
};

inline std::expected<EmitResult, std::string> write_coff(const EmitInput& in, const Plan& P) {
    const TextImage T = build_text_x64(P, in.code, /*sysv=*/false, /*with_dllmain=*/false);
    const RoLayout L = ro_layout(in);
    const std::vector<uint8_t> ro = ro_bytes(in, L);
    const std::string rec = cert_record(in, Format::CoffObj);

    std::vector<CoffSym> syms;
    syms.push_back({".text", 0, 1, 0, 3, true, uint32_t(T.bytes.size()), uint16_t(T.fixups.size())});
    syms.push_back({".rdata", 0, 2, 0, 3, true, uint32_t(ro.size()), 0});
    syms.push_back({".jotcert", 0, 3, 0, 3, true, uint32_t(rec.size()), 0});
    const size_t first_named = syms.size();
    syms.push_back({P.body_sym, uint32_t(T.body_off), 1, 0x20, 3, false, 0, 0});
    syms.push_back({P.rodata_sym, uint32_t(L.rodata), 2, 0, 3, false, 0, 0});
    syms.push_back({P.zero_sym, uint32_t(L.zero), 2, 0, 3, false, 0, 0});
    const size_t pool_at = syms.size();
    if (L.pool_size != 0) syms.push_back({P.pool_sym, uint32_t(L.pool), 2, 0, 3, false, 0, 0});
    syms.push_back({P.sym, uint32_t(T.thunk_off), 1, 0x20, 2, false, 0, 0});
    syms.push_back({P.cert_sym, uint32_t(L.cert), 2, 0, 2, false, 0, 0});
    syms.push_back({P.root_sym, uint32_t(L.root), 2, 0, 2, false, 0, 0});
    // symbol-table indices (each section symbol occupies two slots: itself + its aux record)
    std::vector<uint32_t> index(syms.size());
    uint32_t nrec = 0;
    for (size_t i = 0; i < syms.size(); ++i) {
        index[i] = nrec;
        nrec += syms[i].section_aux ? 2u : 1u;
    }
    const uint32_t rodata_idx = index[first_named + 1], zero_idx = index[first_named + 2], pool_idx = index[pool_at];

    Bytes f;
    const size_t hdr = 20 + 3 * 40;
    const size_t text_off = align_up(hdr, 16);
    const size_t rel_off = align_up(text_off + T.bytes.size(), 4);
    const size_t ro_off = align_up(rel_off + 10 * T.fixups.size(), 16);
    const size_t cert_off = align_up(ro_off + ro.size(), 8);
    const size_t sym_off = align_up(cert_off + rec.size(), 4);

    f.u16(kMachineAmd64);
    f.u16(3);           // NumberOfSections
    f.u32(0);           // TimeDateStamp (deterministic)
    f.u32(sym_off);     // PointerToSymbolTable
    f.u32(nrec);        // NumberOfSymbols
    f.u16(0);           // SizeOfOptionalHeader
    f.u16(0);           // Characteristics
    auto section = [&](std::string_view name, size_t size, size_t off, size_t reloff, size_t nrel, uint32_t ch) {
        char nm[8] = {};
        std::memcpy(nm, name.data(), std::min<size_t>(8, name.size()));
        for (char c : nm) f.u8(uint8_t(c));
        f.u32(0);  // VirtualSize
        f.u32(0);  // VirtualAddress
        f.u32(size);
        f.u32(off);
        f.u32(reloff);
        f.u32(0);  // PointerToLinenumbers
        f.u16(nrel);
        f.u16(0);
        f.u32(ch);
    };
    section(".text", T.bytes.size(), text_off, T.fixups.empty() ? 0 : rel_off, T.fixups.size(), kScnCode | kScnAlign64 | kScnExec | kScnRead);
    section(".rdata", ro.size(), ro_off, 0, 0, kScnData | kScnAlign64 | kScnRead);
    section(".jotcert", rec.size(), cert_off, 0, 0, kScnData | kScnAlign8 | kScnRead);
    f.pad_to(text_off);
    f.raw(T.bytes);
    f.pad_to(rel_off);
    for (const RipFixup& r : T.fixups) {  // IMAGE_REL_AMD64_REL32: S + A - (P + 4), in-place addend 0
        f.u32(r.at);
        f.u32(r.target == RoTarget::Rodata ? rodata_idx : r.target == RoTarget::Zero ? zero_idx : pool_idx);
        f.u16(kRelAmd64Rel32);
    }
    f.pad_to(ro_off);
    f.raw(ro);
    f.pad_to(cert_off);
    f.str(rec);
    f.pad_to(sym_off);
    StrTab st(4);
    for (const CoffSym& s : syms) {
        if (s.name.size() <= 8) {
            char nm[8] = {};
            std::memcpy(nm, s.name.data(), s.name.size());
            for (char c : nm) f.u8(uint8_t(c));
        } else {
            f.u32(0);
            f.u32(st.add(s.name));
        }
        f.u32(s.value);
        f.u16(uint16_t(s.section));
        f.u16(s.type);
        f.u8(s.sclass);
        f.u8(s.section_aux ? 1 : 0);
        if (s.section_aux) {  // IMAGE_AUX_SYMBOL section definition (format 5)
            f.u32(s.aux_len);
            f.u16(s.aux_nreloc);
            f.u16(0);  // NumberOfLinenumbers
            f.u32(0);  // CheckSum
            f.u16(0);  // Number (COMDAT only)
            f.u8(0);   // Selection
            f.zeros(3);
        }
    }
    f.u32(st.data.size());  // string table: total size including this field
    f.str(std::string_view(st.data).substr(4));

    EmitResult R;
    R.bytes = std::move(f.v);
    R.symbol_name = P.sym;
    R.exports = {P.sym, P.cert_sym, P.root_sym};
    R.text_bytes = T.bytes.size();
    R.rodata_bytes = ro.size();
    R.cert_bytes = rec.size();
    return R;
}
#endif  // JOT_GENESIS_ONLY: coff

// =====================================================================================================================
// PE32+ (.dll)
// =====================================================================================================================
inline uint32_t pe_checksum(std::span<const uint8_t> b, size_t checksum_off) {
    uint64_t sum = 0;
    for (size_t i = 0; i < b.size(); i += 2) {
        if (i == checksum_off || i == checksum_off + 2) continue;
        const uint32_t w = uint32_t(b[i]) | (i + 1 < b.size() ? uint32_t(b[i + 1]) << 8 : 0u);
        sum += w;
        sum = (sum & 0xFFFFu) + (sum >> 16);
    }
    sum = (sum & 0xFFFFu) + (sum >> 16);
    return uint32_t(sum + b.size());
}

// DOS header + classic stub, padded to the PE signature at `lfanew`.
inline void pe_dos_stub(Bytes& f, size_t lfanew) {
    f.raw({'M', 'Z', 0x90, 0x00, 0x03, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00,
           0xB8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00});
    f.pad_to(0x3C);
    f.u32(lfanew);
    f.raw({0x0E, 0x1F, 0xBA, 0x0E, 0x00, 0xB4, 0x09, 0xCD, 0x21, 0xB8, 0x01, 0x4C, 0xCD, 0x21});
    f.str("This program cannot be run in DOS mode.\r\r\n$");
    f.pad_to(lfanew);
}

#ifndef JOT_GENESIS_ONLY
inline std::expected<EmitResult, std::string> write_pe_dll(const EmitInput& in, const Plan& P) {
    constexpr uint64_t kImageBase = 0x180000000ull;
    constexpr size_t kSectAlign = 0x1000, kFileAlign = 0x200, kHeaders = 0x200, kLfanew = 0x80;
    const TextImage T = build_text_x64(P, in.code, /*sysv=*/false, /*with_dllmain=*/true);
    const RoLayout L = ro_layout(in);
    const std::string rec = cert_record(in, Format::PeDll);

    const size_t text_rva = kSectAlign;
    const size_t ro_rva = align_up(text_rva + T.bytes.size(), kSectAlign);

    // .rdata: kRodata | zero qword | cert_digest | ir_root | [const pool] | export directory | base-relocation block
    Bytes ro;
    ro.raw(ro_bytes(in, L));
    ro.align(8);
    const size_t exp_off = ro.size();
    struct Exp {
        std::string name;
        size_t rva;
    };
    std::vector<Exp> ex = {{P.sym, text_rva + T.thunk_off}, {P.cert_sym, ro_rva + L.cert}, {P.root_sym, ro_rva + L.root}};
    std::sort(ex.begin(), ex.end(), [](const Exp& a, const Exp& b) { return a.name < b.name; });  // GetProcAddress binary search
    const std::string dll_name = P.sym + ".dll";
    const size_t n = ex.size();
    const size_t eat = exp_off + 40, npt = eat + 4 * n, eot = npt + 4 * n, names = align_up(eot + 2 * n, 2);
    ro.zeros(40);  // IMAGE_EXPORT_DIRECTORY, filled below
    for (const Exp& e : ex) ro.u32(e.rva);                 // Export Address Table (ordinal order == sorted order)
    std::vector<size_t> name_pos(n);
    ro.zeros(4 * n);                                       // Export Name Pointer Table (filled below)
    for (size_t i = 0; i < n; ++i) ro.u16(i);              // Export Ordinal Table (biased: index into the EAT)
    ro.pad_to(names);
    const size_t dll_name_off = ro.size();
    ro.str(dll_name);
    ro.u8(0);
    for (size_t i = 0; i < n; ++i) {
        name_pos[i] = ro.size();
        ro.str(ex[i].name);
        ro.u8(0);
    }
    const size_t exp_end = ro.size();
    for (size_t i = 0; i < n; ++i) ro.put32(npt + 4 * i, ro_rva + name_pos[i]);
    ro.put32(exp_off + 0, 0);                              // Characteristics
    ro.put32(exp_off + 4, 0);                              // TimeDateStamp
    ro.put32(exp_off + 8, 0);                              // Major / MinorVersion
    ro.put32(exp_off + 12, ro_rva + dll_name_off);         // Name
    ro.put32(exp_off + 16, 1);                             // Base
    ro.put32(exp_off + 20, n);                             // NumberOfFunctions
    ro.put32(exp_off + 24, n);                             // NumberOfNames
    ro.put32(exp_off + 28, ro_rva + eat);                  // AddressOfFunctions
    ro.put32(exp_off + 32, ro_rva + npt);                  // AddressOfNames
    ro.put32(exp_off + 36, ro_rva + eot);                  // AddressOfNameOrdinals
    // One empty base-relocation block (two IMAGE_REL_BASED_ABSOLUTE pad entries): the image is 100% RIP-relative, so
    // the loader may place it anywhere (DYNAMIC_BASE / HIGH_ENTROPY_VA) with nothing to fix up.
    ro.align(4);
    const size_t reloc_off = ro.size();
    ro.u32(text_rva);
    ro.u32(12);
    ro.u16(0);
    ro.u16(0);
    const size_t reloc_size = ro.size() - reloc_off;
    const size_t ro_vsize = ro.size();
    const size_t cert_rva = align_up(ro_rva + ro_vsize, kSectAlign);
    const size_t image_size = align_up(cert_rva + rec.size(), kSectAlign);
    if (image_size > 0x7FFFFFFFu) return err("aot.image_too_large", "{} B image", image_size);

    const size_t text_raw = align_up(T.bytes.size(), kFileAlign), ro_raw = align_up(ro_vsize, kFileAlign),
                 cert_raw = align_up(rec.size(), kFileAlign);
    const size_t text_fo = kHeaders, ro_fo = text_fo + text_raw, cert_fo = ro_fo + ro_raw;

    Bytes f;
    pe_dos_stub(f, kLfanew);
    f.str(std::string_view("PE\0\0", 4));
    // COFF file header
    f.u16(kMachineAmd64);
    f.u16(3);
    f.u32(0);       // TimeDateStamp (deterministic)
    f.u32(0);
    f.u32(0);
    f.u16(240);     // SizeOfOptionalHeader (PE32+)
    f.u16(0x0002 | 0x0020 | 0x2000);  // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE | DLL
    // Optional header (PE32+)
    f.u16(0x20B);
    f.u8(14);       // MajorLinkerVersion
    f.u8(0);
    f.u32(text_raw);                 // SizeOfCode
    f.u32(ro_raw + cert_raw);        // SizeOfInitializedData
    f.u32(0);                        // SizeOfUninitializedData
    f.u32(text_rva);                 // AddressOfEntryPoint = DllMain (.text + 0)
    f.u32(text_rva);                 // BaseOfCode
    f.u64(kImageBase);
    f.u32(kSectAlign);
    f.u32(kFileAlign);
    f.u16(6);
    f.u16(0);       // OperatingSystemVersion 6.0
    f.u16(0);
    f.u16(0);       // ImageVersion
    f.u16(6);
    f.u16(0);       // SubsystemVersion 6.0
    f.u32(0);       // Win32VersionValue
    f.u32(image_size);
    f.u32(kHeaders);
    const size_t checksum_at = f.size();
    f.u32(0);       // CheckSum (patched below)
    f.u16(2);       // Subsystem: WINDOWS_GUI
    f.u16(0x0020 | 0x0040 | 0x0100 | 0x0400);  // HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT | NO_SEH
    f.u64(0x100000);  // SizeOfStackReserve
    f.u64(0x10000);   // SizeOfStackCommit
    f.u64(0x100000);  // SizeOfHeapReserve
    f.u64(0x1000);    // SizeOfHeapCommit
    f.u32(0);         // LoaderFlags
    f.u32(16);        // NumberOfRvaAndSizes
    for (uint32_t d = 0; d < 16; ++d) {
        if (d == 0) {         // export directory
            f.u32(ro_rva + exp_off);
            f.u32(exp_end - exp_off);
        } else if (d == 5) {  // base relocation directory
            f.u32(ro_rva + reloc_off);
            f.u32(reloc_size);
        } else {
            f.u64(0);
        }
    }
    auto section = [&](std::string_view name, size_t vsize, size_t rva, size_t raw, size_t fo, uint32_t ch) {
        char nm[8] = {};
        std::memcpy(nm, name.data(), std::min<size_t>(8, name.size()));
        for (char c : nm) f.u8(uint8_t(c));
        f.u32(vsize);
        f.u32(rva);
        f.u32(raw);
        f.u32(fo);
        f.u32(0);
        f.u32(0);
        f.u16(0);
        f.u16(0);
        f.u32(ch);
    };
    section(".text", T.bytes.size(), text_rva, text_raw, text_fo, kScnCode | kScnExec | kScnRead);
    section(".rdata", ro_vsize, ro_rva, ro_raw, ro_fo, kScnData | kScnRead);
    section(".jotcert", rec.size(), cert_rva, cert_raw, cert_fo, kScnData | kScnRead);
    if (f.size() > kHeaders) return err("aot.internal", "PE headers overflow 0x{:x}", f.size());
    f.pad_to(text_fo);
    // .text with RIP-relative displacements resolved against the final RVAs
    std::vector<uint8_t> text = T.bytes;
    {
        Bytes tb{std::move(text)};
        for (const RipFixup& r : T.fixups) {
            const int64_t target = int64_t(ro_rva + ro_offset(L, r.target));
            const int64_t next = int64_t(text_rva + r.at + 4);
            tb.put32(r.at, uint32_t(target - next));
        }
        text = std::move(tb.v);
    }
    f.raw(text);
    f.pad_to(ro_fo, 0);
    f.raw(ro.v);
    f.pad_to(cert_fo);
    f.str(rec);
    f.pad_to(cert_fo + cert_raw);
    f.put32(checksum_at, pe_checksum(f.v, checksum_at));

    EmitResult R;
    R.bytes = std::move(f.v);
    R.symbol_name = P.sym;
    R.exports = {P.sym, P.cert_sym, P.root_sym};
    R.text_bytes = T.bytes.size();
    R.rodata_bytes = ro_vsize;
    R.cert_bytes = rec.size();
    return R;
}
#endif  // JOT_GENESIS_ONLY: dll

// =====================================================================================================================
// ELF64
// =====================================================================================================================
inline constexpr uint16_t kEmX86_64 = 62, kEmAarch64 = 183;
inline constexpr uint32_t kShtProgbits = 1, kShtSymtab = 2, kShtStrtab = 3, kShtRela = 4, kShtHash = 5, kShtDynamic = 6,
                          kShtNote = 7, kShtDynsym = 11;
inline constexpr uint64_t kShfWrite = 1, kShfAlloc = 2, kShfExec = 4, kShfInfoLink = 0x40;
inline constexpr uint8_t kStbLocal = 0, kStbGlobal = 1, kSttNotype = 0, kSttObject = 1, kSttFunc = 2, kSttSection = 3;
inline constexpr uint32_t kRX86_64Pc32 = 2;
inline constexpr uint32_t kNoteJotCert = 0x4A4F5401u;  // "JOT" owner, type 1: the JOT-AOT/1 provenance record

struct ElfShdr {
    uint32_t name = 0, type = 0;
    uint64_t flags = 0, addr = 0, offset = 0, size = 0;
    uint32_t link = 0, info = 0;
    uint64_t align = 1, entsize = 0;
};
struct ElfSym {
    uint32_t name = 0;
    uint8_t info = 0;
    uint16_t shndx = 0;
    uint64_t value = 0, size = 0;
};

inline void elf_ehdr(Bytes& f, uint16_t type, uint16_t machine, uint64_t phoff, uint16_t phnum, uint64_t shoff, uint16_t shnum,
                     uint16_t shstrndx, uint64_t entry = 0) {
    f.raw({0x7F, 'E', 'L', 'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    f.u16(type);
    f.u16(machine);
    f.u32(1);
    f.u64(entry);
    f.u64(phoff);
    f.u64(shoff);
    f.u32(0);  // e_flags
    f.u16(64);
    f.u16(phnum ? 56 : 0);
    f.u16(phnum);
    f.u16(64);
    f.u16(shnum);
    f.u16(shstrndx);
}
inline void elf_shdr(Bytes& f, const ElfShdr& s) {
    f.u32(s.name);
    f.u32(s.type);
    f.u64(s.flags);
    f.u64(s.addr);
    f.u64(s.offset);
    f.u64(s.size);
    f.u32(s.link);
    f.u32(s.info);
    f.u64(s.align);
    f.u64(s.entsize);
}
inline void elf_sym(Bytes& f, const ElfSym& s) {
    f.u32(s.name);
    f.u8(s.info);
    f.u8(0);  // STV_DEFAULT
    f.u16(s.shndx);
    f.u64(s.value);
    f.u64(s.size);
}
inline uint8_t st_info(uint8_t bind, uint8_t type) { return uint8_t((bind << 4) | type); }

inline std::vector<uint8_t> elf_note(std::string_view rec) {
    Bytes n;
    n.u32(4);  // namesz "JOT\0"
    n.u32(rec.size());
    n.u32(kNoteJotCert);
    n.str(std::string_view("JOT\0", 4));
    n.str(rec);
    n.align(4);
    return std::move(n.v);
}

#ifndef JOT_GENESIS_ONLY
inline std::expected<EmitResult, std::string> write_elf_obj(const EmitInput& in, const Plan& P) {
    const bool x64 = in.arch == Arch::X86_64;
    TextImage T;
    if (x64) {
        T = build_text_x64(P, in.code, /*sysv=*/true, /*with_dllmain=*/false);
    } else {
        T.bytes.assign(in.code.begin(), in.code.end());  // AAPCS64 leaf: jot_<unit> is the verified code itself
        T.thunk_off = 0;
        T.thunk_size = in.code.size();
        T.body_off = 0;
    }
    const RoLayout L = ro_layout(in);
    const std::vector<uint8_t> ro = ro_bytes(in, L);
    const std::string rec = cert_record(in, Format::ElfObj);
    const std::vector<uint8_t> note = elf_note(rec);

    // section indices
    enum : uint16_t { kNull = 0, kText = 1 };
    const bool has_rela = !T.fixups.empty();
    const uint16_t sRela = has_rela ? 2 : 0;
    const uint16_t sRo = uint16_t(has_rela ? 3 : 2), sNote = uint16_t(sRo + 1), sStack = uint16_t(sRo + 2), sSymtab = uint16_t(sRo + 3),
                   sStrtab = uint16_t(sRo + 4), sShstr = uint16_t(sRo + 5), nsec = uint16_t(sRo + 6);

    StrTab strtab(1), shstr(1);
    std::vector<ElfSym> syms(1);
    syms.push_back({0, st_info(kStbLocal, kSttSection), kText, 0, 0});
    syms.push_back({0, st_info(kStbLocal, kSttSection), sRo, 0, 0});
    syms.push_back({strtab.add(P.body_sym), st_info(kStbLocal, kSttFunc), kText, T.body_off, in.code.size()});
    uint32_t rodata_sym = 0, zero_sym = 0, pool_sym = 0;
    if (x64) {
        rodata_sym = uint32_t(syms.size());
        syms.push_back({strtab.add(P.rodata_sym), st_info(kStbLocal, kSttObject), sRo, L.rodata, sizeof(abi::JotRodata)});
        zero_sym = uint32_t(syms.size());
        syms.push_back({strtab.add(P.zero_sym), st_info(kStbLocal, kSttObject), sRo, L.zero, 8});
        if (L.pool_size != 0) {
            pool_sym = uint32_t(syms.size());
            syms.push_back({strtab.add(P.pool_sym), st_info(kStbLocal, kSttObject), sRo, L.pool, L.pool_size});
        }
    }
    const uint32_t first_global = uint32_t(syms.size());
    syms.push_back({strtab.add(P.sym), st_info(kStbGlobal, kSttFunc), kText, T.thunk_off, T.thunk_size});
    syms.push_back({strtab.add(P.cert_sym), st_info(kStbGlobal, kSttObject), sRo, L.cert, 32});
    syms.push_back({strtab.add(P.root_sym), st_info(kStbGlobal, kSttObject), sRo, L.root, 32});

    Bytes f;
    f.zeros(64);
    std::vector<ElfShdr> sh(nsec);
    auto place = [&](uint16_t idx, std::string_view name, uint32_t type, uint64_t flags, std::span<const uint8_t> data, uint64_t align) {
        f.align(size_t(align));
        sh[idx].name = shstr.add(name);
        sh[idx].type = type;
        sh[idx].flags = flags;
        sh[idx].offset = f.size();
        sh[idx].size = data.size();
        sh[idx].align = align;
        f.raw(data);
    };
    place(kText, ".text", kShtProgbits, kShfAlloc | kShfExec, T.bytes, 64);
    if (has_rela) {
        Bytes r;
        for (const RipFixup& x : T.fixups) {  // R_X86_64_PC32: S + A - P with A = -4 (disp32 measured from the next instruction)
            r.u64(x.at);
            r.u64((uint64_t(x.target == RoTarget::Rodata ? rodata_sym : x.target == RoTarget::Zero ? zero_sym : pool_sym) << 32) | kRX86_64Pc32);
            r.u64(uint64_t(int64_t(-4)));
        }
        place(sRela, ".rela.text", kShtRela, kShfInfoLink, r.v, 8);
        sh[sRela].link = sSymtab;
        sh[sRela].info = kText;
        sh[sRela].entsize = 24;
    }
    place(sRo, ".rodata", kShtProgbits, kShfAlloc, ro, 64);
    place(sNote, ".note.jot.cert", kShtNote, kShfAlloc, note, 4);
    place(sStack, ".note.GNU-stack", kShtProgbits, 0, {}, 1);
    {
        Bytes s;
        for (const ElfSym& y : syms) elf_sym(s, y);
        place(sSymtab, ".symtab", kShtSymtab, 0, s.v, 8);
        sh[sSymtab].link = sStrtab;
        sh[sSymtab].info = first_global;
        sh[sSymtab].entsize = 24;
    }
    place(sStrtab, ".strtab", kShtStrtab, 0, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(strtab.data.data()), strtab.data.size()), 1);
    sh[sShstr].name = shstr.add(".shstrtab");
    place(sShstr, ".shstrtab", kShtStrtab, 0, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(shstr.data.data()), shstr.data.size()), 1);
    f.align(8);
    const size_t shoff = f.size();
    for (const ElfShdr& s : sh) elf_shdr(f, s);
    Bytes h;
    elf_ehdr(h, 1 /*ET_REL*/, x64 ? kEmX86_64 : kEmAarch64, 0, 0, shoff, nsec, sShstr);
    std::copy(h.v.begin(), h.v.end(), f.v.begin());

    EmitResult R;
    R.bytes = std::move(f.v);
    R.symbol_name = P.sym;
    R.exports = {P.sym, P.cert_sym, P.root_sym};
    R.text_bytes = T.bytes.size();
    R.rodata_bytes = ro.size();
    R.cert_bytes = note.size();
    return R;
}

inline uint32_t elf_hash(std::string_view s) noexcept {
    uint32_t h = 0;
    for (char ch : s) {
        h = (h << 4) + uint8_t(ch);
        const uint32_t g = h & 0xF0000000u;
        if (g != 0) h ^= g >> 24;
        h &= ~g;
    }
    return h;
}

// Phase 4.2.5: ARM64 segments. File offsets stay 4 KiB aligned; the virtual address of a segment is its file offset shifted
// by whole 64 KiB pages, so that it starts in a 64 KiB page of its own above the previous segment (the GNU ld layout for
// AArch64): p_vaddr == p_offset modulo both 4 KiB and 64 KiB, and no page of a 4 KiB, 16 KiB or 64 KiB page-size kernel
// is mapped with two different protections (W^X holds on every AArch64 Linux).
inline constexpr uint64_t kA64MaxPage = 0x10000;
inline uint64_t a64_seg_va(uint64_t prev_va_end, uint64_t off) { return align_up(prev_va_end, kA64MaxPage) + off % kA64MaxPage; }

inline std::expected<EmitResult, std::string> write_elf_so(const EmitInput& in, const Plan& P) {
    constexpr size_t kPage = 0x1000;
    constexpr uint16_t kPhnum = 7;
    const bool a64 = in.arch == Arch::Arm64;
    TextImage T;
    if (a64) {
        T.bytes.assign(in.code.begin(), in.code.end());  // AAPCS64 direct entry: jot_<unit> is the verified code itself
        T.thunk_off = 0;
        T.thunk_size = in.code.size();
        T.body_off = 0;
    } else {
        T = build_text_x64(P, in.code, /*sysv=*/true, /*with_dllmain=*/false);
    }
    const uint64_t seg_align = a64 ? kA64MaxPage : kPage;
    const RoLayout L = ro_layout(in);
    const std::vector<uint8_t> ro = ro_bytes(in, L);
    const std::string rec = cert_record(in, Format::ElfSo);
    const std::vector<uint8_t> note = elf_note(rec);
    const std::string soname = "lib" + in.unit_name + ".so";

    // section indices
    enum : uint16_t { sNull, sHash, sDynsym, sDynstr, sRo, sNote, sText, sDyn, sShstr, kNsec };
    StrTab dynstr(1), shstr(1);
    struct Ex {
        std::string name;
        uint8_t type;
        uint16_t shndx;
        uint64_t off, size;  // offset inside its section
    };
    const std::vector<Ex> ex = {{P.sym, kSttFunc, sText, T.thunk_off, T.thunk_size},
                                {P.cert_sym, kSttObject, sRo, L.cert, 32},
                                {P.root_sym, kSttObject, sRo, L.root, 32}};
    std::vector<uint32_t> ex_name;
    for (const Ex& e : ex) ex_name.push_back(dynstr.add(e.name));
    const uint32_t soname_off = dynstr.add(soname);
    const uint32_t nsym = uint32_t(1 + ex.size());

    // layout: [R] ehdr phdrs .hash .dynsym .dynstr .rodata .note | [RX] .text | [RW] .dynamic | .shstrtab shdrs
    const size_t phoff = 64;
    size_t off = phoff + 56 * kPhnum;
    const size_t hash_off = align_up(off, 8);
    const uint32_t nbucket = 3;
    const size_t hash_size = 4 * (2 + nbucket + nsym);
    const size_t dynsym_off = align_up(hash_off + hash_size, 8);
    const size_t dynstr_off = dynsym_off + 24 * nsym;
    const size_t ro_off = align_up(dynstr_off + dynstr.data.size(), 64);
    const size_t note_off = align_up(ro_off + ro.size(), 4);
    const size_t seg1_end = note_off + note.size();
    const size_t text_off = align_up(seg1_end, kPage);
    const size_t text_end = text_off + T.bytes.size();
    const size_t dyn_off = align_up(text_end, kPage);
    constexpr size_t kNdyn = 9;
    constexpr size_t dyn_size = 16 * kNdyn;
    const size_t dyn_end = dyn_off + dyn_size;
    // x86-64: p_vaddr == p_offset; ARM64: 64 KiB-separated segments (a64_seg_va)
    const uint64_t text_va = a64 ? a64_seg_va(seg1_end, text_off) : text_off;
    const uint64_t dyn_va = a64 ? a64_seg_va(text_va + T.bytes.size(), dyn_off) : dyn_off;
    auto sec_addr = [&](uint16_t s) -> uint64_t { return s == sText ? text_va : ro_off; };

    Bytes f;
    f.zeros(64);
    // program headers
    auto phdr = [&](uint32_t type, uint32_t flags, uint64_t o, uint64_t va, uint64_t sz, uint64_t align) {
        f.u32(type);
        f.u32(flags);
        f.u64(o);
        f.u64(va);
        f.u64(va);  // p_paddr
        f.u64(sz);
        f.u64(sz);
        f.u64(align);
    };
    phdr(1 /*PT_LOAD*/, 4 /*R*/, 0, 0, seg1_end, seg_align);
    phdr(1, 5 /*R|X*/, text_off, text_va, T.bytes.size(), seg_align);
    phdr(1, 6 /*R|W*/, dyn_off, dyn_va, dyn_size, seg_align);
    phdr(2 /*PT_DYNAMIC*/, 6, dyn_off, dyn_va, dyn_size, 8);
    phdr(4 /*PT_NOTE*/, 4, note_off, note_off, note.size(), 4);
    phdr(0x6474E551 /*PT_GNU_STACK*/, 6, 0, 0, 0, 16);
    // PT_GNU_RELRO: the dynamic linker makes the whole pages in it read-only once it is done. Its end is that of the 4 KiB page
    // which holds .dynamic (no further: under a 4 KiB kernel nothing behind it is mapped).
    f.u32(0x6474E552);
    f.u32(4);
    f.u64(dyn_off);
    f.u64(dyn_va);
    f.u64(dyn_va);
    f.u64(dyn_size);
    f.u64(kPage);
    f.u64(1);
    static_assert(dyn_size <= kPage);
    // .hash (SysV ELF hash)
    f.pad_to(hash_off);
    {
        std::vector<uint32_t> bucket(nbucket, 0), chain(nsym, 0);
        for (uint32_t i = 1; i < nsym; ++i) {
            const uint32_t b = elf_hash(ex[i - 1].name) % nbucket;
            chain[i] = bucket[b];
            bucket[b] = i;
        }
        f.u32(nbucket);
        f.u32(nsym);
        for (uint32_t v : bucket) f.u32(v);
        for (uint32_t v : chain) f.u32(v);
    }
    // .dynsym
    f.pad_to(dynsym_off);
    elf_sym(f, ElfSym{});
    for (size_t i = 0; i < ex.size(); ++i) {
        elf_sym(f, ElfSym{ex_name[i], st_info(kStbGlobal, ex[i].type), ex[i].shndx, sec_addr(ex[i].shndx) + ex[i].off, ex[i].size});
    }
    f.pad_to(dynstr_off);
    f.str(dynstr.data);
    f.pad_to(ro_off);
    f.raw(ro);
    f.pad_to(note_off);
    f.raw(note);
    // .text with RIP-relative displacements resolved against the final virtual addresses
    f.pad_to(text_off, 0);
    {
        Bytes tb{T.bytes};
        for (const RipFixup& r : T.fixups) {
            const int64_t target = int64_t(ro_off + ro_offset(L, r.target));
            const int64_t next = int64_t(text_va + r.at + 4);
            tb.put32(r.at, uint32_t(target - next));
        }
        f.raw(tb.v);
    }
    // .dynamic
    f.pad_to(dyn_off);
    auto dyn = [&](int64_t tag, uint64_t val) {
        f.u64(uint64_t(tag));
        f.u64(val);
    };
    dyn(4 /*DT_HASH*/, hash_off);
    dyn(5 /*DT_STRTAB*/, dynstr_off);
    dyn(6 /*DT_SYMTAB*/, dynsym_off);
    dyn(10 /*DT_STRSZ*/, dynstr.data.size());
    dyn(11 /*DT_SYMENT*/, 24);
    dyn(14 /*DT_SONAME*/, soname_off);
    dyn(30 /*DT_FLAGS*/, 8);                // DF_BIND_NOW
    dyn(0x6FFFFFFB /*DT_FLAGS_1*/, 1);      // DF_1_NOW
    dyn(0 /*DT_NULL*/, 0);
    if (f.size() != dyn_end) return err("aot.internal", ".dynamic size mismatch");
    // section headers (for readelf / objdump; the loader needs only the program headers)
    std::vector<ElfShdr> sh(kNsec);
    auto set = [&](uint16_t i, std::string_view nm, uint32_t type, uint64_t flags, uint64_t o, uint64_t sz, uint64_t align, uint64_t ent,
                   uint32_t link, uint32_t info, bool alloc) {
        const uint64_t va = i == sText ? text_va : i == sDyn ? dyn_va : o;
        sh[i] = ElfShdr{shstr.add(nm), type, flags, alloc ? va : 0, o, sz, link, info, align, ent};
    };
    set(sHash, ".hash", kShtHash, kShfAlloc, hash_off, hash_size, 8, 4, sDynsym, 0, true);
    set(sDynsym, ".dynsym", kShtDynsym, kShfAlloc, dynsym_off, 24 * nsym, 8, 24, sDynstr, 1, true);
    set(sDynstr, ".dynstr", kShtStrtab, kShfAlloc, dynstr_off, dynstr.data.size(), 1, 0, 0, 0, true);
    set(sRo, ".rodata", kShtProgbits, kShfAlloc, ro_off, ro.size(), 64, 0, 0, 0, true);
    set(sNote, ".note.jot.cert", kShtNote, kShfAlloc, note_off, note.size(), 4, 0, 0, 0, true);
    set(sText, ".text", kShtProgbits, kShfAlloc | kShfExec, text_off, T.bytes.size(), 64, 0, 0, 0, true);
    set(sDyn, ".dynamic", kShtDynamic, kShfAlloc | kShfWrite, dyn_off, dyn_size, 8, 16, sDynstr, 0, true);
    const uint32_t shstr_name = shstr.add(".shstrtab");
    const size_t shstr_off = f.size();
    f.str(shstr.data);
    sh[sShstr] = ElfShdr{shstr_name, kShtStrtab, 0, 0, shstr_off, shstr.data.size(), 0, 0, 1, 0};
    f.align(8);
    const size_t shoff = f.size();
    for (const ElfShdr& s : sh) elf_shdr(f, s);
    Bytes h;
    elf_ehdr(h, 3 /*ET_DYN*/, a64 ? kEmAarch64 : kEmX86_64, phoff, kPhnum, shoff, kNsec, sShstr);
    std::copy(h.v.begin(), h.v.end(), f.v.begin());

    EmitResult R;
    R.bytes = std::move(f.v);
    R.symbol_name = P.sym;
    R.exports = {P.sym, P.cert_sym, P.root_sym};
    R.text_bytes = T.bytes.size();
    R.rodata_bytes = ro.size();
    R.cert_bytes = note.size();
    return R;
}
#endif  // JOT_GENESIS_ONLY: elf-obj, elf-so

// =====================================================================================================================
// Phase S1: standalone executables
// =====================================================================================================================
// .rodata of an executable: the x86-64 library layout, then the dispatcher's ExeConst. Fills in cfg's offsets.
inline std::vector<uint8_t> exe_ro_bytes(const EmitInput& in, const RoLayout& L, exe::ExeConfig& cfg) {
    Bytes ro;
    ro.raw(ro_bytes(in, L));
    ro.align(8);
    cfg.ro_rodata = uint32_t(L.rodata);
    cfg.ro_zero = uint32_t(L.zero);
    cfg.has_const_pool = L.pool_size != 0;
    cfg.ro_const_pool = uint32_t(L.pool);
    cfg.const_pool_bytes = L.pool_size == 0 ? 0u : uint32_t(L.pool_size - kConstPoolSentinel);
    cfg.ro_const = uint32_t(ro.size());
    const bool ext = cfg.ext_ops != 0;
    const exe::ExeConst k{exe::allowed_ops(cfg.granted_caps) | (ext ? exe::allowed_ext_ops(cfg.granted_caps) : 0), cfg.granted_caps,
                          cfg.max_io_ops, cfg.max_io_bytes};
    ro.u64(k.allowed_ops);
    ro.u64(k.granted_caps);
    ro.u64(k.max_io_ops);
    ro.u64(k.max_io_bytes);
    if (ext) {  // Phase 4.4.5B: ExeConstExt::max_alloc_bytes, read by the dispatcher at run time
        cfg.ro_alloc = uint32_t(ro.size());
        ro.u64(cfg.max_alloc_bytes);
    }
    cfg.ro_parallel = uint32_t(ro.size());  // Phase 4.4B: kParallelTable {count, rows {offset, in_bytes, out_bytes}} (absent: empty)
    if (!cfg.parallel.empty()) ro.u64(cfg.parallel.size());
    for (const exe::ParallelRow& r : cfg.parallel) {
        ro.u64(r.offset);
        ro.u64(r.in_bytes);
        ro.u64(r.out_bytes);
    }
    if (cfg.policy.any()) {
        cfg.ro_policy = uint32_t(ro.size());
        ro.raw(exe::policy_bytes(cfg));
    }
    if (cfg.ext_ops_hi != 0) {  // Phase 4.10C: exe::ExeConstHi (such an image never carries a policy)
        ro.align(8);
        cfg.ro_hi = uint32_t(ro.size());
        ro.u64(cfg.ext_ops_hi & exe::allowed_hi_ops(cfg.granted_caps));
        ro.u64(cfg.policy.any() ? 1 : 0);
    }
    if (cfg.ext_ops_v016 != 0) {  // v0.1.6 / v0.5.0: exe::ExeConstV016 (standalone cap.mmap_* + cap.atomic_*)
        ro.align(8);
        cfg.ro_v016 = uint32_t(ro.size());
        ro.u64(cfg.ext_ops_v016 & exe::allowed_v016_ops(cfg.granted_caps));
        ro.u64(cfg.policy.sandbox_root.empty() ? 0ull : 1ull);
    }
    if (cfg.ext_ops_v033 != 0) {  // v0.3.3: exe::ExeConstV033 (standalone cap.io_ring_*)
        ro.align(8);
        cfg.ro_v033 = uint32_t(ro.size());
        ro.u64(cfg.ext_ops_v033 & exe::allowed_v033_ops(cfg.granted_caps));
        ro.u64(0);
    }
    if (cfg.ext_ops_v038 != 0) {  // v0.3.8: exe::ExeConstV038 (standalone cap.win_*)
        ro.align(8);
        cfg.ro_v038 = uint32_t(ro.size());
        ro.u64(cfg.ext_ops_v038 & exe::allowed_v038_ops(cfg.granted_caps));
        ro.u64(0);
    }
    if (cfg.ext_ops_v048 != 0) {  // v0.4.8 / v0.5.0: exe::ExeConstV048 (standalone dynamic FFI + self_exe_path)
        ro.align(8);
        cfg.ro_v048 = uint32_t(ro.size());
        ro.u64(cfg.ext_ops_v048 & exe::allowed_v048_ops(cfg.granted_caps));
        const uint64_t cb_meta = cfg.ffi_cb_offsets.empty() ? 0ull : ((uint64_t(cfg.ffi_cb_offsets.size()) << 32) | 16ull);
        ro.u64(cb_meta);
        for (uint32_t off : cfg.ffi_cb_offsets) ro.u64(off);
    }
    return std::move(ro.v);
}

// Offset of the gate's 8-byte slot inside .text (nullopt: no gate).
inline std::optional<size_t> exe_slot(const EmitInput& in, const ExePlan& X, const exe::ExeText& T) {
    if (!X.cfg.uses_cap_gate) return std::nullopt;
    return T.body_off + in.cap_slot_offset;
}

// Final .text bytes: the rel32 displacements to the data blocks, and the sealed gate slot.
inline std::vector<uint8_t> exe_text_bytes(const exe::ExeText& T, uint64_t text_at, uint64_t ro_at, uint64_t data_at, uint64_t iat_at,
                                           std::optional<size_t> slot, uint64_t slot_value) {
    Bytes tb{T.bytes};
    for (const exe::RipFix& r : T.fixes) {
        const uint64_t base = r.sym == exe::Sym::Ro ? ro_at : r.sym == exe::Sym::Data ? data_at : iat_at;
        tb.put32(r.at, uint32_t(int64_t(base + r.off) - int64_t(text_at + r.at + 4)));
    }
    if (slot) tb.put64(*slot, slot_value);
    return std::move(tb.v);
}

inline std::expected<EmitResult, std::string> write_pe_exe(const EmitInput& in, ExePlan X) {
    constexpr uint64_t kImageBase = 0x140000000ull;
    constexpr size_t kSectAlign = 0x1000, kFileAlign = 0x200, kHeaders = 0x400, kLfanew = 0x80;
    Bytes ro{exe_ro_bytes(in, ro_layout(in), X.cfg)};
    const std::span<const std::string_view> imports = exe::win_imports(X.cfg);
    const size_t kImports = imports.size();
    const exe::ExeText T = exe::build_text(exe::Os::Windows, X.cfg, in.code, in.cap_slot_offset);
    if (!T.ok) return err("aot.internal", "unresolved label in the standalone runtime");
    const std::optional<size_t> slot = exe_slot(in, X, T);
    const std::string rec = cert_record(in, Format::PeExe);

    const size_t text_rva = kSectAlign;
    const size_t ro_rva = align_up(text_rva + T.bytes.size(), kSectAlign);

    // .rdata, continued: import directory (one descriptor + terminator) | ILT | IAT | hint / name table | DLL name |
    // relocations. The loader makes the pages of IMAGE_DIRECTORY_ENTRY_IAT writable while it binds the imports, then read-only.
    ro.align(4);
    const size_t imp_off = ro.size();
    const size_t iat_size = 8 * (kImports + 1);
    const size_t ilt_off = align_up(imp_off + 2 * 20, 8), iat_off = ilt_off + iat_size;
    ro.zeros(iat_off + iat_size - imp_off);
    std::vector<uint64_t> thunks;  // RVAs of the hint / name entries: the ILT and, until the loader binds it, the IAT
    for (const std::string_view name : imports) {
        ro.align(2);
        thunks.push_back(ro_rva + ro.size());
        ro.u16(0);  // Hint
        ro.str(name);
        ro.u8(0);
    }
    for (size_t i = 0; i < kImports; ++i) {
        ro.put64(ilt_off + 8 * i, thunks[i]);
        ro.put64(iat_off + 8 * i, thunks[i]);
    }
    const size_t dll_name_off = ro.size();
    ro.str("kernel32.dll");
    ro.u8(0);
    const size_t imp_end = ro.size();
    ro.align(4);
    // Base relocations: only the gate slot holds an absolute address, everything else is RIP-relative.
    const size_t reloc_off = ro.size();
    const size_t slot_rva = text_rva + slot.value_or(0);
    ro.u32(slot_rva & ~size_t(0xFFF));
    ro.u32(12);
    ro.u16(slot ? (10u << 12) | (slot_rva & 0xFFF) : 0u);  // IMAGE_REL_BASED_DIR64
    ro.u16(0);                                             // IMAGE_REL_BASED_ABSOLUTE (padding)
    const size_t reloc_size = ro.size() - reloc_off;

    // .data: the zero-initialized KernelCtx, CapRuntimeState and argument bytes (nothing in the file)
    const size_t data_rva = align_up(ro_rva + ro.size(), kSectAlign);
    const size_t data_vsize = exe::data_bytes(exe::Os::Windows, X.cfg);
    const size_t cert_rva = align_up(data_rva + data_vsize, kSectAlign);
    const size_t image_size = align_up(cert_rva + rec.size(), kSectAlign);
    if (image_size > 0x7FFFFFFFu) return err("aot.image_too_large", "{} B image", image_size);
    ro.put32(imp_off + 0, ro_rva + ilt_off);        // OriginalFirstThunk
    ro.put32(imp_off + 12, ro_rva + dll_name_off);  // Name
    ro.put32(imp_off + 16, ro_rva + iat_off);       // FirstThunk

    const size_t text_raw = align_up(T.bytes.size(), kFileAlign), ro_raw = align_up(ro.size(), kFileAlign),
                 cert_raw = align_up(rec.size(), kFileAlign);
    const size_t text_fo = kHeaders, ro_fo = text_fo + text_raw, cert_fo = ro_fo + ro_raw;

    Bytes f;
    pe_dos_stub(f, kLfanew);
    f.str(std::string_view("PE\0\0", 4));
    f.u16(kMachineAmd64);
    f.u16(4);
    f.u32(0);                         // TimeDateStamp (deterministic)
    f.u32(0);
    f.u32(0);
    f.u16(240);                       // SizeOfOptionalHeader (PE32+)
    f.u16(0x0002 | 0x0020);           // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE
    f.u16(0x20B);
    f.u8(14);                         // MajorLinkerVersion
    f.u8(0);
    f.u32(text_raw);                  // SizeOfCode
    f.u32(ro_raw + cert_raw);         // SizeOfInitializedData
    f.u32(align_up(data_vsize, kFileAlign));  // SizeOfUninitializedData
    f.u32(text_rva + T.start_off);    // AddressOfEntryPoint = _start
    f.u32(text_rva);                  // BaseOfCode
    f.u64(kImageBase);
    f.u32(kSectAlign);
    f.u32(kFileAlign);
    f.u16(6);
    f.u16(0);                         // OperatingSystemVersion 6.0
    f.u16(0);
    f.u16(0);                         // ImageVersion
    f.u16(6);
    f.u16(0);                         // SubsystemVersion 6.0
    f.u32(0);
    f.u32(image_size);
    f.u32(kHeaders);
    const size_t checksum_at = f.size();
    f.u32(0);                         // CheckSum (patched below)
    f.u16(3);                         // Subsystem: WINDOWS_CUI
    f.u16(0x0020 | 0x0040 | 0x0100 | 0x0400);  // HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT | NO_SEH
    f.u64(0x100000);                  // SizeOfStackReserve
    f.u64(0x10000);                   // SizeOfStackCommit: no verified frame chain can step over the guard page
    f.u64(0x100000);                  // SizeOfHeapReserve
    f.u64(0x1000);                    // SizeOfHeapCommit
    f.u32(0);
    f.u32(16);                        // NumberOfRvaAndSizes
    for (uint32_t d = 0; d < 16; ++d) {
        if (d == 1) {                 // import directory
            f.u32(ro_rva + imp_off);
            f.u32(imp_end - imp_off);
        } else if (d == 5) {          // base relocation directory
            f.u32(ro_rva + reloc_off);
            f.u32(reloc_size);
        } else if (d == 12) {         // import address table
            f.u32(ro_rva + iat_off);
            f.u32(iat_size);
        } else {
            f.u64(0);
        }
    }
    const auto section = [&](std::string_view name, size_t vsize, size_t rva, size_t raw, size_t fo, uint32_t ch) {
        char nm[8] = {};
        std::memcpy(nm, name.data(), std::min<size_t>(8, name.size()));
        for (char c : nm) f.u8(uint8_t(c));
        f.u32(vsize);
        f.u32(rva);
        f.u32(raw);
        f.u32(fo);
        f.zeros(12);
        f.u32(ch);
    };
    section(".text", T.bytes.size(), text_rva, text_raw, text_fo, kScnCode | kScnExec | kScnRead);
    section(".rdata", ro.size(), ro_rva, ro_raw, ro_fo, kScnData | kScnRead);
    section(".data", data_vsize, data_rva, 0, 0, kScnData | kScnRead | 0x80000000u /*MEM_WRITE*/);
    section(".jotcert", rec.size(), cert_rva, cert_raw, cert_fo, kScnData | kScnRead);
    if (f.size() > kHeaders) return err("aot.internal", "PE headers overflow 0x{:x}", f.size());
    f.pad_to(text_fo);
    f.raw(exe_text_bytes(T, text_rva, ro_rva, data_rva, ro_rva + iat_off, slot, kImageBase + text_rva + T.dispatch_off));
    f.pad_to(ro_fo);
    f.raw(ro.v);
    f.pad_to(cert_fo);
    f.str(rec);
    f.pad_to(cert_fo + cert_raw);
    f.put32(checksum_at, pe_checksum(f.v, checksum_at));

    EmitResult R;
    R.bytes = std::move(f.v);
    R.symbol_name = X.plan.sym;
    R.text_bytes = T.bytes.size();
    R.rodata_bytes = ro.size();
    R.cert_bytes = rec.size();
    return R;
}

// Phase 4.6B: an executable is ET_DYN at base 0 without PT_INTERP: the kernel picks a random load address and enters _start
// directly. Nothing needs relocating: all code is RIP / PC relative. The dynamic section, read by tools only (nothing at run
// time), says that this is a program and not a library: `readelf -h` shows "DYN (Position-Independent Executable file)".
inline constexpr size_t kPieDynBytes = 48;
inline void pie_dynamic(Bytes& b) {
    for (const uint64_t v : {uint64_t(30) /*DT_FLAGS*/, uint64_t(8) /*DF_BIND_NOW*/, uint64_t(0x6FFFFFFB) /*DT_FLAGS_1*/,
                             uint64_t(0x08000001) /*DF_1_PIE | DF_1_NOW*/, uint64_t(0) /*DT_NULL*/, uint64_t(0)}) {
        b.u64(v);
    }
}

inline std::expected<EmitResult, std::string> write_elf_exe(const EmitInput& in, ExePlan X) {
    constexpr uint64_t kBase = 0;
    constexpr size_t kPage = 0x1000;
    constexpr uint16_t kPhnum = 6;
    const Plan& P = X.plan;
    const RoLayout L = ro_layout(in);
    Bytes ro_b{exe_ro_bytes(in, L, X.cfg)};
    ro_b.align(8);
    pie_dynamic(ro_b);
    const std::vector<uint8_t> ro = std::move(ro_b.v);
    const exe::ExeText T = exe::build_text(exe::Os::Linux, X.cfg, in.code, in.cap_slot_offset);
    if (!T.ok) return err("aot.internal", "unresolved label in the standalone runtime");
    const std::vector<uint8_t> note = elf_note(cert_record(in, Format::ElfExe));
    const size_t bss_size = exe::data_bytes(exe::Os::Linux, X.cfg);

    // layout: [R] ehdr phdrs .rodata .note | [RX] .text | [RW] .bss (no file bytes) | .symtab .strtab .shstrtab shdrs
    const size_t phoff = 64;
    const size_t ro_off = align_up(phoff + 56 * kPhnum, 64);
    const size_t note_off = align_up(ro_off + ro.size(), 4);
    const size_t seg1_end = note_off + note.size();
    const size_t text_off = align_up(seg1_end, kPage);
    const size_t text_end = text_off + T.bytes.size();
    const uint64_t ro_va = kBase + ro_off, text_va = kBase + text_off, bss_va = kBase + align_up(text_end, kPage);

    Bytes f;
    f.zeros(64);
    const auto phdr = [&](uint32_t type, uint32_t flags, uint64_t off, uint64_t va, uint64_t filesz, uint64_t memsz, uint64_t align) {
        f.u32(type);
        f.u32(flags);
        f.u64(off);
        f.u64(va);
        f.u64(va);  // p_paddr
        f.u64(filesz);
        f.u64(memsz);
        f.u64(align);
    };
    phdr(1 /*PT_LOAD*/, 4 /*R*/, 0, kBase, seg1_end, seg1_end, kPage);
    phdr(1, 5 /*R|X*/, text_off, text_va, T.bytes.size(), T.bytes.size(), kPage);
    phdr(1, 6 /*R|W*/, 0, bss_va, 0, bss_size, kPage);  // .bss: p_offset 0 is congruent to the page-aligned p_vaddr
    phdr(4 /*PT_NOTE*/, 4, note_off, kBase + note_off, note.size(), note.size(), 4);
    phdr(0x6474E551 /*PT_GNU_STACK*/, 6, 0, 0, 0, 0, 16);
    phdr(2 /*PT_DYNAMIC*/, 4, ro_off + ro.size() - kPieDynBytes, ro_va + ro.size() - kPieDynBytes, kPieDynBytes, kPieDynBytes, 8);
    f.pad_to(ro_off);
    f.raw(ro);
    f.pad_to(note_off);
    f.raw(note);
    f.pad_to(text_off);
    f.raw(exe_text_bytes(T, text_va, ro_va, bss_va, 0, exe_slot(in, X, T), text_va + T.dispatch_off));

    // symbols and section headers, for readelf / objdump / gdb only
    enum : uint16_t { sNull, sRo, sNote, sText, sBss, sSymtab, sStrtab, sShstr, kNsec };
    StrTab strtab(1), shstr(1);
    std::vector<ElfSym> syms(1);
    const auto sym = [&](std::string_view name, uint8_t type, uint16_t sec, uint64_t va, uint64_t size) {
        syms.push_back({strtab.add(name), st_info(kStbLocal, type), sec, va, size});
    };
    sym(P.rodata_sym, kSttObject, sRo, ro_va + L.rodata, sizeof(abi::JotRodata));
    sym(P.zero_sym, kSttObject, sRo, ro_va + L.zero, 8);
    sym(P.cert_sym, kSttObject, sRo, ro_va + L.cert, 32);
    sym(P.root_sym, kSttObject, sRo, ro_va + L.root, 32);
    if (L.pool_size != 0) sym(P.pool_sym, kSttObject, sRo, ro_va + L.pool, L.pool_size);
    sym("__jot_exe_const", kSttObject, sRo, ro_va + X.cfg.ro_const, sizeof(exe::ExeConst));
    if (!X.cfg.parallel.empty()) sym("kParallelTable", kSttObject, sRo, ro_va + X.cfg.ro_parallel, 8 + 24 * X.cfg.parallel.size());
    if (X.cfg.policy.any()) sym("__jot_exe_policy", kSttObject, sRo, ro_va + X.cfg.ro_policy, exe::policy_bytes(X.cfg).size());
    if (X.cfg.uses_cap_gate) {
        sym("__jot_cap_dispatch_linux", kSttFunc, sText, text_va + T.dispatch_off, T.dispatch_size);
        sym(kCapGateSpanName, kSttFunc, sText, text_va + T.body_off + in.code.size() - kCapGateBytes, kCapGateBytes);
    }
    sym(P.body_sym, kSttFunc, sText, text_va + T.body_off, in.code.size());
    sym("__jot_kernel_ctx", kSttObject, sBss, bss_va + exe::kCtxAt, sizeof(abi::KernelCtx));
    sym("__jot_cap_state", kSttObject, sBss, bss_va + exe::state_at(X.cfg), sizeof(exe::CapRuntimeState));
    const uint32_t first_global = uint32_t(syms.size());
    syms.push_back({strtab.add("_start"), st_info(kStbGlobal, kSttFunc), sText, text_va + T.start_off, T.start_size});

    std::vector<ElfShdr> sh(kNsec);
    const auto set = [&](uint16_t i, std::string_view nm, uint32_t type, uint64_t flags, uint64_t va, uint64_t off, uint64_t size,
                         uint64_t align, uint64_t ent, uint32_t link, uint32_t info) {
        sh[i] = ElfShdr{shstr.add(nm), type, flags, va, off, size, link, info, align, ent};
    };
    set(sRo, ".rodata", kShtProgbits, kShfAlloc, ro_va, ro_off, ro.size(), 64, 0, 0, 0);
    set(sNote, ".note.jot.cert", kShtNote, kShfAlloc, kBase + note_off, note_off, note.size(), 4, 0, 0, 0);
    set(sText, ".text", kShtProgbits, kShfAlloc | kShfExec, text_va, text_off, T.bytes.size(), 64, 0, 0, 0);
    set(sBss, ".bss", 8 /*SHT_NOBITS*/, kShfAlloc | kShfWrite, bss_va, text_end, bss_size, 64, 0, 0, 0);
    f.align(8);
    set(sSymtab, ".symtab", kShtSymtab, 0, 0, f.size(), 24 * syms.size(), 8, 24, sStrtab, first_global);
    for (const ElfSym& y : syms) elf_sym(f, y);
    set(sStrtab, ".strtab", kShtStrtab, 0, 0, f.size(), strtab.data.size(), 1, 0, 0, 0);
    f.str(strtab.data);
    const uint32_t shstr_name = shstr.add(".shstrtab");
    sh[sShstr] = ElfShdr{shstr_name, kShtStrtab, 0, 0, f.size(), shstr.data.size(), 0, 0, 1, 0};
    f.str(shstr.data);
    f.align(8);
    const size_t shoff = f.size();
    for (const ElfShdr& s : sh) elf_shdr(f, s);
    Bytes h;
    elf_ehdr(h, 3 /*ET_DYN*/, kEmX86_64, phoff, kPhnum, shoff, kNsec, sShstr, text_va + T.start_off);
    std::copy(h.v.begin(), h.v.end(), f.v.begin());

    EmitResult R;
    R.bytes = std::move(f.v);
    R.symbol_name = P.sym;
    R.text_bytes = T.bytes.size();
    R.rodata_bytes = ro.size();
    R.cert_bytes = note.size();
    return R;
}

#ifndef JOT_GENESIS_ONLY
// Phase 4.2.5: ARM64 ELF executable (static PIE like the x86-64 one, EM_AARCH64, no libc, no relocation).
// layout: [R] ehdr phdrs .rodata .note | [RX] .text = _start, __jot_cap_dispatch, the verified body | .symtab .strtab .shstrtab
// shdrs. No segment is writable: W^X holds trivially (the regions are anonymous mappings made by _start).
inline std::expected<EmitResult, std::string> write_elf_exe_a64(const EmitInput& in, const ExePlan& X) {
    constexpr uint64_t kBase = 0;
    constexpr size_t kPage = 0x1000;
    constexpr uint16_t kPhnum = 5;
    const Plan& P = X.plan;
    exe::a64::A64ExeConfig cfg;
    cfg.regions = X.cfg.regions;
    cfg.scalars = X.cfg.scalars;
    cfg.ret_void = X.plan.ret_void;
    for (size_t i = 0; i < P.params.size(); ++i) {
        if (P.params[i].cls != PClass::Int) return err(kSelfProvisioned, "'{}' is a floating-point argument: _start provisions integer arguments only", P.params[i].name);
        cfg.int_params.push_back(uint8_t(i));
    }
    const exe::a64::A64Text T = exe::a64::build_text(cfg, in.code);
    if (!T.ok) return err("aot.internal", "the AArch64 standalone runtime could not be built");
    const RoLayout L = ro_layout(in);
    Bytes ro_b{ro_bytes(in, L)};
    ro_b.align(8);
    pie_dynamic(ro_b);
    const std::vector<uint8_t> ro = std::move(ro_b.v);
    const std::vector<uint8_t> note = elf_note(cert_record(in, Format::ElfExe));

    const size_t phoff = 64;
    const size_t ro_off = align_up(phoff + 56 * kPhnum, 64);
    const size_t note_off = align_up(ro_off + ro.size(), 4);
    const size_t seg1_end = note_off + note.size();
    const size_t text_off = align_up(seg1_end, kPage);
    const uint64_t ro_va = kBase + ro_off, text_va = a64_seg_va(kBase + seg1_end, text_off);

    Bytes f;
    f.zeros(64);
    const auto phdr = [&](uint32_t type, uint32_t flags, uint64_t off, uint64_t va, uint64_t filesz, uint64_t align) {
        f.u32(type);
        f.u32(flags);
        f.u64(off);
        f.u64(va);
        f.u64(va);  // p_paddr
        f.u64(filesz);
        f.u64(filesz);
        f.u64(align);
    };
    phdr(1 /*PT_LOAD*/, 4 /*R*/, 0, kBase, seg1_end, kA64MaxPage);
    phdr(1, 5 /*R|X*/, text_off, text_va, T.bytes.size(), kA64MaxPage);
    phdr(4 /*PT_NOTE*/, 4, note_off, kBase + note_off, note.size(), 4);
    phdr(0x6474E551 /*PT_GNU_STACK*/, 6, 0, 0, 0, 16);
    phdr(2 /*PT_DYNAMIC*/, 4, ro_off + ro.size() - kPieDynBytes, ro_va + ro.size() - kPieDynBytes, kPieDynBytes, 8);
    f.pad_to(ro_off);
    f.raw(ro);
    f.pad_to(note_off);
    f.raw(note);
    f.pad_to(text_off);
    f.raw(T.bytes);

    // symbols and section headers, for readelf / objdump / gdb only
    enum : uint16_t { sNull, sRo, sNote, sText, sSymtab, sStrtab, sShstr, kNsec };
    StrTab strtab(1), shstr(1);
    std::vector<ElfSym> syms(1);
    const auto sym = [&](std::string_view name, uint8_t type, uint16_t sec, uint64_t va, uint64_t size) {
        syms.push_back({strtab.add(name), st_info(kStbLocal, type), sec, va, size});
    };
    sym(P.cert_sym, kSttObject, sRo, ro_va + L.cert, 32);
    sym(P.root_sym, kSttObject, sRo, ro_va + L.root, 32);
    sym("__jot_cap_dispatch", kSttFunc, sText, text_va + T.dispatch_off, T.dispatch_size);
    sym(P.body_sym, kSttFunc, sText, text_va + T.body_off, in.code.size());
    const uint32_t first_global = uint32_t(syms.size());
    syms.push_back({strtab.add("_start"), st_info(kStbGlobal, kSttFunc), sText, text_va + T.start_off, T.start_size});

    std::vector<ElfShdr> sh(kNsec);
    const auto set = [&](uint16_t i, std::string_view nm, uint32_t type, uint64_t flags, uint64_t va, uint64_t off, uint64_t size,
                         uint64_t align, uint64_t ent, uint32_t link, uint32_t info) {
        sh[i] = ElfShdr{shstr.add(nm), type, flags, va, off, size, link, info, align, ent};
    };
    set(sRo, ".rodata", kShtProgbits, kShfAlloc, ro_va, ro_off, ro.size(), 64, 0, 0, 0);
    set(sNote, ".note.jot.cert", kShtNote, kShfAlloc, kBase + note_off, note_off, note.size(), 4, 0, 0, 0);
    set(sText, ".text", kShtProgbits, kShfAlloc | kShfExec, text_va, text_off, T.bytes.size(), 64, 0, 0, 0);
    f.align(8);
    set(sSymtab, ".symtab", kShtSymtab, 0, 0, f.size(), 24 * syms.size(), 8, 24, sStrtab, first_global);
    for (const ElfSym& y : syms) elf_sym(f, y);
    set(sStrtab, ".strtab", kShtStrtab, 0, 0, f.size(), strtab.data.size(), 1, 0, 0, 0);
    f.str(strtab.data);
    const uint32_t shstr_name = shstr.add(".shstrtab");
    sh[sShstr] = ElfShdr{shstr_name, kShtStrtab, 0, 0, f.size(), shstr.data.size(), 0, 0, 1, 0};
    f.str(shstr.data);
    f.align(8);
    const size_t shoff = f.size();
    for (const ElfShdr& s : sh) elf_shdr(f, s);
    Bytes h;
    elf_ehdr(h, 3 /*ET_DYN*/, kEmAarch64, phoff, kPhnum, shoff, kNsec, sShstr, text_va + T.start_off);
    std::copy(h.v.begin(), h.v.end(), f.v.begin());

    EmitResult R;
    R.bytes = std::move(f.v);
    R.symbol_name = P.sym;
    R.text_bytes = T.bytes.size();
    R.rodata_bytes = ro.size();
    R.cert_bytes = note.size();
    return R;
}

// =====================================================================================================================
// FFI header generation
// =====================================================================================================================
inline const char* c_scalar(ScalarTy t) {
    switch (t) {
        case ScalarTy::Bool: return "bool";
        case ScalarTy::I8: return "int8_t";
        case ScalarTy::I16: return "int16_t";
        case ScalarTy::I32: return "int32_t";
        case ScalarTy::I64: return "int64_t";
        case ScalarTy::U8: return "uint8_t";
        case ScalarTy::U16: return "uint16_t";
        case ScalarTy::U32: return "uint32_t";
        case ScalarTy::U64: return "uint64_t";
        case ScalarTy::F32: return "float";
        case ScalarTy::F64: return "double";
    }
    return "?";
}
inline const char* rs_scalar(ScalarTy t) {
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

// A field / element type: scalar, SIMD (lane array) or declared @type.
struct FieldTy {
    std::string c, rs;
    size_t count = 0;  // 0: not an array
};
inline std::optional<FieldTy> field_ty(const TypeRegistry& R, std::string_view t) {
    if (auto s = parse_scalar(t)) return FieldTy{c_scalar(*s), rs_scalar(*s), 0};
    if (auto v = parse_vec(t)) return FieldTy{c_scalar(vec_elem(*v)), rs_scalar(vec_elem(*v)), vec_lanes(*v)};
    if (R.is_composite(t)) return FieldTy{std::string(t), std::string(t), 0};
    return std::nullopt;
}

// Every keyword / reserved identifier of C23, C++23 (including the alternative operator tokens and the coroutine / concept
// keywords), Rust 2024 (strict, reserved and weak keywords), plus the <stdint.h> / <stddef.h> / <stdbool.h> type names and
// object-like macros the generated header includes. A declared name that is one of these is escaped (see NameScope).
inline bool is_reserved_word(std::string_view s) {
    static constexpr std::string_view kWords[] = {
        // C23
        "alignas", "alignof", "auto", "bool", "break", "case", "char", "const", "constexpr", "continue", "default", "do", "double",
        "else", "enum", "extern", "false", "float", "for", "goto", "if", "inline", "int", "long", "nullptr", "register",
        "restrict", "return", "short", "signed", "sizeof", "static", "static_assert", "struct", "switch", "thread_local", "true",
        "typedef", "typeof", "typeof_unqual", "union", "unsigned", "void", "volatile", "while", "_Alignas", "_Alignof", "_Atomic",
        "_BitInt", "_Bool", "_Complex", "_Decimal128", "_Decimal32", "_Decimal64", "_Generic", "_Imaginary", "_Noreturn",
        "_Static_assert", "_Thread_local", "asm", "fortran",
        // C++23 (keywords and alternative tokens)
        "and", "and_eq", "bitand", "bitor", "catch", "char8_t", "char16_t", "char32_t", "class", "co_await", "co_return",
        "co_yield", "compl", "concept", "const_cast", "consteval", "constinit", "decltype", "delete", "dynamic_cast", "explicit",
        "export", "friend", "mutable", "namespace", "new", "noexcept", "not", "not_eq", "operator", "or", "or_eq", "private",
        "protected", "public", "reinterpret_cast", "requires", "static_cast", "template", "this", "throw", "try", "typeid",
        "typename", "using", "virtual", "wchar_t", "xor", "xor_eq", "import", "module", "final", "override", "transaction_safe",
        "transaction_safe_dynamic", "atomic_cancel", "atomic_commit", "atomic_noexcept", "reflexpr", "synchronized",
        // Rust 2024 (strict, reserved, weak)
        "as", "async", "await", "crate", "dyn", "fn", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref",
        "self", "Self", "super", "trait", "type", "unsafe", "use", "where", "abstract", "become", "box", "macro", "priv",
        "unsized", "yield", "gen", "macro_rules", "raw", "safe", "_",
        // header-visible type names and object-like macros
        "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t", "size_t", "ptrdiff_t",
        "intptr_t", "uintptr_t", "intmax_t", "uintmax_t", "max_align_t", "nullptr_t", "NULL", "offsetof", "unreachable",
        "__bool_true_false_are_defined"};
    for (std::string_view w : kWords) {
        if (s == w) return true;
    }
    // <stdint.h> limit / constant macros (INT8_MAX, UINT64_C, SIZE_WIDTH, ...) and the header's own JOT_* macros.
    for (std::string_view p : {"INT", "UINT", "SIZE_", "PTRDIFF_", "SIG_ATOMIC_", "WCHAR_", "WINT_", "JOT_"}) {
        if (s.starts_with(p)) return true;
    }
    return false;
}

// One C / Rust member scope (a struct, a union, a parameter list). Every declared name the scope will hold is reserved
// up front, so an escaped keyword never takes a name the user declared (`class` + `class_` -> `class_1` + `class_`), and
// synthesized padding never collides with a declared field (`_jot_pad0` declared -> padding `_jot_pad1`).
struct NameScope {
    std::set<std::string, std::less<>> used;

    template <class Names>
    explicit NameScope(const Names& declared) {
        for (const auto& n : declared) {
            if (!is_reserved_word(n)) used.insert(std::string(n));
        }
    }
    bool take(std::string n) { return used.insert(std::move(n)).second; }
    // The emitted spelling of a declared name: itself, or (a keyword / reserved identifier) a fresh escaped spelling.
    std::string declare(std::string_view n) {
        if (!is_reserved_word(n)) return std::string(n);
        const std::string base = n == "_" ? std::string("_f") : std::string(n);
        if (std::string e = base + "_"; take(e)) return e;
        for (size_t k = 1;; ++k) {
            if (std::string e = std::format("{}_{}", base, k); take(e)) return e;
        }
    }
    std::string pad() {
        for (size_t k = 0;; ++k) {
            if (std::string e = std::format("_jot_pad{}", k); take(e)) return e;
        }
    }
};

template <class F>
inline std::vector<std::string_view> names_of(const std::vector<F>& xs) {
    std::vector<std::string_view> v;
    for (const F& x : xs) v.push_back(x.name);
    return v;
}

// One emitted @type, in dependency (topological) order.
struct TypeItem {
    bool is_enum = false;
    const StructDecl* s = nullptr;
    const EnumDecl* e = nullptr;
    const std::string& name() const { return is_enum ? e->name : s->name; }
};

inline std::expected<std::vector<TypeItem>, std::string> topo_types(const TypeRegistry& R) {
    std::vector<TypeItem> all, out;
    for (const StructDecl& s : R.structs) all.push_back(TypeItem{false, &s, nullptr});
    for (const EnumDecl& e : R.enums) all.push_back(TypeItem{true, nullptr, &e});
    std::map<std::string, int, std::less<>> state;  // 0 new, 1 visiting, 2 done
    auto deps = [&](const TypeItem& t) {
        std::vector<std::string> d;
        if (!t.is_enum) {
            for (const auto& fl : t.s->fields) d.push_back(fl.type_name);
        } else {
            for (const auto& v : t.e->variants)
                for (const auto& fl : v.fields) d.push_back(fl.type_name);
        }
        return d;
    };
    auto find = [&](std::string_view n) -> const TypeItem* {
        for (const TypeItem& t : all) {
            if (t.name() == n) return &t;
        }
        return nullptr;
    };
    std::string cycle;
    auto visit = [&](auto&& self, const TypeItem& t, unsigned depth) -> bool {
        int& st = state[t.name()];
        if (st == 2) return true;
        if (st == 1 || depth > 64) {
            cycle = t.name();
            return false;
        }
        st = 1;
        for (const std::string& d : deps(t)) {
            if (const TypeItem* u = find(d)) {
                if (!self(self, *u, depth + 1)) return false;
            }
        }
        state[t.name()] = 2;
        out.push_back(t);
        return true;
    };
    for (const TypeItem& t : all) {
        if (!visit(visit, t, 0)) return err("aot.type_cycle", "@type {} is part of a cycle", cycle);
    }
    return out;
}

struct HeaderModel {
    Plan plan;
    TypeRegistry reg;
    std::vector<TypeItem> types;
};

inline std::expected<HeaderModel, std::string> header_model(const EmitInput& in) {
    auto P = make_plan(in);
    if (!P) return std::unexpected(P.error());
    HeaderModel M;
    M.plan = std::move(*P);
    TypeCheckResult tc = parse_and_verify_types(*in.ir);
    if (!tc.ok) {
        const std::string first = tc.diagnostics.empty() ? std::string("?") : tc.diagnostics.front().code + " " + tc.diagnostics.front().message;
        return err("aot.type_layout", "@type declarations do not verify: {}", first);
    }
    M.reg = std::move(tc.registry);
    for (const StructDecl& s : M.reg.structs) {
        if (is_reserved_word(s.name)) return err("aot.bad_type_name", "@type {} is a C / C++ / Rust keyword or reserved name", s.name);
    }
    for (const EnumDecl& e : M.reg.enums) {
        if (is_reserved_word(e.name)) return err("aot.bad_type_name", "@type {} is a C / C++ / Rust keyword or reserved name", e.name);
    }
    auto order = topo_types(M.reg);
    if (!order) return std::unexpected(order.error());
    M.types = std::move(*order);
    for (const ParamPlan& q : M.plan.params) {
        if (q.is_region && !field_ty(M.reg, q.elem_type)) {
            return err("aot.unsupported_abi", "region '{}' element type '{}' has no C / Rust spelling", q.name, q.elem_type);
        }
    }
    return M;
}

// A laid-out member list: fields sorted by offset with explicit padding arrays in every gap.
struct Member {
    std::string name;
    FieldTy ty;
    size_t offset = 0, size = 0;
    bool pad = false;
};
template <class F>
inline std::expected<std::vector<Member>, std::string> lay_out(const TypeRegistry& R, const std::vector<F>& fields, size_t base,
                                                               size_t total, std::string_view owner) {
    std::vector<const F*> fs;
    for (const F& x : fields) fs.push_back(&x);
    std::stable_sort(fs.begin(), fs.end(), [](const F* a, const F* b) { return a->offset < b->offset; });
    std::vector<Member> m;
    size_t at = base;
    NameScope scope(names_of(fields));
    std::map<const F*, std::string> spelled;  // declaration order decides which escaped spelling each name gets
    for (const F& x : fields) spelled[&x] = scope.declare(x.name);
    for (const F* x : fs) {
        auto t = field_ty(R, x->type_name);
        if (!t) return err("aot.unsupported_abi", "{}.{}: type '{}' has no C / Rust spelling", owner, x->name, x->type_name);
        const size_t o = base + x->offset;
        if (o < at) return err("aot.type_layout", "{}.{} overlaps the previous field", owner, x->name);
        if (o > at) m.push_back(Member{scope.pad(), FieldTy{"uint8_t", "u8", o - at}, at, o - at, true});
        m.push_back(Member{spelled.at(x), *t, o, x->size, false});
        at = o + x->size;
    }
    if (total > at) m.push_back(Member{scope.pad(), FieldTy{"uint8_t", "u8", total - at}, at, total - at, true});
    return m;
}

inline std::string c_decl(const Member& m, bool first, size_t align) {
    std::string s = "    ";
    if (first) s += std::format("JOT_ALIGNAS({}) ", align);
    s += m.ty.c + " " + m.name;
    if (m.ty.count) s += std::format("[{}]", m.ty.count);
    return s + ";\n";
}
inline std::string rs_decl(const Member& m) {
    if (m.ty.count) return std::format("    pub {}: [{}; {}],\n", m.name, m.ty.rs, m.ty.count);
    return std::format("    pub {}: {},\n", m.name, m.ty.rs);
}

inline std::string c_param_type(const TypeRegistry& R, const ParamPlan& q) {
    if (q.is_region) return std::format("{}{}*", q.is_mut ? "" : "const ", field_ty(R, q.elem_type)->c);
    return c_scalar(q.norm);
}
inline std::string rs_param_type(const TypeRegistry& R, const ParamPlan& q) {
    if (q.is_region) return std::format("*{} {}", q.is_mut ? "mut" : "const", field_ty(R, q.elem_type)->rs);
    return rs_scalar(q.norm);
}

inline std::string upper(std::string_view s) {
    std::string o(s);
    for (char& c : o) {
        if (c >= 'a' && c <= 'z') c = char(c - 'a' + 'A');
    }
    return o;
}

// Comment lines: provenance + the caller-side preconditions (the runtime gate's checks, which the thunk does not repeat).
inline std::vector<std::string> doc_lines_raw(const EmitInput& in, const Plan& P) {
    const IrContract& c = P.contract;
    std::vector<std::string> d;
    d.push_back(std::format("jot AOT FFI binding ({}) -- generated by jot build; do not edit.", kAotRecordSchema));
    d.push_back(std::format("unit           {}", in.unit_name));
    d.push_back(std::format("symbol         {}  (x86-64: Win64 C ABI in coff/dll, SysV AMD64 C ABI in elf-obj/elf-so; ARM64: AAPCS64)",
                            P.sym));
    d.push_back(std::format("sha256_ir      {}", to_hex(in.ir_root)));
    d.push_back(std::format("sha256_code    {}", to_hex(in.sha256_code)));
    d.push_back(std::format("cert_digest    {}", to_hex(in.cert_digest)));
    d.push_back(std::format("cert_schema    {}", in.cert_schema));
    d.push_back(std::format("hybrid_schema  {}", in.hybrid_schema.empty() ? "none" : in.hybrid_schema));
    d.push_back(std::format("fp.mode        {} (ftz_daz={}): call with the default FP environment (round-to-nearest, no FTZ/DAZ,",
                            c.fp_mode.empty() ? "?" : c.fp_mode, c.ftz_daz.empty() ? "?" : c.ftz_daz));
    d.push_back("               exceptions masked)");
    d.push_back("caller preconditions (verified by the jot runtime gate; the standalone thunk trusts the caller):");
    for (const auto& p : c.params) {
        if (!p.is_region) continue;
        d.push_back(std::format("  {}: {} -> {} elements readable{}, non-NULL unless empty, aligned to {} B", p.name, p.type_text,
                                p.len_expr, p.is_mut ? " and writable" : "", p.req_align));
    }
    for (const auto& [a, b] : c.disjoint_pairs) d.push_back(std::format("  region.disjoint({}, {})", a, b));
    for (uint8_t i : c.pow2_params) {
        if (i < c.params.size()) d.push_back(std::format("  proof.pow2({}): a power of two", c.params[i].name));
    }
    for (const auto& r : c.borrow_reqs) {
        if (r.exclusive && r.param_index < c.params.size()) {
            d.push_back(std::format("  proof.borrow({}, exclusive): byte-disjoint from every other region", c.params[r.param_index].name));
        }
    }
    for (const auto& r : c.arena_reqs) {
        if (r.param_index < c.params.size()) {
            d.push_back(std::format("  arena.reserve_va({}, max_bytes = {}, align = {})", c.params[r.param_index].name, r.max_bytes, r.align));
        }
    }
    return d;
}

// Comment-safe text: printable ASCII only, and neither "*/" nor "/*" survives (a C block comment can be neither
// terminated nor nested by provenance text), so no input string can break out of the generated C / Rust comments.
inline std::string comment_safe(std::string_view s) {
    std::string o;
    o.reserve(s.size());
    for (char ch : s) {
        const char c = (ch < 0x20 || ch > 0x7e) ? '?' : ch;
        if (!o.empty() && ((o.back() == '*' && c == '/') || (o.back() == '/' && c == '*'))) o.push_back(' ');
        o.push_back(c);
    }
    return o;
}

inline std::vector<std::string> doc_lines(const EmitInput& in, const Plan& P) {
    std::vector<std::string> d = doc_lines_raw(in, P);
    for (std::string& l : d) l = comment_safe(l);
    return d;
}

std::expected<void, std::string> check_kernel_unit(const EmitInput& in);                       // jot_kernel_emit.hpp
std::expected<EmitResult, std::string> write_elf_kernel(const EmitInput& in, ExePlan X);
#endif  // JOT_GENESIS_ONLY: ARM64 executables, FFI header generation

}  // namespace detail

// =====================================================================================================================
// Public API
// =====================================================================================================================
inline std::expected<EmitResult, std::string> emit_binary(const EmitInput& in, Format fmt) {
    if (in.arch == Arch::Arm64 && fmt != Format::ElfObj && fmt != Format::ElfSo && fmt != Format::ElfExe) {
        return detail::err("aot.unsupported_format", "--format {} is x86-64 only (ARM64 emits elf-obj, elf-so and elf-exe)", format_name(fmt));
    }
#ifndef JOT_GENESIS_ONLY
    if (is_kernel(fmt)) {
        if (auto ok = detail::check_kernel_unit(in); !ok) return std::unexpected(ok.error());
        auto X = detail::make_exe_plan(in, /*kernel=*/true);
        if (!X) return std::unexpected(X.error());
        return detail::write_elf_kernel(in, std::move(*X));
    }
#endif
    if (is_exe(fmt)) {
        auto X = detail::make_exe_plan(in);
        if (!X) return std::unexpected(X.error());
#ifndef JOT_GENESIS_ONLY
        if (in.arch == Arch::Arm64) return detail::write_elf_exe_a64(in, *X);
#else
        // Phase 4.10D: only the handlers of the basic operations 1..8 are compiled in
        if (in.arch != Arch::X86_64 || X->cfg.ext_ops != 0 || X->cfg.ext_ops_hi != 0 || X->cfg.ext_ops_v016 != 0 ||
            X->cfg.ext_ops_v033 != 0 || X->cfg.ext_ops_v038 != 0) {
            return detail::err("aot.genesis_basic_ops", "'{}' uses a capability operation outside 1..8: jot_genesis builds basic x86-64 programs only", in.unit_name);
        }
#endif
        return fmt == Format::PeExe ? detail::write_pe_exe(in, std::move(*X)) : detail::write_elf_exe(in, std::move(*X));
    }
#ifndef JOT_GENESIS_ONLY
    auto P = detail::make_plan(in);
    if (!P) return std::unexpected(P.error());
    switch (fmt) {
        case Format::CoffObj: return detail::write_coff(in, *P);
        case Format::PeDll: return detail::write_pe_dll(in, *P);
        case Format::ElfObj: return detail::write_elf_obj(in, *P);
        case Format::ElfSo: return detail::write_elf_so(in, *P);
        case Format::PeExe:
        case Format::ElfExe:
        case Format::ElfKernel: break;  // handled above
    }
#endif
    return detail::err("aot.unsupported_format", "unknown format");
}

#ifndef JOT_GENESIS_ONLY
inline std::expected<std::string, std::string> emit_c_header(const EmitInput& in) {
    using namespace detail;
    auto M = header_model(in);
    if (!M) return std::unexpected(M.error());
    const Plan& P = M->plan;
    const std::string guard = "JOT_AOT_" + upper(in.unit_name) + "_H";
    std::string h;
    h += "/*\n";
    for (const std::string& l : doc_lines(in, P)) h += " * " + l + "\n";
    h += " */\n";
    h += std::format("#ifndef {0}\n#define {0}\n\n", guard);
    h += "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n\n";
    h += "#ifndef JOT_AOT_COMPAT_DEFINED\n#define JOT_AOT_COMPAT_DEFINED 1\n";
    h += "#if defined(__cplusplus)\n";
    h += "#define JOT_ALIGNAS(a) alignas(a)\n#define JOT_ALIGNOF(t) alignof(t)\n#define JOT_STATIC_ASSERT(c, m) static_assert(c, m)\n";
    h += "#else\n";
    h += "#define JOT_ALIGNAS(a) _Alignas(a)\n#define JOT_ALIGNOF(t) _Alignof(t)\n#define JOT_STATIC_ASSERT(c, m) _Static_assert(c, m)\n";
    h += "#endif\n#endif\n\n";
    h += "#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n";
    for (const TypeItem& t : M->types) {
        if (!t.is_enum) {
            const StructDecl& s = *t.s;
            auto mem = lay_out(M->reg, s.fields, 0, s.size, s.name);
            if (!mem) return std::unexpected(mem.error());
            h += std::format("/* @type struct {}: size={} align={} */\n", s.name, s.size, s.align);
            h += std::format("typedef struct {} {{\n", s.name);
            for (size_t i = 0; i < mem->size(); ++i) h += c_decl((*mem)[i], i == 0, s.align);
            h += std::format("}} {};\n", s.name);
            h += std::format("JOT_STATIC_ASSERT(sizeof({0}) == {1}, \"{0}: size\");\n", s.name, s.size);
            h += std::format("JOT_STATIC_ASSERT(JOT_ALIGNOF({0}) == {1}, \"{0}: align\");\n", s.name, s.align);
            for (const Member& m : *mem) {
                if (!m.pad) h += std::format("JOT_STATIC_ASSERT(offsetof({0}, {1}) == {2}, \"{0}.{1}: offset\");\n", s.name, m.name, m.offset);
            }
            h += "\n";
            continue;
        }
        const EnumDecl& e = *t.e;
        h += std::format("/* @type enum {}: tag_type={} tag_offset={} payload_offset={} size={} align={} */\n", e.name, scalar_name(e.tag_type),
                         e.tag_offset, e.payload_offset, e.size, e.align);
        for (const EnumVariant& v : e.variants) {
            h += std::format("#define {}_TAG_{} (({}){}u)\n", e.name, v.name, c_scalar(e.tag_type), v.tag);
        }
        size_t union_size = 0, union_align = 1;
        std::vector<const EnumVariant*> payload;
        for (const EnumVariant& v : e.variants) {
            if (v.fields.empty()) continue;
            payload.push_back(&v);
            union_align = std::max(union_align, v.payload_align);
        }
        for (const EnumVariant* v : payload) {
            const size_t vsize = align_up(v->payload_size, v->payload_align);
            union_size = std::max(union_size, vsize);
            auto mem = lay_out(M->reg, v->fields, 0, vsize, e.name + "." + v->name);
            if (!mem) return std::unexpected(mem.error());
            const std::string vn = e.name + "_" + v->name;
            h += std::format("typedef struct {} {{\n", vn);
            for (size_t i = 0; i < mem->size(); ++i) h += c_decl((*mem)[i], i == 0, v->payload_align);
            h += std::format("}} {};\n", vn);
            for (const Member& m : *mem) {
                if (!m.pad) h += std::format("JOT_STATIC_ASSERT(offsetof({0}, {1}) == {2}, \"{0}.{1}: offset\");\n", vn, m.name, m.offset);
            }
        }
        union_size = align_up(union_size, union_align);
        if (!payload.empty()) {
            h += std::format("typedef union {}_Payload {{\n", e.name);
            NameScope scope(names_of(e.variants));
            for (const EnumVariant* v : payload) h += std::format("    {}_{} {};\n", e.name, v->name, scope.declare(v->name));
            h += std::format("}} {}_Payload;\n", e.name);
            h += std::format("JOT_STATIC_ASSERT(sizeof({0}_Payload) == {1}, \"{0}_Payload: size\");\n", e.name, union_size);
        }
        // the enum itself: [pad] tag [pad] payload [pad]
        h += std::format("typedef struct {} {{\n", e.name);
        std::vector<Member> mem;
        size_t at = 0;
        NameScope scope(std::array<std::string_view, 2>{"tag", "payload"});
        auto pad = [&](size_t to) {
            if (to > at) mem.push_back(Member{scope.pad(), FieldTy{"uint8_t", "u8", to - at}, at, to - at, true});
            at = std::max(at, to);
        };
        pad(e.tag_offset);
        mem.push_back(Member{"tag", FieldTy{c_scalar(e.tag_type), rs_scalar(e.tag_type), 0}, e.tag_offset, scalar_size(e.tag_type), false});
        at = e.tag_offset + scalar_size(e.tag_type);
        if (!payload.empty()) {
            pad(e.payload_offset);
            mem.push_back(Member{"payload", FieldTy{e.name + "_Payload", e.name + "_Payload", 0}, e.payload_offset, union_size, false});
            at = e.payload_offset + union_size;
        }
        pad(e.size);
        if (at != e.size) return err("aot.type_layout", "enum {} payload exceeds its size", e.name);
        for (size_t i = 0; i < mem.size(); ++i) h += c_decl(mem[i], i == 0, e.align);
        h += std::format("}} {};\n", e.name);
        h += std::format("JOT_STATIC_ASSERT(sizeof({0}) == {1}, \"{0}: size\");\n", e.name, e.size);
        h += std::format("JOT_STATIC_ASSERT(JOT_ALIGNOF({0}) == {1}, \"{0}: align\");\n", e.name, e.align);
        for (const Member& m : mem) {
            if (!m.pad) h += std::format("JOT_STATIC_ASSERT(offsetof({0}, {1}) == {2}, \"{0}.{1}: offset\");\n", e.name, m.name, m.offset);
        }
        h += "\n";
    }
    std::string params;
    NameScope pscope(names_of(P.params));
    for (const ParamPlan& q : P.params) {
        if (!params.empty()) params += ", ";
        params += c_param_type(M->reg, q) + " " + pscope.declare(q.name);
    }
    if (params.empty()) params = "void";
    h += std::format("{} {}({});\n", P.ret_void ? "void" : c_scalar(P.ret), P.sym, params);
    h += std::format("extern const uint8_t {}[32];\n", P.cert_sym);
    h += std::format("extern const uint8_t {}[32];\n\n", P.root_sym);
    h += "#ifdef __cplusplus\n}  /* extern \"C\" */\n#endif\n\n";
    h += std::format("#endif /* {} */\n", guard);
    return h;
}

inline std::expected<std::string, std::string> emit_rust_ffi(const EmitInput& in) {
    using namespace detail;
    auto M = header_model(in);
    if (!M) return std::unexpected(M.error());
    const Plan& P = M->plan;
    constexpr std::string_view kAllow = "#[allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code)]\n";
    std::string r;
    for (const std::string& l : doc_lines(in, P)) r += "// " + l + "\n";
    r += "\n";
    auto asserts = [&](std::string_view ty, size_t size, size_t align, const std::vector<Member>& mem) {
        r += std::format("const _: () = assert!(core::mem::size_of::<{}>() == {});\n", ty, size);
        if (align) r += std::format("const _: () = assert!(core::mem::align_of::<{}>() == {});\n", ty, align);
        for (const Member& m : mem) {
            if (!m.pad) r += std::format("const _: () = assert!(core::mem::offset_of!({}, {}) == {});\n", ty, m.name, m.offset);
        }
    };
    for (const TypeItem& t : M->types) {
        if (!t.is_enum) {
            const StructDecl& s = *t.s;
            auto mem = lay_out(M->reg, s.fields, 0, s.size, s.name);
            if (!mem) return std::unexpected(mem.error());
            r += std::format("/// @type struct {}: size={} align={}\n", s.name, s.size, s.align);
            r += std::format("#[repr(C, align({}))]\n#[derive(Clone, Copy)]\n{}pub struct {} {{\n", s.align, kAllow, s.name);
            for (const Member& m : *mem) r += rs_decl(m);
            r += "}\n";
            asserts(s.name, s.size, s.align, *mem);
            r += "\n";
            continue;
        }
        const EnumDecl& e = *t.e;
        r += std::format("/// @type enum {}: tag_type={} tag_offset={} payload_offset={} size={} align={}\n", e.name, scalar_name(e.tag_type),
                         e.tag_offset, e.payload_offset, e.size, e.align);
        for (const EnumVariant& v : e.variants) {
            r += std::format("{}pub const {}_TAG_{}: {} = {};\n", kAllow, e.name, v.name, rs_scalar(e.tag_type), v.tag);
        }
        size_t union_size = 0, union_align = 1;
        std::vector<const EnumVariant*> payload;
        for (const EnumVariant& v : e.variants) {
            if (v.fields.empty()) continue;
            payload.push_back(&v);
            union_align = std::max(union_align, v.payload_align);
        }
        for (const EnumVariant* v : payload) {
            const size_t vsize = align_up(v->payload_size, v->payload_align);
            union_size = std::max(union_size, vsize);
            auto mem = lay_out(M->reg, v->fields, 0, vsize, e.name + "." + v->name);
            if (!mem) return std::unexpected(mem.error());
            const std::string vn = e.name + "_" + v->name;
            r += std::format("#[repr(C, align({}))]\n#[derive(Clone, Copy)]\n{}pub struct {} {{\n", v->payload_align, kAllow, vn);
            for (const Member& m : *mem) r += rs_decl(m);
            r += "}\n";
            asserts(vn, vsize, 0, *mem);
        }
        union_size = align_up(union_size, union_align);
        if (!payload.empty()) {
            r += std::format("#[repr(C)]\n#[derive(Clone, Copy)]\n{}pub union {}_Payload {{\n", kAllow, e.name);
            NameScope scope(names_of(e.variants));
            for (const EnumVariant* v : payload) r += std::format("    pub {}: {}_{},\n", scope.declare(v->name), e.name, v->name);
            r += "}\n";
            r += std::format("const _: () = assert!(core::mem::size_of::<{}_Payload>() == {});\n", e.name, union_size);
        }
        std::vector<Member> mem;
        size_t at = 0;
        NameScope scope(std::array<std::string_view, 2>{"tag", "payload"});
        auto pad = [&](size_t to) {
            if (to > at) mem.push_back(Member{scope.pad(), FieldTy{"uint8_t", "u8", to - at}, at, to - at, true});
            at = std::max(at, to);
        };
        pad(e.tag_offset);
        mem.push_back(Member{"tag", FieldTy{c_scalar(e.tag_type), rs_scalar(e.tag_type), 0}, e.tag_offset, scalar_size(e.tag_type), false});
        at = e.tag_offset + scalar_size(e.tag_type);
        if (!payload.empty()) {
            pad(e.payload_offset);
            mem.push_back(Member{"payload", FieldTy{e.name + "_Payload", e.name + "_Payload", 0}, e.payload_offset, union_size, false});
            at = e.payload_offset + union_size;
        }
        pad(e.size);
        if (at != e.size) return err("aot.type_layout", "enum {} payload exceeds its size", e.name);
        r += std::format("#[repr(C, align({}))]\n#[derive(Clone, Copy)]\n{}pub struct {} {{\n", e.align, kAllow, e.name);
        for (const Member& m : mem) r += rs_decl(m);
        r += "}\n";
        asserts(e.name, e.size, e.align, mem);
        r += "\n";
    }
    std::string params;
    NameScope pscope(names_of(P.params));
    for (const ParamPlan& q : P.params) {
        if (!params.empty()) params += ", ";
        params += pscope.declare(q.name) + ": " + rs_param_type(M->reg, q);
    }
    r += kAllow;
    r += "unsafe extern \"C\" {\n";
    r += std::format("    pub fn {}({}){};\n", P.sym, params, P.ret_void ? std::string() : std::string(" -> ") + rs_scalar(P.ret));
    r += std::format("    pub static {}: [u8; 32];\n", P.cert_sym);
    r += std::format("    pub static {}: [u8; 32];\n", P.root_sym);
    r += "}\n";
    return r;
}

// ---- Phase 4.7C (PHASE_4_7_SPEC section C6): the .jotmap PC-to-line table ---------------------------------------------------
// A compact, read-only, NON-executable sidecar (`jot build ... --emit-map` writes <out>.jotmap next to the artifact; `jot run`
// builds the same table in memory for its fault handler). It is never part of the emitted PE / ELF image -- section counts,
// layouts and every pinned artifact byte stay exactly as before -- and never part of sha256_code, cert_digest or a verdict:
// it is bound to the verified code it describes by that code's sha256_code and to its own bytes by a trailing SHA-256.
//
//   "JOT-MAP/1\0"  sha256_code[32]  str unit
//   uleb files { str path }                       (file 0 = the entry .jots: its path as given to jot build / jot run)
//   uleb fns   { uleb offset  uleb size  str name } (verified function spans, entry first)
//   uleb rows  { uleb dpc  uleb file_id  sleb dline } (pc ascending, delta-encoded; line 0 = no source, e.g. nop padding / gate)
//   sha256[32] of every byte before it
// (str = uleb length + bytes; uleb / sleb = LEB128.) A row covers [pc, next row's pc).
inline constexpr std::string_view kJotMapMagic{"JOT-MAP/1\0", 10};
struct JotMapRow {
    uint32_t pc = 0;
    uint16_t file_id = 0;
    uint32_t line = 0;
};
struct JotMapFn {
    uint32_t offset = 0, size = 0;
    std::string name;
};
struct JotMap {
    Digest sha256_code{};
    std::string unit;
    std::vector<std::string> files;
    std::vector<JotMapFn> fns;
    std::vector<JotMapRow> rows;
    // "<unit>:<fn> (<file>:<line>)" of a code offset; "" (unmapped) for an offset outside every verified function span
    // [offset, offset + size): such a pc is not attributed to the nearest or last row
    std::string describe(uint32_t pc) const {
        const JotMapFn* f = nullptr;
        for (const JotMapFn& x : fns) {
            if (pc >= x.offset && pc - x.offset < x.size) f = &x;
        }
        if (f == nullptr) return {};
        const JotMapRow* r = nullptr;
        for (const JotMapRow& x : rows) {
            if (x.pc > pc) break;
            r = &x;
        }
        if (r != nullptr && r->pc < f->offset) r = nullptr;  // the last row before the span belongs to other code
        std::string s = unit + ":" + f->name;
        if (r != nullptr && r->line != 0) {
            const std::string file = r->file_id < files.size() && !files[r->file_id].empty() ? files[r->file_id] : std::string("<unit>");
            s += std::format(" ({}:{})", file, r->line);
        }
        return s;
    }
};
// The rows of a provenance map: one per change of (file, line), the call-site line for inlined code, and one at the start of
// every function span (Phase 4.7.5B: describe() never borrows a row of the code in front of a span, so a span whose first
// statement repeats the previous line would otherwise lose its line). `entry` is the path of the entry .jots as the command
// line gave it: file 0 of the table (the provenance names the entry file "")
inline JotMap jotmap_from(std::string unit, const Digest& sha256_code, std::span<const ProvenanceEntry> prov, std::span<const std::string> files,
                          std::span<const FunctionSpan> spans, std::string_view entry = {}) {
    JotMap m;
    m.sha256_code = sha256_code;
    m.unit = std::move(unit);
    m.files.assign(files.begin(), files.end());
    if (m.files.empty()) m.files.push_back("");
    if (m.files[0].empty()) m.files[0] = std::string(entry);
    std::vector<uint32_t> starts;
    for (const FunctionSpan& f : spans) {
        m.fns.push_back(JotMapFn{f.offset, f.size, f.name});
        starts.push_back(f.offset);
    }
    std::ranges::sort(starts);
    size_t next_start = 0;
    for (const ProvenanceEntry& e : prov) {
        JotMapRow row{uint32_t(e.pc_offset), e.src_file_id, e.src_line};
        // the last span start in (previous row, this pc] that has no row yet: this statement opens that span
        std::optional<uint32_t> opens;
        while (next_start < starts.size() && starts[next_start] <= row.pc) {
            if (m.rows.empty() || m.rows.back().pc < starts[next_start]) opens = starts[next_start];
            ++next_start;
        }
        if (!m.rows.empty() && m.rows.back().pc >= row.pc) continue;
        if (opens) {
            row.pc = *opens;
        } else if (!m.rows.empty() && m.rows.back().file_id == row.file_id && m.rows.back().line == row.line) {
            continue;
        }
        m.rows.push_back(row);
    }
    return m;
}
inline std::vector<uint8_t> encode_jotmap(const JotMap& m) {
    std::vector<uint8_t> o(kJotMapMagic.begin(), kJotMapMagic.end());
    auto uleb = [&](uint64_t v) {
        do {
            uint8_t b = uint8_t(v & 0x7F);
            v >>= 7;
            o.push_back(uint8_t(b | (v ? 0x80 : 0)));
        } while (v);
    };
    auto sleb = [&](int64_t v) {
        bool more = true;
        while (more) {
            uint8_t b = uint8_t(v & 0x7F);
            v >>= 7;
            more = !((v == 0 && !(b & 0x40)) || (v == -1 && (b & 0x40)));
            o.push_back(uint8_t(b | (more ? 0x80 : 0)));
        }
    };
    auto str = [&](std::string_view s) {
        uleb(s.size());
        o.insert(o.end(), s.begin(), s.end());
    };
    o.insert(o.end(), m.sha256_code.begin(), m.sha256_code.end());
    str(m.unit);
    uleb(m.files.size());
    for (const std::string& f : m.files) str(f);
    uleb(m.fns.size());
    for (const JotMapFn& f : m.fns) {
        uleb(f.offset);
        uleb(f.size);
        str(f.name);
    }
    uleb(m.rows.size());
    uint32_t pc = 0, line = 0;
    for (const JotMapRow& r : m.rows) {
        uleb(r.pc - pc);
        uleb(r.file_id);
        sleb(int64_t(r.line) - int64_t(line));
        pc = r.pc;
        line = r.line;
    }
    const Digest d = sha256(std::span<const uint8_t>(o));
    o.insert(o.end(), d.begin(), d.end());
    return o;
}
inline std::expected<JotMap, std::string> decode_jotmap(std::span<const uint8_t> in) {
    if (in.size() < kJotMapMagic.size() + 64 || !std::equal(kJotMapMagic.begin(), kJotMapMagic.end(), in.begin())) {
        return std::unexpected(std::string("not a JOT-MAP/1 table"));
    }
    const auto body = in.first(in.size() - 32);
    const Digest want = sha256(body);
    if (!std::equal(want.begin(), want.end(), in.begin() + std::ptrdiff_t(body.size()))) return std::unexpected(std::string("JOT-MAP/1 checksum mismatch"));
    size_t p = kJotMapMagic.size();
    bool ok = true;
    // Phase 4.7.5B: LEB128 values that do not fit 64 bits are malformed (not truncated), and the sign extension shifts an
    // unsigned value (no signed overflow at sh == 63)
    auto uleb = [&]() -> uint64_t {
        uint64_t v = 0;
        for (unsigned sh = 0; ok; sh += 7) {
            if (p >= body.size() || sh > 63) return ok = false, 0;
            const uint8_t b = body[p++];
            if (sh == 63 && (b & 0x7E) != 0) return ok = false, 0;
            v |= uint64_t(b & 0x7F) << sh;
            if (!(b & 0x80)) break;
        }
        return v;
    };
    auto sleb = [&]() -> int64_t {
        uint64_t v = 0;
        unsigned sh = 0;
        uint8_t b = 0;
        do {
            if (p >= body.size() || sh > 63) return ok = false, 0;
            b = body[p++];
            if (sh == 63 && (b & 0x7F) != 0 && (b & 0x7F) != 0x7F) return ok = false, 0;
            v |= uint64_t(b & 0x7F) << sh;
            sh += 7;
        } while (b & 0x80);
        if (sh < 64 && (b & 0x40)) v |= ~uint64_t(0) << sh;
        return int64_t(v);
    };
    auto u32 = [&]() -> uint32_t {
        const uint64_t v = uleb();
        if (v > UINT32_MAX) ok = false;
        return ok ? uint32_t(v) : 0;
    };
    auto str = [&]() -> std::string {
        const uint64_t n = uleb();
        if (!ok || n > body.size() - p) return ok = false, std::string();
        std::string s(reinterpret_cast<const char*>(body.data() + p), size_t(n));
        p += size_t(n);
        return s;
    };
    JotMap m;
    if (body.size() - p < 32) return std::unexpected(std::string("JOT-MAP/1 table is truncated"));
    std::copy_n(body.begin() + std::ptrdiff_t(p), 32, m.sha256_code.begin());
    p += 32;
    m.unit = str();
    const uint64_t nf = uleb();
    if (nf >= 65536) ok = false;  // file ids are 16 bits
    for (uint64_t i = 0; ok && i < nf; ++i) m.files.push_back(str());
    const uint64_t nfn = uleb();
    if (nfn >= 65536) ok = false;
    for (uint64_t i = 0; ok && i < nfn; ++i) {
        JotMapFn f;
        f.offset = u32();
        f.size = u32();
        f.name = str();
        m.fns.push_back(std::move(f));
    }
    const uint64_t nr = uleb();
    if (nr > body.size()) ok = false;
    uint32_t pc = 0;
    int64_t line = 0;
    for (uint64_t i = 0; ok && i < nr; ++i) {
        const uint64_t dpc = uleb();
        const uint64_t fid = uleb();
        const int64_t dline = sleb();
        // a pc or a line outside 32 bits is malformed, never wrapped (line stays in [0, 2^32), so the sum cannot overflow)
        if (!ok || dpc > uint64_t(UINT32_MAX - pc) || fid >= m.files.size() || dline < -int64_t(UINT32_MAX) || dline > int64_t(UINT32_MAX)) {
            ok = false;
            break;
        }
        pc += uint32_t(dpc);
        line += dline;
        if (line < 0 || line > int64_t(UINT32_MAX)) {
            ok = false;
            break;
        }
        m.rows.push_back(JotMapRow{pc, uint16_t(fid), uint32_t(line)});
    }
    if (!ok || p != body.size()) return std::unexpected(std::string("JOT-MAP/1 table is malformed"));
    return m;
}

// ---- Phase 4.2: certified PTX artifact ------------------------------------------------------------------------------
inline constexpr std::string_view kPtxFormatName = "ptx";

struct PtxArtifact {
    PtxBuildResult build;  // the certified build (cert.verified, cert.sha256_ptx == sha256(build.ptx))
    std::string text;      // the bytes written by `jot build --format ptx`: provenance header + build.ptx
};

inline std::expected<PtxArtifact, std::string> emit_ptx(const UnitIR& ir, const PtxBuildOptions& opt = {}) {
    auto b = compile_ptx_unit(ir, opt);
    if (!b) return std::unexpected(b.error());
    PtxArtifact a;
    a.build = std::move(*b);
    if (!a.build.cert.verified || !ptx_certificate_intact(a.build.cert)) return detail::err("aot.unverified_unit", "the PTX certificate is not VERIFIED");
    a.text = ptx_artifact_text(a.build);
    const auto body = ptx_artifact_body(a.text);
    if (!body || !ptx_certificate_binds(a.build.cert, *body)) {
        return detail::err("aot.ptx_digest_mismatch", "the artifact body is not the certified PTX (sha256_ptx)");
    }
    return a;
}
#endif  // JOT_GENESIS_ONLY: FFI headers, .jotmap, PTX

}  // namespace jot::aot

#ifndef JOT_GENESIS_ONLY
#include "jot_kernel_emit.hpp"  // Phase 4.9B: Format::ElfKernel (uses the definitions above)
#endif
