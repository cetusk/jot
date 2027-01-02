// jot_tcb.hpp -- Minimal Trusted Computing Base (namespace jot)
//
// Untrusted generator x trusted verifier: nothing in this file includes or calls the
// encoder. It consists of exactly three things:
//
//   1. verify_ir()            -- IR proof-witness checker (Layer 0..3 obligations).
//   2. verify_machine_code()  -- independent x86-64 (+VEX/AVX2/FMA3/BMI) decoder that
//                                walks every byte, rejects anything outside a small
//                                whitelisted subset, and runs the hazard / ABI / CFI filter.
//   3. VerificationCertificate + certificate digest, and the rodata table checker.
//
// Policy enforced on machine code (all hard rejects):
//   * EVEX (0x62)                              -- AVX-512 forbidden on the Golden Cove target
//   * syscall/sysenter/sysret/sysexit, int/int3/into, rdmsr/wrmsr, hlt, cli/sti, in/out,
//     system groups 0F 00 / 0F 01, invd/wbinvd, clts   -- privileged or OS entry
//   * clflush / clflushopt / clwb (0F AE /7, 66 0F AE /6,/7)        -- Rowhammer primitive
//   * indirect call/jmp (FF /2,/3,/4,/5)                             -- Spectre v2 / CFI
//   * raw (unguarded) div / idiv (F6 /6,/7, F7 /6,/7)               -- #DE trap (hazard.div_trap)
//   * any stack instruction (push/pop/call/enter/leave/pushf/popf)   -- zero-spill leaf contract
//   * any reference to a Win64 non-volatile register (rbx, rbp, rsp, rsi, rdi, r12-r15,
//     xmm6-xmm15)                                                     -- volatile-only leaf
//   * RIP-relative operands                                         -- no data inside code
//   * ldmxcsr / stmxcsr (MXCSR control bits are Win64 non-volatile)  -- fp.mode leak to caller
//   * relative branch targets outside [0, size) or not on a decoded instruction start
//   * vgatherdps outside the strict VSIB form (register/no-SIB ModRM, no-base disp32, any two
//     of dst / mask / index equal (#UD), W=1) -- decoded by a dedicated modrm_vsib()
//   * ret reachable with dirty upper-ymm state: if any VEX.L=1 instruction is present,
//     every ret must be immediately preceded by vzeroupper/vzeroall and must not itself
//     be a branch target
//   * empty code, or code whose final instruction is not ret
//   * non-temporal stores (Phase 2, vmovntps m256, ymm only) are weakly ordered: when a unit
//     contains one, every ret must be reached through `sfence; vzeroupper; ret` (leaf units) or
//     an `sfence` immediately before the epilogue head (spill-frame units), and no branch may
//     target an instruction after the sfence (abi.sfence_missing / abi.sfence_bypass). The
//     IR must declare tier.residency(<region_mut>, nt_bypass) (abi.nt_undeclared otherwise).
//   * unknown, malformed, truncated, over-long (>15B) or #UD encodings
//
// Spill-frame units (Phase 1.2; IR declares abi.spill_frame(save_gpr=[..], save_xmm=[..],
// scratch=N), verify_machine_code(..., allow_spill_frame = true)) relax exactly two leaf rules,
// and only in a canonical, fully decoded form:
//   * prologue  push r64 (callee-saved, ascending) ; sub rsp, F ; vmovaps [rsp+16t], xmm(6+..)
//     epilogue  [vzeroupper] ; vmovaps xmmK, [rsp+16t] (reverse) ; add rsp, F ; pop (reverse) ; ret
//     before EVERY ret, F = 16X + scratch + (P even ? 8 : 0) <= 4096 (keeps rsp 16B-aligned);
//     no branch may target index 0, the prologue or the inside of an epilogue
//   * the body may name a non-volatile register only if the frame saves it; rsp only as the base
//     of [rsp + d] scratch accesses with d in [16X, F) (no index, no lea, no other rsp use);
//     push / pop and every other stack instruction stay forbidden in the body
// Units without a spill frame keep exactly the leaf policy above.
//
// Phase 2.2 (PHASE_2_2_SPEC.md, certificate schema JOT-CERT/5):
//   * #DE-free division: register-form div / idiv r32|r64 (r != rax, rdx, rsp) is admitted only as the
//     tail of the canonical straight-line guard (check_div_guards); every other div / idiv stays
//     hazard.div_trap. No branch may land inside the idiom (except the signed form's jne -> cqo|cdq).
//   * abi.spill_frame(auto, max_scratch=K): the full canonical frame grammar, with the actual scratch
//     F - 16X - (P even ? 8 : 0) <= K; the actual frame is recorded in the certificate.
//   * multi-function buffers (FunctionSpan list: entry unit at offset 0, @fn helpers after it, only
//     canonical multi-byte nops between them): every function is verified on its own (branches stay
//     inside it), and with abi.call_graph(max_depth=D, max_stack_bytes=S, acyclic=true) E8 rel32 calls
//     are admitted to helper entries (spans[1..]) from 16-byte-aligned call sites only; the static call
//     graph must be acyclic (cfi.call_cycle), depth <= D (abi.call_depth_exceeded) and worst-case stack
//     stack[i] = frame_bytes[i] + 8*P_i + max_{i->j}(8 + stack[j]) <= min(S, 16384) (abi.stack_bound_exceeded).
//     Without abi.call_graph, E8 stays abi.call.
//
// Phase 2.3 (PHASE_2_3_SPEC.md section 2.1) @axiom preconditions, bound into the contract MAC and
// enforced per call by ffi_call_wave_generic:
//   * req arena.reserve_va(<region_mut>, max_bytes = <B>, align = <A>): 64 <= B <= 2^30, B % sizeof(T) == 0,
//     A a power of two in [alignof(T), 4096], at most once per region (ir.arena_invalid)
//   * req proof.borrow(<region>, shared|exclusive): exclusive needs region_mut (ir.borrow_invalid); one
//     declaration per region (duplicate / contradictory: ir.borrow_conflict)
//   * req proof.pow2(<u64 parameter>), at most once per parameter (ir.pow2_invalid)
//   * proof.bounds(<idx> < <len>) in @wave / @fn bodies: one strict '<', an index side that references an SSA
//     value, balanced non-empty parentheses (valid_bounds_witness_expr; ir.bounds)
//   * %m:u32 = byte.ascii_mask32(S, %idx[ + c]) / byte.eq_mask32(S, %idx[ + c], %b): S is a region<u8, Len> /
//     region_mut<u8, Len> parameter and a proof.bounds / proof.affine_bounds(%idx + k < Len) with k >= c + 31 is in
//     scope: all 32 bytes lie inside S (check_byte_ops; ir.byte_op, ir.byte_bounds_missing)
//
// Phase 2.4 (PHASE_2_4_SPEC.md, certificate schema JOT-CERT/6): capability-gated I/O.
//   * @cap.grant(none) or @cap.grant(c1, c2, ...) over {stdio, fs_read, fs_write, clock, args, watchdog}
//     (ir.cap_unknown / ir.cap_duplicate / ir.cap_conflict, umbrella ir.cap_grant) -> IrContract::granted_caps,
//     bound into the contract MAC; every cap.<op>(...) in @wave / @fn needs its capability (ir.cap_ungranted);
//     an I/O capability needs abi.spill_frame (ir.cap_spill_frame).
//   * syscall / sysenter / int / in / out and every FF /2..5 indirect branch stay hard rejects. The ONLY host
//     entry is the canonical 24-byte __jot_cap_gate, the final 64-byte-aligned span of the buffer, verified
//     byte-for-byte (cap.gate_malformed) and admitted only for an I/O grant (cap.gate_forbidden). Each
//     `call __jot_cap_gate` (E8 rel32) comes from a 16-byte-aligned spill frame, is immediately preceded by
//     `mov ecx, <CapOpId 1..8>` (B9 id; no branch lands on the call: cap.missing_op_id) and names a granted
//     operation (cap.ungranted_op). The gate adds 8 + 40 = 48 B to the caller's worst-case stack.
//   * granted_caps, used_caps, uses_cap_gate, cap_gate_offset, cap_slot_offset and uses_watchdog are bound
//     into the certificate digest.
//
// Phase S2 (PHASE_S2_SPEC.md, same certificate schema):
//   * The IR is self-contained: an unresolved @import is refused (ir.unresolved_import), so sha256_ir covers every file.
//   * @const bytes <Name> = hex(..) tables (ir.const_invalid / ir.const_duplicate) are laid out by build_const_pool(); the
//     pool is part of the contract MAC and is the only memory KernelCtx::const_pool may name. const.len / const.load<T>
//     statements need an existing table of whole T elements (ir.const_op).
//   * cap.args_count (op 7, args) and cap.fs_write_exec (op 8, fs_write); up to 2048 functions per buffer (+ the gate).
//
// Phase 4.1A (PHASE_4_1_SPEC.md section 2): hard real-time requirements, each at most once per unit.
//   * req proof.zero_alloc(): only @cap.grant(none) / clock / watchdog; stdio, fs_read, fs_write and args are rt.forbidden_cap.
//   * req proof.wcet_cycles(N), 1 <= N <= 10^12: WcetAnalyzer derives an upper bound of the cycles of one invocation from the
//     machine code and the req proof.size bounds alone (wcet.unbounded_loop, wcet.irreducible, wcet.budget_exceeded).
//   Both are recorded in the certificate (RtPolicy, wcet_upper_cycles) and bound into its digest iff declared.
#pragma once

#include "jot_crypto.hpp"
#include "jot_ir.hpp"
#include "jot_types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <tuple>
#include <vector>

namespace jot {

struct Diagnostic {
    std::string code;     // e.g. "hazard.syscall", "ir.disjoint_missing"
    std::string where;    // "pc=0x1c" or "@axiom"
    std::string message;
    // Phase 4.7C (PHASE_4_7_SPEC section C3): structured attribution, filled where it is known and never part of any digest:
    // the .jots file ("" the entry file), its 1-based line (0 unknown), the @fn ("" the @wave / unknown), the code offset (-1 none)
    std::string file{};
    uint32_t line = 0;
    std::string fn{};
    int64_t pc = -1;
};

// =====================================================================================
// 1. IR proof-witness checker
// =====================================================================================
struct IrContract {
    std::string unit;
    std::vector<std::string> region_params;
    bool has_mut_region = false;     // true iff any parameter is region_mut<...>
    uint32_t min_align = 0;          // minimum proof.align over all region params
    std::string fp_mode;             // strict_ieee | ftz_daz | bounded_reassoc
    std::string ftz_daz;             // on | off
    size_t affine_bounds = 0;        // number of proof.affine_bounds witnesses
    size_t terminates = 0;           // number of proof.terminates witnesses
    size_t wave_loops = 0;
    std::string silicon_target;
    bool allow_evex = false;         // v0.5.4 (M-3): true iff @silicon[x86_64.avx512_*] AND proof.hazard_free(evex_avx512f)
    uint32_t dsb_align = 64;         // v0.5.4 (M-3): resolved code.dsb_align(32|64|auto)
    std::string uop_template;        // uop.template(<name>) (hand-written template units), or ""
    std::string lowering;            // uop.lower(wave_ssa) (generic @wave SSA compiler units), or ""
    std::vector<std::string> sealed_regions;  // req proof.sealed(<region>) witnesses
    uint16_t allowed_gprs = 0;       // bitmask of GPRs declared in abi.reg_graph
    uint16_t allowed_vecs = 0;       // bitmask of XMM/YMM regs declared in abi.reg_graph
    // Phase 1.2 opt-in canonical structured frame: abi.spill_frame(save_gpr=[..], save_xmm=[..], scratch=N)
    bool has_spill_frame = false;
    uint16_t spill_save_gprs = 0;    // bitmask of saved Win64 callee-saved GPRs (rbx, rbp, rsi, rdi, r12..r15)
    uint16_t spill_save_xmms = 0;    // bitmask of saved Win64 callee-saved XMMs (xmm6..xmm15)
    uint32_t spill_scratch_bytes = 0;
    // Phase 2: @topology tier.residency(<region_mut>, nt_bypass) witnesses (non-temporal stores)
    std::vector<std::string> nt_bypass_regions;
    // ---- Phase 2.1: typed signature (consumed by ffi_call_wave_generic) ----------------------
    TypeRegistry types;              // verified @type struct / enum declarations
    std::string ret_type;            // void | bool | i8..i64 | u8..u64 | f32 | f64
    struct IrParamSpec {
        std::string name;
        std::string type_text;       // exact @axiom type text, e.g. "u64", "region_mut<f64, N>"
        bool is_region = false;      // region<T, Len> or region_mut<T, Len>
        bool is_mut = false;         // region_mut<T, Len>
        bool is_sealed = false;      // req proof.sealed(<name>)
        bool is_index = false;       // region element is a sealed domain type: index<R> / csr_ptr<NNZ>
        ScalarTy scalar = ScalarTy::U64;  // scalar parameter type, or the region's scalar element type
        std::string elem_type;       // region element type text: scalar name, index<..>, csr_ptr<..> or @type name
        size_t elem_size = 0;        // region element byte size
        size_t elem_align = 1;       // region element natural alignment
        uint32_t req_align = 1;      // strongest req proof.align(<name>, k) (1 for scalars)
        std::string len_expr;        // region length expression (second region<..> argument)
        int8_t in_gpr = -1;          // abi.reg_graph in(<name>=>reg) GPR index, -1: KernelCtx only
    };
    std::vector<IrParamSpec> params;  // @axiom signature order (== KernelCtx::arg order)
    std::set<std::pair<std::string, std::string>> disjoint_pairs;  // req region.disjoint(a, b), (min, max)
    int8_t ctx_gpr = -1;             // abi.reg_graph in(ctx=>reg)
    int8_t rodata_gpr = -1;          // abi.reg_graph in(rodata=>reg)
    Digest ir_hash{};                // merkle_root of the IR this contract was derived from
    // ---- Phase 2.1 egress: Higham relative-error postconditions --------------------------------
    bool has_higham_gamma = false;   // an ensures clause carries a gamma_f32 / gamma_f64 relative bound
    bool is_norm_l2 = false;         // ... over sqrt_real(sum_real(.. * ..)) (an l2 norm: sum of squares)
    bool fp_unit = false;            // f32 / f64 result, parameter or region element (MXCSR-sensitive)
    // ---- Phase 2.2: @module / @fn, abi.spill_frame(auto, ..), abi.call_graph(..), wave.while ------
    std::string module_name;         // @module <ModName> ("" for a single-@unit file)
    bool spill_auto = false;         // abi.spill_frame(auto, max_scratch=K): compiler-synthesized frame
    uint32_t spill_max_scratch = 0;  // K (0 <= K <= 4096, K % 8 == 0)
    bool has_call_graph = false;     // abi.call_graph(max_depth=D, max_stack_bytes=S, acyclic=true)
    uint32_t call_max_depth = 0;     // D (1..16)
    uint32_t call_max_stack_bytes = 0;  // S (1..16384)
    struct IrFnSpec {                // one verified @fn <name>(params) -> RetType { proof.stack_bound(B) ... }
        std::string name;
        std::string ret_type;        // void | bool | i8..i64 | u8..u64 | f32 | f64
        uint32_t stack_bound = 0;    // B (0..16384)
        std::vector<IrParamSpec> params;
        uint32_t local_bytes = 0;    // Phase 4.3: sum of its local.buf sizes (each rounded up to 32 B)
    };
    std::vector<IrFnSpec> fns;       // in directive order (== FunctionSpan order 1..n)
    size_t while_loops = 0;          // number of wave.while loops in @wave
    uint32_t local_bytes = 0;        // Phase 4.3: local.buf bytes of the @wave (each rounded up to 32 B)
    // ---- Phase 2.3: arena / borrow / pow2 preconditions (enforced by ffi_call_wave_generic) ----------
    struct ArenaReq {                // req arena.reserve_va(<region_mut>, max_bytes = B, align = A)
        uint8_t param_index = 0;
        uint64_t max_bytes = 0;      // 64 <= B <= 2^30, B % elem_size == 0
        uint32_t align = 0;          // power of two in [alignof(T), 4096]
        friend bool operator==(const ArenaReq&, const ArenaReq&) = default;
    };
    struct BorrowReq {               // req proof.borrow(<region>, shared|exclusive)
        uint8_t param_index = 0;
        bool exclusive = false;      // exclusive: region_mut, byte-disjoint from every other region argument
        friend bool operator==(const BorrowReq&, const BorrowReq&) = default;
    };
    std::vector<ArenaReq> arena_reqs;    // declaration order
    std::vector<BorrowReq> borrow_reqs;  // declaration order
    std::vector<uint8_t> pow2_params;    // req proof.pow2(<u64 parameter>): parameter indices, declaration order
    size_t bounds_witnesses = 0;         // proof.bounds(<idx> < <len>) witnesses in @wave
    // ---- Phase 2.4: @cap.grant(none | c1, c2, ...) capability lattice (CapBit mask, 0 = none) ----------
    uint32_t granted_caps = 0;
    // ---- Phase 4.4B: the cap.parallel_for worker table (kParallelTable order: worker id = index) -------------
    struct ParallelWorker {
        uint32_t fn_index = 0;       // 1-based @fn index (== FunctionSpan index of the worker)
        uint64_t in_bytes = 0;       // the worker's region<T1, N1>: N1 * sizeof(T1) bytes it may read
        uint64_t out_bytes = 0;      // the worker's region_mut<T2, N2>: N2 * sizeof(T2) bytes it may write
        friend bool operator==(const ParallelWorker&, const ParallelWorker&) = default;
    };
    std::vector<ParallelWorker> parallel_workers{};
    // ---- v0.5.0 (P-3): user @fn C ABI callbacks registered by cap.ffi_callback_addr(fn_name) (1-based @fn indices) ----
    std::vector<uint32_t> ffi_cb_spans{};
    // ---- Phase 4.1A: hard real-time requirements ---------------------------------------------------------
    bool zero_alloc = false;         // req proof.zero_alloc()
    uint64_t wcet_budget = 0;        // req proof.wcet_cycles(N); 0: not declared
    // ---- Phase S2: the @const tables (nullptr: none), the memory KernelCtx::const_pool must name -----------
    std::shared_ptr<const ConstPool> const_pool;
    // Process-private authenticator (HMAC-SHA256 under a per-process random key) over every field
    // ffi_call_wave_generic trusts. Minted only by verify_ir() for a contract that passed; a copied
    // contract whose params / disjoint_pairs / ... were edited carries no valid contract_mac.
    Digest contract_mac{};
};

// Win64 callee-saved GPRs a spill frame may save (rsp is never one of them).
inline constexpr uint16_t kSpillSavableGprs = uint16_t((1u << 3) | (1u << 5) | (1u << 6) | (1u << 7) | (0xFu << 12));
inline constexpr uint16_t kNonvolatileGprs = uint16_t(kSpillSavableGprs | (1u << 4));
inline constexpr uint16_t kNonvolatileVecs = uint16_t(0xFFC0u);  // xmm6..xmm15
inline constexpr uint32_t kSpillMaxScratch = 1024;
inline constexpr uint32_t kSpillMaxFrame = 4096;  // < one 4 KiB guard page: __chkstk never required
// Phase 2.2 limits.
inline constexpr uint32_t kSpillAutoMaxScratch = 4096;   // abi.spill_frame(auto, max_scratch=K): K <= 4096, K % 8 == 0
inline constexpr uint32_t kCallGraphMaxDepth = 64;       // abi.call_graph(max_depth=D): v0.4.11 raised 16 -> 64
inline constexpr uint32_t kCallGraphMaxStack = 65536;    // abi.call_graph(max_stack_bytes=S): v0.5.0 P-1 raised 16384 -> 65536 (every single frame <= kSpillMaxFrame)
inline constexpr uint32_t kFnStackBoundMax = 65536;      // @fn proof.stack_bound(B): 0 <= B <= 65536
// Phase 4.3 local.buf<T, N>: one buffer <= 2048 B; each buffer occupies its size rounded up to 32 B at the bottom of the
// function's automatic frame scratch ([rsp + 16X, rsp + 16X + L)). The local bytes L of every function are added to its
// proof.stack_bound and (along the deepest chain) to abi.call_graph(max_stack_bytes) -- never above 65536 B in total, and
// every single frame stays <= kSpillMaxFrame (4096 B: no __chkstk / guard-page probing).
inline constexpr uint32_t kLocalBufMaxBytes = 2048;
inline constexpr uint32_t kCallGraphMaxStackLocal = 65536;
inline constexpr uint64_t kWhileMaxSteps = uint64_t(1) << 40;  // wave.while proof.terminates(max_steps = <const>)
// Limits of functions: the __jot_cap_gate span of a buffer is none and comes on top.
inline constexpr size_t kMaxFunctionSpans = 1024;        // functions per verified code buffer, default of X64Policy
inline constexpr size_t kMaxUnitFunctionSpans = 2048;    // the same for a compiled unit (x64_policy; Stage 0 / Stage 1 spec parity)

// Alignment pad of a canonical frame with P pushes and `scratch` (a multiple of 8) scratch bytes: the
// 0 or 8 bytes that make (8 + 8*P + 16*X + scratch + pad) % 16 == 0.
inline uint32_t spill_frame_pad(unsigned P, uint32_t scratch) { return (8u + 8u * P + scratch) % 16u; }

// Actual scratch bytes of a verified canonical frame. The frame alone cannot say whether its last 8
// bytes are scratch or the alignment pad, so the TCB measures the extent of the body's [rsp + disp]
// accesses above the xmm save slots (`accessed`, bytes from 16*X) and reports the smallest scratch
// consistent with both: every accessed byte is scratch, and at most 8 non-accessed bytes are pad.
// 0 for an empty frame (or a pure 8-byte alignment frame).
inline uint32_t spill_scratch_used(uint16_t saved_xmms, uint32_t frame_bytes, uint32_t accessed) {
    const uint32_t X = uint32_t(std::popcount(saved_xmms));
    const uint32_t rem = frame_bytes > 16u * X ? frame_bytes - 16u * X : 0u;
    const uint32_t extent = std::min(rem, (accessed + 7u) & ~7u);
    return std::max(extent, rem > 8u ? rem - 8u : 0u);
}

// Expected `sub rsp` size of a canonical spill frame saving P GPRs and X XMMs with `scratch` bytes
// (a multiple of 8):
//   frame_bytes = 0                                     if X == 0 && scratch == 0
//               = 16*X + scratch + pad                  otherwise, pad = (8 + 8*P + scratch) % 16
// so that (8 + 8*P + frame_bytes) % 16 == 0: every [rsp + 16*slot] is 16-byte aligned.
inline uint32_t spill_frame_bytes(uint16_t save_gprs, uint16_t save_xmms, uint32_t scratch) {
    const unsigned P = unsigned(std::popcount(save_gprs)), X = unsigned(std::popcount(save_xmms));
    if (X == 0 && scratch == 0) return 0;
    return 16u * X + scratch + spill_frame_pad(P, scratch);
}

// Phase 4.1A: req proof.wcet_cycles(N) range, and the capabilities a req proof.zero_alloc() unit may hold.
inline constexpr uint64_t kWcetMaxBudget = 1'000'000'000'000ull;
// Phase 4.9B: the freestanding HAL allocates nothing (the emitted dispatcher only touches static .bss and device registers).
inline constexpr uint32_t kRtAllowedCaps = kCapClock | kCapWatchdog | kFreestandingCapsMask;

struct IrCheckResult {
    bool ok = false;
    IrContract contract;
    std::vector<Diagnostic> diagnostics;
};

namespace contract_detail {

// 256-bit key drawn once per process from the operating system's CSPRNG.
inline const Digest& contract_key() {
    static const Digest key = random_key();
    return key;
}

// Every field the generic FFI gate trusts, length-prefixed (unambiguous).
inline void absorb_contract(Sha256& h, const IrContract& c) {
    auto str = [&](std::string_view v) {
        h.update_u64(v.size());
        h.update(v);
    };
    str("JOT-CONTRACT/1");
    h.update(c.ir_hash);
    str(c.ret_type);
    str(c.ftz_daz);
    str(c.fp_mode);
    str(c.lowering);
    str(c.uop_template);
    h.update_u8(c.has_spill_frame ? 1 : 0);
    h.update_u8(uint8_t(c.ctx_gpr));
    h.update_u8(uint8_t(c.rodata_gpr));
    h.update_u64(c.params.size());
    for (const auto& p : c.params) {
        str(p.name);
        h.update_u8(uint8_t((p.is_region ? 1 : 0) | (p.is_mut ? 2 : 0) | (p.is_sealed ? 4 : 0) | (p.is_index ? 8 : 0)));
        h.update_u8(uint8_t(p.scalar));
        str(p.elem_type);
        h.update_u64(p.elem_size);
        h.update_u64(p.elem_align);
        h.update_u32(p.req_align);
        str(p.len_expr);
        h.update_u8(uint8_t(p.in_gpr));
    }
    h.update_u64(c.disjoint_pairs.size());
    for (const auto& [a, b] : c.disjoint_pairs) {
        str(a);
        str(b);
    }
    h.update_u8(uint8_t((c.has_higham_gamma ? 1 : 0) | (c.is_norm_l2 ? 2 : 0) | (c.fp_unit ? 4 : 0)));
    // Phase 2.2: module, automatic frame, call graph and @fn signatures.
    str(c.module_name);
    h.update_u8(uint8_t((c.spill_auto ? 1 : 0) | (c.has_call_graph ? 2 : 0)));
    h.update_u32(c.spill_max_scratch);
    h.update_u32(c.call_max_depth);
    h.update_u32(c.call_max_stack_bytes);
    h.update_u64(c.fns.size());
    for (const auto& f : c.fns) {
        str(f.name);
        str(f.ret_type);
        h.update_u32(f.stack_bound);
        h.update_u64(f.params.size());
        for (const auto& p : f.params) {
            str(p.name);
            str(p.type_text);
            h.update_u8(uint8_t((p.is_region ? 1 : 0) | (p.is_mut ? 2 : 0)));
            h.update_u8(uint8_t(p.scalar));
        }
    }
    // Phase 2.3: arena / borrow / pow2 preconditions.
    str("JOT-CONTRACT/2.3");
    h.update_u64(c.arena_reqs.size());
    for (const auto& r : c.arena_reqs) {
        h.update_u8(r.param_index);
        h.update_u64(r.max_bytes);
        h.update_u32(r.align);
    }
    h.update_u64(c.borrow_reqs.size());
    for (const auto& r : c.borrow_reqs) {
        h.update_u8(r.param_index);
        h.update_u8(r.exclusive ? 1 : 0);
    }
    h.update_u64(c.pow2_params.size());
    for (uint8_t p : c.pow2_params) h.update_u8(p);
    // Phase 2.4: the granted capability set.
    str("JOT-CONTRACT/2.4");
    h.update_u32(c.granted_caps);
    // Phase 4.1A: real-time requirements.
    h.update_u8(c.zero_alloc ? 1 : 0);
    h.update_u64(c.wcet_budget);
    // Phase 4.4B: the parallel worker table (absent: every earlier contract hashes as before).
    if (!c.parallel_workers.empty()) {
        str("JOT-CONTRACT/4.4B");
        h.update_u64(c.parallel_workers.size());
        for (const auto& w : c.parallel_workers) {
            h.update_u32(w.fn_index);
            h.update_u64(w.in_bytes);
            h.update_u64(w.out_bytes);
        }
    }
    // Phase S2: the @const table pool.
    str("JOT-CONTRACT/S2");
    h.update_u64(c.const_pool ? c.const_pool->tables.size() : 0);
    if (!c.ffi_cb_spans.empty()) {
        str("JOT-CONTRACT/0.5.0-FFICB");
        h.update_u64(c.ffi_cb_spans.size());
        for (uint32_t sp : c.ffi_cb_spans) h.update_u32(sp);
    }
    if (c.const_pool) {
        for (const ConstTable& t : c.const_pool->tables) {
            str(t.name);
            h.update_u32(t.offset);
            h.update_u32(t.size);
        }
        h.update_u64(c.const_pool->bytes.size());
        h.update(c.const_pool->bytes);
    }
}

// The same immutable pool, or pools of equal content.
inline bool same_const_pool(const IrContract& a, const IrContract& b) {
    return a.const_pool == b.const_pool || (a.const_pool && b.const_pool && *a.const_pool == *b.const_pool);
}

// HMAC-SHA256(contract_key, absorb_contract(c)).
inline Digest compute_mac(const IrContract& c) {
    return hmac_sha256(contract_key(), [&](Sha256& h) { absorb_contract(h, c); });
}
inline Digest compute_contract_mac(const IrContract& c) { return compute_mac(c); }

// Field-wise equality over exactly the fields absorb_contract() authenticates (hot path of the generic gate:
// scalar fields first, short strings compared size-first without a call for the empty ones).
inline bool same_str(const std::string& a, const std::string& b) noexcept {
    const size_t n = a.size();
    return n == b.size() && (n == 0 || std::memcmp(a.data(), b.data(), n) == 0);
}
inline bool same_authenticated_fields(const IrContract& a, const IrContract& b) {
    if (a.ir_hash != b.ir_hash || a.params.size() != b.params.size() || a.has_spill_frame != b.has_spill_frame ||
        a.ctx_gpr != b.ctx_gpr || a.rodata_gpr != b.rodata_gpr || a.has_higham_gamma != b.has_higham_gamma ||
        a.is_norm_l2 != b.is_norm_l2 || a.fp_unit != b.fp_unit || a.disjoint_pairs.size() != b.disjoint_pairs.size()) {
        return false;
    }
    for (size_t i = 0; i < a.params.size(); ++i) {
        const auto &p = a.params[i], &q = b.params[i];
        if (p.is_region != q.is_region || p.is_mut != q.is_mut || p.is_sealed != q.is_sealed || p.is_index != q.is_index ||
            p.scalar != q.scalar || p.elem_size != q.elem_size || p.elem_align != q.elem_align || p.req_align != q.req_align ||
            p.in_gpr != q.in_gpr || !same_str(p.name, q.name) || !same_str(p.elem_type, q.elem_type) || !same_str(p.len_expr, q.len_expr)) {
            return false;
        }
    }
    if (!same_str(a.ret_type, b.ret_type) || !same_str(a.ftz_daz, b.ftz_daz) || !same_str(a.fp_mode, b.fp_mode) ||
        !same_str(a.lowering, b.lowering) || !same_str(a.uop_template, b.uop_template)) {
        return false;
    }
    for (auto x = a.disjoint_pairs.begin(), y = b.disjoint_pairs.begin(); x != a.disjoint_pairs.end(); ++x, ++y) {
        if (!same_str(x->first, y->first) || !same_str(x->second, y->second)) return false;
    }
    // Phase 2.2 fields (absorb_contract order).
    if (a.spill_auto != b.spill_auto || a.spill_max_scratch != b.spill_max_scratch || a.has_call_graph != b.has_call_graph ||
        a.call_max_depth != b.call_max_depth || a.call_max_stack_bytes != b.call_max_stack_bytes ||
        !same_str(a.module_name, b.module_name) || a.fns.size() != b.fns.size()) {
        return false;
    }
    for (size_t i = 0; i < a.fns.size(); ++i) {
        const auto &f = a.fns[i], &g = b.fns[i];
        if (f.stack_bound != g.stack_bound || f.params.size() != g.params.size() || !same_str(f.name, g.name) ||
            !same_str(f.ret_type, g.ret_type)) {
            return false;
        }
        for (size_t k = 0; k < f.params.size(); ++k) {
            const auto &p = f.params[k], &q = g.params[k];
            if (p.is_region != q.is_region || p.is_mut != q.is_mut || p.scalar != q.scalar || !same_str(p.name, q.name) ||
                !same_str(p.type_text, q.type_text)) {
                return false;
            }
        }
    }
    // Phase 2.3 / 2.4 fields (absorb_contract order).
    return a.arena_reqs == b.arena_reqs && a.borrow_reqs == b.borrow_reqs && a.pow2_params == b.pow2_params &&
           a.granted_caps == b.granted_caps && a.zero_alloc == b.zero_alloc && a.wcet_budget == b.wcet_budget &&
           a.parallel_workers == b.parallel_workers && a.ffi_cb_spans == b.ffi_cb_spans && same_const_pool(a, b);
}

// Phase 2.2 naming alias (PHASE_2_2_SPEC): field-wise equality of the authenticated contract fields.
inline bool same_contract(const IrContract& a, const IrContract& b) { return same_authenticated_fields(a, b); }

}  // namespace contract_detail

using contract_detail::compute_contract_mac;
using contract_detail::same_contract;

// Stamps a contract derived by verify_ir() in this process.
inline void mint_contract(IrContract& c) { c.contract_mac = contract_detail::compute_mac(c); }

// Gate plan of an authenticated contract, precompiled once when its MAC is first verified: every region
// length expression as a '+'-sum of '*'-products of literals / scalar argument indices (the grammar the
// generic gate evaluates), and every req region.disjoint pair as parameter indices.
struct ContractPlan {
    struct Atom {
        uint64_t lit = 0;
        int8_t arg = -1;       // >= 0: the scalar argument with this index (non-negative integer parameter)
        bool sgn = false;      // signed parameter: a negative value is not a length
    };
    struct Len {
        bool ok = false;                       // false: not evaluable from the scalar arguments
        std::vector<std::vector<Atom>> terms;  // sum of products
    };
    std::vector<Len> len;                      // per parameter (regions only)
    std::vector<std::pair<int, int>> disjoint; // parameter indices (-1: names no parameter)
    std::vector<std::pair<std::string, std::string>> disjoint_names;
    bool wave_ssa = false;                // lowering == wave_ssa and no uop.template
    bool ret_void = false;                // ret_type == void
    std::optional<ScalarTy> ret_scalar;   // parse_scalar(ret_type)
    bool ftz_daz_off = false;             // fp.mode(.., ftz_daz=off)
    // Phase 2.3: preconditions decoded once (indices checked against params; any mismatch fails closed).
    std::vector<IrContract::ArenaReq> arena;    // req arena.reserve_va(..): region_mut parameters
    std::vector<IrContract::BorrowReq> borrow;  // req proof.borrow(.., exclusive) entries only (shared needs no gate check)
    std::vector<uint8_t> pow2;                  // req proof.pow2(..): u64 scalar parameters
    bool reqs_ok = true;                        // every index above names a parameter of the right kind
};

namespace contract_detail {

inline ContractPlan make_plan(const IrContract& c) {
    ContractPlan P;
    auto trim = [](std::string_view s) {
        while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
        while (!s.empty() && s.back() == ' ') s.remove_suffix(1);
        return s;
    };
    auto atom = [&](std::string_view a) -> std::optional<ContractPlan::Atom> {
        a = trim(a);
        if (a.empty()) return std::nullopt;
        if (a.front() >= '0' && a.front() <= '9') {
            if (a.size() > 18 || (a.size() > 1 && a.front() == '0')) return std::nullopt;
            uint64_t v = 0;
            for (char ch : a) {
                if (ch < '0' || ch > '9') return std::nullopt;
                v = v * 10 + uint64_t(ch - '0');
            }
            return ContractPlan::Atom{v, -1, false};
        }
        for (size_t i = 0; i < c.params.size(); ++i) {
            const auto& p = c.params[i];
            if (p.name != a || p.is_region || !scalar_is_int(p.scalar)) continue;
            return ContractPlan::Atom{0, int8_t(i), scalar_signed(p.scalar)};
        }
        return std::nullopt;
    };
    P.len.resize(c.params.size());
    for (size_t i = 0; i < c.params.size(); ++i) {
        if (!c.params[i].is_region) continue;
        const std::string_view e = c.params[i].len_expr;
        ContractPlan::Len L;
        L.ok = true;
        size_t pos = 0;
        while (L.ok && pos <= e.size()) {
            size_t plus = e.find('+', pos);
            if (plus == std::string_view::npos) plus = e.size();
            const std::string_view term = e.substr(pos, plus - pos);
            std::vector<ContractPlan::Atom> prod;
            size_t tp = 0;
            while (tp <= term.size()) {
                size_t star = term.find('*', tp);
                if (star == std::string_view::npos) star = term.size();
                auto v = atom(term.substr(tp, star - tp));
                if (!v) {
                    L.ok = false;
                    break;
                }
                prod.push_back(*v);
                tp = star + 1;
            }
            L.terms.push_back(std::move(prod));
            pos = plus + 1;
        }
        P.len[i] = std::move(L);
    }
    for (const auto& [x, y] : c.disjoint_pairs) {
        int ix = -1, iy = -1;
        for (size_t i = 0; i < c.params.size(); ++i) {
            if (c.params[i].name == x) ix = int(i);
            if (c.params[i].name == y) iy = int(i);
        }
        P.disjoint.emplace_back(ix, iy);
        P.disjoint_names.emplace_back(x, y);
    }
    P.wave_ssa = c.lowering == "wave_ssa" && c.uop_template.empty();
    P.ret_void = c.ret_type == "void";
    P.ret_scalar = parse_scalar(c.ret_type);
    P.ftz_daz_off = c.ftz_daz == "off";
    const size_t np = c.params.size();
    for (const auto& r : c.arena_reqs) {
        if (r.param_index >= np || !c.params[r.param_index].is_region || !c.params[r.param_index].is_mut) P.reqs_ok = false;
        P.arena.push_back(r);
    }
    for (const auto& r : c.borrow_reqs) {
        if (r.param_index >= np || !c.params[r.param_index].is_region || (r.exclusive && !c.params[r.param_index].is_mut)) {
            P.reqs_ok = false;
        }
        if (r.exclusive) P.borrow.push_back(r);
    }
    for (uint8_t i : c.pow2_params) {
        if (i >= np || c.params[i].is_region || c.params[i].scalar != ScalarTy::U64) P.reqs_ok = false;
        P.pow2.push_back(i);
    }
    return P;
}

}  // namespace contract_detail

// Returns the gate plan iff verify_ir() in this process minted exactly these authenticated fields (nullptr
// otherwise). A small per-thread memo of contracts whose MAC was recomputed keeps the generic gate's hot
// path free of SHA-256: a hit requires the presented MAC AND every authenticated field to equal an entry
// that passed the full HMAC check (so any edit falls through to the recomputation and fails).
inline const ContractPlan* contract_minted(const IrContract& c) {
    struct Memo {
        Digest mac{};
        std::unique_ptr<IrContract> snapshot;
        ContractPlan plan;
    };
    thread_local std::array<Memo, 8> memo{};
    thread_local size_t next = 0;
    for (const Memo& m : memo) {
        if (m.snapshot && ct_memeq(m.mac, c.contract_mac) && contract_detail::same_authenticated_fields(*m.snapshot, c)) return &m.plan;
    }
    const Digest want = contract_detail::compute_mac(c);
    if (!ct_memeq(want, c.contract_mac)) return nullptr;
    Memo& slot = memo[next++ % memo.size()];
    slot.mac = want;
    slot.snapshot = std::make_unique<IrContract>(c);
    slot.plan = contract_detail::make_plan(c);
    return &slot.plan;
}

namespace tcb_detail {

inline std::string_view trim(std::string_view s) {
    while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
    while (!s.empty() && s.back() == ' ') s.remove_suffix(1);
    return s;
}

// Splits at top-level commas. Angle brackets count as nesting only when `angles`.
inline std::vector<std::string> split_args(std::string_view s, bool angles) {
    std::vector<std::string> out;
    int depth = 0;
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '(' || c == '[' || (angles && c == '<')) ++depth;
        else if (c == ')' || c == ']' || (angles && c == '>')) --depth;
        else if (c == ',' && depth == 0) {
            out.emplace_back(trim(s.substr(start, i - start)));
            start = i + 1;
        }
    }
    const std::string_view last = trim(s.substr(start));
    if (!last.empty() || !out.empty()) out.emplace_back(last);
    return out;
}

struct Call {
    std::string name;
    std::vector<std::string> args;
};

// "name(a, b, c)" -> Call. The whole text must be exactly one call.
inline std::optional<Call> parse_call(std::string_view s, bool angles = false) {
    s = trim(s);
    const size_t open = s.find('(');
    if (open == std::string_view::npos || s.empty() || s.back() != ')') return std::nullopt;
    Call c;
    c.name = std::string(trim(s.substr(0, open)));
    const std::string_view inner = s.substr(open + 1, s.size() - open - 2);
    int depth = 0;
    for (char ch : inner) {
        if (ch == '(') ++depth;
        if (ch == ')' && --depth < 0) return std::nullopt;
    }
    if (depth != 0) return std::nullopt;
    c.args = split_args(inner, angles);
    return c;
}

inline bool starts_with(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }

inline std::optional<uint64_t> parse_uint(std::string_view s) {
    s = trim(s);
    if (s.empty() || s.size() > 18) return std::nullopt;
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return std::nullopt;
        v = v * 10 + uint64_t(c - '0');
    }
    return v;
}

// A decimal literal of the full u64 range, 0 .. 2^64 - 1 (parse_uint stops at 18 digits).
inline std::optional<uint64_t> parse_u64_literal(std::string_view s) {
    s = trim(s);
    uint64_t v = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (s.empty() || r.ec != std::errc() || r.ptr != s.data() + s.size()) return std::nullopt;
    return v;
}

// Identifier-like tokens of a text ([A-Za-z0-9_]+).
inline std::vector<std::string> ident_tokens(std::string_view s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        const bool id = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        if (id) {
            cur.push_back(c);
        } else if (!cur.empty()) {
            out.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

inline bool is_win64_nonvolatile_name(std::string_view t) {
    static constexpr std::string_view kGpr[] = {"rbx", "rbp", "rsp", "rsi", "rdi", "r12", "r13", "r14", "r15",
                                                "ebx", "ebp", "esp", "esi", "edi"};
    for (auto g : kGpr) {
        if (t == g) return true;
    }
    if ((starts_with(t, "xmm") || starts_with(t, "ymm") || starts_with(t, "zmm")) && t.size() > 3) {
        if (auto n = parse_uint(t.substr(3)); n && *n >= 6) return true;
    }
    return false;
}

inline std::optional<unsigned> parse_gpr_reg(std::string_view t) {
    static constexpr std::string_view kGpr64Names[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                                         "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};
    static constexpr std::string_view kGpr32Names[16] = {"eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi",
                                                         "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d"};
    for (unsigned i = 0; i < 16; ++i) {
        if (t == kGpr64Names[i] || t == kGpr32Names[i]) return i;
    }
    return std::nullopt;
}

inline std::optional<unsigned> parse_vec_reg(std::string_view t) {
    if ((starts_with(t, "xmm") || starts_with(t, "ymm") || starts_with(t, "zmm")) && t.size() > 3) {
        if (auto n = parse_uint(t.substr(3)); n && *n < 16) return static_cast<unsigned>(*n);
    }
    return std::nullopt;
}

// Parses register tokens including ranges like "ymm0..ymm5" from an abi.reg_graph header.
inline void collect_declared_regs(std::string_view s, uint16_t& gprs, uint16_t& vecs) {
    size_t i = 0;
    while (i < s.size()) {
        const auto is_id = [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        };
        if (!is_id(s[i])) {
            ++i;
            continue;
        }
        const size_t start = i;
        while (i < s.size() && is_id(s[i])) ++i;
        const std::string_view tok = s.substr(start, i - start);
        if (i + 2 < s.size() && s[i] == '.' && s[i + 1] == '.' && is_id(s[i + 2])) {
            const size_t rstart = i + 2;
            size_t rend = rstart;
            while (rend < s.size() && is_id(s[rend])) ++rend;
            const std::string_view tok2 = s.substr(rstart, rend - rstart);
            if (auto v1 = parse_vec_reg(tok), v2 = parse_vec_reg(tok2); v1 && v2 && *v1 <= *v2) {
                for (unsigned r = *v1; r <= *v2; ++r) vecs |= uint16_t(1u << r);
                i = rend;
                continue;
            }
        }
        if (auto g = parse_gpr_reg(tok)) gprs |= uint16_t(1u << *g);
        if (auto v = parse_vec_reg(tok)) vecs |= uint16_t(1u << *v);
    }
}

struct SpillFrameSpec {
    uint16_t gprs = 0;
    uint16_t xmms = 0;
    uint32_t scratch = 0;
};

// Parses the argument list of abi.spill_frame(save_gpr=[...], save_xmm=[...], scratch=N).
//   save_gpr : [] or a bracketed list of 64-bit Win64 callee-saved GPRs, strictly ascending index
//   save_xmm : [] or a bracketed list of xmmK / xmmA..xmmB items, or a bare xmmA..xmmB range,
//              xmm6..xmm15 only, strictly ascending
//   scratch  : multiple of 16, <= 1024
inline std::expected<SpillFrameSpec, std::string> parse_spill_frame(std::string_view head) {
    auto c = parse_call(head);
    if (!c || c->name != "abi.spill_frame" || c->args.size() != 3 || !starts_with(c->args[0], "save_gpr=") ||
        !starts_with(c->args[1], "save_xmm=") || !starts_with(c->args[2], "scratch=")) {
        return std::unexpected(std::string("expected abi.spill_frame(save_gpr=[...], save_xmm=[...], scratch=<N>)"));
    }
    SpillFrameSpec f;
    static constexpr std::string_view kGpr64Names[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                                         "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};
    // ---- save_gpr ----
    const std::string_view g = trim(std::string_view(c->args[0]).substr(9));
    if (g.size() < 2 || g.front() != '[' || g.back() != ']') return std::unexpected(std::string("save_gpr must be a bracketed list"));
    int last = -1;
    for (const std::string& item : split_args(g.substr(1, g.size() - 2), false)) {
        int idx = -1;
        for (int i = 0; i < 16; ++i) {
            if (item == kGpr64Names[i]) idx = i;
        }
        if (idx < 0) return std::unexpected(std::format("save_gpr: '{}' is not a 64-bit general-purpose register", item));
        if (idx == 4) return std::unexpected(std::string("save_gpr: rsp can never be saved (it is the frame register)"));
        if (!((kSpillSavableGprs >> idx) & 1u)) {
            return std::unexpected(std::format("save_gpr: '{}' is Win64 volatile (only rbx, rbp, rsi, rdi, r12..r15 may be saved)", item));
        }
        if (idx <= last) return std::unexpected(std::format("save_gpr: '{}' breaks strictly ascending register order", item));
        last = idx;
        f.gprs |= uint16_t(1u << idx);
    }
    // ---- save_xmm ----
    std::string_view x = trim(std::string_view(c->args[1]).substr(9));
    std::vector<std::string> items;
    if (x.size() >= 2 && x.front() == '[' && x.back() == ']') {
        items = split_args(x.substr(1, x.size() - 2), false);
    } else if (x.find("..") != std::string_view::npos) {
        items.emplace_back(x);
    } else {
        return std::unexpected(std::string("save_xmm must be a bracketed list or an xmmA..xmmB range"));
    }
    auto xmm_index = [](std::string_view t) -> std::optional<unsigned> {
        if (!starts_with(t, "xmm") || t.size() < 4 || t.size() > 5) return std::nullopt;
        if (t.size() == 5 && t[3] == '0') return std::nullopt;  // no leading zeros
        auto n = parse_uint(t.substr(3));
        if (!n || *n > 15) return std::nullopt;
        return unsigned(*n);
    };
    last = -1;
    for (const std::string& item : items) {
        const size_t dots = item.find("..");
        const std::string_view lo_s = dots == std::string::npos ? std::string_view(item) : std::string_view(item).substr(0, dots);
        const std::string_view hi_s = dots == std::string::npos ? std::string_view(item) : std::string_view(item).substr(dots + 2);
        const auto lo = xmm_index(lo_s), hi = xmm_index(hi_s);
        if (!lo || !hi) return std::unexpected(std::format("save_xmm: '{}' is not xmmK or xmmA..xmmB", item));
        if (*lo < 6) return std::unexpected(std::format("save_xmm: '{}' includes a Win64 volatile register (only xmm6..xmm15)", item));
        if (*hi < *lo) return std::unexpected(std::format("save_xmm: empty / descending range '{}'", item));
        if (int(*lo) <= last) return std::unexpected(std::format("save_xmm: '{}' breaks strictly ascending register order", item));
        for (unsigned r = *lo; r <= *hi; ++r) f.xmms |= uint16_t(1u << r);
        last = int(*hi);
    }
    // ---- scratch ----
    const auto s = parse_uint(std::string_view(c->args[2]).substr(8));
    if (!s || *s % 16 != 0 || *s > kSpillMaxScratch) {
        return std::unexpected(std::format("scratch must be a multiple of 16 in [0, {}]", kSpillMaxScratch));
    }
    f.scratch = uint32_t(*s);
    const unsigned P = unsigned(std::popcount(f.gprs));
    const uint32_t fb = spill_frame_bytes(f.gprs, f.xmms, f.scratch);
    if (fb > kSpillMaxFrame || (fb != 0 && (8u + 8u * P + fb) % 16u != 0)) {
        return std::unexpected(std::format("frame of {} bytes violates the 16-byte-aligned <= {} B frame invariant", fb, kSpillMaxFrame));
    }
    return f;
}

// Phase 2.2: true iff the head is the compiler-synthesized form abi.spill_frame(auto, ...).
inline bool is_spill_frame_auto(std::string_view head) {
    auto c = parse_call(head);
    return c && c->name == "abi.spill_frame" && !c->args.empty() && c->args[0] == "auto";
}

// abi.spill_frame(auto, max_scratch=K): 0 <= K <= 4096, K % 8 == 0. Returns K.
inline std::expected<uint32_t, std::string> parse_spill_frame_auto(std::string_view head) {
    auto c = parse_call(head);
    if (!c || c->name != "abi.spill_frame" || c->args.size() != 2 || c->args[0] != "auto" ||
        !starts_with(c->args[1], "max_scratch=")) {
        return std::unexpected(std::string("expected abi.spill_frame(auto, max_scratch=<K>)"));
    }
    const auto k = parse_uint(std::string_view(c->args[1]).substr(12));
    if (!k || *k > kSpillAutoMaxScratch || *k % 8 != 0) {
        return std::unexpected(std::format("max_scratch must be a multiple of 8 in [0, {}]", kSpillAutoMaxScratch));
    }
    return uint32_t(*k);
}

// abi.call_graph(max_depth=D, max_stack_bytes=S, acyclic=true): 1 <= D <= 16, 1 <= S <= 16384.
inline std::expected<std::pair<uint32_t, uint32_t>, std::string> parse_call_graph(std::string_view head) {
    auto c = parse_call(head);
    if (!c || c->name != "abi.call_graph" || c->args.size() != 3 || !starts_with(c->args[0], "max_depth=") ||
        !starts_with(c->args[1], "max_stack_bytes=") || !starts_with(c->args[2], "acyclic=")) {
        return std::unexpected(std::string("expected abi.call_graph(max_depth=<D>, max_stack_bytes=<S>, acyclic=true)"));
    }
    const auto d = parse_uint(std::string_view(c->args[0]).substr(10));
    const auto s = parse_uint(std::string_view(c->args[1]).substr(16));
    if (!d || *d < 1 || *d > kCallGraphMaxDepth) return std::unexpected(std::format("max_depth must be in [1, {}]", kCallGraphMaxDepth));
    if (!s || *s < 1 || *s > kCallGraphMaxStack) {
        return std::unexpected(std::format("max_stack_bytes must be in [1, {}]", kCallGraphMaxStack));
    }
    if (trim(std::string_view(c->args[2]).substr(8)) != "true") {
        return std::unexpected(std::string("acyclic=true is required (recursion is never verified)"));
    }
    return std::pair<uint32_t, uint32_t>{uint32_t(*d), uint32_t(*s)};
}

inline bool is_ident(std::string_view s, bool lower_only) {
    if (s.empty()) return false;
    auto start = [&](char c) { return (c >= 'a' && c <= 'z') || (!lower_only && ((c >= 'A' && c <= 'Z') || c == '_')); };
    auto rest = [&](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || (!lower_only && c >= 'A' && c <= 'Z'); };
    if (!start(s.front())) return false;
    return std::all_of(s.begin() + 1, s.end(), rest);
}

// Largest value of a closed proof.size bound: a numeral, u64_max or u32_max, followed by any number of
// `/ k`, `- k`, `+ k`, `* k` (k a numeral), evaluated left to right without wrap. nullopt otherwise.
inline std::optional<uint64_t> eval_size_bound(std::string_view e) {
    e = trim(e);
    std::optional<uint64_t> acc;
    size_t i = 0;
    auto token = [&]() -> std::string_view {
        while (i < e.size() && e[i] == ' ') ++i;
        const size_t b = i;
        if (i < e.size() && std::string_view("/-+*").find(e[i]) != std::string_view::npos) return e.substr(i++, 1);
        while (i < e.size() && e[i] != ' ' && std::string_view("/-+*").find(e[i]) == std::string_view::npos) ++i;
        return e.substr(b, i - b);
    };
    auto value = [](std::string_view t) -> std::optional<uint64_t> {
        if (t == "u64_max") return UINT64_MAX;
        if (t == "u32_max") return uint64_t(UINT32_MAX);
        return parse_uint(t);
    };
    acc = value(token());
    while (acc && i < e.size()) {
        const std::string_view op = token();
        if (op.empty()) break;
        const auto k = parse_uint(token());
        if (!k || op.size() != 1) return std::nullopt;
        switch (op[0]) {
            case '/': if (*k == 0) return std::nullopt; acc = *acc / *k; break;
            case '-': if (*k > *acc) return std::nullopt; acc = *acc - *k; break;
            case '+': if (*k > UINT64_MAX - *acc) return std::nullopt; acc = *acc + *k; break;
            case '*': if (*k != 0 && *acc > UINT64_MAX / *k) return std::nullopt; acc = *acc * *k; break;
            default: return std::nullopt;
        }
    }
    return acc;
}

// Tightest inclusive upper bound `req proof.size(name <= B)` / `(name < B)` of an @axiom (nullopt: unbounded).
inline std::optional<uint64_t> axiom_size_bound(const UnitIR& ir, std::string_view name) {
    std::optional<uint64_t> best;
    const Directive* ax = ir.find("axiom");
    if (!ax) return best;
    for (const Stmt& st : ax->body) {
        std::string_view h = trim(st.head);
        if (!starts_with(h, "req ")) continue;
        h = trim(h.substr(4));
        if (!starts_with(h, "proof.size(") || h.back() != ')') continue;
        const std::string_view a = trim(h.substr(11, h.size() - 12));
        const size_t le = a.find("<=");
        const size_t lt = a.find('<');
        if (lt == std::string_view::npos) continue;
        const bool incl = le == lt;
        if (trim(a.substr(0, lt)) != name) continue;
        auto b = eval_size_bound(a.substr(lt + (incl ? 2 : 1)));
        if (!b || (!incl && *b == 0)) continue;
        const uint64_t v = incl ? *b : *b - 1;
        best = best ? std::min(*best, v) : v;
    }
    return best;
}

// wave.while proof.terminates(max_steps = <expr>): a positive integer constant in [1, 2^40], a u64
// parameter name, or `param + const` / `param * const` (const in [1, 2^40]). `u64_param` decides
// which names are u64 parameters of the enclosing @axiom / @fn; `param_bound` gives the inclusive
// req proof.size upper bound of such a parameter (nullopt: none), which must prove that the budget
// `param + const` / `param * const` never overflows 64 bits (no silent saturation of the budget).
template <class IsU64Param, class ParamBound>
inline bool valid_max_steps_expr(std::string_view e, IsU64Param&& u64_param, ParamBound&& param_bound) {
    e = trim(e);
    auto konst = [](std::string_view t) {
        t = trim(t);
        if (t.size() > 1 && t.front() == '0') return false;
        const auto v = parse_uint(t);
        return v && *v >= 1 && *v <= kWhileMaxSteps;
    };
    if (konst(e)) return true;
    for (const char op : {'+', '*'}) {
        const size_t p = e.find(op);
        if (p == std::string_view::npos) continue;
        if (e.find_first_of("+*", p + 1) != std::string_view::npos) return false;
        const std::string_view lhs = trim(e.substr(0, p)), rhs = trim(e.substr(p + 1));
        if (!is_ident(lhs, false) || !u64_param(lhs) || !konst(rhs)) return false;
        const std::optional<uint64_t> b = param_bound(lhs);
        const uint64_t c = *parse_uint(rhs);
        return b && (op == '+' ? *b <= UINT64_MAX - c : *b <= UINT64_MAX / c);
    }
    return is_ident(e, false) && u64_param(e);
}

inline bool valid_affine_bounds_expr(std::string_view expr) {
    expr = trim(expr);
    const size_t lt = expr.find('<');
    if (lt == std::string_view::npos || expr.find('<', lt + 1) != std::string_view::npos) return false;
    const std::string_view lhs = trim(expr.substr(0, lt));
    const std::string_view rhs = trim(expr.substr(lt + 1));
    if (lhs.empty() || rhs.empty()) return false;
    const auto lhs_num = parse_uint(lhs);
    const auto rhs_num = parse_uint(rhs);
    if (lhs_num && rhs_num) return *lhs_num < *rhs_num;
    // Symbolic upper bound (e.g. N) or positive constant, with a non-trivial variable expression on LHS.
    if (rhs_num && *rhs_num == 0) return false;
    if (rhs.front() == '-') return false;
    const bool lhs_has_var = std::any_of(lhs.begin(), lhs.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '%';
    });
    const bool rhs_has_var = std::any_of(rhs.begin(), rhs.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    });
    return lhs_has_var && (rhs_has_var || (rhs_num && *rhs_num > 0));
}

// proof.bounds(<idx> < <len>) (Phase 2.3 runtime-index witness): exactly one STRICT '<' and no other comparison
// ('<=', '>', '=', '!' are refused); both sides are '+' / '-' / '*' expressions over decimal literals, identifiers
// and SSA values %name with balanced, non-empty parentheses (no empty '()' operand, no call / juxtaposition); the
// index side must reference at least one SSA value (a constant tautology such as `0 < 1` witnesses no index), and
// a literal-only length side must be positive.
inline bool valid_bounds_witness_expr(std::string_view expr) {
    expr = trim(expr);
    const size_t lt = expr.find('<');
    if (lt == std::string_view::npos || expr.find_first_of("<>=!", lt + 1) != std::string_view::npos ||
        expr.substr(0, lt).find_first_of(">=!") != std::string_view::npos) {
        return false;
    }
    auto word = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };
    auto side = [&](std::string_view x, bool index_side) {
        int depth = 0;
        bool operand = false, symbolic = false;
        for (size_t i = 0; i < x.size();) {
            const char c = x[i];
            if (c == ' ' || c == '\t') {
                ++i;
                continue;
            }
            if (c == '(') {
                if (operand) return false;  // call or juxtaposition: `%len(` / `2(`
                ++depth;
                ++i;
                continue;
            }
            if (c == ')') {
                if (!operand || depth == 0) return false;  // empty `()` operand, dangling operator or unbalanced
                --depth;
                ++i;
                continue;
            }
            if (c == '+' || c == '-' || c == '*') {
                if (!operand) return false;  // unary sign or doubled operator
                operand = false;
                ++i;
                continue;
            }
            if (operand) return false;
            size_t j = i + (c == '%' ? 1 : 0);
            const size_t start = j;
            while (j < x.size() && word(x[j])) ++j;
            if (j == start) return false;
            const std::string_view tok = x.substr(i, j - i);
            if (tok.front() == '%') {
                symbolic = true;
            } else if (tok.front() >= '0' && tok.front() <= '9') {
                if (!std::all_of(tok.begin(), tok.end(), [](char d) { return d >= '0' && d <= '9'; })) return false;
            } else {
                symbolic = true;
            }
            operand = true;
            i = j;
        }
        if (!operand || depth != 0) return false;
        if (index_side) return true;
        if (!symbolic) {
            const auto v = parse_uint(trim(x));
            return v && *v > 0;  // a literal-only length is one positive decimal literal
        }
        return true;
    };
    return side(expr.substr(0, lt), true) && side(expr.substr(lt + 1), false);
}

inline bool valid_trip_count_expr(std::string_view expr) {
    expr = trim(expr);
    if (expr.empty() || expr.front() == '-') return false;
    if (auto n = parse_uint(expr); n && *n == 0) return false;
    int depth = 0;
    for (size_t i = 0; i < expr.size(); ++i) {
        const char c = expr[i];
        if (c == '(') ++depth;
        else if (c == ')' && --depth < 0) return false;
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                        c == '%' || c == ' ' || c == '+' || c == '-' || c == '*' || c == '/' || c == '(' || c == ')';
        if (!ok) return false;
        // Reject unary negative literals like "(-1)" or "+ -1"
        if (c == '-' && i + 1 < expr.size() && (expr[i + 1] >= '0' && expr[i + 1] <= '9')) {
            size_t prev = i;
            while (prev > 0 && expr[prev - 1] == ' ') --prev;
            if (prev == 0 || expr[prev - 1] == '(' || expr[prev - 1] == '+' || expr[prev - 1] == '*' ||
                expr[prev - 1] == '/') {
                return false;
            }
        }
    }
    return depth == 0;
}

// ---- Phase 2.4: @cap.grant(...) lattice and cap.* operations ------------------------------------

// @cap.grant header "(none)" or "(c1, c2, ...)" -> CapBit mask. Every malformed form is reported with its
// specific code (ir.cap_unknown / ir.cap_duplicate / ir.cap_conflict) through `bad`; nullopt then.
template <class Bad>
inline std::optional<uint32_t> parse_cap_grant(std::string_view hdr, Bad&& bad) {
    if (hdr.size() < 2 || hdr.front() != '(' || hdr.back() != ')') {
        bad("ir.cap_grant", "expected @cap.grant(none) or @cap.grant(<cap>, ...)");
        return std::nullopt;
    }
    const auto toks = split_args(hdr.substr(1, hdr.size() - 2), false);
    if (toks.empty() || std::any_of(toks.begin(), toks.end(), [](const std::string& t) { return t.empty(); })) {
        bad("ir.cap_grant", "empty capability token");
        return std::nullopt;
    }
    uint32_t mask = 0;
    bool none = false, ok = true;
    for (const std::string& t : toks) {
        if (t == "none") {
            if (none) {
                bad("ir.cap_duplicate", "duplicate capability 'none'");
                ok = false;
            }
            none = true;
            continue;
        }
        const auto it = std::find(std::begin(kCapTokens), std::end(kCapTokens), std::string_view(t));
        if (it == std::end(kCapTokens)) {
            bad("ir.cap_unknown", std::format("unknown capability '{}' (none, stdio, fs_read, fs_write, clock, args, watchdog, env, alloc, "
                                              "net, parallel, ffi, random, tty, serial, irq, mmio, proc, exec)", t));
            ok = false;
            continue;
        }
        const uint32_t bit = 1u << uint32_t(it - std::begin(kCapTokens));
        if (mask & bit) {
            bad("ir.cap_duplicate", std::format("duplicate capability '{}'", t));
            ok = false;
        }
        mask |= bit;
    }
    if (none && toks.size() > 1) {
        bad("ir.cap_conflict", "'none' cannot be combined with any other capability");
        ok = false;
    }
    if (!ok) return std::nullopt;
    return mask;
}

struct CapOpUse {
    std::string name;
    std::optional<size_t> args;  // nullopt: no balanced argument list
    std::vector<std::string> texts{};
};

// Every `cap.<name>(...)` call in a @wave / @fn statement head (not preceded by an identifier character).
inline std::vector<CapOpUse> find_cap_ops(std::string_view h) {
    std::vector<CapOpUse> out;
    auto ident = [](char ch) { return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_'; };
    for (size_t p = h.find("cap."); p != std::string_view::npos; p = h.find("cap.", p + 4)) {
        if (p > 0 && (ident(h[p - 1]) || h[p - 1] == '%' || h[p - 1] == '.' || h[p - 1] == '@')) continue;
        size_t e = p + 4;
        while (e < h.size() && ident(h[e])) ++e;
        CapOpUse u{std::string(h.substr(p + 4, e - p - 4)), std::nullopt, {}};
        if (e < h.size() && h[e] == '(') {
            int depth = 0;
            size_t close = std::string_view::npos;
            for (size_t k = e; k < h.size(); ++k) {
                if (h[k] == '(') ++depth;
                else if (h[k] == ')' && --depth == 0) {
                    close = k;
                    break;
                }
            }
            if (close != std::string_view::npos) {
                const std::string_view inner = trim(h.substr(e + 1, close - e - 1));
                if (!inner.empty()) u.texts = split_args(inner, false);
                u.args = u.texts.size();
            }
        }
        out.push_back(std::move(u));
    }
    return out;
}

// cap.<name> -> (required capability, arity); nullopt for an unknown operation.
// Phase 4.4: the operations of jot_ir.hpp's kCapOps table (an any-of capability set for cap.fs_open / fs_seek / fs_close).
inline std::optional<std::pair<uint32_t, size_t>> cap_op_signature(std::string_view name) {
    if (name == "watchdog_poll") return std::pair<uint32_t, size_t>{kCapWatchdog, 0};
    if (const CapOpInfo* o = cap_op_info(name)) return std::pair<uint32_t, size_t>{o->bits, o->sig.size()};
    return std::nullopt;
}

// Phase 4.4B: every `cap.parallel_for(<args>)` of a statement head -> its argument texts (nullopt: no balanced list).
inline std::vector<std::optional<std::vector<std::string>>> parallel_for_args(std::string_view h) {
    std::vector<std::optional<std::vector<std::string>>> out;
    constexpr std::string_view kTok = "cap.parallel_for";
    auto ident = [](char ch) { return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_'; };
    for (size_t p = h.find(kTok); p != std::string_view::npos; p = h.find(kTok, p + kTok.size())) {
        if (p > 0 && (ident(h[p - 1]) || h[p - 1] == '%' || h[p - 1] == '.' || h[p - 1] == '@')) continue;
        const size_t e = p + kTok.size();
        if (e < h.size() && ident(h[e])) continue;
        std::optional<std::vector<std::string>> a;
        if (e < h.size() && h[e] == '(') {
            int depth = 0;
            for (size_t k = e; k < h.size(); ++k) {
                if (h[k] == '(') ++depth;
                else if (h[k] == ')' && --depth == 0) {
                    const std::string_view inner = trim(h.substr(e + 1, k - e - 1));
                    a = inner.empty() ? std::vector<std::string>{} : split_args(inner, false);
                    break;
                }
            }
        }
        out.push_back(std::move(a));
    }
    return out;
}

// The name of the k-th (0-based) @fn directive: the text of its header in front of '(' ("" if malformed).
inline std::string fn_directive_name(const Directive& d) {
    const size_t open = d.header.find('(');
    return open == std::string::npos ? std::string() : std::string(trim(std::string_view(d.header).substr(0, open)));
}

// Phase 4.4B: the worker table of a unit (kParallelTable order). A worker id is the index of its @fn among the distinct
// @fn names that appear as the first argument of a cap.parallel_for anywhere in the unit, in @fn declaration order.
// Compiler, TCB, hybrid verifier and both runtimes derive the id with this one rule. Returns the 1-based @fn indices.
inline std::vector<uint32_t> parallel_worker_fns(const UnitIR& ir) {
    std::set<std::string> named;
    const auto walk = [&](const auto& self, const std::vector<Stmt>& body) -> void {
        for (const Stmt& s : body) {
            for (const auto& a : parallel_for_args(s.head)) {
                if (a && !a->empty()) named.insert(std::string(trim((*a)[0])));
            }
            self(self, s.body);
        }
    };
    for (const Directive& d : ir.directives) {
        if (d.name == "wave" || d.name == "fn") walk(walk, d.body);
    }
    std::vector<uint32_t> out;
    uint32_t k = 0;
    for (const Directive& d : ir.directives) {
        if (d.name != "fn") continue;
        ++k;
        if (named.count(fn_directive_name(d))) out.push_back(k);
    }
    return out;
}

// v0.5.0 (P-3): @fn names passed to cap.ffi_callback_addr(<fn>) anywhere in the unit, in @fn declaration order (1-based indices).
inline std::vector<uint32_t> ffi_callback_fns(const UnitIR& ir) {
    std::set<std::string> named;
    const auto walk = [&](const auto& self, const std::vector<Stmt>& body) -> void {
        for (const Stmt& s : body) {
            const std::string_view h = s.head;
            for (size_t pos = 0; (pos = h.find("cap.ffi_callback_addr(", pos)) != std::string_view::npos;) {
                const size_t open = pos + 21;
                const size_t close = h.find(')', open + 1);
                if (close != std::string_view::npos) {
                    const std::string_view a = trim(h.substr(open + 1, close - open - 1));
                    if (!a.empty() && is_ident(a, false)) named.insert(std::string(a));
                    pos = close + 1;
                } else {
                    break;
                }
            }
            self(self, s.body);
        }
    };
    for (const Directive& d : ir.directives) {
        if (d.name == "wave" || d.name == "fn") walk(walk, d.body);
    }
    std::vector<uint32_t> out;
    uint32_t k = 0;
    for (const Directive& d : ir.directives) {
        if (d.name != "fn") continue;
        ++k;
        if (named.count(fn_directive_name(d))) out.push_back(k);
    }
    return out;
}

// `%v` or `%v + <decimal literal>`: the SSA base and its constant offset.
inline std::optional<std::pair<std::string, uint64_t>> ssa_plus_const(std::string_view e) {
    e = trim(e);
    const size_t plus = e.find('+');
    const std::string_view base = trim(e.substr(0, plus));
    if (base.size() < 2 || base.front() != '%' || !is_ident(base.substr(1), false)) return std::nullopt;
    if (plus == std::string_view::npos) return std::pair{std::string(base), uint64_t(0)};
    const auto k = parse_uint(trim(e.substr(plus + 1)));
    if (!k || *k > 0x7FFFFFFFu) return std::nullopt;
    return std::pair{std::string(base), *k};
}

// 32-byte SIMD byte-slice operations. `add(code, where, msg)` receives every violation.
//   %m:u32 = byte.ascii_mask32(S, %i)     bit k (0..31) == (S[%i + k] & 0x80) != 0
//   %m:u32 = byte.eq_mask32(S, %i, %b0)   bit k (0..31) == (S[%i + k] == %b0)
template <class Add>
inline void check_byte_ops(const std::vector<Stmt>& body, const std::vector<IrContract::IrParamSpec>& params, const std::string& where0,
                           Add& add, std::vector<std::tuple<std::string, uint64_t, std::string>> wit = {}) {
    for (const Stmt& s : body) {
        const std::string_view h = s.head;
        const std::string where = where0 + ": " + s.head;
        if (starts_with(h, "proof.bounds(") || starts_with(h, "proof.affine_bounds(")) {
            if (auto c = parse_call(h); c && c->args.size() == 1) {
                const std::string_view e = c->args[0];
                const size_t lt = e.find('<');
                if (lt != std::string_view::npos) {
                    if (auto l = ssa_plus_const(e.substr(0, lt))) wit.emplace_back(l->first, l->second, std::string(trim(e.substr(lt + 1))));
                }
            }
        }
        for (size_t p = h.find("byte."); p != std::string_view::npos; p = h.find("byte.", p + 5)) {
            if (p > 0 && (is_ident(h.substr(p - 1, 1), false) || h[p - 1] == '%' || h[p - 1] == '.' || (h[p - 1] >= '0' && h[p - 1] <= '9'))) continue;
            const size_t eq = h.find(" = ");
            const auto c = eq != std::string_view::npos && eq + 3 == p ? parse_call(h.substr(p), true) : std::nullopt;
            const bool ascii = c && c->name == "byte.ascii_mask32", eqm = c && c->name == "byte.eq_mask32";
            if ((!ascii && !eqm) || s.has_block) {
                add("ir.byte_op", where, "expected '%m:u32 = byte.ascii_mask32(S, %idx)' or '%m:u32 = byte.eq_mask32(S, %idx, %b)'");
                break;
            }
            const std::string_view lhs = trim(h.substr(0, eq));
            const size_t colon = lhs.find(':');
            const std::string_view name = trim(lhs.substr(0, colon));
            if (colon == std::string_view::npos || name.size() < 2 || name.front() != '%' || !is_ident(name.substr(1), false) ||
                trim(lhs.substr(colon + 1)) != "u32" || c->args.size() != (ascii ? 2u : 3u)) {
                add("ir.byte_op", where, std::format("{} defines one u32 bitmask from {} operands", c->name, ascii ? 2 : 3));
                break;
            }
            const auto ps = std::find_if(params.begin(), params.end(), [&](const auto& q) { return q.is_region && q.name == trim(c->args[0]); });
            if (ps == params.end() || ps->scalar != ScalarTy::U8 || ps->elem_size != 1 || ps->elem_type != "u8") {
                add("ir.byte_op", where, std::format("{}: '{}' is not a region<u8, Len> / region_mut<u8, Len> parameter", c->name, c->args[0]));
                break;
            }
            const auto ix = ssa_plus_const(c->args[1]);
            if (!ix) {
                add("ir.byte_op", where, std::format("{}: index '{}' must be %idx or %idx + <literal>", c->name, c->args[1]));
                break;
            }
            const bool ok = std::any_of(wit.begin(), wit.end(), [&](const auto& w) {
                return std::get<0>(w) == ix->first && std::get<1>(w) >= ix->second + 31 && std::get<2>(w) == trim(ps->len_expr);
            });
            if (!ok) {
                add("ir.byte_bounds_missing", where,
                    std::format("{} reads 32 bytes: no proof.bounds({} + {} < {}) in scope", c->name, ix->first, ix->second + 31, ps->len_expr));
            }
        }
        if (!s.body.empty()) check_byte_ops(s.body, params, where0, add, wit);
    }
}

// Phase S2: the SSA values in scope and their types ("" when the IR text does not determine one).
using SsaTypes = std::map<std::string, std::string, std::less<>>;

// "%v" | "%v:T" -> (name, T)
inline std::pair<std::string, std::string> split_ssa_decl(std::string_view s) {
    s = trim(s);
    const size_t colon = s.find(':');
    return {std::string(trim(s.substr(0, colon))), colon == std::string_view::npos ? std::string() : std::string(trim(s.substr(colon + 1)))};
}

// The SSA values one statement binds: `inner` is visible in its block only, `results` from the next statement on.
struct SsaBinds {
    std::vector<std::pair<std::string, std::string>> inner, results;
};

//   %v:T = op(..)
//   wave.for %i = LB to UB step S [unroll(U)] [iter(%a[:T] = <init>, ..) -> (%r, ..)]     (%i is u64)
//   wave.while [iter(%a[:T] = <init>, ..) -> (%r, ..)]
//   wave.if (%c) | wave.switch (%t)  [-> (%r:T, ..)]
//   wave.loop iv(%i = LB .. UB step S)                                                    (%i is u64)
inline SsaBinds ssa_binds(std::string_view h, const SsaTypes& scope, const std::vector<IrContract::IrParamSpec>& params) {
    SsaBinds b;
    const size_t eq = h.find(" = ");
    if (starts_with(h, "%")) {
        if (eq != std::string_view::npos) b.results.push_back(split_ssa_decl(h.substr(0, eq)));
        return b;
    }
    if (!starts_with(h, "wave.")) return b;
    for (const std::string_view loop : {std::string_view("wave.for "), std::string_view("wave.loop iv(")}) {
        if (starts_with(h, loop) && eq != std::string_view::npos) {
            b.inner.emplace_back(split_ssa_decl(h.substr(loop.size(), eq - loop.size())).first, "u64");
        }
    }
    const size_t arrow = h.find(" -> (");
    const size_t iter = h.find(" iter(");
    if (iter != std::string_view::npos && arrow != std::string_view::npos && iter + 6 < arrow) {
        for (const std::string& e : split_args(h.substr(iter + 6, arrow - iter - 7), true)) {
            const size_t at = e.find(" = ");
            auto v = split_ssa_decl(std::string_view(e).substr(0, at));
            if (v.second.empty() && at != std::string::npos) {  // the type of the initial value
                const std::string_view init = trim(std::string_view(e).substr(at + 3));
                if (const auto t = scope.find(init); t != scope.end()) v.second = t->second;
                else if (parse_u64_literal(init)) v.second = "u64";
                for (const auto& q : params) {
                    if (q.name == init && !q.is_region) v.second = q.type_text;
                }
            }
            b.inner.push_back(std::move(v));
        }
    }
    if (arrow != std::string_view::npos && h.back() == ')') {
        const size_t iters = b.inner.size(), first = starts_with(h, "wave.for ") ? 1 : 0;
        for (const std::string& r : split_args(h.substr(arrow + 5, h.size() - arrow - 6), true)) {
            auto v = split_ssa_decl(r);
            const size_t k = first + b.results.size();
            if (v.second.empty() && k < iters) v.second = b.inner[k].second;
            b.results.push_back(std::move(v));
        }
    }
    return b;
}

// Phase 4.7B: what is known about the u64 values of one function body at a program point, name + off < bound:
//   explicit   proof.bounds(%i < L) / proof.affine_bounds(%i < L) (also %i + k), earlier in the block or in an enclosing one
//   inferred   wave.if (%c) { .. } and everything behind wave.cond(%c) in its loop body, for %c:bool = cmp.lt(%i, L)
//              %r:u64 = select.scalar(%c, %i, %f) with such a %c and %f < L (literals, or a fact about %f)
//              %r:u64 = bit.and(%x, K) with a literal K: %r < K + 1
// The inferred ones hold by the semantics of the statement alone (cmp.lt on u64 is unsigned); the verifiers still prove every
// access. %i, %x are u64 values or parameters; a const.u64 value counts as its literal. Rebinding a name ends its facts.
struct IndexFact {
    std::string name;
    uint64_t off = 0;
    std::string bound;             // the text of L
    std::optional<uint64_t> lit;   // its value, if it is a literal
    bool inferred = false;
    bool affine = false;           // a proof.affine_bounds statement
    // %name < extent (the text of a region extent / array length)?
    bool covers(std::string_view extent, uint64_t need_off = 0) const {
        if (off < need_off) return false;
        auto sq = [](std::string_view s) {
            std::string o;
            for (char ch : s) {
                if (ch != ' ') o.push_back(ch);
            }
            return o;
        };
        const std::string sb = sq(bound), se = sq(extent);
        if (sb == se) return true;
        const auto e = parse_uint(extent);
        if (e && lit && *lit <= *e) return true;
        // Sound monotonicity: X <= K*X (literal K >= 1), and X <= X+Y or Y+X (unsigned no-overflow).
        if (const size_t star = se.find('*'); star != std::string::npos) {
            const auto k = parse_uint(std::string_view(se).substr(0, star));
            const std::string_view rhs = std::string_view(se).substr(star + 1);
            if (k && *k >= 1 && sb == rhs) return true;
            if (const size_t sb_star = sb.find('*'); sb_star != std::string::npos) {
                const auto kb = parse_uint(std::string_view(sb).substr(0, sb_star));
                if (k && kb && *kb <= *k && std::string_view(sb).substr(sb_star + 1) == rhs) return true;
            }
        }
        if (const size_t plus = se.find('+'); plus != std::string::npos) {
            const std::string_view lhs = std::string_view(se).substr(0, plus);
            const std::string_view rhs = std::string_view(se).substr(plus + 1);
            if (sb == lhs || sb == rhs) return true;
        }
        if (const size_t sl = sb.find('/'); sl != std::string::npos) {
            if (const auto dv = parse_uint(std::string_view(sb).substr(sl + 1)); dv && *dv >= 1 && std::string_view(sb).substr(0, sl) == se) {
                return true;
            }
        }
        return false;
    }
};
inline std::set<std::string> axiom_positive_params(const UnitIR& ir) {
    std::set<std::string> pos;
    const Directive* ax = ir.find("axiom");
    if (!ax) return pos;
    for (const Stmt& s : ax->body) {
        if (!starts_with(s.head, "req ")) continue;
        const auto c = parse_call(trim(std::string_view(s.head).substr(4)));
        if (!c || c->args.size() != 1) continue;
        if (c->name == "proof.pow2") {
            const std::string_view p = trim(c->args[0]);
            if (is_ident(p, false)) pos.insert(std::string(p));
        } else if (c->name == "proof.size") {
            const std::string_view e = trim(c->args[0]);
            if (const size_t ge = e.find(">="); ge != std::string_view::npos) {
                const std::string_view lhs = trim(e.substr(0, ge));
                const auto rhs = parse_uint(trim(e.substr(ge + 2)));
                if (is_ident(lhs, false) && rhs && *rhs >= 1) pos.insert(std::string(lhs));
            } else if (const size_t gt = e.find('>'); gt != std::string_view::npos && (gt + 1 >= e.size() || e[gt + 1] != '=')) {
                const std::string_view lhs = trim(e.substr(0, gt));
                const auto rhs = parse_uint(trim(e.substr(gt + 1)));
                if (is_ident(lhs, false) && rhs) pos.insert(std::string(lhs));
            }
        }
    }
    return pos;
}

class IndexFacts {
public:
    explicit IndexFacts(const std::vector<IrContract::IrParamSpec>& params, std::set<std::string> pos_params = {},
                        const ConstPool* pool = nullptr)
        : params_(params), pos_params_(std::move(pos_params)), pool_(pool) {
        for (const auto& p : params) {
            if (!p.is_region) types_[p.name] = p.type_text;
        }
    }
    // visit(stmt, facts): every statement of the body in program order, with the facts in scope in front of it
    template <class Visit>
    void walk(const std::vector<Stmt>& body, Visit&& visit) {
        walk(body, visit, [] {}, [] {});
    }
    // Phase 4.7.5: enter() before the statements of a nested block (a loop body, a wave.if / wave.else arm, a case), leave() after
    // them, so a visitor can keep its own per-block state (nothing a block learns leaks into its siblings or its parent).
    template <class Visit, class Enter, class Leave>
    void walk(const std::vector<Stmt>& body, Visit&& visit, Enter&& enter, Leave&& leave) {
        block(body, visit, enter, leave, types_, {}, {});
    }

private:
    struct Def {
        std::string op;
        std::vector<std::string> args;
    };
    using Defs = std::map<std::string, Def, std::less<>>;
    using Facts = std::vector<IndexFact>;
    const std::vector<IrContract::IrParamSpec>& params_;
    std::set<std::string> pos_params_;
    const ConstPool* pool_ = nullptr;
    SsaTypes types_;

    static bool is_u64(const SsaTypes& T, std::string_view n) {
        const auto it = T.find(n);
        return it != T.end() && it->second == "u64";
    }
    std::optional<uint64_t> value(const Defs& D, std::string_view e) const {
        e = trim(e);
        if (const auto v = parse_uint(e)) return v;
        const auto it = D.find(e);
        if (it == D.end() || it->second.args.size() != 1) return std::nullopt;
        if (it->second.op == "const.u64") return parse_uint(it->second.args[0]);
        if (it->second.op == "const.len" && pool_ != nullptr) {
            if (const ConstTable* ct = pool_->find(trim(it->second.args[0]))) return ct->size;
        }
        return std::nullopt;
    }
    static void rebind(const std::string& n, const std::string& type, SsaTypes& T, Defs& D, Facts& F) {
        std::erase_if(F, [&](const IndexFact& f) { return f.name == n || f.bound == n; });
        std::erase_if(D, [&](const auto& d) { return d.first == n || std::find(d.second.args.begin(), d.second.args.end(), n) != d.second.args.end(); });
        T.insert_or_assign(n, type);
    }
#if defined(_MSC_VER)
#define JOT_TCB_NOINLINE __declspec(noinline)
#else
#define JOT_TCB_NOINLINE __attribute__((noinline))
#endif
    // all facts `cond` states when it is true (handles cmp.lt, cmp.le with literal, and bit.and conjunctions)
    JOT_TCB_NOINLINE void collect_guards(std::string_view cond, const SsaTypes& T, const Defs& D, std::vector<IndexFact>& out, int depth = 0) const {
        if (depth > 8) return;
        const auto it = D.find(trim(cond));
        if (it == D.end() || it->second.args.size() != 2) return;
        const std::string& op = it->second.op;
        if (op == "bit.and") {
            collect_guards(it->second.args[0], T, D, out, depth + 1);
            collect_guards(it->second.args[1], T, D, out, depth + 1);
            return;
        }
        if (op == "cmp.lt" && is_u64(T, it->second.args[0])) {
            const std::string& l = it->second.args[1];
            if (const auto v = value(D, l)) {
                out.push_back(IndexFact{it->second.args[0], 0, std::to_string(*v), v, true});
            } else if (is_u64(T, l)) {
                out.push_back(IndexFact{it->second.args[0], 0, l, std::nullopt, true});
            }
        } else if (op == "cmp.le" && is_u64(T, it->second.args[0])) {
            if (const auto v = value(D, it->second.args[1]); v && *v < UINT64_MAX) {
                out.push_back(IndexFact{it->second.args[0], 0, std::to_string(*v + 1), *v + 1, true});
            }
        }
    }
    std::vector<IndexFact> guards(std::string_view cond, const SsaTypes& T, const Defs& D) const {
        std::vector<IndexFact> out;
        collect_guards(cond, T, D, out, 0);
        return out;
    }
    // extract region extent of a parameter by name (for sealed index<Target> loads)
    std::string param_extent(std::string_view name) const {
        for (const auto& p : params_) {
            if (p.name != name || !p.is_region) continue;
            std::string o;
            for (char ch : p.type_text) {
                if (ch != ' ') o.push_back(ch);
            }
            for (std::string_view pre : {std::string_view("region<"), std::string_view("region_mut<")}) {
                if (o.starts_with(pre) && o.ends_with(">")) {
                    const std::string in = o.substr(pre.size(), o.size() - pre.size() - 1);
                    const size_t comma = in.rfind(',');
                    return comma == std::string::npos ? std::string() : in.substr(comma + 1);
                }
            }
        }
        return {};
    }
    std::string sealed_target_extent(std::string_view name) const {
        for (const auto& p : params_) {
            if (p.name != name || !p.is_region) continue;
            std::string o;
            for (char ch : p.type_text) {
                if (ch != ' ') o.push_back(ch);
            }
            if (o.starts_with("region<index<")) {
                const size_t close = o.find('>', 13);
                if (close != std::string::npos) return param_extent(o.substr(13, close - 13));
            }
        }
        return {};
    }
    void add_proof_fact(std::string_view h, const Defs& D, Facts& F) const {
        if (const auto c = parse_call(h); c && c->args.size() == 1) {
            const std::string_view e = c->args[0];
            const size_t lt = e.find('<');
            if (lt != std::string_view::npos && e.find('<', lt + 1) == std::string_view::npos) {
                const std::string b(trim(e.substr(lt + 1)));
                const bool is_aff = starts_with(h, "proof.affine_bounds(");
                if (const auto l = ssa_plus_const(e.substr(0, lt))) {
                    F.push_back(IndexFact{l->first, l->second, b, value(D, b), false, is_aff});
                    std::string cur = b;
                    for (int step = 0; step < 4; ++step) {
                        const auto dit = D.find(cur);
                        if (dit == D.end()) break;
                        if ((dit->second.op == "idx.align_down" || dit->second.op == "align_down") && dit->second.args.size() == 2) {
                            cur = dit->second.args[0];
                            F.push_back(IndexFact{l->first, l->second, cur, value(D, cur), true, is_aff});
                        } else if (dit->second.op == "bit.shr" && dit->second.args.size() == 2) {
                            if (const auto sh = value(D, dit->second.args[1]); sh && *sh >= 1 && *sh <= 10) {
                                const std::string& base = dit->second.args[0];
                                F.push_back(IndexFact{l->first, l->second, base + "/" + std::to_string(uint64_t(1) << *sh), std::nullopt, true, is_aff});
                                F.push_back(IndexFact{l->first, l->second, base, value(D, base), true, is_aff});
                                cur = base;
                            } else {
                                break;
                            }
                        } else if (dit->second.op == "select.scalar" && dit->second.args.size() == 3) {
                            const auto v1 = value(D, dit->second.args[1]), v2 = value(D, dit->second.args[2]);
                            if (v1 && *v1 == 0) {
                                cur = dit->second.args[2];
                                F.push_back(IndexFact{l->first, l->second, cur, value(D, cur), true, is_aff});
                            } else if (v2 && *v2 == 0) {
                                cur = dit->second.args[1];
                                F.push_back(IndexFact{l->first, l->second, cur, value(D, cur), true, is_aff});
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                } else if (const std::string_view lhs = trim(e.substr(0, lt)); lhs.starts_with("masked(") && lhs.ends_with(")")) {
                    const auto mc = parse_call(lhs);
                    if (mc && mc->args.size() == 2) {
                        std::string_view idx_part = trim(mc->args[1]);
                        if (const size_t pl = idx_part.find('+'); pl != std::string_view::npos) idx_part = trim(idx_part.substr(0, pl));
                        if (!idx_part.empty()) F.push_back(IndexFact{std::string(idx_part), 0, b, value(D, b), false, is_aff});
                    }
                }
            }
        }
    }
    void add_for_fact(std::string_view h, const Defs& di, Facts& fi) const {
        const size_t eqp = h.find(" = ");
        const size_t top = eqp == std::string_view::npos ? std::string_view::npos : h.find(" to ", eqp + 3);
        const size_t stp = top == std::string_view::npos ? std::string_view::npos : h.find(" step ", top + 4);
        if (eqp != std::string_view::npos && top != std::string_view::npos && stp != std::string_view::npos) {
            const std::string iv(trim(h.substr(9, eqp - 9)));
            const std::string lim(trim(h.substr(top + 4, stp - (top + 4))));
            if (!iv.empty() && !lim.empty()) {
                fi.push_back(IndexFact{iv, 0, lim, value(di, lim), true, false});
                const auto dit = di.find(lim);
                if (dit != di.end() && (dit->second.op == "align_down" || dit->second.op == "idx.align_down") && dit->second.args.size() == 2) {
                    const std::string& orig = dit->second.args[0];
                    fi.push_back(IndexFact{iv, 0, orig, value(di, orig), true, false});
                } else if (dit != di.end() && dit->second.op == "select.scalar" && dit->second.args.size() == 3) {
                    const auto v1 = value(di, dit->second.args[1]), v2 = value(di, dit->second.args[2]);
                    if (v1 && *v1 == 0) fi.push_back(IndexFact{iv, 0, dit->second.args[2], value(di, dit->second.args[2]), true, false});
                    else if (v2 && *v2 == 0) fi.push_back(IndexFact{iv, 0, dit->second.args[1], value(di, dit->second.args[1]), true, false});
                }
            }
        }
    }
    JOT_TCB_NOINLINE void add_iadd_facts(const std::string& name, const std::string& a0, const std::string& a1,
                                         const Defs& D, const Facts& F, std::vector<IndexFact>& made) const {
        // Sound 2D row-major & SoA & partitioned-extent composition for name = iadd(a0, a1):
        auto try_pair = [&](const std::string& base_arg, const std::string& col_arg) {
            // 1. Unwrap row-major base: %a0 = imul(%r, S), %a1 = iadd(%a0, S), ... -> (%r, S, roff)
            std::string cur = base_arg, stride;
            uint64_t roff = 0;
            for (int step = 0; step < 8; ++step) {
                const auto it = D.find(cur);
                if (it == D.end() || it->second.args.size() != 2) break;
                if (it->second.op == "imul") {
                    const std::string& r = it->second.args[0];
                    const std::string& s = it->second.args[1];
                    if (stride.empty() || stride == s) {
                        // r + roff < M and col + coff < s  =>  (r + roff)*s + col + coff < M*s
                        for (const IndexFact& fr : F) {
                            if (fr.name != r || fr.off < roff) continue;
                            for (const IndexFact& fc : F) {
                                if (fc.name == col_arg && fc.covers(s)) {
                                    made.push_back(IndexFact{name, fc.off, fr.bound + "*" + s, std::nullopt, true});
                                }
                            }
                            if (const auto cit = D.find(col_arg); cit != D.end() &&
                                (cit->second.op == "idx.align_down" || cit->second.op == "align_down") &&
                                cit->second.args.size() == 2 && cit->second.args[0] == s) {
                                made.push_back(IndexFact{name, 0, fr.bound + "*" + s, std::nullopt, true});
                            }
                        }
                    }
                    break;
                }
                if (it->second.op == "iadd") {
                    const std::string& l = it->second.args[0];
                    const std::string& r = it->second.args[1];
                    if (stride.empty()) {
                        stride = r;
                        cur = l;
                        ++roff;
                    } else if (r == stride) {
                        cur = l;
                        ++roff;
                    } else if (l == stride) {
                        cur = r;
                        ++roff;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            // 2. SoA repeated stride: %b < N, %bjy = iadd(%b, N) => %bjy < 2*N, %bjz = iadd(%bjy, N) => %bjz < 3*N
            {
                std::string u = base_arg;
                uint64_t mult = 1;
                for (int step = 0; step < 15; ++step) {
                    bool found_base = false;
                    for (const IndexFact& fx : F) {
                        if (fx.name == u && fx.covers(col_arg)) {
                            made.push_back(IndexFact{name, fx.off, std::to_string(mult + 1) + "*" + col_arg, std::nullopt, true});
                            found_base = true;
                        }
                    }
                    if (found_base) break;
                    const auto it = D.find(u);
                    if (it == D.end() || it->second.op != "iadd" || it->second.args.size() != 2) break;
                    if (it->second.args[1] == col_arg) {
                        u = it->second.args[0];
                        ++mult;
                    } else if (it->second.args[0] == col_arg) {
                        u = it->second.args[1];
                        ++mult;
                    } else {
                        break;
                    }
                }
            }
            // 3. Partitioned extent M + N: if col + off < N, then iadd(M, col) + off < M + N
            for (const IndexFact& fc : F) {
                if (fc.name == col_arg && !base_arg.empty() && base_arg.front() != '%') {
                    made.push_back(IndexFact{name, fc.off, base_arg + "+" + fc.bound, std::nullopt, true});
                }
            }
            // 4. Fractional butterfly stride: base + off < X/K (where col <= X/K), k steps => name + off < (k+1)*(X/K) <= X
            auto unwrap_frac = [&](const std::string& v) -> std::pair<std::string, uint64_t> {
                std::string x = v;
                for (int s = 0; s < 4; ++s) {
                    const auto it = D.find(x);
                    if (it == D.end()) break;
                    if ((it->second.op == "idx.align_down" || it->second.op == "align_down") && it->second.args.size() == 2) {
                        x = it->second.args[0];
                        continue;
                    }
                    if (it->second.op == "bit.shr" && it->second.args.size() == 2) {
                        if (const auto sh = value(D, it->second.args[1]); sh && *sh >= 1 && *sh <= 6) {
                            return {it->second.args[0], uint64_t(1) << *sh};
                        }
                    }
                    break;
                }
                return {{}, 0};
            };
            const auto [fbase, fdiv] = unwrap_frac(col_arg);
            if (!fbase.empty() && fdiv >= 2) {
                const std::string ftok = fbase + "/" + std::to_string(fdiv);
                std::string u = base_arg;
                uint64_t steps = 1;
                for (int st = 0; st < 16; ++st) {
                    bool hit = false;
                    for (const IndexFact& fx : F) {
                        if (fx.name == u && fx.bound == ftok && steps < fdiv) {
                            made.push_back(IndexFact{name, fx.off, fbase, value(D, fbase), true});
                            hit = true;
                        }
                    }
                    if (hit) break;
                    const auto it = D.find(u);
                    if (it == D.end() || it->second.op != "iadd" || it->second.args.size() != 2) break;
                    if (it->second.args[1] == col_arg) {
                        u = it->second.args[0];
                        ++steps;
                    } else if (it->second.args[0] == col_arg) {
                        u = it->second.args[1];
                        ++steps;
                    } else {
                        break;
                    }
                }
            }
        };
        try_pair(a0, a1);
        if (a0 != a1) try_pair(a1, a0);
    }
    JOT_TCB_NOINLINE void apply_assign(std::string_view h, const std::string& name, const std::string& type, SsaTypes& T, Defs& D, Facts& F) const {
        const auto c = parse_call(h.substr(h.find(" = ") + 3), true);
        std::vector<IndexFact> made;
        if (c && type == "u64") {
            if (c->name == "select.scalar" && c->args.size() == 3) {
                const std::string_view a1 = trim(c->args[1]), a2 = trim(c->args[2]);
                for (const IndexFact& g : guards(c->args[0], T, D)) {
                    if (g.name == a1) {
                        const auto f = value(D, a2);
                        const bool below = f ? g.lit && *f < *g.lit : std::any_of(F.begin(), F.end(), [&](const IndexFact& x) {
                            return x.name == a2 && x.off == 0 && x.covers(g.bound);
                        });
                        if (below) made.push_back(IndexFact{name, 0, g.bound, g.lit, true});
                    }
                }
                const auto v1 = value(D, a1), v2 = value(D, a2);
                if (v1 && v2) {
                    const uint64_t hi = std::max(*v1, *v2);
                    if (hi < UINT64_MAX) made.push_back(IndexFact{name, 0, std::to_string(hi + 1), hi + 1, true});
                } else {
                    for (const IndexFact& fa : F) {
                        if (fa.name == a1) {
                            const bool b_ok = (v2 && fa.off == 0 && fa.lit && *v2 < *fa.lit) ||
                                              std::any_of(F.begin(), F.end(), [&](const IndexFact& fb) {
                                                  return fb.name == a2 && fb.off >= fa.off && fb.covers(fa.bound, fa.off);
                                              });
                            if (b_ok) made.push_back(IndexFact{name, fa.off, fa.bound, fa.lit, true});
                        } else if (fa.name == a2) {
                            const bool a_ok = (v1 && fa.off == 0 && fa.lit && *v1 < *fa.lit) ||
                                              std::any_of(F.begin(), F.end(), [&](const IndexFact& fb) {
                                                  return fb.name == a1 && fb.off >= fa.off && fb.covers(fa.bound, fa.off);
                                              });
                            if (a_ok) made.push_back(IndexFact{name, fa.off, fa.bound, fa.lit, true});
                        }
                    }
                }
            } else if (c->name == "bit.and" && c->args.size() == 2) {
                for (const std::string& a : c->args) {
                    if (const auto k = value(D, a); k && *k != UINT64_MAX) made.push_back(IndexFact{name, 0, std::to_string(*k + 1), *k + 1, true});
                    // Sound fractional mask: bit.and(x, isub(bit.shr(P, k), 1)) < P/2^k whenever F already proves P >= 2^k.
                    if (const auto dit = D.find(trim(a)); dit != D.end() && dit->second.op == "isub" && dit->second.args.size() == 2) {
                        if (const auto sv = value(D, dit->second.args[1]); sv && *sv == 1) {
                            const std::string& mvar = dit->second.args[0];
                            if (const auto mit = D.find(mvar); mit != D.end() && mit->second.op == "bit.shr" && mit->second.args.size() == 2) {
                                if (const auto sh = value(D, mit->second.args[1]); sh && *sh >= 1 && *sh <= 10) {
                                    const uint64_t need = uint64_t(1) << *sh;
                                    const std::string& pvar = mit->second.args[0];
                                    const bool proven_ge = std::any_of(F.begin(), F.end(), [&](const IndexFact& fx) {
                                        return fx.bound == pvar && fx.off + 1 >= need;
                                    });
                                    if (proven_ge) {
                                        made.push_back(IndexFact{name, 0, mvar, value(D, mvar), true});
                                        made.push_back(IndexFact{name, 0, pvar + "/" + std::to_string(need), std::nullopt, true});
                                    }
                                }
                            }
                        }
                    }
                    for (const IndexFact& fx : F) {
                        if (fx.name == trim(a) && fx.off == 0) made.push_back(IndexFact{name, 0, fx.bound, fx.lit, true});
                    }
                }
            } else if (c->name == "iadd" && c->args.size() == 2) {
                add_iadd_facts(name, std::string(trim(c->args[0])), std::string(trim(c->args[1])), D, F, made);
            } else if (c->name == "bit.shl" && c->args.size() == 2) {
                if (const auto kv = value(D, c->args[1]); kv && *kv >= 1 && *kv <= 6) {
                    const std::string_view x = trim(c->args[0]);
                    const uint64_t mul = uint64_t(1) << *kv;
                    for (const IndexFact& fx : F) {
                        if (fx.name != x || fx.off != 0) continue;
                        if (const size_t sl = fx.bound.find('/'); sl != std::string::npos) {
                            const auto dv = parse_uint(std::string_view(fx.bound).substr(sl + 1));
                            if (dv && *dv >= mul && (*dv % mul) == 0) {
                                const uint64_t nd = *dv / mul;
                                const std::string base = fx.bound.substr(0, sl);
                                made.push_back(IndexFact{name, mul - 1, nd == 1 ? base : base + "/" + std::to_string(nd),
                                                         nd == 1 ? value(D, base) : std::nullopt, true});
                            }
                        } else if (fx.lit && *fx.lit > 0 && *fx.lit <= (UINT64_MAX >> *kv)) {
                            const uint64_t hi = (*fx.lit) << *kv;
                            made.push_back(IndexFact{name, mul - 1, std::to_string(hi), hi, true});
                        }
                    }
                }
            } else if (c->name == "urem.checked" && c->args.size() == 3) {
                const std::string_view ds = trim(c->args[1]);
                const std::string_view fb = trim(c->args[2]);
                if (const auto dv = value(D, ds); dv && *dv > 0) {
                    const auto fv = value(D, fb);
                    const bool fb_ok = (fv && *fv < *dv) || std::any_of(F.begin(), F.end(), [&](const IndexFact& fx) {
                        return fx.name == fb && fx.off == 0 && fx.lit && *fx.lit <= *dv;
                    });
                    if (fb_ok) made.push_back(IndexFact{name, 0, std::to_string(*dv), dv, true});
                } else if (is_u64(T, ds) && pos_params_.count(std::string(ds)) != 0) {
                    const auto fv = value(D, fb);
                    const bool fb_ok = (fv && *fv == 0) || std::any_of(F.begin(), F.end(), [&](const IndexFact& fx) {
                        return fx.name == fb && fx.off == 0 && fx.covers(ds);
                    });
                    if (fb_ok) made.push_back(IndexFact{name, 0, std::string(ds), std::nullopt, true});
                }
            } else if (c->name == "udiv.checked" && c->args.size() == 3) {
                if (const auto dv = value(D, c->args[1]); dv && *dv >= 1) {
                    const std::string_view x = trim(c->args[0]), fb = trim(c->args[2]);
                    const auto fv = value(D, fb);
                    for (const IndexFact& fx : F) {
                        if (fx.name == x && fx.off == 0 && fx.lit && *fx.lit > 0) {
                            const uint64_t hi = ((*fx.lit - 1) / *dv) + 1;
                            if (fv && *fv < hi) made.push_back(IndexFact{name, 0, std::to_string(hi), hi, true});
                        }
                    }
                }
            } else if (c->name == "bit.shr" && c->args.size() == 2) {
                if (const auto kv = value(D, c->args[1]); kv && *kv < 64) {
                    const std::string_view x = trim(c->args[0]);
                    if (*kv >= 1) {
                        const uint64_t top = (UINT64_MAX >> *kv) + 1;
                        made.push_back(IndexFact{name, 0, std::to_string(top), top, true});
                    }
                    for (const IndexFact& fx : F) {
                        if (fx.name == x && fx.off == 0 && fx.lit && *fx.lit > 0) {
                            const uint64_t hi = ((*fx.lit - 1) >> *kv) + 1;
                            made.push_back(IndexFact{name, 0, std::to_string(hi), hi, true});
                        } else if (fx.name == x && *kv >= 1 && *kv <= 6 && !fx.bound.empty()) {
                            const uint64_t off_s = fx.off >> *kv;
                            made.push_back(IndexFact{name, off_s, fx.bound + "/" + std::to_string(uint64_t(1) << *kv), std::nullopt, true});
                        }
                    }
                }
            } else if (c->name == "cast.zext<u64>" && c->args.size() == 1) {
                const auto st = T.find(trim(c->args[0]));
                if (st != T.end()) {
                    if (st->second == "bool") made.push_back(IndexFact{name, 0, "2", uint64_t(2), true});
                    else if (st->second == "u8") made.push_back(IndexFact{name, 0, "256", uint64_t(256), true});
                    else if (st->second == "u16") made.push_back(IndexFact{name, 0, "65536", uint64_t(65536), true});
                    else if (st->second == "u32") made.push_back(IndexFact{name, 0, "4294967296", uint64_t(4294967296ULL), true});
                }
            } else if (c->name == "const.u64" && c->args.size() == 1) {
                if (const auto k = parse_uint(c->args[0]); k && *k < UINT64_MAX) {
                    made.push_back(IndexFact{name, 0, std::to_string(*k + 1), *k + 1, true});
                }
            } else if (c->name == "idx.align_down" && c->args.size() == 2) {
                const std::string orig(trim(c->args[0]));
                if (!orig.empty()) made.push_back(IndexFact{name, 0, orig, value(D, orig), true});
            } else if (starts_with(c->name, "load.scalar<") && c->args.size() >= 2) {
                if (const std::string te = sealed_target_extent(trim(c->args[0])); !te.empty()) {
                    made.push_back(IndexFact{name, 0, te, parse_uint(te), true});
                }
            }
        }
        rebind(name, type, T, D, F);
        for (IndexFact& f : made) {
            if (f.bound != name) F.push_back(std::move(f));
        }
        if (c) {
            Def d{c->name, {}};
            for (const std::string& a : c->args) d.args.emplace_back(trim(a));
            if (std::find(d.args.begin(), d.args.end(), name) == d.args.end()) D.insert_or_assign(name, std::move(d));
        }
    }
    template <class Visit, class Enter, class Leave>
    void block(const std::vector<Stmt>& body, Visit&& visit, Enter&& enter, Leave&& leave, SsaTypes T, Defs D, Facts F) {
        std::vector<std::pair<std::string, std::string>> pending;  // the results of a wave.if are not visible in its wave.else
        for (const Stmt& s : body) {
            const std::string_view h = s.head;
            if (h != "wave.else") {
                for (const auto& [n, ty] : pending) rebind(n, ty, T, D, F);
                pending.clear();
            }
            visit(s, std::as_const(F));
            if (starts_with(h, "proof.bounds(") || starts_with(h, "proof.affine_bounds(")) {
                add_proof_fact(h, D, F);
                continue;
            }
            if (starts_with(h, "wave.cond(")) {
                if (const auto c = parse_call(h); c && c->args.size() == 1) {
                    for (IndexFact& f : guards(c->args[0], T, D)) F.push_back(std::move(f));
                }
                continue;
            }
            SsaBinds b = ssa_binds(h, T, params_);
            if (!s.body.empty()) {
                SsaTypes ti = T;
                Defs di = D;
                Facts fi = F;
                for (const auto& [n, ty] : b.inner) rebind(n, ty, ti, di, fi);
                if (starts_with(h, "wave.if (")) {
                    const size_t close = h.find(')');
                    if (close != std::string_view::npos) {
                        for (IndexFact& f : guards(h.substr(9, close - 9), ti, di)) fi.push_back(std::move(f));
                    }
                } else if (starts_with(h, "wave.for ")) {
                    add_for_fact(h, di, fi);
                }
                enter();
                block(s.body, visit, enter, leave, std::move(ti), std::move(di), std::move(fi));
                leave();
            }
            if (!starts_with(h, "%") || b.results.size() != 1) {
                if (h != "wave.else") pending = std::move(b.results);
                continue;
            }
            const auto& [name, type] = b.results.front();
            apply_assign(h, name, type, T, D, F);
        }
    }
};

// Phase S2 table operations (the only statements that name an @const table):
//   %n:u64 = const.len(<Name>)                T in {u8, u16, u32, u64}; %idx a u64 SSA value in scope, a u64 parameter or
//   %v:<T> = const.load<T>(<Name>, %idx)      a u64 literal; the table holds size / sizeof(T) >= 1 whole elements
template <class Add>
inline void check_const_ops(const std::vector<Stmt>& body, const ConstPool* pool, const std::vector<IrContract::IrParamSpec>& params,
                            const std::string& where0, Add& add, SsaTypes scope = {}) {
    std::vector<std::pair<std::string, std::string>> pending;  // bound by the previous statement
    for (const Stmt& s : body) {
        const std::string_view h = s.head;
        if (h != "wave.else") {  // the results of a wave.if are not visible in its own wave.else
            for (auto& [name, type] : pending) scope.insert_or_assign(std::move(name), std::move(type));
            pending.clear();
        }
        for (const std::string_view op : {std::string_view("const.len"), std::string_view("const.load")}) {
            const size_t p = h.find(op);
            if (p == std::string_view::npos) continue;
            const std::string where = where0 + ": " + s.head;
            const bool load = op == "const.load";
            const size_t eq = h.find(" = ");
            const auto c = eq != std::string_view::npos && eq + 3 == p ? parse_call(h.substr(p), true) : std::nullopt;
            const std::string_view lhs = trim(h.substr(0, eq == std::string_view::npos ? 0 : eq));
            const size_t colon = lhs.find(':');
            const std::string_view name = trim(lhs.substr(0, colon));
            const std::string_view type = colon == std::string_view::npos ? std::string_view() : trim(lhs.substr(colon + 1));
            const auto st = parse_scalar(type);
            const bool unsigned_int = st && (*st == ScalarTy::U8 || *st == ScalarTy::U16 || *st == ScalarTy::U32 || *st == ScalarTy::U64);
            const bool shape = c && !s.has_block && name.size() >= 2 && name.front() == '%' && is_ident(name.substr(1), false) && unsigned_int &&
                               (load ? c->name == std::format("const.load<{}>", type) && c->args.size() == 2
                                     : c->name == "const.len" && type == "u64" && c->args.size() == 1);
            if (!shape) {
                add("ir.const_op", where, "expected '%n:u64 = const.len(<Name>)' or '%v:T = const.load<T>(<Name>, %idx)', T in {u8, u16, u32, u64}");
                break;
            }
            const ConstTable* t = pool ? pool->find(trim(c->args[0])) : nullptr;
            if (!t) {
                add("ir.const_op", where, std::format("'{}' is not an @const table of this unit", c->args[0]));
                break;
            }
            if (!load) continue;
            if (t->elems(uint32_t(scalar_size(*st))) == 0) {
                add("ir.const_op", where, std::format("table '{}' ({} B) does not hold whole {} elements", t->name, t->size, type));
                break;
            }
            const std::string_view ix = trim(c->args[1]);
            if (ix.starts_with('%')) {
                const auto v = scope.find(ix);
                if (v == scope.end()) {
                    add("ir.const_op", where, std::format("index '{}' is not an SSA value in scope", ix));
                } else if (v->second != "u64") {
                    add("ir.const_op", where, std::format("index '{}' is {}, expected u64", ix, v->second.empty() ? "untyped" : v->second));
                }
                continue;
            }
            if (const auto lit = parse_u64_literal(ix)) {
                const uint64_t ne = t->elems(uint32_t(scalar_size(*st)));
                if (*lit >= ne) {
                    add("ir.const_op", where, std::format("constant index {} is out of bounds for @const table '{}' ({} {} elements)", *lit, t->name, ne, type));
                }
                continue;
            }
            const bool ok = std::any_of(params.begin(), params.end(),
                                        [&](const auto& q) { return q.name == ix && !q.is_region && q.scalar == ScalarTy::U64; });
            if (!ok) add("ir.const_op", where, std::format("index '{}' must be a u64 SSA value, a u64 parameter or a u64 literal", ix));
        }
        SsaBinds b = ssa_binds(h, scope, params);
        if (!s.body.empty()) {
            SsaTypes inner = scope;
            for (auto& [name, type] : b.inner) inner.insert_or_assign(std::move(name), std::move(type));
            check_const_ops(s.body, pool, params, where0, add, std::move(inner));
        }
        pending.insert(pending.end(), std::make_move_iterator(b.results.begin()), std::make_move_iterator(b.results.end()));
    }
}

}  // namespace tcb_detail

inline constexpr std::string_view kHostSiliconTarget = "x86_64.avx2_golden_cove";

// Phase 4.3: the local.buf<T, N> declarations of one body:  %name:local_mut<T, N> = local.buf<T, N>()
// T a scalar or a declared @type, 1 <= N, sizeof(T) * N <= 2048. Returns the function's local area in bytes (every
// buffer rounded up to 32 B, declaration order) -- the layout the compiler must use and the x86 pass admits.
template <class Add>
inline uint32_t local_buf_bytes(const std::vector<Stmt>& body, const TypeRegistry& types, const std::string& where, Add&& add) {
    uint64_t total = 0;
    const auto squash = [](std::string_view x) {
        std::string o;
        for (char c : x) {
            if (c != ' ') o.push_back(c);
        }
        return o;
    };
    const auto go = [&](const auto& self, const std::vector<Stmt>& b) -> void {
        for (const Stmt& st : b) {
            const size_t eq = st.head.find(" = local.buf<");
            if (eq == std::string::npos) {
                if (st.head.find("local.buf<") != std::string::npos || st.head.find(":local_mut<") != std::string::npos) {
                    add("ir.local_buf", where, std::format("'{}': expected %name:local_mut<T, N> = local.buf<T, N>()", st.head));
                }
                self(self, st.body);
                continue;
            }
            const std::string_view lhs = std::string_view(st.head).substr(0, eq), rhs = std::string_view(st.head).substr(eq + 3);
            const size_t colon = lhs.find(':');
            const std::string lt = colon == std::string_view::npos ? std::string() : squash(lhs.substr(colon + 1));
            const std::string rt = squash(rhs);
            if (colon == std::string_view::npos || !lt.starts_with("local_mut<") || !rt.starts_with("local.buf<") || !rt.ends_with(">()") ||
                lt.substr(9) != rt.substr(9, rt.size() - 11) || !st.body.empty()) {
                add("ir.local_buf", where, std::format("'{}': expected %name:local_mut<T, N> = local.buf<T, N>()", st.head));
                continue;
            }
            const std::string args = lt.substr(10, lt.size() - 11);
            const size_t comma = args.rfind(',');
            const std::string elem = comma == std::string::npos ? std::string() : args.substr(0, comma);
            // plain values (0: absent) rather than std::optional: GCC 13 -O3 reports a false maybe-uninitialized otherwise
            const uint64_t n = comma == std::string::npos ? 0 : tcb_detail::parse_uint(std::string_view(args).substr(comma + 1)).value_or(0);
            const uint64_t es = parse_vec(elem) ? 0 : types.sizeof_type(elem).value_or(0);
            if (es == 0 || parse_array_type(elem) || n < 1 || n > kLocalBufMaxBytes || es * n > kLocalBufMaxBytes) {
                add("ir.local_buf", where,
                    std::format("'{}': local.buf<T, N> needs a scalar or declared @type T, 1 <= N and sizeof(T) * N <= {} B", st.head,
                                kLocalBufMaxBytes));
                continue;
            }
            total += (es * n + 31) / 32 * 32;
        }
    };
    go(go, body);
    return uint32_t(std::min<uint64_t>(total, UINT32_MAX));
}

// Phase 4.3: struct.load_elem(R, %i, path, %k) / struct.store_elem(R, %i, path, %k, %v) with an SSA element index %k.
// `path` names an array<Elem, K> field (Elem a scalar, 1 <= K <= kElemIndexMaxLen) of R's @type struct, and %k < L with a
// literal L <= K must be known at the access: proof.bounds(%k < L) / proof.affine_bounds(%k < L) in scope (earlier in the same
// block or in an enclosing one), or (Phase 4.7B) a dominating guard (tcb_detail::IndexFacts). Phase 4.7B: the access is one
// load / store at base + i * sizeof(S) + offset(path) + k * sizeof(Elem), whatever K is; it stays inside the field because
// k < K (Phase 4.3 chose among K literal accesses). verify_ir, the x86-64 / AArch64 front ends and the hybrid verifier's model
// all ask this one function; the hybrid verifier then proves k < K bit-precisely at every access. `diag(where, message)`
// receives every violation. A literal k is folded to path[k] by each consumer.
inline constexpr uint64_t kElemIndexMaxLen = 4096;

template <class Diag>
inline bool check_elem_index(const UnitIR& ir, const TypeRegistry& types, Diag&& diag) {
    using namespace tcb_detail;
    bool ok = true;
    // region name -> element type, for the signature of one function plus its local.buf declarations
    using Regions = std::map<std::string, std::string, std::less<>>;
    const auto elem_of_type = [](std::string_view t) -> std::string {
        std::string o;
        for (char c : t) {
            if (c != ' ') o.push_back(c);
        }
        for (std::string_view p : {std::string_view("region<"), std::string_view("region_mut<"), std::string_view("local_mut<")}) {
            if (o.starts_with(p) && o.ends_with(">")) {
                const std::string in = o.substr(p.size(), o.size() - p.size() - 1);
                const size_t comma = in.rfind(',');
                return comma == std::string::npos ? std::string() : in.substr(0, comma);
            }
        }
        return {};
    };
    for (const Directive& d : ir.directives) {
        if (d.name != "wave" && d.name != "fn") continue;
        const Directive* sig = d.name == "wave" ? ir.find("axiom") : &d;
        const std::string where0 = d.name == "wave" ? std::string("@wave") : "@fn " + d.header.substr(0, d.header.find('('));
        Regions regs;
        std::vector<IrContract::IrParamSpec> params;
        if (sig) {
            const std::string_view header = sig->header;
            const size_t arrow = header.rfind(" -> ");
            const auto c = parse_call(arrow == std::string_view::npos ? header : header.substr(0, arrow), true);
            for (const std::string& p : c ? c->args : std::vector<std::string>{}) {
                const size_t colon = p.find(':');
                if (colon == std::string::npos) continue;
                IrContract::IrParamSpec ps;
                ps.name = std::string(trim(std::string_view(p).substr(0, colon)));
                ps.type_text = std::string(trim(std::string_view(p).substr(colon + 1)));
                const std::string e = elem_of_type(ps.type_text);
                ps.is_region = !e.empty();
                if (!e.empty()) regs[ps.name] = e;
                params.push_back(std::move(ps));
            }
        }
        IndexFacts(params, axiom_positive_params(ir)).walk(d.body, [&](const Stmt& s, const std::vector<IndexFact>& facts) {
            const std::string_view h = s.head;
            if (const size_t lb = h.find(" = local.buf<"); lb != std::string_view::npos && starts_with(h, "%")) {
                const std::string_view lhs = h.substr(0, lb);
                const size_t colon = lhs.find(':');
                if (colon != std::string_view::npos) {
                    const std::string e = elem_of_type(lhs.substr(colon + 1));
                    if (!e.empty()) regs[std::string(trim(lhs.substr(0, colon)))] = e;
                }
            } else if (const size_t rs = h.find(" = region.slice"); rs != std::string_view::npos && starts_with(h, "%")) {
                const std::string_view lhs = h.substr(0, rs);
                const size_t colon = lhs.find(':');
                if (colon != std::string_view::npos) {
                    const std::string e = elem_of_type(lhs.substr(colon + 1));
                    if (!e.empty()) regs[std::string(trim(lhs.substr(0, colon)))] = e;
                }
            }
            const size_t eq = h.find(" = ");
            const bool store = starts_with(h, "struct.store_elem(");
            const bool load = !store && eq != std::string_view::npos && starts_with(h.substr(eq + 3), "struct.load_elem(");
            std::optional<Call> c;
            if (load || store) c = parse_call(store ? h : h.substr(eq + 3), true);
            if (!c || c->args.size() != (store ? 5u : 4u) || !starts_with(trim(c->args[3]), "%")) return;
            const std::string where = where0 + ": " + s.head;
            const std::string R(trim(c->args[0])), path(trim(c->args[2])), k(trim(c->args[3]));
            const auto bad = [&](std::string m) {
                ok = false;
                diag(where, std::move(m));
            };
            const auto rit = regs.find(R);
            const StructDecl* sd = rit == regs.end() ? nullptr : types.find_struct(rit->second);
            std::string why;
            const auto ref = sd ? types.resolve_field_path(*sd, path, &why) : std::nullopt;
            const auto at = ref ? parse_array_type(ref->type_name) : std::nullopt;
            if (!sd) {
                bad(std::format("'{}' is not a region / local.buf of a @type struct", R));
            } else if (!at) {
                bad(ref ? std::format("field path '{}' is a {}, not an array<Elem, K>", path, ref->type_name) : why);
            } else if (!parse_scalar(at->elem)) {
                bad(std::format("the elements of {} ({}) are no scalars", path, ref->type_name));
            } else if (at->len > kElemIndexMaxLen) {
                bad(std::format("an SSA element index into {} needs K <= {} (use a literal index or a region of its own)", ref->type_name,
                                kElemIndexMaxLen));
            } else if (std::none_of(facts.begin(), facts.end(), [&](const IndexFact& f) { return f.name == k && f.off == 0 && f.lit && *f.lit <= at->len; })) {
                bad(std::format("the element index {} of {} ({}) needs proof.bounds({} < {}) (or proof.affine_bounds, or a dominating "
                                "cmp.lt guard) in scope",
                                k, path, ref->type_name, k, at->len));
            }
        });
    }
    return ok;
}

// Phase 4.7 review: the dominating-guard rule of check_elem_index for load.scalar / store.scalar / load.vec / store.vec with an SSA
// index into a region parameter or a local.buf. A function that compares the index (`%i`, or the `%k` of `%i = iadd(%k, c)`) with
// the extent of the region it accesses -- the literal, a const.u64 value holding it, or the extent's own name -- states a bounds
// guard, and the access then has to lie behind a sound one: a fact of tcb_detail::IndexFacts (proof.bounds / proof.affine_bounds in
// scope, a dominating u64 cmp.lt(%k, L) guard, select.scalar, bit.and) with %k + c + lanes - 1 < L <= extent. So a signed (i64)
// guard, cmp.ge / gt / le / ne, swapped operands, %k + 1 behind cmp.lt(%k, L), and an access behind (or beside, in the wave.else
// of) the guarded block are refused here as they are for an array element, not only by the hybrid verifier. An index that is not
// compared with the extent stays the hybrid verifier's to prove (Tier 2), as before. `diag(where, message)` receives every finding.
template <class Diag>
inline bool check_scalar_guards(const UnitIR& ir, Diag&& diag, const ConstPool* pool = nullptr) {
    using namespace tcb_detail;
    bool ok = true;
    // v0.5.0 (S-3): pre-scan unit-wide cap.win_open(Title, tlen, w, h, flags) constant dimensions
    uint64_t unit_win_min_pixels = 0;
    {
        auto scan_win = [&](const auto& self, const std::vector<Stmt>& body,
                            const std::map<std::string, uint64_t, std::less<>>& kmap) -> void {
            std::map<std::string, uint64_t, std::less<>> lk = kmap;
            for (const Stmt& st : body) {
                const std::string_view hh = st.head;
                const size_t eqp = hh.find(" = ");
                if (starts_with(hh, "%") && eqp != std::string_view::npos) {
                    const std::string nm(trim(hh.substr(0, hh.substr(0, eqp).find(':'))));
                    if (const auto cl = parse_call(hh.substr(eqp + 3), true)) {
                        if (cl->name == "const.u64" && cl->args.size() == 1) {
                            if (const auto v = parse_uint(trim(cl->args[0]))) lk[nm] = *v;
                        } else if (cl->name == "cap.win_open" && cl->args.size() >= 4) {
                            auto litv = [&](std::string_view sv) -> std::optional<uint64_t> {
                                sv = trim(sv);
                                if (const auto v = parse_uint(sv)) return v;
                                const auto it = lk.find(sv);
                                return it != lk.end() ? std::optional<uint64_t>(it->second) : std::nullopt;
                            };
                            const auto w = litv(cl->args[2]), h = litv(cl->args[3]);
                            if (w && h && *w > 0 && *h > 0 && *w <= 16384 && *h <= 16384) {
                                const uint64_t px = (*w) * (*h);
                                if (unit_win_min_pixels == 0 || px < unit_win_min_pixels) unit_win_min_pixels = px;
                            }
                        }
                    }
                }
                if (!st.body.empty()) self(self, st.body, lk);
            }
        };
        std::map<std::string, uint64_t, std::less<>> empty_k;
        for (const Directive& dd : ir.directives) {
            if (dd.name == "wave" || dd.name == "fn") scan_win(scan_win, dd.body, empty_k);
        }
    }
    // region<T, N> / region_mut<T, N> / local_mut<T, N> -> "N" (spaces removed), else ""
    const auto extent_of = [](std::string_view t) -> std::string {
        std::string o;
        for (char c : t) {
            if (c != ' ') o.push_back(c);
        }
        for (std::string_view p : {std::string_view("region<"), std::string_view("region_mut<"), std::string_view("local_mut<")}) {
            if (o.starts_with(p) && o.ends_with(">")) {
                const std::string in = o.substr(p.size(), o.size() - p.size() - 1);
                const size_t comma = in.rfind(',');
                return comma == std::string::npos ? std::string() : in.substr(comma + 1);
            }
        }
        return {};
    };
    // the lanes of a vector type text: <...xN> / vec<N> / a bare N, else 1
    const auto lanes_of = [](std::string_view t) -> uint64_t {
        t = trim(t);
        size_t e = t.size();
        while (e > 0 && t[e - 1] == '>') --e;
        size_t b = e;
        while (b > 0 && t[b - 1] >= '0' && t[b - 1] <= '9') --b;
        const auto n = b < e ? parse_uint(t.substr(b, e - b)) : std::nullopt;
        return n && *n >= 1 && *n <= 64 ? *n : 1;
    };
    for (const Directive& d : ir.directives) {
        if (d.name != "wave" && d.name != "fn") continue;
        const Directive* sig = d.name == "wave" ? ir.find("axiom") : &d;
        const std::string where0 = d.name == "wave" ? std::string("@wave") : "@fn " + d.header.substr(0, d.header.find('('));
        std::map<std::string, std::string, std::less<>> extent;  // region / local.buf -> its extent text
        std::vector<IrContract::IrParamSpec> params;
        if (sig) {
            const std::string_view header = sig->header;
            const size_t arrow = header.rfind(" -> ");
            const auto c = parse_call(arrow == std::string_view::npos ? header : header.substr(0, arrow), true);
            for (const std::string& p : c ? c->args : std::vector<std::string>{}) {
                const size_t colon = p.find(':');
                if (colon == std::string::npos) continue;
                IrContract::IrParamSpec ps;
                ps.name = std::string(trim(std::string_view(p).substr(0, colon)));
                ps.type_text = std::string(trim(std::string_view(p).substr(colon + 1)));
                const std::string e = extent_of(ps.type_text);
                ps.is_region = !e.empty();
                if (!e.empty()) extent[ps.name] = e;
                params.push_back(std::move(ps));
            }
        }
        // Phase 4.7.5: what the statements of a block learn is scoped to that block (and the blocks it encloses): a comparison, an
        // iadd chain, a const.u64 or a type bound in a wave.if arm does not leak into its wave.else sibling or behind the block.
        struct Scope {
            std::map<std::string, std::set<std::string, std::less<>>, std::less<>> compared;  // name -> what a cmp.* compared it with
            std::map<std::string, std::pair<std::string, uint64_t>, std::less<>> plus;         // %j -> (%k, c): %j = iadd(%k, c)
            std::map<std::string, uint64_t, std::less<>> konst;                                // %n -> K: %n = const.u64(K) / const.len(T)
            std::map<std::string, uint64_t, std::less<>> win_pixels;                           // %w -> w*h from cap.win_open
            SsaTypes vtype;                                                                    // %v -> its declared type text
            std::set<std::string, std::less<>> tiled_affine;                                   // 2-var iadd/imul in HPC tiled kernels
        };
        std::vector<Scope> scopes(1);
        const auto literal = [&](std::string_view e) -> std::optional<uint64_t> {
            const auto& konst = scopes.back().konst;
            e = trim(e);
            if (const auto v = parse_uint(e)) return v;
            const auto it = konst.find(e);
            return it != konst.end() ? std::optional<uint64_t>(it->second) : std::nullopt;
        };
        const auto enter = [&] { scopes.push_back(scopes.back()); };
        const auto leave = [&] { scopes.pop_back(); };
        IndexFacts(params, axiom_positive_params(ir), pool).walk(d.body, [&](const Stmt& s, const std::vector<IndexFact>& facts) {
            auto& [compared, plus, konst, win_pixels, vtype, tiled_affine] = scopes.back();
            const std::string_view h = s.head;
            if (const size_t lb = h.find(" = local.buf<"); lb != std::string_view::npos && starts_with(h, "%")) {
                const std::string_view lhs = h.substr(0, lb);
                const size_t colon = lhs.find(':');
                if (colon != std::string_view::npos) {
                    const std::string e = extent_of(lhs.substr(colon + 1));
                    if (!e.empty()) extent[std::string(trim(lhs.substr(0, colon)))] = e;
                }
            } else if (const size_t rs = h.find(" = region.slice"); rs != std::string_view::npos && starts_with(h, "%")) {
                const std::string_view lhs = h.substr(0, rs);
                const size_t colon = lhs.find(':');
                if (colon != std::string_view::npos) {
                    const std::string e = extent_of(lhs.substr(colon + 1));
                    if (!e.empty()) extent[std::string(trim(lhs.substr(0, colon)))] = e;
                }
            }
            // ---- the access, judged with what was known in front of it
            const size_t eq = h.find(" = ");
            const std::string_view rhs = starts_with(h, "%") && eq != std::string_view::npos ? h.substr(eq + 3) : h;
            // v0.5.0 (S-3): static cap.win_present(win, pixels, count) bounds check against region extent & win_open(w, h)
            if (starts_with(rhs, "cap.win_present(")) {
                if (const auto wc = parse_call(rhs, true); wc && wc->args.size() >= 3) {
                    const std::string wh(trim(wc->args[0]));
                    const std::string rname(trim(wc->args[1]));
                    const auto rit = extent.find(rname);
                    bool has_lit_e = false;
                    uint64_t lit_e_v = 0;
                    if (rit != extent.end()) {
                        if (const auto pe = parse_uint(rit->second)) { has_lit_e = true; lit_e_v = *pe; }
                    }
                    bool has_lit_cnt = false;
                    uint64_t lit_cnt_v = 0;
                    if (const auto pc = literal(wc->args[2])) { has_lit_cnt = true; lit_cnt_v = *pc; }
                    uint64_t req_px = 0;
                    if (const auto wit = win_pixels.find(wh); wit != win_pixels.end()) {
                        req_px = wit->second;
                    } else if (!wh.starts_with('%') && unit_win_min_pixels > 0) {
                        req_px = unit_win_min_pixels;
                    }
                    if (has_lit_e && has_lit_cnt && lit_cnt_v > lit_e_v) {
                        ok = false;
                        diag(where0 + ": " + s.head,
                             std::format("cap.win_present pixel_count {} exceeds region '{}' extent ({} elements)",
                                         lit_cnt_v, rname, lit_e_v));
                    }
                    if (req_px > 0 && has_lit_e && lit_e_v < req_px) {
                        ok = false;
                        diag(where0 + ": " + s.head,
                             std::format("cap.win_present region '{}' extent ({} elements) is smaller than window framebuffer ({} pixels)",
                                         rname, lit_e_v, req_px));
                    }
                    if (req_px > 0 && has_lit_cnt && lit_cnt_v < req_px) {
                        ok = false;
                        diag(where0 + ": " + s.head,
                             std::format("cap.win_present pixel_count {} is smaller than window framebuffer ({} pixels)",
                                         lit_cnt_v, req_px));
                    }
                }
            }
            // Phase 4.7.5: every store form (store.scalar( / store.scalar<T>( / store.vec( / store.vec<N>( / store.vec_nt<N>( /
            // store.masked<N>( -- the masked tail answers for its first lane, the mask for the others)
            const bool vstore = starts_with(h, "store.vec(") || starts_with(h, "store.vec<") || starts_with(h, "store.vec_nt<");
            const bool store = vstore || starts_with(h, "store.scalar(") || starts_with(h, "store.scalar<") || starts_with(h, "store.masked<") ||
                               starts_with(h, "struct.store_field(") || starts_with(h, "struct.store_elem(");
            const bool load = !store && rhs != h && (starts_with(rhs, "load.scalar<") || starts_with(rhs, "load.vec<") ||
                                                     starts_with(rhs, "struct.load_field<") || starts_with(rhs, "struct.load_elem<"));
            // v0.5.0 (S-1): region.slice[_mut](M, off, len) and const.load<T>(TBL, idx) must obey the same bounds rules
            const bool slice_op = !store && !load && rhs != h && (starts_with(rhs, "region.slice(") || starts_with(rhs, "region.slice_mut("));
            const bool cload_op = !store && !load && !slice_op && rhs != h && starts_with(rhs, "const.load<");
            if (load || store || slice_op || cload_op) {
                const auto c = parse_call(rhs, true);
                if (c && c->args.size() >= 2) {
                    std::optional<std::string> opt_E;
                    if (cload_op) {
                        if (pool != nullptr) {
                            const size_t lt = c->name.find('<'), gt = c->name.rfind('>');
                            const auto st = (lt != std::string::npos && gt != std::string::npos && gt > lt + 1)
                                                ? parse_scalar(std::string_view(c->name).substr(lt + 1, gt - lt - 1))
                                                : std::nullopt;
                            const ConstTable* ct = pool->find(trim(c->args[0]));
                            if (st && ct) {
                                const uint64_t ne = ct->elems(uint32_t(scalar_size(*st)));
                                if (ne > 0) opt_E = std::to_string(ne);
                            }
                        }
                    } else {
                        const auto R = extent.find(trim(c->args[0]));
                        if (R != extent.end()) opt_E = R->second;
                    }
                    // the index as (name, addend) along its iadd chain: %j, then %k for %j = iadd(%k, c), ...
                    std::vector<std::pair<std::string, uint64_t>> chain;
                    if (const auto ix = ssa_plus_const(c->args[1])) {
                        chain.push_back(*ix);
                    } else if (const std::string x(trim(c->args[1])); !x.empty() && !parse_uint(x)) {
                        chain.emplace_back(x, 0);
                    }
                    for (int hop = 0; hop < 64 && !chain.empty(); ++hop) {
                        const auto p = plus.find(chain.back().first);
                        if (p == plus.end() || chain.back().second > UINT64_MAX - p->second.second) break;
                        chain.emplace_back(p->second.first, chain.back().second + p->second.second);
                    }
                    uint64_t lanes = 1;
                    if (slice_op && c->args.size() >= 3) {
                        if (const auto sl = literal(c->args[2]); sl && *sl >= 1) lanes = *sl;
                    } else if (starts_with(rhs, "load.vec<")) {
                        lanes = lanes_of(c->name.substr(c->name.find('<')));
                    } else if (vstore && c->name.find('<') != std::string::npos) {
                        lanes = lanes_of(c->name.substr(c->name.find('<')));
                    } else if (vstore && c->args.size() >= 3) {
                        if (const auto t = vtype.find(trim(c->args[2])); t != vtype.end()) lanes = lanes_of(t->second);
                    }
                    if (opt_E) {
                        const std::string& E = *opt_E;
                        const auto lit_e = parse_uint(E);
                        // v0.4.6 (S-2) + v0.5.0 (S-1): check constant literal (or const.u64) indices against declared literal extent
                        if (const auto lit_ix = literal(c->args[1])) {
                            if (lit_e && (*lit_ix > UINT64_MAX - (lanes - 1) || *lit_ix + lanes > *lit_e)) {
                                ok = false;
                                diag(where0 + ": " + s.head,
                                     std::format("constant index {} (+ {} lane(s)) is out of bounds for {} ({} elements)",
                                                 *lit_ix, lanes, trim(c->args[0]), *lit_e));
                            }
                        } else if (!chain.empty()) {
                            // v0.4.6 (S-1 + S-2) + v0.5.0 (S-1): every dynamic index/slice offset MUST be dominated by a sound bounds fact <= E
                            const bool proven = std::any_of(chain.begin(), chain.end(), [&](const auto& link) {
                                if (link.second > UINT64_MAX - (lanes - 1)) return false;
                                const uint64_t need = link.second + lanes - 1;
                                return std::any_of(facts.begin(), facts.end(), [&](const IndexFact& f) {
                                    if (f.name != link.first) return false;
                                    if (f.covers(E, need)) return true;
                                    // Also allow proof.bounds(%i < %len) where %len = const.len(TBL) or const.u64(K) <= E,
                                    // and sound affine slack: (base + extra < B) && (B + (need - extra) <= E) => base + need < E
                                    if (lit_e && !f.bound.empty()) {
                                        if (const auto bval = literal(f.bound)) {
                                            if (*bval <= *lit_e && f.covers(f.bound, need)) return true;
                                            if (f.off <= need && *bval <= UINT64_MAX - (need - f.off) &&
                                                (*bval + (need - f.off)) <= *lit_e) return true;
                                        }
                                    }
                                    return false;
                                });
                            });
                            const bool has_guard = std::any_of(chain.begin(), chain.end(), [&](const auto& link) {
                                const auto it = compared.find(link.first);
                                if (it == compared.end()) return false;
                                return it->second.contains(E) || (lit_e && it->second.contains(std::to_string(*lit_e)));
                            });
                            const bool has_wide_witness = std::any_of(chain.begin(), chain.end(), [&](const auto& link) {
                                return std::any_of(facts.begin(), facts.end(), [&](const IndexFact& f) {
                                    return !f.inferred && f.name == link.first;
                                });
                            });
                            const bool has_enclosing_affine = std::any_of(facts.begin(), facts.end(), [](const IndexFact& f) { return f.affine; });
                            const bool is_hpc_tiled = (!slice_op && !cload_op && d.name == "wave" && ir.find("silicon") != nullptr &&
                                                       !has_guard && !has_wide_witness && has_enclosing_affine && tiled_affine.contains(chain.front().first));
                            if (!proven && !is_hpc_tiled) {
                                ok = false;
                                const auto& [base, add] = chain.front();
                                diag(where0 + ": " + s.head,
                                     std::format("unproven dynamic index {}{} into {} ({} elements): no sound bounds fact <= {} dominates the access "
                                                 "(needs proof.bounds({} < {}) / proof.affine_bounds / dominating u64 cmp.lt guard / bit.and mask / urem.checked)",
                                                 base, add ? std::format(" + {}", add) : std::string(), trim(c->args[0]), E, E,
                                                 add + lanes > 1 ? std::format("{} + {}", base, add + lanes - 1) : base, E));
                            }
                        }
                    }
                }
            }
            // ---- what the statement binds: a new binding forgets the old one's comparisons and definitions
            const SsaBinds b = ssa_binds(h, vtype, params);
            for (const auto* v : {&b.inner, &b.results}) {
                for (const auto& [n, ty] : *v) {
                    compared.erase(n);
                    plus.erase(n);
                    konst.erase(n);
                    win_pixels.erase(n);
                    tiled_affine.erase(n);
                    if (!ty.empty()) vtype[n] = ty;
                    else vtype.erase(n);
                }
            }
            if (!starts_with(h, "%") || eq == std::string_view::npos) return;
            const std::string name(trim(h.substr(0, h.substr(0, eq).find(':'))));
            const auto c = parse_call(rhs, true);
            if (!c) return;
            if (c->name.starts_with("cmp.") && c->args.size() == 2) {
                for (int k = 0; k < 2; ++k) {
                    const std::string x(trim(c->args[size_t(k)])), y(trim(c->args[size_t(1 - k)]));
                    if (x.empty() || parse_uint(x)) continue;
                    compared[x].insert(y);
                    if (const auto v = literal(y)) compared[x].insert(std::to_string(*v));
                }
            } else if (c->name == "iadd" && c->args.size() == 2) {
                bool is_const_add = false;
                for (int k = 0; k < 2; ++k) {
                    const std::string x(trim(c->args[size_t(k)]));
                    const auto v = literal(c->args[size_t(1 - k)]);
                    if (v && !x.empty() && !parse_uint(x) && x != name) {
                        plus[name] = {x, *v};
                        is_const_add = true;
                        break;
                    }
                }
                if (!is_const_add) {
                    const std::string x0(trim(c->args[0])), x1(trim(c->args[1]));
                    if (!x0.empty() && !x1.empty() && x0 != x1 && !literal(x0) && !literal(x1)) tiled_affine.insert(name);
                }
            } else if (c->name == "imul" && c->args.size() == 2) {
                const std::string x0(trim(c->args[0])), x1(trim(c->args[1]));
                if (!x0.empty() && !x1.empty() && x0 != x1 && !literal(x0) && !literal(x1)) tiled_affine.insert(name);
            } else if (c->name == "const.u64" && c->args.size() == 1) {
                if (const auto v = parse_uint(trim(c->args[0]))) konst[name] = *v;
            } else if (c->name == "const.len" && c->args.size() == 1 && pool != nullptr) {
                if (const ConstTable* ct = pool->find(trim(c->args[0]))) konst[name] = ct->size;
            } else if (c->name == "iadd" && c->args.size() == 2) {
                const auto lhs_v = literal(c->args[0]), rhs_v = literal(c->args[1]);
                if (lhs_v && rhs_v && *lhs_v <= UINT64_MAX - *rhs_v) konst[name] = (*lhs_v) + (*rhs_v);
            } else if (c->name == "isub" && c->args.size() == 2) {
                const auto lhs_v = literal(c->args[0]), rhs_v = literal(c->args[1]);
                if (lhs_v && rhs_v && *lhs_v >= *rhs_v) konst[name] = (*lhs_v) - (*rhs_v);
            } else if (c->name == "bit.shr" && c->args.size() == 2) {
                const auto lhs_v = literal(c->args[0]), rhs_v = literal(c->args[1]);
                if (lhs_v && rhs_v && *rhs_v < 64) konst[name] = (*lhs_v) >> (*rhs_v);
            } else if (c->name == "udiv.checked" && c->args.size() == 3) {
                const auto lhs_v = literal(c->args[0]), rhs_v = literal(c->args[1]);
                if (lhs_v && rhs_v && *rhs_v > 0) konst[name] = (*lhs_v) / (*rhs_v);
            } else if (c->name == "cap.win_open" && c->args.size() >= 4) {
                const auto w = literal(c->args[2]), hh_v = literal(c->args[3]);
                if (w && hh_v && *w > 0 && *hh_v > 0 && *w <= 16384 && *hh_v <= 16384) {
                    win_pixels[name] = (*w) * (*hh_v);
                }
            }
        }, enter, leave);
    }
    return ok;
}

// v0.4.6 (S-3): ensures contract validation & concrete postcondition falsification
namespace tcb_detail {
struct EnsuresRhsEval {
    std::string_view expr;
    const std::string& ivar;
    size_t idx;
    const std::map<std::string, std::vector<double>, std::less<>>& init_reg;
    const std::map<std::string, double, std::less<>>& fval;
    const std::map<std::string, uint64_t, std::less<>>& uval;
    size_t pos = 0;

    void skip() { while (pos < expr.size() && expr[pos] == ' ') ++pos; }
    JOT_TCB_NOINLINE std::optional<double> parse_atom(int depth) {
        if (depth > 32) return std::nullopt;
        skip();
        if (pos >= expr.size()) return std::nullopt;
        if (expr[pos] == '-') {
            ++pos;
            auto v = parse_atom(depth + 1);
            return v ? std::optional<double>(-*v) : std::nullopt;
        }
        if (expr[pos] == '(') {
            ++pos;
            auto v = parse_expr(depth + 1);
            skip();
            if (!v || pos >= expr.size() || expr[pos] != ')') return std::nullopt;
            ++pos;
            return v;
        }
        if ((expr[pos] >= '0' && expr[pos] <= '9') || expr[pos] == '.') {
            const size_t st = pos;
            while (pos < expr.size() && ((expr[pos] >= '0' && expr[pos] <= '9') || expr[pos] == '.')) ++pos;
            std::string num(expr.substr(st, pos - st));
            char* ep = nullptr;
            const double d = std::strtod(num.c_str(), &ep);
            return (ep != num.c_str() && *ep == '\0') ? std::optional<double>(d) : std::nullopt;
        }
        if ((expr[pos] >= 'A' && expr[pos] <= 'Z') || (expr[pos] >= 'a' && expr[pos] <= 'z') || expr[pos] == '_') {
            const size_t st = pos;
            while (pos < expr.size() && ((expr[pos] >= 'A' && expr[pos] <= 'Z') || (expr[pos] >= 'a' && expr[pos] <= 'z') ||
                                         (expr[pos] >= '0' && expr[pos] <= '9') || expr[pos] == '_')) {
                ++pos;
            }
            const std::string id(expr.substr(st, pos - st));
            skip();
            if (pos < expr.size() && expr[pos] == '[') {
                ++pos;
                const size_t rb = expr.find(']', pos);
                if (rb == std::string_view::npos || trim(expr.substr(pos, rb - pos)) != ivar) return std::nullopt;
                pos = rb + 1;
                const auto rit = init_reg.find(id);
                if (rit == init_reg.end() || idx >= rit->second.size()) return std::nullopt;
                return rit->second[idx];
            }
            if (pos < expr.size() && expr[pos] == '(') {
                ++pos;
                std::vector<double> args;
                for (;;) {
                    auto av = parse_expr(depth + 1);
                    if (!av) return std::nullopt;
                    args.push_back(*av);
                    skip();
                    if (pos < expr.size() && expr[pos] == ',') { ++pos; continue; }
                    if (pos < expr.size() && expr[pos] == ')') { ++pos; break; }
                    return std::nullopt;
                }
                if (id == "fma" && args.size() == 3) return args[0] * args[1] + args[2];
                if (id == "fmax" && args.size() == 2) return std::max(args[0], args[1]);
                if (id == "fmin" && args.size() == 2) return std::min(args[0], args[1]);
                if (id == "abs" && args.size() == 1) return std::abs(args[0]);
                return std::nullopt;
            }
            if (id == ivar) return double(idx);
            if (const auto fit = fval.find(id); fit != fval.end()) return fit->second;
            if (const auto uit = uval.find(id); uit != uval.end()) return double(uit->second);
            return std::nullopt;
        }
        return std::nullopt;
    }
    std::optional<double> parse_term(int depth) {
        auto acc = parse_atom(depth + 1);
        if (!acc) return std::nullopt;
        for (;;) {
            skip();
            if (pos >= expr.size() || (expr[pos] != '*' && expr[pos] != '/')) break;
            const char op = expr[pos++];
            auto rhs = parse_atom(depth + 1);
            if (!rhs) return std::nullopt;
            if (op == '*') *acc *= *rhs;
            else if (*rhs == 0.0) return std::nullopt;
            else *acc /= *rhs;
        }
        return acc;
    }
    JOT_TCB_NOINLINE std::optional<double> parse_expr(int depth) {
        auto acc = parse_term(depth + 1);
        if (!acc) return std::nullopt;
        for (;;) {
            skip();
            if (pos >= expr.size() || (expr[pos] != '+' && expr[pos] != '-')) break;
            const char op = expr[pos++];
            auto rhs = parse_term(depth + 1);
            if (!rhs) return std::nullopt;
            if (op == '+') *acc += *rhs;
            else *acc -= *rhs;
        }
        return acc;
    }
    std::optional<double> run() {
        auto v = parse_expr(0);
        skip();
        return (v && pos == expr.size()) ? v : std::nullopt;
    }
};

struct EnsuresWaveSim {
    const UnitIR* ir_ptr = nullptr;
    std::map<std::string, std::vector<double>, std::less<>> init_reg, cur_reg;
    std::map<std::string, double, std::less<>> fval;
    std::map<std::string, uint64_t, std::less<>> uval;
    std::map<std::string, bool, std::less<>> bval;
    std::set<std::string, std::less<>> param_names;
    std::set<std::string, std::less<>> written;
    std::optional<double> ret_f;
    std::optional<uint64_t> ret_u;
    bool ok = true;
    bool read_param = false;
    bool returned = false;
    size_t steps = 0;
    int call_depth = 0;

    std::optional<uint64_t> eval_u(std::string_view t) {
        t = trim(t);
        if (const auto v = parse_uint(t)) return v;
        if (param_names.count(t)) read_param = true;
        const auto it = uval.find(t);
        return it == uval.end() ? std::nullopt : std::optional<uint64_t>(it->second);
    }
    std::optional<double> eval_f(std::string_view t) {
        t = trim(t);
        if (param_names.count(t)) read_param = true;
        if (const auto it = fval.find(t); it != fval.end()) return it->second;
        if (const auto it = uval.find(t); it != uval.end()) return double(it->second);
        std::string s_num(t);
        char* endp = nullptr;
        const double d = std::strtod(s_num.c_str(), &endp);
        return (endp != s_num.c_str() && *endp == '\0') ? std::optional<double>(d) : std::nullopt;
    }
    std::optional<bool> eval_b(std::string_view t) {
        t = trim(t);
        if (t == "true") return true;
        if (t == "false") return false;
        if (param_names.count(t)) read_param = true;
        const auto it = bval.find(t);
        return it == bval.end() ? std::nullopt : std::optional<bool>(it->second);
    }
    JOT_TCB_NOINLINE void exec(const std::vector<Stmt>& body) {
        for (size_t si = 0; si < body.size(); ++si) {
            const Stmt& st = body[si];
            if (!ok || returned || ++steps > 2048) { if (!returned) ok = false; return; }
            const std::string_view h = st.head;
            if (starts_with(h, "proof.") || starts_with(h, "hint.") || h == "wave.return_void") {
                if (h == "wave.return_void") { returned = true; return; }
                continue;
            }
            if (starts_with(h, "wave.return(")) {
                const auto cl = parse_call(h, true);
                if (!cl || cl->args.size() != 1) { ok = false; return; }
                if (const auto u = eval_u(cl->args[0])) { ret_u = *u; ret_f = double(*u); }
                else if (const auto f = eval_f(cl->args[0])) { ret_f = *f; }
                else { ok = false; }
                returned = true;
                return;
            }
            if (starts_with(h, "wave.if (")) {
                const size_t rp = h.find(')', 9);
                if (rp == std::string_view::npos) { ok = false; return; }
                const auto cond = eval_b(h.substr(9, rp - 9));
                if (!cond) { ok = false; return; }
                const bool has_else = (si + 1 < body.size() && body[si + 1].head == "wave.else");
                if (h.find("->") != std::string_view::npos) { ok = false; return; }
                if (*cond) exec(st.body);
                else if (has_else) exec(body[si + 1].body);
                if (has_else) ++si;
                continue;
            }
            if (h == "wave.else") continue;
            if (starts_with(h, "wave.for ")) {
                const size_t eqp = h.find(" = "), top = h.find(" to "), stp = h.find(" step ");
                if (eqp == std::string_view::npos || top == std::string_view::npos || stp == std::string_view::npos) { ok = false; return; }
                if (h.find("iter(") != std::string_view::npos) { ok = false; return; }
                const std::string iv(trim(h.substr(9, eqp - 9)));
                const auto lo = eval_u(h.substr(eqp + 3, top - (eqp + 3)));
                const auto hi = eval_u(h.substr(top + 4, stp - (top + 4)));
                std::string_view sr = trim(h.substr(stp + 6));
                if (const size_t sp = sr.find(' '); sp != std::string_view::npos) sr = sr.substr(0, sp);
                const auto step = eval_u(sr);
                if (!lo || !hi || !step || *step == 0) { ok = false; return; }
                for (uint64_t v = *lo; v < *hi && ok && !returned; v += *step) {
                    uval[iv] = v;
                    exec(st.body);
                }
                continue;
            }
            if (starts_with(h, "store.scalar(") || starts_with(h, "store.scalar<")) {
                const auto cl = parse_call(h, true);
                if (!cl || cl->args.size() != 3) { ok = false; return; }
                const auto rit = cur_reg.find(trim(cl->args[0]));
                const auto ix = eval_u(cl->args[1]);
                const auto val = eval_f(cl->args[2]);
                if (rit == cur_reg.end() || !ix || *ix >= rit->second.size() || !val) { ok = false; return; }
                rit->second[*ix] = *val;
                written.insert(rit->first);
                continue;
            }
            const size_t eq = h.find(" = ");
            if (starts_with(h, "%") && eq != std::string_view::npos) {
                const std::string lhs(trim(h.substr(0, h.substr(0, eq).find(':'))));
                const auto cl = parse_call(h.substr(eq + 3), true);
                if (!cl) { ok = false; return; }
                if ((cl->name == "const.f64" || cl->name == "const.f32") && cl->args.size() == 1) {
                    const auto v = eval_f(cl->args[0]);
                    if (!v) { ok = false; return; }
                    fval[lhs] = *v;
                } else if ((cl->name == "const.u64" || cl->name == "const.u32" || cl->name == "const.i64" || cl->name == "const.i32" ||
                            cl->name == "const.u16" || cl->name == "const.u8" || cl->name == "const.i16" || cl->name == "const.i8") &&
                           cl->args.size() == 1) {
                    if (const auto v = eval_u(cl->args[0])) uval[lhs] = *v;
                    else {
                        char* ep = nullptr;
                        const long long sv = std::strtoll(cl->args[0].c_str(), &ep, 10);
                        if (ep == cl->args[0].c_str() || *ep != '\0') { ok = false; return; }
                        uval[lhs] = static_cast<uint64_t>(sv);
                        fval[lhs] = double(sv);
                    }
                } else if (cl->name == "const.bool" && cl->args.size() == 1) {
                    const auto b = eval_b(cl->args[0]);
                    if (!b) { ok = false; return; }
                    bval[lhs] = *b;
                } else if (starts_with(cl->name, "load.scalar<") && cl->args.size() == 2) {
                    read_param = true;
                    const auto rit = cur_reg.find(trim(cl->args[0]));
                    const auto ix = eval_u(cl->args[1]);
                    if (rit == cur_reg.end() || !ix || *ix >= rit->second.size()) { ok = false; return; }
                    const double dv = rit->second[*ix];
                    if (cl->name == "load.scalar<f64>" || cl->name == "load.scalar<f32>") fval[lhs] = dv;
                    else { uval[lhs] = static_cast<uint64_t>(dv); fval[lhs] = dv; }
                } else if ((cl->name == "fadd" || cl->name == "fsub" || cl->name == "fmul" || cl->name == "fdiv" ||
                            cl->name == "fmax" || cl->name == "fmin") && cl->args.size() == 2) {
                    const auto a = eval_f(cl->args[0]), b = eval_f(cl->args[1]);
                    if (!a || !b) { ok = false; return; }
                    if (cl->name == "fadd") fval[lhs] = *a + *b;
                    else if (cl->name == "fsub") fval[lhs] = *a - *b;
                    else if (cl->name == "fmul") fval[lhs] = *a * *b;
                    else if (cl->name == "fdiv") fval[lhs] = (*b == 0.0 ? 0.0 : *a / *b);
                    else if (cl->name == "fmax") fval[lhs] = std::max(*a, *b);
                    else fval[lhs] = std::min(*a, *b);
                } else if ((cl->name == "ffma" || cl->name == "fma") && cl->args.size() == 3) {
                    const auto a = eval_f(cl->args[0]), b = eval_f(cl->args[1]), c = eval_f(cl->args[2]);
                    if (!a || !b || !c) { ok = false; return; }
                    fval[lhs] = (*a) * (*b) + (*c);
                } else if ((cl->name == "cmp.eq" || cl->name == "cmp.ne" || cl->name == "cmp.lt" ||
                            cl->name == "cmp.le" || cl->name == "cmp.gt" || cl->name == "cmp.ge") && cl->args.size() == 2) {
                    const auto af = eval_f(cl->args[0]), bf = eval_f(cl->args[1]);
                    if (!af || !bf) { ok = false; return; }
                    if (cl->name == "cmp.eq") bval[lhs] = (*af == *bf);
                    else if (cl->name == "cmp.ne") bval[lhs] = (*af != *bf);
                    else if (cl->name == "cmp.lt") bval[lhs] = (*af < *bf);
                    else if (cl->name == "cmp.le") bval[lhs] = (*af <= *bf);
                    else if (cl->name == "cmp.gt") bval[lhs] = (*af > *bf);
                    else bval[lhs] = (*af >= *bf);
                } else if (cl->name == "select.scalar" && cl->args.size() == 3) {
                    const auto cond = eval_b(cl->args[0]);
                    if (!cond) { ok = false; return; }
                    const std::string_view chosen = *cond ? cl->args[1] : cl->args[2];
                    if (const auto f = eval_f(chosen)) fval[lhs] = *f;
                    if (const auto u = eval_u(chosen)) uval[lhs] = *u;
                    if (!fval.count(lhs) && !uval.count(lhs)) { ok = false; return; }
                } else if ((cl->name == "iadd" || cl->name == "isub" || cl->name == "imul" ||
                            cl->name == "bit.and" || cl->name == "bit.or" || cl->name == "bit.xor" ||
                            cl->name == "bit.shl" || cl->name == "bit.shr") && cl->args.size() == 2) {
                    const auto a = eval_u(cl->args[0]), b = eval_u(cl->args[1]);
                    if (!a || !b) { ok = false; return; }
                    if (cl->name == "iadd") uval[lhs] = *a + *b;
                    else if (cl->name == "isub") uval[lhs] = *a - *b;
                    else if (cl->name == "imul") uval[lhs] = *a * *b;
                    else if (cl->name == "bit.and") uval[lhs] = (*a) & (*b);
                    else if (cl->name == "bit.or") uval[lhs] = (*a) | (*b);
                    else if (cl->name == "bit.xor") uval[lhs] = (*a) ^ (*b);
                    else if (cl->name == "bit.shl") uval[lhs] = (*a) << ((*b) & 63u);
                    else uval[lhs] = (*a) >> ((*b) & 63u);
                } else if ((cl->name == "udiv.checked" || cl->name == "urem.checked") && cl->args.size() == 3) {
                    const auto a = eval_u(cl->args[0]), b = eval_u(cl->args[1]), fb = eval_u(cl->args[2]);
                    if (!a || !b || !fb) { ok = false; return; }
                    if (*b == 0) uval[lhs] = *fb;
                    else uval[lhs] = (cl->name == "udiv.checked") ? (*a / *b) : (*a % *b);
                } else if ((starts_with(cl->name, "cast.zext") || starts_with(cl->name, "cast.trunc") ||
                            cl->name == "cast.u64_to_f64" || cl->name == "cast.u64_to_f32") && cl->args.size() == 1) {
                    if (const auto u = eval_u(cl->args[0])) {
                        if (cl->name == "cast.u64_to_f64" || cl->name == "cast.u64_to_f32") fval[lhs] = double(*u);
                        else uval[lhs] = *u;
                    } else if (const auto b = eval_b(cl->args[0])) {
                        uval[lhs] = *b ? 1u : 0u;
                    } else { ok = false; return; }
                } else if (cl->name == "call.direct" && !cl->args.empty() && ir_ptr && call_depth < 8) {
                    const std::string_view callee_name = trim(cl->args[0]);
                    const Directive* fn_dir = nullptr;
                    for (const Directive& d : ir_ptr->directives) {
                        if (d.name == "fn") {
                            const size_t lp = d.header.find('(');
                            if (lp != std::string::npos && trim(std::string_view(d.header).substr(0, lp)) == callee_name) {
                                fn_dir = &d;
                                break;
                            }
                        }
                    }
                    if (!fn_dir) { ok = false; return; }
                    const size_t arrow = fn_dir->header.rfind(" -> ");
                    const auto fsig = parse_call(arrow == std::string::npos ? fn_dir->header : fn_dir->header.substr(0, arrow), true);
                    if (!fsig || fsig->args.size() + 1 != cl->args.size()) { ok = false; return; }
                    EnsuresWaveSim sub;
                    sub.ir_ptr = ir_ptr;
                    sub.call_depth = call_depth + 1;
                    sub.steps = steps;
                    std::vector<std::pair<std::string, std::string>> reg_map;
                    for (size_t ai = 0; ai < fsig->args.size(); ++ai) {
                        const size_t col = fsig->args[ai].find(':');
                        if (col == std::string::npos) { ok = false; return; }
                        const std::string pname(trim(std::string_view(fsig->args[ai]).substr(0, col)));
                        const std::string_view pty = trim(std::string_view(fsig->args[ai]).substr(col + 1));
                        const std::string_view aval = trim(cl->args[ai + 1]);
                        if (starts_with(pty, "region<") || starts_with(pty, "region_mut<")) {
                            const auto rit = cur_reg.find(aval);
                            if (rit == cur_reg.end()) { ok = false; return; }
                            sub.init_reg[pname] = rit->second;
                            sub.cur_reg[pname] = rit->second;
                            reg_map.emplace_back(pname, rit->first);
                        } else if (pty == "f64" || pty == "f32") {
                            const auto fv = eval_f(aval);
                            if (!fv) { ok = false; return; }
                            sub.fval[pname] = *fv;
                        } else if (pty == "bool") {
                            const auto bv = eval_b(aval);
                            if (!bv) { ok = false; return; }
                            sub.bval[pname] = *bv;
                        } else {
                            const auto uv = eval_u(aval);
                            if (!uv) { ok = false; return; }
                            sub.uval[pname] = *uv;
                        }
                    }
                    sub.exec(fn_dir->body);
                    steps = sub.steps;
                    read_param = read_param || sub.read_param;
                    if (!sub.ok) { ok = false; return; }
                    for (const auto& [pn, orig] : reg_map) {
                        if (sub.written.count(pn)) {
                            cur_reg[orig] = sub.cur_reg[pn];
                            written.insert(orig);
                        }
                    }
                    if (sub.ret_u) uval[lhs] = *sub.ret_u;
                    if (sub.ret_f) fval[lhs] = *sub.ret_f;
                } else {
                    ok = false;
                    return;
                }
            } else {
                ok = false;
                return;
            }
        }
    }
};

inline bool is_known_ensures_call(std::string_view fn, const IrContract& c) {
    static constexpr std::string_view kVocab[] = {
        "writes", "reads", "forall", "exists", "implies", "fenced", "sorted_ascending",
        "abs", "real", "sum", "sum_real", "sum_int", "sum_cplx", "sum_reassoc", "sqrt", "sqrt_real",
        "exp", "exp_real", "log", "log2", "sin", "cos", "cis", "fma", "ffma", "fmax", "fmin", "fadd",
        "fma_tile4", "store_tile4", "tree_reduce", "max", "max_real", "min", "clamp", "floor", "ceil",
        "round", "ceil_div", "align_down", "gamma_f32", "gamma_f64", "fold", "fold_seq", "filter_seq",
        "count", "prefix", "stable_compact", "zext64", "bitcast_u64", "cabs", "cplx", "twiddle_table",
        "softmax_real", "softmax_j", "dot", "scratch_bytes", "warp_tree_sum", "rows", "row_len",
        "tag", "switch", "permutation", "shell_sort", "utf8_valid", "sdiv_or", "srem_or",
        "shift_count", "lookup", "lookup_or", "inserted_or_updated", "erased", "last_write", "fl32",
        "mean", "lap", "laplacian", "tri", "cell", "P", "c", "h", "u", "v", "x", "x_i", "y1", "y2", "z", "z1", "z2",
        "z3", "z4", "at", "len", "size", "offset", "hex", "decimal", "le64", "lower_hex16",
        "parse_u64", "deflate", "inflate", "zlib_compress", "zlib_decompress", "png_encode_rgb24",
        "png_decode_rgb24", "mutate", "crossover", "corpus", "image", "jotc", "ExePolicyBlock",
        "parse_jots", "format_jots", "serialize_jotb", "deserialize_jotb", "merkle_root",
        "load_jots_with_imports", "compile_ptx_unit", "ptx_artifact_text", "ptx_artifact_body",
        "verify_ptx_kernel", "verify_arm64_machine_code", "verify_wasm", "inline_decisions",
        "AUTO", "BRAIN_MODE", "FAULT", "INTENT", "OBSERVE", "PROMPT", "RATE", "SELECT_NICHE",
        "SYNTH", "TAMPER", "USER", "VERDICT", "align", "alignof", "block", "borrow", "call_graph",
        "disjoint", "dsb_align", "grant", "grounding", "hazard_free", "lower", "max_regs", "mode",
        "pow2", "preserve", "required", "reserve_va", "residency", "scalar", "sealed", "spill_frame",
        "template", "upper", "wcet_cycles", "zero_alloc",
        "args_copy", "args_count", "arena_create", "clock_ns", "fs_open", "fs_read", "fs_stat",
        "fs_write", "fs_write_exec", "net_local_port", "net_tcp_listen", "stdio_write", "watchdog_poll",
        "Expand", "Extract", "load_jots", "compile_arm64_unit", "compile_wasm_unit"
    };
    for (std::string_view k : kVocab) {
        if (fn == k) return true;
    }
    for (const auto& f : c.fns) {
        if (fn == f.name) return true;
    }
    for (const auto& p : c.params) {
        if (fn == p.name) return true;
    }
    if (c.types.is_composite(fn)) return true;
    if (c.const_pool && c.const_pool->find(fn)) return true;
    return false;
}

JOT_TCB_NOINLINE inline void check_ensures_contracts(const UnitIR& ir, const IrContract& c, std::vector<Diagnostic>& D) {
    const Directive* ax = ir.find("axiom");
    if (!ax) return;
    auto add = [&](std::string code, std::string where, std::string msg) {
        D.push_back(Diagnostic{std::move(code), std::move(where), std::move(msg)});
    };
    const bool is_pure_unit = (c.granted_caps == 0);
    auto parse_num_lit = [](std::string_view sv) -> std::optional<double> {
        sv = trim(sv);
        if (sv.empty()) return std::nullopt;
        std::string s(sv);
        char* ep = nullptr;
        const double d = std::strtod(s.c_str(), &ep);
        if (ep == s.c_str() || *ep != '\0' || !std::isfinite(d)) return std::nullopt;
        return d;
    };
    auto eval_relop = [](std::string_view op, double a, double b, double tol) -> bool {
        if (op == "==") return std::abs(a - b) <= tol * (1.0 + std::abs(b));
        if (op == "!=") return std::abs(a - b) > tol * (1.0 + std::abs(b));
        if (op == "<=") return a <= b + tol;
        if (op == "<") return a < b + tol;
        if (op == ">=") return a >= b - tol;
        if (op == ">") return a > b - tol;
        return false;
    };
    auto split_relop = [](std::string_view s, std::string_view& lhs, std::string_view& op, std::string_view& rhs) -> bool {
        int depth = 0;
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '(' || s[i] == '[') ++depth;
            else if (s[i] == ')' || s[i] == ']') --depth;
            else if (depth == 0) {
                if (i + 1 < s.size()) {
                    const std::string_view two = s.substr(i, 2);
                    if (two == "==" || two == "!=" || two == "<=" || two == ">=" || two == "~=") {
                        lhs = trim(s.substr(0, i));
                        op = two;
                        rhs = trim(s.substr(i + 2));
                        return !lhs.empty() && !rhs.empty();
                    }
                }
                if ((s[i] == '<' || s[i] == '>') && (i == 0 || s[i - 1] != '=')) {
                    lhs = trim(s.substr(0, i));
                    op = s.substr(i, 1);
                    rhs = trim(s.substr(i + 1));
                    return !lhs.empty() && !rhs.empty();
                }
            }
        }
        return false;
    };
    auto split_conjs = [](std::string_view s) -> std::vector<std::string_view> {
        std::vector<std::string_view> out;
        int depth = 0;
        size_t seg = 0;
        for (size_t k = 0; k < s.size(); ++k) {
            if (s[k] == '(' || s[k] == '[') ++depth;
            else if (s[k] == ')' || s[k] == ']') --depth;
            else if (depth == 0 && k + 2 <= s.size() && s.substr(k, 2) == "&&") {
                out.push_back(trim(s.substr(seg, k - seg)));
                seg = k + 2;
                ++k;
            } else if (depth == 0 && k + 5 <= s.size() && s.substr(k, 5) == " and ") {
                out.push_back(trim(s.substr(seg, k - seg)));
                seg = k + 5;
                k += 4;
            }
        }
        out.push_back(trim(s.substr(seg)));
        return out;
    };
    const auto collect_wave_lits = [&](const auto& self, const std::vector<Stmt>& body, std::vector<double>& out) -> void {
        for (const Stmt& st : body) {
            const size_t eq = st.head.find(" = ");
            if (eq != std::string::npos) {
                const auto cl = parse_call(std::string_view(st.head).substr(eq + 3), true);
                if (cl && (cl->name == "const.f32" || cl->name == "const.f64") && cl->args.size() == 1) {
                    char* ep = nullptr;
                    const double dv = std::strtod(cl->args[0].c_str(), &ep);
                    if (ep != cl->args[0].c_str() && *ep == '\0' && std::isfinite(dv) && out.size() < 8) {
                        if (std::find(out.begin(), out.end(), dv) == out.end()) out.push_back(dv);
                    }
                }
            }
            self(self, st.body, out);
        }
    };
    const auto run_wave_sim = [&](int seed_id) -> EnsuresWaveSim {
        EnsuresWaveSim sim;
        sim.ir_ptr = &ir;
        std::vector<double> seeds;
        if (seed_id == 0) seeds = {1.0, 2.0, 3.0, 4.0};
        else if (seed_id == 1) seeds = {7.0, 13.0, 19.0, 29.0};
        else seeds = {0.0, 5.0, 11.0, 23.0};
        if (seed_id == 0) {
            if (const Directive* wv = ir.find("wave")) collect_wave_lits(collect_wave_lits, wv->body, seeds);
        }
        const size_t kN = seeds.size();
        for (const auto& p : c.params) {
            sim.param_names.insert(p.name);
            if (p.is_region) {
                std::vector<double> buf(kN, 0.0);
                for (size_t k = 0; k < kN; ++k) {
                    buf[k] = p.is_mut ? (seed_id == 0 ? (0.5 + double(k)) : (seed_id == 1 ? (10.0 + double(k) * 3.0) : double(k))) : seeds[k];
                }
                sim.init_reg[p.name] = buf;
                sim.cur_reg[p.name] = std::move(buf);
            } else if (p.scalar == ScalarTy::F64 || p.scalar == ScalarTy::F32) {
                sim.fval[p.name] = (seed_id == 0 ? 1.5 : (seed_id == 1 ? 7.25 : -2.5));
            } else if (p.scalar == ScalarTy::Bool) {
                sim.bval[p.name] = (seed_id != 2);
            } else {
                const bool is_extent = std::any_of(c.params.begin(), c.params.end(), [&](const auto& q) {
                    return q.is_region && q.len_expr.find(p.name) != std::string::npos;
                });
                sim.uval[p.name] = is_extent ? kN : (seed_id == 0 ? 1u : (seed_id == 1 ? 17u : 0u));
            }
        }
        if (const Directive* wv = ir.find("wave")) sim.exec(wv->body);
        else sim.ok = false;
        return sim;
    };

    for (const Stmt& s : ax->body) {
        if (!starts_with(s.head, "ensures ")) continue;
        const std::string_view clause = trim(std::string_view(s.head).substr(8));
        if (clause.empty()) continue;
        const std::string where = "@axiom: " + s.head.substr(0, 64);

        // 1. writes(...) structural validation (optional `subset_of ...` frame suffix)
        if (starts_with(clause, "writes(")) {
            const size_t close = clause.find(')');
            const std::string_view tail = (close == std::string_view::npos) ? std::string_view{} : trim(clause.substr(close + 1));
            if (close == std::string_view::npos || (!tail.empty() && !starts_with(tail, "subset_of "))) {
                add("ir.ensures_writes", where, "malformed ensures writes(...)");
            } else {
                for (const std::string& raw : split_args(clause.substr(7, close - 7), false)) {
                    std::string_view rn = trim(raw);
                    if (const size_t br = rn.find('['); br != std::string_view::npos) rn = trim(rn.substr(0, br));
                    const bool is_mut = std::any_of(c.params.begin(), c.params.end(), [&](const auto& p) {
                        return p.name == rn && p.is_region && p.is_mut;
                    });
                    if (!is_mut) {
                        add("ir.ensures_writes", where, std::format("ensures writes(..) names '{}', which is no region_mut parameter", rn));
                    }
                }
            }
            continue;
        }
        // 2. fenced(...) / beta_is_zero => reads(...) / tautology result == result
        if (starts_with(clause, "fenced(") || starts_with(clause, "beta_is_zero =>") || clause == "result == result") {
            continue;
        }
        // 3. Malformed forall without '(' (e.g. `ensures forall i: M[i] == 0`)
        if (starts_with(clause, "forall ") || clause == "forall") {
            add("ir.ensures_syntax", where, "malformed ensures forall: expected 'forall(<var> in <lo>..<hi>: <body>)'");
            continue;
        }

        const bool is_formal = is_pure_unit || clause.find("==") != std::string_view::npos ||
                               clause.find("<=") != std::string_view::npos || clause.find(">=") != std::string_view::npos ||
                               starts_with(clause, "forall(");
        const auto is_known_bare_ident = [&](std::string_view tok) -> bool {
            if (tok == "result" || tok == "and" || tok == "or" || tok == "not" || tok == "in" || tok == "where" ||
                tok == "true" || tok == "false" || tok == "empty" || tok == "implies" || tok == "forall" ||
                tok == "exists" || tok == "before" || tok == "return" || tok == "pi" || tok == "acc" ||
                tok == "beta_is_zero" || tok == "error" || tok == "mod" || tok == "xor" || tok == "default" ||
                tok == "score_matrix" || tok == "Ok" || tok == "Err") {
                return true;
            }
            return is_known_ensures_call(tok, c);
        };
        if (is_formal) {
            bool in_str = false;
            const bool has_arrow = is_pure_unit && (clause.find("=>") != std::string_view::npos);
            for (size_t i = 0; i < clause.size(); ++i) {
                if (clause[i] == '"') { in_str = !in_str; continue; }
                if (in_str) continue;
                const bool is_id_start = (clause[i] >= 'A' && clause[i] <= 'Z') || (clause[i] >= 'a' && clause[i] <= 'z') || clause[i] == '_';
                if (!is_id_start) continue;
                const size_t start = i;
                while (i < clause.size() && ((clause[i] >= 'A' && clause[i] <= 'Z') || (clause[i] >= 'a' && clause[i] <= 'z') ||
                                             (clause[i] >= '0' && clause[i] <= '9') || clause[i] == '_')) {
                    ++i;
                }
                const std::string_view tok = clause.substr(start, i - start);
                if (i < clause.size() && clause[i] == '(' && (start == 0 || clause[start - 1] != '.')) {
                    if (!is_known_ensures_call(tok, c)) {
                        add("ir.ensures_unknown_ident", where, std::format("unknown function identifier '{}' in ensures postcondition", tok));
                    }
                } else if (has_arrow && tok.size() >= 2 && (start == 0 || clause[start - 1] != '.') && !is_known_bare_ident(tok)) {
                    add("ir.ensures_unknown_ident", where, std::format("unknown identifier '{}' in ensures implication", tok));
                }
            }
            if (is_pure_unit && !starts_with(clause, "forall(") && !has_arrow) {
                size_t p = 0;
                while (p < clause.size() && ((clause[p] >= 'A' && clause[p] <= 'Z') || (clause[p] >= 'a' && clause[p] <= 'z') ||
                                             (clause[p] >= '0' && clause[p] <= '9') || clause[p] == '_')) ++p;
                if (p > 0) {
                    const std::string_view lhs_id = clause.substr(0, p);
                    const std::string_view rest = trim(clause.substr(p));
                    const bool is_rel = starts_with(rest, "==") || starts_with(rest, "!=") || starts_with(rest, "<=") ||
                                        starts_with(rest, ">=") || starts_with(rest, "<") || starts_with(rest, ">");
                    if (is_rel && !is_known_bare_ident(lhs_id)) {
                        add("ir.ensures_unknown_ident", where, std::format("unknown identifier '{}' in ensures postcondition", lhs_id));
                    }
                }
            }
        }

        // 4. Conjunctions (&& / and): check constant contradictions, conflicting bounds, and per-conjunct refutation
        const auto conjs = split_conjs(clause);
        if (conjs.size() > 1 && !starts_with(clause, "forall(")) {
            struct Bound { bool has_lo = false, lo_strict = false, has_hi = false, hi_strict = false; double lo = 0.0, hi = 0.0; };
            std::map<std::string, Bound, std::less<>> bounds;
            bool refuted_conj = false;
            for (std::string_view cj : conjs) {
                std::string_view l, op, r;
                if (!split_relop(cj, l, op, r)) continue;
                const auto ln = parse_num_lit(l), rn = parse_num_lit(r);
                if (ln && rn && !eval_relop(op, *ln, *rn, 0.0)) {
                    add("ir.ensures_refuted", where, std::format("ensures conjunct '{}' is a constant contradiction", cj));
                    refuted_conj = true;
                    break;
                }
                if (!ln && rn) {
                    auto& b = bounds[std::string(l)];
                    if (op == "==") {
                        if (!b.has_lo || *rn > b.lo) { b.has_lo = true; b.lo = *rn; b.lo_strict = false; }
                        if (!b.has_hi || *rn < b.hi) { b.has_hi = true; b.hi = *rn; b.hi_strict = false; }
                    } else if (op == ">=" || op == ">") {
                        const bool st = (op == ">");
                        if (!b.has_lo || *rn > b.lo || (*rn == b.lo && st)) { b.has_lo = true; b.lo = *rn; b.lo_strict = st; }
                    } else if (op == "<=" || op == "<") {
                        const bool st = (op == "<");
                        if (!b.has_hi || *rn < b.hi || (*rn == b.hi && st)) { b.has_hi = true; b.hi = *rn; b.hi_strict = st; }
                    }
                    if (b.has_lo && b.has_hi && (b.lo > b.hi || (b.lo == b.hi && (b.lo_strict || b.hi_strict)))) {
                        add("ir.ensures_refuted", where, std::format("ensures conjunction '{}' is unsatisfiable on '{}'", clause, l));
                        refuted_conj = true;
                        break;
                    }
                }
            }
            if (refuted_conj) continue;
        }

        // 5. Constant comparison `ensures 0 == 1` (applies to ALL units!)
        {
            std::string_view l, op, r;
            if (split_relop(clause, l, op, r)) {
                const auto ln = parse_num_lit(l), rn = parse_num_lit(r);
                if (ln && rn) {
                    if (!eval_relop(op, *ln, *rn, 0.0)) {
                        add("ir.ensures_refuted", where, std::format("ensures postcondition '{}' is a constant contradiction", clause));
                    }
                    continue;
                }
            }
        }

        // 6. Concrete multi-seed refutation & fail-closed check for `result <relop> <number>` (and `M[k] <relop> <number>`)
        {
            std::string_view l, op, r;
            if (split_relop(clause, l, op, r) && op != "~=") {
                const auto rn = parse_num_lit(r);
                // 6a. `result <relop> <number>` (checked for ALL units — pure AND capability-bearing! v0.5.1 F-4)
                if (l == "result" && rn && ir.find("wave") != nullptr) {
                    const bool unsigned_ret = (c.ret_type == "u8" || c.ret_type == "u16" || c.ret_type == "u32" || c.ret_type == "u64");
                    if (unsigned_ret && op == ">=" && *rn == 0.0) {
                        continue;  // statically valid for every unsigned integer return type
                    }
                    bool refuted = false, all_ok = true, any_param_dep = false;
                    for (int sd = 0; sd < 3 && !refuted; ++sd) {
                        EnsuresWaveSim sim = run_wave_sim(sd);
                        if (!sim.ok || !sim.ret_f) { all_ok = false; continue; }
                        any_param_dep = any_param_dep || sim.read_param;
                        if (!eval_relop(op, *sim.ret_f, *rn, 1e-6)) {
                            add("ir.ensures_refuted", where,
                                std::format("ensures postcondition '{}' is refuted on concrete @wave execution (actual result={} vs {} {})",
                                            clause, *sim.ret_f, op, *rn));
                            refuted = true;
                        }
                    }
                    if (!refuted && (!all_ok || any_param_dep || !is_pure_unit)) {
                        add("ir.ensures_unverified", where,
                            std::format("ensures postcondition '{}' is not statically proved (fail-closed)", clause));
                    }
                    continue;
                }
                // 6a2. `result == <param>` or `result == <param> + <const>` (statically provable simple pure expressions, v0.5.1 F-4)
                if (l == "result" && op == "==" && is_pure_unit && !rn && ir.find("wave") != nullptr) {
                    const bool is_param = std::any_of(c.params.begin(), c.params.end(), [&](const auto& p) {
                        return !p.is_region && p.name == r;
                    });
                    if (is_param) {
                        bool ok_all = true;
                        for (int sd = 0; sd < 3; ++sd) {
                            EnsuresWaveSim sim = run_wave_sim(sd);
                            if (!sim.ok || !sim.ret_f) { ok_all = false; break; }
                            double pv = 0.0;
                            if (const auto it = sim.uval.find(r); it != sim.uval.end()) pv = double(it->second);
                            else if (const auto it2 = sim.fval.find(r); it2 != sim.fval.end()) pv = it2->second;
                            else { ok_all = false; break; }
                            if (!eval_relop("==", *sim.ret_f, pv, 1e-6)) {
                                add("ir.ensures_refuted", where,
                                    std::format("ensures postcondition '{}' is refuted on concrete @wave execution", clause));
                                ok_all = true;
                                break;
                            }
                        }
                        if (ok_all) continue;
                    }
                }
                // 6b. `M[k] <relop> <number>` or `M'[k] <relop> <number>`
                const size_t lb = l.find('[');
                if (lb != std::string_view::npos && l.back() == ']' && rn && ir.find("wave") != nullptr) {
                    std::string_view reg_n = trim(l.substr(0, lb));
                    if (!reg_n.empty() && reg_n.back() == '\'') reg_n.remove_suffix(1);
                    const auto idx_v = parse_uint(trim(l.substr(lb + 1, l.size() - lb - 2)));
                    const bool is_reg_p = std::any_of(c.params.begin(), c.params.end(), [&](const auto& p) {
                        return p.name == reg_n && p.is_region;
                    });
                    if (is_reg_p && idx_v) {
                        bool refuted = false;
                        for (int sd = 0; sd < 3 && !refuted; ++sd) {
                            EnsuresWaveSim sim = run_wave_sim(sd);
                            if (!sim.ok) continue;
                            const auto rit = sim.cur_reg.find(reg_n);
                            if (rit == sim.cur_reg.end() || *idx_v >= rit->second.size()) continue;
                            const double act = rit->second[*idx_v];
                            if (!eval_relop(op, act, *rn, 1e-6)) {
                                add("ir.ensures_refuted", where,
                                    std::format("ensures postcondition '{}' is refuted on concrete @wave execution (actual {}[{}]={} vs {} {})",
                                                clause, reg_n, *idx_v, act, op, *rn));
                                refuted = true;
                            }
                        }
                        if (!refuted) {
                            add("ir.ensures_unverified", where,
                                std::format("ensures postcondition '{}' on region element is not statically proved (fail-closed)", clause));
                        }
                        continue;
                    }
                }
            }
        }

        // 7. `forall(...)` validation & concrete refutation (applies to ALL units! v0.5.1 F-4)
        if (starts_with(clause, "forall(")) {
            const size_t colon = clause.find(':');
            const size_t inp = colon == std::string_view::npos ? std::string_view::npos : clause.find(" in ");
            if (colon == std::string_view::npos || inp == std::string_view::npos || inp >= colon) {
                add("ir.ensures_syntax", where, "malformed ensures forall(...): expected 'forall(<var> in <lo>..<hi>: <body>)'");
                continue;
            }
            // Reject constant contradictions inside forall body on ALL units (e.g. forall(i in 0..N: 0 == 1))
            if (clause.back() == ')') {
                const std::string_view inner_all = trim(clause.substr(7, clause.size() - 8));
                const size_t ic_all = inner_all.find(':');
                if (ic_all != std::string_view::npos) {
                    const std::string_view fbody = trim(inner_all.substr(ic_all + 1));
                    bool bad_fa = false;
                    for (std::string_view cj : split_conjs(fbody)) {
                        std::string_view cl, cop, cr;
                        if (split_relop(cj, cl, cop, cr)) {
                            const auto ln = parse_num_lit(cl), rn = parse_num_lit(cr);
                            if (ln && rn && !eval_relop(cop, *ln, *rn, 0.0)) {
                                add("ir.ensures_refuted", where,
                                    std::format("ensures forall body '{}' contains constant contradiction", cj));
                                bad_fa = true;
                                break;
                            }
                        }
                    }
                    if (bad_fa) continue;
                }
            }
            if (is_pure_unit && clause.back() == ')' && ir.find("wave") != nullptr) {
                const std::string_view inner = trim(clause.substr(7, clause.size() - 8));
                const size_t ic = inner.find(':');
                const size_t ii = ic == std::string_view::npos ? std::string_view::npos : inner.find(" in 0..");
                if (ic != std::string_view::npos && ii != std::string_view::npos && ii < ic) {
                    const std::string ivar(trim(inner.substr(0, ii)));
                    const std::string bound_s(trim(inner.substr(ii + 7, ic - (ii + 7))));
                    if (is_ident(ivar, false) && bound_s.find(',') == std::string::npos) {
                        const std::string_view body_s = trim(inner.substr(ic + 1));
                        const auto fconjs = split_conjs(body_s);
                        struct ConjSpec { std::string out_reg, op, rhs, raw; };
                        std::vector<ConjSpec> checks;
                        for (std::string_view cj : fconjs) {
                            size_t br = cj.find('[');
                            if (br == std::string_view::npos) continue;
                            std::string_view rbase = trim(cj.substr(0, br));
                            if (!rbase.empty() && rbase.back() == '\'') rbase.remove_suffix(1);
                            const size_t rb = cj.find(']', br + 1);
                            if (rb == std::string_view::npos || trim(cj.substr(br + 1, rb - (br + 1))) != ivar) continue;
                            const std::string_view rest = trim(cj.substr(rb + 1));
                            std::string op;
                            size_t oplen = 0;
                            if (starts_with(rest, "==")) { op = "=="; oplen = 2; }
                            else if (starts_with(rest, "<=")) { op = "<="; oplen = 2; }
                            else if (starts_with(rest, ">=")) { op = ">="; oplen = 2; }
                            else if (starts_with(rest, "<")) { op = "<"; oplen = 1; }
                            else if (starts_with(rest, ">")) { op = ">"; oplen = 1; }
                            if (oplen == 0) continue;
                            const bool out_ok = std::any_of(c.params.begin(), c.params.end(), [&](const auto& p) {
                                return p.name == rbase && p.is_region && p.is_mut;
                            });
                            if (out_ok) checks.push_back(ConjSpec{std::string(rbase), op, std::string(trim(rest.substr(oplen))), std::string(cj)});
                        }
                        if (!checks.empty()) {
                            bool refuted_fa = false;
                            for (int sd = 0; sd < 2 && !refuted_fa; ++sd) {
                                EnsuresWaveSim sim = run_wave_sim(sd);
                                if (!sim.ok) break;
                                for (const ConjSpec& ck : checks) {
                                    const auto oit = sim.cur_reg.find(ck.out_reg);
                                    if (oit == sim.cur_reg.end()) continue;
                                    const auto& out_v = oit->second;
                                    for (size_t idx = 0; idx < out_v.size(); ++idx) {
                                        EnsuresRhsEval ev{ck.rhs, ivar, idx, sim.init_reg, sim.fval, sim.uval, 0};
                                        const auto exp_v = ev.run();
                                        if (!exp_v) break;
                                        if (!eval_relop(ck.op, out_v[idx], *exp_v, ck.op == "==" ? 1e-3 : 1e-6)) {
                                            add("ir.ensures_refuted", where,
                                                std::format("ensures postcondition '{}' is refuted on concrete input ({}={}: actual {}[{}]={} vs {} {})",
                                                            ck.raw, ivar, idx, ck.out_reg, idx, out_v[idx], ck.op, *exp_v));
                                            refuted_fa = true;
                                            break;
                                        }
                                    }
                                    if (refuted_fa) break;
                                }
                            }
                        }
                    }
                }
            }
            continue;
        }

        // 8. Fail-closed gate for pure units (`@cap.grant(none)`): tighten certified forms (no substring bypasses! v0.5.1 F-4)
        if (is_pure_unit) {
            const bool is_implies = [&] {
                const size_t imp = clause.find(" implies ");
                if (imp == std::string_view::npos) return false;
                const std::string_view rhs = trim(clause.substr(imp + 9));
                std::string_view rl, rop, rr;
                if (split_relop(rhs, rl, rop, rr)) {
                    const auto ln = parse_num_lit(rl), rn = parse_num_lit(rr);
                    if (ln && rn && !eval_relop(rop, *ln, *rn, 0.0)) return false;
                }
                return !rhs.empty();
            }();
            const bool is_certified_form =
                is_implies ||
                ((starts_with(clause, "abs(") || starts_with(clause, "cabs(")) &&
                 (clause.find("gamma_f32(") != std::string_view::npos ||
                  clause.find("gamma_f64(") != std::string_view::npos)) ||
                starts_with(clause, "sorted_ascending(") ||
                starts_with(clause, "permutation(") ||
                starts_with(clause, "utf8_valid(") ||
                starts_with(clause, "scratch_bytes(") ||
                starts_with(clause, "prefix(") ||
                (starts_with(clause, "result ==") &&
                 (clause.find("fold_seq(") != std::string_view::npos ||
                  clause.find("filter_seq(") != std::string_view::npos ||
                  clause.find("count(") != std::string_view::npos ||
                  clause.find("sum_reassoc(") != std::string_view::npos ||
                  clause.find("sum(") != std::string_view::npos ||
                  clause.find("sum_int(") != std::string_view::npos ||
                  clause.find("Hdr'[0]") != std::string_view::npos));
            if (!is_certified_form) {
                add("ir.ensures_unverified", where,
                    std::format("ensures clause '{}' cannot be formally verified in pure unit (fail-closed)", clause));
            }
        }
    }
}

// v0.5.0 (S-6): Front-end acceptance parity between jotverify and jotbuild/jothybrid.
// Rejects unknown op names, hex immediates, duplicate/undefined SSA variables, nonexistent struct fields,
// writes/ffi_region_ptr on read-only region<T>, and unexpanded/malformed eval(...) at the IR frontend.
JOT_TCB_NOINLINE inline void check_s6_frontend_parity(const UnitIR& ir, const IrContract& c, std::vector<Diagnostic>& D) {
    auto add = [&](std::string code, std::string where, std::string msg) {
        D.push_back(Diagnostic{std::move(code), std::move(where), std::move(msg)});
    };
    const bool is_template = !c.uop_template.empty();

    static const std::unordered_set<std::string_view> kValueOps = {
        "iadd", "isub", "imul", "imul.hi_u64", "imul.hi_i64", "ineg",
        "udiv.checked", "urem.checked", "sdiv.checked", "srem.checked",
        "bit.and", "bit.or", "bit.xor", "bit.not", "bit.shl", "bit.shr", "bit.sar",
        "bit.rol", "bit.ror", "bit.ctz", "bit.clz", "bit.popcnt", "bit.bswap",
        "cmp.eq", "cmp.ne", "cmp.lt", "cmp.le", "cmp.gt", "cmp.ge",
        "select.scalar", "select.vec", "select",
        "fadd", "fsub", "fmul", "fdiv", "fmin", "fmax", "fsqrt", "fabs", "fneg", "ffma",
        "fround", "ffloor", "fceil", "ftrunc", "fexp.fast", "flog.fast", "vec.shuffle",
        "splat", "iota", "gather", "idx.align_down", "idx.rem",
        "mask.lt_u32", "mask.lt_u64", "mask.lt_f32", "mask.lt_f64", "mask.all_true",
        "reduce.add", "reduce.max", "byte.ascii_mask32", "byte.eq_mask32", "idot.i8x16",
        "load.scalar", "load.vec", "load.masked",
        "const.bool", "const.u8", "const.u16", "const.u32", "const.u64",
        "const.i8", "const.i16", "const.i32", "const.i64", "const.f32", "const.f64",
        "const.len", "const.load",
        "struct.load_field", "struct.load_elem", "enum.tag", "enum.payload",
        "region.slice", "region.slice_mut", "local.buf",
        "call.direct", "call.table",
        "cast.zext", "cast.sext", "cast.trunc",
        "cast.i32_to_f32", "cast.i64_to_f64", "cast.i64_to_f32", "cast.i32_to_f64",
        "cast.u32_to_f32", "cast.u32_to_f64", "cast.u64_to_f32", "cast.u64_to_f64",
        "cast.f32_to_f64", "cast.f64_to_f32",
        "cast.f32_to_i32_trunc", "cast.f64_to_i64_trunc",
        "cast.f32_to_u32_trunc", "cast.f32_to_u64_trunc", "cast.f64_to_u64_trunc",
        "cast.v8i32_to_v8f32", "cast.v8f32_to_v8i32_trunc",
        "cast.v8f32_lo_to_v4f64", "cast.v8f32_hi_to_v4f64", "cast.v4f64_to_v8f32",
        "cast.bf16_to_f32", "cast.f32_to_bf16", "cast.f16_to_f32", "cast.f32_to_f16",
        "cast.bitcast_f32_to_u32", "cast.bitcast_u32_to_f32",
        "cast.bitcast_f64_to_u64", "cast.bitcast_u64_to_f64",
        "bitcast.f32_u32", "bitcast.u32_f32", "bitcast.f64_u64", "bitcast.u64_f64",
        "gpu.tid_x", "gpu.tid_y", "gpu.tid_z", "gpu.bid_x", "gpu.bid_y", "gpu.bid_z",
        "gpu.bdim_x", "gpu.bdim_y", "gpu.bdim_z", "gpu.gdim_x", "gpu.gdim_y", "gpu.gdim_z",
        "gpu.warp_reduce_add", "gpu.warp_reduce_max", "gpu.shfl_xor", "gpu.shfl_down", "gpu.lane_id",
        "shared.load", "shared.alloc",
    };

    const auto is_idch = [](char ch) {
        return std::isalnum(static_cast<unsigned char>(ch)) != 0 || ch == '_';
    };
    const auto is_hex_dig = [](char ch) {
        return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
    };
    const auto has_hex_imm = [&](std::string_view s) -> bool {
        bool in_str = false, esc = false;
        for (size_t i = 0; i + 2 < s.size(); ++i) {
            const char ch = s[i];
            if (in_str) {
                if (esc) esc = false;
                else if (ch == '\\') esc = true;
                else if (ch == '"') in_str = false;
                continue;
            }
            if (ch == '"') { in_str = true; continue; }
            if (ch == '0' && (s[i + 1] == 'x' || s[i + 1] == 'X') && is_hex_dig(s[i + 2])) {
                if (i == 0 || (!is_idch(s[i - 1]) && s[i - 1] != '.')) return true;
            }
        }
        return false;
    };

    // Global known bare identifiers (consts, fns, types, keywords)
    std::unordered_set<std::string> base_idents = {"true", "false"};
    if (c.const_pool) {
        for (const auto& t : c.const_pool->tables) base_idents.insert(t.name);
    }
    for (const auto& f : c.fns) base_idents.insert(f.name);
    for (const auto& s : c.types.structs) base_idents.insert(s.name);
    for (const auto& e : c.types.enums) base_idents.insert(e.name);

    const auto is_dec_num = [](std::string_view s) -> bool {
        if (s.empty()) return false;
        size_t i = (s[0] == '-' || s[0] == '+') ? 1 : 0;
        if (i >= s.size()) return false;
        bool dig = false;
        for (; i < s.size(); ++i) {
            const char ch = s[i];
            if (ch >= '0' && ch <= '9') dig = true;
            else if (ch == '.' || ch == 'e' || ch == 'E' || ch == '+' || ch == '-') continue;
            else return false;
        }
        return dig;
    };

    for (const Directive& d : ir.directives) {
        if (d.name != "wave" && d.name != "fn") continue;
        const std::string fn_where = d.name == "wave" ? std::string("@wave") : ("@fn " + fn_directive_name(d));
        const std::vector<IrContract::IrParamSpec>* plist = nullptr;
        if (d.name == "wave") {
            plist = &c.params;
        } else {
            const std::string fn = fn_directive_name(d);
            auto it = std::find_if(c.fns.begin(), c.fns.end(), [&](const auto& f) { return f.name == fn; });
            if (it == c.fns.end()) continue;
            plist = &it->params;
        }

        std::unordered_map<std::string, bool> reg_mut;
        std::unordered_map<std::string, std::string> reg_elem;
        std::unordered_set<std::string> known_idents = base_idents;
        if (c.const_pool) {
            for (const auto& t : c.const_pool->tables) {
                reg_mut[t.name] = false;
                reg_elem[t.name] = "u8";
            }
        }
        for (const auto& p : *plist) {
            known_idents.insert(p.name);
            if (p.is_region) {
                reg_mut[p.name] = p.is_mut;
                reg_elem[p.name] = p.elem_type;
            }
        }
        std::unordered_set<std::string> defined_ssa;
        std::unordered_map<std::string, size_t> all_defined_ssa_line;

        const auto check_ssa_uses_in = [&](std::string_view text, const std::string& where,
                                           const std::unordered_set<std::string>* skip_set = nullptr) {
            bool in_str = false, esc = false;
            for (size_t i = 0; i < text.size(); ) {
                const char ch = text[i];
                if (in_str) {
                    if (esc) esc = false;
                    else if (ch == '\\') esc = true;
                    else if (ch == '"') in_str = false;
                    ++i;
                    continue;
                }
                if (ch == '"') { in_str = true; ++i; continue; }
                if (ch == '%') {
                    size_t j = i + 1;
                    while (j < text.size() && is_idch(text[j])) ++j;
                    if (j > i + 1) {
                        const std::string tok(text.substr(i, j - i));
                        if ((!skip_set || !skip_set->contains(tok)) && !defined_ssa.contains(tok)) {
                            add("ir.undef_ssa", where, std::format("use of undefined SSA variable '{}'", tok));
                        }
                    }
                    i = j;
                    continue;
                }
                ++i;
            }
        };

        const auto def_ssa = [&](const std::string& name, const std::string& where, size_t line) {
            defined_ssa.insert(name);
            auto [it, ins] = all_defined_ssa_line.emplace(name, line);
            if (!ins) {
                if (it->second != 0) {
                    add("ir.dup_ssa", where, std::format("duplicate SSA definition '{}' (first defined at line {})", name, it->second));
                } else {
                    add("ir.dup_ssa", where, std::format("duplicate SSA definition '{}'", name));
                }
            }
        };

        const auto check_tok_defined = [&](std::string_view tok, const std::string& where, const char* ctx) {
            tok = trim(tok);
            if (tok.empty() || is_dec_num(tok) || tok.front() == '"') return;
            if (tok.front() == '%') {
                if (!defined_ssa.contains(std::string(tok))) {
                    add("ir.undef_ssa", where, std::format("undefined SSA variable '{}' in {}", tok, ctx));
                }
            } else if (is_idch(tok.front())) {
                // strip simple unary or keep exact ident
                bool pure_id = true;
                for (char ch : tok) { if (!is_idch(ch)) { pure_id = false; break; } }
                if (pure_id && !known_idents.contains(std::string(tok))) {
                    add("ir.undef_ssa", where, std::format("undefined identifier '{}' in {}", tok, ctx));
                }
            }
        };

        const auto walk = [&](const auto& self, const std::vector<Stmt>& body) -> void {
            for (const Stmt& s : body) {
                const std::string_view h = trim(s.head);
                if (h.empty()) continue;
                const std::string where = fn_where + ": " + std::string(h);

                // 1. Hex immediate check (outside strings, skip @const)
                if (has_hex_imm(h)) {
                    add("ir.hex_immediate", where, "hexadecimal immediate (0x...) is not allowed in canonical IR; use decimal");
                }

                // 2. Assignment statement `%lhs:T = rhs`
                if (starts_with(h, "%")) {
                    const size_t eq = h.find(" = ");
                    const size_t col = h.find(':');
                    if (eq != std::string_view::npos && col != std::string_view::npos && col < eq) {
                        const std::string lhs(trim(h.substr(0, col)));
                        const std::string_view rhs = trim(h.substr(eq + 3));

                        // Residual / malformed eval(...)
                        if (starts_with(rhs, "eval(")) {
                            add("ir.bad_eval", where, "unexpanded or malformed eval(...) expression in canonical IR");
                        } else if (const auto oc = parse_call(rhs, true)) {
                            std::string_view op = oc->name;
                            if (const size_t lt = op.find('<'); lt != std::string_view::npos) op = op.substr(0, lt);

                            if (!is_template && !starts_with(op, "cap.") && !kValueOps.contains(op)) {
                                add("ir.unknown_op", where, std::format("unknown operation '{}'", op));
                            }

                            // Track local.buf / region.slice[_mut] for readonly & struct field checks
                            if (op == "local.buf") {
                                reg_mut[lhs] = true;
                                const size_t lt = oc->name.find('<'), cm = oc->name.find(',');
                                if (lt != std::string::npos && cm != std::string::npos && cm > lt + 1) {
                                    reg_elem[lhs] = std::string(trim(std::string_view(oc->name).substr(lt + 1, cm - lt - 1)));
                                }
                            } else if ((op == "region.slice" || op == "region.slice_mut") && !oc->args.empty()) {
                                const std::string par(trim(oc->args[0]));
                                reg_mut[lhs] = (op == "region.slice_mut");
                                if (auto it = reg_elem.find(par); it != reg_elem.end()) reg_elem[lhs] = it->second;
                            }

                            // Read-only region check for cap.ffi_region_ptr
                            if (op == "cap.ffi_region_ptr" && !oc->args.empty()) {
                                const std::string r(trim(oc->args[0]));
                                if (auto it = reg_mut.find(r); it != reg_mut.end() && !it->second) {
                                    add("ir.readonly_region", where,
                                        std::format("cap.ffi_region_ptr requires a mutable region, got read-only '{}'", r));
                                }
                            }

                            // Struct field existence check on struct.load_field / struct.load_elem
                            if ((op == "struct.load_field" || op == "struct.load_elem") && oc->args.size() >= 3) {
                                const std::string r(trim(oc->args[0]));
                                const std::string fld(trim(oc->args[2]));
                                if (auto it = reg_elem.find(r); it != reg_elem.end()) {
                                    if (const StructDecl* sd = c.types.find_struct(it->second)) {
                                        std::string why;
                                        if (!c.types.resolve_field_path(*sd, fld, &why)) {
                                            add("ir.unknown_field", where,
                                                std::format("struct '{}' has no field '{}'", sd->name, fld));
                                        }
                                    }
                                }
                            }

                            // Check %ssa uses (and bare ident args for call.direct)
                            if (!is_template) {
                                check_ssa_uses_in(rhs, where);
                                if (op == "call.direct" && oc->args.size() >= 2) {
                                    for (size_t ai = 1; ai < oc->args.size(); ++ai) {
                                        check_tok_defined(oc->args[ai], where, "call.direct argument");
                                    }
                                }
                            }
                        } else if (!is_template) {
                            check_ssa_uses_in(rhs, where);
                        }
                        if (!is_template) def_ssa(lhs, where, s.line);
                    }
                    self(self, s.body);
                    continue;
                }

                // 3. Void / control-flow statements
                if (starts_with(h, "wave.for ")) {
                    std::vector<std::string> res_defs;
                    std::unordered_set<std::string> header_defs;
                    const size_t eq = h.find(" = "), to = h.find(" to "), sp = h.find(" step ");
                    if (!is_template && eq != std::string_view::npos && to != std::string_view::npos &&
                        sp != std::string_view::npos && eq < to && to < sp) {
                        const std::string iv(trim(h.substr(9, eq - 9)));
                        const std::string_view lo = trim(h.substr(eq + 3, to - eq - 3));
                        const std::string_view hi = trim(h.substr(to + 4, sp - to - 4));
                        std::string_view rest = trim(h.substr(sp + 6));
                        const size_t sp_end = rest.find_first_of(" \t");
                        const std::string_view stp = sp_end == std::string_view::npos ? rest : rest.substr(0, sp_end);
                        check_tok_defined(lo, where, "wave.for start");
                        check_tok_defined(hi, where, "wave.for bound");
                        check_tok_defined(stp, where, "wave.for step");
                        if (!iv.empty() && iv.front() == '%') {
                            header_defs.insert(iv);
                        }
                    }
                    // Parse iter(%a = init, ...)
                    if (!is_template) {
                        if (const size_t it_p = h.find("iter("); it_p != std::string_view::npos) {
                            if (const size_t it_rp = h.find(')', it_p + 5); it_rp != std::string_view::npos) {
                                for (const std::string& b : split_args(h.substr(it_p + 5, it_rp - (it_p + 5)), true)) {
                                    const size_t beq = b.find('=');
                                    if (beq != std::string::npos) {
                                        const std::string bv(trim(std::string_view(b).substr(0, beq)));
                                        const std::string_view init = trim(std::string_view(b).substr(beq + 1));
                                        check_tok_defined(init, where, "iter initializer");
                                        if (!bv.empty() && bv.front() == '%') header_defs.insert(bv);
                                    }
                                }
                            }
                        }
                        if (const size_t ar_p = h.find("->"); ar_p != std::string_view::npos) {
                            const size_t lp = h.find('(', ar_p + 2), rp = lp == std::string_view::npos ? lp : h.find(')', lp + 1);
                            if (lp != std::string_view::npos && rp != std::string_view::npos) {
                                for (const std::string& r : split_args(h.substr(lp + 1, rp - lp - 1), true)) {
                                    std::string_view rv = trim(r);
                                    if (const size_t rc = rv.find(':'); rc != std::string_view::npos) rv = trim(rv.substr(0, rc));
                                    if (!rv.empty() && rv.front() == '%') res_defs.emplace_back(rv);
                                }
                            }
                        }
                        for (const auto& rd : res_defs) def_ssa(rd, where, s.line);
                    }
                    {
                        const auto saved_ssa = defined_ssa;
                        if (!is_template) {
                            for (const auto& hd : header_defs) def_ssa(hd, where, s.line);
                        }
                        self(self, s.body);
                        defined_ssa = saved_ssa;
                    }
                    continue;
                }

                if (starts_with(h, "wave.while")) {
                    std::vector<std::string> res_defs;
                    std::vector<std::string> iter_defs;
                    if (!is_template) {
                        if (const size_t it_p = h.find("iter("); it_p != std::string_view::npos) {
                            if (const size_t it_rp = h.find(')', it_p + 5); it_rp != std::string_view::npos) {
                                for (const std::string& b : split_args(h.substr(it_p + 5, it_rp - (it_p + 5)), true)) {
                                    const size_t beq = b.find('=');
                                    if (beq != std::string::npos) {
                                        const std::string bv(trim(std::string_view(b).substr(0, beq)));
                                        const std::string_view init = trim(std::string_view(b).substr(beq + 1));
                                        check_tok_defined(init, where, "iter initializer");
                                        if (!bv.empty() && bv.front() == '%') iter_defs.push_back(bv);
                                    }
                                }
                            }
                        }
                        if (const size_t ar_p = h.find("->"); ar_p != std::string_view::npos) {
                            const size_t lp = h.find('(', ar_p + 2), rp = lp == std::string_view::npos ? lp : h.find(')', lp + 1);
                            if (lp != std::string_view::npos && rp != std::string_view::npos) {
                                for (const std::string& r : split_args(h.substr(lp + 1, rp - lp - 1), true)) {
                                    std::string_view rv = trim(r);
                                    if (const size_t rc = rv.find(':'); rc != std::string_view::npos) rv = trim(rv.substr(0, rc));
                                    if (!rv.empty() && rv.front() == '%') res_defs.emplace_back(rv);
                                }
                            }
                        }
                        for (const auto& rd : res_defs) def_ssa(rd, where, s.line);
                    }
                    {
                        const auto saved_ssa = defined_ssa;
                        if (!is_template) {
                            for (const auto& id : iter_defs) def_ssa(id, where, s.line);
                        }
                        self(self, s.body);
                        defined_ssa = saved_ssa;
                    }
                    continue;
                }

                if (starts_with(h, "wave.if") || starts_with(h, "wave.switch")) {
                    std::vector<std::string> res_defs;
                    if (!is_template) {
                        const size_t ar_p = h.find("->");
                        const std::string_view cond_part = ar_p == std::string_view::npos ? h : h.substr(0, ar_p);
                        check_ssa_uses_in(cond_part, where);
                        if (ar_p != std::string_view::npos) {
                            const size_t lp = h.find('(', ar_p + 2), rp = lp == std::string_view::npos ? lp : h.find(')', lp + 1);
                            if (lp != std::string_view::npos && rp != std::string_view::npos) {
                                for (const std::string& r : split_args(h.substr(lp + 1, rp - lp - 1), true)) {
                                    std::string_view rv = trim(r);
                                    if (const size_t rc = rv.find(':'); rc != std::string_view::npos) rv = trim(rv.substr(0, rc));
                                    if (!rv.empty() && rv.front() == '%') res_defs.emplace_back(rv);
                                }
                            }
                        }
                    }
                    if (!is_template) {
                        for (const auto& rd : res_defs) def_ssa(rd, where, s.line);
                    }
                    {
                        const auto saved_ssa = defined_ssa;
                        self(self, s.body);
                        defined_ssa = saved_ssa;
                    }
                    continue;
                }

                // Store / struct.store / enum.store / cap / call.direct / wave.* / proof.*
                if (const auto oc = parse_call(h, true)) {
                    std::string_view op = oc->name;
                    if (const size_t lt = op.find('<'); lt != std::string_view::npos) op = op.substr(0, lt);

                    const bool is_store = (op == "store.scalar" || op == "store.vec" || op == "store.masked" ||
                                           op == "store.vec_nt" || op == "struct.store_field" ||
                                           op == "struct.store_elem" || op == "enum.store");
                    if (is_store && !oc->args.empty()) {
                        const std::string r(trim(oc->args[0]));
                        if (auto it = reg_mut.find(r); it != reg_mut.end() && !it->second) {
                            add("ir.readonly_region", where,
                                std::format("{} cannot write to read-only region '{}'", op, r));
                        }
                    }
                    if ((op == "struct.store_field" || op == "struct.store_elem") && oc->args.size() >= 3) {
                        const std::string r(trim(oc->args[0]));
                        const std::string fld(trim(oc->args[2]));
                        if (auto it = reg_elem.find(r); it != reg_elem.end()) {
                            if (const StructDecl* sd = c.types.find_struct(it->second)) {
                                std::string why;
                                if (!c.types.resolve_field_path(*sd, fld, &why)) {
                                    add("ir.unknown_field", where,
                                        std::format("struct '{}' has no field '{}'", sd->name, fld));
                                }
                            }
                        }
                    }
                    if (op == "cap.ffi_region_ptr" && !oc->args.empty()) {
                        const std::string r(trim(oc->args[0]));
                        if (auto it = reg_mut.find(r); it != reg_mut.end() && !it->second) {
                            add("ir.readonly_region", where,
                                std::format("cap.ffi_region_ptr requires a mutable region, got read-only '{}'", r));
                        }
                    }
                    if (!is_template) {
                        const bool known_void = is_store || starts_with(op, "wave.") || starts_with(op, "proof.") ||
                                                starts_with(op, "cap.") || op == "call.direct" || op == "call.table" ||
                                                op == "fence.store" || op == "hint.prefetch_t0" ||
                                                starts_with(op, "gpu.") || starts_with(op, "shared.");
                        if (!known_void) {
                            add("ir.unknown_op", where, std::format("unknown statement operation '{}'", op));
                        }
                        if (!starts_with(op, "proof.")) {
                            check_ssa_uses_in(h, where);
                            if (op == "call.direct" && oc->args.size() >= 2) {
                                for (size_t ai = 1; ai < oc->args.size(); ++ai) {
                                    check_tok_defined(oc->args[ai], where, "call.direct argument");
                                }
                            }
                        }
                    }
                } else if (!is_template && h != "wave.else" && h != "wave.default" && h != "wave.return_void" &&
                           !starts_with(h, "wave.case ") && !starts_with(h, "wave.loop ") &&
                           !starts_with(h, "gpu.")) {
                    add("ir.unknown_op", where, std::format("unrecognized statement '{}'", h));
                }

                if (!s.body.empty()) {
                    const auto saved_ssa = defined_ssa;
                    self(self, s.body);
                    defined_ssa = saved_ssa;
                }
            }
        };

        walk(walk, d.body);
    }
}
}  // namespace tcb_detail

inline IrCheckResult verify_ir(const UnitIR& ir) {
    using namespace tcb_detail;
    IrCheckResult res;
    auto& D = res.diagnostics;
    auto add = [&](std::string code, std::string where, std::string msg) {
        D.push_back(Diagnostic{std::move(code), std::move(where), std::move(msg)});
    };

    if (auto canon = validate_canonical(ir); !canon) add("ir.non_canonical", "unit", canon.error());

    // ---- directive inventory -------------------------------------------------------
    static constexpr std::string_view kKnown[] = {"unit", "cap.grant", "axiom", "topology", "wave", "silicon"};
    res.contract.ir_hash = merkle_root(ir);
    bool axiom_seen = false;
    for (const Directive& d : ir.directives) {
        if (d.name == "type") {  // Phase 2.1: zero or more @type struct / enum declarations before @axiom
            if (axiom_seen) add("ir.type_order", "@type " + d.header, "@type declarations must precede @axiom");
            continue;
        }
        axiom_seen = axiom_seen || d.name == "axiom";
        if (d.name == "const") continue;  // Phase S2: checked by build_const_pool below
        if (d.name == "import") {         // Phase S2: load_jots_with_imports splices every @import before verification
            add("ir.unresolved_import", "@import " + d.header.substr(0, 48), "the IR must be self-contained: resolve every @import first");
            continue;
        }
        // Phase 2.2: optional @module <ModName> and zero or more @fn helpers (multi-function modules).
        if (d.name == "module" || d.name == "fn") continue;
        if (std::find(std::begin(kKnown), std::end(kKnown), d.name) == std::end(kKnown)) {
            add("ir.unknown_directive", "@" + d.name, "directive is not part of the Milestone 0.1 protocol");
        }
    }
    const bool is_module = ir.count("module") != 0;
    {
        TypeCheckResult tc = parse_and_verify_types(ir);
        for (TypeDiagnostic& t : tc.diagnostics) add(std::move(t.code), std::move(t.where), std::move(t.message));
        res.contract.types = std::move(tc.registry);
    }
    if (auto pool = build_const_pool(ir)) {  // Phase S2
        res.contract.const_pool = std::move(*pool);
    } else {
        add(pool.error().code, pool.error().where, pool.error().message);
    }
    // Phase 4.3: an SSA element index of struct.load_elem / struct.store_elem needs a static bounds witness
    (void)check_elem_index(ir, res.contract.types, [&](const std::string& where, std::string msg) { add("ir.elem_bounds", where, std::move(msg)); });
    // Phase 4.7 review + v0.5.0 (S-1/S-3): scalar/vector/slice/const.load/win_present bounds guards
    (void)check_scalar_guards(ir, [&](const std::string& where, std::string msg) { add("ir.elem_bounds", where, std::move(msg)); },
                              res.contract.const_pool.get());
    for (auto name : kKnown) {
        const size_t n = ir.count(name);
        if (n == 0) add("ir.missing_directive", std::format("@{}", name), "required directive is missing");
        if (n > 1) add("ir.duplicate_directive", std::format("@{}", name), "directive must appear exactly once");
    }
    if (!is_module) {
        // Phase S2: declarations spliced from imported files (@const / @type) may precede @unit.
        const auto first = std::find_if(ir.directives.begin(), ir.directives.end(),
                                        [](const Directive& d) { return d.name != "const" && d.name != "type" && d.name != "import"; });
        if (first == ir.directives.end() || first->name != "unit") {
            add("ir.unit_first", "@unit", "@unit must be the first directive (only @const / @type declarations may precede it)");
        }
    } else {
        // Phase 2.2 module: @module first (exactly once), then @cap.grant / @type / @fn ... / @unit <entry>.
        if (ir.count("module") > 1) add("ir.duplicate_directive", "@module", "directive must appear at most once");
        if (ir.directives.front().name != "module") add("ir.module_first", "@module", "@module must be the first directive");
        const Directive* m = ir.find("module");
        if (!is_ident(m->header, false) || m->has_block || !m->target.empty()) {
            add("ir.module_name", "@module", "expected '@module <ModName>' ([A-Za-z_][A-Za-z0-9_]*)");
        } else {
            res.contract.module_name = m->header;
        }
    }
    if (ir.count("fn") != 0 && !is_module) add("ir.fn_without_module", "@fn", "@fn helpers are only allowed in a @module");

    // ---- @unit ------------------------------------------------------------------------
    if (const Directive* u = ir.find("unit")) {
        const bool ok_name = !u->header.empty() && std::all_of(u->header.begin(), u->header.end(), [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
        });
        if (!ok_name || u->has_block || !u->target.empty()) add("ir.unit_name", "@unit", "expected '@unit <ident>'");
        res.contract.unit = u->header;
    }

    // ---- @cap.grant(none | c1, c2, ...) (Phase 2.4 capability lattice) ----------------------------
    // Any malformed grant reports its specific code (ir.cap_unknown / ir.cap_duplicate / ir.cap_conflict) and
    // the umbrella ir.cap_grant.
    if (const Directive* c = ir.find("cap.grant")) {
        bool bad_grant = false;
        auto bad = [&](std::string code, std::string msg) {
            bad_grant = true;
            add(std::move(code), "@cap.grant", std::move(msg));
        };
        if (c->has_block || !c->target.empty()) {
            bad("ir.cap_grant", "@cap.grant takes no target and no block");
        } else if (auto m = parse_cap_grant(c->header, bad)) {
            res.contract.granted_caps = *m;
        }
        if (bad_grant && !std::any_of(D.begin(), D.end(), [](const Diagnostic& d) { return d.code == "ir.cap_grant"; })) {
            add("ir.cap_grant", "@cap.grant", std::format("invalid capability grant '@cap.grant{}'", c->header));
        }
    }

    // ---- @axiom -----------------------------------------------------------------------
    if (const Directive* ax = ir.find("axiom")) {
        if (!ax->has_block) add("ir.axiom_block", "@axiom", "@axiom requires a block");
        std::vector<std::pair<std::string, std::string>> region_types;  // (name, full type text)
        std::vector<std::string> needs_seal;
        // signature: spec(N:u64, A:region<f32,N>, ...) -> T
        const std::string_view hdr = ax->header;
        const size_t arrow = hdr.rfind(" -> ");
        auto sig = parse_call(arrow == std::string_view::npos ? hdr : hdr.substr(0, arrow), true);
        auto& PS = res.contract.params;
        auto param_of = [&](std::string_view n) -> IrContract::IrParamSpec* {
            for (auto& ps : PS) {
                if (ps.name == n) return &ps;
            }
            return nullptr;
        };
        if (!sig || arrow == std::string_view::npos) {
            add("ir.axiom_signature", "@axiom", "expected 'name(params) -> type'");
        } else {
            // Phase 2.1 result types: void, bool, i8..i64, u8..u64, f32, f64 (rax / xmm0).
            res.contract.ret_type = std::string(trim(hdr.substr(arrow + 4)));
            if (res.contract.ret_type != "void" && !parse_scalar(res.contract.ret_type)) {
                add("ir.ret_type", "@axiom",
                    std::format("result type '{}' must be void or a scalar (bool, i8..i64, u8..u64, f32, f64)", res.contract.ret_type));
            }
            for (const std::string& p : sig->args) {
                const size_t colon = p.find(':');
                if (colon == std::string::npos) {
                    add("ir.axiom_signature", "@axiom", std::format("parameter '{}' lacks a type", p));
                    continue;
                }
                const std::string_view type = trim(std::string_view(p).substr(colon + 1));
                IrContract::IrParamSpec ps;
                ps.name = std::string(trim(std::string_view(p).substr(0, colon)));
                ps.type_text = std::string(type);
                if (starts_with(type, "region<") || starts_with(type, "region_mut<")) {
                    ps.is_region = true;
                    ps.is_mut = starts_with(type, "region_mut<");
                    if (ps.is_mut) res.contract.has_mut_region = true;
                    res.contract.region_params.push_back(ps.name);
                    region_types.emplace_back(ps.name, std::string(type));
                } else if (auto st = parse_scalar(type)) {
                    ps.scalar = *st;
                } else {
                    add("ir.param_type", "@axiom",
                        std::format("parameter '{}' has unsupported type '{}' (scalar, region<T, Len> or region_mut<T, Len>)",
                                    ps.name, type));
                }
                if (param_of(ps.name)) add("ir.axiom_signature", "@axiom", std::format("duplicate parameter '{}'", ps.name));
                PS.push_back(std::move(ps));
            }
        }
        // Sealed domain-proven element types (Phase 1):
        //   region<index<X>, NNZ>        every element is proven < len(X); X must be a region parameter
        //   region<csr_ptr<NNZ>, R+1>    monotone CSR row pointers bounded by NNZ
        // Both are only meaningful when the region is sealed (validated once, then immutable).
        for (const auto& [name, type] : region_types) {
            const size_t open = type.find('<');
            auto targs = split_args(std::string_view(type).substr(open + 1, type.size() - open - 2), true);
            const std::string_view elem = targs.empty() ? std::string_view() : std::string_view(targs[0]);
            if (targs.size() != 2 || elem.empty() || targs[1].empty()) {
                add("ir.region_type", "@axiom", std::format("region '{}' expects region<elem, len>", name));
                continue;
            }
            IrContract::IrParamSpec* rp = param_of(name);
            if (rp) {
                rp->elem_type = std::string(elem);
                rp->len_expr = targs[1];
            }
            if (starts_with(elem, "index<") || starts_with(elem, "csr_ptr<")) {
                if (rp) {  // sealed domain elements are u32 (bounded index / CSR row pointer)
                    rp->is_index = true;
                    rp->scalar = ScalarTy::U32;
                    rp->elem_size = 4;
                    rp->elem_align = 4;
                }
                if (type.starts_with("region_mut<")) {
                    add("ir.sealed_mut", "@axiom", std::format("sealed index region '{}' cannot be region_mut", name));
                }
                needs_seal.push_back(name);
                const size_t o = elem.find('<');
                const std::string_view inner = trim(elem.substr(o + 1, elem.size() - o - 2));
                if (elem.back() != '>' || inner.empty()) {
                    add("ir.region_type", "@axiom", std::format("malformed element type '{}' of '{}'", elem, name));
                } else if (starts_with(elem, "index<")) {
                    const bool is_region = std::any_of(region_types.begin(), region_types.end(),
                                                       [&](const auto& rt) { return rt.first == inner; });
                    if (!is_region || inner == name) {
                        add("ir.index_domain", "@axiom",
                            std::format("index<{}> of '{}' must name another region parameter of this unit", inner, name));
                    }
                } else {
                    // csr_ptr<NNZ>: the row pointers index the unit's NNZ-long arrays, so NNZ must be
                    // the length of every index<...> region and of at least one other region of this
                    // unit. An identifier that sizes nothing (e.g. csr_ptr<Other>) bounds nothing.
                    auto squash = [](std::string_view s) {
                        std::string o;
                        for (char ch : s) {
                            if (ch != ' ') o.push_back(ch);
                        }
                        return o;
                    };
                    const std::string want = squash(inner);
                    bool sizes_region = false, index_ok = true;
                    for (const auto& [other, otype] : region_types) {
                        if (other == name) continue;
                        const size_t oo = otype.find('<');
                        const auto oargs = split_args(std::string_view(otype).substr(oo + 1, otype.size() - oo - 2), true);
                        if (oargs.size() != 2) continue;
                        const bool same = squash(oargs[1]) == want;
                        sizes_region = sizes_region || same;
                        if (starts_with(oargs[0], "index<") && !same) index_ok = false;
                    }
                    if (!sizes_region || !index_ok) {
                        add("ir.csr_domain", "@axiom",
                            std::format("csr_ptr<{}> of '{}' must name the NNZ length of this unit's index<...> / value regions",
                                        inner, name));
                    }
                }
            } else if (auto st = parse_scalar(elem)) {
                if (rp) {
                    rp->scalar = *st;
                    rp->elem_size = scalar_size(*st);
                    rp->elem_align = scalar_align(*st);
                }
            } else if (res.contract.types.is_composite(elem)) {
                if (rp) {
                    rp->elem_size = *res.contract.types.sizeof_type(elem);
                    rp->elem_align = std::max<size_t>(1, *res.contract.types.alignof_type(elem));
                }
            } else {
                add("ir.region_type", "@axiom",
                    std::format("unsupported element type '{}' of '{}' (scalar, index<R>, csr_ptr<NNZ> or declared @type)", elem, name));
            }
        }
        size_t fp_count = 0, grounding = 0, ensures = 0;
        std::set<std::pair<std::string, std::string>> disjoint;
        std::vector<std::pair<std::string, uint64_t>> aligns;
        for (const Stmt& s : ax->body) {
            // proof.sealed witnesses first: they relax the alignment floor of sealed regions.
            if (!starts_with(s.head, "req proof.sealed(")) continue;
            auto c = parse_call(std::string_view(s.head).substr(4));
            const bool is_region = c && c->args.size() == 1 &&
                                   std::find(res.contract.region_params.begin(), res.contract.region_params.end(),
                                             c->args[0]) != res.contract.region_params.end();
            const bool is_mut = is_region && std::any_of(region_types.begin(), region_types.end(), [&](const auto& rt) {
                                    return rt.first == c->args[0] && rt.second.starts_with("region_mut<");
                                });
            if (!is_region || is_mut) {
                add("ir.sealed", "@axiom: " + s.head.substr(0, 48), "proof.sealed(<read-only region parameter>) expected");
            } else if (std::find(res.contract.sealed_regions.begin(), res.contract.sealed_regions.end(), c->args[0]) ==
                       res.contract.sealed_regions.end()) {
                res.contract.sealed_regions.push_back(c->args[0]);
            }
        }
        auto is_sealed = [&](const std::string& n) {
            return std::find(res.contract.sealed_regions.begin(), res.contract.sealed_regions.end(), n) !=
                   res.contract.sealed_regions.end();
        };
        for (auto& ps : PS) ps.is_sealed = ps.is_region && is_sealed(ps.name);
        // Generalized alignment floor (PHASE_2_1_SPEC 1.3): unsealed dense f32 regions keep the ymm
        // vmovaps contract (>= 32); every other region needs a power of two >= alignof(element).
        // A uop.lower(wave_ssa) unit that touches an f32 region ONLY through exact-width scalar
        // accesses (load.scalar / store.scalar), masked accesses (vmaskmovps never faults on alignment) or
        // vector accesses that claim no more than `align=4` (vmovups) needs just the natural 4-byte alignment.
        // Any other use (align=32 / unannotated vectors, store.vec_nt, gather, tiles, templates, ...) keeps the ymm floor.
        const bool wave_ssa_unit = [&] {
            const Directive* si = ir.find("silicon");
            if (!si) return false;
            return std::any_of(si->body.begin(), si->body.end(), [](const Stmt& s) { return s.head == "uop.lower(wave_ssa)"; });
        }();
        auto natural_only = [&](const std::string& n) {
            const Directive* w = ir.find("wave");
            if (!wave_ssa_unit || !w) return false;
            auto ident = [](char ch) { return std::isalnum(static_cast<unsigned char>(ch)) || ch == '_' || ch == '%'; };
            bool ok = true, used = false;
            auto walk = [&](auto&& self, const std::vector<Stmt>& body) -> void {
                for (const Stmt& s : body) {
                    const std::string& h = s.head;
                    for (size_t p = h.find(n); p != std::string::npos; p = h.find(n, p + 1)) {
                        if ((p > 0 && ident(h[p - 1])) || (p + n.size() < h.size() && ident(h[p + n.size()]))) continue;
                        used = true;
                        // The occurrence must be the first argument of an access that needs no more than 4-byte alignment.
                        const size_t open = p > 0 ? p - 1 : std::string::npos;
                        if (open == std::string::npos || h[open] != '(') { ok = false; continue; }
                        size_t b = open;
                        while (b > 0 && (ident(h[b - 1]) || h[b - 1] == '.' || h[b - 1] == '<' || h[b - 1] == '>' || h[b - 1] == ',')) --b;
                        const std::string_view op = std::string_view(h).substr(b, open - b);
                        const bool scalar = op.starts_with("load.scalar<") || op.starts_with("store.scalar<") || op == "store.scalar";
                        const bool masked = op == "load.masked<8>" || op == "store.masked<8>";
                        const bool unaligned = ((op == "load.vec<8>" || op == "store.vec<8>" ||
                                                 op == "load.vec<16>" || op == "store.vec<16>") &&
                                                (h.ends_with(", align=4)") || h.ends_with(", align=8)")));
                        const bool hint = op == "hint.prefetch_t0";  // never faults, whatever the address
                        if (!scalar && !masked && !unaligned && !hint) ok = false;
                    }
                    if (s.has_block) self(self, s.body);
                }
            };
            walk(walk, w->body);
            return ok && used;
        };
        auto align_floor = [&](const std::string& n) -> uint64_t {
            const IrContract::IrParamSpec* ps = param_of(n);
            if (!ps) return 32;
            if (ps->elem_type == "f32" && !ps->is_sealed) return natural_only(n) ? 4 : 32;
            return std::max<uint64_t>(1, ps->elem_align);
        };
        for (const std::string& n : needs_seal) {
            if (!is_sealed(n)) {
                add("ir.sealed_missing", "@axiom", std::format("missing witness: req proof.sealed({}) (index/csr_ptr region)", n));
            }
        }
        for (const Stmt& s : ax->body) {
            const std::string where = "@axiom: " + s.head.substr(0, 48);
            if (starts_with(s.head, "fp.mode(")) {
                ++fp_count;
                auto c = parse_call(s.head);
                static constexpr std::string_view kModes[] = {"strict_ieee", "ftz_daz", "bounded_reassoc"};
                if (!c || c->args.size() != 2 ||
                    std::find(std::begin(kModes), std::end(kModes), c->args[0]) == std::end(kModes) ||
                    (c->args[1] != "ftz_daz=off" && c->args[1] != "ftz_daz=on")) {
                    add("ir.fp_mode", where, "expected fp.mode(strict_ieee|ftz_daz|bounded_reassoc, ftz_daz=on|off)");
                } else {
                    res.contract.fp_mode = c->args[0];
                    res.contract.ftz_daz = c->args[1].substr(8);
                }
            } else if (starts_with(s.head, "axiom.grounding(")) {
                if (auto c = parse_call(s.head); c && !c->args.empty()) ++grounding;
                else add("ir.grounding", where, "malformed axiom.grounding(...)");
            } else if (starts_with(s.head, "ensures ")) {
                if (trim(std::string_view(s.head).substr(8)).empty()) add("ir.ensures", where, "empty postcondition");
                else ++ensures;
                if (s.head.find("gamma_f64(") != std::string::npos || s.head.find("gamma_f32(") != std::string::npos) {
                    res.contract.has_higham_gamma = true;
                    if (s.head.find("sqrt_real(sum_real(") != std::string::npos) res.contract.is_norm_l2 = true;
                }
            } else if (starts_with(s.head, "req ")) {
                auto c = parse_call(std::string_view(s.head).substr(4));
                if (!c) {
                    add("ir.req", where, "malformed requirement");
                    continue;
                }
                auto is_region = [&](const std::string& n) {
                    return std::find(res.contract.region_params.begin(), res.contract.region_params.end(), n) !=
                           res.contract.region_params.end();
                };
                if (c->name == "region.disjoint") {
                    if (c->args.size() != 2 || !is_region(c->args[0]) || !is_region(c->args[1]) ||
                        c->args[0] == c->args[1]) {
                        add("ir.disjoint", where, "region.disjoint needs two distinct region parameters");
                    } else {
                        disjoint.insert(std::minmax(c->args[0], c->args[1]));
                    }
                } else if (c->name == "region.disjoint_all") {  // Phase 4.7B: every pair of the list, n * (n - 1) / 2 of them
                    std::set<std::string> distinct(c->args.begin(), c->args.end());
                    if (c->args.size() < 2 || distinct.size() != c->args.size() || !std::all_of(distinct.begin(), distinct.end(), is_region)) {
                        add("ir.disjoint", where, "region.disjoint_all needs two or more distinct region parameters");
                    } else {
                        for (auto a = distinct.begin(); a != distinct.end(); ++a) {
                            for (auto b = std::next(a); b != distinct.end(); ++b) disjoint.emplace(*a, *b);
                        }
                    }
                } else if (c->name == "proof.align") {
                    const auto k = c->args.size() == 2 ? parse_uint(c->args[1]) : std::nullopt;
                    if (c->args.size() != 2 || !is_region(c->args[0]) || !k) {
                        add("ir.align", where, "proof.align(<region>, <bytes>) expected");
                    } else if (*k > (1ull << 30) || (*k & (*k - 1)) != 0 || *k < align_floor(c->args[0])) {
                        // Dense unsealed f32 regions keep the ymm contract (>= 32). Sealed CSR regions
                        // (row_ptr, col_idx, per-row val slices), non-f32 scalar regions and @type
                        // regions are element-aligned only: their kernels use exact-width scalar,
                        // unaligned, masked or gathered accesses.
                        const uint64_t floor = align_floor(c->args[0]);
                        add("ir.align_insufficient", where,
                            floor == 32 ? std::format("alignment {} must be a power of two in [32, 2^30] (ymm vmovaps contract)", *k)
                                        : std::format("alignment {} of region '{}' must be a power of two in [{}, 2^30]", *k,
                                                      c->args[0], floor));
                    } else {
                        aligns.emplace_back(c->args[0], *k);
                    }
                } else if (c->name == "arena.reserve_va") {
                    // req arena.reserve_va(<region_mut>, max_bytes = <B>, align = <A>)
                    auto kv = [&](size_t i, std::string_view key) -> std::optional<uint64_t> {
                        if (i >= c->args.size()) return std::nullopt;
                        const std::string_view a = c->args[i];
                        const size_t eq = a.find('=');
                        if (eq == std::string_view::npos || trim(a.substr(0, eq)) != key) return std::nullopt;
                        return parse_uint(a.substr(eq + 1));
                    };
                    const IrContract::IrParamSpec* ps = c->args.empty() ? nullptr : param_of(c->args[0]);
                    const auto B = kv(1, "max_bytes"), A = kv(2, "align");
                    const size_t idx = ps ? size_t(ps - PS.data()) : 0;
                    if (c->args.size() != 3 || !ps || !ps->is_region || !ps->is_mut || ps->is_index) {
                        add("ir.arena_invalid", where, "arena.reserve_va(<region_mut parameter>, max_bytes = <B>, align = <A>) expected");
                    } else if (!B || !A) {
                        add("ir.arena_invalid", where, "arena.reserve_va needs 'max_bytes = <B>' and 'align = <A>' decimal arguments");
                    } else if (ps->elem_size == 0 || *B < 64 || *B > (1ull << 30) || *B % ps->elem_size != 0) {
                        add("ir.arena_invalid", where,
                            std::format("max_bytes {} of '{}' must lie in [64, 2^30] and be a multiple of sizeof({}) = {}", *B, ps->name,
                                        ps->elem_type, ps->elem_size));
                    } else if (*A == 0 || (*A & (*A - 1)) != 0 || *A < ps->elem_align || *A > 4096) {
                        add("ir.arena_invalid", where,
                            std::format("align {} of '{}' must be a power of two in [alignof({}) = {}, 4096]", *A, ps->name, ps->elem_type,
                                        ps->elem_align));
                    } else if (idx > 0xFF) {
                        add("ir.arena_invalid", where, "arena.reserve_va names a parameter beyond index 255");
                    } else if (std::any_of(res.contract.arena_reqs.begin(), res.contract.arena_reqs.end(),
                                           [&](const auto& r) { return r.param_index == idx; })) {
                        add("ir.arena_invalid", where, std::format("duplicate arena.reserve_va({}, ..)", ps->name));
                    } else {
                        res.contract.arena_reqs.push_back({uint8_t(idx), *B, uint32_t(*A)});
                    }
                } else if (c->name == "proof.borrow") {
                    // req proof.borrow(<region>, shared|exclusive)
                    const IrContract::IrParamSpec* ps = c->args.empty() ? nullptr : param_of(c->args[0]);
                    const size_t idx = ps ? size_t(ps - PS.data()) : 0;
                    const bool mode_ok = c->args.size() == 2 && (c->args[1] == "shared" || c->args[1] == "exclusive");
                    const bool excl = mode_ok && c->args[1] == "exclusive";
                    if (!mode_ok || !ps || !ps->is_region || ps->is_index || idx > 0xFF) {
                        add("ir.borrow_invalid", where, "proof.borrow(<region parameter>, shared|exclusive) expected");
                    } else if (excl && !ps->is_mut) {
                        add("ir.borrow_invalid", where,
                            std::format("proof.borrow({}, exclusive) needs a region_mut<...> parameter ('{}' is read-only)", ps->name, ps->name));
                    } else if (auto prev = std::find_if(res.contract.borrow_reqs.begin(), res.contract.borrow_reqs.end(),
                                                        [&](const auto& r) { return r.param_index == idx; });
                               prev != res.contract.borrow_reqs.end()) {
                        add("ir.borrow_conflict", where,
                            prev->exclusive == excl
                                ? std::format("duplicate proof.borrow({}, {})", ps->name, c->args[1])
                                : std::format("contradictory proof.borrow({}, shared) / proof.borrow({}, exclusive)", ps->name, ps->name));
                    } else {
                        res.contract.borrow_reqs.push_back({uint8_t(idx), excl});
                    }
                } else if (c->name == "proof.pow2") {
                    // req proof.pow2(<u64 scalar parameter>)
                    const IrContract::IrParamSpec* ps = c->args.size() == 1 ? param_of(c->args[0]) : nullptr;
                    const size_t idx = ps ? size_t(ps - PS.data()) : 0;
                    if (!ps || ps->is_region || ps->scalar != ScalarTy::U64 || ps->type_text != "u64" || idx > 0xFF) {
                        add("ir.pow2_invalid", where, "proof.pow2(<u64 parameter>) expected");
                    } else if (std::find(res.contract.pow2_params.begin(), res.contract.pow2_params.end(), uint8_t(idx)) !=
                               res.contract.pow2_params.end()) {
                        add("ir.pow2_invalid", where, std::format("duplicate proof.pow2({})", ps->name));
                    } else {
                        res.contract.pow2_params.push_back(uint8_t(idx));
                    }
                } else if (c->name == "proof.zero_alloc") {
                    // req proof.zero_alloc()
                    if (s.head != "req proof.zero_alloc()") {
                        add("ir.zero_alloc_invalid", where, "proof.zero_alloc() takes no argument");
                    } else if (res.contract.zero_alloc) {
                        add("ir.zero_alloc_invalid", where, "duplicate proof.zero_alloc()");
                    }
                    res.contract.zero_alloc = true;
                } else if (c->name == "proof.wcet_cycles") {
                    // req proof.wcet_cycles(<N>): a canonical decimal literal, 1 <= N <= 10^12
                    const auto n = c->args.size() == 1 ? parse_uint(c->args[0]) : std::nullopt;
                    if (!n || *n == 0 || *n > kWcetMaxBudget || s.head != std::format("req proof.wcet_cycles({})", *n)) {
                        add("ir.wcet_invalid", where, std::format("proof.wcet_cycles(<N>) expected with a decimal 1 <= N <= {}", kWcetMaxBudget));
                    } else if (res.contract.wcet_budget != 0) {
                        add("ir.wcet_invalid", where, "duplicate proof.wcet_cycles(..)");
                    } else {
                        res.contract.wcet_budget = *n;
                    }
                }
            }
        }
        if (fp_count != 1) add("ir.fp_mode_missing", "@axiom", "exactly one fp.mode(...) witness is required");
        if (grounding == 0) add("ir.grounding_missing", "@axiom", "axiom.grounding(...) is required");
        if (ensures == 0) add("ir.ensures_missing", "@axiom", "at least one 'ensures' postcondition is required");
        const auto& R = res.contract.region_params;
        // Phase S1: `spec() -> <scalar>` is a complete contract, its result is its only effect. A unit that takes scalars but
        // no region, or neither takes nor returns anything, still has none.
        const bool pure_result = sig && sig->args.empty() && parse_scalar(res.contract.ret_type).has_value();
        if (R.empty() && !pure_result) add("ir.no_regions", "@axiom", "no region parameters declared");
        for (size_t i = 0; i < R.size(); ++i) {
            for (size_t j = i + 1; j < R.size(); ++j) {
                if (!disjoint.count(std::minmax(R[i], R[j]))) {
                    add("ir.disjoint_missing", "@axiom",
                        std::format("missing witness: req region.disjoint({}, {})", R[i], R[j]));
                }
            }
        }
        uint32_t min_align = 0;
        for (const std::string& r : R) {
            uint64_t best = 0;
            for (const auto& [n, k] : aligns) {
                if (n == r) best = std::max(best, k);
            }
            if (best == 0) {
                add("ir.align_missing", "@axiom", std::format("missing witness: req proof.align({}, >={})", r, align_floor(r)));
            } else {
                min_align = (min_align == 0) ? uint32_t(best) : std::min(min_align, uint32_t(best));
                if (auto* ps = param_of(r)) ps->req_align = std::max(ps->req_align, uint32_t(best));
            }
        }
        res.contract.min_align = min_align;
        res.contract.disjoint_pairs = disjoint;
    }

    // ---- @topology --------------------------------------------------------------------
    if (const Directive* t = ir.find("topology")) {
        if (!t->has_block || t->body.empty()) add("ir.topology", "@topology", "@topology requires a non-empty block");
        // Phase 2: tier.residency(R, nt_bypass) licenses non-temporal (cache-bypassing) stores to R.
        // R must be a writable region parameter of this unit.
        for (const Stmt& s : t->body) {
            auto c = parse_call(s.head);
            if (!c || c->name != "tier.residency" || c->args.size() != 2 || c->args[1] != "nt_bypass") continue;
            // the @axiom parameters as the signature parse above recorded them (Phase 4.7.5B: no second parse of the header)
            const bool is_mut = std::any_of(res.contract.params.begin(), res.contract.params.end(),
                                            [&](const IrContract::IrParamSpec& p) { return p.name == c->args[0] && p.is_region && p.is_mut; });
            if (!is_mut) {
                add("ir.nt_bypass", "@topology: " + s.head.substr(0, 48),
                    std::format("tier.residency({}, nt_bypass) must name a region_mut<...> parameter", c->args[0]));
            } else if (std::find(res.contract.nt_bypass_regions.begin(), res.contract.nt_bypass_regions.end(), c->args[0]) ==
                       res.contract.nt_bypass_regions.end()) {
                res.contract.nt_bypass_regions.push_back(c->args[0]);
            }
        }
    }

    // ---- @wave / @fn bodies: loop witnesses + Phase 2.2 structured control flow ----------
    //   wave.loop / wave.for     carry proof.terminates(steps = ..) + proof.affine_bounds(..)
    //   wave.while               opens with proof.terminates(max_steps = ..) and contains wave.cond(%b)
    //   wave.if (%c) [-> (..)]   value-producing form must be followed by a sibling wave.else
    //   wave.else                immediately follows a sibling wave.if block
    //   wave.switch (%t) [-> ..] only wave.case <int> / wave.default children (distinct literals, default
    //                            last and mandatory for the value-producing form)
    //   wave.case / wave.default only directly inside wave.switch; wave.cond only directly inside wave.while
    enum class Cf : uint8_t { Top, Loop, While, If, Else, Switch, Case };
    auto check_body = [&](auto&& self, const std::vector<Stmt>& body, Cf parent, const std::string& where0, bool count,
                          const auto& u64_param, const auto& param_bound, bool check_cap_grant) -> void {
        for (size_t i = 0; i < body.size(); ++i) {
            const Stmt& s = body[i];
            const std::string where = where0 + ": " + s.head;
            const std::string_view h = s.head;
            if (starts_with(h, "proof.affine_bounds(")) {
                auto c = parse_call(h);
                if (!c || c->args.size() != 1 || !valid_affine_bounds_expr(c->args[0])) {
                    add("ir.affine_bounds", where, "valid proof.affine_bounds(<expr> < <bound>) expected");
                } else if (count) {
                    ++res.contract.affine_bounds;
                }
            } else if (starts_with(h, "proof.bounds(")) {
                // Phase 2.3: generalized runtime-index bounds witness (computed indices: bitmask-wrapped slots,
                // ring positions, push cursors): valid_bounds_witness_expr (strict '<', SSA-valued index side).
                auto c = parse_call(h);
                if (!c || c->args.size() != 1 || s.has_block || !valid_bounds_witness_expr(c->args[0])) {
                    add("ir.bounds", where, "valid proof.bounds(<idx> < <len>) expected: one strict '<', an SSA index side");
                } else if (count) {
                    ++res.contract.bounds_witnesses;
                }
            } else if (starts_with(h, "proof.terminates(")) {
                auto c = parse_call(h);
                if (c && c->args.size() == 1 && starts_with(c->args[0], "max_steps = ")) {
                    if (parent != Cf::While || i != 0 || !valid_max_steps_expr(std::string_view(c->args[0]).substr(12), u64_param, param_bound)) {
                        add("ir.terminates", where,
                            "proof.terminates(max_steps = <1..2^40 | u64 parameter | parameter + const | parameter * const>) "
                            "must be the first statement of a wave.while (parameter + / * const needs a req proof.size bound "
                            "that proves the budget does not overflow 64 bits)");
                    } else if (count) {
                        ++res.contract.terminates;
                    }
                } else if (!c || c->args.size() != 1 || !starts_with(c->args[0], "steps = ") ||
                           !valid_trip_count_expr(std::string_view(c->args[0]).substr(8))) {
                    add("ir.terminates", where, "valid non-negative proof.terminates(steps = <expr>) expected");
                } else if (count) {
                    ++res.contract.terminates;
                }
            }
            // T-2: unify core scalar operation arity checks in the IR frontend so jotverify and jotbuild agree.
            if (starts_with(h, "%")) {
                const size_t eq = h.find(" = ");
                if (eq != std::string_view::npos) {
                    if (const auto oc = parse_call(trim(h.substr(eq + 3)), true)) {
                        const std::string_view op = oc->name;
                        size_t want = 0;
                        if (op == "udiv.checked" || op == "urem.checked" || op == "sdiv.checked" || op == "srem.checked" ||
                            op == "select.scalar" || op == "ffma") {
                            want = 3;
                        } else if (op == "iadd" || op == "isub" || op == "imul" || op == "imul.hi_u64" || op == "imul.hi_i64" ||
                                   op == "bit.and" || op == "bit.or" || op == "bit.xor" || op == "bit.shl" || op == "bit.shr" ||
                                   op == "bit.sar" || op == "bit.rol" || op == "bit.ror" || op == "cmp.eq" || op == "cmp.ne" ||
                                   op == "cmp.lt" || op == "cmp.le" || op == "cmp.gt" || op == "cmp.ge" || op == "fadd" ||
                                   op == "fsub" || op == "fmul" || op == "fdiv" || op == "fmin" || op == "fmax") {
                            want = 2;
                        } else if (op == "bit.not" || op == "bit.ctz" || op == "bit.clz" || op == "bit.popcnt" ||
                                   op == "bit.bswap" || op == "ineg" || op == "fsqrt" || op == "fabs" || op == "fneg" ||
                                   op == "fround" || op == "ffloor" || op == "fceil" || op == "ftrunc") {
                            want = 1;
                        }
                        if (want != 0 && oc->args.size() != want) {
                            add("ir.op_arity", where, std::format("{} expects {} argument(s), got {}", op, want, oc->args.size()));
                        }
                    }
                }
            }
            // Phase 2.4: cap.<op>(...) needs its capability in @cap.grant(...) (ir.cap_ungranted).
            for (const CapOpUse& u : find_cap_ops(h)) {
                const auto sig = cap_op_signature(u.name);
                if (!sig) {
                    add("ir.cap_unknown", where, std::format("unknown capability operation 'cap.{}'", u.name));
                } else if (!u.args || *u.args != sig->second) {
                    add("ir.cap_op", where, std::format("cap.{} takes exactly {} argument(s)", u.name, sig->second));
                } else if (check_cap_grant && (sig->first & res.contract.granted_caps) == 0) {
                    add("ir.cap_ungranted", where,
                        std::format("cap.{} requires @cap.grant({}), the unit grants @cap.grant({})", u.name, cap_mask_text(sig->first),
                                    cap_mask_text(res.contract.granted_caps)));
                }
                // Phase 4.7B: an @const table is an immutable region<u8, K>: a buffer the host only reads ('R', 'r', SharedIn)
                const CapOpInfo* info = cap_op_info(u.name);
                for (size_t k = 0; info && res.contract.const_pool && k < u.texts.size() && k < info->sig.size(); ++k) {
                    const std::string_view a = trim(u.texts[k]);
                    if (!res.contract.const_pool->find(a) || cap_kind_read(info->sig[k])) continue;
                    const bool buffer = cap_kind_written(info->sig[k]) || info->sig[k] == 'X';
                    add(buffer ? "ir.const_mutable" : "ir.const_operand", where,
                        buffer ? std::format("@const table '{}' is immutable, argument {} of cap.{} may be written by the host", a, k + 1, u.name)
                               : std::format("@const table '{}' is no value: argument {} of cap.{} is not a buffer", a, k + 1, u.name));
                }
            }
            Cf kind = Cf::Top;
            // Counted loops: template units use `wave.loop`, generic @wave SSA units `wave.for`.
            const bool counted = starts_with(h, "wave.loop ") || starts_with(h, "wave.for ");
            if (counted) {
                kind = Cf::Loop;
                const std::string_view kw = starts_with(h, "wave.for ") ? "wave.for" : "wave.loop";
                if (count) ++res.contract.wave_loops;
                bool term = false, aff = false;
                for (const Stmt& c : s.body) {
                    term = term || starts_with(c.head, "proof.terminates(");
                    aff = aff || starts_with(c.head, "proof.affine_bounds(");
                }
                if (!s.has_block || !term) add("ir.loop_terminates_missing", where, std::format("{} lacks proof.terminates witness", kw));
                if (!s.has_block || !aff) add("ir.loop_affine_missing", where, std::format("{} lacks proof.affine_bounds witness", kw));
            } else if (starts_with(h, "wave.while ") || h == "wave.while") {
                kind = Cf::While;
                if (count) ++res.contract.while_loops;
                if (!s.has_block || s.body.empty() || !starts_with(s.body.front().head, "proof.terminates(max_steps = ")) {
                    add("ir.while_terminates_missing", where, "wave.while must begin with proof.terminates(max_steps = <expr>)");
                }
                const auto conds = std::count_if(s.body.begin(), s.body.end(), [](const Stmt& c) {
                    return starts_with(c.head, "wave.cond(") || c.head == "wave.cond";
                });
                if (!s.has_block || conds == 0) add("ir.while_cond_missing", where, "wave.while must contain wave.cond(%b)");
                else if (conds > 1) add("ir.control_flow", where, "wave.while must contain exactly one wave.cond(%b) (one condition split)");
            } else if (starts_with(h, "wave.cond(") || h == "wave.cond") {
                auto c = parse_call(h);
                if (parent != Cf::While || !c || c->args.size() != 1 || c->args[0].size() < 2 || c->args[0].front() != '%' || s.has_block) {
                    add("ir.control_flow", where, "wave.cond(%b) must appear directly inside a wave.while");
                }
            } else if (starts_with(h, "wave.if ") || h == "wave.if") {
                kind = Cf::If;
                const size_t close = h.find(')');
                const bool head_ok = starts_with(h, "wave.if (%") && close != std::string_view::npos && close > 10 &&
                                     (close + 1 == h.size() || starts_with(h.substr(close + 1), " -> ("));
                if (!s.has_block || !head_ok) add("ir.control_flow", where, "expected 'wave.if (%cond) [-> (...)] { ... }'");
                if (h.find(" -> (") != std::string_view::npos &&
                    (i + 1 >= body.size() || body[i + 1].head != "wave.else" || !body[i + 1].has_block)) {
                    add("ir.if_else_missing", where, "a value-producing wave.if must be followed by a wave.else block");
                }
            } else if (starts_with(h, "wave.else")) {
                kind = Cf::Else;
                const bool after_if = i > 0 && starts_with(body[i - 1].head, "wave.if ") && body[i - 1].has_block;
                if (h != "wave.else" || !s.has_block || !after_if) {
                    add("ir.control_flow", where, "wave.else { ... } must immediately follow a sibling wave.if block");
                }
            } else if (starts_with(h, "wave.switch ") || h == "wave.switch") {
                kind = Cf::Switch;
                const size_t close = h.find(')');
                const bool head_ok = starts_with(h, "wave.switch (%") && close != std::string_view::npos && close > 14 &&
                                     (close + 1 == h.size() || starts_with(h.substr(close + 1), " -> ("));
                if (!s.has_block || !head_ok) add("ir.control_flow", where, "expected 'wave.switch (%tag) [-> (...)] { wave.case .. }'");
                std::set<int64_t> lits;
                bool has_default = false;
                for (size_t k = 0; k < s.body.size(); ++k) {
                    const std::string_view ch = s.body[k].head;
                    if (ch == "wave.default") {
                        if (has_default || k + 1 != s.body.size()) {
                            add("ir.control_flow", where, "wave.default must appear once, as the last wave.switch arm");
                        }
                        has_default = true;
                    } else if (starts_with(ch, "wave.case ")) {
                        std::string_view lit = trim(ch.substr(10));
                        const bool neg = !lit.empty() && lit.front() == '-';
                        if (neg) lit.remove_prefix(1);
                        const auto v = (lit.size() > 1 && lit.front() == '0') ? std::nullopt : parse_uint(lit);
                        if (!v) {
                            add("ir.control_flow", where, std::format("'{}': wave.case needs an integer literal", ch));
                        } else if (!lits.insert(neg ? -int64_t(*v) : int64_t(*v)).second) {
                            add("ir.switch_case_duplicate", where, std::format("'{}': duplicate wave.case literal", ch));
                        }
                    } else {
                        add("ir.control_flow", where, std::format("'{}': only wave.case / wave.default may appear in wave.switch", ch));
                    }
                    if (!s.body[k].has_block) add("ir.control_flow", where, std::format("'{}' requires a block", ch));
                }
                if (h.find(" -> (") != std::string_view::npos && !has_default) {
                    add("ir.switch_default_missing", where, "a value-producing wave.switch requires wave.default (exhaustiveness)");
                }
            } else if (starts_with(h, "wave.case ") || h == "wave.default") {
                kind = Cf::Case;
                if (parent != Cf::Switch) add("ir.control_flow", where, "wave.case / wave.default must appear directly inside wave.switch");
            }
            self(self, s.body, kind, where0, count, u64_param, param_bound, check_cap_grant);
        }
    };
    if (const Directive* w = ir.find("wave")) {
        if (!w->has_block) add("ir.wave_block", "@wave", "@wave requires a block");
        const auto axiom_u64 = [&](std::string_view n) {
            return std::any_of(res.contract.params.begin(), res.contract.params.end(),
                               [&](const auto& p) { return p.name == n && !p.is_region && p.scalar == ScalarTy::U64; });
        };
        const auto axiom_bound = [&](std::string_view n) { return axiom_size_bound(ir, n); };
        check_body(check_body, w->body, Cf::Top, std::string("@wave"), true, axiom_u64, axiom_bound, true);
        res.contract.local_bytes = local_buf_bytes(w->body, res.contract.types, "@wave", add);
        check_byte_ops(w->body, res.contract.params, "@wave", add);
        check_const_ops(w->body, res.contract.const_pool.get(), res.contract.params, "@wave", add);
        const IrContract& c = res.contract;
        // T-4: loop-free pure @wave bodies are valid straight-line units; loop witnesses are required only when loops exist.
        const bool has_loops = c.wave_loops > 0 || c.while_loops > 0;
        if (w->body.empty()) add("ir.wave_loop_missing", "@wave", "empty @wave body");
        if (c.wave_loops > 0 && c.affine_bounds == 0) add("ir.affine_missing", "@wave", "no proof.affine_bounds witness");
        if (has_loops && c.terminates == 0) add("ir.terminates_missing", "@wave", "no proof.terminates witness");
    }

    // ---- Phase 2.2: @fn <name>(params) -> RetType { proof.stack_bound(B) ... } ------------
    // Compute @fn reachability from @wave so unused imported helpers do not fail ir.cap_ungranted (v0.5.0 D-2).
    std::set<std::string> reachable_fns;
    const bool has_wave_for_reach = ir.find("wave") != nullptr;
    if (has_wave_for_reach) {
        std::map<std::string, const std::vector<Stmt>*> fn_bodies;
        for (const Directive& d : ir.directives) {
            if (d.name != "fn") continue;
            const size_t arrow = d.header.rfind(" -> ");
            auto sig = arrow == std::string::npos ? std::nullopt : parse_call(std::string_view(d.header).substr(0, arrow), true);
            if (sig && !sig->name.empty()) fn_bodies[sig->name] = &d.body;
        }
        std::vector<const std::vector<Stmt>*> work;
        work.push_back(&ir.find("wave")->body);
        auto scan_refs = [&](auto&& self, const std::vector<Stmt>& stmts) -> void {
            auto mark_fn = [&](std::string_view nm) {
                nm = trim(nm);
                if (nm.empty()) return;
                std::string s(nm);
                if (fn_bodies.count(s) && reachable_fns.insert(s).second) work.push_back(fn_bodies[s]);
            };
            for (const Stmt& st : stmts) {
                const std::string_view h = st.head;
                for (std::string_view kw : {"call.direct(", "cap.parallel_for(", "cap.ffi_callback_addr("}) {
                    size_t p = 0;
                    while ((p = h.find(kw, p)) != std::string_view::npos) {
                        size_t s0 = p + kw.size();
                        while (s0 < h.size() && h[s0] == ' ') ++s0;
                        size_t e0 = s0;
                        while (e0 < h.size() && (std::isalnum(static_cast<unsigned char>(h[e0])) || h[e0] == '_')) ++e0;
                        mark_fn(h.substr(s0, e0 - s0));
                        p = e0;
                    }
                }
                if (const size_t ct = h.find("call.table("); ct != std::string_view::npos) {
                    if (const size_t lb = h.find('[', ct), rb = h.find(']', ct); lb != std::string_view::npos && rb != std::string_view::npos && rb > lb) {
                        for (const std::string& item : split_args(h.substr(lb + 1, rb - lb - 1), true)) mark_fn(item);
                    }
                }
                self(self, st.body);
            }
        };
        for (size_t wi = 0; wi < work.size(); ++wi) scan_refs(scan_refs, *work[wi]);
    }
    {
        std::set<std::string> fn_names;
        for (const Directive& d : ir.directives) {
            if (d.name != "fn") continue;
            const std::string where = "@fn " + d.header.substr(0, 48);
            const std::string_view hdr = d.header;
            const size_t arrow = hdr.rfind(" -> ");
            auto sig = arrow == std::string_view::npos ? std::nullopt : parse_call(hdr.substr(0, arrow), true);
            if (!sig || !d.has_block || !d.target.empty()) {
                add("ir.fn_signature", where, "expected '@fn <name>(p:T, ...) -> RetType { proof.stack_bound(B) ... }'");
                continue;
            }
            IrContract::IrFnSpec f;
            f.name = sig->name;
            if (!is_ident(f.name, true)) {
                add("ir.fn_name", where, std::format("@fn name '{}' must match [a-z][a-z0-9_]*", f.name));
            } else if (!fn_names.insert(f.name).second || f.name == res.contract.unit) {
                add("ir.fn_name", where, std::format("@fn name '{}' is not unique in the module", f.name));
            }
            f.ret_type = std::string(trim(hdr.substr(arrow + 4)));
            if (f.ret_type != "void" && !parse_scalar(f.ret_type)) {
                add("ir.fn_ret_type", where,
                    std::format("result type '{}' must be void or a scalar (bool, i8..i64, u8..u64, f32, f64)", f.ret_type));
            }
            unsigned gpr_args = 0, fp_args = 0;
            for (const std::string& p : sig->args) {
                const size_t colon = p.find(':');
                IrContract::IrParamSpec ps;
                ps.name = std::string(trim(std::string_view(p).substr(0, colon == std::string::npos ? p.size() : colon)));
                const std::string_view type = colon == std::string::npos ? std::string_view() : trim(std::string_view(p).substr(colon + 1));
                ps.type_text = std::string(type);
                bool ok = colon != std::string::npos && is_ident(ps.name, false);
                if (ok && (starts_with(type, "region<") || starts_with(type, "region_mut<")) && type.back() == '>') {
                    ps.is_region = true;
                    ps.is_mut = starts_with(type, "region_mut<");
                    const size_t open = type.find('<');
                    const auto targs = split_args(type.substr(open + 1, type.size() - open - 2), true);
                    ok = targs.size() == 2 && !targs[1].empty();
                    if (ok) {
                        ps.elem_type = targs[0];
                        ps.len_expr = targs[1];
                        if (auto st = parse_scalar(targs[0])) {
                            ps.scalar = *st;
                            ps.elem_size = scalar_size(*st);
                            ps.elem_align = scalar_align(*st);
                        } else if (res.contract.types.is_composite(targs[0])) {
                            ps.elem_size = *res.contract.types.sizeof_type(targs[0]);
                            ps.elem_align = std::max<size_t>(1, *res.contract.types.alignof_type(targs[0]));
                        } else {
                            ok = false;
                        }
                    }
                    ++gpr_args;  // region pointer in a GPR
                } else if (auto st = ok ? parse_scalar(type) : std::nullopt) {
                    ps.scalar = *st;
                    if (scalar_is_float(*st)) ++fp_args;
                    else ++gpr_args;
                } else {
                    ok = false;
                }
                if (!ok) {
                    add("ir.fn_param", where,
                        std::format("parameter '{}' must be 'name:T' with T a scalar, region<T, Len> or region_mut<T, Len>", p));
                }
                if (std::any_of(f.params.begin(), f.params.end(), [&](const auto& q) { return q.name == ps.name; })) {
                    add("ir.fn_param", where, std::format("duplicate parameter '{}'", ps.name));
                }
                f.params.push_back(std::move(ps));
            }
            // Phase 4.3: at most 12 parameters (GPR class in rcx, rdx, r8, r9, r11, rsi, rdi, rbx, r12..r15; f32 / f64 in
            // xmm0..xmm11); the frame / non-volatile register discipline of every span is checked by the x86 pass
            if (gpr_args + fp_args > 12) {
                add("ir.fn_abi", where, std::format("@fn passes {} GPR / {} FP arguments (at most 12 parameters: GPR rcx, rdx, r8, r9, "
                                                    "r11, rsi, rdi, rbx, r12..r15 + FP xmm0..xmm11)",
                                                    gpr_args, fp_args));
            }
            size_t bounds = 0;
            for (const Stmt& s : d.body) bounds += starts_with(s.head, "proof.stack_bound(") ? 1 : 0;
            std::optional<uint64_t> b;
            if (!d.body.empty()) {
                if (auto c = parse_call(d.body.front().head); c && c->name == "proof.stack_bound" && c->args.size() == 1) {
                    b = parse_uint(c->args[0]);
                }
            }
            if (bounds != 1 || !b || *b > kFnStackBoundMax) {
                add("ir.fn_stack_bound", where,
                    std::format("the first statement of @fn must be its single proof.stack_bound(<B>) with 0 <= B <= {}", kFnStackBoundMax));
            } else {
                f.stack_bound = uint32_t(*b);
            }
            const auto fn_u64 = [&](std::string_view n) {
                return std::any_of(f.params.begin(), f.params.end(),
                                   [&](const auto& p) { return p.name == n && !p.is_region && p.scalar == ScalarTy::U64; });
            };
            // @fn parameters carry no req proof.size: a helper budget is a constant or a plain parameter.
            const auto fn_bound = [](std::string_view) { return std::optional<uint64_t>{}; };
            const bool fn_cap_check = !has_wave_for_reach || reachable_fns.count(f.name) > 0;
            check_body(check_body, d.body, Cf::Top, where, false, fn_u64, fn_bound, fn_cap_check);
            f.local_bytes = local_buf_bytes(d.body, res.contract.types, where, add);
            check_byte_ops(d.body, f.params, where, add);
            check_const_ops(d.body, res.contract.const_pool.get(), f.params, where, add);
            res.contract.fns.push_back(std::move(f));
        }
    }
    // Phase 4.3: every call.direct names an @fn of this module with exactly its parameter count (the compiler binds
    // arguments positionally; a call whose arity disagrees with the callee signature is rejected here, in the TCB)
    if (!res.contract.fns.empty()) {
        // Phase 4.7B: a region argument names a region parameter or local.buf of the caller with the element type of the callee's
        // parameter, writable if the parameter is, and at least as long: the same length text once the callee's names are bound to
        // the arguments, or a literal length >= the parameter's literal one. An @const table (K bytes, immutable) is a
        // region<u8, K>: any read-only region<u8, M> parameter with M <= K takes it, a region_mut one never.
        struct RegionArg {
            std::string elem, len;
            bool mut = false;
        };
        using Regions = std::map<std::string, RegionArg, std::less<>>;
        const auto squash = [](std::string_view x) {
            std::string o;
            for (char ch : x) {
                if (ch != ' ') o.push_back(ch);
            }
            return o;
        };
        const auto check_region_args = [&](const Call& c, const IrContract::IrFnSpec& f, const Regions& regions, const std::string& where) {
            for (size_t i = 0; i < f.params.size(); ++i) {
                const auto& q = f.params[i];
                const std::string arg(trim(c.args[i + 1]));
                const auto r = regions.find(arg);
                const ConstTable* t = r == regions.end() && res.contract.const_pool ? res.contract.const_pool->find(arg) : nullptr;
                if (!q.is_region) {
                    if (r != regions.end() || t) {
                        add("ir.fn_call_region", where, std::format("argument '{}' is a {}, parameter '{}' is a {}", arg, t ? "table" : "region", q.name, q.type_text));
                    }
                    continue;
                }
                if (r == regions.end() && !t) {
                    add("ir.fn_call_region", where, std::format("argument '{}' for {}:{} is no region of the caller", arg, q.name, q.type_text));
                    continue;
                }
                std::string bound;  // the parameter's length with the callee's parameter names bound to the arguments
                const std::string_view len = q.len_expr;
                for (size_t p = 0; p < len.size();) {
                    size_t e = p;
                    while (e < len.size() && (std::isalnum(static_cast<unsigned char>(len[e])) || len[e] == '_')) ++e;
                    if (e == p) {
                        bound.push_back(len[p++]);
                        continue;
                    }
                    const std::string_view id = len.substr(p, e - p);
                    const auto s = std::find_if(f.params.begin(), f.params.end(), [&](const auto& x) { return !x.is_region && x.name == id; });
                    bound += s == f.params.end() ? std::string(id) : std::string(trim(c.args[size_t(s - f.params.begin()) + 1]));
                    p = e;
                }
                const std::string have = t ? std::to_string(t->size) : r->second.len, elem = t ? "u8" : r->second.elem;
                if (t && q.is_mut) {
                    add("ir.const_mutable", where, std::format("@const table '{}' is immutable, parameter '{}' is region_mut", arg, q.name));
                } else if (q.is_mut && !r->second.mut) {
                    add("ir.fn_call_region", where, std::format("region '{}' is read-only, parameter '{}' is region_mut", arg, q.name));
                }
                if (squash(elem) != squash(q.elem_type)) {
                    add("ir.fn_call_region", where, std::format("'{}' has {} elements, parameter '{}' expects {}", arg, elem, q.name, q.elem_type));
                }
                const auto a = parse_uint(have), b = parse_uint(bound);
                if (squash(have) != squash(bound) && !(a && b && *a >= *b)) {
                    add("ir.fn_call_region", where, std::format("'{}' has length {}, parameter '{}' needs {}", arg, have, q.name, bound));
                }
            }
        };
        const auto check_calls = [&](const auto& self, const std::vector<Stmt>& body, const std::string& where, Regions& regions) -> void {
            for (const Stmt& st : body) {
                if (const size_t lb = st.head.find(" = local.buf<"); lb != std::string::npos) {
                    const std::string_view lhs = std::string_view(st.head).substr(0, lb);
                    const size_t colon = lhs.find(':');
                    const std::string ty = colon == std::string_view::npos ? std::string() : squash(lhs.substr(colon + 1));
                    const size_t comma = ty.rfind(',');
                    if (ty.starts_with("local_mut<") && ty.ends_with(">") && comma != std::string::npos) {
                        regions[std::string(trim(lhs.substr(0, colon)))] = RegionArg{ty.substr(10, comma - 10), ty.substr(comma + 1, ty.size() - comma - 2), true};
                    }
                } else if (const size_t rs = st.head.find(" = region.slice"); rs != std::string::npos) {
                    const std::string_view lhs = std::string_view(st.head).substr(0, rs);
                    const std::string_view rhs = std::string_view(st.head).substr(rs + 3);
                    const size_t colon = lhs.find(':');
                    const std::string ty = colon == std::string_view::npos ? std::string() : squash(lhs.substr(colon + 1));
                    const bool want_mut = starts_with(rhs, "region.slice_mut(");
                    const bool want_ro = starts_with(rhs, "region.slice(");
                    const auto sc = (want_mut || want_ro) ? parse_call(rhs, false) : std::nullopt;
                    const size_t lt_open = ty.find('<'), comma = ty.rfind(',');
                    if (!sc || sc->args.size() != 3 || lt_open == std::string::npos || comma == std::string::npos || !ty.ends_with(">") ||
                        (want_mut && !ty.starts_with("region_mut<")) || (want_ro && !ty.starts_with("region<"))) {
                        add("ir.region_slice", where, std::format("'{}': expected %s:region[_mut]<T, Len> = region.slice[_mut](Parent, %off, Len)", st.head));
                    } else {
                        const std::string elem = ty.substr(lt_open + 1, comma - lt_open - 1);
                        const std::string len_s = ty.substr(comma + 1, ty.size() - comma - 2);
                        const auto len_v = parse_uint(len_s);
                        const auto arg_len = parse_uint(trim(sc->args[2]));
                        const auto pit = regions.find(std::string(trim(sc->args[0])));
                        if (!len_v || !arg_len || *len_v == 0 || *len_v != *arg_len || *len_v > (uint64_t(1) << 32)) {
                            add("ir.region_slice", where, std::format("'{}': slice length must be a matching literal in [1, 2^32]", st.head));
                        } else if (pit == regions.end()) {
                            add("ir.region_slice", where, std::format("'{}': '{}' is not a region of this function", st.head, trim(sc->args[0])));
                        } else if (want_mut && !pit->second.mut) {
                            add("ir.slice_mutable", where, std::format("'{}': cannot create region_mut slice from read-only region '{}'", st.head, trim(sc->args[0])));
                        } else if (squash(pit->second.elem) != squash(elem)) {
                            add("ir.region_slice", where, std::format("'{}': element type {} != parent region element {}", st.head, elem, pit->second.elem));
                        } else {
                            regions[std::string(trim(lhs.substr(0, colon)))] = RegionArg{elem, len_s, want_mut};
                        }
                    }
                }
                const size_t at = st.head.find("call.direct(");
                if (at != std::string::npos) {
                    if (auto c = parse_call(std::string_view(st.head).substr(at)); c && !c->args.empty()) {
                        const std::string_view callee = trim(c->args[0]);
                        const auto it = std::find_if(res.contract.fns.begin(), res.contract.fns.end(), [&](const auto& f) { return f.name == callee; });
                        if (it == res.contract.fns.end()) {
                            add("ir.unknown_callee", where, std::format("call.direct({}): '{}' is not a declared @fn of this unit", callee, callee));
                        } else if (c->args.size() - 1 != it->params.size()) {
                            add("ir.fn_call_arity", where, std::format("call.direct({}): {} argument(s) for {} parameter(s)", callee,
                                                                       c->args.size() - 1, it->params.size()));
                        } else {
                            check_region_args(*c, *it, regions, where + ": " + st.head);
                        }
                    }
                }
                const size_t att = st.head.find("call.table(");
                if (att != std::string::npos) {
                    if (auto c = parse_call(std::string_view(st.head).substr(att)); c && c->args.size() >= 2) {
                        const std::string_view tbl = trim(c->args[1]);
                        if (tbl.size() < 2 || tbl.front() != '[' || tbl.back() != ']') {
                            add("ir.call_table", where, std::format("'{}': expected call.table(%idx, [fn0, ...], args...)", st.head));
                        } else {
                            const auto tnames = split_args(tbl.substr(1, tbl.size() - 2), false);
                            if (tnames.empty() || tnames.size() > 64) {
                                add("ir.call_table", where, std::format("'{}': call.table target list must have 1..64 @fn entries", st.head));
                            } else {
                                const IrContract::IrFnSpec* first = nullptr;
                                bool sig_ok = true;
                                for (const std::string& tn : tnames) {
                                    const IrContract::IrFnSpec* found = nullptr;
                                    for (const auto& f : res.contract.fns) {
                                        if (f.name == tn) {
                                            found = &f;
                                            break;
                                        }
                                    }
                                    if (!found) {
                                        add("ir.call_table", where, std::format("'{}': target '{}' is not a @fn of this @module", st.head, tn));
                                        sig_ok = false;
                                        break;
                                    }
                                    if (!first) {
                                        first = found;
                                    } else {
                                        if (found->ret_type != first->ret_type || found->params.size() != first->params.size()) sig_ok = false;
                                        for (size_t pi = 0; sig_ok && pi < first->params.size(); ++pi) {
                                            if (squash(found->params[pi].type_text) != squash(first->params[pi].type_text)) sig_ok = false;
                                        }
                                        if (!sig_ok) {
                                            add("ir.call_table", where, std::format("'{}': target '{}' signature differs from '{}'", st.head, tn, first->name));
                                            break;
                                        }
                                    }
                                }
                                if (sig_ok && first) {
                                    if (c->args.size() - 2 != first->params.size()) {
                                        add("ir.fn_call_arity", where, std::format("call.table({}): {} argument(s) for {} parameter(s)", first->name,
                                                                                   c->args.size() - 2, first->params.size()));
                                    } else {
                                        Call synth;
                                        synth.name = "call.direct";
                                        synth.args.push_back(first->name);
                                        for (size_t ai = 2; ai < c->args.size(); ++ai) synth.args.push_back(c->args[ai]);
                                        check_region_args(synth, *first, regions, where + ": " + st.head);
                                    }
                                }
                            }
                        }
                    } else {
                        add("ir.call_table", where, std::format("'{}': expected call.table(%idx, [fn0, ...], args...)", st.head));
                    }
                }
                self(self, st.body, where, regions);
            }
        };
        for (const Directive& d : ir.directives) {
            if (d.name != "fn" && d.name != "wave") continue;
            Regions regions;
            const auto f = std::find_if(res.contract.fns.begin(), res.contract.fns.end(), [&](const auto& x) { return x.name == fn_directive_name(d); });
            if (d.name == "fn" && f == res.contract.fns.end()) continue;  // its malformed signature is reported above
            for (const auto& p : d.name == "wave" ? res.contract.params : f->params) {
                if (p.is_region) regions[p.name] = RegionArg{p.elem_type, p.len_expr, p.is_mut};
            }
            check_calls(check_calls, d.body, std::format("@{} {}", d.name, d.header), regions);
        }
    }
    if (res.contract.const_pool) {  // Phase S2: a table name is unique among tables, types, functions and @axiom parameters
        for (const ConstTable& t : res.contract.const_pool->tables) {
            const bool type = res.contract.types.is_composite(t.name) || parse_scalar(t.name).has_value();
            const bool fn = std::any_of(res.contract.fns.begin(), res.contract.fns.end(), [&](const auto& f) { return f.name == t.name; });
            const bool param = std::any_of(res.contract.params.begin(), res.contract.params.end(), [&](const auto& p) { return p.name == t.name; });
            // Phase 4.7B: tables are region arguments, so no @fn parameter may shadow one either
            const bool fparam = std::any_of(res.contract.fns.begin(), res.contract.fns.end(), [&](const auto& f) {
                return std::any_of(f.params.begin(), f.params.end(), [&](const auto& p) { return p.name == t.name; });
            });
            if (type || fn || param || fparam) {
                add("ir.const_duplicate", "@const " + t.name,
                    std::format("'{}' already names {}", t.name, type ? "a type" : fn ? "an @fn" : param ? "an @axiom parameter" : "an @fn parameter"));
            }
        }
    }

    // ---- @silicon[target] ---------------------------------------------------------------
    if (const Directive* si = ir.find("silicon")) {
        res.contract.silicon_target = si->target;
        const SiliconSpec* sspec = lookup_silicon_target(si->target);
        if (!sspec) {
            add("ir.silicon_target", "@silicon",
                std::format("unknown @silicon target '{}' (supported: x86_64.avx2_generic, x86_64.avx2_golden_cove, "
                            "x86_64.avx2_zen4, x86_64.avx512_generic, x86_64.avx512_spr, x86_64.avx512_zen5)",
                            si->target));
        }
        const bool target_supports_evex = sspec && sspec->allow_evex;
        res.contract.dsb_align = sspec ? sspec->default_dsb_align : 64u;
        if (!si->has_block) add("ir.silicon_block", "@silicon", "@silicon requires a block");
        size_t reg_graph = 0, hazard = 0, tmpl = 0, lower = 0, align = 0, spill = 0;
        // Optional canonical structured frame (Phase 1.2). Parsed first: it decides which
        // non-volatile registers abi.reg_graph may name, wherever it appears in the block.
        for (const Stmt& s : si->body) {
            if (!starts_with(s.head, "abi.spill_frame")) continue;
            if (++spill > 1) {
                add("ir.spill_frame", "@silicon", "at most one abi.spill_frame(...) is allowed");
                continue;
            }
            if (is_spill_frame_auto(s.head)) {  // Phase 2.2 compiler-synthesized frame
                if (auto k = parse_spill_frame_auto(s.head)) {
                    res.contract.has_spill_frame = true;
                    res.contract.spill_auto = true;
                    res.contract.spill_max_scratch = *k;
                } else {
                    add("ir.spill_frame", "@silicon: abi.spill_frame", k.error());
                }
                continue;
            }
            if (auto f = parse_spill_frame(s.head)) {
                res.contract.has_spill_frame = true;
                res.contract.spill_save_gprs = f->gprs;
                res.contract.spill_save_xmms = f->xmms;
                res.contract.spill_scratch_bytes = f->scratch;
            } else {
                add("ir.spill_frame", "@silicon: abi.spill_frame", f.error());
            }
        }
        const bool frame = res.contract.has_spill_frame;
        // Non-volatile registers abi.reg_graph may name: those the explicit frame saves, or (auto frame)
        // every Win64 callee-saved GPR except rsp and xmm6..xmm15 -- the TCB checks the actual frame.
        const uint16_t frame_gprs = res.contract.spill_auto ? kSpillSavableGprs : res.contract.spill_save_gprs;
        const uint16_t frame_xmms = res.contract.spill_auto ? kNonvolatileVecs : res.contract.spill_save_xmms;
        size_t call_graph = 0;
        for (const Stmt& s : si->body) {
            if (!starts_with(s.head, "abi.call_graph")) continue;
            if (++call_graph > 1) {
                add("ir.call_graph", "@silicon", "at most one abi.call_graph(...) is allowed");
                continue;
            }
            if (auto g = parse_call_graph(s.head)) {
                res.contract.has_call_graph = true;
                res.contract.call_max_depth = g->first;
                res.contract.call_max_stack_bytes = g->second;
            } else {
                add("ir.call_graph", "@silicon: abi.call_graph", g.error());
            }
        }
        for (const Stmt& s : si->body) {
            if (starts_with(s.head, "abi.reg_graph ")) {
                ++reg_graph;
                collect_declared_regs(s.head, res.contract.allowed_gprs, res.contract.allowed_vecs);
                // in(name=>gpr, ...): which @axiom parameters arrive in Win64 argument registers.
                if (const size_t in = s.head.find(" in("); in != std::string::npos) {
                    const size_t close = s.head.find(')', in);
                    const std::string_view list = close == std::string::npos
                                                      ? std::string_view()
                                                      : std::string_view(s.head).substr(in + 4, close - in - 4);
                    for (const std::string& e : split_args(list, false)) {
                        const size_t arrow = e.find("=>");
                        if (arrow == std::string::npos) continue;
                        const std::string nm(trim(std::string_view(e).substr(0, arrow)));
                        const auto g = parse_gpr_reg(trim(std::string_view(e).substr(arrow + 2)));
                        if (!g) continue;
                        if (nm == "ctx") res.contract.ctx_gpr = int8_t(*g);
                        else if (nm == "rodata") res.contract.rodata_gpr = int8_t(*g);
                        else {
                            for (auto& ps : res.contract.params) {
                                if (ps.name == nm) ps.in_gpr = int8_t(*g);
                            }
                        }
                    }
                }
                uint16_t flagged_g = 0, flagged_v = 0;
                for (const std::string& t : ident_tokens(s.head)) {
                    if (t == "win64_nonvolatile") continue;  // the preserve(...) set name
                    if (!is_win64_nonvolatile_name(t)) continue;
                    if (frame) {
                        // Non-volatiles are permitted exactly when the frame saves them; rsp never.
                        const auto g = parse_gpr_reg(t);
                        const auto v = parse_vec_reg(t);
                        if (g && *g != 4 && ((frame_gprs >> *g) & 1u)) continue;
                        if (v && ((frame_xmms >> *v) & 1u)) continue;
                        if (g) flagged_g |= uint16_t(1u << *g);
                        if (v) flagged_v |= uint16_t(1u << *v);
                        add("ir.abi_nonvolatile", "@silicon: abi.reg_graph",
                            std::format("register '{}' is Win64 non-volatile and not saved by abi.spill_frame", t));
                    } else {
                        add("ir.abi_nonvolatile", "@silicon: abi.reg_graph",
                            std::format("register '{}' is Win64 non-volatile; leaf units may only use volatiles", t));
                    }
                }
                if (frame) {
                    // Range-declared registers (e.g. ymm0..ymm15) are checked on the collected masks.
                    const uint16_t bad_g = uint16_t(res.contract.allowed_gprs & kNonvolatileGprs &
                                                    ~(frame_gprs & kSpillSavableGprs) & ~flagged_g);
                    const uint16_t bad_v = uint16_t(res.contract.allowed_vecs & kNonvolatileVecs & ~frame_xmms & ~flagged_v);
                    static constexpr const char* kNames[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                                               "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};
                    for (unsigned r = 0; r < 16; ++r) {
                        if ((bad_g >> r) & 1u) {
                            add("ir.abi_nonvolatile", "@silicon: abi.reg_graph",
                                std::format("register '{}' is Win64 non-volatile and not saved by abi.spill_frame", kNames[r]));
                        }
                        if ((bad_v >> r) & 1u) {
                            add("ir.abi_nonvolatile", "@silicon: abi.reg_graph",
                                std::format("register xmm/ymm{} is Win64 non-volatile and not saved by abi.spill_frame", r));
                        }
                    }
                }
                if (s.head.find("preserve(win64_nonvolatile)") == std::string::npos) {
                    add("ir.abi_preserve", "@silicon: abi.reg_graph", "must declare preserve(win64_nonvolatile)");
                }
            } else if (starts_with(s.head, "proof.hazard_free(")) {
                ++hazard;
                auto c = parse_call(s.head);
                static constexpr std::string_view kBaseRequired[] = {"no_syscall", "no_rowhammer",
                                                                     "no_indirect_branch", "vzeroupper_before_ret", "wx_cfi"};
                for (auto r : kBaseRequired) {
                    if (!c || std::find(c->args.begin(), c->args.end(), r) == c->args.end()) {
                        add("ir.hazard_free", "@silicon: proof.hazard_free",
                            std::format("missing hazard obligation '{}'", r));
                    }
                }
                const bool has_no_evex = c && std::find(c->args.begin(), c->args.end(), "no_evex") != c->args.end();
                const bool has_evex_512f = c && std::find(c->args.begin(), c->args.end(), "evex_avx512f") != c->args.end();
                if (!target_supports_evex) {
                    if (!has_no_evex) {
                        add("ir.hazard_free", "@silicon: proof.hazard_free",
                            "missing hazard obligation 'no_evex'");
                    }
                    if (has_evex_512f) {
                        add("ir.hazard_free", "@silicon: proof.hazard_free",
                            std::format("evex_avx512f is forbidden on AVX2 target '{}'", si->target));
                    }
                } else {
                    if (has_no_evex && has_evex_512f) {
                        add("ir.hazard_free", "@silicon: proof.hazard_free",
                            "contradictory hazard obligations: both 'no_evex' and 'evex_avx512f' declared");
                    } else if (!has_no_evex && !has_evex_512f) {
                        add("ir.hazard_free", "@silicon: proof.hazard_free",
                            "AVX-512 target requires either 'evex_avx512f' or 'no_evex' in proof.hazard_free(...)");
                    } else if (has_evex_512f) {
                        res.contract.allow_evex = true;
                    }
                }
            } else if (starts_with(s.head, "uop.template(")) {
                ++tmpl;
                if (auto c = parse_call(s.head); c && c->args.size() == 1) res.contract.uop_template = c->args[0];
                else add("ir.uop_template", "@silicon", "uop.template(<name>) expected");
            } else if (starts_with(s.head, "uop.lower(")) {
                ++lower;
                if (auto c = parse_call(s.head); c && c->args.size() == 1 && c->args[0] == "wave_ssa") {
                    res.contract.lowering = c->args[0];
                } else {
                    add("ir.uop_lower", "@silicon", "uop.lower(wave_ssa) expected");
                }
            } else if (starts_with(s.head, "code.dsb_align(")) {
                ++align;
                auto c = parse_call(s.head);
                if (c && c->args.size() == 1 && c->args[0] == "auto") {
                    res.contract.dsb_align = sspec ? sspec->default_dsb_align : 64u;
                } else {
                    const auto k = (c && c->args.size() == 1) ? parse_uint(c->args[0]) : std::nullopt;
                    if (!k || (*k != 32 && *k != 64)) add("ir.dsb_align", "@silicon", "code.dsb_align(32|64|auto) expected");
                    else res.contract.dsb_align = uint32_t(*k);
                }
            }
        }
        // Fail closed: 512-bit vector types / ops / zmm registers require allow_evex (avx512_* + evex_avx512f).
        if (!res.contract.allow_evex) {
            for (const Stmt& s : si->body) {
                if (starts_with(s.head, "abi.reg_graph ") && s.head.find("zmm") != std::string::npos) {
                    add("ir.avx512_forbidden", "@silicon: abi.reg_graph",
                        "zmm registers require @silicon[x86_64.avx512_*] and proof.hazard_free(..., evex_avx512f, ...)");
                }
            }
            const auto scan_zmm = [&](const auto& self, const std::vector<Stmt>& body, const std::string& where) -> void {
                for (const Stmt& st : body) {
                    if (st.head.find("v<16,f32>") != std::string::npos || st.head.find("v<8,f64>") != std::string::npos ||
                        st.head.find("load.vec<16>") != std::string::npos || st.head.find("store.vec<16>") != std::string::npos ||
                        st.head.find("splat<16,f32>") != std::string::npos || st.head.find("splat<8,f64>") != std::string::npos) {
                        add("ir.avx512_forbidden", where + ": " + st.head,
                            "512-bit AVX-512F vectors require @silicon[x86_64.avx512_*] and proof.hazard_free(..., evex_avx512f, ...)");
                    }
                    self(self, st.body, where);
                }
            };
            for (const Directive& d : ir.directives) {
                if (d.name == "wave") scan_zmm(scan_zmm, d.body, "@wave");
                if (d.name == "fn") scan_zmm(scan_zmm, d.body, "@fn " + fn_directive_name(d));
            }
        }
        if (reg_graph != 1) add("ir.abi_reg_graph", "@silicon", "exactly one abi.reg_graph is required");
        if (hazard != 1) add("ir.hazard_free_missing", "@silicon", "exactly one proof.hazard_free(...) is required");
        // Exactly one lowering: a hand-written template OR the generic @wave SSA compiler.
        if (tmpl + lower != 1) {
            add("ir.uop_template_missing", "@silicon",
                "exactly one of uop.template(<name>) or uop.lower(wave_ssa) is required");
        }
        if (align != 1) add("ir.dsb_align_missing", "@silicon", "exactly one code.dsb_align(...) is required");
    }
    // Phase 2.4: I/O capabilities reach the host through `call __jot_cap_gate`, which needs a 16-byte-aligned
    // rsp at every call site: only a canonical spill frame provides one (watchdog-only units may stay leaves).
    if ((res.contract.granted_caps & kIoCapsMask) != 0 && !res.contract.has_spill_frame) {
        add("ir.cap_spill_frame", "@silicon",
            std::format("@cap.grant({}) performs host I/O through __jot_cap_gate and requires abi.spill_frame(...)",
                        cap_mask_text(res.contract.granted_caps)));
    }
    // Phase 4.1A: a zero-allocation unit holds no blocking / unbounded I/O capability.
    if (res.contract.zero_alloc && (res.contract.granted_caps & ~kRtAllowedCaps) != 0) {
        add("rt.forbidden_cap", "@cap.grant",
            std::format("req proof.zero_alloc() forbids @cap.grant({}): only none, clock, watchdog and the freestanding serial, irq and "
                        "mmio are admissible",
                        cap_mask_text(res.contract.granted_caps & ~kRtAllowedCaps)));
    }
    // Phase 4.7C: cap.last_error() is a gate call that any I/O capability admits; a zero-allocation unit holds clock only and
    // makes no fallible host call whose error it could ask for: it is forbidden there (and under proof.wcet_cycles below).
    if (res.contract.zero_alloc) {
        const auto scan = [&](const auto& self, const std::vector<Stmt>& body, const std::string& where) -> void {
            for (const Stmt& st : body) {
                for (const CapOpUse& u : find_cap_ops(st.head)) {
                    if (u.name == "last_error") {
                        add("rt.forbidden_cap", where + ": " + st.head, "req proof.zero_alloc() forbids cap.last_error()");
                    }
                }
                self(self, st.body, where);
            }
        };
        for (const Directive& d : ir.directives) {
            if (d.name == "wave") scan(scan, d.body, "@wave");
            if (d.name == "fn") scan(scan, d.body, "@fn " + fn_directive_name(d));
        }
    }
    // Phase 4.4.5: a req proof.wcet_cycles(N) unit reaches the gate only for the bounded, non-blocking cap.clock_ns and
    // (Phase 4.9B) the six O(1) HAL operations of hal_op_bounded()
    // (cap.watchdog_poll is a flag load, not a gate call). cap.sleep_ns and every I/O / allocation / thread operation
    // may block or run unboundedly, whatever @cap.grant admits (the TCB checks each `mov ecx, <op>` site as well).
    if (res.contract.wcet_budget != 0) {
        const auto scan = [&](const auto& self, const std::vector<Stmt>& body, const std::string& where) -> void {
            for (const Stmt& st : body) {
                for (const CapOpUse& u : find_cap_ops(st.head)) {
                    const CapOpInfo* o = cap_op_info(std::string_view(u.name));
                    if (u.name != "clock_ns" && u.name != "watchdog_poll" && !(o != nullptr && hal_op_bounded(o->id))) {
                        add("wcet.blocking_cap", where + ": " + st.head,
                            std::format("req proof.wcet_cycles forbids cap.{}: only cap.clock_ns (and cap.watchdog_poll) and the O(1) HAL "
                                        "operations hal_ticks, hal_irq_stats, hal_port_in / out, hal_mmio_read32 / write32 are bounded and "
                                        "non-blocking",
                                        u.name));
                    }
                }
                self(self, st.body, where);
            }
        };
        for (const Directive& d : ir.directives) {
            if (d.name == "wave") scan(scan, d.body, "@wave");
            if (d.name == "fn") scan(scan, d.body, "@fn " + fn_directive_name(d));
        }
    }
    // Helpers are reachable only through verified direct calls: a module with @fn must bound its call graph.
    if (!res.contract.fns.empty() && !res.contract.has_call_graph) {
        add("ir.call_graph_missing", "@silicon",
            "a @module with @fn helpers must declare abi.call_graph(max_depth=<D>, max_stack_bytes=<S>, acyclic=true)");
    }

    {
        IrContract& c = res.contract;
        const auto rs = parse_scalar(c.ret_type);
        c.fp_unit = c.has_higham_gamma || (rs && scalar_is_float(*rs));
        for (const auto& p : c.params) {
            c.fp_unit = c.fp_unit || (p.is_region ? c.types.has_float(p.elem_type) : scalar_is_float(p.scalar));
        }
        // MXCSR governs every floating-point instruction the unit can execute, not only its signature: any
        // @wave / @fn statement that names an f32 / f64 type or value (an SSA type, const.f64, bitcast.u64_f64,
        // v<W,f32>, ...) and any @fn helper with a float parameter, region element or result makes it an FP unit.
        auto names_float = [](std::string_view t) {
            auto alnum = [](char ch) { return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9'); };
            for (std::string_view f : {std::string_view("f32"), std::string_view("f64")}) {
                for (size_t p = t.find(f); p != std::string_view::npos; p = t.find(f, p + 1)) {
                    if ((p == 0 || !alnum(t[p - 1])) && (p + 3 >= t.size() || !alnum(t[p + 3]))) return true;
                }
            }
            return false;
        };
        auto scan = [&](auto&& self, const std::vector<Stmt>& body) -> bool {
            for (const Stmt& st : body) {
                if (names_float(st.head) || self(self, st.body)) return true;
            }
            return false;
        };
        for (const Directive& d : ir.directives) {
            if (d.name == "wave" || d.name == "fn") c.fp_unit = c.fp_unit || scan(scan, d.body);
        }
        for (const auto& f : c.fns) {
            const auto fr = parse_scalar(f.ret_type);
            c.fp_unit = c.fp_unit || (fr && scalar_is_float(*fr));
            for (const auto& p : f.params) {
                c.fp_unit = c.fp_unit || (p.is_region ? c.types.has_float(p.elem_type) : scalar_is_float(p.scalar));
            }
        }
    }
    // Phase 4.3: a local.buf lives in the compiler-synthesized frame of its function: the entry unit needs
    // abi.spill_frame(auto, ..) (every @fn span is an automatic frame)
    if (res.contract.local_bytes != 0 && !(res.contract.has_spill_frame && res.contract.spill_auto)) {
        add("ir.local_buf", "@wave", "local.buf in the @wave requires abi.spill_frame(auto, max_scratch=K)");
    }
    // ---- Phase 4.4B: cap.parallel_for(worker_fn, count, threads, SharedIn, MutOut, extra) -----------------------------
    // Sites in the @wave (the entry owns the regions it hands out) or, Phase 4.7B, in an @fn it calls; the worker a pure @fn of
    // this unit with exactly (begin:u64, end:u64, In:region<T1, N1>, Out:region_mut<T2, N2>, extra:u64) -> u64 and literal N1 / N2; no cap.*
    // (watchdog_poll included) in it or in anything it reaches through call.direct; SharedIn / MutOut two different
    // @axiom regions, MutOut a region_mut, with req region.disjoint(SharedIn, MutOut); worker element types equal and
    // worker extents inside the caller's (when the caller's length is a literal). The table becomes the contract's.
    {
        IrContract& c = res.contract;
        std::map<std::string, const Directive*> fn_dirs;
        for (const Directive& d : ir.directives) {
            if (d.name == "fn") fn_dirs.emplace(fn_directive_name(d), &d);
        }
        const auto fn_spec = [&](std::string_view n) -> const IrContract::IrFnSpec* {
            const auto it = std::find_if(c.fns.begin(), c.fns.end(), [&](const auto& f) { return f.name == n; });
            return it == c.fns.end() ? nullptr : &*it;
        };
        const auto has_cap = [&](const auto& self, const std::vector<Stmt>& body) -> bool {
            for (const Stmt& st : body) {
                if (!find_cap_ops(st.head).empty() || self(self, st.body)) return true;
            }
            return false;
        };
        const auto callees = [&](const auto& self, const std::vector<Stmt>& body, std::vector<std::string>& out) -> void {
            for (const Stmt& st : body) {
                const size_t at = st.head.find("call.direct(");
                if (at != std::string::npos) {
                    if (auto cl = parse_call(std::string_view(st.head).substr(at)); cl && !cl->args.empty()) out.emplace_back(trim(cl->args[0]));
                }
                const size_t att = st.head.find("call.table(");
                if (att != std::string::npos) {
                    if (auto cl = parse_call(std::string_view(st.head).substr(att)); cl && cl->args.size() >= 2) {
                        const std::string_view tbl = trim(cl->args[1]);
                        if (tbl.size() >= 2 && tbl.front() == '[' && tbl.back() == ']') {
                            for (const std::string& tn : split_args(tbl.substr(1, tbl.size() - 2), false)) out.push_back(tn);
                        }
                    }
                }
                self(self, st.body, out);
            }
        };
        // first reason a worker is impure ("" if pure): a cap.* in it or in a function it reaches
        const auto impure = [&](const std::string& root) -> std::string {
            std::set<std::string> seen{root};
            std::vector<std::string> todo{root};
            while (!todo.empty()) {
                const std::string f = todo.back();
                todo.pop_back();
                const auto it = fn_dirs.find(f);
                if (it == fn_dirs.end()) continue;
                if (has_cap(has_cap, it->second->body)) return f;
                std::vector<std::string> next;
                callees(callees, it->second->body, next);
                for (std::string& n : next) {
                    if (seen.insert(n).second) todo.push_back(std::move(n));
                }
            }
            return std::string();
        };
        const auto region_bytes = [](const IrContract::IrParamSpec& p) -> std::optional<uint64_t> {
            const auto n = parse_uint(p.len_expr);
            // Phase 4.4.5: N * sizeof(T) <= 2^40 checked by division first (an @type element can be large: no 64-bit wrap)
            if (!n || p.elem_size == 0 || *n > (uint64_t(1) << 40) / uint64_t(p.elem_size)) return std::nullopt;
            return *n * p.elem_size;
        };
        const auto param = [&](std::string_view n) -> const IrContract::IrParamSpec* {
            const auto it = std::find_if(c.params.begin(), c.params.end(), [&](const auto& q) { return q.name == n; });
            return it == c.params.end() ? nullptr : &*it;
        };
        // ---- Phase 4.4.5: cross-thread write safety (parallel.race_write) ------------------------------------------------
        // Every store into the worker's MutOut (store.scalar / struct.store_* / enum.store) names an element index proven
        // inside the worker's own partition [begin, end): `begin` itself or an SSA value with both facts idx >= begin and
        // idx < end, where the facts come from
        //   * the guards dominating the store: wave.if (%c) bodies and the statements after a wave.cond(%c), %c a
        //     conjunction (bit.and) of cmp.lt(idx, end) / cmp.gt(end, idx) / cmp.ge(idx, begin) / cmp.le(begin, idx);
        //   * induction: wave.while iter(%i = begin | x>=begin, ..) whose every top-level wave.yield passes iadd(%i, 1) after
        //     a wave.cond(%c) with cmp.lt(%i, x) / cmp.gt(x, %i) in its conjunction (%i < x <= 2^64 - 1: %i + 1 never
        //     wraps) gives %i >= begin in its body. Without such a guard the counter could pass 2^64 and restart below begin;
        //     wave.for %i = begin | x>=begin to end step 1 gives both.
        // Only names with exactly one definition carry facts. Vector stores (several elements, possibly past end) into
        // MutOut and MutOut handed to a helper that writes it (transitively) are refused: no helper sees begin / end.
        const auto race = [&](const IrContract::IrFnSpec& w) -> std::string {
            const auto wd = fn_dirs.find(w.name);
            if (wd == fn_dirs.end() || w.params.size() != 5) return std::string();
            const std::string& B = w.params[0].name;
            const std::string& E = w.params[1].name;
            const std::string& O = w.params[3].name;
            const auto store_of = [](std::string_view h) -> std::optional<Call> {
                for (std::string_view k : {"store.scalar(", "store.scalar<", "store.vec<", "store.vec_nt<", "store.masked<",
                                           "struct.store_field(", "struct.store_elem(", "enum.store("}) {
                    if (starts_with(h, k)) {
                        auto c = parse_call(h, true);
                        if (c && c->args.size() >= 2) return c;
                        return Call{std::string(h), {}};
                    }
                }
                return std::nullopt;
            };
            const auto inner = [](std::string_view h, std::string_view open) -> std::optional<std::string_view> {
                const size_t p = h.find(open);
                if (p == std::string_view::npos) return std::nullopt;
                int depth = 0;
                for (size_t k = p + open.size() - 1; k < h.size(); ++k) {
                    if (h[k] == '(') ++depth;
                    else if (h[k] == ')' && --depth == 0) return h.substr(p + open.size(), k - p - open.size());
                }
                return std::nullopt;
            };
            // helper `f` writes its region parameter `k` (directly or through its own callees); unknown: assume it does
            const auto writes_param = [&](const auto& self, const std::string& f, size_t k, int depth) -> bool {
                const IrContract::IrFnSpec* s = fn_spec(f);
                const auto it = fn_dirs.find(f);
                if (depth > 32 || s == nullptr || it == fn_dirs.end() || k >= s->params.size()) return true;
                const std::string& p = s->params[k].name;
                const auto scan = [&](const auto& me, const std::vector<Stmt>& body) -> bool {
                    for (const Stmt& st : body) {
                        if (auto c = store_of(st.head); c && (c->args.empty() || trim(c->args[0]) == p)) return true;
                        if (const size_t at = st.head.find("call.direct("); at != std::string::npos) {
                            const auto cl = parse_call(std::string_view(st.head).substr(at));
                            if (!cl) return true;
                            for (size_t j = 1; j < cl->args.size(); ++j) {
                                if (trim(cl->args[j]) == p && self(self, std::string(trim(cl->args[0])), j - 1, depth + 1)) return true;
                            }
                        }
                        if (me(me, st.body)) return true;
                    }
                    return false;
                };
                return scan(scan, it->second->body);
            };
            // definitions of the worker: "%x:T = rhs", iter bindings, loop / if results, wave.for variables
            std::map<std::string, std::string, std::less<>> defs;
            std::map<std::string, int, std::less<>> count;
            const auto collect = [&](const auto& self, const std::vector<Stmt>& body) -> void {
                for (const Stmt& st : body) {
                    const std::string_view h = st.head;
                    const size_t eq = h.find(" = ");
                    if (!h.empty() && h[0] == '%' && eq != std::string_view::npos) {
                        const std::string_view lhs = h.substr(0, eq);
                        const std::string n(trim(lhs.substr(0, lhs.find(':'))));
                        ++count[n];
                        defs[n] = std::string(trim(h.substr(eq + 3)));
                    }
                    if (starts_with(h, "wave.for ")) {
                        const size_t e = h.find(" = ");
                        if (e != std::string_view::npos) ++count[std::string(trim(h.substr(9, e - 9)))];
                    }
                    for (std::string_view open : {std::string_view("iter("), std::string_view("-> (")}) {
                        if (auto in = inner(h, open)) {
                            for (const std::string& b : split_args(*in, true)) {
                                std::string_view n = trim(b);
                                n = n.substr(0, std::min(n.find(" = "), n.find(':')));
                                ++count[std::string(trim(n))];
                            }
                        }
                    }
                    self(self, st.body);
                }
            };
            collect(collect, wd->second->body);
            const auto unique = [&](std::string_view n) {
                const auto it = count.find(n);
                return it != count.end() && it->second == 1;
            };
            struct Facts {
                std::set<std::string, std::less<>> ge, lt;
            };
            const auto conj = [&](const auto& self, std::string_view c, Facts& f, int depth) -> void {
                c = trim(c);
                const auto it = defs.find(c);
                if (depth > 16 || it == defs.end() || !unique(c)) return;
                const auto cl = parse_call(it->second);
                if (!cl || cl->args.size() != 2) return;
                const std::string a0(trim(cl->args[0])), a1(trim(cl->args[1]));
                if (cl->name == "bit.and") {
                    self(self, a0, f, depth + 1);
                    self(self, a1, f, depth + 1);
                } else if (cl->name == "cmp.lt" && a1 == E) {
                    f.lt.insert(a0);
                } else if (cl->name == "cmp.gt" && a0 == E) {
                    f.lt.insert(a1);
                } else if (cl->name == "cmp.ge" && a1 == B) {
                    f.ge.insert(a0);
                } else if (cl->name == "cmp.le" && a0 == B) {
                    f.ge.insert(a1);
                }
            };
            // the conjunction c holds v < x (or x > v) for some x: v is not the greatest u64
            const auto below = [&](const auto& self, std::string_view c, std::string_view v, int depth) -> bool {
                c = trim(c);
                const auto it = defs.find(c);
                if (depth > 16 || it == defs.end() || !unique(c)) return false;
                const auto cl = parse_call(it->second);
                if (!cl || cl->args.size() != 2) return false;
                if (cl->name == "bit.and") return self(self, cl->args[0], v, depth + 1) || self(self, cl->args[1], v, depth + 1);
                return (cl->name == "cmp.lt" && trim(cl->args[0]) == v) || (cl->name == "cmp.gt" && trim(cl->args[1]) == v);
            };
            const auto ge = [&](const Facts& f, std::string_view x) { return x == B || (unique(x) && f.ge.count(x)); };
            const auto is_succ = [&](std::string_view y, std::string_view v) {  // y = iadd(v, 1) | iadd(1, v)
                const auto it = defs.find(trim(y));
                if (it == defs.end() || !unique(trim(y))) return false;
                const auto cl = parse_call(it->second);
                if (!cl || cl->name != "iadd" || cl->args.size() != 2) return false;
                const std::string_view a0 = trim(cl->args[0]), a1 = trim(cl->args[1]);
                return (a0 == v && a1 == "1") || (a0 == "1" && a1 == v);
            };
            std::string why;
            const auto walk = [&](const auto& self, const std::vector<Stmt>& body, Facts f) -> void {
                for (const Stmt& st : body) {
                    if (!why.empty()) return;
                    const std::string_view h = st.head;
                    if (starts_with(h, "wave.cond(")) {
                        if (auto in = inner(h, "wave.cond(")) conj(conj, *in, f, 0);
                        continue;
                    }
                    if (auto c = store_of(h)) {
                        if (c->args.empty()) {
                            if (h.find(O) != std::string_view::npos) why = std::format("malformed store '{}'", h);
                            continue;
                        }
                        if (trim(c->args[0]) != O) continue;
                        const std::string_view idx = trim(c->args[1]);
                        if (!starts_with(c->name, "store.scalar") && !starts_with(c->name, "struct.store_") && c->name != "enum.store") {
                            why = std::format("'{}' writes several elements of MutOut '{}' (only element stores are partition-checked)", h, O);
                        } else if (!ge(f, idx) || !f.lt.count(idx) || (idx != B && !unique(idx))) {
                            why = std::format("'{}': the MutOut index '{}' is not proven inside the worker's partition [{}, {}) (other threads "
                                              "may write the same element)",
                                              h, idx, B, E);
                        }
                        continue;
                    }
                    if (const size_t at = h.find("call.direct("); at != std::string_view::npos) {
                        if (const auto cl = parse_call(h.substr(at))) {
                            for (size_t j = 1; j < cl->args.size(); ++j) {
                                if (trim(cl->args[j]) == O && writes_param(writes_param, std::string(trim(cl->args[0])), j - 1, 0)) {
                                    why = std::format("'{}' hands MutOut '{}' to a helper that writes it (stores must stay in the worker, "
                                                      "under [{}, {}))",
                                                      h, O, B, E);
                                }
                            }
                        }
                    }
                    Facts g = f;
                    if (starts_with(h, "wave.if")) {
                        if (auto in = inner(h, "(")) conj(conj, *in, g, 0);
                    } else if (starts_with(h, "wave.while")) {
                        if (auto in = inner(h, "iter(")) {
                            const auto binds = split_args(*in, true);
                            for (size_t k = 0; k < binds.size(); ++k) {
                                const size_t e = binds[k].find(" = ");
                                if (e == std::string::npos) continue;
                                const std::string v(trim(std::string_view(binds[k]).substr(0, e)));
                                const std::string_view init = trim(std::string_view(binds[k]).substr(e + 3));
                                if (!unique(v) || !ge(f, init)) continue;
                                bool ok = true, seen = false, bounded = false;
                                for (const Stmt& y : st.body) {
                                    if (starts_with(y.head, "wave.cond(")) {
                                        const auto c = inner(y.head, "wave.cond(");
                                        bounded = bounded || (c && below(below, *c, v, 0));
                                    }
                                    if (!starts_with(y.head, "wave.yield(")) continue;
                                    seen = true;
                                    const auto yc = parse_call(y.head);
                                    ok = ok && bounded && yc && k < yc->args.size() && is_succ(yc->args[k], v);
                                }
                                if (ok && seen) g.ge.insert(v);
                            }
                        }
                    } else if (starts_with(h, "wave.for ")) {
                        const size_t e = h.find(" = "), to = h.find(" to "), sp = h.find(" step ");
                        if (e != std::string_view::npos && to != std::string_view::npos && sp != std::string_view::npos && e < to && to < sp) {
                            const std::string v(trim(h.substr(9, e - 9)));
                            const std::string_view lo = trim(h.substr(e + 3, to - e - 3)), hi = trim(h.substr(to + 4, sp - to - 4));
                            std::string_view step = h.substr(sp + 6);
                            step = trim(step.substr(0, step.find(' ')));
                            if (unique(v) && step == "1") {
                                if (ge(f, lo)) g.ge.insert(v);
                                if (hi == E) g.lt.insert(v);
                            }
                        }
                    }
                    self(self, st.body, g);
                }
            };
            walk(walk, wd->second->body, Facts{});
            return why;
        };
        // Phase 4.7B: SharedIn / MutOut of a site in an @fn are region parameters of that @fn. They are followed through every
        // call.direct that reaches it, up to the @axiom regions the @wave passes: each of these pairs owes what a pair named by a
        // site of the @wave itself owes (two different regions with req region.disjoint). An @fn no @wave path calls has no such
        // evidence and is refused, and so is any argument that is no region parameter on its way (a local.buf). SharedIn may be
        // an @const table: immutable, so no region aliases it.
        const auto is_table = [&](std::string_view n) { return c.const_pool && c.const_pool->find(n) != nullptr; };
        struct Origin {
            std::set<std::vector<std::string>> seen{};
            size_t paths = 0;
            std::string why;  // the first pair without evidence
        };
        const auto origins = [&](const auto& self, const std::string& fn, const std::string& in, const std::string& out, Origin& o, int depth) -> void {
            if (depth > 32) {
                o.why = "the call paths of the helper are too deep";
                return;
            }
            if (!o.seen.insert({fn, in, out}).second) return;
            const IrContract::IrFnSpec* callee = fn_spec(fn);
            const auto index = [&](std::string_view n) {
                const auto it = std::find_if(callee->params.begin(), callee->params.end(), [&](const auto& p) { return p.name == n; });
                return size_t(it - callee->params.begin());
            };
            const auto scan = [&](const auto& me, const std::vector<Stmt>& body, const std::string& caller) -> void {
                for (const Stmt& st : body) {
                    const size_t at = st.head.find("call.direct(");
                    const auto cl = at == std::string::npos ? std::nullopt : parse_call(std::string_view(st.head).substr(at));
                    if (o.why.empty() && cl && !cl->args.empty() && trim(cl->args[0]) == fn && callee && cl->args.size() == callee->params.size() + 1) {
                        const std::string a = is_table(in) ? in : std::string(trim(cl->args[index(in) + 1])), b(trim(cl->args[index(out) + 1]));
                        if (caller.empty()) {
                            ++o.paths;
                            const IrContract::IrParamSpec *pa = param(a), *pb = param(b);
                            if (!pb || !pb->is_region || !pb->is_mut || (!is_table(a) && (!pa || !pa->is_region))) {
                                o.why = std::format("'{}' passes ({}, {}), which are not both @axiom regions", st.head, a, b);
                            } else if (!is_table(a) && (a == b || !c.disjoint_pairs.count({std::min(a, b), std::max(a, b)}))) {
                                o.why = std::format("'{}' requires req region.disjoint({}, {})", st.head, a, b);
                            }
                        } else {
                            const IrContract::IrFnSpec* g = fn_spec(caller);
                            const auto region_param = [&](const std::string& n) {
                                return g && std::any_of(g->params.begin(), g->params.end(), [&](const auto& p) { return p.is_region && p.name == n; });
                            };
                            if (!region_param(b) || (!is_table(a) && !region_param(a))) {
                                o.why = std::format("@fn {}: '{}' passes ({}, {}), which are not both its region parameters", caller, st.head, a, b);
                            } else {
                                self(self, caller, a, b, o, depth + 1);
                            }
                        }
                    }
                    me(me, st.body, caller);
                }
            };
            for (const Directive& d : ir.directives) {
                if (d.name == "wave") scan(scan, d.body, std::string());
                if (d.name == "fn") scan(scan, d.body, fn_directive_name(d));
            }
        };
        bool any = false;
        const auto sites = [&](const auto& self, const std::vector<Stmt>& body, const std::string& where0, const std::string& fn) -> void {
            const bool entry = fn.empty();
            const IrContract::IrFnSpec* owner = entry ? nullptr : fn_spec(fn);
            const auto region_of = [&](std::string_view n) -> const IrContract::IrParamSpec* {
                if (entry) return param(n);
                if (!owner) return nullptr;
                const auto it = std::find_if(owner->params.begin(), owner->params.end(), [&](const auto& q) { return q.name == n; });
                return it == owner->params.end() ? nullptr : &*it;
            };
            for (const Stmt& st : body) {
                for (const auto& a : parallel_for_args(st.head)) {
                    any = true;
                    const std::string where = where0 + ": " + st.head;
                    if (!a || a->size() != 6) continue;  // arity: ir.cap_op
                    const std::string wn(trim((*a)[0]));
                    const IrContract::IrFnSpec* w = fn_spec(wn);
                    if (w == nullptr) {
                        add("ir.parallel_worker", where, std::format("cap.parallel_for: worker '{}' is not an @fn of this unit", wn));
                        continue;
                    }
                    const auto u64p = [](const IrContract::IrParamSpec& p) { return !p.is_region && p.type_text == "u64"; };
                    const bool sig_ok = w->ret_type == "u64" && w->params.size() == 5 && u64p(w->params[0]) && u64p(w->params[1]) &&
                                        w->params[2].is_region && !w->params[2].is_mut && w->params[3].is_region && w->params[3].is_mut &&
                                        u64p(w->params[4]) && region_bytes(w->params[2]) && region_bytes(w->params[3]);
                    if (!sig_ok) {
                        add("ir.parallel_worker", where,
                            std::format("cap.parallel_for: worker '{}' must be (begin:u64, end:u64, In:region<T1, N1>, Out:region_mut<T2, N2>, "
                                        "extra:u64) -> u64 with literal N1, N2 (N * sizeof(T) <= 2^40)",
                                        wn));
                        continue;
                    }
                    if (const std::string f = impure(wn); !f.empty()) {
                        add("ir.parallel_impure", where,
                            std::format("cap.parallel_for: worker '{}' must be pure (@cap.grant(none)), but '{}' performs a cap.* operation", wn, f));
                    }
                    if (const std::string why = race(*w); !why.empty()) {
                        add("parallel.race_write", where, std::format("cap.parallel_for: worker '{}': {}", wn, why));
                    }
                    const std::string in(trim((*a)[3])), out(trim((*a)[4]));
                    IrContract::IrParamSpec table;
                    if (is_table(in)) {
                        table.name = in;
                        table.is_region = true;
                        table.elem_type = "u8";
                        table.elem_size = 1;
                        table.len_expr = std::to_string(c.const_pool->find(in)->size);
                        table.type_text = std::format("region<u8, {}>", table.len_expr);
                    }
                    const IrContract::IrParamSpec *pi = is_table(in) ? &table : region_of(in), *po = region_of(out);
                    if (pi == nullptr || !pi->is_region || po == nullptr || !po->is_region || !po->is_mut || in == out) {
                        add("ir.parallel_region", where,
                            std::format("cap.parallel_for: SharedIn and MutOut must be two different {}, MutOut a region_mut",
                                        entry ? "@axiom regions" : "region parameters of the @fn"));
                        continue;
                    }
                    if (entry) {
                        if (!is_table(in) && !c.disjoint_pairs.count({std::min(in, out), std::max(in, out)})) {
                            add("ir.parallel_alias", where, std::format("cap.parallel_for: requires req region.disjoint({}, {})", in, out));
                        }
                    } else {
                        Origin o;
                        origins(origins, fn, in, out, o, 0);
                        if (o.paths == 0 && o.why.empty()) o.why = "no call from the @wave reaches this @fn";
                        if (!o.why.empty()) {
                            add("ir.parallel_alias", where, std::format("cap.parallel_for: SharedIn and MutOut are not proven disjoint: {}", o.why));
                        }
                    }
                    for (int k = 0; k < 2; ++k) {
                        const IrContract::IrParamSpec& wp = w->params[size_t(2 + k)];
                        const IrContract::IrParamSpec& cp = k == 0 ? *pi : *po;
                        // Phase 4.7.5: the bytes the caller's region is statically known to hold: N * sizeof(T) for a literal extent,
                        // else (an @axiom region with a symbolic extent) its req arena.reserve_va max_bytes, which every call of the
                        // @wave guarantees. A symbolic region without one gives the worker no proven size: refused.
                        std::optional<uint64_t> cb = region_bytes(cp);
                        if (!cb && entry && &cp != &table) {
                            const size_t ix = size_t(&cp - c.params.data());
                            for (const auto& ar : c.arena_reqs) {
                                if (ar.param_index == ix) cb = ar.max_bytes;
                            }
                        }
                        if (wp.elem_type != cp.elem_type || !cb || *cb < *region_bytes(wp)) {
                            add("ir.parallel_region", where,
                                !cb && wp.elem_type == cp.elem_type
                                    ? std::format("cap.parallel_for: {} '{}: {}' has a symbolic extent and no req arena.reserve_va size, so it is "
                                                  "not proven to provide the worker's {} ({}, {} B)",
                                                  k == 0 ? "SharedIn" : "MutOut", cp.name, cp.type_text, wp.name, wp.type_text, *region_bytes(wp))
                                    : std::format("cap.parallel_for: {} '{}: {}' does not provide the worker's {} ({})", k == 0 ? "SharedIn" : "MutOut",
                                                  cp.name, cp.type_text, wp.name, wp.type_text));
                        }
                    }
                }
                self(self, st.body, where0, fn);
            }
        };
        for (const Directive& d : ir.directives) {
            if (d.name == "wave") sites(sites, d.body, "@wave", std::string());
            if (d.name == "fn") sites(sites, d.body, "@fn " + d.header.substr(0, 48), fn_directive_name(d));
        }
        if (any) {
            for (uint32_t k : parallel_worker_fns(ir)) {
                if (k == 0 || k > c.fns.size()) continue;
                const IrContract::IrFnSpec& w = c.fns[k - 1];
                if (w.params.size() != 5) continue;
                const auto ib = region_bytes(w.params[2]), ob = region_bytes(w.params[3]);
                if (ib && ob) c.parallel_workers.push_back(IrContract::ParallelWorker{k, *ib, *ob});
            }
            if (c.parallel_workers.size() > kParallelMaxWorkers) {
                add("ir.parallel_worker", "@wave", std::format("more than {} distinct cap.parallel_for workers", kParallelMaxWorkers));
            }
        }
    }
    // v0.5.0 (P-3): user @fn C ABI callbacks registered by cap.ffi_callback_addr(fn_name)
    {
        auto& c = res.contract;
        const std::vector<uint32_t> cbs = tcb_detail::ffi_callback_fns(ir);
        for (uint32_t k : cbs) {
            if (k == 0 || k > c.fns.size()) continue;
            const IrContract::IrFnSpec& f = c.fns[k - 1];
            bool ok = f.params.size() <= kFfiMaxArgs;
            for (const auto& p : f.params) {
                if (p.is_region) ok = false;
            }
            if (!ok) {
                add("ir.ffi_callback", "@fn " + f.name,
                    std::format("cap.ffi_callback_addr user @fn must take 0..{} scalar parameters", kFfiMaxArgs));
            } else {
                c.ffi_cb_spans.push_back(k);
            }
        }
        if (c.ffi_cb_spans.size() > kFfiUserCbMax) {
            add("ir.ffi_callback", "@wave", std::format("more than {} distinct cap.ffi_callback_addr user @fns", kFfiUserCbMax));
        }
    }
    tcb_detail::check_ensures_contracts(ir, res.contract, D);
    tcb_detail::check_s6_frontend_parity(ir, res.contract, D);
    res.ok = D.empty();
    if (res.ok) mint_contract(res.contract);
    return res;
}

// =====================================================================================
// 2. Independent x86-64 machine-code decoder & hazard filter
// =====================================================================================
enum class Flow : uint8_t { Seq, Jcc, Jmp, Ret };

struct DecodedInst {
    size_t offset = 0;
    size_t length = 0;
    std::string mnemonic;
    bool vex = false;
    bool vex_l = false;        // 256-bit VEX instruction
    bool clears_upper = false; // vzeroupper / vzeroall
    Flow flow = Flow::Seq;
    int64_t target = -1;       // relative branch target (Jcc/Jmp)
};

// Phase 2.2: one function of a multi-function code buffer (entry unit at offset 0, then @fn helpers).
// The frame policy fields are the verifier's INPUT for that function:
//   has_spill_frame = false            volatile-only zero-stack leaf (calls impossible: misaligned rsp)
//   has_spill_frame, spill_auto        canonical frame with actual scratch (F - 16X - pad) <= max_scratch
//   has_spill_frame, !spill_auto       canonical frame exactly saving expected_gprs / expected_xmms with
//                                      frame_bytes == spill_frame_bytes(expected_gprs, expected_xmms, max_scratch)
struct FunctionSpan {
    std::string name;       // entry unit name or @fn name
    uint32_t offset = 0;    // byte offset in the code buffer (entry == 0)
    uint32_t size = 0;      // byte length
    bool has_spill_frame = false;
    bool spill_auto = false;
    uint32_t max_scratch = 0;
    uint16_t expected_gprs = 0;
    uint16_t expected_xmms = 0;
    uint32_t local_bytes = 0;  // Phase 4.3: the local.buf area [16X, 16X + local_bytes) at the bottom of the frame scratch
    bool operator==(const FunctionSpan&) const = default;
};

// Phase 4.1A: what a unit declared, and what the WCET analysis may assume about its arguments. Derived from the IR by
// x64_policy() and digest-bound into the certificate, so reverify_machine_code() repeats exactly the same proof.
struct RtPolicy {
    bool zero_alloc = false;             // req proof.zero_alloc()
    uint64_t wcet_budget = 0;            // req proof.wcet_cycles(N); 0: not declared
    int8_t ctx_gpr = -1;                 // the GPR holding &KernelCtx at entry (-1: none)
    std::array<uint64_t, 16> gpr_max{};  // largest entry value of each GPR (UINT64_MAX: unknown)
    std::vector<uint64_t> arg_max;       // largest KernelCtx::arg[i] (UINT64_MAX: unknown)
    RtPolicy() { gpr_max.fill(UINT64_MAX); }
    bool any() const { return zero_alloc || wcet_budget != 0; }
    bool operator==(const RtPolicy&) const = default;
};

// Phase 4.4B: one row of a unit's read-only parallel worker table (kParallelTable): the worker's FunctionSpan index and
// the extents of the regions it may read / write. The TCB proves the span is a helper from which no call path reaches
// __jot_cap_gate; the runtimes enter fn_spans[span].offset only through this table, indexed by the worker id.
struct ParallelSlot {
    uint32_t span = 0;
    uint64_t in_bytes = 0, out_bytes = 0;
    friend bool operator==(const ParallelSlot&, const ParallelSlot&) = default;
};

struct VerificationCertificate {
    Digest sha256_code{};
    Digest sha256_ir{};
    uint64_t code_size = 0;
    uint64_t inst_count = 0;
    uint16_t used_gprs = 0;
    uint16_t used_vecs = 0;
    bool writes_memory = false;
    // Phase 1.2 canonical structured frame (verify_machine_code(..., allow_spill_frame = true)).
    bool uses_spill_frame = false;
    uint16_t saved_gprs = 0;   // bitmask of callee-saved GPRs pushed by the canonical prologue
    uint16_t saved_xmms = 0;   // bitmask of xmm6..xmm15 saved to [rsp + 16*slot]
    uint32_t frame_bytes = 0;  // `sub rsp, frame_bytes` (0: no sub / add)
    // Phase 2.2: measured scratch of the (entry) frame (spill_scratch_used): the body's [rsp + disp]
    // accesses above the xmm save slots, at least frame_bytes - 16*X - 8. Never counts the 8-byte pad.
    uint32_t scratch_bytes = 0;
    // Phase 2: the unit contains weakly-ordered non-temporal stores (vmovntps); every exit is
    // fenced by sfence (enforced by verify_machine_code).
    bool uses_nt_stores = false;
    // Phase 2.2 (JOT-CERT/5): multi-function buffer + static call graph. A single-function unit verified
    // without abi.call_graph has fn_count == 1, no fn_spans and a zero call graph.
    bool uses_call_graph = false;      // E8 rel32 direct calls were admitted (abi.call_graph)
    uint32_t fn_count = 0;             // functions in the buffer
    uint32_t call_graph_depth = 0;     // worst-case call depth from the entry
    uint32_t call_graph_max_stack = 0; // worst-case stack bytes below the entry's return address
    std::vector<FunctionSpan> fn_spans;  // the verified spans (verifier input, digest-bound)
    uint32_t local_bytes = 0;            // Phase 4.3: local.buf area of a single-function unit (digest-bound when != 0)
    // Measured transitive worst-case stack of each span (stack[i] of the call graph, same order as
    // fn_spans; empty for a single-function unit). Bound per call against each @fn proof.stack_bound.
    std::vector<uint32_t> fn_stack_bytes;
    // Phase 2.4 (JOT-CERT/6): capability lattice and the sealed capability gate.
    uint32_t granted_caps = 0;         // @cap.grant(...) the unit was verified under (verifier input)
    uint32_t used_caps = 0;            // capabilities of every verified `mov ecx, <op>; call __jot_cap_gate` site
    bool uses_cap_gate = false;        // the final span is the canonical 24-byte __jot_cap_gate
    uint32_t cap_gate_offset = 0;      // gate span offset (64-byte aligned; 0 without a gate)
    uint32_t cap_slot_offset = 0;      // its 8-byte sealed pointer slot (= cap_gate_offset + 16 = code_size - 8)
    bool uses_watchdog = false;        // @cap.grant(.. watchdog ..): the unit may poll KernelCtx::watchdog_flag
    // Phase 4.1A: hard real-time facts (digest-bound iff rt.any()).
    RtPolicy rt;                       // req proof.zero_alloc() / req proof.wcet_cycles(N) + argument bounds (verifier input)
    uint64_t wcet_upper_cycles = 0;    // proven upper bound of one invocation (0: not analysed / not derivable)
    // Phase 4.4B: the verified cap.parallel_for worker table (digest-bound iff non-empty)
    std::vector<ParallelSlot> parallel_workers{};
    // v0.5.4 (M-3): audited AVX-512F EVEX instructions verified in this unit (digest-bound iff true)
    bool uses_evex = false;
    bool verified = false;
    std::vector<Diagnostic> diagnostics;
    std::vector<DecodedInst> listing;  // the TCB's own decode (for provenance cross-check)
    Digest cert_digest{};              // SHA-256 binding of all fields above
    // Phase 4.7C (PHASE_4_7_SPEC section C5): how wcet_upper_cycles decomposes, per function (entry first). A non-semantic
    // explanation side table for `jot view --explain`: NOT part of cert_digest and never a verdict input.
    struct WcetLoop {
        int64_t loop_pc = 0;
        uint64_t trip_bound = 0, body_cycles = 0, total_cycles = 0;  // total = trip_bound * body (saturating)
    };
    struct WcetCall {
        int64_t pc = 0;
        size_t inst = 0;     // instruction index within the function
        std::string callee;  // "" until the multi-function analysis names it
        uint64_t cycles = 0;
    };
    struct WcetBreakdown {
        std::string fn;
        uint64_t cycles = 0;
        std::vector<WcetLoop> loops;
        std::vector<WcetCall> callee_breakdown;
    };
    std::vector<WcetBreakdown> wcet_breakdown{};
};

inline constexpr std::string_view kCertSchema = "JOT-CERT/6";

inline Digest compute_cert_digest(const VerificationCertificate& c) {
    Sha256 h;
    h.update(kCertSchema);
    h.update(c.sha256_code);
    h.update(c.sha256_ir);
    h.update_u64(c.code_size);
    h.update_u64(c.inst_count);
    h.update_u32(uint32_t(c.used_gprs) | (uint32_t(c.used_vecs) << 16));
    h.update_u8(c.writes_memory ? 1 : 0);
    h.update_u8(c.uses_spill_frame ? 1 : 0);
    h.update_u32(uint32_t(c.saved_gprs) | (uint32_t(c.saved_xmms) << 16));
    h.update_u32(c.frame_bytes);
    h.update_u32(c.scratch_bytes);
    h.update_u8(c.uses_nt_stores ? 1 : 0);
    h.update_u8(c.uses_call_graph ? 1 : 0);
    h.update_u32(c.fn_count);
    h.update_u32(c.call_graph_depth);
    h.update_u32(c.call_graph_max_stack);
    h.update_u32(static_cast<uint32_t>(c.fn_spans.size()));
    for (const FunctionSpan& s : c.fn_spans) {
        ir_detail::hash_str(h, s.name);
        h.update_u32(s.offset);
        h.update_u32(s.size);
        h.update_u8(uint8_t((s.has_spill_frame ? 1u : 0u) | (s.spill_auto ? 2u : 0u)));
        h.update_u32(s.max_scratch);
        h.update_u32(uint32_t(s.expected_gprs) | (uint32_t(s.expected_xmms) << 16));
    }
    if (c.local_bytes != 0 || std::any_of(c.fn_spans.begin(), c.fn_spans.end(), [](const FunctionSpan& s) { return s.local_bytes != 0; })) {
        h.update(std::string_view("local.buf"));  // Phase 4.3
        h.update_u32(c.local_bytes);
        for (const FunctionSpan& s : c.fn_spans) h.update_u32(s.local_bytes);
    }
    h.update_u32(static_cast<uint32_t>(c.fn_stack_bytes.size()));
    for (uint32_t b : c.fn_stack_bytes) h.update_u32(b);
    // Phase 2.4 capability facts.
    h.update_u32(c.granted_caps);
    h.update_u32(c.used_caps);
    h.update_u8(uint8_t((c.uses_cap_gate ? 1u : 0u) | (c.uses_watchdog ? 2u : 0u)));
    h.update_u32(c.cap_gate_offset);
    h.update_u32(c.cap_slot_offset);
    if (c.rt.any()) {  // Phase 4.1A (absent: the digest of every other unit is unchanged)
        h.update("JOT-RT/1");
        h.update_u8(c.rt.zero_alloc ? 1 : 0);
        h.update_u64(c.rt.wcet_budget);
        h.update_u8(uint8_t(c.rt.ctx_gpr));
        for (uint64_t v : c.rt.gpr_max) h.update_u64(v);
        h.update_u64(c.rt.arg_max.size());
        for (uint64_t v : c.rt.arg_max) h.update_u64(v);
        h.update_u64(c.wcet_upper_cycles);
    }
    if (!c.parallel_workers.empty()) {  // Phase 4.4B (absent: the digest of every other unit is unchanged)
        h.update("JOT-PARALLEL/1");
        h.update_u32(uint32_t(c.parallel_workers.size()));
        for (const ParallelSlot& w : c.parallel_workers) {
            h.update_u32(w.span);
            h.update_u64(w.in_bytes);
            h.update_u64(w.out_bytes);
        }
    }
    if (c.uses_evex) {  // v0.5.4 (M-3) (absent on AVX2 units: zero digest impact)
        h.update("JOT-EVEX512F/1");
        h.update_u8(1);
    }
    h.update_u8(c.verified ? 1 : 0);
    h.update_u32(static_cast<uint32_t>(c.diagnostics.size()));
    for (const Diagnostic& d : c.diagnostics) {
        ir_detail::hash_str(h, d.code);
        ir_detail::hash_str(h, d.where);
        ir_detail::hash_str(h, d.message);
    }
    h.update_u32(static_cast<uint32_t>(c.listing.size()));
    for (const DecodedInst& i : c.listing) {
        h.update_u64(i.offset);
        h.update_u64(i.length);
        ir_detail::hash_str(h, i.mnemonic);
        h.update_u8((i.vex ? 1u : 0u) | (i.vex_l ? 2u : 0u) | (i.clears_upper ? 4u : 0u));
        h.update_u8(static_cast<uint8_t>(i.flow));
        h.update_u64(static_cast<uint64_t>(i.target));
    }
    return h.finish();
}

namespace tcb_detail {

enum class RK : uint8_t { None, Gpr, Vec, Ext };  // Ext: ModRM.reg is an opcode extension
enum class RmReq : uint8_t { Any, RegOnly, MemOnly };
enum class LReq : uint8_t { Any, L0, L1 };
enum class WReq : uint8_t { Any, W0, W1 };

struct VexOp {
    uint8_t map, pp, op;
    LReq l;
    WReq w;
    RK reg, vvvv, rm;
    RmReq rmreq;
    bool imm8;
    bool is4;            // imm8[7:4] names a vector register (vblendv*)
    uint8_t ext_mask;    // allowed /digit set for RK::Ext
    const char* name;
    const char* name_w1; // mnemonic when VEX.W=1 (nullptr: same)
};

using enum RK;
inline constexpr RmReq kAnyRm = RmReq::Any, kRegRm = RmReq::RegOnly, kMemRm = RmReq::MemOnly;
inline constexpr LReq kLany = LReq::Any, kL0 = LReq::L0, kL1 = LReq::L1;
inline constexpr WReq kWany = WReq::Any, kW0 = WReq::W0, kW1 = WReq::W1;

// The complete VEX whitelist (map: 1=0F, 2=0F38, 3=0F3A; pp: 0=none, 1=66, 2=F3, 3=F2).
inline constexpr VexOp kVexOps[] = {
    // ---- map 0F: moves -------------------------------------------------------------
    {1, 0, 0x10, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovups", nullptr},
    {1, 0, 0x11, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovups", nullptr},
    {1, 1, 0x10, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovupd", nullptr},
    {1, 1, 0x11, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovupd", nullptr},
    {1, 0, 0x28, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovaps", nullptr},
    {1, 0, 0x29, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovaps", nullptr},
    {1, 1, 0x28, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovapd", nullptr},
    {1, 1, 0x29, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovapd", nullptr},
    {1, 1, 0x6F, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovdqa", nullptr},
    {1, 1, 0x7F, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovdqa", nullptr},
    // Phase 2: vmovntps m256, ymm (VEX.256.0F.WIG 2B /r; restricted to L=1, W=0, memory destination).
    // Weakly ordered: the sfence-before-every-exit invariant is enforced by verify_machine_code().
    {1, 0, 0x2B, kL1, kW0, Vec, None, Vec, kMemRm, false, false, 0, "vmovntps", nullptr},
    {1, 2, 0x6F, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovdqu", nullptr},
    {1, 2, 0x7F, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vmovdqu", nullptr},
    // vmovss (VEX.LIG.F3.0F.WIG 10/11): register form merges through VEX.vvvv; the memory
    // forms require vvvv=1111b (#UD otherwise) -- enforced in decode_vex().
    {1, 2, 0x10, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmovss", nullptr},
    {1, 2, 0x11, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmovss", nullptr},
    // Phase 2.1: vmovsd (VEX.LIG.F2.0F.WIG 10/11), same register-merge / memory vvvv=1111b rule as vmovss.
    {1, 3, 0x10, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmovsd", nullptr},
    {1, 3, 0x11, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmovsd", nullptr},
    {1, 1, 0x6E, kL0, kWany, Vec, None, Gpr, kAnyRm, false, false, 0, "vmovd", "vmovq"},
    {1, 1, 0x7E, kL0, kWany, Vec, None, Gpr, kAnyRm, false, false, 0, "vmovd", "vmovq"},
    {1, 0, 0x50, kLany, kWany, Gpr, None, Vec, kRegRm, false, false, 0, "vmovmskps", nullptr},
    {1, 1, 0x50, kLany, kWany, Gpr, None, Vec, kRegRm, false, false, 0, "vmovmskpd", nullptr},
    // ---- map 0F: packed / scalar FP arithmetic ---------------------------------------
    {1, 0, 0x51, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vsqrtps", nullptr},
    {1, 1, 0x51, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vsqrtpd", nullptr},
    {1, 2, 0x51, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vsqrtss", nullptr},
    {1, 3, 0x51, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vsqrtsd", nullptr},
    {1, 0, 0x54, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vandps", nullptr},
    {1, 1, 0x54, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vandpd", nullptr},
    {1, 0, 0x55, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vandnps", nullptr},
    {1, 1, 0x55, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vandnpd", nullptr},
    {1, 0, 0x56, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vorps", nullptr},
    {1, 1, 0x56, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vorpd", nullptr},
    {1, 0, 0x57, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vxorps", nullptr},
    {1, 1, 0x57, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vxorpd", nullptr},
    {1, 0, 0x58, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vaddps", nullptr},
    {1, 1, 0x58, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vaddpd", nullptr},
    {1, 2, 0x58, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vaddss", nullptr},
    {1, 3, 0x58, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vaddsd", nullptr},
    {1, 0, 0x59, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmulps", nullptr},
    {1, 1, 0x59, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmulpd", nullptr},
    {1, 2, 0x59, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmulss", nullptr},
    {1, 3, 0x59, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmulsd", nullptr},
    {1, 0, 0x5C, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vsubps", nullptr},
    {1, 1, 0x5C, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vsubpd", nullptr},
    {1, 2, 0x5C, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vsubss", nullptr},
    {1, 3, 0x5C, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vsubsd", nullptr},
    {1, 0, 0x5D, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vminps", nullptr},
    {1, 1, 0x5D, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vminpd", nullptr},
    {1, 2, 0x5D, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vminss", nullptr},
    {1, 3, 0x5D, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vminsd", nullptr},
    {1, 0, 0x5E, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vdivps", nullptr},
    {1, 1, 0x5E, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vdivpd", nullptr},
    {1, 2, 0x5E, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vdivss", nullptr},
    {1, 3, 0x5E, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vdivsd", nullptr},
    {1, 0, 0x5F, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmaxps", nullptr},
    {1, 1, 0x5F, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmaxpd", nullptr},
    {1, 2, 0x5F, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmaxss", nullptr},
    {1, 3, 0x5F, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vmaxsd", nullptr},
    {1, 0, 0x5B, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vcvtdq2ps", nullptr},
    {1, 1, 0x5B, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vcvtps2dq", nullptr},
    {1, 2, 0x5B, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vcvttps2dq", nullptr},
    {1, 0, 0x14, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vunpcklps", nullptr},
    {1, 0, 0x15, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vunpckhps", nullptr},
    {1, 0, 0x2E, kL0, kW0, Vec, None, Vec, kAnyRm, false, false, 0, "vucomiss", nullptr},
    {1, 1, 0x2E, kL0, kW0, Vec, None, Vec, kAnyRm, false, false, 0, "vucomisd", nullptr},
    {1, 0, 0x2F, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vcomiss", nullptr},
    {1, 0, 0xC2, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vcmpps", nullptr},
    {1, 1, 0xC2, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vcmppd", nullptr},
    {1, 2, 0xC2, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vcmpss", nullptr},
    {1, 3, 0xC2, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vcmpsd", nullptr},
    {1, 0, 0xC6, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vshufps", nullptr},
    {1, 1, 0xC6, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vshufpd", nullptr},
    {1, 1, 0x7C, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vhaddpd", nullptr},
    // ---- map 0F: Phase 2.1 scalar conversions (VEX.LIG, restricted to L=0) ---------------
    //   vcvtsi2ss/sd xmm, xmm, r/m32|r/m64 (W selects the GPR / memory width)
    //   vcvtss2sd / vcvtsd2ss xmm, xmm, xmm/m32|m64 (WIG)
    //   vcvttss2si/sd2si r32|r64, xmm/m32|m64 (W selects the destination GPR width)
    {1, 2, 0x2A, kL0, kWany, Vec, Vec, Gpr, kAnyRm, false, false, 0, "vcvtsi2ss", nullptr},
    {1, 3, 0x2A, kL0, kWany, Vec, Vec, Gpr, kAnyRm, false, false, 0, "vcvtsi2sd", nullptr},
    {1, 0, 0x5A, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vcvtps2pd", nullptr},
    {1, 1, 0x5A, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vcvtpd2ps", nullptr},
    {1, 2, 0x5A, kL0, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vcvtss2sd", nullptr},
    {1, 3, 0x5A, kL0, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vcvtsd2ss", nullptr},
    {1, 2, 0x2C, kL0, kWany, Gpr, None, Vec, kAnyRm, false, false, 0, "vcvttss2si", nullptr},
    {1, 3, 0x2C, kL0, kWany, Gpr, None, Vec, kAnyRm, false, false, 0, "vcvttsd2si", nullptr},
    // ---- map 0F: packed integer --------------------------------------------------------
    {1, 1, 0x70, kLany, kWany, Vec, None, Vec, kAnyRm, true, false, 0, "vpshufd", nullptr},
    {1, 1, 0x72, kLany, kWany, Ext, Vec, Vec, kRegRm, true, false, (1u << 2) | (1u << 4) | (1u << 6), "vpsrld/vpsrad/vpslld", nullptr},
    {1, 1, 0x66, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpcmpgtd", nullptr},
    {1, 1, 0x76, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpcmpeqd", nullptr},
    // byte.ascii_mask32 / byte.eq_mask32: VEX.256 byte compare (m256 = 32 B) and byte sign-mask extraction (register
    // source only, GPR destination); vpbroadcastb (map 0F38, below) touches exactly 1 B in its memory form.
    {1, 1, 0x74, kL1, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpcmpeqb", nullptr},
    {1, 1, 0xD7, kL1, kWany, Gpr, None, Vec, kRegRm, false, false, 0, "vpmovmskb", nullptr},
    {1, 1, 0xFE, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpaddd", nullptr},
    // Phase 4.3: iadd / isub of v<4,i64> / v<4,u64>
    {1, 1, 0xD4, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpaddq", nullptr},
    {1, 1, 0xFB, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpsubq", nullptr},
    {1, 1, 0xFA, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpsubd", nullptr},
    {1, 1, 0xDB, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpand", nullptr},
    {1, 1, 0xDF, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpandn", nullptr},
    {1, 1, 0xEB, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpor", nullptr},
    {1, 1, 0xEF, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpxor", nullptr},
    // Phase 3.3 idot.i8x16: the 16 x i16 pair sums vpmaddwd(sxbw(a), sxbw(b)) cannot overflow an i32 lane.
    {1, 1, 0xF5, kL1, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpmaddwd", nullptr},
    // ---- map 0F38 ----------------------------------------------------------------------
    {2, 1, 0x0C, kLany, kW0, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpermilps", nullptr},
    {2, 1, 0x16, kL1, kW0, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpermps", nullptr},
    {2, 1, 0x36, kL1, kW0, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpermd", nullptr},
    {2, 1, 0x18, kLany, kW0, Vec, None, Vec, kAnyRm, false, false, 0, "vbroadcastss", nullptr},
    {2, 1, 0x19, kL1, kW0, Vec, None, Vec, kAnyRm, false, false, 0, "vbroadcastsd", nullptr},
    {2, 1, 0x58, kLany, kW0, Vec, None, Vec, kAnyRm, false, false, 0, "vpbroadcastd", nullptr},
    {2, 1, 0x78, kL1, kW0, Vec, None, Vec, kAnyRm, false, false, 0, "vpbroadcastb", nullptr},
    {2, 1, 0x2C, kLany, kW0, Vec, Vec, Vec, kMemRm, false, false, 0, "vmaskmovps", nullptr},
    {2, 1, 0x2D, kLany, kW0, Vec, Vec, Vec, kMemRm, false, false, 0, "vmaskmovpd", nullptr},
    {2, 1, 0x2E, kLany, kW0, Vec, Vec, Vec, kMemRm, false, false, 0, "vmaskmovps", nullptr},
    {2, 1, 0x2F, kLany, kW0, Vec, Vec, Vec, kMemRm, false, false, 0, "vmaskmovpd", nullptr},
    {2, 1, 0x8C, kLany, kWany, Vec, Vec, Vec, kMemRm, false, false, 0, "vpmaskmovd", "vpmaskmovq"},
    {2, 1, 0x8E, kLany, kWany, Vec, Vec, Vec, kMemRm, false, false, 0, "vpmaskmovd", "vpmaskmovq"},
    {2, 1, 0x31, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vpmovzxbd", nullptr},
    {2, 1, 0x20, kL1, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vpmovsxbw", nullptr},
    {2, 1, 0x21, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vpmovsxbd", nullptr},
    {2, 1, 0x25, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vpmovsxdq", nullptr},
    {2, 1, 0x37, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpcmpgtq", nullptr},
    {2, 1, 0x59, kLany, kW0, Vec, None, Vec, kAnyRm, false, false, 0, "vpbroadcastq", nullptr},
    {2, 1, 0x40, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vpmulld", nullptr},
    {2, 1, 0x1E, kLany, kWany, Vec, None, Vec, kAnyRm, false, false, 0, "vpabsd", nullptr},
    {2, 1, 0x98, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmadd132ps", "vfmadd132pd"},
    {2, 1, 0xA8, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmadd213ps", "vfmadd213pd"},
    {2, 1, 0xB8, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmadd231ps", "vfmadd231pd"},
    {2, 1, 0x99, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmadd132ss", "vfmadd132sd"},
    {2, 1, 0xA9, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmadd213ss", "vfmadd213sd"},
    {2, 1, 0xB9, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmadd231ss", "vfmadd231sd"},
    {2, 1, 0x9A, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmsub132ps", "vfmsub132pd"},
    {2, 1, 0xAA, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmsub213ps", "vfmsub213pd"},
    {2, 1, 0xBA, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfmsub231ps", "vfmsub231pd"},
    {2, 1, 0x9C, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfnmadd132ps", "vfnmadd132pd"},
    {2, 1, 0xAC, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfnmadd213ps", "vfnmadd213pd"},
    {2, 1, 0xBC, kLany, kWany, Vec, Vec, Vec, kAnyRm, false, false, 0, "vfnmadd231ps", "vfnmadd231pd"},
    // ---- map 0F38: BMI1/BMI2 general-purpose ops --------------------------------------
    {2, 0, 0xF2, kL0, kWany, Gpr, Gpr, Gpr, kAnyRm, false, false, 0, "andn", nullptr},
    {2, 0, 0xF5, kL0, kWany, Gpr, Gpr, Gpr, kAnyRm, false, false, 0, "bzhi", nullptr},
    {2, 1, 0xF7, kL0, kWany, Gpr, Gpr, Gpr, kAnyRm, false, false, 0, "shlx", nullptr},
    {2, 2, 0xF7, kL0, kWany, Gpr, Gpr, Gpr, kAnyRm, false, false, 0, "sarx", nullptr},
    {2, 3, 0xF7, kL0, kWany, Gpr, Gpr, Gpr, kAnyRm, false, false, 0, "shrx", nullptr},
    // ---- map 0F3A (all take imm8) -------------------------------------------------------
    {3, 1, 0x04, kLany, kW0, Vec, None, Vec, kAnyRm, true, false, 0, "vpermilps", nullptr},
    {3, 1, 0x06, kL1, kW0, Vec, Vec, Vec, kAnyRm, true, false, 0, "vperm2f128", nullptr},
    {3, 1, 0x0C, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vblendps", nullptr},
    {3, 1, 0x18, kL1, kW0, Vec, Vec, Vec, kAnyRm, true, false, 0, "vinsertf128", nullptr},
    {3, 1, 0x19, kL1, kW0, Vec, None, Vec, kAnyRm, true, false, 0, "vextractf128", nullptr},
    {3, 1, 0x38, kL1, kW0, Vec, Vec, Vec, kAnyRm, true, false, 0, "vinserti128", nullptr},
    {3, 1, 0x39, kL1, kW0, Vec, None, Vec, kAnyRm, true, false, 0, "vextracti128", nullptr},
    {3, 1, 0x46, kL1, kW0, Vec, Vec, Vec, kAnyRm, true, false, 0, "vperm2i128", nullptr},
    {3, 1, 0x00, kL1, kW1, Vec, None, Vec, kAnyRm, true, false, 0, "vpermq", nullptr},
    {3, 1, 0x01, kL1, kW1, Vec, None, Vec, kAnyRm, true, false, 0, "vpermpd", nullptr},
    // Phase 4.3: SSE4.1 rounding (VEX.66.0F3A 08 ps / 09 pd / 0A ss / 0B sd ib). decode_vex admits the imm8 values
    // 0x08..0x0B only: an explicit rounding mode (nearest-even / down / up / toward zero) with the precision exception
    // suppressed -- never the MXCSR-dependent mode (bit 2) or a signalling form.
    {3, 1, 0x08, kLany, kWany, Vec, None, Vec, kAnyRm, true, false, 0, "vroundps", nullptr},
    {3, 1, 0x09, kLany, kWany, Vec, None, Vec, kAnyRm, true, false, 0, "vroundpd", nullptr},
    {3, 1, 0x0A, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vroundss", nullptr},
    {3, 1, 0x0B, kLany, kWany, Vec, Vec, Vec, kAnyRm, true, false, 0, "vroundsd", nullptr},
    {3, 1, 0x4A, kLany, kW0, Vec, Vec, Vec, kAnyRm, true, true, 0, "vblendvps", nullptr},
    {3, 1, 0x4B, kLany, kW0, Vec, Vec, Vec, kAnyRm, true, true, 0, "vblendvpd", nullptr},
};

inline const VexOp* find_vex(uint8_t map, uint8_t pp, uint8_t op) {
    for (const VexOp& v : kVexOps) {
        if (v.map == map && v.pp == pp && v.op == op) return &v;
    }
    return nullptr;
}

inline bool gpr_nonvolatile(unsigned r) {
    return r == 3 || r == 4 || r == 5 || r == 6 || r == 7 || r >= 12;
}
inline bool vec_nonvolatile(unsigned r) { return r >= 6; }

inline constexpr const char* kGpr64[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                           "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};

// Per-instruction operand facts recorded by the decoder (parallel to `insts`; never hashed:
// the frame verifier re-derives everything it needs from the bytes through these).
struct InstInfo {
    uint16_t gprs = 0, vecs = 0;   // register operands (rsp as a memory BASE is not counted here)
    bool writes_mem = false;
    bool has_mem = false;
    bool mem_rsp = false;          // memory operand whose base is rsp
    bool mem_index = false;        // memory operand with an index (GPR or VSIB vector)
    int64_t disp = 0;
    uint32_t access_bytes = 0;     // bytes the memory operand touches (exact for the scalar / GPR forms the
                                   // decoder classifies, otherwise the full vector width: an upper bound)
    bool rsp_reg = false;          // rsp named as a register (non-memory) operand
    bool is_lea = false;
    int8_t stack = 0;              // +1: push r64, -1: pop r64 (spill-frame mode only)
    int8_t stack_reg = -1;
    bool vex = false, L = false;
    bool evex = false, L2 = false;  // v0.5.4 (M-3): audited 512-bit AVX-512F EVEX
    uint8_t map = 0, pp = 0, opc = 0;
    int8_t modrm_reg = -1;         // ModRM.reg incl. REX.R / VEX.R
    uint8_t op = 0;                // legacy primary opcode
    bool two_byte = false, rex_w = false, o66 = false;
    int8_t digit = -1;
    int8_t rm_reg = -1;            // register-form r/m (incl. REX.B / VEX.B)
    bool has_imm = false;
    int64_t imm = 0;               // sign-extended immediate
    bool sfence = false;           // 0F AE F8 (store fence)
    // Phase 2.2
    int8_t cc = -1;                // Jcc condition code (0..15)
    int8_t emb_reg = -1;           // register encoded in the opcode byte (B8+r mov, push / pop, ...)
    int8_t div = -1;               // 6: div r32/r64, 7: idiv r32/r64 (register form; #DE guard checked later)
    bool is_call = false;          // E8 rel32 (call-graph mode only); target in DecodedInst::target
    // Phase 4.1A (WcetAnalyzer)
    uint8_t op2 = 0;               // second opcode byte of a two-byte legacy opcode
    bool rep = false;              // F3 prefix
    int8_t mem_base = -1;          // memory operand [base + idx * 2^scale + disp] (-1: none; rsp: mem_rsp)
    int8_t mem_idx = -1;
    uint8_t mem_scale = 0;
};

// Alignment-faulting VEX moves (#GP on a misaligned address): returns the required alignment, 0 otherwise.
//   map 0F: 28/29 vmovaps|vmovapd (pp 0|1), 2B vmovntps|vmovntpd (pp 0|1), 6F/7F vmovdqa (pp 1), E7 vmovntdq (pp 1)
//   map 0F38: 2A vmovntdqa (pp 1)
inline uint32_t aligned_access_bytes(const InstInfo& x) {
    if ((!x.vex && !x.evex) || !x.has_mem) return 0;
    bool aligned = false;
    if (x.map == 1) {
        aligned = ((x.opc == 0x28 || x.opc == 0x29 || x.opc == 0x2B) && x.pp <= 1) ||
                  ((x.opc == 0x6F || x.opc == 0x7F || x.opc == 0xE7) && x.pp == 1);
    } else if (x.map == 2) {
        aligned = x.opc == 0x2A && x.pp == 1;
    }
    return aligned ? (x.L2 ? 64u : x.L ? 32u : 16u) : 0u;
}

// v0.5.4 (M-3): Strict audited AVX-512F 512-bit EVEX allowlist (ZMM0..ZMM15, unmasked P2=0x48).
struct EvexOp {
    uint8_t map, pp, w, opc;
    const char* name;
    RK vvvv;       // RK::None => vvvv must be 1111b (0); RK::Vec => source vector
    RmReq rmreq;
    bool imm8;
    bool writes_mem;
    uint32_t access_bytes;
    int32_t disp8_scale;
};

inline constexpr EvexOp kEvexOps[] = {
    {1, 0, 0, 0x10, "vmovups",       RK::None, RmReq::Any,     false, false, 64, 64},
    {1, 0, 0, 0x11, "vmovups",       RK::None, RmReq::Any,     false, true,  64, 64},
    {1, 1, 1, 0x10, "vmovupd",       RK::None, RmReq::Any,     false, false, 64, 64},
    {1, 1, 1, 0x11, "vmovupd",       RK::None, RmReq::Any,     false, true,  64, 64},
    {1, 0, 0, 0x28, "vmovaps",       RK::None, RmReq::Any,     false, false, 64, 64},
    {1, 0, 0, 0x29, "vmovaps",       RK::None, RmReq::Any,     false, true,  64, 64},
    {1, 1, 1, 0x28, "vmovapd",       RK::None, RmReq::Any,     false, false, 64, 64},
    {1, 1, 1, 0x29, "vmovapd",       RK::None, RmReq::Any,     false, true,  64, 64},
    {1, 1, 0, 0xEF, "vpxord",        RK::Vec,  RmReq::Any,     false, false, 64, 64},
    {1, 0, 0, 0x51, "vsqrtps",       RK::None, RmReq::Any,     false, false, 64, 64},
    {1, 1, 1, 0x51, "vsqrtpd",       RK::None, RmReq::Any,     false, false, 64, 64},
    {1, 0, 0, 0x58, "vaddps",        RK::Vec,  RmReq::Any,     false, false, 64, 64},
    {1, 1, 1, 0x58, "vaddpd",        RK::Vec,  RmReq::Any,     false, false, 64, 64},
    {1, 0, 0, 0x59, "vmulps",        RK::Vec,  RmReq::Any,     false, false, 64, 64},
    {1, 1, 1, 0x59, "vmulpd",        RK::Vec,  RmReq::Any,     false, false, 64, 64},
    {1, 0, 0, 0x5C, "vsubps",        RK::Vec,  RmReq::Any,     false, false, 64, 64},
    {1, 1, 1, 0x5C, "vsubpd",        RK::Vec,  RmReq::Any,     false, false, 64, 64},
    {1, 0, 0, 0x5D, "vminps",        RK::Vec,  RmReq::Any,     false, false, 64, 64},
    {1, 1, 1, 0x5D, "vminpd",        RK::Vec,  RmReq::Any,     false, false, 64, 64},
    {1, 0, 0, 0x5E, "vdivps",        RK::Vec,  RmReq::Any,     false, false, 64, 64},
    {1, 1, 1, 0x5E, "vdivpd",        RK::Vec,  RmReq::Any,     false, false, 64, 64},
    {1, 0, 0, 0x5F, "vmaxps",        RK::Vec,  RmReq::Any,     false, false, 64, 64},
    {1, 1, 1, 0x5F, "vmaxpd",        RK::Vec,  RmReq::Any,     false, false, 64, 64},
    {2, 1, 0, 0x18, "vbroadcastss",  RK::None, RmReq::Any,     false, false,  4,  4},
    {2, 1, 1, 0x19, "vbroadcastsd",  RK::None, RmReq::Any,     false, false,  8,  8},
    {2, 1, 0, 0xB8, "vfmadd231ps",   RK::Vec,  RmReq::Any,     false, false, 64, 64},
    {2, 1, 1, 0xB8, "vfmadd231pd",   RK::Vec,  RmReq::Any,     false, false, 64, 64},
    {3, 1, 1, 0x1B, "vextractf64x4", RK::None, RmReq::Any,     true,  true,  32, 32},
};

inline const EvexOp* find_evex(uint8_t map, uint8_t pp, uint8_t w, uint8_t opc) noexcept {
    for (const EvexOp& e : kEvexOps) {
        if (e.map == map && e.pp == pp && e.w == w && e.opc == opc) return &e;
    }
    return nullptr;
}

class Decoder {
public:
    // spill = true: canonical structured-frame mode (verify_machine_code(..., true)). push/pop r64
    // decode (their placement is checked by the frame verifier), and non-volatile register
    // references are recorded per instruction instead of being rejected here.
    // base: absolute offset of code[0] in the full buffer (Phase 2.2 per-function decoding; every
    // offset, branch target and diagnostic is reported in absolute buffer coordinates).
    // allow_call: abi.call_graph mode -- E8 rel32 decodes as a direct call (target checked by the caller).
    explicit Decoder(std::span<const uint8_t> code, bool spill = false, size_t base = 0, bool allow_call = false,
                     bool allow_evex = false)
        : code_(code), spill_(spill), allow_call_(allow_call), allow_evex_(allow_evex), base_(base) {}

    std::vector<DecodedInst> insts;
    std::vector<InstInfo> info;
    std::vector<Diagnostic> diags;
    bool fatal = false;
    bool ymm_used = false;
    bool evex_used = false;
    bool writes_mem = false;
    bool nt_stores_used = false;   // vmovntps decoded (weakly-ordered stores: sfence invariant applies)
    uint16_t used_gprs = 0;
    uint16_t used_vecs = 0;

    void run() {
        size_t off = 0;
        while (off < code_.size()) {
            const size_t len = decode_at(off);
            if (len == 0) {
                fatal = true;
                return;
            }
            off += len;
        }
    }

private:
    std::span<const uint8_t> code_;
    bool spill_ = false;
    bool allow_call_ = false;
    bool allow_evex_ = false;
    size_t base_ = 0;

    // Per-instruction scratch state.
    size_t off_ = 0, p_ = 0;
    DecodedInst cur_;
    InstInfo ci_;

    void diag(std::string code, std::string msg) {
        diags.push_back(Diagnostic{std::move(code), std::format("pc=0x{:04x}", off_ + base_), std::move(msg)});
    }
    size_t reject(std::string code, std::string msg) {
        diag(std::move(code), std::move(msg));
        return 0;
    }
    bool avail(size_t k) const { return p_ + k <= code_.size(); }

    void use_gpr(unsigned r) {
        used_gprs |= uint16_t(1u << (r & 15u));
        ci_.gprs |= uint16_t(1u << (r & 15u));
        if ((r & 15u) == 4) ci_.rsp_reg = true;
        if (!spill_ && gpr_nonvolatile(r)) {
            diag("abi.nonvolatile_reg",
                 std::format("{}: references Win64 non-volatile register {}", cur_.mnemonic, kGpr64[r & 15]));
        }
    }
    // Memory base register: rsp here is a frame access (checked by the frame verifier).
    void use_base(unsigned r) {
        used_gprs |= uint16_t(1u << (r & 15u));
        if ((r & 15u) == 4) ci_.mem_rsp = true;
        else {
            ci_.gprs |= uint16_t(1u << (r & 15u));
            ci_.mem_base = int8_t(r & 15u);
        }
        if (!spill_ && gpr_nonvolatile(r)) {
            diag("abi.nonvolatile_reg",
                 std::format("{}: references Win64 non-volatile register {}", cur_.mnemonic, kGpr64[r & 15]));
        }
    }
    void use_vec(unsigned r) {
        used_vecs |= uint16_t(1u << (r & 15u));
        ci_.vecs |= uint16_t(1u << (r & 15u));
        if (!spill_ && vec_nonvolatile(r)) {
            diag("abi.nonvolatile_reg",
                 std::format("{}: references Win64 non-volatile register xmm/ymm{}", cur_.mnemonic, r));
        }
    }

    struct ModRM {
        uint8_t mod = 0, reg = 0, rm = 0;
        bool is_mem = false;
    };

    // Decodes ModRM/SIB/displacement. Records base/index (and rm register) usage.
    // Returns false (with a diagnostic) on truncation or forbidden forms.
    bool modrm(ModRM& m, unsigned R, unsigned X, unsigned B, RK rm_kind, RmReq req, int32_t disp8_scale = 1) {
        if (!avail(1)) return reject_b("decode.truncated", "truncated ModRM");
        const uint8_t b = code_[p_++];
        m.mod = uint8_t(b >> 6);
        m.reg = uint8_t(((b >> 3) & 7) | (R << 3));
        m.rm = uint8_t(b & 7);
        m.is_mem = (m.mod != 3);
        if (!m.is_mem) {
            if (req == RmReq::MemOnly) return reject_b("decode.ud", std::format("{}: register form is #UD", cur_.mnemonic));
            const unsigned r = m.rm | (B << 3);
            ci_.rm_reg = int8_t(r);
            if (rm_kind == RK::Vec) use_vec(r);
            else use_gpr(r);
            return true;
        }
        if (req == RmReq::RegOnly) return reject_b("decode.ud", std::format("{}: memory form is #UD", cur_.mnemonic));
        ci_.has_mem = true;
        size_t disp = (m.mod == 1) ? 1 : (m.mod == 2) ? 4 : 0;
        if (m.rm == 4) {
            if (!avail(1)) return reject_b("decode.truncated", "truncated SIB");
            const uint8_t sib = code_[p_++];
            const unsigned base = sib & 7u;
            const unsigned index = ((sib >> 3) & 7u) | (X << 3);
            if (index != 4) {  // index field 100b without REX.X means "no index"
                use_gpr(index);
                ci_.mem_index = true;
                ci_.mem_idx = int8_t(index);
                ci_.mem_scale = uint8_t(sib >> 6);
            }
            if (base == 5 && m.mod == 0) disp = 4;  // [index*s + disp32], no base
            else use_base(base | (B << 3));
        } else if (m.rm == 5 && m.mod == 0) {
            diag("decode.rip_relative",
                 std::format("{}: RIP-relative operand (data must never live inside a code unit)", cur_.mnemonic));
            disp = 4;
        } else {
            use_base(m.rm | (B << 3));
        }
        if (!avail(disp)) return reject_b("decode.truncated", "truncated displacement");
        ci_.disp = disp == 1 ? read_disp(1) * int64_t(disp8_scale) : read_disp(disp);
        p_ += disp;
        return true;
    }
    int64_t read_disp(size_t n) const {
        if (n == 1) return static_cast<int8_t>(code_[p_]);
        if (n == 4) {
            return static_cast<int32_t>(uint32_t(code_[p_]) | (uint32_t(code_[p_ + 1]) << 8) | (uint32_t(code_[p_ + 2]) << 16) |
                                        (uint32_t(code_[p_ + 3]) << 24));
        }
        return 0;
    }
    bool reject_b(std::string code, std::string msg) {
        diag(std::move(code), std::move(msg));
        return false;
    }

    // VSIB ModRM/SIB/displacement (vgatherdps). Separate from modrm(): here SIB.index names a
    // VECTOR register (index 100b is xmm4/ymm4, never "no index"), and every form is checked:
    //   * ModRM.mod != 3 and ModRM.rm == 100b (a SIB byte is mandatory)        else #UD
    //   * vsib = SIB.index | VEX.X << 3 is always a vector-register use (>= 6: Win64 non-volatile)
    //   * mod == 0 with SIB.base == 101b (no base, absolute disp32) is rejected: every gather
    //     must be relative to a verified base GPR
    bool modrm_vsib(ModRM& m, unsigned R, unsigned X, unsigned B, unsigned& vsib_idx) {
        if (!avail(1)) return reject_b("decode.truncated", "truncated ModRM");
        const uint8_t b = code_[p_++];
        m.mod = uint8_t(b >> 6);
        m.reg = uint8_t(((b >> 3) & 7) | (R << 3));
        m.rm = uint8_t(b & 7);
        m.is_mem = (m.mod != 3);
        if (m.mod == 3 || m.rm != 4) {
            return reject_b("decode.ud",
                            std::format("#UD: {} requires a VSIB memory operand (ModRM.mod != 11b, ModRM.rm == 100b)", cur_.mnemonic));
        }
        if (!avail(1)) return reject_b("decode.truncated", "truncated VSIB byte");
        const uint8_t sib = code_[p_++];
        vsib_idx = ((sib >> 3) & 7u) | (X << 3);
        use_vec(vsib_idx);
        ci_.has_mem = true;
        ci_.mem_index = true;
        const unsigned base = sib & 7u;
        if (m.mod == 0 && base == 5) {
            return reject_b("decode.vsib_no_base",
                            std::format("{}: VSIB without a base register (absolute disp32) is outside the verified subset", cur_.mnemonic));
        }
        use_base(base | (B << 3));
        const size_t disp = (m.mod == 1) ? 1 : (m.mod == 2) ? 4 : 0;
        if (!avail(disp)) return reject_b("decode.truncated", "truncated displacement");
        ci_.disp = read_disp(disp);
        p_ += disp;
        return true;
    }

    // vgatherdps (VEX.128/256.66.0F38.W0 92 /r): dst = ModRM.reg, mask = VEX.vvvv, index = VSIB.
    size_t decode_vgatherdps(unsigned R, unsigned X, unsigned B, unsigned W, unsigned vvvv) {
        cur_.mnemonic = "vgatherdps";
        if (W) return reject("decode.vex_unknown", "VEX.W=1 (vgatherdpd) is outside the verified AVX2 subset");
        ModRM m;
        unsigned vsib = 0;
        if (!modrm_vsib(m, R, X, B, vsib)) return 0;
        if (m.reg == vvvv || m.reg == vsib || vvvv == vsib) {
            return reject("decode.ud", "#UD: vgatherdps requires dst != mask != index");
        }
        use_vec(m.reg);
        use_vec(vvvv);
        if (cur_.vex_l) ymm_used = true;
        return finish();
    }

    size_t finish() {
        cur_.length = p_ - off_;
        if (cur_.length > 15) return reject("decode.too_long", "instruction exceeds 15 bytes");
        if (ci_.has_mem && ci_.access_bytes == 0) ci_.access_bytes = ci_.vex ? (ci_.L ? 32u : 16u) : 8u;  // upper bound
        insts.push_back(cur_);
        info.push_back(ci_);
        return cur_.length;
    }

    bool read_rel(size_t size) {
        if (!avail(size)) return reject_b("decode.truncated", "truncated branch displacement");
        int64_t rel = 0;
        if (size == 1) rel = static_cast<int8_t>(code_[p_]);
        else rel = static_cast<int32_t>(uint32_t(code_[p_]) | (uint32_t(code_[p_ + 1]) << 8) |
                                        (uint32_t(code_[p_ + 2]) << 16) | (uint32_t(code_[p_ + 3]) << 24));
        p_ += size;
        cur_.target = static_cast<int64_t>(base_ + p_) + rel;
        return true;
    }

    bool skip_imm(size_t size) {
        if (!avail(size)) return reject_b("decode.truncated", "truncated immediate");
        uint64_t v = 0;
        for (size_t i = 0; i < size; ++i) v |= uint64_t(code_[p_ + i]) << (8 * i);
        ci_.has_imm = true;
        ci_.imm = size == 1 ? int64_t(int8_t(v)) : size == 2 ? int64_t(int16_t(v)) : size == 4 ? int64_t(int32_t(uint32_t(v))) : int64_t(v);
        p_ += size;
        return true;
    }

    size_t decode_at(size_t off) {
        off_ = off;
        p_ = off;
        cur_ = DecodedInst{};
        ci_ = InstInfo{};
        cur_.offset = off + base_;
        bool o66 = false, f2 = false, f3 = false;
        size_t npfx = 0;
        while (p_ < code_.size()) {
            const uint8_t b = code_[p_];
            if (b == 0x66) {
                if (o66) return reject("decode.prefix", "duplicate 66 prefix");
                o66 = true;
            } else if (b == 0xF2) {
                if (f2) return reject("decode.prefix", "duplicate F2 prefix");
                f2 = true;
            } else if (b == 0xF3) {
                if (f3) return reject("decode.prefix", "duplicate F3 prefix");
                f3 = true;
            } else if (b == 0xF0) {
                return reject("decode.prefix", "LOCK prefix is outside the verified subset");
            } else if (b == 0x26 || b == 0x2E || b == 0x36 || b == 0x3E || b == 0x64 || b == 0x65) {
                return reject("decode.prefix", "segment-override prefix is outside the verified subset");
            } else if (b == 0x67) {
                return reject("decode.prefix", "address-size prefix is outside the verified subset");
            } else {
                break;
            }
            ++p_;
            ++npfx;
        }
        if (f2 && f3) return reject("decode.prefix", "conflicting F2/F3 prefixes");
        if (p_ >= code_.size()) return reject("decode.truncated", "instruction truncated after prefixes");
        uint8_t rex = 0;
        if ((code_[p_] & 0xF0) == 0x40) {
            rex = code_[p_++];
            if (p_ >= code_.size()) return reject("decode.truncated", "instruction truncated after REX");
        }
        const uint8_t op = code_[p_];
        if (op == 0x62) {
            if (!allow_evex_) {
                return reject("hazard.evex", "EVEX (0x62) encoding: AVX-512 is forbidden without @silicon[x86_64.avx512_*] + evex_avx512f");
            }
            if (npfx != 0 || rex != 0) return reject("decode.evex", "#UD: legacy or REX prefix before EVEX");
            return decode_evex();
        }
        if ((op & 0xF0) == 0x40) return reject("decode.rex", "REX prefix must immediately precede the opcode (double REX)");
        if (rex && (op == 0x66 || op == 0xF2 || op == 0xF3 || op == 0xF0)) {
            return reject("decode.rex", "legacy prefix after REX (REX must immediately precede the opcode)");
        }
        if (op == 0xC4 || op == 0xC5) {
            if (npfx != 0 || rex != 0) return reject("decode.vex", "#UD: legacy or REX prefix before VEX");
            return decode_vex();
        }
        return decode_legacy(rex, o66, f2, f3);
    }

    // Memory operand width of a VEX instruction of the verified subset. Scalar (m32 / m64), GPR and
    // broadcast-source forms are exact; every other form touches at most the full vector (16 / 32 B).
    static uint32_t vex_access_bytes(unsigned map, unsigned pp, uint8_t opc, unsigned W, unsigned L) {
        const uint32_t vec = L ? 32u : 16u;
        if (map == 1) {
            switch (opc) {
                case 0x10: case 0x11: case 0x51: case 0x58: case 0x59: case 0x5C: case 0x5D: case 0x5E: case 0x5F: case 0xC2:
                case 0x2C: case 0x5A:  // vcvttss2si / vcvtss2sd m32, vcvttsd2si / vcvtsd2ss m64
                    return pp == 2 ? 4u : pp == 3 ? 8u : vec;  // F3: ss (m32), F2: sd (m64), LIG
                case 0x2A: return (pp == 2 || pp == 3) ? (W ? 8u : 4u) : vec;  // vcvtsi2ss/sd r/m32 | r/m64
                case 0x2E: case 0x2F: return pp == 0 ? 4u : pp == 1 ? 8u : vec;  // vucomiss m32 / vucomisd m64
                case 0x6E: case 0x7E: return pp == 1 ? (W ? 8u : 4u) : vec;  // vmovd / vmovq
                default: return vec;
            }
        }
        if (map == 2 && pp == 1) {
            switch (opc) {
                case 0x78: return 1u;             // vpbroadcastb m8
                case 0x18: case 0x58: return 4u;  // vbroadcastss / vpbroadcastd m32
                case 0x19: case 0x59: return 8u;  // vbroadcastsd / vpbroadcastq m64
                case 0x20: case 0x25: return L ? 16u : 8u;  // vpmovsxbw / vpmovsxdq m128 / m64
                case 0x99: case 0xA9: case 0xB9: return W ? 8u : 4u;  // scalar FMA
                case 0x21: case 0x31: return L ? 8u : 4u;             // vpmov{s,z}xbd m32 / m64
                default: return vec;
            }
        }
        if (map == 2 && (opc == 0xF2 || opc == 0xF5 || opc == 0xF7)) return W ? 8u : 4u;  // BMI r/m32 / r/m64
        if (map == 3 && pp == 1 && (opc == 0x0A || opc == 0x0B)) return opc == 0x0A ? 4u : 8u;  // vroundss m32 / vroundsd m64
        return vec;
    }

    // ------------------------------------------------------------------------------
    // v0.5.4 (M-3): Audited AVX-512F 512-bit EVEX decoder (ZMM0..ZMM15, unmasked k0, P2=0x48).
    size_t decode_evex() {
        if (!avail(5)) return reject("decode.truncated", "truncated EVEX");
        const uint8_t p0 = code_[p_ + 1];
        const uint8_t p1 = code_[p_ + 2];
        const uint8_t p2 = code_[p_ + 3];
        const uint8_t opc = code_[p_ + 4];
        p_ += 5;
        // Enforce R'=1 (zmm0..15 only), P0[3:2]=00, P1[2]=1, P2=0x48 (z=0, L'L=10 [512b], b=0, V'=1, aaa=000).
        if ((p0 & 0x1Cu) != 0x10u) {
            return reject("hazard.evex", "EVEX uses zmm16..zmm31 or reserved P0 bits outside the audited AVX-512F subset");
        }
        if ((p1 & 0x04u) == 0) return reject("decode.ud", "#UD: EVEX P1[2] must be 1");
        if (p2 != 0x48u) {
            return reject("hazard.evex",
                          std::format("EVEX P2=0x{:02x} uses opmask/SAE/broadcast/zmm16+ or non-512b width outside audited AVX-512F subset", p2));
        }
        const unsigned R = ((p0 >> 7) & 1u) ^ 1u;
        const unsigned X = ((p0 >> 6) & 1u) ^ 1u;
        const unsigned B = ((p0 >> 5) & 1u) ^ 1u;
        const unsigned map = p0 & 3u;
        const unsigned W = (p1 >> 7) & 1u;
        const unsigned vvvv = (~unsigned(p1) >> 3) & 15u;
        const unsigned pp = p1 & 3u;
        if (map < 1 || map > 3) return reject("decode.evex", std::format("EVEX map {} is not defined", map));
        const EvexOp* e = find_evex(uint8_t(map), uint8_t(pp), uint8_t(W), opc);
        if (!e) {
            return reject("decode.evex_unknown",
                          std::format("EVEX map={} pp={} W={} opcode=0x{:02x} is outside the verified AVX-512F subset", map, pp, W, opc));
        }
        cur_.vex = true;
        cur_.vex_l = true;
        cur_.mnemonic = e->name;
        ci_.vex = true;
        ci_.evex = true;
        ci_.L = true;
        ci_.L2 = true;
        ci_.map = uint8_t(map);
        ci_.pp = uint8_t(pp);
        ci_.opc = opc;
        ymm_used = true;
        evex_used = true;
        if (e->vvvv == RK::None && vvvv != 0) {
            return reject("decode.ud", std::format("#UD: {} requires EVEX.vvvv=1111b", cur_.mnemonic));
        }
        ModRM m;
        if (!modrm(m, R, X, B, RK::Vec, e->rmreq, e->disp8_scale)) return 0;
        if (m.is_mem) ci_.access_bytes = e->access_bytes;
        ci_.modrm_reg = int8_t(m.reg);
        if (m.is_mem && e->writes_mem) {
            writes_mem = true;
            ci_.writes_mem = true;
        }
        use_vec(m.reg);
        if (e->vvvv == RK::Vec) use_vec(vvvv);
        if (e->imm8) {
            if (!avail(1)) return reject("decode.truncated", "truncated EVEX imm8");
            const uint8_t ib = code_[p_++];
            if (map == 3 && opc == 0x1B && ib > 1) {
                return reject("decode.evex_unknown", std::format("vextractf64x4 imm8=0x{:02x} must be 0 or 1", ib));
            }
            ci_.has_imm = true;
            ci_.imm = ib;
        }
        return finish();
    }

    // ------------------------------------------------------------------------------
    size_t decode_vex() {
        const uint8_t esc = code_[p_];
        unsigned R = 0, X = 0, B = 0, W = 0, map = 1, vvvv = 0, L = 0, pp = 0;
        cur_.vex = true;
        if (esc == 0xC5) {
            if (!avail(3)) return reject("decode.truncated", "truncated VEX2");
            const uint8_t v1 = code_[p_ + 1];
            R = ((v1 >> 7) & 1u) ^ 1u;
            vvvv = (~unsigned(v1) >> 3) & 15u;
            L = (v1 >> 2) & 1u;
            pp = v1 & 3u;
            p_ += 2;
        } else {
            if (!avail(4)) return reject("decode.truncated", "truncated VEX3");
            const uint8_t v1 = code_[p_ + 1];
            const uint8_t v2 = code_[p_ + 2];
            R = ((v1 >> 7) & 1u) ^ 1u;
            X = ((v1 >> 6) & 1u) ^ 1u;
            B = ((v1 >> 5) & 1u) ^ 1u;
            map = v1 & 0x1Fu;
            W = (v2 >> 7) & 1u;
            vvvv = (~unsigned(v2) >> 3) & 15u;
            L = (v2 >> 2) & 1u;
            pp = v2 & 3u;
            p_ += 3;
            if (map < 1 || map > 3) return reject("decode.vex", std::format("VEX map {} is not defined", map));
        }
        const uint8_t opc = code_[p_++];
        cur_.vex_l = (L == 1);
        ci_.vex = true;
        ci_.L = (L == 1);
        ci_.map = uint8_t(map);
        ci_.pp = uint8_t(pp);
        ci_.opc = opc;
        if (map == 1 && opc == 0x77) {
            if (pp != 0 || vvvv != 0) return reject("decode.ud", "#UD: vzeroupper/vzeroall with pp!=0 or vvvv!=1111b");
            if (L != 0) {
                cur_.mnemonic = "vzeroall";
                return reject("abi.nonvolatile_reg",
                              "vzeroall zeroes Win64 non-volatile xmm6..xmm15; only vzeroupper (VEX.L=0) is allowed");
            }
            cur_.mnemonic = "vzeroupper";
            cur_.clears_upper = true;
            cur_.vex_l = false;  // clears state; never dirties it
            return finish();
        }
        if (map == 2 && pp == 1 && opc == 0x92) return decode_vgatherdps(R, X, B, W, vvvv);
        const VexOp* e = find_vex(uint8_t(map), uint8_t(pp), opc);
        if (!e) {
            return reject("decode.vex_unknown",
                          std::format("VEX map={} pp={} opcode=0x{:02x} is outside the verified AVX2/FMA3 subset", map, pp, opc));
        }
        cur_.mnemonic = (W && e->name_w1) ? e->name_w1 : e->name;
        if ((e->l == LReq::L0 && L) || (e->l == LReq::L1 && !L)) {
            return reject("decode.ud", std::format("#UD: {} with VEX.L={}", cur_.mnemonic, L));
        }
        if ((e->w == WReq::W0 && W) || (e->w == WReq::W1 && !W)) {
            return reject("decode.ud", std::format("#UD: {} with VEX.W={}", cur_.mnemonic, W));
        }
        if (e->vvvv == RK::None && vvvv != 0) {
            return reject("decode.ud", std::format("#UD: {} requires VEX.vvvv=1111b", cur_.mnemonic));
        }
        ModRM m;
        if (!modrm(m, R, X, B, e->rm, e->rmreq)) return 0;
        if (m.is_mem) ci_.access_bytes = vex_access_bytes(map, pp, opc, W, L);
        const bool scalar_move_mem = map == 1 && (pp == 2 || pp == 3) && (opc == 0x10 || opc == 0x11) && m.is_mem;
        if (scalar_move_mem && vvvv != 0) {
            return reject("decode.ud", std::format("#UD: {} memory form requires VEX.vvvv=1111b", cur_.mnemonic));
        }
        // Track VEX memory stores (vmovups/d 0x11, vmovaps/d 0x29, vmovntps 0x2B, vmovdqa/u 0x7F, vmovd/q 0x7E, vmaskmov* 0x2E/2F/8E,
        // vextractf128/vextracti128 map 3 0x19/0x39).
        ci_.modrm_reg = int8_t(m.reg);
        if (m.is_mem && map == 1 && opc == 0x2B) nt_stores_used = true;  // vmovntps (memory-only entry)
        if (m.is_mem && ((map == 1 && (opc == 0x11 || opc == 0x29 || opc == 0x2B || opc == 0x7E || opc == 0x7F)) ||
                         (map == 2 && (opc == 0x2E || opc == 0x2F || opc == 0x8E)) ||
                         (map == 3 && (opc == 0x19 || opc == 0x39)))) {
            writes_mem = true;
            ci_.writes_mem = true;
        }
        if (e->reg == RK::Ext) {
            const unsigned digit = m.reg & 7u;
            if (!((e->ext_mask >> digit) & 1u)) {
                return reject("decode.vex_unknown", std::format("{}: /{} is outside the verified subset", e->name, digit));
            }
            cur_.mnemonic = digit == 2 ? "vpsrld" : digit == 4 ? "vpsrad" : "vpslld";
        } else if (e->reg == RK::Vec) {
            use_vec(m.reg);
        } else {
            use_gpr(m.reg);
        }
        if (e->vvvv == RK::Vec && !scalar_move_mem) use_vec(vvvv);
        if (e->vvvv == RK::Gpr) use_gpr(vvvv);
        if (e->imm8) {
            if (!avail(1)) return reject("decode.truncated", "truncated imm8");
            if (map == 3 && opc >= 0x08 && opc <= 0x0B) {  // Phase 4.3: vround* with an explicit, exception-free mode only
                const uint8_t ri = code_[p_];
                if (ri < 0x08 || ri > 0x0B) {
                    return reject("decode.vex_unknown",
                                  std::format("{} imm8=0x{:02x}: only 0x08..0x0B (explicit rounding, precision exception suppressed)",
                                              cur_.mnemonic, ri));
                }
                if ((opc == 0x0A || opc == 0x0B) && L) return reject("decode.ud", std::format("{} with VEX.L=1", cur_.mnemonic));
            }
            if (e->is4) use_vec(unsigned(code_[p_]) >> 4);
            ++p_;
        }
        if (cur_.vex_l) ymm_used = true;
        return finish();
    }

    // Exact memory operand width of a legacy instruction: r/m8 forms 1, movzx/movsx r/m16 2,
    // movsxd r/m32 4, otherwise operand size (REX.W 8, 66 2, default 4).
    static uint32_t legacy_access_bytes(uint8_t op, uint8_t op2, unsigned W, bool o66) {
        if (op == 0x0F) {
            if (op2 == 0xB6 || op2 == 0xBE || (op2 >= 0x90 && op2 <= 0x9F)) return 1u;  // movzx/movsx r/m8, setcc
            if (op2 == 0xB7 || op2 == 0xBF) return 2u;                                    // movzx/movsx r/m16
        } else {
            const bool byte_alu = op < 0x40 && (op & 7u) <= 2u && (op & 1u) == 0;  // ALU r/m8, r8 / r8, r/m8
            if (byte_alu || op == 0x80 || op == 0x84 || op == 0x86 || op == 0x88 || op == 0x8A || op == 0xC0 ||
                op == 0xC6 || op == 0xD0 || op == 0xD2 || op == 0xF6 || op == 0xFE) {
                return 1u;
            }
            if (op == 0x63) return 4u;  // movsxd r64, r/m32
        }
        return W ? 8u : o66 ? 2u : 4u;
    }

    // ------------------------------------------------------------------------------
    size_t decode_legacy(uint8_t rex, bool o66, bool f2, bool f3) {
        const unsigned W = (rex >> 3) & 1u, R = (rex >> 2) & 1u, X = (rex >> 1) & 1u, B = rex & 1u;
        const size_t immz = (o66 && !W) ? 2 : 4;
        uint8_t op = code_[p_++];
        uint8_t op2 = 0;  // second opcode byte (0F xx)
        ci_.op = op;
        ci_.rex_w = W != 0;
        ci_.o66 = o66;
        ci_.two_byte = (op == 0x0F);
        ci_.rep = f3;
        // Description filled per opcode.
        bool has_modrm = false;
        RK reg_kind = RK::None;
        RmReq rmreq = RmReq::Any;
        uint8_t ext_mask = 0;          // for RK::Ext: allowed /digits
        size_t imm = 0;                // immediate bytes (after ModRM)
        size_t imm_if_ext0 = 0;        // F6/F7: immediate only for /0
        size_t rel = 0;                // relative displacement bytes
        bool allow66 = true, allowF3 = false;
        int embedded = -1;             // register encoded in the opcode
        const char* const* ext_names = nullptr;
        std::string hazard_code, hazard_msg;

        static constexpr const char* kAlu[8] = {"add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"};
        static constexpr const char* kShift[8] = {"rol", "ror", "rcl", "rcr", "shl", "shr", "sal?", "sar"};
        static constexpr const char* kGrp3[8] = {"test", "test?", "not", "neg", "mul", "imul", "div", "idiv"};
        static constexpr const char* kGrp5[8] = {"inc", "dec", "call", "callf", "jmp", "jmpf", "push", "?"};
        static constexpr const char* kMovExt[8] = {"mov", "?", "?", "?", "?", "?", "?", "?"};
        static constexpr const char* kNopExt[8] = {"nop", "?", "?", "?", "?", "?", "?", "?"};
        static constexpr const char* kPrefetch[8] = {"prefetchnta", "prefetcht0", "prefetcht1", "prefetcht2",
                                                     "?", "?", "?", "?"};
        static constexpr const char* kSetExt[8] = {"setcc", "?", "?", "?", "?", "?", "?", "?"};

        auto hazard = [&](const char* code, std::string msg) {
            hazard_code = code;
            hazard_msg = std::move(msg);
        };

        if (op == 0x0F) {
            if (!avail(1)) return reject("decode.truncated", "truncated two-byte opcode");
            op2 = code_[p_++];
            ci_.op2 = op2;
            switch (op2) {
                case 0x05: cur_.mnemonic = "syscall"; hazard("hazard.syscall", "raw syscall forbidden by @cap.grant(none)"); break;
                case 0x34: cur_.mnemonic = "sysenter"; hazard("hazard.syscall", "raw sysenter forbidden by @cap.grant(none)"); break;
                case 0x07: cur_.mnemonic = "sysret"; hazard("hazard.privileged", "privileged sysret"); break;
                case 0x35: cur_.mnemonic = "sysexit"; hazard("hazard.privileged", "privileged sysexit"); break;
                case 0x30: cur_.mnemonic = "wrmsr"; hazard("hazard.privileged", "MSR write (Ring-0 only, never touched)"); break;
                case 0x32: cur_.mnemonic = "rdmsr"; hazard("hazard.privileged", "MSR read (Ring-0 only, never touched)"); break;
                case 0x06: cur_.mnemonic = "clts"; hazard("hazard.privileged", "privileged clts"); break;
                case 0x08: cur_.mnemonic = "invd"; hazard("hazard.privileged", "privileged cache invalidation"); break;
                case 0x09: cur_.mnemonic = "wbinvd"; hazard("hazard.privileged", "privileged cache write-back"); break;
                case 0x0B: cur_.mnemonic = "ud2"; hazard("hazard.trap", "ud2 trap is not allowed in a verified unit"); break;
                case 0x31: cur_.mnemonic = "rdtsc"; hazard("hazard.timer", "timing primitive not permitted in a cap.grant(none) unit"); break;
                case 0xA2: cur_.mnemonic = "cpuid"; hazard("hazard.serializing", "cpuid not permitted in a compute unit"); break;
                case 0x00:
                case 0x01:
                    cur_.mnemonic = op2 == 0 ? "grp6(system)" : "grp7(system)";
                    has_modrm = true;
                    reg_kind = RK::Ext;
                    ext_mask = 0xFF;
                    hazard("hazard.privileged", "system-descriptor / privileged group instruction");
                    break;
                case 0x1F:
                    cur_.mnemonic = "nop";
                    has_modrm = true;
                    reg_kind = RK::Ext;
                    ext_mask = 1u;
                    ext_names = kNopExt;
                    break;
                case 0x18:
                    cur_.mnemonic = "prefetch";
                    has_modrm = true;
                    reg_kind = RK::Ext;
                    ext_mask = 0x0F;
                    ext_names = kPrefetch;
                    rmreq = RmReq::MemOnly;
                    allow66 = false;
                    break;
                case 0xAF: cur_.mnemonic = "imul"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0xB6: cur_.mnemonic = "movzx"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0xB7: cur_.mnemonic = "movzx"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0xBE: cur_.mnemonic = "movsx"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0xBF: cur_.mnemonic = "movsx"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0xB8:
                    if (!f3) return reject("decode.unknown_opcode", "0F B8 without F3 (jmpe) is outside the subset");
                    cur_.mnemonic = "popcnt"; has_modrm = true; reg_kind = RK::Gpr; allowF3 = true;
                    break;
                case 0xBC: cur_.mnemonic = f3 ? "tzcnt" : "bsf"; has_modrm = true; reg_kind = RK::Gpr; allowF3 = true; break;
                case 0xBD: cur_.mnemonic = f3 ? "lzcnt" : "bsr"; has_modrm = true; reg_kind = RK::Gpr; allowF3 = true; break;
                case 0xAE: {
                    // Group 15: needs ModRM to classify.
                    if (!avail(1)) return reject("decode.truncated", "truncated group-15 ModRM");
                    const uint8_t mb = code_[p_];
                    const unsigned mod = mb >> 6, digit = (mb >> 3) & 7u;
                    has_modrm = true;
                    reg_kind = RK::Ext;
                    ext_mask = 0xFF;
                    if (mod == 3) {
                        if (o66 || f2 || f3) return reject("decode.unknown_opcode", "prefixed 0F AE register form is outside the subset");
                        if (digit == 5) cur_.mnemonic = "lfence";
                        else if (digit == 6) cur_.mnemonic = "mfence";
                        else if (digit == 7) {
                            cur_.mnemonic = "sfence";
                            ci_.sfence = (mb & 7u) == 0;  // canonical 0F AE F8 only counts as the fence
                        }
                        else return reject("decode.unknown_opcode", std::format("0F AE /{} register form is outside the subset", digit));
                    } else if (digit == 7) {
                        cur_.mnemonic = o66 ? "clflushopt" : "clflush";
                        hazard("hazard.rowhammer", "cache-line flush is a Rowhammer primitive and is forbidden");
                    } else if (digit == 6 && o66) {
                        cur_.mnemonic = "clwb";
                        hazard("hazard.rowhammer", "cache-line write-back flush is forbidden");
                    } else if ((digit == 2 || digit == 3) && !o66 && !f2 && !f3) {
                        cur_.mnemonic = digit == 2 ? "ldmxcsr" : "stmxcsr";
                        hazard("abi.mxcsr", "MXCSR control bits are Win64 non-volatile; save/restore is not verifiable in the Milestone 0.1 TCB");
                    } else {
                        return reject("decode.unknown_opcode", std::format("0F AE /{} memory form is outside the subset", digit));
                    }
                    allow66 = true;  // only reachable with 66 for clflushopt/clwb (both hazards)
                    break;
                }
                case 0x38:
                case 0x3A:
                    return reject("decode.unknown_opcode", "legacy-SSE three-byte maps are outside the subset (VEX only)");
                default:
                    if (op2 >= 0x40 && op2 <= 0x4F) {
                        cur_.mnemonic = "cmovcc"; has_modrm = true; reg_kind = RK::Gpr;
                    } else if (op2 >= 0x80 && op2 <= 0x8F) {
                        cur_.mnemonic = "jcc"; rel = 4; cur_.flow = Flow::Jcc; allow66 = false; ci_.cc = int8_t(op2 & 15);
                    } else if (op2 >= 0x90 && op2 <= 0x9F) {
                        cur_.mnemonic = "setcc"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 1u; ext_names = kSetExt;
                    } else if (op2 >= 0xC8 && op2 <= 0xCF) {
                        cur_.mnemonic = "bswap"; embedded = (op2 & 7) | int(B << 3); allow66 = false;
                    } else {
                        return reject("decode.unknown_opcode",
                                      std::format("opcode 0F {:02x} is outside the verified subset", op2));
                    }
            }
        } else if (op < 0x40 && (op & 7u) <= 5u) {
            cur_.mnemonic = kAlu[op >> 3];
            switch (op & 7u) {
                case 0: case 1: case 2: case 3: has_modrm = true; reg_kind = RK::Gpr; break;
                case 4: imm = 1; break;
                default: imm = immz; break;
            }
        } else {
            switch (op) {
                case 0x63: cur_.mnemonic = "movsxd"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0x69: cur_.mnemonic = "imul"; has_modrm = true; reg_kind = RK::Gpr; imm = immz; break;
                case 0x6B: cur_.mnemonic = "imul"; has_modrm = true; reg_kind = RK::Gpr; imm = 1; break;
                case 0x80: cur_.mnemonic = "grp1"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0xFF; ext_names = kAlu; imm = 1; break;
                case 0x81: cur_.mnemonic = "grp1"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0xFF; ext_names = kAlu; imm = immz; break;
                case 0x83: cur_.mnemonic = "grp1"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0xFF; ext_names = kAlu; imm = 1; break;
                case 0x84: case 0x85: cur_.mnemonic = "test"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0x86: case 0x87: cur_.mnemonic = "xchg"; has_modrm = true; reg_kind = RK::Gpr; rmreq = RmReq::RegOnly; break;
                case 0x88: case 0x89: case 0x8A: case 0x8B: cur_.mnemonic = "mov"; has_modrm = true; reg_kind = RK::Gpr; break;
                case 0x8D: cur_.mnemonic = "lea"; has_modrm = true; reg_kind = RK::Gpr; rmreq = RmReq::MemOnly; ci_.is_lea = true; break;
                case 0x90:
                    if (f3) { cur_.mnemonic = "pause"; allowF3 = true; }
                    else if (B) { cur_.mnemonic = "xchg"; embedded = 8; }
                    else cur_.mnemonic = "nop";
                    break;
                // 66 98 / 66 99 (operand-size prefix, no REX.W) are the 16-bit cbw / cwd forms.
                case 0x98: cur_.mnemonic = W ? "cdqe" : o66 ? "cbw" : "cwde"; break;
                case 0x99: cur_.mnemonic = W ? "cqo" : o66 ? "cwd" : "cdq"; break;
                case 0xA8: cur_.mnemonic = "test"; imm = 1; break;
                case 0xA9: cur_.mnemonic = "test"; imm = immz; break;
                case 0xC0: case 0xC1: cur_.mnemonic = "shift"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0xBF; ext_names = kShift; imm = 1; break;
                case 0xD0: case 0xD1: case 0xD2: case 0xD3: cur_.mnemonic = "shift"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0xBF; ext_names = kShift; break;
                case 0xC3: cur_.mnemonic = "ret"; cur_.flow = Flow::Ret; allow66 = false; break;
                case 0xC6: cur_.mnemonic = "mov"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 1u; ext_names = kMovExt; imm = 1; break;
                case 0xC7: cur_.mnemonic = "mov"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 1u; ext_names = kMovExt; imm = immz; break;
                case 0xE9: cur_.mnemonic = "jmp"; rel = 4; cur_.flow = Flow::Jmp; allow66 = false; break;
                case 0xEB: cur_.mnemonic = "jmp"; rel = 1; cur_.flow = Flow::Jmp; allow66 = false; break;
                case 0xE8:
                    cur_.mnemonic = "call"; rel = 4; allow66 = false;
                    if (!allow_call_) hazard("abi.call", "call (stack push) is forbidden in a zero-spill leaf unit");
                    else if (rex != 0) hazard("abi.call", "call rel32 must be the canonical 5-byte E8 form (no REX)");
                    else ci_.is_call = true;  // target, rsp alignment and call graph: verify_x64()
                    break;
                // F6/F7 /6,/7 (div / idiv) decode (their length is known) only to be reported as hazard.div_trap.
                case 0xF6: cur_.mnemonic = "grp3"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0xFD; ext_names = kGrp3; imm_if_ext0 = 1; break;
                case 0xF7: cur_.mnemonic = "grp3"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0xFD; ext_names = kGrp3; imm_if_ext0 = immz; break;
                case 0xFE: cur_.mnemonic = "grp4"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0x03; ext_names = kGrp5; break;
                case 0xFF: cur_.mnemonic = "grp5"; has_modrm = true; reg_kind = RK::Ext; ext_mask = 0x7F; ext_names = kGrp5; break;
                // ---- hard hazards (length known: keep decoding to report everything) ----
                case 0xCC: cur_.mnemonic = "int3"; hazard("hazard.int", "software interrupt int3"); break;
                case 0xCD: cur_.mnemonic = "int"; imm = 1; hazard("hazard.int", "software interrupt int imm8"); break;
                case 0xCE: cur_.mnemonic = "into"; hazard("hazard.int", "software interrupt into"); break;
                case 0xF4: cur_.mnemonic = "hlt"; hazard("hazard.privileged", "privileged hlt"); break;
                case 0xFA: cur_.mnemonic = "cli"; hazard("hazard.privileged", "interrupt-flag manipulation (cli)"); break;
                case 0xFB: cur_.mnemonic = "sti"; hazard("hazard.privileged", "interrupt-flag manipulation (sti)"); break;
                case 0xE4: case 0xE5: cur_.mnemonic = "in"; imm = 1; hazard("hazard.io", "port I/O forbidden by @cap.grant(none)"); break;
                case 0xE6: case 0xE7: cur_.mnemonic = "out"; imm = 1; hazard("hazard.io", "port I/O forbidden by @cap.grant(none)"); break;
                case 0xEC: case 0xED: cur_.mnemonic = "in"; hazard("hazard.io", "port I/O forbidden by @cap.grant(none)"); break;
                case 0xEE: case 0xEF: cur_.mnemonic = "out"; hazard("hazard.io", "port I/O forbidden by @cap.grant(none)"); break;
                default:
                    if (op >= 0x70 && op <= 0x7F) {
                        cur_.mnemonic = "jcc"; rel = 1; cur_.flow = Flow::Jcc; allow66 = false; ci_.cc = int8_t(op & 15);
                    } else if (op >= 0x91 && op <= 0x97) {
                        cur_.mnemonic = "xchg"; embedded = (op & 7) | int(B << 3);
                    } else if (op >= 0xB0 && op <= 0xB7) {
                        cur_.mnemonic = "mov"; embedded = (op & 7) | int(B << 3); imm = 1;
                    } else if (op >= 0xB8 && op <= 0xBF) {
                        cur_.mnemonic = "mov"; embedded = (op & 7) | int(B << 3); imm = W ? 8 : immz;
                    } else if (spill_ && op >= 0x50 && op <= 0x5F && (rex == 0 || rex == 0x41) && !o66 && !f2 && !f3) {
                        // Spill-frame mode: push/pop r64 (50+r / 41 50+r, 58+r / 41 58+r). Placement
                        // (canonical prologue / epilogue only) is enforced by the frame verifier.
                        cur_.mnemonic = op < 0x58 ? "push" : "pop";
                        embedded = (op & 7) | int(B << 3);
                        ci_.stack = op < 0x58 ? int8_t(1) : int8_t(-1);
                        ci_.stack_reg = int8_t(embedded);
                        allow66 = false;
                    } else if ((op >= 0x50 && op <= 0x5F) || op == 0x68 || op == 0x6A || op == 0x9C || op == 0x9D ||
                               op == 0xC8 || op == 0xC9) {
                        return reject("abi.stack", std::format("stack instruction (opcode {:02x}) forbidden in a zero-spill leaf unit", op));
                    } else {
                        return reject("decode.unknown_opcode", std::format("opcode {:02x} is outside the verified subset", op));
                    }
            }
        }

        // Prefix legality (strict: anything not meaningful for the opcode is rejected).
        if (f2) return reject("decode.prefix", std::format("F2 prefix not permitted on {}", cur_.mnemonic));
        if (f3 && !allowF3) return reject("decode.prefix", std::format("F3 prefix not permitted on {}", cur_.mnemonic));
        if (o66 && !allow66) return reject("decode.prefix", std::format("66 prefix not permitted on {}", cur_.mnemonic));

        if (embedded >= 0) {
            ci_.emb_reg = int8_t(embedded);
            use_gpr(unsigned(embedded));
        }
        if (has_modrm) {
            ModRM m;
            if (!modrm(m, R, X, B, RK::Gpr, rmreq)) return 0;
            if (m.is_mem) ci_.access_bytes = legacy_access_bytes(op, op2, W, o66);
            if (m.is_mem) {
                const bool legacy_store =
                    (op < 0x40 && (op & 7u) <= 1u && (op >> 3) != 7u) ||  // ALU r/m, r (except cmp)
                    op == 0x80 || op == 0x81 || op == 0x83 || op == 0x88 || op == 0x89 || op == 0xC0 || op == 0xC1 ||
                    op == 0xC6 || op == 0xC7 || op == 0xD0 || op == 0xD1 || op == 0xD2 || op == 0xD3 || op == 0xFE ||
                    op == 0xFF || (op == 0xF6 && (m.reg & 7u) >= 2u && (m.reg & 7u) <= 3u) ||
                    (op == 0xF7 && (m.reg & 7u) >= 2u && (m.reg & 7u) <= 3u) ||
                    (op == 0x0F && op2 >= 0x90 && op2 <= 0x9F);  // setcc m8
                if (legacy_store && !(op == 0x80 || op == 0x81 || op == 0x83 ? (m.reg & 7u) == 7u : false)) {
                    writes_mem = true;
                    ci_.writes_mem = true;
                }
            }
            ci_.modrm_reg = int8_t(m.reg);
            ci_.digit = int8_t(m.reg & 7u);
            if (reg_kind == RK::Gpr) {
                use_gpr(m.reg);
            } else if (reg_kind == RK::Ext) {
                const unsigned digit = m.reg & 7u;
                if (!((ext_mask >> digit) & 1u)) {
                    return reject("decode.unknown_opcode", std::format("{} /{} is outside the verified subset", cur_.mnemonic, digit));
                }
                if (ext_names) cur_.mnemonic = ext_names[digit];
                if (op == 0xFF && (digit == 2 || digit == 3)) {
                    hazard("hazard.indirect_branch", "indirect call (Spectre v2 / CFI): forbidden");
                } else if (op == 0xFF && (digit == 4 || digit == 5)) {
                    hazard("hazard.indirect_branch", "indirect jmp (Spectre v2 / CFI): forbidden");
                } else if (op == 0xFF && digit == 6) {
                    hazard("abi.stack", "push forbidden in a zero-spill leaf unit");
                } else if (op == 0xF7 && (digit == 6 || digit == 7) && !m.is_mem && !o66) {
                    // Phase 2.2: div / idiv r32|r64 is admitted only behind the canonical #DE guard idiom,
                    // checked on the decoded listing (check_div_guards); hazard.div_trap otherwise.
                    ci_.div = int8_t(digit);
                } else if ((op == 0xF6 || op == 0xF7) && (digit == 6 || digit == 7)) {
                    hazard("hazard.div_trap", "raw div / idiv can raise #DE (divide by zero / quotient overflow): forbidden");
                }
                if (imm_if_ext0 && digit == 0) imm = imm_if_ext0;
            }
        }
        if (rel && !read_rel(rel)) return 0;
        if (imm && !skip_imm(imm)) return 0;
        if (!hazard_code.empty()) diag(hazard_code, std::format("{}: {}", cur_.mnemonic, hazard_msg));
        return finish();
    }
};

}  // namespace tcb_detail

namespace tcb_detail {

// Canonical structured-frame verifier (Phase 1.2, PHASE_1_2_SPEC.md section 1.3). Runs on a
// fully decoded, non-fatal listing in spill-frame mode and fills the certificate's frame
// fields. Every instruction is classified as prologue, epilogue or body:
//
//   prologue  [0, prologue_end)        push r64 (callee-saved, strictly ascending)
//                                       sub rsp, frame_bytes        (iff frame_bytes > 0)
//                                       vmovaps [rsp + 16*slot], xmmK (xmm6..15 ascending)
//   epilogue  [epilogue_start, ret]    (vzeroupper) vmovaps xmmK, [rsp + 16*slot] ascending
//             before EVERY ret          add rsp, frame_bytes        (iff frame_bytes > 0)
//                                       pop r64 strictly reverse; ret
//   body      everything else          no stack instructions, rsp never a register operand,
//                                       [rsp + disp] only inside the scratch area, and
//                                       non-volatile registers only if saved by the frame
// private_scratch (abi.spill_frame(auto, ..) and every @fn helper frame): body stores to the verified scratch
// area are the function's own spill slots, not caller-memory writes, so they stay out of writes_memory. The
// explicit Phase 1.2 frame keeps its original classification (every body store is a memory write).
inline void verify_spill_frame(const Decoder& dec, VerificationCertificate& cert, const std::set<int64_t>& targets,
                               bool private_scratch = false, uint32_t local_bytes = 0) {
    const auto& L = cert.listing;
    const auto& I = dec.info;
    const size_t n = L.size();
    auto add = [&](std::string c, size_t k, std::string msg) {
        cert.diagnostics.push_back(Diagnostic{std::move(c), std::format("pc=0x{:04x}", k < n ? L[k].offset : 0), std::move(msg)});
    };
    auto is_rsp_imm = [&](size_t k, unsigned digit) {  // REX.W 83 /digit ib | REX.W 81 /digit id, r/m = rsp
        const InstInfo& x = I[k];
        return !x.vex && !x.two_byte && (x.op == 0x83 || x.op == 0x81) && x.rex_w && !x.o66 && x.digit == int(digit) &&
               x.rm_reg == 4 && !x.has_mem && x.has_imm;
    };
    // [rsp + disp] / xmmK with VEX.128.0F 29 (store) or 28 (load), no index.
    auto is_xmm_frame_move = [&](size_t k, uint8_t opc) {
        const InstInfo& x = I[k];
        return x.vex && x.map == 1 && x.pp == 0 && x.opc == opc && !x.L && x.has_mem && x.mem_rsp && !x.mem_index &&
               x.modrm_reg >= 0;
    };

    // ---- (1) canonical prologue at index 0 -------------------------------------------
    size_t k = 0;
    uint16_t gprs = 0, xmms = 0;
    std::vector<int> pushed, saved_x;
    while (k < n && I[k].stack == 1) {
        const int r = I[k].stack_reg;
        if (r < 0 || !((kSpillSavableGprs >> r) & 1u)) {
            add("abi.spill_prologue", k, std::format("push {}: only Win64 callee-saved rbx, rbp, rsi, rdi, r12..r15 may be saved", kGpr64[r & 15]));
        } else if (!pushed.empty() && r <= pushed.back()) {
            add("abi.spill_prologue", k, std::format("push {}: callee-saved pushes must be distinct and strictly ascending", kGpr64[r & 15]));
        } else {
            gprs |= uint16_t(1u << r);
        }
        pushed.push_back(r);
        ++k;
    }
    const unsigned P = unsigned(pushed.size());
    uint32_t frame = 0;
    if (k < n && is_rsp_imm(k, 5)) {
        const int64_t fb = I[k].imm;
        if (fb <= 0 || fb > int64_t(kSpillMaxFrame) || (8 + 8 * int64_t(P) + fb) % 16 != 0) {
            add("abi.spill_prologue", k,
                std::format("sub rsp, {}: frame must be in (0, {}] with (8 + 8*{} + frame) % 16 == 0", fb, kSpillMaxFrame, P));
        } else {
            frame = uint32_t(fb);
        }
        ++k;
    }
    while (k < n && is_xmm_frame_move(k, 0x29)) {
        const int r = I[k].modrm_reg;
        const int64_t slot = int64_t(saved_x.size());
        if (r < 6 || r > 15 || (!saved_x.empty() && r <= saved_x.back())) {
            add("abi.spill_prologue", k, std::format("vmovaps [rsp], xmm{}: saves must be distinct xmm6..xmm15 in strictly ascending order", r));
        } else if (I[k].disp != 16 * slot || 16 * (slot + 1) > int64_t(frame)) {
            add("abi.spill_prologue", k,
                std::format("vmovaps [rsp+{}], xmm{}: save slot {} must be at [rsp+{}] inside the {}-byte frame", I[k].disp, r, slot, 16 * slot, frame));
        } else {
            xmms |= uint16_t(1u << r);
        }
        saved_x.push_back(r);
        ++k;
    }
    const size_t prologue_end = k;
    const unsigned X = unsigned(saved_x.size());
    cert.saved_gprs = gprs;
    cert.saved_xmms = xmms;
    cert.frame_bytes = frame;

    // ---- (2) canonical epilogue before EVERY ret ------------------------------------
    std::vector<uint8_t> role(n, 0);  // 0 body, 1 prologue, 2 epilogue head, 3 epilogue interior
    for (size_t i = 0; i < prologue_end; ++i) role[i] = 1;
    std::vector<size_t> epilogue_heads;  // canonical epilogues (Phase 2 sfence invariant)
    for (size_t r = 0; r < n; ++r) {
        if (L[r].flow != Flow::Ret) continue;
        int64_t j = int64_t(r) - 1;
        bool ok = true;
        std::string why;
        // pops in strictly reverse push order: walking back from ret meets pushed[0] first
        for (unsigned t = 0; t < P && ok; ++t) {
            if (j < 0 || I[size_t(j)].stack != -1 || I[size_t(j)].stack_reg != pushed[t]) {
                ok = false;
                why = std::format("expected pop {} (reverse of the prologue pushes)", kGpr64[pushed[t] & 15]);
            }
            --j;
        }
        if (ok && frame > 0) {
            if (j < 0 || !is_rsp_imm(size_t(j), 0) || I[size_t(j)].imm != int64_t(frame)) {
                ok = false;
                why = std::format("expected add rsp, {} (matching the prologue)", frame);
            }
            --j;
        }
        for (unsigned t = X; t-- > 0 && ok;) {  // restores, ascending in address order
            const size_t jj = size_t(j);
            if (j < 0 || !is_xmm_frame_move(jj, 0x28) || I[jj].modrm_reg != saved_x[t] || I[jj].disp != 16 * int64_t(t)) {
                ok = false;
                why = std::format("expected vmovaps xmm{}, [rsp+{}]", saved_x[t], 16 * t);
            }
            --j;
        }
        if (ok) {
            if (dec.ymm_used) {
                if (j < 0 || !L[size_t(j)].clears_upper) {
                    ok = false;
                    why = "256-bit VEX state is live: the epilogue must start with vzeroupper (C5 F8 77)";
                }
                --j;
            } else if (j >= 0 && L[size_t(j)].clears_upper) {
                --j;
            }
        }
        const size_t start = size_t(j + 1);
        if (!ok) {
            add("abi.spill_epilogue", r, std::format("ret is not preceded by the canonical epilogue: {}", why));
            role[r] = 2;
            continue;
        }
        if (start < prologue_end) {
            add("abi.spill_epilogue", r, "epilogue overlaps the prologue");
            role[r] = 2;
            continue;
        }
        for (size_t e = start; e <= r; ++e) {
            if (role[e] != 0) add("abi.spill_epilogue", e, "instruction belongs to two epilogues");
            role[e] = e == start ? 2 : 3;
        }
        epilogue_heads.push_back(start);
    }

    // ---- (2b) Phase 2: weakly-ordered non-temporal stores need sfence before the epilogue ----
    std::map<int64_t, size_t> index_of;
    for (size_t i = 0; i < n; ++i) index_of[int64_t(L[i].offset)] = i;
    if (dec.nt_stores_used) {
        for (size_t h : epilogue_heads) {
            if (h == 0 || h - 1 < prologue_end || !I[h - 1].sfence) {
                add("abi.sfence_missing", h,
                    "non-temporal stores are live: sfence (0F AE F8) must immediately precede the epilogue head");
            }
            if (targets.count(int64_t(L[h].offset))) {
                add("abi.sfence_bypass", h, "a branch targets the epilogue head, bypassing the sfence before it");
            }
        }
        for (int64_t t : targets) {  // nothing after an epilogue head may be a target either (role 3 below)
            const auto it = index_of.find(t);
            if (it != index_of.end() && role[it->second] == 3) {
                add("abi.sfence_bypass", it->second, "a branch targets the interior of a fenced epilogue");
            }
        }
    }

    // ---- (3) control flow: never into the prologue or the interior of an epilogue ---
    for (int64_t t : targets) {
        const auto it = index_of.find(t);
        if (it == index_of.end()) continue;
        const size_t ti = it->second;
        if (ti == 0 || role[ti] == 1) {
            add("cfi.spill_prologue_target", ti, "a branch targets the canonical prologue (frame would be pushed twice)");
        } else if (role[ti] == 3) {
            add("cfi.spill_epilogue_target", ti, "a branch targets the interior of an epilogue (registers restored partially)");
        }
    }

    // ---- (4) body ------------------------------------------------------------------
    // private_scratch: stores to the verified scratch area ([rsp + disp] inside the frame) are not caller-memory
    // writes; writes_memory then reports only stores through other bases (the caller's regions).
    bool body_writes = false;
    uint32_t accessed = 0;  // extent of [rsp + disp] accesses above the xmm save slots
    const uint16_t allowed_nv_g = gprs, allowed_nv_v = xmms;
    for (size_t i = 0; i < n; ++i) {
        if (role[i] != 0) continue;
        const InstInfo& x = I[i];
        const std::string& mn = L[i].mnemonic;
        body_writes = body_writes || (x.writes_mem && !(private_scratch && x.mem_rsp));
        if (x.stack != 0) add("abi.stack", i, std::format("{}: push/pop outside the canonical prologue / epilogue", mn));
        if (x.rsp_reg) add("abi.spill_rsp", i, std::format("{}: rsp may only appear as a frame memory base in the body", mn));
        if (x.mem_rsp) {
            if (x.is_lea && local_bytes != 0 && !x.mem_index && x.disp >= 16 * int64_t(X) && x.disp < 16 * int64_t(X) + int64_t(local_bytes) &&
                16 * int64_t(X) + int64_t(local_bytes) <= int64_t(frame)) {
                // Phase 4.3: the base address of a local.buf inside this frame's local area (its uses are bounded by the
                // IR bounds proofs; the hybrid verifier rejects storing or returning a frame address)
                accessed = std::max(accessed, local_bytes);
            } else if (x.is_lea) {
                add("abi.spill_rsp", i, "lea from [rsp + disp] would leak a frame address");
            } else if (x.mem_index) {
                add("abi.spill_scratch", i, std::format("{}: indexed [rsp + ...] access is not statically bounded", mn));
            } else if (x.disp < 16 * int64_t(X) || x.disp + int64_t(x.access_bytes) > int64_t(frame)) {
                add("abi.spill_scratch", i,
                    std::format("{}: [rsp+{}] ({} B) is outside the scratch area [{}, {})", mn, x.disp, x.access_bytes, 16 * X, frame));
            } else {
                accessed = std::max(accessed, uint32_t(x.disp + int64_t(x.access_bytes) - 16 * int64_t(X)));
            }
            // Win64 only guarantees a 16-byte aligned rsp after the canonical prologue. An alignment-faulting
            // access (vmovaps / vmovapd / vmovdqa / vmovntps / vmovntpd / vmovntdq / vmovntdqa) is therefore
            // provably aligned only when it needs <= 16 bytes and its displacement is a multiple of that.
            if (const uint32_t need = aligned_access_bytes(x); need != 0 && !x.is_lea) {
                if (need > 16) {
                    add("abi.spill_align", i,
                        std::format("{}: [rsp+{}] requires {}-byte alignment, but rsp is only 16-byte aligned after the prologue", mn,
                                    x.disp, need));
                } else if (x.disp % int64_t(need) != 0) {
                    add("abi.spill_align", i, std::format("{}: [rsp+{}] is never {}-byte aligned (#GP)", mn, x.disp, need));
                }
            }
        }
        const uint16_t bad_g = uint16_t(x.gprs & kNonvolatileGprs & ~allowed_nv_g & ~uint16_t(1u << 4));
        const uint16_t bad_v = uint16_t(x.vecs & kNonvolatileVecs & ~allowed_nv_v);
        for (unsigned r = 0; r < 16; ++r) {
            if ((bad_g >> r) & 1u) {
                add("abi.nonvolatile_reg", i, std::format("{}: references Win64 non-volatile register {} not saved by the frame", mn, kGpr64[r]));
            }
            if ((bad_v >> r) & 1u) {
                add("abi.nonvolatile_reg", i, std::format("{}: references Win64 non-volatile register xmm/ymm{} not saved by the frame", mn, r));
            }
        }
    }
    cert.writes_memory = body_writes;
    cert.scratch_bytes = spill_scratch_used(xmms, frame, accessed);
}

// ---- Phase 2.2 helpers ---------------------------------------------------------------------

// The exact multi-byte NOPs CodeBuffer::align() emits (Intel-recommended forms, 1..9 bytes): the only
// bytes allowed between the functions of a multi-function buffer.
inline bool canonical_nop(std::span<const uint8_t> b) {
    static constexpr uint8_t kNops[9][9] = {
        {0x90},
        {0x66, 0x90},
        {0x0F, 0x1F, 0x00},
        {0x0F, 0x1F, 0x40, 0x00},
        {0x0F, 0x1F, 0x44, 0x00, 0x00},
        {0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00},
        {0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00},
        {0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00},
        {0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00},
    };
    if (b.empty() || b.size() > 9) return false;
    return std::memcmp(b.data(), kNops[b.size() - 1], b.size()) == 0;
}

// Leaf-unit exit rules (Phase 1 / Phase 2 policy, unchanged) over one function's listing L / info I:
//   * 256-bit state live: every ret immediately preceded by vzeroupper and never a branch target
//   * non-temporal stores: every ret reached through `sfence; [vzeroupper;] ret`, no branch after the sfence
inline void leaf_exit_checks(const std::vector<DecodedInst>& L, const std::vector<InstInfo>& I, bool ymm_used, bool nt_used,
                             const std::set<int64_t>& targets, std::vector<Diagnostic>& out) {
    auto add = [&](std::string c, std::string where, std::string msg) {
        out.push_back(Diagnostic{std::move(c), std::move(where), std::move(msg)});
    };
    if (ymm_used) {
        for (size_t k = 0; k < L.size(); ++k) {
            const DecodedInst& i = L[k];
            if (i.flow != Flow::Ret) continue;
            const std::string where = std::format("pc=0x{:04x}", i.offset);
            if (k == 0 || !L[k - 1].clears_upper) {
                add("abi.vzeroupper_missing", where, "256-bit VEX state is live: ret must be immediately preceded by vzeroupper (C5 F8 77)");
            }
            if (targets.count(static_cast<int64_t>(i.offset))) {
                add("abi.vzeroupper_bypass", where, "a branch targets ret directly, bypassing vzeroupper");
            }
        }
    }
    // Phase 2: non-temporal stores are weakly ordered. Every exit must be the straight-line
    // sequence `sfence; vzeroupper; ret` (`sfence; ret` without 256-bit state), and no branch
    // may land after the sfence (on the vzeroupper or on the ret).
    if (nt_used) {
        for (size_t k = 0; k < L.size(); ++k) {
            if (L[k].flow != Flow::Ret) continue;
            const std::string where = std::format("pc=0x{:04x}", L[k].offset);
            const size_t gap = ymm_used ? 2 : 1;  // instructions between sfence and ret
            if (k < gap || !I[k - gap].sfence || (gap == 2 && !L[k - 1].clears_upper)) {
                add("abi.sfence_missing", where,
                    ymm_used ? "non-temporal stores are live: ret must be preceded by sfence; vzeroupper"
                             : "non-temporal stores are live: ret must be immediately preceded by sfence");
            }
            for (size_t j = k + 1 - std::min(k + 1, gap); j <= k; ++j) {
                if (targets.count(static_cast<int64_t>(L[j].offset))) {
                    add("abi.sfence_bypass", std::format("pc=0x{:04x}", L[j].offset),
                        std::format("a branch targets {} after the sfence, bypassing the store fence", L[j].mnemonic));
                }
            }
        }
    }
}

// Phase 2.2 #DE-free division (PHASE_2_2_SPEC 2.2). A register-form `div r` / `idiv r` (F7 /6, /7, 32 or
// 64 bit, r != rax, rdx, rsp) is admitted only as the tail of the canonical straight-line guard, with no
// branch landing inside the idiom (the jne -> cqo/cdq edge of the signed form excepted):
//   unsigned  test r, r ; jz <past div> ; xor edx, edx ; div r
//   signed    test r, r ; jz <past idiv> ; cmp r, -1 ; jne <do_div> ; mov t, INT_MIN ; cmp rax|eax, t ;
//             je <past idiv> ; do_div: cqo|cdq ; idiv r            (t != rax, rdx, rsp, r)
// Every operand width matches the division. Anything else is hazard.div_trap.
inline void check_div_guards(const std::vector<DecodedInst>& L, const std::vector<InstInfo>& I, std::vector<Diagnostic>& out) {
    std::map<int64_t, std::vector<size_t>> srcs;  // branch target -> branch instructions
    for (size_t k = 0; k < L.size() && k < I.size(); ++k) {
        if ((L[k].flow == Flow::Jcc || L[k].flow == Flow::Jmp) && L[k].target >= 0) srcs[L[k].target].push_back(k);
    }
    auto targeted = [&](size_t k) { return srcs.count(int64_t(L[k].offset)) != 0; };
    auto legacy = [&](size_t k) { return !I[k].vex && !I[k].two_byte && !I[k].has_mem && !I[k].o66; };
    for (size_t d = 0; d < L.size() && d < I.size(); ++d) {
        const InstInfo& x = I[d];
        if (x.div < 0) continue;
        const bool sgn = x.div == 7, w = x.rex_w;
        const int r = x.rm_reg;
        const int64_t past = int64_t(L[d].offset);
        auto test_ok = [&](size_t k) {
            return legacy(k) && I[k].op == 0x85 && I[k].rm_reg == r && I[k].modrm_reg == r && I[k].rex_w == w;
        };
        auto jcc_ok = [&](size_t k, int cc) { return L[k].flow == Flow::Jcc && I[k].cc == cc; };
        auto skips = [&](size_t k) { return L[k].target > past; };
        const char* width = w ? "64-bit" : "32-bit";
        std::string why;
        if (r < 0 || r == 0 || r == 2 || r == 4) {
            why = "the divisor must be a register other than rax, rdx and rsp";
        } else if (!sgn) {
            if (d < 3 || !test_ok(d - 3)) {
                why = std::format("expected `test {0}, {0}` ({1}) three instructions before div", kGpr64[r], width);
            } else if (!jcc_ok(d - 2, 4) || !skips(d - 2)) {
                why = "expected `jz <past div>` after the test";
            } else if (!(legacy(d - 1) && (I[d - 1].op == 0x31 || I[d - 1].op == 0x33) && I[d - 1].rm_reg == 2 &&
                         I[d - 1].modrm_reg == 2 && !I[d - 1].rex_w)) {
                why = "expected `xor edx, edx` immediately before div (rdx:rax high half must be zero)";
            } else if (targeted(d - 2) || targeted(d - 1) || targeted(d)) {
                why = "a branch lands inside the guard idiom";
            }
        } else {
            const int64_t int_min = w ? INT64_MIN : int64_t(INT32_MIN);
            const int t = d >= 4 ? I[d - 4].emb_reg : -1;
            if (d < 8 || !test_ok(d - 8)) {
                why = std::format("expected `test {0}, {0}` ({1}) eight instructions before idiv", kGpr64[r], width);
            } else if (!jcc_ok(d - 7, 4) || !skips(d - 7)) {
                why = "expected `jz <past idiv>` after the test";
            } else if (!(legacy(d - 6) && (I[d - 6].op == 0x83 || I[d - 6].op == 0x81) && I[d - 6].digit == 7 &&
                         I[d - 6].rm_reg == r && I[d - 6].rex_w == w && I[d - 6].has_imm && I[d - 6].imm == -1)) {
                why = "expected `cmp <divisor>, -1`";
            } else if (!jcc_ok(d - 5, 5) || L[d - 5].target != int64_t(L[d - 1].offset)) {
                why = "expected `jne <do_div>` targeting the cqo / cdq";
            } else if (!(legacy(d - 4) && I[d - 4].op >= 0xB8 && I[d - 4].op <= 0xBF && I[d - 4].rex_w == w && I[d - 4].has_imm &&
                         I[d - 4].imm == int_min && t >= 0 && t != 0 && t != 2 && t != 4 && t != r)) {
                why = std::format("expected `mov <tmp>, INT{}_MIN` into a scratch register other than rax, rdx, rsp and the divisor",
                                  w ? 64 : 32);
            } else if (!(legacy(d - 3) && I[d - 3].rex_w == w &&
                         ((I[d - 3].op == 0x39 && I[d - 3].rm_reg == 0 && I[d - 3].modrm_reg == t) ||
                          (I[d - 3].op == 0x3B && I[d - 3].modrm_reg == 0 && I[d - 3].rm_reg == t)))) {
                why = "expected `cmp rax|eax, <tmp>` (dividend == INT_MIN test)";
            } else if (!jcc_ok(d - 2, 4) || !skips(d - 2)) {
                why = "expected `je <past idiv>` after the INT_MIN compare";
            } else if (!(!I[d - 1].vex && !I[d - 1].two_byte && !I[d - 1].o66 && I[d - 1].op == 0x99 && I[d - 1].rex_w == w)) {
                why = std::format("expected `{}` immediately before idiv (sign-extended rdx:rax)", w ? "cqo" : "cdq");
            } else if (targeted(d - 7) || targeted(d - 6) || targeted(d - 5) || targeted(d - 4) || targeted(d - 3) ||
                       targeted(d - 2) || targeted(d)) {
                why = "a branch lands inside the guard idiom";
            } else {
                const auto it = srcs.find(int64_t(L[d - 1].offset));
                if (it == srcs.end() || it->second.size() != 1 || it->second.front() != d - 5) {
                    why = "only the guard's own jne may branch to the cqo / cdq";
                }
            }
        }
        if (!why.empty()) {
            out.push_back(Diagnostic{"hazard.div_trap", std::format("pc=0x{:04x}", L[d].offset),
                                     std::format("{} {} ({}): #DE (divide by zero / INT_MIN / -1) guard idiom violated: {}",
                                                 L[d].mnemonic, r >= 0 ? kGpr64[r & 15] : "?", width, why)});
        }
    }
}

}  // namespace tcb_detail

// Machine-code verification policy (Phase 2.2). The default policy is the zero-stack, volatile-only leaf.
struct X64Policy {
    bool spill_frame = false;      // the (entry) function uses the canonical spill frame
    bool spill_auto = false;       // abi.spill_frame(auto, max_scratch = K): actual scratch must be <= max_scratch
    uint32_t max_scratch = 0;      // auto: K; explicit: declared scratch bytes
    uint16_t spill_gprs = 0;       // explicit frame expectation (used for a synthesized single span)
    uint16_t spill_xmms = 0;
    bool call_graph = false;       // abi.call_graph: admit E8 rel32 to helper entries, bound depth / stack
    uint32_t max_depth = kCallGraphMaxDepth;
    uint32_t max_stack_bytes = kCallGraphMaxStack;
    size_t max_functions = kMaxFunctionSpans;
    // Phase 2.2 per-function proof.stack_bound(B), one entry per FunctionSpan (UINT32_MAX: unbounded, the
    // entry unit is bounded by max_stack_bytes). A non-empty vector must hold exactly one bound per span:
    //   stack[i] <= fn_stack_bounds[i]
    // with stack[i] = frame_bytes[i] + 8*P_i + max_{i -> j} (8 + stack[j]) -- the transitive worst-case
    // bytes function i (with every callee it can reach) occupies below its own return address.
    std::vector<uint32_t> fn_stack_bounds;
    // Phase 2.4: @cap.grant(...) of the unit, and (optionally) the expected __jot_cap_gate position. The gate is
    // recognized as the final FunctionSpan named "__jot_cap_gate"; has_cap_gate additionally REQUIRES it there,
    // at cap_gate_offset.
    uint32_t granted_caps = 0;
    bool has_cap_gate = false;
    uint32_t cap_gate_offset = 0;
    RtPolicy rt;  // Phase 4.1A
    uint32_t local_bytes = 0;  // Phase 4.3: local.buf area of a single-function (span-less) unit
    std::vector<ParallelSlot> parallel{};  // Phase 4.4B: the cap.parallel_for worker table to prove (needs a gate)
    bool allow_evex = false;               // v0.5.4 (M-3): allow audited 512-bit AVX-512F EVEX
};

// Phase 2.2: the frame policy of a @fn helper span. Every helper is verified as an automatic canonical
// spill frame (a frameless helper is the empty frame: no push, no sub, `[vzeroupper;] ret`) whose actual
// scratch is bounded by its own proof.stack_bound(B): max_scratch = min(4096, B rounded down to 8).
inline uint32_t fn_span_max_scratch(uint32_t stack_bound) { return std::min(kSpillAutoMaxScratch, stack_bound & ~7u); }

namespace tcb_detail {

// ---- Phase 4.1A: static WCET of one decoded function ----------------------------------------------------------
// Two independent parts, both on the decoded bytes only:
//
//   ranges   an interval analysis of the 16 GPRs and the 8-byte spill slots (unsigned 64-bit [lo, hi], refined by the
//            branch conditions) started from the req proof.size bounds of the arguments. It yields, for every loop, a
//            bound H on the number of times its header runs per entry. A loop must end in one of the two counted
//            latches `dec cnt; jnz head` (H <= max cnt at entry, cnt >= 1 proven) or `add iv, s; cmp iv, lim; jb head`
//            (H <= ceil((max lim - min iv) / s)), with no other write to cnt / iv in the loop. Witness text of the IR
//            is never trusted: what cannot be derived is wcet.unbounded_loop.
//   paths    the most expensive forward path. Every backward branch spans [head, latch]; a branch from outside into the
//            interior is wcet.irreducible. Innermost first, a loop costs (H - 1) * (most expensive path from head through
//            latch), charged on entry to the head, plus whatever forward path finally leaves it.
//
// Cost model (cycles, upper bounds, no speculation credit): scalar ALU / mov / lea / cmov / jcc / jmp / push / pop / ret /
// nop 1; mul, imul, popcnt, bit scans 4; checked div / idiv 26; VEX vector 4; vdiv* / vsqrt* 16; vgatherdps 20; vmovntps
// 4; prefetch 4; fences 16; pause 160; each + 4 with a memory operand (lea, nop, prefetch, vgatherdps and vmovntps: none).
// Internal call 2 + wcet(callee); call __jot_cap_gate 120, 200 for an operation of the freestanding HAL (Phase 4.9B).
inline constexpr uint64_t kWcetGateCall = 120;
inline constexpr uint64_t kWcetHalCall = 200;
inline constexpr uint64_t gate_call_cost(uint32_t op_id) noexcept { return cap_op_is_hal(op_id) ? kWcetHalCall : kWcetGateCall; }
inline constexpr uint64_t kWcetMaxIters = kWcetMaxBudget;  // more iterations than any admissible budget: unbounded

inline uint64_t sat_add(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
inline uint64_t sat_mul(uint64_t a, uint64_t b) { return a != 0 && b > UINT64_MAX / a ? UINT64_MAX : a * b; }

inline uint64_t inst_cost(const InstInfo& x) {
    const uint64_t mem = x.has_mem ? 4 : 0;
    if (x.vex) {
        if (x.map == 2 && (x.opc == 0xF2 || x.opc == 0xF5 || x.opc == 0xF7)) return 1 + mem;  // andn, bzhi, shlx / sarx / shrx
        if (x.map == 2 && x.opc == 0x92) return 20;                                           // vgatherdps
        if (x.map == 1 && x.opc == 0x2B) return 4;                                            // vmovntps
        if (x.map == 1 && (x.opc == 0x5E || x.opc == 0x51)) return 16 + mem;                  // vdiv*, vsqrt*
        return 4 + mem;
    }
    if (x.is_lea) return 1;
    if (x.two_byte) {
        if (x.op2 == 0x1F) return 1;                                                           // nop r/m
        if (x.op2 == 0x18) return 4;                                                           // prefetch*
        if (x.op2 == 0xAE) return 16;                                                          // sfence / lfence / mfence
        if (x.op2 == 0xAF || x.op2 == 0xB8 || x.op2 == 0xBC || x.op2 == 0xBD) return 4 + mem;  // imul, popcnt, tzcnt, lzcnt
        return 1 + mem;
    }
    if (x.op == 0x69 || x.op == 0x6B) return 4 + mem;  // imul r, r/m, imm
    if (x.op == 0x90 && x.rep) return 160;             // pause
    if (x.op == 0xF6 || x.op == 0xF7) {
        if (x.digit >= 6) return 26 + mem;             // div / idiv
        if (x.digit >= 4) return 4 + mem;              // mul / imul
    }
    return 1 + mem;
}

class WcetAnalyzer {
public:
    struct Result {
        uint64_t cycles = 0;  // meaningful iff diagnostics is empty
        std::vector<Diagnostic> diagnostics;
        VerificationCertificate::WcetBreakdown breakdown{};  // Phase 4.7C: explanation only
    };

    // L / I: the decoded function (absolute offsets). call_cost[k]: 2 + wcet(callee), or the gate, for call instruction k.
    // entry: the argument facts (nullptr: a helper, nothing is known about its arguments).
    WcetAnalyzer(const std::vector<DecodedInst>& L, const std::vector<InstInfo>& I, const std::map<size_t, uint64_t>& call_cost,
                 const RtPolicy* entry, std::string_view name)
        : L_(L), I_(I), calls_(call_cost), entry_(entry), name_(name) {}

    Result run() {
        const size_t n = L_.size();
        if (n == 0) return std::move(R_);
        std::map<int64_t, size_t> at;
        for (size_t k = 0; k < n; ++k) at[int64_t(L_[k].offset)] = k;
        tgt_.assign(n, SIZE_MAX);
        for (size_t k = 0; k < n; ++k) {
            if (L_[k].flow != Flow::Jcc && L_[k].flow != Flow::Jmp) continue;
            const auto it = at.find(L_[k].target);
            if (it == at.end()) {
                diag("wcet.irreducible", k, "branch target is not an instruction of the function");
                return std::move(R_);
            }
            tgt_[k] = it->second;
            if (it->second <= k) heads_[it->second].push_back(k);
        }
        for (const auto& [h, ls] : heads_) {
            for (size_t k = 0; k < n; ++k) {
                if (tgt_[k] != SIZE_MAX && tgt_[k] > h && tgt_[k] <= ls.back() && (k < h || k > ls.back())) {
                    diag("wcet.irreducible", k, std::format("branch into the interior of the loop at pc=0x{:04x}", L_[h].offset));
                    return std::move(R_);
                }
            }
        }
        extra_.assign(n, 0);
        if (!heads_.empty()) ranges();
        // Innermost first: a nested head lies behind its outer head.
        for (auto it = heads_.rbegin(); it != heads_.rend(); ++it) {
            const size_t h = it->first, last = it->second.back();
            const std::optional<uint64_t> H = it->second.size() == 1 ? iterations(h, last) : std::nullopt;
            if (!H || *H > kWcetMaxIters) {
                diag("wcet.unbounded_loop", last,
                     std::format("function '{}': the loop at pc=0x{:04x} has no statically derivable finite iteration bound (its counter "
                                 "must follow from constants and req proof.size(<parameter> <= <C>))", name_, L_[h].offset));
                continue;
            }
            const uint64_t body = paths(h, last)[last];
            extra_[h] = sat_mul(*H - 1, body);
            R_.breakdown.loops.push_back(VerificationCertificate::WcetLoop{int64_t(L_[h].offset), *H, body, sat_mul(*H, body)});
        }
        if (!R_.diagnostics.empty()) return std::move(R_);
        const std::vector<uint64_t> d = paths(0, n - 1);
        for (size_t k = 0; k < n; ++k) {
            if (L_[k].flow == Flow::Ret) R_.cycles = std::max(R_.cycles, d[k]);
        }
        // Phase 4.7C: explanation side table (outermost loop first)
        std::ranges::reverse(R_.breakdown.loops);
        R_.breakdown.fn = name_;
        R_.breakdown.cycles = R_.cycles;
        for (const auto& [k, c] : calls_) {
            if (k < n) R_.breakdown.callee_breakdown.push_back(VerificationCertificate::WcetCall{int64_t(L_[k].offset), k, {}, c});
        }
        return std::move(R_);
    }

private:
    const std::vector<DecodedInst>& L_;
    const std::vector<InstInfo>& I_;
    const std::map<size_t, uint64_t>& calls_;
    const RtPolicy* entry_;
    std::string name_;
    Result R_;
    std::vector<size_t> tgt_;                       // branch target index (SIZE_MAX: not a branch)
    std::map<size_t, std::vector<size_t>> heads_;  // loop head -> its latches, ascending
    std::vector<uint64_t> extra_;                   // loop head: cycles of its repeated iterations

    void diag(const char* code, size_t k, std::string msg) {
        R_.diagnostics.push_back(Diagnostic{code, std::format("pc=0x{:04x}", L_[k].offset), std::move(msg)});
    }

    // Most expensive forward path from instruction a to every k in [a, b], k included (0: not reachable from a).
    std::vector<uint64_t> paths(size_t a, size_t b) const {
        std::vector<uint64_t> d(L_.size(), 0);
        std::vector<char> seen(L_.size(), 0);
        seen[a] = 1;
        for (size_t k = a; k <= b; ++k) {
            if (!seen[k]) continue;
            const auto c = calls_.find(k);
            d[k] = sat_add(sat_add(d[k], extra_[k]), c != calls_.end() ? c->second : inst_cost(I_[k]));
            auto flow = [&](size_t t) {
                if (t <= k || t > b) return;
                seen[t] = 1;
                d[t] = std::max(d[t], d[k]);
            };
            if (tgt_[k] != SIZE_MAX) flow(tgt_[k]);
            if (L_[k].flow == Flow::Seq || L_[k].flow == Flow::Jcc) flow(k + 1);
        }
        return d;
    }

    // ---- interval domain -----------------------------------------------------------------------------------------
    static constexpr uint64_t kTop = UINT64_MAX;
    static constexpr int64_t kNoSlot = INT64_MIN;
    struct Val {
        uint64_t lo = 0, hi = kTop;
        bool ctx = false;        // exactly the &KernelCtx of the call
        int64_t slot = kNoSlot;  // currently equal to this spill slot
        bool operator==(const Val&) const = default;
        static Val range(uint64_t l, uint64_t h) {
            Val v;
            v.lo = l;
            v.hi = h;
            return v;
        }
        static Val exact(uint64_t v) { return range(v, v); }
    };
    struct Flags {  // what the current flags say: nothing, `a ? b` of a cmp, or ZF == (a == 0)
        enum Kind : uint8_t { None, Cmp, Zero } kind = None;
        int a = -1, b = -1;  // registers; b < 0: the interval bv
        Val bv{};
        bool operator==(const Flags&) const = default;
    };
    struct State {
        std::array<Val, 16> r{};
        std::map<int64_t, Val> slot;
        Flags f;
        bool operator==(const State&) const = default;
    };
    std::map<size_t, State> in_;                       // block leader -> state
    std::map<std::pair<size_t, size_t>, State> edge_;  // (last instruction, leader) -> state, of the last sweep
    std::vector<char> leader_;

    static Val join(const Val& a, const Val& b) {
        Val v = Val::range(std::min(a.lo, b.lo), std::max(a.hi, b.hi));
        v.ctx = a.ctx && b.ctx;
        v.slot = a.slot == b.slot ? a.slot : kNoSlot;
        return v;
    }
    static State join(const State& a, const State& b) {
        State o;
        for (size_t i = 0; i < 16; ++i) o.r[i] = join(a.r[i], b.r[i]);
        for (const auto& [k, v] : a.slot) {
            if (const auto it = b.slot.find(k); it != b.slot.end()) o.slot.emplace(k, join(v, it->second));
        }
        if (a.f == b.f) o.f = a.f;
        return o;
    }

    static void set(State& s, int r, Val v) {
        if (s.f.a == r || s.f.b == r) s.f = Flags{};
        s.r[size_t(r)] = v;
    }
    static void drop_slots(State& s, int64_t lo, int64_t bytes) {
        for (auto it = s.slot.begin(); it != s.slot.end();) {
            if (it->first < lo + bytes && lo < it->first + 8) {
                for (Val& v : s.r) {
                    if (v.slot == it->first) v.slot = kNoSlot;
                }
                it = s.slot.erase(it);
            } else {
                ++it;
            }
        }
    }
    // Register r is known to lie in [lo, hi] as well (a branch condition); false: impossible.
    static bool refine(State& s, int r, uint64_t lo, uint64_t hi) {
        Val& v = s.r[size_t(r)];
        v.lo = std::max(v.lo, lo);
        v.hi = std::min(v.hi, hi);
        if (v.slot != kNoSlot) {
            if (const auto it = s.slot.find(v.slot); it != s.slot.end()) {
                it->second.lo = std::max(it->second.lo, lo);
                it->second.hi = std::min(it->second.hi, hi);
            }
        }
        return v.lo <= v.hi;
    }
    // Assumes condition cc holds (false: impossible). Only unsigned and equality conditions of 64-bit comparisons refine.
    static bool assume(State& s, unsigned cc) {
        const Flags f = s.f;
        if (f.kind == Flags::None) return true;
        if (f.kind == Flags::Zero) {
            if (cc == 4) return refine(s, f.a, 0, 0);
            if (cc == 5) return refine(s, f.a, 1, kTop);
            return true;
        }
        const Val a = s.r[size_t(f.a)], b = f.b >= 0 ? s.r[size_t(f.b)] : f.bv;
        auto both = [&](uint64_t alo, uint64_t ahi, uint64_t blo, uint64_t bhi) {
            return refine(s, f.a, alo, ahi) && (f.b < 0 || refine(s, f.b, blo, bhi));
        };
        switch (cc) {
            case 2: return b.hi != 0 && a.lo != kTop && both(0, b.hi - 1, a.lo + 1, kTop);  // a < b
            case 3: return both(b.lo, kTop, 0, a.hi);                                        // a >= b
            case 4: return both(b.lo, b.hi, a.lo, a.hi);                                     // a == b
            case 5:                                                                          // a != b
                if (b.lo == b.hi && a.lo == b.lo) return a.lo != kTop && refine(s, f.a, a.lo + 1, kTop);
                return true;
            case 6: return both(0, b.hi, a.lo, kTop);                                        // a <= b
            case 7: return b.lo != kTop && a.hi != 0 && both(b.lo + 1, kTop, 0, a.hi - 1);  // a > b
            default: return true;
        }
    }

    static Val trunc32(const Val& v) { return v.hi <= UINT32_MAX ? Val::range(v.lo, v.hi) : Val::range(0, UINT32_MAX); }
    static uint64_t ones(uint64_t v) { return v == 0 ? 0 : kTop >> std::countl_zero(v); }  // smallest 2^k - 1 >= v
    static Val add(const Val& a, const Val& b) { return a.hi > kTop - b.hi ? Val{} : Val::range(a.lo + b.lo, a.hi + b.hi); }
    static Val sub(const Val& a, const Val& b) { return a.lo < b.hi ? Val{} : Val::range(a.lo - b.hi, a.hi - b.lo); }
    static Val mul(const Val& a, const Val& b) {
        return a.hi != 0 && b.hi > kTop / a.hi ? Val{} : Val::range(a.lo * b.lo, a.hi * b.hi);
    }
    static Val shl(const Val& a, unsigned k) { return a.hi > (kTop >> k) ? Val{} : Val::range(a.lo << k, a.hi << k); }

    // The load of instruction x, zero-extended.
    Val load(const State& s, const InstInfo& x) const {
        if (x.access_bytes == 8 && !x.mem_index) {
            if (x.mem_rsp) {
                if (const auto it = s.slot.find(x.disp); it != s.slot.end()) {
                    Val v = it->second;
                    v.slot = x.disp;
                    return v;
                }
            } else if (x.mem_base >= 0 && s.r[size_t(x.mem_base)].ctx && entry_ != nullptr &&
                       abi::ctx_arg_index(x.disp, entry_->arg_max.size()) >= 0) {  // Phase 4.3: arg[7..11] in the ctx extension
                return Val::range(0, entry_->arg_max[size_t(abi::ctx_arg_index(x.disp, entry_->arg_max.size()))]);
            }
        }
        return x.access_bytes < 8 ? Val::range(0, (1ull << (8 * x.access_bytes)) - 1) : Val{};
    }
    static Val address(const State& s, const InstInfo& x) {  // lea
        if (x.mem_rsp) return Val{};
        Val v = Val::exact(0);
        if (x.mem_base >= 0) v = Val::range(s.r[size_t(x.mem_base)].lo, s.r[size_t(x.mem_base)].hi);
        if (x.mem_idx >= 0) v = add(v, shl(s.r[size_t(x.mem_idx)], x.mem_scale));
        return x.disp >= 0 ? add(v, Val::exact(uint64_t(x.disp))) : sub(v, Val::exact(uint64_t(-x.disp)));
    }
    static bool is_mov(const InstInfo& x) {
        return !x.vex && !x.two_byte && (x.op == 0x88 || x.op == 0x89 || x.op == 0x8A || x.op == 0x8B || x.op == 0xC6 || x.op == 0xC7);
    }

    // Transfer of one instruction. Anything not modelled sends every register it names to the full range.
    void step(State& s, size_t k) const {
        const InstInfo& x = I_[k];
        if (x.has_mem && x.writes_mem && x.mem_rsp) {  // a store into the frame
            const bool plain = !x.vex && !x.two_byte && x.rex_w && !x.mem_index;
            const bool r64 = plain && x.op == 0x89;
            Val v;
            if (r64) v = s.r[size_t(x.modrm_reg)];
            else if (plain && x.op == 0xC7) v = Val::exact(uint64_t(x.imm));
            else if (plain && x.op == 0xFF && x.digit <= 1) v = x.digit == 0 ? add(load(s, x), Val::exact(1)) : sub(load(s, x), Val::exact(1));
            if (x.mem_index) {
                s.slot.clear();
                for (Val& q : s.r) q.slot = kNoSlot;
            } else {
                drop_slots(s, x.disp, int64_t(x.access_bytes));
                if (x.access_bytes == 8) {
                    v.slot = kNoSlot;
                    s.slot[x.disp] = v;
                    if (r64) s.r[size_t(x.modrm_reg)].slot = x.disp;
                }
            }
            if (!x.vex && !is_mov(x)) s.f = Flags{};
            return;
        }
        if (x.is_call) {
            for (int r : {0, 1, 2, 8, 9, 10, 11}) set(s, r, Val{});
            s.f = Flags{};
            return;
        }
        if (x.stack != 0) {
            if (x.stack < 0) set(s, x.stack_reg, Val{});
            return;
        }
        auto havoc = [&](bool flags) {
            for (int r = 0; r < 16; ++r) {
                if ((x.gprs >> r) & 1u) set(s, r, Val{});
            }
            if (flags) s.f = Flags{};
        };
        if (x.vex) {
            havoc(x.map == 2 || (x.map == 1 && (x.opc == 0x2E || x.opc == 0x2F)));
            return;
        }
        const bool wide = x.rex_w;
        if (x.o66 && !(x.two_byte && x.op2 == 0x1F) && x.op != 0x90) {  // 16-bit operations (66 nops are padding)
            havoc(true);
            set(s, 0, Val{});
            set(s, 2, Val{});
            return;
        }
        auto narrow = [&](const Val& v) { return wide ? v : trunc32(v); };
        auto rm = [&]() { return narrow(x.has_mem ? load(s, x) : s.r[size_t(x.rm_reg)]); };
        auto reg = [&](int r) { return narrow(s.r[size_t(r)]); };
        auto imm = [&]() { return Val::exact(wide ? uint64_t(x.imm) : uint64_t(uint32_t(x.imm))); };
        auto put = [&](int r, const Val& v, bool zf) {  // an arithmetic result; its flags describe it (ZF) or nothing
            const Val n = narrow(v);
            s.r[size_t(r)] = Val::range(n.lo, n.hi);
            s.f = Flags{};
            if (zf) s.f = Flags{Flags::Zero, r, -1, Val{}};
        };
        auto alu = [&](unsigned op, int dst, const Val& a, const Val& b, bool same) {
            switch (op) {
                case 0: put(dst, add(a, b), true); return;
                case 1: put(dst, Val::range(std::max(a.lo, b.lo), ones(a.hi | b.hi)), true); return;
                case 4: put(dst, Val::range(0, std::min(a.hi, b.hi)), true); return;
                case 5: put(dst, same ? Val::exact(0) : sub(a, b), true); return;
                case 6: put(dst, same ? Val::exact(0) : Val::range(0, ones(a.hi | b.hi)), true); return;
                default: put(dst, Val{}, false); return;  // adc, sbb
            }
        };
        if (x.two_byte) {
            if (x.op2 == 0x1F || x.op2 == 0x18 || x.op2 == 0xAE || (x.op2 >= 0x80 && x.op2 <= 0x8F)) return;
            if (x.op2 == 0xB6 || x.op2 == 0xB7) {  // movzx
                set(s, x.modrm_reg, Val::range(0, x.op2 == 0xB6 ? 0xFFu : 0xFFFFu));
                return;
            }
            if (x.op2 == 0xAF) {
                put(x.modrm_reg, mul(reg(x.modrm_reg), rm()), false);
                return;
            }
            if (x.op2 >= 0x40 && x.op2 <= 0x4F) {  // cmovcc: each side under its own condition
                const unsigned cc = x.op2 & 15u;
                State t = s, e = s;
                const bool ct = assume(t, cc), ce = assume(e, cc ^ 1u);
                const Val taken = x.has_mem ? load(t, x) : t.r[size_t(x.rm_reg)], kept = e.r[size_t(x.modrm_reg)];
                const Val v = narrow(ct && ce ? join(taken, kept) : ct ? taken : kept);
                set(s, x.modrm_reg, Val::range(v.lo, v.hi));
                return;
            }
            if (x.op2 >= 0x90 && x.op2 <= 0x9F) {  // setcc r8 merges into the register; the flags stay
                if (!x.has_mem) set(s, x.rm_reg, Val{});
                return;
            }
            if (x.op2 == 0xB8 || x.op2 == 0xBC || x.op2 == 0xBD) {
                put(x.modrm_reg, x.rep ? Val::range(0, wide ? 64 : 32) : Val{}, false);
                return;
            }
            havoc(true);
            return;
        }
        if (x.op < 0x40 && (x.op & 7u) <= 5u) {
            const unsigned op = x.op >> 3, form = x.op & 7u;
            if (form == 0 || form == 2 || form == 4) {  // byte forms
                havoc(true);
                if (form == 4) set(s, 0, Val{});
                return;
            }
            const bool mem_dst = form == 1 && x.has_mem;
            const int d = form == 5 ? 0 : form == 1 ? x.rm_reg : x.modrm_reg;
            const Val b = form == 5 ? imm() : form == 1 ? reg(x.modrm_reg) : rm();
            if (mem_dst || (op == 7 && !wide)) {
                s.f = Flags{};
                if (op == 7 || mem_dst) return;
            }
            if (op == 7) {
                const int br = form == 5 || (form == 3 && x.has_mem) ? -1 : form == 1 ? x.modrm_reg : x.rm_reg;
                s.f = Flags{Flags::Cmp, d, br, br < 0 ? Val::range(b.lo, b.hi) : Val{}};
                return;
            }
            alu(op, d, reg(d), b, !x.has_mem && form != 5 && x.rm_reg == x.modrm_reg);
            return;
        }
        switch (x.op) {
            case 0x63: {  // movsxd
                const Val v = trunc32(x.has_mem ? load(s, x) : s.r[size_t(x.rm_reg)]);
                set(s, x.modrm_reg, v.hi <= uint64_t(INT32_MAX) ? v : Val{});
                return;
            }
            case 0x69: case 0x6B: put(x.modrm_reg, x.imm >= 0 ? mul(rm(), imm()) : Val{}, false); return;
            case 0x81: case 0x83: {
                if (x.has_mem || x.rm_reg == 4) {  // memory destination / compare, or the frame's sub / add rsp
                    s.f = Flags{};
                    return;
                }
                if (x.digit == 7) {
                    s.f = wide ? Flags{Flags::Cmp, x.rm_reg, -1, imm()} : Flags{};
                } else if ((x.digit == 0 || x.digit == 5) && x.imm < 0) {  // add r, -c == sub r, c
                    alu(x.digit == 0 ? 5 : 0, x.rm_reg, rm(), Val::exact(uint64_t(-x.imm)), false);
                } else {
                    alu(unsigned(x.digit), x.rm_reg, rm(), imm(), false);
                }
                return;
            }
            case 0x84: case 0xA8: case 0xA9: s.f = Flags{}; return;
            case 0x85:
                s.f = Flags{};
                if (!x.has_mem && x.rm_reg == x.modrm_reg && wide) s.f = Flags{Flags::Zero, x.rm_reg, -1, Val{}};
                return;
            case 0x88: case 0xC6:
                if (!x.has_mem) set(s, x.rm_reg, Val{});
                return;
            case 0x89: case 0xC7:
                if (!x.has_mem) set(s, x.rm_reg, x.op == 0x89 ? reg(x.modrm_reg) : imm());
                return;
            case 0x8A: set(s, x.modrm_reg, Val{}); return;
            case 0x8B: set(s, x.modrm_reg, rm()); return;
            case 0x8D: set(s, x.modrm_reg, narrow(address(s, x))); return;
            case 0x90:
                if (x.emb_reg >= 0) break;  // xchg r8, rax
                return;
            case 0xC1: {
                if (x.has_mem) break;
                const unsigned c = unsigned(x.imm) & (wide ? 63u : 31u);
                const Val a = rm();
                const bool nonneg = a.hi <= (wide ? uint64_t(INT64_MAX) : uint64_t(INT32_MAX));
                if (x.digit == 4) put(x.rm_reg, shl(a, c), c != 0);
                else if (x.digit == 5 || (x.digit == 7 && nonneg)) put(x.rm_reg, Val::range(a.lo >> c, a.hi >> c), c != 0);
                else put(x.rm_reg, Val{}, false);
                return;
            }
            case 0xD3:
                if (x.has_mem) break;
                put(x.rm_reg, x.digit == 5 ? Val::range(0, rm().hi) : Val{}, false);
                return;
            case 0xF7: {
                if (x.has_mem || x.digit < 2) {
                    s.f = Flags{};
                    return;
                }
                if (x.digit < 4) {  // not, neg
                    put(x.rm_reg, Val{}, false);
                    return;
                }
                // div with rdx == 0: quotient <= rax, remainder < divisor
                const Val d = rm(), q = x.digit == 6 && reg(2).hi == 0 ? Val::range(0, reg(0).hi) : Val{};
                s.f = Flags{};
                s.r[0] = narrow(q);
                s.r[2] = x.digit == 6 && d.hi != 0 ? Val::range(0, d.hi - 1) : Val{};
                return;
            }
            case 0xFF:
                if (x.has_mem) break;
                put(x.rm_reg, x.digit == 0 ? add(rm(), Val::exact(1)) : sub(rm(), Val::exact(1)), true);
                return;
            default:
                if ((x.op >= 0x70 && x.op <= 0x7F) || x.op == 0xE9 || x.op == 0xEB || x.op == 0xC3) return;
                if (x.op >= 0xB8 && x.op <= 0xBF) {
                    set(s, x.emb_reg, imm());
                    return;
                }
                break;
        }
        havoc(true);
        set(s, 0, Val{});  // implicit accumulator operands
        set(s, 2, Val{});
    }

    // One pass over all blocks: the state on every edge, from the current block entry states.
    void sweep() {
        edge_.clear();
        for (const auto& [b, st] : in_) {
            State s = st;
            size_t k = b;
            for (;; ++k) {
                step(s, k);
                if (L_[k].flow != Flow::Seq || k + 1 == L_.size() || leader_[k + 1]) break;
            }
            auto out = [&](size_t t, int cc) {
                State o = s;
                if (cc >= 0 && !assume(o, unsigned(cc))) return;
                const auto [it, fresh] = edge_.try_emplace({k, t}, o);
                if (!fresh) it->second = join(it->second, o);  // jcc to the next instruction
            };
            const Flow f = L_[k].flow;
            if (f == Flow::Jmp) out(tgt_[k], -1);
            if (f == Flow::Jcc) out(tgt_[k], I_[k].cc);
            if (k + 1 < L_.size() && (f == Flow::Seq || f == Flow::Jcc)) out(k + 1, f == Flow::Jcc ? I_[k].cc ^ 1 : -1);
        }
    }

    State entry_state() const {
        State s;
        if (entry_) {
            for (size_t i = 0; i < 16; ++i) s.r[i].hi = entry_->gpr_max[i];
            if (entry_->ctx_gpr >= 0) s.r[size_t(entry_->ctx_gpr)].ctx = true;
        }
        return s;
    }

    // Fixpoint with widening at loop heads (every cycle passes one), then decreasing sweeps. A sweep maps an assignment that
    // covers every reachable state to another one that does, so the result is sound after any number of them.
    void ranges() {
        const size_t n = L_.size();
        leader_.assign(n, 0);
        leader_[0] = 1;
        for (size_t k = 0; k < n; ++k) {
            if (tgt_[k] == SIZE_MAX) continue;
            leader_[tgt_[k]] = 1;
            if (k + 1 < n) leader_[k + 1] = 1;
        }
        in_[0] = entry_state();
        std::map<size_t, int> changes;
        for (bool again = true; again;) {
            again = false;
            sweep();
            for (const auto& [e, st] : edge_) {
                const auto [it, fresh] = in_.try_emplace(e.second, st);
                if (fresh) {
                    again = true;
                    continue;
                }
                State j = join(it->second, st);
                if (j == it->second) continue;
                if (heads_.count(e.second) && ++changes[e.second] > 2) {
                    auto widen = [](Val& v, const Val& old) {
                        if (v.lo < old.lo) v.lo = 0;
                        if (v.hi > old.hi) v.hi = kTop;
                    };
                    for (size_t i = 0; i < 16; ++i) widen(j.r[i], it->second.r[i]);
                    for (auto& [d, v] : j.slot) widen(v, it->second.slot.at(d));
                }
                it->second = std::move(j);
                again = true;
            }
        }
        for (int round = 0; round < 4; ++round) {
            std::map<size_t, State> next;
            next[0] = entry_state();
            for (const auto& [e, st] : edge_) {
                const auto [it, fresh] = next.try_emplace(e.second, st);
                if (!fresh) it->second = join(it->second, st);
            }
            in_ = std::move(next);
            sweep();
        }
    }

    // ---- loop bounds ---------------------------------------------------------------------------------------------
    uint16_t writes(size_t k) const {  // every register instruction k may write
        const InstInfo& x = I_[k];
        auto bit = [](int r) { return r >= 0 ? uint16_t(1u << r) : uint16_t(0); };
        if (x.is_call) return uint16_t(0x0F07);  // rax, rcx, rdx, r8 .. r11
        if (x.stack != 0) return x.stack < 0 ? bit(x.stack_reg) : uint16_t(0);
        if (x.vex) {
            if (x.map == 1 && (x.opc == 0x50 || x.opc == 0xD7 || x.opc == 0x2C)) return bit(x.modrm_reg);
            if (x.map == 1 && x.opc == 0x7E) return bit(x.rm_reg);
            return x.map == 2 && (x.opc == 0xF2 || x.opc == 0xF5 || x.opc == 0xF7) ? bit(x.modrm_reg) : uint16_t(0);
        }
        if (x.two_byte) {
            if (x.op2 == 0x1F || x.op2 == 0x18 || x.op2 == 0xAE || (x.op2 >= 0x80 && x.op2 <= 0x8F)) return 0;
            return x.op2 >= 0x90 && x.op2 <= 0x9F ? bit(x.rm_reg) : uint16_t(bit(x.modrm_reg) | bit(x.emb_reg));
        }
        if (x.op < 0x40 && (x.op & 7u) <= 5u) {
            if ((x.op >> 3) == 7) return 0;
            return (x.op & 7u) >= 4 ? uint16_t(1) : (x.op & 2u) ? bit(x.modrm_reg) : bit(x.rm_reg);
        }
        switch (x.op) {
            case 0x8A: case 0x8B: case 0x8D: case 0x63: case 0x69: case 0x6B: return bit(x.modrm_reg);
            case 0x84: case 0x85: case 0xA8: case 0xA9: case 0xC3: case 0xE9: case 0xEB: return 0;
            case 0x80: case 0x81: case 0x83: return x.digit == 7 ? uint16_t(0) : bit(x.rm_reg);
            case 0x88: case 0x89: case 0xC6: case 0xC7: case 0xC0: case 0xC1: case 0xD0: case 0xD1: case 0xD2: case 0xD3:
            case 0xFE: case 0xFF: return bit(x.rm_reg);
            case 0xF6: case 0xF7: return x.digit < 2 ? uint16_t(0) : x.digit < 4 ? bit(x.rm_reg) : uint16_t(5);
            default: break;
        }
        if (x.op >= 0x70 && x.op <= 0x7F) return 0;
        if (x.op >= 0xB0 && x.op <= 0xBF) return bit(x.emb_reg);
        if (x.op == 0x90 && x.emb_reg < 0) return 0;
        return uint16_t(x.gprs | 5u);  // everything else: all its registers, rax and rdx
    }
    bool stores_slot(size_t k, int64_t d) const {
        const InstInfo& x = I_[k];
        return x.has_mem && x.writes_mem && x.mem_rsp && (x.mem_index || (x.disp < d + 8 && d < x.disp + int64_t(x.access_bytes)));
    }
    static bool is_mov_slot(const InstInfo& x, uint8_t op, int r) {  // 8B: mov r64, [rsp + d]; 89: mov [rsp + d], r64
        return !x.vex && !x.two_byte && x.op == op && x.rex_w && !x.o66 && x.has_mem && x.mem_rsp && !x.mem_index && x.modrm_reg == r;
    }

    // The range, on entry to the loop [h, latch], of a counter updated exactly once per iteration by instruction `at` of the
    // latch block [b, latch]: a register, or a spill slot reloaded before and stored back after the update.
    std::optional<Val> counter_entry(size_t h, size_t latch, size_t b, size_t at) const {
        const InstInfo& u = I_[at];
        int64_t slot = kNoSlot;
        const int r = u.rm_reg;
        size_t store_at = at;
        if (u.has_mem) {  // dec / inc / add qword [rsp + d]
            if (!u.mem_rsp || u.mem_index || u.access_bytes != 8) return std::nullopt;
            slot = u.disp;
        } else {
            size_t defs = 0;
            for (size_t k = h; k <= latch; ++k) defs += (writes(k) >> r) & 1u;
            if (defs != 1) {
                size_t k = at;
                while (k > b && !((writes(k - 1) >> r) & 1u)) --k;
                if (k == b || !is_mov_slot(I_[k - 1], 0x8B, r)) return std::nullopt;
                slot = I_[k - 1].disp;
                for (++store_at; store_at < latch && !is_mov_slot(I_[store_at], 0x89, r); ++store_at) {
                    if ((writes(store_at) >> r) & 1u) return std::nullopt;
                }
                if (store_at >= latch || I_[store_at].disp != slot) return std::nullopt;
            }
        }
        for (size_t k = h; slot != kNoSlot && k <= latch; ++k) {
            if (k != store_at && stores_slot(k, slot)) return std::nullopt;
        }
        std::optional<Val> v;
        const auto enter = [&](const State& st) {
            Val q;
            if (slot == kNoSlot) q = st.r[size_t(r)];
            else if (const auto it = st.slot.find(slot); it != st.slot.end()) q = it->second;
            v = v ? join(*v, q) : q;
        };
        if (h == 0) enter(entry_state());  // the call itself enters a loop that starts the function: no edge stands for it
        for (const auto& [e, st] : edge_) {
            if (e.second == h && e.first != latch) enter(st);
        }
        return v ? v : Val::exact(1);  // no way into the loop: it is never entered
    }

    // Upper bound of the header executions per entry of the loop [h, latch].
    std::optional<uint64_t> iterations(size_t h, size_t latch) const {
        if (L_[latch].flow != Flow::Jcc) return std::nullopt;
        size_t b = latch;
        while (b > h && !leader_[b]) --b;
        uint64_t s = 0;
        bool down = false;
        auto is_step = [&](const InstInfo& x) {  // inc / dec / add imm / sub imm of 64 bits
            if (x.vex || x.two_byte || x.o66 || !x.rex_w) return false;
            if (x.op == 0xFF && x.digit <= 1) {
                s = 1;
                down = x.digit == 1;
                return true;
            }
            if ((x.op == 0x83 || x.op == 0x81) && (x.digit == 0 || x.digit == 5) && x.imm != 0 && x.rm_reg != 4) {
                down = (x.digit == 5) == (x.imm > 0);
                s = x.imm > 0 ? uint64_t(x.imm) : uint64_t(-x.imm);
                return true;
            }
            return false;
        };
        auto keeps_flags = [&](const InstInfo& x) {
            if (x.vex) return x.map != 2 && !(x.map == 1 && (x.opc == 0x2E || x.opc == 0x2F));
            return x.two_byte ? x.op2 == 0x1F : is_mov(x) || x.op == 0x8D || x.op == 0x90;
        };
        size_t f = latch;  // the instruction that sets the latch's flags
        do {
            if (f == b) return std::nullopt;
            --f;
        } while (keeps_flags(I_[f]));
        const int cc = I_[latch].cc;
        if (cc == 5 && is_step(I_[f]) && down && s == 1) {  // dec cnt ; jnz head
            const auto c = counter_entry(h, latch, b, f);
            return c && c->lo != 0 ? std::optional<uint64_t>(c->hi) : std::nullopt;
        }
        // add iv, s ; cmp iv, lim ; jb head
        const InstInfo& c = I_[f];
        if (cc != 2 || c.vex || c.two_byte || !c.rex_w || c.o66) return std::nullopt;
        const bool imm = (c.op == 0x81 || c.op == 0x83) && c.digit == 7 && !c.has_mem;
        const bool rm_r = c.op == 0x39 && !c.has_mem, r_rm = c.op == 0x3B;
        if (!imm && !rm_r && !r_rm) return std::nullopt;
        const int iv = r_rm ? c.modrm_reg : c.rm_reg;
        size_t u = f;
        do {
            if (u == b) return std::nullopt;
            --u;
        } while (!((writes(u) >> iv) & 1u));
        if (!is_step(I_[u]) || down || I_[u].has_mem) return std::nullopt;
        const uint64_t stride = s;
        const auto v0 = counter_entry(h, latch, b, u);
        if (!v0) return std::nullopt;
        State st;
        if (const auto it = in_.find(b); it != in_.end()) st = it->second;
        for (size_t k = b; k < f; ++k) step(st, k);
        const uint64_t lim = imm    ? uint64_t(c.imm)
                             : rm_r ? st.r[size_t(c.modrm_reg)].hi
                                    : (c.has_mem ? load(st, c) : st.r[size_t(c.rm_reg)]).hi;
        if (v0->hi > kTop - stride || lim > kTop - stride) return std::nullopt;  // iv could wrap
        return lim <= v0->lo ? 1 : (lim - v0->lo - 1) / stride + 1;
    }
};

// Phase 4.1A verdicts shared by the single- and multi-function verifiers.
inline void check_rt_caps(const X64Policy& pol, uint32_t used_caps, std::vector<Diagnostic>& out) {
    const uint32_t bad = (pol.granted_caps | used_caps) & ~kRtAllowedCaps;
    if (pol.rt.zero_alloc && bad != 0) {
        out.push_back(Diagnostic{"rt.forbidden_cap", "unit", std::format("req proof.zero_alloc() forbids the capabilities {}", cap_mask_text(bad))});
    }
}
inline void check_wcet_budget(const X64Policy& pol, uint64_t cycles, VerificationCertificate& cert) {
    cert.wcet_upper_cycles = cycles;
    if (cycles > pol.rt.wcet_budget) {
        cert.diagnostics.push_back(Diagnostic{"wcet.budget_exceeded", "req proof.wcet_cycles",
                                              std::format("wcet_upper_cycles = {} exceeds the declared budget of {} cycles", cycles,
                                                          pol.rt.wcet_budget)});
    }
}

// Phase 2.4 canonical __jot_cap_gate (PHASE_2_4_SPEC section 2), the TCB's own copy (never the encoder's):
//   48 83 EC 28            sub  rsp, 40               ; 32 B Win64 home space + 8 B: rsp % 16 == 0 at the call
//   FF 15 06 00 00 00      call qword ptr [rip + 6]   ; next rip = gate + 10, + 6 = gate + 16: the slot
//   48 83 C4 28            add  rsp, 40
//   C3                     ret
//   90                     nop
//   00 x 8                 sealed pointer slot (zero in the verified buffer; loader-filled before RX sealing)
inline constexpr uint8_t kCapGateStub[16] = {0x48, 0x83, 0xEC, 0x28, 0xFF, 0x15, 0x06, 0x00,
                                             0x00, 0x00, 0x48, 0x83, 0xC4, 0x28, 0xC3, 0x90};

inline bool cap_gate_bytes_ok(std::span<const uint8_t> g) {
    if (g.size() != kCapGateBytes || std::memcmp(g.data(), kCapGateStub, sizeof(kCapGateStub)) != 0) return false;
    return std::all_of(g.begin() + kCapGateSlotOffset, g.end(), [](uint8_t b) { return b == 0; });
}

// The TCB's listing of a verified gate: its five instructions and the slot as an 8-byte data pseudo-entry.
inline void cap_gate_listing(uint64_t off, std::vector<DecodedInst>& out) {
    auto put = [&](uint64_t at, uint64_t len, const char* mn, Flow f) {
        DecodedInst d;
        d.offset = size_t(at);
        d.length = size_t(len);
        d.mnemonic = mn;
        d.flow = f;
        out.push_back(std::move(d));
    };
    put(off + 0, 4, "sub rsp, 40 ; __jot_cap_gate", Flow::Seq);
    put(off + 4, 6, "call qword ptr [rip+6] ; sealed cap slot", Flow::Seq);
    put(off + 10, 4, "add rsp, 40", Flow::Seq);
    put(off + 14, 1, "ret", Flow::Ret);
    put(off + 15, 1, "nop", Flow::Seq);
    put(off + 16, 8, ".quad cap_dispatch ; sealed read-only slot (not code)", Flow::Seq);
}

// Single-function verification: exactly the Phase 1 .. 2.1 policy (+ Phase 2.2 guarded division and
// the abi.spill_frame(auto) scratch bound).
inline VerificationCertificate verify_x64_single(std::span<const uint8_t> code, const Digest& ir_hash, const X64Policy& pol) {
    VerificationCertificate cert;
    cert.sha256_code = sha256(code);
    cert.sha256_ir = ir_hash;
    cert.code_size = code.size();
    cert.uses_spill_frame = pol.spill_frame;
    cert.fn_count = 1;
    cert.granted_caps = pol.granted_caps;
    cert.uses_watchdog = (pol.granted_caps & kCapWatchdog) != 0;
    cert.rt = pol.rt;

    Decoder dec(code, pol.spill_frame, 0, false, pol.allow_evex);
    dec.run();
    cert.uses_nt_stores = dec.nt_stores_used;
    cert.uses_evex = dec.evex_used;
    cert.diagnostics = std::move(dec.diags);
    cert.listing = dec.insts;
    cert.inst_count = cert.listing.size();
    cert.used_gprs = dec.used_gprs;
    cert.used_vecs = dec.used_vecs;
    cert.writes_memory = dec.writes_mem;
    auto add = [&](std::string c, std::string where, std::string msg) {
        cert.diagnostics.push_back(Diagnostic{std::move(c), std::move(where), std::move(msg)});
    };

    if (code.empty()) add("abi.empty", "unit", "empty code unit");
    if (!dec.fatal && !code.empty()) {
        std::set<int64_t> starts;
        std::set<int64_t> targets;
        for (const DecodedInst& i : cert.listing) starts.insert(static_cast<int64_t>(i.offset));
        for (const DecodedInst& i : cert.listing) {
            if (i.flow != Flow::Jcc && i.flow != Flow::Jmp) continue;
            const std::string where = std::format("pc=0x{:04x}", i.offset);
            if (i.target < 0 || i.target >= static_cast<int64_t>(code.size())) {
                add("cfi.branch_out_of_bounds", where, std::format("{} target {} lies outside [0, {})", i.mnemonic, i.target, code.size()));
            } else if (!starts.count(i.target)) {
                add("cfi.branch_misaligned", where, std::format("{} target 0x{:04x} is not a decoded instruction boundary", i.mnemonic, i.target));
            } else {
                targets.insert(i.target);
            }
        }
        if (cert.listing.back().flow != Flow::Ret) {
            add("abi.no_ret", std::format("pc=0x{:04x}", cert.listing.back().offset),
                "final instruction must be ret (no fall-through out of the unit)");
        }
        if (pol.spill_frame) {
            verify_spill_frame(dec, cert, targets, pol.spill_auto, pol.spill_auto ? pol.local_bytes : 0u);
            cert.local_bytes = pol.spill_auto ? pol.local_bytes : 0u;
            if (pol.spill_auto) {
                const uint32_t used = cert.scratch_bytes;
                if (used > pol.max_scratch + pol.local_bytes) {
                    add("abi.spill_scratch_exceeded", "@silicon: abi.spill_frame(auto)",
                        std::format("frame of {} B carries {} B of scratch (P={}, X={}), above max_scratch={}", cert.frame_bytes, used,
                                    std::popcount(cert.saved_gprs), std::popcount(cert.saved_xmms), pol.max_scratch));
                }
            }
        } else {
            leaf_exit_checks(cert.listing, dec.info, dec.ymm_used, dec.nt_stores_used, targets, cert.diagnostics);
        }
    }
    check_div_guards(cert.listing, dec.info, cert.diagnostics);
    check_rt_caps(pol, 0, cert.diagnostics);
    if (pol.rt.wcet_budget != 0 && cert.diagnostics.empty()) {
        auto w = WcetAnalyzer(cert.listing, dec.info, {}, &pol.rt, "entry").run();
        if (w.diagnostics.empty()) check_wcet_budget(pol, w.cycles, cert);
        if (w.diagnostics.empty()) cert.wcet_breakdown.push_back(std::move(w.breakdown));  // Phase 4.7C (not digested)
        cert.diagnostics.insert(cert.diagnostics.end(), w.diagnostics.begin(), w.diagnostics.end());
    }
    cert.verified = cert.diagnostics.empty();
    cert.cert_digest = compute_cert_digest(cert);
    return cert;
}

// Multi-function verification (PHASE_2_2_SPEC 4.2): span layout, canonical nop gaps, per-function leaf /
// spill-frame invariants, direct calls only to helper entries from 16-byte-aligned call sites, and the
// static call graph (acyclic, bounded depth and worst-case stack).
inline VerificationCertificate verify_x64_multi(std::span<const uint8_t> code, const Digest& ir_hash, const X64Policy& pol,
                                                std::vector<FunctionSpan> spans) {
    VerificationCertificate cert;
    cert.sha256_code = sha256(code);
    cert.sha256_ir = ir_hash;
    cert.code_size = code.size();
    cert.uses_call_graph = pol.call_graph;
    if (spans.empty()) {
        spans.push_back(FunctionSpan{"entry", 0, uint32_t(std::min<size_t>(code.size(), UINT32_MAX)), pol.spill_frame, pol.spill_auto,
                                     pol.max_scratch, pol.spill_gprs, pol.spill_xmms, pol.spill_auto ? pol.local_bytes : 0u});
    }
    cert.fn_count = uint32_t(spans.size());
    cert.uses_spill_frame = spans.front().has_spill_frame;
    cert.fn_spans = spans;
    cert.granted_caps = pol.granted_caps;
    cert.uses_watchdog = (pol.granted_caps & kCapWatchdog) != 0;
    cert.rt = pol.rt;
    // Phase 2.4: the canonical capability gate is exactly the final span named __jot_cap_gate (never the entry).
    const size_t gi = spans.size() > 1 && spans.back().name == kCapGateSpanName ? spans.size() - 1 : spans.size();
    const bool gate = gi < spans.size();
    auto& D = cert.diagnostics;
    auto add = [&](std::string c, std::string where, std::string msg) { D.push_back(Diagnostic{std::move(c), std::move(where), std::move(msg)}); };
    auto at = [](uint64_t pc) { return std::format("pc=0x{:04x}", pc); };
    auto finish = [&]() {
        cert.inst_count = cert.listing.size();
        cert.verified = D.empty();
        cert.cert_digest = compute_cert_digest(cert);
        return cert;
    };

    // ---- (1) span layout: [0, size) = span0 gap span1 gap ... spanN, ascending, disjoint ------------
    std::string layout;
    if (code.empty()) {
        add("abi.empty", "unit", "empty code unit");
        layout = "empty code buffer";
    } else if (code.size() >= UINT32_MAX) {
        layout = "code buffer exceeds 4 GiB";
    } else if (spans.size() - size_t(gate) > pol.max_functions) {
        layout = std::format("{} functions exceed the limit of {}", spans.size() - size_t(gate), pol.max_functions);
    } else {
        std::set<std::string> names;
        uint64_t end = 0;
        for (size_t i = 0; i < spans.size() && layout.empty(); ++i) {
            const FunctionSpan& s = spans[i];
            if (i == 0 && s.offset != 0) layout = "the entry function (spans[0]) must start at offset 0";
            else if (s.size == 0) layout = std::format("function '{}' is empty", s.name);
            else if (i > 0 && s.offset < end) layout = std::format("function '{}' overlaps or precedes its predecessor", s.name);
            else if (i > 0 && s.offset % 64 != 0) layout = std::format("helper function '{}' at offset {} is not 64-byte aligned", s.name, s.offset);
            else if (uint64_t(s.offset) + s.size > code.size()) layout = std::format("function '{}' lies outside the buffer", s.name);
            else if (s.name.empty() || !names.insert(s.name).second) layout = std::format("function name '{}' is empty or not unique", s.name);
            else if (s.name == kCapGateSpanName && i != gi) layout = "__jot_cap_gate must be the final span of the buffer (never the entry)";
            else if (i == gi && (s.has_spill_frame || s.spill_auto)) layout = "__jot_cap_gate carries no spill-frame policy";
            else if (s.spill_auto && (!s.has_spill_frame || s.max_scratch > kSpillAutoMaxScratch || s.max_scratch % 8 != 0)) {
                layout = std::format("function '{}': invalid automatic spill-frame policy", s.name);
            }
            end = uint64_t(s.offset) + s.size;
        }
        if (layout.empty() && end != code.size()) layout = "the last function must end at the end of the buffer";
    }
    if (!layout.empty()) {
        add("cfi.span_layout", "unit", layout);
        return finish();
    }

    // ---- (2) per-function decode & verification --------------------------------------------------
    struct Fn {
        uint16_t gprs = 0;
        uint32_t frame = 0;
        std::vector<size_t> callees;
        // Phase 4.1A (req proof.wcet_cycles only): the decoded body and the callee of each call instruction
        std::vector<DecodedInst> listing;
        std::vector<InstInfo> info;
        std::map<size_t, size_t> calls;
        std::map<size_t, uint32_t> gate_ops;  // Phase 4.9B: the checked op id of each gate call
    };
    std::vector<Fn> fns(spans.size());
    size_t pos = 0;
    auto decode_gap = [&](size_t a, size_t b) {
        Decoder g(code.subspan(a, b - a), false, a, false);
        g.run();
        bool ok = !g.fatal && g.diags.empty();
        for (const DecodedInst& i : g.insts) {
            ok = ok && canonical_nop(code.subspan(i.offset, i.length));
            cert.listing.push_back(i);
        }
        cert.used_gprs |= g.used_gprs;
        cert.used_vecs |= g.used_vecs;
        if (!ok) {
            add("cfi.gap_bytes", at(a),
                std::format("bytes [0x{:04x}, 0x{:04x}) between functions are not canonical multi-byte nop padding", a, b));
        }
    };
    for (size_t fi = 0; fi < spans.size(); ++fi) {
        const FunctionSpan& sp = spans[fi];
        if (pos < sp.offset) decode_gap(pos, sp.offset);
        pos = size_t(sp.offset) + sp.size;
        if (fi == gi) {
            // Phase 2.4: the gate is verified byte-for-byte (never decoded as user code: its `call [rip+6]` and the
            // 8-byte data slot exist nowhere else). 24 canonical bytes, 64-byte aligned, ending the buffer.
            if (sp.size != kCapGateBytes || sp.offset % 64 != 0 || uint64_t(sp.offset) + kCapGateBytes != code.size() ||
                !cap_gate_bytes_ok(code.subspan(sp.offset, sp.size))) {
                add("cap.gate_malformed", at(sp.offset),
                    std::format("__jot_cap_gate [0x{:04x}, +{}) is not the canonical 24-byte stub (sub rsp, 40; call [rip+6]; "
                                "add rsp, 40; ret; nop; 8 zero slot bytes) at a 64-byte-aligned offset ending the buffer",
                                sp.offset, sp.size));
                Decoder g(code.subspan(sp.offset, sp.size), false, sp.offset, false);
                g.run();
                cert.listing.insert(cert.listing.end(), g.insts.begin(), g.insts.end());
            } else {
                cap_gate_listing(sp.offset, cert.listing);
            }
            fns[fi].frame = kCapGateFrameBytes;  // stack[gate] = 40: a call to it occupies 8 + 40 = 48 B
            continue;
        }
        Decoder dec(code.subspan(sp.offset, sp.size), sp.has_spill_frame, sp.offset, pol.call_graph || gate, pol.allow_evex);
        dec.run();
        cert.uses_evex = cert.uses_evex || dec.evex_used;
        VerificationCertificate fc;  // this function's listing / frame facts / diagnostics (absolute pcs)
        fc.diagnostics = std::move(dec.diags);
        fc.listing = dec.insts;
        auto& FD = fc.diagnostics;
        auto fadd = [&](std::string c, std::string where, std::string msg) { FD.push_back(Diagnostic{std::move(c), std::move(where), std::move(msg)}); };
        if (!dec.fatal) {
            std::set<int64_t> starts, targets;
            for (const DecodedInst& i : fc.listing) starts.insert(static_cast<int64_t>(i.offset));
            const int64_t lo = sp.offset, hi = lo + int64_t(sp.size);
            for (const DecodedInst& i : fc.listing) {
                if (i.flow != Flow::Jcc && i.flow != Flow::Jmp) continue;
                if (i.target < lo || i.target >= hi) {
                    fadd("cfi.branch_out_of_bounds", at(i.offset),
                         std::format("{} target {} lies outside function '{}' [0x{:04x}, 0x{:04x})", i.mnemonic, i.target, sp.name, lo, hi));
                } else if (!starts.count(i.target)) {
                    fadd("cfi.branch_misaligned", at(i.offset),
                         std::format("{} target 0x{:04x} is not a decoded instruction boundary", i.mnemonic, i.target));
                } else {
                    targets.insert(i.target);
                }
            }
            if (fc.listing.back().flow != Flow::Ret) {
                fadd("abi.no_ret", at(fc.listing.back().offset),
                     std::format("final instruction of function '{}' must be ret (no fall-through)", sp.name));
            }
            if (sp.has_spill_frame) {
                verify_spill_frame(dec, fc, targets, sp.spill_auto, sp.spill_auto ? sp.local_bytes : 0u);
                if (sp.spill_auto) {
                    const uint32_t used = fc.scratch_bytes;
                    if (used > sp.max_scratch + sp.local_bytes) {
                        fadd("abi.spill_scratch_exceeded", at(sp.offset),
                             std::format("function '{}': frame of {} B carries {} B of scratch, above max_scratch={}", sp.name,
                                         fc.frame_bytes, used, sp.max_scratch));
                    }
                } else if (fc.saved_gprs != sp.expected_gprs || fc.saved_xmms != sp.expected_xmms ||
                           fc.frame_bytes != spill_frame_bytes(sp.expected_gprs, sp.expected_xmms, sp.max_scratch) ||
                           fc.scratch_bytes > sp.max_scratch) {
                    fadd("abi.spill_frame_mismatch", at(sp.offset),
                         std::format("function '{}': frame (gprs=0x{:04x}, xmms=0x{:04x}, {} B) != declared (gprs=0x{:04x}, xmms=0x{:04x}, {} B)",
                                     sp.name, fc.saved_gprs, fc.saved_xmms, fc.frame_bytes, sp.expected_gprs, sp.expected_xmms,
                                     spill_frame_bytes(sp.expected_gprs, sp.expected_xmms, sp.max_scratch)));
                }
            } else {
                leaf_exit_checks(fc.listing, dec.info, dec.ymm_used, dec.nt_stores_used, targets, FD);
                fc.writes_memory = dec.writes_mem;
            }
            // Direct calls: E8 rel32 to the entry of a helper (spans[j], j >= 1) from a 16-byte-aligned rsp.
            const unsigned P = unsigned(std::popcount(fc.saved_gprs));
            const bool aligned = sp.has_spill_frame && (8u + 8u * P + fc.frame_bytes) % 16u == 0;
            for (size_t k = 0; k < fc.listing.size(); ++k) {
                if (!dec.info[k].is_call) continue;
                const int64_t t = fc.listing[k].target;
                // spans are ascending and disjoint (layout check above)
                const auto hit = std::lower_bound(spans.begin() + 1, spans.end(), t, [](const FunctionSpan& q, int64_t v) { return int64_t(q.offset) < v; });
                const size_t j = hit != spans.end() && int64_t(hit->offset) == t ? size_t(hit - spans.begin()) : spans.size();
                fns[fi].calls[k] = j;
                if (gate && j == gi) {
                    // Phase 2.4 capability site: `mov ecx, <CapOpId>` (exactly B9 id) immediately before the call,
                    // no branch landing on the call (it would skip the mov), op id 1..8 granted by @cap.grant.
                    const DecodedInst& c = fc.listing[k];
                    const bool mov_ok = k > 0 && fc.listing[k - 1].length == 5 && fc.listing[k - 1].offset + 5 == c.offset &&
                                        code[fc.listing[k - 1].offset] == 0xB9;
                    if (!mov_ok) {
                        fadd("cap.missing_op_id", at(c.offset), "call __jot_cap_gate must be immediately preceded by `mov ecx, <CapOpId>` (B9 imm32)");
                    } else if (targets.count(int64_t(c.offset))) {
                        fadd("cap.missing_op_id", at(c.offset), "a branch targets the call __jot_cap_gate, bypassing its `mov ecx, <CapOpId>`");
                    } else {
                        const size_t m = fc.listing[k - 1].offset;
                        const uint32_t op = uint32_t(code[m + 1]) | (uint32_t(code[m + 2]) << 8) | (uint32_t(code[m + 3]) << 16) |
                                            (uint32_t(code[m + 4]) << 24);
                        const uint32_t bit = required_cap_bit(op);
                        fns[fi].gate_ops[k] = op;
                        if (pol.rt.wcet_budget != 0 && op != kOpClockNs && !hal_op_bounded(op)) {
                            // Phase 4.4.5: the 120-cycle gate charge holds for cap.clock_ns (Phase 4.9B: the 200-cycle one for the
                            // six O(1) HAL operations) only; every other operation (cap.sleep_ns included, even under
                            // @cap.grant(clock)) may block or run unboundedly
                            fadd("wcet.blocking_cap", at(c.offset),
                                 std::format("req proof.wcet_cycles: call __jot_cap_gate with op id {} ({}): only cap.clock_ns and the O(1) HAL "
                                             "operations are bounded, non-blocking gate operations",
                                             op, bit == kCapNone ? std::string_view("?") : cap_op_name(op)));
                        }
                        if (pol.rt.zero_alloc && op == kOpLastError) {
                            fadd("rt.forbidden_cap", at(c.offset), "req proof.zero_alloc(): call __jot_cap_gate with op id 54 (cap.last_error)");
                        }
                        if (bit == kCapNone || (bit & kIoCapsMask) == 0 || (bit & pol.granted_caps) == 0) {
                            fadd("cap.ungranted_op", at(c.offset),
                                 bit == kCapNone ? std::format("capability operation id {} is not a CapOpId (1..{})", op, kCapOpLast)
                                                 : std::format("cap.{} requires @cap.grant({}), the unit grants @cap.grant({})", cap_op_name(op),
                                                               cap_mask_text(bit), cap_mask_text(pol.granted_caps)));
                        } else {
                            cert.used_caps |= cap_used_bits(bit, pol.granted_caps);
                        }
                    }
                    fns[fi].callees.push_back(j);
                } else if (!pol.call_graph) {
                    fadd("abi.call", at(fc.listing[k].offset),
                         "call (stack push) to anything but __jot_cap_gate requires abi.call_graph(...)");
                } else if (j == spans.size()) {
                    fadd("cfi.call_target", at(fc.listing[k].offset),
                         std::format("call target {} is not the entry of a helper function (spans[1..]; never the entry unit, "
                                     "mid-function or outside the buffer)", t));
                } else {
                    fns[fi].callees.push_back(j);
                }
                if (!aligned) {
                    fadd("abi.call_misaligned", at(fc.listing[k].offset),
                         std::format("call in '{}': rsp is not 16-byte aligned at the call site (requires a canonical spill frame with "
                                     "(8 + 8*P + frame_bytes) % 16 == 0; P={}, frame_bytes={})", sp.name, P, fc.frame_bytes));
                }
            }
        }
        check_div_guards(fc.listing, dec.info, FD);
        fns[fi].gprs = fc.saved_gprs;
        fns[fi].frame = fc.frame_bytes;
        if (fi == 0) {
            cert.saved_gprs = fc.saved_gprs;
            cert.saved_xmms = fc.saved_xmms;
            cert.frame_bytes = fc.frame_bytes;
            cert.scratch_bytes = fc.scratch_bytes;
        }
        cert.used_gprs |= dec.used_gprs;
        cert.used_vecs |= dec.used_vecs;
        cert.writes_memory = cert.writes_memory || fc.writes_memory;
        cert.uses_nt_stores = cert.uses_nt_stores || dec.nt_stores_used;
        cert.listing.insert(cert.listing.end(), fc.listing.begin(), fc.listing.end());
        D.insert(D.end(), FD.begin(), FD.end());
        if (pol.rt.wcet_budget != 0) {
            fns[fi].listing = std::move(fc.listing);
            fns[fi].info = std::move(dec.info);
        }
    }

    // ---- (2b) Phase 2.4: the gate is licensed only by an I/O capability -----------------------------
    if (gate) {
        cert.uses_cap_gate = true;
        cert.cap_gate_offset = spans[gi].offset;
        cert.cap_slot_offset = spans[gi].offset + kCapGateSlotOffset;
        if ((pol.granted_caps & kIoCapsMask) == 0) {
            add("cap.gate_forbidden", at(spans[gi].offset),
                std::format("__jot_cap_gate in a @cap.grant({}) unit: only stdio / fs_read / fs_write / clock / args / serial / irq / mmio ... "
                            "grant I/O through the gate",
                            cap_mask_text(pol.granted_caps)));
        }
        if (pol.has_cap_gate && pol.cap_gate_offset != spans[gi].offset) {
            add("cap.gate_malformed", at(spans[gi].offset),
                std::format("__jot_cap_gate at 0x{:04x}, policy expects 0x{:04x}", spans[gi].offset, pol.cap_gate_offset));
        }
    } else if (pol.has_cap_gate) {
        add("cap.gate_malformed", "unit", "the policy declares a __jot_cap_gate, but the final span is not one");
    }

    // ---- (2c) Phase 4.4B: the parallel worker table: helper spans from which no call path reaches the gate ----------
    if (!pol.parallel.empty()) {
        if (!gate || (pol.granted_caps & kCapParallel) == 0) {
            add("cap.parallel_ungranted", "unit", "a parallel worker table needs @cap.grant(parallel) and a __jot_cap_gate");
        }
        if (pol.parallel.size() > kParallelMaxWorkers) add("cap.parallel_table", "unit", "more than 64 parallel workers");
        for (const ParallelSlot& w : pol.parallel) {
            const size_t j = w.span;
            if (j == 0 || j >= spans.size() || (gate && j == gi) || w.in_bytes == 0 || w.out_bytes == 0 ||
                w.in_bytes > (uint64_t(1) << 40) || w.out_bytes > (uint64_t(1) << 40)) {
                add("cap.parallel_table", "unit", std::format("parallel worker span {} is not a helper function with region extents", j));
                continue;
            }
            std::vector<uint8_t> seen(spans.size(), 0);
            std::vector<size_t> todo{j};
            seen[j] = 1;
            bool reaches_gate = false;
            while (!todo.empty() && !reaches_gate) {
                const size_t f = todo.back();
                todo.pop_back();
                for (size_t q : fns[f].callees) {
                    if (gate && q == gi) reaches_gate = true;
                    if (q < spans.size() && !seen[q]) {
                        seen[q] = 1;
                        todo.push_back(q);
                    }
                }
            }
            if (reaches_gate) {
                add("cap.parallel_impure", at(spans[j].offset),
                    std::format("parallel worker '{}' reaches __jot_cap_gate: a worker must be pure (@cap.grant(none))", spans[j].name));
            }
        }
        cert.parallel_workers = pol.parallel;
    }

    // ---- (3) static call graph: acyclic, worst-case depth and stack ----------------------------------
    //   stack[i] = frame_bytes[i] + 8*P_i + max_{i -> j} (8 + stack[j])   (bytes below i's return address)
    const size_t n = spans.size();
    std::vector<uint8_t> color(n, 0);
    std::vector<uint64_t> depth(n, 0), stack(n, 0);
    std::string cycle_at;
    auto dfs = [&](auto&& self, size_t i) -> void {
        color[i] = 1;
        uint64_t dmax = 0, smax = 0;
        for (size_t j : fns[i].callees) {
            if (color[j] == 1) {
                if (cycle_at.empty()) cycle_at = std::format("'{}' -> '{}'", spans[i].name, spans[j].name);
                continue;
            }
            if (color[j] == 0) self(self, j);
            dmax = std::max(dmax, depth[j] + 1);
            smax = std::max(smax, 8 + stack[j]);
        }
        depth[i] = dmax;
        stack[i] = uint64_t(fns[i].frame) + 8u * uint64_t(std::popcount(fns[i].gprs)) + smax;
        color[i] = 2;
    };
    for (size_t i = 0; i < n; ++i) {
        if (color[i] == 0) dfs(dfs, i);
    }
    if (!cycle_at.empty()) {
        add("cfi.call_cycle", "call graph", std::format("the static call graph has a cycle through {} (recursion is never verified)", cycle_at));
    } else {
        cert.call_graph_depth = uint32_t(std::min<uint64_t>(depth[0], UINT32_MAX));
        cert.call_graph_max_stack = uint32_t(std::min<uint64_t>(stack[0], UINT32_MAX));
        for (size_t i = 0; i < n; ++i) cert.fn_stack_bytes.push_back(uint32_t(std::min<uint64_t>(stack[i], UINT32_MAX)));
        // Phase 4.6A: a chain of frames may take more than one page, so no frame may step over the guard page. The lowest push
        // is stored; the next store of a function with a full 4096-byte frame that calls is the return address 4104 B below it.
        for (size_t i = 0; i < n; ++i) {
            if (!fns[i].callees.empty() && uint64_t(fns[i].frame) + 8 > kSpillMaxFrame) {
                add("abi.stack_bound_exceeded", std::format("function '{}'", spans[i].name),
                    std::format("a frame of {} B plus the return address of a call exceeds the {} B a function may step down at once "
                                "(one guard page)", fns[i].frame, kSpillMaxFrame));
            }
        }
        if (pol.call_graph && depth[0] > pol.max_depth) {
            add("abi.call_depth_exceeded", "call graph",
                std::format("worst-case call depth {} exceeds abi.call_graph(max_depth={})", depth[0], pol.max_depth));
        }
        // Phase 4.3: the local.buf bytes along the deepest chain are added to the declared bounds (<= 16384 B in total)
        std::vector<uint64_t> lreach(n, 0);
        for (size_t i = n; i-- > 0;) {
            std::vector<char> seen(n, 0);
            auto lr = [&](auto&& self, size_t k) -> uint64_t {
                if (seen[k]) return lreach[k];
                seen[k] = 1;
                uint64_t m = 0;
                for (size_t j : fns[k].callees) m = std::max(m, self(self, j));
                return lreach[k] = uint64_t(spans[k].local_bytes) + m;
            };
            lr(lr, i);
        }
        uint64_t limit = pol.call_graph ? std::min<uint64_t>(pol.max_stack_bytes, kCallGraphMaxStack) : kSpillMaxFrame;
        if (lreach[0] != 0) limit = std::min<uint64_t>(limit + lreach[0], kCallGraphMaxStackLocal);
        if (stack[0] > limit) {
            add("abi.stack_bound_exceeded", "call graph",
                std::format("worst-case stack of {} B exceeds the bound of {} B (max_stack_bytes{}, one 4 KiB guard page per frame)", stack[0],
                            limit, lreach[0] != 0 ? std::format(" + {} B of local.buf", lreach[0]) : std::string()));
        }
        // Phase 2.2 @fn proof.stack_bound(B): transitive worst-case stack of each helper (see X64Policy).
        const size_t nb = gate ? n - 1 : n;  // the gate carries no proof.stack_bound (its 40 B frame is fixed)
        if (!pol.fn_stack_bounds.empty() && pol.fn_stack_bounds.size() != nb) {
            add("abi.fn_stack_bound_exceeded", "call graph",
                std::format("{} proof.stack_bound values for {} functions: every function needs exactly one bound",
                            pol.fn_stack_bounds.size(), nb));
        } else if (!pol.fn_stack_bounds.empty()) {
            for (size_t i = 0; i < nb; ++i) {
                const uint64_t fb = lreach[i] != 0 && pol.fn_stack_bounds[i] != UINT32_MAX
                                        ? std::min<uint64_t>(uint64_t(pol.fn_stack_bounds[i]) + lreach[i], kCallGraphMaxStackLocal)
                                        : uint64_t(pol.fn_stack_bounds[i]);
                if (stack[i] > fb) {
                    add("abi.fn_stack_bound_exceeded", std::format("@fn {}", spans[i].name),
                        std::format("function '{}' needs {} B of stack below its return address (frame {} B + {} pushes + "
                                    "deepest callee chain), above its proof.stack_bound({})",
                                    spans[i].name, stack[i], fns[i].frame, std::popcount(fns[i].gprs), pol.fn_stack_bounds[i]));
                }
            }
        }
    }

    // ---- (4) Phase 4.1A: wcet[i] = the function's own paths with 2 + wcet[callee] per call ------------
    check_rt_caps(pol, cert.used_caps, D);
    if (pol.rt.wcet_budget != 0 && D.empty()) {
        std::vector<std::optional<uint64_t>> wcet(n);
        std::vector<VerificationCertificate::WcetBreakdown> breakdown(n);  // Phase 4.7C
        auto visit = [&](auto&& self, size_t i) -> uint64_t {  // acyclic, checked above
            if (!wcet[i]) {
                std::map<size_t, uint64_t> cost;
                for (const auto& [k, j] : fns[i].calls) {
                    const auto op = fns[i].gate_ops.find(k);
                    cost[k] = j != gi ? sat_add(2, self(self, j)) : op != fns[i].gate_ops.end() ? gate_call_cost(op->second) : kWcetHalCall;
                }
                auto w = WcetAnalyzer(fns[i].listing, fns[i].info, cost, i == 0 ? &pol.rt : nullptr, spans[i].name).run();
                D.insert(D.end(), w.diagnostics.begin(), w.diagnostics.end());
                wcet[i] = w.cycles;
                for (auto& c : w.breakdown.callee_breakdown) {  // Phase 4.7C: name the callees (explanation only)
                    for (const auto& [k, j] : fns[i].calls) {
                        if (k == c.inst) c.callee = j == gi ? std::string("__jot_cap_gate") : std::string(spans[j].name);
                    }
                }
                breakdown[i] = std::move(w.breakdown);
            }
            return *wcet[i];
        };
        const uint64_t cycles = visit(visit, 0);
        if (D.empty()) check_wcet_budget(pol, cycles, cert);
        if (D.empty()) {
            for (auto& b : breakdown) {
                if (!b.fn.empty()) cert.wcet_breakdown.push_back(std::move(b));
            }
        }
    }
    return finish();
}

}  // namespace tcb_detail

// Full machine-code verification. Single-function units (no abi.call_graph, at most one span) take exactly
// the Phase 1 .. 2.1 path; a multi-function buffer (spans.size() > 1) or an abi.call_graph unit is verified
// per function with the static call graph (PHASE_2_2_SPEC 4.2).
inline VerificationCertificate verify_x64(std::span<const uint8_t> code, const Digest& ir_hash, const X64Policy& pol,
                                          std::span<const FunctionSpan> spans = {}) {
    if (!pol.call_graph && !pol.has_cap_gate && spans.size() <= 1) return tcb_detail::verify_x64_single(code, ir_hash, pol);
    return tcb_detail::verify_x64_multi(code, ir_hash, pol, std::vector<FunctionSpan>(spans.begin(), spans.end()));
}

// Verification policy an IR contract licenses.
// ir: the unit itself (its req proof.size bounds feed the WCET analysis); without it every argument is unbounded.
inline X64Policy x64_policy(const IrContract& ct, const UnitIR* ir = nullptr) {
    X64Policy p;
    p.rt.zero_alloc = ct.zero_alloc;
    p.rt.wcet_budget = ct.wcet_budget;
    if (ct.wcet_budget != 0) {
        p.rt.ctx_gpr = ct.ctx_gpr;
        for (const auto& q : ct.params) {
            const bool u64 = !q.is_region && q.scalar == ScalarTy::U64 && q.type_text == "u64";
            const uint64_t hi = u64 && ir ? tcb_detail::axiom_size_bound(*ir, q.name).value_or(UINT64_MAX) : UINT64_MAX;
            p.rt.arg_max.push_back(hi);
            if (q.in_gpr >= 0) p.rt.gpr_max[size_t(q.in_gpr)] = hi;
        }
    }
    p.spill_frame = ct.has_spill_frame;
    p.spill_auto = ct.spill_auto;
    p.max_scratch = ct.spill_auto ? ct.spill_max_scratch : ct.spill_scratch_bytes;
    p.spill_gprs = ct.spill_save_gprs;
    p.spill_xmms = ct.spill_save_xmms;
    p.call_graph = ct.has_call_graph;
    p.max_functions = kMaxUnitFunctionSpans;
    p.granted_caps = ct.granted_caps;
    p.local_bytes = ct.local_bytes;  // Phase 4.3
    if (ct.has_call_graph) {
        p.max_depth = ct.call_max_depth;
        p.max_stack_bytes = ct.call_max_stack_bytes;
    }
    if (!ct.fns.empty()) {
        p.fn_stack_bounds.push_back(UINT32_MAX);  // entry unit: bounded by abi.call_graph(max_stack_bytes)
        for (const auto& f : ct.fns) p.fn_stack_bounds.push_back(f.stack_bound);
    }
    for (const auto& w : ct.parallel_workers) p.parallel.push_back(ParallelSlot{w.fn_index, w.in_bytes, w.out_bytes});  // Phase 4.4B
    p.allow_evex = ct.allow_evex;  // v0.5.4 (M-3)
    return p;
}

// Phase 2.2: the FunctionSpan list of a @module buffer, derived from the IR and the bytes alone (used by
// certify_unit when the caller passes no spans). Policies come from the IR: the entry span carries the
// unit's abi.spill_frame, every @fn span the automatic helper frame (fn_span_max_scratch). Boundaries:
// a linear decode of the whole buffer; a function ends at a `ret` whose following bytes are canonical nop
// padding up to the next 64-byte boundary, where the next function begins. Fails closed (nullopt) unless
// exactly 1 + fns.size() functions result -- every derived span is then fully verified by verify_x64.
// Phase 2.4: offset of a canonical __jot_cap_gate ending the buffer (64-byte aligned, zero slot), if any.
inline std::optional<uint32_t> detect_cap_gate(std::span<const uint8_t> code) {
    if (code.size() <= kCapGateBytes || code.size() >= UINT32_MAX) return std::nullopt;
    const size_t off = code.size() - kCapGateBytes;
    if (off % 64 != 0 || !tcb_detail::cap_gate_bytes_ok(code.subspan(off))) return std::nullopt;
    return uint32_t(off);
}

// Phase 2.4: end of the code before a gate: the last `ret` followed only by canonical nop padding (nullopt if the
// bytes do not decode or no such ret exists; verification of the derived spans then fails closed).
inline std::optional<uint32_t> function_extent(std::span<const uint8_t> code, bool allow_evex = false) {
    if (code.empty() || code.size() >= UINT32_MAX) return std::nullopt;
    tcb_detail::Decoder dec(code, true, 0, true, allow_evex);
    dec.run();
    if (dec.fatal || dec.insts.empty()) return std::nullopt;
    size_t k = dec.insts.size();
    while (k > 0 && tcb_detail::canonical_nop(code.subspan(dec.insts[k - 1].offset, dec.insts[k - 1].length))) --k;
    if (k == 0 || dec.insts[k - 1].flow != Flow::Ret) return std::nullopt;
    return uint32_t(dec.insts[k - 1].offset + dec.insts[k - 1].length);
}

inline std::optional<std::vector<FunctionSpan>> derive_module_spans(const IrContract& ct, std::span<const uint8_t> code) {
    if (ct.fns.empty() || code.empty() || code.size() >= UINT32_MAX) return std::nullopt;
    tcb_detail::Decoder dec(code, true, 0, true, ct.allow_evex);
    dec.run();
    if (dec.fatal) return std::nullopt;
    const auto& L = dec.insts;
    std::vector<std::pair<uint32_t, uint32_t>> bounds;  // (offset, size)
    uint32_t start = 0;
    for (size_t k = 0; k < L.size(); ++k) {
        if (L[k].flow != Flow::Ret) continue;
        const uint32_t end = uint32_t(L[k].offset + L[k].length);
        size_t j = k + 1;
        while (j < L.size() && L[j].offset % 64 != 0 && tcb_detail::canonical_nop(code.subspan(L[j].offset, L[j].length))) ++j;
        const bool last = j >= L.size();
        if (!last && L[j].offset % 64 != 0) continue;  // a ret inside a function (more code follows)
        bounds.emplace_back(start, end - start);
        if (last) break;
        start = uint32_t(L[j].offset);
        k = j - 1;
    }
    if (bounds.size() != 1 + ct.fns.size() || uint64_t(bounds.back().first) + bounds.back().second != code.size()) return std::nullopt;
    std::vector<FunctionSpan> spans;
    spans.push_back(FunctionSpan{ct.unit, 0, bounds[0].second, ct.has_spill_frame, ct.spill_auto,
                                 ct.spill_auto ? ct.spill_max_scratch : ct.spill_scratch_bytes, ct.spill_save_gprs, ct.spill_save_xmms,
                                 ct.spill_auto ? ct.local_bytes : 0u});
    for (size_t i = 0; i < ct.fns.size(); ++i) {
        spans.push_back(FunctionSpan{ct.fns[i].name, bounds[i + 1].first, bounds[i + 1].second, true, true,
                                     fn_span_max_scratch(ct.fns[i].stack_bound), 0, 0, ct.fns[i].local_bytes});
    }
    return spans;
}

inline VerificationCertificate verify_x64(std::span<const uint8_t> code, const Digest& ir_hash, const IrContract& ct,
                                          std::span<const FunctionSpan> spans = {}) {
    return verify_x64(code, ir_hash, x64_policy(ct), spans);
}

// allow_spill_frame = false: the zero-stack, volatile-only leaf policy (unchanged).
// allow_spill_frame = true : the canonical structured frame grammar (verify_spill_frame above).
// spans (Phase 2.2, optional): a multi-function buffer without call graph (E8 stays abi.call).
inline VerificationCertificate verify_machine_code(std::span<const uint8_t> code, const Digest& ir_hash = Digest{},
                                                   bool allow_spill_frame = false, std::span<const FunctionSpan> spans = {}) {
    X64Policy pol;
    pol.spill_frame = allow_spill_frame;
    return verify_x64(code, ir_hash, pol, spans);
}

// Zero-trust re-derivation of a certificate from the exact bytes (loader, proof cache): the digest-bound
// policy facts (uses_spill_frame, uses_call_graph, fn_spans) select the same verification path. The call
// graph's depth / stack are measured values (independent of the IR limits), so the re-derived digest is
// identical for a certificate that passed under any limits.
inline VerificationCertificate reverify_machine_code(std::span<const uint8_t> code, const VerificationCertificate& c) {
    X64Policy pol;
    pol.spill_frame = c.uses_spill_frame;
    pol.call_graph = c.uses_call_graph;
    pol.max_functions = kMaxUnitFunctionSpans;
    pol.granted_caps = c.granted_caps;  // Phase 2.4: digest-bound grant and gate position
    pol.has_cap_gate = c.uses_cap_gate;
    pol.cap_gate_offset = c.cap_gate_offset;
    pol.rt = c.rt;  // Phase 4.1A: digest-bound requirements and argument bounds
    pol.local_bytes = c.local_bytes;  // Phase 4.3
    if (c.uses_spill_frame && c.local_bytes != 0 && c.fn_spans.empty()) {
        pol.spill_auto = true;
        pol.max_scratch = kSpillAutoMaxScratch;
    }
    pol.parallel = c.parallel_workers;  // Phase 4.4B
    pol.allow_evex = c.uses_evex;       // v0.5.4 (M-3)
    return verify_x64(code, c.sha256_ir, pol, c.fn_spans);
}

// Phase 4.7C (PHASE_4_7_SPEC section C3): the first instruction a diagnostic is about. The buffer is decoded again, span by
// span (the __jot_cap_gate span and its sealed slot are skipped), only when a binding diagnostic is reported: the
// certificate and its digest are not involved. Returns -1 when no instruction matches.
namespace tcb_detail {
template <class Pred>
inline int64_t first_offending_pc(std::span<const uint8_t> code, std::span<const FunctionSpan> spans, Pred&& pred,
                                  bool allow_evex = false) {
    std::vector<std::pair<size_t, size_t>> parts;
    for (const FunctionSpan& f : spans) {
        if (f.name == kCapGateSpanName || f.offset >= code.size()) continue;
        parts.emplace_back(f.offset, std::min<size_t>(f.size, code.size() - f.offset));
    }
    if (parts.empty()) parts.emplace_back(0, code.size());
    for (const auto& [off, n] : parts) {
        Decoder dec(code.subspan(off, n), true, off, true, allow_evex);
        dec.run();
        for (size_t i = 0; i < dec.insts.size() && i < dec.info.size(); ++i) {
            if (pred(dec.insts[i], dec.info[i])) return int64_t(dec.insts[i].offset);
        }
    }
    return -1;
}
}  // namespace tcb_detail

// Combined certificate: IR obligations + machine code + IR/code ABI & mutability binding.
// spans (Phase 2.2): the function layout of a @module buffer (entry unit first, then each @fn in order).
inline VerificationCertificate certify_unit(const UnitIR& ir, std::span<const uint8_t> code, std::span<const FunctionSpan> spans = {}) {
    const IrCheckResult irc = verify_ir(ir);
    const IrContract& ct = irc.contract;
    X64Policy pol = x64_policy(ct, &ir);
    std::vector<FunctionSpan> synth;
    bool derive_failed = false;
    // Phase 2.4: a buffer ending in the canonical gate is split into its functions + the __jot_cap_gate span (the
    // gate is then verified against the unit's @cap.grant: cap.gate_forbidden for a pure / watchdog-only unit).
    const auto gate = spans.empty() ? detect_cap_gate(code) : std::nullopt;
    if (gate) {
        pol.has_cap_gate = true;
        pol.cap_gate_offset = *gate;
    }
    const std::span<const uint8_t> body = gate ? code.first(*gate) : code;
    const uint32_t body_end = gate ? function_extent(body, ct.allow_evex).value_or(*gate) : uint32_t(std::min<size_t>(code.size(), UINT32_MAX));
    if (spans.empty() && !ct.fns.empty()) {  // Phase 2.2 @module: spans derived from the IR + bytes
        if (auto d = derive_module_spans(ct, body.first(body_end))) synth = std::move(*d);
        else derive_failed = true;
    }
    if (spans.empty() && synth.empty() && (ct.has_call_graph || gate)) {
        synth.push_back(FunctionSpan{ct.unit.empty() ? std::string("entry") : ct.unit, 0, body_end, ct.has_spill_frame, ct.spill_auto,
                                     pol.max_scratch, ct.spill_save_gprs, ct.spill_save_xmms, ct.spill_auto ? ct.local_bytes : 0u});
    }
    if (gate) synth.push_back(FunctionSpan{std::string(kCapGateSpanName), *gate, kCapGateBytes, false, false, 0, 0, 0});
    if (!synth.empty()) spans = synth;
    VerificationCertificate cert = verify_x64(code, merkle_root(ir), pol, spans);
    if (derive_failed) {
        cert.diagnostics.push_back(Diagnostic{"abi.fn_span_mismatch", "@module",
                                              std::format("the code buffer does not split into the entry @unit + {} @fn helpers "
                                                          "(ret + canonical nop padding to a 64-byte boundary between functions)",
                                                          ct.fns.size())});
    }
    if (!irc.ok) {
        cert.diagnostics.insert(cert.diagnostics.begin(), irc.diagnostics.begin(), irc.diagnostics.end());
    } else {
        // Bind the decoded frame to the IR's abi.spill_frame contract (exact equality).
        if (ct.has_spill_frame && !ct.spill_auto) {
            const uint32_t want = spill_frame_bytes(ct.spill_save_gprs, ct.spill_save_xmms, ct.spill_scratch_bytes);
            if (!cert.uses_spill_frame || cert.saved_gprs != ct.spill_save_gprs || cert.saved_xmms != ct.spill_save_xmms ||
                cert.frame_bytes != want || cert.scratch_bytes > ct.spill_scratch_bytes) {
                cert.diagnostics.push_back(Diagnostic{
                    "abi.spill_frame_mismatch", "@silicon: abi.spill_frame",
                    std::format("machine-code frame (gprs=0x{:04x}, xmms=0x{:04x}, frame={} B) != IR contract (gprs=0x{:04x}, "
                                "xmms=0x{:04x}, frame={} B)",
                                cert.saved_gprs, cert.saved_xmms, cert.frame_bytes, ct.spill_save_gprs, ct.spill_save_xmms, want)});
            }
        }
        // Phase 2.2 automatic frame: the TCB bounded the actual scratch by max_scratch; it must be a frame unit.
        if (ct.spill_auto && !cert.uses_spill_frame) {
            cert.diagnostics.push_back(Diagnostic{"abi.spill_frame_mismatch", "@silicon: abi.spill_frame(auto)",
                                                  "IR declares abi.spill_frame(auto, ..) but the certificate is not a spill-frame unit"});
        }
        // Phase 2.2 module: the verified spans are exactly the entry unit + every @fn (in order), and the
        // entry span's frame policy is the IR's abi.spill_frame.
        if (cert.fn_spans.empty() && cert.local_bytes != (ct.spill_auto ? ct.local_bytes : 0u)) {
            cert.diagnostics.push_back(Diagnostic{"abi.spill_frame_mismatch", "@wave: local.buf",
                                                  std::format("certificate local area {} B != IR local.buf area {} B", cert.local_bytes, ct.local_bytes)});
        }
        if (!cert.fn_spans.empty()) {
            const FunctionSpan& e = cert.fn_spans.front();
            const bool policy_ok =
                e.has_spill_frame == ct.has_spill_frame && e.spill_auto == ct.spill_auto &&
                e.local_bytes == (ct.spill_auto ? ct.local_bytes : 0u) &&
                (!ct.has_spill_frame || (ct.spill_auto ? e.max_scratch == ct.spill_max_scratch
                                                       : e.max_scratch == ct.spill_scratch_bytes && e.expected_gprs == ct.spill_save_gprs &&
                                                             e.expected_xmms == ct.spill_save_xmms));
            if (!policy_ok) {
                cert.diagnostics.push_back(Diagnostic{"abi.spill_frame_mismatch", "@silicon: abi.spill_frame",
                                                      std::format("entry function span '{}' frame policy != IR abi.spill_frame", e.name)});
            }
            // Phase 2.4: the final __jot_cap_gate span is not a function of the IR.
            const size_t nspans = cert.fn_spans.size() - (cert.uses_cap_gate ? 1 : 0);
            bool names_ok = nspans == 1 + ct.fns.size() && e.name == ct.unit;
            for (size_t i = 0; names_ok && i < ct.fns.size(); ++i) {
                // Phase 2.2: each helper is verified under the IR-derived helper policy (automatic frame,
                // scratch bounded by its proof.stack_bound) -- never a weaker caller-chosen policy.
                const FunctionSpan& h = cert.fn_spans[i + 1];
                names_ok = h.name == ct.fns[i].name && h.has_spill_frame && h.spill_auto && h.local_bytes == ct.fns[i].local_bytes &&
                           h.max_scratch == fn_span_max_scratch(ct.fns[i].stack_bound) && h.expected_gprs == 0 && h.expected_xmms == 0;
            }
            if (!names_ok) {
                cert.diagnostics.push_back(Diagnostic{"abi.fn_span_mismatch", "@module",
                                                      std::format("{} verified function spans != entry @unit '{}' + {} @fn helpers (in order)",
                                                                  cert.fn_spans.size(), ct.unit, ct.fns.size())});
            }
        }
        // Bind machine code register usage & memory writes to the IR's declared contract.
        // rsp is frame-managed in a spill-frame unit (the frame verifier bounds every use).
        const bool any_frame = ct.has_spill_frame || std::any_of(cert.fn_spans.begin(), cert.fn_spans.end(),
                                                                 [](const FunctionSpan& s) { return s.has_spill_frame; });
        const uint16_t frame_regs = any_frame ? uint16_t(1u << 4) : uint16_t(0);
        const uint16_t extra_gprs = uint16_t(cert.used_gprs & ~irc.contract.allowed_gprs & ~frame_regs);
        const std::span<const FunctionSpan> at_spans = cert.fn_spans;
        // Phase 4.7C: each of these names the first instruction that breaks the binding (Diagnostic::pc, and "pc=" in the text)
        const auto with_pc = [&](Diagnostic d, int64_t pc) {
            d.pc = pc;
            if (pc >= 0) d.message += std::format(" (first at pc=0x{:04x})", pc);
            cert.diagnostics.push_back(std::move(d));
        };
        if (extra_gprs != 0) {
            for (unsigned r = 0; r < 16; ++r) {
                if ((extra_gprs >> r) & 1u) {
                    with_pc(Diagnostic{"abi.undeclared_reg", "@silicon: abi.reg_graph",
                                       std::format("machine code uses {} which is not declared in abi.reg_graph", tcb_detail::kGpr64[r])},
                            tcb_detail::first_offending_pc(code, at_spans, [&](const DecodedInst&, const tcb_detail::InstInfo& x) {
                                return ((x.gprs >> r) & 1u) != 0 || x.mem_base == int8_t(r);
                            }));
                }
            }
        }
        const uint16_t extra_vecs = uint16_t(cert.used_vecs & ~irc.contract.allowed_vecs);
        if (extra_vecs != 0) {
            for (unsigned r = 0; r < 16; ++r) {
                if ((extra_vecs >> r) & 1u) {
                    with_pc(Diagnostic{"abi.undeclared_reg", "@silicon: abi.reg_graph",
                                       std::format("machine code uses xmm/ymm{} which is not declared in abi.reg_graph", r)},
                            tcb_detail::first_offending_pc(code, at_spans, [&](const DecodedInst&, const tcb_detail::InstInfo& x) { return ((x.vecs >> r) & 1u) != 0; }));
                }
            }
        }
        if (cert.uses_nt_stores && irc.contract.nt_bypass_regions.empty()) {
            with_pc(Diagnostic{"abi.nt_undeclared", "@topology",
                               "machine code uses non-temporal stores (vmovntps), but @topology declares no "
                               "tier.residency(<region_mut>, nt_bypass)"},
                    tcb_detail::first_offending_pc(code, at_spans, [](const DecodedInst& d, const tcb_detail::InstInfo&) { return d.mnemonic.starts_with("vmovnt"); }));
        }
        if (cert.writes_memory && !irc.contract.has_mut_region) {
            with_pc(Diagnostic{"abi.write_to_readonly", "@axiom", "machine code stores to memory, but @axiom declares no region_mut<...> parameter"},
                    tcb_detail::first_offending_pc(code, at_spans, [](const DecodedInst&, const tcb_detail::InstInfo& x) { return x.writes_mem && !x.mem_rsp; }));
        }
        if (!cert.writes_memory && irc.contract.has_mut_region) {
            cert.diagnostics.push_back(
                Diagnostic{"abi.missing_mut_store", "@axiom",
                           "@axiom declares region_mut<...>, but machine code performs no memory store"});
        }
    }
    cert.verified = cert.diagnostics.empty();
    cert.cert_digest = compute_cert_digest(cert);
    return cert;
}

// Certificate integrity: digest must match the fields it binds.
inline bool certificate_intact(const VerificationCertificate& c) { return compute_cert_digest(c) == c.cert_digest; }

// Memory-effect discipline of the IR-lowered calling conventions (shared by the loader and the proof
// cache). The ABI tag selects how the caller passes and trusts its buffers, so the digest-bound store
// facts of the certificate must agree with it:
//   read-only ABIs (DotF32, ClampSumF32)        : no memory store at all (and hence no vmovntps);
//   mutable-output ABIs (AxpyF32, FilterGtF32,  : at least one memory store (the output region);
//     SpmvCsrF32, GemmMicro6x16F32)
//   non-temporal stores                         : only AxpyF32 (tier.residency(Y, nt_bypass)) or WaveGeneric.
// nullptr = consistent.
inline const char* abi_store_mismatch(const VerificationCertificate& c, abi::KernelAbi kind) {
    using K = abi::KernelAbi;
    switch (kind) {
        case K::DotF32:
        case K::ClampSumF32:
            if (c.writes_memory || c.uses_nt_stores) return "read-only ABI requires a certificate without memory stores";
            return nullptr;
        case K::AxpyF32:
        case K::FilterGtF32:
        case K::SpmvCsrF32:
        case K::GemmMicro6x16F32:
            if (!c.writes_memory) return "mutable-output ABI requires a memory-writing certificate";
            if (c.uses_nt_stores && kind != K::AxpyF32) return "non-temporal stores are only licensed for the AXPY ABI";
            return nullptr;
        case K::WaveGeneric:
            return nullptr;
        default:
            return c.uses_nt_stores ? "non-temporal stores are only licensed for the AXPY ABI" : nullptr;
    }
}

// The GemmMicro6x16F32 ABI is entered with a GemmMicroCtx, so only the one certificate shape of the
// gemm_micro_6x16_f32 unit may carry that tag: a single function, no call graph, the canonical
// abi.spill_frame(save_gpr=[rbx, rsi, rdi], save_xmm=[xmm6..xmm15], scratch=0) frame (160 B, no scratch
// access), memory-writing (C_tile) without non-temporal stores. Any other spill-frame unit (e.g. a generic
// @wave reduction with a region_mut) is not GEMM code, whatever tag a caller attaches to it.
inline constexpr uint16_t kGemmSavedGprs = uint16_t((1u << 3) | (1u << 6) | (1u << 7));  // rbx, rsi, rdi
inline constexpr uint16_t kGemmSavedXmms = uint16_t(0xFFC0u);                           // xmm6..xmm15
inline constexpr uint32_t kGemmFrameBytes = 160;
inline bool gemm_abi_identity(const VerificationCertificate& c) {
    return c.uses_spill_frame && !c.uses_call_graph && c.fn_count <= 1 && c.fn_spans.empty() && c.fn_stack_bytes.empty() &&
           c.saved_gprs == kGemmSavedGprs && c.saved_xmms == kGemmSavedXmms && c.frame_bytes == kGemmFrameBytes &&
           c.scratch_bytes == 0 && c.writes_memory && !c.uses_nt_stores;
}

// =====================================================================================
// 3. Rodata checker: the LUT / iota pool handed to kernels must be exactly canonical.
// =====================================================================================
inline bool verify_rodata(const abi::JotRodata& r) {
    for (int i = 0; i < 8; ++i) {
        if (r.lane_iota[i] != i) return false;
    }
    for (uint8_t b : r.reserved) {
        if (b != 0) return false;
    }
    for (int m = 0; m < 256; ++m) {
        int k = 0;
        for (int bit = 0; bit < 8; ++bit) {
            if (m & (1 << bit)) {
                if (r.compress_lut[m][k++] != bit) return false;
            }
        }
        for (; k < 8; ++k) {
            if (r.compress_lut[m][k] != 0) return false;
        }
    }
    return true;
}

}  // namespace jot
