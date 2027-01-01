// jot_ptx_tcb.hpp -- Phase 4.2 independent GPU Minimal TCB (JOT-PTX-CERT/1) + deterministic warp / CTA PTX emulator
//
// Untrusted Generator x Trusted Verifier: this header parses and checks RAW PTX TEXT. It never includes or calls
// jot_ptx_compiler.hpp (the untrusted @wave -> PTX emitter); it depends only on jot_ir.hpp (SHA-256, UnitIR, Merkle root)
// and jot_tcb.hpp (Diagnostic + the shared `.jots` text helpers used to read the @axiom contract of a unit).
//
//   verify_ptx_kernel(ptx, policy)        -> PtxCertificate (schema JOT-PTX-CERT/1, SHA-256 bound)
//     1. header / entry: `.version 7.x|8.x`, `.target sm_75|sm_80|sm_86|sm_89`, `.address_size 64`, exactly one
//        `.visible .entry jot_<unit>(...)` whose `.param` types match the @axiom signature, `.maxntid bx, by, bz`
//        with 1 <= bx*by*bz <= 1024.
//     2. strict instruction whitelist (mov ld.param ld/st.global ld/st.shared add sub mul mad fma div rem sqrt ex2.approx
//        min max neg abs and or xor not shl shr setp selp cvt cvta.to.global bra bar.sync shfl.sync.bfly shfl.sync.down
//        membar.cta ret) and hard hazards:
//          gpu.hazard_trap             trap / brkpt / exit
//          gpu.hazard_syscall          call / vprintf / malloc / free / .extern / .func
//          gpu.hazard_indirect_branch  brx.idx / branch through a register / branch to an undefined label
//          gpu.hazard_shared_limit     total .shared bytes > max_shared_bytes, or a malformed .shared declaration
//          gpu.hazard_reg_limit        declared virtual registers > max_regs
//          gpu.hazard_barrier_divergence
//                                      flow-sensitive uniform / thread_varying taint over every register and predicate
//                                      (+ sync dependence: a definition inside a varying region is varying), Ferrante
//                                      control dependence from the post-dominator tree, transitively closed: a bar.sync
//                                      in the control-dependent region of a varying branch (or under a varying guard)
//          gpu.hazard_bank_conflict    per-warp abstract interpretation of every shared address (exact per-lane values of
//                                      tid / laneid / ntid / constants, `U + offset[lane]` for warp-uniform unknowns), the
//                                      worst n-way 32-bank conflict over every warp of the CTA (assuming all lanes
//                                      active: an upper bound); rejected when require_bank_conflict_free and way > 1
//          gpu.hazard_shared_oob       a direct [array + disp] .shared access outside [0, sizeof array) or misaligned
//          gpu.illegal_instruction     also: an operand register whose class / width does not fit the instruction type
//                                      (.pred only where a predicate belongs, .xN registers for .xN types, wide forms)
//          gpu.hazard_unbounded_loop   an irreducible cycle (a cycle that is not a natural loop), always
//          gpu.hazard_wcet_exceeded (+ gpu.hazard_unbounded_loop when no finite bound exists)
//                                      when max_wcet_cycles > 0: sum over blocks of cost(block) * product of the
//                                      (trip bound + 1) of every natural loop containing it (per-thread issue bound)
//     3. PtxCertificate: unit, target_sm, block_dim, shared_bytes, inst_count, reg_count, barrier_count, barrier_uniform,
//        worst_bank_conflict_way, wcet_upper_cycles, ir_root, params_digest (the @axiom launch contract), sha256_ptx,
//        cert_digest.
//
//   emulate_ptx_grid(ptx, launch, args)   -> PtxEmuResult
//     Deterministic architectural CTA / warp emulator: every thread runs to its next synchronisation point
//     (shfl.sync / bar.sync / ret), shfl.sync executes when all 32 lanes of the warp reach the same shuffle, bar.sync 0
//     releases only when EVERY thread of the CTA waits at the same barrier PC (a thread that returned while siblings
//     wait is a divergence trap). Global regions are bounds / read-only checked, shared arrays live in red-zoned slots
//     and are bounds checked, f32 / f64 arithmetic is IEEE-754 (fma via std::fma), and a per-thread step watchdog stops
//     runaway loops.
#pragma once

#include "jot_ir.hpp"
#include "jot_tcb.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace jot {

inline constexpr std::string_view kPtxCertSchema = "JOT-PTX-CERT/1";
inline constexpr uint64_t kPtxDefaultMaxSharedBytes = 49152;
inline constexpr uint32_t kPtxDefaultMaxRegs = 128;
inline constexpr uint32_t kPtxMaxThreadsPerBlock = 1024;

// One kernel parameter of the @axiom launch contract, in the canonical form the certificate binds (params_digest).
// kind: "u64" "i64" "u32" "i32" "f32" "f64" "region" "region_mut"; elem / count: the region element type and
// element-count expression ("f32", "M*K"), empty for scalars; max_value: a u64 scalar's `req proof.size(P <= B)`
// bound (UINT64_MAX when none). The host launcher enforces exactly this contract before a kernel reaches hardware.
struct PtxParamContract {
    std::string name;
    std::string kind;
    std::string elem;
    std::string count;
    uint64_t max_value = UINT64_MAX;
};

inline Digest compute_ptx_params_digest(std::span<const PtxParamContract> ps) {
    Sha256 h;
    auto str = [&](std::string_view s) {
        h.update_u64(s.size());
        h.update(s);
    };
    str("JOT-PTX-PARAMS/1");
    h.update_u64(ps.size());
    for (const PtxParamContract& p : ps) {
        str(p.name);
        str(p.kind);
        str(p.elem);
        str(p.count);
        h.update_u64(p.max_value);
    }
    return h.finish();
}

inline Digest compute_ptx_disjoint_digest(std::span<const std::pair<std::string, std::string>> disjoint) {
    Sha256 h;
    auto str = [&](std::string_view s) {
        h.update_u64(s.size());
        h.update(s);
    };
    str("JOT-PTX-DISJOINT/1");
    h.update_u64(disjoint.size());
    for (const auto& [a, b] : disjoint) {
        str(a);
        str(b);
    }
    return h.finish();
}

// Process-private authenticator binding `disjoint_digest` to `cert_digest` without perturbing the cross-OS PTX text digest.
inline const Digest& ptx_disjoint_key() noexcept {
    static const Digest k = random_key();
    return k;
}

inline Digest compute_ptx_disjoint_mac(const Digest& cert_digest, const Digest& disjoint_digest) {
    return hmac_sha256(ptx_disjoint_key(), [&](Sha256& h) {
        h.update(std::string_view("JOT-PTX-DJMAC/1\0", 16));
        h.update(std::span<const uint8_t>(cert_digest));
        h.update(std::span<const uint8_t>(disjoint_digest));
    });
}

// What the verifier demands of one PTX kernel. ptx_policy_for_unit() derives it from a unit's @axiom / @topology /
// @silicon; an empty `unit` accepts any `jot_*` entry and an empty `param_types` skips the signature binding.
struct PtxPolicy {
    std::string unit;                      // entry must be `jot_<unit>`
    std::vector<std::string> param_types;  // ".u64" / ".u32" / ".s32" / ".s64" / ".f32" / ".f64", in @axiom order
    std::array<uint32_t, 3> expected_block{0, 0, 0};  // all non-zero: `.maxntid` must equal it (gpu.block)
    uint64_t max_shared_bytes = kPtxDefaultMaxSharedBytes;
    uint32_t max_regs = kPtxDefaultMaxRegs;
    bool require_barrier_uniform = true;     // req proof.barrier_uniform() (divergent barriers are rejected regardless)
    bool require_bank_conflict_free = false;  // req proof.bank_conflict_free()
    uint64_t max_wcet_cycles = 0;            // req proof.wcet_cycles(N); 0: no budget
    bool allow_approx = true;                // ex2.approx admitted; ptx_policy_for_unit: only under fp.mode(bounded_reassoc)
    Digest ir_root{};
    Digest params_digest{};  // compute_ptx_params_digest of the @axiom launch contract (all zero: no contract bound)
    // req region.disjoint(A, B) and req region.disjoint_all(A, B, ...) (expanded to every pair, sorted, no duplicates): region
    // parameters whose declared extents the launcher keeps apart (cuda.contract_violation); bound into cert_digest via disjoint_digest
    std::vector<std::pair<std::string, std::string>> disjoint;
};

struct PtxSharedInfo {
    std::string name;
    std::string type;  // "f32"
    uint64_t count = 0;
    uint64_t offset = 0;  // byte offset in the packed CTA layout (declaration order, natural alignment)
    uint64_t bytes = 0;
};

struct PtxCertificate {
    std::string schema{kPtxCertSchema};
    bool verified = false;
    std::string unit;        // entry name without the `jot_` prefix
    std::string entry;
    std::string ptx_version;  // "7.0"
    std::string target_sm;    // "sm_75"
    std::array<uint32_t, 3> block_dim{0, 0, 0};
    uint32_t param_count = 0;
    uint64_t shared_bytes = 0;
    std::vector<PtxSharedInfo> shared;
    uint64_t inst_count = 0;
    uint32_t reg_count = 0;
    uint32_t barrier_count = 0;
    uint32_t shfl_count = 0;
    uint32_t shared_access_count = 0;
    uint32_t branch_count = 0;
    uint32_t varying_branch_count = 0;
    bool barrier_uniform = false;
    uint32_t worst_bank_conflict_way = 0;  // 0: no shared access; 1: conflict-free; n: n-way
    bool bank_conflict_free = false;
    bool wcet_bounded = false;
    uint64_t wcet_upper_cycles = 0;  // per-thread issue bound (UINT64_MAX when a loop is unbounded)
    uint64_t wcet_budget_cycles = 0;
    bool require_bank_conflict_free = false;
    Digest ir_root{};
    Digest params_digest{};    // the launch contract (parameter kinds, region extents, proof.size bounds) the proofs assume
    Digest disjoint_digest{};  // compute_ptx_disjoint_digest(pol.disjoint): req region.disjoint/disjoint_all contract
    Digest disjoint_mac{};     // process-private HMAC-SHA256 binding (cert_digest, disjoint_digest); minted only by verify_ptx_kernel
    Digest sha256_ptx{};
    Digest cert_digest{};
    std::vector<Diagnostic> diagnostics;
};

inline Digest compute_ptx_cert_digest(const PtxCertificate& c) {
    Sha256 h;
    auto str = [&](std::string_view s) {
        h.update_u64(s.size());
        h.update(s);
    };
    str(c.schema);
    h.update_u8(c.verified ? 1 : 0);
    str(c.unit);
    str(c.entry);
    str(c.ptx_version);
    str(c.target_sm);
    for (uint32_t d : c.block_dim) h.update_u32(d);
    h.update_u32(c.param_count);
    h.update_u64(c.shared_bytes);
    h.update_u64(c.shared.size());
    for (const PtxSharedInfo& s : c.shared) {
        str(s.name);
        str(s.type);
        h.update_u64(s.count);
        h.update_u64(s.offset);
        h.update_u64(s.bytes);
    }
    h.update_u64(c.inst_count);
    h.update_u32(c.reg_count);
    h.update_u32(c.barrier_count);
    h.update_u32(c.shfl_count);
    h.update_u32(c.shared_access_count);
    h.update_u32(c.branch_count);
    h.update_u32(c.varying_branch_count);
    h.update_u8(c.barrier_uniform ? 1 : 0);
    h.update_u32(c.worst_bank_conflict_way);
    h.update_u8(c.bank_conflict_free ? 1 : 0);
    h.update_u8(c.wcet_bounded ? 1 : 0);
    h.update_u64(c.wcet_upper_cycles);
    h.update_u64(c.wcet_budget_cycles);
    h.update_u8(c.require_bank_conflict_free ? 1 : 0);
    h.update(std::span<const uint8_t>(c.ir_root));
    h.update(std::span<const uint8_t>(c.params_digest));
    h.update(std::span<const uint8_t>(c.sha256_ptx));
    h.update_u64(c.diagnostics.size());
    for (const Diagnostic& d : c.diagnostics) {
        str(d.code);
        str(d.where);
        str(d.message);
    }
    return h.finish();
}

inline bool ptx_certificate_intact(const PtxCertificate& c) { return compute_ptx_cert_digest(c) == c.cert_digest; }

inline bool ptx_disjoint_mac_valid(const PtxCertificate& c) {
    const Digest want = compute_ptx_disjoint_mac(c.cert_digest, c.disjoint_digest);
    return ct_memeq(std::span<const uint8_t>(want), std::span<const uint8_t>(c.disjoint_mac));
}

// True iff `cert` is a verified, intact JOT-PTX-CERT/1 certificate of exactly these PTX bytes.
inline bool ptx_certificate_binds(const PtxCertificate& c, std::string_view ptx) {
    return c.verified && c.schema == kPtxCertSchema && c.diagnostics.empty() && ptx_certificate_intact(c) && sha256(ptx) == c.sha256_ptx;
}

namespace ptx_detail {

// Phase 4.2.5: the emulator's model of ex2.approx.f32 -- a deterministic, host-independent 2^x (no libm call): IEEE double
// arithmetic only (exact split x = n + r, r in [0, 1); degree-13 Taylor series of e^(r ln 2) in Horner form with std::fma,
// relative error < 2^-43; exact scaling by 2^n), rounded once to f32. It is the correctly rounded 2^x except in vanishingly
// rare near-midpoint cases; the hardware SFU result lies within 2 ulp of it (measured on sm_86 over every negative input
// down to -126), so emulator and device agree to the ulp tolerance of a bounded_reassoc unit, not bit for bit.
// Special values follow the PTX ISA: NaN -> canonical NaN, -Inf -> +0, +Inf -> +Inf; subnormal results are kept.
inline float ptx_ex2_approx_model(float x) {
    if (x != x) return std::bit_cast<float>(0x7FFFFFFFu);
    if (x >= 128.0f) return std::bit_cast<float>(0x7F800000u);
    if (x < -152.0f) return 0.0f;
    const double xd = double(x);
    const double n = std::floor(xd);
    const double t = (xd - n) * 0.69314718055994530942;  // r * ln 2 in [0, 0.6932)
    static constexpr double inv_fact[14] = {1.0, 1.0, 1.0 / 2, 1.0 / 6, 1.0 / 24, 1.0 / 120, 1.0 / 720, 1.0 / 5040, 1.0 / 40320, 1.0 / 362880,
                                            1.0 / 3628800, 1.0 / 39916800, 1.0 / 479001600, 1.0 / 6227020800.0};
    double p = inv_fact[13];
    for (int k = 12; k >= 0; --k) p = std::fma(p, t, inv_fact[k]);
    return float(std::ldexp(p, int(n)));
}

// Phase 7.44 (G-3): deterministic, host-independent model of lg2.approx.f32 (no libm log2 call):
// IEEE double frexp + degree-13 atanh series, relative error < 2^-40, rounded once to f32.
// Special values follow PTX ISA: NaN or x < 0 -> canonical NaN, +/-0 -> -Inf, +Inf -> +Inf.
inline float ptx_lg2_approx_model(float x) {
    if (x != x || x < 0.0f) return std::bit_cast<float>(0x7FFFFFFFu);
    if (x == 0.0f) return std::bit_cast<float>(0xFF800000u);
    if (std::bit_cast<uint32_t>(x) == 0x7F800000u) return x;
    int exp = 0;
    double m = std::frexp(double(x), &exp);
    if (m < 0.70710678118654752440) {
        m *= 2.0;
        --exp;
    }
    const double y = (m - 1.0) / (m + 1.0);
    const double y2 = y * y;
    static constexpr double c[7] = {1.0, 1.0 / 3.0, 1.0 / 5.0, 1.0 / 7.0, 1.0 / 9.0, 1.0 / 11.0, 1.0 / 13.0};
    double p = c[6];
    for (int k = 5; k >= 0; --k) p = std::fma(p, y2, c[k]);
    const double ln_m = 2.0 * y * p;
    return float(double(exp) + ln_m * 1.44269504088896340736);
}

// =====================================================================================
// Types, operands, instructions
// =====================================================================================
enum class Ty : uint8_t { None, Pred, B16, F16, BF16, B32, U32, S32, F32, B64, U64, S64, F64 };

inline std::optional<Ty> parse_ty(std::string_view s) {
    if (s == "pred") return Ty::Pred;
    if (s == "b16") return Ty::B16;
    if (s == "f16") return Ty::F16;
    if (s == "bf16") return Ty::BF16;
    if (s == "b32") return Ty::B32;
    if (s == "u32") return Ty::U32;
    if (s == "s32") return Ty::S32;
    if (s == "f32") return Ty::F32;
    if (s == "b64") return Ty::B64;
    if (s == "u64") return Ty::U64;
    if (s == "s64") return Ty::S64;
    if (s == "f64") return Ty::F64;
    return std::nullopt;
}
inline const char* ty_name(Ty t) {
    switch (t) {
        case Ty::Pred: return "pred";
        case Ty::B16: return "b16";
        case Ty::F16: return "f16";
        case Ty::BF16: return "bf16";
        case Ty::B32: return "b32";
        case Ty::U32: return "u32";
        case Ty::S32: return "s32";
        case Ty::F32: return "f32";
        case Ty::B64: return "b64";
        case Ty::U64: return "u64";
        case Ty::S64: return "s64";
        case Ty::F64: return "f64";
        case Ty::None: break;
    }
    return "none";
}
inline unsigned ty_bytes(Ty t) {
    switch (t) {
        case Ty::B16: case Ty::F16: case Ty::BF16: return 2;
        case Ty::B32: case Ty::U32: case Ty::S32: case Ty::F32: return 4;
        case Ty::B64: case Ty::U64: case Ty::S64: case Ty::F64: return 8;
        default: return 0;
    }
}
inline bool ty_half(Ty t) { return t == Ty::F16 || t == Ty::BF16; }
inline bool ty_float(Ty t) { return t == Ty::F32 || t == Ty::F64 || t == Ty::F16 || t == Ty::BF16; }
inline bool ty_signed(Ty t) { return t == Ty::S32 || t == Ty::S64; }
inline bool ty_int(Ty t) { return t != Ty::None && t != Ty::Pred && !ty_float(t); }

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t s = uint32_t(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) return std::bit_cast<float>(s);
        float v = std::ldexp(float(m), -24);
        return s ? -v : v;
    }
    if (e == 31) return std::bit_cast<float>(s | 0x7F800000u | (m << 13));
    return std::bit_cast<float>(s | ((e + 112u) << 23) | (m << 13));
}
inline uint16_t f32_to_f16_rn(float v) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(v);
    const uint16_t s = uint16_t((u >> 16) & 0x8000u);
    const uint32_t e = (u >> 23) & 0xFFu;
    const uint32_t m = u & 0x7FFFFFu;
    if (e == 255) return uint16_t(s | 0x7C00u | (m ? uint16_t(0x0200u | (m >> 13)) : 0u));
    const int exp = int(e) - 127;
    if (exp > 15) return uint16_t(s | 0x7C00u);
    if (exp < -24) return s;
    if (exp < -14) {
        const uint32_t sig = m | 0x800000u;
        const unsigned shift = unsigned(-14 - exp + 13);
        const uint32_t half = uint32_t(1) << (shift - 1);
        const uint32_t rem = sig & ((uint32_t(1) << shift) - 1);
        uint32_t frac = sig >> shift;
        if (rem > half || (rem == half && (frac & 1u))) ++frac;
        return uint16_t(s | frac);
    }
    const uint32_t rem = m & 0x1FFFu;
    uint32_t frac = m >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (frac & 1u))) ++frac;
    uint32_t he = uint32_t(exp + 15);
    if (frac == 0x400u) { frac = 0; ++he; if (he >= 31) return uint16_t(s | 0x7C00u); }
    return uint16_t(s | (he << 10) | frac);
}
inline float bf16_to_f32(uint16_t h) noexcept { return std::bit_cast<float>(uint32_t(h) << 16); }
inline uint16_t f32_to_bf16_rn(float v) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t((u + round_bias) >> 16);
}

enum class Sp : uint8_t { TidX, TidY, TidZ, NtidX, NtidY, NtidZ, CtaidX, CtaidY, CtaidZ, NctaidX, NctaidY, NctaidZ, LaneId };

inline std::optional<Sp> parse_special(std::string_view s) {
    static constexpr std::pair<std::string_view, Sp> kTab[] = {
        {"%tid.x", Sp::TidX},       {"%tid.y", Sp::TidY},       {"%tid.z", Sp::TidZ},       {"%ntid.x", Sp::NtidX},
        {"%ntid.y", Sp::NtidY},     {"%ntid.z", Sp::NtidZ},     {"%ctaid.x", Sp::CtaidX},   {"%ctaid.y", Sp::CtaidY},
        {"%ctaid.z", Sp::CtaidZ},   {"%nctaid.x", Sp::NctaidX}, {"%nctaid.y", Sp::NctaidY}, {"%nctaid.z", Sp::NctaidZ},
        {"%laneid", Sp::LaneId}};
    for (const auto& [n, v] : kTab) {
        if (n == s) return v;
    }
    return std::nullopt;
}
inline bool special_varying(Sp s) { return s == Sp::TidX || s == Sp::TidY || s == Sp::TidZ || s == Sp::LaneId; }

struct Opnd {
    enum class K : uint8_t { None, Reg, Imm, Special, Sym, Mem } k = K::None;
    int reg = -1;      // Reg; Mem base register (-1: symbol base)
    Sp sp = Sp::TidX;  // Special
    uint64_t imm = 0;  // Imm: integer (sign-extended) or float bits
    uint8_t fimm = 0;  // Imm: 0 integer, 4 = 0f.. f32 bits, 8 = 0d.. / decimal f64 bits
    int sym = -1;      // Sym / Mem: index into Program::syms
    int64_t off = 0;   // Mem displacement
};

enum class Op : uint8_t {
    Mov, LdParam, LdGlobal, StGlobal, LdShared, StShared, Add, Sub, MulLo, MulWide, MulF, MadLo, MadWide, Fma, Div, Rem, Sqrt,
    Ex2, Lg2, Min, Max, Neg, Abs, And, Or, Xor, Not, Shl, Shr, Setp, Selp, Cvt, Cvta, Bra, Bar, ShflBfly, ShflDown, Membar, Ret,
    CpAsync, CpAsyncCommit, CpAsyncWait, MmaSync
};

enum class Cmp : uint8_t { Eq, Ne, Lt, Le, Gt, Ge, Lo, Ls, Hi, Hs, Equ, Neu, Ltu, Leu, Gtu, Geu, Num, Nan };
enum class Rnd : uint8_t { None, Rn, Rz, Rm, Rp, Rni, Rzi, Rmi, Rpi, Approx };

struct Inst {
    Op op = Op::Mov;
    Ty ty = Ty::None;   // operation type (cvt: destination type)
    Ty ty2 = Ty::None;  // cvt: source type; setp: compared type
    Cmp cmp = Cmp::Eq;
    Rnd rnd = Rnd::None;
    int guard = -1;
    bool guard_neg = false;
    int target = -1;  // Bra: instruction index of the label
    uint8_t n = 0;
    std::array<Opnd, 5> o{};
    std::array<int, 14> mma_regs{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};  // MmaSync: D[0..3], A[4..7], B[8..9], C[10..13]
    bool mma_bf16 = false;
    uint32_t async_bytes = 0;  // CpAsync: 4 / 8 / 16
    uint32_t line = 0;
    std::string text;  // opcode as written (diagnostics, projector)
};

struct Sym {
    enum class K : uint8_t { Param, Shared, Label, Other } k = K::Other;
    std::string name;
    int index = -1;  // param / shared / label index
};

struct ParamDecl {
    std::string name;
    Ty ty = Ty::None;
};

struct SharedDecl {
    std::string name;
    Ty ty = Ty::None;
    uint32_t align = 0;
    uint64_t count = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct Program {
    std::string version, target, entry;
    uint32_t address_size = 0;
    bool have_entry = false, have_maxntid = false, structural_ok = false;
    std::array<uint32_t, 3> maxntid{0, 0, 0};
    std::vector<ParamDecl> params;
    std::vector<std::string> reg_names;
    std::vector<Ty> reg_ty;
    std::vector<SharedDecl> shared;
    uint64_t shared_bytes = 0;
    std::vector<Sym> syms;
    std::vector<int> label_inst;  // label index -> instruction index
    std::vector<Inst> insts;
    std::vector<Diagnostic> diags;
};

// =====================================================================================
// Tokenizer
// =====================================================================================
struct Tok {
    std::string s;
    uint32_t line = 0;
};

inline bool id_start(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '.' || c == '%' || c == '$'; }
inline bool id_char(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '$'; }

inline std::vector<Tok> tokenize(std::string_view t, std::vector<Diagnostic>& diags) {
    std::vector<Tok> out;
    uint32_t line = 1;
    size_t i = 0;
    if (t.size() >= 3 && static_cast<uint8_t>(t[0]) == 0xEF && static_cast<uint8_t>(t[1]) == 0xBB && static_cast<uint8_t>(t[2]) == 0xBF) {
        i = 3;
    }
    while (i < t.size()) {
        const char c = t[i];
        if (c == '\n') {
            ++line;
            ++i;
            continue;
        }
        if (c == ' ' || c == '\t' || c == '\r') {
            ++i;
            continue;
        }
        if (c == '/' && i + 1 < t.size() && t[i + 1] == '/') {
            while (i < t.size() && t[i] != '\n') ++i;
            continue;
        }
        if (c == '/' && i + 1 < t.size() && t[i + 1] == '*') {
            const size_t e = t.find("*/", i + 2);
            if (e == std::string_view::npos) {
                diags.push_back({"gpu.malformed", std::format("line {}", line), "unterminated /* comment"});
                return out;
            }
            line += uint32_t(std::count(t.begin() + std::ptrdiff_t(i), t.begin() + std::ptrdiff_t(e), '\n'));
            i = e + 2;
            continue;
        }
        if (id_start(c)) {
            const size_t b = i++;
            while (i < t.size() && id_char(t[i])) ++i;
            out.push_back({std::string(t.substr(b, i - b)), line});
            continue;
        }
        if (c >= '0' && c <= '9') {
            const size_t b = i++;
            while (i < t.size()) {
                const char d = t[i];
                const bool exp_sign = (d == '+' || d == '-') && (t[i - 1] == 'e' || t[i - 1] == 'E') && t.substr(b, 2) != "0x" &&
                                      t.substr(b, 2) != "0X" && t.substr(b, 2) != "0f" && t.substr(b, 2) != "0d";
                if (!(id_char(d) || exp_sign)) break;
                ++i;
            }
            out.push_back({std::string(t.substr(b, i - b)), line});
            continue;
        }
        if (std::string_view("()[]{},;:+-<>@!|=").find(c) != std::string_view::npos) {
            out.push_back({std::string(1, c), line});
            ++i;
            continue;
        }
        diags.push_back({"gpu.malformed", std::format("line {}", line),
                         std::format("unexpected byte 0x{:02x} in PTX text", unsigned(static_cast<unsigned char>(c)))});
        return out;
    }
    return out;
}

// Integer literal (decimal / 0x hex, optional U suffix); nullopt otherwise.
inline std::optional<uint64_t> parse_int_lit(std::string_view s) {
    if (!s.empty() && (s.back() == 'U' || s.back() == 'u')) s.remove_suffix(1);
    if (s.empty()) return std::nullopt;
    uint64_t v = 0;
    if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        if (s.size() > 18) return std::nullopt;
        for (char c : s.substr(2)) {
            unsigned d;
            if (c >= '0' && c <= '9') d = unsigned(c - '0');
            else if (c >= 'a' && c <= 'f') d = unsigned(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = unsigned(c - 'A' + 10);
            else return std::nullopt;
            v = (v << 4) | d;
        }
        return v;
    }
    if (s.size() > 1 && s[0] == '0') {  // PTX octal literals are not used by jot: refuse rather than misread
        return std::nullopt;
    }
    for (char c : s) {
        if (c < '0' || c > '9') return std::nullopt;
        const uint64_t d = uint64_t(c - '0');
        if (v > (UINT64_MAX - d) / 10) return std::nullopt;
        v = v * 10 + d;
    }
    return v;
}

// 0fXXXXXXXX (f32 bits), 0dXXXXXXXXXXXXXXXX (f64 bits), or a decimal float (f64).
inline std::optional<std::pair<uint64_t, uint8_t>> parse_float_lit(std::string_view s) {
    auto hex = [](std::string_view h) -> std::optional<uint64_t> {
        uint64_t v = 0;
        for (char c : h) {
            unsigned d;
            if (c >= '0' && c <= '9') d = unsigned(c - '0');
            else if (c >= 'a' && c <= 'f') d = unsigned(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = unsigned(c - 'A' + 10);
            else return std::nullopt;
            v = (v << 4) | d;
        }
        return v;
    };
    if (s.size() == 10 && s[0] == '0' && (s[1] == 'f' || s[1] == 'F')) {
        if (auto v = hex(s.substr(2))) return std::pair<uint64_t, uint8_t>{*v, uint8_t(4)};
        return std::nullopt;
    }
    if (s.size() == 18 && s[0] == '0' && (s[1] == 'd' || s[1] == 'D')) {
        if (auto v = hex(s.substr(2))) return std::pair<uint64_t, uint8_t>{*v, uint8_t(8)};
        return std::nullopt;
    }
    if (s.find_first_of(".eE") == std::string_view::npos) return std::nullopt;
    double d = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), d);
    if (r.ec != std::errc() || r.ptr != s.data() + s.size()) return std::nullopt;
    return std::pair<uint64_t, uint8_t>{std::bit_cast<uint64_t>(d), uint8_t(8)};
}

// =====================================================================================
// Parser
// =====================================================================================
class Parser {
public:
    Parser(std::vector<Tok> toks, Program& p) : t_(std::move(toks)), P(p) {}

    void run() {
        if (!header()) return;
        while (i_ < t_.size()) {
            const std::string& s = cur();
            if (s == ".visible") {
                ++i_;
                if (cur() != ".entry") return bad("gpu.malformed", "expected .entry after .visible");
                ++i_;
                if (P.have_entry) return bad("gpu.malformed", "more than one .entry: a JOT-PTX-CERT/1 module holds exactly one kernel");
                if (!entry()) return;
                continue;
            }
            if (s == ".extern" || s == ".func" || s == ".weak") {
                return bad("gpu.hazard_syscall", std::format("'{}' declares an external / device function (calls are forbidden)", s));
            }
            if (s == ".entry") return bad("gpu.malformed", "the kernel entry must be .visible");
            return bad("gpu.malformed", std::format("unexpected module-scope token '{}'", s));
        }
        if (!P.have_entry) return bad("gpu.malformed", "no .visible .entry kernel");
        P.structural_ok = true;
    }

private:
    std::vector<Tok> t_;
    Program& P;
    size_t i_ = 0;
    std::map<std::string, int, std::less<>> regs_, syms_;
    std::map<std::string, int, std::less<>> label_defs_;  // label name -> instruction index
    std::vector<std::pair<size_t, std::string>> pending_branches_;
    std::string empty_;

    const std::string& cur() const { return i_ < t_.size() ? t_[i_].s : empty_; }
    uint32_t line() const { return i_ < t_.size() ? t_[i_].line : (t_.empty() ? 0u : t_.back().line); }
    void bad(std::string code, std::string msg) {
        P.diags.push_back({std::move(code), std::format("line {}", line()), std::move(msg)});
        P.structural_ok = false;
        i_ = t_.size();
    }
    bool eat(std::string_view s) {
        if (cur() != s) return false;
        ++i_;
        return true;
    }
    bool expect(std::string_view s) {
        if (eat(s)) return true;
        bad("gpu.malformed", std::format("expected '{}', found '{}'", s, cur()));
        return false;
    }
    int sym(std::string_view name) {
        if (auto it = syms_.find(name); it != syms_.end()) return it->second;
        const int id = int(P.syms.size());
        P.syms.push_back({Sym::K::Other, std::string(name), -1});
        syms_.emplace(std::string(name), id);
        return id;
    }

    bool header() {
        if (!expect(".version")) return false;
        P.version = cur();
        ++i_;
        {
            const std::string& v = P.version;
            const bool ok = v.size() >= 3 && (v[0] == '7' || v[0] == '8') && v[1] == '.' &&
                            std::all_of(v.begin() + 2, v.end(), [](char c) { return c >= '0' && c <= '9'; }) && v.size() <= 4;
            if (!ok) {
                bad("gpu.bad_header", std::format(".version {} (JOT-PTX-CERT/1 accepts PTX ISA 7.x / 8.x)", v));
                return false;
            }
        }
        if (!expect(".target")) return false;
        P.target = cur();
        ++i_;
        if (P.target != "sm_75" && P.target != "sm_80" && P.target != "sm_86" && P.target != "sm_89") {
            bad("gpu.bad_header", std::format(".target {} (sm_75 / sm_80 / sm_86 / sm_89 only)", P.target));
            return false;
        }
        if (cur() == ",") {
            bad("gpu.bad_header", "extra .target options (debug / texmode) are not accepted");
            return false;
        }
        if (!expect(".address_size")) return false;
        if (cur() != "64") {
            bad("gpu.bad_header", std::format(".address_size {} (64 required)", cur()));
            return false;
        }
        P.address_size = 64;
        ++i_;
        return true;
    }

    bool entry() {
        P.have_entry = true;
        P.entry = cur();
        if (P.entry.empty() || !id_start(P.entry[0]) || P.entry[0] == '%' || P.entry[0] == '.') {
            bad("gpu.malformed", "bad .entry name");
            return false;
        }
        ++i_;
        if (!expect("(")) return false;
        if (!eat(")")) {
            for (;;) {
                if (!expect(".param")) return false;
                const std::string& ts = cur();
                const auto ty = ts.size() > 1 && ts[0] == '.' ? parse_ty(std::string_view(ts).substr(1)) : std::nullopt;
                if (!ty || *ty == Ty::Pred || *ty == Ty::B32 || *ty == Ty::B64) {
                    bad("gpu.malformed", std::format("unsupported .param type '{}'", ts));
                    return false;
                }
                ++i_;
                const std::string name = cur();
                if (name.empty() || !id_start(name[0]) || name[0] == '%' || name[0] == '.') {
                    bad("gpu.malformed", std::format("bad .param name '{}' (pointer qualifiers / arrays are not accepted)", name));
                    return false;
                }
                ++i_;
                if (syms_.contains(name)) {
                    bad("gpu.malformed", std::format("duplicate .param '{}'", name));
                    return false;
                }
                const int s = sym(name);
                P.syms[size_t(s)].k = Sym::K::Param;
                P.syms[size_t(s)].index = int(P.params.size());
                P.params.push_back({name, *ty});
                if (eat(")")) break;
                if (!expect(",")) return false;
            }
        }
        // performance directives
        while (cur() != "{") {
            const std::string d = cur();
            if (d == ".maxntid" || d == ".reqntid") {
                ++i_;
                std::array<uint32_t, 3> dims{1, 1, 1};
                for (int k = 0; k < 3; ++k) {
                    const auto v = parse_int_lit(cur());
                    if (!v || *v == 0 || *v > kPtxMaxThreadsPerBlock) {
                        bad("gpu.bad_maxntid", std::format("{} dimension '{}' out of range [1, 1024]", d, cur()));
                        return false;
                    }
                    dims[size_t(k)] = uint32_t(*v);
                    ++i_;
                    if (!eat(",")) break;
                }
                P.maxntid = dims;
                P.have_maxntid = true;
            } else if (d == ".maxnreg" || d == ".minnctapersm") {
                ++i_;
                if (!parse_int_lit(cur())) {
                    bad("gpu.malformed", std::format("{} needs an integer", d));
                    return false;
                }
                ++i_;
            } else {
                bad("gpu.malformed", std::format("unexpected '{}' before the kernel body", d));
                return false;
            }
        }
        ++i_;  // '{'
        if (!body()) return false;
        // resolve branch targets
        P.label_inst.assign(P.syms.size(), -1);
        for (const auto& [name, at] : label_defs_) {
            const int s = sym(name);
            P.syms[size_t(s)].k = Sym::K::Label;
            P.label_inst.resize(P.syms.size(), -1);
            P.label_inst[size_t(s)] = at;
        }
        for (const auto& [idx, name] : pending_branches_) {
            const auto it = label_defs_.find(name);
            Inst& in = P.insts[idx];
            if (it == label_defs_.end()) {
                P.diags.push_back({"gpu.hazard_indirect_branch", std::format("line {}", in.line),
                                   std::format("branch to undefined label '{}'", name)});
                continue;
            }
            if (size_t(it->second) >= P.insts.size()) {
                P.diags.push_back({"gpu.malformed", std::format("line {}", in.line), std::format("label '{}' ends the body (no instruction)", name)});
                continue;
            }
            in.target = it->second;
        }
        return true;
    }

    bool reg_decl() {
        const std::string& ts = cur();
        const auto ty = ts.size() > 1 && ts[0] == '.' ? parse_ty(std::string_view(ts).substr(1)) : std::nullopt;
        if (!ty) {
            bad("gpu.malformed", std::format("unsupported .reg type '{}'", ts));
            return false;
        }
        ++i_;
        for (;;) {
            const std::string name = cur();
            if (name.size() < 2 || name[0] != '%') {
                bad("gpu.malformed", std::format("bad register name '{}'", name));
                return false;
            }
            ++i_;
            auto add = [&](const std::string& n) {
                if (regs_.contains(n) || parse_special(n)) {
                    bad("gpu.malformed", std::format("register '{}' declared twice or shadows a special register", n));
                    return false;
                }
                regs_.emplace(n, int(P.reg_names.size()));
                P.reg_names.push_back(n);
                P.reg_ty.push_back(*ty);
                if (P.reg_names.size() > 65536) {
                    bad("gpu.hazard_reg_limit", "more than 65536 declared registers");
                    return false;
                }
                return true;
            };
            if (eat("<")) {
                const auto cnt = parse_int_lit(cur());
                if (!cnt || *cnt == 0 || *cnt > 65536) {
                    bad("gpu.malformed", std::format("bad register range '{}'", cur()));
                    return false;
                }
                ++i_;
                if (!expect(">")) return false;
                for (uint64_t k = 0; k < *cnt; ++k) {
                    if (!add(std::format("{}{}", name, k))) return false;
                }
            } else if (!add(name)) {
                return false;
            }
            if (eat(";")) return true;
            if (!expect(",")) return false;
        }
    }

    bool shared_decl() {
        uint32_t align = 0;
        if (eat(".align")) {
            const auto a = parse_int_lit(cur());
            if (!a || *a == 0 || *a > 256 || (*a & (*a - 1)) != 0) {
                bad("gpu.hazard_shared_limit", std::format("malformed .shared alignment '{}'", cur()));
                return false;
            }
            align = uint32_t(*a);
            ++i_;
        }
        const std::string& ts = cur();
        const auto ty = ts.size() > 1 && ts[0] == '.' ? parse_ty(std::string_view(ts).substr(1)) : std::nullopt;
        if (!ty || *ty == Ty::Pred) {
            bad("gpu.hazard_shared_limit", std::format("malformed .shared declaration (type '{}')", ts));
            return false;
        }
        ++i_;
        const std::string name = cur();
        if (name.empty() || !id_start(name[0]) || name[0] == '%' || name[0] == '.' || syms_.contains(name)) {
            bad("gpu.hazard_shared_limit", std::format("malformed .shared declaration (name '{}')", name));
            return false;
        }
        ++i_;
        if (!eat("[")) {
            bad("gpu.hazard_shared_limit", std::format("malformed .shared declaration: '{}' needs a static [count]", name));
            return false;
        }
        const auto cnt = parse_int_lit(cur());
        if (!cnt || *cnt == 0 || *cnt > (uint64_t(1) << 32)) {
            bad("gpu.hazard_shared_limit", std::format("malformed .shared declaration: '{}[{}]' (static count >= 1 required)", name, cur()));
            return false;
        }
        ++i_;
        if (!expect("]") || !expect(";")) return false;
        const uint64_t el = ty_bytes(*ty);
        if (align == 0) align = uint32_t(el);
        if (align < el) {
            bad("gpu.hazard_shared_limit", std::format("malformed .shared declaration: '{}' under-aligned (.align {} < {})", name, align, el));
            return false;
        }
        SharedDecl s;
        s.name = name;
        s.ty = *ty;
        s.align = align;
        s.count = *cnt;
        s.bytes = *cnt * el;
        s.offset = (P.shared_bytes + align - 1) / align * align;
        P.shared_bytes = s.offset + s.bytes;
        const int id = sym(name);
        P.syms[size_t(id)].k = Sym::K::Shared;
        P.syms[size_t(id)].index = int(P.shared.size());
        P.shared.push_back(std::move(s));
        return true;
    }

    bool body() {
        for (;;) {
            if (i_ >= t_.size()) {
                bad("gpu.malformed", "unterminated kernel body");
                return false;
            }
            const std::string s = cur();
            if (s == "}") {
                ++i_;
                return true;
            }
            if (s == "{") {
                bad("gpu.malformed", "nested { } scopes are not accepted");
                return false;
            }
            if (s == ".reg") {
                ++i_;
                if (!reg_decl()) return false;
                continue;
            }
            if (s == ".shared") {
                ++i_;
                if (!shared_decl()) return false;
                continue;
            }
            if (s == ".local") {
                bad("gpu.hazard_local_memory", ".local (per-thread stack) memory is not accepted");
                return false;
            }
            if (s == ".param" || s == ".const" || s == ".global" || s == ".tex" || s == ".surf") {
                bad("gpu.malformed", std::format("'{}' declarations inside the kernel are not accepted", s));
                return false;
            }
            if (s == ".pragma" || s == ".loc" || s == ".file" || s == ".section") {
                bad("gpu.malformed", std::format("'{}' is not accepted", s));
                return false;
            }
            // label?
            if (i_ + 1 < t_.size() && t_[i_ + 1].s == ":" && !s.empty() && s[0] != '%' && s[0] != '.' && id_start(s[0])) {
                if (label_defs_.contains(s)) {
                    bad("gpu.malformed", std::format("label '{}' defined twice", s));
                    return false;
                }
                label_defs_.emplace(s, int(P.insts.size()));
                i_ += 2;
                continue;
            }
            if (!instruction()) return false;
        }
    }

    bool operand(Opnd& o, bool& vector_operand) {
        const std::string s = cur();
        if (s == "{") {
            vector_operand = true;
            bad("gpu.illegal_instruction", "vector operands { ... } are not accepted");
            return false;
        }
        if (s == "[") {
            ++i_;
            o.k = Opnd::K::Mem;
            const std::string b = cur();
            if (!b.empty() && b[0] == '%') {
                const auto it = regs_.find(b);
                if (it == regs_.end()) {
                    bad(parse_special(b) ? "gpu.illegal_instruction" : "gpu.undeclared_register",
                        std::format("address base '{}' is not a declared register", b));
                    return false;
                }
                o.reg = it->second;
            } else if (!b.empty() && id_start(b[0]) && b[0] != '.') {
                o.sym = sym(b);
            } else {
                bad("gpu.malformed", std::format("bad address base '{}'", b));
                return false;
            }
            ++i_;
            if (cur() == "+" || cur() == "-") {
                const bool neg = cur() == "-";
                ++i_;
                const auto v = parse_int_lit(cur());
                if (!v || *v > (uint64_t(1) << 31)) {
                    bad("gpu.malformed", std::format("bad address offset '{}'", cur()));
                    return false;
                }
                o.off = neg ? -int64_t(*v) : int64_t(*v);
                ++i_;
            }
            return expect("]");
        }
        bool neg = false;
        if (s == "-") {
            neg = true;
            ++i_;
        }
        const std::string v = cur();
        if (v.empty()) {
            bad("gpu.malformed", "missing operand");
            return false;
        }
        if (v[0] >= '0' && v[0] <= '9') {
            o.k = Opnd::K::Imm;
            if (auto iv = parse_int_lit(v)) {
                o.imm = neg ? uint64_t(0) - *iv : *iv;
            } else if (auto fv = parse_float_lit(v)) {
                o.fimm = fv->second;
                o.imm = fv->first;
                if (neg) o.imm ^= fv->second == 4 ? uint64_t(0x80000000u) : uint64_t(0x8000000000000000ull);
            } else {
                bad("gpu.malformed", std::format("bad immediate '{}'", v));
                return false;
            }
            ++i_;
            return true;
        }
        if (neg) {
            bad("gpu.malformed", "negation applies to immediates only");
            return false;
        }
        if (v[0] == '%') {
            if (auto sp = parse_special(v)) {
                o.k = Opnd::K::Special;
                o.sp = *sp;
            } else if (auto it = regs_.find(v); it != regs_.end()) {
                o.k = Opnd::K::Reg;
                o.reg = it->second;
            } else if (v.starts_with("%tid") || v.starts_with("%ntid") || v.starts_with("%ctaid") || v.starts_with("%nctaid") ||
                       v.starts_with("%clock") || v.starts_with("%smid") || v.starts_with("%warpid") || v.starts_with("%globaltimer") ||
                       v.starts_with("%lanemask") || v.starts_with("%nsmid") || v.starts_with("%gridid") || v.starts_with("%envreg") ||
                       v.starts_with("%pm") || v.starts_with("%dynamic_smem") || v.starts_with("%total_smem")) {
                bad("gpu.illegal_instruction", std::format("special register '{}' is not whitelisted", v));
                return false;
            } else {
                bad("gpu.undeclared_register", std::format("register '{}' is not declared", v));
                return false;
            }
            ++i_;
            return true;
        }
        if (id_start(v[0]) && v[0] != '.') {
            o.k = Opnd::K::Sym;
            o.sym = sym(v);
            ++i_;
            return true;
        }
        bad("gpu.malformed", std::format("bad operand '{}'", v));
        return false;
    }

    bool instruction() {
        Inst in;
        in.line = line();
        if (eat("@")) {
            const bool neg = eat("!");
            const auto it = regs_.find(cur());
            if (it == regs_.end() || P.reg_ty[size_t(it->second)] != Ty::Pred) {
                bad("gpu.malformed", std::format("guard '{}' is not a declared .pred register", cur()));
                return false;
            }
            in.guard = it->second;
            in.guard_neg = neg;
            ++i_;
        }
        const std::string opc = cur();
        if (opc.empty() || !(opc[0] >= 'a' && opc[0] <= 'z')) {
            bad("gpu.malformed", std::format("expected an instruction, found '{}'", opc));
            return false;
        }
        in.text = opc;
        ++i_;
        if (opc.starts_with("mma.")) {
            const bool is_f16 = opc == "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32";
            const bool is_bf16 = opc == "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";
            if (!is_f16 && !is_bf16) return illegal(opc, "only mma.sync.aligned.m16n8k16.row.col.f32.{f16.f16,bf16.bf16}.f32 is accepted");
            if (P.target == "sm_75") return illegal(opc, "m16n8k16 Tensor Core MMA requires sm_80 or newer");
            if (!P.have_maxntid || (P.maxntid[0] * P.maxntid[1] * P.maxntid[2]) % 32 != 0) {
                return illegal(opc, "mma.sync requires a CTA size that is a multiple of 32");
            }
            auto read_tuple = [&](size_t offset, size_t count, Ty want) -> bool {
                if (!expect("{")) return false;
                for (size_t k = 0; k < count; ++k) {
                    const std::string rn = cur();
                    const auto it = regs_.find(rn);
                    if (it == regs_.end()) {
                        bad("gpu.undeclared_register", std::format("mma register '{}' is not declared", rn));
                        return false;
                    }
                    if (!reg_fits(want, P.reg_ty[size_t(it->second)])) {
                        return illegal(opc, std::format("mma register '{}' (.{}) does not fit .{}", rn, ty_name(P.reg_ty[size_t(it->second)]), ty_name(want)));
                    }
                    in.mma_regs[offset + k] = it->second;
                    ++i_;
                    if (k + 1 < count && !expect(",")) return false;
                }
                return expect("}");
            };
            if (!read_tuple(0, 4, Ty::F32) || !expect(",") || !read_tuple(4, 4, Ty::B32) || !expect(",") ||
                !read_tuple(8, 2, Ty::B32) || !expect(",") || !read_tuple(10, 4, Ty::F32) || !expect(";")) {
                return false;
            }
            in.op = Op::MmaSync;
            in.ty = Ty::F32;
            in.mma_bf16 = is_bf16;
            P.insts.push_back(std::move(in));
            return true;
        }
        std::vector<Opnd> ops;
        bool vec = false;
        if (cur() != ";") {
            for (;;) {
                Opnd o;
                if (cur() == "(") {  // call ( ... ), vprintf, ... -- report through the hazard classifier
                    ops.push_back(o);
                    break;
                }
                if (!operand(o, vec)) return false;
                if (cur() == "|") {
                    bad("gpu.illegal_instruction", std::format("'{}': predicate-pair destinations are not accepted", opc));
                    return false;
                }
                ops.push_back(o);
                if (eat(",")) continue;
                break;
            }
        }
        // hazards first: a forbidden instruction is reported by its hazard class, whatever follows it
        std::string_view base(opc);
        base = base.substr(0, base.find('.'));
        for (const Opnd& o : ops) {
            if ((o.k == Opnd::K::Sym || o.k == Opnd::K::Mem) && o.sym >= 0) {
                const std::string& n = P.syms[size_t(o.sym)].name;
                if (n == "vprintf" || n == "malloc" || n == "free" || n == "__assertfail" || n == "printf") {
                    bad("gpu.hazard_syscall", std::format("'{}' references the system function '{}'", opc, n));
                    return false;
                }
            }
        }
        if (base == "trap" || base == "brkpt" || base == "exit" || base == "pmevent") {
            bad("gpu.hazard_trap", std::format("'{}' (trap / breakpoint / unstructured exit can deadlock bar.sync)", opc));
            return false;
        }
        if (base == "call" || base == "vprintf" || base == "malloc" || base == "free" || base == "asm") {
            bad("gpu.hazard_syscall", std::format("'{}' (external / indirect call)", opc));
            return false;
        }
        if (base == "brx" || base == "jmp") {
            bad("gpu.hazard_indirect_branch", std::format("'{}' (indirect branch)", opc));
            return false;
        }
        if (cur() != ";") {
            bad("gpu.malformed", std::format("'{}': expected ';', found '{}'", opc, cur()));
            return false;
        }
        ++i_;
        if (!decode(in, opc, ops)) return false;
        if (!type_check(in, opc)) return false;
        P.insts.push_back(std::move(in));
        return true;
    }

    // PTX operand type rules for the instruction's declared type T: a .pred T takes .pred registers only and a .pred
    // register is never a data operand; otherwise the register is exactly as wide as T, and of a compatible kind
    // (.fN takes .fN / .bN, .uN / .sN take .bN / .uN / .sN, .bN takes any N-bit register).
    static bool reg_fits(Ty T, Ty R) {
        if (T == Ty::Pred || R == Ty::Pred) return T == R;
        if (ty_bytes(T) != ty_bytes(R)) return false;
        if (ty_bytes(T) == 2) return true;  // .b16 / .f16 / .bf16 share 16-bit registers
        if (ty_float(T)) return ty_float(R) || R == Ty::B32 || R == Ty::B64;
        if (ty_int(T) && T != Ty::B32 && T != Ty::B64) return !ty_float(R);
        return true;
    }
    bool type_check(const Inst& in, const std::string& opc) {
        auto rty = [&](size_t k) { return P.reg_ty[size_t(in.o[k].reg)]; };
        auto mismatch = [&](size_t k, std::string_view want) {
            return illegal(opc, std::format("operand {} '{}' (.{}) does not fit {}", k, P.reg_names[size_t(in.o[k].reg)], ty_name(rty(k)), want));
        };
        // a value operand of type T: registers by reg_fits; special registers are 32-bit unsigned
        auto val = [&](size_t k, Ty T) {
            const Opnd& o = in.o[k];
            if (o.k == Opnd::K::Reg && !reg_fits(T, rty(k))) return mismatch(k, std::format(".{}", ty_name(T)));
            if (o.k == Opnd::K::Special && (ty_bytes(T) != 4 || !ty_int(T))) {
                return illegal(opc, std::format("operand {} is a 32-bit special register, the instruction type is .{}", k, ty_name(T)));
            }
            if (o.k == Opnd::K::Imm && T == Ty::Pred) return illegal(opc, "a .pred operand cannot be an immediate");
            return true;
        };
        auto int_reg = [&](size_t k, unsigned bytes, std::string_view what) {  // an integer register of `bytes` (or an immediate)
            const Opnd& o = in.o[k];
            if (o.k == Opnd::K::Reg && (ty_bytes(rty(k)) != bytes || !ty_int(rty(k)))) return mismatch(k, what);
            if (o.k == Opnd::K::Special && bytes != 4) return illegal(opc, std::format("operand {}: {}", k, what));
            return true;
        };
        auto addr = [&](size_t k, bool global) {  // [reg + disp]: a 64-bit global address, a 32- or 64-bit shared one
            const Opnd& m = in.o[k];
            if (m.reg < 0) return true;
            const Ty R = P.reg_ty[size_t(m.reg)];
            if (!ty_int(R) || (global ? ty_bytes(R) != 8 : ty_bytes(R) == 0)) {
                return illegal(opc, std::format("address register '{}' (.{}) is not a {} address", P.reg_names[size_t(m.reg)], ty_name(R),
                                                global ? "64-bit .global" : "32- / 64-bit .shared"));
            }
            return true;
        };
        auto all = [&](Ty T, size_t from = 0) {
            for (size_t k = from; k < in.n; ++k) {
                if (!val(k, T)) return false;
            }
            return true;
        };
        const Ty wide = in.ty == Ty::S32 ? Ty::S64 : Ty::U64;
        switch (in.op) {
            case Op::Mov:
                if (in.o[1].k == Opnd::K::Sym) return val(0, in.ty);  // a .shared array address: as wide as the mov type
                return all(in.ty);
            case Op::LdParam: return val(0, in.ty);
            case Op::LdGlobal: return val(0, in.ty) && addr(1, true);
            case Op::StGlobal: return addr(0, true) && val(1, in.ty);
            case Op::LdShared: return val(0, in.ty) && addr(1, false);
            case Op::StShared: return addr(0, false) && val(1, in.ty);
            case Op::Shl: case Op::Shr: return val(0, in.ty) && val(1, in.ty) && int_reg(2, 4, "a .u32 shift amount");
            case Op::MulWide: return val(0, wide) && val(1, in.ty) && val(2, in.ty);
            case Op::MadWide: return val(0, wide) && val(1, in.ty) && val(2, in.ty) && val(3, wide);
            case Op::Setp: return val(0, Ty::Pred) && val(1, in.ty2) && val(2, in.ty2);
            case Op::Selp: return val(0, in.ty) && val(1, in.ty) && val(2, in.ty) && val(3, Ty::Pred);
            case Op::Cvt: return val(0, in.ty) && val(1, in.ty2);
            case Op::Cvta: return int_reg(0, 8, "a 64-bit address") && int_reg(1, 8, "a 64-bit address");
            case Op::ShflBfly: case Op::ShflDown:
                return val(0, Ty::B32) && val(1, Ty::B32) && int_reg(2, 4, "a 32-bit lane operand") && int_reg(3, 4, "a 32-bit clamp operand") &&
                       int_reg(4, 4, "a 32-bit member mask");
            case Op::CpAsync: return addr(0, false) && addr(1, true);
            case Op::CpAsyncCommit: case Op::CpAsyncWait: case Op::MmaSync:
            case Op::Bra: case Op::Bar: case Op::Membar: case Op::Ret: return true;
            default: return all(in.ty);
        }
    }

    bool illegal(const std::string& opc, std::string_view why = {}) {
        bad("gpu.illegal_instruction", why.empty() ? std::format("'{}' is not on the JOT-PTX-CERT/1 whitelist", opc)
                                                   : std::format("'{}': {}", opc, why));
        return false;
    }

    // Splits "a.b.c" into parts.
    static std::vector<std::string_view> parts(std::string_view s) {
        std::vector<std::string_view> v;
        size_t b = 0;
        for (size_t k = 0; k <= s.size(); ++k) {
            if (k == s.size() || s[k] == '.') {
                v.push_back(s.substr(b, k - b));
                b = k + 1;
            }
        }
        return v;
    }

    bool decode(Inst& in, const std::string& opc, const std::vector<Opnd>& ops) {
        const auto p = parts(opc);
        const std::string_view b = p[0];
        auto nops = [&](size_t n) {
            if (ops.size() != n) return illegal(opc, std::format("expects {} operands, has {}", n, ops.size()));
            in.n = uint8_t(n);
            for (size_t k = 0; k < n; ++k) in.o[k] = ops[k];
            return true;
        };
        auto is_reg = [&](size_t k) { return in.o[k].k == Opnd::K::Reg; };
        auto val = [&](size_t k) { return in.o[k].k == Opnd::K::Reg || in.o[k].k == Opnd::K::Imm || in.o[k].k == Opnd::K::Special; };
        auto tail_ty = [&](size_t from) -> std::optional<Ty> {
            if (p.size() != from + 1) return std::nullopt;
            return parse_ty(p[from]);
        };
        auto dst_src = [&](size_t n) {  // operand 0 a register, the rest values
            if (!nops(n)) return false;
            if (!is_reg(0)) return illegal(opc, "destination must be a register");
            for (size_t k = 1; k < n; ++k) {
                if (!val(k)) return illegal(opc, "sources must be registers, special registers or immediates");
            }
            return true;
        };
        if (b == "mov") {
            const auto t = tail_ty(1);
            if (!t) return illegal(opc);
            in.op = Op::Mov;
            in.ty = *t;
            if (!nops(2) || !is_reg(0)) return illegal(opc, "mov d, a");
            if (in.o[1].k == Opnd::K::Sym) {
                const Sym& s = P.syms[size_t(in.o[1].sym)];
                if (s.k != Sym::K::Shared || (in.ty != Ty::U32 && in.ty != Ty::U64 && in.ty != Ty::B32 && in.ty != Ty::B64)) {
                    return illegal(opc, std::format("mov of symbol '{}' (only .shared array addresses may be taken)", s.name));
                }
            } else if (!val(1)) {
                return illegal(opc);
            }
            return true;
        }
        if (b == "ld" || b == "st") {
            if (p.size() != 3) return illegal(opc, "vector / cache-qualified accesses are not accepted");
            const auto t = parse_ty(p[2]);
            if (!t || *t == Ty::Pred) return illegal(opc);
            in.ty = *t;
            if (!nops(2)) return false;
            const size_t m = b == "ld" ? 1 : 0, r = b == "ld" ? 0 : 1;
            if (in.o[m].k != Opnd::K::Mem) return illegal(opc, "address operand [..] required");
            if (b == "ld" && !is_reg(r)) return illegal(opc, "destination must be a register");
            if (b == "st" && !val(r)) return illegal(opc, "stored value must be a register or immediate");
            if (p[1] == "param") {
                if (b != "ld") return illegal(opc);
                if (in.o[1].reg >= 0 || in.o[1].sym < 0 || P.syms[size_t(in.o[1].sym)].k != Sym::K::Param || in.o[1].off != 0) {
                    return illegal(opc, "ld.param reads one declared .param by name");
                }
                in.op = Op::LdParam;
                return true;
            }
            if (p[1] == "global") {
                if (in.o[m].reg < 0) return illegal(opc, "global accesses go through a register address");
                in.op = b == "ld" ? Op::LdGlobal : Op::StGlobal;
                return true;
            }
            if (p[1] == "shared") {
                if (in.o[m].reg < 0 && (in.o[m].sym < 0 || P.syms[size_t(in.o[m].sym)].k != Sym::K::Shared)) {
                    return illegal(opc, "shared address must be a register or a .shared array");
                }
                in.op = b == "ld" ? Op::LdShared : Op::StShared;
                return true;
            }
            return illegal(opc, "only .param / .global / .shared state spaces are accepted");
        }
        if (b == "add" || b == "sub") {
            size_t k = 1;
            if (p.size() == 3 && p[1] == "rn") {
                in.rnd = Rnd::Rn;
                k = 2;
            }
            const auto t = tail_ty(k);
            if (!t || *t == Ty::Pred || *t == Ty::B32 || *t == Ty::B64 || (in.rnd == Rnd::Rn && !ty_float(*t))) return illegal(opc);
            in.op = b == "add" ? Op::Add : Op::Sub;
            in.ty = *t;
            return dst_src(3);
        }
        if (b == "mul" || b == "mad") {
            const bool mad = b == "mad";
            if (p.size() == 3 && (p[1] == "lo" || p[1] == "wide")) {
                const auto t = parse_ty(p[2]);
                if (!t || !ty_int(*t) || *t == Ty::B32 || *t == Ty::B64) return illegal(opc);
                if (p[1] == "wide" && *t != Ty::U32 && *t != Ty::S32) return illegal(opc);
                in.op = p[1] == "lo" ? (mad ? Op::MadLo : Op::MulLo) : (mad ? Op::MadWide : Op::MulWide);
                in.ty = *t;
                return dst_src(mad ? 4 : 3);
            }
            size_t k = 1;
            if (p.size() == 3 && p[1] == "rn") {
                in.rnd = Rnd::Rn;
                k = 2;
            }
            const auto t = tail_ty(k);
            if (!t || !ty_float(*t)) return illegal(opc);
            if (mad && in.rnd != Rnd::Rn) return illegal(opc, "mad on floats needs .rn");
            in.op = mad ? Op::Fma : Op::MulF;
            in.ty = *t;
            return dst_src(mad ? 4 : 3);
        }
        if (b == "fma") {
            if (p.size() != 3 || p[1] != "rn") return illegal(opc);
            const auto t = parse_ty(p[2]);
            if (!t || !ty_float(*t)) return illegal(opc);
            in.op = Op::Fma;
            in.rnd = Rnd::Rn;
            in.ty = *t;
            return dst_src(4);
        }
        if (b == "div" || b == "rem") {
            size_t k = 1;
            if (b == "div" && p.size() == 3 && p[1] == "rn") {
                in.rnd = Rnd::Rn;
                k = 2;
            }
            const auto t = tail_ty(k);
            if (!t || *t == Ty::Pred || *t == Ty::B32 || *t == Ty::B64) return illegal(opc);
            if (ty_float(*t) != (in.rnd == Rnd::Rn) || (b == "rem" && ty_float(*t))) return illegal(opc);
            in.op = b == "div" ? Op::Div : Op::Rem;
            in.ty = *t;
            return dst_src(3);
        }
        if (b == "sqrt" || b == "ex2" || b == "lg2") {
            if (p.size() != 3) return illegal(opc);
            const auto t = parse_ty(p[2]);
            if (!t || !ty_float(*t)) return illegal(opc);
            if (b == "sqrt" && p[1] == "rn") in.rnd = Rnd::Rn;
            else if (p[1] == "approx" && *t == Ty::F32) in.rnd = Rnd::Approx;
            else return illegal(opc);
            in.op = b == "sqrt" ? Op::Sqrt : b == "ex2" ? Op::Ex2 : Op::Lg2;
            in.ty = *t;
            return dst_src(2);
        }
        if (b == "min" || b == "max" || b == "neg" || b == "abs") {
            const auto t = tail_ty(1);
            if (!t || *t == Ty::Pred || *t == Ty::B32 || *t == Ty::B64) return illegal(opc);
            if ((b == "neg" || b == "abs") && (*t == Ty::U32 || *t == Ty::U64)) return illegal(opc);
            in.op = b == "min" ? Op::Min : b == "max" ? Op::Max : b == "neg" ? Op::Neg : Op::Abs;
            in.ty = *t;
            return dst_src(b == "min" || b == "max" ? 3 : 2);
        }
        if (b == "and" || b == "or" || b == "xor" || b == "not") {
            const auto t = tail_ty(1);
            if (!t || (*t != Ty::Pred && *t != Ty::B32 && *t != Ty::B64)) return illegal(opc);
            in.op = b == "and" ? Op::And : b == "or" ? Op::Or : b == "xor" ? Op::Xor : Op::Not;
            in.ty = *t;
            return dst_src(b == "not" ? 2 : 3);
        }
        if (b == "shl" || b == "shr") {
            const auto t = tail_ty(1);
            if (!t || *t == Ty::Pred || ty_float(*t)) return illegal(opc);
            if (b == "shl" && *t != Ty::B32 && *t != Ty::B64) return illegal(opc);
            in.op = b == "shl" ? Op::Shl : Op::Shr;
            in.ty = *t;
            return dst_src(3);
        }
        if (b == "setp") {
            if (p.size() != 3) return illegal(opc, "setp.CMP.TYPE d, a, b (no .and / .or combining)");
            static constexpr std::pair<std::string_view, Cmp> kC[] = {
                {"eq", Cmp::Eq},   {"ne", Cmp::Ne},   {"lt", Cmp::Lt},   {"le", Cmp::Le},   {"gt", Cmp::Gt},   {"ge", Cmp::Ge},
                {"lo", Cmp::Lo},   {"ls", Cmp::Ls},   {"hi", Cmp::Hi},   {"hs", Cmp::Hs},   {"equ", Cmp::Equ}, {"neu", Cmp::Neu},
                {"ltu", Cmp::Ltu}, {"leu", Cmp::Leu}, {"gtu", Cmp::Gtu}, {"geu", Cmp::Geu}, {"num", Cmp::Num}, {"nan", Cmp::Nan}};
            bool found = false;
            for (const auto& [n, c] : kC) {
                if (n == p[1]) {
                    in.cmp = c;
                    found = true;
                }
            }
            const auto t = parse_ty(p[2]);
            if (!found || !t || *t == Ty::Pred) return illegal(opc);
            const bool unordered = in.cmp >= Cmp::Equ;
            const bool unsigned_only = in.cmp >= Cmp::Lo && in.cmp <= Cmp::Hs;
            if (unordered && !ty_float(*t)) return illegal(opc);
            if (unsigned_only && (ty_float(*t) || ty_signed(*t))) return illegal(opc);
            in.op = Op::Setp;
            in.ty = Ty::Pred;
            in.ty2 = *t;
            if (!dst_src(3)) return false;
            if (P.reg_ty[size_t(in.o[0].reg)] != Ty::Pred) return illegal(opc, "setp writes a .pred register");
            return true;
        }
        if (b == "selp") {
            const auto t = tail_ty(1);
            if (!t || *t == Ty::Pred) return illegal(opc);
            in.op = Op::Selp;
            in.ty = *t;
            if (!dst_src(4)) return false;
            if (!is_reg(3) || P.reg_ty[size_t(in.o[3].reg)] != Ty::Pred) return illegal(opc, "selp selector must be a .pred register");
            return true;
        }
        if (b == "cvt") {
            size_t k = 1;
            if (p.size() == 4) {
                static constexpr std::pair<std::string_view, Rnd> kR[] = {{"rn", Rnd::Rn},   {"rz", Rnd::Rz},   {"rm", Rnd::Rm},
                                                                          {"rp", Rnd::Rp},   {"rni", Rnd::Rni}, {"rzi", Rnd::Rzi},
                                                                          {"rmi", Rnd::Rmi}, {"rpi", Rnd::Rpi}};
                for (const auto& [n, r] : kR) {
                    if (n == p[1]) in.rnd = r;
                }
                if (in.rnd == Rnd::None) return illegal(opc);
                k = 2;
            } else if (p.size() != 3) {
                return illegal(opc);
            }
            const auto d = parse_ty(p[k]), s = parse_ty(p[k + 1]);
            if (!d || !s || *d == Ty::Pred || *s == Ty::Pred || *d == Ty::B32 || *d == Ty::B64 || *s == Ty::B32 || *s == Ty::B64) {
                return illegal(opc);
            }
            const bool fd = ty_float(*d), fs = ty_float(*s);
            // exact rounding contract: int<-int none; float<-int .rn; int<-float .rni/.rzi/.rmi/.rpi; f64<-f32 none; f32<-f64 .rn;
            // f16/bf16 mixed-precision: f16<-f32 .rn, f32<-f16 none, bf16<-f32 .rn (sm_80+), f32<-bf16 none (sm_80+)
            bool ok;
            if (*d == Ty::F16 && *s == Ty::F32) ok = in.rnd == Rnd::Rn;
            else if (*d == Ty::F32 && *s == Ty::F16) ok = in.rnd == Rnd::None;
            else if (*d == Ty::BF16 && *s == Ty::F32) ok = in.rnd == Rnd::Rn && P.target != "sm_75";
            else if (*d == Ty::F32 && *s == Ty::BF16) ok = in.rnd == Rnd::None && P.target != "sm_75";
            else if (ty_half(*d) || ty_half(*s) || *d == Ty::B16 || *s == Ty::B16) ok = false;
            else if (!fd && !fs) ok = in.rnd == Rnd::None;
            else if (fd && !fs) ok = in.rnd == Rnd::Rn;
            else if (!fd && fs) ok = in.rnd == Rnd::Rni || in.rnd == Rnd::Rzi || in.rnd == Rnd::Rmi || in.rnd == Rnd::Rpi;
            else if (*d == Ty::F64 && *s == Ty::F32) ok = in.rnd == Rnd::None;
            else if (*d == Ty::F32 && *s == Ty::F64) ok = in.rnd == Rnd::Rn;
            else ok = false;
            if (!ok) return illegal(opc, "unsupported conversion / rounding combination");
            in.op = Op::Cvt;
            in.ty = *d;
            in.ty2 = *s;
            return dst_src(2);
        }
        if (b == "cp") {
            if (P.target == "sm_75") return illegal(opc, "cp.async requires sm_80 or newer");
            if (opc == "cp.async.commit_group") {
                if (!ops.empty()) return illegal(opc, "cp.async.commit_group takes no operands");
                in.op = Op::CpAsyncCommit;
                return true;
            }
            if (opc == "cp.async.wait_group") {
                if (ops.size() != 1 || ops[0].k != Opnd::K::Imm || ops[0].fimm != 0 || ops[0].imm > 8) {
                    return illegal(opc, "cp.async.wait_group requires an immediate count in [0, 8]");
                }
                in.op = Op::CpAsyncWait;
                in.n = 1;
                in.o[0] = ops[0];
                return true;
            }
            if (opc == "cp.async.ca.shared.global" || opc == "cp.async.cg.shared.global") {
                if (!nops(3)) return false;
                if (in.o[0].k != Opnd::K::Mem || in.o[1].k != Opnd::K::Mem) {
                    return illegal(opc, "cp.async requires [shared], [global], size");
                }
                if (in.o[2].k != Opnd::K::Imm || in.o[2].fimm != 0) return illegal(opc, "cp.async size must be a constant");
                const uint64_t sz = in.o[2].imm;
                const bool cg = opc == "cp.async.cg.shared.global";
                if (cg ? (sz != 16) : (sz != 4 && sz != 8 && sz != 16)) {
                    return illegal(opc, cg ? "cp.async.cg requires 16-byte transfers" : "cp.async.ca requires 4, 8, or 16 bytes");
                }
                in.op = Op::CpAsync;
                in.async_bytes = uint32_t(sz);
                return true;
            }
            return illegal(opc);
        }
        if (b == "cvta") {
            if (opc != "cvta.to.global.u64") return illegal(opc);
            in.op = Op::Cvta;
            in.ty = Ty::U64;
            return dst_src(2);
        }
        if (b == "bra") {
            if (!(p.size() == 1 || (p.size() == 2 && p[1] == "uni"))) return illegal(opc);
            if (ops.size() != 1) return illegal(opc, "bra takes one label");
            if (ops[0].k == Opnd::K::Reg) {
                bad("gpu.hazard_indirect_branch", std::format("'{}' through a register", opc));
                return false;
            }
            if (ops[0].k != Opnd::K::Sym) {
                bad("gpu.hazard_indirect_branch", std::format("'{}' target is not a label", opc));
                return false;
            }
            in.op = Op::Bra;
            in.n = 1;
            in.o[0] = ops[0];
            pending_branches_.emplace_back(P.insts.size(), P.syms[size_t(ops[0].sym)].name);
            return true;
        }
        if (b == "bar") {
            if (opc != "bar.sync") return illegal(opc, "only bar.sync is accepted");
            if (ops.size() != 1 || ops[0].k != Opnd::K::Imm || ops[0].fimm != 0 || ops[0].imm != 0) {
                return illegal(opc, "only the whole-CTA barrier `bar.sync 0` is accepted");
            }
            in.op = Op::Bar;
            in.n = 1;
            in.o[0] = ops[0];
            return true;
        }
        if (b == "shfl") {
            if (opc != "shfl.sync.bfly.b32" && opc != "shfl.sync.down.b32") return illegal(opc);
            in.op = opc == "shfl.sync.bfly.b32" ? Op::ShflBfly : Op::ShflDown;
            in.ty = Ty::B32;
            if (!dst_src(5)) return false;
            if (ty_bytes(P.reg_ty[size_t(in.o[0].reg)]) != 4) return illegal(opc, "shuffles move 32-bit registers");
            return true;
        }
        if (b == "membar") {
            if (opc != "membar.cta" || !ops.empty()) return illegal(opc);
            in.op = Op::Membar;
            return true;
        }
        if (b == "ret") {
            if (!(p.size() == 1 || (p.size() == 2 && p[1] == "uni")) || !ops.empty()) return illegal(opc);
            in.op = Op::Ret;
            return true;
        }
        return illegal(opc);
    }
};

inline Program parse_program(std::string_view ptx) {
    Program P;
    auto toks = tokenize(ptx, P.diags);
    if (!P.diags.empty()) return P;
    Parser(std::move(toks), P).run();
    if (P.structural_ok && P.insts.empty()) {
        P.diags.push_back({"gpu.malformed", "entry", "empty kernel body"});
        P.structural_ok = false;
    }
    if (P.structural_ok && P.diags.empty()) {
        const Inst& last = P.insts.back();
        if (!((last.op == Op::Ret || last.op == Op::Bra) && last.guard < 0)) {
            P.diags.push_back({"gpu.malformed", std::format("line {}", last.line), "control falls off the end of the kernel (no final ret / bra)"});
            P.structural_ok = false;
        }
    }
    return P;
}

// =====================================================================================
// Control-flow graph, dominators, post-dominators, control dependence
// =====================================================================================
struct Cfg {
    std::vector<int> block_of;                     // instruction -> block
    std::vector<std::pair<int, int>> range;        // block -> [first, last] instruction
    std::vector<std::vector<int>> succ, pred;      // EXIT = nblocks
    std::vector<bool> reachable;
    int nblocks = 0;
};

inline Cfg build_cfg(const Program& P) {
    Cfg G;
    const int n = int(P.insts.size());
    std::vector<bool> leader(size_t(n) + 1, false);
    leader[0] = true;
    for (int i = 0; i < n; ++i) {
        const Inst& in = P.insts[size_t(i)];
        if (in.op == Op::Bra || in.op == Op::Ret) leader[size_t(i) + 1] = true;
        if (in.op == Op::Bra && in.target >= 0) leader[size_t(in.target)] = true;
    }
    G.block_of.assign(size_t(n), -1);
    for (int i = 0; i < n; ++i) {
        if (leader[size_t(i)]) G.range.push_back({i, i});
        G.range.back().second = i;
        G.block_of[size_t(i)] = int(G.range.size()) - 1;
    }
    G.nblocks = int(G.range.size());
    const int EXIT = G.nblocks;
    G.succ.assign(size_t(G.nblocks) + 1, {});
    G.pred.assign(size_t(G.nblocks) + 1, {});
    for (int b = 0; b < G.nblocks; ++b) {
        const int last = G.range[size_t(b)].second;
        const Inst& in = P.insts[size_t(last)];
        auto add = [&](int s) {
            if (std::find(G.succ[size_t(b)].begin(), G.succ[size_t(b)].end(), s) == G.succ[size_t(b)].end()) G.succ[size_t(b)].push_back(s);
        };
        const int next = last + 1 < n ? G.block_of[size_t(last) + 1] : EXIT;
        if (in.op == Op::Bra) {
            add(in.target >= 0 ? G.block_of[size_t(in.target)] : EXIT);
            if (in.guard >= 0) add(next);
        } else if (in.op == Op::Ret) {
            add(EXIT);
            if (in.guard >= 0) add(next);
        } else {
            add(next);
        }
    }
    for (int b = 0; b < G.nblocks; ++b) {
        for (int s : G.succ[size_t(b)]) G.pred[size_t(s)].push_back(b);
    }
    G.reachable.assign(size_t(G.nblocks) + 1, false);
    std::vector<int> st{0};
    G.reachable[0] = true;
    while (!st.empty()) {
        const int b = st.back();
        st.pop_back();
        if (b == EXIT) continue;
        for (int s : G.succ[size_t(b)]) {
            if (!G.reachable[size_t(s)]) {
                G.reachable[size_t(s)] = true;
                st.push_back(s);
            }
        }
    }
    return G;
}

using BitSet = std::vector<uint64_t>;
inline bool bs_get(const BitSet& s, int i) { return (s[size_t(i) >> 6] >> (unsigned(i) & 63)) & 1; }
inline void bs_set(BitSet& s, int i) { s[size_t(i) >> 6] |= uint64_t(1) << (unsigned(i) & 63); }
inline int bs_count(const BitSet& s) {
    int c = 0;
    for (uint64_t w : s) c += std::popcount(w);
    return c;
}

// Post-dominator sets over the reachable blocks + EXIT (index nblocks).
inline std::vector<BitSet> post_dominators(const Cfg& G) {
    const int N = G.nblocks + 1;
    const size_t W = size_t(N + 63) / 64;
    BitSet all(W, 0);
    for (int i = 0; i < N; ++i) bs_set(all, i);
    std::vector<BitSet> pd(size_t(N), all);
    pd[size_t(G.nblocks)] = BitSet(W, 0);
    bs_set(pd[size_t(G.nblocks)], G.nblocks);
    bool changed = true;
    while (changed) {
        changed = false;
        for (int b = G.nblocks - 1; b >= 0; --b) {
            if (!G.reachable[size_t(b)]) continue;
            BitSet x = all;
            for (int s : G.succ[size_t(b)]) {
                for (size_t w = 0; w < W; ++w) x[w] &= pd[size_t(s)][w];
            }
            bs_set(x, b);
            if (x != pd[size_t(b)]) {
                pd[size_t(b)] = std::move(x);
                changed = true;
            }
        }
    }
    return pd;
}

inline std::vector<BitSet> dominators(const Cfg& G) {
    const int N = G.nblocks;
    const size_t W = size_t(N + 63) / 64 + 1;
    BitSet all(W, 0);
    for (int i = 0; i < N; ++i) bs_set(all, i);
    std::vector<BitSet> dom(size_t(N), all);
    dom[0] = BitSet(W, 0);
    bs_set(dom[0], 0);
    bool changed = true;
    while (changed) {
        changed = false;
        for (int b = 1; b < N; ++b) {
            if (!G.reachable[size_t(b)]) continue;
            BitSet x = all;
            for (int p : G.pred[size_t(b)]) {
                if (!G.reachable[size_t(p)]) continue;
                for (size_t w = 0; w < W; ++w) x[w] &= dom[size_t(p)][w];
            }
            bs_set(x, b);
            if (x != dom[size_t(b)]) {
                dom[size_t(b)] = std::move(x);
                changed = true;
            }
        }
    }
    return dom;
}

// Immediate post-dominator of every reachable block (EXIT for the exit's own row; -1 when unknown).
inline std::vector<int> immediate_post_dominators(const Cfg& G, const std::vector<BitSet>& pd) {
    std::vector<int> ip(size_t(G.nblocks) + 1, -1);
    for (int b = 0; b < G.nblocks; ++b) {
        if (!G.reachable[size_t(b)]) continue;
        const int want = bs_count(pd[size_t(b)]) - 1;
        for (int d = 0; d <= G.nblocks; ++d) {
            if (d != b && bs_get(pd[size_t(b)], d) && bs_count(pd[size_t(d)]) == want) {
                ip[size_t(b)] = d;
                break;
            }
        }
    }
    return ip;
}

// cd[x] = conditional-branch blocks that x is (directly) control dependent on (Ferrante, Ottenstein & Warren).
inline std::vector<std::vector<int>> control_dependence(const Cfg& G, const std::vector<int>& ipdom) {
    std::vector<std::vector<int>> cd(size_t(G.nblocks) + 1);
    for (int b = 0; b < G.nblocks; ++b) {
        if (!G.reachable[size_t(b)] || G.succ[size_t(b)].size() < 2) continue;
        for (int s : G.succ[size_t(b)]) {
            int r = s;
            int guard = 0;
            while (r >= 0 && r != ipdom[size_t(b)] && guard++ <= G.nblocks + 1) {
                if (std::find(cd[size_t(r)].begin(), cd[size_t(r)].end(), b) == cd[size_t(r)].end()) cd[size_t(r)].push_back(b);
                if (r == G.nblocks) break;
                r = ipdom[size_t(r)];
            }
        }
    }
    return cd;
}

// Registers read by an instruction (guard excluded), and the register it defines (-1: none).
inline void inst_uses(const Inst& in, std::vector<int>& out) {
    out.clear();
    if (in.op == Op::MmaSync) {
        for (size_t k = 4; k < 14; ++k) {
            if (in.mma_regs[k] >= 0) out.push_back(in.mma_regs[k]);
        }
        return;
    }
    const size_t first = (in.op == Op::StGlobal || in.op == Op::StShared || in.op == Op::CpAsync || in.op == Op::Bra || in.op == Op::Bar) ? 0 : 1;
    for (size_t k = first; k < in.n; ++k) {
        const Opnd& o = in.o[k];
        if ((o.k == Opnd::K::Reg || o.k == Opnd::K::Mem) && o.reg >= 0) out.push_back(o.reg);
    }
}
inline int inst_def(const Inst& in) {
    switch (in.op) {
        case Op::StGlobal: case Op::StShared: case Op::CpAsync: case Op::CpAsyncCommit: case Op::CpAsyncWait:
        case Op::MmaSync: case Op::Bra: case Op::Bar: case Op::Membar: case Op::Ret: return -1;
        default: return in.n > 0 && in.o[0].k == Opnd::K::Reg ? in.o[0].reg : -1;
    }
}

// =====================================================================================
// Uniformity / barrier-divergence proof
// =====================================================================================
struct UniformityResult {
    std::vector<bool> block_varying;   // the block runs under thread-varying control
    std::vector<bool> branch_varying;  // the block ends in a varying conditional branch / ret
    std::vector<std::vector<uint8_t>> in_state;  // per block entry: register -> varying
    uint32_t varying_branches = 0;
};

inline UniformityResult uniformity(const Program& P, const Cfg& G, const std::vector<std::vector<int>>& cd) {
    const size_t R = P.reg_names.size();
    UniformityResult U;
    U.block_varying.assign(size_t(G.nblocks), false);
    U.branch_varying.assign(size_t(G.nblocks), false);
    std::vector<int> uses;
    // The regions only grow from round to round (a varying region taints more definitions, which can only make more
    // branches varying), so the iteration reaches its fixpoint within 2 * nblocks + 1 rounds. It runs to that fixpoint:
    // a round cap that stopped early would certify the not-yet-tainted tail of a deep chain of joins as uniform.
    const int max_rounds = 2 * G.nblocks + 4;
    bool converged = false;
    for (int round = 0; round < max_rounds; ++round) {
        // 1. flow-sensitive taint with the current varying regions
        std::vector<std::vector<uint8_t>> in(size_t(G.nblocks), std::vector<uint8_t>(R, 0)), out = in;
        bool changed = true;
        auto transfer = [&](int b, std::vector<uint8_t> s, bool record_branch, bool& branch_var) {
            const bool region = U.block_varying[size_t(b)];
            for (int i = G.range[size_t(b)].first; i <= G.range[size_t(b)].second; ++i) {
                const Inst& x = P.insts[size_t(i)];
                const bool gv = x.guard >= 0 && s[size_t(x.guard)] != 0;
                if ((x.op == Op::Bra || x.op == Op::Ret) && x.guard >= 0 && record_branch) branch_var = gv || region;
                if (x.op == Op::MmaSync) {
                    for (size_t mk = 0; mk < 4; ++mk) {
                        if (x.mma_regs[mk] >= 0) s[size_t(x.mma_regs[mk])] = 1;
                    }
                    continue;
                }
                const int d = inst_def(x);
                if (d < 0) continue;
                bool v = region || gv;
                if (x.op == Op::ShflBfly || x.op == Op::ShflDown) v = true;
                inst_uses(x, uses);
                for (int r : uses) v = v || s[size_t(r)] != 0;
                for (size_t k = 1; k < x.n; ++k) {
                    if (x.o[k].k == Opnd::K::Special && special_varying(x.o[k].sp)) v = true;
                }
                if (x.guard >= 0) v = v || s[size_t(d)] != 0;  // a guarded write merges with the old value
                s[size_t(d)] = v ? 1 : 0;
            }
            return s;
        };
        while (changed) {
            changed = false;
            for (int b = 0; b < G.nblocks; ++b) {
                if (!G.reachable[size_t(b)]) continue;
                std::vector<uint8_t> s(R, 0);
                for (int p : G.pred[size_t(b)]) {
                    if (!G.reachable[size_t(p)]) continue;
                    for (size_t r = 0; r < R; ++r) s[r] |= out[size_t(p)][r];
                }
                in[size_t(b)] = s;
                bool dummy = false;
                auto o = transfer(b, std::move(s), false, dummy);
                if (o != out[size_t(b)]) {
                    out[size_t(b)] = std::move(o);
                    changed = true;
                }
            }
        }
        // 2. varying branches, 3. varying regions (transitively closed)
        std::vector<bool> brv(size_t(G.nblocks), false);
        for (int b = 0; b < G.nblocks; ++b) {
            if (!G.reachable[size_t(b)]) continue;
            bool v = false;
            transfer(b, in[size_t(b)], true, v);
            brv[size_t(b)] = v && G.succ[size_t(b)].size() >= 2;
        }
        std::vector<bool> bv(size_t(G.nblocks), false);
        bool grow = true;
        while (grow) {
            grow = false;
            for (int b = 0; b < G.nblocks; ++b) {
                if (bv[size_t(b)] || !G.reachable[size_t(b)]) continue;
                for (int c : cd[size_t(b)]) {
                    if (brv[size_t(c)] || bv[size_t(c)]) {
                        bv[size_t(b)] = true;
                        grow = true;
                        break;
                    }
                }
            }
        }
        // a conditional branch inside a varying region is itself varying (only some threads reach it)
        for (int b = 0; b < G.nblocks; ++b) {
            if (bv[size_t(b)] && G.succ[size_t(b)].size() >= 2) brv[size_t(b)] = true;
        }
        const bool stable = bv == U.block_varying && brv == U.branch_varying;
        U.block_varying = std::move(bv);
        U.branch_varying = std::move(brv);
        U.in_state = std::move(in);
        if (stable) {
            converged = true;
            break;
        }
    }
    if (!converged) {  // fail closed (unreachable by the monotonicity argument): everything is thread_varying
        for (int b = 0; b < G.nblocks; ++b) {
            if (!G.reachable[size_t(b)]) continue;
            U.block_varying[size_t(b)] = true;
            U.branch_varying[size_t(b)] = G.succ[size_t(b)].size() >= 2;
            std::fill(U.in_state[size_t(b)].begin(), U.in_state[size_t(b)].end(), uint8_t(1));
        }
    }
    for (int b = 0; b < G.nblocks; ++b) U.varying_branches += U.branch_varying[size_t(b)] ? 1u : 0u;
    return U;
}

// =====================================================================================
// Per-warp abstract interpretation of shared addresses (32-bank conflict analysis)
// =====================================================================================
struct AV {
    uint8_t k = 0;  // 0 bottom, 1 exact per-lane values, 2 U + offset[lane] (U warp-uniform unknown), 3 unknown
    std::array<int64_t, 32> v{};
    bool operator==(const AV&) const = default;
};

class BankAnalyzer {
public:
    // `U` (the uniformity proof) and the immediate post-dominators say where lanes that took different paths meet again.
    // For every thread_varying branch c, its region is what the successors of c reach before ipdom(c). Lanes of one warp
    // merge (a) at ipdom(c) -- also the exit of a loop whose lanes leave at different iterations -- and (b) at a region
    // block reachable from two successors of c. There a register written inside the region holds, in each lane, the
    // value of the path THAT lane took: an exact per-lane value survives, a `U + offset` form (which assumes the whole
    // warp took one path) does not.
    BankAnalyzer(const Program& prog, const Cfg& cfg, std::array<uint32_t, 3> block, std::vector<uint64_t> sym_shared_off, const UniformityResult& U,
                 const std::vector<int>& ipdom)
        : P(prog), G(cfg), blk_(block), shared_off_(std::move(sym_shared_off)) {
        merge_regs_.assign(size_t(G.nblocks), {});
        const int EXIT = G.nblocks;
        std::vector<uint8_t> seen;
        for (int c = 0; c < G.nblocks; ++c) {
            if (!G.reachable[size_t(c)] || !U.branch_varying[size_t(c)]) continue;
            const int j = ipdom[size_t(c)];
            std::vector<uint8_t> hits(size_t(G.nblocks), 0);  // how many successors of c reach the block
            std::vector<bool> region(size_t(G.nblocks), false);
            for (int s : G.succ[size_t(c)]) {
                seen.assign(size_t(G.nblocks), 0);
                std::vector<int> st;
                if (s != EXIT && s != j) st.push_back(s);
                while (!st.empty()) {
                    const int b = st.back();
                    st.pop_back();
                    if (seen[size_t(b)]) continue;
                    seen[size_t(b)] = 1;
                    region[size_t(b)] = true;
                    if (hits[size_t(b)] < 255) ++hits[size_t(b)];
                    for (int t : G.succ[size_t(b)]) {
                        if (t != EXIT && t != j && !seen[size_t(t)]) st.push_back(t);
                    }
                }
            }
            std::vector<int> defs;
            for (int b = 0; b < G.nblocks; ++b) {
                if (!region[size_t(b)]) continue;
                for (int i = G.range[size_t(b)].first; i <= G.range[size_t(b)].second; ++i) {
                    if (const int d = inst_def(P.insts[size_t(i)]); d >= 0) defs.push_back(d);
                }
            }
            if (defs.empty()) continue;
            auto mark = [&](int b) {
                auto& m = merge_regs_[size_t(b)];
                m.insert(m.end(), defs.begin(), defs.end());
            };
            if (j >= 0 && j != EXIT) mark(j);
            for (int b = 0; b < G.nblocks; ++b) {
                if (hits[size_t(b)] >= 2) mark(b);
            }
        }
        for (auto& m : merge_regs_) {
            std::sort(m.begin(), m.end());
            m.erase(std::unique(m.begin(), m.end()), m.end());
        }
    }

    // Worst conflict way of every shared access, over every warp of the CTA (0 for a kernel without shared accesses).
    uint32_t run(std::vector<std::pair<int, uint32_t>>& per_inst) {
        const uint64_t threads = uint64_t(blk_[0]) * blk_[1] * blk_[2];
        const uint64_t warps = (threads + 31) / 32;
        std::map<int, uint32_t> worst_inst;
        uint32_t worst = 0;
        bool any = false;
        for (const Inst& x : P.insts) any = any || x.op == Op::LdShared || x.op == Op::StShared;
        if (!any) return 0;
        for (uint64_t w = 0; w < warps; ++w) {
            lanes_ = int(std::min<uint64_t>(32, threads - 32 * w));
            for (int l = 0; l < 32; ++l) {
                const uint64_t t = 32 * w + uint64_t(l < lanes_ ? l : 0);
                tid_[0][size_t(l)] = int64_t(t % blk_[0]);
                tid_[1][size_t(l)] = int64_t((t / blk_[0]) % blk_[1]);
                tid_[2][size_t(l)] = int64_t(t / (uint64_t(blk_[0]) * blk_[1]));
            }
            solve();
            for (int b = 0; b < G.nblocks; ++b) {
                if (!G.reachable[size_t(b)]) continue;
                std::vector<AV> s = in_[size_t(b)];
                for (int i = G.range[size_t(b)].first; i <= G.range[size_t(b)].second; ++i) {
                    const Inst& x = P.insts[size_t(i)];
                    if (x.op == Op::LdShared || x.op == Op::StShared) {
                        const Opnd& m = x.o[x.op == Op::LdShared ? 1 : 0];
                        const uint32_t way = conflict_way(address(m, s), ty_bytes(x.ty));
                        worst = std::max(worst, way);
                        uint32_t& wi = worst_inst[i];
                        wi = std::max(wi, way);
                    }
                    step(x, s);
                }
            }
        }
        for (const auto& [i, w] : worst_inst) per_inst.emplace_back(i, w);
        return worst;
    }

private:
    const Program& P;
    const Cfg& G;
    std::array<uint32_t, 3> blk_;
    std::vector<uint64_t> shared_off_;  // symbol index -> shared offset (UINT64_MAX: not a shared symbol)
    int lanes_ = 32;
    std::array<std::array<int64_t, 32>, 3> tid_{};
    std::vector<std::vector<AV>> in_;
    std::vector<std::vector<int>> merge_regs_;  // block -> registers whose lanes may come from different paths at its entry

    AV top() const {
        AV a;
        a.k = 3;
        return a;
    }
    AV conc(int64_t c) const {
        AV a;
        a.k = 1;
        a.v.fill(c);
        return a;
    }
    AV uniform() const {
        AV a;
        a.k = 2;
        return a;
    }
    AV canon(AV a) const {
        if (a.k == 2) {
            const int64_t b = a.v[0];
            for (int l = 0; l < 32; ++l) a.v[size_t(l)] = l < lanes_ ? int64_t(uint64_t(a.v[size_t(l)]) - uint64_t(b)) : 0;
        } else if (a.k == 1) {
            for (int l = lanes_; l < 32; ++l) a.v[size_t(l)] = a.v[0];
        }
        return a;
    }
    bool lane_uniform(const AV& a) const {  // the same value in every lane
        if (a.k == 2) return canon(a) == uniform();
        if (a.k != 1) return false;
        for (int l = 1; l < lanes_; ++l) {
            if (a.v[size_t(l)] != a.v[0]) return false;
        }
        return true;
    }
    AV join(const AV& a, const AV& b) const {
        if (a.k == 0) return b;
        if (b.k == 0) return a;
        if (a.k == 3 || b.k == 3) return top();
        if (a.k == 1 && b.k == 1 && a == b) return a;
        AV ca = a, cb = b;
        ca.k = cb.k = 2;
        ca = canon(ca);
        cb = canon(cb);
        return ca == cb ? ca : top();
    }
    // At a divergent merge each lane holds the value of the path IT took: after the ordinary join only an exact per-lane
    // value (identical on every incoming path) survives; `U + offset` -- e.g. two different broadcasts -- is a per-lane mix.
    AV merged(const AV& a) const { return a.k == 2 ? top() : a; }
    // A guarded write: lane l keeps `old` unless its guard bit selects `now`.
    AV guarded(const AV& g, bool neg, const AV& old, const AV& now) const {
        if (old.k == 1 && old == now) return now;
        if (g.k == 1 || g.k == 2) {
            if (lane_uniform(g)) {  // one choice for the whole warp
                if (g.k == 1) return ((g.v[0] != 0) != neg) ? now : (old.k == 0 ? top() : old);
                return join(old, now);
            }
            if (g.k == 1 && old.k == 1 && now.k == 1) {
                AV r;
                r.k = 1;
                for (int l = 0; l < 32; ++l) r.v[size_t(l)] = ((g.v[size_t(l)] != 0) != neg) ? now.v[size_t(l)] : old.v[size_t(l)];
                return canon(r);
            }
        }
        return top();
    }
    AV special(Sp s) const {
        AV a;
        switch (s) {
            case Sp::TidX: a.k = 1; a.v = tid_[0]; return canon(a);
            case Sp::TidY: a.k = 1; a.v = tid_[1]; return canon(a);
            case Sp::TidZ: a.k = 1; a.v = tid_[2]; return canon(a);
            case Sp::LaneId:
                a.k = 1;
                for (int l = 0; l < 32; ++l) a.v[size_t(l)] = l;
                return canon(a);
            case Sp::NtidX: return conc(blk_[0]);
            case Sp::NtidY: return conc(blk_[1]);
            case Sp::NtidZ: return conc(blk_[2]);
            default: return uniform();
        }
    }
    AV value(const Opnd& o, const std::vector<AV>& s) const {
        switch (o.k) {
            case Opnd::K::Reg: return s[size_t(o.reg)].k == 0 ? top() : s[size_t(o.reg)];
            case Opnd::K::Imm: return o.fimm ? top() : conc(int64_t(o.imm));
            case Opnd::K::Special: return special(o.sp);
            case Opnd::K::Sym:
                return o.sym >= 0 && size_t(o.sym) < shared_off_.size() && shared_off_[size_t(o.sym)] != UINT64_MAX
                           ? conc(int64_t(shared_off_[size_t(o.sym)]))
                           : top();
            default: return top();
        }
    }
    AV address(const Opnd& m, const std::vector<AV>& s) const {
        AV base;
        if (m.reg >= 0) base = s[size_t(m.reg)].k == 0 ? top() : s[size_t(m.reg)];
        else if (m.sym >= 0 && size_t(m.sym) < shared_off_.size() && shared_off_[size_t(m.sym)] != UINT64_MAX) base = conc(int64_t(shared_off_[size_t(m.sym)]));
        else base = top();
        if (base.k == 1 || base.k == 2) {
            for (auto& x : base.v) x = int64_t(uint64_t(x) + uint64_t(m.off));
        }
        return base;
    }
    static int64_t wrap(int64_t x, Ty t) {
        if (ty_bytes(t) == 4) return ty_signed(t) ? int64_t(int32_t(uint32_t(x))) : int64_t(uint32_t(x));
        return x;
    }
    template <class F>
    AV lanewise(const AV& a, const AV& b, Ty t, F&& f) const {
        AV r;
        r.k = 1;
        for (int l = 0; l < 32; ++l) r.v[size_t(l)] = wrap(f(a.v[size_t(l)], b.v[size_t(l)]), t);
        return canon(r);
    }
    AV arith(Op op, const AV& a, const AV& b, Ty t) const {
        if (a.k == 3 || b.k == 3 || a.k == 0 || b.k == 0) return top();
        auto add = [](int64_t x, int64_t y) { return int64_t(uint64_t(x) + uint64_t(y)); };
        auto sub = [](int64_t x, int64_t y) { return int64_t(uint64_t(x) - uint64_t(y)); };
        auto mul = [](int64_t x, int64_t y) { return int64_t(uint64_t(x) * uint64_t(y)); };
        if (a.k == 1 && b.k == 1) {
            switch (op) {
                case Op::Add: return lanewise(a, b, t, add);
                case Op::Sub: return lanewise(a, b, t, sub);
                case Op::MulLo: case Op::MulWide: return lanewise(a, b, t, mul);
                case Op::Shl: return lanewise(a, b, t, [&](int64_t x, int64_t y) { return uint64_t(y) >= ty_bytes(t) * 8u ? 0 : int64_t(uint64_t(x) << y); });
                case Op::Shr:
                    return lanewise(a, b, t, [&](int64_t x, int64_t y) {
                        const unsigned bits = ty_bytes(t) * 8u;
                        if (ty_signed(t)) return uint64_t(y) >= bits ? (x < 0 ? -1 : 0) : (x >> y);
                        const uint64_t ux = bits == 32 ? uint64_t(uint32_t(x)) : uint64_t(x);
                        return uint64_t(y) >= bits ? 0 : int64_t(ux >> y);
                    });
                case Op::And: return lanewise(a, b, t, [](int64_t x, int64_t y) { return x & y; });
                case Op::Or: return lanewise(a, b, t, [](int64_t x, int64_t y) { return x | y; });
                case Op::Xor: return lanewise(a, b, t, [](int64_t x, int64_t y) { return x ^ y; });
                case Op::Min: case Op::Max:
                    return lanewise(a, b, t, [&](int64_t x, int64_t y) {
                        const bool lt = ty_signed(t) ? x < y : (ty_bytes(t) == 4 ? uint32_t(x) < uint32_t(y) : uint64_t(x) < uint64_t(y));
                        return (op == Op::Min) == lt ? x : y;
                    });
                case Op::Div: case Op::Rem: {
                    for (int l = 0; l < lanes_; ++l) {
                        if (b.v[size_t(l)] == 0) return top();
                    }
                    return lanewise(a, b, t, [&](int64_t x, int64_t y) {
                        if (ty_signed(t)) return op == Op::Div ? x / y : x % y;
                        const uint64_t ux = uint64_t(x), uy = uint64_t(y);
                        return int64_t(op == Op::Div ? ux / uy : ux % uy);
                    });
                }
                default: return top();
            }
        }
        // at least one side is `U + offset`
        const bool au = lane_uniform(a), bu = lane_uniform(b);
        switch (op) {
            case Op::Add: case Op::Sub: {
                AV r;
                r.k = 2;
                for (int l = 0; l < 32; ++l) r.v[size_t(l)] = op == Op::Add ? add(a.v[size_t(l)], b.v[size_t(l)]) : sub(a.v[size_t(l)], b.v[size_t(l)]);
                return canon(r);
            }
            case Op::MulLo: case Op::MulWide: case Op::Shl: {
                const AV& k = b.k == 1 && bu ? b : a;
                const AV& x = b.k == 1 && bu ? a : b;
                if (op == Op::Shl && !(b.k == 1 && bu)) return au && bu ? uniform() : top();
                if (k.k == 1 && lane_uniform(k)) {
                    const int64_t c = op == Op::Shl ? (uint64_t(k.v[0]) >= 63 ? 0 : int64_t(1) << k.v[0]) : k.v[0];
                    AV r;
                    r.k = 2;
                    for (int l = 0; l < 32; ++l) r.v[size_t(l)] = mul(x.v[size_t(l)], c);
                    return canon(r);
                }
                return au && bu ? uniform() : top();
            }
            default: return au && bu ? uniform() : top();
        }
    }
    void step(const Inst& x, std::vector<AV>& s) const {
        const int d = inst_def(x);
        if (d < 0) return;
        AV r = top();
        auto v = [&](size_t k) { return value(x.o[k], s); };
        switch (x.op) {
            case Op::Mov: case Op::Cvta: r = ty_float(x.ty) ? top() : v(1); break;
            case Op::LdParam: r = uniform(); break;
            case Op::LdGlobal: case Op::LdShared: {
                const AV a = address(x.o[1], s);
                r = lane_uniform(a) ? uniform() : top();
                break;
            }
            case Op::Add: case Op::Sub: case Op::MulLo: case Op::MulWide: case Op::Shl: case Op::Shr: case Op::And: case Op::Or:
            case Op::Xor: case Op::Min: case Op::Max: case Op::Div: case Op::Rem:
                r = ty_float(x.ty) || x.ty == Ty::Pred ? (x.ty == Ty::Pred && lane_uniform(v(1)) && lane_uniform(v(2)) ? uniform() : top())
                                                        : arith(x.op, v(1), v(2), x.op == Op::MulWide ? (x.ty == Ty::S32 ? Ty::S64 : Ty::U64) : x.ty);
                break;
            case Op::MadLo: case Op::MadWide: {
                const Ty t = x.op == Op::MadWide ? (x.ty == Ty::S32 ? Ty::S64 : Ty::U64) : x.ty;
                r = arith(Op::Add, arith(Op::MulLo, v(1), v(2), t), v(3), t);
                break;
            }
            case Op::Cvt: {
                const AV a = v(1);
                if (ty_float(x.ty) || ty_float(x.ty2)) r = top();
                else if (a.k == 1) {
                    r = a;
                    for (auto& e : r.v) {
                        const int64_t src = wrap(e, x.ty2);
                        e = wrap(src, x.ty);
                    }
                    r = canon(r);
                } else {
                    r = a;
                }
                break;
            }
            case Op::Setp: {
                const AV a = v(1), b = v(2);
                if (!ty_float(x.ty2) && a.k == 1 && b.k == 1) {
                    r.k = 1;
                    for (int l = 0; l < 32; ++l) {
                        const int64_t p = wrap(a.v[size_t(l)], x.ty2), q = wrap(b.v[size_t(l)], x.ty2);
                        const bool sg = ty_signed(x.ty2);
                        const bool lt = sg ? p < q : uint64_t(p) < uint64_t(q), eq = p == q;
                        bool res = false;
                        switch (x.cmp) {
                            case Cmp::Eq: res = eq; break;
                            case Cmp::Ne: res = !eq; break;
                            case Cmp::Lt: case Cmp::Lo: res = lt; break;
                            case Cmp::Le: case Cmp::Ls: res = lt || eq; break;
                            case Cmp::Gt: case Cmp::Hi: res = !lt && !eq; break;
                            case Cmp::Ge: case Cmp::Hs: res = !lt; break;
                            default: break;
                        }
                        r.v[size_t(l)] = res ? 1 : 0;
                    }
                    r = canon(r);
                } else {
                    r = lane_uniform(a) && lane_uniform(b) ? uniform() : top();
                }
                break;
            }
            case Op::Selp: {
                const AV a = v(1), b = v(2), p = v(3);
                if (ty_float(x.ty)) r = top();
                else if (p.k == 1) {
                    if (a.k == 1 && b.k == 1) {
                        r.k = 1;
                        for (int l = 0; l < 32; ++l) r.v[size_t(l)] = p.v[size_t(l)] ? a.v[size_t(l)] : b.v[size_t(l)];
                        r = canon(r);
                    } else if (lane_uniform(p)) {
                        r = p.v[0] ? a : b;
                    } else {
                        r = top();
                    }
                } else if (lane_uniform(p)) {
                    r = join(a, b);
                } else {
                    r = top();
                }
                break;
            }
            case Op::Not: case Op::Neg: case Op::Abs: {
                const AV a = v(1);
                r = !ty_float(x.ty) && lane_uniform(a) ? uniform() : top();
                if (!ty_float(x.ty) && a.k == 1) {
                    r = a;
                    for (auto& e : r.v) e = wrap(x.op == Op::Not ? ~e : x.op == Op::Neg ? int64_t(0 - uint64_t(e)) : (e < 0 ? -e : e), x.ty);
                    r = canon(r);
                }
                break;
            }
            default: r = top(); break;
        }
        if (x.guard >= 0) {
            const AV& g = s[size_t(x.guard)];
            s[size_t(d)] = guarded(g.k == 0 ? top() : g, x.guard_neg, s[size_t(d)], r);
        } else {
            s[size_t(d)] = r;
        }
    }
    void solve() {
        const size_t R = P.reg_names.size();
        in_.assign(size_t(G.nblocks), std::vector<AV>(R));
        std::vector<std::vector<AV>> out(size_t(G.nblocks), std::vector<AV>(R));
        bool changed = true;
        int rounds = 0;
        while (changed && rounds++ < 256) {
            changed = false;
            for (int b = 0; b < G.nblocks; ++b) {
                if (!G.reachable[size_t(b)]) continue;
                std::vector<AV> s(R);
                for (int p : G.pred[size_t(b)]) {
                    if (!G.reachable[size_t(p)]) continue;
                    for (size_t r = 0; r < R; ++r) s[r] = join(s[r], out[size_t(p)][r]);
                }
                for (int r : merge_regs_[size_t(b)]) s[size_t(r)] = merged(s[size_t(r)]);
                in_[size_t(b)] = s;
                for (int i = G.range[size_t(b)].first; i <= G.range[size_t(b)].second; ++i) step(P.insts[size_t(i)], s);
                if (s != out[size_t(b)]) {
                    out[size_t(b)] = std::move(s);
                    changed = true;
                }
            }
        }
        if (changed) {  // no fixpoint (cannot happen on the finite lattice): give up on every address
            for (auto& st : in_) std::fill(st.begin(), st.end(), top());
        }
    }
    uint32_t conflict_way(const AV& a, unsigned bytes) const {
        if (a.k != 1 && a.k != 2) return uint32_t(lanes_);
        const int64_t r0 = ((a.v[0] % 4) + 4) % 4;
        std::vector<int64_t> words;
        for (int l = 0; l < lanes_; ++l) {
            const int64_t x = a.v[size_t(l)];
            if ((((x % 4) + 4) % 4) != r0) return uint32_t(lanes_);
            const int64_t w = (x - r0) / 4;  // exact: every lane has the same residue r0
            words.push_back(w);
            if (bytes == 8) words.push_back(w + 1);
        }
        std::sort(words.begin(), words.end());
        words.erase(std::unique(words.begin(), words.end()), words.end());
        std::array<uint32_t, 32> per_bank{};
        uint32_t way = 1;
        for (int64_t w : words) way = std::max(way, ++per_bank[size_t(((w % 32) + 32) % 32)]);
        return way;
    }
};

// =====================================================================================
// Conservative per-thread WCET (issue-latency model, every block counted, loops bounded by pattern)
// =====================================================================================
inline uint64_t ptx_inst_cost(const Inst& x) {
    switch (x.op) {
        case Op::LdGlobal: case Op::StGlobal: case Op::CpAsync: return 600;
        case Op::LdShared: case Op::StShared: return 40;
        case Op::LdParam: return 8;
        case Op::Bar: case Op::Membar: return 64;
        case Op::CpAsyncCommit: case Op::CpAsyncWait: return 16;
        case Op::ShflBfly: case Op::ShflDown: case Op::MmaSync: return 32;
        case Op::Div: case Op::Rem: return ty_float(x.ty) ? 80 : 160;
        case Op::Sqrt: case Op::Ex2: case Op::Lg2: return 80;
        default: return 4;
    }
}
inline uint64_t sat_add(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
inline uint64_t sat_mul(uint64_t a, uint64_t b) { return a != 0 && b > UINT64_MAX / a ? UINT64_MAX : a * b; }

struct WcetResult {
    bool bounded = true;
    uint64_t cycles = 0;
    std::string why;  // first unbounded loop
    uint32_t loops = 0;
    int irreducible_at = -1;  // a block on a cycle that is not a natural loop (-1: the CFG is reducible)
};

inline WcetResult ptx_wcet(const Program& P, const Cfg& G) {
    WcetResult W;
    const auto dom = dominators(G);
    auto dominates = [&](int a, int b) { return bs_get(dom[size_t(b)], a); };
    // natural loops (merged per header)
    std::map<int, std::vector<int>> latches;
    for (int b = 0; b < G.nblocks; ++b) {
        if (!G.reachable[size_t(b)]) continue;
        for (int s : G.succ[size_t(b)]) {
            if (s < G.nblocks && dominates(s, b)) latches[s].push_back(b);
        }
    }
    // Every cycle must be a natural loop: with the back edges (target dominates source) removed, the reachable CFG has
    // to be acyclic. A cycle that survives has two entries (irreducible control flow); no header dominates it, so it
    // has no trip bound at all and is rejected as unbounded.
    {
        std::vector<uint8_t> color(size_t(G.nblocks), 0);  // 0 new, 1 on the DFS stack, 2 done
        std::vector<std::pair<int, size_t>> st;
        for (int root = 0; root < G.nblocks && W.irreducible_at < 0; ++root) {
            if (!G.reachable[size_t(root)] || color[size_t(root)] != 0) continue;
            st.emplace_back(root, 0);
            color[size_t(root)] = 1;
            while (!st.empty() && W.irreducible_at < 0) {
                auto& [b, k] = st.back();
                if (k == G.succ[size_t(b)].size()) {
                    color[size_t(b)] = 2;
                    st.pop_back();
                    continue;
                }
                const int s = G.succ[size_t(b)][k++];
                if (s >= G.nblocks || !G.reachable[size_t(s)] || dominates(s, b)) continue;
                if (color[size_t(s)] == 1) {
                    W.irreducible_at = s;
                } else if (color[size_t(s)] == 0) {
                    color[size_t(s)] = 1;
                    st.emplace_back(s, 0);
                }
            }
        }
        if (W.irreducible_at >= 0) {
            W.bounded = false;
            W.cycles = UINT64_MAX;
            W.why = std::format("irreducible cycle through line {} (a loop with more than one entry has no trip bound)",
                                P.insts[size_t(G.range[size_t(W.irreducible_at)].first)].line);
            return W;
        }
    }
    std::vector<uint64_t> mult(size_t(G.nblocks), 1);
    for (const auto& kv : latches) {
        const int h = kv.first;
        const std::vector<int>& ls = kv.second;
        ++W.loops;
        std::vector<bool> in(size_t(G.nblocks), false);
        in[size_t(h)] = true;
        std::vector<int> st;
        for (int l : ls) {
            if (!in[size_t(l)]) {
                in[size_t(l)] = true;
                st.push_back(l);
            }
        }
        while (!st.empty()) {
            const int b = st.back();
            st.pop_back();
            for (int p : G.pred[size_t(b)]) {
                if (G.reachable[size_t(p)] && !in[size_t(p)]) {
                    in[size_t(p)] = true;
                    st.push_back(p);
                }
            }
        }
        // reaching definition of `reg` entering the loop: walk the single-predecessor chain above the header
        auto entry_const = [&](int reg) -> std::optional<int64_t> {
            int pre = -1;
            for (int p : G.pred[size_t(h)]) {
                if (!in[size_t(p)] && G.reachable[size_t(p)]) {
                    if (pre >= 0) return std::nullopt;
                    pre = p;
                }
            }
            for (int guard = 0; pre >= 0 && guard <= G.nblocks; ++guard) {
                for (int i = G.range[size_t(pre)].second; i >= G.range[size_t(pre)].first; --i) {
                    const Inst& x = P.insts[size_t(i)];
                    if (inst_def(x) != reg) continue;
                    if (x.op == Op::Mov && x.guard < 0 && x.o[1].k == Opnd::K::Imm && !x.o[1].fimm) return int64_t(x.o[1].imm);
                    return std::nullopt;
                }
                int up = -1;
                for (int p : G.pred[size_t(pre)]) {
                    if (!G.reachable[size_t(p)]) continue;
                    if (up >= 0) return std::nullopt;
                    up = p;
                }
                pre = up;
            }
            return std::nullopt;
        };
        std::optional<uint64_t> trips;
        for (int e = 0; e < G.nblocks && !trips; ++e) {
            if (!in[size_t(e)]) continue;
            const int last = G.range[size_t(e)].second;
            const Inst& br = P.insts[size_t(last)];
            if (br.op != Op::Bra || br.guard < 0 || br.target < 0) continue;
            const int tb = G.block_of[size_t(br.target)];
            const int fb = last + 1 < int(P.insts.size()) ? G.block_of[size_t(last) + 1] : -1;
            const bool t_out = !in[size_t(tb)], f_out = fb < 0 || !in[size_t(fb)];
            if (t_out == f_out) continue;
            if (!std::all_of(ls.begin(), ls.end(), [&](int l) { return dominates(e, l); })) continue;
            // exit when (guard value == exit_on)
            const bool exit_on = t_out ? !br.guard_neg : br.guard_neg;
            const Inst* cmp = nullptr;
            for (int i = last - 1; i >= G.range[size_t(e)].first; --i) {
                if (inst_def(P.insts[size_t(i)]) == br.guard) {
                    cmp = &P.insts[size_t(i)];
                    break;
                }
            }
            if (!cmp || cmp->op != Op::Setp || cmp->guard >= 0 || ty_float(cmp->ty2)) continue;
            // continue condition: iv C bound
            Cmp c = cmp->cmp;
            int ivr = -1;
            Opnd bound;
            int inc_at = -1;  // instruction index of the increment
            auto inc_of = [&](int reg) -> std::optional<int64_t> {  // the single in-loop definition: reg = reg + imm (> 0)
                std::optional<int64_t> step;
                int defs = 0;
                inc_at = -1;
                for (int b = 0; b < G.nblocks; ++b) {
                    if (!in[size_t(b)]) continue;
                    for (int i = G.range[size_t(b)].first; i <= G.range[size_t(b)].second; ++i) {
                        const Inst& x = P.insts[size_t(i)];
                        if (inst_def(x) != reg) continue;
                        ++defs;
                        const bool ok = x.op == Op::Add && x.guard < 0 && std::all_of(ls.begin(), ls.end(), [&](int l) { return dominates(b, l); }) &&
                                        ((x.o[1].k == Opnd::K::Reg && x.o[1].reg == reg && x.o[2].k == Opnd::K::Imm && !x.o[2].fimm) ||
                                         (x.o[2].k == Opnd::K::Reg && x.o[2].reg == reg && x.o[1].k == Opnd::K::Imm && !x.o[1].fimm));
                        if (!ok) return std::nullopt;
                        const int64_t s = int64_t(x.o[1].k == Opnd::K::Imm ? x.o[1].imm : x.o[2].imm);
                        if (s <= 0) return std::nullopt;
                        step = s;
                        inc_at = i;
                    }
                }
                return defs == 1 ? step : std::nullopt;
            };
            auto no_def_in_loop = [&](int reg) {
                for (int b = 0; b < G.nblocks; ++b) {
                    if (!in[size_t(b)]) continue;
                    for (int i = G.range[size_t(b)].first; i <= G.range[size_t(b)].second; ++i) {
                        if (inst_def(P.insts[size_t(i)]) == reg) return false;
                    }
                }
                return true;
            };
            std::optional<int64_t> stp;
            if (cmp->o[1].k == Opnd::K::Reg && (stp = inc_of(cmp->o[1].reg))) {
                ivr = cmp->o[1].reg;
                bound = cmp->o[2];
            } else if (cmp->o[2].k == Opnd::K::Reg && (stp = inc_of(cmp->o[2].reg))) {
                ivr = cmp->o[2].reg;
                bound = cmp->o[1];
                switch (c) {  // swap operands
                    case Cmp::Lt: c = Cmp::Gt; break;
                    case Cmp::Le: c = Cmp::Ge; break;
                    case Cmp::Gt: c = Cmp::Lt; break;
                    case Cmp::Ge: c = Cmp::Le; break;
                    case Cmp::Lo: c = Cmp::Hi; break;
                    case Cmp::Ls: c = Cmp::Hs; break;
                    case Cmp::Hi: c = Cmp::Lo; break;
                    case Cmp::Hs: c = Cmp::Ls; break;
                    default: break;
                }
            } else {
                continue;
            }
            if (!exit_on) {  // the loop continues while the comparison holds: keep c
            } else {         // the loop continues while it does NOT hold: negate
                switch (c) {
                    case Cmp::Lt: c = Cmp::Ge; break;
                    case Cmp::Le: c = Cmp::Gt; break;
                    case Cmp::Gt: c = Cmp::Le; break;
                    case Cmp::Ge: c = Cmp::Lt; break;
                    case Cmp::Lo: c = Cmp::Hs; break;
                    case Cmp::Ls: c = Cmp::Hi; break;
                    case Cmp::Hi: c = Cmp::Ls; break;
                    case Cmp::Hs: c = Cmp::Lo; break;
                    case Cmp::Eq: c = Cmp::Ne; break;
                    case Cmp::Ne: c = Cmp::Eq; break;
                    default: break;
                }
            }
            std::optional<int64_t> bnd;
            if (bound.k == Opnd::K::Imm && !bound.fimm) bnd = int64_t(bound.imm);
            else if (bound.k == Opnd::K::Reg && no_def_in_loop(bound.reg)) bnd = entry_const(bound.reg);
            const auto init = entry_const(ivr);
            if (!bnd || !init) continue;
            const Ty t = cmp->ty2;
            const bool sg = ty_signed(t);
            const unsigned bits = ty_bytes(t) * 8u;
            auto norm = [&](int64_t v) -> int64_t {
                if (bits == 32) return sg ? int64_t(int32_t(uint32_t(v))) : int64_t(uint32_t(v));
                return v;
            };
            // Both the increment and the exit test dominate every latch, so one of them dominates the other and the
            // order inside an iteration is fixed. When the increment runs first, the first comparison already sees
            // init + step (wrapped to the type width), not init: `r = 0; L: r += 1; setp.ne r, 0` runs 2^32 times.
            const int cmp_at = int(cmp - P.insts.data());
            const int inc_block = G.block_of[size_t(inc_at)];
            const bool inc_first = inc_block == e ? inc_at < cmp_at : dominates(inc_block, e);
            if (inc_block != e && !inc_first && !dominates(e, inc_block)) continue;  // no fixed order: no bound
            if (bits == 32 && (*stp < 0 || uint64_t(*stp) > UINT32_MAX)) continue;   // the 32-bit add wraps the step itself
            const int64_t B = norm(*bnd), S = *stp;
            const int64_t I = norm(inc_first ? int64_t(uint64_t(*init) + uint64_t(S)) : *init);
            const uint64_t tmax = bits == 32 ? (sg ? uint64_t(INT32_MAX) : uint64_t(UINT32_MAX)) : (sg ? uint64_t(INT64_MAX) : UINT64_MAX);
            auto less = [&](int64_t a, int64_t b) { return sg ? a < b : uint64_t(a) < uint64_t(b); };
            auto span = [&](int64_t lo, int64_t hi) { return uint64_t(hi) - uint64_t(lo); };  // hi >= lo
            std::optional<uint64_t> n;
            const bool lt = c == Cmp::Lt || c == Cmp::Lo, le = c == Cmp::Le || c == Cmp::Ls;
            if (lt || le) {
                // the increment must not wrap past the type maximum before the test fails
                const uint64_t ub = sg ? (B < 0 ? 0 : uint64_t(B)) : uint64_t(B);
                if (uint64_t(S) > tmax || ub > tmax - uint64_t(S) + (lt ? 1 : 0)) continue;
                if (lt) n = less(I, B) ? (span(I, B) + uint64_t(S) - 1) / uint64_t(S) : 0;
                else n = !less(B, I) ? span(I, B) / uint64_t(S) + 1 : 0;
            } else if (c == Cmp::Ne) {
                if (!less(B, I) && span(I, B) % uint64_t(S) == 0) n = span(I, B) / uint64_t(S);
            }
            if (n) trips = n;
        }
        if (!trips) {
            W.bounded = false;
            if (W.why.empty()) W.why = std::format("loop at line {} has no recognisable constant trip bound", P.insts[size_t(G.range[size_t(h)].first)].line);
            continue;
        }
        for (int b = 0; b < G.nblocks; ++b) {
            if (in[size_t(b)]) mult[size_t(b)] = sat_mul(mult[size_t(b)], sat_add(*trips, 1));
        }
    }
    if (!W.bounded) {
        W.cycles = UINT64_MAX;
        return W;
    }
    for (int b = 0; b < G.nblocks; ++b) {
        if (!G.reachable[size_t(b)]) continue;
        uint64_t c = 0;
        for (int i = G.range[size_t(b)].first; i <= G.range[size_t(b)].second; ++i) c = sat_add(c, ptx_inst_cost(P.insts[size_t(i)]));
        W.cycles = sat_add(W.cycles, sat_mul(c, mult[size_t(b)]));
    }
    return W;
}

inline std::string where_line(uint32_t line) { return std::format("line {}", line); }

// =====================================================================================
// verify_ptx_kernel (implementation lives in ptx_detail so its names never meet jot::Ty / jot::Op)
// =====================================================================================
inline PtxCertificate verify_impl(std::string_view ptx, const PtxPolicy& pol) {
    PtxCertificate C;
    C.sha256_ptx = sha256(ptx);
    C.ir_root = pol.ir_root;
    C.params_digest = pol.params_digest;
    C.disjoint_digest = compute_ptx_disjoint_digest(pol.disjoint);
    C.wcet_budget_cycles = pol.max_wcet_cycles;
    C.require_bank_conflict_free = pol.require_bank_conflict_free;
    auto finish = [&]() {
        C.verified = C.diagnostics.empty();
        C.cert_digest = compute_ptx_cert_digest(C);
        C.disjoint_mac = compute_ptx_disjoint_mac(C.cert_digest, C.disjoint_digest);
        return C;
    };
    Program P = parse_program(ptx);
    C.ptx_version = P.version;
    C.target_sm = P.target;
    C.entry = P.entry;
    C.unit = P.entry.starts_with("jot_") ? P.entry.substr(4) : std::string{};
    C.param_count = uint32_t(P.params.size());
    C.inst_count = P.insts.size();
    C.reg_count = uint32_t(P.reg_names.size());
    C.shared_bytes = P.shared_bytes;
    for (const SharedDecl& s : P.shared) C.shared.push_back({s.name, ty_name(s.ty), s.count, s.offset, s.bytes});
    C.diagnostics = P.diags;
    if (!P.structural_ok || !C.diagnostics.empty()) return finish();
    std::vector<Diagnostic>& D = C.diagnostics;

    // ---- entry / signature / launch bounds -------------------------------------------------------
    if (!P.entry.starts_with("jot_") || P.entry.size() <= 4) {
        D.push_back({"gpu.bad_entry", "entry", std::format("entry '{}' is not jot_<unit>", P.entry)});
    } else if (!pol.unit.empty() && P.entry != "jot_" + pol.unit) {
        D.push_back({"gpu.bad_entry", "entry", std::format("entry '{}' does not name unit '{}' (expected jot_{})", P.entry, pol.unit, pol.unit)});
    }
    if (!pol.param_types.empty()) {
        if (pol.param_types.size() != P.params.size()) {
            D.push_back({"gpu.bad_entry", "entry", std::format("{} .param declarations, the @axiom signature has {}", P.params.size(), pol.param_types.size())});
        } else {
            for (size_t k = 0; k < P.params.size(); ++k) {
                const std::string got = std::string(".") + ty_name(P.params[k].ty);
                if (got != pol.param_types[k]) {
                    D.push_back({"gpu.bad_entry", std::format("param {}", k),
                                 std::format(".param {} '{}' does not match the @axiom type {}", got, P.params[k].name, pol.param_types[k])});
                }
            }
        }
    }
    if (!P.have_maxntid) {
        D.push_back({"gpu.bad_maxntid", "entry", ".maxntid bx, by, bz is required (static CTA shape)"});
    } else {
        const uint64_t threads = uint64_t(P.maxntid[0]) * P.maxntid[1] * P.maxntid[2];
        if (threads < 1 || threads > kPtxMaxThreadsPerBlock) {
            D.push_back({"gpu.bad_maxntid", "entry", std::format(".maxntid {}x{}x{} = {} threads (1 .. 1024)", P.maxntid[0], P.maxntid[1], P.maxntid[2], threads)});
        }
        if (pol.expected_block[0] && pol.expected_block[1] && pol.expected_block[2] && P.maxntid != pol.expected_block) {
            D.push_back({"gpu.bad_maxntid", "entry",
                         std::format(".maxntid {}, {}, {} differs from gpu.block({}, {}, {})", P.maxntid[0], P.maxntid[1], P.maxntid[2],
                                     pol.expected_block[0], pol.expected_block[1], pol.expected_block[2])});
        }
    }
    C.block_dim = P.maxntid;
    // ---- resource limits ---------------------------------------------------------------------------
    if (P.shared_bytes > pol.max_shared_bytes) {
        D.push_back({"gpu.hazard_shared_limit", "entry", std::format("{} B of .shared exceeds the {} B budget", P.shared_bytes, pol.max_shared_bytes)});
    }
    if (P.reg_names.size() > pol.max_regs) {
        D.push_back({"gpu.hazard_reg_limit", "entry", std::format("{} declared virtual registers exceed max_regs = {}", P.reg_names.size(), pol.max_regs)});
    }
    if (!pol.allow_approx) {
        for (const Inst& x : P.insts) {
            if (x.rnd == Rnd::Approx) {
                D.push_back({"gpu.approx_requires_bounded_reassoc", where_line(x.line),
                             std::format("'{}' is an approximate SFU instruction: only a fp.mode(bounded_reassoc) unit may use it", x.text)});
                break;
            }
        }
    }
    for (const Inst& x : P.insts) {
        C.barrier_count += x.op == Op::Bar ? 1u : 0u;
        C.shfl_count += (x.op == Op::ShflBfly || x.op == Op::ShflDown) ? 1u : 0u;
        C.shared_access_count += (x.op == Op::LdShared || x.op == Op::StShared) ? 1u : 0u;
        C.branch_count += (x.op == Op::Bra && x.guard >= 0) ? 1u : 0u;
        if (x.op == Op::LdParam && x.ty != P.params[size_t(P.syms[size_t(x.o[1].sym)].index)].ty) {
            D.push_back({"gpu.bad_entry", where_line(x.line), std::format("'{}' reads .param '{}' with a different type", x.text, P.syms[size_t(x.o[1].sym)].name)});
        }
        // a direct [array + disp] access is static: it must lie inside its own .shared array, naturally aligned
        if (x.op == Op::LdShared || x.op == Op::StShared) {
            const Opnd& m = x.o[x.op == Op::LdShared ? 1 : 0];
            if (m.reg < 0 && m.sym >= 0 && P.syms[size_t(m.sym)].k == Sym::K::Shared) {
                const SharedDecl& sd = P.shared[size_t(P.syms[size_t(m.sym)].index)];
                const uint64_t bytes = ty_bytes(x.ty);
                if (m.off < 0 || uint64_t(m.off) > sd.bytes || bytes > sd.bytes - uint64_t(m.off)) {
                    D.push_back({"gpu.hazard_shared_oob", where_line(x.line),
                                 std::format("'{}' accesses [{}{:+}] ({} B), outside {}[0, {})", x.text, sd.name, m.off, bytes, sd.name, sd.bytes)});
                } else if ((sd.offset + uint64_t(m.off)) % bytes != 0) {
                    D.push_back({"gpu.hazard_shared_oob", where_line(x.line),
                                 std::format("'{}' accesses [{}{:+}] misaligned for a {}-byte access", x.text, sd.name, m.off, bytes)});
                }
            }
        }
    }
    if (!D.empty()) return finish();

    // ---- control flow: every reachable block must reach ret --------------------------------------
    const Cfg G = build_cfg(P);
    {
        std::vector<bool> to_exit(size_t(G.nblocks) + 1, false);
        to_exit[size_t(G.nblocks)] = true;
        bool grow = true;
        while (grow) {
            grow = false;
            for (int b = 0; b < G.nblocks; ++b) {
                if (to_exit[size_t(b)]) continue;
                for (int s : G.succ[size_t(b)]) {
                    if (to_exit[size_t(s)]) {
                        to_exit[size_t(b)] = true;
                        grow = true;
                        break;
                    }
                }
            }
        }
        for (int b = 0; b < G.nblocks; ++b) {
            if (G.reachable[size_t(b)] && !to_exit[size_t(b)]) {
                D.push_back({"gpu.hazard_unbounded_loop", where_line(P.insts[size_t(G.range[size_t(b)].first)].line),
                             "a reachable block can never reach ret (infinite loop)"});
                return finish();
            }
        }
    }
    // ---- barrier uniformity ------------------------------------------------------------------------
    const auto pd = post_dominators(G);
    const auto ipd = immediate_post_dominators(G, pd);
    const auto cd = control_dependence(G, ipd);
    const UniformityResult U = uniformity(P, G, cd);
    C.varying_branch_count = U.varying_branches;
    bool divergent = false;
    for (int b = 0; b < G.nblocks; ++b) {
        if (!G.reachable[size_t(b)]) continue;
        std::vector<uint8_t> s = U.in_state[size_t(b)];
        std::vector<int> uses;
        for (int i = G.range[size_t(b)].first; i <= G.range[size_t(b)].second; ++i) {
            const Inst& x = P.insts[size_t(i)];
            if (x.op == Op::Bar || x.op == Op::MmaSync) {
                const bool gv = x.guard >= 0 && s[size_t(x.guard)] != 0;
                if (U.block_varying[size_t(b)] || gv) {
                    divergent = true;
                    const char* what = x.op == Op::MmaSync ? "mma.sync" : "bar.sync";
                    D.push_back({"gpu.hazard_barrier_divergence", where_line(x.line),
                                 gv ? std::format("{} under a thread_varying guard predicate", what)
                                    : std::format("{} inside the control-dependent region of a thread_varying branch (some threads may never arrive)", what)});
                }
                if (x.op == Op::MmaSync) {
                    for (size_t mk = 0; mk < 4; ++mk) {
                        if (x.mma_regs[mk] >= 0) s[size_t(x.mma_regs[mk])] = 1;
                    }
                }
            }
            // advance the taint state exactly as the analysis did
            const int d = inst_def(x);
            if (d < 0) continue;
            bool v = U.block_varying[size_t(b)] || (x.guard >= 0 && s[size_t(x.guard)] != 0) || x.op == Op::ShflBfly || x.op == Op::ShflDown;
            inst_uses(x, uses);
            for (int r : uses) v = v || s[size_t(r)] != 0;
            for (size_t k = 1; k < x.n; ++k) {
                if (x.o[k].k == Opnd::K::Special && special_varying(x.o[k].sp)) v = true;
            }
            if (x.guard >= 0) v = v || s[size_t(d)] != 0;
            s[size_t(d)] = v ? 1 : 0;
        }
    }
    C.barrier_uniform = !divergent;
    // ---- 32-bank conflict analysis -----------------------------------------------------------------
    {
        std::vector<uint64_t> off(P.syms.size(), UINT64_MAX);
        for (size_t k = 0; k < P.syms.size(); ++k) {
            if (P.syms[k].k == Sym::K::Shared) off[k] = P.shared[size_t(P.syms[k].index)].offset;
        }
        BankAnalyzer B(P, G, P.maxntid, std::move(off), U, ipd);
        std::vector<std::pair<int, uint32_t>> per;
        C.worst_bank_conflict_way = B.run(per);
        C.bank_conflict_free = C.worst_bank_conflict_way <= 1;
        if (pol.require_bank_conflict_free) {
            for (const auto& [i, way] : per) {
                if (way > 1) {
                    D.push_back({"gpu.hazard_bank_conflict", where_line(P.insts[size_t(i)].line),
                                 std::format("'{}' is a {}-way shared-memory bank conflict (proof.bank_conflict_free requires 1-way)", P.insts[size_t(i)].text, way)});
                }
            }
        }
    }
    // ---- WCET ----------------------------------------------------------------------------------------
    {
        const WcetResult W = ptx_wcet(P, G);
        C.wcet_bounded = W.bounded;
        C.wcet_upper_cycles = W.cycles;
        if (W.irreducible_at >= 0) {  // never a natural loop: rejected with or without a WCET budget
            D.push_back({"gpu.hazard_unbounded_loop", where_line(P.insts[size_t(G.range[size_t(W.irreducible_at)].first)].line), W.why});
        }
        if (pol.max_wcet_cycles > 0) {
            if (!W.bounded) {
                if (W.irreducible_at < 0) D.push_back({"gpu.hazard_unbounded_loop", "wcet", W.why});
                D.push_back({"gpu.hazard_wcet_exceeded", "wcet", std::format("no finite cycle bound for proof.wcet_cycles({}): {}", pol.max_wcet_cycles, W.why)});
            } else if (W.cycles > pol.max_wcet_cycles) {
                D.push_back({"gpu.hazard_wcet_exceeded", "wcet",
                             std::format("conservative per-thread bound {} cycles exceeds proof.wcet_cycles({})", W.cycles, pol.max_wcet_cycles)});
            }
        }
    }
    return finish();
}

}  // namespace ptx_detail

inline PtxCertificate verify_ptx_kernel(std::string_view ptx, const PtxPolicy& pol = {}) { return ptx_detail::verify_impl(ptx, pol); }

// =====================================================================================
// Policy of a unit (independent reading of the @axiom / @topology / @silicon contract)
// =====================================================================================
inline std::expected<PtxPolicy, std::string> ptx_policy_for_unit(const UnitIR& ir) {
    using namespace tcb_detail;
    PtxPolicy pol;
    const Directive* u = ir.find("unit");
    if (!u || u->header.empty()) return std::unexpected(std::string("missing @unit"));
    pol.unit = std::string(trim(u->header));
    const Directive* ax = ir.find("axiom");
    if (!ax) return std::unexpected(std::string("missing @axiom"));
    const std::string_view h = ax->header;
    const size_t arrow = h.rfind("->");
    const auto call = parse_call(h.substr(0, arrow == std::string_view::npos ? h.size() : arrow), true);
    if (!call) return std::unexpected(std::string("malformed @axiom signature"));
    std::vector<PtxParamContract> contract;
    for (const std::string& a : call->args) {
        const size_t colon = a.find(':');
        if (colon == std::string::npos) return std::unexpected(std::format("malformed @axiom parameter '{}'", a));
        const std::string_view t = trim(std::string_view(a).substr(colon + 1));
        PtxParamContract pc;
        pc.name = std::string(trim(std::string_view(a).substr(0, colon)));
        std::string pt;
        if (t.starts_with("region<") || t.starts_with("region_mut<")) {
            pt = ".u64";
            const size_t lt = t.find('<'), comma = t.find(',');
            if (comma == std::string_view::npos || !t.ends_with(">")) return std::unexpected(std::format("malformed region type '{}'", t));
            pc.kind = t.starts_with("region_mut<") ? "region_mut" : "region";
            pc.elem = std::string(trim(t.substr(lt + 1, comma - lt - 1)));
            pc.count = std::string(trim(t.substr(comma + 1, t.size() - comma - 2)));
        } else if (t == "u64") {
            pt = ".u64";
            pc.kind = "u64";
            if (const auto b = axiom_size_bound(ir, pc.name)) pc.max_value = *b;
        } else if (t == "i64") {
            pt = ".s64";
            pc.kind = "i64";
        } else if (t == "u32") {
            pt = ".u32";
            pc.kind = "u32";
        } else if (t == "i32") {
            pt = ".s32";
            pc.kind = "i32";
        } else if (t == "f32") {
            pt = ".f32";
            pc.kind = "f32";
        } else if (t == "f64") {
            pt = ".f64";
            pc.kind = "f64";
        } else {
            return std::unexpected(std::format("@axiom parameter type '{}' has no PTX .param form", t));
        }
        pol.param_types.push_back(std::move(pt));
        contract.push_back(std::move(pc));
    }
    // Phase 4.7.5B: region.disjoint / region.disjoint_all of the @axiom, as the x86-64 TCB reads them (every name a distinct
    // region parameter; disjoint_all expands to all n * (n - 1) / 2 pairs), cryptographically bound into params_digest.
    {
        auto is_region = [&](std::string_view n) {
            return std::any_of(contract.begin(), contract.end(), [&](const PtxParamContract& p) { return p.name == n && (p.kind == "region" || p.kind == "region_mut"); });
        };
        std::set<std::pair<std::string, std::string>> pairs;
        for (const Stmt& st : ax->body) {
            const std::string_view s = trim(st.head);
            if (!s.starts_with("req ")) continue;
            const auto c = parse_call(trim(s.substr(4)));
            if (!c || (c->name != "region.disjoint" && c->name != "region.disjoint_all")) continue;
            std::vector<std::string> names;
            for (const std::string& a : c->args) names.emplace_back(trim(a));
            const std::set<std::string> distinct(names.begin(), names.end());
            const bool all = c->name == "region.disjoint_all";
            if ((all ? names.size() < 2 : names.size() != 2) || distinct.size() != names.size() ||
                !std::all_of(names.begin(), names.end(), [&](const std::string& n) { return is_region(n); })) {
                return std::unexpected(std::format("'{}' needs {} distinct region parameters", s, all ? "two or more" : "two"));
            }
            for (auto a = distinct.begin(); a != distinct.end(); ++a) {
                for (auto b = std::next(a); b != distinct.end(); ++b) pairs.emplace(*a, *b);
            }
        }
        pol.disjoint.assign(pairs.begin(), pairs.end());
    }
    pol.params_digest = compute_ptx_params_digest(contract);
    // Phase 4.2.5: an approximate SFU instruction (ex2.approx) is admitted only in a unit that opts out of strict IEEE-754
    // semantics with fp.mode(bounded_reassoc, ...); a strict_ieee / ftz_daz unit must keep the exact IEEE sequences.
    pol.allow_approx = false;
    for (const Stmt& st : ax->body) {
        const std::string_view s = trim(st.head);
        if (const auto fm = parse_call(s); fm && fm->name == "fp.mode" && !fm->args.empty() && trim(fm->args[0]) == "bounded_reassoc") {
            pol.allow_approx = true;
        }
        if (s == "req proof.bank_conflict_free()") pol.require_bank_conflict_free = true;
        if (s == "req proof.barrier_uniform()") pol.require_barrier_uniform = true;
        if (s.starts_with("req proof.wcet_cycles(") && s.back() == ')') {
            const auto v = parse_uint(s.substr(22, s.size() - 23));
            if (!v || *v == 0) return std::unexpected(std::format("bad proof.wcet_cycles in '{}'", s));
            pol.max_wcet_cycles = *v;
        }
    }
    if (const Directive* topo = ir.find("topology")) {
        for (const Stmt& st : topo->body) {
            const auto c = parse_call(st.head);
            if (c && c->name == "gpu.block" && c->args.size() == 3) {
                for (size_t k = 0; k < 3; ++k) {
                    const auto v = parse_uint(c->args[k]);
                    if (!v || *v == 0 || *v > kPtxMaxThreadsPerBlock) return std::unexpected(std::format("bad gpu.block dimension '{}'", c->args[k]));
                    pol.expected_block[k] = uint32_t(*v);
                }
            }
        }
    }
    for (const Directive& d : ir.directives) {
        if (d.name != "silicon" || !d.target.starts_with("nvidia.ptx_")) continue;
        for (const Stmt& st : d.body) {
            const auto c = parse_call(st.head);
            if (c && c->name == "gpu.max_regs" && c->args.size() == 1) {
                const auto v = parse_uint(c->args[0]);
                if (!v || *v == 0 || *v > 65536) return std::unexpected(std::format("bad gpu.max_regs '{}'", c->args[0]));
                pol.max_regs = uint32_t(*v);
            }
        }
    }
    pol.ir_root = merkle_root(ir);
    return pol;
}

// Verifies PTX against the contract of `ir` (entry name, .param signature, gpu.block, bank / WCET requirements, ir_root).
inline PtxCertificate verify_ptx_kernel(const UnitIR& ir, std::string_view ptx) {
    auto pol = ptx_policy_for_unit(ir);
    if (!pol) {
        PtxCertificate c;
        c.sha256_ptx = sha256(ptx);
        c.diagnostics.push_back({"gpu.bad_contract", "@axiom", pol.error()});
        c.cert_digest = compute_ptx_cert_digest(c);
        return c;
    }
    return verify_ptx_kernel(ptx, *pol);
}

// =====================================================================================
// emulate_ptx_grid -- deterministic architectural CTA / warp emulator
// =====================================================================================
struct PtxEmuArg {
    enum class Kind : uint8_t { U32, S32, U64, S64, F32, F64, Region } kind = Kind::U64;
    uint64_t bits = 0;
    void* data = nullptr;
    size_t bytes = 0;
    bool writable = false;

    static PtxEmuArg u32(uint32_t v) { return make(Kind::U32, v); }
    static PtxEmuArg s32(int32_t v) { return make(Kind::S32, uint32_t(v)); }
    static PtxEmuArg u64(uint64_t v) { return make(Kind::U64, v); }
    static PtxEmuArg s64(int64_t v) { return make(Kind::S64, uint64_t(v)); }
    static PtxEmuArg f32(float v) { return make(Kind::F32, std::bit_cast<uint32_t>(v)); }
    static PtxEmuArg f64(double v) { return make(Kind::F64, std::bit_cast<uint64_t>(v)); }
    // A global memory region: writable iff T is not const (a store to a read-only region is a trap).
    template <class T>
    static PtxEmuArg region(std::span<T> s) {
        PtxEmuArg a;
        a.kind = Kind::Region;
        a.data = const_cast<void*>(static_cast<const void*>(s.data()));
        a.bytes = s.size_bytes();
        a.writable = !std::is_const_v<T>;
        return a;
    }
    template <class T>
    static PtxEmuArg region(std::vector<T>& v) { return region(std::span<T>(v)); }
    template <class T>
    static PtxEmuArg region(const std::vector<T>& v) { return region(std::span<const T>(v)); }

private:
    static PtxEmuArg make(Kind k, uint64_t b) {
        PtxEmuArg a;
        a.kind = k;
        a.bits = b;
        return a;
    }
};

struct PtxLaunchDims {
    std::array<uint32_t, 3> grid_dim{1, 1, 1};   // CTAs (a zero dimension is an empty launch)
    std::array<uint32_t, 3> block_dim{1, 1, 1};  // threads per CTA (<= .maxntid, product <= 1024)
    uint64_t max_steps_per_thread = uint64_t(1) << 24;
};

struct PtxEmuResult {
    bool ok = false;
    std::string code = "emu.ok";  // emu.parse / emu.unverified / emu.bad_launch / emu.bad_args / emu.global_oob / emu.readonly_write
                                  // emu.misaligned / emu.shared_oob / emu.barrier_divergence / emu.shfl_divergence / emu.watchdog / emu.div_zero
    std::string message;
    uint64_t steps = 0;         // instructions executed (all threads)
    uint64_t barriers = 0;      // bar.sync releases (per CTA)
    uint64_t shuffles = 0;      // warp-wide shuffles executed
    uint64_t ctas = 0;
    uint64_t global_loads = 0, global_stores = 0, shared_loads = 0, shared_stores = 0;
};

namespace ptx_detail {

class Emulator {
public:
    Emulator(const Program& prog, const PtxLaunchDims& launch, std::span<const PtxEmuArg> args) : P(prog), L(launch), args_(args) {}

    PtxEmuResult run() {
        if (!setup()) return R;
        const uint64_t ncta = uint64_t(L.grid_dim[0]) * L.grid_dim[1] * L.grid_dim[2];
        for (uint64_t c = 0; c < ncta && ok(); ++c) {
            cta_[0] = uint32_t(c % L.grid_dim[0]);
            cta_[1] = uint32_t((c / L.grid_dim[0]) % L.grid_dim[1]);
            cta_[2] = uint32_t(c / (uint64_t(L.grid_dim[0]) * L.grid_dim[1]));
            run_cta();
            ++R.ctas;
        }
        if (ok()) R.ok = true;
        return R;
    }

private:
    struct Region {
        uint64_t base = 0, bytes = 0;
        uint8_t* data = nullptr;
        bool writable = false;
    };
    struct Thread {
        int pc = 0;
        uint8_t st = 0;  // 0 running, 1 at shfl, 2 at bar, 3 done
        uint64_t steps = 0;
        std::array<uint32_t, 3> tid{};
        uint32_t lane = 0;
    };
    const Program& P;
    const PtxLaunchDims& L;
    std::span<const PtxEmuArg> args_;
    PtxEmuResult R;
    std::vector<Region> regions_;
    std::vector<uint64_t> param_bits_;
    std::vector<uint64_t> shared_base_;  // emulator layout: 128-aligned slots with 128-byte red zones
    std::vector<uint64_t> sym_shared_;   // symbol -> emulator shared address (UINT64_MAX: not shared)
    std::vector<uint8_t> shared_;
    std::vector<int> shared_owner_;      // per byte: shared array index, -1 red zone
    std::vector<Thread> th_;
    std::vector<uint64_t> regs_;         // thread-major
    size_t nreg_ = 0;
    std::array<uint32_t, 3> cta_{};

    bool ok() const { return R.code == "emu.ok"; }
    void trap(std::string code, std::string msg) {
        if (!ok()) return;
        R.code = std::move(code);
        R.message = std::move(msg);
        R.ok = false;
    }

    bool setup() {
        const uint64_t threads = uint64_t(L.block_dim[0]) * L.block_dim[1] * L.block_dim[2];
        // A grid with a zero dimension is an empty launch (N = 0 edge cases): it validates the arguments and runs no CTA.
        if (threads == 0 || threads > kPtxMaxThreadsPerBlock || L.grid_dim[0] > 0x7FFFFFFFu || L.grid_dim[1] > 65535u || L.grid_dim[2] > 65535u) {
            trap("emu.bad_launch", std::format("block {}x{}x{} / grid {}x{}x{} is not a valid launch", L.block_dim[0], L.block_dim[1], L.block_dim[2], L.grid_dim[0], L.grid_dim[1], L.grid_dim[2]));
            return false;
        }
        if (P.have_maxntid) {
            for (int k = 0; k < 3; ++k) {
                if (L.block_dim[size_t(k)] > P.maxntid[size_t(k)]) {
                    trap("emu.bad_launch", std::format("block dimension {} = {} exceeds .maxntid {}", k, L.block_dim[size_t(k)], P.maxntid[size_t(k)]));
                    return false;
                }
            }
        }
        if (args_.size() != P.params.size()) {
            trap("emu.bad_args", std::format("{} arguments for {} .param declarations", args_.size(), P.params.size()));
            return false;
        }
        uint64_t next_base = 0x0000100000000000ull;
        for (size_t k = 0; k < args_.size(); ++k) {
            const PtxEmuArg& a = args_[k];
            const Ty t = P.params[k].ty;
            bool match = false;
            switch (a.kind) {
                case PtxEmuArg::Kind::Region: match = t == Ty::U64; break;
                case PtxEmuArg::Kind::U64: case PtxEmuArg::Kind::S64: match = t == Ty::U64 || t == Ty::S64; break;
                case PtxEmuArg::Kind::U32: case PtxEmuArg::Kind::S32: match = t == Ty::U32 || t == Ty::S32; break;
                case PtxEmuArg::Kind::F32: match = t == Ty::F32; break;
                case PtxEmuArg::Kind::F64: match = t == Ty::F64; break;
            }
            if (!match) {
                trap("emu.bad_args", std::format("argument {} does not match .param .{} {}", k, ty_name(t), P.params[k].name));
                return false;
            }
            if (a.kind == PtxEmuArg::Kind::Region) {
                Region g;
                g.base = next_base;
                g.bytes = a.bytes;
                g.data = static_cast<uint8_t*>(a.data);
                g.writable = a.writable;
                regions_.push_back(g);
                param_bits_.push_back(g.base);
                next_base += 0x0000010000000000ull;  // 1 TiB apart: a stray address never lands in another region
            } else {
                param_bits_.push_back(a.bits);
            }
        }
        // shared layout
        uint64_t at = 128;
        sym_shared_.assign(P.syms.size(), UINT64_MAX);
        for (const SharedDecl& s : P.shared) {
            shared_base_.push_back(at);
            at += (s.bytes + 127) / 128 * 128 + 128;
        }
        shared_.assign(at, 0);
        shared_owner_.assign(at, -1);
        for (size_t k = 0; k < P.shared.size(); ++k) {
            for (uint64_t b = 0; b < P.shared[k].bytes; ++b) shared_owner_[shared_base_[k] + b] = int(k);
        }
        for (size_t k = 0; k < P.syms.size(); ++k) {
            if (P.syms[k].k == Sym::K::Shared) sym_shared_[k] = shared_base_[size_t(P.syms[k].index)];
        }
        nreg_ = P.reg_names.size();
        th_.assign(threads, Thread{});
        regs_.assign(threads * nreg_, 0);
        for (uint64_t t = 0; t < threads; ++t) {
            th_[t].tid = {uint32_t(t % L.block_dim[0]), uint32_t((t / L.block_dim[0]) % L.block_dim[1]), uint32_t(t / (uint64_t(L.block_dim[0]) * L.block_dim[1]))};
            th_[t].lane = uint32_t(t % 32);
        }
        return true;
    }

    static uint64_t norm(uint64_t v, Ty t) {
        switch (t) {
            case Ty::Pred: return v & 1;
            case Ty::B16: case Ty::F16: case Ty::BF16: return v & 0xFFFFull;
            case Ty::B32: case Ty::U32: case Ty::S32: case Ty::F32: return v & 0xFFFFFFFFull;
            default: return v;
        }
    }
    uint64_t special(const Thread& t, Sp s) const {
        switch (s) {
            case Sp::TidX: return t.tid[0];
            case Sp::TidY: return t.tid[1];
            case Sp::TidZ: return t.tid[2];
            case Sp::NtidX: return L.block_dim[0];
            case Sp::NtidY: return L.block_dim[1];
            case Sp::NtidZ: return L.block_dim[2];
            case Sp::CtaidX: return cta_[0];
            case Sp::CtaidY: return cta_[1];
            case Sp::CtaidZ: return cta_[2];
            case Sp::NctaidX: return L.grid_dim[0];
            case Sp::NctaidY: return L.grid_dim[1];
            case Sp::NctaidZ: return L.grid_dim[2];
            case Sp::LaneId: return t.lane;
        }
        return 0;
    }
    // Operand value as raw bits of type t.
    uint64_t rd(const Opnd& o, size_t ti, Ty t) const {
        switch (o.k) {
            case Opnd::K::Reg: return regs_[ti * nreg_ + size_t(o.reg)];
            case Opnd::K::Special: return norm(special(th_[ti], o.sp), t);
            case Opnd::K::Sym: return sym_shared_[size_t(o.sym)];
            case Opnd::K::Imm:
                if (o.fimm == 4) {
                    if (t == Ty::F64) return std::bit_cast<uint64_t>(double(std::bit_cast<float>(uint32_t(o.imm))));
                    return o.imm & 0xFFFFFFFFull;
                }
                if (o.fimm == 8) {
                    if (t == Ty::F32) return std::bit_cast<uint32_t>(float(std::bit_cast<double>(o.imm)));
                    return o.imm;
                }
                return norm(o.imm, t);
            default: return 0;
        }
    }
    void wr(size_t ti, int reg, uint64_t v, Ty t) { regs_[ti * nreg_ + size_t(reg)] = norm(v, t == Ty::None ? P.reg_ty[size_t(reg)] : t); }

    static float f(uint64_t b) { return std::bit_cast<float>(uint32_t(b)); }
    static double d(uint64_t b) { return std::bit_cast<double>(b); }
    static uint64_t bf(float x) { return std::bit_cast<uint32_t>(x); }
    static uint64_t bd(double x) { return std::bit_cast<uint64_t>(x); }
    static int64_t sx(uint64_t v, Ty t) { return ty_bytes(t) == 4 ? int64_t(int32_t(uint32_t(v))) : int64_t(v); }

    template <class F>
    static F fmin_ptx(F a, F b, bool is_min) {
        if (std::isnan(a)) return b;
        if (std::isnan(b)) return a;
        if (a == b) {  // -0.0 < +0.0
            const bool na = std::signbit(a);
            return is_min ? (na ? a : b) : (na ? b : a);
        }
        return is_min ? (a < b ? a : b) : (a > b ? a : b);
    }

    uint8_t* gaddr(uint64_t a, unsigned bytes, bool write, const Inst& x) {
        if (bytes == 0 || a % bytes != 0) {
            trap("emu.misaligned", std::format("line {}: '{}' address 0x{:x} is not {}-byte aligned", x.line, x.text, a, bytes));
            return nullptr;
        }
        for (const Region& g : regions_) {
            if (a >= g.base && a - g.base < g.bytes && g.bytes - (a - g.base) >= bytes) {
                if (write && !g.writable) {
                    trap("emu.readonly_write", std::format("line {}: '{}' writes read-only region at 0x{:x}", x.line, x.text, a));
                    return nullptr;
                }
                return g.data + (a - g.base);
            }
        }
        trap("emu.global_oob", std::format("line {}: '{}' address 0x{:x} ({} B) is outside every global region", x.line, x.text, a, bytes));
        return nullptr;
    }
    uint8_t* saddr(uint64_t a, unsigned bytes, const Inst& x) {
        if (bytes == 0 || a % bytes != 0) {
            trap("emu.misaligned", std::format("line {}: '{}' shared address 0x{:x} is not {}-byte aligned", x.line, x.text, a, bytes));
            return nullptr;
        }
        if (a >= shared_.size() || shared_.size() - a < bytes) {
            trap("emu.shared_oob", std::format("line {}: '{}' shared address 0x{:x} is outside the CTA window", x.line, x.text, a));
            return nullptr;
        }
        const int own = shared_owner_[a];
        if (own < 0 || shared_owner_[a + bytes - 1] != own) {
            trap("emu.shared_oob", std::format("line {}: '{}' shared address 0x{:x} is outside every .shared array", x.line, x.text, a));
            return nullptr;
        }
        return shared_.data() + a;
    }
    uint64_t mem_addr(const Opnd& m, size_t ti) const {
        const uint64_t base = m.reg >= 0 ? regs_[ti * nreg_ + size_t(m.reg)] : sym_shared_[size_t(m.sym)];
        return base + uint64_t(m.off);
    }

    bool cmp(const Inst& x, uint64_t a, uint64_t b) const {
        const Ty t = x.ty2;
        if (ty_float(t)) {
            const double p = t == Ty::F32 ? double(f(a)) : d(a), q = t == Ty::F32 ? double(f(b)) : d(b);
            const bool un = std::isnan(p) || std::isnan(q);
            switch (x.cmp) {
                case Cmp::Eq: return !un && p == q;
                case Cmp::Ne: return !un && p != q;
                case Cmp::Lt: return !un && p < q;
                case Cmp::Le: return !un && p <= q;
                case Cmp::Gt: return !un && p > q;
                case Cmp::Ge: return !un && p >= q;
                case Cmp::Equ: return un || p == q;
                case Cmp::Neu: return un || p != q;
                case Cmp::Ltu: return un || p < q;
                case Cmp::Leu: return un || p <= q;
                case Cmp::Gtu: return un || p > q;
                case Cmp::Geu: return un || p >= q;
                case Cmp::Num: return !un;
                case Cmp::Nan: return un;
                default: return false;
            }
        }
        if (ty_signed(t)) {
            const int64_t p = sx(a, t), q = sx(b, t);
            switch (x.cmp) {
                case Cmp::Eq: return p == q;
                case Cmp::Ne: return p != q;
                case Cmp::Lt: return p < q;
                case Cmp::Le: return p <= q;
                case Cmp::Gt: return p > q;
                case Cmp::Ge: return p >= q;
                default: return false;
            }
        }
        switch (x.cmp) {
            case Cmp::Eq: return a == b;
            case Cmp::Ne: return a != b;
            case Cmp::Lt: case Cmp::Lo: return a < b;
            case Cmp::Le: case Cmp::Ls: return a <= b;
            case Cmp::Gt: case Cmp::Hi: return a > b;
            case Cmp::Ge: case Cmp::Hs: return a >= b;
            default: return false;
        }
    }

    template <class F>
    static int64_t f2i(F v, Rnd r, Ty t) {
        if (std::isnan(v)) return 0;
        F x;
        switch (r) {
            case Rnd::Rni: x = std::nearbyint(v); break;
            case Rnd::Rmi: x = std::floor(v); break;
            case Rnd::Rpi: x = std::ceil(v); break;
            default: x = std::trunc(v); break;
        }
        const bool sg = ty_signed(t);
        const double lo = sg ? (ty_bytes(t) == 4 ? -2147483648.0 : -9223372036854775808.0) : 0.0;
        const double hi = sg ? (ty_bytes(t) == 4 ? 2147483647.0 : 9223372036854775807.0) : (ty_bytes(t) == 4 ? 4294967295.0 : 18446744073709551615.0);
        const double xd = double(x);
        if (xd <= lo) return sg ? (ty_bytes(t) == 4 ? int64_t(INT32_MIN) : INT64_MIN) : 0;
        if (xd >= hi) return sg ? (ty_bytes(t) == 4 ? int64_t(INT32_MAX) : INT64_MAX) : int64_t(ty_bytes(t) == 4 ? uint64_t(UINT32_MAX) : UINT64_MAX);
        if (!sg) return int64_t(uint64_t(xd));
        return int64_t(xd);
    }

    // Executes one non-synchronising instruction of thread ti. Returns false on a trap.
    bool exec(const Inst& x, size_t ti) {
        const Ty t = x.ty;
        auto a = [&](size_t k) { return rd(x.o[k], ti, t); };
        const int dreg = x.n > 0 && x.o[0].k == Opnd::K::Reg ? x.o[0].reg : -1;
        switch (x.op) {
            case Op::Mov: wr(ti, dreg, a(1), t); break;
            case Op::Cvta: wr(ti, dreg, a(1), t); break;
            case Op::LdParam: wr(ti, dreg, param_bits_[size_t(P.syms[size_t(x.o[1].sym)].index)], t); break;
            case Op::LdGlobal: case Op::LdShared: {
                const unsigned nb = ty_bytes(t);
                const uint64_t ad = mem_addr(x.o[1], ti);
                const uint8_t* p = x.op == Op::LdGlobal ? gaddr(ad, nb, false, x) : saddr(ad, nb, x);
                if (!p) return false;
                uint64_t v = 0;
                std::memcpy(&v, p, nb);
                wr(ti, dreg, v, t);
                (x.op == Op::LdGlobal ? R.global_loads : R.shared_loads)++;
                break;
            }
            case Op::StGlobal: case Op::StShared: {
                const unsigned nb = ty_bytes(t);
                const uint64_t ad = mem_addr(x.o[0], ti);
                uint8_t* p = x.op == Op::StGlobal ? gaddr(ad, nb, true, x) : saddr(ad, nb, x);
                if (!p) return false;
                const uint64_t v = a(1);
                std::memcpy(p, &v, nb);
                (x.op == Op::StGlobal ? R.global_stores : R.shared_stores)++;
                break;
            }
            case Op::Add: case Op::Sub: {
                uint64_t r;
                if (t == Ty::F32) r = bf(x.op == Op::Add ? f(a(1)) + f(a(2)) : f(a(1)) - f(a(2)));
                else if (t == Ty::F64) r = bd(x.op == Op::Add ? d(a(1)) + d(a(2)) : d(a(1)) - d(a(2)));
                else r = x.op == Op::Add ? a(1) + a(2) : a(1) - a(2);
                wr(ti, dreg, r, t);
                break;
            }
            case Op::MulLo: wr(ti, dreg, a(1) * a(2), t); break;
            case Op::MadLo: wr(ti, dreg, a(1) * a(2) + a(3), t); break;
            case Op::MulWide: case Op::MadWide: {
                const uint64_t p = t == Ty::S32 ? uint64_t(sx(a(1), t) * sx(a(2), t)) : a(1) * a(2);
                const uint64_t c = x.op == Op::MadWide ? rd(x.o[3], ti, t == Ty::S32 ? Ty::S64 : Ty::U64) : 0;
                wr(ti, dreg, p + c, Ty::U64);
                break;
            }
            case Op::MulF: wr(ti, dreg, t == Ty::F32 ? bf(f(a(1)) * f(a(2))) : bd(d(a(1)) * d(a(2))), t); break;
            case Op::Fma: wr(ti, dreg, t == Ty::F32 ? bf(std::fma(f(a(1)), f(a(2)), f(a(3)))) : bd(std::fma(d(a(1)), d(a(2)), d(a(3)))), t); break;
            case Op::Div: case Op::Rem: {
                if (t == Ty::F32) {
                    wr(ti, dreg, bf(f(a(1)) / f(a(2))), t);
                } else if (t == Ty::F64) {
                    wr(ti, dreg, bd(d(a(1)) / d(a(2))), t);
                } else {
                    const uint64_t p = a(1), q = a(2);
                    if (q == 0) {
                        trap("emu.div_zero", std::format("line {}: '{}' divides by zero", x.line, x.text));
                        return false;
                    }
                    uint64_t r;
                    if (ty_signed(t)) {
                        const int64_t sp = sx(p, t), sq = sx(q, t);
                        if (sq == -1) r = x.op == Op::Div ? uint64_t(0) - uint64_t(sp) : 0;
                        else r = uint64_t(x.op == Op::Div ? sp / sq : sp % sq);
                    } else {
                        r = x.op == Op::Div ? p / q : p % q;
                    }
                    wr(ti, dreg, r, t);
                }
                break;
            }
            case Op::Sqrt: wr(ti, dreg, t == Ty::F32 ? bf(std::sqrt(f(a(1)))) : bd(std::sqrt(d(a(1)))), t); break;
            case Op::Ex2: wr(ti, dreg, bf(ptx_ex2_approx_model(f(a(1)))), t); break;
            case Op::Lg2: wr(ti, dreg, bf(ptx_lg2_approx_model(f(a(1)))), t); break;
            case Op::Min: case Op::Max: {
                const bool mn = x.op == Op::Min;
                uint64_t r;
                if (t == Ty::F32) r = bf(fmin_ptx(f(a(1)), f(a(2)), mn));
                else if (t == Ty::F64) r = bd(fmin_ptx(d(a(1)), d(a(2)), mn));
                else if (ty_signed(t)) r = uint64_t((sx(a(1), t) < sx(a(2), t)) == mn ? sx(a(1), t) : sx(a(2), t));
                else r = (a(1) < a(2)) == mn ? a(1) : a(2);
                wr(ti, dreg, r, t);
                break;
            }
            case Op::Neg: case Op::Abs: {
                uint64_t r;
                if (t == Ty::F32) r = x.op == Op::Neg ? (a(1) ^ 0x80000000ull) : (a(1) & 0x7FFFFFFFull);
                else if (t == Ty::F64) r = x.op == Op::Neg ? (a(1) ^ 0x8000000000000000ull) : (a(1) & 0x7FFFFFFFFFFFFFFFull);
                else {
                    const int64_t v = sx(a(1), t);
                    r = x.op == Op::Neg ? uint64_t(0) - uint64_t(v) : (v < 0 ? uint64_t(0) - uint64_t(v) : uint64_t(v));
                }
                wr(ti, dreg, r, t);
                break;
            }
            case Op::And: wr(ti, dreg, a(1) & a(2), t); break;
            case Op::Or: wr(ti, dreg, a(1) | a(2), t); break;
            case Op::Xor: wr(ti, dreg, a(1) ^ a(2), t); break;
            case Op::Not: wr(ti, dreg, ~a(1), t); break;
            case Op::Shl: {
                const uint64_t s = rd(x.o[2], ti, Ty::U32);
                wr(ti, dreg, s >= ty_bytes(t) * 8u ? 0 : a(1) << s, t);
                break;
            }
            case Op::Shr: {
                const uint64_t s = rd(x.o[2], ti, Ty::U32);
                const unsigned bits = ty_bytes(t) * 8u;
                uint64_t r;
                if (ty_signed(t)) {
                    const int64_t v = sx(a(1), t);
                    r = uint64_t(s >= bits ? (v < 0 ? -1 : 0) : (v >> s));
                } else {
                    r = s >= bits ? 0 : a(1) >> s;
                }
                wr(ti, dreg, r, t);
                break;
            }
            case Op::Setp: wr(ti, dreg, cmp(x, rd(x.o[1], ti, x.ty2), rd(x.o[2], ti, x.ty2)) ? 1 : 0, Ty::Pred); break;
            case Op::Selp: wr(ti, dreg, rd(x.o[3], ti, Ty::Pred) ? a(1) : a(2), t); break;
            case Op::Cvt: {
                const Ty s = x.ty2;
                const uint64_t v = rd(x.o[1], ti, s);
                uint64_t r = 0;
                if (!ty_float(t) && !ty_float(s)) {
                    r = ty_signed(s) ? uint64_t(sx(v, s)) : v;
                } else if (ty_float(t) && !ty_float(s)) {
                    if (t == Ty::F32) r = ty_signed(s) ? bf(float(sx(v, s))) : bf(float(v));
                    else r = ty_signed(s) ? bd(double(sx(v, s))) : bd(double(v));
                } else if (!ty_float(t) && ty_float(s)) {
                    r = uint64_t(s == Ty::F32 ? f2i(f(v), x.rnd, t) : f2i(d(v), x.rnd, t));
                } else if (t == Ty::F16 && s == Ty::F32) {
                    r = f32_to_f16_rn(f(v));
                } else if (t == Ty::F32 && s == Ty::F16) {
                    r = bf(f16_to_f32(uint16_t(v)));
                } else if (t == Ty::BF16 && s == Ty::F32) {
                    r = f32_to_bf16_rn(f(v));
                } else if (t == Ty::F32 && s == Ty::BF16) {
                    r = bf(bf16_to_f32(uint16_t(v)));
                } else {
                    r = t == Ty::F64 ? bd(double(f(v))) : bf(float(d(v)));
                }
                wr(ti, dreg, r, t);
                break;
            }
            case Op::CpAsync: {
                const uint64_t dst_ad = mem_addr(x.o[0], ti);
                const uint64_t src_ad = mem_addr(x.o[1], ti);
                uint8_t* dst_p = saddr(dst_ad, x.async_bytes, x);
                const uint8_t* src_p = gaddr(src_ad, x.async_bytes, false, x);
                if (!dst_p || !src_p) return false;
                std::memcpy(dst_p, src_p, x.async_bytes);
                ++R.global_loads;
                ++R.shared_stores;
                break;
            }
            case Op::CpAsyncCommit: case Op::CpAsyncWait:
            case Op::Membar: break;
            default: break;
        }
        return true;
    }

    // Runs thread ti until it reaches shfl / bar.sync / ret (or traps).
    void run_thread(size_t ti) {
        Thread& T = th_[ti];
        const int n = int(P.insts.size());
        while (T.st == 0) {
            if (T.pc < 0 || T.pc >= n) {
                trap("emu.malformed", "program counter left the kernel");
                return;
            }
            const Inst& x = P.insts[size_t(T.pc)];
            if (++T.steps > L.max_steps_per_thread) {
                trap("emu.watchdog", std::format("thread ({}, {}, {}) of CTA ({}, {}, {}) exceeded {} steps (line {})", T.tid[0], T.tid[1], T.tid[2],
                                                 cta_[0], cta_[1], cta_[2], L.max_steps_per_thread, x.line));
                return;
            }
            ++R.steps;
            const bool take = x.guard < 0 || ((regs_[ti * nreg_ + size_t(x.guard)] & 1) != 0) != x.guard_neg;
            if (!take) {
                ++T.pc;
                continue;
            }
            switch (x.op) {
                case Op::Bra: T.pc = x.target; break;
                case Op::Ret: T.st = 3; break;
                case Op::Bar: T.st = 2; break;
                case Op::ShflBfly: case Op::ShflDown: case Op::MmaSync: T.st = 1; break;
                default:
                    if (!exec(x, ti)) return;
                    ++T.pc;
                    break;
            }
        }
    }

    void run_cta() {
        const size_t threads = th_.size();
        for (size_t t = 0; t < threads; ++t) {
            th_[t].pc = 0;
            th_[t].st = 0;
            th_[t].steps = 0;
        }
        std::fill(regs_.begin(), regs_.end(), 0);
        std::fill(shared_.begin(), shared_.end(), uint8_t(0));
        const size_t warps = (threads + 31) / 32;
        for (;;) {
            for (size_t w = 0; w < warps && ok(); ++w) {
                const size_t lo = w * 32, hi = std::min(threads, lo + 32);
                for (;;) {
                    for (size_t t = lo; t < hi && ok(); ++t) run_thread(t);
                    if (!ok()) return;
                    int shfl_pc = -1;
                    size_t at_shfl = 0;
                    bool mixed = false;
                    for (size_t t = lo; t < hi; ++t) {
                        if (th_[t].st != 1) continue;
                        ++at_shfl;
                        if (shfl_pc < 0) shfl_pc = th_[t].pc;
                        else if (th_[t].pc != shfl_pc) mixed = true;
                    }
                    if (at_shfl == 0) break;
                    const Inst& x = P.insts[size_t(shfl_pc)];
                    if (mixed || at_shfl != 32) {
                        trap("emu.shfl_divergence", std::format("line {}: '{}' reached by {} of the 32 lanes of warp {} in CTA ({}, {}, {}){}", x.line, x.text,
                                                                at_shfl, w, cta_[0], cta_[1], cta_[2], mixed ? " at different shuffles" : ""));
                        return;
                    }
                    if (x.op == Op::MmaSync) mma_sync(x, lo);
                    else shuffle(x, lo);
                    if (!ok()) return;
                }
            }
            if (!ok()) return;
            size_t done = 0, at_bar = 0;
            int bar_pc = -1;
            bool mixed = false;
            for (size_t t = 0; t < threads; ++t) {
                if (th_[t].st == 3) ++done;
                if (th_[t].st == 2) {
                    ++at_bar;
                    if (bar_pc < 0) bar_pc = th_[t].pc;
                    else if (th_[t].pc != bar_pc) mixed = true;
                }
            }
            if (done == threads) return;
            const Inst& b = P.insts[size_t(bar_pc)];
            if (done != 0) {
                trap("emu.barrier_divergence", std::format("line {}: {} thread(s) of CTA ({}, {}, {}) returned while {} wait at bar.sync", b.line, done,
                                                           cta_[0], cta_[1], cta_[2], at_bar));
                return;
            }
            if (mixed) {
                trap("emu.barrier_divergence", std::format("threads of CTA ({}, {}, {}) wait at different bar.sync instructions", cta_[0], cta_[1], cta_[2]));
                return;
            }
            ++R.barriers;
            for (size_t t = 0; t < threads; ++t) {
                th_[t].st = 0;
                ++th_[t].pc;
            }
        }
    }

    void shuffle(const Inst& x, size_t lo) {
        std::array<uint64_t, 32> src{}, out{};
        std::array<uint64_t, 32> bval{}, cval{}, mval{};
        for (size_t l = 0; l < 32; ++l) {
            src[l] = rd(x.o[1], lo + l, Ty::B32);
            bval[l] = rd(x.o[2], lo + l, Ty::B32);
            cval[l] = rd(x.o[3], lo + l, Ty::B32);
            mval[l] = rd(x.o[4], lo + l, Ty::B32);
        }
        for (size_t l = 0; l < 32; ++l) {
            if (mval[l] != 0xFFFFFFFFull) {
                trap("emu.shfl_divergence", std::format("line {}: '{}' member mask 0x{:x} (only the full-warp mask is emulated)", x.line, x.text, mval[l]));
                return;
            }
            // PTX ISA shfl.sync: c packs clamp = c[4:0] and segmask = c[12:8]; a lane's segment bound is
            // maxLane = (lane & segmask) | (clamp & ~segmask). With c = 0x100f the warp is two 16-lane segments.
            const uint32_t b = uint32_t(bval[l]) & 31u;
            const uint32_t clamp = uint32_t(cval[l]) & 31u;
            const uint32_t segmask = (uint32_t(cval[l]) >> 8) & 31u;
            const uint32_t maxlane = (uint32_t(l) & segmask) | (clamp & ~segmask);
            uint32_t j;
            if (x.op == Op::ShflBfly) j = uint32_t(l) ^ b;
            else j = uint32_t(l) + b;
            if (j > maxlane) j = uint32_t(l);
            out[l] = src[j];
        }
        for (size_t l = 0; l < 32; ++l) {
            wr(lo + l, x.o[0].reg, out[l], Ty::B32);
            th_[lo + l].st = 0;
            ++th_[lo + l].pc;
        }
        ++R.shuffles;
    }

    // Exact NVIDIA PTX ISA 9.7.13.4.9 warp-level mma.sync.aligned.m16n8k16.row.col.f32.{f16.f16,bf16.bf16}.f32
    void mma_sync(const Inst& x, size_t lo) {
        auto decode16 = [&](uint16_t bits) -> float { return x.mma_bf16 ? bf16_to_f32(bits) : f16_to_f32(bits); };
        float A[16][16]{};
        float B[16][8]{};
        for (size_t lane = 0; lane < 32; ++lane) {
            const size_t ti = lo + lane;
            const size_t g = lane >> 2;
            const size_t t = lane & 3;
            const uint32_t a0 = uint32_t(regs_[ti * nreg_ + size_t(x.mma_regs[4])]);
            const uint32_t a1 = uint32_t(regs_[ti * nreg_ + size_t(x.mma_regs[5])]);
            const uint32_t a2 = uint32_t(regs_[ti * nreg_ + size_t(x.mma_regs[6])]);
            const uint32_t a3 = uint32_t(regs_[ti * nreg_ + size_t(x.mma_regs[7])]);
            A[g][t * 2]         = decode16(uint16_t(a0 & 0xFFFFu));
            A[g][t * 2 + 1]     = decode16(uint16_t(a0 >> 16));
            A[g + 8][t * 2]     = decode16(uint16_t(a1 & 0xFFFFu));
            A[g + 8][t * 2 + 1] = decode16(uint16_t(a1 >> 16));
            A[g][t * 2 + 8]     = decode16(uint16_t(a2 & 0xFFFFu));
            A[g][t * 2 + 9]     = decode16(uint16_t(a2 >> 16));
            A[g + 8][t * 2 + 8] = decode16(uint16_t(a3 & 0xFFFFu));
            A[g + 8][t * 2 + 9] = decode16(uint16_t(a3 >> 16));
            const uint32_t b0 = uint32_t(regs_[ti * nreg_ + size_t(x.mma_regs[8])]);
            const uint32_t b1 = uint32_t(regs_[ti * nreg_ + size_t(x.mma_regs[9])]);
            B[t * 2][g]         = decode16(uint16_t(b0 & 0xFFFFu));
            B[t * 2 + 1][g]     = decode16(uint16_t(b0 >> 16));
            B[t * 2 + 8][g]     = decode16(uint16_t(b1 & 0xFFFFu));
            B[t * 2 + 9][g]     = decode16(uint16_t(b1 >> 16));
        }
        auto dot16 = [&](size_t r, size_t c, float acc) -> float {
            float sum = acc;
            for (size_t k = 0; k < 16; ++k) sum += A[r][k] * B[k][c];
            return sum;
        };
        for (size_t lane = 0; lane < 32; ++lane) {
            const size_t ti = lo + lane;
            const size_t g = lane >> 2;
            const size_t t = lane & 3;
            const float c0 = f(regs_[ti * nreg_ + size_t(x.mma_regs[10])]);
            const float c1 = f(regs_[ti * nreg_ + size_t(x.mma_regs[11])]);
            const float c2 = f(regs_[ti * nreg_ + size_t(x.mma_regs[12])]);
            const float c3 = f(regs_[ti * nreg_ + size_t(x.mma_regs[13])]);
            wr(ti, x.mma_regs[0], bf(dot16(g, t * 2, c0)), Ty::F32);
            wr(ti, x.mma_regs[1], bf(dot16(g, t * 2 + 1, c1)), Ty::F32);
            wr(ti, x.mma_regs[2], bf(dot16(g + 8, t * 2, c2)), Ty::F32);
            wr(ti, x.mma_regs[3], bf(dot16(g + 8, t * 2 + 1, c3)), Ty::F32);
            th_[ti].st = 0;
            ++th_[ti].pc;
        }
        ++R.shuffles;
    }
};

}  // namespace ptx_detail

// Emulates raw PTX text (parsed by the TCB's own parser; it does NOT have to verify: the emulator is also the dynamic
// oracle for kernels the static TCB rejects, e.g. divergent barriers).
inline PtxEmuResult emulate_ptx_grid(std::string_view ptx, const PtxLaunchDims& launch, std::span<const PtxEmuArg> args) {
    const ptx_detail::Program P = ptx_detail::parse_program(ptx);
    if (!P.structural_ok || !P.diags.empty()) {
        PtxEmuResult r;
        r.code = "emu.parse";
        r.message = P.diags.empty() ? std::string("PTX did not parse") : std::format("{}: {}", P.diags.front().code, P.diags.front().message);
        return r;
    }
    return ptx_detail::Emulator(P, launch, args).run();
}

// The certified form: refuses PTX that is not exactly the bytes of a verified, intact JOT-PTX-CERT/1 certificate.
inline PtxEmuResult emulate_ptx_grid(const PtxCertificate& cert, std::string_view ptx, const PtxLaunchDims& launch, std::span<const PtxEmuArg> args) {
    if (!ptx_certificate_binds(cert, ptx)) {
        PtxEmuResult r;
        r.code = "emu.unverified";
        r.message = "PTX is not bound to a verified JOT-PTX-CERT/1 certificate (sha256 / cert_digest mismatch)";
        return r;
    }
    return emulate_ptx_grid(ptx, launch, args);
}

inline PtxEmuResult emulate_ptx_grid(std::string_view ptx, const PtxLaunchDims& launch, std::initializer_list<PtxEmuArg> args) {
    return emulate_ptx_grid(ptx, launch, std::span<const PtxEmuArg>(args.begin(), args.size()));
}

}  // namespace jot
