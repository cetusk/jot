// jot_ptx_compiler.hpp -- Phase 4.2 direct @wave -> PTX compiler (zero LLVM, deterministic, UNTRUSTED)
//
// The generator half of the Untrusted Generator x Trusted Verifier split: every PTX string this header produces is
// certified by the independent GPU Minimal TCB (jot_ptx_tcb.hpp, JOT-PTX-CERT/1) before compile_ptx_unit() returns it;
// a rejected kernel is an error, never an artifact.
//
// Two lowerings:
//   1. GPU-native units (`gpu.block(bx, by, bz)` in @topology): the @wave body is a PER-THREAD scalar SSA program over
//      u64 / i64 / u32 / i32 / f32 / f64 / bool values:
//        const.* | gpu.tid_x/y/z() gpu.bid_x/y/z() gpu.bdim_x/y/z() gpu.gdim_x/y() | iadd isub imul bit.and/or/xor/shl/shr
//        idx.rem idx.align_down udiv.checked urem.checked | cmp.eq/ne/lt/le/gt/ge select.scalar | cast.* | fadd fsub fmul
//        fdiv ffma fmin fmax fsqrt fabs fneg fexp.fast | load.scalar<T>(R, i) store.scalar(R, i, v) | shared.load<T>(S, i)
//        shared.store<T>(S, i, v) | gpu.barrier() gpu.warp_reduce_add(x) gpu.warp_reduce_max(x) | wave.for / wave.if /
//        wave.else / wave.while / wave.cond / wave.yield / wave.return_void (proof.* statements are contracts, not code).
//      Shared indices are proved in range statically (interval analysis over tid ranges, proof.size bounds, loop ranges
//      and the select(cmp.lt(a, b), a, b) = min(a, b) idiom): an unprovable index is gpu.shared_bounds.
//   2. Cross-ISA 1D lowering of existing pure CPU units: prologue + ONE `wave.for %i = 0 to %nW step W` over
//      `%nW = idx.align_down(X, W)` + a masked tail. The tail must be statement-for-statement the loop body at index
//      %nW (+ lane) -- checked by canonical renaming -- so the grid `gid = ctaid.x * 256 + tid.x`, `if (gid < X)` computes
//      exactly the unit: every vector statement is scalarised (splat -> the scalar, load.vec / store.vec[_nt] ->
//      ld / st.global, mask.lt_f32 -> setp, select -> selp).
//
// Code generation: typed virtual registers, structured control flow (setp + @p bra), linear-scan register reuse with
// loop-interval extension, fixed label / register naming, hex float immediates (0fXXXXXXXX): the PTX text is a pure
// function of the IR and the target, byte-identical on every host.
#pragma once

#include "jot_ir.hpp"
#include "jot_ptx_tcb.hpp"
#include "jot_tcb.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <expected>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace jot {

struct PtxParamInfo {
    enum class Kind : uint8_t { U64, I64, U32, I32, F32, F64, Region, RegionMut };
    std::string name;
    Kind kind = Kind::U64;
    std::string elem;      // region element type ("f32"), empty for scalars
    std::string ptx_type;  // ".u64" / ".f32" / ...
    std::string count;     // region element-count expression of the @axiom signature ("M*K"), empty for scalars
    uint64_t max_value = UINT64_MAX;  // u64 scalars: the `req proof.size(P <= B)` bound the static proofs rely on
    bool is_region() const { return kind == Kind::Region || kind == Kind::RegionMut; }
};

// The canonical launch contract of a build's parameter metadata; its digest must equal the certificate's params_digest
// (which the TCB derives independently from the @axiom contract) before a launcher may trust the metadata.
inline Digest ptx_params_digest(std::span<const PtxParamInfo> ps) {
    static constexpr std::string_view kKind[] = {"u64", "i64", "u32", "i32", "f32", "f64", "region", "region_mut"};
    std::vector<PtxParamContract> c;
    c.reserve(ps.size());
    for (const PtxParamInfo& p : ps) c.push_back({p.name, std::string(kKind[size_t(p.kind)]), p.elem, p.count, p.max_value});
    return compute_ptx_params_digest(c);
}

// One dimension of a launch grid: a constant, a u64 parameter, or ceil(parameter / k).
struct PtxGridExpr {
    enum class K : uint8_t { Const, Param, CeilDiv } k = K::Const;
    uint64_t value = 1;  // Const: the value; CeilDiv: k
    int param = -1;      // Param / CeilDiv: parameter index
    std::string text;
};

struct PtxBuildOptions {
    std::string sm;                 // "" -> @silicon[nvidia.ptx_smXX] target, else sm_75
    uint32_t cross_isa_block = 256;  // CTA width of the cross-ISA 1D lowering
};

// One certified PTX instruction line and the @wave statement it was lowered from (audit view only: never part of the PTX).
struct PtxProvenance {
    uint32_t line = 0;  // 1-based line of `ptx`
    std::string ptx;    // the instruction text (without the trailing ';')
    std::string wave;   // the @wave statement, or "(prologue)" / "(exit)"
};

struct PtxBuildResult {
    std::string unit, entry, sm, ptx_version;
    std::string ptx;  // the certified PTX text (cert.sha256_ptx == sha256(ptx))
    bool gpu_native = false;
    std::string lowering;
    std::array<uint32_t, 3> block{1, 1, 1};
    std::array<PtxGridExpr, 3> grid{};
    std::vector<PtxParamInfo> params;
    std::array<uint32_t, 5> regs_by_class{};  // pred, b32, b64, f32, f64
    std::vector<PtxProvenance> provenance;
    PtxPolicy policy;
    PtxCertificate cert;
    Digest ir_root{};
};

// Launch shape of a build for concrete arguments (the u64 parameters named by gpu.grid are read from `args`).
inline std::expected<PtxLaunchDims, std::string> ptx_launch_dims(const PtxBuildResult& r, std::span<const PtxEmuArg> args) {
    PtxLaunchDims L;
    L.block_dim = r.block;
    for (size_t d = 0; d < 3; ++d) {
        const PtxGridExpr& g = r.grid[d];
        uint64_t v = g.value;
        if (g.k != PtxGridExpr::K::Const) {
            if (g.param < 0 || size_t(g.param) >= args.size()) return std::unexpected(std::format("gpu.grid dimension {} names a missing argument", d));
            const PtxEmuArg& a = args[size_t(g.param)];
            if (a.kind != PtxEmuArg::Kind::U64 && a.kind != PtxEmuArg::Kind::U32) {
                return std::unexpected(std::format("gpu.grid dimension {} needs an integer argument", d));
            }
            v = g.k == PtxGridExpr::K::Param ? a.bits : (a.bits / g.value + (a.bits % g.value != 0 ? 1 : 0));
        }
        if (v > 0x7FFFFFFFull) return std::unexpected(std::format("grid dimension {} = {} exceeds 2^31 - 1", d, v));
        L.grid_dim[d] = uint32_t(v);
    }
    return L;
}
inline std::expected<PtxLaunchDims, std::string> ptx_launch_dims(const PtxBuildResult& r, std::initializer_list<PtxEmuArg> args) {
    return ptx_launch_dims(r, std::span<const PtxEmuArg>(args.begin(), args.size()));
}

// `// JOT-PTX-CERT/1 ...` provenance header + the certified PTX (the header is outside sha256_ptx).
inline std::string ptx_artifact_text(const PtxBuildResult& r) {
    const PtxCertificate& c = r.cert;
    std::string h;
    h += std::format("// JOT-PTX-CERT/1 VERIFIED unit={} entry={} target={} ptx={} block={}x{}x{} lowering={}\n", r.unit, r.entry, c.target_sm,
                     c.ptx_version, c.block_dim[0], c.block_dim[1], c.block_dim[2], r.gpu_native ? "gpu-native" : "cross-isa-1d");
    h += std::format("// JOT-PTX-CERT/1 insts={} regs={} shared_B={} bank_way={} barrier_uniform={} barriers={} shfl={} wcet_upper={}\n", c.inst_count,
                     c.reg_count, c.shared_bytes, c.worst_bank_conflict_way, c.barrier_uniform ? "PASS" : "FAIL", c.barrier_count, c.shfl_count,
                     c.wcet_bounded ? std::to_string(c.wcet_upper_cycles) : std::string("unbounded"));
    h += std::format("// JOT-PTX-CERT/1 sha256_ptx={}\n", to_hex(c.sha256_ptx));
    h += std::format("// JOT-PTX-CERT/1 cert_digest={}\n", to_hex(c.cert_digest));
    h += std::format("// JOT-PTX-CERT/1 ir_root={}\n", to_hex(c.ir_root));
    h += "// JOT-PTX-CERT/1 end-of-header: the bytes after this line are exactly the certified PTX\n";
    return h + r.ptx;
}

// The certified PTX inside an artifact written by ptx_artifact_text (nullopt: no header).
inline std::optional<std::string_view> ptx_artifact_body(std::string_view text) {
    static constexpr std::string_view kEnd = "// JOT-PTX-CERT/1 end-of-header: the bytes after this line are exactly the certified PTX\n";
    const size_t p = text.find(kEnd);
    if (p == std::string_view::npos) return std::nullopt;
    return text.substr(p + kEnd.size());
}

// True iff @topology declares gpu.block(...).
inline bool is_gpu_native_unit(const UnitIR& ir) {
    const Directive* t = ir.find("topology");
    if (!t) return false;
    for (const Stmt& s : t->body) {
        if (s.head.starts_with("gpu.block(")) return true;
    }
    return false;
}

namespace ptxc {

using tcb_detail::parse_call;
using tcb_detail::split_args;
using tcb_detail::trim;

struct CompileError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
[[noreturn]] inline void fail(const std::string& m) { throw CompileError(m); }

enum class VT : uint8_t { U64, I64, U32, I32, F32, F64, Bool };
enum class RC : uint8_t { P, R, RD, F, FD };

inline RC rc_of(VT t) {
    switch (t) {
        case VT::U64: case VT::I64: return RC::RD;
        case VT::U32: case VT::I32: return RC::R;
        case VT::F32: return RC::F;
        case VT::F64: return RC::FD;
        case VT::Bool: return RC::P;
    }
    return RC::RD;
}
inline const char* vt_ptx(VT t) {
    switch (t) {
        case VT::U64: return "u64";
        case VT::I64: return "s64";
        case VT::U32: return "u32";
        case VT::I32: return "s32";
        case VT::F32: return "f32";
        case VT::F64: return "f64";
        case VT::Bool: return "pred";
    }
    return "u64";
}
inline const char* vt_name(VT t) {
    switch (t) {
        case VT::U64: return "u64";
        case VT::I64: return "i64";
        case VT::U32: return "u32";
        case VT::I32: return "i32";
        case VT::F32: return "f32";
        case VT::F64: return "f64";
        case VT::Bool: return "bool";
    }
    return "u64";
}
inline bool vt_float(VT t) { return t == VT::F32 || t == VT::F64; }
inline bool vt_int(VT t) { return !vt_float(t) && t != VT::Bool; }
inline bool vt_signed(VT t) { return t == VT::I64 || t == VT::I32; }
inline unsigned vt_bytes(VT t) { return t == VT::U64 || t == VT::I64 || t == VT::F64 ? 8 : t == VT::Bool ? 0 : 4; }

inline std::optional<VT> parse_vt(std::string_view s, bool vectors) {
    s = trim(s);
    if (s == "u64") return VT::U64;
    if (s == "i64") return VT::I64;
    if (s == "u32") return VT::U32;
    if (s == "i32") return VT::I32;
    if (s == "f32") return VT::F32;
    if (s == "f64") return VT::F64;
    if (s == "bool") return VT::Bool;
    if (vectors) {
        if (s.starts_with("mask<") && s.ends_with(">")) return VT::Bool;
        if (s.starts_with("v<") && s.ends_with(">")) {
            const size_t c = s.find(',');
            if (c != std::string_view::npos) return parse_vt(s.substr(c + 1, s.size() - c - 2), false);
        }
    }
    return std::nullopt;
}

struct Range {
    bool known = false;
    uint64_t lo = 0, hi = 0;
    static Range exact(uint64_t v) { return {true, v, v}; }
    static Range of(uint64_t a, uint64_t b) { return {true, a, b}; }
};
inline Range hull(Range a, Range b) {
    if (!a.known || !b.known) return {};
    return Range::of(std::min(a.lo, b.lo), std::max(a.hi, b.hi));
}

struct Value {
    VT ty = VT::U64;
    int vreg = -1;          // -1: immediate
    std::string imm;        // immediate text (integers)
    Range r;
    // bool values defined by cmp.lt / cmp.le of two named operands (select.scalar min / max idiom)
    std::string cmp_op, cmp_a, cmp_b;
};

struct POp {
    enum class K : uint8_t { V, Text, Label } k = K::Text;
    int v = -1;
    std::string text;
    bool mem = false;
    int64_t off = 0;
};

struct PInst {
    std::string opc;
    std::vector<POp> ops;
    bool def0 = false;
    int guard = -1;
    bool guard_neg = false;
    int label = -1;  // >= 0: this entry is the label itself
    std::string src;  // provenance: the @wave statement being lowered
};

struct ParamRec {
    int index = 0;
    PtxParamInfo::Kind kind = PtxParamInfo::Kind::U64;
    VT ty = VT::U64;    // scalar type / region element type
    int vreg = -1;      // loaded scalar or global base address (lazily)
    Range r;
};

struct Tile {
    VT ty = VT::F32;
    uint64_t count = 0;
    int base = -1;  // u32 shared address (lazily)
};

class Emitter {
public:
    Emitter(const UnitIR& unit_ir, const PtxBuildOptions& options) : ir_(unit_ir), opt_(options) {}

    PtxBuildResult run() {
        PtxBuildResult R;
        const Directive* u = ir_.find("unit");
        if (!u || trim(u->header).empty()) fail("missing @unit");
        R.unit = std::string(trim(u->header));
        R.entry = "jot_" + R.unit;
        for (char c : R.unit) {
            if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) fail(std::format("unit name '{}' is not a PTX identifier", R.unit));
        }
        unit_ = R.unit;
        for (const Directive& d : ir_.directives) {
            if (d.name == "fn" || d.name == "module" || d.name == "type" || d.name == "const" || d.name == "import") {
                fail(std::format("gpu.unsupported: @{} is not lowered to PTX (one self-contained @wave kernel per unit)", d.name));
            }
            if (d.name == "cap.grant" && trim(d.header) != "(none)") fail("gpu.requires_pure_unit: GPU kernels are @cap.grant(none)");
        }
        if (ir_.count("wave") != 1) fail("exactly one @wave kernel is required");
        native_ = is_gpu_native_unit(ir_);
        if (const Directive* ax = ir_.find("axiom")) {  // Phase 4.2.5: fp.mode(bounded_reassoc) licenses ex2.approx for fexp.fast
            for (const Stmt& st : ax->body) {
                const std::string_view h = trim(st.head);
                if (h.starts_with("fp.mode(") && trim(h.substr(8, h.find_first_of(",)", 8) - 8)) == "bounded_reassoc") fast_exp_ = true;
            }
        }
        parse_signature(R);
        parse_silicon(R);
        if (!opt_.sm.empty()) R.sm = opt_.sm;
        if (R.sm.empty()) R.sm = "sm_75";
        if (R.sm != "sm_75" && R.sm != "sm_80" && R.sm != "sm_86" && R.sm != "sm_89") fail(std::format("unsupported target '{}' (sm_75 / sm_80 / sm_86 / sm_89)", R.sm));
        R.ptx_version = R.sm == "sm_89" ? "7.8" : R.sm == "sm_86" ? "7.1" : "7.0";
        sm_ = R.sm;
        R.gpu_native = native_;
        if (native_) {
            parse_topology(R);
            R.lowering = "gpu-native @wave (per-thread SSA, structured control flow)";
            body_native();
        } else {
            if (opt_.cross_isa_block == 0 || opt_.cross_isa_block > 1024 || opt_.cross_isa_block % 32 != 0) fail("cross-ISA CTA width must be a multiple of 32 in [32, 1024]");
            block_ = {opt_.cross_isa_block, 1, 1};
            R.block = block_;
            body_cross(R);
        }
        R.ptx = print(R);
        R.provenance = std::move(prov_);
        R.regs_by_class = class_count_;
        return R;
    }

private:
    const UnitIR& ir_;
    const PtxBuildOptions& opt_;
    std::string unit_;
    std::string sm_;
    bool native_ = false;
    bool fast_exp_ = false;  // fp.mode(bounded_reassoc): fexp.fast -> ex2.approx.f32
    bool cross_ = false;
    std::array<uint32_t, 3> block_{1, 1, 1};
    std::vector<PtxParamInfo> pinfo_;
    std::map<std::string, ParamRec, std::less<>> params_;
    std::map<std::string, Tile, std::less<>> tiles_;
    std::vector<std::string> tile_order_;
    std::vector<PInst> code_;
    std::vector<RC> vregs_;
    int labels_ = 0;
    std::vector<std::map<std::string, Value, std::less<>>> scopes_;
    std::array<uint32_t, 5> class_count_{};
    std::vector<PInst> prologue_;  // parameter / tile-base loads, placed before the body
    std::string cur_src_;          // the @wave statement being lowered (provenance)
    std::vector<PtxProvenance> prov_;
    std::set<std::string, std::less<>> mma_reg_tiles_;
    std::map<std::string, std::pair<std::string, uint64_t>, std::less<>> add_const_;

    // ---------------------------------------------------------------- contract
    void parse_signature(PtxBuildResult& R) {
        const Directive* ax = ir_.find("axiom");
        if (!ax) fail("missing @axiom");
        const std::string_view h = ax->header;
        const size_t arrow = h.rfind("->");
        if (arrow == std::string_view::npos || trim(h.substr(arrow + 2)) != "void") fail("GPU kernels return void (`-> void`)");
        const auto c = parse_call(h.substr(0, arrow), true);
        if (!c || c->name != "spec") fail("malformed @axiom signature");
        for (const std::string& a : c->args) {
            const size_t colon = a.find(':');
            if (colon == std::string::npos) fail(std::format("malformed @axiom parameter '{}'", a));
            PtxParamInfo p;
            p.name = std::string(trim(std::string_view(a).substr(0, colon)));
            const std::string_view t = trim(std::string_view(a).substr(colon + 1));
            ParamRec rec;
            rec.index = int(pinfo_.size());
            if (t.starts_with("region<") || t.starts_with("region_mut<")) {
                const bool mut = t.starts_with("region_mut<");
                const size_t lt = t.find('<'), comma = t.find(',');
                if (comma == std::string_view::npos || !t.ends_with(">")) fail(std::format("malformed region type '{}'", t));
                const auto et = parse_vt(t.substr(lt + 1, comma - lt - 1), false);
                if (!et || *et == VT::Bool) fail(std::format("region element type '{}' is not lowered to PTX", t.substr(lt + 1, comma - lt - 1)));
                p.kind = mut ? PtxParamInfo::Kind::RegionMut : PtxParamInfo::Kind::Region;
                p.elem = vt_name(*et);
                p.ptx_type = ".u64";
                p.count = std::string(trim(t.substr(comma + 1, t.size() - comma - 2)));
                rec.ty = *et;
            } else {
                const auto st = parse_vt(t, false);
                if (!st || *st == VT::Bool) fail(std::format("parameter type '{}' has no PTX .param form", t));
                static constexpr PtxParamInfo::Kind kk[] = {PtxParamInfo::Kind::U64, PtxParamInfo::Kind::I64, PtxParamInfo::Kind::U32,
                                                            PtxParamInfo::Kind::I32, PtxParamInfo::Kind::F32, PtxParamInfo::Kind::F64};
                p.kind = kk[size_t(*st)];
                p.ptx_type = std::string(".") + vt_ptx(*st);
                rec.ty = *st;
                if (*st == VT::U64) {
                    if (auto b = tcb_detail::axiom_size_bound(ir_, p.name)) {
                        rec.r = Range::of(0, *b);
                        p.max_value = *b;
                    }
                }
            }
            rec.kind = p.kind;
            params_[p.name] = rec;
            pinfo_.push_back(p);
        }
        R.params = pinfo_;
    }

    void parse_silicon(PtxBuildResult& R) {
        for (const Directive& d : ir_.directives) {
            if (d.name != "silicon") continue;
            if (!d.target.starts_with("nvidia.")) {
                if (native_) fail(std::format("gpu.bad_silicon: a GPU-native unit lowers to @silicon[nvidia.ptx_smXX] only (found {})", d.target));
                continue;  // CPU lowerings of a cross-ISA unit are other back ends
            }
            static constexpr std::pair<std::string_view, std::string_view> kT[] = {
                {"nvidia.ptx_sm75", "sm_75"}, {"nvidia.ptx_sm80", "sm_80"}, {"nvidia.ptx_sm86", "sm_86"}, {"nvidia.ptx_sm89", "sm_89"}};
            bool found = false;
            for (const auto& [n, sm] : kT) {
                if (d.target == n) {
                    R.sm = std::string(sm);
                    found = true;
                }
            }
            if (!found) fail(std::format("gpu.bad_silicon: unknown GPU target @silicon[{}]", d.target));
            for (const Stmt& st : d.body) {
                const auto c = parse_call(st.head);
                if (!c) fail(std::format("gpu.bad_silicon: '{}'", st.head));
                if (c->name == "gpu.max_regs") {
                    const auto v = c->args.size() == 1 ? tcb_detail::parse_uint(c->args[0]) : std::nullopt;
                    if (!v || *v == 0 || *v > 255) fail(std::format("gpu.max_regs({}) must be in [1, 255]", c->args.empty() ? "" : c->args[0]));
                } else if (c->name == "proof.hazard_free") {
                    static constexpr std::string_view kOk[] = {"no_trap", "no_syscall", "no_indirect_branch", "barrier_uniform", "shared_bounds",
                                                               "bank_conflict_free", "no_local_memory"};
                    for (const std::string& a : c->args) {
                        if (std::find(std::begin(kOk), std::end(kOk), a) == std::end(kOk)) fail(std::format("gpu.bad_silicon: unknown GPU hazard class '{}'", a));
                    }
                } else if (c->name != "uop.lower") {
                    fail(std::format("gpu.bad_silicon: '{}' is not a GPU silicon statement", st.head));
                }
            }
        }
    }

    void parse_topology(PtxBuildResult& R) {
        const Directive* t = ir_.find("topology");
        bool have_block = false;
        uint64_t shared_total = 0;
        for (const Stmt& st : t->body) {
            const auto c = parse_call(st.head);
            if (!c) fail(std::format("malformed @topology statement '{}'", st.head));
            if (c->name == "gpu.block") {
                if (have_block || c->args.size() != 3) fail("gpu.block(bx, by, bz) exactly once");
                uint64_t prod = 1;
                for (size_t k = 0; k < 3; ++k) {
                    const auto v = tcb_detail::parse_uint(c->args[k]);
                    if (!v || *v == 0 || *v > 1024) fail(std::format("gpu.block dimension '{}' must be in [1, 1024]", c->args[k]));
                    block_[k] = uint32_t(*v);
                    prod *= *v;
                }
                if (prod > 1024) fail(std::format("gpu.block({}, {}, {}) has {} threads (> 1024)", block_[0], block_[1], block_[2], prod));
                have_block = true;
            } else if (c->name == "gpu.shared") {
                if (c->args.size() != 3) fail("gpu.shared(Name, T, Count)");
                const std::string& name = c->args[0];
                if (name.empty() || !((name[0] >= 'A' && name[0] <= 'Z') || (name[0] >= 'a' && name[0] <= 'z')) ||
                    !std::all_of(name.begin(), name.end(), [](char ch) { return std::isalnum(static_cast<unsigned char>(ch)) || ch == '_'; })) {
                    fail(std::format("gpu.shared name '{}' is not an identifier", name));
                }
                if (tiles_.contains(name) || params_.contains(name)) fail(std::format("gpu.shared '{}' declared twice or shadows a parameter", name));
                const auto ty = parse_vt(c->args[1], false);
                if (!ty || (*ty != VT::F32 && *ty != VT::F64 && *ty != VT::I32 && *ty != VT::U32)) fail(std::format("gpu.shared element type '{}' (f32 / f64 / i32 / u32)", c->args[1]));
                const auto n = tcb_detail::parse_uint(c->args[2]);
                if (!n || *n == 0) fail(std::format("gpu.shared count '{}' must be a positive literal", c->args[2]));
                shared_total += *n * vt_bytes(*ty);
                if (shared_total > kPtxDefaultMaxSharedBytes) fail(std::format("gpu.shared tiles total {} B > {} B", shared_total, kPtxDefaultMaxSharedBytes));
                Tile tl;
                tl.ty = *ty;
                tl.count = *n;
                tiles_[name] = tl;
                tile_order_.push_back(name);
            } else if (c->name == "gpu.grid") {
                if (c->args.size() != 3) fail("gpu.grid(gx, gy, gz)");
                for (size_t k = 0; k < 3; ++k) R.grid[k] = grid_expr(c->args[k]);
            } else if (c->name == "tier.residency") {
                if (c->args.size() != 2) fail(std::format("malformed '{}'", st.head));
                const std::string& what = c->args[0];
                const std::string& tier = c->args[1];
                if (tier == "gpu_global") {
                    const auto it = params_.find(what);
                    if (it == params_.end() || !(it->second.kind == PtxParamInfo::Kind::Region || it->second.kind == PtxParamInfo::Kind::RegionMut)) {
                        fail(std::format("tier.residency({}, gpu_global): not a region parameter", what));
                    }
                } else if (tier == "gpu_shared") {
                    if (!tiles_.contains(what)) fail(std::format("tier.residency({}, gpu_shared): not a gpu.shared tile (declare it first)", what));
                } else {
                    fail(std::format("tier.residency({}, {}): GPU-native units use gpu_global / gpu_shared", what, tier));
                }
            } else {
                fail(std::format("'{}' is not a GPU @topology statement", st.head));
            }
        }
        if (!have_block) fail("gpu.block(bx, by, bz) is required");
        R.block = block_;
    }

    PtxGridExpr grid_expr(const std::string& a) {
        PtxGridExpr g;
        g.text = a;
        if (auto v = tcb_detail::parse_uint(a)) {
            if (*v == 0) fail("gpu.grid constant dimensions are >= 1");
            g.k = PtxGridExpr::K::Const;
            g.value = *v;
            return g;
        }
        auto scalar_param = [&](std::string_view n) {
            const auto it = params_.find(n);
            if (it == params_.end() || it->second.kind != PtxParamInfo::Kind::U64) fail(std::format("gpu.grid: '{}' is not a u64 parameter", n));
            return it->second.index;
        };
        if (const auto c = parse_call(a); c && c->name == "ceil_div" && c->args.size() == 2) {
            const auto k = tcb_detail::parse_uint(c->args[1]);
            if (!k || *k == 0) fail(std::format("gpu.grid: bad divisor in '{}'", a));
            g.k = PtxGridExpr::K::CeilDiv;
            g.param = scalar_param(c->args[0]);
            g.value = *k;
            return g;
        }
        g.k = PtxGridExpr::K::Param;
        g.param = scalar_param(a);
        return g;
    }

    // ---------------------------------------------------------------- code buffer
    int newv(RC c) {
        vregs_.push_back(c);
        return int(vregs_.size()) - 1;
    }
    static POp V(int v) {
        POp o;
        o.k = POp::K::V;
        o.v = v;
        return o;
    }
    static POp T(std::string t) {
        POp o;
        o.k = POp::K::Text;
        o.text = std::move(t);
        return o;
    }
    static POp M(POp base, int64_t off) {
        base.mem = true;
        base.off = off;
        return base;
    }
    static POp Lb(int l) {
        POp o;
        o.k = POp::K::Label;
        o.v = l;
        return o;
    }
    void ins(std::string opc, std::vector<POp> ops, bool def0, int guard = -1, bool neg = false) {
        PInst p;
        p.opc = std::move(opc);
        p.ops = std::move(ops);
        p.def0 = def0;
        p.guard = guard;
        p.guard_neg = neg;
        p.src = cur_src_;
        code_.push_back(std::move(p));
    }
    int label() { return labels_++; }
    void place(int l) {
        PInst p;
        p.label = l;
        code_.push_back(std::move(p));
    }
    void bra(int l, int guard = -1, bool neg = false) { ins("bra", {Lb(l)}, false, guard, neg); }

    // ---------------------------------------------------------------- values
    void push_scope() { scopes_.emplace_back(); }
    void pop_scope() { scopes_.pop_back(); }
    void bind(const std::string& name, Value v) {
        if (name.size() < 2 || name[0] != '%') fail(std::format("SSA name '{}' must start with %", name));
        for (const auto& s : scopes_) {
            if (s.contains(name)) fail(std::format("SSA value {} defined twice", name));
        }
        scopes_.back()[name] = std::move(v);
    }
    const Value* find(std::string_view n) const {
        for (auto it = scopes_.rbegin(); it != scopes_.rend(); ++it) {
            if (auto f = it->find(n); f != it->end()) return &f->second;
        }
        return nullptr;
    }

    int param_reg(ParamRec& p) {  // scalar value or global base, loaded once in the prologue
        if (p.vreg >= 0) return p.vreg;
        const PtxParamInfo& info = pinfo_[size_t(p.index)];
        const std::string sym = std::format("[jot_{}_param_{}]", unit_, info.name);
        std::vector<PInst> saved;
        saved.swap(code_);
        if (info.is_region()) {
            const int raw = newv(RC::RD);
            ins("ld.param.u64", {V(raw), T(sym)}, true);
            p.vreg = newv(RC::RD);
            ins("cvta.to.global.u64", {V(p.vreg), V(raw)}, true);
        } else {
            p.vreg = newv(rc_of(p.ty));
            ins(std::format("ld.param.{}", vt_ptx(p.ty)), {V(p.vreg), T(sym)}, true);
        }
        for (PInst& x : code_) {
            x.src = "(prologue) parameter " + info.name;
            prologue_.push_back(std::move(x));
        }
        code_.swap(saved);
        return p.vreg;
    }
    int tile_reg(Tile& t, const std::string& name) {
        if (t.base >= 0) return t.base;
        std::vector<PInst> saved;
        saved.swap(code_);
        t.base = newv(RC::R);
        ins("mov.u32", {V(t.base), T(name)}, true);
        for (PInst& x : code_) {
            x.src = "(prologue) gpu.shared " + name;
            prologue_.push_back(std::move(x));
        }
        code_.swap(saved);
        return t.base;
    }

    static bool is_int_lit(std::string_view s) {
        if (!s.empty() && s[0] == '-') s.remove_prefix(1);
        return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
    }

    // An operand: %value, a scalar parameter, or an integer literal (typed by `want`).
    Value get(std::string_view tok, std::optional<VT> want = std::nullopt) {
        tok = trim(tok);
        if (tok.starts_with("%")) {
            const Value* v = find(tok);
            if (!v) fail(std::format("undefined SSA value {}", tok));
            if (want && v->ty != *want) fail(std::format("{} is {}, expected {}", tok, vt_name(v->ty), vt_name(*want)));
            return *v;
        }
        if (auto it = params_.find(tok); it != params_.end()) {
            ParamRec& p = it->second;
            if (p.kind == PtxParamInfo::Kind::Region || p.kind == PtxParamInfo::Kind::RegionMut) fail(std::format("region {} used as a value", tok));
            Value v;
            v.ty = p.ty;
            v.vreg = param_reg(p);
            v.r = p.r;
            if (want && v.ty != *want) fail(std::format("parameter {} is {}, expected {}", tok, vt_name(v.ty), vt_name(*want)));
            return v;
        }
        if (tok == "true" || tok == "false") {
            if (want && *want != VT::Bool) fail(std::format("boolean literal {} used as {}", tok, vt_name(*want)));
            Value v;
            v.ty = VT::Bool;
            v.vreg = newv(RC::P);
            ins(tok == "true" ? "setp.eq.u32" : "setp.ne.u32", {V(v.vreg), T("0"), T("0")}, true);
            return v;
        }
        if (is_int_lit(tok)) {
            const VT t = want.value_or(VT::U64);
            if (!vt_int(t)) fail(std::format("integer literal {} used as {}", tok, vt_name(t)));
            Value v;
            v.ty = t;
            v.imm = std::string(tok);
            if (tok[0] != '-') {
                uint64_t x = 0;
                const auto r = std::from_chars(tok.data(), tok.data() + tok.size(), x);
                if (r.ec != std::errc() || r.ptr != tok.data() + tok.size()) fail(std::format("integer literal {} out of range", tok));
                if (vt_bytes(t) == 4 && x > (vt_signed(t) ? uint64_t(INT32_MAX) : uint64_t(UINT32_MAX))) fail(std::format("literal {} does not fit {}", tok, vt_name(t)));
                v.r = Range::exact(x);
            } else if (!vt_signed(t)) {
                fail(std::format("negative literal {} used as {}", tok, vt_name(t)));
            }
            return v;
        }
        fail(std::format("unknown operand '{}'", tok));
    }
    POp op(const Value& v) const { return v.vreg >= 0 ? V(v.vreg) : T(v.imm); }
    int reg(const Value& v) {  // materialise an immediate
        if (v.vreg >= 0) return v.vreg;
        const int r = newv(rc_of(v.ty));
        ins(std::format("mov.{}", vt_ptx(v.ty)), {V(r), T(v.imm)}, true);
        return r;
    }
    Value fresh(VT t) {
        Value v;
        v.ty = t;
        v.vreg = newv(rc_of(t));
        return v;
    }

    // ---------------------------------------------------------------- statements
    struct Loop {
        std::vector<Value> carried;  // loop-carried registers (wave.for iter / wave.while iter)
        std::vector<Value> results;  // wave.if results
        bool is_if = false;
        int exit = -1;               // wave.while: wave.cond exit label
        bool yielded = false;
    };

    static std::pair<std::string, std::string> split_def(std::string_view head) {  // "%x:T = rhs" -> ("%x:T", "rhs")
        const size_t eq = head.find(" = ");
        if (eq == std::string_view::npos) return {"", std::string(head)};
        return {std::string(trim(head.substr(0, eq))), std::string(trim(head.substr(eq + 3)))};
    }

    void stmts(const std::vector<Stmt>& body, Loop* ctx) {
        for (size_t i = 0; i < body.size(); ++i) {
            const Stmt& s = body[i];
            const std::string_view h = s.head;
            if (h.starts_with("proof.")) continue;  // contracts (bounds / termination), not code
            cur_src_ = s.head;
            if (h == "wave.return_void") {
                if (ctx) fail("wave.return_void inside a block");
                if (i + 1 != body.size()) fail("wave.return_void must end the kernel");
                continue;
            }
            if (h.starts_with("wave.for ")) {
                wave_for(s);
                continue;
            }
            if (h.starts_with("wave.while ")) {
                wave_while(s);
                continue;
            }
            if (h.starts_with("wave.if ")) {
                const Stmt* els = i + 1 < body.size() && body[i + 1].head == "wave.else" ? &body[i + 1] : nullptr;
                wave_if(s, els);
                if (els) ++i;
                continue;
            }
            if (h == "wave.else") fail("wave.else without wave.if");
            if (h.starts_with("wave.yield(")) {
                if (!ctx) fail("wave.yield outside a block");
                yield(h, *ctx);
                if (i + 1 != body.size()) fail("wave.yield must end its block");
                continue;
            }
            if (h.starts_with("wave.cond(")) {
                if (!ctx || ctx->exit < 0) fail("wave.cond outside wave.while");
                const auto c = parse_call(h);
                if (!c || c->args.size() != 1) fail("wave.cond(%c)");
                const Value cv = get(c->args[0], VT::Bool);
                bra(ctx->exit, reg(cv), true);
                continue;
            }
            if (s.has_block) fail(std::format("unknown block statement '{}'", h));
            if (try_mma_reg_forward(body, i)) continue;
            simple(h);
        }
    }

    bool idx_matches_offset(const std::string& idx, const std::string& base, uint64_t off) const {
        if (off == 0) return idx == base;
        auto it = add_const_.find(idx);
        return it != add_const_.end() && it->second.first == base && it->second.second == off;
    }

    bool match_mma_tuple(const std::vector<Stmt>& body, size_t i, std::string& out_tile, std::string& out_base,
                         std::string& out_op, std::vector<std::string>& out_args, std::array<std::string, 4>& out_defs) const {
        if (i + 4 >= body.size() || body[i].has_block) return false;
        const auto [mlhs, mrhs] = split_def(body[i].head);
        if (!mlhs.empty()) return false;
        const auto mc = parse_call(mrhs, false);
        if (!mc || (mc->name != "gpu.mma_m16n8k16_bf16" && mc->name != "gpu.mma_m16n8k16_f16") || mc->args.size() != 12) return false;
        const std::string& tile = mc->args[0];
        const std::string& base = mc->args[1];
        if (!tiles_.contains(tile)) return false;
        for (size_t k = 0; k < 4; ++k) {
            if (body[i + 1 + k].has_block) return false;
            const auto [lhs, rhs] = split_def(body[i + 1 + k].head);
            const size_t colon = lhs.find(':');
            if (colon == std::string::npos || trim(std::string_view(lhs).substr(colon + 1)) != "f32") return false;
            const auto lc = parse_call(rhs, false);
            if (!lc || lc->name != "shared.load<f32>" || lc->args.size() != 2) return false;
            if (lc->args[0] != tile || !idx_matches_offset(lc->args[1], base, k)) return false;
            out_defs[k] = lhs.substr(0, colon);
        }
        out_tile = tile;
        out_base = base;
        out_op = mc->name;
        out_args = mc->args;
        return true;
    }

    void collect_add_const(const std::vector<Stmt>& body) {
        for (const Stmt& s : body) {
            const auto [lhs, rhs] = split_def(s.head);
            const size_t colon = lhs.find(':');
            if (colon != std::string::npos) {
                const auto c = parse_call(rhs, false);
                if (c && c->name == "iadd" && c->args.size() == 2) {
                    if (auto k = tcb_detail::parse_uint(c->args[1]); k && *k <= 3) {
                        add_const_[lhs.substr(0, colon)] = {c->args[0], *k};
                    }
                }
            }
            if (s.has_block) collect_add_const(s.body);
        }
    }

    void scan_mma_tiles_rec(const std::vector<Stmt>& body, std::set<std::string, std::less<>>& candidates,
                            std::set<std::string, std::less<>>& used) const {
        for (size_t i = 0; i < body.size(); ++i) {
            std::string tile, base, op;
            std::vector<std::string> args;
            std::array<std::string, 4> defs;
            if (match_mma_tuple(body, i, tile, base, op, args, defs)) {
                used.insert(tile);
                i += 4;
                continue;
            }
            const auto [lhs, rhs] = split_def(body[i].head);
            const auto c = parse_call(rhs, false);
            if (c && !c->args.empty() && tiles_.contains(c->args[0])) {
                candidates.erase(c->args[0]);
            }
            if (body[i].has_block) scan_mma_tiles_rec(body[i].body, candidates, used);
        }
    }

    void detect_mma_reg_tiles(const std::vector<Stmt>& body) {
        mma_reg_tiles_.clear();
        add_const_.clear();
        collect_add_const(body);
        std::set<std::string, std::less<>> candidates, used;
        for (const auto& [name, t] : tiles_) {
            if (t.ty == VT::F32) candidates.insert(name);
        }
        scan_mma_tiles_rec(body, candidates, used);
        for (const std::string& t : candidates) {
            if (used.contains(t)) mma_reg_tiles_.insert(t);
        }
    }

    bool try_mma_reg_forward(const std::vector<Stmt>& body, size_t& i) {
        std::string tile, base, op_name;
        std::vector<std::string> a;
        std::array<std::string, 4> defs;
        if (!match_mma_tuple(body, i, tile, base, op_name, a, defs)) return false;
        if (!mma_reg_tiles_.contains(tile)) return false;
        if (cross_) fail(std::format("{} in a cross-ISA lowering", op_name));
        if (sm_ == "sm_75") fail(std::format("{} requires sm_80 or newer", op_name));
        const uint64_t threads = uint64_t(block_[0]) * block_[1] * block_[2];
        if (threads % 32 != 0) fail(std::format("{} needs whole warps (gpu.block threads {} is not a multiple of 32)", op_name, threads));
        const Tile& t = tiles_.at(tile);
        const Value iv = get(a[1], VT::U64);
        if (!iv.r.known || iv.r.hi + 3 >= t.count) {
            fail(std::format("gpu.shared_bounds: {}({}, {}): base_idx + 3 is not provably < {}", op_name, tile, a[1], t.count));
        }
        const int a0 = reg(get(a[2], VT::U32)), a1 = reg(get(a[3], VT::U32));
        const int a2 = reg(get(a[4], VT::U32)), a3 = reg(get(a[5], VT::U32));
        const int b0 = reg(get(a[6], VT::U32)), b1 = reg(get(a[7], VT::U32));
        const int c0 = reg(get(a[8], VT::F32)), c1 = reg(get(a[9], VT::F32));
        const int c2 = reg(get(a[10], VT::F32)), c3 = reg(get(a[11], VT::F32));
        const int d0 = newv(RC::F), d1 = newv(RC::F), d2 = newv(RC::F), d3 = newv(RC::F);
        const char* mma_opc = op_name == "gpu.mma_m16n8k16_bf16"
                                  ? "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
                                  : "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32";
        ins(mma_opc, {V(d0), V(d1), V(d2), V(d3), V(a0), V(a1), V(a2), V(a3), V(b0), V(b1), V(c0), V(c1), V(c2), V(c3)}, false);
        const int ds[4] = {d0, d1, d2, d3};
        for (size_t k = 0; k < 4; ++k) {
            Value out;
            out.ty = VT::F32;
            out.vreg = ds[k];
            bind(defs[k], out);
        }
        i += 4;
        return true;
    }

    void yield(std::string_view h, Loop& ctx) {
        const auto c = parse_call(h);
        if (!c) fail("malformed wave.yield");
        std::vector<Value> vals;
        if (!(c->args.size() == 1 && c->args[0].empty())) {
            for (const std::string& a : c->args) vals.push_back(get(a));
        }
        std::vector<Value>& dst = ctx.is_if ? ctx.results : ctx.carried;
        if (vals.size() != dst.size()) fail(std::format("wave.yield of {} values, block declares {}", vals.size(), dst.size()));
        for (size_t k = 0; k < vals.size(); ++k) {
            if (vals[k].ty != dst[k].ty) fail(std::format("wave.yield value {} is {}, expected {}", k, vt_name(vals[k].ty), vt_name(dst[k].ty)));
        }
        if (ctx.is_if) {
            for (size_t k = 0; k < vals.size(); ++k) ins(std::format("mov.{}", vt_ptx(dst[k].ty)), {V(dst[k].vreg), op(vals[k])}, true);
        } else {  // parallel copy through temporaries: a yielded value may be another carried register
            std::vector<int> tmp;
            for (size_t k = 0; k < vals.size(); ++k) {
                const int t = newv(rc_of(dst[k].ty));
                ins(std::format("mov.{}", vt_ptx(dst[k].ty)), {V(t), op(vals[k])}, true);
                tmp.push_back(t);
            }
            for (size_t k = 0; k < vals.size(); ++k) ins(std::format("mov.{}", vt_ptx(dst[k].ty)), {V(dst[k].vreg), V(tmp[k])}, true);
        }
        ctx.yielded = true;
    }

    // "iter(%a = x, %b = y) -> (%r, %s)" -> inits / names / results (types from the initial values)
    struct IterSpec {
        std::vector<std::string> names, results;
        std::vector<Value> inits;
    };
    IterSpec iter_spec(std::string_view s) {
        IterSpec it;
        s = trim(s);
        if (s.empty()) return it;
        if (!s.starts_with("iter(")) fail(std::format("expected iter(...) -> (...), found '{}'", s));
        const size_t close = s.find(')');
        const size_t arrow = s.find("->", close);
        if (close == std::string_view::npos || arrow == std::string_view::npos) fail("malformed iter(...) -> (...)");
        for (const std::string& a : split_args(s.substr(5, close - 5), false)) {
            const size_t eq = a.find('=');
            if (eq == std::string::npos) fail(std::format("malformed iter binding '{}'", a));
            it.names.emplace_back(trim(std::string_view(a).substr(0, eq)));
            it.inits.push_back(get(trim(std::string_view(a).substr(eq + 1))));
        }
        std::string_view r = trim(s.substr(arrow + 2));
        if (!r.starts_with("(") || !r.ends_with(")")) fail("malformed iter results");
        for (const std::string& a : split_args(r.substr(1, r.size() - 2), false)) it.results.emplace_back(trim(a));
        if (it.results.size() != it.names.size()) fail("iter(...) and -> (...) differ in arity");
        return it;
    }

    void wave_for(const Stmt& s) {
        // wave.for %i = LO to HI step S [unroll(k)] [iter(...) -> (...)]
        std::string_view h = std::string_view(s.head).substr(9);
        const size_t eq = h.find(" = "), to = h.find(" to "), st = h.find(" step ");
        if (eq == std::string_view::npos || to == std::string_view::npos || st == std::string_view::npos || !(eq < to && to < st)) {
            fail(std::format("malformed '{}'", s.head));
        }
        const std::string iv(trim(h.substr(0, eq)));
        const Value lo = get(h.substr(eq + 3, to - eq - 3), VT::U64);
        const Value hi = get(h.substr(to + 4, st - to - 4), VT::U64);
        std::string_view rest = trim(h.substr(st + 6));
        const size_t sp = rest.find(' ');
        const auto stepv = tcb_detail::parse_uint(rest.substr(0, sp));
        if (!stepv || *stepv == 0) fail(std::format("wave.for step must be a positive literal ('{}')", s.head));
        rest = sp == std::string_view::npos ? std::string_view{} : trim(rest.substr(sp));
        if (rest.starts_with("unroll(")) {
            const size_t c = rest.find(')');
            rest = trim(rest.substr(c + 1));
        }
        IterSpec spec = iter_spec(rest);
        // loop registers
        Value ivv = fresh(VT::U64);
        ins("mov.u64", {V(ivv.vreg), op(lo)}, true);
        Loop ctx;
        for (const Value& init : spec.inits) {
            Value c = fresh(init.ty);
            ins(std::format("mov.{}", vt_ptx(init.ty)), {V(c.vreg), op(init)}, true);
            ctx.carried.push_back(c);
        }
        if (lo.r.known && hi.r.known) ivv.r = hi.r.hi == 0 ? Range::exact(lo.r.lo) : Range::of(lo.r.lo, std::max(lo.r.lo, hi.r.hi - 1));
        const int head = label(), exit = label();
        place(head);
        const int p = newv(RC::P);
        ins("setp.ge.u64", {V(p), V(ivv.vreg), op(hi)}, true);
        bra(exit, p, false);
        push_scope();
        bind(iv, ivv);
        for (size_t k = 0; k < spec.names.size(); ++k) bind(spec.names[k], ctx.carried[k]);
        stmts(s.body, &ctx);
        pop_scope();
        if (!ctx.yielded && !ctx.carried.empty()) fail("wave.for with iter(...) must end in wave.yield");
        ins("add.u64", {V(ivv.vreg), V(ivv.vreg), T(std::to_string(*stepv))}, true);
        bra(head);
        place(exit);
        for (size_t k = 0; k < spec.results.size(); ++k) {
            Value r = ctx.carried[k];
            r.r = {};
            bind(spec.results[k], r);
        }
    }

    void wave_while(const Stmt& s) {
        IterSpec spec = iter_spec(std::string_view(s.head).substr(11));
        Loop ctx;
        for (const Value& init : spec.inits) {
            Value c = fresh(init.ty);
            ins(std::format("mov.{}", vt_ptx(init.ty)), {V(c.vreg), op(init)}, true);
            ctx.carried.push_back(c);
        }
        const int head = label(), exit = label();
        ctx.exit = exit;
        place(head);
        push_scope();
        for (size_t k = 0; k < spec.names.size(); ++k) bind(spec.names[k], ctx.carried[k]);
        const size_t conds = size_t(std::count_if(s.body.begin(), s.body.end(), [](const Stmt& x) { return x.head.starts_with("wave.cond("); }));
        if (conds != 1) fail("wave.while needs exactly one top-level wave.cond");
        stmts(s.body, &ctx);
        pop_scope();
        if (!ctx.yielded) fail("wave.while must end in wave.yield");
        bra(head);
        place(exit);
        for (size_t k = 0; k < spec.results.size(); ++k) bind(spec.results[k], ctx.carried[k]);
    }

    void wave_if(const Stmt& s, const Stmt* els) {
        // wave.if (%c) [-> (%r:T, ...)]
        std::string_view h = trim(std::string_view(s.head).substr(8));
        if (!h.starts_with("(")) fail(std::format("malformed '{}'", s.head));
        const size_t close = h.find(')');
        const Value c = get(h.substr(1, close - 1), VT::Bool);
        Loop ctx;
        ctx.is_if = true;
        std::vector<std::string> names;
        std::string_view rest = trim(h.substr(close + 1));
        if (!rest.empty()) {
            if (!rest.starts_with("->")) fail(std::format("malformed '{}'", s.head));
            rest = trim(rest.substr(2));
            if (!rest.starts_with("(") || !rest.ends_with(")")) fail(std::format("malformed results in '{}'", s.head));
            for (const std::string& a : split_args(rest.substr(1, rest.size() - 2), true)) {
                const size_t colon = a.find(':');
                if (colon == std::string::npos) fail(std::format("wave.if result '{}' needs a type", a));
                const auto t = parse_vt(std::string_view(a).substr(colon + 1), cross_);
                if (!t) fail(std::format("bad wave.if result type in '{}'", a));
                names.emplace_back(trim(std::string_view(a).substr(0, colon)));
                ctx.results.push_back(fresh(*t));
            }
        }
        if (!ctx.results.empty() && !els) fail("wave.if with results needs wave.else");
        const int lelse = label(), lend = label();
        bra(els ? lelse : lend, reg(c), true);
        push_scope();
        stmts(s.body, &ctx);
        pop_scope();
        if (!ctx.results.empty() && !ctx.yielded) fail("wave.if arm must end in wave.yield");
        if (els) {
            bra(lend);
            place(lelse);
            ctx.yielded = false;
            push_scope();
            stmts(els->body, &ctx);
            pop_scope();
            if (!ctx.results.empty() && !ctx.yielded) fail("wave.else arm must end in wave.yield");
        }
        place(lend);
        for (size_t k = 0; k < names.size(); ++k) bind(names[k], ctx.results[k]);
    }

    // global address of R[idx] (idx: "%v", "%v + k", a literal or a u64 parameter)
    POp global_addr(const std::string& region, std::string_view idx, VT& elem) {
        const auto it = params_.find(region);
        if (it == params_.end() || !(it->second.kind == PtxParamInfo::Kind::Region || it->second.kind == PtxParamInfo::Kind::RegionMut)) {
            fail(std::format("'{}' is not a region parameter", region));
        }
        elem = it->second.ty;
        const int base = param_reg(it->second);
        const int64_t esz = int64_t(vt_bytes(elem));
        idx = trim(idx);
        int64_t add = 0;
        if (const size_t plus = idx.find(" + "); plus != std::string_view::npos) {
            const auto k = tcb_detail::parse_uint(idx.substr(plus + 3));
            if (!k) fail(std::format("index '{}' must be <value> + <literal>", idx));
            add = int64_t(*k);
            idx = trim(idx.substr(0, plus));
        }
        const Value iv = get(idx, VT::U64);
        if (iv.vreg < 0) {
            const auto k = tcb_detail::parse_uint(iv.imm);
            if (!k) fail(std::format("bad literal index '{}'", iv.imm));
            return M(V(base), (int64_t(*k) + add) * esz);
        }
        const int off = newv(RC::RD), ad = newv(RC::RD);
        ins("shl.b64", {V(off), V(iv.vreg), T(std::to_string(std::countr_zero(uint64_t(esz))))}, true);
        ins("add.u64", {V(ad), V(base), V(off)}, true);
        return M(V(ad), add * esz);
    }

    POp shared_addr(const std::string& name, std::string_view idx, VT want, const std::string& what) {
        const auto it = tiles_.find(name);
        if (it == tiles_.end()) fail(std::format("'{}' is not a gpu.shared tile", name));
        Tile& t = it->second;
        if (t.ty != want) fail(std::format("{}<{}> on tile {} of type {}", what, vt_name(want), name, vt_name(t.ty)));
        const Value iv = get(idx, VT::U64);
        if (!iv.r.known || iv.r.hi >= t.count) {
            fail(std::format("gpu.shared_bounds: {}({}, {}): index range {} is not provably < {}", what, name, trim(idx),
                             iv.r.known ? std::format("[{}, {}]", iv.r.lo, iv.r.hi) : std::string("unknown"), t.count));
        }
        const int64_t esz = int64_t(vt_bytes(t.ty));
        if (iv.vreg < 0) return M(T(name), int64_t(iv.r.lo) * esz);
        const int base = tile_reg(t, name);
        const int i32 = newv(RC::R), off = newv(RC::R), ad = newv(RC::R);
        ins("cvt.u32.u64", {V(i32), V(iv.vreg)}, true);
        ins("shl.b32", {V(off), V(i32), T(std::to_string(std::countr_zero(uint64_t(esz))))}, true);
        ins("add.u32", {V(ad), V(base), V(off)}, true);
        return M(V(ad), 0);
    }

    static std::string f32_hex(uint32_t b) { return std::format("0f{:08X}", b); }
    static std::string f64_hex(uint64_t b) { return std::format("0d{:016X}", b); }

    int fconst(uint32_t bits) {
        const int r = newv(RC::F);
        ins("mov.f32", {V(r), T(f32_hex(bits))}, true);
        return r;
    }

    // fexp.fast under fp.mode(bounded_reassoc) (Phase 4.2.5): the SFU. x is clamped to [-87.33654, 88.72283] (NaN -> the
    // lower bound through max.f32, no Inf / underflow escapes), scaled by log2(e) and raised with ex2.approx.f32 (2 ulp on
    // sm_75+). The upper bound is one ulp below the 88.72284 of the IEEE sequence: 88.72284f * log2(e) rounds to 128.0f and
    // 2^128 is +Inf in binary32, whereas 88.72283f * log2(e) = 127.999985f (0f42FFFFFE) gives the finite 3.40279e38.
    // Only a bounded_reassoc unit may carry it (gpu.approx_requires_bounded_reassoc).
    int exp_sfu(int x) {
        static constexpr uint32_t lo = 0xC2AEAC4Fu, hi = 0x42B17217u, log2e = 0x3FB8AA3Bu;
        const int cl = newv(RC::F), c = newv(RC::F), t = newv(RC::F), r = newv(RC::F);
        ins("max.f32", {V(cl), V(x), T(f32_hex(lo))}, true);
        ins("min.f32", {V(c), V(cl), T(f32_hex(hi))}, true);
        ins("mul.rn.f32", {V(t), V(c), T(f32_hex(log2e))}, true);
        ins("ex2.approx.f32", {V(r), V(t)}, true);
        return r;
    }

    // fexp.fast: the exact Cody-Waite + degree-5 sequence of the CPU back ends (struct ExpFast), one IEEE op per step.
    int exp_fast(int x) {
        if (fast_exp_) return exp_sfu(x);
        static constexpr uint32_t lo = 0xC2AEAC4Fu, hi = 0x42B17218u, log2e = 0x3FB8AA3Bu, magic = 0x4B400000u, k_max = 0x42FE0000u,
                                  neg_ln2_hi = 0xBF317200u, neg_ln2_lo = 0xB5BFBE8Eu, c5 = 0x3C083128u, c4 = 0x3D2B9532u, c3 = 0x3E2AABD8u,
                                  c2 = 0x3EFFFEFEu, one = 0x3F800000u;
        auto bin = [&](const char* opc, int a, POp b) {
            const int d = newv(RC::F);
            ins(opc, {V(d), V(a), std::move(b)}, true);
            return d;
        };
        auto fma = [&](int a, POp b, POp c) {
            const int d = newv(RC::F);
            ins("fma.rn.f32", {V(d), V(a), std::move(b), std::move(c)}, true);
            return d;
        };
        const int cl = bin("max.f32", x, T(f32_hex(lo)));
        const int c = bin("min.f32", cl, T(f32_hex(hi)));
        const int t = fma(c, T(f32_hex(log2e)), T(f32_hex(magic)));
        const int km = bin("sub.rn.f32", t, T(f32_hex(magic)));
        const int k = bin("min.f32", km, T(f32_hex(k_max)));
        const int r0 = fma(k, T(f32_hex(neg_ln2_hi)), V(c));
        const int r = fma(k, T(f32_hex(neg_ln2_lo)), V(r0));
        int p = fma(fconst(c5), V(r), T(f32_hex(c4)));
        p = fma(p, V(r), T(f32_hex(c3)));
        p = fma(p, V(r), T(f32_hex(c2)));
        p = fma(p, V(r), T(f32_hex(one)));
        p = fma(p, V(r), T(f32_hex(one)));
        const int ki = newv(RC::R), ks = newv(RC::R), kb = newv(RC::R), e = newv(RC::F);
        ins("cvt.rzi.s32.f32", {V(ki), V(k)}, true);
        ins("shl.b32", {V(ks), V(ki), T("23")}, true);
        ins("add.s32", {V(kb), V(ks), T(std::to_string(one))}, true);
        ins("mov.b32", {V(e), V(kb)}, true);
        return bin("mul.rn.f32", p, V(e));
    }

    // flog.fast under fp.mode(bounded_reassoc): SFU lg2.approx.f32 * ln(2).
    int log_sfu(int x) {
        static constexpr uint32_t ln2 = 0x3F317218u;
        const int lg = newv(RC::F), r = newv(RC::F);
        ins("lg2.approx.f32", {V(lg), V(x)}, true);
        ins("mul.rn.f32", {V(r), V(lg), T(f32_hex(ln2))}, true);
        return r;
    }

    // flog.fast: exact IEEE-754 range-reduction + atanh polynomial matching CPU LogFast (0-ULP parity).
    int log_fast(int x) {
        if (fast_exp_) return log_sfu(x);
        static constexpr uint32_t inv_sqrt2 = 0x3F3504F3u, one = 0x3F800000u, two = 0x40000000u,
                                  c3 = 0x3F2AAAABu, c5 = 0x3ECCCCCDu, c7 = 0x3E924925u, ln2 = 0x3F317218u;
        auto bin = [&](const char* opc, int a, POp b) {
            const int d = newv(RC::F);
            ins(opc, {V(d), V(a), std::move(b)}, true);
            return d;
        };
        auto fma = [&](int a, POp b, POp c) {
            const int d = newv(RC::F);
            ins("fma.rn.f32", {V(d), V(a), std::move(b), std::move(c)}, true);
            return d;
        };
        const int xb = newv(RC::R), xi = newv(RC::R), ei = newv(RC::R), es = newv(RC::R), mb = newv(RC::R), m = newv(RC::F);
        ins("mov.b32", {V(xb), V(x)}, true);
        ins("sub.s32", {V(xi), V(xb), T(std::to_string(inv_sqrt2))}, true);
        ins("shr.s32", {V(ei), V(xi), T("23")}, true);
        ins("shl.b32", {V(es), V(ei), T("23")}, true);
        ins("sub.s32", {V(mb), V(xb), V(es)}, true);
        ins("mov.b32", {V(m), V(mb)}, true);
        const int num = bin("sub.rn.f32", m, T(f32_hex(one)));
        const int den = bin("add.rn.f32", m, T(f32_hex(one)));
        const int y = bin("div.rn.f32", num, V(den));
        const int y2 = bin("mul.rn.f32", y, V(y));
        int p = fma(fconst(c7), V(y2), T(f32_hex(c5)));
        p = fma(p, V(y2), T(f32_hex(c3)));
        p = fma(p, V(y2), T(f32_hex(two)));
        p = bin("mul.rn.f32", p, V(y));
        const int ef = newv(RC::F);
        ins("cvt.rn.f32.s32", {V(ef), V(ei)}, true);
        return fma(ef, T(f32_hex(ln2)), V(p));
    }

    // One `%x:T = op(args)` or effect statement.
    void simple(std::string_view head) {
        const auto [lhs, rhs] = split_def(head);
        const auto call = parse_call(rhs, false);
        if (!call) fail(std::format("malformed statement '{}'", head));
        std::string op_name = call->name;
        std::vector<std::string> a = call->args;
        if (a.size() == 1 && a[0].empty()) a.clear();
        // --- effects
        if (lhs.empty()) {
            if (op_name == "gpu.barrier") {
                if (!a.empty()) fail("gpu.barrier()");
                if (cross_) fail("gpu.barrier in a cross-ISA lowering");
                ins("bar.sync", {T("0")}, false);
                return;
            }
            if (op_name == "gpu.cp_async_commit" || op_name == "gpu.cp_async_wait_all") {
                if (!a.empty()) fail(std::format("{}() takes no arguments", op_name));
                if (cross_) fail(std::format("{} in a cross-ISA lowering", op_name));
                if (sm_ == "sm_75") fail(std::format("{} requires sm_80 or newer", op_name));
                if (op_name == "gpu.cp_async_commit") ins("cp.async.commit_group", {}, false);
                else ins("cp.async.wait_group", {T("0")}, false);
                return;
            }
            if (op_name == "gpu.mma_m16n8k16_bf16" || op_name == "gpu.mma_m16n8k16_f16") {
                if (a.size() != 12) fail(std::format("{}(Out, base_idx, a0..a3, b0..b1, c0..c3) takes 12 arguments", op_name));
                if (cross_) fail(std::format("{} in a cross-ISA lowering", op_name));
                if (sm_ == "sm_75") fail(std::format("{} requires sm_80 or newer", op_name));
                const uint64_t threads = uint64_t(block_[0]) * block_[1] * block_[2];
                if (threads % 32 != 0) fail(std::format("{} needs whole warps (gpu.block threads {} is not a multiple of 32)", op_name, threads));
                const int a0 = reg(get(a[2], VT::U32)), a1 = reg(get(a[3], VT::U32));
                const int a2 = reg(get(a[4], VT::U32)), a3 = reg(get(a[5], VT::U32));
                const int b0 = reg(get(a[6], VT::U32)), b1 = reg(get(a[7], VT::U32));
                const int c0 = reg(get(a[8], VT::F32)), c1 = reg(get(a[9], VT::F32));
                const int c2 = reg(get(a[10], VT::F32)), c3 = reg(get(a[11], VT::F32));
                const int d0 = newv(RC::F), d1 = newv(RC::F), d2 = newv(RC::F), d3 = newv(RC::F);
                const char* mma_opc = op_name == "gpu.mma_m16n8k16_bf16"
                                          ? "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
                                          : "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32";
                ins(mma_opc, {V(d0), V(d1), V(d2), V(d3), V(a0), V(a1), V(a2), V(a3), V(b0), V(b1), V(c0), V(c1), V(c2), V(c3)}, false);
                const int ds[4] = {d0, d1, d2, d3};
                if (tiles_.contains(a[0])) {
                    const Tile& t = tiles_.at(a[0]);
                    if (t.ty != VT::F32) fail(std::format("{} output shared tile {} must be f32", op_name, a[0]));
                    const Value iv = get(a[1], VT::U64);
                    if (!iv.r.known || iv.r.hi + 3 >= t.count) {
                        fail(std::format("gpu.shared_bounds: {}({}, {}): base_idx + 3 is not provably < {}", op_name, a[0], a[1], t.count));
                    }
                    POp base = shared_addr(a[0], a[1], VT::F32, op_name);
                    for (int k = 0; k < 4; ++k) {
                        POp dst = base;
                        dst.off += int64_t(k) * 4;
                        ins("st.shared.f32", {dst, V(ds[k])}, false);
                    }
                } else {
                    VT elem;
                    POp base = global_addr(a[0], a[1], elem);
                    if (params_[a[0]].kind != PtxParamInfo::Kind::RegionMut || elem != VT::F32) {
                        fail(std::format("{} output region {} must be region_mut<f32>", op_name, a[0]));
                    }
                    for (int k = 0; k < 4; ++k) {
                        POp dst = base;
                        dst.off += int64_t(k) * 4;
                        ins("st.global.f32", {dst, V(ds[k])}, false);
                    }
                }
                return;
            }
            if (op_name == "store.scalar" || (cross_ && (op_name == "store.vec<8>" || op_name == "store.vec_nt<8>"))) {
                if (a.size() < 3) fail(std::format("{}(R, idx, val)", op_name));
                if (op_name != "store.scalar" && a.size() > 4) fail(std::format("malformed '{}'", head));
                VT elem;
                POp addr = global_addr(a[0], a[1], elem);
                if (params_[a[0]].kind != PtxParamInfo::Kind::RegionMut) fail(std::format("store to read-only region {}", a[0]));
                const Value v = get(a[2], elem);
                ins(std::format("st.global.{}", vt_ptx(elem)), {addr, op(v)}, false);
                return;
            }
            if (op_name.starts_with("shared.store<")) {
                const auto t = parse_vt(op_name.substr(13, op_name.size() - 14), false);
                if (!t || a.size() != 3) fail(std::format("malformed '{}'", head));
                if (cross_) fail("shared memory in a cross-ISA lowering");
                POp addr = shared_addr(a[0], a[1], *t, "shared.store");
                const Value v = get(a[2], *t);
                ins(std::format("st.shared.{}", vt_ptx(*t)), {addr, op(v)}, false);
                return;
            }
            if (op_name == "fence.store") return;  // global stores are visible at kernel completion
            fail(std::format("unsupported effect statement '{}'", head));
        }
        const size_t colon = lhs.find(':');
        if (colon == std::string::npos) fail(std::format("'{}' needs a typed result %x:T", head));
        const std::string name = lhs.substr(0, colon);
        const auto ty = parse_vt(std::string_view(lhs).substr(colon + 1), cross_);
        if (!ty) fail(std::format("unsupported result type in '{}'", head));
        const VT t = *ty;
        auto want = [&](VT x) {
            if (t != x) fail(std::format("{} produces {}, declared {}", op_name, vt_name(x), vt_name(t)));
        };
        auto nargs = [&](size_t n) {
            if (a.size() != n) fail(std::format("{} takes {} argument(s)", op_name, n));
        };
        Value out;
        out.ty = t;
        auto def = [&]() {
            out.vreg = newv(rc_of(t));
            return out.vreg;
        };
        // --- vector forms of the cross-ISA lowering
        if (cross_ && op_name.starts_with("splat<")) {
            nargs(1);
            Value v = get(a[0], t);
            bind(name, v);
            return;
        }
        if (cross_ && op_name == "load.vec<8>") {
            if (a.size() < 2 || a.size() > 3) fail(std::format("malformed '{}'", head));
            VT elem;
            POp addr = global_addr(a[0], a[1], elem);
            want(elem);
            ins(std::format("ld.global.{}", vt_ptx(elem)), {V(def()), addr}, true);
            bind(name, out);
            return;
        }
        if (cross_ && op_name == "mask.lt_f32") {
            nargs(2);
            want(VT::Bool);
            const Value x = get(a[0], VT::F32), y = get(a[1], VT::F32);
            ins("setp.lt.f32", {V(def()), op(x), op(y)}, true);
            bind(name, out);
            return;
        }
        if (cross_ && op_name == "select") {
            nargs(3);
            const Value m = get(a[0], VT::Bool), x = get(a[1], t), y = get(a[2], t);
            ins(std::format("selp.{}", vt_ptx(t)), {V(def()), op(x), op(y), V(reg(m))}, true);
            bind(name, out);
            return;
        }
        // --- constants
        if (op_name == "const.u64" || op_name == "const.i64" || op_name == "const.u32" || op_name == "const.i32") {
            nargs(1);
            const VT ct = op_name == "const.u64" ? VT::U64 : op_name == "const.i64" ? VT::I64 : op_name == "const.u32" ? VT::U32 : VT::I32;
            want(ct);
            const Value lit = get(a[0], ct);
            if (lit.vreg >= 0) fail(std::format("{} takes a literal", op_name));
            ins(std::format("mov.{}", vt_ptx(ct)), {V(def()), T(lit.imm)}, true);
            out.r = lit.r;
            bind(name, out);
            return;
        }
        if (op_name == "const.f32" || op_name == "const.f64") {
            nargs(1);
            const std::string s(trim(a[0]));
            if (op_name == "const.f32") {
                want(VT::F32);
                float f = 0;
                const auto r = std::from_chars(s.data(), s.data() + s.size(), f);
                if (r.ec != std::errc() || r.ptr != s.data() + s.size()) fail(std::format("bad f32 literal '{}'", s));
                ins("mov.f32", {V(def()), T(f32_hex(std::bit_cast<uint32_t>(f)))}, true);
            } else {
                want(VT::F64);
                double d = 0;
                const auto r = std::from_chars(s.data(), s.data() + s.size(), d);
                if (r.ec != std::errc() || r.ptr != s.data() + s.size()) fail(std::format("bad f64 literal '{}'", s));
                ins("mov.f64", {V(def()), T(f64_hex(std::bit_cast<uint64_t>(d)))}, true);
            }
            bind(name, out);
            return;
        }
        if (op_name == "const.bool") {
            nargs(1);
            want(VT::Bool);
            const std::string_view s = trim(a[0]);
            if (s != "true" && s != "false") fail(std::format("bad bool literal '{}'", s));
            ins(s == "true" ? "setp.eq.u32" : "setp.ne.u32", {V(def()), T("0"), T("0")}, true);
            bind(name, out);
            return;
        }
        // --- thread geometry
        static constexpr std::pair<std::string_view, std::string_view> kSp[] = {
            {"gpu.tid_x", "%tid.x"},   {"gpu.tid_y", "%tid.y"},   {"gpu.tid_z", "%tid.z"},   {"gpu.bid_x", "%ctaid.x"},
            {"gpu.bid_y", "%ctaid.y"}, {"gpu.bid_z", "%ctaid.z"}, {"gpu.bdim_x", "%ntid.x"},  {"gpu.bdim_y", "%ntid.y"},
            {"gpu.bdim_z", "%ntid.z"}, {"gpu.gdim_x", "%nctaid.x"}, {"gpu.gdim_y", "%nctaid.y"}};
        for (size_t k = 0; k < std::size(kSp); ++k) {
            if (kSp[k].first != op_name) continue;
            nargs(0);
            want(VT::U64);
            if (cross_) fail(std::format("{} in a cross-ISA lowering", op_name));
            const int r32 = newv(RC::R);
            ins("mov.u32", {V(r32), T(std::string(kSp[k].second))}, true);
            ins("cvt.u64.u32", {V(def()), V(r32)}, true);
            if (k < 3) out.r = Range::of(0, block_[k] - 1);
            else if (k >= 6 && k < 9) out.r = Range::exact(block_[k - 6]);
            else out.r = Range::of(0, 0x7FFFFFFF);
            bind(name, out);
            return;
        }
        // --- integer arithmetic
        if (op_name == "iadd" || op_name == "isub" || op_name == "imul") {
            nargs(2);
            if (!vt_int(t)) fail(std::format("{} on {}", op_name, vt_name(t)));
            const Value x = get(a[0], t), y = get(a[1], t);
            const std::string opc = op_name == "imul" ? std::format("mul.lo.{}", vt_ptx(t)) : std::format("{}.{}", op_name == "iadd" ? "add" : "sub", vt_ptx(t));
            ins(opc, {V(def()), op(x), op(y)}, true);
            if (x.r.known && y.r.known && !vt_signed(t)) {
                const uint64_t lim = vt_bytes(t) == 4 ? UINT32_MAX : UINT64_MAX;
                if (op_name == "iadd" && x.r.hi <= lim - y.r.hi) out.r = Range::of(x.r.lo + y.r.lo, x.r.hi + y.r.hi);
                if (op_name == "isub" && x.r.lo >= y.r.hi) out.r = Range::of(x.r.lo - y.r.hi, x.r.hi - y.r.lo);
                if (op_name == "imul" && (y.r.hi == 0 || x.r.hi <= lim / y.r.hi)) out.r = Range::of(x.r.lo * y.r.lo, x.r.hi * y.r.hi);
            }
            bind(name, out);
            return;
        }
        if (op_name == "bit.and" || op_name == "bit.or" || op_name == "bit.xor") {
            nargs(2);
            const Value x = get(a[0], t), y = get(a[1], t);
            const char* ty_s = t == VT::Bool ? "pred" : vt_bytes(t) == 8 ? "b64" : "b32";
            if (vt_float(t)) fail(std::format("{} on {}", op_name, vt_name(t)));
            ins(std::format("{}.{}", op_name.substr(4), ty_s), {V(def()), op(x), op(y)}, true);
            if (t != VT::Bool && x.r.known && y.r.known) {
                if (op_name == "bit.and") out.r = Range::of(0, std::min(x.r.hi, y.r.hi));
                else if (const uint64_t m = std::max(x.r.hi, y.r.hi); m < (uint64_t(1) << 62)) out.r = Range::of(0, std::bit_ceil(m + 1) - 1);
            }
            if (t == VT::Bool) {
                out.r = {};
            }
            bind(name, out);
            return;
        }
        if (op_name == "bit.shl" || op_name == "bit.shr") {
            nargs(2);
            if (!vt_int(t)) fail(std::format("{} on {}", op_name, vt_name(t)));
            const Value x = get(a[0], t);
            Value y = get(a[1], t);
            POp amount;
            if (y.vreg < 0) {
                const auto k = tcb_detail::parse_uint(y.imm);
                if (!k || *k >= vt_bytes(t) * 8) fail(std::format("{}: shift amount {} out of range", op_name, y.imm));
                amount = T(y.imm);
            } else if (vt_bytes(t) == 8) {
                const int s32 = newv(RC::R);
                ins("cvt.u32.u64", {V(s32), V(y.vreg)}, true);
                amount = V(s32);
            } else {
                amount = V(y.vreg);
            }
            const std::string opc = op_name == "bit.shl" ? std::format("shl.b{}", vt_bytes(t) * 8) : std::format("shr.{}", vt_ptx(t));
            ins(opc, {V(def()), op(x), amount}, true);
            if (x.r.known && y.vreg < 0 && !vt_signed(t)) {
                const unsigned k = unsigned(*tcb_detail::parse_uint(y.imm));
                if (op_name == "bit.shr") out.r = Range::of(x.r.lo >> k, x.r.hi >> k);
                else if (x.r.hi <= ((vt_bytes(t) == 4 ? uint64_t(UINT32_MAX) : UINT64_MAX) >> k)) out.r = Range::of(x.r.lo << k, x.r.hi << k);
            }
            bind(name, out);
            return;
        }
        if (op_name == "idx.rem" || op_name == "idx.align_down") {
            nargs(2);
            want(VT::U64);
            const Value x = get(a[0], VT::U64);
            const auto k = tcb_detail::parse_uint(a[1]);
            if (!k || *k == 0 || (*k & (*k - 1)) != 0) fail(std::format("{}: K must be a power of two", op_name));
            const uint64_t mask = op_name == "idx.rem" ? *k - 1 : ~(*k - 1);
            ins("and.b64", {V(def()), op(x), T(op_name == "idx.rem" ? std::to_string(mask) : std::to_string(int64_t(mask)))}, true);
            if (op_name == "idx.rem") out.r = Range::of(0, x.r.known ? std::min(x.r.hi, *k - 1) : *k - 1);
            else if (x.r.known) out.r = Range::of(0, x.r.hi);
            bind(name, out);
            return;
        }
        if (op_name == "udiv.checked" || op_name == "urem.checked") {
            nargs(3);
            if (t != VT::U64 && t != VT::U32) fail(std::format("{} on {}", op_name, vt_name(t)));
            const Value x = get(a[0], t), y = get(a[1], t), fb = get(a[2], t);
            const int z = newv(RC::P), safe = newv(rc_of(t)), q = newv(rc_of(t));
            ins(std::format("setp.eq.{}", vt_ptx(t)), {V(z), op(y), T("0")}, true);
            ins(std::format("selp.{}", vt_ptx(t)), {V(safe), T("1"), op(y), V(z)}, true);
            ins(std::format("{}.{}", op_name == "udiv.checked" ? "div" : "rem", vt_ptx(t)), {V(q), op(x), V(safe)}, true);
            ins(std::format("selp.{}", vt_ptx(t)), {V(def()), op(fb), V(q), V(z)}, true);
            if (x.r.known && fb.r.known) out.r = Range::of(0, std::max(x.r.hi, fb.r.hi));
            bind(name, out);
            return;
        }
        // --- comparisons / selection
        if (op_name.starts_with("cmp.")) {
            nargs(2);
            want(VT::Bool);
            const std::string c = op_name.substr(4);
            if (c != "eq" && c != "ne" && c != "lt" && c != "le" && c != "gt" && c != "ge") fail(std::format("unknown comparison {}", op_name));
            Value x, y;
            if (is_int_lit(trim(a[0]))) {
                y = get(a[1]);
                x = get(a[0], y.ty);
            } else {
                x = get(a[0]);
                y = get(a[1], x.ty);
            }
            if (x.ty == VT::Bool) fail("cmp on bool");
            ins(std::format("setp.{}.{}", c, vt_ptx(x.ty)), {V(def()), op(x), op(y)}, true);
            out.cmp_op = c;
            out.cmp_a = std::string(trim(a[0]));
            out.cmp_b = std::string(trim(a[1]));
            bind(name, out);
            return;
        }
        if (op_name == "select.scalar") {
            nargs(3);
            const Value c = get(a[0], VT::Bool), x = get(a[1], t), y = get(a[2], t);
            if (t == VT::Bool) fail("select.scalar of bool");
            ins(std::format("selp.{}", vt_ptx(t)), {V(def()), op(x), op(y), V(reg(c))}, true);
            out.r = hull(x.r, y.r);
            // min / max idiom: select(cmp.lt(a, b), a, b) == min(a, b)
            const std::string sa(trim(a[1])), sb(trim(a[2]));
            if ((c.cmp_op == "lt" || c.cmp_op == "le") && x.r.known && y.r.known && !vt_signed(t)) {
                if (c.cmp_a == sa && c.cmp_b == sb) out.r = Range::of(std::min(x.r.lo, y.r.lo), std::min(x.r.hi, y.r.hi));
            }
            if ((c.cmp_op == "lt" || c.cmp_op == "le") && !vt_signed(t) && c.cmp_a == sa && c.cmp_b == sb && !x.r.known && y.r.known) {
                out.r = Range::of(0, y.r.hi);  // min(a, b) <= b
            }
            bind(name, out);
            return;
        }
        // --- casts
        if (op_name.starts_with("cast.")) {
            nargs(1);
            struct CastRule {
                std::string_view name;
                VT from, to;
                const char* opc;
            };
            static constexpr CastRule kC[] = {
                {"cast.trunc<i32>", VT::U64, VT::I32, "cvt.u32.u64"},  {"cast.trunc<u32>", VT::U64, VT::U32, "cvt.u32.u64"},
                {"cast.zext<u64>", VT::U32, VT::U64, "cvt.u64.u32"},   {"cast.sext<i64>", VT::I32, VT::I64, "cvt.s64.s32"},
                {"cast.i32_to_f32", VT::I32, VT::F32, "cvt.rn.f32.s32"}, {"cast.u32_to_f32", VT::U32, VT::F32, "cvt.rn.f32.u32"},
                {"cast.u64_to_f32", VT::U64, VT::F32, "cvt.rn.f32.u64"}, {"cast.i32_to_f64", VT::I32, VT::F64, "cvt.rn.f64.s32"},
                {"cast.i64_to_f64", VT::I64, VT::F64, "cvt.rn.f64.s64"}, {"cast.f32_to_f64", VT::F32, VT::F64, "cvt.f64.f32"},
                {"cast.f64_to_f32", VT::F64, VT::F32, "cvt.rn.f32.f64"}, {"cast.f32_to_i32_trunc", VT::F32, VT::I32, "cvt.rzi.s32.f32"},
                {"cast.f32_to_u32_trunc", VT::F32, VT::U32, "cvt.rzi.u32.f32"}, {"cast.f64_to_i64_trunc", VT::F64, VT::I64, "cvt.rzi.s64.f64"},
                {"cast.u64_to_f64", VT::U64, VT::F64, "cvt.rn.f64.u64"}, {"cast.i64_to_f32", VT::I64, VT::F32, "cvt.rn.f32.s64"},
                {"cast.u32_to_f64", VT::U32, VT::F64, "cvt.rn.f64.u32"}, {"cast.f32_to_u64_trunc", VT::F32, VT::U64, "cvt.rzi.u64.f32"},
                {"cast.f64_to_u64_trunc", VT::F64, VT::U64, "cvt.rzi.u64.f64"},
                {"cast.bitcast_f32_to_u32", VT::F32, VT::U32, "mov.b32"}, {"cast.bitcast_u32_to_f32", VT::U32, VT::F32, "mov.b32"},
                {"cast.bitcast_f64_to_u64", VT::F64, VT::U64, "mov.b64"}, {"cast.bitcast_u64_to_f64", VT::U64, VT::F64, "mov.b64"}};
            for (const CastRule& r : kC) {
                if (r.name != op_name) continue;
                want(r.to);
                Value x = get(a[0]);
                if (x.ty != r.from && !(r.from == VT::U64 && x.ty == VT::I64)) fail(std::format("{} of a {} value", op_name, vt_name(x.ty)));
                ins(r.opc, {V(def()), V(reg(x))}, true);
                if (x.r.known && x.r.hi <= UINT32_MAX && (r.to == VT::U64 || r.to == VT::U32)) out.r = x.r;
                bind(name, out);
                return;
            }
            fail(std::format("unsupported cast {}", op_name));
        }
        // --- floating point
        static constexpr std::pair<std::string_view, std::string_view> kF2[] = {
            {"fadd", "add.rn"}, {"fsub", "sub.rn"}, {"fmul", "mul.rn"}, {"fdiv", "div.rn"}, {"fmin", "min"}, {"fmax", "max"}};
        for (const auto& [n, p] : kF2) {
            if (n != op_name) continue;
            nargs(2);
            if (!vt_float(t)) fail(std::format("{} on {}", op_name, vt_name(t)));
            const Value x = get(a[0], t), y = get(a[1], t);
            ins(std::format("{}.{}", p, vt_ptx(t)), {V(def()), op(x), op(y)}, true);
            bind(name, out);
            return;
        }
        if (op_name == "ffma") {
            nargs(3);
            if (!vt_float(t)) fail(std::format("ffma on {}", vt_name(t)));
            const Value x = get(a[0], t), y = get(a[1], t), z = get(a[2], t);
            ins(std::format("fma.rn.{}", vt_ptx(t)), {V(def()), op(x), op(y), op(z)}, true);
            bind(name, out);
            return;
        }
        if (op_name == "fsqrt" || op_name == "fabs" || op_name == "fneg") {
            nargs(1);
            if (!vt_float(t)) fail(std::format("{} on {}", op_name, vt_name(t)));
            const Value x = get(a[0], t);
            const std::string opc = op_name == "fsqrt" ? std::format("sqrt.rn.{}", vt_ptx(t)) : std::format("{}.{}", op_name.substr(1), vt_ptx(t));
            ins(opc, {V(def()), V(reg(x))}, true);
            bind(name, out);
            return;
        }
        if (op_name == "fexp.fast") {
            nargs(1);
            want(VT::F32);
            const Value x = get(a[0], VT::F32);
            out.vreg = exp_fast(reg(x));
            bind(name, out);
            return;
        }
        if (op_name == "flog.fast") {
            nargs(1);
            want(VT::F32);
            const Value x = get(a[0], VT::F32);
            out.vreg = log_fast(reg(x));
            bind(name, out);
            return;
        }
        // --- memory
        if (op_name.starts_with("load.scalar<")) {
            nargs(2);
            const auto et = parse_vt(op_name.substr(12, op_name.size() - 13), false);
            if (!et) fail(std::format("malformed '{}'", op_name));
            VT elem;
            POp addr = global_addr(a[0], a[1], elem);
            if (elem != *et) fail(std::format("{} on a region of {}", op_name, vt_name(elem)));
            want(elem);
            ins(std::format("ld.global.{}", vt_ptx(elem)), {V(def()), addr}, true);
            bind(name, out);
            return;
        }
        if (op_name.starts_with("shared.load<")) {
            nargs(2);
            if (cross_) fail("shared memory in a cross-ISA lowering");
            const auto et = parse_vt(op_name.substr(12, op_name.size() - 13), false);
            if (!et) fail(std::format("malformed '{}'", op_name));
            want(*et);
            POp addr = shared_addr(a[0], a[1], *et, "shared.load");
            ins(std::format("ld.shared.{}", vt_ptx(*et)), {V(def()), addr}, true);
            bind(name, out);
            return;
        }
        // --- warp collectives
        if (op_name == "gpu.warp_reduce_add" || op_name == "gpu.warp_reduce_max") {
            nargs(1);
            want(VT::F32);
            if (cross_) fail(std::format("{} in a cross-ISA lowering", op_name));
            const uint64_t threads = uint64_t(block_[0]) * block_[1] * block_[2];
            if (threads % 32 != 0) fail(std::format("{} needs whole warps (gpu.block threads {} is not a multiple of 32)", op_name, threads));
            int cur = reg(get(a[0], VT::F32));
            for (int offv : {16, 8, 4, 2, 1}) {
                const int other = newv(RC::F), next = newv(RC::F);
                ins("shfl.sync.bfly.b32", {V(other), V(cur), T(std::to_string(offv)), T("31"), T("-1")}, true);
                ins(op_name == "gpu.warp_reduce_add" ? "add.rn.f32" : "max.f32", {V(next), V(cur), V(other)}, true);
                cur = next;
            }
            out.vreg = cur;
            bind(name, out);
            return;
        }
        if (op_name == "gpu.shfl_xor" || op_name == "gpu.shfl_down") {
            nargs(2);
            if (t != VT::F32 && t != VT::U32 && t != VT::I32) {
                fail(std::format("{} requires 32-bit scalar type (f32/u32/i32), got {}", op_name, vt_name(t)));
            }
            if (cross_) fail(std::format("{} in a cross-ISA lowering", op_name));
            const uint64_t threads = uint64_t(block_[0]) * block_[1] * block_[2];
            if (threads % 32 != 0) fail(std::format("{} needs whole warps (gpu.block threads {} is not a multiple of 32)", op_name, threads));
            const int src_r = reg(get(a[0], t));
            POp delta_op;
            if (auto uimm = tcb_detail::parse_uint(trim(a[1])); uimm && *uimm <= 31) {
                delta_op = T(std::to_string(*uimm));
            } else {
                const Value dv = get(a[1]);
                if (dv.ty == VT::U32 || dv.ty == VT::I32) {
                    delta_op = op(dv);
                } else if (dv.ty == VT::U64 || dv.ty == VT::I64) {
                    const int d32 = newv(RC::R);
                    ins(dv.ty == VT::U64 ? "cvt.u32.u64" : "cvt.u32.s64", {V(d32), op(dv)}, true);
                    delta_op = V(d32);
                } else {
                    fail(std::format("{} lane delta must be integer, got {}", op_name, vt_name(dv.ty)));
                }
            }
            const char* sop = op_name == "gpu.shfl_xor" ? "shfl.sync.bfly.b32" : "shfl.sync.down.b32";
            ins(sop, {V(def()), V(src_r), delta_op, T("31"), T("-1")}, true);
            bind(name, out);
            return;
        }
        fail(std::format("gpu.unsupported_op: '{}' has no PTX lowering", op_name));
    }

    // ---------------------------------------------------------------- kernels
    void body_native() {
        const Directive* w = ir_.find("wave");
        detect_mma_reg_tiles(w->body);
        push_scope();
        stmts(w->body, nullptr);
        pop_scope();
        if (w->body.empty() || w->body.back().head != "wave.return_void") fail("a GPU kernel @wave ends in wave.return_void");
    }

    // canonical renaming of a statement list for the tail == body check
    static std::vector<std::string> canon(const std::vector<Stmt>& v, const std::string& idx_name, const std::set<std::string>& mask_names,
                                          bool tail) {
        std::map<std::string, std::string> local;
        std::vector<std::string> out;
        auto rn = [&](std::string a) {
            a = std::string(trim(a));
            if (a == idx_name) return std::string("@IDX");
            if (auto it = local.find(a); it != local.end()) return it->second;
            return a;
        };
        for (const Stmt& s : v) {
            const std::string_view h = s.head;
            if (h.starts_with("proof.") || h == "wave.return_void" || h == "fence.store()") continue;
            const auto [lhs, rhs] = split_def(h);
            const auto c = parse_call(rhs, false);
            if (!c || s.has_block) return {"<unsupported:" + std::string(h) + ">"};
            std::string opn = c->name;
            std::vector<std::string> args = c->args;
            if (tail && (opn == "idx.rem" || opn == "iota<8>" || opn == "mask.lt_u32")) continue;
            if (opn == "load.masked<8>" || opn == "load.vec<8>") {
                opn = "LOAD";
                args.resize(std::min<size_t>(args.size(), 2));
            } else if (opn == "store.masked<8>") {
                opn = "STORE";
                if (args.size() == 4) args = {args[0], args[1], args[3]};
            } else if (opn == "store.vec<8>" || opn == "store.vec_nt<8>") {
                opn = "STORE";
                args.resize(std::min<size_t>(args.size(), 3));
            }
            std::string line = opn + "(";
            for (size_t k = 0; k < args.size(); ++k) {
                if (mask_names.contains(std::string(trim(args[k])))) return {"<mask operand in " + std::string(h) + ">"};
                line += (k ? "," : "") + rn(args[k]);
            }
            line += ")";
            if (!lhs.empty()) {
                const size_t colon = lhs.find(':');
                const std::string n = lhs.substr(0, colon);
                const std::string id = std::format("#{}", local.size());
                local[n] = id;
                line = id + ":" + lhs.substr(colon + 1) + "=" + line;
            }
            out.push_back(line);
        }
        return out;
    }

    void body_cross(PtxBuildResult& R) {
        cross_ = true;
        const Directive* w = ir_.find("wave");
        const std::vector<Stmt>& b = w->body;
        size_t loop_at = b.size();
        for (size_t i = 0; i < b.size(); ++i) {
            if (b[i].head.starts_with("wave.for ")) {
                if (loop_at != b.size()) fail("cross-ISA: more than one top-level wave.for (only 1D-parallel units lower to a 1D grid)");
                loop_at = i;
            } else if (b[i].has_block) {
                fail(std::format("cross-ISA: '{}' (only prologue + one wave.for + masked tail lowers to a 1D grid)", b[i].head));
            }
        }
        if (loop_at == b.size()) fail("cross-ISA: no top-level wave.for");
        const Stmt& L = b[loop_at];
        // wave.for %i = 0 to %nW step W [unroll(k)]
        std::string_view h = std::string_view(L.head).substr(9);
        const size_t eq = h.find(" = "), to = h.find(" to "), st = h.find(" step ");
        if (eq == std::string_view::npos || to == std::string_view::npos || st == std::string_view::npos) fail("cross-ISA: malformed wave.for");
        const std::string iv(trim(h.substr(0, eq)));
        if (trim(h.substr(eq + 3, to - eq - 3)) != "0") fail("cross-ISA: the parallel loop must start at 0");
        const std::string nw(trim(h.substr(to + 4, st - to - 4)));
        std::string_view rest = trim(h.substr(st + 6));
        const size_t sp = rest.find(' ');
        const auto W = tcb_detail::parse_uint(rest.substr(0, sp));
        if (!W || *W == 0) fail("cross-ISA: bad step");
        if (sp != std::string_view::npos) {
            const std::string_view more = trim(rest.substr(sp));
            if (!(more.starts_with("unroll(") && more.ends_with(")"))) fail("cross-ISA: the parallel loop carries no iter(...) values (it must be a map)");
        }
        // %nW = idx.align_down(X, W)
        std::string bound;
        for (size_t i = 0; i < loop_at; ++i) {
            const auto [lhs, rhs] = split_def(b[i].head);
            if (lhs.substr(0, lhs.find(':')) != nw) continue;
            const auto c = parse_call(rhs, false);
            if (!c || c->name != "idx.align_down" || c->args.size() != 2 || tcb_detail::parse_uint(c->args[1]) != W) {
                fail(std::format("cross-ISA: {} must be idx.align_down(X, {})", nw, *W));
            }
            bound = c->args[0];
        }
        if (bound.empty()) fail(std::format("cross-ISA: loop bound {} is not idx.align_down(X, W) of the prologue", nw));
        const auto bp = params_.find(bound);
        if (bp == params_.end() || bp->second.kind != PtxParamInfo::Kind::U64) fail(std::format("cross-ISA: the element count {} must be a u64 parameter", bound));
        // the masked tail must be the loop body at index %nW, statement for statement
        std::vector<Stmt> tail(b.begin() + std::ptrdiff_t(loop_at) + 1, b.end());
        std::set<std::string> masks;
        for (const Stmt& s : tail) {
            const auto [lhs, rhs] = split_def(s.head);
            const auto c = parse_call(rhs, false);
            if (!lhs.empty() && c && (c->name == "idx.rem" || c->name == "iota<8>" || c->name == "mask.lt_u32")) masks.insert(lhs.substr(0, lhs.find(':')));
        }
        const auto cb = canon(L.body, iv, {}, false), ct = canon(tail, nw, masks, true);
        if (cb != ct) {
            size_t k = 0;
            while (k < cb.size() && k < ct.size() && cb[k] == ct[k]) ++k;
            fail(std::format("cross-ISA: the masked tail is not the loop body at index {} (statement {}: body '{}' vs tail '{}')", nw, k,
                             k < cb.size() ? cb[k] : "<end>", k < ct.size() ? ct[k] : "<end>"));
        }
        // gid = ctaid.x * BLOCK + tid.x ; if (gid >= X) return
        push_scope();
        cur_src_ = std::format("{} (cross-ISA: gid = ctaid.x * {} + tid.x, guard gid < {})", L.head, block_[0], bound);
        const int tid = newv(RC::R), cta = newv(RC::R), g = newv(RC::RD), p = newv(RC::P);
        ins("mov.u32", {V(tid), T("%tid.x")}, true);
        ins("mov.u32", {V(cta), T("%ctaid.x")}, true);
        ins("mul.wide.u32", {V(g), V(cta), T(std::to_string(block_[0]))}, true);
        const int t64 = newv(RC::RD), gid = newv(RC::RD);
        ins("cvt.u64.u32", {V(t64), V(tid)}, true);
        ins("add.u64", {V(gid), V(g), V(t64)}, true);
        const Value n = get(bound, VT::U64);
        ins("setp.ge.u64", {V(p), V(gid), op(n)}, true);
        const int lexit = label();
        bra(lexit, p, false);
        for (size_t i = 0; i < loop_at; ++i) {
            if (b[i].head.starts_with("proof.")) continue;
            cur_src_ = b[i].head;
            simple(b[i].head);
        }
        Value gv;
        gv.ty = VT::U64;
        gv.vreg = gid;
        push_scope();
        bind(iv, gv);
        for (const Stmt& s : L.body) {
            if (s.head.starts_with("proof.")) continue;
            if (s.has_block) fail(std::format("cross-ISA: nested block '{}' in the parallel loop", s.head));
            cur_src_ = s.head;
            simple(s.head);
        }
        pop_scope();
        place(lexit);
        pop_scope();
        PtxGridExpr gx;
        gx.k = PtxGridExpr::K::CeilDiv;
        gx.param = bp->second.index;
        gx.value = block_[0];
        gx.text = std::format("ceil_div({}, {})", bound, block_[0]);
        R.grid = {gx, PtxGridExpr{}, PtxGridExpr{}};
        R.grid[1].text = R.grid[2].text = "1";
        R.lowering = std::format("cross-ISA 1D: wave.for {} = 0 to {} step {} -> gid = ctaid.x * {} + tid.x, guard gid < {} (masked tail == body, checked)", iv,
                                 nw, *W, block_[0], bound);
    }

    // ---------------------------------------------------------------- register allocation + printing
    static constexpr const char* kPrefix[5] = {"%p", "%r", "%rd", "%f", "%fd"};
    static constexpr const char* kDecl[5] = {".pred", ".b32", ".b64", ".f32", ".f64"};

    std::vector<int> allocate(std::vector<PInst>& all) {
        const size_t nv = vregs_.size();
        std::vector<int64_t> first(nv, -1), last(nv, -1);
        std::map<int, int64_t> label_pos;
        for (size_t i = 0; i < all.size(); ++i) {
            const PInst& p = all[i];
            if (p.label >= 0) {
                label_pos[p.label] = int64_t(i);
                continue;
            }
            auto touch = [&](int v) {
                if (v < 0) return;
                if (first[size_t(v)] < 0) first[size_t(v)] = int64_t(i);
                last[size_t(v)] = int64_t(i);
            };
            touch(p.guard);
            for (const POp& o : p.ops) {
                if (o.k == POp::K::V) touch(o.v);
            }
        }
        // back edges: a value live across a loop occupies its register for the whole loop
        std::vector<std::pair<int64_t, int64_t>> loops;
        for (size_t i = 0; i < all.size(); ++i) {
            const PInst& p = all[i];
            if (p.label >= 0 || p.opc != "bra") continue;
            const int64_t t = label_pos.at(p.ops[0].v);
            if (t <= int64_t(i)) loops.emplace_back(t, int64_t(i));
        }
        bool changed = true;
        while (changed) {
            changed = false;
            for (const auto& [ls, le] : loops) {
                for (size_t v = 0; v < nv; ++v) {
                    if (first[v] < 0) continue;
                    const bool overlap = first[v] <= le && last[v] >= ls;
                    const bool inside = first[v] >= ls && last[v] <= le;
                    if (overlap && !inside) {
                        const int64_t f = std::min(first[v], ls), l = std::max(last[v], le);
                        if (f != first[v] || l != last[v]) {
                            first[v] = f;
                            last[v] = l;
                            changed = true;
                        }
                    }
                }
            }
        }
        std::vector<int> order;
        for (size_t v = 0; v < nv; ++v) {
            if (first[v] >= 0) order.push_back(int(v));
        }
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return first[size_t(x)] < first[size_t(y)]; });
        std::vector<int> phys(nv, -1);
        std::array<std::vector<int64_t>, 5> busy_until;  // per class, per physical register: last position
        for (int v : order) {
            const size_t c = size_t(vregs_[size_t(v)]);
            auto& regs = busy_until[c];
            int pick = -1;
            for (size_t k = 0; k < regs.size(); ++k) {
                if (regs[k] < first[size_t(v)]) {
                    pick = int(k);
                    break;
                }
            }
            if (pick < 0) {
                pick = int(regs.size());
                regs.push_back(-1);
            }
            regs[size_t(pick)] = last[size_t(v)];
            phys[size_t(v)] = pick;
        }
        for (size_t c = 0; c < 5; ++c) class_count_[c] = uint32_t(busy_until[c].size());
        return phys;
    }

    std::string print(const PtxBuildResult& R) {
        std::vector<PInst> all = std::move(prologue_);
        for (PInst& p : code_) all.push_back(std::move(p));
        PInst ret;
        ret.opc = "ret";
        ret.src = "(exit) wave.return_void";
        all.push_back(std::move(ret));
        const std::vector<int> phys = allocate(all);
        auto reg_name = [&](int v) { return std::format("{}{}", kPrefix[size_t(vregs_[size_t(v)])], phys[size_t(v)]); };
        auto opnd = [&](const POp& o) {
            std::string s;
            if (o.k == POp::K::V) s = reg_name(o.v);
            else if (o.k == POp::K::Label) s = std::format("$L__jot_{}", o.v);
            else s = o.text;
            if (!o.mem) return s;
            if (o.off > 0) return std::format("[{}+{}]", s, o.off);
            if (o.off < 0) return std::format("[{}-{}]", s, -o.off);
            return std::format("[{}]", s);
        };
        std::string out;
        out += std::format("//\n// jot Phase 4.2 PTX backend: unit {} ({})\n//\n", R.unit, R.gpu_native ? "gpu-native @wave" : "cross-ISA 1D lowering");
        out += std::format(".version {}\n.target {}\n.address_size 64\n\n", R.ptx_version, R.sm);
        out += std::format(".visible .entry {}(\n", R.entry);
        for (size_t k = 0; k < pinfo_.size(); ++k) {
            out += std::format("\t.param {} jot_{}_param_{}{}\n", pinfo_[k].ptx_type, unit_, pinfo_[k].name, k + 1 < pinfo_.size() ? "," : "");
        }
        out += std::format(")\n.maxntid {}, {}, {}\n{{\n", block_[0], block_[1], block_[2]);
        for (size_t c = 0; c < 5; ++c) {
            if (class_count_[c]) out += std::format("\t.reg {} {}<{}>;\n", kDecl[c], kPrefix[c], class_count_[c]);
        }
        for (const std::string& n : tile_order_) {
            const Tile& t = tiles_.at(n);
            out += std::format("\t.shared .align {} .{} {}[{}];\n", vt_bytes(t.ty), vt_ptx(t.ty), n, t.count);
        }
        out += "\n";
        uint32_t ln = uint32_t(std::count(out.begin(), out.end(), '\n'));  // lines printed so far
        for (const PInst& p : all) {
            ++ln;
            if (p.label >= 0) {
                out += std::format("$L__jot_{}:\n", p.label);
                continue;
            }
            std::string line = "\t";
            if (p.guard >= 0) line += std::format("@{}{} ", p.guard_neg ? "!" : "", reg_name(p.guard));
            line += p.opc;
            if (p.opc.starts_with("mma.sync.") && p.ops.size() == 14) {
                line += std::format(" {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}}",
                                    opnd(p.ops[0]), opnd(p.ops[1]), opnd(p.ops[2]), opnd(p.ops[3]),
                                    opnd(p.ops[4]), opnd(p.ops[5]), opnd(p.ops[6]), opnd(p.ops[7]),
                                    opnd(p.ops[8]), opnd(p.ops[9]),
                                    opnd(p.ops[10]), opnd(p.ops[11]), opnd(p.ops[12]), opnd(p.ops[13]));
            } else {
                for (size_t k = 0; k < p.ops.size(); ++k) line += (k ? ", " : " ") + opnd(p.ops[k]);
            }
            prov_.push_back({ln, line.substr(1), p.src});
            line += ";\n";
            out += line;
        }
        out += "}\n";
        return out;
    }
};

}  // namespace ptxc

// Compiles a unit to PTX and certifies it with the independent JOT-PTX-CERT/1 TCB. Fails closed: a TCB rejection is an
// error carrying every diagnostic, and no PTX is returned; `rejected` (optional) receives the structured diagnostics of
// that refused certificate.
inline std::expected<PtxBuildResult, std::string> compile_ptx_unit(const UnitIR& ir, const PtxBuildOptions& opt = {},
                                                                   std::vector<Diagnostic>* rejected = nullptr) {
    PtxBuildResult R;
    try {
        R = ptxc::Emitter(ir, opt).run();
    } catch (const ptxc::CompileError& e) {
        return std::unexpected(std::string(e.what()));
    }
    auto pol = ptx_policy_for_unit(ir);
    if (!pol) return std::unexpected("gpu.bad_contract: " + pol.error());
    R.policy = *pol;
    R.ir_root = pol->ir_root;
    R.cert = verify_ptx_kernel(R.ptx, R.policy);
    if (!R.cert.verified) {
        std::string why = std::format("{} REJECTED the emitted PTX:", kPtxCertSchema);
        for (const Diagnostic& d : R.cert.diagnostics) why += std::format(" [{} {}: {}]", d.code, d.where, d.message);
        if (rejected != nullptr) *rejected = R.cert.diagnostics;
        return std::unexpected(why);
    }
    return R;
}

// ---- tooling: region sizes + deterministic emulator smoke runs (CLI verify / view / bench) -------------------------

// Evaluates a region element-count expression of the @axiom signature ("M*K", "2*N", "8", "(N + 1) * 4") over u64
// parameter values: + - * / with parentheses, unsigned, overflow / underflow / division by zero -> nullopt.
inline std::optional<uint64_t> ptx_eval_count(std::string_view e, const std::map<std::string, uint64_t, std::less<>>& vals) {
    size_t i = 0;
    auto ws = [&] {
        while (i < e.size() && (e[i] == ' ' || e[i] == '\t')) ++i;
    };
    std::function<std::optional<uint64_t>()> expr;
    auto factor = [&]() -> std::optional<uint64_t> {
        ws();
        if (i >= e.size()) return std::nullopt;
        if (e[i] == '(') {
            ++i;
            auto v = expr();
            ws();
            if (!v || i >= e.size() || e[i] != ')') return std::nullopt;
            ++i;
            return v;
        }
        const size_t b = i;
        if (e[i] >= '0' && e[i] <= '9') {
            while (i < e.size() && e[i] >= '0' && e[i] <= '9') ++i;
            uint64_t v = 0;
            const auto r = std::from_chars(e.data() + b, e.data() + i, v);
            if (r.ec != std::errc()) return std::nullopt;
            return v;
        }
        while (i < e.size() && (std::isalnum(static_cast<unsigned char>(e[i])) || e[i] == '_')) ++i;
        if (b == i) return std::nullopt;
        const auto it = vals.find(e.substr(b, i - b));
        if (it == vals.end()) return std::nullopt;
        return it->second;
    };
    auto term = [&]() -> std::optional<uint64_t> {
        auto v = factor();
        for (;;) {
            ws();
            if (!v || i >= e.size() || (e[i] != '*' && e[i] != '/')) return v;
            const char op = e[i++];
            const auto r = factor();
            if (!r) return std::nullopt;
            if (op == '*') {
                if (*r != 0 && *v > UINT64_MAX / *r) return std::nullopt;
                v = *v * *r;
            } else {
                if (*r == 0) return std::nullopt;
                v = *v / *r;
            }
        }
    };
    expr = [&]() -> std::optional<uint64_t> {
        auto v = term();
        for (;;) {
            ws();
            if (!v || i >= e.size() || (e[i] != '+' && e[i] != '-')) return v;
            const char op = e[i++];
            const auto r = term();
            if (!r) return std::nullopt;
            if (op == '+') {
                if (*v > UINT64_MAX - *r) return std::nullopt;
                v = *v + *r;
            } else {
                if (*v < *r) return std::nullopt;
                v = *v - *r;
            }
        }
    };
    auto v = expr();
    ws();
    if (i != e.size()) return std::nullopt;
    return v;
}

// One deterministic emulator run of a certified build: every u64 parameter = min(scalar, proof.size bound), floats 0.5,
// region contents from a fixed SplitMix64 stream (f32 / f64 in [-1, 1), integers 0), writable regions checksummed.
struct PtxSmokeRun {
    uint64_t scalar = 0;
    std::map<std::string, uint64_t, std::less<>> values;  // the u64 parameter values used
    PtxLaunchDims launch{};
    PtxEmuResult emu{};
    uint64_t checksum = 0;  // FNV-1a 64 over the writable regions after the run
    std::string error;      // argument construction / launch-shape failure (emu not run)
    bool ok() const { return error.empty() && emu.ok; }
};

inline PtxSmokeRun ptx_emulator_smoke(const PtxBuildResult& b, const UnitIR& ir, uint64_t scalar, uint64_t max_region_elems = uint64_t(1) << 22) {
    PtxSmokeRun run;
    run.scalar = scalar;
    for (const PtxParamInfo& p : b.params) {
        if (p.kind == PtxParamInfo::Kind::U64) {
            uint64_t v = scalar;
            if (auto bound = tcb_detail::axiom_size_bound(ir, p.name)) v = std::min(v, *bound);
            run.values[p.name] = v;
        }
    }
    uint64_t rng = 0x243F6A8885A308D3ull;
    auto next = [&] {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };
    std::vector<std::vector<uint8_t>> store(b.params.size());
    std::vector<PtxEmuArg> args;
    for (size_t k = 0; k < b.params.size(); ++k) {
        const PtxParamInfo& p = b.params[k];
        using K = PtxParamInfo::Kind;
        switch (p.kind) {
            case K::U64: args.push_back(PtxEmuArg::u64(run.values[p.name])); break;
            case K::I64: args.push_back(PtxEmuArg::s64(int64_t(scalar))); break;
            case K::U32: args.push_back(PtxEmuArg::u32(uint32_t(scalar))); break;
            case K::I32: args.push_back(PtxEmuArg::s32(int32_t(scalar))); break;
            case K::F32: args.push_back(PtxEmuArg::f32(0.5f)); break;
            case K::F64: args.push_back(PtxEmuArg::f64(0.5)); break;
            case K::Region:
            case K::RegionMut: {
                const auto n = ptx_eval_count(p.count, run.values);
                if (!n) {
                    run.error = std::format("region {}: cannot evaluate element count '{}'", p.name, p.count);
                    return run;
                }
                if (*n > max_region_elems) {
                    run.error = std::format("region {}: {} elements exceed the smoke limit {}", p.name, *n, max_region_elems);
                    return run;
                }
                const size_t esz = p.elem == "f64" || p.elem == "u64" || p.elem == "i64" ? 8 : 4;
                std::vector<uint8_t>& buf = store[k];
                buf.assign(size_t(*n) * esz, 0);
                for (size_t e = 0; e < size_t(*n); ++e) {
                    const double u = double(next() >> 11) * 0x1.0p-53 * 2.0 - 1.0;  // [-1, 1)
                    if (p.elem == "f32") {
                        const float f = float(u);
                        std::memcpy(buf.data() + e * 4, &f, 4);
                    } else if (p.elem == "f64") {
                        std::memcpy(buf.data() + e * 8, &u, 8);
                    }
                }
                if (p.kind == K::RegionMut) args.push_back(PtxEmuArg::region(std::span<uint8_t>(buf)));
                else args.push_back(PtxEmuArg::region(std::span<const uint8_t>(buf)));
                break;
            }
        }
    }
    auto L = ptx_launch_dims(b, std::span<const PtxEmuArg>(args));
    if (!L) {
        run.error = L.error();
        return run;
    }
    run.launch = *L;
    run.emu = emulate_ptx_grid(b.cert, b.ptx, *L, std::span<const PtxEmuArg>(args));
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t k = 0; k < b.params.size(); ++k) {
        if (b.params[k].kind != PtxParamInfo::Kind::RegionMut) continue;
        for (uint8_t x : store[k]) h = (h ^ x) * 0x100000001B3ull;
    }
    run.checksum = h;
    return run;
}

}  // namespace jot
