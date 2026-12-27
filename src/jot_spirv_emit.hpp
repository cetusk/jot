// jot_spirv_emit.hpp -- v0.1.4 Zero-LLVM SPIR-V 1.3 Compute Backend + Independent Minimal TCB (JOT-SPIRV-CERT/1)
//                       + Deterministic CPU Workgroup Emulator (namespace jot::spirv)
//
// Untrusted Generator x Trusted Verifier:
//   * emit_spirv_compute(ir)               -- untrusted @wave -> binary SPIR-V 1.3 word stream (0x07230203)
//   * verify_spirv_kernel(words, policy)   -- independent Minimal TCB (JOT-SPIRV-CERT/1) parsing raw uint32_t words
//   * emulate_spirv_compute(words, g, buf) -- deterministic CPU SPIR-V 1.3 workgroup/invocation interpreter
//
// Zero external tools (no glslang, no spirv-tools, no Vulkan SDK headers required at compile time).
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
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace jot::spirv {

inline constexpr std::string_view kSpirvCertSchema = "JOT-SPIRV-CERT/1";
inline constexpr uint32_t kSpirvMagic = 0x07230203u;
inline constexpr uint32_t kSpirvVersion13 = 0x00010300u;
inline constexpr uint32_t kSpirvGeneratorJot = 0x4A4F5401u;
inline constexpr uint32_t kSpirvMaxLocalSize = 1024u;

// Core SPIR-V 1.3 Opcodes (Khronos SPIR-V Unified Spec 1.3)
enum Op : uint16_t {
    OpNop = 0,
    OpExtInstImport = 11,
    OpExtInst = 12,
    OpMemoryModel = 14,
    OpEntryPoint = 15,
    OpExecutionMode = 16,
    OpCapability = 17,
    OpTypeVoid = 19,
    OpTypeBool = 20,
    OpTypeInt = 21,
    OpTypeFloat = 22,
    OpTypeVector = 23,
    OpTypeRuntimeArray = 29,
    OpTypeStruct = 30,
    OpTypePointer = 32,
    OpTypeFunction = 33,
    OpConstant = 43,
    OpFunction = 54,
    OpFunctionEnd = 56,
    OpVariable = 59,
    OpLoad = 61,
    OpStore = 62,
    OpAccessChain = 65,
    OpDecorate = 71,
    OpMemberDecorate = 72,
    OpCompositeExtract = 81,
    OpConvertFToU = 109,
    OpConvertFToS = 110,
    OpConvertSToF = 111,
    OpConvertUToF = 112,
    OpBitcast = 124,
    OpFNegate = 127,
    OpIAdd = 128,
    OpFAdd = 129,
    OpISub = 130,
    OpFSub = 131,
    OpIMul = 132,
    OpFMul = 133,
    OpUDiv = 134,
    OpFDiv = 136,
    OpUMod = 137,
    OpSelect = 169,
    OpIEqual = 170,
    OpINotEqual = 171,
    OpUGreaterThan = 172,
    OpUGreaterThanEqual = 174,
    OpULessThan = 176,
    OpULessThanEqual = 178,
    OpFOrdEqual = 180,
    OpFOrdNotEqual = 182,
    OpFOrdLessThan = 184,
    OpFOrdGreaterThan = 186,
    OpFOrdLessThanEqual = 188,
    OpFOrdGreaterThanEqual = 190,
    OpShiftRightLogical = 194,
    OpShiftLeftLogical = 196,
    OpBitwiseOr = 197,
    OpBitwiseXor = 198,
    OpBitwiseAnd = 199,
    OpControlBarrier = 224,
    OpSelectionMerge = 247,
    OpLabel = 248,
    OpBranch = 249,
    OpBranchConditional = 250,
    OpReturn = 253,
};

// SPIR-V constants
inline constexpr uint32_t kCapShader = 1;
inline constexpr uint32_t kAddrLogical = 0;
inline constexpr uint32_t kMemGLSL450 = 1;
inline constexpr uint32_t kExecModelGLCompute = 5;
inline constexpr uint32_t kExecModeLocalSize = 17;
inline constexpr uint32_t kStorageInput = 1;
inline constexpr uint32_t kStorageFunction = 7;
inline constexpr uint32_t kStorageStorageBuffer = 12;
inline constexpr uint32_t kDecBlock = 2;
inline constexpr uint32_t kDecArrayStride = 6;
inline constexpr uint32_t kDecBuiltIn = 11;
inline constexpr uint32_t kDecBinding = 33;
inline constexpr uint32_t kDecDescriptorSet = 34;
inline constexpr uint32_t kDecOffset = 35;
inline constexpr uint32_t kBuiltInWorkgroupId = 26;
inline constexpr uint32_t kBuiltInLocalInvocationId = 27;
inline constexpr uint32_t kBuiltInGlobalInvocationId = 28;
inline constexpr uint32_t kGlslSqrt = 31;
inline constexpr uint32_t kGlslFMax = 40;
inline constexpr uint32_t kGlslFMin = 37;
inline constexpr uint32_t kGlslFAbs = 4;

struct SpirvPolicy {
    std::string unit;
    uint32_t max_local_size = kSpirvMaxLocalSize;
    uint32_t max_words = 65536;
    Digest ir_root{};
};

struct SpirvCertificate {
    std::string schema = std::string(kSpirvCertSchema);
    std::string unit;
    std::string entry;
    bool verified = false;
    uint32_t version = 0;
    uint32_t bound = 0;
    uint32_t word_count = 0;
    uint32_t inst_count = 0;
    uint32_t barrier_count = 0;
    uint32_t binding_count = 0;
    std::array<uint32_t, 3> local_size{0, 0, 0};
    Digest ir_root{};
    Digest sha256_spv{};
    Digest cert_digest{};
    std::vector<Diagnostic> diagnostics;
};

// =====================================================================================
// Independent Minimal TCB: JOT-SPIRV-CERT/1 (parses raw uint32_t SPIR-V binary words)
// =====================================================================================
inline SpirvCertificate verify_spirv_kernel(std::span<const uint32_t> words, const SpirvPolicy& pol) {
    SpirvCertificate C;
    C.unit = pol.unit;
    C.ir_root = pol.ir_root;
    C.word_count = uint32_t(words.size());
    auto bad = [&](const char* code, std::string where, std::string msg) {
        C.diagnostics.push_back(Diagnostic{code, std::move(where), std::move(msg)});
    };
    if (words.size() < 5 || words.size() > pol.max_words) {
        bad("spv.bad_header", "header", std::format("SPIR-V word count {} out of range [5, {}]", words.size(), pol.max_words));
        return C;
    }
    if (words[0] != kSpirvMagic) bad("spv.bad_header", "header", "invalid SPIR-V magic (expected 0x07230203)");
    C.version = words[1];
    if (C.version < 0x00010000u || C.version > 0x00010600u) bad("spv.bad_header", "header", "unsupported SPIR-V version");
    C.bound = words[3];
    if (C.bound == 0 || C.bound > 65536u) bad("spv.bad_header", "header", "invalid SPIR-V ID bound");
    if (words[4] != 0) bad("spv.bad_header", "header", "non-zero reserved schema word");

    bool has_shader_cap = false, has_mem_model = false, has_entry = false, has_local_size = false;
    uint32_t fn_count = 0;
    bool in_fn = false;
    std::vector<uint8_t> defined(C.bound, 0);
    std::set<uint32_t> bindings;

    auto is_whitelisted = [](uint16_t op) -> bool {
        switch (op) {
            case OpNop: case OpExtInstImport: case OpExtInst: case OpMemoryModel: case OpEntryPoint: case OpExecutionMode:
            case OpCapability: case OpTypeVoid: case OpTypeBool: case OpTypeInt: case OpTypeFloat: case OpTypeVector:
            case OpTypeRuntimeArray: case OpTypeStruct: case OpTypePointer: case OpTypeFunction: case OpConstant:
            case OpFunction: case OpFunctionEnd: case OpVariable: case OpLoad: case OpStore: case OpAccessChain:
            case OpDecorate: case OpMemberDecorate: case OpCompositeExtract: case OpConvertFToU: case OpConvertFToS:
            case OpConvertSToF: case OpConvertUToF: case OpBitcast: case OpFNegate: case OpIAdd: case OpFAdd:
            case OpISub: case OpFSub: case OpIMul: case OpFMul: case OpUDiv: case OpFDiv: case OpUMod: case OpSelect:
            case OpIEqual: case OpINotEqual: case OpUGreaterThan: case OpUGreaterThanEqual: case OpULessThan:
            case OpULessThanEqual: case OpFOrdEqual: case OpFOrdNotEqual: case OpFOrdLessThan: case OpFOrdGreaterThan:
            case OpFOrdLessThanEqual: case OpFOrdGreaterThanEqual: case OpShiftRightLogical: case OpShiftLeftLogical:
            case OpBitwiseOr: case OpBitwiseXor: case OpBitwiseAnd: case OpControlBarrier: case OpSelectionMerge:
            case OpLabel: case OpBranch: case OpBranchConditional: case OpReturn:
                return true;
            default:
                return false;
        }
    };
    auto result_id_slot = [](uint16_t op) -> int {
        switch (op) {
            case OpExtInstImport: case OpTypeVoid: case OpTypeBool: case OpTypeInt: case OpTypeFloat: case OpTypeVector:
            case OpTypeRuntimeArray: case OpTypeStruct: case OpTypePointer: case OpTypeFunction: case OpLabel:
                return 1;
            case OpExtInst: case OpConstant: case OpFunction: case OpVariable: case OpLoad: case OpAccessChain:
            case OpCompositeExtract: case OpConvertFToU: case OpConvertFToS: case OpConvertSToF: case OpConvertUToF:
            case OpBitcast: case OpFNegate: case OpIAdd: case OpFAdd: case OpISub: case OpFSub: case OpIMul: case OpFMul:
            case OpUDiv: case OpFDiv: case OpUMod: case OpSelect: case OpIEqual: case OpINotEqual: case OpUGreaterThan:
            case OpUGreaterThanEqual: case OpULessThan: case OpULessThanEqual: case OpFOrdEqual: case OpFOrdNotEqual:
            case OpFOrdLessThan: case OpFOrdGreaterThan: case OpFOrdLessThanEqual: case OpFOrdGreaterThanEqual:
            case OpShiftRightLogical: case OpShiftLeftLogical: case OpBitwiseOr: case OpBitwiseXor: case OpBitwiseAnd:
                return 2;
            default:
                return -1;
        }
    };

    size_t pc = 5;
    while (pc < words.size()) {
        const uint32_t w0 = words[pc];
        const uint16_t wc = uint16_t(w0 >> 16);
        const uint16_t op = uint16_t(w0 & 0xFFFFu);
        if (wc == 0 || pc + wc > words.size()) {
            bad("spv.truncated", std::format("word {}", pc), "instruction extends past SPIR-V stream");
            break;
        }
        ++C.inst_count;
        if (!is_whitelisted(op)) {
            bad("spv.illegal_opcode", std::format("word {}", pc), std::format("opcode {} is outside JOT-SPIRV-CERT/1 whitelist", op));
        }
        const int rslot = result_id_slot(op);
        if (rslot > 0 && size_t(rslot) < wc) {
            const uint32_t rid = words[pc + size_t(rslot)];
            if (rid == 0 || rid >= C.bound) {
                bad("spv.bad_id", std::format("word {}", pc), std::format("result ID %{} out of [1, {})", rid, C.bound));
            } else if (defined[rid] != 0) {
                bad("spv.dup_id", std::format("word {}", pc), std::format("SSA result ID %{} defined twice", rid));
            } else {
                defined[rid] = 1;
            }
        }
        if (op == OpCapability && wc >= 2 && words[pc + 1] == kCapShader) has_shader_cap = true;
        if (op == OpMemoryModel && wc >= 3) {
            if (words[pc + 1] != kAddrLogical || words[pc + 2] != kMemGLSL450) {
                bad("spv.bad_memory_model", std::format("word {}", pc), "must be Logical GLSL450 (zero physical pointer hazards)");
            } else {
                has_mem_model = true;
            }
        }
        if (op == OpEntryPoint && wc >= 4) {
            if (words[pc + 1] != kExecModelGLCompute) bad("spv.bad_entry", std::format("word {}", pc), "only GLCompute entry points accepted");
            std::string ename;
            for (size_t k = 3; k < wc; ++k) {
                uint32_t cw = words[pc + k];
                bool end = false;
                for (int b = 0; b < 4; ++b) {
                    char ch = char((cw >> (8 * b)) & 0xFFu);
                    if (ch == '\0') { end = true; break; }
                    ename.push_back(ch);
                }
                if (end) break;
            }
            C.entry = ename;
            has_entry = true;
        }
        if (op == OpExecutionMode && wc >= 6 && words[pc + 2] == kExecModeLocalSize) {
            C.local_size = {words[pc + 3], words[pc + 4], words[pc + 5]};
            const uint64_t total = uint64_t(C.local_size[0]) * C.local_size[1] * C.local_size[2];
            if (total == 0 || total > pol.max_local_size) {
                bad("spv.bad_local_size", std::format("word {}", pc), std::format("LocalSize total {} out of [1, {}]", total, pol.max_local_size));
            } else {
                has_local_size = true;
            }
        }
        if (op == OpDecorate && wc >= 4 && words[pc + 2] == kDecBinding) bindings.insert(words[pc + 3]);
        if (op == OpFunction) {
            if (in_fn) bad("spv.nested_fn", std::format("word {}", pc), "nested OpFunction");
            in_fn = true;
            ++fn_count;
        }
        if (op == OpFunctionEnd) {
            if (!in_fn) bad("spv.unmatched_fn_end", std::format("word {}", pc), "OpFunctionEnd outside OpFunction");
            in_fn = false;
        }
        if (op == OpControlBarrier) ++C.barrier_count;
        pc += wc;
    }
    if (!has_shader_cap) bad("spv.missing_cap", "module", "missing OpCapability Shader");
    if (!has_mem_model) bad("spv.missing_mem_model", "module", "missing OpMemoryModel Logical GLSL450");
    if (!has_entry) bad("spv.missing_entry", "module", "missing OpEntryPoint GLCompute");
    if (!has_local_size) bad("spv.missing_local_size", "module", "missing OpExecutionMode LocalSize");
    if (fn_count != 1 || in_fn) bad("spv.fn_structure", "module", "must contain exactly one closed compute entry function");
    C.binding_count = uint32_t(bindings.size());

    std::vector<uint8_t> raw_bytes(words.size() * 4);
    for (size_t i = 0; i < words.size(); ++i) {
        raw_bytes[4 * i + 0] = uint8_t(words[i] & 0xFFu);
        raw_bytes[4 * i + 1] = uint8_t((words[i] >> 8) & 0xFFu);
        raw_bytes[4 * i + 2] = uint8_t((words[i] >> 16) & 0xFFu);
        raw_bytes[4 * i + 3] = uint8_t((words[i] >> 24) & 0xFFu);
    }
    C.sha256_spv = sha256(raw_bytes);
    C.verified = C.diagnostics.empty();
    if (C.verified) {
        Sha256 h;
        h.update(kSpirvCertSchema);
        h.update(C.unit);
        h.update(C.entry);
        h.update_u32(C.version);
        h.update_u32(C.bound);
        h.update_u32(C.local_size[0]);
        h.update_u32(C.local_size[1]);
        h.update_u32(C.local_size[2]);
        h.update(C.ir_root);
        h.update(C.sha256_spv);
        C.cert_digest = h.finish();
    }
    return C;
}

// =====================================================================================
// Untrusted @wave -> SPIR-V 1.3 Compute Emitter (supports GPU-native @wave kernels)
// =====================================================================================
struct SpirvBuildResult {
    std::string unit, entry;
    std::array<uint32_t, 3> local_size{1, 1, 1};
    std::vector<uint32_t> words;
    SpirvCertificate cert;
};

class SpirvEmitter {
public:
    explicit SpirvEmitter(const UnitIR& ir) : ir_(ir) {}

    std::expected<SpirvBuildResult, std::string> build() {
        const Directive* ud = ir_.find("unit");
        const Directive* ax = ir_.find("axiom");
        const Directive* tp = ir_.find("topology");
        const Directive* wv = ir_.find("wave");
        if (!ud || !ax || !tp || !wv) return std::unexpected("SPIR-V emitter requires @unit, @axiom, @topology, @wave");
        unit_ = std::string(trim(ud->header));
        entry_ = "jot_" + unit_;
        // Parse gpu.block(bx, by, bz)
        for (const Stmt& s : tp->body) {
            if (s.head.starts_with("gpu.block(")) {
                auto c = parse_call(s.head, false);
                if (c && c->args.size() == 3) {
                    bx_ = uint32_t(std::stoul(c->args[0]));
                    by_ = uint32_t(std::stoul(c->args[1]));
                    bz_ = uint32_t(std::stoul(c->args[2]));
                }
            }
        }
        // Parse @axiom parameters: every region becomes a StorageBuffer binding; scalars are ignored or passed in binding 0
        auto ax_p = parse_axiom_params(ax->header);
        if (!ax_p) return std::unexpected(ax_p.error());
        params_ = std::move(*ax_p);

        // Allocate fixed IDs
        id_glsl_ = next_id();
        id_void_ = next_id();
        id_bool_ = next_id();
        id_u32_ = next_id();
        id_i32_ = next_id();
        id_f32_ = next_id();
        id_uvec3_ = next_id();
        id_ptr_in_uvec3_ = next_id();
        id_ptr_in_u32_ = next_id();
        id_var_gid_ = next_id();
        id_var_lid_ = next_id();
        id_var_wid_ = next_id();
        id_fn_ty_ = next_id();
        id_fn_ = next_id();
        id_entry_lbl_ = next_id();

        // StorageBuffer types & variables for each region parameter
        uint32_t bind_idx = 0;
        for (size_t i = 0; i < params_.size(); ++i) {
            if (!params_[i].is_region) continue;
            BufDecl bd;
            bd.param_idx = i;
            bd.binding = bind_idx++;
            bd.elem_ty = params_[i].elem == "f32" ? id_f32_ : id_u32_;
            bd.is_f32 = params_[i].elem == "f32";
            bd.arr_ty = next_id();
            bd.struct_ty = next_id();
            bd.ptr_struct_ty = next_id();
            bd.ptr_elem_ty = next_id();
            bd.var_id = next_id();
            buf_by_name_[params_[i].name] = bufs_.size();
            bufs_.push_back(bd);
        }

        // Compile @wave statements into fn_body_
        if (auto err = emit_stmts(wv->body); !err) return std::unexpected(err.error());
        emit(fn_body_, OpReturn, {});

        // Assemble canonical SPIR-V 1.3 binary stream
        std::vector<uint32_t> spv;
        spv.push_back(kSpirvMagic);
        spv.push_back(kSpirvVersion13);
        spv.push_back(kSpirvGeneratorJot);
        spv.push_back(next_id_);  // bound
        spv.push_back(0);         // schema

        emit(spv, OpCapability, {kCapShader});
        emit_str(spv, OpExtInstImport, {id_glsl_}, "GLSL.std.450");
        emit(spv, OpMemoryModel, {kAddrLogical, kMemGLSL450});
        // OpEntryPoint GLCompute %fn "name" %gid %lid %wid
        {
            std::vector<uint32_t> ops = {kExecModelGLCompute, id_fn_};
            append_str(ops, entry_);
            ops.push_back(id_var_gid_);
            ops.push_back(id_var_lid_);
            ops.push_back(id_var_wid_);
            emit(spv, OpEntryPoint, ops);
        }
        emit(spv, OpExecutionMode, {id_fn_, kExecModeLocalSize, bx_, by_, bz_});

        // Decorations
        emit(spv, OpDecorate, {id_var_gid_, kDecBuiltIn, kBuiltInGlobalInvocationId});
        emit(spv, OpDecorate, {id_var_lid_, kDecBuiltIn, kBuiltInLocalInvocationId});
        emit(spv, OpDecorate, {id_var_wid_, kDecBuiltIn, kBuiltInWorkgroupId});
        for (const BufDecl& b : bufs_) {
            emit(spv, OpDecorate, {b.arr_ty, kDecArrayStride, 4});
            emit(spv, OpMemberDecorate, {b.struct_ty, 0, kDecOffset, 0});
            emit(spv, OpDecorate, {b.struct_ty, kDecBlock});
            emit(spv, OpDecorate, {b.var_id, kDecDescriptorSet, 0});
            emit(spv, OpDecorate, {b.var_id, kDecBinding, b.binding});
        }

        // Types & constants
        emit(spv, OpTypeVoid, {id_void_});
        emit(spv, OpTypeBool, {id_bool_});
        emit(spv, OpTypeInt, {id_u32_, 32, 0});
        emit(spv, OpTypeInt, {id_i32_, 32, 1});
        emit(spv, OpTypeFloat, {id_f32_, 32});
        emit(spv, OpTypeVector, {id_uvec3_, id_u32_, 3});
        emit(spv, OpTypePointer, {id_ptr_in_uvec3_, kStorageInput, id_uvec3_});
        emit(spv, OpTypePointer, {id_ptr_in_u32_, kStorageInput, id_u32_});
        emit(spv, OpTypeFunction, {id_fn_ty_, id_void_});
        for (const BufDecl& b : bufs_) {
            emit(spv, OpTypeRuntimeArray, {b.arr_ty, b.elem_ty});
            emit(spv, OpTypeStruct, {b.struct_ty, b.arr_ty});
            emit(spv, OpTypePointer, {b.ptr_struct_ty, kStorageStorageBuffer, b.struct_ty});
            emit(spv, OpTypePointer, {b.ptr_elem_ty, kStorageStorageBuffer, b.elem_ty});
        }
        for (const auto& [k, id] : u32_consts_) emit(spv, OpConstant, {id_u32_, id, k});
        for (const auto& [k, id] : f32_consts_) emit(spv, OpConstant, {id_f32_, id, k});

        // Global variables
        emit(spv, OpVariable, {id_ptr_in_uvec3_, id_var_gid_, kStorageInput});
        emit(spv, OpVariable, {id_ptr_in_uvec3_, id_var_lid_, kStorageInput});
        emit(spv, OpVariable, {id_ptr_in_uvec3_, id_var_wid_, kStorageInput});
        for (const BufDecl& b : bufs_) emit(spv, OpVariable, {b.ptr_struct_ty, b.var_id, kStorageStorageBuffer});

        // Entry function
        emit(spv, OpFunction, {id_void_, id_fn_, 0, id_fn_ty_});
        emit(spv, OpLabel, {id_entry_lbl_});
        spv.insert(spv.end(), fn_body_.begin(), fn_body_.end());
        emit(spv, OpFunctionEnd, {});

        SpirvPolicy pol;
        pol.unit = unit_;
        pol.ir_root = merkle_root(ir_);
        SpirvCertificate cert = verify_spirv_kernel(spv, pol);
        if (!cert.verified) {
            std::string why = "JOT-SPIRV-CERT/1 rejected emitted SPIR-V:";
            for (const Diagnostic& d : cert.diagnostics) why += std::format(" [{} {}: {}]", d.code, d.where, d.message);
            return std::unexpected(why);
        }
        return SpirvBuildResult{unit_, entry_, {bx_, by_, bz_}, std::move(spv), std::move(cert)};
    }

private:
    struct Param {
        std::string name, elem;
        bool is_region = false, is_mut = false;
    };
    struct BufDecl {
        size_t param_idx = 0;
        uint32_t binding = 0, elem_ty = 0, arr_ty = 0, struct_ty = 0, ptr_struct_ty = 0, ptr_elem_ty = 0, var_id = 0;
        bool is_f32 = false;
    };
    struct Val {
        uint32_t id = 0;
        uint32_t ty = 0;
    };

    const UnitIR& ir_;
    std::string unit_, entry_;
    uint32_t bx_ = 1, by_ = 1, bz_ = 1;
    uint32_t next_id_ = 1;
    uint32_t id_glsl_ = 0, id_void_ = 0, id_bool_ = 0, id_u32_ = 0, id_i32_ = 0, id_f32_ = 0, id_uvec3_ = 0;
    uint32_t id_ptr_in_uvec3_ = 0, id_ptr_in_u32_ = 0, id_var_gid_ = 0, id_var_lid_ = 0, id_var_wid_ = 0;
    uint32_t id_fn_ty_ = 0, id_fn_ = 0, id_entry_lbl_ = 0;
    std::vector<Param> params_;
    std::vector<BufDecl> bufs_;
    std::map<std::string, size_t> buf_by_name_;
    std::map<uint32_t, uint32_t> u32_consts_, f32_consts_;
    std::map<std::string, Val> env_;
    std::vector<uint32_t> fn_body_;

    uint32_t next_id() { return next_id_++; }
    static void emit(std::vector<uint32_t>& out, uint16_t op, std::initializer_list<uint32_t> ops) {
        out.push_back((uint32_t(ops.size() + 1) << 16) | op);
        for (uint32_t v : ops) out.push_back(v);
    }
    static void emit(std::vector<uint32_t>& out, uint16_t op, const std::vector<uint32_t>& ops) {
        out.push_back((uint32_t(ops.size() + 1) << 16) | op);
        for (uint32_t v : ops) out.push_back(v);
    }
    static void append_str(std::vector<uint32_t>& ops, std::string_view s) {
        const size_t n = s.size() + 1;
        for (size_t i = 0; i < n; i += 4) {
            uint32_t w = 0;
            for (size_t b = 0; b < 4 && i + b < s.size(); ++b) w |= uint32_t(uint8_t(s[i + b])) << (8 * b);
            ops.push_back(w);
        }
    }
    static void emit_str(std::vector<uint32_t>& out, uint16_t op, std::initializer_list<uint32_t> prefix, std::string_view s) {
        std::vector<uint32_t> ops(prefix.begin(), prefix.end());
        append_str(ops, s);
        emit(out, op, ops);
    }
    uint32_t const_u32(uint32_t v) {
        if (auto it = u32_consts_.find(v); it != u32_consts_.end()) return it->second;
        uint32_t id = next_id();
        u32_consts_[v] = id;
        return id;
    }
    uint32_t const_f32(float f) {
        uint32_t bits = std::bit_cast<uint32_t>(f);
        if (auto it = f32_consts_.find(bits); it != f32_consts_.end()) return it->second;
        uint32_t id = next_id();
        f32_consts_[bits] = id;
        return id;
    }
    static std::string_view trim(std::string_view s) {
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
        return s;
    }
    struct ParsedCall {
        std::string name;
        std::vector<std::string> args;
    };
    static std::optional<ParsedCall> parse_call(std::string_view s, bool) {
        s = trim(s);
        size_t lp = s.find('(');
        if (lp == std::string_view::npos || s.back() != ')') return std::nullopt;
        ParsedCall c;
        c.name = std::string(trim(s.substr(0, lp)));
        std::string_view inner = s.substr(lp + 1, s.size() - lp - 2);
        int depth = 0;
        size_t start = 0;
        for (size_t i = 0; i <= inner.size(); ++i) {
            char ch = i < inner.size() ? inner[i] : ',';
            if (ch == '(' || ch == '<' || ch == '[') ++depth;
            else if (ch == ')' || ch == '>' || ch == ']') --depth;
            else if (ch == ',' && depth == 0) {
                auto tok = trim(inner.substr(start, i - start));
                if (!tok.empty()) c.args.emplace_back(tok);
                start = i + 1;
            }
        }
        return c;
    }
    static std::expected<std::vector<Param>, std::string> parse_axiom_params(std::string_view hdr) {
        size_t lp = hdr.find('('), rp = hdr.rfind(')');
        if (lp == std::string_view::npos || rp == std::string_view::npos || rp <= lp) return std::unexpected("bad @axiom header");
        std::string_view inner = hdr.substr(lp + 1, rp - lp - 1);
        std::vector<Param> out;
        int depth = 0;
        size_t start = 0;
        for (size_t i = 0; i <= inner.size(); ++i) {
            char ch = i < inner.size() ? inner[i] : ',';
            if (ch == '<' || ch == '(') ++depth;
            else if (ch == '>' || ch == ')') --depth;
            else if (ch == ',' && depth == 0) {
                std::string_view p = trim(inner.substr(start, i - start));
                if (!p.empty()) {
                    size_t col = p.find(':');
                    if (col == std::string_view::npos) return std::unexpected("bad param in @axiom");
                    Param pr;
                    pr.name = std::string(trim(p.substr(0, col)));
                    std::string_view ty = trim(p.substr(col + 1));
                    if (ty.starts_with("region<") || ty.starts_with("region_mut<")) {
                        pr.is_region = true;
                        pr.is_mut = ty.starts_with("region_mut<");
                        size_t lt = ty.find('<'), cm = ty.find(',');
                        pr.elem = std::string(trim(ty.substr(lt + 1, cm - lt - 1)));
                    } else {
                        pr.elem = std::string(ty);
                    }
                    out.push_back(std::move(pr));
                }
                start = i + 1;
            }
        }
        return out;
    }
    std::expected<Val, std::string> resolve(std::string_view tok, uint32_t want_ty) {
        tok = trim(tok);
        if (auto it = env_.find(std::string(tok)); it != env_.end()) return it->second;
        if (want_ty == id_f32_) {
            float v = std::stof(std::string(tok));
            return Val{const_f32(v), id_f32_};
        }
        uint64_t uv = 0;
        auto [p, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), uv);
        if (ec == std::errc{}) return Val{const_u32(uint32_t(uv)), id_u32_};
        return std::unexpected(std::format("SPIR-V unresolved operand '{}'", tok));
    }
    std::expected<void, std::string> emit_stmts(const std::vector<Stmt>& body) {
        for (const Stmt& st : body) {
            std::string_view h = trim(st.head);
            if (h.empty() || h.starts_with("proof.") || h == "wave.return_void" || h == "fence.store()") continue;
            if (h.starts_with("gpu.barrier")) {
                const uint32_t wg = const_u32(2), sem = const_u32(0x108);
                emit(fn_body_, OpControlBarrier, {wg, wg, sem});
                continue;
            }
            if (h.starts_with("store.scalar(")) {
                auto c = parse_call(h, false);
                if (!c || c->args.size() != 3) return std::unexpected("bad store.scalar");
                auto bit = buf_by_name_.find(c->args[0]);
                if (bit == buf_by_name_.end()) return std::unexpected("unknown store buffer " + c->args[0]);
                const BufDecl& b = bufs_[bit->second];
                auto idx = resolve(c->args[1], id_u32_);
                if (!idx) return std::unexpected(idx.error());
                auto val = resolve(c->args[2], b.elem_ty);
                if (!val) return std::unexpected(val.error());
                const uint32_t ptr = next_id();
                emit(fn_body_, OpAccessChain, {b.ptr_elem_ty, ptr, b.var_id, const_u32(0), idx->id});
                emit(fn_body_, OpStore, {ptr, val->id});
                continue;
            }
            size_t eq = h.find('=');
            if (eq == std::string_view::npos) return std::unexpected("SPIR-V unsupported stmt: " + std::string(h));
            std::string_view lhs = trim(h.substr(0, eq));
            std::string_view rhs = trim(h.substr(eq + 1));
            size_t col = lhs.find(':');
            if (col == std::string_view::npos) return std::unexpected("SPIR-V untyped lhs: " + std::string(lhs));
            std::string vname(trim(lhs.substr(0, col)));
            std::string_view vty_s = trim(lhs.substr(col + 1));
            uint32_t rty = vty_s == "f32" ? id_f32_ : vty_s == "bool" ? id_bool_ : id_u32_;
            auto c = parse_call(rhs, false);
            if (!c) return std::unexpected("SPIR-V bad call: " + std::string(rhs));
            const std::string& op = c->name;
            auto bind_res = [&](uint32_t id, uint32_t ty) { env_[vname] = Val{id, ty}; };
            if (op == "const.u32" || op == "const.u64" || op == "const.i32" || op == "const.i64") {
                uint64_t v = std::stoull(c->args[0]);
                bind_res(const_u32(uint32_t(v)), id_u32_);
            } else if (op == "const.f32") {
                bind_res(const_f32(std::stof(c->args[0])), id_f32_);
            } else if (op == "gpu.tid_x" || op == "gpu.tid_y" || op == "gpu.tid_z" ||
                       op == "gpu.bid_x" || op == "gpu.bid_y" || op == "gpu.bid_z") {
                const bool is_t = op.starts_with("gpu.tid_");
                const uint32_t comp = op.back() == 'x' ? 0 : op.back() == 'y' ? 1 : 2;
                const uint32_t vec_id = next_id();
                emit(fn_body_, OpLoad, {id_uvec3_, vec_id, is_t ? id_var_lid_ : id_var_wid_});
                const uint32_t res = next_id();
                emit(fn_body_, OpCompositeExtract, {id_u32_, res, vec_id, comp});
                bind_res(res, id_u32_);
            } else if (op == "gpu.bdim_x" || op == "gpu.bdim_y" || op == "gpu.bdim_z") {
                bind_res(const_u32(op.back() == 'x' ? bx_ : op.back() == 'y' ? by_ : bz_), id_u32_);
            } else if (op.starts_with("load.scalar<")) {
                auto bit = buf_by_name_.find(c->args[0]);
                if (bit == buf_by_name_.end()) return std::unexpected("unknown load buffer " + c->args[0]);
                const BufDecl& b = bufs_[bit->second];
                auto idx = resolve(c->args[1], id_u32_);
                if (!idx) return std::unexpected(idx.error());
                const uint32_t ptr = next_id(), res = next_id();
                emit(fn_body_, OpAccessChain, {b.ptr_elem_ty, ptr, b.var_id, const_u32(0), idx->id});
                emit(fn_body_, OpLoad, {b.elem_ty, res, ptr});
                bind_res(res, b.elem_ty);
            } else if (op == "iadd" || op == "isub" || op == "imul" || op == "bit.and" || op == "bit.or" || op == "bit.xor" ||
                       op == "bit.shl" || op == "bit.shr") {
                auto a0 = resolve(c->args[0], id_u32_), a1 = resolve(c->args[1], id_u32_);
                if (!a0 || !a1) return std::unexpected("bad int op args");
                uint16_t sop = op == "iadd" ? OpIAdd : op == "isub" ? OpISub : op == "imul" ? OpIMul :
                               op == "bit.and" ? OpBitwiseAnd : op == "bit.or" ? OpBitwiseOr : op == "bit.xor" ? OpBitwiseXor :
                               op == "bit.shl" ? OpShiftLeftLogical : OpShiftRightLogical;
                uint32_t res = next_id();
                emit(fn_body_, sop, {id_u32_, res, a0->id, a1->id});
                bind_res(res, id_u32_);
            } else if (op == "fadd" || op == "fsub" || op == "fmul" || op == "fdiv" || op == "fmin" || op == "fmax") {
                auto a0 = resolve(c->args[0], id_f32_), a1 = resolve(c->args[1], id_f32_);
                if (!a0 || !a1) return std::unexpected("bad fp op args");
                uint32_t res = next_id();
                if (op == "fmin" || op == "fmax") {
                    emit(fn_body_, OpExtInst, {id_f32_, res, id_glsl_, op == "fmin" ? kGlslFMin : kGlslFMax, a0->id, a1->id});
                } else {
                    uint16_t sop = op == "fadd" ? OpFAdd : op == "fsub" ? OpFSub : op == "fmul" ? OpFMul : OpFDiv;
                    emit(fn_body_, sop, {id_f32_, res, a0->id, a1->id});
                }
                bind_res(res, id_f32_);
            } else if (op == "fsqrt" || op == "fabs" || op == "fneg") {
                auto a0 = resolve(c->args[0], id_f32_);
                if (!a0) return std::unexpected(a0.error());
                uint32_t res = next_id();
                if (op == "fneg") emit(fn_body_, OpFNegate, {id_f32_, res, a0->id});
                else emit(fn_body_, OpExtInst, {id_f32_, res, id_glsl_, op == "fsqrt" ? kGlslSqrt : kGlslFAbs, a0->id});
                bind_res(res, id_f32_);
            } else if (op == "cast.u32_to_f32" || op == "cast.i32_to_f32") {
                auto a0 = resolve(c->args[0], id_u32_);
                if (!a0) return std::unexpected(a0.error());
                uint32_t res = next_id();
                emit(fn_body_, op == "cast.u32_to_f32" ? OpConvertUToF : OpConvertSToF, {id_f32_, res, a0->id});
                bind_res(res, id_f32_);
            } else if (op == "cast.f32_to_u32_trunc" || op == "cast.f32_to_i32_trunc") {
                auto a0 = resolve(c->args[0], id_f32_);
                if (!a0) return std::unexpected(a0.error());
                uint32_t res = next_id();
                emit(fn_body_, op == "cast.f32_to_u32_trunc" ? OpConvertFToU : OpConvertFToS, {id_u32_, res, a0->id});
                bind_res(res, id_u32_);
            } else if (op == "cast.trunc<u32>" || op == "cast.zext<u64>" || op == "cast.sext<i64>") {
                auto a0 = resolve(c->args[0], id_u32_);
                if (!a0) return std::unexpected(a0.error());
                bind_res(a0->id, id_u32_);
            } else if (op == "cmp.lt" || op == "cmp.le" || op == "cmp.gt" || op == "cmp.ge" || op == "cmp.eq" || op == "cmp.ne") {
                auto a0 = resolve(c->args[0], id_u32_);
                if (!a0) return std::unexpected(a0.error());
                auto a1 = resolve(c->args[1], a0->ty);
                if (!a1) return std::unexpected(a1.error());
                const bool fp = a0->ty == id_f32_;
                uint16_t sop = 0;
                if (fp) {
                    sop = op == "cmp.lt" ? OpFOrdLessThan : op == "cmp.le" ? OpFOrdLessThanEqual :
                          op == "cmp.gt" ? OpFOrdGreaterThan : op == "cmp.ge" ? OpFOrdGreaterThanEqual :
                          op == "cmp.eq" ? OpFOrdEqual : OpFOrdNotEqual;
                } else {
                    sop = op == "cmp.lt" ? OpULessThan : op == "cmp.le" ? OpULessThanEqual :
                          op == "cmp.gt" ? OpUGreaterThan : op == "cmp.ge" ? OpUGreaterThanEqual :
                          op == "cmp.eq" ? OpIEqual : OpINotEqual;
                }
                uint32_t res = next_id();
                emit(fn_body_, sop, {id_bool_, res, a0->id, a1->id});
                bind_res(res, id_bool_);
            } else if (op == "select.scalar") {
                auto cond = resolve(c->args[0], id_bool_);
                auto tv = resolve(c->args[1], rty);
                auto fv = resolve(c->args[2], rty);
                if (!cond || !tv || !fv) return std::unexpected("bad select.scalar");
                uint32_t res = next_id();
                emit(fn_body_, OpSelect, {rty, res, cond->id, tv->id, fv->id});
                bind_res(res, rty);
            } else {
                return std::unexpected("SPIR-V unsupported op: " + op);
            }
        }
        return {};
    }
};

inline std::expected<SpirvBuildResult, std::string> compile_spirv_unit(const UnitIR& ir) {
    return SpirvEmitter(ir).build();
}

// =====================================================================================
// Deterministic CPU SPIR-V 1.3 Workgroup / Invocation Interpreter
// =====================================================================================
struct SpirvEmuResult {
    bool ok = false;
    uint64_t invocations = 0;
    std::string error;
};

inline SpirvEmuResult emulate_spirv_compute(std::span<const uint32_t> words, std::array<uint32_t, 3> grid,
                                            std::vector<std::vector<uint32_t>>& buffers) {
    SpirvEmuResult R;
    if (words.size() < 5 || words[0] != kSpirvMagic) { R.error = "bad SPIR-V header"; return R; }
    const uint32_t bound = words[3];
    std::array<uint32_t, 3> lsz{1, 1, 1};
    std::unordered_map<uint32_t, uint32_t> dec_builtin, dec_binding, const_val;
    size_t fn_start = 0, fn_end = 0;
    for (size_t pc = 5; pc < words.size();) {
        const uint16_t wc = uint16_t(words[pc] >> 16), op = uint16_t(words[pc] & 0xFFFFu);
        if (wc == 0 || pc + wc > words.size()) { R.error = "truncated"; return R; }
        if (op == OpExecutionMode && wc >= 6 && words[pc + 2] == kExecModeLocalSize) lsz = {words[pc + 3], words[pc + 4], words[pc + 5]};
        if (op == OpDecorate && wc >= 4 && words[pc + 2] == kDecBuiltIn) dec_builtin[words[pc + 1]] = words[pc + 3];
        if (op == OpDecorate && wc >= 4 && words[pc + 2] == kDecBinding) dec_binding[words[pc + 1]] = words[pc + 3];
        if (op == OpConstant && wc >= 4) const_val[words[pc + 2]] = words[pc + 3];
        if (op == OpFunction) fn_start = pc + wc;
        if (op == OpFunctionEnd) fn_end = pc;
        pc += wc;
    }
    if (fn_start == 0 || fn_end <= fn_start) { R.error = "no function body"; return R; }

    for (uint32_t wz = 0; wz < grid[2]; ++wz)
    for (uint32_t wy = 0; wy < grid[1]; ++wy)
    for (uint32_t wx = 0; wx < grid[0]; ++wx)
    for (uint32_t lz = 0; lz < lsz[2]; ++lz)
    for (uint32_t ly = 0; ly < lsz[1]; ++ly)
    for (uint32_t lx = 0; lx < lsz[0]; ++lx) {
        std::vector<uint32_t> vals(bound, 0u);
        std::unordered_map<uint32_t, std::array<uint32_t, 3>> vecs;
        std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> ptrs;  // id -> (binding, index)
        for (const auto& [id, v] : const_val) vals[id] = v;
        const std::array<uint32_t, 3> gid{wx * lsz[0] + lx, wy * lsz[1] + ly, wz * lsz[2] + lz};
        const std::array<uint32_t, 3> lid{lx, ly, lz};
        const std::array<uint32_t, 3> wid{wx, wy, wz};
        for (size_t pc = fn_start; pc < fn_end;) {
            const uint16_t wc = uint16_t(words[pc] >> 16), op = uint16_t(words[pc] & 0xFFFFu);
            auto f32 = [&](uint32_t id) { return std::bit_cast<float>(vals[id]); };
            auto setf = [&](uint32_t id, float v) { vals[id] = std::bit_cast<uint32_t>(v); };
            switch (op) {
                case OpLabel: case OpControlBarrier: case OpReturn: break;
                case OpLoad: {
                    const uint32_t res = words[pc + 2], ptr = words[pc + 3];
                    if (auto bi = dec_builtin.find(ptr); bi != dec_builtin.end()) {
                        vecs[res] = bi->second == kBuiltInGlobalInvocationId ? gid : bi->second == kBuiltInLocalInvocationId ? lid : wid;
                    } else if (auto pi = ptrs.find(ptr); pi != ptrs.end()) {
                        auto [b, idx] = pi->second;
                        if (b >= buffers.size() || idx >= buffers[b].size()) { R.error = "SPIR-V buffer load OOB"; return R; }
                        vals[res] = buffers[b][idx];
                    }
                    break;
                }
                case OpStore: {
                    const uint32_t ptr = words[pc + 1], val = words[pc + 2];
                    auto pi = ptrs.find(ptr);
                    if (pi == ptrs.end()) { R.error = "SPIR-V bad store ptr"; return R; }
                    auto [b, idx] = pi->second;
                    if (b >= buffers.size() || idx >= buffers[b].size()) { R.error = "SPIR-V buffer store OOB"; return R; }
                    buffers[b][idx] = vals[val];
                    break;
                }
                case OpAccessChain: {
                    const uint32_t res = words[pc + 2], base = words[pc + 3];
                    const uint32_t idx = vals[words[pc + 5]];
                    ptrs[res] = {dec_binding[base], idx};
                    break;
                }
                case OpCompositeExtract: vals[words[pc + 2]] = vecs[words[pc + 3]][words[pc + 4]]; break;
                case OpIAdd: vals[words[pc + 2]] = vals[words[pc + 3]] + vals[words[pc + 4]]; break;
                case OpISub: vals[words[pc + 2]] = vals[words[pc + 3]] - vals[words[pc + 4]]; break;
                case OpIMul: vals[words[pc + 2]] = vals[words[pc + 3]] * vals[words[pc + 4]]; break;
                case OpBitwiseAnd: vals[words[pc + 2]] = vals[words[pc + 3]] & vals[words[pc + 4]]; break;
                case OpBitwiseOr: vals[words[pc + 2]] = vals[words[pc + 3]] | vals[words[pc + 4]]; break;
                case OpBitwiseXor: vals[words[pc + 2]] = vals[words[pc + 3]] ^ vals[words[pc + 4]]; break;
                case OpShiftLeftLogical: vals[words[pc + 2]] = vals[words[pc + 3]] << (vals[words[pc + 4]] & 31u); break;
                case OpShiftRightLogical: vals[words[pc + 2]] = vals[words[pc + 3]] >> (vals[words[pc + 4]] & 31u); break;
                case OpFAdd: setf(words[pc + 2], f32(words[pc + 3]) + f32(words[pc + 4])); break;
                case OpFSub: setf(words[pc + 2], f32(words[pc + 3]) - f32(words[pc + 4])); break;
                case OpFMul: setf(words[pc + 2], f32(words[pc + 3]) * f32(words[pc + 4])); break;
                case OpFDiv: setf(words[pc + 2], f32(words[pc + 3]) / f32(words[pc + 4])); break;
                case OpFNegate: setf(words[pc + 2], -f32(words[pc + 3])); break;
                case OpConvertUToF: setf(words[pc + 2], float(vals[words[pc + 3]])); break;
                case OpConvertSToF: setf(words[pc + 2], float(int32_t(vals[words[pc + 3]]))); break;
                case OpConvertFToU: vals[words[pc + 2]] = uint32_t(f32(words[pc + 3])); break;
                case OpConvertFToS: vals[words[pc + 2]] = uint32_t(int32_t(f32(words[pc + 3]))); break;
                case OpULessThan: vals[words[pc + 2]] = vals[words[pc + 3]] < vals[words[pc + 4]] ? 1u : 0u; break;
                case OpULessThanEqual: vals[words[pc + 2]] = vals[words[pc + 3]] <= vals[words[pc + 4]] ? 1u : 0u; break;
                case OpUGreaterThan: vals[words[pc + 2]] = vals[words[pc + 3]] > vals[words[pc + 4]] ? 1u : 0u; break;
                case OpUGreaterThanEqual: vals[words[pc + 2]] = vals[words[pc + 3]] >= vals[words[pc + 4]] ? 1u : 0u; break;
                case OpIEqual: vals[words[pc + 2]] = vals[words[pc + 3]] == vals[words[pc + 4]] ? 1u : 0u; break;
                case OpINotEqual: vals[words[pc + 2]] = vals[words[pc + 3]] != vals[words[pc + 4]] ? 1u : 0u; break;
                case OpFOrdLessThan: vals[words[pc + 2]] = f32(words[pc + 3]) < f32(words[pc + 4]) ? 1u : 0u; break;
                case OpFOrdLessThanEqual: vals[words[pc + 2]] = f32(words[pc + 3]) <= f32(words[pc + 4]) ? 1u : 0u; break;
                case OpFOrdGreaterThan: vals[words[pc + 2]] = f32(words[pc + 3]) > f32(words[pc + 4]) ? 1u : 0u; break;
                case OpFOrdGreaterThanEqual: vals[words[pc + 2]] = f32(words[pc + 3]) >= f32(words[pc + 4]) ? 1u : 0u; break;
                case OpFOrdEqual: vals[words[pc + 2]] = f32(words[pc + 3]) == f32(words[pc + 4]) ? 1u : 0u; break;
                case OpFOrdNotEqual: vals[words[pc + 2]] = f32(words[pc + 3]) != f32(words[pc + 4]) ? 1u : 0u; break;
                case OpSelect: vals[words[pc + 2]] = vals[words[pc + 3]] ? vals[words[pc + 4]] : vals[words[pc + 5]]; break;
                case OpExtInst: {
                    const uint32_t res = words[pc + 2], inst = words[pc + 4];
                    if (inst == kGlslSqrt) setf(res, std::sqrt(f32(words[pc + 5])));
                    else if (inst == kGlslFAbs) setf(res, std::fabs(f32(words[pc + 5])));
                    else if (inst == kGlslFMin) setf(res, std::min(f32(words[pc + 5]), f32(words[pc + 6])));
                    else if (inst == kGlslFMax) setf(res, std::max(f32(words[pc + 5]), f32(words[pc + 6])));
                    break;
                }
                default: R.error = std::format("SPIR-V emulator unsupported op {}", op); return R;
            }
            pc += wc;
        }
        ++R.invocations;
    }
    R.ok = true;
    return R;
}

}  // namespace jot::spirv
