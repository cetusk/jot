// jot_spirv_emit.hpp -- v0.1.8 Zero-LLVM SPIR-V 1.3 Compute Backend + Independent Minimal TCB (JOT-SPIRV-CERT/1)
//                       + Lockstep Multi-Thread Workgroup CPU Emulator (namespace jot::spirv)
//
// Untrusted Generator x Trusted Verifier:
//   * emit_spirv_compute(ir)                         -- untrusted @wave -> binary SPIR-V 1.3 (0x07230203)
//       v0.1.8: structured control flow (wave.if/wave.else -> OpSelectionMerge/OpBranchConditional,
//               wave.for [iter] -> OpLoopMerge/OpBranchConditional), Workgroup shared memory
//               (gpu.shared + shared.load/shared.store + OpControlBarrier), and PushConstant scalars.
//   * verify_spirv_kernel(words, policy)             -- independent Minimal TCB (JOT-SPIRV-CERT/1)
//   * emulate_spirv_compute(words, grid, bufs, push) -- deterministic lockstep CPU workgroup interpreter
//       with true multi-thread OpControlBarrier synchronization & barrier-divergence detection.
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
inline constexpr uint32_t kSpirvGeneratorJot = 0x4A4F5402u;
inline constexpr uint32_t kSpirvMaxLocalSize = 1024u;
inline constexpr uint32_t kSpirvMaxSharedBytes = 49152u;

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
    OpTypeArray = 28,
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
    OpPhi = 245,
    OpLoopMerge = 246,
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
inline constexpr uint32_t kStorageWorkgroup = 4;
inline constexpr uint32_t kStorageFunction = 7;
inline constexpr uint32_t kStoragePushConstant = 9;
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
    uint32_t max_shared_bytes = kSpirvMaxSharedBytes;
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
    uint32_t shared_bytes = 0;
    uint32_t push_constant_count = 0;
    uint32_t loop_count = 0;
    uint32_t branch_count = 0;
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
    std::unordered_map<uint32_t, uint32_t> const_u32_val;
    std::unordered_map<uint32_t, uint32_t> arr_len_id;        // OpTypeArray id -> length const id
    std::unordered_map<uint32_t, uint32_t> ptr_pointee;       // OpTypePointer id -> pointee type id
    std::unordered_map<uint32_t, uint32_t> struct_members;    // OpTypeStruct id -> member count

    auto is_whitelisted = [](uint16_t op) -> bool {
        switch (op) {
            case OpNop: case OpExtInstImport: case OpExtInst: case OpMemoryModel: case OpEntryPoint: case OpExecutionMode:
            case OpCapability: case OpTypeVoid: case OpTypeBool: case OpTypeInt: case OpTypeFloat: case OpTypeVector:
            case OpTypeArray: case OpTypeRuntimeArray: case OpTypeStruct: case OpTypePointer: case OpTypeFunction: case OpConstant:
            case OpFunction: case OpFunctionEnd: case OpVariable: case OpLoad: case OpStore: case OpAccessChain:
            case OpDecorate: case OpMemberDecorate: case OpCompositeExtract: case OpConvertFToU: case OpConvertFToS:
            case OpConvertSToF: case OpConvertUToF: case OpBitcast: case OpFNegate: case OpIAdd: case OpFAdd:
            case OpISub: case OpFSub: case OpIMul: case OpFMul: case OpUDiv: case OpFDiv: case OpUMod: case OpSelect:
            case OpIEqual: case OpINotEqual: case OpUGreaterThan: case OpUGreaterThanEqual: case OpULessThan:
            case OpULessThanEqual: case OpFOrdEqual: case OpFOrdNotEqual: case OpFOrdLessThan: case OpFOrdGreaterThan:
            case OpFOrdLessThanEqual: case OpFOrdGreaterThanEqual: case OpShiftRightLogical: case OpShiftLeftLogical:
            case OpBitwiseOr: case OpBitwiseXor: case OpBitwiseAnd: case OpControlBarrier: case OpPhi: case OpLoopMerge:
            case OpSelectionMerge: case OpLabel: case OpBranch: case OpBranchConditional: case OpReturn:
                return true;
            default:
                return false;
        }
    };
    auto result_id_slot = [](uint16_t op) -> int {
        switch (op) {
            case OpExtInstImport: case OpTypeVoid: case OpTypeBool: case OpTypeInt: case OpTypeFloat: case OpTypeVector:
            case OpTypeArray: case OpTypeRuntimeArray: case OpTypeStruct: case OpTypePointer: case OpTypeFunction: case OpLabel:
                return 1;
            case OpExtInst: case OpConstant: case OpFunction: case OpVariable: case OpLoad: case OpAccessChain:
            case OpCompositeExtract: case OpConvertFToU: case OpConvertFToS: case OpConvertSToF: case OpConvertUToF:
            case OpBitcast: case OpFNegate: case OpIAdd: case OpFAdd: case OpISub: case OpFSub: case OpIMul: case OpFMul:
            case OpUDiv: case OpFDiv: case OpUMod: case OpSelect: case OpIEqual: case OpINotEqual: case OpUGreaterThan:
            case OpUGreaterThanEqual: case OpULessThan: case OpULessThanEqual: case OpFOrdEqual: case OpFOrdNotEqual:
            case OpFOrdLessThan: case OpFOrdGreaterThan: case OpFOrdLessThanEqual: case OpFOrdGreaterThanEqual:
            case OpShiftRightLogical: case OpShiftLeftLogical: case OpBitwiseOr: case OpBitwiseXor: case OpBitwiseAnd:
            case OpPhi:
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
        if (op == OpConstant && wc >= 4) const_u32_val[words[pc + 2]] = words[pc + 3];
        if (op == OpTypeArray && wc >= 4) arr_len_id[words[pc + 1]] = words[pc + 3];
        if (op == OpTypePointer && wc >= 4) ptr_pointee[words[pc + 1]] = words[pc + 3];
        if (op == OpTypeStruct && wc >= 2) struct_members[words[pc + 1]] = uint32_t(wc - 2);
        if (op == OpVariable && wc >= 4) {
            const uint32_t sc = words[pc + 3];
            if (sc != kStorageInput && sc != kStorageWorkgroup && sc != kStorageFunction && sc != kStoragePushConstant &&
                sc != kStorageStorageBuffer) {
                bad("spv.bad_storage_class", std::format("word {}", pc), std::format("disallowed storage class {}", sc));
            }
            if (sc == kStorageWorkgroup) {
                const uint32_t pty = words[pc + 1];
                if (auto pit = ptr_pointee.find(pty); pit != ptr_pointee.end()) {
                    if (auto ait = arr_len_id.find(pit->second); ait != arr_len_id.end()) {
                        if (auto cit = const_u32_val.find(ait->second); cit != const_u32_val.end()) {
                            const uint64_t bytes = uint64_t(cit->second) * 4u;
                            if (uint64_t(C.shared_bytes) + bytes > pol.max_shared_bytes) {
                                bad("spv.shared_overflow", std::format("word {}", pc),
                                    std::format("Workgroup shared memory {} B exceeds limit {} B", uint64_t(C.shared_bytes) + bytes,
                                                pol.max_shared_bytes));
                            } else {
                                C.shared_bytes += uint32_t(bytes);
                            }
                        }
                    }
                }
            }
            if (sc == kStoragePushConstant) {
                const uint32_t pty = words[pc + 1];
                if (auto pit = ptr_pointee.find(pty); pit != ptr_pointee.end()) {
                    if (auto sit = struct_members.find(pit->second); sit != struct_members.end()) {
                        C.push_constant_count += sit->second;
                    }
                }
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
        if (op == OpLoopMerge) ++C.loop_count;
        if (op == OpBranchConditional) ++C.branch_count;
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
        h.update_u32(C.shared_bytes);
        h.update_u32(C.push_constant_count);
        h.update(C.ir_root);
        h.update(C.sha256_spv);
        C.cert_digest = h.finish();
    }
    return C;
}

// =====================================================================================
// Untrusted @wave -> SPIR-V 1.3 Compute Emitter (Control Flow + Shared + Push Constants)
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

        // Allocate core type & built-in IDs
        id_glsl_ = next_id();
        id_void_ = next_id();
        id_bool_ = next_id();
        id_u32_ = next_id();
        id_i32_ = next_id();
        id_f32_ = next_id();
        id_uvec3_ = next_id();
        id_ptr_in_uvec3_ = next_id();
        id_ptr_in_u32_ = next_id();
        id_ptr_fn_u32_ = next_id();
        id_ptr_fn_f32_ = next_id();
        id_ptr_fn_bool_ = next_id();
        id_var_gid_ = next_id();
        id_var_lid_ = next_id();
        id_var_wid_ = next_id();
        id_fn_ty_ = next_id();
        id_fn_ = next_id();
        id_entry_lbl_ = next_id();

        // Parse gpu.block(...) and gpu.shared(Name, T, Count) from @topology
        for (const Stmt& s : tp->body) {
            if (s.head.starts_with("gpu.block(")) {
                auto c = parse_call(s.head, false);
                if (c && c->args.size() == 3) {
                    bx_ = uint32_t(std::stoul(c->args[0]));
                    by_ = uint32_t(std::stoul(c->args[1]));
                    bz_ = uint32_t(std::stoul(c->args[2]));
                }
            } else if (s.head.starts_with("gpu.shared(")) {
                auto c = parse_call(s.head, false);
                if (!c || c->args.size() != 3) return std::unexpected("bad gpu.shared(Name, T, Count)");
                SharedDecl sd;
                sd.name = c->args[0];
                sd.is_f32 = (c->args[1] == "f32");
                sd.elem_ty = sd.is_f32 ? id_f32_ : id_u32_;
                sd.count = uint32_t(std::stoul(c->args[2]));
                if (sd.count == 0 || sd.count > 12288u) return std::unexpected("gpu.shared count out of range");
                sd.len_const_id = const_u32(sd.count);
                sd.arr_ty = next_id();
                sd.ptr_arr_ty = next_id();
                sd.ptr_elem_ty = next_id();
                sd.var_id = next_id();
                shared_by_name_[sd.name] = shareds_.size();
                shareds_.push_back(sd);
            }
        }

        // Parse @axiom parameters: regions -> StorageBuffer bindings; scalars -> PushConstant struct members
        auto ax_p = parse_axiom_params(ax->header);
        if (!ax_p) return std::unexpected(ax_p.error());
        params_ = std::move(*ax_p);

        uint32_t bind_idx = 0;
        for (size_t i = 0; i < params_.size(); ++i) {
            if (params_[i].is_region) {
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
            } else {
                PushField pf;
                pf.name = params_[i].name;
                pf.index = uint32_t(push_fields_.size());
                pf.is_f32 = (params_[i].elem == "f32");
                pf.ty = pf.is_f32 ? id_f32_ : id_u32_;
                push_by_name_[pf.name] = push_fields_.size();
                push_fields_.push_back(pf);
            }
        }
        if (!push_fields_.empty()) {
            id_push_struct_ = next_id();
            id_ptr_push_struct_ = next_id();
            id_ptr_push_u32_ = next_id();
            id_ptr_push_f32_ = next_id();
            id_var_push_ = next_id();
        }

        // Compile @wave statements into fn_body_ (Function-scope OpVariables are collected into fn_vars_ and prepended at entry)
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
        // OpEntryPoint GLCompute %fn "name" %gid %lid %wid [workgroup vars...]
        {
            std::vector<uint32_t> ops = {kExecModelGLCompute, id_fn_};
            append_str(ops, entry_);
            ops.push_back(id_var_gid_);
            ops.push_back(id_var_lid_);
            ops.push_back(id_var_wid_);
            for (const SharedDecl& sd : shareds_) ops.push_back(sd.var_id);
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
        if (!push_fields_.empty()) {
            emit(spv, OpDecorate, {id_push_struct_, kDecBlock});
            for (const PushField& pf : push_fields_) {
                emit(spv, OpMemberDecorate, {id_push_struct_, pf.index, kDecOffset, pf.index * 4u});
            }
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
        emit(spv, OpTypePointer, {id_ptr_fn_u32_, kStorageFunction, id_u32_});
        emit(spv, OpTypePointer, {id_ptr_fn_f32_, kStorageFunction, id_f32_});
        emit(spv, OpTypePointer, {id_ptr_fn_bool_, kStorageFunction, id_bool_});
        emit(spv, OpTypeFunction, {id_fn_ty_, id_void_});
        for (const BufDecl& b : bufs_) {
            emit(spv, OpTypeRuntimeArray, {b.arr_ty, b.elem_ty});
            emit(spv, OpTypeStruct, {b.struct_ty, b.arr_ty});
            emit(spv, OpTypePointer, {b.ptr_struct_ty, kStorageStorageBuffer, b.struct_ty});
            emit(spv, OpTypePointer, {b.ptr_elem_ty, kStorageStorageBuffer, b.elem_ty});
        }
        for (const auto& [k, id] : u32_consts_) emit(spv, OpConstant, {id_u32_, id, k});
        for (const auto& [k, id] : f32_consts_) emit(spv, OpConstant, {id_f32_, id, k});
        for (const SharedDecl& sd : shareds_) {
            emit(spv, OpTypeArray, {sd.arr_ty, sd.elem_ty, sd.len_const_id});
            emit(spv, OpTypePointer, {sd.ptr_arr_ty, kStorageWorkgroup, sd.arr_ty});
            emit(spv, OpTypePointer, {sd.ptr_elem_ty, kStorageWorkgroup, sd.elem_ty});
        }
        if (!push_fields_.empty()) {
            std::vector<uint32_t> ops = {id_push_struct_};
            for (const PushField& pf : push_fields_) ops.push_back(pf.ty);
            emit(spv, OpTypeStruct, ops);
            emit(spv, OpTypePointer, {id_ptr_push_struct_, kStoragePushConstant, id_push_struct_});
            emit(spv, OpTypePointer, {id_ptr_push_u32_, kStoragePushConstant, id_u32_});
            emit(spv, OpTypePointer, {id_ptr_push_f32_, kStoragePushConstant, id_f32_});
        }

        // Global variables
        emit(spv, OpVariable, {id_ptr_in_uvec3_, id_var_gid_, kStorageInput});
        emit(spv, OpVariable, {id_ptr_in_uvec3_, id_var_lid_, kStorageInput});
        emit(spv, OpVariable, {id_ptr_in_uvec3_, id_var_wid_, kStorageInput});
        for (const BufDecl& b : bufs_) emit(spv, OpVariable, {b.ptr_struct_ty, b.var_id, kStorageStorageBuffer});
        for (const SharedDecl& sd : shareds_) emit(spv, OpVariable, {sd.ptr_arr_ty, sd.var_id, kStorageWorkgroup});
        if (!push_fields_.empty()) emit(spv, OpVariable, {id_ptr_push_struct_, id_var_push_, kStoragePushConstant});

        // Entry function
        emit(spv, OpFunction, {id_void_, id_fn_, 0, id_fn_ty_});
        emit(spv, OpLabel, {id_entry_lbl_});
        spv.insert(spv.end(), fn_vars_.begin(), fn_vars_.end());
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
    struct SharedDecl {
        std::string name;
        bool is_f32 = false;
        uint32_t elem_ty = 0, count = 0, len_const_id = 0, arr_ty = 0, ptr_arr_ty = 0, ptr_elem_ty = 0, var_id = 0;
    };
    struct PushField {
        std::string name;
        uint32_t index = 0, ty = 0;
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
    uint32_t id_ptr_in_uvec3_ = 0, id_ptr_in_u32_ = 0, id_ptr_fn_u32_ = 0, id_ptr_fn_f32_ = 0, id_ptr_fn_bool_ = 0;
    uint32_t id_var_gid_ = 0, id_var_lid_ = 0, id_var_wid_ = 0;
    uint32_t id_push_struct_ = 0, id_ptr_push_struct_ = 0, id_ptr_push_u32_ = 0, id_ptr_push_f32_ = 0, id_var_push_ = 0;
    uint32_t id_fn_ty_ = 0, id_fn_ = 0, id_entry_lbl_ = 0;
    std::vector<Param> params_;
    std::vector<BufDecl> bufs_;
    std::map<std::string, size_t> buf_by_name_;
    std::vector<SharedDecl> shareds_;
    std::map<std::string, size_t> shared_by_name_;
    std::vector<PushField> push_fields_;
    std::map<std::string, size_t> push_by_name_;
    std::map<uint32_t, uint32_t> u32_consts_, f32_consts_;
    std::map<std::string, Val> env_;
    std::vector<uint32_t> fn_vars_;
    std::vector<uint32_t> fn_body_;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> yield_slots_;  // stack of active (var_id, ty) targets for wave.yield

    uint32_t next_id() { return next_id_++; }
    uint32_t alloc_fn_var(uint32_t ty) {
        const uint32_t ptr_ty = (ty == id_f32_) ? id_ptr_fn_f32_ : (ty == id_bool_) ? id_ptr_fn_bool_ : id_ptr_fn_u32_;
        const uint32_t vid = next_id();
        emit(fn_vars_, OpVariable, {ptr_ty, vid, kStorageFunction});
        return vid;
    }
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
        // PushConstant scalar @axiom parameter
        if (auto pit = push_by_name_.find(std::string(tok)); pit != push_by_name_.end()) {
            const PushField& pf = push_fields_[pit->second];
            const uint32_t ptr_ty = pf.is_f32 ? id_ptr_push_f32_ : id_ptr_push_u32_;
            const uint32_t ptr = next_id(), res = next_id();
            emit(fn_body_, OpAccessChain, {ptr_ty, ptr, id_var_push_, const_u32(pf.index)});
            emit(fn_body_, OpLoad, {pf.ty, res, ptr});
            return Val{res, pf.ty};
        }
        if (want_ty == id_f32_) {
            float v = std::stof(std::string(tok));
            return Val{const_f32(v), id_f32_};
        }
        uint64_t uv = 0;
        auto [p, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), uv);
        if (ec == std::errc{}) return Val{const_u32(uint32_t(uv)), id_u32_};
        return std::unexpected(std::format("SPIR-V unresolved operand '{}'", tok));
    }

    uint32_t type_from_str(std::string_view s) const {
        s = trim(s);
        if (s == "f32") return id_f32_;
        if (s == "bool") return id_bool_;
        return id_u32_;
    }

    // Structured wave.if (%cond) [-> (%r0:T0, ...)] { ... } [wave.else { ... }]
    std::expected<void, std::string> emit_wave_if(const Stmt& if_stmt, const Stmt* else_stmt) {
        std::string_view h = trim(if_stmt.head);
        const size_t lp = h.find('('), rp = h.find(')', lp == std::string_view::npos ? 0 : lp);
        if (lp == std::string_view::npos || rp == std::string_view::npos) return std::unexpected("SPIR-V bad wave.if");
        auto cond = resolve(h.substr(lp + 1, rp - lp - 1), id_bool_);
        if (!cond) return std::unexpected(cond.error());

        // Optional yielded results: -> (%a:f32, %b:u32)
        struct ResDecl {
            std::string name;
            uint32_t ty = 0;
            uint32_t var_id = 0;
        };
        std::vector<ResDecl> res_decls;
        if (auto arr = h.find("->", rp); arr != std::string_view::npos) {
            const size_t rlp = h.find('(', arr), rrp = h.rfind(')');
            if (rlp != std::string_view::npos && rrp != std::string_view::npos && rrp > rlp) {
                auto inner = h.substr(rlp + 1, rrp - rlp - 1);
                size_t start = 0;
                for (size_t i = 0; i <= inner.size(); ++i) {
                    if (i == inner.size() || inner[i] == ',') {
                        auto tok = trim(inner.substr(start, i - start));
                        if (!tok.empty()) {
                            const size_t col = tok.find(':');
                            if (col == std::string_view::npos) return std::unexpected("SPIR-V wave.if result needs type");
                            ResDecl rd;
                            rd.name = std::string(trim(tok.substr(0, col)));
                            rd.ty = type_from_str(tok.substr(col + 1));
                            rd.var_id = alloc_fn_var(rd.ty);
                            res_decls.push_back(std::move(rd));
                        }
                        start = i + 1;
                    }
                }
            }
        }

        const uint32_t lbl_then = next_id();
        const uint32_t lbl_merge = next_id();
        const uint32_t lbl_else = else_stmt ? next_id() : lbl_merge;
        emit(fn_body_, OpSelectionMerge, {lbl_merge, 0u});
        emit(fn_body_, OpBranchConditional, {cond->id, lbl_then, lbl_else});

        std::vector<std::pair<uint32_t, uint32_t>> slots;
        for (const auto& rd : res_decls) slots.emplace_back(rd.var_id, rd.ty);
        if (!slots.empty()) yield_slots_.push_back(slots);

        emit(fn_body_, OpLabel, {lbl_then});
        {
            auto saved_env = env_;
            if (auto err = emit_stmts(if_stmt.body); !err) return std::unexpected(err.error());
            env_ = std::move(saved_env);
        }
        emit(fn_body_, OpBranch, {lbl_merge});

        if (else_stmt) {
            emit(fn_body_, OpLabel, {lbl_else});
            auto saved_env = env_;
            if (auto err = emit_stmts(else_stmt->body); !err) return std::unexpected(err.error());
            env_ = std::move(saved_env);
            emit(fn_body_, OpBranch, {lbl_merge});
        }
        if (!slots.empty()) yield_slots_.pop_back();

        emit(fn_body_, OpLabel, {lbl_merge});
        for (const auto& rd : res_decls) {
            const uint32_t loaded = next_id();
            emit(fn_body_, OpLoad, {rd.ty, loaded, rd.var_id});
            env_[rd.name] = Val{loaded, rd.ty};
        }
        return {};
    }

    // Structured wave.for %i = lo to hi step S [unroll(U)] [iter(%a = %init, ...) -> (%out, ...)] { ... }
    std::expected<void, std::string> emit_wave_for(const Stmt& st) {
        std::string_view h = trim(st.head);
        if (!h.starts_with("wave.for ")) return std::unexpected("SPIR-V bad wave.for");
        h = trim(h.substr(9));
        const size_t eq = h.find('=');
        if (eq == std::string_view::npos) return std::unexpected("SPIR-V wave.for missing '='");
        const std::string iv_name(trim(h.substr(0, eq)));
        std::string_view rest = trim(h.substr(eq + 1));
        const size_t to_p = rest.find(" to ");
        if (to_p == std::string_view::npos) return std::unexpected("SPIR-V wave.for missing 'to'");
        const std::string_view lo_s = trim(rest.substr(0, to_p));
        rest = trim(rest.substr(to_p + 4));
        const size_t step_p = rest.find(" step ");
        if (step_p == std::string_view::npos) return std::unexpected("SPIR-V wave.for missing 'step'");
        const std::string_view hi_s = trim(rest.substr(0, step_p));
        rest = trim(rest.substr(step_p + 6));
        size_t sp = 0;
        while (sp < rest.size() && rest[sp] != ' ' && rest[sp] != '\t') ++sp;
        const std::string_view step_s = trim(rest.substr(0, sp));

        auto lo_v = resolve(lo_s, id_u32_);
        auto hi_v = resolve(hi_s, id_u32_);
        auto step_v = resolve(step_s, id_u32_);
        if (!lo_v || !hi_v || !step_v) return std::unexpected("SPIR-V wave.for bad bounds");

        // Optional iter(%acc = %init, ...) -> (%out, ...)
        struct IterVar {
            std::string iter_name, out_name;
            uint32_t ty = 0, var_id = 0;
        };
        std::vector<IterVar> iters;
        if (auto ip = rest.find("iter("); ip != std::string_view::npos) {
            const size_t irp = rest.find(')', ip);
            if (irp == std::string_view::npos) return std::unexpected("SPIR-V bad iter(...)");
            auto inner = rest.substr(ip + 5, irp - ip - 5);
            size_t start = 0;
            for (size_t i = 0; i <= inner.size(); ++i) {
                if (i == inner.size() || inner[i] == ',') {
                    auto tok = trim(inner.substr(start, i - start));
                    if (!tok.empty()) {
                        const size_t ieq = tok.find('=');
                        if (ieq == std::string_view::npos) return std::unexpected("SPIR-V bad iter binding");
                        IterVar iv;
                        iv.iter_name = std::string(trim(tok.substr(0, ieq)));
                        auto init_v = resolve(trim(tok.substr(ieq + 1)), id_u32_);
                        if (!init_v) return std::unexpected(init_v.error());
                        iv.ty = init_v->ty;
                        iv.var_id = alloc_fn_var(iv.ty);
                        emit(fn_body_, OpStore, {iv.var_id, init_v->id});
                        iters.push_back(std::move(iv));
                    }
                    start = i + 1;
                }
            }
            if (auto arr = rest.find("->", irp); arr != std::string_view::npos) {
                const size_t olp = rest.find('(', arr), orp = rest.find(')', olp == std::string_view::npos ? 0 : olp);
                if (olp != std::string_view::npos && orp != std::string_view::npos) {
                    auto oinner = rest.substr(olp + 1, orp - olp - 1);
                    size_t ostart = 0, oi = 0;
                    for (size_t i = 0; i <= oinner.size(); ++i) {
                        if (i == oinner.size() || oinner[i] == ',') {
                            auto tok = trim(oinner.substr(ostart, i - ostart));
                            if (!tok.empty() && oi < iters.size()) iters[oi++].out_name = std::string(tok);
                            ostart = i + 1;
                        }
                    }
                }
            }
        }

        const uint32_t iv_var = alloc_fn_var(id_u32_);
        emit(fn_body_, OpStore, {iv_var, lo_v->id});

        const uint32_t lbl_hdr = next_id();
        const uint32_t lbl_body = next_id();
        const uint32_t lbl_cont = next_id();
        const uint32_t lbl_merge = next_id();

        emit(fn_body_, OpBranch, {lbl_hdr});
        emit(fn_body_, OpLabel, {lbl_hdr});
        const uint32_t cur_i = next_id();
        emit(fn_body_, OpLoad, {id_u32_, cur_i, iv_var});
        const uint32_t cmp_id = next_id();
        emit(fn_body_, OpULessThan, {id_bool_, cmp_id, cur_i, hi_v->id});
        emit(fn_body_, OpLoopMerge, {lbl_merge, lbl_cont, 0u});
        emit(fn_body_, OpBranchConditional, {cmp_id, lbl_body, lbl_merge});

        emit(fn_body_, OpLabel, {lbl_body});
        {
            auto saved_env = env_;
            env_[iv_name] = Val{cur_i, id_u32_};
            std::vector<std::pair<uint32_t, uint32_t>> slots;
            for (const auto& itv : iters) {
                const uint32_t v = next_id();
                emit(fn_body_, OpLoad, {itv.ty, v, itv.var_id});
                env_[itv.iter_name] = Val{v, itv.ty};
                slots.emplace_back(itv.var_id, itv.ty);
            }
            if (!slots.empty()) yield_slots_.push_back(slots);
            if (auto err = emit_stmts(st.body); !err) return std::unexpected(err.error());
            if (!slots.empty()) yield_slots_.pop_back();
            env_ = std::move(saved_env);
        }
        emit(fn_body_, OpBranch, {lbl_cont});

        emit(fn_body_, OpLabel, {lbl_cont});
        const uint32_t next_i = next_id();
        emit(fn_body_, OpIAdd, {id_u32_, next_i, cur_i, step_v->id});
        emit(fn_body_, OpStore, {iv_var, next_i});
        emit(fn_body_, OpBranch, {lbl_hdr});

        emit(fn_body_, OpLabel, {lbl_merge});
        for (const auto& itv : iters) {
            if (!itv.out_name.empty()) {
                const uint32_t fin = next_id();
                emit(fn_body_, OpLoad, {itv.ty, fin, itv.var_id});
                env_[itv.out_name] = Val{fin, itv.ty};
            }
        }
        return {};
    }

    std::expected<void, std::string> emit_stmts(const std::vector<Stmt>& body) {
        for (size_t idx_s = 0; idx_s < body.size(); ++idx_s) {
            const Stmt& st = body[idx_s];
            std::string_view h = trim(st.head);
            if (h.empty() || h.starts_with("proof.") || h == "wave.return_void" || h == "fence.store()") continue;
            if (h.starts_with("wave.if")) {
                const Stmt* else_st = nullptr;
                if (idx_s + 1 < body.size() && trim(body[idx_s + 1].head).starts_with("wave.else")) {
                    else_st = &body[++idx_s];
                }
                if (auto err = emit_wave_if(st, else_st); !err) return std::unexpected(err.error());
                continue;
            }
            if (h.starts_with("wave.for ")) {
                if (auto err = emit_wave_for(st); !err) return std::unexpected(err.error());
                continue;
            }
            if (h.starts_with("wave.yield(")) {
                auto c = parse_call(h, false);
                if (!c || yield_slots_.empty() || c->args.size() != yield_slots_.back().size())
                    return std::unexpected("SPIR-V wave.yield arity mismatch");
                const auto& slots = yield_slots_.back();
                for (size_t k = 0; k < slots.size(); ++k) {
                    auto v = resolve(c->args[k], slots[k].second);
                    if (!v) return std::unexpected(v.error());
                    emit(fn_body_, OpStore, {slots[k].first, v->id});
                }
                continue;
            }
            if (h.starts_with("gpu.barrier")) {
                const uint32_t wg = const_u32(2), sem = const_u32(0x108);
                emit(fn_body_, OpControlBarrier, {wg, wg, sem});
                continue;
            }
            if (h.starts_with("store.scalar(") || h.starts_with("shared.store<")) {
                auto c = parse_call(h, false);
                if (!c || c->args.size() != 3) return std::unexpected("bad store");
                if (auto sit = shared_by_name_.find(c->args[0]); sit != shared_by_name_.end()) {
                    const SharedDecl& sd = shareds_[sit->second];
                    auto idx = resolve(c->args[1], id_u32_);
                    if (!idx) return std::unexpected(idx.error());
                    auto val = resolve(c->args[2], sd.elem_ty);
                    if (!val) return std::unexpected(val.error());
                    const uint32_t ptr = next_id();
                    emit(fn_body_, OpAccessChain, {sd.ptr_elem_ty, ptr, sd.var_id, idx->id});
                    emit(fn_body_, OpStore, {ptr, val->id});
                    continue;
                }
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
            } else if (op.starts_with("load.scalar<") || op.starts_with("shared.load<")) {
                if (auto sit = shared_by_name_.find(c->args[0]); sit != shared_by_name_.end()) {
                    const SharedDecl& sd = shareds_[sit->second];
                    auto idx = resolve(c->args[1], id_u32_);
                    if (!idx) return std::unexpected(idx.error());
                    const uint32_t ptr = next_id(), res = next_id();
                    emit(fn_body_, OpAccessChain, {sd.ptr_elem_ty, ptr, sd.var_id, idx->id});
                    emit(fn_body_, OpLoad, {sd.elem_ty, res, ptr});
                    bind_res(res, sd.elem_ty);
                    continue;
                }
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
            } else if (op == "ffma") {
                auto a0 = resolve(c->args[0], id_f32_), a1 = resolve(c->args[1], id_f32_), a2 = resolve(c->args[2], id_f32_);
                if (!a0 || !a1 || !a2) return std::unexpected("bad ffma args");
                const uint32_t prod = next_id(), res = next_id();
                emit(fn_body_, OpFMul, {id_f32_, prod, a0->id, a1->id});
                emit(fn_body_, OpFAdd, {id_f32_, res, prod, a2->id});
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
// Deterministic Lockstep Multi-Thread CPU SPIR-V 1.3 Workgroup Interpreter
// =====================================================================================
struct SpirvEmuResult {
    bool ok = false;
    uint64_t invocations = 0;
    uint64_t barriers_synced = 0;
    std::string error;
};

inline SpirvEmuResult emulate_spirv_compute(std::span<const uint32_t> words, std::array<uint32_t, 3> grid,
                                            std::vector<std::vector<uint32_t>>& buffers,
                                            std::span<const uint32_t> push_constants = {}) {
    SpirvEmuResult R;
    if (words.size() < 5 || words[0] != kSpirvMagic) { R.error = "bad SPIR-V header"; return R; }
    const uint32_t bound = words[3];
    std::array<uint32_t, 3> lsz{1, 1, 1};
    std::unordered_map<uint32_t, uint32_t> dec_builtin, dec_binding, const_val;
    std::unordered_map<uint32_t, uint32_t> arr_len_id, ptr_pointee, var_storage;
    std::unordered_map<uint32_t, uint32_t> wg_size;  // Workgroup var_id -> element count
    std::unordered_map<uint32_t, size_t> label_pc;
    size_t fn_start = 0, fn_end = 0;
    for (size_t pc = 5; pc < words.size();) {
        const uint16_t wc = uint16_t(words[pc] >> 16), op = uint16_t(words[pc] & 0xFFFFu);
        if (wc == 0 || pc + wc > words.size()) { R.error = "truncated"; return R; }
        if (op == OpExecutionMode && wc >= 6 && words[pc + 2] == kExecModeLocalSize) lsz = {words[pc + 3], words[pc + 4], words[pc + 5]};
        if (op == OpDecorate && wc >= 4 && words[pc + 2] == kDecBuiltIn) dec_builtin[words[pc + 1]] = words[pc + 3];
        if (op == OpDecorate && wc >= 4 && words[pc + 2] == kDecBinding) dec_binding[words[pc + 1]] = words[pc + 3];
        if (op == OpConstant && wc >= 4) const_val[words[pc + 2]] = words[pc + 3];
        if (op == OpTypeArray && wc >= 4) arr_len_id[words[pc + 1]] = words[pc + 3];
        if (op == OpTypePointer && wc >= 4) ptr_pointee[words[pc + 1]] = words[pc + 3];
        if (op == OpVariable && wc >= 4) {
            const uint32_t pty = words[pc + 1], vid = words[pc + 2], sc = words[pc + 3];
            var_storage[vid] = sc;
            if (sc == kStorageWorkgroup) {
                const uint32_t aty = ptr_pointee[pty];
                wg_size[vid] = const_val[arr_len_id[aty]];
            }
        }
        if (op == OpFunction) fn_start = pc + wc;
        if (op == OpFunctionEnd) fn_end = pc;
        if (op == OpLabel && wc >= 2 && fn_start != 0 && fn_end == 0) label_pc[words[pc + 1]] = pc;
        pc += wc;
    }
    if (fn_start == 0 || fn_end <= fn_start) { R.error = "no function body"; return R; }

    struct PtrRef {
        uint8_t kind = 0;  // 0=StorageBuffer, 1=Workgroup, 2=PushConstant
        uint32_t obj = 0;  // binding or var_id
        uint32_t idx = 0;
    };
    struct ThreadState {
        size_t pc = 0;
        bool done = false;
        bool at_barrier = false;
        std::array<uint32_t, 3> gid{}, lid{}, wid{};
        std::vector<uint32_t> vals;
        std::unordered_map<uint32_t, std::array<uint32_t, 3>> vecs;
        std::unordered_map<uint32_t, PtrRef> ptrs;
        std::unordered_map<uint32_t, uint32_t> fn_locals;
    };

    const size_t wg_threads = size_t(lsz[0]) * lsz[1] * lsz[2];
    constexpr uint64_t kMaxStepsPerThread = 1ULL << 20;

    for (uint32_t wz = 0; wz < grid[2]; ++wz)
    for (uint32_t wy = 0; wy < grid[1]; ++wy)
    for (uint32_t wx = 0; wx < grid[0]; ++wx) {
        // Fresh Workgroup shared memory for this workgroup
        std::unordered_map<uint32_t, std::vector<uint32_t>> wg_mem;
        for (const auto& [vid, cnt] : wg_size) wg_mem[vid].assign(cnt, 0u);

        std::vector<ThreadState> threads(wg_threads);
        size_t tid = 0;
        for (uint32_t lz = 0; lz < lsz[2]; ++lz)
        for (uint32_t ly = 0; ly < lsz[1]; ++ly)
        for (uint32_t lx = 0; lx < lsz[0]; ++lx) {
            ThreadState& th = threads[tid++];
            th.pc = fn_start;
            th.gid = {wx * lsz[0] + lx, wy * lsz[1] + ly, wz * lsz[2] + lz};
            th.lid = {lx, ly, lz};
            th.wid = {wx, wy, wz};
            th.vals.assign(bound, 0u);
            for (const auto& [id, v] : const_val) th.vals[id] = v;
        }

        // Lockstep barrier-epoch loop: advance every active thread until OpControlBarrier or OpReturn
        for (;;) {
            size_t n_done = 0, n_barrier = 0;
            for (ThreadState& th : threads) {
                if (th.done) { ++n_done; continue; }
                th.at_barrier = false;
                uint64_t steps = 0;
                while (th.pc < fn_end && !th.done && !th.at_barrier) {
                    if (++steps > kMaxStepsPerThread) { R.error = "SPIR-V thread step limit exceeded"; return R; }
                    const size_t pc = th.pc;
                    const uint16_t wc = uint16_t(words[pc] >> 16), op = uint16_t(words[pc] & 0xFFFFu);
                    auto f32 = [&](uint32_t id) { return std::bit_cast<float>(th.vals[id]); };
                    auto setf = [&](uint32_t id, float v) { th.vals[id] = std::bit_cast<uint32_t>(v); };
                    bool jumped = false;
                    switch (op) {
                        case OpLabel: case OpSelectionMerge: case OpLoopMerge: case OpNop: break;
                        case OpVariable:
                            if (words[pc + 3] == kStorageFunction) th.fn_locals[words[pc + 2]] = 0u;
                            break;
                        case OpControlBarrier:
                            th.pc = pc + wc;
                            th.at_barrier = true;
                            jumped = true;
                            break;
                        case OpReturn:
                            th.done = true;
                            jumped = true;
                            break;
                        case OpBranch: {
                            auto it = label_pc.find(words[pc + 1]);
                            if (it == label_pc.end()) { R.error = "SPIR-V bad OpBranch target"; return R; }
                            th.pc = it->second;
                            jumped = true;
                            break;
                        }
                        case OpBranchConditional: {
                            const uint32_t tgt = th.vals[words[pc + 1]] != 0 ? words[pc + 2] : words[pc + 3];
                            auto it = label_pc.find(tgt);
                            if (it == label_pc.end()) { R.error = "SPIR-V bad OpBranchConditional target"; return R; }
                            th.pc = it->second;
                            jumped = true;
                            break;
                        }
                        case OpLoad: {
                            const uint32_t res = words[pc + 2], ptr = words[pc + 3];
                            if (auto bi = dec_builtin.find(ptr); bi != dec_builtin.end()) {
                                th.vecs[res] = bi->second == kBuiltInGlobalInvocationId ? th.gid :
                                               bi->second == kBuiltInLocalInvocationId ? th.lid : th.wid;
                            } else if (auto li = th.fn_locals.find(ptr); li != th.fn_locals.end()) {
                                th.vals[res] = li->second;
                            } else if (auto pi = th.ptrs.find(ptr); pi != th.ptrs.end()) {
                                const PtrRef pr = pi->second;
                                if (pr.kind == 0) {
                                    if (pr.obj >= buffers.size() || pr.idx >= buffers[pr.obj].size()) {
                                        R.error = "SPIR-V buffer load OOB";
                                        return R;
                                    }
                                    th.vals[res] = buffers[pr.obj][pr.idx];
                                } else if (pr.kind == 1) {
                                    auto& mem = wg_mem[pr.obj];
                                    if (pr.idx >= mem.size()) { R.error = "SPIR-V Workgroup load OOB"; return R; }
                                    th.vals[res] = mem[pr.idx];
                                } else {
                                    if (pr.idx >= push_constants.size()) { R.error = "SPIR-V PushConstant OOB"; return R; }
                                    th.vals[res] = push_constants[pr.idx];
                                }
                            } else {
                                R.error = "SPIR-V bad load ptr";
                                return R;
                            }
                            break;
                        }
                        case OpStore: {
                            const uint32_t ptr = words[pc + 1], val = words[pc + 2];
                            if (auto li = th.fn_locals.find(ptr); li != th.fn_locals.end()) {
                                li->second = th.vals[val];
                            } else if (auto pi = th.ptrs.find(ptr); pi != th.ptrs.end()) {
                                const PtrRef pr = pi->second;
                                if (pr.kind == 0) {
                                    if (pr.obj >= buffers.size() || pr.idx >= buffers[pr.obj].size()) {
                                        R.error = "SPIR-V buffer store OOB";
                                        return R;
                                    }
                                    buffers[pr.obj][pr.idx] = th.vals[val];
                                } else if (pr.kind == 1) {
                                    auto& mem = wg_mem[pr.obj];
                                    if (pr.idx >= mem.size()) { R.error = "SPIR-V Workgroup store OOB"; return R; }
                                    mem[pr.idx] = th.vals[val];
                                } else {
                                    R.error = "SPIR-V cannot store to PushConstant";
                                    return R;
                                }
                            } else {
                                R.error = "SPIR-V bad store ptr";
                                return R;
                            }
                            break;
                        }
                        case OpAccessChain: {
                            const uint32_t res = words[pc + 2], base = words[pc + 3];
                            const uint32_t sc = var_storage[base];
                            if (sc == kStorageStorageBuffer) {
                                th.ptrs[res] = PtrRef{0, dec_binding[base], th.vals[words[pc + 5]]};
                            } else if (sc == kStorageWorkgroup) {
                                th.ptrs[res] = PtrRef{1, base, th.vals[words[pc + 4]]};
                            } else if (sc == kStoragePushConstant) {
                                th.ptrs[res] = PtrRef{2, base, th.vals[words[pc + 4]]};
                            } else {
                                R.error = "SPIR-V unsupported OpAccessChain storage class";
                                return R;
                            }
                            break;
                        }
                        case OpCompositeExtract: th.vals[words[pc + 2]] = th.vecs[words[pc + 3]][words[pc + 4]]; break;
                        case OpIAdd: th.vals[words[pc + 2]] = th.vals[words[pc + 3]] + th.vals[words[pc + 4]]; break;
                        case OpISub: th.vals[words[pc + 2]] = th.vals[words[pc + 3]] - th.vals[words[pc + 4]]; break;
                        case OpIMul: th.vals[words[pc + 2]] = th.vals[words[pc + 3]] * th.vals[words[pc + 4]]; break;
                        case OpBitwiseAnd: th.vals[words[pc + 2]] = th.vals[words[pc + 3]] & th.vals[words[pc + 4]]; break;
                        case OpBitwiseOr: th.vals[words[pc + 2]] = th.vals[words[pc + 3]] | th.vals[words[pc + 4]]; break;
                        case OpBitwiseXor: th.vals[words[pc + 2]] = th.vals[words[pc + 3]] ^ th.vals[words[pc + 4]]; break;
                        case OpShiftLeftLogical: th.vals[words[pc + 2]] = th.vals[words[pc + 3]] << (th.vals[words[pc + 4]] & 31u); break;
                        case OpShiftRightLogical: th.vals[words[pc + 2]] = th.vals[words[pc + 3]] >> (th.vals[words[pc + 4]] & 31u); break;
                        case OpFAdd: setf(words[pc + 2], f32(words[pc + 3]) + f32(words[pc + 4])); break;
                        case OpFSub: setf(words[pc + 2], f32(words[pc + 3]) - f32(words[pc + 4])); break;
                        case OpFMul: setf(words[pc + 2], f32(words[pc + 3]) * f32(words[pc + 4])); break;
                        case OpFDiv: setf(words[pc + 2], f32(words[pc + 3]) / f32(words[pc + 4])); break;
                        case OpFNegate: setf(words[pc + 2], -f32(words[pc + 3])); break;
                        case OpConvertUToF: setf(words[pc + 2], float(th.vals[words[pc + 3]])); break;
                        case OpConvertSToF: setf(words[pc + 2], float(int32_t(th.vals[words[pc + 3]]))); break;
                        case OpConvertFToU: th.vals[words[pc + 2]] = uint32_t(f32(words[pc + 3])); break;
                        case OpConvertFToS: th.vals[words[pc + 2]] = uint32_t(int32_t(f32(words[pc + 3]))); break;
                        case OpULessThan: th.vals[words[pc + 2]] = th.vals[words[pc + 3]] < th.vals[words[pc + 4]] ? 1u : 0u; break;
                        case OpULessThanEqual: th.vals[words[pc + 2]] = th.vals[words[pc + 3]] <= th.vals[words[pc + 4]] ? 1u : 0u; break;
                        case OpUGreaterThan: th.vals[words[pc + 2]] = th.vals[words[pc + 3]] > th.vals[words[pc + 4]] ? 1u : 0u; break;
                        case OpUGreaterThanEqual: th.vals[words[pc + 2]] = th.vals[words[pc + 3]] >= th.vals[words[pc + 4]] ? 1u : 0u; break;
                        case OpIEqual: th.vals[words[pc + 2]] = th.vals[words[pc + 3]] == th.vals[words[pc + 4]] ? 1u : 0u; break;
                        case OpINotEqual: th.vals[words[pc + 2]] = th.vals[words[pc + 3]] != th.vals[words[pc + 4]] ? 1u : 0u; break;
                        case OpFOrdLessThan: th.vals[words[pc + 2]] = f32(words[pc + 3]) < f32(words[pc + 4]) ? 1u : 0u; break;
                        case OpFOrdLessThanEqual: th.vals[words[pc + 2]] = f32(words[pc + 3]) <= f32(words[pc + 4]) ? 1u : 0u; break;
                        case OpFOrdGreaterThan: th.vals[words[pc + 2]] = f32(words[pc + 3]) > f32(words[pc + 4]) ? 1u : 0u; break;
                        case OpFOrdGreaterThanEqual: th.vals[words[pc + 2]] = f32(words[pc + 3]) >= f32(words[pc + 4]) ? 1u : 0u; break;
                        case OpFOrdEqual: th.vals[words[pc + 2]] = f32(words[pc + 3]) == f32(words[pc + 4]) ? 1u : 0u; break;
                        case OpFOrdNotEqual: th.vals[words[pc + 2]] = f32(words[pc + 3]) != f32(words[pc + 4]) ? 1u : 0u; break;
                        case OpSelect: th.vals[words[pc + 2]] = th.vals[words[pc + 3]] ? th.vals[words[pc + 4]] : th.vals[words[pc + 5]]; break;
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
                    if (!jumped) th.pc = pc + wc;
                }
                if (th.done) ++n_done;
                else if (th.at_barrier) ++n_barrier;
            }
            if (n_done == wg_threads) break;
            if (n_barrier == wg_threads) {
                ++R.barriers_synced;
                continue;
            }
            R.error = "SPIR-V workgroup barrier divergence";
            return R;
        }
        R.invocations += wg_threads;
    }
    R.ok = true;
    return R;
}

}  // namespace jot::spirv
